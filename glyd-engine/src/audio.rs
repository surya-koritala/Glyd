//! An audio tower of causal convolutions (`runtime::kinds::AudioDesc`, Muse Spark's) on the GPU: the waveform's samples through the steps of the CPU
//! reference (src/runtime/reference/audio.rs `Step`), each a product of the engine's dense kernels (its f32 sums and its bias rounded once,
//! kernels/tower.cu `tw_bias32`) or a list of row steps (src/kern/steps.rs: an RMS norm with a weight rounded once) or a kernel of kernels/tower.cu (`au_conv`, the depthwise causal
//! convolution). The tower's weights are put on the GPU when it is opened, each matrix's columns padded with zeros to the products' step (a stage's
//! input of a few samples a row is a row of 16 values). `towercheck` holds each step to the reference on the engine's own input
//! (src/tower_check.rs). Also here: a clip as the tower reads it, for `towercheck` and for a request (`Hearing::clip`): the WAV reader (`wav`), the
//! resampler to the tower's rate (`resample`, torchaudio's windowed sinc), the padding to whole tokens.

use crate::dev::{copy_h2d_async, Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::{lists, Kern, RowKern, Rows};
use crate::launch;
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{Act, AudioDesc};
use crate::runtime::reference::audio::Step;
use glyd_gpu::safetensors::Checkpoint;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// The products' step: every width a product writes is a multiple of it, and what it reads is padded to it.
const STEP: usize = 128;

struct Kerns {
    rows: RowKern,
    conv: crate::kt::au_conv,
    bias32: crate::kt::tw_bias32,
    pad: crate::kt::vis_pad,
}

/// An audio tower on the GPU: its description, its steps, its weights (by role: a stage's `s{k}.ROLE`, the tower's own `ROLE`), its kernels.
pub struct AudioTower {
    pub a: AudioDesc,
    pub steps: Vec<Step>,
    w: HashMap<String, Buf>,
    k: Kerns,
}

/// The most values a step of the tower `a` writes for a clip of `samples` samples (a whole number of tokens'), each buffer's room: a stage's rows times
/// the widest of its input padded to the products' step, its width and its MLP's; the projection's rows times the text's width.
fn room(a: &AudioDesc, samples: usize) -> usize {
    let (mut most, mut before, mut rows) = (samples, 1usize, samples);
    for st in &a.stages {
        rows /= st.patch.max(1);
        most = most.max(rows * (before * st.patch).next_multiple_of(STEP).max(st.width).max(st.inter));
        before = st.width;
    }
    most.max(rows * a.out)
}

/// GPU bytes the tower `a` takes beside its weights while it reads a clip of `samples` samples: three buffers of bf16 and one of f32 sums, each of the
/// most values a step writes (`room`).
pub fn bytes(a: &AudioDesc, samples: usize) -> usize {
    let per = a.samples_per_token().max(1);
    room(a, samples.div_ceil(per) * per) * (3 * 2 + 4) + (1 << 20)
}

/// Whether this engine's kernels run the audio tower `a`: every width a product writes (each stage's, its MLP's, the text's) a multiple of 128, a GELU;
/// else why not, in words.
pub fn takes(a: &AudioDesc) -> Result<()> {
    let widths: Vec<usize> = a.stages.iter().flat_map(|s| [s.width, s.inter]).chain([a.out]).filter(|w| *w == 0 || w % STEP != 0).collect();
    if !widths.is_empty() || !matches!(a.act, Act::Gelu | Act::GeluTanh) || a.stages.iter().any(|s| s.kernel == 0 || s.patch == 0) {
        return err(format!(
            "an audio tower with products {widths:?} wide and an MLP of {:?}: the engine's products take multiples of {STEP} and a GELU",
            a.act
        ));
    }
    Ok(())
}

/// The bf16 values of a tensor as stored, read from the checkpoint.
fn bf16s(ck: &Checkpoint, name: &str, want: usize) -> Result<Vec<u16>> {
    let (_, t) = ck.get(name).ok_or_else(|| Error(format!("no tensor {name} (the audio tower's)")))?;
    if t.dtype != "BF16" || t.shape.iter().product::<u64>() != want as u64 {
        return err(format!("{name}: {} {:?}, where BF16 of {want} values is wanted", t.dtype, t.shape));
    }
    let b = ck.read(name).map_err(|e| Error(e.to_string()))?;
    Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

/// `v` (rows of `cols`) with each row padded with zeros to `pad` columns.
fn padded(v: &[u16], cols: usize, pad: usize) -> Vec<u16> {
    if cols == pad {
        return v.to_vec();
    }
    v.chunks(cols).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0, pad - cols))).collect()
}

fn upload(v: &[u16]) -> Result<Buf> {
    let b = Buf::new(v.len().max(1) * 2)?;
    b.write(0, v)?;
    Ok(b)
}

impl AudioTower {
    /// The audio tower `a` of the checkpoint at `dir`, its tensors (`roles`) read and put on the GPU (a stage's input product's columns padded to the
    /// products' step).
    pub fn open(dir: &Path, a: &AudioDesc, roles: &VisionRoles, dev: &Dev) -> Result<AudioTower> {
        takes(a)?;
        let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
        let mut w = HashMap::new();
        let mut put = |key: String, stage: Option<usize>, role: &str, rows: usize, cols: usize, pad: usize| -> Result<()> {
            let v = bf16s(&ck, roles.tensor(stage, role)?, rows * cols)?;
            w.insert(key, upload(&padded(&v, cols, pad))?);
            Ok(())
        };
        let mut before = 1;
        for (s, st) in a.stages.iter().enumerate() {
            let at = Some(s);
            let cols = before * st.patch;
            put(format!("s{s}.patch"), at, "patch", st.width, cols, cols.next_multiple_of(STEP))?;
            put(format!("s{s}.patch_bias"), at, "patch_bias", st.width, 1, 1)?;
            put(format!("s{s}.patch_norm"), at, "patch_norm", st.width, 1, 1)?;
            for j in 0..st.depth {
                for (role, rows, cols) in [
                    ("conv", st.width, st.kernel),
                    ("conv_bias", st.width, 1),
                    ("norm", st.width, 1),
                    ("up", st.inter, st.width),
                    ("up_bias", st.inter, 1),
                    ("down", st.width, st.inter),
                    ("down_bias", st.width, 1),
                ] {
                    put(format!("s{s}.b{j}.{role}"), at, &format!("b{j}.{role}"), rows, cols, cols)?;
                }
            }
            before = st.width;
        }
        for (role, rows, cols) in [("norm", before, 1), ("proj", a.out, before), ("proj_bias", a.out, 1), ("post_norm", a.out, 1)] {
            put(role.to_string(), None, role, rows, cols, cols)?;
        }
        let k = Kerns { rows: RowKern::load(dev)?, conv: dev.typed()?, bias32: dev.typed()?, pad: dev.typed()? };
        let mut steps = Vec::new();
        for (s, st) in a.stages.iter().enumerate() {
            steps.push(Step::Patch(s));
            steps.extend((0..st.depth).map(|j| Step::Block(s, j)));
        }
        steps.push(Step::Out);
        Ok(AudioTower { a: a.clone(), steps, w, k })
    }

    /// The rows for the text of the waveform `samples` (bf16, a whole number of tokens' samples): [tokens, out]; `seen` (a check's) is given the rows
    /// after each step but the last, in the steps' order.
    pub fn run_seen(&self, dev: &Dev, kern: &Kern, samples: &[u16], mut seen: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>) -> Result<Vec<u16>> {
        let a = &self.a;
        let per = a.samples_per_token();
        if samples.is_empty() || samples.len() % per != 0 {
            return err(format!("{} samples, where the audio tower takes whole tokens of {per}", samples.len()));
        }
        let s = dev.stream;
        let rows = samples.len() / per;
        // (each buffer holds the most values a step writes: `room`)
        let room = room(a, samples.len());
        let (x, h, big) = (Buf::new(room * 2)?, Buf::new(room * 2)?, Buf::new(room * 2)?);
        let sums = Buf::new(room * 4)?;
        let grid_of = |total: usize| [(total as u64).div_ceil(256).min(8192) as u32, 1, 1];
        let code = |a: Act| if a == Act::GeluTanh { 1i32 } else { 2i32 };
        let w = |key: &str| self.w.get(key).map(|b| b.ptr).ok_or_else(|| Error(format!("no weight {key}")));
        // (a product's f32 sums and its bias rounded once, `act` after it (0: none), into `to`; with `plus`, plus += it)
        let lin = |from: u64, wgt: u64, bias: u64, to: u64, rows: usize, cols: usize, inp: usize, act: i32, plus: u64| -> Result<()> {
            // SAFETY: `from` [rows, inp] and the weight [cols, inp] (each caller's), the sums [rows, cols] within their buffer, the bias [cols], `to` or
            // `plus` [rows, cols].
            unsafe {
                kern.gemm_f32(s, from, wgt, sums.ptr, rows as i32, cols as i32, inp as i32)?;
                launch!(self.k.bias32, grid_of(rows * cols), [256, 1, 1], s; sums.ptr, bias, to, plus, cols as i32, act, (rows * cols) as i64)
            }
        };
        // (the samples as rows of the first stage's patch, padded to the products' step)
        let p0 = a.stages[0].patch;
        let mut cur = (samples.len() / p0, p0);
        let (mut width, mut stage_rows) = (1usize, samples.len());
        // SAFETY: the samples' bf16 values into H, within its room (first rows of `most`); copied before the call returns.
        unsafe { copy_h2d_async(h.ptr, samples.as_ptr() as *const _, samples.len() * 2, s)? };
        let mut in_h = true;
        let n_steps = self.steps.len();
        for (i, step) in self.steps.iter().enumerate() {
            match *step {
                Step::Patch(si) => {
                    let st = &a.stages[si];
                    stage_rows /= st.patch;
                    let cols = width * st.patch;
                    let pad = cols.next_multiple_of(STEP);
                    // (the rows before as rows of `patch` of them: the same values; padded into BIG)
                    let src = if in_h { h.ptr } else { x.ptr };
                    // SAFETY: [stage_rows, cols] in `src` padded to [stage_rows, pad] in BIG, within their rooms.
                    unsafe {
                        launch!(self.k.pad, grid_of(stage_rows * pad), [256, 1, 1], s; src, big.ptr, cols as i32, pad as i32, (stage_rows * pad) as i64)?
                    };
                    lin(big.ptr, w(&format!("s{si}.patch"))?, w(&format!("s{si}.patch_bias"))?, h.ptr, stage_rows, st.width, pad, 0, 0)?;
                    // SAFETY: H [stage_rows, width] normed into X, each row by the norm's weight.
                    unsafe {
                        self.k.rows.run(
                            s,
                            &Rows::norm(
                                lists::NORM,
                                (h.ptr, st.width as i32),
                                w(&format!("s{si}.patch_norm"))?,
                                (x.ptr, st.width as i32),
                                stage_rows as u32,
                                st.width as i32,
                                a.eps,
                            )
                            .threads(256),
                        )?
                    };
                    width = st.width;
                    in_h = false;
                    cur = (stage_rows, width);
                }
                Step::Block(si, j) => {
                    let st = &a.stages[si];
                    let key = |r: &str| w(&format!("s{si}.b{j}.{r}"));
                    // SAFETY: X [rows, width] convolved into H, H normed into BIG, each within its room.
                    unsafe {
                        launch!(self.k.conv, [stage_rows as u32, 1, 1], [256, 1, 1], s; x.ptr, key("conv")?, key("conv_bias")?, h.ptr, width as i32, st.kernel as i32)?;
                        self.k.rows.run(
                            s,
                            &Rows::norm(lists::NORM, (h.ptr, width as i32), key("norm")?, (big.ptr, width as i32), stage_rows as u32, width as i32, a.eps)
                                .threads(256),
                        )?;
                    }
                    lin(big.ptr, key("up")?, key("up_bias")?, h.ptr, stage_rows, st.inter, width, code(a.act), 0)?;
                    lin(h.ptr, key("down")?, key("down_bias")?, 0, stage_rows, width, st.inter, 0, x.ptr)?;
                    cur = (stage_rows, width);
                }
                Step::Out => {
                    // SAFETY: X normed into H, the projection into BIG, its norm into X: [rows, width] then [rows, out], each within its room.
                    unsafe {
                        self.k.rows.run(
                            s,
                            &Rows::norm(lists::NORM, (x.ptr, width as i32), w("norm")?, (h.ptr, width as i32), stage_rows as u32, width as i32, a.eps)
                                .threads(256),
                        )?
                    };
                    lin(h.ptr, w("proj")?, w("proj_bias")?, big.ptr, stage_rows, a.out, width, 0, 0)?;
                    // SAFETY: as above.
                    unsafe {
                        self.k.rows.run(
                            s,
                            &Rows::norm(lists::NORM, (big.ptr, a.out as i32), w("post_norm")?, (x.ptr, a.out as i32), stage_rows as u32, a.out as i32, a.eps)
                                .threads(256),
                        )?
                    };
                    cur = (stage_rows, a.out);
                }
            }
            if i + 1 < n_steps {
                if let Some(f) = seen.as_mut() {
                    dev.sync()?;
                    let mut r = vec![0u16; cur.0 * cur.1];
                    x.read(0, &mut r)?;
                    f(i, r)?;
                }
            }
        }
        dev.sync()?;
        let mut out = vec![0u16; cur.0 * cur.1];
        x.read(0, &mut out)?;
        if rows != cur.0 {
            return err(format!("the audio tower made {} rows for {rows} tokens", cur.0));
        }
        Ok(out)
    }
}

// ---- a clip's bytes: the WAV reader, the resampler, a clip as the tower reads it --------------------------------------------------------------------------

/// The longest clip a request may carry, in seconds: the tower's room on the GPU is kept for one this long (`bytes`, src/dynamic/images.rs).
pub const MAX_SECONDS: usize = 60;
/// The most bytes a clip's file may be (vLLM's bound of an uploaded clip, `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`: 25 MB).
pub const MAX_BYTES: usize = 25 << 20;
/// The most a clip's rate and the tower's, each over their greatest common divisor, may multiply to: the resampler's table of taps is about that many
/// values, and its work on a clip of the most seconds a few seconds of a core at the worst (every usual rate is far below: 44,100 to 24,000 is 147 x 80).
const MOST_PHASES: usize = 1 << 16;
/// The most multiplications a clip's resampling may take (its output samples times its taps a phase): about 1.3 s of a core. A minute at the usual rates
/// takes at most 341 M (176,400 a second to 24,000); a 25 MB file at a rate whose ratio is of large numbers took 1,400 M and 3.5 s before this bound.
pub const MOST_RESAMPLE_WORK: usize = 1 << 29;
/// The zero crossings of the resampler's sinc a side of its centre (torchaudio's `lowpass_filter_width`).
const CROSSINGS: f64 = 6.0;
/// The resampler's cut-off as a share of the lower rate's half (torchaudio's `rolloff`).
const ROLLOFF: f64 = 0.99;

/// A waveform as a WAV file holds it: its rate (samples a second), its channels, and its samples with the channels averaged into one (librosa's
/// `to_mono`: their sum over their count, in f32), each a float in [-1, 1].
#[derive(Clone, Debug, PartialEq)]
pub struct Wave {
    pub rate: usize,
    pub channels: usize,
    pub samples: Vec<f32>,
}

/// What a clip's bytes are, by their first ones (as Ollama tells an audio blob from a picture): `wav` (RIFF WAVE), `mp3` (an ID3 tag, or an MPEG frame's
/// sync of eleven bits set), else None. A PNG or JPEG file is neither.
pub fn sniff(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Some("wav");
    }
    if bytes.starts_with(b"ID3") || (bytes.len() >= 2 && bytes[0] == 0xff && bytes[1] & 0xe0 == 0xe0) {
        return Some("mp3");
    }
    None
}

/// The waveform of a WAV file (RIFF WAVE): PCM of 8 bits (unsigned), of 16, 24 or 32 (signed), or IEEE float of 32 or 64 bits, its format said plainly
/// or as the extensible format's sub-format; each sample over the largest of its size (a 16-bit one over 32,768, an 8-bit one less 128 over 128, as
/// libsndfile reads them to floats), the channels averaged (`Wave`). A data chunk that says it is longer than the file is read to the file's end, whole
/// frames (what a writer that streams leaves). Refused in words: another format or size, no fmt or data chunk, no channels or rate, a sample that is not
/// a finite number.
pub fn wav(bytes: &[u8]) -> Result<Wave> {
    let Head { format, channels, rate, width, data } = head(bytes)?;
    let sample = |c: &[u8]| -> f32 {
        match (format, width) {
            (1, 1) => (c[0] as f32 - 128.0) / 128.0,
            (1, 2) => i16::from_le_bytes([c[0], c[1]]) as f32 / 32_768.0,
            (1, 3) => (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0,
            (1, _) => i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0,
            (_, 4) => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            _ => f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32,
        }
    };
    let frame = width * channels;
    let mut samples = Vec::with_capacity(data.len() / frame);
    for f in data.chunks_exact(frame) {
        if samples.len() % (1 << 20) == 0 && crate::server::media::stop_asked() {
            return err(crate::server::media::GONE);
        }
        let v = f.chunks_exact(width).map(sample).sum::<f32>() / channels as f32;
        if !v.is_finite() {
            return err(format!("a WAV file whose sample {} is not a finite number", samples.len()));
        }
        samples.push(v);
    }
    Ok(Wave { rate, channels, samples })
}

/// A WAV file's format as its header says it (`wav`): its format's code (1 PCM, 3 float), its channels, its rate, a sample's bytes, and its data as far
/// as the file has it.
struct Head<'a> {
    format: u16,
    channels: usize,
    rate: usize,
    width: usize,
    data: &'a [u8],
}

/// What decoding a clip of `bytes` for a tower at `to` samples a second holds, from its header alone (`Hearing::clip` takes it before it decodes): the
/// bytes at the peak (the samples as floats, the resampler's table of taps and its output, the output as bf16 padded to whole tokens of `per_token`) and
/// the bytes the clip keeps once read (the last). Refused in words, as `Hearing::clip` would refuse it, but before any decoding: what `wav` refuses by
/// its header, a clip past `MAX_SECONDS` by the samples it has, a resampling of more work than `MOST_RESAMPLE_WORK`.
pub fn cost(bytes: &[u8], to: usize, per_token: usize) -> Result<(usize, usize)> {
    let h = head(bytes)?;
    let frames = h.data.len() / (h.width * h.channels);
    if frames == 0 {
        return err("a clip with no samples");
    }
    let seconds = frames as f64 / h.rate as f64;
    if seconds > MAX_SECONDS as f64 {
        return err(format!("a clip of {seconds:.1} seconds: a clip may be {MAX_SECONDS} seconds at most"));
    }
    let (out, table) = if h.rate == to {
        (frames, 0)
    } else {
        let (o, n, taps) = taps_of(h.rate, to)?;
        let out = (n * frames).div_ceil(o);
        let work = out.saturating_mul(taps);
        if work > MOST_RESAMPLE_WORK {
            return err(format!(
                "a clip at {} samples a second: resampling its {seconds:.1} seconds to {to} would take {}M multiplications, more than the {}M a clip may take \
                 (8,000, 16,000, 22,050, 24,000, 44,100 and 48,000 a second take far fewer): resample it before sending it",
                h.rate,
                work >> 20,
                MOST_RESAMPLE_WORK >> 20
            ));
        }
        (out, n * taps * 4)
    };
    let kept = out.div_ceil(per_token.max(1)) * per_token.max(1) * 2;
    Ok((frames * 4 + table + out * 4 + kept, kept))
}

/// What a WAV file's header says of its waveform: its rate, its channels, and the frames its data has.
pub(crate) fn extent(bytes: &[u8]) -> Result<(usize, usize, usize)> {
    let h = head(bytes)?;
    Ok((h.rate, h.channels, h.data.len() / (h.width * h.channels)))
}

/// The header of a WAV file (`wav`'s refusals of it in its words).
fn head(bytes: &[u8]) -> Result<Head<'_>> {
    let u16le = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
    let u32le = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    if sniff(bytes) != Some("wav") {
        return err("not a WAV file (RIFF WAVE)");
    }
    let (mut at, mut fmt, mut data) = (12usize, None, None);
    while at.saturating_add(8) <= bytes.len() {
        let (id, len) = (&bytes[at..at + 4], u32le(at + 4) as usize);
        let body = at + 8;
        match id {
            b"fmt " => {
                if len < 16 || body + 16 > bytes.len() {
                    return err("a WAV file whose fmt chunk is shorter than 16 bytes");
                }
                let mut format = u16le(body);
                // (the extensible format: its sub-format's first two bytes are the format's code)
                if format == 0xfffe {
                    if len < 40 || body + 26 > bytes.len() {
                        return err("a WAV file of the extensible format whose fmt chunk is shorter than 40 bytes");
                    }
                    format = u16le(body + 24);
                }
                fmt = Some((format, u16le(body + 2) as usize, u32le(body + 4) as usize, u16le(body + 14) as usize));
            }
            b"data" if data.is_none() => data = Some(&bytes[body..body.saturating_add(len).min(bytes.len())]),
            _ => {}
        }
        at = body.saturating_add(len).saturating_add(len & 1);
    }
    let Some((format, channels, rate, bits)) = fmt else { return err("a WAV file with no fmt chunk") };
    let Some(data) = data else { return err("a WAV file with no data chunk") };
    if channels == 0 || rate == 0 {
        return err(format!("a WAV file of {channels} channels at {rate} samples a second"));
    }
    let width = match (format, bits) {
        (1, 8 | 16 | 24 | 32) | (3, 32 | 64) => bits / 8,
        _ => {
            return err(format!(
                "a WAV file of format {format} at {bits} bits: PCM (format 1) of 8, 16, 24 or 32 bits and float (format 3) of 32 or 64 bits are read"
            ))
        }
    };
    Ok(Head { format, channels, rate, width, data })
}

/// The samples of a WAV file (`wav`) at `rate` samples a second, resampled where the file's rate is another (`resample`).
pub fn wav_samples(bytes: &[u8], rate: usize) -> Result<Vec<f32>> {
    let w = wav(bytes)?;
    resample(&w.samples, w.rate, rate)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The resampler's shape from `from` to `to` samples a second (`resample`): the rates over their greatest common divisor (`o` in, `n` out) and its taps
/// a phase. Refused in words: rates whose reduced product is past `MOST_PHASES`.
fn taps_of(from: usize, to: usize) -> Result<(usize, usize, usize)> {
    let g = gcd(from, to);
    let (o, n) = (from / g, to / g);
    if o.saturating_mul(n) > MOST_PHASES {
        return err(format!(
            "a clip at {from} samples a second: the engine resamples to {to} from a rate whose ratio to it is of small numbers ({o} to {n} here; 8,000, 16,000, 22,050, 44,100 and 48,000 are), else it is refused"
        ));
    }
    let base = o.min(n) as f64 * ROLLOFF;
    let w = (CROSSINGS * o as f64 / base).ceil() as usize;
    Ok((o, n, 2 * w + o))
}

/// `x` at `from` samples a second resampled to `to`: band-limited interpolation by a windowed sinc (a Hann window over 6 zero crossings a side, the
/// cut-off at 0.99 of the lower rate's half), the rates over their greatest common divisor (`o` in, `n` out); output sample `k n + j` is the sum of
/// phase j's 2 w + o taps over the input from `k o - w` (zeros outside the clip), and there are `ceil(len n / o)` of them. This is torchaudio's
/// `functional.resample` with its defaults, the resampler vLLM gives a clip at another rate than the model's: its table of taps made as torchaudio makes
/// it (in f64, a phase's time first rounded to f32, the table cast to f32), its sums in f32. Refused in words: rates whose reduced product is past
/// `MOST_PHASES`, whose table would be too large.
pub fn resample(x: &[f32], from: usize, to: usize) -> Result<Vec<f32>> {
    if from == 0 || to == 0 {
        return err(format!("a clip at {from} samples a second resampled to {to}"));
    }
    if from == to {
        return Ok(x.to_vec());
    }
    let (o, n, taps) = taps_of(from, to)?;
    if (n * x.len()).div_ceil(o).saturating_mul(taps) > MOST_RESAMPLE_WORK {
        return err(format!(
            "a clip at {from} samples a second: resampling it to {to} would take more than the {}M multiplications a clip may take",
            MOST_RESAMPLE_WORK >> 20
        ));
    }
    let base = o.min(n) as f64 * ROLLOFF;
    let w = (taps - o) / 2;
    let scale = base / o as f64;
    let mut k = vec![0f32; n * taps];
    for j in 0..n {
        // (the phase's time, -j / n, rounded to f32 as torchaudio's table has it)
        let t0 = ((-(j as i64)) as f32 / n as f32) as f64;
        for i in 0..taps {
            let t = ((t0 + (i as f64 - w as f64) / o as f64) * base).clamp(-CROSSINGS, CROSSINGS);
            let window = (t * std::f64::consts::PI / CROSSINGS / 2.0).cos().powi(2);
            let tp = t * std::f64::consts::PI;
            let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            k[j * taps + i] = (sinc * (window * scale)) as f32;
        }
    }
    let len = x.len();
    let total = (n * len).div_ceil(o);
    let mut out = Vec::with_capacity(total);
    for q in 0..total {
        if q % (1 << 16) == 0 && crate::server::media::stop_asked() {
            return err(crate::server::media::GONE);
        }
        let (j, first) = (q % n, (q / n) * o);
        let row = &k[j * taps..(j + 1) * taps];
        // (the taps over input samples first + i - w that are in the clip; the rest read zeros)
        let lo = w.saturating_sub(first);
        let hi = taps.min((len + w).saturating_sub(first));
        let mut s = 0f32;
        for i in lo..hi {
            s += x[first + i - w] * row[i];
        }
        out.push(s);
    }
    Ok(out)
}

/// A clip as the tower reads it: its samples at the tower's rate cast to bf16 (round to nearest even) and padded with zeros to whole tokens (the
/// feature extractor pads, the model casts), its tokens (`AudioDesc::tokens` of the samples before the padding), and its length in seconds as sent.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub samples: Vec<u16>,
    pub tokens: usize,
    pub seconds: f64,
}

/// How clips are read for a model with an audio tower, set by the executor that opened the tower (src/dynamic/images.rs) for the requests' threads.
pub static PREP: OnceLock<Hearing> = OnceLock::new();

/// How a model's audio tower reads a clip: its rate and samples a token, the token a clip's places in the text are, the two marks its tokens go between
/// (the processor's `<|soft_audio_start|>` and `<|soft_audio_end|>`, as tokens of the tokenizer), and the text a clip part of a chat is written as before
/// the template runs (`<|audio|>`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hearing {
    pub rate: usize,
    pub per_token: usize,
    pub token: u32,
    pub marks: [u32; 2],
    pub place: &'static str,
}

impl Hearing {
    /// How the model in `dir` whose audio tower is `a` reads clips: the feature extractor's settings (processor_config.json's `feature_extractor`, else
    /// preprocessor_config.json's where it names one), where the release has them, must be the tower's (its rate, its samples a token, one channel, zeros
    /// padded on the right); the marks are the tokenizer's tokens of the description's (tokenizer.json). Else refused in words.
    pub fn load(dir: &Path, a: &AudioDesc) -> Result<Hearing> {
        use glyd_gpu::json::Value;
        let read = |name: &str| -> Option<Value> { glyd_gpu::json::parse(&std::fs::read_to_string(dir.join(name)).ok()?).ok() };
        let fe = read("processor_config.json")
            .and_then(|p| p.get("feature_extractor").cloned())
            .or_else(|| read("preprocessor_config.json").filter(|p| p.get("feature_extractor_type").is_some()));
        if let Some(fe) = fe {
            let num = |k: &str| match fe.get(k) {
                Some(Value::Number(n)) => n.parse::<f64>().ok(),
                _ => None,
            };
            let off = |k: &str, want: f64| num(k).is_some_and(|x| x != want);
            if off("sampling_rate", a.rate as f64)
                || off("samples_per_token", a.samples_per_token() as f64)
                || off("feature_size", 1.0)
                || off("padding_value", 0.0)
                || fe.get("padding_side").and_then(Value::as_str).is_some_and(|s| s != "right")
            {
                return err(format!(
                    "{}: a feature extractor other than the audio tower's ({} samples a second, {} a token, one channel, zeros padded on the right): not supported",
                    dir.display(),
                    a.rate,
                    a.samples_per_token()
                ));
            }
        }
        let [s, e] = a.marks;
        let marks = [crate::vision::added_token(dir, s)?, crate::vision::added_token(dir, e)?];
        Ok(Hearing { rate: a.rate, per_token: a.samples_per_token(), token: a.audio_token, marks, place: a.place })
    }

    /// The most samples a clip may be at the tower's rate (`MAX_SECONDS`), whole tokens.
    pub fn most_samples(&self) -> usize {
        (MAX_SECONDS * self.rate).div_ceil(self.per_token.max(1)) * self.per_token.max(1)
    }

    /// The clip in `bytes` (a WAV file, `wav`) as the tower reads it: within `MAX_BYTES` and `MAX_SECONDS`, its channels averaged, resampled to the
    /// tower's rate, padded to whole tokens and cast to bf16 (`Clip`); a media item of a prompt (`vision::Image` with its `clip`), its tokens between
    /// the marks. Refused in words: MP3 (no decoder here yet), bytes that are no WAV file, a clip with no samples or past the bounds.
    pub fn clip(&self, bytes: &[u8]) -> Result<crate::vision::Image> {
        if bytes.len() > MAX_BYTES {
            return err(format!("a clip of {} bytes: a clip may be {MAX_BYTES} bytes at most", bytes.len()));
        }
        match sniff(bytes) {
            Some("wav") => {}
            Some(k) => return err(format!("a clip of {k}: this server reads WAV files alone (PCM or float), so convert it to WAV")),
            None => return err("a clip that is not a WAV file (RIFF WAVE): send a WAV file, in base64"),
        }
        // (its length and its resampling's work bounded by its header, before anything is decoded)
        cost(bytes, self.rate, self.per_token)?;
        let w = wav(bytes)?;
        let seconds = w.samples.len() as f64 / w.rate as f64;
        if w.samples.is_empty() {
            return err("a clip with no samples");
        }
        if seconds > MAX_SECONDS as f64 {
            return err(format!("a clip of {seconds:.1} seconds: a clip may be {MAX_SECONDS} seconds at most"));
        }
        let wave = resample(&w.samples, w.rate, self.rate)?;
        let tokens = wave.len().div_ceil(self.per_token.max(1));
        let mut samples: Vec<u16> = wave.iter().map(|&v| bf16(v)).collect();
        samples.resize(tokens * self.per_token, 0);
        use std::hash::{Hash, Hasher};
        let mut key = std::collections::hash_map::DefaultHasher::new();
        (bytes, self.rate, "clip").hash(&mut key);
        Ok(crate::vision::Image {
            gh: 0,
            gw: 0,
            patches: Vec::new(),
            merge: 1,
            key: key.finish(),
            tiles: None,
            slices: None,
            marks: Some(self.marks),
            clip: Some(Clip { samples, tokens, seconds }),
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }
}

/// f32 to bf16, round to nearest even.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV file of `format` at `bits` bits, `channels` channels and `rate`, its data `data`, with `more` chunks before the data.
    fn file(format: u16, channels: u16, rate: u32, bits: u16, more: &[u8], data: &[u8]) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend(format.to_le_bytes());
        fmt.extend(channels.to_le_bytes());
        fmt.extend(rate.to_le_bytes());
        fmt.extend((rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        fmt.extend((channels * bits / 8).to_le_bytes());
        fmt.extend(bits.to_le_bytes());
        let mut body = b"WAVE".to_vec();
        body.extend(b"fmt ");
        body.extend((fmt.len() as u32).to_le_bytes());
        body.extend(&fmt);
        body.extend(more);
        body.extend(b"data");
        body.extend((data.len() as u32).to_le_bytes());
        body.extend(data);
        let mut out = b"RIFF".to_vec();
        out.extend((body.len() as u32).to_le_bytes());
        out.extend(body);
        out
    }

    fn le16(v: &[i16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Each size of PCM and float, worked by hand: a sample over the largest of its size (8 bits: less 128, over 128), a float as it is.
    #[test]
    fn each_format_reads_as_libsndfile_reads_it() {
        let w = wav(&file(1, 1, 24_000, 16, &[], &le16(&[0, 16_384, -32_768, 32_767]))).unwrap();
        assert_eq!((w.rate, w.channels, w.samples), (24_000, 1, vec![0.0, 0.5, -1.0, 32_767.0 / 32_768.0]));
        assert_eq!(wav(&file(1, 1, 8_000, 8, &[], &[128, 192, 0, 255])).unwrap().samples, vec![0.0, 0.5, -1.0, 127.0 / 128.0]);
        // (24 bits: 0x400000 is a half, 0x800000 the least, 0xffffff one step below zero)
        let d24 = [0x00, 0x00, 0x40, 0x00, 0x00, 0x80, 0xff, 0xff, 0xff];
        assert_eq!(wav(&file(1, 1, 16_000, 24, &[], &d24)).unwrap().samples, vec![0.5, -1.0, -1.0 / 8_388_608.0]);
        let d32: Vec<u8> = [0x4000_0000i32, i32::MIN, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(wav(&file(1, 1, 16_000, 32, &[], &d32)).unwrap().samples, vec![0.5, -1.0, 0.0]);
        let f32s: Vec<u8> = [0.25f32, -0.75].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(wav(&file(3, 1, 24_000, 32, &[], &f32s)).unwrap().samples, vec![0.25, -0.75]);
        let f64s: Vec<u8> = [0.125f64, -1.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(wav(&file(3, 1, 24_000, 64, &[], &f64s)).unwrap().samples, vec![0.125, -1.0]);
    }

    /// The channels are averaged a frame at a time (their sum over their count): (0.5, -0.25) is 0.125, (1, 1) is 1; three channels likewise.
    #[test]
    fn the_channels_are_averaged() {
        let w = wav(&file(1, 2, 24_000, 16, &[], &le16(&[16_384, -8_192, 32_767, 32_767]))).unwrap();
        assert_eq!((w.channels, w.samples), (2, vec![0.125, 32_767.0 / 32_768.0]));
        let w = wav(&file(1, 3, 24_000, 16, &[], &le16(&[16_384, 16_384, -16_384]))).unwrap();
        assert_eq!(w.samples, vec![(0.5f32 + 0.5 - 0.5) / 3.0]);
    }

    /// The extensible format reads its sub-format; a chunk of odd length before the data is skipped with its pad byte; a data chunk that says more
    /// than the file holds is read to the file's end, whole frames.
    #[test]
    fn the_extensible_format_odd_chunks_and_a_streamed_data_chunk() {
        // (format 0xfffe, 2 more bytes, 16 valid bits, a channel mask, the PCM sub-format's GUID)
        let mut f = file(0xfffe, 1, 24_000, 16, &[], &le16(&[16_384]));
        let at = f.windows(4).position(|w| w == b"fmt ").unwrap();
        let mut ext = Vec::new();
        ext.extend(22u16.to_le_bytes());
        ext.extend(16u16.to_le_bytes());
        ext.extend(4u32.to_le_bytes());
        ext.extend([1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
        f.splice(at + 8 + 16..at + 8 + 16, ext);
        f[at + 4..at + 8].copy_from_slice(&40u32.to_le_bytes());
        assert_eq!(wav(&f).unwrap().samples, vec![0.5]);
        // (a LIST chunk of 3 bytes and its pad byte)
        let list = [b"LIST".as_slice(), &3u32.to_le_bytes(), &[1, 2, 3, 0]].concat();
        assert_eq!(wav(&file(1, 1, 24_000, 16, &list, &le16(&[-16_384]))).unwrap().samples, vec![-0.5]);
        // (a data chunk that says 0xffffffff bytes: what is there, the half frame at the end left)
        let mut s = file(1, 1, 24_000, 16, &[], &[0, 0x40, 0, 0xc0, 7]);
        let d = s.windows(4).position(|w| w == b"data").unwrap();
        s[d + 4..d + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(wav(&s).unwrap().samples, vec![0.5, -0.5]);
    }

    /// What is not read is refused in words.
    #[test]
    fn what_is_not_read_is_refused_in_words() {
        let said = |b: &[u8]| wav(b).err().map(|e| e.msg).unwrap_or_default();
        assert!(said(b"RIFF\0\0\0\0WAVX").contains("not a WAV file"));
        assert!(said(&[0u8; 3]).contains("not a WAV file"));
        assert!(said(&file(2, 1, 24_000, 4, &[], &[1, 2])).contains("format 2 at 4 bits"));
        assert!(said(&file(1, 1, 24_000, 12, &[], &[1, 2])).contains("at 12 bits"));
        assert!(said(&file(1, 0, 24_000, 16, &[], &[1, 2])).contains("0 channels"));
        assert!(said(&file(3, 1, 24_000, 32, &[], &f32::NAN.to_le_bytes())).contains("not a finite number"));
        let f = file(1, 1, 24_000, 16, &[], &[1, 2]);
        let d = f.windows(4).position(|w| w == b"data").unwrap();
        assert!(said(&f[..d]).contains("no data chunk"));
        let mut nofmt = f.clone();
        nofmt[12..16].copy_from_slice(b"junk");
        assert!(said(&nofmt).contains("no fmt chunk"));
        assert!(said(&f[..20 + 8]).contains("shorter than 16 bytes"));
        // (the kinds a clip's bytes are told by)
        assert_eq!(
            [sniff(&f), sniff(b"ID3\x04"), sniff(&[0xff, 0xfb, 0x90]), sniff(b"\x89PNG\r\n"), sniff(&[0xff, 0xd8, 0xff])],
            [Some("wav"), Some("mp3"), Some("mp3"), None, None]
        );
    }

    /// The resampler's lengths (ceil(len n / o)), worked by hand: 1,000 samples at 16 kHz are 1,500 at 24 kHz, 441 at 44.1 kHz are 240, 5 at 48 kHz
    /// are 3; the same rate is the same samples.
    #[test]
    fn the_resampled_lengths() {
        let x: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin()).collect();
        assert_eq!(resample(&x, 16_000, 24_000).unwrap().len(), 1500);
        assert_eq!(resample(&x[..441], 44_100, 24_000).unwrap().len(), 240);
        assert_eq!(resample(&x[..5], 48_000, 24_000).unwrap().len(), 3);
        assert_eq!(resample(&x, 24_000, 24_000).unwrap(), x);
        assert_eq!(resample(&[], 16_000, 24_000).unwrap(), Vec::<f32>::new());
    }

    /// One tap worked by hand: an impulse doubled in rate (12 kHz to 24 kHz: o 1, n 2, the cut-off 0.99, w = ceil(6 / 0.99) = 7). Output 0 is the
    /// centre tap of phase 0: sinc(0) = 1, its window 1, times the scale 0.99. Output 1 is phase 1 half a sample later: t = -0.5 x 0.99 = -0.495,
    /// sin(0.495 pi) / (0.495 pi) = 0.642971, the window cos^2(0.495 pi / 12) = 0.983300, times 0.99: 0.625911. The impulse's next sample at 0 leaves both.
    #[test]
    fn an_impulse_doubled_in_rate() {
        let y = resample(&[1.0, 0.0], 12_000, 24_000).unwrap();
        assert_eq!(y.len(), 4);
        assert!((y[0] - 0.99).abs() < 1e-6 && (y[1] - 0.625_911).abs() < 1e-5, "{y:?}");
        // (the same, half a sample later in the other phase: the filter is even)
        assert!((y[1] - resample(&[0.0, 1.0], 12_000, 24_000).unwrap()[1]).abs() < 1e-6);
    }

    /// What the filter keeps and what it takes away: a constant stays itself away from the clip's ends (within the window's ripple); a 1 kHz tone at
    /// 48 kHz is the same tone at 24 kHz; a 20 kHz tone, past 24 kHz's half and the filter's fall, is taken away.
    #[test]
    fn the_filter_keeps_the_band_and_takes_the_rest() {
        let ones = vec![1f32; 4000];
        let y = resample(&ones, 16_000, 24_000).unwrap();
        assert!(y[100..5900].iter().all(|v| (v - 1.0).abs() < 1e-2), "{:?}", &y[100..110]);
        let tone = |hz: f64, rate: f64, n: usize| -> Vec<f32> { (0..n).map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate).sin() as f32).collect() };
        let y = resample(&tone(1000.0, 48_000.0, 9600), 48_000, 24_000).unwrap();
        let want = tone(1000.0, 24_000.0, 4800);
        assert!(y[200..4600].iter().zip(&want[200..4600]).all(|(a, b)| (a - b).abs() < 1e-2));
        let y = resample(&tone(20_000.0, 48_000.0, 9600), 48_000, 24_000).unwrap();
        let rms = (y[200..4600].iter().map(|v| v * v).sum::<f32>() / 4400.0).sqrt();
        assert!(rms < 0.02, "{rms}");
    }

    /// A rate whose ratio to the tower's is of large numbers is refused in words: 44,099 and 24,000 have no common divisor.
    #[test]
    fn a_rate_of_a_large_ratio_is_refused() {
        let said = resample(&[0.0; 10], 44_099, 24_000).err().unwrap().msg;
        assert!(said.contains("44099 samples a second") && said.contains("44099 to 24000"), "{said}");
        assert!(resample(&[0.0; 10], 0, 24_000).is_err());
    }

    /// A clip as the tower reads it: its tokens are its samples at the tower's rate over a token's, rounded up; its samples padded with zeros to whole
    /// tokens, cast to bf16; its marks the tokenizer's; past the bounds, or MP3, or no WAV, refused in words.
    #[test]
    fn a_clip_is_its_tokens_of_whole_samples() {
        let h = Hearing { rate: 24_000, per_token: 1920, token: 7, marks: [5, 6], place: "<|audio|>" };
        // (3,000 samples at 24 kHz: 2 tokens, 3,840 samples, the last 840 zeros; a half is 0x3f00 in bf16)
        let img = h.clip(&file(1, 1, 24_000, 16, &[], &le16(&vec![16_384; 3000]))).unwrap();
        let c = img.clip.as_ref().unwrap();
        assert_eq!((c.tokens, c.samples.len(), img.tokens(), img.runs(), img.marks), (2, 3840, 2, vec![2], Some([5, 6])));
        assert!(c.samples[..3000].iter().all(|&s| s == 0x3f00) && c.samples[3000..].iter().all(|&s| s == 0));
        // (16 kHz: 1,000 samples are 1,500 at 24 kHz, one token)
        assert_eq!(h.clip(&file(1, 1, 16_000, 16, &[], &le16(&vec![0; 1000]))).unwrap().tokens(), 1);
        let said = |b: &[u8]| h.clip(b).err().map(|e| e.msg).unwrap_or_default();
        assert!(said(&file(1, 1, 8_000, 8, &[], &vec![128; 8_000 * 61])).contains("61.0 seconds: a clip may be 60 seconds at most"));
        assert!(said(&file(1, 1, 24_000, 16, &[], &[])).contains("no samples"));
        assert!(said(b"ID3\x04\0\0\0\0\0\0").contains("a clip of mp3"));
        assert!(said(b"\x89PNG\r\n\x1a\n").contains("not a WAV file"));
        assert!(said(&vec![0; MAX_BYTES + 1]).contains("bytes at most"));
        assert_eq!(h.most_samples(), 60 * 24_000);
    }
}
