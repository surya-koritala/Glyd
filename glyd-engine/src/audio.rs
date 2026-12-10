//! An audio tower of causal convolutions (`runtime::kinds::AudioDesc`, Muse Spark's) on the GPU: the waveform's samples through the steps of the CPU
//! reference (src/runtime/reference/audio.rs `Step`), each a product of the engine's dense kernels (its f32 sums and its bias rounded once,
//! kernels/tower.cu `tw_bias32`) or a kernel of kernels/tower.cu (`au_rms`, an RMS norm with a weight rounded once; `au_conv`, the depthwise causal
//! convolution). The tower's weights are put on the GPU when it is opened, each matrix's columns padded with zeros to the products' step (a stage's
//! input of a few samples a row is a row of 16 values). `towercheck` holds each step to the reference on the engine's own input
//! (src/tower_check.rs). Also here: a WAV file's samples as the tower reads them (`wav_samples`).

use crate::dev::{copy_h2d_async, Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::Kern;
use crate::launch;
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{Act, AudioDesc};
use crate::runtime::reference::audio::Step;
use glyd_gpu::safetensors::Checkpoint;
use std::collections::HashMap;
use std::path::Path;

/// The products' step: every width a product writes is a multiple of it, and what it reads is padded to it.
const STEP: usize = 128;

struct Kerns {
    rms: crate::kt::au_rms,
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
        let k = Kerns { rms: dev.typed()?, conv: dev.typed()?, bias32: dev.typed()?, pad: dev.typed()? };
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
        // (the widest row a buffer holds: a stage's input padded, its width, its MLP's, the text's)
        let (mut most, mut before, mut rows) = (STEP, 1usize, samples.len());
        for st in &a.stages {
            rows /= st.patch;
            most = most.max((before * st.patch).next_multiple_of(STEP)).max(st.inter).max(st.width);
            before = st.width;
        }
        most = most.max(a.out);
        let first = samples.len() / a.stages[0].patch;
        let (x, h, big) = (Buf::new(first * most * 2)?, Buf::new(first * most * 2)?, Buf::new(first * most * 2)?);
        let sums = Buf::new(first * most * 4)?;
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
        let mut cur = (first, p0);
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
                        launch!(self.k.rms, [stage_rows as u32, 1, 1], [256, 1, 1], s; h.ptr, w(&format!("s{si}.patch_norm"))?, x.ptr, st.width as i32, a.eps)?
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
                        launch!(self.k.rms, [stage_rows as u32, 1, 1], [256, 1, 1], s; h.ptr, key("norm")?, big.ptr, width as i32, a.eps)?;
                    }
                    lin(big.ptr, key("up")?, key("up_bias")?, h.ptr, stage_rows, st.inter, width, code(a.act), 0)?;
                    lin(h.ptr, key("down")?, key("down_bias")?, 0, stage_rows, width, st.inter, 0, x.ptr)?;
                    cur = (stage_rows, width);
                }
                Step::Out => {
                    // SAFETY: X normed into H, the projection into BIG, its norm into X: [rows, width] then [rows, out], each within its room.
                    unsafe { launch!(self.k.rms, [stage_rows as u32, 1, 1], [256, 1, 1], s; x.ptr, w("norm")?, h.ptr, width as i32, a.eps)? };
                    lin(h.ptr, w("proj")?, w("proj_bias")?, big.ptr, stage_rows, a.out, width, 0, 0)?;
                    // SAFETY: as above.
                    unsafe { launch!(self.k.rms, [stage_rows as u32, 1, 1], [256, 1, 1], s; big.ptr, w("post_norm")?, x.ptr, a.out as i32, a.eps)? };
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

/// The samples of a WAV file (RIFF: PCM of 16 bits, or IEEE float of 32) as the processor takes a waveform: its channels averaged into one (librosa's
/// `to_mono`), each sample a float in [-1, 1] (a 16-bit sample over 32,768), at the file's rate, which must be `rate` (the processor resamples nothing).
pub fn wav_samples(bytes: &[u8], rate: usize) -> Result<Vec<f32>> {
    let u16le = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32le = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return err("not a WAV file (RIFF WAVE)");
    }
    let (mut at, mut fmt, mut data) = (12usize, None, None);
    while at + 8 <= bytes.len() {
        let (id, len) = (&bytes[at..at + 4], u32le(bytes, at + 4) as usize);
        let body = at + 8;
        if body + len > bytes.len() {
            return err("a WAV chunk past the file's end");
        }
        match id {
            b"fmt " if len >= 16 => fmt = Some((u16le(bytes, body), u16le(bytes, body + 2) as usize, u32le(bytes, body + 4) as usize, u16le(bytes, body + 14))),
            b"data" => data = Some(&bytes[body..body + len]),
            _ => {}
        }
        at = body + len + (len & 1);
    }
    let (Some((format, channels, file_rate, bits)), Some(data)) = (fmt, data) else { return err("a WAV file with no fmt or data chunk") };
    if channels == 0 || file_rate != rate {
        return err(format!(
            "a WAV file of {channels} channels at {file_rate} samples a second, where the audio tower takes {rate} (the engine resamples nothing)"
        ));
    }
    let frames: Vec<f32> = match (format, bits) {
        (1, 16) => data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
        (3, 32) => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        _ => return err(format!("a WAV file of format {format} at {bits} bits, where 16-bit PCM and 32-bit float are read")),
    };
    Ok(frames.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect())
}
