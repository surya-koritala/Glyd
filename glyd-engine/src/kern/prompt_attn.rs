//! The attention of a prompt's rows in tiles of keys that are copied ahead (kernels/prompt_attn.cu): its forms by the heads' width, the form a pass takes, and the GPUs that
//! take them.

use crate::dev::{ArgsOf, ByArgs, Dev, Typed};
use crate::dynamic::attn::AttnArgs;
use crate::ffi::{err, Result, Stream};
use crate::launch;

/// The arguments every form takes.
type Args = ArgsOf<crate::kt::attn_tile_64>;

/// A form of the kernel (`attn_tile_t`): the warps of a group of 16 packed rows, a block's groups and its shared memory.
struct Form {
    kern: ByArgs<Args>,
    warps: u32,
    groups: u32,
    smem: u32,
}

/// Bytes of shared memory of a block of `groups` groups of `warps` warps over heads of `d` (kernels/prompt_attn.cu `pt_smem`): two tiles of `keys` keys and as many values, the block's
/// queries where they are there, and its probabilities where a group has more than a warp. 16 bytes past each row.
const fn smem(d: u32, warps: u32, groups: u32, keys: u32, queries: bool) -> u32 {
    let rows = groups * 16;
    (2 * 2 * keys * (d + 8) + if queries { rows * (d + 8) } else { 0 } + if warps > 1 { rows * (keys + 8) } else { 0 }) * 2
}

fn form<T: Typed<Args = Args>>(dev: &Dev, (warps, groups, smem): (u32, u32, u32)) -> Result<Form> {
    let kern = dev.by_args::<T>()?;
    kern.allow_smem(smem)?;
    Ok(Form { kern, warps, groups, smem })
}

/// The forms, loaded where a GPU takes them.
pub(crate) struct PromptTiles {
    d64: Form,
    d128: Form,
    d256: Form,
    /// Heads of 256 in blocks of half the rows and as many warps, for a pass whose blocks of this form all run at once (`few_most`). Its sums are `d256`'s bits.
    d256_few: Form,
    d512: Form,
    /// The blocks of `d256_few` this GPU runs at once: its processors, times those a processor has room for. Up to that many the smaller blocks took less time on an L40S (one a processor) and an
    /// H100 (two), past it more.
    few_most: u32,
}

/// Whether a prompt's attention takes this kernel on a GPU of this code (`fold::gpu_code`). It was timed beside the kernels before it on an L40S and an H100, at heads of 64 to 512, passes
/// of 64 to 512 rows and 0 to 3,000 tokens before them, and took less every time. A card of either generation that nobody timed has the same processors, so it takes it too, by its
/// generation and not by its name (an H200, a GH200, an L40), and `attncheck` holds its sums to the exact ones on any card. Not so an L4 and GeForce Ada: their recorded results are of the
/// kernels before, which they keep until they are timed and recorded again. The two differ in the last bits, so this is a table: two GPUs of one class answer alike.
fn tiles_on(code: i64) -> bool {
    use crate::fold::{generation, ADA, GEFORCE, HOPPER, L4};
    generation(code) == HOPPER || (generation(code) == ADA && ![L4 + ADA, GEFORCE + ADA].contains(&code))
}

impl PromptTiles {
    /// The forms for the GPU `dev`, None where its class keeps the kernels before (`tiles_on`); a development build's GLYD_ENGINE_PROMPT_ATTN=tiles and =before ask for either.
    pub fn load(dev: &Dev) -> Result<Option<PromptTiles>> {
        let on = match crate::tune!("GLYD_ENGINE_PROMPT_ATTN").as_deref() {
            Some(way) => way == "tiles",
            None => tiles_on(crate::fold::gpu_code(dev.cc_pair(), &dev.name)),
        };
        // (blocks of 64 KiB, AMD's and Turing's, hold none of the wide heads' forms)
        if !on || crate::dev::smem64() {
            return Ok(None);
        }
        let wide = smem(512, 4, 2, 32, false);
        let few = form::<crate::kt::attn_tile_256_few>(dev, (2, 2, smem(256, 2, 2, 32, false)))?;
        let few_most = dev.sms.max(1) as u32 * few.kern.blocks_per_sm_allowed(32 * few.warps * few.groups, few.smem)? as u32;
        Ok(Some(PromptTiles {
            d64: form::<crate::kt::attn_tile_64>(dev, (1, 4, smem(64, 1, 4, 64, false)))?,
            d128: form::<crate::kt::attn_tile_128>(dev, (1, 4, smem(128, 1, 4, 32, false)))?,
            d256: form::<crate::kt::attn_tile_256>(dev, (1, 4, smem(256, 1, 4, 32, true)))?,
            d256_few: few,
            d512: if dev.smem_optin()? >= wide {
                form::<crate::kt::attn_tile_512_wide>(dev, (4, 2, wide))?
            } else {
                form::<crate::kt::attn_tile_512>(dev, (2, 2, smem(512, 2, 2, 16, true)))?
            },
            few_most,
        }))
    }

    /// The attention of `a.n` rows of one sequence at rising positions (`a.kpos`) over a bf16 cache, a ring or pages, into `a.out`. Its tiles of keys begin at multiples of their size
    /// in the sequence, so a row's bits are those of its position alone, wherever its prompt was cut.
    ///
    /// # Safety
    /// As `KernAttn::prep`.
    pub unsafe fn launch(&self, s: Stream, a: &AttnArgs) -> Result<()> {
        let (rows, nk) = ((a.n * (a.nq / a.nk)) as u32, a.nk as u32);
        let blocks = |f: &Form| rows.div_ceil(16 * f.groups);
        let f = match a.d {
            64 => &self.d64,
            128 => &self.d128,
            256 if blocks(&self.d256_few) * nk <= self.few_most => &self.d256_few,
            256 => &self.d256,
            512 => &self.d512,
            d => return err(format!("a prompt's attention of heads of {d}")),
        };
        launch!(f.kern, [blocks(f), nk, 1], [32 * f.warps * f.groups, 1, 1], smem f.smem, s; *a)
    }
}

/// attncheck's shapes, those of the layers prompts spend their time in: what, a head's width, the query heads, the key heads, the window.
#[cfg(feature = "dev")]
const SHAPES: [(&str, usize, usize, usize, usize); 4] = [
    ("16 query heads of 256 over 8, a window of 1,024", 256, 16, 8, 1_024),
    ("16 query heads of 512 over 1", 512, 16, 1, 0),
    ("32 query heads of 128 over 8", 128, 32, 8, 0),
    ("32 query heads of 64 over 8", 64, 32, 8, 0),
];

/// attncheck's passes of 512 rows that begin after 0, 512, 1,024 and 3,000 tokens, at the shapes of layers prompts spend their time in: a window's ring as the engine keeps it (the window and
/// a pass, wrapped where the tokens before are more, its places no multiple of 16), a full layer's cache whole. Each query head alone is held to the sums in fp64 (some of its rows), so that a head read
/// wrongly is not lost among the others; the rows cut into passes of other lengths, which take other forms, give the whole pass's bits; the kernels before this one are timed by no one
/// here but stand beside it; and a key read from the place beside its own has to be seen. False where one of these is not so.
#[cfg(feature = "dev")]
pub(crate) fn check(
    dev: &Dev,
    k: &mut crate::dynamic::attn::KernAttn,
    lib: &crate::ffi::Lib,
    rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>,
) -> Result<bool> {
    use crate::dev::Buf;
    const ROWS: usize = 512;
    const CUTS: [usize; 5] = [0, 1, 64, 149, ROWS];
    const SEEN: [usize; 8] = [0, 1, 15, 16, 97, 300, 510, 511];
    // The distance of a head's values from the exact ones, a share of their size: the probabilities' rounding to bf16 leaves up to 0.2% on these inputs.
    const OFF: f64 = 0.005;
    let up = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 2)?;
        b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
        Ok(b)
    };
    let mut ok = true;
    for (what, d, nq, nk, window) in SHAPES {
        for start in [0usize, 512, 1_024, 3_000] {
            let cap = if window > 0 { (window + ROWS + 5).min(start + ROWS) } else { start + ROWS };
            // (queries so wide that the scores spread by about 1.3 to 1.5: a row reads hundreds of its keys)
            let scale = (d as f32).powf(-0.5);
            let wide = 2.0 / (scale * (d as f32).sqrt());
            let (q, kk, vv) = (rnd(ROWS * nq * d, -wide, wide), rnd(cap * nk * d, -2.0, 2.0), rnd(cap * nk * d, -2.0, 2.0));
            let exact = |t: usize, h: usize| -> Vec<f64> {
                let (p, kv, qr) = (start + t, h / (nq / nk), &q[(t * nq + h) * d..][..d]);
                let first = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
                let at = |j: usize| ((j % cap) * nk + kv) * d;
                let score = |j: usize| {
                    let dot: f64 = qr.iter().zip(&kk[at(j)..][..d]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    dot * scale as f64
                };
                let sc: Vec<f64> = (first..=p).map(score).collect();
                let most = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|x| (x - most).exp()).collect();
                let mut o = vec![0f64; d];
                for (i, w) in e.iter().enumerate() {
                    o.iter_mut().zip(&vv[at(first + i)..][..d]).for_each(|(o, v)| *o += w * *v as f64);
                }
                let sum: f64 = e.iter().sum();
                o.iter_mut().for_each(|x| *x /= sum);
                o
            };
            let want: Vec<Vec<f64>> = SEEN.iter().flat_map(|&t| (0..nq).map(move |h| (t, h))).map(|(t, h)| exact(t, h)).collect();
            // The query head furthest from its exact values, a share of their size.
            let furthest = |got: &[u16]| -> f64 {
                let head = |h: usize| {
                    let (mut e, mut w) = (0f64, 0f64);
                    for (i, &t) in SEEN.iter().enumerate() {
                        for (g, x) in got[(t * nq + h) * d..][..d].iter().zip(&want[i * nq + h]) {
                            e += (f32::from_bits((*g as u32) << 16) as f64 - x).powi(2);
                            w += x * x;
                        }
                    }
                    let off = (e / w).sqrt();
                    if off.is_nan() {
                        f64::INFINITY
                    } else {
                        off
                    }
                };
                (0..nq).map(head).fold(0f64, f64::max)
            };
            // (one key head's key and value of the pass's first token, which every row reads, in place of them the ones beside them)
            let beside = |x: &[f32]| -> Vec<f32> {
                let (mut x, w) = (x.to_vec(), nk * d);
                let (at, next) = ((start % cap) * w + (nk - 1) * d, ((start + 1) % cap) * w + (nk - 1) * d);
                x.copy_within(next..next + d, at);
                x
            };
            let (qb, kb, vb, pb) = (up(&q)?, up(&kk)?, up(&vv)?, Buf::new(4 * ROWS)?);
            let (kf, vf) = (up(&beside(&kk))?, up(&beside(&vv))?);
            pb.write(0, &(start as i32..(start + ROWS) as i32).collect::<Vec<i32>>())?;
            let a = AttnArgs {
                d: d as i32,
                n: ROWS as i32,
                nq: nq as i32,
                nk: nk as i32,
                window: window as i32,
                cap: cap as i32,
                os: (nq * d) as i32,
                S: crate::dynamic::attn::SPLITS as i32,
                q_scale: 1.0,
                eps: 1e-6,
                scale,
                sl2: crate::dynamic::attn::sl2(scale),
                qo: qb.ptr,
                kc: kb.ptr,
                vc: vb.ptr,
                kpos: pb.ptr,
                ..AttnArgs::default()
            };
            let run = |k: &crate::dynamic::attn::KernAttn, a: &AttnArgs, cuts: &[usize]| -> Result<Vec<u16>> {
                let out = Buf::zeroed(ROWS * nq * d * 2)?;
                for c in cuts.windows(2) {
                    let row = (c[0] * nq * d * 2) as u64;
                    let piece = AttnArgs { n: (c[1] - c[0]) as i32, qo: a.qo + row, out: out.ptr + row, kpos: a.kpos + 4 * c[0] as u64, ..*a };
                    // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
                    unsafe { k.prompt(lib, dev.stream, &piece, start + c[0], false)? };
                }
                dev.sync()?;
                let mut got = vec![0u16; ROWS * nq * d];
                out.read(0, &mut got)?;
                Ok(got)
            };
            let (whole, tiled) = (run(k, &a, &[0, ROWS])?, k.tiles.is_some());
            let off = furthest(&whole);
            let fault = furthest(&run(k, &AttnArgs { kc: kf.ptr, vc: vf.ptr, ..a }, &[0, ROWS])?);
            let mut held = off <= OFF && fault > OFF;
            let mut line = format!(
                "the furthest head {off:.2e} (bound {OFF:.1e}), with a key read beside its place {fault:.2e} ({})",
                if fault > OFF { "seen" } else { "NOT SEEN" }
            );
            if tiled {
                let differ = run(k, &a, &CUTS)?.iter().zip(&whole).filter(|(x, y)| x != y).count();
                let tiles = k.tiles.take();
                let before = furthest(&run(k, &a, &[0, ROWS])?);
                k.tiles = tiles;
                held &= differ == 0;
                line += &format!(", cut into {} passes {differ} values not the whole's bits; the kernels before {before:.2e}", CUTS.len() - 1);
            }
            ok &= held;
            println!(
                "{} a prompt's rows {start} to {} of {what}, {}: {line}",
                if held { "ok  " } else { "FAIL" },
                start + ROWS - 1,
                if tiled { "tiles copied ahead" } else { "the kernels before the tiles" }
            );
        }
        ok &= check_every_row(dev, k, lib, rnd, (what, d, nq, nk, window))?;
    }
    Ok(ok)
}

/// `check`'s passes whose rows read a few keys each, as the rows of a text do: scores of 8 to 16, the first 8 of them from one large channel that all keys share, and up to four keys with nearly all of
/// a row's weight. One score a sixteenth off (the step between two bf16 values there) moves such a row by a hundredth or more and is lost in the mean of a head, so every row of every
/// head is held to the sums in fp64 by itself; and the same rows with their scores rounded to bf16 have to be seen. False where one of these is not so.
#[cfg(feature = "dev")]
fn check_every_row(
    dev: &Dev,
    k: &crate::dynamic::attn::KernAttn,
    lib: &crate::ffi::Lib,
    rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>,
    (what, d, nq, nk, window): (&str, usize, usize, usize, usize),
) -> Result<bool> {
    use crate::{dev::Buf, muse::bf};
    // (a pass of another length than the forms' groups of rows, after 300 tokens)
    const START: usize = 300;
    const ROWS: usize = 404;
    const LARGE: usize = 3;
    // The distance of one row's values from the exact ones, a share of their size: what the rounding of its few probabilities and of its output to bf16 leaves at most.
    const OFF: f64 = 0.006;
    let (keys, row, g, scale) = (START + ROWS, nq * d, nq / nk, (d as f32).powf(-0.5));
    let (mut kk, vv) = (rnd(keys * nk * d, -1.0, 1.0), rnd(keys * nk * d, -2.0, 2.0));
    kk.iter_mut().skip(LARGE).step_by(d).for_each(|x| *x = bf(16.0 + *x));
    // (a row's keys and how strongly it asks for each: 7 to 8 above the others, whose match is d / 3 and scatters)
    let pick = rnd(ROWS * nq * 8, 0.0, 1.0);
    let mut q = vec![0f32; ROWS * row];
    for (i, x) in q.chunks_mut(d).enumerate() {
        let (t, h) = (i / nq, i % nq);
        let first = if window > 0 { (START + t + 1).saturating_sub(window) } else { 0 };
        for p in pick[i * 8..][..8].chunks(2) {
            let j = first + (p[0] * (START + t + 1 - first) as f32) as usize;
            let gain = (7.0 + p[1]) / (d as f32 / 3.0) / scale;
            let key = &kk[(j.min(START + t) * nk + h / g) * d..][..d];
            x.iter_mut().zip(key).for_each(|(x, y)| *x += gain * y);
        }
        x[LARGE] = 0.5 / scale;
        x.iter_mut().for_each(|x| *x = bf(*x));
    }
    let up = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 2)?;
        b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
        Ok(b)
    };
    let (qb, kb, vb, pb) = (up(&q)?, up(&kk)?, up(&vv)?, Buf::new(4 * ROWS)?);
    pb.write(0, &(START as i32..keys as i32).collect::<Vec<i32>>())?;
    let a = AttnArgs {
        d: d as i32,
        n: ROWS as i32,
        nq: nq as i32,
        nk: nk as i32,
        window: window as i32,
        cap: keys as i32,
        os: row as i32,
        S: crate::dynamic::attn::SPLITS as i32,
        q_scale: 1.0,
        eps: 1e-6,
        scale,
        sl2: crate::dynamic::attn::sl2(scale),
        qo: qb.ptr,
        kc: kb.ptr,
        vc: vb.ptr,
        kpos: pb.ptr,
        ..AttnArgs::default()
    };
    let run = |a: AttnArgs| -> Result<Vec<u16>> {
        let out = Buf::zeroed(ROWS * row * 2)?;
        // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
        unsafe { k.prompt(lib, dev.stream, &AttnArgs { out: out.ptr, ..a }, START, false)? };
        dev.sync()?;
        let mut got = vec![0u16; ROWS * row];
        out.read(0, &mut got)?;
        Ok(got)
    };
    let got = [run(a)?, run(AttnArgs { sbf16: 1, ..a })?];
    // (one row of one head: its largest probability, and both outputs' distance)
    let off = |i: usize| -> [f64; 3] {
        let (t, kv, qr) = (i / nq, i % nq / g, &q[i * d..][..d]);
        let first = if window > 0 { (START + t + 1).saturating_sub(window) } else { 0 };
        let of = |j: usize| (j * nk + kv) * d;
        let score = |j: usize| qr.iter().zip(&kk[of(j)..][..d]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64;
        let sc: Vec<f64> = (first..=START + t).map(score).collect();
        let most = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|x| (x - most).exp()).collect();
        let sum: f64 = e.iter().sum();
        let mut o = vec![0f64; d];
        for (j, x) in e.iter().enumerate() {
            o.iter_mut().zip(&vv[of(first + j)..][..d]).for_each(|(o, v)| *o += x / sum * *v as f64);
        }
        let size: f64 = o.iter().map(|x| x * x).sum();
        let far = |got: &[u16]| {
            let e: f64 = got[i * d..][..d].iter().zip(&o).map(|(g, x)| (f32::from_bits((*g as u32) << 16) as f64 - x).powi(2)).sum();
            let e = (e / size).sqrt();
            if e.is_nan() {
                f64::INFINITY
            } else {
                e
            }
        };
        [far(&got[0]), far(&got[1]), 1.0 / sum]
    };
    let threads = std::thread::available_parallelism().map_or(8, |x| x.get());
    let off = &off;
    let all: Vec<(usize, [f64; 3])> = std::thread::scope(|s| {
        let parts: Vec<_> = (0..threads).map(|p| s.spawn(move || (p..ROWS * nq).step_by(threads).map(|i| (i, off(i))).collect::<Vec<_>>())).collect();
        parts.into_iter().flat_map(|p| p.join().expect("a row's sums")).collect()
    });
    let worst = |x: usize| all.iter().max_by(|a, b| a.1[x].total_cmp(&b.1[x])).map_or((0, f64::INFINITY), |a| (a.0, a.1[x]));
    let ((at, far), (_, rounded)) = (worst(0), worst(1));
    let top = all.iter().map(|x| x.1[2]).sum::<f64>() / all.len() as f64;
    let held = far <= OFF && rounded > OFF;
    println!(
        "{} every row of every head alone, rows {START} to {} of {what}, each with its weight on a few keys (the largest {top:.2} in the mean): the furthest row {far:.2e} (row {}, head {}; bound {OFF:.1e}), with the scores rounded to bf16 {rounded:.2e} ({})",
        if held { "ok  " } else { "FAIL" },
        keys - 1,
        START + at / nq,
        at % nq,
        if rounded > OFF { "seen" } else { "NOT SEEN" }
    );
    Ok(held)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every card of Hopper and of Ada takes the kernel, whatever its name, but an L4 and GeForce; an A100's PCIe card (a class by its name alone) and the other generations keep the
    /// kernels before.
    #[test]
    fn a_prompts_attention_takes_the_tiles_on_ada_and_hopper() {
        let of = |cc, name| tiles_on(crate::fold::gpu_code(cc, name));
        for (cc, name) in [
            ((8, 9), "NVIDIA L40S"),
            ((8, 9), "NVIDIA L40"),
            ((8, 9), "NVIDIA RTX 6000 Ada Generation"),
            ((9, 0), "NVIDIA H100 PCIe"),
            ((9, 0), "NVIDIA H100 80GB HBM3"),
            ((9, 0), "NVIDIA H100 NVL"),
            ((9, 0), "NVIDIA H200"),
            ((9, 0), "NVIDIA GH200 480GB"),
        ] {
            assert!(of(cc, name), "{name}");
        }
        for (cc, name) in [
            ((8, 9), "NVIDIA L4"),
            ((8, 9), "NVIDIA GeForce RTX 4090"),
            ((8, 6), "NVIDIA A10"),
            ((8, 0), "NVIDIA A100-PCIE-40GB"),
            ((12, 0), "NVIDIA GeForce RTX 5090"),
        ] {
            assert!(!of(cc, name), "{name}");
        }
    }

    /// Every form but the wide one of heads of 512 fits an Ada block's shared memory, and that one a Hopper block's.
    #[test]
    fn the_forms_fit_a_blocks_shared_memory() {
        for f in [smem(64, 1, 4, 64, false), smem(128, 1, 4, 32, false), smem(256, 1, 4, 32, true), smem(256, 2, 2, 32, false), smem(512, 2, 2, 16, true)] {
            assert!(f <= 101_376, "{f} bytes");
        }
        assert!((101_377..=232_448).contains(&smem(512, 4, 2, 32, false)));
    }
}
