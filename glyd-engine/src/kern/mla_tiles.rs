//! The attention over latents in tiles, 32 query heads of a row a block, or 16 over the widest latents (kernels/mla_tiles.cu): the latents and the GPUs that take it.

use crate::dev::{ArgsOf, ByArgs, Dev};
use crate::ffi::{Result, Stream};
use crate::launch;

type Kern = ByArgs<ArgsOf<crate::kt::mla_tiles_512>>;

/// The query heads of a block over a latent of `kr` channels (kernels/mla_tiles.cu `mt_heads`): half as many over one of 1,024, whose sums take twice the warps a head and whose tiles twice the shared memory.
const fn heads(kr: i32) -> u32 {
    if kr > 512 {
        16
    } else {
        32
    }
}

/// The widths of the latents that have a form: the latent's channels and the scores'.
const WIDTHS: [(i32, i32); 3] = [(512, 512), (512, 576), (1_024, 1_088)];

/// The fewest query heads a row that take it: a block's rows are heads, and with half of them empty its products are half of them for nothing. (By the products a block does, not timed.)
const FEWEST_HEADS: i32 = 16;

/// The GPU classes that take it: the class, and the fewest processors. A block a head reads each latent once a head, as many times as a row has heads, and this one once for 32: that is so on every class, but a
/// class belongs here once a whole model's steps were timed on it and its replies held to the release's.
const CLASSES: &[((i32, i32), i32)] = &[((9, 0), 114)];

/// Whether a GPU of the class `cc` with `sms` processors takes it (`CLASSES`).
pub(crate) fn class_takes(cc: (i32, i32), sms: i32) -> bool {
    CLASSES.iter().any(|&(class, fewest)| class == cc && sms >= fewest)
}

/// Bytes of shared memory of a block over latents of these widths (kernels/mla_tiles.cu `mt_smem`, the same).
const fn smem((kr, ks): (i32, i32)) -> u32 {
    let heads = heads(kr);
    (2 * (32 + heads) * (ks as u32 + 8) + 2 * heads * 40) * 2 + 8 * 16 * 4 + 3 * 32 * 8 + if heads < 32 { 8 * 32 * 16 } else { 0 }
}

/// A call, with the arguments and the outputs of `mla_attn` (kernels/mla.cu): the absorbed queries [rows, heads, scores' channels] fp32, the latents and the values between two of them, the block table and the
/// entries from one row's to the next's, each row's picked tokens (0: every position) and their number, the outputs [rows, heads, latent's channels] of rows read whole and the parts of rows read in `splits`, the
/// picks' room a row, the widths of the latent and of the scores, and the sinks (0: none) and the window (0: none).
pub(crate) struct Ask {
    pub qa: u64,
    pub lat: (u64, usize),
    pub tab: (u64, usize),
    pub sel: u64,
    pub cnt: u64,
    pub olat: u64,
    pub part: u64,
    pub tmax: i32,
    pub rows: i32,
    pub heads: i32,
    pub widths: (i32, i32),
    pub scale: f32,
    pub splits: i32,
    pub sinks: u64,
    pub window: i32,
}

/// The forms, loaded where a GPU takes them: the latent's and the scores' channels, and the kernel. Those alone that a block of the GPU has the shared memory for.
pub(crate) struct MlaTiles {
    forms: Vec<((i32, i32), Kern)>,
    v4: Option<crate::kt::v4_tiles>,
    v4_merge: crate::kt::v4_tiles_merge,
}

/// The channels of DeepSeek-V4's latents, a head's.
const V4_HEAD: usize = 512;
const V4_SMEM: u32 = smem((V4_HEAD as i32, V4_HEAD as i32));

/// The parts a row's tokens are cut into there: its window of 128 and the picks are a few hundred tokens, some tiles a part. (Not timed at other numbers.)
const V4_PARTS: i32 = 4;

/// A call over DeepSeek-V4's window and compressed entries, with the arguments of `v4_attn_scores` and `v4_attn_out` (kernels/dsv4.cu): the queries of `rows` rows of `heads` heads; the window's ring, its places,
/// its block table and the entries from one row's to the next's; the entries' cache, its table and those; the picks, their number and their room a row; the rows' positions; the window, the tokens an entry
/// has (0: none) and the last row's position where the rows see each other (0: not); the sinks, the rotary's tables; the output, the rows and heads of its order, and the first row's place in it; and the
/// room of the parts, in fp32 values a head.
pub(crate) struct Entries {
    pub q: u64,
    pub rows: usize,
    pub heads: i32,
    pub ring: (u64, i32, u64, i64),
    pub cache: (u64, u64, i64),
    pub picks: (u64, u64, i32),
    pub pos: u64,
    pub window: i32,
    pub ratio: i32,
    pub last: u64,
    pub scale: f32,
    pub sink: u64,
    pub rotary: (u64, u64),
    pub out: u64,
    pub order: (i32, i32, i32),
    pub part: u64,
    pub room: usize,
}

impl MlaTiles {
    /// The forms for the GPU `dev`, None where its class keeps the kernel of a head a block (`CLASSES`); a development build's GLYD_ENGINE_MLA_TILES=1 asks for them on any, =0 on none.
    pub fn load(dev: &Dev) -> Result<Option<MlaTiles>> {
        let on = match crate::tune!("GLYD_ENGINE_MLA_TILES").as_deref() {
            Some(way) => way != "0",
            None => class_takes(dev.cc, dev.sms),
        };
        // (blocks of 64 KiB, AMD's and Turing's, do not hold a block's tiles)
        if on && !crate::dev::smem64() {
            MlaTiles::new(dev).map(Some)
        } else {
            Ok(None)
        }
    }

    fn new(dev: &Dev) -> Result<MlaTiles> {
        let room = dev.smem_optin()?;
        let kernels = [dev.by_args::<crate::kt::mla_tiles_512>()?, dev.by_args::<crate::kt::mla_tiles_576>()?, dev.by_args::<crate::kt::mla_tiles_1088>()?];
        let forms: Vec<((i32, i32), Kern)> = WIDTHS.into_iter().zip(kernels).filter(|f| smem(f.0) <= room).collect();
        for (widths, k) in &forms {
            k.allow_smem(smem(*widths))?;
        }
        let v4 = if V4_SMEM <= room { Some(dev.typed::<crate::kt::v4_tiles>()?) } else { None };
        if let Some(k) = &v4 {
            k.allow_smem(V4_SMEM)?;
        }
        Ok(MlaTiles { forms, v4, v4_merge: dev.typed()? })
    }

    /// The attention of `a`'s rows, into its outputs or its parts, which `mla_merge` adds. False, and nothing done, for latents of other widths, fewer heads than are worth it, latents whose rows do not
    /// begin at 16 bytes, or a form that a block has no room for.
    ///
    /// # Safety
    /// Live device buffers of the sizes `a` gives, on the engine's stream.
    pub unsafe fn launch(&self, s: Stream, a: &Ask) -> Result<bool> {
        let Some((_, k)) = self.forms.iter().find(|f| f.0 == a.widths && a.heads >= FEWEST_HEADS && a.lat.0.is_multiple_of(16) && a.lat.1.is_multiple_of(8))
        else {
            return Ok(false);
        };
        launch!(k, [(a.heads as u32).div_ceil(heads(a.widths.0)), a.rows as u32, a.splits as u32], [256, 1, 1], smem smem(a.widths), s;
            a.qa, a.lat.0, a.lat.1 as i32, a.tab.0, a.tab.1 as i64, a.sel, a.cnt, a.olat, a.part, a.tmax, a.heads, a.scale, a.splits, a.sinks, a.window)?;
        Ok(true)
    }

    /// The attention of `a`'s rows with its sinks, the rotary taken off and the output in its order, as `v4_attn_scores`, `v4_attn_soft` and `v4_attn_out` leave it. A row's tokens are cut into `V4_PARTS` whatever
    /// the number of rows, and as many rows go in a launch as the room holds the parts of. False, and nothing done, where it holds none, the heads are fewer than are worth it, or a block has
    /// no room for the kernel.
    ///
    /// # Safety
    /// As `launch`.
    pub unsafe fn entries(&self, s: Stream, a: &Entries) -> Result<bool> {
        let Some(v4) = &self.v4 else { return Ok(false) };
        let most = a.room / (V4_PARTS as usize * (V4_HEAD + 2));
        if most == 0 || a.heads < FEWEST_HEADS {
            return Ok(false);
        }
        let ((ring, cap, kt, kts), (cache, ct, cts), (sel, cnt, k), (n, hpg, first)) = (a.ring, a.cache, a.picks, a.order);
        // (row r's of an array of the rows, `each` bytes apart; 0: no such array)
        let at = |p: u64, r: usize, each: usize| if p == 0 { 0 } else { p + (r * each) as u64 };
        for r in (0..a.rows).step_by(most) {
            let (rows, heads) = (most.min(a.rows - r) as u32, a.heads as usize);
            let (pos, picks, counts) = (at(a.pos, r, 4), at(sel, r, k as usize * 4), at(cnt, r, 4));
            launch!(v4, [(a.heads as u32).div_ceil(32), rows, V4_PARTS as u32], [256, 1, 1], smem V4_SMEM, s;
                at(a.q, r, heads * V4_HEAD * 2), ring, cap, at(kt, r, kts as usize * 4), kts, cache, at(ct, r, cts as usize * 4), cts, picks, counts, k, pos, a.part, a.heads, V4_PARTS, a.window, a.ratio, a.scale, a.last)?;
            launch!(self.v4_merge, [rows, a.heads as u32, 1], [256, 1, 1], s;
                a.part, a.sink, pos, a.rotary.0, a.rotary.1, a.out, n, a.heads, hpg, V4_PARTS, first + r as i32)?;
        }
        Ok(true)
    }
}

/// attncheck's rows over latents in pages: every position, a window and picked tokens, with and without a sink a head, read whole and in eight parts, at 40 and 64 query heads. Every head of every row is held
/// to the sums in fp64 by itself, the kernel of a head a block stands beside it, a row of no tokens is zeros, the bits of a row alone are those it has beside others, and a latent read from the place beside its
/// own has to be seen. False where one of these is not so, or where a GPU that takes the tiles has no room for one of them.
#[cfg(feature = "dev")]
pub(crate) fn check(dev: &Dev, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    if crate::dev::smem64() {
        println!("     the attention over latents in tiles: not on a GPU whose blocks have 64 KiB");
        return Ok(true);
    }
    use crate::dev::Buf;
    // (each row's tokens: none, one, a tile's and one more, and several tiles in every part)
    const COUNTS: [usize; 6] = [0, 1, 33, 300, 1_291, 2_049];
    const TMAX: usize = 2_064;
    // The distance of a head's values from the exact ones, a share of their size: far below the 0.2% that the rounding of the attention's output to bf16 leaves.
    const OFF: f64 = 2e-5;
    let tiles = MlaTiles::new(dev)?;
    let (before, merge) = (dev.typed::<crate::kt::mla_attn>()?, dev.typed::<crate::kt::mla_merge>()?);
    before.allow_smem(super::mla_smem(dev)?)?;
    let f32s = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 4)?;
        b.write(0, v)?;
        Ok(b)
    };
    let ints = |v: &[i32]| -> Result<Buf> {
        let b = Buf::new(4 * v.len())?;
        b.write(0, v)?;
        Ok(b)
    };
    let (mut ok, room, takes) = (true, dev.smem_optin()?, class_takes(dev.cc, dev.sms));
    // (what, the latent's channels and the scores', heads, whether the tokens are picked, the window, whether there are sinks)
    let shapes: [(&str, (usize, usize), usize, bool, usize, bool); 6] = [
        ("every position, 576 channels", (512, 576), 64, false, 0, false),
        ("picked tokens, 512 channels", (512, 512), 64, true, 0, false),
        ("a window of 500 with a sink a head, 576 channels", (512, 576), 64, false, 500, true),
        ("picked tokens, 576 channels, 40 heads", (512, 576), 40, true, 0, false),
        ("a window of 500, 1,088 channels", (1_024, 1_088), 64, false, 500, false),
        ("picked tokens with a sink a head, 1,088 channels, 40 heads", (1_024, 1_088), 40, true, 0, true),
    ];
    for (what, (kr, ks), nh, picked, window, sinks) in shapes {
        if let Some((held, line)) = super::no_room(smem((kr as i32, ks as i32)), room, takes) {
            println!("{line} latents, {what}");
            ok &= held;
            continue;
        }
        let (m, blocks) = (COUNTS.len(), TMAX / 16);
        // (queries so wide that the scores spread by about 1.3)
        let scale = 1.0 / (ks as f32).sqrt();
        let wide = 2.0 / (scale * (ks as f32).sqrt());
        let lat = rnd(TMAX * ks, -2.0, 2.0);
        // (fp32 queries, as the product that makes them leaves them)
        let q: Vec<f32> = rnd(m * nh * ks, -wide, wide).into_iter().zip(rnd(m * nh * ks, 0.99, 1.01)).map(|(x, y)| x * (y + 1.7e-4)).collect();
        let sink = rnd(nh, 0.0, 4.0);
        let tab: Vec<i32> = (0..blocks).map(|b| (blocks - 1 - b) as i32).collect();
        // (a row's picks: every third token and the next, in order, as many as it has)
        let list = |i: usize| -> Vec<usize> {
            let n = COUNTS[i];
            if picked {
                (0..TMAX).filter(|t| t % 3 != 1 || n > TMAX * 2 / 3).take(n).collect()
            } else {
                (if window > 0 { n.saturating_sub(window) } else { 0 }..n).collect()
            }
        };
        let place = |t: usize| tab[t / 16] as usize * 16 + t % 16;
        let mut want = vec![Vec::new(); m * nh];
        for (i, want) in want.chunks_mut(nh).enumerate() {
            let tokens = list(i);
            for (h, want) in want.iter_mut().enumerate() {
                let qr = &q[(i * nh + h) * ks..][..ks];
                let sc: Vec<f64> = tokens
                    .iter()
                    .map(|&t| qr.iter().zip(&lat[place(t) * ks..][..ks]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64)
                    .collect();
                let most = sc.iter().cloned().fold(f64::MIN, f64::max);
                let (mut o, mut sum) = (vec![0f64; kr], if sinks { (sink[h] as f64 - most).exp() } else { 0.0 });
                for (&t, x) in tokens.iter().zip(&sc) {
                    let e = (x - most).exp();
                    sum += e;
                    o.iter_mut().zip(&lat[place(t) * ks..][..kr]).for_each(|(o, v)| *o += e * *v as f64);
                }
                o.iter_mut().for_each(|x| *x = if tokens.is_empty() { 0.0 } else { *x / sum });
                *want = o;
            }
        }
        let bits = |v: &[f32]| v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
        let (lb, lf) = (Buf::new(lat.len() * 2)?, Buf::new(lat.len() * 2)?);
        lb.write(0, &bits(&lat))?;
        // (one token's latent that the longest row reads, in place of it the one after it)
        let mut moved = lat.clone();
        moved.copy_within(place(2_003) * ks..(place(2_003) + 1) * ks, place(2_002) * ks);
        lf.write(0, &bits(&moved))?;
        let (tb, sb) = (ints(&tab)?, f32s(&sink)?);
        let picks: Vec<i32> = (0..m).flat_map(|i| list(i).into_iter().map(|t| t as i32).chain(std::iter::repeat(0)).take(TMAX)).collect();
        for splits in [1usize, 8] {
            // The rows `of` in one launch, by the tiles or by the kernel before them.
            let run = |of: &[usize], lat: u64, tiled: bool| -> Result<Vec<f32>> {
                let pick = |x: &[f32], w: usize| of.iter().flat_map(|&i| x[i * w..][..w].iter().copied()).collect::<Vec<f32>>();
                let (qb, cb) = (f32s(&pick(&q, nh * ks))?, ints(&of.iter().map(|&i| COUNTS[i] as i32).collect::<Vec<i32>>())?);
                let sel = ints(&of.iter().flat_map(|&i| picks[i * TMAX..][..TMAX].iter().copied()).collect::<Vec<i32>>())?;
                let (out, part) = (Buf::zeroed(of.len() * nh * kr * 4)?, Buf::zeroed(of.len() * nh * splits * (kr + 2) * 4)?);
                let a = Ask {
                    qa: qb.ptr,
                    lat: (lat, ks),
                    tab: (tb.ptr, 0),
                    sel: if picked { sel.ptr } else { 0 },
                    cnt: cb.ptr,
                    olat: out.ptr,
                    part: part.ptr,
                    tmax: TMAX as i32,
                    rows: of.len() as i32,
                    heads: nh as i32,
                    widths: (kr as i32, ks as i32),
                    scale,
                    splits: splits as i32,
                    sinks: if sinks { sb.ptr } else { 0 },
                    window: window as i32,
                };
                // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
                unsafe {
                    if tiled {
                        if !tiles.launch(dev.stream, &a)? {
                            return crate::ffi::err("the tiles do not take these latents");
                        }
                    } else {
                        let tile = 256i32;
                        launch!(before, [nh as u32, of.len() as u32, splits as u32], [256, 1, 1], smem ((ks as i32 + 2 * tile) * 4) as u32, dev.stream;
                            a.qa, a.lat.0, a.lat.1 as i32, a.tab.0, 0i64, a.sel, a.cnt, a.olat, a.part, a.tmax, a.heads, kr as i32, ks as i32, scale, a.splits, tile, a.sinks, a.window)?;
                    }
                    if splits > 1 {
                        launch!(merge, [nh as u32, of.len() as u32, 1], [256, 1, 1], dev.stream; a.part, a.olat, a.heads, kr as i32, a.splits, a.sinks)?;
                    }
                }
                dev.sync()?;
                let mut got = vec![0f32; of.len() * nh * kr];
                out.read(0, &mut got)?;
                Ok(got)
            };
            // The head of a row furthest from its exact values, a share of their size.
            let furthest = |got: &[f32]| -> f64 {
                let off = |(i, want): (usize, &Vec<f64>)| {
                    let (mut e, mut w) = (0f64, 0f64);
                    for (g, x) in got[i * kr..][..kr].iter().zip(want) {
                        e += (*g as f64 - x).powi(2);
                        w += x * x;
                    }
                    match (e / w).sqrt() {
                        off if off.is_nan() && e == 0.0 => 0.0,
                        off if off.is_nan() => f64::INFINITY,
                        off => off,
                    }
                };
                want.iter().enumerate().map(off).fold(0f64, f64::max)
            };
            let all: Vec<usize> = (0..m).collect();
            let got = run(&all, lb.ptr, true)?;
            let (off, old, fault) = (furthest(&got), furthest(&run(&all, lb.ptr, false)?), furthest(&run(&all, lf.ptr, true)?));
            let mut differ = 0;
            for i in 0..m {
                differ += run(&[i], lb.ptr, true)?.iter().zip(&got[i * nh * kr..]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            }
            let held = off <= OFF && fault > OFF && differ == 0;
            ok &= held;
            println!(
                "{} latents, {what}, {m} rows of {nh} heads in {splits} parts: the furthest head {off:.2e} (bound {OFF:.1e}; a head a block {old:.2e}), with a latent read beside its place {fault:.2e} ({}), {differ} \
                 values of the rows alone not the bits beside others",
                if held { "ok  " } else { "FAIL" },
                if fault > OFF { "seen" } else { "NOT SEEN" }
            );
        }
    }
    times(dev, &tiles, (&before, &merge), rnd)?;
    Ok(check_entries(dev, &tiles, rnd)? && ok)
}

/// The times of two released shapes' rows, those of a step (8 parts a row) and of a prompt's pass (one), by the tiles and by the kernel of a head a block.
#[cfg(feature = "dev")]
fn times(
    dev: &Dev,
    tiles: &MlaTiles,
    (before, merge): (&crate::kt::mla_attn, &crate::kt::mla_merge),
    rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>,
) -> Result<()> {
    use crate::dev::Buf;
    // (the latent's channels and the scores', heads, the window (0: none) and a row's tokens)
    const SHAPES: [((i32, i32), i32, i32, usize); 2] = [((1_024, 1_088), 64, 513, 2_048), ((512, 576), 128, 0, 2_048)];
    for (widths, nh, window, tokens) in SHAPES {
        let (kr, ks) = widths;
        let latents = rnd(tokens * ks as usize, -1.0, 1.0);
        let lat = Buf::new(latents.len() * 2)?;
        lat.write(0, &latents.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
        for (rows, splits) in [(1usize, 8i32), (16, 8), (512, 1)] {
            let cells = rows * nh as usize;
            let (qa, cnt) = (Buf::new(cells * ks as usize * 4)?, Buf::new(rows * 4)?);
            qa.write(0, &rnd(cells * ks as usize, -1.0, 1.0))?;
            cnt.write(0, &vec![tokens as i32; rows])?;
            let (out, part) = (Buf::zeroed(cells * kr as usize * 4)?, Buf::zeroed(cells * splits as usize * (kr as usize + 2) * 4)?);
            let a = Ask {
                qa: qa.ptr,
                lat: (lat.ptr, ks as usize),
                tab: (0, 0),
                sel: 0,
                cnt: cnt.ptr,
                olat: out.ptr,
                part: part.ptr,
                tmax: tokens as i32,
                rows: rows as i32,
                heads: nh,
                widths,
                scale: 0.1,
                splits,
                sinks: 0,
                window,
            };
            // (the median of five times eight launches)
            let time = |tiled: bool| -> Result<f64> {
                let mut us = Vec::new();
                for _ in 0..5 {
                    dev.sync()?;
                    let at = std::time::Instant::now();
                    for _ in 0..8 {
                        // SAFETY: buffers made here of the sizes the kernels read and write, let go after a synchronize.
                        unsafe {
                            if !(tiled && tiles.launch(dev.stream, &a)?) {
                                let tile = 256i32;
                                launch!(before, [nh as u32, rows as u32, splits as u32], [256, 1, 1], smem ((ks + 2 * tile) * 4) as u32, dev.stream;
                                    a.qa, a.lat.0, a.lat.1 as i32, 0u64, 0i64, 0u64, a.cnt, a.olat, a.part, a.tmax, nh, kr, ks, a.scale, splits, tile, 0u64, window)?;
                            }
                            if splits > 1 {
                                launch!(merge, [nh as u32, rows as u32, 1], [256, 1, 1], dev.stream; a.part, a.olat, nh, kr, splits, 0u64)?;
                            }
                        }
                    }
                    dev.sync()?;
                    us.push(at.elapsed().as_secs_f64() * 1e6 / 8.0);
                }
                us.sort_by(f64::total_cmp);
                Ok(us[2])
            };
            let (now, then) = (time(true)?, time(false)?);
            println!("time of latents of {kr}, {nh} heads, a window of {window}, {tokens} tokens: {rows} rows in {splits} parts: tiles {now:.0} us, a head a block {then:.0} us");
        }
    }
    Ok(())
}

/// `check`'s rows over a window of 128 and picked entries (`MlaTiles::entries`): their outputs with the rotary on again, held to the sums in fp64 and beside the three kernels before, whose distance from them
/// this may not pass by more than a hundredth; a row alone gives the bits it has beside others, a padding row zeros, and a window's latent read from the place beside its own has to be seen.
#[cfg(feature = "dev")]
fn check_entries(dev: &Dev, tiles: &MlaTiles, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    use crate::dev::Buf;
    const HEADS: usize = 64;
    const HPG: usize = 8;
    const WINDOW: usize = 128;
    const PICKS: usize = 256;
    const ENTRIES: usize = 512;
    const LMAX: usize = WINDOW + PICKS;
    // (each row's position, -1 a padding row's, and the entries it picked)
    const ROWS: [(i32, usize); 5] = [(0, 0), (90, 20), (-1, 0), (700, 150), (2_030, 256)];
    // The distance of a head's values from the exact ones, a share of their size: the rounding of the output to bf16, twice for the rotary's channels, and what the kernels before leave.
    const OFF: f64 = 0.006;
    if let Some((held, line)) = super::no_room(V4_SMEM, dev.smem_optin()?, class_takes(dev.cc, dev.sms)) {
        println!("{line} a window and picked entries");
        return Ok(held);
    }
    let (row, positions) = (HEADS * V4_HEAD, 2_048usize);
    let bits = |v: &[f32]| v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
    let up = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 2)?;
        b.write(0, &bits(v))?;
        Ok(b)
    };
    let ints = |v: &[i32]| -> Result<Buf> {
        let b = Buf::new(4 * v.len())?;
        b.write(0, v)?;
        Ok(b)
    };
    let f32s = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(4 * v.len())?;
        b.write(0, v)?;
        Ok(b)
    };
    let scale = (V4_HEAD as f32).powf(-0.5);
    // (the window's ring of 160 places, the entries, the queries, the sinks and the rotary)
    let (cap, ring, cache) = (160usize, rnd(160 * V4_HEAD, -2.0, 2.0), rnd(ENTRIES * V4_HEAD, -2.0, 2.0));
    let (q, sink) = (rnd(ROWS.len() * row, -2.0, 2.0), rnd(HEADS, 0.0, 4.0));
    let angle = |i: usize| ((i / 32) as f64 * 10_000f64.powf(-((i % 32) as f64) / 32.0)).sin_cos();
    let (cs, sn): (Vec<f32>, Vec<f32>) = (0..positions * 32).map(|i| (angle(i).1 as f32, angle(i).0 as f32)).unzip();
    let picks: Vec<i32> = ROWS.iter().flat_map(|&(_, n)| (0..PICKS).map(move |j| if j < n { (j * 2) as i32 } else { 0 })).collect();
    let mut want = vec![vec![0f64; V4_HEAD]; ROWS.len() * HEADS];
    for (i, want) in want.iter_mut().enumerate() {
        let (t, h, p) = (i / HEADS, i % HEADS, ROWS[i / HEADS].0);
        if p < 0 {
            continue;
        }
        let first = (p + 1 - WINDOW as i32).max(0);
        let keys: Vec<&[f32]> = (first..=p)
            .map(|k| &ring[k as usize % cap * V4_HEAD..][..V4_HEAD])
            .chain(picks[t * PICKS..][..ROWS[t].1].iter().map(|&e| &cache[e as usize * V4_HEAD..][..V4_HEAD]))
            .collect();
        let qr = &q[t * row + h * V4_HEAD..][..V4_HEAD];
        let sc: Vec<f64> = keys.iter().map(|k| k.iter().zip(qr).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64).collect();
        let most = sc.iter().cloned().fold(sink[h] as f64, f64::max);
        let sum = sc.iter().map(|x| (x - most).exp()).sum::<f64>() + (sink[h] as f64 - most).exp();
        for (k, x) in keys.iter().zip(&sc) {
            let e = (x - most).exp() / sum;
            want.iter_mut().zip(*k).for_each(|(o, v)| *o += e * *v as f64);
        }
        for (j, x) in want[V4_HEAD - 64..].chunks_mut(2).enumerate() {
            let at = p as usize * 32 + j;
            let (c, s) = (cs[at] as f64, -(sn[at] as f64));
            (x[0], x[1]) = (x[0] * c - x[1] * s, x[0] * s + x[1] * c);
        }
    }
    let (scores, soft, last) = (dev.typed::<crate::kt::v4_attn_scores>()?, dev.typed::<crate::kt::v4_attn_soft>()?, dev.typed::<crate::kt::v4_attn_out>()?);
    let mut moved = ring.clone();
    moved.copy_within(2_000 % cap * V4_HEAD..(2_000 % cap + 1) * V4_HEAD, 1_999 % cap * V4_HEAD);
    let (rb, rf, eb, sb, cb, nb) = (up(&ring)?, up(&moved)?, up(&cache)?, f32s(&sink)?, f32s(&cs)?, f32s(&sn)?);
    // The rows `of` in one call, by the tiles or by the kernels before them: each row's heads one after another.
    let run = |of: &[usize], ring: u64, tiled: bool| -> Result<Vec<f32>> {
        let n = of.len();
        let qb = up(&of.iter().flat_map(|&t| q[t * row..][..row].iter().copied()).collect::<Vec<f32>>())?;
        let (pb, kb) = (ints(&of.iter().map(|&t| ROWS[t].0).collect::<Vec<i32>>())?, ints(&of.iter().map(|&t| ROWS[t].1 as i32).collect::<Vec<i32>>())?);
        let sel = ints(&of.iter().flat_map(|&t| picks[t * PICKS..][..PICKS].iter().copied()).collect::<Vec<i32>>())?;
        // (room for the parts of two rows, so that the rows take more than one launch)
        let room = 2 * V4_PARTS as usize * (V4_HEAD + 2);
        let (part, den, out) = (Buf::zeroed((HEADS * room).max(n * HEADS * LMAX) * 4)?, Buf::zeroed(n * HEADS * 4)?, Buf::zeroed(n * row * 2)?);
        let a = Entries {
            q: qb.ptr,
            rows: n,
            heads: HEADS as i32,
            ring: (ring, cap as i32, 0, 0),
            cache: (eb.ptr, 0, 0),
            picks: (sel.ptr, kb.ptr, PICKS as i32),
            pos: pb.ptr,
            window: WINDOW as i32,
            ratio: 4,
            last: 0,
            scale,
            sink: sb.ptr,
            rotary: (cb.ptr, nb.ptr),
            out: out.ptr,
            order: (n as i32, HPG as i32, 0),
            part: part.ptr,
            room,
        };
        // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
        unsafe {
            if !tiled {
                let (s, h, l, k) = (dev.stream, HEADS as i32, LMAX as i32, PICKS as i32);
                launch!(scores, [n as u32, LMAX.div_ceil(32) as u32, HEADS.div_ceil(16) as u32], [256, 1, 1], s;
                    a.q, ring, cap as i32, 0u64, 0i64, eb.ptr, 0u64, 0i64, sel.ptr, kb.ptr, k, pb.ptr, part.ptr, h, l, a.window, a.ratio, scale, 0u64)?;
                launch!(soft, [n as u32, HEADS.div_ceil(8) as u32, 1], [256, 1, 1], s; part.ptr, sb.ptr, den.ptr, pb.ptr, kb.ptr, h, l, a.window, a.ratio, 0u64)?;
                launch!(last, [n as u32, HEADS as u32, 1], [256, 1, 1], s;
                    part.ptr, den.ptr, ring, cap as i32, 0u64, 0i64, eb.ptr, 0u64, 0i64, sel.ptr, kb.ptr, k, pb.ptr, cb.ptr, nb.ptr, out.ptr, n as i32, h, HPG as i32, l, a.window, a.ratio, 0i32, 0u64)?;
            } else if !tiles.entries(dev.stream, &a)? {
                return crate::ffi::err("the tiles do not take these rows");
            }
        }
        dev.sync()?;
        let mut got = vec![0u16; n * row];
        out.read(0, &mut got)?;
        // (the grouped low rank's order: a group's heads of every row, then the next group's)
        let of_head = |i: usize| (i % HEADS / HPG * n + i / HEADS) * HPG + i % HEADS % HPG;
        Ok((0..n * HEADS).flat_map(|i| got[of_head(i) * V4_HEAD..][..V4_HEAD].iter().map(|v| f32::from_bits((*v as u32) << 16))).collect())
    };
    // (the furthest head, and the size of all heads' distances)
    let off = |got: &[f32]| -> (f64, f64) {
        let one = |(i, want): (usize, &Vec<f64>)| {
            let (mut e, mut w) = (0f64, 0f64);
            for (g, x) in got[i * V4_HEAD..][..V4_HEAD].iter().zip(want) {
                e += (*g as f64 - x).powi(2);
                w += x * x;
            }
            if e == 0.0 {
                0.0
            } else if (e / w).is_finite() {
                (e / w).sqrt()
            } else {
                f64::INFINITY
            }
        };
        let each: Vec<f64> = want.iter().enumerate().map(one).collect();
        (each.iter().cloned().fold(0f64, f64::max), each.iter().map(|x| x * x).sum::<f64>().sqrt())
    };
    let all: Vec<usize> = (0..ROWS.len()).collect();
    let got = run(&all, rb.ptr, true)?;
    let ((most, size), (before, old), (fault, _)) = (off(&got), off(&run(&all, rb.ptr, false)?), off(&run(&all, rf.ptr, true)?));
    let mut differ = 0;
    for &t in &all {
        differ += run(&[t], rb.ptr, true)?.iter().zip(&got[t * row..]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    }
    let held = most <= OFF && size <= 1.01 * old && fault > OFF && differ == 0;
    println!(
        "{} latents of a window of {WINDOW} and picked entries, {} rows of {HEADS} heads: the furthest head {most:.2e} (bound {OFF:.1e}; the kernels before {before:.2e}), all heads {size:.3e} (before {old:.3e}, at most a hundredth \
         more), with a latent read beside its place {fault:.2e} ({}), {differ} values of the rows alone not the bits beside others",
        if held { "ok  " } else { "FAIL" },
        ROWS.len(),
        if fault > OFF { "seen" } else { "NOT SEEN" }
    );
    Ok(held)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latents_are_read_in_tiles_only_on_the_gpus_that_take_them() {
        assert!(class_takes((9, 0), 114) && class_takes((9, 0), 132));
        assert!(!class_takes((9, 0), 92) && !class_takes((8, 9), 142) && !class_takes((12, 0), 188));
    }

    #[test]
    fn a_block_over_latents_fits_the_shared_memory_of_the_gpus_that_take_it() {
        // (227 KiB a block on every NVIDIA GPU of 80 GB and more; the kernel asserts the same)
        assert!(WIDTHS.iter().all(|&w| smem(w) <= 227 << 10) && V4_SMEM == smem(WIDTHS[0]));
        assert_eq!(WIDTHS.map(|w| heads(w.0)), [32, 32, 16]);
    }
}
