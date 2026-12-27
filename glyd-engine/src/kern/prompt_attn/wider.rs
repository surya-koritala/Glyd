//! attncheck's prompts of the attentions that only the warp kernels took before: rows that read by a mask, scores with a bias by distance, heads of 192 with values narrower than they are (`PromptTiles::more`).
//! Every row of every head is held to the sums in fp64 by itself; the rows cut into passes give the whole pass's bits; what each form is for has to be seen where it is wrong; and the time of a long prompt's
//! pass, and of a step's rows, stands beside that of the kernels before.

use super::{more, smem, Scores, FAR, MIX};
use crate::dev::{Buf, Dev};
use crate::dynamic::attn::{sl2, AttnArgs, KernAttn, PromptSums, SPLITS};
use crate::ffi::{Lib, Result};
use crate::kern::step_attn::{class_takes, places_of, Slots, StepTiles};

/// Which keys the rows read, and how they score them.
#[derive(Clone, Copy, PartialEq)]
enum Reads {
    Every,
    /// The blocks of so many positions that a mask of the row and key head holds: so many that its bits choose, its own, and the first one.
    Blocks(usize, usize),
    /// A bias by distance over so many.
    Bias(usize),
}

/// What, a head's width, its values' width, the query heads, the key heads, the window, whether there is a sink a query head, which keys the rows read, and the keys of a tile.
type Shape = (&'static str, usize, usize, usize, usize, usize, bool, Reads, u32);

const SHAPES: [Shape; 8] = [
    ("16 query heads of 192 over 4, values of 128", 192, 128, 16, 4, 0, false, Reads::Every, 32),
    ("16 query heads of 192 over 2, values of 128, a window of 128, a sink each", 192, 128, 16, 2, 128, true, Reads::Every, 32),
    ("32 query heads of 128 over 2, blocks of 128 positions by a mask", 128, 128, 32, 2, 0, false, Reads::Blocks(128, 4), 32),
    ("8 query heads of 128 over 2, blocks of 8 positions by a mask, a sink each", 128, 128, 8, 2, 0, true, Reads::Blocks(8, 30), 32),
    ("4 query heads of 64 over 4, positions by a mask", 64, 64, 4, 4, 0, false, Reads::Blocks(1, 200), 64),
    ("8 query heads of 64 over 1, blocks of 16 positions by a mask, a window of 700", 64, 64, 8, 1, 700, false, Reads::Blocks(16, 20), 64),
    ("18 query heads of 128 over 2, a bias over 1,024 distances, a sink each", 128, 128, 18, 2, 0, true, Reads::Bias(1_024), 32),
    ("4 query heads of 64 over 4, a window of 1,000, a bias over 40 distances", 64, 64, 4, 4, 1_000, false, Reads::Bias(40), 64),
];

/// The shapes timed, those of released models' layers: the query heads, the key heads, a head's width and its values', the window, and which keys the rows read.
const TIMED: [(&str, usize, usize, usize, usize, usize, Reads); 5] = [
    ("64 query heads of 128 over 4, 17 blocks of 128 positions by a mask", 64, 4, 128, 128, 0, Reads::Blocks(128, 15)),
    ("36 query heads of 128 over 4, a bias over 1,024 distances", 36, 4, 128, 128, 0, Reads::Bias(1_024)),
    ("36 query heads of 128 over 4, a window of 1,024, a bias over 1,024 distances", 36, 4, 128, 128, 1_024, Reads::Bias(1_024)),
    ("64 query heads of 192 over 4, values of 128", 64, 4, 192, 128, 0, Reads::Every),
    ("64 query heads of 192 over 8, values of 128, a window of 128", 64, 8, 192, 128, 128, Reads::Every),
];

const TAU: (f32, f32) = (0.1, 700.0);

/// The masks of `n` rows from position `start` on, a row's key heads one after another: `words` words each.
fn masks(start: usize, n: usize, nk: usize, (block, some, words): (usize, usize, usize)) -> Vec<u32> {
    let mut mask = vec![0u32; n * nk * words];
    let mut state = 0x2545_f491_4f6c_dd1du64;
    for t in 0..n {
        for j in 0..nk {
            let last = (start + t) / block;
            let mut set = |b: usize| mask[(t * nk + j) * words + b / 32] |= 1 << (b % 32);
            set(0);
            set(last);
            for _ in 0..some {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                set((state >> 20) as usize % (last + 1));
            }
        }
    }
    mask
}

pub(super) fn up(v: &[f32]) -> Result<Buf> {
    let b = Buf::new(v.len().max(1) * 2)?;
    if !v.is_empty() {
        b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
    }
    Ok(b)
}

/// The numbers of 0 .. n in as many threads as the computer has.
fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let (threads, f) = (std::thread::available_parallelism().map_or(8, |x| x.get()), &f);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let parts: Vec<_> = (0..threads).map(|p| s.spawn(move || (p..n).step_by(threads).map(|i| (i, f(i))).collect::<Vec<_>>())).collect();
        parts.into_iter().flat_map(|p| p.join().expect("a row's sums")).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

pub(super) fn check(dev: &Dev, k: &mut KernAttn, lib: &Lib, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    const ROWS: usize = 340;
    const CUTS: [usize; 4] = [0, 5, 133, ROWS];
    // The distance of one row's values from the exact ones, a share of their size: the probabilities' rounding to bf16 and the output's.
    const OFF: f64 = 0.006;
    let room = dev.smem_optin()?;
    // (the forms as a whole Hopper GPU has them, on any GPU that has the shared memory: its own table is put back at the end)
    let mut tiles = match super::PromptTiles::made(dev)? {
        Some(t) => t,
        None => {
            println!("     a prompt's rows by a mask, with a bias or with narrow values: not on a GPU whose blocks have {room} bytes");
            return Ok(!class_takes(dev.cc, dev.sms));
        }
    };
    let mut ok = true;
    for (what, d, dv, nq, nk, window, sinks, reads, keys) in SHAPES {
        let by = match reads {
            Reads::Every => Scores::Plain,
            Reads::Blocks(..) => Scores::Mask,
            Reads::Bias(_) => Scores::Bias,
        };
        assert!(smem(d as u32, 1, 4, keys, false) + more(4, keys, by) <= room);
        for start in [0usize, 2_900] {
            let (cap, g, scale) = (start + ROWS, nq / nk, (d as f32).powf(-0.5));
            // (queries so wide that the scores spread by about 1.3: a row reads hundreds of its keys)
            let wide = 2.0 / (scale * (d as f32).sqrt());
            let (q, kk, mut vv, sink) = (rnd(ROWS * nq * d, -wide, wide), rnd(cap * nk * d, -2.0, 2.0), rnd(cap * nk * d, -2.0, 2.0), rnd(nq, 0.0, 4.0));
            vv.chunks_mut(d).for_each(|v| v[dv..].fill(0.0));
            let (block, some) = if let Reads::Blocks(b, n) = reads { (b, n) } else { (1, 0) };
            let words = if by == Scores::Mask { cap.div_ceil(32 * block) } else { 0 };
            let mask = if words > 0 { masks(start, ROWS, nk, (block, some, words)) } else { vec![0u32] };
            let far = if let Reads::Bias(n) = reads { n } else { 0 };
            let (mixes, bank) = (rnd(ROWS * nq * MIX, -1.0, 1.0), rnd(MIX * far, -0.6, 0.6));
            let exact = |i: usize| -> Vec<f64> {
                let (t, h) = (i / nq, i % nq);
                let (p, kv, qr) = (start + t, h / g, &q[i * d..][..d]);
                let first = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
                let tau = if far > 0 { 1.0 + TAU.0 as f64 * ((p + 1) as f64 / TAU.1 as f64).max(1.0).ln() } else { 0.0 };
                let score = |j: usize| {
                    if words > 0 && mask[(t * nk + kv) * words + j / block / 32] >> (j / block % 32) & 1 == 0 {
                        return f64::NEG_INFINITY;
                    }
                    let dot: f64 = qr.iter().zip(&kk[(j * nk + kv) * d..][..d]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let r = p - j;
                    let bias = if r < far { (0..MIX).map(|m| mixes[i * MIX + m] as f64 * bank[m * far + r] as f64).sum::<f64>() * tau } else { 0.0 };
                    dot * scale as f64 + bias
                };
                let sc: Vec<f64> = (first..=p).map(score).collect();
                let most = sc.iter().cloned().fold(f64::MIN, f64::max);
                let (mut o, mut sum) = (vec![0f64; dv], if sinks { (sink[h] as f64 - most).exp() } else { 0.0 });
                for (j, x) in sc.iter().enumerate().filter(|x| x.1.is_finite()) {
                    let e = (x - most).exp();
                    sum += e;
                    o.iter_mut().zip(&vv[((first + j) * nk + kv) * d..][..dv]).for_each(|(o, v)| *o += e * *v as f64);
                }
                o.iter_mut().for_each(|x| *x /= sum);
                o
            };
            let want = each(ROWS * nq, exact);
            let furthest = |got: &[u16]| -> f64 {
                let off = |(i, want): (usize, &Vec<f64>)| {
                    let (mut e, mut w) = (0f64, 0f64);
                    for (g, x) in got[i * dv..][..dv].iter().zip(want) {
                        e += (f32::from_bits((*g as u32) << 16) as f64 - x).powi(2);
                        w += x * x;
                    }
                    if (e / w).is_nan() {
                        f64::INFINITY
                    } else {
                        (e / w).sqrt()
                    }
                };
                want.iter().enumerate().map(off).fold(0f64, f64::max)
            };
            let (qb, kb, vb, sb, pb) = (up(&q)?, up(&kk)?, up(&vv)?, up(&sink)?, Buf::new(4 * ROWS)?);
            pb.write(0, &(start as i32..cap as i32).collect::<Vec<i32>>())?;
            let (mb, rb, bb) = (Buf::new(4 * mask.len())?, up(&mixes)?, up(&bank)?);
            mb.write(0, &mask)?;
            let a = AttnArgs {
                d: d as i32,
                dv: dv as i32,
                n: ROWS as i32,
                nq: nq as i32,
                nk: nk as i32,
                window: window as i32,
                cap: cap as i32,
                os: (nq * dv) as i32,
                stride: (nq * MIX) as i32,
                S: SPLITS as i32,
                q_scale: 1.0,
                eps: 1e-6,
                scale,
                sl2: sl2(scale),
                qo: qb.ptr,
                kc: kb.ptr,
                vc: vb.ptr,
                kpos: pb.ptr,
                sink: if sinks { sb.ptr } else { 0 },
                pick: if words > 0 { mb.ptr } else { 0 },
                pblock: block as i32,
                pwords: words as i32,
                rel: if far > 0 { rb.ptr } else { 0 },
                rtab: bb.ptr,
                drel: MIX as i32,
                rext: far as i32,
                ls_alpha: if far > 0 { TAU.0 } else { 0.0 },
                ls_floor: TAU.1,
                ..AttnArgs::default()
            };
            let run = |k: &KernAttn, a: &AttnArgs, cuts: &[usize]| -> Result<Vec<u16>> {
                let out = Buf::zeroed(ROWS * nq * dv * 2)?;
                for c in cuts.windows(2) {
                    let at = |p: u64, row: usize| if p == 0 { 0 } else { p + (c[0] * row) as u64 };
                    let piece = AttnArgs {
                        n: (c[1] - c[0]) as i32,
                        qo: at(a.qo, 2 * nq * d),
                        out: at(out.ptr, 2 * nq * dv),
                        kpos: at(a.kpos, 4),
                        pick: at(a.pick, 4 * nk * words),
                        rel: at(a.rel, 2 * nq * MIX),
                        ..*a
                    };
                    // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
                    unsafe { k.prompt(lib, dev.stream, &piece, start + c[0], PromptSums::Any)? };
                }
                dev.sync()?;
                let mut got = vec![0u16; ROWS * nq * dv];
                out.read(0, &mut got)?;
                Ok(got)
            };
            // (each form's own mistake: the mask of the row before, the bias of the distance beside, the values of the token beside)
            let wrong = match by {
                Scores::Mask => AttnArgs { pick: mb.ptr, n: a.n - 1, qo: a.qo + (2 * nq * d) as u64, kpos: a.kpos + 4, ..a },
                Scores::Bias => AttnArgs { rtab: bb.ptr + 2, ..a },
                Scores::Plain => AttnArgs { vc: vb.ptr + (2 * nk * d) as u64, n: a.n - 1, ..a },
            };
            let own = k.tiles.replace(tiles);
            let taken = k.tiles.as_ref().is_some_and(|t| t.takes_wider(&a));
            let (whole, cut) = (run(k, &a, &[0, ROWS])?, run(k, &a, &CUTS)?);
            // (a mistaken pass of a row less stands one row on in the outputs where the first row was left out)
            let fault = {
                let mut got = run(k, &wrong, &[0, wrong.n as usize])?;
                if by == Scores::Mask {
                    got.rotate_right(nq * dv);
                    got[..nq * dv].copy_from_slice(&whole[..nq * dv]);
                } else if by == Scores::Plain {
                    let at = (ROWS - 1) * nq * dv;
                    got[at..].copy_from_slice(&whole[at..]);
                }
                furthest(&got)
            };
            tiles = std::mem::replace(&mut k.tiles, own).expect("the forms put in a moment ago");
            let before = {
                let own = k.tiles.take();
                let got = furthest(&run(k, &a, &[0, ROWS])?);
                k.tiles = own;
                got
            };
            let (off, differ) = (furthest(&whole), whole.iter().zip(&cut).filter(|(x, y)| x != y).count());
            let held = taken && off <= OFF && fault > OFF && differ == 0;
            ok &= held;
            println!(
                "{} a prompt's rows {start} to {} of {what}, every row of every head alone: the furthest {off:.2e} (bound {OFF:.1e}; the kernels before {before:.2e}), {} {fault:.2e} ({}), cut into {} passes \
                 {differ} values not the whole's bits{}",
                if held { "ok  " } else { "FAIL" },
                cap - 1,
                match by {
                    Scores::Mask => "with the mask of the row before",
                    Scores::Bias => "with the bias of the distance beside",
                    Scores::Plain => "with the values of the token beside",
                },
                if fault > OFF { "seen" } else { "NOT SEEN" },
                CUTS.len() - 1,
                if taken { "" } else { "; NOT TAKEN" }
            );
        }
    }
    let own = k.tiles.replace(tiles);
    times(dev, k, lib, rnd)?;
    k.tiles = own;
    Ok(ok)
}

/// The microseconds of a run: the median of five times eight of them.
pub(super) fn median(dev: &Dev, run: &dyn Fn() -> Result<()>) -> Result<f64> {
    let mut us = Vec::new();
    for _ in 0..5 {
        dev.sync()?;
        let at = std::time::Instant::now();
        for _ in 0..8 {
            run()?;
        }
        dev.sync()?;
        us.push(at.elapsed().as_secs_f64() * 1e6 / 8.0);
    }
    us.sort_by(f64::total_cmp);
    Ok(us[2])
}

pub(super) fn ints(v: &[i32]) -> Result<Buf> {
    let b = Buf::new(4 * v.len().max(1))?;
    b.write(0, v)?;
    Ok(b)
}

/// The time of a step over an indexer's picks, 16 query heads of 256 over 2 with their gates, whose rows all read every token of theirs: 16 sequences of about 2,000 tokens, each with its own token and three guesses,
/// by the tiles, which read a sequence's keys once for the four, and by the picks' kernel, which reads them for each.
fn picked(dev: &Dev, steps: &StepTiles, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<()> {
    const D: usize = 256;
    const TOKENS: usize = 2_048;
    let picks = crate::kern::picks::Picks::load(dev)?;
    for (users, each) in [(16usize, 4usize), (16, 1), (1, 4), (1, 1)] {
        let (rows, nq, nk, blocks) = (users * each, 16usize, 2usize, TOKENS / 16);
        let (q, keys) = (up(&rnd(rows * nq * 2 * D, -1.0, 1.0))?, up(&rnd(users * TOKENS * nk * D, -1.0, 1.0))?);
        let last = |r: usize| (TOKENS - 64 + r % each) as i32;
        let all = |f: &dyn Fn(usize) -> Vec<i32>| ints(&(0..rows).flat_map(f).collect::<Vec<i32>>());
        let table = |u: usize| (0..blocks).map(|b| (u * blocks + b) as i32).collect::<Vec<i32>>();
        let (pos, cnt, slots) = (all(&|r| vec![last(r)])?, all(&|r| vec![last(r) + 1])?, all(&|r| vec![(r / each) as i32])?);
        let (sel, own) = (all(&|_| (0..TOKENS as i32).collect())?, all(&|r| table(r / each))?);
        let tabs = ints(&(0..users).flat_map(table).collect::<Vec<i32>>())?;
        let (part, out) = (Buf::zeroed(places_of(rows) * nq * (D + 2) * 4)?, Buf::zeroed(rows * nq * D * 2)?);
        let (gate, scale) = (q.ptr + 2 * D as u64, crate::kern::picks::scale_log2());
        let ask = crate::kern::picks::Ask {
            q: q.ptr,
            qs: nq * D,
            gate: q.ptr,
            gs: nq * 2 * D,
            kc: keys.ptr,
            vc: keys.ptr,
            tab: own.ptr,
            ts: blocks,
            sel: sel.ptr,
            cnt: cnt.ptr,
            tmax: TOKENS,
            out: out.ptr,
            os: nq * D,
            nq,
            nk,
            part: part.ptr,
            rows,
        };
        let a = AttnArgs {
            d: D as i32,
            n: rows as i32,
            nq: nq as i32,
            nk: nk as i32,
            cap: (users * TOKENS) as i32,
            os: (nq * D) as i32,
            gs: (nq * 2 * D) as i32,
            g_step: 2 * D as i32,
            S: SPLITS as i32,
            sl2: scale,
            qo: q.ptr,
            kc: keys.ptr,
            vc: keys.ptr,
            kpos: pos.ptr,
            part: part.ptr,
            out: out.ptr,
            gate,
            ..AttnArgs::default()
        };
        let of = Slots { slots: slots.ptr, tab: tabs.ptr, stride: blocks, several: false, apart: 1 };
        // SAFETY (each): live buffers of the sizes the kernels read and write; the stream orders the launches and is synchronized before they are let go.
        let tiled = median(dev, &|| unsafe { steps.launch(dev.stream, &a, Some(of), None).map(|took| assert!(took, "a step's rows of heads of 256")) })?;
        let before = median(dev, &|| unsafe { picks.run(dev.stream, &ask) })?;
        println!("time a step of {users} sequences of 2,000 tokens, {each} rows each, an indexer's picks that are every token: tiles {tiled:.0} us, the kernel of the picks {before:.0} us");
    }
    Ok(())
}

/// The time of a prompt's pass of 1,024 rows after so many tokens, and of a step of 32 sequences that each have so many, by the tiles and by the kernels before: the median of five times some launches.
fn times(dev: &Dev, k: &mut KernAttn, lib: &Lib, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<()> {
    const ROWS: usize = 1_024;
    const USERS: usize = 32;
    let steps = StepTiles::load(dev)?;
    if let Some(steps) = &steps {
        picked(dev, steps, rnd)?;
    }
    for (what, nq, nk, d, dv, window, reads) in TIMED {
        for start in [0usize, 7_168, 31_744] {
            let (cap, scale) = (start + ROWS, (d as f32).powf(-0.5));
            let (block, some) = if let Reads::Blocks(b, n) = reads { (b, n) } else { (1, 0) };
            let words = if some > 0 { cap.div_ceil(32 * block) } else { 0 };
            let far = if let Reads::Bias(n) = reads { n.min(FAR) } else { 0 };
            let some_rows = |v: Vec<f32>, n: usize| -> Vec<f32> { v.iter().copied().cycle().take(n).collect() };
            let (q, keys) = (up(&some_rows(rnd(1 << 20, -1.0, 1.0), ROWS * nq * d))?, up(&some_rows(rnd(1 << 20, -1.0, 1.0), cap * nk * d))?);
            let (mixes, bank, pos) = (up(&rnd(ROWS * nq * MIX, -1.0, 1.0))?, up(&rnd(MIX * FAR, -0.6, 0.6))?, Buf::new(4 * ROWS)?);
            let (mask, out) = (Buf::new(4 * (ROWS * nk * words).max(1))?, Buf::zeroed(ROWS * nq * dv * 2)?);
            mask.write(0, &if words > 0 { masks(start, ROWS, nk, (block, some, words)) } else { vec![0u32] })?;
            pos.write(0, &(start as i32..cap as i32).collect::<Vec<i32>>())?;
            let a = AttnArgs {
                d: d as i32,
                dv: dv as i32,
                n: ROWS as i32,
                nq: nq as i32,
                nk: nk as i32,
                window: window as i32,
                cap: cap as i32,
                os: (nq * dv) as i32,
                stride: (nq * MIX) as i32,
                S: SPLITS as i32,
                q_scale: 1.0,
                eps: 1e-6,
                scale,
                sl2: sl2(scale),
                qo: q.ptr,
                kc: keys.ptr,
                vc: keys.ptr,
                kpos: pos.ptr,
                out: out.ptr,
                pick: if words > 0 { mask.ptr } else { 0 },
                pblock: block as i32,
                pwords: words as i32,
                rel: if far > 0 { mixes.ptr } else { 0 },
                rtab: bank.ptr,
                drel: MIX as i32,
                rext: far as i32,
                ..AttnArgs::default()
            };
            // SAFETY (each): live buffers of the sizes the kernels read and write; the stream orders the launches and is synchronized before they are let go.
            let tiled = median(dev, &|| unsafe { k.prompt(lib, dev.stream, &a, start, PromptSums::Any) })?;
            let own = k.tiles.take();
            let before = median(dev, &|| unsafe { k.prompt(lib, dev.stream, &a, start, PromptSums::Any) })?;
            k.tiles = own;
            println!("time a prompt's pass of {ROWS} rows after {start} tokens, {what}: tiles {tiled:.0} us, the kernels before {before:.0} us");
            // (a step: every sequence at the last position, all over the same keys, a table a sequence)
            let Some(steps) = &steps else { continue };
            let blocks = cap.div_ceil(16);
            let (slots, last) = (ints(&(0..USERS as i32).collect::<Vec<i32>>())?, ints(&[cap as i32 - 1; USERS])?);
            let tabs = ints(&(0..USERS).flat_map(|_| 0..blocks as i32).collect::<Vec<i32>>())?;
            let part = Buf::zeroed(places_of(USERS) * nq * (d + 2) * 4)?;
            // (the masks of the prompt's last rows, whose blocks are of the whole text)
            let pick = if words > 0 { mask.ptr + (4 * (ROWS - USERS) * nk * words) as u64 } else { 0 };
            let a = AttnArgs { n: USERS as i32, kpos: last.ptr, part: part.ptr, tab: tabs.ptr, tstride: blocks as i64, pick, ..a };
            let of = Slots { slots: slots.ptr, tab: tabs.ptr, stride: blocks, several: false, apart: 1 };
            // SAFETY: as above.
            let tiled = median(dev, &|| unsafe { steps.launch(dev.stream, &a, Some(of), None).map(|took| assert!(took, "a step's rows of {what}")) })?;
            let before = median(dev, &|| unsafe { k.decode(dev.stream, &a) })?;
            println!("time a step of {USERS} sequences of {cap} tokens, {what}: tiles {tiled:.0} us, the kernels before {before:.0} us");
        }
    }
    Ok(())
}
