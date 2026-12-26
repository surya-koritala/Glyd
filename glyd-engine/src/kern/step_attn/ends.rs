//! attncheck's rows whose window reaches as far after them as before them (`AttnArgs::two`), as the rows of a block draft model read each other: the tiles of kernels/step_attn.cu held to the sums in fp64, and to
//! both ends of the window.
//!
//! A key just past an end of a window of hundreds is a small part of a row's sum, so one read there by mistake is not seen among random keys. Here such a key is made the one the row's queries ask for most: with the
//! right window its row is what it was, and with that end one key further, which is the planted fault, every key head of the row is another. Each end by itself, of a block's first row and of its last, where a
//! window ends at the last row there is and where it ends before it, with the keys in pages, and in a ring that wraps inside the window, and at either end of it.

use super::{Slots, StepTiles, FEW_ROOM, PLACES};
use crate::dev::{Buf, Dev};
use crate::dynamic::attn::AttnArgs;
use crate::ffi::{err, Result};

/// The distance of one head's values from the exact ones, a share of their size, as `super::check` has it.
const OFF: f64 = 0.006;

/// Where the keys of a case are.
#[derive(Clone, Copy, PartialEq)]
enum Held {
    /// In pages, each sequence's through its slot's table, three of them in a launch.
    Pages,
    /// One sequence's in a ring of as many places as its window and its block need.
    Ring,
}

/// A head's width, the query heads, the key heads, the window, the rows of a block, the first one's position, and where the keys are.
type Case = (usize, usize, usize, usize, usize, usize, Held);
const CASES: [Case; 8] = [
    (128, 32, 8, 2_048, 16, 2_500, Held::Pages),
    // (320 places: the ring begins again inside the window; at its first key; behind its last)
    (128, 32, 8, 300, 16, 700, Held::Ring),
    (128, 32, 8, 300, 16, 939, Held::Ring),
    (128, 32, 8, 300, 16, 944, Held::Ring),
    // (a window that ends before the block's last row)
    (128, 32, 8, 6, 16, 100, Held::Pages),
    // (more rows than a block of the kernel has room for beside five query heads a key head)
    (64, 20, 4, 300, 16, 1_000, Held::Pages),
    (256, 16, 4, 300, 8, 700, Held::Ring),
    (512, 16, 2, 300, 4, 700, Held::Ring),
];

/// The faults: which end is one key further than it is.
#[derive(Clone, Copy, PartialEq)]
enum End {
    Before,
    After,
}

/// How a launch says the window: its keys, and what is added to the rows' positions and to their last keys.
type Said = (usize, i32, i32);

/// All of `CASES`, with the keys cut as a step of many rows has them and as one of a few has. False where a head is not the exact sums', a sequence's rows are others beside other sequences, or a fault is not seen.
pub(super) fn check(dev: &Dev, tiles: &mut StepTiles, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    let mut ok = true;
    for (case, few) in CASES.into_iter().flat_map(|x| [(x, 0), (x, usize::MAX)]) {
        (tiles.few, tiles.both) = (few, 1);
        ok &= one(dev, tiles, rnd, case)?;
    }
    Ok(ok)
}

fn up(v: &[f32]) -> Result<Buf> {
    let b = Buf::new(v.len() * 2)?;
    b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
    Ok(b)
}

fn ints(v: &[i32]) -> Result<Buf> {
    let b = Buf::new(4 * v.len())?;
    b.write(0, v)?;
    Ok(b)
}

fn one(dev: &Dev, tiles: &StepTiles, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>, (d, nq, nk, window, block, start, held): Case) -> Result<bool> {
    let ring = held == Held::Ring;
    let what = format!(
        "{nq} query heads of {d} over {nk}, a window of {window} on both sides of a row, blocks of {block}, the keys in {}",
        if ring { "a ring" } else { "pages" }
    );
    if !tiles.forms.iter().any(|f| f.d as usize == d) {
        println!("     a step's rows of {what}: no room for them in this GPU's blocks");
        return Ok(true);
    }
    // (each sequence's first row; the second one's window is not full yet)
    let starts = if ring { vec![start] } else { vec![start, 3, start - start / 3] };
    let (g, w, row, scale) = (nq / nk, nk * d, nq * d, (d as f32).powf(-0.5));
    // (a place for the key after a block's last too)
    let pages = starts.iter().map(|s| (s + block + 1).div_ceil(16)).collect::<Vec<usize>>();
    let tlen = pages.iter().copied().max().unwrap_or(1);
    let cap = if ring { (window + block + 1).next_multiple_of(16) } else { 16 * pages.iter().sum::<usize>() };
    let place = |seq: usize, p: usize| if ring { p % cap } else { cap - 16 * (1 + pages[..seq].iter().sum::<usize>() + p / 16) + p % 16 };
    let tab = (0..starts.len())
        .flat_map(|i| (0..tlen).map(move |b| (i, b)))
        .map(|(i, b)| if b < pages[i] { place(i, 16 * b) as i32 / 16 } else { 0 })
        .collect::<Vec<i32>>();
    let rows = (0..starts.len()).flat_map(|i| (0..block).map(move |j| (i, j))).collect::<Vec<(usize, usize)>>();
    let wide = 2.0 / (scale * (d as f32).sqrt());
    let (keys, values, q) = (rnd(cap * w, -2.0, 2.0), rnd(cap * w, -2.0, 2.0), rnd(rows.len() * row, -wide, wide));
    // the keys row t reads, from the first to the last
    let of = |t: usize| {
        let (seq, j) = rows[t];
        let p = starts[seq] + j;
        ((p + 1).saturating_sub(window), (starts[seq] + block - 1).min(p + window - 1))
    };
    let exact = |t: usize, h: usize| -> Vec<f64> {
        let (from, to) = of(t);
        let at = |p: usize| (place(rows[t].0, p) * nk + h / g) * d;
        let sc = (from..=to)
            .map(|p| q[t * row + h * d..][..d].iter().zip(&keys[at(p)..][..d]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64)
            .collect::<Vec<f64>>();
        let most = sc.iter().copied().fold(f64::MIN, f64::max);
        let (mut o, mut sum) = (vec![0f64; d], 0.0);
        for (i, x) in sc.iter().enumerate() {
            let e = (x - most).exp();
            sum += e;
            o.iter_mut().zip(&values[at(from + i)..][..d]).for_each(|(o, v)| *o += e * *v as f64);
        }
        o.iter().map(|x| x / sum).collect()
    };
    let want = (0..rows.len() * nq).map(|i| exact(i / nq, i % nq)).collect::<Vec<Vec<f64>>>();
    let off = |got: &[u16], t: usize, h: usize| -> f64 {
        let (e, s) =
            got.iter().zip(&want[t * nq + h]).fold((0f64, 0f64), |(e, s), (g, x)| (e + (f32::from_bits((*g as u32) << 16) as f64 - x).powi(2), s + x * x));
        if (e / s).is_nan() {
            f64::INFINITY
        } else {
            (e / s).sqrt()
        }
    };
    let part = Buf::zeroed(rows.len() * nq * FEW_ROOM.max(PLACES) * (d + 2) * 4)?;
    let tb = ints(&tab)?;
    // the outputs of the rows from..to over keys and values at `kv`, the window said as `said`
    let run = |(from, to): (usize, usize), kv: (&Buf, &Buf), (window, own, last): Said| -> Result<Vec<u16>> {
        let of = &rows[from..to];
        let pos = |by: i32, at: &dyn Fn(usize, usize) -> usize| ints(&of.iter().map(|&(i, j)| at(i, j) as i32 + by).collect::<Vec<i32>>());
        let (qb, out) = (up(&q[from * row..to * row])?, Buf::zeroed(of.len() * row * 2)?);
        let (qpos, kpos, slots) = (pos(own, &|i, j| starts[i] + j)?, pos(last, &|i, _| starts[i] + block - 1)?, pos(0, &|i, _| i)?);
        // (a part that no launch writes is no number)
        part.fill_async(0xff, dev.stream)?;
        let a = AttnArgs {
            d: d as i32,
            n: of.len() as i32,
            nq: nq as i32,
            nk: nk as i32,
            window: window as i32,
            two: 1,
            cap: cap as i32,
            os: row as i32,
            S: PLACES as i32,
            q_scale: 1.0,
            eps: 1e-6,
            scale,
            sl2: crate::dynamic::attn::sl2(scale),
            qo: qb.ptr,
            kc: kv.0.ptr,
            vc: kv.1.ptr,
            qpos: qpos.ptr,
            kpos: kpos.ptr,
            part: part.ptr,
            out: out.ptr,
            ..AttnArgs::default()
        };
        // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
        let taken =
            unsafe { tiles.launch(dev.stream, &a, (!ring).then_some(Slots { slots: slots.ptr, tab: tb.ptr, stride: tlen, several: true, apart: 1 }), None)? };
        dev.sync()?;
        if !taken {
            return err(format!("a step's rows of {what}: the kernel does not take them"));
        }
        let mut got = vec![0u16; of.len() * row];
        out.read(0, &mut got)?;
        Ok(got)
    };
    let head = |got: &[u16], t: usize, h: usize| off(&got[t * row + h * d..][..d], t, h);
    let right: Said = (window, 0, 0);
    let (kb, vb) = (up(&keys)?, up(&values)?);
    let step = run((0, rows.len()), (&kb, &vb), right)?;
    let far = (0..rows.len() * nq).map(|i| head(&step, i / nq, i % nq)).fold(0f64, f64::max);
    // (rows whose values are not the step's bits: each sequence's alone)
    let mut differ = 0;
    for at in (0..rows.len()).step_by(block) {
        let alone = run((at, at + block), (&kb, &vb), right)?;
        differ += (0..block).filter(|j| alone[j * row..][..row] != step[(at + j) * row..][..row]).count();
    }
    let mut ends = Vec::new();
    for (t, name) in [(0, "first"), (block - 1, "last")] {
        let ((from, to), last) = (of(t), starts[0] + block - 1);
        for end in [End::Before, End::After] {
            // (the key just past this end, and the launch that reads it: one key further back; the key after the last there is; or one further on where the window ends before)
            let (at, wrong): (usize, Said) = match end {
                End::Before => (from - 1, (window + 1, -1, 0)),
                End::After if to == last => (to + 1, (window, 0, 1)),
                End::After => (to + 1, (window + 1, 1, 0)),
            };
            let (mut k, mut v) = (keys.clone(), values.clone());
            for h in 0..nk {
                let to = (place(0, at) * nk + h) * d;
                for c in 0..d {
                    k[to + c] = crate::muse::bf((0..g).map(|i| q[t * row + (h * g + i) * d + c]).sum::<f32>() * 9.0 * scale);
                    v[to + c] = 4.0;
                }
            }
            let (k, v) = (up(&k)?, up(&v)?);
            let (is, not) = (run((0, rows.len()), (&k, &v), right)?, run((0, rows.len()), (&k, &v), wrong)?);
            let still = (0..nq).map(|h| head(&is, t, h)).fold(0f64, f64::max);
            // (the key head whose queries are the least moved by it, each by the most of its queries)
            let moved = (0..nk).map(|h| (0..g).map(|i| head(&not, t, h * g + i)).fold(0f64, f64::max)).fold(f64::INFINITY, f64::min);
            ends.push((name, if end == End::Before { "before" } else { "after" }, still, moved));
        }
    }
    let held = far <= OFF && differ == 0 && ends.iter().all(|x| x.2 <= OFF && x.3 > OFF);
    let ends = ends.iter().map(|(row, side, still, moved)| {
        format!(
            "{row} row, the key just {side} its window: {still:.1e} from the exact values, {moved:.1e} where it is read ({})",
            if *moved > OFF { "seen" } else { "NOT SEEN" }
        )
    });
    println!(
        "{} a step's {} rows of {what}, in {} parts at most: the furthest head {far:.2e} (bound {OFF:.1e}), {differ} rows not the bits their sequence has alone; {}",
        if held { "ok  " } else { "FAIL" },
        rows.len(),
        tiles.cut_of(&AttnArgs { two: 1, window: window as i32, n: rows.len() as i32, ..AttnArgs::default() }).map_or(0, |c| c.places),
        ends.collect::<Vec<_>>().join("; ")
    );
    Ok(held)
}
