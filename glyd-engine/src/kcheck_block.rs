//! `glyd-engine blockdraftcheck [--plant conv|walk|sure|beside|draws]`: a block draft model's kernels (kernels/block_draft.cu) against the CPU reference's definitions
//! (src/runtime/reference/mtp.rs) on made-up values: the convolutions of both sides at several widths, taps, groups and counts of rows (blocks of a pass one after
//! another, the last one cut short), each value bf16 of the reference's sum or the one beside it; and the tokens chosen among pairs for several sequences in
//! one launch, with every candidate's score. `--plant conv` gives the kernel the other side of the weights, `--plant walk` another token before the first rows,
//! `--plant beside` each sequence a wrong token before its rows, `--plant sure` leaves a candidate out of the sums, and `--plant draws` gives
//! each row its number a row later: each must fail.

use crate::dev::{Buf, Dev};
use crate::ffi::{err, Result};
use crate::kern::block_draft::best_takes;
use crate::kern::{Kern, KernBlockDraft, TOPK};
use crate::runtime::kinds::{BlockConv, PairPick};
use crate::runtime::reference::mtp::{block_conv, pair_scores};
use crate::runtime::reference::Params;

/// The largest difference of a value from the reference's, in units of bf16's last place at it: a rounding of a sum that differs in its last fp32 places.
const ULPS: f32 = 1.0;
/// The largest difference of a score, relative to the largest term's size: sums of up to a rank's products in another order.
const SCORE: f32 = 1e-5;
/// The largest relative difference of a row's sum over its candidates, whose exponentials are of scores as far apart as `SCORE` lets them be.
const SURE: f64 = 1e-3;

fn bf16(x: f32) -> f32 {
    f32::from_bits((x.to_bits().wrapping_add(0x7fff + ((x.to_bits() >> 16) & 1))) & 0xffff_0000)
}

fn words(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| (x.to_bits() >> 16) as u16).collect()
}

/// Values of about `size`, bf16, from a seed.
struct Values(u64);

impl Values {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    fn some(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n).map(|_| bf16(self.next() * size)).collect()
    }
}

fn held(v: &[f32]) -> Result<Buf> {
    let b = Buf::new(2 * v.len())?;
    b.write(0, &words(v))?;
    Ok(b)
}

/// One form of the convolutions, both sides over `n` rows of blocks of `block`: the largest difference in units of the last place, and how many values differ.
fn conv(dev: &Dev, k: &KernBlockDraft, r: &mut Values, c: BlockConv, (d, n, block): (usize, usize, usize), plant: bool) -> Result<(f32, usize)> {
    let x: Vec<f32> = r.some(n * d, 2.0);
    let base = r.some(2 * c.taps * d, 1.0);
    let width = 2 * c.taps * d / c.group;
    let own = r.some(n * width, 0.5);
    let (gx, gb, gw, gy) = (held(&x)?, held(&base)?, held(&own)?, Buf::zeroed(2 * n * d)?);
    let (mut worst, mut apart) = (0f32, 0usize);
    for side in 0..2 {
        let given = if plant { 1 - side } else { side };
        // SAFETY: live buffers of the sizes the kernel reads and writes; the stream is synchronized before they are read.
        unsafe { k.conv(dev.stream, &c, given, (gx.ptr, gw.ptr, gb.ptr), gy.ptr, n, d, block)? };
        dev.sync()?;
        let mut got = vec![0u16; n * d];
        gy.read(0, &mut got)?;
        for at in (0..n).step_by(block) {
            let rows = |v: &[f32], w: usize| v[at * w..n.min(at + block) * w].chunks(w).map(<[f32]>::to_vec).collect::<Vec<_>>();
            let want = block_conv(&c, &base, side, &rows(&own, width), &rows(&x, d))?;
            for (t, row) in want.iter().enumerate() {
                for (i, &w) in row.iter().enumerate() {
                    let g = f32::from_bits((got[(at + t) * d + i] as u32) << 16);
                    let w = bf16(w);
                    // (a value near zero is the difference of larger terms: the last place of the terms' size, 2^-8 of a sixteenth)
                    let place = f32::from_bits((w.abs().max(0.0625).to_bits() & 0x7f80_0000).wrapping_sub(7 << 23));
                    apart += (g != w) as usize;
                    worst = worst.max((g - w).abs() / place);
                }
            }
        }
    }
    Ok((worst, apart))
}

/// The sequences whose guessing rows a launch chooses the tokens of, `rows` in all: of the first the half of them, of the second one, of the third the rest. Each its first row and how many.
fn sequences(rows: usize) -> Vec<(usize, usize)> {
    let a = rows.div_ceil(2);
    [(0, a), (a, 1), (a + 1, rows.saturating_sub(a + 1))].into_iter().filter(|x| x.0 < rows && x.1 > 0).collect()
}

/// The lists of the sequences `of` as the kernel reads them, with the token before each one's first row: every second one's named by its row among those of a step.
fn lists(of: &[(usize, usize)], last: &[u32]) -> Result<Buf> {
    let mut v: Vec<i32> = of.iter().flat_map(|x| [x.0 as i32, x.1 as i32]).collect();
    v.extend(last.iter().enumerate().map(|(i, &t)| if i % 2 == 0 { t as i32 } else { -1 - i as i32 }));
    v.extend(last.iter().enumerate().map(|(i, &t)| if i % 2 == 0 { 0 } else { t as i32 }));
    let b = Buf::new(4 * v.len())?;
    b.write(0, &v)?;
    Ok(b)
}

/// Where in `lists` the sequences' rows are, the tokens before them, and the step's.
fn at(b: &Buf, n: usize) -> (u64, u64, u64) {
    (b.ptr, b.ptr + 8 * n as u64, b.ptr + 12 * n as u64)
}

/// The `top` candidates of each of `rows` rows of `vocab` logits, by the kernel that a drafter's pass has them by (`Dyn::block_pairs`).
///
/// # Safety
/// Live device buffers of the sizes said.
unsafe fn candidates(dev: &Dev, kern: &Kern, k: &KernBlockDraft, (logits, vocab, rows): (u64, usize, usize), top: usize, to: (u64, u64)) -> Result<()> {
    match best_takes(vocab, top) {
        true => k.best(dev.stream, logits, vocab, rows, top, to),
        false => kern.topk_rows(dev.stream, logits, vocab as i32, rows as u32, to.0, to.1),
    }
}

/// One form of the choice among pairs over `rows` rows of `vocab` logits, of several sequences in one launch: the largest relative difference of a score, whether every token is the reference's,
/// in how many rows it is not the row's largest logit, and the largest relative difference of a row's sum over its candidates. `plant`: the walk's fault; `short`: the sum's, a candidate left out;
/// `beside`: the sequences', each with a wrong token before its rows.
fn pairs(
    dev: &Dev,
    kern: &Kern,
    k: &KernBlockDraft,
    r: &mut Values,
    p: PairPick,
    (vocab, rows): (usize, usize),
    (plant, short, beside): (bool, bool, bool),
) -> Result<(f32, bool, usize, f64)> {
    let logits: Vec<f32> = (0..rows * vocab).map(|_| 4.0 * r.next()).collect();
    let (h, before, after) = (r.some(rows * p.rank, 1.0), r.some(vocab * p.rank, 0.5), r.some(vocab * p.rank, 0.5));
    let of = sequences(rows);
    let last: Vec<u32> = (0..of.len() as u32).map(|i| 7 + 11 * i).collect();
    let mut given = last.clone();
    if plant {
        given.iter_mut().for_each(|t| *t += 1);
    }
    if beside {
        given.rotate_left(1);
    }
    let told = lists(&of, &given)?;
    let gl = Buf::new(4 * logits.len())?;
    gl.write(0, &logits)?;
    let (cand, val) = (Buf::zeroed(4 * rows * TOPK)?, Buf::zeroed(4 * rows * TOPK)?);
    let (gh, gb, ga) = (held(&h)?, held(&before)?, held(&after)?);
    let (out, scores, sums) = (Buf::zeroed(4 * rows)?, Buf::zeroed(4 * rows * p.top)?, Buf::zeroed(8 * rows)?);
    // SAFETY: live buffers of the sizes the kernels read and write; the stream is synchronized before they are read.
    unsafe {
        candidates(dev, kern, k, (gl.ptr, vocab, rows), p.top, (cand.ptr, val.ptr))?;
        let state = if p.state { gh.ptr } else { 0 };
        let (tables, to) = ((gb.ptr, ga.ptr, vocab), (out.ptr, scores.ptr, sums.ptr));
        k.pairs(dev.stream, &p, (cand.ptr, val.ptr), state, tables, at(&told, of.len()), of.len(), to, (0, 0, 0), 0)?;
    }
    dev.sync()?;
    let (mut gt, mut gs, mut gc, mut sum) = (vec![0i32; rows], vec![0f32; rows * p.top], vec![0i32; rows * TOPK], vec![0f64; rows]);
    sums.read(0, &mut sum)?;
    out.read(0, &mut gt)?;
    scores.read(0, &mut gs)?;
    cand.read(0, &mut gc)?;
    // (the reference projects a state: the projection here is the identity)
    let one: Vec<f32> = (0..p.rank * p.rank).map(|i| (i % (p.rank + 1) == 0) as u8 as f32).collect();
    let mut w = Params::new();
    w.put("pair_hidden", &[p.rank, p.rank], one);
    w.put("pair_before", &[vocab, p.rank], before);
    w.put("pair_after", &[vocab, p.rank], after);
    let (mut worst, mut same, mut moved, mut prev, mut far) = (0f32, true, 0usize, 0u32, 0f64);
    for j in 0..rows {
        if let Some(i) = of.iter().position(|x| x.0 == j) {
            prev = last[i];
        }
        let want = pair_scores(&p, &w, &h[j * p.rank..][..p.rank], prev, &logits[j * vocab..][..vocab])?;
        let mut best = 0;
        for c in 0..p.top {
            let t = gc[j * TOPK + c] as usize;
            worst = worst.max((gs[j * p.top + c] - want[t]).abs() / want[t].abs().max(1.0));
            if want[t] > want[gc[j * TOPK + best] as usize] {
                best = c;
            }
        }
        let of = |c: usize| want[gc[j * TOPK + c] as usize] as f64;
        let all: f64 = (0..p.top - short as usize).map(|c| (of(c) - of(best)).exp()).sum();
        far = far.max((sum[j] / all - 1.0).abs());
        prev = gc[j * TOPK + best] as u32;
        same &= gt[j] == prev as i32;
        moved += (best > 0) as usize;
    }
    // (a score of a token that is no candidate is minus infinity in the reference, so a candidate list that is not its own fails above)
    Ok((worst, same, moved, far))
}

/// The same choice for replies that draw: each row's token drawn among its candidates by their scores, whose row is the kernel's own, with the number of its place (`sampler::emu::guess_of`): how many
/// tokens, sums or lists of what a token was drawn from are others than the host's, of how many. A row past the numbers takes its best score. Every sequence has an ask of its own; in every second
/// launch its first row's number is found by the place of the token before it (the sequence i's the number i), in the others it is the ask's first.
///
/// `plant`: the kernel is given each row's number a row later, a mistake that has to be seen.
fn drawn(dev: &Dev, kern: &Kern, k: &KernBlockDraft, r: &mut Values, p: PairPick, (vocab, rows): (usize, usize), plant: bool) -> Result<(usize, usize)> {
    use crate::sampler::{emu, GuessAsk, GuessList, Sampler};
    // (the place of the token that each sequence's first number is for)
    const FROM: usize = 10;
    let logits: Vec<f32> = (0..rows * vocab).map(|_| 4.0 * r.next()).collect();
    let (h, before, after) = (r.some(rows * p.rank, 1.0), r.some(vocab * p.rank, 0.5), r.some(vocab * p.rank, 0.5));
    let gl = Buf::new(4 * logits.len())?;
    gl.write(0, &logits)?;
    let (cand, val) = (Buf::zeroed(4 * rows * TOPK)?, Buf::zeroed(4 * rows * TOPK)?);
    let (gh, gb, ga) = (held(&h)?, held(&before)?, held(&after)?);
    let (out, scores, sums) = (Buf::zeroed(4 * rows)?, Buf::zeroed(4 * rows * p.top)?, Buf::zeroed(8 * rows)?);
    let of = sequences(rows);
    let told = lists(&of, &vec![7; of.len()])?;
    let (asks, points, places) =
        (Buf::zeroed(std::mem::size_of::<GuessAsk>() * of.len())?, Buf::zeroed(8 * (rows + of.len() * of.len()))?, Buf::zeroed(4 * of.len())?);
    let kept = Buf::zeroed(std::mem::size_of::<GuessList>() * rows)?;
    let (mut made, mut apart) = (0, 0);
    for (turn, base) in emu::samplings().into_iter().filter(|p| p.temperature > 0.0).enumerate() {
        // (the numbers a sequence passes over, and its draws: one fewer than its rows)
        let skip = |i: usize| if turn % 2 == 0 { 0 } else { i };
        let draws: Vec<_> = (0..of.len())
            .map(|i| {
                let s = Sampler::new(crate::sampler::Params { seed: (turn * of.len() + i) as u64, ..base.clone() }, &[]);
                s.guess_draws(FROM, 0, skip(i) + of[i].1 - 1).expect("a draw that turns on the row alone")
            })
            .collect();
        let first = |i: usize| draws[..i].iter().map(|d| d.points.len()).sum::<usize>();
        asks.write(0, &(0..of.len()).map(|i| GuessAsk { list: of[i].0 as i32, ..draws[i].ask(first(i), 1.0) }).collect::<Vec<_>>())?;
        let mut numbers: Vec<u64> = draws.iter().flat_map(|d| d.points.iter().copied()).collect();
        numbers.rotate_right(plant as usize);
        points.write(0, &numbers)?;
        places.write(0, &(0..of.len()).map(|i| (FROM - 2 + skip(i)) as i32).collect::<Vec<i32>>())?;
        // SAFETY: live buffers of the sizes the kernels read and write; the stream is synchronized before they are read.
        unsafe {
            candidates(dev, kern, k, (gl.ptr, vocab, rows), p.top, (cand.ptr, val.ptr))?;
            let state = if p.state { gh.ptr } else { 0 };
            let (tables, to) = ((gb.ptr, ga.ptr, vocab), (out.ptr, scores.ptr, sums.ptr));
            let (drawn, pos) = ((asks.ptr, points.ptr, kept.ptr), if turn % 2 == 0 { 0 } else { places.ptr });
            k.pairs(dev.stream, &p, (cand.ptr, val.ptr), state, tables, at(&told, of.len()), of.len(), to, drawn, pos)?;
        }
        dev.sync()?;
        let (mut gt, mut gs, mut gc, mut sum) = (vec![0i32; rows], vec![0f32; rows * p.top], vec![0i32; rows * TOPK], vec![0f64; rows]);
        sums.read(0, &mut sum)?;
        out.read(0, &mut gt)?;
        scores.read(0, &mut gs)?;
        cand.read(0, &mut gc)?;
        let mut from = vec![GuessList { n: -1, tok: 0, sum: 0, w: [0; TOPK], id: [0; TOPK] }; rows];
        kept.read(0, &mut from)?;
        for j in 0..rows {
            let mut row = vec![f32::NEG_INFINITY; vocab];
            (0..p.top).for_each(|c| row[gc[j * TOPK + c] as usize] = gs[j * p.top + c]);
            let i = of.iter().rposition(|x| x.0 <= j).expect("a row of a sequence");
            let (want, share, right) = match draws[i].points.get(skip(i) + j - of[i].0) {
                Some(&point) => {
                    let (mut list, at) = emu::guess_of(&row, &draws[i].ask(0, 1.0), point);
                    // (the row's other tokens stand at minus infinity: where nothing cuts the row they are on the host's list, with no weight, and on none of the kernel's)
                    list.truncate(p.top);
                    let sum = list.iter().map(|x| x.1).sum::<u64>();
                    let same = (0..list.len()).all(|k| (from[j].id[k] as u32, from[j].w[k]) == list[k]);
                    let right = same && (from[j].n as usize, from[j].tok as u32, from[j].sum) == (list.len(), list[at].0, sum);
                    (list[at].0 as i32, sum as f64 / list[at].1 as f64, right)
                }
                None => (emu::top(&row)[0].0 as i32, sum[j], from[j].n == 0),
            };
            made += 1;
            apart += (gt[j] != want || sum[j] != share || !right) as usize;
        }
    }
    Ok((apart, made))
}

/// The check: whether every line passed.
pub fn run(a: &crate::args::Args) -> Result<bool> {
    let plant = match a.flag("plant") {
        None => (false, (false, false, false), false),
        Some("conv") => (true, (false, false, false), false),
        Some("walk") => (false, (true, false, false), false),
        Some("sure") => (false, (false, true, false), false),
        Some("beside") => (false, (false, false, true), false),
        Some("draws") => (false, (false, false, false), true),
        Some(p) => return err(format!("--plant {p}: conv, walk, sure, beside or draws")),
    };
    let dev = Dev::new(0)?;
    let (kern, k) = (Kern::load(&dev)?, KernBlockDraft::load(&dev)?);
    let mut r = Values(0x2026_1225_0000_0002);
    let mut ok = true;
    for (taps, group, d, n, block) in [(2, 16, 6656, 16, 16), (2, 16, 6656, 40, 16), (1, 8, 1024, 5, 8), (3, 32, 4096, 16, 16), (4, 16, 1040, 9, 4)] {
        let (worst, apart) = conv(&dev, &k, &mut r, BlockConv { taps, group }, (d, n, block), plant.0)?;
        let good = worst <= ULPS;
        ok &= good;
        println!(
            "{} the convolutions, {taps} taps in groups of {group}, {n} rows of {d} in blocks of {block}: {apart} of {} values not the reference's bits, the farthest {worst:.2} units of the last place apart (at most {ULPS})",
            if good { "ok  " } else { "FAIL" },
            2 * n * d
        );
    }
    let forms = [(256, 16, 202_048, 15, true), (64, 16, 4096, 15, true), (40, 5, 4096, 7, true), (512, 64, 32_768, 4, true), (512, 64, 131_072, 7, false)];
    for (rank, top, vocab, rows, state) in forms {
        let (worst, same, moved, far) = pairs(&dev, &kern, &k, &mut r, PairPick { rank, top, state }, (vocab, rows), plant.1)?;
        let good = worst <= SCORE && same && moved > 0 && far <= SURE;
        ok &= good;
        println!(
            "{} the choice among pairs{}, {top} candidates at rank {rank}, {rows} rows of {vocab} for {} sequences: {} the reference's, {moved} of them not their row's largest logit, the farthest score {worst:.1e} apart (at most {SCORE:.0e}), the farthest sum {far:.1e} (at most {SURE:.0e})",
            if good { "ok  " } else { "FAIL" },
            if state { "" } else { " without the rows' states" },
            sequences(rows).len(),
            if same { "every token" } else { "NOT every token" }
        );
        let (apart, made) = drawn(&dev, &kern, &k, &mut r, PairPick { rank, top, state }, (vocab, rows), plant.2)?;
        ok &= apart == 0;
        println!("{} the same drawn for replies that draw: {apart} of {made} not the host's", if apart == 0 { "ok  " } else { "FAIL" });
    }
    println!("{} blockdraftcheck", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}
