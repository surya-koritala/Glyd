//! A part of `moecheck`: the attention over the tokens an indexer picked for each row, on the tensor cores (src/kern/picks.rs, kernels/picks.cu), held to the kernel of a warp a query head and to the host's
//! sums in fp64; that a row's bits do not depend on the rows beside it or on the block table its cache is read through; and that no pick is left out (`decides`).

use super::{floats, odd::say, rd, up_bf, Rng, Tally};
use crate::dev::{Buf, Dev, Plain};
use crate::dynamic::attn::SPLITS;
use crate::ffi::Result;
use crate::kern::picks::{Ask, Form, Picks};

const W: usize = 256;
/// The positions of the cache, a whole number of a table's blocks, and the most picks of a row.
const CTX: usize = 2048;
const MOST: usize = 1027;

fn up<T: Plain>(v: &[T]) -> Result<Buf> {
    let b = Buf::new(std::mem::size_of_val(v))?;
    b.write(0, v)?;
    Ok(b)
}

/// The values of two results that differ, of rows of `w`, by whether their row is `row`: (in it, in the others).
fn apart(a: &[u16], b: &[u16], w: usize, row: usize) -> (usize, usize) {
    let differ = a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y);
    differ.fold((0, 0), |(i, o), (at, _)| if at / w == row { (i + 1, o) } else { (i, o + 1) })
}

/// The host's sums in fp64 for one query head: its query and its gate, and the keys and the values of its picks, each a slice of W.
fn host<'a>(q: &[f32], gate: &[f32], picks: impl Iterator<Item = (&'a [f32], &'a [f32])>) -> Vec<f64> {
    let picks: Vec<(f64, &[f32])> = picks.map(|(k, v)| (k.iter().zip(q).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / 16.0, v)).collect();
    let top = picks.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = picks.iter().map(|p| (p.0 - top).exp()).sum();
    let value = |i: usize| picks.iter().map(|(x, v)| (x - top).exp() * v[i] as f64).sum::<f64>() / sum / (1.0 + (-gate[i] as f64).exp());
    (0..W).map(|i| if picks.is_empty() { 0.0 } else { value(i) }).collect()
}

/// How far a head's value may be from the host's: the roundings to bf16 of values up to 2 are a quarter of it.
const NEAR: f64 = 0.03;

/// The heads of `got` that have a value further than NEAR from the host's `want`, or one that is not a number.
fn off(got: &[u16], want: &[f64]) -> Vec<usize> {
    let far = |(g, w): (&[f32], &[f64])| !g.iter().zip(w).all(|(a, b)| (*a as f64 - b).abs() <= NEAR);
    floats(got).chunks(W).zip(want.chunks(W)).enumerate().filter(|(_, x)| far(*x)).map(|(h, _)| h).collect()
}

/// A layer's cache for `decides`: its keys and values on the host, and on the GPU with their blocks in the order of a table.
struct Cache<'a> {
    keys: &'a [f32],
    vals: &'a [f32],
    kc: u64,
    vc: u64,
    tab: u64,
}

/// That every pick is read. A head's query is the key of ONE of its row's picks, whose share is then near 1: read, the head gives that pick's value; taken from the list, the others' sum, and both are the
/// host's. The pick is the row's first, its last, the first position of a table's block and the last of one. A list that lacks its last pick, which a kernel that drops one would read, must be seen in every head.
fn decides(dev: &Dev, kern: &Picks, tally: &mut Tally, r: &mut Rng, c: &Cache, (nq, nk): (usize, usize)) -> Result<()> {
    let (s, per, w) = (dev.stream, nq / nk, nq * W);
    let rows: Vec<(usize, usize)> = [2usize, 16, 17, 33, MOST].into_iter().flat_map(|n| (0..4).map(move |place| (n, place))).collect();
    let n = rows.len();
    let (mut all, mut others, mut one) = (vec![0i32; n * MOST], vec![0i32; n * MOST], Vec::new());
    for (t, &(count, place)) in rows.iter().enumerate() {
        let edge = 16 * (r.f(0.0, (CTX / 16) as f32) as usize).min(CTX / 16 - 1) + if place == 2 { 0 } else { 15 };
        let mut order: Vec<(u32, usize)> = (0..CTX).map(|p| (if place > 1 && p == edge { 0 } else { 1 + r.f(0.0, 1.0).to_bits() }, p)).collect();
        order.sort_unstable();
        let mut of: Vec<usize> = order[..count].iter().map(|&(_, p)| p).collect();
        of.sort_unstable();
        let at = match place {
            0 => 0,
            1 => count - 1,
            _ => of.iter().position(|&p| p == edge).expect("the edge is picked"),
        };
        one.push(of[at]);
        all[t * MOST..].iter_mut().zip(&of).for_each(|(to, &p)| *to = p as i32);
        of.remove(at);
        others[t * MOST..].iter_mut().zip(&of).for_each(|(to, &p)| *to = p as i32);
    }
    let row_of = |p: usize, h: usize| (p * nk + h / per) * W;
    let q: Vec<f32> = (0..n * nq).flat_map(|x| c.keys[row_of(one[x / nq], x % nq)..][..W].to_vec()).collect();
    let gate = r.uni(n * nq * 2 * W, -3.0, 3.0);
    let (full, fewer): (Vec<i32>, Vec<i32>) = rows.iter().map(|&(c, _)| (c as i32, c as i32 - 1)).unzip();
    // (the values the GPU reads)
    let (kf, vf, qf, gf) = (floats(&super::bits(c.keys)), floats(&super::bits(c.vals)), floats(&super::bits(&q)), floats(&super::bits(&gate)));
    let sums = |sel: &[i32], count: &[i32]| -> Vec<f64> {
        let head = |x: usize| {
            let (t, h) = (x / nq, x % nq);
            let list = sel[t * MOST..][..count[t] as usize].iter().map(move |&p| row_of(p as usize, h));
            host(&qf[x * W..][..W], &gf[(2 * x + 1) * W..][..W], list.map(|p| (&kf[p..p + W], &vf[p..p + W])))
        };
        (0..n * nq).flat_map(head).collect()
    };
    let (with, less) = (sums(&all, &full), sums(&others, &fewer));
    let moves = with.chunks(W).zip(less.chunks(W)).map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)).fold(f64::INFINITY, f64::min);
    let (q_b, gate_b, all_b, others_b, full_b, fewer_b) = (up_bf(&q)?, up_bf(&gate)?, up(&all)?, up(&others)?, up(&full)?, up(&fewer)?);
    let (out, part) = (Buf::new(n * w * 2)?, Buf::new(n * nq * SPLITS * (W + 2) * 4)?);
    let mut wrong = Vec::new();
    // (a list without its last pick is told from the whole one where that pick decides: a row in 4)
    let last: Vec<usize> = (0..n * nq).filter(|x| rows[x / nq].1 == 1).collect();
    if moves < 10.0 * NEAR || last.is_empty() {
        wrong.push(format!("a pick taken away moves some head's values by {moves:.3} only"));
    }
    for (what, form) in [("the tensor cores' form", Form::of(nq, nk, true)), ("the warps' kernel", Form::Warps("the check's other side"))] {
        for (room, read) in [(0, "whole"), (part.ptr, "in parts")] {
            let run = |sel: &Buf, cnt: &Buf| -> Result<Vec<usize>> {
                out.fill_async(0xff, s)?;
                part.fill_async(0xff, s)?;
                let a = Ask {
                    q: q_b.ptr,
                    qs: w,
                    gate: gate_b.ptr,
                    gs: 2 * w,
                    kc: c.kc,
                    vc: c.vc,
                    tab: c.tab,
                    ts: 0,
                    sel: sel.ptr,
                    cnt: cnt.ptr,
                    tmax: MOST,
                    out: out.ptr,
                    os: w,
                    nq,
                    nk,
                    part: room,
                    rows: n,
                };
                // SAFETY: the buffers above, of the sizes the kernels read and write.
                unsafe { kern.run_as(s, &a, form)? };
                dev.sync()?;
                Ok(off(&rd(&out, n * w)?, if std::ptr::eq(sel, &others_b) { &less } else { &with }))
            };
            let (a, b, dropped) = (run(&all_b, &full_b)?, run(&others_b, &fewer_b)?, run(&all_b, &fewer_b)?);
            if !a.is_empty() || !b.is_empty() {
                let first = a.first().or(b.first()).map_or((0, 0, 0), |x| (rows[x / nq].0, rows[x / nq].1, x % nq));
                wrong.push(format!(
                    "{what}, picks read {read}: {} heads not the host's with the pick that decides and {} without it, the first of them (picks, place, head) {first:?}",
                    a.len(),
                    b.len()
                ));
            }
            if last.iter().any(|x| !dropped.contains(x)) {
                wrong.push(format!("{what}, picks read {read}: a list without its last pick is not seen in every head"));
            }
        }
    }
    let (heads, seen) = (n * nq, last.len());
    say(
        tally,
        format!(
            "no pick is left out, {nq} heads over {nk}: {heads} heads that one pick decides, with it and without it; a dropped last pick seen in {seen} heads"
        ),
        &wrong,
    );
    Ok(())
}

pub(super) fn check(dev: &Dev, tally: &mut Tally) -> Result<()> {
    let (kern, s) = (Picks::load(dev)?, dev.stream);
    let warps = Form::Warps("the check's other side");
    let mut r = Rng(0x2026_1224_0000_0003);
    for (shape, (nk, per)) in [(2usize, 8usize), (2, 12), (1, 1), (3, 5), (4, 7), (1, 9), (2, 16)].into_iter().enumerate() {
        let (nq, n) = (nk * per, 17usize);
        let w = nq * W;
        let form = Form::of(nq, nk, true);
        let mut wrong = Vec::new();
        // each row's picks, ascending: none, a part of a step of 16, whole steps and one more, and many
        let counts: Vec<usize> = (0..n).map(|t| [0, 1, 2, 9, 15, 16, 17, 33, 512, MOST][(t + shape) % 10]).collect();
        let mut sel = vec![0i32; n * MOST];
        for (t, &c) in counts.iter().enumerate() {
            // (a random rule of the positions: the c first of an order by a hash)
            let mut order: Vec<(u32, i32)> = (0..CTX as i32).map(|p| (r.f(0.0, 1.0).to_bits(), p)).collect();
            order.sort_unstable();
            let mut of: Vec<i32> = order[..c].iter().map(|&(_, p)| p).collect();
            of.sort_unstable();
            sel[t * MOST..][..c].copy_from_slice(&of);
        }
        let (keys, vals) = (r.uni(CTX * nk * W, -2.0, 2.0), r.uni(CTX * nk * W, -2.0, 2.0));
        // (a query has a part of one of its picks' keys, more of it from head to head, so that some heads' probabilities are uneven)
        let mut q = r.uni(n * w, -2.0, 2.0);
        for (at, row) in q.chunks_mut(W).enumerate() {
            let (t, h) = (at / nq, at % nq);
            if counts[t] > 0 {
                let p = sel[t * MOST + at % counts[t]] as usize;
                row.iter_mut().zip(&keys[(p * nk + h / per) * W..]).for_each(|(v, k)| *v += (h % 4) as f32 * 0.25 * k);
            }
        }
        let gate = r.uni(n * nq * 2 * W, -3.0, 3.0);
        let (keys_b, vals_b, q_b, gate_b) = (up_bf(&keys)?, up_bf(&vals)?, up_bf(&q)?, up_bf(&gate)?);
        let count: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
        let (sel_b, cnt_b, out, part) = (up(&sel)?, up(&count)?, Buf::new(n * w * 2)?, Buf::new(n * nq * SPLITS * (W + 2) * 4)?);
        // the same cache behind a table of its blocks in another order: one for all, then one a row
        let blocks = CTX / 16;
        let table: Vec<i32> = (0..blocks).map(|b| (b * 37 % blocks) as i32).collect();
        let moved = |v: &[f32]| {
            let mut to = vec![0f32; v.len()];
            v.chunks(16 * nk * W).zip(&table).for_each(|(b, &at)| to[at as usize * 16 * nk * W..][..b.len()].copy_from_slice(b));
            to
        };
        let (keys_t, vals_t, tables) = (up_bf(&moved(&keys))?, up_bf(&moved(&vals))?, up(&table.repeat(n))?);
        let mut held = 0;
        // (a prompt's rows, their picks read whole, and rows that decode, theirs read in parts)
        for (room, read) in [(0, "whole"), (part.ptr, "in parts")] {
            let ask = || Ask {
                q: q_b.ptr,
                qs: w,
                gate: gate_b.ptr,
                gs: 2 * w,
                kc: keys_b.ptr,
                vc: vals_b.ptr,
                tab: 0,
                ts: 0,
                sel: sel_b.ptr,
                cnt: cnt_b.ptr,
                tmax: MOST,
                out: out.ptr,
                os: w,
                nq,
                nk,
                part: room,
                rows: n,
            };
            let run = |a: &Ask, f: Form| -> Result<Vec<u16>> {
                // (what was in the output is not a number)
                out.fill_async(0xff, s)?;
                part.fill_async(0xff, s)?;
                // SAFETY: the buffers above, of the sizes the kernels read and write.
                unsafe { kern.run_as(s, a, f)? };
                dev.sync()?;
                rd(&out, a.rows * w)
            };
            let (new, old) = (run(&ask(), form)?, run(&ask(), warps)?);
            // the host's sums in fp64, of the values the GPU read, two heads a row
            let (kf, vf, qf, gf) = (floats(&super::bits(&keys)), floats(&super::bits(&vals)), floats(&super::bits(&q)), floats(&super::bits(&gate)));
            let (newf, oldf) = (floats(&new), floats(&old));
            let mut from = [0f64; 2];
            held = 0;
            for t in 0..n {
                for h in [t % nq, (t + nq / 2 + 1) % nq] {
                    let at = (t * nq + h) * W;
                    let picks = sel[t * MOST..][..counts[t]].iter().map(|&p| (p as usize * nk + h / per) * W);
                    let want = host(&qf[at..at + W], &gf[(t * nq + h) * 2 * W + W..][..W], picks.map(|p| (&kf[p..p + W], &vf[p..p + W])));
                    for (i, want) in want.into_iter().enumerate() {
                        from[0] += (newf[at + i] as f64 - want).abs();
                        from[1] += (oldf[at + i] as f64 - want).abs();
                        held += 1;
                    }
                }
            }
            // (a NaN fails it too)
            if !(from[0] <= 1.1 * from[1]) {
                wrong.push(format!(
                    "read {read}, from the host's sums by {:.3e} a value, the warps' kernel by {:.3e}",
                    from[0] / held as f64,
                    from[1] / held as f64
                ));
            }
            let mut hold = |what: &str, got: &[u16], want: &[u16]| {
                let (a, b) = apart(got, want, w, 0);
                if a + b > 0 || got.is_empty() || got.len() != want.len() {
                    wrong.push(format!("read {read}, {what}: {} of {} values have other bits", a + b, want.len()));
                }
            };
            let none: Vec<usize> = (0..n).filter(|&t| counts[t] == 0).collect();
            for &t in &none {
                hold("a row of no picks is not zero", &new[t * w..(t + 1) * w].iter().map(|v| v & 0x7fff).collect::<Vec<_>>(), &vec![0; w]);
            }
            for (what, ts) in [("through a table", 0), ("through a table a row", blocks)] {
                hold(what, &run(&Ask { kc: keys_t.ptr, vc: vals_t.ptr, tab: tables.ptr, ts, ..ask() }, form)?, &new);
            }
            // the last row by itself
            let l = n - 1;
            let at = |b: &Buf, row: usize| b.ptr + (l * row) as u64;
            let alone = Ask { q: at(&q_b, 2 * w), gate: at(&gate_b, 4 * w), sel: at(&sel_b, 4 * MOST), cnt: at(&cnt_b, 4), rows: 1, ..ask() };
            hold("the last row alone", &run(&alone, form)?, &new[l * w..]);
            // a pick fewer changes its row, and no other
            let t = (0..n).find(|&t| counts[t] == 2).expect("a row of two picks");
            let mut fewer = count.clone();
            fewer[t] = 1;
            cnt_b.write(0, &fewer)?;
            let (of, others) = apart(&run(&ask(), form)?, &new, w, t);
            if of == 0 || others > 0 {
                wrong.push(format!("read {read}, a pick fewer for row {t} changes {of} of its values and {others} of other rows'"));
            }
            cnt_b.write(0, &count)?;
        }
        say(tally, format!("the attention over an indexer's picks on the tensor cores, {nq} heads over {nk}, {n} rows of 0 to {MOST} picks, read whole and in parts, {held} values of each held to the host's sums"), &wrong);
        decides(dev, &kern, tally, &mut r, &Cache { keys: &keys, vals: &vals, kc: keys_t.ptr, vc: vals_t.ptr, tab: tables.ptr }, (nq, nk))?;
    }
    Ok(())
}
