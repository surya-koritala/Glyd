//! `kvshapes`' check of the decode attention's rows read together (`fold::Joined`): in a step's rows of several conversations, some with several rows (a token and the guesses after it) and one a padding
//! row, the rows of one conversation share a block's reading of its keys and values, and each has the bits it has in a block of its own.

use super::{bases, bf16_of, near, Rng};
use crate::dev::{Buf, Dev};
use crate::ffi::{KvGeom, Lib, Result};
use crate::fold::Joined;
use crate::gpu_ops::GpuOps;

/// The conversations of a step: the tokens each holds before it, and its rows in it (0: a padding row). Rows that cross a page's end (30 and 4), that stay inside one, one alone, the most a round has.
/// Those of 255 tokens and 4 rows go from 16 pages to 17: from one share of 16 to two of 9 where the plan's floor is 1.
const TALKS: [(usize, usize); 8] = [(30, 4), (100, 1), (0, 0), (645, 8), (255, 4), (16, 2), (300, 3), (1, 1)];

/// A conversation of 4 rows whose window begins in the next page from its second row on.
fn over_the_edge(window: usize) -> (usize, usize) {
    let held = window + 32;
    (held + 14, 4)
}

/// What `led` must hold: for sequence b (part b % `parts` of row b / `parts`) the sequences its blocks take, from the rows' conversations, positions and window and the calls' `splits` and floor alone.
fn expected(rows: &[(i32, i32)], parts: usize, window: usize, (splits, floor): (i64, i64), most: usize) -> Vec<i32> {
    // (a row's first page, the one after its last, and a share's pages)
    let pages = |r: usize| {
        let len = (rows[r].1 + 1).max(0) as usize;
        let first = if window > 0 { len.saturating_sub(window) } else { 0 };
        let (from, end) = (first / 16, if len > 0 { len.div_ceil(16) } else { 0 });
        let shares = crate::fold::kv_shares((end - from) as i64, crate::fold::kv_ppc_min() as i64, floor).min(splits) as usize;
        (from, end, (end - from).div_ceil(shares))
    };
    let mut led = vec![0i32; rows.len() * parts];
    let mut at = 0;
    while at < led.len() {
        let mut take = 1;
        while take < most && at + take < led.len() {
            let (r, before) = ((at + take) / parts, (at + take - 1) / parts);
            let same = r == before || (rows[r].0 >= 0 && rows[r].0 == rows[before].0);
            let (head, last, this) = (pages(at / parts), pages(before), pages(r));
            let near = this.0 >= last.0 && this.1 >= last.1 && this.0 <= head.0 + 1 && this.1 <= head.1 + 1;
            if !same || this.2 != head.2 || !near {
                break;
            }
            take += 1;
        }
        led[at] = take as i32;
        at += take;
    }
    led
}

/// The keys and values of a conversation of `n` tokens, [n][h][d] each. The keys leave every token a part of the softmax (`near`): a token the kernel had not read would show. In every second page one
/// token has, in a quarter of its channels, values 2^13 times the others', and the token a page after it the same key and the opposite values: the two leave an output what the other tokens give it, and
/// the rounding of the sums that held the first and not yet the second. So a sum added in another order shows in an output of 8 bits, which without them rounds nearly every such difference away.
fn talk(r: &mut Rng, n: usize, h: usize, d: usize) -> (Vec<u16>, Vec<u16>) {
    let w = h * d;
    let (mut k, mut v) = (near(r, n, h, d, 15), near(r, n, h, d, 0));
    for first in (0..n).step_by(32) {
        let (a, quarter) = (first + r.below(16), r.below(4));
        let b = a + 16;
        if b >= n {
            break;
        }
        k.copy_within(a * w..(a + 1) * w, b * w);
        for c in (quarter..w).step_by(4) {
            let x = bf16_of(super::f32_of(v[a * w + c]) * 8192.0);
            (v[a * w + c], v[b * w + c]) = (x, x ^ 0x8000);
        }
    }
    (k, v)
}

/// `h` kv heads of `d` channels, `g` query heads to each in a sequence, a row's query heads in `parts` sequences, a window of `window` tokens (0: none): over 12-bit pages and over a bf16 cache, each
/// row together with its conversation's others, in blocks of one tile of 8 columns and of two, against the call that gives each a block of its own, the plan's floor `floor` (0: the GPU's own for the call's sequences and heads, which the grouping has to take too). A row's table holds the blocks of the pages it reads and no others, as
/// a step's do: any other page of it is one of no numbers. The controls: with one row's length a token less, or a window's start at the first one's page where it begins in the next, that row's
/// outputs change and no other's do.
pub(super) fn check(lib: &Lib, dev: &Dev, (h, d, g): (usize, usize, usize), parts: usize, (window, floor): (usize, i64), round: bool) -> Result<bool> {
    const A: i64 = 15;
    let what = format!(
        "{h} heads x {d}, {g} queries to a head in {parts} calls, a window of {window}, {}: a step's rows of one conversation read together",
        if floor == 0 { "the GPU's own floor".into() } else { format!("a floor of {floor}") }
    );
    if !crate::fold::on() {
        println!("ok   {what}: not run, the library's kernels asked for");
        return Ok(true);
    }
    let mut r = Rng(0x10_1BED ^ (h * 1000 + d * 10 + g * 7 + window) as u64);
    let w = h * d;
    // (each conversation's blocks in a pool, dealt in a shuffled order; block 0 no conversation's)
    let talks: Vec<(usize, usize)> = TALKS.into_iter().chain((window > 0).then(|| over_the_edge(window))).collect();
    let pages_of: Vec<usize> = talks.iter().map(|t| (t.0 + t.1).div_ceil(16)).collect();
    let (stride, blocks) = (*pages_of.iter().max().unwrap_or(&1), 1 + pages_of.iter().sum::<usize>());
    let mut order: Vec<usize> = (1..blocks).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, r.below(i + 1));
    }
    let mut next = order.into_iter();
    let (mut kc, mut vc) = (vec![0x7FC0u16; blocks * 16 * w], vec![0x7F80u16; blocks * 16 * w]);
    let (mut ks, mut vs, mut slots) = (Vec::new(), Vec::new(), Vec::new());
    // (a step's rows: the conversation, negative for a padding row, and the position; each sequence's table)
    let (mut rows, mut table) = (Vec::new(), Vec::new());
    for (c, &(held, n)) in talks.iter().enumerate() {
        let mine: Vec<i32> = (0..stride).map(|p| if p < pages_of[c] { next.next().expect("a block a page") as i32 } else { 0 }).collect();
        let (k, v) = talk(&mut r, held + n, h, d);
        for t in 0..held + n {
            let place = mine[t / 16] as usize * 16 + t % 16;
            kc[place * w..(place + 1) * w].copy_from_slice(&k[t * w..(t + 1) * w]);
            vc[place * w..(place + 1) * w].copy_from_slice(&v[t * w..(t + 1) * w]);
            slots.push(place as i64);
        }
        ks.extend(k);
        vs.extend(v);
        for i in 0..n.max(1) {
            rows.push(if n == 0 { (-1, -1) } else { (c as i32, (held + i) as i32) });
            let (last, begins) = ((held + i) / 16, if window > 0 { (held + i + 1).saturating_sub(window) / 16 } else { 0 });
            let reads = |p: usize| n > 0 && (begins..=last).contains(&p);
            (0..parts).for_each(|_| table.extend(mine.iter().enumerate().map(|(p, &block)| if reads(p) { block } else { 0 })));
        }
    }
    let (n, b) = (rows.len(), rows.len() * parts);
    let up16 = |x: &[u16]| -> Result<Buf> {
        let b = Buf::new(2 * x.len())?;
        b.write(0, x)?;
        Ok(b)
    };
    let up32 = |x: &[i32]| -> Result<Buf> {
        let b = Buf::new(4 * x.len())?;
        b.write(0, x)?;
        Ok(b)
    };
    let (kb, vb) = (bases(&ks, slots.len(), h, d), bases(&vs, slots.len(), h, d));
    let (kbuf, vbuf, kcb, vcb, kbase, vbase, sl) =
        (up16(&ks)?, up16(&vs)?, up16(&kc)?, up16(&vc)?, Buf::new(kb.len())?, Buf::new(vb.len())?, Buf::new(8 * slots.len())?);
    kbase.write(0, &kb)?;
    vbase.write(0, &vb)?;
    sl.write(0, &slots)?;
    let page = lib.kv_page_bytes(h as i64, d as i64, A)?;
    let (nchunks, nslabs) = (4096i64, 64i64);
    let (pool, escape) = (Buf::zeroed(page as usize * blocks)?, Buf::zeroed(lib.kv_escape_bytes(nchunks)? as usize)?);
    let (raw, status) = (Buf::zeroed(lib.kv_raw_bytes(nslabs, (w / 128) as i64)? as usize)?, Buf::zeroed(4 * (16 + 2 * 256))?);
    let geom = KvGeom { heads: h as i64, dim: d as i64, arena: A, page_stride: page, escape: escape.ptr, nchunks, raw: raw.ptr, nslabs };
    // SAFETY: live buffers of the sizes the kernels read and write; the stream is synchronized before the results are read.
    unsafe {
        lib.kv_write(
            &geom,
            pool.ptr,
            kbase.ptr,
            vbase.ptr,
            0,
            kbuf.ptr,
            w as i64,
            vbuf.ptr,
            w as i64,
            sl.ptr,
            slots.len() as i64,
            status.ptr,
            0,
            0,
            256,
            dev.stream,
        )?
    };
    let width = h * g * d;
    let q: Vec<u16> = (0..b * width).map(|_| bf16_of(((r.below(2000) as f32) - 1000.0) / 5000.0)).collect();
    let (slot_of, pos): (Vec<i32>, Vec<i32>) = rows.iter().copied().unzip();
    let lens: Vec<i32> = (0..b).map(|i| pos[i / parts] + 1).collect();
    let firsts: Vec<i32> = lens.iter().map(|&l| if window > 0 { (l - window as i32).max(0) } else { 0 }).collect();
    let (qb, tb, sb, lb, fb) = (up16(&q)?, up32(&table)?, up32(&slot_of)?, up32(&lens)?, up32(&firsts)?);
    lib.kv_floor_set(floor as i32)?;
    // (the calls' own, where the GPU's is asked for)
    let floor = crate::fold::decode_floor(b, h)?;
    let splits = lib.kv_decode_splits(1, h as i64, 32768 / 16)?;
    let ws = Buf::zeroed(lib.kv_decode_workspace(b as i64, h as i64, g as i64, d as i64, splits)?)?;
    let scale = 1.0 / (d as f64).sqrt();
    // (one call: over the bf16 cache or the pages, the lengths at `lens`, together as `joined` says)
    let call = |bf16: bool, (lens, firsts): (u64, u64), joined: Joined| -> Result<Vec<u16>> {
        let out = Buf::zeroed(2 * b * width)?;
        out.fill_async(0x5A, dev.stream)?;
        let (qs, outs, room) = ((qb.ptr, width as i64), (out.ptr, width as i64), (ws.ptr, ws.bytes));
        // SAFETY: as above; the workspace's counters are zero again after a call.
        let took = unsafe {
            if bf16 {
                let (cache, seqs) = ((kcb.ptr, vcb.ptr, tb.ptr, stride as i64, 0), (lens, firsts, b as i64, splits));
                crate::fold::kv_decode_bf16(qs, cache, seqs, (h as i64, g as i64, d as i64), (scale, round), outs, room, joined, dev.stream)?
            } else {
                let (pages, tables) = ((pool.ptr, kbase.ptr, vbase.ptr), (tb.ptr, stride as i64, lens, firsts, round));
                crate::fold::kv_decode(&geom, g as i64, pages, qs, tables, b as i64, splits, scale, outs, room, joined, dev.stream)?
            }
        };
        if !took {
            return crate::ffi::err("the engine's decode attention did not take the call");
        }
        dev.sync()?;
        let mut x = vec![0u16; b * width];
        out.read(0, &mut x)?;
        Ok(x)
    };
    // (every row in blocks of its own: the pages' values, which are the cache's, give the cache's bits)
    let (cached, paged) = (call(true, (lb.ptr, fb.ptr), Joined::default())?, call(false, (lb.ptr, fb.ptr), Joined::default())?);
    let differ = cached.iter().zip(&paged).filter(|(x, y)| x != y).count();
    let mut ok = differ == 0;
    println!("{} {what}: {differ} of {} values over the pages not a bf16 cache's bits, each row by itself", if ok { "ok  " } else { "FAIL" }, paged.len());
    // (blocks of one tile of 8 columns and of two, whichever a step of so many rows takes, where they have room for a second sequence)
    let mut forms = 0;
    for tiles in [1, 2] {
        let most = crate::fold::joined_most(g, tiles);
        if most == 1 {
            continue;
        }
        forms += 1;
        let led = Buf::zeroed(4 * b)?;
        // SAFETY: as above.
        unsafe { crate::fold::kv_joined(sb.ptr, (n, parts, h), (lb.ptr, fb.ptr), splits, most, led.ptr, dev.stream)? };
        dev.sync()?;
        let mut got = vec![0i32; b];
        led.read(0, &mut got)?;
        let together = got.iter().filter(|&&x| x == 0).count();
        // (of those, the ones whose window begins a page after the first one's of their block, and the ones that end a page after it)
        let head = |i: usize| (0..=i).rev().find(|&j| got[j] > 0).unwrap_or(0);
        let begins: Vec<usize> = (0..b).filter(|&i| got[i] == 0 && firsts[i] / 16 != firsts[head(i)] / 16).collect();
        let ends = (0..b).filter(|&i| got[i] == 0 && (lens[i] - 1) / 16 != (lens[head(i)] - 1) / 16).count();
        // (a plan of one share a head's 256 tokens has shares of other sizes at a page's end: such rows stay apart, and few are left together over one)
        let over = floor == 1 || (ends > 0 && (window == 0 || !begins.is_empty()) || most == parts);
        let led_ok = got == expected(&rows, parts, window, (splits, floor), most) && together > 0 && over;
        println!(
            "{} {what}, {tiles} tiles a block: {together} of {b} sequences read with one before them, at most {most} together, {} of them from the page after its first and {ends} to the page after its last",
            if led_ok { "ok  " } else { "FAIL" },
            begins.len()
        );
        ok &= led_ok;
        // (the control: the last sequence that a block before it takes, a token shorter where that leaves it the same pages)
        let short = (0..b).rev().find(|&i| got[i] == 0 && lens[i] % 16 > 1);
        let mut fewer = lens.clone();
        if let Some(i) = short {
            fewer[i] -= 1;
        }
        let fewer = up32(&fewer)?;
        // (the control of a window's edge: a row that begins a page after its block's first one, from the last token of the page before)
        let edge = begins.last().copied();
        let mut early = firsts.clone();
        if let Some(i) = edge {
            early[i] = firsts[i] / 16 * 16 - 1;
        }
        let early = up32(&early)?;
        for bf16 in [true, false] {
            let over = if bf16 { "a bf16 cache" } else { "12-bit pages" };
            let (alone, joined) = (if bf16 { &cached } else { &paged }, call(bf16, (lb.ptr, fb.ptr), Joined { led: led.ptr, tiles })?);
            let differ = alone.iter().zip(&joined).filter(|(x, y)| x != y).count();
            let moved = |seqs: (u64, u64)| -> Result<Vec<usize>> {
                let other = call(bf16, seqs, Joined { led: led.ptr, tiles })?;
                Ok((0..b).filter(|&i| other[i * width..(i + 1) * width] != joined[i * width..(i + 1) * width]).collect())
            };
            let (shorter, earlier) = (moved((fewer.ptr, fb.ptr))?, moved((lb.ptr, early.ptr))?);
            let pass = differ == 0 && short.is_some() && shorter == Vec::from_iter(short) && earlier == Vec::from_iter(edge);
            ok &= pass;
            println!(
                "{} {what}, {tiles} tiles a block, over {over}: {differ} of {} values not the bits of a block a row; with sequence {} a token shorter, sequences {shorter:?} change; with {} from a token of the page before, {earlier:?}",
                if pass { "ok  " } else { "FAIL" },
                alone.len(),
                short.map_or("none".into(), |i| i.to_string()),
                edge.map_or("none".into(), |i| i.to_string())
            );
        }
    }
    ok &= forms > 0;
    lib.kv_floor_set(0)?;
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of a conversation are read together while they begin and end in the first one's pages or the next, in shares of as many; another conversation and a padding row part them, and a
    /// block's room.
    #[test]
    fn a_conversations_rows_are_read_together_where_their_pages_are_near() {
        let plan = (32, 32);
        let rows = [(0, 190), (0, 191), (0, 192), (0, 193), (-1, -1), (-1, -1), (2, 40), (3, 41), (3, 43)];
        assert_eq!(expected(&rows, 1, 0, plan, 4), [4, 0, 0, 0, 1, 1, 1, 2, 0]);
        assert_eq!(expected(&rows[..4], 1, 0, plan, 1), [1, 1, 1, 1]);
        // (a window of 160 tokens: the rows at 190 and 191 begin at tokens 31 and 32, a page apart)
        assert_eq!(expected(&rows[..2], 1, 160, plan, 4), [2, 0]);
        // (a row's query heads in two sequences: with the row's own first)
        assert_eq!(expected(&rows[..3], 2, 0, plan, 2), [2, 0, 2, 0, 2, 0]);
        assert_eq!(expected(&rows[..3], 2, 0, plan, 4), [4, 0, 0, 0, 2, 0]);
        assert_eq!(expected(&rows[4..5], 2, 0, plan, 4), [2, 0]);
        // (two pages on: a block of its own; and shares of other sizes: 32 of them past 128 pages, one past the 16 pages a floor of 1 gives a share)
        assert_eq!(expected(&[(0, 175), (0, 176), (0, 200)], 1, 0, plan, 4), [2, 0, 1]);
        assert_eq!(expected(&[(0, 2047), (0, 2048)], 1, 0, plan, 4), [1, 1]);
        assert_eq!(expected(&[(0, 255), (0, 256)], 1, 0, (32, 1), 4), [1, 1]);
    }

    /// The check's keys leave every token of a conversation a part of the softmax: for queries as the check's, the largest probability of 300 tokens is a small one. (`values`' far keys give one token
    /// all of it, and a token the kernel had left out would not show.)
    #[test]
    fn the_keys_of_the_check_give_every_token_a_part() {
        let (n, d) = (300, 256);
        let largest = |k: &[u16], r: &mut Rng| {
            let q: Vec<f64> = (0..d).map(|_| (r.below(2000) as f64 - 1000.0) / 5000.0).collect();
            let s: Vec<f64> = (0..n).map(|t| (0..d).map(|c| q[c] * super::super::f32_of(k[t * d + c]) as f64).sum::<f64>() / (d as f64).sqrt()).collect();
            let top = s.iter().cloned().fold(f64::MIN, f64::max);
            1.0 / s.iter().map(|x| (x - top).exp()).sum::<f64>()
        };
        let mut r = Rng(7);
        let (even, far) = (near(&mut r, n, 1, d, 15), super::super::values(&mut r, n, 1, d, 15, 0));
        for _ in 0..20 {
            let (a, b) = (largest(&even, &mut r), largest(&far, &mut r));
            assert!(a < 0.2 && b > 0.99, "{a} {b}");
        }
    }

    /// The check's values show the order a sum was added in: 300 tokens' pages added in turn and from the sixth on, in fp32 as a tensor core adds them, part in outputs rounded to 8 bits. With `near`'s
    /// values alone next to none do, and a block that began at another page would have the bits of one that did not.
    #[test]
    fn the_values_of_the_check_show_the_order_of_a_sum() {
        let (n, d) = (300, 256);
        let parted = |(k, v): (Vec<u16>, Vec<u16>), r: &mut Rng| {
            let q: Vec<f64> = (0..d).map(|_| (r.below(2000) as f64 - 1000.0) / 5000.0).collect();
            let s: Vec<f64> = (0..n).map(|t| (0..d).map(|c| q[c] * super::super::f32_of(k[t * d + c]) as f64).sum::<f64>() / (d as f64).sqrt()).collect();
            let p: Vec<f32> = s.iter().map(|x| x.exp() as f32).collect();
            let pages = n / 16;
            let sum = |c: usize, turn: usize| {
                (0..pages)
                    .map(|i| (i + turn) % pages * 16)
                    .fold(0f32, |o, page| o + (page..page + 16).map(|t| p[t] * super::super::f32_of(v[t * d + c])).sum::<f32>())
            };
            (0..d).filter(|&c| bf16_of(sum(c, 0)) != bf16_of(sum(c, 5))).count()
        };
        let mut r = Rng(11);
        let (mut with, mut without) = (0, 0);
        for _ in 0..20 {
            let (a, b) = (talk(&mut r, n, 1, d), (near(&mut r, n, 1, d, 15), near(&mut r, n, 1, d, 15)));
            with += parted(a, &mut r);
            without += parted(b, &mut r);
        }
        assert!(with > 50 && without < 5, "of 5,120 outputs {with} part with the pairs, {without} without them");
    }

    /// Of rows read together the first one's share of any split begins first, a page before the others' at most, and the shares of all of them hold no page between them that is none's: what the
    /// kernel's order of a sequence's pages, and the two tables it finds them in, rest on.
    #[test]
    fn the_first_row_of_a_block_has_the_first_page_of_every_share() {
        let mut together = 0;
        for (window, splits, floor) in [(0, 32, 32), (0, 32, 1), (0, 17, 32), (1024, 17, 32), (1024, 17, 1), (100, 8, 16), (4096, 32, 32)] {
            for at in 0..6000 {
                let rows: Vec<(i32, i32)> = (0..8).map(|i| (0, at + i)).collect();
                let led = expected(&rows, 1, window, (splits, floor), 8);
                let share = |r: usize, split: usize| {
                    let len = rows[r].1 as usize + 1;
                    let (from, end) = (if window > 0 { len.saturating_sub(window) / 16 } else { 0 }, len.div_ceil(16));
                    let shares = crate::fold::kv_shares((end - from) as i64, 16, floor).min(splits) as usize;
                    let each = (end - from).div_ceil(shares);
                    (from + (end - from).min(split * each), from + (end - from).min((split + 1) * each), end)
                };
                for (head, &n) in led.iter().enumerate().filter(|x| *x.1 > 1) {
                    for (r, split) in (head + 1..head + n as usize).flat_map(|r| (0..splits as usize).map(move |s| (r, s))) {
                        let (a, z) = (share(head, split), share(r, split));
                        if z.0 < z.1 {
                            assert!(
                                a.0 <= z.0 && z.0 <= a.0 + 1 && z.0 <= a.1,
                                "row {r} of the block of {head} from {at}, split {split} of {splits}: {a:?} {z:?}"
                            );
                            together += 1;
                        }
                    }
                }
            }
        }
        assert!(together > 1_000_000, "{together} shares beside a first one's");
    }
}
