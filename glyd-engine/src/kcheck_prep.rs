//! The part of `glyd-engine rowcheck` for the attention's preparation (kernels/attn.cu `attn_prep`): the kernel of eight values a thread, which a prompt's rows take (kernels/attn_prep.cu), held to the
//! bits of the one of two values a thread, over every kind of attention the arguments can say. Whole buffers are compared, so a value written where none belongs is seen too.

use crate::dev::{Buf, Dev, Timer};
use crate::dynamic::attn::{AttnArgs, KernAttn};
use crate::ffi::{err, Result};
use crate::kcheck_rows::{round_bits, us, Ring, Rng};

/// The heads' widths the kernels are made for.
const HEADS: [usize; 5] = [64, 128, 192, 256, 512];
/// The positions the tables hold, and the ring's places.
const PLACES: usize = 512;

/// An attention drawn at random: its arguments, the heads a row, and the buffers they name.
struct Drawn {
    a: AttnArgs,
    heads: usize,
    n: usize,
    /// (what the arguments point to)
    _held: Vec<Buf>,
}

/// One of `of`.
fn one<T: Copy>(rng: &mut Rng, of: &[T]) -> T {
    of[(rng.next() >> 20) as usize % of.len()]
}

fn bf16s(rng: &mut Rng, n: usize, s: f32) -> Vec<u16> {
    (0..n).map(|_| round_bits(rng.normal(s))).collect()
}

fn placed<T: crate::dev::Plain>(held: &mut Vec<Buf>, v: &[T]) -> Result<u64> {
    let b = Buf::new(std::mem::size_of_val(v))?;
    b.write(0, v)?;
    held.push(b);
    Ok(held.last().map_or(0, |b| b.ptr))
}

/// A call of `n` rows of heads of `d` with everything else drawn.
fn draw(rng: &mut Rng, d: usize, n: usize) -> Result<Drawn> {
    let mut held = Vec::new();
    let shards = one(rng, &[1, 1, 1, 2, 4]);
    let (nq, nk) = one(rng, &[(8, 2), (12, 4), (16, 16), (32, 8), (4, 4)]);
    let dv = one(rng, &[d, d, d, d / 2]);
    // (what a row holds: its query heads, its key heads, and its value heads where they are not the keys themselves; a shard its share of each)
    let own = one(rng, &[true, true, false]);
    let q_step = if shards == 1 { one(rng, &[d, d, d + 8]) } else { d };
    let (sq, sk) = (nq / shards, nk / shards);
    let (k_off, v_off) = (sq * q_step, sq * q_step + sk * d);
    let stride = shards * (v_off + if own { sk * dv } else { 0 });
    let mut a = AttnArgs { d: d as i32, n: n as i32, nq: nq as i32, nk: nk as i32, stride: stride as i32, ..Default::default() };
    (a.q_step, a.k_off, a.v_off, a.shards) = (q_step as i32, k_off as i32, if own { v_off as i32 } else { -1 }, shards as i32);
    // (without heads of their own the values are the keys, as wide)
    a.dv = if own && dv != d { dv as i32 } else { 0 };
    a.src = placed(&mut held, &bf16s(rng, n * stride, 1.0))?;
    (a.norm, a.round, a.eps) = (one(rng, &[0, 1, 1, 2, 3]), one(rng, &[0, 1]), 1e-6);
    (a.qw, a.kw) = (placed(&mut held, &bf16s(rng, d, 1.0))?, placed(&mut held, &bf16s(rng, d, 1.0))?);
    (a.v_norm, a.v_scale) = (one(rng, &[0, 0, 1]), one(rng, &[0.0, 0.0, 1.0, 1.3]));
    a.q_scale = one(rng, &[1.0, 1.0, 0.37]);
    if one(rng, &[false, false, true]) {
        (a.pos_pow, a.pos_base) = (0.15, 256.0);
    }
    if one(rng, &[false, false, true]) {
        (a.ls_alpha, a.ls_floor) = (0.1, 64.0);
    }
    if one(rng, &[true, true, true, true, false]) {
        a.span = one(rng, &[d, d, d / 2, d / 4]) as i32;
        a.pairs = if a.span >= 64 { one(rng, &[a.span / 2, a.span / 2, a.span / 4]) } else { a.span / 2 };
        a.inter = one(rng, &[0, 0, 1]);
        let turns: Vec<f64> = (0..PLACES * a.pairs as usize).map(|_| rng.normal(3.0) as f64).collect();
        let of = |f: fn(f64) -> f64| turns.iter().map(|&t| round_bits(f(t) as f32)).collect::<Vec<u16>>();
        (a.cs, a.sn) = (placed(&mut held, &of(f64::cos))?, placed(&mut held, &of(f64::sin))?);
        if one(rng, &[false, false, true]) {
            let rows: Vec<i32> = (0..6 * n).map(|_| (rng.next() >> 20) as i32 & (PLACES as i32 - 1)).collect();
            a.rpos = placed(&mut held, &rows)?;
            let third = (a.pairs / 3) as u64 * 3;
            a.rax = one(rng, &[third | third << 16, 1 << 63 | third, 1 << 62 | a.pairs as u64 / 2]);
        }
    }
    // (the rows' positions, each another's; one in sixteen a padding row's)
    let first = (rng.next() >> 20) as usize % (PLACES - n + 1);
    let pos: Vec<i32> = (0..n).map(|r| if rng.next() >> 60 == 0 { -1 } else { (first + r) as i32 }).collect();
    a.qpos = placed(&mut held, &pos)?;
    match one(rng, &[0, 1, 2, 3]) {
        0 => a.cap = -1,
        1 => a.cap = PLACES as i32,
        // (a block table: a block of sixteen places for each of the positions', in another order; one for all rows, or each row's own of the same)
        rows => {
            a.cap = PLACES as i32;
            let blocks = PLACES / 16;
            let mut tab: Vec<i32> = (0..blocks as i32).collect();
            (1..blocks).rev().for_each(|i| tab.swap(i, (rng.next() >> 20) as usize % (i + 1)));
            a.tstride = if rows == 3 { blocks as i64 } else { 0 };
            a.tab = placed(&mut held, &tab.repeat(if rows == 3 { n } else { 1 }))?;
        }
    }
    // (all of a row, or its queries, or its keys and values, as the engine asks for them)
    let (queries, keys) = one(rng, &[(true, true), (true, true), (true, false), (false, true)]);
    if !queries {
        a.nq = 0;
    }
    Ok(Drawn { a, heads: a.nq as usize + if keys { nk } else { 0 }, n, _held: held })
}

/// What the two forms of the call `c` leave in the queries', keys' and values' buffers: the values that differ, and all values. `planted`: the kernel of two values a thread is given an epsilon that moves
/// a norm's sum in its last place, as a sum added in another order would be moved.
fn differ(dev: &Dev, k: &KernAttn, c: &Drawn, planted: bool) -> Result<(usize, usize)> {
    let (d, nk) = (c.a.d as usize, c.a.nk as usize);
    let sizes = [(c.n * (c.a.nq as usize).max(1) * d), PLACES.max(c.n) * nk * d, PLACES.max(c.n) * nk * d];
    let mut out: [Vec<Vec<u16>>; 2] = Default::default();
    for (eights, out) in [true, false].into_iter().zip(&mut out) {
        let b = sizes.iter().map(|n| Buf::filled(2 * n, 0x5a)).collect::<Result<Vec<_>>>()?;
        let mut a = AttnArgs { qo: b[0].ptr, kc: b[1].ptr, vc: b[2].ptr, ..c.a };
        if planted && !eights {
            a.eps += 1.2e-7;
        }
        // SAFETY: the call's buffers are held by `c`, those written are of the sizes its fields give.
        unsafe { k.prep_as(dev.stream, &a, c.heads, eights)? };
        dev.sync()?;
        for (b, &n) in b.iter().zip(&sizes) {
            let mut v = vec![0u16; n];
            b.read(0, &mut v)?;
            out.push(v);
        }
    }
    let [x, y] = &out;
    let apart = x.iter().zip(y).map(|(x, y)| x.iter().zip(y).filter(|(x, y)| x != y).count()).sum();
    Ok((apart, sizes.iter().sum()))
}

/// The check: `CALLS` calls of heads of each width. False where a value differs, or where a planted difference is not seen.
pub(crate) fn run(dev: &Dev, rng: &mut Rng) -> Result<bool> {
    const CALLS: usize = 240;
    let k = KernAttn::load(dev)?;
    let mut ok = true;
    for d in HEADS {
        let (mut apart, mut n, mut seen, mut written) = (0, 0, 0, 0);
        for i in 0..CALLS {
            let rows = [1, 2, 7, 33, 100][i % 5];
            let c = draw(rng, d, rows)?;
            if !c.a.by_eights() {
                return err(format!("the preparation of eight values a thread does not take {:?}", c.a));
            }
            let r = differ(dev, &k, &c, false)?;
            if r.0 > 0 {
                println!("     apart by {}: {:?}", r.0, c.a);
            }
            (apart, n) = (apart + r.0, n + r.1);
            written += rows * c.heads * d;
            if c.a.norm != 0 && rows == 100 {
                seen += differ(dev, &k, &c, true)?.0;
            }
        }
        ok &= apart == 0 && seen > 0;
        println!(
            "{} the attention's preparation, heads of {d}, eight values a thread: {CALLS} calls, {written} values made, {apart} of {n} not the bits of two a thread",
            if apart == 0 { "ok  " } else { "FAIL" }
        );
        println!("{} heads of {d}, planted: a norm's sum moved in its last place", if seen > 0 { "seen" } else { "FAIL NOT SEEN" });
    }
    Ok(ok)
}

/// `rowcheck --speed`: the two forms' microseconds a launch by the rows of a pass, their operands in the L2 and out of it.
pub(crate) fn speed(dev: &Dev, (ring, t, hold): (&Ring, &Timer, &(Buf, usize))) -> Result<()> {
    let k = KernAttn::load(dev)?;
    println!("\nthe attention's preparation, in the L2 and out of it: two values a thread, and eight (*: what the engine takes); blocks: of two a thread, for each multiprocessor");
    println!("{:<22} {:>5} {:>7} | {:>8} {:>8} | {:>8} {:>8}", "heads", "rows", "blocks", "two", "eight", "two", "eight");
    for (d, nq, nk) in [(64usize, 32usize, 8usize), (128, 32, 8), (128, 16, 2), (256, 8, 2), (512, 8, 2)] {
        for n in [1usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let (stride, heads) = ((nq + 2 * nk) * d, nq + nk);
            let pos = Buf::new(4 * n)?;
            pos.write(0, &(0..n as i32).collect::<Vec<_>>())?;
            let bytes = [2 * n * stride, 2 * d, 2 * d, n * d, n * d, 2 * n * nq * d, 2 * n * nk * d, 2 * n * nk * d];
            let args = |[src, qw, kw, cs, sn, qo, kc, vc]: [u64; 8]| {
                let mut a = AttnArgs { src, qw, kw, cs, sn, qo, kc, vc, qpos: pos.ptr, eps: 1e-6, q_scale: 1.0, norm: 1, ..Default::default() };
                (a.d, a.n, a.nq, a.nk, a.stride, a.cap) = (d as i32, n as i32, nq as i32, nk as i32, stride as i32, n as i32);
                (a.q_step, a.k_off, a.v_off, a.span, a.pairs) = (d as i32, (nq * d) as i32, ((nq + nk) * d) as i32, d as i32, d as i32 / 2);
                a
            };
            let mut line = format!("{:<22} {n:>5} {:>7.1}", format!("{nq} and {nk} of {d}"), (n * heads) as f64 / dev.sms as f64);
            for cold in [0, u32::MAX] {
                let at = ring.places(bytes, cold);
                let takes = k.prep_goes_by_eights(&args(at()), heads);
                // SAFETY: each place holds what the arguments say of it.
                let of = |eights| us(dev, t, hold, || unsafe { k.prep_as(dev.stream, &args(at()), heads, eights) });
                let (two, eight) = (of(false)?, of(true)?);
                line += &format!(" | {two:>7.2}{} {eight:>7.2}{}", if takes { ' ' } else { '*' }, if takes { '*' } else { ' ' });
            }
            println!("{line}");
        }
    }
    Ok(())
}
