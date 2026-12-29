//! `mixcheck`'s part for the passes of more rows than `ROWS_MOST` (`MixParts::run_many`): the up product with the inject product in one launch, and the whole mix by parts, beside the launches an engine made such a pass with.
//!
//! The planted fault (`--plant block`): in one run the inject matrix is zero in the 32 columns that one block has of every stream, which is what the weights are where that block's part is lost.

use super::super::many::Room;
use super::*;

/// The rows of the pass whose rows' bits the others are held to: five tiles of them and a part of a sixth.
const LONG: usize = 330;

/// Shorter passes, whose rows begin at another row of that one: of a row more than two tiles, of whole tiles, and of a row less.
const PASSES: [usize; 7] = [65, 96, 128, 129, 191, 256, 300];

/// A shape in a layout, on the device and as it is read against the exact mix.
pub(super) struct Case<'a> {
    pub mix: &'a MixParts,
    pub held: &'a [(Held, Held)],
    pub inject: (&'a Buf, &'a [u16]),
    /// The matrices as decoded: down, up and inject.
    pub hats: [&'a [u16]; 3],
    pub shape: (usize, usize, usize),
    pub bits: usize,
}

/// Whether all of it held for `c`; with a clock, the times for each of `rows` rows too.
pub(super) fn check(dev: &Dev, c: &Case, rows: &[usize], planted: bool, clock: Option<&Clock>) -> Result<bool> {
    let ((d, streams, rank), s) = (c.shape, dev.stream);
    let k = d * streams;
    let most = rows.iter().copied().filter(|_| clock.is_some()).fold(LONG, usize::max);
    let before = Before::new(dev, k, rank, PASSES.into_iter().chain([LONG]).chain(rows.iter().copied().filter(|_| clock.is_some())), c.held)?;
    let mut r = Rng(0x5EED_0000_0000_0021 + (c.bits * 131 + k + rank) as u64);
    let xs: Vec<u16> = (0..LONG * k).map(|_| bf16((0..4).map(|_| r.f(-1.0, 1.0)).sum::<f32>())).collect();
    let x = Buf::new(most * k * 2)?;
    for from in (0..most).step_by(LONG) {
        x.write(from * k * 2, &xs[..LONG.min(most - from) * k])?;
    }
    let lost = Buf::new(c.inject.1.len() * 2)?;
    let block = |i: usize| (VALUES..2 * VALUES).contains(&(i % d));
    lost.write(0, &c.inject.1.iter().enumerate().map(|(i, &v)| if block(i) { 0 } else { v }).collect::<Vec<u16>>())?;
    let outs = Outs::new(LONG, c.shape)?;
    let mats = |i: usize, inject: u64| Mats { down: &c.held[i].0.pack, up: &c.held[i].1.pack, inject, d, streams };
    let whole = mats(0, c.inject.0.ptr);
    let at = |row: usize| outs.rows(x.ptr + (row * k * 2) as u64);
    let room = Room { gates: before.gates.ptr, ws: &before.ws, done: &before.done };
    // SAFETY (all of these): live device buffers of the sizes the launches read and write.
    let of_all = |parts: bool| -> Result<Out> {
        outs.clear()?;
        unsafe { c.mix.many_by(parts, s, &whole, at(0), LONG, room, || before.down(s, &whole, at(0), LONG))? };
        outs.read(dev)
    };
    let (joined, parts) = (of_all(false)?, of_all(true)?);
    outs.clear()?;
    unsafe { before.run(s, &whole, at(0), LONG)? };
    let old = outs.read(dev)?;
    // each pass's rows with the bits they have in the long one, and nothing written past them (where the down product is the engine's own, whose rows' last bits may be a matter of their place, its output is handed over as it was)
    let (mut other, mut runs) = (0usize, 0usize);
    for n in PASSES {
        let from = (LONG - n) / 2;
        for (by_parts, all) in [(false, &joined), (true, &parts)] {
            for inject in [true, false] {
                let w = if planted && n == 129 { &lost } else { c.inject.0 };
                let (m, to) = (mats(0, if inject { w.ptr } else { 0 }), at(from));
                let hand = || outs.bufs[0].write(0, &all.mid[from * rank..(from + n) * rank]);
                outs.clear()?;
                unsafe { c.mix.many_by(by_parts, s, &m, to, n, room, hand)? };
                let mut got = outs.read(dev)?;
                // (a model's last mix has no weights and writes none)
                let none = inject || got.inj.iter().all(|&v| v == NONE.1);
                if !inject {
                    got.inj[..n * streams].copy_from_slice(&all.inj[from * streams..(from + n) * streams]);
                }
                other += usize::from(!none || !outs.same(&got, all, from, n));
                runs += 1;
            }
        }
    }
    // against the exact mix: rows of the first tile, of one between and of the last
    let mut off = Off::<3>::new();
    for row in [0usize, 63, 64, 200, LONG - 1] {
        off.row(c.shape, c.hats, &xs[row * k..(row + 1) * k], row, [&joined, &parts, &old]);
    }
    let good = other == 0 && runs > 0 && off.near(0) && off.near(1);
    let three = |v: [f64; 3]| v.map(|x| format!("{x:.2e}")).join(" ");
    println!(
        "{}   passes of 65 rows and more: {other} of {runs} runs with other bits; off the exact mix, the inject product in the up product's launch, all by parts and before: activation {}, weights {}, mix {}",
        if good { "ok  " } else { "FAIL" },
        three(off.rel(0)),
        three(off.rel(1)),
        three(off.rel(2))
    );
    let Some(clock) = clock else { return Ok(good) };
    if rows.is_empty() {
        return Ok(good);
    }
    let outs = Outs::new(most, c.shape)?;
    let to = outs.rows(x.ptr);
    for &n in rows {
        let old = |i: usize| unsafe { before.run(s, &mats(i, c.inject.0.ptr), to, n) };
        println!("  {n:>4} rows: before {:6.1} us ({})", clock.time(&old)?, clock.split(&old)?);
        for parts in [false, true] {
            let by = |i: usize| {
                let m = mats(i, c.inject.0.ptr);
                unsafe { c.mix.many_by(parts, s, &m, to, n, room, || before.down(s, &m, to, n)) }
            };
            println!(
                "      {}{}: {:6.1} us ({})",
                if parts == c.mix.down_in_parts(&whole, n, &before.ws) { "*" } else { " " },
                if parts { "all by parts" } else { "the inject product in the up product's launch" },
                clock.time(&by)?,
                clock.split(&by)?
            );
        }
    }
    Ok(good)
}
