//! `mixcheck`'s part for the mixes by matrices in plain bf16 (`plain::Plain`), on a whole Hopper GPU, beside the launches an engine made such a pass with before any of the kernels here.
//!
//! The planted fault (`--plant plain`): in one run an eighth of the columns of the down product's last output are zero, which is what its sums are where one block of a cluster is not heard;
//! and the run whose values are given beside a pack (`Plain::hold`) is given the codes' own.

use super::super::plain::{here, takes, Plain};
use super::many::Case;
use super::*;

/// The rows of the pass whose rows' bits the longer ones are held to: so many that a cluster has the widest tile.
const LONG: usize = 700;

/// Passes by the kinds of launches they have, each held to the longest of its kind, from whose middle their rows are: tiles of the first product and few rows of the second, as a step's are; tiles of both; and few rows of either product,
/// which are asked for by a development build alone (`Plain::few_by_outputs`).
const FEW: [usize; 4] = [1, 2, 3, 4];
const STEP: [usize; 12] = [1, 2, 3, 4, 5, 8, 16, 17, 40, 49, 63, 64];
const MANY: [usize; 9] = [65, 128, 129, 200, 256, 257, 330, 512, 513];

/// Whether all of it held for `c`, or this GPU or shape has none of these kernels; with a clock, the times for each of `rows` rows too.
pub(super) fn check(dev: &Dev, c: &Case, rows: &[usize], planted: bool, clock: Option<&Clock>) -> Result<bool> {
    let ((d, streams, rank), s) = (c.shape, dev.stream);
    if !here(dev) || !takes(d, streams, rank) {
        return Ok(true);
    }
    let k = d * streams;
    let timed = || rows.iter().copied().filter(|_| clock.is_some());
    let most = timed().fold(LONG, usize::max);
    let before = Before::new(dev, k, rank, timed().chain([LONG]), c.held)?;
    let mut r = Rng(0x5EED_0000_0000_0031 + (c.bits * 131 + k + rank) as u64);
    let xs: Vec<u16> = (0..LONG * k).map(|_| bf16((0..4).map(|_| r.f(-1.0, 1.0)).sum::<f32>())).collect();
    let x = Buf::new(most * k * 2)?;
    for from in (0..most).step_by(LONG) {
        x.write(from * k * 2, &xs[..LONG.min(most - from) * k])?;
    }
    let mats = |i: usize, inject: bool| Mats { down: &c.held[i].0.pack, up: &c.held[i].1.pack, inject: if inject { c.inject.0.ptr } else { 0 }, d, streams };
    let mut plain = Plain::load(dev)?;
    let mut outputs = Plain::load(dev)?;
    outputs.few_by_outputs(true);
    plain.few_by_outputs(false);
    for p in [&mut plain, &mut outputs] {
        (0..c.held.len()).try_for_each(|i| p.hold(s, &mats(i, true), None))?;
    }
    // the values given beside a pack are those multiplied by, not its codes': the first mix with its down product's halved, off the exact mix of these no further than the codes' own run is off theirs
    let half: Vec<u16> = c.hats[0].iter().map(|&v| if v & 0x7f80 > 0x0080 { v - 0x0080 } else { v & 0x8000 }).collect();
    let mut given = Plain::load(dev)?;
    given.hold(s, &mats(0, true), Some([if planted { c.hats[0] } else { &half }, c.hats[1]]))?;
    let lost = if planted {
        let mut p = Plain::load(dev)?;
        p.hold(s, &mats(0, true), None)?;
        dev.sync()?;
        p.lose(&mats(0, true), rank - 1)?;
        Some(p)
    } else {
        None
    };
    let outs = Outs::new(LONG, c.shape)?;
    let at = |row: usize| outs.rows(x.ptr + (row * k * 2) as u64);
    // SAFETY (all of these): live device buffers of the sizes the launches read and write.
    let of = |p: &Plain, from: usize, n: usize, inject: bool| -> Result<Out> {
        outs.clear()?;
        unsafe { p.run(s, &mats(0, inject), at(from), n)? };
        outs.read(dev)
    };
    let (few, step, long) = (of(&outputs, 0, 4, true)?, of(&plain, 0, 64, true)?, of(&plain, 0, LONG, true)?);
    outs.clear()?;
    unsafe { before.run(s, &mats(0, true), at(0), LONG)? };
    let old = outs.read(dev)?;
    // each pass's rows with the bits they have in the longest of its kind, and nothing written past them; the first launch is the same one for 64 rows and for more
    let bits = |o: &Out| o.inj[..64 * streams].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (mut other, mut runs) = (usize::from(step.mid[..64 * rank] != long.mid[..64 * rank] || bits(&step) != bits(&long)), 1usize);
    for (by, passes, all, of_all) in [(&outputs, &FEW[..], &few, 4), (&plain, &STEP[..], &step, 64), (&plain, &MANY[..], &long, LONG)] {
        for &n in passes {
            let from = (of_all - n) / 2;
            for inject in [true, false] {
                let mut got = of(lost.as_ref().filter(|_| n == 129).unwrap_or(by), from, n, inject)?;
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
    let (mut values, mut codes, by_values) = (Off::<1>::new(), Off::<1>::new(), of(&given, 0, 64, true)?);
    for row in [0usize, 7, 31, 63] {
        let xr = &xs[row * k..(row + 1) * k];
        values.row(c.shape, [&half, c.hats[1], c.hats[2]], xr, row, [&by_values]);
        codes.row(c.shape, c.hats, xr, row, [&step]);
    }
    let own = (0..3).all(|part| values.rel(part)[0] <= codes.rel(part)[0] * 2.0 + 1e-6);
    // against the exact mix, each kind of pass beside the launches before
    let (mut good, mut told) = (other == 0 && own, Vec::new());
    for (name, all, rows) in [("few", &few, &[0usize, 1, 2, 3][..]), ("step", &step, &[0, 7, 8, 31, 63]), ("many", &long, &[0, 63, 64, 200, LONG - 1])] {
        let mut off = Off::<2>::new();
        for &row in rows {
            off.row(c.shape, c.hats, &xs[row * k..(row + 1) * k], row, [all, &old]);
        }
        good &= off.near(0);
        let two = |v: [f64; 2]| format!("{:.2e} {:.2e}", v[0], v[1]);
        told.push(format!("{name}: activation {}, weights {}, mix {}", two(off.rel(0)), two(off.rel(1)), two(off.rel(2))));
    }
    println!(
        "{}   by plain matrices: {other} of {runs} runs with other bits; by values given beside a pack {:.2e}, {:.2e}, {:.2e} off their exact mix{}; off the exact mix, so and before: {}",
        if good { "ok  " } else { "FAIL" },
        values.rel(0)[0],
        values.rel(1)[0],
        values.rel(2)[0],
        if own { "" } else { ", which is not theirs" },
        told.join("; ")
    );
    let Some(clock) = clock else { return Ok(good) };
    let outs = Outs::new(most, c.shape)?;
    for &n in rows {
        let to = outs.rows(x.ptr);
        let old = |i: usize| unsafe { before.run(s, &mats(i, true), to, n) };
        let by = |i: usize| unsafe { plain.run(s, &mats(i, true), to, n) };
        println!("  {n:>4} rows: before {:6.1} us; by plain matrices {:6.1} us ({})", clock.time(&old)?, clock.time(&by)?, clock.split(&by)?);
        if n <= FEW.len() {
            let by = |i: usize| unsafe { outputs.run(s, &mats(i, true), to, n) };
            println!("  {n:>4} rows: with a block an output of the first product {:6.1} us ({})", clock.time(&by)?, clock.split(&by)?);
        }
    }
    Ok(good)
}
