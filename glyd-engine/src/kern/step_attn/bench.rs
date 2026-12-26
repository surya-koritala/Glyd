//! `glyd-engine stepattnbench [--shapes 0,1,2,3] [--rows 1,4,8,16,32,48,64] [--lens 256,1024,4000,16000] [--together 1,4] [--units 0,64,128] [--ctx 32768] [--reps 200] [--mb 256]`: the attention of a step's rows by
//! the two kernels that the engine has for it, alone: the decode attention (src/fold.rs `kv_attn`: `fold_kv_attn_bf16_*`, its plan, its rows joined and its merge as a step has them), and the tiles of a step's rows
//! (kernels/step_attn.cu). At the shapes that a step gives the first of them though the tiles have a form for the head's width: their limit of query heads to a key head (`FEWEST_HEADS`) is open here.
//!
//! Each time is a call's in a graph of --reps of them, one behind the other with no event between, over copies of the keys and values enough to be read from memory and not from the L2 cache. The two take turns, twice
//! each, the better time counts, and the furthest that a kernel's two times lie apart is said: a difference no larger than that is none. The tiles' launches may begin before the one before them has ended (their
//! first statement waits), as in a step: their time with every launch waiting for that end is beside it. The grids are said, and how many of their blocks have work.
//!
//! --together: how many rows of a conversation stand side by side (its own token and the guesses after it). --units: the keys of a part of the tiles, 0 the kernel's own rule for a step of many rows and 1 that for one of a
//! few (`Cut::of`); another is a power of two of 64 at least, left out where a row would have more parts than there are places. Every timing is of outputs that agree: the furthest a query head's values by the tiles lie from the decode attention's is held
//! to a bound, and a line past it is a FAIL and ends the command with an error.

use super::{Cut, Slots, StepTiles, FEW_PLACES, FEW_ROOM, FEW_WIDTH, FORMS, PLACES};
use crate::args::Args;
use crate::dev::{copy_d2d_async, launched_in, Buf, Dev, Timer};
use crate::device::hold_early;
use crate::dynamic::attn::{decode_plan, sl2, AttnArgs, MAX_DG, SPLITS};
use crate::ffi::{err, Result};
use crate::fold::{decode_floor, joined_most, joined_tiles, kv_decode_bf16, kv_decode_workspace, kv_joined, kv_ppc_min, kv_shares, Joined};

/// What, the query heads, the key heads, a head's width, the window (0: every key), and the most key heads that the model's layers of this kind have (the decode attention's plan is by them).
type Shape = (&'static str, usize, usize, usize, usize, usize);
const SHAPES: [Shape; 6] = [
    ("16 query heads of 256 over 8, a window of 1,024", 16, 8, 256, 1_024, 8),
    ("16 query heads of 512 over 1", 16, 1, 512, 0, 8),
    ("32 query heads of 128 over 8", 32, 8, 128, 0, 8),
    ("16 query heads of 256 over 4", 16, 4, 256, 0, 4),
    ("16 query heads of 128 over 8", 16, 8, 128, 0, 8),
    // (asked for with --shapes: as many query heads to a key head as a call of the decode attention takes)
    ("32 query heads of 128 over 4", 32, 4, 128, 0, 4),
];
/// The shapes timed where none is asked for.
const ASKED: [usize; 5] = [0, 1, 2, 3, 4];

/// How far a query head's values may lie from the other kernel's, a share of their size: both round the probabilities and the output to 16 bits, and add in orders of their own.
const OFF: f64 = 0.02;

/// The rows of a launch: conversation c has the rows c together to (c + 1) together, the last of them the one that reads `len` tokens.
struct Rows {
    n: usize,
    together: usize,
    len: usize,
}

impl Rows {
    fn conversations(&self) -> usize {
        self.n.div_ceil(self.together)
    }

    /// Row t's conversation, and the tokens it reads its keys among.
    fn at(&self, t: usize) -> (usize, usize) {
        let (c, j) = (t / self.together, t % self.together);
        let rows = self.together.min(self.n - c * self.together);
        (c, self.len + j + 1 - rows)
    }
}

/// How the keys of a row of a window of `window` keys whose tokens are `len` are cut into parts of `unit` keys (0 and 1: by the kernel's own rules); None where a row would have more parts than places.
fn cut(window: usize, len: usize, unit: usize) -> Option<Cut> {
    if unit < 2 {
        return Some(Cut::of(window, unit == 1));
    }
    let places = if window == 0 { len.div_ceil(unit) } else { window.div_ceil(unit) + 2 };
    (places <= FEW_PLACES).then_some(Cut { unit: unit as i32, places, room: if places <= PLACES { PLACES } else { FEW_ROOM } })
}

/// The blocks of the tiles' launch that have work: a key head's for each `most` rows of a conversation and each part of the keys that they read.
fn working(rows: &Rows, (nk, g, block_rows): (usize, usize, usize), window: usize, cut: Cut) -> usize {
    let most = block_rows / g;
    let of = |c: usize| -> usize {
        let last = rows.n.min((c + 1) * rows.together);
        // (a block's rows are of parts equally long: a run ends where a part's length changes)
        let unit_of = |t: usize| cut.unit_at(rows.at(t).1 - 1);
        let (mut t, mut blocks) = (c * rows.together, 0);
        while t < last {
            let u = unit_of(t);
            let end = (t..last.min(t + most)).take_while(|&i| unit_of(i) == u).last().unwrap_or(t);
            let first = if window > 0 { rows.at(t).1.saturating_sub(window) } else { 0 };
            blocks += (rows.at(end).1 - 1) / u - first / u + 1;
            t = end + 1;
        }
        blocks
    };
    nk * (0..rows.conversations()).map(of).sum::<usize>()
}

pub(crate) fn run(a: &Args) -> Result<()> {
    let list = |name: &str, or: &[usize]| crate::logits::sums::numbers(a, name).map(|v| v.unwrap_or_else(|| or.to_vec()));
    let (which, counts, lens) = (list("shapes", &ASKED)?, list("rows", &[1, 4, 8, 16, 32, 48, 64])?, list("lens", &[256, 1_024, 4_000, 16_000])?);
    let (together, units) = (list("together", &[1, 4])?, list("units", &[0])?);
    let (ctx, reps, mb) = (a.num("ctx", 32_768usize)?, a.num("reps", 200usize)?, a.num("mb", 256usize)?);
    if which.iter().any(|&w| w >= SHAPES.len()) || counts.contains(&0) || together.contains(&0) || lens.iter().any(|&l| l < 64 || l > ctx) || reps == 0 {
        return err(format!("--shapes: 0 to {}; --rows and --together: 1 or more; --lens: 64 to --ctx; --reps: 1 or more", SHAPES.len() - 1));
    }
    if units.iter().any(|&u| u > 1 && (u < 64 || !u.is_power_of_two())) {
        return err("--units: 0, 1, or powers of two from 64 on");
    }
    let dev = Dev::new(0)?;
    if crate::dev::smem64() {
        return err("a step's rows in tiles: not on a GPU whose blocks have 64 KiB");
    }
    let mut tiles = StepTiles::new(&dev)?;
    tiles.fewest = 1;
    let lib = crate::ffi::Lib::find()?;
    println!("{} (sm_{}{}, {} processors): the attention of a step's rows, us a call, {reps} calls a graph", dev.name, dev.cc.0, dev.cc.1, dev.sms);
    let mut fails = 0;
    for shape in which.iter().map(|&w| SHAPES[w]) {
        for &len in &lens {
            // (a window that is full is the same at any longer length)
            if shape.4 > 0 && len > 4 * shape.4 {
                continue;
            }
            for (&k, &n) in together.iter().flat_map(|k| counts.iter().map(move |n| (k, n))).filter(|x| x.1 >= x.0) {
                fails += times(&dev, &lib, &tiles, shape, &Rows { n, together: k, len }, &units, (ctx, reps, mb))?;
            }
        }
    }
    match fails {
        0 => Ok(()),
        n => err(format!("stepattnbench: {n} timings of outputs that do not agree")),
    }
}

/// The furthest that a query head's values `got` lie from `want`, a share of their size.
fn furthest(got: &[u16], want: &[u16], d: usize) -> f64 {
    let value = |v: u16| f32::from_bits((v as u32) << 16) as f64;
    let off = |(g, w): (&[u16], &[u16])| {
        let (e, s) = g.iter().zip(w).fold((0f64, 0f64), |(e, s), (&g, &w)| (e + (value(g) - value(w)).powi(2), s + value(w).powi(2)));
        let x = (e / s).sqrt();
        if x.is_nan() {
            f64::INFINITY
        } else {
            x
        }
    };
    got.chunks(d).zip(want.chunks(d)).map(off).fold(0f64, f64::max)
}

/// The two kernels at one shape and number of rows, a line each; how many of the tiles' outputs are not the decode attention's.
fn times(
    dev: &Dev,
    lib: &crate::ffi::Lib,
    tiles: &StepTiles,
    (what, nq, nk, d, window, heads): Shape,
    rows: &Rows,
    units: &[usize],
    (ctx, reps, mb): (usize, usize, usize),
) -> Result<usize> {
    let (s, n, g) = (dev.stream, rows.n, nq / nk);
    let (sp, convs, blocks) = (g.div_ceil(MAX_DG), rows.conversations(), rows.len.div_ceil(16));
    // One conversation's keys and values, put in every conversation's place of every copy: what is read is its own memory each time.
    let (one, set) = (blocks * 16 * nk * d, convs * blocks * 16 * nk * d);
    let copies = (mb << 20).div_ceil(4 * set).max(1);
    let mut seed = 0x2026_1226_0d0c_0001u64;
    let mut bits = |m: usize| -> Vec<u16> {
        (0..m)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                // (a value of 2^-7 to 2, either sign)
                (0x3C00 | (seed >> 52) as u16 & 0x03FF) ^ ((seed >> 63) as u16) << 15
            })
            .collect()
    };
    let filled = |v: Vec<u16>| -> Result<Buf> {
        let b = Buf::new(2 * copies * set)?;
        b.write(0, &v)?;
        // SAFETY: a buffer of so many times the bytes just written, which are not written again.
        (1..copies * convs).try_for_each(|c| unsafe { copy_d2d_async(b.ptr + (2 * c * one) as u64, b.ptr, 2 * one, s) })?;
        Ok(b)
    };
    let (kb, vb) = (filled(bits(one))?, filled(bits(one))?);
    let ints = |v: Vec<i32>| -> Result<Buf> {
        let b = Buf::new(4 * v.len())?;
        b.write(0, &v)?;
        Ok(b)
    };
    let qb = Buf::new(2 * n * nq * d)?;
    qb.write(0, &bits(n * nq * d))?;
    // (a conversation's blocks from its last to its first; a table a conversation for the tiles, and one a row's call for the decode attention)
    let blocks_of = |c: usize| (0..blocks).map(move |b| ((c + 1) * blocks - 1 - b) as i32);
    let slot_tabs = ints((0..convs).flat_map(blocks_of).collect())?;
    let row_tabs = ints((0..n * sp).flat_map(|b| blocks_of(rows.at(b / sp).0)).collect())?;
    let slots = ints((0..n).map(|t| rows.at(t).0 as i32).collect())?;
    let kpos = ints((0..n).map(|t| rows.at(t).1 as i32 - 1).collect())?;
    let first_of = |len: usize| if window > 0 { len.saturating_sub(window) } else { 0 };
    let lens = ints((0..n * sp).map(|b| rows.at(b / sp).1 as i32).collect())?;
    let first = ints((0..n * sp).map(|b| first_of(rows.at(b / sp).1) as i32).collect())?;
    // The decode attention as a step plans it: its splits by the context and the window, and the rows of a conversation that its blocks take together.
    let splits = decode_plan(lib, heads, window, ctx)?;
    let (shape, scale) = ((nk as i64, (g / sp) as i64, d as i64), (d as f64).powf(-0.5));
    let ws = Buf::zeroed(kv_decode_workspace((n * sp) as i64, shape.0, shape.1, shape.2, splits)?)?;
    let led = Buf::zeroed(4 * n * sp)?;
    let joined = Joined { led: led.ptr, tiles: joined_tiles(g / sp, n * sp) };
    // SAFETY: buffers made here of the sizes the kernel reads and writes.
    unsafe { kv_joined(slots.ptr, (n, sp, nk), (lens.ptr, first.ptr), splits, joined_most(g / sp, joined.tiles), led.ptr, s)? };
    let out = [Buf::zeroed(2 * n * nq * d)?, Buf::zeroed(2 * n * nq * d)?];
    let stride = (nq * d / sp) as i64;
    let copy = |i: usize| (2 * (i % copies) * set) as u64;
    let decode = |i: usize| -> Result<()> {
        // SAFETY: as above, alive while the graphs run; read after a synchronize.
        let taken = unsafe {
            kv_decode_bf16(
                (qb.ptr, stride),
                (kb.ptr + copy(i), vb.ptr + copy(i), row_tabs.ptr, blocks as i64, 0),
                (lens.ptr, first.ptr, (n * sp) as i64, splits),
                shape,
                (scale, false),
                (out[0].ptr, stride),
                (ws.ptr, ws.bytes),
                joined,
                s,
            )?
        };
        if taken {
            Ok(())
        } else {
            err(format!("{what}: not a shape of the decode attention"))
        }
    };
    let part = Buf::zeroed(n * nq * FEW_ROOM * (d + 2) * 4)?;
    let args = AttnArgs {
        d: d as i32,
        n: n as i32,
        nq: nq as i32,
        nk: nk as i32,
        window: window as i32,
        cap: (convs * blocks * 16) as i32,
        os: (nq * d) as i32,
        S: SPLITS as i32,
        q_scale: 1.0,
        scale: scale as f32,
        sl2: sl2(scale as f32),
        qo: qb.ptr,
        kpos: kpos.ptr,
        part: part.ptr,
        out: out[1].ptr,
        ..AttnArgs::default()
    };
    let of = Slots { slots: slots.ptr, tab: slot_tabs.ptr, stride: blocks, several: rows.together > 1 };
    let step = |i: usize, cut: Cut| -> Result<()> {
        let a = AttnArgs { kc: kb.ptr + copy(i), vc: vb.ptr + copy(i), ..args };
        // SAFETY: as above.
        if unsafe { tiles.launch_cut(s, &a, Some(of), None, cut)? } {
            Ok(())
        } else {
            err(format!("{what}: not a shape of the tiles"))
        }
    };
    let read = |b: &Buf| -> Result<Vec<u16>> {
        dev.sync()?;
        let mut v = vec![0u16; n * nq * d];
        b.read(0, &mut v)?;
        Ok(v)
    };
    let timer = Timer::new()?;
    // (a call's time in a graph of them: the best of three runs, after one that is not timed)
    let time = |held: bool, f: &dyn Fn(usize) -> Result<()>| -> Result<f64> {
        hold_early(held);
        let graph = dev.capture(|| (0..reps).try_for_each(f));
        hold_early(false);
        let graph = graph?;
        let mut best = f64::MAX;
        for turn in 0..4 {
            timer.start(s)?;
            // SAFETY: the graph's buffers are alive (above).
            unsafe { graph.launch(s)? };
            let ms = timer.stop(s)? as f64;
            if turn > 0 {
                best = best.min(ms * 1e3 / reps as f64);
            }
        }
        Ok(best)
    };
    let cuts: Vec<(usize, Cut)> =
        units.iter().filter_map(|&u| cut(window, rows.len, u).map(|c| (u, c))).filter(|(_, c)| c.room <= PLACES || d as i32 <= FEW_WIDTH).collect();
    // By turns, twice: the decode attention, then the tiles of each cut, begun early and not.
    let (mut old, mut new) = (Vec::new(), vec![[Vec::new(), Vec::new()]; cuts.len()]);
    for _ in 0..2 {
        old.push(time(false, &decode)?);
        for ((_, c), t) in cuts.iter().zip(&mut new) {
            t[0].push(time(false, &|i| step(i, *c))?);
            t[1].push(time(true, &|i| step(i, *c))?);
        }
    }
    let best = |v: &[f64]| v.iter().copied().fold(f64::MAX, f64::min);
    let apart = |v: &[f64]| v.iter().copied().fold(0.0, f64::max) - best(v);
    let (made, names) = launched_in(|| decode(0));
    made?;
    let want = read(&out[0])?;
    let mut leads = vec![0i32; n * sp];
    led.read(0, &mut leads)?;
    let ppc = kv_ppc_min() as i64;
    let floor = decode_floor(n * sp, nk)?;
    let shares = |b: usize| {
        let len = rows.at(b / sp).1;
        splits.min(kv_shares((len.div_ceil(16) - first_of(len) / 16) as i64, ppc, floor))
    };
    let busy = nk as i64 * (0..n * sp).filter(|&b| leads[b] > 0).map(shares).sum::<i64>();
    let head = format!("{what}, {} tokens, {n} rows, {} a conversation", rows.len, rows.together);
    let t_old = best(&old);
    println!(
        "{head}: {t_old:.2} (its two {:.2} apart) by {}: grid {nk} x {} x {splits} of 128 threads, {busy} blocks with work",
        apart(&old),
        names.join(" and "),
        n * sp
    );
    let &(_, warps, groups, _) = FORMS.iter().find(|f| f.0 as usize == d).expect("a form of the head's width");
    let mut fails = 0;
    for ((unit, c), t) in cuts.iter().zip(&new) {
        step(0, *c)?;
        let off = furthest(&read(&out[1])?, &want, d);
        let (early, waiting) = (best(&t[0]), best(&t[1]));
        let held = off <= OFF;
        fails += !held as usize;
        println!(
            "{} {head}: {early:.2} ({:+.0}%; its two {:.2} apart; {waiting:.2} with every launch waiting) by the tiles, parts of {}: grid {n} x {nk} x {} of {} threads, {} blocks with work; the furthest head {off:.1e} away",
            if held { "ok  " } else { "FAIL" },
            100.0 * (early / t_old - 1.0),
            apart(&t[0]),
            match unit {
                0 => "its own rule".to_string(),
                1 => "its rule for a few rows".to_string(),
                _ => format!("{unit} keys"),
            },
            c.places,
            32 * warps * groups,
            working(rows, (nk, g, 16 * groups as usize), window, *c),
        );
    }
    Ok(fails)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation's rows end at the length asked for, one token after another, and the last conversation has what rows are left.
    #[test]
    fn a_conversations_rows_end_at_its_length() {
        let r = Rows { n: 6, together: 4, len: 100 };
        assert_eq!((0..6).map(|t| r.at(t)).collect::<Vec<_>>(), [(0, 97), (0, 98), (0, 99), (0, 100), (1, 99), (1, 100)]);
        assert_eq!(r.conversations(), 2);
    }

    /// The parts asked for have places of their own, or are left out; and the blocks that have work are those of the parts that a row reads.
    #[test]
    fn the_parts_fit_their_places() {
        let of = |window, len, unit| cut(window, len, unit).map(|c| (c.unit, c.places, c.room));
        assert_eq!([0, 1, 128, 64].map(|unit| of(1_024, 4_000, unit)), [Some((256, 6, 16)), Some((64, 18, 33)), Some((128, 10, 16)), Some((64, 18, 33))]);
        assert_eq!([0, 1, 64].map(|unit| of(0, 1_024, unit)), [Some((0, 16, 16)), Some((-1, 32, 33)), Some((64, 16, 16))]);
        assert_eq!((of(0, 2_048, 64), of(0, 2_049, 64)), (Some((64, 32, 33)), None));
        let one = |len: usize| Rows { n: 1, together: 1, len };
        let by = |window, unit| cut(window, 1_024, unit).expect("a cut that has the places");
        // (a row of 1,024 keys from the first on: four parts of 256; of 1,024 from the middle of a part on: five)
        assert_eq!(working(&one(1_024), (8, 2, 32), 1_024, by(1_024, 0)), 8 * 4);
        assert_eq!(working(&one(4_000), (8, 2, 32), 1_024, by(1_024, 0)), 8 * 5);
        assert_eq!(working(&one(4_000), (8, 2, 32), 1_024, by(1_024, 128)), 8 * 9);
        // (four rows of a conversation in one block a part, four conversations in four)
        assert_eq!(working(&Rows { n: 4, together: 4, len: 1_024 }, (8, 4, 64), 0, by(0, 0)), 8 * 4);
        assert_eq!(working(&Rows { n: 4, together: 1, len: 1_024 }, (8, 4, 64), 0, by(0, 0)), 8 * 4 * 4);
    }
}
