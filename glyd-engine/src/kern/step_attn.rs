//! The attention of a step's rows in tiles of keys, the rows of a sequence together and its keys in parts beside each other (kernels/step_attn.cu): the layers and the GPUs that take it, and the parts.

use crate::dev::{ArgsOf, ByArgs, Dev};
use crate::dynamic::attn::{AttnArgs, SPLITS};
use crate::ffi::{Result, Stream};
use crate::launch;

use super::prompt_attn::smem;

/// The most parts of a row's keys, for each of which a step has room (`AttnArgs::part`).
const PLACES: usize = SPLITS;

/// The keys of the shortest part. (A part costs a block's start beside its keys, a few tiles' time: not timed at other lengths.)
const SHORTEST: usize = 256;

/// The fewest query heads to a key head that take it. A block's 64 packed rows are a sequence's rows times these: with fewer, a step of a row a sequence leaves most of the block empty, and the kernel before
/// it, a warp a query head, reads as fast by its instructions. (By the kernels' instructions, not timed.)
const FEWEST_HEADS: i32 = 4;

/// The GPU classes whose steps take it: the class, and the fewest processors. Hopper's: there a step spent much of its time in the attention of layers of many query heads to several key heads.
/// A class belongs here once a whole model's steps were timed on it and its replies held to the release's.
const CLASSES: &[((i32, i32), i32)] = &[((9, 0), 114)];

/// Whether a GPU of the class `cc` with `sms` processors takes it (`CLASSES`).
pub(crate) fn class_takes(cc: (i32, i32), sms: i32) -> bool {
    CLASSES.iter().any(|&(class, fewest)| class == cc && sms >= fewest)
}

/// The keys of a part of an attention over a window of `window` keys: a power of two, the window at most eight of them. 0 where it reads every key: the parts' length then follows from the row (`unit_at`).
fn window_unit(window: usize) -> usize {
    if window == 0 {
        0
    } else {
        (window.next_power_of_two() / 8).max(SHORTEST)
    }
}

/// The places of the parts of a row's keys: those of a window as long as its parts reach, with the rows of its block; else all.
fn places(window: usize) -> usize {
    if window == 0 {
        PLACES
    } else {
        window.div_ceil(window_unit(window)) + 2
    }
}

/// The keys of a part of a row whose last key is at `p` (kernels/step_attn.cu `sa_unit`, the same).
#[cfg(test)]
fn unit_at(p: usize, unit: usize) -> usize {
    if unit > 0 {
        unit
    } else {
        ((p + 1).next_power_of_two() / PLACES).max(SHORTEST)
    }
}

/// The sequences of a step's rows: each row's slot, the first slot's block table, and the entries from one slot's to the next's.
#[derive(Clone, Copy)]
pub(crate) struct Slots {
    pub slots: u64,
    pub tab: u64,
    pub stride: usize,
}

/// The rows of a step that the tiles leave to another launch: those at the position `from` and past it, each of `parts` parts that the launch has left in `AttnArgs::part` (`Picks::leave`: rows for which an indexer
/// picks among their keys), for the merge to add as it adds the tiles'.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Others {
    pub from: usize,
    pub parts: usize,
}

type Kern = ByArgs<ArgsOf<crate::kt::attn_step_64>>;

/// A form of the kernel: its warps, the packed rows of a block and its shared memory.
struct Form {
    d: i32,
    kern: Kern,
    warps: u32,
    rows: i32,
    smem: u32,
}

/// The forms' shapes (kernels/step_attn.cu): a head's width, the warps that share 16 rows, how many times 16 rows a block has, and the keys of a tile.
const FORMS: [(u32, u32, u32, u32); 5] = [(64, 1, 4, 64), (128, 1, 4, 32), (192, 1, 4, 32), (256, 2, 2, 32), (512, 4, 2, 32)];

/// The forms, loaded where a GPU takes them.
pub(crate) struct StepTiles {
    forms: Vec<Form>,
    /// Whether they take the rows of an attention over an indexer's picks that read every key (a development build's GLYD_ENGINE_STEP_PICKED=0: those stay the picks' kernel's).
    pub picked: bool,
    merge: crate::kt::attn_step_merge,
}

impl StepTiles {
    /// The forms for the GPU `dev`, None where its class keeps the kernels before (`CLASSES`); a development build's GLYD_ENGINE_STEP_ATTN=1 asks for them on any, =0 on none.
    pub fn load(dev: &Dev) -> Result<Option<StepTiles>> {
        let on = match crate::tune!("GLYD_ENGINE_STEP_ATTN").as_deref() {
            Some(way) => way != "0",
            None => class_takes(dev.cc, dev.sms),
        };
        // (blocks of 64 KiB, AMD's and Turing's, hold none of the wide heads' forms)
        if on && !crate::dev::smem64() {
            StepTiles::new(dev).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The forms that a block of the GPU has the shared memory for.
    fn new(dev: &Dev) -> Result<StepTiles> {
        let room = dev.smem_optin()?;
        let kernels = [
            dev.by_args::<crate::kt::attn_step_64>()?,
            dev.by_args::<crate::kt::attn_step_128>()?,
            dev.by_args::<crate::kt::attn_step_192>()?,
            dev.by_args::<crate::kt::attn_step_256>()?,
            dev.by_args::<crate::kt::attn_step_512>()?,
        ];
        let mut forms = Vec::new();
        for (kern, (d, warps, groups, keys)) in kernels.into_iter().zip(FORMS) {
            let smem = smem(d, warps, groups, keys, false);
            if smem <= room {
                kern.allow_smem(smem)?;
                forms.push(Form { d: d as i32, kern, warps: warps * groups, rows: 16 * groups as i32, smem });
            }
        }
        let picked = crate::tune!("GLYD_ENGINE_STEP_PICKED").is_none_or(|v| v != "0");
        Ok(StepTiles { forms, picked, merge: dev.typed()? })
    }

    /// The form of an attention: by its shape alone. None for one that reads its keys by a mask, a bias or a window on both sides or whose scores are rounded to
    /// bf16, and for heads of other widths or numbers.
    fn form(&self, a: &AttnArgs) -> Option<&Form> {
        let plain =
            a.pick == 0 && a.rel == 0 && a.pbias == 0 && a.two == 0 && a.sbf16 == 0 && (a.dv == 0 || a.dv == a.d || a.gate == 0) && a.S as usize >= PLACES;
        let heads = a.nq / a.nk;
        self.forms.iter().find(|f| f.d == a.d && plain && (FEWEST_HEADS..=f.rows).contains(&heads))
    }

    /// Whether it takes such an attention (`form`).
    pub(crate) fn takes(&self, a: &AttnArgs) -> bool {
        self.form(a).is_some()
    }

    /// The attention of `a.n` rows, each at its own position (`a.kpos`; negative: no row), into `a.out`, with the gate where there is one. of: their sequences, those of one side by side at rising
    /// positions; None: one sequence's rows, over the ring or through the table `a` names. others: the rows that another launch has left the parts of. False, and nothing done, where the attention is not one it takes
    /// (`form`).
    ///
    /// # Safety
    /// As `KernAttn::decode`; the slots' tables hold the places of every key the rows read.
    pub unsafe fn launch(&self, s: Stream, a: &AttnArgs, of: Option<Slots>, others: Option<Others>) -> Result<bool> {
        let Some(f) = self.form(a) else { return Ok(false) };
        let (window, d) = (a.window.max(0) as usize, a.d as u32);
        let (unit, places) = (window_unit(window) as i32, places(window));
        let (below, parts) = others.map_or((i32::MAX, 0), |o| (o.from as i32, o.parts as i32));
        let (slots, a) = match of {
            Some(x) => (x.slots, AttnArgs { tab: x.tab, tstride: x.stride as i64, ..*a }),
            None => (0, AttnArgs { tstride: 0, ..*a }),
        };
        launch!(f.kern, [a.n as u32, a.nk as u32, places as u32], [32 * f.warps, 1, 1], smem f.smem, s; a, slots, unit, below)?;
        launch!(self.merge, [a.n as u32, a.nq as u32, 1], [d, 1, 1], s; a, unit, places as i32, below, parts)?;
        Ok(true)
    }
}

/// attncheck's shapes: what, a head's width, the query heads, the key heads, the window, the soft-cap, whether there is a sink a query head, whether there is a gate, and the position from which on an indexer picks among
/// a row's keys (0: none does).
#[cfg(feature = "dev")]
type Shape = (&'static str, usize, usize, usize, usize, f32, bool, bool, usize);
#[cfg(feature = "dev")]
const SHAPES: [Shape; 8] = [
    ("32 query heads of 128 over 2", 128, 32, 2, 0, 0.0, false, false, 0),
    ("20 query heads of 64 over 4, a sink each", 64, 20, 4, 0, 0.0, true, false, 0),
    ("20 query heads of 64 over 4, a window of 1,024, a sink each", 64, 20, 4, 1_024, 0.0, true, false, 0),
    ("32 query heads of 128 over 2, a window of 4,000, gated", 128, 32, 2, 4_000, 0.0, false, true, 0),
    ("64 query heads of 192 over 4, a window of 128, a sink each", 192, 64, 4, 128, 0.0, true, false, 0),
    ("8 query heads of 256 over 2, scores capped at 5", 256, 8, 2, 0, 5.0, false, false, 0),
    ("16 query heads of 512 over 2", 512, 16, 2, 0, 0.0, false, false, 0),
    ("16 query heads of 256 over 2, gated, an indexer's picks from position 4,094 on", 256, 16, 2, 0, 0.0, false, true, 4_094),
];

/// attncheck's steps of sequences of 1 to 5,000 tokens in pages, each with its own token and some guesses, one of them past the length at which the parts of its keys become longer (`unit_at`), with padding rows
/// between and after them. Every row of every head is held to the sums in fp64 by itself; the rows alone, through the slots and through their own table, and the sequences in another order give the step's
/// bits; a padding row is zeros; the blocks a row may not read hold no numbers; and one key read from the place beside its own has to be seen. Where an indexer picks among the keys of rows from a position on, a
/// sequence has rows on both sides of it, those from it on are the picks' kernel's (`Picks::leave`, every key up to the row's own picked, so the sums are the same ones), and a row that neither launch takes has to be
/// seen. False where one of these is not so, or where a GPU whose steps take the tiles has no room for one of them.
#[cfg(feature = "dev")]
pub(crate) fn check(dev: &Dev, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    if crate::dev::smem64() {
        println!("     a step's rows in tiles: not on a GPU whose blocks have 64 KiB");
        return Ok(true);
    }
    use crate::{dev::Buf, muse::bf};
    // (each sequence's slot, the tokens before its rows, and its rows)
    const SEQS: [(usize, usize, usize); 6] = [(4, 0, 1), (1, 300, 4), (5, 1_290, 5), (0, 4_092, 7), (2, 4_990, 3), (3, 15, 9)];
    // The distance of one row's values from the exact ones, a share of their size: the probabilities' rounding to bf16 and the output's.
    const OFF: f64 = 0.006;
    let (tiles, picks) = (StepTiles::new(dev)?, crate::kern::picks::Picks::load(dev)?);
    let up = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 2)?;
        b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
        Ok(b)
    };
    let ints = |v: &[i32]| -> Result<Buf> {
        let b = Buf::new(4 * v.len())?;
        b.write(0, v)?;
        Ok(b)
    };
    let blocks = SEQS.map(|(_, start, n)| (start + n).div_ceil(16));
    let (all, tlen) = (blocks.iter().sum::<usize>(), blocks.into_iter().max().unwrap_or(1) + 3);
    // the step's rows: (sequence, position), None a padding row
    let rows: Vec<Option<(usize, usize)>> = SEQS
        .iter()
        .enumerate()
        .flat_map(|(i, &(_, start, n))| (0..n).map(move |j| Some((i, start + j))).chain((i == 2).then_some(None)))
        .chain([None, None])
        .collect();
    let (mut ok, room, takes) = (true, dev.smem_optin()?, class_takes(dev.cc, dev.sms));
    for (what, d, nq, nk, window, softcap, sinks, gated, from) in SHAPES {
        let needs = FORMS.iter().find(|f| f.0 as usize == d).map_or(0, |&(d, warps, groups, keys)| smem(d, warps, groups, keys, false));
        if let Some((held, line)) = super::no_room(needs, room, takes) {
            println!("{line} a step's rows of {what}");
            ok &= held;
            continue;
        }
        let (g, w, row, scale) = (nq / nk, nk * d, nq * d, (d as f32).powf(-0.5));
        // (queries so wide that the scores spread by about 1.3: a row reads hundreds of its keys)
        let wide = 2.0 / (scale * (d as f32).sqrt());
        // (the last block is no sequence's: no numbers, where the tables point for every block that no row may read)
        let (mut kk, mut vv) = (rnd((all + 1) * 16 * w, -2.0, 2.0), rnd((all + 1) * 16 * w, -2.0, 2.0));
        kk[all * 16 * w..].fill(f32::NAN);
        vv[all * 16 * w..].fill(f32::NAN);
        let mut tab = vec![all as i32; tlen * SEQS.len()];
        for (i, &(slot, start, _)) in SEQS.iter().enumerate() {
            let (first, base) = (if window > 0 { (start + 1).saturating_sub(window) } else { 0 }, blocks[..i].iter().sum::<usize>());
            (first / 16..blocks[i]).for_each(|b| tab[slot * tlen + b] = (all - 1 - base - b) as i32);
        }
        let place = |seq: usize, p: usize| tab[SEQS[seq].0 * tlen + p / 16] as usize * 16 + p % 16;
        let (q, gates, sink) = (rnd(rows.len() * row, -wide, wide), rnd(rows.len() * row, -4.0, 4.0), rnd(nq, 0.0, 4.0));
        let exact = |t: usize, seq: usize, p: usize, h: usize| -> Vec<f64> {
            let (qr, at) = (&q[t * row + h * d..][..d], |j: usize| (place(seq, j) * nk + h / g) * d);
            let first = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
            let score = |j: usize| {
                let s = qr.iter().zip(&kk[at(j)..][..d]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64;
                if softcap > 0.0 {
                    softcap as f64 * (s / softcap as f64).tanh()
                } else {
                    s
                }
            };
            let sc: Vec<f64> = (first..=p).map(score).collect();
            let most = sc.iter().cloned().fold(f64::MIN, f64::max);
            let (mut o, mut sum) = (vec![0f64; d], if sinks { (sink[h] as f64 - most).exp() } else { 0.0 });
            for (i, x) in sc.iter().enumerate() {
                let e = (x - most).exp();
                sum += e;
                o.iter_mut().zip(&vv[at(first + i)..][..d]).for_each(|(o, v)| *o += e * *v as f64);
            }
            for (c, x) in o.iter_mut().enumerate() {
                *x /= sum;
                if gated {
                    *x = bf(*x as f32) as f64 / (1.0 + (-gates[t * row + h * d + c] as f64).exp());
                }
            }
            o
        };
        let want: Vec<Vec<f64>> = rows
            .iter()
            .enumerate()
            .flat_map(|(t, r)| (0..nq).map(move |h| (t, *r, h)))
            .map(|(t, r, h)| r.map_or_else(Vec::new, |(seq, p)| exact(t, seq, p, h)))
            .collect();
        // (the first key of the longest sequence's last window in the place of the one after it)
        let beside = |x: &[f32]| -> Vec<f32> {
            let (mut x, p) = (x.to_vec(), if window > 0 { SEQS[4].1 + 1 - window.min(SEQS[4].1) } else { 100 });
            let (to, from) = (place(4, p + 2) * w, place(4, p + 3) * w);
            x.copy_within(from..from + w, to);
            x
        };
        let (kb, vb, kf, vf, sb, tb) = (up(&kk)?, up(&vv)?, up(&beside(&kk))?, up(&beside(&vv))?, up(&sink)?, ints(&tab)?);
        let part = Buf::zeroed(rows.len() * nq * SPLITS * (d + 2) * 4)?;
        // (the picks' kernel has a head's gate behind its query)
        let (g_step, g_at) = if from > 0 { (2 * d, d) } else { (d, 0) };
        // The outputs of the rows `of` (numbers of `rows`) in one launch, or none where the kernel does not take the attention. own: through the first row's own table and no slots. lost: the row at the position
        // `from` is left out of the picks' launch.
        let run = |of: &[usize], keys: (u64, u64), own: bool, lost: bool| -> Result<Vec<u16>> {
            let pick = |x: &[f32]| of.iter().flat_map(|&t| x[t * row..][..row].iter().copied()).collect::<Vec<f32>>();
            let behind = pick(&gates).chunks(d).flat_map(|g| vec![0f32; g_at].into_iter().chain(g.iter().copied()).collect::<Vec<f32>>()).collect::<Vec<f32>>();
            let (qb, gb, out) = (up(&pick(&q))?, up(&behind)?, Buf::zeroed(of.len() * row * 2)?);
            // (a part that no launch writes is no number)
            part.fill_async(0xff, dev.stream)?;
            let pb = ints(&of.iter().map(|&t| rows[t].map_or(-1, |r| r.1 as i32)).collect::<Vec<i32>>())?;
            let slots = ints(&of.iter().map(|&t| rows[t].map_or(-1, |r| SEQS[r.0].0 as i32)).collect::<Vec<i32>>())?;
            let a = AttnArgs {
                d: d as i32,
                n: of.len() as i32,
                nq: nq as i32,
                nk: nk as i32,
                window: window as i32,
                cap: (tlen * 16) as i32,
                os: row as i32,
                gs: (nq * g_step) as i32,
                g_step: g_step as i32,
                S: SPLITS as i32,
                q_scale: 1.0,
                eps: 1e-6,
                scale,
                sl2: crate::dynamic::attn::sl2(scale),
                softcap,
                qo: qb.ptr,
                kc: keys.0,
                vc: keys.1,
                kpos: pb.ptr,
                part: part.ptr,
                out: out.ptr,
                sink: if sinks { sb.ptr } else { 0 },
                gate: if gated { gb.ptr + 2 * g_at as u64 } else { 0 },
                tab: match (own, rows[of[0]]) {
                    (true, Some((seq, _))) => tb.ptr + (4 * tlen * SEQS[seq].0) as u64,
                    _ => 0,
                },
                ..AttnArgs::default()
            };
            // (every key up to a row's own, and each row's table: of the rows from `from` on)
            let most = if from > 0 { tlen * 16 } else { 0 };
            let upto = |t: usize| {
                let last = rows[t].map_or(0, |r| r.1);
                (0..most).map(move |j| j.min(last) as i32)
            };
            let table = |t: usize| rows[t].map_or(vec![all as i32; tlen], |r| tab[SEQS[r.0].0 * tlen..][..tlen].to_vec());
            let (sel, cnt) = (
                ints(&of.iter().flat_map(|&t| upto(t)).chain([0]).collect::<Vec<i32>>())?,
                ints(&of.iter().map(|&t| rows[t].map_or(0, |r| r.1 as i32 + 1)).collect::<Vec<i32>>())?,
            );
            let tabs = ints(&of.iter().flat_map(|&t| table(t)).collect::<Vec<i32>>())?;
            let ask = crate::kern::picks::Ask {
                q: qb.ptr,
                qs: row,
                gate: gb.ptr,
                gs: nq * g_step,
                kc: keys.0,
                vc: keys.1,
                tab: tabs.ptr,
                ts: tlen,
                sel: sel.ptr,
                cnt: cnt.ptr,
                tmax: most,
                out: out.ptr,
                os: row,
                nq,
                nk,
                part: part.ptr,
                rows: of.len(),
            };
            // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
            let taken = unsafe {
                let others = if from > 0 { picks.leave(dev.stream, &ask, pb.ptr, from + lost as usize)?.map(|o| Others { from, ..o }) } else { None };
                (from == 0 || others.is_some())
                    && tiles.launch(dev.stream, &a, (!own).then_some(Slots { slots: slots.ptr, tab: tb.ptr, stride: tlen }), others)?
            };
            dev.sync()?;
            let mut got = vec![0u16; if taken { of.len() * row } else { 0 }];
            out.read(0, &mut got)?;
            Ok(got)
        };
        let whole: Vec<usize> = (0..rows.len()).collect();
        let step = run(&whole, (kb.ptr, vb.ptr), false, false)?;
        if step.is_empty() {
            println!("FAIL a step's rows of {what}: the kernel does not take them");
            ok = false;
            continue;
        }
        // The row and head furthest from its exact values, a share of their size.
        let furthest = |got: &[u16]| -> f64 {
            let off = |(i, want): (usize, &Vec<f64>)| {
                let (mut e, mut w) = (0f64, 0f64);
                for (g, x) in got[i * d..][..d].iter().zip(want) {
                    e += (f32::from_bits((*g as u32) << 16) as f64 - x).powi(2);
                    w += x * x;
                }
                if (e / w).is_nan() {
                    f64::INFINITY
                } else {
                    (e / w).sqrt()
                }
            };
            want.iter().enumerate().filter(|(_, w)| !w.is_empty()).map(off).fold(0f64, f64::max)
        };
        let (off, fault) = (furthest(&step), furthest(&run(&whole, (kf.ptr, vf.ptr), false, false)?));
        let missed = if from > 0 { Some(furthest(&run(&whole, (kb.ptr, vb.ptr), false, true)?)) } else { None };
        // (rows whose values are not the step's bits: each alone; each through its own table; and the step's sequences from the last to the first)
        let mut differ = [0usize; 3];
        for (t, _) in rows.iter().enumerate().filter(|(_, r)| r.is_some()) {
            differ[0] += (run(&[t], (kb.ptr, vb.ptr), false, false)?[..] != step[t * row..][..row]) as usize;
            differ[1] += (run(&[t], (kb.ptr, vb.ptr), true, false)?[..] != step[t * row..][..row]) as usize;
        }
        let mut turned = whole.clone();
        turned.sort_by_key(|&t| rows[t].map_or(0, |r| SEQS.len() - r.0));
        let other = run(&turned, (kb.ptr, vb.ptr), false, false)?;
        differ[2] = turned.iter().enumerate().filter(|&(i, &t)| other[i * row..][..row] != step[t * row..][..row]).count();
        let padding = rows.iter().enumerate().filter(|(t, r)| r.is_none() && step[t * row..][..row].iter().any(|v| v & 0x7fff != 0)).count();
        let held = off <= OFF && fault > OFF && missed.is_none_or(|x| x > OFF) && differ == [0; 3] && padding == 0;
        ok &= held;
        println!(
            "{} a step's {} rows of {what}, of {} sequences: the furthest row {off:.2e} (bound {OFF:.1e}), with a key read beside its place {fault:.2e} ({}); rows not the step's bits: {} alone, {} through \
             their own table, {} with the sequences in another order; {padding} padding rows not zero{}",
            if held { "ok  " } else { "FAIL" },
            rows.iter().flatten().count(),
            SEQS.len(),
            if fault > OFF { "seen" } else { "NOT SEEN" },
            differ[0],
            differ[1],
            differ[2],
            missed.map_or("", |x| if x > OFF { "; a row that neither launch takes: seen" } else { "; a row that neither launch takes: NOT SEEN" }),
        );
    }
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_steps_attention_in_tiles_runs_only_on_the_gpus_it_was_made_for() {
        assert!(class_takes((9, 0), 114) && class_takes((9, 0), 132));
        assert!(!class_takes((9, 0), 92), "each processor would have more of the blocks");
        assert!(!class_takes((8, 9), 142) && !class_takes((8, 6), 84) && !class_takes((12, 0), 188));
    }

    #[test]
    fn every_form_fits_the_blocks_of_the_gpus_that_take_it() {
        // (227 KiB a block on Hopper, 99 on Ada and Ampere's smaller GPUs, whose blocks lack the room for heads of 512 alone)
        let over = |room: u32| FORMS.iter().filter(|&&(d, warps, groups, keys)| smem(d, warps, groups, keys, false) > room).map(|f| f.0).collect::<Vec<u32>>();
        assert_eq!((over(227 << 10), over(99 << 10)), (vec![], vec![512]));
    }

    #[test]
    fn a_rows_parts_have_places_of_their_own() {
        // (every key read: 16 parts at most, of whole tiles, at any position)
        for p in (0..20_000).chain([65_535, 65_536, 131_071, 262_143, 1_048_575]) {
            let unit = unit_at(p, 0);
            assert!(p / unit < PLACES && unit >= SHORTEST && unit.is_multiple_of(64), "{p}: {unit}");
        }
        // (a window's: from the first row's first key to the last key of the last row of a block of 64)
        for window in [1, 32, 256, 1_000, 1_024, 4_000, 4_096, 32_768] {
            let (unit, places) = (window_unit(window), places(window));
            assert!(places <= PLACES && unit.is_multiple_of(64), "{window}: {places}");
            for p in 0..3 * window.max(300) {
                let first = (p + 1).saturating_sub(window) / unit;
                assert!((p + 63) / unit - first < places, "a window of {window}, a block from {p} on");
            }
        }
    }
}
