//! attncheck's launches with blocks for the first rows of the sequences alone (`StepTiles::apart`): every row held bit for bit to the launch with a block for each row, over blocks of a draft model's rows. Each row reads up to
//! its own position, or its window both ways.
//!
//! Where a row reads every key, the length of its keys' parts follows from its position, and in a block that crosses the position where they become longer a part begins at a row in the middle. The planted fault launches blocks
//! for the first rows there too, which leaves out parts of some rows, and it has to be seen.

use super::{Slots, StepTiles, FEW_ROOM, PLACES};
use crate::dev::{Buf, Dev};
use crate::dynamic::attn::AttnArgs;
use crate::ffi::{err, Result};

/// What fills the parts and the outputs before a launch: as fp32 and as bf16 no number, and not the one that a sum gives.
const LEFT: u16 = 0xffff;

/// The window (0: every key) and whether it reaches both ways; the rows of a block; and the first position of each sequence's block.
type Case = (usize, bool, usize, [usize; 3]);
const CASES: [Case; 5] = [
    // (across 2,048, where the parts of a step of a few rows become longer; across 4,096, where those of a step of many do too)
    (0, false, 8, [2_045, 700, 2_041]),
    (0, false, 8, [4_093, 2_046, 31]),
    (0, false, 16, [4_081, 4_090, 3]),
    (300, false, 8, [4_093, 5, 2_046]),
    (2_048, true, 8, [4_093, 5, 2_046]),
];
/// 32 query heads of 128 over 8 key heads.
const HEADS: (usize, usize, usize) = (128, 32, 8);

/// All of `CASES`, the keys cut as a step of many rows has them and as one of a few has. False where a row differs or was left out, or where the planted fault is not seen in a case whose parts become longer inside a block.
pub(super) fn check(dev: &Dev, tiles: &mut StepTiles, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    let (d, nq, nk) = HEADS;
    if !tiles.forms.iter().any(|f| f.d as usize == d) {
        println!("     a step's rows with blocks for the first ones alone: no room for them in this GPU's blocks");
        return Ok(true);
    }
    let was = (tiles.few, tiles.both, tiles.firsts);
    let mut ok = true;
    for ((window, two, block, starts), few) in CASES.into_iter().flat_map(|x| [(x, 0), (x, usize::MAX)]) {
        (tiles.few, tiles.both) = (few, 1);
        let up = |v: Vec<f32>| -> Result<Buf> {
            let b = Buf::new(v.len() * 2)?;
            b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
            Ok(b)
        };
        let ints = |v: Vec<i32>| -> Result<Buf> {
            let b = Buf::new(4 * v.len())?;
            b.write(0, &v)?;
            Ok(b)
        };
        let rows: Vec<(usize, usize)> = (0..starts.len()).flat_map(|i| (0..block).map(move |j| (i, j))).collect();
        let (n, row) = (rows.len(), nq * d);
        let tlen = starts.iter().map(|s| (s + block).div_ceil(16)).max().unwrap_or(1);
        let cap = 16 * tlen * starts.len();
        let scale = (d as f32).powf(-0.5);
        let (kb, vb, qb) = (up(rnd(cap * nk * d, -2.0, 2.0))?, up(rnd(cap * nk * d, -2.0, 2.0))?, up(rnd(n * row, -2.0, 2.0))?);
        // (the sequences' blocks of 16 keys lie one after another)
        let tab = ints((0..(tlen * starts.len()) as i32).collect())?;
        let slots = ints(rows.iter().map(|&(i, _)| i as i32).collect())?;
        let own = ints(rows.iter().map(|&(i, j)| (starts[i] + j) as i32).collect())?;
        let last = ints(rows.iter().map(|&(i, j)| (starts[i] + if two { block - 1 } else { j }) as i32).collect())?;
        let (part, out) = (Buf::zeroed(n * nq * FEW_ROOM.max(PLACES) * (d + 2) * 4)?, Buf::zeroed(n * row * 2)?);
        let a = AttnArgs {
            d: d as i32,
            n: n as i32,
            nq: nq as i32,
            nk: nk as i32,
            window: window as i32,
            two: two as i32,
            cap: cap as i32,
            os: row as i32,
            S: PLACES as i32,
            q_scale: 1.0,
            eps: 1e-6,
            scale,
            sl2: crate::dynamic::attn::sl2(scale),
            qo: qb.ptr,
            kc: kb.ptr,
            vc: vb.ptr,
            qpos: own.ptr,
            kpos: last.ptr,
            part: part.ptr,
            out: out.ptr,
            ..AttnArgs::default()
        };
        let mut run = |firsts: bool, planted: bool| -> Result<Vec<u16>> {
            (tiles.firsts, tiles.any_parts) = (firsts, planted);
            part.fill_async(LEFT as u8, dev.stream)?;
            out.fill_async(LEFT as u8, dev.stream)?;
            let of = Slots { slots: slots.ptr, tab: tab.ptr, stride: tlen, several: true, apart: block };
            // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
            let taken = unsafe { tiles.launch(dev.stream, &a, Some(of), None) };
            tiles.any_parts = false;
            if !taken? {
                return err("a step's rows with blocks for the first ones alone: the kernel does not take them");
            }
            dev.sync()?;
            let mut got = vec![0u16; n * row];
            out.read(0, &mut got)?;
            Ok(got)
        };
        let (each, firsts, planted) = (run(false, false)?, run(true, false)?, run(true, true)?);
        let differ = |v: &[u16]| (0..n).filter(|t| v[t * row..][..row] != each[t * row..][..row]).count();
        // (a row that the launch for each row did not write)
        let left = each.chunks(row).filter(|r| r.iter().any(|&v| f32::from_bits((v as u32) << 16).is_nan())).count();
        let cut = tiles.cut(window, n);
        let longer = window == 0 && starts.iter().any(|&s| cut.unit_at(s) != cut.unit_at(s + block - 1));
        let (off, seen) = (differ(&firsts), differ(&planted));
        let held = off == 0 && left == 0 && (seen > 0) == longer;
        ok &= held;
        println!(
            "{} blocks of {block} rows from the positions {starts:?}, {}, {} rows: with blocks of the launch for the first rows where their parts are of one length {off} rows differ from the launch for each row, {left} have no number; for the first rows whatever their parts {seen} ({})",
            if held { "ok  " } else { "FAIL" },
            match (window, two) {
                (0, _) => "every key".into(),
                (w, true) => format!("a window of {w} both ways"),
                (w, false) => format!("a window of {w}"),
            },
            if few == 0 { "cut as a step of many" } else { "cut as a step of a few" },
            match (longer, seen > 0) {
                (true, true) => "the planted fault: seen",
                (true, false) => "the planted fault: NOT SEEN",
                (false, _) => "their parts are all of one length",
            }
        );
    }
    (tiles.few, tiles.both, tiles.firsts) = was;
    Ok(ok)
}
