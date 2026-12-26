//! attncheck's prompts of the layers with an indexer, whose rows under its budget read every token before them (src/dynamic/picked.rs `Dyn::whole_rows`). Which rows those are goes by a row's position, so its
//! sums have to go by it too: the prompt cut in two at nine places, most of them no multiple of the keys that a tile holds, then at all of them, alone in its pass and behind the rows that decode, over a
//! cache as it lies and over pages, gives the bits of the prompt whole. Tiles that begin at the first row they are given have to be seen: those are the library's kernel's, so they show that this check sees such a
//! fault, not that the tiles copied ahead could have it. And the time of a layer's rows stands beside the kernel's before.

use super::wider::{ints, median, up};
use crate::dev::{Buf, Dev};
use crate::dynamic::attn::{sl2, under_budget, AttnArgs, KernAttn, PromptSums, SPLITS};
use crate::ffi::{Lib, Result};

const D: usize = 256;
/// What, the query heads, the key heads: nine heads to a key head begin a block of rows inside a token.
const SHAPES: [(&str, usize, usize); 3] =
    [("16 query heads of 256 over 2", 16, 2), ("24 query heads of 256 over 2", 24, 2), ("36 query heads of 256 over 4", 36, 4)];
const ROWS: usize = 1_300;
/// After the first row and before the last, at a multiple of the 32 keys of a tile and beside one, and anywhere.
const CUTS: [usize; 9] = [1, 17, 31, 32, 33, 149, 640, 1_003, ROWS - 1];
/// The rows that decode before the prompt's in a pass, each at a position of its own.
const REPLIES: usize = 9;

/// A prompt's passes: the rows each begins at, whether rows that decode stand before its own, and whether the cache is read through a table of pages.
struct Passes<'a> {
    from: &'a [usize],
    beside: bool,
    pages: bool,
}

/// The prompt in passes of its own over a cache as it lies.
fn alone(from: &[usize]) -> Passes<'_> {
    Passes { from, beside: false, pages: false }
}

pub(super) fn check(dev: &Dev, k: &mut KernAttn, lib: &Lib, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    // (the tiles on any GPU whose blocks have the shared memory: its own table is put back at the end)
    let Some(tiles) = super::PromptTiles::made(dev)? else {
        println!("     a prompt's rows under an indexer's budget in tiles: not on a GPU whose blocks have {} bytes", dev.smem_optin()?);
        return Ok(true);
    };
    let own = k.tiles.replace(tiles);
    // (the kernel before takes a piece's first rows in room of their own)
    k.first_rows(SHAPES.iter().map(|x| (D, x.1)))?;
    let mut ok = true;
    for shape in SHAPES {
        ok &= cut(dev, k, lib, rnd, shape)?;
        time(dev, k, lib, rnd, shape)?;
    }
    k.tiles = own;
    Ok(ok)
}

/// The arguments of `rows` rows of the shape over `cap` keys, all they read in place.
fn args((nq, nk): (usize, usize), rows: usize, cap: usize) -> AttnArgs {
    let scale = (D as f32).powf(-0.5);
    AttnArgs {
        d: D as i32,
        n: rows as i32,
        nq: nq as i32,
        nk: nk as i32,
        cap: cap as i32,
        os: (nq * D) as i32,
        S: SPLITS as i32,
        q_scale: 1.0,
        eps: 1e-6,
        scale,
        sl2: sl2(scale),
        ..AttnArgs::default()
    }
}

fn cut(dev: &Dev, k: &KernAttn, lib: &Lib, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>, (what, nq, nk): (&str, usize, usize)) -> Result<bool> {
    let (w, kw, blocks) = (nq * D, nk * D, ROWS.div_ceil(16));
    // (queries so wide that the scores spread by about 1.3: a row reads hundreds of its keys)
    let (q, kk, vv) = (rnd((REPLIES + ROWS) * w, -2.0, 2.0), rnd(ROWS * kw, -2.0, 2.0), rnd(ROWS * kw, -2.0, 2.0));
    // (block b of 16 positions in block blocks - 1 - b of the pages)
    let paged = |x: &[f32]| -> Vec<f32> {
        let mut o = vec![0f32; blocks * 16 * kw];
        x.chunks(16 * kw).enumerate().for_each(|(b, x)| o[(blocks - 1 - b) * 16 * kw..][..x.len()].copy_from_slice(x));
        o
    };
    let (qb, flat, pages) = (up(&q)?, (up(&kk)?, up(&vv)?), (up(&paged(&kk))?, up(&paged(&vv))?));
    let table = ints(&(0..blocks as i32).rev().collect::<Vec<i32>>())?;
    let last = ROWS as i32 - 1;
    let pos = ints(&(0..REPLIES as i32).map(|i| last - 37 * i).chain(0..=last).collect::<Vec<i32>>())?;
    let part = Buf::zeroed(REPLIES * nq * SPLITS * (D + 2) * 4)?;
    let run = |sums: PromptSums, p: Passes<'_>| -> Result<Vec<u16>> {
        let out = Buf::zeroed((REPLIES + ROWS) * w * 2)?;
        let (keys, tab) = if p.pages { (&pages, table.ptr) } else { (&flat, 0) };
        let cap = if p.pages { blocks * 16 } else { ROWS };
        let at = |row: usize, rows: usize| AttnArgs {
            qo: qb.ptr + (row * w * 2) as u64,
            out: out.ptr + (row * w * 2) as u64,
            kpos: pos.ptr + (row * 4) as u64,
            kc: keys.0.ptr,
            vc: keys.1.ptr,
            tab,
            part: part.ptr,
            ..args((nq, nk), rows, cap)
        };
        for (i, &from) in p.from.iter().enumerate() {
            let to = p.from.get(i + 1).copied().unwrap_or(ROWS);
            // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
            unsafe {
                if p.beside {
                    k.decode(dev.stream, &at(0, REPLIES))?;
                }
                k.prompt(lib, dev.stream, &at(REPLIES + from, to - from), from, sums)?;
            }
        }
        dev.sync()?;
        let mut got = vec![0u16; ROWS * w];
        out.read(REPLIES * w * 2, &mut got)?;
        Ok(got)
    };
    let all: Vec<usize> = std::iter::once(0).chain(CUTS).collect();
    let sums = under_budget();
    let whole = run(sums, alone(&[0]))?;
    let other = |got: Vec<u16>| got.iter().zip(&whole).filter(|(x, y)| x != y).count();
    let mut differ = Vec::new();
    for c in CUTS {
        differ.push((format!("cut at {c}"), other(run(sums, alone(&[0, c]))?)));
    }
    for (beside, pages, say) in [
        (false, false, "cut at all of them"),
        (true, false, "behind rows that decode"),
        (false, true, "over pages"),
        (true, true, "over pages behind rows that decode"),
    ] {
        let from: &[usize] = if beside && !pages { &[0] } else { &all };
        differ.push((say.to_string(), other(run(sums, Passes { from, beside, pages })?)));
    }
    let given = run(PromptSums::Given, alone(&[0]))?;
    let seen = run(PromptSums::Given, alone(&all))?.iter().zip(&given).filter(|(x, y)| x != y).count();
    let wrong: Vec<String> = differ.iter().filter(|x| x.1 > 0).map(|(say, n)| format!("{say} {n}")).collect();
    let held = wrong.is_empty() && seen > 0;
    println!(
        "{} a prompt's {ROWS} rows of {what} under an indexer's budget, whole and in {} other ways (cut at {CUTS:?}, behind {REPLIES} rows that decode, over pages): of {} values each {}; by tiles that begin at \
         the first row they are given {seen} ({})",
        if held { "ok  " } else { "FAIL" },
        differ.len(),
        whole.len(),
        if wrong.is_empty() { "0 not the whole prompt's bits".to_string() } else { format!("not the whole prompt's bits: {}", wrong.join(", ")) },
        if seen > 0 { "seen" } else { "NOT SEEN" }
    );
    Ok(held)
}

/// The time of a layer's attention on a prompt's 1,024 rows, its first and those after them, by the tiles and by the kernel before.
fn time(dev: &Dev, k: &KernAttn, lib: &Lib, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>, (what, nq, nk): (&str, usize, usize)) -> Result<()> {
    const PASS: usize = 1_024;
    let some_rows = |v: Vec<f32>, n: usize| -> Vec<f32> { v.iter().copied().cycle().take(n).collect() };
    let (q, keys) = (up(&some_rows(rnd(1 << 20, -1.0, 1.0), PASS * nq * D))?, up(&some_rows(rnd(1 << 20, -1.0, 1.0), 2 * PASS * nk * D))?);
    let (pos, out) = (ints(&(0..2 * PASS as i32).collect::<Vec<i32>>())?, Buf::zeroed(PASS * nq * D * 2)?);
    for start in [0, PASS] {
        let a = AttnArgs { qo: q.ptr, kc: keys.ptr, vc: keys.ptr, kpos: pos.ptr + 4 * start as u64, out: out.ptr, ..args((nq, nk), PASS, 2 * PASS) };
        // SAFETY (both): live buffers of the sizes the kernels read and write; the stream orders the launches and is synchronized before they are let go.
        let tiled = median(dev, &|| unsafe { k.prompt(lib, dev.stream, &a, start, PromptSums::ByPosition) })?;
        let before = median(dev, &|| unsafe { k.prompt(lib, dev.stream, &a, start, PromptSums::Exact) })?;
        println!("time a prompt's pass of {PASS} rows after {start} tokens, {what}, under an indexer's budget: tiles {tiled:.0} us, the library's kernel {before:.0} us");
    }
    Ok(())
}
