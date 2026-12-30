//! `sumcheck`: a model's own matrices, on the rows a running pass gives them, by the products that ran it, against sums in 64 bits. The first check of a product's kernel, before any words are read: words
//! say how far a model's replies are from its release's, which moves with every order of adding, and this says whether a product errs by more than the one it replaces, or in one direction.
//!
//! `sumcheck CASE [--dir MODEL --level L --ctx N] [--layers 0,9,23] [--rows 1,4,16,48] [--prompt N,N] [--against SWITCHES] [--ways 'SWITCHES;SWITCHES'] [--plant cut|gain|turned] [--values] [--before N]`: the model (or the case's random
//! one) runs steps of so many rows that decode, 48 rows of each number in all, or passes of N tokens of a prompt, or both, and the products of the layers named are held: what they read, what they gave, and the kernels that
//! ran (`dynamic::products`). SWITCHES are development switches, `GLYD_A=1,GLYD_B=0`, or `-` for the engine as it comes. The product that is replaced is `--against`'s; each of `--ways` is a process of its own (a
//! switch is read once) that runs the same passes with the first one's rows laid in, so that all of them are held to the same sums. What each did is pooled by its kernels and the matrix's inputs, with how many of
//! those a kernel adds one after another: the tensor cores cut a sum toward zero each time they add to it. One step of each number of rows is held on the same rows with most of their inputs zero as well.
//!
//! `--values` tells what single values are beside their sums too (`values`), and makes each product twice more, with its rows in other places and beside other rows. `--before N`: the tokens a sequence has read before the
//! rows held (24). `--layers all`: every layer.
//!
//! `--draft DIR|own [--k N] [--users 2,4]` in the place of `--layers`, `--rows` and `--prompt`: the products of the draft model in DIR beside the model, or of the release's own draft head (with no `--dir`, the case's
//! random one), in the passes that follow steps of so many sequences (`drafts`).
//!
//! The LM head's product is held in every such run too, whatever the layers (`--layers none`: it alone). Its kernels write their sums as floats, which are what the best token is read from, and so its error is held to a small
//! part of a rounding to 16 bits (`HEAD`), and what it adds in one direction to the bound of every other product.
//!
//! A pass that is held runs an operation at a time: a product that only a captured step joins with another is not looked at, nor are the routed experts' own products, which have checks of their own (`moecheck`).
//! A shared expert's two are held as the model's own matrices' are. The weights are the pack's as it stands for them, code times scale rounded once to bf16, which is what every product's kernel multiplies by. Against code times scale not rounded every kernel looks too large, by a
//! thousandth, where the pack takes the lowest scale whose products round to the release's weights (`glyd_gpu::pack`'s exact four-bit runs).

/// `--draft`: a draft model's passes.
mod drafts;
/// `--values`: single values beside their sums.
mod values;

use super::{level_layout, load_dyn, random_dyn_routed, room, DynOpts};
use crate::dynamic::products::{Held, ZEROS};
use crate::dynamic::Dyn;
use crate::ffi::{err, Error, Result};
use std::io::Write;
use std::path::Path;

/// The rows of a pass that are held to their sums, at most, spread over it.
const JUDGED: usize = 64;

/// The rows of every number of rows asked for that are held, in as many steps as they take.
const ROWS: usize = 48;

/// Bounds of a product's values. A kernel adds in fp32 and rounds last, so what it may do beside the sum rounded once is round a value that lies near the middle of two the other way. `SIZE`: the size of its error
/// over that of the product it replaces (or of the sums rounded once, where none is named). `SURE`: what it adds to the sums rounded once, in one direction (the mean), or along the sums (a gain, or less of it), is no
/// more than what the replaced product adds, within so many standard errors of the difference; and a difference under `LEAST` fails nothing: a value rounded to bf16 is off by more than a thousand times that, and with
/// enough of them any two orders of adding are told apart. `LEAN`: the most of either where no product is named: the tensor cores' fp32 additions lean toward zero by some
/// millionths of the sums, more the more inputs a block adds one after another (measured on an L40S up to 15,360 of them: two in a hundred thousand).
pub(crate) const SIZE: f64 = 1.01;
const SURE: f64 = 3.0;
const LEAST: f64 = 1e-6;
const LEAN: f64 = 5e-5;

/// The size of the error of the LM head's floats over that of their sums rounded once to 16 bits, at most (or the replaced product's, as `SIZE` says, where that is more). Such a rounding is what a head's kernels write
/// floats for: it changes the best token of one or two rows in fifty (`Dyn::lin_wide`), so a fiftieth of it that of one in some thousands.
const HEAD: f64 = 0.02;

/// What products gave beside the sums of their rows, added up over the products of one kernel and width.
#[derive(Clone, Default, Debug)]
pub(crate) struct Tally {
    /// The LM head's products, whose values are floats.
    head: bool,
    pub(crate) products: usize,
    rows: std::collections::BTreeSet<usize>,
    /// The inputs that the kernels of the product and of the replaced one add one after another (`in_a_row`).
    in_a_row: [std::collections::BTreeSet<Option<usize>>; 2],
    pub(crate) values: usize,
    /// Values that are no numbers where the sum is one; those that are not the sum rounded once, the replaced product's too; those that are not the replaced product's.
    broken: usize,
    other: [usize; 2],
    changed: usize,
    /// The sums' squares and sizes added, and the squares of the errors: the product's, the replaced one's, the sums' own rounded once.
    square: f64,
    size: f64,
    error: [f64; 3],
    /// What the product and the replaced one add to the sums rounded once, and its part along the sums; and the squares of the differences between the two, for their standard error.
    mean: [f64; 2],
    along: [f64; 2],
    apart: [f64; 2],
}

impl Tally {
    /// The values `y` of a product, `was` of the one it replaces (the sums rounded once where none is named), beside `sums`.
    pub(crate) fn add(&mut self, y: &[f64], was: Option<&[f64]>, sums: &[f64]) {
        self.products += 1;
        self.values += sums.len();
        for (i, (&v, &s)) in y.iter().zip(sums).enumerate() {
            // (the sum rounded once to 16 bits, and to what the product's values are)
            let sixteen = wide(round(s));
            let once = if self.head { s as f32 as f64 } else { sixteen };
            let w = was.map_or(once, |w| w[i]);
            if !(v.is_finite() && w.is_finite() && once.is_finite()) {
                self.broken += (once.is_finite() && !v.is_finite()) as usize;
                continue;
            }
            self.other[0] += (v != once) as usize;
            self.other[1] += (w != once) as usize;
            self.changed += (v != w) as usize;
            self.square += s * s;
            self.size += s.abs();
            for (e, v) in self.error.iter_mut().zip([v, w, sixteen]) {
                *e += (v - s) * (v - s);
            }
            for (k, v) in [v, w].into_iter().enumerate() {
                self.mean[k] += v - once;
                self.along[k] += (v - once) * s;
            }
            self.apart[0] += (v - w) * (v - w);
            self.apart[1] += ((v - w) * s).powi(2);
        }
    }

    /// The errors' sizes over the sums', the product's, the replaced one's and the sums' own rounded once to 16 bits.
    pub(crate) fn sizes(&self) -> [f64; 3] {
        self.error.map(|e| (e / self.square.max(f64::MIN_POSITIVE)).sqrt())
    }

    /// The mean of what is added to the sums over their size, and the part of it along them: (the product's, the replaced one's, the standard error of the two's difference).
    pub(crate) fn leans(&self) -> [(f64, f64, f64); 2] {
        let (size, square) = (self.size.max(f64::MIN_POSITIVE), self.square.max(f64::MIN_POSITIVE));
        [
            (self.mean[0] / size, self.mean[1] / size, self.apart[0].sqrt() / size),
            (self.along[0] / square, self.along[1] / square, self.apart[1].sqrt() / square),
        ]
    }

    /// Why the product is past the bounds, where it is; `named`: a product that it replaces is.
    pub(crate) fn past(&self, named: bool) -> Option<String> {
        let ([size, was, once], mut v) = (self.sizes(), Vec::new());
        if self.values == 0 || self.square == 0.0 {
            v.push("no sum to hold it to".to_string());
        }
        if self.broken > 0 {
            v.push(format!("{} values are no numbers where the sum is one", self.broken));
        }
        if self.head {
            if size > (HEAD * once).max(if named { SIZE * was } else { 0.0 }) {
                v.push(format!("its error is over {HEAD} of a rounding to 16 bits"));
            }
        } else if size > SIZE * if named { was } else { once } {
            v.push(format!("its error is over {SIZE} times the other's"));
        }
        for ((mine, was, err), what) in self.leans().into_iter().zip(["leans one way", "gains or loses along the sums"]) {
            if mine.abs() > if named { was.abs() + (SURE * err).max(LEAST) } else { LEAN } {
                v.push(format!("it {what} by more than it may"));
            }
        }
        (!v.is_empty()).then(|| v.join("; "))
    }
}

/// The most inputs a kernel of `blocks` blocks adds one after another into one running sum, before such sums are added to each other, for `m` rows by a matrix of `rows` by `cols`: as its source shares a row's columns out.
/// None for a kernel that is not named here. `anew`: what GLYD_ENGINE_STEP_ANEW, GLYD_ENGINE_MANY_ANEW and GLYD_ENGINE_MANY_NEWER were to the process that ran it (`dense_hopper::fed_run`, `many_run`, `many_newer`).
fn in_a_row(kernel: &str, blocks: usize, (rows, cols, m): (usize, usize, usize), [step, many, newer]: [Option<&str>; 3]) -> Option<usize> {
    // (the inputs after which a kernel that cuts its sums begins them anew)
    const ANEW: usize = 2048;
    let blocks = blocks.max(1);
    // (stages of 64 columns, shared out over the blocks in equal runs, tile after tile: the longest run within a tile)
    let run = |outputs: usize, by: usize, blocks: usize| (rows.div_ceil(outputs) * m.div_ceil(by) * (cols / 64)).div_ceil(blocks).min(cols / 64);
    let number = |s: &str| s.chars().take_while(char::is_ascii_digit).collect::<String>().parse::<usize>().ok();
    if kernel.starts_with("skinny") {
        return Some(cols / 8); // (kernels/skinny.cu: eight warps, whatever the form)
    }
    // (kernels/tile.cu: two warps along a stage's columns; the tile of the first 16 rows begins its sums anew, as those below do)
    // (`firstrows`: the same tile by 384 outputs)
    let first = if kernel.starts_with("firstrows") { Some(384) } else { kernel.starts_with("rowtile1w").then_some(256) };
    if let Some(outputs) = first {
        // (16 rows a launch at most: a head's rows past them may be several)
        let stages = (rows.div_ceil(outputs) * (cols / 64)).div_ceil(blocks).min(cols / 64);
        return Some((32 * stages).min(ANEW));
    }
    // (`pairrows`: the first of those over two matrices, whose blocks share out the stages of both. A tile's own run may be whole, whatever its matrix's rows)
    if kernel.starts_with("pairrows") {
        return Some((cols / 2).min(ANEW));
    }
    // (kernels/few_rows.cu: four warps along a stage of 128 columns, tiles of 128 outputs; `fewpair` as `pairrows`. src/skinny.rs `few_grid` leaves it no matrix by which a run would be longer than the others')
    if kernel.starts_with("fewrows") {
        return Some(32 * (rows.div_ceil(128) * (cols / 128)).div_ceil(blocks).min(cols / 128));
    }
    if kernel.starts_with("fewpair") {
        return Some(cols / 4);
    }
    // (kernels/whole_rows.cu: a block's warps share the columns, 32 at a time, and begin their sums anew every 16 such shares; the fewest warps of a block are four)
    if kernel.starts_with("wholerows") {
        return Some(32 * (cols / 32).div_ceil(4).min(16));
    }
    if let Some(tiles) = kernel.strip_prefix("rowtile").and_then(number) {
        // (`rowtile4al4`: the same tile, its sums begun anew every 16 stages)
        let anew = kernel["rowtile".len()..].trim_start_matches(|c: char| c.is_ascii_digit()).starts_with('a');
        return Some((32 * run(128, 16 * tiles, blocks)).min(if anew { 512 } else { usize::MAX }));
    }
    // (kernels/dense_hopper.cu: a stage's columns one after another; tiles of 176 rows by two blocks of 256 outputs)
    if kernel.starts_with("steprows") {
        return Some((64 * run(256, 64, blocks)).min(ANEW));
    }
    // (kernels/step_hopper.cu: the same runs, whatever the tile's rows; two blocks a run up to 64 rows)
    if let Some(by) = kernel.strip_prefix("steptile").and_then(number) {
        return Some((64 * run(256, 128, if by <= 64 { blocks / 2 } else { blocks }.max(1))).min(64 * crate::dense_hopper::HEAD_RUN as usize));
    }
    // (kernels/fed_hopper.cu: tiles of 128 outputs; `fedtile64l4h`: of 64 rows, the exact layout)
    if let Some(by) = kernel.strip_prefix("fedtile").and_then(number) {
        let anew = crate::dense_hopper::fed_run(step, by, kernel.ends_with('h'))?;
        return Some((64 * run(128, 128, blocks)).min(if anew == 0 { usize::MAX } else { 64 * anew as usize }));
    }
    if let Some(by) = kernel.strip_prefix("manyrows").and_then(number) {
        // (the tall ones have 128 outputs a block: `manyrows256p`, two blocks side by side. A head's, `manyrows128wl6`: begun anew more often)
        let form = kernel["manyrows".len()..].trim_start_matches(|c: char| c.is_ascii_digit());
        let (cluster, outputs) = (if by == 176 || form.starts_with('p') { 2 } else { 1 }, if by == 256 || by == 192 { 128 } else { 256 });
        let anew =
            if form.starts_with('w') { crate::dense_hopper::HEAD_RUN } else { crate::dense_hopper::many_run(many, crate::dense_hopper::many_newer(newer))? };
        return Some((64 * run(outputs * cluster, by, blocks / cluster)).min(64 * anew as usize));
    }
    // (the library's product of a step, gpu/glyd_gpu_kernels.h: steps of 16 columns shared out alike, a block's within a row block by its eight warps)
    if kernel.starts_with("fold_gemm") {
        return Some(16 * (rows / 64 * (cols / 16)).div_ceil(blocks).min(cols / 16).div_ceil(8));
    }
    None
}

pub(crate) fn wide(b: u16) -> f64 {
    f32::from_bits((b as u32) << 16) as f64
}

/// A sum rounded once to bf16, a tie to the even one: from the double itself, never by way of a float (which would round twice).
pub(crate) fn round(s: f64) -> u16 {
    let near = s as f32;
    // (the float between s and its nearest that has the last bit set where the float is not s: rounding to odd, after which one more rounding is as one)
    let odd = if near as f64 == s || !near.is_finite() {
        near.to_bits()
    } else {
        let toward = if (near as f64).abs() > s.abs() { near.to_bits() - 1 } else { near.to_bits() };
        toward | 1
    };
    let (hi, lo) = ((odd >> 16) as u16, odd & 0xffff);
    hi + (lo > 0x8000 || (lo == 0x8000 && hi & 1 == 1)) as u16
}

/// The sums of rows `x` [m, cols] by the weights `w` [n, cols], [n, m].
pub(crate) fn sums(w: &[u16], x: &[f64], cols: usize) -> Vec<f64> {
    let mut row = vec![0f64; cols];
    let mut out = Vec::with_capacity(w.len() / cols * (x.len() / cols));
    for w in w.chunks_exact(cols) {
        row.iter_mut().zip(w).for_each(|(r, &w)| *r = wide(w));
        for x in x.chunks_exact(cols) {
            let mut lanes = [0f64; 8];
            for (r, x) in row.chunks(8).zip(x.chunks(8)) {
                for (l, (r, x)) in lanes.iter_mut().zip(r.iter().zip(x)) {
                    *l += r * x;
                }
            }
            out.push(lanes.iter().sum());
        }
    }
    out
}

/// The rows of a pass of `m` that are held to their sums.
fn judged(m: usize) -> Vec<usize> {
    let n = m.min(JUDGED);
    (0..n).map(|i| i * m / n).collect()
}

/// The sums [rows judged, rows of the matrix] of each product held, by the matrices as the pack stands for them, each matrix read once; `mass`: of their parts whatever the signs.
fn sums_of(e: &Dyn, held: &[Held], mass: bool) -> Result<Vec<Vec<f64>>> {
    let sign = if mass { 0x7fff } else { 0xffff };
    let mut out: Vec<Vec<f64>> = held.iter().map(|h| vec![0f64; judged(h.m).len() * h.rows]).collect();
    let mats: std::collections::BTreeSet<usize> = held.iter().map(|h| h.mat).collect();
    for mat in mats {
        let of: Vec<usize> = (0..held.len()).filter(|&i| held[i].mat == mat).collect();
        let (rows, cols) = (held[of[0]].rows, held[of[0]].cols);
        // (where each row judged goes: its product, and its place there)
        let to: Vec<(usize, usize)> = of.iter().flat_map(|&i| (0..judged(held[i].m).len()).map(move |r| (i, r))).collect();
        let x: Vec<f64> =
            of.iter().flat_map(|&i| judged(held[i].m).into_iter().flat_map(move |r| &held[i].x[r * cols..(r + 1) * cols])).map(|&b| wide(b & sign)).collect();
        // (the weights a part of the rows at a time, a multiple of 64 as they are packed)
        let part = ((64 << 20) / (2 * cols)).max(64) / 64 * 64;
        let buf = crate::dev::Buf::new(part.min(rows.next_multiple_of(64)) * cols * 2)?;
        for from in (0..rows).step_by(part) {
            let n = part.min(rows - from);
            let mut w = e.weights_of(mat, from, n, &buf)?;
            w.iter_mut().for_each(|w| *w &= sign);
            let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(n);
            let each = n.div_ceil(threads);
            let parts: Vec<Vec<f64>> = std::thread::scope(|sc| {
                let run: Vec<_> = w.chunks(each * cols).map(|w| sc.spawn(|| sums(w, &x, cols))).collect();
                run.into_iter().map(|t| t.join().map_err(|_| Error("a thread of sums stopped".into()))).collect::<Result<_>>()
            })?;
            for (i, v) in parts.concat().chunks_exact(to.len()).enumerate() {
                for (&(h, r), &s) in to.iter().zip(v) {
                    out[h][r * rows + from + i] = s;
                }
            }
        }
    }
    Ok(out)
}

/// The values of the rows `at` of a product held.
fn values(h: &Held, at: &[usize]) -> Vec<f64> {
    let of = |r: usize| r * h.rows..(r + 1) * h.rows;
    match h.head() {
        true => at.iter().flat_map(|&r| h.floats[of(r)].iter().map(|&v| v as f64)).collect(),
        false => at.iter().flat_map(|&r| h.y[of(r)].iter().map(|&v| wide(v))).collect(),
    }
}

/// A fault laid into the values a product gave, which the check has to see: `cut` cuts each sum toward zero to 16 bits in place of rounding it, `gain` makes each larger by one in 2,048 (`head`: a float, else rounded to
/// 16 bits), `turned` gives each row the next one's.
fn plant(how: &str, rows: usize, head: bool, y: &mut [f64], sums: &[f64]) -> Result<()> {
    match how {
        "cut" => y.iter_mut().zip(sums).for_each(|(y, &s)| *y = wide(((s as f32).to_bits() >> 16) as u16)),
        "gain" => y.iter_mut().zip(sums).for_each(|(y, &s)| {
            let more = s * (1.0 + 1.0 / 2048.0);
            *y = if head { more as f32 as f64 } else { wide(round(more)) }
        }),
        "turned" => y.rotate_left(rows % y.len().max(1)),
        other => return err(format!("--plant {other}: cut, gain or turned")),
    }
    Ok(())
}

/// The products held and their sums (none from a process that was given the rows), written to `f` and read back.
fn write_held(f: &Path, held: &[Held], sums: &[Vec<f64>]) -> Result<()> {
    let mut b: Vec<u8> = Vec::new();
    for (i, h) in held.iter().enumerate() {
        let kernels: Vec<String> = h.kernels.iter().map(|(k, blocks)| format!("{k}@{blocks}")).collect();
        let (words, sums) = ([h.name.as_str(), &kernels.join(" ")], sums.get(i).map_or(&[][..], |s| s));
        for n in [h.mat, h.rows, h.cols, h.m, words[0].len(), words[1].len(), sums.len(), h.zeros, h.floats.len(), h.moved[0], h.moved[1]] {
            b.extend((n as u64).to_le_bytes());
        }
        words.iter().for_each(|w| b.extend(w.as_bytes()));
        b.extend(h.x.iter().chain(&h.y).flat_map(|v| v.to_le_bytes()));
        b.extend(h.floats.iter().flat_map(|v| v.to_le_bytes()));
        b.extend(sums.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(f, &b).map_err(|e| Error(format!("{}: {e}", f.display())))
}

fn read_held(f: &Path) -> Result<Vec<(Held, Vec<f64>)>> {
    let b = std::fs::read(f).map_err(|e| Error(format!("{}: {e}", f.display())))?;
    let (at, mut out) = (std::cell::Cell::new(0), Vec::new());
    let take = |n: usize| -> Result<&[u8]> {
        let from = at.replace(at.get() + n);
        b.get(from..from + n).ok_or_else(|| Error(format!("{}: cut short", f.display())))
    };
    while at.get() < b.len() {
        let n: Vec<usize> = take(88)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")) as usize).collect();
        let text = |k: usize| -> Result<String> { Ok(String::from_utf8_lossy(take(k)?).into_owned()) };
        let words = |k: usize| -> Result<Vec<u16>> { Ok(take(2 * k)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()) };
        let (name, kernels) = (text(n[4])?, text(n[5])?);
        let (x, y) = (words(n[3] * n[2])?, words(if n[8] > 0 { 0 } else { n[3] * n[1] })?);
        let floats = take(4 * n[8])?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
        let sums = take(8 * n[6])?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
        let kernels = kernels.split(' ').filter_map(|k| k.split_once('@')).map(|(k, blocks)| (k.to_string(), blocks.parse().unwrap_or(0))).collect();
        out.push((Held { mat: n[0], rows: n[1], cols: n[2], m: n[3], name, x, y, floats, kernels, zeros: n[7], moved: [n[9], n[10]] }, sums));
    }
    Ok(out)
}

/// Where a process that made the sums writes what their parts weigh (`--values`), beside `f`; and those numbers, one product's after another's.
fn mass_of(f: &Path) -> std::path::PathBuf {
    f.with_extension("mass")
}

fn read_mass(f: &Path) -> Result<Vec<f64>> {
    let b = std::fs::read(mass_of(f)).map_err(|e| Error(format!("{}: {e}", mass_of(f).display())))?;
    Ok(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes"))).collect())
}

/// The numbers of a list flag (`1,4,16`).
pub(crate) fn numbers(a: &crate::args::Args, name: &str) -> Result<Option<Vec<usize>>> {
    a.flag(name).map(|l| l.split(',').map(|v| v.trim().parse().map_err(|_| Error(format!("--{name} {l}: numbers, by commas")))).collect()).transpose()
}

/// How many inputs are added in a row, as `in_a_row` says for a pool's products.
fn longest(of: &std::collections::BTreeSet<Option<usize>>) -> String {
    match (of.first(), of.last()) {
        (Some(Some(a)), Some(Some(b))) if a == b => a.to_string(),
        (Some(Some(a)), Some(Some(b))) => format!("{a} to {b}"),
        _ => "an unknown number".into(),
    }
}

/// `sumcheck` (the module's head): the part that starts a process a way and holds what they gave together. It opens no GPU itself.
pub fn run(a: &crate::args::Args) -> Result<()> {
    if let Some(out) = a.flag("out") {
        return pass(a, Path::new(out));
    }
    let case = a.need(1, "CASE")?;
    let (against, ways) = (a.flag("against"), a.flag("ways").unwrap_or("-"));
    let ways: Vec<&str> = ways.split(';').map(str::trim).filter(|w| !w.is_empty()).collect();
    let switches = |way: &str| -> Result<Vec<(String, String)>> {
        let of = |s: &str| s.split_once('=').filter(|s| s.0.starts_with("GLYD_")).map(|(n, v)| (n.to_string(), v.to_string()));
        way.split(',')
            .filter(|s| *s != "-")
            .map(|s| of(s.trim()).ok_or_else(|| Error(format!("{s}: GLYD_NAME=VALUE, or - for the engine as it comes"))))
            .collect()
    };
    let file = |n: usize| std::env::temp_dir().join(format!("glyd-sumcheck-{}-{n}", std::process::id()));
    // a process with a way's switches: what it held, read back
    let ran = |n: usize, way: &str, given: Option<&Path>| -> Result<Vec<(Held, Vec<f64>)>> {
        let exe = std::env::current_exe().map_err(|e| Error(e.to_string()))?;
        let mut words: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
        words.extend(["--out".into(), file(n).into()]);
        words.extend(given.into_iter().flat_map(|g| ["--given".into(), g.into()]));
        // (what is printed so far first, whatever takes this process's output)
        let _ = std::io::stdout().flush();
        let ended = std::process::Command::new(exe).args(words).envs(switches(way)?).status().map_err(|e| Error(format!("{way}: {e}")))?;
        if !ended.success() {
            return err(format!("{way}: {ended}"));
        }
        read_held(&file(n))
    };
    let judge = || -> Result<(usize, usize)> {
        ways.iter().chain(against.iter()).try_for_each(|w| switches(w).map(|_| ()))?;
        // (the first process's rows are everybody's: the replaced product's, or the first way's where none is named)
        let first = ran(0, against.unwrap_or(ways[0]), None)?;
        let (mut fails, mut judged_) = (0, 0);
        if first.is_empty() {
            println!("FAIL {case}: no product was held");
            fails += 1;
        }
        let mass = if a.has("values") { read_mass(&file(0))? } else { Vec::new() };
        let told = |way: &str, held: &[(Held, Vec<f64>)]| {
            let sums: Vec<&[f64]> = first.iter().map(|h| h.1.as_slice()).collect();
            let mut mass = mass.as_slice();
            let mass: Vec<&[f64]> = sums.iter().map(|s| mass.split_off(..s.len()).unwrap_or_default()).collect();
            values::told(way, &held.iter().map(|h| &h.0).collect::<Vec<_>>(), &sums, &mass);
        };
        if let Some(way) = against.filter(|_| a.has("values")) {
            told(&format!("{way} (the replaced)"), &first);
        }
        for (n, way) in ways.iter().enumerate() {
            let held = if against.is_none() && n == 0 { first.clone() } else { ran(n + 1, way, Some(&file(0)))? };
            let of = |h: &[(Held, Vec<f64>)]| -> Vec<_> { h.iter().map(|h| (h.0.mat, h.0.head(), h.0.m, h.0.zeros)).collect() };
            if of(&held) != of(&first) {
                println!("FAIL {way}: it held {} products, and not the {} of the first", held.len(), first.len());
                fails += 1;
                continue;
            }
            if a.has("values") {
                told(way, &held);
            }
            // (as the process of each saw it: its own switches, over those of this one)
            let seen = |way: &str| -> Result<[Option<String>; 3]> {
                let own = switches(way)?;
                Ok(["GLYD_ENGINE_STEP_ANEW", "GLYD_ENGINE_MANY_ANEW", "GLYD_ENGINE_MANY_NEWER"]
                    .map(|name| own.iter().rev().find(|s| s.0 == name).map(|s| s.1.clone()).or_else(|| std::env::var(name).ok())))
            };
            let anew = [seen(way)?, seen(against.unwrap_or(ways[0]))?];
            let mut by: std::collections::BTreeMap<(bool, String, usize, usize), Tally> = Default::default();
            for ((h, _), (f, sums)) in held.iter().zip(&first) {
                let at = judged(h.m);
                let mut y = values(h, &at);
                if let Some(how) = a.flag("plant") {
                    plant(how, h.rows, h.head(), &mut y, sums)?;
                }
                let names = |h: &Held| h.kernels.iter().map(|k| k.0.as_str()).collect::<Vec<_>>().join("+");
                let kernels = if against.is_some() { format!("{} for {}", names(h), names(f)) } else { names(h) };
                let t = by.entry((h.head(), kernels, h.cols, h.zeros)).or_default();
                t.head = h.head();
                t.rows.insert(h.m);
                for ((n, h), anew) in t.in_a_row.iter_mut().zip([h, f]).zip(&anew) {
                    n.extend(h.kernels.iter().map(|(k, blocks)| in_a_row(k, *blocks, (h.rows, h.cols, h.m), anew.each_ref().map(|a| a.as_deref()))));
                }
                t.add(&y, against.map(|_| values(f, &at)).as_deref(), sums);
            }
            let mut other = 0;
            for ((head, kernels, cols, zeros), t) in &by {
                let why = t.past(against.is_some());
                let same = against.is_some() && t.changed == 0;
                other += !same as usize;
                fails += why.is_some() as usize;
                judged_ += !same as usize;
                let ([size, was, once], [mean, along], share) = (t.sizes(), t.leans(), |n: usize| 100.0 * n as f64 / t.values.max(1) as f64);
                println!(
                    "{} {case} {way}: {}{cols} inputs{}, {kernels}, {} added in a row (replaced {}), steps of {:?} rows, {} products, {} values: error {:.5} of the sums rounded once (replaced {:.5}); lean {:+.2e} (replaced {:+.2e}, one standard error {:.1e}), along the sums {:+.2e} ({:+.2e}, {:.1e}); not the sum rounded once {:.3}% ({:.3}%){}{}",
                    if why.is_some() { "FAIL" } else { "ok  " },
                    if *head { "the LM head's floats, " } else { "" },
                    if *zeros > 0 { format!(", {zeros} in 100 of them zero") } else { String::new() },
                    longest(&t.in_a_row[0]),
                    if against.is_some() { longest(&t.in_a_row[1]) } else { "none".into() },
                    t.rows,
                    t.products,
                    t.values,
                    size / once,
                    was / once,
                    mean.0,
                    mean.1,
                    mean.2,
                    along.0,
                    along.1,
                    along.2,
                    share(t.other[0]),
                    share(t.other[1]),
                    if same { "; the replaced product's own values" } else { "" },
                    why.map_or(String::new(), |w| format!(": {w}"))
                );
            }
            if other == 0 {
                println!("FAIL {case} {way}: every product gave the replaced one's values, so that nothing was compared");
                fails += 1;
            }
        }
        Ok((fails, judged_))
    };
    let judged = judge();
    (0..=ways.len()).for_each(|n| drop(std::fs::remove_file(file(n))));
    drop(std::fs::remove_file(mass_of(&file(0))));
    let (fails, judged) = judged?;
    if fails > 0 {
        return err(format!("sumcheck {case}: {fails} failed, of {judged} kernels and widths"));
    }
    println!("sumcheck {case}: PASS, {judged} kernels and widths");
    Ok(())
}

/// A way's process: the passes run, and the products of the layers asked for held, with their sums where the rows are its own.
fn pass(a: &crate::args::Args, out: &Path) -> Result<()> {
    use crate::conv::Gen;
    use crate::sched::Row;
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    if let Some(named) = a.flag("draft") {
        return drafts::pass(a, case, level, named, out);
    }
    let prompts = numbers(a, "prompt")?.unwrap_or_default();
    let counts = numbers(a, "rows")?.unwrap_or_else(|| if prompts.is_empty() { vec![1, 4, 16, 48] } else { Vec::new() });
    if counts.iter().chain(&prompts).any(|&m| m == 0) {
        return err("--rows, --prompt: from 1");
    }
    let prompt = prompts.iter().copied().max().unwrap_or(0);
    let given: Option<Vec<Held>> = a.flag("given").map(|f| read_held(Path::new(f))).transpose()?.map(|h| h.into_iter().map(|h| h.0).collect());
    let (begun, mut parts) = (std::time::Instant::now(), Vec::new());
    let users = counts.iter().copied().max().map_or(1, |m| m.max(ROWS));
    let mut e = match a.flag("dir") {
        Some(dir) => {
            let ctx = a.num("ctx", 2048usize.max(prompt.next_multiple_of(1024) + 1024))?;
            let o = DynOpts { ctx, chunk: a.num("chunk", 512usize.max(prompt))?, part: 0, graph: true, device: 0, layout: level_layout(level)? };
            load_dyn(case, Path::new(dir), &o, level)?
        }
        None => random_dyn_routed(case, level, level_layout(level)?, "sumcheck", None)?.0,
    };
    let (n, vocab) = (e.desc().layers.len(), e.desc().vocab as u32);
    let layers = if a.flag("layers") == Some("none") {
        Vec::new()
    } else if a.flag("layers") == Some("all") {
        (0..n).collect()
    } else {
        numbers(a, "layers")?.unwrap_or_else(|| {
            let mut l: Vec<usize> = (0..5).map(|i| i * (n - 1) / 4).collect();
            l.dedup();
            l
        })
    };
    if let Some(l) = layers.iter().find(|&&l| l >= n) {
        return err(format!("--layers: {l}, and the model has {n}"));
    }
    parts.push(begun.elapsed().as_secs_f64());
    let products = e.products();
    // (single values are told of the rows as they came alone)
    let single = a.has("values");
    let kinds = if single { &ZEROS[2..] } else { &ZEROS[..] };
    // a text's tokens for a real model (each sequence its own part of it), else any
    let text: Vec<u32> = match a.flag("dir") {
        Some(dir) => crate::tok::Tok::load(Path::new(dir))?.encode(crate::bench::PASSAGE)?,
        None => (0..997u32).map(|i| 3 + (i * 7919) % (vocab - 3)).collect(),
    };
    let token = |seq: usize, at: usize| text[(seq * 31 + at) % text.len()];
    {
        let Some((k, s)) = e.as_step(users.max(2))? else { return err(format!("{case}: no scheduler's step")) };
        if k < users {
            return err(format!("{case}: room for {k} sequences, {users} asked"));
        }
        let given = given.clone().unwrap_or_default();
        if prompt > s.chunk() {
            return err(format!("--prompt {prompt}: a pass takes {} tokens at most", s.chunk()));
        }
        // each sequence reads a start of its own, then takes one row in a step of each number of rows
        let head = a.num("before", 24usize)?.max(1);
        if !counts.is_empty() {
            for q in 0..users {
                let t: Vec<u32> = (0..head).map(|i| token(q, i)).collect();
                room(s, q as i32, head + counts.len() + 1)?;
                s.prefill(&[q as i32], 0, &t, false)?;
            }
        }
        let slots: Vec<[i32; 1]> = (0..users).map(|q| [q as i32]).collect();
        products.begin(&layers, true, given);
        products.turned(single);
        for (i, &m) in counts.iter().enumerate() {
            for (n, part) in slots.chunks(m).enumerate() {
                products.zeros(n == 0 && !single);
                let row = |p: &'_ [i32; 1]| (token(p[0] as usize, head + i), head + i);
                let step: Vec<Row> = part.iter().map(|p| Row::new(row(p).0, row(p).1, p)).collect();
                s.decode(&step)?;
            }
        }
        // (a prompt starts where its sequence holds nothing: the steps' sequences are given up first, and each prompt's before the next)
        if !counts.is_empty() {
            s.release(&slots.concat())?;
        }
        // (the first sequence, from its start: a prompt of each length in one pass)
        for &n in &prompts {
            let t: Vec<u32> = (0..n).map(|i| token(0, i)).collect();
            room(s, 0, n + 1)?;
            products.zeros(!single);
            s.prefill(&[0], 0, &t, true)?;
            s.release(&[0])?;
        }
    }
    let (held, left) = products.end();
    parts.push(begun.elapsed().as_secs_f64());
    // (every layer asked for has to give one on each kind of inputs, or it was not looked at)
    if let Some(l) = layers.iter().find(|l| !kinds.iter().all(|&z| held.iter().any(|h| h.zeros == z && h.name.contains(&format!("layers.{l}."))))) {
        return err(format!("{case}, layer {l}: no product of it was held"));
    }
    // (and the head one at every number of rows, or be named among those whose rows are not unpacked here)
    let at = |m: usize| kinds.iter().all(|&z| held.iter().any(|h| h.head() && h.m == m && h.zeros == z));
    let of_a_prompt = (!prompts.is_empty()).then_some(1);
    if let Some(m) = counts.iter().copied().chain(of_a_prompt).find(|&m| !at(m)).filter(|_| !left.contains(&e.head_name())) {
        return err(format!("{case}: no product of the LM head on {m} rows was held"));
    }
    if given.is_none() {
        println!("{case} at {level}, layers {layers:?}: {} products held, up to {JUDGED} rows of each beside sums in 64 bits", held.len());
        let mut left = left;
        left.sort();
        left.dedup();
        left.iter().for_each(|l| println!("open {l}: its rows are not unpacked here, and it was not looked at"));
    }
    let sums: Vec<Vec<f64>> = if given.is_none() { sums_of(&e, &held, false)? } else { Vec::new() };
    if given.is_none() && single {
        let mass: Vec<u8> = sums_of(&e, &held, true)?.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(mass_of(out), mass).map_err(|e| Error(format!("{}: {e}", out.display())))?;
    }
    // (where a run's time goes, for whoever has to fit one between others)
    eprintln!("({:.0} s to load, {:.0} s for the steps, {:.0} s for the sums)", parts[0], parts[1] - parts[0], begun.elapsed().as_secs_f64() - parts[1]);
    write_held(out, &held, &sums)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf(x: f32) -> u16 {
        round(x as f64)
    }

    #[test]
    fn a_double_is_rounded_once_to_sixteen_bits() {
        // 1 and the next bf16 above it (1 + 2^-7): the middle goes to the even one, a hair past it up, though the float nearest to that is the middle itself
        let (step, hair) = (2f64.powi(-7), 2f64.powi(-40));
        assert_eq!((round(1.0), round(1.0 + step)), (0x3f80, 0x3f81));
        assert_eq!((round(1.0 + step / 2.0), round(1.0 + step * 1.5)), (0x3f80, 0x3f82));
        assert_eq!((round(1.0 + step / 2.0 + hair), round(1.0 + step / 2.0 - hair)), (0x3f81, 0x3f80));
        assert_eq!((round(-(1.0 + step / 2.0 + hair)), round(1.0 + step * 1.5 - hair)), (0xbf81, 0x3f81));
        assert_eq!((round(0.0), round(-0.0)), (0, 0x8000));
    }

    #[test]
    fn a_sum_is_the_rows_product_whatever_the_columns() {
        // 3 rows of 11 columns (not a multiple of the lanes) by 2 rows of x
        let w: Vec<u16> = (0..33).map(|i| bf(i as f32 - 16.0)).collect();
        let x: Vec<f64> = (0..22).map(|i| i as f64 * 0.5).collect();
        let want: Vec<f64> =
            (0..3).flat_map(|r| (0..2).map(move |m| (0..11).map(|c| ((r * 11 + c) as f64 - 16.0) * ((m * 11 + c) as f64 * 0.5)).sum())).collect();
        assert_eq!(sums(&w, &x, 11), want);
    }

    /// Sums as a product's are: 40,000 of them, of either sign and many sizes.
    fn some() -> Vec<f64> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        (0..40_000)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    fn up(y: &[u16]) -> Vec<f64> {
        y.iter().map(|&y| wide(y)).collect()
    }

    fn tally(y: &[u16], was: Option<&[u16]>, sums: &[f64]) -> Tally {
        let mut t = Tally::default();
        t.add(&up(y), was.map(up).as_deref(), sums);
        t
    }

    #[test]
    fn the_sums_rounded_once_hold_and_each_fault_is_seen() {
        let sums = some();
        let y: Vec<u16> = sums.iter().map(|&s| round(s)).collect();
        // one value in `each` rounded the other way, up as often as down, as sums in fp32 give
        let near = |each: usize| {
            let mut v = y.clone();
            v.iter_mut().step_by(each).enumerate().for_each(|(i, y)| *y = if i % 2 == 0 { *y + 1 } else { *y - 1 });
            v
        };
        let (a, b) = (near(1000), near(700));
        for (y, was) in [(&y, None), (&a, None), (&a, Some(&b[..])), (&b, Some(&a[..]))] {
            let t = tally(y, was, &sums);
            assert!(t.past(was.is_some()).is_none(), "{t:?}");
        }
        assert_eq!((tally(&a, None, &sums).other, tally(&y, Some(&a), &sums).other, tally(&a, Some(&a), &sums).changed), ([40, 0], [0, 40], 0));
        // each planted fault, and a value that is no number, beside a product that has none and with none named
        let mut broken = y.clone();
        broken[7] = 0x7fc0;
        let mut faults = vec![("broken", broken)];
        for how in ["cut", "gain", "turned"] {
            let mut v = up(&y);
            plant(how, 100, false, &mut v, &sums).unwrap();
            faults.push((how, v.iter().map(|&v| round(v)).collect()));
        }
        for (how, v) in &faults {
            assert!(tally(v, None, &sums).past(false).is_some() && tally(v, Some(&a), &sums).past(true).is_some(), "{how}");
        }
        assert!(plant("other", 1, false, &mut [0.0; 4], &sums).is_err());
        assert!(tally(&[], None, &[]).past(false).is_some());
    }

    /// The LM head's floats: sums in fp32 hold, beside another order of adding too, and each planted fault is seen, a rounding to 16 bits among them.
    #[test]
    fn a_heads_floats_are_held_to_a_part_of_a_rounding_to_sixteen_bits() {
        let sums = some();
        // (off by some units of the last bit of a float, up as often as down)
        let near = |units: i32| -> Vec<f64> {
            let off = |i: usize| (i as i32 % (2 * units + 1) - units) as f64 * 2f64.powi(-24);
            sums.iter().enumerate().map(|(i, &s)| (s * (1.0 + off(i))) as f32 as f64).collect()
        };
        let of = |y: &[f64], was: Option<&[f64]>| {
            let mut t = Tally { head: true, ..Tally::default() };
            t.add(y, was, &sums);
            t
        };
        let (a, b) = (near(3), near(7));
        for (y, was) in [(&a, None), (&b, None), (&a, Some(&b[..])), (&b, Some(&a[..]))] {
            assert!(of(y, was).past(was.is_some()).is_none(), "{:?}", of(y, was));
        }
        let rounded: Vec<f64> = sums.iter().map(|&s| wide(round(s))).collect();
        let mut faults = vec![("rounded", rounded), ("broken", a.clone())];
        faults[1].1[7] = f64::NAN;
        for how in ["cut", "gain", "turned"] {
            let mut v = a.clone();
            plant(how, 100, true, &mut v, &sums).unwrap();
            faults.push((how, v));
        }
        for (how, v) in &faults {
            assert!(of(v, None).past(false).is_some() && of(v, Some(&a)).past(true).is_some(), "{how}");
        }
        // (one that leans by a hundred thousandth of the sums is past the bound of the other products' too)
        let less: Vec<f64> = sums.iter().map(|&s| (s * (1.0 - 1e-5)) as f32 as f64).collect();
        assert!(of(&less, Some(&a)).past(true).is_some_and(|w| w.contains("along the sums")), "{:?}", of(&less, Some(&a)).past(true));
    }

    #[test]
    fn a_lean_that_the_replaced_product_has_too_is_not_its_own() {
        // both cut one value in 50 toward zero: not the same ones, as much in all; and one that cuts one in 10 leans more
        let sums = some();
        let cut = |each: usize, from: usize| -> Vec<u16> {
            let down = |s: f64| ((s as f32).to_bits() >> 16) as u16;
            sums.iter().enumerate().map(|(i, &s)| if i % each == from { down(s) } else { round(s) }).collect()
        };
        let (a, b, more) = (cut(50, 0), cut(50, 7), cut(10, 3));
        assert!(tally(&a, Some(&b), &sums).past(true).is_none(), "{:?}", tally(&a, Some(&b), &sums).leans());
        assert!(tally(&more, Some(&b), &sums).past(true).is_some(), "{:?}", tally(&more, Some(&b), &sums).leans());
        assert!(tally(&more, Some(&b), &sums).leans()[1].0 < 0.0);
        // a product that differs from the replaced one along the sums by less than `LEAST` holds however many values say so, and one by three times that does not
        let of = |lean: f64| Tally { values: 1, square: 1.0, size: 1.0, error: [1.0; 3], along: [lean, 0.0], ..Tally::default() };
        assert!(of(-0.9 * LEAST).past(true).is_none() && of(-3.0 * LEAST).past(true).is_some());
    }

    #[test]
    fn a_kernels_inputs_in_a_row_are_its_sources() {
        // 30,720 outputs of 3,840 inputs and the other way about, on 114 processors: the library's blocks two a processor
        let (up, down) = ((30_720, 3840, 16), (3840, 15_360, 48));
        assert_eq!(
            [Some("512"), Some("1024"), Some("0")].map(|w| super::in_a_row("fedtile96l4h", 228, up, [w, None, None])),
            [Some(512), Some(1024), Some(3840)]
        );
        let in_a_row = |kernel: &str, blocks: usize, of: (usize, usize, usize)| super::in_a_row(kernel, blocks, of, [None; 3]);
        assert_eq!((in_a_row("fold_gemm_int4h_1", 228, up), in_a_row("fold_gemm_int4_4", 228, down)), (Some(480), Some(512)));
        assert_eq!((in_a_row("skinnyx4h", 480, up), in_a_row("skinnyt6o4", 60, down)), (Some(480), Some(1920)));
        assert_eq!((in_a_row("rowtile1wl4h", 114, up), in_a_row("rowtile3l4", 114, down)), (Some(1920), Some(32 * 64)));
        assert_eq!(in_a_row("rowtile1wl4h", 114, (30_720, 3840, 48)), Some(1920));
        assert_eq!((in_a_row("pairrows1l6", 132, (640, 2048, 4)), in_a_row("pairrows1l4", 132, (9216, 8192, 4))), (Some(1024), Some(2048)));
        assert_eq!((in_a_row("firstrows2l4h", 114, up), in_a_row("firstrows1l4", 132, (3840, 15_360, 16))), (Some(32 * 43), Some(32 * 19)));
        assert_eq!(
            (in_a_row("fewrows2l4h", 228, up), in_a_row("fewrows1l4", 264, (3840, 15_360, 4)), in_a_row("fewpair1l6", 132, (9216, 2560, 4))),
            (Some(960), Some(32 * 14), Some(640))
        );
        let full = (3840, 15_360, 64);
        assert_eq!(
            (in_a_row("rowtile4l4h", 132, full), in_a_row("rowtile4al4h", 132, full), in_a_row("fold_gemm_int4h_4", 132, full)),
            (Some(1760), Some(512), Some(880))
        );
        // (blocks of whole outputs: a quarter of 512 columns to each of four warps, and never more than 512 before their sums are begun anew)
        assert_eq!((in_a_row("wholerows16l6", 128, (2048, 4096, 4)), in_a_row("wholerows8c", 256, (2048, 512, 16))), (Some(512), Some(128)));
        assert_eq!((in_a_row("steprowsl4h", 114, up), in_a_row("steprowsl4", 114, down)), (Some(2048), Some(64 * 32)));
        assert_eq!((in_a_row("steptile64l4h", 228, up), in_a_row("steptile128l4", 114, down)), (Some(512), Some(512)));
        assert_eq!((in_a_row("fedtile96l4h", 228, up), in_a_row("fedtile128l4", 32, (2048, 1024, 128))), (Some(2048), Some(512)));
        assert_eq!(["fedtile64l4h", "fedtile64l4", "fedtile32l6", "fedtile96l6"].map(|k| in_a_row(k, 228, up)), [2048, 1024, 1024, 2048].map(Some));
        assert_eq!((in_a_row("rowtile1wl4", 114, (26_624, 6656, 16)), in_a_row("skinnyx4", 416, (26_624, 6656, 16))), (Some(2048), Some(832)));
        assert_eq!((in_a_row("manyrows176l4", 114, (3840, 15_360, 176)), in_a_row("another", 1, up)), (Some(2048), None));
        assert_eq!(
            [None, Some("2048"), Some("0")].map(|w| super::in_a_row("manyrows176l4", 114, (3840, 15_360, 1024), [None, w, Some("1")])),
            [Some(4096), Some(2048), Some(64 * 203)]
        );
        assert_eq!(["manyrows256l4h", "manyrows256pl4h"].map(|k| in_a_row(k, 114, (3840, 4096, 256))), [Some(64 * 17); 2]);
        assert_eq!(
            ["manyrows192l4", "manyrows192pl4"].map(|k| in_a_row(k, 114, (3840, 4096, 192))),
            ["manyrows256l4", "manyrows256pl4"].map(|k| in_a_row(k, 114, (3840, 4096, 256)))
        );
        assert_eq!(["manyrows128wl6", "manyrows128l6"].map(|k| in_a_row(k, 114, (30_720, 3840, 128))), [Some(512), Some(2048)]);
        let of = |v: &[Option<usize>]| longest(&v.iter().copied().collect());
        assert_eq!((of(&[Some(480)]), of(&[Some(1920), Some(480)]), of(&[None, Some(480)])), ("480".into(), "480 to 1920".into(), "an unknown number".into()));
    }

    #[test]
    fn what_was_held_reads_back() {
        let h = |i: usize| Held {
            mat: i,
            name: format!("model.layers.{i}.mlp"),
            rows: 2,
            cols: 3,
            m: 2,
            x: vec![i as u16; 6],
            y: vec![7; 4],
            floats: Vec::new(),
            kernels: vec![("one".into(), 114), ("two".into(), i)],
            zeros: 90,
            moved: [i, 0],
        };
        // (and the head's, of floats)
        let head = Held { name: "lm_head.weight".into(), y: Vec::new(), floats: vec![0.25, -1.5e-9, 3.0, 4.0], ..h(3) };
        assert_eq!((h(1).head(), head.head(), values(&head, &[1]), values(&h(1), &[0])), (false, true, vec![3.0, 4.0], vec![wide(7); 2]));
        let f = std::env::temp_dir().join(format!("glyd-sums-test-{}", std::process::id()));
        write_held(&f, &[h(1), h(2), head.clone()], &[vec![0.5; 4]]).unwrap();
        assert_eq!(read_held(&f).unwrap(), [(h(1), vec![0.5; 4]), (h(2), vec![]), (head, vec![])]);
        let all = std::fs::read(&f).unwrap();
        std::fs::write(&f, &all[..all.len() - 1]).unwrap();
        assert!(read_held(&f).is_err());
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn the_rows_judged_are_spread_over_the_pass() {
        assert_eq!(judged(3), [0, 1, 2]);
        let r = judged(2048);
        assert_eq!((r.len(), r[0], r[1], r[63]), (64, 0, 32, 2016));
    }
}
