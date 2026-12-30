//! `roundcheck CASE --across N`: a long pass either side of a row count at which its products cut their sums otherwise.
//!
//! A packed product of more than 64 rows is run in blocks of 256 rows, and the columns of its matrix are cut into as many parts as fill the GPU's last wave of blocks (`fold::parts_to_fill`). One
//! block of rows more can so change the number of parts, and with it the order in which every row's sums are added. The other checks' passes have at most 64 rows. Here one prompt of N + 16
//! tokens is read in one pass, and again in a pass of N and one of 16: with N a multiple of 256 the first pass has a block more. The rows of the two readings differ in their last digits, a
//! router or an indexer then picks otherwise at a near tie, and from there the readings compute different sums. So neither is held to the other: each is held to the CPU's f32 reference on its
//! own picks (`by_reference`), whether or not the two lie within the kind's bound of each other. At a level that loses no bit alone: the reference reads the release's own values.

use super::by_reference::{ByReference, Kept};
use super::{dyn_opts, fill, hist, level_layout, load_dyn, room, routers_of, Ch, DynOpts, BESIDE_KL};
use crate::ffi::{err, Result};
use crate::sched::{ModelStep, Row};
use std::path::Path;

/// The tokens past N, a block of the KV cache.
const PAST: usize = 16;
/// The steps after the prompt whose rows are held too: they read what the prompt left.
const STEPS: usize = 3;
/// The prompts.
const PROMPTS: u32 = 2;

/// The rows of one reading, each with its history of picks.
type Read = Vec<(Vec<f32>, Ch)>;

/// `prompt` read `by` tokens a pass, then `after`, a step each.
fn read(s: &mut dyn ModelStep, prompt: &[u32], after: &[u32], by: usize) -> Result<Read> {
    let Some(l) = fill(s, 0, prompt, by, true)? else { return err("no logits after the prompt") };
    let mut rows = vec![(l, hist(s, 0, prompt.len() - 1))];
    for (t, &f) in after.iter().enumerate() {
        let at = prompt.len() + t;
        room(s, 0, at + 2)?;
        s.decode(&[Row::new(f, at, &[0])])?;
        rows.push((s.logits(0)?, hist(s, 0, at)));
    }
    s.release(&[0])?;
    Ok(rows)
}

/// The check of the model in `dir`, which the CPU reference reads from `reads`.
pub(super) fn check(a: &crate::args::Args, case: &str, dir: &Path, reads: &Path) -> Result<()> {
    use crate::conv::Gen;
    let level = a.flag("level").unwrap_or("penguin");
    if level_layout(level)?.is_some() {
        return err(format!(
            "roundcheck {case} --across: at {level} the values lose bits, and the reference it is held to reads the release's own: penguin alone"
        ));
    }
    let n: usize = a.num("across", 256usize)?;
    let most = n + PAST;
    let o = DynOpts { ctx: (most + STEPS + 1).next_multiple_of(64), chunk: most, ..dyn_opts(level_layout(level)?) };
    // (a release's simulated quantizers make a whole step of a last digit: off, as `roundcheck` holds rows past 16)
    let mut e = match case {
        "deepseek-v4" | "deepseek-v41" => crate::dynamic::deepseek_v4::load_sim(dir, &o, false)?,
        _ => load_dyn(case, dir, &o, level)?,
    };
    let Some(routers) = routers_of(dir, &e)? else { return err(format!("{case} has no experts: `roundcheck {case}` holds its rows to each other")) };
    let reference = ByReference::new(reads, &routers);
    let vocab = e.desc().vocab as u32;
    let Some((_, s)) = e.as_step(1)? else { return err(format!("{case}: no scheduler's step")) };
    if s.chunk() < most || s.window() < most + STEPS + 1 {
        return err(format!("{case}: a pass of {} rows and a sequence of {} tokens, where {most} rows in one pass are asked for", s.chunk(), s.window()));
    }
    println!("{case} at {level}: a prompt of {most} tokens in one pass, against in passes of {n} and {PAST}");
    s.trace_choices(true);
    let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    let mut fails = 0;
    for seed in 1..=PROMPTS {
        let (prompt, after) = (toks(most, seed), toks(STEPS, 100 + seed));
        let (whole, cut) = (read(s, &prompt, &after, most)?, read(s, &prompt, &after, n)?);
        let differ = whole.iter().zip(&cut).filter(|(a, b)| a.0.iter().zip(&b.0).any(|(x, y)| x.to_bits() != y.to_bits())).count();
        let rows = whole.into_iter().zip(cut).enumerate();
        let rows: Vec<Kept> = rows
            .map(|(t, (a, b))| Kept {
                alone: a.0,
                beside: b.0,
                choices: (a.1, b.1),
                tokens: prompt.iter().chain(&after[..t]).copied().collect(),
                prompt: prompt.len(),
            })
            .collect();
        let v = reference.judge(&rows, BESIDE_KL.1)?;
        fails += !v.ok() as usize;
        println!("{} prompt {seed}: {differ} of {} rows have other bits; {}", if v.ok() { "PASS" } else { "FAIL" }, rows.len(), v.words());
        v.notes.iter().for_each(|n| println!("       {n}"));
    }
    s.trace_choices(false);
    if let Some((held, words)) = reference.together() {
        fails += !held as usize;
        println!("{} {words}", if held { "PASS" } else { "FAIL" });
    }
    if fails > 0 {
        return err(format!("roundcheck {case} --across {n}: {fails} failed"));
    }
    println!("roundcheck {case} --across {n}: PASS");
    Ok(())
}
