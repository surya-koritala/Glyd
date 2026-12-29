//! `sumcheck --draft DIR|own [--k N] [--users 2,4] [--before N]`: the products of a draft model's passes held to their sums, as the module above holds a model's own: every one by its own matrices, and those of the
//! LM head it shares with the model. What they make are guesses, each of which the model checks, so that no reading of replies says whether a kernel is right for them: a wrong one is seen as fewer guesses kept,
//! or not at all.
//!
//! For each number of `--users`, so many sequences take a step whose rows carry the text's next tokens as guesses, as many as a step of so many users has rows for, and all of them are kept; then the draft model
//! follows with at most N guesses each (15), and that is what is held. So a block draft model's passes have its block's rows for each sequence, and a head that makes a guess a pass one row for each.

use super::super::{draft_model, level_layout, load_beside, load_drafting_dyn, room, DynOpts};
use super::{numbers, read_held, sums_of, write_held, JUDGED};
use crate::dynamic::products::Held;
use crate::dynamic::Dyn;
use crate::ffi::{err, Result};
use crate::sched::{Followed, ModelStep, PrefillJob, Row};
use std::path::Path;

/// The engine with what drafts beside it, and the tokens its sequences read: a text's for a model of `--dir`, else any.
fn load(a: &crate::args::Args, case: &str, level: &str, named: &str, k: usize) -> Result<(Dyn, Vec<u32>)> {
    let o = DynOpts { ctx: a.num("ctx", 2048usize)?, chunk: a.num("chunk", 512usize)?, part: 0, graph: true, device: 0, layout: level_layout(level)? };
    let beside = (named != "own").then(|| Path::new(named));
    if let Some(dir) = a.flag("dir").map(Path::new) {
        return Ok((load_beside(dir, beside, &o, k)?, crate::tok::Tok::load(dir)?.encode(crate::bench::PASSAGE)?));
    }
    if beside.is_some() {
        return err(format!("--draft {named}: a draft model's directory beside the model of --dir, or `own`"));
    }
    let dir = std::env::temp_dir().join(format!("glyd-sumcheck-draft-{case}-{}", std::process::id()));
    let e = draft_model(case, &dir).and_then(|()| load_drafting_dyn(case, &dir, &o, k));
    let _ = std::fs::remove_dir_all(&dir);
    let e = e?;
    let vocab = e.desc().vocab as u32;
    Ok((e, (0..997u32).map(|i| 3 + (i * 7919) % (vocab - 3)).collect()))
}

/// A way's process of `sumcheck --draft`: the passes run, and the draft model's products held, with their sums where the rows are its own.
pub(super) fn pass(a: &crate::args::Args, case: &str, level: &str, named: &str, out: &Path) -> Result<()> {
    if a.has("values") || ["layers", "rows", "prompt"].into_iter().any(|f| a.flag(f).is_some()) {
        return err("--draft: every product of the draft model is held, so --layers, --rows, --prompt and --values are not taken with it");
    }
    let users = numbers(a, "users")?.unwrap_or_else(|| vec![2, 4]);
    let most = users.iter().copied().max().unwrap_or(0);
    let (k, before) = (a.num("k", 15usize)?.max(1), a.num("before", 24usize)?.max(1));
    if users.contains(&0) || most == 0 {
        return err("--users: from 1");
    }
    let given: Option<Vec<Held>> = a.flag("given").map(|f| read_held(Path::new(f))).transpose()?.map(|h| h.into_iter().map(|h| h.0).collect());
    let (begun, first) = (std::time::Instant::now(), given.is_none());
    let (mut e, text) = load(a, case, level, named, k)?;
    let loaded = begun.elapsed().as_secs_f64();
    if e.serve_rows(most)?.is_none_or(|n| n < most) {
        return err(format!("{case}: no scheduler's step for {most} sequences"));
    }
    // (each sequence its own part of the text, whose next token is known whatever the model would write)
    let token = |seq: usize, at: usize| text[(seq * 31 + at) % text.len()];
    let tokens = |seq: usize, from: usize, n: usize| -> Vec<u32> { (from..from + n).map(|i| token(seq, i)).collect() };
    let rides = k.min(e.head_beside(most) / most);
    let products = e.products();
    let names = e.hold_drafts(given.unwrap_or_default())?;
    // (each sequence reads a start of its own, and the draft model behind it)
    let slots: Vec<[i32; 1]> = (0..most).map(|q| [q as i32]).collect();
    let mut read = vec![before; most];
    for (q, slot) in slots.iter().enumerate() {
        let t = tokens(q, 0, before + 1);
        room(&mut e, slot[0], before + 1)?;
        e.prefill_many(&[PrefillJob { pages: slot, start: 0, tokens: &t[..before], last: true }])?;
        e.follow(&[Followed { slot: slot[0], pos: 0, next: &t[1..], guesses: 0 }])?;
    }
    products.zeros(true);
    for &n in &users {
        let ahead: Vec<Vec<u32>> = (0..n).map(|q| tokens(q, read[q] + 1, rides)).collect();
        for (slot, at) in slots.iter().zip(&read).take(n) {
            room(&mut e, slot[0], at + rides + 2)?;
        }
        let rows: Vec<Row> = (0..n).map(|q| Row { drafts: &ahead[q], ..Row::new(token(q, read[q]), read[q], &slots[q]) }).collect();
        ModelStep::decode(&mut e, &rows)?;
        let next: Vec<Vec<u32>> = (0..n).map(|q| tokens(q, read[q] + 1, rides + 1)).collect();
        let seqs: Vec<Followed> = (0..n).map(|q| Followed { slot: slots[q][0], pos: read[q], next: &next[q], guesses: k }).collect();
        let held = products.count();
        products.rest(false);
        let followed = e.follow(&seqs);
        products.rest(true);
        followed?;
        if products.count() == held {
            return err(format!("{case}: no product of the draft model's passes after a step of {n} sequences was held"));
        }
        read[..n].iter_mut().for_each(|at| *at += rides + 1);
    }
    let (held, mut left) = products.end();
    let ran = begun.elapsed().as_secs_f64();
    if !held.iter().any(Held::head) && left.is_empty() {
        return err(format!("{case}: no product of the LM head for the draft model was held"));
    }
    if first {
        let rows: std::collections::BTreeSet<usize> = held.iter().map(|h| h.m).collect();
        println!(
            "{case} at {level}, its draft model's passes after steps of {users:?} sequences with {rides} guesses each: {} products held, of {rows:?} rows, up to {JUDGED} rows of each beside sums in 64 bits",
            held.len()
        );
        left.sort();
        left.dedup();
        left.iter().for_each(|l| println!("open {l}: its rows are not unpacked here, and it was not looked at"));
        names
            .iter()
            .filter(|n| !left.contains(n) && !held.iter().any(|h| &h.name == *n))
            .for_each(|n| println!("open {n}: no product by it came in these passes"));
    }
    let sums: Vec<Vec<f64>> = if first { sums_of(&e, &held, false)? } else { Vec::new() };
    eprintln!("({loaded:.0} s to load, {:.0} s for the steps, {:.0} s for the sums)", ran - loaded, begun.elapsed().as_secs_f64() - ran);
    write_held(out, &held, &sums)
}
