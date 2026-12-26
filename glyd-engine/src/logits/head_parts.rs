//! Parts of `usercheck CASE --draft K` of a model whose own draft head follows the sequences of the steps, for one reply at a time: what the head keeps of the plain steps of a trial, a head that often
//! agrees with its model, and the name of the blocks that hold its keys.

use super::guesses::replies_of;
use super::{draft_model, dyn_opts, level_layout, load_drafting_dyn, load_dyn, DynOpts};
use crate::dynamic::Dyn;
use crate::ffi::{err, Result};
use crate::sched::{ModelStep, Reply, Sched};
use std::path::Path;

/// All of them for the case's random model in `dir`, `k` guesses a round at most. `one_exact`: a reply alone is held to the model's own; else it is counted. How many failed.
pub(super) fn head_parts(case: &str, level: &str, dir: &Path, o: &DynOpts, k: usize, one_exact: bool) -> Result<usize> {
    let mut e = load_drafting_dyn(case, dir, o, k)?;
    let vocab = e.desc().vocab as u32;
    let prompt: Vec<u32> = (0..23).map(|i| 3 + (i * 7919 + 104_729) % (vocab - 3)).collect();
    // (the scheduler's room, with the head's)
    drop(sched(&mut e, 2)?);
    let later = read_later(case, &mut e, &prompt, k)?;
    // (two sequences with their guesses in one step: as many of these as leave every row the bits of its own pass)
    let fit = k.min(e.exact_rows_most() / 2 - 1);
    let own = if fit < k {
        past_own_bits(case, &mut e, k)?;
        drop(e);
        own_text(case, &mut load_drafting_dyn(case, dir, o, fit)?, one_exact)?
    } else {
        let failed = own_text(case, &mut e, one_exact)?;
        drop(e);
        failed
    };
    // (`agreeing` makes a head of the model's own directory agree with it: a block drafter is a model beside it, whose kept guesses are given it, `Sched::knowing`)
    let agreed = if super::BLOCK_CASES.contains(&case) { 0 } else { agreed(case, level, k, one_exact)? };
    Ok(later + own + head_is_named(case, level, dir, o, k)? + agreed)
}

/// The different tokens a reply holds more than, for its guesses to be some kept and some not.
const WORDS: usize = 8;

/// The guesses of every single reply that have to be kept, and as many that have to be refused, for a comparison of the replies to say anything of a head that agrees with its model at times. (A count a reply,
/// not a share of the rounds: how many of a hundred rounds keep a guess is the draw's and the GPU's own, a quarter for one family's random model, and a bound beside that share is met on one card and missed
/// on another.)
const BOTH_WAYS: usize = 8;

/// A scheduler of `users` sequences on `e`.
fn sched(e: &mut Dyn, users: usize) -> Result<Sched<&mut dyn ModelStep>> {
    use crate::conv::Gen;
    let Some((slots, step)) = e.as_step(users)? else { return err("no scheduler's step") };
    Ok(Sched::new(step, slots).keeping(false))
}

/// The rows of the plain steps of a trial, which the head reads together after the last, against the same rows read as each step lands: the head's keys and values of the reply so far, byte for byte. They
/// say which row's state was kept for which, where the guesses made from them may not (`held` counts those). The guess after them is counted too: it is made at the last of several rows of a pass, whose
/// attention sums in another order than that of a row alone. How many failed.
fn read_later(case: &str, e: &mut Dyn, prompt: &[u32], k: usize) -> Result<usize> {
    use crate::sched::{Followed, Following, PrefillJob, Row};
    let (steps, pages) = (crate::draft::HeadWorth::TRIAL, [0i32]);
    let mut ran = |later: bool| -> Result<(Vec<Vec<u8>>, Vec<u32>, Vec<u32>)> {
        let e: &mut Dyn = e;
        let mut text = prompt.to_vec();
        e.grow(0, prompt.len() + steps + k + 1)?;
        e.following(Following::Landed);
        let read = e.prefill_many(&[PrefillJob { pages: &pages, start: 0, tokens: prompt, last: true }])?;
        text.extend(read.iter().flatten().map(|s| s.token));
        e.follow(&[Followed { slot: 0, pos: 0, next: &text[1..], guesses: 1 }])?;
        let mut guesses = Vec::new();
        for i in 0..steps {
            let at = prompt.len() + i;
            e.following(if later { Following::Later } else { Following::Landed });
            text.push(ModelStep::decode(e, &[Row::new(text[at], at, &pages)])?[0].token);
            if !later || i + 1 == steps {
                let from = if later { prompt.len() } else { at };
                guesses = e.follow(&[Followed { slot: 0, pos: from, next: &text[from + 1..], guesses: if i + 1 == steps { k } else { 1 } }])?.remove(0);
            }
        }
        let keys = e.head_kv(0, prompt.len() + steps, false)?;
        e.following(Following::Not);
        e.release(&pages)?;
        Ok((keys, guesses, text))
    };
    // (these first: a row they left out would find its bytes there already, written by the others)
    let after = ran(true)?;
    let each = ran(false)?;
    let apart: Vec<usize> = (0..each.0.len()).filter(|&p| each.0[p] != after.0[p]).collect();
    let bytes: usize = each.0.iter().map(Vec::len).sum();
    let good = apart.is_empty() && bytes > 0 && each.2 == after.2;
    println!(
        "{} {case}: {steps} steps' rows read together after the last: its keys and values of {} of {} positions ({bytes} bytes) another than read as each step lands{}; the guesses after them {}",
        if good { "PASS" } else { "FAIL" },
        apart.len(),
        each.0.len(),
        apart.first().map_or(String::new(), |p| format!(", the first at {p} (a prompt of {})", prompt.len())),
        if each.1 == after.1 { "the same" } else { "others (counted)" }
    );
    Ok(!good as usize)
}

/// What the two sequences of `own_text` are guessed for by: nothing, the draft head alone, or the head and what a lookup in their own texts finds, with the texts that are said to follow there too
/// (`Sched::offering`).
enum By {
    Nothing,
    Head,
    Both(Vec<Vec<u32>>),
}

/// The two requests of `own_text`: a prompt each that says one line three times over, a greedy reply to each.
fn said_thrice(vocab: u32) -> Vec<(Vec<u32>, Reply)> {
    let params = crate::sampler::Params { temperature: 0.0, ..Default::default() };
    let like = Reply { params, max_new: 160, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
    let line = |u: u32| (0..8 + 3 * u).map(move |i| 3 + (i * 7919 + u * 104_729) % (vocab - 3));
    (0..2).map(|u| ((0..3).flat_map(|_| line(u)).collect(), like.clone())).collect()
}

/// `asks`, two of them, answered at once: the replies, what the scheduler counted, and the rows of the largest step that read no prompt.
fn two_at_once(e: &mut Dyn, asks: &[(Vec<u32>, Reply)], by: By) -> Result<(Vec<Vec<u32>>, crate::sched::Stats, usize)> {
    let mut s = sched(e, 2)?;
    s.steps = Some(Vec::new());
    match by {
        By::Nothing => s.heads_most(Some(0)),
        By::Head => s.heads_alone(),
        By::Both(offered) => s.offering(offered),
    }
    // (a random model's head is sure of nothing it says)
    s.heads_by_place();
    s.heads_cost_nothing();
    let got = replies_of(&mut s, asks, 0, 0)?;
    let widest = s.steps.iter().flatten().filter(|m| m.jobs.is_empty()).map(super::follow_behind::rows_of).max().unwrap_or(0);
    Ok((got, s.stats, widest))
}

/// Two sequences whose prompts say one line three times over, at once, with the draft head and with what a lookup in their own texts finds, whichever is worth more: some of both have to ride, and the
/// replies are the model's own (`exact`; else they are counted). The first is offered its own reply as if its text held it, one token in five another (`Sched::offering`), for a random model's text need
/// not offer a thing: of these some have to be kept and some not. That holds of steps whose rows each have the bits of their own pass (`Dyn::exact_rows_most`), so the head is to make no more guesses than
/// two sequences have rows for there (`past_own_bits`: what more of them do). A row beside which a prompt is read has other bits, and others again where guesses ride there too: so one pass reads both
/// prompts. A run that had a larger step, or read a prompt beside a row, says nothing and fails. How many failed.
fn own_text(case: &str, e: &mut Dyn, exact: bool) -> Result<usize> {
    let (asks, most) = (said_thrice(e.desc().vocab as u32), e.exact_rows_most());
    let (want, none, _) = two_at_once(e, &asks, By::Nothing)?;
    let (got, stats, widest) = two_at_once(e, &asks, By::Both(vec![[&asks[0].0[..], &want[0]].concat()]))?;
    let (all, own, beside) = (stats.drafts, stats.copies, none.both + stats.both);
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    let on = crate::tune!("GLYD_ENGINE_HEAD_COPIES").as_deref() != Some("0");
    let rode = if on { own[2] > 0 && own[1] > own[2] } else { own[1] == 0 };
    let said = beside == 0 && widest <= most;
    let good = (same == want.len() || !exact) && none.drafts[1] == 0 && stats.follow_lost == 0 && all[0] > own[0] && rode && said;
    println!(
        "{} {case}: two sequences at once with a draft head's guesses and what is looked up in their own texts: {same} of {} replies the model's own{}; of the head's {} guesses {} kept, of the texts' {} {} kept, in steps of up to {widest} rows{}",
        if good { "PASS" } else { "FAIL" },
        want.len(),
        if exact { "" } else { " (counted)" },
        all[1] - own[1],
        all[2] - own[2],
        own[1],
        own[2],
        if said { String::new() } else { format!("; nothing is said by it: {beside} steps read a prompt beside a row, and a row has its own pass's bits in steps of up to {most}") }
    );
    Ok(!good as usize)
}

/// Why `own_text` is not asked of a head that makes `k` guesses each where the two sequences' steps are then of more rows than leave each the bits of its own pass: the same two sequences with the head's
/// guesses alone, nothing looked up. Their replies part from the model's own there too, by the rows and not by what the texts offered. Counted: where they part is the random model's own.
fn past_own_bits(case: &str, e: &mut Dyn, k: usize) -> Result<()> {
    let (asks, most) = (said_thrice(e.desc().vocab as u32), e.exact_rows_most());
    let want = two_at_once(e, &asks, By::Nothing)?.0;
    let (got, stats, widest) = two_at_once(e, &asks, By::Head)?;
    println!(
        "COUNTED {case}: the same two with the draft head's guesses alone, {k} each, in steps of up to {widest} rows, where up to {most} have the bits of their own passes: {} of {} replies the model's own; of {} guesses {} kept, {} of them looked up",
        got.iter().zip(&want).filter(|(a, b)| a == b).count(),
        want.len(),
        stats.drafts[1],
        stats.drafts[2],
        stats.copies[1]
    );
    Ok(())
}

/// The case's random model with a draft head that often agrees with it (`agreeing`), so that the head's own guesses are kept, some and not all, and go on after a trial: the replies with as many guesses
/// as pay, one after another, are the model's own. What pays is reckoned as if the head cost nothing (`Sched::heads_cost_nothing`): on so small a model its pass costs more than a step. Where greedy
/// replies go round in a few tokens they are drawn, with a seed each. Where guesses were not both kept and refused, this says that it judged nothing, and fails. How many failed.
fn agreed(case: &str, level: &str, k: usize, one_exact: bool) -> Result<usize> {
    use crate::conv::Gen;
    let dir = std::env::temp_dir().join(format!("glyd-usercheck-agreed-{case}-{}", std::process::id()));
    let made = draft_model(case, &dir).and_then(|()| super::agreeing::agreeing(&dir));
    let r = made.and_then(|()| {
        let o = DynOpts { ctx: 1024, ..dyn_opts(level_layout(level)?) };
        let mut plain = load_dyn(case, &dir, &o, level)?;
        let vocab = plain.desc().vocab as u32;
        let asks_at = |temperature: f32| -> Vec<(Vec<u32>, Reply)> {
            let ask = |u: u32| {
                let params = crate::sampler::Params { temperature, seed: u as u64 + 1, ..Default::default() };
                let prompt = (0..13 + 7 * u).map(|i| 3 + (i * 7919 + u * 104_729) % (vocab - 3)).collect();
                (prompt, Reply { params, max_new: 160, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 })
            };
            (0..4).map(ask).collect()
        };
        let several = |r: &[Vec<u32>]| r.iter().map(|r| r.iter().collect::<std::collections::HashSet<_>>().len()).min().unwrap_or(0);
        let (mut asks, mut want, mut drawn) = (Vec::new(), Vec::new(), 0.0);
        for t in [0.0, 1.0] {
            (asks, drawn) = (asks_at(t), t);
            want = asks.iter().map(|(p, r)| plain.reply(p, r, &mut |_| true).map(|r| r.0)).collect::<Result<Vec<_>>>()?;
            if several(&want) > WORDS {
                break;
            }
        }
        drop(plain);
        let mut e = load_drafting_dyn(case, &dir, &o, k)?;
        let mut s = sched(&mut e, 2)?;
        s.heads_most(None);
        s.heads_by_place();
        s.heads_cost_nothing();
        // (how many trials there are is the choice's own: one is enough where the guesses gain clearly. Counted: the rounds of the replies that begin after one)
        let (mut got, mut after, mut fewest) = (Vec::new(), 0, [usize::MAX; 2]);
        for a in &asks {
            let (trials, [rounds, guessed, kept]) = (s.stats.trials, s.stats.drafts);
            got.push(replies_of(&mut s, std::slice::from_ref(a), 0, 0)?.remove(0));
            after += if trials > 0 { s.stats.drafts[0] - rounds } else { 0 };
            let kept = s.stats.drafts[2] - kept;
            fewest = [fewest[0].min(kept as usize), fewest[1].min((s.stats.drafts[1] - guessed - kept) as usize)];
        }
        let ([rounds, guessed, kept], trials, lost) = (s.stats.drafts, s.stats.trials, s.stats.follow_lost);
        let words = several(&want);
        let judged = fewest.iter().all(|&n| n >= BOTH_WAYS) && words > WORDS;
        let good = (got == want || !one_exact) && after > 0 && lost == 0 && judged;
        println!(
            "{} {case}: a head that often agrees with its model: {} of {} replies the model's own, {kept} of {guessed} guesses kept in {rounds} rounds, at least {} kept and {} refused in a reply, {after} rounds after a trial \
             of plain steps, {trials} trials, {lost} rows the head lacked; {words} different tokens at least in a reply, drawn at a temperature of {drawn}{}",
            if good { "PASS" } else { "FAIL" },
            got.iter().zip(&want).filter(|(a, b)| a == b).count(),
            want.len(),
            fewest[0],
            fewest[1],
            if judged { "" } else { "; a reply has too few guesses kept or too few refused, or its replies go round in a few tokens: this judged nothing" }
        );
        Ok(!good as usize)
    });
    let _ = std::fs::remove_dir_all(&dir);
    r
}

/// The blocks that a server writes to the computer's memory, or to a file, say what form they are of: with the draft head's keys in them another than without, so that neither server takes the other's.
/// How many failed (1 or none).
fn head_is_named(case: &str, level: &str, dir: &Path, o: &DynOpts, k: usize) -> Result<usize> {
    use crate::conv::Gen;
    let form = |mut e: Dyn| -> Result<Option<String>> {
        e.as_step(2)?;
        e.host_spill(1 << 26);
        Ok(e.host_form())
    };
    let (with, without) = (form(load_drafting_dyn(case, dir, o, k)?)?, form(load_dyn(case, dir, o, level)?)?);
    let good = with.is_some() && without.is_some() && with != without;
    println!(
        "{} {case}: the form of the blocks sent to the computer's memory, with the draft head {with:?}, without it {without:?}",
        if good { "PASS" } else { "FAIL" }
    );
    Ok(!good as usize)
}
