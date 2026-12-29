//! `swapcheck CASE [--level L] [--users N]`: conversations swapped to the computer's memory and back while steps are launched ahead, held to the bit to the same steps with nothing swapped.
//!
//! The requests run on pools too small for them, every one sent back for room swapped, and the scheduler records the make-up of each step it launches (`Sched::steps`): its rows that
//! decode and its prompts' pieces, in their order. Then an engine of the same model whose pools hold all of them runs the same steps, each sequence in a slot of its own from its
//! first step to its last, on the tokens the first run chose, and has to choose each of them again with the same logit. (The requests run freely on large pools are no such answer:
//! more of them run at once there, and a row's last bits may turn on how many prompt rows its step holds.) `usercheck` holds its swapped requests to
//! the bit only with prompts one a pass or with exact replies, and neither launches a step ahead.
//!
//! Where the engine's recurrent states are written now and then and the rows since run again (src/dynamic/held_rows.rs), the engine they are held to writes its states at every step
//! (GLYD_ENGINE_HELD=0): a sequence swapped with rows held goes on from the states it would have had.
//!
//! Two schedulers run on the one engine, the second with fewer requests: the copies of the second are waited for as the first's are (`Dyn::swap_strays`). A third swaps nothing: its
//! sequences sent back run again from their first token, as one with a token in the step in flight does under any mode (`Sched::preempt`), so that this way is tried in every run.
use crate::conv::Gen;
use crate::dynamic::Dyn;
use crate::ffi::{err, Error, Result};
use crate::logits::{level_layout, random_dyn_at};
use crate::sched::{Ev, ModelStep, PrefillJob, Reply, Row, Sched, StepMade, Submit, SwapMode};
use std::collections::BTreeMap;

/// The blocks a group of the pools that are too small, and of those that hold every request whole.
const FEW: &str = "24";
const ALL: &str = "512";

/// The prompts of `usercheck`.
fn prompt(k: usize, n: usize, vocab: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 3 + (i * 7919 + k as u32 * 104_729) % (vocab - 3)).collect()
}

/// A sequence: its prompt's length, its tokens (the prompt's, then its reply's), and each reply token's logit.
struct Told {
    prompt: usize,
    tokens: Vec<u32>,
    logits: Vec<u32>,
}

/// What a scheduler ran.
struct Ran {
    told: BTreeMap<u64, Told>,
    steps: Vec<StepMade>,
    swapped: u64,
    /// Times one was sent back and not swapped: it ran again from its first token.
    rerun: u64,
}

/// `n` requests on `e`, `users` of them running at once, by a scheduler of their own that gives one sent back up as `mode` says: the sequences by their number, the steps, and how many times one
/// was swapped, or ran again.
fn squeezed(e: &mut Dyn, users: usize, n: usize, mode: SwapMode) -> Result<Ran> {
    let vocab = e.desc().vocab as u32;
    let Some((k, st)) = e.as_step(16)? else { return err("swapcheck: no scheduler's step") };
    if k < n {
        return err(format!("swapcheck: a step of {k} sequences, where the {n} requests each take a slot of the engine they are held to"));
    }
    let st: &mut dyn ModelStep = st;
    let mut s = Sched::new(st, users).keeping(false).recording(true).overlapping(true);
    s.set_swapping(mode);
    s.steps = Some(Vec::new());
    let lens = [9usize, 70, 23, 130, 41, 17, 33, 64, 65, 12, 100];
    let (mut live, mut round) = (Vec::new(), 0usize);
    while live.len() < n || live.iter().any(|l: &(_, _, _, bool)| !l.3) {
        if live.len() < n {
            let i = live.len();
            let (tx, rx) = std::sync::mpsc::channel();
            let text = prompt(i, lens[i % lens.len()] + i / lens.len(), vocab);
            let reply = Reply {
                params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
                max_new: 24 + 5 * (i % 7),
                ignore_eos: true,
                ..Default::default()
            };
            s.submit(Submit {
                prompt: text.clone(),
                reply,
                out: tx,
                abort: Default::default(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            live.push((rx, text.len(), text, false));
        }
        s.tick()?;
        round += 1;
        if round > 100_000 {
            return err("swapcheck: the requests do not end");
        }
        for (rx, _, tokens, ended) in live.iter_mut() {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    Ev::Token(t) => tokens.push(t),
                    Ev::End(Ok(_)) => *ended = true,
                    Ev::End(Err(e)) => return Err(e),
                    _ => {}
                }
            }
        }
    }
    let mut by: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for &(id, _, l) in s.chosen.iter().flatten() {
        by.entry(id).or_default().push(l.to_bits());
    }
    if by.len() != live.len() {
        return err(format!("swapcheck: {} sequences chose tokens, of {} requests", by.len(), live.len()));
    }
    // (the scheduler numbers the requests in the order they came)
    let told = by.into_iter().zip(live).map(|((id, logits), (_, prompt, tokens, _))| (id, Told { prompt, tokens, logits })).collect();
    Ok(Ran { told, steps: s.steps.take().unwrap_or_default(), swapped: s.stats.swapped, rerun: s.stats.preempted - s.stats.swapped })
}

/// Each sequence's choices with their logits' bits, by their place in its reply.
type Choices = BTreeMap<u64, BTreeMap<usize, (u32, u32)>>;

/// The same steps on `e`, whose pools hold every sequence whole.
fn again(e: &mut Dyn, told: &BTreeMap<u64, Told>, steps: &[StepMade]) -> Result<Choices> {
    let Some((_, st)) = e.as_step(16)? else { return err("swapcheck: no scheduler's step") };
    let mut slot: BTreeMap<u64, [i32; 1]> = BTreeMap::new();
    let mut got = Choices::new();
    for m in steps {
        // (a sequence that runs again from its first token does so in an emptied slot. What the step in flight chose as it was sent back was not taken: the choice made again at that place counts)
        for (id, ..) in m.jobs.iter().filter(|j| j.1 == 0) {
            if let (Some(s), Some(of)) = (slot.get(id), told.get(id)) {
                st.release(s)?;
                st.prompt_len(s[0], of.prompt)?;
            }
        }
        for (id, upto) in m.rows.iter().map(|&(id, pos)| (id, pos + 1)).chain(m.jobs.iter().map(|&(id, start, n, _)| (id, start + n))) {
            let of = told.get(&id).ok_or_else(|| Error(format!("swapcheck: a step of sequence {id}, which no request is")))?;
            if !slot.contains_key(&id) {
                slot.insert(id, [slot.len() as i32]);
                st.prompt_len(slot[&id][0], of.prompt)?;
            }
            if !st.grow(slot[&id][0], upto)? {
                return err(format!("swapcheck: pools of {ALL} blocks a group have no room for sequence {id}"));
            }
        }
        let token =
            |id: u64, at: usize| told[&id].tokens.get(at).copied().ok_or_else(|| Error(format!("swapcheck: a row at {at} of sequence {id}, past its tokens")));
        let rows =
            m.rows.iter().map(|&(id, pos)| Ok(Row { token: token(id, pos)?, pos, pages: &slot[&id], after: None, drafts: &[] })).collect::<Result<Vec<_>>>()?;
        let jobs: Vec<PrefillJob> =
            m.jobs.iter().map(|&(id, start, n, last)| PrefillJob { pages: &slot[&id], start, tokens: &told[&id].tokens[start..start + n], last }).collect();
        let l = st.launch(&rows, &jobs)?;
        let (rows, ends) = st.finish(l)?;
        // (a row at a place chooses the token of the next, a prompt's last piece the one after it)
        let ends = m.jobs.iter().zip(ends).filter_map(|(j, s)| s.map(|s| (j.0, j.1 + j.2, s)));
        for (id, next, s) in m.rows.iter().zip(rows).map(|(r, s)| (r.0, r.1 + 1, s)).chain(ends) {
            let at = next.checked_sub(told[&id].prompt).ok_or_else(|| Error(format!("swapcheck: sequence {id} chose a token at {next}, inside its prompt")))?;
            got.entry(id).or_default().insert(at, (s.token, s.logit.to_bits()));
        }
    }
    let used: Vec<i32> = slot.values().map(|s| s[0]).collect();
    st.release(&used)?;
    Ok(got)
}

/// The replies of `told` that `got` does not hold to the bit: which, and at which of their tokens first.
fn other(told: &BTreeMap<u64, Told>, got: &Choices) -> Vec<(u64, usize)> {
    let none = BTreeMap::new();
    told.iter()
        .filter_map(|(id, t)| {
            let (g, reply) = (got.get(id).unwrap_or(&none), &t.tokens[t.prompt..]);
            let at = (0..reply.len()).find(|&i| g.get(&i) != Some(&(reply[i], t.logits[i])));
            at.map(|i| (*id, i))
        })
        .collect()
}

pub fn run(a: &crate::args::Args) -> Result<()> {
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("wren");
    let users = a.num("users", 8)?;
    std::env::set_var("GLYD_ENGINE_PAGES", FEW);
    let mut e = random_dyn_at(case, level, level_layout(level)?, "swapcheck", None)?;
    let (mut ran, mut before) = (Vec::new(), 0);
    for (n, mode) in [(2 * users, SwapMode::Always), (2 * users - users / 2, SwapMode::Always), (2 * users - users / 4, SwapMode::Never)] {
        let r = squeezed(&mut e, users, n, mode)?;
        let beside = e.swaps_beside() - before;
        before += beside;
        println!(
            "{case} at {level}: {n} requests, {} steps; swapped {} times, {beside} of them copied back while a step or a copy of block tables was queued; run again from the first token {} times",
            r.steps.len(),
            r.swapped,
            r.rerun
        );
        if mode == SwapMode::Never && r.rerun == 0 {
            return err("swapcheck: no sequence ran again from its first token, so that way was not tried");
        }
        if mode == SwapMode::Always && beside == 0 {
            return err("swapcheck: no sequence came back while anything was queued, so the order of its table was not tried");
        }
        ran.push(r);
    }
    let (strays, again_rows) = (e.swap_strays(), e.held_done().again);
    let (holds, why) = e.holds();
    println!("{case} at {level}: states {why}; {again_rows} held rows run again");
    if holds && again_rows == 0 {
        return err("swapcheck: a model that holds rows ran none of them again, so that was not tried");
    }
    drop(e);
    std::env::set_var("GLYD_ENGINE_PAGES", ALL);
    std::env::set_var("GLYD_ENGINE_HELD", "0");
    let mut e = random_dyn_at(case, level, level_layout(level)?, "swapcheck", None)?;
    let (mut replies, mut tokens, mut bad) = (0, 0, Vec::new());
    for (i, r) in ran.iter_mut().enumerate() {
        let got = again(&mut e, &r.told, &r.steps)?;
        replies += r.told.len();
        tokens += r.told.values().map(|t| t.logits.len()).sum::<usize>();
        bad.extend(other(&r.told, &got).into_iter().map(|(id, at)| (i + 1, id, at)));
        // (that the comparison sees one logit's last bit: the longest reply's first one turned)
        let (&id, t) = r.told.iter_mut().max_by_key(|t| t.1.logits.len()).expect("requests");
        t.logits[0] ^= 1;
        if !other(&r.told, &got).contains(&(id, 0)) {
            return err("swapcheck: a logit's last bit turned on purpose was not seen");
        }
    }
    println!("{case} at {level}: {tokens} tokens of {replies} replies chosen again by the same steps with room for every sequence, each with its logit; a last bit turned on purpose was seen");
    if !bad.is_empty() {
        return err(format!(
            "swapcheck: {} of {replies} replies are not the same steps' with nothing swapped (scheduler, reply, first token): {bad:?}",
            bad.len()
        ));
    }
    if strays > 0 {
        return err(format!("swapcheck: {strays} blocks were taken with a fence no copy of this engine's was given, which can hide one that still runs"));
    }
    println!("PASS {case} at {level}: 0 of {replies} replies differ, and no fence is an older scheduler's");
    Ok(())
}
