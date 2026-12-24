//! `swapcheck CASE [--level L] [--users N]`: conversations swapped to the computer's memory and back while steps are launched ahead, held to the bit to the same steps with nothing swapped.
//!
//! The requests run on pools too small for them, every one sent back for room swapped, and the scheduler records the make-up of each step it launches (`Sched::steps`): its rows that
//! decode and its prompts' pieces, in their order. Then an engine of the same model whose pools hold all of them runs the same steps, each sequence in a slot of its own from its
//! first step to its last, on the tokens the first run chose, and has to choose each of them again with the same logit. (The requests run freely on large pools are no such answer:
//! more of them run at once there, and a row's last bits may turn on how many prompt rows its step holds.) `usercheck` holds its swapped requests to
//! the bit only with prompts one a pass or with exact replies, and neither launches a step ahead.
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

/// The requests on `e`, `users` of them running at once: the sequences by their number, the steps, and how many times one was swapped.
fn swapped(e: &mut Dyn, users: usize) -> Result<(BTreeMap<u64, Told>, Vec<StepMade>, u64)> {
    let vocab = e.desc().vocab as u32;
    let Some((k, st)) = e.as_step(16)? else { return err("swapcheck: no scheduler's step") };
    let n = 2 * users;
    if k < n {
        return err(format!("swapcheck: a step of {k} sequences, where the {n} requests each take a slot of the engine they are held to"));
    }
    let st: &mut dyn ModelStep = st;
    let mut s = Sched::new(st, users).keeping(false).recording(true).overlapping(true);
    s.set_swapping(SwapMode::Always);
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
                salt: 0,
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
    Ok((told, s.steps.take().unwrap_or_default(), s.stats.swapped))
}

/// The same steps on `e`, whose pools hold every sequence whole: each sequence's choices, with their logits' bits.
fn again(e: &mut Dyn, told: &BTreeMap<u64, Told>, steps: &[StepMade]) -> Result<BTreeMap<u64, Vec<(u32, u32)>>> {
    let Some((_, st)) = e.as_step(16)? else { return err("swapcheck: no scheduler's step") };
    let mut slot: BTreeMap<u64, [i32; 1]> = BTreeMap::new();
    let mut got: BTreeMap<u64, Vec<(u32, u32)>> = BTreeMap::new();
    for m in steps {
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
        let ends = m.jobs.iter().zip(ends).filter_map(|(j, s)| s.map(|s| (j.0, s)));
        for (id, s) in m.rows.iter().map(|r| r.0).zip(rows).chain(ends) {
            got.entry(id).or_default().push((s.token, s.logit.to_bits()));
        }
    }
    let used: Vec<i32> = slot.values().map(|s| s[0]).collect();
    st.release(&used)?;
    Ok(got)
}

/// The replies of `told` that `got` does not hold to the bit: which, and at which of their tokens first.
fn other(told: &BTreeMap<u64, Told>, got: &BTreeMap<u64, Vec<(u32, u32)>>) -> Vec<(u64, usize)> {
    let none = Vec::new();
    told.iter()
        .filter_map(|(id, t)| {
            let (g, reply) = (got.get(id).unwrap_or(&none), &t.tokens[t.prompt..]);
            let at = (0..reply.len()).find(|&i| g.get(i) != Some(&(reply[i], t.logits[i])));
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
    let (mut told, steps, out) = swapped(&mut e, users)?;
    let beside = e.swaps_beside();
    drop(e);
    std::env::set_var("GLYD_ENGINE_PAGES", ALL);
    let mut e = random_dyn_at(case, level, level_layout(level)?, "swapcheck", None)?;
    let got = again(&mut e, &told, &steps)?;
    let bad = other(&told, &got);
    let tokens: usize = told.values().map(|t| t.tokens.len() - t.prompt).sum();
    println!("{case} at {level}: {} requests, {} steps; swapped {out} times, {beside} of them copied back while a step or a copy of block tables was queued; {tokens} tokens compared with the same steps where nothing was swapped", told.len(), steps.len());
    if beside == 0 {
        return err("swapcheck: no sequence came back while anything was queued, so the order of its table was not tried");
    }
    // (that the comparison sees one logit's last bit: the longest reply's middle one turned)
    let (&id, t) = told.iter_mut().max_by_key(|t| t.1.logits.len()).expect("requests");
    let mid = t.logits.len() / 2;
    t.logits[mid] ^= 1;
    if !other(&told, &got).iter().any(|&(i, at)| i == id && at <= mid) {
        return err("swapcheck: a logit's last bit turned on purpose was not seen");
    }
    if !bad.is_empty() {
        return err(format!("swapcheck: {} of {} replies are not the same steps' with nothing swapped (reply, first token): {bad:?}", bad.len(), told.len()));
    }
    println!("PASS {case} at {level}: 0 of {} replies differ; a last bit turned on purpose was seen", told.len());
    Ok(())
}
