//! The check of a conversation whose reply its end token ended while the step after it was launched already: `usercheck CASE --ended`.

use super::*;
use crate::sched::{Ev, Finish, ModelStep, Reply, Row, Sched, Submit};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::Arc;

/// A request's end: its reply, each token's logit as bits, the tokens of its prompt that were found, how far the prompt had been read after each chunk, and whether a step was in flight as it ended.
struct Got {
    reply: Vec<u32>,
    logits: Vec<u32>,
    found: usize,
    cuts: Vec<usize>,
    flying: bool,
}

/// `usercheck CASE --ended [--users N] [--tokens T]`: a random model with recurrent states, N conversations of two turns, each alone. The first reply ends with a token the request stops at, which is not
/// of the reply; where steps are launched ahead, the next step has run that token by then and the states are the ones after it. The second turn has the token in its prompt, as a chat template
/// puts it there. Wherever the scheduler says it goes on from, the reply is held to the same conversation computed from nothing in an empty slot, by the same passes: token for token, and each
/// token's logit to the bit. The comparison must see states that are after another token than the conversation has there: made so on purpose, it is another reply or other logits.
pub(super) fn users_ended(case: &str, level: &str, users: usize, tokens: usize) -> Result<()> {
    use crate::conv::Gen;
    let mut e = random_dyn_with(case, level, "usercheck", &DynOpts { chunk: crate::dynamic::EXACT_ROWS, ..dyn_opts(level_layout(level)?) })?.0;
    let vocab = e.desc().vocab as u32;
    if e.cuts() || !e.can_mark() {
        return err(format!("usercheck {case} --ended: a model without recurrent states is cut back to any token"));
    }
    // (no boundary within these conversations: what is found is in the slot, or nothing)
    e.ask_state_every(512);
    let Some((k, s)) = e.as_step(2)? else { return err(format!("{case}: no scheduler's step")) };
    let text = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    let ask = |sched: &mut Sched<&mut dyn ModelStep>, scope: u64, prompt: &[u32], n: usize, stop: Option<u32>| -> Result<Got> {
        sched.chosen.iter_mut().for_each(Vec::clear);
        let ((tx, r), cached) = (std::sync::mpsc::channel(), Arc::new(AtomicU32::new(0)));
        sched.submit(Submit {
            prompt: prompt.to_vec(),
            reply: Reply {
                params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
                max_new: n,
                ignore_eos: true,
                logprobs: None,
                stop_ids: stop.into_iter().collect(),
                progress: true,
                adapter: 0,
            },
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: cached.clone(),
            created: Default::default(),
            salt: scope,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        let (mut reply, mut cuts, mut ended, mut flying) = (Vec::new(), Vec::new(), false, false);
        while !ended {
            sched.tick()?;
            flying |= sched.step_in_flight();
            for ev in r.try_iter() {
                match ev {
                    Ev::Token(t) => reply.push(t),
                    Ev::Progress(p) => cuts.push(p.done),
                    Ev::End(Ok(Finish::Length | Finish::Stop)) => ended = true,
                    Ev::End(f) => return err(format!("a sequence ended {f:?}")),
                    _ => {}
                }
            }
        }
        while !sched.idle() {
            sched.tick()?;
        }
        let logits = sched.chosen.iter().flatten().map(|x| x.2.to_bits()).collect();
        let found = cached.load(Relaxed) as usize;
        cuts.retain(|&c| c > found);
        Ok(Got { reply, logits, found, cuts, flying })
    };
    // (from nothing: the first prompt cut as it was, the tokens of `all` up to `found` a step each, as they were written, then the second prompt's own chunks and its reply)
    let by_hand = |s: &mut dyn ModelStep, all: &[u32], first: &Got, second: &Got, prompt: usize| -> Result<(Vec<u32>, Vec<u32>)> {
        s.release(&[0])?;
        let mut at = 0;
        for &to in &first.cuts {
            room(s, 0, to + 1)?;
            s.prefill(&[0], at, &all[at..to], to == prompt)?;
            at = to;
        }
        if at != prompt || second.found != 0 && second.found < prompt {
            return err(format!("by hand: a first prompt of {prompt} tokens cut at {:?}, and {} found of it", first.cuts, second.found));
        }
        if second.found == 0 {
            s.release(&[0])?;
            at = 0;
        }
        while at < second.found {
            room(s, 0, at + 2)?;
            s.decode(&[Row::new(all[at], at, &[0])])?;
            at += 1;
        }
        let mut last = None;
        for &to in &second.cuts {
            room(s, 0, to + 1)?;
            last = s.prefill(&[0], at, &all[at..to], to == all.len())?;
            at = to;
        }
        let mut next = last.ok_or_else(|| Error("no sample after the second prompt".into()))?;
        let (mut out, mut logits) = (vec![next.token], vec![next.logit.to_bits()]);
        while out.len() < second.reply.len() {
            room(s, 0, at + 2)?;
            next = s.decode(&[Row::new(next.token, at, &[0])])?.remove(0);
            at += 1;
            out.push(next.token);
            logits.push(next.logit.to_bits());
        }
        Ok((out, logits))
    };
    // (each conversation: its first prompt's tokens, those of its first reply, its second prompt, and the two requests' ends)
    let serve = |s: &mut dyn ModelStep, ahead: bool| -> Result<Vec<(usize, usize, Vec<u32>, Got, Got)>> {
        s.release(&(0..k as i32).collect::<Vec<_>>())?;
        let mut sched = Sched::new(&mut *s, k).in_context(crate::runtime::context::Context::new()).recording(true).overlapping(ahead);
        let mut runs = Vec::new();
        for c in 0..users {
            let (p, scope) = (text(37 + 11 * c, c as u32), 1000 * (1 + ahead as u64) + 2 * c as u64);
            let whole = ask(&mut sched, scope, &p, 40, None)?.reply;
            let Some(at) = (6..40).find(|&i| !whole[..i].contains(&whole[i])) else { continue };
            let first = ask(&mut sched, scope + 1, &p, 40, Some(whole[at]))?;
            if first.reply != whole[..at] {
                return err(format!("usercheck {case} --ended: a reply of {} tokens where it was to end after {at}", first.reply.len()));
            }
            let all = [&p[..], &whole[..=at], &text(23 + c, 70 + c as u32)[..]].concat();
            let second = ask(&mut sched, scope + 1, &all, tokens, None)?;
            runs.push((p.len(), at, all, first, second));
        }
        Ok(runs)
    };
    let mut fails = 0usize;
    for ahead in [false, true] {
        let runs = serve(s, ahead)?;
        let (mut apart, mut seen, mut from) = (0usize, 0usize, [0usize; 5]);
        for (prompt, at, all, first, second) in &runs {
            let what = match second.found {
                0 => 0,
                n if n == *prompt => 1,
                n if n == prompt + at => 2,
                n if n == prompt + at + 1 => 3,
                _ => 4,
            };
            from[what] += 1;
            let hand = by_hand(s, all, first, second, *prompt)?;
            apart += ((&second.reply, &second.logits) != (&hand.0, &hand.1)) as usize;
            // (another token where the reply's last one is, or the prompt's where the reply is run again)
            let mut other = all.clone();
            let place = if second.found > *prompt { second.found - 1 } else { prompt - 1 };
            other[place] = 3 + (other[place] + 1) % (vocab - 3);
            let wrong = by_hand(s, &other, first, second, *prompt)?;
            seen += ((&second.reply, &second.logits) != (&wrong.0, &wrong.1)) as usize;
        }
        // (the step after the reply's last token ran the end token where steps are launched ahead, and only there; a model whose steps are not is asked for them in vain)
        let flying = runs.iter().any(|r| r.3.flying);
        let after = if flying { from[3] } else { from[2] };
        let ok = apart == 0 && seen == runs.len() && runs.len() * 2 > users && after == runs.len() && (ahead || !flying);
        fails += !ok as usize;
        println!(
            "{} {case} at {level}, steps launched ahead {flying} (asked for: {ahead}): {} conversations whose reply an end token ended; the next turn went on from nothing {}, from the prompt's end {}, from the reply's last token {}, from the end token {}, from elsewhere {}; {apart} replies not those of the conversation computed from nothing, to the bit; another token put into the states on purpose seen {seen} times",
            if ok { "PASS" } else { "FAIL" },
            runs.len(),
            from[0],
            from[1],
            from[2],
            from[3],
            from[4]
        );
    }
    match fails {
        0 => Ok(()),
        n => err(format!("usercheck {case} --ended: {n} failed")),
    }
}
