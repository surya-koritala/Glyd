//! The check that no step reads a block of a sliding layer's window that no step wrote: `usercheck CASE --cut-back`.

use super::*;

/// `usercheck CASE --cut-back [--users N]`: every block of a sliding layer's window is written before a step reads it, also where a sequence whose replies are drafted is cut back. A step has
/// room for all its guesses before one is checked, so the window moves on with guesses that are not kept; and a conversation that goes on otherwise near its end goes on within the tokens
/// its slot holds. N conversations a round, each drafted from a text that is its reply up to a place, every place in a block four times, and goes on otherwise from there: guesses past it
/// are let go. The caller stops the reply a few tokens on (one that its length ends takes no guesses past its last token, so its last step always has the window where guesses had moved it), and a
/// second request has all of it but a chunk of tokens, the most a slot is cut back by. Counted for every step of them all: the entries of its window with a token that no step
/// wrote (`Pages::unwritten`). One fails the check; and so does a run that would say nothing: no window read, no conversation cut back, no reply stopped, or no block of the
/// window given up for a guess let go. 2 users, and a window that is no whole number of blocks: with one user, or such a window, the pool has no block to spare for one taken again, and with
/// many users a step has room for too few guesses of each.
pub(super) fn users_cut_back(case: &str, level: &str, users: usize) -> Result<()> {
    use crate::conv::Gen;
    use crate::dynamic::pages::{BLOCK, CUT_BACK, LEFT_OUT, UNWRITTEN, WINDOW_READ};
    use crate::sched::{Ev, Finish, Reply, Sched, Submit};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::Arc;
    let mut e = random_dyn_with(case, level, "usercheck", &DynOpts { chunk: crate::dynamic::EXACT_ROWS, ..dyn_opts(level_layout(level)?) })?.0;
    // (guesses from the texts below alone: no reply here repeats 64 of its own tokens. A random model's that repeats a few would be guessed right past the place)
    e.set_lookup(Some(crate::draft::PromptLookup { min: 64, max: 64 })).map_err(Error)?;
    let vocab = e.desc().vocab as u32;
    let Some((k, s)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let chunk = s.chunk();
    let mut sched = Sched::new(s, k);
    // (`asked`: a scope, a prompt, the most tokens of its reply, and those after which the caller stops it)
    let ask =
        |sched: &mut Sched<&mut dyn crate::sched::ModelStep>, asked: &[(u64, Vec<u32>, usize, usize)], no_draft: bool| -> Result<Vec<(Vec<u32>, Finish)>> {
            let mut rx = Vec::new();
            for (scope, prompt, n, _) in asked {
                let ((tx, r), abort) = (std::sync::mpsc::channel(), Arc::new(AtomicBool::new(false)));
                sched.submit(Submit {
                    prompt: prompt.clone(),
                    reply: Reply {
                        params: crate::sampler::Params { temperature: 0.0, no_draft, ..Default::default() },
                        max_new: *n,
                        ignore_eos: true,
                        logprobs: None,
                        stop_ids: Vec::new(),
                        progress: false,
                        adapter: 0,
                    },
                    out: tx,
                    abort: abort.clone(),
                    resumed: Default::default(),
                    cached: Default::default(),
                    created: Default::default(),
                    scope: *scope,
                    pin: 0,
                    priority: 0,
                    key: 0,
                    images: Vec::new(),
                });
                rx.push((r, abort));
            }
            let mut got: Vec<(Vec<u32>, Option<Finish>)> = vec![Default::default(); asked.len()];
            while !sched.idle() || got.iter().any(|x| x.1.is_none()) {
                sched.tick()?;
                for (((r, abort), (reply, end)), (_, _, _, until)) in rx.iter().zip(&mut got).zip(asked) {
                    for ev in r.try_iter() {
                        match ev {
                            Ev::Token(t) => reply.push(t),
                            Ev::End(Ok(f @ (Finish::Length | Finish::Stopped))) => *end = Some(f),
                            Ev::End(f) => return err(format!("a sequence ended {f:?} before its tokens")),
                            _ => {}
                        }
                    }
                    abort.store(reply.len() >= *until, Relaxed);
                }
            }
            Ok(got.into_iter().map(|(reply, end)| (reply, end.expect("ended"))).collect())
        };
    let text = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i % (13 + seed % 7) * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    // (a block the window gave up for guesses that were not kept could be read where the reply ends a few tokens after them, before the window moves there again, and the cut is the whole of
    // a chunk: every place in a block, and 1 to 4 tokens after it)
    let rounds = 4 * BLOCK;
    let after = |c: usize| 1 + c / users / BLOCK;
    let prompts: Vec<Vec<u32>> = (0..rounds * users).map(|c| text(96 + 5 * (c % users), c as u32)).collect();
    // (the tokens of conversation c's reply that its guesses have right: enough for the guesses to be many by then)
    let right = |c: usize| (24..24 + BLOCK).find(|i| (prompts[c].len() + i) % BLOCK == c / users % BLOCK).expect("every place of a block");
    let asked: Vec<_> = prompts.iter().map(|p| (0, p.clone(), 24 + BLOCK, usize::MAX)).collect();
    let texts = ask(&mut sched, &asked, true)?;
    sched.knowing((0..prompts.len()).map(|c| [&prompts[c][..], &texts[c].0[..right(c)], &text(2 * chunk, (500 + c) as u32)].concat()).collect());
    let counts = || [&CUT_BACK, &UNWRITTEN, &WINDOW_READ, &LEFT_OUT].map(|x| x.load(Relaxed));
    let (before, mut stopped) = (counts(), 0);
    for round in 0..rounds {
        let of = round * users..(round + 1) * users;
        let first: Vec<_> = of.clone().map(|c| (1 + c as u64, prompts[c].clone(), 24 + BLOCK + 2 * chunk, right(c) + after(c))).collect();
        let replies = ask(&mut sched, &first, false)?;
        stopped += replies.iter().filter(|x| x.1 == Finish::Stopped).count();
        let second: Vec<_> = of
            .zip(&replies)
            .map(|(c, (reply, _))| {
                let said = [&prompts[c][..], reply].concat();
                let kept = said.len() - 1 - chunk;
                (1 + c as u64, [&said[..kept], &text(9, (1000 + c) as u32)].concat(), 8, usize::MAX)
            })
            .collect();
        ask(&mut sched, &second, false)?;
    }
    let now = counts();
    let ([cut, unwritten, read, left], [guessed, drafted, kept]) = (std::array::from_fn(|i| now[i] - before[i]), sched.stats.drafts);
    let ok = unwritten == 0 && read > 0 && cut > 0 && stopped > 0 && left > 0;
    println!(
        "{} {case} at {level}: {} requests of {users} conversations at once, {stopped} replies stopped, {cut} conversations cut back within the tokens their slots held; {guessed} rounds of drafts, {} guesses of {drafted} let go, and {left} times a block of the window that had been given up for them; {unwritten} of the {read} entries read in a sliding window held a token that no step had written",
        if ok { "PASS" } else { "FAIL" },
        2 * rounds * users,
        drafted - kept
    );
    match (ok, unwritten) {
        (true, _) => Ok(()),
        (_, 0) => {
            err(format!("usercheck {case} --cut-back: no sliding window read, no reply stopped, none cut back or no block given up for guesses let go: the check says nothing"))
        }
        _ => err(format!("usercheck {case} --cut-back: {unwritten} entries read before they were written")),
    }
}
