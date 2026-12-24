//! The check that a conversation which gave its slot up goes on from its end as one that kept its slot does: `usercheck CASE --ends`.

use super::*;
use crate::kv_host::ends::LAST_NOT_READ;
use crate::sched::{Ev, Finish, ModelStep, Reply, Sched, Submit};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::Arc;

/// A request's end: its prompt, the tokens of it that were found, its reply and each token's logit as bits.
#[derive(Clone, PartialEq)]
struct Got {
    prompt: Vec<u32>,
    found: usize,
    reply: Vec<u32>,
    logits: Vec<u32>,
}

/// A serving: what is asked beside the conversations' turns, whether the host tier is on, and what is planted.
#[derive(Clone, Copy, PartialEq)]
enum How {
    /// The conversations alone, each in a slot of its own from its first turn to its last, and no host tier.
    Stay,
    /// Every one gives its slot up after each turn, and no host tier.
    Gone,
    /// The same with the host tier.
    Tier,
    /// With the host tier, every copy back at a price over the tokens it saves.
    Dear,
    /// And an end's last token not compared; its last block, which is not full, taken for a full one; its states wrong.
    LastNotRead,
    EndAsFull,
    WrongStates,
}

/// `usercheck CASE --ends [--users N] [--tokens T]`, a random model with recurrent states: N conversations of four turns, each turn of a length of its own, so that the last block is filled in
/// every way; the first two turns one after another, the next two at once. Served by one that has no host tier, where each keeps its slot (`How::Stay`) and goes on in it from its last
/// token; and with the tier where each gives its slot up after every turn (`How::Tier`): short requests take every slot, and before every other turn long ones take the blocks too. Held:
///   - every turn finds as much as the one that kept its slot, all but the last token of what it read and wrote; the passes are then the same, so every reply is that one's, token for token and
///     each token's logit to the bit. It holds with experts too;
///   - what is asked between the turns finds no end: the conversation gone on with but for the last token of it, for a token in the middle of its last block, and the whole of it in
///     another scope. What they find is a state kept at a boundary, or nothing, and where that is as much as a serving with no tier finds, the conversations leaving alike (`How::Gone`), the
///     passes are the same and so are the replies, to the bit. Where more is found the passes are others, and rounding alone turns a random model's greedy tokens: nothing is said of those;
///   - a turn whose copy back is declined for its price costs its answer nothing (`How::Dear`: every one is): as many are declined as turns find less than the one that kept its slot, counted
///     turn by turn, and each finds what it finds with no tier, the reply the same to the bit. In the servings that are held to what was found, none is declined;
///   - the comparisons see the faults they are for. Served again with the last token of an end not compared, with an end's last block taken for a full one, and with states that come back wrong:
///     each must be seen by what was found or by the replies, and the last two by the replies.
pub(super) fn users_come_back(case: &str, level: &str, users: usize, tokens: usize) -> Result<()> {
    use crate::conv::Gen;
    use crate::dynamic::pages::BLOCK;
    let mut e = random_dyn_with(case, level, "usercheck", &DynOpts { chunk: crate::dynamic::EXACT_ROWS, ..dyn_opts(level_layout(level)?) })?.0;
    let (vocab, unit) = (e.desc().vocab as u32, e.whole_start());
    if e.cuts() || !e.can_mark() {
        return err(format!("usercheck {case} --ends: a model without recurrent states goes on from any whole block, and has no ends"));
    }
    // (some of the conversations reach a boundary whose states are kept, some never do)
    e.ask_state_every((8 * BLOCK).next_multiple_of(unit));
    let Some((k, s)) = e.as_step(users + 2)? else { return err(format!("{case}: no scheduler's step")) };
    if k < users || !s.keeps() || !s.shares_starts() {
        return err(format!("{case}: {k} sequences for {users} conversations, kept when they end ({}) and found by name ({})", s.keeps(), s.shares_starts()));
    }
    let (every, window) = (s.snap_every(), s.window());
    let text = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    println!(
        "{case} at {level}: {users} conversations of four turns in {k} slots, states kept at boundaries of {every} tokens, a sequence of {window} tokens at most (GLYD_ENGINE_PAGES={})",
        std::env::var("GLYD_ENGINE_PAGES").unwrap_or_else(|_| "not set".into())
    );
    // (the requests `asked` at once, each a scope, a prompt and the tokens of its reply)
    let ask = |sched: &mut Sched<&mut dyn ModelStep>, asked: Vec<(u64, Vec<u32>, usize)>| -> Result<Vec<Got>> {
        sched.chosen.iter_mut().for_each(Vec::clear);
        let mut rx = Vec::new();
        for (scope, prompt, n) in &asked {
            let ((tx, r), cached) = (std::sync::mpsc::channel(), Arc::new(AtomicU32::new(0)));
            sched.submit(Submit {
                prompt: prompt.clone(),
                reply: Reply {
                    params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
                    max_new: *n,
                    ignore_eos: true,
                    logprobs: None,
                    stop_ids: Vec::new(),
                    progress: false,
                    adapter: 0,
                },
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: cached.clone(),
                created: Default::default(),
                salt: *scope,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            rx.push((r, cached));
        }
        while !sched.idle() {
            sched.tick()?;
        }
        // (a sequence's number rises with the submits)
        let mut logits: std::collections::BTreeMap<u64, Vec<u32>> = Default::default();
        for &(id, _, l) in sched.chosen.iter().flatten() {
            logits.entry(id).or_default().push(l.to_bits());
        }
        let mut logits = logits.into_values();
        let mut got = Vec::new();
        for ((r, cached), (_, prompt, _)) in rx.into_iter().zip(asked) {
            let mut reply = Vec::new();
            loop {
                match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                    Ev::Token(t) => reply.push(t),
                    Ev::End(Ok(Finish::Length)) => break,
                    Ev::End(f) => return err(format!("a sequence ended {f:?} before its tokens")),
                    _ => {}
                }
            }
            got.push(Got { prompt, found: cached.load(Relaxed) as usize, reply, logits: logits.next().unwrap_or_default() });
        }
        Ok(got)
    };
    let mut servings = 0u64;
    // (a serving's turns, each turn's conversations in order; what was asked between them; and the copies back declined for their price in each turn; its prompts in scopes of its own, so that it finds nothing of another's. What a prompt has of the
    // turns before it is what was said in `script`, the first serving's own, so that every serving is asked the same)
    let mut serve = |s: &mut dyn ModelStep, how: How, script: Option<&[Got]>| -> Result<(Vec<Got>, Vec<Got>, [u64; 4])> {
        use crate::dynamic::{fail_copy_back, Fault};
        s.release(&(0..k as i32).collect::<Vec<_>>())?;
        servings += 1;
        let scope = 1000 * servings;
        let tier = !matches!(how, How::Stay | How::Gone);
        let mut sched = Sched::new(&mut *s, k)
            .in_context(crate::runtime::context::Context::new())
            .host_tier(if tier { 1 << 30 } else { 0 })
            .recording(true)
            .overlapping(true);
        if let (true, (false, why)) = (tier, sched.host_tier_state()) {
            return err(format!("usercheck {case} --ends: the host tier is off: {}", why.unwrap_or("not asked for")));
        }
        LAST_NOT_READ.set(how == How::LastNotRead);
        let (mut turns, mut between, mut declined): (Vec<Got>, Vec<Got>, [u64; 4]) = (Vec::new(), Vec::new(), [0; 4]);
        let figures = |sched: &Sched<&mut dyn ModelStep>| -> serde_json::Value {
            serde_json::from_str(&crate::sched::stats_json_of(sched.context())).unwrap_or_default()
        };
        let priced_out = |sched: &Sched<&mut dyn ModelStep>| figures(sched)["kv_host"]["declined"].as_u64().unwrap_or(0);
        for t in 0..4usize {
            let prompt = |c: usize| -> Vec<u32> {
                let more = text(17 + 5 * c + 3 * t + if t == 0 { 23 + 23 * c } else { 0 }, (10 * t + c) as u32);
                let said = t.checked_sub(1).map_or(Vec::new(), |t| {
                    let last = &script.unwrap_or(&turns)[t * users + c];
                    [&last.prompt[..], &last.reply[..]].concat()
                });
                [said, more].concat()
            };
            let asked: Vec<_> = (0..users).map(|c| (scope + c as u64, prompt(c), tokens + c)).collect();
            // (a copy back is always worth it here, however slow the way back was as the tier measured it at its start, beside whatever else the GPU did: what is held is what is asked)
            (sched.stats.pass_tokens, sched.stats.pass_ns) = (1000, if how == How::Dear { 1 } else { 1_000_000_000_000 });
            let before = priced_out(&sched);
            let plant = |t: usize| match how {
                How::EndAsFull if t > 0 => fail_copy_back(Fault::EndAsFull),
                How::WrongStates if t > 0 => fail_copy_back(Fault::SpoiledStates),
                _ => {}
            };
            if t < 2 {
                for one in asked {
                    plant(t);
                    turns.extend(ask(&mut sched, vec![one])?);
                }
            } else {
                plant(t);
                turns.extend(ask(&mut sched, asked)?);
            }
            declined[t] = priced_out(&sched) - before;
            if how == How::Stay {
                continue;
            }
            let short = |sched: &mut Sched<&mut dyn ModelStep>, seed: usize| {
                ask(sched, (0..k).map(|j| (scope + 98, text(8, (100 + seed * k + j) as u32), 4)).collect())
            };
            short(&mut sched, 2 * t)?;
            if t % 2 == 1 {
                for j in 0..2 {
                    ask(&mut sched, vec![(scope + 99, text(window.saturating_sub(48), (50 + 2 * t + j) as u32), 8)])?;
                }
            }
            for c in 0..users {
                let last = &script.unwrap_or(&turns)[t * users + c];
                let all = [&last.prompt[..], &last.reply[..last.reply.len() - 1]].concat();
                let past = all.len() / BLOCK * BLOCK;
                for (n, (at, more)) in [(all.len() - 1, 0), ((past + all.len()) / 2, 0), (usize::MAX, 500)].into_iter().enumerate() {
                    let mut p = [&all[..], &text(21, (200 + 3 * c + n) as u32)].concat();
                    if let Some(x) = p.get_mut(at) {
                        *x = 3 + (*x + 1) % (vocab - 3);
                    }
                    between.extend(ask(&mut sched, vec![(scope + more + c as u64, p, 6)])?);
                }
            }
            short(&mut sched, 2 * t + 1)?;
        }
        LAST_NOT_READ.set(false);
        if tier {
            println!("  /stats kv_host at the end: {}", figures(&sched)["kv_host"]);
        }
        Ok((turns, between, declined))
    };
    let stay = serve(s, How::Stay, None)?;
    let script = Some(&stay.0[..]);
    let (gone, tier) = (serve(s, How::Gone, script)?, serve(s, How::Tier, script)?);
    let mut fails = 0usize;
    let mut say = |ok: bool, what: String| {
        fails += !ok as usize;
        println!("{} {what}", if ok { "PASS" } else { "FAIL" });
    };
    // (of two servings' requests alike: found otherwise, other tokens, and other logits where as much was found)
    let apart = |a: &[Got], b: &[Got]| -> (usize, usize, usize) {
        let of = |f: &dyn Fn(&Got, &Got) -> bool| a.iter().zip(b).filter(|(a, b)| f(a, b)).count();
        (of(&|a, b| a.found != b.found), of(&|a, b| a.reply != b.reply), of(&|a, b| a.found == b.found && a.logits != b.logits))
    };
    let ends: Vec<usize> = (0..3 * users).map(|i| stay.0[i].prompt.len() + stay.0[i].reply.len() - 1).collect();
    let mut past = ends.iter().map(|n| n % BLOCK).collect::<Vec<_>>();
    past.sort_unstable();
    past.dedup();
    // (the turns of `a` that did not find what they were to, as words: the first three)
    let missed = |a: &[Got], want: &dyn Fn(usize) -> usize| -> String {
        let of = (users..a.len()).filter(|&i| a[i].found != want(i)).take(3);
        of.map(|i| format!("; conversation {} in turn {} found {} for {}", i % users, i / users, a[i].found, want(i))).collect()
    };
    let not = missed(&stay.0, &|i| ends[i - users]);
    say(
        not.is_empty() && past.len() >= BLOCK / 2,
        format!("each conversation that keeps its slot goes on from its last token, {} tokens past a whole block{not}", list(&past)),
    );
    let (f, r, l) = apart(&stay.0, &tier.0);
    say(
        (f, r, l) == (0, 0, 0) && tier.2 == [0; 4],
        format!(
            "{} turns of conversations that gave their slots up, beside those that kept them: {f} found otherwise, {r} of other tokens, {l} of other logits; {} copies back declined for their price{}",
            tier.0.len(),
            tier.2.iter().sum::<u64>(),
            missed(&tier.0, &|i| stay.0[i].found)
        ),
    );
    // (what was asked between the turns finds a boundary's states at most: a whole number of `every`, and before where it parts)
    let bounded = |g: &[Got]| g.iter().filter(|g| g.found % every != 0 || g.found + 22 > g.prompt.len()).count();
    let (f, _, l) = apart(&gone.1, &tier.1);
    let (wrong, same) = (bounded(&tier.1), tier.1.len() - f);
    say(
        (wrong, l) == (0, 0) && same >= users,
        format!(
            "{} prompts that part from a conversation in its last block or are of another scope: {wrong} found an end; of the {same} that found as much as with no tier {l} are of other logits",
            tier.1.len()
        ),
    );
    let more = gone.0.iter().zip(&tier.0).filter(|(a, b)| b.found > a.found).count();
    say(more >= 2 * users, format!("the conversations' turns beside a server with no tier, from which they left alike: {more} of {} found more", tier.0.len()));
    let dear = serve(s, How::Dear, script)?;
    let less: Vec<u64> = (0..4).map(|t| (t * users..(t + 1) * users).filter(|&i| dear.0[i].found < stay.0[i].found).count() as u64).collect();
    let (f, r, l) = apart(&gone.0, &dear.0);
    say(
        dear.2[..] == less[..] && less[1..].iter().all(|&n| n == users as u64) && (f, r, l) == (0, 0, 0),
        format!(
            "every copy back at a price over its tokens: {:?} declined in the four turns, {less:?} turns found less than those that kept their slots; beside a server with no tier {f} found otherwise, {r} of other tokens, {l} of other logits",
            dear.2
        ),
    );
    for (how, what) in [
        (How::LastNotRead, "an end's last token not compared"),
        (How::EndAsFull, "an end's last block taken for a full one"),
        (How::WrongStates, "an end's states wrong"),
    ] {
        let bad = serve(s, how, script)?;
        let ((f, r, l), wrong) = (apart(&stay.0, &bad.0), bounded(&bad.1));
        let (_, r1, l1) = apart(&tier.1, &bad.1);
        let seen = if how == How::LastNotRead { wrong > 0 } else { r + l > 0 };
        if how != How::LastNotRead {
            say(crate::dynamic::copy_back_spoiled(), format!("{what}: it came to a copy back"));
        }
        say(seen, format!("{what}, and it is seen: of the turns {f} found otherwise, {r} of other tokens, {l} of other logits; of those that part {wrong} found an end, {r1} of other tokens, {l1} of other logits"));
    }
    match fails {
        0 => Ok(()),
        n => err(format!("usercheck {case} --ends: {n} failed")),
    }
}

/// `1, 2 and 3`.
fn list(n: &[usize]) -> String {
    let all: Vec<String> = n.iter().map(usize::to_string).collect();
    match all.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
        _ => all.concat(),
    }
}
