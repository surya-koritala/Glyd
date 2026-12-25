//! `usercheck CASE --draft K` of a model whose own draft head follows the sequence that runs alone, and no other (src/dynamic/follow.rs `Dyn::follows_one`): its guesses are checked in a pass of that
//! one sequence, and the states gone back in where they are not all kept. Every reply is the reply without the head, token for token: whatever the prompt's length against the pools of a sparse
//! attention's keys, up to the context's last place, and where a request draws. A reply beside which another comes and goes is counted against the reply alone, and nothing is guessed while the other
//! runs. The head's guesses are those it makes beside the model's plain steps, and what the engine made for it is within the plan's count.

use super::guesses::{as_many_as_pay, drawing_requests, guessed_to_the_end, head_comes_back, head_is_counted, replies_of};
use super::{draft_model, dyn_opts, level_layout, load_drafting_dyn, load_dyn, DynOpts};
use crate::dynamic::Dyn;
use crate::ffi::{err, Error, Result};
use crate::sched::{ModelStep, Reply, Sched};
use std::collections::HashMap;
use std::path::Path;

/// The random models whose draft head follows the sequence that runs alone.
pub(super) const ALONE_CASES: &[&str] = &["qwen4x"];

/// The tokens of the reply that comes and goes beside a long one: more than a round of guesses can keep, so that the steps with no guess between two are told from one round's.
const SHORT: usize = 16;

/// The check of one case's random model with its head, `k` guesses a round at most, or of the model in `dir`.
pub(super) fn head_alone(case: &str, level: &str, tokens: usize, k: usize, dir: Option<&Path>) -> Result<()> {
    if let Some(dir) = dir {
        return held(case, level, tokens, k, dir);
    }
    let made = std::env::temp_dir().join(format!("glyd-usercheck-alone-{case}-{}", std::process::id()));
    let r = draft_model(case, &made).and_then(|()| held(case, level, tokens, k, &made));
    let _ = std::fs::remove_dir_all(&made);
    r
}

/// A scheduler of `users` sequences on `e`.
fn sched(e: &mut Dyn, users: usize) -> Result<Sched<&mut dyn ModelStep>> {
    use crate::conv::Gen;
    let Some((slots, step)) = e.as_step(users)? else { return err("no scheduler's step") };
    Ok(Sched::new(step, slots).keeping(false))
}

/// How many guesses at a pool's last position are refused where the reply `text[from..]` is guessed by `draft::known`, `k` a round, and goes on for another pool of `pool` tokens and more after it.
fn refused_at_a_pools_end(text: &[u32], from: usize, k: usize, pool: usize) -> usize {
    let texts = [text.to_vec()];
    let (mut n, mut refused) = (from + 1, 0);
    while n < text.len() {
        // (the round's row is the last token's, at n - 1; its guesses' rows are at n and on)
        let guess = crate::draft::known(&texts, &text[..n], k.min(text.len() - n - 1)).map_or(Vec::new(), |g| g.toks);
        let kept = guess.iter().zip(&text[n..]).take_while(|(a, b)| a == b).count();
        refused += (n + kept..n + guess.len()).filter(|at| at % pool == pool - 1 && at + 1 + pool < text.len()).count();
        n += kept + 1;
    }
    refused
}

/// The replies to `visit`, the second of which comes and goes beside the first, guessed by the head and then from the first one's own text (`long`), `k` guesses a round; the guesses made and kept, and the
/// rows that were held beside a sequence's states and run again (src/dynamic/held_rows.rs).
fn with_a_visit(e: &mut Dyn, visit: &[(Vec<u32>, Reply)], long: &[u32], k: usize) -> Result<(Vec<Vec<Vec<u32>>>, [usize; 2], u64)> {
    let was = e.held_done().again;
    let (mut got, mut drafts) = (Vec::new(), [0; 2]);
    for told in [false, true] {
        let mut s = sched(e, 2)?;
        s.heads_most(Some(k));
        if told {
            s.knowing(vec![visit[0].0.iter().chain(long).copied().collect()]);
        }
        got.push(replies_of(&mut s, visit, 9, 0)?);
        drafts = [drafts[0] + s.stats.drafts[1] as usize, drafts[1] + s.stats.drafts[2] as usize];
    }
    Ok((got, drafts, e.held_done().again - was))
}

/// A checked pass that keeps every guess, and a plain step after it: a cut back to the pass's end is refused, since the states are after the step's token too, and the reply goes on as the model's own
/// (`reply`, to `prompt`). How many failed.
fn cut_to_an_older_pass(case: &str, e: &mut Dyn, prompt: &[u32], reply: &[u32], k: usize) -> Result<usize> {
    use crate::sched::{Following, PrefillJob, Row};
    let (n, k, pages) = (prompt.len(), k.clamp(1, 3), [0i32]);
    e.grow(0, n + k + 4)?;
    e.following(Following::Not);
    let read = e.prefill_many(&[PrefillJob { pages: &pages, start: 0, tokens: prompt, last: true }])?;
    let mut said: Vec<u32> = read.iter().flatten().map(|s| s.token).collect();
    let mut step = |e: &mut Dyn, at: usize, drafts: &[u32]| -> Result<()> {
        said.extend(ModelStep::decode(e, &[Row { drafts, ..Row::new(reply[at], n + at, &pages) }])?.iter().map(|s| s.token));
        Ok(())
    };
    step(e, 0, &reply[1..=k])?;
    step(e, k + 1, &[])?;
    let refused = ModelStep::keep_first(e, &pages, n + k + 1).is_err();
    if refused {
        step(e, k + 2, &[])?;
    }
    e.release(&pages)?;
    let good = refused && said == reply[..k + 4];
    println!(
        "{} {case}: a pass of {k} guesses, all kept, and a step after it: a cut back to the pass's end is {}, and its {} tokens are{} the model's own",
        if good { "PASS" } else { "FAIL" },
        if refused { "refused" } else { "taken" },
        said.len(),
        if said == reply[..said.len()] { "" } else { " not" }
    );
    Ok(!good as usize)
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
        let keys = e.head_kv(0, prompt.len() + steps)?;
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

/// The different tokens a reply holds more than, for its guesses to be some kept and some not.
const WORDS: usize = 8;

/// The case's random model with a draft head that often agrees with it (`agreeing`), so that the head's own guesses are kept, some and not all, and go on after a trial: the replies with as many guesses
/// as pay, one after another, are the model's own. What pays is reckoned as if the head cost nothing (`Sched::heads_cost_nothing`): on so small a model its pass costs more than a step. Where greedy
/// replies go round in a few tokens they are drawn, with a seed each. Where guesses were not both kept and refused, this says that it judged nothing, and fails. How many failed.
fn agreed(case: &str, level: &str, k: usize) -> Result<usize> {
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
        s.heads_cost_nothing();
        // (how many trials there are is the choice's own: one is enough where the guesses gain clearly. Counted: the rounds of the replies that begin after one)
        let (mut got, mut after) = (Vec::new(), 0);
        for a in &asks {
            let (trials, rounds) = (s.stats.trials, s.stats.drafts[0]);
            got.push(replies_of(&mut s, std::slice::from_ref(a), 0, 0)?.remove(0));
            after += if trials > 0 { s.stats.drafts[0] - rounds } else { 0 };
        }
        let ([rounds, guessed, kept], trials, lost) = (s.stats.drafts, s.stats.trials, s.stats.follow_lost);
        let words = several(&want);
        let judged = 4 * kept > rounds && kept < guessed && words > WORDS;
        let good = got == want && after > 0 && lost == 0 && judged;
        println!(
            "{} {case}: a head that often agrees with its model: {} of {} replies the model's own, {kept} of {guessed} guesses kept in {rounds} rounds, {after} of them after a trial of plain steps, {trials} trials, {lost} rows \
             the head lacked; {words} different tokens at least in a reply, drawn at a temperature of {drawn}{}",
            if good { "PASS" } else { "FAIL" },
            got.iter().zip(&want).filter(|(a, b)| a == b).count(),
            want.len(),
            if judged { "" } else { "; its guesses are not both kept and refused, or its replies go round in a few tokens: this judged nothing" }
        );
        Ok(!good as usize)
    });
    let _ = std::fs::remove_dir_all(&dir);
    r
}

fn held(case: &str, level: &str, tokens: usize, k: usize, dir: &Path) -> Result<()> {
    use crate::conv::Gen;
    let o = DynOpts { ctx: 1024, ..dyn_opts(level_layout(level)?) };
    let mut plain = load_dyn(case, dir, &o, level)?;
    let vocab = plain.desc().vocab as u32;
    let pool = plain.desc().rings.iter().map(|r| r.ratio.max(1)).max().unwrap_or(1);
    // (replies of four pools at least, to prompts that end at every place of one)
    let tokens = tokens.max(4 * pool + 3);
    let prompts: Vec<Vec<u32>> =
        (0..pool.max(4)).map(|u| (0..(2 * pool + 5 + u) as u32).map(|i| 3 + (i * 7919 + u as u32 * 104_729) % (vocab - 3)).collect()).collect();
    let greedy = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let want = prompts.iter().map(|p| plain.reply(p, &greedy, &mut |_| true).map(|r| r.0)).collect::<Result<Vec<_>>>()?;
    let kinds = drawing_requests(vocab as usize, &plain.desc().eos, &greedy)?;
    let draws: Vec<(&str, (Vec<u32>, Reply))> = prompts.iter().zip(kinds.iter().cycle()).map(|(p, (name, r))| (*name, (p.clone(), r.clone()))).collect();
    // (a short reply that comes while a long one is written and is gone long before its end)
    let visit = [(prompts[0].clone(), Reply { max_new: 3 * tokens, ..greedy.clone() }), (prompts[1].clone(), Reply { max_new: SHORT, ..greedy.clone() })];
    let long = plain.reply(&visit[0].0, &visit[0].1, &mut |_| true)?.0;
    // (the model with no head, through the scheduler: the draws, each request alone, and the reply visited)
    let mut s = sched(&mut plain, 2)?;
    let drawn = draws.iter().map(|d| Ok(replies_of(&mut s, std::slice::from_ref(&d.1), 0, 0)?.remove(0))).collect::<Result<Vec<_>>>()?;
    let visited = replies_of(&mut s, &visit, 9, 0)?;
    drop(s);
    drop(plain);

    let mut e = load_drafting_dyn(case, dir, &o, k)?;
    if !e.head_follows() {
        return err(format!("{case} at {level}: its draft head does not follow the scheduler's steps"));
    }
    // (what the head guesses after each token of a reply beside the model's plain steps, a row a pass: before the scheduler's room for it is made)
    let mut beside: HashMap<Vec<u32>, Vec<u32>> = HashMap::new();
    for (p, r) in prompts.iter().zip(&want).take(3) {
        e.reset()?;
        e.prefill(p)?;
        let mut read = p.clone();
        for &t in r {
            read.push(t);
            beside.insert(read.clone(), e.head_guesses(t, k)?);
            e.step_followed(t)?;
        }
    }
    let mut fails = 0;
    let mut say = |ok: bool, what: String| {
        fails += !ok as usize;
        println!("{} {case}: {what}", if ok { "PASS" } else { "FAIL" });
    };
    let mut s = sched(&mut e, 2)?.recording(true);
    s.heads_most(Some(k));
    let same = |got: &[Vec<u32>], want: &[Vec<u32>]| got.iter().zip(want).filter(|(a, b)| a == b).count();
    let one = |s: &mut Sched<&mut dyn ModelStep>, p: &[u32], r: &Reply| -> Result<Vec<u32>> { Ok(replies_of(s, &[(p.to_vec(), r.clone())], 0, 0)?.remove(0)) };
    let all = |s: &mut Sched<&mut dyn ModelStep>, r: &Reply| prompts.iter().map(|p| one(s, p, r)).collect::<Result<Vec<_>>>();
    // (each reply alone, guessed by the head)
    let got = all(&mut s, &greedy)?;
    let [rounds, guessed, kept] = s.stats.drafts;
    say(
        got == want,
        format!(
            "replies guessed by its draft head: {} of {} the model's own, {kept} of {guessed} guesses kept in {rounds} rounds",
            same(&got, &want),
            want.len()
        ),
    );
    // (its guesses against those beside plain steps, all of them: a random model's head guesses little that is kept, so that it reads a row a pass here as there)
    let (mut of, mut like) = (0, 0);
    for (read, toks) in s.guessed.take().unwrap_or_default() {
        if let Some(b) = beside.get(&read) {
            (of, like) = (of + 1, like + b.starts_with(&toks) as usize);
        }
    }
    say(of > 0 && like == of, format!("its head's guesses: {like} of {of} those it makes beside the model's plain steps"));
    // (guessed from the replies, one token in five another: rounds that keep all of their guesses, some and none, some refused at a pool's last position with more pools to come)
    let before = s.stats.drafts;
    s.knowing(prompts.iter().zip(&want).map(|(p, r)| p.iter().chain(r).copied().collect()).collect());
    let got = all(&mut s, &greedy)?;
    s.knowing(Vec::new());
    let (guessed, kept) = (s.stats.drafts[1] - before[1], s.stats.drafts[2] - before[2]);
    let ends: usize = prompts.iter().zip(&want).map(|(p, r)| refused_at_a_pools_end(&[&p[..], &r[..]].concat(), p.len(), k, pool)).sum();
    say(
        got == want && kept > 0 && kept < guessed && ends > 0,
        format!(
            "replies guessed from themselves, one token in five another: {} of {} the model's own, {kept} of {guessed} guesses kept, {ends} refused at the last place of a pool of {pool}",
            same(&got, &want),
            want.len()
        ),
    );
    // (requests that draw: the same seeds, the same tokens, with the head's own guesses and with most of them right)
    for told in [false, true] {
        let before = s.stats.drafts;
        if told {
            s.knowing(draws.iter().zip(&drawn).map(|(d, r)| d.1 .0.iter().chain(r).copied().collect()).collect());
        }
        let got = draws.iter().map(|d| Ok(replies_of(&mut s, std::slice::from_ref(&d.1), 0, 0)?.remove(0))).collect::<Result<Vec<_>>>()?;
        s.knowing(Vec::new());
        let apart: Vec<&str> = draws.iter().zip(got.iter().zip(&drawn)).filter(|(_, (a, b))| a != b).map(|(d, _)| d.0).collect();
        let likeliest = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        let (guessed, kept) = (s.stats.drafts[1] - before[1], s.stats.drafts[2] - before[2]);
        say(
            apart.is_empty() && likeliest == 0 && guessed > 0 && (kept > 0 || !told),
            format!(
                "requests that draw: {} of {} replies those of the same seeds, {kept} of {guessed} guesses kept; apart: {apart:?}",
                draws.len() - apart.len(),
                draws.len()
            ),
        );
    }
    // (another sequence comes and goes: nothing is guessed while it runs, and the reply goes on guessed after it. A prompt read beside a row that decodes takes the products of both together, whose last
    // bits may be others than the row's own: a reply that parts there is counted, beside those of the model with no head, which part the same way)
    let own = [long.clone(), want[1][..SHORT].to_vec()];
    for told in [false, true] {
        let before = s.stats.drafts;
        s.guessed = Some(Vec::new());
        if told {
            s.knowing(vec![visit[0].0.iter().chain(&long).copied().collect()]);
        }
        let got = replies_of(&mut s, &visit, 9, 0)?;
        s.knowing(Vec::new());
        let lens: Vec<usize> =
            s.guessed.take().unwrap_or_default().iter().filter(|g| g.0.starts_with(&visit[0].0)).map(|g| g.0.len() - visit[0].0.len()).collect();
        let gap = lens.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let after = lens.last().is_some_and(|&l| l > 2 * tokens);
        let (guessed, kept) = (s.stats.drafts[1] - before[1], s.stats.drafts[2] - before[2]);
        say(
            after && gap >= SHORT,
            format!(
                "a reply of {} tokens while one of {SHORT} comes and goes: {} of 2 the model's own ({} with no head; counted), {kept} of {guessed} guesses kept, {gap} tokens with no guess between two",
                3 * tokens,
                same(&got, &own),
                same(&visited, &own)
            ),
        );
    }
    // (as many guesses as pay, with the plain steps timed between: the head reads their rows after them)
    s.heads_most(None);
    let got = all(&mut s, &greedy)?;
    let told = one(&mut s, &visit[0].0, &visit[0].1)?;
    let (trials, lost) = (s.stats.trials, s.stats.follow_lost);
    say(
        got == want && told == long && trials > 0 && lost == 0,
        format!(
            "as many guesses as pay: {} of {} replies the model's own, {trials} trials, {lost} rows the head lacked",
            same(&got, &want) + (told == long) as usize,
            want.len() + 1
        ),
    );
    let learnt = s.heads_learnt(1);
    drop(s);
    println!("  {case}: {learnt}");
    // (two at once from their first step to their last: no guess, no plain steps timed for one, and the steps of the same requests that ask for no guesses, bit for bit)
    let mut two = Vec::new();
    for no_draft in [true, false] {
        let mut s = sched(&mut e, 2)?;
        s.heads_most(None);
        let ask = Reply { params: crate::sampler::Params { no_draft, ..greedy.params.clone() }, ..greedy.clone() };
        let both: Vec<(Vec<u32>, Reply)> = prompts[..2].iter().map(|p| (p.clone(), ask.clone())).collect();
        two.push((replies_of(&mut s, &both, 0, 0)?, s.stats.drafts[0], s.stats.trials));
    }
    let (rounds, trials) = (two[1].1, two[1].2);
    say(
        two[0] == two[1] && (rounds, trials) == (0, 0),
        format!(
            "two at once: {} of 2 replies those that ask for no guesses, {rounds} rounds with guesses and {trials} trials of plain steps",
            same(&two[1].0, &two[0].0)
        ),
    );
    fails += cut_to_an_older_pass(case, &mut e, &prompts[1], &want[1], k)?;
    // (the visit once more, against an engine that writes its states at every step, GLYD_ENGINE_HELD=0: the rows the long reply holds while the other runs are in its states before its next guesses are
    // checked, and the steps are the same ones, bit for bit)
    let (got, [guessed, kept], again) = with_a_visit(&mut e, &visit, &long, k)?;
    let how = std::env::var("GLYD_ENGINE_HELD").ok();
    std::env::set_var("GLYD_ENGINE_HELD", "0");
    let every = load_drafting_dyn(case, dir, &o, k).and_then(|mut e| with_a_visit(&mut e, &visit, &long, k));
    match how {
        Some(h) => std::env::set_var("GLYD_ENGINE_HELD", h),
        None => std::env::remove_var("GLYD_ENGINE_HELD"),
    }
    let every = every?;
    let good = got == every.0 && again > 0 && every.2 == 0 && kept > 0 && kept < guessed;
    fails += !good as usize;
    println!(
        "{} {case}: guessed for alone, beside another with rows held, and alone again: {} of 4 replies those of an engine that writes its states at every step ({}); {again} held rows run again, {kept} of \
         {guessed} guesses kept",
        if good { "PASS" } else { "FAIL" },
        got.iter().flatten().zip(every.0.iter().flatten()).filter(|(a, b)| a == b).count(),
        e.holds().1
    );
    fails += read_later(case, &mut e, &prompts[1], k)?;
    fails += as_many_as_pay(case, &mut e, &prompts[..1], 0, [true; 2])?;
    drop(e);
    // (to the last places of a short context and past its end)
    let short = DynOpts { ctx: 96, chunk: 64, ..o };
    fails += guessed_to_the_end(case, &mut load_drafting_dyn(case, dir, &short, k)?, 1, Some(k), [true; 2])?;
    fails += head_is_counted(case, dir, &o)? + head_comes_back(case, dir, &o)? + head_is_named(case, level, dir, &o, k)?;
    fails += agreed(case, level, k)?;
    match fails {
        0 => {
            println!("PASS usercheck {case} --draft: its head follows the sequence that runs alone");
            Ok(())
        }
        n => Err(Error(format!("usercheck {case} --draft: {n} parts failed"))),
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The refused guesses at a pool's last position are counted where another pool ends after them, and not where the reply ends before one does.
    #[test]
    fn the_guesses_refused_at_a_pools_end_are_counted() {
        let text: Vec<u32> = (0..40).collect();
        // (`draft::known` says another token at 4, 9, 14 and on: with three guesses a round some of them, or guesses after one of them, stand at 7, 15, 23)
        let n = refused_at_a_pools_end(&text, 9, 3, 8);
        assert!(n > 0, "{n}");
        assert_eq!(refused_at_a_pools_end(&text[..12], 9, 3, 8), 0);
    }
}
