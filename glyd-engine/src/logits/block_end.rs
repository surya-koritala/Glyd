//! `usercheck CASE --draft K` at the end of the longest context the model takes: a reply made with guesses goes on to the last place, whose row a round of guesses runs too (`Dyn::stage_rows`). And of a
//! head that guesses in blocks: a block's rows stand at places past the tokens a reply has, and there are none past the end of the context, of the tables of blocks and of the rotary tables
//! (`Dyn::block_fits`).
use super::guesses::replies_of;
use super::{load_drafting_dyn, DynOpts};
use crate::dynamic::Dyn;
use crate::ffi::{err, Error, Result};
use crate::sched::{Reply, Sched};
use std::path::Path;

/// The longest context the case's model takes here, which is also the one it is loaded for.
const LONGEST: usize = 96;
/// The tokens each reply has room for: more than two blocks.
const ROOM: usize = 40;

/// The model in `dir`, its config made to say that it takes `LONGEST` tokens and no more, with its draft head: one sequence alone in rounds of its own, whose replies fill the context to its last
/// place. They are those with no guesses, token for token where a row has the bits of its own pass (`exact`: of one alone, of all at once), the furthest round's rows end at the context's last
/// place, and rows asked for one place past it are refused.
///
/// Of a head that guesses in blocks also a server's scheduler of `users` (one where the drafter does not follow several; the other heads' is `guesses::guessed_to_the_end`), and the furthest block of
/// each run ends at the context's last place: none ran past it, and none was left out that fits. (Room is asked for a whole block, also where a server's step has it run the rows of the `k` guesses asked
/// of it alone, `Dyn::block_rows`: the furthest then ends as many rows before the last place as it was cut by.) Then the same with blocks asked for past the end (`Dyn::furthest_block`), which has to end in the
/// refusal's words: a run without the rule does not pass.
///
/// Of a block draft model the server's steps are run once more with the blocks queued behind them, on any GPU (`Dyn::queue_blocks`): the host does not know yet which of a step's rows are kept, so the furthest block is
/// counted from behind all of them, and has to end where it does when the step was read first. How many failed.
pub(super) fn to_the_last_place(case: &str, level: &str, dir: &Path, o: &DynOpts, (users, k): (usize, usize), exact: [bool; 2]) -> Result<usize> {
    let file = dir.join("config.json");
    let whole = std::fs::read(&file).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    let longest = crate::runtime::config::ModelConfig::load(dir)?.shared.max_position_embeddings;
    let mut config = serde_json::from_slice(&whole).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    if longest.is_none_or(|n| shorten(&mut config, n) == 0) {
        return err(format!("{case}: its config says no longest context"));
    }
    std::fs::write(&file, config.to_string()).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    let o = DynOpts { ctx: LONGEST, ..*o };
    let r = held(case, level, dir, &o, (users, k), exact, false).and_then(|fails| {
        if !super::BLOCK_CASES.contains(&case) {
            return Ok(fails);
        }
        crate::dynamic::BEHIND_ANYWHERE.set(true);
        let queued = held(case, level, dir, &o, (users, k), exact, true);
        crate::dynamic::BEHIND_ANYWHERE.set(false);
        queued.map(|n| fails + n)
    });
    std::fs::write(&file, whole).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    r
}

/// Every longest context of `n` tokens in the config `v` made `LONGEST`; how many there were.
fn shorten(v: &mut serde_json::Value, n: usize) -> usize {
    match v {
        serde_json::Value::Object(m) => m
            .iter_mut()
            .map(|(key, x)| match key == "max_position_embeddings" && x.as_u64() == Some(n as u64) {
                true => {
                    *x = LONGEST.into();
                    1
                }
                false => shorten(x, n),
            })
            .sum(),
        serde_json::Value::Array(a) => a.iter_mut().map(|x| shorten(x, n)).sum(),
        _ => 0,
    }
}

/// The scores a reply's tokens `told` were chosen from, made again as the steps of the engine `e` with no guesses make them: the last row of the prompt's pass, then a row a step.
fn by_steps(e: &mut Dyn, prompt: &[u32], told: &[u32]) -> Result<Vec<Vec<f32>>> {
    e.reset()?;
    e.prefill(prompt)?;
    let mut rows = vec![e.logits()?];
    for &t in told.iter().take(told.len().saturating_sub(1)) {
        e.step(t)?;
        rows.push(e.logits()?);
    }
    Ok(rows)
}

/// The first `n` tokens of a reply in rounds of guesses of the engine `e` and the scores each was chosen from: the last row of the prompt's pass, then the rows of each round that were kept.
fn by_rounds(e: &mut Dyn, prompt: &[u32], n: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    e.reset()?;
    let first = e.prefill(prompt)?.token;
    let (mut told, mut rows) = (vec![first], vec![e.logits()?]);
    while told.len() < n {
        let out = e.spec_round(told[told.len() - 1], None)?;
        let scores = e.head_out(out.len(), true)?.1;
        rows.extend(scores.chunks(scores.len() / out.len()).map(<[f32]>::to_vec));
        told.extend(out);
    }
    told.truncate(n);
    rows.truncate(n);
    Ok((told, rows))
}

/// The two best tokens of a row and their scores, in words.
fn two_best(row: &[f32]) -> String {
    let best = |but: Option<usize>| (0..row.len()).filter(|&i| Some(i) != but).reduce(|a, b| if row[b] > row[a] { b } else { a }).unwrap_or(0);
    let first = best(None);
    let next = best(Some(first));
    format!("{first} at {:.6} and {next} at {:.6}", row[first], row[next])
}

/// The furthest any score of the row `a` is from the one of `b`.
fn furthest(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// The place where the reply `got` is no longer `want`.
fn parts_at(want: &[u32], got: &[u32]) -> Option<usize> {
    (0..want.len().max(got.len())).find(|&i| want.get(i) != got.get(i))
}

/// Of replies one alone, those with no guesses `want` and those in rounds `got`: how far the scores of the rounds' rows are from the steps' of the engine `plain`, and of each reply that parts, where, by
/// which scores, and how far they were at every token up to there. A near tie parts two replies by the last bits of a row alone: whether the rows have the same bits is told by those distances, 0 where they do.
fn rows_apart(case: &str, plain: &mut Dyn, e: &mut Dyn, prompts: &[&[u32]], want: &[Vec<u32>], got: &[Vec<u32>]) -> Result<()> {
    let (mut rows, mut others, mut most) = (0, 0, 0f32);
    let mut parted = Vec::new();
    for (i, ((p, a), b)) in prompts.iter().zip(want).zip(got).enumerate() {
        let at = parts_at(a, b);
        // (the rows of the tokens after that one are of other tokens before them)
        let n = at.map_or(a.len(), |at| at + 1).min(a.len());
        let steps = by_steps(plain, p, &a[..n])?;
        let (told, rounds) = by_rounds(e, p, n)?;
        if told[..] != b[..n] {
            return err(format!("{case}: reply {i} made again in rounds of its own is another one from token {:?} on", parts_at(&b[..n], &told)));
        }
        let far: Vec<f32> = steps.iter().zip(&rounds).map(|(x, y)| furthest(x, y)).collect();
        rows += far.len();
        others += far.iter().filter(|&&x| x > 0.0).count();
        most = far.iter().copied().fold(most, f32::max);
        if let Some(at) = at {
            parted.push(format!(
                "    reply {i} parts at its token {at}, {:?} with no guesses and {:?} with them; the two best there {} with none, {} with them; the furthest score of each token up to there {far:?} apart",
                a.get(at),
                b.get(at),
                two_best(&steps[n - 1]),
                two_best(&rounds[n - 1])
            ));
        }
    }
    println!("  {case}: the rows of those rounds against a step's each: {others} of {rows} of another value, the furthest score {most} apart");
    parted.iter().for_each(|x| println!("{x}"));
    Ok(())
}

/// `to_the_last_place` of one engine, or its part in a server's steps alone, with the blocks queued `behind` them.
fn held(case: &str, level: &str, dir: &Path, o: &DynOpts, (users, k): (usize, usize), exact: [bool; 2], behind: bool) -> Result<usize> {
    use crate::conv::Gen;
    let mut e = load_drafting_dyn(case, dir, o, k)?;
    let vocab = e.desc().vocab as u32;
    if (e.desc().max_pos, crate::sched::ModelStep::window(&e)) != (LONGEST, LONGEST) {
        return err(format!(
            "{case}: a model of {} tokens at most in a context of {}, not both {LONGEST}",
            e.desc().max_pos,
            crate::sched::ModelStep::window(&e)
        ));
    }
    let asks = |users: usize, no_draft: bool| -> Vec<(Vec<u32>, Reply)> {
        let like = |max_new: usize| Reply {
            params: crate::sampler::Params { temperature: 0.0, no_draft, ..Default::default() },
            max_new,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        // (each reply's last token is the one after the context's last place)
        let prompt = |u: usize| (0..(LONGEST - ROOM + u % 3) as u32).map(|i| 3 + (i * 7919 + u as u32 * 104_729) % (vocab - 3)).collect::<Vec<u32>>();
        (0..users).map(|u| (prompt(u), like(LONGEST + 1 - prompt(u).len()))).collect()
    };
    let mut fails = 0;
    let mut said = |how: &str, same: usize, of: usize, ends: &[(&str, usize)], due: usize, exact: bool| {
        let word = match (ends.iter().all(|x| x.1 == due), same == of) {
            (true, true) => "PASS",
            (true, false) if !exact => "COUNTED",
            _ => "FAIL",
        };
        fails += (word == "FAIL") as usize;
        let ends: Vec<String> = ends.iter().map(|(what, at)| format!("the furthest {what} ends at {at}")).collect();
        println!(
            "{word} {case}: {how} to the last place of a context of {LONGEST}, the longest the model takes: {same} of {of} replies those with no guesses, {}, where {due} is due",
            ends.join(", ")
        );
    };
    // one sequence alone, in rounds of its own (a model that takes none has a block draft model beside a server's steps alone: `dynamic::takes_rounds`)
    let rounds = !behind && crate::dynamic::takes_rounds(e.desc());
    let alone = asks(if rounds { 3 } else { 0 }, true);
    // (an engine that drafts drafts every reply made so: the model's own come of one without its drafter. Beside a head that goes on from every row's state a prompt's pass runs all its rows to the end, so
    // there too: else its last row is made by the kernels of a few rows, whose last bits are others, and at a near tie the first token is another one)
    let mut own = if rounds { Some(super::load_dyn(case, dir, o, level)?) } else { None };
    if let Some(p) = own.as_mut().filter(|_| !e.reads_few()) {
        p.few.way.set(crate::dynamic::read_rows::Way::Whole);
    }
    let replies = |e: &mut Dyn, asks: &[(Vec<u32>, Reply)]| asks.iter().map(|(p, r)| e.reply(p, r, &mut |_| true).map(|x| x.0)).collect::<Result<Vec<_>>>();
    let plain = own.as_mut().map_or(Ok(Vec::new()), |p| replies(p, &alone))?;
    let blocks = e.guesses_by_blocks();
    e.furthest_block(false);
    e.furthest_round();
    let drafted = if rounds { replies(&mut e, &asks(3, false))? } else { Vec::new() };
    let same = drafted.iter().zip(&plain).filter(|(a, b)| a == b).count();
    let ends = [("round's row", e.furthest_round()), ("block", e.furthest_block(blocks && rounds))];
    let mut refused = true;
    let mut past_the_end = Vec::new();
    if rounds {
        said("one alone in rounds of its own,", same, 3, &ends[..1 + blocks as usize], LONGEST, exact[0]);
        if let Some(mut p) = own.take() {
            // (the same rounds again, where no block is asked for past the end)
            e.furthest_block(false);
            rows_apart(case, &mut p, &mut e, &alone.iter().map(|x| &x.0[..]).collect::<Vec<_>>(), &plain, &drafted)?;
            e.furthest_block(blocks);
        }
        // (the other side of the same rule: the sequence that holds the last reply)
        let past = e.verify_rows(&[3, 4], LONGEST - 1, &mut Vec::new(), 1).map_or_else(|e| e.to_string(), |()| "no error".into());
        refused = past.contains("a chunk holds");
        println!("{} {case}: two rows from the context's last place on are refused: {past}", if refused { "PASS" } else { "FAIL" });
        if !blocks {
            return Ok(fails + !refused as usize);
        }
        let (p, r) = asks(1, false).remove(0);
        past_the_end.push(("one alone", e.reply(&p, &r, &mut |_| true).map(|x| x.0.len())));
    }
    e.furthest_block(false);
    // a server's steps
    let users = if e.head_follows() { users } else { 1 };
    let cut = e.block_rows(k).filter(|_| e.head_follows()).map_or(0, |(whole, asked)| whole - asked);
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let mut s = Sched::new(step, slots).keeping(false);
    s.heads_most(Some(k));
    let want = replies_of(&mut s, &asks(users, true), 0, 1)?;
    let got = replies_of(&mut s, &asks(users, false), 0, 2)?;
    drop(s);
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    let how = format!("{users} at once in a server's steps,{}", if behind { " the blocks queued behind them," } else { "" });
    let strict = exact[(users > 1) as usize];
    said(&how, same, users, &[("block", e.furthest_block(true))], LONGEST - cut, strict);
    if strict && same < users {
        // (the scores by a row a step of the model alone)
        let mut p = super::load_dyn(case, dir, o, level)?;
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            let Some(at) = parts_at(a, b).filter(|&at| at < a.len()) else { continue };
            let row = by_steps(&mut p, &asks(users, true)[i].0, &a[..=at])?.pop().unwrap_or_default();
            println!(
                "    reply {i} parts at its token {at}, {} with no guesses and {:?} with them; the two best there {} by a step of its own",
                a[at],
                b.get(at),
                two_best(&row)
            );
        }
    }
    if behind {
        let [queued, _, again, early] = e.behind_counts();
        let ok = queued > 0 && (again, early) == (0, 0);
        fails += !ok as usize;
        println!(
            "{} {case}: to the last place the blocks were queued behind {queued} steps, {again} of them read again, {early} slots given on before they had run",
            if ok { "PASS" } else { "FAIL" }
        );
    }
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let mut s = Sched::new(step, slots).keeping(false);
    s.heads_most(Some(k));
    let past = replies_of(&mut s, &asks(users, false), 0, 3).map(|x| x.len());
    past_the_end.push(("a server's steps", past));
    for (how, r) in past_the_end {
        let words = r.map_or_else(|e| e.to_string(), |n| format!("no error, {n} made"));
        let ok = words.contains("where the context ends");
        fails += !ok as usize;
        println!("{} {case}: {how}, blocks asked for past the context's end too, are refused: {words}", if ok { "PASS" } else { "FAIL" });
    }
    Ok(fails + !refused as usize)
}
