//! `usercheck CASE --draft K` at the end of the longest context the model takes: a reply made with guesses goes on to the last place, whose row a round of guesses runs too (`Dyn::stage_rows`). And of a
//! head that guesses in blocks: a block's rows stand at places past the tokens a reply has, and there are none past the end of the context, of the tables of blocks and of the rotary tables
//! (`Dyn::block_fits`).
use super::guesses::replies_of;
use super::{load_drafting_dyn, DynOpts};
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
    let mut same = 0;
    let plain = match rounds {
        false => Vec::new(),
        true => {
            // (an engine that drafts drafts every reply made so: the model's own come of one without its drafter)
            let mut p = super::load_dyn(case, dir, o, level)?;
            alone.iter().map(|(p1, r)| p.reply(p1, r, &mut |_| true).map(|x| x.0)).collect::<Result<Vec<_>>>()?
        }
    };
    let blocks = e.guesses_by_blocks();
    e.furthest_block(false);
    e.furthest_round();
    for ((p, r), want) in asks(3, false).iter().zip(&plain) {
        same += (e.reply(p, r, &mut |_| true)?.0 == *want) as usize;
    }
    let ends = [("round's row", e.furthest_round()), ("block", e.furthest_block(blocks && rounds))];
    let mut refused = true;
    let mut past_the_end = Vec::new();
    if rounds {
        said("one alone in rounds of its own,", same, 3, &ends[..1 + blocks as usize], LONGEST, exact[0]);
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
    said(&how, same, users, &[("block", e.furthest_block(true))], LONGEST - cut, exact[(users > 1) as usize]);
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
