//! `usercheck CASE --draft K` of a head that guesses in blocks, at the end of the longest context the model takes: a block's rows stand at places past the tokens a reply has, and there are none past
//! the end of the context, of the tables of blocks and of the rotary tables (`Dyn::block_fits`).
use super::guesses::replies_of;
use super::{load_drafting_dyn, DynOpts};
use crate::ffi::{err, Error, Result};
use crate::sched::{Reply, Sched};
use std::path::Path;

/// The longest context the case's model takes here, which is also the one it is loaded for.
const LONGEST: usize = 96;
/// The tokens each reply has room for: more than two blocks.
const ROOM: usize = 40;

/// The model in `dir`, its config made to say that it takes `LONGEST` tokens and no more, with its block drafter: one sequence alone in rounds of its own, then a server's scheduler of `users` (one
/// where the drafter does not follow several), each of whose replies fills the context to its last place. The replies are those with no guesses, token for token where a row has the bits of its own
/// pass (`exact`: of one alone, of all at once), and the furthest block of each run ends at the context's last place: none ran past it, and none was left out that fits. Then the same with blocks
/// asked for past the end (`Dyn::furthest_block`), which has to end in the refusal's words: a run without the rule does not pass. How many failed.
pub(super) fn blocks_to_the_end(case: &str, level: &str, dir: &Path, o: &DynOpts, (users, k): (usize, usize), exact: [bool; 2]) -> Result<usize> {
    let file = dir.join("config.json");
    let whole = std::fs::read(&file).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    let longest = crate::runtime::config::ModelConfig::load(dir)?.shared.max_position_embeddings;
    let mut config = serde_json::from_slice(&whole).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    if longest.is_none_or(|n| shorten(&mut config, n) == 0) {
        return err(format!("{case}: its config says no longest context"));
    }
    std::fs::write(&file, config.to_string()).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    let r = held(case, level, dir, &DynOpts { ctx: LONGEST, ..*o }, (users, k), exact);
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

fn held(case: &str, level: &str, dir: &Path, o: &DynOpts, (users, k): (usize, usize), exact: [bool; 2]) -> Result<usize> {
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
    let mut said = |how: &str, same: usize, of: usize, far: usize, exact: bool| {
        let word = match (far == LONGEST, same == of) {
            (true, true) => "PASS",
            (true, false) if !exact => "COUNTED",
            _ => "FAIL",
        };
        fails += (word == "FAIL") as usize;
        println!("{word} {case}: {how} to the last place of a context of {LONGEST}, the longest the model takes: {same} of {of} replies those with no guesses, the furthest block ends at {far}");
    };
    // one sequence alone, in rounds of its own
    let alone = asks(3, true);
    let mut same = 0;
    let plain = {
        // (an engine that drafts drafts every reply made so: the model's own come of one without its drafter)
        let mut p = super::load_dyn(case, dir, o, level)?;
        alone.iter().map(|(p1, r)| p.reply(p1, r, &mut |_| true).map(|x| x.0)).collect::<Result<Vec<_>>>()?
    };
    e.furthest_block(false);
    for ((p, r), want) in asks(3, false).iter().zip(&plain) {
        same += (e.reply(p, r, &mut |_| true)?.0 == *want) as usize;
    }
    said("one alone in rounds of its own,", same, 3, e.furthest_block(true), exact[0]);
    let (p, r) = asks(1, false).remove(0);
    let alone_past = e.reply(&p, &r, &mut |_| true).map(|x| x.0.len());
    e.furthest_block(false);
    // a server's steps
    let users = if e.head_follows() { users } else { 1 };
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let mut s = Sched::new(step, slots).keeping(false);
    s.heads_most(Some(k));
    let want = replies_of(&mut s, &asks(users, true), 0, 1)?;
    let got = replies_of(&mut s, &asks(users, false), 0, 2)?;
    drop(s);
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    said(&format!("{users} at once in a server's steps,"), same, users, e.furthest_block(true), exact[(users > 1) as usize]);
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let mut s = Sched::new(step, slots).keeping(false);
    s.heads_most(Some(k));
    let past = replies_of(&mut s, &asks(users, false), 0, 3).map(|x| x.len());
    for (how, r) in [("one alone", alone_past), ("a server's steps", past)] {
        let words = r.map_or_else(|e| e.to_string(), |n| format!("no error, {n} made"));
        let ok = words.contains("where the context ends");
        fails += !ok as usize;
        println!("{} {case}: {how}, blocks asked for past the context's end too, are refused: {words}", if ok { "PASS" } else { "FAIL" });
    }
    Ok(fails)
}
