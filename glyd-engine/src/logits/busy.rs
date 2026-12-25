//! `usercheck CASE --draft K`, a server that was busy: a draft head that steps of many users left is there again for the few that come after them (`HeadWorth`: it is left at a number of users and at
//! more of them, and kept below it).
use super::guesses::replies_of;
use super::{load_drafting_dyn, DynOpts};
use crate::ffi::{err, Result};
use crate::sched::{Reply, Sched};
use std::path::Path;

/// The users that come first, and those that come once their replies have ended.
const MANY: usize = 16;
const FEW: usize = 4;

/// The drafting model in `dir` run by one scheduler for four users, then for sixteen, then for four again, with given times (`Sched::heads_priced`), for on so small a model no guess is worth its row:
/// a step of up to sixteen rows takes one time and a larger one ten, and the head's part a fifth of the sixteen users' step and next to nothing of the four's (how many of a random
/// model's guesses are kept goes by the model and by the GPU's own last digits). So a guess pays for four and never for sixteen, whose rounds with the head fall behind plain ones until it is left: the
/// first four are guessed for, and the last four have to be again. The same with the sixteen first. And once more with ten times the time from the fifth row on, and ten times that from the seventeenth, by
/// which it pays for neither, however many are kept: then none may ride for the last four, or the count would say nothing. What the choice does is checked here, not the replies. How many failed.
/// GLYD_ENGINE_BUSY_FAULT=free plants a step whose rows cost nothing: a guess pays for the last four of the third run too, whose line has to fail. The other two hold as they do without it.
pub(super) fn left_by_many_and_back_for_few(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    use crate::conv::Gen;
    let k = crate::plan::HEAD_GUESSES;
    let mut e = load_drafting_dyn(case, dir, &DynOpts { ctx: 512, ..*o }, k)?;
    let vocab = e.desc().vocab as u32;
    let params = crate::sampler::Params { temperature: 0.0, ..Default::default() };
    let like = Reply { params, max_new: 200, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
    let asks = |users: usize| -> Vec<(Vec<u32>, Reply)> {
        (0..users as u32).map(|u| ((0..9 + u).map(|i| 3 + (i * 7919 + u * 104_729) % (vocab - 3)).collect(), like.clone())).collect()
    };
    if e.serve_rows(MANY)?.is_none_or(|n| n < MANY) {
        return err(format!("{case}: no scheduler's step for {MANY} sequences beside its draft head"));
    }
    let free = crate::tune!("GLYD_ENGINE_BUSY_FAULT").as_deref() == Some("free");
    let mut fails = 0;
    // (the rows past each of which a step takes ten times as long. Without the second the sixteen users' guesses cost no time in the last run, and a head that has a row for each of them and keeps many, as a
    // random Gemma does, is right not to be left)
    for (pays, limits, first) in [(true, &[MANY][..], FEW), (true, &[MANY][..], 0), (false, &[FEW, MANY][..], 0)] {
        let Some((slots, step)) = e.as_step(MANY)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = Sched::new(step, slots).keeping(false);
        s.heads_most(None);
        s.heads_by_place();
        s.heads_alone();
        let step = |rows: usize| limits.iter().filter(|&&l| rows > l && !free).fold(1e6, |time, _| 10.0 * time);
        s.heads_priced(step, |users| if users > FEW { 0.2 } else { 0.001 });
        let mut guessed = [0; 2];
        if first > 0 {
            replies_of(&mut s, &asks(first), 0, 1)?;
            guessed[0] = s.stats.drafts[1];
            println!("  {case}: {FEW} users with a draft head whose guess pays: {:?}", s.stats.drafts);
        }
        replies_of(&mut s, &asks(MANY), 0, 2)?;
        let (left, few, before) = (!s.heads_on(MANY), s.heads_on(FEW), s.stats.drafts[1]);
        replies_of(&mut s, &asks(FEW), 0, 3)?;
        guessed[1] = s.stats.drafts[1] - before;
        let good = left && few && (guessed[1] > 0) == pays && (guessed[0] > 0) == (first > 0);
        fails += !good as usize;
        println!(
            "{} {case}: a draft head that {MANY} users' steps left ({}{}) guesses {} tokens for the {FEW} that come after them, where a guess {} for so few{}",
            if good { "PASS" } else { "FAIL" },
            if left { "it was" } else { "it was not" },
            if first > 0 { format!("; {} guesses for {first} users before them", guessed[0]) } else { String::new() },
            guessed[1],
            if pays { "pays" } else { "does not pay" },
            if few { "" } else { "; it was left for them too" }
        );
    }
    Ok(fails)
}
