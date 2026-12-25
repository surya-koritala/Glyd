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

/// The drafting model in `dir` run for sixteen users and then for four by one scheduler, with given times (`Sched::heads_priced`), for on so small a model no guess is worth its row: a step of up to
/// sixteen rows takes one time and a larger one ten, and the head's part a fifth of the sixteen users' step. So a guess never pays for sixteen, whose rounds with the head fall behind plain ones until
/// it is left, and pays for four, for whom it has to guess again. And once more with ten times the time from the fifth row on, by which it pays for neither: then none may ride for the four, or the
/// count would say nothing. What the choice does is checked here, not the replies. How many failed.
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
    let mut fails = 0;
    for (pays, most) in [(true, MANY), (false, FEW)] {
        let Some((slots, step)) = e.as_step(MANY)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = Sched::new(step, slots).keeping(false);
        s.heads_most(None);
        let step = |rows: usize| if rows <= most { 1e6 } else { 1e7 };
        s.heads_priced(step, step(MANY) / 5.0);
        replies_of(&mut s, &asks(MANY), 0, 1)?;
        let (left, few, many) = (!s.heads_on(MANY), s.heads_on(FEW), s.stats.drafts[1]);
        replies_of(&mut s, &asks(FEW), 0, 2)?;
        let guessed = s.stats.drafts[1] - many;
        let good = left && few && (guessed > 0) == pays;
        fails += !good as usize;
        println!(
            "{} {case}: a draft head that {MANY} users' steps left ({}) guesses {guessed} tokens for the {FEW} that come after them, where a guess {} for so few{}",
            if good { "PASS" } else { "FAIL" },
            if left { "it was" } else { "it was not" },
            if pays { "pays" } else { "does not pay" },
            if few { "" } else { "; it was left for them too" }
        );
    }
    Ok(fails)
}
