//! The check that the room in which a wrong guess is taken back is one for the engine, made at the start: a part of `usercheck CASE --lookup`; and that the notes
//! kept beside recurrent states are the plan's: a part of `usercheck CASE --ctx plan`.

use super::guesses::replies_of;
use super::*;

/// `usercheck --lookup`'s part on memory: 16 requests one after another, each its own conversation, which the scheduler keeps, so that they go round the sequences; each reply is drafted
/// alone. The bytes the engine's buffers hold after the last are those after the first (`dev::held_now`): the room of a round of guesses is one for the engine, made at the start
/// (`Dyn::make_guess_room`). Fails too where the rounds ran in fewer than 2 of several sequences: then nothing is shown.
pub(super) fn one_room_for_guesses(case: &str, e: &mut Dyn, users: usize, like: &crate::sched::Reply) -> Result<bool> {
    use crate::conv::Gen;
    const REQUESTS: usize = 16;
    let vocab = e.desc().vocab as u32;
    let start = crate::dev::held_now().0;
    crate::dynamic::DRAFTED_ALONE.store(0, std::sync::atomic::Ordering::Relaxed);
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    // (no step launched ahead of the one before it: such a step has no guess in it, and a host that was slow for a moment had nearly all of them launched so, with too few rounds of guesses to show anything)
    let mut s = crate::sched::Sched::new(step, slots).keeping(true).overlapping(false);
    let mut held = Vec::new();
    for i in 0..REQUESTS as u32 {
        let part: Vec<u32> = (0..9).map(|k| 3 + (k * 6841 + (i + 1) * 15_485_863 % 104_723) % (vocab - 3)).collect();
        replies_of(&mut s, &[([&part[..], &part, &part, &part[..3]].concat(), like.clone())], 0, 0)?;
        held.push(crate::dev::held_now().0);
    }
    // (the conversations kept are let go: the next scheduler takes the slots empty)
    s.clear_cache()?;
    drop(s);
    let of = crate::dynamic::DRAFTED_ALONE.load(std::sync::atomic::Ordering::Relaxed).count_ones() as usize;
    let (first, last) = (held[0], held[REQUESTS - 1]);
    let ok = first == last && of >= users.min(2);
    println!(
        "{} {case}: {REQUESTS} requests one after another, drafted alone in {of} of {users} sequences: the engine's buffers held {start} bytes before them, {first} after the first and \
         {last} after the last",
        if ok { "PASS" } else { "FAIL" }
    );
    Ok(ok)
}

/// `usercheck --ctx plan`'s part on the notes kept beside recurrent states: the rings the step's sequences hold are the bytes `plan` counts for them (`LoadPlan::notes`), none where it counts none.
pub(super) fn notes_as_planned(e: &mut Dyn, plan: Option<&crate::plan::LoadPlan>, users: usize) -> Result<bool> {
    let Some(lp) = plan else { return Ok(true) };
    crate::conv::Gen::as_step(e, users)?;
    let (held, ok) = (e.notes_held(), e.notes_held() == lp.notes);
    println!("{} the plan counts {} bytes of notes, and the engine holds {held}: its states are {}", if ok { "PASS" } else { "FAIL" }, lp.notes, e.holds().1);
    Ok(ok)
}
