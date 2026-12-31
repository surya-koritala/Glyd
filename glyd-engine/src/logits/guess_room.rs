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

/// `usercheck CASE --lookup --users 1`'s part on a model that is guessed ahead in the steps alone (`dynamic::guessed_in_steps_alone`): the plan of a server of one user, on an engine held to its bytes and
/// made ready twice as a server's is. The states after the guesses have the room the plan counts for them, in notes or in places; the replies are those with no guess, token for token, some guesses
/// kept and some not. Planted: the plan's bytes without that room, one whole context and no more, where nothing may be guessed and the start says why.
pub(super) fn one_user_as_planned(case: &str, level: &str) -> Result<usize> {
    use crate::conv::Gen;
    use crate::draft::Drafted;
    let (lp, gpu) = planned_with(case, level, 1, &[])?;
    let mut fails = 0;
    for planted in [false, true] {
        let o = DynOpts { ctx: lp.context, chunk: lp.chunk, part: 0, graph: true, device: gpu, layout: Some(lp.layout) };
        let mut e = random_dyn_with(case, level, "oneuser", &o)?.0;
        e.set_lookup(Some(crate::draft::PromptLookup { min: 1, max: 32 })).map_err(Error)?;
        e.take_plan(1, if planted { lp.kv - lp.places - lp.notes } else { lp.kv });
        e.as_step(1)?;
        let vocab = e.desc().vocab as u32;
        let Some((slots, step)) = e.as_step(1)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = crate::sched::Sched::new(step, slots).keeping(false);
        let ask = |no_draft: bool| crate::sched::Reply {
            params: crate::sampler::Params { temperature: 0.0, no_draft, ..Default::default() },
            max_new: 200,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        let mut same = 0;
        for u in 0..4u32 {
            let part: Vec<u32> = (0..9).map(|k| 3 + (k * 7919 + u * 104_729) % (vocab - 3)).collect();
            let prompt = [&part[..], &part, &part, &part[..3]].concat();
            let plain = replies_of(&mut s, &[(prompt.clone(), ask(true))], 0, 0)?;
            // (by its own text, then from the reply with one token in five another: guesses kept and not on every model, which a random one's own text seldom gives)
            let own = replies_of(&mut s, &[(prompt.clone(), ask(false))], 0, 0)?;
            s.knowing(vec![prompt.iter().chain(&plain[0]).copied().collect()]);
            let told = replies_of(&mut s, &[(prompt, ask(false))], 0, 0)?;
            s.knowing(Vec::new());
            same += (own == plain && told == plain) as usize;
        }
        let [rounds, guessed, kept] = s.stats.drafts;
        drop(s);
        let (notes, (places, n)) = (e.notes_held(), e.places_held());
        let ok = same == 4
            && match planted {
                false => notes + places > 0 && (notes, places) == (lp.notes, lp.places) && 0 < kept && kept < guessed && e.drafted() == Drafted::Every,
                true => notes + places == 0 && rounds == 0 && matches!(e.drafted(), Drafted::Never(_)),
            };
        fails += !ok as usize;
        println!(
            "{} {case}: one user at the plan's bytes{}: {n} places of {places} bytes and {notes} bytes of notes for the states after its guesses, where the plan counts {} and {}; {same} of 4 replies those \
             with no guess, {kept} of {guessed} guesses kept in {rounds} rounds; {}",
            if ok { "PASS" } else { "FAIL" },
            if planted { " without that room" } else { "" },
            lp.places,
            lp.notes,
            e.drafted().line("by prompt lookup", crate::dynamic::VERIFY_ROWS - 1)
        );
    }
    Ok(fails)
}
