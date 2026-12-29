//! Why a reply made beside others is not the one made alone, where a check finds one: the place, the two words, their scores in both runs, and whether the rows there part by rounding alone.

use super::*;
use crate::conv::Gen;

/// The replies of `got` that are not those of `want`, and the first token where each parts.
fn parting(want: &[Vec<u32>], got: &[Vec<u32>]) -> Vec<(usize, usize)> {
    let at = |w: &[u32], g: &[u32]| w.iter().zip(g).take_while(|(a, b)| a == b).count();
    want.iter().zip(got).enumerate().filter(|(_, (w, g))| w != g).map(|(u, (w, g))| (u, at(w, g))).collect()
}

/// The replies `got`, asked at once, that are not `want`, the same prompts' alone: each one judged at the first token where it parts, up to which both runs read the same tokens. The prompts are run
/// again with no guess, at once and alone, and the row that token was chosen from is held as rows beside others are (`Judge`): within the kind's bound, or past it with a near tie of a router or an
/// indexer shown to have been taken the other way. A reply that parts with guesses and not without them has no row to read (a round of guesses gives its words alone): its word is held to be within
/// `CLEAR_LEAD` of the best one's score in the row alone. A line each, headed `head` where the reply fails. How many fail.
pub(super) fn parted_replies(
    e: &mut Dyn,
    routers: Option<&Routers>,
    prompts: &[Vec<u32>],
    reply: &crate::sched::Reply,
    want: &[Vec<u32>],
    got: &[Vec<u32>],
    head: &str,
) -> Result<usize> {
    let apart = parting(want, got);
    if apart.is_empty() {
        return Ok(0);
    }
    let plain = crate::sched::Reply { params: crate::sampler::Params { no_draft: true, ..reply.params.clone() }, ..reply.clone() };
    let mut run = |ps: &[Vec<u32>]| -> Result<Vec<Served>> {
        let Some((k, step)) = e.as_step(prompts.len())? else { return err("no scheduler's step") };
        Ok(served_at_once(step, k, ps, &plain, true, false, None)?.0)
    };
    let beside = run(prompts)?;
    let none = parting(want, &beside.iter().map(|b| b.tokens.clone()).collect::<Vec<_>>());
    let places = |xs: &[(usize, usize)]| match xs {
        [] => "none".to_string(),
        xs => xs.iter().map(|(u, at)| format!("{u} at token {at}")).collect::<Vec<_>>().join(", "),
    };
    println!("replies that part from their own: with guesses {}; the same prompts at once with none {}", places(&apart), places(&none));
    let mut fails = 0;
    for (u, at) in apart {
        let alone = run(std::slice::from_ref(&prompts[u]))?.remove(0);
        let (Some(&theirs), Some(&own), Some(a)) = (got[u].get(at), want[u].get(at), alone.rows.get(at)) else {
            println!("{head} reply {u}: one of its two runs ends at token {at}");
            fails += 1;
            continue;
        };
        if alone.tokens[..=at] != want[u][..=at] {
            println!("{head} reply {u}: run alone again, it is another reply by token {at}: {:?}, not {:?}", &alone.tokens[..=at], &want[u][..=at]);
            fails += 1;
            continue;
        }
        // (each word's score and its place among the row's: the second choice or one far down)
        let word = |row: &[f32], t: u32| format!("word {t} at {:.5} (place {} of {})", row[t as usize], crate::sampler::rank_in(row, t), row.len());
        let words = |row: &[f32]| format!("{}, {}", word(row, theirs), word(row, own));
        // (what a value of 16 bits can be told apart by, at the size of the best score)
        let step = 2f32.powi(a.0[own as usize].abs().max(f32::MIN_POSITIVE).log2().floor() as i32 - 7);
        let b = &beside[u];
        if b.tokens[..=at] == got[u][..=at] {
            let j = Judge::of(&[Judged { alone: &a.0, beside: &b.rows[at].0, choices: (a.1.clone(), b.rows[at].1.clone()) }], routers)?;
            println!(
                "{} reply {u} parts at token {at}, with guesses and without. Alone: {}. Beside the others: {}. (A step of 16 bits there: {step:.5})",
                if j.ok() { "NEAR TIE" } else { head },
                words(&a.0),
                words(&b.rows[at].0)
            );
            j.print_as("    ", "the row it was chosen from");
            fails += !j.ok() as usize;
        } else {
            let lead = a.0[own as usize] - a.0[theirs as usize];
            let ok = lead <= CLEAR_LEAD;
            println!(
                "{} reply {u} parts at token {at} with guesses alone. Alone: {}, a lead of {lead:.5} (at most {CLEAR_LEAD}). Beside the others with no guess it has word {}. (A step of 16 bits there: {step:.5})",
                if ok { "NEAR TIE" } else { head },
                words(&a.0),
                b.tokens[at]
            );
            fails += !ok as usize;
        }
    }
    Ok(fails)
}

/// Whether `parted_replies` still sees a reply that is wrong: the replies `want` with one word of the first made the one the model scores lowest there. 0, or 1 where it was let by.
pub(super) fn planted_word(e: &mut Dyn, routers: Option<&Routers>, prompts: &[Vec<u32>], reply: &crate::sched::Reply, want: &[Vec<u32>]) -> Result<usize> {
    let at = want[0].len() / 2;
    let plain = crate::sched::Reply { params: crate::sampler::Params { no_draft: true, ..reply.params.clone() }, ..reply.clone() };
    let row = {
        let Some((k, step)) = e.as_step(prompts.len())? else { return err("no scheduler's step") };
        served_at_once(step, k, &prompts[..1], &plain, false, false, None)?.0.remove(0).rows.remove(at).0
    };
    let lowest = (0..row.len()).min_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap_or(0) as u32;
    let mut wrong = want.to_vec();
    wrong[0][at] = lowest;
    let seen = parted_replies(e, routers, prompts, reply, want, &wrong, "SEEN")? == 1;
    println!("{} a wrong word planted at token {at} of reply 0 is {}", if seen { "PASS" } else { "FAIL" }, if seen { "seen" } else { "let by" });
    Ok(!seen as usize)
}
