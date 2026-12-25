//! A part of `usercheck CASE --draft K`: the guesses a draft head makes for several sequences after one step are, at every place, those it makes for each of them followed alone.

use super::{load_drafting_dyn, DynOpts};
use crate::ffi::{err, Result};
use crate::sched::{Followed, ModelStep, PrefillJob, Row};
use std::path::Path;

/// The sequences of a step, and the steps.
const SEQS: usize = 4;
const STEPS: usize = 12;

/// The head follows four sequences through steps whose rows carry from none to all of the guesses it makes, each kept, so that a sequence's last row lies at another place of the pass at every step. After
/// each step it is asked for the guesses of all four at once, then for each sequence's by itself, and for all four again. A pass here has at most the rows that each have the bits they have alone, so the
/// guesses are to be the same, token for token, at the first place and at the later ones, which go on from the state the pass before left. Then once more with that state taken from a wrong
/// row (`Dyn::head_astray`): the first guesses are to be the same all the same, and some of the later ones others, or the check could not see such a fault. How many failed.
///
/// A block draft model makes `most` guesses of a sequence's whole block: the planted fault puts each block behind the context of another sequence, which is to show at any place. It runs three times
/// (`Passes`): with as many blocks in a pass as have the bits they have alone, here one, then with several (`Dyn::hold_rows`), and with all of them in one pass, as the engine takes them: there too each row is
/// first given the bits it has alone (`Dyn::rows_as_alone`), then the engine's own (`Otherwise`).
pub(super) fn guesses_as_alone(case: &str, dir: &Path, o: &DynOpts, most: usize) -> Result<usize> {
    let blocks = super::BLOCK_CASES.contains(&case);
    let passes: &[Passes] = if blocks { &[Passes::Own, Passes::More, Passes::Wide] } else { &[Passes::Own] };
    passes.iter().map(|&p| as_alone(case, dir, o, if blocks { most } else { crate::plan::HEAD_GUESSES }, blocks, p)).sum()
}

/// The passes of the head that a run of the check has.
#[derive(Clone, Copy, PartialEq)]
enum Passes {
    /// Of the rows that each have the bits they have alone.
    Own,
    /// Of more rows, each row's bits still its own (`Dyn::hold_rows`).
    More,
    /// Of all the blocks that the engine takes at once.
    Wide,
}

/// The guesses of a block draft model that are others than those of its sequence alone, where nothing but the last bits of the products' sums is another. A guess changes no reply by itself: the model checks each
/// one, and a worse one is only kept less often.
#[derive(Default)]
struct Otherwise {
    guesses: usize,
    others: usize,
    /// How far the first other guess of a block lay behind the sequence's own in the scores of the sequence alone, at the most (infinite where it was no candidate). The guesses after it follow another token, so
    /// their scores are not to be compared.
    behind: f32,
}

impl Otherwise {
    /// The guesses `a` of a block against `alone`, those of its sequence alone, which had `scores`.
    fn add(&mut self, a: &[u32], alone: &[u32], scores: &[Vec<(u32, f32)>]) {
        self.guesses += alone.len();
        self.others += (0..alone.len()).filter(|&i| a.get(i) != alone.get(i)).count();
        let Some(first) = (0..alone.len()).find(|&i| a.get(i) != alone.get(i)) else { return };
        let of = |t: Option<&u32>| scores[first].iter().find(|s| Some(&s.0) == t).map(|s| s.1);
        let behind = of(alone.get(first)).zip(of(a.get(first))).map_or(f32::INFINITY, |(x, y)| x - y);
        self.behind = self.behind.max(behind);
    }
}

/// `guesses_as_alone` of one engine.
fn as_alone(case: &str, dir: &Path, o: &DynOpts, k: usize, blocks: bool, passes: Passes) -> Result<usize> {
    let mut e = load_drafting_dyn(case, dir, &DynOpts { ctx: 256, chunk: 64, ..*o }, k)?;
    let held = if passes == Passes::More { e.hold_rows() } else { e.exact_rows_most() };
    if blocks && passes != Passes::Wide {
        e.hold_block_passes(held);
    }
    if e.serve_rows(SEQS)?.is_none_or(|n| n < SEQS) {
        return err(format!("{case}: no scheduler's step for {SEQS} sequences"));
    }
    // (a step's rows hold fewer guesses than a block has)
    let rides = k.min(e.head_beside(SEQS) / SEQS);
    let vocab = e.desc().vocab;
    let token = |a: usize, b: usize, c: usize| ((a * 7919 + b * 104_729 + c * 1_299_709) % (vocab - 3) + 3) as u32;
    let slots: Vec<[i32; 1]> = (0..SEQS as i32).map(|s| [s]).collect();
    let mut texts: Vec<Vec<u32>> = (0..SEQS).map(|u| (0..29 + 9 * u).map(|i| token(i, u, 0)).collect()).collect();
    for (text, slot) in texts.iter_mut().zip(&slots) {
        let n = text.len();
        e.grow(slot[0], n)?;
        let chosen = e.prefill_many(&[PrefillJob { pages: slot, start: 0, tokens: text, last: true }])?;
        text.extend(chosen.iter().flatten().map(|s| s.token));
        e.follow(&[Followed { slot: slot[0], pos: 0, next: &text[1..], guesses: 0 }])?;
    }
    // (by the place of a guess: how many there were, how many were not those of the sequence alone, how many another when all were asked again, and how many another with the planted fault)
    let mut at = vec![[0usize; 4]; k];
    let (mut wide, mut rounded, mut other_order) = (Otherwise::default(), Otherwise::default(), false);
    for step in 0..STEPS {
        // (every third step has all the guesses there are for every sequence)
        let ahead: Vec<Vec<u32>> =
            (0..SEQS).map(|u| (0..if step % 3 == 2 { rides } else { (u + step) % (rides + 1) }).map(|i| token(i, u, step + 1)).collect()).collect();
        let from: Vec<usize> = texts.iter().map(|t| t.len() - 1).collect();
        for (u, a) in ahead.iter().enumerate() {
            e.grow(slots[u][0], from[u] + 1 + a.len())?;
        }
        let rows: Vec<Row> = (0..SEQS).map(|u| Row { drafts: &ahead[u], ..Row::new(texts[u][from[u]], from[u], &slots[u]) }).collect();
        let out = ModelStep::decode(&mut e, &rows)?;
        let mut row = 0;
        for (text, a) in texts.iter_mut().zip(&ahead) {
            // (each guess is the text's next token, whatever the model would have kept)
            text.extend(a.iter().copied().chain([out[row + a.len()].token]));
            row += 1 + a.len();
        }
        // (in every second step one sequence asks for one guess alone, so that the passes after the first leave it out)
        let asks: Vec<Followed> = (0..SEQS)
            .map(|u| Followed {
                slot: slots[u][0],
                pos: from[u],
                next: &texts[u][from[u] + 1..],
                guesses: if step % 2 == 1 && u == step % SEQS { 1 } else { k },
            })
            .collect();
        if passes == Passes::Wide {
            // (the engine's own pass of all the blocks, and each sequence alone with its sums rounded in another order, both against each sequence alone)
            let all = e.follow(&asks)?;
            for (q, a) in asks.iter().zip(&all) {
                let alone = e.follow(std::slice::from_ref(q))?.remove(0);
                let scores = e.guess_scores(q.guesses)?;
                other_order = e.round_otherwise(true);
                let other = e.follow(std::slice::from_ref(q));
                e.round_otherwise(false);
                wide.add(a, &alone, &scores);
                rounded.add(&other?.remove(0), &alone, &scores);
            }
            e.rows_as_alone(true);
        }
        let all = e.follow(&asks)?;
        let alone = asks.iter().map(|q| Ok(e.follow(std::slice::from_ref(q))?.remove(0))).collect::<Result<Vec<_>>>()?;
        e.head_astray(true);
        let astray = e.follow(&asks);
        e.head_astray(false);
        let (astray, again) = (astray?, e.follow(&asks)?);
        e.rows_as_alone(false);
        for (u, q) in asks.iter().enumerate() {
            for (d, n) in at.iter_mut().enumerate().take(q.guesses) {
                n[0] += 1;
                for (i, (a, b)) in [(&all, &alone), (&all, &again), (&all, &astray)].into_iter().enumerate() {
                    // (a guess that is missing is another one)
                    n[i + 1] += (a[u].get(d).is_none() || a[u].get(d) != b[u].get(d)) as usize;
                }
            }
        }
    }
    let shows = if blocks { at.iter().any(|n| n[3] > 0) } else { at[0][3] == 0 && at[1..].iter().any(|n| n[3] > 0) };
    let good = at.iter().all(|n| n[0] > 0 && n[1] == 0 && n[2] == 0) && shows;
    let of = |i: usize| at.iter().map(|n| format!("{} of {}", n[i], n[0])).collect::<Vec<_>>().join(", ");
    println!(
        "{} {case}: the draft head's guesses for {SEQS} sequences at once over {STEPS} steps{}, at the first place and at each later one: {} others than for each alone, {} when asked again; {} with the {} planted, which has \
         to show {}",
        if good { "PASS" } else { "FAIL" },
        e.blocks_a_pass().map_or(String::new(), |n| format!(", {n} whole block{} in a pass of the head, each row's bits its own", if n == 1 { "" } else { "s" })),
        of(1),
        of(2),
        of(3),
        if blocks { "context of another sequence" } else { "state of another row" },
        if blocks { "at some place" } else { "at a later place and at no first one" }
    );
    let mut failed = !good as usize;
    if passes == Passes::Wide {
        let near = wide.others <= 2 * rounded.others && (wide.others == 0 || wide.behind <= 2.0 * rounded.behind);
        println!(
            "{} {case}: the draft head's guesses for {SEQS} sequences at once by the engine's own products, whole blocks in a pass of the head: {} of {} others than for each alone, the first of a block at most {} behind \
             in the scores alone; the same sequences alone with their sums rounded in another order: {} of {}, at most {} behind (twice as many and twice as far are allowed)",
            match near {
                // (no other order of the sums to compare with on this GPU)
                _ if !other_order => "COUNTED",
                true => "PASS",
                false => "FAIL",
            },
            wide.others,
            wide.guesses,
            wide.behind,
            rounded.others,
            rounded.guesses,
            rounded.behind
        );
        failed += (other_order && !near) as usize;
    }
    Ok(failed)
}
