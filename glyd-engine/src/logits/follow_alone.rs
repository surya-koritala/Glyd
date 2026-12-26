//! A part of `usercheck CASE --draft K`: the guesses a draft head makes for several sequences after one step are, at every place, those it makes for each of them followed alone.

use super::{load_drafting_dyn, DynOpts};
use crate::ffi::{err, Result};
use crate::sched::{Followed, ModelStep, PrefillJob, Row};
use std::path::Path;

/// The sequences of a step, and the steps.
const SEQS: usize = 4;
const STEPS: usize = 12;
/// The other orders of the products' sums that a block draft model's guesses for a sequence alone are made in too (`Dyn::round_otherwise`), and the chance of a false alarm that the count of the
/// engine's own passes is held to (`chance`).
const ORDERS: usize = 16;
const FALSE_ALARM: f64 = 1e-6;
/// The largest relative difference of a guess's chance from the softmax of its row, computed here from the row's scores in fp64: the GPU's exponentials are fp32.
const CHANCE: f32 = 1e-4;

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

/// The blocks of a block draft model whose guesses are others than those of the sequence alone, where nothing but the last bits of the products' sums is another. A guess changes no reply by itself: the
/// model checks each one, and a worse one is only kept less often. Blocks are counted and not guesses: the guesses after the first other one follow another token, so that one such block has as many
/// others as come after it.
#[derive(Default)]
struct Otherwise {
    /// Of each block, whether it has another guess.
    blocks: Vec<bool>,
    /// How far the first other guess of a block lay behind the sequence's own in the scores of the sequence alone, at the most (infinite where it was no candidate). The scores after it are not to be compared.
    behind: f32,
    /// How far a score of a row lay from the same one of the sequence alone, at the most, over the rows up to the first other guess (`scored`): two tokens as near to each other as twice this may change
    /// places by the order of the sums, whether or not any did.
    moved: f32,
}

impl Otherwise {
    /// The guesses `a` of a block against `alone`, those of its sequence alone, which had `scores`.
    fn add(&mut self, a: &[u32], alone: &[u32], scores: &[Vec<(u32, f32)>]) {
        let first = (0..alone.len()).find(|&i| a.get(i) != alone.get(i));
        self.blocks.push(first.is_some());
        let Some(first) = first else { return };
        let of = |t: Option<&u32>| scores[first].iter().find(|s| Some(&s.0) == t).map(|s| s.1);
        let behind = of(alone.get(first)).zip(of(a.get(first))).map_or(f32::INFINITY, |(x, y)| x - y);
        self.behind = self.behind.max(behind);
    }

    /// The `scores` of the block added last, against those of the sequence alone.
    fn scored(&mut self, a: &[u32], alone: &[u32], scores: &[Vec<(u32, f32)>], own: &[Vec<(u32, f32)>]) {
        let same = (0..alone.len()).take_while(|&i| a.get(i) == alone.get(i)).count();
        for (x, y) in own.iter().zip(scores).take(same + 1) {
            let of = |t: u32| y.iter().find(|s| s.0 == t).map(|s| s.1);
            let far = x.iter().filter_map(|&(t, v)| of(t).map(|w| (v - w).abs())).filter(|d| d.is_finite());
            self.moved = far.fold(self.moved, f32::max);
        }
    }

    fn others(&self) -> usize {
        self.blocks.iter().filter(|&&b| b).count()
    }
}

/// The chance of as many other blocks as `a` has, or more, if its order of the sums were one more of `orders`. A block has another guess in some of all these orders, and which of them they are is then
/// chance: `a`'s is one of them as often as they are of all. Blocks are taken to be independent, each made from the same keys as in the other orders.
fn chance(a: &Otherwise, orders: &[Otherwise]) -> f64 {
    // (by the count of other blocks so far, how likely it is)
    let mut of = vec![1.0];
    for (b, &own) in a.blocks.iter().enumerate() {
        let p = (orders.iter().filter(|o| o.blocks[b]).count() + own as usize) as f64 / (orders.len() + 1) as f64;
        of.push(0.0);
        for n in (0..of.len()).rev() {
            of[n] = of[n] * (1.0 - p) + if n > 0 { of[n - 1] * p } else { 0.0 };
        }
    }
    of[a.others()..].iter().sum()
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
    // (the engine's own passes of all the blocks, the same with the fault planted, and each sequence alone in the other orders)
    let (mut wide, mut planted) = (Otherwise::default(), Otherwise::default());
    let mut orders: Vec<Otherwise> = (0..ORDERS).map(|_| Otherwise::default()).collect();
    // (the chances the head gave its guesses, those that were others for a sequence alone, how far one lay from the softmax of its row at the most, and how far the next sequence's did)
    let (mut given, mut other_chances, mut off, mut off_planted) = (0usize, 0usize, 0f32, 0f32);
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
            // (all against each sequence alone)
            e.head_astray(true);
            let astray = e.follow(&asks);
            e.head_astray(false);
            let (astray, all) = (astray?, e.follow(&asks)?);
            for (u, q) in asks.iter().enumerate() {
                let alone = e.follow(std::slice::from_ref(q))?.remove(0);
                let scores = e.guess_scores(q.guesses)?;
                wide.add(&all[u], &alone, &scores);
                planted.add(&astray[u], &alone, &scores);
                for (n, o) in orders.iter_mut().enumerate() {
                    e.round_otherwise(Some(n as u32));
                    let other = e.follow(std::slice::from_ref(q));
                    e.round_otherwise(None);
                    let other = other?.remove(0);
                    o.add(&other, &alone, &scores);
                    o.scored(&other, &alone, &scores, &e.guess_scores(q.guesses)?);
                }
            }
            e.rows_as_alone(true);
        }
        let (all, said) = (e.follow(&asks)?, e.follow_sure());
        let (mut alone, mut soft) = (Vec::new(), Vec::new());
        for (u, q) in asks.iter().enumerate() {
            alone.push(e.follow(std::slice::from_ref(q))?.remove(0));
            let own = e.follow_sure().pop().unwrap_or_default();
            let with = said.get(u).cloned().unwrap_or_default();
            given += with.len();
            other_chances +=
                if own.len() == with.len() { own.iter().zip(&with).filter(|(a, b)| a.to_bits() != b.to_bits()).count() } else { own.len().max(with.len()) };
            // (its first guess once more, whose row's scores are the last made)
            e.follow(&[Followed { guesses: 1, ..*q }])?;
            let scores = e.guess_scores(1)?.remove(0);
            let most = scores.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max) as f64;
            soft.push((1.0 / scores.iter().map(|s| (s.1 as f64 - most).exp()).sum::<f64>()) as f32);
        }
        if !said.is_empty() {
            for (u, s) in said.iter().enumerate() {
                // (a chance that is missing is another one)
                let first = s.first().copied().unwrap_or(f32::INFINITY);
                off = off.max((first / soft[u] - 1.0).abs());
                off_planted = off_planted.max((first / soft[(u + 1) % SEQS] - 1.0).abs());
            }
        }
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
    let sure = other_chances == 0 && off <= CHANCE && (given == 0 || off_planted > CHANCE);
    println!(
        "{} {case}: the chance the draft head gives each of {given} guesses, {}: {other_chances} others than for each sequence alone; the farthest first one {off:.1e} from the softmax of its own row (at most {CHANCE:.0e}), and \
         {off_planted:.1e} from that of the next sequence's, which has to be past it",
        if sure { "PASS" } else { "FAIL" },
        if given == 0 { "which says none" } else { "by which they ride" },
    );
    failed += !sure as usize;
    // (a head's product of several rows a token: a token has the bits it has alone where no launch has more rows than have theirs. On a GPU whose larger products have the same bits the lines above cannot say
    // that a launch had more, so the launches themselves are read.)
    if let Some((streams, most)) = e.stream_launches() {
        let past: Vec<usize> = most.iter().enumerate().filter(|&(n, &most)| n * streams > held && most > 0).map(|(_, &most)| most).collect();
        let widest = past.iter().copied().max().unwrap_or(0);
        let kept = widest > 0 && widest <= held;
        println!(
            "{} {case}: the draft head multiplies {streams} rows a token, and a row has its own bits in launches of up to {held}: the most rows of a launch were {widest}, in passes of {} numbers of tokens (at least \
             one) that have more rows than those",
            if kept { "PASS" } else { "FAIL" },
            past.len()
        );
        failed += !kept as usize;
    }
    if passes == Passes::Wide {
        let (by_chance, seen) = (chance(&wide, &orders), chance(&planted, &orders));
        // (no other order changes a guess of some models: then what they move the scores by says how far behind another one may lie)
        let (behind, moved) = orders.iter().fold((0.0, 0.0), |(b, m): (f32, f32), o| (b.max(o.behind), m.max(o.moved)));
        let far = 2.0 * behind.max(moved);
        let near = by_chance >= FALSE_ALARM && wide.behind <= far && seen < FALSE_ALARM;
        println!(
            "{} {case}: the draft head's guesses for {SEQS} sequences at once by the engine's own products, whole blocks in a pass of the head: {} of {} blocks with others than for each alone, the first at most {} \
             behind in the scores alone; the same sequences alone with their sums rounded in {ORDERS} other orders: {} blocks, at most {behind} behind, and scores at most {moved} apart; {} of the blocks are others in none of these. The \
             chance of so many by the sums' order alone is {by_chance:.1e}, a fault from {FALSE_ALARM:.0e} down (and past twice as far); with the context of another sequence planted {} blocks, {seen:.1e}, which has to be a fault",
            if near { "PASS" } else { "FAIL" },
            wide.others(),
            wide.blocks.len(),
            wide.behind,
            orders.iter().map(|o| o.others().to_string()).collect::<Vec<_>>().join(", "),
            (0..wide.blocks.len()).filter(|&b| wide.blocks[b] && !orders.iter().any(|o| o.blocks[b])).count(),
            planted.others(),
        );
        failed += !near as usize;
    }
    Ok(failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A count of the other blocks as the other orders have it is no alarm, whichever blocks they are; one of blocks that no other order changes is, from a few on.
    #[test]
    fn blocks_that_only_the_shared_pass_changes_are_an_alarm() {
        let of = |blocks: &[usize]| Otherwise { blocks: (0..48).map(|b| blocks.contains(&b)).collect(), ..Default::default() };
        // (four near ties: every order changes two or three of them)
        let orders: Vec<Otherwise> = (0..ORDERS).map(|n| of(&[3, 11, 20 + n % 2, 40][n % 2..])).collect();
        assert!((chance(&of(&[]), &orders) - 1.0).abs() < 1e-12);
        assert!(chance(&of(&[3, 11, 20, 40]), &orders) > 0.05, "{}", chance(&of(&[3, 11, 20, 40]), &orders));
        // (two more that no other order changed)
        assert!(chance(&of(&[3, 11, 20, 40, 5, 6]), &orders) > 1e-3);
        // (one block of every four behind another context, and all of them)
        let fault: Vec<usize> = (0..48).step_by(4).collect();
        assert!(chance(&of(&fault), &orders) < FALSE_ALARM, "{}", chance(&of(&fault), &orders));
        assert!(chance(&of(&(0..48).collect::<Vec<_>>()), &orders) < 1e-20);
        // (one block that no other order changed: a chance of one in all the orders)
        assert!((chance(&of(&[7]), &(0..ORDERS).map(|_| of(&[])).collect::<Vec<_>>()) - 1.0 / (ORDERS + 1) as f64).abs() < 1e-12);
    }
}
