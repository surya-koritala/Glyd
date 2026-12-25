//! Recurrent states written now and then.
//!
//! A row that reads its sequence's whole state and writes it back moves the state twice (the gated delta rule's of a 27B model: 151 MB each way), though it adds a hundredth of that. So a row leaves
//! its notes instead: what it adds, in a ring of its sequence's. The state is written once in a few rows, and the rows since then, the held ones, are run again in registers before a step's own
//! (kernels/causal_conv.h `HeldStates`). Run again they give the values the rows gave, so the state is the same bits whenever it is written.
//!
//! A sequence holds its states, the tokens they are after (`Seq::written`; None: all it has) and the ring. The note of the token at position p is in the ring's row p mod its rows, so the held rows
//! follow from that count and the sequence's length: a sequence cut back to fewer tokens, no fewer than its states are after, holds fewer rows, and nothing is copied and nothing run again.
//!
//! The states are never written after a row that the sequence may turn out not to have. A step launched before the one before it lands may run a row past a reply's end (a stop token, a stop string,
//! a client that went): it writes them after the rows that have landed. So a sequence can go on from wherever its tokens end.
//!
//! Every operation of a description that goes on from a state takes its rows so, or none does (`notes`): the gated delta rule, and the states that are a sequence's last inputs (`inputs`).
use super::{ModelDesc, Op};
use crate::dev::Buf;
use crate::ffi::{err, Result};

/// The most rows a step runs again (kernels/causal_conv.h `HELD`).
pub(super) const BACK: usize = crate::kern::HELD;

/// The state of `op` that is its sequence's last inputs, where its kernels take notes: which, a row's bf16 values and the rows it holds. The delta rule's convolution, and the n-gram
/// embedding's last ids (an int two bf16 values wide) and convolution (four streams of `hidden`). A note is the row's input: none is run again, each is read where it is.
pub(super) fn inputs(op: &Op, hidden: usize) -> Option<(usize, usize, usize)> {
    match *op {
        Op::GdnConv { state, cd, .. } => Some((state, cd, 3)),
        Op::NgramRows(x) => Some((x.hist, 2, x.order - 1)),
        Op::NgramAdd(x) => x.conv.map(|c| (c.state, 4 * hidden, (c.taps_n - 1) * c.dilation)),
        _ => None,
    }
}

/// The bytes of a row's notes for each of `d`'s states; or why its sequences hold no rows: an operation on a state whose kernels take no notes, or no state that it costs a step to move.
pub(super) fn notes(d: &ModelDesc) -> std::result::Result<Vec<usize>, String> {
    let (mut out, mut worth) = (vec![0; d.states.len()], false);
    for op in std::iter::once(&d.first).chain(d.layers.iter().flatten()) {
        match (op, inputs(op, d.hidden)) {
            (_, Some((state, values, _))) => out[state] = values * 2,
            (&Op::GdnDelta { state, nk, nv, .. }, _) => (out[state], worth) = (crate::kern::noted_bytes(nk, nv), true),
            _ if op.states().is_empty() => {}
            _ => return Err(format!("the kernels of its operation {} take no notes", super::rows::op_name(op))),
        }
    }
    match out.iter().position(|&b| b == 0) {
        Some(i) => Err(format!("no operation takes notes for its state {i}")),
        None if worth => Ok(out),
        None => Err("its states are its last inputs alone".into()),
    }
}

/// The bytes of the notes a server of `users` sequences of `d` keeps, for its plan: none where an operation of `d` takes none (`notes`), where its steps are of one sequence, or where guessed tokens
/// ride in them (`guessed`: it guesses ahead), whose rows have places for the states after each.
pub(crate) fn planned(d: &ModelDesc, users: usize, guessed: bool) -> Option<u64> {
    let n = notes(d).ok().filter(|_| users > 1 && !(guessed && super::rides(d)))?;
    Some(Held::bytes(&n, Held::ring(1)) as u64 * users as u64)
}

/// Whether `notes` bytes, every sequence's, have room in the `budget` of the pools they are taken from, of which every sequence's whole context takes `whole`. They take what the conversations can never
/// fill, all of it where a GPU has that much; and of the conversations' own room no more than the places for guesses do (`places::SHARE`), so that a full GPU keeps its room for tokens.
pub(crate) fn has_room(notes: u64, budget: u64, whole: u64) -> bool {
    let tokens = budget.min(whole);
    notes.saturating_sub(budget - tokens) <= tokens / super::places::SHARE as u64
}

/// Where the last `n` inputs before a step's row are, the oldest first, in runs (address, inputs): in the state at `state`, of `n` inputs of `bytes` each, and in the ring at `ring` where the
/// step's word names held rows (`Held::step`).
pub(super) fn before((state, ring): (u64, u64), word: u64, n: usize, bytes: usize) -> Vec<(u64, usize)> {
    let [first, held, _, _, rows] = [0, 8, 16, 24, 32].map(|b| (word >> b & 255) as usize);
    let mut out: Vec<(u64, usize)> = Vec::new();
    for back in (1..=n).rev() {
        let at = if back > held { state + ((n + held - back) * bytes) as u64 } else { ring + ((first + held - back) % rows.max(1) * bytes) as u64 };
        match out.last_mut() {
            Some((a, k)) if *a + (*k * bytes) as u64 == at => *k += 1,
            _ => out.push((at, 1)),
        }
    }
    out
}

/// A sequence's states and rows.
#[derive(Clone, Copy, Default)]
struct Seq {
    /// The tokens its states are after; None: all it has.
    written: Option<usize>,
    /// How many rows sooner than need be its states are written the next time: sequences that began together then do not all write theirs in one step.
    sooner: usize,
}

/// What was done, for the checks: the rows run again, the times a step wrote a sequence's states, and the times a sequence was set back within its held rows, by how many it held there.
#[derive(Clone, Default)]
pub(crate) struct Done {
    pub again: u64,
    pub wrote: u64,
    pub back: [u64; BACK + 1],
}

/// The rings of the sequences' held rows.
#[derive(Default)]
pub(super) struct Held {
    /// Every sequence's ring of each state, one after another, in one buffer (the GPU gives memory in pieces of 2 MiB: a buffer a sequence would take more than the plan counts); the bytes of a
    /// sequence's, and where in them each state's begins.
    rings: Option<Buf>,
    each: usize,
    at: Vec<usize>,
    /// The rows of a ring; 0: this engine's states are written at every step.
    rows: usize,
    seqs: Vec<Seq>,
    /// Why there are none, where there are none.
    pub why: String,
    done: Done,
    /// A development build's planted mistake (GLYD_ENGINE_HELD=drop): the oldest held row is left out. The checks have to see it.
    drop: bool,
}

impl Held {
    /// The rows of a ring whose sequence has at most `most` rows in a step.
    pub fn ring(most: usize) -> usize {
        BACK + most
    }

    /// The bytes of a sequence's rings of `rows` rows: whole pieces of 256, so that each sequence's begin as a buffer does.
    pub fn bytes(notes: &[usize], rows: usize) -> usize {
        notes.iter().map(|n| n * rows).sum::<usize>().next_multiple_of(256)
    }

    /// Rings of `rows` rows for `slots` sequences.
    pub fn new(notes: &[usize], rows: usize, slots: usize) -> Result<Held> {
        let at = notes.iter().scan(0, |a, n| Some(std::mem::replace(a, *a + n * rows))).collect();
        let each = Held::bytes(notes, rows);
        let rings = Some(Buf::new(each * slots)?);
        Ok(Held {
            rings,
            each,
            at,
            rows,
            seqs: vec![Seq::default(); slots],
            why: String::new(),
            done: Done::default(),
            drop: crate::tune!("GLYD_ENGINE_HELD").is_some_and(|v| v == "drop"),
        })
    }

    /// The bytes of every ring.
    pub fn room(&self) -> usize {
        self.rings.as_ref().map_or(0, |b| b.bytes)
    }

    /// Whether this engine's sequences hold rows.
    pub fn on(&self) -> bool {
        self.rows > 0
    }

    /// That in words, for the profile and the checks.
    pub fn say(&self) -> String {
        if self.on() {
            return format!("written once in several tokens: {} sequences hold up to {BACK} rows each beside theirs, {} bytes", self.seqs.len(), self.room());
        }
        format!("written at every step: {}", self.why)
    }

    /// What was done so far.
    #[cfg(feature = "dev")]
    pub fn done(&self) -> Done {
        self.done.clone()
    }

    /// Where the ring of each state of the sequence in `slot` is.
    pub fn rings_of(&self, slot: usize) -> Vec<u64> {
        self.rings.iter().flat_map(|b| self.at.iter().map(move |&a| b.ptr + (slot * self.each + a) as u64)).collect()
    }

    /// The states of the sequence in `slot` are after all its tokens: they were written, or zeroed, or copied there.
    pub fn whole(&mut self, slot: usize) {
        if let Some(s) = self.seqs.get_mut(slot) {
            *s = Seq { written: None, sooner: slot % (BACK - 1) };
        }
    }

    /// Whether the sequence in `slot`, of `n` tokens, can be cut back to its first `to`: it holds the rows between its states and there.
    pub fn reaches(&self, slot: usize, n: usize, to: usize) -> bool {
        self.seqs.get(slot).is_some_and(|s| (s.written.unwrap_or(n)..=n).contains(&to))
    }

    /// The sequence in `slot` is cut back to its first `to` tokens, which it `reaches`.
    pub fn set_back(&mut self, slot: usize, to: usize) {
        if let Some(w) = self.seqs.get(slot).and_then(|s| s.written) {
            self.done.back[(to - w).min(BACK)] += 1;
        }
    }

    /// The word that has the kernels go on from the states of the sequence in `slot` over its held rows to its first `to` tokens; None where its states are after those.
    pub fn up_to(&self, slot: usize, to: usize) -> Result<Option<u64>> {
        let Some(w) = self.seqs.get(slot).and_then(|s| s.written) else { return Ok(None) };
        match to.checked_sub(w) {
            Some(0) => Ok(None),
            Some(h) if h <= BACK => Ok(Some(crate::kern::held_word(w % self.rows, h, 0, h, self.rows))),
            _ => err(format!("the states of sequence {slot} are after {w} tokens: asked for after {to}")),
        }
    }

    /// A step runs `rows` more tokens of the sequence in `slot`, which has `n`: the word that says so to the kernels. Its states are written in it where the rows held after it could be
    /// more than a step runs again, after `sure` tokens: the most that are the sequence's whatever becomes of the step.
    pub fn step(&mut self, slot: usize, n: usize, rows: usize, sure: usize) -> Result<u64> {
        let ring = self.rows;
        let Some(s) = self.seqs.get_mut(slot) else { return err(format!("sequence {slot}: no ring of held rows")) };
        let w = s.written.unwrap_or(n);
        let held = match n.checked_sub(w) {
            Some(h) if h <= BACK && h + rows <= ring => h,
            _ => {
                return err(format!(
                    "sequence {slot} of {n} tokens, whose states are after {w}: a step of {rows} rows runs at most {BACK} again, in a ring of {ring}"
                ))
            }
        };
        let keep = if held + rows + s.sooner > BACK { sure.min(n + rows).saturating_sub(w) } else { 0 };
        if held + rows - keep > BACK {
            return err(format!("sequence {slot}: {held} rows held and {rows} in the step, of which {keep} are sure"));
        }
        s.written = Some(w + keep);
        if keep > 0 {
            s.sooner = 0;
        }
        self.done.again += held as u64;
        self.done.wrote += (keep > 0) as u64;
        let lost = (self.drop && held > 0) as usize;
        Ok(crate::kern::held_word((w + lost) % ring, held - lost, rows, keep.saturating_sub(lost), ring))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring's parts without its buffers.
    fn held(rows: usize, slots: usize) -> Held {
        let mut h = Held { rows, seqs: vec![Seq::default(); slots], ..Held::default() };
        (0..slots).for_each(|s| h.whole(s));
        h
    }

    /// (first, held, rows, keep) of a word.
    fn parts(w: u64) -> (u64, u64, u64, u64) {
        (w & 255, w >> 8 & 255, w >> 16 & 255, w >> 24 & 255)
    }

    /// A reply's steps of a row each, launched ahead (a step's row is not sure, nor that of the step in flight) and not: the states are never after a token that is not sure, no step runs
    /// more than BACK rows again, and they are written once in BACK - 1 rows where a step is launched ahead, in BACK + 1 where none is.
    #[test]
    fn the_states_are_written_after_what_has_landed() {
        for (ahead, every) in [(true, BACK - 1), (false, BACK + 1)] {
            for slot in 0..9 {
                let mut h = held(Held::ring(1), 9);
                let (mut w, mut wrote) = (100, Vec::new());
                for n in 100..200 {
                    let sure = if ahead { n - (n > 100) as usize } else { n + 1 };
                    let (first, held, rows, keep) = parts(h.step(slot, n, 1, sure).unwrap());
                    assert_eq!((first as usize, held as usize, rows), (w % (BACK + 1), n - w, 1), "slot {slot}, token {n}");
                    if keep > 0 {
                        w += keep as usize;
                        wrote.push(n);
                    }
                    assert!(w <= sure && n + 1 - w <= BACK, "the states after {w} of {n} tokens, {sure} of them sure");
                    assert!(
                        h.reaches(slot, n + 1, w) && h.reaches(slot, n + 1, n) == (w <= n) && !h.reaches(slot, n + 1, w - 1) && !h.reaches(slot, n + 1, n + 2)
                    );
                }
                assert!(wrote.windows(2).all(|x| x[1] - x[0] == every), "slot {slot}: written at {wrote:?}");
            }
        }
    }

    /// The inputs before a step's row are read where they are: the state's own while nothing is held, then the ring's too, its end and its start apart.
    #[test]
    fn the_inputs_before_a_row_are_found_in_the_state_and_the_ring() {
        let word = |first, held| crate::kern::held_word(first, held, 1, 0, 9);
        let (state, ring) = (1000, 5000);
        assert_eq!(before((state, ring), 0, 3, 4), [(1000, 3)], "no rows held: the state");
        assert_eq!(before((state, ring), word(4, 0), 3, 4), [(1000, 3)]);
        assert_eq!(before((state, ring), word(4, 1), 3, 4), [(1004, 2), (5016, 1)]);
        assert_eq!(before((state, ring), word(4, 3), 3, 4), [(5016, 3)]);
        assert_eq!(before((state, ring), word(7, 5), 3, 4), [(5000, 3)], "rows 7, 8, 0, 1, 2: the last three");
        assert_eq!(before((state, ring), word(7, 3), 3, 4), [(5028, 2), (5000, 1)]);
        // (every one of them against the plain rule: input k before the row is the token's n - k)
        for (first, held) in (0..9).flat_map(|f| (0..=BACK).map(move |h| (f, h))) {
            let got: Vec<u64> = before((state, ring), word(first, held), 3, 4).iter().flat_map(|&(a, k)| (0..k as u64).map(move |i| a + 4 * i)).collect();
            let want: Vec<u64> =
                (1..=3).rev().map(|b| if b <= held { ring + 4 * ((first + held - b) % 9) as u64 } else { state + 4 * (3 - (b - held)) as u64 }).collect();
            assert_eq!(got, want, "first {first}, held {held}");
        }
    }

    /// Sequences that begin together write their states in different steps.
    #[test]
    fn sequences_that_begin_together_take_turns() {
        let mut h = held(Held::ring(1), 16);
        let most = (100..160).map(|n| (0..16).filter(|&s| parts(h.step(s, n, 1, n - 1).unwrap()).3 > 0).count()).max().unwrap();
        assert!(most <= 16usize.div_ceil(BACK - 1), "{most} of 16 sequences' states written in one step");
    }

    /// A sequence cut back to fewer tokens goes on from the rows it still holds; one emptied holds none, whatever the one before it in its slot held.
    #[test]
    fn a_sequence_cut_back_holds_fewer_rows_and_an_emptied_one_none() {
        let mut h = held(Held::ring(4), 1);
        parts(h.step(0, 50, 4, 51).unwrap());
        // (of the four rows two are kept: the sequence has 52 tokens)
        let (first, held, rows, _) = parts(h.step(0, 52, 3, 53).unwrap());
        assert_eq!((first, held, rows), (50 % 12, 2, 3));
        assert_eq!(parts(h.up_to(0, 54).unwrap().unwrap()), (50 % 12, 4, 0, 4));
        assert!(h.up_to(0, 50).unwrap().is_none() && h.up_to(0, 49).is_err());
        h.whole(0);
        assert_eq!((h.up_to(0, 3).unwrap(), parts(h.step(0, 51, 1, 52).unwrap()).1), (None, 0));
    }

    /// Steps of a token and up to eight guesses, as many of them kept as may be: the rows held are never more than a step runs again.
    #[test]
    fn guesses_never_hold_more_than_a_step_runs_again() {
        let mut h = held(Held::ring(BACK + 1), 1);
        let (mut n, mut seed) = (10usize, 7u64);
        for _ in 0..500 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let rows = 1 + (seed >> 33) as usize % (BACK + 1);
            let (_, held, _, keep) = parts(h.step(0, n, rows, n + 1).unwrap());
            assert!(held as usize <= BACK && (keep == 0 || keep == held + 1), "written after the sequence's own token or not at all");
            n += 1 + (seed >> 40) as usize % rows;
        }
        assert!(h.done.again > 500 && h.done.wrote > 100);
    }
}
