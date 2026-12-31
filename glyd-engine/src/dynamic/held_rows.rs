//! Recurrent states written now and then.
//!
//! A row that reads its sequence's whole state and writes it back moves the state twice (the gated delta rule's of a 27B model: 151 MB each way), though it adds a hundredth of that; and a row of a
//! token guessed ahead has a place of its own to write to. So a row leaves its notes instead: what it adds, in a ring of its sequence's. The state is written once in a few rows, and the rows since then, the held ones, are run again in registers before a step's own
//! (kernels/causal_conv.h `HeldStates`). Run again they give the values the rows gave, so the state is the same bits whenever it is written.
//!
//! A sequence holds its states, the tokens they are after (`Seq::written`; None: all it has) and the ring. The note of the token at position p is in the ring's row p mod its rows, so the held rows
//! follow from that count and the sequence's length: a sequence cut back to fewer tokens, no fewer than its states are after, holds fewer rows, and nothing is copied and nothing run again.
//!
//! The states are never written after a row that the sequence may turn out not to have. A step launched before the one before it lands may run a row past a reply's end (a stop token, a stop string,
//! a client that went): it writes them after the rows that have landed. So a sequence can go on from wherever its tokens end. A token guessed to
//! follow the sequence's own rides so too: where it is not kept, the sequence has fewer tokens, and that is all.
//!
//! Every operation of a description that goes on from a state takes its rows so, or none does (`notes`): the gated delta rule, the selective scan, and the states that are a sequence's last
//! inputs (`inputs`).
use super::{ModelDesc, Op};
use crate::dev::Buf;
use crate::ffi::{err, Result};

/// The most rows a step runs again (kernels/causal_conv.h `HELD`).
pub(super) const BACK: usize = crate::kern::HELD;

/// The state of `op` that is its sequence's last inputs, where its kernels take notes: which, a row's bf16 values and the rows it holds. The delta rule's convolution and the scan's, and the n-gram
/// embedding's last ids (an int two bf16 values wide) and convolution (four streams of `hidden`). A note is the row's input: none is run again, each is read where it is.
pub(super) fn inputs(op: &Op, hidden: usize) -> Option<(usize, usize, usize)> {
    match *op {
        Op::GdnConv { state, cd, .. } | Op::MambaConv { state, cd, .. } => Some((state, cd, 3)),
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
            (&Op::MambaScan { state, nh, ng, .. }, _) if scans_hold() => (out[state], worth) = (crate::kern::scan_noted_bytes(nh, ng), true),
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

/// Whether the selective scan's rows are held: always, but where a development build is told to write its states at every step (GLYD_ENGINE_HELD_SCAN=0).
fn scans_hold() -> bool {
    crate::tune!("GLYD_ENGINE_HELD_SCAN").is_none_or(|v| v != "0")
}

/// The most rows a sequence has in a step of a server of `users`: its own, and where guesses ride in the steps (`guesses`) up to seven of tokens guessed to follow it, or fifteen where it is the only one.
pub(super) fn a_step(guesses: bool, users: usize) -> usize {
    match (guesses, users) {
        (false, _) => 1,
        (true, 0 | 1) => super::EXACT_ROWS,
        (true, _) => super::VERIFY_ROWS,
    }
}

/// The bytes of the notes a server of `users` sequences of `d` keeps, for its plan, where it guesses ahead (`guessed`) and those tokens ride in its steps the notes of theirs among them: none where
/// an operation of `d` takes none (`notes`), or where its steps are of one sequence, unless guesses ride there beside held rows alone (`held_alone`).
pub(crate) fn planned(d: &ModelDesc, users: usize, guessed: bool) -> Option<u64> {
    let guesses = guessed && super::rides(d);
    let n = notes(d).ok().filter(|_| users > 1 || guesses && super::held_alone(d))?;
    Some(Held::bytes(&n, Held::ring(a_step(guesses, users))) as u64 * users as u64)
}

/// `planned` for a server's only sequence of `d` where it is guessed ahead in the steps alone (`super::guessed_in_steps_alone`) by its own text: the notes of its row and of fifteen guesses. None where
/// its states are not held so: it has places for them then (`SeqRoom::placed`).
pub(crate) fn of_one(d: &ModelDesc) -> Option<u64> {
    let n = notes(d).ok().filter(|_| super::guessed_in_steps_alone(d))?;
    Some(Held::bytes(&n, Held::ring(a_step(true, 1))) as u64)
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
    /// Whether its last step ran guessed tokens, where it held rows then; None: it held none.
    guessed: Option<bool>,
    /// A guessed token of its last step was not kept.
    refused: bool,
}

/// What was done, for the checks: the rows run again, the times a step wrote a sequence's states, the times a sequence was set back within its held rows, by how many it held there, the guessed
/// tokens that were not kept, and the times a sequence that held rows went from a step with guesses to one without or back, holding rows there too.
#[derive(Clone, Default)]
pub(crate) struct Done {
    pub again: u64,
    pub wrote: u64,
    pub back: [u64; BACK + 1],
    pub refused: u64,
    pub turned: u64,
    /// The refused guesses by their places in 16 tokens: the last of a few that one compressed entry stands for wrote that entry, which the row that takes its place writes again.
    pub refused_at: [u64; 16],
}

/// A development build's planted mistakes (GLYD_ENGINE_HELD=drop, refused, input:STATE), which the checks have to see: the oldest held row left out, the row of a guessed token that was not kept
/// left among the held ones, or, in the one state named, a row's note of such a token left in the place of the last kept one's.
#[derive(Clone, Copy, Default, PartialEq)]
enum Plant {
    #[default]
    None,
    Drop,
    Refused,
    Input(usize),
}

/// The rings of the sequences' held rows.
#[derive(Default)]
pub(super) struct Held {
    /// Every sequence's ring of each state, one after another, in one buffer (the GPU gives memory in pieces of 2 MiB: a buffer a sequence would take more than the plan counts); the bytes of a
    /// sequence's, and where in them each state's begins.
    rings: Option<Buf>,
    each: usize,
    at: Vec<usize>,
    /// The bytes of a row's note for each state.
    noted: Vec<usize>,
    /// The rows of a ring; 0: this engine's states are written at every step.
    rows: usize,
    /// The most tokens guessed to follow the sequences' own that ride in a step of theirs; 0: none.
    guesses: usize,
    seqs: Vec<Seq>,
    /// Why there are none, where there are none.
    pub why: String,
    done: Done,
    plant: Plant,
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

    /// Rings for `slots` sequences of at most `most` rows a step each, and of `guesses` guessed ones in all.
    pub fn new(notes: &[usize], most: usize, guesses: usize, slots: usize) -> Result<Held> {
        let rows = Held::ring(most);
        let at = notes.iter().scan(0, |a, n| Some(std::mem::replace(a, *a + n * rows))).collect();
        let each = Held::bytes(notes, rows);
        let rings = Some(Buf::new(each * slots)?);
        Ok(Held {
            rings,
            each,
            at,
            noted: notes.to_vec(),
            rows,
            guesses,
            seqs: vec![Seq::default(); slots],
            why: String::new(),
            done: Done::default(),
            plant: match crate::tune!("GLYD_ENGINE_HELD").as_deref() {
                Some("drop") => Plant::Drop,
                Some("refused") => Plant::Refused,
                Some(v) => v.strip_prefix("input:").and_then(|s| s.parse().ok()).filter(|&s| s < notes.len()).map_or(Plant::None, Plant::Input),
                None => Plant::None,
            },
        })
    }

    /// The bytes of every ring.
    pub fn room(&self) -> usize {
        self.rings.as_ref().map_or(0, |b| b.bytes)
    }

    /// The row of a guessed token that was not kept is left among the held ones from now on (`Plant::Refused`), or none is: for checks.
    #[cfg(feature = "dev")]
    pub fn plant_refused(&mut self, on: bool) {
        self.plant = if on { Plant::Refused } else { Plant::None };
    }

    /// Whether this engine's sequences hold rows.
    pub fn on(&self) -> bool {
        self.rows > 0
    }

    /// How many guessed tokens may ride in a step after their sequences' own: where one is not kept, its sequence's length alone is set back.
    pub fn guesses(&self) -> usize {
        self.guesses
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
            *s = Seq { sooner: slot % (BACK - 1), ..Seq::default() };
        }
    }

    /// Whether the sequence in `slot`, of `n` tokens, can be cut back to its first `to`: it holds the rows between its states and there.
    pub fn reaches(&self, slot: usize, n: usize, to: usize) -> bool {
        self.seqs.get(slot).is_some_and(|s| (s.written.unwrap_or(n)..=n).contains(&to))
    }

    /// Of the `n` tokens the sequence in `slot` has after a step with guesses, the first `to` are kept, where it `reaches` them: the rows of the others are held no more, and the sequence's next
    /// tokens' are written over them.
    pub fn keep(&mut self, slot: usize, n: usize, to: usize) -> bool {
        let reached = self.reaches(slot, n, to);
        if reached && to < n {
            self.seqs[slot].refused = true;
            self.done.refused += (n - to) as u64;
            (to..n).for_each(|at| self.done.refused_at[at % 16] += 1);
        }
        reached
    }

    /// The planted mistake of one state (`Plant::Input`): of the sequence in `slot`, of whose `n` tokens the first `to` are kept, where the note of the first refused one is, where that of the last
    /// kept one, if it is held yet, and their bytes.
    pub fn misplaced(&self, slot: usize, n: usize, to: usize) -> Option<(u64, u64, usize)> {
        let (Plant::Input(state), Some(rings), Some(seq)) = (self.plant, &self.rings, self.seqs.get(slot)) else { return None };
        let held = to < n && to > seq.written.unwrap_or(n);
        let (ring, bytes) = (rings.ptr + (slot * self.each + self.at[state]) as u64, self.noted[state]);
        let note = |token: usize| ring + (token % self.rows * bytes) as u64;
        held.then(|| (note(to), note(to - 1), bytes))
    }

    /// The sequence in `slot` is cut back to its first `to` tokens, which it `reaches`.
    pub fn set_back(&mut self, slot: usize, to: usize) {
        if let Some(w) = self.seqs.get(slot).and_then(|s| s.written) {
            self.done.back[(to - w).min(BACK)] += 1;
        }
    }

    /// The words that have the kernels go on from the states of the sequence in `slot` over its held rows to its first `to` tokens, one launch after another of at most `BACK` rows each; none where its
    /// states are after those.
    pub fn up_to(&self, slot: usize, to: usize) -> Result<Vec<u64>> {
        let Some(w) = self.seqs.get(slot).and_then(|s| s.written) else { return Ok(Vec::new()) };
        match to.checked_sub(w) {
            Some(h) if h <= self.rows => Ok((0..h)
                .step_by(BACK)
                .map(|at| {
                    let n = (h - at).min(BACK);
                    crate::kern::held_word((w + at) % self.rows, n, 0, n, self.rows)
                })
                .collect()),
            _ => err(format!("the states of sequence {slot} are after {w} tokens: asked for after {to}")),
        }
    }

    /// Where the sequence in `slot`, of `n` tokens, holds more rows than a step runs again (a step of many guesses kept them): the tokens its states are to be written after before its next step
    /// (`up_to`, then `written`), all of them landed.
    pub fn behind(&self, slot: usize, n: usize) -> Option<usize> {
        let w = self.seqs.get(slot).and_then(|s| s.written)?;
        (n.saturating_sub(w) > BACK).then_some(w + BACK)
    }

    /// The states of the sequence in `slot` were written after its first `to` tokens.
    pub fn written(&mut self, slot: usize, to: usize) {
        self.seqs[slot].written = Some(to);
        self.done.wrote += 1;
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
        // (past `BACK` they are more than the next step runs again: `behind`)
        if held + rows - keep > BACK.max(ring - BACK) {
            return err(format!("sequence {slot}: {held} rows held and {rows} in the step, of which {keep} are sure"));
        }
        let guessed = (held > 0).then_some(rows > 1);
        self.done.turned += (guessed.is_some() && s.guessed.is_some() && guessed != s.guessed) as u64;
        s.guessed = guessed;
        let refused = std::mem::take(&mut s.refused) && self.plant == Plant::Refused && held < BACK && held + 1 + rows <= ring;
        s.written = Some(w + keep);
        if keep > 0 {
            s.sooner = 0;
        }
        self.done.again += held as u64;
        self.done.wrote += (keep > 0) as u64;
        let (lost, more) = ((self.plant == Plant::Drop && held > 0) as usize, refused as usize);
        let keep = if keep > 0 { keep + more - lost } else { 0 };
        Ok(crate::kern::held_word((w + lost) % ring, held + more - lost, rows, keep, ring))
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

    /// A state-space layer has notes for both of its states: the inputs of its convolution, and what a row adds to the scan's.
    #[test]
    fn a_selective_scans_rows_are_held() {
        let mut scans = 0;
        for f in ["nemotron_h_config.json", "nemotron_h_moetoy_config.json"] {
            let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
            let c = crate::nemotron::ConfigNemotronH::parse(&text, f, None).unwrap();
            // (a shape the executor does not run has no description)
            let Ok(d) = super::super::nemotron::describe(&c, &super::super::Stage::whole(c.layers)) else { continue };
            let notes = notes(&d).unwrap();
            for op in d.layers.iter().flatten() {
                match *op {
                    Op::MambaConv { state, cd, .. } => assert_eq!(notes[state], 2 * cd, "{f}"),
                    // (a head's 64 inputs and its decay, and a group's 128 of B as bf16, in whole pieces of 16 bytes)
                    Op::MambaScan { state, nh, ng, .. } => {
                        assert_eq!((notes[state], notes[state] % 16), (4 * (nh * 65).next_multiple_of(4) + 256 * ng, 0), "{f}");
                        scans += 1;
                    }
                    _ => {}
                }
            }
        }
        assert!(scans > 0, "no description with such a layer");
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
        assert_eq!(h.up_to(0, 54).unwrap().into_iter().map(parts).collect::<Vec<_>>(), [(50 % 12, 4, 0, 4)]);
        assert!(h.up_to(0, 50).unwrap().is_empty() && h.up_to(0, 49).is_err());
        h.whole(0);
        assert_eq!((h.up_to(0, 3).unwrap(), parts(h.step(0, 51, 1, 52).unwrap()).1), (vec![], 0));
    }

    /// A step's guessed tokens that are not kept leave no row among the held ones: the next step goes on from the kept ones' and writes its rows where the others were. The planted mistake
    /// (`Plant::Refused`) runs one of them again.
    #[test]
    fn a_refused_guess_is_held_no_more() {
        for plant in [Plant::None, Plant::Refused] {
            let mut h = Held { plant, ..held(Held::ring(8), 1) };
            h.step(0, 50, 5, 51).unwrap();
            assert!(h.keep(0, 55, 52) && !h.keep(0, 52, 49), "two of the five rows are kept");
            let (first, held, rows, keep) = parts(h.step(0, 52, 1, 52).unwrap());
            assert_eq!((first, held, rows, keep), (50 % 16, 2 + (plant == Plant::Refused) as u64, 1, 0));
            assert_eq!(parts(h.step(0, 53, 1, 53).unwrap()).1, 3, "the mistake is one step's");
            assert_eq!((h.done.refused, h.done.turned), (3, 0), "the first step held no rows");
            h.step(0, 54, 3, 55).unwrap();
            assert_eq!(h.done.turned, 1);
        }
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

    /// One user's steps of a token and up to fifteen guesses, whatever is kept of them: where more rows are held than a step runs again the states are written first, after tokens that have landed, and
    /// every held row is run once, in its order, from the row after the states on.
    #[test]
    fn a_long_copy_leaves_the_next_step_no_more_rows_than_it_runs_again() {
        let most = a_step(true, 1);
        let mut h = held(Held::ring(most), 1);
        let (mut n, mut seed, mut wrote) = (10usize, 7u64, 0);
        for _ in 0..500 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if let Some(to) = h.behind(0, n) {
                assert!(to < n, "after {to} of {n} tokens");
                assert_eq!(h.up_to(0, to).unwrap().len(), 1);
                h.written(0, to);
                assert_eq!(h.behind(0, n), None);
                wrote += 1;
            }
            let w = h.seqs[0].written.unwrap_or(n);
            let rows = if seed >> 60 < 9 { most } else { 1 + (seed >> 33) as usize % most };
            let (first, held, _, keep) = parts(h.step(0, n, rows, n + 1).unwrap());
            assert_eq!((first as usize, held as usize), (w % h.rows, n - w));
            assert!(held as usize <= BACK && (keep == 0 || keep == held + 1));
            n += if seed >> 61 < 5 { rows } else { 1 + (seed >> 40) as usize % rows };
            // (the states after all of them, asked for between two steps: a few launches, one after another)
            let w = h.seqs[0].written.unwrap_or(n);
            let words: Vec<_> = h.up_to(0, n).unwrap().into_iter().map(parts).collect();
            assert_eq!(words.iter().map(|x| x.1 as usize).sum::<usize>(), n - w);
            let mut at = w;
            for (first, held, rows, keep) in words {
                assert_eq!((first as usize, rows, keep), (at % h.rows, 0, held));
                at += held as usize;
            }
        }
        assert!(wrote > 50, "{wrote}");
    }
}
