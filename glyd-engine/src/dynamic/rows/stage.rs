//! A step of several sequences on a stage of a model cut into stages (`glyd-engine rangeworker`'s `run_step`, docs/range-worker.md): a token of each of up to
//! `EXACT_ROWS` sequences through this stage's layers in one pass, as `Dyn::pass` runs a scheduler's rows on one GPU, with the rows of the stage before in place
//! of the embedding and the rows this stage leaves in place of the head. The sequences' keys and values are in pools of blocks where the description's can be
//! paged (`pages_all`), so that a layer's attention is one launch for the step's rows, and a step replays a graph of its rows (`rows_bucket`); else each
//! sequence has rings of its own, and a layer's attention is a launch a sequence. In a pass of `EXACT_ROWS` rows or fewer every row is, bit for bit, what its
//! own pass gives: a model that is not held to that (`steps_together`) runs its rows one after another, behind the same call.
use super::super::{copy_d2h_async, copy_h2d_async};
use super::{state_table, Dyn, EXACT_ROWS};
use crate::ffi::{err, Result};
use crate::sched::ModelStep;

/// A stage's room for several sequences. On a Mac the stages are the Metal backend's, with room of their own (`runtime::metal::stage`), and this is not compiled.
#[cfg(not(target_os = "macos"))]
mod room;

/// A sequence's row of a stage's step: its token (what the first stage embeds, and a later stage whose layers read token ids reads; else any), at the
/// position after the tokens the sequence holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageRow {
    pub seq: usize,
    pub token: u32,
    pub at: usize,
}

impl Dyn {
    /// The bytes of the sequences' states at their marks (`mark_room`).
    pub(crate) fn mark_bytes(&self) -> u64 {
        self.snaps.iter().flatten().map(|b| b.bytes as u64).sum()
    }

    /// Whether the rows of several sequences run in one pass on this stage: every operation takes a pass over several, and every row has the bits of its own pass
    /// there (`rows_exact`).
    fn steps_together(&self) -> bool {
        self.draft.is_none() && super::one_sequence_op(&self.big.d).is_none() && self.rows_exact()
    }

    /// The most rows `stage_step` runs in one pass (1: one sequence's at a time).
    pub(crate) fn step_most(&self) -> usize {
        match self.seqs.len() > 1 && self.steps_together() {
            true => self.head_room().min(self.chunk).clamp(1, EXACT_ROWS),
            false => 1,
        }
    }

    /// A step's rows given to the pass: embedded on the first stage; else the boundary `words` of the stage before, its slots one after another, each [rows, width],
    /// with the rows' tokens where an operation of this stage reads them.
    ///
    /// # Safety
    /// `words` holds `io_words(tokens.len())` (none on the first stage) and lives until the stream is waited for; the rows are within a chunk's.
    unsafe fn step_in(&mut self, tokens: &[u32], words: &[u16]) -> Result<()> {
        if self.stage.first {
            return self.embed(tokens);
        }
        if let Some(v) = &self.tok {
            v.write(0, &tokens.iter().map(|&t| t as i32).collect::<Vec<i32>>())?;
        }
        self.stage_ngram(tokens)?;
        let mut off = 0usize;
        for (sl, w) in self.boundary() {
            let len = tokens.len() * w;
            copy_h2d_async(self.big.slot(sl), words[off..off + len].as_ptr() as *const _, len * 2, self.dev.stream)?;
            off += len;
        }
        Ok(())
    }

    /// `rows`, a token of a sequence each, through this stage's layers in one pass: `io` the boundary of the stage before (each slot [rows, width], one after
    /// another; nothing on the first stage) and, where this stage is not the last, the boundary it leaves; on the last, the head on every row (`head_out`, and
    /// `sched::draw_row` a row). At most `step_most` rows, each a sequence of its own.
    pub(crate) fn stage_step(&mut self, rows: &[StageRow], io: &mut Vec<u16>) -> Result<()> {
        let n = rows.len();
        if let [r] = rows {
            self.select(r.seq)?;
            self.hold_blocks(r.at + 1)?;
            return self.stage_rows(&[r.token], r.at, io, 1);
        }
        if n == 0 || n > self.step_most() {
            return err(format!("a step of {n} rows, where this stage's pass holds {}", self.step_most()));
        }
        if let Some(r) = rows.iter().enumerate().find(|&(i, r)| r.seq >= self.seqs.len() || rows[..i].iter().any(|o| o.seq == r.seq)) {
            return err(format!("a step's row of sequence {}: each a sequence of its own of the {}", r.1.seq, self.seqs.len()));
        }
        if let Some(r) = rows.iter().find(|r| r.at != self.seq_n(r.seq) || r.at + 2 > self.ctx) {
            return err(format!("a row at {}, where its sequence holds {} tokens and the cache {}", r.at, self.seq_n(r.seq), self.ctx));
        }
        if !self.stage.first && io.len() != self.io_words(n) {
            return err(format!("{} words from the previous stage, where {n} rows take {}", io.len(), self.io_words(n)));
        }
        for r in rows {
            if self.paged.is_some() && !ModelStep::grow(self, r.seq as i32, r.at + 1)? {
                return err(format!("the paged cache has no block left for token {} of sequence {}", r.at + 1, r.seq));
            }
            // (a step past a verify pass: nothing to go back in)
            if r.seq == self.seq {
                self.pending = None;
            } else if let Some(s) = self.seqs.get_mut(r.seq).and_then(Option::as_mut) {
                s.pending = None;
            }
        }
        self.cands.fresh(if self.stage.last { n } else { 0 });
        let room = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).map_or(0, |rt| rt.rows);
        let lead = n.min(room);
        // (padded to a graph's rows: position -1, no slot, the first row's token and boundary again, which nothing reads)
        let graph = if lead == n { self.rows_bucket(n) } else { None };
        let k = graph.unwrap_or(n);
        let mut parts = Vec::with_capacity(n);
        for (i, r) in rows.iter().enumerate() {
            self.pages_told(r.seq, r.at, &[r.token])?;
            parts.push(self.part_of(r.seq, i, 1, r.at)?);
        }
        // (a development build's planted mistake: `rangecheck --steps`)
        let swapped = crate::tune!("GLYD_ENGINE_STEP_FAULT").is_some_and(|v| v == "swapped");
        if swapped {
            let (a, b) = (rows[0], rows[1]);
            parts[0] = self.part_of(b.seq, 0, 1, a.at)?;
            parts[1] = self.part_of(a.seq, 1, 1, b.at)?;
        }
        let row = |i: usize| rows.get(i);
        let pos: Vec<i32> = (0..k).map(|i| row(i).map_or(-1, |r| r.at as i32)).collect();
        let tokens: Vec<u32> = (0..k).map(|i| row(i).unwrap_or(&rows[0]).token).collect();
        let words = if self.stage.first { Vec::new() } else { padded(io, &self.boundary(), n, k) };
        self.dev.sync()?;
        self.rope_write(&(0..k).map(|i| row(i).map_or((0, -1), |r| (r.seq, r.at as i64))).collect::<Vec<_>>())?;
        let pp = match self.paged.as_ref().and_then(|pg| pg.rows.as_ref()) {
            Some(rt) => {
                let height = if graph.is_some() { k } else { lead };
                let mut slots: Vec<i32> = (0..height).map(|i| row(i).map_or(-1, |r| r.seq as i32)).collect();
                if swapped {
                    slots.swap(0, 1);
                }
                let states = if rt.nst > 0 && height > 0 { state_table(&parts[..lead], height, rt.nst, rt.held) } else { Vec::new() };
                rt.write(&pos, &slots, &states)?;
                rt.pos_at()
            }
            None => {
                self.pos.write(0, &pos)?;
                self.pos.ptr
            }
        };
        (self.parts, self.head_rows) = (parts, (0..k).collect());
        self.lead.set(if graph.is_some() { k } else { lead });
        self.step_rows(true);
        // SAFETY: live buffers of the engine and of each sequence, the rows within a chunk's and the head's; `words` lives until the stream is waited for below.
        let r = unsafe {
            self.step_in(&tokens, &words).and_then(|()| match graph {
                Some(k) => self.rows_replay(k, false),
                None => self.forward(&self.big, n, (pp, pp), n),
            })
        };
        self.step_rows(false);
        self.parts.clear();
        self.head_rows.clear();
        self.lead.set(0);
        let r = r.and_then(|()| if self.stage.last { Ok(()) } else { self.step_out(io, n) });
        self.dev.sync()?;
        r?;
        for r in rows {
            self.set_seq_n(r.seq, r.at + 1);
        }
        self.prof_pass(n, 0)
    }

    /// The first `n` rows of what this stage hands on, queued into `io` (the stream is waited for by the caller).
    fn step_out(&self, io: &mut Vec<u16>, n: usize) -> Result<()> {
        io.resize(self.io_words(n), 0);
        let mut off = 0usize;
        for (sl, w) in self.boundary() {
            // SAFETY: the slot holds the pass's rows, `io` room for n of each; the caller waits for the stream before it reads or moves `io`.
            unsafe { copy_d2h_async(io[off..].as_mut_ptr() as *mut _, self.big.slot(sl), n * w * 2, self.dev.stream)? };
            off += n * w;
        }
        Ok(())
    }
}

/// `n` rows of a boundary (each slot of `slots` [n, width], one after another) as `k` rows of each, the rows past `n` the first again.
fn padded(io: &[u16], slots: &[(super::super::Slot, usize)], n: usize, k: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(io.len() / n.max(1) * k);
    let mut off = 0;
    for &(_, w) in slots {
        let rows = &io[off..off + n * w];
        out.extend_from_slice(rows);
        (n..k).for_each(|_| out.extend_from_slice(&rows[..w]));
        off += n * w;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamic::Slot;

    #[test]
    fn a_steps_boundary_is_padded_a_slot_at_a_time() {
        let slots = [(Slot::X, 2), (Slot::D, 1)];
        // (two rows of a slot of 2 words, then of one of 1)
        let io = [1, 2, 3, 4, 50, 60];
        assert_eq!(padded(&io, &slots, 2, 2), io);
        assert_eq!(padded(&io, &slots, 2, 4), [1, 2, 3, 4, 1, 2, 1, 2, 50, 60, 50, 50]);
    }
}
