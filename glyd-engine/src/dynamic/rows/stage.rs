//! A step of several sequences on a stage of a model cut into stages (`glyd-engine rangeworker`'s `run_step`, docs/range-worker.md): a token of each of up to
//! `EXACT_ROWS` sequences through this stage's layers in one pass, as `Dyn::pass` runs a scheduler's rows on one GPU, with the rows of the stage before in place
//! of the embedding and the rows this stage leaves in place of the head. The sequences' keys and values are in pools of blocks where the description's can be
//! paged (`pages_all`), so that a layer's attention is one launch for the step's rows, and a step replays a graph of its rows (`rows_bucket`); else each
//! sequence has rings of its own, and a layer's attention is a launch a sequence. In a pass of `EXACT_ROWS` rows or fewer every row is, bit for bit, what its
//! own pass gives: a model that is not held to that (`steps_together`) runs its rows one after another, behind the same call.
use super::super::{copy_d2h_async, copy_h2d_async};
use super::{pages_all, paging_asked, ring_groups, seq_blocks, state_table, Dyn, Paged, Pages, BLOCK, EXACT_ROWS};
use crate::dev::Buf;
use crate::ffi::{err, Result};
use crate::sched::ModelStep;

/// A sequence's row of a stage's step: its token (what the first stage embeds, and a later stage whose layers read token ids reads; else any), at the
/// position after the tokens the sequence holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageRow {
    pub seq: usize,
    pub token: u32,
    pub at: usize,
}

impl Dyn {
    /// Room for `sessions` sequences on this stage, each its whole context, and the head on `head_rows` rows of a pass (the last stage's): with the graphs of their
    /// steps where the description takes them. One sequence: as it was before a stage ran several.
    pub(crate) fn stage_seqs(&mut self, sessions: usize, head_rows: usize) -> Result<()> {
        let together = sessions > 1 && self.steps_together();
        // (every stage's room for a step's rows, not the last's alone: the attention's and the library decode's are made with the head's)
        let rows = if together { head_rows.max(sessions.min(EXACT_ROWS)).min(self.chunk.min(64)) } else { head_rows };
        if together || self.stage.last {
            self.set_head_rows(rows)?;
        }
        if together && pages_all(&self.big.d) && paging_asked() {
            self.stage_pools(sessions)?;
        }
        self.add_seqs(sessions.saturating_sub(1))?;
        if together {
            self.capture_steps()?;
        }
        Ok(())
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

    /// The keys and values of `users` sequences in pools of blocks, each its whole context (a sliding layer's window and a chunk): what the sequences' rings
    /// would take and a block more a group, so no step finds the pools short. The blocks of the rings this stage does not hold take nothing.
    fn stage_pools(&mut self, users: usize) -> Result<()> {
        let rings: Vec<super::super::Ring> = self.every_ring().cloned().collect();
        let held: Vec<bool> = self.ring_cap.iter().map(|&c| c > 0).collect();
        let (group, windows) = ring_groups(&rings, &held);
        let covers: Vec<usize> = windows.iter().map(|w| BLOCK * w.1).collect();
        let keep: Vec<Option<usize>> = windows.iter().map(|&(w, _)| (w > 0 && w != usize::MAX).then_some(w + self.chunk)).collect();
        // (block 0 of each group is the one every entry names that no sequence holds)
        let counts: Vec<u32> = keep.iter().zip(&covers).map(|(&k, &c)| (users * seq_blocks(k, self.ctx, c) + 1) as u32).collect();
        // the one sequence's rings given back first
        self.dev.sync()?;
        let graphed = self.graph.take().is_some();
        (self.kc, self.vc) = (Buf::zeroed(4)?, Buf::zeroed(4)?);
        let (mut off, mut off_v, mut at) = (0u64, 0u64, Vec::with_capacity(rings.len()));
        for (r, ring) in rings.iter().enumerate() {
            at.push((off, off_v));
            if held[r] {
                let room = (counts[group[r]] as usize * BLOCK * ring.nk * ring.d * 2) as u64;
                off += room;
                off_v += if ring.values { room } else { 0 };
            }
        }
        (self.kc, self.vc) = (Buf::zeroed(off.max(4) as usize)?, Buf::zeroed(off_v.max(4) as usize)?);
        (self.ring_off, self.lossless) = (at, None);
        let tlen = self.ctx.div_ceil(BLOCK);
        let tabs = windows.iter().map(|_| Buf::zeroed(users * tlen * 4)).collect::<Result<Vec<_>>>()?;
        let rows = self.row_tabs_for(&group, windows.len(), self.head_room().min(64), tlen)?;
        self.paged = Some(Paged {
            pages: Pages::covering(&counts, &keep, &covers, users, self.ctx),
            group,
            tabs,
            tlen,
            rows,
            #[cfg(feature = "dev")]
            queued: false,
        });
        self.rgraphs.clear();
        self.pieces.clear();
        if graphed {
            self.capture_graph()?;
        }
        Ok(())
    }

    /// The graphs of this stage's steps, every size of `rows_bucket`'s ladder, captured before the first step (as `capture_rows` captures a whole model's).
    fn capture_steps(&mut self) -> Result<()> {
        let Some(most) = self.rows_top() else { return Ok(()) };
        let mut sizes: Vec<usize> = (2..=most).filter_map(|n| self.rows_bucket(n)).collect();
        sizes.dedup();
        for k in sizes {
            self.dev.sync()?;
            let rt = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).expect("room for the rows' tables");
            rt.write(&vec![-1i32; k], &vec![-1i32; k], &vec![0u64; k * rt.per()])?;
            self.rope_write(&vec![(0, -1); k])?;
            (self.parts, self.head_rows) = (vec![self.part_of(self.seq, 0, 1, 0)?], (0..k).collect());
            self.lead.set(k);
            self.step_rows(true);
            let zeros = vec![0u16; if self.stage.first { 0 } else { self.io_words(k) }];
            // SAFETY: the engine's buffers, sized for the head's rows (k at most); the padding rows write no cache; `zeros` lives until the stream is waited for.
            let r = unsafe { self.step_in(&vec![0u32; k], &zeros).and_then(|()| self.rows_replay(k, true)) };
            self.step_rows(false);
            self.parts.clear();
            self.head_rows.clear();
            self.lead.set(0);
            self.dev.sync()?;
            r?;
        }
        self.prof_take()?;
        self.dev.sync()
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
