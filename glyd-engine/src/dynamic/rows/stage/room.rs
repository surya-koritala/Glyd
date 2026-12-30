//! The room of a stage that runs several sequences (`Dyn::stage_seqs`): their keys and values in pools of blocks where the description's can be paged, and the
//! graphs of the steps' rows, captured before the first step.
use super::super::{pages_all, paging_asked, ring_groups, seq_blocks, Dyn, Paged, Pages, BLOCK, EXACT_ROWS};
use crate::dev::Buf;
use crate::ffi::Result;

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
        // (each session's states a second time, as they were at its mark: `StageEngine::mark`)
        if !self.states.is_empty() && !super::super::super::keeps_prompt(&self.big.d) && super::super::super::tp::comm().is_none() {
            self.mark_room(sessions)?;
        }
        self.add_seqs(sessions.saturating_sub(1))?;
        if together {
            self.capture_steps()?;
        }
        Ok(())
    }

    /// The keys and values of `users` sequences in pools of blocks, each its whole context (a sliding layer's window and a chunk): what the sequences' rings
    /// would take and a block more a group, so no step finds the pools short. The blocks of the rings this stage does not hold take nothing.
    fn stage_pools(&mut self, users: usize) -> Result<()> {
        let rings: Vec<super::super::super::Ring> = self.every_ring().cloned().collect();
        let held: Vec<bool> = self.ring_cap.iter().map(|&c| c > 0).collect();
        let (group, windows) = ring_groups(&rings, &held);
        let covers: Vec<usize> = windows.iter().map(|w| BLOCK * w.1).collect();
        let keep: Vec<Option<usize>> = windows.iter().map(|&(w, _)| (w > 0 && w != usize::MAX).then_some(w + self.one)).collect();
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
}
