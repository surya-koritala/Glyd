//! The prompts of a pass that one launch of a recurrent layer's or an attention's kernels takes together (src/kern/prompts.rs). Every other operation on a sequence's cache or states runs one sequence's rows after
//! another's (`Dyn::by_sequence`), each launch waiting for the one before it, and so do the prompts that are left over here.

use super::attn::AttnOp;
use super::{Dyn, Op, Part, Slot};
use crate::ffi::Result;
use crate::kern::prompts::{adjoining, Run};
use crate::kern::qwen35::GDN_CHUNK;
#[cfg(feature = "dev")]
use std::cell::Cell;

/// The engine's place in it, a check's alone.
#[derive(Default)]
pub(crate) struct AtOnce {
    /// Every prompt by itself, as with GLYD_ENGINE_PROMPTS_AT_ONCE=0.
    #[cfg(feature = "dev")]
    pub(crate) apart: Cell<bool>,
    /// The operations whose prompts shared launches since the count was set to none: convolutions, delta rules, attentions.
    #[cfg(feature = "dev")]
    pub(crate) taken: Cell<[usize; 3]>,
}

impl AtOnce {
    /// A development build's GLYD_ENGINE_PROMPTS_AT_ONCE=0: every prompt by itself, for the times before and after.
    fn off(&self) -> bool {
        #[cfg(feature = "dev")]
        if self.apart.get() {
            return true;
        }
        crate::tune!("GLYD_ENGINE_PROMPTS_AT_ONCE").as_deref() == Some("0")
    }

    /// The same of the attentions alone, GLYD_ENGINE_ATTEND_AT_ONCE=0: what a joined attention gives is told apart from what the recurrent layers' joined launches give.
    fn attends_apart(&self) -> bool {
        self.off() || crate::tune!("GLYD_ENGINE_ATTEND_AT_ONCE").as_deref() == Some("0")
    }

    #[cfg_attr(not(feature = "dev"), allow(unused_variables))]
    fn took(&self, kind: usize) {
        #[cfg(feature = "dev")]
        {
            let mut n = self.taken.get();
            n[kind] += 1;
            self.taken.set(n);
        }
    }
}

impl Dyn {
    /// The model's operations whose prompts share launches in a pass of several long enough for the delta rule's two passes, as `AtOnce::taken` counts them.
    #[cfg(feature = "dev")]
    pub(crate) fn at_once_ops(&self) -> [usize; 3] {
        let count = |is: fn(&Op) -> bool| self.big.d.layers.iter().flatten().filter(|op| is(op)).count();
        let rules = if self.gdn.is_some() && self.chunked { count(|op| matches!(op, Op::GdnDelta { .. })) } else { 0 };
        // (every attention but the one where the pass's rows end, if it is one: of each prompt its last row alone attends there)
        let tiles = |op: &Op| matches!(op, Op::Attn(a) if self.attends_together(a) && self.ka.prompt_tiles(&a.args(1, self.big.d.eps), super::attn::PromptSums::Any).is_some());
        let end = self.rows_end().map(|e| e.at);
        let ops = self.big.d.layers.iter().enumerate().flat_map(|(l, ops)| ops.iter().enumerate().map(move |(i, op)| ((l, i), op)));
        let attentions = ops.filter(|(at, op)| Some(*at) != end && tiles(op)).count();
        [count(|op| matches!(op, Op::GdnConv { .. })), rules, attentions]
    }

    /// Those of the pass's prompts, its sequences behind the `lead` rows that decode (`rows::behind_lead`), whose part of `op` one launch of each kernel takes together: every prompt's convolution before the gated delta rule, the
    /// rule itself for the prompts long enough for its two passes, and an attention's preparation and its tiles (`attn_together`). `pos`, `read`: as `Dyn::by_sequence` has them. A prompt's arithmetic is that of a launch for it alone, to the bit. The fewest rows of a prompt taken here; the caller runs the
    /// others one after another (all of them where fewer than two would share a launch: `usize::MAX`).
    ///
    /// # Safety
    /// As the operations' own launches: the pass's rows are in the part's slots, and the stream orders what reads them.
    pub(super) unsafe fn prompts_at_once(&self, p: &Part, op: &Op, lead: usize, pos: (u64, u64), read: Option<&[usize]>) -> Result<usize> {
        const NONE: usize = usize::MAX;
        // (a verify pass keeps each layer's inputs and runs its rows as steps)
        if self.verifying.get() || self.at_once.off() {
            return Ok(NONE);
        }
        let of = |state: usize, least: usize| -> Vec<Run> {
            super::rows::behind_lead(&self.parts, lead)
                .iter()
                .filter(|x| x.rows >= least)
                .map(|x| Run { row: x.row0, rows: x.rows, state: x.states[state] })
                .collect()
        };
        let s = self.dev.stream;
        if let Op::Attn(a) = op {
            // (where the pass's rows end each prompt has its last row alone attend: `Dyn::attn_last`)
            return if read.is_some() { Ok(NONE) } else { self.attn_together(p, a, lead, pos) };
        }
        match *op {
            Op::GdnConv { w, state, cd, row } => {
                let runs = of(state, 1);
                if runs.len() < 2 {
                    return Ok(NONE);
                }
                self.k35.conv_prompts(s, p.slot(Slot::Mix), row as i32, p.small[w].ptr, p.slot(Slot::Xc), cd as i32, &runs)?;
                self.at_once.took(0);
                self.mark("linear attention: convolution")?;
                Ok(1)
            }
            Op::GdnDelta { a_log, dt_bias, state, cd, nk, nv } if self.chunked => {
                let least = GDN_CHUNK + 1;
                let runs = of(state, least);
                let Some(ws) = self.gdn.as_ref().filter(|w| runs.len() > 1 && runs.iter().all(|r| w.takes(nk, nv, r.rows))) else {
                    return Ok(NONE);
                };
                let (xc, ba) = ((p.slot(Slot::Xc), cd as i32), (p.slot(Slot::Ba), 2 * nv as i32));
                self.k35.delta_prompts(s, ws, xc, ba, (p.small[a_log].ptr, p.small[dt_bias].ptr), p.slot(Slot::Core), &runs, (nk as i32, nv as i32))?;
                self.at_once.took(1);
                self.mark("linear attention: delta rule")?;
                Ok(least)
            }
            _ => Ok(NONE),
        }
    }

    /// Whether the attention `a` is one whose prompts share a launch on this GPU (`prompt_attn::together_on`): its keys and values are bf16 pages that a block table finds, and what a row reads of them its own position or a mask of its own says.
    /// (A pass that reads both ways, a window on both sides, an indexer's picks, DASH's masks with their biases and 12-bit pages, which are unpacked to one sequence's room, keep a launch a prompt.)
    fn attends_together(&self, a: &AttnOp) -> bool {
        let here = self.ka.tiles.as_ref().is_some_and(|t| t.together);
        here && self.paged.is_some() && !self.both.get() && !a.picked && !a.two_sided && a.dash.is_none()
    }

    /// The prompts behind the `lead` rows that decode of at least `least` rows, each with its sequence's block table of ring `ring`.
    fn runs_tabled(&self, ring: usize, lead: usize, least: usize) -> Vec<Run> {
        super::rows::behind_lead(&self.parts, lead)
            .iter()
            .filter(|x| x.rows >= least)
            .map(|x| Run { row: x.row0, rows: x.rows, state: self.table_of(x.slot, ring) })
            .collect()
    }

    /// The attention `a` of the pass's prompts, those of more rows than a decode step's kernel takes (`split_rows`): one launch for all their queries, keys and values, one for all their tiles. What a prompt's
    /// rows read is its own sequence's alone, all of it in the pages before any row reads. The fewest rows of a prompt taken, as `prompts_at_once` gives it.
    unsafe fn attn_together(&self, p: &Part, a: &AttnOp, lead: usize, pos: (u64, u64)) -> Result<usize> {
        const NONE: usize = usize::MAX;
        if !self.attends_together(a) || self.pages12(p, a.ring).is_some() || self.at_once.attends_apart() {
            return Ok(NONE);
        }
        if a.keys_alone {
            return Ok(if self.keys_together(p, a, lead, pos.0)? { 1 } else { NONE });
        }
        let least = self.split_rows + 1;
        let runs = self.runs_tabled(a.ring, lead, least);
        // (as `Dyn::attn`: a layer whose rows read none after them)
        let pos = if a.in_order { (pos.0, pos.0) } else { pos };
        let rows = runs.last().map_or(0, |r| r.row + r.rows);
        let mut x = a.args(rows, p.d.eps);
        if runs.len() < 2 || self.exact_rows() {
            return Ok(NONE);
        }
        (x.kc, x.vc) = self.cache(a.ring);
        (x.cap, x.kpos) = (self.ring_cap[a.ring] as i32, pos.1);
        (x.qo, x.out) = (p.slot(Slot::Qo), p.slot(Slot::Att));
        if let Some(g) = a.gate {
            x.gate = p.slot(a.src) + (g.off * 2) as u64;
        }
        x.gbias = Self::gate_bias_of(p, a)?;
        x.sink = self.sink_of(p, a, p.slot(a.src))?;
        (x.rel, x.rtab) = self.rel_of(p, a, p.slot(a.src))?;
        if let Some(block) = a.kept {
            // (the pass's rows, where the pick before it left their masks)
            let (pick, words) = self.kept_at(a, block, 0, rows)?;
            (x.pick, x.pwords) = (pick, words as i32);
        }
        if a.prompt_kept.is_some() || self.ka.prompt_tiles(&x, self.prompt_sums()).is_none() {
            return Ok(NONE);
        }
        self.prep_together(p, a, &runs, pos.0, (true, a.writes))?;
        self.attn_named(a, rows, || self.ka.prompt_runs(self.dev.stream, &x, &runs))?;
        self.at_once.took(2);
        self.mark(if a.window > 0 { "attention (sliding)" } else { "attention (global)" })?;
        Ok(least)
    }

    /// The keys and values of the attention `a` of every sequence behind the pass's first `lead` parts, at the positions `pos`, in one launch; false, and nothing launched, where fewer than two would share it or
    /// the attention is none of those (`attends_together`).
    pub(super) unsafe fn keys_together(&self, p: &Part, a: &AttnOp, lead: usize, pos: u64) -> Result<bool> {
        if !self.attends_together(a) || self.pages12(p, a.ring).is_some() || self.at_once.attends_apart() {
            return Ok(false);
        }
        let runs = self.runs_tabled(a.ring, lead, 1);
        if runs.len() < 2 {
            return Ok(false);
        }
        self.prep_together(p, a, &runs, pos, (false, true))?;
        Ok(true)
    }

    /// `Dyn::attn_prep_of` of the rows of `runs` in one launch, each run's keys and values through its own block table.
    unsafe fn prep_together(&self, p: &Part, a: &AttnOp, runs: &[Run], pos: u64, (queries, keys): (bool, bool)) -> Result<()> {
        let mut x = a.args(runs.last().map_or(0, |r| r.row + r.rows), p.d.eps);
        // (the kernel's heads are the query heads, then the key heads)
        x.nq = if queries { x.nq } else { 0 };
        (x.kc, x.vc) = self.cache(a.ring);
        x.cap = self.ring_cap[a.ring] as i32;
        (x.src, x.qo, x.qpos) = (p.slot(a.src), p.slot(Slot::Qo), pos);
        if let Some((q, kw)) = a.weights() {
            (x.qw, x.kw) = (p.small[q].ptr, p.small[kw].ptr);
        }
        if let Some(r) = a.rope {
            (x.cs, x.sn) = (self.ropes[r.table].0.ptr, self.ropes[r.table].1.ptr);
            (x.rpos, x.rax) = self.rope3(p);
        }
        self.ka.prep_runs(self.dev.stream, &x, x.nq as usize + if keys { a.nk } else { 0 }, runs)?;
        if queries {
            for (row, rows) in adjoining(runs) {
                self.q_chan(p, a, x.qo + (2 * row * a.nq * a.d) as u64, rows)?;
            }
        }
        self.mark("attention: preparation (norms, rotary, cache write)")
    }
}
