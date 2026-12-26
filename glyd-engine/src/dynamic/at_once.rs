//! The prompts of a pass that one launch of a recurrent layer's kernels takes together (src/kern/prompts.rs). Every other operation on a sequence's cache or states runs one sequence's rows after
//! another's (`Dyn::by_sequence`), each launch waiting for the one before it, and so do the prompts that are left over here.

use super::{Dyn, Op, Part, Slot};
use crate::ffi::Result;
use crate::kern::prompts::Run;
use crate::kern::qwen35::GDN_CHUNK;
#[cfg(feature = "dev")]
use std::cell::Cell;

/// The engine's place in it, a check's alone.
#[derive(Default)]
pub(crate) struct AtOnce {
    /// Every prompt by itself, as with GLYD_ENGINE_PROMPTS_AT_ONCE=0.
    #[cfg(feature = "dev")]
    pub(crate) apart: Cell<bool>,
    /// The operations whose prompts shared launches since the count was set to none: convolutions, delta rules.
    #[cfg(feature = "dev")]
    pub(crate) taken: Cell<[usize; 2]>,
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
    pub(crate) fn at_once_ops(&self) -> [usize; 2] {
        let count = |is: fn(&Op) -> bool| self.big.d.layers.iter().flatten().filter(|op| is(op)).count();
        let rules = if self.gdn.is_some() && self.chunked { count(|op| matches!(op, Op::GdnDelta { .. })) } else { 0 };
        [count(|op| matches!(op, Op::GdnConv { .. })), rules]
    }

    /// Those of the pass's prompts, its sequences behind the `lead` rows that decode (`rows::behind_lead`), whose part of `op` one launch of each kernel takes together: every prompt's convolution before the gated delta rule, and the
    /// rule itself for the prompts long enough for its two passes. A prompt's arithmetic is that of a launch for it alone, to the bit. The fewest rows of a prompt taken here; the caller runs the
    /// others one after another (all of them where fewer than two would share a launch: `usize::MAX`).
    ///
    /// # Safety
    /// As the operations' own launches: the pass's rows are in the part's slots, and the stream orders what reads them.
    pub(super) unsafe fn prompts_at_once(&self, p: &Part, op: &Op, lead: usize) -> Result<usize> {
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
}
