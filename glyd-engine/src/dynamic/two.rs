//! Two products of one input in one launch: an attention's queries, keys and values and its indexer's queries and keys (src/skinny.rs `first_two`). By the kinds of the layer's operations, the shapes of the matrices, the
//! pass's rows and the GPU's class (a development build's GLYD_ENGINE_PAIR_TILE=0: a launch for each).

use super::aside::pair;
use super::pieces::Mode;
use super::{fuse, Dyn, Op, Part, Slot};
use crate::ffi::Result;
use crate::weights::PackBuf;

/// Two products that one launch makes: the second one's operation, their matrices' numbers and the matrices, their input and their outputs, and the first one's name in a profile.
pub(super) struct Two<'a> {
    pub op: usize,
    pub name: &'static str,
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    mats: [usize; 2],
    packs: [&'a PackBuf; 2],
    x: Slot,
    y: [Slot; 2],
}

impl Dyn {
    /// The products of the first two of `stages`, a layer's from the one that runs next, where one launch makes both for `n` rows: neither has steps joined to it, no adapter is added to them, and nobody reads the pass
    /// operation by operation (a check of the products' sums reads each one's of the launch).
    pub(super) fn two_products<'a>(&self, p: &'a Part, ops: &[Op], stages: &[fuse::Stage], n: usize) -> Option<Two<'a>> {
        let [first, second, ..] = stages else { return None };
        if !self.skinny.makes_two() || !first.is_alone() || !second.is_alone() {
            return None;
        }
        let (large, small, x, to) = pair(&ops[first.core], &ops[second.core])?;
        let Op::Linear { y, name, .. } = ops[first.core] else { return None };
        // (a pass of pieces is one of many rows, and a calibration reads every product's input)
        if self.lora.is_some() || self.dump.is_some() || self.op_trace.borrow().is_some() || self.pmode.get() != Mode::Eager || crate::calibrate::reading() {
            return None;
        }
        #[cfg(feature = "dev")]
        if self.other_order.get().is_some() {
            return None;
        }
        let packs = [p.mats[large].packed_opt()?, p.mats[small].packed_opt()?];
        let takes = packs.iter().all(|w| w.tp_rows == 0) && self.first_rows_take(packs[0], n) && self.skinny.two_take(&packs[0].pack, &packs[1].pack);
        takes.then_some(Two { op: second.core, name, mats: [large, small], packs, x, y: [y, to] })
    }

    /// The launch of `t`'s products for the pass's `n` rows.
    ///
    /// # Safety
    /// As `lin`, for both.
    pub(super) unsafe fn both_at_once(&self, p: &Part, t: &Two, n: usize) -> Result<()> {
        let ([a, b], x, [ya, yb]) = (t.packs, p.slot(t.x), t.y.map(|y| p.slot(y)));
        // SAFETY: as the caller's.
        let run = || unsafe { self.skinny.first_two(self.dev.stream, (&a.pack, ya), (&b.pack, yb), x, n) };
        #[cfg(feature = "dev")]
        {
            let [large, small] = t.mats.map(|w| &p.mats[w]);
            if self.products_held() {
                // (each product of the launch held by itself; and once more, since a check that lays other rows in puts back only the output that it looks at)
                // SAFETY: as the caller's.
                unsafe {
                    self.lin_held(large, (x, n, ya), &run)?;
                    self.lin_held(small, (x, n, yb), &run)?;
                }
            } else if self.products.named() {
                let (rows, cols) = large.whole_shape();
                let more = small.whole_shape().0;
                let of = super::products::Of::Product { rows: rows + more, cols, lossless: false };
                return self.launches_named(&format!("products by {rows} x {cols} and by {more} x {cols} in one launch"), of, n, run);
            }
        }
        run()
    }
}
