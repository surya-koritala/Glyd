//! What goes on a second stream beside the rest of a pass of this engine (src/aside.rs): a layer's shared expert, and a small product beside a larger one of the same input (a delta rule's gates beside its
//! queries, keys, values and output gate). By the kinds of the layer's operations, the shapes of the matrices, the pass's rows and the GPU's class.
//!
//! Not where the products begin before the launch before them has ended (`begins_early`: those of 1 to 16 rows on Hopper): the second stream costs two events, neither of which lets the launch behind it begin early, and
//! what it gives is that a launch need not wait for the end of another, which such products have on the engine's own stream.

use super::choice::Way;
use super::pieces::Mode;
use super::{fuse, prof, rows, Dyn, Op, Part, Slot};
use crate::aside::{asked, Aside, Place, ROWS};
use crate::ffi::{Lib, Result};
use crate::gpu_ops::GpuOps;
use crate::kern35::Mat;
use crate::skinny::SkinnyKern;
use crate::weights::PackBuf;

/// Whether a kernel may be launched on the second stream: it has room there for what it adds up in memory, and none of its blocks waits for others that may not have a processor yet, as those of `Way::Step` do.
pub(super) fn stands_aside(way: Way) -> bool {
    match way {
        Way::First | Way::Whole | Way::Tile | Way::Few | Way::Sixteens | Way::Library => true,
        Way::Step | Way::Many | Way::Decoded => false,
    }
}

/// Whether a pass of `n` rows may have launches on the second stream. More rows than these have tiles whose blocks wait for one another (`dense_hopper::fed_take`) for a shared expert's products too, which so
/// never meet the experts' there; at so few it has the tile of 64 rows, whose blocks wait for none (`Dyn::keeps_the_tile`).
pub(super) fn few_enough(n: usize) -> bool {
    (1..=ROWS).contains(&n)
}
const _: () = assert!(ROWS < crate::dense_hopper::FROM, "the tiles that a thread feeds would be asked for beside a second stream");

/// Whether the kernels of `way` are launched to begin before the launch before them has ended (`skinny::Begins`), where the engine has them do so.
fn begins_early(way: Way) -> bool {
    matches!(way, Way::First | Way::Whole)
}

/// The products `a` and `b`, one operation behind the other, where they read the same rows and neither writes what the other reads or writes: their matrices, `b`'s input and its output.
pub(super) fn pair(a: &Op, b: &Op) -> Option<(usize, usize, Slot, Slot)> {
    let (&Op::Linear { w, x, y, .. }, &Op::Linear { w: small, x: from, y: to, .. }) = (a, b) else { return None };
    (x == from && y != to && y != x && to != x).then_some((w, small, from, to))
}

/// Whether the product by `small` is no larger than the one by `large`: the pass has to wait for the larger one anyway.
fn smaller(small: &Mat, large: &Mat) -> bool {
    let of = |m: &Mat| {
        let (rows, cols) = m.whole_shape();
        rows * cols
    };
    of(small) <= of(large)
}

/// The second stream of an engine of these parts (the model, and what drafts for it), with room for every product that may go there at up to a chunk's `chunk` rows; None where none of them has such launches, or
/// the GPU is of another class than the one they were made for (`hopper`: a whole Hopper GPU). Exact replies keep the launches they had; and a profile lists the operations one after another.
pub(super) fn made(lib: &Lib, skinny: &SkinnyKern, parts: &[Option<&Part>], hopper: bool, chunk: usize) -> Result<Option<Aside>> {
    let places = asked(crate::tune!("GLYD_ENGINE_ASIDE").as_deref(), hopper);
    if rows::exact() || prof::on() || places == [false; 2] {
        return Ok(None);
    }
    let mut packs: Vec<&PackBuf> = Vec::new();
    for p in parts.iter().flatten() {
        if places[Place::SharedExpert as usize] {
            packs.extend(p.moe.iter().filter_map(|b| b.shared()).flat_map(|sx| [&sx.up, &sx.down]));
        }
        if places[Place::Product as usize] {
            let pairs = p.d.layers.iter().flat_map(|ops| ops.windows(2)).filter_map(|o| pair(&o[0], &o[1]));
            packs.extend(pairs.filter(|x| smaller(&p.mats[x.1], &p.mats[x.0])).filter_map(|x| p.mats[x.1].packed_opt()));
        }
    }
    let mut shapes: Vec<(bool, i64, i64)> = packs.iter().map(|p| (p.pack.is_twelve(), p.pack.rows, p.pack.cols)).collect();
    shapes.sort_unstable();
    shapes.dedup();
    if shapes.is_empty() {
        return Ok(None);
    }
    let mut room = 0;
    for (twelve, o, k) in shapes {
        for m in 1..=ROWS.min(chunk) as i64 {
            room = room.max(lib.linear_workspace(twelve, o, k, m)?);
        }
    }
    let a = Aside::new(places, room)?;
    skinny.room_beside(a.stream())?;
    Ok(Some(a))
}

/// A product that goes beside the one before it: its operation's number, its matrix, and where its input lies and its output goes.
pub(super) struct Small<'a> {
    pub a: &'a Aside,
    pub op: usize,
    pub w: &'a PackBuf,
    pub x: Slot,
    pub y: Slot,
}

impl Dyn {
    /// The second stream for launches of `n` rows of `place`, products by `packs` among them, where this pass has it: each product by the kernel that it has on the engine's own stream.
    pub(super) fn aside_of(&self, place: Place, packs: &[&PackBuf], n: usize) -> Option<&Aside> {
        let a = self.aside.as_ref().filter(|a| a.has(place))?;
        // (a pass of pieces is one of many rows, and a calibration reads every product's input)
        if !few_enough(n) || self.even_sums() || self.pmode.get() != Mode::Eager || crate::calibrate::reading() {
            return None;
        }
        #[cfg(feature = "dev")]
        if self.products_held() || self.products.named() || self.other_order.get().is_some() {
            return None;
        }
        // (a matrix of the model's own may be one that is decoded into memory first, which a shared expert's never is: `lin_by`)
        let apart = place == Place::SharedExpert;
        let ways = packs.iter().map(|p| if p.tp_rows == 0 { self.way_of(p, n, apart).ok() } else { None }).collect::<Option<Vec<Way>>>()?;
        if apart && self.skinny.early() && !a.has_early() && ways.iter().all(|&w| begins_early(w)) {
            return None;
        }
        ways.into_iter().all(stands_aside).then_some(a)
    }

    /// The product of the second of `stages`, a layer's from the one that runs next, where it goes beside the first's: neither has steps joined to it, no adapter is added to it, and nobody reads the pass
    /// operation by operation.
    pub(super) fn small_product<'a>(&'a self, p: &'a Part, ops: &[Op], stages: &[fuse::Stage], n: usize) -> Option<Small<'a>> {
        let [first, second, ..] = stages else { return None };
        if self.aside.is_none() || !first.is_alone() || !second.is_alone() {
            return None;
        }
        let (w, small, x, y) = pair(&ops[first.core], &ops[second.core])?;
        if self.lora.is_some() || self.dump.is_some() || self.op_trace.borrow().is_some() || !smaller(&p.mats[small], &p.mats[w]) {
            return None;
        }
        let w = p.mats[small].packed_opt()?;
        Some(Small { a: self.aside_of(Place::Product, &[w], n)?, op: second.core, w, x, y })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two products of one input, each into its own slot, and no others: not one that reads what the one before it wrote, nor two that write one place.
    #[test]
    fn a_pair_reads_one_input_and_writes_two() {
        let of = |w, x, y| Op::Linear { w, x, y, name: "a product" };
        let large = of(3, Slot::H, Slot::Mix);
        assert_eq!(pair(&large, &of(4, Slot::H, Slot::Ba)), Some((3, 4, Slot::H, Slot::Ba)));
        assert_eq!(pair(&large, &of(4, Slot::Mix, Slot::Ba)), None);
        assert_eq!(pair(&large, &of(4, Slot::H, Slot::Mix)), None);
        assert_eq!(pair(&large, &of(4, Slot::H, Slot::H)), None);
        assert_eq!(pair(&large, &Op::Nop), None);
        assert_eq!(pair(&Op::Nop, &large), None);
    }

    /// The step product whose blocks wait for one another, and the ways that need the engine's own room, stay on its own stream.
    #[test]
    fn no_kernel_whose_blocks_wait_for_all_of_them_stands_aside() {
        let ways = [Way::First, Way::Whole, Way::Tile, Way::Few, Way::Sixteens, Way::Library, Way::Step, Way::Many, Way::Decoded];
        assert_eq!(ways.map(stands_aside), [true, true, true, true, true, true, false, false, false]);
        // (and those that need no second stream, since they begin early on the engine's own)
        assert_eq!(ways.map(begins_early), [true, true, false, false, false, false, false, false, false]);
    }
}
