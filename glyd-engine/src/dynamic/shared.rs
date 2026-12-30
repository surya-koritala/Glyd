//! The two products of a mixture-of-experts block's shared expert, by the kernels the engine takes for its own matrices of the same shape (`choice::way`) on a whole Hopper GPU. A block holds the two
//! packs itself, so they are not among the matrices that `Dyn::lin` multiplies by; on every other GPU class they stay the library's (`moe::linear_tp`), whose bits those keep.

use super::Dyn;
use crate::aside::{Aside, Place};
use crate::dev::Buf;
use crate::ffi::{Lib, Result, Stream};
use crate::moe::DenseBy;
use crate::weights::PackBuf;

/// Whether a shared expert's products are asked for as the engine's own: where Hopper's products of many rows are made (`hopper`: a whole Hopper GPU), a row's bits may turn on the rows beside it
/// (`even`: they may not, as with exact replies), the matrix is whole on this GPU, and a development build's GLYD_ENGINE_SHARED_OWN is not 0.
fn ours(hopper: bool, even: bool, sliced: bool, asked: Option<&str>) -> bool {
    hopper && !even && !sliced && asked != Some("0")
}

impl DenseBy for Dyn {
    fn lib(&self) -> &Lib {
        &self.lib
    }

    fn may_join(&self) -> bool {
        #[cfg(feature = "dev")]
        if self.products_held() || self.products.named() || self.other_order.get().is_some() {
            return false;
        }
        // (a calibration reads every product's input)
        !crate::calibrate::reading()
    }

    fn aside_for(&self, packs: &[&PackBuf], t: usize) -> Option<&Aside> {
        self.aside_of(Place::SharedExpert, packs, t)
    }

    unsafe fn dense(&self, p: &PackBuf, x: u64, t: usize, y: u64, room: (&Buf, &Buf), s: Stream) -> Result<()> {
        let run = || {
            // (its kernels run on the engine's own stream, and on the second one with room of its own for them (src/dynamic/aside.rs): a product on any other is the library's)
            let has_room = s == self.dev.stream || self.aside.as_ref().is_some_and(|a| a.stream() == s);
            if has_room && ours(self.many.is_some(), self.even_sums(), p.tp_rows > 0, crate::tune!("GLYD_ENGINE_SHARED_OWN").as_deref()) {
                self.lin_by(s, p, x, t, y, Some(room))
            } else {
                self.lib.dense(p, x, t, y, room, s)
            }
        };
        #[cfg(feature = "dev")]
        if self.products_held() {
            if let Some((mat, _, name)) = self.shared_at(p).filter(|a| self.products.asks(a.1)) {
                if p.tp_rows == 0 && s == self.dev.stream {
                    return self.hold((mat, name), (p.pack.rows as usize, p.pack.cols as usize), (x, t, y), false, &run);
                }
                self.products.leave(name);
            }
        } else if self.products.named() {
            let (rows, cols, lossless) = (p.whole_rows(), p.pack.cols as usize, p.pack.is_twelve());
            return self.launches_named(
                &format!("a shared expert's products by {rows} x {cols}"),
                super::products::Of::Product { rows, cols, lossless },
                t,
                run,
            );
        }
        run()
    }
}

impl Dyn {
    /// A shared expert's matrix `p` of the model: its number, past the model's own matrices, its layer, and what a check calls it.
    #[cfg(feature = "dev")]
    fn shared_at(&self, p: &PackBuf) -> Option<(usize, usize, String)> {
        let (block, second) = self.big.moe.iter().enumerate().find_map(|(b, m)| {
            let sx = m.shared()?;
            [&sx.up, &sx.down].iter().position(|w| std::ptr::eq(*w, p)).map(|second| (b, second))
        })?;
        let layer = self.big.d.layers.iter().position(|ops| ops.iter().any(|op| matches!(op, super::Op::Moe(m) if m.block == block)))?;
        Some((self.big.mats.len() + 2 * block + second, layer, format!("layers.{layer}.shared expert's {} matrix", ["first", "second"][second])))
    }

    /// The shared expert's matrix that `shared_at` gave this number.
    #[cfg(feature = "dev")]
    pub(super) fn shared_mat(&self, mat: usize) -> Option<&PackBuf> {
        let at = mat.checked_sub(self.big.mats.len())?;
        let sx = self.big.moe.get(at / 2)?.shared()?;
        Some(if at % 2 == 0 { &sx.up } else { &sx.down })
    }
}

#[cfg(test)]
mod tests {
    use super::ours;

    /// Only a whole Hopper GPU's, of a whole matrix, where replies are not exact; and off by its switch.
    #[test]
    fn a_shared_experts_products_are_the_engines_on_a_whole_hopper_gpu_alone() {
        for i in 0..16 {
            let (hopper, even, sliced, off) = (i & 1 != 0, i & 2 != 0, i & 4 != 0, i & 8 != 0);
            assert_eq!(ours(hopper, even, sliced, off.then_some("0")), i == 1, "{hopper}, {even}, {sliced}, {off}");
        }
        assert!(ours(true, false, false, Some("1")));
    }
}
