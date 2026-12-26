//! Products of 1 to 16 rows by a matrix of the block layouts on a whole Hopper GPU, a block a few whole outputs and all their columns (kernels/whole_rows.cu): no block waits for another's part of a sum. They take any whole
//! matrix, and are the engine's for the smaller ones (`shape`), which the tile of so many rows does not take (`first_rows`). Two ways to read the weights, with the same bits: the pack's codes, unpacked as they are
//! multiplied, and a copy of the matrix in bf16 made once at load, which takes two bytes a weight more of the GPU and is held only where the plan has room for it (`LoadPlan::copies`).

use super::{first_rows, first_shape, By, SkinnyKern, FIRST_ROWS, INT4, INT4H, INT5, INT6};
use crate::dev::{Buf, Dev};
use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;

/// How the weights are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reads {
    /// The pack's codes.
    Codes,
    /// The copy, for the matrices that have one; the codes of the others.
    Copy,
}

/// How these products run in this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Asked {
    pub reads: Reads,
    /// By every matrix they can take, in the tile's place too.
    pub all: bool,
}

/// How `switch` (GLYD_ENGINE_WHOLE_ROWS, a development build's) has them: 0, there are none, and the smaller matrices' are the library's; else a list of `copy` and `all`.
fn asked(switch: Option<&str>) -> Option<Asked> {
    let has = |word: &str| switch.is_some_and(|s| s.split(',').any(|w| w.trim() == word));
    (!has("0")).then_some(Asked { reads: if has("copy") { Reads::Copy } else { Reads::Codes }, all: has("all") })
}

/// `asked` of this process.
pub(crate) fn here() -> Option<Asked> {
    asked(crate::tune!("GLYD_ENGINE_WHOLE_ROWS").as_deref())
}

/// Whether the kernels take a whole matrix of `rows` rows and `cols` columns.
pub(super) fn reads(rows: usize, cols: usize) -> bool {
    first_shape(rows, cols) && rows % 64 == 0 && cols % 64 == 0
}

/// Whether a matrix of `rows` rows and `cols` columns has these products: a matter of its shape alone, never of how many rows are multiplied, so a row's bits are its own in every pass of up to 16. (The border is the one between
/// the tile and the library's products, `first_rows`; that between the tile and these is not measured yet: `skinnybench --whole-rows` has all of them beside one another.)
pub(crate) fn shape(rows: usize, cols: usize) -> bool {
    reads(rows, cols) && !first_rows(rows, cols)
}

/// The bytes of the copy of such a matrix.
pub(crate) fn copy_bytes(rows: usize, cols: usize) -> u64 {
    (rows * cols * 2) as u64
}

/// How a product is shared out: the outputs of a block (8, 16, 32 or 64), and its warps, which share its columns. The warps decide where a sum is cut, and so its bits; the outputs move none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cut {
    pub outputs: usize,
    pub warps: usize,
}

impl Cut {
    /// Whether the kernels have it: `__launch_bounds__` in kernels/whole_rows.cu.
    pub(super) fn made(self) -> bool {
        matches!(self.outputs, 8 | 16 | 32 | 64) && matches!(self.warps, 2 | 4 | 8 | 16) && (self.outputs <= 16 || self.warps <= 8)
    }

    /// The bytes of shared memory where a block's warps meet: four floats of a lane for each eight outputs.
    fn room(self) -> u32 {
        (self.warps * self.outputs / 8 * 32 * 16) as u32
    }
}

/// The cut of the product of `m` rows by a matrix of `rows` rows on a GPU of `sms` processors.
///
/// The warps are a matter of the matrix: as many as give a processor sixteen of them in all with blocks of 16 outputs, four at least. A launch of so few rows lasts as long as its warps wait for one another's instructions, or as
/// the memory takes to bring the weights, whichever is longer.
///
/// The outputs go by the rows. A word of the codes holds 16, and a matrix whose sixteens leave more than a quarter of the processors idle is cut in eights, for which each word is read twice. Every block reads all of x, so the
/// more rows there are the more outputs share them, as long as three quarters of the processors have a block.
pub(super) fn cut(rows: usize, m: usize, sms: i32) -> Cut {
    let sms = sms.max(1) as usize;
    let busy = |outputs: usize| 4 * (rows / outputs) >= 3 * sms;
    if !busy(16) {
        return Cut { outputs: 8, warps: 16 };
    }
    let warps = match (rows / 16).div_ceil(sms) {
        0 | 1 => 16,
        2 => 8,
        _ => 4,
    };
    let most = match m {
        0..=4 => 16,
        5..=8 => 32,
        _ => 64,
    };
    let outputs = [64, 32].into_iter().find(|&o| o <= most && busy(o) && Cut { outputs: o, warps }.made()).unwrap_or(16);
    Cut { outputs, warps }
}

/// The kernels, by the outputs of a block: 8, 16, 32, 64.
pub(super) struct WholeRows {
    /// Of the codes, by the layout: Int4, Int5, Int6, Int4H.
    codes: [[By<crate::kt::wholerows16l4>; 4]; 4],
    /// Of a copy.
    copied: [By<crate::kt::wholerows16c>; 4],
    /// What makes one, by the layout.
    copy: [By<crate::kt::wholecopy_l4>; 4],
}

impl WholeRows {
    pub(super) fn load(dev: &Dev) -> Result<WholeRows> {
        use crate::kt;
        macro_rules! four {
            ($($k:ident)*) => { [$(dev.by_args::<kt::$k>()?),*] };
        }
        Ok(WholeRows {
            codes: [
                four!(wholerows8l4 wholerows8l5 wholerows8l6 wholerows8l4h),
                four!(wholerows16l4 wholerows16l5 wholerows16l6 wholerows16l4h),
                four!(wholerows32l4 wholerows32l5 wholerows32l6 wholerows32l4h),
                four!(wholerows64l4 wholerows64l5 wholerows64l6 wholerows64l4h),
            ],
            copied: four!(wholerows8c wholerows16c wholerows32c wholerows64c),
            copy: four!(wholecopy_l4 wholecopy_l5 wholecopy_l6 wholecopy_l4h),
        })
    }
}

/// The place of the layout of `w` in the kernels' order, its scales and the base of the exact four-bit layout's.
fn layout_of(w: &Pack) -> Result<(usize, u64, u32)> {
    let Words::Tiered { blocks, tiers, .. } = w.words else { return err("the products of whole rows take the block words of the Int4, Int5 and Int6 layouts") };
    let layout = tiers[0] >> 24;
    match [INT4, INT5, INT6, INT4H].iter().position(|&l| l == layout) {
        Some(b) => Ok((b, blocks, if layout == INT4H { tiers[1] } else { 0 })),
        None => err(format!("the products of whole rows by a pack of layout {layout}")),
    }
}

impl SkinnyKern {
    /// Whether the kernels of whole rows are here and take `w`, a matrix of `whole` rows: the whole matrix here, in a block layout, of a shape they take.
    pub fn whole_reads(&self, w: &Pack, whole: usize) -> bool {
        self.whole.is_some() && SkinnyKern::takes(w) && w.rows as usize == whole && reads(whole, w.cols as usize)
    }

    /// Whether the products of 1 to `FIRST_ROWS` rows by such a matrix are these (`shape`), on the GPU class of the tile that takes the larger ones: never a matter of how many rows there are.
    pub fn whole_takes(&self, w: &Pack, whole: usize) -> bool {
        self.whole_reads(w, whole) && (self.whole_all || shape(whole, w.cols as usize) && !self.first_all && !self.small)
    }

    /// `gemv` of 1 to `FIRST_ROWS` rows by such a matrix (`wide`: y of floats, the sums as they are), its weights read from `copy` where it has one (`unpacked`). The same bits with either, and at any number of rows.
    ///
    /// # Safety
    /// As `gemv` (`gemv_wide`); `copy` is one of `w`, whose launch has been waited for or is on `s`; and neither the matrix's own bytes nor the copy are what the launch just before it on the stream writes
    /// (`Begins::Early` reads them before that one has ended).
    pub unsafe fn whole(&self, s: Stream, w: &Pack, copy: Option<u64>, x: u64, y: (u64, bool), m: usize) -> Result<()> {
        self.whole_cut(s, w, copy, x, y, m, cut(w.rows as usize, m, self.sms))
    }

    /// `whole` cut as `c` says.
    ///
    /// # Safety
    /// As `whole`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn whole_cut(&self, s: Stream, w: &Pack, copy: Option<u64>, x: u64, (y, wide): (u64, bool), m: usize, c: Cut) -> Result<()> {
        let fits = self.whole_reads(w, w.rows as usize) && (1..=FIRST_ROWS).contains(&m) && x % 4 == 0 && c.made();
        let Some(k) = self.whole.as_ref().filter(|_| fits) else {
            return err(format!(
                "a product of whole rows, {m} by {} x {}, {c:?}: a matrix they take, 1 to {FIRST_ROWS} rows aligned to 4 bytes",
                w.rows, w.cols
            ));
        };
        let (b, scales, base) = layout_of(w)?;
        let by = c.outputs.ilog2() as usize - 3;
        let (kernel, data, scales) = match copy {
            Some(at) => (&k.copied[by], at, 0),
            None => (&k.codes[by][b], w.data, scales),
        };
        let (early, told) = self.begins.as_launched();
        let grid = w.rows as u32 / c.outputs as u32;
        launch!(kernel, [grid, 1, 1], [32 * c.warps as u32, 1, 1], smem c.room(), early early, s; data, scales, x, y, w.rows as i32, w.cols as i32, m as i32, base, wide as i32, told)
    }

    /// The copy of `w` that `whole` reads, launched on `s`: the bf16 bits that its codes stand for, in the order the kernels take them.
    pub fn unpacked(&self, s: Stream, w: &Pack) -> Result<Buf> {
        let Some(k) = self.whole.as_ref().filter(|_| self.whole_reads(w, w.rows as usize)) else {
            return err(format!("a copy of a matrix of {} x {} that no product of whole rows reads", w.rows, w.cols));
        };
        let (b, scales, base) = layout_of(w)?;
        let out = Buf::new(copy_bytes(w.rows as usize, w.cols as usize) as usize)?;
        // SAFETY: the pack's live buffers, and a new one of the bytes the kernel writes: two for each weight.
        unsafe { launch!(k.copy[b], [w.rows as u32 / 64, 1, 1], [256, 1, 1], s; w.data, scales, out.ptr, w.cols as i32, base)? };
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smaller matrices have these products and the larger ones the tile's: every shape that takes either has exactly one, whatever the switch says of how the weights are read.
    #[test]
    fn a_matrix_has_the_tile_or_the_products_of_whole_rows() {
        for (rows, cols) in [(2048, 4096), (4096, 2048), (1024, 2048), (2048, 512), (256, 2048), (512, 2688), (1536, 8192), (2560, 2560), (8192, 1024)] {
            assert!(shape(rows, cols) && !first_rows(rows, cols), "{rows} x {cols}");
        }
        // (these the kernels take as well, and the tile has them)
        for (rows, cols) in [(2688, 4096), (12288, 2048), (30720, 3840), (3840, 15360), (8192, 3840), (3840, 4096), (248_320, 2560)] {
            assert!(reads(rows, cols) && !shape(rows, cols) && first_rows(rows, cols), "{rows} x {cols}");
        }
        // (neither: too small for any, or no whole blocks)
        for (rows, cols) in [(192, 8192), (512, 256), (2048, 544), (288, 2048)] {
            assert!(!reads(rows, cols) && !shape(rows, cols), "{rows} x {cols}");
        }
        let of = |reads, all| Some(Asked { reads, all });
        assert_eq!([None, Some("1"), Some("copy"), Some("0")].map(asked), [of(Reads::Codes, false), of(Reads::Codes, false), of(Reads::Copy, false), None]);
        assert_eq!([Some("all"), Some("all,copy")].map(asked), [of(Reads::Codes, true), of(Reads::Copy, true)]);
    }

    /// Whatever the rows, a matrix is cut among as many warps, which is what decides a sum's bits; every block of every cut is one the kernels have; every warp has columns, 512 being the fewest there are; and no cut leaves more
    /// than a quarter of the processors idle for the sake of the rows.
    #[test]
    fn a_product_of_whole_rows_is_cut_by_its_matrix() {
        for sms in [114, 132] {
            for rows in (256..=250_048).step_by(64) {
                let one = cut(rows, 1, sms);
                for m in 1..=FIRST_ROWS {
                    let c = cut(rows, m, sms);
                    assert!(c.made() && c.warps == one.warps && c.outputs >= one.outputs && rows % c.outputs == 0, "{m} by {rows} on {sms}: {c:?}");
                    assert!((4..=512 / 32).contains(&c.warps), "{m} by {rows} on {sms}: {c:?}");
                    assert!(c.outputs == 8 || 4 * (rows / c.outputs) >= 3 * sms as usize, "{m} by {rows} on {sms}: {c:?}");
                }
            }
        }
        let of = |rows, m| cut(rows, m, 132);
        let is = |outputs, warps| Cut { outputs, warps };
        assert_eq!([of(256, 1), of(1024, 16), of(2048, 4), of(2048, 16)], [is(8, 16), is(8, 16), is(16, 16), is(16, 16)]);
        assert_eq!([of(4096, 4), of(4096, 8), of(4096, 16)], [is(16, 8), is(32, 8), is(32, 8)]);
        assert_eq!([of(8192, 1), of(8192, 8), of(8192, 16), of(30_720, 1), of(30_720, 16)], [is(16, 4), is(32, 4), is(64, 4), is(16, 4), is(64, 4)]);
        assert_eq!((cut(2048, 1, 114), cut(2048, 16, 114)), (is(16, 8), is(16, 8)));
        assert_eq!((copy_bytes(2048, 4096), is(64, 4).room(), is(16, 16).room()), (16 << 20, 16 << 10, 16 << 10));
    }

    /// The blocks of a cut are within the kernels' `__launch_bounds__`: a block past it does not launch.
    #[test]
    fn the_blocks_of_whole_rows_are_within_their_bounds() {
        for by in ["l4", "l5", "l6", "l4h", "c"] {
            for outputs in [8, 16, 32, 64] {
                let name = format!("wholerows{outputs}{by}");
                let (_, bound) = crate::kt::BOUNDS.iter().find(|b| b.0 == name).unwrap_or_else(|| panic!("{name}: no bound"));
                let most = [2, 4, 8, 16].into_iter().filter(|&warps| Cut { outputs, warps }.made()).max();
                assert_eq!(bound.parse::<usize>().ok(), most.map(|w| 32 * w), "{name}");
            }
        }
    }

    /// What the kernels ask for before they wait is the model's own weights, never what a step writes: x and y come after `earlier_done` in the source.
    #[test]
    fn only_weights_are_read_before_the_wait() {
        let src = include_str!("../../kernels/whole_rows.cu");
        let body = &src[src.find("void body(").expect("the body")..];
        let (before, after) = body.split_at(body.find("earlier_done()").expect("its wait"));
        let first = before.rfind("Pair ahead[A];").expect("the loads before it");
        assert!(before[first..].contains("read.ask(") && !before[first..].contains("rows_of(") && after.contains("rows_of(ahead[i], i)"));
        assert!(!before.contains("y + at") && after.contains("y + at"));
    }
}
