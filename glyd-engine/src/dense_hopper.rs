//! The product of a step's 17 to `STEP_ROWS` rows, all of them rows that decode, by a whole matrix on Hopper (kernels/dense_hopper.cu): y [M, N] = x [M, K] W^T for the four-, five- and six-bit block layouts. The library's
//! products for as many rows decode the matrix into memory first or multiply by the tensor cores' older instruction; this one decodes into registers beside Hopper's own.
//!
//! The sums are not the older products' bits: each weight is the same bf16, but wgmma adds a row's terms in an order of its own. A row's bits are its own at any number of rows from 17 on, at every place among them, and
//! whatever the others hold. `--exact-replies` keeps the products that give a row the bits of its own pass (`Dyn::lin_exact`).

use crate::dev::{ArgsOf, Buf, ByArgs, Dev};
use crate::device::{CudaDevice, Device};
use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;
use glyd_gpu::pack::{INT4H_TAG, INT4_TAG, INT5_TAG, INT6_TAG};

/// The most rows of a step that take this product: its tile's.
pub const STEP_ROWS: usize = 64;

/// A block's threads, and the outputs it multiplies (kernels/dense_hopper.cu: `Form`).
const THREADS: u32 = 384;
const OUTPUTS: usize = 256;

/// A block's shared memory by layout: four, five and six bits, the exact four (the kernels' assertions hold them to these).
const STEP_SHARED: [u32; 4] = [138_496, 150_784, 163_072, 138_496];

/// The stages of 64 inputs that a block adds to its sums in a row: 2,048 inputs. The tensor cores round each addition towards zero, so the more of them in a row the more a sum leans that way.
/// So the sums of a wider matrix are begun anew every so many stages (kernels/dense_hopper.cu: `set_aside`).
const RUN: i32 = 32;

/// The most counts a product takes of `done`: one for each of its tiles (a group of outputs).
const COUNTS: usize = 1 << 16;

/// The kernels.
pub struct DenseHopper {
    // [as `STEP_SHARED`]
    steps: [ByArgs<ArgsOf<crate::kt::steprowsl4>>; 4],
    sms: u32,
}

/// Whether this product was measured on a GPU's class: a whole Hopper GPU. Measured 2026-12-25 on an H100 PCIe (114 processors) against the library's product and the few-row ones.
fn measured(cc: (i32, i32), sms: i32) -> bool {
    cc == (9, 0) && sms >= 114
}

/// Whether a step's rows by a matrix of `rows` rows and `cols` columns take this product: the shapes measured the faster, five of 3,840 to 30,720 rows in the four-bit layouts, each beside the older products at 17 to 64 rows. A
/// matrix of 512 rows was the slower one.
fn step_shape(rows: usize, cols: usize) -> bool {
    rows >= 1536 && cols >= 512 && rows.div_ceil(OUTPUTS) <= COUNTS
}

/// The blocks of a product on `sms` processors: one each, and no more than leave each eight stages. (All stages are shared alike, and who adds up a tile is found from the stages' numbers: a block without a share would be
/// waited for.)
fn step_blocks(sms: u32, rows: usize, cols: usize) -> u32 {
    sms.min((rows.div_ceil(OUTPUTS) * (cols / 64) / 8).max(1) as u32)
}

/// The number of the kernels' layout and the exponent its scales count from, of a pack they read.
fn layout(w: &Pack) -> Option<(usize, u32)> {
    let Words::Tiered { tiers, .. } = w.words else { return None };
    match tiers[0] >> 24 {
        INT4_TAG => Some((0, 0)),
        INT5_TAG => Some((1, 0)),
        INT6_TAG => Some((2, 0)),
        // (the scales' last four bits are split off as a number of their own, four binary places down: an exponent of at least 16 leaves it room)
        INT4H_TAG if tiers[1] >= 16 => Some((3, tiers[1])),
        _ => None,
    }
}

impl DenseHopper {
    /// The kernels where the GPU's class was measured; None elsewhere, and where a development build's GLYD_ENGINE_TILES=0 or GLYD_SKINNY names a step's products itself.
    pub fn load(dev: &Dev) -> Result<Option<DenseHopper>> {
        if !measured(dev.cc, dev.sms) || crate::tune!("GLYD_ENGINE_TILES").is_some_and(|v| v == "0") || crate::tune!("GLYD_SKINNY").is_some() {
            return Ok(None);
        }
        let steps = [
            dev.by_args::<crate::kt::steprowsl4>()?,
            dev.by_args::<crate::kt::steprowsl5>()?,
            dev.by_args::<crate::kt::steprowsl6>()?,
            dev.by_args::<crate::kt::steprowsl4h>()?,
        ];
        for (k, shared) in steps.iter().zip(STEP_SHARED) {
            k.allow_smem(shared)?;
        }
        Ok(Some(DenseHopper { steps, sms: dev.sms as u32 }))
    }

    /// The bytes of the workspace a product takes at most, where the blocks that share a tile add it up: two of a tile's sums a block, of the tile it ends and the one it begins.
    pub fn room(&self) -> usize {
        self.sms as usize * 2 * STEP_ROWS * OUTPUTS * 4
    }

    /// Whether a product of `m` rows by `w`, all of them rows that decode, is this one: a layout the kernels read, columns and rows in whole blocks of 64.
    pub fn takes_step(&self, w: &Pack, m: usize) -> bool {
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        (17..=STEP_ROWS).contains(&m) && layout(w).is_some() && rows.is_multiple_of(64) && cols.is_multiple_of(64) && step_shape(rows, cols)
    }

    /// y [m, rows] bf16 = x [m, cols] bf16 by `w`, which `takes_step` said yes to, in the library products' own workspace `ws` and counts `done`.
    ///
    /// # Safety
    /// The pack is live, `x` holds [m, cols] and `y` [m, rows]; `ws` has `room` bytes, `done` is `COUNTS` counts that are zero and are left so, and one stream runs the products that share them in turn.
    pub unsafe fn run_step(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        if !self.takes_step(w, m) || ws.bytes < self.room() || done.bytes < COUNTS * 4 {
            return err("a product of a step's rows that it does not take, or in a workspace too small for it");
        }
        let (Words::Tiered { blocks, .. }, Some((l, base))) = (&w.words, layout(w)) else {
            return err("a product of a step's rows of a layout it does not read");
        };
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        let map = CudaDevice::tensor_map(x, (cols as u64, m as u64, cols as u64 * 2), (64, STEP_ROWS as u32))?;
        let grid = step_blocks(self.sms, rows, cols);
        launch!(self.steps[l], [grid, 1, 1], [THREADS, 1, 1], smem STEP_SHARED[l], s; map, w.data, *blocks, base, y, rows as i32, cols as i32, m as i32, ws.ptr, done.ptr, RUN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every block has a stage at any size the engine meets, down to a matrix of one, and eight where there are so many; and the matrices that take the product.
    #[test]
    fn no_block_of_a_step_is_without_a_stage() {
        for (rows, cols) in [(64usize, 64usize), (256, 64), (512, 1024), (512, 4096), (1536, 512), (3840, 4096), (30720, 3840), (3840, 15360), (248_320, 2560)]
        {
            for sms in [114, 132] {
                let (stages, n) = (rows.div_ceil(OUTPUTS) * (cols / 64), step_blocks(sms, rows, cols) as usize);
                assert!(n >= 1 && n <= stages && n <= sms as usize && (n == 1 || stages / n >= 8), "{rows} x {cols}: {n} blocks for {stages} stages");
            }
        }
        assert_eq!([(512, 1024), (3840, 4096), (30720, 3840)].map(|(rows, cols)| step_blocks(114, rows, cols)), [4, 114, 114]);
        assert!(step_shape(3840, 4096) && step_shape(32768, 512) && step_shape(1536, 4096) && !step_shape(512, 4096));
    }

    /// The class measured is a whole Hopper GPU; its slices and every other class keep the products they had.
    #[test]
    fn only_the_class_that_was_measured() {
        assert!(measured((9, 0), 114) && measured((9, 0), 132));
        assert!(!measured((9, 0), 60) && !measured((8, 9), 142) && !measured((10, 0), 148) && !measured((12, 0), 168));
    }
}
