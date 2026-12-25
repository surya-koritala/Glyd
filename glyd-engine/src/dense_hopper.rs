//! The product of a pass of many rows by a whole matrix on Hopper (kernels/dense_hopper.cu): y [M, N] = x [M, K] W^T for the four-, five- and six-bit block layouts from `FROM` rows on, a prompt's pieces. The library's products
//! for such a pass decode the matrix into memory first and multiply it dense, or multiply by the tensor cores' older instruction; this one decodes into registers beside Hopper's own.
//!
//! The sums are not the older products' bits: each weight is the same bf16, but wgmma adds a row's terms in an order of its own. A row's last bits also depend on its place in the pass and on the
//! pass's length, for the matrix is cut between the GPU's processors at other columns in one tile of rows than in the next. What the other rows hold changes nothing, and neither does another run.
//! So a prompt read in other pieces, or behind other rows, can have other last bits; `--exact-replies` takes the products that rule this out (`Dyn::lin_exact`).

use crate::dev::{ArgsOf, Buf, ByArgs, Dev, KernelArgs};
use crate::device::{CudaDevice, Device};
use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;
use glyd_gpu::pack::{INT4H_TAG, INT4_TAG, INT5_TAG, INT6_TAG};

/// The fewest rows of a pass that takes this product: up to 64 it is a step's.
pub const FROM: usize = 65;

/// The least work of a product that takes it, in weights by rows: below that the library's packed product is the faster one, since a launch of this one takes some 25 us whatever it multiplies.
/// Of 304 products measured on an H100 PCIe (21 shapes of 2 to 118 million weights, 65 to 2,048 rows, four layouts) this border gave nine to the slower of the two by more than 5%.
const LEAST: usize = 1_800_000_000;

/// A block's threads, and the outputs it multiplies (kernels/dense_hopper.cu: `Form`).
const THREADS: u32 = 384;
const OUTPUTS: usize = 256;

/// A tile: its rows, and the blocks of a cluster that read them from memory together.
struct Tile {
    rows: usize,
    cluster: u32,
}
const TILES: [Tile; 3] = [Tile { rows: 128, cluster: 1 }, Tile { rows: 160, cluster: 1 }, Tile { rows: 176, cluster: 2 }];

/// A block's shared memory by layout (four, five and six bits, the exact four) and tile (the kernels' assertions hold them to these).
const SHARED: [[u32; 3]; 4] = [[194_816, 201_984, 218_368], [205_056, 210_176, 226_560], [215_296, 218_368, 198_912], [194_816, 201_984, 218_368]];

/// The stages of 64 inputs that a block adds to its sums in a row: 2,048 inputs. The tensor cores round each addition towards zero, so the more of them in a row the more a sum leans that way: over a real prompt's inputs a
/// matrix of 15,360 inputs added in the blocks' own shares leaned twice as far as by the library's product. A wider matrix has its sums begun anew every so many stages (kernels/dense_hopper.cu: `set_aside`).
const RUN: i32 = 32;

/// The most counts a product takes of `done`: one for each of its tiles (a cluster's blocks, a group of outputs, a tile of rows).
const COUNTS: usize = 1 << 16;

/// The kernels.
pub struct DenseHopper {
    // [as `SHARED`][`TILES`]
    kernels: [[ByArgs<ArgsOf<crate::kt::manyrows128l4>>; 3]; 4],
    /// The blocks of each tile's kernel that the GPU runs at once.
    blocks: [u32; 3],
}

/// Whether this product was measured on a GPU's class: a whole Hopper GPU. Measured 2026-12-25 on an H100 PCIe (114 processors) against the library's product.
fn measured(cc: (i32, i32), sms: i32) -> bool {
    cc == (9, 0) && sms >= 114
}

/// The tile (`TILES`) of a product of `m` rows by a matrix of `rows` rows and `cols` columns: the one that holds them in the fewest tiles, the smallest of those. By the smallest one alone for a matrix under 20 million
/// weights, whose shares a processor are short: there the larger ones were no faster.
fn tile(rows: usize, cols: usize, m: usize) -> usize {
    if rows * cols < 20_000_000 {
        return 0;
    }
    (0..TILES.len()).min_by_key(|&i| (m.div_ceil(TILES[i].rows), i)).unwrap_or(0)
}

/// The tiles of a product by tile `i`: of rows, by the outputs a cluster's blocks multiply.
fn tiles_of(i: usize, rows: usize, m: usize) -> usize {
    m.div_ceil(TILES[i].rows) * rows.div_ceil(OUTPUTS * TILES[i].cluster as usize)
}

/// Whether a product of `m` rows has the rows and the work for this one, and no more tiles than there are counts.
fn enough(rows: usize, cols: usize, m: usize) -> bool {
    let i = tile(rows, cols, m);
    m >= FROM && rows * cols * m >= LEAST && tiles_of(i, rows, m) * TILES[i].cluster as usize <= COUNTS
}

/// The clusters of a launch: as many as run at once, each with eight stages or more where the matrix has so many (a block with no stage at all would leave a tile's count open).
fn clusters(blocks: u32, i: usize, rows: usize, cols: usize, m: usize) -> u32 {
    (blocks / TILES[i].cluster).min((tiles_of(i, rows, m) * (cols / 64) / 8).max(1) as u32).max(1)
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

/// A layout's kernels, one a tile.
macro_rules! kernels {
    ($dev:ident, $($k:ident),+) => { [$($dev.by_args::<crate::kt::$k>()?),+] };
}

impl DenseHopper {
    /// The kernels where the GPU's class was measured; None elsewhere, and where a development build's GLYD_ENGINE_MANY_ROWS=0 keeps the older products.
    pub fn load(dev: &Dev) -> Result<Option<DenseHopper>> {
        if !measured(dev.cc, dev.sms) || crate::tune!("GLYD_ENGINE_MANY_ROWS").is_some_and(|v| v == "0") {
            return Ok(None);
        }
        let kernels = [
            kernels!(dev, manyrows128l4, manyrows160l4, manyrows176l4),
            kernels!(dev, manyrows128l5, manyrows160l5, manyrows176l5),
            kernels!(dev, manyrows128l6, manyrows160l6, manyrows176l6),
            kernels!(dev, manyrows128l4h, manyrows160l4h, manyrows176l4h),
        ];
        let sms = dev.sms as u32;
        let mut blocks = TILES.each_ref().map(|t| sms / t.cluster * t.cluster);
        for (k, shared) in kernels.iter().zip(SHARED) {
            for i in 0..TILES.len() {
                k[i].allow_smem(shared[i])?;
                let c = TILES[i].cluster;
                if c > 1 {
                    blocks[i] = blocks[i].min(k[i].max_clusters(blocks[i], THREADS, shared[i], c)? as u32 * c);
                }
            }
        }
        Ok(Some(DenseHopper { kernels, blocks }))
    }

    /// The bytes of the workspace a product takes at most, where the blocks that share a tile add it up: two of a tile's sums a block, of the tile it ends and the one it begins.
    pub fn room(&self) -> usize {
        TILES.iter().zip(self.blocks).map(|(t, b)| b as usize * 2 * t.rows * OUTPUTS * 4).max().unwrap_or(0)
    }

    /// Whether the kernels read `w`: a layout of theirs, columns and rows in whole blocks of 64. A pass of more than 64 rows by such a matrix is this product's or, where there is too little work for
    /// it, the library's packed one, never the dense product of the matrix unpacked first: that was the slower way at every count below some 384 rows where both were measured.
    pub fn reads(&self, w: &Pack) -> bool {
        layout(w).is_some() && (w.rows as usize).is_multiple_of(64) && (w.cols as usize).is_multiple_of(64)
    }

    /// The rows of the tile a product of `m` rows by `w` is made of: a row's bits are the same at every place of one tile, and may be others in the next.
    pub fn tile_rows(&self, w: &Pack, m: usize) -> usize {
        TILES[tile(w.rows as usize, w.cols as usize, m)].rows
    }

    /// Whether a product of `m` rows by `w` is this one.
    pub fn takes(&self, w: &Pack, m: usize) -> bool {
        self.reads(w) && enough(w.rows as usize, w.cols as usize, m)
    }

    /// y [m, rows] bf16 = x [m, cols] bf16 by `w`, which `takes` said yes to, in the library products' own workspace `ws` and counts `done`.
    ///
    /// # Safety
    /// The pack is live, `x` holds [m, cols] and `y` [m, rows]; `ws` has `room` bytes, `done` is `COUNTS` counts that are zero and are left so, and one stream runs the products that share them in turn.
    pub unsafe fn run(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        if ws.bytes < self.room() || done.bytes < COUNTS * 4 {
            return err("a product of many rows in a workspace too small for it");
        }
        let (Words::Tiered { blocks, .. }, Some((l, base))) = (&w.words, layout(w)) else { return err("a product of many rows of a layout it does not read") };
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        let i = tile(rows, cols, m);
        let (t, k, shared) = (&TILES[i], &self.kernels[l][i], SHARED[l][i]);
        let map = CudaDevice::tensor_map(x, (cols as u64, m as u64, cols as u64 * 2), (64, t.rows as u32 / t.cluster))?;
        let grid = clusters(self.blocks[i], i, rows, cols, m) * t.cluster;
        let (n, c, m) = (rows as i32, cols as i32, m as i32);
        if t.cluster == 1 {
            return launch!(k, [grid, 1, 1], [THREADS, 1, 1], smem shared, s; map, w.data, *blocks, base, y, n, c, m, ws.ptr, done.ptr, RUN);
        }
        let mut args = (map, w.data, *blocks, base, y, n, c, m, ws.ptr, done.ptr, RUN);
        crate::dev::kernel_for(k, &args).launch_clusters(grid, THREADS, shared, t.cluster, s, &mut KernelArgs::ptrs(&mut args))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass takes the fewest tiles that hold its rows, by the smallest tile of those; a small matrix the smallest one.
    #[test]
    fn a_pass_takes_the_fewest_tiles() {
        let of = |m| TILES[tile(30720, 3840, m)].rows;
        assert_eq!(
            [65, 128, 129, 160, 161, 256, 257, 320, 321, 352, 448, 512, 1024, 1188, 2048].map(of),
            [128, 128, 160, 160, 176, 128, 160, 160, 176, 176, 160, 176, 176, 176, 176]
        );
        assert_eq!(TILES[tile(3840, 4096, 1024)].rows, 128);
    }

    /// A small matrix takes this product from the row count on at which a launch's fixed cost is worth it, a large one from the first; up to 64 rows none does.
    #[test]
    fn a_product_of_little_work_stays_packed() {
        let from = |rows, cols| (1..=4096).find(|&m| enough(rows, cols, m));
        assert_eq!(
            [from(30720, 3840), from(8192, 3840), from(3840, 4096), from(2688, 4096), from(512, 4096)],
            [Some(65), Some(65), Some(115), Some(164), Some(859)]
        );
    }

    /// Every cluster has a stage, and a tile's count its place, at any size the engine meets.
    #[test]
    fn no_cluster_is_without_a_stage() {
        for (rows, cols) in [(64, 64), (512, 4096), (3840, 4096), (30720, 3840), (3840, 15360), (248_320, 2560)] {
            for m in [65, 128, 129, 176, 448, 512, 1024, 2048, 4096] {
                for i in 0..TILES.len() {
                    let stages = tiles_of(i, rows, m) * (cols / 64);
                    let n = clusters(114, i, rows, cols, m) as usize;
                    assert!(n >= 1 && n <= stages && n * TILES[i].cluster as usize <= 114, "{rows} x {cols}, {m} rows: {n} clusters for {stages} stages");
                }
            }
        }
    }

    /// The class measured is a whole Hopper GPU; its slices and every other class keep the products they had.
    #[test]
    fn only_the_class_that_was_measured() {
        assert!(measured((9, 0), 114) && measured((9, 0), 132));
        assert!(!measured((9, 0), 60) && !measured((8, 9), 142) && !measured((10, 0), 148) && !measured((12, 0), 168));
    }
}
