//! The product of a pass of many rows by a whole matrix on Hopper (kernels/dense_hopper.cu): y [M, N] = x [M, K] W^T for the four-, five- and six-bit block layouts from `FROM` rows on, a prompt's pieces, and by tiles of its own (`run_step`) of a step's 17 to `STEP_ROWS`; and for the lossless 12-bit one where a development build asks for it (`many_lossless`). The library's products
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

/// The least work of a product that takes it, in weights by rows: below that the library's packed product is the faster one, since a launch of this one takes a time of its own whatever it multiplies.
/// Of 304 products measured on an H100 PCIe (21 shapes of 2 to 118 million weights, 65 to 2,048 rows, four layouts) this border gave nine to the one that was clearly the slower.
const LEAST: usize = 1_800_000_000;

/// The fewest weights of a matrix that takes this product where one tile of 160 or 176 rows holds the pass and one of 128 does not (`one_tile`), whatever the work: those of `FED_LEAST`, by whose tiles the same matrices have a step's rows
/// up to 128. A step of more rows runs in 144, 160 or 176 (`Dyn::steps_between`), and by the work alone a matrix of ten million weights would go back to the library's product there.
const ONE_LEAST: usize = FED_LEAST;

/// A block's threads, and the outputs it multiplies (kernels/dense_hopper.cu: `Form`; those of a tall tile are its own, `Tile::outputs`).
const THREADS: u32 = 384;
const OUTPUTS: usize = 256;

/// The same for the lossless 12-bit layout, by the first `LOSSLESS_TILES` tiles: the fewest rows that take it, the least work, and a block's shared memory. The borders are the other layouts'. This product is a development build's
/// alone there (`many_lossless`), and up to `LOSSLESS_BEFORE` rows only beside the layout's tiles of a few rows (`skinny::few_lossless`): the library's own product of up to 1,024 rows decodes into registers beside Hopper's
/// instruction too, and it was the faster one at all but one of 27 to 39 shapes at each of 129, 160, 256, 512 and 1,024 rows (H100 PCIe, 2026-12-25).
const LOSSLESS_FROM: usize = FROM;
const LOSSLESS_BEFORE: usize = 128;
const LOSSLESS_LEAST: usize = 1_800_000_000;
const LOSSLESS_TILES: usize = 2;
const LOSSLESS_SHARED: [u32; LOSSLESS_TILES] = [200_960, 229_632];

/// A tile: its rows, the outputs a block makes of them, the rows of one copy to a block's memory, and the blocks of a cluster that read them from memory together.
struct Tile {
    rows: usize,
    outputs: usize,
    copy: u32,
    cluster: u32,
}
const TILES: [Tile; 7] = [
    Tile { rows: 128, outputs: OUTPUTS, copy: 128, cluster: 1 },
    Tile { rows: 160, outputs: OUTPUTS, copy: 160, cluster: 1 },
    Tile { rows: 176, outputs: OUTPUTS, copy: 88, cluster: 2 },
    Tile { rows: 256, outputs: OUTPUTS / 2, copy: 128, cluster: 1 },
    Tile { rows: 256, outputs: OUTPUTS / 2, copy: 128, cluster: 2 },
    Tile { rows: 192, outputs: OUTPUTS / 2, copy: 96, cluster: 1 },
    Tile { rows: 192, outputs: OUTPUTS / 2, copy: 96, cluster: 2 },
];

/// The tall tile among them (kernels/dense_hopper.cu, `TALL`): the weights a block makes serve twice the rows. The lossless layout has none.
const TALL: usize = 3;

/// The same tile by pairs of blocks that read their rows from memory together, half of them each.
const PAIRS: usize = 4;

/// Those two of 192 rows, in their place for a pass of no more (`cut`): a tile costs its whole time however few rows it holds, and a step of 129 to 192 rows is filled up to 192. Such a pass has the bits it has in the tile of
/// 256, for as many blocks cut the matrix at the same columns. A step of 192 rows of a model of 30 billion weights, at four and six bits, took 36.0 ms with them and 41.3 without,
/// and at five bits 37.2 and 41.2 (H100 PCIe, 2026-12-30).
const TALL_192: usize = 5;
const PAIRS_192: usize = 6;

/// The layouts, as `SHARED`'s, whose passes take them: those that were timed. A development build's GLYD_ENGINE_TILE_192=1: all, 0: none.
const TIMED_192: [bool; 4] = [true, true, true, false];

/// `TIMED_192`, or what GLYD_ENGINE_TILE_192 names in its place.
fn cuts(word: Option<&str>) -> [bool; 4] {
    match word {
        Some("0") => [false; 4],
        Some("1") => [true; 4],
        _ => TIMED_192,
    }
}

/// The tile that a pass of `m` rows takes in the place of tile `i`, in a layout that has the ones of 192 rows.
fn cut(i: usize, m: usize) -> usize {
    match i {
        TALL if m <= TILES[TALL_192].rows => TALL_192,
        PAIRS if m <= TILES[PAIRS_192].rows => PAIRS_192,
        i => i,
    }
}

/// The most inputs of a pass, rows by columns, that they read: about as many as the GPU's second-level cache holds. Of 23.6 million (3,840 x 15,360 at 1,536 rows, exact four bits) they were the faster, of 31.5 the tile of 176,
/// which reads them half as often. (H100 PCIe, 2026-12-26: 81 products at 177 to 2,048 rows, a launch alone.)
const PAIRS_INPUTS: usize = 24_000_000;

/// The place in `SHARED` of the exact four-bit layout, whose weights cost the most to make. In it the pairs were the fastest tile or level with it at 41 products
/// of 16 to 118 million weights, all but the one past `PAIRS_INPUTS`. In the others the matrices of fewer than `TALL_LARGE` weights lost by them more often than they gained, and the larger ones gained for one tile alone.
const EXACT: usize = 3;

/// The tile that a cluster's blocks read together.
const CLUSTERED: usize = 2;

/// A matrix of so many weights takes the tall tile for up to `TALL_LONGEST` rows only: at 1,024 rows the tile of 176 was the faster one there by a little, and at 512 the slower (30,720 x 3,840, exact four bits; H100 PCIe,
/// 2026-12-26). The smaller ones timed beside it, 16 to 59 million weights, were faster by the tall one at 256, 512 and 1,024 rows.
/// The largest take it for one tile of it alone (`TALL_LARGEST`): at 512 rows that of 176 was the faster for matrices of 133, 266, 352 and 636 million weights (two cards, the first two on both) and the slower for that of 118.
const TALL_LARGE: usize = 100_000_000;
const TALL_LONGEST: usize = 512;
const TALL_LARGEST: usize = 125_000_000;

/// From so many rows, past the most of one other tile, up to `TALL_LONGEST` a matrix of fewer weights takes the tall tile wherever its tiles have no more room than those of 128 rows would: at 449 and 465 rows two
/// of them were as fast as three of 160 rows, whose room is the smaller, or faster, for the nine matrices of 27 to 59 million weights that were timed, and slower for the larger ones (H100 PCIe, 2026-12-26). The first number of
/// rows is not later: at 177 and 193 rows the tiles of 128 were the faster for matrices of 3,840 columns in the exact layout, and the slower by more for nearly all others; from 209 on the tall one was ahead for every matrix.
const TALL_TWO: usize = 177;

/// The most inputs of a pass, rows by columns, that the tall tile reads. Its tiles have half the outputs and no cluster shares their copies, so a pass's inputs are read twice as often as by the tiles of 128 and 160 rows
/// and four times as often as by that of 176. That costs nothing while they lie in the GPU's second-level cache beside the weights; past it every tile waits for the GPU's memory. On an H100 PCIe (2026-12-26, eight shapes
/// at up to 2,048 rows, four layouts) the tall tile was the faster one or level up to 16.8 MB of inputs, a little slower from 20 on, and by far the slower from 41 on. A small matrix takes the tile of 176 past them, for the
/// same reason: 2,560 by 6,144 at 2,048 rows was faster by it than by the tall one, and that faster than by those of 128 and 160.
const TALL_INPUTS: usize = 9_000_000;

/// The most rows of a head's launch (`DenseHopper::run_wide`): the first tile's.
pub const HEAD_ROWS: usize = TILES[0].rows;

/// A block's shared memory by layout (four, five and six bits, the exact four) and tile (the kernels' assertions hold them to these).
const SHARED: [[u32; TILES.len()]; 4] = [
    [194_816, 201_984, 218_368, 218_368, 218_368, 169_216, 169_216],
    [205_056, 210_176, 226_560, 222_464, 222_464, 173_312, 173_312],
    [215_296, 218_368, 198_912, 226_560, 226_560, 177_408, 177_408],
    [194_816, 201_984, 218_368, 218_368, 218_368, 169_216, 169_216],
];

/// The product of a step's 17 to `STEP_ROWS` rows (kernels/dense_hopper.cu, `STEP_ROWS`): its rows, and a block's shared memory as `SHARED`'s layouts. Its blocks have `THREADS` threads and `OUTPUTS` outputs, one a processor.
pub const STEP_ROWS: usize = 64;
const STEP_SHARED: [u32; 4] = [138_496, 150_784, 163_072, 138_496];
const LOSSLESS_STEP_SHARED: u32 = 215_296;

/// The same product by tiles of as many rows as a step has (kernels/step_hopper.cu), 17 to the last of these: the tiles' rows, and a block's shared memory as `SHARED`'s layouts.
pub const STEP_TILES: [usize; 3] = [32, 64, 128];
const STEP_TILES_SHARED: [[u32; 3]; 4] = [[61_504, 94_272, 159_808], [67_648, 100_416, 165_952], [73_792, 106_560, 172_096], [61_504, 94_272, 159_808]];

/// The products of `FED_FROM` rows to the last of these, by the matrices that `fed_take` names, by tiles of 128 outputs and two blocks a processor, each with a thread that feeds it (kernels/fed_hopper.cu): the tiles' rows, a
/// block's shared memory as `SHARED`'s layouts, and a tile's outputs.
pub const FED_TILES: [usize; 4] = [32, 64, 96, 128];
const FED_SHARED: [[u32; 4]; 4] =
    [[44_288, 68_864, 98_048, 101_632], [48_384, 72_960, 103_168, 105_728], [52_480, 77_056, 108_288, 109_824], [44_288, 68_864, 98_048, 101_632]];
const FED_OUTPUTS: usize = 128;

/// Those of them that an LM head's rows have as well, their sums left as they are (`Leaves::Sums`), and whether they were read to be the faster ones for a head of four, five and six bits (`SHARED`'s layouts). Of three heads of six
/// bits, 131,072 to 248,320 outputs over 2,560 to 6,656 columns (H100 PCIe, 2026-12-26), each was the faster by them at 17, 32, 48 and 64 rows than by the tile that all processors share; at 65 to 128 rows neither they nor the
/// product of many rows was throughout. No head of four or five bits was timed.
pub const FED_HEADS: [usize; 2] = [32, 64];
const FED_HEADS_FASTER: [bool; 3] = [false, false, true];

/// The matrices whose products are those tiles': of so many weights at least and at most. Of 19 matrices of four families, 8 to 266 million weights, at 65, 80, 96, 97, 112 and 128 rows (H100 PCIe, 2026-12-26), all but one
/// product were the faster ones by these tiles than by the product of many rows or the library's, and that one was as fast. The smallest and the largest of the 19 are the borders: nothing past them was timed, and no LM head
/// is among them.
const FED_LEAST: usize = 8_000_000;
const FED_MOST: usize = 270_000_000;

/// The same at up to `STEP_ROWS` rows, where `StepTiles` have the smaller ones: of four matrices of one family, 16 to 118 million weights, at 64 rows (the same card and day), the three from 31 million on were the faster ones by
/// the tiles that a thread feeds, and the smallest was as fast by either. So a row of a matrix past this border has the same bits beside any number of rows from 16 to 127 in the exact layout, and in the others, whose sums are begun anew more often up to `STEP_ROWS`
/// (`fed_run`), beside any from 16 to 63 and any from 64 on; as one of a smaller matrix has.
const FED_LEAST_FEW: usize = 28_000_000;

/// The fewest rows of a product by them, one more than `few_rows` and the tile of 1 to 16 rows take.
const FED_FROM: usize = 17;

/// Which kernels make the products of 17 to `STEP_ROWS` rows on a whole Hopper GPU, a step's and those of a prompt's pass of so few: `Tiles`, the faster ones for every shape timed (eight of 512 to 30,720 rows, four bits with
/// exact scales and with bf16 ones, 17 to 64 rows; H100 PCIe, 2026-12-26). The others are a development build's, to read them. (A head's rows, and the products that only make guesses where the model's are the library's, have `Anew`'s
/// tile: `SkinnyKern::head_takes`, `SkinnyKern::guesses_take`. So has a shared expert whose products go beside the experts': `Dyn::keeps_the_tile`.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Steps {
    Library,
    /// These kernels' (`DenseHopper::run_step`).
    Own,
    /// Those of kernels/step_hopper.cu, a tile of as many rows as the step has (`StepTiles`).
    Tiles,
    /// The tile that Ada's processors share (`SkinnyKern::tile`).
    Shared,
    /// That tile with its sums begun anew every 512 inputs, for the block layouts: the library's product, with 880 inputs in a row where the tile had 1,760, leaned by less. The lossless layout keeps the library's, which was the
    /// faster one at 64 rows of nearly every shape, and so does a matrix too small for the tile of 1 to 16 rows.
    Anew,
    /// The tile of 1 to 16 rows (`SkinnyKern::first`), in launches of so many: a row then has the same bits at every number of rows up to 64.
    First,
}

impl Steps {
    /// `Tiles`, or what a development build's GLYD_ENGINE_STEP_ROWS asks for, to read each.
    pub fn asked() -> Steps {
        Steps::of(crate::tune!("GLYD_ENGINE_STEP_ROWS").as_deref())
    }

    /// `tiles`, `own`, `shared`, `anew` or `first`; `wide`: `tiles`, up to the last of `STEP_TILES`; `narrow`: `tiles`, without the ones that a thread feeds (`FedTiles`), `past`: with those from `FROM` rows on alone, and `fed`:
    /// for every matrix; `uneven` and `fed-uneven`: `tiles` with a fault put in by hand (`StepTiles`, `FedTiles`); any other word, 0 for one, the library's (`null`: `Steps::null`).
    pub fn of(word: Option<&str>) -> Steps {
        match word {
            None | Some("tiles" | "wide" | "narrow" | "past" | "fed" | "uneven" | "fed-uneven") => Steps::Tiles,
            Some("anew") => Steps::Anew,
            Some("own") => Steps::Own,
            Some("shared") => Steps::Shared,
            Some("first") => Steps::First,
            Some(_) => Steps::Library,
        }
    }

    /// Whether a pass of `m` rows, a step's or a prompt's, is to have the control: GLYD_ENGINE_STEP_ROWS=null, the library's product with a row's sum cut in other parts (`fold::linear_in_fewer_blocks`), by which a reading of replies is judged
    /// itself. All else is as with the library's.
    #[cfg(feature = "dev")]
    pub fn null(m: usize) -> bool {
        static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        (17..=STEP_ROWS).contains(&m) && *ASKED.get_or_init(|| crate::tune!("GLYD_ENGINE_STEP_ROWS").as_deref() == Some("null"))
    }
}

/// The stages of 64 inputs that a block adds to its sums in a row: 2,048 inputs. The tensor cores round each addition towards zero, so the more of them in a row the more a sum leans that way.
/// So the sums of a wider matrix are begun anew every so many stages (kernels/dense_hopper.cu: `set_aside`).
const RUN: i32 = 32;

/// Whether a prompt's products of many rows take their newer order (`DenseHopper`'s `deals`, `together`, `copied` and `anew`): a development build that asks for it, GLYD_ENGINE_MANY_NEWER=1. Off as it comes: the first two
/// parts move the last bits of a prompt's scores.
pub(crate) fn many_newer(word: Option<&str>) -> bool {
    word == Some("1")
}

/// The same for a prompt's products of many rows in their newer order (`many_newer`): 4,096 inputs, so that most matrices' sums are never set aside, and those of 15,360 inputs three times. Twice `RUN` leans by twice as much, which is
/// still some millionths of a sum where its rounding to 16 bits is up to some thousandths.
const MANY_RUN: i32 = 64;

/// The same for a head's sums (`DenseHopper::run_wide`): 512 inputs, where the products of a head's fewer rows add 256 to 832 in a row, by its width. A head's sums go out as they are, so that a lean stays in the scores
/// that a layer's rounding to 16 bits would drown.
pub(crate) const HEAD_RUN: i32 = 8;

/// The same for the tiles that a thread feeds (`FedTiles`), a tile of `by` rows: as a prompt's products of many rows have it, and 1,024 inputs at up to `STEP_ROWS` rows by a layout that has a scale of its own for each group of
/// weights (all but the `exact` one). There they stand for `StepTiles`, whose sums are begun anew every 512, and on a model's own inputs a sum by those layouts leaned further from the exact one after 2,048 than a product that
/// takes another's place may. Or after as many inputs as a development build's GLYD_ENGINE_STEP_ANEW names (`word`: a power of two from 64 on, or 0 for never), to read one beside the other. None for a word that is neither.
pub(crate) fn fed_run(word: Option<&str>, by: usize, exact: bool) -> Option<i32> {
    let Some(word) = word else { return Some(if by <= STEP_ROWS && !exact { RUN / 2 } else { RUN }) };
    let inputs: i32 = word.parse().ok()?;
    // (the kernel takes no other number: it asks for a stage's remainder by a mask, and by 0 less 1 no stage but the first has none)
    (inputs == 0 || inputs >= 64 && inputs.count_ones() == 1).then_some(inputs / 64)
}

/// The same for a prompt's many rows: `RUN`, `MANY_RUN` in their `newer` order, or as GLYD_ENGINE_MANY_ANEW names it to a development build (2048: as often as before).
pub(crate) fn many_run(word: Option<&str>, newer: bool) -> Option<i32> {
    // (this kernel counts the stages down and divides by their number once a tile: for never, more than a matrix has)
    if word.is_none() {
        Some(if newer { MANY_RUN } else { RUN })
    } else {
        // (a run that is asked for is the same whatever the rows and the layout)
        fed_run(word, 0, true).map(|run| if run == 0 { 1 << 20 } else { run })
    }
}

/// Where a product's sums go: to `y`, as they are (`wide`: floats) or rounded to 16 bits, each begun anew every `run` stages.
#[derive(Clone, Copy)]
struct Out {
    y: u64,
    wide: bool,
    run: i32,
}

/// The most counts a product takes of `done`: one for each of its tiles (a cluster's blocks, a group of outputs, a tile of rows).
const COUNTS: usize = 1 << 16;

/// A layout's kernels, one a tile.
macro_rules! kernels {
    ($dev:ident, $($k:ident),+) => { [$($dev.by_args::<crate::kt::$k>()?),+] };
}

/// The products of 17 rows and more by a tile of as many rows (kernels/step_hopper.cu). A row has the same bits in every tile and beside any number of rows: the matrix is cut alike for all of them, and a row's sum has one order.
struct StepTiles {
    // [as `SHARED`][`STEP_TILES`]
    kernels: [[ByArgs<ArgsOf<crate::kt::steptile32l4>>; 3]; 4],
    /// The most rows of a product by them: `STEP_ROWS`. The last tile lost to the products of many rows on the largest matrices and to the library's on the smallest (H100 PCIe, 2026-12-26); GLYD_ENGINE_STEP_ROWS=wide (a development
    /// build's) has it all the same.
    most: usize,
    /// Whether they begin early in a pass of any number of rows (`device::early_in_any_pass`). GLYD_ENGINE_STEP_EARLY=0 (a development build's): as every other launch does.
    early: bool,
    /// A fault put in by hand, which a check of a row's bits must see (GLYD_ENGINE_STEP_ROWS=uneven, a development build's): the smallest tile begins its sums anew half as often as the others.
    uneven: bool,
}

impl StepTiles {
    fn load(dev: &Dev) -> Result<StepTiles> {
        let kernels = [
            kernels!(dev, steptile32l4, steptile64l4, steptile128l4),
            kernels!(dev, steptile32l5, steptile64l5, steptile128l5),
            kernels!(dev, steptile32l6, steptile64l6, steptile128l6),
            kernels!(dev, steptile32l4h, steptile64l4h, steptile128l4h),
        ];
        for (l, kernels) in kernels.iter().enumerate() {
            for (t, k) in kernels.iter().enumerate() {
                k.allow_smem(StepTiles::shared(l, t))?;
            }
        }
        let word = crate::tune!("GLYD_ENGINE_STEP_ROWS");
        let is = |w: &str| word.as_deref() == Some(w);
        let most = if is("wide") { STEP_TILES[STEP_TILES.len() - 1] } else { STEP_ROWS };
        Ok(StepTiles { kernels, most, early: crate::tune!("GLYD_ENGINE_STEP_EARLY").as_deref() != Some("0"), uneven: is("uneven") })
    }

    /// The tile of `m` rows: the smallest that holds them.
    fn tile(m: usize) -> Option<usize> {
        STEP_TILES.iter().position(|&rows| (1..=rows).contains(&m))
    }

    /// The shared memory a launch asks for: what the kernel has, and where three blocks of that would fit a processor that is to run two, so much that they do not. A launch that begins beside one that still runs has its
    /// blocks where there is room first, and would have three on some processors and one or none on others.
    fn shared(l: usize, t: usize) -> u32 {
        STEP_TILES_SHARED[l][t].max(76 * 1024)
    }

    /// The blocks of a launch by tile `t` for so many runs (`step_blocks`): two a run and a processor, or one that makes both halves of its run's outputs where the tile has more rows than two blocks' registers hold.
    fn grid(t: usize, runs: u32) -> u32 {
        if STEP_TILES[t] <= 64 {
            2 * runs
        } else {
            runs
        }
    }

    /// The bytes of the blocks' parts of the tiles that several share: two of each block's for each half.
    fn room(t: usize, runs: u32) -> usize {
        runs as usize * 2 * 2 * STEP_TILES[t] * OUTPUTS / 2 * 4
    }
}

/// What a fed tile leaves of a product (kernels/fed_hopper.cu).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaves {
    /// The product in bf16.
    Product,
    /// An LM head's: its sums as they are, a float each, begun anew as often as a head's other products begin theirs (`HEAD_RUN`).
    Sums,
    /// What `Sums` round to, for a check.
    #[cfg(feature = "dev")]
    SumsRounded,
}

/// The products of 17 rows and more by the matrices that `fed_take` names (kernels/fed_hopper.cu). A row has the same bits in every tile whose sums are begun anew after as many inputs (`run_of`) and beside any number of rows
/// there, as by `StepTiles`; they are not the bits it has there.
struct FedTiles {
    // [as `SHARED`][`FED_TILES`]
    kernels: [[ByArgs<ArgsOf<crate::kt::fedtile96l4>>; FED_TILES.len()]; 4],
    /// The fewest rows of a product by them: 17. GLYD_ENGINE_STEP_ROWS=past (a development build's) leaves those of up to `STEP_ROWS` to `StepTiles`.
    from: usize,
    /// Every matrix has them, not only the ones they were the faster for (GLYD_ENGINE_STEP_ROWS=fed, a development build's).
    all: bool,
    /// As `StepTiles::early`.
    early: bool,
    /// The stages after which a sum is begun anew (`fed_run`), as `kernels`.
    runs: [[i32; FED_TILES.len()]; 4],
    /// A fault put in by hand, which a check of a row's bits must see (GLYD_ENGINE_STEP_ROWS=fed-uneven, a development build's): every other tile, from the smallest on, begins its sums anew half as often as the one after it.
    uneven: bool,
    /// For four, five and six bits those of an LM head's rows, by `FED_HEADS`: the sums as they are.
    heads: [[ByArgs<ArgsOf<crate::kt::fedhead64l6>>; FED_HEADS.len()]; 3],
    whose: HeadRows,
}

/// Whose rows a head makes by those tiles (`fed_head_takes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadRows {
    Nobodys,
    /// Those that only make guesses, a draft head's or a draft model's.
    Guesses,
    /// The model's own too, whose sums are then others in their last bits than by the tile that all processors share.
    All,
}

impl HeadRows {
    /// The guesses', unless a development build's GLYD_ENGINE_HEAD_FED says 0, nobody's, or 1, all.
    fn asked(word: Option<&str>) -> HeadRows {
        match word {
            Some("0") => HeadRows::Nobodys,
            Some("1") => HeadRows::All,
            _ => HeadRows::Guesses,
        }
    }

    /// Whether they are so; `guess`: they only make guesses.
    fn take(self, guess: bool) -> bool {
        self == HeadRows::All || guess && self == HeadRows::Guesses
    }
}

impl FedTiles {
    /// The kernels, or None where a development build's GLYD_ENGINE_STEP_ROWS leaves these rows to `STEP_TILES` and the products of many rows (`narrow`) or to `STEP_TILES` alone (`wide`).
    fn load(dev: &Dev) -> Result<Option<FedTiles>> {
        let word = crate::tune!("GLYD_ENGINE_STEP_ROWS");
        let is = |w: &str| word.as_deref() == Some(w);
        if is("narrow") || is("wide") {
            return Ok(None);
        }
        let anew = crate::tune!("GLYD_ENGINE_STEP_ANEW");
        let runs = FedTiles::runs(anew.as_deref());
        let Some(runs) = runs else {
            return err(format!("GLYD_ENGINE_STEP_ANEW={}: the inputs of a sum, a power of two from 64 on, or 0", anew.unwrap_or_default()));
        };
        let kernels = [
            kernels!(dev, fedtile32l4, fedtile64l4, fedtile96l4, fedtile128l4),
            kernels!(dev, fedtile32l5, fedtile64l5, fedtile96l5, fedtile128l5),
            kernels!(dev, fedtile32l6, fedtile64l6, fedtile96l6, fedtile128l6),
            kernels!(dev, fedtile32l4h, fedtile64l4h, fedtile96l4h, fedtile128l4h),
        ];
        let heads = [kernels!(dev, fedhead32l4, fedhead64l4), kernels!(dev, fedhead32l5, fedhead64l5), kernels!(dev, fedhead32l6, fedhead64l6)];
        for (l, kernels) in kernels.iter().enumerate() {
            for (t, k) in kernels.iter().enumerate() {
                k.allow_smem(FedTiles::shared(l, t))?;
            }
            // (a head's tiles are the first of those, and their blocks have the same memory)
            for (t, k) in heads.get(l).into_iter().flatten().enumerate() {
                k.allow_smem(FedTiles::shared(l, t))?;
            }
        }
        let early = crate::tune!("GLYD_ENGINE_STEP_EARLY").as_deref() != Some("0");
        Ok(Some(FedTiles {
            kernels,
            from: if is("past") { FROM } else { FED_FROM },
            all: is("fed") || is("fed-uneven"),
            early,
            runs,
            uneven: is("fed-uneven"),
            heads,
            whose: HeadRows::asked(crate::tune!("GLYD_ENGINE_HEAD_FED").as_deref()),
        }))
    }

    /// `fed_run` of each kernel; the exact layout is the last (`layout`).
    fn runs(word: Option<&str>) -> Option<[[i32; FED_TILES.len()]; 4]> {
        let mut runs = [[0; FED_TILES.len()]; 4];
        for (l, runs) in runs.iter_mut().enumerate() {
            for (run, by) in runs.iter_mut().zip(FED_TILES) {
                *run = fed_run(word, by, l == 3)?;
            }
        }
        Some(runs)
    }

    /// Whether a product of `m` rows by a matrix of `rows` rows and `cols` columns is by these.
    fn take(&self, rows: usize, cols: usize, m: usize) -> bool {
        m >= self.from && fed_take(rows, cols, m, self.all)
    }

    /// The shared memory a launch asks for, as `StepTiles::shared`: so much that two blocks fit a processor and no third.
    fn shared(l: usize, t: usize) -> u32 {
        FED_SHARED[l][t].max(76 * 1024)
    }

    /// The bytes of the blocks' parts of the tiles that several share: two of each block's.
    fn room(t: usize, blocks: u32) -> usize {
        blocks as usize * 2 * FED_TILES[t] * FED_OUTPUTS * 4
    }

    /// `DenseHopper::run_step` in so many blocks.
    ///
    /// # Safety
    /// As there.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run(&self, s: Stream, w: &Pack, x: u64, (y, leaves): (u64, Leaves), m: usize, grid: u32, ws: &Buf, done: &Buf) -> Result<()> {
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        let (Words::Tiered { blocks, .. }, Some((l, base)), Some(t)) = (&w.words, layout(w), FED_TILES.iter().position(|&rows| m <= rows)) else {
            return err("a product of a step's rows by a tile that a thread feeds: a layout it does not read, or too many rows");
        };
        // (the kernel's shares of a matrix, all its stages by the blocks, are reckoned in 32 bits)
        let shares = rows.div_ceil(FED_OUTPUTS) * (cols / 64) * grid as usize;
        if rows.div_ceil(FED_OUTPUTS) > COUNTS || shares > u32::MAX as usize || ws.bytes < FedTiles::room(t, grid) || done.bytes < COUNTS * 4 {
            return err("a product of a step's rows by a tile that a thread feeds in a workspace too small for it");
        }
        let map = CudaDevice::tensor_map(x, (cols as u64, m as u64, cols as u64 * 2), (64, FED_TILES[t] as u32))?;
        let run = self.runs[l][t] * if self.uneven && t % 2 == 0 { 2 } else { 1 };
        // (early as `run_step`'s: two of its blocks fit a processor and no third)
        let _early = self.early.then(crate::device::early_in_any_pass);
        let (grid, shared, n, c, m) = ([grid, 1, 1], FedTiles::shared(l, t), rows as i32, cols as i32, m as i32);
        match leaves {
            Leaves::Product => {
                launch!(self.kernels[l][t], grid, [256, 1, 1], smem shared, early true, s; map, w.data, *blocks, base, y, n, c, m, ws.ptr, done.ptr, run)
            }
            #[cfg(feature = "dev")]
            Leaves::SumsRounded => {
                launch!(self.kernels[l][t], grid, [256, 1, 1], smem shared, early true, s; map, w.data, *blocks, base, y, n, c, m, ws.ptr, done.ptr, HEAD_RUN)
            }
            Leaves::Sums => {
                let Some(k) = self.heads.get(l).and_then(|h| h.get(t)) else {
                    return err("a head's rows by a tile that a thread feeds: a layout or a number of rows without one");
                };
                launch!(k, grid, [256, 1, 1], smem shared, early true, s; map, w.data, *blocks, base, y, n, c, m, ws.ptr, done.ptr, HEAD_RUN)
            }
        }
    }

    /// The most rows of a product by `w` that is by these and has the bits a row has beside `m` of them.
    fn most(&self, w: &Pack, m: usize) -> Option<usize> {
        let runs = self.runs[layout(w)?.0];
        let own = runs[FED_TILES.iter().position(|&by| m <= by)?];
        FED_TILES.into_iter().zip(runs).rev().find(|&(by, run)| run == own && self.take(w.rows as usize, w.cols as usize, by)).map(|(by, _)| by)
    }
}

/// The kernels.
pub struct DenseHopper {
    // [as `SHARED`][`TILES`]
    kernels: [[ByArgs<ArgsOf<crate::kt::manyrows128l4>>; TILES.len()]; 4],
    outside: ByArgs<ArgsOf<crate::kt::scales_outside>>,
    // [as `SHARED`]: the first tile's, whose sums go out as they are; and the lossless layout's (None where `lossless` is)
    wide: [ByArgs<ArgsOf<crate::kt::manyrows128l4>>; 4],
    lossless_wide: Option<ByArgs<ArgsOf<crate::kt::manyrows128l12>>>,
    /// Whether a head's rows past a step product's most take those (false where a development build asks for the step products).
    heads: bool,
    // [as `SHARED`]: a step's rows (None: they are not by these, `Steps`)
    steps: Option<[ByArgs<ArgsOf<crate::kt::steprowsl4>>; 4]>,
    /// The same by tiles of as many rows (`Steps::Tiles`).
    tiles: Option<StepTiles>,
    /// And those that a thread feeds, up to 128 rows, by the matrices that `fed_take` names.
    fed: Option<FedTiles>,
    // (the lossless layout's step, where the others' are these)
    lossless_step: Option<ByArgs<ArgsOf<crate::kt::steprowsl12>>>,
    /// Whether the lossless layout's products of up to `LOSSLESS_BEFORE` rows are the engine's own (`skinny::few_lossless`).
    few_lossless: bool,
    /// Which kernels a step's rows have.
    step_way: Steps,
    // [as `TILES`]: the lossless layout's (None: the library's product, `many_lossless`)
    lossless: Option<[ByArgs<ArgsOf<crate::kt::manyrows128l12>>; LOSSLESS_TILES]>,
    /// Whether a prompt's pass takes these kernels (false: a development build keeps the older products).
    on: bool,
    /// Whether the tiles of several groups of rows are dealt out whole (`dealt`; false where a development build asks for the runs alone, GLYD_ENGINE_MANY_DEALT=0).
    deals: bool,
    /// Whether the clusters that share a tile add it up together where there are enough of them (`adds_together`; false where a development build leaves it to the last to come, GLYD_ENGINE_MANY_ADDERS=last).
    together: bool,
    /// Whether a tile's sums go to their places by one tensor copy, while the block goes on with its next tile (false where a development build asks for each thread's own writes, GLYD_ENGINE_MANY_COPIED=0). No bit turns on it.
    copied: bool,
    /// The stages after which the sums of a prompt's rows are begun anew (`many_run`).
    anew: i32,
    sms: u32,
    /// The blocks of each tile's kernel that the GPU runs at once.
    blocks: [u32; TILES.len()],
    /// How many of the tiles a product is made of, the first of them: all, or without the pairs of tall ones (a development build's GLYD_ENGINE_MANY_ROWS=alone) or without any tall one (=wide).
    kinds: usize,
    /// Whether a pass of up to 192 rows takes the tall tiles of so many (`cut`), by the layout, as `SHARED`'s.
    cuts: [bool; 4],
    /// Where the scales lie, first byte and end, of the matrices in four, five and six bits that these kernels have room for (`read_scales`), in the order of their places.
    roomy: Vec<(u64, u64)>,
    /// The one tile that every product of the block layouts is made of (a development build's GLYD_ENGINE_MANY_ROWS=128, 160, 176, 192, 256, pairs or pairs-192), to time each beside the one `tile` picks.
    only: Option<usize>,
}

/// Whether the lossless layout's products of a prompt's rows are this one on a whole Hopper GPU: only where a development build asks for it (GLYD_ENGINE_MANY_ROWS_LOSSLESS=1; `LOSSLESS_FROM` says why).
pub(crate) fn many_lossless() -> bool {
    crate::tune!("GLYD_ENGINE_MANY_ROWS_LOSSLESS").is_some_and(|v| v != "0")
}

/// Whether the lossless layout's products of `m` rows by a whole matrix are the engine's own on a whole Hopper GPU: those of a few rows and those of many by a switch each, those between `FROM` and `LOSSLESS_BEFORE` by both.
#[cfg(feature = "dev")]
pub(crate) fn lossless_asked(m: usize) -> bool {
    (m > LOSSLESS_BEFORE || crate::skinny::few_lossless()) && (m < LOSSLESS_FROM || many_lossless())
}

/// Whether this product was measured on a GPU's class: a whole Hopper GPU. Measured 2026-12-25 on an H100 PCIe (114 processors) against the library's product.
pub(crate) fn measured(cc: (i32, i32), sms: i32) -> bool {
    cc == (9, 0) && sms >= 114
}

/// The tile (`TILES`) of a product of `m` rows by a matrix of `rows` rows and `cols` columns: the one that holds them in the fewest tiles, the smallest of those. By the smallest one alone for a matrix under 20 million
/// weights, whose shares a processor are short: there the larger ones were no faster, but where one of them holds what would else be two tiles (`one_tile`). `kinds`: how many of the tiles the layout has. In place of that one the tall tile, where the layout has it, if tall tiles have no more
/// room for rows than those would (or than the smallest's: `TALL_TWO`), for a tile costs its whole time however few rows it holds; not for a large matrix (`TALL_LARGE`), nor for more inputs than the GPU's cache has room for
/// (`TALL_INPUTS`), of which a small matrix takes the tile that reads them the least often.
fn tile(rows: usize, cols: usize, m: usize, kinds: usize) -> usize {
    let (small, long) = (rows * cols < 20_000_000, m * cols > TALL_INPUTS);
    let wide = match small {
        true if kinds > TALL && long => CLUSTERED,
        true => (0..kinds.min(TALL)).find(|&i| one_tile(m) && m <= TILES[i].rows).unwrap_or(0),
        false => (0..kinds.min(TALL)).min_by_key(|&i| (m.div_ceil(TILES[i].rows), i)).unwrap_or(0),
    };
    let room = |i: usize| m.next_multiple_of(TILES[i].rows);
    let longest = match rows * cols {
        TALL_LARGEST.. => TILES[TALL].rows,
        TALL_LARGE.. => TALL_LONGEST,
        _ => usize::MAX,
    };
    let beside = if rows * cols < TALL_LARGE && (TALL_TWO..=TALL_LONGEST).contains(&m) { 0 } else { wide };
    let tall = kinds > TALL && room(TALL) <= room(beside) && m <= longest && !long && tiles_of(TALL, rows, m) <= COUNTS;
    if tall {
        TALL
    } else {
        wide
    }
}

/// Whether passes of 129 to 176 rows go by one tile of 160 or 176 whatever the matrix (`one_tile`), and steps of so many rows have graphs of their own (`Dyn::steps_between`): only where a development build asks for it
/// (GLYD_ENGINE_ROWS_BETWEEN=176, or 1). Their rows have other last bits than in 192 rows, and the replies made with them are still to be read. The unit tests hold the choice as it is with them.
pub(crate) fn past_128() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(test) || *ASKED.get_or_init(|| crate::tune!("GLYD_ENGINE_ROWS_BETWEEN").is_some_and(|v| v == "176" || v == "1"))
}

/// Whether a pass of `m` rows is held by one tile of 160 or 176 rows and not by one of 128, where such passes are made of it (`past_128`).
fn one_tile(m: usize) -> bool {
    past_128() && (TILES[0].rows + 1..=TILES[CLUSTERED].rows).contains(&m)
}

/// The same with the pairs of tall tiles, for a matrix in layout `l` of `SHARED`'s: in the exact one, and in the others for one tile of a large matrix, they stand in for the tile that `tile` names where theirs have no more room
/// for rows and the pass no more inputs than `PAIRS_INPUTS`.
fn tile_in(l: usize, rows: usize, cols: usize, m: usize, kinds: usize) -> usize {
    let i = tile(rows, cols, m, kinds.min(PAIRS));
    let room = |i: usize| m.next_multiple_of(TILES[i].rows);
    let gains = l == EXACT || rows * cols >= TALL_LARGE && m <= TILES[PAIRS].rows;
    if kinds > PAIRS && gains && room(PAIRS) <= room(i) && m * cols <= PAIRS_INPUTS && tiles_of(PAIRS, rows, m) * TILES[PAIRS].cluster as usize <= COUNTS {
        PAIRS
    } else {
        i
    }
}

/// The tiles of a product by tile `i`: of rows, by the outputs a cluster's blocks multiply.
fn tiles_of(i: usize, rows: usize, m: usize) -> usize {
    m.div_ceil(TILES[i].rows) * rows.div_ceil(TILES[i].outputs * TILES[i].cluster as usize)
}

/// Whether a product of `m` rows has the rows and the work for this one, and no more tiles than there are counts. `exact`: the matrix is in the lossless layout.
pub(crate) fn enough(rows: usize, cols: usize, m: usize, exact: bool) -> bool {
    let (from, least) = if exact { (LOSSLESS_FROM, LOSSLESS_LEAST) } else { (FROM, LEAST) };
    let i = tile(rows, cols, m, kinds(exact));
    let work = rows * cols * m >= least || !exact && one_tile(m) && rows * cols >= ONE_LEAST;
    m >= from && work && tiles_of(i, rows, m) * TILES[i].cluster as usize <= COUNTS
}

/// The tiles a layout has.
fn kinds(exact: bool) -> usize {
    if exact {
        LOSSLESS_TILES
    } else {
        TILES.len()
    }
}

/// The arrays of a matrix in the lossless layout beside its codes: its exceptions and their steps' bounds, where copies of 16 bytes may start from them.
pub(crate) fn exceptions(w: &Pack) -> Option<[u64; 2]> {
    let Words::Twelve { exc, exc_base, .. } = w.words else { return None };
    [w.data, exc, exc_base].iter().all(|a| a.is_multiple_of(16)).then_some([exc, exc_base])
}

/// The clusters of a launch: as many as run at once, each with eight stages or more where the matrix has so many (a block with no stage at all would leave a tile's count open).
fn clusters(blocks: u32, i: usize, rows: usize, cols: usize, m: usize) -> u32 {
    (blocks / TILES[i].cluster).min((tiles_of(i, rows, m) * (cols / 64) / 8).max(1) as u32).max(1)
}

/// Whether the blocks of a launch, `blocks` clusters, share out its `tiles` whole tiles first, those of all its `bands` of rows by the same outputs side by side (kernels/dense_hopper.cu `many`). A weight is then read by all the
/// bands' tiles at one moment, and the GPU's memory is asked for it once; in runs, one band behind another, it is asked again for each band where the matrix is larger than the second-level cache. One band has nothing to gain by it.
/// And there must be as many tiles as clusters: with fewer, the clusters that share a tile ask for the same inputs again and again, and the older order keeps those together (3,840 x 15,360 at 1,024 rows on an H100 PCIe, 2026-12-26:
/// 60 tiles for 57 clusters and 120 for 114 were the faster by this order, and 48 for 57 the slower).
/// A tile has `stages` stages, and what is left over must give every cluster one: a cluster without any, between the first and the last that share a tile, would never count itself in, and the tile's sums would never be
/// written. A tile of ten stages or more always leaves enough (`rounds`); a matrix of fewer than 640 columns may not.
fn dealt(tiles: usize, bands: usize, blocks: usize, stages: usize) -> bool {
    let left = tiles - rounds(tiles, blocks) * blocks;
    bands > 1 && tiles >= blocks && (left == 0 || left * stages >= blocks)
}

/// The whole tiles each of `blocks` clusters has of `tiles` that are dealt out. A rest of a tenth of the clusters or less joins the last round before it, and is cut among all with that: its tiles alone would be in very many shares.
fn rounds(tiles: usize, blocks: usize) -> usize {
    let rest = tiles % blocks;
    tiles / blocks - (rest > 0 && rest * 10 <= blocks && tiles > blocks) as usize
}

/// Whether the clusters that share a tile add its sums up together, each a share of it, and not the last of them to come alone (kernels/dense_hopper.cu `many`): `blocks` clusters by `left` tiles that are cut among them. It
/// is worth it where a tile has many of them: one cluster alone reads the sums of all while the others have nothing left to do, and those of the pass's last tiles are what the whole launch waits for. With few to a tile each
/// would wait for the others longer than one of them adds; so from two clusters a tile on.
fn adds_together(left: usize, blocks: usize) -> bool {
    left > 0 && 2 * left <= blocks
}

/// Whether a step's rows by a matrix of `rows` rows and `cols` columns take `run_step`: the shapes measured the faster, five of 3,840 to 30,720 rows in the four-bit layouts, each beside the older products at 17 to 64 rows. A matrix
/// of 512 rows was the slower one.
pub(crate) fn step_shape(rows: usize, cols: usize) -> bool {
    rows >= 1536 && cols >= 512 && rows.div_ceil(OUTPUTS) <= COUNTS
}

/// Whether the rows of a step past 16, `m` of them, by such a matrix are by the tiles of as many rows (`Steps::Tiles`), which take up to `most`: of a whole group of outputs and some stages of columns at least. The smaller ones
/// of these have few runs of `step_blocks`' eight stages.
pub(crate) fn tiles_take(rows: usize, cols: usize, m: usize, most: usize) -> bool {
    (17..=most).contains(&m) && rows >= OUTPUTS && cols >= 512 && 2 * rows.div_ceil(OUTPUTS) <= COUNTS
}

/// Whether the products of `m` rows by such a matrix are by the tiles that a thread feeds (`FedTiles`): the ones they were the faster for, or `all`. By `m` only
/// at `STEP_ROWS`, so that a row has the same bits beside any number of rows on either side of it.
pub(crate) fn fed_take(rows: usize, cols: usize, m: usize, all: bool) -> bool {
    let least = if m <= STEP_ROWS { FED_LEAST_FEW } else { FED_LEAST };
    let measured = (least..=FED_MOST).contains(&(rows * cols));
    (FED_FROM..=FED_TILES[FED_TILES.len() - 1]).contains(&m) && rows >= FED_OUTPUTS && cols >= 512 && rows.div_ceil(FED_OUTPUTS) <= COUNTS && (all || measured)
}

/// Whether a head of `rows` outputs over `cols` columns can have its launches of `m` rows by them (`Leaves::Sums`). Of every size: a head is mostly larger than the matrices that `fed_take` names.
pub(crate) fn fed_head_takes(rows: usize, cols: usize, m: usize) -> bool {
    (FED_FROM..=FED_HEADS[FED_HEADS.len() - 1]).contains(&m) && rows >= FED_OUTPUTS && cols >= 512 && rows.div_ceil(FED_OUTPUTS) <= COUNTS
}

/// Whether a step's rows are by those tiles on a GPU, where `steps` are to be so.
#[cfg(test)]
pub(crate) fn tiled_steps(cc: (i32, i32), sms: i32, steps: Steps) -> bool {
    measured(cc, sms) && steps == Steps::Tiles
}

/// The blocks of a product of a step's rows on `sms` processors: one each, and as `clusters` no more than leave each eight stages. (All stages are shared alike, and who adds up a tile is found from the stages' numbers: a block
/// without a share would be waited for.)
fn step_blocks(sms: u32, rows: usize, cols: usize) -> u32 {
    sms.min((rows.div_ceil(OUTPUTS) * (cols / 64) / 8).max(1) as u32)
}

/// The same by `FED_TILES`: two each.
fn fed_blocks(sms: u32, rows: usize, cols: usize) -> u32 {
    (2 * sms).min((rows.div_ceil(FED_OUTPUTS) * (cols / 64) / 8).max(1) as u32)
}

/// The exponents an exact four-bit pack's scales may count from where the kernels here read it; the library's products read the others. A scale's last four bits are split off as a number of their own, four binary places down,
/// which an exponent of at least 16 leaves room for. And the scales are made 2^6 times as large for a prompt's pass (kernels/dense_hopper.cu `SMALLER`), which bf16 holds while the largest of them, 15 above the base, is at
/// most 248 there. No release's weights are near either end: 233 is a scale of 2^106.
const EXACT_BASES: std::ops::RangeInclusive<u32> = 16..=254 - 15 - 6;

/// Where the bf16 scales of a pack in four, five or six bits lie, first byte and end: one for each 32 weights of a row. None of an exact pack, whose scales count from a base, nor of another layout.
pub(crate) fn scales(w: &Pack) -> Option<(u64, u64)> {
    match (&w.words, layout(w)?) {
        (Words::Tiered { blocks, .. }, (l, _)) if l < 3 => Some((*blocks, blocks + (w.rows * w.cols / 32 * 2) as u64)),
        _ => None,
    }
}

/// Whether these kernels have room for a bf16 scale (kernels/dense_hopper.cu `has_room`, which `DenseHopper::read_scales` runs on the GPU).
fn room_for(scale: u16) -> bool {
    scale & 0x7fff < 0x4300
}

/// The places of `copied` whose scales these kernels have room for, whichever matrix lies there: a place where one of them lies in part that has a scale of no room is none of them. In any order. And the names of those matrices.
fn roomy_places<'a, N>(copied: impl Iterator<Item = (N, (u64, u64), &'a [u16])>) -> (Vec<(u64, u64)>, Vec<N>) {
    // (a piece at a time, each read to its end: a processor then takes many scales at once)
    let has_room = |scales: &[u16]| scales.chunks(1 << 12).all(|c| c.iter().fold(true, |all, &x| all & room_for(x)));
    let (roomy, not): (Vec<_>, Vec<_>) = copied.map(|(name, of, scales)| (name, of, has_room(scales))).partition(|x| x.2);
    let across = |of: (u64, u64)| not.iter().any(|(_, n, _)| of.0 < n.1 && n.0 < of.1);
    (roomy.into_iter().map(|x| x.1).filter(|&of| !across(of)).collect(), not.into_iter().map(|x| x.0).collect())
}

/// `places`, which are in the order of their first bytes, with those that touch made one.
fn joined(places: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (at, end) in places {
        match out.last_mut() {
            Some(last) if at <= last.1 => last.1 = last.1.max(end),
            _ => out.push((at, end)),
        }
    }
    out
}

/// Whether the bytes `of` lie in one of `places` (as `joined` gives them): a matrix's own, or those of a slice of its rows.
fn within(places: &[(u64, u64)], of: (u64, u64)) -> bool {
    let i = places.partition_point(|p| p.0 <= of.0);
    i > 0 && of.1 <= places[i - 1].1
}

/// The number of the kernels' layout and the exponent its scales count from, of a pack they read.
fn layout(w: &Pack) -> Option<(usize, u32)> {
    let Words::Tiered { tiers, .. } = w.words else { return None };
    match tiers[0] >> 24 {
        INT4_TAG => Some((0, 0)),
        INT5_TAG => Some((1, 0)),
        INT6_TAG => Some((2, 0)),
        INT4H_TAG if EXACT_BASES.contains(&tiers[1]) => Some((3, tiers[1])),
        _ => None,
    }
}

impl DenseHopper {
    /// The kernels where the GPU's class was measured; None elsewhere. In a development build GLYD_ENGINE_MANY_ROWS=0 keeps the older products for a pass of many rows, =alone makes these without the pairs of tall tiles, =wide without the tall tile, and =128, 160, 176, 256 or pairs of that tile alone; GLYD_ENGINE_STEP_ROWS says which a step's have (`Steps`).
    pub fn load(dev: &Dev) -> Result<Option<DenseHopper>> {
        let off = |v: Option<String>| v.as_deref() == Some("0");
        if !measured(dev.cc, dev.sms) {
            return Ok(None);
        }
        let kernels = [
            kernels!(dev, manyrows128l4, manyrows160l4, manyrows176l4, manyrows256l4, manyrows256pl4, manyrows192l4, manyrows192pl4),
            kernels!(dev, manyrows128l5, manyrows160l5, manyrows176l5, manyrows256l5, manyrows256pl5, manyrows192l5, manyrows192pl5),
            kernels!(dev, manyrows128l6, manyrows160l6, manyrows176l6, manyrows256l6, manyrows256pl6, manyrows192l6, manyrows192pl6),
            kernels!(dev, manyrows128l4h, manyrows160l4h, manyrows176l4h, manyrows256l4h, manyrows256pl4h, manyrows192l4h, manyrows192pl4h),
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
        let wide = kernels!(dev, manyrows128wl4, manyrows128wl5, manyrows128wl6, manyrows128wl4h);
        for (k, shared) in wide.iter().zip(SHARED) {
            k.allow_smem(shared[0])?;
        }
        let many = crate::tune!("GLYD_ENGINE_MANY_ROWS");
        let only = match many.as_deref() {
            Some("pairs") => Some(PAIRS),
            Some("pairs-192") => Some(PAIRS_192),
            word => word.and_then(|v| v.parse().ok()).and_then(|n: usize| TILES.iter().position(|t| t.rows == n)),
        };
        let kinds = match many.as_deref() {
            Some("wide") => TALL,
            Some("alone") => PAIRS,
            _ => TILES.len(),
        };
        let on = !off(many);
        let newer = many_newer(crate::tune!("GLYD_ENGINE_MANY_NEWER").as_deref());
        let deals = newer && !off(crate::tune!("GLYD_ENGINE_MANY_DEALT"));
        let together = newer && crate::tune!("GLYD_ENGINE_MANY_ADDERS").as_deref() != Some("last");
        let copied = newer && !off(crate::tune!("GLYD_ENGINE_MANY_COPIED"));
        let anew = crate::tune!("GLYD_ENGINE_MANY_ANEW");
        let Some(anew) = many_run(anew.as_deref(), newer) else {
            return err(format!("GLYD_ENGINE_MANY_ANEW={}: the inputs of a sum, a power of two from 64 on, or 0", anew.unwrap_or_default()));
        };
        // (GLYD_ENGINE_HEAD_MANY=0, a development build's: a head's rows go by a step's products, 64 at a time, as before)
        let heads = !off(crate::tune!("GLYD_ENGINE_HEAD_MANY"));
        let lossless = if on && many_lossless() {
            let k = kernels!(dev, manyrows128l12, manyrows160l12);
            k.iter().zip(LOSSLESS_SHARED).try_for_each(|(k, shared)| k.allow_smem(shared))?;
            Some(k)
        } else {
            None
        };
        let lossless_wide = if lossless.is_some() {
            let k = dev.by_args::<crate::kt::manyrows128wl12>()?;
            k.allow_smem(LOSSLESS_SHARED[0])?;
            Some(k)
        } else {
            None
        };
        // (GLYD_ENGINE_TILES=0 and any GLYD_SKINNY leave a step's rows to the products they name as well)
        let named = off(crate::tune!("GLYD_ENGINE_TILES")) || crate::tune!("GLYD_SKINNY").is_some();
        let step_way = if named { Steps::Library } else { Steps::asked() };
        let steps = if step_way != Steps::Own {
            None
        } else {
            let steps = kernels!(dev, steprowsl4, steprowsl5, steprowsl6, steprowsl4h);
            for (k, shared) in steps.iter().zip(STEP_SHARED) {
                k.allow_smem(shared)?;
            }
            Some(steps)
        };
        let (tiles, fed) = if step_way == Steps::Tiles { (Some(StepTiles::load(dev)?), FedTiles::load(dev)?) } else { (None, None) };
        let few_lossless = crate::skinny::few_lossless();
        let lossless_step = if steps.is_some() && few_lossless {
            let k = dev.by_args::<crate::kt::steprowsl12>()?;
            k.allow_smem(LOSSLESS_STEP_SHARED)?;
            Some(k)
        } else {
            None
        };
        Ok(Some(DenseHopper {
            kernels,
            outside: dev.by_args::<crate::kt::scales_outside>()?,
            wide,
            lossless_wide,
            heads,
            steps,
            tiles,
            fed,
            lossless_step,
            few_lossless,
            step_way,
            lossless,
            on,
            deals,
            together,
            copied,
            anew,
            sms,
            blocks,
            kinds,
            cuts: cuts(crate::tune!("GLYD_ENGINE_TILE_192").as_deref()),
            roomy: Vec::new(),
            only,
        }))
    }

    /// Reads the scales of those of `packs` that are in four, five and six bits, once, before the first product by them. The kernels make such a weight of 1/4,096 of its size, by one fma with a scale that must stand 2^121 times
    /// as large in bf16: so there is room for a scale under 128 (kernels/dense_hopper.cu `has_room`, and what it says of the smallest ones). A matrix with a larger scale, or one that was never read, stays the library's (`reads`):
    /// the names of the first are returned, for the caller to say. No release's weights are near that; a scale of 128 is one of weights past a thousand.
    /// `packs`: each with what it is called. `copied`: the matrices that are copied to the GPU before each product by them, their places there and the scales that will lie in them, read where they are now (`DenseRam::held`).
    pub fn read_scales<'a, 'b, N>(
        &mut self,
        s: Stream,
        packs: impl Iterator<Item = (N, &'a Pack)>,
        copied: impl Iterator<Item = (N, (u64, u64), &'b [u16])>,
    ) -> Result<Vec<N>> {
        let mut of: Vec<((u64, u64), N)> = packs.filter_map(|(name, p)| Some((scales(p)?, name))).collect();
        of.sort_by_key(|x| x.0);
        of.dedup_by_key(|x| x.0);
        let outside = Buf::zeroed(of.len().max(1) * 4)?;
        for (i, &((at, end), _)) in of.iter().enumerate() {
            let words = ((end - at) / 4) as i64;
            // (a block for every 65,536 words, as far as the GPU has places for them)
            let blocks = words.div_euclid(1 << 16).clamp(1, 8 * self.sms as i64) as u32;
            // SAFETY: a pack's scales (`scales`), and a word of `outside`, which lives until the launches are done.
            unsafe { launch!(self.outside, [blocks, 1, 1], [256, 1, 1], s; at, words, outside.ptr + i as u64 * 4)? };
        }
        crate::dev::sync_stream(s)?;
        let mut bad = vec![0u32; of.len()];
        outside.read(0, &mut bad)?;
        let (mut roomy, mut none) = roomy_places(copied);
        for ((at, name), bad) in of.into_iter().zip(bad) {
            if bad == 0 {
                roomy.push(at);
            } else {
                none.push(name);
            }
        }
        roomy.sort_unstable();
        self.roomy = joined(roomy.into_iter());
        Ok(none)
    }

    /// Whether these kernels have room for the scales of `w`, a matrix `fits` said yes to: read (`read_scales`), or an exact pack's, whose base says it (`EXACT_BASES`).
    fn has_room(&self, w: &Pack) -> bool {
        scales(w).is_none_or(|of| within(&self.roomy, of))
    }

    /// The tile of a product of `m` rows by `w`, a matrix in block layout `l`.
    fn tile(&self, l: usize, w: &Pack, m: usize) -> usize {
        self.only.unwrap_or_else(|| {
            let i = tile_in(l, w.rows as usize, w.cols as usize, m, self.kinds);
            if self.cuts[l] {
                cut(i, m)
            } else {
                i
            }
        })
    }

    /// The bytes of the workspace a product takes at most, where the blocks that share a tile add it up: two of a tile's sums a block, of the tile it ends and the one it begins (a step's tiles are smaller).
    pub fn room(&self) -> usize {
        TILES.iter().zip(self.blocks).map(|(t, b)| b as usize * 2 * t.rows * t.outputs * 4).max().unwrap_or(0)
    }

    /// Whether the kernels read `w`: a layout of theirs, columns and rows in whole blocks of 64. A pass of more than 64 rows by such a matrix is this product's or, where there is too little work for
    /// it, the library's packed one, never the dense product of the matrix unpacked first: that was the slower way at every count below some 384 rows where both were measured (the lossless layout, of which
    /// it was not measured, keeps its ways there: `Dyn::decoded_way`).
    pub fn reads(&self, w: &Pack) -> bool {
        self.on && DenseHopper::fits(w) && self.has_room(w) || self.reads_lossless(w)
    }

    /// `reads` of a matrix in the lossless layout.
    fn reads_lossless(&self, w: &Pack) -> bool {
        self.lossless.is_some() && exceptions(w).is_some() && (w.rows as usize).is_multiple_of(64) && (w.cols as usize).is_multiple_of(64)
    }

    /// Whether `w` is of a layout and in blocks the kernels read.
    fn fits(w: &Pack) -> bool {
        layout(w).is_some() && (w.rows as usize).is_multiple_of(64) && (w.cols as usize).is_multiple_of(64)
    }

    /// The rows of the tile a product of `m` rows by `w` is made of (a step's rows are of one tile): a row's bits are the same at every place of one tile, and may be others in the next.
    pub fn tile_rows(&self, w: &Pack, m: usize) -> usize {
        if self.takes_step(w, m) {
            // (the tiles of each kind are as one, those that a thread feeds as far as their sums are begun anew alike: a row has the same bits in each)
            let fed = self.fed.as_ref().filter(|t| t.take(w.rows as usize, w.cols as usize, m)).and_then(|t| t.most(w, m));
            return fed.or(self.tiles.as_ref().map(|t| t.most)).unwrap_or(STEP_ROWS);
        }
        let i = match layout(w) {
            Some((l, _)) => self.tile(l, w, m),
            None => tile(w.rows as usize, w.cols as usize, m, LOSSLESS_TILES),
        };
        TILES[i].rows
    }

    /// Whether a product of `m` rows by `w` is this one.
    pub fn takes(&self, w: &Pack, m: usize) -> bool {
        self.reads(w) && enough(w.rows as usize, w.cols as usize, m, w.is_twelve()) && (m > LOSSLESS_BEFORE || self.few_lossless || !w.is_twelve())
    }

    /// Whether a head's launch of `m` rows by `w` is `run_wide`.
    pub fn takes_head(&self, w: &Pack, m: usize) -> bool {
        self.heads && (FROM..=HEAD_ROWS).contains(&m) && self.takes(w, m)
    }

    /// Whether the tiles of a step's rows here are those that a thread feeds and have one of `by` rows for passes of more than 64.
    pub(crate) fn has_step_tile(&self, by: usize) -> bool {
        by > STEP_ROWS && FED_TILES.contains(&by) && self.fed.is_some()
    }

    /// Which kernels a step's products of 17 rows and more have here, where they take the matrix.
    pub(crate) fn step_way(&self) -> Steps {
        self.step_way
    }

    /// Whether a product of `m` rows by `w` is `run_step`.
    pub fn takes_step(&self, w: &Pack, m: usize) -> bool {
        if let Some(tiles) = &self.tiles {
            let (rows, cols) = (w.rows as usize, w.cols as usize);
            return DenseHopper::fits(w) && (tiles_take(rows, cols, m, tiles.most) || self.fed.as_ref().is_some_and(|t| t.take(rows, cols, m)));
        }
        let fits = DenseHopper::fits(w) && self.has_room(w) || self.lossless_step.is_some() && exceptions(w).is_some() && w.rows % 64 == 0 && w.cols % 64 == 0;
        self.steps.is_some() && (17..=STEP_ROWS).contains(&m) && fits && step_shape(w.rows as usize, w.cols as usize)
    }

    /// Whether a head's launch of `m` rows by `w` is `run_head`; `guess`: its rows only make guesses.
    pub fn takes_head_fed(&self, w: &Pack, m: usize, guess: bool) -> bool {
        self.fed.as_ref().is_some_and(|t| t.whose.take(guess)) && self.runs_head(w, m) && layout(w).is_some_and(|(l, _)| FED_HEADS_FASTER[l])
    }

    /// Whether `run_head` can make a head's `m` rows by `w`, whatever they are for.
    pub(crate) fn runs_head(&self, w: &Pack, m: usize) -> bool {
        let read = layout(w).is_some_and(|(l, _)| self.fed.as_ref().is_some_and(|t| l < t.heads.len()));
        read && DenseHopper::fits(w) && fed_head_takes(w.rows as usize, w.cols as usize, m)
    }

    /// `run_step` of a head's rows, which `runs_head` said yes to: y [m, w.rows] of floats, the sums as they are (`Leaves::SumsRounded`, a check's: in bf16). A row's bits are its own beside any number of rows here; they are not those
    /// of the tile that all processors share. Its blocks wait for one another, as `run_step`'s do.
    ///
    /// # Safety
    /// As `run`; `y` holds floats.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_head(&self, s: Stream, w: &Pack, x: u64, y: (u64, Leaves), m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        let Some(fed) = self.fed.as_ref().filter(|_| self.runs_head(w, m)) else { return err("a head's rows that no tile takes") };
        fed.run(s, w, x, y, m, fed_blocks(self.sms, w.rows as usize, w.cols as usize), ws, done)
    }

    /// `run` for a step's rows, which `takes_step` said yes to. A row's bits are its own at any number of them: the blocks' shares are a matter of the matrix and the GPU's processors.
    ///
    /// The blocks that share a tile wait for one another to add it up: there is one a processor, so all of them run at once, and no launch that waits in the same way may run beside it on another stream.
    ///
    /// # Safety
    /// As `run`.
    pub unsafe fn run_step(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        if let Some(fed) = self.fed.as_ref().filter(|t| t.take(rows, cols, m)) {
            return fed.run(s, w, x, (y, Leaves::Product), m, fed_blocks(self.sms, rows, cols), ws, done);
        }
        let grid = step_blocks(self.sms, rows, cols);
        if let Some(tiles) = &self.tiles {
            let (Words::Tiered { blocks, .. }, Some((l, base)), Some(t)) = (&w.words, layout(w), StepTiles::tile(m)) else {
                return err("a product of a step's rows by a tile: a layout it does not read, or too many rows");
            };
            // (the kernel's shares of a matrix, all its stages by the runs, are reckoned in 32 bits)
            let shares = rows.div_ceil(OUTPUTS) * (cols / 64) * grid as usize;
            if 2 * rows.div_ceil(OUTPUTS) > COUNTS || shares >= 1 << 31 || ws.bytes < StepTiles::room(t, grid) || done.bytes < COUNTS * 4 {
                return err("a product of a step's rows by a tile in a workspace too small for it");
            }
            let map = CudaDevice::tensor_map(x, (cols as u64, m as u64, cols as u64 * 2), (64, STEP_TILES[t] as u32))?;
            let run = if tiles.uneven && t == 0 { 2 * HEAD_RUN } else { HEAD_RUN };
            // (it asks for its first weights, which nothing in a step writes, before the launch before it has ended, and for the rest behind its own wait; and as no more of its blocks fit a processor than are meant to lie there
            // (`StepTiles::shared`), it does so in a pass of more rows too)
            let _early = tiles.early.then(crate::device::early_in_any_pass);
            return launch!(tiles.kernels[l][t], [StepTiles::grid(t, grid), 1, 1], [256, 1, 1], smem StepTiles::shared(l, t), early true, s; map, w.data, *blocks, base, y, rows as i32, cols as i32, m as i32, ws.ptr, done.ptr, run);
        }
        if !(1..=STEP_ROWS).contains(&m) || rows.div_ceil(OUTPUTS) > COUNTS || ws.bytes < grid as usize * 2 * STEP_ROWS * OUTPUTS * 4 || done.bytes < COUNTS * 4
        {
            return err("a product of a step's rows: too many of them, or a workspace too small");
        }
        let map = CudaDevice::tensor_map(x, (cols as u64, m as u64, cols as u64 * 2), (64, STEP_ROWS as u32))?;
        if let (Some(k), Some([exc, exc_base])) = (&self.lossless_step, exceptions(w)) {
            let crate::fold::Unpacker::Twelve { hb4, .. } = crate::fold::unpacker(w)? else {
                return err("a product of a step's rows of a layout it does not read");
            };
            return launch!(k, [grid, 1, 1], [THREADS, 1, 1], smem LOSSLESS_STEP_SHARED, s; map, w.data, exc, exc_base, hb4, y, rows as i32, cols as i32, m as i32, ws.ptr, done.ptr, RUN);
        }
        let (Words::Tiered { blocks, .. }, Some((l, base)), Some(steps)) = (&w.words, layout(w), &self.steps) else {
            return err("a product of a step's rows of a layout it does not read");
        };
        launch!(steps[l], [grid, 1, 1], [THREADS, 1, 1], smem STEP_SHARED[l], s; map, w.data, *blocks, base, y, rows as i32, cols as i32, m as i32, ws.ptr, done.ptr, RUN)
    }

    /// y [m, rows] bf16 = x [m, cols] bf16 by `w`, which `takes` said yes to, in the library products' own workspace `ws` and counts `done`.
    ///
    /// # Safety
    /// The pack is live, `x` holds [m, cols] and `y` [m, rows]; `ws` has `room` bytes, `done` is `COUNTS` counts that are zero and are left so, and one stream runs the products that share them in turn.
    pub unsafe fn run(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        self.run_to(s, w, x, Out { y, wide: false, run: self.anew }, m, ws, done)
    }

    /// `run` with its sums begun anew as often as a head's: what those of `run_wide` round to, for a check.
    ///
    /// # Safety
    /// As `run`.
    #[cfg(feature = "dev")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_as_a_heads(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        self.run_to(s, w, x, Out { y, wide: false, run: HEAD_RUN }, m, ws, done)
    }

    /// `run` of a head's rows, which `takes_head` said yes to: y [m, rows] of floats, the sums that `run` rounds.
    ///
    /// # Safety
    /// As `run`; `y` holds floats.
    pub unsafe fn run_wide(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        if !(1..=HEAD_ROWS).contains(&m) {
            return err(format!("a head's {m} rows in one launch: at most {HEAD_ROWS}"));
        }
        self.run_to(s, w, x, Out { y, wide: true, run: HEAD_RUN }, m, ws, done)
    }

    /// `run`, or `run_wide`.
    ///
    /// # Safety
    /// As theirs.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_to(&self, s: Stream, w: &Pack, x: u64, to: Out, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        let Out { y, wide, run } = to;
        if ws.bytes < self.room() || done.bytes < COUNTS * 4 {
            return err("a product of many rows in a workspace too small for it");
        }
        if w.is_twelve() {
            return self.run_lossless(s, w, x, to, m, ws, done);
        }
        let (Words::Tiered { blocks, .. }, Some((l, base))) = (&w.words, layout(w)) else { return err("a product of many rows of a layout it does not read") };
        if !self.has_room(w) {
            return err("a product of many rows of a matrix whose scales it has no room for, or did not read");
        }
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        // (so few rows are one of the first tile, whichever matrix it is)
        let i = if wide { 0 } else { self.tile(l, w, m) };
        let (t, k, shared) = (&TILES[i], if wide { &self.wide[l] } else { &self.kernels[l][i] }, SHARED[l][i]);
        let map = CudaDevice::tensor_map(x, (cols as u64, m as u64, cols as u64 * 2), (64, t.copy))?;
        let blocks_run = clusters(self.blocks[i], i, rows, cols, m);
        // (0: in runs; else one more than each cluster's whole tiles)
        let (tiles, at_once) = (tiles_of(i, rows, m), blocks_run as usize);
        let deal = if self.deals && dealt(tiles, m.div_ceil(t.rows), at_once, cols / 64) { 1 + rounds(tiles, at_once) as i32 } else { 0 };
        let together = (self.together && adds_together(tiles - (deal - 1).max(0) as usize * at_once, at_once)) as i32;
        let grid = blocks_run * t.cluster;
        // (a warpgroup's sums of a tile: as many outputs as the block has by both, or all of them for half the rows where the tile is a tall one)
        let sums = CudaDevice::tensor_map_out(y, (rows as u64, m as u64, rows as u64 * 2), ((t.outputs / 2) as u32, t.rows as u32))?;
        let (n, c, m, copied) = (rows as i32, cols as i32, m as i32, self.copied as i32);
        if t.cluster == 1 {
            return launch!(k, [grid, 1, 1], [THREADS, 1, 1], smem shared, s; map, w.data, *blocks, base, y, n, c, m, ws.ptr, done.ptr, run, deal, together, sums, copied);
        }
        let mut args = (map, w.data, *blocks, base, y, n, c, m, ws.ptr, done.ptr, run, deal, together, sums, copied);
        crate::dev::kernel_for(k, &args).launch_clusters(grid, THREADS, shared, t.cluster, s, &mut KernelArgs::ptrs(&mut args))
    }

    /// `run` of a matrix in the lossless layout: the release's weights to the bit.
    ///
    /// # Safety
    /// As `run`, which has looked at the workspace.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_lossless(&self, s: Stream, w: &Pack, x: u64, Out { y, wide, run }: Out, m: usize, ws: &Buf, done: &Buf) -> Result<()> {
        let (Some(kernels), Some([exc, exc_base]), crate::fold::Unpacker::Twelve { hb4, .. }) = (&self.lossless, exceptions(w), crate::fold::unpacker(w)?)
        else {
            return err("a product of many rows of a layout it does not read");
        };
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        let i = if wide { 0 } else { tile(rows, cols, m, LOSSLESS_TILES) };
        let k = if wide { self.lossless_wide.as_ref() } else { Some(&kernels[i]) }.expect("the lossless layout's kernels are made together");
        if tiles_of(i, rows, m) > COUNTS {
            return err("a product of many rows: more tiles than there are counts");
        }
        let map = CudaDevice::tensor_map(x, (cols as u64, m as u64, cols as u64 * 2), (64, TILES[i].rows as u32))?;
        let grid = clusters(self.blocks[i], i, rows, cols, m);
        // (in runs, and a shared tile by the last to come: neither whole tiles first nor adding up together was read for this layout)
        launch!(k, [grid, 1, 1], [THREADS, 1, 1], smem LOSSLESS_SHARED[i], s; map, w.data, exc, exc_base, hb4, y, rows as i32, cols as i32, m as i32, ws.ptr, done.ptr, run, 0i32, 0i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass takes the fewest tiles that hold its rows, by the smallest tile of those; a small matrix the smallest one.
    #[test]
    fn a_pass_takes_the_fewest_tiles() {
        let of = |m| TILES[tile(30720, 3840, m, TILES.len())].rows;
        assert_eq!(
            [65, 128, 129, 160, 161, 256, 257, 320, 321, 352, 448, 512, 1024, 1188, 2048].map(of),
            [128, 128, 160, 160, 176, 256, 160, 160, 176, 176, 160, 256, 176, 176, 176]
        );
        // (the tall tile where its tiles have no more room than the others' would: a matrix of fewer weights at any length that the GPU's cache holds the inputs of)
        let of = |m| TILES[tile(3840, 15360, m, TILES.len())].rows;
        assert_eq!(
            [128, 176, 177, 256, 257, 384, 480, 481, 512, 528, 704, 705, 768, 1024, 1056, 2048].map(of),
            [128, 176, 256, 256, 160, 128, 256, 256, 256, 176, 176, 160, 160, 176, 176, 176]
        );
        let of = |m| TILES[tile(8192, 3840, m, TILES.len())].rows;
        assert_eq!(
            [128, 176, 177, 256, 257, 320, 321, 384, 385, 512, 513, 1024, 2048].map(of),
            [128, 176, 256, 256, 160, 160, 176, 128, 256, 256, 176, 256, 256]
        );
        // (the largest: one tall tile, or none)
        for (rows, cols) in [(39936, 6656), (6656, 19968), (248_320, 2560)] {
            let of = |m| TILES[tile(rows, cols, m, TILES.len())].rows;
            assert_eq!([128, 176, 177, 256, 257, 449, 512, 1024].map(of), [128, 176, 256, 256, 160, 160, 176, 176], "{rows} x {cols}");
        }
        let of = |m| TILES[tile(3840, 4096, m, TILES.len())].rows;
        assert_eq!([115, 128, 129, 160, 161, 176, 177, 256].map(of), [128, 128, 160, 160, 176, 176, 256, 256]);
        assert_eq!([257, 384, 385, 512, 1024, 2048, 4096].map(of), [128, 128, 256, 256, 256, 256, 176]);
        // (a small one's many rows by many columns: past the inputs that the cache holds, the tile that reads them the least often)
        let of = |m| TILES[tile(2560, 6144, m, TILES.len())].rows;
        assert_eq!([512, 1024, 1464, 1465, 2048].map(of), [256, 256, 256, 176, 176]);
        // (without it, a development build's)
        let of = |m| TILES[tile(3840, 15360, m, TALL)].rows;
        assert_eq!([177, 256, 480, 512, 1024].map(of), [128, 128, 160, 176, 176]);
        assert_eq!(TILES[tile(2560, 6144, 2048, TALL)].rows, 128);
        // (the lossless layout has two of them)
        let of = |m| TILES[tile(30720, 3840, m, LOSSLESS_TILES)].rows;
        assert_eq!([129, 160, 161, 256, 257, 352, 448, 512, 1024, 2048].map(of), [160, 160, 128, 128, 160, 128, 160, 128, 160, 160]);
        assert!(TILES[..LOSSLESS_TILES].iter().all(|t| t.cluster == 1));
    }

    /// A step's rows past 128 that one tile holds: by matrices of eight million weights and more, whatever the work; those past 176 and up to 128 by the work, as before.
    #[test]
    fn one_tile_of_a_step_past_128_rows_takes_the_matrices_that_a_smaller_step_has() {
        for (rows, cols) in [(4608, 2688), (2688, 4096), (3712, 2688), (2688, 3712)] {
            for m in 129..=176 {
                assert!(enough(rows, cols, m, false), "{rows} x {cols}, {m} rows");
                assert_eq!(TILES[tile(rows, cols, m, TILES.len())].rows, if m <= 160 { 160 } else { 176 });
            }
            assert!([128, 177].iter().all(|&m| enough(rows, cols, m, false) == (rows * cols * m >= LEAST)), "{rows} x {cols}");
            assert!(!enough(rows, cols, 129, true));
        }
        assert!(![129, 176].iter().any(|&m| enough(1536, 4096, m, false)));
    }

    /// Which passes of 177, 256, 257, 512, 768, 1,024, 1,536, 2,048 and 4,096 rows take the pairs of tall tiles in the exact layout, by matrix.
    const PAIRED: [(usize, usize, [bool; 9]); 8] = [
        (30720, 3840, [true, true, false, true, true, true, true, true, true]),
        (3840, 15360, [true, true, false, true, true, true, true, false, false]),
        (8192, 3840, [true, true, false, true, true, true, true, true, true]),
        (3840, 4096, [true, true, false, true, true, true, true, true, true]),
        (39936, 6656, [true, true, false, true, true, true, true, true, false]),
        (6656, 19968, [true, true, false, true, true, true, false, false, false]),
        (10240, 6656, [true, true, false, true, true, true, true, true, false]),
        (6656, 4096, [true, true, false, true, true, true, true, true, true]),
    ];

    /// In the exact layout the pairs of tall tiles take what the GPU's cache holds the inputs of, and in the others one tile of a large matrix; never with more room for rows than the tile they stand in for.
    #[test]
    fn pairs_of_tall_tiles_take_the_layout_they_gain_in() {
        for (rows, cols, by) in PAIRED {
            let all = [177, 256, 257, 512, 768, 1024, 1536, 2048, 4096];
            assert_eq!(all.map(|m| tile_in(EXACT, rows, cols, m, TILES.len()) == PAIRS), by, "{rows} x {cols}");
            for m in FROM..=4096 {
                let before = tile(rows, cols, m, TILES.len());
                let of = |l| tile_in(l, rows, cols, m, TILES.len());
                assert!(
                    of(EXACT) == before || of(EXACT) == PAIRS && m.next_multiple_of(256) <= m.next_multiple_of(TILES[before].rows),
                    "{rows} x {cols}, {m} rows"
                );
                let one = rows * cols >= TALL_LARGE && (177..=256).contains(&m);
                assert!((0..EXACT).all(|l| of(l) == if one { PAIRS } else { before }), "{rows} x {cols}, {m} rows");
                // (without them, a development build's)
                assert!((0..SHARED.len()).all(|l| tile_in(l, rows, cols, m, PAIRS) == before), "{rows} x {cols}, {m} rows");
            }
        }
    }

    /// The tiles of 192 rows stand in for the tall ones alone, for the passes they hold; and a step of 192 rows by a large model's matrices is one tile of theirs.
    #[test]
    fn the_tiles_of_192_rows_take_what_they_hold() {
        for i in 0..TILES.len() {
            for m in FROM..=512 {
                let own = [TALL, PAIRS].contains(&i) && m <= 192;
                assert_eq!(cut(i, m), if own { i + 2 } else { i }, "tile {i}, {m} rows");
                assert!(!own || TILES[i + 2].cluster == TILES[i].cluster && TILES[i + 2].outputs == TILES[i].outputs);
            }
        }
        assert_eq!([None, Some("0"), Some("1")].map(cuts), [[true, true, true, false], [false; 4], [true; 4]]);
        for (rows, cols) in [(39_936, 6_656), (6_656, 19_968)] {
            for l in 0..SHARED.len() {
                assert_eq!([177, 192, 193, 256].map(|m| cut(tile_in(l, rows, cols, m, TILES.len()), m)), [PAIRS_192, PAIRS_192, PAIRS, PAIRS]);
            }
        }
    }

    /// What the kernels' source says of a block's shared memory: `most` stages or as many as fit, each the rows' values and the weights of its row blocks; the turned sums, which are of as many bytes whichever way a tile lies;
    /// and the barriers.
    #[test]
    fn a_tiles_shared_memory_is_its_sources() {
        for (l, bits) in [4, 5, 6, 4].into_iter().enumerate() {
            for (i, (t, most)) in TILES.iter().zip([5, 4, 4, 4, 4, 4, 4]).enumerate() {
                let slot = (t.rows * 128 + t.outputs / 64 * (4 * 128 * bits + 256)).next_multiple_of(1024);
                let rest = 1024 + 2 * t.rows * t.outputs + 256;
                assert_eq!(SHARED[l][i] as usize, rest + slot * most.min((227 * 1024 - rest) / slot), "{} rows, {bits} bits", t.rows);
                assert_eq!(t.rows % (t.copy * t.cluster) as usize, 0);
            }
        }
    }

    /// A head's launch is one tile, the first, of every matrix and layout: its sums are then those that `run_as_a_heads` rounds.
    #[test]
    fn a_heads_launch_is_one_tile() {
        for (rows, cols) in [(512, 4096), (30720, 3840), (248_320, 2560)] {
            for m in FROM..=HEAD_ROWS {
                assert_eq!([TILES.len(), LOSSLESS_TILES].map(|kinds| tile(rows, cols, m, kinds)), [0, 0], "{rows} x {cols}, {m} rows");
                assert!((0..SHARED.len()).all(|l| tile_in(l, rows, cols, m, TILES.len()) == 0), "{rows} x {cols}, {m} rows");
            }
        }
        assert_eq!(FROM, crate::fold::WIDE_ROWS as usize + 1);
    }

    /// An exact four-bit matrix is read here where its scales count from an exponent that every step of the kernels' arithmetic has room for, and is the library's just outside: at both ends.
    #[test]
    fn an_exact_packs_scales_have_room() {
        let w = |tag: u32, base: u32| Pack {
            data: 4096,
            words: Words::Tiered { blocks: 8192, block_base: 0, tiers: [tag << 24, base, 0] },
            rows: 30720,
            cols: 3840,
        };
        for (base, read) in [(0, false), (15, false), (16, true), (117, true), (233, true), (234, false), (254, false)] {
            assert_eq!(layout(&w(INT4H_TAG, base)), read.then_some((3, base)), "a base of {base}");
            assert_eq!(DenseHopper::fits(&w(INT4H_TAG, base)), read, "a base of {base}");
        }
        // (the kernels' own number, which the upper end stands on)
        assert!(include_str!("../kernels/dense_hopper.cu").contains(&format!("constexpr uint32_t SMALLER = {};", 254 - 15 - EXACT_BASES.end())));
        // (the others have bf16 scales and no base: any of them is read)
        assert_eq!([INT4_TAG, INT5_TAG, INT6_TAG].map(|tag| layout(&w(tag, 0))), [Some((0, 0)), Some((1, 0)), Some((2, 0))]);
    }

    /// A matrix in four, five or six bits takes these products where its own scales were read and have room, and so does a slice of its rows; one beside it does not, nor one that reaches past what was read.
    #[test]
    fn a_matrix_whose_scales_were_not_read_stays_the_librarys() {
        let w = |tag: u32, blocks: u64, rows: i64| Pack {
            data: 4096,
            words: Words::Tiered { blocks, block_base: 0, tiers: [tag << 24, 117, 0] },
            rows,
            cols: 2560,
        };
        // (128 rows of 2,560 weights have 80 scales each)
        assert_eq!([INT4_TAG, INT5_TAG, INT6_TAG].map(|tag| scales(&w(tag, 4096, 128))), [Some((4096, 4096 + 128 * 80 * 2)); 3]);
        assert_eq!(scales(&w(INT4H_TAG, 4096, 128)), None);
        let bytes = 128 * 80 * 2;
        let places = joined([(4096, 4096 + bytes), (4096 + bytes / 2, 4096 + bytes), (1 << 20, (1 << 20) + bytes)].into_iter());
        assert_eq!(places, [(4096, 4096 + bytes), (1 << 20, (1 << 20) + bytes)]);
        let roomy = |blocks: u64, rows: i64| within(&places, scales(&w(INT6_TAG, blocks, rows)).unwrap());
        assert!(roomy(4096, 128) && roomy(4096, 64) && roomy(4096 + bytes / 2, 64) && roomy(1 << 20, 128));
        assert!(
            !roomy(4096, 192)
                && !roomy(4096 + bytes / 2, 128)
                && !roomy(4096 + bytes, 64)
                && !roomy(1024, 128)
                && !roomy((1 << 20) - 64, 64)
                && !roomy(1 << 21, 64)
        );
        assert!(!within(&[], (4096, 8192)));
    }

    /// The weights of a scale under 2^-114, of which the kernels say how far they are off (kernels/dense_hopper.cu, above `UNIT`): their own steps in f64, each rounded to bf16 as the GPU rounds it, over every such scale and every
    /// code of the three layouts; and that the scales from there on lose nothing.
    #[test]
    fn a_small_scales_weights_are_off_by_little() {
        // (the nearest bf16, of two as near the even one; its normal numbers begin at 2^-126, and their steps go on below)
        let bf = |v: f64| {
            let step = 2f64.powi((v.abs().log2().floor() as i32).max(-126) - 7);
            if v == 0.0 {
                0.0
            } else {
                (v / step).round_ties_even() * step
            }
        };
        let of = |scale: u16| if scale < 0x80 { scale as f64 * 2f64.powi(-133) } else { (128 + (scale & 0x7f)) as f64 * 2f64.powi((scale >> 7) as i32 - 134) };
        let (mut most, mut none) = (0f64, 0);
        for bits in [4, 5, 6] {
            let middle = 1 << (bits - 1);
            for scale in 0..0x0700u16 {
                let (a, c) = (bf(of(scale) * 2f64.powi(121)), bf(-of(scale) * middle as f64 / 4096.0));
                for code in 0..2 * middle {
                    let (made, true_) = (bf(code as f64 * 2f64.powi(-133) * a + c) * 4096.0, bf((code - middle) as f64 * of(scale)));
                    if scale < 0x0680 {
                        most = most.max((made - true_).abs());
                        none += (made == 0.0 && true_ != 0.0) as i32;
                    } else {
                        assert_eq!(made, true_, "{bits} bits, scale {scale:#06x}, code {code}");
                    }
                }
            }
        }
        assert!(most <= 2f64.powi(-121) && most > 2f64.powi(-123) && none > 0, "off by {:.2} times 2^-121 at most, {none} became 0", most * 2f64.powi(121));
    }

    /// The scales there is room for are the same on the GPU, where most matrices' are read, and here; and the very small ones that a published pack has in matrices of ordinary weights are among them, so that such a matrix keeps
    /// these products.
    #[test]
    fn a_pack_with_a_few_very_small_scales_keeps_these_products() {
        assert!(include_str!("../kernels/dense_hopper.cu").contains("bool has_room(uint32_t scale) { return (scale & 0x7FFFu) < 0x4300u; }"));
        // (29 x 2^-133 and a scale of about 2^-117, as they stand in two matrices of such a pack among some hundred thousand others)
        let mut scales = vec![0x3c12u16; 20_000];
        (scales[84], scales[85], scales[19_999]) = (0x001d, 0x801d, 0x04ee);
        let at = (4096, 4096 + 40_000);
        assert_eq!(roomy_places(std::iter::once(((), at, &scales[..]))), (vec![at], vec![]));
        scales[7] = 0x4300;
        assert_eq!(roomy_places(std::iter::once(((), at, &scales[..]))), (vec![], vec![()]));
    }

    /// Layers that are copied to one place in turn: a matrix takes these products where every scale that ever lies in its place has room, and stays the library's where one layer has a scale outside, in that matrix or in another
    /// that lies across it. The other places keep them.
    #[test]
    fn a_place_that_layers_share_is_theirs_where_every_layer_has_room() {
        assert_eq!(
            [0x0000, 0x8000, 0x0001, 0x801d, 0x067f, 0x3f80, 0x42ff, 0xc2ff, 0x4300, 0xc300, 0x7f80, 0xffff].map(room_for),
            [true, true, true, true, true, true, true, true, false, false, false, false]
        );
        let good = vec![0x3c12u16; 5000];
        // (two matrices a layer, their scales at the same bytes in every layer; a third layer's first is as long as both)
        let (a, b, c) = ((4096, 14_096), (14_336, 24_336), (32_768, 42_768));
        let read = |layers: &[&[((u64, u64), &[u16])]]| {
            roomy_places(layers.iter().enumerate().flat_map(|(l, of)| of.iter().map(move |&(at, scales)| ((l, at), at, scales))))
        };
        let placed = |layers: &[&[((u64, u64), &[u16])]]| joined(read(layers).0.into_iter().collect::<std::collections::BTreeSet<_>>().into_iter());
        assert_eq!(placed(&[&[(a, &good), (b, &good), (c, &good)], &[(a, &good), (b, &good)]]), [a, b, c]);
        for at in [0, 4095, 4096, 4999] {
            let mut outside = good.clone();
            outside[at] = 0x4300;
            // the layer with it is the last, the first, the only one of the place
            let theirs = placed(&[&[(a, &good), (b, &good), (c, &good)], &[(a, &good), (b, &outside)]]);
            assert_eq!(theirs, [a, c]);
            // (it alone is named)
            assert_eq!(read(&[&[(a, &good), (b, &good), (c, &good)], &[(a, &good), (b, &outside)]]).1, [(1, b)]);
            assert!(within(&theirs, a) && !within(&theirs, b) && within(&theirs, c));
            assert_eq!(placed(&[&[(a, &outside), (b, &good)], &[(a, &good), (b, &good)]]), [b]);
            assert_eq!(placed(&[&[(a, &good), (c, &outside)]]), [a]);
            // it lies across both places of the other layers
            let long = [&outside[..], &good].concat();
            assert_eq!(placed(&[&[(a, &good), (b, &good), (c, &good)], &[((8192, 8192 + 20_000), &long)]]), [c]);
        }
        // (a long matrix that has room is a place of its own, with those it lies across)
        let long = [&good[..], &good].concat();
        assert_eq!(placed(&[&[(a, &good), (b, &good)], &[((8192, 8192 + 20_000), &long)]]), [(4096, 28_192)]);
        assert!(placed(&[]).is_empty());
    }

    /// A matrix in the lossless layout takes the product, where it is asked for, if its arrays may be copied from, and never the products of the other layouts.
    #[test]
    fn the_lossless_layout_is_read() {
        let w = |exc: u64| Pack { data: 4096, words: Words::Twelve { exc, exc_base: 8192, sym: [58, 0, 0, 0] }, rows: 3840, cols: 4096 };
        assert_eq!(exceptions(&w(1 << 20)), Some([1 << 20, 8192]));
        assert_eq!(exceptions(&w(20)), None);
        assert!(layout(&w(1 << 20)).is_none() && !DenseHopper::fits(&w(1 << 20)));
        assert_eq!([(30720, 3840), (3840, 4096)].map(|(rows, cols)| (1..=4096).find(|&m| enough(rows, cols, m, true))), [Some(65), Some(115)]);
        assert_eq!((1..=4096).find(|&m| enough(512, 4096, m, true)), Some(859));
        // (what the kernels' source says of the blocks: a slot of the rows and four row blocks, the turned sums, the barriers and a warp's scratch)
        for (t, shared) in TILES.iter().zip(LOSSLESS_SHARED) {
            let slot = (t.rows * 128 + 4 * (4 * 1536 + 512 + 64)).next_multiple_of(1024);
            assert_eq!(shared as usize, 1024 + 3 * slot + t.rows * 512 + 256 + 8 * 256);
            assert!(shared <= 227 * 1024);
        }
        let slot = (STEP_ROWS * 128 + 4 * (4 * 1536 + 512 + 64)).next_multiple_of(1024);
        assert_eq!(LOSSLESS_STEP_SHARED as usize, 1024 + 5 * slot + STEP_ROWS * 512 + 256 + 8 * 256);
    }

    /// A small matrix takes this product from the row count on at which a launch's fixed cost is worth it, a large one from the first; up to 64 rows none does.
    #[test]
    fn a_product_of_little_work_stays_packed() {
        let from = |rows, cols| (1..=4096).find(|&m| enough(rows, cols, m, false));
        assert_eq!(
            [from(30720, 3840), from(8192, 3840), from(3840, 4096), from(2688, 4096), from(512, 4096)],
            // (the fourth by one tile of 160 or 176 rows, whatever its work)
            [Some(65), Some(65), Some(115), Some(129), Some(859)]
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

    /// A cluster's work as the kernel cuts it (kernels/dense_hopper.cu `many`, the same names): for each tile it has a part of, the tile, the part's stages, the clusters the kernel takes for the first and the last of that
    /// tile, and which of its two places a shared tile's sums go to. `late`: a cut a stage off, which the test must see.
    fn work(tiles: i64, s: i64, nb: i64, me: i64, deals: bool, late: i64) -> Vec<(i64, std::ops::Range<i64>, i64, i64, bool)> {
        let round = if deals { rounds(tiles as usize, nb as usize) as i64 } else { 0 };
        let (alone, before) = (round * s, round * nb);
        let all = (tiles - before) * s;
        let cut = |b: i64| b * all / nb;
        let (u0, mut j, mut out) = (cut(me) + if me > 0 { late } else { 0 }, 0, Vec::new());
        let n = alone + cut(me + 1) - u0;
        while j < n {
            let (p, at) = if j < alone { (me + j / s * nb, 0) } else { (before + (u0 + j - alone) / s, (u0 + j - alone) % s) };
            let len = (s - at).min(n - j);
            let top = (p - before) * s;
            let (first, fin) = if top < 0 { (me, me) } else { (((top + 1) * nb - 1) / all, ((top + s) * nb - 1) / all) };
            out.push((p, at..at + len, first, fin, me == first && first != fin && cut(first) < top));
            j += len;
        }
        out
    }

    /// Whether the clusters' work is the product's: every stage of every tile by one of them, each tile's sums added up by those that have a part of it and no other, and no cluster with two tiles for one place.
    fn work_is_whole(tiles: i64, s: i64, nb: i64, deals: bool, late: i64) -> bool {
        let (mut stages, mut has) = (vec![0u8; (tiles * s) as usize], vec![Vec::new(); tiles as usize]);
        for me in 0..nb {
            let mut places = [false; 2];
            for (p, part, first, fin, early) in work(tiles, s, nb, me, deals, late) {
                let Some(of) = stages.get_mut((p * s + part.start) as usize..(p * s + part.end) as usize) else { return false };
                of.iter_mut().for_each(|x| *x += 1);
                has[p as usize].push((me, first, fin));
                if first != fin && std::mem::replace(&mut places[early as usize], true) {
                    return false;
                }
            }
        }
        stages.iter().all(|&x| x == 1)
            && has
                .iter()
                .all(|of| !of.is_empty() && of.iter().enumerate().all(|(k, &(me, first, fin))| me == first + k as i64 && fin == first + of.len() as i64 - 1))
    }

    /// The tiles dealt out whole and their rest, and the runs, at every tile, on both of the class's GPUs: 784 products. And which of a prompt's products are dealt out.
    #[test]
    fn every_stage_of_a_dealt_product_is_done_once() {
        let mut seen = [0; 2];
        for (rows, cols) in [(30720, 3840), (3840, 15360), (8192, 3840), (3840, 4096), (39936, 6656), (6656, 19968), (8704, 6656), (262_144, 3840)] {
            for m in [177, 256, 449, 512, 1024, 2048, 4096] {
                for (i, t) in TILES.iter().enumerate() {
                    for sms in [114, 132] {
                        let (tiles, s, nb) = (tiles_of(i, rows, m) as i64, (cols / 64) as i64, clusters(sms, i, rows, cols, m) as i64);
                        assert!(
                            work_is_whole(tiles, s, nb, true, 0) && work_is_whole(tiles, s, nb, false, 0),
                            "{rows} x {cols}, {m} rows by tiles of {}: {tiles} for {nb} clusters",
                            t.rows
                        );
                        assert!(!work_is_whole(tiles, s, nb, true, 1), "a cut a stage off is not seen");
                        let deals = dealt(tiles as usize, m.div_ceil(t.rows), nb as usize, s as usize);
                        // (so many stages a tile leave enough for every cluster: the condition on what is left decides nothing here)
                        assert_eq!(deals, m > t.rows && tiles >= nb);
                        seen[deals as usize] += 1;
                    }
                }
            }
        }
        assert!(seen[0] + seen[1] == 784 && seen[1] > 200, "{seen:?}");
        // (tiles, groups of rows, clusters) one group; fewer tiles than clusters; a rest of a tenth that joins the only round, so that all of them are cut; one a little larger
        assert_eq!([(240, 1, 114), (48, 6, 57), (62, 2, 57), (64, 2, 57), (960, 4, 114)].map(|(t, b, n)| dealt(t, b, n, 60)), [false, false, true, true, true]);
        assert_eq!([(114, 114), (120, 114), (240, 114), (960, 114)].map(|(t, n)| rounds(t, n)), [1, 0, 2, 8]);
    }

    /// Which launches' clusters add a shared tile up together: those with two or more of them to each tile that is cut among them.
    #[test]
    fn a_tile_that_many_share_is_added_up_by_all() {
        assert_eq!(
            [(0, 114), (15, 57), (28, 57), (29, 57), (57, 114), (58, 114), (120, 114)].map(|(left, n)| adds_together(left, n)),
            [false, true, true, false, true, false, false]
        );
    }

    /// The same of narrow matrices, whose tiles have one to nine stages, by the order `dealt` picks. Without its condition on what is left over they fail, in the first of them for one: whole tiles first would leave clusters
    /// without a stage between those that share a tile.
    #[test]
    fn a_narrow_product_leaves_no_cluster_empty() {
        let (mut fail, mut dealt_out) = (Vec::new(), 0);
        for cols in (1..=9).map(|s| 64 * s) {
            for rows in [1792, 512, 2048, 3840, 5120, 8192, 16384, 32768, 248_320] {
                for m in [2304, 177, 256, 257, 512, 1000, 1024, 2048, 4096] {
                    for (i, t) in TILES.iter().enumerate() {
                        for sms in [114, 132] {
                            let (tiles, s, bands) = (tiles_of(i, rows, m), cols / 64, m.div_ceil(t.rows));
                            let nb = clusters(sms / t.cluster * t.cluster, i, rows, cols, m) as usize;
                            let deals = dealt(tiles, bands, nb, s);
                            assert!(
                                work_is_whole(tiles as i64, s as i64, nb as i64, deals, 0),
                                "{rows} x {cols}, {m} rows by tiles of {}: {tiles} for {nb} clusters, dealt out {deals}",
                                t.rows
                            );
                            dealt_out += deals as usize;
                            if !deals && bands > 1 && tiles >= nb && !work_is_whole(tiles as i64, s as i64, nb as i64, true, 0) {
                                fail.push((rows, cols, m, i, sms));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            fail.iter().any(|&(rows, cols, m, ..)| (rows, cols, m) == (1792, 512, 2304)) && dealt_out > 1000,
            "{} fail without the condition, {dealt_out} are dealt out",
            fail.len()
        );
    }

    /// The same of a step's rows, down to a matrix of one stage; and the matrices that take it.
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

    /// A step's rows take the smallest tile that holds them; the kernels' shared memory and the workspace are what their source says; and a run's blocks are two where a processor holds two.
    #[test]
    fn a_steps_tiles_are_their_sources() {
        assert_eq!([17, 32, 33, 64, 65, 128].map(StepTiles::tile), [Some(0), Some(0), Some(1), Some(1), Some(2), Some(2)]);
        assert_eq!((StepTiles::tile(0), StepTiles::tile(129)), (None, None));
        for (l, (shared, bits)) in STEP_TILES_SHARED.iter().zip([4, 5, 6, 4]).enumerate() {
            for (t, (&rows, &shared)) in STEP_TILES.iter().zip(shared).enumerate() {
                assert_eq!(shared as usize, 1024 + 6 * (rows * 128 + 2 * (512 * bits + 256)) + 2 * rows * 128 + 64, "{rows} rows, {bits} bits");
                // (as many blocks as a processor is to run hold no more than it has, 227 KB, and one more would not fit)
                let (asked, blocks) = (StepTiles::shared(l, t), StepTiles::grid(t, 1));
                assert!(asked >= shared && asked * blocks <= 227 * 1024 && asked * (blocks + 1) > 227 * 1024, "{rows} rows, {bits} bits");
                // (the engine's workspace for a prompt's many rows has room for a step's)
                for sms in [114, 132] {
                    assert!(StepTiles::room(t, sms) <= sms as usize * 2 * TILES[0].rows * OUTPUTS * 4);
                }
            }
        }
        // (the runs of a matrix are the same whatever the tile is, and a sum is begun anew after a power of two stages)
        assert_eq!((StepTiles::grid(0, 114), StepTiles::grid(1, 114), StepTiles::grid(2, 114)), (228, 228, 114));
        assert_eq!(HEAD_RUN.count_ones(), 1);
        assert!(
            tiles_take(256, 512, 17, 64)
                && tiles_take(30720, 3840, 64, 64)
                && !tiles_take(30720, 3840, 65, 64)
                && tiles_take(30720, 3840, 128, 128)
                && !tiles_take(30720, 3840, 16, 64)
                && !tiles_take(30720, 3840, 129, 128)
                && !tiles_take(192, 8192, 32, 64)
        );
    }

    /// The tiles that a thread feeds: the kernels' shared memory is what their source says, two blocks fit a processor and a third does not, the engine's workspace has room for their parts, and every block has eight stages.
    #[test]
    fn the_fed_tiles_are_their_sources() {
        for (l, (shared, bits)) in FED_SHARED.iter().zip([4, 5, 6, 4]).enumerate() {
            for (&rows, &shared) in FED_TILES.iter().zip(shared) {
                // (stages of the rows, and one more of the weights where the loops are not written out; a tile in 16 bits, and the barriers)
                let (x, words, out) = (rows * 128, 2 * (512 * bits + 256), rows * FED_OUTPUTS * 2);
                let stages = if rows > 96 { 3 } else { 4 };
                assert_eq!(shared as usize, 1024 + stages * x + (stages + (rows > 64) as usize) * words + out + 256, "{rows} rows, layout {l}");
                let t = FED_TILES.iter().position(|&r| r == rows).unwrap();
                let asked = FedTiles::shared(l, t);
                assert!(asked >= shared && 2 * asked <= 227 * 1024 && 3 * asked > 227 * 1024);
                // (`DenseHopper::room` is that of the products of many rows)
                assert!(FedTiles::room(t, 2 * 132) <= 132 * 2 * TILES[0].rows * OUTPUTS * 4);
            }
        }
        // (a sum is begun anew after a power of two stages, or never)
        assert_eq!([None, Some("512"), Some("2048"), Some("64"), Some("0")].map(|w| fed_run(w, 128, false)), [Some(RUN), Some(8), Some(32), Some(1), Some(0)]);
        assert_eq!(["768", "32", "-64", "own", ""].map(|w| fed_run(Some(w), 64, false)), [None; 5]);
        // (as it comes: every 1,024 inputs at up to 64 rows, but for the exact layout, and every 2,048 past them; asked for: the same everywhere)
        assert_eq!(FedTiles::runs(None), Some([[16, 16, 32, 32], [16, 16, 32, 32], [16, 16, 32, 32], [32; 4]]));
        assert_eq!((FedTiles::runs(Some("512")), FedTiles::runs(Some("768"))), (Some([[8; 4]; 4]), None));
        assert_eq!([None, Some("2048"), Some("0"), Some("768")].map(|w| many_run(w, true)), [Some(64), Some(RUN), Some(1 << 20), None]);
        // (as it comes: every 2,048 inputs)
        assert_eq!((many_run(None, false), [None, Some("0"), Some("1")].map(many_newer)), (Some(RUN), [false, false, true]));
        // A head's rows by them: 17 to 64, of heads of every size; past those the product of many rows was as fast on heads of three sizes. They are the first of the tiles.
        for (rows, cols) in [(202_048, 6_656), (248_320, 2_560), (262_144, 3_840), (131_072, 2_688)] {
            assert_eq!([16, 17, 64, 65, 128].map(|m| fed_head_takes(rows, cols, m)), [false, true, true, false, false], "{rows} x {cols}");
            // (the kernel reckons a head's shares, its stages by the blocks, in 32 bits)
            assert!(rows.div_ceil(FED_OUTPUTS) * (cols / 64) * fed_blocks(132, rows, cols) as usize <= u32::MAX as usize);
        }
        assert_eq!(FED_HEADS[..], FED_TILES[..FED_HEADS.len()]);
        // Whose rows: the guesses' as it comes.
        let whose = |word| [true, false].map(|guess| HeadRows::asked(word).take(guess));
        assert_eq!([None, Some("0"), Some("1")].map(whose), [[true, false], [false; 2], [true; 2]]);
        for (rows, cols) in [(64usize, 64usize), (512, 1024), (3840, 4096), (30720, 3840), (3840, 15360), (248_320, 2560)] {
            for sms in [114, 132] {
                let (stages, n) = (rows.div_ceil(FED_OUTPUTS) * (cols / 64), fed_blocks(sms, rows, cols) as usize);
                assert!(n >= 1 && n <= stages && n <= 2 * sms as usize && (n == 1 || stages / n >= 8), "{rows} x {cols}: {n} blocks for {stages} stages");
            }
        }
    }

    /// The matrices and rows of those tiles: 17 to 128 rows of every matrix between the borders, 65 to 128 of one below that of a few rows, and none of a smaller one, a larger one or an LM head.
    #[test]
    fn the_fed_tiles_have_the_matrices_between_their_borders() {
        let rows_of =
            |rows, cols, all| (1..=300).filter(|&m| fed_take(rows, cols, m, all)).fold(None, |r: Option<(usize, usize)>, m| Some((r.map_or(m, |r| r.0), m)));
        for ((rows, cols), from) in [
            ((2048, 2048), None),
            ((2048, 4096), Some(65)),
            ((3712, 2688), Some(65)),
            ((2688, 3712), Some(65)),
            ((2688, 4096), Some(65)),
            ((4608, 2688), Some(65)),
            ((3840, 4096), Some(65)),
            ((12288, 2048), Some(65)),
            ((10304, 2688), Some(65)),
            ((8192, 3840), Some(17)),
            ((3840, 15360), Some(17)),
            ((8704, 6656), Some(17)),
            ((30720, 3840), Some(17)),
            ((6656, 19968), Some(17)),
            ((39936, 6656), Some(17)),
            ((131_072, 2688), None),
            ((248_320, 2048), None),
            ((248_320, 2560), None),
            ((262_144, 3840), None),
        ] {
            assert_eq!(rows_of(rows, cols, false), from.map(|from| (from, 128)), "{rows} x {cols}");
            assert_eq!(rows_of(rows, cols, true), Some((17, 128)), "{rows} x {cols}");
        }
        // (too few columns for a block's stages, and too few outputs for a tile)
        assert_eq!((rows_of(65536, 448, true), rows_of(64, 65536, true)), (None, None));
    }

    /// The borders were 11 million weights and 26 thousand million of weights by a tile's rows. A family whose matrices all lay between the old ones has the choice it had, at every number of rows past `STEP_ROWS`, and so has its LM head.
    #[test]
    fn wider_borders_leave_the_other_matrices_alone() {
        let before = |rows: usize, cols: usize, m: usize| {
            let tile = FED_TILES.into_iter().find(|&t| m <= t);
            m >= FROM && rows * cols >= 11_000_000 && tile.is_some_and(|t| rows * cols * t <= 26_000_000_000)
        };
        for (rows, cols) in [(30720, 3840), (15360, 3840), (3840, 15360), (8192, 3840), (8704, 3840), (3840, 4096), (3840, 8192), (262_144, 3840)] {
            for m in FROM..=2048 {
                assert_eq!(fed_take(rows, cols, m, false), before(rows, cols, m), "{rows} x {cols}, {m} rows");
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
