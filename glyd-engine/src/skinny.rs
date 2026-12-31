//! The skinny products of the four-, five- and six-bit block layouts (kernels/skinny.cu): y [M, N] = x [M, K] W^T for M of 1 to 48 rows (a tile of columns on the same decoded weights for each 8 of them), the always-on matrices of a decode step, its users' guessed tokens with them. The
//! library's tensor-core products pad M and leave the memory half idle at these sizes; these read the layout's steps as they are, make the weights bf16 pairs in registers and multiply them on the tensor cores, and are
//! bound by the bytes. `SkinnyKern::gemv` takes a `Pack` of the Int4, Int5 or Int6 layout as the engine holds it (`Words::Tiered`, tiers[0] >> 24 the layout's number) and bf16 rows, and writes bf16 rows, as `Lib::linear`
//! does; the result is deterministic, and the same as the library's to the sums' rounding (both round each weight, (code - bias) times its scale, to bf16 once and sum in fp32: their errors against the exact product
//! are equal to the digit).
//!
//! `glyd-engine skinnybench [--errors] [--bits 4,5,6,13] [--prefill 2048,8192] [--shared-tile] [--whole-rows] [--gguf] [--m 1,2,4,8 (to 48)] [--shapes all|NAME,...] [--mb N (1024)]`, `skinnybench --chain` (`bench::chain`: when a product begins) (a development build's; 13 bits: the exact four-bit layout; --errors: at every shape the error against the exact product beside the library's, and no times): the kernels against the CPU decode of a packed random matrix and against the library's product, the forms
//! of the kernels against each other (the same bits), then the time of all of them at the always-on shapes of several hidden sizes with the weights cycled through MB megabytes, so that they come from memory and not from the cache (several times the
//! card's L2: a card of 96 MB of it gives rates that are too high with 256 MB of weights), and the bytes a second as a share of the card's 736 GB/s.

use crate::dev::Dev;
use crate::ffi::{err, Pack, Result, Stream, Words};
#[cfg(feature = "dev")]
use crate::gpu_ops::GpuOps;
use crate::launch;

pub(crate) mod whole;

/// The layouts' numbers (tiers[0] >> 24; glyd-gpu's INT6_TAG, INT5_TAG and INT4_TAG).
const INT6: u32 = 4;
const INT5: u32 = 5;
const INT4: u32 = 6;
/// The exact four-bit layout (glyd-gpu's INT4H_TAG): Int4's steps and codes, a scale of its own form over the pack's base (tiers[1]).
const INT4H: u32 = 13;

/// A GGUF file's blocks held as the file has them (`fold::GGUF_TAG`; kernels/gguf_rows.cu): tiers[1] has a bit for each type of block in the matrix.
const GGUF: u32 = crate::fold::GGUF_TAG;

/// The GPUs that the products by those blocks were measured on (`skinnybench --gguf --mb 2048`, 2026-12-30): the compute capability, the processors, the rows of a matrix from which they are the faster ones at 1 to
/// 8 rows, and whether a whole model was read too, without which a class keeps the product of every type (a development build's GLYD_ENGINE_GGUF_ROWS=1 takes them there, to read one).
const GGUF_ON: [((i32, i32), i32, usize, bool); 2] = [
    // (an L4, 300 GB/s for 58 processors: at every shape read, from 512 rows; Q4_K_M of two models whole)
    ((8, 9), 58, 0, true),
    // (an RTX A6000, 768 GB/s for 84: level at 1,024 rows, slower at 512; Q4_K_M of one model whole)
    ((8, 6), 84, 2560, true),
];

/// The most rows of one launch of those, and up to which they are the engine's: at 1 to 16 rows they were the faster ones on the L4, 1.6 to 2.8 times on matrices of 2,560 rows and more; from 17, where they read the blocks a
/// second time, the product of every type was level or faster on most shapes (`skinnybench --gguf --mb 2048`, 2026-12-30).
const GGUF_ROWS: usize = 16;

/// The most rows of a product here: six tiles of 8 (kernels/skinny.cu, `skinnyt6o4`), 16 users with two guessed tokens each.
pub const MOST_ROWS: usize = 48;

/// The most rows of a product by the tile that all of a GPU's processors share (kernels/tile.cu): four tiles of 16.
pub const TILE_ROWS: usize = 64;

/// The products of 17 rows and more that only made guesses, by this tile (`SkinnyKern::guesses_take`) or by the tiles of a step's rows (`dense_hopper::Steps::Tiles`; `guesses_tiled`).
#[cfg(feature = "dev")]
static GUESSES_TILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many of them there were since the process started: a check's proof of what ran, and a development build's /stats' (`drafts_by_tile`).
#[cfg(feature = "dev")]
pub(crate) fn guesses_tiled() -> u64 {
    GUESSES_TILED.load(std::sync::atomic::Ordering::Relaxed)
}

/// One more of them, where `one` says so.
#[cfg(feature = "dev")]
pub(crate) fn count_guesses(one: bool) {
    GUESSES_TILED.fetch_add(one as u64, std::sync::atomic::Ordering::Relaxed);
}

/// The row blocks of a group of the tile's (kernels/tile.cu, `ROW_TILE`), whose stages several blocks may share and count (`TILE_GROUPS` of them at most in a matrix).
const TILE_BLOCKS: usize = 2;
const TILE_GROUPS: usize = 8192;

/// The most rows of the tile of a step's first rows, and the row blocks of a group of it (kernels/tile.cu, `FIRST_ROWS`).
pub const FIRST_ROWS: usize = 16;
const FIRST_BLOCKS: usize = 4;

/// The row blocks of a group of that tile with twelve warps in place of eight (kernels/tile.cu, `FIRST_WIDE`), and the stages of 64 columns that a processor has of a matrix at least where it is the tile (`wide_shape`).
const WIDE_BLOCKS: usize = 6;
const WIDE_STAGES: usize = 8;

/// The other tile of 1 to 16 rows, whose stages are 128 columns (kernels/few_rows.cu): the row blocks of a group of it, its columns, the rows of the smaller of its two forms, the stages of the matrix for each processor from which
/// every processor runs two blocks of it (`few_grid`), and the most stages of a tile that a block may add up in a row (2,048 inputs of a warp's).
const FEW_BLOCKS: usize = 2;
const FEW_COLS: usize = 128;
const FEW_ROWS: usize = 8;
const FEW_TWO: usize = 10;
const FEW_RUN: usize = 64;

/// The rows of a matrix from which every processor takes a share of its products by the shared tiles. A smaller one, down to `SMALL_FROM` rows, is shared out over fewer blocks (`grid`).
pub(crate) const LARGE: usize = 1536;
const SMALL_FROM: usize = 256;
/// The rows, and the weights, from which a matrix has that tile for its products of 1 to 16 rows (`first_rows`). `skinnybench` at 1, 4, 8 and 16 rows on 37 shapes (four to six bits and exact four, an H100 NVL): the nine of up to
/// 4,096 by 2,048 weights had the library's product as the faster one at 1 and 4 rows, the 28 from 2,688 by 4,096 on the tile at every number of rows, in every layout. On an H100 PCIe
/// the same but for 2,048 by 4,096 and 4,096 by 2,048, which were faster by the tile there. None of the 28 has fewer than 2,048 rows, and a matrix between what was measured is taken as a smaller one: its products are those of whole
/// rows (`whole`), which were written for these. At 17 rows and more the tile is the faster one for all 37 on both.
const FIRST_LARGE: usize = 2048;
const FIRST_WEIGHTS: usize = 2688 * 4096;
/// The stages of 64 columns that a block has of such a matrix at least. With a stage or two each, over a hundred blocks would write a tile's parts and one of them read them all back, which takes longer than the product.
const SMALL_STAGES: usize = 8;

type By<T> = crate::dev::ByArgs<crate::dev::ArgsOf<T>>;

/// How a product runs (kernels/skinny.cu): the same bits in every form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// A row block a block, its weights by its own loads alone.
    Loads,
    /// L2 asked for the weights ahead.
    Asks,
    /// L2 asked ahead, and a row block over two blocks.
    Split,
}

/// The kernel of a product of 17 to `MOST_ROWS` rows (`tiles`), by the tiles of 8 rows it multiplies on one read of the weights: the same bits as `Form`'s, a row's its own at 1 row and at 48.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tiles {
    /// Three tiles, the weights by their own loads alone.
    Three,
    /// Three, L2 asked for the weights ahead.
    ThreeAsks,
    /// Four, by their own loads.
    Four,
    /// Four, asking ahead, one block a processor at once (twice the registers a thread).
    FourAsks,
    /// Six, asking ahead, one block a processor: six tiles' sums fit in no fewer registers.
    Six,
}

impl Tiles {
    /// The fewest tiles that hold `m` rows, asking ahead or not (six always do).
    fn of(m: usize, asks: bool) -> Tiles {
        match (m.div_ceil(8), asks) {
            (0..=3, false) => Tiles::Three,
            (0..=3, true) => Tiles::ThreeAsks,
            (4, false) => Tiles::Four,
            (4, true) => Tiles::FourAsks,
            _ => Tiles::Six,
        }
    }
}

/// When a product of 1 to 16 rows on Hopper begins (`SkinnyKern::first`, `SkinnyKern::whole`; kernels/tile.cu and kernels/whole_rows.cu, `early`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Begins {
    /// When everything queued before it has ended.
    After,
    /// While the launch just before it still runs, where that one's kernel lets it: it brings its weights, waits, and reads its rows then.
    Early,
    /// A check's fault: so early, and with no wait (`skinnybench --chain --plant`).
    #[cfg(feature = "dev")]
    Unwaited,
}

impl Begins {
    /// Whether it is launched early (`Kernel::launch_early`), and what its kernel is told of it.
    fn as_launched(self) -> (bool, i32) {
        match self {
            Begins::After => (false, 0),
            Begins::Early => (true, 1),
            #[cfg(feature = "dev")]
            Begins::Unwaited => (true, 0),
        }
    }
}

/// The tile of 1 to 16 rows by twelve warps (kernels/tile.cu, `FIRST_WIDE`).
struct Wide {
    /// [Int4, Int5, Int6, Int4H].
    kernels: [By<crate::kt::firstrows2l4>; 4],
    /// The stages of a turn: two, or one where a development build asks for it (GLYD_ENGINE_FIRST_WIDE=1). The bits are the same.
    turn: usize,
    /// GLYD_ENGINE_FIRST_WIDE=all (a development build's, for checks on small models): every matrix that the tile of 1 to 16 rows takes, whatever its shape.
    all: bool,
}

/// The tile of 1 to 16 rows by 128 columns a stage (kernels/few_rows.cu): [up to `FEW_ROWS` rows, up to `FIRST_ROWS`][Int4, Int5, Int6, Int4H]. A row's bits are the same in both.
type Few = [[By<crate::kt::fewrows1l4>; 4]; 2];

/// The tiles over two matrices of one input: [Int4, Int5, Int6, Int4H], and `Few`'s where they are the ones.
struct Pairs {
    tile: [By<crate::kt::pairrows1l4>; 4],
    few: Option<[[By<crate::kt::fewpair1l4>; 4]; 2]>,
}

/// Whether `w` is of a GGUF file's blocks.
fn of_gguf(w: &Pack) -> bool {
    matches!(w.words, Words::Tiered { tiers, .. } if tiers[0] >> 24 == GGUF)
}

/// A matrix as `SkinnyKern::few` launches it: its data, its scales and their base, its rows and columns.
type FewOf = (u64, u64, u32, i32, i32);

pub struct SkinnyKern {
    // [Loads, Asks][Int4, Int5, Int6]
    x: [[By<crate::kt::skinnyx4>; 3]; 2],
    x4h: [By<crate::kt::skinnyx4h>; 2],
    /// Up to 8 rows and up to 16 by a GGUF file's blocks.
    gguf: [By<crate::kt::ggufrows8>; 2],
    /// `gguf_from` of this GPU.
    gguf_from: Option<usize>,
    // [Int4, Int5, Int4H], with the sums of the two blocks of each row block and their count (`split_blocks` row blocks at most)
    split: [By<crate::kt::skinnys4>; 3],
    // [Int4, Int5, Int6, Int4H][`Tiles`]
    tiles: [[By<crate::kt::skinnyt3l4>; 5]; 4],
    // [Int4, Int5, Int6, Int4H][16, 32, 48, 64 rows] (kernels/tile.cu)
    shared: [[By<crate::kt::rowtile2l4>; 4]; 4],
    /// Whether those are the ones whose sums are begun anew (`dense_hopper::Steps::Anew`), which the lossless layout has none of.
    anew: bool,
    /// [Int4, Int5, Int6, Int4H]: the tile of 1 to 16 rows, on the GPU class it was measured on (`first_measured`; kernels/tile.cu, `FIRST_ROWS`).
    first: Option<[By<crate::kt::rowtile1wl4>; 4]>,
    /// The same by twelve warps, for the large matrices there (`Wide`).
    wide: Option<Wide>,
    /// The tile by 128 columns a stage in place of both, for every matrix it takes (`few_grid`). GLYD_ENGINE_FEW_TILE=0 (a development build's): those two, as before it.
    few: Option<Few>,
    /// Whether it makes a head's rows too (`heads_take`). GLYD_ENGINE_HEAD_FEW=0 (a development build's): the library's product does, as before it.
    heads_few: bool,
    /// The products of 1 to 16 rows by the smaller matrices there (`whole`), which that tile does not take; None too where a development build's GLYD_ENGINE_WHOLE_ROWS=0 asks for the library's.
    whole: Option<whole::WholeRows>,
    /// Whether they are asked for by every matrix that they can take, in that tile's place (a development build's GLYD_ENGINE_WHOLE_ROWS=all).
    whole_all: bool,
    /// When these begin. GLYD_ENGINE_EARLY=0 (a development build's): after everything before them, as other products do.
    begins: Begins,
    /// The lossless layout's tile of 1 to 16 rows there, and its tiles of 32, 48 and 64 (kernels/tile.cu, `LOSSLESS_TILE`), where a development build asks for them (`few_lossless`); None: the library's.
    first_lossless: Option<(By<crate::kt::rowtile1wl12>, [By<crate::kt::rowtile2l12>; 3])>,
    /// [Int4, Int5, Int6, Int4H]: that tile over two matrices of one input in one launch (`first_two`; kernels/few_rows.cu `fewpair`, kernels/tile.cu `PAIR_ROWS`). The blocks share out both matrices' stages, so a sum is cut in other places
    /// than by a launch for each. GLYD_ENGINE_PAIR_TILE=0 (a development build's): a launch for each.
    two: Option<Pairs>,
    /// Whether the products of 1 to 16 rows by the smaller matrices (`first_rows`) are the tile's too: only where a development build asks for it (GLYD_ENGINE_SMALL_TILE=1), to time the one beside the other, each product alone
    /// and a step's launches one behind another: the tile begins before the launch before it has ended, which the library's product does not.
    small: bool,
    /// GLYD_ENGINE_TILES=all (a development build's, for checks on small models): that tile takes every matrix it can, whatever its size (`first_shape`).
    first_all: bool,
    /// The rows from which a product of up to `TILE_ROWS` is the tile's, where it takes the matrix: 17 on a GPU class it was measured on, and none on another. GLYD_ENGINE_TILES=N (a development
    /// build's): from N rows, 0 for none.
    tiles_from: usize,
    /// A check's: every product that the tile takes is the tile's, of however few rows (`SkinnyKern::all_tile`).
    #[cfg(feature = "dev")]
    tiles_all: std::cell::Cell<bool>,
    sums: Sums,
    /// The same for products on a second stream beside the engine's own (`room_beside`).
    beside: std::cell::OnceCell<(Stream, Sums)>,
    sms: i32,
    /// Whether the GPU's class was measured (`measured`): its products are chosen a form.
    known: bool,
    /// Whether products of 17 rows and more can be the tile's that all processors share (`tile`): on a class measured, and on a whole Hopper GPU where that is asked for (`dense_hopper::Steps::Anew`, `Shared`).
    shared_here: bool,
    /// Whether the products that only make guesses have those of 17 rows and more on a GPU of the class of `first` whose model's have the library's (`guesses_take`). GLYD_ENGINE_DRAFT_TILE=0 (a development
    /// build's): they are made as the model's are.
    guesses_here: bool,
    /// Whether the rows of the model's own LM head have them there too (`head_takes`). A head's sums go out as they are, so what they lean by stays in the scores: this form adds 512 inputs in a row at the most.
    /// GLYD_ENGINE_HEAD_ROWS=0 (a development build's): the library's product makes them.
    head_here: bool,
    /// Whether the GPU is of the class whose first rows have a tile (`first_measured`).
    hopper: bool,
    /// GLYD_SKINNY_FORM=0, 1 or 2 (a development build's): every product by its own loads, asking ahead, or split where the GPU splits at all, whatever `form` says.
    pick: Option<Form>,
    /// GLYD_SKINNY (a development build's): 0, no product of the engine's is one of these; all, every one they take, of any size (a small random model's too, for the checks against a reference); else `faster` decides.
    engine: Option<String>,
}

/// A step's bytes in a layout (kernels/skinny.cu).
fn step_bytes(layout: u32) -> usize {
    match layout {
        INT5 => 640,
        INT6 => 768,
        _ => 512,
    }
}

/// The shared memory of a block of the tile of `m` rows (kernels/tile.cu, whose assertions hold each kernel to it): four stages of the rows' values, the codes and the scales, and a warp's sums of 16 rows; `anew`: of every 16 rows,
/// for the parts of them that are set aside.
fn tile_shared(layout: u32, m: usize, anew: bool) -> u32 {
    let places = if anew { tile_tiles(m) } else { 1 };
    (4 * (tile_tiles(m) * 16 * 128 + TILE_BLOCKS * (4 * step_bytes(layout) + 256)) + 16 * 256 * TILE_BLOCKS * places) as u32
}

/// Its bytes for the tile of the first 16 rows by `blocks` row blocks, four turns of `turn` stages.
fn first_shared(layout: u32, blocks: usize, turn: usize) -> u32 {
    (4 * turn * (FIRST_ROWS * 128 + blocks * (4 * step_bytes(layout) + 256)) + 16 * 256 * blocks) as u32
}

/// The same of the tile by 128 columns a stage, of `forms` times 8 rows (kernels/few_rows.cu, whose assertions hold each kernel to it): six stages, or five of the six-bit layout at 16 rows, and where its warps meet.
fn few_shared(layout: u32, forms: usize) -> u32 {
    let stages = if forms > 1 && layout == INT6 { 5 } else { 6 };
    (stages * (forms * FEW_ROWS * 2 * FEW_COLS + FEW_BLOCKS * (8 * step_bytes(layout) + 512)) + 4 * 256 * 16) as u32
}

/// The bytes in which the blocks of such a product hand each other the parts of an output on a GPU of `sms` processors: two blocks a processor, two places each of 16 rows by the tile's outputs, floats.
fn few_sums(sms: i32) -> usize {
    sms.max(1) as usize * 2 * 2 * FIRST_ROWS * 64 * FEW_BLOCKS * 4
}

/// The blocks of a product by that tile of `groups` times its outputs by `cols` columns on a GPU of `sms` processors, or None where the tile does not take such a matrix: columns that are no whole stages, or so many of them
/// that a block would add up more than `FEW_RUN` in a row. One block a processor, or two where each has `FEW_TWO` stages at least (humming's border lies between 7 and 14 of them: kernels/few_rows.cu says what is
/// humming's), and no more than there are stages; of a small matrix no more than leave each as many weights as `blocks_of` leaves it. A matter of the matrix and the GPU alone, never of the rows multiplied.
fn few_grid(groups: usize, cols: usize, sms: i32) -> Option<u32> {
    let (stages, sms) = (groups * (cols / FEW_COLS), sms.max(1) as usize);
    let small = groups * 64 * FEW_BLOCKS < LARGE;
    let most = if small { stages.div_ceil(SMALL_STAGES * 64 / FEW_COLS) } else { stages };
    let grid = most.min(if stages >= FEW_TWO * sms { 2 * sms } else { sms });
    (cols % FEW_COLS == 0 && grid > 0 && stages.div_ceil(grid).min(cols / FEW_COLS) <= FEW_RUN).then_some(grid as u32)
}

/// The same of the lossless layout's kernels: for `tiles` tiles of 16 rows by `blocks` row blocks, with the exceptions of a stage, 512 bytes a warp, in the scales' place, and a warp's kilobyte by which its lanes hand them out.
fn lossless_shared(tiles: usize, blocks: usize) -> u32 {
    (4 * (tiles * 16 * 128 + blocks * (4 * 1536 + 2 * 512)) + 16 * 256 * blocks + 2 * blocks * 1024) as u32
}

/// The tiles of 16 rows a product of `m` rows (1 to `TILE_ROWS`) takes by the tile.
fn tile_tiles(m: usize) -> usize {
    m.div_ceil(16).clamp(1, TILE_ROWS / 16)
}

/// The bytes of the sums the blocks of a product by the tile hand each other on a GPU of `sms` processors: a block a processor, two places each of 64 rows by the tile's outputs, floats.
fn tile_sums(sms: i32) -> usize {
    sms.max(1) as usize * 2 * TILE_ROWS * 64 * TILE_BLOCKS * 4
}

/// The most row blocks a product can be split at on a GPU of `sms` processors (the room of `parts`): twice as many blocks are then a block a processor.
fn split_blocks(sms: i32) -> usize {
    sms.max(2) as usize / 2
}

/// Whether a product can be split: not at six bits, whose steps have enough on the way without (at 16 rows the split was the slower one there).
fn splits(blocks: usize, layout: u32, sms: i32) -> bool {
    layout != INT6 && blocks <= split_blocks(sms)
}

/// Where the products of a layout take another form than their own loads (`limits`).
struct Limits {
    /// Split: at most this many row blocks for each 100 of the GPU's processors, and at least this many columns (adding the two blocks' sums costs a launch some time, which a short row block does not win back).
    split: (usize, usize),
    /// Else L2 asked ahead: at least this many columns, and fewer than this many bytes on the way for each processor by the own loads of the blocks that run at once.
    asks: (usize, usize),
}

/// The limits of `layout` at up to 8 rows, or at more, by the row blocks and the bytes there are for each processor. Measured with `skinnybench --shapes few,many --mb 2048 --m 1,4,8,16` on an L4 (58 processors), a 4080 SUPER (80) and an L40S
/// (142), 2,048 to 30,720 rows of 2,048 to 15,360 columns: at none of these shapes is the form chosen slower than the own loads. The exact four-bit layout never asks ahead at up to 8 rows: its scales take the processors longer to make, and
/// asking made it slower. On fewer than 4,096 columns asking cost the L4 time and gave the others next to nothing on launches that are short as it is: no GPU asks there.
fn limits(layout: u32, wide: bool) -> Limits {
    let (split, asks) = match (layout, wide) {
        (INT4H, false) => ((45, 10240), (0, 0)),
        (INT4H, true) => ((50, 4096), (4096, 15_000)),
        (INT4, false) => ((25, 8192), (6144, 10_000)),
        (INT4, true) => ((50, 6144), (4096, 15_000)),
        (INT5, false) => ((40, 4096), (6144, 12_500)),
        (INT5, true) => ((40, 6144), (4096, 12_500)),
        (_, _) => ((0, 0), (4096, 12_500)),
    };
    Limits { split, asks }
}

/// Whether these products were measured on a GPU's class: the Ada generation from 58 processors, by two data-centre cards (an L4 of 58 at 300 GB/s, an L40S of 142 at 864 GB/s) and a GeForce one (a 4080 SUPER of 80 at 736 GB/s). Not measured:
/// Turing, Ampere, Hopper, Blackwell and the smaller Ada GPUs, each one minute of `glyd-engine skinnybench --shapes few,many,mla,dense,qx --bits 4,5,6,13 --m 1,4,8,16 --mb 2048` (a development build's; no model needed). Their products run
/// by their own loads.
pub(crate) fn measured(cc: (i32, i32), sms: i32) -> bool {
    cc == (8, 9) && sms >= 58
}

/// The form of a product of `m` rows by a matrix of `blocks` row blocks and `cols` columns in `layout`, on a measured GPU of `sms` processors. What the own loads have on the way: each of a block's 8 warps two pairs of
/// steps with their scales.
fn form(blocks: usize, cols: usize, layout: u32, m: usize, sms: i32) -> Form {
    let (l, sms) = (limits(layout, m > 8), sms.max(1) as usize);
    let on_the_way = blocks.min(2 * sms) * 8 * 2 * (2 * step_bytes(layout) + 128);
    if splits(blocks, layout, sms as i32) && 100 * blocks <= l.split.0 * sms && cols >= l.split.1 {
        Form::Split
    } else if cols >= l.asks.0 && on_the_way < l.asks.1 * sms {
        Form::Asks
    } else {
        Form::Loads
    }
}

/// Whether the products of 1 to 16 rows by a matrix of `rows` rows (the whole one's) and `cols` columns in `layout` are these and not the library's, on a GPU of `sms` processors whose class was measured. The two differ in their
/// bits, so this is a table and never timed on the machine: equal machines answer alike. One answer for all of 1 to 16 rows, so that a row's bits are its own in every pass.
///
/// Measured 2026-12-23 as `limits`, on the L4, the 4080 SUPER and the L40S, each product against the library's at 1, 4, 8 and 16 rows. These from 2,048 rows, where they were the faster ones:
/// - Int4, Int5 and Int6 from 22 row blocks for each 100 processors: slower at 14 (L4), faster at 22 (L40S) but for two shapes there, each a little slower at one row count: 2,048 x 4,096 of Int6 at 1 row and 2,048 x 6,144 of Int4 at 16.
/// - The exact four-bit layout from 28: slower at 22 (L40S). Under 2,560 rows it takes up to 4,096 columns, or any from 50 blocks: at 40 (4080 SUPER) longer ones gained less at a few rows than they lost at 16.
/// - Not where a few more row blocks than run at once, two a processor, leave a short second wave: slower with 192 and with 161 blocks where 160 run (4080 SUPER) and with 128 where 116 do (L4).
/// - Not six bits of 12,288 columns and more with more row blocks than processors: slower at 16 rows (L4), as the processors with two blocks finish last. The exact four-bit layout loses more there at 16 rows than it gains at fewer, and
///   keeps the product it had.
fn faster(layout: u32, rows: usize, cols: usize, sms: i32) -> bool {
    let (blocks, sms) = (rows / 64, sms.max(1) as usize);
    let short_wave = blocks > 2 * sms && blocks < 3 * sms;
    let uneven = layout == INT6 && blocks > sms && cols >= 12288;
    if rows < 2048 || short_wave || uneven {
        return false;
    }
    match layout {
        INT4H => 100 * blocks >= 28 * sms && (rows >= 2560 || cols <= 4096 || 100 * blocks >= 50 * sms),
        _ => 100 * blocks >= 22 * sms,
    }
}

/// Whether the products of 1 to 16 rows by the shared tile were measured on a GPU's class: a whole Hopper GPU (2026-12-25, an H100 PCIe of 114 processors). There they are the engine's for every model, by the matrix's shape alone
/// (`first_shape`); the slices of such a GPU have the library's.
pub(crate) fn first_measured(cc: (i32, i32), sms: i32) -> bool {
    cc == (9, 0) && sms >= 114
}

/// `SkinnyKern::grid` on a GPU of `sms` processors.
fn blocks_of(outputs: usize, rows: usize, cols: usize, sms: i32) -> u32 {
    let stages = rows.div_ceil(outputs) * (cols / 64);
    (if rows < LARGE { stages.div_ceil(SMALL_STAGES) } else { stages }).min(sms.max(1) as usize) as u32
}

/// Whether a matrix of `rows` rows and `cols` columns takes the tiles that all processors share: at 17 to 64 rows all such, at 1 to 16 the larger ones (`first_rows`). A matrix of 512 rows was slower by them than by the library's product
/// while all processors shared it: those under `LARGE` rows have fewer blocks. (Beside `Form`'s, on 17 shapes in the four-bit layout, the tile of 1 to 16 rows was the faster at 16 rows on every one; at one row `Form`'s were on some matrices
/// much taller than they are wide, but a row's bits are its own at any number of rows, so one product takes them all.)
pub(crate) fn first_shape(rows: usize, cols: usize) -> bool {
    rows >= SMALL_FROM && cols >= 512
}

/// Whether a matrix of such a shape has the tile for its products of 1 to 16 rows as well.
pub(crate) fn first_rows(rows: usize, cols: usize) -> bool {
    rows >= FIRST_LARGE && rows * cols >= FIRST_WEIGHTS
}

/// Whether a matrix of `rows` rows and `cols` columns, one that the tile of 1 to 16 rows takes, has it by twelve warps on a GPU of `sms` processors: where each has `WIDE_STAGES` of its stages at least. A launch of a few stages lasts by
/// what every launch costs, and a block's part of a tile half as large again takes longer to hand over. (The limit is reckoned from the times of the tile of eight warps on an H100, not measured yet.) A matter of the matrix and the GPU alone, never of the rows multiplied: a row's bits are its own in every pass of up to 16.
fn wide_shape(rows: usize, cols: usize, sms: i32) -> bool {
    rows.div_ceil(64 * WIDE_BLOCKS) * (cols / 64) >= WIDE_STAGES * sms.max(1) as usize
}

/// Whether the products of a few rows by such a matrix are these: by `faster` on a GPU class that was measured (`known`), else as they were (`before`: these from 2,048 rows, or the library's).
pub(crate) fn ours(layout: u32, (rows, cols): (usize, usize), known: bool, sms: i32, before: bool) -> bool {
    if layout == GGUF {
        // (by classes of its own: `gguf_from`)
        false
    } else if known {
        faster(layout, rows, cols, sms)
    } else {
        before && rows >= 2048
    }
}

/// Whether the products of a few rows by a GGUF file's blocks are these on such a GPU: what a start and `glyd fit` say of the file's faster form goes by it.
pub(crate) fn gguf_here(cc: (i32, i32), sms: i32) -> bool {
    gguf_from(cc, sms, false).is_some()
}

/// The rows of a matrix of those blocks from which its products of a few rows are these on such a GPU; None where they are not (`asked`: also where no whole model was read).
fn gguf_from(cc: (i32, i32), sms: i32, asked: bool) -> Option<usize> {
    GGUF_ON.iter().find(|x| (x.0, x.1) == (cc, sms) && (x.3 || asked)).map(|x| x.2)
}

/// The kernel of a product of `m` rows, 17 to `MOST_ROWS`: the fewest tiles that hold them. Three read the weights as `form` has it for 9 to 16 rows (a product split there asks ahead here: splitting three tiles gained a step next
/// to nothing). Four, asking ahead, run one block a processor for the registers they take, and so where at most four processors in five have a block. Measured as `limits`, at 20, 24, 32 and 48 rows: the way chosen is the best or
/// close to it on the L4, the 4080 SUPER and the L40S.
fn tiles(blocks: usize, cols: usize, layout: u32, m: usize, sms: i32) -> Tiles {
    let four = (25..=32).contains(&m);
    Tiles::of(m, if four { 5 * blocks <= 4 * sms.max(1) as usize } else { form(blocks, cols, layout, m, sms) != Form::Loads })
}

/// Whether products of 25 to `MOST_ROWS` rows by a matrix of `blocks` row blocks leave the processors a second wave of a few blocks: more than three tiles run a block a processor, and a wave of a few blocks takes as long as a full
/// one. Such shapes were slower than the library's product at 32 rows on an L4 (60 blocks on its 58 processors), an RTX 4080 SUPER (84 on 80) and an L40S (161 on 142). From a sixth more blocks than processors the second wave is
/// full enough: there these were the faster ones on nearly every shape.
fn lone_wave(blocks: usize, sms: i32) -> bool {
    let sms = sms.max(1) as usize;
    blocks > sms && 6 * blocks < 7 * sms
}

/// Whether products of 17 to `MOST_ROWS` rows by a matrix of `blocks` row blocks and `cols` columns take a block's processor longer than the whole matrix takes the memory: a block is one processor's work whatever the GPU's others
/// do, and the library shares the columns out too. Such shapes (32 and 40 blocks of 6,144 columns and more) were slower than the library's product at 32 rows on an RTX 4080 SUPER and an L40S, most of them at 24 too. With 60 blocks a
/// layer's products together were still the faster on both, and on an L4, whose memory is slower for its processors, these shapes were no slower at all.
fn few_blocks(blocks: usize, cols: usize, sms: i32) -> bool {
    sms >= 60 && blocks < 48 && cols >= 6144
}

/// `SkinnyKern::lags` on a GPU of `sms` processors.
pub(crate) fn lagging(rows: usize, cols: usize, m: usize, sms: i32) -> bool {
    m > 24 && lone_wave(rows / 64, sms) || m > 16 && few_blocks(rows / 64, cols, sms)
}

/// Whether the products of 17 to 64 rows are by the shared tile with its sums begun anew: on the class whose first rows have a tile, where `steps` are to be so.
pub(crate) fn begun_anew(cc: (i32, i32), sms: i32, steps: crate::dense_hopper::Steps) -> bool {
    first_measured(cc, sms) && steps == crate::dense_hopper::Steps::Anew
}

/// Whether the lossless layout's products of up to 128 rows are the engine's own on a whole Hopper GPU: only where a development build asks for them (GLYD_ENGINE_FEW_LOSSLESS=1; those of 17 to 64
/// as GLYD_ENGINE_STEP_ROWS says too). The library's were the faster ones at 33 to 37 of 41 shapes at each of 1, 4, 8 and 16 rows, and at all but one of up to 27 at 65 and at 128 (H100 PCIe, 2026-12-25).
pub(crate) fn few_lossless() -> bool {
    crate::tune!("GLYD_ENGINE_FEW_LOSSLESS").is_some_and(|v| v != "0")
}

/// The kernels of a layout's products of 17 rows and more, one a number of tiles (`Tiles`' order).
macro_rules! tiles {
    ($dev:ident, $($k:ident),+) => { [$($dev.by_args::<crate::kt::$k>()?),+] };
}

/// The split products' sums and counts, and the tile's (`tile_sums`, two for each of `TILE_GROUPS`): never at once, one stream runs them in turn, and each leaves its counts at 0. `few`: the sums of the tile that counts nothing, all of
/// its bits set where there is none (kernels/few_rows.cu, `NONE`), before each product and after it.
struct Sums {
    parts: crate::dev::Buf,
    done: crate::dev::Buf,
    few: Option<crate::dev::Buf>,
}

impl Sums {
    /// On a GPU of `sms` processors, with room for the tile's where it is `tiled`, and for those of the tile that counts nothing where it is there (`few`).
    fn new(sms: i32, tiled: bool, few: bool) -> Result<Sums> {
        Ok(Sums {
            few: if few { Some(crate::dev::Buf::filled(few_sums(sms), 0xFF)?) } else { None },
            // (fp32 sums of 8 warps, 16 rows of x and 64 of W a row block)
            parts: crate::dev::Buf::new((split_blocks(sms) * 8 * 16 * 64 * 4).max(if tiled { tile_sums(sms) } else { 0 }))?,
            done: crate::dev::Buf::zeroed(split_blocks(sms).max(if tiled { 2 * TILE_GROUPS } else { 0 }) * 4)?,
        })
    }
}

impl SkinnyKern {
    /// Room for the sums of products on `s`, a second stream beside the engine's own (src/aside.rs): what two launches at a time add up must not be in one place.
    pub(crate) fn room_beside(&self, s: Stream) -> Result<()> {
        let sums = Sums::new(self.sms, self.known || self.first.is_some(), self.few.is_some())?;
        self.beside.set((s, sums)).map_err(|_| crate::ffi::Error("a second room for the sums of products beside others".into()))
    }

    /// The sums and the counts of a product on `s`.
    fn sums(&self, s: Stream) -> (u64, u64) {
        let of = self.sums_of(s);
        (of.parts.ptr, of.done.ptr)
    }

    fn sums_of(&self, s: Stream) -> &Sums {
        self.beside.get().filter(|b| b.0 == s).map_or(&self.sums, |b| &b.1)
    }

    pub fn load(dev: &Dev) -> Result<SkinnyKern> {
        let known = measured(dev.cc, dev.sms);
        // (development builds: GLYD_ENGINE_FIRST_ROWS=0 keeps the products from before the tile of the first rows; GLYD_ENGINE_TILES=0 and any GLYD_SKINNY leave the first rows to the products they name)
        let (tiles, engine) = (crate::tune!("GLYD_ENGINE_TILES"), crate::tune!("GLYD_SKINNY"));
        let kept = crate::tune!("GLYD_ENGINE_FIRST_ROWS").as_deref() == Some("0");
        let first = first_measured(dev.cc, dev.sms) && !kept && tiles.as_deref() != Some("0") && engine.is_none();
        // (GLYD_ENGINE_FIRST_WIDE=0, a development build's: that tile by eight warps for every matrix, as before the one by twelve)
        let wide = crate::tune!("GLYD_ENGINE_FIRST_WIDE");
        let few = first && crate::tune!("GLYD_ENGINE_FEW_TILE").as_deref() != Some("0");
        // (a whole Hopper GPU's steps of 17 rows and more by the shared tile, its sums begun anew: `dense_hopper::Steps`)
        let steps = crate::dense_hopper::Steps::asked();
        let model = first && begun_anew(dev.cc, dev.sms, steps);
        // (the products that only make guesses have it too where the model's are asked to be the library's; and a head's have it beside the tiles of a step's rows, which write no floats)
        let tiles_beside = steps == crate::dense_hopper::Steps::Tiles;
        let asked = tiles_beside || matches!(steps, crate::dense_hopper::Steps::Library | crate::dense_hopper::Steps::Anew);
        let guesses = first && asked && crate::tune!("GLYD_ENGINE_DRAFT_TILE").as_deref() != Some("0");
        let head = first && asked && crate::tune!("GLYD_ENGINE_HEAD_ROWS").as_deref() != Some("0");
        let anew = guesses || head || model;
        let shared = known || model || first && steps == crate::dense_hopper::Steps::Shared;
        // (a check's order of its own for every product, `all_tile`, is that tile's beside the others too)
        let fits = shared || tiles_beside && anew;
        let kern = SkinnyKern {
            x: [
                [dev.by_args::<crate::kt::skinnyx4>()?, dev.by_args::<crate::kt::skinnyx5>()?, dev.by_args::<crate::kt::skinnyx6>()?],
                [dev.by_args::<crate::kt::skinnya4>()?, dev.by_args::<crate::kt::skinnya5>()?, dev.by_args::<crate::kt::skinnya6>()?],
            ],
            x4h: [dev.by_args::<crate::kt::skinnyx4h>()?, dev.by_args::<crate::kt::skinnya4h>()?],
            gguf: [dev.by_args::<crate::kt::ggufrows8>()?, dev.by_args::<crate::kt::ggufrows16>()?],
            gguf_from: gguf_from(dev.cc, dev.sms, crate::tune!("GLYD_ENGINE_GGUF_ROWS").as_deref() == Some("1")),
            split: [dev.by_args::<crate::kt::skinnys4>()?, dev.by_args::<crate::kt::skinnys5>()?, dev.by_args::<crate::kt::skinnys4h>()?],
            tiles: [
                tiles!(dev, skinnyt3l4, skinnyt3a4, skinnyt4l4, skinnyt4o4, skinnyt6o4),
                tiles!(dev, skinnyt3l5, skinnyt3a5, skinnyt4l5, skinnyt4o5, skinnyt6o5),
                tiles!(dev, skinnyt3l6, skinnyt3a6, skinnyt4l6, skinnyt4o6, skinnyt6o6),
                tiles!(dev, skinnyt3l4h, skinnyt3a4h, skinnyt4l4h, skinnyt4o4h, skinnyt6o4h),
            ],
            shared: if anew {
                [
                    tiles!(dev, rowtile1al4, rowtile2al4, rowtile3al4, rowtile4al4),
                    tiles!(dev, rowtile1al5, rowtile2al5, rowtile3al5, rowtile4al5),
                    tiles!(dev, rowtile1al6, rowtile2al6, rowtile3al6, rowtile4al6),
                    tiles!(dev, rowtile1al4h, rowtile2al4h, rowtile3al4h, rowtile4al4h),
                ]
            } else {
                [
                    tiles!(dev, rowtile1l4, rowtile2l4, rowtile3l4, rowtile4l4),
                    tiles!(dev, rowtile1l5, rowtile2l5, rowtile3l5, rowtile4l5),
                    tiles!(dev, rowtile1l6, rowtile2l6, rowtile3l6, rowtile4l6),
                    tiles!(dev, rowtile1l4h, rowtile2l4h, rowtile3l4h, rowtile4l4h),
                ]
            },
            anew,
            #[cfg(feature = "dev")]
            tiles_all: Default::default(),
            first: if first { Some(tiles!(dev, rowtile1wl4, rowtile1wl5, rowtile1wl6, rowtile1wl4h)) } else { None },
            wide: match wide.as_deref() {
                _ if !first => None,
                Some("0") => None,
                Some("1") => Some(Wide { kernels: tiles!(dev, firstrows1l4, firstrows1l5, firstrows1l6, firstrows1l4h), turn: 1, all: false }),
                asked => Some(Wide { kernels: tiles!(dev, firstrows2l4, firstrows2l5, firstrows2l6, firstrows2l4h), turn: 2, all: asked == Some("all") }),
            },
            few: if few {
                Some([tiles!(dev, fewrows1l4, fewrows1l5, fewrows1l6, fewrows1l4h), tiles!(dev, fewrows2l4, fewrows2l5, fewrows2l6, fewrows2l4h)])
            } else {
                None
            },
            heads_few: crate::tune!("GLYD_ENGINE_HEAD_FEW").as_deref() != Some("0"),
            whole: if first && whole::here().is_some() { Some(whole::WholeRows::load(dev)?) } else { None },
            whole_all: whole::here().is_some_and(|w| w.all),
            begins: if crate::tune!("GLYD_ENGINE_EARLY").as_deref() == Some("0") { Begins::After } else { Begins::Early },
            first_lossless: if first && few_lossless() {
                Some((dev.by_args::<crate::kt::rowtile1wl12>()?, tiles!(dev, rowtile2l12, rowtile3l12, rowtile4l12)))
            } else {
                None
            },
            two: if first && crate::tune!("GLYD_ENGINE_PAIR_TILE").as_deref() != Some("0") { Some(SkinnyKern::pairs(dev, few)?) } else { None },
            small: crate::tune!("GLYD_ENGINE_SMALL_TILE").is_some_and(|v| v != "0"),
            first_all: tiles.as_deref() == Some("all"),
            tiles_from: if shared { tiles.and_then(|v| v.parse().ok()).map_or(17, |n: usize| if n == 0 { usize::MAX } else { n.max(17) }) } else { usize::MAX },
            sums: Sums::new(dev.sms, known || first, few)?,
            beside: Default::default(),
            sms: dev.sms,
            known,
            shared_here: fits,
            guesses_here: guesses,
            head_here: head,
            hopper: first_measured(dev.cc, dev.sms) && !kept,
            pick: crate::tune!("GLYD_SKINNY_FORM").map(|v| match v.as_str() {
                "0" => Form::Loads,
                "1" => Form::Asks,
                _ => Form::Split,
            }),
            engine,
        };
        // (the tile's stages are more than the 48 KiB a kernel may ask for unasked)
        if shared || guesses || head {
            for (kernels, layout) in kern.shared.iter().zip([INT4, INT5, INT6, INT4H]) {
                for (k, m) in kernels.iter().zip([16, 32, 48, 64]) {
                    k.allow_smem(tile_shared(layout, m, anew))?;
                }
            }
        }
        for (k, layout) in kern.first.iter().flatten().zip([INT4, INT5, INT6, INT4H]) {
            k.allow_smem(first_shared(layout, FIRST_BLOCKS, 1))?;
        }
        if let Some(w) = &kern.wide {
            for (k, layout) in w.kernels.iter().zip([INT4, INT5, INT6, INT4H]) {
                k.allow_smem(first_shared(layout, WIDE_BLOCKS, w.turn))?;
            }
        }
        for (of, forms) in kern.few.iter().flatten().zip(1..) {
            for (k, layout) in of.iter().zip([INT4, INT5, INT6, INT4H]) {
                k.allow_smem(few_shared(layout, forms))?;
            }
        }
        if let Some((one, more)) = &kern.first_lossless {
            one.allow_smem(lossless_shared(1, FIRST_BLOCKS))?;
            for (k, tiles) in more.iter().zip(2..) {
                k.allow_smem(lossless_shared(tiles, TILE_BLOCKS))?;
            }
        }
        Ok(kern)
    }

    /// The kernels of `first_two`, those of the tile by 128 columns a stage among them where that is the one (`few`).
    fn pairs(dev: &Dev, few: bool) -> Result<Pairs> {
        let tile = tiles!(dev, pairrows1l4, pairrows1l5, pairrows1l6, pairrows1l4h);
        for (k, layout) in tile.iter().zip([INT4, INT5, INT6, INT4H]) {
            k.allow_smem(first_shared(layout, FIRST_BLOCKS, 1))?;
        }
        if !few {
            return Ok(Pairs { tile, few: None });
        }
        let few = [tiles!(dev, fewpair1l4, fewpair1l5, fewpair1l6, fewpair1l4h), tiles!(dev, fewpair2l4, fewpair2l5, fewpair2l6, fewpair2l4h)];
        for (of, forms) in few.iter().zip(1..) {
            for (k, layout) in of.iter().zip([INT4, INT5, INT6, INT4H]) {
                k.allow_smem(few_shared(layout, forms))?;
            }
        }
        Ok(Pairs { tile, few: Some(few) })
    }

    /// `m` rows by the matrix `w` of a `layout` that these take, by `grid` blocks of the tile by 128 columns a stage (`few_grid`), begun as `begins` says.
    ///
    /// # Safety
    /// As `first`.
    unsafe fn few(
        &self,
        (few, begins): (&Few, Begins),
        s: Stream,
        (layout, w): (u32, FewOf),
        x: u64,
        (y, wide): (u64, bool),
        (m, grid): (usize, u32),
    ) -> Result<()> {
        let Some(parts) = &self.sums_of(s).few else { return err("the tile by 128 columns a stage has no room for its sums here") };
        let l = [INT4, INT5, INT6, INT4H].iter().position(|&l| l == layout).expect("a layout these take");
        let ((early, told), forms, (data, scales, base, rows, cols)) = (begins.as_launched(), m.div_ceil(FEW_ROWS), w);
        launch!(few[forms - 1][l], [grid, 1, 1], [256, 1, 1], smem few_shared(layout, forms), early early, s; data, scales, x, y, rows, cols, m as i32, base, wide as i32, parts.ptr, told)
    }

    /// Whether the tiles of the lossless layout read `w`: one of that layout, its arrays where copies of 16 bytes may start, its rows in whole blocks.
    fn reads_lossless(&self, w: &Pack) -> bool {
        self.first_lossless.is_some() && crate::dense_hopper::exceptions(w).is_some() && w.rows > 0 && w.rows % 64 == 0 && w.cols > 0
    }

    /// Whether the tile that all processors share takes `w`, a matrix of `whole` rows: `tile_reads` it, and a GPU class it was measured on.
    fn tile_fits(&self, w: &Pack, whole: usize) -> bool {
        self.shared_here && self.tile_reads(w, whole)
    }

    /// Whether that tile is here at all: for the model's products, for its head's or for those that make guesses.
    fn tile_here(&self) -> bool {
        self.shared_here || self.guesses_here || self.head_here
    }

    /// Whether that tile's kernels read `w`: the whole matrix here (a slice's share of the processors would be another, and so its sums), and columns a multiple of the tile's 64.
    fn tile_reads(&self, w: &Pack, whole: usize) -> bool {
        (SkinnyKern::takes(w) || !self.anew && self.reads_lossless(w))
            && w.rows as usize == whole
            && w.cols % 64 == 0
            && whole.div_ceil(64 * TILE_BLOCKS) <= TILE_GROUPS
    }

    /// Whether the engine's products of `m` rows, all of them rows that decode, are the tile's for `w`, which has the few-row products (`chosen`).
    pub fn tiled(&self, w: &Pack, whole: usize, m: usize) -> bool {
        #[cfg(feature = "dev")]
        if self.tiles_all.get() && m <= TILE_ROWS {
            return self.tile_fits(w, whole);
        }
        (17..=TILE_ROWS).contains(&m) && m >= self.tiles_from && self.tile_fits(w, whole)
    }

    /// Whether a product of `m` rows by `w`, a matrix of `whole` rows in a block layout, is the tile's where it only makes guesses, on a GPU whose model's steps have the library's products
    /// (`dense_hopper::Steps::Library`): of a shape that `first_takes`, whatever the rows are. In every shape of those timed on an H100 (256 to 248,320 rows by 512 to 19,968 columns, four to six bits, 17 to 64 rows) it was
    /// the faster one. A row's bits are then the same at any number of rows from 17 to `TILE_ROWS`, and others than in a pass of up to 16.
    pub fn guesses_take(&self, w: &Pack, whole: usize, m: usize) -> bool {
        self.guesses_here && self.anew_takes(w, whole, m)
    }

    /// Whether `m` rows of the model's own LM head `w` are the tile's (`head_here`).
    pub fn head_takes(&self, w: &Pack, whole: usize, m: usize) -> bool {
        self.head_here && self.anew_takes(w, whole, m)
    }

    /// Whether the form whose sums are begun anew takes `m` rows by `w`, whatever they are for.
    fn anew_takes(&self, w: &Pack, whole: usize, m: usize) -> bool {
        (17..=TILE_ROWS).contains(&m) && SkinnyKern::takes(w) && self.tile_reads(w, whole) && self.first_takes(w, whole)
    }

    /// No product is the tile's from now on (`Dyn::hold_rows`).
    #[cfg(feature = "dev")]
    pub fn no_tile(&mut self) {
        self.tiles_from = usize::MAX;
        (self.guesses_here, self.head_here) = (false, false);
    }

    /// The products of 16 rows and fewer are the tile's too from now on, or as before again: a check's, for a pass whose sums are rounded in another order and nothing else is changed.
    #[cfg(feature = "dev")]
    pub fn all_tile(&self, on: bool) {
        self.tiles_all.set(on);
    }

    /// Whether the tiles that all processors share take `w`, a matrix of `whole` rows: the whole matrix here, as `tile_fits` has it, of a shape measured. Never a matter of how many rows there are, nor of what they are.
    pub fn first_takes(&self, w: &Pack, whole: usize) -> bool {
        self.first.is_some()
            && (SkinnyKern::takes(w) || self.reads_lossless(w))
            && w.rows as usize == whole
            && w.cols % 64 == 0
            && whole.div_ceil(64 * FIRST_BLOCKS) <= TILE_GROUPS
            && (self.first_all || first_shape(whole, w.cols as usize))
    }

    /// Whether the products of 1 to 16 rows by such a matrix are the tile's of so many (`first`): never a matter of how many rows there are, so a row's bits are its own in every pass of up to 16.
    pub fn first_rows_take(&self, w: &Pack, whole: usize) -> bool {
        self.first_takes(w, whole) && (self.first_all || self.small || first_rows(whole, w.cols as usize))
    }

    /// Whether the products of 1 to 16 rows by an LM head `w`, a matrix of `whole` rows that `first_rows_take`, are the tile's too: where the tile is the one by 128 columns a stage, which adds at most a quarter of a head's columns up in
    /// a row. A head's sums go out as they are, not rounded, so what they lean by stays in the scores, and it grows with the inputs added in a row.
    pub fn heads_take(&self, w: &Pack, whole: usize) -> bool {
        self.heads_few
            && self.few.is_some()
            && self.first_rows_take(w, whole)
            && SkinnyKern::takes(w)
            && few_grid(whole.div_ceil(64 * FEW_BLOCKS), w.cols as usize, self.sms).is_some()
    }

    /// The blocks of a product by a tile of `outputs` rows of a matrix of `rows` by `cols`: one a processor, no more than there are stages, and of a small matrix no more than leave each `SMALL_STAGES`.
    fn grid(&self, outputs: usize, rows: usize, cols: usize) -> u32 {
        blocks_of(outputs, rows, cols, self.sms)
    }

    /// `gemv` of 1 to `FIRST_ROWS` rows by the tile that all processors share (`wide`: y of floats, the sums as they are), of a matrix it takes (`first_takes`). A row's bits are its own at any number of rows.
    ///
    /// # Safety
    /// As `gemv` (`gemv_wide`), x aligned to 16 bytes; and the matrix's own bytes are not what the launch just before it on the stream writes (`Begins::Early` reads them before that one has ended).
    pub unsafe fn first(&self, s: Stream, w: &Pack, x: u64, (y, wide): (u64, bool), m: usize) -> Result<()> {
        if !self.first_takes(w, w.rows as usize) || !(1..=FIRST_ROWS).contains(&m) || x % 16 != 0 {
            return err(format!("a tile of {m} rows by {} x {}: a matrix it takes, 1 to {FIRST_ROWS} rows aligned to 16 bytes", w.rows, w.cols));
        }
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        let grid = |blocks: usize| self.grid(64 * blocks, rows, cols);
        if let (Words::Twelve { exc, exc_base, sym }, Some((k, _))) = (w.words, &self.first_lossless) {
            let (parts, done) = self.sums(s);
            return launch!(k, [grid(FIRST_BLOCKS), 1, 1], [256, 1, 1], smem lossless_shared(1, FIRST_BLOCKS), s; w.data, exc, exc_base, x, y, w.rows as i32, w.cols as i32, m as i32, sym[0], wide as i32, parts, done);
        }
        let (Words::Tiered { blocks, tiers, .. }, Some(kernels)) = (w.words, &self.first) else {
            return err("the tile of 1 to 16 rows has no kernel here, or not this layout's words");
        };
        let layout = tiers[0] >> 24;
        let b = [INT4, INT5, INT6, INT4H].iter().position(|&l| l == layout).expect("a layout these take");
        let base = if layout == INT4H { tiers[1] } else { 0 };
        if let (Some(few), Some(grid)) = (&self.few, few_grid(rows.div_ceil(64 * FEW_BLOCKS), cols, self.sms)) {
            let of = (w.data, blocks, base, w.rows as i32, w.cols as i32);
            // SAFETY: as the caller's.
            return unsafe { self.few((few, self.begins), s, (layout, of), x, (y, wide), (m, grid)) };
        }
        let (k, blocks_of_tile, turn) = match &self.wide {
            Some(k) if k.all || wide_shape(rows, cols, self.sms) => (&k.kernels[b], WIDE_BLOCKS, k.turn),
            _ => (&kernels[b], FIRST_BLOCKS, 1),
        };
        let shared = first_shared(layout, blocks_of_tile, turn);
        let ((early, told), (parts, done)) = (self.begins.as_launched(), self.sums(s));
        launch!(k, [grid(blocks_of_tile), 1, 1], [64 * blocks_of_tile as u32, 1, 1], smem shared, early early, s; w.data, blocks, x, y, w.rows as i32, w.cols as i32, m as i32, base, wide as i32, parts, done, told)
    }

    /// Whether one launch ever makes two products here (`first_two`).
    pub fn makes_two(&self) -> bool {
        self.two.is_some()
    }

    /// Whether the products of 1 to `FIRST_ROWS` rows by `a` and by `b`, two whole matrices that multiply the same rows, are one launch of that tile here (`first_two`): of one layout and as many columns, the first one the
    /// tile's anyway, by eight warps (one that the wider tile takes gives every processor enough to do, beside which a second launch is little), and no more groups than there are counts for. Never a matter of the rows.
    pub fn two_take(&self, a: &Pack, b: &Pack) -> bool {
        let (whole, cols) = (|w: &Pack| w.rows as usize, a.cols as usize);
        let layout = |w: &Pack| match w.words {
            Words::Tiered { tiers, .. } => Some(tiers[0] >> 24),
            _ => None,
        };
        self.two.is_some()
            && [a, b].iter().all(|w| SkinnyKern::takes(w))
            && a.cols == b.cols
            && layout(a) == layout(b)
            && b.rows <= a.rows
            && self.first_rows_take(a, whole(a))
            && !self.wide.as_ref().is_some_and(|k| k.all || wide_shape(whole(a), cols, self.sms))
            && [a, b].map(|w| whole(w).div_ceil(64 * FIRST_BLOCKS)).iter().sum::<usize>() <= TILE_GROUPS
    }

    /// The products of 1 to `FIRST_ROWS` rows by two matrices of the same input in one launch, where `two_take`s them: ya [m, a's rows] and yb [m, b's rows], both bf16. A row's bits are its own at any number of rows; they
    /// are those of `first`'s tile by one matrix that has b's rows behind a's, with a's filled up to a whole group.
    ///
    /// # Safety
    /// As `first`, for both matrices and both outputs.
    pub unsafe fn first_two(&self, s: Stream, (a, ya): (&Pack, u64), (b, yb): (&Pack, u64), x: u64, m: usize) -> Result<()> {
        let Some(kernels) = self.two.as_ref().filter(|_| self.two_take(a, b) && (1..=FIRST_ROWS).contains(&m) && x % 16 == 0) else {
            return err(format!(
                "one tile of {m} rows by {} x {} and {} x {}: two matrices it takes, 1 to {FIRST_ROWS} rows aligned to 16 bytes",
                a.rows, a.cols, b.rows, b.cols
            ));
        };
        // SAFETY: as the caller's.
        unsafe { self.launch_two(kernels, s, (a, ya), (b, yb), x, m) }
    }

    /// `first_two`'s launch by `kernels`, of two matrices that these take.
    ///
    /// # Safety
    /// As `first_two`.
    unsafe fn launch_two(&self, kernels: &Pairs, s: Stream, (a, ya): (&Pack, u64), (b, yb): (&Pack, u64), x: u64, m: usize) -> Result<()> {
        let (Words::Tiered { blocks: sa, tiers, .. }, Words::Tiered { blocks: sb, tiers: tb, .. }) = (a.words, b.words) else {
            return err("the tile over two matrices reads the block words of the Int4, Int5 and Int6 layouts");
        };
        let layout = tiers[0] >> 24;
        let l = [INT4, INT5, INT6, INT4H].iter().position(|&l| l == layout).expect("a layout these take");
        let base = |tiers: [u32; 3]| if layout == INT4H { tiers[1] } else { 0 };
        let ((early, told), (parts, done)) = (self.begins.as_launched(), self.sums(s));
        let groups = [a, b].map(|w| (w.rows as usize).div_ceil(64 * FEW_BLOCKS)).iter().sum();
        if let (Some(few), Some(grid), Some(parts)) = (&kernels.few, few_grid(groups, a.cols as usize, self.sms), &self.sums_of(s).few) {
            let forms = m.div_ceil(FEW_ROWS);
            return launch!(few[forms - 1][l], [grid, 1, 1], [256, 1, 1], smem few_shared(layout, forms), early early, s; a.data, sa, b.data, sb, x, ya, yb, a.rows as i32, b.rows as i32, a.cols as i32, m as i32, base(tiers), base(tb), parts.ptr, told);
        }
        let group = 64 * FIRST_BLOCKS;
        let grid = self.grid(group, (a.rows as usize).next_multiple_of(group) + b.rows as usize, a.cols as usize);
        launch!(kernels.tile[l], [grid, 1, 1], [group as u32, 1, 1], smem first_shared(layout, FIRST_BLOCKS, 1), early early, s; a.data, sa, b.data, sb, x, ya, yb, a.rows as i32, b.rows as i32, a.cols as i32, m as i32, base(tiers), base(tb), parts, done, told)
    }

    /// Whether products of 17 to `TILE_ROWS` rows are the tile's here, where it takes the matrix.
    pub fn tile_on(&self) -> bool {
        self.tiles_from <= TILE_ROWS
    }

    /// `gemv` of 1 to `TILE_ROWS` rows by the tile that all processors share (`wide`: y of floats, the sums as they are). A row's bits are its own at any number of rows here; they are not those of `gemv`,
    /// which adds the columns up in another order.
    ///
    /// # Safety
    /// As `gemv` (`gemv_wide`), x aligned to 16 bytes.
    pub unsafe fn tile(&self, s: Stream, w: &Pack, x: u64, (y, wide): (u64, bool), m: usize) -> Result<()> {
        if !self.tile_here() || !self.tile_reads(w, w.rows as usize) || !(1..=TILE_ROWS).contains(&m) || x % 16 != 0 {
            return err(format!(
                "a shared tile of {m} rows by {} x {}: columns in 64s, 1 to {TILE_ROWS} rows aligned to 16 bytes, on a GPU class it was measured on",
                w.rows, w.cols
            ));
        }
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        // (the matrices that only Hopper's tiles take, no others, are small ones: `first_takes`)
        let grid = self.grid(64 * TILE_BLOCKS, rows, cols);
        if let (Words::Twelve { exc, exc_base, sym }, Some((_, k))) = (w.words, &self.first_lossless) {
            // (no tile of 16 rows alone: fewer take the next one)
            let (tiles, (parts, done)) = (tile_tiles(m).max(2), self.sums(s));
            return launch!(k[tiles - 2], [grid, 1, 1], [128, 1, 1], smem lossless_shared(tiles, TILE_BLOCKS), s; w.data, exc, exc_base, x, y, w.rows as i32, w.cols as i32, m as i32, sym[0], wide as i32, parts, done);
        }
        let Words::Tiered { blocks, tiers, .. } = w.words else { return err("the shared tile takes the block words of the Int4, Int5 and Int6 layouts") };
        let layout = tiers[0] >> 24;
        let b = [INT4, INT5, INT6, INT4H].iter().position(|&l| l == layout).expect("a layout these take");
        let base = if layout == INT4H { tiers[1] } else { 0 };
        let (parts, done) = self.sums(s);
        launch!(self.shared[b][tile_tiles(m) - 1], [grid, 1, 1], [128, 1, 1], smem tile_shared(layout, m, self.anew), s; w.data, blocks, x, y, w.rows as i32, w.cols as i32, m as i32, base, wide as i32, parts, done)
    }

    /// Whether `w` is a matrix these products take: the Int4, Int5 or Int6 layout (tiered words), rows a multiple of 64, columns of 32.
    pub fn takes(w: &Pack) -> bool {
        let layout = |tiers: [u32; 3]| match tiers[0] >> 24 {
            INT4 | INT5 | INT6 | INT4H => true,
            // (where every block's type is one these read)
            GGUF => tiers[1] != 0 && tiers[1] & !crate::gguf_held::FEW_ROWS == 0,
            _ => false,
        };
        matches!(w.words, Words::Tiered { tiers, .. } if layout(tiers)) && w.rows > 0 && w.rows % 64 == 0 && w.cols > 0 && w.cols % 32 == 0
    }

    /// The most rows the engine gives one of these products: `MOST_ROWS` on a GPU class that was measured, 16 on another (there too `MOST_ROWS` where a development build takes them for every matrix: how such a class is checked).
    pub fn most(&self) -> usize {
        if self.known || self.engine.as_deref() == Some("all") {
            MOST_ROWS
        } else {
            16
        }
    }

    /// Whether the products of `m` rows by a matrix of `rows` rows and `cols` columns take longer than the library's though they are the engine's at 1 to 16 rows (`lone_wave`, `few_blocks`).
    pub fn lags(&self, rows: usize, cols: usize, m: usize) -> bool {
        lagging(rows, cols, m, self.sms)
    }

    /// `lags` of the products by `w`, `whole` the rows of the whole matrix: a GGUF file's blocks are read anew for each 16 rows, where the library's product reads them once.
    pub fn lags_by(&self, w: &Pack, whole: usize, m: usize) -> bool {
        if of_gguf(w) {
            return m > GGUF_ROWS;
        }
        self.lags(whole, w.cols as usize, m)
    }

    /// Whether the products of 1 to 16 rows on Hopper begin before the launch before them has ended.
    pub(crate) fn early(&self) -> bool {
        self.begins != Begins::After
    }

    /// Whether this is a whole Hopper GPU, where a model's description chooses no product but for exact replies (`Dyn::skinny_takes`).
    pub fn hopper(&self) -> bool {
        self.hopper
    }

    /// Whether the engine's products of 1 to `most` rows by `w` are these and not the library's, `whole` the rows of the whole matrix (`w` may be a slice of it). A GPU class nobody measured keeps the product it had: these
    /// from 2,048 rows if `before` (`few_rows_as_before`), else the library's. Never a matter of how many rows there are: a row's bits are
    /// then its own in every pass of up to `most`.
    pub fn chosen(&self, w: &Pack, whole: usize, before: bool) -> bool {
        let Words::Tiered { tiers, .. } = w.words else { return false };
        SkinnyKern::takes(w)
            && match self.engine.as_deref() {
                Some("0") => false,
                Some("all") => true,
                _ if of_gguf(w) => self.gguf_from.is_some_and(|from| whole >= from),
                _ => ours(tiers[0] >> 24, (whole, w.cols as usize), self.known, self.sms, before),
            }
    }

    /// y [m, rows] (bf16) = x [m, cols] (bf16) W^T for `w` in the Int4, Int5 or Int6 layout, `m` from 1 to `MOST_ROWS`, on `s`: the same bf16 weights and fp32 sums as `Lib::linear` makes (the same error against the exact product).
    /// On a large matrix they take about the time the card's memory needs to give its bytes, at up to 16 rows; the library's products take longer.
    ///
    /// # Safety
    /// Live device buffers: `w`'s, x of m x cols bf16 words (4-byte aligned), y of m x rows.
    pub unsafe fn gemv(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize) -> Result<()> {
        self.gemv_rows(s, w, x, (y, false), m, 0, w.rows as usize)
    }

    /// `gemv` with its sums not rounded: y [m, rows] of floats.
    ///
    /// # Safety
    /// As `gemv`, y of m x rows floats.
    pub unsafe fn gemv_wide(&self, s: Stream, w: &Pack, x: u64, y: u64, m: usize) -> Result<()> {
        self.gemv_rows(s, w, x, (y, true), m, 0, w.rows as usize)
    }

    /// `gemv`'s rows r0 to r1 alone (multiples of 64; a 64-row block's bytes are its own, in order), into their places of y [m, rows]; `wide`: of floats, the sums as they are.
    ///
    /// # Safety
    /// As `gemv`.
    unsafe fn gemv_rows(&self, s: Stream, w: &Pack, x: u64, (y, wide): (u64, bool), m: usize, r0: usize, r1: usize) -> Result<()> {
        let Words::Tiered { blocks, tiers, .. } = w.words else { return err("the skinny products take the block words of the Int4, Int5 and Int6 layouts") };
        let layout = tiers[0] >> 24;
        if !SkinnyKern::takes(w) || !(1..=MOST_ROWS).contains(&m) || x % 4 != 0 || r0 % 64 != 0 || r1 % 64 != 0 || r0 >= r1 || r1 > w.rows as usize {
            return err(format!("a skinny product of {m} rows over rows {r0} to {r1} of {} x {} of layout {layout}: the Int4, Int5 or Int6 layout (rows in 64s, columns in 32s), 1 to {MOST_ROWS} rows and 4-byte aligned x are wanted", w.rows, w.cols));
        }
        if layout == GGUF {
            // (a row block's place in the data is in its word; more rows than a launch takes, a launch for each 16: a row's bits are its own)
            let (table, n, own) = (blocks + 4 * (r0 / 64) as u64, ((r1 - r0) / 64) as u32, if wide { 4 } else { 2 });
            for at in (0..m).step_by(GGUF_ROWS) {
                let rows = GGUF_ROWS.min(m - at);
                let (x, y) = (x + (at * w.cols as usize * 2) as u64, y + (own * (at * w.rows as usize + r0)) as u64);
                launch!(self.gguf[(rows > 8) as usize], [n, 1, 1], [256, 1, 1], s; w.data, table, x, y, w.rows as i32, w.cols as i32, rows as i32, wide as i32)?;
            }
            return Ok(());
        }
        // (kernels/skinny.cu: a block of 64 rows is ks steps of SB bytes and ks / 2 words of 128 bytes)
        let (sb, ks, b0, n) = (step_bytes(layout), (w.cols / 16) as u64, (r0 / 64) as u64, (r1 - r0) / 64);
        let (data, scales, y) = (w.data + b0 * ks * sb as u64, blocks + b0 * (ks / 2) * 128, y + if wide { 4 } else { 2 } * r0 as u64);
        let threads = [256, 1, 1];
        let base = if layout == INT4H { tiers[1] } else { 0 };
        if m > 16 {
            let b = [INT4, INT5, INT6, INT4H].iter().position(|&l| l == layout).expect("a layout these take");
            let k = self.tiles(n, w.cols as usize, layout, m);
            return launch!(self.tiles[b][k as usize], [n as u32, 1, 1], threads, s; data, scales, x, y, w.rows as i32, w.cols as i32, m as i32, base, wide as i32);
        }
        let ask = match self.form(n, w.cols as usize, layout, m) {
            Form::Split => {
                let b = [INT4, INT5, INT4H].iter().position(|&l| l == layout).expect("a layout that is split");
                let (parts, done) = self.sums(s);
                return launch!(self.split[b], [n as u32, 2, 1], [128, 1, 1], s; data, scales, x, y, w.rows as i32, w.cols as i32, m as i32, base, parts, done, wide as i32);
            }
            Form::Asks => 1,
            Form::Loads => 0,
        };
        if layout == INT4H {
            return launch!(self.x4h[ask], [n as u32, 1, 1], threads, s; data, scales, x, y, w.rows as i32, w.cols as i32, m as i32, base, wide as i32);
        }
        let b = [INT4, INT5, INT6].iter().position(|&l| l == layout).expect("a layout these take");
        launch!(self.x[ask][b], [n as u32, 1, 1], threads, s; data, scales, x, y, w.rows as i32, w.cols as i32, m as i32, wide as i32)
    }

    /// `form`'s, or the development build's own pick (split where the layout is and there is room for the sums, else asking).
    fn form(&self, blocks: usize, cols: usize, layout: u32, m: usize) -> Form {
        match self.pick {
            Some(Form::Split) if !splits(blocks, layout, self.sms) => Form::Asks,
            Some(f) => f,
            None if self.known => form(blocks, cols, layout, m, self.sms),
            None => Form::Loads,
        }
    }

    /// `tiles`' for 17 rows and more, or the development build's own pick (a split product asks ahead here).
    fn tiles(&self, blocks: usize, cols: usize, layout: u32, m: usize) -> Tiles {
        match self.pick {
            Some(f) => Tiles::of(m, f != Form::Loads),
            None if self.known => tiles(blocks, cols, layout, m, self.sms),
            None => Tiles::of(m, false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A product's form is a matter of its matrix's shape and layout, its rows (up to 8, or more) and the GPU's processors alone.
    #[test]
    fn a_product_asks_ahead_or_is_split_where_few_blocks_run() {
        use Form::{Asks, Loads, Split};
        let all = [INT4H, INT4, INT5, INT6];
        let of = |rows: usize, cols, m, sms| {
            let at = |m| all.map(|l| form(rows / 64, cols, l, m, sms));
            assert!((1..=16).filter(|&n| (n > 8) == (m > 8)).all(|n| at(n) == at(m)), "{rows} x {cols}");
            at(m)
        };
        // (80 processors)
        assert_eq!([of(3840, 15360, 1, 80), of(3840, 15360, 16, 80)], [[Loads; 4], [Asks, Asks, Loads, Loads]]);
        assert_eq!([of(2560, 8192, 1, 80), of(2560, 8192, 16, 80)], [[Loads, Asks, Asks, Loads], [Split, Split, Asks, Loads]]);
        // (142 processors)
        assert_eq!([of(3840, 15360, 1, 142), of(3840, 15360, 16, 142)], [[Split, Asks, Asks, Asks], [Split, Split, Asks, Asks]]);
        assert_eq!([of(2560, 8192, 1, 142), of(2560, 8192, 16, 142)], [[Loads, Asks, Split, Asks], [Split, Split, Split, Asks]]);
        // (short columns, and many row blocks: every processor has work, whatever the rest)
        for (rows, cols) in [(2560, 2560), (8192, 3840), (16384, 2560), (30720, 3840)] {
            assert!([1, 16].iter().all(|&m| [58, 80, 142].iter().all(|&sms| of(rows, cols, m, sms) == [Loads; 4])), "{rows} x {cols}");
        }
        assert!([58, 80, 142].iter().all(|&sms| measured((8, 9), sms)));
        assert!([(7, 5, 40), (8, 0, 108), (8, 6, 72), (8, 9, 24), (9, 0, 132), (12, 0, 188)].iter().all(|&(a, b, sms)| !measured((a, b), sms)));
    }

    /// The shared tile's sizes: what kernels/tile.cu asserts of its own, the sums' room, and the kernel each number of rows takes.
    #[test]
    fn the_shared_tile_has_the_sizes_its_kernels_have() {
        assert_eq!(
            [(1, FIRST_BLOCKS), (2, TILE_BLOCKS), (3, TILE_BLOCKS), (4, TILE_BLOCKS)].map(|(t, b)| lossless_shared(t, b)),
            [147_456, 86_016, 94_208, 102_400]
        );
        assert_eq!([32, 48, 64].map(|m| tile_shared(INT4, m, false)), [43008, 51200, 59392]);
        assert_eq!([32, 48, 64].map(|m| tile_shared(INT5, m, false)), [47104, 55296, 63488]);
        assert_eq!([32, 48, 64].map(|m| tile_shared(INT6, m, false)), [51200, 59392, 67584]);
        assert_eq!([16, 32, 48, 64].map(|m| tile_shared(INT4, m, true)), [34816, 51200, 67584, 83968]);
        assert_eq!([16, 32, 48, 64].map(|m| tile_shared(INT5, m, true)), [38912, 55296, 71680, 88064]);
        assert_eq!([16, 32, 48, 64].map(|m| tile_shared(INT6, m, true)), [43008, 59392, 75776, 92160]);
        assert!([false, true].iter().all(|&a| [32, 48, 64].iter().all(|&m| tile_shared(INT4H, m, a) == tile_shared(INT4, m, a))));
        assert_eq!([1, 16, 17, 32, 33, 48, 49, 64].map(tile_tiles), [1, 1, 2, 2, 3, 3, 4, 4]);
        assert_eq!([58, 80, 142].map(tile_sums), [3_801_088, 5_242_880, 9_306_112]);
    }

    /// A product of 17 to 48 rows takes the fewest tiles of 8 that hold them: three as one of 9 to 16 rows reads its weights (asking ahead where that is split), four asking ahead where processors would be idle, six always.
    #[test]
    fn a_product_of_more_rows_takes_the_fewest_tiles() {
        use Tiles::{Four, FourAsks, Six, Three, ThreeAsks};
        let of = |rows: usize, cols, layout, sms| {
            let at = |m| tiles(rows / 64, cols, layout, m, sms);
            assert!((17..=MOST_ROWS).all(|m| at(m) == at([24, 32, 48][m.div_ceil(8).saturating_sub(3).min(2)])), "{rows} x {cols}");
            [24, 32, 48].map(at)
        };
        for l in [INT4H, INT4, INT5, INT6] {
            assert!([58, 80, 142].iter().all(|&sms| of(30720, 3840, l, sms) == [Three, Four, Six]));
            assert_eq!([58, 80, 142].map(|sms| of(2560, 2560, l, sms)), [[Three, FourAsks, Six]; 3]);
        }
        assert_eq!([58, 80, 142].map(|sms| of(3840, 4096, INT4H, sms)), [[Three, Four, Six], [ThreeAsks, FourAsks, Six], [ThreeAsks, FourAsks, Six]]);
        assert_eq!([58, 80, 142].map(|sms| of(5120, 17408, INT4, sms)), [[Three, Four, Six], [Three, Four, Six], [ThreeAsks, FourAsks, Six]]);
        // (split at 9 to 16 rows)
        assert_eq!((form(60, 15360, INT4H, 16, 142), of(3840, 15360, INT4H, 142)), (Form::Split, [ThreeAsks, FourAsks, Six]));
    }

    /// More than three tiles run a block a processor: a matrix of a few more row blocks than that leaves them a wave of a few, which costs as much as a full one.
    #[test]
    fn products_of_more_rows_lag_by_the_row_blocks_there_are() {
        let at = |sms| [60, 72, 80, 84, 128, 161, 256, 480].map(|blocks| lone_wave(blocks, sms));
        assert_eq!(at(58), [true, false, false, false, false, false, false, false]);
        assert_eq!(at(80), [false, false, false, true, false, false, false, false]);
        assert_eq!(at(142), [false, false, false, false, false, true, false, false]);
        // (and a matrix of few row blocks and long columns is slow on a GPU whose memory is fast)
        let few = |sms| [(32, 10240), (40, 8192), (32, 4096), (60, 15360)].map(|(blocks, cols)| few_blocks(blocks, cols, sms));
        assert_eq!([58, 80, 142].map(few), [[false; 4], [true, true, false, false], [true, true, false, false]]);
    }

    /// Which products are the engine's: a matter of the layout, the whole matrix's shape and the GPU's generation and processors, never of the rows multiplied.
    #[test]
    fn the_products_of_few_rows_are_these_where_they_were_measured_faster() {
        // (a GGUF file's blocks: on the class that a whole model was read on, and, where asked, from the rows that were the faster ones on another)
        assert_eq!([false, true].map(|asked| gguf_from((8, 9), 58, asked)), [Some(0); 2]);
        assert_eq!([false, true].map(|asked| gguf_from((8, 6), 84, asked)), [Some(2560); 2]);
        assert_eq!([((8, 9), 80), ((8, 6), 82), ((9, 0), 58)].map(|(cc, sms)| gguf_from(cc, sms, true)), [None; 3]);
        assert_eq!([((8, 9), 58), ((8, 6), 84), ((8, 9), 128), ((8, 9), 0)].map(|(cc, sms)| gguf_here(cc, sms)), [true, true, false, false]);
        let of = |rows, cols, sms| [INT4H, INT4, INT5, INT6].map(|l| faster(l, rows, cols, sms));
        for sms in [58, 80, 142] {
            assert_eq!([1984, 2560, 3840, 30720].map(|r| of(r, 4096, sms)), [[false; 4], [true; 4], [true; 4], [true; 4]]);
        }
        // (2,048 rows: 55, 40 and 23 row blocks for 100 processors)
        assert_eq!([58, 80, 142].map(|sms| of(2048, 4096, sms)), [[true; 4], [true; 4], [false, true, true, true]]);
        assert_eq!([58, 80, 142].map(|sms| of(2048, 8192, sms)), [[true; 4], [false, true, true, true], [false, true, true, true]]);
        // (a short second wave, and six bits on long columns where some processors have two blocks)
        assert_eq!([58, 80, 142].map(|sms| of(8192, 4096, sms)), [[false; 4], [true; 4], [true; 4]]);
        assert_eq!([58, 80, 142].map(|sms| of(10304, 2688, sms)), [[false; 4], [false; 4], [true; 4]]);
        assert_eq!([58, 80].map(|sms| of(3840, 15360, sms)), [[true, true, true, false], [true; 4]]);
        // (a class not measured: every layout as the description had it, and a measured one never by the description)
        for l in [INT4H, INT4, INT5, INT6] {
            for rows in [1984, 2048, 8192, 30720] {
                assert!([24, 72, 108, 132, 188].iter().all(|&sms| [false, true].iter().all(|&b| ours(l, (rows, 4096), false, sms, b) == (b && rows >= 2048))));
                assert!([58, 80, 142].iter().all(|&sms| ours(l, (rows, 4096), true, sms, false) == ours(l, (rows, 4096), true, sms, true)));
            }
        }
    }

    /// The tile of a step's first rows: whole Hopper GPUs alone, by the matrix's shape, and the shared memory its kernels say they have.
    #[test]
    fn the_first_rows_have_a_tile_on_a_whole_hopper_gpu() {
        assert!(first_measured((9, 0), 114) && first_measured((9, 0), 132));
        assert!([((9, 0), 60), ((8, 9), 142), ((8, 0), 108), ((10, 0), 148), ((12, 0), 188)].iter().all(|&(cc, sms)| !first_measured(cc, sms)));
        assert!(
            [(256, 512), (512, 4096), (1536, 512), (3840, 15360), (30720, 3840), (2048, 2048)].iter().all(|&(r, c)| first_shape(r, c))
                && !first_shape(192, 4096)
                && !first_shape(4096, 256)
        );
        // (a small matrix's blocks have eight stages each at least; one from 1,536 rows is shared by every processor)
        assert_eq!([(512, 4096), (1024, 2048), (256, 512), (1536, 4096)].map(|(r, c)| blocks_of(256, r, c, 114)), [16, 16, 1, 114]);
        // (and at 1 to 16 rows it has the library's product, up to a larger size than that: the shapes measured on either side of the border, and none that lies between them or has fewer rows)
        let slower = [(256, 2048), (512, 4096), (1024, 2048), (2048, 2048), (1536, 4096), (2560, 2560), (2048, 4096), (4096, 2048)];
        let faster = [(2688, 4096), (4608, 2688), (2048, 6144), (32768, 512), (2048, 10240), (30720, 3840), (248_320, 2560)];
        assert!(slower.iter().all(|&(r, c)| first_shape(r, c) && !first_rows(r, c)) && faster.iter().all(|&(r, c)| first_shape(r, c) && first_rows(r, c)));
        assert!([(3712, 2688), (2560, 4096), (1536, 15360)].iter().all(|&(r, c)| !first_rows(r, c)));
        let shared = |blocks, turn| [INT4, INT5, INT6, INT4H].map(|l| first_shared(l, blocks, turn));
        assert_eq!(shared(FIRST_BLOCKS, 1), [61440, 69632, 77824, 61440]);
        assert_eq!([1, 2].map(|turn| shared(WIDE_BLOCKS, turn)), [[88_064, 100_352, 112_640, 88_064], [151_552, 176_128, 200_704, 151_552]]);
        // (a block sets aside two parts of a tile at most, 16 rows of floats each)
        assert!([FIRST_BLOCKS, WIDE_BLOCKS].iter().all(|b| 2 * FIRST_ROWS * 64 * b * 4 <= tile_sums(1)));
    }

    /// The tile of the first rows by twelve warps is the large matrices': by the matrix's shape and the GPU's processors, which are all that its choice is given, so that 1 to 16 rows have one set of bits.
    #[test]
    fn the_large_matrices_of_the_first_rows_have_the_tile_of_twelve_warps() {
        let shapes =
            [(30720, 3840), (3840, 15360), (8192, 3840), (39936, 6656), (6656, 4096), (262_144, 1024), (3840, 4096), (2048, 6656), (512, 4096), (256, 512)];
        for sms in [114, 132] {
            let wide = shapes.map(|(r, c)| wide_shape(r, c, sms));
            assert_eq!(wide, [true, true, true, true, true, true, false, false, false, false], "{sms} processors");
            assert!(shapes
                .iter()
                .zip(wide)
                .all(|(&(r, c), wide)| !wide || first_shape(r, c) && first_rows(r, c) && blocks_of(64 * WIDE_BLOCKS, r, c, sms) == sms as u32));
        }
        // (no more groups than their counts have places for, where the tile of eight warps has them)
        assert!((1..=64 * FIRST_BLOCKS * TILE_GROUPS).step_by(4093).all(|rows| rows.div_ceil(64 * WIDE_BLOCKS) <= TILE_GROUPS));
    }

    /// The tile by 128 columns a stage: the shared memory its kernels say they have, of which two blocks fit a processor; its blocks by the shape of a matrix and the GPU's processors; and the matrices it leaves to the others.
    #[test]
    fn the_tile_by_128_columns_has_two_blocks_a_processor_where_each_has_enough() {
        assert_eq!(
            [1, 2].map(|forms| [INT4, INT5, INT6, INT4H].map(|l| few_shared(l, forms))),
            [[83_968, 96_256, 108_544, 83_968], [96_256, 108_544, 103_424, 96_256]]
        );
        assert!([INT4, INT5, INT6, INT4H].iter().all(|&l| [1, 2].iter().all(|&forms| 2 * few_shared(l, forms) <= 227 * 1024)));
        assert_eq!([1, 8, 9, 16].map(|m: usize| m.div_ceil(FEW_ROWS)), [1, 1, 2, 2]);
        let grid = |rows: usize, cols, sms| few_grid(rows.div_ceil(64 * FEW_BLOCKS), cols, sms);
        // (as humming has them on 132 processors: two for an up product, a down product and queries, keys and values together, one for the attention's output)
        assert_eq!([(30_720, 3840), (3840, 15_360), (8192, 3840), (3840, 4096)].map(|(r, c)| grid(r, c, 132)), [Some(264), Some(264), Some(264), Some(132)]);
        assert_eq!([(262_144, 1024), (2688, 4096), (2048, 6144), (39_936, 6656)].map(|(r, c)| grid(r, c, 114)), [Some(228), Some(114), Some(114), Some(228)]);
        // (no more blocks than stages, a small matrix's with 1,024 weights an output; columns that are no whole stages, or more in a row than a sum may have, are the others')
        assert_eq!([(2048, 512), (512, 4096), (256, 512)].map(|(r, c)| grid(r, c, 132)), [Some(64), Some(32), Some(2)]);
        assert_eq!([(8192, 2624), (4096, 64), (39_936, 16_384), (2048, 16_384)].map(|(r, c)| grid(r, c, 132)), [None, None, None, Some(264)]);
        for sms in [114, 132] {
            for rows in (64..40_000).step_by(1216) {
                for cols in (128..20_000).step_by(384) {
                    let Some(blocks) = grid(rows, cols, sms) else { continue };
                    let stages = rows.div_ceil(128) * (cols / 128);
                    assert!(
                        (1..=2 * sms as usize).contains(&(blocks as usize))
                            && blocks as usize <= stages
                            && stages.div_ceil(blocks as usize).min(cols / 128) * 32 <= 2048
                    );
                }
            }
        }
        // (two places a block, each of 16 rows of floats)
        assert_eq!(few_sums(132), 264 * 2 * 16 * 128 * 4);
    }

    /// The rule of kernels/engine.cu by which one wait is enough for a launch that begins early: a kernel lets the next launch begin right behind its own wait and nowhere else, in every file of kernels/. (That
    /// `waits_first`, which is both, stands first of all in a kernel the build holds: build/kernel_types.rs.) The names it finds are in the order src/dev.rs looks them up by.
    #[test]
    fn a_kernel_lets_the_next_begin_when_all_before_it_has_ended() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let mut places = 0;
        for file in std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "cu" || e == "h")) {
            let text = std::fs::read_to_string(&file).unwrap();
            let lines: Vec<&str> = text.lines().map(str::trim).collect();
            for (n, _) in lines.iter().enumerate().filter(|(_, l)| l.contains("next_may_begin();")) {
                let before = lines[n - 1];
                assert!(before.starts_with("earlier_done();") && lines[n].starts_with("next_may_begin();"), "{}:{}: behind {before:?}", file.display(), n + 1);
                places += 1;
            }
        }
        // (kernels/engine.cu `waits_first`, and the kernels that bring their weights before they wait: the two tiles of 1 to 16 rows, the products of whole rows, the two of the mix, the tiles of 17 to 128 rows and
        // those that a thread feeds)
        assert_eq!(places, 8, "the places where a kernel lets the next begin");
        assert!(crate::kt::WAITS.windows(2).all(|w| w[0] < w[1]));
        assert!(
            ["row_steps", "attn_step_merge", "mix_upl4", "moe_select8"].iter().all(|k| crate::kt::WAITS.binary_search(k).is_ok()),
            "{:?}",
            crate::kt::WAITS
        );
    }

    /// An exact four-bit scale in the two bf16s that kernels/tile.cu multiplies a code by (`weights` of `Int4H2`, whose steps these are): together they are the scale, to the bit, for every word of a scale and both halves of a word.
    #[test]
    fn an_exact_scale_is_the_sum_of_its_two_parts() {
        let bf = |w: u32, half: u32| f32::from_bits((w >> (16 * half)) << 16);
        // (from an exponent of 12, under which the second part is less than any bf16 of full precision: 2^-115, which no release's scale is near)
        for base in [12, 100, 117, 239u32] {
            for h in 0..=u16::MAX {
                // (another word beside it, so that nothing may cross from one half to the other)
                let beside = h.rotate_left(5) ^ 0x8421;
                let sc = h as u32 | (beside as u32) << 16;
                let hi = (((sc >> 4) & 0x07FF_07FF) + base * 0x0080_0080) | (sc & 0x8000_8000);
                let low = hi - 0x0200_0200;
                let (with, without) = ((low & 0xFFF0_FFF0) | (sc & 0x000F_000F), low & 0xFFF0_FFF0);
                for (half, h) in [(0, h), (1, beside)] {
                    let rest = bf(with, half) - bf(without, half);
                    assert_eq!(bf(hi, half) + rest, glyd_gpu::pack::int4h_scale(h, base), "{h:#06x} over {base}");
                    assert_eq!(rest.to_bits() & 0xFFFF, 0, "{h:#06x} over {base}: no bf16");
                }
            }
        }
    }
}

#[cfg(feature = "dev")]
pub use bench::run;

#[cfg(feature = "dev")]
mod bench {
    use super::*;
    use crate::args::Args;
    use crate::dev::{Buf, Timer};
    use crate::ffi::{Error, Lib};
    use glyd_gpu::pack::{pack_int4, pack_int5, pack_int6, unpack_int4, unpack_int5, unpack_int6, Tiered};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (self.next() >> 40) as f32 / (1u64 << 24) as f32 * (hi - lo)
        }
    }

    fn bf16(v: f32) -> u16 {
        let b = v.to_bits();
        ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
    }

    fn f32_of(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    /// GLM-5.3-Flash's always-on matrices (config.json: hidden 4096, 64 heads; KDA heads of 128; MLA q_lora 1536, kv_lora 512, q/v heads of 256; dense intermediate 12288, shared expert 2048, vocabulary 154,880), as (name, rows, columns).
    const SHAPES: &[(&str, usize, usize)] = &[
        ("kda q/k/v", 8192, 4096),
        ("kda o", 4096, 8192),
        ("mla q_a", 1536, 4096),
        ("mla q_b", 16384, 1536),
        ("mla kv_a", 512, 4096),
        ("small 1024", 1024, 2048),
        ("small 512", 512, 2048),
        ("small 256", 256, 2048),
        ("mla kv_b", 32768, 512),
        ("mla o", 4096, 16384),
        ("dense gate/up", 12288, 4096),
        ("dense down", 4096, 12288),
        ("shared gate/up", 2048, 4096),
        ("shared down", 4096, 2048),
        ("head", 154880, 4096),
        ("qx gdn qkvz", 16384, 2560),
        ("qx gdn out", 2560, 6144),
        ("qx attn qkv", 13312, 2560),
        ("qx attn o", 2560, 6144),
        ("qx head", 248320, 2560),
        // (matrices of few row blocks: a hidden size of 5,376, where a few of 80 processors have two blocks, and Gemma 4 12B's, Nemotron 3.5 30B's, Granite 4.2 3B's and LFM3-1.7B's, hidden sizes of 3,840, 2,688, 2,560 and 2,048)
        // (6,656: the two whose tile of 16 rows on an H100 is long enough to begin its sums anew)
        ("few 6656 down", 6656, 19968),
        ("many 6656 up", 19968, 6656),
        ("few 5376 down", 5376, 21504),
        ("few 5376 o", 5376, 8192),
        ("few 3840 down", 3840, 15360),
        ("few 3840 o", 3840, 4096),
        ("few 2688 o", 2688, 4096),
        ("few 2688 qkv", 4608, 2688),
        ("few 2560 down", 2560, 8192),
        ("few 2560 o", 2560, 2560),
        ("few 2048 down", 2048, 10240),
        ("few 2048 8k", 2048, 8192),
        ("few 2048 6k", 2048, 6144),
        ("few 2048 4k", 2048, 4096),
        ("few 2048 o", 2048, 2048),
        ("few 2048 512", 2048, 512),
        ("many 2048 qkvz", 12288, 2048),
        ("many 3840 qkv", 8192, 3840),
        ("many 3840 up", 30720, 3840),
        ("many 2688 in", 10304, 2688),
        ("many 2560 up", 16384, 2560),
        ("h100 up", 10240, 2688),
        ("h100 down", 2688, 4096),
    ];

    /// `skinnybench --gguf`: a GGUF file's blocks of each type that these take, 1 to 48 rows (`--m`) by a model's shapes (`--shapes ROWSxCOLS,...`): the time beside the product that takes every type, both
    /// cycling through `--mb` of matrices so that they read the memory.
    fn gguf(dev: &Dev, kern: &SkinnyKern, a: &Args) -> Result<()> {
        const MODELS: &str = "2560x2560,16384x2560,8192x2560,2560x8192,512x2560,3840x3840,30720x3840,3840x15360,1024x3840";
        let ms: Vec<usize> = a.flag("m").unwrap_or("1,4,8,16,17,24,32,33,48").split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let (cycle, t, mut seed) = (a.num("mb", 1024usize)? << 20, Timer::new()?, 0x71CEu64);
        println!("{:<6} {:>7} {:>7} {:>3} | {:>9} {:>6} | {:>9} {:>6} | {:>5}", "type", "rows", "cols", "M", "few us", "GB/s", "other us", "GB/s", "x");
        for (_, rows, cols) in asked(a.flag("shapes").unwrap_or(MODELS)) {
            for kind in (0..16).filter(|k| crate::gguf_held::FEW_ROWS >> k & 1 != 0) {
                // (one row block's bytes for all of them: their time is no matter of the codes)
                let (one, _) = crate::gguf_held::random_of(64, cols, &[kind], &mut seed);
                let (blocks, size) = (rows / 64, one.data.len());
                let made = || crate::weights::Packed {
                    data: one.data.repeat(blocks),
                    b1: (0..blocks).flat_map(|i| (((i * size / 128) as u32) << 5 | kind).to_le_bytes()).collect(),
                    b2: one.b2.clone(),
                    words: one.words,
                    rows,
                    cols,
                    from: Default::default(),
                };
                let bytes = blocks * size;
                let copies = (cycle / bytes).clamp(1, 1024);
                let packs = (0..copies).map(|_| crate::weights::upload_packed(made())).collect::<Result<Vec<_>>>()?;
                for &m in ms.iter().filter(|m| (1..=MOST_ROWS).contains(*m)) {
                    let x = Buf::new(m * cols * 2)?;
                    x.write(0, &(0..m * cols).map(|i| bf16((i * 7919 % 10007) as f32 / 10007.0 - 0.5)).collect::<Vec<u16>>())?;
                    let y = Buf::zeroed(m * rows * 2)?;
                    let need = crate::fold::gguf_need(rows, cols, m)?;
                    let (ws, done) = (Buf::zeroed(need)?, Buf::zeroed(1 << 20)?);
                    let reps = (copies * 4).max(40);
                    let time = |few: bool| -> Result<f64> {
                        let once = |i: usize| -> Result<()> {
                            let w = &packs[i % copies].pack;
                            // SAFETY: the pack, X [m, cols], Y [m, rows], the workspace of the product's own size and zeroed counters; one stream.
                            unsafe {
                                if few {
                                    return kern.gemv(dev.stream, w, x.ptr, y.ptr, m);
                                }
                                match crate::fold::linear(w, x.ptr, m as i64, y.ptr, ws.ptr, need, done.ptr, dev.stream)? {
                                    true => Ok(()),
                                    false => err("no product of every type here"),
                                }
                            }
                        };
                        (0..copies).try_for_each(once)?;
                        t.start(dev.stream)?;
                        (0..reps).try_for_each(once)?;
                        Ok(t.stop(dev.stream)? as f64 * 1e3 / reps as f64)
                    };
                    let (few, other) = (time(true)?, time(false)?);
                    let rate = |us: f64| bytes as f64 / us / 1e3;
                    println!(
                        "{:<6} {rows:>7} {cols:>7} {m:>3} | {few:>9.1} {:>6.0} | {other:>9.1} {:>6.0} | {:>5.2}",
                        crate::gguf_held::kind_name(kind),
                        rate(few),
                        rate(other),
                        other / few
                    );
                }
            }
        }
        Ok(())
    }

    /// The matrices that `--shapes` asks for, a list of words: the ones of `SHAPES` whose names begin with a word, and any other by its size, as 39936x6656 (rows by columns). `all`: `SHAPES`.
    fn asked(list: &str) -> Vec<(&str, usize, usize)> {
        let sized = |w: &str| -> Option<(usize, usize)> {
            let (rows, cols) = w.split_once('x')?;
            Some((rows.parse().ok()?, cols.parse().ok()?))
        };
        let named = SHAPES.iter().copied().filter(|s| list == "all" || list.split(',').any(|w| s.0.starts_with(w)));
        named.chain(list.split(',').filter_map(|w| sized(w).map(|(rows, cols)| (w, rows, cols)))).collect()
    }

    /// The products of many rows at both ends of the scales they have room for (`DenseHopper::read_scales`), at `b` bits: a matrix whose scales are all the largest, or the smallest that loses nothing, or an ordinary one with
    /// every second one below that, or 0, is theirs and their sums are the library's as nearly as any other's; with one scale more, just past the upper end, it is left to the library. Each time what the matrix takes is held to the f64 product of its decoded weights too. Prints a line; whether all
    /// of it held.
    fn ends(dev: &Dev, lib: &Lib, k: &mut crate::dense_hopper::DenseHopper, b: u32, r: &mut Rng) -> Result<bool> {
        // (as many rows as a matrix this small takes these products for)
        const SIDE: usize = 2048;
        const M: usize = 512;
        const SMALL: u16 = 1;
        if !crate::dense_hopper::enough(SIDE, SIDE, M, false) {
            return err("the ends of the scales by a product with too little work for the products of many rows");
        }
        let tier = random_pack(b, SIDE, SIDE, r);
        let with = |r: &mut Rng, size: u16, one: Option<u16>| -> Result<(Dev1, Vec<u16>)> {
            let mut t = tier.clone();
            for s in t.blocks.chunks_mut(2) {
                // (SMALL: every second scale is one under 2^-114, those below bf16's normal numbers among them)
                let size = if size == SMALL {
                    if r.next() % 2 == 0 {
                        (r.next() % 0x0680) as u16 >> (r.next() % 2 * 4)
                    } else {
                        0x3C12
                    }
                } else {
                    size
                };
                let word = if r.next() % 64 == 0 { 0 } else { size | ((r.next() & 1) << 15) as u16 };
                s.copy_from_slice(&word.to_le_bytes());
            }
            if let Some(v) = one {
                let at = 2 * (r.next() as usize % (t.blocks.len() / 2));
                t.blocks[at..at + 2].copy_from_slice(&v.to_le_bytes());
            }
            let mut hat = vec![0u16; SIDE * SIDE];
            assert!(match b {
                4 => unpack_int4(&t, &mut hat),
                5 => unpack_int5(&t, &mut hat),
                _ => unpack_int6(&t, &mut hat),
            });
            Ok((upload(&t)?, hat))
        };
        let xs: Vec<u16> = (0..M * SIDE).map(|_| bf16(r.f(-1.0, 1.0))).collect();
        let (x, y) = (Buf::new(xs.len() * 2)?, Buf::zeroed(M * SIDE * 2)?);
        x.write(0, &xs)?;
        let ws = Buf::zeroed(lib.linear_workspace(false, SIDE as i64, SIDE as i64, M as i64)?.max(k.room()))?;
        let done = Buf::zeroed(1 << 20)?;
        let (mut off, mut far, mut taken) = ([f64::INFINITY; 3], [f64::INFINITY; 4], [false; 4]);
        // (2^-114, and the bf16 below 128)
        for (i, (size, one)) in [(0x0680, None), (0x42FF, None), (SMALL, None), (0x42FF, Some(0x4300))].into_iter().enumerate() {
            let (d, hat) = with(r, size, one)?;
            k.read_scales(dev.stream, std::iter::once(((), &d.pack)), std::iter::empty())?;
            taken[i] = k.takes(&d.pack, M);
            // SAFETY: live device buffers of the sizes the products read and write.
            unsafe { lib.linear(&d.pack, x.ptr, M as i64, y.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream)? };
            let theirs = vals(dev, &y, M * SIDE)?;
            let mut made = theirs.clone();
            if taken[i] {
                y.fill_async(0x7F, dev.stream)?;
                // SAFETY: as above.
                unsafe { k.run(dev.stream, &d.pack, x.ptr, y.ptr, M, &ws, &done)? };
                made = vals(dev, &y, M * SIDE)?;
                if i < 3 {
                    off[i] = apart(&made, &theirs, SIDE);
                }
            }
            far[i] = far_off(&hat, (SIDE, SIDE), &xs, [&made, &theirs], M)[0].0;
        }
        let ok = taken == [true, true, true, false] && off.iter().chain(&far).all(|&o| o <= 0.01);
        println!(
            "{} {b} bits, scales at the ends of what the products of many rows have room for: the smallest that lose nothing, the largest, and smaller ones among ordinary ones taken: {}, {} and {}, apart from the library's by {:.1e}, {:.1e} and {:.1e} at most; with one past the end: {}; off the f64 product by {:.1e}, {:.1e}, {:.1e} and {:.1e}",
            if ok { "ok  " } else { "FAIL" },
            taken[0],
            taken[1],
            taken[2],
            off[0],
            off[1],
            off[2],
            if taken[3] { "TAKEN" } else { "the library's" },
            far[0],
            far[1],
            far[2],
            far[3]
        );
        Ok(ok)
    }

    /// A pack on the device: the bytes of `t`, or of random codes under valid scales of the shape (rows, cols) at `bits` (13: the exact four-bit layout, `INT4H`).
    #[allow(dead_code)] // (the buffers are held for the pack's addresses)
    struct Dev1 {
        data: Buf,
        blocks: Buf,
        base: Buf,
        pack: Pack,
    }

    fn upload(t: &Tiered) -> Result<Dev1> {
        let (data, blocks, base) = (Buf::new(t.data.len())?, Buf::new(t.blocks.len())?, Buf::new(t.block_base.len() * 4)?);
        data.write(0, &t.data)?;
        blocks.write(0, &t.blocks)?;
        base.write(0, &t.block_base)?;
        let pack = Pack {
            data: data.ptr,
            words: Words::Tiered { blocks: blocks.ptr, block_base: base.ptr, tiers: t.tiers },
            rows: t.rows as i64,
            cols: t.cols as i64,
        };
        Ok(Dev1 { data, blocks, base, pack })
    }

    /// The same of the lossless 12-bit layout: its exceptions and their bounds in the places of the scales and the entries.
    fn upload_lossless(t: &glyd_gpu::pack::Twelve) -> Result<Dev1> {
        let (data, exc, bounds) = (Buf::new(t.data.len())?, Buf::new(t.exc.len() * 4)?, Buf::new(t.exc_base.len() * 4)?);
        data.write(0, &t.data)?;
        exc.write(0, &t.exc)?;
        bounds.write(0, &t.exc_base)?;
        let pack = Pack { data: data.ptr, words: Words::Twelve { exc: exc.ptr, exc_base: bounds.ptr, sym: t.sym }, rows: t.rows as i64, cols: t.cols as i64 };
        Ok(Dev1 { data, blocks: exc, base: bounds, pack })
    }

    /// Random weights in the lossless layout, one in 200 of them zero and the first 64 outputs' first 64 inputs all zero: exceptions here and there, and one stage with more than a product keeps beside its codes.
    fn random_lossless(rows: usize, cols: usize, r: &mut Rng) -> glyd_gpu::pack::Twelve {
        let w: Vec<u16> = (0..rows * cols).map(|i| if i / cols < 64 && i % cols < 64 || r.next() % 200 == 0 { 0 } else { bf16(r.f(-0.08, 0.08)) }).collect();
        glyd_gpu::pack::pack_twelve(&w, rows, cols)
    }

    /// Random bytes in the layout's shape: codes anywhere, scales bf16 around 0.01.
    fn random_pack(bits: u32, rows: usize, cols: usize, r: &mut Rng) -> Tiered {
        let steps = rows / 64 * (cols / 16);
        let layout = match bits {
            4 => INT4,
            5 => INT5,
            INT4H => INT4H,
            _ => INT6,
        };
        let step = step_bytes(layout);
        let mut data = vec![0u8; steps * step];
        data.chunks_mut(8).for_each(|c| c.copy_from_slice(&r.next().to_le_bytes()[..c.len()]));
        let blocks: Vec<u8> = (0..steps / 2 * 64).flat_map(|_| bf16(r.f(0.005, 0.02)).to_le_bytes()).collect();
        Tiered {
            rows,
            cols,
            data,
            blocks,
            block_base: vec![0; steps + 1],
            // (any 16 bits are a scale of the exact four-bit layout, over an exponent's base)
            tiers: [layout << 24, if layout == INT4H { 112 } else { 0 }, 0],
        }
    }

    fn check(dev: &Dev, lib: &Lib, kern: &SkinnyKern) -> Result<()> {
        let mut r = Rng(0x1234_5678_9ABC_DEF1);
        for bits in [4u32, 5, 6] {
            let (rows, cols) = (192usize, 1056usize);
            let w: Vec<u16> = (0..rows * cols).map(|_| bf16(r.f(-0.08, 0.08))).collect();
            let t = (match bits {
                4 => pack_int4(&w, rows, cols),
                5 => pack_int5(&w, rows, cols),
                _ => pack_int6(&w, rows, cols),
            })
            .ok_or_else(|| Error("a random matrix that does not pack".into()))?;
            let mut hat = vec![0u16; rows * cols];
            assert!(match bits {
                4 => unpack_int4(&t, &mut hat),
                5 => unpack_int5(&t, &mut hat),
                _ => unpack_int6(&t, &mut hat),
            });
            let d = upload(&t)?;
            for m in [1usize, 2, 3, 4, 5, 8, 9, 16] {
                let x: Vec<u16> = (0..m * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
                let xb = Buf::new(x.len() * 2)?;
                xb.write(0, &x)?;
                let y_lib = Buf::zeroed(m * rows * 2)?;
                let ws = Buf::zeroed(lib.linear_workspace(false, rows as i64, cols as i64, m as i64)?.max(16))?;
                let done = Buf::zeroed(1 << 20)?;
                // SAFETY: live device buffers of the sizes the products read and write.
                unsafe { lib.linear(&d.pack, xb.ptr, m as i64, y_lib.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream)? };
                dev.sync()?;
                let mut b = vec![0u16; m * rows];
                y_lib.read(0, &mut b)?;
                {
                    let y_mine = Buf::zeroed(m * rows * 2)?;
                    // SAFETY: live device buffers of the sizes the products read and write.
                    unsafe { kern.gemv(dev.stream, &d.pack, xb.ptr, y_mine.ptr, m)? };
                    dev.sync()?;
                    let mut a = vec![0u16; m * rows];
                    y_mine.read(0, &mut a)?;
                    let (mut e_ref, mut e_lib, mut n2) = (0f64, 0f64, 0f64);
                    for i in 0..m {
                        for o in 0..rows {
                            let want: f64 = (0..cols).map(|c| f32_of(hat[o * cols + c]) as f64 * f32_of(x[i * cols + c]) as f64).sum();
                            let (got, lb) = (f32_of(a[i * rows + o]) as f64, f32_of(b[i * rows + o]) as f64);
                            e_ref += (got - want) * (got - want);
                            e_lib += (lb - want) * (lb - want);
                            n2 += want * want;
                        }
                    }
                    let (rel_mine, rel_lib) = ((e_ref / n2).sqrt(), (e_lib / n2).sqrt());
                    let ok = rel_mine < 4e-3;
                    println!(
                        "{} int{bits} {m} row{}: {rows} x {cols}: the skinny product {rel_mine:.2e} (the library's {rel_lib:.2e}) off the f64 product of the decoded matrix, in the norm of it",
                        if ok { "ok  " } else { "FAIL" },
                        if m == 1 { "" } else { "s" }
                    );
                    if !ok {
                        return err("a skinny product is not within its bound");
                    }
                }
            }
        }
        Ok(())
    }

    /// Every form of a product gives the same bits: every layout, 1 to 48 rows, chains of no pair to 80 (the asking ends where the matrix does), and again (a split product leaves its counts at 0).
    /// `--errors`: at every shape and layout, the products of 16 rows against the f64 product of the matrix as the library decodes it: theirs no further off than the library's, and each row the bits it has in a product of fewer rows.
    fn errors(dev: &Dev, lib: &Lib, kern: &SkinnyKern, shapes: &str) -> Result<()> {
        const M: usize = 16;
        let mut r = Rng(0x0E44_0125_0F41_1511);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut bad = 0;
        for (name, rows, cols) in asked(shapes) {
            for bits in [4u32, 5, 6, INT4H] {
                let t = random_pack(bits, rows, cols, &mut r);
                let d = upload(&t)?;
                let xs: Vec<u16> = (0..M * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
                let (x, w) = (Buf::new(xs.len() * 2)?, Buf::new(rows * cols * 2)?);
                x.write(0, &xs)?;
                let ws = Buf::zeroed(lib.linear_workspace(false, rows as i64, cols as i64, M as i64)?.max(16))?;
                let done = Buf::zeroed(1 << 20)?;
                let read = |b: &Buf, n: usize| -> Result<Vec<u16>> {
                    dev.sync()?;
                    let mut v = vec![0u16; n];
                    b.read(0, &mut v)?;
                    Ok(v)
                };
                let (mine, theirs) = (Buf::zeroed(M * rows * 2)?, Buf::zeroed(M * rows * 2)?);
                // SAFETY: live device buffers of the sizes the products and the decode read and write.
                unsafe {
                    lib.unpack(&d.pack, 0, rows as i64, w.ptr, dev.stream)?;
                    lib.linear(&d.pack, x.ptr, M as i64, theirs.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream)?;
                    kern.gemv(dev.stream, &d.pack, x.ptr, mine.ptr, M)?;
                }
                let (hat, a, b) = (read(&w, rows * cols)?, read(&mine, M * rows)?, read(&theirs, M * rows)?);
                let mut same = true;
                for m in [1usize, 4, 8, 9] {
                    let y = Buf::zeroed(m * rows * 2)?;
                    // SAFETY: as above, the last m rows of x.
                    unsafe { kern.gemv(dev.stream, &d.pack, x.ptr + ((M - m) * cols * 2) as u64, y.ptr, m)? };
                    same &= read(&y, m * rows)? == a[(M - m) * rows..];
                }
                let xf: Vec<f64> = xs.iter().map(|&v| f32_of(v) as f64).collect();
                let part = rows.div_ceil(threads);
                let some = |from: usize| {
                    let mut e = (0f64, 0f64, 0f64);
                    for o in from..(from + part).min(rows) {
                        let row: Vec<f64> = hat[o * cols..(o + 1) * cols].iter().map(|&v| f32_of(v) as f64).collect();
                        for i in 0..M {
                            let want: f64 = row.iter().zip(&xf[i * cols..]).map(|(w, x)| w * x).sum();
                            let (p, q) = (f32_of(a[i * rows + o]) as f64 - want, f32_of(b[i * rows + o]) as f64 - want);
                            e = (e.0 + p * p, e.1 + q * q, e.2 + want * want);
                        }
                    }
                    e
                };
                let (e_mine, e_lib, n2) = std::thread::scope(|s| {
                    let all: Vec<_> = (0..rows)
                        .step_by(part)
                        .map(|from| {
                            let some = &some;
                            s.spawn(move || some(from))
                        })
                        .collect();
                    all.into_iter().map(|t| t.join().expect("a sum")).fold((0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
                });
                let (e_mine, e_lib) = ((e_mine / n2).sqrt(), (e_lib / n2).sqrt());
                // (to the fourth digit: both are the last rounding to bf16 almost alone)
                let ok = same && e_mine <= e_lib * 1.0005;
                bad += usize::from(!ok);
                println!(
                    "{} {name:<15} {rows:>6} x {cols:<6} int{bits:<2} {:?}: {e_mine:.4e} off the exact product, the library's {e_lib:.4e}; a row's bits {} in 1, 4, 8, 9 and 16 rows",
                    if ok { "ok  " } else { "FAIL" },
                    kern.form(rows / 64, cols, t.tiers[0] >> 24, M),
                    if same { "the same" } else { "NOT the same" }
                );
            }
        }
        if bad > 0 {
            return err(format!("{bad} products further off than the library's, or a row's bits not its own"));
        }
        Ok(())
    }

    /// `--shared-tile`: the products by the tile that all processors share against the engine's (to `MOST_ROWS`) and the library's, at `--m` rows. First its bits: every row the same at 1 to `TILE_ROWS` rows and in
    /// a second run, a rounded sum the float's, and no further from the exact product than the library's; and how many of its values are not those of the engine's products of 16 rows.
    fn tiles(dev: &Dev, lib: &Lib, kern: &SkinnyKern, a: &Args) -> Result<()> {
        let list = |name: &str, default: &str| -> Result<Vec<usize>> {
            a.flag(name).unwrap_or(default).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let (bits, ms, cycle) = (list("bits", "4,13,5,6")?, list("m", "17,24,32,48,64")?, a.num("mb", 1024usize)? << 20);
        let mut r = Rng(0xFEED_0000_0000_0004);
        let t = Timer::new()?;
        let (mut compared, mut bad) = (0, 0);
        println!("{:<15} {:>6} x {:<6} {:>4} {:>3} | {:>8} {:>8} {:>8} (us)", "matrix", "rows", "cols", "bits", "M", "library", "engine", "tile");
        for (name, rows, cols) in asked(a.flag("shapes").unwrap_or("all")) {
            for &b in &bits {
                let tier = random_pack(b as u32, rows, cols, &mut r);
                let bytes = tier.data.len() + tier.blocks.len();
                let copies = (cycle / bytes).clamp(1, 1024);
                let packs: Vec<Dev1> = (0..copies).map(|_| upload(&tier)).collect::<Result<_>>()?;
                if !kern.tile_here() || !kern.tile_reads(&packs[0].pack, rows) {
                    println!("{name:<15} {rows:>6} x {cols:<6} {b:>4}: not a matrix the tile takes here");
                    continue;
                }
                let xs: Vec<u16> = (0..TILE_ROWS * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
                let x = Buf::new(xs.len() * 2)?;
                x.write(0, &xs)?;
                let y = Buf::zeroed(TILE_ROWS * rows * 4)?;
                let ws = Buf::zeroed(lib.linear_workspace(false, rows as i64, cols as i64, TILE_ROWS as i64)?.max(16))?;
                let done = Buf::zeroed(1 << 20)?;
                let read = |n: usize| -> Result<Vec<u16>> {
                    dev.sync()?;
                    let mut v = vec![0u16; n];
                    y.read(0, &mut v)?;
                    Ok(v)
                };
                // SAFETY (all of these): live device buffers of the sizes the products read and write.
                let tile = |p: &Pack, m: usize, wide: bool| unsafe { kern.tile(dev.stream, p, x.ptr, (y.ptr, wide), m) };
                let engine = |p: &Pack, m: usize| unsafe { kern.gemv(dev.stream, p, x.ptr, y.ptr, m) };
                let library = |p: &Pack, m: usize| unsafe { lib.linear(p, x.ptr, m as i64, y.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream) };
                let p = &packs[0].pack;
                tile(p, TILE_ROWS, false)?;
                let right = read(TILE_ROWS * rows)?;
                for m in [1, 7, 16, 17, 24, 31, 32, 33, 48, 49, 63, TILE_ROWS] {
                    y.write(0, &vec![0x7FC0u16; TILE_ROWS * rows])?;
                    tile(p, m, false)?;
                    let got = read(TILE_ROWS * rows)?;
                    compared += 1;
                    bad += usize::from(got[..m * rows] != right[..m * rows] || got[m * rows..].iter().any(|&v| v != 0x7FC0));
                }
                tile(p, TILE_ROWS, true)?;
                let (mut floats, all) = (vec![0f32; TILE_ROWS * rows], TILE_ROWS * rows);
                dev.sync()?;
                y.read(0, &mut floats)?;
                compared += 1;
                bad += usize::from(floats.iter().zip(&right).any(|(&f, &v)| bf16(f) != v));
                engine(p, 16)?;
                let sixteen = read(16 * rows)?;
                let others = sixteen.iter().zip(&right).filter(|(a, b)| a != b).count();
                library(p, TILE_ROWS)?;
                let (theirs, w) = (read(all)?, Buf::new(rows * cols * 2)?);
                // SAFETY: live device buffers of the sizes the decode reads and writes.
                unsafe { lib.unpack(p, 0, rows as i64, w.ptr, dev.stream)? };
                dev.sync()?;
                let mut hat = vec![0u16; rows * cols];
                w.read(0, &mut hat)?;
                // (the first, a middle and the last rows of W, by every row of x)
                let (mut e_tile, mut e_lib, mut n2) = (0f64, 0f64, 0f64);
                for o in (0..64).chain(rows / 2..rows / 2 + 64).chain(rows - 64..rows) {
                    let of: Vec<f64> = hat[o * cols..(o + 1) * cols].iter().map(|&v| f32_of(v) as f64).collect();
                    for i in 0..TILE_ROWS {
                        let exact: f64 = of.iter().zip(&xs[i * cols..]).map(|(w, &x)| w * f32_of(x) as f64).sum();
                        let (p, q) = (f32_of(right[i * rows + o]) as f64 - exact, f32_of(theirs[i * rows + o]) as f64 - exact);
                        (e_tile, e_lib, n2) = (e_tile + p * p, e_lib + q * q, n2 + exact * exact);
                    }
                }
                let (e_tile, e_lib) = ((e_tile / n2).sqrt(), (e_lib / n2).sqrt());
                compared += 1;
                bad += usize::from(!(e_tile <= e_lib * 1.02));
                println!(
                    "{name:<15} {rows:>6} x {cols:<6} {b:>4}     | {e_tile:.4e} off the exact product, the library's {e_lib:.4e}; {:.2}% of 16 rows' values not the engine's products'",
                    100.0 * others as f64 / (16 * rows) as f64
                );
                let reps = (copies * 2).max(40);
                for &m in ms.iter().filter(|&&m| (1..=TILE_ROWS).contains(&m)) {
                    let mut us = [f64::MAX; 3];
                    for _ in 0..3 {
                        for (way, u) in us.iter_mut().enumerate().filter(|(way, _)| *way != 1 || m <= MOST_ROWS) {
                            let go = |p: &Pack| match way {
                                0 => library(p, m),
                                1 => engine(p, m),
                                _ => tile(p, m, false),
                            };
                            packs.iter().take(4).try_for_each(|p| go(&p.pack))?;
                            dev.sync()?;
                            t.start(dev.stream)?;
                            for i in 0..reps {
                                go(&packs[i % copies].pack)?;
                            }
                            *u = u.min(t.stop(dev.stream)? as f64 * 1e3 / reps as f64);
                        }
                    }
                    let cell = |u: f64| if u == f64::MAX { "-".into() } else { format!("{u:.1}") };
                    println!("{name:<15} {rows:>6} x {cols:<6} {b:>4} {m:>3} | {:>8} {:>8} {:>8}", cell(us[0]), cell(us[1]), cell(us[2]));
                }
            }
        }
        println!("{} the shared tile: {compared} compared, {bad} wrong", if bad == 0 && compared > 0 { "ok  " } else { "FAIL" });
        if bad > 0 || compared == 0 {
            return err("the shared tile has other bits at another number of rows, or is off, or none was tried");
        }
        Ok(())
    }

    /// `--whole-rows [--m 1,2,4,8,16] [--shapes A,B] [--bits 4,13,5,6] [--cuts] [--plant]`: the products of 1 to 16 rows by blocks of whole outputs (`SkinnyKern::whole`) at every matrix their kernels take, the weights read
    /// from the codes and from the copy, against the library's and the tile's: the borders between them are set by it. First their bits: the same by both at every number of rows, for a row in another place too, and with every
    /// number of outputs a block; nothing written past the rows there are; a rounded sum the float's; and no further from the exact product than the library's. Then the times, each launch by another copy of the matrix so
    /// that it is read from memory. `--cuts`: the fastest of all cuts beside `whole::cut`'s. `--plant`: one weight of the copy is another, which the comparison has to find.
    fn wholes(dev: &Dev, lib: &Lib, kern: &SkinnyKern, a: &Args) -> Result<()> {
        const M: usize = FIRST_ROWS;
        let list = |name: &str, default: &str| -> Result<Vec<usize>> {
            a.flag(name).unwrap_or(default).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let (bits, ms, cycle) = (list("bits", "4,13,5,6")?, list("m", "1,2,4,8,16")?, a.num("mb", 1024usize)? << 20);
        let mut r = Rng(0xFEED_0000_0000_0006);
        let t = Timer::new()?;
        let (mut compared, mut bad) = (0, 0);
        println!("{:<15} {:>6} x {:<6} {:>4} {:>3} | {:>8} {:>8} {:>8} {:>8} (us)", "matrix", "rows", "cols", "bits", "M", "library", "tile", "codes", "copy");
        for (name, rows, cols) in asked(a.flag("shapes").unwrap_or("all")) {
            for &b in &bits {
                let tier = random_pack(b as u32, rows, cols, &mut r);
                let copies = (cycle / (tier.data.len() + tier.blocks.len())).clamp(1, 1024);
                let packs: Vec<Dev1> = (0..copies).map(|_| upload(&tier)).collect::<Result<_>>()?;
                if !kern.whole_reads(&packs[0].pack, rows) {
                    println!("{name:<15} {rows:>6} x {cols:<6} {b:>4}: not a matrix the products of whole rows take here");
                    continue;
                }
                let flat: Vec<Buf> = packs.iter().map(|p| kern.unpacked(dev.stream, &p.pack)).collect::<Result<_>>()?;
                dev.sync()?;
                if a.has("plant") {
                    // (one in the middle of the matrix)
                    flat[0].write(rows * cols / 2 * 2, &[bf16(1.0), bf16(1.0)])?;
                }
                let xs: Vec<u16> = (0..M * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
                let x = Buf::new(xs.len() * 2)?;
                x.write(0, &xs)?;
                let y = Buf::zeroed(M * rows * 4)?;
                let ws = Buf::zeroed(lib.linear_workspace(false, rows as i64, cols as i64, M as i64)?.max(16))?;
                let done = Buf::zeroed(1 << 20)?;
                let read = |n: usize| -> Result<Vec<u16>> { vals(dev, &y, n) };
                // SAFETY (all of these): live device buffers of the sizes the products read and write; no launch here writes a matrix or its copy.
                let go = |i: usize, copy: bool, from: usize, m: usize, wide: bool| unsafe {
                    kern.whole(dev.stream, &packs[i].pack, copy.then_some(flat[i].ptr), x.ptr + (from * cols * 2) as u64, (y.ptr, wide), m)
                };
                let library = |p: &Pack, m: usize| unsafe { lib.linear(p, x.ptr, m as i64, y.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream) };
                let tile = |p: &Pack, m: usize| unsafe { kern.first(dev.stream, p, x.ptr, (y.ptr, false), m) };
                let cut_as = |i: usize, copy: bool, m: usize, c: whole::Cut| unsafe {
                    kern.whole_cut(dev.stream, &packs[i].pack, copy.then_some(flat[i].ptr), x.ptr, (y.ptr, false), m, c)
                };
                go(0, false, 0, M, false)?;
                let right = read(M * rows)?;
                let (mut others, mut tried) = ([0usize; 2], 0);
                for copy in [false, true] {
                    for m in 1..=M {
                        for from in [0, M - m] {
                            dev.sync()?;
                            y.write(0, &vec![0x7FC0u16; M * rows])?;
                            go(0, copy, from, m, false)?;
                            let got = read(M * rows)?;
                            others[usize::from(copy)] +=
                                usize::from(got[..m * rows] != right[from * rows..(from + m) * rows] || got[m * rows..].iter().any(|&v| v != 0x7FC0));
                            tried += 1;
                        }
                    }
                    // (as many warps, and any number of outputs a block)
                    let warps = whole::cut(rows, 1, kern.sms).warps;
                    for c in [8, 16, 32, 64].map(|outputs| whole::Cut { outputs, warps }).into_iter().filter(|c| c.made()) {
                        dev.sync()?;
                        y.write(0, &vec![0x7FC0u16; M * rows])?;
                        cut_as(0, copy, M, c)?;
                        others[usize::from(copy)] += usize::from(read(M * rows)? != right);
                        tried += 1;
                    }
                    go(0, copy, 0, M, true)?;
                    let mut floats = vec![0f32; M * rows];
                    dev.sync()?;
                    y.read(0, &mut floats)?;
                    others[usize::from(copy)] += usize::from(floats.iter().zip(&right).any(|(&f, &v)| bf16(f) != v));
                    tried += 1;
                }
                library(&packs[0].pack, M)?;
                let (theirs, w) = (read(M * rows)?, Buf::new(rows * cols * 2)?);
                // SAFETY: live device buffers of the sizes the decode reads and writes.
                unsafe { lib.unpack(&packs[0].pack, 0, rows as i64, w.ptr, dev.stream)? };
                let hat = vals(dev, &w, rows * cols)?;
                // (the first, a middle and the last rows of W, by every row of x)
                let (mut e_mine, mut e_lib, mut n2) = (0f64, 0f64, 0f64);
                for o in (0..64).chain(rows / 2..rows / 2 + 64).chain(rows - 64..rows) {
                    let of: Vec<f64> = hat[o * cols..(o + 1) * cols].iter().map(|&v| f32_of(v) as f64).collect();
                    for i in 0..M {
                        let exact: f64 = of.iter().zip(&xs[i * cols..]).map(|(w, &x)| w * f32_of(x) as f64).sum();
                        let (p, q) = (f32_of(right[i * rows + o]) as f64 - exact, f32_of(theirs[i * rows + o]) as f64 - exact);
                        (e_mine, e_lib, n2) = (e_mine + p * p, e_lib + q * q, n2 + exact * exact);
                    }
                }
                let (e_mine, e_lib) = ((e_mine / n2).sqrt(), (e_lib / n2).sqrt());
                let ok = others == [0; 2] && e_mine <= e_lib * 1.02;
                compared += tried + 1;
                bad += usize::from(!ok);
                println!(
                    "{} {name:<15} {rows:>6} x {cols:<6} {b:>4}: {e_mine:.4e} off the exact product, the library's {e_lib:.4e}; other bits in {} of the {tried} by the codes and {} by the copy",
                    if ok { "ok  " } else { "FAIL" },
                    others[0],
                    others[1]
                );
                let reps = (copies * 2).max(40);
                for &m in ms.iter().filter(|&&m| (1..=M).contains(&m)) {
                    let timed = |go: &dyn Fn(usize) -> Result<()>| -> Result<f64> {
                        (0..copies.min(4)).try_for_each(go)?;
                        dev.sync()?;
                        t.start(dev.stream)?;
                        (0..reps).try_for_each(|i| go(i % copies))?;
                        Ok(t.stop(dev.stream)? as f64 * 1e3 / reps as f64)
                    };
                    let mut us = [f64::MAX; 4];
                    for _ in 0..3 {
                        for (way, u) in us.iter_mut().enumerate().filter(|(way, _)| *way != 1 || kern.first_takes(&packs[0].pack, rows)) {
                            *u = u.min(timed(&|i| match way {
                                0 => library(&packs[i].pack, m),
                                1 => tile(&packs[i].pack, m),
                                _ => go(i, way == 3, 0, m, false),
                            })?);
                        }
                    }
                    let cell = |u: f64| if u == f64::MAX { "-".into() } else { format!("{u:.1}") };
                    let mut best = String::new();
                    if a.has("cuts") {
                        for copy in [false, true] {
                            let mut first = (f64::MAX, whole::cut(rows, m, kern.sms));
                            for c in
                                [8, 16, 32, 64].into_iter().flat_map(|outputs| [2, 4, 8, 16].map(|warps| whole::Cut { outputs, warps })).filter(|c| c.made())
                            {
                                let took = timed(&|i| cut_as(i, copy, m, c))?.min(timed(&|i| cut_as(i, copy, m, c))?);
                                if took < first.0 {
                                    first = (took, c);
                                }
                            }
                            best += &format!(
                                "; {} {:.1} with {} outputs and {} warps",
                                if copy { "by the copy" } else { "at best, by the codes" },
                                first.0,
                                first.1.outputs,
                                first.1.warps
                            );
                        }
                    }
                    let c = whole::cut(rows, m, kern.sms);
                    println!(
                        "{name:<15} {rows:>6} x {cols:<6} {b:>4} {m:>3} | {:>8} {:>8} {:>8} {:>8}  {} outputs, {} warps{best}",
                        cell(us[0]),
                        cell(us[1]),
                        cell(us[2]),
                        cell(us[3]),
                        c.outputs,
                        c.warps
                    );
                }
            }
        }
        println!("{} the products of whole rows: {compared} compared, {bad} matrices wrong", if bad == 0 && compared > 0 { "ok  " } else { "FAIL" });
        if bad > 0 || compared == 0 {
            return err("a product of whole rows has other bits at another number of rows or by the copy, or is off, or none was tried");
        }
        Ok(())
    }

    /// Whose the products of a chain's smaller matrices are (`Small::of`): the tile's as the others' are, the library's, or those of whole rows, by the codes or by the copy.
    #[derive(Clone, Copy, PartialEq)]
    enum Small {
        Tile,
        Library,
        Codes,
        Copy,
    }

    impl Small {
        /// Whether `w` is one of them: a matrix that products of whole rows are asked for by (every one, with GLYD_ENGINE_WHOLE_ROWS=all), or one the tile is not asked for by.
        fn of(kern: &SkinnyKern, w: &Pack) -> bool {
            kern.whole_takes(w, w.rows as usize) || !first_rows(w.rows as usize, w.cols as usize)
        }

        fn said(self) -> &'static str {
            match self {
                Small::Tile => "the tile's products",
                Small::Library => "the library's products",
                Small::Codes => "products of whole rows by the codes",
                Small::Copy => "products of whole rows by a copy",
            }
        }
    }

    /// A chain of layers' matrices and values, launched as a step launches them: `Chain::queue`.
    struct Chain<'a> {
        dev: &'a Dev,
        rows: crate::kern::steps::RowKern,
        /// Of each layer: the two halves of its gated block, that block's way back, the attention's inputs and its output.
        layers: Vec<[Dev1; 4]>,
        /// The copies in bf16 of those that the products of whole rows take.
        flat: Vec<[Option<Buf>; 4]>,
        /// The hidden size, the block's inner one, the width of the attention's inputs and of its output's input.
        dims: [usize; 4],
        from: Buf,
        ones: Buf,
        /// What the launches of a layer write, in their order, each with its values a row; and last of all the copy of the last one's, which a copy queued right behind that launch makes.
        out: Vec<(Buf, usize)>,
        /// The library's workspace and counts, for the products it has.
        lib: (Buf, Buf),
    }

    impl Chain<'_> {
        /// The launches of all layers for `m` rows, their products begun as `begins` says. Every launch reads what the one before it wrote, but for the second of the two products that stand side by side: it reads
        /// what the launch two before it wrote. `small`: whose the products of the smaller matrices (`Small::of`) are; the others are the tile's. `Unwaited`: the first product of each layer alone, whose rows a norm is still writing (the others keep their wait: no two products may count in the same places at once).
        fn queue(&self, kern: &mut SkinnyKern, (begins, small): (Begins, Small), m: usize) -> Result<()> {
            use crate::kern::steps::{lists, Rows};
            let s = self.dev.stream;
            let [d, f, q, o] = self.dims;
            let at = |i: usize| self.out[i].0.ptr;
            let norm = |x: u64, xs: usize, y: u64, k: usize| {
                let of = Rows::norm(lists::NORM, (x, xs as i32), self.ones.ptr, (y, k as i32), m as u32, k as i32, 1e-6);
                // SAFETY: live device buffers of the sizes the call reads and writes.
                unsafe { self.rows.run(s, &of) }
            };
            let mut product = |w: &Dev1, flat: &Option<Buf>, x: u64, y: u64, begins: Begins| {
                kern.begins = begins;
                let small = if Small::of(kern, &w.pack) { small } else { Small::Tile };
                if matches!(small, Small::Codes | Small::Copy) {
                    let copy = flat.as_ref().filter(|_| small == Small::Copy).map(|b| b.ptr);
                    // SAFETY: live device buffers of the sizes the call reads and writes; no launch here writes a matrix or its copy.
                    return unsafe { kern.whole(s, &w.pack, copy, x, (y, false), m) };
                }
                if small == Small::Library {
                    let (ws, done) = &self.lib;
                    // SAFETY: as above; `chain` made the workspace for every matrix and number of rows here.
                    return match unsafe { crate::fold::linear(&w.pack, x, m as i64, y, ws.ptr, ws.bytes, done.ptr, s)? } {
                        true => Ok(()),
                        false => err("the library has no product of these rows"),
                    };
                }
                // SAFETY: as above; no launch here writes a matrix.
                unsafe { kern.first(s, &w.pack, x, (y, false), m) }
            };
            let waited = if begins == Begins::Unwaited { Begins::Early } else { begins };
            let mut from = self.from.ptr;
            for ([up, down, qkv, back], [up2, down2, qkv2, back2]) in self.layers.iter().zip(&self.flat) {
                norm(from, d, at(0), d)?;
                product(up, up2, at(0), at(1), begins)?;
                // SAFETY: as above.
                unsafe { self.rows.run(s, &Rows::gate(lists::GELU_GATE_ROUNDED, at(1), at(2), m as u32, f as i32))? };
                product(down, down2, at(2), at(3), waited)?;
                norm(at(3), d, at(4), d)?;
                product(qkv, qkv2, at(4), at(5), waited)?;
                product(qkv, qkv2, at(4), at(6), waited)?;
                norm(at(6), q, at(7), o)?;
                product(back, back2, at(7), at(8), waited)?;
                from = at(8);
            }
            // (a copy, which has to wait for the whole end of a launch that began early: src/device.rs, above `LAST`)
            // SAFETY: two buffers of this size, alive until the stream is waited for.
            unsafe { crate::dev::copy_d2d_async(at(9), at(8), m * d * 2, s) }
        }

        /// Everything the last layer's launches wrote, once they are done.
        fn wrote(&self, m: usize) -> Result<Vec<Vec<u16>>> {
            self.out.iter().map(|(b, k)| vals(self.dev, b, m * k)).collect()
        }

        /// No numbers in all of it, so that a value read before it was written shows.
        fn spoil(&self) -> Result<()> {
            self.dev.sync()?;
            self.out.iter().try_for_each(|(b, _)| b.write(0, &vec![0xFFFFu16; b.bytes / 2]))
        }
    }

    /// `--chain [--dims HIDDEN,INNER,QKV,OUT (3840,15360,8192,4096)] [--layers N (8)] [--bits 13] [--m 1,4,16] [--tries N (20)] [--plant]`: the launches of a few layers' matrices and of the norms and the
    /// activation between them, one behind another as a step has them, with products that begin after the launch before them has ended and with products that begin before (`Begins`), in a stream and in a
    /// graph that is launched again and again: the same bits of all they write in every try, and the time of a layer each way. Where one of the matrices is a smaller one (`Small::of`), three ways more: such matrices' products by
    /// the library, which begin after the launch before them, between the others that begin early, and those of whole rows (`SkinnyKern::whole`), by the codes and by the copy, which begin early too; the library's bits are its own and those
    /// are one another's, the same in every try. `--plant`: products that begin early and do not wait, whose bits have to be others, by the tile and, where the first matrix is a smaller one, by whole rows.
    fn chain(dev: &Dev, kern: &mut SkinnyKern, a: &Args) -> Result<()> {
        let list = |name: &str, default: &str| -> Result<Vec<usize>> {
            a.flag(name).unwrap_or(default).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let Ok(dims) = <[usize; 4]>::try_from(list("dims", "3840,15360,8192,4096")?) else {
            return err("--dims: four sizes, the hidden one, the inner one, QKV's and the output's input");
        };
        let [d, f, q, o] = dims;
        let (n, bits, tries, plant) = (a.num("layers", 8usize)?.max(1), a.num("bits", 13u32)?, a.num("tries", 20usize)?.max(1), a.has("plant"));
        if o > q {
            return err("--dims: the output's input is a part of QKV's rows here, so no wider than they are");
        }
        let mut r = Rng(0xFEED_0000_0000_0005);
        let packs = [(2 * f, d), (d, f), (q, d), (d, o)].map(|(rows, cols)| random_pack(bits, rows, cols, &mut r));
        let layers = (0..n).map(|_| Ok([upload(&packs[0])?, upload(&packs[1])?, upload(&packs[2])?, upload(&packs[3])?])).collect::<Result<Vec<_>>>()?;
        if let Some(w) = layers[0].iter().find(|w| !kern.first_takes(&w.pack, w.pack.rows as usize)) {
            return err(format!("the tile of 1 to {FIRST_ROWS} rows does not take {} x {} here", w.pack.rows, w.pack.cols));
        }
        let from = Buf::new(FIRST_ROWS * d * 2)?;
        from.write(0, &(0..FIRST_ROWS * d).map(|_| bf16(r.f(-1.0, 1.0))).collect::<Vec<u16>>())?;
        let ones = Buf::new(d.max(o) * 2)?;
        ones.write(0, &vec![bf16(1.0); d.max(o)])?;
        let out = [d, 2 * f, f, d, d, q, q, o, d, d].iter().map(|&k| Ok((Buf::zeroed(FIRST_ROWS * k * 2)?, k))).collect::<Result<Vec<_>>>()?;
        let smaller = layers[0].each_ref().map(|w| Small::of(kern, &w.pack));
        let small = smaller.contains(&true);
        let copy_of = |w: &Dev1| -> Result<Option<Buf>> {
            match kern.whole_takes(&w.pack, w.pack.rows as usize) {
                true => kern.unpacked(dev.stream, &w.pack).map(Some),
                false => Ok(None),
            }
        };
        let mut need = 16;
        for p in &packs {
            for m in 1..=FIRST_ROWS {
                need = need.max(crate::fold::linear_workspace(false, p.rows as i64, p.cols as i64, m as i64)?.unwrap_or(0));
            }
        }
        let lib = (Buf::zeroed(need)?, Buf::zeroed(4 << 18)?);
        let flat = layers.iter().map(|l| Ok([copy_of(&l[0])?, copy_of(&l[1])?, copy_of(&l[2])?, copy_of(&l[3])?])).collect::<Result<Vec<_>>>()?;
        dev.sync()?;
        // (the products of whole rows are here where they take every smaller matrix of the chain)
        let whole = small && flat[0].iter().zip(smaller).all(|(b, small)| b.is_some() || !small);
        let c = Chain { dev, rows: crate::kern::steps::RowKern::load(dev)?, layers, flat, dims, from, ones, out, lib };
        let early = if plant { Begins::Unwaited } else { Begins::Early };
        // (each way, and which of the serial ones, `serial`, it is held to)
        let serial = [Small::Tile, Small::Library, Small::Codes];
        let mut ways = vec![((Begins::After, Small::Tile), 0), ((early, Small::Tile), 0)];
        if small && !plant {
            ways.push(((Begins::Early, Small::Library), 1));
        }
        if whole && (!plant || smaller[0]) {
            ways.extend([((early, Small::Codes), 2), ((early, Small::Copy), 2)]);
        }
        let t = Timer::new()?;
        let (mut compared, mut bad) = (0, 0);
        println!(
            "{n} layers of {} launches, hidden {d}, inner {f}, {q} and {o}, {bits} bits{}",
            c.out.len() - 1,
            if plant { ", the first product of each with no wait (a planted fault)" } else { "" }
        );
        for m in list("m", "1,4,16")?.into_iter().filter(|m| (1..=FIRST_ROWS).contains(m)) {
            let mut wants = Vec::new();
            for (k, &whose) in serial.iter().enumerate() {
                if ways.iter().any(|w| w.1 == k) {
                    c.spoil()?;
                    c.queue(kern, (Begins::After, whose), m)?;
                    wants.push(c.wrote(m)?);
                } else {
                    wants.push(Vec::new());
                }
            }
            if wants.iter().flatten().flatten().any(|&v| v & 0x7F80 == 0x7F80) {
                return err(format!("{m} rows: a chain with values that are no numbers"));
            }
            for in_graph in [false, true] {
                let place = if in_graph { "in a graph" } else { "in a stream" };
                let graphs = match in_graph {
                    true => Some(ways.iter().map(|(way, _)| dev.capture(|| c.queue(kern, *way, m))).collect::<Result<Vec<_>>>()?),
                    false => None,
                };
                let mut go = |way: usize| match &graphs {
                    // SAFETY: the chain's buffers, matrices and kernels are alive, and its graphs are launched on the stream they were captured on.
                    Some(g) => unsafe { g[way].launch(dev.stream) },
                    None => c.queue(kern, ways[way].0, m),
                };
                let mut others = vec![0; ways.len()];
                for _ in 0..tries {
                    for (way, others) in others.iter_mut().enumerate() {
                        c.spoil()?;
                        go(way)?;
                        *others += usize::from(c.wrote(m)? != wants[ways[way].1]);
                        compared += 1;
                    }
                }
                let mut us = vec![f64::MAX; ways.len()];
                for _ in 0..5 {
                    for (way, us) in us.iter_mut().enumerate() {
                        const REPS: usize = 10;
                        go(way)?;
                        dev.sync()?;
                        t.start(dev.stream)?;
                        (0..REPS).try_for_each(|_| go(way))?;
                        *us = us.min(t.stop(dev.stream)? as f64 * 1e3 / (REPS * n) as f64);
                    }
                }
                dev.sync()?;
                let wrong: usize = others.iter().sum();
                bad += wrong;
                println!(
                    "{} {m:>2} rows, {place}: a layer {:.1} us with products after the launch before them, {:.1} with products that begin early{}; of {tries} tries each {others:?} have other bits",
                    if wrong == 0 { "ok  " } else { "FAIL" },
                    us[0],
                    us[1],
                    ways.iter().zip(&us).skip(2).map(|(((_, whose), _), us)| format!(", {us:.1} with {} of the smaller matrices between them", whose.said())).collect::<String>()
                );
            }
        }
        println!("{} the chain: {compared} compared, {bad} of other bits", if bad == 0 && compared > 0 { "ok  " } else { "FAIL" });
        if bad > 0 || compared == 0 {
            return err("a product that begins early has other bits, or none was tried");
        }
        Ok(())
    }

    fn forms_agree(dev: &Dev, kern: &mut SkinnyKern) -> Result<()> {
        let mut r = Rng(0x0DDB_1A5E_5BAD_5EED);
        let (pick, mut n, mut bad) = (kern.pick, 0, 0);
        for bits in [4, 5, 6, INT4H] {
            for (rows, cols) in [(64usize, 32usize), (128, 224), (192, 288), (1024, 4096), (2048, 1056), (3840, 4096)] {
                let t = random_pack(bits, rows, cols, &mut r);
                let d = upload(&t)?;
                for m in [1usize, 2, 4, 5, 8, 9, 13, 16, 17, 24, 25, 32, 33, 47, MOST_ROWS] {
                    let xs: Vec<u16> = (0..m * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
                    let x = Buf::new(xs.len() * 2)?;
                    x.write(0, &xs)?;
                    let mut first: Option<Vec<u16>> = None;
                    if m > 16 {
                        // (what every tile is held to: the same rows in products of 16)
                        let y = Buf::zeroed(m * rows * 2)?;
                        for at in (0..m).step_by(16) {
                            let (x, y) = (x.ptr + (at * cols * 2) as u64, y.ptr + (at * rows * 2) as u64);
                            // SAFETY: live device buffers of the sizes the products read and write.
                            unsafe { kern.gemv(dev.stream, &d.pack, x, y, 16.min(m - at))? };
                        }
                        dev.sync()?;
                        let mut out = vec![0u16; m * rows];
                        y.read(0, &mut out)?;
                        first = Some(out);
                    }
                    for f in [Form::Loads, Form::Asks, Form::Split, Form::Split] {
                        if f == Form::Split && (m > 16 || !splits(rows / 64, t.tiers[0] >> 24, dev.sms)) {
                            continue;
                        }
                        let y = Buf::zeroed(m * rows * 2)?;
                        kern.pick = Some(f);
                        // SAFETY: live device buffers of the sizes the products read and write.
                        unsafe { kern.gemv(dev.stream, &d.pack, x.ptr, y.ptr, m)? };
                        dev.sync()?;
                        let mut out = vec![0u16; m * rows];
                        y.read(0, &mut out)?;
                        let Some(want) = &first else {
                            first = Some(out);
                            continue;
                        };
                        n += 1;
                        if *want != out {
                            bad += 1;
                            println!("FAIL layout {bits}, {rows} x {cols}, {m} rows: the form {f:?} has other bits than Loads");
                        }
                    }
                }
            }
        }
        kern.pick = pick;
        println!("{} the forms of a product: {n} compared, {bad} of other bits", if bad == 0 { "ok  " } else { "FAIL" });
        if bad > 0 {
            return err("a form of a skinny product has other bits");
        }
        Ok(())
    }

    /// The tile over two matrices in one launch (`SkinnyKern::first_two`): to the bit what the same tile gives by one matrix that has the second's rows behind the first's, with the first's filled up to a whole group, at
    /// numbers of rows that fill a tile and that do not, by the tile by 128 columns a stage where it is the one and by the older one. In the exact four-bit layout the second matrix's scales have an exponent of their own as well: one more, and its products are twice as large. A second matrix whose
    /// scales are the first one's has to be seen.
    fn pairs_agree(dev: &Dev, kern: &SkinnyKern) -> Result<()> {
        if kern.first.is_none() {
            return Ok(());
        }
        let mut r = Rng(0x7A1B_0F2C_33D4_5E69);
        let (mut n, mut bad, mut seen) = (0, 0, 0);
        for (few, bits) in [None, kern.few.as_ref()].into_iter().take(1 + kern.few.is_some() as usize).flat_map(|few| [4, 5, 6, INT4H].map(|bits| (few, bits)))
        {
            let (own, group) = (SkinnyKern::pairs(dev, few.is_some())?, 64 * if few.is_some() { FEW_BLOCKS } else { FIRST_BLOCKS });
            for (first, second, cols) in [(9216usize, 640usize, 2048usize), (4160, 256, 2560), (2048, 64, 4096), (1088, 1088, 1024)] {
                let from = first.next_multiple_of(group);
                let t = random_pack(bits, from + second, cols, &mut r);
                let d = upload(&t)?;
                let Words::Tiered { blocks, block_base, tiers } = d.pack.words else { return err("a random pack of another layout") };
                let step = step_bytes(tiers[0] >> 24);
                // (rows `at` and on of the joined matrix, as a matrix of its own: a block of 64 rows is cols / 16 steps, and 64 bytes of scales a step)
                let part = |at: usize, rows: usize, more: u32| Pack {
                    data: d.pack.data + (at / 64 * (cols / 16) * step) as u64,
                    words: Words::Tiered { blocks: blocks + (at / 64 * (cols / 16) * 64) as u64, block_base, tiers: [tiers[0], tiers[1] + more, tiers[2]] },
                    rows: rows as i64,
                    cols: cols as i64,
                };
                let (a, b) = (part(0, first, 0), part(from, second, 0));
                let twice = part(from, second, 1);
                let fault = Pack { words: a.words, ..b };
                for m in [1usize, 3, 4, 8, 13, 16] {
                    let x = Buf::new(m * cols * 2)?;
                    x.write(0, &(0..m * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect::<Vec<u16>>())?;
                    let (whole, ya, yb) = (Buf::zeroed(m * (from + second) * 2)?, Buf::zeroed(m * first * 2)?, Buf::zeroed(m * second * 2)?);
                    let shared = first_shared(tiers[0] >> 24, FIRST_BLOCKS, 1);
                    let l = [INT4, INT5, INT6, INT4H].iter().position(|&l| l == tiers[0] >> 24).expect("a layout these take");
                    let one = &kern.first.as_ref().expect("asked above")[l];
                    let (parts, done) = kern.sums(dev.stream);
                    let base = if bits == INT4H { tiers[1] } else { 0 };
                    let grid = kern.grid(group, from + second, cols);
                    match few {
                        Some(few) => {
                            let of = (d.pack.data, blocks, base, (from + second) as i32, cols as i32);
                            let grid =
                                few_grid((from + second).div_ceil(group), cols, dev.sms).ok_or_else(|| Error("a matrix that the tile does not take".into()))?;
                            // SAFETY: live device buffers of the sizes the products read and write.
                            unsafe { kern.few((few, Begins::After), dev.stream, (tiers[0] >> 24, of), x.ptr, (whole.ptr, false), (m, grid))? }
                        }
                        // SAFETY: as above.
                        None => unsafe {
                            launch!(one, [grid, 1, 1], [group as u32, 1, 1], smem shared, dev.stream; d.pack.data, blocks, x.ptr, whole.ptr, (from + second) as i32, cols as i32, m as i32, base, 0i32, parts, done, 0i32)?
                        },
                    }
                    let whole = vals(dev, &whole, m * (from + second))?;
                    let want = |at: usize, rows: usize| whole.chunks(from + second).flat_map(|y| &y[at..at + rows]).copied().collect::<Vec<u16>>();
                    let (wa, wb) = (want(0, first), want(from, second));
                    let run = |b: &Pack| -> Result<(Vec<u16>, Vec<u16>)> {
                        // SAFETY: as above.
                        unsafe { kern.launch_two(&own, dev.stream, (&a, ya.ptr), (b, yb.ptr), x.ptr, m)? };
                        Ok((vals(dev, &ya, m * first)?, vals(dev, &yb, m * second)?))
                    };
                    let mut same = run(&b)? == (wa.clone(), wb.clone());
                    if bits == INT4H {
                        let (a, b) = run(&twice)?;
                        same &= a == wa && b.iter().zip(&wb).all(|(&b, &w)| f32_of(b) == 2.0 * f32_of(w));
                    }
                    n += 1;
                    if !same {
                        bad += 1;
                        println!(
                            "FAIL layout {bits}, {first} and {second} x {cols}, {m} rows, by {group} outputs: one launch of two matrices has other bits than one of both in one"
                        );
                    }
                    seen += usize::from(run(&fault)?.1 != wb);
                }
            }
        }
        let good = bad == 0 && seen == n;
        println!("{} two matrices in one launch: {n} compared, {bad} of other bits; {seen} of {n} planted faults seen", if good { "ok  " } else { "FAIL" });
        if !good {
            return err("a product over two matrices has other bits, or a planted fault was not seen");
        }
        Ok(())
    }

    /// `n` values of 16 bits, once what is queued is done.
    fn vals(dev: &Dev, b: &Buf, n: usize) -> Result<Vec<u16>> {
        dev.sync()?;
        let mut v = vec![0u16; n];
        b.read(0, &mut v)?;
        Ok(v)
    }

    /// The weights of a matrix as the library decodes them: its rows one behind the other.
    fn unpacked(dev: &Dev, lib: &Lib, w: &Pack) -> Result<Vec<u16>> {
        let whole = Buf::zeroed(w.rows as usize * w.cols as usize * 2)?;
        // SAFETY: a live pack, and room for all of its values.
        unsafe { lib.unpack(w, 0, w.rows as i64, whole.ptr, dev.stream)? };
        vals(dev, &whole, w.rows as usize * w.cols as usize)
    }

    /// `m` rows of inputs, and an output of each with the value it has to have, to the bit. That sum is one weight, while up to 2^15 times as much is added to it and taken off again across every 2,048th input, where a
    /// product may begin its sums anew: each time of another size and the other sign. No partial sum needs more than the 24 bits of an fp32, so whatever is lost where a sum is cut and joined shows.
    fn swings(hat: &[u16], rows: usize, cols: usize, m: usize) -> (Vec<u16>, Vec<(usize, u16)>) {
        let part = if cols > 2048 { 2048 } else { cols / 2 };
        let mut xs = vec![0u16; m * cols];
        let mut want = Vec::with_capacity(m);
        for (i, x) in xs.chunks_mut(cols).enumerate() {
            let o = i * 7919 % rows;
            let w = &hat[o * cols..][..cols];
            let size = |c: usize| f32_of(w[c]).abs();
            let top = |stage: usize| (stage * 64..(stage + 1) * 64).max_by(|&a, &b| size(a).total_cmp(&size(b))).unwrap_or(0);
            let one = top(0);
            x[one] = bf16(1.0);
            for k in 1..cols.div_ceil(part) {
                // (what one input adds shortly before the cut another takes off shortly behind it: each is the other's weight, so the two products are the same)
                let (a, b) = (top(k * part / 64 - 1 - i % 3), top(k * part / 64 + i % 4));
                let to = size(one).log2().floor() + (15 - (k - 1) * 3 % 5) as f32 - (size(a) * size(b)).log2().floor();
                let by = to.exp2() * if (i + k) % 2 == 0 { 1.0 } else { -1.0 };
                (x[a], x[b]) = (bf16(f32_of(w[b]) * by), bf16(f32_of(w[a]) * -by));
            }
            want.push((o, w[one]));
        }
        (xs, want)
    }

    /// A value that is no finite number, as all of its kind: infinite by its sign, or no number; 0 for any other.
    fn strangely(v: f32) -> u16 {
        if v.is_nan() {
            0x7FC0
        } else if v.is_infinite() {
            bf16(v)
        } else {
            0
        }
    }

    /// The rows `xs` made such that sums of each are infinite or no number, by turns, and what has to come of it: a row, an output, and which of the two (`strangely`; None: either). An infinite input, or one that is no number, in the
    /// matrix's first stage and an infinite one in its last: 64 outputs of the row are what those two products and their sum are, however often the sum is cut between them. Or every input as large as can be, of the sign its
    /// weight has for one output: that sum passes the end of fp32's range, and may come out as no number where a cut lies behind it, but never as a finite one.
    fn endless(hat: &[u16], (rows, cols): (usize, usize), xs: &[u16]) -> (Vec<u16>, Vec<(usize, usize, Option<u16>)>) {
        const MOST: u16 = 0x7F00; // 2^127
        let [no, up, down] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let (mut xs, mut want) = (xs.to_vec(), Vec::new());
        for (i, x) in xs.chunks_mut(cols).enumerate() {
            let of = |o: usize| &hat[o * cols..][..cols];
            let (a, b) = (i % 64, cols - 1 - i % 64);
            let Some(&(p, q)) = [(up, up), (up, down), (down, down), (no, up)].get(i % 5) else {
                let o = i * 7919 % rows;
                x.iter_mut().zip(of(o)).for_each(|(x, w)| *x = MOST | w & 0x8000);
                if of(o).iter().map(|&w| f32_of(w).abs() as f64).sum::<f64>() > 2.0 {
                    want.push((i, o, None));
                }
                continue;
            };
            (x[a], x[b]) = (bf16(p), bf16(q));
            for o in (0..64).map(|j| (i * 7919 + j * rows.div_ceil(64)) % rows) {
                want.push((i, o, Some(strangely(f32_of(of(o)[a]) * p + f32_of(of(o)[b]) * q))));
            }
        }
        (xs, want)
    }

    /// How many of the sums that `endless` names did not come out as they have to, where `got` has that of a row and an output.
    fn made_finite(want: &[(usize, usize, Option<u16>)], got: impl Fn(usize, usize) -> u16) -> usize {
        want.iter().filter(|&&(i, o, want)| want.map_or(strangely(f32_of(got(i, o))) == 0, |w| strangely(f32_of(got(i, o))) != w)).count()
    }

    /// How far two products of `m` rows (`ys`, the one held and the library's) are from the f64 product of the matrix as the library decodes it (`hat`), at up to 64 rows by 512 outputs spread over all of them, as shares of its
    /// size; and how far each leans, the part of that product that it has too much, beside the product rounded once (less than none: too little, as sums have that are rounded towards zero).
    fn far_off(hat: &[u16], (rows, cols): (usize, usize), xs: &[u16], ys: [&[u16]; 2], m: usize) -> [(f64, f64); 2] {
        use crate::logits::sums::{round, sums};
        let (n, at) = (rows.min(512), (0..m).step_by(m.div_ceil(64)).collect::<Vec<_>>());
        let outputs: Vec<usize> = (0..n).map(|j| (j * rows / n + j) % rows).collect();
        let x: Vec<f64> = at.iter().flat_map(|&i| &xs[i * cols..][..cols]).map(|&v| f32_of(v) as f64).collect();
        // (of each product its error's square and its lean by the sum, and the sums' own squares)
        let part = |outputs: &[usize]| {
            let w: Vec<u16> = outputs.iter().flat_map(|&o| &hat[o * cols..][..cols]).copied().collect();
            let mut e = [[0f64; 2]; 3];
            for (&o, of) in outputs.iter().zip(sums(&w, &x, cols).chunks_exact(at.len())) {
                for (&i, &s) in at.iter().zip(of) {
                    for (e, y) in e.iter_mut().zip(ys) {
                        let v = f32_of(y[i * rows + o]) as f64;
                        *e = [e[0] + (v - s) * (v - s), e[1] + (v - f32_of(round(s)) as f64) * s];
                    }
                    e[2][0] += s * s;
                }
            }
            e
        };
        let (part, each) = (&part, n.div_ceil(std::thread::available_parallelism().map_or(1, |t| t.get())));
        let e = std::thread::scope(|sc| {
            let run: Vec<_> = outputs.chunks(each).map(|o| sc.spawn(move || part(o))).collect();
            run.into_iter().map(|t| t.join().unwrap()).fold([[0f64; 2]; 3], |a, b| std::array::from_fn(|i| [a[i][0] + b[i][0], a[i][1] + b[i][1]]))
        });
        [0, 1].map(|k| ((e[k][0] / e[2][0]).sqrt(), e[k][1] / e[2][0]))
    }

    /// The most that two products of `rows` outputs are apart in any 16 rows by 64 outputs of them, as a share of that piece's own size: a piece that is wrong is not lost among all the others.
    fn apart(a: &[u16], b: &[u16], rows: usize) -> f64 {
        let mut most = 0f64;
        for (a, b) in a.chunks(16 * rows).zip(b.chunks(16 * rows)) {
            let mut sums = vec![(0f64, 0f64); rows.div_ceil(64)];
            for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
                let (a, b, s) = (f32_of(a) as f64, f32_of(b) as f64, &mut sums[k % rows / 64]);
                // (a value that is no number is as far off as can be)
                *s = (s.0 + if a.is_finite() { (a - b) * (a - b) } else { f64::INFINITY }, s.1 + b * b);
            }
            most = sums.iter().fold(most, |m, s| m.max((s.0 / s.1.max(f64::MIN_POSITIVE)).sqrt()));
        }
        most
    }

    /// `m` rows by `w` as a head's (src/dense_hopper.rs `run_wide`), over the matrix' copies `at`: us a launch, and of the library's product with its sums as they are in launches of 64 rows; how many of its sums do
    /// not round to what the same tile gives rounded (`run_as_a_heads`); and whether two sums exchanged by hand are among them.
    fn as_a_head<'a>(
        (dev, t): (&Dev, &Timer),
        k: &crate::dense_hopper::DenseHopper,
        (w, at): (&Pack, &dyn Fn(usize) -> &'a Pack),
        (x, m): (u64, usize),
        (ws, done): (&Buf, &Buf),
        reps: usize,
    ) -> Result<(f64, f64, usize, bool)> {
        let (rows, cols, s) = (w.rows as usize, w.cols as usize, dev.stream);
        let y = Buf::new(4 * m * rows)?;
        // SAFETY: live device buffers of the sizes the product reads and writes.
        unsafe { k.run_as_a_heads(s, w, x, y.ptr, m, ws, done)? };
        let mine = vals(dev, &y, m * rows)?;
        y.fill_async(0x7F, s)?;
        // SAFETY: live device buffers of the sizes the product reads and writes, a float a sum.
        let own = |w: &Pack| unsafe { k.run_wide(s, w, x, y.ptr, m, ws, done) };
        own(w)?;
        dev.sync()?;
        let mut sums = vec![0f32; m * rows];
        y.read(0, &mut sums)?;
        let other = |sums: &[f32]| sums.iter().zip(&mine).filter(|(v, r)| bf16(**v) != **r).count();
        let wrong = other(&sums);
        sums.swap(0, rows + 1);
        let seen = other(&sums) > wrong;
        let time = |run: &dyn Fn(&Pack) -> Result<()>| -> Result<f64> {
            t.start(s)?;
            (0..reps).try_for_each(|i| run(at(i)))?;
            Ok(t.stop(s)? as f64 * 1e3 / reps as f64)
        };
        let sixty_fours = |w: &Pack| {
            (0..m).step_by(64).try_for_each(|r| {
                let (xa, ya) = (x + (2 * r * cols) as u64, y.ptr + (4 * r * rows) as u64);
                // SAFETY: as above, rows `r` on.
                match unsafe { crate::fold::linear_wide(w, xa, 64.min(m - r) as i64, ya, (ws.ptr, ws.bytes, done.ptr), s)? } {
                    true => Ok(()),
                    false => err("the library has no product of a head's 64 rows"),
                }
            })
        };
        Ok((time(&own)?, time(&sixty_fours)?, wrong, seen))
    }

    pub fn run(a: &Args) -> Result<()> {
        let dev = Dev::new(0)?;
        let lib = Lib::find()?;
        let mut kern = SkinnyKern::load(&dev)?;
        println!("{} (sm_{}{}), {}: the skinny products of the Int4 and Int5 layouts", dev.name, dev.cc.0, dev.cc.1, lib.path);
        if a.has("chain") {
            return chain(&dev, &mut kern, a);
        }
        if a.has("gguf") {
            return gguf(&dev, &kern, a);
        }
        check(&dev, &lib, &kern)?;
        forms_agree(&dev, &mut kern)?;
        pairs_agree(&dev, &kern)?;
        if a.has("shared-tile") {
            return tiles(&dev, &lib, &kern, a);
        }
        if a.has("whole-rows") {
            return wholes(&dev, &lib, &kern, a);
        }
        if a.has("no-speed") {
            return Ok(());
        }
        if a.has("errors") {
            return errors(&dev, &lib, &kern, a.flag("shapes").unwrap_or("all"));
        }
        if let Some(spec) = a.flag("prefill") {
            // --prefill M,M,...: the library's product for a prompt chunk of M rows on each shape (TFLOPS against the card's 104 of bf16 with fp32 sums), and on a whole Hopper GPU the engine's own
            // for such a chunk (src/dense_hopper.rs `run`), for a step's 17 to 64 rows (`run_step`) and the tile of up to 16 (`first`) beside it: its values held to the library's and to the exact product, then its time
            let mut many = crate::dense_hopper::DenseHopper::load(&dev)?;
            let (mut held, mut shorter, mut bad) = (0, 0, 0);
            let mut borders = std::collections::BTreeMap::<usize, (usize, usize)>::new();
            // (two roundings to bf16 of nearly the same sum: a tenth of this)
            const APART: f64 = 0.01;
            let mlist: Vec<usize> =
                spec.split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--prefill {x}: not a number")))).collect::<Result<_>>()?;
            let bits: Vec<u32> = a.flag("bits").unwrap_or("5").split(',').map(|x| x.trim().parse().unwrap_or(5)).collect();
            let mut r = Rng(0xFEED_0000_0000_0002);
            let t = Timer::new()?;
            println!("{:<15} {:>7} {:>7} {:>3} {:>6} | {:>7} {:>9} {:>8} {:>6}", "matrix", "rows", "cols", "bits", "M", "ws MiB", "lib us", "TFLOPS", "of 104");
            for (name, rows, cols) in asked(a.flag("shapes").unwrap_or("all")) {
                for &b in &bits {
                    // (12: the lossless layout)
                    let exact = (b == 12).then(|| random_lossless(rows, cols, &mut r));
                    let tier = if b == 12 { None } else { Some(random_pack(b, rows, cols, &mut r)) };
                    let made = || match (&exact, &tier) {
                        (Some(t), _) => upload_lossless(t),
                        (_, Some(t)) => upload(t),
                        _ => err("no matrix"),
                    };
                    let d = made()?;
                    let one = d.data.bytes + d.blocks.bytes;
                    // (a step's few rows are timed over so many copies of the matrix that each run reads memory, not the L2; a prompt's many rows take longer than either)
                    let most = crate::dense_hopper::STEP_TILES[2];
                    let few = mlist.iter().any(|&m| m <= most);
                    let more = if few { ((a.num("mb", 1024usize)? << 20) / one).clamp(1, 1024) } else { 0 };
                    let packs: Vec<Dev1> = (0..more).map(|_| made()).collect::<Result<_>>()?;
                    if let Some(k) = &mut many {
                        k.read_scales(dev.stream, packs.iter().chain([&d]).map(|p| ((), &p.pack)), std::iter::empty())?;
                    }
                    for &m in &mlist {
                        let at = |i: usize| if m <= most { &packs[i % packs.len()].pack } else { &d.pack };
                        let xs: Vec<u16> = (0..m * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
                        let x = Buf::new(xs.len() * 2)?;
                        x.write(0, &xs)?;
                        let y = Buf::zeroed(m * rows * 2)?;
                        let theirs = lib.linear_workspace(b == 12, rows as i64, cols as i64, m as i64)?;
                        let ws = Buf::zeroed(theirs.max(many.as_ref().map_or(16, |k| k.room())))?;
                        let done = Buf::zeroed(1 << 20)?;
                        // SAFETY: live device buffers of the sizes the product reads and writes.
                        let once = |w: &Pack| unsafe { lib.linear(w, x.ptr, m as i64, y.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream) };
                        for _ in 0..2 {
                            once(&d.pack)?;
                        }
                        dev.sync()?;
                        let reps = if m >= 2048 { 6 } else { (2 * more).max(20) };
                        t.start(dev.stream)?;
                        for i in 0..reps {
                            once(at(i))?;
                        }
                        let us = t.stop(dev.stream)? as f64 * 1e3 / reps as f64;
                        let tf = 2.0 * m as f64 * rows as f64 * cols as f64 / us / 1e6;
                        print!(
                            "{name:<15} {rows:>7} {cols:>7} {b:>3} {m:>6} | {:>7.1} {us:>9.1} {tf:>8.1} {:>5.0}%",
                            theirs as f64 / 1048576.0,
                            100.0 * tf / 104.0
                        );
                        // (which of the engine's products takes so many rows: the tile of 16, a step's, a prompt's, or for a step's by GLYD_ENGINE_STEP_ROWS the shared tile or the tile of 16 in several launches; and the
                        // rows of a tile of it)
                        use crate::dense_hopper::Steps;
                        let kind = |m: usize| match &many {
                            _ if (1..=FIRST_ROWS).contains(&m) && kern.first_takes(&d.pack, rows) => Some((0, FIRST_ROWS)),
                            Some(k) if k.takes_step(&d.pack, m) => Some((1, k.tile_rows(&d.pack, m))),
                            Some(k)
                                if matches!(k.step_way(), Steps::Shared | Steps::Anew) && kern.first_takes(&d.pack, rows) && kern.tiled(&d.pack, rows, m) =>
                            {
                                Some((3, TILE_ROWS))
                            }
                            Some(k) if k.step_way() == Steps::First && (17..=TILE_ROWS).contains(&m) && kern.first_takes(&d.pack, rows) => Some((4, TILE_ROWS)),
                            Some(k) if k.takes(&d.pack, m) => Some((2, k.tile_rows(&d.pack, m))),
                            _ => None,
                        };
                        let Some((_, tile)) = kind(m) else {
                            println!();
                            continue;
                        };
                        let theirs = vals(&dev, &y, m * rows)?;
                        y.fill_async(0x7F, dev.stream)?;
                        let by = |w: &Pack, x: u64, m: usize| match (&many, kind(m)) {
                            // SAFETY: as above.
                            (_, Some((0, _))) => unsafe { kern.first(dev.stream, w, x, (y.ptr, false), m) },
                            // SAFETY: as above.
                            (_, Some((3, _))) => unsafe { kern.tile(dev.stream, w, x, (y.ptr, false), m) },
                            (_, Some((4, _))) => (0..m).step_by(FIRST_ROWS).try_for_each(|at| {
                                let (xa, ya) = (x + (at * cols * 2) as u64, y.ptr + (at * rows * 2) as u64);
                                // SAFETY: as above, rows `at` on.
                                unsafe { kern.first(dev.stream, w, xa, (ya, false), FIRST_ROWS.min(m - at)) }
                            }),
                            // SAFETY: as above.
                            (Some(k), Some((1, _))) => unsafe { k.run_step(dev.stream, w, x, y.ptr, m, &ws, &done) },
                            // SAFETY: as above.
                            (Some(k), Some(_)) => unsafe { k.run(dev.stream, w, x, y.ptr, m, &ws, &done) },
                            _ => err("no product of the engine's of so many rows"),
                        };
                        let run = |x: u64, m: usize| by(&d.pack, x, m);
                        let once = || run(x.ptr, m);
                        once()?;
                        let mut mine = vals(&dev, &y, m * rows)?;
                        let hat = unpacked(&dev, &lib, &d.pack)?;
                        let far = far_off(&hat, (rows, cols), &xs, [&mine, &theirs], m);
                        let off = apart(&mine, &theirs, rows);
                        t.start(dev.stream)?;
                        for i in 0..reps {
                            by(at(i), x.ptr, m)?;
                        }
                        let own = t.stop(dev.stream)? as f64 * 1e3 / reps as f64;
                        let again = vals(&dev, &y, m * rows)? == mine;
                        let head = match many.as_ref().filter(|k| k.takes_head(&d.pack, m)) {
                            Some(k) => Some(as_a_head((&dev, &t), k, (&d.pack, &at), (x.ptr, m), (&ws, &done), reps)?),
                            None => None,
                        };
                        // (what a row's bits may turn on: the same pass without its last row gives every other row the same bits, and without its first, each row one place earlier, all but those that come to lie in
                        // the tile before; both where the shorter pass is as many of the same tiles. Where it is by another of the three products, whose bits are its own, there is a border: each is said at the end, and
                        // bits that change anywhere else are a fault)
                        let less = m - 1;
                        let (mut placed, mut moved) = (0, 0);
                        let over = kind(less).filter(|l| Some(*l) != kind(m));
                        if over.is_some() || kind(less).is_some() && less.div_ceil(tile) == m.div_ceil(tile) {
                            for from in [0, 1] {
                                // (a row fewer of the same buffers)
                                run(x.ptr + (from * cols * 2) as u64, less)?;
                                let part = vals(&dev, &y, less * rows)?;
                                let other = (0..less).filter(|i| part[i * rows..][..rows] != mine[(i + from) * rows..][..rows]);
                                let (edge, wrong): (Vec<usize>, Vec<usize>) = other.partition(|i| from == 1 && (i + 1) % tile == 0);
                                (placed, moved) = (placed + wrong.len(), moved + edge.len());
                            }
                            if over.is_some() {
                                let b = borders.entry(less).or_default();
                                *b = (b.0 + placed + moved, b.1 + 2 * less);
                                (placed, moved) = (0, 0);
                            } else {
                                shorter += 1;
                            }
                        }
                        // (nor on what the other rows hold: every seventh row beside others that are all zero, and beside others 2^10 times larger, of which one is infinite at one input and one has an
                        // input that is no number. Those two come out as the library's do, and a row 2^90 times larger as 2^90 times the row, to the bit; one 2^110 times smaller as near to it as rounding lets)
                        let times = |v: u16, by: i32| {
                            let e = (v >> 7 & 0xFF) as i32;
                            if e == 0 || !(1..255).contains(&(e + by)) {
                                v & 0x8000
                            } else {
                                (v & 0x807F) | ((e + by) as u16) << 7
                            }
                        };
                        let kept = |i: usize| i % 7 == 3;
                        let (mut beside, mut strange) = (0, 0);
                        for alone in [true, false] {
                            let mut other = xs.clone();
                            for (i, r) in other.chunks_mut(cols).enumerate().filter(|(i, _)| !kept(*i)) {
                                match (alone, i) {
                                    (true, _) => r.fill(0),
                                    (_, 0) => r[cols / 3] = 0x7F80,
                                    (_, 1) => r[cols / 3] = 0x7FC0,
                                    (_, 2) => r.iter_mut().for_each(|v| *v = times(*v, 90)),
                                    (_, 4) => r.iter_mut().for_each(|v| *v = times(*v, -110)),
                                    _ => r.iter_mut().for_each(|v| *v = times(*v, 10)),
                                }
                            }
                            x.write(0, &other)?;
                            y.fill_async(0x7F, dev.stream)?;
                            once()?;
                            let got = vals(&dev, &y, m * rows)?;
                            beside += (0..m).filter(|&i| kept(i) && got[i * rows..][..rows] != mine[i * rows..][..rows]).count();
                            if !alone {
                                // SAFETY: as the library's product above.
                                unsafe { lib.linear(&d.pack, x.ptr, m as i64, y.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream)? };
                                let two = m.min(2) * rows;
                                let theirs = vals(&dev, &y, two)?;
                                let of = |i: usize| got[i * rows..][..rows].iter().zip(&mine[i * rows..][..rows]);
                                strange += (0..two).filter(|&i| strangely(f32_of(got[i])) != strangely(f32_of(theirs[i]))).count();
                                if m <= 4 {
                                    continue;
                                }
                                strange += of(2).filter(|(g, w)| **g != times(**w, 90)).count();
                                let far = of(4).fold((0f64, 0f64), |s, (g, w)| {
                                    let (g, w) = (f32_of(*g) as f64, f32_of(*w) as f64 * 2f64.powi(-110));
                                    (s.0 + (g - w) * (g - w), s.1 + w * w)
                                });
                                strange += usize::from(!(far.0 <= far.1 * APART * APART));
                            }
                        }
                        // (nor is a sum that is infinite or no number made a finite one, wherever it is cut: `endless`)
                        let (other, want) = endless(&hat, (rows, cols), &xs);
                        x.write(0, &other)?;
                        y.fill_async(0x7F, dev.stream)?;
                        once()?;
                        let got = vals(&dev, &y, m * rows)?;
                        strange += made_finite(&want, |i, o| got[i * rows + o]);
                        // (nor is anything lost where a long sum is begun anew: `swings`)
                        let (swung, want) = swings(&hat, rows, cols, m);
                        x.write(0, &swung)?;
                        y.fill_async(0x7F, dev.stream)?;
                        once()?;
                        let got = vals(&dev, &y, m * rows)?;
                        let lost = want.iter().enumerate().filter(|(i, (o, v))| got[i * rows + o] != *v).count();
                        held += 1;
                        // (a fault put in by hand, the last row's first eight outputs in place of its last eight: the check must see it)
                        let (last, end) = (mine[(m - 1) * rows..][..8].to_vec(), mine.len() - 8);
                        mine[end..].copy_from_slice(&last);
                        let seen = apart(&mine, &theirs, rows) > APART;
                        let ok = again && placed == 0 && beside == 0 && strange == 0 && lost == 0 && seen && far[0].0 <= far[1].0 * 1.02 && off <= APART;
                        bad += usize::from(!ok);
                        println!(
                            " | {own:>9.1} us, x {:.2} {} errors {:.4e} and the library's {:.4e}, apart by {:.1e} at most, {} again, {moved} rows of other bits past a tile's edge and {placed} elsewhere, {beside} beside other rows, {strange} strange values wrong, {lost} of {m} swinging sums changed, a planted fault {}, leaning by {:+.1e} and the library's by {:+.1e}",
                            us / own,
                            if ok { "ok  " } else { "FAIL" },
                            far[0].0,
                            far[1].0,
                            off,
                            if again { "the same" } else { "OTHER BITS" },
                            if seen { "seen" } else { "NOT SEEN" },
                            far[0].1,
                            far[1].1
                        );
                        if let Some((own, sixty_fours, other, seen)) = head {
                            bad += usize::from(other > 0 || !seen);
                            println!(
                                "{:>63} | {own:>9.1} us as a head's, x {:.2} the library's in launches of 64 rows ({sixty_fours:.1}) {} {other} sums that do not round to those of the same cut in 16 bits; two of them exchanged: {}",
                                "",
                                sixty_fours / own,
                                if other == 0 && seen { "ok  " } else { "FAIL" },
                                if seen { "seen" } else { "NOT SEEN" }
                            );
                        }
                    }
                }
            }
            if let Some(k) = &mut many {
                for &b in bits.iter().filter(|b| (4..=6).contains(*b)) {
                    bad += usize::from(!ends(&dev, &lib, k, b, &mut r)?);
                }
            }
            if many.is_some() || kern.first.is_some() {
                let ok = bad == 0 && held > 0 && shorter > 0;
                println!(
                    "{} the product of many rows: {held} compared, {shorter} of them with two passes a row shorter, {bad} wrong",
                    if ok { "ok  " } else { "FAIL" }
                );
                for (less, (other, of)) in &borders {
                    println!("the bits of a row change with the number of rows from {less} to {}, where another of the engine's products begins: {other} of {of} rows there", less + 1);
                }
                if !ok {
                    return err("the product of many rows is wrong, or none was compared");
                }
            }
            return Ok(());
        }
        let list = |name: &str, default: &str| -> Result<Vec<usize>> {
            a.flag(name).unwrap_or(default).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let (bits, ms) = (list("bits", "4,5,6")?, list("m", "1,2,4,8")?);
        let cycle = a.num("mb", 1024usize)? << 20;
        let mut r = Rng(0xFEED_0000_0000_0001);
        let t = Timer::new()?;
        println!(
            "{:<15} {:>7} {:>7} {:>5} {:>3} | {:>9} {:>9} {:>9} | {:>9} {:>9} {:>6} | {:>9} {:>9} {:>6} | {:>6}  (*: the form the engine runs)",
            "matrix", "rows", "cols", "MB", "M", "loads us", "asks us", "split us", "mine us", "GB/s", "of 736", "lib us", "GB/s", "of 736", "x"
        );
        let pick = kern.pick;
        for (name, rows, cols) in asked(a.flag("shapes").unwrap_or("all")) {
            for &b in &bits {
                let tier = random_pack(b as u32, rows, cols, &mut r);
                let bytes = tier.data.len() + tier.blocks.len();
                // the copies the runs cycle through: enough bytes that a run reads memory, not the L2
                let copies = (cycle / bytes).clamp(1, 1024);
                let packs: Vec<Dev1> = (0..copies).map(|_| upload(&tier)).collect::<Result<_>>()?;
                for &m in &ms {
                    let xs: Vec<u16> = (0..m * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
                    let x = Buf::new(xs.len() * 2)?;
                    x.write(0, &xs)?;
                    let (y, y2) = (Buf::zeroed(m * rows * 2)?, Buf::zeroed(m * rows * 2)?);
                    let ws = Buf::zeroed(lib.linear_workspace(false, rows as i64, cols as i64, m as i64)?.max(16))?;
                    let done = Buf::zeroed(1 << 20)?;
                    let reps = (copies * 4).max(40);
                    // (None: the library's; else mine in a form)
                    let mut time = |mine: Option<Form>| -> Result<f64> {
                        kern.pick = mine;
                        let once = |i: usize| -> Result<()> {
                            let p = &packs[i % copies].pack;
                            // SAFETY: live device buffers of the sizes the products read and write.
                            unsafe {
                                if mine.is_some() {
                                    kern.gemv(dev.stream, p, x.ptr, y.ptr, m)
                                } else {
                                    lib.linear(p, x.ptr, m as i64, y2.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream)
                                }
                            }
                        };
                        for i in 0..copies.min(4) {
                            once(i)?;
                        }
                        dev.sync()?;
                        t.start(dev.stream)?;
                        for i in 0..reps {
                            once(i)?;
                        }
                        Ok(t.stop(dev.stream)? as f64 * 1e3 / reps as f64)
                    };
                    // (in turn, the least of three; a matrix that cannot be split has no third)
                    let forms = [Form::Loads, Form::Asks, Form::Split];
                    let layout = tier.tiers[0] >> 24;
                    let (mut us, mut us_lib) = ([f64::MAX; 3], f64::MAX);
                    for _ in 0..3 {
                        for (u, f) in us.iter_mut().zip(forms).take(if m <= 16 && splits(rows / 64, layout, dev.sms) { 3 } else { 2 }) {
                            *u = u.min(time(Some(f))?);
                        }
                        us_lib = us_lib.min(time(None)?);
                    }
                    kern.pick = pick;
                    // (over 16 rows, asking ahead stands for the tiles that do)
                    let runs = match m {
                        ..=16 => kern.form(rows / 64, cols, layout, m),
                        _ if matches!(kern.tiles(rows / 64, cols, layout, m), Tiles::Three | Tiles::Four) => Form::Loads,
                        _ => Form::Asks,
                    };
                    let us_mine = us[runs as usize];
                    let gbs = |us: f64| bytes as f64 / us / 1e3;
                    let cell = |f: Form| {
                        let u = us[f as usize];
                        format!("{:>8}{}", if u == f64::MAX { "-".into() } else { format!("{u:.1}") }, if f == runs { "*" } else { " " })
                    };
                    println!(
                        "{name:<15} {rows:>7} {cols:>7} {:>5.1} {m:>3} | {} {} {} | {us_mine:>9.1} {:>9.1} {:>5.0}% | {us_lib:>9.1} {:>9.1} {:>5.0}% | {:>5.2}x  (int{b})",
                        bytes as f64 / 1e6,
                        cell(forms[0]),
                        cell(forms[1]),
                        cell(forms[2]),
                        gbs(us_mine),
                        100.0 * gbs(us_mine) / 736.0,
                        gbs(us_lib),
                        100.0 * gbs(us_lib) / 736.0,
                        us_lib / us_mine
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A row's sum by an output's weights as the kernels make it, begun anew every `run` stages (kernels/dense_hopper.cu `set_aside`; 0: never). `held`: a sum of finite products ends at fp32's largest number, as tensor cores
        /// may have it, and is not infinite. `mended`: a rest that is no number gives way to a finite one, as there.
        fn sum(w: &[u16], x: &[u16], run: usize, held: bool, mended: bool) -> u16 {
            let (mut v, mut part) = (0f32, None);
            for (s, (w, x)) in w.chunks(64).zip(x.chunks(64)).enumerate() {
                if s > 0 && run > 0 && s % run == 0 {
                    v += part.unwrap_or(0.0);
                    let p = f32_of(bf16(v));
                    (v, part) = (if mended { (v - p).min(2f32.powi(126)) } else { v - p }, Some(p));
                }
                for (w, x) in w.iter().zip(x) {
                    let (was, by) = (v, f32_of(*w) * f32_of(*x));
                    v += by;
                    if held && was.is_finite() && by.is_finite() {
                        v = v.clamp(f32::MIN, f32::MAX);
                    }
                }
            }
            bf16(v + part.unwrap_or(0.0))
        }

        /// The rows of `endless` have the sums it says whether these are begun anew every 512 inputs, every 2,048 or never, and a cut that leaves no number behind an infinite sum is found by them.
        #[test]
        fn a_sum_without_end_stays_so_wherever_it_is_cut() {
            let (rows, cols, m, mut r) = (128, 3840, 20, Rng(0xFEED_0000_0000_0002));
            let hat: Vec<u16> = (0..rows * cols).map(|_| bf16((r.next() % 16) as f32 * 0.0125 - 0.1)).collect();
            let xs: Vec<u16> = (0..m * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
            let (xs, want) = endless(&hat, (rows, cols), &xs);
            let wrong = |run, held, mended| made_finite(&want, |i, o| sum(&hat[o * cols..][..cols], &xs[i * cols..][..cols], run, held, mended));
            for held in [false, true] {
                assert_eq!([0, 8, 32].map(|run| wrong(run, held, true)), [0; 3], "{held}");
                assert!(wrong(8, held, false) > 0 && wrong(32, held, false) > 0);
            }
            // (each kind is among them: infinite both ways, no number, and the sums past the range)
            let of = |k: Option<u16>| want.iter().filter(|w| w.2 == k).count();
            assert!([Some(0x7F80), Some(0xFF80), Some(0x7FC0)].into_iter().all(|k| of(k) > 64) && of(None) == m / 5 && of(Some(0)) == 0);
        }

        /// A lean of one part in a hundred thousand is seen beside the rounding of the products to 16 bits, and that rounding alone is none.
        #[test]
        fn a_lean_is_told_from_a_rounding() {
            let (rows, cols, m, mut r) = (512, 256, 64, Rng(0xFEED_0000_0000_0002));
            let hat: Vec<u16> = (0..rows * cols).map(|_| bf16(r.f(-0.1, 0.1))).collect();
            let xs: Vec<u16> = (0..m * cols).map(|_| bf16(r.f(-1.0, 1.0))).collect();
            let x: Vec<f64> = xs.iter().map(|&v| f32_of(v) as f64).collect();
            let sums = crate::logits::sums::sums(&hat, &x, cols);
            let of = |by: f64| -> Vec<u16> { (0..m * rows).map(|k| crate::logits::sums::round(sums[k % rows * m + k / rows] * by)).collect() };
            let [once, less] = far_off(&hat, (rows, cols), &xs, [&of(1.0), &of(1.0 - 1e-5)], m);
            assert_eq!(once.1, 0.0);
            assert!((-1.5e-5..-0.5e-5).contains(&less.1), "{:e}", less.1);
            assert!((1e-3..3e-3).contains(&once.0) && (less.0 / once.0 - 1.0).abs() < 0.01, "{:e} and {:e}", once.0, less.0);
        }
    }
}
