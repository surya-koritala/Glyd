//! The experts of a pass of many rows on Hopper (kernels/experts_hopper.cu): both products of a layer's experts, with a gate or without one, their second matrix by rows (`moe_rows`) or in a block layout, as dense
//! products by wgmma, one block a processor over the pairs sorted by expert, at four, five and six bits, in the lossless 12-bit layout and as an FP4 or FP8 release has them (`glyd_gpu::pack`'s FP4 layouts, src/f8.rs),
//! where the weights are the release's to the bit. The step products give a block to an (expert, output rows) pair and reload its weights for every 64 pairs or fewer; the sparse second
//! product gives a block to a pair. For a prompt's rows both were clearly the slower on an H100, and so was the experts' one launch (`experts_core`).
//!
//! The bits are not the step products': wgmma adds a pair's terms in an order of its own. They are a pair's own, though: nothing of K is cut by how many pairs there are, and a pair's place in its tile is a column
//! of the product, so a row has the same bits alone and beside a thousand others. A pass of a few rows keeps the step products, so a row's bits go by which of the two its pass took. `--exact-replies` keeps the step
//! products for every row.
//!
//! What it leaves behind is what the other route leaves: the first product's rows in the plan's order (bf16), the activation applied where the product applies it, and each pair's weighted sums at its own place
//! (fp32), which `RowsKern::sum` or `MoeLayer::rows_sum` adds up.

use crate::dev::{ArgsOf, Buf, ByArgs, Dev};
use crate::f8::F8Mat;
use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;
use crate::moe_rows::RowStack;
use glyd_gpu::pack::{FP4R_TAG, FP4_TAG, INT4_TAG, INT5_TAG, INT6_TAG};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

/// The pairs of a tile (kernels/experts_hopper.cu: TILE).
const TILE: usize = 64;
/// The layouts a matrix may be in, by a number of its own: the bits of its weights' codes, and for an FP4 release's two layouts (`FP4_TAG`, `FP4R_TAG`) 14 and 15 (8: src/f8.rs's).
const LAYOUTS: [usize; 7] = [4, 5, 6, FP4, FP4R, TWELVE, FP8];
const FP4: usize = 14;
const FP4R: usize = 15;
const TWELVE: usize = 12;
const FP8: usize = 8;
/// A block's threads and its shared memory by a matrix's layout (`at`; kernels/experts_hopper.cu: Block, Down and Block8; `the_blocks_are_the_kernels` holds them to the source): a first product with no activation in
/// it, one with the gate's, a second product by a matrix in rows, and one by a matrix in a block layout.
const UP: ([u32; 7], [u32; 7]) = ([512, 512, 512, 512, 512, 512, 384], [162_896, 152_640, 164_928, 162_896, 162_896, 209_968, 226_624]);
const GATED: (u32, [u32; 7]) = (384, [150_608, 140_352, 156_736, 150_608, 150_608, 213_040, 210_240]);
const DOWN: (u32, [u32; 3]) = (384, [113_760, 106_576, 116_816]);
const SUMS: (u32, [u32; 7]) = (384, [138_320, 128_064, 144_448, 138_320, 138_320, 200_752, 197_952]);

/// Where the kernels and the blocks of a layout are among `LAYOUTS`.
fn at(bits: usize) -> usize {
    LAYOUTS.iter().position(|&b| b == bits).unwrap_or(0)
}

/// The kernels.
pub struct ExpertsHopper {
    tiles: crate::kt::experts_tiles,
    // (4, 5 and 6 bits, and FP4's two layouts)
    up: [ByArgs<ArgsOf<crate::kt::experts_up_hopper4>>; 5],
    gated: [ByArgs<ArgsOf<crate::kt::experts_gated_hopper4>>; 5],
    down: [ByArgs<ArgsOf<crate::kt::experts_down_hopper4>>; 3],
    sums: [ByArgs<ArgsOf<crate::kt::experts_sums_hopper4>>; 5],
    up12: crate::kt::experts_up_hopper12,
    gated12: crate::kt::experts_gated_hopper12,
    sums12: crate::kt::experts_sums_hopper12,
    up8: crate::kt::experts_up_hopper_fp8,
    gated8: crate::kt::experts_gated_hopper_fp8,
    sums8: crate::kt::experts_sums_hopper_fp8,
    sms: u32,
}

/// A check's choice for the process (`force`): 0 the rule's, 1 never, 2 wherever they can run.
static FORCE: AtomicI32 = AtomicI32::new(0);
/// The layers' calls that took them (`taken`).
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// How a check has the experts computed, whatever the rows: None the rule's choice, Some(false) never by these kernels, Some(true) wherever they can run.
pub fn force(on: Option<bool>) {
    FORCE.store(on.map_or(0, |o| 1 + o as i32), Ordering::Relaxed);
}

/// The layers' calls that took these kernels so far (a graph's once, when it is captured): a check's proof of what ran.
pub fn taken() -> u64 {
    TAKEN.load(Ordering::Relaxed)
}

/// What a layer's experts were given in a pass (`record`): `t` rows [t, hidden] bf16, their choices [t, k] and weights.
pub struct Given {
    pub t: usize,
    pub x: Vec<u16>,
    pub ids: Vec<i64>,
    pub wts: Vec<f32>,
}

thread_local!(static GIVEN: std::cell::RefCell<Option<Vec<Given>>> = const { std::cell::RefCell::new(None) });

/// (a check's) What the layers' experts are given on this thread, kept from here on or no more.
pub fn record(on: bool) {
    GIVEN.with(|g| *g.borrow_mut() = on.then(Vec::new));
}

/// What was kept so far, a call each, taken out.
pub fn recorded() -> Vec<Given> {
    GIVEN.with(|g| g.borrow_mut().as_mut().map(std::mem::take)).unwrap_or_default()
}

/// Whether a check has the calls kept.
pub(crate) fn recording() -> bool {
    GIVEN.with(|g| g.borrow().is_some())
}

/// A call kept, where a check asked for it.
pub(crate) fn keep(given: Given) {
    GIVEN.with(|g| {
        if let Some(v) = g.borrow_mut().as_mut() {
            v.push(given);
        }
    });
}

/// The processors of a whole Hopper GPU: an H100 PCIe's, the smallest one.
const WHOLE: i64 = 114;

/// The rows of a pass from which a GPU of this code (`fold::gpu_code`) and so many processors takes these kernels; None: never. A whole Hopper GPU: measured on an H100 PCIe, at 4, 5 and 6 bits; not measured on an
/// H200 or a GH200, which take the same kernels; a slice of one, not measured either, keeps the products it had. 128 experts of 2688 by 1856 without a gate, 6 a row, are the faster by them from 256 rows on, about
/// even at 128 and the slower below; experts with a gate, 256 of 2048 by 512, 8 a row, are the faster than the step products from 64 rows and than their one launch (`experts_core`) from about 256. One count for
/// both shapes and a constant, not worked out from a GPU's processors, of which one number was measured; a step of replies alone keeps the bits it has.
pub(crate) fn rows_of(code: i64, sms: i64) -> Option<usize> {
    (crate::fold::generation(code) == crate::fold::HOPPER && sms >= WHOLE).then_some(256)
}

/// The rows from which a layer with a matrix in the lossless 12-bit layout takes them, more than `rows_of` says of the others: three layers of 16 experts, 4 a row, were as fast by the step products at 300 rows and slower by
/// them at 1,200 (H100 PCIe, 2026-12-25); by a straight line between the two counts the last of the three gains from some 460 rows on. Not measured with more experts, whose pairs are fewer each.
pub(crate) const TWELVE_FROM: usize = 512;

/// Whether a check asks for these kernels, whatever the pass is for: `force`, or a development build's GLYD_ENGINE_EXPERTS_HOPPER with a count of rows.
fn asked() -> bool {
    FORCE.load(Ordering::Relaxed) == 2 || crate::tune!("GLYD_ENGINE_EXPERTS_HOPPER").is_some_and(|v| v != "0")
}

/// Whether a pass of `t` rows takes the products made for many rows on Hopper, by the rows from which its GPU does (`rows_of`): `may`, whether the pass may give a row other bits by how many rows come beside it
/// (`MoeScratch::may_tile`; an embedding's may not, whatever the setting for replies), or a check asks for them (`asked`); and never where replies are to be exact.
pub(crate) fn takes(from: Option<usize>, t: usize, may: bool, asked: bool, exact: bool) -> bool {
    from.is_some_and(|from| t >= from) && (may || asked) && !exact
}

/// `takes` of a pass of `t` rows on this GPU.
pub(crate) fn many(t: usize, may: bool) -> Result<bool> {
    let from = match FORCE.load(Ordering::Relaxed) {
        1 => None,
        2 => Some(1),
        // (a development build's GLYD_ENGINE_EXPERTS_HOPPER: from so many rows on, 0 never)
        _ => match crate::tune!("GLYD_ENGINE_EXPERTS_HOPPER").and_then(|v| v.parse::<usize>().ok()) {
            Some(n) => Some(n).filter(|&n| n > 0),
            None => rows_of(crate::fold::this_gpu()?, crate::fold::sm_count()?),
        },
    };
    Ok(takes(from, t, may, asked(), crate::dynamic::exact()) && crate::fold::hopper_gpu()?)
}

/// A layer's first matrix: in a block layout, or an FP8 release's.
#[derive(Clone, Copy)]
pub enum First<'a> {
    Block(&'a Pack),
    Fp8(&'a F8Mat),
}

/// A layer's second matrix: by rows, in a block layout, or an FP8 release's.
#[derive(Clone, Copy)]
pub enum Second<'a> {
    Rows(&'a RowStack),
    Block(&'a Pack),
    Fp8(&'a F8Mat),
}

/// What a layer's products are to these kernels: the bits a weight of each matrix takes, the first one's outputs (the gate's and the up's, where there is a gate) and the activation it applies (0: none; 1: SiLU, 2:
/// GELU by tanh, each times the up's), the second's columns, and its outputs, which are the first one's columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    up_bits: usize,
    down_bits: usize,
    experts: usize,
    outputs: usize,
    act: i64,
    inter: usize,
    hidden: usize,
}

impl Shape {
    /// The rows from which a layer of this layout takes the kernels where they take any (`many`).
    fn rows_from(&self) -> usize {
        if [self.up_bits, self.down_bits].contains(&TWELVE) {
            TWELVE_FROM
        } else {
            0
        }
    }

    /// The values the first product writes a pair.
    fn row(&self) -> usize {
        if self.act == 0 {
            self.outputs
        } else {
            self.outputs / 2
        }
    }
}

/// The layouts these kernels are used for: a layout taken out of this list keeps the products it had. (A development build's GLYD_ENGINE_EXPERTS_HOPPER_LAYOUTS: these alone, by their numbers in `LAYOUTS`.)
const USED: &[usize] = &[4, 5, 6, TWELVE, FP4, FP4R, FP8];

fn used(layout: usize) -> bool {
    match crate::tune!("GLYD_ENGINE_EXPERTS_HOPPER_LAYOUTS") {
        Some(v) => v.split(',').any(|l| l.trim().parse() == Ok(layout)),
        None => USED.contains(&layout),
    }
}

/// The bits of a weight in a block layout these kernels read, 12 the lossless layout's (its arrays at addresses a copy of 16 bytes may start from).
fn block_bits(p: &Pack) -> Option<usize> {
    let tiers = match p.words {
        Words::Tiered { tiers, .. } => tiers,
        Words::Twelve { exc, exc_base, .. } => return [p.data, exc, exc_base].iter().all(|a| a.is_multiple_of(16)).then_some(12),
    };
    match tiers[0] >> 24 {
        INT4_TAG => Some(4),
        INT5_TAG => Some(5),
        INT6_TAG => Some(6),
        FP4_TAG => Some(FP4),
        FP4R_TAG => Some(FP4R),
        _ => None,
    }
}

/// The rows, the columns and the layout of a stack in the FP8 format, where these kernels read it: whole, on this GPU, in layout H.
fn fp8_dims(m: &F8Mat) -> Option<(i64, i64, usize)> {
    let [core, heads, var, scale] = m.held()?;
    let read = [core, heads, var].iter().all(|a| a.is_multiple_of(16)) && scale.is_multiple_of(4) && m.n.is_multiple_of(128) && m.k.is_multiple_of(128);
    read.then_some((m.n as i64, m.k as i64, FP8))
}

/// The shape of a layer's stacks where these kernels take them (whole experts end to end): the first matrix's rows and columns in runs of 64, the second's columns in runs of 64 and its outputs too, or in runs of 128
/// by rows, whose four scales are fetched at once.
pub fn shape(up: First, down: Second, experts: usize, act: i64) -> Option<Shape> {
    let (inter, hidden, down_bits, run) = match down {
        Second::Rows(d) => (d.rows, d.cols, (4..=6).contains(&d.bits).then_some(d.bits as usize)?, 128),
        Second::Block(d) => (usize::try_from(d.cols).ok()?, usize::try_from(d.rows).ok()?.checked_div(experts)?, block_bits(d)?, 64),
        Second::Fp8(d) => (d.k, d.n.checked_div(experts)?, fp8_dims(d)?.2, 128),
    };
    let whole = match down {
        Second::Rows(d) => (d.experts, d.slots) == (experts, experts),
        Second::Block(d) => d.rows == (experts * hidden) as i64,
        Second::Fp8(d) => d.n == experts * hidden,
    };
    let (up_rows, up_cols, up_bits) = match up {
        First::Block(p) => (p.rows, p.cols, block_bits(p)?),
        First::Fp8(m) => fp8_dims(m)?,
    };
    let outputs = usize::try_from(up_rows).ok()?.checked_div(experts)?;
    // (an expert's first matrix in the FP8 format is whole blocks of 128 of its scales)
    let whole = whole && (up_bits != FP8 || outputs.is_multiple_of(128));
    let fits = whole
        && used(up_bits)
        && used(down_bits)
        && inter > 0
        && inter.is_multiple_of(64)
        && hidden > 0
        && hidden.is_multiple_of(run)
        && (up_rows, up_cols) == ((experts * outputs) as i64, hidden as i64)
        && if act == 0 { outputs == inter || outputs == 2 * inter } else { matches!(act, 1 | 2) && outputs == 2 * inter };
    fits.then_some(Shape { up_bits, down_bits, experts, outputs, act, inter, hidden })
}

/// The most tiles of `pairs` pairs over `experts` experts: one more an expert than whole ones.
fn most_tiles(experts: usize, pairs: usize) -> usize {
    pairs / TILE + experts.min(pairs)
}

/// The bytes of the tiles' records for calls of up to `pairs` pairs (`run`).
pub fn tile_bytes(experts: usize, pairs: usize) -> usize {
    (1 + most_tiles(experts, pairs)) * 16
}

/// The arrays of a matrix in the 12-bit layout beside its codes: the exceptions, their steps' bounds, and the high bytes' base in each byte.
fn lossless(p: &Pack) -> Result<(u64, u64, u32)> {
    match (crate::fold::unpacker(p)?, p.words) {
        (crate::fold::Unpacker::Twelve { hb4, .. }, Words::Twelve { exc, exc_base, .. }) => Ok((exc, exc_base, hb4)),
        _ => err("the experts on Hopper: a matrix is not in the 12-bit layout"),
    }
}

/// An FP8 stack's arrays (`F8Mat::held`).
fn held(m: &F8Mat) -> Result<[u64; 4]> {
    m.held().map_or_else(|| err("the experts on Hopper: an FP8 stack that is not whole on this GPU in layout H"), Ok)
}

/// A layer's call: `t` rows of `k` choices; device addresses.
pub struct Call<'a> {
    pub up: First<'a>,
    pub down: Second<'a>,
    pub shape: Shape,
    pub t: usize,
    pub k: usize,
    /// int32 [2 + 2 experts + pairs]: `Lib::moe_way`'s plan
    pub plan: u64,
    pub tiles: &'a Buf,
    /// bf16, the first product's rows, the pairs in the plan's order
    pub a: &'a Buf,
}

impl ExpertsHopper {
    /// The kernels in the device's module.
    pub fn load(dev: &Dev) -> Result<ExpertsHopper> {
        use crate::kt;
        let k = ExpertsHopper {
            tiles: dev.typed()?,
            up: [
                dev.by_args::<kt::experts_up_hopper4>()?,
                dev.by_args::<kt::experts_up_hopper5>()?,
                dev.by_args::<kt::experts_up_hopper6>()?,
                dev.by_args::<kt::experts_up_hopper_fp4>()?,
                dev.by_args::<kt::experts_up_hopper_fp4r>()?,
            ],
            gated: [
                dev.by_args::<kt::experts_gated_hopper4>()?,
                dev.by_args::<kt::experts_gated_hopper5>()?,
                dev.by_args::<kt::experts_gated_hopper6>()?,
                dev.by_args::<kt::experts_gated_hopper_fp4>()?,
                dev.by_args::<kt::experts_gated_hopper_fp4r>()?,
            ],
            down: [dev.by_args::<kt::experts_down_hopper4>()?, dev.by_args::<kt::experts_down_hopper5>()?, dev.by_args::<kt::experts_down_hopper6>()?],
            sums: [
                dev.by_args::<kt::experts_sums_hopper4>()?,
                dev.by_args::<kt::experts_sums_hopper5>()?,
                dev.by_args::<kt::experts_sums_hopper6>()?,
                dev.by_args::<kt::experts_sums_hopper_fp4>()?,
                dev.by_args::<kt::experts_sums_hopper_fp4r>()?,
            ],
            up12: dev.typed()?,
            gated12: dev.typed()?,
            sums12: dev.typed()?,
            up8: dev.typed()?,
            gated8: dev.typed()?,
            sums8: dev.typed()?,
            sms: dev.sms.max(1) as u32,
        };
        // (their shared memory is more than other GPUs' blocks have, where they are not launched)
        if crate::fold::hopper_gpu()? {
            k.up.iter().zip(UP.1).try_for_each(|(k, most)| k.allow_smem(most))?;
            k.gated.iter().zip(GATED.1).try_for_each(|(k, most)| k.allow_smem(most))?;
            k.down.iter().zip(DOWN.1).try_for_each(|(k, most)| k.allow_smem(most))?;
            k.sums.iter().zip(SUMS.1).try_for_each(|(k, most)| k.allow_smem(most))?;
            k.up12.allow_smem(UP.1[at(TWELVE)])?;
            k.gated12.allow_smem(GATED.1[at(TWELVE)])?;
            k.sums12.allow_smem(SUMS.1[at(TWELVE)])?;
            k.up8.allow_smem(UP.1[at(FP8)])?;
            k.gated8.allow_smem(GATED.1[at(FP8)])?;
            k.sums8.allow_smem(SUMS.1[at(FP8)])?;
        }
        Ok(k)
    }

    /// The shape of a call of `t` rows that these kernels take (`many`; `may`: its pass's word), where the layer's stacks have one and so many rows are worth it in their layout (whatever a check asks for: from any).
    pub fn choice(&self, up: First, down: Second, experts: usize, act: i64, t: usize, may: bool) -> Result<Option<Shape>> {
        let shape = if many(t, may)? { shape(up, down, experts, act) } else { None };
        Ok(shape.filter(|s| t >= s.rows_from() || asked()))
    }

    /// Refuses a call whose buffers do not hold what the kernels read and write.
    fn fits(c: &Call) -> Result<()> {
        let (s, pairs) = (&c.shape, c.t * c.k);
        let want = [(c.tiles.bytes, tile_bytes(s.experts, pairs), "the tiles"), (c.a.bytes, pairs * s.row() * 2, "the first product's rows")];
        if let Some((have, need, what)) = want.iter().find(|(have, need, _)| have < need) {
            return err(format!("{pairs} pairs of {} experts: {what} take {need} bytes, where {have} are given", s.experts));
        }
        // (a unit's number is an int)
        let units = most_tiles(s.experts, pairs) * s.outputs.max(s.hidden).div_ceil(64);
        if units > i32::MAX as usize - UNITS_SPARE {
            return err(format!("{pairs} pairs of {} experts are {units} units of work", s.experts));
        }
        Ok(())
    }

    /// The first product queued on `s`, its plan's tiles before it: x bf16 [t, hidden] into `a`, the activation applied where the shape has one.
    ///
    /// # Safety
    /// Live device buffers of the sizes `Call` says, the plan made of ids below the experts; the stream is the one the layer's other calls are on.
    pub unsafe fn up(&self, s: Stream, c: &Call, x: u64) -> Result<()> {
        ExpertsHopper::fits(c)?;
        if !x.is_multiple_of(16) || !c.a.ptr.is_multiple_of(16) {
            return err("the experts on Hopper: a matrix's rows are not 16-byte aligned");
        }
        launch!(self.tiles, [1, 1, 1], [1024, 1, 1], s; c.plan, c.shape.experts as i32, c.tiles.ptr)?;
        TAKEN.fetch_add(1, Ordering::Relaxed);
        self.rows(s, c, (c.up, c.shape.up_bits), (c.shape.outputs, c.shape.hidden), (c.shape.act, c.k), x, c.a.ptr)
    }

    /// The second product of experts whose pairs' rows are normed before they are weighed, queued on `s` over the tiles `up` made: `rows` (bf16 [pairs, inter] in the plan's order), the activation applied, into `out`
    /// (bf16 [pairs, hidden], in the plan's order too), each a sum as it is.
    ///
    /// # Safety
    /// As `up`, which ran before it for the same call.
    pub unsafe fn own(&self, s: Stream, c: &Call, rows: &Buf, out: &Buf) -> Result<()> {
        ExpertsHopper::fits(c)?;
        let (sh, pairs) = (&c.shape, c.t * c.k);
        if rows.bytes < pairs * sh.inter * 2 || out.bytes < pairs * sh.hidden * 2 || [rows.ptr, out.ptr].iter().any(|p| !p.is_multiple_of(16)) {
            return err(format!(
                "the experts on Hopper, {pairs} pairs: rows of {} and {} bytes, 16-byte aligned, for {} and {} values a pair",
                rows.bytes, out.bytes, sh.inter, sh.hidden
            ));
        }
        let m = match c.down {
            Second::Block(p) => First::Block(p),
            Second::Fp8(m) => First::Fp8(m),
            Second::Rows(_) => return err("the experts on Hopper: the pairs' own rows of a second matrix by rows"),
        };
        self.rows(s, c, (m, sh.down_bits), (sh.hidden, sh.inter), (0, 0), rows.ptr, out.ptr)
    }

    /// The products by a matrix `m` [experts o, h] of its layout, each pair's row of x (its place among the choices over `k`; k = 0: its own) by its expert's, into y in the plan's order, the activation `act` in them.
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows(&self, s: Stream, c: &Call, (m, bits): (First, usize), (o, h): (usize, usize), (act, k): (i64, usize), x: u64, y: u64) -> Result<()> {
        let (i, e, o, h, k, act) = (at(bits), c.shape.experts as i32, o as i64, h as i64, k as i32, act as i32);
        let (plan, tiles, blocks) = (c.plan, c.tiles.ptr, [self.sms, 1, 1]);
        let (up, gated) = (([UP.0[i], 1, 1], UP.1[i]), ([GATED.0, 1, 1], GATED.1[i]));
        let p = match m {
            First::Fp8(f) => {
                let [core, heads, var, scale] = held(f)?;
                return if act == 0 {
                    launch!(self.up8, blocks, up.0, smem up.1, s; core, heads, var, scale, o, h, plan, tiles, e, k, x, y)
                } else {
                    launch!(self.gated8, blocks, gated.0, smem gated.1, s; core, heads, var, scale, o, h, plan, tiles, e, k, act, x, y)
                };
            }
            First::Block(p) => p,
        };
        match p.words {
            Words::Twelve { .. } => {
                let (exc, bounds, hb4) = lossless(p)?;
                if act == 0 {
                    launch!(self.up12, blocks, up.0, smem up.1, s; p.data, exc, bounds, hb4, o, h, plan, tiles, e, k, x, y)
                } else {
                    launch!(self.gated12, blocks, gated.0, smem gated.1, s; p.data, exc, bounds, hb4, o, h, plan, tiles, e, k, act, x, y)
                }
            }
            Words::Tiered { blocks: scales, .. } => {
                if !p.data.is_multiple_of(16) || !scales.is_multiple_of(16) {
                    return err("the experts on Hopper: a matrix is not 16-byte aligned");
                }
                if act == 0 {
                    launch!(self.up[i], blocks, up.0, smem up.1, s; p.data, scales, o, h, plan, tiles, e, k, x, y)
                } else {
                    launch!(self.gated[i], blocks, gated.0, smem gated.1, s; p.data, scales, o, h, plan, tiles, e, k, act, x, y)
                }
            }
        }
    }

    /// The second product queued on `s`, over the tiles `up` made: `rows` (bf16 [pairs, inter] in the plan's order), the activation applied, into `out` (fp32 [pairs, hidden], a pair at its place among the rows'
    /// choices): a matrix by rows leaves the pairs' sums, any other their sums times the pairs' weights `wts` (fp32 [pairs] by their places).
    ///
    /// # Safety
    /// As `up`, which ran before it for the same call.
    pub unsafe fn down(&self, s: Stream, c: &Call, rows: &Buf, wts: u64, out: &Buf) -> Result<()> {
        ExpertsHopper::fits(c)?;
        let (sh, pairs) = (&c.shape, c.t * c.k);
        let want = [(rows.bytes, pairs * sh.inter * 2, "the activation's rows"), (out.bytes, pairs * sh.hidden * 4, "the pairs' sums")];
        if let Some((have, need, what)) = want.iter().find(|(have, need, _)| have < need) {
            return err(format!("the experts on Hopper, {pairs} pairs: {what} take {need} bytes, where {have} are given"));
        }
        if [rows.ptr, out.ptr].iter().any(|p| !p.is_multiple_of(16)) || !wts.is_multiple_of(4) {
            return err("the experts on Hopper: a matrix's rows, their weights or their sums are not aligned");
        }
        let (i, e, h, n) = (at(sh.down_bits), sh.experts as i32, sh.hidden as i64, sh.inter as i64);
        let (plan, tiles, y, blocks, block, smem) = (c.plan, c.tiles.ptr, out.ptr, [self.sms, 1, 1], [SUMS.0, 1, 1], SUMS.1[i]);
        // (a check's planted fault, GLYD_ENGINE_EXPERTS_HOPPER_PLANT=1 in a development build: a call of many pairs leaves the last activations out, or takes each pair the next one's)
        let plant = crate::tune!("GLYD_ENGINE_EXPERTS_HOPPER_PLANT").as_deref() == Some("1") && pairs > TILE;
        let from = rows.ptr + if plant { sh.inter as u64 * 2 } else { 0 };
        let p = match c.down {
            Second::Rows(d) => {
                let [data, scales] = d.buffers();
                if !data.is_multiple_of(16) || !scales.is_multiple_of(8) {
                    return err("the experts on Hopper: a matrix by rows is not aligned");
                }
                let columns = sh.inter - if plant { 64 } else { 0 };
                return launch!(self.down[i], blocks, [DOWN.0, 1, 1], smem DOWN.1[i], s;
                    data, scales, d.data_stride as i64, d.scale_stride as i64, columns as i32, sh.hidden as i32, plan, tiles, e, rows.ptr, y);
            }
            Second::Fp8(m) => {
                let [core, heads, var, scale] = held(m)?;
                return launch!(self.sums8, blocks, block, smem smem, s; core, heads, var, scale, h, n, plan, tiles, e, from, wts, y);
            }
            Second::Block(p) => p,
        };
        match p.words {
            Words::Twelve { .. } => {
                let (exc, bounds, hb4) = lossless(p)?;
                launch!(self.sums12, blocks, block, smem smem, s; p.data, exc, bounds, hb4, h, n, plan, tiles, e, from, wts, y)
            }
            Words::Tiered { blocks: scales, .. } => {
                if !p.data.is_multiple_of(16) || !scales.is_multiple_of(16) {
                    return err("the experts on Hopper: a matrix is not 16-byte aligned");
                }
                launch!(self.sums[i], blocks, block, smem smem, s; p.data, scales, h, n, plan, tiles, e, from, wts, y)
            }
        }
    }
}

/// What a block adds to its last unit's number: at most the blocks of a GPU.
const UNITS_SPARE: usize = 4096;

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = include_str!("../kernels/experts_hopper.cu");

    /// The blocks' threads and shared memory here are what the kernels' source works out: a stage's bytes, how many stages, the room to turn the sums in, two barriers a stage and the start's alignment.
    #[test]
    fn the_blocks_are_the_kernels() {
        assert!(
            SRC.contains("FETCH = 4, TILE = 64;")
                && SRC.contains("template <int BITS, int KIND, int W = KIND == ROWS ? 3 : 2, int H = W == 2 ? 2 : 1> struct Block {")
                && SRC.contains("LOSSLESS = BITS == 12, MX = BITS == FP4 || BITS == FP4R;")
                && SRC.contains("constexpr int FP4 = 14, FP4R = 15;")
                && SRC.contains("CODE = MX ? 4 : BITS, SCALES = BITS == FP4 ? 128 : BITS == FP4R ? 32 : 256, BASES = BITS == FP4R ? 64 : 0;")
                && SRC.contains("WG = W, HALVES = H, STAGES = LOSSLESS ? 3 : 4 + (CODE == 4), STEP = 128 * CODE")
                && SRC.contains("EXC = 512, BYTES = 4 * STEP + (LOSSLESS ? EXC + 64 : 2 * 128),")
                && SRC.contains("SCRATCH = LOSSLESS ? 4 * WG * 1024 : 0;")
                && SRC.contains("SHARED = 1024 + STAGES * SLOT + WG * TURN + 16 * STAGES + SCRATCH;")
                && SRC.contains("BLOCKS = 2 * HALVES * WG, UNIT = GATED ? HALVES * WG : BLOCKS;")
                && SRC.contains("SLOT = PAIRS + (BLOCKS * BYTES + 1023) / 1024 * 1024, TURN = KIND == SUMS ? 4 * 512 : TILE * 64 * 2 * (GATED ? 1 : 2)")
                && SRC.contains("WG = 2, STAGES = BITS == 4 ? 6 : 5, RUNS = 4 * WG")
                && SRC.contains("(SCALE + 64 * 2 * RUNS + 1023) / 1024 * 1024, TURN = 1024;")
        );
        // (an FP8 release's: a stage a patch of 128 columns, its literals at most half a byte each and where a copy may start, its head and its scale)
        assert!(
            SRC.contains("WG = 2, HALVES = 1, STAGES = 4, BLOCKS = 2 * WG, UNIT = GATED ? WG : BLOCKS, COLS = 128;")
                && SRC.contains("LITS = glib::f8c::HCORE, HEADS = LITS + (glib::f8c::HMAXE / 2 + 32), SCALE = HEADS + 32, BYTES = SCALE + 16;")
                && SRC.contains("PAIRS = TILE * 2 * COLS, SLOT = PAIRS + (BLOCKS * BYTES + 1023) / 1024 * 1024")
                && SRC.contains("ROWS_OF = 4 * TILE;")
                && SRC.contains("THREADS = Regs<WG>::THREADS, SHARED = 1024 + STAGES * SLOT + WG * TURN + 16 * STAGES + ROWS_OF;")
        );
        let whole = |b: usize| b.div_ceil(1024) * 1024;
        for (i, bits) in [4usize, 5, 6].into_iter().enumerate() {
            let stages = if bits == 4 { 5 } else { 4 };
            let slot = TILE * 128 + whole(6 * (4 * 128 * bits + 256));
            assert_eq!(UP.1[i] as usize, 1024 + stages * slot + 3 * TILE * 256 + 16 * stages, "the first product at {bits} bits");
            let slot = TILE * 128 + whole(8 * (4 * 128 * bits + 256));
            assert_eq!(GATED.1[i] as usize, 1024 + stages * slot + 2 * TILE * 128 + 16 * stages, "the first product with a gate at {bits} bits");
            assert_eq!(SUMS.1[i] as usize, 1024 + stages * slot + 2 * 2048 + 16 * stages, "the second by blocks at {bits} bits");
            let slot = whole(TILE * 128 + 64 * (16 * 8 + 4 * (bits - 4) * 8 + 16));
            assert_eq!(DOWN.1[i] as usize, 1024 + (stages + 1) * slot + 8 * 1024 + 16 * (stages + 1), "the second at {bits} bits");
        }
        // (an FP4 release's: the 4-bit form's room, whose scales take no more of it)
        for l in [FP4, FP4R] {
            assert_eq!((UP.1[at(l)], GATED.1[at(l)], SUMS.1[at(l)]), (UP.1[0], GATED.1[0], SUMS.1[0]), "layout {l}");
        }
        // (the 12-bit layout: three stages, a run's exceptions and their bounds where the others have two scales, a warp's scratch of 1 KB)
        let slot = |runs: usize| TILE * 128 + whole(runs * (4 * 1536 + 512 + 64));
        let i = at(TWELVE);
        assert_eq!(UP.1[i] as usize, 1024 + 3 * slot(6) + 3 * TILE * 256 + 48 + 12 * 1024, "the first product at 12 bits");
        assert_eq!(GATED.1[i] as usize, 1024 + 3 * slot(8) + 2 * TILE * 128 + 48 + 8 * 1024, "the first product with a gate at 12 bits");
        assert_eq!(SUMS.1[i] as usize, 1024 + 3 * slot(8) + 2 * 2048 + 48 + 8 * 1024, "the second at 12 bits");
        let (i, slot) = (at(FP8), TILE * 256 + whole(4 * (7168 + 512 + 32 + 32 + 16)));
        assert_eq!(UP.1[i] as usize, 1024 + 4 * slot + 2 * TILE * 256 + 64 + 256, "the first product in FP8");
        assert_eq!(GATED.1[i] as usize, 1024 + 4 * slot + 2 * TILE * 128 + 64 + 256, "the first product with a gate in FP8");
        assert_eq!(SUMS.1[i] as usize, 1024 + 4 * slot + 2 * 2048 + 64 + 256, "the second in FP8");
        let named = |l: usize| match l {
            FP4 => "_fp4".to_string(),
            FP4R => "_fp4r".to_string(),
            FP8 => "_fp8".to_string(),
            bits => bits.to_string(),
        };
        for (i, l) in LAYOUTS.into_iter().enumerate() {
            assert_eq!(at(l), i);
            for (threads, name) in [(UP.0[i], "experts_up_hopper"), (GATED.0, "experts_gated_hopper"), (SUMS.0, "experts_sums_hopper")] {
                let name = format!("{name}{}", named(l));
                assert!(SRC.contains(&format!("extern \"C\" __global__ void __launch_bounds__({threads}, 1) {name}(")), "{name}");
            }
        }
        for bits in [4, 5, 6] {
            assert!(SRC.contains(&format!("extern \"C\" __global__ void __launch_bounds__({}, 1) experts_down_hopper{bits}(", DOWN.0)), "{bits} bits by rows");
        }
        // (a Hopper block may take 227 KiB)
        assert!(UP.1.iter().chain(&GATED.1).chain(&DOWN.1).chain(&SUMS.1).all(|&b| b <= 232_448));
    }

    /// The layouts a layer's stacks may be in: the lossless one taken for either matrix, its arrays where a copy may start; a pack of another layout keeps the products it had.
    #[test]
    fn the_lossless_layout_is_taken() {
        let twelve =
            |exc: u64, rows: i64, cols: i64| Pack { data: 4096, words: Words::Twelve { exc, exc_base: 8192, sym: [0x3a3a_3a3a, 0, 0, 0] }, rows, cols };
        let tiered =
            |tag: u32, rows: i64, cols: i64| Pack { data: 4096, words: Words::Tiered { blocks: 8192, block_base: 0, tiers: [tag << 24, 0, 0] }, rows, cols };
        let (experts, inter, hidden) = (4usize, 768i64, 2048i64);
        let (up, down) = (twelve(16, 4 * 2 * inter, hidden), twelve(16, 4 * hidden, inter));
        let s = shape(First::Block(&up), Second::Block(&down), experts, 1).expect("a gated layer in the 12-bit layout");
        assert_eq!((s.up_bits, s.down_bits, s.outputs, s.inter, s.hidden, s.row()), (12, 12, 1536, 768, 2048, 768));
        assert_eq!(lossless(&up).unwrap(), (16, 8192, 0x3a3a_3a3a));
        assert!(lossless(&tiered(INT4_TAG, 64, 64)).is_err());
        // (a level of its own for each matrix)
        let four = tiered(INT4_TAG, 4 * hidden, inter);
        assert_eq!(shape(First::Block(&up), Second::Block(&four), experts, 1).map(|s| (s.up_bits, s.down_bits)), Some((12, 4)));
        // (from more rows than a layer of block layouts alone)
        let both = shape(First::Block(&tiered(INT4_TAG, 4 * 2 * inter, hidden)), Second::Block(&four), experts, 1).expect("a gated layer in blocks");
        let from = [s, Shape { up_bits: 4, ..s }, Shape { down_bits: 4, ..s }, both].map(|s| s.rows_from());
        assert_eq!(from, [TWELVE_FROM, TWELVE_FROM, TWELVE_FROM, 0]);
        // (exceptions at an address a copy does not start from, and the tiered layout: none)
        assert_eq!(shape(First::Block(&twelve(20, 4 * 2 * inter, hidden)), Second::Block(&down), experts, 1), None);
        assert_eq!(shape(First::Block(&tiered(glyd_gpu::pack::TIERED_TAG, 4 * 2 * inter, hidden)), Second::Block(&down), experts, 1), None);
        // (an FP4 release's experts: either of its layouts for either matrix)
        let (a, b) = (tiered(FP4_TAG, 4 * 2 * inter, hidden), tiered(FP4R_TAG, 4 * hidden, inter));
        assert_eq!(shape(First::Block(&a), Second::Block(&b), experts, 0).map(|s| (s.up_bits, s.down_bits, s.act)), Some((FP4, FP4R, 0)));
    }

    /// Only a whole GPU of the generation that was timed: a slice of one and every other GPU keep the products they had.
    #[test]
    fn only_a_whole_hopper_takes_them() {
        use crate::fold::gpu_code;
        for (name, sms) in [("NVIDIA H100 PCIe", 114), ("NVIDIA H100 80GB HBM3", 132), ("NVIDIA H200", 132), ("NVIDIA GH200 480GB", 132)] {
            assert_eq!(rows_of(gpu_code((9, 0), name), sms), Some(256), "{name}");
        }
        for sms in [16, 32, 60, 113] {
            assert_eq!(rows_of(gpu_code((9, 0), "NVIDIA H100 PCIe"), sms), None, "{sms} processors");
        }
        let others = [
            ((8, 0), "NVIDIA A100-SXM4-40GB", 108),
            ((8, 6), "NVIDIA A10G", 80),
            ((8, 9), "NVIDIA L4", 60),
            ((8, 9), "NVIDIA L40S", 142),
            ((8, 9), "NVIDIA GeForce RTX 4080 SUPER", 80),
            ((10, 0), "NVIDIA B200", 148),
            ((12, 0), "NVIDIA GeForce RTX 5090", 170),
        ];
        for (cc, name, sms) in others {
            assert_eq!(rows_of(gpu_code(cc, name), sms), None, "{name}");
        }
    }

    /// An embedding pass gives each of its rows the bits it has alone, so it never takes these kernels, however many rows it has; a prompt's of as many does. Nor does any pass where replies are exact.
    #[test]
    fn an_embedding_pass_keeps_its_own_bits() {
        use crate::dynamic::even_sums;
        let hopper = rows_of(crate::fold::gpu_code((9, 0), "NVIDIA H100 PCIe"), 114);
        // (as `Dyn` tells the scratch before a layer's experts: `may_tile(!even_sums(exact replies, an embedding's pass))`)
        let pass = |t: usize, exact: bool, embedding: bool| takes(hopper, t, !even_sums(exact, embedding), false, exact);
        for t in [256, 1024, 8192] {
            assert!(pass(t, false, false), "a prompt's {t} rows");
            assert!(!pass(t, false, true), "an embedding's {t} rows");
            assert!(!pass(t, true, false) && !pass(t, true, true), "{t} rows where replies are exact");
        }
        assert!(!pass(255, false, false));
        // (a check asks for them itself, whatever pass it is; not against exact replies)
        assert!(takes(Some(1), 3, false, true, false) && !takes(Some(1), 3, false, true, true));
    }

    /// The tiles' room holds every plan of so many pairs: each expert's pairs in tiles of 64, the last one short.
    #[test]
    fn the_tiles_of_any_plan_fit() {
        for (experts, pairs) in [(1, 1), (1, 64), (1, 65), (128, 6), (128, 6600), (512, 45056), (3, 200)] {
            let mut worst = 0;
            for first in 0..=pairs.min(300usize) {
                // (one expert takes `first` pairs, the others share the rest)
                let others = experts - 1;
                let rest = pairs - first;
                let tiles = first.div_ceil(TILE) + (0..others).map(|i| (rest / others + usize::from(i < rest % others)).div_ceil(TILE)).sum::<usize>();
                if others > 0 || rest == 0 {
                    worst = worst.max(tiles);
                }
            }
            assert!((1 + worst) * 16 <= tile_bytes(experts, pairs), "{pairs} pairs over {experts} experts: {worst} tiles");
        }
    }
}
