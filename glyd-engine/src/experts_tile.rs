//! The experts of a round of replies in one launch on a whole Hopper GPU (kernels/experts_tile.cu), for any layer whose stacks are in the four-, five- or six-bit block layouts, and where a development build asks for it in the lossless 12-bit one (`lossless_asked`): a first
//! product with a gate or without one, whatever activation the layer has, and the second product with each token's weighted sum in the same launch, or the first product alone where the second matrix is by rows
//! (`moe_rows`, which reads the neurons that are not zero alone). The launch of a step's plan (kernels/experts.cu: experts_plan) before it makes the board its blocks take their work from. What it leaves behind is what the step products
//! leave: the plan, the activation's rows in the plan's order (bf16), each pair's weighted row at its own place (fp32) and the tokens' sums (bf16).
//!
//! The bits are its own: a warp adds up a half of every stage's columns, where the step products add ranges of K. A row's are the same whatever rows share its pass, but they are not those it has by the step products,
//! nor by Hopper's products of a pass of many rows (`experts_hopper`), so a call takes it only where it is let (`MoeScratch::may_tile`): never under `--exact-replies`, nor in a pass whose rows are to have the bits
//! they have alone.
//!
//! `glyd-engine tilebench [--no-speed] [--no-check] [--plant lean] [--dir DIR --case CASE [--level LEVEL]] [--rows 1,4,64] [--shapes NAME,...] [--layouts int4,...] [--skew 0,1] [--mb N] [--draws N]` (a development
//! build's) holds its values to sums in 64 bits, no further from them than the products without it are and leaning no more, then times it beside those products: on layers of random experts, or on a model's own with the
//! rows, the choices and the weights that a pass over a text gives them. `--plant lean` lays a fault into its values, by which the run has to end red.

use crate::dev::{ArgsOf, ByArgs, Dev, Typed};
use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::kt;
use crate::launch;
use crate::moe::Act;
use glyd_gpu::pack::{INT4_TAG, INT5_TAG, INT6_TAG};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

/// The pairs of a unit at the most (kernels/experts_tile.cu: GROUP).
const GROUP: i32 = 16;
/// The most rows of a call: from the next one on a pass takes Hopper's products of many rows (`experts_hopper::rows_of`).
pub(crate) const MOST: usize = 255;
/// The processors of a whole Hopper GPU, an H100 PCIe's: a slice of one has fewer and keeps the products it had.
const WHOLE: i64 = 114;
/// The columns a matrix has at least: a unit has the four stages of 128 columns that are in flight at once.
const COLUMNS: usize = 448;
/// The rows up to which experts with a gate keep the step products at five and six bits: as many as the products of a step's first rows take by one kernel (src/skinny.rs), so that a row has the same bits in every step of up
/// to so many rows: a step of four users has 4 rows, and 16 with three guesses each. (By `tilebench` the step products of such experts are ahead up to 48 rows; whole steps of 24, 32 and 48 rows were level.)
const FEW: usize = crate::skinny::FIRST_ROWS;
/// The choices a token has at most, a bit each in the kernel's word of those that have an expert.
const CHOICES: usize = 32;
/// The rows from which experts with a gate at four bits take it: fewer have a launch of their own whose bits are the step products' (`experts_core::Form::Few`), and which was as fast up to there on an H100 PCIe
/// (2026-12-25, experts of 2048 by 512, 1280 by 512 and 2816 by 704).
const PAST_FEW: usize = 65;
/// The rows from which experts without a gate take it at four and five bits: all but a row alone, which the step products are ahead at. (128 experts of 2688 by 1856, 6 a row, of a release's own matrices, `tilebench` on an
/// H100 PCIe, 2026-12-26: level with the step products at 2 to 8 rows and ahead from 16 on.) So a row alone has other bits than one beside others, and those are the same in every step of 2 rows and more.
const PLAIN: usize = 2;
/// The weights a call reads at the least, a pair of a row and one of its choices for as many as an expert has of them: under so many the products there were are as fast or faster, since a unit of this launch waits for
/// the one before it and a small call has no other to go on with. Experts with a gate, and those without one, whose units have twice the rows of a matrix.
const WORTH: [usize; 2] = [96 << 20, 48 << 20];
/// The rows from which experts without a gate take it at six bits, where fewer were no faster. (The lossless layout has the six-bit one's borders where it is asked for.)
const PLAIN_SIX: usize = 33;
/// The block layouts in the kernels' order, and behind them the lossless 12-bit layout's number.
const LAYOUTS: [u32; 3] = [INT4_TAG, INT5_TAG, INT6_TAG];
const LOSSLESS: usize = 3;
/// A block's shared memory by the layout's number (kernels/experts_tile.cu: Stage::SHARED, held to these by its own assertions). Two blocks fit a processor.
const SHARED: [u32; 4] = [107_008, 96_768, 109_056, 105_728];
const THREADS: u32 = 256;
/// The shared memory a launch may ask for with no more said, which the plan's keeps to.
const PLAIN_SHARED: u32 = 48 << 10;

/// A check's choice for the process (`force`): 0 the rule's, 1 never, 2 at any count of rows.
static FORCE: AtomicI32 = AtomicI32::new(0);
/// The layers' calls that took it (`taken`).
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// How a check has the experts computed: None the rule's choice, Some(false) never by this launch, Some(true) wherever it can run, at any count of rows it takes.
pub fn force(on: Option<bool>) {
    FORCE.store(on.map_or(0, |o| 1 + o as i32), Ordering::Relaxed);
}

/// The layers' calls that took it so far (a graph's once, when it is captured): a check's proof of what ran.
pub fn taken() -> u64 {
    TAKEN.load(Ordering::Relaxed)
}

/// What a layer is to this launch: its stacks' layout (by the kernels' number), how many experts, their two widths, whether the first matrix has a gate's rows before the up's, and whether the second product is this
/// launch's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub layout: usize,
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub gated: bool,
    pub second: bool,
}

/// Whether a round's rows take this launch in the lossless layout too: only where a development build asks for it (GLYD_ENGINE_EXPERTS_TILE_LOSSLESS=1), for nobody has timed it there, and the tiles that a whole matrix has in that
/// layout were slower than the products they were made for (`skinny::few_lossless`).
pub(crate) fn lossless_asked() -> bool {
    crate::tune!("GLYD_ENGINE_EXPERTS_TILE_LOSSLESS").is_some_and(|v| v != "0")
}

/// The number of a layout the kernels read. (The lossless one's arrays where copies of 16 bytes may start from them.)
fn layout(w: &Pack) -> Option<usize> {
    match w.words {
        Words::Tiered { tiers, .. } => LAYOUTS.iter().position(|&tag| tag == tiers[0] >> 24),
        Words::Twelve { .. } => crate::dense_hopper::exceptions(w).map(|_| LOSSLESS),
    }
}

/// A layer's stacks (experts end to end) as this launch takes them; `down` None: a second matrix that another product reads. None: a layout or an activation it does not have, or widths its units do not fit.
pub fn layer(up: &Pack, down: Option<&Pack>, experts: usize, inter: usize, act: &Act) -> Option<Layer> {
    let at = layout(up).filter(|_| activation(act).is_some())?;
    let gated = act.gated();
    let hidden = usize::try_from(up.cols).ok()?;
    let same = down.is_none_or(|d| layout(d) == Some(at) && (d.rows, d.cols) == ((experts * hidden) as i64, inter as i64));
    let whole = experts > 0 && up.rows == (experts * inter * if gated { 2 } else { 1 }) as i64;
    let l = Layer { layout: at, experts, hidden, inter, gated, second: down.is_some() };
    (same && whole && fits(&l)).then_some(l)
}

/// Whether the units fit a layer's widths: runs of 64 rows, stages enough of either product's columns.
fn fits(l: &Layer) -> bool {
    l.hidden >= COLUMNS && l.hidden.is_multiple_of(64) && l.inter.is_multiple_of(64) && l.inter >= if l.second { COLUMNS } else { 64 }
}

/// The rows of a pass whose experts, `k` to a row, take it on a GPU of this code (`fold::gpu_code`) and so many processors; None: never. A whole Hopper GPU alone. Fewer rows have the step
/// products, or for experts with a gate at four bits the launches with their bits (`experts_core`).
pub(crate) fn rows_of(code: i64, sms: i64, l: &Layer, k: usize) -> Option<std::ops::RangeInclusive<usize>> {
    let weights = l.hidden * l.inter * (1 + l.gated as usize + l.second as usize);
    let from = match (l.gated, l.layout) {
        (true, 0) => PAST_FEW,
        (true, _) => FEW + 1,
        (false, 2 | LOSSLESS) => PLAIN_SIX,
        (false, _) => PLAIN,
    };
    let from = from.max(WORTH[!l.gated as usize].div_ceil((k * weights).max(1)));
    // (experts with a gate at four bits have an older launch for many rows, whose bits are the step products': from the pairs an expert at which that one begins it was as fast or faster, by `tilebench` on an H100 NVL and a PCIe one with
    // 48 experts of 1280 by 512, 4 to a row, at 192 and 255 rows; at 128 rows, and with 256 experts at every number of them, this one was)
    let older = if l.gated && l.layout == 0 && l.second { crate::experts_core::pairs_an_expert(code, sms) } else { None };
    let to = older.map_or(MOST, |pairs| MOST.min((pairs.start * l.experts).saturating_sub(1) / k.max(1)));
    (crate::fold::generation(code) == crate::fold::HOPPER && sms >= WHOLE && fits(l)).then_some(from..=to)
}

/// The shared memory a block of the plan's launch takes (kernels/experts.cu: experts_plan): the experts' counts, the pairs' ids and the plan.
fn plan_shared(experts: usize, pairs: usize) -> u32 {
    (experts.div_ceil(2) * 8 + pairs * 8 + (2 + 2 * experts + pairs) * 4) as u32
}

/// Whether a call of `t` rows of `k` choices has room in the plan's launch and in a word of choices.
fn holds(l: &Layer, (t, k): (usize, usize)) -> bool {
    (1..=MOST).contains(&t) && (1..=CHOICES).contains(&k) && plan_shared(l.experts, t * k) <= PLAIN_SHARED
}

/// Whether a layer's call of `t` rows of `k` choices takes this launch on the current GPU; `may`: `MoeScratch::may_tile`. A development build's GLYD_ENGINE_EXPERTS_TILE: 0 never, another number the rows from which.
pub fn choice(l: &Layer, (t, k): (usize, usize), may: bool) -> Result<bool> {
    if !may || !holds(l, (t, k)) || crate::experts_core::never() {
        return Ok(false);
    }
    let Some(rows) = rows_of(crate::fold::this_gpu()?, crate::fold::sm_count()?, l, k) else { return Ok(false) };
    Ok(match (FORCE.load(Ordering::Relaxed), crate::tune!("GLYD_ENGINE_EXPERTS_TILE").and_then(|v| v.parse::<usize>().ok())) {
        (1, _) | (0, Some(0)) => false,
        (2, _) => true,
        (_, Some(from)) => t >= from,
        _ => rows.contains(&t) && (l.layout != LOSSLESS || lossless_asked()),
    })
}

/// The activation between the products as the kernel takes it (kernels/experts_tile.cu: activation): its number, how far from zero its values may go, and its other number. None: one no layer of experts has.
fn activation(a: &Act) -> Option<(i32, f32, f32)> {
    const FAR: f32 = f32::INFINITY;
    match *a {
        Act::SwiGlu { limit } => Some((1, limit.unwrap_or(FAR), 0.0)),
        Act::GeGlu => Some((2, FAR, 0.0)),
        Act::Relu2 => Some((3, FAR, 0.0)),
        Act::SwiGluAfter { limit } => Some((4, limit, 0.0)),
        Act::SwiGluOai { alpha, limit } => Some((5, limit.unwrap_or(FAR), alpha)),
        Act::Situ { beta, linear } => Some((6, beta, linear)),
        Act::GeGluErf => None,
    }
}

/// A layer's call: `t` rows of `k` choices, and the device addresses of what is read (x bf16 [t, hidden], ids int64 [t, k], wts fp32 [t, k]) and written.
pub struct Call<'a> {
    pub up: &'a Pack,
    /// None: the first product alone
    pub down: Option<&'a Pack>,
    pub layer: Layer,
    pub act: Act,
    pub t: usize,
    pub k: usize,
    pub x: u64,
    pub ids: u64,
    pub wts: u64,
    /// int32 [2 + 2 experts + pairs]: `Lib::moe_way`'s plan
    pub plan: u64,
    /// int32 [`experts_core::board_ints`]
    pub board: u64,
    /// bf16 [pairs, inter]: the activation's rows, in the plan's order
    pub a: u64,
    /// fp32 [pairs, hidden]: each pair's weighted row (not read or written by a first product alone)
    pub slots: u64,
    /// bf16 [t, hidden]: the sums (a first product alone: zero for a token routed to no expert, else not written)
    pub y: u64,
}

/// The kernels.
pub struct ExpertsTile {
    plan: kt::experts_plan,
    tile: [ByArgs<ArgsOf<kt::experts_tile_int4>>; 3],
    lossless: ByArgs<ArgsOf<kt::experts_tile_lossless>>,
}

/// Their names, by the layout's number.
const NAMES: [&str; 4] = [kt::experts_tile_int4::NAME, kt::experts_tile_int5::NAME, kt::experts_tile_int6::NAME, kt::experts_tile_lossless::NAME];

impl ExpertsTile {
    /// The kernels in the device's module.
    pub fn load(dev: &Dev) -> Result<ExpertsTile> {
        let k = ExpertsTile {
            plan: dev.typed()?,
            tile: [dev.by_args::<kt::experts_tile_int4>()?, dev.by_args::<kt::experts_tile_int5>()?, dev.by_args::<kt::experts_tile_int6>()?],
            lossless: dev.by_args::<kt::experts_tile_lossless>()?,
        };
        // (more than other GPUs' blocks have, where they are not launched. Allowed here and not only by `run`'s look at the blocks a processor holds, `fold::per_sm_most`: an allowance is one module's, and that look asks the first
        // module opened in the context, which is not this one where something opened the GPU before the model's engine did)
        if crate::fold::hopper_gpu()? {
            k.tile.iter().zip(SHARED).try_for_each(|(k, most)| k.allow_smem(most))?;
            k.lossless.allow_smem(SHARED[LOSSLESS])?;
        }
        Ok(k)
    }

    /// The layer's experts queued on `s`: both products and the sums, or the first product alone.
    ///
    /// # Safety
    /// Live device buffers of the sizes `Call` says, the board alone in use by this call.
    pub unsafe fn run(&self, s: Stream, c: &Call) -> Result<()> {
        let l = &c.layer;
        let (Some(up_at), Some((act, lim, num))) = (layout(c.up), activation(&c.act)) else {
            return err("the experts' tile: a layout or an activation its kernels do not have");
        };
        if !holds(l, (c.t, c.k)) || up_at != l.layout || c.act.gated() != l.gated || c.down.is_some() != l.second {
            return err(format!("the experts' tile does not take {} rows of {} choices over {l:?}, activation {:?}", c.t, c.k, c.act));
        }
        let pairs = c.t * c.k;
        let (a_sm, sms) = crate::fold::per_sm_most(NAMES[l.layout], THREADS, SHARED[l.layout], SHARED[l.layout])?;
        // (a block for every unit at most, were each pair a group of its own)
        let units = l.inter.div_ceil(if l.gated { 128 } else { 256 }) + if l.second { l.hidden.div_ceil(256) } else { 0 };
        let blocks = ((a_sm * sms) as usize).clamp(1, pairs * units) as u32;
        let (e, t, k, h, i) = (l.experts as i32, c.t as i32, c.k as i32, l.hidden as i32, l.inter as i32);
        TAKEN.fetch_add(1, Ordering::Relaxed);
        launch!(self.plan, [1, 1, 1], [32, 1, 1], smem plan_shared(l.experts, pairs), s; c.ids, t, k, e, h, GROUP, c.plan, c.board, c.y)?;
        let (grid, smem, gated, second) = ([blocks, 1, 1], SHARED[l.layout], l.gated as i32, l.second as i32);
        match (c.up.words, c.down.map(|d| (d.data, d.words))) {
            (Words::Tiered { blocks: scales, .. }, down @ (None | Some((_, Words::Tiered { .. })))) => {
                let (down, down_scales) = if let Some((data, Words::Tiered { blocks, .. })) = down { (data, blocks) } else { (0, 0) };
                launch!(self.tile[l.layout], grid, [THREADS, 1, 1], smem smem, s;
                    c.up.data, scales, down, down_scales, e, h, i, t, k, gated, second, act, lim, num, c.ids, c.plan, c.board, c.x, c.wts, c.a, c.slots, c.y)
            }
            (Words::Twelve { exc, exc_base, sym }, down @ (None | Some((_, Words::Twelve { .. })))) => {
                let (down, d) = if let Some((data, Words::Twelve { exc, exc_base, sym })) = down { (data, (exc, exc_base, sym[0])) } else { (0, (0, 0, 0)) };
                launch!(self.lossless, grid, [THREADS, 1, 1], smem smem, s;
                    c.up.data, exc, exc_base, sym[0], down, d.0, d.1, d.2, e, h, i, t, k, gated, second, act, lim, num, c.ids, c.plan, c.board, c.x, c.wts, c.a, c.slots, c.y)
            }
            _ => err("the experts' tile: two matrices of two layouts"),
        }
    }
}

#[cfg(feature = "dev")]
pub use bench::run;

#[cfg(feature = "dev")]
mod bench {
    /// What the launch writes beside sums in 64 bits.
    mod sums;

    use super::*;
    use crate::args::Args;
    use crate::dev::{Buf, Timer};
    use crate::experts_hopper::{record, recorded, Given};
    use crate::ffi::{Error, Lib};
    use crate::moe::{expert_strides, ExpertStack, MoeCfg, MoeLayer, MoeScratch, MoeWeights, Router};
    use crate::moe_rows::{row_strides, Down, RowStack};
    use glyd_gpu::pack::{INT4_ROW_TAG, INT5_ROW_TAG, INT6_ROW_TAG};

    /// The layouts by the kernels' numbers: a name, the block layout's tag, the row layout's of the same codes; the lossless one has no such tags, and no layout by rows.
    const LAYOUTS: [(&str, u32, u32); 4] =
        [("int4", INT4_TAG, INT4_ROW_TAG), ("int5", INT5_TAG, INT5_ROW_TAG), ("int6", INT6_TAG, INT6_ROW_TAG), ("lossless", 0, 0)];

    /// A layer of random experts: how many, their two widths, the choices of a row, the activation, and whether the second matrix is by rows.
    #[derive(Clone, Copy, Debug)]
    struct Kind {
        name: &'static str,
        experts: usize,
        h: usize,
        i: usize,
        k: usize,
        act: Act,
        rows: bool,
    }

    /// The layers timed: published shapes with a gate and without one.
    const TIMED: [Kind; 4] = [
        Kind { name: "256x2048x512", experts: 256, h: 2048, i: 512, k: 8, act: Act::SwiGlu { limit: None }, rows: false },
        Kind { name: "48x1280x512", experts: 48, h: 1280, i: 512, k: 4, act: Act::SwiGlu { limit: None }, rows: false },
        Kind { name: "128x2816x704", experts: 128, h: 2816, i: 704, k: 8, act: Act::GeGlu, rows: false },
        Kind { name: "128x2688x1856", experts: 128, h: 2688, i: 1856, k: 6, act: Act::Relu2, rows: true },
    ];

    /// The layers held: every activation; widths that are a whole number of units and stages, and that end within one; both kinds of second matrix; one choice a row and nine.
    const HELD: [Kind; 9] = [
        Kind { name: "a SiLU gate", experts: 96, h: 2048, i: 512, k: 8, act: Act::SwiGlu { limit: None }, rows: false },
        Kind { name: "a SiLU gate, limited before it", experts: 40, h: 1088, i: 448, k: 5, act: Act::SwiGlu { limit: Some(0.5) }, rows: false },
        Kind { name: "a GELU gate", experts: 48, h: 1600, i: 704, k: 8, act: Act::GeGlu, rows: false },
        Kind { name: "a SiLU gate, limited after it", experts: 32, h: 512, i: 1152, k: 1, act: Act::SwiGluAfter { limit: 0.25 }, rows: false },
        Kind { name: "a sharper SiLU gate", experts: 32, h: 2304, i: 896, k: 4, act: Act::SwiGluOai { alpha: 1.702, limit: Some(7.0) }, rows: false },
        Kind { name: "situ", experts: 64, h: 768, i: 640, k: 9, act: Act::Situ { beta: 4.0, linear: 25.0 }, rows: false },
        Kind { name: "relu squared, no gate", experts: 48, h: 1088, i: 1856, k: 6, act: Act::Relu2, rows: false },
        Kind { name: "relu squared, the second matrix by rows", experts: 48, h: 2688, i: 1856, k: 6, act: Act::Relu2, rows: true },
        Kind { name: "a small second width by rows", experts: 40, h: 448, i: 320, k: 3, act: Act::Relu2, rows: true },
    ];

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Under `n`.
        fn below(&mut self, n: usize) -> usize {
            ((self.next() >> 32) as usize * n) >> 32
        }

        /// bf16 words of either sign, from 2^-6 to 2.
        fn rows(&mut self, n: usize) -> Vec<u16> {
            (0..n)
                .map(|_| {
                    let u = self.next() >> 20;
                    ((u & 1) << 15 | (121 + (u >> 1 & 7)) << 7 | (u >> 4 & 127)) as u16
                })
                .collect()
        }

        /// `n` bytes of codes, any of which a layout has, and `m` of scales: bf16 from 2^-7 to 2^-5.
        fn matrix(&mut self, n: u64, m: u64) -> Result<(Buf, Buf)> {
            let (data, scales) = (Buf::new(n as usize)?, Buf::new(m as usize)?);
            data.write(0, &(0..n / 8).map(|_| self.next()).collect::<Vec<u64>>())?;
            scales.write(0, &(0..m / 2).map(|_| (self.next() >> 40) as u16 & 0xff | 120 << 7).collect::<Vec<u16>>())?;
            Ok((data, scales))
        }
    }

    /// The bytes of an expert's matrix in a layout, but for a lossless one's exceptions.
    fn bytes(tag: u32, rows: usize, cols: usize) -> Result<usize> {
        if tag == 0 {
            return Ok(rows / 64 * (cols / 16) * (1536 + 4));
        }
        expert_strides(tag, rows, cols).map(|(data, scales)| (data + scales) as usize)
    }

    /// Experts in the lossless layout, one pack, its bytes random: weights of either sign under 2 in 16 exponents; and exceptions, whose high byte is changed to that of a smaller weight, one to three in every fifth step
    /// and 300 in one of 4,096.
    fn lossless(r: &mut Rng, experts: usize, rows: usize, cols: usize) -> Result<ExpertStack> {
        let steps = experts * rows / 64 * (cols / 16);
        let (mut exc, mut bounds) = (Vec::<i32>::new(), vec![0i32]);
        for step in 0..steps {
            let n = if step % 4096 == 7 { 300 } else { usize::from(step % 5 == 0) * (1 + r.below(3)) };
            // (each at a place of its own)
            let from = r.below(1024);
            exc.extend((0..n).map(|i| (((from + 3 * i) % 1024) | r.below(0x38) << 16) as i32));
            bounds.push(exc.len() as i32);
        }
        exc.resize(exc.len() + 4 - exc.len() % 4, 0);
        let bufs = [Buf::new(steps * 1536)?, Buf::new(exc.len() * 4)?, Buf::new(bounds.len() * 4)?];
        bufs[0].write(0, &(0..steps * 192).map(|_| r.next()).collect::<Vec<u64>>())?;
        bufs[1].write(0, &exc)?;
        bufs[2].write(0, &bounds)?;
        let words = Words::Twelve { exc: 0, exc_base: 0, sym: glyd_gpu::pack::twelve_words(0x38) };
        ExpertStack::lossless(crate::weights::PackBuf::of(bufs, words, experts * rows, cols), experts)
    }

    /// A layer of the kind in a layout (by the kernels' number), its bytes random.
    fn layer_of(c: &Kind, layout: usize, r: &mut Rng) -> Result<MoeLayer> {
        let (_, tag, by_rows) = LAYOUTS[layout];
        let cfg = MoeCfg { experts: c.experts, router_hidden: c.h, hidden: c.h, inter: c.i, router: Router::softmax(c.k), act: c.act };
        let mut stack = |rows: usize, cols: usize| -> Result<ExpertStack> {
            if layout == LOSSLESS {
                return lossless(r, c.experts, rows, cols);
            }
            let (n, m) = expert_strides(tag, rows, cols)?;
            let (data, scales) = r.matrix(n * c.experts as u64, m * c.experts as u64)?;
            ExpertStack::from_buffers(tag, [tag << 24, 0, 0], c.experts, rows, cols, data, scales)
        };
        let up = stack(cfg.up_rows(), c.h)?;
        let down = if c.rows {
            let (n, m) = row_strides(by_rows, c.i, c.h)?;
            let (data, scales) = r.matrix(n * c.experts as u64, m * c.experts as u64)?;
            Down::Rows(RowStack::from_buffers(by_rows, c.experts, c.i, c.h, data, scales)?)
        } else {
            Down::Block(stack(c.h, c.i)?)
        };
        let router = Buf::new(c.experts * c.h * 2)?;
        router.write(0, &r.rows(c.experts * c.h))?;
        MoeLayer::new(cfg, MoeWeights { router, bias: None, escale: None, up, down }, None)
    }

    /// `t` rows' choices of `k` experts where the expert of rank r is drawn in proportion to (r + 1)^-skew (0: evenly), the ranks in an order of the call's own.
    fn drawn(r: &mut Rng, skew: f64, experts: usize, t: usize, k: usize) -> Vec<i64> {
        let mut rank: Vec<usize> = (0..experts).collect();
        (1..experts).rev().for_each(|i| rank.swap(i, r.below(i + 1)));
        let rate: Vec<f64> = rank.iter().map(|&r| ((r + 1) as f64).powf(skew)).collect();
        let mut ids = Vec::with_capacity(t * k);
        for _ in 0..t {
            // (the k first arrivals of waiting times whose rates are the experts': k drawn one after the other without putting back)
            let mut at: Vec<(f64, i64)> = (0..experts).map(|e| (-((r.below(1 << 30) + 1) as f64 / (1u64 << 30) as f64).ln() * rate[e], e as i64)).collect();
            at.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            ids.extend(at[..k].iter().map(|a| a.1));
        }
        ids
    }

    /// A layer's experts for the choices and weights that are in the scratch, by this launch or without it.
    fn experts(lib: &Lib, l: &MoeLayer, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64, tile: bool) -> Result<()> {
        force(Some(tile));
        // SAFETY: live device buffers of the sizes the products read and write.
        let ran = unsafe { l.experts(lib, sc, s, x, t, y) };
        force(None);
        ran
    }

    /// The activation's rows, in the plan's order, and the tokens' sums of a call, by this launch or without it.
    fn ask(dev: &Dev, lib: &Lib, l: &MoeLayer, sc: &MoeScratch, g: &Given, tile: bool) -> Result<[Vec<u16>; 2]> {
        let (h, i) = (l.cfg.hidden, l.cfg.inter);
        let (x, y) = (Buf::new(g.t * h * 2)?, Buf::new(g.t * h * 2)?);
        x.write(0, &g.x)?;
        sc.ids.write(0, &g.ids)?;
        sc.wts.write(0, &g.wts)?;
        // (what a kernel leaves unwritten is no value a product makes)
        for b in [&y, l.rows(sc)] {
            b.fill_async(0xFF, dev.stream)?;
        }
        let before = taken();
        experts(lib, l, sc, dev.stream, x.ptr, g.t, y.ptr, tile)?;
        dev.sync()?;
        if (taken() > before) != tile {
            return err(format!("{} experts of {h} by {i}, {} rows: the call did not take the way that was asked for", l.cfg.experts, g.t));
        }
        let mut got = [vec![0u16; g.ids.iter().filter(|&&e| e >= 0).count() * i], vec![0u16; g.t * h]];
        l.rows(sc).read(0, &mut got[0])?;
        y.read(0, &mut got[1])?;
        Ok(got)
    }

    /// The call of these rows of `g`, in this order.
    fn some(g: &Given, rows: &[usize]) -> Given {
        fn of<T: Copy>(all: &[T], t: usize, rows: &[usize]) -> Vec<T> {
            rows.iter().flat_map(|&q| &all[q * (all.len() / t)..(q + 1) * (all.len() / t)]).copied().collect()
        }
        Given { t: rows.len(), x: of(&g.x, g.t, rows), ids: of(&g.ids, g.t, rows), wts: of(&g.wts, g.t, rows) }
    }

    /// The launch on random layers of each kind in each layout: what it writes held to sums in 64 bits (`sums`); the same bits in every run; and a row's bits its own, for the rows in the other order and for fewer of them
    /// give each row what it had. The products that are past a limit.
    fn held(dev: &Dev, lib: &Lib, reps: usize, plant: bool) -> Result<usize> {
        const ROWS: [usize; 9] = [1, 2, 3, 8, 17, 33, 64, 128, 255];
        let (mut r, mut fails) = (Rng(0x2026_1225_0000_0021), 0);
        for (at, (layout, ..)) in LAYOUTS.iter().enumerate() {
            for c in HELD.iter().filter(|c| at != LOSSLESS || !c.rows) {
                let l = layer_of(c, at, &mut r)?;
                let sc = MoeScratch::new(dev, lib, &[&l], MOST)?;
                sc.may_tile(true);
                let mut layer = sums::Layer::new(format!("{layout}, {}: {} experts of {} by {}, {} a row", c.name, c.experts, c.h, c.i, c.k), &l, &sc);
                for t in ROWS {
                    for how in ["even", "the same experts for every row", "some choices without an expert"] {
                        let mut ids = drawn(&mut r, 0.0, c.experts, if how.starts_with("the same") { 1 } else { t }, c.k);
                        if how.starts_with("the same") {
                            ids = ids.repeat(t);
                        } else if how.starts_with("some") {
                            // (and one row without any, where there is a second)
                            ids.iter_mut().enumerate().for_each(|(at, e)| {
                                if at / c.k == 1 || (at > 0 && r.below(4) == 0) {
                                    *e = -1;
                                }
                            });
                        }
                        let g = Given { t, x: r.rows(t * c.h), ids, wts: (0..t * c.k).map(|_| (1 + r.below(1000)) as f32 / 4000.0).collect() };
                        let got = layer.hold(dev, lib, &g, plant)?;
                        for _ in 0..if how == "even" { reps.max(1) } else { 1 } {
                            if ask(dev, lib, &l, &sc, &g, true)? != got {
                                return err(format!("{}, {t} rows, {how}: another run gave other bits", layer.name));
                            }
                        }
                        for rows in [(0..t).rev().collect::<Vec<usize>>(), (0..t.div_ceil(3)).collect()] {
                            let y = &ask(dev, lib, &l, &sc, &some(&g, &rows), true)?[1];
                            if rows.iter().enumerate().any(|(at, &q)| y[at * c.h..(at + 1) * c.h] != got[1][q * c.h..(q + 1) * c.h]) {
                                return err(format!("{}, {t} rows, {how}: a row's bits turn on the rows beside it", layer.name));
                            }
                        }
                    }
                }
                fails += layer.told();
            }
        }
        Ok(fails)
    }

    /// A model's layers of experts and what they are given in a pass over a text of `PASS` tokens.
    struct Own {
        case: String,
        engine: crate::dynamic::Dyn,
        given: Vec<Given>,
    }

    /// The tokens of the pass whose rows a model's layers are given.
    const PASS: usize = 2048;

    impl Own {
        /// `--dir DIR --case CASE [--level LEVEL]`; None: no model is named.
        fn load(a: &Args) -> Result<Option<Own>> {
            let Some(dir) = a.flag("dir").map(std::path::Path::new) else { return Ok(None) };
            let (case, level) = (a.flag("case").ok_or_else(|| Error("--case CASE: the model's".into()))?, a.flag("level").unwrap_or("wren"));
            let o = crate::dynamic::Opts { ctx: PASS + 64, chunk: PASS, part: 0, graph: false, device: 0, layout: crate::logits::level_layout(level)? };
            let mut e = crate::logits::load_dyn(case, dir, &o, level)?;
            // (the last layer is given every row of the pass too, not the row that is read alone)
            e.few.way.set(crate::dynamic::read_rows::Way::Whole);
            let text: Vec<u32> = crate::tok::Tok::load(dir)?.encode(crate::quality::PARAGRAPHS)?;
            let Some(text) = text.get(..PASS) else { return err(format!("the text has {} tokens", text.len())) };
            e.reset()?;
            record(true);
            let ran = e.prefill(text);
            let given = recorded();
            record(false);
            ran?;
            let layers = e.moe_cores().1.len();
            if given.len() != layers || given.iter().any(|g| g.t != PASS) {
                return err(format!("{case}: {} calls seen of {layers} layers' in a pass of {PASS} rows", given.len()));
            }
            Ok(Some(Own { case: format!("{case} at {level}"), engine: e, given }))
        }

        /// A round of `t` replies' rows in a layer: up to four tokens a user, one after another, the users spread over the text; another round for each `draw` of `draws`.
        fn round(&self, layer: usize, t: usize, (draw, draws): (usize, usize)) -> Given {
            let apart = PASS / t.div_ceil(4);
            some(&self.given[layer], &(0..t).map(|r| r / 4 * apart + draw * (apart / draws) + r % 4).map(|r| r % PASS).collect::<Vec<_>>())
        }

        /// About `n` of the layers, spread over the model: each with its number and a scratch of its own.
        fn layers(&self, n: usize) -> Result<Vec<(usize, &MoeLayer, MoeScratch)>> {
            let (lib, layers) = self.engine.moe_cores();
            let every = layers.len().div_ceil(n.max(1)).max(1);
            let mut some = Vec::new();
            for (at, l) in layers.into_iter().enumerate().step_by(every) {
                let sc = MoeScratch::new(&self.engine.dev, lib, &[l], MOST)?;
                sc.may_tile(true);
                some.push((at, l, sc));
            }
            Ok(some)
        }

        /// The launch on some of the model's layers held to sums in 64 bits, on what the layers are given; the products that are past a limit.
        fn held(&self, plant: bool) -> Result<usize> {
            let mut fails = 0;
            for (at, l, sc) in &self.layers(3)? {
                let c = &l.cfg;
                let name = format!("{}, layer {at}'s: {} experts of {} by {}, {} a row", self.case, c.experts, c.hidden, c.inter, c.router.top_k);
                let mut layer = sums::Layer::new(name, l, sc);
                for t in [1, 4, 8, 16, 33, 64, 96, 128, 192, 255] {
                    for draw in 0..4 {
                        layer.hold(&self.engine.dev, self.engine.moe_cores().0, &self.round(*at, t, (draw, 4)), plant)?;
                    }
                }
                fails += layer.told();
            }
            Ok(fails)
        }

        /// The time a layer without the launch and by it, over some of the model's layers one after another, each on what it is given.
        fn timed(&self, rows: &[usize], draws: usize) -> Result<()> {
            let (dev, lib, layers) = (&self.engine.dev, self.engine.moe_cores().0, self.layers(12)?);
            for &t in rows {
                let (mut seen, mut most) = (0, 0);
                let mut us = Vec::new();
                for draw in 0..draws {
                    let mut at = Vec::new();
                    for (n, l, sc) in &layers {
                        let g = self.round(*n, t, (draw, draws));
                        let (x, y) = (Buf::new(t * l.cfg.hidden * 2)?, Buf::new(t * l.cfg.hidden * 2)?);
                        x.write(0, &g.x)?;
                        sc.ids.write(0, &g.ids)?;
                        sc.wts.write(0, &g.wts)?;
                        let of = chosen(&g.ids, l.cfg.experts);
                        (seen, most) = (seen + of.0, most + of.1);
                        at.push((x, y));
                    }
                    us.push(both_ways(dev, layers.len(), |n, tile| experts(lib, layers[n].1, &layers[n].2, dev.stream, at[n].0.ptr, t, at[n].1.ptr, tile))?);
                }
                row(&self.case, "its own", t, "", [seen, most].map(|v| v as f64 / (draws * layers.len()) as f64), &us);
            }
            Ok(())
        }
    }

    /// The experts that choices name, and the most choices one of them has.
    fn chosen(ids: &[i64], experts: usize) -> (usize, usize) {
        let mut of = vec![0usize; experts];
        ids.iter().filter(|&&e| e >= 0).for_each(|&e| of[e as usize] += 1);
        (of.iter().filter(|&&p| p > 0).count(), of.into_iter().max().unwrap_or(0))
    }

    /// Microseconds a layer of `calls` layers without the launch and by it, each a graph replayed in turns with the other: the medians of 9 after one not timed.
    fn both_ways(dev: &Dev, calls: usize, body: impl Fn(usize, bool) -> Result<()>) -> Result<[f64; 2]> {
        let graph = |tile: bool| dev.capture(|| (0..calls).try_for_each(|n| body(n, tile)));
        let graphs = [graph(false)?, graph(true)?];
        let t = Timer::new()?;
        let mut us = [Vec::new(), Vec::new()];
        for rep in 0..10 {
            for (g, us) in graphs.iter().zip(&mut us) {
                t.start(dev.stream)?;
                // SAFETY: the buffers and kernels captured are alive and unchanged since.
                unsafe { g.launch(dev.stream) }?;
                let ms = t.stop(dev.stream)? as f64;
                if rep > 0 {
                    us.push(ms * 1e3 / calls as f64);
                }
            }
        }
        Ok(us.map(|mut us| {
            us.sort_by(f64::total_cmp);
            us[us.len() / 2]
        }))
    }

    /// A line of times: their means over the draws, the ratio of the means, and the least and the most of the draws' own ratios.
    fn row(layer: &str, layout: &str, t: usize, skew: &str, [hit, most]: [f64; 2], us: &[[f64; 2]]) {
        let mean = |way: usize| us.iter().map(|u| u[way]).sum::<f64>() / us.len() as f64;
        let (least, worst) = us.iter().map(|u| u[1] / u[0]).fold((f64::INFINITY, 0f64), |(a, b), r| (a.min(r), b.max(r)));
        println!(
            "{layer:<22} {layout:<7} {t:>4} {skew:>4} {hit:>7.1} {most:>5.1} | {:>8.1} {:>8.1} {:>6.3} {least:>6.3} {worst:>6.3}",
            mean(0),
            mean(1),
            mean(1) / mean(0)
        );
    }

    /// `glyd-engine tilebench` (above).
    pub fn run(a: &Args) -> Result<()> {
        let plant = match a.flag("plant") {
            None => false,
            Some("lean") => true,
            Some(other) => return err(format!("--plant {other}: lean")),
        };
        let own = Own::load(a)?;
        let (dev, lib) = (Dev::new(0)?, Lib::find()?);
        println!("{} (sm_{}{}, {} processors): the experts of a round of replies in one launch", dev.name, dev.cc.0, dev.cc.1, dev.sms);
        let any = Layer { layout: 0, experts: 256, hidden: 2048, inter: 512, gated: true, second: true };
        if rows_of(crate::fold::this_gpu()?, crate::fold::sm_count()?, &any, 8).is_none() {
            return err("this GPU takes no such launch, so nothing was held");
        }
        if !a.has("no-check") {
            if plant {
                println!("A FAULT IS PLANTED: this run has to end red");
            }
            let fails = match &own {
                Some(own) => own.held(plant)?,
                None => held(&dev, &lib, a.num("reps", 3usize)?, plant)?,
            };
            if fails > 0 {
                return err(format!("TILE FAIL: {fails} products are past the limits"));
            }
            println!("TILE PASS: no product is further from its sums than without the launch, or leans more");
        }
        if a.has("no-speed") {
            return Ok(());
        }
        let list = |name: &str, or: &str| -> Result<Vec<f64>> {
            a.flag(name).unwrap_or(or).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let (rows, skews) = (list("rows", "1,2,4,8,16,24,32,48,64,96,128,192,255")?, list("skew", "0,1")?);
        let rows: Vec<usize> = rows.into_iter().map(|t| t as usize).collect();
        let named =
            |flag: &str| -> Vec<String> { a.flag(flag).filter(|s| *s != "all").map(|s| s.split(',').map(str::to_string).collect()).unwrap_or_default() };
        let (shapes, layouts, mb, draws) = (named("shapes"), named("layouts"), a.num("mb", 3000usize)?, a.num("draws", 5usize)?.max(1));
        println!(
            "us a layer's experts, with their plan and sums, over layers of their own weights as a step's graph replays them; without the launch and by it, over {draws} draws of rows and choices:"
        );
        println!(
            "{:<22} {:<7} {:>4} {:>4} {:>7} {:>5} | {:>8} {:>8} {:>6} {:>6} {:>6}",
            "layer", "layout", "rows", "skew", "experts", "most", "without", "by it", "ratio", "least", "most"
        );
        if let Some(own) = &own {
            return own.timed(&rows, draws);
        }
        let mut r = Rng(0x2026_1225_0000_0022);
        for c in TIMED.iter().filter(|c| shapes.is_empty() || shapes.iter().any(|s| s == c.name)) {
            for (at, (layout, tag, _)) in LAYOUTS.iter().enumerate().filter(|(_, l)| layouts.is_empty() || layouts.iter().any(|s| s == l.0)) {
                if at == LOSSLESS && c.rows {
                    continue;
                }
                let gate = if c.act.gated() { 2 } else { 1 };
                let n = (mb * 1_000_000).div_ceil((bytes(*tag, gate * c.i, c.h)? + bytes(*tag, c.h, c.i)?) * c.experts).max(3);
                let layers = (0..n).map(|_| layer_of(c, at, &mut r)).collect::<Result<Vec<_>>>()?;
                let sc = MoeScratch::new(&dev, &lib, &layers.iter().collect::<Vec<_>>(), MOST)?;
                sc.may_tile(true);
                for &t in &rows {
                    for &skew in &skews {
                        let (x, y) = (Buf::new(t * c.h * 2)?, Buf::new(t * c.h * 2)?);
                        let (mut seen, mut most, mut us) = (0, 0, Vec::new());
                        for _ in 0..draws {
                            x.write(0, &r.rows(t * c.h))?;
                            let ids = drawn(&mut r, skew, c.experts, t, c.k);
                            let of = chosen(&ids, c.experts);
                            (seen, most) = (seen + of.0, most + of.1);
                            sc.ids.write(0, &ids)?;
                            sc.wts.write(0, &vec![1.0f32 / c.k as f32; t * c.k])?;
                            us.push(both_ways(&dev, n.max(12), |at, tile| experts(&lib, &layers[at % n], &sc, dev.stream, x.ptr, t, y.ptr, tile))?);
                        }
                        row(c.name, layout, t, &skew.to_string(), [seen, most].map(|v| v as f64 / draws as f64), &us);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// The driver that the child of the last test runs on.
    mod driver;

    use super::*;

    const SRC: &str = include_str!("../kernels/experts_tile.cu");
    const H100: (i64, i64) = (crate::fold::H100 + crate::fold::HOPPER, 114);

    fn pack(tag: u32, rows: usize, cols: usize) -> Pack {
        Pack { data: 0, words: Words::Tiered { blocks: 0, block_base: 0, tiers: [tag << 24, 0, 0] }, rows: rows as i64, cols: cols as i64 }
    }

    #[test]
    fn the_shared_memory_is_the_kernels_and_two_blocks_fit_a_processor() {
        for (kernel, bytes) in ["experts_tile_int4, Int4", "experts_tile_int5, Int5", "experts_tile_int6, Int6"].iter().zip(SHARED) {
            assert!(SRC.contains(&format!("\nEXPERTS_TILE({kernel}, {bytes})")), "{kernel}");
        }
        assert!(SRC.contains(&format!("static_assert(xt::Stage<rowtile::Lossless>::SHARED == {},", SHARED[LOSSLESS])));
        // (227 KB a processor, and a word of the kernel's own beside)
        assert!(SHARED.iter().all(|bytes| 2 * (bytes + 256) <= 227 << 10));
        assert!(SRC.contains("constexpr int TILE = 8, GROUP = 16;"));
    }

    /// Every layout with a gate and without one, and with the second product or without it, by its own numbers; and what the units or the kernels do not have is left to the products there were.
    #[test]
    fn a_layer_is_taken_by_its_layout_its_widths_and_its_activation() {
        let relu = Act::Relu2;
        let gate = Act::SwiGlu { limit: None };
        for (at, tag) in LAYOUTS.into_iter().enumerate() {
            let (up, both, down) = (pack(tag, 48 * 512, 1280), pack(tag, 48 * 1024, 1280), pack(tag, 48 * 1280, 512));
            let want = Layer { layout: at, experts: 48, hidden: 1280, inter: 512, gated: false, second: true };
            assert_eq!(layer(&up, Some(&down), 48, 512, &relu), Some(want));
            assert_eq!(layer(&up, None, 48, 512, &relu), Some(Layer { second: false, ..want }));
            assert_eq!(layer(&both, Some(&down), 48, 512, &gate), Some(Layer { gated: true, ..want }));
            assert_eq!(layer(&up, Some(&down), 48, 512, &gate), None, "a first matrix with no gate's rows");
            assert_eq!(layer(&both, Some(&down), 48, 512, &Act::GeGluErf), None, "an activation the kernels do not have");
            assert_eq!(layer(&up, Some(&down), 0, 512, &relu), None);
        }
        let twelve = |rows: usize, cols: usize, exc: u64| Pack { words: Words::Twelve { exc, exc_base: 32, sym: [58, 0, 0, 0] }, ..pack(0, rows, cols) };
        let want = Layer { layout: LOSSLESS, experts: 48, hidden: 1280, inter: 512, gated: false, second: true };
        assert_eq!(layer(&twelve(48 * 512, 1280, 16), Some(&twelve(48 * 1280, 512, 16)), 48, 512, &relu), Some(want));
        assert_eq!(layer(&twelve(48 * 512, 1280, 20), None, 48, 512, &relu), None, "exceptions no copy may start from");
        assert_eq!(layer(&twelve(48 * 512, 1280, 16), Some(&pack(INT4_TAG, 48 * 1280, 512)), 48, 512, &relu), None, "two layouts");
        let (up, other) = (pack(INT5_TAG, 48 * 512, 1280), pack(INT4_TAG, 48 * 1280, 512));
        assert_eq!(layer(&up, Some(&other), 48, 512, &relu), None, "two layouts");
        assert_eq!(layer(&pack(glyd_gpu::pack::FP4_TAG, 48 * 512, 1280), None, 48, 512, &relu), None, "a layout the kernels do not read");
        // (two stages, where four are in flight; the first product alone has no second one's)
        let (up, down) = (pack(INT4_TAG, 48 * 256, 1280), pack(INT4_TAG, 48 * 1280, 256));
        assert!(layer(&up, Some(&down), 48, 256, &relu).is_none() && layer(&up, None, 48, 256, &relu).is_some());
    }

    /// A whole Hopper GPU's calls of a round's rows, from as many as are worth the launch, and no other GPU's; a call whose plan has no room in the memory a launch has without asking keeps the products there were.
    #[test]
    fn a_rounds_rows_on_a_whole_hopper_gpu_take_it() {
        let gated = Layer { layout: 0, experts: 256, hidden: 2048, inter: 512, gated: true, second: true };
        let plain = Layer { layout: 0, experts: 128, hidden: 2688, inter: 1856, gated: false, second: false };
        let from = |l: Layer, k: usize| *rows_of(H100.0, H100.1, &l, k).unwrap().start();
        assert_eq!(rows_of(H100.0, H100.1, &gated, 8), Some(65..=255));
        // (at five bits and at six the older launch is not there)
        let small = Layer { experts: 48, hidden: 1280, ..gated };
        // (four bits: up to where the older launch of many rows begins, at 12 pairs an expert)
        assert_eq!(rows_of(H100.0, H100.1, &small, 4), Some(65..=143));
        assert_eq!(rows_of(H100.0, H100.1, &Layer { second: false, ..small }, 4).map(|r| *r.end()), Some(255));
        assert_eq!(rows_of(H100.0, H100.1, &Layer { layout: 1, ..small }, 4).map(|r| *r.end()), Some(255));
        assert_eq!([1, 2].map(|layout| [from(Layer { layout, ..gated }, 8), from(Layer { layout, ..small }, 4)]), [[17, 17]; 2]);
        assert_eq!([0, 1, 2, LOSSLESS].map(|layout| from(Layer { layout, ..plain }, 6)), [2, 2, 33, 33]);
        assert_eq!(from(Layer { second: true, ..plain }, 6), 2);
        // (never one row, however much it reads, and a small layer later)
        assert_eq!([from(Layer { hidden: 7168, inter: 4096, ..plain }, 8), from(Layer { hidden: 1088, inter: 896, ..plain }, 4)], [2, 13]);
        assert_eq!(from(Layer { layout: 1, experts: 48, hidden: 1280, inter: 512, ..gated }, 2), 26);
        assert_eq!(rows_of(H100.0, 113, &plain, 6), None, "a slice of one");
        for (cc, name) in [((8, 9), "NVIDIA L40S"), ((8, 9), "NVIDIA GeForce RTX 4080 SUPER"), ((10, 0), "NVIDIA B200"), ((12, 0), "NVIDIA GeForce RTX 5090")] {
            assert_eq!(rows_of(crate::fold::gpu_code(cc, name), 142, &plain, 6), None, "{name}");
        }
        assert!(holds(&gated, (255, 8)) && holds(&plain, (255, 6)) && holds(&plain, (1, 1)));
        assert!(!holds(&gated, (256, 8)) && !holds(&gated, (0, 8)) && !holds(&gated, (1, 33)));
        let many = Layer { experts: 512, ..plain };
        assert!(holds(&many, (128, 22)) && !holds(&many, (255, 22)));
    }

    /// What tells the child below that it is one, and what it says at its end (a run of no test at all ends well too).
    const CHILD: &str = "GLYD_EXPERTS_TILE_CHILD";
    const HELD: &str = "the experts' launch: held in every layout";

    /// The child of the test below, on the driver played: something opens the GPU as a family's loader does that makes up its tables there, then the model's engine opens it, and a call of each layout is asked for.
    #[test]
    fn child_with_a_loader_before_the_engine() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        driver::play();
        let open = || Dev::new_of(0, &driver::KERNELS).unwrap();
        // (in this order: the modules' numbers are 1 and 2)
        let (_loader, engine) = (open(), open());
        let tile = ExpertsTile::load(&engine).unwrap();
        let twelve = |rows: usize, cols: usize| Pack { words: Words::Twelve { exc: 16, exc_base: 32, sym: [58, 0, 0, 0] }, ..pack(0, rows, cols) };
        let act = Act::SwiGlu { limit: None };
        let call = |tile: &ExpertsTile, dev: &Dev, at: usize| {
            let of = |rows: usize, cols: usize| if at == LOSSLESS { twelve(rows, cols) } else { pack(LAYOUTS[at], rows, cols) };
            let (up, down) = (of(48 * 1024, 1280), of(48 * 1280, 512));
            let layer = layer(&up, Some(&down), 48, 512, &act).unwrap();
            assert_eq!(layer.layout, at);
            let c = Call { up: &up, down: Some(&down), layer, act, t: 32, k: 4, x: 0, ids: 0, wts: 0, plan: 0, board: 0, a: 0, slots: 0, y: 0 };
            // SAFETY: the driver played runs no kernel, so nothing is read or written at the addresses.
            unsafe { tile.run(dev.stream, &c) }
        };
        for at in 0..NAMES.len() {
            if let Err(e) = call(&tile, &engine, at) {
                panic!("{} is refused where a loader opened the GPU before the engine: {}", NAMES[at], e.msg);
            }
            let last = driver::launched().pop().expect("a launch");
            assert_eq!(last, driver::Launched { module: 2, name: NAMES[at].to_string(), smem: SHARED[at] }, "the launch is of the engine's own module");
        }
        // (the driver played does refuse: the same kernels of one more module, which nothing allowed their shared memory)
        let other = open();
        let bare = ExpertsTile {
            plan: other.typed().unwrap(),
            tile: [
                other.by_args::<kt::experts_tile_int4>().unwrap(),
                other.by_args::<kt::experts_tile_int5>().unwrap(),
                other.by_args::<kt::experts_tile_int6>().unwrap(),
            ],
            lossless: other.by_args::<kt::experts_tile_lossless>().unwrap(),
        };
        for at in 0..NAMES.len() {
            let e = call(&bare, &other, at).expect_err("a launch with more shared memory than its kernel was allowed");
            assert!(e.msg.contains("cuLaunchKernel: invalid argument (1)"), "{}", e.msg);
        }
        println!("{HELD}");
    }

    /// Some families' loaders make up tables on the GPU, and so open it, before the model's engine does. An allowance of shared memory is one module's: the launch has to have it in the engine's own module, or the GPU refuses
    /// it at the first round of replies. In a process of its own, whose driver is played: this one's stays the computer's.
    #[test]
    fn a_loader_that_opened_the_gpu_before_the_engine_leaves_the_launch_its_shared_memory() {
        if crate::vendor::amd() {
            // (a program with AMD's kernels alone: this launch is Hopper's)
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "experts_tile::tests::child_with_a_loader_before_the_engine", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .env_remove("GLYD_BACKEND")
            .output()
            .unwrap();
        let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(HELD), "the experts' launch with the GPU opened before the engine: {said}");
    }
}
