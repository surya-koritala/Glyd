//! The experts of a layer in one launch (kernels/experts.cu): both products of every chosen expert, the activation between them and each token's weighted sum, for any layer whose
//! two stacks are in the four-bit block layout. Two forms: one for a decode step's few rows (`Form::Few`; how few is a matter of the GPU: `few`), one for a pass of many (`Form::Many`: a
//! prompt's, or many users' steps at once). A small launch before either makes the board its blocks take their work from. What they write is what the step products (`fold::moe` twice and their sum) write, bit for bit:
//! the activation's rows in the plan's order and the tokens' sums. (Each pair's weighted row too, which `Form::Many` keeps in an order of its own.)
//!
//! (A round of many users on Hopper has another launch, whose bits are its own: `experts_tile`.)
//!
//! `glyd-engine expertsbench [--rows 1,4,8,16] [--shapes all|NAME,...] [--reps N (200)] [--mb N (2000)] [--no-speed]` (a development build's) holds both to the step products' bits on
//! random layers, then times a layer's experts both ways; `expertsbench beside [--rows 1,4]` holds the shared expert in the same launch to its own launches' bits and times both; `expertsbench launches [--rows 64,256,1024,2048] [--skew 0,1]` says where a pass's time goes, launch by launch, before and after.

use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;
use glyd_gpu::pack::INT4_TAG;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

/// The most rows of `Form::Few`. (A unit has 8 pairs of an expert at most, so an expert many rows choose is read once for each 8 of them.) On an L40S `Form::Many` was
/// the slower at 4 and 8 rows, so that a decode step keeps a kernel of its own.
pub const ROWS: usize = 16;
/// The same on Hopper, for the steps of many users, each with its guesses. Past `ROWS` rows a processor holds four blocks of `Form::Few` there and not two (kernels/experts.cu: experts_core4_int4).
/// From 24 rows on that was the faster beside the step products, and took less energy; up to 16 rows two blocks are clearly the faster on some layers (an H100 PCIe, 2026-12-25, four
/// layers' shapes, even choices and uneven ones, each launch held on the card for some seconds).
const ROWS_HOPPER: usize = 64;
/// The processors of a Hopper GPU from which that is so, and from which it takes one launch at all: a whole one's. A slice of one has fewer, was not measured, and keeps the step products.
const SMS_HOPPER: i64 = 114;
/// The most pairs an expert, on average over a layer's experts, of such a call: as far as four blocks were the faster on every layer. (With 8, where every expert has a whole unit of pairs in each of
/// the step products' groups, they were not.)
const PAIRS_AN_EXPERT_FOUR: usize = 6;
/// The pairs an expert, on average over a layer's experts, below which a pass of many rows takes `Form::Many`: as far as it was measured, and faster (up to 64 pairs an expert on 256
/// experts of 2048 by 512 and 171 on 48 of 1280 by 512, both at 2,048 rows, even choices and uneven ones). Measured on an RTX 4080 SUPER and an L40S, not derived from their properties.
const PAIRS_AN_EXPERT: usize = 172;
/// The same on an L4: where the step products' first goes to their prompt kernel, which unpacks a weight once for 128 pairs. Up to there one launch was the faster at every count
/// measured; past it the slower at 107 pairs an expert spread evenly, and the faster at 107 uneven ones, 128 and 171 (whole layers, 48 experts of 1280 by 512).
const PAIRS_AN_EXPERT_L4: usize = crate::fold::MOE_PROMPT_FROM[0] as usize;
/// The same on Hopper, as far as it was measured there (an H100 PCIe, 2026-12-25, up to 85 pairs an expert on 48 experts of 1280 by 512 and 64 on 256 of 2048 by 512), and the pairs an expert from
/// which it is so. Below them, from 17 rows on, the step products are the faster there: a processor holds more of the small blocks they are cut into (`fold::moe_groups`) than of these. (Up to
/// `ROWS_HOPPER` rows and `PAIRS_AN_EXPERT_FOUR` pairs an expert `Form::Few` is faster than either.)
const PAIRS_AN_EXPERT_HOPPER: std::ops::Range<usize> = 12..crate::fold::MOE_PROMPT_FROM[0] as usize;
/// The shared memory of a block of `Form::Many`'s launch beside its own arrays: its sums (kernels/experts.cu: `part`, 8 of 64 rows by 24 pairs, fp32).
const MANY_SHARED: u32 = 8 * 64 * 24 * 4;
/// The matrix rows of a unit of `Form::Many`'s second product: a layer's width is a multiple of it.
const MANY_ROWS: usize = 128;
/// The most pairs of a call of few rows (a pair: a row and one of its choices), which the tables in a block's shared memory have room for.
const PAIRS: usize = 512;
/// The shared memory a launch may ask for with no more said (CUDA's own limit for a kernel nobody allowed more), which the plan's keeps to.
const PLAIN_SHARED: u32 = 48 << 10;
/// The pairs of an expert a unit of `Form::Few` has at the most (kernels/experts.cu: GROUP).
const GROUP: i32 = 8;
/// A block's threads.
const THREADS: u32 = 256;

/// The kernel a call takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// few rows (`few`)
    Few,
    /// more
    Many,
}

/// The kernels, and the launches that make their boards.
pub struct ExpertsCore {
    plan: crate::kt::experts_plan,
    few: crate::kt::experts_core_int4,
    /// `few` with four blocks a processor, for more than `ROWS` rows
    four: crate::kt::experts_core4_int4,
    /// `few` with the layer's shared expert (`Beside`)
    both: crate::kt::experts_both_int4,
    board: crate::kt::experts_board,
    many: crate::kt::experts_many_int4,
}

/// A check's choice for the shared expert beside the experts (`force_both`), as `FORCE`, and the calls that took both in one launch (`joined`).
static BOTH: AtomicI32 = AtomicI32::new(0);
static JOINED: AtomicU64 = AtomicU64::new(0);

/// How a check has a layer's shared expert computed: None the rule's choice, Some(false) by its own launches, Some(true) in the experts' wherever that takes it.
pub fn force_both(both: Option<bool>) {
    BOTH.store(both.map_or(0, |b| 1 + b as i32), Ordering::Relaxed);
}

/// The calls that took the shared expert in the experts' launch so far (a graph's once, when it is captured).
pub fn joined() -> u64 {
    JOINED.load(Ordering::Relaxed)
}

/// Whether a layer's shared expert goes into the experts' launch where that takes it, the same bits: on the GPUs where it was timed and is the faster at 1 to 16 rows, the largest Ada chip's (`fold::by_chip`). A check, or a
/// development build's GLYD_ENGINE_EXPERTS_BOTH, has it so wherever it can run (1) or nowhere (0). (`plant`: with its output a quarter larger, a fault that a comparison of replies has to see.)
pub(crate) fn both_wanted() -> bool {
    match (BOTH.load(Ordering::Relaxed), both_asked()) {
        (0, None) => crate::fold::by_chip().unwrap_or(false),
        (0, Some(asked)) => asked,
        (f, _) => f == 2,
    }
}

/// A development build's GLYD_ENGINE_EXPERTS_BOTH.
fn both_asked() -> Option<bool> {
    crate::tune!("GLYD_ENGINE_EXPERTS_BOTH").as_deref().map(|v| matches!(v, "1" | "plant"))
}

/// A check's choice for the process (`force`): 0 the rule's, 1 never one launch, 2 wherever it can run.
static FORCE: AtomicI32 = AtomicI32::new(0);
/// The calls that took one launch (`taken`).
static TAKEN: AtomicU64 = AtomicU64::new(0);
/// How a check has the experts computed, whatever the GPU and the pairs: None the rule's choice, Some(false) the step products, Some(true) one launch wherever it can run.
pub fn force(one: Option<bool>) {
    FORCE.store(one.map_or(0, |o| 1 + o as i32), Ordering::Relaxed);
}

/// The calls that took one launch so far (a graph's once, when it is captured): a check's proof of what ran.
pub fn taken() -> u64 {
    TAKEN.load(Ordering::Relaxed)
}

/// What a check says where a development build was asked for one launch at every call that can take it (GLYD_ENGINE_EXPERTS_ONE=1) and no call did: a comparison of the two ways, or a list of words by the one,
/// would have judged nothing.
pub fn asked_and_never_ran() -> Option<&'static str> {
    if joined() == 0 && both_asked() == Some(true) {
        return Some("GLYD_ENGINE_EXPERTS_BOTH=1 asks for a layer's shared expert in its experts' launch, and no call took it");
    }
    (taken() == 0 && forced() == Some(true)).then_some("GLYD_ENGINE_EXPERTS_ONE=1 asks for a layer's experts in one launch, and no call took it")
}

/// `force`'s choice, or a development build's GLYD_ENGINE_EXPERTS_ONE (0: never, 1: wherever it can run).
fn forced() -> Option<bool> {
    match FORCE.load(Ordering::Relaxed) {
        0 => crate::tune!("GLYD_ENGINE_EXPERTS_ONE").and_then(|v| v.parse::<i32>().ok()).map(|v| v != 0),
        f => Some(f == 2),
    }
}

/// Whether a check, or a development build's switch, has the experts computed by the step products alone.
pub(crate) fn never() -> bool {
    forced() == Some(false)
}

/// The pairs an expert with which a GPU of this code (`fold::gpu_code`) takes a pass of many rows in one launch; None: a class it was not measured on, which keeps the step products for
/// few rows and many. Measured: GeForce Ada (an RTX 4080 SUPER), an L4, an L40S and a whole Hopper GPU of `sms` processors (an H100 PCIe; a slice of one keeps the step products).
pub(crate) fn pairs_an_expert(code: i64, sms: i64) -> Option<std::ops::Range<usize>> {
    use crate::fold::{generation, ADA, GEFORCE, HOPPER, L4, L40S};
    match code {
        _ if generation(code) == HOPPER => (sms >= SMS_HOPPER).then_some(PAIRS_AN_EXPERT_HOPPER),
        _ if [GEFORCE + ADA, L40S + ADA].contains(&code) => Some(0..PAIRS_AN_EXPERT),
        _ if code == L4 + ADA => Some(0..PAIRS_AN_EXPERT_L4),
        _ => None,
    }
}

/// Whether a call of `t` rows of `k` choices is one of few rows on a GPU of this code (`fold::gpu_code`) and so many processors.
pub(crate) fn few(code: i64, sms: i64, experts: usize, (t, k): (usize, usize)) -> bool {
    use crate::fold::{generation, HOPPER};
    t <= ROWS || (generation(code) == HOPPER && sms >= SMS_HOPPER && t <= ROWS_HOPPER && t * k <= PAIRS_AN_EXPERT_FOUR * experts)
}

/// Whether a call is one of few rows on the current GPU. A development build's GLYD_ENGINE_EXPERTS_FOUR=0 leaves the steps of more than `ROWS` rows to the step products, as they were.
fn few_here(experts: usize, (t, k): (usize, usize)) -> Result<bool> {
    if t <= ROWS {
        return Ok(true);
    }
    if crate::tune!("GLYD_ENGINE_EXPERTS_FOUR").as_deref() == Some("0") {
        return Ok(false);
    }
    Ok(few(crate::fold::this_gpu()?, crate::fold::sm_count()?, experts, (t, k)))
}

/// `pairs_an_expert` for replies that are `exact` or not. On Hopper exact replies keep the step products: one launch writes the same bits, but they are what those replies had there before it, and
/// `--exact-replies` promises the kernels a GPU had.
pub(crate) fn pairs_for(code: i64, sms: i64, exact: bool) -> Option<std::ops::Range<usize>> {
    pairs_an_expert(code, sms).filter(|_| !(exact && crate::fold::generation(code) == crate::fold::HOPPER))
}

/// The code whose times a GPU's choice goes by: an L40S's where it takes its choices by its chip (`fold::by_chip`), else its own.
pub(crate) fn code_with(code: i64, by_chip: bool) -> i64 {
    if by_chip {
        crate::fold::L40S + crate::fold::ADA
    } else {
        code
    }
}

/// `pairs_for` the current GPU.
fn pairs_here() -> Result<Option<std::ops::Range<usize>>> {
    Ok(pairs_for(code_with(crate::fold::this_gpu()?, crate::fold::by_chip()?), crate::fold::sm_count()?, crate::dynamic::exact()))
}

/// Whether the current GPU is of a class the kernels of this file, and the router's for many tokens, were measured on (or a check asks for them: `force`).
pub(crate) fn measured() -> Result<bool> {
    Ok(match forced() {
        Some(f) => f,
        None => pairs_here()?.is_some(),
    })
}

/// The shared memory a block of `Form::Few`'s plan takes (kernels/experts.cu: experts_plan): the experts' counts, the pairs' ids and the plan.
fn plan_shared(experts: usize, pairs: usize) -> u32 {
    (experts.div_ceil(2) * 8 + pairs * 8 + (2 + 2 * experts + pairs) * 4) as u32
}

/// The shared memory a block of `Form::Few`'s second launch takes beside its own arrays: its 8 warps' decodes (glib::S2_BYTES each) and the tables of the pairs (a group, a place, an
/// expert and a weight a pair).
fn core_shared(pairs: usize) -> u32 {
    (8 * 1040 + pairs * (16 + 4 + 4 + 4)) as u32
}

/// A layer's call: its stacks (experts end to end: [experts 2 inter, hidden], the gate's rows and then the up's an expert, and [experts hidden, inter]), the activation (1 SiLU,
/// 2 GELU), `t` rows of `k` choices, and the device addresses of what is read (x bf16 [t, hidden], ids int64 [t, k], wts fp32 [t, k]) and written.
pub struct Call<'a> {
    pub up: &'a Pack,
    pub down: &'a Pack,
    pub experts: usize,
    pub act: i64,
    pub t: usize,
    pub k: usize,
    pub x: u64,
    pub ids: u64,
    pub wts: u64,
    /// int32 [2 + 2 experts + pairs]: `Lib::moe_way`'s plan
    pub plan: u64,
    /// int32 [`board_ints`]
    pub board: u64,
    /// bf16 [pairs, inter], in the plan's order
    pub a: u64,
    /// fp32 [pairs, hidden]: room for each pair's weighted row (`Form::Many` in an order of its own)
    pub slots: u64,
    /// bf16 [t, hidden]
    pub y: u64,
}

/// The shared expert's part of a launch (kernels/experts.cu `BesideArgs`, field for field).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BesideArgs {
    up: u64,
    up_scales: u64,
    down: u64,
    down_scales: u64,
    gate: u64,
    a: u64,
    g: u64,
    y: u64,
    inter: i32,
    act: i32,
    limit: f32,
    scale: f32,
}

/// The layer's shared expert as part of the call (kernels/experts.cu: Beside): its two matrices ([2 inter, hidden] and [hidden, inter]), its activation (1 SiLU, 2 GELU, and the limit:
/// infinity for none), its gate's weights (bf16 [hidden]; 0: it has none), its output's factor, and the device addresses of what is written.
pub struct Beside<'a> {
    pub up: &'a Pack,
    pub down: &'a Pack,
    pub act: (i32, f32),
    pub gate: u64,
    pub scale: f32,
    /// bf16 [t, inter]
    pub a: u64,
    /// fp32 [t]
    pub g: u64,
    /// bf16 [t, hidden]
    pub y: u64,
}

impl Beside<'_> {
    /// Whether the launch of `call` takes this shared expert too: a decode step's few rows, its matrices in the experts' layout, and both of its products the library's step product with K cut as the kernel cuts it
    /// (`even`: where replies are exact): the first in four parts of 32 steps, the second whole. Any other cut adds a row's terms in another order, and the bits would be others. (Hopper has products of its own there.)
    pub fn joins(&self, call: &Call, even: bool) -> Result<bool> {
        if !self.fits(call) || crate::fold::hopper_gpu()? || ExpertsCore::form(call.up, call.down, call.experts, call.act, (call.t, call.k))? != Some(Form::Few)
        {
            return Ok(false);
        }
        let parts = |p: &Pack| crate::fold::step_parts(p, call.t as i64, even);
        Ok(parts(self.up)? == Some(4) && parts(self.down)? == Some(1))
    }

    /// `joins` as far as the shapes, the layouts and the rows say.
    fn fits(&self, call: &Call) -> bool {
        let Some((h, _)) = shape(call.up, call.down, call.experts) else { return false };
        let v = self.down.cols;
        let whole = v > 0 && v % 64 == 0 && self.up.rows == 2 * v && self.up.cols == h as i64 && self.down.rows == h as i64;
        int4(self.up) && int4(self.down) && whole && h == 16 * 4 * 32 && (1..=ROWS).contains(&call.t)
    }
}

/// The int32 words of the board of a call of `t` rows of `k` choices, in either form (kernels/experts.cu: Board).
pub fn board_ints(t: usize, k: usize, hidden: usize) -> usize {
    64 + 5 * t * k + t + t * (hidden / 64) + t.div_ceil(GROUP as usize)
}

/// Whether a matrix is in the four-bit block layout.
fn int4(p: &Pack) -> bool {
    matches!(p.words, Words::Tiered { tiers, .. } if tiers[0] >> 24 == INT4_TAG)
}

/// The hidden width and the experts' inner one of two stacks this launch takes: the four-bit block layout, whole experts, 64-row blocks. None: the step products'.
pub fn shape(up: &Pack, down: &Pack, experts: usize) -> Option<(usize, usize)> {
    let (e, h, i) = (experts as i64, up.cols, down.cols);
    let fits = e > 0 && h > 0 && i > 0 && h % 64 == 0 && i % 64 == 0 && up.rows == e * 2 * i && down.rows == e * h;
    (int4(up) && int4(down) && fits).then_some((h as usize, i as usize))
}

impl ExpertsCore {
    /// The kernels in the current context's module.
    pub fn load() -> Result<ExpertsCore> {
        Ok(ExpertsCore {
            plan: crate::dev::here()?,
            few: crate::dev::here()?,
            four: crate::dev::here()?,
            both: crate::dev::here()?,
            board: crate::dev::here()?,
            many: crate::dev::here()?,
        })
    }

    /// The blocks of a form's launch the GPU holds at once, for a call of `t` rows and `pairs` pairs. (A kernel is allowed the largest call's shared memory at every size asked for: the allowance is
    /// the kernel's, so that a smaller one set after it would refuse the larger calls to come.)
    fn blocks(form: Form, t: usize, pairs: usize) -> Result<usize> {
        use crate::dev::Typed;
        let (a_sm, sms) = match form {
            Form::Few => {
                let name = if t > ROWS { crate::kt::experts_core4_int4::NAME } else { crate::kt::experts_core_int4::NAME };
                crate::fold::per_sm_most(name, THREADS, core_shared(pairs), core_shared(PAIRS))?
            }
            Form::Many => crate::fold::per_sm_most(crate::kt::experts_many_int4::NAME, THREADS, MANY_SHARED, MANY_SHARED)?,
        };
        Ok((a_sm * sms) as usize)
    }

    /// The form that can take a call: `shape`'s stacks, a fused activation, and products whose K the step products leave whole (few experts of few rows: they split it over blocks, and the
    /// parts' sum has another order). None: the step products alone.
    pub fn form(up: &Pack, down: &Pack, experts: usize, act: i64, (t, k): (usize, usize)) -> Result<Option<Form>> {
        let Some((h, i)) = shape(up, down, experts) else { return Ok(None) };
        let form = if few_here(experts, (t, k))? { Form::Few } else { Form::Many };
        let fits = match form {
            Form::Few => t * k <= PAIRS && plan_shared(experts, t * k) <= PLAIN_SHARED,
            Form::Many => h.is_multiple_of(MANY_ROWS) && t * k <= i32::MAX as usize / (h / 64 + i / 64),
        };
        let whole = t * k > 0 && fits && matches!(act, 1 | 2) && !crate::dev::smem64();
        Ok((whole && crate::fold::moe_whole_k(experts, i / 64, h)? && crate::fold::moe_whole_k(experts, h / 64, i)?).then_some(form))
    }

    /// The form a step's call takes: `form`'s where it was measured to be the faster (`pairs_an_expert`).
    pub fn choice(up: &Pack, down: &Pack, experts: usize, act: i64, (t, k): (usize, usize)) -> Result<Option<Form>> {
        let wanted = match forced() {
            Some(f) => f,
            None => {
                let few = few_here(experts, (t, k))?;
                pairs_here()?.is_some_and(|pairs| few || (pairs.start * experts..pairs.end * experts).contains(&(t * k)))
            }
        };
        if wanted {
            ExpertsCore::form(up, down, experts, act, (t, k))
        } else {
            Ok(None)
        }
    }

    /// The layer's experts and its shared expert in one launch, queued on `s`: what `run`, the shared expert's two products, its activation, its gate and its add write.
    ///
    /// # Safety
    /// As `run`, and `b.joins(c)`.
    pub unsafe fn run_both(&self, s: Stream, c: &Call, b: &Beside) -> Result<()> {
        use crate::dev::Typed;
        let Some((h, i)) = shape(c.up, c.down, c.experts).filter(|_| b.fits(c)) else {
            return err(format!("the experts' one launch does not take {} rows of {} choices over {} experts with their shared expert", c.t, c.k, c.experts));
        };
        let words = |p: &Pack| match p.words {
            Words::Tiered { blocks, .. } => Ok(blocks),
            _ => err("the experts' one launch takes the block words of the four-bit layout"),
        };
        let (pairs, v) = (c.t * c.k, b.down.cols as usize);
        let (a_sm, sms) = crate::fold::per_sm_most(crate::kt::experts_both_int4::NAME, THREADS, core_shared(pairs), core_shared(PAIRS))?;
        let units = pairs * (i / 64 + h / 64) + c.t.div_ceil(GROUP as usize) * (v / 64 + h / 64);
        let blocks = ((a_sm * sms) as usize).min(units) as u32;
        let (e, t, k, h, i, act) = (c.experts as i32, c.t as i32, c.k as i32, h as i32, i as i32, c.act as i32);
        TAKEN.fetch_add(1, Ordering::Relaxed);
        JOINED.fetch_add(1, Ordering::Relaxed);
        let planted = crate::tune!("GLYD_ENGINE_EXPERTS_BOTH").as_deref() == Some("plant");
        let beside = BesideArgs {
            up: b.up.data,
            up_scales: words(b.up)?,
            down: b.down.data,
            down_scales: words(b.down)?,
            gate: b.gate,
            a: b.a,
            g: b.g,
            y: b.y,
            inter: v as i32,
            act: b.act.0,
            limit: b.act.1,
            scale: if planted { 1.25 * b.scale } else { b.scale },
        };
        launch!(self.plan, [1, 1, 1], [32, 1, 1], smem plan_shared(c.experts, pairs), s; c.ids, t, k, e, h, GROUP, c.plan, c.board, c.y)?;
        launch!(self.both, [blocks, 1, 1], [THREADS, 1, 1], smem core_shared(pairs), s;
            c.up.data, words(c.up)?, c.down.data, words(c.down)?, e, h, i, t, k, act, c.ids, c.plan, c.board, c.x, c.wts, c.a, c.slots, c.y, beside)
    }

    /// The layer's experts queued on `s`.
    ///
    /// # Safety
    /// Live device buffers of the sizes `Call` says, the board alone in use by this call; the context of `load` is current.
    pub unsafe fn run(&self, s: Stream, c: &Call) -> Result<()> {
        let (Some((h, i)), Some(form)) = (shape(c.up, c.down, c.experts), ExpertsCore::form(c.up, c.down, c.experts, c.act, (c.t, c.k))?) else {
            return err(format!("the experts' one launch does not take {} rows of {} choices over {} experts, activation {}", c.t, c.k, c.experts, c.act));
        };
        let (Words::Tiered { blocks: up_scales, .. }, Words::Tiered { blocks: down_scales, .. }) = (&c.up.words, &c.down.words) else {
            return err("the experts' one launch takes the block words of the four-bit layout");
        };
        let pairs = c.t * c.k;
        // (a block for every unit at most: a group of pairs has a unit for each 64 rows of its two products, and there are as many groups as pairs where all have experts of their own)
        let blocks = ExpertsCore::blocks(form, c.t, pairs)?.min(pairs * (i / 64 + h / 64)) as u32;
        let (e, t, k, h, i, act) = (c.experts as i32, c.t as i32, c.k as i32, h as i32, i as i32, c.act as i32);
        TAKEN.fetch_add(1, Ordering::Relaxed);
        match form {
            Form::Few => {
                launch!(self.plan, [1, 1, 1], [32, 1, 1], smem plan_shared(c.experts, pairs), s; c.ids, t, k, e, h, GROUP, c.plan, c.board, c.y)?;
                if c.t > ROWS {
                    launch!(self.four, [blocks, 1, 1], [THREADS, 1, 1], smem core_shared(pairs), s;
                        c.up.data, *up_scales, c.down.data, *down_scales, e, h, i, t, k, act, c.ids, c.plan, c.board, c.x, c.wts, c.a, c.slots, c.y)
                } else {
                    launch!(self.few, [blocks, 1, 1], [THREADS, 1, 1], smem core_shared(pairs), s;
                        c.up.data, *up_scales, c.down.data, *down_scales, e, h, i, t, k, act, c.ids, c.plan, c.board, c.x, c.wts, c.a, c.slots, c.y)
                }
            }
            Form::Many => {
                crate::fold::moe_way(c.ids, pairs as i64, c.experts as i64, c.plan, s)?;
                launch!(self.board, [1, 1, 1], [THREADS, 1, 1], s; c.ids, t, k, e, h, c.plan, c.board, c.y)?;
                launch!(self.many, [blocks, 1, 1], [THREADS, 1, 1], smem MANY_SHARED, s;
                    c.up.data, *up_scales, c.down.data, *down_scales, e, h, i, t, k, act, c.ids, c.plan, c.board, c.x, c.wts, c.a, c.slots, c.y)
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
    use crate::dev::{Buf, Dev, Timer};
    use crate::ffi::{Error, Lib};
    use crate::gpu_ops::GpuOps;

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
    }

    /// The layers timed: two families' published shapes (experts, hidden, inner width, choices a token).
    const SHAPES: [(&str, usize, usize, usize, usize); 2] = [("256x2048x512", 256, 2048, 512, 8), ("48x1280x512", 48, 1280, 512, 4)];
    /// The layers whose bits are held: experts, hidden, inner width, choices, activation. Row blocks that fill a second unit and that do not, ranges of K that are whole and
    /// that are not, a token that takes every expert.
    const CHECKS: [(usize, usize, usize, usize, i64); 8] = [
        (256, 512, 256, 8, 1),
        (48, 1280, 512, 4, 1),
        (128, 704, 192, 8, 2),
        (64, 576, 320, 6, 1),
        (32, 1088, 448, 1, 2),
        (40, 2048, 512, 2, 1),
        (36, 640, 128, 3, 2),
        (72, 256, 64, 7, 1),
    ];

    /// A stack of experts on the device.
    struct Stack {
        _bufs: [Buf; 2],
        pack: Pack,
    }

    /// `r`: random codes and scales (bf16 of 2^-7 to 2^-5); none: one byte's pattern, for a time alone.
    fn stack(dev: &Dev, experts: usize, rows: usize, cols: usize, r: Option<&mut Rng>) -> Result<Stack> {
        let (n, m) = (experts * rows * cols / 2, experts * rows * cols / 16);
        let (data, scales) = (Buf::new(n)?, Buf::new(m)?);
        match r {
            Some(r) => {
                data.write(0, &(0..n / 8).map(|_| r.next()).collect::<Vec<u64>>())?;
                scales.write(0, &(0..m / 2).map(|_| (r.next() >> 40) as u16 & 0xff | 120 << 7).collect::<Vec<u16>>())?;
            }
            None => {
                data.fill_async(0xA5, dev.stream)?;
                scales.fill_async(0x3C, dev.stream)?;
                dev.sync()?;
            }
        }
        let pack = Pack {
            data: data.ptr,
            words: Words::Tiered { blocks: scales.ptr, block_base: 0, tiers: [INT4_TAG << 24, 0, 0] },
            rows: (experts * rows) as i64,
            cols: cols as i64,
        };
        Ok(Stack { _bufs: [data, scales], pack })
    }

    /// A call's choices: every token's experts drawn evenly, the same ones for every token, or drawn evenly with some routed to no expert (one token wholly).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Choice {
        Even,
        Same,
        Holes,
    }

    fn choices(r: &mut Rng, how: Choice, experts: usize, t: usize, k: usize) -> Vec<i64> {
        let mut ids = Vec::with_capacity(t * k);
        for tok in 0..t {
            let mut row: Vec<i64> = Vec::with_capacity(k);
            while row.len() < k {
                let e = if how == Choice::Same { (row.len() * 5 + 1) % experts } else { r.below(experts) } as i64;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            if how == Choice::Holes {
                row.iter_mut().for_each(|e| {
                    if tok == 1 || r.below(4) == 0 {
                        *e = -1;
                    }
                });
            }
            ids.extend(row);
        }
        ids
    }

    /// What one way of a call writes, and the buffers it needs.
    struct Out {
        plan: Buf,
        board: Buf,
        a: Buf,
        slots: Buf,
        y: Buf,
    }

    impl Out {
        fn new(experts: usize, h: usize, i: usize, t: usize, k: usize) -> Result<Out> {
            let p = t * k;
            Ok(Out {
                plan: Buf::zeroed((2 + 2 * experts + p) * 4)?,
                board: Buf::zeroed(board_ints(t, k, h) * 4)?,
                a: Buf::new(p * i * 2)?,
                slots: Buf::new(p * h * 4)?,
                y: Buf::new(t * h * 2)?,
            })
        }

        /// Every byte the same, not a value a product makes: what a kernel leaves unwritten is seen.
        fn blank(&self, s: Stream) -> Result<()> {
            [&self.a, &self.slots, &self.y].into_iter().try_for_each(|b| b.fill_async(0xFF, s))
        }

        /// The activation's rows and the weighted rows of the pairs that have an expert, and the sums.
        fn read(&self, held: usize) -> Result<(Vec<u16>, Vec<u32>, Vec<u16>)> {
            let (mut a, mut w, mut y) = (vec![0u16; held], vec![0u32; self.slots.bytes / 4], vec![0u16; self.y.bytes / 2]);
            self.a.read(0, &mut a)?;
            self.slots.read(0, &mut w)?;
            self.y.read(0, &mut y)?;
            Ok((a, w, y))
        }
    }

    /// A layer's experts by the launches a step makes today: the plan, the two step products, their sum.
    unsafe fn steps(lib: &Lib, s: Stream, c: &Call, h: usize) -> Result<()> {
        let (e, t, k) = (c.experts as i64, c.t as i64, c.k as i64);
        lib.moe_way(c.ids, t * k, e, c.plan, s)?;
        lib.moe(c.up, e, c.x, t, k, true, c.plan, c.act, 0, 0, c.a, 0, 0, 0, s, (0, 0))?;
        lib.moe(c.down, e, c.a, t, k, false, c.plan, 0, c.wts, c.ids, c.y, c.slots, c.t * c.k * h * 4, 0, s, (0, 0))
    }

    /// Both forms' bits against the step products' on random layers, and one input of each `reps` times (`Form::Many`'s a tenth as often). A layer whose K the step products split on this GPU is
    /// named as open, and never counted as held.
    fn check(dev: &Dev, lib: &Lib, core: &ExpertsCore, reps: usize) -> Result<()> {
        let mut r = Rng(0x2026_1223_0F2A_0001);
        let (mut seen, mut layers) = (0usize, 0usize);
        for (experts, h, i, k, act) in CHECKS {
            let before = seen;
            let (up, down) = (stack(dev, experts, 2 * i, h, Some(&mut r))?, stack(dev, experts, h, i, Some(&mut r))?);
            let many = h % MANY_ROWS == 0;
            // (between 16 rows and a prompt's the form is the class's: a layer the kernel of many rows does not take is held there where the one of few rows does)
            let mut rows = vec![1, 2, 3, 4, 8, 9, 16];
            for t in [17, 24, 33, 64] {
                if many || ExpertsCore::form(&up.pack, &down.pack, experts, act, (t, k))? == Some(Form::Few) {
                    rows.push(t);
                }
            }
            if many {
                rows.extend([100, 700, 2048]);
            }
            for &t in &rows {
                for how in [Choice::Even, Choice::Same, Choice::Holes] {
                    let n = if how != Choice::Even {
                        1
                    } else if t == 16 {
                        reps.max(1)
                    } else if t == 700 {
                        (reps / 10).max(1)
                    } else {
                        1
                    };
                    seen += held(dev, lib, core, &mut r, (&up.pack, &down.pack), (experts, h, i, k, act), choices_of(how), t, n)?;
                }
            }
            let layer = format!("{experts} experts of {h} by {i}, {k} a token, activation {act}");
            if seen == before {
                println!("open {layer}: the step products split this layer's K over blocks on this GPU, so the launch leaves it to them and nothing was held");
            } else {
                layers += 1;
                println!("ok   {layer}: 1 to {} rows, the step products' bits", rows[rows.len() - 1]);
            }
        }
        if 2 * layers <= CHECKS.len() {
            return err(format!("{layers} of the {} layers were held: too few to say that the launch gives the step products' bits on this GPU", CHECKS.len()));
        }
        // (the layers timed, at the most rows a pass has, their choices uneven)
        for (name, experts, h, i, k) in SHAPES {
            let (up, down) = (stack(dev, experts, 2 * i, h, Some(&mut r))?, stack(dev, experts, h, i, Some(&mut r))?);
            for t in [1024, 2048] {
                for skew in [0.0, 1.0] {
                    seen += held(dev, lib, core, &mut r, (&up.pack, &down.pack), (experts, h, i, k, 1), |r, e, t, k| drawn(r, skew, e, t, k), t, 2)?;
                }
            }
            println!("ok   {name}: 1024 and 2048 rows, even and uneven choices, the step products' bits");
        }
        println!("{seen} runs, every value the step products' bit for bit");
        println!("{} calls of the router's logits for many tokens, every value the few tokens' kernel's bit for bit", router_held(dev, &mut r)?);
        Ok(())
    }

    /// The router's logits of many tokens by both kernels (`MoeKern::logits`): the experts, the tokens and the width fill the last block's lanes and do not.
    fn router_held(dev: &Dev, r: &mut Rng) -> Result<usize> {
        let kern = crate::moe::MoeKern::load(dev)?;
        let mut seen = 0;
        for (e, h) in [(256, 2048), (48, 1280), (61, 1288), (9, 264)] {
            let w = Buf::new(e * h * 2)?;
            w.write(0, &r.rows(e * h))?;
            for t in [64, 65, 1000, 2048] {
                let (x, out) = (Buf::new(t * h * 2)?, Buf::new(t * e * 4)?);
                x.write(0, &r.rows(t * h))?;
                let by = |many: bool| -> Result<Vec<u32>> {
                    out.fill_async(0xFF, dev.stream)?;
                    force(Some(many));
                    // (Hopper's own for many tokens has bits of its own: `hoppercheck` holds it)
                    crate::experts_hopper::force(Some(false));
                    // SAFETY: live device buffers of the sizes the kernel reads and writes.
                    let ran = unsafe { kern.logits(dev.stream, x.ptr, h, w.ptr, out.ptr, t, e, h) };
                    crate::experts_hopper::force(None);
                    force(None);
                    ran?;
                    dev.sync()?;
                    let mut got = vec![0u32; t * e];
                    out.read(0, &mut got)?;
                    Ok(got)
                };
                if by(false)? != by(true)? {
                    return err(format!("the logits of {t} tokens over {e} experts, {h} wide: the two kernels' bits differ"));
                }
                seen += 1;
            }
        }
        Ok(seen)
    }

    /// `choices` drawn one way.
    fn choices_of(how: Choice) -> impl Fn(&mut Rng, usize, usize, usize) -> Vec<i64> {
        move |r, experts, t, k| choices(r, how, experts, t, k)
    }

    /// One call both ways: the values compared, the new launch `reps` times; the runs that agreed, or what did not.
    #[allow(clippy::too_many_arguments)]
    fn held(
        dev: &Dev,
        lib: &Lib,
        core: &ExpertsCore,
        r: &mut Rng,
        (up, down): (&Pack, &Pack),
        (experts, h, i, k, act): (usize, usize, usize, usize, i64),
        pick: impl Fn(&mut Rng, usize, usize, usize) -> Vec<i64>,
        t: usize,
        reps: usize,
    ) -> Result<usize> {
        let ids = pick(r, experts, t, k);
        let held = ids.iter().filter(|&&e| e >= 0).count() * i;
        let (x, idb, wb) = (Buf::new(t * h * 2)?, Buf::new(t * k * 8)?, Buf::new(t * k * 4)?);
        x.write(0, &r.rows(t * h))?;
        idb.write(0, &ids)?;
        wb.write(0, &(0..t * k).map(|_| (1 + r.below(1000)) as f32 / 4000.0).collect::<Vec<f32>>())?;
        let (old, new) = (Out::new(experts, h, i, t, k)?, Out::new(experts, h, i, t, k)?);
        let call = |o: &Out| Call {
            up,
            down,
            experts,
            act,
            t,
            k,
            x: x.ptr,
            ids: idb.ptr,
            wts: wb.ptr,
            plan: o.plan.ptr,
            board: o.board.ptr,
            a: o.a.ptr,
            slots: o.slots.ptr,
            y: o.y.ptr,
        };
        let what = format!("{experts} experts of {h} by {i}, {k} a token, activation {act}, {t} rows");
        let Some(form) = ExpertsCore::form(up, down, experts, act, (t, k))? else {
            // (few experts of few rows: with as many blocks at once as an HBM part holds, the step products split K there, and the launch leaves such a layer to them)
            if !(crate::fold::moe_whole_k(experts, i / 64, h)? && crate::fold::moe_whole_k(experts, h / 64, i)?) {
                return Ok(0);
            }
            return err(format!("{what}: a call the launch does not take, so nothing was held"));
        };
        old.blank(dev.stream)?;
        // SAFETY: live device buffers of the sizes the products read and write.
        unsafe { steps(lib, dev.stream, &call(&old), h)? };
        dev.sync()?;
        let want = old.read(held)?;
        for rep in 0..reps {
            new.blank(dev.stream)?;
            // SAFETY: as above.
            unsafe { core.run(dev.stream, &call(&new))? };
            dev.sync()?;
            let got = new.read(held)?;
            // (the weighted rows of a pass of many rows have an order of their own: the sums made of them are compared)
            if got.0 != want.0 || got.2 != want.2 || (form == Form::Few && got.1 != want.1) {
                println!("FAIL {what}, run {rep}: not the step products' bits");
                return err("the experts' one launch does not give the step products' bits");
            }
        }
        Ok(reps)
    }

    /// Microseconds a layer of `calls` layers replayed as a graph: the median of 7 after one not timed.
    fn time(dev: &Dev, calls: usize, body: impl Fn(usize) -> Result<()>) -> Result<f64> {
        let g = dev.capture(|| (0..calls).try_for_each(&body))?;
        let t = Timer::new()?;
        let mut us = Vec::new();
        for rep in 0..8 {
            t.start(dev.stream)?;
            // SAFETY: the buffers and kernels captured are alive and unchanged since.
            unsafe { g.launch(dev.stream) }?;
            let ms = t.stop(dev.stream)? as f64;
            if rep > 0 {
                us.push(ms * 1e3 / calls as f64);
            }
        }
        us.sort_by(f64::total_cmp);
        Ok(us[us.len() / 2])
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

    /// A shared expert's matrix, or a stack's: the four-bit block layout, one byte's pattern.
    fn plain(dev: &Dev, rows: usize, cols: usize) -> Result<[Buf; 2]> {
        let (data, scales) = (Buf::new(rows * cols / 2)?, Buf::new(rows * cols / 16)?);
        data.fill_async(0xA5, dev.stream)?;
        scales.fill_async(0x3C, dev.stream)?;
        dev.sync()?;
        Ok([data, scales])
    }

    /// Where the time of a layer's experts goes, launch by launch, for a pass of many rows: a layer as the runtime holds one, a router and a shared expert with a gate beside
    /// the experts, each launch alone in a graph over layers of their own weights, then all of them in one.
    fn launches(dev: &Dev, lib: &Lib, core: &ExpertsCore, a: &Args) -> Result<()> {
        use crate::moe::{select_with, Act, ExpertStack, MoeCfg, MoeLayer, MoeScratch, MoeWeights, Router, Shared};
        use crate::moe_rows::Down;
        use crate::weights::PackBuf;
        let list = |name: &str, or: &str| -> Result<Vec<f64>> {
            a.flag(name).unwrap_or(or).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let (rows, skews) = (list("rows", "64,256,1024,2048")?, list("skew", "0,1")?);
        let want: Vec<&str> = a.flag("shapes").filter(|s| *s != "all").map(|s| s.split(',').collect()).unwrap_or_default();
        let mb = a.num("mb", 2000usize)?;
        let most = rows.iter().fold(1.0, |a: f64, &b| a.max(b)) as usize;
        let tiers = [INT4_TAG << 24, 0, 0];
        let mut r = Rng(0x2026_1223_0F2A_0003);
        println!("{} (sm_{}{}): us a layer, each launch alone and then the layer's launches in one graph", dev.name, dev.cc.0, dev.cc.1);
        println!(
            "{:<12} {:>4} {:>4} {:>5} {:>5} | {:>6} {:>6} {:>6} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} | {:>7} {:>7} || {:>6} {:>7} {:>6} {:>7} {:>5}",
            "layer",
            "rows",
            "skew",
            "hit",
            "most",
            "logits",
            "choice",
            "plan",
            "first",
            "second",
            "sum",
            "sh up",
            "sh dn",
            "sh etc",
            "add",
            "added",
            "graph",
            "logits",
            "one",
            "ratio",
            "graph",
            "ratio"
        );
        for (name, experts, h, i, k) in SHAPES.into_iter().filter(|s| want.is_empty() || want.contains(&s.0)) {
            let expert = 3 * h * i * 9 / 16;
            let n = (mb * 1_000_000).div_ceil(expert * experts);
            let cfg = MoeCfg { experts, router_hidden: h, hidden: h, inter: i, router: Router::softmax(k), act: Act::SwiGlu { limit: None } };
            let layers = (0..n)
                .map(|_| {
                    let (router, gate) = (Buf::new(experts * h * 2)?, Buf::new(h * 2)?);
                    router.write(0, &r.rows(experts * h))?;
                    gate.write(0, &r.rows(h))?;
                    let ([ud, us], [dd, ds]) = (plain(dev, experts * 2 * i, h)?, plain(dev, experts * h, i)?);
                    let up = ExpertStack::from_buffers(INT4_TAG, tiers, experts, 2 * i, h, ud, us)?;
                    let down = Down::Block(ExpertStack::from_buffers(INT4_TAG, tiers, experts, h, i, dd, ds)?);
                    let pack = |rows: usize, cols: usize| -> Result<PackBuf> {
                        let [d, s] = plain(dev, rows, cols)?;
                        Ok(PackBuf::of([d, s, Buf::new(16)?], Words::Tiered { blocks: 0, block_base: 0, tiers }, rows, cols))
                    };
                    let shared = Shared { inter: i, up: pack(2 * i, h)?, down: pack(h, i)?, gate: Some(gate), act: None, scale: 1.0 };
                    MoeLayer::new(cfg, MoeWeights { router, bias: None, escale: None, up, down }, Some(shared))
                })
                .collect::<Result<Vec<_>>>()?;
            let sc = MoeScratch::new(dev, lib, &layers.iter().collect::<Vec<_>>(), most)?;
            let (x, y) = (Buf::new(most * h * 2)?, Buf::new(most * h * 2)?);
            x.write(0, &r.rows(most * h))?;
            for &t in &rows {
                let t = t as usize;
                for &skew in &skews {
                    let calls = n.max(4);
                    let ids: Vec<Vec<i64>> = (0..calls).map(|_| drawn(&mut r, skew, experts, t, k)).collect();
                    let (mut hit, mut top) = (0, 0);
                    for v in &ids {
                        let mut of = vec![0usize; experts];
                        v.iter().for_each(|&e| of[e as usize] += 1);
                        hit += of.iter().filter(|&&c| c > 0).count();
                        top += of.iter().max().unwrap_or(&0);
                    }
                    let plan_bytes = (2 + 2 * experts + t * k) * 4;
                    let (idb, plans) = (Buf::new(calls * t * k * 8)?, Buf::new(calls * plan_bytes)?);
                    idb.write(0, &ids.concat())?;
                    sc.wts.write(0, &vec![1.0f32 / k as f32; t * k])?;
                    let (s, e, tt, kk) = (dev.stream, experts as i64, t as i64, k as i64);
                    let (idc, plan, l) =
                        (|c: usize| idb.ptr + (c * t * k * 8) as u64, |c: usize| plans.ptr + (c * plan_bytes) as u64, |c: usize| &layers[c % n]);
                    let (ws, board) = (Buf::new(t * k * h * 4 * 2)?, Buf::new(board_ints(t, k, h) * 4)?);
                    // SAFETY: (all of the launches below) live device buffers of the sizes the kernels read and write.
                    let way = |c: usize| unsafe { lib.moe_way(idc(c), tt * kk, e, plan(c), s) };
                    let up = |c: usize| unsafe { lib.moe(&l(c).w.up.pack, e, x.ptr, tt, kk, true, plan(c), 1, 0, 0, sc.a.ptr, ws.ptr, ws.bytes, 0, s, (0, 0)) };
                    let down = |c: usize| {
                        let Down::Block(d) = &l(c).w.down else { return err("a second matrix that is no block layout's") };
                        unsafe { lib.moe(&d.pack, e, sc.a.ptr, tt, kk, false, plan(c), 0, sc.wts.ptr, idc(c), y.ptr, ws.ptr, ws.bytes, 0, s, (0, 0)) }
                    };
                    let sum = |c: usize| {
                        let (ids, grid) = (idc(c), ((t * h / 4) as u32).div_ceil(256));
                        unsafe {
                            launch!(crate::dev::here::<crate::kt::fold_moe_sum>()?, [grid, 1, 1], [256, 1, 1], s; ws.ptr, ids, experts as i32, tt, kk, h as i64, y.ptr)
                        }
                    };
                    let route = |c: usize| unsafe { l(c).route(&sc, s, x.ptr, h, t) };
                    let pick = |_: usize| unsafe { select_with(&cfg, None, &sc, s, t) };
                    let lin = |c: usize, first: bool| {
                        let sx = l(c).shared.as_ref().ok_or_else(|| Error("no shared expert".into()))?;
                        let (p, from, to) = if first { (&sx.up, x.ptr, sc.sg.ptr) } else { (&sx.down, sc.a.ptr, y.ptr) };
                        unsafe { crate::moe::linear_tp(lib, p, from, t, to, &ws, &sc.plan, s) }
                    };
                    let mlp = |c: usize| unsafe { l(c).shared_mlp(lib, &sc, s, x.ptr, t) };
                    let add = |c: usize| unsafe { l(c).shared_add(&sc, s, t, y.ptr) };
                    force(Some(false));
                    (0..calls).try_for_each(way)?;
                    let of = |body: &dyn Fn(usize) -> Result<()>| time(dev, calls, body);
                    let (t_route, t_pick, t_way, t_up, t_down, t_sum) = (of(&route)?, of(&pick)?, of(&way)?, of(&up)?, of(&down)?, of(&sum)?);
                    let (t_su, t_sd, t_mlp, t_add) = (of(&|c| lin(c, true))?, of(&|c| lin(c, false))?, of(&mlp)?, of(&add)?);
                    let all = of(&|c| {
                        route(c)?;
                        way(c)?;
                        up(c)?;
                        down(c)?;
                        mlp(c)?;
                        add(c)
                    })?;
                    // the same layer with its experts in one launch (its plan and board with it) and the router's kernel for many tokens
                    force(Some(true));
                    let one = |c: usize| {
                        let Down::Block(d) = &l(c).w.down else { return err("a second matrix that is no block layout's") };
                        let (up, down, slots) = (&l(c).w.up.pack, &d.pack, ws.ptr);
                        // SAFETY: as above.
                        unsafe {
                            core.run(
                                s,
                                &Call {
                                    up,
                                    down,
                                    experts,
                                    act: 1,
                                    t,
                                    k,
                                    x: x.ptr,
                                    ids: idc(c),
                                    wts: sc.wts.ptr,
                                    plan: plan(c),
                                    board: board.ptr,
                                    a: sc.a.ptr,
                                    slots,
                                    y: y.ptr,
                                },
                            )
                        }
                    };
                    let (n_route, n_one) = (of(&route)?, of(&one)?);
                    let n_all = of(&|c| {
                        route(c)?;
                        one(c)?;
                        mlp(c)?;
                        add(c)
                    })?;
                    force(None);
                    let parts = [t_route - t_pick, t_pick, t_way, t_up, t_down - t_sum, t_sum, t_su, t_sd, t_mlp - t_su - t_sd, t_add];
                    print!("{name:<12} {t:>4} {skew:>4} {:>5.0} {:>5.0} |", hit as f64 / calls as f64, top as f64 / calls as f64);
                    for (at, p) in parts.iter().enumerate() {
                        print!(" {p:>width$.1}", width = if at == 3 || at == 4 { 7 } else { 6 });
                    }
                    print!(" | {:>7.1} {all:>7.1}", parts.iter().sum::<f64>());
                    println!(" || {:>6.1} {n_one:>7.1} {:>6.2} {n_all:>7.1} {:>5.2}", n_route - t_pick, n_one / (t_way + t_up + t_down), n_all / all);
                }
            }
        }
        Ok(())
    }

    /// The shared expert in the experts' launch against its own launches, whole layers (router, experts, shared expert): the same bits over random layers, 1 to 16 rows, with a gate and without, with
    /// the experts' activation and others of its own; then the times.
    fn beside(dev: &Dev, lib: &Lib, a: &Args) -> Result<()> {
        use crate::moe::{Act, ExpertStack, MoeCfg, MoeLayer, MoeScratch, MoeWeights, Router, Shared};
        use crate::moe_rows::Down;
        use crate::weights::PackBuf;
        let tiers = [INT4_TAG << 24, 0, 0];
        let (h, i) = (2048usize, 512usize);
        let layer = |r: &mut Rng, (experts, k): (usize, usize), (gate, act, scale): (bool, Option<Act>, f32), random: bool| -> Result<MoeLayer> {
            let mut words = |rows: usize, cols: usize| -> Result<[Buf; 2]> {
                if !random {
                    return plain(dev, rows, cols);
                }
                Ok(stack(dev, 1, rows, cols, Some(&mut *r))?._bufs)
            };
            let ([ud, us], [dd, ds]) = (words(experts * 2 * i, h)?, words(experts * h, i)?);
            let up = ExpertStack::from_buffers(INT4_TAG, tiers, experts, 2 * i, h, ud, us)?;
            let down = Down::Block(ExpertStack::from_buffers(INT4_TAG, tiers, experts, h, i, dd, ds)?);
            let mut pack = |rows: usize, cols: usize| -> Result<PackBuf> {
                let [d, s] = words(rows, cols)?;
                Ok(PackBuf::of([d, s, Buf::new(16)?], Words::Tiered { blocks: 0, block_base: 0, tiers }, rows, cols))
            };
            let (sup, sdown) = (pack(2 * i, h)?, pack(h, i)?);
            let router = Buf::new(experts * h * 2)?;
            router.write(0, &r.rows(experts * h))?;
            let gate = match gate {
                true => {
                    let g = Buf::new(h * 2)?;
                    g.write(0, &r.rows(h))?;
                    Some(g)
                }
                false => None,
            };
            let cfg = MoeCfg { experts, router_hidden: h, hidden: h, inter: i, router: Router::softmax(k), act: Act::SwiGlu { limit: None } };
            MoeLayer::new(cfg, MoeWeights { router, bias: None, escale: None, up, down }, Some(Shared { inter: i, up: sup, down: sdown, gate, act, scale }))
        };
        let mut r = Rng(0x2026_1224_0F2A_0006);
        let kinds = [(true, None, 1.0), (false, None, 1.0), (true, Some(Act::GeGlu), 0.5), (false, Some(Act::SwiGlu { limit: Some(2.0) }), 0.5)];
        let (mut runs, mut rows_held) = (0usize, 0usize);
        let reps = a.num("reps", 200usize)?.div_ceil(20);
        for (at, &kind) in kinds.iter().enumerate() {
            let (experts, k) = [(256, 8), (40, 2), (36, 3), (64, 1)][at];
            let l = layer(&mut r, (experts, k), kind, true)?;
            let sc = MoeScratch::new(dev, lib, &[&l], ROWS)?;
            let (x, y) = (Buf::new(ROWS * h * 2)?, Buf::new(ROWS * h * 2)?);
            for t in 1..=ROWS {
                x.write(0, &r.rows(t * h))?;
                let one = |both: bool| -> Result<Vec<u16>> {
                    force_both(Some(both));
                    y.fill_async(0x7E, dev.stream)?;
                    // SAFETY: live device buffers of the layer's sizes.
                    unsafe { l.forward(lib, &sc, dev.stream, x.ptr, t, y.ptr)? };
                    dev.sync()?;
                    let mut out = vec![0u16; ROWS * h];
                    y.read(0, &mut out)?;
                    Ok(out)
                };
                force(Some(true));
                let want = one(false)?;
                for rep in 0..reps {
                    let before = joined();
                    let got = one(true)?;
                    if joined() != before + 1 {
                        return err(format!(
                            "{experts} experts, {t} rows, kind {at}: the shared expert was not taken into the experts' launch, so nothing was held"
                        ));
                    }
                    if got != want {
                        let bad: Vec<usize> = (0..ROWS).filter(|&n| got[n * h..][..h] != want[n * h..][..h]).collect();
                        let n = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                        println!(
                            "FAIL {experts} experts, {k} a token, {t} rows, kind {at}, run {rep}: {n} values of rows {bad:?} are not the separate launches'"
                        );
                        return err("the shared expert in the experts' launch does not give the bits of its own launches");
                    }
                    (runs, rows_held) = (runs + 1, rows_held + t);
                }
                // (one value of one row made another between the two ways: the comparison must see that row, and no other)
                if t == 4 || t == ROWS {
                    let mut row = r.rows(h);
                    x.write(3 * h * 2, &row)?;
                    let was = one(false)?;
                    row[7] ^= 0x40;
                    x.write(3 * h * 2, &row)?;
                    let got = one(true)?;
                    let bad: Vec<usize> = (0..t).filter(|&n| got[n * h..][..h] != was[n * h..][..h]).collect();
                    if bad != [3] {
                        return err(format!("one value of row 3 of {t} made another, and the rows that differ are {bad:?}"));
                    }
                }
            }
        }
        println!("ok   the shared expert in the experts' launch, {runs} calls of 1 to 16 rows ({rows_held} rows), every value that of its own launches; a value changed in one row is seen there alone");
        if a.has("no-speed") {
            force_both(None);
            force(None);
            return Ok(());
        }
        let (experts, k) = (256, 8);
        let n = (a.num("mb", 3000usize)? * 1_000_000).div_ceil(3 * h * i * (2 * 4 + 1) / 16 * experts);
        let layers = (0..n).map(|_| layer(&mut r, (experts, k), (true, None, 1.0), false)).collect::<Result<Vec<_>>>()?;
        let sc = MoeScratch::new(dev, lib, &layers.iter().collect::<Vec<_>>(), ROWS)?;
        let y = Buf::new(ROWS * h * 2)?;
        println!(
            "{} (sm_{}{}): us of a whole layer ({experts} experts of {h} by {i}, {k} a token, a shared expert with a gate), {n} layers in turn",
            dev.name, dev.cc.0, dev.cc.1
        );
        println!("{:>5} | {:>8} {:>8} | {:>8} {:>8} | {:>7} | {:>6}", "rows", "apart", "joined", "joined", "apart", "saved", "%");
        for t in a.flag("rows").unwrap_or("1,2,3,4,8,16").split(',').map(|x| x.trim().parse::<usize>().map_err(|_| Error(format!("--rows {x}: not a number"))))
        {
            let t = t?;
            if !(1..=ROWS).contains(&t) {
                return err(format!("--rows {t}: 1 to {ROWS}"));
            }
            let calls = n.max(12);
            let x = Buf::new(calls * t * h * 2)?;
            x.write(0, &r.rows(calls * t * h))?;
            let one = |both: bool| {
                force_both(Some(both));
                // SAFETY: live device buffers of the layers' sizes.
                time(dev, calls, |c| unsafe { layers[c % n].forward(lib, &sc, dev.stream, x.ptr + (c * t * h * 2) as u64, t, y.ptr) })
            };
            let (a1, b1, b2, a2) = (one(false)?, one(true)?, one(true)?, one(false)?);
            let (apart, both) = ((a1 + a2) / 2.0, (b1 + b2) / 2.0);
            println!("{t:>5} | {a1:>8.1} {b1:>8.1} | {b2:>8.1} {a2:>8.1} | {:>7.1} | {:>6.1}", apart - both, 100.0 * (apart - both) / apart);
        }
        force_both(None);
        force(None);
        Ok(())
    }

    pub fn run(a: &Args) -> Result<()> {
        let (dev, lib) = (Dev::new(0)?, Lib::find()?);
        let core = ExpertsCore::load()?;
        if a.need(1, "").is_ok_and(|what| what == "beside") {
            return beside(&dev, &lib, a);
        }
        if a.need(1, "").is_ok_and(|what| what == "launches") {
            return launches(&dev, &lib, &core, a);
        }
        let blocks = (ExpertsCore::blocks(Form::Few, 1, 1)?, ExpertsCore::blocks(Form::Few, ROWS + 1, 1)?, ExpertsCore::blocks(Form::Many, ROWS + 1, 1)?);
        println!(
            "{} (sm_{}{}): a layer's experts in one launch, up to {} blocks at once for few rows, {} for a step of many users where they take the same form, and {} for many",
            dev.name, dev.cc.0, dev.cc.1, blocks.0, blocks.1, blocks.2
        );
        check(&dev, &lib, &core, a.num("reps", 200usize)?)?;
        if a.has("no-speed") {
            return Ok(());
        }
        let rows: Vec<usize> = a
            .flag("rows")
            .unwrap_or("1,4,8,16")
            .split(',')
            .map(|x| x.trim().parse().map_err(|_| Error(format!("--rows {x}: not a number"))))
            .collect::<Result<_>>()?;
        let want: Vec<&str> = a.flag("shapes").filter(|s| *s != "all").map(|s| s.split(',').collect()).unwrap_or_default();
        let mb = a.num("mb", 2000usize)?;
        let mut r = Rng(0x2026_1223_0F2A_0002);
        println!("a layer's experts alone, layers of their own weights one after the other (so that they come from memory), as a step's graph replays them:");
        println!("{:<13} {:>4} {:>9} {:>8} | {:>9} {:>9} {:>7}", "layer", "rows", "experts", "MB", "today us", "one us", "ratio");
        for (name, experts, h, i, k) in SHAPES.into_iter().filter(|s| want.is_empty() || want.contains(&s.0)) {
            let expert = 3 * h * i * 9 / 16;
            let layers = (mb * 1_000_000).div_ceil(expert * experts);
            let stacks = (0..layers).map(|_| Ok((stack(&dev, experts, 2 * i, h, None)?, stack(&dev, experts, h, i, None)?))).collect::<Result<Vec<_>>>()?;
            for &t in &rows {
                let calls = layers.max(24);
                let ids: Vec<Vec<i64>> = (0..calls).map(|_| choices(&mut r, Choice::Even, experts, t, k)).collect();
                let read: usize = ids.iter().map(|v| v.iter().collect::<std::collections::HashSet<_>>().len()).sum();
                let (x, idb, wb) = (Buf::new(calls * t * h * 2)?, Buf::new(calls * t * k * 8)?, Buf::new(calls * t * k * 4)?);
                x.write(0, &r.rows(calls * t * h))?;
                idb.write(0, &ids.concat())?;
                wb.write(0, &vec![1.0f32 / k as f32; calls * t * k])?;
                let o = Out::new(experts, h, i, t, k)?;
                let call = |c: usize| Call {
                    up: &stacks[c % layers].0.pack,
                    down: &stacks[c % layers].1.pack,
                    experts,
                    act: 1,
                    t,
                    k,
                    x: x.ptr + (c * t * h * 2) as u64,
                    ids: idb.ptr + (c * t * k * 8) as u64,
                    wts: wb.ptr + (c * t * k * 4) as u64,
                    plan: o.plan.ptr,
                    board: o.board.ptr,
                    a: o.a.ptr,
                    slots: o.slots.ptr,
                    y: o.y.ptr,
                };
                // SAFETY: live device buffers of the sizes the products read and write.
                let old = time(&dev, calls, |c| unsafe { steps(&lib, dev.stream, &call(c), h) })?;
                // SAFETY: as above.
                let new = time(&dev, calls, |c| unsafe { core.run(dev.stream, &call(c)) })?;
                let each = read as f64 / calls as f64;
                println!("{name:<13} {t:>4} {each:>9.1} {:>8.1} | {old:>9.1} {new:>9.1} {:>7.2}", each * expert as f64 / 1e6, new / old);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(rows: i64, cols: i64) -> Pack {
        Pack { data: 0, words: Words::Tiered { blocks: 0, block_base: 0, tiers: [INT4_TAG << 24, 0, 0] }, rows, cols }
    }

    #[test]
    fn the_largest_call_fits_a_blocks_shared_memory() {
        // (its own arrays: 8 warps' sums and the decode's table, kernels/experts.cu. Two blocks an SM in the 100 KB that Ampere and later GPUs give)
        let own = 8 * 64 * 8 * 4 + 256 * 4;
        assert!(2 * (own + core_shared(PAIRS)) <= 100 << 10, "{}", core_shared(PAIRS));
        assert!(plan_shared(512, PAIRS) <= PLAIN_SHARED, "{}", plan_shared(512, PAIRS));
        // (four in the 227 KB that Hopper gives)
        assert!(4 * (own + core_shared(PAIRS)) <= 227 << 10, "{}", core_shared(PAIRS));
    }

    #[test]
    fn a_step_of_many_users_is_one_of_few_rows_on_hopper_alone() {
        use crate::fold::gpu_code;
        let on = |cc, name, sms| move |experts, t, k| few(gpu_code(cc, name), sms, experts, (t, k));
        let hopper = on((9, 0), "NVIDIA H100 PCIe", 114);
        assert!(hopper(256, 16, 8) && hopper(256, 17, 8) && hopper(256, 64, 8));
        assert!(!hopper(256, 65, 8), "past the rows that were timed");
        // (with more than six pairs an expert the others have the call, at however few rows past 16)
        assert!(hopper(64, 48, 8) && !hopper(64, 49, 8) && !hopper(64, 64, 8) && hopper(48, 64, 4) && hopper(8, 16, 8) && !hopper(8, 17, 8));
        for (cc, name, sms) in [
            ((8, 9), "NVIDIA L40S", 142),
            ((8, 9), "NVIDIA L4", 58),
            ((8, 9), "NVIDIA GeForce RTX 4080 SUPER", 80),
            ((10, 0), "NVIDIA B200", 148),
            ((9, 0), "NVIDIA H100 PCIe MIG 3g.40gb", 46),
        ] {
            let other = on(cc, name, sms);
            assert!(other(256, 16, 8) && !other(256, 17, 8), "{name}");
        }
    }

    #[test]
    fn two_blocks_of_a_pass_of_many_rows_fit_a_multiprocessor() {
        // (its own arrays: three words for each of the group's 24 pairs, and the unit's number)
        const { assert!(2 * (MANY_SHARED + 3 * 24 * 4 + 16) <= 100 << 10) };
    }

    #[test]
    fn a_class_that_was_not_measured_keeps_the_step_products() {
        use crate::fold::{gpu_code, A10, GEFORCE, H100, L4, L40S};
        for (name, most) in [
            ("NVIDIA GeForce RTX 4080 SUPER", Some(0..172)),
            ("NVIDIA L40S", Some(0..172)),
            ("NVIDIA L4", Some(0..96)),
            ("NVIDIA L40", None),
            ("NVIDIA RTX 6000 Ada Generation", None),
        ] {
            assert_eq!(pairs_an_expert(gpu_code((8, 9), name), 80), most, "{name}");
        }
        for (cc, name) in [((8, 6), "NVIDIA GeForce RTX 3090"), ((8, 6), "NVIDIA A10G"), ((10, 0), "NVIDIA B200"), ((12, 0), "NVIDIA GeForce RTX 5090")] {
            assert_eq!(pairs_an_expert(gpu_code(cc, name), 148), None, "{name}");
        }
        for name in ["NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3", "NVIDIA H200"] {
            assert_eq!(pairs_an_expert(gpu_code((9, 0), name), 114), Some(12..96), "{name}");
            assert_eq!(pairs_an_expert(gpu_code((9, 0), name), 113), None, "a slice of {name}");
        }
        assert!([GEFORCE, L4, L40S, A10, H100].iter().all(|c| c % 1000 == 0), "a class and a generation are told apart by their digits");
    }

    #[test]
    fn stacks_of_whole_experts_in_the_four_bit_layout_are_taken() {
        let (e, h, i) = (48i64, 1280i64, 512i64);
        assert_eq!(shape(&pack(e * 2 * i, h), &pack(e * h, i), e as usize), Some((1280, 512)));
        assert_eq!(shape(&pack(e * i, h), &pack(e * h, i), e as usize), None, "a first matrix with no gate");
        assert_eq!(shape(&pack(e * 2 * i, h), &pack(e * h, i), 0), None);
        let mut other = pack(e * h, i);
        other.words = Words::Tiered { blocks: 0, block_base: 0, tiers: [glyd_gpu::pack::INT5_TAG << 24, 0, 0] };
        assert_eq!(shape(&pack(e * 2 * i, h), &other, e as usize), None, "another level");
    }

    /// A call and its shared expert: four-bit matrices of whole shapes, 1 to 16 rows, a hidden width whose first product the step product cuts in four parts of 32 steps.
    #[test]
    fn a_shared_expert_joins_a_few_rows_of_its_own_layout_alone() {
        let (e, i) = (256i64, 512i64);
        let fits = |h: i64, t: usize, up: &Pack, down: &Pack| {
            let (eu, ed) = (pack(e * 2 * i, h), pack(e * h, i));
            let call = Call { up: &eu, down: &ed, experts: e as usize, act: 1, t, k: 8, x: 0, ids: 0, wts: 0, plan: 0, board: 0, a: 0, slots: 0, y: 0 };
            Beside { up, down, act: (1, f32::INFINITY), gate: 0, scale: 1.0, a: 0, g: 0, y: 0 }.fits(&call)
        };
        let (up, down) = (pack(2 * i, 2048), pack(2048, i));
        assert!([1, 2, 4, 16].iter().all(|&t| fits(2048, t, &up, &down)));
        assert!(!fits(2048, 0, &up, &down) && !fits(2048, 17, &up, &down));
        assert!(fits(2048, 4, &pack(2 * 1024, 2048), &pack(2048, 1024)), "a shared expert wider than the experts");
        assert!(!fits(1280, 4, &pack(2 * i, 1280), &pack(1280, i)), "another cut of its first product");
        assert!(!fits(2048, 4, &pack(i, 2048), &down), "a first matrix with no gate");
        let mut six = pack(2048, i);
        six.words = Words::Tiered { blocks: 0, block_base: 0, tiers: [glyd_gpu::pack::INT6_TAG << 24, 0, 0] };
        assert!(!fits(2048, 4, &up, &six), "a matrix of another level");
    }

    /// The board has a count for each group of 8 rows of the shared expert, after all it had.
    #[test]
    fn the_board_has_room_for_the_shared_experts_counts() {
        for (t, groups) in [(1, 1), (8, 1), (9, 2), (16, 2), (17, 3)] {
            assert_eq!(board_ints(t, 8, 2048), 64 + 40 * t + t + 32 * t + groups);
        }
        assert_eq!((std::mem::size_of::<BesideArgs>(), std::mem::align_of::<BesideArgs>()), (80, 8));
    }
}
