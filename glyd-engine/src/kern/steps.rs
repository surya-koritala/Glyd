//! The small steps of a row (kernels/steps.h) and the row kernels that run a list of them (kernels/row_steps.cu): the norms, the residual's add with its norm, the
//! activations with their gate, scales and limits, for every family's layers. A list is data: what a row goes through, in order, with each rounding a step of its own. Two
//! layers that round in other places have two lists, never two kernels. A list that a layer runs is compiled as well (kernels/row_steps.cu's last lines); a call takes the
//! compiled kernel by its list, and the bits are the same by either (the development command `rowcheck`).

use crate::dev::{ByArgs, Dev, Typed};
use crate::ffi::{err, Result, Stream};
use crate::kern::norm_threads;
use crate::launch;

/// A step of a row, on the row's value v (fp32; it starts as slot 0's). The number a step has is a slot of the call (`Rows::slot`), m below its value, or, where said, one of
/// the call's four numbers (`Rows::num`). kernels/steps.h gives each one's arithmetic and holds the same numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// v rounded to bf16.
    Round,
    /// The slot's value = v rounded to bf16; v itself stays as it is.
    Store(u8),
    /// v + m.
    Add(u8),
    /// v m.
    Mul(u8),
    /// v (1 + m): a norm's weight centered on zero.
    MulPlusOne(u8),
    /// v m + the next slot's value, rounded once.
    MulAdd(u8),
    /// v + (m times the next slot's value, rounded to fp32).
    AddProduct(u8),
    /// v times a number of the call.
    Scale(u8),
    /// v over a number of the call.
    Divide(u8),
    /// v times the one value the slot holds for the row (or for the row's group: `Rows::groups`).
    ScaleBy(u8),
    /// The least of v and a number of the call.
    Min(u8),
    /// v min(max(m, -a), a), a the call's first number.
    MulClamped(u8),
    /// v max(min(m, a), -a): a NaN of m's ends at the other end.
    MulClampedDown(u8),
    /// v (min(max(m, -a), a) + 1).
    MulClampedPlusOne(u8),
    /// v / (1 + exp(-v)).
    Silu,
    /// v (1 / (1 + exp(-v))): rounded twice where `Silu` is once.
    SiluProduct,
    /// v / (1 + exp(-b v)), b a number of the call.
    SiluBy(u8),
    Sigmoid,
    /// GELU by tanh.
    Gelu,
    /// GELU by erf.
    GeluErf,
    /// max(v, 0) squared.
    Relu2,
    /// a tanh(v / a) sigmoid(v) times b tanh(m / b), a and b the call's first two numbers.
    Situ(u8),
    /// The xIELU of the slot's four numbers.
    Xielu(u8),
    /// `Rms` with the sums of a block's 32 threads added one after another, where `Rms` adds them in halves.
    RmsInTurn,
    /// v rsqrt(mean(v^2) + eps), by the GPU's reciprocal root.
    Rms,
    /// v (1 / sqrt(mean(v^2) + eps)), each of the two rounded to nearest.
    RmsRoot,
    /// v - mean(v).
    Center,
}

impl Step {
    /// The step's number and its operand, as kernels/steps.h has them.
    const fn parts(self) -> (u8, u8) {
        use Step::*;
        match self {
            Round => (1, 0),
            Store(k) => (2, k),
            Add(k) => (3, k),
            Mul(k) => (4, k),
            MulPlusOne(k) => (5, k),
            MulAdd(k) => (6, k),
            AddProduct(k) => (7, k),
            Scale(k) => (8, k),
            Divide(k) => (9, k),
            ScaleBy(k) => (10, k),
            Min(k) => (11, k),
            MulClamped(k) => (12, k),
            MulClampedDown(k) => (13, k),
            MulClampedPlusOne(k) => (14, k),
            Silu => (15, 0),
            SiluProduct => (16, 0),
            SiluBy(k) => (17, k),
            Sigmoid => (18, 0),
            Gelu => (19, 0),
            GeluErf => (20, 0),
            Relu2 => (21, 0),
            Situ(k) => (23, k),
            Xielu(k) => (24, k),
            RmsInTurn => (26, 0),
            Rms => (27, 0),
            RmsRoot => (28, 0),
            Center => (29, 0),
        }
    }

    /// The slots whose value of the row the step reads, a bit each.
    const fn reads(self) -> u32 {
        use Step::*;
        match self {
            Add(k) | Mul(k) | MulPlusOne(k) | MulClamped(k) | MulClampedDown(k) | MulClampedPlusOne(k) | Situ(k) => 1 << k,
            MulAdd(k) | AddProduct(k) => 3 << k,
            _ => 0,
        }
    }

    /// Whether the step takes a sum over the whole row.
    const fn whole(self) -> bool {
        matches!(self, Step::RmsInTurn | Step::Rms | Step::RmsRoot | Step::Center)
    }

    const fn operands(self) -> u8 {
        match self {
            Step::Scale(_) | Step::Divide(_) | Step::Min(_) | Step::SiluBy(_) => NUMS as u8,
            _ => SLOTS as u8,
        }
    }
}

/// A call's slots; the first `READS` of them are those whose values of the row are read before its steps. Its numbers; the most steps of a list.
const SLOTS: usize = 8;
const READS: u32 = 4;
const NUMS: usize = 4;
pub const STEPS: usize = 16;
/// The slot a list leaves its result in, where that is none of those it read; its rows can be a cache's (`Rows::placed`).
pub const OUT: usize = 7;

/// A list of steps, and it as the kernels take it (`code`: a step a byte, the first in the lowest).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepList {
    steps: [Step; STEPS],
    n: usize,
    code: u128,
    reads: u32,
    stores: u32,
    whole: bool,
}

impl StepList {
    /// The list of `steps`; a list that the kernels could not hold does not compile where it is a constant (`lists`).
    pub const fn of(steps: &[Step]) -> StepList {
        assert!(steps.len() <= STEPS, "a list of more steps than a kernel takes");
        let mut held = [Step::Round; STEPS];
        let (mut code, mut reads, mut stores, mut sums, mut i) = (0u128, 1u32, 0u32, 0, 0);
        while i < steps.len() {
            let (op, k) = steps[i].parts();
            assert!(k < steps[i].operands(), "a step's operand past the call's slots or numbers");
            held[i] = steps[i];
            code |= ((op | k << 5) as u128) << (8 * i);
            reads |= steps[i].reads();
            if let Step::Store(k) = steps[i] {
                stores |= 1 << k;
            }
            sums += steps[i].whole() as usize;
            i += 1;
        }
        assert!(reads >> READS == 0, "a step reads a slot past those read before the steps");
        assert!(sums <= 4, "a list of more sums than a kernel's pass over a wide row holds");
        StepList { steps: held, n: steps.len(), code, reads, stores, whole: sums > 0 }
    }

    /// Its steps, in order.
    pub fn steps(&self) -> &[Step] {
        &self.steps[..self.n]
    }
}

/// The lists the layers run. Slot 0 is the row a list starts from; its result is in `OUT` unless it says another slot.
pub mod lists {
    use super::{Step::*, StepList};

    /// The RMS norm times its weight (slot 1), rounded once; the weight centered on zero.
    pub const NORM: StepList = StepList::of(&[Rms, Mul(1), Store(7)]);
    pub const NORM_PLUS_ONE: StepList = StepList::of(&[Rms, MulPlusOne(1), Store(7)]);
    /// `NORM_PLUS_ONE`, its sum added in turn.
    pub const NORM_PLUS_ONE_IN_TURN: StepList = StepList::of(&[RmsInTurn, MulPlusOne(1), Store(7)]);
    /// The same by the root and its reciprocal, each rounded; without a weight.
    pub const NORM_ROOT: StepList = StepList::of(&[RmsRoot, Mul(1), Store(7)]);
    pub const NORM_ROOT_BARE: StepList = StepList::of(&[RmsRoot, Store(7)]);
    /// The normed value rounded before its weight.
    pub const NORM_ROUNDED: StepList = StepList::of(&[Rms, Round, Mul(1), Store(7)]);
    /// The weight on the norm's input, rounded; no weight after it.
    pub const NORM_INPUT: StepList = StepList::of(&[Mul(1), Round, Rms, Store(7)]);
    /// LayerNorm: the weight in slot 1, the bias in slot 2.
    pub const LAYER_NORM: StepList = StepList::of(&[Center, Rms, MulAdd(1), Store(7)]);
    /// The residual's add (slot 0 += slot 1) and the next norm (its weight in slot 2) of the sum before it is rounded.
    pub const ADD_NORM: StepList = StepList::of(&[Add(1), Store(0), Rms, Mul(2), Store(7)]);
    pub const ADD_NORM_PLUS_ONE: StepList = StepList::of(&[Add(1), Store(0), Rms, MulPlusOne(2), Store(7)]);
    /// The embedding's scale (the first number), rounded, and the first norm (its weight in slot 1).
    pub const SCALE_NORM: StepList = StepList::of(&[Scale(0), Round, Store(0), RmsRoot, Mul(1), Store(7)]);
    /// The sandwich residual: a sublayer's output (slot 0) normed (its weight in slot 2) and added to the stream (slot 1), and the next norm (slot 3) of the rounded sum; the
    /// same with the layer's scalar (slot 5's one value) on the sum.
    pub const SANDWICH: StepList = StepList::of(&[RmsRoot, Mul(2), Round, Add(1), Round, Store(1), RmsRoot, Mul(3), Store(7)]);
    pub const SANDWICH_SCALED: StepList = StepList::of(&[RmsRoot, Mul(2), Round, Add(1), Round, ScaleBy(5), Round, Store(1), RmsRoot, Mul(3), Store(7)]);

    /// The residual's add alone, slot 0 += slot 1.
    pub const ADD: StepList = StepList::of(&[Add(1), Store(0)]);
    /// The gated residual: slot 0 = slot 0 times slot 1 + slot 2 times slot 3, the two products and the sum each rounded to fp32.
    pub const GATED_ADD: StepList = StepList::of(&[Mul(1), AddProduct(2), Store(0)]);

    /// The gated residual streams (each a group of the row): stream slot 1 += a block's output (slot 0, the same for every stream) times the stream's weight (slot 3's one
    /// value), the product rounded; and the same with the next block's norm of the rounded stream (its weight in slot 2).
    pub const STREAM_UPDATE: StepList = StepList::of(&[ScaleBy(3), Round, Add(1), Store(1)]);
    pub const STREAM_UPDATE_NORM: StepList = StepList::of(&[ScaleBy(3), Round, Add(1), Store(1), Round, RmsInTurn, MulPlusOne(2), Store(7)]);

    /// The activation of slot 0 times slot 1; `_ROUNDED`: rounded before the product.
    pub const SILU_GATE: StepList = StepList::of(&[Silu, Mul(1), Store(7)]);
    pub const SILU_GATE_ROUNDED: StepList = StepList::of(&[Silu, Round, Mul(1), Store(7)]);
    pub const SILU_PRODUCT_GATE_ROUNDED: StepList = StepList::of(&[SiluProduct, Round, Mul(1), Store(7)]);
    pub const GELU_GATE_ROUNDED: StepList = StepList::of(&[Gelu, Round, Mul(1), Store(7)]);
    /// With the first number's limit on the gate and on both ends of the up.
    pub const SILU_GATE_LIMITED: StepList = StepList::of(&[Min(0), Silu, MulClamped(1), Store(7)]);
    pub const GELU_GATE_LIMITED: StepList = StepList::of(&[Min(0), Gelu, MulClamped(1), Store(7)]);
    pub const GELU_ERF_GATE_LIMITED: StepList = StepList::of(&[Min(0), GeluErf, MulClamped(1), Store(7)]);
    pub const SILU_LIMITED_GATE: StepList = StepList::of(&[Silu, Min(0), MulClamped(1), Store(7)]);
    pub const SILU_GATE_ROUNDED_LIMITED: StepList = StepList::of(&[Min(0), Silu, Round, MulClampedDown(1), Store(7)]);
    /// The sharpened SiLU (the second number its sigmoid's factor) times the limited up plus one.
    pub const SHARP_SILU_GATE: StepList = StepList::of(&[Min(0), SiluBy(1), MulClampedPlusOne(1), Store(7)]);
    pub const SITU_GATE: StepList = StepList::of(&[Situ(1), Store(7)]);
    /// Without a gate: relu squared; the xIELU of slot 5's four numbers; the SiLU in place, and that of the value over the first number.
    pub const RELU2: StepList = StepList::of(&[Relu2, Store(7)]);
    pub const XIELU: StepList = StepList::of(&[Xielu(5), Store(7)]);
    pub const SILU: StepList = StepList::of(&[SiluProduct, Store(0)]);
    pub const MEAN_SILU: StepList = StepList::of(&[Divide(0), Round, SiluProduct, Store(0)]);
    /// An output's gate: slot 1 times the sigmoid of slot 0, rounded.
    pub const SIGMOID_GATE: StepList = StepList::of(&[Sigmoid, Round, Mul(1), Store(1)]);
    /// A layer's per-layer input: the token's own part (slot 0) times the first number, rounded, plus the context's part (slot 1), rounded, times the second number.
    pub const LAYER_INPUT: StepList = StepList::of(&[Scale(0), Round, Add(1), Round, Scale(1), Store(7)]);
}

/// A slot's memory: its first value, and the values from a row to the next and from a row's group to the next (0: every row's, every group's the same). kernels/row_steps.cu's `RowMem`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RowMem {
    p: u64,
    rs: i32,
    hs: i32,
}

/// The row kernels' one argument (kernels/row_steps.cu's `RowArgs`, which says what each part is).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowArgs {
    k: i32,
    per: i32,
    eps: f32,
    reads: u16,
    f32s: u16,
    plan: u64,
    pos: u64,
    mem: [RowMem; SLOTS],
    num: [f32; NUMS],
    lo: u64,
    hi: u64,
    experts: i64,
    tab: u64,
    ts: i64,
}

/// A call of a row kernel: a list, `rows` rows of `k` values, and the memory of each slot the list names.
#[derive(Clone, Copy)]
pub struct Rows {
    list: StepList,
    rows: u32,
    groups: u32,
    threads: Option<u32>,
    a: RowArgs,
}

impl Rows {
    pub fn new(list: StepList, rows: u32, k: i32) -> Rows {
        let a = RowArgs {
            k,
            per: EACH as i32,
            eps: 0.0,
            reads: list.reads as u16,
            f32s: 0,
            plan: 0,
            pos: 0,
            mem: [RowMem::default(); SLOTS],
            num: [0.0; NUMS],
            lo: list.code as u64,
            hi: (list.code >> 64) as u64,
            experts: 0,
            tab: 0,
            ts: 0,
        };
        Rows { list, rows, groups: 1, threads: None, a }
    }

    /// y's rows (`ys` values apart) = the norm `list` of x's (`xs` apart), with the weight `w` (slot 1).
    pub fn norm(list: StepList, (x, xs): (u64, i32), w: u64, (y, ys): (u64, i32), rows: u32, k: i32, eps: f32) -> Rows {
        Rows::new(list, rows, k).eps(eps).slot(0, x, xs).slot(1, w, 0).slot(OUT, y, ys)
    }

    /// `norm` of a LayerNorm: the weight and the bias, a row's sums by 256 threads.
    pub fn layer_norm(x: (u64, i32), (w, b): (u64, u64), y: (u64, i32), rows: u32, k: i32, eps: f32) -> Rows {
        Rows::norm(lists::LAYER_NORM, x, w, y, rows, k, eps).slot(2, b, 0).threads(256)
    }

    /// The residual's add with its norm: x += y, then out = the norm `list` of the sum before it is rounded, with the weight `w`; rows of `k`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_norm(list: StepList, x: u64, y: u64, w: u64, out: u64, rows: u32, k: i32, eps: f32) -> Rows {
        Rows::new(list, rows, k).eps(eps).slot(0, x, k).slot(1, y, k).slot(2, w, 0).slot(OUT, out, k)
    }

    /// The embedding's scale and its norm: x = x times `scale`, rounded, then out = its norm (`lists::SCALE_NORM`) with the weight `w`; rows of `k`.
    #[allow(clippy::too_many_arguments)]
    pub fn scale_norm(x: u64, scale: f32, w: u64, out: u64, rows: u32, k: i32, eps: f32) -> Rows {
        Rows::norm(lists::SCALE_NORM, (x, k), w, (out, k), rows, k, eps).num(0, scale)
    }

    /// The sandwich residual of a sublayer's output y: x += y's norm with the weight `post`, the sum times the one value `scalar` holds (0: none), then out = the sum's norm
    /// with the weight `next` (`lists::SANDWICH`); rows of `k`.
    #[allow(clippy::too_many_arguments)]
    pub fn sandwich(x: u64, y: u64, post: u64, scalar: u64, next: u64, out: u64, rows: u32, k: i32, eps: f32) -> Rows {
        let list = if scalar == 0 { lists::SANDWICH } else { lists::SANDWICH_SCALED };
        Rows::new(list, rows, k).eps(eps).slot(0, y, k).slot(1, x, k).slot(2, post, 0).slot(3, next, 0).slot(5, scalar, 0).slot(OUT, out, k)
    }

    /// The gated residual streams after a block: each of the `hc` streams of x [rows, hc, d] += the block's output o [rows, d] times its weight inj [rows, hc] (fp32).
    pub fn stream_update(x: u64, o: u64, inj: u64, rows: u32, d: i32, hc: u32) -> Rows {
        let of = Rows::new(lists::STREAM_UPDATE, rows, d).groups(hc).slot(0, o, d).slot(1, x, hc as i32 * d).slot_f32(3, inj, hc as i32);
        of.group(1, d).group(3, 1)
    }

    /// out [rows, hc, d] = each of the `hc` streams of x [rows, hc, d] normed by itself, with its weight in w [hc, d], centered on zero.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_norm(x: u64, w: u64, out: u64, rows: u32, d: i32, hc: u32, eps: f32) -> Rows {
        let of = Rows::norm(lists::NORM_PLUS_ONE_IN_TURN, (x, hc as i32 * d), w, (out, hc as i32 * d), rows, d, eps).groups(hc);
        of.group(0, d).group(1, d).group(OUT, d)
    }

    /// out [rows, inter] = the activation `list` of gu [rows, 2 inter]: the gate in a row's first half, what it multiplies in the second.
    pub fn gate(list: StepList, gu: u64, out: u64, rows: u32, inter: i32) -> Rows {
        Rows::new(list, rows, inter).slot(0, gu, 2 * inter).slot(1, gu + 2 * inter as u64, 2 * inter).slot(OUT, out, inter)
    }

    /// o [rows, k] times the sigmoid of g's rows (`gs` apart), the sigmoid rounded.
    pub fn sigmoid_gate(o: u64, (g, gs): (u64, i32), rows: u32, k: i32) -> Rows {
        Rows::new(lists::SIGMOID_GATE, rows, k).slot(0, g, gs).slot(1, o, k)
    }

    /// x += y (bf16, `n` values).
    pub fn add(x: u64, y: u64, n: usize) -> Rows {
        Rows::new(lists::ADD, 1, n as i32).slot(0, x, 0).slot(1, y, 0)
    }

    /// Slot `i`'s rows of bf16 at `p`, `stride` values from one to the next (0: the same row, a weight, for every row).
    pub fn slot(mut self, i: usize, p: u64, stride: i32) -> Rows {
        self.a.mem[i] = RowMem { p, rs: stride, hs: 0 };
        self
    }

    /// `slot` of fp32 values.
    pub fn slot_f32(mut self, i: usize, p: u64, stride: i32) -> Rows {
        self.a.f32s |= 1 << i;
        self.slot(i, p, stride)
    }

    /// Each row is `n` groups of `k` values, which go through the list each by itself, summed by 256 threads (a residual's streams); `group` says where a slot has them.
    pub fn groups(mut self, n: u32) -> Rows {
        (self.groups, self.threads) = (n, Some(256));
        self
    }

    /// Slot `i`'s groups of a row lie `stride` values apart (unsaid: every group reads the same).
    pub fn group(mut self, i: usize, stride: i32) -> Rows {
        self.a.mem[i].hs = stride;
        self
    }

    /// `steps` after the call's own, their slots to be given yet.
    pub fn then(mut self, steps: &[Step]) -> Rows {
        self.list = StepList::of(&[self.list.steps(), steps].concat());
        (self.a.reads, self.a.lo, self.a.hi) = (self.list.reads as u16, self.list.code as u64, (self.list.code >> 64) as u64);
        self
    }

    /// The call's number `i`.
    pub fn num(mut self, i: usize, v: f32) -> Rows {
        self.a.num[i] = v;
        self
    }

    /// The norms' epsilon.
    pub fn eps(mut self, eps: f32) -> Rows {
        self.a.eps = eps;
        self
    }

    /// The threads a block sums a norm's row with, in place of `norm_threads`: a thread adds every `threads`-th value, so the order of a sum, and its last bits, go with it.
    pub fn threads(mut self, threads: u32) -> Rows {
        self.threads = Some(threads);
        self
    }

    /// `OUT`'s rows at a cache's places: row r's at position `pos`[r] (int32 on the device; negative: the row is left alone), through its table (`tab` + r `ts`
    /// entries) where `tab` is not 0. `pos` 0: at its own number, as any slot's.
    pub fn placed(mut self, pos: u64, tab: u64, ts: usize) -> Rows {
        (self.a.pos, self.a.tab, self.a.ts) = (pos, tab, ts as i64);
        self
    }

    /// The rows are the order of an experts' plan (of `experts`; 0: none), those past the pairs it routes left alone.
    pub fn plan(mut self, plan: u64, experts: usize) -> Rows {
        (self.a.plan, self.a.experts) = (plan, experts as i64);
        self
    }

    /// Whether each row, or each group of one, is a block's.
    fn by_row(&self) -> bool {
        self.list.whole || self.groups > 1
    }

    /// Whether the kernels of eight shares a thread (`Shape::Eights`) take the call, a row's sum shared out over `threads`: its rows are whole 16 bytes of bf16 wherever the list reads or stores one.
    fn by_eights(&self, threads: u32) -> bool {
        let named = self.a.reads as u32 | self.list.stores;
        let on_16 = |m: &RowMem| m.p % 16 == 0 && m.rs % EACH as i32 == 0 && m.hs % EACH as i32 == 0;
        let rows = self.a.mem.iter().enumerate().all(|(i, m)| named >> i & 1 == 0 || on_16(m) && self.a.f32s >> i & 1 == 0);
        self.by_row() && rows && self.a.k % EACH as i32 == 0 && self.a.k <= EIGHTS_MOST && matches!(threads, 256 | 512 | 1024) && self.a.plan == 0
    }

    /// The blocks a row takes and their threads, on a GPU of `sms` multiprocessors. A list without a norm gives the same bits however its values are shared out: one a thread
    /// while the call's blocks are few enough for the GPU to hold them at once, which ends soonest; else 8, which reads and writes 16 bytes at a time.
    fn blocks(&mut self, sms: u32) -> Result<(u32, u32)> {
        if self.a.k < 1 {
            return err(format!("rows of {} values: not supported", self.a.k));
        }
        if self.by_row() {
            return Ok((self.groups, self.threads.map_or_else(|| norm_threads(self.a.k), Ok)?));
        }
        let of = |per: u32| (self.a.k as u32).div_ceil(per * 256);
        let per = if self.rows as u64 * of(1) as u64 <= sms as u64 * SPREAD { 1 } else { EACH };
        let blocks = of(per);
        self.a.per = per as i32;
        Ok((blocks, 256))
    }
}

/// The values of a row a thread takes at most in one read of 16 bytes.
const EACH: u32 = 8;
/// The blocks of a value a thread, for each multiprocessor, up to which a call is shared out so. Measured on 58 and on 80 multiprocessors, rows of
/// 4,096 to 16,384 values: the two ways end level at 6 to 15 such blocks a multiprocessor, by the list (at more than 20 for the two slowest, `SITU_GATE` and `MEAN_SILU`). With
/// this limit a call of up to 16 rows ends 0.01 us later than by the better way in the mean.
const SPREAD: u64 = 10;

/// The widest row that a kernel of eight shares a thread takes (kernels/row_steps.cu's `EIGHTS_MOST`).
const EIGHTS_MOST: i32 = 8192;

/// The calls a compiled kernel takes, by its kind (kernels/row_steps.cu's macros).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// A list with a norm, or one on rows of groups: a block of at most so many threads a row or group.
    Row(u32),
    /// The same calls where they are of more rows than the GPU holds blocks of so many threads for: a block of an eighth of the threads, each of which makes eight of the shares of a sum. The same bits.
    Eights,
    /// A list without one, every call.
    Each,
    /// The same, a call of a value a thread whose fp32 slots are those of the bits `f32s`, its rows neither a plan's nor a cache's.
    One { f32s: u16 },
}

/// A kernel compiled for one list, with the list and the calls its name says.
struct Compiled {
    code: u128,
    shape: Shape,
    k: ByArgs<(RowArgs,)>,
}

/// What a compiled kernel's name says: its list, as `row_KIND_LO_HI` in hexadecimal, and its shape, with the fp32 slots after the list where its kind has them.
fn code_of(name: &str) -> Option<(u128, Shape)> {
    let (kind, rest) = name.strip_prefix("row_")?.split_once('_')?;
    let mut parts = rest.split('_').map(|s| u64::from_str_radix(s, 16).ok());
    let code = parts.next()?? as u128 | (parts.next()?? as u128) << 64;
    let shape = match kind {
        "sums" => Shape::Row(1024),
        "long" => Shape::Row(512),
        "eights" => Shape::Eights,
        "each" => Shape::Each,
        "one" => Shape::One { f32s: parts.next()?? as u16 },
        _ => return None,
    };
    Some((code, shape))
}

fn compiled<T: Typed<Args = (RowArgs,)>>(dev: &Dev) -> Result<Compiled> {
    let Some((code, shape)) = code_of(T::NAME) else { return err(format!("{}: no row kernel's name", T::NAME)) };
    Ok(Compiled { code, shape, k: dev.by_args::<T>()? })
}

/// The row kernels.
pub struct RowKern {
    sums: crate::kt::row_steps,
    each: crate::kt::row_each,
    /// (a list compiled in two shapes: the narrower first)
    compiled: Vec<Compiled>,
    sms: u32,
    /// The rows of 1,024 threads each past which a call goes by eight shares a thread: one for each multiprocessor. Two such blocks beside each other on one take longer than two of an eighth of the threads,
    /// and one alone does not. A development build's GLYD_ENGINE_ROW_EIGHTS=N: N of them (a large number: never).
    many: u64,
}

impl RowKern {
    pub fn load(dev: &Dev) -> Result<RowKern> {
        Ok(RowKern {
            sums: dev.typed()?,
            each: dev.typed()?,
            compiled: vec![
                compiled::<crate::kt::row_eights_e2241b_0>(dev)?,
                compiled::<crate::kt::row_eights_e2251b_0>(dev)?,
                compiled::<crate::kt::row_eights_e2441b0223_0>(dev)?,
                compiled::<crate::kt::row_eights_e2451b0223_0>(dev)?,
                compiled::<crate::kt::row_eights_641c22012301441c_e2>(dev)?,
                compiled::<crate::kt::row_eights_2201aa012301441c_e2641c>(dev)?,
                compiled::<crate::kt::row_eights_e224011b_0>(dev)?,
                compiled::<crate::kt::row_eights_e2261b1d_0>(dev)?,
                compiled::<crate::kt::row_eights_e21b0124_0>(dev)?,
                compiled::<crate::kt::row_eights_e2251a_0>(dev)?,
                compiled::<crate::kt::row_eights_2223016a_0>(dev)?,
                compiled::<crate::kt::row_eights_e2451a012223016a_0>(dev)?,
                compiled::<crate::kt::row_sums_e2241b_0>(dev)?,
                compiled::<crate::kt::row_sums_e2251b_0>(dev)?,
                compiled::<crate::kt::row_sums_e2441b0223_0>(dev)?,
                compiled::<crate::kt::row_sums_e2451b0223_0>(dev)?,
                compiled::<crate::kt::row_sums_641c22012301441c_e2>(dev)?,
                compiled::<crate::kt::row_sums_2201aa012301441c_e2641c>(dev)?,
                compiled::<crate::kt::row_long_e224011b_0>(dev)?,
                compiled::<crate::kt::row_long_e2261b1d_0>(dev)?,
                compiled::<crate::kt::row_long_e21b0124_0>(dev)?,
                compiled::<crate::kt::row_long_e2251a_0>(dev)?,
                compiled::<crate::kt::row_long_2223016a_0>(dev)?,
                compiled::<crate::kt::row_long_e2451a012223016a_0>(dev)?,
                compiled::<crate::kt::row_one_223_0_0>(dev)?,
                compiled::<crate::kt::row_one_223_0_2>(dev)?,
                compiled::<crate::kt::row_one_24724_0_6>(dev)?,
                compiled::<crate::kt::row_one_e2240f_0_0>(dev)?,
                compiled::<crate::kt::row_one_e2240110_0_0>(dev)?,
                compiled::<crate::kt::row_one_e2240113_0_0>(dev)?,
                compiled::<crate::kt::row_one_e215_0_0>(dev)?,
                compiled::<crate::kt::row_one_e2b8_0_0>(dev)?,
                compiled::<crate::kt::row_one_210_0_0>(dev)?,
                compiled::<crate::kt::row_one_2100109_0_0>(dev)?,
                compiled::<crate::kt::row_one_e22801230108_0_0>(dev)?,
                compiled::<crate::kt::row_each_223_0>(dev)?,
                compiled::<crate::kt::row_each_24724_0>(dev)?,
                compiled::<crate::kt::row_each_e2240f_0>(dev)?,
                compiled::<crate::kt::row_each_e224010f_0>(dev)?,
                compiled::<crate::kt::row_each_e2240110_0>(dev)?,
                compiled::<crate::kt::row_each_e2240113_0>(dev)?,
                compiled::<crate::kt::row_each_e22c0f0b_0>(dev)?,
                compiled::<crate::kt::row_each_e22c130b_0>(dev)?,
                compiled::<crate::kt::row_each_e22c140b_0>(dev)?,
                compiled::<crate::kt::row_each_e22c0b0f_0>(dev)?,
                compiled::<crate::kt::row_each_e22d010f0b_0>(dev)?,
                compiled::<crate::kt::row_each_e22e310b_0>(dev)?,
                compiled::<crate::kt::row_each_e237_0>(dev)?,
                compiled::<crate::kt::row_each_e215_0>(dev)?,
                compiled::<crate::kt::row_each_e2b8_0>(dev)?,
                compiled::<crate::kt::row_each_210_0>(dev)?,
                compiled::<crate::kt::row_each_2100109_0>(dev)?,
                compiled::<crate::kt::row_each_22240112_0>(dev)?,
                compiled::<crate::kt::row_each_e22801230108_0>(dev)?,
            ],
            sms: dev.sms as u32,
            many: crate::tune!("GLYD_ENGINE_ROW_EIGHTS").and_then(|v| v.parse().ok()).unwrap_or(dev.sms as u64),
        })
    }

    /// The call `r`: by the kernel compiled for its list where there is one (one with a norm reads bf16 alone), else by the kernel that reads the list.
    ///
    /// # Safety
    /// Each slot the list reads or stores to holds the call's rows in live device memory; `placed`'s and `plan`'s addresses hold what they say.
    pub unsafe fn run(&self, s: Stream, r: &Rows) -> Result<()> {
        if r.rows == 0 {
            return Ok(());
        }
        let mut r = *r;
        let (blocks, threads) = r.blocks(self.sms)?;
        let grid = [r.rows, blocks, 1];
        match self.fixed(&r, threads) {
            Some(Compiled { k, shape: Shape::Eights, .. }) => launch!(k, grid, [threads / EACH, 1, 1], s; r.a),
            Some(c) => launch!(c.k, grid, [threads, 1, 1], s; r.a),
            None => self.run_read(s, &r, grid, threads),
        }
    }

    /// The call `r` by the kernel of eight shares a thread, or by the one of a share a thread, whatever its rows (`rowcheck`). False, and nothing run: no kernel of that form takes it.
    ///
    /// # Safety
    /// As `run`.
    #[cfg(feature = "dev")]
    pub unsafe fn run_as(&self, s: Stream, r: &Rows, eights: bool) -> Result<bool> {
        let mut r = *r;
        let (blocks, threads) = r.blocks(self.sms)?;
        let as_asked =
            |c: &&Compiled| c.code == r.list.code && if eights { c.shape == Shape::Eights } else { matches!(c.shape, Shape::Row(most) if threads <= most) };
        let Some(c) = self.compiled.iter().find(as_asked).filter(|_| !eights || r.by_eights(threads)) else { return Ok(false) };
        launch!(c.k, [r.rows, blocks, 1], [if eights { threads / EACH } else { threads }, 1, 1], s; r.a)?;
        Ok(true)
    }

    /// `run`, whichever list, by the kernel that reads it as it runs (`rowcheck`).
    ///
    /// # Safety
    /// As `run`.
    #[cfg(feature = "dev")]
    pub unsafe fn run_reading(&self, s: Stream, r: &Rows) -> Result<()> {
        let mut r = *r;
        let (blocks, threads) = r.blocks(self.sms)?;
        self.run_read(s, &r, [r.rows, blocks, 1], threads)
    }

    /// The call `r` of a list without a norm at `per` values a thread, by the kernel compiled for the list's calls of one value a thread (`one`) or by the one for its every
    /// call (`rowcheck --speed`: `run` picks between them).
    ///
    /// # Safety
    /// As `run`.
    #[cfg(feature = "dev")]
    pub unsafe fn run_so(&self, s: Stream, r: &Rows, per: u32, one: bool) -> Result<()> {
        let mut r = *r;
        r.a.per = per as i32;
        let shape = if one { Shape::One { f32s: r.a.f32s } } else { Shape::Each };
        let Some(c) = self.compiled.iter().find(|c| c.code == r.list.code && c.shape == shape) else { return err("no kernel is compiled for such a call") };
        launch!(c.k, [r.rows, (r.a.k as u32).div_ceil(per * 256), 1], [256, 1, 1], s; r.a)
    }

    /// Whether `run` takes the kernel of eight shares a thread for the call `r`.
    #[cfg(feature = "dev")]
    pub fn takes_eights(&self, r: &Rows) -> Result<bool> {
        let mut r = *r;
        let (_, threads) = r.blocks(self.sms)?;
        Ok(self.fixed(&r, threads).is_some_and(|c| c.shape == Shape::Eights))
    }

    /// What `run` gives a thread of the call `r`: 1 value or `EACH`.
    #[cfg(feature = "dev")]
    pub fn values_a_thread(&self, r: &Rows) -> Result<i32> {
        let mut r = *r;
        r.blocks(self.sms)?;
        Ok(r.a.per)
    }

    /// Whether a kernel is compiled for `list`.
    #[cfg(feature = "dev")]
    pub fn compiled(&self, list: &StepList) -> bool {
        self.compiled.iter().any(|c| c.code == list.code)
    }

    /// The first kernel compiled for the list of `r` that takes its call, in blocks of `threads`.
    fn fixed(&self, r: &Rows, threads: u32) -> Option<&Compiled> {
        let (a, by_row) = (&r.a, r.by_row());
        self.compiled.iter().filter(|c| c.code == r.list.code).find(|c| match c.shape {
            // (a slot of one value may be fp32, those read value by value not)
            Shape::Row(most) => by_row && threads <= most && a.f32s & a.reads == 0,
            Shape::Eights => r.by_eights(threads) && r.rows as u64 * r.groups as u64 * threads as u64 > self.many * 1024,
            Shape::Each => !by_row,
            Shape::One { f32s } => !by_row && a.per == 1 && a.f32s == f32s && a.plan == 0 && a.pos == 0,
        })
    }

    unsafe fn run_read(&self, s: Stream, r: &Rows, grid: [u32; 3], threads: u32) -> Result<()> {
        match r.by_row() {
            true => launch!(self.sums, grid, [threads, 1, 1], s; r.a),
            false => launch!(self.each, grid, [threads, 1, 1], s; r.a),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// kernels/steps.h and kernels/row_steps.cu hold the numbers this file sends: each step's, the slots', a list's most steps.
    #[test]
    fn the_kernels_hold_the_same_numbers() {
        let text = include_str!("../../kernels/steps.h");
        let number = |name: &str| -> Option<u8> { text.split(&format!("    {name} = ")).nth(1)?.split(',').next()?.parse().ok() };
        use Step::*;
        let steps = [
            (Round, "ROUND"),
            (Store(0), "STORE"),
            (Add(0), "ADD"),
            (Mul(0), "MUL"),
            (MulPlusOne(0), "MUL1"),
            (MulAdd(0), "FMA"),
            (AddProduct(0), "ADDP"),
            (Scale(0), "SCALE"),
            (Divide(0), "DIV"),
            (ScaleBy(0), "SCALES"),
            (Min(0), "MIN"),
            (MulClamped(0), "MULC"),
            (MulClampedDown(0), "MULCT"),
            (MulClampedPlusOne(0), "MULC1"),
            (Silu, "SILU"),
            (SiluProduct, "SILUM"),
            (SiluBy(0), "SILUB"),
            (Sigmoid, "SIGMOID"),
            (Gelu, "GELU"),
            (GeluErf, "GELUE"),
            (Relu2, "RELU2"),
            (Situ(0), "SITU"),
            (Xielu(0), "XIELU"),
            (RmsInTurn, "RMSL"),
            (Rms, "RMS"),
            (RmsRoot, "RMSQ"),
            (Center, "CENTER"),
        ];
        for (step, name) in steps {
            assert_eq!(number(&format!("ST_{name}")), Some(step.parts().0), "{step:?}");
        }
        assert_eq!(text.matches("\n    ST_").count(), steps.len() + 1, "a step this file has not (or ST_END gone)");
        for (name, n) in [("ST_SLOTS", SLOTS), ("ST_READS", READS as usize), ("ST_STEPS", STEPS), ("ST_OUT", OUT)] {
            let held = text.split(&format!("#define {name} ")).nth(1).and_then(|v| v.split_whitespace().next()?.parse().ok());
            assert_eq!(held, Some(n), "{name}");
        }
    }

    /// Each kernel compiled for a list is loaded, and its name says a list this file makes, in the block its kind takes.
    #[test]
    fn a_compiled_kernel_is_one_of_the_lists() {
        let (text, mut n) = (include_str!("steps.rs"), 0);
        for (name, _) in crate::kt::NAMES.iter().filter(|(_, f)| *f == "row_steps.cu") {
            let Some((code, shape)) = code_of(name) else {
                assert!(["row_steps", "row_each"].contains(name), "{name}: no list in the name");
                continue;
            };
            assert!(text.contains(&format!("kt::{name}>(dev)")), "{name}: a kernel that nothing loads");
            let steps: Vec<u8> = (0..STEPS).map(|i| (code >> (8 * i)) as u8).take_while(|b| *b != 0).collect();
            let sums = steps.iter().any(|b| b & 31 >= Step::RmsInTurn.parts().0);
            let by_row = sums || code == lists::STREAM_UPDATE.code;
            assert_eq!(
                by_row,
                matches!(shape, Shape::Row(_) | Shape::Eights),
                "{name}: a list with a norm, or one on rows of groups, is a block a row, no other is"
            );
            // (and has both forms: many rows of any family's norm go by the one of eight shares a thread)
            if by_row {
                let has = |of: fn(&Shape) -> bool| crate::kt::NAMES.iter().filter_map(|(name, _)| code_of(name)).any(|(c, s)| c == code && of(&s));
                assert!(has(|s| *s == Shape::Eights) && has(|s| matches!(s, Shape::Row(_))), "{name}: one form alone");
            }
            n += 1;
        }
        assert!(n > 0);
        assert_eq!(code_of("row_sums_e2241b_0"), Some((lists::NORM.code, Shape::Row(1024))));
        assert_eq!(code_of("row_each_e2240f_0"), Some((lists::SILU_GATE.code, Shape::Each)));
        assert_eq!(code_of("row_one_24724_0_6"), Some((lists::GATED_ADD.code, Shape::One { f32s: 6 })));
        assert_eq!(code_of("row_one_e2240113_0_0"), Some((lists::GELU_GATE_ROUNDED.code, Shape::One { f32s: 0 })));
        assert_eq!(code_of("row_sums_641c22012301441c_e2"), Some((lists::SANDWICH.code, Shape::Row(1024))));
        assert_eq!(code_of("row_long_e2451a012223016a_0"), Some((lists::STREAM_UPDATE_NORM.code, Shape::Row(512))));
        assert_eq!(code_of("row_eights_e2241b_0"), Some((lists::NORM.code, Shape::Eights)));
    }

    /// Which calls the kernels of eight shares a thread take: rows that are read and written 16 bytes at a time, and as many threads' shares as their blocks have an eighth of.
    #[test]
    fn eight_shares_a_thread_take_rows_of_whole_16_bytes() {
        let text = include_str!("../../kernels/row_steps.cu");
        assert_eq!(text.split("#define EIGHTS_MOST ").nth(1).and_then(|v| v.split_whitespace().next()?.parse().ok()), Some(EIGHTS_MOST));
        let norm = |x: u64, xs: i32, y: u64, k: i32| Rows::norm(lists::NORM, (x, xs), 1 << 20, (y, k), 300, k, 1e-6);
        let takes = |r: Rows, threads: u32| r.by_eights(threads);
        assert!(takes(norm(0, 6656, 1 << 30, 6656), 1024) && takes(norm(0, 9216, 1 << 30, 3840), 1024) && takes(norm(0, 1152, 1 << 30, 1152), 256));
        assert!(!takes(norm(0, 6656, 1 << 30, 6656), 128) && !takes(norm(0, 100, 1 << 30, 100), 128), "an eighth of the threads is no whole warp");
        assert!(!takes(norm(2, 6656, 1 << 30, 6656), 1024) && !takes(norm(0, 6660, 1 << 30, 6656), 1024) && !takes(norm(0, 4100, 1 << 30, 4100), 1024));
        assert!(!takes(norm(0, 6656, 8, 6656), 1024), "what a list stores lies so as well");
        assert!(!takes(norm(0, 8200, 1 << 30, 8200), 1024), "wider than what is kept of a row");
        // (a weight of one value a row is no row, and may be fp32 and anywhere)
        assert!(takes(Rows::stream_update(1 << 20, 1 << 21, 4, 300, 2048, 4), 256));
        assert!(takes(Rows::sandwich(0, 1 << 20, 1 << 21, 6, 1 << 22, 1 << 23, 300, 3840, 1e-6), 1024));
        assert!(!takes(Rows::add(0, 1 << 20, 4096), 1024), "a list without a sum has kernels of its own");
    }
}
