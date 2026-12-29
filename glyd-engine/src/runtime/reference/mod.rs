//! `Ref`, the CPU f32 reference backend (`docs/design/runtime.md` §3, decision 6): one plain function per kind, written for clarity,
//! the formula of the model's reference code. Products sum in f64 and round to f32; everything else is f32, rounded to bf16 only where a
//! kind's parameters name a rounding point (`kinds::Rounding` of a norm, `kinds::AttnRounding` of an attention, `kinds::LinearRounding` of a
//! linear attention). Its weights are held as
//! stored (`Held`: a bf16 tensor's bits, each widened to its f32 where a product reads it, half the bytes; a tied head once), its sums are in
//! a fixed order however many threads a product takes, and its exp, log, tanh, pow, sin and cos are the `libm` crate's (`Libm`): every
//! computer makes the same bits of it (`logits::tests::the_reference_is_the_same_bits_on_every_computer`).
//!
//! Tolerances, per kind, against what each test compares it to:
//!
//! | kind | against | tolerance |
//! | :--- | :--- | :--- |
//! | every kind | transformers in float32 on the same weights (`tests/runtime/*.json`) | `HF_TOL` (5e-6 of the output's scale) |
//! | attention, MLA, linear | the per-family references, which round to bf16 where vLLM or transformers hold bf16 | `BF16_TOL` (2e-2 of the output's scale) |
//! | each kind below | the engine's CUDA kernels (`glyd-engine kindcheck`, `dynamic/kindcheck.rs`) | the table below |
//!
//! The CUDA kernels against `Ref`, kind by kind (`kindcheck`: every layer of the random model of each recent family's logits case, at
//! the lossless level; a body on the GPU's own input rows, the residual's operations on the GPU's own body outputs; a prompt of 48 rows
//! and 4 decode steps, each value the largest difference over the reference's largest magnitude on a pass: the prompt's rows together, a
//! step's row alone). The bound is `kindcheck::bound`; the worst is the largest an RTX 4080 SUPER measured (2026-11-23) in three runs: the
//! default, a prompt of 60 and 6 steps, and Kimi-K3 and GLM-5.3-Flash at a prompt of 20 and 40 steps (no difference grew with the position).
//! A lossless format must first match its bf16 kernel bit for bit; the kernels hold bf16 activations, so every row has bf16's 2^-9
//! of rounding at each point where a value is stored.
//!
//! | kind (families measured) | bound | why it is not 0 | worst |
//! | :--- | :--- | :--- | :--- |
//! | attention: GQA and MQA, windows, K = V, full, partial, proportional or no rope, an in-query or own gate after a norm, heads of 64 to 512 (Gemma 4, the Qwen3.5 layout, the Nemotron-H layout, Muse Spark) | 2e-2 | `Ref` rounds where the family's readers in bf16 and the executor do (`AttnRounding`: Gemma 4's and Muse's SDPA with the rope in bf16 arithmetic, FlashAttention's bf16 probabilities and, with a rotary, its bf16 cos and sin for every other family); left: fp32 sums in another order than f64's, the GPU's exp2 and online softmax, a decode step's keys summed in parts | 5.4e-3 |
//! | latent attention: Kimi-K3's gated NoPE MLA, GLM-5.3-Flash's with the pooled-key indexer | 2e-2 | the GPU keeps the latents, the absorbed queries and the pooled keys bf16, `Ref` f32; an indexer's choice nearer than 1e-2 to another (`kindcheck::NEAR`) can go the other way, and such a row past the bound is named, not compared (one row in each run, its margin 2.3e-3); a body may leave out one row in sixteen at most (`kindcheck::near_within`), and fails past that | 1.1e-2 |
//! | compressed attention: DeepSeek-V4's window, ratio 16, ratio 4 with the indexer | 2e-2 | the window's keys and the compressed entries bf16 on the GPU; the indexer's near ties as above (2 rows of 260, 3 of 330; margins 1.2e-4 to 2.2e-3) | 7.3e-3 |
//! | Gated DeltaNet (the Qwen3.5 layout) | 3e-2 | the state fp32 on both; `Ref` rounds where the family's readers in bf16 do (`LinearRounding::Stored`: the products, the convolution's output, beta, the rule's output and the gated norm's; the GPU holds beta fp32); the GPU's prompt keeps the normed q and k bf16; the prompt's chunked (WY) form against `Ref`'s token recurrence; the per-head norm after the recurrence divides by the output's RMS, so where a head's sum cancels its error is magnified | 8.6e-3 |
//! | Kimi delta attention (Kimi-K3, GLM-5.3-Flash) | 3e-2 | as Gated DeltaNet (Kimi-K3's first layer, a step's row alone: single rows to 2.1e-2, most 3-7e-3, none growing with the position) | 2.1e-2 |
//! | Mamba-2 (the Nemotron-H layout) | 3e-2 | as Gated DeltaNet, the prompt's chunked scan | 5.6e-3 |
//! | MLP: SwiGLU, its limits, gelu-tanh, situ (Gemma 4, the Qwen3.5 layout, Kimi-K3, GLM-5.3-Flash) | 1e-2 | gate and up rounded before the activation, the activation's product rounded, down's sums in fp32 | 6.1e-3 |
//! | MoE: sigmoid routers with a choice bias, sqrt-softplus and hash routers, shared and latent experts, expert norms (the Nemotron-H layout, Muse Spark, Kimi-K3, GLM-5.3-Flash, DeepSeek-V4) | 2e-2 | each expert's activations bf16, the weighted sum's order; a router's choice near a tie as above (none past the bound) | 9.9e-3 |
//! | residual and norms: RMS (w, 1 + w, input-scaled, Kimi's two roundings), sandwich norms and the layer scalar, the gated residual, mHC's streams, the depth mix, each family's final norm and collapse (all seven) | 2e-2 | the residual bf16 after each add, the normed value rounded, mHC's Sinkhorn and the depth mix's softmax in fp32 on the GPU's bf16 inputs | 1.6e-2 |
//! | embedding: its rows, scale, norm (Muse's) and streams, with the residual's operations into the first block (every case; the residual's class) | 2e-2 | the scaled row rounded to bf16, then as the residual's operations | 6.9e-3 (A10, 2026-11-26) |
//! | head: the LM head of the GPU's own final-normed row, times its scale, soft-capped (every case; the MLP's class: one product) | 1e-2 | the product's fp32 sums in another order; the reference's head unrounded too, wherever the release rounds | 3.9e-3 (A10, 2026-11-26) |
//!
//! Each comparison runs the CUDA backend's entry point of its kind (`runtime::cuda`: the executor's own operations through `Dyn::op`). The
//! embedding (its rows, scale, norm and streams, with the residual's operations into the first block) is held at the residual's bound; the
//! head (the LM head's product of the GPU's own final-normed row and its soft-cap, both in floats) at the MLP's, the same
//! arithmetic of one product. Not compared kind by kind: MTP heads (their blocks are the kinds above). Ibis's kinds (Qwen3.8-Flash-Next: the gated residuals and the final
//! mixer, the indexer on GQA, the n-gram embedding) are `kindcheck`'s cases `qwen4x` and `qwen4x-s2`: on an A10 its Gated DeltaNet
//! 1.3e-2, its attention over the indexer's picks 4.7e-3, its experts 6.6e-3, the residuals 9.8e-3; the n-gram embedding, which adds its
//! output into the streams in place, is compared by the streams it leaves (8.2e-3; its own output, the streams' change, 9.8e-3 of its
//! largest magnitude, printed and not judged). The family's two random models whole are held too: the executor's logits against `Ref`'s on
//! the executor's own routers' choices (`logitscheck`, `paritycheck`: `logits::held_on_choices`), and `Ref` against Ibis's own engine's
//! rows (`describe_tests::ibis_model_on_the_reference_against_ibis_engine`: KL mean 8.5e-6, max 5.0e-5).
//!
//! A mixture of experts' router can be told the experts to take (`RefLayer::take`, `ffn::route_taking`): a check then holds an engine to
//! `Ref` on the engine's own choices, where a near tie taken the other way would move a row by more than arithmetic does. The choice's
//! distance from the router's own is by the router's ranks (`ffn::margin_between`).

pub mod attention;
pub mod audio;
pub mod comp;
pub mod ffn;
pub mod linear;
pub mod mamba;
pub mod mla;
pub mod model;
pub mod mtp;
pub mod ngram;
pub mod norm;
pub mod rope;
pub mod short_conv;
pub mod tower;
pub mod vision;

#[cfg(test)]
mod hf_tests;
#[cfg(all(test, feature = "dev"))]
mod ref_tests;
#[cfg(any(test, feature = "dev"))]
pub(crate) mod testing;

use super::backend::{
    Arenas, Backend, Captured, Collective, DeviceId, DeviceInfo, Format, HostTensor, KindRef, LayerDesc, LayerImpl, Placement, StepCx, StepShape, Support,
    WeightSource,
};
use super::kinds::{Act, Block, Body, Ffn, Mixer, Residual, Rounding};
use crate::ffi::{err, Error, Result};
use std::collections::HashMap;

/// Against transformers in float32: the largest difference over the largest output magnitude.
pub const HF_TOL: f32 = 5e-6;
/// Against a reference that rounds to bf16 between operations.
pub const BF16_TOL: f32 = 2e-2;

/// The reference's exp, log, log(1 + x), tanh, pow, sin and cos: the `libm` crate's (musl's, in Rust, plain IEEE arithmetic), so that every computer computes
/// the same bits of them, where each system's own (the standard library's `f32::exp` and the like call it) rounds some values otherwise: Apple's and glibc's
/// differ on most of a sweep of 4,000,000 points of each, and on 25 of the 4,096 first powers `d^-0.5`. With its sums in a fixed order, the reference is then
/// the same bits on every computer (`logits::tests::the_reference_is_the_same_bits_on_every_computer`), and its rows recorded on one hold a run on another.
pub trait Libm: Sized {
    fn lexp(self) -> Self;
    fn lln(self) -> Self;
    fn lln_1p(self) -> Self;
    fn ltanh(self) -> Self;
    fn lpowf(self, y: Self) -> Self;
    fn lsin(self) -> Self;
    fn lcos(self) -> Self;
}

impl Libm for f32 {
    fn lexp(self) -> f32 {
        libm::expf(self)
    }
    fn lln(self) -> f32 {
        libm::logf(self)
    }
    fn lln_1p(self) -> f32 {
        libm::log1pf(self)
    }
    fn ltanh(self) -> f32 {
        libm::tanhf(self)
    }
    fn lpowf(self, y: f32) -> f32 {
        libm::powf(self, y)
    }
    fn lsin(self) -> f32 {
        libm::sinf(self)
    }
    fn lcos(self) -> f32 {
        libm::cosf(self)
    }
}

impl Libm for f64 {
    fn lexp(self) -> f64 {
        libm::exp(self)
    }
    fn lln(self) -> f64 {
        libm::log(self)
    }
    fn lln_1p(self) -> f64 {
        libm::log1p(self)
    }
    fn ltanh(self) -> f64 {
        libm::tanh(self)
    }
    fn lpowf(self, y: f64) -> f64 {
        libm::pow(self, y)
    }
    fn lsin(self) -> f64 {
        libm::sin(self)
    }
    fn lcos(self) -> f64 {
        libm::cos(self)
    }
}

/// `x` rounded to bf16 (to nearest, ties to even), as an f32.
pub fn bf16(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).lexp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// torch's softplus (beta 1, threshold 20: above it, x).
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.lexp().lln_1p()
    }
}

/// An activation of `kinds::Act`.
pub fn act(a: Act, x: f32) -> f32 {
    match a {
        Act::Sigmoid => sigmoid(x),
        Act::Silu => silu(x),
        Act::GeluTanh => 0.5 * x * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).ltanh()),
        Act::Gelu => (0.5 * x as f64 * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2))) as f32,
        Act::QuickGelu => x * sigmoid(1.702 * x),
        Act::Relu2 => {
            let r = x.max(0.0);
            r * r
        }
        Act::Situ { beta, .. } => beta * (x / beta).ltanh() * sigmoid(x),
        Act::SwigluOai { alpha } => x * sigmoid(alpha * x),
        // (its numbers are its MLP's roles: `xielu`, which `ffn::mlp` gives them)
        Act::Xielu => panic!("the xIELU's four numbers are its MLP's roles: reference::xielu"),
    }
}

/// The xIELU (`Act::Xielu`) of `x` by its four numbers as stored, [alpha_p, alpha_n, beta, eps]: a_p = softplus(alpha_p), a_n = beta + softplus(alpha_n);
/// x > 0, a_p x x + beta x; else (expm1(min(x, eps)) - x) a_n + beta x, in f32 (llama.cpp's `op_xielu`, its factors made in f32 of the stored numbers).
pub fn xielu(p: [f32; 4], x: f32) -> f32 {
    let [ap, an, beta, eps] = p;
    let (ap, an) = (softplus(ap), beta + softplus(an));
    if x > 0.0 {
        ap * x * x + beta * x
    } else {
        (libm::expm1f(x.min(eps)) - x) * an + beta * x
    }
}

/// A gated pair: act(g) u, with situ's cap on the up (u -> linear tanh(u / linear)) and the gpt-oss SwiGLU's shift of it (u -> u + 1).
pub fn gated(a: Act, g: f32, u: f32) -> f32 {
    match a {
        Act::Situ { linear, .. } => act(a, g) * linear * (u / linear).ltanh(),
        Act::SwigluOai { .. } => act(a, g) * (u + 1.0),
        _ => act(a, g) * u,
    }
}

/// The error function, to within 1.2e-7 (Numerical Recipes' erfc by Chebyshev fit).
pub fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let p = [-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277];
    let poly = p.iter().rev().fold(0.0, |acc, &c| acc * t + c);
    let erfc = t * (-z * z + poly).lexp();
    if x >= 0.0 {
        1.0 - erfc
    } else {
        erfc - 1.0
    }
}

/// W [rows, cols] times x, each row's sum in f64, rounded to f32. A product of 2^19 weights or more has its rows split over threads, one for each 2^18
/// weights up to the computer's cores (`matvec_on`; on an A10 machine's 30 cores, 64 rows of three random cases, the fastest in all of a thread each 2^16
/// to 2^20 weights), each thread's rows four at a time (`rows_into`): a row's sum is the same terms in the same order whichever thread
/// takes it and whatever rows beside it, so the result is the same bits (`tests::a_product_over_threads_is_the_same_bits`).
/// The weights may be held as bf16 (`Wt`): each is widened to the f32 it stands for where the sum reads it, so a product of a bf16 matrix is the bits of the
/// same matrix held in f32.
pub fn matvec<T: Wt>(w: &[T], cols: usize, x: &[f32]) -> Vec<f32> {
    let on = threads().min(w.len() >> 18);
    if ROUNDED.get().is_none() {
        return matvec_on(w, cols, x, on);
    }
    let x: Vec<f32> = x.iter().map(|&v| by_chance(v)).collect();
    matvec_on(w, cols, &x, on).into_iter().map(by_chance).collect()
}

thread_local! {
    /// Where the products made on this thread (`matvec`) round what they read and what they give to bf16 by chance (`products_rounded`): the state of the chances. None: they do not.
    static ROUNDED: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// What `f` gives where every product it makes on this thread reads its input and gives its output in bf16, as an engine that stores both so does, each value rounded to one of its two
/// neighbours by chance, the nearer the likelier (their mean is the value). `seed` names the chances: the same seed, the same sums. Rounding to the nearest is one draw of many, which can
/// happen to move a model's logits hardly at all; the mean over several seeds is how far that rounding moves them. A check's.
pub fn products_rounded<T>(seed: u64, f: impl FnOnce() -> T) -> T {
    struct Back(Option<u64>);
    impl Drop for Back {
        fn drop(&mut self) {
            ROUNDED.set(self.0);
        }
    }
    let _back = Back(ROUNDED.replace(Some(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15))));
    f()
}

/// `v` as one of the two bf16 values beside it, by the next chance of `products_rounded`; a value that bf16 holds, and one that is not finite, as `bf16` gives it.
fn by_chance(v: f32) -> f32 {
    let bits = v.to_bits();
    let (kept, cut) = (bits & 0xffff_0000, bits & 0xffff);
    let Some(state) = ROUNDED.get().filter(|_| cut != 0 && v.is_finite()) else { return bf16(v) };
    // (a linear congruential step; its high bits are the chance)
    let next = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    ROUNDED.set(Some(next));
    f32::from_bits(if cut > (next >> 40) as u32 & 0xffff { kept + 0x1_0000 } else { kept })
}

/// The threads asked for (`set_threads`); 0: the computer's cores.
static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The most threads a product (`matvec`) or a tower's rows take from now on: `n`, at least one; 0 gives the computer's cores back. The CPU backend
/// sets it from `--cpu-threads`. No bit of any result depends on it (`tests::a_product_over_threads_is_the_same_bits`).
pub fn set_threads(n: usize) {
    THREADS.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// The most threads a product or a tower's rows take: those `set_threads` asked for, else the computer's cores.
pub fn threads() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    match THREADS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        n => n,
    }
}

/// A weight as a product reads it: an f32, or a bf16's bits (the f32 whose low half is zero: exact).
pub trait Wt: Copy + Send + Sync {
    fn f(self) -> f32;
}

impl Wt for f32 {
    #[inline(always)]
    fn f(self) -> f32 {
        self
    }
}

impl Wt for u16 {
    #[inline(always)]
    fn f(self) -> f32 {
        f32::from_bits((self as u32) << 16)
    }
}

/// `matvec` of a held matrix's values, as it holds them (`Held::w`).
pub fn matvec_w(w: W, cols: usize, x: &[f32]) -> Vec<f32> {
    match w {
        W::F32(v) => matvec(v, cols, x),
        W::Bf16(v) => matvec(v, cols, x),
    }
}

/// `matvec` with its rows in `threads` runs of consecutive rows, each on a thread of its own (one or none: on this thread).
pub fn matvec_on<T: Wt>(w: &[T], cols: usize, x: &[f32], threads: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), cols);
    let rows = w.chunks(cols).len();
    let mut out = vec![0f32; rows];
    if threads <= 1 || rows < 2 {
        rows_into(w, cols, x, &mut out);
        return out;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (o, part) in out.chunks_mut(per).zip(w.chunks(per * cols)) {
            s.spawn(move || rows_into(part, cols, x, o));
        }
    });
    out
}

/// The rows of `w` (each `cols` long, the last perhaps shorter) times x into `out`, four at a time: each row's sum the terms of a row alone in the same
/// order, from the same start (an empty sum's), the four sums kept in flight together.
fn rows_into<T: Wt>(w: &[T], cols: usize, x: &[f32], out: &mut [f32]) {
    let zero: f64 = std::iter::empty::<f64>().sum();
    let one = |r: &[T]| r.iter().zip(x).fold(zero, |s, (&a, &b)| s + a.f() as f64 * b as f64) as f32;
    for (o, part) in out.chunks_mut(4).zip(w.chunks(4 * cols)) {
        if o.len() < 4 || part.len() < 4 * cols {
            o.iter_mut().zip(part.chunks(cols)).for_each(|(y, r)| *y = one(r));
            continue;
        }
        let (a, b, c, d) = (&part[..cols], &part[cols..2 * cols], &part[2 * cols..3 * cols], &part[3 * cols..]);
        let mut s = [zero; 4];
        for ((((&a, &b), &c), &d), &x) in a.iter().zip(b).zip(c).zip(d).zip(x) {
            let x = x as f64;
            s[0] += a.f() as f64 * x;
            s[1] += b.f() as f64 * x;
            s[2] += c.f() as f64 * x;
            s[3] += d.f() as f64 * x;
        }
        o.iter_mut().zip(s).for_each(|(y, s)| *y = s as f32);
    }
}

/// x / sqrt(sum(x^2) + eps), in place.
pub fn l2norm(x: &mut [f32], eps: f32) {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

/// A dot product in f64, rounded to f32.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32
}

/// In place softmax over `s`.
pub fn softmax(s: &mut [f32]) {
    let m = s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
    let mut z = 0f64;
    for v in s.iter_mut() {
        *v = (*v - m).lexp();
        z += *v as f64;
    }
    for v in s.iter_mut() {
        *v = (*v as f64 / z) as f32;
    }
}

/// A held tensor's values as a product reads them (`Held::w`).
#[derive(Clone, Copy, Debug)]
pub enum W<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
}

impl<'a> W<'a> {
    pub fn len(&self) -> usize {
        match self {
            W::F32(v) => v.len(),
            W::Bf16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values `at..at + n`.
    pub fn part(self, at: usize, n: usize) -> W<'a> {
        match self {
            W::F32(v) => W::F32(&v[at..][..n]),
            W::Bf16(v) => W::Bf16(&v[at..][..n]),
        }
    }

    /// The values `at..at + n` as f32 (a row of an embedding).
    pub fn row(self, at: usize, n: usize) -> Vec<f32> {
        match self.part(at, n) {
            W::F32(v) => v.to_vec(),
            W::Bf16(v) => v.iter().map(|&h| h.f()).collect(),
        }
    }
}

/// A tensor as the reference holds it: f32, or where every value is a bf16 and there are `HALF_FROM` or more of them (a checkpoint's bf16 matrices, and its
/// FP8 and FP4 ones decoded to bf16), their bf16 bits: half the bytes, each value widened to the same f32 where a product reads it (`matvec`), so the sums are
/// the same terms in the same order. Read whole as f32 (`f32s`), a bf16 tensor is widened once and kept.
#[derive(Clone, Debug)]
pub struct Held {
    pub shape: Vec<usize>,
    /// (shared by its clones: a looped run's passes hold one copy of a block's weights, `RefModel::load`)
    vals: std::sync::Arc<Vals>,
    wide: std::sync::OnceLock<Vec<f32>>,
}

#[derive(Clone, Debug)]
enum Vals {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

/// The fewest values a tensor held as bf16 has (`Held`): a norm's weights stay f32, read whole where they are read.
pub const HALF_FROM: usize = 1 << 16;

impl Held {
    /// `data` of `shape`, held as bf16 where `Held` says.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Held {
        let vals = if data.len() >= HALF_FROM && data.iter().all(|x| x.to_bits() & 0xffff == 0) {
            Vals::Bf16(data.iter().map(|x| (x.to_bits() >> 16) as u16).collect())
        } else {
            Vals::F32(data)
        };
        Held { shape, vals: std::sync::Arc::new(vals), wide: std::sync::OnceLock::new() }
    }

    /// The values as a product reads them.
    pub fn w(&self) -> W<'_> {
        match &*self.vals {
            Vals::F32(v) => W::F32(v),
            Vals::Bf16(v) => W::Bf16(v),
        }
    }

    /// The values as f32 (a bf16 tensor's widened once, then kept).
    pub fn f32s(&self) -> &[f32] {
        match &*self.vals {
            Vals::F32(v) => v,
            Vals::Bf16(v) => self.wide.get_or_init(|| v.iter().map(|&h| h.f()).collect()),
        }
    }

    pub fn len(&self) -> usize {
        self.w().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The same values held in f32 (a check's: what a bf16 tensor is held to).
    #[cfg(test)]
    pub fn widened(&self) -> Held {
        Held { shape: self.shape.clone(), vals: std::sync::Arc::new(Vals::F32(self.f32s().to_vec())), wide: std::sync::OnceLock::new() }
    }

    /// The bytes it holds: its values, and their f32 copy where one was made.
    pub fn bytes(&self) -> usize {
        let held = match &*self.vals {
            Vals::F32(v) => 4 * v.len(),
            Vals::Bf16(v) => 2 * v.len(),
        };
        held + self.wide.get().map_or(0, |w| 4 * w.len())
    }
}

/// A layer's weights by role (`kinds`), as `Held` holds them; and, where the reference simulates a release's quantizations of its activations
/// (`RefModel::simulate`), the block of their E4M3 (`sim`, 32: the form of src/cpu_fp4.rs `Sim::B32`; 0: none) and the roles whose matrices are stored
/// quantized, whose products take their input so rounded (`quantized`).
#[derive(Clone, Debug, Default)]
pub struct Params {
    pub t: HashMap<String, Held>,
    pub sim: usize,
    pub quantized: std::collections::HashSet<String>,
}

impl Params {
    pub fn new() -> Params {
        Params::default()
    }

    pub fn put(&mut self, role: &str, shape: &[usize], data: Vec<f32>) {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{role}");
        self.t.insert(role.to_string(), Held::new(shape.to_vec(), data));
    }

    pub fn has(&self, role: &str) -> bool {
        self.t.contains_key(role)
    }

    pub fn opt(&self, role: &str) -> Option<&[f32]> {
        self.t.get(role).map(Held::f32s)
    }

    /// `role`'s values as a product reads them.
    pub fn w(&self, role: &str) -> Result<W<'_>> {
        self.t.get(role).map(Held::w).ok_or_else(|| Error(format!("no weight for role {role}")))
    }

    /// The bytes every weight holds (`Held::bytes`).
    pub fn bytes(&self) -> usize {
        self.t.values().map(Held::bytes).sum()
    }

    /// Every weight held in f32 (a check's).
    #[cfg(test)]
    pub fn widen(&mut self) {
        self.t.values_mut().for_each(|t| *t = t.widened());
    }

    pub fn vec(&self, role: &str) -> Result<&[f32]> {
        self.opt(role).ok_or_else(|| Error(format!("no weight for role {role}")))
    }

    /// `x` as the release's simulation rounds a quantized product's input (the bf16 it holds, to E4M3 in blocks of `sim`: `cpu_fp4::fp8_sim`), or as it is where
    /// the reference simulates none.
    pub fn fp8(&self, x: &[f32]) -> Vec<f32> {
        let mut q = x.to_vec();
        self.quantize(&mut q, crate::cpu_fp4::fp8_sim, self.sim);
        q
    }

    /// `x` in place as the release's simulation rounds it where the reference simulates one: the bf16 it holds, then `quant` in blocks of `block`.
    pub fn quantize(&self, x: &mut [f32], quant: fn(&mut [f32], usize), block: usize) {
        if self.sim > 0 {
            x.iter_mut().for_each(|v| *v = bf16(*v));
            quant(x, block);
        }
    }

    /// Whether `role` is a product here, dense or low-rank.
    pub fn has_prod(&self, role: &str) -> bool {
        self.has(role) || (self.has(&format!("{role}_a")) && self.has(&format!("{role}_b")))
    }

    /// The dense product `role` on x with the matrix's values rounded to bf16 first, accumulated in fp32 (a router a reader holds in bf16:
    /// `kinds::Router::rounded`).
    pub fn prod_rounded(&self, role: &str, x: &[f32]) -> Result<Vec<f32>> {
        let w = self.t.get(role).ok_or_else(|| Error(format!("no weight for role {role}")))?;
        if w.shape.len() != 2 || w.shape[1] != x.len() {
            return err(format!("{role}: shape {:?} on an input of {}", w.shape, x.len()));
        }
        let rounded: Vec<f32> = w.f32s().iter().map(|&v| bf16(v)).collect();
        Ok(matvec(&rounded, x.len(), x))
    }

    /// The product `role` on x (dense [out, in], or `role_b (role_a x)`), plus `role_bias` where there is one.
    pub fn prod(&self, role: &str, x: &[f32]) -> Result<Vec<f32>> {
        let q;
        let x = if self.sim > 0 && self.quantized.contains(role) {
            q = self.fp8(x);
            &q[..]
        } else {
            x
        };
        let mut y = if let Some(w) = self.t.get(role) {
            if w.shape.len() != 2 || w.shape[1] != x.len() {
                return err(format!("{role}: shape {:?} on an input of {}", w.shape, x.len()));
            }
            matvec_w(w.w(), x.len(), x)
        } else {
            let (a, b) = (self.t.get(&format!("{role}_a")), self.t.get(&format!("{role}_b")));
            match (a, b) {
                (Some(a), Some(b)) => {
                    let mid = matvec_w(a.w(), x.len(), x);
                    matvec_w(b.w(), mid.len(), &mid)
                }
                _ => return err(format!("no weight for role {role}")),
            }
        };
        if let Some(b) = self.opt(&format!("{role}_bias")) {
            y.iter_mut().zip(b).for_each(|(v, &b)| *v += b);
        }
        Ok(y)
    }
}

impl WeightSource for Params {
    fn format(&self, role: &str) -> Option<Format> {
        self.has(role).then_some(Format::F32)
    }
    fn f32(&self, role: &str) -> Option<HostTensor> {
        self.t.get(role).map(|t| HostTensor { shape: t.shape.clone(), data: t.f32s().to_vec() })
    }
}

/// Every role a block may use, with the low-rank and bias forms of the products; `build` takes the ones the source has.
fn roles(b: &Block) -> Vec<String> {
    let prods: &[&str] = match &b.body {
        Body::Mixer(Mixer::Attention(_)) => &["q", "k", "v", "o", "g", "rel", "sink_proj", "k_dconv_proj", "v_dconv_proj"],
        Body::Mixer(Mixer::Mla(_)) => {
            &["q", "q_a", "q_b", "kv_a", "kv_b", "o", "g", "indexer_wq_b", "indexer_wk", "indexer_weights", "indexer_pool_gate", "indexer_pool_value"]
        }
        Body::Mixer(Mixer::Linear(_)) => &["qkv", "q", "k", "v", "beta", "decay", "gate", "o"],
        Body::Mixer(Mixer::Compressed(_)) => &["q_a", "q_b", "kv", "o_a", "o_b", "g", "comp_kv", "comp_gate", "idx_kv", "idx_gate", "idx_q_b", "idx_weights"],
        Body::Mixer(Mixer::Mamba2(_) | Mixer::ShortConv(_)) => &["in", "o"],
        Body::Ngram(_) => &["key", "value"],
        Body::PerLayer(_) => &["gate", "proj"],
        Body::Ffn(_) => &[
            "gate",
            "up",
            "gate_up",
            "down",
            "router",
            "shared_gate",
            "shared_up",
            "shared_gate_up",
            "shared_down",
            "shared_router",
            "latent_down",
            "latent_up",
        ],
    };
    let vecs = [
        "q_norm",
        "k_norm",
        "v_norm",
        "q_a_norm",
        "kv_a_norm",
        "k_rope_norm",
        "sinks",
        "conv",
        "conv_bias",
        "a_log",
        "d",
        "dt_bias",
        "norm",
        "norm_in",
        "norm_in_bias",
        "norm_out",
        "norm_out_bias",
        "res_gate",
        "indexer_k_norm",
        "indexer_k_norm_bias",
        "indexer_pool_ape",
        "indexer_pool_norm",
        "indexer_q_norm",
        "indexer_q_norm_bias",
        "indexer_scale_s",
        "indexer_scale_b",
        "q_scale_s",
        "q_scale_b",
        "rope_alpha",
        "index_qk",
        "index_q_norm",
        "index_k_norm",
        "mix_down",
        "mix_up",
        "inject",
        "ngram",
        "norm_key",
        "norm_conv",
        "mix_u",
        "mix_v",
        "expert_scale",
        // (each expert's output's own norm's weights, Ergo's: the routed experts' a row an expert, the shared expert's)
        "expert_out_norm",
        "shared_out_norm",
        // (the xIELU's four numbers, `Act::Xielu`, of an MLP's activation)
        "act_alpha_p",
        "act_alpha_n",
        "act_beta",
        "act_eps",
        // (a gated norm's two products, `NormKind::GatedRms`, of a block's norm before or after it)
        "norm_in_gate_down",
        "norm_in_gate_up",
        "norm_out_gate_down",
        "norm_out_gate_up",
        // (an output gate's bias a head, `GateFrom::OwnBias`)
        "g_head_bias",
        // (Inkling's and Inkling 2's attention: the relative bank, the convolutions, the clips' scales, the key and value inputs' norms; the normed depth
        // mix's queries)
        "rel_table",
        "k_conv",
        "v_conv",
        "o_conv",
        "out_conv",
        "k_dconv",
        "v_dconv",
        "q_scale",
        "rel_scale",
        "k_in_norm",
        "v_in_norm",
        "mix_query",
        // (a later pass's message gates, Inkling 2 Mini's: `kinds::Between::Messages`)
        "msg_down",
        "msg_forget",
        "msg_gain",
        "msg_k_down",
        "msg_k_forget",
        "msg_k_gain",
        "msg_v_down",
        "msg_v_forget",
        "msg_v_gain",
    ];
    let mut r: Vec<String> = Vec::new();
    for p in prods {
        for s in ["", "_a", "_b", "_bias"] {
            r.push(format!("{p}{s}"));
        }
    }
    r.extend(vecs.iter().map(|s| s.to_string()));
    r
}

/// A residual gate's two factors per channel (Muse): w = g / T, b = sigmoid(w), a = sqrt(max(sigmoid(-w) (1 + b), 1e-3)).
pub fn residual_gate(g: &[f32], temperature: f32) -> (Vec<f32>, Vec<f32>) {
    residual_gate_of(g, crate::runtime::kinds::GateP::muse(temperature))
}

/// A residual gate's two factors per channel by its kind (`GateP`): Muse's (`residual_gate`); or with no floor (`GateP::unfloored`, Ergo's
/// `ErgoResidualGate`): w = g / T, b = sigmoid(w), a = sqrt(1 + b) exp(-softplus(w) / 2), as the family's reader writes it (sqrt(1 - b^2), with no
/// cancellation where b is near 1).
pub fn residual_gate_of(g: &[f32], p: crate::runtime::kinds::GateP) -> (Vec<f32>, Vec<f32>) {
    // (the gate the GGUF converter folded: the residual's factor as stored, the output's factor 1, b being in the output norm's weight)
    if p.merged {
        return (g.to_vec(), vec![1.0; g.len()]);
    }
    if p.unfloored {
        return g
            .iter()
            .map(|&g| {
                let w = g / p.temperature;
                let b = sigmoid(w);
                ((1.0 + b).sqrt() * (-0.5 * softplus(w)).lexp(), b)
            })
            .unzip();
    }
    let temperature = p.temperature;
    g.iter()
        .map(|&g| {
            let w = g / temperature;
            let b = sigmoid(w);
            ((sigmoid(-w) * (1.0 + b)).max(1e-3).sqrt(), b)
        })
        .unzip()
}

/// `n` on each group of `group` values of `x` (a stream at a time), with each group's part of the weight `w`.
pub fn norm_groups(n: &crate::runtime::kinds::Norm, x: &[f32], w: Option<&[f32]>, group: usize) -> Vec<f32> {
    x.chunks(group).enumerate().flat_map(|(i, c)| norm::norm(n, c, w.map(|w| &w[i * group..][..group]), None)).collect()
}

/// Ibis's gated residual on one token's `n` streams `xt` [n hidden]: each stream normed by `norm` (its weight `w`) into nx; the mix m =
/// sigmoid(up silu(down nx / n)); the block's input the mean over the streams of m_s nx_s; and with `inject`, the streams' weights of the
/// block's output 2 sigmoid(inject nx / n) (the final mixer has none).
pub fn gated_mix(
    n: usize,
    norm: &crate::runtime::kinds::Norm,
    w: &[f32],
    down: &[f32],
    up: &[f32],
    inject: Option<&[f32]>,
    xt: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (width, d) = (xt.len(), xt.len() / n.max(1));
    let rank = down.len() / width.max(1);
    if n * d != width || w.len() != width || rank * width != down.len() || up.len() != down.len() || inject.is_some_and(|i| i.len() != n * width) {
        return err(format!(
            "gated residual: weights of {}, {}, {} and {:?} values for {n} streams of {d}",
            w.len(),
            down.len(),
            up.len(),
            inject.map(<[f32]>::len)
        ));
    }
    let nx = norm_groups(norm, xt, Some(w), d);
    let mid: Vec<f32> = matvec(down, width, &nx).into_iter().map(|v| silu(v / n as f32)).collect();
    let m: Vec<f32> = matvec(up, rank, &mid).into_iter().map(sigmoid).collect();
    let input = (0..d).map(|i| ((0..n).map(|s| m[s * d + i] as f64 * nx[s * d + i] as f64).sum::<f64>() / n as f64) as f32).collect();
    let inj = inject.map_or(Vec::new(), |i| matvec(i, width, &nx).into_iter().map(|v| 2.0 * sigmoid(v / n as f32)).collect());
    Ok((input, inj))
}

/// The low-rank mix of an attention's heads' outputs with each other (`Comp::head_mix`, `Mla::head_mix`): `o` [heads, width] becomes (I + V U^T) o over the
/// head axis, each head's output plus sum_r V[h][r] (sum_g U[g][r] o_g), channel by channel; `u` and `v` [heads, rank]. The sums in f64, the result f32.
pub fn head_mix(u: &[f32], v: &[f32], heads: usize, rank: usize, o: &mut [f32]) -> Result<()> {
    let w = o.len() / heads.max(1);
    if rank == 0 || u.len() != heads * rank || v.len() != heads * rank || w * heads != o.len() {
        return err(format!("a mix of the heads' outputs: U of {}, V of {} values for {heads} heads at rank {rank}, on {} values", u.len(), v.len(), o.len()));
    }
    let mut low = vec![0f64; rank * w];
    for (r, row) in low.chunks_mut(w.max(1)).enumerate() {
        for (ch, l) in row.iter_mut().enumerate() {
            *l = (0..heads).map(|g| u[g * rank + r] as f64 * o[g * w + ch] as f64).sum();
        }
    }
    for h in 0..heads {
        for ch in 0..w {
            let add: f64 = (0..rank).map(|r| v[h * rank + r] as f64 * low[r * w + ch]).sum();
            o[h * w + ch] = (o[h * w + ch] as f64 + add) as f32;
        }
    }
    Ok(())
}

/// The heads' mix held whole (`Comp::mix_whole`, `Mla::mix_whole`: the GGUF converter's I + V U^T): `o` [heads, width] becomes m o over the head axis,
/// o_h <- sum_g m[h][g] o_g channel by channel, `m` [heads, heads] row-major, in f64 as `head_mix`.
pub fn head_mix_whole(m: &[f32], heads: usize, o: &mut [f32]) -> Result<()> {
    let w = o.len() / heads.max(1);
    if heads == 0 || m.len() != heads * heads || w * heads != o.len() {
        return err(format!("a mix of the heads' outputs held whole: {} values for {heads} heads, on {} values", m.len(), o.len()));
    }
    let old = o.to_vec();
    for h in 0..heads {
        for ch in 0..w {
            o[h * w + ch] = (0..heads).map(|g| m[h * heads + g] as f64 * old[g * w + ch] as f64).sum::<f64>() as f32;
        }
    }
    Ok(())
}

/// mHC's weights for one token: the input's weights over the streams (pre), the output's (post) and the streams' mixing comb[j][k]
/// (from stream j into stream k), from the streams x [n, hidden] (transformers' `DeepseekV4HyperConnection`).
/// mHC's collapse of a token's streams `xt` (n of `d`) into a block's input by the weights `w`: the fp32 sum, rounded once where the streams round (`Once`, the
/// release's `.to(x.dtype)`; `Twice`, transformers' bf16: the fp32 collapse of the bf16 streams rounded once, `.to(hidden_streams.dtype)`).
pub fn collapse(s: &crate::runtime::kinds::StreamsP, w: &[f32], xt: &[f32], d: usize) -> Vec<f32> {
    let round = s.rounding != Rounding::F32;
    (0..d).map(|i| (0..w.len()).map(|j| w[j] * xt[j * d + i]).sum::<f32>()).map(|v| if round { bf16(v) } else { v }).collect()
}

pub fn hc_weights(s: &crate::runtime::kinds::StreamsP, p: &Params, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>, Vec<Vec<f32>>)> {
    let n = s.streams;
    let r = s.norm_factor(x);
    // (streams that keep apart, `StreamsP::apart`: an input and an output weight a stream, the product of the streams as they are times the norm's
    // factor after, as the family's readers compute it (`hc_fn(x_flat) * rsqrt`); the mixing is the identity: stream k's own value and no other's)
    if let Some(magnitude) = s.apart {
        let (f, base, scale) = (p.vec("hc_fn")?, p.vec("hc_base")?, p.vec("hc_scale")?);
        if f.len() != 2 * n * x.len() || base.len() != 2 * n || scale.len() != 2 {
            return err(format!("weights of {}, {} and {} values for {n} streams of {} that do not mix", f.len(), base.len(), scale.len(), x.len() / n.max(1)));
        }
        let w: Vec<f32> = matvec(f, x.len(), x).into_iter().map(|v| v * r).collect();
        let pre = (0..n).map(|i| sigmoid(w[i] * scale[0] + base[i]) + s.eps).collect();
        let post = (0..n).map(|i| magnitude * sigmoid(w[n + i] * scale[1] + base[n + i]) + s.eps).collect();
        let own = (0..n).map(|j| (0..n).map(|k| if j == k { 1.0 } else { 0.0 }).collect()).collect();
        return Ok((pre, post, own));
    }
    let xn: Vec<f32> = x.iter().map(|v| v * r).collect();
    let (f, base, scale) = (p.vec("hc_fn")?, p.vec("hc_base")?, p.vec("hc_scale")?);
    if f.len() != (2 + n) * n * x.len() || base.len() != (2 + n) * n || scale.len() != 3 {
        return err(format!("mHC weights of {}, {} and {} values for {n} streams of {}", f.len(), base.len(), scale.len(), x.len() / n));
    }
    let w = matvec(f, x.len(), &xn);
    let pre: Vec<f32> = (0..n).map(|i| sigmoid(w[i] * scale[0] + base[i]) + s.eps).collect();
    let post: Vec<f32> = (0..n).map(|i| 2.0 * sigmoid(w[n + i] * scale[1] + base[n + i])).collect();
    let mut comb: Vec<Vec<f32>> = (0..n)
        .map(|j| {
            let mut row: Vec<f32> = (0..n).map(|k| w[2 * n + j * n + k] * scale[2] + base[2 * n + j * n + k]).collect();
            softmax(&mut row);
            row.iter().map(|v| v + s.eps).collect()
        })
        .collect();
    let cols = |c: &mut Vec<Vec<f32>>| {
        for k in 0..n {
            let z: f32 = (0..n).map(|j| c[j][k]).sum::<f32>() + s.eps;
            (0..n).for_each(|j| c[j][k] /= z);
        }
    };
    cols(&mut comb);
    for _ in 1..s.sinkhorn_iters {
        for row in comb.iter_mut() {
            let z: f32 = row.iter().sum::<f32>() + s.eps;
            row.iter_mut().for_each(|v| *v /= z);
        }
        cols(&mut comb);
    }
    Ok((pre, post, comb))
}

/// Kimi-K3's depth mix: each source (the embedding, the completed blocks' outputs, the partial sum) scored by the query
/// w_norm * w_proj against the source normed by its RMS (`eps`, the model's rms_norm_eps: vLLM's score norm's `variance_epsilon`), the
/// softmax of the scores weighing the sources' sum. A block's `DepthMix` residual needs the sources across blocks, which the executor
/// (R4a) keeps; this is the function it applies.
pub fn depth_mix(sources: &[&[f32]], w_norm: &[f32], w_proj: &[f32], eps: f32) -> Vec<f32> {
    let d = w_norm.len();
    let mut s: Vec<f32> = sources
        .iter()
        .map(|v| {
            let r = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / d as f32 + eps).sqrt();
            (0..d).map(|i| (w_norm[i] * w_proj[i]) as f64 * v[i] as f64).sum::<f64>() as f32 * r
        })
        .collect();
    softmax(&mut s);
    (0..d).map(|i| sources.iter().zip(&s).map(|(v, &a)| a as f64 * v[i] as f64).sum::<f64>() as f32).collect()
}

/// Inkling 2's depth mix (`DepthMixP::normed`, its block attention residuals): each source (the embedding, the completed groups' sums, the partial sum)
/// normed by its RMS with no weight (`eps`), scored q . n / sqrt(hidden) by the query `q`, and the softmax of the scores weighing the NORMED sources' sum,
/// all in f32 (transformers' `Inkling2BlockAttentionResidual`: an attention of one query over the normed sources, its values the same normed sources).
pub fn normed_mix(sources: &[&[f32]], q: &[f32], eps: f32) -> Vec<f32> {
    let d = q.len();
    let normed: Vec<Vec<f32>> = sources
        .iter()
        .map(|v| {
            let r = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / d as f32 + eps).sqrt();
            v.iter().map(|x| x * r).collect()
        })
        .collect();
    let scale = (d as f32).lpowf(-0.5);
    let mut s: Vec<f32> = normed.iter().map(|n| (0..d).map(|i| q[i] as f64 * n[i] as f64).sum::<f64>() as f32 * scale).collect();
    softmax(&mut s);
    (0..d).map(|i| normed.iter().zip(&s).map(|(v, &a)| a as f64 * v[i] as f64).sum::<f64>() as f32).collect()
}

/// Inkling 2 Mini's message gate (`kinds::Between::Messages`; transformers' `Inkling2LoopMessageGate`): an input `h` of a later pass's block and its
/// message `m` become (1 - tanh(forget g)) h + tanh(gain g) m, g = down [n(h), n(m)], n the RMS norm with no weight at `eps`. The norms are fp32 and
/// the pair is rounded to bf16, which the release's bf16 product `down` [rank, 2 hidden] reads, and g is that product's bf16 output; `forget` and `gain`
/// [hidden, rank] are fp32 products of g, and the tanh and the sum fp32.
pub fn message_gate(h: &[f32], m: &[f32], down: W, forget: W, gain: W, eps: f32) -> Result<Vec<f32>> {
    let d = h.len();
    if m.len() != d || d == 0 || down.len() % (2 * d) != 0 || down.is_empty() {
        return err(format!("a message gate of an input of {d} values, a message of {} and a first product of {}", m.len(), down.len()));
    }
    let rank = down.len() / (2 * d);
    if forget.len() != d * rank || gain.len() != d * rank {
        return err(format!("a message gate of rank {rank} with products of {} and {} values, where each is {d} x {rank}", forget.len(), gain.len()));
    }
    let unit = |v: &[f32]| {
        let r = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / d as f32 + eps).sqrt();
        v.iter().map(move |x| bf16(x * r)).collect::<Vec<f32>>()
    };
    let pair: Vec<f32> = unit(h).into_iter().chain(unit(m)).collect();
    let g: Vec<f32> = matvec_w(down, 2 * d, &pair).into_iter().map(bf16).collect();
    let (f, a) = (matvec_w(forget, rank, &g), matvec_w(gain, rank, &g));
    Ok((0..d).map(|i| (1.0 - f[i].ltanh()) * h[i] + a[i].ltanh() * m[i]).collect())
}

/// mHC's weights of one token's block output: the output's over the streams, and the streams' mixing.
pub type Hc = (Vec<f32>, Vec<Vec<f32>>);

/// A sequence's state in one layer.
#[derive(Clone)]
pub enum SeqState {
    Attention(attention::KvCache),
    Mla(mla::LatentCache),
    Linear(linear::LinearState),
    Comp(comp::CompState),
    Mamba(mamba::MambaState),
    ShortConv(short_conv::ConvState),
    Ngram(ngram::NgramState),
}

/// One block on the reference backend: its weights, and each sequence's cache or state by slot.
pub struct RefLayer {
    pub block: Block,
    pub hidden: usize,
    pub p: Params,
    pub seqs: HashMap<u32, SeqState>,
    /// A MoE block's choices, each token's in turn, where a pass counts them (`hb_usage::count_on_ref`).
    pub routes: Option<Vec<usize>>,
    /// How near the last token's choice (a router's experts, an indexer's picks) was to another (`ffn::margin`); infinite where the body chose
    /// nothing.
    pub margin: f32,
    /// A MoE block's experts for the tokens to come, each token's in turn, taken in the place of its router's own choice (`ffn::route_taking`;
    /// a token's empty list: the router's own): a check's, which holds an engine to the reference on the engine's own choices. Empty: the router's.
    pub take: std::collections::VecDeque<Vec<usize>>,
    /// A MoE block's routing of each token in turn (`ffn::Routed`: the experts taken, the router's own, its ranks), where a check reads them.
    pub routed: Option<Vec<ffn::Routed>>,
    /// The value source of each token to come, in turn, of an attention with a value residual (`Attn::v_res`): the model's, which holds the embedding
    /// (`RefModel::value_source`), puts a token's before the block's body runs on it. Empty elsewhere.
    pub v0: std::collections::VecDeque<Vec<f32>>,
    /// The pass of a looped run this layer is (`kinds::Looped`; 0 outside one, and for the first): a later pass's layer holds its block's weights
    /// with the first's (`Held`'s clone) and a sequence's cache or state of its own.
    pub pass: usize,
    /// Where the block ends a pass of a looped run that is not the last, and the loop norms the residual between passes (`kinds::Between::FinalNorm`):
    /// the model's final norm and its weight, which `post` takes the residual through in place once the block's rule has run. None elsewhere.
    pub after: Option<(crate::runtime::kinds::Norm, Vec<f32>)>,
    /// Where the block starts a pass of a looped run whose every pass starts from the final norm of the residual plus that of the run's entry
    /// (`kinds::Between::FinalNormPlusEntry`): the model's final norm, its weight (empty where it has none) and whether this is the first pass, which
    /// takes the entry, the final norm of the residual it is handed (`enter`). None elsewhere.
    pub enters: Option<(crate::runtime::kinds::Norm, Vec<f32>, bool)>,
    /// Where the block starts a pass of a looped run whose later passes start again from its entry (`kinds::Between::Messages`): whether the pass is
    /// the first, which keeps the depth mix's state as it finds it; a later pass takes the messages' sources from the state the pass before left and
    /// puts the kept state back (`RefModel::forward_seen`). None elsewhere.
    pub restarts: Option<bool>,
    /// A block of a later pass of such a run: its messages' queries, a row of the hidden width each (an attention's queries', keys' and values'; a
    /// feed-forward's one), and the gates' epsilon (the model's). Its inputs go through the gates with its messages (`gated`). None elsewhere.
    pub messages: Option<(Vec<f32>, f32)>,
}

impl RefLayer {
    /// The depth mix's norm weight and projection of a block whose input is the mix (`Residual::DepthMix`). A block with neither reads the embedding
    /// as it is before any group closes (AliceAI's first attention): `open` says no group has closed for any row this block runs, and the two are then
    /// empty, which `Depth::input` never reads. With one of the two alone, or with neither after a group closed, the block is refused.
    pub fn mix_weights(&self, open: bool) -> Result<(Vec<f32>, Vec<f32>)> {
        // (the normed form's queries, Inkling 2's: its one role, its rows a query each, in the place of the norm weight; no projection)
        if matches!(self.block.residual, Residual::DepthMix(dm) if dm.normed) {
            return match self.p.opt("mix_query") {
                Some(q) if q.len() == self.mix_queries() * self.hidden => Ok((q.to_vec(), Vec::new())),
                Some(q) => err(format!("a normed depth mix's queries of {} values, where {} of {} are", q.len(), self.mix_queries(), self.hidden)),
                None if open => Ok((Vec::new(), Vec::new())),
                None => err("a normed depth mix with no query, after a group of layers closed"),
            };
        }
        match (self.p.opt("mix_norm"), self.p.opt("mix_proj")) {
            (Some(n), Some(p)) => Ok((n.to_vec(), p.to_vec())),
            (None, None) if open => Ok((Vec::new(), Vec::new())),
            _ => err("a depth mix with no norm weight or projection, after a group of layers closed"),
        }
    }

    /// The mixes a block of the depth mix reads (`DepthMixP::queries`): 3 for an attention whose keys and values read inputs of their own, else 1.
    pub fn mix_queries(&self) -> usize {
        match self.block.residual {
            Residual::DepthMix(dm) => dm.queries.max(1),
            _ => 1,
        }
    }

    pub fn new(block: Block, hidden: usize, p: Params) -> RefLayer {
        RefLayer {
            block,
            hidden,
            p,
            seqs: HashMap::new(),
            routes: None,
            margin: f32::INFINITY,
            take: Default::default(),
            routed: None,
            v0: Default::default(),
            pass: 0,
            after: None,
            enters: None,
            restarts: None,
            messages: None,
        }
    }

    /// The inputs of a later pass's block through its message gates (`messages`; `kinds::Between::Messages`), before the block's norm: `input` as the
    /// depth mix made it (one mix, or an attention's three side by side) and `bank`, the messages' sources (the groups the pass before closed after its
    /// first, then the residual it left). A message is the normed mix of the bank by its query (`normed_mix`). An attention's block gives three inputs
    /// side by side, the queries', the keys' and the values' (gates `msg`, `msg_k`, `msg_v`): of its one mix each where it reads one, of its three
    /// otherwise; a feed-forward's block one (gate `msg`). The input as it is where the block reads no message.
    pub fn gated(&self, input: &[f32], bank: &[Vec<f32>]) -> Result<Vec<f32>> {
        let Some((queries, eps)) = &self.messages else { return Ok(input.to_vec()) };
        let d = self.hidden;
        let gates: &[&str] = match self.block.body {
            Body::Mixer(Mixer::Attention(_)) => &["msg", "msg_k", "msg_v"],
            Body::Ffn(_) => &["msg"],
            _ => return err(format!("a message into {:?}, where an attention or a feed-forward reads one", self.block.body)),
        };
        if queries.len() != gates.len() * d || !(input.len() == d || input.len() == gates.len() * d) || bank.is_empty() {
            return err(format!(
                "{} messages of {} sources by queries of {} values into an input of {}, of a hidden width of {d}",
                gates.len(),
                bank.len(),
                queries.len(),
                input.len()
            ));
        }
        let all: Vec<&[f32]> = bank.iter().map(|s| &s[..]).collect();
        let mut out = Vec::with_capacity(gates.len() * d);
        for (i, g) in gates.iter().enumerate() {
            let m = normed_mix(&all, &queries[i * d..][..d], crate::runtime::kinds::NORMED_MIX_EPS);
            let h = if input.len() == d { input } else { &input[i * d..][..d] };
            let (down, forget, gain) = (self.p.w(&format!("{g}_down"))?, self.p.w(&format!("{g}_forget"))?, self.p.w(&format!("{g}_gain"))?);
            out.extend(message_gate(h, &m, down, forget, gain, *eps)?);
        }
        Ok(out)
    }

    /// The start of a pass of a looped run that starts every pass from its entry (`enters`), on one token's residual `xt`, before the block's own work:
    /// the first pass takes the token's `entry` (the final norm of the residual it is handed); every pass's residual is then the final norm of itself plus
    /// the entry, in fp32. Nothing where the block starts no such pass.
    pub fn enter(&self, xt: &mut [f32], entry: &mut Option<Vec<f32>>) -> Result<()> {
        let Some((nm, w, first)) = &self.enters else { return Ok(()) };
        if xt.len() != self.hidden {
            return err(format!("a looped run's entry on a residual of {} values, where one stream is {}", xt.len(), self.hidden));
        }
        let n = norm::norm(nm, xt, (!w.is_empty()).then_some(&w[..]), None);
        if *first {
            *entry = Some(n.clone());
        }
        let e = entry.as_ref().ok_or_else(|| Error("a later pass of a looped run that starts from its entry, before its first pass took one".into()))?;
        xt.iter_mut().zip(n.iter().zip(e)).for_each(|(x, (n, e))| *x = n + e);
        Ok(())
    }

    /// The layer of pass `pass` of this one's block in a looped run: the block, its weights shared with this one, and nothing of a sequence.
    pub fn again(&self, pass: usize) -> RefLayer {
        RefLayer { pass, ..RefLayer::new(self.block.clone(), self.hidden, self.p.clone()) }
    }

    /// The earlier block whose normed input this one reads in the place of a norm of its own (`Moe::input_of`), where it does.
    pub fn input_of(&self) -> Option<usize> {
        match &self.block.body {
            Body::Ffn(Ffn::Moe(m)) => m.input_of,
            _ => None,
        }
    }

    /// Whether the block is an attention with a value residual (`Attn::v_res`), whose body reads a token's value source (`v0`).
    pub fn v_res(&self) -> bool {
        matches!(&self.block.body, Body::Mixer(Mixer::Attention(a)) if a.v_res)
    }

    /// The body on the normed inputs of one token (the sequence's state advanced).
    pub fn body(&mut self, seq: u32, pos: u32, token: u32, h: &[f32]) -> Result<Vec<f32>> {
        self.body_with(None, seq, pos, token, h)
    }

    /// The sequence's cached positions from `pos` on forgotten (an attention's keys and values, a latent attention's latents and indexer keys): a row run
    /// again at a position the cache holds then takes its place, and the later ones' (a draft head's rows run again once the model has checked its drafts).
    pub fn forget_from(&mut self, seq: u32, pos: u32) {
        match self.seqs.get_mut(&seq) {
            Some(SeqState::Attention(c)) => {
                let keep = c.pos.iter().take_while(|&&q| q < pos).count();
                (c.pos.truncate(keep), c.k.truncate(keep), c.v.truncate(keep), c.ikey.truncate(keep), c.igate.truncate(keep));
            }
            Some(SeqState::Mla(c)) => {
                let keep = c.pos.iter().take_while(|&&q| q < pos).count();
                (c.pos.truncate(keep), c.lat.truncate(keep), c.ikey.truncate(keep), c.igate.truncate(keep));
                // (a grouped indexer's keys of the groups that are still whole)
                if let Body::Mixer(Mixer::Mla(m)) = &self.block.body {
                    c.pool.truncate(keep / m.indexer.as_ref().map_or(1, |ix| ix.block.max(1)));
                }
            }
            _ => {}
        }
    }

    /// The sequence's prompt is its first `n` tokens (None: it has not ended, every token so far is its): told to an attention whose window keeps the
    /// prompt (`Attn::prompt_kept`), whose cache holds it (`attention::KvCache::prompt`); nothing for any other block.
    pub fn prompt_is(&mut self, seq: u32, n: Option<u32>) {
        if matches!(&self.block.body, Body::Mixer(Mixer::Attention(a)) if a.prompt_kept) {
            if let SeqState::Attention(c) = self.seqs.entry(seq).or_insert_with(|| SeqState::Attention(attention::KvCache::default())) {
                c.prompt = n;
            }
        }
    }

    /// The sequence's attention cache in this block, where it has one.
    pub fn kv_cache(&self, seq: u32) -> Option<&attention::KvCache> {
        match self.seqs.get(&seq) {
            Some(SeqState::Attention(c)) => Some(c),
            _ => None,
        }
    }

    /// `body`, with the block whose keys and values an attention shares (`Attn::kv_from`): `store`, its sequence's cache read, never written.
    pub fn body_with(&mut self, store: Option<&RefLayer>, seq: u32, pos: u32, token: u32, h: &[f32]) -> Result<Vec<f32>> {
        let p = &self.p;
        self.margin = f32::INFINITY;
        match &self.block.body {
            Body::Mixer(Mixer::Attention(a)) => {
                let shared = match (a.kv_from, store) {
                    (None, _) => None,
                    (Some(_), Some(s)) => Some(s.kv_cache(seq).ok_or_else(|| Error(format!("sequence {seq}: no keys and values in the block it shares")))?),
                    (Some(j), None) => return err(format!("an attention that shares block {j}'s keys and values runs with that block (`body_with`)")),
                };
                // (a value residual's source for this token, which the model put: `RefModel::body`, `RefModel::forward_seen`)
                let x0 = match a.v_res {
                    true => Some(
                        self.v0
                            .pop_front()
                            .ok_or_else(|| Error("an attention with a value residual runs in the model, which gives it each token's value source".into()))?,
                    ),
                    false => None,
                };
                let st = self.seqs.entry(seq).or_insert_with(|| SeqState::Attention(attention::KvCache::default()));
                let SeqState::Attention(c) = st else { return err("a sequence's state is not an attention cache") };
                // (a later pass's attention whose three inputs took a message each reads them as one of three inputs does: `messages`)
                let three;
                let a = if self.messages.is_some() && !a.kv_in && h.len() == 3 * self.hidden {
                    three = crate::runtime::kinds::Attn { kv_in: true, ..a.clone() };
                    &three
                } else {
                    a
                };
                let y = attention::step_valued(a, p, c, shared, h, x0.as_deref(), pos);
                self.margin = c.margin;
                y
            }
            Body::Mixer(Mixer::Mla(m)) => {
                // (a layer that shares an earlier block's latents reads that block's cache of the sequence)
                let shared = match (m.kv_from, store) {
                    (None, _) => None,
                    (Some(j), Some(s)) => match s.seqs.get(&seq) {
                        Some(SeqState::Mla(c)) => Some(c),
                        _ => return err(format!("sequence {seq}: no latents in block {j}, which this one shares")),
                    },
                    (Some(j), None) => return err(format!("a latent attention that shares block {j}'s latents runs with that block (`body_with`)")),
                };
                let st = self.seqs.entry(seq).or_insert_with(|| SeqState::Mla(mla::LatentCache::default()));
                let SeqState::Mla(c) = st else { return err("a sequence's state is not a latent cache") };
                let y = mla::step_with(m, p, c, shared, h, pos);
                self.margin = c.margin;
                y
            }
            Body::Mixer(Mixer::Linear(l)) => {
                let st = self.seqs.entry(seq).or_insert_with(|| SeqState::Linear(linear::LinearState::new(l)));
                let SeqState::Linear(s) = st else { return err("a sequence's state is not a linear state") };
                linear::step(l, p, s, h)
            }
            Body::Mixer(Mixer::Compressed(c)) => {
                let st = self.seqs.entry(seq).or_insert_with(|| SeqState::Comp(comp::CompState::default()));
                let SeqState::Comp(s) = st else { return err("a sequence's state is not a compressed attention's") };
                let y = comp::step(c, p, s, h, pos);
                self.margin = s.margin;
                y
            }
            Body::Mixer(Mixer::Mamba2(m)) => {
                let st = self.seqs.entry(seq).or_insert_with(|| SeqState::Mamba(mamba::MambaState::new(m)));
                let SeqState::Mamba(s) = st else { return err("a sequence's state is not a Mamba-2 state") };
                mamba::step(m, p, s, h)
            }
            Body::Mixer(Mixer::ShortConv(c)) => {
                let st = self.seqs.entry(seq).or_insert_with(|| SeqState::ShortConv(short_conv::ConvState::new(c, h.len())));
                let SeqState::ShortConv(s) = st else { return err("a sequence's state is not a short convolution's") };
                short_conv::step(c, p, s, h)
            }
            Body::PerLayer(pl) => err(format!("the per-layer input {}'s branch reads its token's input: it runs in the model (`RefModel::body`)", pl.layer)),
            Body::Ngram(n) => {
                let st = self.seqs.entry(seq).or_insert_with(|| SeqState::Ngram(ngram::NgramState::new(n, h.len())));
                let SeqState::Ngram(s) = st else { return err("a sequence's state is not an n-gram embedding's") };
                ngram::step(n, p, s, h, token)
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                let y = ffn::mlp(m, p, "", h)?;
                self.out_conv(seq, m.conv, y)
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let take = self.take.pop_front();
                if m.router.capacity.is_some() && take.is_none() {
                    return err(crate::runtime::kinds::Router::CAPACITY_NOT_RUN);
                }
                // (a block that reads an earlier block's router and experts: that block's weights, `store`'s)
                let bank = match (m.experts_from, store) {
                    (None, _) => None,
                    (Some(_), Some(s)) => Some(&s.p),
                    (Some(j), None) => return err(format!("experts that read block {j}'s router and experts run with that block (`body_with`)")),
                };
                let (y, c) = ffn::moe_banked(m, p, bank, h, token, take.as_deref())?;
                if let Some(r) = self.routes.as_mut() {
                    r.extend(c.ids.iter().copied());
                }
                self.margin = c.gap;
                if let Some(r) = self.routed.as_mut() {
                    r.push(c);
                }
                let conv = m.conv;
                self.out_conv(seq, conv, y)
            }
        }
    }

    /// A feed-forward block's output `y` through its short convolution with its residual where it has one (`Mlp::conv`, `Moe::conv`: role `out_conv`), over
    /// the sequence's state of it; as it is otherwise.
    fn out_conv(&mut self, seq: u32, conv: Option<crate::runtime::kinds::ConvRes>, y: Vec<f32>) -> Result<Vec<f32>> {
        let Some(cv) = conv else { return Ok(y) };
        let st = self.seqs.entry(seq).or_insert_with(|| SeqState::ShortConv(short_conv::ConvState { u: Vec::new() }));
        let SeqState::ShortConv(s) = st else { return err("a sequence's state is not a short convolution's") };
        short_conv::residual_step(&cv, self.p.vec("out_conv")?, &mut s.u, &y)
    }

    /// A token's residual width: the streams' (mHC's, the gated residuals', an n-gram embedding's), else the hidden width.
    pub fn width(&self) -> usize {
        self.hidden
            * match (&self.block.residual, &self.block.body) {
                (Residual::Streams(s), _) => s.streams,
                (Residual::GatedStreams(g), _) => g.streams,
                (_, Body::Ngram(n)) => n.streams,
                _ => 1,
            }
    }

    /// The block's input from one token's residual `xt` (its streams, where the rule has several): mHC's weighted sum of the streams, with the
    /// weights its output needs (`post`); the gated residuals' mix of the normed streams (the block's norm taken here), with the streams' weights
    /// of its output; else the residual itself.
    pub fn pre(&self, xt: &[f32]) -> Result<(Vec<f32>, Option<Hc>)> {
        let d = self.hidden;
        Ok(match &self.block.residual {
            Residual::Streams(s) if s.lagged => return err("a lagged mHC block runs in the model's executor (its input's weights are the previous block's)"),
            Residual::Streams(s) => {
                let (pre, post, comb) = hc_weights(s, &self.p, xt)?;
                (collapse(s, &pre, xt, d), Some((post, comb)))
            }
            Residual::GatedStreams(g) => {
                let p = &self.p;
                let (input, inj) =
                    gated_mix(g.streams, &self.block.norm_in, p.vec("norm_in")?, p.vec("mix_down")?, p.vec("mix_up")?, Some(p.vec("inject")?), xt)?;
                (input, Some((inj, Vec::new())))
            }
            _ => (xt.to_vec(), None),
        })
    }

    /// The residual rule: the block's output `o` (after its post-norm) into the token's residual `xt`, with what `pre` gave for mHC; then, where the
    /// block ends a pass of a looped run that norms the residual between passes (`after`), that norm of the residual in place.
    pub fn post(&self, xt: &mut [f32], o: &[f32], hc: Option<Hc>) -> Result<()> {
        self.rule(xt, o, hc)?;
        if let Some((nm, w)) = &self.after {
            if xt.len() != self.hidden {
                return err(format!("a looped run's norm between passes on a residual of {} values, where one stream is {}", xt.len(), self.hidden));
            }
            let normed = norm::norm(nm, xt, (!w.is_empty()).then_some(&w[..]), None);
            xt.copy_from_slice(&normed);
        }
        Ok(())
    }

    /// The block's own residual rule (`post`, before a looped run's norm between passes).
    fn rule(&self, xt: &mut [f32], o: &[f32], hc: Option<Hc>) -> Result<()> {
        let d = self.hidden;
        match &self.block.residual {
            // (a parallel block's output is added as a plain add's; the next block reads this block's normed input, not the residual after it: the model's
            // executor hands it on, `RefModel::forward_seen`)
            Residual::Add | Residual::Parallel => xt.iter_mut().zip(o).for_each(|(x, &o)| *x += o),
            Residual::AddScaled(s) => xt.iter_mut().zip(o).for_each(|(x, &o)| *x += s * o),
            Residual::Mixed { keep, add } => xt.iter_mut().zip(o).for_each(|(x, &o)| *x = keep * *x + add * o),
            Residual::AddThenScale => {
                let s = self.p.vec("res_scale")?[0];
                xt.iter_mut().zip(o).for_each(|(x, &o)| *x = (*x + o) * s);
            }
            Residual::Gated(g) => {
                let (a, b) = residual_gate_of(self.p.vec("res_gate")?, *g);
                for (i, x) in xt.iter_mut().enumerate() {
                    *x = a[i] * *x + b[i] * o[i];
                }
            }
            Residual::Streams(s) => {
                let (post, comb) = hc.ok_or_else(|| Error("mHC's residual without the weights of its input".into()))?;
                let old = xt.to_vec();
                if s.rounding == Rounding::Twice {
                    // (transformers in bf16, `post.to(dtype) * out + comb.to(dtype)^T @ residual`: post and comb rounded to bf16 before they weigh, the block's
                    // output a bf16 tensor, each term rounded (the product of two bf16 values; the product's fp32 sum over the streams), their sum rounded: the
                    // streams stay bf16)
                    let pb: Vec<f32> = post.iter().map(|&v| bf16(v)).collect();
                    let cb: Vec<Vec<f32>> = comb.iter().map(|r| r.iter().map(|&v| bf16(v)).collect()).collect();
                    for k in 0..s.streams {
                        for i in 0..d {
                            let m = (0..s.streams).map(|j| cb[j][k] * old[j * d + i]).sum::<f32>();
                            xt[k * d + i] = bf16(bf16(pb[k] * bf16(o[i])) + bf16(m));
                        }
                    }
                    return Ok(());
                }
                // (`Once`, the release's fp32 update of its bf16 streams: each stream's new value rounded once, `.type_as(x)`)
                let r = |v: f32| if s.rounding == Rounding::Once { bf16(v) } else { v };
                for k in 0..s.streams {
                    for i in 0..d {
                        xt[k * d + i] = r(post[k] * o[i] + (0..s.streams).map(|j| comb[j][k] * old[j * d + i]).sum::<f32>());
                    }
                }
            }
            Residual::GatedStreams(g) => {
                let (inj, _) = hc.ok_or_else(|| Error("a gated residual without the weights of its input".into()))?;
                for (s, w) in inj.iter().enumerate().take(g.streams) {
                    xt[s * d..][..d].iter_mut().zip(o).for_each(|(x, &o)| *x += w * o);
                }
            }
            Residual::DepthMix(_) => return err("a depth-mix block runs in the model's executor (its sources span blocks)"),
            // (the normalized residual: the residual's norm by the block's own `norm_in`, moved toward the output at the rate a channel, in fp32)
            Residual::Lerp { scale } => {
                let n = norm::norm(&self.block.norm_in, xt, self.p.opt("norm_in"), None);
                let rate = self.p.vec("rate")?;
                if rate.len() != d || xt.len() != d || o.len() != d {
                    return err(format!(
                        "the normalized residual: a rate of {} values, a residual of {} and an output of {}, where each is {d}",
                        rate.len(),
                        xt.len(),
                        o.len()
                    ));
                }
                for (i, x) in xt.iter_mut().enumerate() {
                    let a = (rate[i] * scale).abs();
                    *x = n[i] + a * (o[i] - n[i]);
                }
            }
        }
        Ok(())
    }

    /// The block on the tokens of `x` ([tokens, hidden]), in order: pre-norm, body, post-norm, residual. `tokens` (the ids) may be empty
    /// for a block that does not read them.
    pub fn forward(&mut self, positions: &[u32], seqs: &[u32], tokens: &[u32], x: &mut [f32]) -> Result<()> {
        self.forward_with(None, positions, seqs, tokens, x)
    }

    /// `forward`, with the block whose keys and values the attention shares (`body_with`).
    pub fn forward_with(&mut self, store: Option<&RefLayer>, positions: &[u32], seqs: &[u32], tokens: &[u32], x: &mut [f32]) -> Result<()> {
        // (a block that reads an earlier block's normed input runs in the model, which holds that input)
        if let Some(j) = self.input_of() {
            return err(format!("a block that reads block {j}'s normed input runs in the model's executor (`RefModel::forward_seen`), which holds it"));
        }
        // (a parallel block alone would leave the next block the residual after its add: the model's executor hands that block its normed input)
        if self.block.residual == Residual::Parallel {
            return err("a parallel block runs in the model's executor (`RefModel::forward_seen`), which hands the next block its normed input");
        }
        if seqs.len() != positions.len() {
            return err(format!("{} sequence slots for {} tokens", seqs.len(), positions.len()));
        }
        let width = self.width();
        if x.len() != positions.len() * width {
            return err(format!("a step of {} values for {} tokens of width {width}", x.len(), positions.len()));
        }
        for (t, xt) in x.chunks_mut(width).enumerate() {
            let (input, hc) = self.pre(xt)?;
            let o = self.output_with(store, seqs[t], positions[t], tokens.get(t).copied().unwrap_or(0), &input)?;
            self.post(xt, &o, hc)?;
        }
        Ok(())
    }

    /// `forward_with` on one sequence's input read both ways (an embedding model's pass, `model::RefModel::hidden_rows`): an attention block's tokens
    /// each read every key of the input, those after it too, within a two-sided window where it has one (`attention::KvCache::both`): every token's keys
    /// and values are made first (a pass in order, whose outputs are dropped), then each token's query is run over the others' keys and its own. The
    /// sequence's cache in the block is the input's alone and is let go after. Any other block runs as `forward_with` does.
    pub fn forward_both(&mut self, positions: &[u32], seq: u32, tokens: &[u32], x: &mut [f32]) -> Result<()> {
        // (experts a block of tokens chooses together: each token's choice made from the whole pass's, then taken token by token)
        if let Body::Ffn(Ffn::Moe(m)) = &self.block.body {
            if m.router.capacity.is_some() && self.take.is_empty() {
                let hs: Vec<Vec<f32>> = x.chunks(self.hidden).map(|xt| self.pre(xt).map(|(input, _)| self.norm_in(&input))).collect::<Result<_>>()?;
                self.take = ffn::block_choices(m, &self.p, &hs, tokens)?.into();
            }
        }
        let Body::Mixer(Mixer::Attention(a)) = &self.block.body else { return self.forward_with(None, positions, &vec![seq; positions.len()], tokens, x) };
        if a.kv_from.is_some() || a.v_res || self.messages.is_some() || self.width() != self.hidden {
            return err("a pass that reads both ways over an attention that shares another block's keys, blends a value source, reads messages or streams");
        }
        if x.len() != positions.len() * self.hidden {
            return err(format!("a pass of {} values for {} tokens of width {}", x.len(), positions.len(), self.hidden));
        }
        let token = |t: usize| tokens.get(t).copied().unwrap_or(0);
        let inputs: Vec<(Vec<f32>, Option<Hc>)> = x.chunks(self.hidden).map(|xt| self.pre(xt)).collect::<Result<_>>()?;
        self.seqs.remove(&seq);
        for (t, (input, _)) in inputs.iter().enumerate() {
            self.output_with(None, seq, positions[t], token(t), input)?;
        }
        let plain = |c: &attention::KvCache| c.pos.len() == positions.len() && c.k.len() == c.pos.len() && c.v.len() == c.pos.len() && c.ikey.is_empty();
        let mut c = match self.seqs.remove(&seq) {
            Some(SeqState::Attention(c)) if plain(&c) => attention::KvCache { pos: c.pos, k: c.k, v: c.v, both: true, ..Default::default() },
            _ => return err("a pass that reads both ways: the block's keys and values are not one plain entry a token"),
        };
        let mut outs = Vec::with_capacity(inputs.len());
        for (t, (input, _)) in inputs.iter().enumerate() {
            // (the other tokens' keys and values, in order; the token's own the step makes and adds after them, and it is put back at its place after)
            let own = (c.pos.remove(t), c.k.remove(t), c.v.remove(t));
            self.seqs.insert(seq, SeqState::Attention(c));
            let o = self.output_with(None, seq, positions[t], token(t), input);
            c = match self.seqs.remove(&seq) {
                Some(SeqState::Attention(c)) if c.pos.len() == positions.len() || o.is_err() => c,
                _ => return err("a pass that reads both ways: the step did not add its token's keys and values"),
            };
            let o = o?;
            (c.pos.pop(), c.k.pop(), c.v.pop());
            c.pos.insert(t, own.0);
            c.k.insert(t, own.1);
            c.v.insert(t, own.2);
            outs.push(o);
        }
        for ((xt, (_, hc)), o) in x.chunks_mut(self.hidden).zip(inputs).zip(outs) {
            self.post(xt, &o, hc)?;
        }
        Ok(())
    }

    /// The block's output for one token's input (before the residual rule): pre-norm, body, post-norm.
    pub fn output(&mut self, seq: u32, pos: u32, token: u32, input: &[f32]) -> Result<Vec<f32>> {
        self.output_with(None, seq, pos, token, input)
    }

    pub fn output_with(&mut self, store: Option<&RefLayer>, seq: u32, pos: u32, token: u32, input: &[f32]) -> Result<Vec<f32>> {
        let h = self.norm_in(input);
        let o = self.body_with(store, seq, pos, token, &h)?;
        Ok(self.norm_out(o))
    }

    /// The block whose keys and values this one's attention shares (`Attn::kv_from`), or whose latents its latent attention does (`Mla::kv_from`), or
    /// whose router and experts its experts read (`Moe::experts_from`).
    pub fn kv_from(&self) -> Option<usize> {
        match &self.block.body {
            Body::Mixer(Mixer::Attention(a)) => a.kv_from,
            Body::Mixer(Mixer::Mla(m)) => m.kv_from,
            Body::Ffn(Ffn::Moe(m)) => m.experts_from,
            _ => None,
        }
    }

    /// The block's pre-norm of its input: each stream on its own where the input is the streams (an n-gram embedding's); none where the gated
    /// residuals took it (`pre`).
    pub fn norm_in(&self, input: &[f32]) -> Vec<f32> {
        match (&self.block.residual, &self.block.body) {
            (Residual::GatedStreams(_), _) => input.to_vec(),
            // (keys and values of inputs of their own, Inkling 2's: the three inputs side by side, each normed by its own weight of the block's norm kind)
            (_, Body::Mixer(Mixer::Attention(a))) if a.kv_in && input.len() == 3 * self.hidden => input
                .chunks(self.hidden)
                .zip(["norm_in", "k_in_norm", "v_in_norm"])
                .flat_map(|(x, role)| norm::norm(&self.block.norm_in, x, self.p.opt(role), None))
                .collect(),
            // (a later pass's attention of one mix whose three inputs took a message each, Inkling 2 Mini's sliding layers: the three under its one norm)
            (_, Body::Mixer(Mixer::Attention(_))) if self.messages.is_some() && input.len() == 3 * self.hidden => {
                input.chunks(self.hidden).flat_map(|x| norm::norm(&self.block.norm_in, x, self.p.opt("norm_in"), None)).collect()
            }
            (_, Body::Ngram(_)) => norm_groups(&self.block.norm_in, input, self.p.opt("norm_in"), self.hidden),
            _ => self.gate_of("norm_in", &self.block.norm_in, norm::norm(&self.block.norm_in, input, self.p.opt("norm_in"), self.p.opt("norm_in_bias"))),
        }
    }

    /// A block's normed value `y` of its norm `n` (role `role`), times its gate where the norm is gated (`NormKind::GatedRms`: roles `{role}_gate_down` and
    /// `{role}_gate_up`); as it is otherwise. A gate whose products are not given, or not of the norm's width, is a model the reference cannot run.
    fn gate_of(&self, role: &str, n: &crate::runtime::kinds::Norm, y: Vec<f32>) -> Vec<f32> {
        if n.kind != crate::runtime::kinds::NormKind::GatedRms {
            return y;
        }
        let (down, up) = (format!("{role}_gate_down"), format!("{role}_gate_up"));
        norm::gated(n, &y, |v| self.p.prod(&down, v), |v| self.p.prod(&up, v)).unwrap_or_else(|e| panic!("a gated norm {role}: {}", e.msg))
    }

    /// The block's post-norm of its body's output, where it has one.
    pub fn norm_out(&self, o: Vec<f32>) -> Vec<f32> {
        match self.block.norm_out {
            Some(n) => self.gate_of("norm_out", &n, norm::norm(&n, &o, self.p.opt("norm_out"), self.p.opt("norm_out_bias"))),
            None => o,
        }
    }
}

impl LayerImpl<Ref> for RefLayer {
    fn workspace(&self, _: &StepShape) -> u64 {
        0
    }
    fn run(&mut self, cx: &mut StepCx<Ref>, x: &mut Vec<f32>) -> Result<()> {
        self.forward(cx.positions, cx.seqs, cx.tokens, x)
    }
}

/// The CPU f32 reference backend.
pub struct Ref {
    devices: Vec<DeviceInfo>,
}

impl Default for Ref {
    fn default() -> Self {
        Ref { devices: vec![DeviceInfo { vendor: "cpu".into(), arch: std::env::consts::ARCH.into(), memory: 0, unified: true }] }
    }
}

impl Backend for Ref {
    type Queue = ();
    type Fence = ();
    type Tensor = Vec<f32>;

    fn devices(&self) -> &[DeviceInfo] {
        &self.devices
    }

    /// Every kind, in any format a source decodes to f32, at the speed of plain Rust (DeepSeek-V4's compressed attention too: `comp.rs`; a latent
    /// attention's indexer: `mla.rs`; Ibis's on GQA: `attention.rs`; its n-gram embedding: `ngram.rs`). The match names each kind, so that a kind added
    /// to `KindRef` is decided here. (A gated-form indexer on plain attention is not in the reference: such a layer says so where it would pick. A latent
    /// attention's `shared` indexer attends to the picks of the layer before it, which the model lends: `RefModel::share_into`.)
    fn supports(&self, kind: &KindRef, _: &Format) -> Support {
        match kind {
            KindRef::Attention
            | KindRef::SlidingAttention
            | KindRef::SparseAttention
            | KindRef::Mla
            | KindRef::Compressed
            | KindRef::GatedDeltaNet
            | KindRef::KimiDelta
            | KindRef::Mamba2
            | KindRef::ShortConv
            | KindRef::Mlp
            | KindRef::Moe
            | KindRef::Ngram
            | KindRef::PerLayer => Support::Slower("the f32 reference".into()),
        }
    }

    fn build(&self, layer: &LayerDesc, w: &dyn WeightSource, _: &Placement, _: &mut Arenas<Self>) -> Result<Box<dyn LayerImpl<Self>>> {
        let b = layer.block;
        if let Support::No(why) = self.supports(&KindRef::of(b), &Format::F32) {
            return err(format!("layer {}: {why}", layer.index));
        }
        let rope = match &b.body {
            Body::Mixer(Mixer::Attention(a)) => a.rope.as_ref(),
            Body::Mixer(Mixer::Mla(m)) => m.rope.as_ref(),
            _ => None,
        };
        // (M-RoPE: the reference's positions are text positions, the same on every axis, which is plain rope)
        let _ = rope;
        let mut p = Params::new();
        for r in roles(b) {
            if let Some(t) = w.f32(&r) {
                p.put(&r, &t.shape.clone(), t.data);
            }
        }
        Ok(Box::new(RefLayer::new(b.clone(), layer.hidden, p)))
    }

    fn queue(&self, _: DeviceId) -> Result<()> {
        Ok(())
    }

    fn capture(&self, _: &(), _: &mut dyn FnMut() -> Result<()>) -> Result<Option<Captured>> {
        Ok(None)
    }

    fn collective(&self) -> Option<&dyn Collective> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{assert_close, Fixture};
    use super::*;
    use crate::runtime::kinds::{Decay, Linear, LinearKind, Norm};

    /// The products' rounding by chance: a value bf16 holds stays, any other goes to one of its two neighbours and is itself by the mean, the same seed gives the same sums and
    /// another seed others, and outside of it a product is the exact one.
    #[test]
    fn products_round_by_chance_to_the_two_neighbours() {
        let (kept, between) = (1.5f32, f32::from_bits(1.5f32.to_bits() + 0x4000));
        let above = f32::from_bits(1.5f32.to_bits() + 0x1_0000);
        let drawn = products_rounded(1, || (0..4096).map(|_| (by_chance(kept), by_chance(-between))).collect::<Vec<_>>());
        assert!(drawn.iter().all(|d| d.0 == kept && (d.1 == -kept || d.1 == -above)));
        let up = drawn.iter().filter(|d| d.1 == -above).count() as f64 / 4096.0;
        assert!((up - 0.25).abs() < 0.04, "{up}");
        let w: Vec<f32> = (0..64 * 32).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 777.0).collect();
        let x: Vec<f32> = (0..32).map(|i| ((i * 104_729 % 997) as f32 - 498.0) / 333.0).collect();
        let exact = matvec(&w, 32, &x);
        let by = |seed: u64| products_rounded(seed, || matvec(&w, 32, &x));
        assert_eq!(by(1), by(1));
        assert_ne!(by(1), by(2));
        assert_ne!(by(1), exact);
        assert!(by(1).iter().all(|y| y.to_bits() & 0xffff == 0));
        assert_eq!(matvec(&w, 32, &x), exact);
    }

    /// The message gate by hand (`message_gate`, Inkling 2 Mini's): an input and a message of four values through a gate of rank 2. The two are normed by
    /// their RMS (no weight) and rounded to bf16, side by side; the first product's two values are rounded to bf16; the input keeps one minus the tanh of
    /// its row of the second product, and the message comes in by the tanh of its row of the third. With the two last products of zeros the gate hands
    /// the input on, whatever the message; a gate whose forget row is large drops the input, and one whose gain row is large takes the message whole.
    #[test]
    fn the_message_gate_by_hand() {
        let (h, m) = ([1.0f32, -2.0, 0.5, 3.0], [0.25f32, 4.0, -1.0, 2.0]);
        let down = [0.5f32, -0.25, 0.125, 1.0, -0.5, 0.75, 0.25, -1.0, 1.0, 0.5, -0.75, 0.25, 0.125, -0.125, 0.5, 0.25];
        let forget = [0.5f32, -1.0, 0.25, 0.75, -0.5, 0.5, 1.0, 0.125];
        let gain = [-0.25f32, 0.5, 1.0, -0.75, 0.5, 0.25, -1.0, 0.5];
        let got = message_gate(&h, &m, W::F32(&down), W::F32(&forget), W::F32(&gain), 1e-6).unwrap();
        // (by hand: the RMS of h is sqrt(14.25 / 4), of m sqrt(21.0625 / 4))
        let (rh, rm) = ((14.25f32 / 4.0 + 1e-6).sqrt(), (21.0625f32 / 4.0 + 1e-6).sqrt());
        let pair: Vec<f32> = h.iter().map(|x| bf16(x / rh)).chain(m.iter().map(|x| bf16(x / rm))).collect();
        let g: Vec<f32> = (0..2).map(|r| bf16((0..8).map(|c| down[r * 8 + c] * pair[c]).sum())).collect();
        for i in 0..4 {
            let (f, a) = ((forget[2 * i] * g[0] + forget[2 * i + 1] * g[1]).tanh(), (gain[2 * i] * g[0] + gain[2 * i + 1] * g[1]).tanh());
            let want = (1.0 - f) * h[i] + a * m[i];
            assert!((got[i] - want).abs() < 1e-5, "value {i}: {} against {want}", got[i]);
            assert!(f.abs() > 0.01 && a.abs() > 0.01, "value {i}: a gate that does something");
        }
        let zeros = [0f32; 8];
        assert_eq!(message_gate(&h, &m, W::F32(&down), W::F32(&zeros), W::F32(&zeros), 1e-6).unwrap(), h, "a gate of zeros hands the input on");
        let big: Vec<f32> = g.iter().cycle().take(8).map(|x| 100.0 * x.signum()).collect();
        let dropped = message_gate(&h, &m, W::F32(&down), W::F32(&big), W::F32(&zeros), 1e-6).unwrap();
        assert!(dropped.iter().all(|x| x.abs() < 1e-5), "a forget of one drops the input: {dropped:?}");
        let taken = message_gate(&h, &m, W::F32(&down), W::F32(&big), W::F32(&big), 1e-6).unwrap();
        assert!(taken.iter().zip(&m).all(|(a, b)| (a - b).abs() < 1e-5), "and a gain of one takes the message: {taken:?}");
        assert!(message_gate(&h, &m[..3], W::F32(&down), W::F32(&forget), W::F32(&gain), 1e-6).is_err());
        assert!(message_gate(&h, &m, W::F32(&down), W::F32(&forget[..6]), W::F32(&gain), 1e-6).is_err());
    }

    /// The low-rank mix of the heads' outputs (`head_mix`): o <- (I + V U^T) o over the head axis. By hand for two heads at rank 1; against the second
    /// formulation, the heads' matrix I + V U^T made first and applied to each channel's column, for three heads at rank 2; nothing with a V of zero, to
    /// the bit; and U and V of other shapes than the heads' are refused.
    #[test]
    fn the_heads_mix_is_one_plus_v_u_transposed() {
        use super::testing::fill;
        let mut o = vec![1.0f32, 2.0, 3.0, 4.0];
        head_mix(&[0.5, -1.0], &[2.0, 0.25], 2, 1, &mut o).unwrap();
        // (U^T o = 0.5 [1, 2] - [3, 4] = [-2.5, -3]; head 0 adds twice it, head 1 a quarter of it)
        assert_eq!(o, [-4.0, -4.0, 2.375, 3.25]);
        let (h, r, w) = (3usize, 2usize, 5usize);
        let (u, v, x) = (fill("mix.u", h * r, -0.7, 0.7), fill("mix.v", h * r, -0.7, 0.7), fill("mix.o", h * w, -2.0, 2.0));
        let mut got = x.clone();
        head_mix(&u, &v, h, r, &mut got).unwrap();
        let m: Vec<f64> =
            (0..h * h).map(|i| ((i / h == i % h) as u32) as f64 + (0..r).map(|k| v[(i / h) * r + k] as f64 * u[(i % h) * r + k] as f64).sum::<f64>()).collect();
        for a in 0..h {
            for ch in 0..w {
                let want = (0..h).map(|b| m[a * h + b] * x[b * w + ch] as f64).sum::<f64>() as f32;
                assert!((got[a * w + ch] - want).abs() <= 4.0 * f32::EPSILON * want.abs().max(1.0), "head {a}, channel {ch}: {} {want}", got[a * w + ch]);
            }
        }
        assert_ne!(got, x);
        let mut same = x.clone();
        head_mix(&u, &vec![0.0; h * r], h, r, &mut same).unwrap();
        assert_eq!(same, x);
        assert!(
            head_mix(&u[..5], &v, h, r, &mut same).is_err() && head_mix(&u, &v, h, 0, &mut same).is_err() && head_mix(&u, &v, h, r, &mut same[..14]).is_err()
        );
        // (the mix held whole, as the GGUF converter stores it: the matrix I + V U^T made and rounded to f32, the same outputs within a few ulps)
        let whole: Vec<f32> = m.iter().map(|&x| x as f32).collect();
        let mut held = x.clone();
        head_mix_whole(&whole, h, &mut held).unwrap();
        for (a, b) in held.iter().zip(&got) {
            assert!((a - b).abs() <= 8.0 * f32::EPSILON * b.abs().max(1.0), "{a} {b}");
        }
        // (by hand: two heads swapped and the second halved)
        let mut o = vec![1.0f32, 2.0, 3.0, 4.0];
        head_mix_whole(&[0.0, 1.0, 0.5, 0.0], 2, &mut o).unwrap();
        assert_eq!(o, [3.0, 4.0, 0.5, 1.0]);
        assert!(head_mix_whole(&whole[..8], h, &mut held).is_err() && head_mix_whole(&whole, h, &mut held[..14]).is_err());
    }

    /// Ibis's gated residual by hand on one token of two streams of 4 (a rank of 3): each stream normed with its own part of the weight, the
    /// bottleneck's mix, the mean over the streams, the streams' weights of the output; a block between gated residuals takes no other norm and
    /// adds w_s o to stream s; the final mixer (`Collapse::GatedMix`) is the mix without the weights.
    #[test]
    fn a_gated_residual_by_hand() {
        use super::testing::fill;
        use crate::runtime::kinds::{GatedStreamsP, Mlp};
        let (n, d, r) = (2usize, 4usize, 3usize);
        let mut p = Params::new();
        p.put("norm_in", &[n * d], fill("gr.norm", n * d, -0.3, 0.3));
        p.put("mix_down", &[r, n * d], fill("gr.down", r * n * d, -0.5, 0.5));
        p.put("mix_up", &[n * d, r], fill("gr.up", n * d * r, -0.5, 0.5));
        p.put("inject", &[n, n * d], fill("gr.inject", n * n * d, -0.5, 0.5));
        for (role, rows, cols) in [("gate", 6, d), ("up", 6, d), ("down", d, 6)] {
            p.put(role, &[rows, cols], fill(&format!("gr.{role}"), rows * cols, -0.5, 0.5));
        }
        let x = fill("gr.x", n * d, -2.0, 2.0);
        let nm = Norm::rms_plus_one(1e-6);
        // by hand
        let w = p.vec("norm_in").unwrap();
        let nx: Vec<f32> = (0..n)
            .flat_map(|s| {
                let c = &x[s * d..][..d];
                let rr = 1.0 / (c.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
                (0..d).map(move |i| c[i] * rr * (1.0 + w[s * d + i]))
            })
            .collect();
        let mid: Vec<f32> = matvec(p.vec("mix_down").unwrap(), n * d, &nx).iter().map(|v| silu(v / 2.0)).collect();
        let m: Vec<f32> = matvec(p.vec("mix_up").unwrap(), r, &mid).iter().map(|&v| sigmoid(v)).collect();
        let input: Vec<f32> = (0..d).map(|i| (m[i] * nx[i] + m[d + i] * nx[d + i]) / 2.0).collect();
        let inj: Vec<f32> = matvec(p.vec("inject").unwrap(), n * d, &nx).iter().map(|v| 2.0 * sigmoid(v / 2.0)).collect();
        let (gi, gw) = gated_mix(n, &nm, w, p.vec("mix_down").unwrap(), p.vec("mix_up").unwrap(), Some(p.vec("inject").unwrap()), &x).unwrap();
        assert_close(&gi, &input, 1e-6, "the block's input");
        assert_close(&gw, &inj, 1e-6, "the streams' weights");
        // the block: the MLP on the mix (no second norm), its output into each stream by its weight
        let mlp = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let block =
            Block { norm_in: nm, body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: None, residual: Residual::GatedStreams(GatedStreamsP { streams: n, lowrank: r }) };
        let mut layer = RefLayer::new(block, d, p.clone());
        let mut y = x.clone();
        layer.forward(&[0], &[0], &[], &mut y).unwrap();
        let o = ffn::mlp(&mlp, &p, "", &input).unwrap();
        let want: Vec<f32> = (0..n * d).map(|j| x[j] + inj[j / d] * o[j % d]).collect();
        assert_close(&y, &want, 1e-6, "the streams after the block");
        // the final mixer: the mix alone
        assert_eq!(gated_mix(n, &nm, w, p.vec("mix_down").unwrap(), p.vec("mix_up").unwrap(), None, &x).unwrap(), (gi, Vec::new()));
    }

    /// Ergo's residual gate (`GateP::unfloored`) by hand: b = sigmoid(w), a = sqrt(1 - b^2) with no floor (the family's reader writes it
    /// sqrt(1 + b) exp(-softplus(w) / 2), the same number); a block's output o goes into the residual x as a x + b norm_out(o). Where (1 - b)(1 + b) is
    /// under Muse's floor of 1e-3 the two forms part: at w = 10, Muse's a is sqrt(1e-3) and Ergo's about 0.0095. The description's text says the setting
    /// only where it is set.
    #[test]
    fn ergo_residual_gate_by_hand() {
        use super::testing::fill;
        use crate::runtime::kinds::{GateP, Mlp};
        let w = [-3.0f32, -0.5, 0.0, 0.7, 2.0, 10.0];
        let ergo = GateP { temperature: 1.0, unfloored: true, merged: false };
        let (a, b) = residual_gate_of(&w, ergo);
        for (i, &g) in w.iter().enumerate() {
            let s = 1.0 / (1.0 + (-g as f64).exp());
            let want = (1.0 - s * s).sqrt();
            assert!((b[i] as f64 - s).abs() < 1e-6, "w {g}: b {} where {s}", b[i]);
            assert!((a[i] as f64 - want).abs() < 2e-5 * want, "w {g}: a {} where {want}", a[i]);
        }
        let (muse, _) = residual_gate(&w, 1.0);
        assert_close(&muse[..5], &a[..5], 1e-6, "above the floor, Muse's factor is the same");
        assert!((muse[5] - 1e-3f32.sqrt()).abs() < 1e-7 && (a[5] - 0.009_528).abs() < 1e-5, "{} {}", muse[5], a[5]);
        assert_eq!(
            (format!("{:?}", GateP::muse(1.0)), format!("{ergo:?}")),
            ("GateP { temperature: 1.0 }".into(), "GateP { temperature: 1.0, unfloored: true }".into())
        );
        // (a block: its output normed after it, then the residual a x + b of it)
        let (d, inter) = (4usize, 6usize);
        let mut p = Params::new();
        p.put("norm_in", &[d], fill("eg.norm_in", d, 0.5, 1.5));
        p.put("norm_out", &[d], fill("eg.norm_out", d, 0.5, 1.5));
        p.put("res_gate", &[d], vec![-3.0, 0.0, 2.0, 10.0]);
        p.put("up", &[inter, d], fill("eg.up", inter * d, -0.5, 0.5));
        p.put("down", &[d, inter], fill("eg.down", d * inter, -0.5, 0.5));
        let mlp = Mlp { act: Act::Relu2, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let nm = Norm::rms(1e-6);
        let block = Block { norm_in: nm, body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: Some(nm), residual: Residual::Gated(ergo) };
        let x = fill("eg.x", d, -2.0, 2.0);
        let mut layer = RefLayer::new(block, d, p.clone());
        let mut y = x.clone();
        layer.forward(&[0], &[0], &[], &mut y).unwrap();
        let o = norm::norm(&nm, &ffn::mlp(&mlp, &p, "", &norm::norm(&nm, &x, p.opt("norm_in"), None)).unwrap(), p.opt("norm_out"), None);
        let (ga, gb) = residual_gate_of(p.vec("res_gate").unwrap(), ergo);
        let want: Vec<f32> = (0..d).map(|i| ga[i] * x[i] + gb[i] * o[i]).collect();
        assert_close(&y, &want, 1e-6, "the residual after the block");
    }

    /// The product's rows split over threads, evenly or not, a last row short or not: every value the bits of the plain row-by-row sums.
    #[test]
    fn a_product_over_threads_is_the_same_bits() {
        use super::testing::fill;
        let plain = |w: &[f32], cols: usize, x: &[f32]| -> Vec<u32> {
            w.chunks(cols).map(|r| (r.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32).to_bits()).collect()
        };
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        for (rows, cols, extra) in [(1, 64, 0), (5, 37, 0), (1000, 37, 0), (999, 129, 17), (4096, 256, 0), (6001, 1024, 0)] {
            let (mut w, mut x) = (fill("mv.w", rows * cols + extra, -1.0, 1.0), fill("mv.x", cols, -2.0, 2.0));
            // (a row of negative weights on a zero input is a sum of negative zeros, whose sign an empty sum's start decides)
            if rows == 5 {
                w[..cols].iter_mut().for_each(|v| *v = -v.abs());
                x.iter_mut().for_each(|v| *v = 0.0);
            }
            let want = plain(&w, cols, &x);
            for t in [0, 1, 2, 3, 7, 16, 64] {
                assert_eq!(bits(matvec_on(&w, cols, &x, t)), want, "{rows} x {cols} (+{extra}) on {t} threads");
            }
            assert_eq!(bits(matvec(&w, cols, &x)), want, "{rows} x {cols} (+{extra}) as matvec splits it");
        }
    }

    /// Both terms times a constant (`Residual::Mixed`, Beam's depth-scaled residual): x = keep x + add o, by hand; with 1 and a scale it is the scaled
    /// add, and it names no role.
    #[test]
    fn a_residual_of_two_factors() {
        use crate::runtime::kinds::Mlp;
        use crate::runtime::reference::testing::fill;
        let d = 8;
        let mlp = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let block = |residual| Block { norm_in: Norm::rms(1e-6), body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: None, residual };
        let (keep, add) = ((2.0f32 / 3.0).sqrt(), (1.0f32 / 3.0).sqrt());
        let l = RefLayer::new(block(Residual::Mixed { keep, add }), d, Params::new());
        let (x, o) = (fill("mixed.x", d, -2.0, 2.0), fill("mixed.o", d, -2.0, 2.0));
        let mut got = x.clone();
        l.post(&mut got, &o, None).unwrap();
        assert_eq!(got, x.iter().zip(&o).map(|(x, o)| keep * x + add * o).collect::<Vec<_>>());
        let (mut a, mut b) = (x.clone(), x.clone());
        RefLayer::new(block(Residual::Mixed { keep: 1.0, add: 0.28 }), d, Params::new()).post(&mut a, &o, None).unwrap();
        RefLayer::new(block(Residual::AddScaled(0.28)), d, Params::new()).post(&mut b, &o, None).unwrap();
        assert_eq!(a, b);
        assert!(Residual::Mixed { keep, add }.roles().is_empty());
    }

    /// A block whose norms are gated (`NormKind::GatedRms`, A.X-K2's): its norm before it and after it each the RMS norm times the gate of its own two
    /// products (`norm_in_gate_down`, `norm_in_gate_up`; `norm_out_*`), as `norm::gated` makes it; an ungated norm reads no such role.
    #[test]
    fn a_block_whose_norms_are_gated() {
        use crate::runtime::kinds::{Mlp, NormKind};
        use crate::runtime::reference::testing::fill;
        let (d, rank) = (8, 2);
        let g = Norm { kind: NormKind::GatedRms, ..Norm::rms(1e-6) };
        let mlp = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let mut p = Params::new();
        for (role, shape) in [("norm_in", vec![d]), ("norm_out", vec![d]), ("gate", vec![4, d]), ("up", vec![4, d]), ("down", vec![d, 4])] {
            let n = shape.iter().product();
            p.put(role, &shape, fill(&format!("gated.{role}"), n, -1.0, 1.0));
        }
        for role in ["norm_in", "norm_out"] {
            p.put(&format!("{role}_gate_down"), &[rank, d], fill(&format!("gated.{role}.down"), rank * d, -1.0, 1.0));
            p.put(&format!("{role}_gate_up"), &[d, rank], fill(&format!("gated.{role}.up"), d * rank, -1.0, 1.0));
        }
        let l = RefLayer::new(Block { norm_in: g, body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: Some(g), residual: Residual::Add }, d, p.clone());
        let x = fill("gated.x", d, -2.0, 2.0);
        let by_hand = |role: &str, v: &[f32]| {
            let y = norm::norm(&g, v, p.opt(role), None);
            norm::gated(&g, &y, |v| p.prod(&format!("{role}_gate_down"), v), |v| p.prod(&format!("{role}_gate_up"), v)).unwrap()
        };
        assert_eq!(l.norm_in(&x), by_hand("norm_in", &x));
        assert_eq!(l.norm_out(x.clone()), by_hand("norm_out", &x));
        assert_ne!(l.norm_in(&x), norm::norm(&g, &x, p.opt("norm_in"), None));
        let plain = RefLayer::new(Block { norm_in: Norm::rms(1e-6), body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: None, residual: Residual::Add }, d, p.clone());
        assert_eq!(plain.norm_in(&x), norm::norm(&Norm::rms(1e-6), &x, p.opt("norm_in"), None));
    }

    /// A block built through the backend seam: two sequences interleaved in one flat batch give what each gives alone, and the backend
    /// refuses a kind it has no reference for.
    #[test]
    fn a_block_through_the_seam() {
        let f = Fixture::load("qwen38_gdn");
        let l = Linear {
            kind: LinearKind::GatedDeltaNet,
            k_heads: 2,
            v_heads: 4,
            k_dim: 16,
            v_dim: 16,
            conv: 4,
            decay: Decay::Softplus,
            gate_act: Act::Silu,
            norm_eps: 1e-6,
            state_f32: true,
            rounding: crate::runtime::kinds::LinearRounding::F32,
        };
        let block = Block { norm_in: Norm::rms_plus_one(1e-6), body: Body::Mixer(Mixer::Linear(l)), norm_out: None, residual: Residual::Add };
        let mut p = Params::new();
        for (role, name) in [
            ("qkv", "in_proj_qkv.weight"),
            ("beta", "in_proj_b.weight"),
            ("decay", "in_proj_a.weight"),
            ("gate", "in_proj_z.weight"),
            ("a_log", "A_log"),
            ("dt_bias", "dt_bias"),
            ("norm", "norm.weight"),
            ("o", "out_proj.weight"),
        ] {
            let (shape, v) = f.tensor(name);
            p.put(role, &shape, v);
        }
        let (_, conv) = f.tensor("conv1d.weight");
        p.put("conv", &[128, 4], conv);
        p.put("norm_in", &[64], vec![0.1; 64]);
        let r = Ref::default();
        let desc = LayerDesc { index: 0, block: &block, hidden: 64 };
        let build = || r.build(&desc, &p, &Placement::default(), &mut Arenas::default()).unwrap();
        let x = f.input();
        let (a, b) = (&x[..3 * 64], &x[3 * 64..6 * 64]);
        let alone = |x: &[f32]| {
            let mut layer = build();
            let mut y = x.to_vec();
            layer.run(&mut StepCx { queue: &mut (), positions: &[0, 1, 2], seqs: &[0, 0, 0], tokens: &[] }, &mut y).unwrap();
            y
        };
        let (ya, yb) = (alone(a), alone(b));
        let mut layer = build();
        let mut y: Vec<f32> = [&a[..64], &b[..64], &a[64..128], &b[64..128], &a[128..], &b[128..]].concat();
        layer.run(&mut StepCx { queue: &mut (), positions: &[0, 0, 1, 1, 2, 2], seqs: &[7, 9, 7, 9, 7, 9], tokens: &[] }, &mut y).unwrap();
        let (mut ga, mut gb) = (Vec::new(), Vec::new());
        for (i, ch) in y.chunks(64).enumerate() {
            if i % 2 == 0 {
                ga.extend_from_slice(ch)
            } else {
                gb.extend_from_slice(ch)
            }
        }
        assert_close(&ga, &ya, 0.0, "sequence a");
        assert_close(&gb, &yb, 0.0, "sequence b");
        // (DeepSeek-V4's compressed attention through the seam too, as `RefModel` runs it)
        let f = Fixture::load("dsv4_model");
        let d = crate::runtime::describe::describe(&f.j["config"]).unwrap();
        let comp = d.desc.blocks.iter().find(|b| matches!(b.body, Body::Mixer(Mixer::Compressed(_)))).expect("a compressed attention block");
        assert!(matches!(r.supports(&KindRef::of(comp), &Format::F32), Support::Slower(_)));
        assert!(r.build(&LayerDesc { index: 3, block: comp, hidden: 64 }, &p, &Placement::default(), &mut Arenas::default()).is_ok());
    }
}
