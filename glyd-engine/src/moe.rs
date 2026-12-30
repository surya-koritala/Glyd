//! A mixture-of-experts layer on the GPU (Linear GLY-101), the block Nemotron 3 Super, GLM-5.3-Flash, Gemma-4-26B-A4B and Qwen3.6-35B-A3B share: the router (kernels/moe.cu), the pairs of a token's k experts sorted by expert
//! (the library's `moe_way`), the experts' two products over E experts' packs stacked as one matrix (the library's `moe`: one grouped launch each, at 1 token and at a prompt's thousands), the activation between them,
//! the weighted sum, and a shared expert. Every step is a launch on the stream and none reads a result on the host, so a decode step's layers capture into the CUDA graph.
//!
//! What differs between the models is data: `Router` (softmax or sigmoid scores, a selection bias, renormalizing, a scale, a per-expert scale, logits in bf16 or fp32), `Act` (SwiGLU with a clamp or without, GELU,
//! relu squared without a gate), the shared expert (a gate or none) and the widths (Nemotron 3's router reads the model's width, its experts a latent). The experts are held in a block layout (`ExpertStack`: Int6, Int5
//! and Int4; the layout's tag is the pack's, and `block_step_bytes` is the one place the step size of a layout is, with the library's dispatch of the grouped products by that tag, `glyd_gpu_mma_moe`: a new block
//! layout, GLY-134's Int3, goes in both); `Lib::moe` takes the tiered and 12-bit layouts' stacks as well (the lossless levels), which no type here holds yet.
//!
//! A relu squared layer's second matrix may be held in a row layout instead (`moe_rows::Down::Rows`): its second product then reads only the rows of the neurons that are not zero, whatever the count of tokens
//! (src/moe_rows.rs, kernels/moe_rows.cu); the first product, the activation, the router and the weighted sum's rounding are the same.
//!
//! The arithmetic is fp32 with the roundings of vLLM's fused MoE: the router in fp32 (the logits of a bf16 gate rounded to bf16, as its Linear does), the first product stored in bf16 when the activation is not fused
//! into it (a clamp, relu squared) and the activation rounded once, each pair's down sums times its weight added in fp32 and rounded once.

use crate::aside::{Aside, Place, Room};
use crate::dev::{Buf, Dev};
use crate::experts_core::{self, ExpertsCore};
use crate::experts_hopper::{self, ExpertsHopper};
use crate::experts_tile::{self, ExpertsTile};
use crate::ffi::{err, Lib, Pack, Result, Stream, Words};
use crate::gpu_ops::GpuOps;
use crate::kern::steps::{lists, RowKern, Rows, StepList, OUT};
use crate::launch;
use crate::moe_hbg::{self, HbgExperts, HbgKern};
use crate::moe_rows::{Down, RowsKern};
use crate::offload::CPU_TOKENS;
use crate::weights::PackBuf;
use glyd_gpu::pack::{Tiered, FP4R_TAG, FP4_TAG, INT4_STEP_BYTES, INT4_TAG, INT5_STEP_BYTES, INT5_TAG, INT6_STEP_BYTES, INT6_TAG};

/// Experts a router takes (moe_select8, 16, 32 and 80: 256, 512, 1,024 and 2,560, Intern-S2-Mobius's banks), and choices a token has.
pub const MAX_EXPERTS: usize = 2560;
pub const MAX_TOPK: usize = 32;

// moe_select's flags (kernels/moe.cu defines the same: a test holds them equal).
const FLAG_SIGMOID: i32 = 1;
const FLAG_RENORM: i32 = 2;
const FLAG_BF16: i32 = 4;
const FLAG_SQRTSP: i32 = 8;
const FLAG_TWO: i32 = 16;
const FLAG_CHOSEN: i32 = 32;
const FLAG_LBIAS: i32 = 64;
const FLAG_GZERO: i32 = 128;
const FLAG_WBF16: i32 = 1 << 24;
const GROUPS_SHIFT: i32 = 8;
const KEEP_SHIFT: i32 = 16;
/// Groups a router's choice takes at most (`Router::groups`): a lane of the selection's warp a group.
pub const MAX_GROUPS: usize = 32;

/// How a router scores the experts of a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scoring {
    /// softmax over all the experts (Qwen3.5 and 3.6 MoE, Gemma 4)
    Softmax,
    /// sigmoid of each expert's logit (DeepSeek's noaux_tc: GLM-5.x, Nemotron 3)
    Sigmoid,
    /// sqrt(softplus) of each expert's logit (DeepSeek-V4's noaux_tc)
    SqrtSoftplus,
    /// the top k of the logits, weighed by the softmax over those k alone (Cohere2 MoE's): the scores exp(l - the largest), not divided by their sum over
    /// every expert, the chosen ones' sum dividing them whatever `renorm` says (`kinds::RouterScore::SoftmaxChosen`)
    SoftmaxChosen,
}

/// What turns a token's router logits into its k experts and their weights (`moe_select`): the k largest scores (the bias added to a sigmoid's, to pick and not to weigh), the chosen scores divided by their
/// sum, times the per-expert scale of the chosen experts where there is one, times `scale`. Equal scores: the smaller expert first. With `groups` the choice
/// is made inside the best groups (the experts in groups one after another, a group's score the sum of its two largest choice scores, equal sums the
/// smaller group first); the weights are the chosen experts' own scores all the same.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Router {
    pub scoring: Scoring,
    pub top_k: usize,
    /// the chosen scores divided by their sum (norm_topk_prob; Gemma 4 always)
    pub renorm: bool,
    /// routed_scaling_factor: 2.5 for GLM-5.x, 5.0 for Nemotron 3, else 1
    pub scale: f32,
    /// the logits rounded to bf16 before the scores (the gate is a bf16 Linear: Qwen3.5 and 3.6, Gemma 4); else fp32 (GLM-5.x, Nemotron 3 compute the router in fp32)
    pub bf16_logits: bool,
    /// (groups, groups kept): DeepSeek-V3's n_group and topk_group, as Ling runs them (8 and 4 over 512 experts); None: the choice among every expert
    pub groups: Option<(usize, usize)>,
    /// the routers whose scores add: 1, or 2 with sigmoid scores (ERNIE's: a token's logits are both routers', [2 experts], from fp32 weights
    /// [2 experts, router_hidden] one above the other, `MoeLayer::route_f32`; an expert's score sigmoid(l) + sigmoid(l'))
    pub routers: usize,
    /// the bias added to the logits for the choice, not to the scores (Kolibri-1's: the k largest of logit + bias, each weighed by its sigmoid score):
    /// with sigmoid scores and one router (`kinds::Router::bias_on_logits`)
    pub bias_on_logits: bool,
    /// with groups: the experts of the groups not kept at a choice score of 0, not out of the choice (`kinds::Router::groups_zero`, A.X-K2's)
    pub groups_zero: bool,
    /// Experts that are the identity, scored after the routed ones (`kinds::Moe::zero_experts`, LongCat-Flash's; 0: none): the router's logits, scores,
    /// bias and choice are of `MoeCfg::experts` + this many experts, and a chosen one (its id at or past `MoeCfg::experts`) is routed nowhere by the
    /// products and adds its weight times the layer's input to the sum (`MoeLayer::identity_sum`). Such a router is the release's fp32 product: its
    /// weights fp32 (`MoeWeights::router`), its logits unrounded (`MoeLayer::route_f32`).
    pub zero: usize,
    /// each chosen weight rounded to bf16 after the scale (`kinds::Router::rounded`, Ergo's: a router its readers hold in bf16; its matrix's values are
    /// rounded as they are loaded, `dynamic::experts`)
    pub bf16_weights: bool,
    /// (n, c): the rows of a block of n choose among the same c experts (`kinds::Router::capacity`): `moe_block_choice` takes the others out of the logits
    /// before the choice, a pass's rows whole blocks from its first
    pub capacity: Option<(usize, usize)>,
}

impl Router {
    /// Qwen3.5 and 3.6 MoE (8 of 256), Gemma 4 (8 of 128; with its per-expert scale in `MoeWeights::escale`): softmax, the k largest, renormalized.
    pub const fn softmax(top_k: usize) -> Router {
        Router {
            scoring: Scoring::Softmax,
            top_k,
            renorm: true,
            scale: 1.0,
            bf16_logits: true,
            groups: None,
            routers: 1,
            bias_on_logits: false,
            groups_zero: false,
            zero: 0,
            bf16_weights: false,
            capacity: None,
        }
    }

    /// DeepSeek's noaux_tc as GLM-5.3-Flash (8 of 288, `scale` 2.5) and Nemotron 3 Super (22 of 512, `scale` 5.0) run it: sigmoid scores in fp32, the selection bias in `MoeWeights::bias`, renormalized, times `scale`.
    pub const fn sigmoid(top_k: usize, scale: f32) -> Router {
        Router {
            scoring: Scoring::Sigmoid,
            top_k,
            renorm: true,
            scale,
            bf16_logits: false,
            groups: None,
            routers: 1,
            bias_on_logits: false,
            groups_zero: false,
            zero: 0,
            bf16_weights: false,
            capacity: None,
        }
    }

    /// The experts the router scores and chooses among: the routed ones and those that are the identity (`zero`) after them.
    pub fn scored(&self, experts: usize) -> usize {
        experts + self.zero
    }

    /// moe_select's flags.
    pub fn flags(&self) -> i32 {
        (match self.scoring {
            Scoring::Sigmoid => FLAG_SIGMOID,
            Scoring::SqrtSoftplus => FLAG_SQRTSP,
            Scoring::Softmax => 0,
            Scoring::SoftmaxChosen => FLAG_CHOSEN | FLAG_RENORM,
        }) | (if self.renorm { FLAG_RENORM } else { 0 })
            | (if self.bf16_logits { FLAG_BF16 } else { 0 })
            | (if self.routers == 2 { FLAG_TWO } else { 0 })
            | (if self.bias_on_logits { FLAG_LBIAS } else { 0 })
            | (if self.groups_zero { FLAG_GZERO } else { 0 })
            | (if self.bf16_weights { FLAG_WBF16 } else { 0 })
            | self.groups.map_or(0, |(g, keep)| ((g as i32) << GROUPS_SHIFT) | ((keep as i32) << KEEP_SHIFT))
    }
}

/// The activation between an expert's two products.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// silu(gate) up, the gate rows then the up rows of the first matrix; `limit`: the gate at most it and the up within it of zero (GLM-5.x: 10)
    SwiGlu { limit: Option<f32> },
    /// gelu_tanh(gate) up (Gemma 4)
    GeGlu,
    /// gelu(gate) up, the GELU by erf (ModernBERT's dense MLP; no layer of experts has it)
    GeGluErf,
    /// relu(x) squared, the first matrix without a gate (Nemotron 3)
    Relu2,
    /// situ: beta tanh(gate / beta) sigmoid(gate) x linear tanh(up / linear) (Kimi-K3: 4 and 25)
    Situ { beta: f32, linear: f32 },
    /// min(silu(gate), limit) up, the up within `limit` of zero: the limit holds the activated gate, where `SwiGlu`'s holds the gate before its activation (Ling's
    /// limits a layer: 4 to 7 on its last layers)
    SwiGluAfter { limit: f32 },
    /// The gpt-oss SwiGLU: g sigmoid(alpha g) (u + 1) with g = min(gate, limit) and u the up within `limit` of zero, shifted by 1 after its clamp (MiniMax's:
    /// 1.702 and 7; no limit: the gate and the up as they are)
    SwiGluOai { alpha: f32, limit: Option<f32> },
}

impl Act {
    /// Whether the first matrix holds a gate and an up (twice the intermediate size in rows).
    pub fn gated(&self) -> bool {
        !matches!(self, Act::Relu2)
    }

    /// The call that makes out [rows, inter] the activation of gu [rows, 2 inter] (gate then up), or of gu [rows, inter] where there is no gate.
    pub(crate) fn call(&self, gu: u64, out: u64, rows: usize, inter: usize) -> Rows {
        let (list, first, second) = self.steps();
        let (n, k) = (rows as u32, inter as i32);
        let call = if self.gated() { Rows::gate(list, gu, out, n, k) } else { Rows::new(list, n, k).slot(0, gu, k).slot(OUT, out, k) };
        call.num(0, first).num(1, second)
    }

    /// The activation's list of steps and the list's two numbers (the limit; situ's two).
    fn steps(&self) -> (StepList, f32, f32) {
        match *self {
            Act::SwiGlu { limit } => (lists::SILU_GATE_LIMITED, limit.unwrap_or(f32::INFINITY), 0.0),
            Act::GeGlu => (lists::GELU_GATE_LIMITED, f32::INFINITY, 0.0),
            Act::GeGluErf => (lists::GELU_ERF_GATE_LIMITED, f32::INFINITY, 0.0),
            Act::Relu2 => (lists::RELU2, f32::INFINITY, 0.0),
            Act::Situ { beta, linear } => (lists::SITU_GATE, beta, linear),
            Act::SwiGluAfter { limit } => (lists::SILU_LIMITED_GATE, limit, 0.0),
            Act::SwiGluOai { alpha, limit } => (lists::SHARP_SILU_GATE, limit.unwrap_or(f32::INFINITY), alpha),
        }
    }
}

/// A layer's shape: E experts of a hidden size (the width the experts work in; the router reads `router_hidden`, the same but for Nemotron 3, whose experts work on a latent a quarter as wide) and an intermediate size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeCfg {
    pub experts: usize,
    pub router_hidden: usize,
    pub hidden: usize,
    pub inter: usize,
    pub router: Router,
    pub act: Act,
}

impl MoeCfg {
    /// Rows of an expert's first matrix: gate and up, or up alone.
    pub fn up_rows(&self) -> usize {
        if self.act.gated() {
            2 * self.inter
        } else {
            self.inter
        }
    }

    /// The library's activation of the first product: 1 (SiLU) or 2 (GELU) where the product applies it as its sums are written (no clamp; the intermediate size a multiple of 64), else 0 and `KernMoe::act` applies it.
    pub fn fused(&self) -> i64 {
        match self.act {
            Act::SwiGlu { limit: None } if self.inter.is_multiple_of(64) => 1,
            Act::GeGlu if self.inter.is_multiple_of(64) => 2,
            _ => 0,
        }
    }

    /// Whether the layer's shapes are ones the kernels and the library's products take (the block layouts: rows a multiple of 64, columns of 32): why not, else Ok.
    pub fn check(&self) -> Result<()> {
        let (e, k) = (self.experts, self.router.top_k);
        // (the experts the router scores: the routed ones and those that are the identity after them)
        let scored = self.router.scored(e);
        if e == 0 || scored > MAX_EXPERTS {
            return err(format!("{e} experts and {} that are the identity: the router takes 1 to {MAX_EXPERTS}", self.router.zero));
        }
        if k == 0 || k > scored.min(MAX_TOPK) {
            return err(format!("{k} experts a token of {scored}: 1 to {} are taken", scored.min(MAX_TOPK)));
        }
        // (experts that are the identity: one router's fp32 logits, no groups, no bias on the logits and no softmax over the chosen alone; an identity's
        // output is the layer's input, so the experts read the router's width)
        let r = &self.router;
        if r.zero > 0
            && (r.routers != 1
                || r.bf16_logits
                || r.groups.is_some()
                || r.bias_on_logits
                || r.scoring == Scoring::SoftmaxChosen
                || self.hidden != self.router_hidden)
        {
            return err(format!(
                "{} experts that are the identity beside a router of {r:?} and experts of {} over a router of {}: one router's fp32 logits with no groups, \
                 the experts on the router's width",
                r.zero, self.hidden, self.router_hidden
            ));
        }
        if !self.router_hidden.is_multiple_of(8) || self.router_hidden == 0 {
            return err(format!("a router over {} values: not divisible by 8", self.router_hidden));
        }
        if !self.hidden.is_multiple_of(64) || !self.inter.is_multiple_of(32) || !self.up_rows().is_multiple_of(64) {
            return err(format!(
                "experts of hidden size {} and intermediate size {}: the products take rows divisible by 64 ({} and {}) and columns divisible by 32",
                self.hidden,
                self.inter,
                self.hidden,
                self.up_rows()
            ));
        }
        if let Act::SwiGlu { limit: Some(l) } | Act::SwiGluAfter { limit: l } | Act::SwiGluOai { limit: Some(l), .. } = self.act {
            if l.is_nan() || l <= 0.0 {
                return err(format!("a SwiGLU clamp of {l}"));
            }
        }
        // (routers whose scores add: two, their sigmoids, the logits fp32 as they are)
        let r = &self.router;
        if r.routers != 1 && (r.routers != 2 || r.scoring != Scoring::Sigmoid || r.bf16_logits || r.groups.is_some()) {
            return err(format!("{} routers of {:?}: the selection adds the sigmoid scores of two, fp32, with no groups", r.routers, r.scoring));
        }
        // (a bias on the logits: one router's sigmoid scores, no groups)
        if r.bias_on_logits && (r.routers != 1 || r.scoring != Scoring::Sigmoid || r.groups.is_some()) {
            return err(format!(
                "a choice bias on the logits of {} routers of {:?}, groups {:?}: the selection adds it to one router's beside sigmoid scores",
                r.routers, r.scoring, r.groups
            ));
        }
        if r.groups_zero && r.groups.is_none() {
            return err("groups not kept at a choice score of 0, with no groups");
        }
        // (a choice a block of tokens makes together: one router's sigmoid scores and a bias, no groups, a token's experts among those kept)
        if let Some((n, c)) = r.capacity {
            let alone = r.routers == 1 && r.scoring == Scoring::Sigmoid && r.groups.is_none() && !r.bias_on_logits && r.zero == 0;
            if n == 0 || c < k || c > e || !alone {
                return err(format!(
                    "{c} of {e} experts a block of {n} tokens under a router of {r:?}: one router's sigmoid scores, no groups, and at least {k} kept"
                ));
            }
        }
        if let Act::SwiGluOai { alpha, .. } = self.act {
            if !alpha.is_finite() {
                return err(format!("a SwiGLU whose sigmoid's factor is {alpha}"));
            }
        }
        // (the choice within the best groups: a group a lane of the selection's warp, each of two experts or more, the kept ones holding the choices)
        if let Some((g, keep)) = self.router.groups {
            if g == 0 || g > MAX_GROUPS || !e.is_multiple_of(g) || e / g < 2 || keep == 0 || keep > g || k > keep * (e / g) {
                return err(format!(
                    "{k} experts a token of {e} in {g} groups of which {keep} are kept: the router takes up to {MAX_GROUPS} groups of two experts or more, \
                     the kept ones holding a token's experts"
                ));
            }
        }
        if let Act::Situ { beta, linear } = self.act {
            if !(beta > 0.0 && linear > 0.0) {
                return err(format!("situ's caps {beta} and {linear}"));
            }
        }
        Ok(())
    }
}

/// A block layout's bytes a step of 1,024 weights (64 rows by 16 columns) takes, by the tag in the top byte of its first word: the one table a new block layout (GLY-134's Int3) is added to, its scales being
/// 128 bytes a pair of steps as Int6's, Int5's and Int4's are (the FP4 layouts differ: `scale_bytes`).
pub fn block_step_bytes(tag: u32) -> Option<u64> {
    match tag {
        INT6_TAG => Some(INT6_STEP_BYTES as u64),
        INT5_TAG => Some(INT5_STEP_BYTES as u64),
        INT4_TAG | FP4_TAG | FP4R_TAG => Some(INT4_STEP_BYTES as u64),
        _ => None,
    }
}

/// A block layout's scale bytes for a matrix of `steps` steps of `ks` a row block: two bytes a run, one in the exact FP4 layout, and in the one with packed scales 2 bits a run and a byte a row.
pub fn scale_bytes(tag: u32, steps: u64, ks: u64) -> u64 {
    match tag {
        FP4_TAG => steps / 2 * 64,
        FP4R_TAG => steps / ks * (64 + ks * 8),
        _ => steps / 2 * 128,
    }
}

/// An expert's bytes in a block layout of `tag`: its codes and its scales (a matrix of whole row blocks of 64 rows, columns a multiple of 32).
pub fn expert_strides(tag: u32, rows: usize, cols: usize) -> Result<(u64, u64)> {
    let Some(step) = block_step_bytes(tag) else {
        return err(format!("a layout of tag {tag}: experts are held end to end in the block layouts (Int6, Int5, Int4) alone"));
    };
    if rows == 0 || !rows.is_multiple_of(64) || cols == 0 || !cols.is_multiple_of(32) {
        return err(format!("an expert of {rows} x {cols}: rows divisible by 64 and columns divisible by 32 are wanted"));
    }
    let steps = (rows / 64 * (cols / 16)) as u64;
    Ok((steps * step, scale_bytes(tag, steps, (cols / 16) as u64)))
}

/// E experts' packs end to end on the host: the codes and the scales as the library's grouped products read them (E packs of [rows, cols] are the pack of the E rows stacked).
pub struct Joined {
    pub tag: u32,
    pub tiers: [u32; 3],
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub scales: Vec<u8>,
    /// What of the codes and of the scales is a file's own bytes (src/held.rs).
    pub from: [Vec<crate::held::Part>; 2],
}

impl Joined {
    /// The packs of the experts, one each, joined: all in one layout, of one shape.
    pub fn of(packs: &[&Tiered]) -> Result<Joined> {
        let Some(p0) = packs.first() else { return err("no experts") };
        let tag = p0.tiers[0] >> 24;
        let (data_bytes, scale_bytes) = expert_strides(tag, p0.rows, p0.cols)?;
        for (i, p) in packs.iter().enumerate() {
            if p.tiers != p0.tiers || (p.rows, p.cols) != (p0.rows, p0.cols) || p.data.len() as u64 != data_bytes || p.blocks.len() as u64 != scale_bytes {
                return err(format!(
                    "expert {i}: a pack of {} x {} (words {:x?}, {} + {} bytes), where expert 0's is {} x {} ({:x?}, {data_bytes} + {scale_bytes})",
                    p.rows,
                    p.cols,
                    p.tiers,
                    p.data.len(),
                    p.blocks.len(),
                    p0.rows,
                    p0.cols,
                    p0.tiers
                ));
            }
        }
        let data = crate::weights::joined(&packs.iter().map(|p| &p.data[..]).collect::<Vec<_>>());
        let scales = crate::weights::joined(&packs.iter().map(|p| &p.blocks[..]).collect::<Vec<_>>());
        Ok(Joined { tag, tiers: p0.tiers, experts: packs.len(), rows: p0.rows, cols: p0.cols, data, scales, from: Default::default() })
    }

    /// The pack of the stacked matrix [experts rows, cols] split back into `experts` experts (it is the same bytes).
    pub fn stacked(p: &Tiered, experts: usize) -> Result<Joined> {
        if experts == 0 || !p.rows.is_multiple_of(experts) {
            return err(format!("{} rows are not {experts} experts'", p.rows));
        }
        let rows = p.rows / experts;
        let tag = p.tiers[0] >> 24;
        let (data_bytes, scale_bytes) = expert_strides(tag, rows, p.cols)?;
        if p.data.len() as u64 != data_bytes * experts as u64 || p.blocks.len() as u64 != scale_bytes * experts as u64 {
            return err(format!(
                "a pack of {} + {} bytes, where {experts} experts of {rows} x {} take {} + {}",
                p.data.len(),
                p.blocks.len(),
                p.cols,
                data_bytes * experts as u64,
                scale_bytes * experts as u64
            ));
        }
        Ok(Joined { tag, tiers: p.tiers, experts, rows, cols: p.cols, data: p.data.clone(), scales: p.blocks.clone(), from: Default::default() })
    }
}

/// E experts' matrices [rows, cols] in one block layout, end to end in device memory: `pack` is the one matrix [E rows, cols] the library's grouped products take, and an expert's own pack (`expert`) is the
/// bytes at `e * data_stride` and `e * scale_stride`, for a single-expert product or a cache's slot. The scales' base (`block_base` of the tiered layout) is not read in these layouts: none is held.
pub struct ExpertStack {
    pub pack: Pack,
    pub experts: usize,
    /// The experts the buffers have room for: `experts`, or fewer in a stack made by `pooled`.
    pub slots: usize,
    pub rows: usize,
    pub cols: usize,
    pub tag: u32,
    pub data_stride: u64,
    pub scale_stride: u64,
    pub bytes: usize,
    /// An expert's whole rows where the stack holds this GPU's slice of each expert's (src/dynamic/tp.rs: a product is gathered after it); 0: whole experts.
    pub tp_rows: usize,
    /// Where the stack is an expert cache's places of a tiered pack (`placed`, src/tiering.rs `TieredPlaces`): a place's bytes of blocks; 0 otherwise.
    pub placed: u64,
    _bufs: Keep,
}

/// What `ExpertStack::kernels_same` found of one grouped product computed by each of the experts' two kernels on the same pairs.
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelsSeen {
    /// The values compared: the product's bf16 rows, and a weighted product's fp32 rows of each pair.
    pub values: usize,
    /// Those whose bits differ.
    pub differ: usize,
    /// Whether the second run took the prompt kernel (false where the product's shape keeps the step products: nothing was compared but a kernel to itself).
    pub prompt: bool,
}

/// A grouped product's buffers for `ExpertStack::kernels_same` and `kernels_time`: random activations and weights, the plan of the pairs, the output, the
/// workspace and the counters.
struct KernelsRun<'a> {
    st: &'a ExpertStack,
    lib: &'a Lib,
    s: Stream,
    experts: usize,
    k: usize,
    t: usize,
    act: i64,
    gather: bool,
    weighted: bool,
    x: Buf,
    idb: Buf,
    wb: Buf,
    plan: Buf,
    y: Buf,
    ws: Buf,
    done: Buf,
    yn: usize,
}

impl<'a> KernelsRun<'a> {
    #[allow(clippy::too_many_arguments)]
    unsafe fn new(
        st: &'a ExpertStack,
        lib: &'a Lib,
        s: Stream,
        experts: usize,
        k: usize,
        t: usize,
        ids: &[i64],
        act: i64,
        gather: bool,
        weighted: bool,
        seed: u64,
    ) -> Result<Self> {
        let (o, cols, p) = (st.rows, st.cols, t * k);
        if st.tp_rows > 0 || ids.len() != p || p == 0 || (act != 0 && weighted) {
            return err(format!(
                "the experts' two kernels on {} ids of {t} rows by {k}, a slice of {} rows of an expert's: one GPU's whole experts, an id a pair",
                ids.len(),
                st.tp_rows
            ));
        }
        let mut r = seed | 1;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        // (bf16 words of values in (-2, 2), an eighth of them zero)
        let xv: Vec<u16> = (0..(if gather { t } else { p }) * cols)
            .map(|_| {
                let u = next();
                let f = if u & 7 == 0 { 0.0 } else { ((u >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0 };
                (f.to_bits() >> 16) as u16
            })
            .collect();
        let wv: Vec<f32> = (0..p).map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32).collect();
        let (x, idb, wb) = (Buf::new(xv.len() * 2)?, Buf::new(p * 8)?, Buf::new(p * 4)?);
        x.write(0, &xv)?;
        idb.write(0, ids)?;
        wb.write(0, &wv)?;
        let plan = Buf::zeroed((2 + 2 * experts + p) * 4)?;
        let yn = if act != 0 {
            p * o / 2
        } else if weighted {
            t * o
        } else {
            p * o
        };
        let y = Buf::new(yn * 2)?;
        let need = lib.moe_workspace(st.pack.is_twelve(), experts as i64, o as i64, cols as i64, t as i64, k as i64, act, weighted)?;
        let ws = Buf::zeroed(need.max(16))?;
        let done = Buf::zeroed((o / 64 * experts.min(p)).max(1) * 4)?;
        lib.moe_way(idb.ptr, p as i64, experts as i64, plan.ptr, s)?;
        Ok(KernelsRun { st, lib, s, experts, k, t, act, gather, weighted, x, idb, wb, plan, y, ws, done, yn })
    }

    /// The product queued on the stream by the step products (`prompt` false) or the prompt kernel; whether the prompt kernel took it.
    unsafe fn call(&self, prompt: bool) -> Result<bool> {
        let (e, tt, kk) = (self.experts as i64, self.t as i64, self.k as i64);
        let (wts, idp) = if self.weighted { (self.wb.ptr, self.idb.ptr) } else { (0, 0) };
        crate::fold::moe_prompt_force(Some(prompt));
        let before = crate::fold::moe_prompt_launches();
        let (st, ws) = (self.st, &self.ws);
        let r = if st.placed > 0 {
            self.lib.moe_placed(
                &st.pack,
                st.placed,
                e,
                self.x.ptr,
                tt,
                kk,
                self.gather,
                self.plan.ptr,
                self.act,
                wts,
                idp,
                self.y.ptr,
                ws.ptr,
                ws.bytes,
                self.done.ptr,
                self.s,
                (0, 0),
            )
        } else {
            self.lib.moe(
                &st.pack,
                e,
                self.x.ptr,
                tt,
                kk,
                self.gather,
                self.plan.ptr,
                self.act,
                wts,
                idp,
                self.y.ptr,
                ws.ptr,
                ws.bytes,
                self.done.ptr,
                self.s,
                (0, 0),
            )
        };
        crate::fold::moe_prompt_force(None);
        r?;
        Ok(crate::fold::moe_prompt_launches() > before)
    }
}

impl ExpertStack {
    /// (a check's) One grouped product of this stack by the step products and then by the prompt kernel (`fold::moe_prompt_force`), on the same pairs:
    /// `ids` (int64 [t, k]; outside 0 to experts - 1: a pair routed nowhere) the experts of `t` rows of random activations, `act` the fused activation,
    /// `gather` the rows a token's (else a pair's), `weighted` the second product's sum by random weights. Every value of the output, and of the weighted
    /// product's fp32 rows, is compared bit for bit (the buffers hold the same filler before each run, so a row a kernel leaves is seen too).
    ///
    /// # Safety
    /// As `MoeLayer::route`: the stack's buffers are live and a context with the engine's module is current.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn kernels_same(
        &self,
        lib: &Lib,
        s: Stream,
        experts: usize,
        k: usize,
        t: usize,
        ids: &[i64],
        act: i64,
        gather: bool,
        weighted: bool,
        seed: u64,
    ) -> Result<KernelsSeen> {
        let run = KernelsRun::new(self, lib, s, experts, k, t, ids, act, gather, weighted, seed)?;
        let (yn, sn) = (run.yn, if weighted { t * k * self.rows } else { 0 });
        let one = |prompt: bool| -> Result<(Vec<u16>, Vec<u32>, bool)> {
            run.y.write(0, &vec![0x7fc1u16; yn])?;
            if weighted {
                run.ws.write(0, &vec![0x7fc0_0001u32; sn])?;
            }
            let took = run.call(prompt)?;
            crate::dev::sync_stream(s)?;
            let (mut yv, mut sv) = (vec![0u16; yn], vec![0u32; sn]);
            run.y.read(0, &mut yv)?;
            if weighted {
                run.ws.read(0, &mut sv)?;
            }
            Ok((yv, sv, took))
        };
        let (y0, s0, took0) = one(false)?;
        let (y1, s1, took1) = one(true)?;
        if took0 {
            return err("the step products were asked for and the prompt kernel ran");
        }
        let differ = y0.iter().zip(&y1).filter(|(a, b)| a != b).count() + s0.iter().zip(&s1).filter(|(a, b)| a != b).count();
        Ok(KernelsSeen { values: y0.len() + s0.len(), differ, prompt: took1 })
    }

    /// (a check's) The milliseconds of one grouped product of this stack (`kernels_same`'s arguments) by the step products and by the prompt kernel: the
    /// median of `reps` calls each, a call waited for alone, after two not timed; and whether the prompt kernel took its calls.
    ///
    /// # Safety
    /// As `kernels_same`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn kernels_time(
        &self,
        lib: &Lib,
        s: Stream,
        experts: usize,
        k: usize,
        t: usize,
        ids: &[i64],
        act: i64,
        gather: bool,
        weighted: bool,
        reps: usize,
    ) -> Result<(f64, f64, bool)> {
        let run = KernelsRun::new(self, lib, s, experts, k, t, ids, act, gather, weighted, 0x5EED)?;
        let mut took = false;
        let mut ms = [0f64; 2];
        for (i, prompt) in [false, true].into_iter().enumerate() {
            let mut all = Vec::with_capacity(reps);
            for rep in 0..reps + 2 {
                crate::dev::sync_stream(s)?;
                let t0 = std::time::Instant::now();
                took = run.call(prompt)?;
                crate::dev::sync_stream(s)?;
                if rep >= 2 {
                    all.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            all.sort_by(f64::total_cmp);
            ms[i] = all[all.len() / 2];
        }
        Ok((ms[0], ms[1], took))
    }
}

/// What an `ExpertStack`'s pack reads: its codes and scales (a block layout), or a lossless pack's buffers.
#[allow(dead_code)]
enum Keep {
    Bufs([Buf; 2]),
    Placed([Buf; 3]),
    Pack(crate::weights::PackBuf),
    None,
}

impl ExpertStack {
    /// The experts of a lossless level (the tiered layout, or the 12-bit one where it is smaller): the stacked matrix [experts rows, cols] packed as one, which the library's grouped products take
    /// as they take a block layout's stack. Its experts are not at fixed strides (the codes' lengths are the weights'), so no expert's own pack is taken of it (`expert`; a cache's places are in block layouts).
    pub fn lossless(p: crate::weights::PackBuf, experts: usize) -> Result<ExpertStack> {
        let (rows_all, cols) = (p.pack.rows as usize, p.pack.cols as usize);
        if experts == 0 || !rows_all.is_multiple_of(experts) {
            return err(format!("{rows_all} rows are not {experts} experts'"));
        }
        let tag = match p.pack.words {
            Words::Tiered { tiers, .. } => tiers[0] >> 24,
            Words::Twelve { .. } => 0,
        };
        Ok(ExpertStack {
            pack: p.pack,
            experts,
            slots: experts,
            rows: rows_all / experts,
            cols,
            tag,
            data_stride: 0,
            scale_stride: 0,
            bytes: p.bytes,
            tp_rows: 0,
            placed: 0,
            _bufs: Keep::Pack(p),
        })
    }

    /// The experts as the GPU holds them, read back and decoded on the host ([experts rows, cols], bf16), where the stack is a lossless level's one pack
    /// (`lossless`): a check's, which holds the lossless level's experts to the checkpoint's bits. None: a stack it has no view of (the experts' own
    /// packs end to end, a cache's places). A lossy level's block codes (six, five or four bits) are an error: at the lossless level that is the fault
    /// the check is for.
    pub fn held_words(&self) -> Result<Option<Vec<u16>>> {
        match &self._bufs {
            Keep::Pack(p) => p.words().map(Some),
            _ if [INT6_TAG, INT5_TAG, INT4_TAG].contains(&self.tag) => err(format!("experts in a lossy level's block codes (layout tag {})", self.tag)),
            _ => Ok(None),
        }
    }

    /// No experts' buffers, the shape alone: a layer whose experts are held in another format (`MoeLayer::f8`).
    pub fn shape_only(experts: usize, rows: usize, cols: usize) -> ExpertStack {
        let pack = Pack { data: 0, words: Words::Tiered { blocks: 0, block_base: 0, tiers: [0; 3] }, rows: (experts * rows) as i64, cols: cols as i64 };
        ExpertStack { pack, experts, slots: experts, rows, cols, tag: 0, data_stride: 0, scale_stride: 0, bytes: 0, tp_rows: 0, placed: 0, _bufs: Keep::None }
    }

    /// The experts of `j` copied to the GPU.
    pub fn upload(j: &Joined) -> Result<ExpertStack> {
        let (data, scales) = (Buf::new(j.data.len())?, Buf::new(j.scales.len())?);
        data.write(0, &j.data)?;
        scales.write(0, &j.scales)?;
        [&data, &scales].into_iter().zip(&j.from).for_each(|(b, from)| crate::held::note(b, from));
        ExpertStack::from_buffers(j.tag, j.tiers, j.experts, j.rows, j.cols, data, scales)
    }

    /// The experts of `j` copied to the GPU, into the memory that outlives this engine by `name` where there is one (src/kept.rs).
    pub(crate) fn upload_as(name: &str, j: &Joined) -> Result<ExpertStack> {
        let [a, b, c] = j.tiers.map(u64::from);
        let words = [j.tag as u64, a, b, c, j.experts as u64, j.rows as u64, j.cols as u64];
        let Some(bufs) = crate::kept::put(name, &[&j.data, &j.scales], &words)? else { return ExpertStack::upload(j) };
        bufs.iter().zip(&j.from).for_each(|(b, from)| crate::held::note(b, from));
        ExpertStack::of_kept(name, bufs, &words)
    }

    /// The experts kept by `name`, where they are.
    pub(crate) fn kept(name: &str) -> Result<Option<ExpertStack>> {
        crate::kept::get(name)?.map(|(bufs, words)| ExpertStack::of_kept(name, bufs, &words)).transpose()
    }

    fn of_kept(name: &str, bufs: Vec<Buf>, words: &[u64]) -> Result<ExpertStack> {
        match (<[Buf; 2]>::try_from(bufs), words) {
            (Ok([data, scales]), &[tag, a, b, c, experts, rows, cols]) => {
                ExpertStack::from_buffers(tag as u32, [a, b, c].map(|x| x as u32), experts as usize, rows as usize, cols as usize, data, scales)
            }
            _ => err(format!("{name}: kept as another thing than a stack of experts")),
        }
    }

    /// The stack of experts whose codes and scales are in device memory already (`experts` strides each: `expert_strides`).
    pub fn from_buffers(tag: u32, tiers: [u32; 3], experts: usize, rows: usize, cols: usize, data: Buf, scales: Buf) -> Result<ExpertStack> {
        let (data_stride, scale_stride) = expert_strides(tag, rows, cols)?;
        if tiers[0] >> 24 != tag || data.bytes as u64 != data_stride * experts as u64 || scales.bytes as u64 != scale_stride * experts as u64 {
            return err(format!(
                "{experts} experts of {rows} x {cols} in the layout of tag {tag} take {} + {} bytes: {} + {} are given",
                data_stride * experts as u64,
                scale_stride * experts as u64,
                data.bytes,
                scales.bytes
            ));
        }
        let pack = Pack { data: data.ptr, words: Words::Tiered { blocks: scales.ptr, block_base: 0, tiers }, rows: (experts * rows) as i64, cols: cols as i64 };
        let bytes = data.bytes + scales.bytes;
        Ok(ExpertStack {
            pack,
            experts,
            slots: experts,
            rows,
            cols,
            tag,
            data_stride,
            scale_stride,
            bytes,
            tp_rows: 0,
            placed: 0,
            _bufs: Keep::Bufs([data, scales]),
        })
    }

    /// Room for `slots` experts' matrices [rows, cols] in a block layout, standing for a layer's `experts` (zeroed): the pack the library's grouped products read has `experts` experts' rows, and a plan made of
    /// ids below `slots` (the expert cache's: the place each chosen expert is in, `MoeLayer::experts_via`) never reaches past the room.
    pub fn pooled(tag: u32, tiers: [u32; 3], experts: usize, slots: usize, rows: usize, cols: usize) -> Result<ExpertStack> {
        let (data_stride, scale_stride) = expert_strides(tag, rows, cols)?;
        if slots == 0 || slots > experts || tiers[0] >> 24 != tag {
            return err(format!("room for {slots} experts standing for {experts}, in the layout of tag {tag} (words {tiers:x?})"));
        }
        let (data, scales) = (Buf::zeroed(slots * data_stride as usize)?, Buf::zeroed(slots * scale_stride as usize)?);
        let pack = Pack { data: data.ptr, words: Words::Tiered { blocks: scales.ptr, block_base: 0, tiers }, rows: (experts * rows) as i64, cols: cols as i64 };
        let bytes = data.bytes + scales.bytes;
        Ok(ExpertStack { pack, experts, slots, rows, cols, tag, data_stride, scale_stride, bytes, tp_rows: 0, placed: 0, _bufs: Keep::Bufs([data, scales]) })
    }

    /// `slots` places for `experts` experts [rows, cols] of a stack in the tiered layout (`tiers` its pack's), each place an expert's steps (`data_stride` bytes), its blocks (`stride` bytes, `scale_stride`) and its own
    /// block entries (steps + 1): the store copies an expert's bytes of each into a place (src/tiering.rs `TieredPlaces`), the products read them by glyd_gpu_mma_moe_placed (`moe_tp`). Zeros until then.
    pub fn placed(tiers: [u32; 3], experts: usize, slots: usize, rows: usize, cols: usize, stride: u64) -> Result<ExpertStack> {
        if slots == 0 || slots > experts || !rows.is_multiple_of(64) || !cols.is_multiple_of(16) || !stride.is_multiple_of(4) || stride == 0 {
            return err(format!("{slots} places for {experts} tiered experts of {rows} x {cols}, blocks of {stride} bytes a place"));
        }
        let steps = rows / 64 * (cols / 16);
        let (data, blocks, entries) = (Buf::zeroed(slots * steps * 1280)?, Buf::zeroed(slots * stride as usize)?, Buf::zeroed(slots * (steps + 1) * 4)?);
        let pack = Pack {
            data: data.ptr,
            words: Words::Tiered { blocks: blocks.ptr, block_base: entries.ptr, tiers },
            rows: (experts * rows) as i64,
            cols: cols as i64,
        };
        let bytes = data.bytes + blocks.bytes + entries.bytes;
        Ok(ExpertStack {
            pack,
            experts,
            slots,
            rows,
            cols,
            tag: tiers[0] >> 24,
            data_stride: (steps * 1280) as u64,
            scale_stride: stride,
            bytes,
            tp_rows: 0,
            placed: stride,
            _bufs: Keep::Placed([data, blocks, entries]),
        })
    }

    /// The places of `placed` filled with `p`'s experts, place by place: as many, of this stack's shape and tiers.
    pub(crate) fn filled(self, p: &crate::tiering::TieredPlaces) -> Result<ExpertStack> {
        let same = matches!(self.pack.words, Words::Tiered { tiers, .. } if tiers == p.tiers);
        match &self._bufs {
            Keep::Placed([data, blocks, entries]) if same && [data.bytes, blocks.bytes, entries.bytes] == [p.data.len(), p.blocks.len(), p.entries.len()] => {
                data.write(0, &p.data)?;
                blocks.write(0, &p.blocks)?;
                entries.write(0, &p.entries)?;
            }
            _ => return err(format!("{} experts of {} x {} for {} places of {} x {}", p.experts, p.rows, p.cols, self.slots, self.rows, self.cols)),
        }
        Ok(self)
    }

    /// The expert cache's places of the stack made again for `slots` experts, empty: a block layout's (`pooled`) or a tiered pack's (`placed`), the same layout
    /// and shape (#247: `MoeLayer::resize_places`). A stack that is not a cache's places is refused.
    pub fn places_remade(&self, slots: usize) -> Result<ExpertStack> {
        let Words::Tiered { tiers, .. } = self.pack.words else { return err("a 12-bit stack is not a cache's places") };
        match &self._bufs {
            Keep::Placed(_) if self.tp_rows == 0 => ExpertStack::placed(tiers, self.experts, slots, self.rows, self.cols, self.placed),
            Keep::Bufs(_) if self.tp_rows == 0 && self.slots < self.experts => ExpertStack::pooled(self.tag, tiers, self.experts, slots, self.rows, self.cols),
            _ => err(format!("a stack of {} experts with room for {} is not a cache's places", self.experts, self.slots)),
        }
    }

    /// An expert's whole rows: `tp_rows` where the stack holds slices of them, else its own.
    pub fn whole_rows(&self) -> usize {
        if self.tp_rows > 0 {
            self.tp_rows
        } else {
            self.rows
        }
    }

    /// The addresses of the codes and of the scales (of the first expert's, or of the first place).
    pub fn buffers(&self) -> [u64; 2] {
        let Words::Tiered { blocks, .. } = self.pack.words else { unreachable!("an ExpertStack holds a block layout") };
        [self.pack.data, blocks]
    }

    /// Expert `e`'s own pack [rows, cols].
    pub fn expert(&self, e: usize) -> Pack {
        assert!(self.data_stride > 0, "a lossless stack's experts are not at fixed strides");
        let Words::Tiered { blocks, block_base, tiers } = self.pack.words else { unreachable!("an ExpertStack holds a block layout") };
        Pack {
            data: self.pack.data + e as u64 * self.data_stride,
            words: Words::Tiered { blocks: blocks + e as u64 * self.scale_stride, block_base, tiers },
            rows: self.rows as i64,
            cols: self.cols as i64,
        }
    }
}

/// The shared expert: a dense gated (or relu squared, per the layer's `Act`) MLP every token goes through, added to the routed experts' sum: `up` [up rows, in] (gate rows then up rows), `down` [out, inter], and
/// the gate where there is one (Qwen3.5 and 3.6: sigmoid(x . gate) scales its output), [in] bf16.
pub struct Shared {
    pub inter: usize,
    pub up: PackBuf,
    pub down: PackBuf,
    pub gate: Option<Buf>,
    /// Its own activation where it is not the routed experts' (Ling's shared MLP, whose SwiGLU limit a layer is another list's than its experts'): gated
    /// as theirs is. None: the layer's.
    pub act: Option<Act>,
    /// Its output's factor as it is added to the routed sum (times its gate where it has one): 1, or 1/2 where the two are averaged (Cohere2 MoE's
    /// `shared_expert_combination_strategy` "average", the routed weights halved by the router's scale: `kinds::Moe::shared_average`).
    pub scale: f32,
}

impl Shared {
    /// The activation between its two products: its own, else the layer's (`layer`).
    pub fn act_of(&self, layer: Act) -> Act {
        self.act.unwrap_or(layer)
    }
}

/// The router's and the experts' weights.
pub struct MoeWeights {
    /// [experts, router_hidden] bf16
    pub router: Buf,
    /// [experts] fp32: added to the sigmoid scores to pick the experts (not to weigh them)
    pub bias: Option<Buf>,
    /// [experts] fp32: each chosen expert's weight times its entry (Gemma 4's per_expert_scale)
    pub escale: Option<Buf>,
    pub up: ExpertStack,
    pub down: Down,
}

/// (development) The router's choices of every selection, in order, while a check holds `Some` here: `tiercheck` compares two runs' routing. An eager run's alone (a
/// selection in a graph's capture is not read back).
#[cfg(feature = "dev")]
pub(crate) static ROUTES: std::sync::Mutex<Option<Vec<Seen>>> = std::sync::Mutex::new(None);

/// (development) One selection as `ROUTES` keeps it: k, the experts [tokens, k], and each token's keys the selection ranks the experts by [tokens, experts] (the score, its bias added).
#[cfg(feature = "dev")]
pub(crate) struct Seen {
    pub k: usize,
    pub ids: Vec<i64>,
    pub keys: Vec<f32>,
}

/// (development) Each layer's pairs computed by the host and the GPU from the same inputs, compared (`MoeLayer::pair_check`), while a check holds `Some` here.
#[cfg(feature = "dev")]
pub(crate) static PAIRS: std::sync::Mutex<Option<std::collections::BTreeMap<usize, PairDiff>>> = std::sync::Mutex::new(None);

/// (development) A layer's pairs compared: how many, their values, the most last places between the host's and the GPU's, the values more than 1, 4 and 16 apart, and the
/// largest difference over the pair's largest value.
#[cfg(feature = "dev")]
#[derive(Default, Debug)]
pub(crate) struct PairDiff {
    pub pairs: usize,
    pub values: usize,
    pub most: u32,
    pub over: [usize; 3],
    pub worst: f64,
    /// The pairs whose values are more than 16 last places apart somewhere, and the first of them: its call of the layer, token, choice, expert and most last places.
    pub far: usize,
    pub first: Option<(usize, usize, usize, i64, u32)>,
    pub calls: usize,
}

/// (development) Each layer's calls through the expert cache in a mode that gives the host pairs, each as the store runs it against the same call in copy mode from
/// the same inputs (`MoeLayer::join_check`), while a check holds `Some` here.
#[cfg(feature = "dev")]
pub(crate) static JOINS: std::sync::Mutex<Option<std::collections::BTreeMap<usize, JoinDiff>>> = std::sync::Mutex::new(None);

/// (development) A layer's calls as the store ran them against copy mode's (every pair on the GPU, each token's pairs added in the order of its choices and rounded
/// once): the calls, those the host computed pairs of, those with pairs on both, those whose sums differ; the token rows, those with a pair of the host's; the
/// values, those apart, the most last places of the result (bf16) between the two, the values more than 1, 4 and 16 apart, the largest difference over its row's
/// largest value; the values of rows with a pair of the host's where the engine's sum is the join as the host works it out from what the call left (the GPU's own
/// sum, the host's share: `model`, matched of compared); the host's pairs whose weighted rows were compared with the GPU's from the same inputs (fp32 last
/// places, the most); and the first value more than one last place apart, in words.
#[cfg(feature = "dev")]
#[derive(Default, Debug)]
pub(crate) struct JoinDiff {
    pub calls: usize,
    pub hosted: usize,
    pub mixed: usize,
    pub differ: usize,
    pub rows: usize,
    pub host_rows: usize,
    pub values: usize,
    pub apart: usize,
    pub most: u32,
    pub over: [usize; 3],
    pub worst: f64,
    pub model: (usize, usize),
    pub pairs: (usize, u32),
    pub first: Option<String>,
}

/// The layer's kernels (kernels/moe.cu) with typed launches. Device addresses are `u64`.
pub struct MoeKern {
    /// Whether a router's logits may have the bits of a pass of many rows (`MoeScratch::may_tile`)
    many: std::cell::Cell<bool>,
    logits: crate::kt::moe_logits,
    // the same bits for a pass of many tokens (`LOGITS_MANY`)
    logits_many: crate::kt::moe_logits_many,
    // in an order of sums of its own, where a pass takes Hopper's products of many rows (`experts_hopper::many`)
    logits_tiles: crate::kt::moe_logits_tiles,
    select: Selects,
    /// The same choice, bit for bit, by the warp's own reductions, where it is taken: on Hopper GPUs. GLYD_ENGINE_CHOICE=1 and =0 (a development build's): on every GPU, on none.
    choose: Option<Selects>,
    /// the experts a block of tokens chooses among together, before the choice (`Router::capacity`)
    block_choice: crate::kt::moe_block_choice,
    // the activations between the experts' products, and the sums added a value at a time
    rows: RowKern,
    add: crate::kt::moe_add,
    // a block layout's routed sum, each token's pairs' weighted rows in the order of its choices, rounded once, as the product's own sum adds them, and the host's sums by token where given
    sum_host: crate::kt::moe_sum_host,
    // the weighed experts' activation, each pair's weight in it, and the routing by token (kernels/dsv4.cu: the release's, DeepSeek-V4's)
    act_w: crate::kt::v4_moe_act,
    hash: crate::kt::v4_hash_select,
    // the FP8 experts' sum (each pair's own row): the pairs' rows, the weighted sum
    inv: crate::kt::moe_inv,
    wsum: crate::kt::moe_wsum,
    // the FP8 experts' places in the expert cache: their heads made their own (src/f8.rs F8Places)
    f8_rebase: crate::kt::moe_f8_rebase,
    // the normed experts' router of fp32 weights and their normed weighted sum (kernels/muse.cu: transformers', Muse Spark's)
    router_f32: crate::kt::muse_router,
    norm_sum: crate::kt::muse_moe_sum,
    // each expert's output normed by its own weight, then weighed and summed (Ergo's)
    out_norm_sum: crate::kt::moe_out_norm_sum,
    // the expert cache planned on the GPU (src/devplan.rs): the plan, the copies into places, the wait for the host's pairs, their sums brought to the GPU (or each pair's row beside the GPU's)
    xp_plan: crate::kt::xp_plan,
    xp_fill: crate::kt::xp_fill,
    xp_wait: crate::kt::xp_wait,
    xp_take: crate::kt::xp_take,
    xp_rows: crate::kt::xp_rows,
}

/// The tokens of a call from which the router's logits take the kernel that reads the tokens' rows once for 4 experts (kernels/moe.cu: moe_logits_many): a pass of many rows. (A decode
/// step's few rows are spread over more blocks by the other.)
const LOGITS_MANY: usize = 64;

/// The widest rows `MoeKern::out_norm_sum` norms (kernels/moe.cu `moe_out_norm_sum`: 32 values a thread of 256).
pub const OUT_NORM_WIDTH: usize = 8192;

/// The select kernel for `experts` (8, 16, 32 or 80 registers a lane: 256, 512, 1,024 or 2,560 experts).
pub(crate) fn select_index(experts: usize) -> Result<usize> {
    match experts {
        1..=256 => Ok(0),
        257..=512 => Ok(1),
        513..=1024 => Ok(2),
        1025..=MAX_EXPERTS => Ok(3),
        _ => err(format!("{experts} experts: the router takes 1 to {MAX_EXPERTS}")),
    }
}

fn aligned(p: u64, what: &str) -> Result<()> {
    if !p.is_multiple_of(16) {
        return err(format!("{what}: {p:#x} is not 16-byte aligned"));
    }
    Ok(())
}

/// A router's choice by 8, 16, 32 and 80 registers a lane (`select_index`).
pub(crate) type Selects = [crate::dev::ByArgs<crate::dev::ArgsOf<crate::kt::moe_select8>>; 4];

/// The kernels of a router's choice: those that find each choice by the warp's own reductions (`by_warp`), or by exchanges between its lanes.
pub(crate) fn selects(dev: &Dev, by_warp: bool) -> Result<Selects> {
    Ok(if by_warp {
        [
            dev.by_args::<crate::kt::moe_choose8>()?,
            dev.by_args::<crate::kt::moe_choose16>()?,
            dev.by_args::<crate::kt::moe_choose32>()?,
            dev.by_args::<crate::kt::moe_choose80>()?,
        ]
    } else {
        [
            dev.by_args::<crate::kt::moe_select8>()?,
            dev.by_args::<crate::kt::moe_select16>()?,
            dev.by_args::<crate::kt::moe_select32>()?,
            dev.by_args::<crate::kt::moe_select80>()?,
        ]
    })
}

/// (development) What a check has every router's choice be from here on (`choose_by`).
#[cfg(feature = "dev")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Choice {
    /// the one this engine takes
    Taken,
    /// by exchanges between the lanes, as with GLYD_ENGINE_CHOICE=0
    Exchanges,
    /// a planted fault: the one it takes, every weight times a scale one bit too large
    Planted,
}

#[cfg(feature = "dev")]
static CHOICE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(Choice::Taken as u8);

/// (development) A graph keeps the choice it was captured with.
#[cfg(feature = "dev")]
pub(crate) fn choose_by(what: Choice) {
    CHOICE.store(what as u8, std::sync::atomic::Ordering::Relaxed);
}

impl MoeKern {
    pub fn load(dev: &Dev) -> Result<MoeKern> {
        Ok(MoeKern {
            many: Default::default(),
            logits: dev.typed()?,
            logits_many: dev.typed()?,
            logits_tiles: dev.typed()?,
            select: selects(dev, false)?,
            choose: match crate::tune!("GLYD_ENGINE_CHOICE").as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => crate::fold::hopper_gpu()? || crate::fold::by_chip()?,
            }
            .then(|| selects(dev, true))
            .transpose()?,
            block_choice: dev.typed()?,
            rows: RowKern::load(dev)?,
            add: dev.typed()?,
            sum_host: dev.typed()?,
            act_w: dev.typed()?,
            hash: dev.typed()?,
            inv: dev.typed()?,
            wsum: dev.typed()?,
            f8_rebase: dev.typed()?,
            router_f32: dev.typed()?,
            norm_sum: dev.typed()?,
            out_norm_sum: dev.typed()?,
            xp_plan: dev.typed()?,
            xp_fill: dev.typed()?,
            xp_wait: dev.typed()?,
            xp_take: dev.typed()?,
            xp_rows: dev.typed()?,
        })
    }

    /// logits [t, e] (fp32) = x [t, h] W^T for a bf16 W [e, h], the rows of x `xs` elements apart: the router's logits in fp32 (and the shared expert's gate's, with e = 1). h a multiple of 8; x, W and xs 16-byte aligned.
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernel reads and writes (kernels/moe.cu).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn logits(&self, s: Stream, x: u64, xs: usize, w: u64, logits: u64, t: usize, e: usize, h: usize) -> Result<()> {
        if !h.is_multiple_of(8) || !xs.is_multiple_of(8) || xs < h {
            return err(format!("a router over {h} values in rows {xs} apart: both divisible by 8, the rows at least {h} apart"));
        }
        aligned(x, "the router's input")?;
        aligned(w, "the router's weights")?;
        if t == 0 || e == 0 {
            return Ok(());
        }
        if e >= 8 && h.is_multiple_of(16) && experts_hopper::many(t, self.many.get())? {
            return launch!(self.logits_tiles, [(e as u32).div_ceil(32), (t as u32).div_ceil(64), 1], [128, 1, 1], smem 4 * 64 * 32 * 4, s; x, xs as i32, w, logits, t as i32, e as i32, h as i32);
        }
        if t >= LOGITS_MANY && e >= 8 && crate::experts_core::measured()? {
            return launch!(self.logits_many, [(e as u32).div_ceil(4), (t as u32).div_ceil(8), 1], [128, 1, 1], s; x, xs as i32, w, logits, t as i32, e as i32, h as i32);
        }
        launch!(self.logits, [(e as u32).div_ceil(2), (t as u32).div_ceil(8), 1], [256, 1, 1], s; x, xs as i32, w, logits, t as i32, e as i32, h as i32)
    }

    /// For each of `t` tokens, its `k` experts into ids [t, k] (int64, as `Lib::moe_way` reads them) and their weights into wts [t, k] (fp32) from logits [t, e] (fp32): see `Router`. `bias` and `escale` (fp32 [e]): 0 for none.
    ///
    /// # Safety
    /// As `logits`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select(&self, s: Stream, logits: u64, bias: u64, escale: u64, ids: u64, wts: u64, t: usize, e: usize, k: usize, r: &Router) -> Result<()> {
        let by = self.choose.as_ref();
        #[cfg(feature = "dev")]
        let by = by.filter(|_| CHOICE.load(std::sync::atomic::Ordering::Relaxed) != Choice::Exchanges as u8);
        let kern = &by.unwrap_or(&self.select)[select_index(e)?];
        #[cfg(feature = "dev")]
        let planted = Router { scale: f32::from_bits(r.scale.to_bits() + 1), ..*r };
        #[cfg(feature = "dev")]
        let r = if CHOICE.load(std::sync::atomic::Ordering::Relaxed) == Choice::Planted as u8 { &planted } else { r };
        if k == 0 || k > MAX_TOPK || k > e {
            return err(format!("{k} experts a token of {e}"));
        }
        if t == 0 {
            return Ok(());
        }
        // (a block of tokens chooses among the same experts: the others out of its rows' logits first)
        if let Some((n, c)) = r.capacity {
            if n == 0 || !t.is_multiple_of(n) || bias == 0 {
                return err(format!("{t} tokens whose blocks of {n} choose {c} experts together: whole blocks, and a bias an expert, are wanted"));
            }
            launch!(self.block_choice, [(t / n) as u32, 1, 1], [256, 1, 1], smem (e * 4) as u32, s; logits, bias, t as i32, e as i32, n as i32, c as i32, r.flags())?;
        }
        launch!(kern, [(t as u32).div_ceil(4), 1, 1], [128, 1, 1], s; logits, bias, escale, ids, wts, t as i32, e as i32, k as i32, r.flags(), r.scale)?;
        #[cfg(feature = "dev")]
        if let Some(seen) = ROUTES.lock().map_err(|_| crate::ffi::Error("the routes' lock".into()))?.as_mut() {
            crate::dev::sync_stream(s)?;
            let (mut got, mut keys, mut b) = (vec![0i64; t * k], vec![0f32; t * e], vec![0f32; if bias != 0 { e } else { 0 }]);
            crate::dev::read_dev(ids, &mut got)?;
            if r.routers == 2 {
                // (two routers: a row's logits are both routers' [2 e]; its keys the two sigmoids added, the bias after)
                let mut both = vec![0f32; t * 2 * e];
                crate::dev::read_dev(logits, &mut both)?;
                if bias != 0 {
                    crate::dev::read_dev(bias, &mut b)?;
                }
                let sig = |l: f32| 1.0 / (1.0 + (-l).exp());
                for (row, two) in keys.chunks_mut(e).zip(both.chunks(2 * e)) {
                    row.iter_mut().enumerate().for_each(|(j, x)| *x = sig(two[j]) + sig(two[e + j]) + b.get(j).copied().unwrap_or(0.0));
                }
                seen.push(Seen { k, ids: got, keys });
                return Ok(());
            }
            crate::dev::read_dev(logits, &mut keys)?;
            if bias != 0 {
                crate::dev::read_dev(bias, &mut b)?;
            }
            // (the kernel's keys: the logits (rounded to bf16 where the router's are), their scores, the bias added; with the bias on the logits, the
            // logits and the bias)
            for row in keys.chunks_mut(e) {
                if r.bf16_logits {
                    row.iter_mut().for_each(|l| *l = f32::from_bits(((l.to_bits() + 0x7fff + ((l.to_bits() >> 16) & 1)) >> 16) << 16));
                }
                match r.scoring {
                    _ if r.bias_on_logits => {}
                    Scoring::SqrtSoftplus => row.iter_mut().for_each(|l| *l = (if *l > 20.0 { *l } else { l.exp().ln_1p() }).sqrt()),
                    Scoring::Sigmoid => row.iter_mut().for_each(|l| *l = 1.0 / (1.0 + (-*l).exp())),
                    Scoring::Softmax => {
                        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        row.iter_mut().for_each(|l| *l = (*l - mx).exp());
                        let z: f32 = row.iter().sum();
                        row.iter_mut().for_each(|l| *l /= z);
                    }
                    // (the logits' order: exp(l - the largest), not divided)
                    Scoring::SoftmaxChosen => {
                        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        row.iter_mut().for_each(|l| *l = (*l - mx).exp());
                    }
                }
                row.iter_mut().zip(&b).for_each(|(l, b)| *l += b);
                // (an expert its block of tokens did not keep: no number, `moe_block_choice`)
                if r.capacity.is_some() {
                    row.iter_mut().filter(|l| l.is_nan()).for_each(|l| *l = f32::NEG_INFINITY);
                }
                // (the choice within the best groups: an expert of a group that is not kept is out of it, or at a key of 0 where the router says so)
                if let Some((g, keep)) = r.groups {
                    let per = e / g.max(1);
                    let mut sums: Vec<(usize, f32)> = (0..g)
                        .map(|j| {
                            let mut v = row[j * per..(j + 1) * per].to_vec();
                            v.sort_by(|a, b| b.total_cmp(a));
                            (j, v.iter().take(2).sum())
                        })
                        .collect();
                    sums.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    for &(j, _) in sums.iter().skip(keep) {
                        row[j * per..(j + 1) * per].fill(if r.groups_zero { 0.0 } else { f32::NEG_INFINITY });
                    }
                }
            }
            seen.push(Seen { k, ids: got, keys });
        }
        Ok(())
    }

    /// out [rows, inter] = the activation of gu [rows, 2 inter] (gate then up) or, for relu squared, of gu [rows, inter] (out = gu is fine): see `Act`. inter a multiple of 8.
    ///
    /// # Safety
    /// As `logits`.
    pub unsafe fn act(&self, s: Stream, gu: u64, out: u64, rows: usize, inter: usize, a: &Act) -> Result<()> {
        self.act_of(s, gu, out, 0, 0, rows, inter, a)
    }

    /// `act` of an experts' products, whose rows are the order of `plan` (of `e` experts): the rows past the pairs it routes left alone (no product wrote them: a wave's, or the
    /// pairs the host takes).
    ///
    /// # Safety
    /// As `act`; `plan` the plan of the products that wrote `gu`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn act_of(&self, s: Stream, gu: u64, out: u64, plan: u64, e: usize, rows: usize, inter: usize, a: &Act) -> Result<()> {
        if !inter.is_multiple_of(8) {
            return err(format!("intermediate size {inter}: not divisible by 8"));
        }
        aligned(gu, "the activation's input")?;
        aligned(out, "the activation's output")?;
        if rows == 0 {
            return Ok(());
        }
        self.rows.run(s, &a.call(gu, out, rows, inter).plan(plan, e))
    }

    /// out [rows, inter] = the xIELU of x [rows, inter] by its four numbers `p` (bf16 [4]: alpha_p, alpha_n, beta, eps, a small tensor of the model's: `kinds::Act::Xielu`).
    /// inter a multiple of 8.
    ///
    /// # Safety
    /// As `logits`; `p` a live device buffer of 4 bf16.
    pub unsafe fn xielu(&self, s: Stream, x: u64, out: u64, p: u64, rows: usize, inter: usize) -> Result<()> {
        if !inter.is_multiple_of(8) {
            return err(format!("intermediate size {inter}: not divisible by 8"));
        }
        aligned(x, "the activation's input")?;
        aligned(out, "the activation's output")?;
        if rows == 0 {
            return Ok(());
        }
        let k = inter as i32;
        self.rows.run(s, &Rows::new(lists::XIELU, rows as u32, k).slot(0, x, k).slot(5, p, 0).slot(OUT, out, k))
    }

    /// `act`'s SwiGLU as transformers computes it on bf16 tensors: out = bf16(bf16(silu(gate)) up), no clamp (the normed experts').
    ///
    /// # Safety
    /// As `logits`.
    pub unsafe fn act_rounded(&self, s: Stream, gu: u64, out: u64, plan: u64, e: usize, rows: usize, inter: usize) -> Result<()> {
        if !inter.is_multiple_of(8) {
            return err(format!("intermediate size {inter}: not divisible by 8"));
        }
        aligned(gu, "the activation's input")?;
        aligned(out, "the activation's output")?;
        if rows == 0 {
            return Ok(());
        }
        self.rows.run(s, &Rows::gate(lists::SILU_GATE_ROUNDED, gu, out, rows as u32, inter as i32).plan(plan, e))
    }

    /// y [rows, h] += g sh [rows, h], g = sigmoid(gate[row]) for an fp32 `gate` [rows] (0: g = 1).
    ///
    /// # Safety
    /// As `logits`.
    /// y [t, h] = each token's rows of `rows` [t k, h] (each pair's own, in the plan's order) times its weights `wts` [t, k], summed in fp32 in its choices' order; `ids` int64 [t k] what the plan was made
    /// of, a pair whose id is no expert adding nothing; `inv` int32 [t k] scratch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn wsum(&self, s: Stream, rows: u64, plan: u64, inv: u64, ids: u64, wts: u64, y: u64, t: usize, k: usize, e: usize, h: usize) -> Result<()> {
        let p = t * k;
        launch!(self.inv, [(p as u32).div_ceil(256), 1, 1], [256, 1, 1], s; plan, inv, p as i32, e as i32)?;
        launch!(self.wsum, [t as u32, (h as u32 / 8).div_ceil(256), 1], [256, 1, 1], s; rows, inv, ids, wts, y, k as i32, h as i32, e as i32)
    }

    /// The heads of an FP8 stack's places (`F8Mat::place_heads`: `n` heads at `heads`, `per` a place, a place's var `vmax` words) made their own place's, after the store's copies.
    ///
    /// # Safety
    /// `heads` a live device buffer of `n` heads of 8 words.
    pub unsafe fn f8_rebase(&self, s: Stream, heads: u64, n: usize, per: usize, vmax: usize) -> Result<()> {
        if n == 0 || per == 0 || vmax == 0 {
            return Ok(());
        }
        launch!(self.f8_rebase, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; heads, n as i64, per as i64, vmax as i64)
    }

    /// y [n] bf16 += x [n] fp32 (the host's sums into a block layout's routed sum).
    ///
    /// # Safety
    /// y and x live device buffers of n values.
    pub unsafe fn add_f32(&self, s: Stream, y: u64, x: u64, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.rows.run(s, &Rows::new(lists::ADD, 1, n as i32).slot(0, y, 0).slot_f32(1, x, 0))
    }

    pub unsafe fn add(&self, s: Stream, y: u64, sh: u64, gate: u64, f: f32, rows: usize, h: usize) -> Result<()> {
        if !h.is_multiple_of(8) {
            return err(format!("width {h}: not divisible by 8"));
        }
        aligned(y, "the routed sum")?;
        aligned(sh, "the shared expert's output")?;
        if rows == 0 {
            return Ok(());
        }
        launch!(self.add, [rows as u32, (h as u32 / 8).div_ceil(256), 1], [256, 1, 1], s; y, sh, gate, f, h as i32)
    }
}

/// A hummingbird layer's experts in the expert cache (src/offload.rs `ExpertStore`, docs/design/hummingbird.md): the store, the layer's two groups' numbers there (one a bit width; None where the layer has no expert of that width), each
/// expert's group and number in it (the store places a call's pairs by them), the GPU the layer runs on, and the buffers a call's places, the sum's ids and the host's sums go through (a call of at most `offload::CPU_TOKENS` tokens).
pub struct HbCache {
    pub store: std::rc::Rc<crate::offload::ExpertStore>,
    pub layers: [Option<usize>; 2],
    pub group_of: Vec<u8>,
    pub local_of: Vec<u16>,
    pub ordinal: i32,
    ways: [Buf; 2],
    sids: Buf,
    part: Buf,
}

impl HbCache {
    /// The cache of a layer of `top_k` choices a token and experts of `width`, its groups `layers` of `store` on the GPU `ordinal`. The places of a group the layer does not have stay -1 (no pair of it is on the GPU).
    pub fn new(
        store: std::rc::Rc<crate::offload::ExpertStore>,
        layers: [Option<usize>; 2],
        group_of: Vec<u8>,
        local_of: Vec<u16>,
        ordinal: i32,
        top_k: usize,
        width: usize,
    ) -> Result<HbCache> {
        let pairs = crate::offload::CPU_TOKENS * top_k.max(1);
        // (-1 in every place: no pair of a group the store does not fill is on the GPU)
        let way = || crate::weights::upload_bytes(&vec![0xFFu8; pairs * 8]);
        let (ways, sids, part) = ([way()?, way()?], Buf::new(pairs * 8)?, Buf::new(crate::offload::CPU_TOKENS * width * 4)?);
        Ok(HbCache { store, layers, group_of, local_of, ordinal, ways, sids, part })
    }

    /// Device bytes of the cache's own buffers.
    pub fn bytes(&self) -> usize {
        self.ways[0].bytes + self.ways[1].bytes + self.sids.bytes + self.part.bytes
    }
}

/// A layer's experts in the expert cache (src/offload.rs `ExpertStore`, docs/design/runtime.md §6): the store, the layer's number there, and the GPU the layer runs on. The layer's stacks are the cache's places.
pub struct ExpertCache {
    pub store: std::rc::Rc<crate::offload::ExpertStore>,
    pub layer: usize,
    pub ordinal: i32,
    /// The places a layer it was made with (the plan's): what `MoeLayer::resize_places` makes them again at once the GPU's memory is free.
    pub places: usize,
}

/// A layer's places in the expert cache that can be made another number (`MoeLayer::cache_places`, #247): those it has now, those it was loaded with, the
/// least it is made with (a token's experts, as the planner gives a smaller GPU: fewer make every call waves), and the GPU bytes of one (an expert's matrices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Places {
    pub now: usize,
    pub loaded: usize,
    pub least: usize,
    pub bytes: u64,
}

/// How a hummingbird layer in the cache sums its pairs (`MoeLayer::hb_cached`): linear in the experts' outputs with the router's weights (`experts_via`), with the weights in the activation (`forward_weighed`, `act_w`:
/// `ones` fp32 [t k] for the sum), or each expert's output normed before it is weighed (`forward_normed`: the input scale `post_w`, `eps`, the pairs' rows `inv`).
#[derive(Clone, Copy, Debug)]
pub enum HbSum {
    Linear,
    Weighed { ones: u64, lim: f32, fp8: usize },
    Normed { post_w: u64, eps: f32, inv: u64 },
}

/// A layer: its config, its weights and its shared expert. The buffers its calls work in are the model's (`MoeScratch`, one for all its layers).
pub struct MoeLayer {
    pub cfg: MoeCfg,
    pub w: MoeWeights,
    pub shared: Option<Shared>,
    /// The experts in the FP8 format, as an FP8 checkpoint has them (`w.up` and `w.down` their shapes alone): the products `F8Mat::moe`'s, the weighted sum of each pair's own row.
    pub f8: Option<crate::f8::F8Experts>,
    /// The shared expert's two matrices in the FP8 format (its gate and up as one, its down), as the release has them; `shared` then holds their shapes alone (`PackBuf::shape_only`).
    pub shared8: Option<(crate::f8::F8Mat, crate::f8::F8Mat)>,
    /// The experts in the hummingbird format (src/moe_hbg.rs: codebook rows of 2 and 3 bits in the basis of a rotation, any width, gated or not): the products are `HbgKern`'s and the weighted sum is in the rotated basis, rotated back once
    /// (`w.up` and `w.down` their shapes alone).
    pub hb: Option<HbgExperts>,
    /// Where `hb`'s experts are in the expert cache's places, the computer's memory holding them all (or some, the rest read from the packed directory): the store and the layer's groups there (`with_hb_cache`).
    pub hb_cache: Option<HbCache>,
    /// Where the experts of the stacks (`ExpertStack::pooled`: the cache's places) are in the expert cache, every one in the computer's memory: the store, the layer's number there, the GPU (`with_cache`; R12, #232).
    pub cache: Option<ExpertCache>,
    /// The experts' outputs are each normed by a weight of their own before they are weighed (`kinds::Moe::out_norm`, Ergo's: `forward_out_normed`): the scratch
    /// holds each pair's activation and second product's row (`Shape::out_norm`).
    pub out_norm: bool,
    /// The stacks hold some of the layer's experts whole, the others other GPUs of the group (src/dynamic/wide.rs, `with_wide`).
    pub wide: Option<crate::dynamic::wide::Layer>,
}

impl MoeLayer {
    /// The layer, the weights' shapes held to the config's (and the shared expert's to its intermediate size and the layer's activation).
    pub fn new(cfg: MoeCfg, w: MoeWeights, shared: Option<Shared>) -> Result<MoeLayer> {
        cfg.check()?;
        let (e, hidden, inter, up_rows) = (cfg.experts, cfg.hidden, cfg.inter, cfg.up_rows());
        let shape = |s: &ExpertStack, what: &str, rows: usize, cols: usize| -> Result<()> {
            if (s.experts, s.whole_rows(), s.cols) != (e, rows, cols) {
                return err(format!(
                    "the experts' {what}: {} experts of {} x {}, where the layer has {e} of {rows} x {cols}",
                    s.experts,
                    s.whole_rows(),
                    s.cols
                ));
            }
            Ok(())
        };
        shape(&w.up, "first matrix", up_rows, hidden)?;
        match &w.down {
            Down::Block(d) => shape(d, "second matrix", hidden, inter)?,
            rows => rows.check(&cfg)?,
        }
        // (a router of experts that are the identity: fp32 weights of every expert it scores, its bias of them all)
        let (scored, zero) = (cfg.router.scored(e), cfg.router.zero);
        let router_bytes = if zero > 0 { scored * cfg.router_hidden * 4 } else { e * cfg.router_hidden * 2 };
        if w.router.bytes < router_bytes || w.bias.as_ref().is_some_and(|b| b.bytes < scored * 4) || w.escale.as_ref().is_some_and(|b| b.bytes < e * 4) {
            return err("the router's weights, bias or per-expert scale are smaller than the layer's experts take");
        }
        // (a softmax's bias picks as a sigmoid's does: added to the scores, LongCat-Flash's; over the chosen logits alone it has no meaning)
        if cfg.router.scoring == Scoring::SoftmaxChosen && w.bias.is_some() {
            return err("a selection bias with the softmax of the chosen logits alone: the selection adds one to the other scores");
        }
        // (an identity expert's weight times the input joins the routed sum where each pair's weighted row is kept (`identity_sum`): a block layout's second
        // product on one GPU, its per-expert scale none)
        if zero > 0 && (w.escale.is_some() || w.up.tp_rows > 0 || !matches!(&w.down, Down::Block(d) if d.tp_rows == 0)) {
            return err(format!(
                "{zero} experts that are the identity beside a per-expert scale, experts sliced across GPUs or a second matrix in a row layout: their sum \
                 is a block layout's on one GPU"
            ));
        }
        if let Some(sx) = &shared {
            let (rows, in_, out) = (if cfg.act.gated() { 2 * sx.inter } else { sx.inter }, sx.up.pack.cols as usize, sx.down.whole_rows());
            if sx.up.whole_rows() != rows
                || sx.down.pack.cols as usize != sx.inter
                || !in_.is_multiple_of(8)
                || !out.is_multiple_of(8)
                || !sx.inter.is_multiple_of(8)
            {
                return err(format!("the shared expert's matrices {} x {} and {} x {}, where its intermediate size {} wants {rows} x (a width divisible by 8) and (a width divisible by 8) x {}", sx.up.pack.rows, in_, sx.down.pack.rows, sx.down.pack.cols, sx.inter, sx.inter));
            }
            if sx.gate.as_ref().is_some_and(|g| g.bytes < in_ * 2) {
                return err("the shared expert's gate is smaller than its input");
            }
            if let Some(a) = sx.act {
                if a.gated() != cfg.act.gated()
                    || matches!(a, Act::SwiGlu { limit: Some(l) } | Act::SwiGluAfter { limit: l } | Act::SwiGluOai { limit: Some(l), .. } if l.is_nan() || l <= 0.0)
                {
                    return err(format!("a shared expert of {a:?} beside experts of {:?}: one gated as they are, its limit above 0", cfg.act));
                }
            }
        }
        Ok(MoeLayer { cfg, w, shared, f8: None, shared8: None, hb: None, hb_cache: None, cache: None, out_norm: false, wide: None })
    }

    /// The layer whose stacks (`ExpertStack::placed`) hold this GPU's experts of a group's, a place each in `wide`'s order.
    pub fn with_wide(mut self, wide: crate::dynamic::wide::Layer) -> Result<MoeLayer> {
        let held = |st: &ExpertStack| st.placed > 0 && st.slots == wide.mine().len();
        if !held(&self.w.up) || !matches!(&self.w.down, Down::Block(d) if held(d)) || self.cfg.router.zero > 0 || !self.cfg.hidden.is_multiple_of(4) {
            return err("experts spread whole over a group's GPUs: two lossless matrices an expert, in as many places as the GPU holds");
        }
        self.wide = Some(wide);
        Ok(self)
    }

    /// The layer whose experts' outputs are each normed by a weight of their own (`out_norm`, `forward_out_normed`): relu(x)^2 experts with no shared expert of
    /// the core's (the block's lowering runs it), every one on the GPU in a block layout, their rows no wider than the sum's kernel's 8,192.
    pub fn with_out_norm(mut self) -> Result<MoeLayer> {
        if self.cfg.act != Act::Relu2 || self.shared.is_some() || self.cfg.hidden > OUT_NORM_WIDTH || self.cfg.router.zero > 0 || self.cfg.router.routers != 1 {
            return err(format!(
                "experts normed by their own weights of {:?} on a width of {} beside a shared expert {}: relu(x)^2 experts on a width of {OUT_NORM_WIDTH} at most, \
                 one router, no shared expert of the core's",
                self.cfg.act,
                self.cfg.hidden,
                self.shared.is_some()
            ));
        }
        self.out_norm = true;
        Ok(self)
    }

    /// The shared expert's matrices in the FP8 format (`shared8`): the shapes of `shared`'s, which holds them alone.
    pub fn with_shared8(mut self, up: crate::f8::F8Mat, down: crate::f8::F8Mat) -> Result<MoeLayer> {
        let Some(sx) = &self.shared else { return err("FP8 shared expert matrices for a layer without a shared expert") };
        if (up.whole_n(), up.k, down.whole_n(), down.k)
            != (sx.up.pack.rows as usize, sx.up.pack.cols as usize, sx.down.pack.rows as usize, sx.down.pack.cols as usize)
            || sx.up.bytes + sx.down.bytes != 0
        {
            return err("the FP8 shared expert's matrices and the shapes held beside them differ");
        }
        self.shared8 = Some((up, down));
        Ok(self)
    }

    /// y = x times the shared expert's first (`up`) or second matrix, in whichever format it is held.
    ///
    /// # Safety
    /// As `route`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn shared_lin(&self, by: &dyn DenseBy, sc: &MoeScratch, s: Stream, up: bool, x: u64, t: usize, y: u64) -> Result<()> {
        self.shared_lin_in(by, (&sc.ws, &sc.done), s, up, x, t, y)
    }

    /// `shared_lin` with the library's workspace and counters `wd` (the scratch's, or `Beside`'s for the products on its stream).
    #[allow(clippy::too_many_arguments)]
    unsafe fn shared_lin_in(&self, by: &dyn DenseBy, wd: (&Buf, &Buf), s: Stream, up: bool, x: u64, t: usize, y: u64) -> Result<()> {
        let (ws, done) = wd;
        match (&self.shared8, &self.shared) {
            (Some((u, d)), _) => (if up { u } else { d }).linear(by.lib(), x, t, y, ws.ptr, ws.bytes, done.ptr, s),
            (None, Some(sx)) => by.dense(if up { &sx.up } else { &sx.down }, x, t, y, wd, s),
            (None, None) => err("no shared expert"),
        }
    }

    /// The layer with its experts in the FP8 format (`f8`): the router and its bias, the shared expert, as `new`'s. The activation is its own kernel's whatever the library's products
    /// would fuse (`experts_products`: the first product's rows, then the activation into H), and the second product's rows go where the first's were (the scratch's rows a pair the
    /// wider of the two: `Shape::f8`), so an expert's first matrices may have fewer rows than the layer is wide (GLM-5.3's: 4,096 of 6,144, SwiGLU with no limit).
    pub fn new_f8(cfg: MoeCfg, router: Buf, bias: Option<Buf>, f8: crate::f8::F8Experts, shared: Option<Shared>) -> Result<MoeLayer> {
        let (e, up_rows) = (cfg.experts, cfg.up_rows());
        if cfg.router.zero > 0 {
            return err("FP8 experts beside experts that are the identity: their sum is a block layout's (`identity_sum`)");
        }
        if !cfg.act.gated() || !cfg.hidden.is_multiple_of(8) {
            return err("FP8 experts: a gated activation, a width divisible by 8");
        }
        // (a stack of this GPU's slices of each expert's rows: the whole experts' shapes, src/dynamic/tp.rs; the expert cache's places: an expert's rows)
        let whole = |m: &crate::f8::F8Mat| match m.place {
            Some(p) => e * p.rows,
            None if m.tp_rows > 0 => e * m.tp_rows,
            None => m.n,
        };
        if f8.up.places() != f8.down.places() {
            return err(format!("FP8 experts in {} places of the first matrices and {} of the second", f8.up.places(), f8.down.places()));
        }
        if f8.experts != e || (whole(&f8.up), f8.up.k, whole(&f8.down), f8.down.k) != (e * up_rows, cfg.hidden, e * cfg.hidden, cfg.inter) {
            return err(format!(
                "FP8 experts of {} x {} and {} x {}, where the layer's {e} take {} x {} and {} x {}",
                whole(&f8.up),
                f8.up.k,
                whole(&f8.down),
                f8.down.k,
                e * up_rows,
                cfg.hidden,
                e * cfg.hidden,
                cfg.inter
            ));
        }
        let w = MoeWeights {
            router,
            bias,
            escale: None,
            up: ExpertStack::shape_only(e, up_rows, cfg.hidden),
            down: Down::Block(ExpertStack::shape_only(e, cfg.hidden, cfg.inter)),
        };
        let mut l = MoeLayer::new(cfg, w, shared)?;
        l.f8 = Some(f8);
        Ok(l)
    }

    /// The layer with its routed experts in the hummingbird format (`hb`): the router and its selection bias and per-expert scale where there are any, the shared expert, as `new`'s; the stacks are shapes alone. The experts must be the
    /// config's (their number, the width they work in, the intermediate size, a gate where the activation has one). The layer's forwards (`experts_products` and `experts_sum`, `forward_normed`, `forward_weighed`) run `HbgKern`'s products in
    /// place of the library's: the router, the activation and the sum of each family as they are, R once a token before the first product, R^T once a token after the weighted sum (once a pair for Muse Spark, whose sum is not linear).
    pub fn new_hb(cfg: MoeCfg, router: Buf, bias: Option<Buf>, escale: Option<Buf>, hb: HbgExperts, shared: Option<Shared>) -> Result<MoeLayer> {
        if cfg.router.zero > 0 {
            return err("hummingbird experts beside experts that are the identity: their sum is a block layout's (`identity_sum`)");
        }
        hb.shape.check(&cfg)?;
        let (e, up_rows) = (cfg.experts, cfg.up_rows());
        let w = MoeWeights {
            router,
            bias,
            escale,
            up: ExpertStack::shape_only(e, up_rows, cfg.hidden),
            down: Down::Block(ExpertStack::shape_only(e, cfg.hidden, cfg.inter)),
        };
        let mut l = MoeLayer::new(cfg, w, shared)?;
        l.hb = Some(hb);
        Ok(l)
    }

    /// The hummingbird layer with its experts in the expert cache's places (`HbgExperts::pooled`; the store holds the layer's groups as `cache.layers`): each call reads the router's choices on the host to place them (`hb_cached`),
    /// so a step with it is not captured in a graph.
    pub fn with_hb_cache(mut self, cache: HbCache) -> Result<MoeLayer> {
        if self.hb.is_none() {
            return err("an expert cache of hummingbird experts for a layer whose experts are not hummingbird's");
        }
        if cache.group_of.len() != self.cfg.experts || cache.local_of.len() != self.cfg.experts {
            return err(format!(
                "an expert cache's tables of {} and {} experts, for a layer of {}",
                cache.group_of.len(),
                cache.local_of.len(),
                self.cfg.experts
            ));
        }
        self.hb_cache = Some(cache);
        Ok(self)
    }

    /// The layer with its experts in the expert cache (R12, #232): its stacks are places (`ExpertStack::pooled`) the store copies the experts the router asks for into, every expert being in the computer's memory (or on
    /// the disk); each call reads the router's choices on the host, so a step with it is not captured in a graph. The families' forwards (`experts_via`, `forward_weighed`, `forward_normed`) run their products over the places.
    pub fn with_cache(mut self, cache: ExpertCache) -> Result<MoeLayer> {
        // (FP8 experts: their matrices the places, `F8Places::places`)
        let slots = self.f8.as_ref().map_or(self.w.up.slots, |f| f.up.places());
        // (the store places the router's choices: an identity expert is none of its experts)
        if self.cfg.router.zero > 0 {
            return err(format!("an expert cache for a layer with {} experts that are the identity, which the store does not place", self.cfg.router.zero));
        }
        if self.hb.is_some() || slots >= self.cfg.experts || slots == 0 {
            return err(format!(
                "an expert cache for a layer whose experts are not in places of its own ({slots} places for {} experts{})",
                self.cfg.experts,
                if self.f8.is_some() { ", FP8 as released" } else { "" }
            ));
        }
        self.cache = Some(cache);
        Ok(self)
    }

    /// The expert cache's store the layer's experts are in (none: all on the GPU).
    pub fn store(&self) -> Option<&std::rc::Rc<crate::offload::ExpertStore>> {
        self.cache.as_ref().map(|c| &c.store).or(self.hb_cache.as_ref().map(|c| &c.store))
    }

    /// Whether a call reads the router's choices on the host (the experts in the expert cache, or whole over a group's GPUs): no graph captures it.
    pub fn reads_host(&self) -> bool {
        self.wide.is_some() || self.hb_cache.is_some() || self.cache.as_ref().is_some_and(|c| !c.store.device_on(c.layer))
    }

    /// The layer's places in the expert cache where they can be made another number (`resize_places`, #247): a block layout's places (`ExpertStack::pooled`,
    /// with its second matrices' in a row layout or a block layout) or a tiered pack's (`ExpertStack::placed`), planned on the host. None: every expert on the
    /// GPU, or places this does not make again: FP8 experts as released, a hummingbird layer's groups, a slice of each expert across GPUs, a layer whose calls
    /// are planned on the GPU (its table and its copies name the places, and a captured step reads them).
    pub fn cache_places(&self) -> Option<Places> {
        let c = self.cache.as_ref()?;
        if self.f8.is_some() || self.hb.is_some() || self.hb_cache.is_some() || self.w.up.tp_rows > 0 || c.store.device_on(c.layer) {
            return None;
        }
        let now = self.w.up.slots;
        let bytes = ((self.w.up.bytes + self.w.down.bytes()) / now.max(1)) as u64;
        Some(Places { now, loaded: c.places, least: self.cfg.router.top_k.clamp(1, c.places.max(1)), bytes })
    }

    /// The layer's places in the expert cache made again for `slots` experts (#247: fewer while another program wants the GPU's memory, as many as it was
    /// loaded with once that is free), at least one and fewer than its experts: the new places made first, so that a GPU without the memory for them leaves
    /// the layer as it was; the store's copies into the old places waited for and its cache started empty in the new (`ExpertStore::resize_places`); the old
    /// let go. The experts the places no longer hold are copied in from the computer's memory as calls ask for them, the products over the places the same,
    /// so that what the layer computes is what it was. Asked between steps, with nothing queued on the engine's stream that reads the places.
    pub fn resize_places(&mut self, slots: usize) -> Result<()> {
        let Some(p) = self.cache_places() else {
            return err("this layer's experts are not in places of the expert cache that are made another number");
        };
        let slots = slots.clamp(1, self.cfg.experts.saturating_sub(1).max(1));
        if slots == p.now {
            return Ok(());
        }
        let up = self.w.up.places_remade(slots)?;
        let down = match &self.w.down {
            Down::Block(d) => Down::Block(d.places_remade(slots)?),
            Down::Rows(r) => Down::Rows(crate::moe_rows::RowStack::pooled(r.tag, r.experts, slots, r.rows, r.cols)?),
        };
        // (the packs' places in the order the store took them: `tiering::cached_stacks`, or a tiered pack's three, `tiering::cached_tiered`)
        let dev: Vec<[u64; 2]> = match &down {
            Down::Block(d) if up.placed > 0 => {
                let entries = |s: &ExpertStack| match s.pack.words {
                    Words::Tiered { block_base, .. } => block_base,
                    Words::Twelve { .. } => 0,
                };
                vec![up.buffers(), d.buffers(), [entries(&up), entries(d)]]
            }
            d => vec![up.buffers(), d.places().0],
        };
        let c = self.cache.as_ref().expect("a layer with places has a cache");
        c.store.resize_places(c.layer, slots, &dev)?;
        (self.w.up, self.w.down) = (up, down);
        Ok(())
    }

    /// The call of the expert cache for `t` tokens whose choices the router made (`ids`, `wts` of the scratch; `z` the experts' input as the host reads it): the store reads the choices, copies the misses into places (in waves
    /// where a call has more experts than places) or keeps them for the host where it has a half, `products` runs the products over the places of a wave (`way`, the waves), and `experts_sum` adds the host's sums.
    ///
    /// # Safety
    /// As `route`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn cached(&self, sc: &MoeScratch, s: Stream, z: u64, t: usize, y: u64, products: &mut dyn FnMut(usize) -> Result<()>) -> Result<()> {
        let c = self.cache.as_ref().ok_or_else(|| crate::ffi::Error("no expert cache".into()))?;
        let at = crate::offload::At { ordinal: c.ordinal, stream: s };
        self.via_store(&c.store, c.layer, at, sc, z, t, y, &mut || Ok(()), products)
    }

    /// A call of `t` tokens through layer `layer` of the expert cache `store` (the router's choices `ids` and `wts` of the scratch, `z` the experts' input [t, hidden]): where the store plans the layer on
    /// the GPU (src/devplan.rs; a decode's call), the plan, the misses' copies into places, `early`, the products over the places (`products`, one wave), the promotions' copies behind them, the wait for
    /// the host's pairs and the experts' sum with the host's sums, all queued on the stream with no host in them (a graph holds them); else the store plans the call on the host
    /// (`ExpertStore::run_early_at`, `early` queued while it reads the choices).
    ///
    /// # Safety
    /// As `route`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn via_store(
        &self,
        store: &crate::offload::ExpertStore,
        layer: usize,
        at: crate::offload::At,
        sc: &MoeScratch,
        z: u64,
        t: usize,
        y: u64,
        early: &mut dyn FnMut() -> Result<()>,
        products: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        let (s, k, width) = (at.stream, self.cfg.router.top_k, self.cfg.hidden);
        // (a block layout's second product keeps each pair's weighted row in the scratch's workspace: the host's pairs' rows go there too, and the sum adds every pair, `rows_sum`)
        let rows = if self.sums_rows() { sc.ws.ptr } else { 0 };
        let call = crate::offload::Call { ids: sc.ids.ptr, wts: sc.wts.ptr, z, way: sc.way.ptr, part: sc.cpu.ptr, rows, tokens: t, pairs: t * k };
        #[cfg(feature = "dev")]
        if PAIRS.lock().map_err(|_| crate::ffi::Error("the pairs' lock".into()))?.is_some()
            && !store.device_on(layer)
            && store.offload().mode != crate::offload::Mode::Copy
        {
            self.pair_check(store, layer, at, sc, &call, y, early, products)?;
        }
        #[cfg(feature = "dev")]
        if JOINS.lock().map_err(|_| crate::ffi::Error("the joins' lock".into()))?.is_some()
            && !store.device_on(layer)
            && store.offload().mode != crate::offload::Mode::Copy
        {
            return self.join_check(store, layer, at, sc, &call, y, early, products);
        }
        if let Some(d) = store.device_args(layer, t, call.pairs) {
            if sc.cpu.bytes < t * width * 4 || sc.way.bytes < call.pairs * 8 {
                return err(format!("{t} tokens of {width} values: the scratch has no room for the host's sums and the pairs' places"));
            }
            let kk = &sc.k;
            launch!(kk.xp_plan, [1, 1, 1], [256, 1, 1], s; call.ids, call.wts, z, t as i32, k as i32, width as i32, d.place_of, d.expert_of, d.last, d.hostlast, d.refb, d.meta, d.params, d.experts as i32, d.slots as i32, sc.way.ptr, d.fills, d.promos, d.mail, d.seq, d.layer as i32, d.max_pairs as i32, (rows != 0) as i32)?;
            launch!(kk.xp_fill, [16, d.slots as u32, 1], [256, 1, 1], s; d.fills, d.meta, 8i32, d.reg, d.nreg as i32)?;
            early()?;
            crate::dev::memset_async(y, 0, t * width * 2, s)?;
            products(1)?;
            launch!(kk.xp_fill, [16, d.slots as u32, 1], [256, 1, 1], s; d.promos, d.meta, 9i32, d.reg, d.nreg as i32)?;
            launch!(kk.xp_wait, [1, 1, 1], [32, 1, 1], s; d.meta, d.ans, crate::devplan::XP_LIMIT)?;
            if rows != 0 {
                // (a block layout's sum of each pair's own row: the host's pairs' rows beside the GPU's in the workspace, each named by its expert in the way, then every pair's row added in the
                // order of its choices, rounded once, as the store's host path joins them (src/offload.rs `send_host`))
                launch!(kk.xp_rows, [(width as u32).div_ceil(256).min(16), call.pairs as u32, 1], [256, 1, 1], s; d.meta, d.mail, d.sums, rows, sc.way.ptr, call.ids, width as i32)?;
                return self.rows_sum(sc, s, t, y, sc.way.ptr);
            }
            let n = t * width;
            launch!(kk.xp_take, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; d.meta, d.sums, sc.cpu.ptr, n as i64)?;
            return self.experts_sum(sc, s, t, y, sc.way.ptr, sc.cpu.ptr);
        }
        store.run_early_at(layer, at, &call, early, &mut |stage, wave, waves, hy| match stage {
            crate::offload::Stage::Products if hy.gpu => products(waves),
            // (every pair the host's: the sum is its sums alone)
            crate::offload::Stage::Products => crate::dev::memset_async(y, 0, t * width * 2, s),
            // (a call in waves: the store asks for the sum after each, and only the last one's has every pair's part written (a row layout's sum reads them
            // all; a block layout's products sum the waves so far themselves): the earlier sums, which the last one's would overwrite, are not made)
            crate::offload::Stage::Sum if wave + 1 < waves => Ok(()),
            crate::offload::Stage::Sum if hy.rows => self.rows_sum(sc, s, t, y, hy.ids),
            crate::offload::Stage::Sum => self.experts_sum(sc, s, t, y, hy.ids, hy.extra),
        })
    }

    /// (development, `moe::PAIRS`) Each pair of the call computed by the host and by the GPU from the same rows of z, the same expert and weight: for each of the k choices
    /// of a token, the call with that choice alone (the others none), once in copy mode (every pair on the GPU) and once in cpu mode with the layer's places emptied (every
    /// pair the host's), y read back after each and compared in bf16's last places; then the call's choices back and the store's mode as it was.
    ///
    /// # Safety
    /// As `via_store`.
    #[cfg(feature = "dev")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pair_check(
        &self,
        store: &crate::offload::ExpertStore,
        layer: usize,
        at: crate::offload::At,
        sc: &MoeScratch,
        call: &crate::offload::Call,
        y: u64,
        early: &mut dyn FnMut() -> Result<()>,
        products: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        use crate::offload::{Mode, Offload, Stage};
        let (s, k, w, t) = (at.stream, self.cfg.router.top_k, self.cfg.hidden, call.tokens);
        let was: Offload = store.offload();
        crate::dev::sync_stream(s)?;
        let mut ids = vec![0i64; t * k];
        crate::dev::read_dev(sc.ids.ptr, &mut ids)?;
        let mut run = |mode: Mode| -> Result<Vec<u16>> {
            store.set_offload(Offload { mode, ..was });
            if mode == Mode::Cpu {
                store.empty_places(layer)?;
            }
            store.run_early_at(layer, at, call, early, &mut |stage, _, waves, hy| match stage {
                Stage::Products if hy.gpu => products(waves),
                Stage::Products => crate::dev::memset_async(y, 0, t * w * 2, s),
                Stage::Sum if hy.rows => self.rows_sum(sc, s, t, y, hy.ids),
                Stage::Sum => self.experts_sum(sc, s, t, y, hy.ids, hy.extra),
            })?;
            crate::dev::sync_stream(s)?;
            let mut out = vec![0u16; t * w];
            crate::dev::read_dev(y, &mut out)?;
            Ok(out)
        };
        // (a bf16's place among all of them in order: the difference of two is the last places between them)
        let ord = |b: u16| if b & 0x8000 != 0 { -((b & 0x7fff) as i32) } else { b as i32 };
        for j in 0..k {
            let one: Vec<i64> = ids.iter().enumerate().map(|(i, &e)| if i % k == j { e } else { -1 }).collect();
            sc.ids.write(0, &one)?;
            let (g, h) = (run(Mode::Copy)?, run(Mode::Cpu)?);
            let mut st = PAIRS.lock().map_err(|_| crate::ffi::Error("the pairs' lock".into()))?;
            let Some(all) = st.as_mut() else { break };
            let row = all.entry(layer).or_default();
            let call_no = row.calls;
            for (tk, (gr, hr)) in g.chunks(w).zip(h.chunks(w)).enumerate() {
                if one[tk * k + j] < 0 {
                    continue;
                }
                row.pairs += 1;
                let big = gr.iter().map(|&b| f32::from_bits((b as u32) << 16).abs()).fold(0f32, f32::max).max(1e-30);
                let most = gr.iter().zip(hr).map(|(&a, &b)| (ord(a) - ord(b)).unsigned_abs()).max().unwrap_or(0);
                if most > 16 {
                    row.far += 1;
                    if row.first.is_none() {
                        row.first = Some((call_no, tk, j, one[tk * k + j], most));
                    }
                }
                for (&a, &b) in gr.iter().zip(hr) {
                    let u = (ord(a) - ord(b)).unsigned_abs();
                    row.values += 1;
                    row.most = row.most.max(u);
                    row.over[0] += (u > 1) as usize;
                    row.over[1] += (u > 4) as usize;
                    row.over[2] += (u > 16) as usize;
                    let d = (f32::from_bits((a as u32) << 16) - f32::from_bits((b as u32) << 16)).abs() / big;
                    row.worst = row.worst.max(d as f64);
                }
            }
        }
        if let Some(row) = PAIRS.lock().map_err(|_| crate::ffi::Error("the pairs' lock".into()))?.as_mut().and_then(|a| a.get_mut(&layer)) {
            row.calls += 1;
        }
        sc.ids.write(0, &ids)?;
        store.set_offload(was);
        Ok(())
    }

    /// (development, `moe::JOINS`) The call as the store runs it (its mode, the places as they are) against the same call in copy mode (every pair on the GPU,
    /// each token's pairs added in the order of its choices and rounded once) from the same inputs: each token's routed sum in bf16's last places of the result.
    /// What made a value: the GPU's own sum of its pairs (y before the sum stage), the host's share (its sums by token, `MoeScratch::cpu`, or its pairs' rows
    /// where the sum adds each pair's own: `offload::Hybrid::rows`), each pair's weighted row (the second product's, and the host's beside them, in
    /// `MoeScratch::ws`), and each host pair's row against the GPU's. Then the layer's places (the experts it held after the call, copied in again), y and the
    /// mode as the store's run left them: the run goes on from the call as the store made it.
    ///
    /// # Safety
    /// As `via_store`.
    #[cfg(feature = "dev")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn join_check(
        &self,
        store: &crate::offload::ExpertStore,
        layer: usize,
        at: crate::offload::At,
        sc: &MoeScratch,
        call: &crate::offload::Call,
        y: u64,
        early: &mut dyn FnMut() -> Result<()>,
        products: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        use crate::offload::{Mode, Offload, Stage};
        let (s, k, w, t, p, e) = (at.stream, self.cfg.router.top_k, self.cfg.hidden, call.tokens, call.pairs, self.cfg.experts);
        let block = matches!(self.w.down, Down::Block(_)) && self.f8.is_none() && self.hb.is_none();
        let was: Offload = store.offload();
        let mut ids = vec![0i64; p];
        crate::dev::sync_stream(s)?;
        crate::dev::read_dev(call.ids, &mut ids)?;
        // (one run of the call: y after it, each pair's weighted row in the workspace, y before the sum stage, the host's sums by token, and whether the sum added
        // each pair's own row, the host's beside the GPU's: `offload::Hybrid::rows`)
        let mut run = |grab: bool| -> Result<(Vec<u16>, Vec<f32>, Vec<u16>, Vec<f32>, bool)> {
            let (mut before, mut joined) = (Vec::new(), false);
            store.run_early_at(layer, at, call, early, &mut |stage, _, waves, hy| match stage {
                Stage::Products if hy.gpu => products(waves),
                Stage::Products => crate::dev::memset_async(y, 0, t * w * 2, s),
                Stage::Sum => {
                    if grab {
                        crate::dev::sync_stream(s)?;
                        before = vec![0u16; t * w];
                        crate::dev::read_dev(y, &mut before)?;
                    }
                    joined |= hy.rows;
                    if hy.rows {
                        self.rows_sum(sc, s, t, y, hy.ids)
                    } else {
                        self.experts_sum(sc, s, t, y, hy.ids, hy.extra)
                    }
                }
            })?;
            crate::dev::sync_stream(s)?;
            // (the rows and the sums where the scratch holds them: a block layout's weighted rows, the host's sums of a call of CPU_TOKENS tokens at most)
            let block = block && sc.ws.bytes >= p * w * 4;
            let (mut out, mut rows, mut host) = (vec![0u16; t * w], vec![0f32; if block { p * w } else { 0 }], vec![0f32; t * w]);
            crate::dev::read_dev(y, &mut out)?;
            if block {
                crate::dev::read_dev(sc.ws.ptr, &mut rows)?;
            }
            if sc.cpu.bytes >= t * w * 4 {
                crate::dev::read_dev(sc.cpu.ptr, &mut host)?;
            }
            Ok((out, rows, before, host, joined))
        };
        let (got, rows, before, host, joined) = run(true)?;
        let mine = store.host_pairs(layer);
        let places = store.resident_places(layer, s)?;
        store.set_offload(Offload { mode: Mode::Copy, ..was });
        let copied = run(false);
        store.set_offload(was);
        let (want, rows_copy, _, _, _) = copied?;
        // (back as the store's run left the call: its places' experts, y)
        store.empty_places(layer)?;
        let held: Vec<u16> = places.iter().enumerate().filter(|(_, &pl)| pl >= 0).map(|(x, _)| x as u16).collect();
        store.hint(layer, &held)?;
        crate::dev::copy_h2d_async(y, got.as_ptr() as *const std::ffi::c_void, t * w * 2, s)?;
        crate::dev::sync_stream(s)?;
        // the two compared, value for value, in the result's last places
        let ord = |b: u16| if b & 0x8000 != 0 { -((b & 0x7fff) as i32) } else { b as i32 };
        let ord32 = |v: f32| if v.to_bits() & 0x8000_0000 != 0 { -((v.to_bits() & 0x7fff_ffff) as i64) } else { v.to_bits() as i64 };
        let f = |b: u16| f32::from_bits((b as u32) << 16);
        let bf = |v: f32| ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
        let valid = |j: usize| ids[j] >= 0 && (ids[j] as usize) < e;
        let mut guard = JOINS.lock().map_err(|_| crate::ffi::Error("the joins' lock".into()))?;
        let Some(all) = guard.as_mut() else { return Ok(()) };
        let d = all.entry(layer).or_default();
        let call_no = d.calls;
        d.calls += 1;
        let gpu_pairs = (0..p).filter(|&j| valid(j) && !mine.contains(&j)).count();
        d.hosted += !mine.is_empty() as usize;
        d.mixed += (!mine.is_empty() && gpu_pairs > 0) as usize;
        d.differ += (got != want) as usize;
        // (each host pair's weighted row against the GPU's from the same inputs, where the sum added it as its own: in fp32's last places)
        if joined && !rows.is_empty() && !rows_copy.is_empty() {
            for &j in &mine {
                let most = (0..w).map(|c| (ord32(rows[j * w + c]) - ord32(rows_copy[j * w + c])).unsigned_abs()).max().unwrap_or(0);
                d.pairs = (d.pairs.0 + 1, d.pairs.1.max(most.min(u32::MAX as u64) as u32));
            }
        }
        for r in 0..t {
            let hosted: Vec<usize> = mine.iter().copied().filter(|&j| j / k == r).collect();
            d.rows += 1;
            d.host_rows += !hosted.is_empty() as usize;
            let big = (0..w).map(|c| f(want[r * w + c]).abs()).fold(0f32, f32::max).max(1e-30);
            for c in 0..w {
                let (a, b) = (want[r * w + c], got[r * w + c]);
                let u = (ord(a) - ord(b)).unsigned_abs();
                d.values += 1;
                d.apart += (a != b) as usize;
                d.most = d.most.max(u);
                d.over[0] += (u > 1) as usize;
                d.over[1] += (u > 4) as usize;
                d.over[2] += (u > 16) as usize;
                d.worst = d.worst.max(((f(a) - f(b)).abs() / big) as f64);
                if hosted.is_empty() || rows.is_empty() || rows_copy.is_empty() || before.len() != t * w {
                    continue;
                }
                // (the GPU's own sum unrounded: its pairs' weighted rows added in the order of the token's choices, as the product's sum adds them; the host's share: its sums by
                // token, or its pairs' rows where the sum added each pair's own)
                let mut gp32 = 0f32;
                for j in (r * k..r * k + k).filter(|&j| valid(j) && !hosted.contains(&j)) {
                    gp32 += rows[j * w + c];
                }
                let share = if joined { hosted.iter().fold(0f32, |acc, &j| acc + rows[j * w + c]) } else { host[r * w + c] };
                // (the join as the engine makes it: every pair's row added in the order of the token's choices and rounded once (`Hybrid::rows`); else the GPU's own sum,
                // rounded, and the host's sums by token, added and rounded again)
                let mut each = 0f32;
                for j in (r * k..r * k + k).filter(|&j| valid(j)) {
                    each += rows[j * w + c];
                }
                let model = if joined { bf(each) } else { bf(f(before[r * w + c]) + share) };
                d.model.1 += 1;
                d.model.0 += (model == b) as usize;
                if u > 1 && d.first.is_none() {
                    let mut all32 = 0f32;
                    for j in (r * k..r * k + k).filter(|&j| valid(j)) {
                        all32 += rows_copy[j * w + c];
                    }
                    d.first = Some(format!(
                        "call {call_no}, token {r} ({} of its {k} pairs the host's), column {c}: copy mode {:e}, as run {:e}: {u} last places apart; the GPU's own sum {:e} (rounded {:e}), the host's share {:e}; one rounding of the two {:e}; the run's pairs added in their order unrounded {:e}, copy mode's {:e}; the join {}",
                        hosted.len(),
                        f(a),
                        f(b),
                        gp32,
                        f(before[r * w + c]),
                        share,
                        f(bf(gp32 + share)),
                        each,
                        all32,
                        if joined { "of every pair's own row" } else { "of the host's sums by token with the GPU's rounded sum" }
                    ));
                }
            }
        }
        Ok(())
    }

    /// `cached` for FP8 experts in places (`F8Places`, copied only): in calls of at most `f8::MOE_TOKENS` tokens whose pairs are no more than the places (each call's experts in one wave, every row of the sum the call's
    /// own), the places' heads made their own (`MoeKern::f8_rebase`) after the store's copies, then the products and the weighted sum as `experts_products` runs them, over the places.
    ///
    /// # Safety
    /// As `route`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn f8_cached(&self, lib: &Lib, sc: &MoeScratch, s: Stream, f: &crate::f8::F8Experts, x: u64, t: usize, y: u64) -> Result<()> {
        let cache = self.cache.as_ref().ok_or_else(|| crate::ffi::Error("no expert cache".into()))?;
        let (c, e, k) = (&self.cfg, self.cfg.experts, self.cfg.router.top_k);
        let tn_max = (f.up.places() / k).clamp(1, crate::f8::MOE_TOKENS);
        for t0 in (0..t).step_by(tn_max) {
            let tn = (t - t0).min(tn_max);
            let (ids, wts, xs, ys) =
                (sc.ids.ptr + (t0 * k * 8) as u64, sc.wts.ptr + (t0 * k * 4) as u64, x + (t0 * c.hidden * 2) as u64, y + (t0 * c.hidden * 2) as u64);
            let pairs = tn * k;
            let call = crate::offload::Call { ids, wts, z: xs, way: sc.way.ptr, part: sc.cpu.ptr, rows: 0, tokens: tn, pairs };
            let at = crate::offload::At { ordinal: cache.ordinal, stream: s };
            cache.store.run_at(cache.layer, at, &call, &mut |stage, _, waves, hy| {
                if stage == crate::offload::Stage::Sum {
                    return if hy.ids != 0 || hy.extra != 0 {
                        err("FP8 experts in the cache: a pair not on the GPU (they are copied, never computed on the host)")
                    } else {
                        Ok(())
                    };
                }
                if waves > 1 || !hy.gpu {
                    return err("FP8 experts in the cache: every pair of a call on the GPU in one wave");
                }
                for m in [&f.up, &f.down] {
                    if let Some((heads, n, per, vmax)) = m.place_heads() {
                        sc.k.f8_rebase(s, heads, n, per, vmax)?;
                    }
                }
                lib.moe_way(sc.way.ptr, pairs as i64, e as i64, sc.plan.ptr, s)?;
                f.up.moe(lib, e, xs, sc.plan.ptr, tn, k, true, sc.a.ptr, sc.ws.ptr, sc.ws.bytes, sc.done.ptr, s)?;
                sc.k.act_of(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, e, pairs, c.inter, &c.act)?;
                f.down.moe(lib, e, sc.h.ptr, sc.plan.ptr, tn, k, false, sc.a.ptr, sc.ws.ptr, sc.ws.bytes, sc.done.ptr, s)?;
                sc.k.wsum(s, sc.a.ptr, sc.plan.ptr, sc.inv.ptr, sc.way.ptr, wts, ys, tn, k, e, c.hidden)
            })?;
        }
        Ok(())
    }

    /// The routed experts' two stacks as the GPU holds them, decoded on the host (`ExpertStack::held_words`): the first products' rows [experts rows,
    /// hidden] and the second's [experts hidden, inter]. None where either is in a form with no view (another format's experts, a second product in
    /// rows of its own); an error where either is a lossy level's block codes.
    pub fn held_experts(&self) -> Result<Option<(Vec<u16>, Vec<u16>)>> {
        if self.f8.is_some() || self.hb.is_some() {
            return Ok(None);
        }
        let Down::Block(d) = &self.w.down else { return Ok(None) };
        Ok(match (self.w.up.held_words()?, d.held_words()?) {
            (Some(up), Some(down)) => Some((up, down)),
            _ => None,
        })
    }

    /// Device bytes of the layer's weights.
    pub fn weights_bytes(&self) -> usize {
        self.w.router.bytes
            + self.w.bias.as_ref().map_or(0, |b| b.bytes)
            + self.w.escale.as_ref().map_or(0, |b| b.bytes)
            + self.w.up.bytes
            + self.w.down.bytes()
            + self.shared.as_ref().map_or(0, |s| s.up.bytes + s.down.bytes + s.gate.as_ref().map_or(0, |g| g.bytes))
            + self.f8.as_ref().map_or(0, |f| f.up.bytes + f.down.bytes)
            + self.hb.as_ref().map_or(0, HbgExperts::bytes)
            + self.hb_cache.as_ref().map_or(0, HbCache::bytes)
            + self.shared8.as_ref().map_or(0, |(u, d)| u.bytes + d.bytes)
    }

    /// Whether the activation of the experts' first product is a kernel's, into a buffer of its own (`MoeScratch::h`); else it is the product's (fused) or in place (relu squared).
    fn separate_h(&self) -> bool {
        self.cfg.act.gated() && (self.cfg.fused() == 0 || self.hb.is_some())
    }

    /// The scratch buffer that holds the experts' intermediate rows [pairs, inter] after `experts`, in the plan's order.
    pub fn rows<'a>(&self, sc: &'a MoeScratch) -> &'a Buf {
        if self.separate_h() {
            &sc.h
        } else {
            &sc.a
        }
    }

    fn check_tokens(&self, sc: &MoeScratch, t: usize) -> Result<()> {
        if t > sc.max_tokens {
            return err(format!("{t} tokens, where the scratch is made for {}", sc.max_tokens));
        }
        Ok(())
    }

    /// What the layer asks of a scratch (`MoeScratch::new` sizes one for its layers' shapes).
    pub fn shape(&self) -> Shape {
        Shape {
            cfg: self.cfg,
            twelve: self.w.up.pack.is_twelve(),
            shared: self.shared.as_ref().map(|x| (x.inter, x.up.pack.cols as usize, x.down.whole_rows())),
            expert_rows: self.w.up.rows,
            sparse: matches!(self.w.down, Down::Rows(_)),
            slice: if self.w.up.tp_rows > 0 {
                self.w.up.tp_rows / self.w.up.rows
            } else {
                self.shared.as_ref().filter(|x| x.up.tp_rows > 0).map_or(1, |x| x.up.tp_rows / x.up.pack.rows as usize)
            },
            hb: self.hb.as_ref().map_or(0, |h| h.shape.width),
            f8: self.f8.is_some(),
            out_norm: self.out_norm,
        }
    }

    /// What tells two layers' scratches apart: the layer's shape, and whether it has an FP8 shared expert and a cache (each asks for room of its own). An
    /// engine makes its one scratch for a layer of each (`first_of_each`).
    pub fn scratch_key(&self) -> (Shape, bool, bool) {
        (self.shape(), self.shared8.is_some(), self.cache.is_some())
    }

    /// The scratch holds this layer's rows for `t` tokens: the first product's and the activation's (`pair_bytes`). A scratch made for a layer of another
    /// shape (one whose first product applies the activation has no rows for the activation's kernel) is refused here, where the kernels would write past it.
    fn check_room(&self, sc: &MoeScratch, t: usize) -> Result<()> {
        let (pairs, (a, h)) = (t * self.cfg.router.top_k, pair_bytes(&self.shape()));
        if sc.a.bytes < pairs * a || sc.h.bytes < pairs * h {
            return err(format!(
                "experts of {:?} on {t} tokens: their products' rows take {} and {} bytes of a scratch made for another layer's ({} and {})",
                self.cfg.act,
                pairs * a,
                pairs * h,
                sc.a.bytes,
                sc.h.bytes
            ));
        }
        Ok(())
    }

    /// The router: the experts and weights of `t` tokens from x [t, router_hidden] (rows `xs` elements apart) into the scratch's `ids` and `wts`.
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernels read and write; the stream is the one the layer's other calls are on.
    pub unsafe fn route(&self, sc: &MoeScratch, s: Stream, x: u64, xs: usize, t: usize) -> Result<()> {
        // (two routers whose scores add: their fp32 weights' logits side by side; a router of experts that are the identity, its fp32 weights' logits:
        // `route_f32`)
        if self.cfg.router.routers != 1 || self.cfg.router.zero > 0 {
            if xs != self.cfg.router_hidden {
                return err(format!("a router of fp32 weights over rows {xs} apart, where its product reads rows of {}", self.cfg.router_hidden));
            }
            return self.route_f32(sc, s, x, t);
        }
        route_with(&self.cfg, &self.w.router, self.w.bias.as_ref(), self.w.escale.as_ref(), sc, s, x, xs, t)
    }

    /// `route` of a layer whose router's weights are fp32 (`MoeWeights::router` then [routers experts, router_hidden] fp32, the routers one above the
    /// other; with experts that are the identity, [experts + zero, router_hidden]): each router's logits of x [t, router_hidden] (rows next to each other)
    /// in fp32 (kernels/muse.cu `muse_router`), a token's side by side, then the selection of them (two routers' sigmoid scores added,
    /// `Router::routers`; the routed and the identity experts' one softmax, `Router::zero`), the bias and the scale an expert where the layer has them.
    ///
    /// # Safety
    /// As `route`.
    pub unsafe fn route_f32(&self, sc: &MoeScratch, s: Stream, x: u64, t: usize) -> Result<()> {
        self.check_tokens(sc, t)?;
        let (c, routers) = (&self.cfg, self.cfg.router.routers.max(1));
        let scored = c.router.scored(c.experts);
        let all = routers * scored;
        if self.w.router.bytes < all * c.router_hidden * 4 || sc.logits.bytes < t * all * 4 {
            return err(format!(
                "{routers} routers of fp32 weights over {} values for {scored} experts: {} bytes of weights and room for {} bytes of logits",
                c.router_hidden, self.w.router.bytes, sc.logits.bytes
            ));
        }
        if t == 0 {
            return Ok(());
        }
        launch!(sc.k.router_f32, [t as u32, (all as u32).div_ceil(8), 1], [256, 1, 1], s; x, self.w.router.ptr, sc.logits.ptr, all as i32, c.router_hidden as i32, 1f32)?;
        let (bias, escale) = (self.w.bias.as_ref().map_or(0, |b| b.ptr), self.w.escale.as_ref().map_or(0, |b| b.ptr));
        sc.k.select(s, sc.logits.ptr, bias, escale, sc.ids.ptr, sc.wts.ptr, t, scored, c.router.top_k, &c.router)
    }

    /// The experts' sum of `t` tokens into y [t, hidden]: the pairs sorted by expert, the first product (with the activation where the library applies it), the activation, the second product with the weights.
    /// x [t, hidden] is the experts' input; `route` has made `ids` and `wts`.
    ///
    /// # Safety
    /// As `route`.
    pub unsafe fn experts(&self, lib: &Lib, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64) -> Result<()> {
        self.experts_via(lib, sc, s, x, t, y, None, 1)
    }

    /// `experts` for a layer whose stacks are `ExpertStack::pooled` (the expert cache's): the plan is made of `way` (int64 [t k] on the device) in place of the router's ids, each pair's place in the stacks, or -1 for a pair
    /// computed in another of the `calls` calls that share the layer's pairs between them (a prompt that chooses more experts than the stacks hold); the weighted sum is of every pair the router chose, so the last of
    /// the calls writes the layer's sum. Each pair's rows are the same whatever the order of the plan, and the kernels are the ones `experts` runs (the experts, tokens and choices they are asked for are the layer's).
    /// A second matrix in a row layout (`RowStack::pooled`) is read by the sparse product at the places of `way`, and the parts of the earlier calls' pairs stay in its scratch (`MoeScratch::part`) for the last call's sum.
    ///
    /// # Safety
    /// As `route`; `way` is a live device buffer of `t k` int64 whose ids are below the places the stacks have.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_via(&self, lib: &Lib, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64, way: Option<u64>, calls: usize) -> Result<()> {
        if self.hb_cache.is_some() && way.is_none() && calls <= 1 {
            return self.hb_cached(lib, sc, s, x, t, y, HbSum::Linear);
        }
        if self.cache.is_some() && way.is_none() && calls <= 1 {
            self.check_tokens(sc, t)?;
            if let Some(f) = &self.f8 {
                return self.f8_cached(lib, sc, s, f, x, t, y);
            }
            return self.cached(sc, s, x, t, y, &mut |waves| self.experts_products(lib, sc, s, x, t, y, Some(sc.way.ptr), waves));
        }
        if let Some(w) = &self.wide {
            if way.is_some() || calls > 1 {
                return err("experts spread whole over a group's GPUs in a call of the expert cache's places");
            }
            // (this GPU's pairs, the other GPUs' rows of theirs beside them, and the sum of them all as one GPU's second product adds it)
            self.check_tokens(sc, t)?;
            let (width, k) = self.rows_shape(sc, t)?;
            let room = sc.wide.as_ref().ok_or_else(|| crate::ffi::Error("the scratch was made without room for a group's experts".into()))?;
            let call = crate::dynamic::wide::Call { t, k, width, ids: &sc.ids, way: &sc.way, rows: &sc.ws };
            w.run(room, s, &call, &mut || self.experts_products(lib, sc, s, x, t, y, Some(sc.way.ptr), 1))?;
            return self.rows_sum(sc, s, t, y, 0);
        }
        self.experts_products(lib, sc, s, x, t, y, way, calls)?;
        self.experts_sum(sc, s, t, y, 0, 0)?;
        // (experts that are the identity: the routed sum again with their weights times x in their places, `identity_sum`)
        if self.cfg.router.zero > 0 {
            if way.is_some() || calls > 1 {
                return err("experts that are the identity in a call of the expert cache's places: the store does not place them");
            }
            self.identity_sum(sc, s, x, t, y)?;
        }
        Ok(())
    }

    /// The sum of a layer whose router chooses experts that are the identity too (`Router::zero`), after `experts_products`: y [t, hidden] = each token's
    /// pairs added in the order of its choices, a routed expert's weighted row as the second product kept it in the workspace (`sums_rows`), an identity
    /// expert's (its id at or past `MoeCfg::experts`, which the products routed nowhere) its weight times x's row (the layer's input, [t, hidden]), all in
    /// fp32 and rounded once (kernels/moe.cu `moe_sum_host` given the weights and x): the release's sum of every chosen expert, written over the routed sum
    /// the product left in y.
    ///
    /// # Safety
    /// As `experts_via`; the workspace holds the rows of the call's routed pairs, the router's `ids` and `wts` are the call's.
    pub unsafe fn identity_sum(&self, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64) -> Result<()> {
        self.check_tokens(sc, t)?;
        let (o, k) = self.rows_shape(sc, t)?;
        if self.cfg.router.zero == 0 || o != self.cfg.router_hidden {
            return err(format!(
                "the sum of experts that are the identity: {} of them, the experts' width {o} the router's {}",
                self.cfg.router.zero, self.cfg.router_hidden
            ));
        }
        if t == 0 {
            return Ok(());
        }
        launch!(sc.k.sum_host, [((t * o / 4) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.ws.ptr, sc.ids.ptr, self.cfg.experts as i32, t as i64, k as i64, o as i64, 0u64, sc.wts.ptr, x, y)
    }

    /// A call computed in `waves` (calls that share a layer's pairs) keeps the sums of the earlier ones in the scratch's workspace, the weighted second product's rows, where a first product (activation `act`) whose K
    /// is split over blocks would write its parts: the first products of such a layer take a workspace of their own (`MoeScratch::up_ws`), and a scratch that has none refuses the call that would need it. (The sparse
    /// second product of a row layout keeps its parts in its own buffer.)
    fn waves_keep(&self, lib: &Lib, sc: &MoeScratch, t: usize, waves: usize, act: i64) -> Result<()> {
        let c = &self.cfg;
        if waves > 1
            && sc.ws1.is_none()
            && matches!(self.w.down, Down::Block(_))
            && lib.moe_workspace(
                self.w.up.pack.is_twelve(),
                c.experts as i64,
                self.w.up.rows as i64,
                c.hidden as i64,
                t as i64,
                c.router.top_k as i64,
                act,
                false,
            )? > 0
        {
            return err(format!(
                "{t} tokens of {} choices: the first product needs a workspace, which the sums of a layer's earlier calls are kept in",
                c.router.top_k
            ));
        }
        Ok(())
    }

    /// (a check's) The plan of the scratch's choices and the first product alone, as `experts_products` queues them: its rows in the scratch's `a`, no activation applied but a fused one.
    ///
    /// # Safety
    /// As `experts_via`.
    #[cfg(feature = "dev")]
    pub(crate) unsafe fn first_product(&self, lib: &Lib, sc: &MoeScratch, s: Stream, x: u64, t: usize) -> Result<()> {
        lib.moe_way(sc.ids.ptr, (t * self.cfg.router.top_k) as i64, self.cfg.experts as i64, sc.plan.ptr, s)?;
        match self.hopper(sc, t, None, 1, self.cfg.fused(), false)? {
            Some(call) => sc.hopper.up(s, &call, x),
            None => {
                let (c, k) = (&self.cfg, self.cfg.router.top_k);
                moe_tp(lib, &self.w.up, c.experts as i64, x, t as i64, k as i64, true, sc.plan.ptr, c.fused(), 0, 0, sc.a.ptr, t * k, sc, sc.up_ws(), s)
            }
        }
    }

    /// (a check's) The second product of a block layout and the tokens' sums into y [t, hidden], as `experts_products` queues them where no launch has them beside the first: of the plan and the activation's rows that the
    /// call before left in the scratch.
    ///
    /// # Safety
    /// As `experts_via`.
    #[cfg(feature = "dev")]
    pub(crate) unsafe fn second_product(&self, lib: &Lib, sc: &MoeScratch, s: Stream, t: usize, y: u64) -> Result<()> {
        let Down::Block(d) = &self.w.down else { return err("a second matrix by rows has no product with the sums in it") };
        let (e, k) = (self.cfg.experts as i64, self.cfg.router.top_k as i64);
        moe_tp(lib, d, e, self.rows(sc).ptr, t as i64, k, false, sc.plan.ptr, 0, sc.wts.ptr, sc.ids.ptr, y, t, sc, &sc.ws, s)
    }

    /// The call of `t` tokens where both its products are Hopper's own (`ExpertsHopper::choice`), the first with the activation `act` in it: a pass of many rows of a layer whose experts are all on this GPU, whole.
    /// Not where the pass is to give a row the bits it has alone (`MoeScratch::may_tile`: an embedding's), but where a check asks for these kernels.
    /// `own`: the second product leaves the pairs' own rows (`ExpertsHopper::own`: experts whose outputs are normed), not their weighted sums.
    fn hopper<'a>(&'a self, sc: &'a MoeScratch, t: usize, way: Option<u64>, calls: usize, act: i64, own: bool) -> Result<Option<experts_hopper::Call<'a>>> {
        use experts_hopper::{First, Second};
        let (c, k, whole) = (&self.cfg, self.cfg.router.top_k, |st: &ExpertStack| st.tp_rows == 0 && st.placed == 0);
        if way.is_some() || calls > 1 || self.cache.is_some() || self.hb.is_some() {
            return Ok(None);
        }
        // (the sum of its pairs' own rows, `pairs_sum`: experts that are the identity are not in it, and it takes the workspace's room)
        let sums = c.router.zero == 0 && c.hidden.is_multiple_of(4) && (own || sc.ws.bytes >= t * k * c.hidden * 4);
        let (up, down) = match (&self.f8, &self.w.down) {
            (Some(f), _) if sums => (First::Fp8(&f.up), Second::Fp8(&f.down)),
            (None, Down::Rows(d)) if whole(&self.w.up) && !own => (First::Block(&self.w.up.pack), Second::Rows(d)),
            (None, Down::Block(d)) if whole(&self.w.up) && whole(d) && sums => (First::Block(&self.w.up.pack), Second::Block(&d.pack)),
            _ => return Ok(None),
        };
        let shape = sc.hopper.choice(up, down, c.experts, act, t, sc.tile.get())?;
        Ok(shape.map(|shape| experts_hopper::Call { up, down, shape, t, k, plan: sc.plan.ptr, tiles: &sc.tiles, a: &sc.a }))
    }

    /// The call of `t` tokens where a round of replies takes its experts in one launch on Hopper (`experts_tile`): both products and the tokens' sums into y, or the first product alone where the second matrix is by rows.
    /// None: another way is the faster, or the pass is to give a row the bits it has alone (`MoeScratch::may_tile`).
    fn tile<'a>(&'a self, sc: &MoeScratch, x: u64, t: usize, y: u64) -> Result<Option<experts_tile::Call<'a>>> {
        let (c, k, whole) = (&self.cfg, self.cfg.router.top_k, |st: &ExpertStack| st.tp_rows == 0 && st.placed == 0);
        let down = match &self.w.down {
            Down::Block(d) if whole(d) && sc.ws.bytes >= t * k * c.hidden * 4 => Some(&d.pack),
            Down::Rows(_) => None,
            _ => return Ok(None),
        };
        let up = &self.w.up.pack;
        if !whole(&self.w.up) || sc.board.bytes < experts_core::board_ints(t, k, c.hidden) * 4 {
            return Ok(None);
        }
        let Some(layer) = experts_tile::layer(up, down, c.experts, c.inter, &c.act) else { return Ok(None) };
        if !experts_tile::choice(&layer, (t, k), sc.tile.get())? {
            return Ok(None);
        }
        let (ids, wts, plan, board, a, slots) = (sc.ids.ptr, sc.wts.ptr, sc.plan.ptr, sc.board.ptr, self.rows(sc).ptr, sc.ws.ptr);
        Ok(Some(experts_tile::Call { up, down, layer, act: c.act, t, k, x, ids, wts, plan, board, a, slots, y }))
    }

    /// Whether the experts of a pass of `t` rows take that launch on this GPU where its bits may be the row's (`MoeScratch::may_tile`), its room aside.
    #[cfg(feature = "dev")]
    pub(crate) fn tiled(&self, t: usize) -> Result<bool> {
        let (c, whole) = (&self.cfg, |st: &ExpertStack| st.tp_rows == 0 && st.placed == 0);
        let down = match &self.w.down {
            Down::Block(d) if whole(d) => Some(&d.pack),
            Down::Rows(_) => None,
            _ => return Ok(false),
        };
        let layer = experts_tile::layer(&self.w.up.pack, down, c.experts, c.inter, &c.act).filter(|_| whole(&self.w.up));
        layer.map_or(Ok(false), |l| experts_tile::choice(&l, (t, c.router.top_k), true))
    }

    /// The second product of a call on Hopper by a matrix that leaves each pair's weighted row (every layout but the one by rows), and their sum: `rows` the activation's, `wts` the pairs' weights by their places,
    /// y [t, hidden].
    ///
    /// # Safety
    /// As `experts_via`.
    unsafe fn hopper_sums(&self, sc: &MoeScratch, s: Stream, call: &experts_hopper::Call, rows: &Buf, wts: u64, y: u64) -> Result<()> {
        sc.hopper.down(s, call, rows, wts, &sc.ws)?;
        self.pairs_sum(sc, s, call.t, y, sc.ids.ptr)
    }

    /// `experts_via` up to the second product: the plan, the first product, the activation, and the second (a block layout's, which writes y, its weighted sum; a row layout's parts, which `experts_sum` adds up). A
    /// pair whose place in `way` is -1 is in no part of this call: the experts the host computes are, for the cache, pairs with no place.
    ///
    /// # Safety
    /// As `experts_via`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_products(&self, lib: &Lib, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64, way: Option<u64>, calls: usize) -> Result<()> {
        self.check_tokens(sc, t)?;
        if t == 0 {
            return Ok(());
        }
        let (c, e, k, tt) = (&self.cfg, self.cfg.experts as i64, self.cfg.router.top_k as i64, t as i64);
        let pairs = t * c.router.top_k;
        if experts_hopper::recording() {
            let (mut xs, mut ids, mut wts) = (vec![0u16; t * c.hidden], vec![0i64; pairs], vec![0f32; pairs]);
            crate::dev::sync_stream(s)?;
            crate::dev::read_dev(x, &mut xs)?;
            sc.ids.read(0, &mut ids)?;
            sc.wts.read(0, &mut wts)?;
            experts_hopper::keep(experts_hopper::Given { t, x: xs, ids, wts });
        }
        if let Some(hb) = &self.hb {
            // (the experts all on the GPU: no cache's places, no waves; the parts of every pair are `experts_sum`'s, as a row layout's; a layer in the expert cache is `hb_cached`, its products and sum one call)
            if way.is_some() || calls > 1 || self.hb_cache.is_some() {
                return err("hummingbird experts are all on the GPU: the expert cache's places and waves of pairs are not taken");
            }
            lib.moe_way(sc.ids.ptr, pairs as i64, e, sc.plan.ptr, s)?;
            self.hb_up(hb, sc, s, x, t, sc.ids.ptr)?;
            let rows = self.hb_act(sc, s, pairs)?;
            return self.hb_down(hb, sc, s, rows, t, sc.ids.ptr);
        }
        self.check_room(sc, t)?;
        let hopper = self.hopper(sc, t, way, calls, c.fused(), false)?;
        if let (Some(f), None) = (&self.f8, &hopper) {
            // (in parts of up to 64 tokens: the plan, the first product of each pair's token, the activation, the second product of each pair's own row into `a`, free after the activation, the weighted sum)
            let (kk, ee) = (c.router.top_k, c.experts);
            for t0 in (0..t).step_by(crate::f8::MOE_TOKENS) {
                let (tn, ids) = ((t - t0).min(crate::f8::MOE_TOKENS), way.unwrap_or(sc.ids.ptr) + (t0 * kk * 8) as u64);
                lib.moe_way(ids, (tn * kk) as i64, e, sc.plan.ptr, s)?;
                f.up.moe(lib, ee, x + (t0 * c.hidden * 2) as u64, sc.plan.ptr, tn, kk, true, sc.a.ptr, sc.ws.ptr, sc.ws.bytes, sc.done.ptr, s)?;
                sc.k.act_of(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, ee, tn * kk, c.inter, &c.act)?;
                f.down.moe(lib, ee, sc.h.ptr, sc.plan.ptr, tn, kk, false, sc.a.ptr, sc.ws.ptr, sc.ws.bytes, sc.done.ptr, s)?;
                sc.k.wsum(s, sc.a.ptr, sc.plan.ptr, sc.inv.ptr, ids, sc.wts.ptr + (t0 * kk * 4) as u64, y + (t0 * c.hidden * 2) as u64, tn, kk, ee, c.hidden)?;
            }
            return Ok(());
        }
        if let (None, None, true) = (&hopper, way, calls <= 1 && self.cache.is_none() && c.router.zero == 0) {
            if let Some(call) = self.tile(sc, x, t, y)? {
                sc.tiled.run(s, &call)?;
                return match &self.w.down {
                    Down::Block(_) => Ok(()),
                    Down::Rows(r) => sc.rk.down(s, c, r, call.a, sc.plan.ptr, sc.ids.ptr, sc.part.ptr, sc.part.bytes, t),
                };
            }
        }
        if let (None, None, true) = (&hopper, way, calls <= 1 && self.cache.is_none()) {
            if let Some(call) = self.one_launch(sc, x, t, y)? {
                return sc.core.run(s, &call);
            }
        }
        self.waves_keep(lib, sc, t, calls, c.fused())?;
        lib.moe_way(way.unwrap_or(sc.ids.ptr), pairs as i64, e, sc.plan.ptr, s)?;
        match &hopper {
            Some(call) => sc.hopper.up(s, call, x)?,
            None => moe_tp(lib, &self.w.up, e, x, tt, k, true, sc.plan.ptr, c.fused(), 0, 0, sc.a.ptr, pairs, sc, sc.up_ws(), s)?,
        }
        let rows = if c.fused() != 0 {
            sc.a.ptr
        } else if self.separate_h() {
            sc.k.act_of(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, e as usize, pairs, c.inter, &c.act)?;
            sc.h.ptr
        } else {
            sc.k.act_of(s, sc.a.ptr, sc.a.ptr, sc.plan.ptr, e as usize, pairs, c.inter, &c.act)?;
            sc.a.ptr
        };
        if let Some(call) = &hopper {
            let from = self.rows(sc);
            return match call.down {
                experts_hopper::Second::Rows(_) => sc.hopper.down(s, call, from, sc.wts.ptr, &sc.part),
                _ => self.hopper_sums(sc, s, call, from, sc.wts.ptr, y),
            };
        }
        match &self.w.down {
            // (the sum's pairs by their places where the store gives them in one call: a pair the host computes or leaves out, -1, is left out of it; over
            // several calls, the waves, by the router's choices: each call sums the rows of the earlier ones too)
            Down::Block(d) => moe_tp(
                lib,
                d,
                e,
                rows,
                tt,
                k,
                false,
                sc.plan.ptr,
                0,
                sc.wts.ptr,
                if calls > 1 { sc.ids.ptr } else { way.unwrap_or(sc.ids.ptr) },
                y,
                t,
                sc,
                &sc.ws,
                s,
            ),
            Down::Rows(_) if self.w.up.tp_rows > 0 => err("experts sliced across GPUs with a second matrix in a row layout"),
            Down::Rows(r) => sc.rk.down(s, c, r, rows, sc.plan.ptr, way.unwrap_or(sc.ids.ptr), sc.part.ptr, sc.part.bytes, t),
        }
    }

    /// The call that takes the layer's experts in one launch, the same bits, where that was measured to be the faster (`ExpertsCore::choice`); None: the step products. (A layer whose experts are all
    /// on this GPU, whole.)
    fn one_launch<'a>(&'a self, sc: &MoeScratch, x: u64, t: usize, y: u64) -> Result<Option<experts_core::Call<'a>>> {
        let (c, Down::Block(down)) = (&self.cfg, &self.w.down) else { return Ok(None) };
        let whole = c.router.zero == 0 && [&self.w.up, down].iter().all(|st| st.tp_rows == 0 && st.placed == 0);
        let (k, act) = (c.router.top_k, c.fused());
        let room = sc.ws.bytes >= t * k * c.hidden * 4 && sc.board.bytes >= experts_core::board_ints(t, k, c.hidden) * 4;
        if !whole || !room || ExpertsCore::choice(&self.w.up.pack, &down.pack, c.experts, act, (t, k))?.is_none() {
            return Ok(None);
        }
        Ok(Some(experts_core::Call {
            up: &self.w.up.pack,
            down: &down.pack,
            experts: c.experts,
            act,
            t,
            k,
            x,
            ids: sc.ids.ptr,
            wts: sc.wts.ptr,
            plan: sc.plan.ptr,
            board: sc.board.ptr,
            a: sc.a.ptr,
            slots: sc.ws.ptr,
            y,
        }))
    }

    /// The layer's experts and its shared expert, its gate and its add as one launch where that takes them both (`experts_core::Beside::joins`): the calls of its two parts. None: the shared expert has launches
    /// of its own.
    fn joined<'a>(&'a self, by: &dyn DenseBy, sc: &MoeScratch, x: u64, t: usize, y: u64) -> Result<Option<(experts_core::Call<'a>, experts_core::Beside<'a>)>> {
        let plain = t > 0 && self.hb.is_none() && self.f8.is_none() && self.cache.is_none() && self.hb_cache.is_none() && self.shared8.is_none();
        let Some(sx) = self.shared.as_ref().filter(|sx| plain && sx.up.tp_rows == 0 && sx.down.tp_rows == 0) else { return Ok(None) };
        if !experts_core::both_wanted() || !by.may_join() || experts_hopper::recording() {
            return Ok(None);
        }
        let act = match sx.act_of(self.cfg.act) {
            Act::SwiGlu { limit } => (1, limit.unwrap_or(f32::INFINITY)),
            Act::GeGlu => (2, f32::INFINITY),
            _ => return Ok(None),
        };
        self.check_tokens(sc, t)?;
        self.check_room(sc, t)?;
        let Some(call) = self.one_launch(sc, x, t, y)? else { return Ok(None) };
        let gate = sx.gate.as_ref().map_or(0, |g| g.ptr);
        let beside = experts_core::Beside { up: &sx.up.pack, down: &sx.down.pack, act, gate, scale: sx.scale, a: sc.sh.ptr, g: sc.gate.ptr, y: sc.so.ptr };
        Ok(beside.joins(&call, crate::dynamic::exact())?.then_some((call, beside)))
    }

    /// The routed sum of a row layout's parts into y [t, hidden]: the sum is of the pairs whose id in `ids` (int64 [t, k] on the device; 0: the router's) is an expert, and `extra` (fp32 [t, hidden] on the device; 0:
    /// none) is added before the one rounding. A block layout's `experts_products` wrote y already, its pairs' sum rounded, and kept each pair's weighted row in the scratch's workspace: `extra`, where given, is
    /// added to the rows of the pairs `ids` names before the one rounding (`moe_sum_host`); with no `ids` (a GPU's slice of a layer across GPUs, whose rows a gather put together in y), to y as it stands, a second
    /// rounding.
    ///
    /// # Safety
    /// As `experts_via`.
    pub unsafe fn experts_sum(&self, sc: &MoeScratch, s: Stream, t: usize, y: u64, ids: u64, extra: u64) -> Result<()> {
        self.check_tokens(sc, t)?;
        if let Some(hb) = &self.hb {
            return self.hb_sum(hb, sc, s, t, y, if ids == 0 { sc.ids.ptr } else { ids }, sc.wts.ptr, extra);
        }
        match &self.w.down {
            Down::Block(_) if extra != 0 && ids != 0 && self.sums_rows() => {
                let (o, k) = self.rows_shape(sc, t)?;
                if t == 0 {
                    return Ok(());
                }
                launch!(sc.k.sum_host, [((t * o / 4) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.ws.ptr, ids, self.cfg.experts as i32, t as i64, k as i64, o as i64, extra, 0u64, 0u64, y)
            }
            Down::Block(_) if extra != 0 => sc.k.add_f32(s, y, extra, t * self.cfg.hidden),
            Down::Block(_) => Ok(()),
            Down::Rows(_) => sc.rk.sum(s, &self.cfg, if ids == 0 { sc.ids.ptr } else { ids }, sc.wts.ptr, sc.part.ptr, sc.part.bytes, y, t, extra),
        }
    }

    /// Whether the routed sum adds each pair's own weighted row, which the second product keeps in the scratch's workspace (`MoeScratch::ws`, [pairs, hidden] fp32 from its start: a block layout on one GPU, not an
    /// FP8 or a hummingbird layer, whose products and sums are their own): where the expert cache's host computes some of a call's pairs, their rows go in beside the GPU's and the sum adds them all (`rows_sum`).
    fn sums_rows(&self) -> bool {
        matches!(&self.w.down, Down::Block(d) if d.tp_rows == 0) && self.f8.is_none() && self.hb.is_none()
    }

    /// The width and the choices a token of a call of `t` tokens whose sum adds each pair's own row (`sums_rows`), where the workspace holds the call's pairs' rows.
    fn rows_shape(&self, sc: &MoeScratch, t: usize) -> Result<(usize, usize)> {
        let (o, k) = (self.cfg.hidden, self.cfg.router.top_k);
        if !self.sums_rows() || !o.is_multiple_of(4) || sc.ws.bytes < t * k * o * 4 {
            return err(format!(
                "the sum of each pair's own row: a block layout's second product on one GPU, {o} values a row (a multiple of 4), the workspace's {} bytes holding {} pairs' rows",
                sc.ws.bytes,
                t * k
            ));
        }
        Ok((o, k))
    }

    /// The routed sum of a block layout where each pair's weighted row is in the scratch's workspace (the second product's, and the expert cache's host's put beside them: `offload::Hybrid::rows`): y [t, hidden] =
    /// each token's pairs whose id in `ids` (int64 [t, k]; 0: the router's choices) is an expert, added in the order of its choices and rounded once, as the second product's own sum adds them (the library's
    /// moe_sum_body; kernels/moe.cu's moe_sum_host with no host sums): the call's sum whichever computed its pairs.
    ///
    /// # Safety
    /// As `experts_via`; the workspace holds the rows of every pair `ids` names.
    pub unsafe fn rows_sum(&self, sc: &MoeScratch, s: Stream, t: usize, y: u64, ids: u64) -> Result<()> {
        self.check_tokens(sc, t)?;
        self.rows_shape(sc, t)?;
        self.pairs_sum(sc, s, t, y, if ids == 0 { sc.ids.ptr } else { ids })
    }

    /// `rows_sum`'s launch, the pairs' rows in the workspace whoever put them there.
    unsafe fn pairs_sum(&self, sc: &MoeScratch, s: Stream, t: usize, y: u64, ids: u64) -> Result<()> {
        let (o, k) = (self.cfg.hidden, self.cfg.router.top_k);
        if t == 0 {
            return Ok(());
        }
        launch!(sc.k.sum_host, [((t * o / 4) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.ws.ptr, ids, self.cfg.experts as i32, t as i64, k as i64, o as i64, 0u64, 0u64, 0u64, y)
    }

    /// A hummingbird layer in the expert cache (`hb_cache`), for `t` tokens of x [t, hidden] (bf16) whose choices `route` (or the family's router) made: in calls of at most `offload::CPU_TOKENS` tokens, each R x (the host reads it
    /// back, fp32), then the store's one wait for the layer (`ExpertStore::run_groups_at`): the router's choices read on the host, each group's misses copied into its places or kept for the host, the tables that send each pair to
    /// its place written (`HbgKern::tables`: a pair the host keeps has no group, and the products skip it), the plan, the two products with the family's activation between them (`kind`), the host's pairs computed meanwhile from the
    /// host tier (src/cpu_hbg.rs), and the sum: the GPU's pairs (the host's left out by their ids) and the host's sums (`extra`) together before R^T, or for Muse Spark the GPU's normed sum and the host's normed sums added after it.
    ///
    /// # Safety
    /// As `route`; `ids` and `wts` of the scratch are the choices of the `t` tokens.
    #[allow(clippy::too_many_arguments)]
    unsafe fn hb_cached(&self, lib: &Lib, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64, kind: HbSum) -> Result<()> {
        use crate::offload::{At, Groups, GroupsCall, Stage, CPU_TOKENS};
        self.check_tokens(sc, t)?;
        let (Some(hb), Some(cache)) = (&self.hb, &self.hb_cache) else { return err("a layer with no hummingbird experts in an expert cache") };
        let hk = sc.hbk.as_ref().ok_or_else(|| crate::ffi::Error("the scratch was made without hummingbird layers' room".into()))?;
        let (c, k, e, w) = (&self.cfg, self.cfg.router.top_k, self.cfg.experts, self.cfg.hidden);
        if sc.hb_xr.bytes < moe_hbg::xr_bytes(t.min(CPU_TOKENS), w) || sc.hb_part.bytes < moe_hbg::part_bytes(t.min(CPU_TOKENS) * k, w) {
            return err(format!("{t} tokens of hummingbird experts of width {w}: the scratch has no room for their rotated inputs and parts"));
        }
        let groups = Groups { layers: cache.layers, group_of: &cache.group_of, local_of: &cache.local_of };
        let at = At { ordinal: cache.ordinal, stream: s };
        for t0 in (0..t).step_by(CPU_TOKENS) {
            let (tn, pairs) = ((t - t0).min(CPU_TOKENS), (t - t0).min(CPU_TOKENS) * k);
            let (ids, wts) = (sc.ids.ptr + (t0 * k * 8) as u64, sc.wts.ptr + (t0 * k * 4) as u64);
            let (xs, ys) = (x + (t0 * w * 2) as u64, y + (t0 * w * 2) as u64);
            hk.rot_in(s, hb, xs, w, sc.hb_xr.ptr, tn)?;
            let call = GroupsCall {
                ids,
                wts,
                z: sc.hb_xr.ptr,
                ways: [cache.ways[0].ptr, cache.ways[1].ptr],
                sum_ids: cache.sids.ptr,
                part: cache.part.ptr,
                tokens: tn,
                pairs,
            };
            let mut queued = false;
            cache.store.run_groups_at(&groups, at, &call, &mut |stage, _, hy| match stage {
                Stage::Products => {
                    // (both groups' pairs at once, on the first group's turn: the activation is between the two products of every pair)
                    if std::mem::replace(&mut queued, true) {
                        return Ok(());
                    }
                    hk.tables(s, hb, ids, call.ways[0], call.ways[1], pairs)?;
                    lib.moe_way(ids, pairs as i64, e as i64, sc.plan.ptr, s)?;
                    for g in 0..2 {
                        hk.up(s, g, hb, sc.hb_xr.ptr, sc.plan.ptr, ids, sc.a.ptr, pairs, k)?;
                    }
                    let rows = match kind {
                        HbSum::Linear => self.hb_act(sc, s, pairs)?,
                        HbSum::Weighed { lim, fp8, .. } => {
                            launch!(sc.k.act_w, [pairs as u32, (c.inter as u32 / 128).div_ceil(4), 1], [128, 1, 1], s; sc.a.ptr, sc.h.ptr, sc.plan.ptr, wts, e as i32, c.inter as i32, lim, fp8 as i32)?;
                            sc.h.ptr
                        }
                        HbSum::Normed { .. } => {
                            sc.k.act_rounded(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, e, pairs, c.inter)?;
                            sc.h.ptr
                        }
                    };
                    for g in 0..2 {
                        hk.down(s, g, hb, rows, sc.plan.ptr, ids, sc.hb_part.ptr, pairs)?;
                    }
                    Ok(())
                }
                Stage::Sum => {
                    let sum_ids = if hy.ids != 0 { hy.ids } else { ids };
                    match kind {
                        HbSum::Linear => self.hb_sum(hb, sc, s, tn, ys, sum_ids, wts, hy.extra),
                        HbSum::Weighed { ones, .. } => self.hb_sum(hb, sc, s, tn, ys, sum_ids, ones + (t0 * k * 4) as u64, hy.extra),
                        HbSum::Normed { post_w, eps, inv } => {
                            hk.unrotate(s, hb, sc.hb_part.ptr, sc.plan.ptr, sc.hb_rows.ptr, pairs)?;
                            launch!(sc.k.inv, [(pairs as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.plan.ptr, inv, pairs as i32, e as i32)?;
                            launch!(sc.k.norm_sum, [tn as u32, 1, 1], [256, 1, 1], s; sc.hb_rows.ptr, inv, sum_ids, wts, post_w, ys, k as i32, w as i32, eps)?;
                            // (the host's pairs normed and weighed: added after the sum, a second rounding)
                            if hy.extra != 0 {
                                sc.k.add_f32(s, ys, hy.extra, tn * w)?;
                            }
                            Ok(())
                        }
                    }
                }
            })?;
        }
        Ok(())
    }

    /// A hummingbird layer's first product for `t` tokens of x [t, hidden] (bf16): R x once a token (the scratch's `hb_xr`), then each group's pairs of the plan (`moe_way` over `ids`, made by the caller) into `a` [pairs, up rows] in the plan's
    /// order: the rows the library's first product writes, for the family's activation.
    ///
    /// # Safety
    /// As `route`; the plan of `ids` is in the scratch.
    unsafe fn hb_up(&self, hb: &HbgExperts, sc: &MoeScratch, s: Stream, x: u64, t: usize, ids: u64) -> Result<()> {
        let (c, hk) = (&self.cfg, sc.hbk.as_ref().ok_or_else(|| crate::ffi::Error("the scratch was made without hummingbird layers' room".into()))?);
        let pairs = t * c.router.top_k;
        if sc.hb_xr.bytes < moe_hbg::xr_bytes(t, c.hidden)
            || sc.hb_part.bytes < moe_hbg::part_bytes(pairs, c.hidden)
            || sc.hb_rows.bytes < moe_hbg::rows_bytes(pairs, c.hidden)
        {
            return err(format!("{t} tokens of hummingbird experts of width {}: the scratch has no room for their rotated inputs and parts", c.hidden));
        }
        hk.rot_in(s, hb, x, c.hidden, sc.hb_xr.ptr, t)?;
        for g in 0..2 {
            hk.up(s, g, hb, sc.hb_xr.ptr, sc.plan.ptr, ids, sc.a.ptr, pairs, c.router.top_k)?;
        }
        Ok(())
    }

    /// The activation between a hummingbird layer's two products, the family's own kernel (`MoeKern::act`) on the first product's rows `a` [pairs, up rows]: a gated activation into `h`, relu squared in place. Returns the buffer that holds the
    /// intermediate rows [pairs, inter].
    ///
    /// # Safety
    /// As `hb_up`.
    unsafe fn hb_act(&self, sc: &MoeScratch, s: Stream, pairs: usize) -> Result<u64> {
        let c = &self.cfg;
        let out = self.rows(sc).ptr;
        sc.k.act_of(s, sc.a.ptr, out, sc.plan.ptr, c.experts, pairs, c.inter, &c.act)?;
        Ok(out)
    }

    /// A hummingbird layer's second product for the plan's pairs: the parts [pairs, hidden] (fp32, the rotated basis, the plan's order) of `rows` [pairs, inter] (bf16, the activation's, in the plan's order), each group's pairs by its
    /// own kernel.
    ///
    /// # Safety
    /// As `hb_up`.
    unsafe fn hb_down(&self, hb: &HbgExperts, sc: &MoeScratch, s: Stream, rows: u64, t: usize, ids: u64) -> Result<()> {
        let (c, hk) = (&self.cfg, sc.hbk.as_ref().ok_or_else(|| crate::ffi::Error("the scratch was made without hummingbird layers' room".into()))?);
        for g in 0..2 {
            hk.down(s, g, hb, rows, sc.plan.ptr, ids, sc.hb_part.ptr, t * c.router.top_k)?;
        }
        Ok(())
    }

    /// A hummingbird layer's routed sum into y [t, hidden]: each token's pairs (the choices in `ids` that are experts) found through the plan's inverse, their parts weighed by `wts` (fp32 [t, k]) and added (and `extra`: fp32 [t, hidden],
    /// the rotated basis; 0: none), R^T once, one rounding to bf16.
    ///
    /// # Safety
    /// As `hb_up`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn hb_sum(&self, hb: &HbgExperts, sc: &MoeScratch, s: Stream, t: usize, y: u64, ids: u64, wts: u64, extra: u64) -> Result<()> {
        let (k, hk) =
            (self.cfg.router.top_k, sc.hbk.as_ref().ok_or_else(|| crate::ffi::Error("the scratch was made without hummingbird layers' room".into()))?);
        hk.inverse(s, hb, sc.plan.ptr, sc.inv.ptr, t * k)?;
        hk.sum_rot(s, hb, sc.hb_part.ptr, sc.inv.ptr, wts, ids, y, extra, t, k)
    }

    /// Expert `e`'s first product alone, for `t` tokens of x [t, hidden]: y [t, up rows] (bf16), by the expert's own pack at its offset in the stack (`ExpertStack::expert`) and the library's dense products: what a
    /// slot of a cache of single experts would run, and what the stack's strides are checked by.
    ///
    /// # Safety
    /// As `route`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn expert_up(&self, lib: &Lib, sc: &MoeScratch, s: Stream, e: usize, x: u64, t: usize, y: u64) -> Result<()> {
        self.check_tokens(sc, t)?;
        if e >= self.cfg.experts {
            return err(format!("expert {e} of {}", self.cfg.experts));
        }
        lib.linear(&self.w.up.expert(e), x, t as i64, y, sc.ws.ptr, sc.ws.bytes, sc.done.ptr, s)
    }

    /// The shared expert's output for x [t, in] added into y [t, out] (the layer's output width): its MLP (the layer's activation), times sigmoid(x . gate) where it has a gate. Nothing where the layer has none.
    ///
    /// # Safety
    /// As `route`.
    pub unsafe fn add_shared(&self, by: &dyn DenseBy, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64) -> Result<()> {
        self.shared_mlp(by, sc, s, x, t)?;
        self.shared_add(sc, s, t, y)
    }

    /// Experts whose outputs are normed before they are weighed (the kind's `Latent::expert_norm`), as transformers computes them on bf16 tensors (Muse Spark's), for `t` tokens: the router reads
    /// h [t, router_hidden] by its fp32 weights `router` (times `mult`, the kind's `Router::logit_scale`; the layer's scores, `bias` to pick, renormalized, times the layer's scale), the experts read
    /// x [t, hidden] (a latent's, normed); each pair's activation silu(gate) up (each rounded), its second product unweighted, normed (input-scaled with `post_w`, eps), times its weight, added in the order
    /// of the experts' ids into y [t, hidden]. `inv`: int32 [t k] (the pairs' rows).
    ///
    /// # Safety
    /// As `route`; `router`, `bias`, `post_w` and `inv` live device buffers of those sizes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_normed(
        &self,
        lib: &Lib,
        sc: &MoeScratch,
        s: Stream,
        h: u64,
        x: u64,
        t: usize,
        y: u64,
        router: u64,
        mult: f32,
        post_w: u64,
        eps: f32,
        inv: u64,
    ) -> Result<()> {
        self.check_tokens(sc, t)?;
        if t == 0 {
            return Ok(());
        }
        let (c, e, k) = (&self.cfg, self.cfg.experts, self.cfg.router.top_k);
        if c.router.routers != 1 || c.router.zero > 0 {
            return err("normed experts with routers whose scores add or experts that are the identity: their router is one product of routed experts");
        }
        let Down::Block(down) = &self.w.down else { return err("normed experts' second matrix in a row layout") };
        launch!(sc.k.router_f32, [t as u32, (e as u32).div_ceil(8), 1], [256, 1, 1], s; h, router, sc.logits.ptr, e as i32, c.router_hidden as i32, mult)?;
        sc.k.select(s, sc.logits.ptr, self.w.bias.as_ref().map_or(0, |b| b.ptr), 0, sc.ids.ptr, sc.wts.ptr, t, e, k, &c.router)?;
        if self.hb_cache.is_some() {
            return self.hb_cached(lib, sc, s, x, t, y, HbSum::Normed { post_w, eps, inv });
        }
        if let Some(cache) = &self.cache {
            // (in calls whose pairs are no more than the places: each one's experts in one wave, every row of the sum the call's own)
            let tn_max = (self.w.up.slots / k).max(1);
            for t0 in (0..t).step_by(tn_max) {
                let tn = (t - t0).min(tn_max);
                let (ids, wts, xs, ys) =
                    (sc.ids.ptr + (t0 * k * 8) as u64, sc.wts.ptr + (t0 * k * 4) as u64, x + (t0 * c.hidden * 2) as u64, y + (t0 * c.hidden * 2) as u64);
                let pairs = tn * k;
                let call = crate::offload::Call { ids, wts, z: xs, way: sc.way.ptr, part: sc.cpu.ptr, rows: 0, tokens: tn, pairs };
                let at = crate::offload::At { ordinal: cache.ordinal, stream: s };
                cache.store.run_at(cache.layer, at, &call, &mut |stage, _, waves, hy| {
                    if stage != crate::offload::Stage::Products {
                        return Ok(());
                    }
                    if waves > 1 || !hy.gpu || hy.ids != 0 {
                        return err("normed experts in the cache: every pair of a call on the GPU in one wave");
                    }
                    let (ei, ti, ki) = (e as i64, tn as i64, k as i64);
                    lib.moe_way(sc.way.ptr, pairs as i64, ei, sc.plan.ptr, s)?;
                    moe_tp(lib, &self.w.up, ei, xs, ti, ki, true, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, &sc.ws, s)?;
                    sc.k.act_rounded(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, e, pairs, c.inter)?;
                    moe_tp(lib, down, ei, sc.h.ptr, ti, ki, false, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, &sc.ws, s)?;
                    launch!(sc.k.inv, [(pairs as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.plan.ptr, inv, pairs as i32, e as i32)?;
                    launch!(sc.k.norm_sum, [tn as u32, 1, 1], [256, 1, 1], s; sc.a.ptr, inv, ids, wts, post_w, ys, k as i32, c.hidden as i32, eps)
                })?;
            }
            return Ok(());
        }
        let (ei, tt, ki, pairs) = (e as i64, t as i64, k as i64, t * k);
        lib.moe_way(sc.ids.ptr, pairs as i64, ei, sc.plan.ptr, s)?;
        if let Some(hb) = &self.hb {
            // (hummingbird: the first product over the rotated input, the second unweighted in the rotated basis, each pair's row rotated back and rounded to bf16 where the sum norms it)
            self.hb_up(hb, sc, s, x, t, sc.ids.ptr)?;
            sc.k.act_rounded(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, e, pairs, c.inter)?;
            self.hb_down(hb, sc, s, sc.h.ptr, t, sc.ids.ptr)?;
            let hk = sc.hbk.as_ref().ok_or_else(|| crate::ffi::Error("the scratch was made without hummingbird layers' room".into()))?;
            hk.unrotate(s, hb, sc.hb_part.ptr, sc.plan.ptr, sc.hb_rows.ptr, pairs)?;
            launch!(sc.k.inv, [(pairs as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.plan.ptr, inv, pairs as i32, e as i32)?;
            return launch!(sc.k.norm_sum, [t as u32, 1, 1], [256, 1, 1], s; sc.hb_rows.ptr, inv, sc.ids.ptr, sc.wts.ptr, post_w, y, k as i32, c.hidden as i32, eps);
        }
        let hopper = self.hopper(sc, t, None, 1, 0, true)?;
        match &hopper {
            Some(call) => sc.hopper.up(s, call, x)?,
            None => moe_tp(lib, &self.w.up, ei, x, tt, ki, true, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, &sc.ws, s)?,
        }
        sc.k.act_rounded(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, e, pairs, c.inter)?;
        // (the second product unweighted, the pairs' rows in the plan's order: into `a`, free after the activation)
        match &hopper {
            Some(call) => sc.hopper.own(s, call, &sc.h, &sc.a)?,
            None => moe_tp(lib, down, ei, sc.h.ptr, tt, ki, false, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, &sc.ws, s)?,
        }
        launch!(sc.k.inv, [(pairs as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.plan.ptr, inv, pairs as i32, e as i32)?;
        launch!(sc.k.norm_sum, [t as u32, 1, 1], [256, 1, 1], s; sc.a.ptr, inv, sc.ids.ptr, sc.wts.ptr, post_w, y, k as i32, c.hidden as i32, eps)
    }

    /// Experts whose outputs are each normed by a weight of their own before they are weighed (the kind's `Moe::out_norm`, Ergo's `post_expert_norm`), for `t`
    /// tokens: the router reads x [t, hidden] by its fp32 weights `router` (the layer's sigmoid scores, its bias to pick, renormalized, times its scale), the
    /// experts x; each pair's first product, its activation (relu(x)^2, rounded), its second product unweighted, then (kernels/moe.cu `moe_out_norm_sum`) each
    /// pair's row RMS-normed at `eps` times its expert's row of `norm_w` (fp32 [experts, hidden]) and rounded, times its weight, the pairs added in fp32 and
    /// rounded once into y [t, hidden]. No shared expert: the block's lowering runs its own. `inv`: int32 [t k] (the pairs' rows).
    ///
    /// # Safety
    /// As `route`; `router`, `norm_w` and `inv` live device buffers of those sizes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_out_normed(
        &self,
        lib: &Lib,
        sc: &MoeScratch,
        s: Stream,
        x: u64,
        t: usize,
        y: u64,
        router: u64,
        norm_w: u64,
        eps: f32,
        inv: u64,
    ) -> Result<()> {
        self.check_tokens(sc, t)?;
        let (c, e, k) = (&self.cfg, self.cfg.experts, self.cfg.router.top_k);
        if !self.out_norm || self.f8.is_some() || self.hb.is_some() || self.hb_cache.is_some() || self.cache.is_some() {
            return err("experts normed by their own weights: a layer made so (`with_out_norm`), every expert on the GPU in a block layout");
        }
        let Down::Block(down) = &self.w.down else { return err("experts normed by their own weights: their second matrix in a row layout") };
        self.check_room(sc, t)?;
        if t == 0 {
            return Ok(());
        }
        launch!(sc.k.router_f32, [t as u32, (e as u32).div_ceil(8), 1], [256, 1, 1], s; x, router, sc.logits.ptr, e as i32, c.router_hidden as i32, 1f32)?;
        sc.k.select(s, sc.logits.ptr, self.w.bias.as_ref().map_or(0, |b| b.ptr), 0, sc.ids.ptr, sc.wts.ptr, t, e, k, &c.router)?;
        let (ei, tt, ki, pairs) = (e as i64, t as i64, k as i64, t * k);
        lib.moe_way(sc.ids.ptr, pairs as i64, ei, sc.plan.ptr, s)?;
        let hopper = self.hopper(sc, t, None, 1, 0, true)?;
        match &hopper {
            Some(call) => sc.hopper.up(s, call, x)?,
            None => moe_tp(lib, &self.w.up, ei, x, tt, ki, true, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, &sc.ws, s)?,
        }
        sc.k.act_of(s, sc.a.ptr, sc.h.ptr, sc.plan.ptr, e, pairs, c.inter, &c.act)?;
        // (the second product unweighted, the pairs' rows in the plan's order: into `a`, free after the activation)
        match &hopper {
            Some(call) => sc.hopper.own(s, call, &sc.h, &sc.a)?,
            None => moe_tp(lib, down, ei, sc.h.ptr, tt, ki, false, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, &sc.ws, s)?,
        }
        launch!(sc.k.inv, [(pairs as u32).div_ceil(256), 1, 1], [256, 1, 1], s; sc.plan.ptr, inv, pairs as i32, e as i32)?;
        launch!(sc.k.out_norm_sum, [t as u32, 1, 1], [256, 1, 1], s; sc.a.ptr, inv, sc.ids.ptr, sc.wts.ptr, norm_w, y, k as i32, c.hidden as i32, e as i32, eps)
    }

    /// Experts whose pairs' weights are applied to their activations before the second product, as a release computes them (DeepSeek-V4's), for `t` tokens: the router reads h [t, hidden] (the layer's
    /// scores and the bias; or, where `hash` is given (the kind's `Router::hash`: the table int64 [vocab, k] and the tokens int32 [t] on the device), the token's own experts); the experts and the shared expert
    /// read hq (h as the release's products quantize it). Each pair's activation is weighed and rounded to FP8 in blocks of `fp8` (kernels/dsv4.cu's v4_moe_act; 0: not), the second product then summing a token's pairs
    /// with weights of one (`ones`, fp32 [t k]); y [t, hidden] = that sum + the shared expert's output.
    ///
    /// # Safety
    /// As `route`; `ones` and `hash`'s buffers live device buffers of those sizes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_weighed(
        &self,
        by: &dyn DenseBy,
        sc: &MoeScratch,
        s: Stream,
        h: u64,
        hq: u64,
        t: usize,
        y: u64,
        hash: Option<(u64, u64)>,
        ones: u64,
        fp8: usize,
    ) -> Result<()> {
        let lib = by.lib();
        self.check_tokens(sc, t)?;
        if t == 0 {
            return Ok(());
        }
        let (c, e, k) = (&self.cfg, self.cfg.experts, self.cfg.router.top_k);
        if c.router.routers != 1 || c.router.zero > 0 {
            return err("weighed experts with routers whose scores add or experts that are the identity: their router is one product of routed experts");
        }
        let Act::SwiGlu { limit } = c.act else { return err("weighed experts are SwiGLU") };
        if self.shared.as_ref().is_some_and(|sx| sx.act.is_some()) {
            return err("weighed experts beside a shared expert of another activation: its weighed activation is the experts'");
        }
        let Down::Block(down) = &self.w.down else { return err("weighed experts' second matrix in a row layout") };
        let lim = limit.unwrap_or(f32::INFINITY);
        crate::tmark!(s, "moe: start");
        // (a decode step's shared expert on the scratch's second stream, beside the routed experts: it reads hq alone, and its output is added at the end)
        let beside = self.shared.as_ref().zip(sc.beside.as_ref()).filter(|_| t <= BESIDE_TOKENS);
        if let Some((sx, b)) = beside {
            let s2 = b.side.stream;
            b.fork.record(s)?;
            b.fork.wait(s2)?;
            self.shared_lin_in(lib, (&b.ws, &b.done), s2, true, hq, t, sc.sg.ptr)?;
            launch!(sc.k.act_w, [t as u32, (sx.inter as u32 / 128).div_ceil(4), 1], [128, 1, 1], s2; sc.sg.ptr, sc.sh.ptr, 0u64, 0u64, 0i32, sx.inter as i32, lim, fp8 as i32)?;
            self.shared_lin_in(lib, (&b.ws, &b.done), s2, false, sc.sh.ptr, t, sc.so.ptr)?;
            b.join.record(s2)?;
        }
        sc.k.logits(s, h, c.hidden, self.w.router.ptr, sc.logits.ptr, t, e, c.hidden)?;
        match hash {
            Some((table, tok)) => {
                launch!(sc.k.hash, [(t as u32).div_ceil(128), 1, 1], [128, 1, 1], s; sc.logits.ptr, table, tok, sc.ids.ptr, sc.wts.ptr, t as i32, e as i32, k as i32, c.router.scale)?
            }
            None => sc.k.select(s, sc.logits.ptr, self.w.bias.as_ref().map_or(0, |b| b.ptr), 0, sc.ids.ptr, sc.wts.ptr, t, e, k, &c.router)?,
        }
        crate::tmark!(s, "moe: router");
        if self.hb_cache.is_some() {
            self.hb_cached(lib, sc, s, hq, t, y, HbSum::Weighed { ones, lim, fp8 })?;
        } else if self.cache.is_some() {
            // (the expert cache: the products over the places of each wave, the weights in the activation, the sum's pairs the call's)
            self.cached(sc, s, hq, t, y, &mut |waves| {
                let (ei, tt, ki, pairs) = (e as i64, t as i64, k as i64, t * k);
                self.waves_keep(lib, sc, t, waves, 0)?;
                lib.moe_way(sc.way.ptr, pairs as i64, ei, sc.plan.ptr, s)?;
                moe_tp(lib, &self.w.up, ei, hq, tt, ki, true, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, sc.up_ws(), s)?;
                launch!(sc.k.act_w, [pairs as u32, (c.inter as u32 / 128).div_ceil(4), 1], [128, 1, 1], s; sc.a.ptr, sc.h.ptr, sc.plan.ptr, sc.wts.ptr, e as i32, c.inter as i32, lim, fp8 as i32)?;
                moe_tp(lib, down, ei, sc.h.ptr, tt, ki, false, sc.plan.ptr, 0, ones, if waves > 1 { sc.ids.ptr } else { sc.way.ptr }, y, t, sc, &sc.ws, s)
            })?;
        } else {
            let (ei, tt, ki, pairs) = (e as i64, t as i64, k as i64, t * k);
            lib.moe_way(sc.ids.ptr, pairs as i64, ei, sc.plan.ptr, s)?;
            crate::tmark!(s, "moe: plan");
            // (a pass of many rows on Hopper: the first product with no activation in it, for the weights go into the activation)
            let hopper = if c.fused() == 0 { self.hopper(sc, t, None, 1, 0, false)? } else { None };
            match (&self.hb, &hopper) {
                (Some(hb), _) => self.hb_up(hb, sc, s, hq, t, sc.ids.ptr)?,
                (_, Some(call)) => sc.hopper.up(s, call, hq)?,
                _ => moe_tp(lib, &self.w.up, ei, hq, tt, ki, true, sc.plan.ptr, 0, 0, 0, sc.a.ptr, pairs, sc, &sc.ws, s)?,
            }
            crate::tmark!(s, "moe: up");
            launch!(sc.k.act_w, [pairs as u32, (c.inter as u32 / 128).div_ceil(4), 1], [128, 1, 1], s; sc.a.ptr, sc.h.ptr, sc.plan.ptr, sc.wts.ptr, e as i32, c.inter as i32, lim, fp8 as i32)?;
            crate::tmark!(s, "moe: act");
            match (&self.hb, &hopper) {
                // (the weights are in the activation: the sum of a token's parts is with weights of one, R^T once)
                (Some(hb), _) => {
                    self.hb_down(hb, sc, s, sc.h.ptr, t, sc.ids.ptr)?;
                    self.hb_sum(hb, sc, s, t, y, sc.ids.ptr, ones, 0)?;
                }
                (_, Some(call)) => self.hopper_sums(sc, s, call, &sc.h, ones, y)?,
                _ => moe_tp(lib, down, ei, sc.h.ptr, tt, ki, false, sc.plan.ptr, 0, ones, sc.ids.ptr, y, t, sc, &sc.ws, s)?,
            }
        }
        crate::tmark!(s, "moe: down");
        if let Some((sx, b)) = beside {
            b.join.wait(s)?;
            crate::tmark!(s, "moe: shared joined");
            sc.k.add(s, y, sc.so.ptr, 0, sx.scale, t, c.hidden)?;
            crate::tmark!(s, "moe: add");
            return Ok(());
        }
        let Some(sx) = &self.shared else { return Ok(()) };
        self.shared_lin(by, sc, s, true, hq, t, sc.sg.ptr)?;
        crate::tmark!(s, "moe: shared up");
        launch!(sc.k.act_w, [t as u32, (sx.inter as u32 / 128).div_ceil(4), 1], [128, 1, 1], s; sc.sg.ptr, sc.sh.ptr, 0u64, 0u64, 0i32, sx.inter as i32, lim, fp8 as i32)?;
        crate::tmark!(s, "moe: shared act");
        self.shared_lin(by, sc, s, false, sc.sh.ptr, t, sc.so.ptr)?;
        crate::tmark!(s, "moe: shared down");
        sc.k.add(s, y, sc.so.ptr, 0, sx.scale, t, c.hidden)?;
        crate::tmark!(s, "moe: add");
        Ok(())
    }

    /// `shared_mlp` after its first product, given: gu [t, 2 inter] its gate's and up's values (a product the shared expert's first matrix was packed into
    /// with others: Kimi-K3's latent projection's), the activation and the second product into the scratch's `so`. A shared expert of a gated activation
    /// and no gate of its own.
    ///
    /// # Safety
    /// As `route`; gu a live device buffer of that size.
    pub unsafe fn shared_from(&self, by: &dyn DenseBy, sc: &MoeScratch, s: Stream, gu: u64, t: usize) -> Result<()> {
        self.shared_from_in(by, sc, (s, sc.room()), gu, t)
    }

    /// `shared_from` with the library's workspace and counts given, for its launches on a second stream.
    unsafe fn shared_from_in(&self, by: &dyn DenseBy, sc: &MoeScratch, (s, room): (Stream, Room), gu: u64, t: usize) -> Result<()> {
        self.check_tokens(sc, t)?;
        let Some(sx) = self.shared.as_ref().filter(|_| t > 0) else { return Ok(()) };
        if !self.cfg.act.gated() || sx.gate.is_some() || self.shared8.is_some() {
            return err("a shared expert's first product given apart: one of a gated activation, no gate of its own, packed");
        }
        sc.k.act(s, gu, sc.sh.ptr, t, sx.inter, &sx.act_of(self.cfg.act))?;
        by.dense(&sx.down, sc.sh.ptr, t, sc.so.ptr, room, s)
    }

    /// The shared expert where all of its launches may go beside the routed experts' (`Aside::beside`): not one of FP8 matrices, and none beside experts in the expert cache, whose calls wait for the host.
    fn shared_apart(&self) -> Option<&Shared> {
        self.shared.as_ref().filter(|_| self.shared8.is_none() && self.cache.is_none() && self.hb_cache.is_none())
    }

    /// `main`, which makes the routed experts' part of y [t, out], and the shared expert's output for x [t, in] added into y: the shared expert beside `main` where `by` has a second stream for it, else after.
    ///
    /// # Safety
    /// As `route`; `main` writes neither x nor what the shared expert has in the scratch (`sg`, `sh`, `so`, `gate`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn with_shared(
        &self,
        by: &dyn DenseBy,
        sc: &MoeScratch,
        s: Stream,
        x: u64,
        t: usize,
        y: u64,
        main: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let a = self.shared_apart().and_then(|sx| by.aside_for(&[&sx.up, &sx.down], t));
        Aside::beside(a, Place::SharedExpert, (s, sc.room()), &mut |s, room| self.shared_mlp_in(by, sc, (s, room), x, t), main, &mut || {
            self.shared_add(sc, s, t, y)
        })
    }

    /// `with_shared` where the shared expert's first product is made already (`shared_from`: gu, which `main` does not write).
    ///
    /// # Safety
    /// As `with_shared`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn with_shared_from(
        &self,
        by: &dyn DenseBy,
        sc: &MoeScratch,
        s: Stream,
        gu: u64,
        t: usize,
        y: u64,
        main: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let a = self.shared_apart().and_then(|sx| by.aside_for(&[&sx.down], t));
        Aside::beside(a, Place::SharedExpert, (s, sc.room()), &mut |s, room| self.shared_from_in(by, sc, (s, room), gu, t), main, &mut || {
            self.shared_add(sc, s, t, y)
        })
    }

    /// The shared expert's output for x [t, in] into the scratch (`so`, and its gate's logits where it has one): `add_shared` up to the add, which does not depend on the routed experts and can be queued before them.
    ///
    /// # Safety
    /// As `route`.
    pub unsafe fn shared_mlp(&self, by: &dyn DenseBy, sc: &MoeScratch, s: Stream, x: u64, t: usize) -> Result<()> {
        self.shared_mlp_in(by, sc, (s, sc.room()), x, t)
    }

    /// `shared_mlp` with the library's workspace and counts given, for its launches on a second stream.
    unsafe fn shared_mlp_in(&self, by: &dyn DenseBy, sc: &MoeScratch, (s, room): (Stream, Room), x: u64, t: usize) -> Result<()> {
        let (Some(_), Some(sx)) = (&self.shared8, &self.shared) else { return shared_mlp_with(&self.cfg, self.shared.as_ref(), by, sc, (s, room), x, t) };
        // (shared_mlp_with's steps, the products the FP8 format's)
        self.check_tokens(sc, t)?;
        if t == 0 {
            return Ok(());
        }
        let (c, act) = (&self.cfg, sx.act_of(self.cfg.act));
        self.shared_lin_in(by, room, s, true, x, t, sc.sg.ptr)?;
        let h = if c.act.gated() {
            sc.k.act(s, sc.sg.ptr, sc.sh.ptr, t, sx.inter, &act)?;
            sc.sh.ptr
        } else {
            sc.k.act(s, sc.sg.ptr, sc.sg.ptr, t, sx.inter, &act)?;
            sc.sg.ptr
        };
        self.shared_lin_in(by, room, s, false, h, t, sc.so.ptr)?;
        if let Some(g) = &sx.gate {
            let inp = sx.up.pack.cols as usize;
            sc.k.logits(s, x, inp, g.ptr, sc.gate.ptr, t, 1, inp)?;
        }
        Ok(())
    }

    /// y [t, out] += the shared expert's output (`shared_mlp`'s), times its gate where it has one.
    ///
    /// # Safety
    /// As `route`.
    pub unsafe fn shared_add(&self, sc: &MoeScratch, s: Stream, t: usize, y: u64) -> Result<()> {
        shared_add_with(self.shared.as_ref(), sc, s, t, y)
    }

    /// The whole layer for `t` tokens whose x [t, hidden] is the router's, the experts' and the shared expert's input alike (Qwen3.5 and 3.6, GLM-5.x): y [t, hidden] = the routed experts' sum + the shared expert.
    /// (Nemotron 3 puts a projection between the routed sum (in its latent width) and the shared expert's add; Gemma 4 a norm on each of its two branches, the experts' and the dense MLP, before their sum. They call
    /// `route` and `experts` themselves: Nemotron `add_shared` after its projection, Gemma 4 its dense MLP in its own path, where `add_shared`'s add of the two un-normed outputs would be wrong.)
    ///
    /// # Safety
    /// As `route`.
    pub unsafe fn forward(&self, by: &dyn DenseBy, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64) -> Result<()> {
        if self.cfg.router_hidden != self.cfg.hidden {
            return err("a layer whose router and experts read different widths: its router, experts and shared expert are three calls");
        }
        if let Some((call, beside)) = self.joined(by, sc, x, t, y)? {
            self.route(sc, s, x, self.cfg.hidden, t)?;
            return sc.core.run_both(s, &call, &beside);
        }
        self.with_shared(by, sc, s, x, t, y, &mut || {
            self.route(sc, s, x, self.cfg.hidden, t)?;
            self.experts(by.lib(), sc, s, x, t, y)
        })
    }
}

/// Who makes a shared expert's two products: the library (`Lib`), or an engine by the kernels it takes for its own matrices of that shape (src/dynamic/shared.rs).
pub trait DenseBy {
    fn lib(&self) -> &Lib;

    /// y [t, rows] = x [t, cols] by `p`, on `s`; `room`: the library's workspace and counters for it.
    ///
    /// # Safety
    /// As `MoeLayer::route`.
    unsafe fn dense(&self, p: &PackBuf, x: u64, t: usize, y: u64, room: (&Buf, &Buf), s: Stream) -> Result<()>;

    /// Whether a shared expert's products may be part of the experts' launch, where nobody sees them one by one.
    fn may_join(&self) -> bool {
        true
    }

    /// The second stream on which a shared expert's launches of `t` rows, `packs` its matrices, go beside the routed experts'; None: they have none here, and come after them.
    fn aside_for(&self, _packs: &[&PackBuf], _t: usize) -> Option<&Aside> {
        None
    }
}

impl DenseBy for Lib {
    fn lib(&self) -> &Lib {
        self
    }

    unsafe fn dense(&self, p: &PackBuf, x: u64, t: usize, y: u64, room: (&Buf, &Buf), s: Stream) -> Result<()> {
        linear_tp(self, p, x, t, y, room.0, room.1, s)
    }
}

/// y [t, rows] = x [t, cols] by a pack, its slices gathered across the GPUs where it is this GPU's slice of the rows (src/dynamic/tp.rs). Where replies are exact,
/// with its sums cut as the whole matrix's are (`fold::even_linear`), a slice's bits the whole matrix's.
///
/// # Safety
/// As `MoeLayer::route`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_tp(lib: &Lib, p: &PackBuf, x: u64, t: usize, y: u64, ws: &Buf, done: &Buf, s: Stream) -> Result<()> {
    let own = |y: u64| {
        if !crate::dynamic::exact() {
            return lib.linear(&p.pack, x, t as i64, y, ws.ptr, ws.bytes, done.ptr, s);
        }
        let rows = if t <= crate::fold::ROW_MOST as usize { t } else { 0 };
        crate::fold::even_linear(lib, &p.pack, p.whole_rows(), x, t, rows, y, (ws.ptr, ws.bytes), done.ptr, s)
    };
    if p.tp_rows == 0 {
        return own(y);
    }
    let c = crate::dynamic::tp::comm().ok_or_else(|| crate::ffi::Error("a matrix sliced across GPUs, on a thread of no group of them".into()))?;
    let sl = p.pack.rows as usize;
    let tmp = c.temp(s, t * sl * 2)?;
    own(tmp)?;
    c.gather(s, tmp, t, sl, y, p.tp_rows)
}

/// The library's grouped product (`Lib::moe`) by a stack that may hold this GPU's slice of each expert's rows: into this GPU's room, then every GPU's
/// slices gathered into y, `rows` rows of an expert's whole rows (the pairs' of a first product, or a weighted second's tokens'). `ws`: the workspace it takes
/// (the scratch's, or the first products' own: `MoeScratch::up_ws`).
///
/// # Safety
/// As `MoeLayer::route`.
#[allow(clippy::too_many_arguments)]
unsafe fn moe_tp(
    lib: &Lib,
    st: &ExpertStack,
    e: i64,
    x: u64,
    t: i64,
    k: i64,
    first: bool,
    plan: u64,
    act: i64,
    wts: u64,
    ids: u64,
    y: u64,
    rows: usize,
    sc: &MoeScratch,
    ws: &Buf,
    s: Stream,
) -> Result<()> {
    // (a GPU's slice of each expert's rows: its work cut as the whole layer's call cuts it (its split of K by the whole expert's rows), so each row's sum is
    // the whole layer's, bit for bit)
    // (a development build's GLYD_ENGINE_MOE_WHOLE=0: cut as the call's own shape, the check's other arm)
    let whole = (if crate::tune!("GLYD_ENGINE_MOE_WHOLE").as_deref() == Some("0") { 0 } else { st.tp_rows as i64 }, 0);
    if st.placed > 0 {
        return lib.moe_placed(&st.pack, st.placed, e, x, t, k, first, plan, act, wts, ids, y, ws.ptr, ws.bytes, sc.done.ptr, s, whole);
    }
    if st.tp_rows == 0 {
        return lib.moe(&st.pack, e, x, t, k, first, plan, act, wts, ids, y, ws.ptr, ws.bytes, sc.done.ptr, s, whole);
    }
    let c = crate::dynamic::tp::comm().ok_or_else(|| crate::ffi::Error("experts sliced across GPUs, on a thread of no group of them".into()))?;
    // (the first product with the activation in it: this GPU holds its rows of the gate's half and the same of the up's (src/dynamic/experts.rs), so it
    // writes its slice of the activation's rows, half its rows wide, gathered into the activation's whole rows)
    let (mine, all) = if first && act != 0 { (st.rows / 2, st.tp_rows / 2) } else { (st.rows, st.tp_rows) };
    let tmp = c.temp(s, rows * mine * 2)?;
    lib.moe(&st.pack, e, x, t, k, first, plan, act, wts, ids, tmp, ws.ptr, ws.bytes, sc.done.ptr, s, whole)?;
    c.gather(s, tmp, rows, mine, y, all)
}

/// `MoeLayer::route` for a layer whose router is given apart from its experts (the Hummingbird layer's, src/moe_hb.rs): the router `router` [experts, router_hidden] bf16 and its selection bias and per-expert scale where there are
/// any, the experts and weights of `t` tokens from x [t, router_hidden] (rows `xs` elements apart) into the scratch's `ids` and `wts`.
///
/// # Safety
/// As `MoeLayer::route`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn route_with(
    c: &MoeCfg,
    router: &Buf,
    bias: Option<&Buf>,
    escale: Option<&Buf>,
    sc: &MoeScratch,
    s: Stream,
    x: u64,
    xs: usize,
    t: usize,
) -> Result<()> {
    if t > sc.max_tokens {
        return err(format!("{t} tokens, where the scratch is made for {}", sc.max_tokens));
    }
    if c.router.routers != 1 || c.router.zero > 0 {
        return err(format!(
            "{} routers whose scores add, or {} experts that are the identity: a layer's own fp32 product routes (`MoeLayer::route`), not one bf16 router",
            c.router.routers, c.router.zero
        ));
    }
    sc.k.logits(s, x, xs, router.ptr, sc.logits.ptr, t, c.experts, c.router_hidden)?;
    sc.k.select(s, sc.logits.ptr, bias.map_or(0, |b| b.ptr), escale.map_or(0, |b| b.ptr), sc.ids.ptr, sc.wts.ptr, t, c.experts, c.router.top_k, &c.router)
}

/// `route_with`'s choices from logits a caller has put in the scratch's `logits` (t rows): the experts and their weights into `ids` and `wts`.
///
/// # Safety
/// As `route_with`.
pub unsafe fn select_with(c: &MoeCfg, bias: Option<&Buf>, sc: &MoeScratch, s: Stream, t: usize) -> Result<()> {
    if t > sc.max_tokens {
        return err(format!("{t} tokens, where the scratch is made for {}", sc.max_tokens));
    }
    sc.k.select(s, sc.logits.ptr, bias.map_or(0, |b| b.ptr), 0, sc.ids.ptr, sc.wts.ptr, t, c.router.scored(c.experts), c.router.top_k, &c.router)
}

/// `MoeLayer::add_shared` for a layer whose shared expert is given apart from its experts: the shared expert's output for x [t, in] added into y [t, out], nothing where it has none.
///
/// # Safety
/// As `MoeLayer::route`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_shared_with(c: &MoeCfg, shared: Option<&Shared>, by: &dyn DenseBy, sc: &MoeScratch, s: Stream, x: u64, t: usize, y: u64) -> Result<()> {
    shared_mlp_with(c, shared, by, sc, (s, sc.room()), x, t)?;
    shared_add_with(shared, sc, s, t, y)
}

/// `MoeLayer::shared_mlp` for a shared expert given apart from its experts: its output for x [t, in] into the scratch (`so`, and its gate's logits where it has one), on `s` with the library's workspace and
/// counts `room` (the scratch's, `MoeScratch::room`, on the engine's stream).
///
/// # Safety
/// As `MoeLayer::route`.
pub unsafe fn shared_mlp_with(
    c: &MoeCfg,
    shared: Option<&Shared>,
    by: &dyn DenseBy,
    sc: &MoeScratch,
    (s, room): (Stream, Room),
    x: u64,
    t: usize,
) -> Result<()> {
    if t > sc.max_tokens {
        return err(format!("{t} tokens, where the scratch is made for {}", sc.max_tokens));
    }
    let Some(sx) = shared else { return Ok(()) };
    if t == 0 {
        return Ok(());
    }
    let (inp, act) = (sx.up.pack.cols as usize, sx.act_of(c.act));
    by.dense(&sx.up, x, t, sc.sg.ptr, room, s)?;
    let h = if c.act.gated() {
        sc.k.act(s, sc.sg.ptr, sc.sh.ptr, t, sx.inter, &act)?;
        sc.sh.ptr
    } else {
        sc.k.act(s, sc.sg.ptr, sc.sg.ptr, t, sx.inter, &act)?;
        sc.sg.ptr
    };
    by.dense(&sx.down, h, t, sc.so.ptr, room, s)?;
    if let Some(g) = &sx.gate {
        sc.k.logits(s, x, inp, g.ptr, sc.gate.ptr, t, 1, inp)?;
    }
    Ok(())
}

/// `MoeLayer::shared_add` for a shared expert given apart from its experts: y [t, out] += its output (`shared_mlp_with`'s), times its gate where it has one.
///
/// # Safety
/// As `MoeLayer::route`.
pub unsafe fn shared_add_with(shared: Option<&Shared>, sc: &MoeScratch, s: Stream, t: usize, y: u64) -> Result<()> {
    if t > sc.max_tokens {
        return err(format!("{t} tokens, where the scratch is made for {}", sc.max_tokens));
    }
    let Some(sx) = shared else { return Ok(()) };
    if t == 0 {
        return Ok(());
    }
    sc.k.add(s, y, sc.so.ptr, sx.gate.as_ref().map_or(0, |_| sc.gate.ptr), sx.scale, t, sx.down.whole_rows())
}

/// The buffers the layers' calls work in, for up to `max_tokens` tokens a call: one set for all the layers of a model (a layer's calls follow each other on the stream), sized by the largest of them, with the kernels
/// and the library's workspace and counters. The stages' results stay in it until the next call: a check or a profile reads them.
pub struct MoeScratch {
    k: MoeKern,
    pub max_tokens: usize,
    /// logits [tokens, experts] fp32
    pub logits: Buf,
    /// the chosen experts [tokens, k] int64 and their weights [tokens, k] fp32
    pub ids: Buf,
    pub wts: Buf,
    /// the plan of `Lib::moe_way`, int32 [2 + 2 experts + pairs]
    pub plan: Buf,
    /// the ids a plan is made of where they are not the router's (`MoeLayer::experts_via`), int64 [tokens, k]
    pub way: Buf,
    /// the first product's rows in the plan's order: [pairs, inter] where the activation is fused into it or is relu squared (applied in place), else [pairs, 2 inter]
    pub a: Buf,
    /// the activation's rows [pairs, inter] where it is a kernel's and not in place (`MoeLayer::rows` says which of the two holds the intermediate rows)
    pub h: Buf,
    /// each pair's row in the plan's order, int32 [pairs] (the FP8 experts' sum)
    pub inv: Buf,
    ws: Buf,
    done: Buf,
    /// The experts in one launch, and the board it takes its work from (`experts_core::board_ints`)
    core: ExpertsCore,
    board: Buf,
    /// The experts of a round of replies in one launch on Hopper (which takes its work from `board` too), and whether the calls from now on may have its bits (`may_tile`)
    tiled: ExpertsTile,
    tile: std::cell::Cell<bool>,
    /// The experts of a pass of many rows on Hopper, and the tiles they take a plan's pairs in (`experts_hopper::tile_bytes`)
    hopper: ExpertsHopper,
    tiles: Buf,
    /// The first products' workspace where a layer's experts are in the expert cache (`MoeLayer::cache`, a second matrix in a block layout): a call computed in waves keeps the sums of its earlier waves in `ws` (the
    /// weighted second product's rows, fp32), where a first product whose K is split over blocks (a call of few pairs: a decode step's) would write its parts.
    ws1: Option<Buf>,
    /// The exchange of the pairs' rows between a group's GPUs, where they hold the experts whole (`widen`).
    wide: Option<crate::dynamic::wide::Room>,
    // the sparse second product (`moe_rows`): its kernels and the partial sums of its blocks
    rk: RowsKern,
    pub part: Buf,
    /// fp32 [tokens, hidden] for up to `CPU_TOKENS` tokens: the sums that the host made of the pairs of experts it computed (the expert cache's), added to the routed sum
    pub cpu: Buf,
    // the hummingbird experts' (src/moe_hbg.rs): the kernels, the tokens' rotated inputs [tokens, width] fp32, the second product's parts [pairs, width] fp32 and the pairs' rows rotated back [pairs, width] bf16 (Muse Spark's), all in the plan's order
    hbk: Option<HbgKern>,
    pub hb_xr: Buf,
    pub hb_part: Buf,
    pub hb_rows: Buf,
    // the shared expert: its first product, its activation, its second product, its gate's logits
    pub(crate) sg: Buf,
    sh: Buf,
    so: Buf,
    gate: Buf,
    /// the shared expert's products beside the routed experts' (`forward_weighed`'s calls of up to `BESIDE_TOKENS` tokens), where the layers have one
    beside: Option<Beside>,
}

/// Tokens a call has at most for `forward_weighed` to run its shared expert beside its routed experts (a decode step's, or a draft's few): past them the GPU is full anyway.
pub const BESIDE_TOKENS: usize = 64;

/// A second stream for the shared expert's products, the events that fork it from the engine's stream and join it back, and its own workspace and counters for the
/// library (the routed experts' products use the scratch's at the same time). Fork and join are graph edges in a capture.
struct Beside {
    side: crate::dev::Side,
    fork: crate::dev::Ev,
    join: crate::dev::Ev,
    ws: Buf,
    done: Buf,
}

/// What a layer asks of the scratch: its config and its shared expert's intermediate size, input and output widths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub cfg: MoeCfg,
    pub twelve: bool,
    pub shared: Option<(usize, usize, usize)>,
    /// a single expert's first product runs (`MoeLayer::expert_up`)
    pub expert_rows: usize,
    /// the second matrix is in a row layout (`Down::Rows`): the sparse product, not the library's
    pub sparse: bool,
    /// the GPUs the experts' and shared expert's rows are sliced across (src/dynamic/tp.rs; 1: none): the products' rows are theirs over this
    pub slice: usize,
    /// the width of the rows of hummingbird experts (src/moe_hbg.rs: their products are kernels of their own, not the library's: the first product's rows are never fused with the activation, and the scratch holds the rotated inputs and
    /// the parts); 0: the experts are in another format
    pub hb: usize,
    /// the experts in the FP8 format (`MoeLayer::new_f8`): their second product's rows go where the first's were, so the scratch holds a pair's row of the wider of the two
    pub f8: bool,
    /// the experts' outputs each normed by a weight of their own (`MoeLayer::forward_out_normed`): the first product's rows, the activation's in their own, the second
    /// product's unweighted where the first's were, so the scratch holds a pair's row of the wider of the first and the layer's width
    pub out_norm: bool,
}

/// The scratch's buffers in bytes, and the library's calls whose workspace it must hold (asked for every count of tokens): the largest of what the layers ask, not their sum.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub logits: usize,
    pub pairs: usize,
    pub plan: usize,
    pub a: usize,
    pub h: usize,
    pub sg: usize,
    pub sh: usize,
    pub so: usize,
    /// the sparse second product's partial sums (`RowsKern::part_bytes`)
    pub part: usize,
    /// the sums that the host makes of the pairs of experts it computes, fp32 for up to `CPU_TOKENS` tokens (src/offload.rs)
    pub cpu: usize,
    /// the hummingbird experts': the rotated inputs (fp32), the second product's parts (fp32) and the pairs' rows rotated back (bf16)
    pub hb_xr: usize,
    pub hb_part: usize,
    pub hb_rows: usize,
    pub units: usize,
    /// the board of the experts in one launch (`experts_core::board_ints`)
    pub board: usize,
    /// the tiles of the experts on Hopper (`experts_hopper::tile_bytes`)
    pub tiles: usize,
    /// (twelve, experts, rows, cols, k, act, weighted) of the grouped products; (twelve, rows, cols) of the dense ones
    pub grouped: Vec<[i64; 7]>,
    pub dense: Vec<[i64; 3]>,
}

/// The first of each kind among `keys`, in order: the layers one scratch is made for, a layer of each shape once (a model's layers are alike in most
/// families and the first is all of them; Ling's differ by layer, a SwiGLU limit on some: `Dyn::new`).
pub fn first_of_each<T: PartialEq>(keys: &[T]) -> Vec<usize> {
    (0..keys.len()).filter(|&i| !keys[..i].contains(&keys[i])).collect()
}

/// The bytes a pair of a layer of `shape` takes of the scratch's `a` (the first product's rows, or the activation's where the product applies it) and of
/// its `h` (the activation's rows where a kernel of its own writes them; 0: it has none).
fn pair_bytes(sh: &Shape) -> (usize, usize) {
    let c = &sh.cfg;
    // (experts normed by their own weights: the first product unfused, the activation's rows its own, the second product's rows where the first's were)
    if sh.out_norm {
        return (c.up_rows().max(c.hidden) * 2, c.inter * 2);
    }
    // (hummingbird's and the FP8 experts' first product writes the rows the activation's kernel reads, whatever the activation)
    let fused = if sh.hb > 0 || sh.f8 { 0 } else { c.fused() };
    let a = if fused != 0 {
        c.inter
    } else if sh.f8 {
        c.up_rows().max(c.hidden)
    } else {
        c.up_rows()
    };
    (a * 2, if c.act.gated() && fused == 0 { c.inter * 2 } else { 0 })
}

impl Sizes {
    pub fn of(shapes: &[Shape], max_tokens: usize) -> Sizes {
        let mut z = Sizes { sg: 16, sh: 16, so: 16, h: 16, units: 1 << 18, ..Sizes::default() }; // (the counters of the dense products too: 1 << 18, as the engine's)
        for sh in shapes {
            let c = &sh.cfg;
            // (hummingbird's and the FP8 experts' first product writes the rows the activation's kernel reads, whatever the activation; and the experts normed
            // by their own weights', whose second product writes each pair's row unweighted)
            let (hb, fused) = (sh.hb > 0, if sh.hb > 0 || sh.f8 || sh.out_norm { 0 } else { sh.cfg.fused() });
            let weighted = if sh.out_norm { 0 } else { 1 };
            let pairs = max_tokens * c.router.top_k;
            // (the router's logits of every expert it scores: those that are the identity too)
            z.logits = z.logits.max(max_tokens * c.router.scored(c.experts) * c.router.routers.max(1) * 4);
            z.pairs = z.pairs.max(pairs);
            z.plan = z.plan.max((2 + 2 * c.experts + pairs) * 4);
            let (a, h) = pair_bytes(sh);
            (z.a, z.h) = (z.a.max(pairs * a), z.h.max(pairs * h));
            // (any count of tokens where the experts have a launch for it, else the counts a round of replies has: `experts_tile`)
            if !hb && !sh.f8 && sh.slice <= 1 {
                let most = if fused != 0 && !sh.sparse { max_tokens } else { max_tokens.min(experts_tile::MOST) };
                z.board = z.board.max(experts_core::board_ints(most, c.router.top_k, c.hidden) * 4);
            }
            if sh.sparse {
                z.part = z.part.max(RowsKern::part_bytes(pairs, c.hidden));
            }
            if !hb && sh.slice <= 1 {
                z.tiles = z.tiles.max(experts_hopper::tile_bytes(c.experts, pairs));
            }
            if hb {
                z.hb_xr = z.hb_xr.max(crate::moe_hbg::xr_bytes(max_tokens, sh.hb));
                z.hb_part = z.hb_part.max(crate::moe_hbg::part_bytes(pairs, sh.hb));
                z.hb_rows = z.hb_rows.max(crate::moe_hbg::rows_bytes(pairs, sh.hb));
            }
            z.cpu = z.cpu.max(max_tokens.min(CPU_TOKENS) * c.hidden * 4);
            // (the second product is the library's unless it is sparse)
            let sl = sh.slice.max(1);
            for (rows, cols, act, weighted) in [(c.up_rows() / sl, c.hidden, fused, 0), (c.hidden / sl, c.inter, 0, weighted)].into_iter().take(if hb {
                0
            } else if sh.sparse {
                1
            } else {
                2
            }) {
                let key = [sh.twelve as i64, c.experts as i64, rows as i64, cols as i64, c.router.top_k as i64, act, weighted];
                if !z.grouped.contains(&key) {
                    z.grouped.push(key);
                }
                z.units = z.units.max((if act != 0 { rows / 128 } else { rows / 64 }) * c.experts.min(pairs));
            }
            // (the library's single-expert product is not asked of experts the library does not hold)
            let mut dense = if hb { Vec::new() } else { vec![[sh.twelve as i64, sh.expert_rows as i64, c.hidden as i64]] };
            if let Some((inter, inp, out)) = sh.shared {
                let rows = if c.act.gated() { 2 * inter } else { inter };
                // (whole and sliced both: the shared expert's matrices are sliced where they are big enough, the experts' stacks where theirs are)
                for sl in [1, sl] {
                    dense.extend([[sh.twelve as i64, (rows / sl) as i64, inp as i64], [sh.twelve as i64, (out / sl) as i64, inter as i64]]);
                }
                (z.sg, z.sh, z.so) = (z.sg.max(max_tokens * rows * 2), z.sh.max(max_tokens * inter * 2), z.so.max(max_tokens * out * 2));
            }
            for d in dense {
                if !z.dense.contains(&d) {
                    z.dense.push(d);
                }
            }
        }
        z
    }
}

impl MoeScratch {
    /// Whether the calls from now on may give a row other bits by how many rows come beside it: the one launch of a round of replies on Hopper (`experts_tile`) and the products of a pass of many rows on Hopper
    /// (`experts_hopper::many`), the router's logits too. Not until this is said, and never where every row is to have the bits it has alone.
    pub fn may_tile(&self, on: bool) {
        self.tile.set(on);
        self.k.many.set(on);
    }

    /// Where a second product in a block layout leaves the pairs' weighted sums, a pair at its place among the rows' choices (`MoeLayer::rows_sum` adds them up).
    #[cfg(feature = "dev")]
    pub(crate) fn weighted(&self) -> &Buf {
        &self.ws
    }

    /// The library's workspace and counts on the engine's own stream.
    pub(crate) fn room(&self) -> Room<'_> {
        (&self.ws, &self.done)
    }

    /// The workspace a first product takes: its own where the scratch has one (`ws1`: a layer in the expert cache), else the scratch's.
    fn up_ws(&self) -> &Buf {
        self.ws1.as_ref().unwrap_or(&self.ws)
    }

    /// The scratch for `layers` and calls of up to `max_tokens` tokens: the library's workspace asked for every count of tokens up to it (it is not monotonic in it), for each distinct shape of the layers' products.
    pub fn new(dev: &Dev, lib: &Lib, layers: &[&MoeLayer], max_tokens: usize) -> Result<MoeScratch> {
        if layers.is_empty() || max_tokens == 0 {
            return err("a scratch for no layer or no tokens");
        }
        let shapes: Vec<Shape> = layers.iter().map(|l| l.shape()).collect();
        let (mut f8, mut beside) = (0, 0);
        for l in layers {
            if let Some(f) = &l.f8 {
                f8 = f8.max(f.up.moe_workspace(lib, f.experts, max_tokens, l.cfg.router.top_k)?).max(f.down.moe_workspace(
                    lib,
                    f.experts,
                    max_tokens,
                    l.cfg.router.top_k,
                )?);
            }
            if let Some((u, d)) = &l.shared8 {
                for m in 1..=max_tokens.min(64) {
                    f8 = f8.max(u.workspace(lib, m)?).max(d.workspace(lib, m)?);
                }
            }
            // (the release's layers, `forward_weighed`'s: their shared expert's products at up to BESIDE_TOKENS tokens)
            if let (Some(sx), Act::SwiGlu { limit: Some(_) }, Down::Block(_)) = (&l.shared, l.cfg.act, &l.w.down) {
                for m in 1..=max_tokens.min(BESIDE_TOKENS) {
                    beside = beside.max(match &l.shared8 {
                        Some((u, d)) => u.workspace(lib, m)?.max(d.workspace(lib, m)?),
                        None => lib.linear_workspace(sx.up.pack.is_twelve(), sx.up.pack.rows, sx.up.pack.cols, m as i64)?.max(lib.linear_workspace(
                            sx.down.pack.is_twelve(),
                            sx.down.pack.rows,
                            sx.down.pack.cols,
                            m as i64,
                        )?),
                    });
                }
                if crate::dynamic::exact() {
                    for p in [&sx.up, &sx.down] {
                        beside = beside.max(crate::fold::even_room(p.whole_rows(), p.pack.cols as usize));
                    }
                }
            }
        }
        let mut sc = MoeScratch::sized(dev, lib, &shapes, max_tokens, f8)?;
        if layers.iter().any(|l| l.cache.is_some() && matches!(l.w.down, Down::Block(_))) {
            let mut need = 0;
            for t in 1..=max_tokens as i64 {
                for g in Sizes::of(&shapes, max_tokens).grouped.iter().filter(|g| g[6] == 0) {
                    // (with and without the activation: the release's layers ask for the plain product of a stack whose config fuses it)
                    need = need.max(lib.moe_workspace(g[0] != 0, g[1], g[2], g[3], t, g[4], g[5], false)?).max(lib.moe_workspace(
                        g[0] != 0,
                        g[1],
                        g[2],
                        g[3],
                        t,
                        g[4],
                        0,
                        false,
                    )?);
                }
            }
            sc.ws1 = Some(Buf::zeroed(need.max(16))?);
        }
        // (a development build's GLYD_MOE_BESIDE=0: the shared expert after the routed ones, on the engine's stream)
        if layers.iter().any(|l| l.shared.is_some() && matches!((l.cfg.act, &l.w.down), (Act::SwiGlu { limit: Some(_) }, Down::Block(_))))
            && crate::tune!("GLYD_MOE_BESIDE").as_deref() != Some("0")
        {
            sc.beside = Some(Beside {
                side: crate::dev::Side::new()?,
                fork: crate::dev::Ev::new()?,
                join: crate::dev::Ev::new()?,
                ws: Buf::zeroed(beside.max(16))?,
                done: Buf::zeroed(4 << 18)?,
            });
        }
        Ok(sc)
    }

    /// The scratch for layers of the given shapes (what `new` makes of its layers': a layer whose weights are held apart from a `MoeLayer`, the Hummingbird layer, asks for its own).
    pub fn for_shapes(dev: &Dev, lib: &Lib, shapes: &[Shape], max_tokens: usize) -> Result<MoeScratch> {
        MoeScratch::sized(dev, lib, shapes, max_tokens, 0)
    }

    /// The scratch with room for the exchange of `layers`' pairs' rows across `n` GPUs, where a group holds their experts whole.
    pub(crate) fn widen(&mut self, layers: &[&MoeLayer], n: usize) -> Result<()> {
        let of = || layers.iter().filter(|l| l.wide.is_some());
        let Some(k) = of().map(|l| l.cfg.router.top_k).max() else { return Ok(()) };
        for l in of() {
            l.rows_shape(self, self.max_tokens)?;
        }
        self.wide = Some(crate::dynamic::wide::Room::new(self.max_tokens * k, n)?);
        Ok(())
    }

    /// `for_shapes` with at least `ws` bytes of workspace (the FP8 experts' products').
    fn sized(dev: &Dev, lib: &Lib, shapes: &[Shape], max_tokens: usize, ws: usize) -> Result<MoeScratch> {
        if shapes.is_empty() || max_tokens == 0 {
            return err("a scratch for no layer or no tokens");
        }
        let z = Sizes::of(shapes, max_tokens);
        let mut need = ws;
        for t in 1..=max_tokens as i64 {
            for g in &z.grouped {
                need = need.max(lib.moe_workspace(g[0] != 0, g[1], g[2], g[3], t, g[4], g[5], g[6] != 0)?);
            }
            // (in either layout: the shared expert's matrices may be in another than the experts' stacks, the 12-bit one on an HBM GPU)
            for d in &z.dense {
                need = need.max(lib.linear_workspace(false, d[1], d[2], t)?).max(lib.linear_workspace(true, d[1], d[2], t)?);
            }
        }
        // (exact replies: `linear_tp`'s products cut alike in every row block)
        if crate::dynamic::exact() {
            need = z.dense.iter().map(|d| crate::fold::even_room(d[1] as usize, d[2] as usize)).fold(need, usize::max);
        }
        Ok(MoeScratch {
            k: MoeKern::load(dev)?,
            max_tokens,
            logits: Buf::new(z.logits)?,
            // (whole vectors of 16 bytes: a group's GPUs show each other their choices by such)
            ids: Buf::new((z.pairs * 8).next_multiple_of(16))?,
            wts: Buf::new(z.pairs * 4)?,
            plan: Buf::new(z.plan)?,
            way: Buf::new(z.pairs * 8)?,
            a: Buf::new(z.a)?,
            h: Buf::new(z.h)?,
            inv: Buf::new(z.pairs * 4)?,
            ws: Buf::zeroed(need.max(16))?,
            done: Buf::zeroed(z.units * 4)?,
            core: ExpertsCore::load()?,
            board: Buf::new(z.board.max(16))?,
            tiled: ExpertsTile::load(dev)?,
            tile: Default::default(),
            hopper: ExpertsHopper::load(dev)?,
            tiles: Buf::new(z.tiles.max(16))?,
            rk: RowsKern::load(dev)?,
            part: Buf::new(z.part.max(16))?,
            cpu: Buf::new(z.cpu.max(16))?,
            hbk: if shapes.iter().any(|sh| sh.hb > 0) { Some(HbgKern::load(dev)?) } else { None },
            hb_xr: Buf::new(z.hb_xr.max(16))?,
            hb_part: Buf::new(z.hb_part.max(16))?,
            hb_rows: Buf::new(z.hb_rows.max(16))?,
            sg: Buf::new(z.sg)?,
            sh: Buf::new(z.sh)?,
            so: Buf::new(z.so)?,
            gate: Buf::new(max_tokens * 4)?,
            beside: None,
            ws1: None,
            wide: None,
        })
    }

    /// A scratch for the router and the expert cache's calls alone (a codebook block's, whose products have buffers of their own): the logits, the choices and their ids for calls of up to `max_tokens` tokens, the host's
    /// sums for `CPU_TOKENS` of them; nothing for the library's products.
    pub fn routing(dev: &Dev, experts: usize, top_k: usize, hidden: usize, max_tokens: usize) -> Result<MoeScratch> {
        if max_tokens == 0 {
            return err("a scratch for no tokens");
        }
        let pairs = max_tokens * top_k;
        Ok(MoeScratch {
            k: MoeKern::load(dev)?,
            max_tokens,
            logits: Buf::new(max_tokens * experts * 4)?,
            ids: Buf::new(pairs * 8)?,
            wts: Buf::new(pairs * 4)?,
            plan: Buf::new((2 + 2 * experts + pairs) * 4)?,
            way: Buf::new(pairs * 8)?,
            a: Buf::new(16)?,
            h: Buf::new(16)?,
            inv: Buf::new(pairs * 4)?,
            ws: Buf::zeroed(16)?,
            done: Buf::zeroed(16)?,
            core: ExpertsCore::load()?,
            board: Buf::new(16)?,
            tiled: ExpertsTile::load(dev)?,
            tile: Default::default(),
            hopper: ExpertsHopper::load(dev)?,
            tiles: Buf::new(16)?,
            rk: RowsKern::load(dev)?,
            part: Buf::new(16)?,
            cpu: Buf::new(max_tokens.min(CPU_TOKENS) * hidden * 4)?,
            hbk: None,
            hb_xr: Buf::new(16)?,
            hb_part: Buf::new(16)?,
            hb_rows: Buf::new(16)?,
            sg: Buf::new(16)?,
            sh: Buf::new(16)?,
            so: Buf::new(16)?,
            gate: Buf::new(max_tokens * 4)?,
            beside: None,
            ws1: None,
            wide: None,
        })
    }

    /// Device bytes of the scratch.
    pub fn bytes(&self) -> usize {
        [
            &self.logits,
            &self.ids,
            &self.wts,
            &self.plan,
            &self.way,
            &self.a,
            &self.h,
            &self.ws,
            &self.done,
            &self.board,
            &self.tiles,
            &self.part,
            &self.cpu,
            &self.hb_xr,
            &self.hb_part,
            &self.hb_rows,
            &self.sg,
            &self.sh,
            &self.so,
            &self.gate,
        ]
        .iter()
        .map(|b| b.bytes)
        .sum::<usize>()
            + self.wide.as_ref().map_or(0, crate::dynamic::wide::Room::bytes)
            + self.beside.as_ref().map_or(0, |b| b.ws.bytes + b.done.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glyd_gpu::pack::{pack_int4, pack_int5, pack_int6};

    const SRC: &str = include_str!("../kernels/moe.cu");
    const LIBRARY: &str = include_str!("../../gpu/glyd_gpu.cu");

    /// The four models' layers: their configs pass `check`, and the activation is fused into the first product where the library applies it.
    #[test]
    fn the_four_models_layers() {
        // Qwen3.6-35B-A3B: 8 of 256, hidden 2048, intermediate 512, softmax
        let qwen = MoeCfg { experts: 256, router_hidden: 2048, hidden: 2048, inter: 512, router: Router::softmax(8), act: Act::SwiGlu { limit: None } };
        // Gemma-4-26B-A4B: 8 of 128, hidden 2816, intermediate 704, GELU
        let gemma = MoeCfg { experts: 128, router_hidden: 2816, hidden: 2816, inter: 704, router: Router::softmax(8), act: Act::GeGlu };
        // GLM-5.3-Flash: 8 of 288, hidden 4096, intermediate 2048, sigmoid x 2.5, SwiGLU clamped at 10
        let glm =
            MoeCfg { experts: 288, router_hidden: 4096, hidden: 4096, inter: 2048, router: Router::sigmoid(8, 2.5), act: Act::SwiGlu { limit: Some(10.0) } };
        // Nemotron 3 Super: 22 of 512, the router over 4096, the experts over a latent of 1024, intermediate 2688, sigmoid x 5, relu squared without a gate
        let nemo = MoeCfg { experts: 512, router_hidden: 4096, hidden: 1024, inter: 2688, router: Router::sigmoid(22, 5.0), act: Act::Relu2 };
        for c in [qwen, gemma, glm, nemo] {
            c.check().unwrap();
        }
        assert_eq!((qwen.fused(), gemma.fused(), glm.fused(), nemo.fused()), (1, 2, 0, 0));
        assert_eq!((qwen.up_rows(), gemma.up_rows(), glm.up_rows(), nemo.up_rows()), (1024, 1408, 4096, 2688));
        assert_eq!(qwen.router.flags(), FLAG_RENORM | FLAG_BF16);
        assert_eq!(glm.router.flags(), FLAG_SIGMOID | FLAG_RENORM);
        // an intermediate size that is not a multiple of 64 cannot be fused (the gate's half must be rows of 64): the activation is a kernel's
        assert_eq!(MoeCfg { inter: 480, ..qwen }.fused(), 0);
    }

    #[test]
    fn shapes_the_products_do_not_take_are_refused() {
        let ok = MoeCfg { experts: 128, router_hidden: 512, hidden: 512, inter: 256, router: Router::softmax(8), act: Act::SwiGlu { limit: None } };
        ok.check().unwrap();
        let bad = |c: MoeCfg, why: &str| {
            let e = c.check().unwrap_err().to_string();
            assert!(e.contains(why), "{e} does not say {why:?}");
        };
        bad(MoeCfg { experts: 0, ..ok }, "0 experts");
        bad(MoeCfg { experts: 2561, ..ok }, "2561 experts");
        MoeCfg { experts: 2560, ..ok }.check().unwrap(); // (Intern-S2-Mobius's banks: moe_select80)
        bad(MoeCfg { router: Router::softmax(0), ..ok }, "0 experts a token");
        bad(MoeCfg { router: Router::softmax(33), ..ok }, "33 experts a token");
        bad(MoeCfg { experts: 4, router: Router::softmax(5), ..ok }, "5 experts a token of 4");
        bad(MoeCfg { router_hidden: 100, ..ok }, "divisible by 8");
        bad(MoeCfg { hidden: 500, ..ok }, "divisible by 64");
        bad(MoeCfg { inter: 100, ..ok }, "columns divisible by 32");
        // relu squared has no gate: its rows are the intermediate size, which must itself be a multiple of 64
        bad(MoeCfg { inter: 96, act: Act::Relu2, ..ok }, "divisible by 64");
        bad(MoeCfg { act: Act::SwiGlu { limit: Some(0.0) }, ..ok }, "clamp");
        MoeCfg { inter: 96, ..ok }.check().unwrap(); // (gated: 192 rows)
    }

    /// The select kernel by the number of experts (256, 512, 1,024, 2,560 a lane's 8, 16, 32, 80 registers a step).
    #[test]
    fn the_select_kernel_by_experts() {
        for (e, i) in [(1, 0), (128, 0), (256, 0), (257, 1), (288, 1), (512, 1), (513, 2), (1024, 2), (1025, 3), (2048, 3), (2560, 3)] {
            assert_eq!(select_index(e).unwrap(), i, "{e} experts");
        }
        assert!(select_index(0).is_err() && select_index(2561).is_err());
        // (each kernel's lanes hold its experts: 32 lanes of N registers, N the kernel's name's number)
        for (i, n) in [8, 16, 32, 80].into_iter().enumerate() {
            let most = (1..=MAX_EXPERTS).rev().find(|&e| select_index(e).ok() == Some(i)).unwrap();
            assert_eq!(most, 32 * n, "moe_select{n}");
            assert!(SRC.contains(&format!("moe_select{n}(")) && SRC.contains(&format!("moe_select_t<{n}>(")), "moe_select{n} in kernels/moe.cu");
            assert!(SRC.contains(&format!("moe_choose{n}(")) && SRC.contains(&format!("moe_select_t<{n}, true>(")), "moe_choose{n} in kernels/moe.cu");
        }
    }

    fn weights_of(n: usize, seed: u64) -> Vec<u16> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let v = ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.06;
                ((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16) as u16
            })
            .collect()
    }

    /// E packs of [rows, cols] end to end are the pack of the E matrices stacked, byte for byte, in the three block layouts (the library's grouped products and a cache of single experts read the same bytes); and an
    /// expert's strides are the bytes of its own pack.
    #[test]
    fn experts_end_to_end_are_the_stacked_pack() {
        let (e, rows, cols) = (3usize, 128usize, 96usize);
        let w = weights_of(e * rows * cols, 7);
        type Pack = fn(&[u16], usize, usize) -> Option<Tiered>;
        for (tag, pack) in [(INT6_TAG, pack_int6 as Pack), (INT5_TAG, pack_int5 as Pack), (INT4_TAG, pack_int4 as Pack)] {
            let each: Vec<Tiered> = (0..e).map(|i| pack(&w[i * rows * cols..(i + 1) * rows * cols], rows, cols).unwrap()).collect();
            let stacked = pack(&w, e * rows, cols).unwrap();
            let j = Joined::of(&each.iter().collect::<Vec<_>>()).unwrap();
            assert_eq!((j.tag, j.experts, j.rows, j.cols), (tag, e, rows, cols));
            assert_eq!(j.data, stacked.data, "tag {tag}: the codes");
            assert_eq!(j.scales, stacked.blocks, "tag {tag}: the scales");
            let (db, sb) = expert_strides(tag, rows, cols).unwrap();
            assert_eq!((db as usize, sb as usize), (each[0].data.len(), each[0].blocks.len()));
            let s = Joined::stacked(&stacked, e).unwrap();
            assert_eq!((s.data, s.scales, s.rows), (j.data, j.scales, rows));
        }
    }

    #[test]
    fn packs_that_are_not_one_layout_and_shape_are_refused() {
        let (rows, cols) = (64usize, 64usize);
        let w = weights_of(2 * rows * cols, 3);
        let a = pack_int5(&w[..rows * cols], rows, cols).unwrap();
        let b = pack_int6(&w[rows * cols..], rows, cols).unwrap();
        assert!(Joined::of(&[&a, &b]).is_err(), "Int5 and Int6 packs together");
        let four = pack_int4(&w[..rows * cols], rows, cols).unwrap();
        assert!(Joined::of(&[&four, &a]).is_err() && Joined::of(&[&four, &four]).is_ok(), "Int4 packs alone");
        let c = pack_int5(&w[..32 * 64 * 2], 64, 64).unwrap();
        let d = pack_int5(&w[..64 * 32], 64, 32).unwrap();
        assert!(Joined::of(&[&c, &d]).is_err(), "two shapes");
        assert!(Joined::of(&[]).is_err());
        assert!(Joined::stacked(&a, 3).is_err() && Joined::stacked(&a, 2).is_err(), "a pack that is not 3 or 2 experts' of that shape");
        // the tiered layout holds its steps in blocks of any length: its experts are not at strides
        assert!(expert_strides(2, 64, 64).is_err());
        assert!(expert_strides(INT5_TAG, 100, 64).is_err() && expert_strides(INT5_TAG, 64, 48).is_err());
        assert!(
            expert_strides(INT4_TAG, 100, 64).is_err()
                && expert_strides(INT4_TAG, 64, 48).is_err()
                && expert_strides(glyd_gpu::pack::INT3_TAG, 64, 64).is_err(),
            "the three-bit layout is not held yet"
        );
    }

    /// The library's grouped products take the layouts this table holds: `glyd_gpu_mma_moe` (the products) and `glyd_gpu_mma_moe_unpack` (the experts back to bf16) each dispatch on every tag `block_step_bytes` knows
    /// (a tag the table took and the library did not would be an error on the GPU alone), and on no block layout it does not (the library's three-bit layout is not in the grouped products yet).
    #[test]
    fn the_librarys_grouped_products_take_the_layouts_of_the_table() {
        let body = |head: &str| -> &str {
            let at = LIBRARY.find(head).unwrap_or_else(|| panic!("no {head} in the library"));
            &LIBRARY[at..at + LIBRARY[at..].find("\n}\n").expect("the function's end")]
        };
        for head in ["GLYD_GPU_INTERNAL int glyd_gpu_mma_moe_as(", "GLYD_GPU_INTERNAL int glyd_gpu_mma_moe_unpack("] {
            let f = body(head);
            for (tag, bits) in [(INT6_TAG, 6), (INT5_TAG, 5), (INT4_TAG, 4), (glyd_gpu::pack::INT3_TAG, 3)] {
                let held = block_step_bytes(tag).is_some();
                assert_eq!(f.contains(&format!("int{bits}_words(tiers, K, data, blocks, bad)")), held, "{head} and the {bits}-bit layout");
                assert_eq!(f.contains(&format!("Int{bits}{{data, blocks}}")), held, "{head} and the {bits}-bit layout");
            }
            assert!(
                block_step_bytes(FP4_TAG).is_some() && f.contains("fp4_words(tiers, K, data, blocks, bad)") && f.contains("Fp4{data, blocks}"),
                "{head} and the FP4 layout"
            );
            assert!(
                block_step_bytes(FP4R_TAG).is_some() && f.contains("fp4r_words(tiers, K, data, blocks, bad)") && f.contains("fp4r_fmt(data, blocks, K)"),
                "{head} and the FP4 layout with packed scales"
            );
        }
    }

    /// Room for fewer experts than a layer has (the expert cache's places) is asked for what the stacks hold: places for 1 to all of the layer's experts, in the layout the words name, of a shape the layouts take.
    #[test]
    fn places_are_refused_what_they_cannot_hold() {
        let words = [INT5_TAG << 24, 0, 0];
        let why = |r: Result<ExpertStack>| r.err().expect("refused").to_string();
        assert!(why(ExpertStack::pooled(INT5_TAG, words, 8, 0, 128, 96)).contains("room for 0 experts standing for 8"));
        assert!(why(ExpertStack::pooled(INT5_TAG, words, 8, 9, 128, 96)).contains("room for 9 experts standing for 8"));
        assert!(why(ExpertStack::pooled(INT6_TAG, words, 8, 4, 128, 96)).contains("layout of tag"));
        assert!(why(ExpertStack::pooled(INT5_TAG, words, 8, 4, 100, 96)).contains("divisible by 64"));
        assert!(why(ExpertStack::pooled(2, words, 8, 4, 128, 96)).contains("block layouts"));
    }

    /// What the Rust side names in the kernels' source is there: each kernel, and the flags and modes it passes (a name a kernel lost, or a constant that moved, would show on the GPU alone).
    #[test]
    fn kernels_and_constants_are_in_the_source() {
        for name in [
            "moe_block_choice",
            "moe_logits",
            "moe_select8",
            "moe_select16",
            "moe_select32",
            "moe_select80",
            "moe_choose8",
            "moe_choose80",
            "moe_add",
            "moe_sum_host",
        ] {
            assert!(
                SRC.contains(&format!("extern \"C\" __global__ void {name}(")) || SRC.contains(&format!(") {name}(")),
                "no kernel {name} in kernels/moe.cu"
            );
        }
        let define = |n: &str| -> Option<i32> {
            SRC.lines().find_map(|l| l.strip_prefix(&format!("#define {n} "))).and_then(|v| v.split_whitespace().next()).and_then(|v| v.parse().ok())
        };
        for (n, v) in [
            ("MOE_SIGMOID", FLAG_SIGMOID),
            ("MOE_RENORM", FLAG_RENORM),
            ("MOE_BF16", FLAG_BF16),
            ("MOE_SQRTSP", FLAG_SQRTSP),
            ("MOE_TWO", FLAG_TWO),
            ("MOE_CHOSEN", FLAG_CHOSEN),
            ("MOE_LBIAS", FLAG_LBIAS),
            ("MOE_GZERO", FLAG_GZERO),
            ("MOE_WBF16", FLAG_WBF16),
            ("MOE_GROUPS_SHIFT", GROUPS_SHIFT),
            ("MOE_KEEP_SHIFT", KEEP_SHIFT),
        ] {
            assert_eq!(define(n), Some(v), "{n}");
        }
        // the select kernels' registers a lane hold the experts they are chosen for
        assert!(SRC.contains("moe_select_t<8>") && SRC.contains("moe_select_t<16>") && SRC.contains("moe_select_t<32>"));
    }

    /// Layers of one model that differ (Ling's: a SwiGLU limit on the last layers' activated gate, none on the first's) ask different rooms of the one
    /// scratch: a layer without a limit has its activation in its first product and no rows for an activation's kernel, a layer with one has its first
    /// product's gate and up rows and the activation's beside them. A scratch for the first layer alone holds neither of the second's; one for a layer of
    /// each shape (`first_of_each`) holds both.
    #[test]
    fn a_scratch_holds_every_shape_of_layers_that_differ() {
        let plain = Shape {
            cfg: MoeCfg {
                experts: 16,
                router_hidden: 256,
                hidden: 256,
                inter: 128,
                router: Router { groups: Some((4, 2)), ..Router::sigmoid(4, 2.5) },
                act: Act::SwiGlu { limit: None },
            },
            twelve: false,
            shared: Some((128, 256, 256)),
            expert_rows: 256,
            sparse: false,
            slice: 1,
            hb: 0,
            f8: false,
            out_norm: false,
        };
        let limited = Shape { cfg: MoeCfg { act: Act::SwiGluAfter { limit: 1.0 }, ..plain.cfg }, ..plain };
        let other = Shape { cfg: MoeCfg { act: Act::SwiGluAfter { limit: 0.5 }, ..plain.cfg }, ..plain };
        assert_eq!((pair_bytes(&plain), pair_bytes(&limited)), ((128 * 2, 0), (256 * 2, 128 * 2)));
        let layers = [plain, plain, limited, limited, other];
        assert_eq!(first_of_each(&layers), [0, 2, 4]);
        assert_eq!(first_of_each(&[plain; 5]), [0]);
        assert_eq!(first_of_each::<Shape>(&[]), Vec::<usize>::new());
        let (first, all) = (Sizes::of(&layers[..1], 64), Sizes::of(&[plain, limited, other], 64));
        let pairs = 64 * 4;
        // (the first layer's alone: the activation's rows a pair, and none for a kernel's own)
        assert_eq!((first.a, first.h), (pairs * 128 * 2, 16));
        for sh in layers {
            let one = Sizes::of(&[sh], 64);
            assert!(all.a >= one.a && all.h >= one.h && all.grouped.iter().filter(|g| one.grouped.contains(g)).count() == one.grouped.len(), "{sh:?}");
        }
        assert_eq!((all.a, all.h), (pairs * 256 * 2, pairs * 128 * 2));
        assert!(first.a < all.a && first.h < all.h && first.grouped != all.grouped, "the first layer's scratch is not the others'");
    }

    /// The scratch is the largest layer's, not the layers' sum: forty layers of a model take what one takes; and the sizes of the four models' layers at a prompt chunk are what their shapes give.
    #[test]
    fn the_scratch_is_the_largest_layers_not_the_sum() {
        let glm = Shape {
            cfg: MoeCfg {
                experts: 288,
                router_hidden: 4096,
                hidden: 4096,
                inter: 2048,
                router: Router::sigmoid(8, 2.5),
                act: Act::SwiGlu { limit: Some(10.0) },
            },
            twelve: false,
            shared: Some((2048, 4096, 4096)),
            expert_rows: 4096,
            sparse: false,
            slice: 1,
            hb: 0,
            f8: false,
            out_norm: false,
        };
        let nemo = Shape {
            cfg: MoeCfg { experts: 512, router_hidden: 4096, hidden: 1024, inter: 2688, router: Router::sigmoid(22, 5.0), act: Act::Relu2 },
            twelve: false,
            shared: Some((5376, 4096, 4096)),
            expert_rows: 2688,
            sparse: false,
            slice: 1,
            hb: 0,
            f8: false,
            out_norm: false,
        };
        let one = Sizes::of(&[glm], 2048);
        assert_eq!(Sizes::of(&[glm; 42], 2048), one, "42 layers of one shape");
        // GLM-5.3-Flash at 2,048 tokens: 16,384 pairs; the clamp is a kernel's: the first product's rows are 4,096 wide and the activation's 2,048
        assert_eq!((one.pairs, one.a, one.h, one.plan), (16384, 16384 * 4096 * 2, 16384 * 2048 * 2, (2 + 2 * 288 + 16384) * 4));
        assert_eq!((one.sg, one.sh, one.so), (2048 * 4096 * 2, 2048 * 2048 * 2, 2048 * 4096 * 2));
        assert_eq!(one.grouped, vec![[0, 288, 4096, 4096, 8, 0, 0], [0, 288, 4096, 2048, 8, 0, 1]]);
        // Nemotron 3: relu squared in place (no buffer of its own for the activation), the shared expert reading and writing the model's width
        let n = Sizes::of(&[nemo], 2048);
        assert_eq!((n.a, n.h), (2048 * 22 * 2688 * 2, 16), "{n:?}");
        assert_eq!(n.so, 2048 * 4096 * 2);
        // the two together: the maxima of each, and both layers' products asked for
        let both = Sizes::of(&[glm, nemo], 2048);
        assert_eq!((both.a, both.h, both.pairs, both.logits), (one.a.max(n.a), one.h, one.pairs.max(n.pairs), one.logits.max(n.logits)));
        assert_eq!(both.grouped.len(), 4);
        // the counters: a unit a row block of the first product (128 rows with a fused activation), by the experts a pair can hit
        assert_eq!(both.units, 1 << 18); // (the dense products' floor: the grouped ones need 42 * 512 and 64 * 288)
                                         // FP8 experts narrower than the width (GLM-5.3's: 4,096 rows of a first product over 6,144): the second product's rows, where the first's were, the wider; its
                                         // SwiGLU with no limit, which the library's products would fuse, by the activation's own kernel into H all the same
        let wide = MoeCfg { hidden: 6144, router_hidden: 6144, experts: 256, act: Act::SwiGlu { limit: None }, ..glm.cfg };
        let (f8, bf) = (Sizes::of(&[Shape { cfg: wide, f8: true, ..glm }], 64), Sizes::of(&[Shape { cfg: wide, ..glm }], 64));
        assert_eq!((wide.fused(), f8.a, f8.h), (1, 64 * 8 * 6144 * 2, 64 * 8 * 2048 * 2));
        assert_eq!((bf.a, bf.h), (64 * 8 * 2048 * 2, 16), "the packed layer's activation fused into its first product");
    }

    /// A hummingbird layer's scratch: the first product's rows are never fused with the activation (a SwiGLU layer whose library product would fuse them has rows of 2 inter and a buffer for the activation), the rotated inputs, the parts and the
    /// pairs' rows have their room, and the library's grouped and single-expert products are not asked for.
    #[test]
    fn the_scratch_of_hummingbird_experts() {
        // Qwen3.5-like: 256 experts of 512 neurons over 2,048 values, SwiGLU with no clamp (fused in the library's product)
        let cfg = MoeCfg { experts: 256, router_hidden: 2048, hidden: 2048, inter: 512, router: Router::softmax(8), act: Act::SwiGlu { limit: None } };
        let plain = Shape { cfg, twelve: false, shared: None, expert_rows: 1024, sparse: false, slice: 1, hb: 0, f8: false, out_norm: false };
        let hb = Shape { hb: 2048, ..plain };
        let (a, b) = (Sizes::of(&[plain], 2048), Sizes::of(&[hb], 2048));
        let pairs = 2048 * 8;
        assert_eq!((a.a, a.h, a.hb_xr, a.hb_part, a.hb_rows), (pairs * 512 * 2, 16, 0, 0, 0));
        assert_eq!((b.a, b.h), (pairs * 1024 * 2, pairs * 512 * 2));
        assert_eq!((b.hb_xr, b.hb_part, b.hb_rows), (2048 * 2048 * 4, pairs * 2048 * 4, pairs * 2048 * 2));
        assert!(a.grouped.len() == 2 && a.dense.len() == 1 && b.grouped.is_empty() && b.dense.is_empty());
        // relu squared stays in place; the rows of a layer of two widths (the router's and the experts' latent) are the experts' width
        let nemo = Shape {
            cfg: MoeCfg { experts: 512, router_hidden: 4096, hidden: 1024, inter: 2688, router: Router::sigmoid(22, 5.0), act: Act::Relu2 },
            twelve: false,
            shared: Some((5376, 4096, 4096)),
            expert_rows: 2688,
            sparse: false,
            slice: 1,
            hb: 1024,
            f8: false,
            out_norm: false,
        };
        let n = Sizes::of(&[nemo], 64);
        assert_eq!((n.a, n.h, n.hb_xr, n.hb_part), (64 * 22 * 2688 * 2, 16, 64 * 1024 * 4, 64 * 22 * 1024 * 4));
        // (the shared expert's products are still asked for)
        assert_eq!(n.dense.len(), 2);
        // the largest of the layers' (the wider one's), as the rest of the scratch
        let both = Sizes::of(&[hb, nemo], 64);
        assert_eq!((both.hb_xr, both.hb_part), (64 * 2048 * 4, 64 * 22 * 1024 * 4));
    }

    /// `new_hb` holds the layer's config to the experts: another number of experts, width, intermediate size or a gate where the activation has none is refused (what the layer is built from is checked before any buffer is taken).
    #[test]
    fn new_hb_refuses_experts_that_are_not_the_layers() {
        use crate::moe_hbg::{testing::*, HbgHost};
        let mut rng = Rng(5);
        let rows = random_layer(&mut rng, 256, 256, 64, true, &[2, 3, 2, 3], 1);
        let host = HbgHost::of(&rows).unwrap();
        let cfg = MoeCfg { experts: 4, router_hidden: 256, hidden: 256, inter: 64, router: Router::softmax(2), act: Act::SwiGlu { limit: None } };
        let none = Buf::none;
        for (c, why) in [
            (MoeCfg { experts: 8, ..cfg }, "4 of width 256"),
            (MoeCfg { hidden: 512, router_hidden: 512, ..cfg }, "width 256"),
            (MoeCfg { inter: 128, ..cfg }, "64 neurons"),
            (MoeCfg { act: Act::Relu2, ..cfg }, "not gated"),
        ] {
            let e = MoeLayer::new_hb(c, none(), None, None, crate::moe_hbg::HbgExperts::without_device(&host), None).err().expect("refused").to_string();
            assert!(e.contains(why), "{e} does not say {why:?}");
        }
        // (the experts' shape is the config's: the check the layer makes passes)
        crate::moe_hbg::HbgExperts::without_device(&host).shape.check(&cfg).unwrap();
        cfg.check().unwrap();
    }

    #[test]
    fn the_activation_kernels_modes() {
        assert_eq!(Act::SwiGlu { limit: None }.steps(), (lists::SILU_GATE_LIMITED, f32::INFINITY, 0.0));
        assert_eq!(Act::SwiGlu { limit: Some(10.0) }.steps(), (lists::SILU_GATE_LIMITED, 10.0, 0.0));
        assert_eq!(Act::Situ { beta: 4.0, linear: 25.0 }.steps(), (lists::SITU_GATE, 4.0, 25.0));
        assert_eq!(Act::GeGlu.steps().0, lists::GELU_GATE_LIMITED);
        assert_eq!((Act::GeGluErf.steps(), Act::GeGluErf.gated()), ((lists::GELU_ERF_GATE_LIMITED, f32::INFINITY, 0.0), true));
        assert_eq!(Act::Relu2.steps().0, lists::RELU2);
        assert_eq!(Act::SwiGluAfter { limit: 4.0 }.steps(), (lists::SILU_LIMITED_GATE, 4.0, 0.0));
        assert!(Act::SwiGluAfter { limit: 4.0 }.gated());
        // (the gpt-oss SwiGLU: the limit and the sigmoid's factor are the kernel's two numbers, and no product applies it as it writes its sums)
        let oai = Act::SwiGluOai { alpha: 1.702, limit: Some(7.0) };
        assert_eq!((oai.steps(), oai.gated()), ((lists::SHARP_SILU_GATE, 7.0, 1.702), true));
        assert_eq!(Act::SwiGluOai { alpha: 1.0, limit: None }.steps(), (lists::SHARP_SILU_GATE, f32::INFINITY, 1.0));
        assert!(Act::GeGlu.gated() && !Act::Relu2.gated());
    }
}
