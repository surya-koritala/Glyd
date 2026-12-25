//! A dense model run whole on the Apple GPU (#186): the residual stream stays on the GPU from the embedding to the head, each step one pass of the
//! engine's Metal kernels (`kernels.metal`). What it runs: a description of attention and dense MLP blocks (`dense_only` says what else is refused, in
//! words): RMS norms (plain, one-plus or weightless), queries' and keys' norms, the rotary (either pairing, any scaling whose angles do not move with the
//! sequence's length), grouped keys and values, a residual added as it is or times a factor (Granite's), a SwiGLU MLP, an embedding times a factor, and
//! the head's own scale, cap and correction (applied on the CPU to the head's products). Weights are held as the release stores them, bf16 (else f32);
//! activations, keys, values and every sum are f32.
//!
//! Like the CPU backend it is a scheduler's step of a sequence a slot (`ModelStep` in slot mode) and the `Gen` of `run`'s one answer: each slot has its own
//! keys and values for the whole context, made the first time the slot is used.
use super::gpu::{cache_rows, AttnShape, Buf, Gpu, HeadRule, Pairs, Pass, Plan};
use super::quant::AfMat;
use super::saved::Lin;
use super::seam::Mat;
use crate::ffi::{err, Error, Result};
use crate::runtime::config::{eos_ids, ModelConfig};
use crate::runtime::describe::Described;
use crate::runtime::kinds::{
    Act, Attn, Body, Ffn, Mixer, Mlp, ModelDesc, Moe, Norm, NormKind, NormWeight, Residual, Rope, RopeScaling, RopeStyle, Rounding, RouterScore,
};
use crate::runtime::reference::model::{Logits, Tensors};
use crate::runtime::reference::Params;
use crate::sched::{Finish, Launched, ModelStep, PrefillJob, Reply, Row, Sample, Samples};
use std::path::Path;
use std::sync::Arc;

/// The most prompt tokens a pass takes (the scheduler cuts a longer prompt into chunks of it).
pub const CHUNK: usize = 512;

/// The most tokens of a pass the last stage gives logits of (`MetalModel::stage`'s `head_rows`).
pub const HEAD_ROWS: usize = 8;

/// Where a model's matrices come from: the release's tensors as stored (bf16, else f32), a save's packs (a glyd-v7 directory: `saved::packs`), or
/// penguin packed as the release loads (`MetalModel::load_penguin`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weights {
    Release,
    Saved,
    Penguin,
}

/// The tensors a stage `cut` of `d` reads, by name: its own layers' (`sizes::layer_of`), the embedding where it embeds or its head is tied, the final norm
/// and the head where it is the last; a tensor of no layer otherwise not (`keeps` filters a save's and penguin's packs, which are made as they load).
fn keeps(d: &Described, cut: &Cut) -> Result<impl Fn(&str) -> bool> {
    let cut = *cut;
    let (embed, head, last) = (d.embed.clone(), d.head.clone(), cut.last);
    let embeds = cut.first || (cut.last && d.head.is_none());
    Ok(move |n: &str| {
        if cut.whole() {
            return true;
        }
        match crate::sizes::layer_of(n) {
            Some(l) => cut.holds(l),
            None => (embeds && n == embed) || (last && head.as_deref() == Some(n)),
        }
    })
}

/// A norm's weight as the `rms_norm` kernel reads it: the weight, and its mode (0 plain, 1 one plus it, 2 none).
struct NormW {
    w: Buf,
    mode: u32,
    eps: f32,
}

/// The rotary as the `rope` kernel reads it.
struct RopeW {
    inv: Buf,
    dim: u32,
    style: u32,
    af: f32,
}

enum Layer {
    Attn {
        norm: NormW,
        q: Lin,
        k: Lin,
        v: Lin,
        o: Lin,
        q_norm: Option<NormW>,
        k_norm: Option<NormW>,
        heads: usize,
        kv: usize,
        hd: usize,
        vd: usize,
        scale: f32,
        rope: Option<RopeW>,
        res: f32,
        /// A sliding window's positions (0: every position), and the learned sink a head where the attention has them.
        window: u32,
        sinks: Option<Buf>,
    },
    /// A mixture of experts (#187): the router's product, the choice and weights on the GPU (`moe_route`), each chosen expert's two products from the
    /// pack of every expert of the layer (`QMat::gather`), the weighted sum (`moe_sum`), a shared expert added.
    Moe {
        norm: NormW,
        router: Lin,
        held: Experts,
        experts: usize,
        topk: usize,
        inter: usize,
        score: u32,
        renorm: bool,
        scale: f32,
        shared: Option<(Lin, Lin, Lin)>,
        res: f32,
    },
    Mlp {
        norm: NormW,
        gate: Lin,
        up: Lin,
        down: Lin,
        res: f32,
    },
}

/// A layer's experts on the GPU, every expert of a matrix end to end: each expert's gate rows then its up's in one matrix (a save's packs joined, or a
/// release's 16-bit tensors), or an MLX checkpoint's three stacks as its file stores them.
enum Experts {
    Joined { gate_up: Lin, down: Lin },
    Affine { gate: AfMat, up: AfMat, down: AfMat },
}

impl Experts {
    /// An expert's inner width, its matrices held to `e` experts on `d`; or why they are not.
    fn inter(&self, e: usize, d: usize) -> Result<usize> {
        let (gate_up, down) = match self {
            Experts::Joined { gate_up, down } => (gate_up, down),
            Experts::Affine { gate, up, down } => {
                let inter = gate.rows / e;
                let ok = inter > 0 && [gate, up].iter().all(|m| m.rows == e * inter && m.cols == d) && down.rows == e * d && down.cols == inter;
                return match ok {
                    true => Ok(inter),
                    false => err(format!(
                        "experts of [{}, {}], [{}, {}] and [{}, {}] for {e} experts on {d}: each two of [inter, {d}] and one of [{d}, inter]",
                        gate.rows, gate.cols, up.rows, up.cols, down.rows, down.cols
                    )),
                };
            }
        };
        let inter = gate_up.rows() / e / 2;
        if inter == 0 || gate_up.rows() != 2 * e * inter || gate_up.cols() != d || down.rows() != e * d || down.cols() != inter {
            return err(format!(
                "experts of [{}, {}] and [{}, {}] for {e} experts on {d}: each [2 inter, {d}] and [{d}, inter]",
                gate_up.rows(),
                gate_up.cols(),
                down.rows(),
                down.cols()
            ));
        }
        Ok(inter)
    }

    /// The weights of every expert.
    fn weights(&self) -> usize {
        match self {
            Experts::Joined { gate_up, down } => gate_up.weights() + down.weights(),
            Experts::Affine { gate, up, down } => [gate, up, down].iter().map(|m| m.rows * m.cols).sum(),
        }
    }

    /// Every expert's weights as a pass's cost counts them (`PassCost::params`).
    fn work(&self) -> f64 {
        match self {
            Experts::Joined { gate_up, down } => gate_up.gather_work() + down.gather_work(),
            Experts::Affine { .. } => super::PLAIN_PACK * self.weights() as f64,
        }
    }

    /// Whether their products take the pairs of one expert together (`Lin::takes_plans`).
    fn takes_plans(&self) -> bool {
        matches!(self, Experts::Joined { gate_up, down } if gate_up.takes_plans() || down.takes_plans())
    }

    /// The bytes they hold.
    fn bytes(&self) -> usize {
        match self {
            Experts::Joined { gate_up, down } => gate_up.bytes() + down.bytes(),
            Experts::Affine { gate, up, down } => gate.bytes() + up.bytes() + down.bytes(),
        }
    }

    /// The first products of the pairs of the tokens' rows `x`, each its expert's: y [pairs, 2 inter], the gate's then the up's.
    fn gate_up(&self, p: &mut Pass, x: &Buf, y: &Buf, of: &Pairs, inter: usize) -> Result<()> {
        let of = &Pairs { each: of.topk, ..*of };
        match self {
            Experts::Joined { gate_up, .. } => gate_up.gather(p, x, y, of),
            Experts::Affine { gate, up, .. } => {
                gate.gather(p, x, y, of, (2 * inter, 0))?;
                up.gather(p, x, y, of, (2 * inter, inter))
            }
        }
    }

    /// The experts' outputs of the pairs' activations `x` [pairs, inter]: y [pairs, d].
    fn down(&self, p: &mut Pass, x: &Buf, y: &Buf, of: &Pairs, d: usize) -> Result<()> {
        let of = &Pairs { each: 1, ..*of };
        match self {
            Experts::Joined { down, .. } => down.gather(p, x, y, of),
            Experts::Affine { down, .. } => down.gather(p, x, y, of, (d, 0)),
        }
    }
}

/// The name of the stack that holds every expert's rows of a matrix, `first` the first expert's tensor of it (`MetalModel::affine_packs`, `places`).
fn every_expert(first: &str) -> String {
    format!("{first}[every expert]")
}

/// Where a save's packs of an expert's matrix go (`saved::packs_of`): the stack of every expert's (`every_expert`), and the expert's place in it, by the
/// name of the first tensor the pack holds.
fn places(d: &Described) -> super::saved::Places {
    let experts = d.blocks.iter().flatten().filter_map(|(_, s)| match s {
        crate::runtime::describe::Source::Experts(v) => Some(v),
        _ => None,
    });
    let mut out = super::saved::Places::new();
    for v in experts {
        let Some(stack) = v.first().and_then(|e| e.first()).map(|n| every_expert(n)) else { continue };
        out.extend(v.iter().enumerate().filter_map(|(e, of)| Some((of.first()?.clone(), (stack.clone(), e)))));
    }
    out
}

/// The scratch buffers of a pass of up to `rows` tokens.
struct Scratch {
    rows: usize,
    x: Buf,
    h: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    a: Buf,
    o: Buf,
    g: Buf,
    u: Buf,
    /// The final norm of the rows whose logits are asked.
    last: Buf,
    /// A mixture of experts': the router's logits [rows, E], the choice [rows, k] and its weights, the gathered rows' first products [rows k, 2 inter], their
    /// activation [rows k, inter], the experts' outputs [rows k, hidden], the shared expert's [rows, hidden].
    moe: Option<MoeScratch>,
}

struct MoeScratch {
    logits: Buf,
    ids: Buf,
    w: Buf,
    /// The pairs by their experts, for the products of the pairs that chose one expert to be made together.
    plan: Plan,
    gu: Buf,
    act: Buf,
    ey: Buf,
    sh: Buf,
}

/// A run of a pass's batch: `len` tokens of the sequence in `slot`, the first at its position `start` (a decode row is a run of one token, a prompt's chunk
/// one of its tokens). A pass's runs are of different slots.
#[derive(Clone, Copy, Debug)]
struct Run {
    slot: usize,
    start: usize,
    len: usize,
}

/// What the host writes for a pass and reads after it. There are two (`FLIGHTS`), so that the host makes the next pass ready while the GPU runs one.
struct Flight {
    /// Each token of the batch, its position, and the head row of the pass before that chose it (`NOT_AFTER`: the host wrote it).
    token: Buf,
    pos: Buf,
    after: Buf,
    /// The head's products of the rows asked, and the largest logit of each as the GPU found it (`Pass::largest`): the token, the logit.
    logits: Buf,
    chosen: Buf,
    largest: Buf,
    /// The rows asked of the head.
    heads: usize,
    /// The pass while it is not waited for, and how long it is waited for at most.
    pass: Option<(super::gpu::Flying, std::time::Duration)>,
    /// What `finish` gives of a scheduler's step: its decode rows, and whether each of its prompt chunks is its prompt's last.
    asked: (usize, Vec<bool>),
}

/// The most prompt tokens of a pass that also writes.
const BESIDE: usize = 128;
/// The passes in flight at once: one runs while the next is made ready.
const FLIGHTS: usize = 2;
/// `Flight::after` of a token the host wrote.
const NOT_AFTER: u32 = u32::MAX;

impl Flight {
    /// Of passes of up to `rows` tokens, `heads` of them asked for logits of `width` entries.
    fn new(gpu: &Gpu, rows: usize, heads: usize, width: usize) -> Result<Flight> {
        let f = |n: usize| gpu.buffer(4 * n.max(1));
        Ok(Flight {
            token: f(rows)?,
            pos: f(rows)?,
            after: f(rows)?,
            logits: f(heads * width)?,
            chosen: f(heads)?,
            largest: f(heads)?,
            heads: 0,
            pass: None,
            asked: (0, Vec::new()),
        })
    }
}

/// A slot's sequence: its keys and values (one pair of buffers an attention block a time it runs, the whole context's rows), its next position.
#[derive(Default)]
struct Seq {
    held: usize,
    kv: Vec<(Buf, Buf)>,
}

/// The layers a `MetalModel` holds: the whole model, or a range of its layers (a stage of a pipeline: `glyd-engine rangeworker`, `glyd cluster`). The
/// first stage embeds the tokens; a later one takes the residual of the stage before as bf16 rows [tokens, hidden] (the boundary); the last runs the final
/// norm and the head. A stage holds the weights, keys and values of its own layers alone (and the embedding where it embeds or its head is tied to it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// Layers `a..b` of the model (its decoder layers, as the config counts them and the planner cuts them).
    pub layers: (usize, usize),
    pub first: bool,
    pub last: bool,
}

impl Cut {
    /// Every layer: the whole model.
    pub const WHOLE: Cut = Cut { layers: (0, usize::MAX), first: true, last: true };

    /// Layers `a..b` of a model of `nl` layers.
    pub fn of(a: usize, b: usize, nl: usize) -> Result<Cut> {
        if a >= b || b > nl {
            return err(format!("layers {a}..{b} of a model of {nl}: 0 <= a < b <= {nl}"));
        }
        Ok(Cut { layers: (a, b), first: a == 0, last: b == nl })
    }

    pub fn whole(&self) -> bool {
        self.first && self.last
    }

    fn holds(&self, layer: usize) -> bool {
        (self.layers.0..self.layers.1).contains(&layer)
    }
}

/// The layer each block of `d` is of, by its tensors' names (`model.layers.N....`): a dense layer is two blocks (its attention, its MLP), both of layer N.
/// Refused where a block names no layer's tensor or the layers do not rise from 0 one at a time.
pub fn block_layers(d: &Described) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::with_capacity(d.blocks.len());
    for (i, roles) in d.blocks.iter().enumerate() {
        let l = roles
            .iter()
            .flat_map(|(_, s)| s.names())
            .find_map(|n| crate::sizes::layer_of(&n))
            .ok_or_else(|| Error(format!("block {i}: no tensor of a layer (model.layers.N...), so its layer is not known")))?;
        match out.last() {
            None if l != 0 => return err(format!("block {i}: of layer {l}, where the first block is of layer 0")),
            Some(&p) if l != p && l != p + 1 => return err(format!("block {i}: of layer {l} after a block of layer {p}")),
            _ => {}
        }
        out.push(l);
    }
    Ok(out)
}

/// What a stage is given: the tokens (the first stage embeds them), or the stage before's boundary, bf16 rows [tokens, hidden] (the bits, row after row).
pub enum StageIn<'a> {
    Tokens(&'a [u32]),
    Rows(&'a [u16]),
}

/// What a stage gives: the boundary for the stage after (bf16 rows [tokens, hidden], each the f32 residual rounded to the nearest bf16, ties to even),
/// or, on the last stage, the logits of its last `head_rows` tokens, row after row.
pub enum StageOut {
    Rows(Vec<u16>),
    Logits(Vec<Vec<f32>>),
}

pub struct MetalModel {
    gpu: Arc<Gpu>,
    pub desc: ModelDesc,
    /// The layers held (`Cut::WHOLE` where the model is whole).
    pub cut: Cut,
    layers: Vec<Layer>,
    /// The blocks in the order a pass runs them: `layers` in order, a looped run's as often as it runs (each time with keys and values of its own).
    run: Vec<Step>,
    /// The model's layer of each block held (a whole model's: the block's own number).
    layer_of: Vec<usize>,
    /// The embedding: the first stage's, or the last's where the head is tied to it; None on another stage.
    embed: Option<Lin>,
    /// The final norm and the head's own scale, cap and correction: the last stage's.
    final_norm: Option<NormW>,
    head: Option<Lin>,
    logits: Option<Logits>,
    eos: Vec<i64>,
    ctx: usize,
    chunk: usize,
    /// Exact replies (`--exact-replies`): every pass's tokens computed as a reply's rows are (`Pass::exact`).
    exact: bool,
    seqs: Vec<Seq>,
    scratch: Scratch,
    /// The passes' own buffers (`Flight`), the one the next pass takes, and the last one waited for (`ModelStep::logits` reads its rows).
    flights: Vec<Flight>,
    next: usize,
    landed: usize,
    /// A pass that failed or did not end by its deadline: its kernels may still write the scratch and the caches, which no later pass may then use.
    broken: Option<String>,
    /// What a pass costs: the chunk was sized from it, and each pass is waited for its deadline (`PassCost`).
    cost: super::PassCost,
}

/// Whether the Metal backend runs the description `d`, or what it does not run, in words.
pub fn dense_only(d: &ModelDesc) -> Result<()> {
    let norm_ok = |n: &Norm| n.kind == NormKind::Rms && n.weight != NormWeight::InputPlusOne;
    let e = &d.embed;
    if e.streams > 1 || e.norm.is_some() || e.per_layer.is_some() || e.ngram.is_some() {
        return err("the Metal backend runs one residual stream from a plain embedding (no streams, embedding norm, per-layer inputs or n-gram tables)");
    }
    if !norm_ok(&d.final_norm) {
        return err("the Metal backend runs an RMS final norm");
    }
    if !d.mtp.is_empty() || d.vision.is_some() {
        // (a draft head and a vision tower are left unread: the text model runs alone)
    }
    for (i, b) in d.blocks.iter().enumerate() {
        let no = |what: &str| err(format!("block {i}: the Metal backend runs dense attention and MLP blocks, not {what}"));
        if !norm_ok(&b.norm_in) || b.norm_out.is_some() {
            return no("a norm other than one RMS norm before the body");
        }
        if !matches!(b.residual, Residual::Add | Residual::AddScaled(_)) {
            return no("a residual rule other than the add (or the add times a factor)");
        }
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => attn_ok(a).map_err(|e| e.context(&format!("block {i}")))?,
            Body::Ffn(Ffn::Mlp(m)) => {
                if !swiglu(m) {
                    return no("an MLP other than SwiGLU with no bias, clamp, scales, norm or convolution");
                }
            }
            Body::Ffn(Ffn::Moe(m)) => moe_ok(m).map_err(|e| e.context(&format!("block {i}")))?,
            _ => return no("this kind"),
        }
    }
    Ok(())
}

/// Whether the Metal backend runs the model `d`: its blocks (`dense_only`), and its looped depth where it has one (`kinds::Looped`): a run of blocks run
/// again over the same weights, each pass's attention with keys and values of its own, the residual between two passes as it is or under the final norm.
pub fn runs_all(d: &Described) -> Result<()> {
    use crate::runtime::kinds::{Between, Looped, PassCache};
    dense_only(&d.desc)?;
    let Some(l) = &d.looped else { return Ok(()) };
    l.held_by(d.desc.blocks.len())?;
    match (l.between, l.cache) {
        (Between::AsIs | Between::FinalNorm, PassCache::Own) => Ok(()),
        (_, PassCache::Last) => err(Looped::LAST_CACHE_NOT_RUN),
        (Between::FinalNormPlusEntry | Between::Messages { .. }, _) => {
            err("looped depth whose later passes start again from the run's entry, which the Metal backend does not run yet")
        }
    }
}

/// A block a pass of the GPU runs, in order: which of the layers held, and whether the residual goes through the final norm before it (the first block of a
/// looped run's later pass, `Between::FinalNorm`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    layer: usize,
    renorm: bool,
}

/// A SwiGLU MLP with no bias, clamp, scales, norm or convolution.
fn swiglu(m: &Mlp) -> bool {
    let Mlp { act, gated, bias, clamp, scales, norm, out_scale, conv } = m;
    *act == Act::Silu && *gated && !bias && clamp.is_none() && scales.is_none() && norm.is_none() && !out_scale && conv.is_none()
}

/// Whether the Metal backend runs the mixture of experts `m`: one router's softmax, sigmoid or softmax over the chosen logits, with no choice bias,
/// groups, hash table, factor an expert or learned scalar, read as stored; SwiGLU experts of the block's own on its normed input, a shared SwiGLU expert
/// added in full; nothing else of the kind's (a latent, identity experts, experts every token takes, a bank, a norm of each output, a convolution).
fn moe_ok(m: &Moe) -> Result<()> {
    let r = &m.router;
    let router = matches!(r.score, RouterScore::Softmax | RouterScore::Sigmoid | RouterScore::SoftmaxChosen)
        && r.logit_scale == 1.0
        && !r.bias
        && r.groups.is_none()
        && !r.hash
        && r.routers == 1
        && !r.expert_scale
        && !r.bias_on_logits
        && !r.groups_zero
        && !r.learned_scale
        && !r.rounded
        && r.top_k >= 1
        && r.top_k <= m.experts
        && m.experts <= super::gpu::MOE_EXPERTS
        && r.top_k <= super::gpu::MOE_TOPK;
    if !router {
        return err(format!(
            "the Metal backend runs one router's softmax, sigmoid or softmax over the chosen logits of at most {} experts, {} a token, with no choice \
             bias, groups, hash table or factors",
            super::gpu::MOE_EXPERTS,
            super::gpu::MOE_TOPK
        ));
    }
    let plain = swiglu(&m.expert)
        && m.shared.as_ref().is_none_or(swiglu)
        && !m.shared_gate
        && !m.shared_average
        && m.latent.is_none()
        && m.experts_from.is_none()
        && m.zero_experts == 0
        && m.input_of.is_none()
        && m.sink == 0
        && m.conv.is_none()
        && m.out_norm.is_none();
    match plain {
        true => Ok(()),
        false => err("the Metal backend runs SwiGLU experts of the block's own and a shared SwiGLU expert added in full, nothing else of a mixture of experts"),
    }
}

fn attn_ok(a: &Attn) -> Result<()> {
    let plain = !a.prompt_kept
        && a.gate.is_none()
        && a.softcap.is_none()
        && !a.bias
        && !a.k_eq_v
        && a.indexer.is_none()
        && a.kv_from.is_none()
        && a.v_scale == 1.0
        && a.q_pos_scale.is_none()
        && !a.v_res
        && a.q_chan.is_none()
        && a.gate_scale.is_none()
        && a.o_norm.is_none()
        && a.rel.is_none()
        && a.log_scale.is_none()
        && a.conv.is_none()
        && a.clip.is_none()
        && !a.kv_dyn
        && !a.token_sinks
        && !a.kv_in
        && a.v_norm.is_none();
    if !plain {
        return err("the Metal backend runs causal attention (a window and learned sinks a head too) with no gate, cap, bias or other part of its own yet");
    }
    let norm_ok = |n: &Option<Norm>| n.as_ref().is_none_or(|n| n.kind == NormKind::Rms && n.weight != NormWeight::InputPlusOne);
    if !norm_ok(&a.q_norm) || !norm_ok(&a.k_norm) {
        return err("the Metal backend runs RMS norms of the queries and keys");
    }
    let wide = |a: usize, b: usize| a.checked_mul(b).is_none_or(|n| n > 1 << 24);
    if wide(a.heads, a.head_dim.max(a.v_head_dim)) || wide(a.kv_heads, a.head_dim.max(a.v_head_dim)) {
        return err(format!("{} heads of {}: past what the Metal backend sizes", a.heads, a.head_dim.max(a.v_head_dim)));
    }
    if a.heads == 0 || a.kv_heads == 0 || a.head_dim == 0 || a.v_head_dim == 0 || a.heads % a.kv_heads != 0 || a.v_head_dim > 256 {
        return err(format!(
            "{} query heads over {} key heads, values of {}: the Metal backend groups them evenly, values of at most 256",
            a.heads, a.kv_heads, a.v_head_dim
        ));
    }
    if let Some(r) = &a.rope {
        let moves = matches!(r.scaling, RopeScaling::DynamicNtk { .. } | RopeScaling::LongRope { .. });
        if moves || r.mrope.is_some() || r.dim > a.head_dim || r.dim % 2 != 0 {
            return err("the Metal backend runs a rotary whose angles do not move with the sequence's length, of text positions, within the head");
        }
    }
    Ok(())
}

/// The names in `packed` of the stacks that hold every expert's matrices, `first` the first expert's tensors: one where a pack holds all of an expert's
/// tensors (a save's), one a tensor where each matrix has a stack of its own (an MLX checkpoint's); None where they are held in none.
fn stacks_of(packed: &std::collections::HashMap<String, Lin>, first: &[String]) -> Option<Vec<String>> {
    let names: Vec<String> = first.iter().map(|n| every_expert(n)).collect();
    match packed.get(names.first()?) {
        Some(Lin::Packed { .. }) => Some(names[..1].to_vec()),
        _ => names.iter().all(|n| packed.contains_key(n)).then_some(names),
    }
}

fn mode_of(n: &Norm) -> u32 {
    match n.weight {
        NormWeight::Plain => 0,
        NormWeight::PlusOne => 1,
        _ => 2,
    }
}

fn res_of(r: &Residual) -> f32 {
    match r {
        Residual::AddScaled(s) => *s,
        _ => 1.0,
    }
}

impl MetalModel {
    /// The model in `dir` (config.json parsed once: `c`) on the Apple GPU, for sequences of up to `ctx` tokens, its description held to the checkpoint's
    /// own tensors. A description the Metal backend does not run is refused in words, with the model's name.
    pub fn load(gpu: Arc<Gpu>, dir: &Path, c: &ModelConfig, ctx: usize) -> Result<MetalModel> {
        Ok(Self::load_cut(gpu, dir, c, ctx, Weights::Release, None)?.0)
    }

    /// The model in `dir` as `held` says (the release's tensors, a save's packs, or penguin packed as it loads), whole or the layers `layers` (a..b) of
    /// it alone (`Cut`): a stage reads and holds its own layers' tensors and packs, no other's. Returns the model and the layouts of its packs.
    pub fn load_cut(
        gpu: Arc<Gpu>,
        dir: &Path,
        c: &ModelConfig,
        ctx: usize,
        held: Weights,
        layers: Option<(usize, usize)>,
    ) -> Result<(MetalModel, Vec<(String, usize)>)> {
        let (d, label) = crate::runtime::describe::describe_dir_of(dir, c)?;
        let what = |e: Error| e.context(&format!("{label}: the Metal backend"));
        let cut = match layers {
            Some((a, b)) => Cut::of(a, b, block_layers(&d).map_err(what)?.last().map_or(0, |l| l + 1)).map_err(what)?,
            None => Cut::WHOLE,
        };
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
        let src = crate::runtime::reference::model::described_source(&ck, &d);
        let keep = keeps(&d, &cut).map_err(what)?;
        let (packed, layouts) = match held {
            Weights::Release => (std::collections::HashMap::new(), Vec::new()),
            Weights::Saved => super::saved::packs_of(&gpu, dir, &ck, &places(&d), &|n| keep(n)).map_err(what)?,
            Weights::Penguin => Self::penguin_packs(&gpu, &d, &src, &|n| keep(n)).map_err(|e| e.context(&label))?,
        };
        let mut m = Self::from_parts_cut(gpu, &d, &src, packed, ctx, cut).map_err(what)?;
        m.eos_of(dir, c);
        Ok((m, layouts))
    }

    /// The save in `dir` (a glyd-v7 directory: a lossy level's, kestrel's, linnet's or wren's, or penguin's) on the Apple GPU, its packs kept as they are
    /// saved and multiplied by the kernels of Glyd's formats (`quant`); the tensors saved as they are (norms) read as a release's. Returns the model and
    /// the layouts of its packs, with how many of each.
    pub fn load_saved(gpu: Arc<Gpu>, dir: &Path, c: &ModelConfig, ctx: usize) -> Result<(MetalModel, Vec<(String, usize)>)> {
        Self::load_cut(gpu, dir, c, ctx, Weights::Saved, None)
    }

    /// The release in `dir` at the lossless level, penguin, on the Apple GPU: each matrix of a block and the head (where it is its own) packed as it loads
    /// (`pack::pack_smallest_checked`: the tiered layout, or the 12-bit one where that is smaller; each step decoded back and held to its weights before it
    /// is kept), then multiplied by the kernels of its layout; the embedding is held as the release's bf16 rows (its rows are read, not multiplied, but
    /// for a tied head). A matrix whose values are not all bf16, or whose shape the layouts do not take, stays as it is stored. Returns the model and the
    /// layouts of its packs, with how many of each.
    pub fn load_penguin(gpu: Arc<Gpu>, dir: &Path, c: &ModelConfig, ctx: usize) -> Result<(MetalModel, Vec<(String, usize)>)> {
        Self::load_cut(gpu, dir, c, ctx, Weights::Penguin, None)
    }

    /// Penguin's packs of the described model `d` (`load_penguin`), of the matrices `keep` keeps; the layouts and how many of each.
    fn penguin_packs(
        gpu: &Gpu,
        d: &Described,
        src: Tensors,
        keep: &dyn Fn(&str) -> bool,
    ) -> Result<(std::collections::HashMap<String, Lin>, Vec<(String, usize)>)> {
        let mut names: Vec<&String> = d.head.iter().collect();
        for roles in &d.blocks {
            for (role, s) in roles {
                if let (true, crate::runtime::describe::Source::Tensor(n)) = (matches!(role.as_str(), "q" | "k" | "v" | "o" | "gate" | "up" | "down"), s) {
                    names.push(n);
                }
            }
        }
        let (mut packed, mut layouts) = (std::collections::HashMap::new(), vec![("mma".to_string(), 0), ("mma12".to_string(), 0)]);
        for n in names.into_iter().filter(|n| keep(n)) {
            let Some((shape, v)) = src(n) else { continue };
            let ([rows, cols], true) = (shape[..].try_into().unwrap_or([0, 0]), v.iter().all(|x| x.to_bits() & 0xFFFF == 0)) else { continue };
            if rows == 0 || rows % 64 != 0 || cols == 0 || cols % 16 != 0 {
                continue;
            }
            let w: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
            drop(v);
            let q = match glyd_gpu::pack::pack_smallest_checked(&w, rows, cols) {
                Some(glyd_gpu::pack::Packed::Tiered(t)) => (0, super::quant::QMat::of_tiered(gpu, &t)?),
                Some(glyd_gpu::pack::Packed::Twelve(t)) => (1, super::quant::QMat::of_twelve(gpu, &t)?),
                None => return err(format!("{n}: its pack does not decode to its weights")),
            };
            layouts[q.0].1 += 1;
            packed.insert(n.clone(), Lin::Packed { m: Arc::new(q.1), row0: 0, rows });
        }
        Ok((packed, layouts))
    }

    /// The MLX checkpoint `n` on the Apple GPU as its files store it: every matrix of a block, the embedding and the head in MLX's own codes, scales and
    /// biases (`AfMat`), a layer's experts a stack a matrix, each multiplied without being decoded to 16 bits first; the rest (norms, a matrix the kernels do
    /// not read, `quantized::Native::affine`) as a 16-bit copy of it holds them. `dir` holds its config and small files (`quantized::stand_in`). Returns the
    /// model and how many matrices are held at each width of a code.
    pub fn load_native(gpu: Arc<Gpu>, dir: &Path, n: &crate::quantized::Native, c: &ModelConfig, ctx: usize) -> Result<(MetalModel, Vec<(String, usize)>)> {
        let names = n.names();
        let what = |e: Error| e.context(&format!("{}: the Metal backend", n.label()));
        let d = crate::runtime::describe::describe_config_in(c, Some(&names)).map_err(what)?;
        d.check(&names, false).map_err(what)?;
        let (packed, widths) = Self::affine_packs(&gpu, &d, n).map_err(what)?;
        let src = |name: &str| n.tensor(name);
        let mut m = Self::from_parts_cut(gpu, &d, &src, packed, ctx, Cut::WHOLE).map_err(|e| what(n.failure().map_or(e, Error)))?;
        m.eos_of(dir, c);
        Ok((m, widths))
    }

    /// The matrices of the described model `d` the checkpoint `n` holds in MLX's layout, on the GPU by name, a layer's experts as stacks (`every_expert`);
    /// how many of each width of a code (`4-bit`).
    #[allow(clippy::type_complexity)]
    fn affine_packs(gpu: &Gpu, d: &Described, n: &crate::quantized::Native) -> Result<(std::collections::HashMap<String, Lin>, Vec<(String, usize)>)> {
        use crate::runtime::describe::Source;
        const ROLES: [&str; 11] = ["q", "k", "v", "o", "gate", "up", "down", "router", "shared_gate", "shared_up", "shared_down"];
        let (mut out, mut widths) = (std::collections::HashMap::new(), std::collections::BTreeMap::<u32, usize>::new());
        let mut put = |name: String, a: crate::quantized::Affine, matrices: usize| -> Result<()> {
            *widths.entry(a.bits).or_default() += matrices;
            out.insert(name.clone(), Lin::Affine(AfMat::of(gpu, &a).map_err(|e| e.context(&name))?));
            Ok(())
        };
        for name in d.head.iter().chain([&d.embed]) {
            if let Some(a) = n.affine(name)? {
                put(name.clone(), a, 1)?;
            }
        }
        for (role, s) in d.blocks.iter().flatten() {
            match s {
                Source::Tensor(name) if ROLES.contains(&role.as_str()) => {
                    if let Some(a) = n.affine(name)? {
                        put(name.clone(), a, 1)?;
                    }
                }
                Source::Experts(v) => {
                    for (at, first) in v.first().into_iter().flatten().enumerate() {
                        let of: Vec<&String> = v.iter().filter_map(|e| e.get(at)).collect();
                        let parts: Option<Vec<_>> = of.iter().map(|x| n.affine(x)).collect::<Result<_>>()?;
                        let stack = parts.filter(|_| of.len() == v.len()).and_then(crate::quantized::Affine::stacked);
                        if let Some(a) = stack {
                            put(every_expert(first), a, of.len())?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok((out, widths.into_iter().map(|(b, n)| (format!("{b}-bit"), n)).collect()))
    }

    /// The end tokens of the model in `dir`.
    fn eos_of(&mut self, dir: &Path, c: &ModelConfig) {
        let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
        self.eos = eos_ids(&c.text, generation.as_deref());
        if self.eos.is_empty() {
            self.eos = eos_ids(&c.top, generation.as_deref());
        }
    }

    /// The described model `d` whose tensors `src` gives, each read once and put on the GPU as it is read.
    pub fn from_described(gpu: Arc<Gpu>, d: &Described, src: Tensors, ctx: usize) -> Result<MetalModel> {
        Self::from_parts(gpu, d, src, std::collections::HashMap::new(), ctx)
    }

    /// `from_described`, the matrices `packed` names (by tensor) taken as they are on the GPU and not read from `src`.
    fn from_parts(gpu: Arc<Gpu>, d: &Described, src: Tensors, packed: std::collections::HashMap<String, Lin>, ctx: usize) -> Result<MetalModel> {
        Self::from_parts_cut(gpu, d, src, packed, ctx, Cut::WHOLE)
    }

    /// `from_parts` of the layers `cut` holds: their blocks' tensors read, the embedding where the stage embeds or its head is tied to it, the final
    /// norm and the head where it is the last.
    pub fn from_parts_cut(
        gpu: Arc<Gpu>,
        d: &Described,
        src: Tensors,
        mut packed: std::collections::HashMap<String, Lin>,
        ctx: usize,
        cut: Cut,
    ) -> Result<MetalModel> {
        let desc = d.desc.clone();
        runs_all(d)?;
        if d.looped.is_some() && !cut.whole() {
            return err(crate::runtime::kinds::Looped::SPLIT_NOT_RUN);
        }
        let dm = desc.hidden;
        let of_layer: Vec<usize> = match cut.whole() {
            true => (0..d.blocks.len()).collect(),
            false => block_layers(d)?,
        };
        if !cut.whole() && of_layer.last().is_none_or(|&l| cut.layers.1 > l + 1) {
            return err(format!("layers {}..{} of a model of {}", cut.layers.0, cut.layers.1, of_layer.last().map_or(0, |l| l + 1)));
        }
        let held = |b: usize| cut.whole() || cut.holds(of_layer[b]);
        let get = |name: &str| src(name).ok_or_else(|| Error(format!("the checkpoint has no tensor {name}")));
        // (a packed weight of `name`, held to [rows, cols] and to whole row blocks of its pack)
        let take = |packed: &mut std::collections::HashMap<String, Lin>, name: &str, rows: Option<usize>, cols: usize| -> Result<Option<Lin>> {
            let Some(l) = packed.remove(name) else { return Ok(None) };
            if rows.is_some_and(|r| r != l.rows()) || l.cols() != cols {
                return err(format!("{name}: a pack of [{}, {}], not [{}, {cols}]", l.rows(), l.cols(), rows.map_or("?".into(), |r| r.to_string())));
            }
            if let Lin::Packed { row0, rows, .. } = &l {
                if row0 % 64 != 0 || rows % 64 != 0 {
                    return err(format!("{name}: rows {row0} to {} of its pack, not whole row blocks of 64", row0 + rows));
                }
            }
            Ok(Some(l))
        };
        // (the embedding where the stage embeds, or where it is the last and its head is tied to the embedding)
        let embed = match cut.first || (cut.last && d.head.is_none()) {
            false => None,
            true => Some(match take(&mut packed, &d.embed, None, dm)? {
                Some(l) if l.rows() < desc.vocab => return err(format!("{}: a pack of {} rows for a vocabulary of {}", d.embed, l.rows(), desc.vocab)),
                Some(l) => l.as_embedding(&gpu).map_err(|e| e.context(&d.embed))?,
                None => {
                    let (es, ev) = get(&d.embed)?;
                    if es.len() != 2 || es[1] != dm || es[0] < desc.vocab {
                        return err(format!("{}: {es:?}, not [{}, {dm}]", d.embed, desc.vocab));
                    }
                    Lin::Dense(Mat::new(&gpu, es[0], dm, &ev)?)
                }
            }),
        };
        let head = match (&d.head, cut.last) {
            (_, false) | (None, true) => None,
            (Some(h), true) => match take(&mut packed, h, None, dm)? {
                Some(l) if l.rows() >= desc.vocab => Some(l),
                Some(l) => return err(format!("{h}: a pack of {} rows for a vocabulary of {}", l.rows(), desc.vocab)),
                None => {
                    let (s, v) = get(h)?;
                    if s.len() != 2 || s[1] != dm || s[0] < desc.vocab {
                        return err(format!("{h}: {s:?}, not [{}, {dm}]", desc.vocab));
                    }
                    // (the vocabulary's rows alone: a head of more rows than the vocabulary writes no logit past it)
                    Some(Lin::Dense(Mat::new(&gpu, desc.vocab, dm, &v[..desc.vocab * dm])?))
                }
            },
        };
        let logits = match cut.last {
            true => {
                let mut extra = Params::new();
                for (role, s) in &d.extra {
                    let (shape, v) = crate::runtime::reference::model::load(src, role, s)?;
                    extra.put(role, &shape, v);
                }
                Some(Logits::of(&desc.head, &extra)?)
            }
            false => None,
        };
        let norm_w = |n: &Norm, w: Option<Vec<f32>>, dim: usize| -> Result<NormW> {
            let w = match (mode_of(n), w) {
                (2, _) => vec![0.0; dim],
                (_, Some(w)) if w.len() == dim => w,
                (_, w) => return err(format!("a norm's weight of {} values for {dim}", w.map_or(0, |w| w.len()))),
            };
            Ok(NormW { w: gpu.upload(&w)?, mode: mode_of(n), eps: n.eps })
        };
        let final_norm = match cut.last {
            true => Some(norm_w(&desc.final_norm, if d.final_norm.is_empty() { None } else { Some(get(&d.final_norm)?.1) }, dm)?),
            false => None,
        };
        let mut layers = Vec::with_capacity(desc.blocks.len());
        let layer_of: Vec<usize> = (0..d.blocks.len()).filter(|&i| held(i)).map(|i| of_layer[i]).collect();
        for (_, (b, roles)) in desc.blocks.iter().zip(&d.blocks).enumerate().filter(|(i, _)| held(*i)) {
            let mut p = std::collections::HashMap::new();
            let mut lins = std::collections::HashMap::new();
            // (a role of rows of a packed matrix, `Source::RowsOf` of one range: a shared expert's gate and up, one stored matrix; whole row blocks)
            let mut parts: std::collections::HashMap<&str, Lin> = std::collections::HashMap::new();
            for (role, s) in roles {
                match s {
                    crate::runtime::describe::Source::Tensor(n) if packed.contains_key(n) => {
                        lins.insert(role.as_str(), n.clone());
                    }
                    // (experts held as stacks: a save's packs, the gate's and up's rows in one (`places`), or an MLX checkpoint's, a stack a matrix
                    // (`affine_packs`); taken below. Any others are read as tensors)
                    crate::runtime::describe::Source::Experts(v) if v.first().is_some_and(|e| stacks_of(&packed, e).is_some()) => {}
                    crate::runtime::describe::Source::RowsOf(n, ranges) if packed.contains_key(n) => {
                        let (Some(Lin::Packed { m, row0, rows }), [(a, b)]) = (packed.get(n), &ranges[..]) else {
                            return err(format!("{n}: rows of a pack in one range"));
                        };
                        if a > b || *b > *rows || a % 64 != 0 || b % 64 != 0 {
                            return err(format!("{n}: rows {a} to {b} of a pack of {rows}, not whole row blocks of 64 inside it"));
                        }
                        parts.insert(role.as_str(), Lin::Packed { m: m.clone(), row0: row0 + a, rows: b - a });
                    }
                    _ => {
                        p.insert(role.as_str(), crate::runtime::reference::model::load(src, role, s)?);
                    }
                }
            }
            // (an MLP's inner width, its own or a shared expert's: its gate's rows, in whichever form it is held)
            let width = |role: &str| -> usize {
                let pack = parts.get(role).or_else(|| packed.get(lins.get(role)?)).map(Lin::rows);
                pack.or_else(|| p.get(role).map(|(s, _)| s.iter().product::<usize>() / dm)).unwrap_or(0)
            };
            let (inter, si) = (width("gate"), width("shared_gate"));
            let mut experts_held = None;
            if let Body::Ffn(Ffn::Moe(m)) = &b.body {
                let mut held = |role: &str, p: &mut std::collections::HashMap<&str, (Vec<usize>, Vec<f32>)>| -> Result<Vec<Lin>> {
                    let first = roles.iter().find_map(|(r, s)| match s {
                        crate::runtime::describe::Source::Experts(v) if r.as_str() == role => v.first(),
                        _ => None,
                    });
                    if let Some(names) = first.and_then(|e| stacks_of(&packed, e)) {
                        return Ok(names.iter().filter_map(|n| packed.remove(n)).collect());
                    }
                    // (as the release stores them, 16-bit: [experts, rows, columns])
                    let (s, v) = p.remove(role).ok_or_else(|| Error(format!("no weight for role {role}")))?;
                    match s[..] {
                        [e, rows, cols] if e == m.experts => Ok(vec![Lin::Dense(Mat::new(&gpu, e * rows, cols, &v)?)]),
                        _ => err(format!("{role}: {s:?}, where the matrices of {} experts are stacked", m.experts)),
                    }
                };
                let (mut gate_up, mut down) = (held("experts_gate_up", &mut p)?, held("experts_down", &mut p)?);
                experts_held = Some(match (gate_up.pop(), gate_up.pop(), down.pop()) {
                    (Some(gate_up), None, Some(down)) => Experts::Joined { gate_up, down },
                    (Some(Lin::Affine(up)), Some(Lin::Affine(gate)), Some(Lin::Affine(down))) => Experts::Affine { gate, up, down },
                    _ => return err("experts whose gate, up and down are not held in one form"),
                });
            }
            let mut mat = |p: &mut std::collections::HashMap<&str, (Vec<usize>, Vec<f32>)>, role: &str, rows: usize, cols: usize| -> Result<Lin> {
                if let Some(l) = parts.remove(role) {
                    if l.rows() != rows || l.cols() != cols {
                        return err(format!("{role}: a part of a pack of [{}, {}], not [{rows}, {cols}]", l.rows(), l.cols()));
                    }
                    return Ok(l);
                }
                if let Some(n) = lins.get(role) {
                    return take(&mut packed, n, Some(rows), cols)?.ok_or_else(|| Error(format!("{n}: a pack taken twice")));
                }
                let (s, v) = p.remove(role).ok_or_else(|| Error(format!("no weight for role {role}")))?;
                if s.iter().product::<usize>() != rows * cols {
                    return err(format!("{role}: {s:?}, not [{rows}, {cols}]"));
                }
                Ok(Lin::Dense(Mat::new(&gpu, rows, cols, &v)?))
            };
            let res = res_of(&b.residual);
            layers.push(match &b.body {
                Body::Mixer(Mixer::Attention(a)) => {
                    let (hq, hk, hd, vd) = (a.heads, a.kv_heads, a.head_dim, a.v_head_dim);
                    let (q, k) = (mat(&mut p, "q", hq * hd, dm)?, mat(&mut p, "k", hk * hd, dm)?);
                    let (v, o) = (mat(&mut p, "v", hk * vd, dm)?, mat(&mut p, "o", dm, hq * vd)?);
                    let mut nw = |n: &Option<Norm>, role: &str, dim: usize| -> Result<Option<NormW>> {
                        n.as_ref().map(|n| norm_w(n, p.remove(role).map(|x| x.1), dim)).transpose()
                    };
                    let (q_norm, k_norm) = (nw(&a.q_norm, "q_norm", hd)?, nw(&a.k_norm, "k_norm", hd)?);
                    let norm = norm_w(&b.norm_in, p.remove("norm_in").map(|x| x.1), dm)?;
                    let rope = a.rope.as_ref().map(|r| rope_w(&gpu, r)).transpose()?;
                    let sinks = match a.sinks {
                        true => match p.remove("sinks") {
                            Some((_, v)) if v.len() == hq => Some(gpu.upload(&v)?),
                            other => return err(format!("sinks of {} values for {hq} heads", other.map_or(0, |x| x.1.len()))),
                        },
                        false => None,
                    };
                    let window = match a.window {
                        Some(w) => u32::try_from(w).ok().filter(|&w| w > 0).ok_or_else(|| Error(format!("a window of {w} positions")))?,
                        None => 0,
                    };
                    Layer::Attn { norm, q, k, v, o, q_norm, k_norm, heads: hq, kv: hk, hd, vd, scale: a.scale, rope, res, window, sinks }
                }
                Body::Ffn(Ffn::Mlp(_)) => {
                    let (gate, up, down) = (mat(&mut p, "gate", inter, dm)?, mat(&mut p, "up", inter, dm)?, mat(&mut p, "down", dm, inter)?);
                    Layer::Mlp { norm: norm_w(&b.norm_in, p.remove("norm_in").map(|x| x.1), dm)?, gate, up, down, res }
                }
                Body::Ffn(Ffn::Moe(m)) => {
                    let e = m.experts;
                    let norm = norm_w(&b.norm_in, p.remove("norm_in").map(|x| x.1), dm)?;
                    let router = mat(&mut p, "router", e, dm)?;
                    let held = experts_held.take().ok_or_else(|| Error("a mixture of experts with no experts".into()))?;
                    let inter = held.inter(e, dm)?;
                    let shared = match &m.shared {
                        Some(_) => Some((mat(&mut p, "shared_gate", si, dm)?, mat(&mut p, "shared_up", si, dm)?, mat(&mut p, "shared_down", dm, si)?)),
                        None => None,
                    };
                    let score = match m.router.score {
                        RouterScore::Softmax => 0,
                        RouterScore::Sigmoid => 1,
                        _ => 2,
                    };
                    Layer::Moe {
                        norm,
                        router,
                        held,
                        experts: e,
                        topk: m.router.top_k,
                        inter,
                        score,
                        renorm: m.router.renorm,
                        scale: m.router.scale,
                        shared,
                        res,
                    }
                }
                _ => return err("a block the Metal backend does not run"),
            });
        }
        // (a pass bounded by construction: the chunk whose pass at the context's end is expected well within its deadline, or the refusal of a model and
        // context whose one-token pass is too long)
        // (the head's weights where the stage is the last: its own, or the tied embedding's)
        let head_w = match (cut.last, &head, &embed) {
            (false, _, _) => 0.0,
            (true, Some(h), _) => h.work(),
            (true, None, e) => e.as_ref().map_or(0.0, Lin::work),
        };
        let run: Vec<Step> = match &d.looped {
            None => (0..layers.len()).map(|layer| Step { layer, renorm: false }).collect(),
            Some(l) => {
                let normed = l.between == crate::runtime::kinds::Between::FinalNorm;
                d.order().into_iter().map(|(layer, pass)| Step { layer, renorm: normed && pass > 0 && layer == l.blocks.0 }).collect()
            }
        };
        let cost = Self::cost_of(run.iter().map(|s| &layers[s.layer]), head_w);
        let chunk = cost.chunk(ctx.max(1), CHUNK.min(ctx.max(1)))?;
        let scratch = Self::scratch(&gpu, &desc, &layers, chunk, HEAD_ROWS)?;
        let mut m = MetalModel {
            gpu,
            desc,
            cut,
            layers,
            run,
            layer_of,
            embed,
            final_norm,
            head,
            logits,
            eos: Vec::new(),
            ctx,
            chunk,
            seqs: vec![Seq::default()],
            scratch,
            flights: Vec::new(),
            next: 0,
            landed: 0,
            broken: None,
            cost,
            exact: crate::dynamic::exact(),
        };
        m.flights = m.flights_of(chunk, HEAD_ROWS)?;
        Ok(m)
    }

    /// The entries of a row of the head's product: an own dense head is cut to the vocabulary's rows; a packed head writes its pack's rows and a tied one the
    /// embedding's, of which only the vocabulary's are read. A stage that is not the last has no head.
    fn head_width(&self) -> usize {
        match self.cut.last {
            true => self.head.as_ref().or(self.embed.as_ref()).map_or(0, Lin::rows),
            false => 0,
        }
    }

    fn flights_of(&self, rows: usize, heads: usize) -> Result<Vec<Flight>> {
        (0..FLIGHTS).map(|_| Flight::new(&self.gpu, rows, heads, self.head_width())).collect()
    }

    /// What a pass of these layers (in the order they run) costs (`PassCost`): every matrix a token's products read (of experts, the chosen ones' share) and the head's
    /// `head` weights; each attention's query width and window.
    fn cost_of<'a>(layers: impl Iterator<Item = &'a Layer>, head: f64) -> super::PassCost {
        let lin = Lin::work;
        let mut c = super::PassCost { params: head, attn: Vec::new() };
        for l in layers {
            match l {
                Layer::Attn { q, k, v, o, heads, hd, vd, window, .. } => {
                    c.params += lin(q) + lin(k) + lin(v) + lin(o);
                    c.attn.push((super::PassCost::attn_width(*heads, *hd, *vd), *window as usize));
                }
                Layer::Moe { router, held, experts, topk, shared, .. } => {
                    c.params += lin(router) + held.work() * *topk as f64 / (*experts).max(1) as f64;
                    if let Some((a, b, d)) = shared {
                        c.params += lin(a) + lin(b) + lin(d);
                    }
                }
                Layer::Mlp { gate, up, down, .. } => c.params += lin(gate) + lin(up) + lin(down),
            }
        }
        c
    }

    /// Exact replies held on this GPU before anything is served with them: a sequence's logits after a prompt, and after a token of its reply, are to the bit
    /// the same read whole, read in three parts and, where there is room for another sequence, beside its rows. The mode is refused in words where one is not.
    pub fn take_exact(&mut self) -> Result<()> {
        let refused = |what: &str| Error(crate::dynamic::exact_refused(&format!("on this Apple GPU {what}")));
        let n = 150.min(self.ctx.saturating_sub(2)).min(self.chunk.saturating_sub(1));
        if n < 4 {
            return Err(refused("the context holds no prompt to compare"));
        }
        let ids = |n: usize, by: usize| (0..n).map(|i| ((i * by + 5) % self.desc.vocab.max(1)) as u32).collect::<Vec<u32>>();
        let (prompt, other) = (ids(n, 37), ids(3, 11));
        let bits = |l: Vec<f32>| l.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        let want = (bits(self.forward_last(0, &prompt, 0)?), bits(self.forward_last(0, &prompt[..1], n)?));
        self.seqs[0].held = 0;
        let (a, b) = (n / 3, n - 1);
        self.forward_last(0, &prompt[..a], 0)?;
        self.forward_last(0, &prompt[a..b], a)?;
        let parts = (bits(self.forward_last(0, &prompt[b..], b)?), bits(self.forward_last(0, &prompt[..1], n)?));
        self.seqs[0].held = 0;
        if parts != want {
            return Err(refused("a prompt read in parts gives other last bits than the prompt read whole"));
        }
        if self.seqs.len() > 1 {
            self.forward_last(1, &other, 0)?;
            let beside = Row::new(other[0], other.len(), &[1]);
            self.round(&[beside], &[PrefillJob { pages: &[0], start: 0, tokens: &prompt, last: true }])?;
            let first = bits(ModelStep::logits(self, 1)?);
            self.round(&[Row::new(other[1], other.len() + 1, &[1]), Row::new(prompt[0], n, &[0])], &[])?;
            let then = bits(ModelStep::logits(self, 1)?);
            (0..2).for_each(|s| self.seqs[s].held = 0);
            if (first, then) != want {
                return Err(refused("a reply beside another has other last bits than alone"));
            }
        }
        crate::dynamic::exact_way_is(crate::dynamic::ExactWay::Batched);
        Ok(())
    }

    /// The prompt chunk the model was sized to (`PassCost::chunk`).
    pub fn chunk_tokens(&self) -> usize {
        self.chunk
    }

    /// A check's: passes of at most `n` tokens (at most the scratch's).
    #[cfg(test)]
    pub(crate) fn set_chunk(&mut self, n: usize) {
        self.chunk = n.min(self.chunk).max(1);
    }

    /// The scratch of passes of up to `rows` tokens, `heads` of them asked for logits.
    fn scratch(gpu: &Gpu, desc: &ModelDesc, layers: &[Layer], rows: usize, heads: usize) -> Result<Scratch> {
        let d = desc.hidden;
        let (mut qw, mut kw, mut aw, mut iw) = (0, 0, 0, 0);
        let (mut ew, mut pk, mut gw, mut moe) = (0, 0, 0, false);
        for l in layers {
            match l {
                Layer::Attn { heads, kv, hd, vd, .. } => {
                    qw = qw.max(heads * hd);
                    kw = kw.max(kv * hd.max(vd));
                    aw = aw.max(heads * vd);
                }
                Layer::Mlp { gate, .. } => iw = iw.max(gate.rows()),
                Layer::Moe { experts, topk, inter, shared, .. } => {
                    moe = true;
                    ew = ew.max(*experts);
                    pk = pk.max(*topk);
                    gw = gw.max(*inter);
                    iw = iw.max(shared.as_ref().map_or(0, |s| s.0.rows()));
                }
            }
        }
        let f = |n: usize| gpu.buffer(4 * rows * n.max(1));
        Ok(Scratch {
            rows,
            x: f(d)?,
            h: f(d)?,
            q: f(qw)?,
            k: f(kw)?,
            v: f(kw)?,
            a: f(aw)?,
            o: f(d)?,
            g: f(iw)?,
            u: f(iw)?,
            last: gpu.buffer(4 * d * heads)?,
            moe: match moe {
                true => Some(MoeScratch {
                    logits: f(ew)?,
                    ids: f(pk)?,
                    w: f(pk)?,
                    plan: Plan::new(gpu, rows * pk)?,
                    gu: f(pk * 2 * gw)?,
                    act: f(pk * gw)?,
                    ey: f(pk * d)?,
                    sh: f(d)?,
                }),
                false => None,
            },
        })
    }

    /// The bytes the weights hold on the GPU.
    pub fn weights_bytes(&self) -> usize {
        let l: usize = self
            .layers
            .iter()
            .map(|l| match l {
                Layer::Attn { q, k, v, o, .. } => q.bytes() + k.bytes() + v.bytes() + o.bytes(),
                Layer::Mlp { gate, up, down, .. } => gate.bytes() + up.bytes() + down.bytes(),
                Layer::Moe { router, held, shared, .. } => {
                    router.bytes() + held.bytes() + shared.as_ref().map_or(0, |(g, u, d)| g.bytes() + u.bytes() + d.bytes())
                }
            })
            .sum();
        l + self.embed.as_ref().map_or(0, Lin::bytes) + self.head.as_ref().map_or(0, Lin::bytes)
    }

    /// Each layer's weights' bytes and its keys' and values' bytes a token (f32; every pass's of a looped run), by the model's layer up to the last held (zero for a layer before the
    /// stage's); the embedding's and the head's bytes (a tied head's: none of its own).
    pub fn layer_costs(&self) -> (Vec<(usize, usize)>, usize, usize) {
        let mut out = vec![(0, 0); self.layer_of.last().map_or(0, |l| l + 1)];
        for (i, (l, &at)) in self.layers.iter().zip(&self.layer_of).enumerate() {
            let passes = self.run.iter().filter(|s| s.layer == i).count();
            let (w, kv) = match l {
                Layer::Attn { q, k, v, o, kv, hd, vd, .. } => (q.bytes() + k.bytes() + v.bytes() + o.bytes(), 4 * kv * (hd + vd)),
                Layer::Mlp { gate, up, down, .. } => (gate.bytes() + up.bytes() + down.bytes(), 0),
                Layer::Moe { router, held, shared, .. } => {
                    (router.bytes() + held.bytes() + shared.as_ref().map_or(0, |(g, u, d)| g.bytes() + u.bytes() + d.bytes()), 0)
                }
            };
            out[at].0 += w;
            out[at].1 += kv * passes;
        }
        (out, self.embed.as_ref().map_or(0, Lin::bytes), self.head.as_ref().map_or(0, Lin::bytes))
    }

    /// The bytes every slot's keys and values hold.
    pub fn cache_bytes(&self) -> u64 {
        self.seqs.iter().flat_map(|s| &s.kv).map(|(k, v)| (k.bytes() + v.bytes()) as u64).sum()
    }

    pub fn vocab(&self) -> usize {
        self.desc.vocab
    }

    /// The tokens slot 0's sequence holds.
    pub fn held_tokens(&self) -> usize {
        self.seqs[0].held
    }

    /// Room for `n` sequences at once (at least one), a slot each, every one empty; and for a step of a token of each.
    pub fn set_users(&mut self, n: usize) -> Result<()> {
        self.seqs = (0..n.max(1)).map(|_| Seq::default()).collect();
        if n > HEAD_ROWS || n > self.scratch.rows {
            let (rows, heads) = (self.scratch.rows.max(n), HEAD_ROWS.max(n));
            self.scratch = Self::scratch(&self.gpu, &self.desc, &self.layers, rows, heads)?;
            self.flights = self.flights_of(rows, heads)?;
        }
        Ok(())
    }

    /// The tokens of the sequence in `slot` from position `start` (where it holds `start` tokens) run through every block, their keys and values kept; the
    /// logits of the last. The whole model's alone (a stage's is `stage`).
    pub fn forward_last(&mut self, slot: usize, tokens: &[u32], start: usize) -> Result<Vec<f32>> {
        if !self.cut.whole() {
            return err(format!("layers {}..{} of the model: a stage runs its pass through `stage`", self.cut.layers.0, self.cut.layers.1));
        }
        match self.pass(slot, StageIn::Tokens(tokens), start, 1)? {
            StageOut::Logits(mut l) => l.pop().ok_or_else(|| Error("a pass gave no logits".into())),
            StageOut::Rows(_) => err("the whole model gave no logits"),
        }
    }

    /// A stage's pass (`Cut`): `input` (the tokens on the first stage, the stage before's boundary on a later one) of the sequence in `slot` from position
    /// `start` (where it holds `start` tokens) through the stage's layers, their keys and values kept; the boundary for the stage after, or on the last
    /// stage the logits of the last `head_rows` tokens (1 to `HEAD_ROWS`). The boundary is the residual rounded to bf16 (the whole model keeps it f32: a
    /// model cut in stages is not bit for bit the whole one).
    pub fn stage(&mut self, slot: usize, input: StageIn, start: usize, head_rows: usize) -> Result<StageOut> {
        if slot >= self.seqs.len() {
            return err(format!("slot {slot} of {}", self.seqs.len()));
        }
        if start != self.seqs[slot].held {
            return err(format!("a pass at position {start}, where the sequence holds {} tokens", self.seqs[slot].held));
        }
        self.pass(slot, input, start, head_rows)
    }

    /// Forget the sequence in `slot` (its next pass starts at position 0; its keys and values are written over).
    pub fn reset(&mut self, slot: usize) -> Result<()> {
        let s = self.seqs.get_mut(slot).ok_or_else(|| Error(format!("no slot {slot}")))?;
        s.held = 0;
        Ok(())
    }

    /// The sequence in `slot` put back to its first `n` tokens (its later positions are written over by the next pass): a chunk refused after some of its
    /// passes ran leaves the slot where the chunk began (#1311). Nothing where it holds `n` or fewer.
    pub fn back_to(&mut self, slot: usize, n: usize) -> Result<()> {
        let s = self.seqs.get_mut(slot).ok_or_else(|| Error(format!("no slot {slot}")))?;
        s.held = s.held.min(n);
        Ok(())
    }

    /// The sequences it has room for (`set_users`), a slot each.
    pub fn users(&self) -> usize {
        self.seqs.len()
    }

    /// The layers held, in the order a pass runs them (`run`).
    fn in_order(&self) -> impl Iterator<Item = &Layer> {
        self.run.iter().map(|s| &self.layers[s.layer])
    }

    /// The keys and values of the sequence in `slot` (every attention layer the model runs, the whole context), made where they are not yet: at its
    /// first pass, or before it (`make_all_caches`).
    fn make_caches(&mut self, slot: usize) -> Result<()> {
        if self.seqs[slot].kv.is_empty() {
            let mut kv = Vec::new();
            for l in self.in_order() {
                if let Layer::Attn { kv: n, hd, vd, .. } = l {
                    let rows = cache_rows(self.ctx);
                    kv.push((self.gpu.buffer(2 * rows * n * hd)?, self.gpu.buffer(2 * rows * n * vd)?));
                }
            }
            self.seqs[slot].kv = kv;
        }
        Ok(())
    }

    /// Every slot's keys and values made now, not at its first pass (a range worker's `prepare` makes its sessions' room, which it then reports).
    pub fn make_all_caches(&mut self) -> Result<()> {
        (0..self.seqs.len()).try_for_each(|s| self.make_caches(s))
    }

    /// The tokens the sequence in `slot` holds.
    pub fn held_at(&self, slot: usize) -> usize {
        self.seqs.get(slot).map_or(0, |s| s.held)
    }

    /// The context the model was sized for.
    pub fn context(&self) -> usize {
        self.ctx
    }

    /// The bytes one slot's keys and values take (made at its first pass): every attention layer the stage runs, the whole context, bf16.
    pub fn kv_bytes_per_slot(&self) -> u64 {
        self.in_order()
            .map(|l| match l {
                Layer::Attn { kv, hd, vd, .. } => (2 * cache_rows(self.ctx) * kv * (hd + vd)) as u64,
                _ => 0,
            })
            .sum()
    }

    /// One sequence's pass, run to its end: `input` in `slot` from position `start`; the boundary, or the last stage's logits of the last `head_rows` tokens.
    fn pass(&mut self, slot: usize, input: StageIn, start: usize, head_rows: usize) -> Result<StageOut> {
        let len = match &input {
            StageIn::Tokens(v) => v.len(),
            StageIn::Rows(v) => v.len() / self.desc.hidden.max(1),
        };
        if self.cut.last && (head_rows == 0 || head_rows > HEAD_ROWS.min(len.max(1))) {
            return err(format!("the logits of {head_rows} tokens: 1 to {} (the pass's, and {HEAD_ROWS})", HEAD_ROWS.min(len.max(1))));
        }
        let heads: Vec<usize> = if self.cut.last { (len - head_rows.min(len)..len).collect() } else { Vec::new() };
        self.run_stage(input, &[Run { slot, start, len }], 0, &heads)
    }

    /// A step of a stage (`stage`) of a token of each of several sequences, in one pass: `rows` each sequence's slot and the tokens it holds, `input` their
    /// tokens or their rows of the boundary; the boundary of each, or on the last stage the logits of each, bit for bit what the sequence's own pass
    /// of its token gives (`Pass::written`).
    pub fn stage_step(&mut self, rows: &[(usize, usize)], input: StageIn) -> Result<StageOut> {
        if let Some(&(slot, start)) = rows.iter().find(|r| self.seqs.get(r.0).is_none_or(|s| s.held != r.1)) {
            return err(format!("a row at position {start} of slot {slot} of {}, which holds {} tokens", self.seqs.len(), self.held_at(slot)));
        }
        let runs: Vec<Run> = rows.iter().map(|&(slot, start)| Run { slot, start, len: 1 }).collect();
        let heads: Vec<usize> = if self.cut.last { (0..rows.len()).collect() } else { Vec::new() };
        self.run_stage(input, &runs, rows.len(), &heads)
    }

    /// `launch_pass` run to its end: the boundary of the pass's rows, or on the last stage the logits of its rows `heads`.
    fn run_stage(&mut self, input: StageIn, runs: &[Run], written: usize, heads: &[usize]) -> Result<StageOut> {
        let f = self.launch_pass(input, runs, written, heads, &[])?;
        self.land_pass(f)?;
        if !self.cut.last {
            // (the boundary: each value rounded to the nearest bf16, ties to even, as the reference rounds)
            let len: usize = runs.iter().map(|r| r.len).sum();
            let x = &self.scratch.x.read::<f32>()[..len * self.desc.hidden];
            return Ok(StageOut::Rows(x.iter().map(|&v| (crate::runtime::reference::bf16(v).to_bits() >> 16) as u16).collect()));
        }
        Ok(StageOut::Logits((0..heads.len()).map(|r| self.logits_of(f, r)).collect::<Result<_>>()?))
    }

    /// Head row `r` of the pass in flight buffers `f`, once it is waited for: each product through the head's rule.
    fn logits_of(&self, f: usize, r: usize) -> Result<Vec<f32>> {
        let (l, w) = (self.logits.as_ref().ok_or_else(|| Error("the last stage has no head".into()))?, self.head_width());
        if r >= self.flights[f].heads {
            return err(format!("no row {r} in the last step's {}", self.flights[f].heads));
        }
        let z = &self.flights[f].logits.read::<f32>()[r * w..][..self.desc.vocab];
        Ok(z.iter().enumerate().map(|(i, &z)| l.one_at(i, z)).collect())
    }

    /// The head's rule where the GPU applies it (`Pass::largest`); None where a logit also takes a soft cap, a correction or a factor of its entry's own: the
    /// host then finds each row's largest.
    fn head_rule(&self) -> Option<HeadRule> {
        let l = self.logits.as_ref()?;
        let h = &l.head;
        let rounds = match h.rounding {
            Rounding::F32 => 0,
            Rounding::Once => 1,
            Rounding::Twice => 2,
        };
        (h.softcap.is_none() && l.fix.is_none() && l.chan.is_none()).then_some(HeadRule { rounds, scale: h.scale, masked: h.masked.unwrap_or((0, 0)) })
    }

    /// The largest logit of each head row of the pass in flight buffers `f`, once it is waited for.
    fn samples(&self, f: usize) -> Result<Vec<Sample>> {
        let t = &self.flights[f];
        match self.head_rule() {
            Some(_) => {
                let (chosen, largest) = (&t.chosen.read::<u32>()[..t.heads], &t.largest.read::<f32>()[..t.heads]);
                Ok(chosen.iter().zip(largest).map(|(&token, &logit)| Sample { token, logit, logprob: None }).collect())
            }
            None => (0..t.heads).map(|r| Ok(crate::runtime::cpu::largest(&self.logits_of(f, r)?))).collect(),
        }
    }

    /// The pass in flight buffers `f` waited for (nothing where it was). One that failed, or did not end by its deadline, may still write the scratch and the
    /// caches: the model refuses every later pass.
    fn land_pass(&mut self, f: usize) -> Result<()> {
        if let Some((pass, within)) = self.flights[f].pass.take() {
            if let Err(e) = pass.wait(within) {
                self.broken = Some(e.msg.clone());
                return Err(e);
            }
        }
        self.landed = f;
        Ok(())
    }

    /// Every pass in flight waited for, its samples still to be asked: before the host reads or writes what a pass does.
    fn settle(&mut self) -> Result<()> {
        let last = self.landed;
        (0..self.flights.len()).try_for_each(|f| self.land_pass(f))?;
        self.landed = last;
        Ok(())
    }

    /// A pass given to the GPU: the batch `input` (the tokens on the first stage, the boundary of the stage before on a later one), its rows those of `runs`
    /// one after another, each run's keys and values stored in, and its attention reading, its own slot's caches; the products, the norms and the MLPs over
    /// the whole batch, whose first `written` rows are replies' (`Pass::written`). On the last stage the logits of the batch's rows `heads`. `after` are the
    /// batch's tokens the pass before this one chooses, each with its head row there. Returns the flight buffers it uses (`land_pass`, then `logits_of` and `samples`); each run's sequence holds its tokens from here
    /// on, and a pass that was refused changed nothing.
    fn launch_pass(&mut self, input: StageIn, runs: &[Run], written: usize, heads: &[usize], after: &[(usize, usize)]) -> Result<usize> {
        let (d, ctx) = (self.desc.hidden, self.ctx);
        let t: usize = runs.iter().map(|r| r.len).sum();
        if let Some(why) = &self.broken {
            return Err(super::gpu::lost(format!("the model is unusable after a pass that failed ({why}): load it again")));
        }
        if t == 0 || t > self.scratch.rows {
            return err(format!("{t} tokens in a pass of at most {}", self.scratch.rows));
        }
        for (i, r) in runs.iter().enumerate() {
            if r.slot >= self.seqs.len() || runs[..i].iter().any(|o| o.slot == r.slot) {
                let slots: Vec<usize> = runs.iter().map(|r| r.slot).collect();
                return err(format!("a pass of the slots {slots:?}: each a slot of its own of the {}", self.seqs.len()));
            }
            if r.start.checked_add(r.len).is_none_or(|e| e > ctx) {
                return err(format!("{} tokens after {}, where the context holds {ctx}", r.len, r.start));
            }
        }
        let room = self.scratch.last.bytes() / (4 * d.max(1));
        if heads.len() > room || heads.iter().any(|&h| h >= t) {
            return err(format!("the logits of the rows {heads:?} of a pass of {t} tokens, where the head holds {room}"));
        }
        let (now, before) = (self.next, (self.next + FLIGHTS - 1) % FLIGHTS);
        if self.flights[now].pass.is_some() {
            return err(format!("a pass launched over {FLIGHTS} that are not finished"));
        }
        if let Some(a) = after.iter().find(|a| a.0 >= t || a.1 >= self.flights[before].heads || self.head_rule().is_none()) {
            return err(format!("token {} of a pass after row {} of a pass of {} rows", a.0, a.1, self.flights[before].heads));
        }
        // (each slot's keys and values, made the first time it runs)
        runs.iter().try_for_each(|r| self.make_caches(r.slot))?;
        let pos: Vec<u32> = runs.iter().flat_map(|r| r.start..r.start + r.len).map(|p| p as u32).collect();
        let most = pos.iter().map(|&p| p as usize + 1).max().unwrap_or(1);
        let s = &mut self.scratch;
        // (what the first launch embeds: None on a later stage, whose residual is the boundary it is given)
        let embed = match (input, self.cut.first, &self.embed) {
            (StageIn::Tokens(tokens), true, Some(e)) => {
                if tokens.len() != t {
                    return err(format!("{} tokens for a batch of {t}", tokens.len()));
                }
                if let Some(tok) = tokens.iter().find(|&&tok| tok as usize >= self.desc.vocab) {
                    return err(format!("token {tok} past the vocabulary of {}", self.desc.vocab));
                }
                self.flights[now].token.write(0, tokens);
                Some(e)
            }
            (StageIn::Rows(rows), false, _) => {
                if rows.len() != t * d {
                    return err(format!("a boundary of {} values, not whole rows of {d}", rows.len()));
                }
                s.x.write(0, &rows.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>());
                None
            }
            (StageIn::Tokens(_), _, _) => {
                return err(format!("layers {}..{}: a later stage takes the boundary of the stage before, not tokens", self.cut.layers.0, self.cut.layers.1))
            }
            (StageIn::Rows(_), _, _) => return err("the first stage takes tokens, not a boundary"),
        };
        self.flights[now].pos.write(0, &pos);
        if !after.is_empty() {
            let mut from = vec![NOT_AFTER; t];
            after.iter().for_each(|&(i, row)| from[i] = row as u32);
            self.flights[now].after.write(0, &from);
        }
        let (f, s) = (&self.flights[now], &self.scratch);
        let g = self.gpu.clone();
        let mut p = g.pass()?;
        p.written(written);
        p.exact(self.exact);
        if let Some(e) = embed {
            if !after.is_empty() {
                p.take_chosen(&f.token, &f.after, t, &self.flights[before].chosen, self.flights[before].heads)?;
            }
            // (times the embedding's factor in bf16, as the reference)
            e.embed(&mut p, &f.token, &s.x, t, crate::runtime::reference::bf16(self.desc.embed.scale))?;
        }
        let norm = |p: &mut super::gpu::Pass, n: &NormW, x: &Buf, y: &Buf, dim: usize, rows: usize| p.rms_norm(x, 0, &n.w, y, 0, dim, rows, n.eps, n.mode);
        // (each run's rows of the batch)
        let parts: Vec<(usize, std::ops::Range<usize>)> = runs
            .iter()
            .scan(0, |at, r| {
                *at += r.len;
                Some((r.slot, *at - r.len..*at))
            })
            .collect();
        let mut block = 0;
        for step in &self.run {
            // (a looped run's next pass: the residual through the final norm, in place)
            if let (true, Some(fw)) = (step.renorm, &self.final_norm) {
                norm(&mut p, fw, &s.x, &s.x, d, t)?;
            }
            match &self.layers[step.layer] {
                Layer::Attn { norm: nw, q, k, v, o, q_norm, k_norm, heads, kv, hd, vd, scale, rope, res, window, sinks } => {
                    let at = block;
                    block += 1;
                    let caches =
                        |slot: usize| self.seqs[slot].kv.get(at).ok_or_else(|| Error("a slot's keys and values for fewer blocks than the model's".into()));
                    norm(&mut p, nw, &s.x, &s.h, d, t)?;
                    p.beside(|p| {
                        q.product(p, &s.h, &s.q, t)?;
                        k.product(p, &s.h, &s.k, t)?;
                        v.product(p, &s.h, &s.v, t)
                    })?;
                    p.beside(|p| {
                        q_norm.as_ref().map_or(Ok(()), |n| norm(p, n, &s.q, &s.q, *hd, t * heads))?;
                        k_norm.as_ref().map_or(Ok(()), |n| norm(p, n, &s.k, &s.k, *hd, t * kv))
                    })?;
                    if let Some(r) = rope {
                        p.beside(|p| {
                            p.rope(&s.q, &f.pos, &r.inv, *heads, *hd, r.dim as usize, r.style, r.af, t)?;
                            p.rope(&s.k, &f.pos, &r.inv, *kv, *hd, r.dim as usize, r.style, r.af, t)
                        })?;
                    }
                    let shape = AttnShape { heads: *heads, kv: *kv, hd: *hd, vd: *vd, scale: *scale };
                    p.beside(|p| {
                        parts.iter().try_for_each(|(slot, rows)| {
                            let (kc, vc) = caches(*slot)?;
                            p.kv_store(&s.k, kc, &f.pos, kv * hd, rows.clone(), ctx)?;
                            p.kv_store(&s.v, vc, &f.pos, kv * vd, rows.clone(), ctx)
                        })
                    })?;
                    p.beside(|p| {
                        parts.iter().try_for_each(|(slot, rows)| {
                            let (kc, vc) = caches(*slot)?;
                            p.attention(&s.q, kc, vc, &s.a, &f.pos, shape, rows.clone(), ctx, *window as usize, sinks.as_ref())
                        })
                    })?;
                    o.product(&mut p, &s.a, &s.o, t)?;
                    p.add_scaled(&s.x, &s.o, t * d, *res)?;
                }
                Layer::Moe { norm: nw, router, held, experts, topk, inter, score, renorm, scale, shared, res } => {
                    let ms = s.moe.as_ref().ok_or_else(|| Error("a mixture of experts with no scratch of its own".into()))?;
                    let (pairs, i) = (t * topk, *inter);
                    // (each launch below holds its buffers to the numbers it is given: the launchers' checks)
                    norm(&mut p, nw, &s.x, &s.h, d, t)?;
                    router.product(&mut p, &s.h, &ms.logits, t)?;
                    let plan = held.takes_plans().then_some(&ms.plan);
                    p.moe_route(&ms.logits, &ms.ids, &ms.w, *experts, *topk, *score, *renorm, *scale, t, plan)?;
                    let of = Pairs { ids: &ms.ids, plan, n: pairs, experts: *experts, topk: *topk, each: *topk };
                    held.gate_up(&mut p, &s.h, &ms.gu, &of, i)?;
                    p.silu_halves(&ms.gu, &ms.act, pairs, i)?;
                    held.down(&mut p, &ms.act, &ms.ey, &of, d)?;
                    if let Some((sg, su, sd)) = shared {
                        Self::gated(&mut p, (sg, su, sd), s, &ms.sh, t)?;
                    }
                    p.moe_sum(&ms.ey, &ms.w, shared.as_ref().map(|_| &ms.sh), &s.o, d, *topk, t)?;
                    p.add_scaled(&s.x, &s.o, t * d, *res)?;
                }
                Layer::Mlp { norm: nw, gate, up, down, res } => {
                    norm(&mut p, nw, &s.x, &s.h, d, t)?;
                    Self::gated(&mut p, (gate, up, down), s, &s.o, t)?;
                    p.add_scaled(&s.x, &s.o, t * d, *res)?;
                }
            }
        }
        // (the last stage: the rows asked, the final norm, the head's product, and each row's largest where the GPU applies the head's rule)
        if let (true, false, Some(fw)) = (self.cut.last, heads.is_empty(), &self.final_norm) {
            let k = heads.len();
            p.beside(|p| heads.iter().enumerate().try_for_each(|(i, &row)| p.rms_norm(&s.x, 4 * row * d, &fw.w, &s.last, 4 * i * d, d, 1, fw.eps, fw.mode)))?;
            let head = self.head.as_ref().or(self.embed.as_ref()).ok_or_else(|| Error("the last stage has no head".into()))?;
            head.product(&mut p, &s.last, &f.logits, k)?;
            if let Some(rule) = self.head_rule() {
                p.largest(&f.logits, &f.chosen, &f.largest, k, self.head_width(), self.desc.vocab, rule)?;
            }
        }
        // (a pass waits for those before it too: its deadline begins with what is left of theirs)
        let waits = self.flights.iter().filter_map(|f| f.pass.as_ref()).map(|w| w.1).sum::<std::time::Duration>();
        let pass = (p.commit(), waits + self.cost.deadline(t, most));
        let f = &mut self.flights[now];
        (f.pass, f.heads) = (Some(pass), heads.len());
        self.next = (now + 1) % FLIGHTS;
        runs.iter().for_each(|r| self.seqs[r.slot].held = r.start + r.len);
        Ok(now)
    }

    /// A gated MLP of the normed residual (`Scratch::h`): out = down (silu(gate h) x (up h)).
    fn gated(p: &mut super::gpu::Pass, (gate, up, down): (&Lin, &Lin, &Lin), s: &Scratch, out: &Buf, t: usize) -> Result<()> {
        p.beside(|p| {
            gate.product(p, &s.h, &s.g, t)?;
            up.product(p, &s.h, &s.u, t)
        })?;
        p.silu_mul(&s.g, &s.u, &s.g, t * gate.rows())?;
        down.product(p, &s.g, out, t)
    }

    /// The one slot of a step's `pages`, or the refusal of another.
    fn slot(&self, pages: &[i32]) -> Result<usize> {
        match pages {
            [s] if *s >= 0 && (*s as usize) < self.seqs.len() => Ok(*s as usize),
            _ => err(format!("the Metal backend has {} slots, a sequence in one of them, not {pages:?}", self.seqs.len())),
        }
    }
}

fn rope_w(gpu: &Gpu, r: &Rope) -> Result<RopeW> {
    let (inv, af) = crate::runtime::reference::rope::inv_freq(r);
    Ok(RopeW { inv: gpu.upload(&inv)?, dim: r.dim as u32, style: (r.style == RopeStyle::Interleaved) as u32, af })
}

impl ModelStep for MetalModel {
    fn window(&self) -> usize {
        self.ctx
    }
    fn chunk(&self) -> usize {
        self.chunk
    }
    fn pages(&self) -> usize {
        0
    }
    fn slots(&self) -> Option<usize> {
        Some(self.seqs.len())
    }
    fn eos(&self) -> Vec<i64> {
        self.eos.clone()
    }
    fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
        let step = self.launch(&[], &[PrefillJob { pages, start, tokens, last }])?;
        Ok(self.finish(step)?.1.pop().flatten())
    }
    fn prefill_rows(&self) -> usize {
        self.seqs.len()
    }
    /// A few prompt tokens beside rows that are decoding, so that a reply being written does not stop for a long prompt: as many as a group of the
    /// products' kernel for the most tokens takes, which costs a token no more than a longer chunk's.
    fn prompt_budget(&self, rows: usize) -> usize {
        self.chunk.saturating_sub(rows).min(BESIDE)
    }
    fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
        let step = self.launch(rows, &[])?;
        Ok(self.finish(step)?.0)
    }
    /// The whole model's rounds are one pass: the rows that are decoding and the prompts' chunks beside them.
    fn one_step(&self) -> bool {
        self.cut.whole()
    }
    fn round(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Samples> {
        let step = self.launch(rows, jobs)?;
        self.finish(step)
    }
    /// The next pass is launched while one runs, where the GPU itself finds each row's largest logit (`head_rule`) for the next pass to read.
    fn overlaps(&self) -> bool {
        self.cut.whole() && self.head_rule().is_some()
    }
    fn launch(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Launched> {
        let (mut tokens, mut runs, mut heads, mut after) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in rows {
            after.extend(r.after.map(|row| (tokens.len(), row)));
            heads.push(tokens.len());
            runs.push(Run { slot: self.slot(r.pages)?, start: r.pos, len: 1 });
            tokens.push(if r.after.is_some() { 0 } else { r.token });
        }
        for j in jobs {
            runs.push(Run { slot: self.slot(j.pages)?, start: j.start, len: j.tokens.len() });
            tokens.extend_from_slice(j.tokens);
            heads.extend(j.last.then(|| tokens.len() - 1));
        }
        if let Some(r) = runs.iter().find(|r| r.start != self.seqs[r.slot].held) {
            return err(format!("a row at position {}, where the sequence holds {} tokens", r.start, self.seqs[r.slot].held));
        }
        if !self.cut.whole() {
            return err(format!("layers {}..{} of the model: a stage runs its pass through `stage`", self.cut.layers.0, self.cut.layers.1));
        }
        let tag = self.launch_pass(StageIn::Tokens(&tokens), &runs, rows.len(), &heads, &after)?;
        self.flights[tag].asked = (rows.len(), jobs.iter().map(|j| j.last).collect());
        Ok(Launched { done: None, tag })
    }
    fn finish(&mut self, l: Launched) -> Result<Samples> {
        self.land_pass(l.tag)?;
        let (rows, last) = std::mem::take(&mut self.flights[l.tag].asked);
        let mut samples = self.samples(l.tag)?.into_iter();
        let decoded = samples.by_ref().take(rows).collect();
        Ok((decoded, last.into_iter().map(|l| if l { samples.next() } else { None }).collect()))
    }
    /// (what a pass given up writes is waited for, so that its buffers are free; one that fails leaves the model unusable, which the next pass says)
    fn abandon(&mut self) {
        let _ = self.settle();
    }
    /// A finished sequence stays in its slot for a request that begins with its tokens (the whole model's; a stage's sequences are its coordinator's):
    /// its keys and values are the slot's own buffers, in the memory the GPU and the computer share, which a kept sequence holds and an empty slot
    /// holds too. The prompt cache on unified memory: nothing is copied out to keep it.
    fn keeps(&self) -> bool {
        self.cut.whole()
    }
    /// Cut back anywhere: a position's keys and values are its own row of the caches, and the rows past `upto` are written again as the sequence goes on.
    fn resume(&mut self, slot: i32, upto: usize) -> Result<usize> {
        let s = self.slot(&[slot])?;
        if upto == 0 || upto > self.seqs[s].held {
            return Ok(0);
        }
        self.seqs[s].held = upto;
        Ok(upto)
    }
    /// The first `upto` positions' rows of each block's caches copied from `from`'s buffers into `to`'s (the two in the shared memory: no pass of the GPU).
    fn share(&mut self, from: i32, to: i32, upto: usize) -> Result<usize> {
        let (f, t) = (self.slot(&[from])?, self.slot(&[to])?);
        let n = upto.min(self.seqs[f].held);
        if f == t || n == 0 || self.seqs[t].held != 0 || self.broken.is_some() {
            return Ok(0);
        }
        self.settle()?;
        self.make_caches(t)?;
        let ctx = cache_rows(self.ctx).max(1);
        let mut dst = std::mem::take(&mut self.seqs[t].kv);
        for ((sk, sv), (dk, dv)) in self.seqs[f].kv.iter().zip(dst.iter_mut()) {
            for (src, d) in [(sk, dk), (sv, dv)] {
                let width = src.bytes() / 2 / ctx;
                d.write(0, &src.read::<u16>()[..n * width]);
            }
        }
        self.seqs[t].kv = dst;
        self.seqs[t].held = n;
        Ok(n)
    }
    fn images(&mut self, _slot: i32, _prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        match images.is_empty() {
            true => Ok(()),
            false => Err(Error::of(crate::ffi::Kind::Request, NO_IMAGES.to_string())),
        }
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        self.logits_of(self.landed, row)
    }
    fn release(&mut self, pages: &[i32]) -> Result<()> {
        for &p in pages {
            let s = self.slot(&[p])?;
            self.seqs[s].held = 0;
        }
        Ok(())
    }
}

/// What the Metal backend says of a prompt with images.
pub const NO_IMAGES: &str = "the Metal backend reads text alone: a model's vision tower does not run on it yet";

impl crate::conv::Gen for MetalModel {
    fn capacity(&self) -> usize {
        self.ctx
    }

    fn held(&self) -> Option<crate::dev::Held> {
        Some(crate::dev::Held { weights: self.weights_bytes() as u64, kv: self.cache_bytes(), state: 0, kv_type: "bf16", state_type: "f32" })
    }

    fn as_step(&mut self, users: usize) -> Result<Option<(usize, &mut dyn ModelStep)>> {
        Ok(Some((users.clamp(1, self.seqs.len()), self as &mut dyn ModelStep)))
    }

    fn see(&mut self, images: Vec<std::sync::Arc<crate::vision::Image>>) -> Result<()> {
        match images.is_empty() {
            true => Ok(()),
            false => err(NO_IMAGES),
        }
    }

    fn own_speed(&self) -> bool {
        false
    }

    fn reply(&mut self, prompt: &[u32], o: &Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, Finish)> {
        if prompt.is_empty() || prompt.len() + 1 > self.ctx {
            return err(format!("{} prompt tokens, where the context holds {}", prompt.len(), self.ctx));
        }
        self.seqs[0].held = 0;
        // (a greedy reply's next step is launched before the one it goes on from is waited for: it reads that one's token on the GPU)
        let greedy = o.params.greedy();
        let ahead = greedy && self.overlaps();
        let mut next: Option<Launched> = None;
        let mut sampler = crate::sampler::Sampler::new(o.params.clone(), prompt);
        let mut s = None;
        for (i, part) in prompt.chunks(self.chunk).enumerate() {
            let at = i * self.chunk;
            s = self.prefill(&[0], at, part, at + part.len() == prompt.len())?;
        }
        let mut s = s.ok_or_else(|| Error("the prompt's last pass gave no sample".into()))?;
        let mut out = Vec::new();
        loop {
            let tok = if greedy { s.token } else { crate::sched::draw_row(&mut crate::sched::Step(self), 0, &mut sampler)?.0 };
            let ended = if !o.ignore_eos && (self.eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok)) {
                Some(Finish::Stop)
            } else {
                out.push(tok);
                match each(tok) {
                    false => Some(Finish::Stopped),
                    true => (out.len() >= o.max_new || prompt.len() + out.len() > self.ctx).then_some(Finish::Length),
                }
            };
            if let Some(why) = ended {
                self.settle()?;
                return Ok((out, why));
            }
            let at = prompt.len() + out.len() - 1;
            let step = match next.take() {
                Some(step) => step,
                None => self.launch(&[Row::new(tok, at, &[0])], &[])?,
            };
            if ahead && out.len() + 1 < o.max_new && at + 2 <= self.ctx {
                next = Some(self.launch(&[Row::after(0, at + 1, &[0])], &[])?);
            }
            s = self.finish(step)?.0[0];
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::runtime::describe::Source;
    use crate::runtime::reference::model::RefModel;
    use crate::runtime::reference::testing::fill;
    use std::collections::HashMap;

    /// A small Granite (the family's own description: attention of grouped keys with the release's multipliers, the scaled residual, the SwiGLU MLP, an
    /// own head with its logits' factor), or with queries' and keys' norms and a tied head (as Qwen's dense layout reads them: `qk`).
    pub(crate) fn config(qk: bool) -> serde_json::Value {
        let mut c = serde_json::json!({
            "architectures": ["GraniteForCausalLM"], "model_type": "granite", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
            "num_attention_heads": 8, "num_key_value_heads": 2, "vocab_size": 512, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "max_position_embeddings": 4096, "attention_multiplier": 0.125, "embedding_multiplier": 4.0, "residual_multiplier": 0.5, "logits_scaling": 2.0,
            "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false, "hidden_act": "silu"
        });
        if qk {
            c = serde_json::json!({
                "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
                "max_position_embeddings": 4096, "tie_word_embeddings": true, "hidden_act": "silu"
            });
        }
        c
    }

    /// Every tensor of `d` at its role's shape, drawn from its name (bf16 values, as a release's): norms in [0.5, 1.5], matrices in +-sqrt(3 / columns).
    pub(crate) fn tensors(d: &Described, inter: usize) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let desc = &d.desc;
        let (h, v) = (desc.hidden, desc.vocab);
        let mut t = HashMap::new();
        let bf = |x: Vec<f32>| x.into_iter().map(crate::runtime::reference::bf16).collect::<Vec<f32>>();
        let mut put = |name: &str, shape: Vec<usize>| {
            let n = shape.iter().product();
            let (lo, hi) = if shape.len() == 1 { (0.5, 1.5) } else { (-(3.0 / shape[1] as f32).sqrt(), (3.0 / shape[1] as f32).sqrt()) };
            t.insert(name.to_string(), (shape, bf(fill(name, n, lo, hi))));
        };
        put(&d.embed, vec![v, h]);
        put(&d.final_norm, vec![h]);
        if let Some(n) = &d.head {
            put(n, vec![v, h]);
        }
        for (b, roles) in desc.blocks.iter().zip(&d.blocks) {
            for (role, s) in roles {
                let Source::Tensor(name) = s else { panic!("{role}: a source of several tensors") };
                let shape = match (&b.body, role.as_str()) {
                    (_, "norm_in") => vec![h],
                    (Body::Mixer(Mixer::Attention(a)), r) => match r {
                        "q" => vec![a.heads * a.head_dim, h],
                        "k" => vec![a.kv_heads * a.head_dim, h],
                        "v" => vec![a.kv_heads * a.v_head_dim, h],
                        "o" => vec![h, a.heads * a.v_head_dim],
                        "q_norm" | "k_norm" => vec![a.head_dim],
                        r => panic!("an attention role {r}"),
                    },
                    (_, "gate" | "up") => vec![inter, h],
                    (_, "down") => vec![h, inter],
                    (_, r) => panic!("a role {r}"),
                };
                put(name, shape);
            }
        }
        t
    }

    /// The largest difference of `got` from `want` over `want`'s largest magnitude.
    fn rel(got: &[f32], want: &[f32]) -> f32 {
        crate::runtime::reference::testing::rel(got, want)
    }

    /// Where the values of the layer of place `at` (from 0) may lie in f32 on Metal beside the reference's: five products a layer before it, and its own.
    fn near(at: usize, hidden: usize, row: &[f32]) -> f32 {
        crate::runtime::reference::testing::f32_sums_apart(5 * at + 1, hidden, row.iter().fold(0f32, |a, x| a.max(x.abs())))
    }

    /// The reference's attention layers' caches of the sequence it runs, in order, with their descriptions.
    fn caches(want: &mut RefModel) -> impl Iterator<Item = (&crate::runtime::kinds::Attn, &mut crate::runtime::reference::attention::KvCache)> {
        let slot = want.slot.at;
        want.layers.iter_mut().filter_map(move |l| {
            let Body::Mixer(Mixer::Attention(a)) = &l.block.body else { return None };
            match l.seqs.entry(slot).or_insert_with(|| crate::runtime::reference::SeqState::Attention(Default::default())) {
                crate::runtime::reference::SeqState::Attention(c) => Some((a, c)),
                _ => None,
            }
        })
    }

    /// What `run` gives of the reference `want` on the tokens that `ms` (a model whole, or its stages in order) ran last in their slot 0, those from
    /// position `from` on, where each layer goes on from the keys and values that Metal kept of them. A value that lies as near the middle of two bf16 as
    /// the two sides' f32 sums differ is rounded to one here and to the other there, and both are right; so the reference takes Metal's, and no such step is
    /// carried from layer to layer and from token to token: what is left between the two is their f32 arithmetic. Each value taken is held to be a right
    /// rounding of the one the reference itself made in f32 (`testing::rounds_to`, `near`).
    fn on_the_kept<T>(want: &mut RefModel, ms: &[MetalModel], from: usize, what: &str, run: impl FnOnce(&mut RefModel) -> T) -> T {
        let (hidden, held) = (want.desc.hidden, ms[0].seqs[0].held);
        let mut kv = ms.iter().flat_map(|m| &m.seqs[0].kv);
        for (a, c) in caches(want) {
            let (k, v) = kv.next().expect("a layer's keys and values");
            let (k, v, wk, wv) = (k.read::<u16>(), v.read::<u16>(), a.kv_heads * a.head_dim, a.kv_heads * a.v_head_dim);
            let row = |x: &[u16], w: usize, i: usize| x[i * w..(i + 1) * w].iter().map(|&b| crate::hb_codec::f32_of(b)).collect::<Vec<f32>>();
            c.kept = (from..held).map(|i| (row(k, wk, i), row(v, wv, i))).collect();
            c.made = Some(Vec::new());
        }
        assert!(kv.next().is_none(), "{what}: a layer of Metal's the reference has not");
        let out = run(want);
        for (at, (_, c)) in caches(want).enumerate() {
            let made = c.made.take().unwrap();
            assert_eq!((made.len(), c.kept.len(), c.k.len()), (held - from, 0, held), "{what}, layer {at}: the tokens run");
            for (i, (mk, mv)) in made.iter().enumerate() {
                for (name, made, kept) in [("key", mk, &c.k[from + i]), ("value", mv, &c.v[from + i])] {
                    let near = near(at, hidden, made);
                    let wrong = made.iter().zip(kept).position(|(&m, &k)| !crate::runtime::reference::testing::rounds_to(k, m, near));
                    if let Some(j) = wrong {
                        panic!(
                            "{what}, layer {at}, position {}: the {name}'s entry {j} is kept as {:e}, no rounding of {:e} or of an f32 within {near:.1e} of it",
                            from + i,
                            kept[j],
                            made[j]
                        );
                    }
                }
            }
        }
        out
    }

    /// The reference `want` run anew on `tokens` with roundings of its own from start to end, beside what `m` holds of them in slot 0 and the logits `got`
    /// it gave of the last: printed and not judged. How many of each layer's kept keys and values are another bf16, and how far the logits are off: what a
    /// step of bf16, right on both sides, comes to over the layers.
    fn on_its_own(want: &mut RefModel, m: &MetalModel, tokens: &[u32], got: &[f32], what: &str) {
        want.clear();
        let a = want.forward_last(tokens, 0).unwrap();
        assert_eq!(m.seqs[0].held, tokens.len(), "{what}: the tokens Metal holds");
        let mut moved = Vec::new();
        for ((k, v), (_, c)) in m.seqs[0].kv.iter().zip(caches(want)) {
            let other = |kept: &[u16], rows: &[Vec<f32>]| rows.iter().flatten().zip(kept).filter(|(w, b)| **w != crate::hb_codec::f32_of(**b)).count();
            moved.push((other(k.read::<u16>(), &c.k), other(v.read::<u16>(), &c.v), c.k.iter().map(Vec::len).sum::<usize>()));
        }
        println!("{what}, the reference on roundings of its own: off by {:.2e}; other keys, other values, of so many, by layer: {moved:?}", rel(got, &a));
    }

    /// #186's acceptance on a small model: a dense model run whole on the Apple GPU gives the reference's logits (a prompt of 37 tokens in passes of 16,
    /// then eight decode steps, each step's logits) and its greedy tokens. Bound: against the reference in f32 arithmetic (`ModelDesc::f32_over_bf16_keys`), 1e-4 of
    /// the largest logit; against the reference as the family rounds (bf16 at the points its release's readers round), 3e-2, and the same greedy token at
    /// every step. Two layouts: Granite's (multipliers, scaled residual, own head) and Qwen's (queries' and keys' norms, a tied head).
    #[test]
    fn a_dense_model_on_metal_gives_the_references_logits_and_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let cfg = config(qk);
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            dense_only(&d.desc).unwrap();
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
            let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap();
            m.chunk = 16;
            let mut want_rounded = RefModel::load(&d, &src).unwrap();
            d.desc.f32_over_bf16_keys();
            let mut want_f32 = RefModel::load(&d, &src).unwrap();
            // (the prompt in passes of 16, as the scheduler cuts it)
            let mut got = Vec::new();
            for (i, part) in prompt.chunks(16).enumerate() {
                got = m.forward_last(0, part, i * 16).unwrap();
            }
            let (what, mut tokens) = (format!("qk {qk}"), prompt.clone());
            let mut a = on_the_kept(&mut want_f32, std::slice::from_ref(&m), 0, &what, |r| r.forward_last(&prompt, 0).unwrap());
            let mut b = want_rounded.forward_last(&prompt, 0).unwrap();
            let mut worst = (0.0f32, 0.0f32);
            for step in 0..9 {
                let (r32, r16) = (rel(&got, &a), rel(&got, &b));
                worst = (worst.0.max(r32), worst.1.max(r16));
                assert!(r32 <= 1e-4, "qk {qk}, step {step}: off the f32 reference by {r32:.2e}");
                assert!(r16 <= 3e-2, "qk {qk}, step {step}: off the rounded reference by {r16:.2e}");
                let (tg, tw) = (crate::runtime::cpu::largest(&got).token, crate::runtime::cpu::largest(&b).token);
                assert_eq!(tg, tw, "qk {qk}, step {step}: the greedy token");
                if step == 8 {
                    println!("qk {qk}: the largest distance from the f32 reference {:.2e}, from the rounded one {:.2e}", worst.0, worst.1);
                    on_its_own(&mut want_f32, &m, &tokens, &got, &what);
                    break;
                }
                let pos = prompt.len() + step;
                tokens.push(tg);
                got = m.forward_last(0, &[tg], pos).unwrap();
                a = on_the_kept(&mut want_f32, std::slice::from_ref(&m), pos, &what, |r| r.forward_last(&[tg], pos as u32).unwrap());
                b = want_rounded.forward_last(&[tg], pos as u32).unwrap();
            }
        }
    }

    /// A step of several sequences through the scheduler's `decode`: `rows` are each sequence's slot, its token and its position; each row's logits.
    fn forward_rows(m: &mut MetalModel, rows: &[(usize, u32, usize)]) -> Result<Vec<Vec<f32>>> {
        let pages: Vec<[i32; 1]> = rows.iter().map(|r| [r.0 as i32]).collect();
        let step: Vec<Row> = rows.iter().zip(&pages).map(|(r, p)| Row::new(r.1, r.2, p)).collect();
        let samples = ModelStep::decode(m, &step)?;
        let logits = (0..rows.len()).map(|r| ModelStep::logits(m, r)).collect::<Result<Vec<_>>>()?;
        for (s, l) in samples.iter().zip(&logits) {
            let want = crate::runtime::cpu::largest(l);
            assert_eq!((s.token, s.logit), (want.token, want.logit), "the largest logit as the GPU finds it");
        }
        Ok(logits)
    }

    /// #1274's step of several sequences: three sequences of different lengths, a token each in one pass of the GPU (the scheduler's `decode` of three rows), give each sequence the logits and the greedy token its own pass gives it (a second model, one sequence
    /// after another), at every one of six steps, in both layouts; each sequence holds a token more after each step. Rows of one slot, a row at a
    /// position its sequence is not at and more rows than a pass's head are refused, and the sequences are as they were.
    #[test]
    fn several_sequences_in_one_step_on_metal_are_each_its_own_pass() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let d = crate::runtime::describe::describe(&config(qk)).unwrap();
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let (mut one, mut alone) =
                (MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap(), MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap());
            one.set_users(3).unwrap();
            alone.set_users(3).unwrap();
            let prompts: Vec<Vec<u32>> =
                [5usize, 16, 9].iter().enumerate().map(|(s, &n)| (0..n as u32).map(|i| (i * 37 + 11 * s as u32 + 3) % 512).collect()).collect();
            let mut next = Vec::new();
            // (in passes of 12 tokens: the first 12 of slot 1's prompt, which are kept below, are a pass of their own, as they are in the fresh run)
            let read = |m: &mut MetalModel, s: usize, p: &[u32]| p.chunks(12).enumerate().map(|(i, c)| m.forward_last(s, c, 12 * i).unwrap()).last().unwrap();
            for (s, p) in prompts.iter().enumerate() {
                let (a, b) = (read(&mut one, s, p), read(&mut alone, s, p));
                assert_eq!(a, b, "qk {qk}: the prompt of slot {s}");
                next.push(crate::runtime::cpu::largest(&a).token);
            }
            for step in 0..6 {
                let rows: Vec<(usize, u32, usize)> = (0..3).map(|s| (s, next[s], prompts[s].len() + step)).collect();
                // (the last three steps with the rows in another order)
                let order = if step < 3 { [0usize, 1, 2] } else { [2, 0, 1] };
                let mut got = vec![Vec::new(); 3];
                let step_rows: Vec<(usize, u32, usize)> = order.iter().map(|&i| rows[i]).collect();
                for (l, &i) in forward_rows(&mut one, &step_rows).unwrap().into_iter().zip(&order) {
                    got[i] = l;
                }
                for (s, r) in rows.iter().enumerate() {
                    let want = alone.forward_last(r.0, &[r.1], r.2).unwrap();
                    let off = rel(&got[s], &want);
                    assert!(off <= 1e-6, "qk {qk}, step {step}, slot {s}: off its own pass by {off:.2e}");
                    assert_eq!(crate::runtime::cpu::largest(&got[s]).token, crate::runtime::cpu::largest(&want).token, "qk {qk}, step {step}, slot {s}");
                    assert_eq!(one.held_at(s), r.2 + 1);
                    next[s] = crate::runtime::cpu::largest(&want).token;
                }
            }
            // (the prompt cache: slot 1 cut back to its first 12 tokens and gone on in, and those 12 shared into an emptied slot 2, give the
            // logits, to the bit, of a sequence that ran the same tokens from its first, in passes of the same lengths)
            let tail: Vec<u32> = (0..5).map(|i| 400 + i).collect();
            let fresh: Vec<u32> = prompts[1][..12].iter().chain(&tail).copied().collect();
            ModelStep::release(&mut alone, &[0]).unwrap();
            alone.forward_last(0, &fresh[..12], 0).unwrap();
            let want = alone.forward_last(0, &tail, 12).unwrap();
            assert!(ModelStep::keeps(&one));
            ModelStep::release(&mut one, &[2]).unwrap();
            assert_eq!(ModelStep::share(&mut one, 1, 2, 12).unwrap(), 12);
            assert_eq!(ModelStep::resume(&mut one, 1, 12).unwrap(), 12);
            assert_eq!(ModelStep::resume(&mut one, 1, 13).unwrap(), 0, "past what it holds");
            assert_eq!(ModelStep::share(&mut one, 1, 0, 12).unwrap(), 0, "a slot that holds a sequence takes no other's start");
            for slot in [1, 2] {
                let got = one.forward_last(slot, &tail, 12).unwrap();
                assert!(got == want, "qk {qk}: slot {slot} gone on from a kept start is off a fresh run by {:.2e}", rel(&got, &want));
            }
            // (what a step refuses, and nothing moved)
            let held: Vec<usize> = (0..3).map(|s| one.held_at(s)).collect();
            assert!(forward_rows(&mut one, &[(0, 1, held[0]), (0, 2, held[0])]).unwrap_err().msg.contains("each a slot of its own"));
            assert!(forward_rows(&mut one, &[(0, 1, held[0]), (1, 2, held[1] + 1)]).unwrap_err().msg.contains("where the sequence holds"));
            assert!(forward_rows(&mut one, &[(0, 1, held[0]), (3, 2, 0)]).unwrap_err().msg.contains("has 3 slots"));
            assert_eq!((0..3).map(|s| one.held_at(s)).collect::<Vec<_>>(), held);
        }
    }

    /// A reply's rows have the same bits alone and beside others: 15 sequences, each given its tokens in passes of its own in one model and, in another, in
    /// steps of 1 to 15 rows, most of them with the next tokens of a sixteenth sequence's prompt read beside them (31 to 128 of them). Every logit of every
    /// row is the same, for matrices as a release stores them and packed at each lossy level, dense models and one of experts.
    #[test]
    fn a_replys_rows_have_their_own_bits_beside_others_and_a_prompts_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        const REPLIES: usize = 15;
        for (what, cfg) in [("dense", config(false)), ("dense with key norms", config(true)), ("experts", experts_config(true))] {
            let d = crate::runtime::describe::describe(&cfg).unwrap();
            let t = if what == "experts" { drawn(&d) } else { tensors(&d, 704) };
            let from = release(&format!("own-bits-{}", what.replace(' ', "-")), &cfg, &t);
            for level in [None, Some(crate::weights::Layout::Int6), Some(crate::weights::Layout::Int5), Some(crate::weights::Layout::Int4)] {
                let what = format!("{what}, {}", level.map_or("as released", |l| l.name()));
                let load = || {
                    let mut m = match level {
                        None => MetalModel::load(gpu.clone(), &from, &ModelConfig::load(&from).unwrap(), 1024).unwrap(),
                        Some(l) => {
                            let save = from.join(l.name());
                            if !save.exists() {
                                crate::pack::run_with(&from.to_string_lossy(), &save, 2, l, true).unwrap();
                            }
                            MetalModel::load_saved(gpu.clone(), &save, &ModelConfig::load(&save).unwrap(), 1024).unwrap().0
                        }
                    };
                    m.set_users(REPLIES + 1).unwrap();
                    m
                };
                let (mut one, mut alone) = (load(), load());
                let mut next = Vec::new();
                for s in 0..REPLIES {
                    let p: Vec<u32> = (0..3 + 7 * s as u32 % 40).map(|i| (i * 37 + 11 * s as u32 + 3) % 512).collect();
                    let (a, b) = (one.forward_last(s, &p, 0).unwrap(), alone.forward_last(s, &p, 0).unwrap());
                    assert_eq!(a, b, "{what}: the prompt of slot {s}");
                    next.push(crate::runtime::cpu::largest(&a).token);
                }
                let slots: Vec<[i32; 1]> = (0..=REPLIES as i32).map(|s| [s]).collect();
                for n in 1..=REPLIES {
                    // (the rows in another order at each step, and not always the same sequences)
                    let who: Vec<usize> = (0..n).map(|i| (4 * i + n) % REPLIES).collect();
                    let rows: Vec<Row> = who.iter().map(|&s| Row::new(next[s], one.held_at(s), &slots[s])).collect();
                    let (start, long) = (one.held_at(REPLIES), [128u32, 0, 100, 44, 31][n % 5]);
                    let read: Vec<u32> = (0..long).map(|i| (i * 29 + 5 * n as u32) % 512).collect();
                    let jobs = [PrefillJob { pages: &slots[REPLIES], start, tokens: &read, last: false }];
                    ModelStep::round(&mut one, &rows, if long > 0 { &jobs } else { &[] }).unwrap();
                    for (r, &s) in who.iter().enumerate() {
                        let got = ModelStep::logits(&mut one, r).unwrap();
                        let want = alone.forward_last(s, &[next[s]], alone.held_at(s)).unwrap();
                        let apart = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        assert_eq!(apart, 0, "{what}: logits of row {r} of {n}, {long} tokens of a prompt beside them, that are not the reply's alone");
                        next[s] = crate::runtime::cpu::largest(&want).token;
                    }
                }
            }
            std::fs::remove_dir_all(&from).unwrap();
        }
    }

    /// #1275: a step launched while the one before it runs, its rows reading that one's tokens on the GPU, gives each sequence the tokens it gets a pass at a
    /// time; the first of them has a third prompt's chunk beside its two rows, whose first token the next step reads as well. A third step over two in flight,
    /// and a row after a head row the pass before does not have, are refused; steps given up leave a model that runs on.
    #[test]
    fn a_step_launched_over_the_one_before_it_goes_on_from_its_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let d = crate::runtime::describe::describe(&config(qk)).unwrap();
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let (mut one, mut alone) =
                (MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap(), MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap());
            one.set_users(3).unwrap();
            assert!(one.one_step() && one.overlaps());
            let prompts: Vec<Vec<u32>> =
                [5usize, 16, 21].iter().enumerate().map(|(s, &n)| (0..n as u32).map(|i| (i * 41 + 13 * s as u32 + 7) % 512).collect()).collect();
            let want: Vec<Vec<u32>> = prompts
                .iter()
                .map(|p| {
                    ModelStep::release(&mut alone, &[0]).unwrap();
                    let mut l = alone.forward_last(0, p, 0).unwrap();
                    let mut out = vec![crate::runtime::cpu::largest(&l).token];
                    for i in 0..6 {
                        l = alone.forward_last(0, &[out[i]], p.len() + i).unwrap();
                        out.push(crate::runtime::cpu::largest(&l).token);
                    }
                    out
                })
                .collect();
            let slots = [[0i32], [1], [2]];
            for s in 0..2 {
                assert_eq!(one.prefill(&slots[s], 0, &prompts[s], true).unwrap().unwrap().token, want[s][0]);
            }
            let rows: Vec<Row> = (0..2).map(|s| Row::new(want[s][0], prompts[s].len(), &slots[s])).collect();
            let mut flying = one.launch(&rows, &[PrefillJob { pages: &slots[2], start: 0, tokens: &prompts[2], last: true }]).unwrap();
            let mut got: Vec<Vec<u32>> = vec![vec![want[0][0]], vec![want[1][0]], Vec::new()];
            for step in 0..5 {
                let after: Vec<Row> = (0..3).map(|s| Row::after(s, one.held_at(s), &slots[s])).collect();
                let next = one.launch(&after, &[]).unwrap();
                if step == 0 {
                    let third: Vec<Row> = (0..3).map(|s| Row::after(s, one.held_at(s), &slots[s])).collect();
                    assert!(one.launch(&third, &[]).err().unwrap().msg.contains("not finished"));
                }
                let (decoded, prompted) = one.finish(std::mem::replace(&mut flying, next)).unwrap();
                decoded.iter().chain(prompted.iter().flatten()).zip(&mut got).for_each(|(s, g)| g.push(s.token));
            }
            assert!(one.launch(&[Row::after(3, one.held_at(0), &[0])], &[]).is_err());
            one.abandon();
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g[..], w[..g.len()], "qk {qk}");
            }
            // (and the one answer of `run`, whose steps are launched so)
            let o = Reply { max_new: 7, ignore_eos: true, ..Default::default() };
            assert_eq!(crate::conv::Gen::reply(&mut one, &prompts[2], &o, &mut |_| true).unwrap().0, want[2], "qk {qk}");
        }
    }

    /// A small mixture of experts. `stacked`: Granite Swash's layout (every expert of a layer in one tensor a matrix, a softmax over the chosen logits, a
    /// shared expert, the family's multipliers, a tied head); else Flint's (a tensor an expert, a sigmoid router renormed, a shared expert, a dense layer
    /// first, queries' and keys' norms, a head of its own). Both choose 2 of 6 experts, with windows of 8 positions and a learned sink a head.
    fn experts_config(stacked: bool) -> serde_json::Value {
        match stacked {
            true => serde_json::json!({
                "architectures": ["GraniteMoeSWAForCausalLM"], "model_type": "granitemoe_swa", "hidden_size": 256, "intermediate_size": 128,
                "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 512, "rms_norm_eps": 1e-5,
                "max_position_embeddings": 4096, "attention_multiplier": 0.125, "embedding_multiplier": 4.0, "residual_multiplier": 0.5,
                "logits_scaling": 2.0, "tie_word_embeddings": true, "attention_bias": false, "mlp_bias": false, "hidden_act": "silu",
                "num_local_experts": 6, "num_experts_per_tok": 2, "shared_intermediate_size": 128, "sliding_window": 8,
                "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}
            }),
            false => serde_json::json!({
                "architectures": ["FlintForCausalLM"], "model_type": "flint", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
                "max_position_embeddings": 4096, "tie_word_embeddings": false, "attention_bias": false, "hidden_act": "silu", "decoder_sparse_step": 1,
                "mlp_only_layers": [0], "moe_intermediate_size": 128, "norm_topk_prob": true, "num_experts": 6, "num_experts_per_tok": 2,
                "router_score_function": "sigmoid", "shared_expert_intermediate_size": 192, "sliding_window": 8, "use_sliding_window": true,
                "softmax_type": "learnable", "no_rope_layer_indices": [0, 2],
                "layer_types": ["full_attention", "sliding_attention", "full_attention"]
            }),
        }
    }

    /// Every tensor of `d` at the shape its description gives, drawn from its name as `tensors` draws them; a head's learned sinks in [-1, 1].
    fn drawn(d: &Described) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let one = |(name, shape): (&String, &Vec<usize>)| {
            let wide = (3.0 / shape[shape.len() - 1] as f32).sqrt();
            let (lo, hi) = match shape.len() {
                1 if name.ends_with("sinks") || name.ends_with("softmax_offset") => (-1.0, 1.0),
                1 => (0.5, 1.5),
                _ => (-wide, wide),
            };
            let v = fill(name, shape.iter().product(), lo, hi).into_iter().map(crate::runtime::reference::bf16).collect();
            (name.clone(), (shape.clone(), v))
        };
        d.shapes.iter().map(one).collect()
    }

    /// A model of config `cfg` and tensors `t` written as a release (its config and a bf16 safetensors file) in a new directory of `name`'s.
    fn release(name: &str, cfg: &serde_json::Value, t: &HashMap<String, (Vec<usize>, Vec<f32>)>) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("glyd-metal-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let mut names: Vec<&String> = t.keys().collect();
        names.sort();
        let bytes: Vec<(&str, Vec<u64>, Vec<u8>)> = names
            .iter()
            .map(|n| {
                let (shape, v) = &t[*n];
                (n.as_str(), shape.iter().map(|&x| x as u64).collect(), v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect())
            })
            .collect();
        let list: Vec<(&str, &str, Vec<u64>, &[u8])> = bytes.iter().map(|(n, s, b)| (*n, "BF16", s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &list).unwrap();
        dir
    }

    /// The reference in f32 arithmetic on the weights the save in `dir` decodes to on the CPU.
    fn f32_reference(dir: &Path, c: &ModelConfig) -> RefModel {
        let (mut d, _) = crate::runtime::describe::describe_dir_of(dir, c).unwrap();
        d.desc.f32_over_bf16_keys();
        let mut held: HashMap<String, (Vec<usize>, glyd_gpu::save::Values)> = HashMap::new();
        glyd_gpu::save::decoded_each(dir, 8, &glyd_gpu::save::Decoder::Cpu, &mut |n, s, v| {
            held.insert(n, (s.iter().map(|&x| x as usize).collect(), v));
        })
        .unwrap();
        let src = |n: &str| held.get(n).or_else(|| held.get(&format!("{n}.weight"))).map(|(s, v)| (s.clone(), v.f32s()));
        RefModel::load(&d, &src).unwrap()
    }

    /// `m` against the reference `want` in f32 arithmetic: a prompt of 37 tokens in passes of 16, then eight decode steps; each step's logits within 1e-4
    /// of the largest and the same greedy token. Returns the largest distance.
    fn held_to(m: &mut MetalModel, want: &mut RefModel, what: &str) -> f32 {
        let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
        m.chunk = 16;
        let mut got = Vec::new();
        for (i, part) in prompt.chunks(16).enumerate() {
            got = m.forward_last(0, part, i * 16).unwrap();
        }
        let mut a = on_the_kept(want, std::slice::from_ref(m), 0, what, |r| r.forward_last(&prompt, 0).unwrap());
        let (mut worst, mut tokens) = (0.0f32, prompt.clone());
        for pos in prompt.len()..prompt.len() + 9 {
            let off = rel(&got, &a);
            worst = worst.max(off);
            assert!(off <= 1e-4, "{what}, position {pos}: off the f32 reference by {off:.2e}");
            let token = crate::runtime::cpu::largest(&got).token;
            assert_eq!(token, crate::runtime::cpu::largest(&a).token, "{what}, position {pos}: the greedy token");
            tokens.push(token);
            got = m.forward_last(0, &[token], pos).unwrap();
            a = on_the_kept(want, std::slice::from_ref(m), pos, what, |r| r.forward_last(&[token], pos as u32).unwrap());
        }
        println!("{what}: the largest distance from the f32 reference {worst:.2e}");
        on_its_own(want, m, &tokens, &got, what);
        worst
    }

    /// #187's mixture of experts on a small model, its 16-bit experts multiplied as a release stores them, in one tensor a layer or a tensor each: the
    /// reference's logits and greedy tokens (`held_to`). (The reference as the family rounds is no bound here: a random model's router has near ties,
    /// which a rounding chooses otherwise; a release's run is held to it.)
    #[test]
    fn a_model_of_experts_on_metal_gives_the_references_logits_and_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for stacked in [true, false] {
            let mut d = crate::runtime::describe::describe(&experts_config(stacked)).unwrap();
            dense_only(&d.desc).unwrap();
            let t = drawn(&d);
            let src = |n: &str| t.get(n).cloned();
            let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap();
            d.desc.f32_over_bf16_keys();
            held_to(&mut m, &mut RefModel::load(&d, &src).unwrap(), &format!("experts as stored, stacked {stacked}"));
        }
    }

    /// A small model saved at each lossy level (kestrel, linnet, wren) by the packer and run from its packs as `glyd run` loads them: a dense one, and
    /// mixtures of experts whose release stacks a layer's experts or stores a tensor each. The logits and greedy tokens are the reference's on the weights
    /// the CPU decodes from the same save (`held_to`), and the weights held on the GPU are the packs, smaller at each level.
    #[test]
    fn a_save_at_each_lossy_level_on_metal_is_its_own_weights() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for (what, cfg) in [("dense", config(false)), ("stacked experts", experts_config(true)), ("experts a tensor each", experts_config(false))] {
            let d = crate::runtime::describe::describe(&cfg).unwrap();
            let t = if what == "dense" { tensors(&d, 704) } else { drawn(&d) };
            let from = release(&what.replace(' ', "-"), &cfg, &t);
            let mut held = 16 * t.values().map(|(_, v)| v.len()).sum::<usize>() / 8;
            for level in [crate::weights::Layout::Int6, crate::weights::Layout::Int5, crate::weights::Layout::Int4] {
                let save = from.join(level.name());
                crate::pack::run_with(&from.to_string_lossy(), &save, 2, level, true).unwrap();
                let c = ModelConfig::load(&save).unwrap();
                let (mut m, layouts) = MetalModel::load_saved(gpu.clone(), &save, &c, 256).unwrap();
                assert!(m.weights_bytes() < held, "{what} at {}: {} bytes held, {held} at the level before", level.name(), m.weights_bytes());
                held = m.weights_bytes();
                held_to(&mut m, &mut f32_reference(&save, &c), &format!("{what} at {} ({layouts:?})", level.name()));
            }
            std::fs::remove_dir_all(&from).unwrap();
        }
    }

    /// #186's acceptance on a release: the model in GLYD_METAL_MODEL (a directory of a dense release, Granite 4.2 3B's on an M1 Max) run by the Metal
    /// backend and by the CPU backend (the reference, as the family rounds) on one prompt, then `GLYD_METAL_TOKENS` greedy tokens (16 where none is said):
    /// every step's logits within 5e-2 of the CPU backend's largest and the same greedy token. Prints each step's distance and both backends' tokens a
    /// second. Needs a Mac's GPU and a downloaded model: not in the gate.
    #[test]
    #[ignore]
    fn a_released_dense_model_on_metal_is_the_cpu_backends() {
        use crate::sched::ModelStep;
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_MODEL").expect("GLYD_METAL_MODEL: a model's directory"));
        let n: usize = std::env::var("GLYD_METAL_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let c = ModelConfig::load(&dir).unwrap();
        let tok = crate::tok::Tok::load(&dir).unwrap();
        let prompt = tok.encode("The three primary colors of light are red, green and blue. Mixing all three gives").unwrap();
        let t0 = std::time::Instant::now();
        let mut m = MetalModel::load(Arc::new(Gpu::open().unwrap()), &dir, &c, 1024).unwrap();
        println!("metal: loaded in {:.1} s, {:.2} GiB of weights on the GPU", t0.elapsed().as_secs_f64(), m.weights_bytes() as f64 / (1u64 << 30) as f64);
        let t0 = std::time::Instant::now();
        let mut r = crate::runtime::cpu::CpuModel::load(&dir, &c, 1024).unwrap();
        println!("cpu: loaded in {:.1} s", t0.elapsed().as_secs_f64());
        let run = |s: &mut dyn ModelStep, toks: &[u32], at: usize, first: bool| -> (Vec<f32>, f64) {
            let t0 = std::time::Instant::now();
            match first {
                true => s.prefill(&[0], at, toks, true).unwrap(),
                false => Some(s.decode(&[Row::new(toks[0], at, &[0])]).unwrap()[0]),
            };
            (s.logits(0).unwrap(), t0.elapsed().as_secs_f64())
        };
        let (mut gm, tm) = run(&mut m, &prompt, 0, true);
        let (mut gc, tc) = run(&mut r, &prompt, 0, true);
        println!("prompt of {} tokens: metal {tm:.2} s, cpu {tc:.2} s", prompt.len());
        let (mut out, mut sm, mut sc) = (Vec::new(), 0.0, 0.0);
        for step in 0..n {
            let d = rel(&gm, &gc);
            let (a, b) = (crate::runtime::cpu::largest(&gm), crate::runtime::cpu::largest(&gc));
            println!("step {step}: off by {d:.2e} of the largest logit; metal {} ({:.3}), cpu {} ({:.3})", a.token, a.logit, b.token, b.logit);
            assert!(d <= 5e-2, "step {step}: off by {d:.2e}");
            assert_eq!(a.token, b.token, "step {step}: the greedy token");
            out.push(a.token);
            let at = prompt.len() + step;
            let (x, t1) = run(&mut m, &[a.token], at, false);
            let (y, t2) = run(&mut r, &[a.token], at, false);
            (gm, gc, sm, sc) = (x, y, sm + t1, sc + t2);
        }
        println!("greedy: {:?}", tok.decode(&out));
        println!("decode: metal {:.2} tokens a second, cpu {:.2}", n as f64 / sm, n as f64 / sc);
    }

    /// #187's acceptance on a save: the model saved at a level in GLYD_METAL_SAVE (a glyd-v7 directory: kestrel, linnet, wren or penguin) run by the Metal
    /// backend from its packs (`load_saved`: each matrix multiplied by the kernels of its format) and by the CPU backend from the same packs decoded on the
    /// CPU (`CpuModel::load_saved`, the reference as the family rounds); or, where GLYD_METAL_SAVE is a release's directory, penguin packed as it loads
    /// (`load_penguin`) against the CPU backend on the release on one prompt, then `GLYD_METAL_TOKENS` greedy tokens (16 where none is said): every
    /// step's logits within 5e-2 of the CPU backend's largest and the same greedy token. Prints the packs' layouts, each step's distance, the greedy
    /// tokens, the first logits (`GLYD_METAL_LOGITS`: a file they are written to, one per line, for a comparison with another engine) and both backends'
    /// tokens a second. Needs a Mac's GPU and a saved model: not in the gate.
    #[test]
    #[ignore]
    fn a_saved_model_on_metal_is_the_cpu_backends() {
        use crate::sched::ModelStep;
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_SAVE").expect("GLYD_METAL_SAVE: a saved model's directory"));
        let n: usize = std::env::var("GLYD_METAL_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let c = ModelConfig::load(&dir).unwrap();
        let tok = crate::tok::Tok::load(&dir).unwrap();
        let prompt = tok.encode("The three primary colors of light are red, green and blue. Mixing all three gives").unwrap();
        let t0 = std::time::Instant::now();
        // (a release's directory, with no glyd.json: penguin, packed as it loads, and the CPU backend on the release)
        let saved = dir.join("glyd.json").exists();
        let gpu = Arc::new(Gpu::open().unwrap());
        let (mut m, layouts) = match saved {
            true => MetalModel::load_saved(gpu, &dir, &c, 1024).unwrap(),
            false => MetalModel::load_penguin(gpu, &dir, &c, 1024).unwrap(),
        };
        println!(
            "metal: loaded in {:.1} s, {:.2} GiB of weights on the GPU; packs {layouts:?}",
            t0.elapsed().as_secs_f64(),
            m.weights_bytes() as f64 / (1u64 << 30) as f64
        );
        assert!(!layouts.is_empty(), "a save with no packs");
        let t0 = std::time::Instant::now();
        let mut r = match saved {
            true => crate::runtime::cpu::CpuModel::load_saved(&dir, &c, 1024, 8).unwrap(),
            false => crate::runtime::cpu::CpuModel::load(&dir, &c, 1024).unwrap(),
        };
        println!("cpu: loaded in {:.1} s", t0.elapsed().as_secs_f64());
        let run = |s: &mut dyn ModelStep, toks: &[u32], at: usize, first: bool| -> (Vec<f32>, f64) {
            let t0 = std::time::Instant::now();
            match first {
                true => s.prefill(&[0], at, toks, true).unwrap(),
                false => Some(s.decode(&[Row::new(toks[0], at, &[0])]).unwrap()[0]),
            };
            (s.logits(0).unwrap(), t0.elapsed().as_secs_f64())
        };
        // (GLYD_METAL_F32: the reference in f32 arithmetic on the same weights beside it, the one the logits (1e-3) and greedy tokens are held to; the
        // CPU backend, which rounds as the family's release does, is then reported, its distance and its greedy tokens counted: a mixture of experts'
        // router has near ties that a rounding chooses otherwise)
        let mut f32_ref = match (std::env::var("GLYD_METAL_F32").is_ok(), saved) {
            (true, true) => Some(f32_reference(&dir, &c)),
            (true, false) => {
                let (mut d, _) = crate::runtime::describe::describe_dir_of(&dir, &c).unwrap();
                d.desc.f32_over_bf16_keys();
                let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
                let src = crate::runtime::reference::model::described_source(&ck, &d);
                let r = RefModel::load(&d, &src).unwrap();
                Some(r)
            }
            _ => None,
        };
        let (mut gm, tm) = run(&mut m, &prompt, 0, true);
        let mut gf = f32_ref.as_mut().map(|f| on_the_kept(f, std::slice::from_ref(&m), 0, "the prompt", |f| f.forward_last(&prompt, 0).unwrap()));
        let (mut gc, tc) = run(&mut r, &prompt, 0, true);
        if let Ok(f) = std::env::var("GLYD_METAL_LOGITS") {
            std::fs::write(&f, gm.iter().map(|v| format!("{v}\n")).collect::<String>()).unwrap();
        }
        println!("prompt of {} tokens: metal {tm:.2} s, cpu {tc:.2} s", prompt.len());
        let (mut out, mut sm, mut sc, mut worst, mut worst32, mut same) = (Vec::new(), 0.0, 0.0, 0.0f32, 0.0f32, 0);
        for step in 0..n {
            let d = rel(&gm, &gc);
            worst = worst.max(d);
            let (a, b) = (crate::runtime::cpu::largest(&gm), crate::runtime::cpu::largest(&gc));
            println!("step {step}: off by {d:.2e} of the largest logit; metal {} ({:.3}), cpu {} ({:.3})", a.token, a.logit, b.token, b.logit);
            // (with the f32 reference beside it, the CPU backend's distance is reported, not bounded: a router's choices under the family's roundings
            // move the logits further than the backends' arithmetic does)
            assert!(gf.is_some() || d <= 5e-2, "step {step}: off by {d:.2e}");
            same += (a.token == b.token) as usize;
            match &gf {
                Some(f) => {
                    let (d32, t32) = (rel(&gm, f), crate::runtime::cpu::largest(f).token);
                    worst32 = worst32.max(d32);
                    println!("        the f32 reference's: off by {d32:.2e}, its token {t32}");
                    assert!(d32 <= 1e-3, "step {step}: off the f32 reference by {d32:.2e}");
                    assert_eq!(a.token, t32, "step {step}: the f32 reference's greedy token");
                }
                None => assert_eq!(a.token, b.token, "step {step}: the greedy token"),
            }
            out.push(a.token);
            let at = prompt.len() + step;
            let (x, t1) = run(&mut m, &[a.token], at, false);
            let (y, t2) = run(&mut r, &[a.token], at, false);
            let step = format!("step {step}");
            gf = f32_ref.as_mut().map(|f| on_the_kept(f, std::slice::from_ref(&m), at, &step, |f| f.forward_last(&[a.token], at as u32).unwrap()));
            (gm, gc, sm, sc) = (x, y, sm + t1, sc + t2);
        }
        println!("greedy: {:?} {out:?}", tok.decode(&out));
        println!("greedy tokens equal to the CPU backend's: {same} of {n}; largest distance from the f32 reference {worst32:.2e}");
        println!("largest distance {worst:.2e}; decode: metal {:.2} tokens a second, cpu {:.2}", n as f64 / sm, n as f64 / sc);
    }

    /// Where a decode step of the model in GLYD_METAL_SAVE goes on the Apple GPU (a save's directory, or a release's for penguin packed as it loads): the
    /// step's wall time; every product of the model alone (each in a pass of its own, ten times, so a pass's cost is apart), summed by its format; a
    /// pass's own cost (one tiny kernel, committed and waited for) and a launch's (two hundred tiny kernels in one pass); the host's share of a step (the
    /// logits read back and put through the head's rule); the launches a step makes. A measurement, nothing tuned: not in the gate.
    #[test]
    #[ignore]
    fn where_a_metal_step_goes() {
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_SAVE").expect("GLYD_METAL_SAVE: a saved model's directory"));
        let c = ModelConfig::load(&dir).unwrap();
        let gpu = Arc::new(Gpu::open().unwrap());
        let mut m = match dir.join("glyd.json").exists() {
            true => MetalModel::load_saved(gpu.clone(), &dir, &c, 512).unwrap().0,
            false => MetalModel::load_penguin(gpu.clone(), &dir, &c, 512).unwrap().0,
        };
        let now = std::time::Instant::now;
        let prompt: Vec<u32> = (0..16).map(|i| 100 + i).collect();
        m.forward_last(0, &prompt, 0).unwrap();
        let t0 = now();
        for i in 0..8 {
            m.forward_last(0, &[200 + i as u32], 16 + i).unwrap();
        }
        let step = t0.elapsed().as_secs_f64() / 8.0;
        // (each product alone, by its format)
        let (mut by, mut launches) = (std::collections::BTreeMap::<String, (usize, f64)>::new(), 2usize);
        let x = gpu.buffer(4 * 1 << 16).unwrap();
        let y = gpu.buffer(4 * m.desc.vocab.max(1 << 16)).unwrap();
        let time = |l: &Lin| -> f64 {
            let t = now();
            for _ in 0..10 {
                let mut p = gpu.pass().unwrap();
                l.product(&mut p, &x, &y, 1).unwrap();
                p.wait().unwrap();
            }
            t.elapsed().as_secs_f64() / 10.0
        };
        let name = |l: &Lin| match l {
            Lin::Dense(d) => format!("dense {}", if d.bf16 { "bf16" } else { "f32" }),
            Lin::Packed { m, .. } => format!("{:?}", m.fmt),
            Lin::Affine(m) => format!("MLX {}-bit", m.bits),
        };
        for l in &m.layers {
            let lins: Vec<&Lin> = match l {
                Layer::Attn { q, k, v, o, q_norm, k_norm, rope, sinks, window, .. } => {
                    launches += 7 + q_norm.is_some() as usize + k_norm.is_some() as usize + 2 * rope.is_some() as usize;
                    let _ = (sinks, window);
                    vec![q, k, v, o]
                }
                Layer::Mlp { gate, up, down, .. } => {
                    launches += 6;
                    vec![gate, up, down]
                }
                Layer::Moe { router, shared, .. } => {
                    launches += 8 + 4 * shared.is_some() as usize;
                    let mut v = vec![router];
                    if let Some((a, b, c)) = shared {
                        v.extend([a, b, c]);
                    }
                    v
                }
            };
            for l in lins {
                let t = time(l);
                let e = by.entry(name(l)).or_default();
                *e = (e.0 + 1, e.1 + t);
            }
        }
        let head = match &m.head {
            Some(h) => time(h),
            None => {
                let t = now();
                for _ in 0..10 {
                    let mut p = gpu.pass().unwrap();
                    m.embed.as_ref().unwrap().product(&mut p, &x, &y, 1).unwrap();
                    p.wait().unwrap();
                }
                t.elapsed().as_secs_f64() / 10.0
            }
        };
        // (a pass's cost, and a launch's)
        let tiny = gpu.buffer(4 * 32).unwrap();
        let t = now();
        for _ in 0..50 {
            let mut p = gpu.pass().unwrap();
            p.add_scaled(&tiny, &tiny, 1, 0.0).unwrap();
            p.wait().unwrap();
        }
        let pass = t.elapsed().as_secs_f64() / 50.0;
        let t = now();
        let mut p = gpu.pass().unwrap();
        for _ in 0..200 {
            p.add_scaled(&tiny, &tiny, 1, 0.0).unwrap();
        }
        p.wait().unwrap();
        let launch = (t.elapsed().as_secs_f64() - pass) / 200.0;
        // (the host's share: the logits read back and put through the head's rule)
        let t = now();
        let _: Vec<f32> = m.flights[0].logits.read::<f32>()[..m.desc.vocab].iter().enumerate().map(|(v, &z)| m.logits.as_ref().unwrap().one_at(v, z)).collect();
        let host = t.elapsed().as_secs_f64();
        let products: f64 = by.values().map(|v| v.1).sum::<f64>() + head;
        println!("a decode step: {:.1} ms ({:.2} tokens a second), {launches} launches in one pass", 1e3 * step, 1.0 / step);
        for (k, (n, t)) in &by {
            println!("  {n} products {k}: {:.1} ms a step ({:.3} ms each, alone with its pass)", 1e3 * t, 1e3 * t / *n as f64);
        }
        println!("  the head's product: {:.1} ms", 1e3 * head);
        println!("  every product alone, with a pass each: {:.1} ms; a pass alone {:.3} ms; a launch {:.4} ms", 1e3 * products, 1e3 * pass, 1e3 * launch);
        println!("  the host's logits: {:.2} ms", 1e3 * host);
    }

    /// A checkpoint whose head has more rows than the config's vocabulary: the head is its first `vocab` rows, and a step writes `vocab` logits (a head of
    /// all its rows wrote past the logits' buffer). A head of fewer rows is refused.
    #[test]
    fn a_head_of_more_rows_than_the_vocabulary_writes_the_vocabularys_logits() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let mut t = tensors(&d, 704);
        let head = d.head.clone().unwrap();
        let (v, h) = (d.desc.vocab, d.desc.hidden);
        t.insert(head.clone(), (vec![v + 4096, h], fill("wide head", (v + 4096) * h, -0.1, 0.1)));
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 64).unwrap();
        let l = m.forward_last(0, &[1, 2, 3], 0).unwrap();
        assert!(l.len() == v && l.iter().all(|x| x.is_finite()));
        t.insert(head, (vec![v - 1, h], fill("short head", (v - 1) * h, -0.1, 0.1)));
        let src = |n: &str| t.get(n).cloned();
        assert!(MetalModel::from_described(gpu, &d, &src, 64).is_err());
    }

    /// A small model of `cfg` as an MLX checkpoint in `dir`: every matrix in MLX's affine layout at `bits` in groups of `group` (the embedding and a router at
    /// 8 bits, their own setting in the config's block), a layer's experts stacked as mlx-lm's switch layers name them, the norms as they are. Each tensor's
    /// exact values, by the release's names.
    fn mlx_checkpoint(dir: &Path, cfg: &serde_json::Value, bits: u32, group: usize, inters: (usize, usize)) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        use crate::quantized::Affine;
        type Files = std::collections::BTreeMap<String, (String, Vec<u64>, Vec<u8>)>;
        let d = crate::runtime::describe::describe(cfg).unwrap();
        let (h, v) = (d.desc.hidden, d.desc.vocab);
        let bf = |x: Vec<f32>| x.into_iter().map(crate::runtime::reference::bf16).collect::<Vec<f32>>();
        let le = |x: &[f32]| x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<u8>>();
        let (mut values, mut files) = (HashMap::new(), Files::new());
        let mut own = serde_json::Map::new();
        let made = |name: &str, rows: usize, cols: usize, bits: u32| -> Affine {
            let codes = fill(&format!("{name} codes"), rows * cols / 8 * bits as usize, 0.0, 255.99).iter().map(|&v| v as u8).collect();
            // (weights over about +-sqrt(3 / columns), each group's range its own)
            let most = (3.0 / cols as f32).sqrt();
            let at = bf(fill(&format!("{name} ranges"), rows * cols / group, 0.5 * most, most));
            let scales = bf(at.iter().map(|m| 2.0 * m / ((1u32 << bits) - 1) as f32).collect());
            let biases: Vec<f32> = at.iter().map(|m| -m).collect();
            Affine { rows, cols, bits, group, dtype: "BF16".into(), codes, scales: le(&scales), biases: le(&biases) }
        };
        let store = |files: &mut Files, x: &str, a: Affine, stack: Option<u64>| {
            let shape = |last: usize| -> Vec<u64> {
                let r = a.rows as u64 / stack.unwrap_or(1);
                stack.into_iter().chain([r, last as u64]).collect()
            };
            let (words, runs) = (shape(a.cols / 32 * a.bits as usize), shape(a.cols / a.group));
            files.insert(format!("{x}.weight"), ("U32".into(), words, a.codes));
            files.insert(format!("{x}.scales"), ("BF16".into(), runs.clone(), a.scales));
            files.insert(format!("{x}.biases"), ("BF16".into(), runs, a.biases));
        };
        let mut one = |files: &mut Files, name: &str, rows: usize, cols: usize, bits: u32| {
            let a = made(name, rows, cols, bits);
            values.insert(name.to_string(), (vec![rows, cols], a.decoded().unwrap()));
            store(files, name.strip_suffix(".weight").unwrap(), a, None);
        };
        let mut norms: Vec<(String, usize)> = vec![(d.final_norm.clone(), h)];
        let mut stacks = Vec::new();
        one(&mut files, &d.embed, v, h, 8);
        own.insert(d.embed.strip_suffix(".weight").unwrap().into(), serde_json::json!({"group_size": group, "bits": 8}));
        if let Some(n) = &d.head {
            one(&mut files, n, v, h, bits);
        }
        for (b, roles) in d.desc.blocks.iter().zip(&d.blocks) {
            for (role, s) in roles {
                match (&b.body, role.as_str(), s) {
                    (_, "norm_in", Source::Tensor(n)) => norms.push((n.clone(), h)),
                    (Body::Mixer(Mixer::Attention(a)), r, Source::Tensor(n)) => match r {
                        "q" => one(&mut files, n, a.heads * a.head_dim, h, bits),
                        "k" => one(&mut files, n, a.kv_heads * a.head_dim, h, bits),
                        "v" => one(&mut files, n, a.kv_heads * a.v_head_dim, h, bits),
                        "o" => one(&mut files, n, h, a.heads * a.v_head_dim, bits),
                        "q_norm" | "k_norm" => norms.push((n.clone(), a.head_dim)),
                        r => panic!("an attention role {r}"),
                    },
                    (Body::Ffn(Ffn::Moe(m)), "router", Source::Tensor(n)) => {
                        one(&mut files, n, m.experts, h, 8);
                        own.insert(n.strip_suffix(".weight").unwrap().into(), serde_json::json!({"group_size": group, "bits": 8}));
                    }
                    (_, "gate" | "up", Source::Tensor(n)) => one(&mut files, n, inters.0, h, bits),
                    (_, "down", Source::Tensor(n)) => one(&mut files, n, h, inters.0, bits),
                    (Body::Ffn(Ffn::Moe(_)), r, Source::Experts(e)) => {
                        let (rows, cols) = if r == "experts_down" { (h, inters.1) } else { (inters.1, h) };
                        for at in 0..e[0].len() {
                            stacks.push((e.iter().map(|x| x[at].clone()).collect::<Vec<_>>(), rows, cols));
                        }
                    }
                    (_, r, _) => panic!("a role {r}"),
                }
            }
        }
        for (names, rows, cols) in stacks {
            let parts: Vec<Affine> = names.iter().map(|n| made(n, rows, cols, bits)).collect();
            for (n, a) in names.iter().zip(&parts) {
                values.insert(n.clone(), (vec![rows, cols], a.decoded().unwrap()));
            }
            let x = names[0].replace(".experts.0.", ".switch_mlp.");
            store(&mut files, x.strip_suffix(".weight").unwrap(), Affine::stacked(parts).unwrap(), Some(names.len() as u64));
        }
        for (n, len) in norms {
            let w = bf(fill(&n, len, 0.5, 1.5));
            files.insert(n.clone(), ("BF16".into(), vec![len as u64], le(&w)));
            values.insert(n, (vec![len], w));
        }
        std::fs::create_dir_all(dir).unwrap();
        let list: Vec<(&str, &str, Vec<u64>, &[u8])> = files.iter().map(|(n, (t, s, b))| (n.as_str(), t.as_str(), s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "mlx".to_string())], &list).unwrap();
        let mut c = cfg.clone();
        own.extend([("group_size".to_string(), group.into()), ("bits".to_string(), bits.into())]);
        c["quantization"] = own.clone().into();
        c["quantization_config"] = own.into();
        std::fs::write(dir.join("config.json"), c.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        values
    }

    /// #1090: an MLX checkpoint run on the Apple GPU from its own codes. Small models (Qwen's dense layout with a tied head, Granite's with its own,
    /// Mellum's layers of experts beside a dense one, Nanbeige's layers run twice), at 3 to 8 bits with the embedding and the routers at 8: the directory that stands for each holds
    /// no weights; the bytes the plan counts are the bytes the model holds, to the byte; and the logits are the reference's on the checkpoint's exact values
    /// (`scale q + bias` in f32, never rounded to 16 bits) to 1e-4 of the largest, with its greedy tokens, for a prompt of 37 tokens in passes of 16 and eight
    /// steps. Files changed or gone since then are refused.
    #[test]
    fn an_mlx_checkpoint_on_metal_runs_from_its_own_codes() {
        use crate::quantized::{native_files, native_held, stand_in, Native};
        let mellum = serde_json::json!({
            "architectures": ["MellumForCausalLM"], "model_type": "mellum", "hidden_size": 256, "intermediate_size": 704, "moe_intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "hidden_act": "silu", "attention_bias": false, "norm_topk_prob": true, "num_experts": 6,
            "num_experts_per_tok": 2, "sliding_window": 8, "tie_word_embeddings": false,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "mlp_layer_types": ["sparse", "sparse", "dense", "sparse"],
            "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 10000.0}, "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}
        });
        let root = std::env::temp_dir().join(format!("glyd-mlx-metal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let gpu = Arc::new(Gpu::open().unwrap());
        let nanbeige = |skip: bool| {
            serde_json::json!({
                "architectures": ["NanbeigeForCausalLM"], "model_type": "nanbeige", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
                "max_position_embeddings": 4096, "hidden_act": "silu", "num_loops": 2, "skip_loop_final_norm": skip, "tie_word_embeddings": false
            })
        };
        let models = [
            ("dense, tied", config(true), 4, 64),
            ("dense, own head", config(false), 3, 32),
            ("experts", mellum, 6, 64),
            ("looped", nanbeige(false), 4, 64),
            ("looped, no norm between", nanbeige(true), 8, 64),
        ];
        for (what, cfg, bits, group) in models {
            let src = root.join(what.replace([',', ' '], "-"));
            let values = mlx_checkpoint(&src, &cfg, bits, group, (704, 128));
            let said = std::cell::RefCell::new(String::new());
            let log = |s: &str| said.borrow_mut().push_str(s);
            let dir = stand_in(&src, "org/small", &root.join("cache"), &log).unwrap().expect("a model the Metal backend runs");
            assert!(said.borrow().contains("no 16-bit copy is made") && said.borrow().contains("as lossy as the checkpoint"), "{}", said.borrow());
            assert_eq!(stand_in(&src, "org/small", &root.join("cache"), &|_| {}).unwrap().as_ref(), Some(&dir), "found again");
            assert!(!glyd_gpu::safetensors::holds_checkpoint(&dir) && dir.join("tokenizer_config.json").exists());
            assert_eq!(native_files(&dir), [std::fs::canonicalize(&src).unwrap().join("model.safetensors")]);
            let c = ModelConfig::load(&dir).unwrap();
            let n = Native::open(&dir).unwrap().expect("it stands for the checkpoint");
            let (mut m, widths) = MetalModel::load_native(gpu.clone(), &dir, &n, &c, 256).unwrap();
            assert_eq!(native_held(&dir), Some(m.weights_bytes() as u64), "{what}: the plan's bytes and the model's");
            assert!(widths.iter().any(|(w, k)| *w == format!("{bits}-bit") && *k > 7) && widths.iter().any(|(w, _)| w == "8-bit"), "{widths:?}");
            let held16 = values.iter().filter(|(_, (s, _))| s.len() == 2).map(|(_, (_, v))| 2 * v.len()).sum::<usize>();
            assert!(m.weights_bytes() * 16 < held16 * (bits as usize + 3), "{what}: {} bytes against a 16-bit copy's {held16}", m.weights_bytes());
            m.chunk = 16;
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            d.desc.f32_over_bf16_keys();
            let exact = |n: &str| values.get(n).cloned();
            let mut want = RefModel::load(&d, &exact).unwrap();
            let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
            let mut got = Vec::new();
            for (i, part) in prompt.chunks(16).enumerate() {
                got = m.forward_last(0, part, i * 16).unwrap();
            }
            let mut a = on_the_kept(&mut want, std::slice::from_ref(&m), 0, what, |r| r.forward_last(&prompt, 0).unwrap());
            let (mut worst, mut tokens) = (0.0f32, prompt.clone());
            for step in 0..9 {
                worst = worst.max(rel(&got, &a));
                assert!(worst <= 1e-4, "{what}, step {step}: off the reference on the exact values by {worst:.2e}");
                let t = crate::runtime::cpu::largest(&got).token;
                assert_eq!(t, crate::runtime::cpu::largest(&a).token, "{what}, step {step}: the greedy token");
                let pos = prompt.len() + step;
                tokens.push(t);
                got = m.forward_last(0, &[t], pos).unwrap();
                a = on_the_kept(&mut want, std::slice::from_ref(&m), pos, what, |r| r.forward_last(&[t], pos as u32).unwrap());
            }
            on_its_own(&mut want, &m, &tokens, &got, what);
            println!("{what}: {} bytes held ({held16} as 16-bit), off the reference by at most {worst:.2e}", m.weights_bytes());
            // (the checkpoint's file changed, then gone)
            let file = src.join("model.safetensors");
            let mut bytes = std::fs::read(&file).unwrap();
            bytes.extend([0u8; 8]);
            std::fs::write(&file, bytes).unwrap();
            let refused = |dir: &Path| Native::open(dir).err().expect("refused").what;
            let e = refused(&dir);
            assert!(e.contains("org/small") && (e.contains("has changed") || e.contains("is not there")), "{e}");
            std::fs::remove_file(&file).unwrap();
            assert!(refused(&dir).contains("is not there"));
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A tied head whose embedding has more rows than the vocabulary, and a packed head of more rows than it: the logits' buffer holds every row the head
    /// writes, and a step gives the vocabulary's logits.
    #[test]
    fn a_tied_or_packed_head_of_more_rows_than_the_vocabulary_stays_in_its_buffer() {
        let gpu = Arc::new(Gpu::open().unwrap());
        // (tied: Qwen's dense layout, its embedding 4,096 rows past the vocabulary)
        let d = crate::runtime::describe::describe(&config(true)).unwrap();
        let mut t = tensors(&d, 704);
        let (v, h) = (d.desc.vocab, d.desc.hidden);
        t.insert(d.embed.clone(), (vec![v + 4096, h], fill("wide embed", (v + 4096) * h, -0.1, 0.1)));
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 64).unwrap();
        let l = m.forward_last(0, &[1, 2, 3], 0).unwrap();
        assert!(l.len() == v && l.iter().all(|x| x.is_finite()));
        // (packed: Granite's own head as a six-bit pack of 4,096 rows past the vocabulary)
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let rows = v + 4096;
        let w: Vec<u16> = fill("packed head", rows * h, -0.1, 0.1).iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        let pk = glyd_gpu::pack::pack_int6_checked(&w, rows, h).unwrap();
        let qm = Arc::new(super::super::quant::QMat::of_tiered(&gpu, &pk).unwrap());
        let packed = HashMap::from([(d.head.clone().unwrap(), Lin::Packed { m: qm, row0: 0, rows })]);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_parts(gpu, &d, &src, packed, 64).unwrap();
        let l = m.forward_last(0, &[1, 2, 3], 0).unwrap();
        assert!(l.len() == v && l.iter().all(|x| x.is_finite()));
    }

    /// A token at or past the vocabulary and a position at or past the context are refused before any kernel runs; the slot's sequence is as it was.
    #[test]
    fn tokens_past_the_vocabulary_and_positions_past_the_context_are_refused() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu, &d, &src, 64).unwrap();
        let v = d.desc.vocab as u32;
        for bad in [v, v + 1, u32::MAX] {
            let e = m.forward_last(0, &[1, bad], 0).unwrap_err();
            assert!(e.msg.contains("past the vocabulary"), "{}", e.msg);
        }
        for (tokens, at) in [(vec![1u32], 64usize), (vec![1], 65), (vec![1, 2], 63)] {
            assert!(m.forward_last(0, &tokens, at).unwrap_err().msg.contains("the context holds 64"));
        }
        assert_eq!(m.held_tokens(), 0);
        m.forward_last(0, &[1], 63).unwrap();
    }

    /// A config of no key heads, no query heads, no head width, or query heads that are no multiple of the key heads is refused in words, with a window
    /// and sinks as without; a mixture of experts of more experts or more a token than the router's kernel takes is refused.
    #[test]
    fn heads_the_kernels_cannot_group_are_refused() {
        let base = crate::runtime::describe::describe(&config(false)).unwrap().desc;
        for (heads, kv, hd) in [(8, 0, 32), (0, 2, 32), (8, 2, 0), (8, 3, 32)] {
            for windowed in [false, true] {
                let mut d = base.clone();
                if let Body::Mixer(Mixer::Attention(a)) = &mut d.blocks[0].body {
                    (a.heads, a.kv_heads, a.head_dim) = (heads, kv, hd);
                    if windowed {
                        (a.window, a.sinks) = (Some(8), true);
                    }
                }
                assert!(dense_only(&d).unwrap_err().msg.contains("block 0"), "{heads} {kv} {hd}");
            }
        }
        let cfg = serde_json::json!({
            "architectures": ["GraniteMoeSWAForCausalLM"], "model_type": "granitemoe_swa", "hidden_size": 256, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 512, "num_local_experts": 2048,
            "num_experts_per_tok": 2, "tie_word_embeddings": true
        });
        let d = crate::runtime::describe::describe(&cfg).unwrap();
        assert!(dense_only(&d.desc).unwrap_err().msg.contains("at most"));
    }

    /// A pass that does not end within the GPU's deadline is a lost device (a sticky device error), and so is every step after it: nothing it was given
    /// is used again.
    #[test]
    fn a_pass_past_its_deadline_is_a_lost_device_and_so_is_every_step_after() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 64).unwrap();
        m.forward_last(0, &[1, 2], 0).unwrap();
        gpu.set_deadline(std::time::Duration::ZERO);
        let e = m.forward_last(0, &[3], 2).unwrap_err();
        assert!(e.sticky() && e.msg.contains("did not end"), "{e:?}");
        gpu.set_deadline(crate::runtime::metal::gpu::DEADLINE);
        let e = m.forward_last(0, &[3], 2).unwrap_err();
        assert!(e.sticky() && e.msg.contains("unusable"), "{e:?}");
    }

    /// A long prompt served to the end on a release (GLYD_METAL_MODEL; GLYD_METAL_LONG tokens, 13,000 where none is said): the chunk was sized so each
    /// pass's expected time is under the target where a 512-token pass would have passed the old 120-second constant; every pass ends within its deadline;
    /// prints each pass's time against its estimate. Needs a Mac's GPU, a downloaded model and half an hour: not in the gate.
    #[test]
    #[ignore]
    fn a_long_prompt_on_metal_is_served_to_the_end() {
        use crate::sched::ModelStep;
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_MODEL").expect("GLYD_METAL_MODEL: a model's directory"));
        let n: usize = std::env::var("GLYD_METAL_LONG").ok().and_then(|v| v.parse().ok()).unwrap_or(13000);
        let c = ModelConfig::load(&dir).unwrap();
        let mut m = MetalModel::load(Arc::new(Gpu::open().unwrap()), &dir, &c, n + 64).unwrap();
        let cost = m.cost.clone();
        println!("chunk {} (a 512-token pass at {n} positions: about {:.0} s expected)", m.chunk, cost.seconds(512, n));
        assert!(cost.seconds(512, n) > 120.0 && m.chunk < 512);
        let prompt: Vec<u32> = (0..n as u32).map(|i| 1000 + i % 5000).collect();
        let (mut worst, t0) = (0.0f64, std::time::Instant::now());
        for (i, part) in prompt.chunks(m.chunk).enumerate() {
            let at = i * m.chunk;
            let t = std::time::Instant::now();
            m.prefill(&[0], at, part, at + part.len() == n).unwrap();
            let (took, est) = (t.elapsed().as_secs_f64(), cost.seconds(part.len(), at + part.len()));
            worst = worst.max(took / est);
            if i % 100 == 0 || at + part.len() == n {
                println!(
                    "pass {i} at {}: {took:.2} s, expected {est:.2} s, deadline {:.0} s",
                    at + part.len(),
                    cost.deadline(part.len(), at + part.len()).as_secs_f64()
                );
            }
        }
        let s = m.decode(&[Row::new(1000, n, &[0])]).unwrap();
        println!("{n} tokens in {:.0} s; the slowest pass {worst:.2} of its estimate; then token {}", t0.elapsed().as_secs_f64(), s[0].token);
    }

    /// A step after a pass that failed is refused: the failed pass's kernels may still write the scratch and the caches.
    #[test]
    fn a_model_after_a_failed_pass_is_refused() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu, &d, &src, 64).unwrap();
        m.broken = Some("a pass that did not end".into());
        assert!(m.forward_last(0, &[1], 0).unwrap_err().msg.contains("unusable"));
    }

    /// What the backend does not run is refused in words: a score's soft-cap.
    #[test]
    fn a_soft_cap_is_refused_in_words() {
        let mut d = crate::runtime::describe::describe(&config(false)).unwrap().desc;
        if let Body::Mixer(Mixer::Attention(a)) = &mut d.blocks[0].body {
            a.softcap = Some(30.0);
        }
        let e = dense_only(&d).unwrap_err();
        assert!(e.msg.contains("block 0") && e.msg.contains("cap"), "{}", e.msg);
    }

    /// Stages of `bounds` (layers a..b each) of the described model `d` on the GPU, each its own `MetalModel` holding its own layers, passes of 16.
    fn stages_of(gpu: &Arc<Gpu>, d: &Described, src: Tensors, bounds: &[(usize, usize)], nl: usize) -> Vec<MetalModel> {
        bounds
            .iter()
            .map(|&(a, b)| {
                let mut m = MetalModel::from_parts_cut(gpu.clone(), d, src, HashMap::new(), 256, Cut::of(a, b, nl).unwrap()).unwrap();
                m.chunk = 16;
                m
            })
            .collect()
    }

    /// The stages chained as `glyd-range/1` chains them: the tokens into the first, each stage's bf16 rows into the next, the last's logits of its last
    /// `k` tokens.
    pub(crate) fn chained(stages: &mut [MetalModel], tokens: &[u32], start: usize, k: usize) -> Vec<Vec<f32>> {
        handed_on(stages, tokens, start, k).0
    }

    /// `chained`, with the rows each stage but the last handed on, a boundary after another.
    fn handed_on(stages: &mut [MetalModel], tokens: &[u32], start: usize, k: usize) -> (Vec<Vec<f32>>, Vec<Vec<u16>>) {
        let (mut rows, mut handed) = (Vec::new(), Vec::new());
        for (i, m) in stages.iter_mut().enumerate() {
            let input = if i == 0 { StageIn::Tokens(tokens) } else { StageIn::Rows(&rows) };
            match m.stage(0, input, start, k).unwrap() {
                StageOut::Rows(r) => {
                    assert_eq!(r.len(), tokens.len() * m.desc.hidden, "stage {i}: a boundary row a token");
                    handed.push(r.clone());
                    rows = r;
                }
                StageOut::Logits(l) => return (l, handed),
            }
        }
        panic!("no last stage")
    }

    /// The blocks where a stage of `cuts` begins (a dense layer is two blocks), as the reference's `forward_seen` counts them: the residual seen there is
    /// rounded to bf16, as the boundary is.
    fn cut_blocks(d: &Described, cuts: &[usize]) -> Vec<usize> {
        let of = block_layers(d).unwrap();
        cuts.iter().map(|&c| of.iter().position(|&l| l == c).unwrap()).collect()
    }

    /// A model cut into stages on Metal (M5a, #200): a small model cut into two and three ranges of its layers, each stage holding its own layers alone
    /// (the first the embedding, the last the final norm and head, each its own keys and values), the boundary between them bf16 rows [tokens, hidden] as
    /// `glyd-range/1` hands them on. A prompt of 37 tokens in passes of 16, then eight decode steps, the head on the prompt's last 4 rows. Bounds: against
    /// the CPU reference cut the same way (f32 arithmetic, going on from the rows the stages handed on and the keys and values they kept, each held to be a
    /// right rounding of its own: `on_the_kept`) 1e-4 of the largest logit, every row; against
    /// the whole model on Metal, which keeps the residual f32 (so a cut model is not bit for bit the whole one), 3e-2 and printed; the same greedy token as
    /// both at every step. Granite's layout (multipliers, scaled residual, own head) and Qwen's (queries' and keys' norms, a tied head: the last stage holds
    /// the embedding for its head, the middle one no embedding at all).
    #[test]
    fn a_model_cut_in_stages_on_metal_is_the_reference_cut_the_same_way() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let cfg = config(qk);
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            assert_eq!(block_layers(&d).unwrap(), [0, 0, 1, 1, 2, 2]);
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
            let mut whole = MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap();
            whole.chunk = 16;
            let all = whole.weights_bytes();
            let cases: [&[usize]; 3] = [&[1], &[2], &[1, 2]];
            let mut staged: Vec<Vec<MetalModel>> = Vec::new();
            for cuts in cases {
                let mut b: Vec<usize> = vec![0];
                b.extend(cuts);
                b.push(3);
                let st = stages_of(&gpu, &d, &src, &b.windows(2).map(|w| (w[0], w[1])).collect::<Vec<_>>(), 3);
                // (each stage holds its own layers: together no more than the whole but for a tied head's embedding held twice)
                assert!(st.iter().all(|m| m.weights_bytes() < all), "qk {qk}, cuts {cuts:?}");
                assert!(st.iter().skip(1).all(|m| !m.cut.first) && st.iter().rev().skip(1).all(|m| !m.cut.last));
                staged.push(st);
            }
            d.desc.f32_over_bf16_keys();
            for (cuts, st) in cases.iter().zip(staged.iter_mut()) {
                whole.set_users(1).unwrap();
                let at = cut_blocks(&d, cuts);
                let mut r = RefModel::load(&d, &src).unwrap();
                let what = format!("qk {qk}, cuts {cuts:?}");
                // (the reference on what the stages kept and handed on: its residual where a stage begins is the row that stage was given, each value a
                // right rounding of the reference's own, as a kept key is: `on_the_kept`)
                let reference = |r: &mut RefModel, ms: &[MetalModel], handed: &[Vec<u16>], toks: &[u32], start: usize| -> Vec<Vec<f32>> {
                    on_the_kept(r, ms, start, &what, |r| {
                        let (mut n, hidden) = (0usize, r.desc.hidden);
                        r.forward_seen(toks, start as u32, &mut |x: &mut [f32]| {
                            if let Some(c) = at.iter().position(|&b| b == n) {
                                assert_eq!(x.len(), handed[c].len(), "{what}: the boundary's rows");
                                for (t, (row, given)) in x.chunks_mut(hidden).zip(handed[c].chunks(hidden)).enumerate() {
                                    let near = near(cuts[c], hidden, row);
                                    for (j, (v, &g)) in row.iter_mut().zip(given).enumerate() {
                                        let g = crate::hb_codec::f32_of(g);
                                        let right = crate::runtime::reference::testing::rounds_to(g, *v, near);
                                        assert!(right, "{what}: the boundary at layer {}, position {}, entry {j}: {g:e} of {v:e}", cuts[c], start + t);
                                        *v = g;
                                    }
                                }
                            }
                            n += 1;
                        })
                        .unwrap()
                    })
                };
                let (mut got, mut w, mut handed) = (Vec::new(), Vec::new(), vec![Vec::new(); cuts.len()]);
                for (i, part) in prompt.chunks(16).enumerate() {
                    let k = if (i + 1) * 16 >= prompt.len() { 4 } else { 1 };
                    let (logits, rows) = handed_on(st, part, i * 16, k);
                    handed.iter_mut().zip(rows).for_each(|(h, r)| h.extend(r));
                    got = logits;
                    w = whole.forward_last(0, part, i * 16).unwrap();
                }
                let want = reference(&mut r, st, &handed, &prompt, 0);
                // (the head on the prompt's last 4 rows: each row against the reference's)
                for (j, row) in got.iter().enumerate() {
                    let e = rel(row, &want[want.len() - 4 + j]);
                    assert!(e <= 1e-4, "qk {qk}, cuts {cuts:?}: the prompt's row {} off the reference cut so by {e:.2e}", prompt.len() - 4 + j);
                }
                let (mut g, mut a) = (got.pop().unwrap(), want.last().unwrap().clone());
                let mut worst = (0.0f32, 0.0f32);
                for step in 0..9 {
                    let (rr, rw) = (rel(&g, &a), rel(&g, &w));
                    worst = (worst.0.max(rr), worst.1.max(rw));
                    assert!(rr <= 1e-4, "qk {qk}, cuts {cuts:?}, step {step}: off the reference cut so by {rr:.2e}");
                    assert!(rw <= 3e-2, "qk {qk}, cuts {cuts:?}, step {step}: off the whole model by {rw:.2e}");
                    let tg = crate::runtime::cpu::largest(&g).token;
                    assert_eq!(tg, crate::runtime::cpu::largest(&a).token, "qk {qk}, cuts {cuts:?}, step {step}: the reference's greedy token");
                    assert_eq!(tg, crate::runtime::cpu::largest(&w).token, "qk {qk}, cuts {cuts:?}, step {step}: the whole model's greedy token");
                    if step == 8 {
                        break;
                    }
                    let pos = prompt.len() + step;
                    let (mut logits, rows) = handed_on(st, &[tg], pos, 1);
                    g = logits.pop().unwrap();
                    a = reference(&mut r, st, &rows, &[tg], pos).pop().unwrap();
                    w = whole.forward_last(0, &[tg], pos).unwrap();
                }
                println!(
                    "qk {qk}, cuts {cuts:?}: the largest distance from the reference cut so {:.2e}, from the whole model on Metal {:.2e}",
                    worst.0, worst.1
                );
            }
        }
    }

    /// A stage is held to its place: a later stage refuses tokens and the first a boundary; a boundary of rows not whole, a pass out of the sequence's
    /// order, logits of more rows than `HEAD_ROWS` or than the pass are refused; the whole model's step refuses a stage; ranges outside the model are refused.
    #[test]
    fn a_stage_refuses_what_is_not_its_own() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut st = stages_of(&gpu, &d, &src, &[(0, 1), (1, 3)], 3);
        let msg = |r: Result<StageOut>| r.err().map(|e| e.msg).unwrap_or_default();
        assert!(msg(st[1].stage(0, StageIn::Tokens(&[1, 2]), 0, 1)).contains("not tokens"));
        assert!(msg(st[0].stage(0, StageIn::Rows(&[0; 256]), 0, 1)).contains("takes tokens"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 300]), 0, 1)).contains("whole rows"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 256]), 5, 1)).contains("holds 0"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 256 * 2]), 0, 3)).contains("1 to 2"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 256 * 16]), 0, HEAD_ROWS + 1)).contains("1 to 8"));
        assert!(st[0].forward_last(0, &[1], 0).unwrap_err().msg.contains("through `stage`"));
        assert!(Cut::of(2, 2, 3).is_err() && Cut::of(1, 4, 3).is_err());
        assert!(MetalModel::from_parts_cut(gpu.clone(), &d, &src, HashMap::new(), 64, Cut { layers: (2, 5), first: false, last: true }).is_err());
        // (the sequence goes on from where a refused pass left it; a reset starts it again)
        assert!(matches!(st[0].stage(0, StageIn::Tokens(&[1, 2]), 0, 1).unwrap(), StageOut::Rows(r) if r.len() == 512));
        assert_eq!(st[0].held_at(0), 2);
        st[0].reset(0).unwrap();
        assert_eq!(st[0].held_at(0), 0);
    }

    /// Penguin cut into stages: the random Granite saved as a release (bf16 safetensors) and loaded at penguin whole and as two stages (`load_cut`), each
    /// stage packing its own layers' matrices alone (fewer packs than the whole model's, together as many): the stages chained give the whole model's greedy
    /// tokens over a prompt and eight steps, its logits within 3e-2 (the boundary's bf16 rounding).
    #[test]
    fn penguin_cut_into_stages_is_the_whole_model_at_penguin() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let cfg = config(false);
        let d = crate::runtime::describe::describe(&cfg).unwrap();
        let t = tensors(&d, 704);
        let dir = release("stages", &cfg, &t);
        let c = ModelConfig::load(&dir).unwrap();
        let (mut whole, lw) = MetalModel::load_cut(gpu.clone(), &dir, &c, 256, Weights::Penguin, None).unwrap();
        let (s0, l0) = MetalModel::load_cut(gpu.clone(), &dir, &c, 256, Weights::Penguin, Some((0, 2))).unwrap();
        let (s1, l1) = MetalModel::load_cut(gpu.clone(), &dir, &c, 256, Weights::Penguin, Some((2, 3))).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let count = |l: &[(String, usize)]| l.iter().map(|x| x.1).sum::<usize>();
        assert!(count(&l0) < count(&lw) && count(&l1) < count(&lw) && count(&l0) + count(&l1) == count(&lw), "{lw:?} {l0:?} {l1:?}");
        let mut st = vec![s0, s1];
        whole.chunk = 16;
        st.iter_mut().for_each(|m| m.chunk = 16);
        let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
        let (mut g, mut w) = (Vec::new(), Vec::new());
        for (i, part) in prompt.chunks(16).enumerate() {
            g = chained(&mut st, part, i * 16, 1).pop().unwrap();
            w = whole.forward_last(0, part, i * 16).unwrap();
        }
        let mut worst = 0.0f32;
        for step in 0..9 {
            let e = rel(&g, &w);
            worst = worst.max(e);
            assert!(e <= 3e-2, "step {step}: off the whole model at penguin by {e:.2e}");
            let tg = crate::runtime::cpu::largest(&g).token;
            assert_eq!(tg, crate::runtime::cpu::largest(&w).token, "step {step}: the greedy token");
            if step == 8 {
                break;
            }
            let pos = prompt.len() + step;
            g = chained(&mut st, &[tg], pos, 1).pop().unwrap();
            w = whole.forward_last(0, &[tg], pos).unwrap();
        }
        println!("penguin in two stages: packs {lw:?} whole, {l0:?} and {l1:?} the stages; the largest distance from the whole model {worst:.2e}");
    }

    /// A release cut into stages (M5a, #200): the model in GLYD_METAL_MODEL (a dense release's directory; GLYD_METAL_LEVEL `penguin` packs it as it loads,
    /// else its own tensors) whole and cut in two and in three ranges of its layers (the halves; the thirds), on one prompt then `GLYD_METAL_TOKENS` greedy
    /// tokens (16 where none is said): the stages chained give the whole model's greedy tokens, the logits within 5e-2 of the largest (the boundary's bf16
    /// rounding; printed each step), and the tokens a second of each (one process, stages one after another). Needs a Mac's GPU and a downloaded model: not
    /// in the gate.
    #[test]
    #[ignore]
    fn a_release_cut_into_stages_on_metal_is_the_whole_one() {
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_MODEL").expect("GLYD_METAL_MODEL: a model's directory"));
        let n: usize = std::env::var("GLYD_METAL_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let held = match std::env::var("GLYD_METAL_LEVEL").as_deref() {
            Ok("penguin") => Weights::Penguin,
            _ => Weights::Release,
        };
        let c = ModelConfig::load(&dir).unwrap();
        let tok = crate::tok::Tok::load(&dir).unwrap();
        let prompt = tok.encode("The three primary colors of light are red, green and blue. Mixing all three gives").unwrap();
        let gpu = Arc::new(Gpu::open().unwrap());
        let (whole_tokens, whole_logits, whole_rate) = {
            let t0 = std::time::Instant::now();
            let (mut m, _) = MetalModel::load_cut(gpu.clone(), &dir, &c, 1024, held, None).unwrap();
            println!("whole: loaded in {:.1} s, {:.2} GiB of weights", t0.elapsed().as_secs_f64(), m.weights_bytes() as f64 / (1u64 << 30) as f64);
            let mut l = m.forward_last(0, &prompt, 0).unwrap();
            let (mut toks, mut logits, t0) = (Vec::new(), Vec::new(), std::time::Instant::now());
            for step in 0..n {
                let tg = crate::runtime::cpu::largest(&l).token;
                toks.push(tg);
                logits.push(l);
                l = m.forward_last(0, &[tg], prompt.len() + step).unwrap();
            }
            (toks, logits, n as f64 / t0.elapsed().as_secs_f64())
        };
        println!("whole: {:?} {whole_tokens:?}; {whole_rate:.2} tokens a second", tok.decode(&whole_tokens));
        let nl = c.num("num_hidden_layers").unwrap_or(0);
        for parts in [2usize, 3] {
            let b: Vec<usize> = (0..=parts).map(|i| i * nl / parts).collect();
            let t0 = std::time::Instant::now();
            let mut st: Vec<MetalModel> =
                b.windows(2).map(|w| MetalModel::load_cut(gpu.clone(), &dir, &c, 1024, held, Some((w[0], w[1]))).unwrap().0).collect();
            let sizes: Vec<String> =
                st.iter().map(|m| format!("{}..{}: {:.2} GiB", m.cut.layers.0, m.cut.layers.1, m.weights_bytes() as f64 / (1u64 << 30) as f64)).collect();
            println!("{parts} stages: loaded in {:.1} s: {}", t0.elapsed().as_secs_f64(), sizes.join(", "));
            let chunk = st.iter().map(|m| m.chunk).min().unwrap();
            let mut l = Vec::new();
            for (i, part) in prompt.chunks(chunk).enumerate() {
                l = chained(&mut st, part, i * chunk, 1).pop().unwrap();
            }
            let (mut worst, t0) = (0.0f32, std::time::Instant::now());
            for step in 0..n {
                let e = rel(&l, &whole_logits[step]);
                worst = worst.max(e);
                let tg = crate::runtime::cpu::largest(&l).token;
                println!("{parts} stages, step {step}: off the whole model by {e:.2e} of the largest logit; token {tg} (whole {})", whole_tokens[step]);
                assert!(e <= 5e-2, "{parts} stages, step {step}: off by {e:.2e}");
                assert_eq!(tg, whole_tokens[step], "{parts} stages, step {step}: the greedy token");
                l = chained(&mut st, &[tg], prompt.len() + step, 1).pop().unwrap();
            }
            println!(
                "{parts} stages: the same {n} greedy tokens; the largest distance {worst:.2e}; {:.2} tokens a second",
                n as f64 / t0.elapsed().as_secs_f64()
            );
        }
    }
}
