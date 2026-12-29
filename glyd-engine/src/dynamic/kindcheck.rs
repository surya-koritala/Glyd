//! `kindcheck [CASE...] [--prompt N] [--steps N] [--ctx N] [--chunk N] [--scratch DIR | --dir MODEL [--layers A..B[,C..D]]] [--chain | --sequence [--tokens T,T,...]]` (R2, #135): every layer kind the families' descriptions hold, run by the executor's CUDA
//! kernels against its CPU f32 reference (`runtime::reference`), kind by kind, on each logits case's random model (Gemma 4, the Qwen3.5 layout,
//! the plain dense block, the Mamba-2 layout, Muse Spark, Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, DeepSeek-V4.1, Qwen3.8-Flash-Next, ERNIE 5.5) at the lossless level.
//! With lagged mHC (DeepSeek-V4.1's) each layer's pass is given the weights its first block takes as well (the first layer's one-hot, another's at
//! random), on both sides; an indexer that picks for itself (a latent attention's, a compressed attention's index source) is traced and its picks taken
//! by the reference, so that a layer reading another's picks reads the same ones.
//!
//! Each layer of the executor's description runs piece by piece on a prompt of `--prompt` rows, then `--steps` decode steps, each pass
//! from a residual made at random (the layer's caches and states carried from pass to pass, as a sequence's). A layer's operations are runs of
//! the residual's (the norms, the residual rule, mHC's mixing, the depth mix) and of the blocks' bodies (a mixer or a feed-forward), and each run
//! is a kind's entry point of the CUDA backend (`runtime::cuda`: a body built from its block for its kind, `Backend::build`; the residual's
//! operations before or after a body, `Around`), run through its `LayerImpl::run`, which takes the operations through `Dyn::op` as a served
//! pass does. Each is compared where it ends:
//!
//! - a body's output slot against the reference's body (`RefLayer::body`) on the GPU's own input rows (H), so a body's error is its own;
//! - after the residual's operations, the residual (X, mHC's streams S, the depth mix's partial sum and completed groups) and the next body's
//!   input H against the reference's residual rule, advanced by the GPU's own body outputs, and its norms (the final norm after the last); where
//!   the head adds the last block's output (`head_adds`), after the last layer's operations the residual before that output, and the slot that holds
//!   it against the reference's output after the block's norm;
//! - an n-gram embedding, whose operations add its output into the streams in place (`Op::NgramAdd`), by the residual it leaves: the streams
//!   against the reference's block on the same rows (and its own output, the streams' change, printed beside: not judged, as the streams round
//!   it to bf16 with them).
//! - on the first layer's pass, the embedding of its tokens (the backend's `Around::Embed`: their rows, the description's first operation) and the
//!   residual's operations into the first block, against the reference's embedding and its input to that block;
//! - on the last layer's pass, the head (`Around::Head`) on its last row: the final norm where the head adds it, and the logits against the
//!   reference's head on the GPU's own input (the MLP's bound: one product, rounded into the logits, and the soft-cap).
//!
//! A comparison is the largest difference over the reference's largest magnitude on a pass's rows; each line has its kind's bound (`bound`,
//! the table in `runtime::reference`), and names the rows left out as near a tie (`NEAR`), which may be few (`near_within`: a body that
//! leaves out more of its rows fails, as one past its bound does). Exit status 1 where one is not kept.
//!
//! `--sequence`: the passes are one sequence's instead (the logits cases' fixed tokens, `logits::token_list`: the prompt, then each step's token).
//! The first layer's residual is the reference's embedding of them and every later layer's is what the executor's layer before it left, so each
//! body is compared as above on the rows a run of the model gives it; and after each layer the executor's residual is compared with the
//! reference's own run of the same tokens (a second copy of the model, alone): how far the two are apart there, with everything before it. That
//! figure has no bound (it is where a difference of the logits first shows, layer by layer); the bodies' and the residual rule's keep theirs.
//! Not for a depth mix or lagged mHC, whose residual is more than the rows a block is handed. `--tokens T,T,...`: the sequence's own tokens (the prompt
//! the ones before the last `--steps`: a sequence `usercheck --ref` served, as its worst row's line gives them). `--dir MODEL`: the one case asked, on MODEL.
//! `--dir MODEL --layers A..B`: MODEL's layers A up to B (B not among them) alone, or several such ranges in order (`7..8,84..88`), for a release that
//! does not fit the GPU whole: a copy of the
//! release cut to those layers is written under the scratch directory (`cut_layers`: their tensors, numbered from 0, and the model's other tensors:
//! the embedding, the final norm and the head; config.json's lists of a layer each cut to the range) and checked as a model of B - A layers, then
//! deleted. Each layer's weights are the release's own and each block is fed as above; with `--sequence` the first layer of the range reads the
//! embedding of the tokens, not what the release's layers before it would leave, so its rows are real tokens' and not that layer's own inputs, and
//! the head reads the range's last layer. The range's experts are loaded whole at the lossless level: the range must fit the GPU (and its f32
//! reference the computer's memory, four bytes a weight); a check of a subset of a layer's experts is not here, so a layer that does not fit the GPU
//! alone is out of reach. A config whose layers' kinds are not listed a layer each (they follow from the layer's number) takes a range from 0 only.
//! The layers given must be a model the family's loader takes: a Nemotron-H's lays out its attention, so a list with no attention layer is refused
//! in words, and one is added to it from elsewhere in the release (each layer is checked by itself; with `--sequence` the layers run in the list's
//! order, which is then not the release's).
//! GLYD_KINDCHECK_ROWS prints each body's rows one by one. DeepSeek-V4's simulated quantizations of the release (GLYD_V4_SIM) are turned
//! off: no kind names them (GLYD_KINDCHECK_SIM=1 leaves them on, to see where they first take a body away from the reference).

use super::entry::{block_starts, runs, Run};
use super::{Dyn, Op, Opts, Slot};
use crate::ffi::{err, Error, Result};
use crate::runtime::backend::{Arenas, Around, Backend, LayerDesc, LayerImpl, Placement, StepCx};
use crate::runtime::cuda::{self, Cuda, Exec};
use crate::runtime::kinds::{AttnRounding, Block, Body, Ffn, Indexer, LinearKind, Mixer, NormKind, NormWeight, Residual, StreamsP};
use crate::runtime::reference::comp::CompState;
use crate::runtime::reference::mla::{LatentCache, Picked};
use crate::runtime::reference::model::{described_source, Depth, RefModel};
use crate::runtime::reference::{bf16, collapse, hc_weights, Hc, RefLayer, SeqState};
use crate::weights::Layout;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The rows of a comparison's kind in the bounds' table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    Attention,
    Latent,
    Compressed,
    DeltaNet,
    KimiDelta,
    Mamba2,
    Mlp,
    Moe,
    Residual,
}

/// Each class's bound: the largest difference over the reference's largest magnitude a kernel may have (why each: `runtime::reference`).
pub fn bound(c: Class) -> f32 {
    match c {
        Class::Attention | Class::Latent | Class::Compressed => 2e-2,
        Class::DeltaNet | Class::KimiDelta | Class::Mamba2 => 3e-2,
        Class::Mlp => 1e-2,
        Class::Moe => 2e-2,
        Class::Residual => 2e-2,
    }
}

/// One comparison: where (case, layer, block), its kind, its worst on the prompt's pass and on the steps', the rows left out as near a
/// tie (`NEAR`), and the indexer's choices apart that no near tie explains (`apart`).
struct Line {
    case: &'static str,
    at: String,
    kind: String,
    class: Class,
    prompt: f32,
    steps: f32,
    near: Vec<String>,
    /// The rows this comparison saw (the prompt's and each step's), of which `near` were left out.
    rows: usize,
    /// Rows whose indexer picks are not the reference's own and not a near tie from them on the engine's own input (`indexer_apart`).
    apart: Vec<String>,
}

impl Line {
    /// Within its kind's bound on the prompt and on the steps, with no more rows left out than `near_within` allows on such a GPU and no choice apart.
    fn ok(&self, amd: bool) -> bool {
        self.prompt <= bound(self.class) && self.steps <= bound(self.class) && near_within(self.near.len(), self.rows, amd) && self.apart.is_empty()
    }
}

/// A row past its bound whose choice (a router's experts, an indexer's picks) was nearer than this to another (`reference::ffn::margin`: the
/// gap over the largest score) is left out of its body's comparison and named: the GPU's scores of bf16 inputs can order such a pair the
/// other way, which changes the output by far more than its arithmetic does.
pub(crate) const NEAR: f32 = 1e-2;

/// Whether a comparison of `rows` rows may leave `left` of them out as near a tie: one row in sixteen at most, on an AMD GPU one in eight (and one where it has
/// fewer). A body whose rows were mostly left out was compared with nothing, so it fails. The runs `runtime::reference`'s table records, NVIDIA's, left out 1 row
/// of a body's 52 to 66, and 2 and 3 of five bodies' 260 and 330; an AMD GPU, whose compiler fuses other products and sums, orders other near pairs the other way:
/// it left out 4 of 52 where a router picks 8 of 64 experts, the case with the most scores close to the last one picked.
fn near_within(left: usize, rows: usize, amd: bool) -> bool {
    left <= (rows / if amd { 8 } else { 16 }).max(1)
}

/// The largest difference over `want`'s largest magnitude (infinite where either has a value that is not finite: a reference that is not a
/// number bounds nothing).
fn rel(got: &[f32], want: &[f32]) -> f32 {
    if got.len() != want.len() || got.iter().chain(want).any(|v| !v.is_finite()) {
        return f32::INFINITY;
    }
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
}

/// A block's kind as a line names it, and its class.
fn label(b: &Block) -> (Class, String) {
    match &b.body {
        Body::Mixer(Mixer::Attention(a)) => {
            let mut s = format!("attention: {} heads over {} of {}", a.heads, a.kv_heads, a.head_dim);
            if a.v_head_dim != a.head_dim {
                s += &format!(", values of {}", a.v_head_dim);
            }
            if a.v_scale != 1.0 {
                s += &format!(", values times {}", a.v_scale);
            }
            if let Some(w) = a.window {
                s += &format!(", window {w}");
            }
            if let Some(ix) = a.indexer.as_ref().filter(|ix| matches!(ix.form, crate::runtime::kinds::IndexForm::Dash(_))) {
                s += &format!(", a DASH router reading {} remote blocks of {}", ix.top_k / ix.block.max(1), ix.block);
            }
            if a.rope.is_none() {
                s += ", no rope";
            } else if a.rope.as_ref().is_some_and(|r| r.freqs * 2 < r.dim || r.dim < a.head_dim) {
                s += ", partial rope";
            }
            if a.k_eq_v {
                s += ", K = V";
            }
            if let Some(g) = a.gate {
                s += &format!(", {:?} gate{}", g.from, if g.norm.is_some() { " after a norm" } else { "" });
            }
            if a.softcap.is_some() {
                s += ", soft-capped";
            }
            if a.sinks {
                s += ", sinks";
            }
            if let Some(r) = a.rel {
                s += &format!(", relative logits of {} over {}", r.dim, r.extent);
            }
            if a.log_scale.is_some() {
                s += ", log-scaled temperature";
            }
            if let Some(c) = a.conv {
                s += &format!(", keys, values and output convolved ({} taps)", c.taps);
            }
            s += &format!(
                ", scale {:.4}, {}",
                a.scale,
                match a.rounding {
                    AttnRounding::F32 => "f32",
                    AttnRounding::Kept => "f32 over bf16 keys and values",
                    AttnRounding::Flash => "bf16 probabilities",
                    AttnRounding::FlashTable => "bf16 probabilities, bf16 cos and sin",
                    AttnRounding::Eager => "bf16 scores",
                    AttnRounding::Sdpa => "bf16 rope, f32 softmax",
                }
            );
            (Class::Attention, s)
        }
        Body::Mixer(Mixer::Mla(m)) => {
            let ix =
                m.indexer.as_ref().map_or(String::new(), |i| format!(", indexer of {} of {} keeping {} (pools of {})", i.heads, i.head_dim, i.top_k, i.block));
            (
                Class::Latent,
                format!(
                    "latent attention: {} heads, rank {}, rope {}{}{ix}{}{}{}{}",
                    m.heads,
                    m.kv_lora,
                    m.rope_dim,
                    if m.gate.is_some() { ", gated" } else { "" },
                    m.window.map_or(String::new(), |w| format!(", window {w}")),
                    if m.sinks { ", sinks" } else { "" },
                    if m.lora_scales.is_some() { ", latents scaled" } else { "" },
                    if m.k_rope_norm.is_some() { ", shared key part normed" } else { "" }
                ),
            )
        }
        Body::Mixer(Mixer::Compressed(c)) => {
            let ix = c.indexer.as_ref().map_or(String::new(), |i| format!(", indexer keeping {}", i.top_k));
            (Class::Compressed, format!("compressed attention: window {}, ratio {}{}{ix}", c.window, c.ratio, if c.overlap { " overlapping" } else { "" }))
        }
        Body::Mixer(Mixer::Linear(l)) => match l.kind {
            LinearKind::GatedDeltaNet => (Class::DeltaNet, format!("Gated DeltaNet: {} key heads, {} value heads", l.k_heads, l.v_heads)),
            LinearKind::KimiDelta => (Class::KimiDelta, format!("Kimi delta attention: {} heads of {}", l.k_heads, l.k_dim)),
        },
        Body::Mixer(Mixer::Mamba2(m)) => (Class::Mamba2, format!("Mamba-2: {} heads of {}, state {}, {} groups", m.heads, m.head_dim, m.state, m.groups)),
        // (the class is its nearest: a convolution over a state a channel, its sums fp32 and its output rounded once)
        Body::Mixer(Mixer::ShortConv(c)) => (Class::Mamba2, format!("short convolution: {} taps{}", c.taps, if c.bias { ", biases" } else { "" })),
        Body::Ffn(Ffn::Mlp(m)) => (
            Class::Mlp,
            format!(
                "MLP: {:?}{}{}{}{}",
                m.act,
                if m.gated { ", gated" } else { "" },
                m.clamp.map_or(String::new(), |c| format!(", limit {c:?}")),
                if m.out_scale { ", times its scalar" } else { "" },
                m.conv.map_or(String::new(), |c| format!(", its output convolved ({} taps)", c.taps))
            ),
        ),
        Body::Ffn(Ffn::Moe(e)) => {
            let r = &e.router;
            let mut s = format!("MoE: {:?} router, top {} of {}", r.score, r.top_k, e.experts);
            if r.groups.is_some() {
                s += ", groups";
            }
            if r.hash {
                s += ", hash";
            }
            if e.shared.is_some() {
                s += if e.shared_gate { ", gated shared" } else { ", shared" };
            }
            if e.latent.is_some() {
                s += ", latent";
            }
            if e.zero_experts > 0 {
                s += &format!(", {} identity", e.zero_experts);
            }
            if let Some(j) = e.input_of {
                s += &format!(", on B{j}'s normed input");
            }
            // (a bank's reader: B{j}'s router and experts, run on this block's own input beside its own shared expert, `MoeOp::bank`)
            if let Some(j) = e.experts_from {
                s += &format!(", B{j}'s bank");
            }
            if e.sink > 0 {
                s += &format!(", {} every token takes", e.sink);
            }
            if let Some(c) = e.conv {
                s += &format!(", its output convolved ({} taps)", c.taps);
            }
            if e.out_norm.is_some() {
                s += ", each output normed by its own weight";
            }
            s += &format!(", {:?} experts", e.expert.act);
            (Class::Moe, s)
        }
        Body::Ngram(n) => (Class::Residual, format!("n-gram embedding: orders up to {}, {} tables each, {} streams", n.order, n.heads, n.streams)),
        Body::PerLayer(pl) => (Class::Mlp, format!("per-layer input {}: {:?} gate", pl.layer, pl.act)),
    }
}

/// The residual's kind before a block (or the final norm): its norm and its rule.
fn residual_label(b: Option<&Block>) -> String {
    let Some(b) = b else { return "the final norm".into() };
    let n = &b.norm_in;
    let norm = match (n.kind, n.weight) {
        (NormKind::Rms, NormWeight::PlusOne) => "RMS (1 + w)",
        (NormKind::Rms, NormWeight::InputPlusOne) => "RMS of x (1 + w)",
        (NormKind::Rms, _) => "RMS",
        (NormKind::Layer, _) => "LayerNorm",
        (NormKind::L2, _) => "l2",
        (NormKind::Identity, _) => "none",
        (NormKind::GatedRms, _) => "gated RMS",
    };
    let rule = match &b.residual {
        Residual::Add => "add".to_string(),
        Residual::AddScaled(s) => format!("add times {s}"),
        Residual::Mixed { keep, add } => format!("{keep} times the residual plus {add} times the output"),
        Residual::AddThenScale => "add, then the layer's scalar".into(),
        Residual::Gated(g) if g.merged => "gated a channel, the gate folded into the output norm (the GGUF converter's form)".into(),
        Residual::Gated(g) if g.unfloored => "gated a channel, no floor".into(),
        Residual::Gated(_) => "gated".into(),
        Residual::Streams(s) if s.apart.is_some() => format!("{} streams that do not mix", s.streams),
        Residual::Streams(s) => format!("mHC over {} streams", s.streams),
        Residual::GatedStreams(g) => format!("gated residuals over {} streams", g.streams),
        Residual::DepthMix(_) => "depth mix".into(),
        Residual::Parallel => "add, the next block on this one's normed input: a parallel block".into(),
        Residual::Lerp { scale } => format!("the residual normed, then toward the normed output at a rate a channel times {scale}"),
    };
    let read = match &b.body {
        Body::Ffn(Ffn::Moe(e)) => e.input_of.map_or(String::new(), |j| format!(", the block reading B{j}'s normed input")),
        _ => String::new(),
    };
    format!("residual ({rule}) and the {norm} norm{}{read}", if b.norm_out.is_some() { ", with the block's post-norm" } else { "" })
}

/// Where a body's last operation writes its output.
/// The slot the head adds to the residual on the last rows, where layer `l` is the description's last and the description adds its final norm in the head
/// (`ModelDesc::final_norm`, `Dyn::logits_pass`: the residual plus the slot, then the final norm): the last block's output, which no operation of the layer
/// adds. After that layer's operations the residual is the one before that output, and the slot holds the output as the head adds it (a norm after the
/// block, Muse Glimmer's, normed in place). None for every other layer, and where the layers add every block's output themselves.
pub(crate) fn head_adds(d: &super::ModelDesc, l: usize) -> Option<Slot> {
    d.final_norm.filter(|_| l + 1 == d.layers.len()).map(|f| f.1)
}

fn out_slot(op: &Op) -> Result<Slot> {
    match *op {
        Op::Linear { y, .. } | Op::F8Lin { y, .. } | Op::LinearAt { y, .. } => Ok(y),
        Op::Moe(m) => Ok(m.y),
        Op::Mla { .. } => Ok(Slot::O),
        // (a body's output convolved in place, Inkling's, or times its learned scalar in place)
        Op::ConvRes { x, .. } | Op::Blend { x, .. } => Ok(x),
        ref o => err(format!("kindcheck: where {o:?} writes a body's output is not known")),
    }
}

/// The reference's input of block `b` on the depth mix, from a row's sources and partial sum `dp` (and the partial sum closed into a source where the
/// block `starts` a group). A block with no mix of its own (AliceAI's first attention) reads the row's embedding as it is, before any group closes:
/// its two weights are not asked for by role (`RefLayer::mix_weights`).
fn depth_input(blk: &crate::runtime::reference::RefLayer, b: usize, dm: crate::runtime::kinds::DepthMixP, dp: &mut Depth) -> Result<Vec<f32>> {
    let (wn, wp) = blk.mix_weights(dp.sources.is_empty() && dp.partial.is_some()).map_err(|e| e.context(format!("block {b}")))?;
    // (Inkling 2's normed mix: a mix a query of the block's, side by side)
    Ok(match dm.normed {
        true => dp.input_normed(dm.starts, &wn, blk.mix_queries(), blk.hidden),
        false => dp.input(dm.starts, &wn, &wp, blk.block.norm_in.eps),
    })
}

/// Whether block `b` of the reference is an attention whose keys and values read inputs of their own (`kinds::Attn::kv_in`): its input is three slots.
fn three_inputs(m: &RefModel, b: usize) -> bool {
    // (and a later pass's attention of a looped run with messages, whose three inputs took a message each: `RefLayer::messages`)
    matches!(&m.layers[b].block.body, Body::Mixer(crate::runtime::kinds::Mixer::Attention(a)) if a.kv_in || m.layers[b].messages.is_some())
}

/// The groups of layers the depth mix has closed when the reference's layer `first` runs, as the layers run: a looped run whose later passes start
/// again from its entry (`RefLayer::restarts`) has, at each later pass's start, the groups it was entered with.
fn groups_before(m: &RefModel, first: usize) -> usize {
    let (mut n, mut kept) = (0, 0);
    for (i, l) in m.layers[..=first.min(m.layers.len() - 1)].iter().enumerate() {
        match l.restarts {
            Some(true) => kept = n,
            Some(false) => n = kept,
            None => {}
        }
        if i < first && matches!(l.block.residual, Residual::DepthMix(dm) if dm.starts) {
            n += 1;
        }
    }
    n
}

/// A row's depth mix at the start of a later pass of a looped run with messages, from the state the pass before left (`keep` groups were closed when
/// the run was entered): the messages' sources (`Depth::bank`), and the state put back as the executor's `Op::PassEnd` leaves it, the group the run's
/// first layer closed open again (the residual the run was entered with) and the groups after it gone.
fn restart(dp: &mut Depth, keep: usize) -> Result<Vec<Vec<f32>>> {
    if dp.sources.len() <= keep {
        return err(format!("a later pass's start with {} groups closed, where the run was entered with {keep} and closed one or more", dp.sources.len()));
    }
    let bank = dp.bank(keep);
    dp.sources.truncate(keep + 1);
    dp.partial = dp.sources.pop();
    Ok(bank)
}

/// Row `t` of block `b`'s input `h` as `Dyn::kc_input` lays the pass's rows out (each `d` values, or three times that for an attention of three inputs:
/// `three_inputs`), the slice the reference's body reads.
fn row_input<'a>(m: &RefModel, b: usize, h: &'a [f32], t: usize, d: usize) -> &'a [f32] {
    let w = if three_inputs(m, b) { 3 * d } else { d };
    &h[t * w..][..w]
}

struct Rng(u64);

impl Rng {
    /// n bf16 values uniform in [-1, 1).
    fn v(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                bf16(2.0 * ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 1.0)
            })
            .collect()
    }
}

/// A token's residual on the reference: its stream(s), or the depth mix's state; the mHC weights its block's `pre` gave its `post`; and with lagged mHC
/// (`StreamsP::lagged`) the weights the next block's input is weighed by (the block before's own); after a parallel block's input (`Residual::Parallel`), that
/// normed input, which the next block reads.
struct Row {
    x: Vec<f32>,
    depth: Option<Depth>,
    hc: Option<Hc>,
    lag: Option<Vec<f32>>,
    normed: Option<Vec<f32>>,
    /// A looped run's entry where the model's passes start from it (`RefLayer::enter`): the pass's start reads it (the first pass's takes it anew), as the
    /// executor's reads Blk.
    entry: Option<Vec<f32>>,
    /// The normed input of a block a later block of the layer reads (`Moe::input_of`, LongCat-Flash's shortcut experts), as the reference made it from
    /// this row's residual: that later block's input, which the executor keeps in `lower::SHORTCUT`.
    held: Option<Vec<f32>>,
    /// The sources of the messages a later pass of a looped run reads (`kinds::Between::Messages`): the row's own, as the executor keeps them in
    /// `inkling2::BANK` (made at random for a layer run alone; the pass before's, by `restart`, at a pass's end). Empty elsewhere.
    bank: Vec<Vec<f32>>,
}

impl Dyn {
    fn kc_width(&self, s: Slot) -> usize {
        self.big.d.widths[s as usize]
    }

    /// Where a token's residual is: mHC's streams where the model has them, else X.
    fn kc_state(&self) -> Slot {
        if self.kc_width(Slot::S) > 0 {
            Slot::S
        } else {
            Slot::X
        }
    }

    fn kc_put(&self, s: Slot, v: &[f32]) -> Result<()> {
        let w: Vec<u16> = v.iter().map(|&x| (bf16(x).to_bits() >> 16) as u16).collect();
        self.big.slots[s as usize].write(0, &w)
    }

    fn kc_get(&self, s: Slot, n: usize) -> Result<Vec<f32>> {
        self.dev.sync()?;
        let mut w = vec![0u16; n * self.kc_width(s)];
        self.big.slots[s as usize].read(0, &mut w)?;
        Ok(w.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
    }

    /// A block's input on the GPU, its rows as the reference's are: the slot `s`'s, or for an attention whose keys and values read inputs of their own
    /// (`kinds::Attn::kv_in`, Inkling 2's: `inkling2::lower`'s H, Hq and Kv) each row's three side by side.
    fn kc_input(&self, s: Slot, three: bool, n: usize) -> Result<Vec<f32>> {
        if !three {
            return self.kc_get(s, n);
        }
        let parts = [self.kc_get(s, n)?, self.kc_get(Slot::Hq, n)?, self.kc_get(Slot::Kv, n)?];
        let d = self.kc_width(s);
        Ok((0..n).flat_map(|t| parts.iter().flat_map(move |p| p[t * d..][..d].iter().copied())).collect())
    }

    /// `kc_input`'s inverse: each row's input (three side by side where `three`) into the block's input slots.
    fn kc_put_input(&self, s: Slot, three: bool, n: usize, v: &[f32]) -> Result<()> {
        if !three {
            return self.kc_put(s, v);
        }
        let d = self.kc_width(s);
        for (k, slot) in [s, Slot::Hq, Slot::Kv].into_iter().enumerate() {
            let part: Vec<f32> = (0..n).flat_map(|t| v[(3 * t + k) * d..][..d].iter().copied()).collect();
            self.kc_put(slot, &part)?;
        }
        Ok(())
    }

    /// Operations `ops` of layer `l` on a pass over several sequences (`Dyn::parts`, the rows' positions written by `entry_begin`): each sequence's rows by themselves, as the
    /// executor runs an operation on a sequence's cache.
    fn kc_parts(&self, l: usize, ops: Range<usize>) -> Result<()> {
        let mut r = Ok(());
        for i in ops {
            for (k, part) in self.parts.iter().enumerate() {
                self.at.set(Some(k));
                self.start.set(part.start);
                let pos = self.pos.ptr + 4 * part.row0 as u64;
                // SAFETY: the engine's own buffers, sized for a chunk, which holds the pass's rows (`entry_begin`); the stream orders the launches.
                r = r.and_then(|_| unsafe { self.op(&self.big, l, i, &self.big.d.layers[l][i], part.rows, (pos, pos)) });
            }
        }
        self.at.set(None);
        r
    }

    /// Lagged mHC's weights for the rows of the next pass (`Slot::Lag` [rows, 4] fp32, which the first lagged block of a layer reads).
    fn kc_put_lag(&self, lag: &[f32]) -> Result<()> {
        self.big.slots[Slot::Lag as usize].write(0, lag)
    }
}

/// A prompt's rows about the position where an indexer begins to leave tokens out (`IdxPick::whole_below`): the rows before it take plain attention, the rows from it on the
/// attention over their picks, and which of the two a row takes may depend on its position alone. The indexer's and the attention's operations of the first layer with such an
/// indexer, on `n` rows of products made at random: the prompt whole, then in two pieces cut before, at and after that position and well to either side of it, then whole
/// with another sequence's rows before it in the pass. Every row's attention, the indexer's raw keys and its pools have to be the first run's to the bit. Then once with every
/// row on the attention over its picks: the rows before that position within a bound of it, all else the same to the bit. The line that says so, or what differed; None for
/// a model with no such indexer.
fn cuts(dy: &mut Dyn, id: &str, most: usize, vocab: usize) -> Result<Option<std::result::Result<String, String>>> {
    // (the other sequence's rows in the pass, at positions past the prompt's)
    const BESIDE: usize = 9;
    // (of the largest value, some two steps of bf16 there: the bound `attncheck` has for one kernel's rows against another's)
    const OVER_PICKS: f32 = 1.0e-2;
    let found = dy.big.d.layers.iter().enumerate().find_map(|(l, ops)| {
        ops.windows(3).enumerate().find_map(|(i, w)| match w {
            [Op::IdxMean { heads, dim, block, keys, pools, .. }, Op::IdxPick(x), Op::Attn(a)] if a.picked => {
                x.whole_below().map(|whole| (l, i, whole, ((heads + 1) * dim, a.stride, a.nq * a.d), (*keys, *pools, *dim, *block)))
            }
            _ => None,
        })
    });
    let Some((l, first, whole, (iw, mw, aw), (keys, pools, dim, block))) = found else { return Ok(None) };
    let n = most.min(dy.chunk - BESIDE).min(dy.ctx - BESIDE);
    if whole + 2 >= n {
        println!("     {id:11} L{l} attention: its indexer leaves tokens out from position {whole} on; a prompt of {n} rows is not cut there (--prompt, --chunk, --ctx)");
        return Ok(None);
    }
    let mut rng = Rng(0x2026_1224_0000_0001);
    let mut words = |k: usize| -> Vec<u16> { rng.v(k).into_iter().map(|x| (bf16(x).to_bits() >> 16) as u16).collect() };
    let (index, mix) = (words((n + BESIDE) * iw), words((n + BESIDE) * mw));
    // the passes of a run, each its sequences' rows (the positions they start at and how many): every row's attention at its position, then the raw keys and the pools
    let run = |dy: &mut Dyn, passes: &[&[(usize, usize)]]| -> Result<(Vec<u16>, Vec<u16>)> {
        dy.kc.fill_async(0, dy.dev.stream)?;
        let mut out = vec![0u16; (n + BESIDE) * aw];
        for parts in passes {
            let pos: Vec<u32> = parts.iter().flat_map(|&(at, rows)| (at..at + rows).map(|x| x as u32)).collect();
            let tok: Vec<u32> = pos.iter().map(|&x| (x * 37 + 11) % vocab as u32).collect();
            dy.entry_begin(&pos, &tok)?;
            let of = |v: &[u16], w: usize| -> Vec<u16> { pos.iter().flat_map(|&x| v[x as usize * w..][..w].iter().copied()).collect() };
            dy.big.slots[Slot::Qr as usize].write(0, &of(&index, iw))?;
            dy.big.slots[Slot::Mix as usize].write(0, &of(&mix, mw))?;
            if let [_] = parts[..] {
                dy.entry_ops(l, first..first + 3, pos.len())?;
            } else {
                let (slot, kc, vc) = (dy.seq, dy.kc.ptr, dy.vc.ptr);
                let mut row0 = 0;
                for &(start, rows) in *parts {
                    dy.parts.push(super::rows::Part { slot, row0, rows, start, kc, vc, states: Vec::new(), to: None, word: 0 });
                    row0 += rows;
                }
                let ran = dy.kc_parts(l, first..first + 3);
                dy.parts.clear();
                ran?;
            }
            dy.dev.sync()?;
            let mut got = vec![0u16; pos.len() * aw];
            dy.big.slots[Slot::Att as usize].read(0, &mut got)?;
            for (&x, row) in pos.iter().zip(got.chunks(aw)) {
                out[x as usize * aw..][..aw].copy_from_slice(row);
            }
        }
        // (the other sequence's rows are in no comparison)
        out.truncate(n * aw);
        let (mut raw, mut pooled) = (vec![0u16; n * dim], vec![0u16; n / block * dim]);
        dy.kc.read(dy.ring_off[keys].0 as usize, &mut raw)?;
        dy.kc.read(dy.ring_off[pools].0 as usize, &mut pooled)?;
        raw.extend(pooled);
        Ok((out, raw))
    };
    let before = dy.whole_took().unwrap_or(0);
    let want = run(dy, &[&[(0, n)]])?;
    let mut at: Vec<usize> = vec![whole / 2, whole - 1, whole, whole + 1, (whole + n) / 2];
    at.retain(|&c| c > 1 && c + 1 < n);
    let mut apart = Vec::new();
    let mut hold = |what: String, got: &(Vec<u16>, Vec<u16>)| {
        let rows: Vec<usize> = (0..n).filter(|t| want.0[t * aw..][..aw] != got.0[t * aw..][..aw]).collect();
        if let (Some(a), Some(b)) = (rows.first(), rows.last()) {
            apart.push(format!("{what}: the attention of {} rows differs, positions {a} to {b}", rows.len()));
        }
        if want.1 != got.1 {
            apart.push(format!("{what}: the indexer's keys differ"));
        }
    };
    for &c in &at {
        hold(format!("cut at {c}"), &run(dy, &[&[(0, c)], &[(c, n - c)]])?);
    }
    hold("beside another sequence's rows".into(), &run(dy, &[&[(n, BESIDE), (0, n)]])?);
    let (took, runs) = (dy.whole_took().unwrap_or(0) - before, at.len() + 2);
    if took != runs * whole {
        apart.push(format!("{took} rows took plain attention in {runs} runs, where {whole} of each are under the indexer's budget"));
    }
    // (the same rows over their picks, which are all the tokens up to their own: two kernels' sums of the same terms, so near and seldom the same to the last bit)
    let by = dy.picks.as_ref().map_or(0, |r| r.whole.replace(0));
    let picks = run(dy, &[&[(0, n)]]);
    if let Some(r) = &dy.picks {
        r.whole.set(by);
    }
    let picks = picks?;
    let (plain, past) = want.0.split_at(whole * aw);
    if past != &picks.0[whole * aw..] || want.1 != picks.1 {
        apart.push("over the picks alone: the rows past the budget or the indexer's keys differ".into());
    }
    let value = |x: u16| f32::from_bits((x as u32) << 16);
    let most = plain.iter().fold(0f32, |m, &x| m.max(value(x).abs()));
    let gaps: Vec<f32> = plain.iter().zip(&picks.0).map(|(&x, &y)| (value(x) - value(y)).abs() / most).collect();
    let (far, other) = (gaps.iter().fold(0f32, |m, &g| m.max(g)), plain.iter().zip(&picks.0).filter(|(x, y)| x != y).count());
    if !gaps.iter().all(|&g| g <= OVER_PICKS) {
        apart.push(format!("over the picks alone: a value of the rows under the budget is {far:.2e} of the largest away (bound {OVER_PICKS:.1e})"));
    }
    dy.reset()?;
    let head = format!("{id:11} {:22} a prompt of {n} rows, its indexer leaving tokens out from position {whole} on", format!("L{l} attention"));
    Ok(Some(match apart.is_empty() {
        true => Ok(format!(
            "{head}, {took} rows by plain attention: the same to the bit whole, cut at {at:?} and beside another sequence's rows; over the picks alone {other} of the {} values under the budget are other bits, by {far:.2e} of the largest at most (bound {OVER_PICKS:.1e})",
            plain.len()
        )),
        false => Err(format!("{head}: {}", apart.join("; "))),
    }))
}

/// Sequence `seq`'s latent cache in a block of the reference (made where the block has not run it yet).
fn latent_cache(b: &mut RefLayer, seq: u32) -> Result<&mut LatentCache> {
    match b.seqs.entry(seq).or_insert_with(|| SeqState::Mla(LatentCache::default())) {
        SeqState::Mla(c) => Ok(c),
        _ => err("a latent attention's sequence state is not a latent cache"),
    }
}

/// A latent attention's indexer of its own in a block (none for a shared one, which takes the picks of the layer before), or a compressed attention's that
/// picks for itself (an index source: none for one that reads another's picks), as the picks' judge takes it (an entry a pool of its own).
fn own_indexer(b: &RefLayer) -> Option<Indexer> {
    match &b.block.body {
        Body::Mixer(Mixer::Mla(x)) => x.indexer.clone().filter(|ix| !ix.shared),
        Body::Mixer(Mixer::Compressed(c)) if c.ratio > 0 && c.share.is_none_or(|s| s.picks.is_none()) => c.indexer.clone().map(|ix| Indexer { block: 1, ..ix }),
        _ => None,
    }
}

/// Sequence `seq`'s picks to take and record of choices in a block of the reference whose indexer picks for itself: a latent attention's cache's, or a
/// compressed attention's state's (each made where the block has not run the sequence yet).
fn picks_of(b: &mut RefLayer, seq: u32) -> Result<(&mut std::collections::VecDeque<Vec<usize>>, &mut Option<Vec<Picked>>)> {
    let comp = matches!(b.block.body, Body::Mixer(Mixer::Compressed(_)));
    match b.seqs.entry(seq).or_insert_with(|| if comp { SeqState::Comp(CompState::default()) } else { SeqState::Mla(LatentCache::default()) }) {
        SeqState::Mla(c) => Ok((&mut c.take, &mut c.picked)),
        SeqState::Comp(c) => Ok((&mut c.take, &mut c.picked)),
        _ => err("an indexer's sequence state is neither a latent cache nor a compressed attention's"),
    }
}

/// The rows of a body's pass where the engine's indexer picks (`rows`, traced with their inputs) are not the reference's own (`picked`, the reference's
/// records of the same rows, taking the engine's picks): each judged by the reference's indexer on the engine's own input (`logits::picks_apart`, the rule
/// the logits checks hold an engine to), and named; those whose choice there differs by `NEAR` or more (or that no tie explains: NaN) are returned.
fn indexer_apart(ix: &Indexer, picked: Vec<Picked>, rows: Vec<crate::logits::PickRow>, at: usize, l: usize, b: usize) -> Vec<String> {
    let mut bad = Vec::new();
    for a in crate::logits::picks_apart(&[picked], &vec![rows], std::slice::from_ref(ix)) {
        let line = format!(
            "position {} (pools only the reference's own {:?}, only the engine's {:?}: {:.1e} apart on the engine's own input, {:.1e} on the reference's)",
            at + a.token,
            a.reference,
            a.engine,
            a.margin,
            a.own_margin
        );
        println!("     L{l} B{b} the engine's picks are not the reference's own at {line}");
        if !(a.margin < NEAR) {
            bad.push(line);
        }
    }
    bad
}

/// A latent attention's head weights, held where the reference of the kind holds them: within this of the largest weight of the reference's fp32 product
/// (the order of an fp32 sum moves a weight by some 2^-20 of it; one rounded to bf16 by up to 2^-9).
const WEIGHTS: f32 = 1e-4;

/// Picks of a latent attention apart from the reference's choice on the same queries, keys and fp32 head weights by less than this (`Picked::margin_between`)
/// are the order of fp32 sums; bf16 head weights move a choice by up to some 2^-9 of a score, which `logitsmodel glm-dsa DIR --ties` makes the decisive part.
const ORDER: f32 = 1e-4;

/// A latent attention's indexer where its head weights decide (GLM-5.3's `weights_proj`, which transformers keeps in float32 and the reference of the kind
/// computes in fp32): each row's head weights' product as the engine held it against the reference's product of the same input row (`h`, the GPU's own, `d`
/// a row), and its picks against the reference's choice (`mla::choose_among`) on the engine's own queries and keys with the reference's fp32 weights; printed
/// with the rows where the weights rounded to bf16 would pick another set (near ties the fp32 weights decide). Returned: a weight past `WEIGHTS`, and the
/// rows whose picks are apart by `ORDER` or more (or by a choice no tie explains), each named.
fn head_weights(
    ix: &Indexer,
    p: &crate::runtime::reference::Params,
    (h, d): (&[f32], usize),
    rows: &[crate::logits::PickRow],
    at: usize,
    (l, b): (usize, usize),
) -> Result<Vec<String>> {
    let (mut worst, mut alike, mut flips, mut bad) = (0f32, 0usize, 0usize, Vec::new());
    for (t, r) in rows.iter().enumerate() {
        let w = p.prod("indexer_weights", &h[t * d..][..d])?;
        let top = w.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-30);
        if w.len() != r.w.len() {
            return Err(Error(format!("L{l} B{b}: {} head weights traced, the reference has {}", r.w.len(), w.len())));
        }
        worst = worst.max(w.iter().zip(&r.w).fold(0f32, |m, (a, e)| m.max((a - e).abs())) / top);
        // (among the row's candidates: with a window beside the picks, the positions before it alone, `PickRow::candidates`)
        let want = crate::logits::pick_on(ix, r, &w);
        let rounded: Vec<f32> = w.iter().map(|&x| bf16(x)).collect();
        flips += (crate::logits::pick_on(ix, r, &rounded).own != want.own) as usize;
        if r.picks == want.own {
            alike += 1;
            continue;
        }
        let margin = want.margin_between(&r.picks);
        let line = format!("position {}: the engine's picks {margin:.1e} from the reference's choice on its queries and keys with fp32 head weights", at + t);
        println!("     L{l} B{b} {line}");
        if !(margin < ORDER) {
            bad.push(line);
        }
    }
    println!(
        "     L{l} B{b} indexer: head weights within {worst:.1e} of the reference's fp32 product; picks the reference's on {alike} of {} rows; bf16 head \
         weights would pick another set on {flips}",
        rows.len()
    );
    if !(worst < WEIGHTS) {
        bad.push(format!("head weights {worst:.1e} from the reference's fp32 product"));
    }
    Ok(bad)
}

/// What one pass of a layer compares: the comparisons' (where, kind, class, value, the rows near a tie, the indexer's choices apart).
type Got = Vec<(String, String, Class, f32, Vec<String>, Vec<String>)>;

/// A pass's rows: their tokens, the first's position, each row's residual before the layer, and with lagged mHC the weights its first block takes ([rows, 4]).
/// Which piece of the CUDA backend (`runtime::cuda`) a run of the executor's operations is: a block's body, the residual's operations before or after one, the
/// embedding, the head.
#[derive(Clone, Copy, Debug)]
enum Piece {
    Body(usize),
    Before(usize),
    After(usize),
    Embed,
    Head,
}

type Built<'e> = Box<dyn LayerImpl<Cuda<'e>>>;

/// Every piece of a case's model built through the CUDA backend from the description's blocks (`Backend::build`, `Backend::build_around`), and its queue:
/// what each run of operations goes through here, as a kind's entry point.
struct Seam<'e> {
    q: Exec<'e>,
    body: Vec<Built<'e>>,
    before: Vec<Built<'e>>,
    after: Vec<Built<'e>>,
    embed: Built<'e>,
    head: Built<'e>,
    /// The executor's own cut of its layers (`entry::pieces`): the operations each piece holds, which a run is checked against.
    cut: super::entry::Pieces,
}

impl<'e> Seam<'e> {
    fn new(cu: &Cuda<'e>, dy: &Dyn, m: &RefModel) -> Result<Seam<'e>> {
        let (d, w, place, mut mem) = (m.desc.hidden, cuda::Held, Placement::default(), Arenas::default());
        if cu.blocks() != m.layers.len() {
            return err(format!("the backend's executor holds {} blocks, the description {}", cu.blocks(), m.layers.len()));
        }
        let mut around = |a: Around| cu.build_around(&a, &w, &place, &mut mem);
        let mut before = Vec::new();
        let mut after = Vec::new();
        for (index, x) in m.layers.iter().enumerate() {
            before.push(around(Around::Before { index, block: &x.block })?);
            after.push(around(Around::After { index, block: &x.block })?);
        }
        let (embed, head) = (around(Around::Embed(&m.desc.embed))?, around(Around::Head { norm: &m.desc.final_norm, head: &m.desc.head })?);
        let body = m
            .layers
            .iter()
            .enumerate()
            .map(|(index, x)| cu.build(&LayerDesc { index, block: &x.block, hidden: d }, &w, &place, &mut Arenas::default()))
            .collect::<Result<Vec<_>>>()?;
        Ok(Seam { q: cu.queue(0)?, body, before, after, embed, head, cut: super::entry::pieces(&dy.big.d.layers)? })
    }

    /// The layer and operations piece `p` holds (none for the embedding and the head).
    fn ops(&self, p: Piece) -> Option<(usize, Range<usize>)> {
        match p {
            Piece::Body(b) => self.cut.body.get(b).map(|(l, r, _)| (*l, r.clone())),
            Piece::Before(b) => self.cut.before.get(b).cloned(),
            Piece::After(b) => self.cut.after.get(b).cloned(),
            Piece::Embed | Piece::Head => None,
        }
    }

    /// Piece `p` on the n rows at positions `at`.., tokens `tok` (the head on the last of them), through its `LayerImpl::run`: the pass's metadata written first
    /// (`Exec::begin`, before each run as each of this check's runs is a pass of its own), and waited for after (the slots are read next). For a run of
    /// layer `l`'s operations `r`, the piece's own are checked to be those.
    fn run(&mut self, dy: &Dyn, p: Piece, at_ops: Option<(usize, &Range<usize>)>, n: usize, at: usize, tok: &[u32]) -> Result<()> {
        if let Some((l, r)) = at_ops {
            if self.ops(p) != Some((l, r.clone())) {
                return err(format!("layer {l}'s operations {r:?}: the backend's piece {p:?} holds {:?}", self.ops(p)));
            }
        }
        let pos: Vec<u32> = (at..at + n).map(|x| x as u32).collect();
        self.q.begin(&pos, tok)?;
        let Seam { q, body, before, after, embed, head, .. } = self;
        let piece = match p {
            Piece::Body(b) => &mut body[b],
            Piece::Before(b) => &mut before[b],
            Piece::After(b) => &mut after[b],
            Piece::Embed => embed,
            Piece::Head => head,
        };
        piece.run(&mut StepCx { queue: q, positions: &pos, seqs: &vec![0; n], tokens: tok }, &mut cuda::Rows { n, head: 1 })?;
        dy.dev.sync()
    }
}

struct Rows<'a> {
    at: usize,
    tok: &'a [u32],
    /// The sequence's tokens before the pass's (an averaged n-gram embedding reads them).
    before: &'a [u32],
    x0: Vec<f32>,
    lag: Option<Vec<f32>>,
}

/// Layer `l` of the executor (blocks `starts[l]..starts[l + 1]`, `block_starts`) on `rows` (the depth mix's completed groups made by `rng`). With what it
/// compared, the residual the layer left (as the slot holds it).
/// `lend`: the picks the last latent attention with an indexer of its own took for the pass's rows (each row's entries), which a layer whose indexer is
/// shared attends to, as the engine's does (`MlaOp::lent`); set by such a body here.
#[allow(clippy::too_many_arguments)]
fn pass(
    dy: &Dyn,
    seam: &mut Seam,
    m: &mut RefModel,
    l: usize,
    starts: &[usize],
    rows: Rows,
    rng: &mut Rng,
    lend: &mut Option<Vec<Vec<usize>>>,
) -> Result<(Got, Vec<f32>)> {
    let Rows { at, tok, before, x0, lag } = rows;
    let (d, layers, n) = (m.desc.hidden, dy.big.d.layers.len(), tok.len());
    let (first, per) = (starts[l], starts[l + 1] - starts[l]);
    // (the embedding's own run of the first layer, the averaged n-gram embedding's, is the embedding's piece's: `Piece::Embed` runs it)
    let runs_l: Vec<(Run, Range<usize>)> = runs(&dy.big.d.layers[l]).into_iter().filter(|(k, _)| *k != Run::Embed).collect();
    // (the residual: mHC's streams where the model has them, else X; the depth mix's completed groups in Blk, or a value residual's source)
    let state = dy.kc_state();
    let sw = dy.kc_width(state);
    if x0.len() != n * sw {
        return err(format!("layer {l}: a residual of {} values for {n} rows of {sw}", x0.len()));
    }
    let depth = matches!(m.layers[first].block.residual, Residual::DepthMix(_));
    let (bw, nb) = (dy.kc_width(Slot::Blk), groups_before(m, first));
    // (a looped run's messages' sources, each row's made at random as the slot holds them: a later pass's layers read them)
    let bank_slot = super::inkling2::BANK;
    let kw = if m.layers.iter().any(|x| x.messages.is_some()) { dy.kc_width(bank_slot) } else { 0 };
    let bank: Vec<f32> = rng.v(n * kw).into_iter().map(bf16).collect();
    let mut rows: Vec<Row> = Vec::with_capacity(n);
    // (a model with a value residual holds each row's value source there, the reference's of the row's token: `RefModel::value_source`; a model whose looped
    // passes start from the entry, each row's entry made at random, which a later pass's start reads)
    let v_res = m.layers.iter().any(crate::runtime::reference::RefLayer::v_res);
    let entered = m.layers.iter().any(|x| x.enters.is_some());
    let blk = if bw > 0 && entered {
        let mut b = vec![0f32; n * bw];
        for t in 0..n {
            // (a unit vector, as an entry's norm is, rounded as the slot holds it)
            let v = rng.v(d);
            let r = 1.0 / v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-30);
            b[t * bw..][..d].iter_mut().zip(v).for_each(|(b, x)| *b = bf16(x * r));
        }
        b
    } else if bw > 0 && v_res {
        let mut b = vec![0f32; n * bw];
        for t in 0..n {
            b[t * bw..][..d].copy_from_slice(&m.value_source(tok[t])?);
        }
        b
    } else if bw > 0 {
        let mut b = vec![0f32; n * bw];
        for t in 0..n {
            b[t * bw..][..nb * d].copy_from_slice(&rng.v(nb * d));
        }
        b
    } else {
        Vec::new()
    };
    // the layer's residual on the GPU: the state x0, the bodies' outputs zero, the depth mix's completed groups, and with lagged mHC the weights the layer's first
    // block takes (each row's)
    let reset = |x: &[f32], blk: &[f32]| -> Result<()> {
        dy.kc_put(state, x)?;
        for s in [Slot::O, Slot::D] {
            if dy.kc_width(s) > 0 {
                dy.kc_put(s, &vec![0.0; n * dy.kc_width(s)])?;
            }
        }
        if bw > 0 {
            dy.kc_put(Slot::Blk, blk)?;
        }
        if kw > 0 {
            dy.kc_put(bank_slot, &bank)?;
        }
        match &lag {
            Some(w) => dy.kc_put_lag(w),
            None => Ok(()),
        }
    };
    reset(&x0, &blk)?;
    for t in 0..n {
        let x = x0[t * sw..][..sw].to_vec();
        let dp = depth.then(|| Depth { sources: (0..nb).map(|j| blk[t * bw + j * d..][..d].to_vec()).collect(), partial: Some(x.clone()) });
        let lw = lag.as_ref().map(|w| w[t * 4..][..4].to_vec());
        let entry = entered.then(|| blk[t * bw..][..d].to_vec());
        let bank = bank[t * kw..][..kw].chunks(d).map(<[f32]>::to_vec).collect();
        rows.push(Row { x, depth: dp, hc: None, lag: lw, normed: None, entry, held: None, bank });
    }
    let mut got: Got = Vec::new();
    let mut put = |at: String, kind: String, class: Class, v: f32, near: Vec<String>, apart: Vec<String>| got.push((at, kind, class, v, near, apart));
    // (the blocks whose normed input a later block reads, and each block's input on the GPU: H, or `lower::SHORTCUT` where its normed input is kept for a
    // later block of its layer and for the block that reads it there; an encoder's first block reads the normed embedding itself, in X)
    let sources: Vec<usize> = m.layers.iter().filter_map(crate::runtime::reference::RefLayer::input_of).collect();
    let in_slot: Vec<Slot> = (0..m.layers.len())
        .map(|b| match () {
            _ if sources.contains(&b) || m.layers[b].input_of().is_some() => super::lower::SHORTCUT,
            _ if dy.big.d.family == super::encoder::FAMILY && m.layers[b].block.norm_in.kind == NormKind::Identity => Slot::X,
            _ => Slot::H,
        })
        .collect();
    // the reference's input to block b (or the final norm's, b = None), from each row's residual: H as the reference makes it (after a parallel block, the
    // normed input that block's norm made of the residual before its add, which the reference's model hands on: `RefModel::forward_seen`; for a block that
    // reads an earlier block's normed input, that input as the row's pass held it)
    let pre = |m: &RefModel, rows: &mut Vec<Row>, b: Option<usize>| -> Result<Vec<f32>> {
        let mut h = Vec::with_capacity(n * d);
        for r in rows.iter_mut() {
            match b {
                None => h.extend(m.final_h_with(&r.x, r.depth.as_ref(), r.lag.as_deref().unwrap_or(&[]))?),
                Some(b) if m.layers[b].input_of().is_some() => {
                    let held =
                        r.held.clone().ok_or_else(|| Error(format!("block {b} reads an earlier block's normed input, which the row's pass has not made")))?;
                    h.extend(held);
                }
                Some(b) if b > 0 && m.layers[b - 1].block.residual == Residual::Parallel => {
                    let held = r.normed.take().ok_or_else(|| Error(format!("block {b}: after a parallel block, with no normed input of it")))?;
                    h.extend(m.layers[b].norm_in(&held));
                }
                Some(b) => {
                    let blk = &m.layers[b];
                    // (a looped pass's start: the residual the final norm of itself plus the entry's, as the executor's first run makes it)
                    blk.enter(&mut r.x, &mut r.entry)?;
                    let input = match (&blk.block.residual, r.depth.as_mut()) {
                        // (a later pass's block of a looped run with messages: its mixes through the gates with the row's messages)
                        (Residual::DepthMix(dm), Some(dp)) => {
                            blk.gated(&depth_input(blk, b, *dm, dp)?, &r.bank).map_err(|e| e.context(format!("block {b}")))?
                        }
                        // (lagged mHC: weighed by the block before's weights, this block's own kept for the next)
                        (Residual::Streams(s @ StreamsP { lagged: true, .. }), _) => {
                            let (own, post, comb) = hc_weights(s, &blk.p, &r.x)?;
                            let w = r.lag.replace(own).ok_or_else(|| Error(format!("block {b}: lagged mHC with no weights before it")))?;
                            r.hc = Some((post, comb));
                            collapse(s, &w, &r.x, d)
                        }
                        _ => {
                            let (input, hc) = blk.pre(&r.x)?;
                            r.hc = hc;
                            input
                        }
                    };
                    let normed = blk.norm_in(&input);
                    if blk.block.residual == Residual::Parallel {
                        r.normed = Some(normed.clone());
                    }
                    if sources.contains(&b) {
                        r.held = Some(normed.clone());
                    }
                    h.extend(normed);
                }
            }
        }
        Ok(h)
    };
    // the residual rule of block b with the GPU's output o of its body
    let post = |m: &RefModel, rows: &mut Vec<Row>, b: usize, o: &[f32]| -> Result<()> {
        let blk = &m.layers[b];
        for (t, r) in rows.iter_mut().enumerate() {
            let ot = blk.norm_out(o[t * d..][..d].to_vec());
            match r.depth.as_mut() {
                Some(dp) => dp.add(&ot),
                None => blk.post(&mut r.x, &ot, r.hc.take())?,
            }
        }
        Ok(())
    };
    // the GPU's residual against the reference's
    let state_rel = |rows: &Vec<Row>| -> Result<f32> {
        let x = dy.kc_get(state, n)?;
        let want: Vec<f32> = rows.iter().flat_map(|r| r.depth.as_ref().map_or(r.x.clone(), |dp| dp.partial.clone().unwrap_or(vec![0.0; d]))).collect();
        let mut v = rel(&x, &want);
        if depth {
            let b = dy.kc_get(Slot::Blk, n)?;
            let (got, want): (Vec<f32>, Vec<f32>) = rows
                .iter()
                .enumerate()
                .flat_map(|(t, r)| {
                    let dp = r.depth.as_ref().expect("a depth mix");
                    dp.sources.iter().enumerate().flat_map(move |(j, s)| (0..d).map(move |i| (t, j, i, s[i])))
                })
                .map(|(t, j, i, w)| (b[t * bw + j * d + i], w))
                .unzip();
            v = v.max(rel(&got, &want));
        }
        Ok(v)
    };
    // (an n-gram embedding's input is the residual itself: before it the residual alone is compared)
    let ngram = |m: &RefModel, b: usize| matches!(m.layers[b].block.body, Body::Ngram(_));
    if l == 0 {
        // the embedding of the pass's tokens (`Piece::Embed`: their rows, the description's first operation) and the residual's operations into the first block, against
        // the reference's embedding of them (`RefModel::forward_seen`'s) and its input to that block; then the layer's own residual as below
        let e = &m.desc.embed;
        let mut er: Vec<Row> = Vec::with_capacity(n);
        // (the sequence's tokens before each row: an averaged n-gram embedding's rows are read by them)
        let mut seq = before.to_vec();
        for (t, &k) in tok.iter().enumerate() {
            let mut row = m.embed_row(k as usize);
            if let Some(g) = &e.ngram {
                row = crate::runtime::reference::ngram::mean(g, &m.p, &seq, k, &row)?;
            }
            seq.push(k);
            let mut row: Vec<f32> = row.into_iter().map(|v| v * e.scale).collect();
            if let Some(nm) = e.norm {
                row = crate::runtime::reference::norm::norm(&nm, &row, m.p.opt("embed_norm"), None);
            }
            let x: Vec<f32> = (0..sw / d).flat_map(|_| row.iter().copied()).collect();
            let dp = depth.then(|| Depth { sources: Vec::new(), partial: Some(row.clone()) });
            er.push(Row {
                x,
                depth: dp,
                hc: None,
                lag: lag.as_ref().map(|w| w[t * 4..][..4].to_vec()),
                normed: None,
                entry: None,
                held: None,
                bank: Vec::new(),
            });
        }
        reset(&vec![0.0; n * sw], &vec![0.0; blk.len()])?;
        seam.run(dy, Piece::Embed, None, n, at, tok)?;
        if let Some((Run::Residual, r)) = runs_l.first() {
            seam.run(dy, Piece::Before(first), Some((l, r)), n, at, tok)?;
        }
        let v = if ngram(m, first) {
            state_rel(&er)?
        } else {
            let h = pre(m, &mut er, Some(first))?;
            state_rel(&er)?.max(rel(&dy.kc_input(in_slot[first], three_inputs(m, first), n)?, &h))
        };
        let kind = format!(
            "embedding: {}scale {}{}, {} streams, and the {}",
            e.ngram.map_or(String::new(), |g| format!("the mean with {} hashed n-gram tables' projected rows, ", g.tables())),
            e.scale,
            if e.norm.is_some() { ", normed" } else { "" },
            e.streams.max(1),
            residual_label(Some(&m.layers[first].block))
        );
        put("the embedding into B0".into(), kind, Class::Residual, v, Vec::new(), Vec::new());
        reset(&x0, &blk)?;
    }
    let mut pending: Option<(usize, Vec<f32>)> = None;
    let mut body = 0;
    let mut last_ran = false;
    for (k, (run, r)) in runs_l.iter().enumerate() {
        let b = first + body;
        if *run == Run::Residual {
            // (the residual's operations after the layer's last body are its last block's `After`, else the next body's `Before`)
            let piece = if body == per { Piece::After(first + per - 1) } else { Piece::Before(b) };
            seam.run(dy, piece, Some((l, r)), n, at, tok)?;
            last_ran = true;
            if body == per {
                // (the trailing run: compared with the next layer's first run, below)
                continue;
            }
            if let Some((pb, o)) = pending.take() {
                post(m, &mut rows, pb, &o)?;
            }
            // (the reference's input first: a depth mix's group closes there)
            let v = if ngram(m, b) {
                state_rel(&rows)?
            } else {
                let h = pre(m, &mut rows, Some(b))?;
                state_rel(&rows)?.max(rel(&dy.kc_input(in_slot[b], three_inputs(m, b), n)?, &h))
            };
            put(format!("L{l} before B{b}"), residual_label(Some(&m.layers[b].block)), Class::Residual, v, Vec::new(), Vec::new());
            continue;
        }
        if body >= per {
            return err(format!("layer {l}: more bodies than its {per} blocks"));
        }
        if *run == Run::Ngram {
            if !ngram(m, b) {
                return err(format!("layer {l}: an n-gram embedding's operations where block {b} is {:?}", m.layers[b].block.body));
            }
            if let Some((pb, o)) = pending.take() {
                post(m, &mut rows, pb, &o)?;
            }
            let before: Vec<f32> = rows.iter().flat_map(|r| r.x.clone()).collect();
            seam.run(dy, Piece::Body(b), Some((l, r)), n, at, tok)?;
            last_ran = false;
            // (the reference's block on each row's residual: its norms per stream, its body with the row's token, its residual rule)
            for (t, row) in rows.iter_mut().enumerate() {
                let (input, hc) = m.layers[b].pre(&row.x)?;
                let h = m.layers[b].norm_in(&input);
                let o = m.body(b, 0, (at + t) as u32, tok[t], &h)?;
                let o = m.layers[b].norm_out(o);
                m.layers[b].post(&mut row.x, &o, hc)?;
            }
            let (class, kind) = label(&m.layers[b].block);
            let got = dy.kc_get(state, n)?;
            let want: Vec<f32> = rows.iter().flat_map(|r| r.x.clone()).collect();
            let own = |v: &[f32]| v.iter().zip(&before).map(|(a, b)| a - b).collect::<Vec<f32>>();
            println!("     L{l} B{b} {kind}: its own output (the streams' change) {:.2e} of its largest magnitude, not judged", rel(&own(&got), &own(&want)));
            put(format!("L{l} B{b}"), kind, class, rel(&got, &want), Vec::new(), Vec::new());
            body += 1;
            continue;
        }
        if k == 0 {
            // (a layer that begins with a body reads the H the layer before made: the reference's, rounded as a slot holds it)
            let h = pre(m, &mut rows, Some(b))?;
            dy.kc_put_input(in_slot[b], three_inputs(m, b), n, &h)?;
        }
        let h = dy.kc_input(in_slot[b], three_inputs(m, b), n)?;
        // (a latent attention with an indexer of its own: the engine's picks traced with the inputs it made them from, and the reference taking them, so
        // that each row is compared on the engine's choice and each choice apart is judged on the engine's own input: `indexer_apart`)
        let ix = own_indexer(&m.layers[b]);
        dy.trace_picks(ix.is_some());
        seam.run(dy, Piece::Body(b), Some((l, r)), n, at, tok)?;
        let traced = dy.trace_picks(false);
        last_ran = false;
        let out = out_slot(&dy.big.d.layers[l][r.end - 1])?;
        if dy.kc_width(out) != d {
            return err(format!("layer {l}: a body's output slot {out:?} of {} values, not {d}", dy.kc_width(out)));
        }
        let o = dy.kc_get(out, n)?;
        let rows_picked: Vec<crate::logits::PickRow> =
            traced
                .into_iter()
                .flat_map(|t| {
                    let (keys, window) = (std::rc::Rc::new(t.keys), t.window);
                    t.pos
                        .into_iter()
                        .zip(t.picks)
                        .zip(t.q.into_iter().zip(t.w))
                        .zip(t.inside)
                        .map(move |(((pos, picks), (q, w)), inside)| crate::logits::PickRow { pos, picks, q, w, keys: keys.clone(), inside, window })
                })
                .collect();
        if ix.is_some() {
            if rows_picked.len() != n {
                return err(format!("L{l} B{b}: the picks of {} rows traced, where the pass has {n}", rows_picked.len()));
            }
            let (take, picked) = picks_of(&mut m.layers[b], 0)?;
            (*take, *picked) = (rows_picked.iter().map(|r| r.picks.clone()).collect(), Some(Vec::new()));
            *lend = Some(rows_picked.iter().map(|r| r.picks.clone()).collect());
        }
        // (a layer whose indexer is shared: each row attends to the picks the latent attention with an indexer before it took for that row)
        let shared = matches!(&m.layers[b].block.body, Body::Mixer(Mixer::Mla(x)) if x.indexer.as_ref().is_some_and(|i| i.shared));
        if shared && lend.as_ref().is_none_or(|p| p.len() != n) {
            return err(format!("L{l} B{b}: a shared indexer's layer, with no picks of this pass's {n} rows lent to it"));
        }
        let (mut want, mut margin) = (Vec::with_capacity(n * d), Vec::with_capacity(n));
        for t in 0..n {
            if let Some(p) = lend.as_ref().filter(|_| shared) {
                latent_cache(&mut m.layers[b], 0)?.lent = std::iter::once(p[t].clone()).collect();
            }
            want.extend(m.body(b, 0, (at + t) as u32, tok[t], row_input(m, b, &h, t, d))?);
            // (a row on the engine's own picks is compared whatever the reference's own margin: none is left out as near a tie)
            margin.push(if ix.is_some() { f32::INFINITY } else { m.layers[b].margin });
        }
        let apart = match &ix {
            Some(ix) => {
                let (take, picked) = picks_of(&mut m.layers[b], 0)?;
                let picked = picked.take().unwrap_or_default();
                take.clear();
                // (a latent attention's: its head weights and its picks where they decide, `head_weights`)
                let mut held = match &m.layers[b].block.body {
                    Body::Mixer(Mixer::Mla(_)) => head_weights(ix, &m.layers[b].p, (&h, d), &rows_picked, at, (l, b))?,
                    _ => Vec::new(),
                };
                held.extend(indexer_apart(ix, picked, rows_picked, at, l, b));
                held
            }
            None => Vec::new(),
        };
        // (each row's largest difference over the pass's scale; a row past the bound whose choice was near a tie is left out, and named)
        let (class, kind) = label(&m.layers[b].block);
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
        let (mut worst, mut near) = (0f32, Vec::new());
        if crate::tune!("GLYD_KINDCHECK_ROWS").is_some() {
            println!("     L{l} B{b} the pass's scale (the reference's largest magnitude on its {n} rows): {scale:.3e}");
        }
        for t in 0..n {
            let r = rel(&o[t * d..][..d], &want[t * d..][..d]) * want[t * d..][..d].iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30) / scale;
            // (GLYD_KINDCHECK_ROWS: each row's difference, a body at a time)
            if crate::tune!("GLYD_KINDCHECK_ROWS").is_some() {
                let own = want[t * d..][..d].iter().fold(0f32, |a, v| a.max(v.abs()));
                println!("     L{l} B{b} position {}: {r:.2e} (margin {:.1e}; the row's own largest magnitude {own:.3e})", at + t, margin[t]);
            }
            if margin[t] < NEAR && r > bound(class) {
                near.push(format!("position {} (margin {:.1e}, off by {r:.1e})", at + t, margin[t]));
            } else {
                worst = worst.max(r);
            }
        }
        put(format!("L{l} B{b}"), kind, class, worst, near, apart);
        pending = Some((b, o));
        body += 1;
    }
    if body != per {
        return err(format!("layer {l}: {body} bodies, where it has {per} blocks"));
    }
    // the residual after the last body: the layer's last run and the next layer's first (its norm), or the final norm
    let next = (l + 1 < layers).then(|| runs(&dy.big.d.layers[l + 1]).into_iter().next().filter(|(k, _)| *k == Run::Residual)).flatten();
    if let Some((_, r)) = &next {
        seam.run(dy, Piece::Before(starts[l + 1]), Some((l + 1, r)), n, at, tok)?;
    }
    // (the last layer of a description whose head adds its last block's output, `head_adds`: after the layer's last run the residual is the one before that
    // output, the reference's before its rule, and the slot holds the output as the block's norm after it leaves it; the add and the final norm are the
    // head's, judged with it below)
    let deferred = head_adds(&dy.big.d, l);
    if let (true, Some(y), Some((pb, o))) = (last_ran, deferred, pending.as_ref()) {
        let blk = &m.layers[*pb];
        let want: Vec<f32> = (0..n).flat_map(|t| blk.norm_out(o[t * d..][..d].to_vec())).collect();
        let v = state_rel(&rows)?.max(rel(&dy.kc_get(y, n)?, &want));
        let norm = match blk.block.norm_out {
            Some(nm) if nm.weight == NormWeight::PlusOne => "RMS (1 + w)",
            Some(_) => "RMS",
            None => "no",
        };
        put(format!("L{l} after B{pb}"), format!("the {norm} norm after the block, its add the head's"), Class::Residual, v, Vec::new(), Vec::new());
    } else if last_ran || next.is_some() {
        if let Some((pb, o)) = pending.take() {
            post(m, &mut rows, pb, &o)?;
        }
        let b = (l + 1 < layers).then_some(starts[l + 1]);
        // (the next layer starts a later pass of a looped run with messages: the layer's last run kept each row's messages' sources and put the run's
        // entry back, `Op::PassEnd`, as the reference's row does here)
        if let Some(b) = b.filter(|&b| m.layers[b].restarts == Some(false)) {
            let keep = groups_before(m, b);
            for r in rows.iter_mut() {
                let dp = r.depth.as_mut().ok_or_else(|| Error(format!("block {b}: a later pass's start with no depth mix")))?;
                r.bank = restart(dp, keep)?;
            }
        }
        let v = match b {
            Some(b) if ngram(m, b) => state_rel(&rows)?,
            _ => {
                let h = pre(m, &mut rows, b)?;
                state_rel(&rows)?.max(rel(&dy.kc_input(b.map_or(Slot::H, |b| in_slot[b]), b.is_some_and(|b| three_inputs(m, b)), n)?, &h))
            }
        };
        let what = b.map_or("the final norm".to_string(), |b| format!("B{b}"));
        put(format!("L{l} before {what}"), residual_label(b.map(|b| &m.layers[b].block)), Class::Residual, v, Vec::new(), Vec::new());
    }
    // (the residual the layer leaves, read before the head adds to its last row: with the last block's output where the head adds it, as its add rounds it)
    let after = {
        let x = dy.kc_get(state, n)?;
        match deferred {
            Some(y) => x.iter().zip(dy.kc_get(y, n)?).map(|(a, b)| bf16(a + b)).collect(),
            None => x,
        }
    };
    if l + 1 == layers {
        // the head (`Piece::Head`) on the pass's last row: where the description adds the final norm in the head (`ModelDesc::final_norm`), its input against the
        // reference's final norm of the row's residual; then the logits against the reference's head on the GPU's own input. The head is one product of that input by
        // the head's matrix, then the soft-cap, all in floats: an MLP's product's arithmetic, so the MLP's class and bound.
        if let Some((pb, o)) = pending.take() {
            post(m, &mut rows, pb, &o)?;
        }
        seam.run(dy, Piece::Head, None, n, at, tok)?;
        let r = &rows[n - 1];
        let hn = m.final_h_with(&r.x, r.depth.as_ref(), r.lag.as_deref().unwrap_or(&[]))?;
        let hin = match dy.big.d.final_norm {
            Some(_) => {
                let h = dy.kc_get(Slot::Hlast, 1)?;
                put(format!("L{l} the head's final norm"), residual_label(None), Class::Residual, rel(&h, &hn), Vec::new(), Vec::new());
                h
            }
            None => dy.kc_get(Slot::H, n)?[(n - 1) * d..].to_vec(),
        };
        let mut logits = vec![0f32; m.desc.vocab];
        dy.big.logits.read(0, &mut logits)?;
        if logits.iter().all(|&x| x == bf16(x)) {
            return err("the head's logits are all bf16 values: its product was rounded");
        }
        let h = &m.desc.head;
        let want: Vec<f32> = m.logits_unrounded(&hin)?;
        let kind = format!(
            "head: the LM head{}{}{}",
            if h.scale != 1.0 { format!(", times {}", h.scale) } else { String::new() },
            h.softcap.map_or(String::new(), |c| format!(", soft-capped at {c}")),
            if h.correction { ", corrected in four parts" } else { "" }
        );
        put("the head".into(), kind, Class::Mlp, rel(&logits, &want), Vec::new(), Vec::new());
    }
    Ok((got, after))
}

/// The tokens of a pass of n rows at `at` (DeepSeek-V4's hash routing and the per-layer inputs read them; `--chain` embeds them).
fn tokens(n: usize, at: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|t| (((at + t) * 37 + 11) % vocab) as u32).collect()
}

/// How a case's passes are made: each layer's residual at random, or one run of the model (`--chain`, `--sequence`).
#[derive(Clone, Copy, PartialEq)]
enum Passes {
    Random,
    /// a layer's residual the one the GPU's layer before made (the first's the tokens' scaled embedding rows): the whole model's sequence of caches and
    /// positions, each block still on the GPU's own inputs
    Chain,
    /// the module's note
    Sequence,
}

/// A case's model made (its logits case's random one), loaded lossless, described and loaded on the reference; every layer through `pass`, a pass
/// (the prompt's rows, then each step's) at a time, in a model's order.
fn case(
    id: &'static str,
    dir: &Path,
    prompt: usize,
    steps: usize,
    how: Passes,
    given: Option<&[u32]>,
    sizes: (Option<usize>, Option<usize>),
) -> Result<Vec<Line>> {
    let chain = how == Passes::Chain;
    let c = crate::logits::find_case(id)?;
    if !dir.join("config.json").exists() {
        match c.weights {
            crate::logits::Weights::Random(make) => make(dir)?,
            crate::logits::Weights::Hub(h) => return err(format!("{id}: a Hub model ({h}), not a random one")),
        }
    }
    // (--chain: the logits cases' options, a context of 1,024 and the GPU's layout at the lossless level)
    // (--ctx N, --chunk N: a longer prompt than the 64 rows of one pass, for an attention that reads past a window: a sparse one's remote blocks)
    let (ctx, chunk) = (sizes.0.unwrap_or(if chain { 1024 } else { 256 }), sizes.1.unwrap_or(64));
    let o = Opts { ctx, chunk, part: 0, graph: false, device: 0, layout: if chain { None } else { Some(Layout::Tiered) } };
    let mut dy = match id {
        // (its logits case runs the experts lossy; here the lossless level's)
        "glm" => super::glm::load(dir, &o, Layout::Tiered)?,
        "nemotron-h" | "nemotron-puzzle" => crate::logits::load_dyn("nemotron", dir, &o, "penguin")?,
        _ => crate::logits::load_dyn(id, dir, &o, "penguin")?,
    };
    dy.reset()?;
    // (before any pass: the rows about an indexer's limit, on made-up products, which need no reference)
    let vocab = dy.big.d.vocab;
    match cuts(&mut dy, id, prompt, vocab)? {
        Some(Ok(said)) => println!("ok   {said}"),
        Some(Err(why)) => return err(why),
        None => {}
    }
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error(e.to_string()))?)
        .map_err(|e| Error(format!("config.json: {e}")))?;
    let d = crate::logits::described_from(&cfg, dir)?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
    let mut m = RefModel::load(&d, &described_source(&ck, &d))?;
    // (Engram's compressed vocabulary, which the directory holds beside the weights)
    crate::logits::put_token_map(&mut m, dir)?;
    let layers = dy.big.d.layers.len();
    let starts = block_starts(&dy.big.d.layers);
    if layers == 0 || starts[layers] != m.layers.len() {
        return err(format!("{id}: {} blocks, where the executor's {layers} layers run {}", m.layers.len(), starts[layers]));
    }
    // (the sequence's prompt is the rows of the first pass, and each step's row a token the model wrote: told to both sides, which an attention whose
    // window keeps the prompt reads, `kinds::Attn::prompt_kept`; no other kind does)
    let seq = dy.seqs().1;
    dy.prompt_is(seq, Some(prompt));
    m.prompt_is(Some(prompt as u32));
    // (every piece through the CUDA backend: each block's body built for its kind, the residual's operations around them, the embedding, the head)
    let cu = Cuda::over(&dy)?;
    let mut seam = Seam::new(&cu, &dy, &m)?;
    if prompt + steps + 1 > o.ctx || prompt > o.chunk {
        return err(format!(
            "nothing compared: a prompt of {prompt} is one pass here and wants --chunk {prompt} at the least (it is {}), and with {steps} steps after it --ctx {} at the least (it is {})",
            o.chunk,
            prompt + steps + 1,
            o.ctx
        ));
    }
    // (Blk is the depth mix's completed groups, or a value residual's source, which every pass puts anew from its tokens)
    if chain && (dy.kc_width(Slot::S) > 0 || (dy.kc_width(Slot::Blk) > 0 && !m.layers.iter().any(crate::runtime::reference::RefLayer::v_res))) {
        return err(format!("{id}: --chain takes a model of one residual stream"));
    }
    // (--sequence: the reference alone, a second copy, and the sequence's tokens)
    let mut alone = match how {
        Passes::Random | Passes::Chain => None,
        Passes::Sequence
            if m.layers
                .iter()
                .any(|b| matches!(b.block.residual, Residual::DepthMix(_) | Residual::Streams(crate::runtime::kinds::StreamsP { lagged: true, .. }))) =>
        {
            return err(format!("{id}: --sequence is not for a depth mix or lagged mHC"));
        }
        Passes::Sequence => {
            let mut alone = RefModel::load(&d, &described_source(&ck, &d))?;
            crate::logits::put_token_map(&mut alone, dir)?;
            alone.prompt_is(Some(prompt as u32));
            Some((alone, given.map_or_else(|| crate::logits::token_list(prompt + steps, m.desc.vocab, 0), <[u32]>::to_vec)))
        }
    };
    let sw = dy.kc_width(dy.kc_state());
    let lagged = m.layers.iter().any(|b| matches!(b.block.residual, Residual::Streams(StreamsP { lagged: true, .. })));
    let mut rngs: Vec<Rng> = (0..layers)
        .map(|l| Rng(0x2026_1123_0000_0001 ^ ((l as u64 + 1) << 32) ^ id.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64))))
        .collect();
    let mut lines: Vec<Vec<Line>> = (0..layers).map(|_| Vec::new()).collect();
    // (each layer's residual from the reference's own after it: the prompt's, the steps' worst)
    let mut apart = vec![(0f32, 0f32); layers];
    let scale = m.desc.embed.scale;
    // (the sequence's tokens, pass after pass)
    let mut seen: Vec<u32> = Vec::new();
    for (at, n) in std::iter::once((0, prompt)).chain((0..steps).map(|s| (prompt + s, 1))) {
        let tok: Vec<u32> = match &alone {
            Some((_, t)) => t[at..at + n].to_vec(),
            None => tokens(n, at, m.desc.vocab),
        };
        let mut own: Vec<Vec<f32>> = Vec::new();
        if let Some((m2, _)) = alone.as_mut() {
            m2.forward_seen(&tok, at as u32, &mut |x| own.push(x.to_vec()))?;
        }
        // (the first layer's residual: --chain the tokens' scaled embedding rows, --sequence the reference's own; at random each layer's otherwise)
        // (the picks a layer whose indexer is shared takes: the last latent attention's with one of its own, on this pass's rows)
        let mut lend = None;
        let mut x = match how {
            Passes::Chain => Some(tok.iter().flat_map(|&t| m.embed_row(t as usize).into_iter().map(|v| bf16(v * bf16(scale)))).collect::<Vec<f32>>()),
            _ => own.first().cloned(),
        };
        for l in 0..layers {
            let x0 = match x.take() {
                Some(x) => x,
                None => rngs[l].v(n * sw),
            };
            // (lagged mHC: the first layer's one-hot on stream 0, as the model's first block takes; another layer's at random in (0.1, 1), as sigmoid's plus
            // hc_eps are)
            let lag = lagged.then(|| match l {
                0 => (0..n * 4).map(|i| (i % 4 == 0) as u32 as f32).collect(),
                _ => rngs[l].v(n * 4).into_iter().map(|v| 0.55 + 0.45 * v).collect(),
            });
            let (got, after) = pass(&dy, &mut seam, &mut m, l, &starts, Rows { at, tok: &tok, before: &seen, x0, lag }, &mut rngs[l], &mut lend)?;
            if alone.is_some() {
                let want = &own[starts[l + 1]];
                let v = rel(&after, want);
                if crate::tune!("GLYD_KINDCHECK_ROWS").is_some() {
                    for t in 0..n.min(want.len() / sw.max(1)) {
                        println!(
                            "     L{l} after the layer, position {}: {:.2e} from the reference's own",
                            at + t,
                            rel(&after[t * sw..][..sw], &want[t * sw..][..sw])
                        );
                    }
                }
                apart[l] = if at == 0 { (v, 0.0) } else { (apart[l].0, apart[l].1.max(v)) };
            }
            if how != Passes::Random {
                x = Some(after);
            }
            if at == 0 {
                lines[l] = got
                    .into_iter()
                    .map(|(w, kind, class, v, near, apart)| Line { case: id, at: w, kind, class, prompt: v, steps: 0.0, near, rows: prompt + steps, apart })
                    .collect();
                continue;
            }
            if got.len() != lines[l].len() {
                return err(format!("{id} layer {l}: a step compared {} things, the prompt {}", got.len(), lines[l].len()));
            }
            for (line, (_, _, _, v, near, apart)) in lines[l].iter_mut().zip(got) {
                line.steps = line.steps.max(v);
                line.near.extend(near);
                line.apart.extend(apart);
            }
        }
        seen.extend(&tok);
    }
    for (l, of) in lines.iter().enumerate() {
        for x in of {
            let amd = crate::vendor::amd();
            let ok = x.ok(amd);
            let near = if x.near.is_empty() {
                String::new()
            } else if near_within(x.near.len(), x.rows, amd) {
                format!("; past the bound near a tie, not compared: {}", x.near.join(", "))
            } else {
                let most = if amd { "eight" } else { "sixteen" };
                format!("; {} of its {} rows past the bound near a tie and not compared, more than one in {most}: {}", x.near.len(), x.rows, x.near.join(", "))
            };
            let apart = if x.apart.is_empty() {
                String::new()
            } else {
                format!("; the indexer's picks apart from the reference's on the engine's own input, by NEAR or more: {}", x.apart.join(", "))
            };
            println!(
                "{} {:11} {:22} {}: prompt {:.2e}, steps {:.2e} (bound {:.0e}){near}{apart}",
                if ok { "ok  " } else { "FAIL" },
                x.case,
                x.at,
                x.kind,
                x.prompt,
                x.steps,
                bound(x.class)
            );
        }
        if alone.is_some() {
            println!(
                "     {id:11} {:22} the executor's residual from the reference's own run of the sequence: prompt {:.2e}, steps {:.2e} (no bound: everything before it included)",
                format!("L{l} after the layer"),
                apart[l].0,
                apart[l].1
            );
        }
    }
    Ok(lines.into_iter().flatten().collect())
}

/// The cases kindcheck runs (all of them where none is named): the logits checks' cases (src/logits.rs `cases`) but those
/// `addfamily::NOT_KINDCHECKED` names, which `addfamily::half_added` holds this list to.
pub const CASES: &[&str] = &[
    "gemma4",
    "gemma4-kv",
    "qwen35",
    "qwen35-wide",
    "qwen35moe",
    "qwen38moe",
    "intern",
    "minicpm",
    "dense",
    "domynedge",
    "granite-swa",
    "granite-moe",
    "granite",
    "granite-speech",
    "granite-docling",
    "granite-vision",
    "unlimited-ocr",
    "unlimited-ocr-2",
    "step5",
    "step5-released",
    "step5-sparse",
    "mellum",
    "dense-generic",
    "mellum-generic",
    "lfm3",
    "lfm3-vl",
    "muse-glimmer",
    "flint",
    "cohere2-moe",
    "north",
    "kolibri",
    "apertus",
    "ricursive",
    "beam",
    "nanbeige",
    "dory",
    "modernbert",
    "inkling",
    "mimo",
    "mimo-released",
    "minimax",
    "minimax-released",
    "cosmos",
    "cosmos-nano",
    "alpamayo-edge",
    "alpamayo-super",
    "ergo",
    "ergo-gguf",
    "nemotron-h",
    "nemotron-puzzle",
    "muse",
    "kimi",
    "kimi-dsa",
    "kimi-k31",
    "glm",
    "glm-dsa",
    "glm-dsa-f8",
    "glm-looped",
    "ling",
    "ling-looped",
    "ling-released",
    "mistral",
    "mistral-released",
    "alice",
    "inkling2",
    "inkling2-mini",
    "axk2",
    "dots3",
    "longcat",
    "longcat-lite",
    "hunyuan",
    "hy4",
    "deepseek-v4",
    "deepseek-v41",
    "qwen4x",
    "qwen4x-s2",
    "qwen4",
    "ernie",
    "ernie-gguf",
];

/// `kindcheck [CASE...] [--prompt N] [--steps N] [--ctx N] [--chunk N] [--scratch DIR] [--chain | --sequence]`: the cases (all unless named), then each class's worst against its bound.
/// `--layers A..B[,C..D...]`: the layers A up to B (B not among them), and so each range after a comma, in the release's order (each range past the
/// one before it).
fn layer_range(text: &str) -> Result<Vec<usize>> {
    let bad = || {
        Error(format!(
            "--layers {text}: A..B, the layers A up to B (B not among them), or such ranges in order with commas, as in --layers 0..3 or 7..8,84..88"
        ))
    };
    let mut list: Vec<usize> = Vec::new();
    for part in text.split(',') {
        let r = part.split_once("..").and_then(|(a, b)| Some(a.trim().parse::<usize>().ok()?..b.trim().parse::<usize>().ok()?)).ok_or_else(bad)?;
        if r.start >= r.end || list.last().is_some_and(|&l| r.start <= l) {
            return Err(bad());
        }
        list.extend(r);
    }
    Ok(list)
}

/// A list of layers as `--layers` writes it: its runs, `0..3` or `7..8,84..88`.
fn ranges_text(r: &[usize]) -> String {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &l in r {
        match runs.last_mut() {
            Some((_, end)) if *end == l => *end += 1,
            _ => runs.push((l, l + 1)),
        }
    }
    runs.iter().map(|(a, b)| format!("{a}..{b}")).collect::<Vec<_>>().join(",")
}

/// What `cut_layers` wrote: the release's count of layers, the range's kinds as config.json lists them (empty where it lists none), the tensors
/// written, their bytes, and of those the range's layers' own.
#[derive(Debug, PartialEq)]
pub(crate) struct Cut {
    pub layers: usize,
    pub kinds: Vec<String>,
    pub tensors: usize,
    pub bytes: u64,
    pub layer_bytes: u64,
}

/// config.json's text model cut to the layers of `r`: `num_hidden_layers` where it is said, and each list of a layer each (as long as the `layers` the
/// release has) cut to the range, at the top level and in the text model's own object (`text_config`, `llm_config`); a list of layers by their one-based
/// numbers (`ple_layer_ids`: Qwen4's n-gram embedding's) the range's of them, numbered in the cut; a draft head under `mtp.` none (its count 0). Whether a
/// list was cut.
fn cut_config(v: &mut serde_json::Value, r: &[usize], layers: usize) -> bool {
    let mut listed = false;
    let mut one = |o: &mut serde_json::Map<String, serde_json::Value>| {
        for (k, x) in o.iter_mut() {
            match x {
                serde_json::Value::Number(_) if k == "num_hidden_layers" && x.as_u64() == Some(layers as u64) => *x = r.len().into(),
                serde_json::Value::Array(ids) if k == "ple_layer_ids" => {
                    let had: Vec<u64> = ids.iter().filter_map(serde_json::Value::as_u64).collect();
                    *ids = r.iter().enumerate().filter(|(_, &l)| had.contains(&(l as u64 + 1))).map(|(i, _)| (i + 1).into()).collect();
                }
                // (a draft head kept apart from the text model's tensors (`mtp.`, Qwen4's and the Qwen3.5 layout's) is no layer of the range: the cut has none)
                serde_json::Value::Number(_) if k == "mtp_num_hidden_layers" || k == "num_mtp_layers" => *x = 0.into(),
                serde_json::Value::Array(xs) if xs.len() == layers => {
                    *xs = r.iter().map(|&l| xs[l].clone()).collect();
                    listed = true;
                }
                _ => {}
            }
        }
    };
    if let Some(o) = v.as_object_mut() {
        one(o);
        for k in ["text_config", "llm_config"] {
            if let Some(t) = o.get_mut(k).and_then(serde_json::Value::as_object_mut) {
                one(t);
            }
        }
    }
    listed
}

/// A copy in `out` of the layers `r` of the release in `dir`, as a model of its own (`--layers`): config.json cut to them (`cut_config`), and one
/// safetensors file of the text model's tensors of those layers, numbered from 0, with the text model's tensors that are no layer's (the embedding, the
/// final norm, the head; a tower's are left out), each as the release stores it, byte for byte. Refused in words: a range past the release's layers; a
/// range that does not start at 0 of a config that does not list its layers a layer each (their kinds would be other layers'); a layer of the range
/// with no tensor in the directory.
pub(crate) fn cut_layers(dir: &Path, r: &[usize], out: &Path) -> Result<Cut> {
    use std::io::Write;
    let io = |e: std::io::Error| Error(e.to_string());
    let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error(format!("{}: {e}", dir.join("config.json").display())))?;
    let c = crate::runtime::config::ModelConfig::parse(&text)?;
    let layers = c.layers().ok_or_else(|| Error("config.json: no count of its layers".to_string()))?;
    let said = ranges_text(r);
    if r.last().is_none_or(|&l| l >= layers) {
        return err(format!("--layers {said}: the release has {layers} layers (0 to {})", layers - 1));
    }
    let mut cfg: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error(format!("config.json: {e}")))?;
    let kinds: Vec<String> = c
        .text
        .get("layers_block_type")
        .and_then(|v| v.as_array())
        .map_or(Vec::new(), |a| r.iter().map(|&l| a[l].as_str().unwrap_or("?").to_string()).collect());
    // (a list that is not the release's first layers needs the config to say each layer's kind by itself)
    let first = r.iter().enumerate().all(|(i, &l)| i == l);
    if !cut_config(&mut cfg, r, layers) && !first {
        return err(format!(
            "--layers {said}: config.json does not list its {layers} layers one by one, so layers that are not its first would not be the release's (their kinds follow from their numbers): --layers 0..{}",
            r.len()
        ));
    }
    // (the text model's tensors: those under the first part of its embedding's name, and a head at the top)
    let d = crate::runtime::describe::describe(&cfg)?;
    let top = d.embed.split_once('.').map_or(String::new(), |(a, _)| format!("{a}."));
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(io)?;
    let mut keep: Vec<(String, &glyd_gpu::safetensors::File, &glyd_gpu::safetensors::TensorInfo)> = Vec::new();
    let (mut seen, mut layer_bytes) = (vec![false; r.len()], 0u64);
    for f in &ck.files {
        for (name, t) in &f.tensors {
            if !(name.starts_with(&top) || name == "lm_head.weight") {
                continue;
            }
            match crate::sizes::layer_of(name) {
                Some(l) if r.contains(&l) => {
                    let at = r.iter().position(|&x| x == l).unwrap_or(0);
                    (seen[at], layer_bytes) = (true, layer_bytes + t.bytes);
                    keep.push((name.replacen(&format!("layers.{l}."), &format!("layers.{at}."), 1), f, t));
                }
                Some(_) => {}
                None => keep.push((name.clone(), f, t)),
            }
        }
    }
    if let Some(l) = seen.iter().position(|s| !s) {
        return err(format!("{}: no tensor of layer {} ({top}...layers.{}.)", dir.display(), r[l], r[l]));
    }
    keep.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut header, mut at) = (String::from("{"), 0u64);
    for (i, (name, _, t)) in keep.iter().enumerate() {
        header += &format!(
            "{}{}:{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{at},{}]}}",
            if i == 0 { "" } else { "," },
            serde_json::Value::from(name.as_str()),
            t.dtype,
            t.shape,
            at + t.bytes
        );
        at += t.bytes;
    }
    header += "}";
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    std::fs::create_dir_all(out).map_err(io)?;
    std::fs::write(out.join("config.json"), serde_json::to_string_pretty(&cfg).map_err(|e| Error(e.to_string()))?).map_err(io)?;
    let mut w = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(out.join("model.safetensors")).map_err(io)?);
    w.write_all(&(header.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(header.as_bytes()).map_err(io)?;
    for (_, f, t) in &keep {
        w.write_all(&f.read(t).map_err(io)?).map_err(io)?;
    }
    w.flush().map_err(io)?;
    Ok(Cut { layers, kinds, tensors: keep.len(), bytes: at, layer_bytes })
}

/// An out-of-memory of a case's load in words: what was being loaded and what the driver said (with the bytes asked and free: `device`'s), and the
/// way to check a release that does not fit the GPU whole.
fn memory_words(id: &str, dir: &Path, range: Option<&[usize]>, said: &str) -> String {
    let stored = crate::sizes::Table::from_dir(dir).map_or(String::new(), |t| format!(", {:.1} GiB as stored", t.total_bytes() as f64 / (1u64 << 30) as f64));
    match range {
        Some(r) => format!(
            "the GPU ran out of memory loading layers {} of {} at the lossless level ({said}). The check loads the range's layers whole, their experts too: a shorter range, or a GPU with more memory free (nvidia-smi lists what uses it)",
            ranges_text(r),
            dir.display()
        ),
        None => format!(
            "the GPU ran out of memory loading {} whole at the lossless level for the case {id} ({said}). kindcheck loads every layer of the model on the GPU{stored}: for a release that does not fit, check a range of its layers at a time: --dir MODEL --layers A..B",
            dir.display()
        ),
    }
}

pub fn run(a: &crate::args::Args) -> Result<()> {
    // (`--lora`: LoRA adapters' kernels and adapted models held to their references, src/loracheck.rs)
    if a.flag("lora").is_some() {
        return crate::loracheck::run(a);
    }
    let want: Vec<&str> = a.pos.iter().skip(1).map(String::as_str).collect();
    if let Some(w) = want.iter().find(|w| !CASES.contains(w)) {
        return err(format!("no case {w}: {}", CASES.join(", ")));
    }
    let ids: Vec<&'static str> = CASES.iter().copied().filter(|c| want.is_empty() || want.contains(c)).collect();
    let (mut prompt, steps) = (a.num("prompt", 48usize)?, a.num("steps", 4usize)?);
    // (--sequence --tokens T,T,...: the sequence's own tokens, the prompt the ones before the last `steps` (a sequence `usercheck --ref` served: its prompt, then the
    // tokens the engine chose); --dir DIR: the model in DIR for the one case asked)
    let given: Option<Vec<u32>> = a
        .flag("tokens")
        .map(|t| t.split(',').map(|x| x.trim().parse::<u32>().map_err(|_| Error(format!("--tokens {x}: a token")))).collect::<Result<Vec<u32>>>())
        .transpose()?;
    if let Some(t) = &given {
        if !a.has("sequence") || t.len() <= steps {
            return err(format!("--tokens: with --sequence, more than --steps ({steps}) of them"));
        }
        prompt = t.len() - steps;
    }
    // (--ctx N and --chunk N: the cache's positions and a pass's rows, in place of 256 (1,024 with --chain) and 64: the prompt is one pass, so a prompt
    // an attention reads remote blocks of, past its local window, takes a chunk of its length)
    let size = |k: &str| a.flag(k).map(|_| a.num(k, 0usize)).transpose();
    let sizes = (size("ctx")?, size("chunk")?);
    if a.flag("dir").is_some() && want.len() != 1 {
        return err("--dir: the model of the one case asked".to_string());
    }
    let range = a.flag("layers").map(layer_range).transpose()?;
    if range.is_some() && a.flag("dir").is_none() {
        return err("--layers A..B: with --dir MODEL, the release whose layers they are".to_string());
    }
    let how = match (a.has("chain"), a.has("sequence")) {
        (true, true) => return err("--chain or --sequence, not both".to_string()),
        (true, false) => Passes::Chain,
        (false, true) => Passes::Sequence,
        (false, false) => Passes::Random,
    };
    // (GLYD_KINDCHECK_SIM=1 keeps the release's simulated quantizations on: each body then measures how far they take the executor from the kinds' f32
    // reference, which has none)
    if std::env::var_os("GLYD_KINDCHECK_SIM").is_none() {
        std::env::set_var("GLYD_V4_SIM", "0");
    }
    let (scratch, own) = match a.flag("scratch") {
        Some(s) => (PathBuf::from(s), false),
        None => (std::env::temp_dir().join(format!("glyd-kindcheck-{}", std::process::id())), true),
    };
    let mut all: Vec<Line> = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    for id in ids {
        let dir = a.flag("dir").map_or(scratch.join(id), PathBuf::from);
        // (--layers: the cut copy of the release, checked in its place and deleted after)
        let cut = match &range {
            Some(r) => {
                let out = scratch.join(format!("{id}-layers-{}", ranges_text(r).replace("..", "-").replace(',', "_")));
                let _ = std::fs::remove_dir_all(&out);
                let c = cut_layers(&dir, r, &out)?;
                println!(
                    "{id}: layers {} of {}'s {} ({}), {} tensors, {:.2} GiB as stored ({:.2} GiB of them the range's own), in {}",
                    ranges_text(r),
                    dir.display(),
                    c.layers,
                    c.kinds.join(" "),
                    c.tensors,
                    c.bytes as f64 / (1u64 << 30) as f64,
                    c.layer_bytes as f64 / (1u64 << 30) as f64,
                    out.display()
                );
                Some(out)
            }
            None => None,
        };
        let r = case(id, cut.as_deref().unwrap_or(&dir), prompt, steps, how, given.as_deref(), sizes);
        if let Some(out) = &cut {
            let _ = std::fs::remove_dir_all(out);
        }
        match r {
            Ok(l) => all.extend(l),
            Err(e) => {
                // (out of memory: said with what was being loaded, and the way to check a release that does not fit)
                let msg = if e.out_of_memory() {
                    memory_words(id, &dir, range.as_deref(), &e.msg)
                } else if range.is_some() && e.msg.contains("describe different models") {
                    // (a cut with none of a kind the family's loader lays the model out for: a Nemotron-H's with no attention layer)
                    format!("{} (the layers given are not a model this family's loader takes by themselves: it lays out a kind of layer they have none of, as a Nemotron-H's attention. Add a layer of that kind to the list, as in --layers 7..8,84..88)", e.msg)
                } else {
                    e.msg
                };
                println!("FAIL {id}: {msg}");
                failed.push(format!("{id}: {msg}"));
            }
        }
    }
    if own {
        let _ = std::fs::remove_dir_all(&scratch);
    }
    println!("\nthe worst of each kind (the largest difference over the reference's largest magnitude):");
    let mut classes: Vec<Class> = all.iter().map(|x| x.class).collect();
    classes.sort();
    classes.dedup();
    for c in classes {
        let of: Vec<&Line> = all.iter().filter(|x| x.class == c).collect();
        let worst = of.iter().fold(0f32, |m, x| m.max(x.prompt).max(x.steps));
        let near: usize = of.iter().map(|x| x.near.len()).sum();
        let mut cases: Vec<&str> = of.iter().map(|x| x.case).collect();
        cases.dedup();
        let near = if near > 0 { format!(" ({near} rows past the bound near a tie, not compared)") } else { String::new() };
        println!("  {:12} {worst:.2e} (bound {:.0e}) over {} comparisons{near}: {}", format!("{c:?}"), bound(c), of.len(), cases.join(", "));
    }
    failed.extend(all.iter().filter(|x| !x.ok(crate::vendor::amd())).map(|x| format!("{} {} {}", x.case, x.at, x.kind)));
    if !failed.is_empty() {
        return err(format!("kindcheck: {} not within bounds: {}", failed.len(), failed.join("; ")));
    }
    println!("kindcheck: PASS");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// kindcheck's reading of the reference on the depth mix, on the host: every layer of AliceAI's small model given a residual of its own as a GPU's
    /// run gives it (the groups closed before the layer drawn as sources, the row's state its partial sum), each block's input made as `pre` makes it
    /// (`depth_input`), its body run on the reference, its output added as `post` adds it, and the final mix after the last. The first layer's attention
    /// has no `mix_norm` and no `mix_proj` (it reads the embedding): its input is the row's state as it is, and no other block lacks them. A GPU's
    /// kindcheck asked every block for both by role once, and stopped at the case with "no weight for role mix_norm" before any layer.
    /// `--layers A..B` cuts a release to a range of its layers (`cut_layers`): on the random puzzle model (six layers "ME*EME", the three layers of
    /// experts of 16, 24 and 12 experts of their own widths), the layers 2..5 are a model of three layers "*EM" whose config lists those layers'
    /// own kinds and dicts and counts no more, whose tensors are the release's of those layers, byte for byte, numbered from 0, with the embedding, the
    /// final norm and the head; the description of the cut is the release's blocks of those layers. A range past the model, an empty one and a word
    /// that is no range are refused in words; a config that does not list its layers takes a range from 0 only.
    #[test]
    fn a_range_of_a_releases_layers_is_cut_as_a_model_of_its_own() {
        let root = std::env::temp_dir().join(format!("glyd-kindcheck-cut-{}", std::process::id()));
        let (model, out) = (root.join("puzzle"), root.join("cut"));
        crate::kcheck_nh::random_puzzle(&model).unwrap();
        assert_eq!(
            (layer_range("2..5").unwrap(), layer_range(" 0 .. 1 ").unwrap(), layer_range("2..3,4..6").unwrap()),
            (vec![2, 3, 4], vec![0], vec![2, 4, 5])
        );
        assert_eq!(
            (ranges_text(&[2, 3, 4]), ranges_text(&[2, 4, 5]), ranges_text(&[7, 84, 85, 86, 87])),
            ("2..5".to_string(), "2..3,4..6".to_string(), "7..8,84..88".to_string())
        );
        for bad in ["3", "5..2", "2..2", "a..b", "1..=2", "4..6,2..3", "2..4,3..5", "2..3,"] {
            assert!(layer_range(bad).unwrap_err().msg.contains("A..B, the layers A up to B"), "{bad}");
        }
        let cut = cut_layers(&model, &[2, 3, 4], &out).unwrap();
        assert_eq!((cut.layers, cut.kinds.join(" ")), (6, "attention moe mamba".to_string()));
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join("config.json")).unwrap()).unwrap();
        let llm = &cfg["llm_config"];
        assert_eq!(llm["layers_block_type"], serde_json::json!(["attention", "moe", "mamba"]));
        assert_eq!((llm["block_configs"].as_array().unwrap().len(), llm["block_configs"][1]["n_routed_experts"].as_u64()), (3, Some(24)));
        assert_eq!(crate::runtime::config::ModelConfig::parse(&cfg.to_string()).unwrap().layers(), Some(3));
        let (was, now) = (glyd_gpu::safetensors::Checkpoint::open(&model).unwrap(), glyd_gpu::safetensors::Checkpoint::open(&out).unwrap());
        let (mut of_layers, mut others) = (0, 0);
        for name in now.names() {
            let source = match crate::sizes::layer_of(name) {
                Some(l) => {
                    of_layers += 1;
                    name.replacen(&format!("layers.{l}."), &format!("layers.{}.", l + 2), 1)
                }
                None => {
                    others += 1;
                    name.to_string()
                }
            };
            assert_eq!(now.read(name).unwrap(), was.read(&source).unwrap(), "{name} is the release's {source}");
            assert_eq!(now.get(name).map(|x| (&x.1.dtype, &x.1.shape)), was.get(&source).map(|x| (&x.1.dtype, &x.1.shape)), "{name}");
        }
        let in_range = was.names().filter(|n| crate::sizes::layer_of(n).is_some_and(|l| (2..5).contains(&l))).count();
        assert_eq!((of_layers, cut.tensors), (in_range, of_layers + others));
        assert!(others >= 3 && cut.layer_bytes < cut.bytes, "the embedding, the final norm and the head: {others}");
        // (the cut describes as the release's blocks of those layers)
        let whole: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(model.join("config.json")).unwrap()).unwrap();
        let (dw, dc) = (crate::runtime::describe::describe(&whole).unwrap(), crate::runtime::describe::describe(&cfg).unwrap());
        assert_eq!(format!("{:?}", &dw.desc.blocks[2..5]), format!("{:?}", dc.desc.blocks));
        assert!(cut_layers(&model, &[4, 5, 6], &root.join("past")).unwrap_err().msg.contains("the release has 6 layers (0 to 5)"));
        // (a config that counts its layers and does not list them: from 0 only)
        let counted = root.join("counted");
        std::fs::create_dir_all(&counted).unwrap();
        std::fs::write(
            counted.join("config.json"),
            r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 4}"#,
        )
        .unwrap();
        let e = cut_layers(&counted, &[1, 2], &root.join("no")).unwrap_err().msg;
        assert!(e.contains("does not list its 4 layers one by one") && e.contains("--layers 0..2"), "{e}");
        let said = memory_words("nemotron-puzzle", &model, None, "cuMemAlloc of 5120 MiB (311 MiB of the GPU's 16376 MiB free): out of memory (2)");
        assert!(said.contains("whole at the lossless level") && said.contains("--dir MODEL --layers A..B") && said.contains("GiB as stored"), "{said}");
        assert!(memory_words("nemotron-puzzle", &model, Some(&[0, 1, 2]), "x").contains("loading layers 0..3 of"));
        // (layers that are not one run: the attention layer and the last two, numbered 0, 1 and 2 in the cut)
        let apart = cut_layers(&model, &[2, 4, 5], &root.join("apart")).unwrap();
        assert_eq!(apart.kinds.join(" "), "attention mamba moe");
        let now = glyd_gpu::safetensors::Checkpoint::open(&root.join("apart")).unwrap();
        let moved = |from: usize, to: usize| {
            let names: Vec<&str> = was.names().filter(|n| crate::sizes::layer_of(n) == Some(from)).collect();
            assert!(!names.is_empty());
            for n in names {
                assert_eq!(now.read(&n.replacen(&format!("layers.{from}."), &format!("layers.{to}."), 1)).unwrap(), was.read(n).unwrap(), "{n}");
            }
        };
        moved(2, 0);
        moved(4, 1);
        moved(5, 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A list of layers by their one-based numbers (Qwen4's `ple_layer_ids`) is cut to the range's of them, numbered in the cut: the n-gram embedding's layer
    /// where the range holds it, none where it does not; the draft head kept under `mtp.` none.
    #[test]
    fn a_cut_keeps_the_ngram_layer_where_the_range_holds_it() {
        let cfg = serde_json::json!({"text_config": {"num_hidden_layers": 8, "ple_layer_ids": [2], "mtp_num_hidden_layers": 1, "layer_types": ["a", "b", "c", "d", "e", "f", "g", "h"]}});
        let cut = |r: &[usize]| {
            let mut v = cfg.clone();
            assert!(super::cut_config(&mut v, r, 8));
            assert_eq!(v["text_config"]["mtp_num_hidden_layers"], 0, "the draft head, whose tensors are no layer's, left out");
            (v["text_config"]["ple_layer_ids"].clone(), v["text_config"]["layer_types"].clone())
        };
        assert_eq!(cut(&[0, 1, 2, 3]), (serde_json::json!([2]), serde_json::json!(["a", "b", "c", "d"])));
        assert_eq!(cut(&[2, 3]), (serde_json::json!([]), serde_json::json!(["c", "d"])));
        assert_eq!(cut(&[1, 3]), (serde_json::json!([1]), serde_json::json!(["b", "d"])));
    }

    #[test]
    fn a_depth_mix_block_with_no_mix_reads_the_rows_state() {
        let dir = std::env::temp_dir().join(format!("glyd-kindcheck-alice-mix-{}", std::process::id()));
        crate::logits::alice_random(&dir).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let mut m = RefModel::load(&kinds, &described_source(&ck, &kinds)).unwrap();
        let d = m.desc.hidden;
        let bare: Vec<usize> = (0..m.layers.len()).filter(|&b| m.layers[b].p.opt("mix_norm").is_none() || m.layers[b].p.opt("mix_proj").is_none()).collect();
        assert_eq!(bare, [0], "the first attention alone has no mix");
        let mut rng = Rng(0x2026_1201_0000_0a1c);
        for l in 0..m.layers.len() / 2 {
            let first = 2 * l;
            let nb = m.layers[..first].iter().filter(|b| matches!(b.block.residual, Residual::DepthMix(dm) if dm.starts)).count();
            let x = rng.v(d);
            let mut dp = Depth { sources: (0..nb).map(|_| rng.v(d)).collect(), partial: Some(x.clone()) };
            for b in first..first + 2 {
                let Residual::DepthMix(dm) = m.layers[b].block.residual else { panic!("block {b}: not on the depth mix") };
                let input = depth_input(&m.layers[b], b, dm, &mut dp).unwrap_or_else(|e| panic!("{}", e.msg));
                assert_eq!(input.len(), d, "block {b}");
                if b == 0 {
                    assert_eq!(input, x, "the first attention's input is the row's state");
                } else {
                    assert_ne!(input, x, "block {b}: a mix");
                }
                let blk = &mut m.layers[b];
                let h = blk.norm_in(&input);
                let o = blk.body_with(None, 0, 0, 5, &h).unwrap_or_else(|e| panic!("block {b}: {}", e.msg));
                dp.add(&blk.norm_out(o));
            }
            let y = m.final_h_with(&x, Some(&dp), &[]).unwrap_or_else(|e| panic!("layer {l}: {}", e.msg));
            assert!(y.len() == d && y.iter().all(|v| v.is_finite()), "layer {l}: the final mix");
        }
        // (a block with no mix after a group closed is refused by name, not by role)
        let mut closed = Depth { sources: vec![rng.v(d)], partial: Some(rng.v(d)) };
        let e = depth_input(&m.layers[0], 0, crate::runtime::kinds::DepthMixP::kimi(true), &mut closed).unwrap_err().msg;
        assert_eq!(e, "block 0: a depth mix with no norm weight or projection, after a group of layers closed");
        let _ = std::fs::remove_dir_all(&dir);
        // (the release's description, by its recorded header: the same roles, its first attention alone with no mix)
        let h: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/AliceAI-Foundation-80B-A3B-Base.json"))
                .unwrap(),
        )
        .unwrap();
        let rel = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
        let has = |b: usize, r: &str| rel.blocks[b].iter().any(|(x, _)| x == r);
        let bare: Vec<usize> = (0..rel.blocks.len()).filter(|&b| !has(b, "mix_norm") || !has(b, "mix_proj")).collect();
        assert_eq!((rel.blocks.len(), bare), (96, vec![0]));
    }

    /// Inkling 2's small model as kindcheck judges it, without a GPU: each block's input made from a row's residual and sources by the normed depth mix
    /// (`depth_input`), normed, laid out over two rows as the engine's slots hold it (`Dyn::kc_input`: a full layer's attention three inputs side by side),
    /// and each row's slice (`row_input`) through the reference's body. A GPU's kindcheck once read a full layer's row at the hidden width and refused the case
    /// ("keys and values of inputs of their own from 256 values") before judging a layer. And every lowered attention's kernel arguments (`AttnOp::args`): a
    /// sink a row at its column of the projection's rows, the rows `stride` apart.
    #[test]
    fn inkling2s_blocks_take_their_inputs_as_kindcheck_lays_them_out() {
        let dir = std::env::temp_dir().join(format!("glyd-kindcheck-inkling2-{}", std::process::id()));
        crate::logits::inkling2_random(&dir).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let mut m = RefModel::load(&kinds, &described_source(&ck, &kinds)).unwrap();
        let d = m.desc.hidden;
        let mut rng = Rng(0x2026_1201_0000_2553);
        let mut wide = Vec::new();
        for l in 0..m.layers.len() / 2 {
            let first = 2 * l;
            let nb = m.layers[..first].iter().filter(|b| matches!(b.block.residual, Residual::DepthMix(dm) if dm.starts)).count();
            let mut rows: Vec<Depth> = (0..2).map(|_| Depth { sources: (0..nb).map(|_| rng.v(d)).collect(), partial: Some(rng.v(d)) }).collect();
            for b in first..first + 2 {
                let Residual::DepthMix(dm) = m.layers[b].block.residual else { panic!("block {b}: not on the depth mix") };
                let h: Vec<f32> = rows
                    .iter_mut()
                    .flat_map(|dp| {
                        let input = depth_input(&m.layers[b], b, dm, dp).unwrap_or_else(|e| panic!("block {b}: {}", e.msg));
                        m.layers[b].norm_in(&input)
                    })
                    .collect();
                let w = if three_inputs(&m, b) { 3 * d } else { d };
                assert_eq!(h.len(), 2 * w, "block {b}");
                if w > d {
                    wide.push(b);
                }
                for (t, dp) in rows.iter_mut().enumerate() {
                    let row = row_input(&m, b, &h, t, d);
                    assert_eq!(row, &h[t * w..(t + 1) * w], "block {b} row {t}");
                    let o = m.body(b, 0, t as u32, 5, row).unwrap_or_else(|e| panic!("block {b} row {t}: {}", e.msg));
                    dp.add(&m.layers[b].norm_out(o));
                }
            }
        }
        assert_eq!(wide, [2, 6], "the full layers' attentions read three inputs");
        let low = super::super::split::lowered_of(&crate::runtime::config::ModelConfig::from_value(&cfg).unwrap(), 4096).unwrap();
        for (l, ops) in low.layers.iter().enumerate() {
            let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap_or_else(|| panic!("layer {l}: no attention"));
            let x = a.args(2, 1e-6);
            assert_eq!((x.sink_rs, x.stride as usize, a.sink_col.map(|c| c + a.nq)), (a.stride as i64, a.stride, Some(a.stride)), "layer {l}");
            assert!(x.drel > 0 && x.v_norm == 1 && x.norm == 0, "layer {l}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A layer's residual operations before its first body make that body's input from the residual as it stands, the model's first layer's too: kindcheck
    /// gives a layer a residual of its own and runs those operations alone (`pass`), so an input the description's first operation made of the embedding
    /// would be judged stale. A.X-K2's small model, whose every layer's first norm is gated: each layer's first run stepped on the host as the kernels
    /// do it (the RMS norm, the normed value rounded before its weight; the gate's low rank [rank, hidden] rounded, its SiLU rounded, its values [hidden,
    /// rank] rounded, the sigmoid fp32, one rounding), from a residual drawn anew with H holding another row's, against the reference's input of the block.
    /// The first layer's norm was the description's first operation once, and its gate alone the layer's run: a GPU's kindcheck then gated the embedding's
    /// input twice and compared it with another residual's (1.2 apart).
    #[test]
    fn a_layers_first_run_makes_its_input_from_the_residual() {
        use super::super::NormW;
        let dir = std::env::temp_dir().join(format!("glyd-kindcheck-first-run-{}", std::process::id()));
        crate::logits::axk2_random(&dir).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap();
        let d = super::super::lower::latent_moe(&kinds, vec![2], 64, &super::super::Stage::whole(4)).unwrap_or_else(|e| panic!("{}", e.msg));
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let src = described_source(&ck, &kinds);
        let m = RefModel::load(&kinds, &src).unwrap();
        let small = |k: usize| src(&d.small[k]).unwrap_or_else(|| panic!("small tensor {k}: {}", d.small[k]));
        let h = d.hidden;
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let step = |slots: &mut Vec<Vec<f32>>, op: &Op| match *op {
            Op::Nop => {}
            Op::Add { x } => {
                let sum: Vec<f32> = slots[Slot::X as usize].iter().zip(&slots[x as usize]).map(|(a, b)| bf16(a + b)).collect();
                slots[Slot::X as usize] = sum;
            }
            Op::RmsNorm { x, w, y, weight: NormW::Rounded, eps } => {
                let (v, (shape, w)) = (slots[x as usize].clone(), small(w));
                assert_eq!(shape, [h]);
                let r = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / h as f32 + eps).sqrt();
                slots[y as usize] = v.iter().zip(&w).map(|(a, w)| bf16(w * bf16(a * r))).collect();
            }
            Op::NormGate { x, down, up, rank } => {
                let ((ds, dn), (us, upm)) = (small(down), small(up));
                assert_eq!((ds, us), (vec![rank, h], vec![h, rank]), "the low rank's product first, [rank, hidden], then the gate's, [hidden, rank]");
                let v = slots[x as usize].clone();
                let t: Vec<f32> = dn.chunks(h).map(|row| bf16(row.iter().zip(&v).map(|(a, b)| a * b).sum())).map(|a| bf16(a * sig(a))).collect();
                let u: Vec<f32> = upm.chunks(rank).map(|row| bf16(row.iter().zip(&t).map(|(a, b)| a * b).sum())).collect();
                slots[x as usize] = v.iter().zip(&u).map(|(a, g)| bf16(a * sig(*g))).collect();
            }
            ref o => panic!("a residual operation this reading does not run: {o:?}"),
        };
        let mut rng = Rng(0x2026_1130_0000_0a11);
        let mut slots: Vec<Vec<f32>> = vec![Vec::new(); 64];
        // (the embedding's pass first, as kindcheck runs it: the description's first operation on one residual, which leaves what it leaves in H)
        slots[Slot::X as usize] = rng.v(h);
        slots[Slot::H as usize] = rng.v(h);
        step(&mut slots, &d.first);
        for (l, ops) in d.layers.iter().enumerate() {
            let (run, r) = runs(ops).into_iter().next().unwrap();
            assert_eq!(run, Run::Residual, "layer {l}: its first run is the residual's");
            assert!(ops[r.clone()].iter().any(|o| matches!(o, Op::RmsNorm { x: Slot::X, y: Slot::H, .. })), "layer {l}: the run norms the residual into H");
            // (a residual of the layer's own, the block before's output nothing, H as the pass before left it)
            let x = rng.v(h);
            (slots[Slot::X as usize], slots[Slot::D as usize]) = (x.clone(), vec![0.0; h]);
            ops[r].iter().for_each(|op| step(&mut slots, op));
            let blk = &m.layers[2 * l];
            let want = blk.norm_in(&blk.pre(&x).unwrap().0);
            let got = rel(&slots[Slot::H as usize], &want);
            assert!(got < 2e-2, "layer {l}: its body's input {got:.2e} from the reference's");
            // (and the gate is in it: the norm alone is another input)
            let plain = crate::runtime::reference::norm::norm(&blk.block.norm_in, &x, blk.p.opt("norm_in"), None);
            assert!(rel(&plain, &want) > 0.1, "layer {l}: the gate moves the input");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Muse Glimmer's residual, run by a plain reading of its lowering's residual operations on the host (the first operation, `Op::RmsNorm`, `Op::NormAdd`,
    /// and the head's add and final norm, each in f32), is its description's residual rule on the CPU reference, given the same body outputs at random:
    /// every body's input H, and the head's final norm. After the last layer's operations the residual has not had the last block's output added: that
    /// output is in the slot the head adds (`head_adds`), normed by the block's norm after it, and the residual plus the slot is the reference's. kindcheck
    /// judged the residual there with the add made (1.19 apart on an RTX 4080 SUPER, the head's final norm and the logits within their bounds); it judges
    /// the slot and the residual before the add. A description whose layers add every output (Domyn Edge's sandwich, `Op::AddNorm`) has none for the head.
    #[test]
    fn the_last_output_the_head_adds_is_judged_where_it_is() {
        use super::super::{NormW, SmallForm};
        let dir = std::env::temp_dir().join(format!("glyd-kindcheck-head-adds-{}", std::process::id()));
        crate::logits::muse_glimmer_random(&dir).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap();
        let d = super::super::lower::dense(&kinds, vec![2], 64).unwrap_or_else(|e| panic!("{}", e.msg));
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let src = described_source(&ck, &kinds);
        let m = RefModel::load(&kinds, &src).unwrap();
        let small: Vec<Vec<f32>> = (0..d.small.len())
            .map(|k| match d.forms.iter().find(|f| f.0 == k) {
                Some((_, SmallForm::Ones(w))) => vec![1.0; *w],
                Some(f) => panic!("a small tensor of {f:?}"),
                None => src(&d.small[k]).unwrap().1,
            })
            .collect();
        let embed = m.embed_row(7);
        std::fs::remove_dir_all(&dir).ok();
        let h = d.hidden;
        let norm = |x: &[f32], w: &[f32], plus1: bool, eps: f32| -> Vec<f32> {
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
            x.iter().zip(w).map(|(v, w)| v * r * if plus1 { 1.0 + w } else { *w }).collect()
        };
        // (each slot's one row, by its number)
        let mut slots: Vec<Vec<f32>> = vec![Vec::new(); 64];
        let residual_op = |slots: &mut Vec<Vec<f32>>, op: &Op| match *op {
            Op::RmsNorm { x, w, y, weight, eps } => {
                slots[y as usize] = norm(&slots[x as usize], &small[w], weight == NormW::PlusOne, eps);
            }
            Op::NormAdd { y, w, plus1 } => {
                let sum: Vec<f32> = slots[Slot::X as usize].iter().zip(&slots[y as usize]).map(|(a, b)| a + b).collect();
                slots[Slot::H as usize] = norm(&sum, &small[w], plus1, d.eps);
                slots[Slot::X as usize] = sum;
            }
            ref o => panic!("a residual operation this reading does not run: {o:?}"),
        };
        // (the reference's embedding row, normed as the description says; the GPU's first operation does the same)
        let mut x_ref = crate::runtime::reference::norm::norm(&m.desc.embed.norm.unwrap(), &embed, None, None);
        slots[Slot::X as usize] = embed;
        residual_op(&mut slots, &d.first);
        let mut rng = Rng(0x2026_1129_0000_0717);
        let mut b = 0;
        for (l, ops) in d.layers.iter().enumerate() {
            assert_eq!(head_adds(&d, l), (l + 1 == d.layers.len()).then_some(Slot::D), "layer {l}");
            for (run, r) in runs(ops) {
                if run == Run::Residual {
                    ops[r].iter().for_each(|op| residual_op(&mut slots, op));
                    continue;
                }
                // (a body: its input against the reference's, then its output at random into its slot and the reference's rule)
                let blk = &m.layers[b];
                let want = blk.norm_in(&blk.pre(&x_ref).unwrap().0);
                assert!(rel(&slots[Slot::H as usize], &want) < 1e-5, "B{b}'s input: {:.2e}", rel(&slots[Slot::H as usize], &want));
                let o: Vec<f32> = rng.v(h);
                slots[out_slot(&ops[r.end - 1]).unwrap() as usize] = o.clone();
                blk.post(&mut x_ref, &blk.norm_out(o), None).unwrap();
                b += 1;
            }
        }
        // (after the last layer: the residual before the last output, which the slot the head adds holds; what kindcheck judged, the residual with it, is not)
        let y = head_adds(&d, d.layers.len() - 1).unwrap();
        let (x, last) = (&slots[Slot::X as usize], &slots[y as usize]);
        let added: Vec<f32> = x.iter().zip(last).map(|(a, b)| a + b).collect();
        assert!(rel(x, &x_ref) > 0.1 && rel(&added, &x_ref) < 1e-5, "{:.2e} {:.2e}", rel(x, &x_ref), rel(&added, &x_ref));
        // (the head: the add, then the final norm by its own weight, against the reference's final norm)
        let (fw, fy, plus1) = d.final_norm.unwrap();
        let sum: Vec<f32> = slots[Slot::X as usize].iter().zip(&slots[fy as usize]).map(|(a, b)| a + b).collect();
        let want = m.final_h_with(&x_ref, None, &[]).unwrap();
        assert!(rel(&norm(&sum, &small[fw], plus1, d.eps), &want) < 1e-5);
        // (Domyn Edge's sandwich adds every output in the layers: nothing is the head's)
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/domynedge_tiny_manifest.json")).unwrap()).unwrap();
        let domyn = crate::runtime::describe::describe(&serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap()).unwrap();
        let dd = super::super::lower::dense(&domyn, vec![2], 64).unwrap();
        assert_eq!(head_adds(&dd, dd.layers.len() - 1), None);
    }

    /// A value of the reference that is not a number fails the comparison, as one of the GPU's does: `f32::max` drops a NaN difference, which read as 0.
    #[test]
    fn a_reference_that_is_not_a_number_is_not_within() {
        assert_eq!(rel(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert_eq!(rel(&[1.0, 2.5], &[1.0, 2.0]), 0.25);
        assert_eq!(rel(&[1.0, f32::NAN], &[1.0, 2.0]), f32::INFINITY);
        assert_eq!(rel(&[1.0, 2.0], &[1.0, f32::NAN]), f32::INFINITY);
        assert_eq!(rel(&[1.0, 2.0], &[f32::INFINITY, 2.0]), f32::INFINITY);
        assert_eq!(rel(&[1.0], &[1.0, 2.0]), f32::INFINITY);
    }

    /// A body may leave few rows out as near a tie: the runs on record left out 1 of 52, and one whose rows were all left out fails though its worst reads 0.
    #[test]
    fn a_body_that_leaves_most_rows_out_fails() {
        let line = |near: usize, rows: usize| Line {
            case: "t",
            at: "L0 B0".into(),
            kind: "latent attention".into(),
            class: Class::Latent,
            prompt: 0.0,
            steps: 0.0,
            near: vec!["position 0".to_string(); near],
            rows,
            apart: Vec::new(),
        };
        assert!([0, 1, 3].iter().all(|&n| line(n, 52).ok(false)));
        assert!(!line(4, 52).ok(false) && !line(52, 52).ok(false));
        // (an AMD GPU's few are more)
        assert!(line(4, 52).ok(true) && line(6, 52).ok(true) && !line(7, 52).ok(true) && !line(52, 52).ok(true));
        assert!([false, true].iter().all(|&amd| line(1, 5).ok(amd) && !line(2, 5).ok(amd)));
        // (and a bound still fails with nothing left out, as an indexer's choice apart does within it)
        let mut past = line(0, 52);
        past.steps = 2.5e-2;
        assert!(!past.ok(false) && !past.ok(true));
        let mut apart = line(0, 52);
        apart.apart.push("position 3".to_string());
        assert!(!apart.ok(false) && !apart.ok(true));
    }

    /// Qwen3.8-Flash-Next's tiny model: the n-gram embedding's three operations before the second layer's mixer are a run of their own (its add ends it), so
    /// that layer has three blocks and every other two, and the layers' blocks are the description's, in its order.
    #[test]
    fn an_n_gram_embedding_is_a_block_of_its_own() {
        let m: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen4x_tiny_manifest.json")).unwrap();
        let c: serde_json::Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
        let d = crate::runtime::describe::describe(&c).unwrap();
        let x = super::super::lower::qwen4x(&d, vec![2000], 1100).unwrap();
        let kinds = |l: usize| runs(&x.layers[l]).into_iter().map(|(k, r)| (k, r.len())).collect::<Vec<_>>();
        let gated = [(Run::Residual, 1), (Run::Body, 6), (Run::Residual, 2), (Run::Body, 1), (Run::Residual, 1)];
        assert_eq!(kinds(0), gated);
        assert_eq!(kinds(1)[0], (Run::Ngram, 3));
        assert_eq!(kinds(1)[1..], gated);
        let starts = block_starts(&x.layers);
        assert_eq!(starts.len(), x.layers.len() + 1);
        assert_eq!(starts[x.layers.len()], d.desc.blocks.len());
        assert_eq!(&starts[..3], &[0, 2, 5]);
        for (l, b) in starts.windows(2).enumerate() {
            let at = &d.desc.blocks[b[0]..b[1]];
            assert_eq!(matches!(at[0].body, crate::runtime::kinds::Body::Ngram(_)), l == 1, "layer {l}");
            assert!(matches!(at.last().unwrap().body, crate::runtime::kinds::Body::Ffn(_)), "layer {l}");
        }
    }

    /// Two n-gram embeddings one after the other are two runs, and a run of the residual's operations between bodies stays one.
    #[test]
    fn runs_end_where_their_kind_changes_or_an_n_gram_embedding_adds() {
        use super::super::ngram::{NgramAdd, NgramRows};
        let rows =
            Op::NgramRows(NgramRows { table: 0, hash: [0; 3], hist: 0, per: 1, row: 1, eos: 0, order: 3, map: None, segments: true, norm: None, mean: None });
        let add = Op::NgramAdd(NgramAdd { q: 0, k: 0, conv: None, plus_one: true, eps: 1e-6, normed: None });
        let lin = Op::Linear { w: 0, x: Slot::In, y: Slot::Gu, name: "" };
        let ops = [rows.clone(), lin.clone(), add.clone(), rows, lin.clone(), add, Op::Nop, Op::Nop, lin];
        let got: Vec<(Run, usize)> = runs(&ops).into_iter().map(|(k, r)| (k, r.len())).collect();
        assert_eq!(got, [(Run::Ngram, 3), (Run::Ngram, 3), (Run::Residual, 2), (Run::Body, 1)]);
        assert_eq!(block_starts(&[ops.to_vec()]), [0, 3]);
    }
}
