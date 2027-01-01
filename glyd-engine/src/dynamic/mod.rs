//! The dynamic engine (GLY-326, research/dynamic-engine/DESIGN.md): a model is a description (`ModelDesc`: its matrices, its small tensors, its
//! rotary tables, its key/value rings and its layers as lists of operations), and one executor (`Dyn`) runs any description on the shared kernels.
//! A family adds a description (`gemma4.rs`), not an engine; an operation is added once, when a family needs one no other has.

pub mod adapters;
pub mod alice;
#[cfg(feature = "dev")]
mod apart;
mod aside;
mod at_once;
pub mod attn;
mod behind;
#[cfg(feature = "dev")]
pub(crate) use behind::Plant;
pub mod block;
mod choice;
mod comp;
pub mod deepseek_v4;
mod denoise;
mod draft_model;
mod drawn;
#[cfg(feature = "dev")]
pub(crate) mod early;
pub use draft_model::DraftModel;
pub(crate) use drawn::asked as guesses_drawn;
#[cfg(feature = "dev")]
pub(crate) use drawn::given as guesses_given;
pub mod dense;
pub mod encoder;
pub(crate) mod entry;
pub mod ernie;
pub mod experts;
mod follow;
#[cfg(feature = "dev")]
pub use follow::speed as follow_speed;
#[cfg(feature = "dev")]
pub(crate) use follow::BEHIND_ANYWHERE;
pub(crate) use follow::{follows_in, never_follows};
/// Whether a draft model can follow every sequence of a server's steps, as one with no keys of its own can.
pub(crate) use head::reads_rings as follows_rings;
pub mod fuse;
pub mod gemma4;
pub mod glm;
pub mod head;
mod heads;
pub mod held;
pub mod hunyuan;
pub mod images;
#[cfg(feature = "dev")]
pub mod ways;
#[cfg(feature = "dev")]
pub use images::Turned;
pub mod inkling2;
pub mod kimi;
#[cfg(feature = "dev")]
pub mod kindcheck;
pub(crate) use heads::planned as planned_heads;
pub mod kv12;
mod kvhost;
#[cfg(feature = "dev")]
pub(crate) use kvhost::{copy_back_spoiled, fail_copy_back, spoil_copy_back, Fault};
mod kvpages;
#[cfg(feature = "dev")]
pub use kvpages::check as kvpages_check;
#[cfg(feature = "dev")]
pub(crate) use kvpages::room_of as kv12_room;
#[cfg(feature = "dev")]
pub(crate) use rows::batch_prefill;
pub(crate) use rows::exact;
pub(crate) use rows::exact_held;
#[cfg(any(feature = "dev", target_os = "macos"))]
pub(crate) use rows::exact_refused;
#[cfg(target_os = "macos")]
pub(crate) use rows::exact_way_is;
#[cfg(test)]
pub(crate) use rows::pool_blocks;
pub(crate) use rows::seq_blocks;
pub use rows::set_exact;
pub(crate) use rows::set_media_off;
pub use rows::size_by_free_memory;
#[cfg(all(test, feature = "dev"))]
pub(crate) use rows::Hold;
#[cfg(test)]
pub(crate) use rows::BATCH_PREFILL_ASKED;
pub(crate) use rows::BLOCK_ROWS;
pub(crate) use rows::{
    by_cost_asked, free_sized, guess_rows, layer_rooms, marks_kept, one_sequence_op, stage_holds, takes_every_guess, twelve_bit_rings, unplanned, HeadRoom,
    SeqRoom, StepRoom,
};
pub use rows::{exact_way_taken, media_off_note, ExactWay};
pub(crate) use rows::{longer_pass, ExpertRow};
mod held_rows;
#[cfg(feature = "dev")]
pub(crate) use held_rows::Done as HeldDone;
pub(crate) use held_rows::{of_one as notes_of_one, planned as notes_planned};
mod logit_rows;
pub mod lower;
pub mod lower_comp;
pub mod mla;
pub mod muse;
pub mod nemotron;
pub mod ngpt;
pub mod ngram;
pub mod pages;
mod picked;
mod pieces;
mod places;
#[cfg(feature = "dev")]
pub(crate) mod products;
pub mod prof;
pub mod qwen35;
pub mod qwen4x;
pub mod range;
pub(crate) mod read_rows;
pub mod residual;
mod rows;
mod score;
mod shared;
pub(crate) mod snaps;
pub(crate) mod span;
pub mod split;
mod swap;
pub mod tables;
pub mod tp;
pub mod tp_cache;
mod two;
#[cfg(test)]
mod whole_hopper;
pub mod wide;

use self::choice::{Ask, Way};
use self::logit_rows::LogitRows;
use self::tables::Gather;
use crate::aside::{Aside, Place};
use crate::dense_hopper::Steps;
use crate::dev::{copy_d2d_async, copy_d2h_async, copy_h2d_async, Buf, Dev, Ev, Graph, Pinned};
use crate::dynamic::experts::MoeBlock;
use crate::ffi::{err, Error, Lib, Result, Stream};
use crate::gemma4::rotary;
use crate::gpu_ops::{Gemm, GpuOps};
use crate::kern::KernG4;
use crate::kern::{lists, norm_threads, Kern, Rows};
use crate::kern::{GdnWs, KdaWs, KernMamba2, KernShortConv, ScanParts, SsdWs};
use crate::kern35::{Kern35, Mat};
use crate::launch;
use crate::parts::{Part as ModelPart, Parts};
use crate::runtime::config::ModelConfig;
use crate::runtime::kinds::Rounding;
use crate::sched::Sample;
use crate::weights::{choose_layout, ordered, upload_bytes, Item, Layout, PackBuf};
pub use attn::AttnOp;
use glyd_gpu::safetensors::Checkpoint;
pub use mla::{Cand, IdxKeys, IdxPick, IdxScore, KeyNorm, MlaIn, MlaIndexer, MlaOp, PickTrace};
pub(crate) use places::SHARE as GUESS_SHARE;
pub(crate) use rows::EXACT_ROWS;
use std::path::Path;

/// An activation a pass reads and writes, [rows, width] bf16: the residual, the normed input of the next product, the q/k/v projection, the prepared
/// queries, the attention's output, o's, gate and up, the gated product, down's; a draft model's input and the big model's hidden state it drafts from;
/// a linear-attention layer's projection (q, k, v, z), its b and a, its convolved channels and its core output; the last row's final norm.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    X,
    H,
    Proj,
    Qo,
    Att,
    O,
    Gu,
    M,
    D,
    In,
    Hid,
    Mix,
    Ba,
    Xc,
    Core,
    Hlast,
    /// DeepSeek-V4's: the four residual streams [4 hidden]; H as its products quantize it; the query's low rank normed; the key-value row; a compressor's two products (fp32: twice the width in bf16 words);
    /// the indexer's queries and its weights' product; the grouped low rank's products, a group's rows together
    S,
    Hq,
    Qr,
    Kv,
    Cp,
    Iq,
    Iw,
    Mid,
    /// Kimi-K3's completed blocks of layers (the depth mix's sources but the partial sum, X): a row's blocks side by side
    Blk,
    /// Lagged mHC's (`StreamsP::lagged`) input weights of the last lagged block of each row, which the next one collapses the streams by (fp32 [rows, 4]: 8 bf16
    /// words a row); handed over between stages with the streams
    Lag,
}
const SLOTS: usize = 26;

/// Where an operation reads part of a fused product's rows: its slot, or for one token (`at` given) Mix's row at that column, the product's own output read
/// in place (a prompt's rows copied into the slot first: `Op::Parts`).
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub slot: Slot,
    pub at: Option<usize>,
}

impl View {
    pub const fn slot(slot: Slot) -> View {
        View { slot, at: None }
    }

    pub const fn at(slot: Slot, at: usize) -> View {
        View { slot, at: Some(at) }
    }
}

/// One step of a layer. Matrices, small tensors, rotary tables and rings are indices into the description's lists.
#[derive(Clone, Debug)]
pub enum Op {
    /// x = bf16(x scale) (the embedding's scale), h = bf16(rmsnorm(x) norm).
    EmbedNorm {
        scale: f32,
        norm: usize,
    },
    /// y = x W^T for matrix `w` (any layout: the skinny products for a few rows, the library's otherwise); `name` labels the stage in a profile.
    Linear {
        w: usize,
        x: Slot,
        y: Slot,
        name: &'static str,
    },
    /// y = x W^T for the part's FP8 matrix `w` (the library's lossless FP8 format, an FP8 checkpoint's matrix as released).
    F8Lin {
        w: usize,
        x: Slot,
        y: Slot,
        name: &'static str,
    },
    /// The attention layer kind, every family's (src/dynamic/attn.rs): the preparation of the projection's heads (norms, rotary, the keys and values into
    /// their ring), then the causal attention of the queries over the ring into Att, gated where the kind is.
    Attn(AttnOp),
    /// The sandwich residual: x = bf16(x + bf16(rmsnorm(y) post)) (then bf16(x scalar) where `scalar`), and h = bf16(rmsnorm(x) next).
    AddNorm {
        y: Slot,
        post: usize,
        scalar: Option<usize>,
        next: usize,
    },
    /// m = bf16(bf16(gelu_tanh(gate)) up), gate and up the halves of gu.
    GeluMul {
        inter: usize,
    },
    /// y = bf16(rmsnorm(x) w).
    Norm {
        x: Slot,
        w: usize,
        y: Slot,
    },
    /// A draft model's input, a row each: In = [the big model's raw embedding row (its X) times `scale`, Hid].
    DraftIn {
        scale: f32,
    },
    /// A draft head's input (`kinds::MtpHead`, `lower::draft_head`): the next token's embedding row (the big model's X, as `embed` left it) normed by
    /// `norm_embed`, the model's state the row continues (Hid) normed by `norm_hidden`, then the head's front (`MtpFront`). A block's front (`MtpFront::Block`)
    /// takes the embedding rows alone; its two norms are its context's (`ModelDesc::context`: main_x's norm).
    MtpIn {
        norm_embed: usize,
        norm_hidden: usize,
        front: MtpFront,
    },
    /// A block draft head's tap of a layer's input (`kinds::DSpark::targets`): the mean of the row's streams S (X where the model has none), rounded, into its place
    /// `at` of `of` in Blk (the taps of a row side by side), which the head's context reads. `mixed`: the row H in their place, which the operation before it mixed of the streams.
    Tap {
        at: usize,
        of: usize,
        mixed: bool,
    },
    /// One side of a block draft model's convolutions (`kinds::BlockConv`; kernels/block_draft.cu): y = the sum over the taps of x's rows, this one and those before
    /// it in the block of `block` rows, each times the small tensor `base` plus the row's own weights (Cp, one product for both sides); y another slot.
    BlockConv {
        conv: crate::runtime::kinds::BlockConv,
        side: usize,
        base: usize,
        block: usize,
        x: Slot,
        y: Slot,
    },
    /// The RMS norm kind (`Norm` with `NormKind::Rms`): y = bf16(rmsnorm(x) w) with its `eps`, the weight `w` where `weight` says (`NormW`; a weightless norm's is ones).
    RmsNorm {
        x: Slot,
        w: usize,
        y: Slot,
        weight: NormW,
        eps: f32,
    },
    /// The LayerNorm kind (`Norm` of `NormKind::Layer`): y = bf16((x - mean) / sqrt(var + eps) w + b), the row's mean and its biased variance fp32, one rounding
    /// (`lists::LAYER_NORM`, any width); `b` the bias, a small tensor of zeros where the norm has none (`SmallForm::Zeros`: Cohere's).
    LayerNorm {
        x: Slot,
        w: usize,
        b: usize,
        y: Slot,
        eps: f32,
    },
    /// The pre-norm residual: x += y, h = bf16(rmsnorm(x) w), times (1 + w) where `plus1` (Qwen3.5's).
    NormAdd {
        y: Slot,
        w: usize,
        plus1: bool,
    },
    /// A linear-attention (Gated DeltaNet) layer: the causal convolution of Mix's first `cd` channels (rows `row` wide) with weights `w` and its state into Xc;
    /// the delta rule over Xc and Ba (`nk` key heads, `nv` value heads; A_log, dt_bias) with its state into Core; the gated norm of Core by Mix's z (at `z_off`).
    GdnConv {
        w: usize,
        state: usize,
        cd: usize,
        row: usize,
    },
    GdnDelta {
        a_log: usize,
        dt_bias: usize,
        state: usize,
        cd: usize,
        nk: usize,
        nv: usize,
    },
    /// `sigmoid`: the gate sigmoid(z) (`Linear::gate_act`, Qwen3.8-Flash-Next's; the weight bf16 as saved), else silu(z) (the weight fp32, as Qwen3.5's engine holds it).
    GatedNorm {
        w: usize,
        row: usize,
        nv: usize,
        z_off: usize,
        sigmoid: bool,
    },
    /// m = silu(gate) up of matrix `w`'s product (gate and up stacked) of h.
    GateUpSilu {
        w: usize,
        inter: usize,
    },
    /// A Mamba-2 layer (Nemotron-H): the causal convolution (weights `w`, `bias`) of Mix's xBC (at `x_off`, rows `row` wide) with its state into Xc; the scan over Xc with
    /// Mix's dt (at `dt_off`) into Core (chunked for a prompt); the gated norm of Core by Mix's z in `ng` groups.
    MambaConv {
        w: usize,
        bias: usize,
        state: usize,
        cd: usize,
        row: usize,
        x_off: usize,
    },
    MambaScan {
        dt_bias: usize,
        a_log: usize,
        d: usize,
        state: usize,
        cd: usize,
        row: usize,
        dt_off: usize,
        nh: usize,
        ng: usize,
    },
    MambaNorm {
        w: usize,
        row: usize,
        di: usize,
        ng: usize,
    },
    /// The gated short convolution (`kinds::ShortConv`, LFM's conv layers; kernels/short_conv.cu): of Proj's rows, `row` wide (the input product's: B, C and x, `d`
    /// columns each), u = B x through each channel's causal convolution of `taps` taps (small tensor `w`, bf16 [d, taps], the oldest tap first) over the
    /// sequence's state `state` (fp32 [d, taps - 1]: the channel's last values of u, which it then takes), times C, into Xc; the output product reads Xc.
    ShortConv {
        w: usize,
        state: usize,
        d: usize,
        taps: usize,
        row: usize,
    },
    /// The short convolution with its residual (`kinds::ConvRes`: Inkling's on an attention's keys and values in Proj, its output in O, a feed-forward's output;
    /// kernels/short_conv.cu `sc_res`), in place on `x`'s rows `row` wide (the operation's own width, not the slot's), their `d` columns from `at`: each channel
    /// through its `taps` taps (small tensor `w`, bf16 [d, taps], the oldest first) over the sequence's state `state` (fp32 [d, taps - 1]: the channel's last inputs,
    /// which it then takes), plus its input, fp32, rounded once; with `div` above 0 (Inkling 2's, `kinds::ConvRes::scaled`) the sum divided by it (0: none).
    ConvRes {
        x: Slot,
        row: usize,
        at: usize,
        d: usize,
        w: usize,
        state: usize,
        taps: usize,
        div: f32,
    },
    /// Inkling 2's dynamic convolution with its residual (`kinds::Attn::kv_dyn`; kernels/short_conv.cu `sc_dyn`), in place on `x`'s rows `row` wide, their `d`
    /// columns from `at` (`heads` heads): tap j of channel c the static w[j][c] (small tensor `w`, bf16 [taps, d], the token's own first) plus the row's own
    /// taps, `taps` a head together at column `dy_at` of `dy`'s rows `dy_row` wide; over the sequence's state `state` (fp32 [d, taps - 1]); (sum + u) / `div`.
    ConvDyn {
        x: Slot,
        row: usize,
        at: usize,
        d: usize,
        heads: usize,
        w: usize,
        dy: Slot,
        dy_row: usize,
        dy_at: usize,
        state: usize,
        taps: usize,
        div: f32,
    },
    /// Inkling 2's L2 clips (`kinds::L2Clip`; kernels/short_conv.cu `head_clip`), in place on `x`'s rows `row` wide: `heads` heads of `dim` values from column
    /// `at`, each times its scale (small tensor `w`, bf16 [heads, dim]; None: none), then clipped to the length `t`, fp32, rounded once.
    HeadClip {
        x: Slot,
        row: usize,
        at: usize,
        heads: usize,
        dim: usize,
        w: Option<usize>,
        t: f32,
    },
    /// Columns copied between rows: `width` values of each row of `from` (rows `from_row` wide, from column `from_at`) into `to` (rows `to_row` wide, at column
    /// `to_at`): a product of another input put in its place in the projection's row (Inkling 2's full layers' keys and values).
    Cols {
        from: Slot,
        from_row: usize,
        from_at: usize,
        to: Slot,
        to_row: usize,
        to_at: usize,
        width: usize,
    },
    /// The mixture-of-experts kind (`Ffn::Moe`), the part's block's: see `MoeOp`.
    Moe(MoeOp),
    /// The residual streams kind (`Residual::Streams`, mHC; `Residual::GatedStreams`, the gated residuals; src/dynamic/residual.rs, kernels/residual.cu), its arithmetic
    /// `round` (`StreamsP::rounding`): the streams S from the embedding row X, four times; before a block, the block's input H by `mix` (`StreamsMix`), the weights of its
    /// output over the streams kept for StreamsPost; after it, S from its output O and those weights (`gated`: each stream plus its weight times O, the gated residuals'; else
    /// mHC's mixing); at the end, the streams collapsed by `mix` (`HeadMix`) into H (the LM head reads its last rows).
    Streams,
    StreamsPre {
        mix: StreamsMix,
        norm: usize,
        round: Rounding,
    },
    StreamsPost {
        round: Rounding,
        gated: bool,
    },
    StreamsHead {
        mix: HeadMix,
        norm: usize,
        round: Rounding,
    },
    /// y = x as the release's products quantize their input: E4M3 in blocks of `block`.
    Fp8 {
        x: Slot,
        y: Slot,
        block: usize,
    },
    /// The compressed attention's (`runtime::kinds::Comp`; src/dynamic/comp.rs, kernels/dsv4.cu): its queries Qo (`heads` of 512), each normed in bf16 arithmetic where `norm`
    /// (`Comp::q_head_norm`), the rotary of table `rope`.
    CompQ {
        rope: usize,
        heads: usize,
        norm: bool,
    },
    /// Its key-value row Kv (keys = values): normed by `norm`, the rotary of `rope`, its first 448 channels to E4M3; into ring `ring` (the window).
    CompKv {
        norm: usize,
        rope: usize,
        ring: usize,
    },
    /// Compressed keys and values: a compressor of H, its two products by `w` (small: [2 W, hidden] bf16, kv's rows then the gate's) in fp32 into Cp, the pooling of every `ratio` rows with `ape` (small,
    /// fp32) and its state (states `state` and `state` + 1: the kv rows and the scores), each completed window's entry normed by `norm`, the rotary of `rope`, quantized (`indexer`: rotated, E2M1; else
    /// E4M3) into ring `cache` (`Ring::entries`: an entry a row); where `raw`, each entry as normed before its rotation too (exact in bf16) into ring `raw` (`Ring::entries`
    /// of the same ratio: the cache's group, one block table): the indexer's keys of a shared compressed attention are made of these (`Op::IdxKeys`). `overlap`: windows of
    /// 2 `ratio` rows, the previous window's first half of the channels (`Comp::overlap`).
    Compress {
        w: usize,
        ape: usize,
        norm: usize,
        d: usize,
        ratio: usize,
        overlap: bool,
        rope: usize,
        cache: usize,
        state: usize,
        indexer: bool,
        raw: Option<usize>,
    },
    /// The indexer's keys of a shared compressed attention's entries (`CompShare`: a kv source with the indexer's key product): each entry the call completes, of state
    /// ring `raw` (`Op::Compress`'s, normed, before its rotation), by the key product `w` (small, bf16 [128, 512]), normed by `norm` (small [128]), rotated by table `rope`
    /// at its window's first position, rounded as the indexer's entries (E2M1 where the release's quantizations are simulated) into ring `keys` (`Ring::entries` of 128;
    /// both rings of the entries' group).
    IdxKeys {
        w: usize,
        norm: usize,
        rope: usize,
        ratio: usize,
        raw: usize,
        keys: usize,
    },
    /// The indexer's queries Iq (`heads` of 128): the rotary of `rope`, the rotation, E2M1.
    IdxQ {
        rope: usize,
        heads: usize,
    },
    /// The indexer's pick (src/dynamic/mla.rs, every indexer's): Iq and Iw (its weights' product) scored against its entries, each row's best.
    IdxPick(IdxPick),
    /// The indexer over closed regions' queries, keys, gates and summaries (`IndexForm::Regions`, Step5's; src/dynamic/picked.rs `IdxRegions`), of the index
    /// product in Qr; its pick is `Op::IdxPick` with `IdxKeys::Regions`.
    IdxRegions(picked::IdxRegions),
    /// DASH's router's queries, keys and blocks' summaries (`IndexForm::Dash`, Unlimited OCR's second release's; src/dynamic/picked.rs `IdxDash`), of the
    /// router's product in Qr; its pick is `Op::IdxPick` with `IdxKeys::Dash`.
    IdxDash(picked::IdxDash),
    /// The mean-pooled indexer's queries and keys (`IndexForm::Mean`; src/dynamic/picked.rs, kernels/qwen4x.cu): of the index product in Qr (`heads` + 1 heads of `dim` a
    /// row), each query head normed (`q_norm`, (1 + w)) and rotated by table `rope` into Iq; the raw key into ring `keys` at the row's position; then each pool
    /// of `block` the call completes: the mean of its raw keys, normed (`k_norm`) and rotated at its first position, into ring `pools` (`Ring::entries`, a pool a
    /// row: `IdxKeys::Pools`). The raw keys are ring `keys` [positions, dim]: both paged as any keys.
    IdxMean {
        heads: usize,
        dim: usize,
        block: usize,
        q_norm: usize,
        k_norm: usize,
        rope: usize,
        keys: usize,
        pools: usize,
    },
    /// The hashed n-gram embedding kind (`Body::Ngram`; src/dynamic/ngram.rs): its rows of the table into In, then (after In's product into Gu) its gated add into the
    /// streams S.
    NgramRows(ngram::NgramRows),
    NgramAdd(ngram::NgramAdd),
    /// The attention of Qo over the window (ring `ring`) and the compressed entries (ring `cache`: ratio 4, the indexer's picks; another, every complete entry) with the sink (small, fp32), the
    /// rotary of `rope` taken off its output; into Att in the grouped low rank's order (`hpg` heads a group).
    /// `picked`: the entries the latest indexer's pick chose (its picks' buffer: the layer's own, or the index source's it shares), else every complete entry.
    CompAttn {
        ring: usize,
        cache: Option<usize>,
        ratio: usize,
        picked: bool,
        sink: usize,
        rope: usize,
        heads: usize,
        hpg: usize,
    },
    /// The output's grouped low rank: group g's rows of Att (hpg 512 wide) by matrix `w` + g (an FP8 matrix where `in_f8`) into Mid (`ol` wide), then back in rows into `y`, E4M3 in blocks of
    /// `fp8` where the model simulates its release's quantizations (`V4Dims::sim`; 0: none).
    OGroupLora {
        w: usize,
        in_f8: bool,
        groups: usize,
        hpg: usize,
        ol: usize,
        y: Slot,
        fp8: usize,
    },
    /// The same with the groups' matrices one FP8 stack (`f8[w]`, [groups ol, hpg 512]): every group's product in one launch, the groups as the experts' product's experts.
    OGroupLoraStack {
        w: usize,
        groups: usize,
        ol: usize,
        y: Slot,
        fp8: usize,
    },
    /// Kimi delta attention: the causal convolution of Mix's first `c` channels (q, k and v; Mix's rows `row` apart) with weights `w` and its state into Xc; the delta rule over Xc, the forget gate's product
    /// Qo and the input gate's `ba` (`heads` heads, A_log, dt_bias, the forget gate's lower `bound`; 0: the gate with no bound, its softplus decay,
    /// `kinds::Decay::Softplus`) with its state into Core; the gated norm of Core by the output gate's product `iq` into Att.
    KdaConv {
        w: usize,
        state: usize,
        c: usize,
        row: usize,
        w32: bool,
    },
    KdaDelta {
        a_log: usize,
        dt_bias: usize,
        state: usize,
        heads: usize,
        bound: f32,
        ba: View,
    },
    KdaOut {
        w: usize,
        heads: usize,
        w32: bool,
        iq: View,
    },
    /// y = w x, x a part of a fused product's rows (`View`)
    LinearAt {
        w: usize,
        x: View,
        y: Slot,
        name: &'static str,
    },
    /// A prompt's parts of the fused product in Mix (rows `row` apart): each (column, values, slot) copied into its slot, rows as wide as the part (one
    /// token's are read in place: `View`)
    Parts {
        row: usize,
        parts: [(usize, usize, Slot); 3],
    },
    /// The latent attention layer kind, every family's (src/dynamic/mla.rs): H into O.
    Mla(MlaOp),
    /// The depth mix kind (`Residual::DepthMix`, `Collapse::DepthMix`): see `DepthMixOp`.
    DepthMix(DepthMixOp),
    /// Another mix of the same sources by another query, into `y` (rows its width apart) in the place of H, with no add: Inkling 2's full layers' keys' and
    /// values' inputs (`kinds::Attn::kv_in`), after the block's first mix (which adds); the last of them closes the group where the block opens one (`push`).
    DepthMixInto {
        mix: DepthMixOp,
        y: Slot,
    },
    /// A block's start in the depth mix with no norm after it: `mix`'s add, mix and push as `DepthMix` does them, and the mix itself, rounded, into `y`
    /// in the place of its norm into H (`mix.w` is not read): the input of a later pass's block before its message gates (`MsgGate`, which norms).
    DepthMixRaw {
        mix: DepthMixOp,
        y: Slot,
    },
    /// A message of a later pass of a looped run (`kinds::Between::Messages`, Inkling 2 Mini's): the normed depth mix, by the query `q` (small, a row
    /// of the hidden width), of the `nb` sources a row of `bank` holds side by side (the groups the pass before closed after its first, then the
    /// residual it left), the mix itself, rounded, into `y`. `ones` is the small tensor of ones (the mix's kernel's projection).
    MsgMix {
        bank: Slot,
        nb: usize,
        q: usize,
        ones: usize,
        y: Slot,
    },
    /// A message gate and the norm after it (kernels/residual.cu `msg_gate`): the input `h` (a mix, `DepthMixRaw`) and its message `m` (`MsgMix`)
    /// through the gate of `rank` (small `down` bf16 [rank, 2 hidden], `forget` and `gain` bf16 [hidden, rank]), then the RMS norm by the small `w`
    /// at `eps` into `y`: an input of the block's body (H; an attention's keys' and values' Hq and Kv).
    MsgGate {
        h: Slot,
        m: Slot,
        down: usize,
        forget: usize,
        gain: usize,
        rank: usize,
        w: usize,
        eps: f32,
        y: Slot,
    },
    /// The end of a pass, but the last, of a looped run with messages (`kinds::Between::Messages`): X = bf16(X + O), the residual the pass leaves;
    /// the next pass's messages' sources kept in `bank`, a row's side by side (groups `first + 1..last` of Blk, the ones the pass closed after its
    /// first, then X); then X = group `first` of Blk, the residual the run was entered with, which the next pass's first block mixes as the open
    /// group and closes again (the same values into the same place).
    PassEnd {
        bank: Slot,
        first: usize,
        last: usize,
    },
    /// The plain residual (`Residual::Add`): X = bf16(X + x).
    Add {
        x: Slot,
    },
    /// A cached experts block's guess of its experts in a decode step: its input as `mix` makes it (its add and push left out) over X before the layer's mixer adds
    /// to it, into Att (written before it is read in the layer), and the block's router on that (`MoeBlock::early`), so that the copies of the experts it guesses run
    /// beside the mixer.
    MoeEarly {
        block: usize,
        mix: DepthMixOp,
    },
    /// A gated MLP's activation (`Mlp::act`, its `clamp`): M = act(gate, up) of Gu (the gate's `inter` columns, then the up's), rounded once.
    GatedAct {
        inter: usize,
        act: crate::moe::Act,
    },
    /// An MLP's xIELU with no gate (`kinds::Act::Xielu`, Apertus's): M = xielu(x) of Gu's `inter` columns, its four numbers the small tensor `numbers`
    /// (bf16 [4], the MLP's alpha_p, alpha_n, beta and eps as stored, joined: `SmallForm::Joined`), fp32, rounded once (`lists::XIELU`).
    Xielu {
        inter: usize,
        numbers: usize,
    },
    /// After an attention each GPU of a group runs for its own key-value heads (src/dynamic/heads.rs): Att's rows of this GPU's heads, `own` wide, gathered
    /// into Att's rows of every head's, `whole` wide.
    GatherHeads {
        own: usize,
        whole: usize,
    },
    /// Nothing (a model whose first operation is none)
    Nop,
    /// The deepstack add of an image's rows (`runtime::kinds::Windows`, Granite Vision's; src/dynamic/images.rs, kernels/tower.cu `tw_deep`): at each
    /// row of the pass that is an image's token, X = bf16(X + the image's row of set `set`), before the layer the set's tap says and that layer's
    /// norm of the residual (the first layer's too: its norm, which the embedding's own operation ran, is run again after this); with `last` (the
    /// set of the latest layer), the rows' marks are cleared. A row that is no image's token is left as it is, and so is every row where the
    /// model is served for text.
    Deep {
        set: usize,
        last: bool,
    },
    /// The gated residual kind (`Residual::Gated`): X = bf16(alpha X + beta O), the factors small `alpha`, `beta` (fp32), the products and their sum fp32,
    /// one rounding (`muse::gated`).
    GatedResidual {
        alpha: usize,
        beta: usize,
    },
    /// The low-rank mix of an attention's heads' outputs over the head axis, in place (`kinds::Comp::head_mix`, ERNIE's; kernels/mla.cu `head_mix`): Att's
    /// `heads` heads of `width` channels in the grouped low rank's order (`hpg` heads a group, a group's rows of the pass then the next group's: a compressed
    /// attention's output, `Op::CompAttn`), each channel of head h plus sum_r V[h][r] sum_g U[g][r] of head g's, by the small `u` and `v` (fp32 [heads, rank]).
    /// Rank 0: the mix held whole (`kinds::Comp::mix_whole`), head h's channel sum_g V[h][g] of head g's, `v` fp32 [heads, heads] (`u` the same, unread).
    HeadMix {
        u: usize,
        v: usize,
        heads: usize,
        rank: usize,
        width: usize,
        hpg: usize,
    },
    /// x = bf16(x bf16(sigmoid(g))) (`lists::SIGMOID_GATE`) on the first `width` channels of a row of each: an attention's output gate of a product of its
    /// own (a compressed attention's of its normed query latent on its grouped low-rank output: `GateFrom::Latent`), in slots that may be wider for other
    /// operations.
    SigmoidGate {
        x: Slot,
        g: Slot,
        width: usize,
    },
    /// `EmbedNorm` for a model with a value residual (`kinds::Attn::v_res`): x = bf16(x scale) where the embedding has a scale, h = bf16(rmsnorm(x) norm),
    /// and the rows of x, the embedding as the first norm reads it, kept in Blk: the value source every layer's blend reads (`Op::Blend`), which a cut
    /// between two layers hands on with the residual (`handed_over`).
    /// With `table` (matrix of [vocabulary, layers x dim]) the tokens' rows of the per-layer inputs' table are in In as the pass begins (`Dyn::layered_host`,
    /// `Dyn::layered_by_ids`), which every layer reads its part of (`Op::LayerInput`).
    EmbedKeep {
        scale: f32,
        norm: usize,
        table: Option<usize>,
    },
    /// A layer's per-layer input from its two parts (`kinds::PerLayerIn` with a table of its own): `y`'s columns `y_at..y_at + dim` (rows `y_row` wide) =
    /// bf16(bf16(bf16(t own) + x) blend) (`lists::LAYER_INPUT`), t the row's `dim` values of In from column `at` on, x the context's part, rows of `dim`.
    LayerInput {
        at: usize,
        dim: usize,
        x: Slot,
        own: f32,
        blend: f32,
        y: Slot,
        y_row: usize,
        y_at: usize,
    },
    /// `width` values a row copied from `x`'s rows (`from` values apart) into `y`'s (`to` apart) from column `at` on (kernels/engine.cu `parts_rows`): a
    /// product's rows laid beside another's where an operation reads both as one row (a value residual's attention: its queries, keys and gate from one
    /// product, its values from another).
    Rows {
        x: Slot,
        from: usize,
        y: Slot,
        to: usize,
        at: usize,
        width: usize,
    },
    /// x = bf16(alpha x + beta y) on the first `width` channels of a row of each, the factors the small tensor `factors` (fp32 [2 width]: alpha's, then
    /// beta's), the products and their sum fp32, one rounding (`lists::GATED_ADD`, the gated residual's): a value residual's blend of the
    /// block's normed input, in place, with the value source (`SmallForm::Blend`: s and 1 - s of the layer's number).
    Blend {
        x: Slot,
        y: Slot,
        factors: usize,
        width: usize,
    },
    /// The gate of a gated RMS norm (`kinds::NormKind::GatedRms`, A.X-K2's), after the norm's own operation, on `x`'s rows of the model's width in place:
    /// x = bf16(x sigmoid(u)), u = bf16(`up` bf16(silu(bf16(`down` x)))), the small tensors `down` (bf16 [rank, hidden]) and `up` (bf16 [hidden, rank]),
    /// the sigmoid fp32 (kernels/mla.cu `small_linear`, `mla_gate_in`; `lists::SILU`); the low rank in Mid and the gate's values in Hq.
    NormGate {
        x: Slot,
        down: usize,
        up: usize,
        rank: usize,
    },
}

/// How a streams kind's block takes its input from the streams (`Op::StreamsPre`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StreamsMix {
    /// mHC (`Residual::Streams`): the mixing weights of S by the projection `f` (small, [24, 4 hidden]: fp32 where the rounding is `Once`, else bf16), `base` and
    /// `scale`, made doubly stochastic (the model's `hc`), and the collapse normed by the op's `norm` into H.
    Hc { f: usize, base: usize, scale: usize },
    /// `Hc` of streams whose weightless norm has its epsilon outside the root (`StreamsP::eps_outside`, ERNIE's): 1 / (sqrt(mean x^2) + eps).
    HcOutside { f: usize, base: usize, scale: usize },
    /// Lagged mHC (`StreamsP::lagged`): `Hc`'s weights made, the collapse by the previous lagged block's input weights (one-hot on stream 0 where `first`), this block's own kept for the
    /// next (kernels/residual.cu hc_lag).
    HcLagged { f: usize, base: usize, scale: usize, first: bool },
    /// The gated residuals (`Residual::GatedStreams`): each stream of S normed by the op's `norm` ((1 + w), a weight a stream) into Hq; the bottleneck's products
    /// `down` (Hq into Mid), silu of a quarter, `up` (Mid into Cp); H the mean over the streams of sigmoid(Cp) Hq; the streams' weights 2 sigmoid(`inject` Hq / 4)
    /// (`inject`'s product into Kv) kept for StreamsPost. Four streams (kernels/qwen4x.cu's).
    Gated { down: usize, up: usize, inject: usize },
    /// Streams that do not mix (`StreamsP::apart`, Hunyuan's): `Hc`'s collapse by the projection `f` (small, fp32 [8, 4 hidden]), `base` [8] and `scale` [2];
    /// the weights of the block's output over the streams `magnitude` times their sigmoid plus the model's `hc` epsilon, and no mixing of the streams, which
    /// StreamsPost reads as the identity's (kernels/residual.cu `hc_tail`). Rounded once.
    Apart { f: usize, base: usize, scale: usize, magnitude: f32 },
}

/// How a streams kind's streams become the head's input (`Op::StreamsHead`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeadMix {
    /// Their mean, then the op's final norm (`Collapse::Mean`).
    Mean,
    /// The hyper-head's weights of them (its projection, base and scale), then the final norm (`Collapse::Weighted`).
    Weighted([usize; 3]),
    /// `Weighted`, the hyper-head's norm of the streams with its epsilon outside the root, as the model's streams' (`StreamsP::eps_outside`).
    WeightedOutside([usize; 3]),
    /// The gated residuals' mix of them, normed a stream at a time by the op's `norm` (`Collapse::GatedMix`): `StreamsMix::Gated` with no inject.
    Gated { down: usize, up: usize },
    /// Lagged mHC's: weighed by the last lagged block's input weights, then the final norm (`Collapse::LastPre`).
    LastPre,
}

/// Where an RMS norm's weight goes (`kinds::NormWeight` as the loader holds the small tensor: a (1 + w) it may hold already added).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormW {
    /// y = bf16(rmsnorm(x) w)
    Plain,
    /// y = bf16(rmsnorm(x) (1 + w)), the one added in the kernel (Qwen3.5's)
    PlusOne,
    /// y = bf16(rmsnorm(bf16(x w))): the weight scales the input, the norm has none (`NormWeight::InputPlusOne`)
    Input,
    /// y = bf16(bf16(rmsnorm(x)) w): the normed value rounded before the weight (`Rounding::Twice`, transformers' RMSNorm in bf16: GLM's)
    Rounded,
}

/// A draft head's front (`Op::MtpIn`), by the head's form (`kinds::MtpInput`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpFront {
    /// `MtpInput::Streams`: the embedding normed (1 + w) into H and its product by `embed` into O; the model's last streams (Hid: n of the hidden width)
    /// normed as one vector (1 + w) into Hq and each stream's part multiplied by `hidden` into S; then O added to each stream of S, the head's streams.
    Streams { embed: usize, hidden: usize },
    /// `MtpInput::Joined`: the embedding and the model's final normed hidden state (Hid) each normed as `norm` says (a plain weight or 1 + w, rounded as
    /// the family's norms are) into the halves of In's row [2 hidden], the embedding's first; eh_proj (`eh`) of it into X, the head's residual.
    Joined { eh: usize, norm: NormW },
    /// `kinds::DSpark`'s block of `block` tokens (the last token the model chose, then `noise` tokens), drafted in one pass whose rows see each other: each
    /// token's embedding row as the head's streams (`Op::Streams`'s copies), its keys of the context the head's own (`ModelDesc::context`, of the model's taps
    /// `Op::Tap`); after the head's LM head, each draft's logits plus the Markov head's (`markov`: matrices [vocab, rank], the embedding of the token before it
    /// looked up in the first, its product by the second), one draft after another.
    Block { block: usize, noise: u32, markov: (usize, usize), rank: usize },
    /// `kinds::DFlash`'s block of `block` tokens (the last token the model chose, then `noise` tokens) of a draft model of its own checkpoint (src/dynamic/block.rs):
    /// each token's embedding row is the residual, and the rows read each other. `fill`: each noise token's row guesses the token of its own place, the last token's
    /// row none; else each row guesses the token after its own. `pairs`: the guesses chosen among pairs of candidates; None: each row's largest logit.
    Flash { block: usize, noise: u32, fill: bool, pairs: Option<Pairs> },
}

/// A block draft model's choice among pairs (`kinds::PairPick`) as its description names it: the product of a row's state (`hidden`: [rank, hidden]; None where it has no part in it), the tables
/// of the token before and of a candidate (`before`, `after`: [vocab, rank], read by row and held as saved), over the drafter's `vocab` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pairs {
    pub pick: crate::runtime::kinds::PairPick,
    pub vocab: usize,
    pub hidden: Option<usize>,
    pub before: usize,
    pub after: usize,
}

/// A mixture of experts (the part's block `block`): the router reads H, the experts and the shared expert `x` (H; the release's FP8-rounded H, Hq; a latent
/// MoE's normed latent, Xc), their sum into `y` (O, or the latent's M); plain experts read `x` whole, their router too (`router_input`: the shortcut slot
/// of LongCat-Flash's experts, the normed input of the layer's first MLP). The kind's variants: hash routing by the token (`Router::hash`: the table, small
/// int64 [vocab, k]); the router's logits times `logit_scale` (`Router::logit_scale`; its weights fp32 then); each expert's output normed before it is
/// weighed (`Latent::expert_norm`: the small input-scaling weight and its eps); each pair's weight applied to its activation before the second product,
/// which then sums with weights of one, the activation rounded as that product's input (`weigh_act`: the release's arithmetic; `fp8`: rounded to E4M3 in
/// blocks of that many, as the release's products quantize their inputs; 0: not); each expert's output normed by its own row of weights before it is
/// weighed (`out_norm`: `kinds::Moe::out_norm`, Ergo's: the small fp32 [experts, hidden] and its eps; `MoeLayer::forward_out_normed`). `bank`: the block whose
/// router and routed experts this one runs (a bank several layers read, `kinds::Moe::experts_from`: Intern-S2-Mobius's), on its own `x`, with its own shared
/// expert added, which is all its block holds (`experts::Reader`); the bank's weights are held once, by that block. None: the block's own.
#[derive(Clone, Copy, PartialEq)]
pub struct MoeOp {
    pub block: usize,
    pub x: Slot,
    pub y: Slot,
    pub hash: Option<usize>,
    pub logit_scale: f32,
    pub expert_norm: Option<(usize, f32)>,
    pub weigh_act: bool,
    pub fp8: usize,
    pub out_norm: Option<(usize, f32)>,
    pub bank: Option<usize>,
}

/// The derived form, with `out_norm` and `bank` said only where they are set: the other lowerings read as they did before the fields
/// (`deepseek_v4s_lowering_is_the_one_it_had` digests this text).
impl std::fmt::Debug for MoeOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("MoeOp");
        s.field("block", &self.block).field("x", &self.x).field("y", &self.y).field("hash", &self.hash).field("logit_scale", &self.logit_scale);
        s.field("expert_norm", &self.expert_norm).field("weigh_act", &self.weigh_act).field("fp8", &self.fp8);
        if let Some(n) = &self.out_norm {
            s.field("out_norm", n);
        }
        if let Some(j) = self.bank {
            s.field("bank", &j);
        }
        s.finish()
    }
}

impl MoeOp {
    /// The block's experts of H into O, routed by their scores alone.
    pub const fn of(block: usize) -> MoeOp {
        MoeOp { block, x: Slot::H, y: Slot::O, hash: None, logit_scale: 1.0, expert_norm: None, weigh_act: false, fp8: 0, out_norm: None, bank: None }
    }

    /// The slot the router reads: H, but for plain experts (no norm of their outputs, their weights not in the activation), whose router, experts and
    /// shared expert all read `x` (H, or the normed input an earlier block left in its slot: `lower::SHORTCUT`).
    pub fn router_input(&self) -> Slot {
        if self.expert_norm.is_none() && !self.weigh_act && self.out_norm.is_none() {
            self.x
        } else {
            Slot::H
        }
    }
}

/// A mixture-of-experts block whose experts are all on the GPU: the core's layer, run by `Op::Moe` (its `MoeOp` says how).
pub struct ResidentMoe(pub crate::moe::MoeLayer);

impl MoeBlock for ResidentMoe {
    unsafe fn forward(&self, _: &dyn crate::dynamic::experts::NhHost, _: u64, _: usize, _: u64) -> Result<()> {
        err("these experts run on the dynamic engine")
    }
    fn graphable(&self) -> bool {
        true
    }
    fn bytes(&self) -> usize {
        self.0.weights_bytes()
    }
    fn resident(&self) -> Option<(&crate::moe::MoeLayer, Option<(&Mat, &Mat)>)> {
        Some((&self.0, None))
    }
    fn cache_places(&self) -> Option<crate::moe::Places> {
        self.0.cache_places()
    }
    fn resize_places(&mut self, slots: usize) -> Result<()> {
        self.0.resize_places(slots)
    }
}

/// A block's start in the depth mix (kernels/residual.cu `depth_mix`, one kernel): X = bf16(X + O) where `add`; the mix of the first `nb` completed sources (Blk)
/// and X, by its norm weight `w_n` and projection `w_p` (small), each source scored normed by its RMS with `eps` (the model's: vLLM's score norm's); X into
/// source `push` of Blk, then X = 0, where given (the next group's partial sum starts empty); the norm of the mix by `w` (`eps`, the normed value rounded,
/// times the weight, rounded again) into H. With `plus1` the norm's weight is added to one: the normed value times (1 + w) in fp32, rounded once (AliceAI's
/// norms, as the Qwen3.5 layout's). With `normed`, Inkling 2's form (`kinds::DepthMixP::normed`): the scores times 1 / sqrt(hidden) too and, where there is
/// a source, the sources and X weighed normed (`w_n` the block's query, `w_p` a tensor of ones); the mix into `y` (`H`, or with three inputs another slot).
#[derive(Clone, Copy, PartialEq)]
pub struct DepthMixOp {
    pub add: bool,
    pub nb: usize,
    pub w_n: usize,
    pub w_p: usize,
    pub push: Option<usize>,
    pub w: usize,
    pub eps: f32,
    pub plus1: bool,
    pub normed: bool,
}

/// The derived form, with `plus1` and `normed` said only where they are set: Kimi-K3's operations read as they did before the fields.
impl std::fmt::Debug for DepthMixOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("DepthMixOp");
        s.field("add", &self.add).field("nb", &self.nb).field("w_n", &self.w_n).field("w_p", &self.w_p).field("push", &self.push);
        s.field("w", &self.w).field("eps", &self.eps);
        if self.plus1 {
            s.field("plus1", &self.plus1);
        }
        if self.normed {
            s.field("normed", &self.normed);
        }
        s.finish()
    }
}

/// What DeepSeek-V4's operations need beyond the slots (its scratch is sized from these and the context).
#[derive(Clone, Debug)]
pub struct V4Dims {
    pub heads: usize,
    pub idx_heads: usize,
    pub topk: usize,
    pub window: usize,
    /// the smallest compression whose entries a query reads all of (0: none)
    pub all_ratio: usize,
    /// the release's simulated quantizations (the products' inputs to FP8, the caches' and the indexer's FP8 and FP4) in its form (src/cpu_fp4.rs `Sim`); off: a development check's
    /// arithmetic without them
    pub sim: crate::cpu_fp4::Sim,
    /// the attention output's low-rank groups
    pub o_groups: usize,
    /// the smallest ratio of a layer with an indexer (its entries a chunk makes and a query scores at most; 0: none)
    pub idx_ratio: usize,
}

/// cos and sin [positions, pairs] of pairs i < `pairs` of a head of `dim`: inv_freq_i = theta^(-2i / dim).
#[derive(Clone, Debug)]
pub struct Rope {
    pub theta: f64,
    pub dim: usize,
    pub pairs: usize,
    /// Each angle (fp32) through f64 trig, rounded to fp32 then bf16 (transformers' cos and sin in the activations' type, Muse Spark's); else fp32 trig.
    pub trig64: bool,
    /// A scaled rotary's own frequency a pair and its factor on cos and sin (`kinds::RopeScaling` of a form that does not change with the sequence's length:
    /// linear, yarn, llama3), as `runtime::reference::rope::inv_freq` makes them; None: theta's.
    pub scaled: Option<(Vec<f32>, f32)>,
    /// Learned frequencies (`kinds::Mla::rope_learned`, Mistral Large's): the checkpoint's tensor [pairs] of this name, each pair's frequency of `scaled`
    /// times the exponential of its value, in fp32 as the kind's reference takes them; the table is made from the checkpoint at load. None: the
    /// frequencies as they are.
    pub learned: Option<String>,
}

/// A layer's keys and values, `nk` heads of `d`: a ring of the window and a chunk where `window` > 0, else the whole context. `values` false: keys alone, in kc
/// (a latent cache, an indexer's keys, DeepSeek-V4's window whose keys are its values), no room in vc. `ratio` > 1: a row an entry of `ratio` tokens, not a token
/// (DeepSeek-V4's compressed entries, the attention's and the indexer's: entry e at row e), whose blocks then cover BLOCK `ratio` tokens. `by_position`: a ring
/// whose kernels read a position's row at the position itself where it is not paged (a latent attention's latents: kernels/mla.cu `ml_place`), so that there
/// it holds every position whatever its window; paged, its window is its group's as any ring's (`rows::ring_groups`: the window and a chunk of blocks).
#[derive(Clone, Debug)]
pub struct Ring {
    pub d: usize,
    pub nk: usize,
    pub window: usize,
    pub values: bool,
    pub ratio: usize,
    pub by_position: bool,
}

impl Ring {
    /// A ring of keys and values.
    pub const fn kv(d: usize, nk: usize, window: usize) -> Ring {
        Ring { d, nk, window, values: true, ratio: 1, by_position: false }
    }

    /// A ring of keys alone.
    pub const fn keys(d: usize, nk: usize, window: usize) -> Ring {
        Ring { d, nk, window, values: false, ratio: 1, by_position: false }
    }

    /// A latent attention's latents, `d` wide a token (keys alone), read at a position's own row where they are not paged (`by_position`): its window's
    /// blocks where they are paged (`window` > 0: the latent attention's own window, `MlaOp::window`), else every position's.
    pub const fn latents(d: usize, window: usize) -> Ring {
        Ring { d, nk: 1, window, values: false, ratio: 1, by_position: true }
    }

    /// The compressed entries of every `ratio` tokens, `d` wide (keys alone, the whole context).
    pub const fn entries(d: usize, ratio: usize) -> Ring {
        Ring { d, nk: 1, window: 0, values: false, ratio, by_position: false }
    }

    /// Bytes a token takes in it (bf16; an entry's over its tokens, rounded up).
    pub fn token_bytes(&self) -> usize {
        ((1 + self.values as usize) * self.nk * self.d * 2).div_ceil(self.ratio.max(1))
    }

    /// Rows it holds for a context of `ctx` tokens where it is not paged: a window's ring the window and a chunk of `chunk` (a ring read by position, every
    /// position's: `by_position`), compressed entries one for every `ratio` tokens (and two more: a pass's last entry is written past its last complete one),
    /// else a row a token.
    pub fn rows(&self, ctx: usize, chunk: usize) -> usize {
        if self.ratio > 1 {
            ctx / self.ratio + 2
        } else if self.window > 0 && !self.by_position {
            (self.window + chunk).min(ctx)
        } else {
            ctx
        }
    }
}

#[derive(Clone)]
pub struct ModelDesc {
    pub family: &'static str,
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    /// The longest context the model takes.
    pub max_pos: usize,
    /// Each slot's width a row (index: `Slot as usize`).
    pub widths: [usize; SLOTS],
    /// The matrices to pack, in load order.
    pub(crate) mats: Vec<Item>,
    /// The small tensors (norms, scalars), bf16 as saved.
    pub small: Vec<String>,
    /// The small tensors made from their tensor's values rather than read as saved (`SmallForm`), by index into `small`.
    pub forms: Vec<(usize, SmallForm)>,
    pub ropes: Vec<Rope>,
    pub rings: Vec<Ring>,
    pub first: Op,
    pub layers: Vec<Vec<Op>>,
    /// Per-sequence states (bytes each, zeroed at a new sequence): a linear-attention layer's convolution and recurrence.
    pub states: Vec<usize>,
    /// Where the final norm is on the last rows after their residual's add (Qwen3.5, Nemotron-H): its weight, the slot added, whether a (1 + w) norm. The LM head then reads Hlast.
    pub final_norm: Option<(usize, Slot, bool)>,
    /// Long prompt chunks decode a matrix and multiply it dense (where the library's route says so), as Qwen3.5's engine does.
    pub decoded: bool,
    /// Read on a GPU class alone whose products of a few rows nobody has timed (`SkinnyKern::chosen`): whether those of 2,048 rows and up are the engine's own there, as this description's were before the choice went by the matrix's shape.
    /// A class that is measured no longer reads it (Ada's from 58 processors), and Hopper reads it for exact replies alone; it goes with the last one.
    pub few_rows_as_before: bool,
    /// The embedding's matrix (its rows read by token), and the LM head's (the same where they are tied).
    pub embed: usize,
    pub lm: usize,
    /// The logits' soft-cap (0: none).
    pub softcap: f32,
    pub eos: Vec<i64>,
    /// A draft model's: the matrix that takes its last hidden state back to the big model's width (into Hid) for the next draft.
    pub post: Option<usize>,
    /// DeepSeek-V4's dimensions where the model is one.
    pub v4: Option<V4Dims>,
    /// The residual streams' eps and Sinkhorn rounds (`StreamsP::eps`, `sinkhorn_iters`; 0s where none).
    pub hc: (f32, i32),
    /// The logits times this, before the soft-cap where there is one (Muse Spark's: cap tanh(x mult / cap)); 0: none.
    pub logit_mult: f32,
    /// The tables read by rows held on the host (src/dynamic/tables.rs: the embedding's matrix, an n-gram block's table), none of them on the GPU.
    pub host: Vec<usize>,
    /// A block draft head's context (`MtpFront::Block`, DSpark's): its operations on the model's taps of the rows it keeps (Hid: each row's `Op::Tap`s), its
    /// main projection and norm, then each layer's key of it into the layer's window (`Op::CompKv`), at the rows' positions; empty for any other description.
    pub context: Vec<Op>,
    /// The stored formats the model's description names (`Described::stored`: each quantized matrix's scales, the FP8 block, the shards of a fused
    /// matrix), where its lowering hands them to the loader (the dense lowering's): a matrix the checkpoint holds so is dequantised to bf16 as it is
    /// read (`weights::item_words_as`). Empty for a lowering whose loader reads the checkpoint by its own names.
    pub(crate) stored: crate::formats::Stored,
    /// The logits' four-part correction (`kinds::Head::correction`, ERNIE's), small tensor fp32 [8]: its ranges then its factors, the logits
    /// corrected after the soft-cap (kernels/engine.cu `logits_steps_f32`); None: none.
    pub correction: Option<usize>,
    /// The logits scaled a vocabulary entry (`kinds::Head::vocab_scale`, Dory's): the small tensor, fp32 [2 vocab] as `Op::Blend` reads its factors (each
    /// entry's scale, then zeros: `SmallForm::Chan`), by which the head's logits are multiplied in place after its product, before its soft-cap
    /// (`lists::GATED_ADD`); None: none.
    pub logit_chan: Option<usize>,
    /// The vocabulary entries [from, to) the head never writes (`kinds::Head::masked`): each row's logits of them filled with the bytes of
    /// `kinds::Head::MASKED` after the head's every other step, before its best token is taken; None: none.
    pub masked: Option<(u32, u32)>,
    /// The blocks a text diffusion model writes in (`Described::steps`): its passes are of whole blocks, each row reading every key up to its block's end
    /// (`Dyn::pass_blocks`), and no other pass of it runs; None: a model that writes a token at a time.
    pub blocks: Option<crate::runtime::kinds::BlockSteps>,
}

/// The derived form, with `host`, `context`, `correction`, `logit_chan`, `masked` and `blocks` said only where they hold something: the other descriptions read as they did before the fields (a lowering's
/// recorded digest is of this text). `stored` is not said: it is how the checkpoint is read, not what the executor runs.
impl std::fmt::Debug for ModelDesc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("ModelDesc");
        // (the slots before lagged mHC's where it has none: the other descriptions' widths as they read before it)
        let widths: &[usize] = if self.widths[Slot::Lag as usize] == 0 { &self.widths[..Slot::Lag as usize] } else { &self.widths };
        s.field("family", &self.family)
            .field("hidden", &self.hidden)
            .field("vocab", &self.vocab)
            .field("eps", &self.eps)
            .field("max_pos", &self.max_pos)
            .field("widths", &widths)
            .field("mats", &self.mats)
            .field("small", &self.small)
            .field("forms", &self.forms)
            .field("ropes", &self.ropes)
            .field("rings", &self.rings)
            .field("first", &self.first)
            .field("layers", &self.layers)
            .field("states", &self.states)
            .field("final_norm", &self.final_norm)
            .field("decoded", &self.decoded)
            .field("few_rows_as_before", &self.few_rows_as_before)
            .field("embed", &self.embed)
            .field("lm", &self.lm)
            .field("softcap", &self.softcap)
            .field("eos", &self.eos)
            .field("post", &self.post)
            .field("v4", &self.v4)
            .field("hc", &self.hc)
            .field("logit_mult", &self.logit_mult);
        if !self.host.is_empty() {
            s.field("host", &self.host);
        }
        if !self.context.is_empty() {
            s.field("context", &self.context);
        }
        if let Some(c) = self.correction {
            s.field("correction", &c);
        }
        if let Some(c) = self.logit_chan {
            s.field("logit_chan", &c);
        }
        if let Some(m) = self.masked {
            s.field("masked", &m);
        }
        if let Some(b) = &self.blocks {
            s.field("blocks", b);
        }
        s.finish()
    }
}

impl ModelDesc {
    /// The residual streams a row holds (S's width over the hidden width; one where it has none).
    pub fn streams(&self) -> usize {
        (self.width(Slot::S) / self.hidden.max(1)).max(1)
    }

    pub fn width(&self, s: Slot) -> usize {
        self.widths[s as usize]
    }

    /// The matrix that is the per-layer inputs' table by token (`Op::EmbedKeep`), of a model that has one.
    pub fn layer_table(&self) -> Option<usize> {
        match self.first {
            Op::EmbedKeep { table, .. } => table,
            _ => None,
        }
    }

    /// The first slot an operation needs wider than the description has it (the operation, the slot, its width, and what the operation reads or writes a row there): a kernel would write past the slot's
    /// rows into those of another. Of the operations whose rows' widths the description says: the products by its own matrices, the attentions, the feed-forwards and what moves columns.
    pub(crate) fn narrow_slot(&self) -> Option<String> {
        for op in std::iter::once(&self.first).chain(self.layers.iter().flatten()).chain(&self.context) {
            let rows = |w: usize| self.mats.get(w).map_or(0, |m| m.rows);
            let cols = |w: usize| self.mats.get(w).map_or(0, |m| m.cols);
            let needs: Vec<(Slot, usize)> = match op {
                Op::Linear { w, x, y, .. } => vec![(*x, cols(*w)), (*y, rows(*w))],
                Op::LinearAt { w, y, .. } => vec![(*y, rows(*w))],
                Op::GateUpSilu { w, inter } => vec![(Slot::Gu, rows(*w).max(2 * inter)), (Slot::M, *inter)],
                Op::GeluMul { inter } => vec![(Slot::Gu, 2 * inter), (Slot::M, *inter)],
                Op::GatedAct { inter, act } => vec![(Slot::Gu, inter * (1 + act.gated() as usize)), (Slot::M, *inter)],
                Op::Attn(a) if a.keys_alone => vec![(a.src, a.stride)],
                Op::Attn(a) => vec![(a.src, a.stride), (Slot::Qo, a.nq * a.d), (Slot::Att, a.nq * a.dv)],
                Op::GatherHeads { whole, .. } => vec![(Slot::Att, *whole)],
                Op::Rows { x, from, y, to, .. } => vec![(*x, *from), (*y, *to)],
                Op::Cols { from, from_row, to, to_row, .. } => vec![(*from, *from_row), (*to, *to_row)],
                Op::Blend { x, y, width, .. } => vec![(*x, *width), (*y, *width)],
                Op::LayerInput { at, dim, x, y, y_row, y_at, .. } => vec![(Slot::In, at + dim), (*x, *dim), (*y, (*y_row).max(y_at + dim))],
                _ => continue,
            };
            if let Some((s, n)) = needs.into_iter().find(|&(s, n)| self.width(s) < n) {
                return Some(format!("{op:?}: {n} values a row in {s:?}, which is {} wide", self.width(s)));
            }
        }
        None
    }

    /// The matrices held lossless at every level, of a model whose layers read a table by token (`layer_table`): the table, and the products of each layer's branch, its input's projection, its gate and the
    /// way back. They are a hundredth of the weights that are packed, and their rounding moves the scores more than that of the attention or of the feed-forwards does.
    pub(crate) fn lossless(&self) -> Vec<usize> {
        let Some(table) = self.layer_table() else { return Vec::new() };
        // (a layer's branch is its operations from the product of the kept embedding on)
        let branch = |ops: &'_ Vec<Op>| {
            ops.iter().position(|op| matches!(op, Op::Linear { x: Slot::Blk, .. })).map_or(Vec::new(), |i| ops[i..].iter().flat_map(Op::mats).collect())
        };
        std::iter::once(table).chain(self.layers.iter().flat_map(branch)).collect()
    }

    /// The most query heads, and the widest head, of any attention.
    fn heads(&self) -> (usize, usize) {
        let mut hd = (0, 0);
        for op in self.layers.iter().flatten() {
            if let Op::Attn(a) = op {
                hd = (hd.0.max(a.nq), hd.1.max(a.d));
            }
        }
        hd
    }
}

#[derive(Clone)]
pub struct Opts {
    pub ctx: usize,
    /// The rows a pass has at most, whoever they are of.
    pub chunk: usize,
    /// The most of them that are one sequence's (0: all): its chunk, by which its sliding windows' rings are made.
    pub part: usize,
    pub graph: bool,
    pub device: i32,
    pub layout: Option<Layout>,
}

impl Opts {
    /// The most rows of one sequence in a pass.
    pub fn part_rows(&self) -> usize {
        if self.part > 0 {
            self.part.min(self.chunk.max(1))
        } else {
            self.chunk.max(1)
        }
    }
}

/// How a small tensor is made from the values its checkpoint holds (bf16), as the operation reading it takes it: each result rounded to bf16, but a residual
/// gate's factors, fp32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SmallForm {
    /// `n` ones, no tensor read (a weightless norm's weight).
    Ones(usize),
    /// `n` zeros, bf16, no tensor read (a LayerNorm's bias where it has none: `Op::LayerNorm`).
    Zeros(usize),
    /// `n` times the value, fp32, no tensor read (a scaled residual's two factors as a gated residual's: `Op::GatedResidual` of 1 and the scale).
    Const(f32, usize),
    /// 1 + w (a centered norm's factors, as transformers adds them: `muse::plus_one`).
    PlusOne,
    /// A residual gate's two factors of its parameter (bf16 or fp32 as stored) at temperature T, in fp32 as transformers' fp32 gate makes them
    /// (`runtime::reference::residual_gate`): alpha, and beta.
    GateAlpha(f32),
    GateBeta(f32),
    /// Several tensors one after another, each as saved and all of one type: the small tensor's name lists them, `|` between them (a delta attention layer's
    /// three convolutions as the one its kernel reads).
    Joined,
    /// A compressed vocabulary the checkpoint holds (int32 [its length], the small tensor's name: Hunyuan's n-gram memory, `kinds::NgramForm::EngramNormed`) as
    /// `Op::NgramRows` reads one: int32 [n], n the model's vocabulary, a token past the tensor's length its own id.
    TokenMap(usize),
    /// The hash's numbers of such a memory (`kinds::Ngram`), int64 as `Op::NgramRows` reads them, its `hash`'s order: the multipliers (0; bounded by the largest
    /// id of the compressed vocabulary the small tensor's name is), the tables' sizes (1) and their offsets (2), which read no tensor.
    NgramHash(crate::runtime::kinds::Ngram, usize),
    /// A matrix of this many rows that the checkpoint stores transposed, [cols, rows] (bf16 or fp32), turned as it is read: fp32 [rows, cols], each value
    /// its own (`describe::Source::Transposed`: ERNIE's mixing projections).
    Turned(usize),
    /// A value residual's two factors of its layer's number v (a tensor of one value, bf16 or fp32 as stored: `kinds::Attn::v_res`), fp32 [2 n]: s =
    /// bf16(sigmoid(v)) n times, the block's input's, then 1 - s n times, the value source's (`Op::Blend`).
    Blend(usize),
    /// The normalized residual's two factors of a block's rate r (`kinds::Residual::Lerp`: a tensor [n], bf16 or fp32 as stored) and its scale s: fp32
    /// [2 n], 1 - a n times, the residual's norm's, then a, the block's normed output's, a = |r s| in fp32 (`Op::Blend` of the two in the residual).
    Lerp(f32, usize),
    /// A scale a channel of the values v of the tensors the small tensor's name lists (`|` between them; bf16 or fp32 as stored, one after another, n in
    /// all) as `Op::Blend` reads a value's factors with itself: fp32 [2 n], v f n times (its square where `square`), then n zeros (Dory's queries' scale,
    /// its gate's, its MLP's gate's and up's, its logits': `kinds::Attn::q_chan`, `Attn::gate_scale`, `Mlp::scales`, `Head::vocab_scale`).
    Chan {
        f: f32,
        square: bool,
        n: usize,
    },
    /// `Chan` (not squared) of n values held as a scale of each of `to` entries, `to` past n: fp32 [2 to], v f n times, zeros to `to`, then `to` zeros.
    /// The logits' scale of a vocabulary whose rows do not pack, the head padded to `to` (`lower::pack_ends`): the entries past the vocabulary, which
    /// are masked, are scaled by 0.
    ChanTo {
        f: f32,
        n: usize,
        to: usize,
    },
    /// A weightless L2 norm's weight as the RMS norm's (`kinds::NormKind::L2` on `Op::RmsNorm` at eps / n: x / sqrt(sum x^2 + eps) is the RMS norm's
    /// value times 1 / sqrt(n)): n times 1 / sqrt(n), bf16, no tensor read.
    L2(usize),
    /// A norm's weight w (bf16 as stored) times a factor, bf16(w f): a latent attention's normed latent scaled after its norm
    /// (`kinds::Mla::lora_scales`, LongCat-Flash's), the norm's output and every product of it linear in its weight. Exact where w f is a bf16 value
    /// (f a power of two), else rounded once.
    Scaled(f32),
    /// A learned scalar (a tensor of one value, bf16 or fp32 as stored) as `Op::Blend` reads a value's factors with itself: fp32 [2 n], the value n times, then
    /// n zeros (Inkling's dense MLP's `global_scale` on its output: `kinds::Mlp::out_scale`).
    Scalar(usize),
    /// Row `row` of a tensor of rows of `n` values (bf16 or fp32 as stored), as bf16: one of a block's queries of the normed depth mix (Inkling 2's
    /// `attn_res` queries, fp32 [3, hidden] on a full layer: `kinds::DepthMixP::queries`).
    Row(usize, usize),
    /// A residual gate's factor with no floor (`kinds::GateP::unfloored`, Ergo's) of its parameter (bf16 or fp32 as stored) at its temperature, in fp32 as the
    /// family's reader makes them (`runtime::reference::residual_gate_of`): beta = sigmoid(w), where `beta`, else alpha = sqrt(1 + beta) exp(-softplus(w) / 2).
    ResGate {
        beta: bool,
        temperature: f32,
        /// The gate the GGUF converter folded (`kinds::GateP::merged`): alpha the parameter as stored (fp32), beta 1.
        merged: bool,
    },
    /// A tensor of bf16 or fp32 values as bf16 (an fp32 one rounded once): a norm's weight the release stores fp32 where its operation reads bf16 (Ergo's).
    Rounded,
}

/// The layers one GPU runs of a model split across several (`split::Split`): layers `layers.0..layers.1`, the embedding where `first`, the final norm
/// and the LM head where `last`. One stage of the whole model is the model on one GPU.
#[derive(Clone, Copy, Debug)]
pub struct Stage {
    pub layers: (usize, usize),
    pub first: bool,
    pub last: bool,
}

impl Stage {
    pub fn whole(layers: usize) -> Stage {
        Stage { layers: (0, layers), first: true, last: true }
    }
}

impl Op {
    /// The matrices of a gated mix of the residual's streams: the down product's, the up product's and, before a layer's half, the inject product's.
    pub(crate) fn gated_mix(&self) -> Option<(usize, usize, Option<usize>)> {
        match *self {
            Op::StreamsPre { mix: StreamsMix::Gated { down, up, inject }, .. } => Some((down, up, Some(inject))),
            Op::StreamsHead { mix: HeadMix::Gated { down, up }, .. } => Some((down, up, None)),
            _ => None,
        }
    }

    /// The matrix the operation multiplies by, the ring it reads or writes, the state it carries.
    pub(crate) fn mats(&self) -> Vec<usize> {
        match *self {
            Op::Linear { w, .. } | Op::LinearAt { w, .. } | Op::GateUpSilu { w, .. } => vec![w],
            // (a matrix a group, one after another)
            Op::OGroupLora { w, in_f8: false, groups, .. } => (w..w + groups.max(1)).collect(),
            Op::MtpIn { front: MtpFront::Streams { embed, hidden }, .. } => vec![embed, hidden],
            Op::MtpIn { front: MtpFront::Joined { eh, .. }, .. } => vec![eh],
            Op::MtpIn { front: MtpFront::Block { markov: (e, h), .. }, .. } => vec![e, h],
            Op::MtpIn { front: MtpFront::Flash { pairs: Some(p), .. }, .. } => p.hidden.into_iter().chain([p.before, p.after]).collect(),
            Op::StreamsPre { mix: StreamsMix::Gated { down, up, inject }, .. } => vec![down, up, inject],
            Op::StreamsHead { mix: HeadMix::Gated { down, up }, .. } => vec![down, up],
            Op::NgramRows(x) => vec![x.table],
            Op::EmbedKeep { table, .. } => table.into_iter().collect(),
            Op::Mla(ref a) => match a.input {
                MlaIn::Fused { w } => vec![w, a.q_b, a.o],
                MlaIn::Apart { q_a, kv_a } => vec![q_a, kv_a, a.q_b, a.o],
                MlaIn::Direct { kv_a } => vec![kv_a, a.q_b, a.o],
                MlaIn::Borrowed { .. } => vec![a.q_b, a.o],
            },
            _ => Vec::new(),
        }
    }

    fn rings(&self) -> Vec<usize> {
        match *self {
            Op::Attn(ref a) => vec![a.ring],
            Op::IdxMean { keys, pools, .. } => vec![keys, pools],
            Op::IdxRegions(ref x) => vec![x.keys, x.sums],
            Op::IdxDash(ref x) => vec![x.keys, x.sums],
            Op::IdxPick(IdxPick { keys: IdxKeys::Dash { ring, keys, .. }, .. }) => vec![ring, keys],
            Op::Mla(ref a) => a.ring_ids(),
            Op::CompKv { ring, .. } => vec![ring],
            Op::CompAttn { ring, cache, .. } => std::iter::once(ring).chain(cache).collect(),
            Op::Compress { cache, raw, .. } => std::iter::once(cache).chain(raw).collect(),
            Op::IdxKeys { raw, keys, .. } => vec![raw, keys],
            Op::IdxPick(IdxPick {
                keys: IdxKeys::Entries(r) | IdxKeys::Pools(r) | IdxKeys::BlockMax { ring: r, .. } | IdxKeys::Regions { ring: r, .. },
                ..
            }) => vec![r],
            _ => Vec::new(),
        }
    }

    /// The operation with its one state at `to` in the place of its own (a looped run's later pass: a state of its own, `lower::looped_passes`); None where
    /// it carries no state or more than one.
    pub(super) fn with_state(&self, to: usize) -> Option<Op> {
        let mut op = self.clone();
        match &mut op {
            Op::GdnConv { state, .. }
            | Op::GdnDelta { state, .. }
            | Op::MambaConv { state, .. }
            | Op::MambaScan { state, .. }
            | Op::ShortConv { state, .. }
            | Op::ConvRes { state, .. }
            | Op::ConvDyn { state, .. }
            | Op::KdaConv { state, .. }
            | Op::KdaDelta { state, .. } => *state = to,
            _ => return None,
        }
        Some(op)
    }

    fn states(&self) -> Vec<usize> {
        match *self {
            Op::GdnConv { state, .. }
            | Op::GdnDelta { state, .. }
            | Op::MambaConv { state, .. }
            | Op::MambaScan { state, .. }
            | Op::ShortConv { state, .. }
            | Op::ConvRes { state, .. }
            | Op::ConvDyn { state, .. } => vec![state],
            Op::Compress { state, .. } => vec![state, state + 1],
            Op::KdaConv { state, .. } | Op::KdaDelta { state, .. } => vec![state],
            Op::NgramRows(x) => vec![x.hist],
            Op::NgramAdd(x) => x.conv.map(|c| c.state).into_iter().collect(),
            _ => Vec::new(),
        }
    }
}

impl ModelDesc {
    /// The matrices a stage multiplies by (its layers', the embedding where it is the first, the head and post projection where the last).
    fn wanted(&self, st: &Stage) -> Vec<bool> {
        let mut w = vec![false; self.mats.len().max(self.lm + 1).max(self.embed + 1)];
        for op in self.layers[st.layers.0..st.layers.1].iter().flatten().chain(st.first.then_some(&self.first)).chain(&self.context) {
            for k in op.mats() {
                w[k] = true;
            }
        }
        if st.first {
            w[self.embed] = true;
        }
        if st.last {
            w[self.lm] = true;
            if let Some(p) = self.post {
                w[p] = true;
            }
        }
        w
    }

    /// The description as stage `st` runs it, from one lowered for the whole model: its experts' blocks numbered as a stage's loader reads them (`Op::Moe`'s block k
    /// the stage's k-th, the blocks of its layers alone), the operations of the other stages' layers kept as they are (never run here). A bank's block
    /// (`MoeOp::bank`) is numbered alike; one of another stage is no block here (`usize::MAX`: the executor refuses it by name).
    pub(super) fn staged(mut self, st: &Stage) -> ModelDesc {
        let before = self.layers[..st.layers.0].iter().flatten().filter(|op| matches!(op, Op::Moe(_))).count();
        let mut k = 0;
        for op in self.layers[st.layers.0..st.layers.1].iter_mut().flatten() {
            if let Op::Moe(m) = op {
                m.block = k;
                m.bank = m.bank.map(|j| j.checked_sub(before).filter(|&j| j < k).unwrap_or(usize::MAX));
                k += 1;
            }
        }
        self
    }
}

impl Default for Opts {
    fn default() -> Opts {
        Opts { ctx: 8192, chunk: 1024, part: 0, graph: true, device: 0, layout: None }
    }
}

/// The head's rows as `Dyn::head_out` reads them: each row's greedy token and its logit, and the rows' logits.
pub type HeadOut = (Vec<(u32, f32)>, Vec<f32>);

/// One mixture-of-experts call as `Dyn::trace_routes` records it: its layer, the experts a row takes (k), its rows' experts ([rows, k]) and its
/// router's input rows (bf16, [rows, the input's width]).
pub type Routes = (usize, usize, Vec<i64>, Vec<u16>);

/// One discrete choice a pass made for one row, as `Dyn::trace_row_routes` keeps it: its layer, its kind, what was chosen (a router's experts in its order; an
/// indexer's pools, ascending) and what it was chosen from (the router's input row, bf16; the scores of the pools the row could pick, f32).
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub layer: usize,
    pub kind: ChoiceKind,
    pub chosen: Vec<i64>,
    pub from: ChoiceFrom,
}

/// A discrete choice's kind, in the order a layer makes them: its attention's indexer picks pools before its experts are routed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChoiceKind {
    Pick,
    Route,
}

/// What a choice was made from (`Choice::from`).
#[derive(Clone, Debug, PartialEq)]
pub enum ChoiceFrom {
    Router(Vec<u16>),
    Scores(Vec<f32>),
}

/// A row's choice as `Dyn::trace_row_routes` keeps it, shared by every check that takes the row's history.
pub type RowRoute = std::rc::Rc<Choice>;

/// A draft model to give `Dyn::new`: its directory (bf16, packed here), its description, and its tokens a round; `experts` reads its blocks of experts
/// (`Op::Moe`'s) where it has any. A draft head of the model itself (its description begins with `Op::MtpIn`: the model's MTP layers, `lower::draft_head`)
/// is packed at the model's layout, its keys and values in rings after the model's, its LM head and embedding the model's own (named, not loaded twice).
pub struct DraftSpec<'a> {
    pub dir: &'a Path,
    pub desc: ModelDesc,
    pub k: usize,
    pub experts: Option<&'a Experts<'a>>,
}

/// A description's weights on the GPU and its activations (`rows` rows each), its logits and picks (`out` rows).
struct Part {
    d: ModelDesc,
    mats: Vec<Mat>,
    /// The FP8 matrices (`Op::F8Lin`'s), as the family's loader made them.
    f8: Vec<crate::f8::F8Mat>,
    /// The mixture-of-experts layers' blocks (`Op::Moe`'s), as the family's loader made them.
    moe: Vec<Box<dyn MoeBlock>>,
    small: Vec<Buf>,
    /// Each small tensor's fp32 block scales where it is released in FP8 (its values then its E4M3 codes' in bf16, exact: `f8_small`); None: as read.
    small_sc: Vec<Option<Buf>>,
    /// The layers whose matrices are in the computer's memory (src/dense_ram.rs).
    ram: Option<crate::dense_ram::DenseRam>,
    /// The tables read by rows held on the host (`ModelDesc::host`, src/dynamic/tables.rs), by matrix.
    host: Vec<(usize, tables::HostTable)>,
    /// The bf16 values the checkpoint holds of the gated mixes' matrices, by matrix, from the load to `Dyn::hold_mixes`, which takes them (`mix_values`).
    mixes: std::collections::BTreeMap<usize, Vec<u16>>,
    slots: Vec<Buf>,
    logits: LogitRows,
    tok: Buf,
    val: Buf,
    /// The stages its layers run as, by a pass's rows (src/dynamic/fuse.rs).
    plans: fuse::Plans,
}

impl Part {
    fn slot(&self, s: Slot) -> u64 {
        self.slots[s as usize].ptr
    }

    /// What `v` reads for `n` tokens: Mix's row in place for one token where it is a part of a fused product, else its slot.
    fn view(&self, v: View, n: usize) -> u64 {
        match v.at {
            Some(at) if n == 1 => self.slot(Slot::Mix) + (at * 2) as u64,
            _ => self.slot(v.slot),
        }
    }

    /// The matrices `down`, `up` and `inject` of a gated mix, where each is whole: packs, and an inject matrix in bf16.
    fn mix_mats(&self, down: usize, up: usize, inject: Option<usize>) -> Option<crate::mix_parts::Mats<'_>> {
        let whole = |w: usize| match &self.mats[w] {
            Mat::Packed(b) if b.tp_rows == 0 => Some(&b.pack),
            _ => None,
        };
        let inject = match inject.map(|w| &self.mats[w]) {
            None => 0,
            Some(Mat::Dense(b, ..)) => b.ptr,
            Some(_) => return None,
        };
        Some(crate::mix_parts::Mats { down: whole(down)?, up: whole(up)?, inject, d: self.d.hidden, streams: self.d.streams() })
    }

    /// Small tensor `i`'s fp32 block scales where it is released in FP8, else 0 (a kernel's null: the values as they are).
    fn scales(&self, i: usize) -> u64 {
        self.small_sc.get(i).and_then(Option::as_ref).map_or(0, |b| b.ptr)
    }

    fn bytes(&self) -> usize {
        self.mats.iter().map(Mat::bytes).sum::<usize>()
            + self.f8.iter().map(|m| m.bytes).sum::<usize>()
            + self.small.iter().map(|b| b.bytes).sum::<usize>()
            + self.small_sc.iter().flatten().map(|b| b.bytes).sum::<usize>()
            + self.moe.iter().map(|b| b.bytes()).sum::<usize>()
            + self.ram.as_ref().map_or(0, |r| r.bytes().0)
            + self.of_layers().filter_map(|p| p.unpacked.get()).map(|b| b.bytes).sum::<usize>()
    }

    /// The packed matrices of the layers: the model's own but for its embedding and its LM head, and the two of each shared expert, which its block holds. Not the routed experts'.
    fn of_layers(&self) -> impl Iterator<Item = &PackBuf> {
        let own = self.mats.iter().enumerate().filter(|(k, _)| *k != self.d.embed && *k != self.d.lm).filter_map(|(_, w)| w.packed_opt());
        own.chain(self.moe.iter().filter_map(|b| b.shared()).flat_map(|sx| [&sx.up, &sx.down]))
    }

    /// The part's weights as loaded by the family's own loader, with its activations and outputs.
    fn from_loaded(d: ModelDesc, l: Loaded, rows: usize, out: usize) -> Result<Part> {
        // (zeroed: a stage after the first warms its graph up, and hands its slots over, before its own layers have written every one of them)
        let slots: Vec<Buf> = d.widths.iter().map(|&w| Buf::zeroed(w.max(1) * rows * 2)).collect::<Result<_>>()?;
        let logits = LogitRows::new(d.vocab, out)?;
        let (tok, val) = (Buf::zeroed(4 * out)?, Buf::zeroed(4 * out)?);
        let mut small_sc = l.small_sc;
        small_sc.resize_with(l.small.len(), || None);
        let plans = fuse::Plans::new(l.mats.iter().map(Mat::fused).collect());
        Ok(Part { d, mats: l.mats, f8: l.f8, moe: l.moe, small: l.small, small_sc, ram: l.ram, host: l.host, mixes: l.mixes, slots, logits, tok, val, plans })
    }
}

/// Where a stage's packed matrices are held beyond its GPU's own memory. `across`: every layer across the thread's group of GPUs where it has one
/// (src/dynamic/tp.rs), this GPU holding its slice of the rows of each matrix big enough to slice (a Hub-format directory's, packed here). `ram`: the layers
/// whose packed matrices are in the computer's memory, copied into one slot on the GPU before each runs (src/dense_ram.rs). `hi`: the layout of the attention
/// blocks' own matrices and the LM head, the others' the stage's or their parts' (Ibis's server's `--hi`). `embed`: the token embedding on the
/// GPU, lossless at every level, where the description reads it by rows on the host (`ModelDesc::host`) and the plan has the room (`LoadPlan::embed`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Placing {
    pub across: bool,
    pub ram: crate::dense_ram::Placer,
    pub hi: Option<Layout>,
    pub embed: bool,
    /// The per-layer inputs' table on the GPU, as `embed` is (`ModelDesc::layer_table`, `LoadPlan::layered`).
    pub layered: bool,
    /// What is at no level of its own in the family's table, where the plan has it at another (`LoadPlan::rest`). Not of a saved directory, which says its own.
    pub rest: Option<Parts>,
}

/// The layouts of the parts of the model in `dir` at `layout`, where they are not all that one, and what each of its tensors is a part of: the table a saved directory says it was made by
/// (`Parts::of_save`), before any other, for the matrices it keeps in bf16 are packed here and belong at the levels of its packs; else the family's (`Parts::of`) where the model has routed
/// experts, whether or not a stage of it has any, with the attention and the LM head at `placing.hi` where it says one.
fn apart(dir: &Path, m: &ModelConfig, layout: Layout, placing: &Placing) -> Result<Option<(Parts, std::collections::BTreeMap<String, ModelPart>)>> {
    let saved = stored(dir)?;
    let said = match &saved {
        Some((level, manifest)) => Parts::of_save(manifest, *level).map_err(|e| e.context(dir.display()))?,
        None => None,
    };
    let of = |experts: bool| {
        let p = said.unwrap_or_else(|| match (m.family(), &saved) {
            (Some(f), Some(_)) => Parts::silent(f, experts, layout),
            (Some(f), None) => placing.rest.unwrap_or_else(|| Parts::of(f, experts, layout)),
            (None, _) => Parts::all(layout),
        });
        placing.hi.map_or(p, |hi| p.with(ModelPart::Attention, hi).with(ModelPart::Head, hi))
    };
    if of(true).one() == Some(layout) {
        return Ok(None);
    }
    if placing.hi.is_some() && saved.is_some() {
        return err(format!("{}: a saved directory's matrices are at its saved layout, not a second one", dir.display()));
    }
    let d = crate::runtime::describe::describe_dir_of(dir, m)?.0;
    Ok(Some((of(!d.routed_experts().is_empty()), d.parts())))
}

/// The layout of each of `d`'s matrices: its part's in `parts` (`of`: `Described::parts` of the same model).
pub fn layouts_of(d: &ModelDesc, parts: &Parts, of: &std::collections::BTreeMap<String, ModelPart>) -> Vec<Layout> {
    d.mats.iter().map(|it| parts.at(crate::parts::of_members(of, &it.members))).collect()
}

/// The matrices of the saved directory `dir` that the loader packs itself, since the save keeps them in bf16 (no product of a block: the mixers of residual streams, an attention's indexer's
/// product), its draft head's too, each with the layout it is then in: what `load_part` makes of them (`apart`, `host_pack`), told without a GPU. Not those held as saved (`held_as_saved`) or
/// on the host.
pub(crate) fn packed_as_loaded(dir: &Path, m: &ModelConfig) -> Result<Vec<(Item, Layout)>> {
    let Some((level, _)) = stored(dir)? else { return Ok(Vec::new()) };
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
    let max_pos = m.shared.max_position_embeddings.unwrap_or(4096);
    let model = split::lowered_described(&kinds, m.layers().unwrap_or(0), max_pos).map_err(|e| e.context(&label))?;
    let head = split::lowered_head(&kinds, max_pos).map_err(|e| e.context(&label))?;
    let table = apart(dir, m, level, &Placing::default())?;
    let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
    let rows_of = |n: &str| ck.get(n).and_then(|(_, t)| t.shape.first().map(|&r| r as usize));
    let packed = |it: &Item| ck.get(&format!("{}.glyd_data", it.members[0].trim_end_matches(".weight"))).is_some();
    let mut kept: Vec<(Item, Layout)> = Vec::new();
    for d in [Some(model), head].into_iter().flatten() {
        let own = table.as_ref().map_or(Vec::new(), |(parts, of)| layouts_of(&d, parts, of));
        let lossless = d.lossless();
        for (k, it) in d.mats.iter().enumerate() {
            // (the head reads the model's embedding and LM head too)
            if tables::on_host(&d, k) || packed(it) || held_as_saved(&d, k, &rows_of) || kept.iter().any(|x| x.0.members == it.members) {
                continue;
            }
            kept.push((it.clone(), if lossless.contains(&k) { Layout::Tiered } else { own.get(k).copied().unwrap_or(level) }));
        }
    }
    Ok(kept)
}

/// What reads a description's blocks of experts (`Op::Moe`'s, in its order) from its checkpoint, the matrices' layout given.
pub type Experts<'a> = dyn Fn(&Checkpoint, Layout) -> Result<Vec<Box<dyn MoeBlock>>> + 'a;

/// The first matrix the description's operations, embedding or head use that it does not name (None: the executor's loader can read every one).
fn unnamed(d: &ModelDesc) -> Option<usize> {
    std::iter::once(&d.first).chain(d.layers.iter().flatten()).flat_map(Op::mats).chain([d.embed, d.lm]).find(|&k| k >= d.mats.len())
}

/// The checkpoint's tensors of the matrices layer `l`'s operations multiply by (`ModelDesc::mats`' members; a fused product's zero rows are none): what the
/// executor's loader keeps in the computer's memory for a layer there (`Placing::ram`), each one it packs (the planner's test holds its figures to them).
#[cfg(test)]
pub(crate) fn layer_tensors(d: &ModelDesc, l: usize) -> Vec<String> {
    d.layers[l].iter().flat_map(Op::mats).filter_map(|k| d.mats.get(k)).flat_map(|it| it.members.iter().filter(|m| !m.is_empty()).cloned()).collect()
}

/// Whether matrix `k` of `d` is held as saved (bf16), not packed: a table an operation reads by row (`Op::NgramRows`), or a shape the library does not pack
/// (columns not a multiple of 16, or a member's rows, `rows_of` it where the checkpoint holds it, not a multiple of 64: a save keeps such a merge as its parts;
/// an item padded with zero rows is one matrix of its own rows, whatever its members').
pub(crate) fn held_as_saved(d: &ModelDesc, k: usize, rows_of: &dyn Fn(&str) -> Option<usize>) -> bool {
    let it = &d.mats[k];
    let padded = it.members.last().is_some_and(|m| m == crate::weights::ZERO_ROWS);
    !it.cols.is_multiple_of(16)
        || if padded { !it.rows.is_multiple_of(64) } else { it.members.iter().any(|m| rows_of(m).is_some_and(|r| r == 0 || !r.is_multiple_of(64))) }
        || d.layers.iter().flatten().any(|op| matches!(op, Op::NgramRows(x) if x.table == k))
        // (a block draft model's tables of pairs, read by row)
        || matches!(d.first, Op::MtpIn { front: MtpFront::Flash { pairs: Some(p), .. }, .. } if [p.before, p.after].contains(&k))
}

/// The matrices of `d` the loader packs, of a checkpoint of the tensors `table`: not those held as saved, nor the tables read by rows on the host.
pub(crate) fn packed_mats<'a>(d: &'a ModelDesc, table: &crate::sizes::Table) -> Vec<&'a Item> {
    let rows: std::collections::HashMap<&str, usize> = table.rows.iter().filter_map(|r| Some((r.name.as_str(), *r.shape.first()? as usize))).collect();
    let packed = |k: usize| !held_as_saved(d, k, &|n| rows.get(n).copied()) && !tables::on_host(d, k);
    (0..d.mats.len()).filter(|&k| packed(k)).map(|k| &d.mats[k]).collect()
}

/// The small tensors whose operations take them released in FP8 with fp32 block scales (`Part::scales`): a latent attention's kv_b_proj and its indexer's
/// products (`MlaOp::f8_small`).
fn f8_small(d: &ModelDesc) -> Vec<usize> {
    d.layers.iter().flatten().flat_map(|op| if let Op::Mla(a) = op { a.f8_small() } else { Vec::new() }).collect()
}

/// The small tensors an operation reads in fp32 (the gated delta rule's A_log; the Kimi delta rule's A_log and dt_bias; the mHC streams' mix's base and
/// scale, and its projection where the streams round once; streams that do not mix, and the hyper-head that joins them; the hyper-head's three where the
/// streams round once; an attention's heads' mix's factors; a compressed attention's sinks and its compressor's pooling bias; a latent attention's sinks
/// and its indexer's groups; the head's correction's ranges and factors): a bf16 one is widened.
fn read_f32(d: &ModelDesc) -> Vec<usize> {
    // (streams that do not mix: their projection too, and the hyper-head's three that collapse them, each fp32 as the kernels read them rounded once)
    let apart = d.layers.iter().flatten().any(|op| matches!(op, Op::StreamsPre { mix: StreamsMix::Apart { .. }, .. }));
    d.layers
        .iter()
        .flatten()
        .flat_map(|op| match *op {
            Op::GdnDelta { a_log, .. } => vec![a_log],
            Op::KdaDelta { a_log, dt_bias, .. } => vec![a_log, dt_bias],
            // (the streams' projection too where they round once: fp32 as the release's, `KernRes::pre`; a matrix turned as it is read is fp32 already)
            Op::StreamsPre { mix: StreamsMix::Hc { f, base, scale } | StreamsMix::HcOutside { f, base, scale }, round: Rounding::Once, .. } => {
                vec![f, base, scale]
            }
            Op::StreamsPre {
                mix: StreamsMix::Hc { base, scale, .. } | StreamsMix::HcOutside { base, scale, .. } | StreamsMix::HcLagged { base, scale, .. },
                ..
            } => vec![base, scale],
            Op::StreamsPre { mix: StreamsMix::Apart { f, base, scale, .. }, .. } => vec![f, base, scale],
            Op::StreamsHead { mix: HeadMix::Weighted(w) | HeadMix::WeightedOutside(w), round, .. } if apart || round == Rounding::Once => w.to_vec(),
            Op::StreamsHead { mix: HeadMix::Weighted([_, base, scale]) | HeadMix::WeightedOutside([_, base, scale]), .. } => vec![base, scale],
            Op::HeadMix { u, v, .. } => vec![u, v],
            // (a latent attention's sinks: a logit a head beside the scores, fp32; Hunyuan's groups' products of a key, position term and norm, fp32 as
            // released; ERNIE's heads' mix's factors)
            Op::Mla(ref a) => {
                let groups = a.indexer.as_ref().and_then(|x| x.groups.map(|g| [g.value, x.gate, x.ape, g.norm]));
                a.sinks.into_iter().chain(groups.into_iter().flatten()).chain(a.f32_small()).collect()
            }
            // (Hunyuan's n-gram memory: its rows' norms, the queries' and keys' norms, the biases, the value's weight and the streams' scales, fp32 as its readers
            // take them)
            Op::NgramRows(x) => x.norm.into_iter().collect(),
            Op::NgramAdd(x) => x.normed.map_or(Vec::new(), |nm| vec![x.q, x.k, nm.bias, nm.gamma, nm.scale]),
            Op::CompAttn { sink, .. } => vec![sink],
            Op::Compress { ape, .. } => vec![ape],
            // (each expert's output norm's weights, a row an expert, fp32 as the sum's kernel reads them: Ergo's)
            Op::Moe(MoeOp { out_norm: Some((w, _)), .. }) => vec![w],
            _ => Vec::new(),
        })
        .chain(d.correction)
        .collect()
}

/// The small tensors an operation reads as saved in the type its own flag says (fp32 where true, else bf16: the Kimi delta attention's convolutions and gated
/// norm, which a release holds in either): a tensor of the other type is refused.
fn read_typed(d: &ModelDesc) -> Vec<(usize, bool)> {
    d.layers
        .iter()
        .flatten()
        .filter_map(|op| match *op {
            Op::KdaConv { w, w32, .. } | Op::KdaOut { w, w32, .. } => Some((w, w32)),
            _ => None,
        })
        .collect()
}

/// The values a small tensor's operation reads of it at least, where the operation says (a shorter tensor would be read past its end on the GPU; a longer one
/// is read in its first values, as a release's A_log of more heads than the model has): the Kimi delta rule's A_log a head and dt_bias a channel, its gated
/// norm a head's channels (a head's channels: the recurrence's state holds heads x channels x channels fp32), its convolutions' taps a channel (the row's own
/// and the state's, bf16); a latent attention's scales by position and the norm of the layer's input its indexer's queries read (Mistral Large's).
fn read_at_least(d: &ModelDesc) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for ops in &d.layers {
        let kd = ops
            .iter()
            .find_map(|op| match *op {
                Op::KdaDelta { state, heads, .. } => Some((d.states.get(state).copied().unwrap_or(0) / (4 * heads.max(1))).isqrt()),
                _ => None,
            })
            .unwrap_or(0);
        for op in ops {
            match *op {
                Op::KdaDelta { a_log, dt_bias, heads, .. } => v.extend([(a_log, heads), (dt_bias, heads * kd)]),
                Op::KdaConv { w, state, c, .. } => v.push((w, c + d.states.get(state).map_or(0, |b| b / 2))),
                Op::KdaOut { w, .. } => v.push((w, kd)),
                Op::ShortConv { w, d, taps, .. } => v.push((w, d * taps)),
                Op::ConvRes { w, d, taps, .. } | Op::ConvDyn { w, d, taps, .. } => v.push((w, d * taps)),
                Op::HeadClip { w: Some(w), heads, dim, .. } => v.push((w, heads * dim)),
                // (a block draft model's convolutions: a weight a tap and a value of the state, both sides' in one tensor)
                Op::BlockConv { conv, base, .. } => v.push((base, 2 * conv.taps * d.hidden)),
                // (a latent attention's queries' scale by position, a value a head; its indexer's, a value an index head, and the weight and bias of the
                // norm its queries read the layer's input through, as wide as the model)
                Op::Mla(ref a) => {
                    v.extend(a.pos_scale.into_iter().flat_map(|(s, b)| [(s, a.heads), (b, a.heads)]));
                    if let Some(x) = &a.indexer {
                        v.extend(x.pos_scale.then_some([(x.scale_s, x.pick.heads), (x.scale_b, x.pick.heads)]).into_iter().flatten());
                        v.extend(x.q_in.map(|_| [(x.q_norm, d.hidden), (x.q_bias, d.hidden)]).into_iter().flatten());
                    }
                }
                _ => {}
            }
        }
    }
    v
}

/// The small tensors an operation reads in fp32 with the values the model's dtype holds (the silu-gated norm's weight, `Op::GatedNorm` not `sigmoid`, as vLLM
/// holds it): an fp32 one rounded to bf16, kept four bytes wide; a bf16 one widened.
fn read_f32_as_bf16(d: &ModelDesc) -> Vec<usize> {
    d.layers.iter().flatten().filter_map(|op| if let Op::GatedNorm { w, sigmoid: false, .. } = op { Some(*w) } else { None }).collect()
}

/// cos and sin [positions, pairs] as `rotary` makes them, each angle (fp32) through f64 trig and rounded to fp32 then bf16 (`Rope::trig64`).
fn rotary64(theta: f64, dim: usize, pairs: usize, max_pos: usize) -> (Vec<u16>, Vec<u16>) {
    let inv: Vec<f32> = (0..pairs).map(|i| 1.0f32 / (theta as f32).powf((2 * i) as f32 / dim as f32)).collect();
    let (mut c, mut s) = (Vec::with_capacity(max_pos * pairs), Vec::with_capacity(max_pos * pairs));
    for p in 0..max_pos {
        for &f in &inv {
            let (s_, c_) = ((p as f32 * f) as f64).sin_cos();
            c.push(crate::weights::bf16_bits(c_ as f32));
            s.push(crate::weights::bf16_bits(s_ as f32));
        }
    }
    (c, s)
}

/// cos and sin [positions, pairs] of a scaled rotary: each angle the position times the pair's own frequency `inv` (fp32), through f64 trig, times the factor
/// `af`, to bf16: the arithmetic of the reference's rope (`runtime::reference::rope`, transformers' cos and sin times its attention factor).
fn rotary_scaled(inv: &[f32], af: f32, max_pos: usize) -> (Vec<u16>, Vec<u16>) {
    let (mut c, mut s) = (Vec::with_capacity(max_pos * inv.len()), Vec::with_capacity(max_pos * inv.len()));
    for p in 0..max_pos {
        for &f in inv {
            let (s_, c_) = ((p as f32 * f) as f64).sin_cos();
            c.push(crate::weights::bf16_bits(c_ as f32 * af));
            s.push(crate::weights::bf16_bits(s_ as f32 * af));
        }
    }
    (c, s)
}

/// A matrix stored transposed, `v` [cols, rows] by rows, turned: [rows, cols] by rows (`SmallForm::Turned`); None where `v` is not whole rows of `rows`.
pub(crate) fn turned(v: &[f32], rows: usize) -> Option<Vec<f32>> {
    if rows == 0 || !v.len().is_multiple_of(rows) {
        return None;
    }
    let cols = v.len() / rows;
    Some((0..rows).flat_map(|i| (0..cols).map(move |j| v[j * rows + i])).collect())
}

/// A rotary's learned frequencies (`Rope::learned`): each of `inv` times the exponential of its value of the checkpoint's bf16 tensor `name`, in fp32, as
/// the kind's reference makes them (`runtime::reference::mla::step_with`).
fn learned_freqs(ck: &Checkpoint, name: &str, inv: &[f32]) -> Result<Vec<f32>> {
    use crate::runtime::reference::Libm;
    let (_, t) = ck.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
    let b = ck.read(name).map_err(|e| Error(format!("{name}: {e}")))?;
    if t.dtype != "BF16" || b.len() != inv.len() * 2 {
        return err(format!("{name}: {} of {} bytes, where a rotary of {} angles reads a bf16 factor an angle", t.dtype, b.len(), inv.len()));
    }
    let alpha = b.as_chunks::<2>().0.iter().map(|x| f32::from_bits((u16::from_le_bytes(*x) as u32) << 16));
    Ok(inv.iter().zip(alpha).map(|(&f, a)| f * a.lexp()).collect())
}

/// Whether form `f` makes fp32 values (a residual gate's factors, a matrix turned), not bf16.
fn form_f32(f: SmallForm) -> bool {
    matches!(
        f,
        SmallForm::GateAlpha(_)
            | SmallForm::GateBeta(_)
            | SmallForm::ResGate { .. }
            | SmallForm::Const(..)
            | SmallForm::Turned(_)
            | SmallForm::Blend(_)
            | SmallForm::Lerp(..)
            | SmallForm::Chan { .. }
            | SmallForm::ChanTo { .. }
            | SmallForm::Scalar(_)
    )
}

/// Small tensor `name` made in form `f` from its checkpoint's values (bf16; a residual gate's parameter bf16 or fp32): its bytes, bf16 words or, where the
/// form makes fp32 values (`form_f32`), fp32 ones; a compressed vocabulary's (`SmallForm::TokenMap`) int32 words and its hash's (`SmallForm::NgramHash`)
/// int64 ones.
fn small_of(ck: &Checkpoint, name: &str, f: SmallForm) -> Result<Vec<u8>> {
    match f {
        SmallForm::TokenMap(n) => {
            let map = token_map(ck, name, n)?;
            let all: Vec<i32> = map.iter().copied().chain(map.len() as i32..n as i32).collect();
            return Ok(crate::weights::as_bytes(&all).to_vec());
        }
        SmallForm::NgramHash(g, part) => {
            use crate::runtime::reference::ngram as r;
            let v: Vec<u64> = match part {
                0 => {
                    let largest = token_map(ck, name, g.vocab)?.into_iter().max().unwrap_or(0) as usize;
                    r::multipliers_over(&g, largest + 1)?
                }
                1 => r::tables(&g).0,
                2 => r::tables(&g).1,
                _ => return err(format!("{name}: part {part} of an n-gram hash's three")),
            };
            return Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect());
        }
        _ => {}
    }
    let one = |name: &str| -> Result<Vec<f32>> {
        let (_, t) = ck.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
        let b = ck.read(name).map_err(|e| Error(format!("{name}: {e}")))?;
        match t.dtype.as_str() {
            "BF16" => Ok(b.as_chunks::<2>().0.iter().map(|x| f32::from_bits((u16::from_le_bytes(*x) as u32) << 16)).collect()),
            "F32" if form_f32(f) || matches!(f, SmallForm::Row(..) | SmallForm::Rounded) => {
                Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
            }
            // (an encoder's norm released in fp16: rounded to the bf16 its operation reads)
            "F16" if matches!(f, SmallForm::Rounded) => Ok(b.as_chunks::<2>().0.iter().map(|x| crate::gguf::f16_to_f32(u16::from_le_bytes(*x))).collect()),
            d => err(format!("{name}: {d}, where {} is read", if form_f32(f) { "bf16 or fp32" } else { "bf16" })),
        }
    };
    let vals = || one(name);
    let v = match f {
        SmallForm::Ones(n) => vec![1.0; n],
        SmallForm::Zeros(n) => vec![0.0; n],
        SmallForm::Const(c, n) => vec![c; n],
        SmallForm::PlusOne => crate::muse::plus_one(&vals()?),
        SmallForm::GateAlpha(t) => crate::runtime::reference::residual_gate(&vals()?, t).0,
        SmallForm::GateBeta(t) => crate::runtime::reference::residual_gate(&vals()?, t).1,
        SmallForm::ResGate { beta, temperature, merged } => {
            let (a, b) = crate::runtime::reference::residual_gate_of(&vals()?, crate::runtime::kinds::GateP { temperature, unfloored: true, merged });
            if beta {
                b
            } else {
                a
            }
        }
        SmallForm::Rounded => vals()?,
        SmallForm::Joined => return err(format!("{name}: several tensors as one are read as saved, not made from their values")),
        SmallForm::TokenMap(_) | SmallForm::NgramHash(..) => unreachable!("made above"),
        SmallForm::Turned(rows) => turned(&vals()?, rows).ok_or_else(|| Error(format!("{name}: stored transposed, and its values are not {rows} a row")))?,
        SmallForm::Blend(n) => match vals()?[..] {
            [v] => {
                let s = crate::runtime::reference::bf16(crate::runtime::reference::sigmoid(v));
                [vec![s; n], vec![1.0 - s; n]].concat()
            }
            ref v => return err(format!("{name}: {} values, where a value residual's number is one a layer", v.len())),
        },
        SmallForm::Lerp(scale, n) => {
            let r = vals()?;
            if r.len() != n {
                return err(format!("{name}: {} values, where the normalized residual's rate is one a channel of {n}", r.len()));
            }
            let a: Vec<f32> = r.iter().map(|&x| (x * scale).abs()).collect();
            a.iter().map(|a| 1.0 - a).chain(a.iter().copied()).collect()
        }
        SmallForm::Chan { f: k, square, n } => {
            let v: Vec<f32> = name.split('|').map(one).collect::<Result<Vec<_>>>()?.concat();
            if v.len() != n {
                return err(format!("{name}: {} values, where a scale a channel of {n} is read", v.len()));
            }
            let s = v.iter().map(|&x| if square { (x * k) * (x * k) } else { x * k });
            s.chain(std::iter::repeat_n(0.0, n)).collect()
        }
        SmallForm::ChanTo { f: k, n, to } => {
            let v: Vec<f32> = name.split('|').map(one).collect::<Result<Vec<_>>>()?.concat();
            if v.len() != n || to < n {
                return err(format!("{name}: {} values, where a scale of each of {n} entries, held as {to}, is read", v.len()));
            }
            v.iter().map(|&x| x * k).chain(std::iter::repeat_n(0.0, 2 * to - n)).collect()
        }
        SmallForm::L2(n) => vec![1.0 / (n as f32).sqrt(); n],
        SmallForm::Scaled(k) => vals()?.iter().map(|&x| x * k).collect(),
        SmallForm::Scalar(n) => match vals()?[..] {
            [v] => [vec![v; n], vec![0.0; n]].concat(),
            ref v => return err(format!("{name}: {} values, where a learned scalar is one", v.len())),
        },
        SmallForm::Row(row, n) => {
            let v = vals()?;
            if n == 0 || v.len() % n != 0 || row >= v.len() / n {
                return err(format!("{name}: {} values, where row {row} of rows of {n} is read", v.len()));
            }
            v[row * n..(row + 1) * n].to_vec()
        }
    };
    let bf16: Vec<u16> = if form_f32(f) { Vec::new() } else { v.iter().map(|&x| crate::weights::bf16_bits(x)).collect() };
    Ok(if form_f32(f) { crate::weights::as_bytes(&v) } else { crate::weights::as_bytes(&bf16) }.to_vec())
}

/// The compressed vocabulary checkpoint tensor `name` holds (int32 [its length]), as the CPU reference takes one (`reference::ngram::step`): one id at least, as
/// many as the model's `vocab` tokens at most, none negative.
fn token_map(ck: &Checkpoint, name: &str, vocab: usize) -> Result<Vec<i32>> {
    let (_, t) = ck.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
    let b = ck.read(name).map_err(|e| Error(format!("{name}: {e}")))?;
    if t.dtype != "I32" {
        return err(format!("{name}: {}, where a compressed vocabulary of int32 ids is read", t.dtype));
    }
    let v: Vec<i32> = b.as_chunks::<4>().0.iter().map(|x| i32::from_le_bytes(*x)).collect();
    if v.is_empty() || v.len() > vocab || v.iter().any(|&x| x < 0) {
        return err(format!("{name}: a compressed vocabulary of {} ids for a vocabulary of {vocab}: as many as the tokens at most, none negative", v.len()));
    }
    Ok(v)
}

/// Small tensor `name` as its checkpoint holds it, its type and bytes; `joined`: the tensors the name lists (`SmallForm::Joined`), one after another, all of one type.
fn small_saved(ck: &Checkpoint, name: &str, joined: bool) -> Result<(String, Vec<u8>)> {
    let one = |n: &str| -> Result<(String, Vec<u8>)> {
        let (_, t) = ck.get(n).ok_or_else(|| Error(format!("no tensor {n}")))?;
        Ok((t.dtype.clone(), ck.read(n).map_err(|e| Error(format!("{n}: {e}")))?))
    };
    if !joined {
        return one(name);
    }
    let (mut dtype, mut bytes, mut each) = (String::new(), Vec::new(), 0);
    for n in name.split('|') {
        let (dt, b) = one(n)?;
        if dtype.is_empty() {
            (dtype, each) = (dt, b.len());
        } else if dt != dtype || b.len() != each {
            return err(format!("{n}: {dt} of {} bytes, where the tensors read as one with it are {dtype} of {each}", b.len()));
        }
        bytes.extend(b);
    }
    Ok((dtype, bytes))
}

/// Bytes a value of small tensor `i` takes on the GPU, stored as `dtype`.
fn small_width(d: &ModelDesc, i: usize, dtype: &str) -> u64 {
    let formed = d.forms.iter().any(|&(j, f)| j == i && form_f32(f));
    // (a compressed vocabulary made from the checkpoint's int32 ids; a hash's few int64 numbers, made, not read: its name is the vocabulary's)
    match d.forms.iter().find(|x| x.0 == i).map(|x| x.1) {
        Some(SmallForm::TokenMap(_)) => return 4,
        Some(SmallForm::NgramHash(..)) => return 0,
        _ => {}
    }
    if formed || read_f32(d).contains(&i) || read_f32_as_bf16(d).contains(&i) || read_typed(d).contains(&(i, true)) {
        4
    } else if dtype == "I64" {
        8
    } else {
        2
    }
}

/// Whether the loader holds small tensor `i` of `d` in fp32, whatever the checkpoint's type (`small_width`'s four bytes): what a save's sizer counts it at
/// (src/pack.rs `described`).
pub(crate) fn small_f32(d: &ModelDesc, i: usize) -> bool {
    // (a compressed vocabulary's four bytes a value are int32 ids)
    small_width(d, i, "BF16") == 4 && !d.forms.iter().any(|&(j, f)| j == i && matches!(f, SmallForm::TokenMap(_)))
}

/// A saved directory's layout and manifest: a glyd-v7 one's, or a lossless glyd-v4 save's (the tiered layout); None: a Hub-format directory.
pub(crate) fn stored(dir: &Path) -> Result<Option<(Layout, glyd_gpu::json::Value)>> {
    Ok(match crate::weights::v7_manifest(dir)? {
        Some(x) => Some(x),
        None => crate::weights::lossless_manifest(dir)?.map(|m| (Layout::Tiered, m)),
    })
}

/// Matrix `k` of `d` packed on the host as `load_part` reads it whole from `ck` (`v7`: a saved directory's layout and manifest, `stored`'s): a save's packs
/// as saved (under the first member's name where the save merged the members, else each member's), else packed here at `level` from the bf16 the
/// checkpoint holds (a matrix its description says is stored quantized dequantised to bf16 first, `weights::item_words_as`), as any matrix a save holds
/// as bf16 is.
pub(crate) fn host_pack(
    ck: &Checkpoint,
    v7: Option<&(Layout, glyd_gpu::json::Value)>,
    d: &ModelDesc,
    k: usize,
    level: Layout,
) -> Result<crate::weights::Packed> {
    let it = &d.mats[k];
    let has = |k: &str| ck.get(&format!("{k}.glyd_data")).is_some();
    let pack_rows =
        |k: &str| -> usize { v7.and_then(|(_, m)| m.get("packs")?.get(k)?.get("shape")?.as_u64s()).and_then(|s| s.first().copied()).unwrap_or(0) as usize };
    let each: Vec<&str> = it.members.iter().map(|m| m.trim_end_matches(".weight")).collect();
    // (a pack under the first member's name of fewer rows than the item: the save's pack of the members its entry names, the item's first ones, and the
    // rest kept as bf16 with the item's zero rows after them (an attention's own gate matrix after q, k and v, LFM's: rows the library does not pack
    // alone, `pack::walk`): those packed here in the pack's layout and joined to it, `weights::read_v7_joined`)
    if let Some((l, m)) = v7.filter(|_| has(each[0])) {
        let head = pack_rows(each[0]);
        let named: Vec<&str> = m
            .get("packs")
            .and_then(|p| p.get(each[0])?.get("tensors")?.as_array().map(|t| t.iter().filter_map(|x| x.get("name")?.as_str()).collect()))
            .unwrap_or_default();
        let n = named.len();
        if head > 0
            && head < it.rows
            && n > 0
            && n < it.members.len()
            && named.iter().zip(&it.members).all(|(a, b)| a == b)
            && !each[n..].iter().any(|k| has(k))
        {
            let rest = Item { members: it.members[n..].to_vec(), rows: it.rows - head, cols: it.cols };
            let w = crate::weights::item_words_as(ck, &rest, &d.stored)?;
            return crate::weights::read_v7_joined(ck, m, *l, each[0], head, &w, it.cols);
        }
    }
    let parts: Vec<(&str, usize)> = if v7.is_none() {
        Vec::new()
    } else if has(each[0]) && (each.len() == 1 || !has(each[1])) {
        vec![(each[0], it.rows)]
    } else if each.iter().all(|k| has(k)) {
        each.iter().map(|k| (*k, pack_rows(k))).collect()
    } else {
        Vec::new()
    };
    match v7 {
        Some((Layout::Tiered, m)) if !parts.is_empty() => crate::weights::read_lossless_parts(ck, m, &parts, it.cols),
        Some((l, m)) if !parts.is_empty() => crate::weights::read_v7(ck, m, *l, &parts, it.cols),
        // (a matrix its description says is stored quantized: dequantised to bf16 here, then packed as any other, `weights::item_words_as`)
        _ => crate::weights::pack_item_as(ck, it, level, &d.stored),
    }
}

/// A matrix as `load_part`'s readers hand it on: packed on the host, or an FP8 one's bytes and scales as released (this GPU's `rows` of its `whole`), packed
/// on the GPU by the thread that holds it.
enum Read {
    Packed(crate::weights::Packed),
    /// On the GPU already, by the engine before this one (src/kept.rs).
    Kept,
    F8 {
        q: Vec<u8>,
        sc: Vec<f32>,
        rows: usize,
        cols: usize,
        whole: usize,
    },
}

/// `d`'s weights from `dir`: a saved directory's packs as saved (under the first member's name where the save merged the members, else each member's), a matrix
/// it holds as bf16 packed here, a Hub-format directory's packed here at `layout` or its own (`own`, empty where every matrix is at `layout`), but at a lossless level a matrix released in FP8 with fp32 block scales
/// (`f8::released_shape`), held as released (`Mat::F8`, packed on `dev`); the matrices `held_as_saved` names as saved; the small tensors in the type their
/// operations read (`read_f32`, `read_f32_as_bf16`; int64 as saved, a hash's numbers; an FP8 one an operation takes so (`f8_small`) as its E4M3 values in
/// bf16, exact, with its fp32 block scales, `Part::scales`); the experts by `experts`. `placing`: where the packed matrices are held beyond the GPU's own memory (this GPU's slice of a matrix's rows,
/// a layer's matrices in the computer's memory).
#[allow(clippy::too_many_arguments)]
fn load_part(
    dir: &Path,
    d: ModelDesc,
    layout: Layout,
    threads: usize,
    rows: usize,
    out: usize,
    want: Option<&[bool]>,
    experts: &Experts,
    placing: &Placing,
    own: &[Layout],
    dev: &Dev,
) -> Result<Part> {
    let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
    let v7 = stored(dir)?;
    // (each matrix packed here at its part's layout (`own`: `layouts_of`), all at `layout` where the level is one; the embedding where the plan has it on the GPU in the host's place lossless, for the
    // host reads the release's own values; `new_placed_tables` asks for it only of a directory that holds them)
    let whole = placing.embed.then_some(d.embed);
    // (nor are a table read by token and its branches at a level's codes: `ModelDesc::lossless`)
    let lossless_ones = d.lossless();
    let level = |k: usize| match whole == Some(k) || lossless_ones.contains(&k) {
        true => Layout::Tiered,
        false => own.get(k).copied().unwrap_or(layout),
    };
    // (every layer across a group of GPUs: this GPU's slice of the rows of a matrix a product multiplies by, packed here; the embedding, read by row, whole)
    let sl = if placing.across && v7.is_none() { tp::slicer() } else { None };
    if sl.is_some() {
        crate::gguf_held::whole_only(dir)?;
        crate::fp4_held::whole_only(dir)?;
    }
    if sl.is_some() && placing.ram.count() > 0 {
        return err(format!("{}: dense layers in the computer's memory: a stage on one GPU, not sliced across GPUs", d.family));
    }
    // (a dense model's hummingbird directory, src/hb_dense.rs: its coded matrices as codebook rows (src/hbd_mat.rs), the rest at `layout` as the release's are;
    // every coded matrix whole on this GPU)
    let hbd = crate::hb_dense::DenseDir::open(dir)?;
    let coded: Vec<Option<&crate::hb_dense::DenseRec>> = (0..d.mats.len()).map(|k| hbd.as_ref().and_then(|h| h.of(&d.mats[k].members))).collect();
    if let Some(h) = &hbd {
        if let Some(r) = h.mats.iter().find(|r| !d.mats.iter().any(|it| it.members == r.members)) {
            return err(format!(
                "{}: its hummingbird directory codes {}, which the model's description does not multiply by: pack it again",
                dir.display(),
                r.members.join(" + ")
            ));
        }
        if sl.is_some() || placing.ram.count() > 0 {
            return err(format!(
                "{}: the hummingbird level of a dense model holds every matrix on one GPU (not sliced across GPUs, no layers in the computer's memory)",
                d.family
            ));
        }
    }
    // (an attention whose heads share out among them: this GPU's heads' rows of its projection, their part of the cache: `heads::by_heads`)
    let mut d = d;
    let of_heads: Vec<Option<heads::Parts>> = match sl.filter(|_| !d.mats.is_empty()) {
        Some(t) => {
            let block: Vec<usize> =
                d.mats.iter().map(|it| if crate::f8::released_shape_as(&ck, &it.members, &d.stored).is_some() { crate::f8::BLOCK } else { 64 }).collect();
            heads::by_heads(&mut d, &t, &|k| block[k])
        }
        None => vec![None; d.mats.len()],
    };
    let d = d;
    let slice = |k: usize| sl.filter(|t| k != d.embed && t.slices(d.mats[k].rows, d.mats[k].cols));
    // (the layer whose operations multiply by each matrix: a layer in the computer's memory keeps its packed matrices there, src/dense_ram.rs)
    let mut layer_of: Vec<Option<usize>> = vec![None; d.mats.len()];
    // (a matrix two layers multiply by (looped depth: the same weights a pass) is not one layer's to copy into the slot: refused where either is there)
    let mut shared = false;
    for (l, ops) in d.layers.iter().enumerate() {
        for k in ops.iter().flat_map(Op::mats) {
            if let Some(x) = layer_of.get_mut(k) {
                shared |= x.is_some_and(|p| p != l && (placing.ram.in_ram(p) || placing.ram.in_ram(l)));
                *x = Some(l);
            }
        }
    }
    if shared {
        return err(format!("{}: {}", d.family, crate::runtime::kinds::Looped::RAM_NOT_RUN));
    }
    let in_ram = |k: usize| layer_of[k].filter(|&l| placing.ram.in_ram(l));
    let one = |k: usize| -> Result<crate::weights::Packed> {
        if let Some(parts) = &of_heads[k] {
            let it = &d.mats[k];
            let w = crate::weights::item_words_as(&ck, it, &d.stored)?;
            let own: Vec<u16> = parts.iter().flat_map(|&(r0, rn)| &w[r0 * it.cols..(r0 + rn) * it.cols]).copied().collect();
            return crate::weights::pack_words(&own, own.len() / it.cols, it.cols, level(k), &it.members.join(" + "));
        }
        match slice(k) {
            // (a slice is of a Hub-format directory's matrix alone: `sl` is none for a saved one)
            Some(t) => {
                let it = &d.mats[k];
                let (r0, rn) = t.rows(it.rows);
                let w = crate::weights::item_words_as(&ck, it, &d.stored)?;
                crate::weights::pack_words(&w[r0 * it.cols..(r0 + rn) * it.cols], rn, it.cols, level(k), &it.members.join(" + "))
            }
            None => host_pack(&ck, v7.as_ref(), &d, k, level(k)),
        }
    };
    let rows_of = |n: &str| ck.get(n).map(|(_, t)| t.shape[0] as usize);
    let lossless = matches!(layout, Layout::Tiered | Layout::Twelve);
    // (a layer in the computer's memory keeps its packed matrices, from the bf16 an FP8 one dequantises to: not as released, so not where one is)
    if lossless && v7.is_none() {
        let ram: Vec<&[String]> =
            (0..d.mats.len()).filter(|&k| k != d.embed && want.is_none_or(|w| w[k]) && in_ram(k).is_some()).map(|k| &d.mats[k].members[..]).collect();
        crate::dense_ram::refuse_released_f8(&ck, d.family, placing.ram.count(), &ram, &d.stored)?;
    }
    // (a matrix released in FP8 with its block scales, at a lossless level, on the GPU: held as released, the E4M3 bytes bit for bit; this GPU's whole
    // blocks of its rows where every layer is across a group of GPUs)
    // (not a matrix its description cuts in shards whose scales start again at each, a shard not whole blocks: one grid over the matrix is another
    // reading of scales of the same shape, `Stored::restarts`, and that matrix is dequantised, `weights::item_words_as`)
    let by_shard = |it: &Item| it.members.iter().any(|m| d.stored.restarts(&ck, m));
    let as_f8 = |k: usize| -> Option<(usize, usize)> {
        let it = &d.mats[k];
        (matches!(level(k), Layout::Tiered | Layout::Twelve) && v7.is_none() && in_ram(k).is_none() && k != d.embed && !tables::on_host(&d, k) && !by_shard(it))
            .then(|| crate::f8::released_shape_as(&ck, &it.members, &d.stored))
            .flatten()
    };
    let f8_rows = |k: usize, rows: usize| -> Result<(usize, usize)> {
        match slice(k) {
            None => Ok((0, rows)),
            Some(t) if rows.is_multiple_of(128 * t.n) => Ok(t.rows(rows)),
            Some(t) => err(format!(
                "{}: an FP8 matrix of {rows} rows across {} GPUs: each GPU's rows whole blocks of 128 are wanted",
                d.mats[k].members.join(" + "),
                t.n
            )),
        }
    };
    let saved: Vec<bool> = (0..d.mats.len()).map(|k| coded[k].is_none() && as_f8(k).is_none() && held_as_saved(&d, k, &rows_of)).collect();
    if let Some(k) = (0..d.mats.len()).find(|&k| saved[k] && of_heads[k].is_some()) {
        return err(format!("{}: held as saved, whole, where its attention runs by heads across the GPUs", d.mats[k].members.join(" + ")));
    }
    let mut packed: Vec<Option<PackBuf>> = (0..d.mats.len()).map(|_| None).collect();
    let mut hosted: Vec<Option<crate::weights::Packed>> = (0..d.mats.len()).map(|_| None).collect();
    let mut f8s: Vec<Option<crate::f8::F8Mat>> = (0..d.mats.len()).map(|_| None).collect();
    let lib = if (0..d.mats.len()).any(|k| want.is_none_or(|w| w[k]) && as_f8(k).is_some()) { Some(Lib::find()?) } else { None };
    // (a stage of a split model loads only the matrices its layers multiply by; a table on the host is not packed)
    let ks: Vec<usize> = (0..d.mats.len()).filter(|&k| want.is_none_or(|w| w[k]) && !saved[k] && !tables::on_host(&d, k) && coded[k].is_none()).collect();
    // (the names the packed matrices are kept by for the next engine, and which the last one left on this thread's GPU)
    let names: Vec<String> = (0..d.mats.len())
        .map(|k| {
            // (with the rows this GPU has of it: a slice of them, or its heads')
            crate::kept::name(&ck.dir, || match (&of_heads[k], slice(k)) {
                _ if in_ram(k).is_some() => String::new(),
                (Some(parts), _) => format!("{} {} rows {parts:?}", d.mats[k].members.join(" + "), level(k).name()),
                (None, Some(t)) => format!("{} {} {}/{}", d.mats[k].members.join(" + "), level(k).name(), t.rank, t.n),
                (None, None) => format!("{} {}", d.mats[k].members.join(" + "), level(k).name()),
            })
        })
        .collect();
    let there: Vec<bool> = names.iter().map(|n| crate::kept::has(n)).collect();
    let read = |k: usize| -> Result<Read> {
        match as_f8(k) {
            Some((rows, cols)) => {
                let parts = match &of_heads[k] {
                    Some(p) => p.clone(),
                    None => vec![f8_rows(k, rows)?],
                };
                let (mut q, mut sc) = (Vec::new(), Vec::new());
                for &at in &parts {
                    let (bytes, scales) = crate::f8::released_as(&ck, &d.mats[k].members, at, &d.stored)?;
                    q.extend(bytes);
                    sc.extend(scales);
                }
                Ok(Read::F8 { q, sc, rows: parts.iter().map(|p| p.1).sum(), cols, whole: rows })
            }
            None if there[k] => Ok(Read::Kept),
            None => one(k).map(Read::Packed),
        }
    };
    ordered(ks.len(), threads, 2 * threads.max(1), &|i| read(ks[i]), |i, r| {
        crate::status::STATUS.beat();
        crate::start::lap(crate::start::READ);
        let k = ks[i];
        let mut b = match r {
            Read::Kept => crate::kept::kept_pack(&names[k])?.ok_or_else(|| Error(format!("{}: no longer kept", names[k])))?,
            Read::Packed(pk) if in_ram(k).is_some() => {
                hosted[k] = Some(pk);
                return Ok(());
            }
            Read::Packed(pk) => crate::kept::put_pack(&names[k], pk)?,
            Read::F8 { q, sc, rows, cols, whole } => {
                let lib = lib.as_ref().ok_or_else(|| Error("an FP8 matrix with no library to pack it".into()))?;
                let mut m = crate::f8::F8Mat::pack(dev, lib, &q, &sc, rows, cols, cfg!(feature = "dev"))?;
                if of_heads[k].is_some() {
                    m.heads_of = whole;
                } else if rows < whole {
                    m.tp_rows = whole;
                }
                f8s[k] = Some(m);
                return Ok(());
            }
        };
        if of_heads[k].is_some() {
            b.heads_of = d.mats[k].rows;
        } else if slice(k).is_some() {
            b.tp_rows = d.mats[k].rows;
        }
        packed[k] = Some(b);
        crate::start::lap(crate::start::COPY);
        Ok(())
    })?;
    // ponytail: a matrix another stage holds is an empty dense one here (never multiplied by); a Mat variant of its own if one is ever read by mistake
    let mut ram = crate::dense_ram::RamBuilder::new(placing.ram);
    let mut mats: Vec<Mat> = Vec::with_capacity(d.mats.len());
    // (a table read by rows on the host: the checkpoint's files mapped, one mapping a file; an empty matrix in its place on the GPU)
    let (mut host, mut maps) = (Vec::new(), std::collections::HashMap::new());
    for (k, (x, h)) in packed.into_iter().zip(hosted).enumerate() {
        if let Some(f) = f8s[k].take() {
            mats.push(Mat::F8(f));
            continue;
        }
        if tables::on_host(&d, k) {
            if want.is_none_or(|w| w[k]) {
                host.push((k, tables::HostTable::open(&ck, &d.mats[k], &mut maps)?));
            }
            mats.push(Mat::Dense(Buf::new(2)?, 0, 0));
            continue;
        }
        if let (Some(r), Some(h)) = (coded[k], &hbd) {
            let it = &d.mats[k];
            if !want.is_none_or(|w| w[k]) {
                mats.push(Mat::Dense(Buf::new(2)?, 0, 0));
                continue;
            }
            if (r.rows, r.cols) != (it.rows, it.cols) {
                return err(format!(
                    "{}: {} is {} x {} in its hummingbird directory, {} x {} in the model",
                    dir.display(),
                    r.members.join(" + "),
                    r.rows,
                    r.cols,
                    it.rows,
                    it.cols
                ));
            }
            let (signs, rows) = h.read(r)?;
            mats.push(Mat::Hb(crate::hbd_mat::HbMat::upload(&signs, &rows, r.rot)?));
            crate::status::STATUS.beat();
            continue;
        }
        match (x, h, in_ram(k)) {
            (Some(p), _, _) => mats.push(Mat::Packed(p)),
            (None, Some(p), Some(l)) => {
                ram.push(l, &mut mats, p)?;
            }
            (None, _, _) if want.is_none_or(|w| w[k]) && saved[k] => {
                let it = &d.mats[k];
                mats.push(Mat::Dense(upload_bytes(crate::weights::as_bytes(&crate::weights::item_words_as(&ck, it, &d.stored)?))?, it.rows, it.cols));
            }
            _ => mats.push(Mat::Dense(Buf::new(2)?, 0, 0)),
        }
    }
    let ram = ram.finish(&mut mats)?;
    let (f32s, as_bf16, typed, least, f8_ok) = (read_f32(&d), read_f32_as_bf16(&d), read_typed(&d), read_at_least(&d), f8_small(&d));
    let mut small_sc: Vec<Option<Buf>> = (0..d.small.len()).map(|_| None).collect();
    let small: Vec<Buf> = d
        .small
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let form = d.forms.iter().find(|x| x.0 == i).map(|x| x.1);
            if let Some(f) = form.filter(|&f| f != SmallForm::Joined) {
                return upload_bytes(&small_of(&ck, name, f)?);
            }
            // (released in FP8 with fp32 block scales, where its operation takes them: its E4M3 codes' values in bf16, exact, and the scales as released)
            if let Some(sn) = form.is_none().then(|| d.stored.block_scales(&ck, name)).flatten() {
                if !f8_ok.contains(&i) {
                    return err(format!("{name}: FP8 with block scales, where its operation reads bf16"));
                }
                let q = ck.read(name).map_err(|e| Error(format!("{name}: {e}")))?;
                let v: Vec<u16> = q.iter().map(|&b| (glyd_gpu::fp8::e4m3(b).to_bits() >> 16) as u16).collect();
                small_sc[i] = Some(upload_bytes(&ck.read(&sn).map_err(|e| Error(format!("{sn}: {e}")))?)?);
                return upload_bytes(crate::weights::as_bytes(&v));
            }
            // (the tensor as saved; several as one, each as saved and all of one type)
            let (dtype, b) = small_saved(&ck, name, form == Some(SmallForm::Joined))?;
            let wide = f32s.contains(&i) || as_bf16.contains(&i);
            let values = b.len()
                / if dtype == "F32" {
                    4
                } else if dtype == "I64" {
                    8
                } else {
                    2
                };
            if let Some(&(_, n)) = least.iter().find(|x| x.0 == i && values < x.1) {
                return err(format!("{name}: {values} values, where its operation reads {n}"));
            }
            if let Some(&(_, w32)) = typed.iter().find(|x| x.0 == i) {
                return match (dtype.as_str(), w32) {
                    ("F32", true) | ("BF16", false) => upload_bytes(&b),
                    (dt, _) => err(format!("{name}: {dt}, where its operation reads {}", if w32 { "fp32" } else { "bf16" })),
                };
            }
            if dtype == "F32" && as_bf16.contains(&i) {
                let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|x| crate::kern35::bf16_round(f32::from_le_bytes(*x))).collect();
                return upload_bytes(crate::weights::as_bytes(&v));
            }
            match (dtype.as_str(), wide) {
                ("BF16", true) => {
                    let v: Vec<f32> = b.chunks_exact(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect();
                    upload_bytes(crate::weights::as_bytes(&v))
                }
                ("F32", true) | ("BF16", false) | ("I64", false) => upload_bytes(&b),
                (dt, f) => err(format!("{name}: {dt}, where {} is read", if f { "bf16 or fp32" } else { "bf16, or int64 for a hash's numbers" })),
            }
        })
        .collect::<Result<_>>()?;
    crate::start::lap(crate::start::COPY);
    let moe = experts(&ck, layout)?;
    crate::start::lap(crate::start::COPY);
    let mixes = if crate::mix_parts::plain::own_values(dev) && !rows::exact() { mix_values(&ck, &d, v7.is_some(), want)? } else { Default::default() };
    Part::from_loaded(d, Loaded { mats, small, small_sc, moe, ram, host, mixes, ..Loaded::default() }, rows, out)
}

/// The down and up matrices of the gated mixes of `d` in bf16 as the checkpoint has them, those `want` names: for the kernels that multiply by them so (`mix_parts::plain`), which the codes of the same matrices, made at the load at
/// the nearest, would give a rounding that a release does not have. Not one that a save (`saved`) holds packed: its codes are all there is of it.
fn mix_values(ck: &Checkpoint, d: &ModelDesc, saved: bool, want: Option<&[bool]>) -> Result<std::collections::BTreeMap<usize, Vec<u16>>> {
    let packed = |k: usize| saved && d.mats[k].members.iter().any(|m| ck.get(&format!("{}.glyd_data", m.trim_end_matches(".weight"))).is_some());
    let mixes = d.layers.iter().flatten().filter_map(Op::gated_mix).flat_map(|(down, up, _)| [down, up]);
    mixes.filter(|&k| want.is_none_or(|w| w[k]) && !packed(k)).map(|k| Ok((k, crate::weights::item_words_as(ck, &d.mats[k], &d.stored)?))).collect()
}

/// What a family's loader puts on the GPU for its description: the matrices, the FP8 ones, the small tensors, the blocks of experts.
#[derive(Default)]
pub struct Loaded {
    pub mats: Vec<Mat>,
    /// The layers whose matrices are in the computer's memory (src/dense_ram.rs), copied into a slot before each runs.
    pub ram: Option<crate::dense_ram::DenseRam>,
    pub f8: Vec<crate::f8::F8Mat>,
    pub small: Vec<Buf>,
    /// The small tensors' fp32 block scales where they are released in FP8 (`Part::small_sc`); empty or None: none.
    pub small_sc: Vec<Option<Buf>>,
    pub moe: Vec<Box<dyn MoeBlock>>,
    /// The tables read by rows held on the host, by matrix (src/dynamic/tables.rs).
    pub host: Vec<(usize, tables::HostTable)>,
    /// `Part::mixes`; empty: none, and the mixes are of what their packs hold.
    pub mixes: std::collections::BTreeMap<usize, Vec<u16>>,
}

/// A draft model on the executor: its part, its tokens a round, and the positions [the queries', the last key's] its attention reads at; a draft head's
/// state between its passes (`head`).
struct Draft {
    p: Part,
    k: usize,
    pos: Buf,
    head: Option<HeadState>,
}

/// A draft head's state between its passes (src/dynamic/head.rs): the position of the model's row whose streams wait in the head's Hid (row 0) for the token
/// after it (a prompt's last row), and the head's last pass: its last row's position, that row in the head's S, the token it read and the draft it made.
#[derive(Default)]
struct HeadState {
    pending: std::cell::Cell<Option<usize>>,
    last: std::cell::Cell<Option<HeadLast>>,
    /// Where Some: each head pass's rows as a check reads them (`Dyn::trace_head`).
    trace: std::cell::RefCell<Option<Vec<head::HeadPass>>>,
    /// A block head's context (`MtpFront::Block`): the positions, from 0, whose keys its layers' windows hold (`Dyn::head_context`).
    ctx: std::cell::Cell<usize>,
    /// Where Some: a block head's passes as a check reads them (`Dyn::trace_block`).
    blocks: std::cell::RefCell<Option<Vec<head::BlockTrace>>>,
}

/// A draft head's last pass (`HeadState::last`).
#[derive(Clone, Copy, Debug)]
struct HeadLast {
    pos: usize,
    row: usize,
    token: u32,
    draft: u32,
}

/// What an engine whose pools of keys and values were given back (`Dyn::let_go_cache_of`, #451) needs to make them again: the names they held, told as gone
/// by the pools made next, and the bytes of the room dense products decode into.
struct Asleep {
    gone: Vec<u128>,
    decoded: usize,
}

/// The executor: a description's weights on the GPU (and a draft model's), the activations, the rings and the graph, and the passes over them.
pub struct Dyn {
    pub dev: Dev,
    lib: Lib,
    kern: Kern,
    kg: KernG4,
    k35: Kern35,
    kmamba: KernMamba2,
    kconv: KernShortConv,
    /// The attention layer kind's kernels (`Op::Attn`) and the library's decode where its shapes take it; the latent attention kind's and the
    /// indexer's (`Op::Mla`, `Op::IdxPick`).
    ka: attn::KernAttn,
    ldec: Option<attn::LibDecode>,
    km: mla::KernMla,
    skinny: crate::skinny::SkinnyKern,
    /// The products of a pass of more than 64 rows on a whole Hopper GPU (src/dense_hopper.rs); None on every other.
    many: Option<crate::dense_hopper::DenseHopper>,
    /// The second stream, for launches beside others of the pass (src/aside.rs, src/dynamic/aside.rs), where the model has some that go there.
    aside: Option<Aside>,
    big: Part,
    draft: Option<Draft>,
    /// The drafter of the scheduler's lone sequence (src/draft.rs: prompt lookup, a draft model of any family), where `set_lookup` or `set_drafter` turned
    /// one on.
    lookup: Option<Box<dyn crate::draft::Drafter>>,
    /// The drafting rounds the engine ran itself (`lookup`'s, a draft model's or a head's: not the guesses that rode in a scheduler's step), the tokens they drafted and those kept.
    rounds_n: [u64; 3],
    /// The drafter as the start names it, and the most tokens it guesses a round (`say_drafter`).
    drafter_said: Option<(String, usize)>,
    /// Whether the start has said what the guesses in the steps' rows take: a chat of one user makes its step ready again once its prompt is on the screen.
    guesses_said: bool,
    pub layout: Layout,
    ropes: Vec<(Buf, Buf)>,
    /// Each ring's bytes into kc and into vc (a ring of keys alone has no room in vc), and the positions it holds.
    ring_off: Vec<(u64, u64)>,
    ring_cap: Vec<usize>,
    pub kc: Buf,
    pub vc: Buf,
    /// The per-sequence states (`ModelDesc::states`), zeroed at a new sequence.
    states: Vec<Buf>,
    /// The tokens of a pass whose rows `embed` reads from the packed embedding: int64, a chunk's.
    embed_ids: Buf,
    pos: Buf,
    st: Buf,
    lse: Buf,
    /// GLYD_ENGINE_HOST_SAMPLING=1 (to compare): no candidates, totals or queries are made on the GPU, and the draws read their rows.
    pub host_sampling: bool,
    /// A decode row's attention parts (attn::SPLITS a row and query head).
    part: Buf,
    /// The Mamba-2 chunked scan's buffers where it runs in five launches (None: in one, which has none, or no such layer), and the mixture-of-experts layers' scratch.
    pub(crate) ssd: Option<SsdWs>,
    /// A longer prompt's Mamba-2 scan with its chunks beside one another, on whole Hopper GPUs.
    scan_parts: Option<ScanParts>,
    /// The gated delta rule's scratch for a prompt's rows.
    gdn: Option<GdnWs>,
    /// The same of a delta rule with a decay for each key channel.
    kda: Option<KdaWs>,
    moe_sc: std::cell::OnceCell<crate::moe::MoeScratch>,
    /// The tokens before a prompt chunk's rows (a prompt attention's `start`).
    start: std::cell::Cell<usize>,
    /// In a pass over several sequences: the attention's preparation made for every row at once (its keys and values to 12-bit pages), its attention by sequence.
    prepped: std::cell::Cell<bool>,
    /// The attention over an indexer's picks whose rows that indexer's launch has prepared with its own (`idx_mean_lead`): its ring, and how many rows.
    picks_prepared: std::cell::Cell<Option<(usize, usize)>>,
    ws: Buf,
    done: Buf,
    /// The decoded-then-dense way for long chunks (ModelDesc::decoded): the library's or our own dense product, the decoded matrix's room, the GPU's code, and
    /// a development build's GLYD_ENGINE_DECODE_FROM (`decodes`).
    blas: Option<crate::ffi::Blas>,
    own: bool,
    scratch_w: Buf,
    /// The products by a dense model's matrices at the hummingbird level (src/hbd_mat.rs), where it has any, and their scratch.
    hbd: Option<crate::hbd_mat::HbdKern>,
    /// The kernels a corpus pass reads each product's input with (src/hb_dense.rs `recording`), made at its first product.
    hbd_rec: std::cell::OnceCell<crate::hbd_mat::HbdKern>,
    gpu_code: i64,
    decode_from: Option<usize>,
    /// A prompt's delta rule in chunks of 64 (else one token after another).
    chunked: bool,
    graph: Option<Graph>,
    host: Pinned,
    pub n: usize,
    /// The rows a pass has at most, and those of them that are one sequence's (`Opts::part`).
    chunk: usize,
    one: usize,
    ctx: usize,
    /// The part of the GPU's free memory `serve_rows` takes for the sequences (`Gen::share_memory`).
    share: f64,
    /// The plan the loader took (`take_plan`): the sequences `serve_rows` holds at most and the bytes of their keys, values and states.
    planned: Option<(usize, u64)>,
    /// The most guesses a step the plan has a draft head make beside recurrent states, and whether their rows are held beside those (`take_guesses`; None: the engine's own rule, `page`).
    planned_guesses: Option<(usize, bool)>,
    /// Passes of up to this many rows take the decode step's split attention (1, or a drafted round's k + 1: the same kernel, so drafted = plain).
    pub(crate) split_rows: usize,
    pub bytes: usize,
    /// `--prof` (and GLYD_PROF=1, src/dynamic/prof.rs): an event after each stage of an eager pass (`prof_take`); the step graph's own (`gmarks`), captured with it
    /// where it was captured with these on, recorded by each replay. The events of eager passes taken are kept for the next (`spare`).
    pub prof: Option<std::cell::RefCell<Vec<prof::Mark>>>,
    gmarks: Vec<prof::Mark>,
    spare: std::cell::RefCell<Vec<Ev>>,
    /// With `prof` on: the layer whose operations are being run, with its kind (None: none's), and the kernels the last step launched before the graph it replayed.
    layer: std::cell::Cell<Option<(usize, prof::Kind)>>,
    loose: std::cell::Cell<u32>,
    /// A development build's GLYD_OP_DUMP=PATH: after each operation of a pass, every slot's rows of the pass hashed into PATH.N (N this engine's number in the
    /// process), a line each: the pass, the layer, the operation, its kind, the slot, the hash; two engines' files compared show the first operation they differ at.
    dump: Option<std::cell::RefCell<(std::fs::File, usize)>>,
    /// Whether the last pass was the step graph's replay (its events are then `gmarks`), whether the step graph is being captured, and the host's time to queue
    /// the last eager pass (ms).
    replayed: std::cell::Cell<bool>,
    capturing: std::cell::Cell<bool>,
    queued: std::cell::Cell<f64>,
    /// A scheduler's step's sampler candidates (`ModelStep::top`, src/dynamic/rows.rs): made on the GPU for the last step's head rows at the first ask.
    cands: rows::Cands,
    /// The layers this GPU runs (the whole model, or a stage of a split one).
    pub stage: Stage,
    /// DeepSeek-V4's buffers, where the model is one.
    v4: Option<deepseek_v4::V4Run>,
    /// GLM's kernels and the experts' activation.
    kglm: crate::kern::KernGlm,
    kmoe: crate::moe::MoeKern,
    /// The residual rules' kernels, a block's mixing weights of the streams (fp32 [chunk, 24]) and the split mixing projection's partial sums (`residual::part_words`).
    kres: residual::KernRes,
    /// A block draft model's kernels and its choices' room (src/dynamic/block.rs), where the engine drafts with one.
    kblock: Option<block::BlockRun>,
    /// The room a drafter's guesses for replies that draw are drawn in (src/dynamic/drawn.rs).
    drawn: Option<drawn::Drawn>,
    hcp: Buf,
    hc_part: Buf,
    /// The mixture-of-experts kind's: the pairs' rows of experts whose outputs are normed (int32 [chunk, 32]); where a block is hash-routed, the pass's tokens
    /// (int32 [chunk]); where one weighs its activations, the weights of one its second product sums with (fp32 [chunk, k]).
    moe_inv: Buf,
    tok: Option<Buf>,
    /// The rows of the tables this stage reads on the host, staged each pass (src/dynamic/tables.rs); None where it reads none there.
    hosted: Option<tables::Hosted>,
    ones: Option<Buf>,
    /// kernels/qwen4x.cu's, and the unweighted picks' room, where the description has the gated residuals, the n-gram embedding or the mean-pooled indexer.
    kqx: Option<crate::kern::qwen4x::KernQx>,
    /// The gated residuals' mix by parts (src/mix_parts.rs), for the passes of so few rows as it has room for (`mix_parts::most_rows`).
    mix: Option<crate::mix_parts::MixParts>,
    /// A draft head's weights of one for its input (`Op::MtpIn`): fp32 [chunk, streams].
    head_ones: Option<Buf>,
    /// Where Some: each eager pass adds the residual (mHC's or the gated residuals' streams S, else X) of its rows after each layer, a check's view of each layer
    /// (`trace_layers`).
    trace: std::cell::RefCell<Option<Vec<Vec<u16>>>>,
    /// Where Some: the layer whose operations each eager pass records (`trace_ops`), and after each of them its name and the bf16 values of the slots `TRACED`.
    op_trace: std::cell::RefCell<Option<(usize, Vec<(String, Vec<Vec<u16>>)>)>>,
    /// The products of a few layers held for a check (`products::Products`), each pass eager while they are.
    #[cfg(feature = "dev")]
    products: std::sync::Arc<products::Products>,
    /// Where Some: each eager pass adds, after each mixture-of-experts operation whose block leaves its choices in the experts' scratch
    /// (`MoeBlock::top_k`: a resident block, the expert cache's codebook block), its layer, its router's choices and its router's input rows (`trace_routes`).
    route_trace: std::cell::RefCell<Option<Vec<Routes>>>,
    /// Where Some: each eager pass keeps its rows' choices of those operations by the row's sequence and place, the last pass's that ran it (`trace_row_routes`).
    row_routes: std::cell::RefCell<Option<std::collections::HashMap<(usize, usize), Vec<RowRoute>>>>,
    picks: Option<picked::PickRun>,
    /// The block-max indexers' room (`IdxKeys::BlockMax`): each row's masks of the blocks its key-value heads attend to, and the scores they are made of.
    /// And the room of the masks of a window that keeps the prompt (`attn::AttnOp::prompt_kept`), a bit a position.
    kept: Option<picked::KeptRun>,
    /// Each sequence's prompt length, by slot, as it was last told (`prompt_is`): what an attention whose window keeps the prompt reads when a pass is
    /// launched (`prompt_of`). A slot it does not hold, or `usize::MAX`: not told, every token of the sequence is the prompt's.
    prompts: Vec<usize>,
    /// The latent attentions' scratch, where the model has one.
    mla: Option<mla::MlaRun>,
    /// A verify pass's room (made at the first one), whether a pass is one, and the last chunk's (start, rows) where it was one (`rewind` goes back in it).
    verify: Option<Verify>,
    verifying: std::cell::Cell<bool>,
    /// The most rows a verify pass of this engine takes: `VERIFY_ROWS`, or a block draft model's guesses and the token before them (`block::checked_rows`).
    checked: usize,
    /// A block draft head's pass (`MtpFront::Block`, DSpark's): its rows see each other's keys (the compressed attention's window to the pass's last row).
    ahead: std::cell::Cell<bool>,
    /// Where Some: a draft head's experts of each of its blocks of experts in the pass being made (its layer, [rows, k]), as `trace_block` keeps them.
    head_routes: std::cell::RefCell<Option<Vec<(usize, Vec<i64>)>>>,
    pending: Option<(usize, usize)>,
    /// A verify pass's decode attention parts (VERIFY_ROWS rows; made at the first one): scratch, shared by the sequences.
    vpart: Option<Buf>,
    /// Whether `verify` is the engine's one room (`make_guess_room`), whichever sequence is selected; else it is the selected sequence's own.
    one_room: bool,
    /// The sequences this engine holds (`add_seqs`): None at `seq`, the one in the fields above (kc, vc, states, n, pending, verify, graph); `select` swaps another in.
    seqs: Vec<Option<Seq>>,
    seq: usize,
    /// A served model with recurrent states: each sequence's states as they were at a mark (`ModelStep::mark`: its prompt's end), [slot][state], and the tokens it held there (0: no
    /// mark). A kept sequence that cannot be cut back anywhere goes on from its mark (src/dynamic/rows.rs `resume`). Empty where the model has no such state or keeps nothing.
    snaps: Vec<Vec<Buf>>,
    snap_n: Vec<usize>,
    /// How far the rings of each slot's sequence were ever written, past its end too: what `ModelStep::resume` asks where they are not paged.
    written: pages::Written,
    /// A served, paged model with recurrent states: the states kept at block boundaries by the names of the blocks ending there, for any request that begins the same
    /// way (src/dynamic/snaps.rs). `every` 0: none.
    named: snaps::Snaps,
    /// How many it was made with room for (`Dyn::snap_room`); None before it was made.
    pool_copies: Option<usize>,
    /// Where each sequence's states are while guessed tokens ride in the steps (src/dynamic/places.rs): none for a model without states, or whose drafts do not ride.
    places: places::Places,
    /// The rows each sequence holds beside its states, where those are written now and then (src/dynamic/held_rows.rs): none where they are written at every step.
    held: held_rows::Held,
    /// A draft head that follows every sequence of the scheduler's steps (src/dynamic/follow.rs): what it needs of the step that ran last; None where the engine has no such
    /// head or was not made ready for a scheduler. `guess_rows`: the rows of its pass whose guesses are asked for, as `head_rows` are the model's (empty: the pass's last ones).
    follows: Option<follow::Follows>,
    guess_rows: Vec<usize>,
    /// Whether the scheduler this engine was made ready for has more than one sequence (`serve_rows`): what has a draft model with no keys of its own follow them (`head_follows`).
    drafts_beside: bool,
    /// Every pass of that head runs its rows whole (`follow::Brief`'s other rows too), for a check of what a brief one leaves. Set before the engine is made ready for a scheduler.
    head_whole: bool,
    /// A pass over the rows of several sequences (src/dynamic/rows.rs): each sequence's rows (first row, rows, its caches), the operation running on one of them now (its index), and the rows
    /// the head reads, moved to the pass's last rows first. Empty outside such a pass.
    parts: Vec<rows::Part>,
    at: std::cell::Cell<Option<usize>>,
    head_rows: Vec<usize>,
    /// In such a pass: its first rows that decode, a token of a sequence each, whose operations on their caches and states run as one for all of them (`Dyn::op_lead`,
    /// `attn::Dyn::attn_lead`, `Dyn::mla`, through `rows::RowTabs`); 0: none. A graph's padding rows are among them, which have no part: it may be more than `parts` (`rows::behind_lead`).
    lead: std::cell::Cell<usize>,
    /// The pass's leading rows that decode (a token of a sequence each, as a decode step computes it); the rows after them are a
    /// prompt's. `usize::MAX`: every row decodes (a step, a draft's passes); 0: a prompt's chunk. Read by the products (`lin_whole`: a pass of 17 rows and more that all decode), and with exact
    /// replies (`rows::exact`) by them and the attention (`attn_read`), which take each row by what it is and not by the pass's rows.
    pub(super) dec: std::cell::Cell<usize>,
    /// The end of a pass for the rows that are read alone (src/dynamic/read_rows.rs).
    pub(crate) few: read_rows::Few,
    /// Prompts that share a launch of a recurrent layer's kernels (src/dynamic/at_once.rs).
    pub(crate) at_once: at_once::AtOnce,
    /// Exact replies: `exact_self_check` has passed on this engine.
    exact_checked: bool,
    /// Exact replies held one a pass on this engine (`rows::ExactWay::OneAPass`, said by `Dyn::take_exact_way`): its passes take the kernels they take without the
    /// mode, its prompts one a pass and nothing kept (`Dyn::prompts_together`); false where the mode is off or held the batched way (`Dyn::exact_rows`).
    exact_one: bool,
    /// The CUDA graphs of steps of rows that decode, one for each padded row count met so far (`rows::Dyn::rows_replay`), whether such graphs may be captured (graphs on, and
    /// no block of experts that reads the host), the last one replayed (for `prof_take`), the replays, the captures made in a request's step rather than before the first,
    /// and the steps of several rows that decode that ran eager (`usercheck` counts them).
    rgraphs: Vec<RowsGraph>,
    rgraph_on: bool,
    rplayed: std::cell::Cell<Option<usize>>,
    pub(crate) rows_replays: std::cell::Cell<u64>,
    pub(crate) rows_late: std::cell::Cell<u64>,
    pub(crate) rows_eager: std::cell::Cell<u64>,
    /// The steps of one row that replayed their sequence's own graph, and the graphs of steps of several rows that could not be captured (`usercheck` counts them).
    pub(crate) one_replays: std::cell::Cell<u64>,
    pub(crate) rows_lost: std::cell::Cell<u64>,
    /// Piecewise graphs of the passes no whole graph takes (src/dynamic/pieces.rs): the sets captured, how `forward` runs the pass being made, the pieces a capture makes,
    /// whether a piece's capture is open (to end it on an error), the set the last pass replayed and where its pieces' events go among the eager ones (`prof_take`), the
    /// pieces the last pass replayed, and the passes replayed so (`usercheck` counts them).
    pieces: pieces::Pieces,
    /// The pass being made reads every key of its sequence's input, those after a row too (an embedding model whose attention is not causal: `Dyn::hidden`,
    /// whose rows' last keys are the input's last): its attention is the warp kernels', which bound a row's keys by that alone (`attn_read`).
    pub(crate) both: std::cell::Cell<bool>,
    /// An embedding pass (`rows::Dyn::hidden_of`, `hidden_batch_of`, `hidden_long`): its products as exact replies' are (`lin_exact`, the prompt kernel's
    /// tile at every row count), so that an input's rows are the same bits alone or in a pass beside others; the tile's workspace, made the first time
    /// where the engine's own is smaller and the mode is off (`exact_ws`).
    pub(crate) exact_pass: std::cell::Cell<bool>,
    /// The products of packed matrices are made in another order of their sums (`Dyn::round_otherwise`), by its number, and how many have been: a check's.
    #[cfg(feature = "dev")]
    other_order: std::cell::Cell<Option<(u32, u32)>>,
    /// The most rows of a launch of `Dyn::lin_streams` in the passes of each number of tokens up to `EXACT_ROWS`: a check's (`Dyn::stream_launches`).
    #[cfg(feature = "dev")]
    stream_most: std::cell::Cell<[u16; rows::EXACT_ROWS + 1]>,
    exact_ws: std::cell::OnceCell<Option<Buf>>,
    /// The most rows that decode of a pass that is one of few rows (`Dyn::few_rows_most`), found at the first ask.
    exact_most: std::cell::OnceCell<usize>,
    /// A check's: the most rows of a pass of a block draft model from now on (`Dyn::hold_block_passes`).
    #[cfg(feature = "dev")]
    blocks_held: Option<usize>,
    /// A check's: the end of the furthest block of guesses that ran, and whether blocks are asked for past the end of their places too (`Dyn::furthest_block`).
    #[cfg(feature = "dev")]
    blocks_past: std::cell::Cell<(usize, bool)>,
    /// A check's: the end of the furthest pass of a round of guesses (`Dyn::furthest_round`).
    #[cfg(feature = "dev")]
    rounds_to: std::cell::Cell<usize>,
    /// A check's own most tokens of a pass that prompts share (`Dyn::ask_prompts_together`); 0: `sched::PROMPTS_TOGETHER`.
    together: usize,
    pmode: std::cell::Cell<pieces::Mode>,
    pcap: std::cell::RefCell<Vec<pieces::Piece>>,
    popen: std::cell::Cell<bool>,
    pplayed: std::cell::Cell<Option<usize>>,
    psplice: std::cell::RefCell<Vec<(usize, usize)>>,
    pcount: std::cell::Cell<usize>,
    pub(crate) piece_replays: std::cell::Cell<u64>,
    /// usercheck's switch: no graph replayed or captured (the one-row step's, the decode steps', the pieces'), every pass eager, to hold the graphs' replies to.
    graphs_off: std::cell::Cell<bool>,
    /// Where Some: each eager pass adds, after each latent attention with an indexer and each compressed attention's indexer pick, its picks and the inputs
    /// they were made from (`trace_picks`).
    pick_trace: std::cell::RefCell<Option<Vec<mla::PickTrace>>>,
    /// Where Some: each attention of leading rows that a sequence's rows read together is read by the parts kernel too, row by row, and how far the two are apart is noted (`attn::Beside`).
    #[cfg(feature = "dev")]
    pub(crate) beside: std::cell::RefCell<Option<attn::Beside>>,
    /// The attention's decode calls of the pass being made or last made (a launch of the parts kernel or a call of the library's decode: GLYD_PROF's count), and the one-row
    /// step graph's as it was captured.
    dcalls: std::cell::Cell<usize>,
    gcalls: usize,
    /// Paged keys and values (R4b: src/dynamic/pages.rs): kc and vc are then the pools every sequence's blocks are in, and each sequence has a block table a layer group. None: each sequence a
    /// room of its own.
    paged: Option<rows::Paged>,
    /// The 12-bit KV tables the paged layout uses for the rings they fit (`set_kv12`), and the pages it made of them.
    kv12: Option<kv12::Tables>,
    lossless: Option<kvpages::Lossless>,
    /// The host's swap area for paged sequences sent back for room, and its copies (R4d: src/dynamic/swap.rs); None: they are run again from their tokens.
    swap: Option<swap::Swap>,
    /// The host tier of KV pages where the scheduler keeps one (#569: src/dynamic/kvhost.rs): the shape of this engine's blocks there, those copied out and not
    /// taken yet, and those owed. None: the named blocks the pools let go are gone.
    host_kv: Option<kvhost::HostKv>,
    /// The bytes the pools of keys and values held as the plan made them for serving (`serve_rows`): what they are made again at under no GPU memory pressure
    /// (#247: `ModelStep::resize_cache`). None: not paged, or not made yet.
    cache_full: Option<u64>,
    /// The selected sequence's graph was given back with the pools it read, and is to be captured again over the next (`page`).
    regraph: bool,
    /// #451: what `let_go_cache_of` gave back and is made again with the pools; None: the pools are there.
    asleep: Option<Asleep>,
    /// A served model's room for steps launched before the step before them is read (src/dynamic/rows.rs `Lanes`, `ModelStep::overlaps`); None: a step runs to its end.
    lanes: Option<rows::Lanes>,
    /// GLYD_ENGINE_STEP_PROF=1 or GLYD_PROF=1 on a served model: the GPU's time of each step and its idle time before it (src/dynamic/rows.rs `Gaps`).
    gaps: Option<rows::Gaps>,
    /// What the sampled rows of the next launched step ask of it (`ModelStep::draws`): their candidates and sums are queued with the step.
    draws: Vec<Option<crate::sched::Sum>>,
    /// The 12-bit pages' status as the lane of the step landed last copied it (src/dynamic/kvpages.rs `kv12_lost` reads it once); None: the GPU's own.
    status_from: Option<*const u32>,
    /// What the next step's sampled rows' draws put on their rows (`ModelStep::procs`): the rows the draws see, made on the GPU before their candidates (`procg`); and the room for
    /// a row's sum of exponentials (`ModelStep::mass`).
    row_procs: Vec<Option<crate::sampler::Proc>>,
    /// The draws the next launched step makes itself, one for each of its sampled rows (`ModelStep::draw_rows`).
    row_draws: Vec<Option<crate::sampler::Draw>>,
    /// What is put on those rows themselves before (`ModelStep::lay`), and the lists that go to the GPU for it.
    row_laid: Vec<Option<crate::sampler::Proc>>,
    laid: Option<crate::kern::LaidRows>,
    procg: Option<crate::kern::ProcGpu>,
    sums: Option<Buf>,
    /// The room a prompt's log-probabilities are made in, by its own passes (src/dynamic/score.rs).
    score: Option<score::Room>,
    /// Each row's last key in a pass of whole blocks (src/dynamic/denoise.rs); made at the first.
    ends: Option<Buf>,
    /// The room a draw's query of a row answers in (src/dynamic/rows.rs `query_room`: its bins, or its tokens).
    qroom: Option<Buf>,
    /// Launched steps landed with a later one queued, whose expert cache's end of a step is owed (src/dynamic/rows.rs `quiet`).
    owed: usize,
    /// The images of a description with a vision tower (src/dynamic/images.rs): the tower, each sequence's images and positions, the pass's rows' positions.
    vis: Option<images::Images>,
    /// LoRA adapters (src/lora.rs, `adapt`): each adapted product's update added at its output, a row's sequence's adapter each; None: none served.
    pub(crate) lora: Option<crate::lora::Lora>,
}

/// A sequence's own buffers and place, while another is selected (`Dyn::select`): its keys and values, its states, its position, the verify pass it can go back
/// in, its room for one, and the graph captured on its buffers. The activations, the workspaces and the head's outputs are the engine's, shared.
struct Seq {
    kc: Buf,
    vc: Buf,
    states: Vec<Buf>,
    n: usize,
    pending: Option<(usize, usize)>,
    verify: Option<Verify>,
    graph: Option<Graph>,
    gmarks: Vec<prof::Mark>,
}

/// Whether a description has an attention whose window keeps the prompt (`attn::AttnOp::prompt_kept`): a model whose passes read each row's sequence's
/// prompt length from the host (`Dyn::prompt_is`).
pub(crate) fn keeps_prompt(d: &ModelDesc) -> bool {
    d.layers.iter().flatten().any(|op| match op {
        Op::Attn(a) => a.prompt_kept.is_some(),
        // (DASH under the window that keeps the prompt: its pick is told each row's sequence's prompt length, `picked::DashRoute::windowed`)
        Op::IdxPick(IdxPick { keys: IdxKeys::Dash { route, .. }, .. }) => route.windowed,
        _ => false,
    })
}

/// The first operation a verify pass (`Dyn::verify_rows`) cannot run as a decode step runs each row, or `Dyn::rewind` cannot go back in: a mixture of experts (its
/// product groups the pass's rows), a cache or state other than the attention kind's rings (the rows past the kept ones are written over) and the gated delta
/// rule's (its convolution and recurrence run again over the kept rows). None: the description verifies.
fn unverifiable_op(d: &ModelDesc) -> Option<&Op> {
    // (a model that writes in blocks has no row that decodes to check a guess in)
    if d.blocks.is_some() {
        return Some(&d.first);
    }
    std::iter::once(&d.first).chain(d.layers.iter().flatten()).find(|op| unverifiable(op))
}

/// Whether a model's drafts are checked in rounds of one sequence alone (`Dyn::spec_round`), which `run` and a server that guesses in no steps take: not where the states after a guess are kept
/// in places of the scheduler's steps alone (Mamba-2's, src/dynamic/places.rs).
pub(crate) fn takes_rounds(d: &ModelDesc) -> bool {
    unverifiable_op(d).is_none()
}

/// `unverifiable_op`'s word on one operation.
fn unverifiable(op: &Op) -> bool {
    match op {
        // (an attention whose window keeps the prompt: its masks are a pass's rows' in the pass's order, of what the host holds of each row's sequence)
        Op::Attn(a) if a.prompt_kept.is_some() => true,
        // (`rewind` goes back in their states: the delta rule's and its convolution's, the n-gram embedding's last tokens and convolution, the compressors' open
        // windows (their rows pooled again over the kept rows' products))
        Op::GdnConv { .. } | Op::GdnDelta { .. } | Op::NgramRows(_) | Op::NgramAdd(_) | Op::Compress { .. } => false,
        // (Kimi delta attention: its convolution and recurrence run row after row as steps in a verify pass, and again over the kept rows' inputs (`rewind`))
        Op::KdaConv { .. } | Op::KdaDelta { .. } => false,
        // (an attention, the sparse one's indexer and its pick: each row's keys and values written first, then its own queries over the positions it sees; what the
        // rows past the kept ones wrote is written again before a row reads it)
        Op::Attn(_) | Op::IdxMean { .. } | Op::IdxRegions(_) | Op::IdxDash(_) => false,
        // (the compressed attention: each row's window key, and each entry a row's window completes (the attention's, the indexer's, its keys of a shared
        // one's), written before any row reads it, a row's picks and attention over the positions and entries it sees alone; an entry the rows past the kept
        // ones completed is written again, by the row that completes it, before a row reads it)
        Op::CompKv { .. } | Op::IdxKeys { .. } | Op::CompAttn { .. } => false,
        Op::IdxPick(x) => match x.keys {
            IdxKeys::Pools(_) => x.weighted,
            // (the block-max indexer's masks are a pass's rows' in the pass's order: not rewound to)
            IdxKeys::BlockMax { .. } | IdxKeys::Regions { .. } | IdxKeys::Dash { .. } => true,
            IdxKeys::Entries(_) => x.score != IdxScore::Release,
            IdxKeys::Ring(_) => true,
        },
        // (the latent attention: each row's latents and indexer key written first, then its own query over the positions it sees, its picks its own or the ones
        // the layer before made for it in the pass; a verified draft's rows cut their tokens as a step's (`mla::FEW`))
        Op::Mla(_) => false,
        // (the plain experts (the router's input, its own scale, no norm of the experts' outputs, no hash) and the weighed ones (each pair's weight in its
        // activation, FP8 where the release's quantizations are simulated, hash routing by the token: the compressed attention's model's): each row as a step
        // where every expert of the block is on the GPU, which `verify_rows` asks of the blocks themselves; the normed experts run other kernels, not checked so)
        Op::Moe(m) => {
            m.expert_norm.is_some() || m.out_norm.is_some() || (!m.weigh_act && (m.hash.is_some() || m.fp8 > 0 || m.x != Slot::H || m.logit_scale != 1.0))
        }
        Op::MoeEarly { .. } => true,
        _ => !rows::row_wise(op) || !op.rings().is_empty() || !op.states().is_empty(),
    }
}

/// Whether a sequence's drafts can ride in a step beside other sequences' rows (`sched::Row::drafts`): each drafted row one of the pass's rows that decode, computed as
/// the step that would have fed it, and the rows not kept of no effect after. So every operation is one of these: it acts on each row alone; the attention kind over its
/// ring (each row's keys and values written with every other's before any row attends, each row reading those up to its own position alone, the rows not kept written over
/// by the next; every key of its window: no picks, no masks of a pass's rows); or it goes on from a recurrent state in rows' kernels (`rows::rows_state`), a sequence's rows
/// one after another, each one's state written to a place of its own (src/dynamic/places.rs); or it is one of a sparse attention whose pools' keys are means (`pools_ride`); or it goes on from its
/// sequence's last inputs, held beside its state (`held_alone`). The rest are drafted one sequence at a time (`Dyn::verify_rows`), or not.
pub(super) fn rides(d: &ModelDesc) -> bool {
    let every = |rides: fn(&Op) -> bool| std::iter::once(&d.first).chain(d.layers.iter().flatten()).all(rides);
    d.blocks.is_none() && every(|op| op_rides(op) || pools_ride(op) || inputs_ride(op)) && (!held_alone(d) || held_rows::notes(d).is_ok())
}

/// The operations of `d` whose state is their sequence's last inputs where it holds rows (`held_rows::inputs`), one of each kind: its name, and the number of its state.
#[cfg(feature = "dev")]
pub(crate) fn held_inputs(d: &ModelDesc) -> Vec<(String, usize)> {
    let mut out: Vec<(String, usize)> = Vec::new();
    for op in std::iter::once(&d.first).chain(d.layers.iter().flatten()) {
        let name = rows::op_name(op);
        match held_rows::inputs(op, d.hidden) {
            Some((state, ..)) if out.iter().all(|o| o.0 != name) => out.push((name, state)),
            _ => {}
        }
    }
    out
}

/// Whether an operation reads its sequence's last inputs, those of the rows before it in the step among them, from where they are held (src/dynamic/held_rows.rs): the n-gram embedding's last tokens
/// and its convolution. Its rows all run in one launch, so none could read a state that another of them writes to a place.
fn inputs_ride(op: &Op) -> bool {
    matches!(op, Op::NgramRows(_) | Op::NgramAdd(_))
}

/// The most tokens copied from its own text that ride in a step of `d` for a server's only sequence: those of a step whose rows keep the bits of their own passes (`EXACT_ROWS`); or `VERIFY_ROWS`'s where the
/// states after each of them would take a place of their own.
pub(crate) fn copies_alone(d: &ModelDesc) -> usize {
    if d.states.is_empty() || held_alone(d) {
        EXACT_ROWS - 1
    } else {
        VERIFY_ROWS - 1
    }
}

/// Whether a reply alone of `d` is guessed ahead in the steps alone: they take guessed rows through its recurrent states (`rides`), which no round of its own goes back in (`unverifiable_op`: a short
/// convolution's, Mamba-2's). A server's only sequence then needs the room of several for the states after its guesses, notes or places, and its plan keeps it (`sizing::with_notes`). Not beside experts,
/// where a reply alone is not guessed ahead in a step (`rows_with_guesses`).
pub(crate) fn guessed_in_steps_alone(d: &ModelDesc) -> bool {
    let experts = d.layers.iter().flatten().any(|op| matches!(op, Op::Moe(_)));
    !d.states.is_empty() && !held_alone(d) && !experts && rides(d) && unverifiable_op(d).is_some()
}

/// Whether guessed tokens ride in the steps of `d` only where its sequences hold rows beside their states: one of its operations takes no places for the states after them (`inputs_ride`).
pub(crate) fn held_alone(d: &ModelDesc) -> bool {
    std::iter::once(&d.first).chain(d.layers.iter().flatten()).any(|op| inputs_ride(op) && !op.states().is_empty())
}

/// Whether an operation of the sparse attention whose indexer is mean-pooled takes rows of several sequences, guessed ones among them, as each one's own pass would: a row's raw key and its keys
/// and values are at its own position; a pool's key is made of raw keys written before it, by the row at the pool's last position; and a row picks among the pools that end before or at its own. So
/// what a row that is not kept leaves lies past the kept ones, and is written over before any row reads it. Not of weighted pools, nor the indexers that keep masks of a pass's rows.
fn pools_ride(op: &Op) -> bool {
    match op {
        Op::Attn(a) => a.picked && a.kept.is_none() && a.dash.is_none() && a.prompt_kept.is_none(),
        Op::IdxMean { .. } => true,
        Op::IdxPick(x) => matches!(x.keys, IdxKeys::Pools(_)) && !x.weighted,
        _ => false,
    }
}

/// `rides` of one operation.
fn op_rides(op: &Op) -> bool {
    match op {
        Op::Attn(a) => !a.picked && a.kept.is_none() && a.dash.is_none() && a.prompt_kept.is_none(),
        _ if rows::rows_state(op) => true,
        _ => !unverifiable(op) && rows::row_wise(op) && op.rings().is_empty() && op.states().is_empty(),
    }
}

/// The most query heads, and the widest head, of any attention of a model and of the draft head or model beside it, whose rows' attention takes the same room (`Dyn::part`).
fn heads_beside(d: &ModelDesc, draft: Option<&ModelDesc>) -> (usize, usize) {
    let (a, b) = (d.heads(), draft.map_or((0, 0), |x| x.heads()));
    (a.0.max(b.0), a.1.max(b.1))
}

/// Whether the rows a pass of `n` rows gives its head (`head_rows`, `guess_rows`) are not its last ones in order already, so that `logits_pass` moves them there.
fn moves(rows: &[usize], n: usize) -> bool {
    rows.iter().enumerate().any(|(j, &r)| r + rows.len() != n + j)
}

/// A Kimi delta attention layer's (`ops`) convolution input's row width and heads, where it has one: what a verify pass keeps of each row for `rewind`.
fn kda_room(ops: &[Op]) -> Option<(usize, usize)> {
    let row = ops.iter().find_map(|op| if let Op::KdaConv { row, .. } = *op { Some(row) } else { None })?;
    let heads = ops.iter().find_map(|op| if let Op::KdaDelta { heads, .. } = *op { Some(heads) } else { None })?;
    Some((row, heads))
}

/// The per-sequence states' number types as `held` reports them (an engine that holds some): the gated delta rule's where its operations hold every state
/// (src/dynamic/qwen35.rs: the convolution's state two bytes a value, the delta rule's four), else not reported.
fn state_type(d: &ModelDesc) -> &'static str {
    let mut held = d.layers.iter().flatten().filter(|op| !op.states().is_empty()).peekable();
    if held.peek().is_some() && held.all(|op| matches!(op, Op::GdnConv { .. } | Op::GdnDelta { .. })) {
        "fp32 (the delta rule's), bf16 (the convolution's)"
    } else {
        "not reported"
    }
}

/// Each layer's rings and per-sequence states of `d` (indices into `rings` and `states`), as its operations read them, each in the first layer that reads
/// it (a ring or a state another layer reads too is that layer's): what a cost profile counts a layer's keys and values and its state by (src/costs.rs).
pub(crate) fn layer_holds(d: &ModelDesc) -> Vec<(Vec<usize>, Vec<usize>)> {
    let (mut rings, mut states) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    d.layers
        .iter()
        .map(|ops| {
            let r = ops.iter().flat_map(Op::rings).filter(|&i| rings.insert(i)).collect();
            let s = ops.iter().flat_map(Op::states).filter(|&i| states.insert(i)).collect();
            (r, s)
        })
        .collect()
}

/// The number types of `d`'s per-sequence states in words, by the operations that hold them (the gated delta rule's and Mamba-2's recurrences fp32, their
/// convolutions' bf16, the short convolutions' fp32); "none" where it holds none.
pub(crate) fn state_words(d: &ModelDesc) -> String {
    let ops: Vec<&Op> = d.layers.iter().flatten().filter(|op| !op.states().is_empty()).collect();
    let words: Vec<&str> = [
        ("fp32 (the delta rule's)", ops.iter().any(|op| matches!(op, Op::GdnDelta { .. }))),
        ("fp32 (the scan's)", ops.iter().any(|op| matches!(op, Op::MambaScan { .. }))),
        ("fp32 (the short convolution's)", ops.iter().any(|op| matches!(op, Op::ShortConv { .. } | Op::ConvRes { .. } | Op::ConvDyn { .. }))),
        ("bf16 (the convolution's)", ops.iter().any(|op| matches!(op, Op::GdnConv { .. } | Op::MambaConv { .. }))),
        (
            "as the executor holds them",
            ops.iter().any(|op| {
                !matches!(
                    op,
                    Op::GdnDelta { .. }
                        | Op::MambaScan { .. }
                        | Op::ShortConv { .. }
                        | Op::ConvRes { .. }
                        | Op::ConvDyn { .. }
                        | Op::GdnConv { .. }
                        | Op::MambaConv { .. }
                )
            }),
        ),
    ]
    .into_iter()
    .filter_map(|(w, held)| held.then_some(w))
    .collect();
    if words.is_empty() {
        "none".to_string()
    } else {
        words.join(", ")
    }
}

/// The slots a cut between two layers hands the next layer: the ones its first operation reads before any operation writes them, with their widths. A layer
/// that begins with the depth mix (`Op::DepthMix`) reads the residual X and the completed blocks Blk; one whose residual add waits for the next layer (the
/// description's `final_norm` adds that slot on the last rows; each layer's first operation is `Op::NormAdd` of it) reads X and that slot; another hands X, H,
/// D, O, S and lagged mHC's weights (Lag) where the model has them (what a layer may read first: its own first operation reads one of them; a lagged block
/// collapses the streams by the weights of the block before it, on the stage before); and with them the value source (Blk) of a model with a value residual
/// (`Op::EmbedKeep`), which every layer reads and none writes, and a looped run's entry (Blk) of a model whose passes start from it (`dynamic::ngpt`).
/// The slots a stage of `d` hands the next and their widths (bf16 words a row), as `Dyn::boundary` says once a stage is loaded: what a range worker
/// (src/dynamic/range.rs) describes before it loads a weight.
pub fn boundary_of(d: &ModelDesc) -> Vec<(Slot, usize)> {
    handed_over(d)
}

/// What a stage of `d` hands on where it hands on the residual alone, as a Mac's does (src/dynamic/range.rs `--boundary residual`, #200); None where its layers
/// hand each other more than that, or read the pass's token ids.
///
/// Two shapes: a layer that leaves its last output for the next to add (`Op::NormAdd`, as the description's end), so the residual is their sum, which the
/// next layer's norm then reads rounded; and one that has made its every add when it ends and begins with its norm of the residual, which is all the next
/// layer reads of it: the residual as it is.
pub fn residual_alone(d: &ModelDesc) -> Option<Alone> {
    let slots = handed_over(d);
    let (&(first, hidden), rest) = slots.split_first()?;
    if first != Slot::X || d.layers.len() < 2 || reads_tokens(d, (0, d.layers.len())) {
        return None;
    }
    let begins = |f: &dyn Fn(&Op) -> bool| d.layers.iter().skip(1).all(|ops| ops.first().is_some_and(f));
    let rest_w = rest.iter().map(|x| x.1).sum();
    if let ([(y, w)], Some((_, of, _))) = (rest, d.final_norm) {
        // (a layer an image's rows are added before makes the add by itself: `Op::Add`, the rows', its norm)
        let adds = |op: &Op| matches!(op, Op::NormAdd { y: of, .. } | Op::Add { x: of } if of == y);
        return (*w == hidden && of == *y && begins(&adds)).then_some(Alone { hidden, rest: rest_w, sum: true });
    }
    let norms = |op: &Op| matches!(op, Op::RmsNorm { x: Slot::X, y: Slot::H, .. });
    let ends = d.layers[..d.layers.len() - 1].iter().all(|ops| matches!(ops.last(), Some(Op::GatedResidual { .. } | Op::Add { .. })));
    let own = rest.iter().all(|x| matches!(x.0, Slot::H | Slot::D | Slot::O));
    (own && d.final_norm.is_none() && begins(&norms) && ends).then_some(Alone { hidden, rest: rest_w, sum: false })
}

/// The residual a stage hands on alone (`residual_alone`): its width, the width of the slots left out, and whether it is the sum of the two (else the
/// residual as it is, the slots left out read by no layer after the cut).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alone {
    pub hidden: usize,
    pub rest: usize,
    pub sum: bool,
}

/// Whether a stage of `d` holding `layers`, after the first, reads the pass's token ids (`stage_rows`: an n-gram embedding's rows, a hash-routed block of
/// experts), which one process hands every stage: a range worker's stage is given them beside the boundary (src/dynamic/range.rs).
pub fn reads_tokens(d: &ModelDesc, layers: (usize, usize)) -> bool {
    let (a, b) = (layers.0.min(d.layers.len()), layers.1.min(d.layers.len()));
    d.layers[a..b].iter().flatten().any(|op| matches!(op, Op::NgramRows(_)) || matches!(op, Op::Moe(m) if m.hash.is_some()))
}

fn handed_over(d: &ModelDesc) -> Vec<(Slot, usize)> {
    let mut slots: Vec<Slot> = if d.layers.iter().flatten().any(|op| matches!(op, Op::DepthMix(_))) {
        vec![Slot::X, Slot::Blk]
    } else if let Some((_, y, _)) = d.final_norm {
        vec![Slot::X, y]
    } else {
        vec![Slot::X, Slot::H, Slot::D, Slot::O, Slot::S, Slot::Lag]
    };
    // (a value residual's source, which the first operation keeps in Blk and every layer's blend reads; a looped run's entry, which its first pass's start
    // keeps in Blk and every pass's start adds: `dynamic::ngpt`)
    let entry = d.layers.iter().flatten().any(|op| matches!(op, Op::Add { x: Slot::Blk }));
    if (matches!(d.first, Op::EmbedKeep { .. }) || entry) && !slots.contains(&Slot::Blk) {
        slots.push(Slot::Blk);
    }
    slots.into_iter().map(|s| (s, d.widths[s as usize])).filter(|&(_, w)| w > 0).collect()
}

/// The most rows a verify pass takes (`Dyn::verify_rows`) but one of a block draft model's guesses (`block::checked_rows`): a product of up to 8 rows runs the kernel a one-row step's does (the library's one m-tile product; the
/// tiered layout's step kernel to 8 rows), so each row's sums are a step's. Checked bit for bit on linnet only; the range worker refuses verify on other levels.
pub const VERIFY_ROWS: usize = 8;

/// The sequences whose replies a round of their own drafted (`Dyn::lookup_round`), a bit each: `usercheck --lookup` holds the memory of several of them to that of one.
#[cfg(feature = "dev")]
pub(crate) static DRAFTED_ALONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A step of rows that decode as a graph: its rows (padded), the graph, the events in it (`--prof`), its attention's decode calls and its replays (`usercheck` counts them).
struct RowsGraph {
    rows: usize,
    graph: Graph,
    marks: Vec<prof::Mark>,
    calls: usize,
    played: std::cell::Cell<u64>,
}

/// The library's routes (glyd_gpu.h GLYD_GPU_ROUTE_*) `Dyn::decodes` reads: W decoded for the caller's dense product, the prompt kernel, W decoded ahead.
const ROUTE_DECODE: i32 = 0;
const ROUTE_BIG: i32 = 4;
const ROUTE_AHEAD: i32 = 5;

/// Rows from which a prompt's product of a layout neither `unpacks_from` nor the route table has a crossover for on the GPU (an A100's tiered layout: the fused
/// prompt kernel at any length) is decoded and multiplied dense: the lowest crossover in the route table for the tiered layout elsewhere (an A10's 512, GeForce
/// Ada's 513: gpu/glyd_gpu.cu `ahead_min`). Not measured on an A100, an Ampere GeForce or a Blackwell card with a model of the last six months.
const DECODE_FROM: usize = 512;

/// The profile's stage for a matrix unpacked to bf16 before its dense product (GLYD_PROF=1: the product's own stage then is the dense product alone).
const DECODED: &str = "products: a matrix decoded to bf16 for the dense product";

/// The packed prompt kernel at any length (`unpacks_from`): no pass is this long (4,096 rows at most).
const PACKED: usize = usize::MAX;

/// Rows from which a prompt's product unpacks its matrix to bf16 and multiplies dense on the GPU of code `gpu`, by the layout `u`, where both ways were measured there
/// as the executor runs them (the matrix unpacked, then waited for); the packed prompt kernel below them. None: not measured, and `decodes_by` goes by the library's
/// route table, whose AHEAD rows were measured with the unpacking running beside the product before it, on a stream of its own, which the executor does not do.
/// The two ways differ in a product's last bits, so this is a table and never a timing at a start: two GPUs of one class answer alike.
///
/// Measured 2026-12-23 with the kernels of e57513e8e, each matrix alone on the GPU, random weights, at 513 to 4,096 rows: an entry is the first row count measured from
/// which the products of all the shapes together took less time unpacked, there and at every count above it. (The L4: 2,048 x 8,192, 4,096 x 15,360, 16,384 x 3,072
/// and 5,120 x 17,408, which it runs at its power limit. The L40S: the same but the third, and 34,816 x 5,120; nothing between 2,048 and 4,096 rows. GeForce Ada: an
/// RTX 4080 SUPER, the L4's first three, no layout ahead unpacked at any count; other GeForce Ada cards have fewer or more processors.) Measure again when the prompt kernels, the unpacking or the dense products change.
fn unpacks_from(gpu: i64, u: crate::fold::Unpacker) -> Option<usize> {
    use crate::fold::Unpacker::*;
    const L4_ADA: i64 = crate::fold::L4 + 89;
    const L40S_ADA: i64 = crate::fold::L40S + 89;
    const GEFORCE_ADA: i64 = crate::fold::GEFORCE + 89;
    match (gpu, u) {
        (L4_ADA, Int4 | Int4H(_) | Int5 | Int6) => Some(3072),
        (L4_ADA, Tiered) => Some(2048),
        (L4_ADA, Twelve { .. }) => Some(2560),
        (L40S_ADA, Int4 | Int4H(_) | Int5 | Int6 | Tiered | Twelve { .. }) => Some(4096),
        (GEFORCE_ADA, Int4 | Int4H(_) | Int5 | Int6 | Tiered | Twelve { .. }) => Some(PACKED),
        _ => None,
    }
}

/// `Dyn::decodes` for a product of `m` rows (more than 64) of a matrix in the 12-bit layout or not (`twelve`), `route` the library's route for a row count; `from`: its rows whatever the route.
fn decodes_by(m: usize, twelve: bool, from: Option<usize>, route: &dyn Fn(i64) -> Result<i32>) -> Result<bool> {
    if let Some(f) = from {
        return Ok(m >= f);
    }
    match route(m as i64)? {
        ROUTE_DECODE | ROUTE_AHEAD => Ok(true),
        // (the prompt kernel past any length here: the table measured no crossover for this layout on this GPU)
        ROUTE_BIG => Ok(!twelve && m >= DECODE_FROM && route(1 << 40)? == ROUTE_BIG),
        _ => Ok(false),
    }
}

/// The kind of the layer `ops` make, for the profile's figures of a layer: its first mixer, and experts or an MLP after it.
fn layer_kind(ops: &[Op]) -> prof::Kind {
    let mixer = ops.iter().find_map(|op| match op {
        Op::Attn(a) if a.window > 0 => Some("sliding attention"),
        Op::Attn(_) => Some("attention"),
        Op::Mla(_) => Some("latent attention"),
        Op::CompAttn { .. } => Some("compressed attention"),
        Op::GdnDelta { .. } => Some("linear attention"),
        Op::KdaDelta { .. } => Some("delta attention"),
        Op::MambaScan { .. } => Some("Mamba-2"),
        Op::ShortConv { .. } => Some("short convolution"),
        _ => None,
    });
    let mlp = |op: &Op| match op {
        Op::GateUpSilu { .. } => true,
        Op::Linear { name, .. } | Op::F8Lin { name, .. } | Op::LinearAt { name, .. } => name.starts_with("MLP"),
        _ => false,
    };
    let body = match ops {
        _ if ops.iter().any(|op| matches!(op, Op::Moe(_))) => "experts",
        _ if ops.iter().any(mlp) => "an MLP",
        _ => "",
    };
    prof::Kind { mixer: mixer.unwrap_or(""), body }
}

/// What `Dyn::rewind` needs of a verify pass: the per-sequence states as they were before it (`states`' sizes), each linear-attention layer's b, a rows then its
/// convolution's input rows (Mix's whole rows) of the pass (`rows` rows of each; None for another kind of layer or another stage's); each n-gram layer's
/// convolution's input rows (its gated value normed, `ngram`); each compressor's two products of the pass's rows (fp32 [rows, 2 W]: its pooling's input, Cp's;
/// by its first state, `comp`); the pass's tokens (the n-gram embedding's last tokens are of them).
struct Verify {
    /// The most rows of a pass it has room for (`Dyn::checked`).
    rows: usize,
    snap: Vec<Buf>,
    keep: Vec<Option<Buf>>,
    /// Each Kimi delta attention layer's inputs of a verify pass's rows, for `rewind` (`kda_room`): the convolution's input rows, then the forget gate's
    /// product rows and the input gate's.
    kda: Vec<Option<Buf>>,
    ngram: Vec<Option<Buf>>,
    comp: Vec<Option<Buf>>,
    tokens: Vec<u32>,
}

/// The bytes of a `Verify`'s buffers for each layer, or each state (`comp`), beside the copy of a sequence's states.
struct VerifySizes {
    keep: Vec<Option<usize>>,
    kda: Vec<Option<usize>>,
    ngram: Vec<Option<usize>>,
    comp: Vec<Option<usize>>,
}

/// Those of a stage of `d` that holds the layers `mine`, for passes of up to `rows` rows.
fn verify_sizes(d: &ModelDesc, mine: std::ops::Range<usize>, rows: usize) -> VerifySizes {
    let of = |f: &dyn Fn(&[Op]) -> Option<usize>| d.layers.iter().enumerate().map(|(l, ops)| f(ops).filter(|_| mine.contains(&l))).collect::<Vec<_>>();
    let ba = d.width(Slot::Ba);
    // (each of this stage's compressors: `rows` rows of its two products, fp32 [2 W] a row, W its windows' width)
    let mut comp = vec![None; d.states.len()];
    for op in d.layers[mine.clone()].iter().flatten() {
        if let Op::Compress { d: w, overlap, state, .. } = *op {
            comp[state] = Some(rows * 2 * (1 + overlap as usize) * w * 4);
        }
    }
    VerifySizes {
        keep: of(&|ops| ops.iter().find_map(|op| if let Op::GdnConv { row, .. } = op { Some(rows * (ba + *row) * 2) } else { None })),
        kda: of(&|ops| kda_room(ops).map(|(row, heads)| rows * (row + heads * 128 + heads) * 2)),
        ngram: of(&|ops| ops.iter().any(|op| matches!(op, Op::NgramAdd(x) if x.conv.is_some())).then(|| rows * d.width(Slot::M) * 2)),
        comp,
    }
}

impl VerifySizes {
    /// All a round of one sequence's guesses keeps to go back in, for the description `d`: these and the copy of the states.
    fn bytes(&self, d: &ModelDesc) -> usize {
        let kept: usize = [&self.keep, &self.kda, &self.ngram, &self.comp].iter().flat_map(|v| v.iter().flatten()).sum();
        kept + d.states.iter().map(|&b| b.max(4)).sum::<usize>()
    }
}

/// What the room of a round of guesses takes for the whole model `d` (`Dyn::make_guess_room`), as the plan counts it: a copy of one sequence's recurrent states and the rows they are run
/// again from. 0 for a model with no such states, and for one whose rounds are not gone back in (`unverifiable_op`). The attention's parts for a round's rows are not in it: they are of
/// the engine's work, as a step's are.
pub(crate) fn guess_room(d: &ModelDesc) -> u64 {
    if d.states.is_empty() || unverifiable_op(d).is_some() {
        return 0;
    }
    verify_sizes(d, 0..d.layers.len(), VERIFY_ROWS).bytes(d) as u64
}

/// The slots `Dyn::trace_ops` records after each operation: the blocks' input and output, the residual's streams and the mixers' and gated residuals' own.
pub const TRACED: [Slot; 10] = [Slot::H, Slot::O, Slot::S, Slot::Hq, Slot::Mid, Slot::Cp, Slot::Mix, Slot::Ba, Slot::Xc, Slot::Core];

// ponytail: the big model's buffers; a draft model's own where one has a block of experts
impl crate::dynamic::experts::NhHost for Dyn {
    fn dev(&self) -> &Dev {
        &self.dev
    }
    fn mark(&self, what: &'static str) {
        let _ = Dyn::mark(self, what);
    }
    fn lib(&self) -> &crate::ffi::Lib {
        &self.lib
    }
    fn dense_by(&self) -> &dyn crate::moe::DenseBy {
        self
    }
    fn mix(&self) -> &Buf {
        &self.big.slots[Slot::Mix as usize]
    }
    fn xc(&self) -> &Buf {
        &self.big.slots[Slot::Xc as usize]
    }
    fn chunk(&self) -> usize {
        self.chunk
    }
    fn moe_scratch(&self) -> &std::cell::OnceCell<crate::moe::MoeScratch> {
        &self.moe_sc
    }
    unsafe fn lin(&self, w: &Mat, x: u64, m: usize, y: u64) -> Result<()> {
        Dyn::lin(self, w, x, m, y)
    }
    unsafe fn gemm(&self, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) -> Result<()> {
        self.kern.gemm_fill(self.dev.stream, x, w, y, m, n, k)
    }
}

impl Dyn {
    /// Each layer's residual (bf16, the pass's rows) after the passes run between `trace_layers(true)` and `trace_layers(false)`, which returns them: a
    /// check's view of each layer (the passes eager: no graph or piece holds a layer's end).
    pub fn trace_layers(&self, on: bool) -> Vec<Vec<u16>> {
        std::mem::replace(&mut *self.trace.borrow_mut(), on.then(Vec::new)).unwrap_or_default()
    }

    /// Whether the layers are traced (`trace_layers`, `trace_ops`, `trace_routes`, `trace_row_routes`): every pass eager, a decode step too.
    pub(crate) fn tracing(&self) -> bool {
        self.trace.borrow().is_some() || self.op_trace.borrow().is_some() || self.routes_traced() || self.pick_trace.borrow().is_some() || self.products_held()
    }

    /// Whether a check holds products (`products::Products`): a development build's alone.
    fn products_held(&self) -> bool {
        #[cfg(feature = "dev")]
        return self.products.on();
        #[cfg(not(feature = "dev"))]
        false
    }

    /// Whether the routers' choices are traced (`trace_routes`, `trace_row_routes`).
    fn routes_traced(&self) -> bool {
        self.route_trace.borrow().is_some() || self.row_routes.borrow().is_some()
    }

    /// Each row's choices of the routers in the passes run between `trace_row_routes(true)` and `trace_row_routes(false)`, which returns them: kept by the row's
    /// sequence (its slot) and place in it, a mixture-of-experts layer each (`RowRoute`), the last pass's that ran the row. What a check compares two runs of one
    /// sequence by, whatever ran beside it. A layer whose block leaves no choices in the experts' scratch adds nothing; traced passes run eager.
    pub fn trace_row_routes(&self, on: bool) -> std::collections::HashMap<(usize, usize), Vec<RowRoute>> {
        std::mem::replace(&mut *self.row_routes.borrow_mut(), on.then(Default::default)).unwrap_or_default()
    }

    /// The choices `trace_row_routes` keeps of row `pos` of sequence `slot`, while it traces.
    pub fn row_route(&self, slot: usize, pos: usize) -> Option<Vec<RowRoute>> {
        self.row_routes.borrow().as_ref().and_then(|m| m.get(&(slot, pos)).cloned())
    }

    /// `trace_row_routes` told that the sequence in `slot` is gone (its slot released): its rows' choices are forgotten, so that a sequence that takes the slot
    /// next is not judged by them.
    pub(super) fn trace_forget(&self, slot: usize) {
        if let Some(m) = self.row_routes.borrow_mut().as_mut() {
            m.retain(|k, _| k.0 != slot);
        }
    }

    /// `trace_row_routes` told that the sequence in `to` now begins with the first `upto` tokens of `from`'s (a start shared): those rows' choices are `from`'s.
    pub(super) fn trace_share(&self, from: usize, to: usize, upto: usize) {
        if let Some(m) = self.row_routes.borrow_mut().as_mut() {
            let shared: Vec<((usize, usize), Vec<RowRoute>)> = (0..upto).filter_map(|p| m.get(&(from, p)).map(|v| ((to, p), v.clone()))).collect();
            m.extend(shared);
        }
    }

    /// The sequence (slot) and place of each of the `n` rows an operation runs on: an operation on one sequence's rows in a pass over several, that sequence's;
    /// else by the pass's parts where it is over several sequences; else the selected sequence's from the tokens it held before the pass.
    fn row_tags(&self, n: usize) -> Vec<(usize, usize)> {
        match self.at.get() {
            Some(k) => (0..n).map(|r| (self.parts[k].slot, self.parts[k].start + r)).collect(),
            None if self.parts.is_empty() => (0..n).map(|r| (self.seq, self.n + r)).collect(),
            None => self.parts.iter().flat_map(|p| (0..p.rows).map(move |r| (p.slot, p.start + r))).take(n).collect(),
        }
    }

    /// `trace_row_routes`' record of an indexer's pick `x` (`Op::IdxPick`) of layer `l` on the rows `at` names, rows `first` on of the operation's `rows` (their
    /// sequences and places `row_tags`'), from the pick's own room as it left it: each row's whole pools of `x.ratio` tokens picked (`tokens`: a pick of tokens, each
    /// taken as its pool, the open one not; else of entries, an entry a pool: a compressed attention's, DeepSeek-V4's) and the scores of every whole pool it could pick
    /// (`at.scores`, `at.emax` a row). A row's picks and scores are read as far as its pick wrote them: its count of picks and the scores of its whole pools; the
    /// rooms past them hold nothing a pick wrote. A row with no more whole pools than a pick takes has every one of them and no scores where the scores are fp32's
    /// (kernels/mla.cu `idx_score` computes none there; the release's arithmetic, `idx_score_bf16`, writes every row's): its record says so, and a choice apart
    /// there is no near tie. The whole pools are those the pick chose among (kernels/mla.cu `idx_pick`'s): beside a window of the row's last `win` tokens (a latent
    /// attention's, `MlaParts::window`; 0: none) those before it, and where the pick keeps the query's own entry whatever it scores (`IdxPick::own`) those before that
    /// entry; the open pool's tokens and the window's are picks of no pool.
    fn trace_row_picked(
        &self,
        p: &Part,
        l: usize,
        x: &mla::IdxPick,
        at: &mla::PickAt,
        (rows, first): (usize, usize),
        (tokens, win): (bool, usize),
    ) -> Result<()> {
        if !std::ptr::eq(p, &self.big) || self.row_routes.borrow().is_none() {
            return Ok(());
        }
        let tags: Vec<(usize, usize)> = self.row_tags(rows).into_iter().skip(first).take(at.rows).collect();
        let n = tags.len();
        let mut cnt = vec![0i32; n];
        self.dev.sync()?;
        // SAFETY: the pick's counts of its rows into host memory of that size; synchronized after.
        unsafe { crate::dev::copy_d2h_async(cnt.as_mut_ptr() as *mut _, at.cnt, cnt.len() * 4, self.dev.stream)? };
        self.dev.sync()?;
        let (ratio, div) = (x.ratio.max(1), if tokens { x.ratio.max(1) as i64 } else { 1 });
        let scored = |whole: usize| !matches!(x.score, mla::IdxScore::F32 { .. }) || whole > x.top_k;
        let mut read = Vec::with_capacity(n);
        for (i, &(_, pos)) in tags.iter().enumerate() {
            let front = pos + 1 - win.min(pos + 1);
            let whole = (if x.own { pos / ratio } else { front / ratio }).min(at.emax);
            let taken = (cnt[i].max(0) as usize).min(at.sk);
            let (mut sel, mut sc) = (vec![0i32; taken], vec![0f32; whole]);
            // SAFETY: row i's picks as far as its count and its whole pools' scores, of the pick's room (`sk` picks and `emax` scores a row), into host memory of
            // those sizes, which lives in `read` until the copies are synchronized below.
            unsafe {
                if taken > 0 {
                    crate::dev::copy_d2h_async(sel.as_mut_ptr() as *mut _, at.sel + (i * at.sk * 4) as u64, taken * 4, self.dev.stream)?;
                }
                if whole > 0 && scored(whole) {
                    crate::dev::copy_d2h_async(sc.as_mut_ptr() as *mut _, at.scores + (i * at.emax * 4) as u64, whole * 4, self.dev.stream)?;
                } else {
                    sc.fill(f32::NAN);
                }
            }
            read.push((whole, sel, sc));
        }
        self.dev.sync()?;
        if let Some(m) = self.row_routes.borrow_mut().as_mut() {
            for ((slot, pos), (whole, sel, sc)) in tags.into_iter().zip(read) {
                let mut pools: Vec<i64> = sel.iter().map(|&t| t as i64 / div).filter(|&q| q >= 0 && (q as usize) < whole).collect();
                (pools.sort_unstable(), pools.dedup());
                let v = m.entry((slot, pos)).or_default();
                v.retain(|c| !(c.layer == l && c.kind == ChoiceKind::Pick));
                v.push(std::rc::Rc::new(Choice { layer: l, kind: ChoiceKind::Pick, chosen: pools, from: ChoiceFrom::Scores(sc) }));
            }
        }
        Ok(())
    }

    /// The routers' choices in the passes run between `trace_routes(true)` and `trace_routes(false)`, which returns them: for each mixture-of-experts
    /// operation in the order run, its layer, the experts a row takes (k), its rows' experts ([rows, k], each row's in the router's order) and the
    /// router's input as the operation read it (bf16, [rows, its width]). A layer whose block leaves no choices in the experts' scratch adds nothing.
    pub fn trace_routes(&self, on: bool) -> Vec<Routes> {
        std::mem::replace(&mut *self.route_trace.borrow_mut(), on.then(Vec::new)).unwrap_or_default()
    }

    /// The routed experts of each mixture-of-experts block as the GPU holds them, decoded on the host (`MoeLayer::held_experts`), in the blocks' order:
    /// a check's view of what a lossless level loaded; a bank's once, its holder's (its readers hold none: `MoeBlock::reads_bank`). None where the model has
    /// no such block, or one with no view of its experts (a cache's, another format's); an error where a block's experts are a lossy level's block codes.
    pub fn held_experts(&self) -> Result<Option<Vec<(Vec<u16>, Vec<u16>)>>> {
        let mut v = Vec::with_capacity(self.big.moe.len());
        // (a bank's readers hold no experts: the bank's block holds them, once)
        for (i, b) in self.big.moe.iter().enumerate().filter(|(_, b)| b.reads_bank().is_none()) {
            let Some((l, _)) = b.resident() else { return Ok(None) };
            match l.held_experts().map_err(|e| e.context(&format!("mixture-of-experts block {i}")))? {
                Some(x) => v.push(x),
                None => return Ok(None),
            }
        }
        Ok((!v.is_empty()).then_some(v))
    }

    /// The router's input of `op` on n rows, read before it runs, where `trace_routes` records its call (`MoeBlock::top_k`): its slot's rows
    /// (`MoeOp::router_input`: H, which the router reads whatever its experts read, a latent block's the normed latent, Muse Spark's Xc; plain experts'
    /// slot, the shortcut's for LongCat-Flash's), bf16.
    fn route_input(&self, p: &Part, op: &Op, n: usize) -> Result<Option<Vec<u16>>> {
        let Op::Moe(m) = *op else { return Ok(None) };
        if !std::ptr::eq(p, &self.big) || !self.routes_traced() || p.moe[m.block].top_k().is_none() {
            return Ok(None);
        }
        self.dev.sync()?;
        let at = m.router_input();
        let mut v = vec![0u16; n * p.d.width(at)];
        p.slots[at as usize].read(0, &mut v)?;
        Ok(Some(v))
    }

    /// `trace_routes`' record of `op` of layer `l` on n rows, with its router's input (`route_input`, read before it ran); and each row's, by its sequence and place
    /// (`trace_row_routes`).
    fn trace_route(&self, p: &Part, l: usize, op: &Op, n: usize, input: Option<Vec<u16>>) -> Result<()> {
        let Op::Moe(MoeOp { block, .. }) = *op else { return Ok(()) };
        // (a draft head's pass whose experts a check keeps: `head_routes`)
        if !std::ptr::eq(p, &self.big) && self.head_routes.borrow().is_some() {
            let (Some(k), Some(sc)) = (p.moe[block].top_k(), self.moe_sc.get()) else { return Ok(()) };
            self.dev.sync()?;
            let mut ids = vec![0i64; n * k];
            sc.ids.read(0, &mut ids)?;
            if let Some(t) = self.head_routes.borrow_mut().as_mut() {
                t.push((l, ids));
            }
            return Ok(());
        }
        if !std::ptr::eq(p, &self.big) || !self.routes_traced() {
            return Ok(());
        }
        let Some(k) = p.moe[block].top_k() else { return Ok(()) };
        let sc = self.moe_sc.get().ok_or_else(|| Error("no mixture-of-experts scratch".into()))?;
        self.dev.sync()?;
        let mut ids = vec![0i64; n * k];
        sc.ids.read(0, &mut ids)?;
        let input = input.ok_or_else(|| Error(format!("layer {l}: the router's input was not read before its experts ran")))?;
        if let Some(m) = self.row_routes.borrow_mut().as_mut() {
            let w = input.len() / n.max(1);
            for (r, tag) in self.row_tags(n).into_iter().enumerate() {
                let v = m.entry(tag).or_default();
                v.retain(|c| !(c.layer == l && c.kind == ChoiceKind::Route));
                let from = ChoiceFrom::Router(input[r * w..(r + 1) * w].to_vec());
                v.push(std::rc::Rc::new(Choice { layer: l, kind: ChoiceKind::Route, chosen: ids[r * k..(r + 1) * k].to_vec(), from }));
            }
        }
        if let Some(t) = self.route_trace.borrow_mut().as_mut() {
            t.push((l, k, ids, input));
        }
        Ok(())
    }

    /// Each operation of layer `layer` in the passes run between `trace_ops(Some(layer))` and `trace_ops(None)`, which returns them: its name and, after it ran,
    /// the values of the slots `TRACED` (the pass's rows, each slot's whole width): a check's view inside a layer.
    pub fn trace_ops(&self, layer: Option<usize>) -> Vec<(String, Vec<Vec<u16>>)> {
        std::mem::replace(&mut *self.op_trace.borrow_mut(), layer.map(|l| (l, Vec::new()))).map(|t| t.1).unwrap_or_default()
    }

    /// `trace_ops`' record of `op` of layer `l` on n rows, where that layer is traced.
    fn trace_op(&self, p: &Part, l: usize, op: &Op, n: usize) -> Result<()> {
        if !std::ptr::eq(p, &self.big) || self.op_trace.borrow().as_ref().is_none_or(|t| t.0 != l) {
            return Ok(());
        }
        let mut slots = Vec::with_capacity(TRACED.len());
        for &sl in &TRACED {
            let mut v = vec![0u16; n * p.d.width(sl)];
            if !v.is_empty() {
                // SAFETY: the slot holds a chunk's rows of its width; the stream is synchronized before the copy is read.
                unsafe { copy_d2h_async(v.as_mut_ptr() as *mut _, p.slot(sl), v.len() * 2, self.dev.stream)? };
            }
            slots.push(v);
        }
        self.dev.sync()?;
        let name = match op {
            Op::Linear { name, .. } => name.to_string(),
            o => format!("{o:?}").split([' ', '(', '{']).next().unwrap_or("").to_string(),
        };
        if let Some(t) = self.op_trace.borrow_mut().as_mut() {
            t.1.push((name, slots));
        }
        Ok(())
    }

    /// A description's model from `dir` by the generic loader (`ModelDesc::mats`, `small`, `ropes`), and a draft model's. `m`: `dir`'s config.json, parsed once
    /// (every constructor below reads the model's images from it).
    pub fn new(dir: &Path, m: &ModelConfig, d: ModelDesc, draft: Option<DraftSpec>, o: &Opts) -> Result<Dyn> {
        let st = Stage::whole(d.layers.len());
        Dyn::new_stage(dir, m, d, draft, st, o)
    }

    /// Stage `st` of the model of `dir` (its layers, and the embedding or the head where it holds them), on `o.device`: a split model's part.
    pub fn new_stage(dir: &Path, m: &ModelConfig, d: ModelDesc, draft: Option<DraftSpec>, st: Stage, o: &Opts) -> Result<Dyn> {
        Dyn::new_with(dir, m, d, draft, st, o, &|_, _| Ok(Vec::new()))
    }

    /// `new_stage` of a description with experts: `experts` reads its blocks of experts (`Op::Moe`'s, in its order) from the checkpoint.
    pub fn new_with(dir: &Path, m: &ModelConfig, d: ModelDesc, draft: Option<DraftSpec>, st: Stage, o: &Opts, experts: &Experts) -> Result<Dyn> {
        Dyn::new_placed(dir, m, d, draft, st, o, experts, &Placing::default())
    }

    /// `new_with`, the stage's packed matrices held as `placing` says.
    #[allow(clippy::too_many_arguments)]
    pub fn new_placed(
        dir: &Path,
        m: &ModelConfig,
        d: ModelDesc,
        draft: Option<DraftSpec>,
        st: Stage,
        o: &Opts,
        experts: &Experts,
        placing: &Placing,
    ) -> Result<Dyn> {
        Dyn::new_placed_tables(dir, m, d, draft, st, o, experts, placing, &|_, _| Ok(None))
    }

    /// `new_placed`, a rotary table of the description's made by `table` where it gives one (the table's index and the positions it holds: a compressed
    /// attention's fp32 tables, which its kernels read, beside a latent attention's bf16 one), else from the description's `ropes` as every other is.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_placed_tables(
        dir: &Path,
        m: &ModelConfig,
        d: ModelDesc,
        draft: Option<DraftSpec>,
        st: Stage,
        o: &Opts,
        experts: &Experts,
        placing: &Placing,
        table: &dyn Fn(usize, usize) -> Result<Option<(Buf, Buf)>>,
    ) -> Result<Dyn> {
        // (the token embedding on the GPU in the host's place, where the plan has room for it and `dir` holds the release's own values of it: else it stays where its description reads it)
        let (mut d, mut placing) = (d, *placing);
        #[cfg(feature = "dev")]
        (placing.embed |= tables::EMBED_HERE.with(std::cell::Cell::get));
        placing.embed &= d.embed != d.lm && tables::on_host(&d, d.embed) && {
            let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
            tables::as_released(&ck, &d.mats[d.embed])
        };
        if placing.embed {
            let embed = d.embed;
            d.host.retain(|&k| k != embed);
        }
        #[cfg(feature = "dev")]
        (placing.layered |= tables::LAYERED_HERE.with(std::cell::Cell::get));
        if let Some(k) = d.layer_table() {
            if !(st.first && st.last) || placing.across || tp::comm().is_some() {
                return err(format!("{}: {}", d.family, crate::runtime::kinds::PerLayerIn::SPLIT_NOT_RUN));
            }
            if placing.layered {
                d.host.retain(|&h| h != k);
            }
        }
        let placing = &placing;
        // (across GPUs a draft head of the model drafts on the last stage, which holds the model's last state (`head::state`) and its LM head; a draft
        // model, or a head elsewhere, is not split)
        let head_drafts = draft.as_ref().is_some_and(|x| matches!(x.desc.first, Op::MtpIn { .. }));
        if draft.is_some() && !(st.first && st.last) && !(head_drafts && st.last) {
            return err("drafting with a model split across GPUs: a draft head of the model's on the last stage alone (not a draft model)");
        }
        if let Some(k) = unnamed(&d) {
            return err(format!(
                "{}: matrix {k} is used and the description names {} (a description its family's loader fills by index)",
                d.family,
                d.mats.len()
            ));
        }
        let dev = Dev::new(o.device)?;
        crate::start::lap(crate::start::KERNELS);
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(16));
        // (the layout by the packed matrices' bytes and what is held beside them: the matrices held as saved, the small tensors as their operations read them)
        let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
        let rows_of = |n: &str| ck.get(n).map(|(_, t)| t.shape[0] as usize);
        let bytes = |k: usize| (d.mats[k].rows * d.mats[k].cols * 2) as u64;
        let (saved, packed): (Vec<usize>, Vec<usize>) = (0..d.mats.len()).filter(|&k| !tables::on_host(&d, k)).partition(|&k| held_as_saved(&d, k, &rows_of));
        let small: u64 = d
            .small
            .iter()
            .enumerate()
            .flat_map(|(i, n)| n.split('|').map(move |m| (i, m)))
            .map(|(i, n)| ck.get(n).map_or(0, |(_, t)| t.shape.iter().product::<u64>() * small_width(&d, i, &t.dtype)))
            .sum();
        let (matrix_bytes, other) = (packed.into_iter().map(bytes).sum(), saved.into_iter().map(bytes).sum::<u64>() + small);
        // (a dense model's hummingbird directory: the matrices it does not code at its level, src/hb_dense.rs)
        let layout = match (stored(dir)?, crate::hb_dense::DenseDir::open(dir)?) {
            (_, Some(h)) => h.rest,
            (Some((l, _)), None) => l,
            (None, None) => choose_layout(o.layout, dev.cc_pair(), dev.total_mem as u64, matrix_bytes, other).0,
        };
        let ch = o.chunk.max(1);
        // (a draft head's guesses, no more than one pass checks)
        let draft = draft.map(|x| match x.desc.first {
            Op::MtpIn { .. } => DraftSpec { k: x.k.min(block::checked_rows(&d, &x.desc) - 1), ..x },
            _ => x,
        });
        let rows_out = draft.as_ref().map_or(1, |x| x.k + 1);
        if rows_out > ch {
            return err(format!("{} draft tokens a round: the chunk ({ch}) must hold them and the last token", rows_out - 1));
        }
        let mp = (o.ctx + o.part_rows() + 16).min(d.max_pos);
        // (a block draft model's rotary tables after the model's: `block::shift_ropes`)
        let flash = draft.as_ref().and_then(|x| block::front(&x.desc));
        let drafters: &[Rope] = draft.as_ref().filter(|_| flash.is_some()).map_or(&[], |x| &x.desc.ropes);
        let ropes: Vec<(Buf, Buf)> = d
            .ropes
            .iter()
            .chain(drafters)
            .enumerate()
            .map(|(k, r)| {
                if let Some(own) = if k < d.ropes.len() { table(k, mp)? } else { None } {
                    return Ok(own);
                }
                let (c, s) = match (&r.scaled, &r.learned) {
                    (Some((inv, af)), Some(name)) => rotary_scaled(&learned_freqs(&ck, name, &inv[..r.pairs.min(inv.len())])?, *af, mp),
                    (None, Some(name)) => return err(format!("a rotary whose frequencies are learned ({name}), given none to scale")),
                    (Some((inv, af)), None) => rotary_scaled(&inv[..r.pairs.min(inv.len())], *af, mp),
                    (None, None) if r.trig64 => rotary64(r.theta, r.dim, r.pairs, mp),
                    (None, None) => rotary(r.theta, r.dim, r.pairs, mp),
                };
                Ok((upload_bytes(crate::weights::as_bytes(&c))?, upload_bytes(crate::weights::as_bytes(&s))?))
            })
            .collect::<Result<_>>()?;
        // (a joined head's row reads the model's state of every row, the final normed one: the final norm an operation of the last layer, `head::norm_rows`)
        if draft.as_ref().is_some_and(|x| head::joined(&x.desc)) {
            head::norm_rows(&mut d);
        }
        let mut want = d.wanted(&st);
        // (a last stage that drafts with the head holds the embedding too: the head reads the row of the token after the model's)
        if head_drafts {
            want[d.embed] = true;
        }
        // (each matrix at its part's layout: `apart`)
        let apart = apart(dir, m, layout, placing)?;
        let own_of = |d: &ModelDesc| apart.as_ref().map_or(Vec::new(), |(parts, of)| layouts_of(d, parts, of));
        let own = own_of(&d);
        let big = load_part(dir, d, layout, threads, ch, rows_out, Some(&want), experts, placing, &own, &dev)?;
        // (a block draft model reads the model's embedding and head: its own copies of them are held to those once the model is there)
        let beside = draft.as_ref().filter(|_| flash.is_some()).map(|x| x.dir);
        // (a draft model is packed lossy here: the big model checks every draft token, so its precision moves only how many are kept; a draft head of the model
        // at the model's layout, a chunk's rows (it reads each prompt row's streams), its rings after the model's, its LM head and embedding the model's)
        let mut draft = match draft {
            None => None,
            Some(x) if matches!(x.desc.first, Op::MtpIn { .. }) => {
                let mut hd = x.desc;
                head::norm_rows(&mut hd);
                head::fits(&big.d, &hd)?;
                head::shift_rings(&mut hd, big.d.rings.len())?;
                if flash.is_some() {
                    block::shift_ropes(&mut hd, big.d.ropes.len());
                }
                let mut want = hd.wanted(&Stage::whole(hd.layers.len()));
                (want[hd.embed], want[hd.lm]) = (false, false);
                let none: &Experts = &|_, _| Ok(Vec::new());
                // (a block draft model's logits: a row each of its guesses; its matrices are all in one layout, for it is another checkpoint, whose names say nothing of the model's parts: beside a
                // model packed here that of the parts no table names, beside a saved one the save's)
                let out = flash.map_or(1, |(block, _, first, _)| block - first);
                let rest = match (&apart, stored(dir)?) {
                    (Some((parts, _)), None) => parts.at(ModelPart::Other),
                    _ => layout,
                };
                let own = if flash.is_some() { vec![rest; hd.mats.len()] } else { own_of(&hd) };
                let p = load_part(x.dir, hd, layout, threads, ch, out, Some(&want), x.experts.unwrap_or(none), &Placing::default(), &own, &dev)?;
                Some(Draft { p, k: x.k, pos: Buf::zeroed(8)?, head: Some(HeadState::default()) })
            }
            Some(x) => Some(Draft {
                p: load_part(x.dir, x.desc, Layout::Int6, threads, 1, 1, None, x.experts.unwrap_or(&|_, _| Ok(Vec::new())), &Placing::default(), &[], &dev)?,
                k: x.k,
                pos: Buf::zeroed(8)?,
                head: None,
            }),
        };
        // (what a draft model's or a release's own draft head's matrices give is guesses, or read by later ones, and nothing of the model reads it)
        for m in draft.iter_mut().flat_map(|x| x.p.mats.iter_mut()) {
            if let Mat::Packed(p) = m {
                p.guesses = true;
            }
        }
        let mut e = Dyn::build(dev, big, draft, ropes, layout, st, o)?;
        if let Some(at) = beside {
            e.own_rows(at, &ck)?;
        }
        e.see_with(dir, m)?;
        Ok(e)
    }

    /// The images of the model in `dir`, where its description has a vision tower (src/dynamic/images.rs): its tower opened on the stage that stages the image
    /// rows (the first, or the model on this GPU whole; a stage after it turns its rows by the same positions), the images' bounds and token set for the
    /// requests' threads (`vision::PREP`), the step graph captured again to read the rows' positions. A tower this engine cannot run leaves the model served
    /// for text, the reason said. A reranker's tower is left closed: its pairs are texts here (src/server/rerank.rs).
    fn see_with(&mut self, dir: &Path, m: &ModelConfig) -> Result<()> {
        if crate::runtime::context::Context::current().embedding.get().is_some_and(|s| s.rank.is_some()) {
            return Ok(());
        }
        match images::Images::open(dir, m, &self.big.d, self.chunk.max(VERIFY_ROWS), &self.dev, self.stage.first) {
            Ok(Some(v)) => {
                eprintln!("images: {}", v.prep.said());
                let _ = crate::vision::PREP.set(v.prep.clone());
                // (a model that reads clips too: how they are read, for the requests' threads)
                if let Some(a) = &v.audio {
                    let h = &a.hearing;
                    eprintln!(
                        "audio: clips of up to {} s (WAV) at {} samples a second, {} a token ({} tokens at most)",
                        crate::audio::MAX_SECONDS,
                        h.rate,
                        h.per_token,
                        h.most_samples() / h.per_token.max(1)
                    );
                    let _ = crate::audio::PREP.set(h.clone());
                }
                self.vis = Some(v);
                if self.graph.is_some() {
                    self.capture_graph()?;
                }
            }
            Ok(None) => {}
            // (a tower the copy read does not hold: a copy of the cache an earlier glyd made, which could not be made again; what to run is said)
            Err(e) => match e.msg.contains("no tensor").then_some(dir).and_then(crate::store::text_alone_hint) {
                Some(hint) => eprintln!("images are off: {}: {hint}", e.msg),
                None => eprintln!("images are off: {}", e.msg),
            },
        }
        Ok(())
    }

    /// Whether the model reads images (its description's vision tower is open).
    pub fn sees(&self) -> bool {
        self.vis.is_some()
    }

    /// The route of the page `img` picked where its model has a router and nothing has said one (`Images::look`): before its place in a prompt is made.
    pub fn look(&mut self, img: &crate::vision::Image) -> Result<()> {
        match &self.vis {
            Some(v) => v.look(&self.dev, &self.kern, img),
            None => Ok(()),
        }
    }

    /// The images of the next `reply`'s prompt (`prompt`, each image's place in it as many image tokens as its rows): read by the tower as the prompt runs. No
    /// image: the prompt's rows at their own positions.
    pub fn set_images(&mut self, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        match self.vis.as_mut() {
            Some(v) => v.set(self.seq, prompt, images),
            None if images.is_empty() => Ok(()),
            None => err("this model reads no images (its description has no vision tower)"),
        }
    }

    /// A model a family's own loader put on the GPU (its matrices, small tensors and rotary tables, in its description's order).
    #[allow(clippy::too_many_arguments)]
    pub fn from_loaded(
        dev: Dev,
        d: ModelDesc,
        mats: Vec<Mat>,
        small: Vec<Buf>,
        moe: Vec<Box<dyn MoeBlock>>,
        ropes: Vec<(Buf, Buf)>,
        layout: Layout,
        st: Stage,
        o: &Opts,
    ) -> Result<Dyn> {
        Dyn::from_loaded_f8(dev, d, mats, Vec::new(), small, moe, ropes, layout, st, o)
    }

    /// `from_loaded` with FP8 matrices too (`Op::F8Lin`'s).
    #[allow(clippy::too_many_arguments)]
    pub fn from_loaded_f8(
        dev: Dev,
        d: ModelDesc,
        mats: Vec<Mat>,
        f8: Vec<crate::f8::F8Mat>,
        small: Vec<Buf>,
        moe: Vec<Box<dyn MoeBlock>>,
        ropes: Vec<(Buf, Buf)>,
        layout: Layout,
        st: Stage,
        o: &Opts,
    ) -> Result<Dyn> {
        Dyn::from_parts(
            dev,
            d,
            Loaded { mats, f8, small, small_sc: Vec::new(), moe, ram: None, host: Vec::new(), mixes: Default::default() },
            ropes,
            layout,
            st,
            o,
        )
    }

    /// A model its family's loader put on the GPU, whatever it holds (`Loaded`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(dev: Dev, d: ModelDesc, l: Loaded, ropes: Vec<(Buf, Buf)>, layout: Layout, st: Stage, o: &Opts) -> Result<Dyn> {
        let big = Part::from_loaded(d, l, o.chunk.max(1), 1)?;
        Dyn::build(dev, big, None, ropes, layout, st, o)
    }

    /// `from_parts` with the model's draft head (`head`: its description, `lower::draft_head`'s, and its tensors as the loader made them) drafting `k` tokens a
    /// round, as `DraftSpec` gives one to the generic loader: the whole model on one GPU, the head's rings after the model's, its LM head and embedding the model's;
    /// its logits a row of each draft of a block (`MtpFront::Block`), else one.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_drafting(
        dev: Dev,
        d: ModelDesc,
        l: Loaded,
        ropes: Vec<(Buf, Buf)>,
        layout: Layout,
        st: Stage,
        o: &Opts,
        head: (ModelDesc, Loaded, usize),
    ) -> Result<Dyn> {
        let (mut hd, hl, k) = head;
        let (ch, k) = (o.chunk.max(1), k.min(VERIFY_ROWS - 1));
        if !(st.first && st.last) || !matches!(hd.first, Op::MtpIn { .. }) {
            return err("a draft head of the model's own on the whole model on one GPU");
        }
        // (a block's drafts' logits, a row each, and the row the Markov head's product is made in)
        let block = match hd.first {
            Op::MtpIn { front: MtpFront::Block { block, .. }, .. } => block,
            _ => 0,
        };
        if (k + 1).max(block) > ch {
            return err(format!("{k} draft tokens a round, a block of {block}: the chunk ({ch}) must hold them and the last token"));
        }
        let big = Part::from_loaded(d, l, ch, k + 1)?;
        head::fits(&big.d, &hd)?;
        head::shift_rings(&mut hd, big.d.rings.len())?;
        let p = Part::from_loaded(hd, hl, ch, if block > 0 { block + 1 } else { 1 })?;
        let draft = Draft { p, k, pos: Buf::zeroed(8)?, head: Some(HeadState::default()) };
        Dyn::build(dev, big, Some(draft), ropes, layout, st, o)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(dev: Dev, big: Part, draft: Option<Draft>, ropes: Vec<(Buf, Buf)>, layout: Layout, stage: Stage, o: &Opts) -> Result<Dyn> {
        let lib = Lib::find()?;
        let kern = Kern::load(&dev)?;
        let kg = KernG4::load(&dev)?;
        let k35 = Kern35::load(&dev)?;
        let kmamba = KernMamba2::load(&dev)?;
        let kconv = KernShortConv::load(&dev)?;
        let mut ka = attn::KernAttn::load(&dev)?;
        let skinny = crate::skinny::SkinnyKern::load(&dev)?;
        let mut many = crate::dense_hopper::DenseHopper::load(&dev)?;
        if let Some(k) = &mut many {
            // (every matrix that `lin` or a block's `dense` may be given: the model's own, a draft head's, and those that their blocks of experts hold; and those of the layers that are copied from the computer's memory before they
            // run, one after another to the same place)
            let parts = || std::iter::once(&big).chain(draft.as_ref().map(|x| &x.p));
            let name = |p: &Part, i: usize| p.d.mats[i].members.join(" + ");
            let own = parts().flat_map(|p| p.mats.iter().enumerate().filter_map(move |(i, m)| Some((name(p, i), m.packed_opt()?))));
            let of_blocks = parts().flat_map(|p| p.moe.iter().enumerate()).flat_map(|(n, b)| {
                let latent = b
                    .resident()
                    .and_then(|r| r.1)
                    .into_iter()
                    .flat_map(|(a, b)| [("a projection to the experts' width", a), ("a projection from the experts' width", b)]);
                let shared =
                    b.shared().into_iter().flat_map(|sx| [("the shared expert, its first matrix", &sx.up), ("the shared expert, its second matrix", &sx.down)]);
                latent.filter_map(|(what, m)| Some((what, m.packed_opt()?))).chain(shared).map(move |(what, m)| (format!("block {n} of experts: {what}"), m))
            });
            let copied = parts()
                .filter_map(|p| Some((p, p.ram.as_ref()?)))
                .flat_map(|(p, r)| r.held(crate::dense_hopper::scales).map(move |(i, at, scales)| (name(p, i), at, scales)));
            for none in k.read_scales(dev.stream, own.chain(of_blocks).filter(|x| x.1.holds_its_bytes()).map(|(name, p)| (name, &p.pack)), copied)? {
                eprintln!("{none}: a scale of 128 or more in its pack, or one that is no number: prompts are multiplied by it the slower way");
            }
        }
        let (ch, one) = (o.chunk.max(1), o.part_rows());
        let rows_out = draft.as_ref().map_or(1, |x| x.k + 1);
        let checked = draft.as_ref().filter(|x| x.head.is_some()).map_or(VERIFY_ROWS, |x| VERIFY_ROWS.max(x.k + 1));
        let ctx = o.ctx.div_ceil(16) * 16;
        let d = &big.d;
        let ops = || d.layers[stage.layers.0..stage.layers.1].iter().flatten();
        ka.first_rows(ops().filter_map(|op| if let Op::Attn(a) = op { Some((a.d, a.nq)) } else { None }))?;
        let rings_used: std::collections::HashSet<usize> = ops().flat_map(Op::rings).collect();
        let whole = stage.first && stage.last;
        let (mut ring_off, mut ring_cap, mut at, mut at_v) = (Vec::new(), Vec::new(), 0u64, 0u64);
        // (a draft head's rings after the model's: its operations name them so, `head::shift_rings`)
        let head_rings: &[Ring] = draft.as_ref().filter(|x| x.head.is_some()).map_or(&[], |x| &x.p.d.rings);
        for (i, r) in d.rings.iter().chain(head_rings).enumerate() {
            // (the stage's rings, and a draft head's on the stage that drafts)
            let cap = if !whole && !rings_used.contains(&i) && i < d.rings.len() { 0 } else { r.rows(ctx, one) };
            ring_off.push((at, at_v));
            ring_cap.push(cap);
            at += (cap * r.nk * r.d * 2) as u64;
            at_v += if r.values { (cap * r.nk * r.d * 2) as u64 } else { 0 };
        }
        let (kc, vc) = (Buf::zeroed(at as usize)?, Buf::zeroed(at_v.max(4) as usize)?);
        let states_used: std::collections::HashSet<usize> = ops().flat_map(Op::states).collect();
        let state_bytes: Vec<usize> = d.states.iter().enumerate().map(|(i, &b)| if whole || states_used.contains(&i) { b.max(4) } else { 4 }).collect();
        let states = Buf::zeroed_parts(&state_bytes)?;
        let (heads, dmax) = heads_beside(&d, draft.as_ref().map(|x| &x.p.d));
        let embed_ids = Buf::new(8 * ch)?;
        let (pos, st, lse) = (Buf::zeroed(4 * ch)?, Buf::zeroed(16)?, Buf::zeroed(4)?);
        // (and for a pass of a block draft model's whole blocks, which a round of fewer guesses has too)
        let part_rows = draft.as_ref().map_or(rows_out, |x| rows_out.max(block::pass_rows(&x.p.d, rows_out)));
        let part = Buf::zeroed(rows::StepRoom::parts((heads, dmax), part_rows))?;
        let attns = || ops().filter_map(|op| if let Op::Attn(a) = op { Some(a) } else { None });
        let every = d.layers.iter().flatten().filter_map(|op| if let Op::Attn(a) = op { Some(a) } else { None });
        let ldec = attn::LibDecode::new(&lib, attns(), every, ch, rows_out.max(VERIFY_ROWS), ctx)?;
        // (one scratch for all the mixture-of-experts layers, made for a chunk's rows of a layer of each shape among them: in most families they are alike
        // and the first is all of them; Ling's differ by layer, a SwiGLU limit on some, and a layer with one has an activation of its own kernel, whose rows
        // a scratch made for a layer without one does not hold)
        // (a block that runs its own launches makes it the first time it runs: `NhHost::moe_scratch`)
        let moe_sc = std::cell::OnceCell::new();
        if big.moe.first().is_some_and(|b| b.resident().is_some()) {
            let all: Vec<&crate::moe::MoeLayer> = big.moe.iter().filter_map(|b| b.resident()).map(|x| x.0).collect();
            let keys: Vec<_> = all.iter().map(|l| l.scratch_key()).collect();
            // (and a draft head's blocks, of its own experts' shapes)
            let mut layers: Vec<&crate::moe::MoeLayer> = crate::moe::first_of_each(&keys).into_iter().map(|i| all[i]).collect();
            layers.extend(draft.iter().flat_map(|x| x.p.moe.iter()).filter_map(|b| b.resident()).map(|x| x.0));
            let _ = moe_sc.set(crate::moe::MoeScratch::new(&dev, &lib, &layers, ch)?);
        } else if !big.moe.is_empty() && big.moe.iter().all(|b| b.core().is_some()) {
            // (blocks that run their own launches over cores all on the GPU (the latent block's): the scratch made here too, for a layer of each shape)
            let all: Vec<&crate::moe::MoeLayer> = big.moe.iter().filter_map(|b| b.core()).collect();
            let keys: Vec<_> = all.iter().map(|l| l.scratch_key()).collect();
            let layers: Vec<&crate::moe::MoeLayer> = crate::moe::first_of_each(&keys).into_iter().map(|i| all[i]).collect();
            let _ = moe_sc.set(crate::moe::MoeScratch::new(&dev, &lib, &layers, ch)?);
        }
        // (a group whose GPUs hold whole experts: every block of the model's so, or a refusal in words before anything runs)
        let mut moe_sc = moe_sc;
        if let Some(c) = tp::comm().filter(|c| c.wide().is_some()) {
            let layers: Vec<&crate::moe::MoeLayer> = big.moe.iter().filter_map(|b| b.core()).filter(|l| l.wide.is_some()).collect();
            if let Some(why) = wide::refused_ops(d) {
                return err(format!("--wide-experts: {why}"));
            }
            match moe_sc.get_mut() {
                Some(sc) if !layers.is_empty() && layers.len() == big.moe.len() => sc.widen(&layers, c.n)?,
                _ => return err("--wide-experts: this family's loader does not spread its experts whole over GPUs yet"),
            }
        }
        // the decoded-then-dense way, as Qwen3.5's engine chooses it: the library's dense product off Ada, our own on Ampere and Ada; made where a matrix takes it at a
        // chunk's rows (`decodes`: the most rows a product has; past its first row count a matrix keeps that way)
        let want = crate::tune!("GLYD_ENGINE_GEMM").unwrap_or_default();
        let gpu_code = lib.gpu()? as i64;
        let decode_from = crate::tune!("GLYD_ENGINE_DECODE_FROM").and_then(|v| v.parse().ok());
        let packed: Vec<&PackBuf> = (0..big.mats.len()).filter(|&k| k != d.lm && k != d.embed).filter_map(|k| big.mats[k].packed_opt()).collect();
        let mut decoding = false;
        if d.decoded {
            for p in &packed {
                decoding |= Dyn::decodes(&lib, gpu_code, decode_from, p, ch)?;
            }
        }
        // (the dense product's choice, by V8a's table: gpu_ops::dense_choice)
        let (try_blas, may_own) = crate::gpu_ops::dense_choice((crate::vendor::here().like)(dev.cc), &want);
        let blas = if decoding && try_blas { crate::ffi::Blas::find() } else { None };
        let own = decoding && may_own && (want == "own" || blas.is_none());
        // (the blocks' own matrices too: the experts')
        let block_shapes: Vec<(i64, i64, bool)> = big.moe.iter().flat_map(|b| b.pack_shapes()).collect();
        let biggest = packed.iter().map(|p| (p.pack.rows * p.pack.cols) as usize).chain(block_shapes.iter().map(|s| (s.0 * s.1) as usize)).max().unwrap_or(8);
        let scratch_w = if blas.is_some() || own { Buf::new(biggest * 2)? } else { Buf::new(16)? };
        // (a dense model's matrices at the hummingbird level: their products' kernels and scratch, the decoded way's for a prompt's chunk where the GPU runs the
        // engine's own dense product)
        let hb_shapes: Vec<(usize, usize)> = big.mats.iter().filter_map(|m| if let Mat::Hb(h) = m { Some((h.rows, h.cols)) } else { None }).collect();
        let hbd = match hb_shapes.is_empty() {
            true => None,
            false => Some(crate::hbd_mat::HbdKern::new(&dev, &hb_shapes, ch, (crate::vendor::here().like)(dev.cc).0 >= 8)?),
        };
        // the library's workspace: every row count a layer's product takes, the heads' at the rows they read, the draft model's at one row
        let mut shapes: Vec<(i64, i64, bool)> = packed.iter().map(|p| (p.pack.rows, p.pack.cols, p.pack.is_twelve())).collect();
        shapes.extend(block_shapes.iter().copied());
        shapes.sort_unstable();
        shapes.dedup();
        let mut need = 0usize;
        // (a shape whose every matrix the product of many rows takes, by one of them: at such counts the library's product and its room, whole sums a split of the columns on Hopper, are not used)
        let by_many = |s: &(i64, i64, bool)| -> Option<&PackBuf> {
            let k = many.as_ref().filter(|_| !rows::exact() && !block_shapes.contains(s))?;
            let mut of = packed.iter().copied().filter(|p| (p.pack.rows, p.pack.cols, p.pack.is_twelve()) == *s);
            of.clone().all(|p| k.reads(&p.pack)).then(|| of.next()).flatten()
        };
        for s in &shapes {
            let taken = by_many(s);
            for m_ in 1..=ch {
                if !taken.is_some_and(|p| many.as_ref().is_some_and(|k| k.takes(&p.pack, m_))) {
                    need = need.max(lib.linear_workspace(s.2, s.0, s.1, m_ as i64)?);
                }
            }
        }
        if let Some(lm) = big.mats[d.lm].packed_opt() {
            // (and a block draft head's rows, each a draft's)
            let rows = draft.as_ref().map_or(rows_out, |x| rows_out.max(x.p.logits.rows()));
            need = need.max(lib.linear_workspace(lm.pack.is_twelve(), lm.pack.rows, lm.pack.cols, rows as i64)?);
        }
        // (the FP8 matrices' products: every row count a call takes, up to 64; a family's own list, and the matrices held as released, the draft's too)
        let held_f8 = |p: &Part| p.mats.iter().filter_map(|m| if let Mat::F8(f) = m { Some((f.n, f.k)) } else { None }).collect::<Vec<_>>();
        let mut f8_shapes: Vec<(usize, usize)> = big
            .f8
            .iter()
            .chain(draft.iter().flat_map(|d| d.p.f8.iter()))
            .map(|m| (m.n, m.k))
            .chain(held_f8(&big))
            .chain(draft.as_ref().map_or(Vec::new(), |d| held_f8(&d.p)))
            .collect();
        f8_shapes.sort_unstable();
        f8_shapes.dedup();
        for &(n, k) in &f8_shapes {
            for m_ in 1..=ch.min(64) as i64 {
                need = need.max(lib.f8_linear_workspace(n as i64, k as i64, m_)?);
            }
        }
        // (DeepSeek-V4's grouped low rank as the experts' product: each group a stack's expert)
        if let Some(g) = d.v4.as_ref().map(|v| v.o_groups).filter(|&g| g > 0) {
            for m in big.f8.iter().chain(draft.iter().flat_map(|d| d.p.f8.iter())).filter(|m| m.n % g == 0 && (m.n / g) % 64 == 0) {
                need = need.max(m.moe_workspace(&lib, g, ch.min(64), g)?);
            }
        }
        if let Some(dr) = &draft {
            // (a draft model's products at one row; a draft head's at a chunk's rows, a head of the model's streams' front product at a stream a row, and its
            // experts' own products)
            let streams = if matches!(dr.p.d.first, Op::MtpIn { front: MtpFront::Streams { .. }, .. }) { dr.p.d.streams().max(1) } else { 1 };
            let most = if dr.head.is_some() { ch * streams } else { 1 };
            let mut ds: Vec<(i64, i64, bool)> = dr.p.mats.iter().filter_map(Mat::packed_opt).map(|m| (m.pack.rows, m.pack.cols, m.pack.is_twelve())).collect();
            ds.extend(dr.p.moe.iter().flat_map(|b| b.pack_shapes()));
            ds.sort_unstable();
            ds.dedup();
            for m_ in 1..=most as i64 {
                for &(oo, kk, twelve) in &ds {
                    need = need.max(lib.linear_workspace(twelve, oo, kk, m_)?);
                }
            }
        }
        // (exact replies: a prompt's rows take the prompt kernel's tile at every length, the head's too)
        if rows::exact() {
            for p in packed.iter().copied().chain(big.mats[d.lm].packed_opt()) {
                need = need.max(crate::fold::even_room(p.whole_rows(), p.pack.cols as usize));
            }
        }
        // (the product of many rows adds up the tiles that its blocks share in the same place, whichever matrix comes to it: a layer's, the head's, a draft model's)
        if let Some(k) = &many {
            need = need.max(k.room());
        }
        let ws = Buf::zeroed(need)?;
        let done = Buf::zeroed(4 << 18)?;
        let aside = aside::made(&lib, &skinny, &[Some(&big), draft.as_ref().map(|x| &x.p)], many.is_some(), ch)?;
        let host = Pinned::new(4096)?;
        let (kglm, kmoe, hcp) = (crate::kern::KernGlm::load(&dev)?, crate::moe::MoeKern::load(&dev)?, Buf::zeroed(ch * 24 * 4)?);
        // (the split mixing projection's sums: as the model's streams round, one buffer for every block's)
        let round = d.layers.iter().flatten().find_map(|op| if let Op::StreamsPre { round, .. } = *op { Some(round) } else { None });
        let hc_part = Buf::zeroed(round.map_or(Ok(1), |r| residual::part_words(r, ch, d.hidden))? * 4)?;
        let kres = residual::KernRes::load(&dev)?;
        let kblock = draft.as_ref().map(|x| block::BlockRun::new(&dev, &x.p.d)).transpose()?.flatten();
        // (a round of one sequence: as many guesses in a pass as a block has. A head that follows a server's sequences has room for theirs, `Dyn::follow_room`)
        let guesses = |x: &Draft| block::front(&x.p.d).map_or(1, |f| f.0);
        let drawn = draft.as_ref().map(|x| drawn::Drawn::new(&x.p.d, (guesses(x), x.k + 1), x.k, 1)).transpose()?.flatten();
        let moe_inv = Buf::zeroed(ch * 32 * 4)?;
        let moes = || d.layers.iter().flatten().filter_map(|op| if let Op::Moe(m) = op { Some(m) } else { None });
        let ngram = d.layers.iter().flatten().any(|op| matches!(op, Op::NgramRows(_)));
        let tok = if moes().any(|m| m.hash.is_some()) || ngram { Some(Buf::zeroed(ch * 4)?) } else { None };
        let hosted = tables::Hosted::new(&big, stage.layers, ch)?;
        let qx = d.layers.iter().flatten().any(|op| {
            matches!(
                op,
                Op::StreamsPre { mix: StreamsMix::Gated { .. }, .. }
                    | Op::GatedNorm { sigmoid: true, .. }
                    | Op::IdxMean { .. }
                    | Op::IdxRegions(_)
                    | Op::IdxDash(_)
                    | Op::NgramRows(_)
                    | Op::NgramAdd(_)
            ) || matches!(op, Op::Attn(a) if a.picked)
        });
        let kqx = if qx { Some(crate::kern::qwen4x::KernQx::load(&dev)?) } else { None };
        // (exact replies keep the launches whose sums they were made by)
        let by_parts = if qx && d.streams() > 1 && d.width(Slot::Mid) > 0 && !rows::exact() { crate::mix_parts::most_rows(&dev).min(ch) } else { 0 };
        let mix = if by_parts > 0 { Some(crate::mix_parts::MixParts::new(&dev, by_parts, d.width(Slot::S), d.width(Slot::Mid))?) } else { None };
        let picks = picked::PickRun::new(d, ch)?;
        // (a window that keeps the prompt: each row's mask is made of its sequence's prompt length as the host holds it when the pass is launched, which a
        // draft model's passes, a stage of a model cut over GPUs and a group of GPUs are not told)
        if keeps_prompt(d) && (draft.is_some() || !whole || tp::comm().is_some()) {
            return err(format!(
                "{}: {}: with a draft model ({}), its layers cut over GPUs ({}) or a group of GPUs ({}); it runs on one GPU, alone",
                d.family,
                crate::runtime::kinds::Attn::PROMPT_KEPT_NOT_RUN,
                draft.is_some(),
                !whole,
                tp::comm().is_some()
            ));
        }
        // (a model that writes in blocks: one GPU's passes of whole blocks, with nothing drafted beside them)
        if d.blocks.is_some() && (draft.is_some() || !whole || tp::comm().is_some()) {
            return err(format!(
                "{}: a text diffusion model with a draft model ({}), its layers cut over GPUs ({}) or a group of GPUs ({}): it runs on one GPU, with none",
                d.family,
                draft.is_some(),
                !whole,
                tp::comm().is_some()
            ));
        }
        // (the rule its blocks are written by, refused here where the setting names one it cannot take)
        if let Some(b) = &d.blocks {
            crate::denoise::Rule::of(b, std::env::var(crate::denoise::SETTING).ok().as_deref())?;
        }
        // (masks for every position a sequence can hold: the positions the rotary's tables are made for)
        let kept = picked::KeptRun::new(d, ch, (ctx + one + 16).min(d.max_pos))?;
        let ones = if moes().any(|m| m.weigh_act) {
            let k = big
                .moe
                .iter()
                .chain(draft.iter().flat_map(|x| x.p.moe.iter()))
                .filter_map(|b| b.resident())
                .map(|(l, _)| l.cfg.router.top_k)
                .max()
                .unwrap_or(crate::moe::MAX_TOPK);
            let b = Buf::new(ch * k * 4)?;
            b.write(0, &vec![1f32; ch * k])?;
            Some(b)
        } else {
            None
        };
        let (km, mla) = (mla::KernMla::load(&dev)?, mla::MlaRun::new(d, &big.mats, ch, ctx)?);
        let v4 = match &d.v4 {
            Some(v) => Some(deepseek_v4::V4Run::new(&dev, d, v, ch, ctx)?),
            None => None,
        };
        let bytes = big.bytes() + draft.as_ref().map_or(0, |x| x.p.bytes());
        // (a draft head of the model's streams adds the embedding's product to each stream: weights of one, fp32 [chunk, streams])
        let head_ones = match &draft {
            Some(x) if matches!(x.p.d.first, Op::MtpIn { front: MtpFront::Streams { .. }, .. }) => {
                let w = ch * x.p.d.streams().max(1);
                let b = Buf::new(w * 4)?;
                b.write(0, &vec![1f32; w])?;
                Some(b)
            }
            _ => None,
        };
        // (the Mamba-2 scan's chunked workspace, for its most heads and groups, where it runs in five launches; and what its chunks beside one another take, for the most rows a pass has of one sequence:
        // not where replies are exact, which keep the scan in one launch)
        let scans =
            ops().filter_map(|op| if let Op::MambaScan { nh, ng, .. } = *op { Some((nh, ng)) } else { None }).reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)));
        let scan_parts = scans.filter(|_| !rows::exact()).map_or(Ok(None), |(nh, _)| ScanParts::sized(&dev, nh, one))?;
        let ssd = scans.filter(|_| !crate::kern::mamba2::one_launch(&dev)).map(|(nh, ng)| SsdWs::sized(nh, ng, ch)).transpose()?;
        // (the gated delta rule's two passes over a prompt, where this GPU takes them: their scratch, likewise)
        let gdn = ops()
            .filter_map(|op| if let Op::GdnDelta { nk, nv, .. } = *op { Some((nk, nv)) } else { None })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
            .filter(|_| match crate::tune!("GLYD_ENGINE_GDN").as_deref() {
                Some(way) => way == "two-pass",
                None => crate::kern::qwen35::two_passes(crate::fold::gpu_code(dev.cc_pair(), &dev.name), dev.sms, rows::exact()),
            })
            .map(|(nk, nv)| GdnWs::sized(nk, nv, ch))
            .transpose()?;
        // (the rule with a decay for each key channel, likewise; a development build's GLYD_ENGINE_KDA: two-pass, or one-pass)
        let kda = ops()
            .filter_map(|op| if let Op::KdaDelta { heads, .. } = *op { Some(heads) } else { None })
            .max()
            .filter(|_| match crate::tune!("GLYD_ENGINE_KDA").as_deref() {
                Some(way) => way == "two-pass",
                None => crate::kern::glm::two_passes(dev.cc, dev.sms, rows::exact()),
            })
            .map(KdaWs::sized)
            .transpose()?;
        let mut e = Dyn {
            dev,
            lib,
            kern,
            kg,
            k35,
            kmamba,
            kconv,
            ka,
            ldec,
            km,
            skinny,
            many,
            aside,
            big,
            draft,
            lookup: None,
            drafter_said: None,
            guesses_said: false,
            rounds_n: [0; 3],
            layout,
            ropes,
            ring_off,
            ring_cap,
            kc,
            vc,
            states,
            embed_ids,
            pos,
            st,
            lse,
            host_sampling: crate::tune!("GLYD_ENGINE_HOST_SAMPLING").is_some(),
            part,
            ssd,
            scan_parts,
            kda,
            gdn,
            moe_sc,
            start: std::cell::Cell::new(0),
            prepped: std::cell::Cell::new(false),
            picks_prepared: std::cell::Cell::new(None),
            ws,
            done,
            blas,
            own,
            scratch_w,
            hbd,
            hbd_rec: std::cell::OnceCell::new(),
            gpu_code,
            decode_from,
            chunked: crate::tune!("GLYD_ENGINE_GDN").as_deref() != Some("recurrent"),
            graph: None,
            host,
            n: 0,
            chunk: ch,
            one,
            share: 1.0,
            planned: None,
            planned_guesses: None,
            ctx,
            split_rows: rows_out,
            bytes,
            // (GLYD_PROF=1: every pass's operations timed, the step graph's inside it)
            prof: prof::on().then(Default::default),
            gmarks: Vec::new(),
            spare: Default::default(),
            layer: std::cell::Cell::new(None),
            loose: std::cell::Cell::new(0),
            dump: match crate::tune!("GLYD_OP_DUMP") {
                Some(path) => {
                    static ENGINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    let n = ENGINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let f = std::fs::File::create(format!("{path}.{n}")).map_err(|e| Error(format!("{path}.{n}: {e}")))?;
                    Some(std::cell::RefCell::new((f, 0)))
                }
                None => None,
            },
            replayed: std::cell::Cell::new(false),
            capturing: std::cell::Cell::new(false),
            queued: std::cell::Cell::new(0.0),
            cands: Default::default(),
            stage,
            v4,
            kglm,
            kmoe,
            kres,
            kblock,
            drawn,
            hcp,
            hc_part,
            moe_inv,
            tok,
            hosted,
            ones,
            head_ones,
            kqx,
            mix,
            trace: std::cell::RefCell::new(None),
            op_trace: std::cell::RefCell::new(None),
            #[cfg(feature = "dev")]
            products: Default::default(),
            route_trace: std::cell::RefCell::new(None),
            row_routes: std::cell::RefCell::new(None),
            picks,
            kept,
            prompts: Vec::new(),
            mla,
            verify: None,
            verifying: std::cell::Cell::new(false),
            checked,
            ahead: std::cell::Cell::new(false),
            head_routes: std::cell::RefCell::new(None),
            pending: None,
            vpart: None,
            one_room: false,
            seqs: vec![None],
            seq: 0,
            snaps: Vec::new(),
            named: snaps::Snaps::none(),
            pool_copies: None,
            places: places::Places::default(),
            held: held_rows::Held::default(),
            follows: None,
            guess_rows: Vec::new(),
            drafts_beside: false,
            head_whole: false,
            snap_n: Vec::new(),
            written: Default::default(),
            parts: Vec::new(),
            at: std::cell::Cell::new(None),
            head_rows: Vec::new(),
            lead: std::cell::Cell::new(0),
            dec: std::cell::Cell::new(usize::MAX),
            few: read_rows::Few::default(),
            at_once: at_once::AtOnce::default(),
            exact_checked: false,
            exact_one: false,
            rgraphs: Vec::new(),
            rgraph_on: false,
            rplayed: std::cell::Cell::new(None),
            rows_replays: std::cell::Cell::new(0),
            rows_eager: std::cell::Cell::new(0),
            one_replays: std::cell::Cell::new(0),
            rows_lost: std::cell::Cell::new(0),
            pieces: Default::default(),
            both: std::cell::Cell::new(false),
            exact_pass: std::cell::Cell::new(false),
            #[cfg(feature = "dev")]
            other_order: Default::default(),
            #[cfg(feature = "dev")]
            stream_most: Default::default(),
            exact_ws: std::cell::OnceCell::new(),
            exact_most: std::cell::OnceCell::new(),
            #[cfg(feature = "dev")]
            blocks_held: None,
            #[cfg(feature = "dev")]
            blocks_past: Default::default(),
            #[cfg(feature = "dev")]
            rounds_to: Default::default(),
            together: 0,
            pmode: std::cell::Cell::new(pieces::Mode::Eager),
            pcap: Default::default(),
            popen: std::cell::Cell::new(false),
            pplayed: std::cell::Cell::new(None),
            psplice: Default::default(),
            pcount: std::cell::Cell::new(0),
            piece_replays: std::cell::Cell::new(0),
            graphs_off: std::cell::Cell::new(false),
            pick_trace: std::cell::RefCell::new(None),
            #[cfg(feature = "dev")]
            beside: Default::default(),
            rows_late: std::cell::Cell::new(0),
            dcalls: std::cell::Cell::new(0),
            gcalls: 0,
            paged: None,
            kv12: None,
            lossless: None,
            swap: None,
            host_kv: None,
            cache_full: None,
            regraph: false,
            asleep: None,
            lanes: None,
            gaps: None,
            draws: Vec::new(),
            status_from: None,
            row_procs: Vec::new(),
            row_draws: Vec::new(),
            row_laid: Vec::new(),
            laid: None,
            procg: None,
            sums: None,
            score: None,
            ends: None,
            qroom: None,
            owed: 0,
            vis: None,
            lora: None,
        };
        e.hold_mixes()?;
        // (a group of GPUs: every one's engine made before any one's first pass, src/dynamic/tp.rs)
        if let Some(c) = tp::comm() {
            c.barrier()?;
        }
        // (a block that reads the router's choices on the host, an expert cache's, is not captured; nor a model whose attention's window keeps the prompt,
        // whose masks are made of each row's prompt length as the host holds it when a pass is launched: every pass of it is eager, the pieces' and the
        // decode rows' graphs with it, which are taken where this one is)
        // (nor a model that writes in blocks: a graph is a step's of a row a sequence, which it never runs)
        if o.graph
            && !keeps_prompt(&e.big.d)
            && e.big.d.blocks.is_none()
            && e.big.moe.iter().all(|b| !b.reads_host() && (b.resident().is_some() || b.graphable()))
        {
            e.capture_graph()?;
            e.rgraph_on = true;
        }
        Ok(e)
    }

    pub fn desc(&self) -> &ModelDesc {
        &self.big.d
    }

    /// The big model's weights on the GPU (a draft model's not counted).
    pub fn weights_bytes(&self) -> usize {
        self.big.bytes()
    }

    pub fn describe(&self) -> String {
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let (free, total) = self.dev.mem_info().unwrap_or((0, 0));
        let dr = self.draft.as_ref().map_or(String::new(), |x| format!("; draft model {:.3} GiB, {} draft tokens a round", gib(x.p.bytes()), x.k));
        format!(
            "{} (sm_{}{}): {} on the dynamic engine, {} layers, weights {:.3} GiB (layout {:?}), KV {:.3} GiB ({} positions), {:.2} of {:.2} GiB in use{dr}",
            self.dev.name,
            self.dev.cc.0,
            self.dev.cc.1,
            self.big.d.family,
            if self.stage.first && self.stage.last {
                self.big.d.layers.len().to_string()
            } else {
                format!("{}..{} of {}", self.stage.layers.0, self.stage.layers.1, self.big.d.layers.len())
            },
            gib(self.big.bytes()),
            self.layout,
            gib(self.kc.bytes + self.vc.bytes),
            self.ctx,
            gib(total - free),
            gib(total)
        )
    }

    pub fn has_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// The selected sequence's graph of a step of one row where the step may replay it: a traced pass, and one with the graphs off, runs eager, launched ahead or not.
    pub(super) fn one_graph(&self) -> Option<&Graph> {
        self.graph.as_ref().filter(|_| !self.graphs_off.get() && !self.tracing())
    }

    /// Whether the model's arithmetic simulates its release's quantizations (DeepSeek-V4's, `V4Dims::sim`); None for a model that has none to simulate.
    pub fn simulates(&self) -> Option<bool> {
        self.v4.as_ref().map(|v| v.dims.sim != crate::cpu_fp4::Sim::Off)
    }

    /// The form of the release's quantizations the model's arithmetic simulates (`V4Dims::sim`: DeepSeek-V4's blocks of 128, DeepSeek-V4.1's of 32); `Sim::Off`
    /// where it simulates none.
    pub fn sim(&self) -> crate::cpu_fp4::Sim {
        self.v4.as_ref().map_or(crate::cpu_fp4::Sim::Off, |v| v.dims.sim)
    }

    /// A new sequence: the cache emptied, the states zeroed. Its GPU is made current on this thread first, as every pass outside the scheduler begins here or at
    /// `prefill` / `step` (the scheduler's rounds: `ModelStep::make_current`): a look at another GPU on this thread since the last pass leaves this one's work its own.
    pub fn reset(&mut self) -> Result<()> {
        self.dev.make_current()?;
        self.set_seq_n(self.seq, 0);
        self.pending = None;
        self.prompt_is(self.seq, None);
        self.head_reset();
        self.places.home(self.seq);
        self.held.whole(self.seq);
        for b in &self.states {
            b.fill_async(0, self.dev.stream)?;
        }
        self.dev.sync()
    }

    pub fn capacity(&self) -> usize {
        self.ctx
    }

    pub fn drafting(&self) -> bool {
        self.draft.is_some()
    }

    /// The last pass's logits as the head left them (the last row's).
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.dev.make_current()?;
        self.dev.sync()?;
        let mut row = vec![0f32; self.big.d.vocab];
        self.big.logits.read(0, &mut row)?;
        Ok(row)
    }

    fn mark(&self, what: &'static str) -> Result<()> {
        if let Some(p) = &self.prof {
            // (an event of the passes taken before where there is one: a pass of a thousand operations makes none)
            let e = match self.spare.borrow_mut().pop() {
                Some(e) => e,
                None => Ev::new()?,
            };
            // (a node of the graph where one is being captured, which `capture_graph` keeps with it; else recorded now)
            if self.capturing.get() {
                e.record_in_graph(self.dev.stream)?;
            } else {
                e.record(self.dev.stream)?;
            }
            p.borrow_mut().push(prof::Mark { what, layer: self.layer.get(), launches: crate::launches::stage(), ev: e });
        }
        Ok(())
    }

    /// The step graph `g` (the one-row step's, or the decode rows') queued in place of the pass's operations, the embedding queued before it: what was launched since the
    /// pass's first event is counted here (`--prof`), since the graph's events begin after it.
    unsafe fn replay(&self, g: &Graph) -> Result<()> {
        if self.prof.is_some() {
            self.loose.set(crate::launches::stage());
        }
        g.launch(self.dev.stream)?;
        self.replayed.set(true);
        Ok(())
    }

    /// `--prof` in the step graph (a development build's GLYD_PROF_GRAPH=1): the graph captured again with an event after each stage, which every replay
    /// records (the stages' times as the graph runs them: without it a step of small kernels waits on the host's launches).
    pub fn prof_in_graph(&mut self) -> Result<()> {
        self.prof = Some(std::cell::RefCell::new(Vec::new()));
        self.rgraphs.clear();
        self.pieces.clear();
        if self.graph.take().is_some() {
            self.capture_graph()?;
        }
        Ok(())
    }

    /// The stages' times since the last call (ms, summed by stage, in the order first seen), the eager passes' events cleared; where the last pass was the step
    /// graph's replay, its last replay's (the graph's events kept).
    pub fn prof_take(&self) -> Result<Vec<(&'static str, f64)>> {
        Ok(self.stages_take()?.ops())
    }

    /// `prof_take`, each operation by itself with its layer and its kernel launches.
    fn stages_take(&self) -> Result<prof::Stages> {
        let (replayed, rows) = (self.replayed.replace(false), self.rplayed.replace(None));
        let (set, splice) = (self.pplayed.replace(None), std::mem::take(&mut *self.psplice.borrow_mut()));
        let (replays, loose) = (crate::launches::replays(), self.loose.replace(0));
        let Some(p) = &self.prof else { return Ok(prof::Stages::default()) };
        self.dev.sync()?;
        let evs = std::mem::take(&mut *p.borrow_mut());
        let marks: Vec<&prof::Mark> = match (replayed, rows, set.and_then(|i| self.pieces.sets.get(i))) {
            (true, Some(i), _) => self.rgraphs[i].marks.iter().collect(),
            (true, None, _) => self.gmarks.iter().collect(),
            // (a pass of pieces: each piece's events where its replay was queued among the eager ones)
            (_, _, Some(set)) => pieces::splice(&evs, &splice, |k| &set.pieces[k].marks),
            _ => evs.iter().collect(),
        };
        let mut out = prof::Stages::of(&marks, replays, Ev::ms_to)?;
        if replayed {
            out = out.of_graph(evs.first().map_or(0, |m| m.launches), loose);
        }
        self.spare.borrow_mut().extend(evs.into_iter().map(|m| m.ev));
        Ok(out)
    }

    /// GLYD_PROF=1 (src/dynamic/prof.rs): the pass just run, of `rows` decode rows and `prompt` prompt tokens, added to the profile (its operations' times, the
    /// stream synchronized for them).
    fn prof_pass(&self, rows: usize, prompt: usize) -> Result<()> {
        if !prof::on() || self.prof.is_none() {
            return Ok(());
        }
        let (graph, pieces) = (self.replayed.get(), self.pcount.get());
        let stages = self.stages_take()?;
        prof::pass(rows, prompt, &stages, graph, (!graph).then(|| self.queued.get()), self.dcalls.get(), pieces);
        Ok(())
    }

    /// Whether the products of `m` rows by `p` are the engine's few-row ones (src/skinny.rs), up to the rows they give a row its own bits at on this GPU's class.
    fn skinny_takes(&self, p: &PackBuf, m: usize) -> bool {
        // (on Hopper the description is read for exact replies alone, which keep the products they had)
        let before = self.big.d.few_rows_as_before && (self.even_sums() || !self.skinny.hopper());
        (1..=self.skinny.most()).contains(&m) && self.skinny.chosen(&p.pack, p.whole_rows(), before)
    }

    /// Whether the products of `m` rows by `p`, whatever the rows are, are by the tile of 1 to 16 rows (src/skinny.rs `first`). Exact replies keep their products, whose bits hold at any number of rows.
    fn first_takes(&self, p: &PackBuf, m: usize) -> bool {
        m <= crate::skinny::FIRST_ROWS && !self.even_sums() && self.skinny.first_takes(&p.pack, p.whole_rows())
    }

    /// Whether the products of `m` rows by `p`, up to 16, are by that tile without being asked for: of a matrix it was the faster one for (`SkinnyKern::first_rows_take`). The products of 17 rows and more ask `first_takes`.
    fn first_rows_take(&self, p: &PackBuf, m: usize) -> bool {
        self.first_takes(p, m) && self.skinny.first_rows_take(&p.pack, p.whole_rows())
    }

    /// Whether the products of `m` rows by `p`, up to 16, whatever the rows are, are those of whole rows (src/skinny/whole.rs): of a smaller matrix than that tile has. Exact replies keep theirs.
    fn whole_takes(&self, p: &PackBuf, m: usize) -> bool {
        m <= crate::skinny::FIRST_ROWS && !self.even_sums() && self.skinny.whole_takes(&p.pack, p.whole_rows())
    }

    /// The copies in bf16 of the model's smaller matrices that those products then read (`PackBuf::unpacked`), `most` bytes of them at the most (`LoadPlan::copies`): a layer's and its shared expert's, in the order they
    /// are loaded, and no matrix whose bytes come from the computer's memory for each pass. Their bytes, 0 where nothing here reads a copy.
    pub fn unpack_small(&self, most: u64) -> Result<u64> {
        use crate::skinny::whole;
        if whole::here().is_none_or(|w| w.reads != whole::Reads::Copy) || self.big.ram.is_some() {
            return Ok(0);
        }
        let mut made = 0;
        for p in self.big.of_layers() {
            let bytes = whole::copy_bytes(p.pack.rows as usize, p.pack.cols as usize);
            let small = whole::shape(p.whole_rows(), p.pack.cols as usize);
            if small && self.whole_takes(p, 1) && p.unpacked.get().is_none() && made + bytes <= most {
                let copy = self.skinny.unpacked(self.dev.stream, &p.pack)?;
                made += p.unpacked.set(copy).map_or(0, |()| bytes);
            }
        }
        self.dev.sync()?;
        Ok(made)
    }

    /// Whether a pass of `m` rows, over 16, has the kernels of a step's rows: one whose rows all decode; and on a whole Hopper GPU (`dense_hopper::Steps`) any pass of so many rows, a short prompt's or the
    /// end of a long one too.
    fn as_a_step(&self, m: usize) -> bool {
        self.dec.get() >= m || self.hopper_steps()
    }

    /// Whether the products of `m` rows by `p`, a step's, are by the tile that all processors share (src/skinny.rs `tile`): of the matrices whose few-row products are the engine's.
    fn tile_takes(&self, p: &PackBuf, m: usize) -> bool {
        self.as_a_step(m) && self.tiles() && self.skinny.tiled(&p.pack, p.whole_rows(), m) && (self.skinny_takes(p, 1) || self.first_takes(p, 1))
    }

    /// Whether a product of `m` rows by `p` is by that tile because it only makes guesses, on a GPU where the model's have the library's (`SkinnyKern::guesses_take`), or a head's: 17 to 64 rows, a step's or a prompt's; by a
    /// draft model's own matrix (`PackBuf::guesses`), or for one (`guess`) by the LM head it shares with the model. A greedy reply is the model's own tokens whatever is guessed, and so is one that draws by a seed; one
    /// that names none is right by the chance each guess was drawn with, which is read from the sums the guess itself was drawn from (src/dynamic/drawn.rs). So no reading of replies stands between a guess and the
    /// faster kernel, as one does for the model's own products (`dense_hopper::Steps`). Exact replies keep their products here too.
    fn guess_tile_takes(&self, p: &PackBuf, m: usize, guess: bool) -> bool {
        (p.guesses || guess) && !self.even_sums() && self.skinny.guesses_take(&p.pack, p.whole_rows(), m)
    }

    /// Whether the products of `m` rows by `p`, a shared expert's, are the shared tile's where the model's own are by the tiles of a step's rows (`dense_hopper::Steps::Tiles`): on an engine that launches a shared expert beside the
    /// other experts, on a second stream, where the tiles of a step's rows may not go because their blocks wait for one another (`aside::stands_aside`). In a pass that keeps to one stream too, so that a row's bits are the same in both.
    fn keeps_the_tile(&self, p: &PackBuf, m: usize) -> bool {
        self.aside.as_ref().is_some_and(|a| a.made_for(crate::aside::Place::SharedExpert))
            && self.step_takes(p, m).is_some()
            && self.skinny.head_takes(&p.pack, p.whole_rows(), m)
    }

    /// Whether the products of `m` rows by `p`, over 16, are by the tile of 1 to 16 rows in launches of so many (`dense_hopper::Steps::First`).
    fn first_slices(&self, p: &PackBuf, m: usize) -> bool {
        // (not a small matrix's, of which four launches take longer than the library's one)
        let (steps, large) = ((rows::EXACT_ROWS + 1..=crate::dense_hopper::STEP_ROWS).contains(&m), p.whole_rows() >= crate::skinny::LARGE);
        self.step_way() == Steps::First && self.tiles() && steps && large && self.first_takes(p, 1)
    }

    /// Hopper's own product of a step's rows (src/dense_hopper.rs `run_step`), where the products of `m` rows by `p` are by it.
    fn step_takes(&self, p: &PackBuf, m: usize) -> Option<&crate::dense_hopper::DenseHopper> {
        self.many.as_ref().filter(|k| self.tiles() && p.whole_rows() == p.pack.rows as usize && k.takes_step(&p.pack, m))
    }

    /// Whether the next product of `m` rows by `p` is made as rows of a prompt's, whatever they are, in the order of sums that a check asked for (`Dyn::round_otherwise`); the tile is told whether it is its.
    #[cfg(feature = "dev")]
    fn as_a_prompts(&self, p: &PackBuf, m: usize) -> bool {
        let Some((order, made)) = self.other_order.get() else { return false };
        self.other_order.set(Some((order, made + 1)));
        let x = (u64::from(order) << 32 | u64::from(made)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let first = order == 0 || (x ^ x >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 63 == 0;
        self.skinny.all_tile(true);
        let tile = self.tile_takes(p, m);
        self.skinny.all_tile(first);
        tile != first
    }

    unsafe fn lin(&self, w: &Mat, x: u64, m: usize, y: u64) -> Result<()> {
        // (a dense model's corpus pass: each product's input summed by column, src/hb_dense.rs)
        if crate::calibrate::reading() {
            self.record_input(w, x, m)?;
        }
        #[cfg(feature = "dev")]
        if self.products_held() {
            // SAFETY: as the caller's.
            return self.lin_held(w, (x, m, y), &|| unsafe { self.lin_as(w, x, m, y) });
        } else if self.products.named() {
            return self.lin_named(w, m, || self.lin_as(w, x, m, y));
        }
        self.lin_as(w, x, m, y)
    }

    unsafe fn lin_as(&self, w: &Mat, x: u64, m: usize, y: u64) -> Result<()> {
        let s = self.dev.stream;
        let p = match w {
            Mat::Packed(p) => p,
            Mat::Dense(b, rows, cols) => return self.k35.small_linear(s, x, *cols as i32, b.ptr, y, *rows as i32, m as u32, *rows as i32, *cols as i32),
            // (FP8 as released: the library's product, its grid from the matrix's shape alone; this GPU's slice gathered where it holds one)
            Mat::F8(f) => return f.linear(&self.lib, x, m, y, self.ws.ptr, self.ws.bytes, self.done.ptr, s),
            Mat::Hb(h) => return self.hb_lin(h, x, m, y),
        };
        let own = |y: u64| {
            #[cfg(feature = "dev")]
            if self.as_a_prompts(p, m) {
                let dec = self.dec.replace(0);
                let r = self.lin_exact(p, x, m, y);
                self.dec.set(dec);
                return r;
            }
            if self.even_sums() {
                self.lin_exact(p, x, m, y)
            } else {
                self.lin_whole(p, x, m, y)
            }
        };
        // (this GPU's slice of the rows: its product, then every GPU's slices gathered into y: src/dynamic/tp.rs)
        if p.tp_rows > 0 {
            let c = tp::comm().ok_or_else(|| Error("a matrix sliced across GPUs, on a thread of no group of them".into()))?;
            let sl = p.pack.rows as usize;
            let t = c.temp(s, m * sl * 2)?;
            own(t)?;
            return c.gather(s, t, m, sl, y, p.tp_rows);
        }
        own(y)
    }

    /// `lin` of `n` tokens of `streams` rows each, x and y of rows `d` wide (a draft head's input of the model's streams). A pass whose tokens each have the bits they have alone has this product in launches of
    /// no more rows than have theirs (`choice::stream_rows`): it has several rows a token, so that a few tokens beside each other would be past that number, and a guess would turn on how many there are.
    /// GLYD_ENGINE_HEAD_STREAMS=0 in a development build: all of a pass's rows at once, as before (`usercheck` of a model with streams has to find such launches; where more rows have other bits it finds other chances of the head's guesses too).
    unsafe fn lin_streams(&self, w: &Mat, x: u64, (n, streams): (usize, usize), y: u64, d: usize) -> Result<()> {
        let rows = n * streams;
        let own = self.exact_rows_most();
        let most = match crate::tune!("GLYD_ENGINE_HEAD_STREAMS").as_deref() {
            Some("0") => rows,
            _ => choice::stream_rows(n, streams, self.dec.get() >= n, own),
        };
        #[cfg(feature = "dev")]
        if n <= rows::EXACT_ROWS {
            let mut seen = self.stream_most.get();
            seen[n] = seen[n].max(most.min(rows) as u16);
            self.stream_most.set(seen);
        }
        (0..rows).step_by(most.max(1)).try_for_each(|at| {
            let by = (at * d * 2) as u64;
            self.lin(w, x + by, most.min(rows - at), y + by)
        })
    }

    /// `lin` of a head, y [m, rows] of floats: the same products with their sums as they are, not rounded to 16 bits, at which one or two in fifty rows' best token is not the exact
    /// product's. In launches of `fold::WIDE_ROWS` rows, the step products' most, and on Hopper past those of `dense_hopper::HEAD_ROWS` (`choice::head_launch`).
    /// `guess`: its rows are a draft model's or a draft head's, whatever matrix it is by (`guess_tile_takes`).
    unsafe fn lin_wide(&self, w: &Mat, x: u64, m: usize, y: u64, guess: bool) -> Result<()> {
        if crate::calibrate::reading() {
            self.record_input(w, x, m)?;
        }
        #[cfg(feature = "dev")]
        if self.products.on() {
            return self.head_held(w, x, m, y, guess);
        }
        self.lin_wide_as(w, x, m, y, guess)
    }

    unsafe fn lin_wide_as(&self, w: &Mat, x: u64, m: usize, y: u64, guess: bool) -> Result<()> {
        let (rows, cols) = w.whole_shape();
        let mut next = 0;
        while next < m {
            let (at, n) = (next, choice::head_launch(m - next, |n| self.head_many(w, n).is_some()));
            next += n;
            let (xa, ya) = (x + (at * cols * 2) as u64, y + LogitRows::bytes_of(rows, at) as u64);
            let wide = || self.wide_rows(w, xa, n, ya, guess);
            #[cfg(feature = "dev")]
            let wide = || match self.products.named() {
                true => self.launches_named(&format!("the head's products by {rows} x {cols}"), products::Of::Head { rows, cols }, n, wide),
                false => wide(),
            };
            if !wide()? {
                // (a product that only rounds, an old layout's: made into the second half of y, then widened from the front, each time as far as nothing still to be read is written)
                self.lin_as(w, xa, n, ya + (n * rows * 2) as u64)?;
                let (mut from, values) = (0, n * rows);
                if !values.is_multiple_of(8) {
                    return err(format!("a head of {rows} rows whose product only rounds: not a multiple of 8"));
                }
                while from < values {
                    let k = if values - from <= 8 { values - from } else { (values - from) / 16 * 8 };
                    self.kern.widen(self.dev.stream, ya + (2 * (values + from)) as u64, k, ya + (4 * from) as u64)?;
                    from += k;
                }
            }
        }
        Ok(())
    }

    /// Hopper's product of many rows, where a head's launch of `m` rows by `w` is by it (`DenseHopper::run_wide`). Exact replies keep the products whose bits hold at any number of rows.
    fn head_many<'a>(&'a self, w: &'a Mat, m: usize) -> Option<(&'a crate::dense_hopper::DenseHopper, &'a PackBuf)> {
        let Mat::Packed(p) = w else { return None };
        let k = self.many.as_ref().filter(|k| !self.even_sums() && p.tp_rows == 0 && k.takes_head(&p.pack, m))?;
        Some((k, p))
    }

    /// The same by the tiles that a thread feeds (`DenseHopper::run_head`), 17 to 64 rows of a head that only make guesses, or, where a development build asks for it, the model's own too.
    fn head_fed<'a>(&'a self, w: &'a Mat, m: usize, guess: bool) -> Option<(&'a crate::dense_hopper::DenseHopper, &'a PackBuf)> {
        let Mat::Packed(p) = w else { return None };
        let k = self.many.as_ref().filter(|k| !self.even_sums() && p.tp_rows == 0 && k.takes_head_fed(&p.pack, m, guess || p.guesses))?;
        Some((k, p))
    }

    /// A launch of `lin_wide`; false where the matrix's product only rounds.
    unsafe fn wide_rows(&self, w: &Mat, x: u64, m: usize, y: u64, guess: bool) -> Result<bool> {
        let (s, ws) = (self.dev.stream, (self.ws.ptr, self.ws.bytes, self.done.ptr));
        if let Some((k, p)) = self.head_fed(w, m, guess) {
            return k.run_head(s, &p.pack, x, (y, crate::dense_hopper::Leaves::Sums), m, &self.ws, &self.done).map(|_| true);
        }
        if let Some((k, p)) = self.head_many(w, m) {
            return k.run_wide(s, &p.pack, x, y, m, &self.ws, &self.done).map(|_| true);
        }
        let p = match w {
            Mat::Packed(p) => p,
            Mat::Dense(b, rows, cols) => return self.k35.small.run_wide(s, x, *cols as i32, b.ptr, y, m as u32, *rows as i32, *cols as i32).map(|_| true),
            Mat::F8(f) => return f.linear_wide(x, m, y, ws, s),
            Mat::Hb(h) => {
                let k = self.hbd.as_ref().ok_or_else(|| Error("a matrix of codebook rows, and no kernels made for it".into()))?;
                return k.few_wide(s, h, x, m, y).map(|_| true);
            }
        };
        if p.tp_rows > 0 {
            let c = tp::comm().ok_or_else(|| Error("a matrix sliced across GPUs, on a thread of no group of them".into()))?;
            let sl = p.pack.rows as usize;
            let t = c.temp(s, LogitRows::bytes_of(sl, m))?;
            // (a float is two of the 16-bit values a gather moves)
            return Ok(self.wide_packed(p, x, m, t, guess)? && c.gather(s, t, m, 2 * sl, y, 2 * p.tp_rows).map(|_| true)?);
        }
        self.wide_packed(p, x, m, y, guess)
    }

    /// `wide_rows` of a packed matrix as it is (a slice of one: its rows alone), by the kernels `lin_whole` takes for a step's rows; where replies are exact by those `lin_exact`
    /// gives the rows that decode, a prompt's last row too: a head's row is one token's, whatever pass it ends.
    unsafe fn wide_packed(&self, p: &PackBuf, x: u64, m: usize, y: u64, guess: bool) -> Result<bool> {
        let (s, xs, ys) = (self.dev.stream, (p.pack.cols * 2) as u64, LogitRows::bytes_of(p.pack.rows as usize, 1) as u64);
        if self.even_sums() {
            let ((ws, bytes), few) = (self.exact_ws()?, self.skinny_takes(p, 1));
            let most = if few { self.skinny.most() } else { crate::fold::ROW_MOST as usize };
            for at in (0..m).step_by(most) {
                let (n, xa, ya) = (most.min(m - at), x + at as u64 * xs, y + at as u64 * ys);
                if few {
                    self.skinny.gemv_wide(s, &p.pack, xa, ya, n)?;
                } else if !crate::fold::row_linear(&p.pack, p.whole_rows(), xa, n as i64, (ya, true), (ws, bytes, self.done.ptr), s)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        // (no prompt's kernel writes floats: the tile's or its own)
        #[cfg(feature = "dev")]
        self.as_a_prompts(p, m);
        // (the tile of 1 to 16 rows is a head's where it is the one that adds a quarter of the columns in a row (`SkinnyKern::heads_take`), be they the model's own rows or a draft's. By the older ones, which add half of them, the
        // longest head's sums lean by more than they may (`sumcheck`): there a head's keep the library's product. A development build's GLYD_ENGINE_HEAD_SLICES=1 makes every launch of a head's up to 64 rows by the tile, to compare)
        let sliced = crate::tune!("GLYD_ENGINE_HEAD_SLICES").as_deref() == Some("1");
        let first = |n: usize| choice::head_by_tile(self.first_takes(p, n), sliced || self.skinny.heads_take(&p.pack, p.whole_rows()));
        if first(m) {
            return self.skinny.first(s, &p.pack, x, (y, true), m).map(|_| true);
        }
        // (on Hopper the rows from 17 to 64 of the model's own head are that tile's whose sums are begun anew, and so are those that make guesses, by a draft model's own head or by the model's; where it does not take the
        // head, the library's: below)
        let guessed = self.guess_tile_takes(p, m, guess);
        if guessed || self.skinny.head_takes(&p.pack, p.whole_rows(), m) || !self.hopper_steps() && self.tile_takes(p, m) {
            #[cfg(feature = "dev")]
            crate::skinny::count_guesses(guessed);
            return self.skinny.tile(s, &p.pack, x, (y, true), m).map(|_| true);
        }
        let few = m <= rows::EXACT_ROWS || self.dec.get() >= m;
        let own = few && m <= self.same_rows_most();
        if choice::head_at_once(m, own, self.hopper_steps(), sliced)
            && crate::fold::linear_wide_alike(&p.pack, x, m as i64, y, (self.ws.ptr, self.ws.bytes, self.done.ptr), s)?
        {
            return Ok(true);
        }
        if few && self.skinny_takes(p, m) && (own || !self.skinny.lags_by(&p.pack, p.pack.rows as usize, m)) {
            return self.skinny.gemv_wide(s, &p.pack, x, y, m).map(|_| true);
        }
        let most = if own { rows::EXACT_ROWS } else { m };
        for at in (0..m).step_by(most) {
            let n = most.min(m - at);
            // (sixteen rows and fewer of a head whose rows together the few-row product does not take: the products of so many rows, as `lin_whole` has them)
            if own && m > n && first(n) {
                self.skinny.first(s, &p.pack, x + at as u64 * xs, (y + at as u64 * ys, true), n)?;
            } else if own && m > n && self.skinny_takes(p, n) {
                self.skinny.gemv_wide(s, &p.pack, x + at as u64 * xs, y + at as u64 * ys, n)?;
            } else if !crate::fold::linear_wide(&p.pack, x + at as u64 * xs, n as i64, y + at as u64 * ys, (self.ws.ptr, self.ws.bytes, self.done.ptr), s)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// `lin` of a dense model's matrix at the hummingbird level (src/hbd_mat.rs): the few-token product, in launches of 16 tokens; a prompt's chunk the
    /// decoded way where it takes it (not where replies are exact: the few-token product's sums are a row's alone at any number of tokens).
    unsafe fn hb_lin(&self, h: &crate::hbd_mat::HbMat, x: u64, m: usize, y: u64) -> Result<()> {
        let k = self.hbd.as_ref().ok_or_else(|| Error("a matrix of codebook rows, and no kernels made for it".into()))?;
        let s = self.dev.stream;
        if !self.exact_rows() && k.decoded_takes(h, m) {
            let gemm = |x16: u64, w16: u64, out: u64, m: usize, n: usize, kk: usize| self.kern.gemm_fill(s, x16, w16, out, m as i32, n as i32, kk as i32);
            return k.decoded(s, h, x, m, y, &gemm);
        }
        k.few(s, h, x, m, y)
    }

    /// A corpus pass's sums of the input `x` of `m` rows of the product by `w` (src/hb_dense.rs `record`), by the matrix's place in the model's description;
    /// a matrix that is not the model's own (a draft model's) is not summed.
    unsafe fn record_input(&self, w: &Mat, x: u64, m: usize) -> Result<()> {
        let Some(k) = self.big.mats.iter().position(|v| std::ptr::eq(v, w)) else { return Ok(()) };
        let it = &self.big.d.mats[k];
        if it.cols == 0 || m == 0 {
            return Ok(());
        }
        // (a calibration's: the sums of the input's products, src/calibrate.rs)
        if crate::calibrate::gathering() {
            return crate::calibrate::product(&self.dev, k, x, m, it.cols);
        }
        let kern = match self.hbd_rec.get() {
            Some(x) => x,
            None => {
                let widest = self.big.d.mats.iter().map(|i| i.cols).max().unwrap_or(it.cols);
                let _ = self.hbd_rec.set(crate::hbd_mat::HbdKern::new(&self.dev, &[(1, widest)], 1, false)?);
                self.hbd_rec.get().expect("set")
            }
        };
        let sq = kern.colsq(self.dev.stream, x, m, it.cols)?;
        crate::hb_dense::record(k, &it.members, m, &sq)
    }

    /// Whether this engine's dense products add a row's sum as the whole matrix's row blocks all do (`lin_exact`): where replies are exact, held either way, and in an
    /// embedding's pass.
    fn even_sums(&self) -> bool {
        even_sums(rows::exact(), self.exact_pass.get())
    }

    /// Whether the experts of the pass being made may give a row other bits by how many rows come beside it (`MoeScratch::may_tile`).
    pub(super) fn experts_beside(&self) -> bool {
        experts_beside(self.even_sums(), self.prompts_together(), self.dec.get())
    }

    /// `lin` where replies are exact (`rows::exact`), of a packed matrix as it is (a slice of one: its rows alone): each row by the kernel of what it is, in launches
    /// whose plan no row count changes. The pass's leading rows that decode (`dec`) in launches of the step product (the skinny product, `SkinnyKern::most` rows at most,
    /// or `fold::row_linear`, 16), which give a row the same bits at any number of rows (`roundcheck`); the rows after them, a prompt's, in tiles of the prompt kernel
    /// (`fold::tile_linear`: every tile cut alike), or where the matrix has no prompt kernel (`fold::tile_takes`, the matrix's own matter) by the step product too.
    /// Never the decoded matrix's dense product, whose tile is picked by the rows. Every one of them cuts a sum over the columns alike in every row block of the whole matrix,
    /// not by the rows of the matrix this GPU holds: a matrix sliced across GPUs of one model gives the bits it gives on one.
    unsafe fn lin_exact(&self, p: &PackBuf, x: u64, m: usize, y: u64) -> Result<()> {
        let (ws, whole) = (self.exact_ws()?, p.whole_rows());
        let (s, xs, ys) = (self.dev.stream, (p.pack.cols * 2) as u64, (p.pack.rows * 2) as u64);
        let dec = self.dec.get().min(m);
        let mut at = 0;
        // (the rows that decode by the few-token kernel where it takes the matrix)
        while at < m && self.skinny_takes(p, 1) && (at < dec || !crate::fold::tile_takes(&p.pack)) {
            let n = self.skinny.most().min(if at < dec { dec - at } else { m - at });
            self.skinny.gemv(s, &p.pack, x + at as u64 * xs, y + at as u64 * ys, n)?;
            at += n;
        }
        let (xa, ya) = (x + at as u64 * xs, y + at as u64 * ys);
        crate::fold::even_linear(&self.lib, &p.pack, whole, xa, m - at, dec.saturating_sub(at), ya, ws, self.done.ptr, s)
    }

    /// The workspace of `lin_exact`'s products: the engine's own where exact replies are on (sized for them at the start), else the larger of it and what the
    /// model's matrices' tiles take, made once (an embedding pass's, `exact_pass`).
    fn exact_ws(&self) -> Result<(u64, usize)> {
        if rows::exact() {
            return Ok((self.ws.ptr, self.ws.bytes));
        }
        if let Some(b) = self.exact_ws.get() {
            return Ok(b.as_ref().map_or((self.ws.ptr, self.ws.bytes), |b| (b.ptr, b.bytes)));
        }
        let mut need = 0;
        for p in self.big.mats.iter().filter_map(Mat::packed_opt) {
            need = need.max(crate::fold::even_room(p.whole_rows(), p.pack.cols as usize));
        }
        let _ = self.exact_ws.set(if need > self.ws.bytes { Some(Buf::zeroed(need)?) } else { None });
        self.exact_ws()
    }

    /// `lin` of a packed matrix as it is (a slice of one: its rows alone).
    unsafe fn lin_whole(&self, p: &PackBuf, x: u64, m: usize, y: u64) -> Result<()> {
        self.lin_by(self.dev.stream, p, x, m, y, None)
    }

    /// The kernel that makes the products of `m` rows by `p` in this pass (src/dynamic/choice.rs: the order the kernels are asked in, and why; a prompt's rows by launches of 16 are asked for as a step's).
    /// `apart`: a matrix that a block of the model holds (`lin_by`'s `room`).
    fn way_of(&self, p: &PackBuf, m: usize, apart: bool) -> Result<Way> {
        // (a release's FP4 blocks have one product: `fold::linear`'s)
        if crate::fp4_held::is(&p.pack) {
            return Ok(Way::Library);
        }
        let dec = if self.first_slices(p, m) { m } else { self.dec.get() };
        choice::way(m, dec, |ask| {
            Ok(match ask {
                Ask::First => self.first_rows_take(p, m),
                Ask::Whole => self.whole_takes(p, m),
                Ask::Tile => {
                    self.tile_takes(p, m) || apart && self.keeps_the_tile(p, m) || self.guess_tile_takes(p, m, false) && self.step_takes(p, m).is_none()
                }
                Ask::Step => self.step_takes(p, m).is_some(),
                Ask::Same => m <= self.same_rows_most() || self.first_slices(p, m),
                Ask::Few => self.skinny_takes(p, m),
                Ask::Lags => self.skinny.lags_by(&p.pack, p.pack.rows as usize, m),
                Ask::Many => self.many.as_ref().is_some_and(|k| k.takes(&p.pack, m)),
                Ask::Decoded => !apart && self.decoded_way(p, m)?,
            })
        })
    }

    /// `lin_whole`, and of a matrix that a block of the model holds beside the model's own (a shared expert's: src/dynamic/shared.rs), where the block gives the library's workspace and counters for it
    /// (`room`). Such a one is never decoded into memory first: the room for that is made for the model's own matrices. On `s`: the engine's own stream, or the second one, where only the kernels that
    /// `aside::stands_aside` names may be launched.
    unsafe fn lin_by(&self, s: Stream, p: &PackBuf, x: u64, m: usize, y: u64, room: Option<(&Buf, &Buf)>) -> Result<()> {
        let way = self.way_of(p, m, room.is_some())?;
        if s != self.dev.stream && !aside::stands_aside(way) {
            return err(format!("a product of {m} rows by {} x {} on a second stream by a kernel that has no room there ({way:?})", p.pack.rows, p.pack.cols));
        }
        match (way, &self.many) {
            (Way::First, _) => return self.skinny.first(s, &p.pack, x, (y, false), m),
            (Way::Whole, _) => return self.skinny.whole(s, &p.pack, p.unpacked.get().map(|b| b.ptr), x, (y, false), m),
            (Way::Tile, _) => {
                #[cfg(feature = "dev")]
                crate::skinny::count_guesses(self.guess_tile_takes(p, m, false));
                return self.skinny.tile(s, &p.pack, x, (y, false), m);
            }
            (Way::Step, Some(k)) => {
                #[cfg(feature = "dev")]
                crate::skinny::count_guesses(p.guesses);
                return k.run_step(s, &p.pack, x, y, m, &self.ws, &self.done);
            }
            (Way::Few, _) => return self.skinny.gemv(s, &p.pack, x, y, m),
            (Way::Sixteens, _) => {
                let (xs, ys) = ((p.pack.cols * 2) as u64, (p.pack.rows * 2) as u64);
                return (0..m)
                    .step_by(rows::EXACT_ROWS)
                    .try_for_each(|at| self.lin_by(s, p, x + at as u64 * xs, rows::EXACT_ROWS.min(m - at), y + at as u64 * ys, room));
            }
            (Way::Many, Some(k)) => return k.run(s, &p.pack, x, y, m, &self.ws, &self.done),
            (Way::Decoded, _) => {
                self.lib.unpack(&p.pack, 0, p.pack.rows, self.scratch_w.ptr, s)?;
                self.mark(DECODED)?;
                if let Some(b) = &self.blas {
                    return b.gemm_nt(s, self.scratch_w.ptr, x, y, p.pack.rows as i32, p.pack.cols as i32, m as i32);
                }
                let tile = self.kern.pick_tile(m, p.pack.rows as usize, p.pack.cols as usize);
                return self.kern.gemm(s, tile, x, self.scratch_w.ptr, y, m as i32, p.pack.rows as i32, p.pack.cols as i32);
            }
            (Way::Library | Way::Step | Way::Many, _) => {}
        }
        let (ws, done) = room.unwrap_or((&self.ws, &self.done));
        // (the control of the step's forms: the library's product with its columns shared over other blocks, for the rows and the matrices that the forms take)
        #[cfg(feature = "dev")]
        if way == Way::Library && crate::dense_hopper::Steps::null(m) && !p.pack.is_twelve() && self.first_takes(p, 1) {
            if !crate::fold::linear_in_fewer_blocks(&p.pack, x, m as i64, y, (ws.ptr, ws.bytes, done.ptr), s)? {
                return err(format!("GLYD_ENGINE_STEP_ROWS=null: {m} rows by {} x {} are not the library's step product", p.pack.rows, p.pack.cols));
            }
            return Ok(());
        }
        self.lib.linear(&p.pack, x, m as i64, y, ws.ptr, ws.bytes, done.ptr, s)
    }

    /// Whether a product of `m` rows decodes the matrix and multiplies dense (ModelDesc::decoded, where the model has that way: `decodes`), as Qwen3.5's engine;
    /// not a matrix in blocks that the product of many rows reads: that one decodes into registers, and with too little work for it the packed product is the faster one (src/dense_hopper.rs).
    fn decoded_way(&self, p: &PackBuf, m: usize) -> Result<bool> {
        // (exact replies: never, the dense product's tile is picked by the pass's rows)
        if (self.blas.is_none() && !self.own) || self.even_sums() || self.many.as_ref().is_some_and(|k| !p.pack.is_twelve() && k.reads(&p.pack)) {
            return Ok(false);
        }
        Dyn::decodes(&self.lib, self.gpu_code, self.decode_from, p, m)
    }

    /// Whether a product of `m` rows by `p` on the GPU of code `gpu` is the decoded matrix's (W unpacked to bf16 once, then a dense product): from the rows measured
    /// for the pack's layout on that GPU (`unpacks_from`); where none were, the library's route DECODE or AHEAD where its table has a crossover for the layout there
    /// (an A100's 12-bit layout from 769 rows, an A10's, every Hopper's); where it has none (the prompt kernel at any length: an A100's tiered and lossy layouts,
    /// Ampere GeForce, Blackwell, an Ada card of another name), from DECODE_FROM rows for a layout that is not the 12-bit one. A development build's
    /// GLYD_ENGINE_DECODE_FROM=N replaces them all: from N rows decoded, below them the library's kernels (a large N: never). K a multiple of 64 and the rows of
    /// 128 (the dense products' tiles), more than 64 rows.
    fn decodes(lib: &crate::ffi::Lib, gpu: i64, from: Option<usize>, p: &PackBuf, m: usize) -> Result<bool> {
        let (o, k, twelve) = (p.pack.rows, p.pack.cols, p.pack.is_twelve());
        if m <= 64 || k % 64 != 0 || o % 128 != 0 {
            return Ok(false);
        }
        let from = from.or_else(|| unpacks_from(gpu, crate::fold::unpacker(&p.pack).ok()?));
        decodes_by(m, twelve, from, &|rows| lib.route(gpu, twelve, o, k, rows))
    }

    /// The tokens' raw embedding rows into the big model's X.
    unsafe fn embed(&self, tokens: &[u32]) -> Result<()> {
        self.embed_for(tokens, Gather::First)
    }

    /// `embed` for a pass that `forward` launches next, an operation after another or in pieces: the rows of its n-gram blocks' tables on the host are gathered while the GPU runs the operations
    /// before the blocks.
    unsafe fn embed_ahead(&self, tokens: &[u32]) -> Result<()> {
        self.embed_for(tokens, Gather::AtItsOperation)
    }

    /// `embed` for a pass of a draft head (`h`) that follows a server's sequences: without the rows the host stages from the tokens for the model's own operations, where none of the head's reads them
    /// (`head::reads_staged`; `Follows::bare`).
    unsafe fn embed_head(&self, h: &ModelDesc, tokens: &[u32]) -> Result<()> {
        let bare = !head::reads_staged(h) && self.follows.as_ref().is_some_and(|f| f.bare);
        self.embed_for(tokens, if bare { Gather::Never } else { Gather::First })
    }

    /// `embed`, with what the host stages for the pass from its tokens gathered as `rows` says. Where they are not, nothing here waits for the stream: the pass before was waited for
    /// (`Dyn::launch_pass`).
    unsafe fn embed_for(&self, tokens: &[u32], rows: Gather) -> Result<()> {
        tp::pass_begun();
        // (the pass's rows' adapters, where the engine serves adapters: every adapted product of the pass reads them)
        self.lora_rows(tokens.len())?;
        // (a profile's first event: the embedding is timed by the pass's own first, `forward`'s; and a served step's first work, `Gaps`)
        self.mark("start")?;
        self.gap_begin()?;
        let s = self.dev.stream;
        let x = self.big.slot(Slot::X);
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.big.d.vocab) {
            return err(format!("token {t}: the vocabulary has {}", self.big.d.vocab));
        }
        if let Some(v) = &self.tok {
            v.write(0, &tokens.iter().map(|&t| t as i32).collect::<Vec<i32>>())?;
        }
        // (the pass's rows of the tables on the host: the n-gram blocks' staged, the embedding's copied into X; src/dynamic/tables.rs. The copies of blocks to the host's
        // cache are queued once nothing of that waits for the stream any more, and run while the rows are gathered, as the pass's first operations do where the rows are left to the blocks')
        if rows != Gather::Never {
            self.ngram_last(tokens)?;
            self.host_beside()?;
            match rows {
                Gather::AtItsOperation => self.ngram_leave(tokens)?,
                _ => self.ngram_gather(tokens)?,
            }
        }
        #[cfg(feature = "dev")]
        if let Some(f) = self.follows.as_ref().filter(|_| rows == Gather::Never) {
            f.spoil(self);
        }
        // (the tokens' rows of the per-layer inputs' table, into In: not for a pass of a draft head that reads none of what is staged)
        let layered = rows != Gather::Never && self.big.d.layer_table().is_some() && !self.layered_host(tokens)?;
        let hosted = self.embed_host(tokens)?;
        if hosted && !layered {
            return Ok(());
        }
        // (one launch a table, whatever the tokens are and however many; the stream was waited for before the pass's positions were written, and so before these)
        self.embed_ids.write(0, &tokens.iter().map(|&t| t as i64).collect::<Vec<i64>>())?;
        if layered {
            self.layered_by_ids(self.embed_ids.ptr, tokens.len())?;
        }
        if hosted {
            return Ok(());
        }
        let Some(e) = self.big.mats[self.big.d.embed].packed_opt().map(|p| &p.pack) else { return err("the embedding is not packed") };
        self.lib.rows(e, self.embed_ids.ptr, tokens.len() as i64, x, s)
    }

    /// The indexers' picks in the passes run between `trace_picks(true)` and `trace_picks(false)`, which returns them: for each latent attention with an
    /// indexer and each compressed attention's indexer (an entry a pool of its own: `trace_comp_pick`), in the order run, its layer, each row's picks and the
    /// inputs they were made from (`mla::PickTrace`). Traced passes run eager (no graph replayed or captured), each of one sequence whose rows the attention
    /// takes at once and whose ring is unpaged, or a block-max indexer's in pages (another is an error).
    pub fn trace_picks(&self, on: bool) -> Vec<mla::PickTrace> {
        std::mem::replace(&mut *self.pick_trace.borrow_mut(), on.then(Vec::new)).unwrap_or_default()
    }

    /// One operation of part `p` on n rows (op `i` of layer `l`), the queries at positions `pos.0` and the keys read up to `pos.1` (the same for the big model;
    /// a draft model's query and last key differ); `head`: the rows the LM head reads after the last layer.
    #[allow(clippy::too_many_arguments)]
    /// Hummingbird's corpus pass (src/hb_usage.rs): a MoE operation's router choices of its `n` rows read back and counted for layer `l`; a
    /// layer whose experts are in a cache that routes on its own is said to be missed.
    fn record_routes(&self, p: &Part, l: usize, op: &Op, n: usize) -> Result<()> {
        let block = match *op {
            Op::Moe(MoeOp { block, .. }) => block,
            _ => return Ok(()),
        };
        let Some(layer) = p.moe[block].core() else {
            crate::hb_usage::missed(l);
            return Ok(());
        };
        let sc = self.moe_sc.get().ok_or_else(|| Error("no mixture-of-experts scratch".into()))?;
        self.dev.sync()?;
        let mut ids = vec![0i64; n * layer.cfg.router.top_k];
        sc.ids.read(0, &mut ids)?;
        crate::hb_usage::record(l, layer.cfg.experts, &ids)
    }

    /// Hummingbird's corpus pass keeping the experts' inputs (`hb_usage::keeping`, for the packer's error feedback): a plain MoE operation's input rows
    /// (its router's and its experts' slot, bf16), read before it runs; None for any other operation or part.
    fn kept_input(&self, p: &Part, op: &Op, n: usize) -> Result<Option<Vec<u16>>> {
        let Op::Moe(m) = *op else { return Ok(None) };
        let plain = m.expert_norm.is_none() && !m.weigh_act && m.out_norm.is_none() && m.bank.is_none();
        if !(crate::hb_usage::keeping() || crate::calibrate::wants(m.block)) || !plain || !std::ptr::eq(p, &self.big) || p.moe[m.block].top_k().is_none() {
            return Ok(None);
        }
        // (every expert on the GPU and no latent: the experts read the router's slot and the router's choices and weights are the scratch's)
        if !p.moe[m.block].resident().is_some_and(|(_, fc)| fc.is_none()) {
            return Ok(None);
        }
        self.dev.sync()?;
        let at = m.router_input();
        let mut v = vec![0u16; n * p.d.width(at)];
        p.slots[at as usize].read(0, &mut v)?;
        Ok(Some(v))
    }

    /// `kept_input`'s rows of layer `l` kept with the router's choices and their weights, read from the scratch after the operation ran.
    fn keep_input(&self, p: &Part, l: usize, op: &Op, n: usize, x: &[u16]) -> Result<()> {
        let Op::Moe(m) = *op else { return Ok(()) };
        let Some(k) = p.moe[m.block].top_k() else { return Ok(()) };
        let sc = self.moe_sc.get().ok_or_else(|| Error("no mixture-of-experts scratch".into()))?;
        self.dev.sync()?;
        let mut ids = vec![0i64; n * k];
        let mut wts = vec![0f32; n * k];
        sc.ids.read(0, &mut ids)?;
        if crate::calibrate::gathering() {
            return crate::calibrate::taken(m.block, p.d.width(m.router_input()), x, &ids);
        }
        sc.wts.read(0, &mut wts)?;
        crate::hb_usage::keep(l, p.d.width(m.router_input()), x, &ids, &wts)
    }

    /// The gated residuals', the n-gram embedding's and the mean-pooled indexer's kernels (kernels/qwen4x.cu), where the description has those kinds.
    fn kqx(&self) -> Result<&crate::kern::qwen4x::KernQx> {
        self.kqx.as_ref().ok_or_else(|| Error("a gated residual, n-gram embedding or mean-pooled indexer in a model loaded without its kernels".into()))
    }

    /// The matrices of the gated mixes made in plain bf16 beside their packs, where this engine runs them by those (`mix_parts::plain`): the model's, and those of its own draft head. The checkpoint's own values where the load kept them
    /// (`Part::mixes`), whose room on the host is given back here.
    fn hold_mixes(&mut self) -> Result<()> {
        let Some(mut k) = self.mix.take() else { return Ok(()) };
        for p in std::iter::once(&mut self.big).chain(self.draft.as_mut().map(|x| &mut x.p)) {
            let own = std::mem::take(&mut p.mixes);
            for (down, up, inject) in p.d.layers.iter().flatten().filter_map(Op::gated_mix) {
                let Some(m) = p.mix_mats(down, up, inject) else { continue };
                k.hold(self.dev.stream, &m, own.get(&down).zip(own.get(&up)).map(|(a, b)| [&a[..], &b[..]]))?;
            }
        }
        self.mix = Some(k);
        Ok(())
    }

    /// The kernels and matrices of a mix of `n` rows by parts, where it runs so: whole matrices of the block layouts (or any held in plain bf16), an inject matrix in bf16, no pass whose sums are to be the other
    /// launches' (`even_sums`) and none that records what its products read. Never a matter of what the rows are, a prompt's or a reply's: up to the rows it has room for a row's bits are its own. (More rows than that: `MixParts::run_many`.)
    fn mix_in_parts<'a>(
        &'a self,
        p: &'a Part,
        n: usize,
        down: usize,
        up: usize,
        inject: Option<usize>,
    ) -> Option<(&'a crate::mix_parts::MixParts, crate::mix_parts::Mats<'a>)> {
        let k = self.mix.as_ref().filter(|_| !self.even_sums() && !crate::calibrate::reading())?;
        let m = p.mix_mats(down, up, inject)?;
        (k.plain(&m).is_some() || (k.has(n) && crate::mix_parts::MixParts::takes(&m))).then_some((k, m))
    }

    /// The gated residuals' mix of the streams S into H on n rows (`StreamsMix::Gated`, `HeadMix::Gated`): each stream normed by `norm` into Hq (None: the update of the
    /// streams before has done it), `down`'s product into Mid and its activation, `up`'s into Cp, the gated mean into H; with `inject`, its product into Kv and the streams'
    /// weights into hcp.
    unsafe fn gated_mix(&self, p: &Part, n: usize, norm: Option<usize>, down: usize, up: usize, inject: Option<usize>) -> Result<()> {
        let (s, d, hc) = (self.dev.stream, p.d.hidden, p.d.streams());
        let (sn, mid, gw) = (p.slot(Slot::Hq), p.slot(Slot::Mid), p.slot(Slot::Cp));
        if let Some(w) = norm {
            self.kern.rows.run(s, &Rows::stream_norm(p.slot(Slot::S), p.small[w].ptr, sn, n as u32, d as i32, hc as u32, p.d.eps))?;
        }
        if let Some((k, m)) = self.mix_in_parts(p, n, down, up, inject) {
            let rows = crate::mix_parts::Rows { x: sn, mid, h: p.slot(Slot::H), inj: self.hcp.ptr };
            if let Some(k) = k.plain(&m) {
                return k.run(s, &m, rows, n);
            }
            if n <= k.most {
                return k.run(s, &m, rows, n);
            }
            let room = crate::mix_parts::many::Room { gates: gw, ws: &self.ws, done: &self.done };
            return k.run_many(s, &m, rows, n, room, || self.gated_down(p, down, sn, n, mid));
        }
        self.gated_down(p, down, sn, n, mid)?;
        self.lin(&p.mats[up], mid, n, gw)?;
        // (a bf16 matrix's product is made in the mix's own launch: both read the normed streams, and its sums are those of its own launch)
        let inject = match inject.map(|w| &p.mats[w]) {
            None => residual::Inject::None,
            Some(w @ Mat::Dense(b, ..)) => {
                if crate::calibrate::reading() {
                    self.record_input(w, sn, n)?;
                }
                residual::Inject::By(b.ptr)
            }
            Some(w) => {
                self.lin(w, sn, n, p.slot(Slot::Kv))?;
                residual::Inject::Made(p.slot(Slot::Kv))
            }
        };
        self.kres.gated(s, gw, sn, inject, p.slot(Slot::H), self.hcp.ptr, n as u32, d as i32, hc)
    }

    /// The gated mix's down product of the normed streams at `x` with its activation, by launches of their own.
    unsafe fn gated_down(&self, p: &Part, down: usize, x: u64, n: usize, mid: u64) -> Result<()> {
        self.lin(&p.mats[down], x, n, mid)?;
        self.kqx()?.silu4(self.dev.stream, mid, n * p.d.width(Slot::Mid), p.d.streams())
    }

    /// The gated residual streams S after a block on n rows: each += the block's output O times its weight in hcp, and then the steps joined to the update (`fuse::finish`),
    /// whose slots are the streams' rows too.
    unsafe fn gated_post(&self, p: &Part, n: usize, finish: &fuse::Joined) -> Result<()> {
        let (d, hc) = (p.d.hidden as i32, p.d.streams());
        let mut call = Rows::stream_update(p.slot(Slot::S), p.slot(Slot::O), self.hcp.ptr, n as u32, d, hc as u32).then(&finish.steps).eps(finish.eps);
        for &(k, of) in &finish.slots {
            call = match of {
                fuse::Operand::Rows(slot) => call.slot(k, p.slot(slot), hc as i32 * d),
                fuse::Operand::Small(w) => call.slot(k, p.small[w].ptr, 0),
            }
            .group(k, d);
        }
        self.kern.rows.run(self.dev.stream, &call)
    }

    unsafe fn op(&self, p: &Part, l: usize, i: usize, op: &Op, n: usize, pos: (u64, u64)) -> Result<()> {
        self.run_stage(p, l, &fuse::Stage::alone(i), op, n, pos)
    }

    /// Stage `stage` of layer `l`, its core the operation `op`, on the pass's n rows, with what the pass joined to it (src/dynamic/fuse.rs).
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_stage(&self, p: &Part, l: usize, stage: &fuse::Stage, op: &Op, n: usize, pos: (u64, u64)) -> Result<()> {
        if !stage.runs(op) {
            return err(format!("layer {l}, operations {:?}: steps joined to a core that does not take them", stage.ops));
        }
        let i = stage.core;
        let s = self.dev.stream;
        let (nu, eps, hid) = (n as u32, p.d.eps, p.d.hidden as i32);
        let nt = norm_threads(hid)?;
        match *op {
            Op::EmbedNorm { scale, norm } => {
                self.kern.rows.run(s, &Rows::scale_norm(p.slot(Slot::X), scale, p.small[norm].ptr, p.slot(Slot::H), nu, hid, eps))?;
                self.mark("norms")
            }
            Op::Linear { w, x, y, name } => {
                self.lin(&p.mats[w], p.slot(x), n, p.slot(y))?;
                self.lora_add(p, (l, i), &p.mats[w], p.slot(x), n, p.slot(y))?;
                self.mark(name)
            }
            Op::F8Lin { w, x, y, name } => {
                p.f8[w].linear(&self.lib, p.slot(x), n, p.slot(y), self.ws.ptr, self.ws.bytes, self.done.ptr, s)?;
                self.mark(name)
            }
            Op::Attn(ref a) => match a.picked {
                true => self.attn_picked(p, a, n, pos.0),
                false => self.attn(p, a, n, pos),
            },
            Op::AddNorm { y, post, scalar, next } => {
                let sc = scalar.map_or(0u64, |k| p.small[k].ptr);
                let call = Rows::sandwich(p.slot(Slot::X), p.slot(y), p.small[post].ptr, sc, p.small[next].ptr, p.slot(Slot::H), nu, hid, eps);
                self.kern.rows.run(s, &call)?;
                self.mark("norms")
            }
            Op::GeluMul { inter } => {
                self.kern.rows.run(s, &Rows::gate(lists::GELU_GATE_ROUNDED, p.slot(Slot::Gu), p.slot(Slot::M), nu, inter as i32))?;
                self.mark("gelu")
            }
            Op::Norm { x, w, y } => {
                self.kern.rows.run(s, &Rows::norm(lists::NORM_ROOT, (p.slot(x), hid), p.small[w].ptr, (p.slot(y), hid), nu, hid, eps))?;
                self.mark("norms")
            }
            Op::DraftIn { scale } => {
                let bh = self.big.d.hidden as i32;
                launch!(self.kg.draft_in, [((2 * bh) as u32 * nu).div_ceil(256).min(64), 1, 1], [256, 1, 1], s; self.big.slot(Slot::X), scale, p.slot(Slot::Hid), p.slot(Slot::In), bh, n as i32)
            }
            Op::MtpIn { norm_embed, norm_hidden, front: MtpFront::Streams { embed, hidden } } => {
                let (k, d, hc) = (self.kqx()?, p.d.hidden, p.d.streams());
                let ones = self.head_ones.as_ref().ok_or_else(|| Error("a draft head's input in an engine without its weights of one".into()))?;
                self.k35.rmsnorm(s, self.big.slot(Slot::X), p.small[norm_embed].ptr, p.slot(Slot::H), nu, hid, eps)?;
                self.lin(&p.mats[embed], p.slot(Slot::H), n, p.slot(Slot::O))?;
                k.hc_norm(s, p.slot(Slot::Hid), p.small[norm_hidden].ptr, p.slot(Slot::Hq), n, d, eps, hc)?;
                self.lin_streams(&p.mats[hidden], p.slot(Slot::Hq), (n, hc), p.slot(Slot::S), d)?;
                self.kern.rows.run(s, &Rows::stream_update(p.slot(Slot::S), p.slot(Slot::O), ones.ptr, nu, hid, hc as u32))?;
                self.mark("draft head: input")
            }
            Op::MtpIn { norm_embed, norm_hidden, front: MtpFront::Joined { eh, norm } } => {
                // (the two normed rows side by side in In, rows 2 hidden apart: the embedding's, then the model's state's)
                let (cat, w) = (p.slot(Slot::In), 2 * hid);
                let half = |x: u64, by: usize, y: u64| {
                    let rows = |list| Rows::norm(list, (x, hid), p.small[by].ptr, (y, w), nu, hid, eps);
                    // (each weight's list and threads as a norm of the layers runs it: `Op::RmsNorm`)
                    match norm {
                        NormW::Plain => rows(lists::NORM),
                        NormW::PlusOne => rows(lists::NORM_PLUS_ONE),
                        NormW::Input => rows(lists::NORM_INPUT).threads(256),
                        NormW::Rounded => rows(lists::NORM_ROUNDED).threads(512),
                    }
                };
                self.kern.rows.run(s, &half(self.big.slot(Slot::X), norm_embed, cat))?;
                self.kern.rows.run(s, &half(p.slot(Slot::Hid), norm_hidden, cat + (hid * 2) as u64))?;
                self.lin(&p.mats[eh], cat, n, p.slot(Slot::X))?;
                self.mark("draft head: input")
            }
            Op::MtpIn { front: MtpFront::Block { .. }, .. } => {
                // (each token's embedding row, the model's X, as the head's streams)
                self.kres.streams(s, self.big.slot(Slot::X), p.slot(Slot::S), nu, hid, p.d.streams())?;
                self.mark("draft head: input")
            }
            Op::MtpIn { front: MtpFront::Flash { .. }, .. } => {
                // (each token's embedding row, the model's X, as the drafter's residual)
                copy_d2d_async(p.slot(Slot::X), self.big.slot(Slot::X), n * p.d.hidden * 2, s)?;
                self.mark("draft head: input")
            }
            Op::BlockConv { conv, side, base, block, x, y } => {
                let k = self.kblock.as_ref().ok_or_else(|| Error("a block draft model's convolution in an engine without its kernels".into()))?;
                // (a block of the pass that runs may be cut: `BlockRun::rows_for`)
                let block = k.rows_now().min(block);
                k.kern.conv(s, &conv, side, (p.slot(x), p.slot(Slot::Cp), p.small[base].ptr), p.slot(y), n, p.d.hidden, block)?;
                self.mark("draft head: a convolution over the block")
            }
            Op::Tap { at, of, mixed } => {
                let (x, ns) = if mixed {
                    (p.slot(Slot::H), 1)
                } else if p.d.width(Slot::S) > 0 {
                    (p.slot(Slot::S), p.d.streams())
                } else {
                    (p.slot(Slot::X), 1)
                };
                self.kres.tap(s, x, p.slot(Slot::Blk), nu, hid, ns, at, of)?;
                self.mark("draft head: the model's taps")
            }
            Op::RmsNorm { x, w, y, weight, eps } => {
                // (the slot's own width: the hidden size, or a narrower activation's)
                let (k, (x, w, y)) = (p.d.width(x) as i32, (p.slot(x), p.small[w].ptr, p.slot(y)));
                match weight {
                    NormW::Plain => self.kern.rmsnorm(s, x, w, y, nu, k, eps)?,
                    NormW::PlusOne => self.k35.rmsnorm(s, x, w, y, nu, k, eps)?,
                    NormW::Input => self.kres.rms_in(s, x, w, y, nu, k, eps)?,
                    NormW::Rounded => self.kern.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x, k), w, (y, k), nu, k, eps).threads(512))?,
                }
                self.mark("norms")
            }
            Op::LayerNorm { x, w, b, y, eps } => {
                // (the slot's own width)
                let k = p.d.width(x) as i32;
                self.kern.rows.run(s, &Rows::layer_norm((p.slot(x), k), (p.small[w].ptr, p.small[b].ptr), (p.slot(y), k), nu, k, eps))?;
                self.mark("norms")
            }
            Op::NormAdd { y, w, plus1 } => {
                if plus1 {
                    self.k35.rmsnorm_add(s, p.slot(Slot::X), p.slot(y), p.small[w].ptr, p.slot(Slot::H), nu, hid, eps)?;
                } else {
                    self.kern.rmsnorm_add(s, p.slot(Slot::X), p.slot(y), p.small[w].ptr, p.slot(Slot::H), nu, hid, eps)?;
                }
                self.mark("norms")
            }
            Op::GdnConv { w, state, cd, row } => {
                if self.verifying.get() {
                    // (a verify pass: this layer's b, a rows and convolution input kept for `rewind`)
                    let k = self.verify.as_ref().and_then(|v| v.keep[l].as_ref()).ok_or_else(|| Error(format!("layer {l}: no room kept for a verify pass")))?;
                    let ba = p.d.width(Slot::Ba);
                    copy_d2d_async(k.ptr, p.slot(Slot::Ba), n * ba * 2, s)?;
                    copy_d2d_async(k.ptr + (self.checked * ba * 2) as u64, p.slot(Slot::Mix), n * row * 2, s)?;
                }
                let (x, y) = (p.slot(Slot::Mix) + self.rows_before(row), p.slot(Slot::Xc) + self.rows_before(cd));
                self.k35.conv(s, x, row as i32, p.small[w].ptr, self.state(state), y, n as i32, cd as i32)?;
                self.mark("linear attention: convolution")
            }
            Op::GdnDelta { a_log, dt_bias, state, cd, nk, nv } => {
                let (xc, ba, core) =
                    (p.slot(Slot::Xc) + self.rows_before(cd), p.slot(Slot::Ba) + self.rows_before(2 * nv), p.slot(Slot::Core) + self.rows_before(nv * 128));
                let (sba, al, dtb, st) = (2 * nv as i32, p.small[a_log].ptr, p.small[dt_bias].ptr, self.state(state));
                let (cd, ni, nk, nv) = (cd as i32, n as i32, nk as i32, nv as i32);
                // (a verify pass's rows one after another, as steps)
                if self.chunked && n > 1 && !self.verifying.get() {
                    self.k35.delta_prompt(s, self.gdn.as_ref(), xc, cd, ba, sba, al, dtb, st, core, ni, nk, nv)?;
                } else {
                    self.k35.delta(s, false, xc, cd, ba, sba, al, dtb, st, core, ni, nk, nv)?;
                }
                self.mark("linear attention: delta rule")
            }
            Op::GatedNorm { w, row, nv, z_off, sigmoid } => {
                let (core, z) = (p.slot(Slot::Core), p.slot(Slot::Mix) + (z_off * 2) as u64);
                if sigmoid {
                    self.kqx()?.gnorm(s, core, z, row, p.small[w].ptr, n, nv, eps)?;
                } else {
                    self.k35.gated_norm(s, core, z, row as i32, p.small[w].ptr, nu, nv as i32, eps)?;
                }
                self.mark("linear attention: gated norm")
            }
            Op::GateUpSilu { w, inter } => {
                // (our own dense product fuses the SiLU where the matrix is decoded first, as Qwen3.5's engine; not where an adapter adds to the
                // product's output before its SiLU)
                if let Mat::Packed(pk) = &p.mats[w] {
                    if pk.tp_rows == 0
                        && !self.adapted(p, (l, i))
                        && self.blas.is_none()
                        && self.own
                        && self.decoded_way(pk, n)?
                        && pk.pack.rows as usize == 2 * inter
                        && inter.is_multiple_of(128)
                    {
                        // (a dense model's corpus pass: this product's input too, which `lin` does not see here)
                        if crate::calibrate::reading() {
                            self.record_input(&p.mats[w], p.slot(Slot::H), n)?;
                        }
                        self.lib.unpack(&pk.pack, 0, pk.pack.rows, self.scratch_w.ptr, s)?;
                        self.mark(DECODED)?;
                        self.kern.gemm_silu(s, p.slot(Slot::H), self.scratch_w.ptr, p.slot(Slot::M), nu as i32, pk.pack.rows as i32, pk.pack.cols as i32)?;
                        return self.mark("MLP: gate and up product, SiLU");
                    }
                }
                self.lin(&p.mats[w], p.slot(Slot::H), n, p.slot(Slot::Gu))?;
                self.lora_add(p, (l, i), &p.mats[w], p.slot(Slot::H), n, p.slot(Slot::Gu))?;
                self.kern.silu_mul(s, p.slot(Slot::Gu), p.slot(Slot::M), nu, inter as i32)?;
                self.mark("MLP: gate and up product, SiLU")
            }
            Op::MambaConv { w, bias, state, cd, row, x_off } => {
                // (in a pass over several sequences: this sequence's rows and its state)
                self.kmamba.conv(
                    s,
                    p.slot(Slot::Mix) + self.rows_before(row) + (x_off * 2) as u64,
                    row as i32,
                    p.small[w].ptr,
                    p.small[bias].ptr,
                    self.state(state),
                    p.slot(Slot::Xc) + self.rows_before(cd),
                    n as i32,
                    cd as i32,
                )?;
                self.mark("Mamba-2: convolution")
            }
            Op::MambaScan { dt_bias, a_log, d, state, cd, row, dt_off, nh, ng } => {
                let (dtr, st) = (p.slot(Slot::Mix) + self.rows_before(row) + (dt_off * 2) as u64, self.state(state));
                let (dtb, al, dd) = (p.small[dt_bias].ptr, p.small[a_log].ptr, p.small[d].ptr);
                let (core, xc) = (p.slot(Slot::Core) + self.rows_before(nh * crate::kern::MAMBA2_HEAD), p.slot(Slot::Xc) + self.rows_before(cd));
                if let Some(parts) = self.scan_parts.as_ref().filter(|p| self.chunked && p.takes(n)) {
                    parts.scan(s, xc, cd as i32, dtr, row as i32, dtb, al, dd, st, core, n as i32, nh as i32, ng as i32, 0.0)?;
                    return self.mark("Mamba-2: scan");
                }
                match &self.ssd {
                    None if self.chunked && n > 1 => {
                        self.kmamba.scan(s, xc, cd as i32, dtr, row as i32, dtb, al, dd, st, core, n as i32, nh as i32, ng as i32, 0.0)?
                    }
                    Some(ws) if self.chunked && n > 1 => {
                        self.kmamba.ssd(s, ws, xc, cd as i32, dtr, row as i32, dtb, al, dd, st, core, n as i32, nh as i32, ng as i32, 0.0)?
                    }
                    _ => self.kmamba.ssm(s, xc, cd as i32, dtr, row as i32, dtb, al, dd, st, core, n as i32, nh as i32, ng as i32, 0.0)?,
                }
                self.mark("Mamba-2: scan")
            }
            Op::MambaNorm { w, row, di, ng } => {
                self.kmamba.gated_norm(s, p.slot(Slot::Core), p.slot(Slot::Mix), row as i32, p.small[w].ptr, nu, di as i32, ng as i32, eps)?;
                self.mark("Mamba-2: gated norm")
            }
            Op::ShortConv { w, state, d, taps, row } => {
                // (in a pass over several sequences: this sequence's rows and its state)
                let (x, y) = (p.slot(Slot::Proj) + self.rows_before(row), p.slot(Slot::Xc) + self.rows_before(d));
                self.kconv.conv(s, x, row as i32, p.small[w].ptr, self.state(state), y, n as i32, d as i32, taps as i32)?;
                self.mark("short convolution")
            }
            Op::ConvRes { x, row, at, d, w, state, taps, div } => {
                // (in a pass over several sequences: this sequence's rows, from the operation's first column)
                let xs = p.slot(x) + self.rows_before(row) + (2 * at) as u64;
                self.kconv.res(s, xs, row as i32, p.small[w].ptr, self.state(state), n as i32, d as i32, taps as i32, div)?;
                self.mark("short convolution with its residual")
            }
            Op::ConvDyn { x, row, at, d, heads, w, dy, dy_row, dy_at, state, taps, div } => {
                // (in a pass over several sequences: this sequence's rows of both slots, from the operation's columns)
                let xs = p.slot(x) + self.rows_before(row) + (2 * at) as u64;
                let ys = p.slot(dy) + self.rows_before(dy_row) + (2 * dy_at) as u64;
                let shape = (d as i32, heads as i32);
                self.kconv.dyn_conv(s, xs, row as i32, p.small[w].ptr, (ys, dy_row as i32), self.state(state), n as i32, shape, taps as i32, div)?;
                self.mark("dynamic short convolution with its residual")
            }
            Op::HeadClip { x, row, at, heads, dim, w, t } => {
                // (each row alone: every row of the pass at once)
                let xs = p.slot(x) + (2 * at) as u64;
                let wp = w.map_or(0, |i| p.small[i].ptr);
                self.kconv.head_clip(s, xs, row as i32, wp, nu, heads as u32, dim as u32, t)?;
                self.mark("L2 clips of heads")
            }
            Op::Cols { from, from_row, from_at, to, to_row, to_at, width } => {
                let src = p.slot(from) + (2 * from_at) as u64;
                let dst = p.slot(to) + (2 * to_at) as u64;
                self.kern.parts_rows(s, src, from_row, dst, to_row, width, n)?;
                self.mark("columns copied")
            }
            #[cfg(feature = "dev")]
            Op::Moe(ref m) if self.products.named() => self.launches_named("experts", products::Of::Experts, n, || self.moe(p, m, n)),
            Op::Moe(ref m) => self.moe(p, m, n),
            Op::Streams => self.kres.streams(s, p.slot(Slot::X), p.slot(Slot::S), nu, hid, p.d.streams()),
            Op::StreamsPre { mix: mix @ (StreamsMix::Hc { f, base, scale } | StreamsMix::HcOutside { f, base, scale }), norm, round } => {
                let (fp, bp, sp) = (p.small[f].ptr, p.small[base].ptr, p.small[scale].ptr);
                let (h, nw, (hc_eps, iters)) = (p.slot(Slot::H), p.small[norm].ptr, p.d.hc);
                let outside = matches!(mix, StreamsMix::HcOutside { .. });
                self.kres.pre(s, p.slot(Slot::S), (fp, bp, sp), nw, h, self.hcp.ptr, self.hc_part.ptr, nu, hid, (eps, hc_eps, iters), round, None, outside)?;
                self.mark("hyper-connections")
            }
            Op::StreamsPre { mix: StreamsMix::Apart { f, base, scale, magnitude }, norm, round } => {
                let (fp, bp, sp) = (p.small[f].ptr, p.small[base].ptr, p.small[scale].ptr);
                let (h, nw, (hc_eps, _)) = (p.slot(Slot::H), p.small[norm].ptr, p.d.hc);
                self.kres.pre(
                    s,
                    p.slot(Slot::S),
                    (fp, bp, sp),
                    nw,
                    h,
                    self.hcp.ptr,
                    self.hc_part.ptr,
                    nu,
                    hid,
                    (eps, hc_eps, 0),
                    round,
                    Some(magnitude),
                    false,
                )?;
                self.mark("hyper-connections")
            }
            Op::StreamsPre { mix: StreamsMix::HcLagged { f, base, scale, first }, norm, round } => {
                let (fp, bp, sp) = (p.small[f].ptr, p.small[base].ptr, p.small[scale].ptr);
                let (h, nw, (hc_eps, iters)) = (p.slot(Slot::H), p.small[norm].ptr, p.d.hc);
                self.kres.pre(s, p.slot(Slot::S), (fp, bp, sp), nw, h, self.hcp.ptr, self.hc_part.ptr, nu, hid, (eps, hc_eps, iters), round, None, false)?;
                // (H again, from the previous lagged block's weights; this block's kept in Lag for the next)
                self.kres.lag(s, p.slot(Slot::S), p.slot(Slot::Lag), self.hcp.ptr, nw, h, nu, hid, eps, (first, true), round)?;
                self.mark("hyper-connections")
            }
            Op::StreamsHead { mix: HeadMix::LastPre, norm, round } => {
                self.kres.lag(s, p.slot(Slot::S), p.slot(Slot::Lag), self.hcp.ptr, p.small[norm].ptr, p.slot(Slot::H), nu, hid, eps, (false, false), round)?;
                self.mark("hyper-connections")
            }
            Op::StreamsPre { mix: StreamsMix::Gated { down, up, inject }, norm, .. } => {
                self.gated_mix(p, n, (!stage.begun).then_some(norm), down, up, Some(inject))?;
                self.mark("gated residuals")
            }
            Op::StreamsPost { gated: true, .. } => {
                self.gated_post(p, n, &stage.finish)?;
                self.mark("gated residuals")
            }
            Op::StreamsPost { round, .. } => {
                self.kres.post(s, p.slot(Slot::S), p.slot(Slot::O), self.hcp.ptr, nu, hid, round)?;
                self.mark("hyper-connections")
            }
            Op::StreamsHead { mix: HeadMix::Gated { down, up }, norm, .. } => {
                self.gated_mix(p, n, (!stage.begun).then_some(norm), down, up, None)?;
                self.mark("gated residuals")
            }
            Op::StreamsHead { mix, norm, round } => {
                let w = match mix {
                    HeadMix::Weighted([f, b, sc]) | HeadMix::WeightedOutside([f, b, sc]) => Some((p.small[f].ptr, p.small[b].ptr, p.small[sc].ptr)),
                    _ => None,
                };
                let outside = matches!(mix, HeadMix::WeightedOutside(_));
                self.kres.head(s, p.slot(Slot::S), w, self.hc_part.ptr, p.small[norm].ptr, p.slot(Slot::H), nu, hid, (eps, p.d.hc.0), round, outside)?;
                self.mark("hyper-connections")
            }
            Op::IdxMean { heads, dim, block, q_norm, k_norm, rope, keys, pools } => {
                self.idx_mean(p, (heads, dim, block), q_norm, k_norm, rope, keys, pools, n, pos.0)
            }
            Op::IdxPick(ref x) if matches!(x.keys, IdxKeys::Pools(_)) => self.idx_pick_pools(p, l, x, n, pos.0),
            Op::IdxPick(ref x) if matches!(x.keys, IdxKeys::BlockMax { .. }) => self.idx_pick_max(p, l, x, n, pos.0),
            Op::IdxRegions(ref x) => self.idx_regions(p, x, n, pos.0),
            Op::IdxPick(ref x) if matches!(x.keys, IdxKeys::Regions { .. }) => self.idx_pick_regions(p, l, x, n, pos.0),
            Op::IdxDash(ref x) => self.idx_dash(p, x, n, pos.0),
            Op::IdxPick(ref x) if matches!(x.keys, IdxKeys::Dash { .. }) => self.idx_pick_dash(p, l, x, n, pos.0),
            Op::NgramRows(ref x) => self.ngram_rows(p, x, n),
            Op::NgramAdd(ref x) => {
                self.ngram_add(p, x, n)?;
                if self.verifying.get() && x.conv.is_some() {
                    // (a verify pass: this layer's convolution's inputs kept for `rewind`)
                    let k =
                        self.verify.as_ref().and_then(|v| v.ngram[l].as_ref()).ok_or_else(|| Error(format!("layer {l}: no room kept for a verify pass")))?;
                    copy_d2d_async(k.ptr, p.slot(Slot::M), n * p.d.width(Slot::M) * 2, s)?;
                }
                Ok(())
            }
            Op::KdaConv { w, state, c, row, w32 } => {
                if self.verifying.get() {
                    // (a verify pass: this layer's convolution input rows kept for `rewind`)
                    let k = self.verify.as_ref().and_then(|v| v.kda[l].as_ref()).ok_or_else(|| Error(format!("layer {l}: no room kept for a verify pass")))?;
                    copy_d2d_async(k.ptr, p.slot(Slot::Mix), n * row * 2, s)?;
                }
                let (x, y) = (p.slot(Slot::Mix) + self.rows_before(row), p.slot(Slot::Xc) + self.rows_before(c));
                self.kglm.conv(s, x, row as i32, p.small[w].ptr, w32, self.state(state), y, n as i32, c as i32)?;
                self.mark("linear attention: convolution")
            }
            Op::KdaDelta { a_log, dt_bias, state, heads, bound, ba } => {
                // (in a step of several sequences the gates' rows are the copied slot's (Op::Parts ran on all the rows), the sequence's at its offset)
                let bb = if self.at.get().is_some() { p.slot(ba.slot) + self.rows_before(heads) } else { p.view(ba, n) };
                let verifying = self.verifying.get();
                if verifying {
                    // (a verify pass: the gates' product rows kept for `rewind`, after the convolution's input)
                    let k = self.verify.as_ref().and_then(|v| v.kda[l].as_ref()).ok_or_else(|| Error(format!("layer {l}: no room kept for a verify pass")))?;
                    let row = kda_room(&p.d.layers[l]).map_or(0, |r| r.0);
                    copy_d2d_async(k.ptr + (self.checked * row * 2) as u64, p.slot(Slot::Qo), n * heads * 128 * 2, s)?;
                    copy_d2d_async(k.ptr + (self.checked * (row + heads * 128) * 2) as u64, bb, n * heads * 2, s)?;
                }
                // (a verify pass's rows one after another, as steps)
                let (xc, fg) = (p.slot(Slot::Xc) + self.rows_before(3 * heads * 128), p.slot(Slot::Qo) + self.rows_before(heads * 128));
                let (dtb, al, st, core) = (p.small[dt_bias].ptr, p.small[a_log].ptr, self.state(state), p.slot(Slot::Core) + self.rows_before(heads * 128));
                if self.chunked && n > 1 && !verifying {
                    self.kglm.delta_prompt(s, self.kda.as_ref(), xc, fg, dtb, al, bb, st, core, n as i32, heads as i32, bound)?;
                } else {
                    self.kglm.delta(s, false, xc, fg, dtb, al, bb, st, core, n as i32, heads as i32, bound)?;
                }
                self.mark("linear attention: delta rule")
            }
            Op::KdaOut { w, heads, w32, iq } => {
                self.kglm.delta_out(s, p.slot(Slot::Core), p.view(iq, n), p.small[w].ptr, w32, p.slot(Slot::Att), nu, heads as i32, eps)?;
                self.mark("linear attention: gated norm")
            }
            Op::LinearAt { w, x, y, name } => {
                self.lin(&p.mats[w], p.view(x, n), n, p.slot(y))?;
                self.lora_add(p, (l, i), &p.mats[w], p.view(x, n), n, p.slot(y))?;
                self.mark(name)
            }
            Op::Parts { row, parts } => {
                if n > 1 {
                    for (at, w, slot) in parts {
                        self.kern.parts_rows(s, p.slot(Slot::Mix) + (at * 2) as u64, row, p.slot(slot), w, w, n)?;
                    }
                }
                Ok(())
            }
            Op::Mla(ref a) => self.mla(p, l, a, n, pos.0),
            Op::HeadMix { u, v, heads, rank, width, hpg } => self.head_mix(p, (u, v), (heads, rank, width, hpg), n),
            Op::SigmoidGate { x, g, width } => self.sigmoid_gate(p, x, g, width, n),
            Op::NormGate { x, down, up, rank } => self.norm_gate(p, x, (down, up), rank, n),
            Op::DepthMix(m) => {
                let (blk, hd) = (p.slot(Slot::Blk), hid as usize);
                let o = if m.add { p.slot(Slot::O) } else { 0 };
                let at = m.push.map_or(0, |b| blk + (b * hd * 2) as u64);
                let (wn, wp, w) = (p.small[m.w_n].ptr, p.small[m.w_p].ptr, p.small[m.w].ptr);
                self.kres.depth_mix(
                    s,
                    blk,
                    p.d.width(Slot::Blk),
                    m.nb,
                    p.slot(Slot::X),
                    o,
                    (wn, wp),
                    at,
                    w,
                    p.slot(Slot::H),
                    p.d.width(Slot::H),
                    hd,
                    m.eps,
                    (m.plus1, m.normed as i32),
                    nu,
                )?;
                self.mark("depth mix and norm")
            }
            Op::DepthMixInto { mix: m, y } => {
                // (a mix of the same sources by another query into a slot of its own: an attention's keys' or values' input, Inkling 2's; no add, no push)
                let (blk, hd) = (p.slot(Slot::Blk), hid as usize);
                let (wn, wp, w) = (p.small[m.w_n].ptr, p.small[m.w_p].ptr, p.small[m.w].ptr);
                if m.add {
                    return err("a depth mix into a slot of its own that adds the block's output: the first mix of a block does");
                }
                let at = m.push.map_or(0, |b| blk + (b * hd * 2) as u64);
                self.kres.depth_mix(
                    s,
                    blk,
                    p.d.width(Slot::Blk),
                    m.nb,
                    p.slot(Slot::X),
                    0,
                    (wn, wp),
                    at,
                    w,
                    p.slot(y),
                    p.d.width(y),
                    hd,
                    m.eps,
                    (m.plus1, m.normed as i32),
                    nu,
                )?;
                self.mark("depth mix and norm into a slot")
            }
            Op::DepthMixRaw { mix: m, y } => {
                let (blk, hd) = (p.slot(Slot::Blk), hid as usize);
                let o = if m.add { p.slot(Slot::O) } else { 0 };
                let at = m.push.map_or(0, |b| blk + (b * hd * 2) as u64);
                let (wn, wp, w) = (p.small[m.w_n].ptr, p.small[m.w_p].ptr, p.small[m.w].ptr);
                let mode = m.normed as i32 | crate::dynamic::residual::DM_RAW;
                self.kres.depth_mix(
                    s,
                    blk,
                    p.d.width(Slot::Blk),
                    m.nb,
                    p.slot(Slot::X),
                    o,
                    (wn, wp),
                    at,
                    w,
                    p.slot(y),
                    p.d.width(y),
                    hd,
                    m.eps,
                    (false, mode),
                    nu,
                )?;
                self.mark("depth mix into a gate")
            }
            Op::MsgMix { bank, nb, q, ones, y } => {
                // (the sources but the last as the mix's sources, the last as its partial sum, a column of the same rows)
                let (b, hd) = (p.slot(bank), hid as usize);
                if nb < 2 || p.d.width(bank) != nb * hd {
                    return err(format!("a message of {nb} sources from rows of {} values, where two or more sources of {hd} are", p.d.width(bank)));
                }
                let (wn, wp) = (p.small[q].ptr, p.small[ones].ptr);
                let mode = 1 | crate::dynamic::residual::DM_RAW | crate::dynamic::residual::DM_ROWS;
                let last = b + ((nb - 1) * hd * 2) as u64;
                self.kres.depth_mix(
                    s,
                    b,
                    p.d.width(bank),
                    nb - 1,
                    last,
                    0,
                    (wn, wp),
                    0,
                    wp,
                    p.slot(y),
                    p.d.width(y),
                    hd,
                    crate::runtime::kinds::NORMED_MIX_EPS,
                    (false, mode),
                    nu,
                )?;
                self.mark("message mix")
            }
            Op::MsgGate { h, m, down, forget, gain, rank, w, eps, y } => {
                let weights = (p.small[down].ptr, p.small[forget].ptr, p.small[gain].ptr);
                self.kres.msg_gate(
                    s,
                    (p.slot(h), p.d.width(h)),
                    (p.slot(m), p.d.width(m)),
                    weights,
                    p.small[w].ptr,
                    (p.slot(y), p.d.width(y)),
                    (hid as usize, rank),
                    eps,
                    nu,
                )?;
                self.mark("message gate and norm")
            }
            Op::PassEnd { bank, first, last } => {
                let (blk, bw, x, hd) = (p.slot(Slot::Blk), p.d.width(Slot::Blk), p.slot(Slot::X), hid as usize);
                let (to, tw, groups) = (p.slot(bank), p.d.width(bank), last.saturating_sub(first + 1));
                if last <= first || last * hd > bw || tw != (groups + 1) * hd {
                    return err(format!("a pass's end over groups {first}..{last} of {} into rows of {tw} values, of a width of {hd}", bw / hd.max(1)));
                }
                self.kres.add(s, x, p.slot(Slot::O), n * hd)?;
                if groups > 0 {
                    self.kern.parts_rows(s, blk + (2 * (first + 1) * hd) as u64, bw, to, tw, groups * hd, n)?;
                }
                self.kern.parts_rows(s, x, hd, to + (2 * groups * hd) as u64, tw, hd, n)?;
                self.kern.parts_rows(s, blk + (2 * first * hd) as u64, bw, x, hd, hd, n)?;
                self.mark("a looped pass's end")
            }
            Op::Add { x } => {
                self.kres.add(s, p.slot(Slot::X), p.slot(x), n * hid as usize)?;
                self.mark("residual add")
            }
            Op::MoeEarly { block, mix: m } => {
                if n != 1 || !p.moe[block].early_wanted() {
                    return Ok(());
                }
                let (h, hd) = (p.slot(Slot::Att), hid as usize);
                let (wn, wp, w) = (p.small[m.w_n].ptr, p.small[m.w_p].ptr, p.small[m.w].ptr);
                self.kres.depth_mix(
                    s,
                    p.slot(Slot::Blk),
                    p.d.width(Slot::Blk),
                    m.nb,
                    p.slot(Slot::X),
                    0,
                    (wn, wp),
                    0,
                    w,
                    h,
                    hd,
                    hd,
                    m.eps,
                    (m.plus1, m.normed as i32),
                    1,
                )?;
                p.moe[block].early(self, h)?;
                self.mark("experts: the early guess")
            }
            Op::GatedAct { inter, act } => {
                self.kmoe.act(s, p.slot(Slot::Gu), p.slot(Slot::M), n, inter, &act)?;
                self.mark("MLP: activation")
            }
            Op::Xielu { inter, numbers } => {
                self.kmoe.xielu(s, p.slot(Slot::Gu), p.slot(Slot::M), p.small[numbers].ptr, n, inter)?;
                self.mark("MLP: xIELU")
            }
            Op::GatherHeads { own, whole } => {
                let c = tp::comm().ok_or_else(|| Error("an attention by heads across GPUs, on a thread of no group of them".into()))?;
                let (t, y) = (c.temp(s, n * own * 2)?, p.slot(Slot::Att));
                copy_d2d_async(t, y, n * own * 2, s)?;
                c.gather(s, t, n, own, y, whole)?;
                self.mark("attention: the heads' outputs gathered")
            }
            Op::Nop => Ok(()),
            Op::Deep { set, last } => {
                // (the model's own rows alone, and only where its images are open: else nothing is queued)
                let Some(dp) = self.vis.as_ref().and_then(|v| v.deep.as_ref()).filter(|_| std::ptr::eq(p, &self.big)) else { return Ok(()) };
                if n > dp.cap || set >= dp.sets {
                    return err(format!("a pass of {n} rows and set {set}, where the images' rows hold {} rows of {} sets", dp.cap, dp.sets));
                }
                let d = dp.rows.ptr + (set * dp.cap * hid as usize * 2) as u64;
                launch!(dp.k, [nu, 1, 1], [nt, 1, 1], s; p.slot(Slot::X), d, dp.flags.ptr, hid, last as i32)?;
                self.mark("images: rows added")
            }
            Op::EmbedKeep { scale, norm, .. } => {
                let x = p.slot(Slot::X);
                match scale == 1.0 {
                    true => self.kern.rmsnorm(s, x, p.small[norm].ptr, p.slot(Slot::H), nu, hid, eps)?,
                    false => self.kern.rows.run(s, &Rows::scale_norm(x, scale, p.small[norm].ptr, p.slot(Slot::H), nu, hid, eps))?,
                }
                let k = hid as usize;
                self.kern.parts_rows(s, x, k, p.slot(Slot::Blk), k, k, n)?;
                self.mark("norms")
            }
            Op::LayerInput { at, dim, x, own, blend, y, y_row, y_at } => {
                use crate::kern::steps::{lists, OUT};
                let (t, k) = (p.slot(Slot::In) + (2 * at) as u64, p.d.width(Slot::In) as i32);
                let r = Rows::new(lists::LAYER_INPUT, nu, dim as i32).num(0, own).num(1, blend);
                let to = p.slot(y) + (2 * y_at) as u64;
                self.kern.rows.run(s, &r.slot(0, t, k).slot(1, p.slot(x), dim as i32).slot(OUT, to, y_row as i32))?;
                self.mark("per-layer input")
            }
            Op::Rows { x, from, y, to, at, width } => {
                self.kern.parts_rows(s, p.slot(x), from, p.slot(y) + (at * 2) as u64, to, width, n)?;
                self.mark("rows laid side by side")
            }
            Op::Blend { x, y, factors, width } => {
                let f = p.small[factors].ptr;
                self.kres.gate(s, p.slot(x), p.slot(y), f, f + (width * 4) as u64, nu, width as i32)?;
                self.mark("value residual: blend")
            }
            Op::GatedResidual { alpha, beta } => {
                self.kres.gate(s, p.slot(Slot::X), p.slot(Slot::O), p.small[alpha].ptr, p.small[beta].ptr, nu, hid)?;
                self.mark("residual gates")
            }
            Op::Fp8 { .. } => self.op_v4(p, op, n),
            Op::CompQ { .. }
            | Op::CompKv { .. }
            | Op::Compress { .. }
            | Op::IdxQ { .. }
            | Op::IdxKeys { .. }
            | Op::IdxPick(_)
            | Op::CompAttn { .. }
            | Op::OGroupLora { .. }
            | Op::OGroupLoraStack { .. } => self.op_comp(p, l, op, n, pos.0),
        }
    }

    /// An operation on a sequence's caches or states (`rows::takes_lead`, the attention kind's apart: `attn_lead`, `attn_picked_lead`) on the pass's first `rows.0` rows of its
    /// `rows.1`, each a decode row of its own sequence, at positions `pos`: one launch of each kernel for all of them, each row through its own block tables and states
    /// (`rows::RowTabs`); each row's arithmetic is its own sequence's pass's on its one token.
    unsafe fn op_lead(&self, p: &Part, l: usize, op: &Op, rows: (usize, usize), pos: u64) -> Result<()> {
        match op {
            op if rows::rows_state(op) => self.state_lead(p, op, rows),
            Op::IdxMean { heads, dim, block, q_norm, k_norm, rope, keys, pools } => {
                self.idx_mean_lead(p, l, (*heads, *dim, *block), (*q_norm, *k_norm, *rope), (*keys, *pools), rows.0, pos)
            }
            Op::IdxPick(x) if matches!(x.keys, IdxKeys::Pools(_)) => self.pick_pools_lead(p, l, x, rows.0, pos),
            Op::IdxPick(x) if matches!(x.keys, IdxKeys::BlockMax { .. }) => self.pick_max_lead(p, l, x, rows.0, pos),
            Op::IdxRegions(x) => self.idx_regions_lead(p, x, rows.0, pos),
            Op::IdxPick(x) if matches!(x.keys, IdxKeys::Regions { .. }) => self.pick_regions_lead(p, l, x, rows.0, pos),
            Op::IdxDash(x) => self.idx_dash_lead(p, x, rows.0, pos),
            Op::IdxPick(x) if matches!(x.keys, IdxKeys::Dash { .. }) => self.pick_dash_lead(p, l, x, rows.0, pos),
            Op::NgramRows(x) => self.ngram_rows_lead(p, x, rows.0),
            Op::NgramAdd(x) => self.ngram_add_lead(p, x, rows.0),
            op => self.comp_lead(p, l, op, rows, pos),
        }
    }

    /// The model's layers of experts whose every expert is on the GPU (`MoeBlock::core`), and the library the engine's products go through: what
    /// `glyd-engine moecheck --kernels` holds the experts' two kernels to the same bits on.
    pub fn moe_cores(&self) -> (&crate::ffi::Lib, Vec<&crate::moe::MoeLayer>) {
        (&self.lib, self.big.moe.iter().filter_map(|b| b.core()).collect())
    }

    /// A mixture of experts (`MoeOp`) on n rows.
    ///
    /// A development build's GLYD_ENGINE_MOE_ALONE=1: the rows of a step that decodes one after another, each as a pass of its own, so that a row's bits turn on no other row's experts: what tells
    /// whether replies part by how many rows share an expert or by something else (slow, and with the rows' graphs off: GLYD_ENGINE_ROWS_GRAPH=0).
    unsafe fn moe(&self, p: &Part, m: &MoeOp, n: usize) -> Result<()> {
        if (2..=64).contains(&n) && m.bank.is_none() && crate::tune!("GLYD_ENGINE_MOE_ALONE").as_deref() == Some("1") {
            return (0..n).try_for_each(|r| self.moe_at(p, m, r, 1));
        }
        self.moe_at(p, m, 0, n)
    }

    /// `moe` on the n rows from row `at` on.
    unsafe fn moe_at(&self, p: &Part, m: &MoeOp, at: usize, n: usize) -> Result<()> {
        if let Some(j) = m.bank {
            return self.moe_bank(p, m, j, n);
        }
        let s = self.dev.stream;
        let b = &p.moe[m.block];
        let of = |slot: Slot| p.slot(slot) + (at * p.d.width(slot) * 2) as u64;
        let (x, y) = (of(m.x), of(m.y));
        let plain = m.expert_norm.is_none() && !m.weigh_act && m.out_norm.is_none();
        // (the router's input: H, or the slot plain experts read whole, their router too (`MoeOp::router_input`: LongCat-Flash's shortcut experts, on the
        // normed input an earlier block left there))
        let h = of(m.router_input());
        if (plain && m.logit_scale != 1.0) || (m.hash.is_some() && !m.weigh_act) {
            return err(format!("{m:?}: a router's logit scale and hash routing are the normed or the weighed experts'"));
        }
        // (before the scratch is made none of its calls ran, and it starts with every row's own bits)
        if let Some(sc) = self.moe_sc.get() {
            sc.may_tile(self.experts_beside());
        }
        let Some((layer, fc)) = b.resident() else {
            if !plain {
                return err(format!("{m:?}: normed or weighed experts are all on the GPU"));
            }
            // (experts in a cache, or at the hummingbird level: the block's own launches, over this engine's buffers)
            b.forward(self, h, n, y)?;
            return self.mark("mixture of experts");
        };
        let sc = self.moe_sc.get().ok_or_else(|| Error("no mixture-of-experts scratch".into()))?;
        if let Some((post_w, pe)) = m.expert_norm {
            layer.forward_normed(&self.lib, sc, s, h, x, n, y, layer.w.router.ptr, m.logit_scale, p.small[post_w].ptr, pe, self.moe_inv.ptr)?;
        } else if let Some((norm_w, eps)) = m.out_norm {
            // (each expert's output normed by its own row of weights, Ergo's: the router and the experts both read x)
            layer.forward_out_normed(&self.lib, sc, s, x, n, y, layer.w.router.ptr, p.small[norm_w].ptr, eps, self.moe_inv.ptr)?;
        } else if m.weigh_act {
            let hash = match m.hash {
                Some(t) => Some((p.small[t].ptr, self.tok.as_ref().ok_or_else(|| Error("hash routing without the tokens' buffer".into()))?.ptr)),
                None => None,
            };
            let ones = self.ones.as_ref().ok_or_else(|| Error("weighed experts without the weights of one".into()))?;
            layer.forward_weighed(self, sc, s, h, x, n, y, hash, ones.ptr, m.fp8)?;
        } else {
            match fc {
                None => layer.forward(self, sc, s, h, n, y)?,
                Some((fc1, fc2)) => layer.with_shared(self, sc, s, h, n, y, &mut || {
                    layer.route(sc, s, h, layer.cfg.router_hidden, n)?;
                    self.lin(fc1, h, n, p.slot(Slot::Mix))?;
                    layer.experts(&self.lib, sc, s, p.slot(Slot::Mix), n, p.slot(Slot::Xc))?;
                    self.lin(fc2, p.slot(Slot::Xc), n, y)
                })?,
            }
        }
        self.mark("mixture of experts")
    }

    /// A block that reads a bank (`MoeOp::bank`: block `j` of the part holds its router and routed experts, every expert on the GPU or in the expert cache)
    /// on n rows: the bank's router and experts on the block's own `x` (its own normed input), their sum into `y`, the block's own shared expert added
    /// (`experts::Reader`), as the holder's own block computes its layer (`MoeLayer::forward`) with its shared expert in the place of the holder's. A bank
    /// in the expert cache is one layer of it, the holder's (`MoeLayer::cache`): a reader's call is that layer's call (`MoeLayer::experts` through the
    /// store: its choices read, its misses copied into the holder's places), so the bank's experts are held once, on the GPU and in the computer's memory.
    /// Plain experts alone (no norm of their outputs, by the latent's or by a weight of each expert's own (`MoeOp::out_norm`), their weights not in the
    /// activation, no hash routing or logit scale), the shared expert of the bank's shape, whose scratch the holder's made; not a bank of a hummingbird
    /// directory's or FP8 experts.
    unsafe fn moe_bank(&self, p: &Part, m: &MoeOp, j: usize, n: usize) -> Result<()> {
        let s = self.dev.stream;
        if m.expert_norm.is_some() || m.out_norm.is_some() || m.weigh_act || m.hash.is_some() || m.fp8 > 0 || m.logit_scale != 1.0 {
            return err(format!(
                "{m:?}: a bank's reader runs plain experts (no norm of each expert's output, its weight not in the activation, no hash routing or logit scale)"
            ));
        }
        let sx = p.moe[m.block].reads_bank().ok_or_else(|| Error(format!("{m:?}: block {} holds no shared expert of a bank's reader", m.block)))?;
        let bank = p.moe.get(j).filter(|b| b.reads_bank().is_none());
        let Some((layer, None)) = bank.and_then(|b| b.resident()) else {
            return err(format!(
                "{m:?}: block {j} is not a bank's block whose every expert is on this GPU or in the expert cache ({})",
                crate::runtime::kinds::Moe::BANK_HELD_NOT_RUN
            ));
        };
        let c = &layer.cfg;
        let own = (sx.inter, sx.up.pack.cols as usize, sx.down.whole_rows());
        let same = layer.shared.as_ref().is_some_and(|h| (h.inter, h.up.pack.cols as usize, h.down.whole_rows()) == own && h.act == sx.act)
            && layer.shared8.is_none()
            && layer.shared.as_ref().is_some_and(|h| h.up.pack.is_twelve() == sx.up.pack.is_twelve());
        // (the expert cache's places of the holder's stacks (`MoeLayer::cache`) are the bank's; a hummingbird directory's or FP8 experts are not run here)
        let held_otherwise = layer.hb.is_some() || layer.hb_cache.is_some() || layer.f8.is_some();
        if c.router_hidden != c.hidden || held_otherwise || !same || p.moe[m.block].top_k() != Some(c.router.top_k) {
            return err(format!(
                "{m:?}: a bank's reader whose shared expert is not of the bank's shape {:?}, or a bank of experts on another width, a hummingbird \
                 directory's or FP8 as released",
                layer.shape().shared
            ));
        }
        let sc = self.moe_sc.get().ok_or_else(|| Error("no mixture-of-experts scratch".into()))?;
        sc.may_tile(self.experts_beside());
        let (x, y) = (p.slot(m.x), p.slot(m.y));
        let a = if layer.cache.is_some() { None } else { self.aside_of(Place::SharedExpert, &[&sx.up, &sx.down], n) };
        Aside::beside(
            a,
            Place::SharedExpert,
            (s, sc.room()),
            &mut |s, room| crate::moe::shared_mlp_with(c, Some(sx), self, sc, (s, room), x, n),
            &mut || {
                layer.route(sc, s, x, c.hidden, n)?;
                layer.experts(&self.lib, sc, s, x, n, y)
            },
            &mut || crate::moe::shared_add_with(Some(sx), sc, s, n, y),
        )?;
        self.mark("mixture of experts")
    }

    /// DeepSeek-V4's activations to FP8 as the release's products quantize their input (kernels/dsv4.cu) on n rows.
    unsafe fn op_v4(&self, p: &Part, op: &Op, n: usize) -> Result<()> {
        let v = self.v4.as_ref().ok_or_else(|| Error("a DeepSeek-V4 operation in a model loaded without its buffers".into()))?;
        let (s, nu) = (self.dev.stream, n as u32);
        let k = &v.k;
        match *op {
            Op::Fp8 { x, y, .. } if v.dims.sim == crate::cpu_fp4::Sim::Off => {
                if x != y {
                    crate::dev::copy_d2d_async(p.slot(y), p.slot(x), n * p.d.width(x) * 2, s)?;
                }
                self.mark("activations to FP8")
            }
            Op::Fp8 { x, y, block } => {
                let w = p.d.width(x);
                launch!(k.fp8, [nu, ((w / block) as u32).div_ceil(4), 1], [128, 1, 1], s; p.slot(x), p.slot(y), w as i32, block as i32)?;
                self.mark("activations to FP8")
            }
            _ => unreachable!(),
        }
    }

    /// GLYD_OP_DUMP's line of each slot after operation `i` of layer `l` (`usize::MAX`: the first operation) on the pass's `n` rows: the rows' bytes hashed
    /// together (FNV-1a), then each row's alone (32 bits), so that a row of a pass of several sequences is compared with the same row in a pass of its
    /// own; after a streams operation the block's mixing weights (`hcp`, fp32 [n, 24]) as slot `hcp`. GLYD_OP_DUMP_ROWS=N,M,..: only passes of those rows.
    fn dump_op(&self, p: &Part, l: usize, i: usize, op: &Op, n: usize) -> Result<()> {
        let Some(d) = &self.dump else { return Ok(()) };
        use std::io::Write;
        self.dev.sync()?;
        let mut d = d.borrow_mut();
        let (pass, name, at) = (d.1, rows::op_name(op), if l == usize::MAX { -1 } else { l as i64 });
        let fnv = |v: &[u16]| v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3));
        let mut line = |k: &str, v: &[u16], w: usize| -> Result<()> {
            let rows: Vec<String> = v.chunks(w.max(1)).map(|r| format!("{:08x}", fnv(r) as u32)).collect();
            writeln!(d.0, "{pass} {at} {i} {name} {k} {:016x} {}", fnv(v), rows.join(",")).map_err(|e| Error(e.to_string()))
        };
        for (k, b) in p.slots.iter().enumerate() {
            let w = p.d.widths[k];
            let all = (n * w).min(b.bytes / 2);
            if all == 0 {
                continue;
            }
            let mut v = vec![0u16; all];
            b.read(0, &mut v)?;
            line(&k.to_string(), &v, w)?;
        }
        if matches!(op, Op::StreamsPre { .. } | Op::StreamsPost { .. }) && self.hcp.bytes >= n * 24 * 4 {
            let mut v = vec![0u16; n * 48];
            self.hcp.read(0, &mut v)?;
            line("hcp", &v, 48)?;
        }
        Ok(())
    }

    /// Whether GLYD_OP_DUMP dumps a pass of `n` rows (GLYD_OP_DUMP_ROWS, the passes' rows to dump; every pass without it).
    fn dump_rows(n: usize) -> bool {
        crate::tune!("GLYD_OP_DUMP_ROWS").is_none_or(|v| v.split(',').any(|r| r.trim().parse() == Ok(n)))
    }

    /// Stage `stage` of layer `l`, its core the operation `op` on each sequence's cache or state, on the n rows of a pass over several sequences. `read`: the rows of the pass that are read after it; in a
    /// sequence of which that is its last one or none an attention has no other row attend (`attn_last`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn by_sequence(&self, p: &Part, l: usize, stage: &fuse::Stage, op: &Op, n: usize, pos: (u64, u64), read: Option<&[usize]>) -> Result<()> {
        // (the pass's first rows that decode, a token of a sequence each: an attention layer's, or a recurrent layer's operation that takes them (`rows::rows_state`),
        // for all of them at once, each through its own table or state, which is what each row's own pass computes, bit for bit (the decode's plan is a sequence's
        // own; the recurrent kernels the one-sequence ones' on a token))
        let lead = if rows::takes_lead(op) { self.lead.get() } else { 0 };
        // (the prompts that one launch takes together, of an operation nothing is joined to)
        let together = if stage.is_alone() { self.prompts_at_once(p, op, lead, pos, read)? } else { usize::MAX };
        let mut r = Ok(());
        if let Op::Attn(a) = op {
            if a.writes && self.pages12(p, a.ring).is_some() {
                self.attn_prep(p, a, n, pos)?;
                self.prepped.set(true);
            }
            if lead > 0 {
                r = match a.picked {
                    true => self.attn_picked_lead(p, a, (lead, n), pos.0),
                    false => self.attn_lead(p, a, (lead, n), pos),
                };
            }
        } else if lead > 0 {
            r = self.op_lead(p, l, op, (lead, n), pos.0);
        }
        // (an operation on a sequence's cache or state: each sequence's rows by themselves, as a pass of that sequence alone runs them)
        for (k, part) in self.parts.iter().enumerate().skip(lead) {
            if r.is_err() {
                break;
            }
            if part.rows >= together {
                continue;
            }
            self.at.set(Some(k));
            self.start.set(part.start);
            let off = 4 * part.row0 as u64;
            let at = (pos.0 + off, pos.1 + off);
            r = match (op, read.and_then(|read| read_rows::last_alone(read, part.row0, part.rows))) {
                (Op::Attn(a), Some(last)) if Dyn::asks_few(a) => self.attn_last(p, a, part.rows, at, last),
                _ => self.run_stage(p, l, stage, op, part.rows, at),
            };
            self.at.set(None);
            if r.is_err() {
                break;
            }
        }
        self.prepped.set(false);
        r
    }

    /// Part `p`'s layers on the n rows (positions `pos`), then on the last `head` rows its post projection (a draft model's, into Hid), its LM head, the
    /// soft-cap and the argmax (its logits, tok, val a row each).
    unsafe fn forward(&self, p: &Part, n: usize, pos: (u64, u64), head: usize) -> Result<()> {
        let (s, queue) = (self.dev.stream, std::time::Instant::now());
        let _pass = crate::device::pass_of(n);
        if p.d.blocks.is_some() && !self.both.get() {
            return err(format!("{}: {}", p.d.family, denoise::WHOLE_ALONE));
        }
        // (a pass of pieces (src/dynamic/pieces.rs): a capture queues nothing but its pieces' operations, captured; a replay launches each piece's graph in its place)
        let mode = if std::ptr::eq(p, &self.big) { self.pmode.get() } else { pieces::Mode::Eager };
        // (a capture or a warm-up of the pieces queues nothing but their operations: no preparation, no operation between them, no head)
        let capture = matches!(mode, pieces::Mode::Capture | pieces::Mode::Warm);
        let mut pc = pieces::Run { mode, k: 0, open: false };
        self.pcount.set(0);
        self.layer.set(None);
        if std::ptr::eq(p, &self.big) {
            self.few.ended.set(false);
        }
        #[cfg(feature = "dev")]
        if let Some(a) = &self.aside {
            a.begin();
        }
        if !capture {
            self.dcalls.set(0);
            self.mark("embedding")?;
        }
        let st = if std::ptr::eq(p, &self.big) { self.stage } else { Stage::whole(p.d.layers.len()) };
        if !capture {
            self.pass_prepare(p, n, pos)?;
        }
        let head = if st.last { head } else { 0 };
        // (GLYD_OP_DUMP: a pass's number; a capture's operations are not run, so not hashed: the pieces' and the step graphs')
        let dump = self.dump.is_some() && !capture && !self.capturing.get() && Self::dump_rows(n);
        if let Some(d) = self.dump.as_ref().filter(|_| dump) {
            d.borrow_mut().1 += 1;
        }
        if st.first && !self.in_piece(&mut pc, &p.d.first, || self.op(p, 0, 0, &p.d.first, n, pos))? {
            self.op(p, 0, 0, &p.d.first, n, pos)?;
            if dump {
                self.dump_op(p, usize::MAX, 0, &p.d.first, n)?;
            }
        }
        // (a development build's GLYD_OP_PROBE: after each op, the slots' first rows read back; the first op that leaves a slot not finite named)
        let probe = crate::tune!("GLYD_OP_PROBE").is_some();
        let mut seen = false;
        let plan = p.plans.of(&p.d.layers, st.layers.0..st.layers.1, (&p.d.widths, p.d.eps), n, fuse::Gpu { cc: self.dev.cc, sms: self.dev.sms });
        // (a draft head's pass most of whose rows only later rows' attention reads: from its last attention on, the rows asked for a guess alone, which that attention leaves as the pass's first)
        let brief = self.follows.as_ref().and_then(follow::Follows::brief).filter(|_| !std::ptr::eq(p, &self.big));
        // (a pass of which only the head's rows are read: the others end at the last operation that writes keys or a state)
        let end = self.end_of(p, n, head, mode);
        let mut n = n;
        // (a calibration's pass ends at the last layer it reads: nothing is taken from its logits)
        let through = if std::ptr::eq(p, &self.big) { crate::calibrate::layers().unwrap_or(st.layers.1).min(st.layers.1) } else { st.layers.1 };
        'layers: for (l, ops) in p.d.layers.iter().enumerate().take(through).skip(st.layers.0) {
            if self.prof.is_some() {
                self.layer.set(Some((l, layer_kind(ops))));
            }
            // (a layer whose matrices are in the computer's memory: copied into the slot on this stream first, a node of the step's graph; no pass of pieces has such layers)
            if let Some(r) = &p.ram {
                r.fetch(l, s)?;
            }
            // (the operation whose product went beside the one's before it, or in its launch)
            let mut beside = None;
            for (k, stage) in plan[l].iter().enumerate() {
                let (i, op) = (stage.core, &ops[stage.core]);
                if beside.take() == Some(i) {
                    continue;
                }
                #[cfg(feature = "dev")]
                if let Some(a) = &self.aside {
                    a.late(s)?;
                }
                if let Some(end) = end.as_ref().filter(|e| e.at == (l, i)) {
                    // (the operations after it for other rows than a set of pieces holds: none of its graphs from here on)
                    if self.in_piece(&mut pc, op, || Ok(()))? {
                        return err(format!("layer {l}, operation {i}: a pass's rows end within a piece"));
                    }
                    if !stage.is_alone() {
                        return err(format!(
                            "layer {l}, operations {:?}: steps joined to the operation where a pass's rows end, which are not run for the rows that are read",
                            stage.ops
                        ));
                    }
                    pc.mode = pieces::Mode::Eager;
                    let read = self.rows_read(n, head);
                    if self.parts.is_empty() || rows::row_wise(op) {
                        match (op, read_rows::last_alone(&read, 0, n)) {
                            (Op::Attn(a), Some(last)) if Dyn::asks_few(a) => self.attn_last(p, a, n, pos, last)?,
                            _ => self.run_stage(p, l, stage, op, n, pos)?,
                        }
                    } else {
                        self.by_sequence(p, l, stage, op, n, pos, Some(&read))?;
                    }
                    self.few.end();
                    n = read.len();
                    if n == 0 {
                        break 'layers;
                    }
                    self.keep_read(p, end, &read)?;
                    // (rows of a step's kind from here on, whatever they were: a step's products)
                    self.dec.set(usize::MAX);
                    continue;
                }
                if self.in_piece(&mut pc, op, || self.run_stage(p, l, stage, op, n, pos))? {
                    continue;
                }
                // (not the operation where the pass's rows end: that is a stage of its own above)
                let ends = |i: usize| end.as_ref().is_some_and(|e| e.at == (l, i));
                if let Some(two) = self.two_products(p, ops, &plan[l][k..], n).filter(|x| !ends(x.op)) {
                    self.both_at_once(p, &two, n)?;
                    self.mark(two.name)?;
                    beside = Some(two.op);
                    continue;
                }
                if let Some(small) = self.small_product(p, ops, &plan[l][k..], n).filter(|x| !ends(x.op)) {
                    small.a.fork(s, Place::Product)?;
                    self.lin_by(small.a.stream(), small.w, p.slot(small.x), n, p.slot(small.y), Some(small.a.room()))?;
                    small.a.end()?;
                    self.run_stage(p, l, stage, op, n, pos)?;
                    small.a.join(s, Place::Product)?;
                    beside = Some(small.op);
                    continue;
                }
                if let (Op::Attn(a), Some(b)) = (op, brief.filter(|b| b.at == (l, i))) {
                    if !stage.is_alone() {
                        return err(format!(
                            "layer {l}, operations {:?}: steps joined to a draft head's last attention, which its brief pass does not run",
                            stage.ops
                        ));
                    }
                    self.attn_brief(p, a, &b, pos.0)?;
                    n = self.guess_rows.len();
                    if n == 0 {
                        break 'layers;
                    }
                    self.trace_op(p, l, op, n)?;
                    if dump {
                        self.dump_op(p, l, i, op, n)?;
                    }
                    continue;
                }
                // (a preparation whose keys and values go to 12-bit pages writes staging rows and no sequence's ring: the pass's rows at once, and one
                // write of them; the slots of each sequence's rows the pass made)
                // (a block draft model's convolutions take a pass's blocks one after another, each of a sequence: `Dyn::follow_blocks`)
                if !self.parts.is_empty() && !rows::row_wise(op) && !matches!(op, Op::BlockConv { .. }) {
                    self.by_sequence(p, l, stage, op, n, pos, None)?;
                    self.trace_op(p, l, op, n)?;
                    if dump {
                        self.dump_op(p, l, i, op, n)?;
                    }
                    continue;
                }
                let input = self.route_input(p, op, n)?;
                let kept = self.kept_input(p, op, n)?;
                self.run_stage(p, l, stage, op, n, pos)?;
                self.trace_op(p, l, op, n)?;
                self.trace_route(p, l, op, n, input)?;
                self.trace_pick(p, l, op, n, pos.0)?;
                self.trace_comp_pick(p, l, op, n, pos.0)?;
                if dump {
                    self.dump_op(p, l, i, op, n)?;
                }
                if crate::hb_usage::recording() && std::ptr::eq(p, &self.big) {
                    self.record_routes(p, l, op, n)?;
                }
                if let Some(x) = kept {
                    self.keep_input(p, l, op, n, &x)?;
                }
                if probe && !seen {
                    for (k, b) in p.slots.iter().enumerate() {
                        let w = p.d.widths[k].min(b.bytes / 2);
                        let mut v = vec![0u16; w];
                        copy_d2h_async(v.as_mut_ptr() as *mut _, b.ptr, w * 2, s)?;
                        self.dev.sync()?;
                        let bad = v.iter().filter(|&&h| !f32::from_bits((h as u32) << 16).is_finite()).count();
                        if bad > 0 {
                            eprintln!("layer {l} op {i} ({op:?}): slot {k} has {bad} of {w} not finite");
                            seen = true;
                        }
                    }
                }
            }
            if std::ptr::eq(p, &self.big) && self.tracing() {
                let r = if p.d.width(Slot::S) > 0 { Slot::S } else { Slot::X };
                let mut v = vec![0u16; n * p.d.width(r)];
                copy_d2h_async(v.as_mut_ptr() as *mut _, p.slot(r), v.len() * 2, s)?;
                self.dev.sync()?;
                if let Some(t) = self.trace.borrow_mut().as_mut() {
                    t.push(v);
                }
            }
        }
        #[cfg(feature = "dev")]
        if let Some(a) = &self.aside {
            a.settle(s)?;
        }
        self.piece_close(&mut pc)?;
        self.layer.set(None);
        if capture {
            // (the pieces end at the last layer: the head is eager, its rows the pass's own)
            return Ok(());
        }
        if head > 0 {
            self.logits_pass(p, n, head)?;
        }
        // (`Gaps`: a draft model's or a draft head's pass too, whose round is one step)
        self.gap_end()?;
        self.queued.set(queue.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }

    /// The head on the last `head` of part `p`'s pass of n rows (`forward`'s last work, and the CUDA backend's head piece): the rows it reads moved to the pass's
    /// last (a pass over several sequences), the draft model's post projection, the final norm where the description adds it here, the LM head, its soft-cap,
    /// and each row's best token.
    unsafe fn logits_pass(&self, p: &Part, n: usize, head: usize) -> Result<()> {
        let s = self.dev.stream;
        // (a pass over several sequences: the rows the head reads, the last of each sequence that asks for a token, moved to the pass's last rows in order)
        let w = (p.d.hidden * 2) as u64;
        let moved: Vec<Slot> = [Slot::X, Slot::H].into_iter().chain(p.d.final_norm.map(|f| f.1)).collect();
        // (a draft head's brief pass has them there already: `attn_brief`)
        let brief = self.follows.as_ref().is_some_and(|f| f.brief().is_some());
        let rows_moved: &[usize] = if std::ptr::eq(p, &self.big) {
            // (a pass that ended for them alone has them at its first rows, in order, and no other)
            if self.few.ended.get() {
                &[]
            } else {
                &self.head_rows
            }
        } else if brief {
            &[]
        } else {
            &self.guess_rows
        };
        // (a draft head that follows the step reads the state of its every row, those at the pass's end too, which the rows moved there write over)
        if let Some(f) = self.follows.as_ref().filter(|f| f.reads_moved() && std::ptr::eq(p, &self.big) && moves(rows_moved, n)) {
            f.keep_states(self, n)?;
        }
        // (a block drafter's, some rows of each sequence's block, are listed: in one launch for all of them)
        let listed = if std::ptr::eq(p, &self.big) { 0 } else { self.kblock.as_ref().map_or(0, block::BlockRun::moves) };
        let rows_moved: &[usize] = if listed == 0 {
            rows_moved
        } else {
            self.move_listed(p, listed, n, rows_moved.len())?;
            &[]
        };
        for (j, &src) in rows_moved.iter().enumerate().rev() {
            let dst = n - rows_moved.len() + j;
            if dst != src {
                for &slot in &moved {
                    copy_d2d_async(p.slot(slot) + dst as u64 * w, p.slot(slot) + src as u64 * w, w as usize, s)?;
                }
            }
        }
        let (logits, room) = (p.logits.at(0, head)?, p.tok.bytes.min(p.val.bytes) / 4);
        if head > room {
            return err(format!("a head on {head} rows, where its tokens have room for {room}"));
        }
        self.head_at(p, n - head, head, [logits, p.tok.ptr, p.val.ptr])?;
        self.mark("head")
    }

    /// The head on `head` rows of part `p`'s last pass from its row `from` on: their logits, each row's best token and its logit into `out`'s three places. It
    /// changes no row of the pass's residual, so it runs on other rows of the same pass after it (src/dynamic/score.rs).
    unsafe fn head_at(&self, p: &Part, from: usize, head: usize, out: [u64; 3]) -> Result<()> {
        let (s, [logits, tok, val]) = (self.dev.stream, out);
        let hl = self.head_rows_in(p, from, head)?;
        // (a draft head's LM head is the model's)
        let lm = if !std::ptr::eq(p, &self.big) && matches!(p.d.first, Op::MtpIn { .. }) { &self.big.mats[self.big.d.lm] } else { &p.mats[p.d.lm] };
        // (one sequence's guesses may be chosen among its first rows)
        let short = if std::ptr::eq(p, &self.big) { None } else { self.short_now() };
        let (lm, vocab) = short.map_or((lm, p.d.vocab), |x| (&x.mat, x.turn.rows));
        self.lin_wide(lm, hl, head, logits, !std::ptr::eq(p, &self.big))?;
        let steps = self.head_steps(p);
        if !steps.none() {
            self.kern.logits_steps(s, logits, head, vocab, 0, &steps)?;
        }
        // (a draft head that chooses among pairs finds its rows' largest logits itself, writes its tokens where this one's would go, and says how sure it is of them: `Dyn::block_pairs`)
        let pairs = !std::ptr::eq(p, &self.big) && block::front(&p.d).is_some_and(|f| f.3.is_some());
        if pairs && self.kblock.as_ref().is_some_and(|b| b.best) {
            return Ok(());
        }
        self.kern.argmax_rows(s, logits, vocab as i32, head as u32, tok, val)?;
        // (a draft head that follows a server's sequences says how sure it is of each token, where it chooses the largest logit)
        match self.sums_at(0, head) {
            sums if sums != 0 && !std::ptr::eq(p, &self.big) && !pairs => self.kern.exp_sum_rows(s, logits, vocab as i32, head as u32, val, 1.0, sums),
            _ => Ok(()),
        }
    }

    /// The rows the LM head multiplies, of the `head` rows of part `p`'s last pass from its row `from` on: the draft model's post projection, and the final norm
    /// where the description adds it here. No row of the pass's residual changes, so it runs on other rows of the same pass after it (src/dynamic/score.rs).
    unsafe fn head_rows_in(&self, p: &Part, from: usize, head: usize) -> Result<u64> {
        let (s, first) = (self.dev.stream, (from * p.d.hidden * 2) as u64);
        if let Some(post) = p.d.post {
            self.lin(&p.mats[post], p.slot(Slot::H) + first, head, p.slot(Slot::Hid))?;
        }
        Ok(match p.d.final_norm {
            Some((w, y, plus1)) => {
                let (x, y, w, out, rows, hid) =
                    (p.slot(Slot::X) + first, p.slot(y) + first, p.small[w].ptr, p.slot(Slot::Hlast), head as u32, p.d.hidden as i32);
                if plus1 {
                    self.k35.rmsnorm_add(s, x, y, w, out, rows, hid, p.d.eps)?;
                } else {
                    self.kern.rmsnorm_add(s, x, y, w, out, rows, hid, p.d.eps)?;
                }
                p.slot(Slot::Hlast)
            }
            None => p.slot(Slot::H) + first,
        })
    }

    /// What a pass of part `p` on n rows at `pos` makes once for every layer before its operations run: the tables of its rows that decode, each its sequence's
    /// (`rows::RowTabs`), the 12-bit pages' slots, and the rows' lengths and first tokens the attention's decode reads. Every caller of `op` runs it first (`forward`, and
    /// kindcheck's operation-by-operation passes).
    unsafe fn pass_prepare(&self, p: &Part, n: usize, pos: (u64, u64)) -> Result<()> {
        if !std::ptr::eq(p, &self.big) {
            return Ok(());
        }
        if !self.parts.is_empty() && self.lead.get() > 0 {
            self.row_tables(pos.0)?;
        }
        if self.lossless.is_some() {
            self.kv12_prepare(n, pos)?;
        }
        self.lib_decode_prepare(n, pos)?;
        self.mark("attention: the rows' lengths")
    }

    fn capture_graph(&mut self) -> Result<()> {
        self.st.write(0, &[0i32])?;
        self.rope_write(&[(self.seq, 0)])?;
        let st = self.st.ptr;
        // SAFETY: live buffers of the engine; the stream is synchronized after.
        unsafe {
            if self.stage.first {
                self.embed(&[0u32])?;
            }
            self.forward(&self.big, 1, (st, st), 1)?;
        }
        self.dev.sync()?;
        // (--prof: the warm-up's events given back; the capture's, nodes of the graph, kept with it, the old graph's after it is gone)
        if let Some(p) = &self.prof {
            let evs = std::mem::take(&mut *p.borrow_mut());
            self.spare.borrow_mut().extend(evs.into_iter().map(|m| m.ev));
        }
        self.capturing.set(true);
        let g = self.dev.capture(|| {
            // SAFETY: as above.
            unsafe { self.forward(&self.big, 1, (st, st), 1) }
        });
        self.capturing.set(false);
        self.graph = Some(g?);
        self.gcalls = self.dcalls.get();
        if let Some(p) = &self.prof {
            self.gmarks = std::mem::take(&mut *p.borrow_mut());
        }
        self.replayed.set(false);
        self.reset()
    }

    fn read_sample(&mut self) -> Result<Sample> {
        // SAFETY: the pinned buffer holds 4096 bytes; the copies complete at the synchronize.
        unsafe {
            copy_d2h_async(self.host.ptr, self.big.tok.ptr, 4, self.dev.stream)?;
            copy_d2h_async((self.host.ptr as *mut u8).add(8) as *mut _, self.big.val.ptr, 4, self.dev.stream)?;
        }
        // (the step's work is queued: the host tier's copies it may make beside it, before the wait, #569)
        self.host_window()?;
        self.dev.sync()?;
        // SAFETY: the pinned bytes were just written.
        let (token, logit) = unsafe { (*(self.host.ptr as *const i32), *((self.host.ptr as *const u8).add(8) as *const f32)) };
        Ok(Sample { token: token as u32, logit, logprob: None })
    }

    /// What a cut between two layers carries (docs/range-worker.md): `handed_over` of the description, each `[rows, width]` bf16, one after the other.
    pub fn boundary(&self) -> Vec<(Slot, usize)> {
        handed_over(&self.big.d)
    }

    fn io_words(&self, n: usize) -> usize {
        self.boundary().iter().map(|&(_, w)| n * w).sum()
    }

    /// What each layer costs on this GPU: its matrices' bytes, the keys and values a token adds to its rings (bf16), and its per-sequence states (zeroed at a new sequence); zeros for another
    /// stage's layer. Then the embedding's and the LM head's bytes (0 where another stage holds them) and the small tensors' total (the norms, the linear attention's parameters, all layers').
    pub fn layer_costs(&self) -> (Vec<(usize, usize, usize)>, usize, usize, usize) {
        let p = &self.big;
        let (a, b) = self.stage.layers;
        let layers =
            p.d.layers
                .iter()
                .enumerate()
                .map(|(l, ops)| {
                    if !(a..b).contains(&l) {
                        return (0, 0, 0);
                    }
                    let w = ops.iter().flat_map(Op::mats).map(|k| p.mats[k].bytes()).sum();
                    let mut rings: Vec<usize> = ops.iter().flat_map(Op::rings).collect();
                    rings.dedup();
                    let mut states: Vec<usize> = ops.iter().flat_map(Op::states).collect();
                    states.sort_unstable();
                    states.dedup();
                    (w, rings.iter().map(|&r| p.d.rings[r].token_bytes()).sum(), states.iter().map(|&s| self.states[s].bytes).sum())
                })
                .collect();
        let embed = if self.stage.first { p.mats[p.d.embed].bytes() } else { 0 };
        let head = if self.stage.last && p.d.lm != p.d.embed { p.mats[p.d.lm].bytes() } else { 0 };
        (layers, embed, head, p.small.iter().map(|b| b.bytes).sum())
    }

    /// The per-sequence states this stage holds, in bytes.
    pub fn state_bytes(&self) -> usize {
        self.states.iter().map(|b| b.bytes).sum()
    }

    /// n rows through this stage's layers, the first at position `at`: the tokens' embedding where it is the first stage, else the previous stage's slots
    /// from `io`; this stage's slots into `io` where it is not the last; the head on the last `head` rows where it is the last (`head_out` reads them).
    pub fn stage_rows(&mut self, tokens: &[u32], at: usize, io: &mut Vec<u16>, head: usize) -> Result<()> {
        let n = tokens.len();
        // (the last row may stand at the context's last place, as a step's may: the token after it needs none)
        if n == 0 || n > self.chunk || at + n > self.ctx {
            return err(format!("{n} rows at {at}: a chunk holds {} and the cache {}", self.chunk, self.ctx));
        }
        if self.stage.last && (head > n || head > self.head_room()) {
            return err(format!("the head on {head} rows of {n}: this stage has room for {} (set_head_rows)", self.head_room()));
        }
        if !self.stage.first && io.len() != self.io_words(n) {
            return err(format!("{} words from the previous stage, where {n} rows take {}", io.len(), self.io_words(n)));
        }
        // (a chunk past a verify pass: nothing to go back in)
        self.pending = None;
        // (the last stage's head rows: their candidates and sums are made of them when asked, as of one GPU's step's: `Split::top`, `Split::mass`)
        self.cands.fresh(if self.stage.last { head } else { 0 });
        self.dev.sync()?;
        // (exact replies: a prompt's chunk of one token is a prompt's row, not the step the graph holds: `stage_chunk` says which)
        let step = self.dec.get() > 0 || !self.even_sums();
        let one = n == 1 && step && self.graph.is_some() && !self.verifying.get();
        if one {
            self.st.write(0, &[at as i32])?;
        } else {
            self.pos.write(0, &(0..n).map(|i| (at + i) as i32).collect::<Vec<i32>>())?;
        }
        self.pages_told(self.seq, at, tokens)?;
        self.rope_write(&(0..n).map(|i| (self.seq, (at + i) as i64)).collect::<Vec<_>>())?;
        let pp = if one { self.st.ptr } else { self.pos.ptr };
        self.start.set(at);
        // (a development build's GLYD_STAGE_DUMP: the last stage's boundary slots too, as they are before the head)
        let dump = crate::tune!("GLYD_STAGE_DUMP").is_some();
        // SAFETY: live buffers of the engine, sized for a chunk; io holds the slots' rows (checked above); the stream orders the copies and launches, and is synchronized before io is read.
        unsafe {
            if self.stage.first {
                self.embed(tokens)?;
                // (an image's rows over its tokens' embedding: this stage holds the tower, the stages after it turn the rows by the same positions)
                self.stage_images(&[(self.seq, 0, at, n)])?;
            } else {
                // (the rows' tokens, which an operation of a later stage may read as the embedding hands them to the first: the n-gram embedding's rows, hash routing)
                if let Some(v) = &self.tok {
                    v.write(0, &tokens.iter().map(|&t| t as i32).collect::<Vec<i32>>())?;
                }
                self.stage_ngram(tokens)?;
                let mut off = 0usize;
                for (sl, w) in self.boundary() {
                    copy_h2d_async(self.big.slot(sl), io[off..].as_ptr() as *const _, n * w * 2, self.dev.stream)?;
                    off += n * w;
                }
            }
            match self.one_graph() {
                Some(g) if one => {
                    self.replay(g)?;
                    self.one_replays.set(self.one_replays.get() + 1);
                    self.rplayed.set(None);
                    self.dcalls.set(self.gcalls);
                    self.gap_end()?;
                }
                // (the last stage's pass ends for the rows its head reads, as one GPU's does, and so has its bits)
                _ => {
                    self.ask_few(!dump);
                    let r = self.forward(&self.big, n, (pp, pp), head);
                    self.ask_few(false);
                    r?
                }
            }
            if !self.stage.last || dump {
                io.resize(self.io_words(n) + if dump { n * self.big.d.hidden } else { 0 }, 0);
                let mut off = 0usize;
                for (sl, w) in self.boundary() {
                    copy_d2h_async(io[off..].as_mut_ptr() as *mut _, self.big.slot(sl), n * w * 2, self.dev.stream)?;
                    off += n * w;
                }
                // (and H, the head's input)
                if dump {
                    copy_d2h_async(io[off..].as_mut_ptr() as *mut _, self.big.slot(Slot::H), n * self.big.d.hidden * 2, self.dev.stream)?;
                }
            }
        }
        self.dev.sync()?;
        self.set_seq_n(self.seq, at + n);
        // (GLYD_PROF=1: a stage's pass, a decode row or a chunk's rows; a verify pass's rows as a chunk's)
        self.prof_pass((n == 1) as usize, if n == 1 { 0 } else { n })
    }

    /// A verify pass (drafted tokens checked, docs/range-worker.md): `stage_rows` on 1 to `checked` rows, each row as a decode step runs it (the delta rule one row
    /// after another, the decode step's attention, products of few rows), so each row's outputs are the step's at its position, bit for bit; and what `rewind`
    /// needs kept (the states before the pass, each linear-attention layer's inputs). One row is a plain step (the graph): `rewind` keeps it. A description
    /// with no operation `unverifiable_op` names.
    pub fn verify_rows(&mut self, tokens: &[u32], at: usize, io: &mut Vec<u16>, head: usize) -> Result<()> {
        let n = tokens.len();
        if let Some(op) = unverifiable_op(&self.big.d) {
            return err(format!(
                "a verify pass on {}: its operation {} is not run row after row as steps, or not gone back in by rewind",
                self.big.d.family,
                rows::op_name(op)
            ));
        }
        if n == 0 || n > self.checked {
            return err(format!("a verify pass of {n} rows: 1 to {}", self.checked));
        }
        // (experts whose block holds every expert on the GPU run each row as a step; the expert cache's misses are the host's, whose sums are not a step's)
        if let Some(b) = self.big.moe.iter().position(|b| b.resident().is_none()) {
            return err(format!(
                "a verify pass on {}: its experts' block {b} is not held whole on the GPU (the expert cache's rows are not each a step's)",
                self.big.d.family
            ));
        }
        // (the copy below is this pass's: an earlier one is gone, another sequence's too where they share the room)
        self.pending = None;
        if self.one_room {
            self.seqs.iter_mut().flatten().for_each(|s| s.pending = None);
        }
        if n > 1 {
            if self.verify.is_none() {
                self.verify = Some(self.verify_room()?);
            }
            if let Some(v) = self.verify.as_mut() {
                v.tokens = tokens.to_vec();
            }
            if self.vpart.is_none() {
                self.vpart = Some(self.verify_part()?);
            }
            self.keep_states()?;
            self.verifying.set(true);
        }
        let r = self.stage_rows(tokens, at, io, head);
        self.verifying.set(false);
        r?;
        #[cfg(feature = "dev")]
        self.rounds_to.set(self.rounds_to.get().max(at + n));
        self.pending = Some((at, n));
        Ok(())
    }

    /// The per-sequence states copied aside (a verify pass's first step; `rewind` puts them back). Queued on the stream.
    pub fn keep_states(&self) -> Result<()> {
        let v = self.verify.as_ref().ok_or_else(|| Error("no room for a verify pass yet (verify_rows makes it)".into()))?;
        for (o, b) in v.snap.iter().zip(&self.states) {
            // SAFETY: two live buffers of b's size; the stream orders the copy before the pass.
            unsafe { copy_d2d_async(o.ptr, b.ptr, b.bytes, self.dev.stream)? };
        }
        Ok(())
    }

    /// Of the last pass, a verify pass of `rows` rows at `start`, the first `keep` stay (1 to rows): each linear-attention layer's states back to before the pass, then
    /// its convolution and delta rule again over the kept rows' inputs (one row after another, as the pass ran them: the states a row's step leaves); the keys and
    /// values past them are written over by the next chunk's rows before any row reads them. The sequence then holds start + keep tokens.
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        let Some((start, rows)) = self.pending else { return err("nothing to go back in: the last chunk was not a verify pass") };
        if keep == 0 || keep > rows {
            return err(format!("keep {keep} rows of the verify pass's {rows}: 1 to {rows}"));
        }
        self.pending = None;
        if keep < rows {
            let (p, s) = (&self.big, self.dev.stream);
            let v = self.verify.as_ref().ok_or_else(|| Error("no room for a verify pass".into()))?;
            let ba = p.d.width(Slot::Ba);
            // SAFETY: live buffers of the engine (the kept rows: `v.rows` of each, `keep` of them read); the stream orders the copies and the kernels.
            unsafe {
                for (b, o) in self.states.iter().zip(&v.snap) {
                    copy_d2d_async(b.ptr, o.ptr, b.bytes, s)?;
                }
                for (l, k) in v.keep.iter().enumerate() {
                    let Some(k) = k else { continue };
                    for op in &p.d.layers[l] {
                        match *op {
                            Op::GdnConv { w, state, cd, row } => self.k35.conv(
                                s,
                                k.ptr + (v.rows * ba * 2) as u64,
                                row as i32,
                                p.small[w].ptr,
                                self.states[state].ptr,
                                p.slot(Slot::Xc),
                                keep as i32,
                                cd as i32,
                            )?,
                            Op::GdnDelta { a_log, dt_bias, state, cd, nk, nv } => self.k35.delta(
                                s,
                                false,
                                p.slot(Slot::Xc),
                                cd as i32,
                                k.ptr,
                                ba as i32,
                                p.small[a_log].ptr,
                                p.small[dt_bias].ptr,
                                self.states[state].ptr,
                                p.slot(Slot::Core),
                                keep as i32,
                                nk as i32,
                                nv as i32,
                            )?,
                            _ => {}
                        }
                    }
                }
                // (Kimi delta attention: its convolution and delta rule again over the kept rows' inputs, one row after another, from the states before the pass)
                for (l, k) in v.kda.iter().enumerate() {
                    let Some(k) = k else { continue };
                    let Some((row, heads)) = kda_room(&p.d.layers[l]) else { continue };
                    for op in &p.d.layers[l] {
                        match *op {
                            Op::KdaConv { w, state, c, w32, .. } => {
                                self.kglm.conv(s, k.ptr, row as i32, p.small[w].ptr, w32, self.states[state].ptr, p.slot(Slot::Xc), keep as i32, c as i32)?
                            }
                            Op::KdaDelta { a_log, dt_bias, state, bound, .. } => self.kglm.delta(
                                s,
                                false,
                                p.slot(Slot::Xc),
                                k.ptr + (v.rows * row * 2) as u64,
                                p.small[dt_bias].ptr,
                                p.small[a_log].ptr,
                                k.ptr + (v.rows * (row + heads * 128) * 2) as u64,
                                self.states[state].ptr,
                                p.slot(Slot::Core),
                                keep as i32,
                                heads as i32,
                                bound,
                            )?,
                            _ => {}
                        }
                    }
                }
                // (the n-gram embedding: its convolution's last inputs those before the pass and the kept rows' (`qx_ple_conv`: oldest first), its last ids the
                // `order` - 1 before the pass and the kept rows' (`qx_ngram_hist`: each token's id, its compressed one where the form maps it, + 1, oldest first);
                // this stage's layers', another stage holds the others' states)
                for (l, ops) in p.d.layers.iter().enumerate().take(self.stage.layers.1).skip(self.stage.layers.0) {
                    for op in ops {
                        match *op {
                            Op::NgramAdd(x) => {
                                let (Some(cv), Some(Some(g))) = (x.conv, v.ngram.get(l)) else { continue };
                                let (w, taps) = (p.d.width(Slot::M), (cv.taps_n - 1) * cv.dilation);
                                let (st, old) = (self.states[cv.state].ptr, v.snap[cv.state].ptr);
                                for r in 0..taps {
                                    let q = keep + r;
                                    let src = if q < taps { old + (q * w * 2) as u64 } else { g.ptr + ((q - taps) * w * 2) as u64 };
                                    copy_d2d_async(st + (r * w * 2) as u64, src, w * 2, s)?;
                                }
                            }
                            Op::NgramRows(x) => {
                                self.dev.sync()?;
                                let k = x.order - 1;
                                let mut h = vec![0i32; k];
                                v.snap[x.hist].read(0, &mut h)?;
                                let mut kept = Vec::with_capacity(keep);
                                for &t in &v.tokens[..keep] {
                                    let mut id = [t as i32];
                                    if let Some(m) = x.map {
                                        p.small[m].read(t as usize * 4, &mut id)?;
                                    }
                                    kept.push(id[0] + 1);
                                }
                                let all: Vec<i32> = h.into_iter().chain(kept).collect();
                                self.states[x.hist].write(0, &all[all.len() - k..])?;
                            }
                            _ => {}
                        }
                    }
                }
                // (the compressors: their open windows back to before the pass (above), then the kept rows' products pooled again one after another, as the pass
                // pooled them (kernels/dsv4.cu v4_comp_pool, a row's place by its position): the windows the kept rows complete are pooled into a scratch, their
                // entries the pass wrote being the steps' already)
                let pooled: Vec<(&Op, &Buf)> = p.d.layers[self.stage.layers.0..self.stage.layers.1]
                    .iter()
                    .flatten()
                    .filter_map(|op| match *op {
                        Op::Compress { state, .. } => v.comp.get(state).and_then(Option::as_ref).map(|b| (op, b)),
                        _ => None,
                    })
                    .collect();
                if !pooled.is_empty() {
                    let v4 = self.v4.as_ref().ok_or_else(|| Error("a compressor in a model loaded without its buffers".into()))?;
                    self.dev.sync()?;
                    self.pos.write(0, &(start..start + keep).map(|x| x as i32).collect::<Vec<i32>>())?;
                    for (op, b) in pooled {
                        let Op::Compress { ape, d, ratio, overlap, state, .. } = *op else { continue };
                        launch!(v4.k.comp_pool, [(d as u32).div_ceil(128), 1, 1], [128, 1, 1], s; b.ptr, p.small[ape].ptr, self.states[state].ptr, self.states[state + 1].ptr, v4.pooled.ptr, self.pos.ptr, keep as i32, ratio as i32, d as i32, overlap as i32)?;
                    }
                }
            }
            self.dev.sync()?;
        }
        self.set_seq_n(self.seq, start + keep);
        Ok(())
    }

    /// The last chunk's (start, rows) where it was a verify pass `rewind` can go back in.
    pub fn verified(&self) -> Option<(usize, usize)> {
        self.pending
    }

    fn verify_room(&self) -> Result<Verify> {
        let z = verify_sizes(&self.big.d, self.stage.layers.0..self.stage.layers.1, self.checked);
        let made = |v: Vec<Option<usize>>| v.into_iter().map(|b| b.map(Buf::new).transpose()).collect::<Result<Vec<_>>>();
        let snap = Buf::zeroed_parts(&self.states.iter().map(|b| b.bytes).collect::<Vec<_>>())?;
        Ok(Verify { rows: self.checked, snap, keep: made(z.keep)?, kda: made(z.kda)?, ngram: made(z.ngram)?, comp: made(z.comp)?, tokens: Vec::new() })
    }

    /// The decode attention parts of a verify pass's rows.
    fn verify_part(&self) -> Result<Buf> {
        Buf::new(rows::StepRoom::parts(self.big.d.heads(), self.checked))
    }

    /// The bytes of `make_guess_room`'s room that the plan counts (`guess_room`).
    pub fn guess_room(&self) -> u64 {
        guess_room(&self.big.d)
    }

    /// The room in which a round of guesses is checked and gone back in, made once for the whole engine: each round of the scheduler's checks its guesses and goes back in the same call
    /// (`lookup_round`, `spec_round_head`), so no two sequences need it at a time. A session of a model split over machines goes back in a later call, with others' between: each has
    /// a room of its own, made at its first round (`verify_rows`). Made at the start and counted in the plan (`guess_room`), so a server's memory is what it was when it was ready.
    pub fn make_guess_room(&mut self) -> Result<()> {
        if unverifiable_op(&self.big.d).is_none() && !self.one_room {
            (self.verify, self.vpart) = (Some(self.verify_room()?), Some(self.verify_part()?));
            self.one_room = true;
        }
        Ok(())
    }

    /// Room for `k` more sequences beside the one in use (each its own keys and values for the context, its states, its graph captured on them; the
    /// activations and workspaces stay shared): `select` picks the one the next passes run on. A description every operation of which keeps a sequence's
    /// data in its rings and states (`rows::one_sequence_op`), with no draft model; after `set_head_rows`.
    pub fn add_seqs(&mut self, k: usize) -> Result<()> {
        if k > 0 {
            if self.draft.is_some() && self.follows.is_none() {
                return err(format!("more sequences than one on {}: not with a draft model", self.big.d.family));
            }
            if let Some(op) = rows::one_sequence_op(&self.big.d) {
                return err(format!(
                    "more sequences than one on {}: its operation {} keeps a sequence's data outside the rings and states each sequence holds",
                    self.big.d.family,
                    rows::op_name(op)
                ));
            }
        }
        for _ in 0..k {
            let states = Buf::zeroed_parts(&self.states.iter().map(|b| b.bytes).collect::<Vec<_>>())?;
            // (paged: every sequence's keys and values are in the pools, kc and vc; its own are its block tables)
            let (room, room_v) = if self.paged.is_some() { (4, 4) } else { (self.kc.bytes, self.vc.bytes) };
            self.seqs.push(Some(Seq {
                kc: Buf::zeroed(room)?,
                vc: Buf::zeroed(room_v)?,
                states,
                n: 0,
                pending: None,
                verify: None,
                graph: None,
                gmarks: Vec::new(),
            }));
            let (back, graph) = (self.seq, self.graph.is_some());
            if graph {
                // (its own graph: the one-row step captured on its buffers)
                self.select(self.seqs.len() - 1)?;
                self.capture_graph()?;
                self.select(back)?;
            }
        }
        Ok(())
    }

    /// The sequences this engine holds (1, and what `add_seqs` added) and the one the passes run on.
    pub fn seqs(&self) -> (usize, usize) {
        (self.seqs.len(), self.seq)
    }

    /// The states of the sequence in `slot`, after all its tokens, in its own buffers: copied there, on the stream, where they are in a place of the guessed rows'
    /// (src/dynamic/places.rs); written there where it holds rows beside them (src/dynamic/held_rows.rs).
    pub(super) fn states_home(&mut self, slot: usize) -> Result<()> {
        if self.held.on() {
            let own = self.states_in(slot, None)?;
            self.states_to(slot, self.seq_n(slot), &own)?;
            self.held.whole(slot);
        }
        match self.places.home(slot) {
            Some(p) => self.copy_home(slot, p),
            None => Ok(()),
        }
    }

    /// The states of the sequence in `slot` after its first `upto` tokens, written to the buffers at `to`, queued on the stream: a copy of its states, those run on over the rows it holds up to
    /// there (src/dynamic/held_rows.rs). Its states and its rows stay as they are, where `to` is not their own buffers.
    pub(super) fn states_to(&self, slot: usize, upto: usize, to: &[u64]) -> Result<()> {
        let (mut from, s) = (self.states_in(slot, self.places.at(slot))?, self.dev.stream);
        let words = self.held.up_to(slot, upto)?;
        if words.is_empty() {
            for ((&dst, &src), b) in to.iter().zip(&from).zip(&self.states).filter(|((d, f), _)| d != f) {
                // SAFETY: the sequence's state and a live buffer of its bytes; the stream orders the copy after the steps that wrote it.
                unsafe { copy_d2d_async(dst, src, b.bytes, s)? };
            }
            return Ok(());
        }
        let rings = self.held.rings_of(slot);
        for word in words {
            for op in std::iter::once(&self.big.d.first).chain(self.big.d.layers.iter().flatten()) {
                // SAFETY: the sequence's state and its ring of the rows the word names, `to` a live buffer of the state's bytes; the stream orders the launch after the steps that wrote them.
                unsafe {
                    match *op {
                        Op::GdnDelta { state: i, nk, nv, .. } => self.k35.delta_held_state(s, from[i], rings[i], word, to[i], nk as i32, nv as i32)?,
                        Op::MambaScan { state: i, nh, ng, .. } => self.kmamba.scan_held_state(s, from[i], rings[i], word, to[i], nh as i32, ng as i32)?,
                        ref op => {
                            if let Some((i, c, h)) = held_rows::inputs(op, self.big.d.hidden) {
                                self.k35.inputs_held_state(s, from[i], rings[i], word, to[i], c, h)?;
                            }
                        }
                    }
                }
            }
            // (the rows left go on from what this launch wrote)
            from = to.to_vec();
        }
        Ok(())
    }

    /// Place `p`'s states copied to the own buffers of the sequence in `slot`, queued on the stream: before the step that writes the place again.
    pub(super) fn copy_home(&self, slot: usize, p: usize) -> Result<()> {
        let (own, bufs) = (self.states_in(slot, None)?, &self.places.bufs[p]);
        for ((&dst, b), o) in own.iter().zip(bufs).zip(&self.states) {
            // SAFETY: two live buffers of the state's bytes (`Places::new`); the stream orders the copy after the steps that wrote them.
            unsafe { copy_d2d_async(dst, b.ptr, o.bytes, self.dev.stream)? };
        }
        Ok(())
    }

    /// Sequence `i`'s buffers, place and graph swapped in (nothing copied): the passes, `reset`, `rewind` and `verified` are its until another is selected.
    pub fn select(&mut self, i: usize) -> Result<()> {
        // (its states in its own buffers, which a pass of the selected sequence and its graph read)
        self.states_home(i)?;
        if i == self.seq {
            return Ok(());
        }
        let mut s = self.seqs.get_mut(i).and_then(Option::take).ok_or_else(|| Error(format!("sequence {i}: this engine holds {}", self.seqs.len())))?;
        self.dev.sync()?;
        if self.paged.is_none() {
            std::mem::swap(&mut self.kc, &mut s.kc);
            std::mem::swap(&mut self.vc, &mut s.vc);
        }
        std::mem::swap(&mut self.states, &mut s.states);
        std::mem::swap(&mut self.n, &mut s.n);
        std::mem::swap(&mut self.pending, &mut s.pending);
        if !self.one_room {
            std::mem::swap(&mut self.verify, &mut s.verify);
        }
        std::mem::swap(&mut self.graph, &mut s.graph);
        std::mem::swap(&mut self.gmarks, &mut s.gmarks);
        self.seqs[self.seq] = Some(s);
        self.seq = i;
        Ok(())
    }

    /// The token the last pass chose (the last stage's).
    pub fn sample(&mut self) -> Result<Sample> {
        self.read_sample()
    }

    /// The rows the head has room for (its logits, tokens and values): 1, or what `set_head_rows` made.
    pub fn head_room(&self) -> usize {
        self.big.tok.bytes / 4
    }

    /// Room for the head on the last `rows` rows of a chunk (a last stage that checks drafted tokens: a greedy token a row): the logits, tokens and values
    /// that many rows, the LM head's workspace for them, and the graph captured again on the new buffers. At most `rows::BLOCK_ROWS`, of
    /// which the head's product takes `fold::WIDE_ROWS` at a time (`lin_wide`): past those a product decodes its matrix first, and `build` makes no room to decode the head's. Before a session: the
    /// states are zeroed.
    pub fn set_head_rows(&mut self, rows: usize) -> Result<()> {
        if rows <= self.head_room() {
            return Ok(());
        }
        if self.seqs.len() > 1 {
            return err("set_head_rows before add_seqs (each sequence's graph is captured on the head's buffers)");
        }
        let most = self.chunk.min(rows::BLOCK_ROWS);
        if rows > most {
            return err(format!("the head on {rows} rows: at most {most} (the chunk's rows, and those of a step whose logits are read)"));
        }
        self.dev.sync()?;
        self.big.logits = LogitRows::new(self.big.d.vocab, rows)?;
        (self.big.tok, self.big.val) = (Buf::zeroed(4 * rows)?, Buf::zeroed(4 * rows)?);
        // (the rows the draws see, a part of the plan's work: made with the head's, not when a request first changes its row)
        let v = self.big.d.vocab;
        let g = self.procg.get_or_insert_with(|| crate::kern::ProcGpu::new(v));
        if g.can() {
            g.reserve(rows)?;
        }
        // (a step's rows that decode take their attention at once (`attn_lead`): the parts kernel's room and the library decode's workspace for that many)
        let heads = heads_beside(&self.big.d, self.draft.as_ref().map(|x| &x.p.d));
        let blocks = self.draft.as_ref().map_or(0, |x| block::pass_rows(&x.p.d, rows));
        self.part = Buf::zeroed(rows::StepRoom::parts(heads, rows.max(self.split_rows).max(blocks)))?;
        if let Some(ld) = &mut self.ldec {
            ld.grow(&self.lib, rows)?;
        }
        self.rgraphs.clear();
        self.pieces.clear();
        if let Some(lm) = self.big.mats[self.big.d.lm].packed_opt() {
            let mut need = 0;
            for m in 1..=rows as i64 {
                need = need.max(self.lib.linear_workspace(lm.pack.is_twelve(), lm.pack.rows, lm.pack.cols, m)?);
            }
            if need > self.ws.bytes {
                self.ws = Buf::zeroed(need)?;
            }
        }
        if self.graph.take().is_some() {
            self.capture_graph()?;
        }
        self.reset()
    }

    /// The last pass's head on its last `rows` rows (`stage_rows`' head): each row's greedy token and its logit, and where `whole` the rows' logits,
    /// row after row.
    pub fn head_out(&self, rows: usize, whole: bool) -> Result<HeadOut> {
        // (the step's work is queued: the host tier's copies it may make beside it, before the wait, #569)
        self.host_window()?;
        self.dev.sync()?;
        let (mut tok, mut val) = (vec![0i32; rows], vec![0f32; rows]);
        self.big.tok.read(0, &mut tok)?;
        self.big.val.read(0, &mut val)?;
        let mut w = Vec::new();
        if whole {
            w = vec![0f32; rows * self.big.d.vocab];
            self.big.logits.read(0, &mut w)?;
        }
        Ok((tok.iter().zip(&val).map(|(&t, &v)| (t as u32, v)).collect(), w))
    }

    /// The log-probability of the last pass's `logit` (its largest, as `Sample::logit`).
    pub fn logprob(&self, logit: f32) -> Result<f32> {
        // SAFETY: live buffers; the lse is read after the synchronize.
        unsafe { self.kern.logsumexp(self.dev.stream, self.big.logits.at(0, 1)?, self.big.d.vocab as i32, logit, self.lse.ptr)? };
        self.dev.sync()?;
        let mut l = [0f32; 1];
        self.lse.read(0, &mut l)?;
        Ok(logit - l[0])
    }

    /// The sequence in `slot` runs a request whose prompt is its first `n` tokens (None: not said, every token is the prompt's): what an attention whose
    /// window keeps the prompt masks a row's keys by (`attn::AttnOp::prompt_kept`), read when a pass is launched, so it is told before the pass of the first
    /// token past the prompt. The scheduler's step is told each time a sequence takes a slot (`ModelStep::prompt_len`). A sequence run outside the
    /// scheduler is not told: what `prefill` is given is its prompt, and its first `step`, the first token the model wrote, says so (`step_with`: the
    /// tokens the cache holds then); `reset` and a slot emptied forget it. Nothing else of the engine reads it: a model with no such attention computes
    /// what it did.
    pub fn prompt_is(&mut self, slot: usize, n: Option<usize>) {
        if slot >= self.prompts.len() {
            self.prompts.resize(slot + 1, usize::MAX);
        }
        self.prompts[slot] = n.unwrap_or(usize::MAX);
    }

    /// The prompt length of the sequence in `slot` as it was last told (`prompt_is`); `usize::MAX` where it was not: every token is the prompt's.
    pub(crate) fn prompt_of(&self, slot: usize) -> usize {
        self.prompts.get(slot).copied().unwrap_or(usize::MAX)
    }

    /// The model's matrices as its operations name them, in the order `calibrate::product` is told them by.
    pub(crate) fn mats(&self) -> &[Item] {
        &self.big.d.mats
    }

    /// The prompt after the tokens already in the cache, in chunks; the token that follows it.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Sample> {
        self.dev.make_current()?;
        if tokens.is_empty() {
            return err("an empty prompt");
        }
        if self.n + tokens.len() + 1 > self.ctx {
            return err(format!("{} tokens and {} more, where the cache holds {}", self.n, tokens.len(), self.ctx));
        }
        let (mut at, timed) = (0, prof::begin());
        while at < tokens.len() {
            let n = self.one.min(tokens.len() - at);
            self.hold_blocks(self.n + n)?;
            let pos: Vec<i32> = (0..n).map(|i| (self.n + i) as i32).collect();
            self.dev.sync()?;
            self.pos.write(0, &pos)?;
            self.pages_told(self.seq, self.n, &tokens[at..at + n])?;
            self.rope_write(&pos.iter().map(|&p| (self.seq, p as i64)).collect::<Vec<_>>())?;
            let last = at + n == tokens.len();
            let pp = self.pos.ptr;
            self.start.set(self.n);
            // SAFETY: live buffers of the engine, sized for a chunk.
            unsafe { self.embed_ahead(&tokens[at..at + n])? };
            self.stage_images(&[(self.seq, 0, self.n, n)])?;
            // SAFETY: as above.
            self.dec.set(0);
            self.ask_few(true);
            let r = unsafe { self.forward(&self.big, n, (pp, pp), last as usize).and_then(|_| self.draft_after_chunk(self.n, &tokens[at..at + n], last)) };
            self.ask_few(false);
            self.dec.set(usize::MAX);
            r?;
            self.n += n;
            at += n;
            self.prof_pass(0, n)?;
        }
        // (a pass outside the scheduler, which would take a lost step back: an error)
        self.kv12_check()?;
        let s = self.read_sample()?;
        // (its head row: the draw's candidates and queries made of it when asked, `Gen::reply`'s, a group's first GPU's)
        self.cands.fresh(1);
        self.end_expert_step()?;
        prof::end(timed, 0, tokens.len());
        Ok(s)
    }

    /// The selected sequence's blocks grown to hold its tokens before `upto`, where its keys and values are paged: a pass outside the scheduler (`reply`,
    /// `prefill`, `step`) wrote every token to block 0, which a table names until it grows, so a paged executor's replies were not the model's.
    fn hold_blocks(&mut self, upto: usize) -> Result<()> {
        // (the pass before this one is queued: what its growth promised of the 12-bit pools is in their counts when `kv12_room` waits for the stream and reads them)
        self.kv12_stepped();
        if self.paged.is_some() && !crate::sched::ModelStep::grow(self, self.seq as i32, upto)? {
            return err(format!("the paged cache has no block left for token {upto} of the sequence"));
        }
        // (a sequence run outside the scheduler's steps: what the host tier is owed of the blocks taken is copied before the pass that writes them, #569)
        self.host_out()
    }

    /// The layers whose matrices are in the computer's memory (src/dense_ram.rs), with the slot's bytes on the GPU and the layers' bytes there; None
    /// where every layer is on the GPU.
    pub fn dense_in_ram(&self) -> Option<(Vec<usize>, usize, usize)> {
        self.big.ram.as_ref().map(|r| (r.layers(), r.bytes().0, r.bytes().1))
    }

    /// The expert caches' stores the engine's layers have experts in (src/offload.rs `ExpertStore`), each once.
    pub fn stores(&self) -> Vec<std::rc::Rc<crate::offload::ExpertStore>> {
        let mut out: Vec<std::rc::Rc<crate::offload::ExpertStore>> = Vec::new();
        for s in self.big.moe.iter().filter_map(|b| b.store()) {
            if !out.iter().any(|o| std::rc::Rc::ptr_eq(o, &s)) {
                out.push(s);
            }
        }
        out
    }

    /// A step's end for the stores' statistics (`ExpertStore::end_step`; the step's results read): nothing where no layer has experts in a cache.
    pub(crate) fn end_expert_step(&self) -> Result<()> {
        self.stores().iter().try_for_each(|s| s.end_step().map(|_| ()))
    }

    /// The last step's statistics of the layers whose experts are in a cache, a store's layers after another's (`ExpertStore::last_step`): what a step returns beside its samples.
    pub fn expert_stats(&self) -> Vec<crate::offload::LayerStats> {
        self.stores().iter().flat_map(|s| s.last_step()).collect()
    }

    /// One token through the model (the graph where there is one); the token after it.
    pub fn step(&mut self, token: u32) -> Result<Sample> {
        self.dev.make_current()?;
        self.step_with(token, true)
    }

    /// `step`, its blocks grown first where `hold` (a pass outside the scheduler). A scheduler's step (`ModelStep::decode`) runs on the blocks its growth took
    /// (`ModelStep::grow`, which pauses the newest sequence where the pools are short): grown again here, its promises were given up and the 12-bit pools asked
    /// again, and a refusal ended the engine where the scheduler would have paused a sequence (Gemma 4's KV-sharing case on an A10, 2026-11-25).
    pub(super) fn step_with(&mut self, token: u32, hold: bool) -> Result<Sample> {
        if self.n + 1 > self.ctx {
            return err("the cache is full");
        }
        let timed = prof::begin();
        // (a sequence whose prompt's length nobody said, one run outside the scheduler: the tokens it holds are its prompt, and this one the first written)
        if self.prompt_of(self.seq) == usize::MAX {
            self.prompt_is(self.seq, Some(self.n));
        }
        if hold {
            self.hold_blocks(self.n + 1)?;
        }
        self.dev.sync()?;
        self.st.write(0, &[self.n as i32])?;
        self.pages_told(self.seq, self.n, &[token])?;
        self.rope_write(&[(self.seq, self.n as i64)])?;
        let st = self.st.ptr;
        // SAFETY: live buffers; the graph was captured on them.
        unsafe {
            self.embed(&[token])?;
            match self.one_graph() {
                Some(g) => {
                    self.replay(g)?;
                    self.one_replays.set(self.one_replays.get() + 1);
                    self.rplayed.set(None);
                    self.dcalls.set(self.gcalls);
                    self.gap_end()?;
                }
                None => self.forward(&self.big, 1, (st, st), 1)?,
            }
        }
        self.n += 1;
        let s = self.read_sample()?;
        self.cands.fresh(1);
        self.end_expert_step()?;
        self.prof_pass(1, 0)?;
        prof::end(timed, 1, 0);
        Ok(s)
    }

    /// Prompt lookup's drafting (src/draft.rs `PromptLookup`) turned on for the scheduler's sequence that decodes alone (`ModelStep::draft`), or off (None); where it
    /// cannot be, why (`lookup_refusal`), and it stays off.
    pub fn set_lookup(&mut self, on: Option<crate::draft::PromptLookup>) -> std::result::Result<(), String> {
        match on {
            Some(l) => self.set_drafter(Some(Box::new(crate::draft::Lookup::new(l)))),
            None => self.set_drafter(None),
        }
    }

    /// A drafter of the scheduler's sequence that decodes alone (src/draft.rs: prompt lookup, `DraftModel`) turned on, or none; where it cannot be, why
    /// (`lookup_refusal`), and none drafts.
    pub fn set_drafter(&mut self, on: Option<Box<dyn crate::draft::Drafter>>) -> std::result::Result<(), String> {
        self.lookup = None;
        let Some(d) = on else { return Ok(()) };
        if let Some(why) = self.lookup_refusal() {
            return Err(why);
        }
        self.make_guess_room().map_err(|e| format!("the GPU has no memory for the room in which a wrong guess is taken back ({})", e.msg))?;
        self.lookup = Some(d);
        Ok(())
    }

    /// How the start names the drafter (`by`: "by prompt lookup") and the most tokens it guesses a round, for the line that says which replies are guessed ahead (`Gen::drafting`).
    pub fn say_drafter(&mut self, by: String, k: usize) {
        self.drafter_said = Some((by, k));
    }

    /// The name of the drafter that drafts on this engine (`set_drafter`), where one does.
    pub fn drafter_name(&self) -> Option<&'static str> {
        self.lookup.as_ref().map(|d| d.name())
    }

    /// Whether prompt lookup drafts on this engine (`set_lookup`).
    pub fn looks_up(&self) -> bool {
        self.lookup.is_some()
    }

    /// The engine's own drafting rounds so far, the tokens they drafted, and those the model kept: prompt lookup's where it drafts.
    pub fn lookup_stats(&self) -> (u64, u64, u64) {
        (self.rounds_n[0], self.rounds_n[1], self.rounds_n[2])
    }

    /// A drafting round of the engine's own drafted `guessed` tokens, `kept` of them the model's.
    fn count_round(&mut self, guessed: usize, kept: usize) {
        for (c, v) in self.rounds_n.iter_mut().zip([1, guessed as u64, kept as u64]) {
            *c += v;
        }
    }

    /// Whether a sequence that decodes alone is drafted a round at a time (`ModelStep::draft`), where a drafter is set: its operations are checked in a verify pass and gone back in.
    pub fn drafts_alone(&self) -> bool {
        self.lookup.is_some() && unverifiable_op(&self.big.d).is_none()
    }

    /// Whether the drafter's drafts ride in the scheduler's steps, for as many replies as run at once (`sched::Row::drafts`); else one is drafted while it runs alone.
    /// Where a step's rows are one pass and every operation takes them (`rides`), of drafts looked up in the sequence's own tokens; a model with recurrent states where
    /// a guessed row is held beside them (`held`) or there are places for those after it (`places`).
    pub fn drafts_several(&self) -> bool {
        self.lookup.as_ref().is_some_and(|l| l.looks_up().is_some())
            && crate::sched::ModelStep::one_step(self)
            && rides(&self.big.d)
            && (self.states.is_empty() || self.guessed_most() > 0)
    }

    /// Which of this engine's replies are guessed ahead by the drafter it has, or its own draft head. Of a server's engine it is true once its pools are made (`serve_rows`): a model with recurrent states guesses
    /// beside others only where they left room for that (`guessed_most`), and one with experts too guesses nothing for a reply alone (`draft_rows`).
    pub fn drafted(&self) -> crate::draft::Drafted {
        // (a draft head that follows its sequences guesses in the steps, `follow.rs`; one that does not, for a reply alone)
        let headed = self.follows.is_some() && (self.states.is_empty() || self.guessed_most() > 0);
        let several = self.drafts_several() || headed;
        let alone = match self.draft.is_some() && self.follows.is_none() {
            true => true,
            false => self.drafts_alone() || several && crate::sched::ModelStep::draft_rows(self, 1, false) > 1,
        };
        crate::draft::Drafted::of(self.seqs.len(), alone, several, || match self.seqs.len() {
            // (in a step beside experts a reply alone is not: `rows_with_guesses`)
            0 | 1 if self.has_experts() && rides(&self.big.d) => "beside experts a reply alone is not guessed ahead for".into(),
            // (its states after each guess had no room beside the one whole context: `sizing::with_notes`)
            0 | 1 if rides(&self.big.d) => "the GPU has no room left for the model's states after a guess (a shorter --context leaves it)".into(),
            0 | 1 => "this model cannot take a wrong guess back".into(),
            // (the places are an eighth of the pools at most, `places::count`, which a plan of a longer context or of more users makes larger)
            _ => "the conversations' memory is too small for guesses beside them (a longer --context or more --users makes it larger)".into(),
        })
    }

    /// Why this engine's sequences are not drafted by prompt lookup, in words; None where they can be: the drafted tokens are checked in a verify pass
    /// (`verify_rows`: each row as a step runs it) and the rows past the kept ones gone back in (`rewind`), which a model whose operations are not run so, or not
    /// gone back in, cannot take (`unverifiable_op`); nor experts not all on the GPU (the expert cache's rows are not each a step's), the 12-bit KV pages, a
    /// model in stages, exact replies; a model with a draft model or head drafts with that.
    pub fn lookup_refusal(&self) -> Option<String> {
        let fam = &self.big.d.family;
        if self.draft.is_some() {
            return Some(format!("{fam} drafts with its draft model"));
        }
        if !self.stage.first || !self.stage.last {
            return Some(format!("{fam} in stages is not drafted"));
        }
        if self.big.d.blocks.is_some() {
            return Some(format!("{fam} is not drafted: a text diffusion model writes a block of tokens at a time"));
        }
        if let Some(op) = unverifiable_op(&self.big.d).filter(|_| !rides(&self.big.d)) {
            return Some(format!(
                "{fam} is not drafted: its operation {} is not checked row after row in one pass, or not gone back in when a draft is not kept",
                rows::op_name(op)
            ));
        }
        if self.big.moe.iter().any(|b| b.resident().is_none()) {
            return Some(format!("{fam} is not drafted: its experts are not all held on the GPU"));
        }
        if self.holds_12bit_pages() {
            return Some(format!("{fam} is not drafted with the 12-bit KV pages"));
        }
        if rows::exact() {
            return Some("exact replies are not drafted".into());
        }
        None
    }

    /// A round of prompt lookup on the selected sequence (`ModelStep::draft`): the tokens that followed the last match of `ctx`'s end (src/draft.rs) checked after
    /// `last` in one verify pass (`verify_rows`), kept as `accept` keeps them, and the rows past them gone back in (`rewind`). None where nothing is drafted
    /// (no match, no room for a pass's blocks or rows): the step is then a plain one. The tokens as steps one at a time would give them; the cache then holds
    /// `last` and the kept drafts.
    pub(super) fn lookup_round(&mut self, slot: usize, last: u32, ctx: &[u32], sampler: Option<&mut crate::sampler::Sampler>) -> Result<Option<Vec<u32>>> {
        let Some(mut lk) = self.lookup.take() else { return Ok(None) };
        let pos = self.n;
        let k = VERIFY_ROWS.min(self.head_room()).min(self.ctx.saturating_sub(pos + 1)).saturating_sub(1);
        let drafts = lk.propose(ctx, k);
        self.lookup = Some(lk);
        // (a draft model's passes are on its own engine: this one's current again)
        self.dev.make_current()?;
        let drafts = drafts?;
        if drafts.is_empty() {
            return Ok(None);
        }
        let mut seq = Vec::with_capacity(drafts.len() + 1);
        seq.push(last);
        seq.extend(drafts);
        let n = seq.len();
        // (the blocks the pass writes: where the pools have none, a plain step)
        if !crate::sched::ModelStep::grow(self, slot as i32, pos + n)? {
            return Ok(None);
        }
        self.host_out()?;
        let mut io = Vec::new();
        #[cfg(feature = "dev")]
        DRAFTED_ALONE.fetch_or(1 << slot.min(63), std::sync::atomic::Ordering::Relaxed);
        self.verify_rows(&seq, pos, &mut io, n)?;
        let mut big = vec![0i32; n];
        self.big.tok.read(0, &mut big)?;
        let big: Vec<u32> = big.into_iter().map(|t| t as u32).collect();
        let (out, kept) = accept(&seq, &big, &mut crate::sched::Step(self), sampler)?;
        self.rewind(kept + 1)?;
        self.count_round(n - 1, kept);
        Ok(Some(out))
    }

    /// One round of drafting: from `last` (the token after the cache's, not in it yet) the draft model proposes k tokens, then the big model reads `last` and
    /// them in one pass and keeps the drafts up to its first disagreement and its own token there (greedy), or checks each by `sampler`. The tokens returned
    /// (1 to k + 1) are what steps would give one by one; the cache then holds `last` and the kept drafts.
    pub fn spec_round(&mut self, last: u32, sampler: Option<&mut crate::sampler::Sampler>) -> Result<Vec<u32>> {
        let Some(dr) = self.draft.take() else { return err("no draft model") };
        let r = if dr.head.is_some() { self.spec_round_head(&dr, last, sampler) } else { self.spec_round_with(&dr, last, sampler) };
        self.draft = Some(dr);
        r
    }

    /// What the draft model proposes after `last` in a round of its own, and nothing more of the round; of each guess the lead of its logit over the next largest; and the state the first one goes on
    /// from.
    #[cfg(feature = "dev")]
    pub(crate) fn round_guesses(&mut self, last: u32) -> Result<(Vec<u32>, Vec<f32>, Vec<u16>)> {
        let Some(dr) = self.draft.take() else { return err("no draft model") };
        // (each guess goes on from the state the one before left: the model's is put back for the round itself)
        let (state, w) = (dr.p.slot(Slot::Hid), dr.p.d.width(Slot::Hid) * 2);
        let r = Buf::new(w).and_then(|kept| {
            // SAFETY: both hold a state's bytes, and the last copy ends before `kept` goes.
            unsafe { copy_d2d_async(kept.ptr, state, w, self.dev.stream)? };
            let mut from = vec![0u16; w / 2];
            self.dev.sync()?;
            unsafe { copy_d2h_async(from.as_mut_ptr() as *mut _, state, w, self.dev.stream)? };
            self.dev.sync()?;
            let mut leads = Vec::new();
            let seq = self.round_drafts(&dr, last, &mut |p| {
                let mut row = vec![0.0; p.d.vocab];
                p.logits.read(0, &mut row)?;
                let (a, b) = row.iter().fold((f32::MIN, f32::MIN), |(a, b), &x| if x > a { (x, a) } else { (a, b.max(x)) });
                leads.push(a - b);
                Ok(())
            })?;
            unsafe { copy_d2d_async(state, kept.ptr, w, self.dev.stream)? };
            self.dev.sync()?;
            Ok((seq[1..].to_vec(), leads, from))
        });
        self.draft = Some(dr);
        r
    }

    /// `round_guesses`' guesses for the sequence in `slot`, one of several that this engine runs, whose cache holds `n` tokens: from `state`, over the keys and values its passes left.
    #[cfg(feature = "dev")]
    pub(crate) fn round_guesses_in(&mut self, slot: usize, n: usize, state: &[u16], last: u32) -> Result<Vec<u32>> {
        self.select(slot)?;
        self.set_seq_n(slot, n);
        let Some(dr) = self.draft.as_ref() else { return err("no draft model") };
        self.dev.sync()?;
        // SAFETY: a state of the draft model's own width into its slot's first row, on a stream with nothing left to run, and waited for.
        unsafe { copy_h2d_async(dr.p.slot(Slot::Hid), state.as_ptr() as *const _, state.len() * 2, self.dev.stream)? };
        self.dev.sync()?;
        Ok(self.round_guesses(last)?.0)
    }

    /// A round of the draft model whose guesses after `last` are `given`: the tokens it keeps, and the model's own behind them.
    #[cfg(feature = "dev")]
    pub(crate) fn round_given(&mut self, last: u32, given: &[u32]) -> Result<Vec<u32>> {
        let Some(dr) = self.draft.take() else { return err("no draft model") };
        let seq: Vec<u32> = std::iter::once(last).chain(given.iter().copied()).collect();
        let r = if given.len() > dr.k { err(format!("{} guesses, where a round has {}", given.len(), dr.k)) } else { self.round_checked(&dr, &seq, None) };
        self.draft = Some(dr);
        r
    }

    fn spec_round_with(&mut self, dr: &Draft, last: u32, sampler: Option<&mut crate::sampler::Sampler>) -> Result<Vec<u32>> {
        self.tell_round(sampler.as_deref(), self.n + 1, dr.k);
        let seq = self.round_drafts(dr, last, &mut |_| Ok(()));
        self.tell_round(None, 0, 0);
        self.round_checked(dr, &seq?, sampler)
    }

    /// The model's pass of a round over `seq`, the last token and the guesses after it: those it keeps and its own token behind them. The draft model goes on from the state after the last one kept.
    fn round_checked(&mut self, dr: &Draft, seq: &[u32], mut sampler: Option<&mut crate::sampler::Sampler>) -> Result<Vec<u32>> {
        let n0 = self.n;
        let n = seq.len();
        let pos: Vec<i32> = (0..n).map(|i| (n0 + i) as i32).collect();
        self.pos.write(0, &pos)?;
        self.pages_told(self.seq, n0, seq)?;
        self.rope_write(&pos.iter().map(|&p| (self.seq, p as i64)).collect::<Vec<_>>())?;
        let pp = self.pos.ptr;
        // SAFETY: live buffers sized for k + 1 rows; the tokens are read after the synchronize.
        unsafe {
            self.embed(seq)?;
            self.forward(&self.big, n, (pp, pp), n)?;
            copy_d2h_async(self.host.ptr, self.big.tok.ptr, 4 * n, self.dev.stream)?;
        }
        self.dev.sync()?;
        // SAFETY: the pinned buffer holds n ints, just written.
        let big: Vec<u32> = unsafe { std::slice::from_raw_parts(self.host.ptr as *const i32, n) }.iter().map(|&t| t as u32).collect();
        // (the pass's n head rows: each draft's check made of its row on the GPU)
        self.cands.fresh(n);
        let (out, kept) = match self.round_tokens(seq, sampler.as_deref_mut())? {
            Some(made) => made,
            None => accept(seq, &big, &mut crate::sched::Step(self), sampler)?,
        };
        // SAFETY: h holds the n rows' final hidden states.
        unsafe { self.kern.copy_row(self.dev.stream, self.big.slot(Slot::H), kept as i32, self.big.d.hidden as i32, dr.p.slot(Slot::Hid))? };
        self.n = n0 + kept + 1;
        self.count_round(n - 1, kept);
        // (GLYD_PROF=1: a drafting round as a pass of its rows, the draft model's passes in it)
        self.prof_pass(n, 0)?;
        Ok(out)
    }

    /// `last` and the tokens the draft model `dr` proposes after it, as many as a round has: a pass of one row each, all at the place of `last` and over the keys before it. `made`: called after each pass.
    fn round_drafts(&mut self, dr: &Draft, last: u32, made: &mut dyn FnMut(&Part) -> Result<()>) -> Result<Vec<u32>> {
        let n0 = self.n;
        let k = dr.k.min(self.ctx.saturating_sub(n0 + 1));
        if n0 == 0 {
            return err("spec_round before a prompt");
        }
        let mut seq = vec![last];
        self.dev.sync()?;
        dr.pos.write(0, &[n0 as i32, n0 as i32 - 1])?;
        for _ in 0..k {
            let t = *seq.last().expect("a token");
            // SAFETY: live buffers of the engine and the draft model; the token is read back after the synchronize.
            unsafe {
                self.embed(&[t])?;
                self.forward(&dr.p, 1, (dr.pos.ptr, dr.pos.ptr + 4), 1)?;
                self.draw_guesses(dr, &[drawn::Guess { slot: self.seq, token: n0 + seq.len(), row: 0, nth: Some(seq.len() - 1), many: 1 }], 0)?;
                copy_d2h_async(self.host.ptr, dr.p.tok.ptr, 4, self.dev.stream)?;
            }
            self.dev.sync()?;
            // SAFETY: the pinned bytes were just written.
            seq.push(unsafe { *(self.host.ptr as *const i32) } as u32);
            made(&dr.p)?;
        }
        Ok(seq)
    }
}

/// A drafted round's tokens from the model's check of `seq` (the last token, then the drafts), and how many drafts were kept. Greedy (no `sampler`): the drafts up to the model's first
/// disagreement (its own token a row: `big`) and its token there. With `sampler`: each row of the pass's head rows (`rows`) is drawn from as the row of a plain step is (`sched::draw_row_again`: of the row
/// as the draw sees it after the tokens before), and a draft is kept where it is the token drawn. So a request's seed gives the tokens it gives with no drafts, whether it runs alone or beside others.
///
/// A draft that is one fixed token (one that followed before: prompt lookup's) is kept with the probability the draw gives it. A drafter's own for a reply that draws are draws too, each from its row with
/// the number this draw takes (`sampler::GuessDraws`), so that more of them are the token drawn here; what is drawn is the same with them and without. (Those of a reply that no seed was named for are
/// checked by what they were drawn from, on the GPU: `Dyn::round_tokens`.)
pub(crate) fn accept(seq: &[u32], big: &[u32], rows: &mut dyn crate::sched::Rows, sampler: Option<&mut crate::sampler::Sampler>) -> Result<(Vec<u32>, usize)> {
    let drafts = &seq[1..];
    let Some(sm) = sampler else {
        let kept = drafts.iter().zip(big).take_while(|(d, t)| d == t).count();
        return Ok((big[..=kept].to_vec(), kept));
    };
    let mut out = Vec::with_capacity(seq.len());
    loop {
        let i = out.len();
        let t = crate::sched::draw_row_again(rows, i, sm)?.0;
        out.push(t);
        if drafts.get(i) != Some(&t) {
            return Ok((out, i));
        }
    }
}

impl crate::conv::Gen for Dyn {
    fn capacity(&self) -> usize {
        self.ctx
    }

    fn as_step(&mut self, users: usize) -> Result<Option<(usize, &mut dyn crate::sched::ModelStep)>> {
        let Some(k) = self.serve_rows(users)? else { return Ok(None) };
        // (exact replies: the kernels held to it on this GPU and this model before a request is taken, once: `exact_self_check`)
        if rows::exact() && !self.exact_checked {
            self.exact_self_check(k)?;
            self.exact_checked = true;
        }
        Ok(Some((k, self as &mut dyn crate::sched::ModelStep)))
    }

    fn drafting(&self) -> Option<String> {
        self.drafter_said.as_ref().filter(|_| self.lookup.is_some() || self.draft.is_some()).map(|(by, k)| self.drafted().line(by, *k))
    }

    fn share_memory(&mut self, part: f64) {
        self.share = part.clamp(0.0, 1.0);
    }

    fn adapt(&mut self, dir: &Path, m: &ModelConfig, set: &[crate::lora::Adapter], pool: crate::lora::Pool) -> Result<()> {
        Dyn::adapt(self, dir, m, set, pool)
    }

    fn take_plan(&mut self, users: usize, kv: u64) {
        Dyn::take_plan(self, users, kv);
    }

    fn look(&mut self, img: &crate::vision::Image) -> Result<()> {
        Dyn::look(self, img)
    }

    fn see(&mut self, images: Vec<std::sync::Arc<crate::vision::Image>>) -> Result<()> {
        match self.vis.as_mut() {
            Some(v) => {
                v.next = images;
                Ok(())
            }
            None if images.is_empty() => Ok(()),
            None => err("this model reads no images (its description has no vision tower)"),
        }
    }

    /// The weights (a draft model's too), the rings of keys and values for the whole context (where they are in 12-bit pages, the pages with their pools and buffers: `Lossless::bytes`),
    /// and the states; all made in `build` and kept as they are while it runs. `kv_type` is the format the loader took for the keys and values (`plan::kv_format_of`).
    fn held(&self) -> Option<crate::dev::Held> {
        let state_type = if self.states.is_empty() { "none" } else { state_type(&self.big.d) };
        // (every sequence's: they are alike, `add_seqs`)
        let k = self.seqs.len() as u64;
        Some(crate::dev::Held {
            weights: self.bytes as u64,
            kv: if self.paged.is_some() {
                (self.kc.bytes + self.vc.bytes + self.lossless.as_ref().map_or(0, |lx| lx.bytes)) as u64
            } else {
                k * (self.kc.bytes + self.vc.bytes) as u64
            },
            // (and the rows they hold beside their states, src/dynamic/held_rows.rs)
            state: k * self.states.iter().map(|b| b.bytes as u64).sum::<u64>() + self.held.room() as u64,
            kv_type: crate::plan::kv_format_of(self.holds_12bit_pages()),
            state_type,
        })
    }

    fn reply(&mut self, prompt: &[u32], o: &crate::sched::Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, crate::sched::Finish)> {
        use crate::sched::Finish;
        if prompt.is_empty() || prompt.len() + 1 > self.ctx {
            return err(format!("{} prompt tokens, where the context holds {}", prompt.len(), self.ctx));
        }
        // (exact replies: a model they are not held for is refused in words, and the way they are held taken, as `serve_rows` does)
        self.take_exact_way()?;
        self.reset()?;
        // (the prompt's images, where `see` gave them for this reply: none for a reply it did not)
        if let Some(v) = self.vis.as_mut() {
            let images = std::mem::take(&mut v.next);
            v.set(self.seq, prompt, &images)?;
        }
        if self.blocks_of().is_some() {
            let slot = self.seq as i32;
            return crate::denoise::reply(self, slot, prompt, o, each);
        }
        let greedy = o.params.greedy();
        let mut sampler = crate::sampler::Sampler::new(o.params.clone(), prompt);
        // (a drawn token: from what the GPU makes of the pass's head row, the request's changes put on it first: `sched::draw_row`)
        let draw = |e: &mut Dyn, sampler: &mut crate::sampler::Sampler| crate::sched::draw_row(&mut crate::sched::Step(e), 0, sampler).map(|x| x.0);
        self.row_procs = vec![sampler.proc()];
        let mut s = self.prefill(prompt)?;
        let mut out = Vec::new();
        let eos = self.big.d.eos.clone();
        if self.drafting() && takes_rounds(&self.big.d) {
            // drafted: the big model's tokens a round at a time (the last of a round is not in the cache yet: the next round starts from it)
            let first = if greedy { s.token } else { draw(self, &mut sampler)? };
            let mut pending = std::collections::VecDeque::from([first]);
            while let Some(tok) = pending.pop_front() {
                if !o.ignore_eos && (eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok)) {
                    return Ok((out, Finish::Stop));
                }
                out.push(tok);
                if !each(tok) {
                    return Ok((out, Finish::Stopped));
                }
                if out.len() >= o.max_new || self.n + 1 > self.ctx {
                    return Ok((out, Finish::Length));
                }
                if pending.is_empty() {
                    pending.extend(self.spec_round(tok, if greedy { None } else { Some(&mut sampler) })?);
                }
            }
        }
        loop {
            let tok = if greedy { s.token } else { draw(self, &mut sampler)? };
            if !o.ignore_eos && (eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok)) {
                return Ok((out, Finish::Stop));
            }
            out.push(tok);
            if !each(tok) {
                return Ok((out, Finish::Stopped));
            }
            if out.len() >= o.max_new || self.n + 1 > self.ctx {
                return Ok((out, Finish::Length));
            }
            self.row_procs = vec![sampler.proc()];
            s = self.step(tok)?;
        }
    }
}

/// `prodcheck [--rows 163840] [--cols 7168] [--m 1]` (development): a random bf16 matrix of that shape packed as a model's are (the layout's), its product with `m`
/// random rows on the GPU against the CPU's at the first rows, the middle and the last (Kimi-K3's head: 163840 x 7168, past 2^30 values).
#[cfg(feature = "dev")]
pub fn prodcheck(a: &crate::args::Args) -> Result<()> {
    let (rows, cols, m) = (a.num("rows", 163840usize)?, a.num("cols", 7168usize)?, a.num("m", 1usize)?);
    let layout = a.layout()?.unwrap_or(Layout::Tiered);
    let dev = Dev::new(0)?;
    let lib = Lib::find()?;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let bf = |v: f32| (v.to_bits() >> 16) as u16;
    // (values about 0.02, as a head's)
    // (--from DIR --name T: a checkpoint's matrix T instead)
    let (w, rows, cols) = match (a.flag("from"), a.flag("name")) {
        (Some(d), Some(t)) => {
            let ck = Checkpoint::open(Path::new(d)).map_err(|e| Error(e.to_string()))?;
            let sh = ck.get(t).map(|(_, x)| x.shape.clone()).ok_or_else(|| Error(format!("no tensor {t}")))?;
            let (rows, cols) = (sh[0] as usize, sh.get(1).copied().unwrap_or(1) as usize);
            (crate::weights::item_words(&ck, &crate::weights::Item { members: vec![t.to_string()], rows, cols })?, rows, cols)
        }
        _ => ((0..rows * cols).map(|_| bf(((rnd() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.04)).collect(), rows, cols),
    };
    let x: Vec<u16> = (0..m * cols).map(|_| bf(((rnd() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0)).collect();
    let pk = crate::weights::upload_packed(crate::weights::pack_words(&w, rows, cols, layout, "prodcheck")?)?;
    let (xb, yb) = (Buf::new(m * cols * 2)?, Buf::zeroed(m * rows * 2)?);
    xb.write(0, &x)?;
    let need = lib.linear_workspace(pk.pack.is_twelve(), pk.pack.rows, pk.pack.cols, m as i64)?;
    let (ws, done) = (Buf::zeroed(need.max(16))?, Buf::zeroed(4 << 18)?);
    // SAFETY: live buffers of the sizes the product reads and writes.
    unsafe { lib.linear(&pk.pack, xb.ptr, m as i64, yb.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream)? };
    dev.sync()?;
    let mut y = vec![0u16; m * rows];
    yb.read(0, &mut y)?;
    let f = |h: u16| f32::from_bits((h as u32) << 16);
    let (mut worst, mut bad) = (0f32, 0usize);
    let picks: Vec<usize> = (0..4).chain(rows / 2..rows / 2 + 4).chain(rows - 4..rows).chain((1..=8).map(|k| rows * k / 9)).collect();
    for i in 0..m {
        for &r in &picks {
            let want: f64 = (0..cols).map(|c| f(w[r * cols + c]) as f64 * f(x[i * cols + c]) as f64).sum();
            let got = f(y[i * rows + r]);
            bad += !got.is_finite() as usize;
            worst = worst.max((got as f64 - want).abs() as f32 / (want.abs() as f32).max(0.05));
        }
    }
    let nonfinite = y.iter().filter(|&&h| !f(h).is_finite()).count();
    println!("{rows} x {cols} ({:.2} GB, layout {layout:?}) at {m} rows: {nonfinite} of {} outputs not finite; at {} rows checked {bad} not finite, the largest relative difference {worst:.4}", (rows * cols * 2) as f64 / 1e9, y.len(), picks.len());
    Ok(())
}

/// `prodbench MODEL [--layers 12] [--reps 20]` (development, GLY-327): a packed model's products at one row (as a decode step runs them), timed on its own
/// matrices: the first `layers` layers' (a glyd-v7 directory's packs as saved, penguin included), each kind of matrix in turn over those layers back to back,
/// so the L2 holds none of them; GB/s against the card's copy rate. Gemma 4's description names the matrices.
#[cfg(feature = "dev")]
pub fn prodbench(a: &crate::args::Args) -> Result<()> {
    use crate::dev::Timer;
    let dir = Path::new(a.need(1, "MODEL")?);
    let c = crate::gemma4::ConfigG4::load(dir)?;
    let d = gemma4::lowered(dir, &c)?;
    let (layers, reps) = (a.num("layers", 12usize)?.min(d.layers.len()), a.num("reps", 20usize)?);
    let dev = Dev::new(0)?;
    let lib = Lib::find()?;
    let skinny = crate::skinny::SkinnyKern::load(&dev)?;
    let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
    let v7 = crate::weights::v7_manifest(dir)?.ok_or_else(|| Error(format!("{}: not a glyd-v7 directory", dir.display())))?;
    let read = |k: usize| -> Result<PackBuf> {
        let it = &d.mats[k];
        let key = it.members[0].trim_end_matches(".weight");
        let pk = match &v7 {
            (Layout::Tiered, m) => crate::weights::read_lossless(&ck, m, key, it.rows, it.cols)?,
            (l, m) => crate::weights::read_v7(&ck, m, *l, &[(key, it.rows)], it.cols)?,
        };
        crate::weights::upload_packed(pk)
    };
    let gbs = crate::report::bandwidth(&dev, 2, 20)?;
    println!("{}: copy {gbs:.1} GB/s; {} layout {:?}, the first {layers} layers' matrices, one row", dev.name, c.layers, v7.0);
    let t = Timer::new()?;
    for (kind, name) in [(0usize, "q/k/v"), (1, "o"), (2, "gate_up"), (3, "down")] {
        let mats: Vec<PackBuf> = (0..layers).map(|l| read(4 * l + kind)).collect::<Result<_>>()?;
        let bytes: usize = mats.iter().map(|m| m.bytes).sum();
        let (rows, cols) = (mats.iter().map(|m| m.pack.rows).max().unwrap_or(0) as usize, mats.iter().map(|m| m.pack.cols).max().unwrap_or(0) as usize);
        let x = Buf::zeroed(cols * 2)?;
        let y = Buf::zeroed(rows * 2)?;
        let need = mats
            .iter()
            .map(|m| lib.linear_workspace(m.pack.is_twelve(), m.pack.rows, m.pack.cols, 1))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(16);
        let (ws, done) = (Buf::zeroed(need.max(16))?, Buf::zeroed(4 << 18)?);
        let run = |m: &PackBuf| -> Result<()> {
            // SAFETY: live buffers of the sizes the product reads and writes.
            unsafe {
                if skinny.whole_takes(&m.pack, m.pack.rows as usize) {
                    skinny.whole(dev.stream, &m.pack, None, x.ptr, (y.ptr, false), 1)
                } else if skinny.first_rows_take(&m.pack, m.pack.rows as usize) {
                    skinny.first(dev.stream, &m.pack, x.ptr, (y.ptr, false), 1)
                } else if skinny.chosen(&m.pack, m.pack.rows as usize, d.few_rows_as_before && !skinny.hopper()) {
                    skinny.gemv(dev.stream, &m.pack, x.ptr, y.ptr, 1)
                } else {
                    lib.linear(&m.pack, x.ptr, 1, y.ptr, ws.ptr, ws.bytes, done.ptr, dev.stream)
                }
            }
        };
        for m in &mats {
            run(m)?;
        }
        dev.sync()?;
        t.start(dev.stream)?;
        for _ in 0..reps {
            for m in &mats {
                run(m)?;
            }
        }
        let us = t.stop(dev.stream)? as f64 * 1e3 / (reps * layers) as f64;
        let rate = bytes as f64 / layers as f64 / us / 1e3;
        println!(
            "{name:>8} {rows:>6} x {cols:<6} {:.1} MB  {us:7.1} us  {rate:6.1} GB/s  {:5.1}% of the copy rate",
            bytes as f64 / layers as f64 / 1e6,
            100.0 * rate / gbs
        );
    }
    Ok(())
}

/// Whether a pass gives every row the bits it has alone: where replies are exact, and in a pass that asks for it whatever that setting (`Dyn::exact_pass`: an embedding's).
pub(crate) fn even_sums(exact: bool, exact_pass: bool) -> bool {
    exact || exact_pass
}

/// Whether a pass's experts may take products whose bits turn on how many rows it has: not where every row is to have the bits it has alone (`even`), and where every reply is to be the reply alone with a
/// prompt a pass (not `together`: GLYD_ENGINE_BATCH_PREFILL=0) not for rows that decode (`dec` of them lead the pass), whose company is another each time. A prompt's pass is then the same one beside others as alone.
fn experts_beside(even: bool, together: bool, dec: usize) -> bool {
    !even && (together || dec == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Kimi delta attention's small tensors as the executor's loader holds them, on the random Kimi-K3's description: A_log and dt_bias read in fp32,
    /// the convolutions and the gated norm in the type their operations' flags say, each at least as long as its operation reads (a head, a channel, a
    /// convolution's taps a channel, a head's channels); the forget gate's second product, multiplied by where the first leaves its input, is one of the
    /// stage's matrices; and the three convolutions are read as one, each as saved, refused where they are not alike.
    #[cfg(feature = "dev")]
    #[test]
    fn the_kimi_delta_attentions_small_tensors_are_read_as_its_operations_say() {
        use crate::runtime::describe::Source;
        let dir = std::env::temp_dir().join(format!("glyd-kda-small-{}", std::process::id()));
        crate::kimi_ref::random(&dir, 1, true, 8).unwrap();
        let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let w32 = kimi::dtypes(&ck, &c).unwrap();
        let st = Stage::whole(c.layers);
        let d = kimi::describe(&c, &st, &w32, false).unwrap();
        let (nh, kd, taps) = (c.kda.heads, c.kda.dim, c.kda.conv_kernel);
        let (f32s, typed, least) = (read_f32(&d), read_typed(&d), read_at_least(&d));
        let mut seen = 0;
        for ops in &d.layers {
            for op in ops {
                match *op {
                    Op::KdaDelta { a_log, dt_bias, .. } => {
                        assert!(f32s.contains(&a_log) && f32s.contains(&dt_bias));
                        assert!(least.contains(&(a_log, nh)) && least.contains(&(dt_bias, nh * kd)), "{least:?}");
                        seen += 1;
                    }
                    Op::KdaConv { w, w32, .. } => assert!(typed.contains(&(w, w32)) && least.contains(&(w, 3 * nh * kd * taps)), "{least:?}"),
                    Op::KdaOut { w, w32, .. } => assert!(typed.contains(&(w, w32)) && least.contains(&(w, kd)), "{least:?}"),
                    Op::LinearAt { w, .. } => assert!(op.mats() == [w] && d.wanted(&st)[w]),
                    _ => {}
                }
            }
        }
        assert!(seen > 0 && typed.iter().all(|x| x.1), "the random model's delta layers, their convolutions and gated norms fp32");
        assert_eq!((small_width(&d, typed[0].0, "F32"), small_width(&d, f32s[0], "BF16")), (4, 4));
        // (a delta layer's three convolutions, by the description's role: one small tensor, each as saved)
        let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
        let role = |r: &str| kinds.blocks.iter().find_map(|b| b.iter().find(|x| x.0 == r).map(|x| x.1.clone()));
        let (Some(Source::Rows(conv)), Some(Source::Tensor(a_log))) = (role("conv"), role("a_log")) else { panic!("no delta layer's convolutions") };
        let (dtype, bytes) = small_saved(&ck, &conv.join("|"), true).unwrap();
        assert_eq!((dtype.as_str(), bytes.len()), ("F32", 3 * nh * kd * taps * 4));
        let own: Vec<u8> = conv.iter().flat_map(|n| ck.read(n).unwrap()).collect();
        assert_eq!(bytes, own);
        assert!(small_saved(&ck, &format!("{}|{a_log}", conv[0]), true).unwrap_err().msg.contains("read as one"));
        assert_eq!(small_saved(&ck, &a_log, false).unwrap().1.len(), ck.read(&a_log).unwrap().len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Where every reply is to be the reply alone, a row that decodes has its experts by the products it has alone; a prompt in a pass of its own may have those of many rows.
    #[test]
    fn a_rows_experts_do_not_turn_on_its_company_where_replies_may_not() {
        for dec in [0, 1, 16, usize::MAX] {
            assert!(experts_beside(false, true, dec), "{dec}: prompts together");
            assert_eq!(experts_beside(false, false, dec), dec == 0, "{dec}: a prompt a pass");
            assert!(!experts_beside(true, true, dec) && !experts_beside(true, false, dec), "{dec}: every row the bits it has alone");
        }
    }

    /// A residual gate's factors as the loader makes them: fp32 (four bytes a value), transformers' (`runtime::reference::residual_gate`), from a gate stored
    /// bf16 or fp32 (transformers keeps the module fp32); a centered norm's factors from an fp32 tensor are refused, from a bf16 one bf16 words.
    #[test]
    fn a_residual_gates_factors_are_fp32_from_a_gate_of_either_type() {
        let dir = std::env::temp_dir().join(format!("glyd-gate-small-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let g = [0.7f32, -0.45, 0.3125, 1.0];
        let g16: Vec<f32> = g.iter().map(|&x| crate::runtime::reference::bf16(x)).collect();
        let b16: Vec<u8> = g16.iter().flat_map(|&x| crate::weights::bf16_bits(x).to_le_bytes()).collect();
        let b32: Vec<u8> = g.iter().flat_map(|x| x.to_le_bytes()).collect();
        crate::pack::write_safetensors(
            &dir.join("model.safetensors"),
            &[("format", "pt".to_string())],
            &[("g16", "BF16", vec![4], &b16), ("g32", "F32", vec![4], &b32)],
        )
        .unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        for (name, vals) in [("g16", &g16[..]), ("g32", &g[..])] {
            let (a, b) = crate::runtime::reference::residual_gate(vals, 0.3);
            assert_eq!(small_of(&ck, name, SmallForm::GateAlpha(0.3)).unwrap(), crate::weights::as_bytes(&a), "{name}");
            assert_eq!(small_of(&ck, name, SmallForm::GateBeta(0.3)).unwrap(), crate::weights::as_bytes(&b), "{name}");
        }
        assert_eq!(small_of(&ck, "g16", SmallForm::PlusOne).unwrap().len(), 8);
        assert!(small_of(&ck, "g32", SmallForm::PlusOne).unwrap_err().msg.contains("F32, where bf16 is read"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A scale a vocabulary entry of a vocabulary whose rows do not pack (`SmallForm::ChanTo`, Dory's logits' scale where the head is padded,
    /// `lower::pack_ends`): fp32, the tensor's values times the factor, zeros to the logits' width, then that many zeros, which the head's blend reads
    /// as each logit's factor and the factor of nothing: an entry past the vocabulary is scaled by 0, and no factor is read past the tensor's own. The
    /// values are `SmallForm::Chan`'s of the same tensor; a tensor of another count than the vocabulary's, or a width under it, is refused.
    #[test]
    fn a_padded_vocabularys_scale_is_its_values_then_zeros() {
        let dir = std::env::temp_dir().join(format!("glyd-chanto-small-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let v: Vec<f32> = (0..70).map(|i| 0.25 + i as f32 / 64.0).collect();
        let b32: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &[("s", "F32", vec![70], &b32)]).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let got = small_of(&ck, "s", SmallForm::ChanTo { f: 3.0, n: 70, to: 128 }).unwrap();
        let want: Vec<f32> = v.iter().map(|x| x * 3.0).chain(std::iter::repeat_n(0.0, 58 + 128)).collect();
        assert_eq!(got, crate::weights::as_bytes(&want));
        assert!(form_f32(SmallForm::ChanTo { f: 3.0, n: 70, to: 128 }));
        let plain = small_of(&ck, "s", SmallForm::Chan { f: 3.0, square: false, n: 70 }).unwrap();
        assert_eq!((&got[..70 * 4], got.len(), plain.len()), (&plain[..70 * 4], 2 * 128 * 4, 2 * 70 * 4));
        assert!(
            small_of(&ck, "s", SmallForm::ChanTo { f: 3.0, n: 64, to: 128 }).is_err()
                && small_of(&ck, "s", SmallForm::ChanTo { f: 3.0, n: 70, to: 64 }).is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A value residual's two factors as the loader makes them of the layer's number (`SmallForm::Blend`): fp32, s = bf16(sigmoid(v)) the width's times
    /// then 1 - s the width's times, which `Op::Blend` reads as the block's input's factor and the value source's; from a number stored bf16 or fp32; with
    /// the two the blend is the CPU reference's rounded one (`reference::attention::value_input`) to within one bf16 place. A tensor of more values than
    /// one is refused.
    #[test]
    fn a_value_residuals_factors_are_its_numbers_sigmoid_and_the_rest() {
        use crate::runtime::reference::{attention::value_input, bf16, sigmoid};
        let dir = std::env::temp_dir().join(format!("glyd-blend-small-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let v = 0.4375f32;
        let (b16, b32) = (crate::weights::bf16_bits(v).to_le_bytes().to_vec(), v.to_le_bytes().to_vec());
        let two: Vec<u8> = [b32.clone(), b32.clone()].concat();
        crate::pack::write_safetensors(
            &dir.join("model.safetensors"),
            &[("format", "pt".to_string())],
            &[("v16", "BF16", vec![1], &b16), ("v32", "F32", vec![1], &b32), ("two", "F32", vec![2], &two)],
        )
        .unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let s = bf16(sigmoid(v));
        let want: Vec<f32> = [vec![s; 3], vec![1.0 - s; 3]].concat();
        for name in ["v16", "v32"] {
            assert_eq!(small_of(&ck, name, SmallForm::Blend(3)).unwrap(), crate::weights::as_bytes(&want), "{name}");
        }
        assert!(form_f32(SmallForm::Blend(3)));
        assert!(small_of(&ck, "two", SmallForm::Blend(3)).unwrap_err().msg.contains("one a layer"));
        // (the operation's arithmetic, s h + (1 - s) x0 rounded once, beside the reference's x0 + s (h - x0) rounded once)
        let (h, x0) = ([0.75f32, -1.5, 0.03125, 2.25], [4.0f32, 0.5, -3.0, -0.125]);
        let got: Vec<f32> = h.iter().zip(&x0).map(|(&h, &x)| bf16(s * h + (1.0 - s) * x)).collect();
        for (g, w) in got.iter().zip(value_input(&h, &x0, v, true)) {
            assert!((g - w).abs() <= w.abs() * 2f32.powi(-7), "{g} {w}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Hunyuan's n-gram memory's small tensors as the loader makes them: its compressed vocabulary the checkpoint's int32 ids, then each token past them its
    /// own id, to the model's vocabulary; the hash's multipliers numpy's draws bounded by the vocabulary's largest id plus one (the CPU reference's
    /// `multipliers_over`, not its vocabulary of the model's tokens), its tables' sizes and offsets the kind's; int32 and int64 words. A map longer than the
    /// vocabulary, of a negative id or not int32, is refused.
    #[test]
    fn the_memorys_vocabulary_and_hash_are_made_from_the_checkpoints_map() {
        use crate::runtime::kinds::{Ngram, NgramForm, Norm};
        use crate::runtime::reference::ngram as r;
        let dir = std::env::temp_dir().join(format!("glyd-memory-small-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let map: Vec<i32> = (0..12).map(|t| t % 6).collect();
        let (good, bad): (Vec<u8>, Vec<u8>) = (map.iter().flat_map(|x| x.to_le_bytes()).collect(), [0i32, -1].iter().flat_map(|x| x.to_le_bytes()).collect());
        let f32s: Vec<u8> = map.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
        crate::pack::write_safetensors(
            &dir.join("model.safetensors"),
            &[("format", "pt".to_string())],
            &[("map", "I32", vec![12], &good), ("neg", "I32", vec![2], &bad), ("f", "F32", vec![12], &f32s)],
        )
        .unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let n = Ngram {
            order: 3,
            heads: 1,
            dim: 4,
            base: 5,
            vocab: 16,
            seed: 7 + 10007 * 2,
            index: 0,
            eos: 9,
            streams: 4,
            conv: 0,
            dilation: 1,
            norm: Norm::rms(0.0078125),
            form: NgramForm::EngramNormed,
            table: Default::default(),
        };
        let words = |b: Vec<u8>, w: usize| -> Vec<u64> {
            b.chunks_exact(w)
                .map(|c| if w == 4 { i32::from_le_bytes(c.try_into().unwrap()) as u64 } else { u64::from_le_bytes(c.try_into().unwrap()) })
                .collect()
        };
        let want: Vec<u64> = (0..16).map(|t| if t < 12 { t % 6 } else { t }).collect();
        assert_eq!(words(small_of(&ck, "map", SmallForm::TokenMap(16)).unwrap(), 4), want);
        assert_eq!(words(small_of(&ck, "map", SmallForm::NgramHash(n, 0)).unwrap(), 8), r::multipliers_over(&n, 6).unwrap());
        assert_ne!(r::multipliers_over(&n, 6).unwrap(), r::multipliers_over(&n, 16).unwrap());
        let (sizes, offsets) = r::tables(&n);
        assert_eq!(
            (words(small_of(&ck, "", SmallForm::NgramHash(n, 1)).unwrap(), 8), words(small_of(&ck, "", SmallForm::NgramHash(n, 2)).unwrap(), 8)),
            (sizes, offsets)
        );
        for (name, vocab) in [("map", 11), ("neg", 16), ("f", 16)] {
            assert!(small_of(&ck, name, SmallForm::TokenMap(vocab)).is_err(), "{name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A route table as glyd_gpu.cu's `route_for` gives it past 64 rows: the prompt kernel, and from `dec` rows the decoded way (None: never).
    fn table(dec: Option<(i64, i32)>) -> impl Fn(i64) -> Result<i32> {
        move |m| Ok(dec.filter(|&(from, _)| m >= from).map_or(ROUTE_BIG, |(_, r)| r))
    }

    /// The layouts `unpacks_from` tells apart, a pack of each.
    const LAYOUTS: [crate::fold::Unpacker; 6] = {
        use crate::fold::Unpacker::*;
        [Int4, Int4H(118), Int5, Int6, Tiered, Twelve { hb4: 0x3C3C_3C3C, xmax: 4 }]
    };

    /// The least of the row counts a pass can have (65 to 4,096) at which a product of a 4,096 x 15,360 matrix in the layout `u` unpacks it first on the GPU of code
    /// `gpu`, over the route table itself; None: the packed prompt kernel at every one. Past it every count unpacks too.
    fn first_unpacked(gpu: i64, u: crate::fold::Unpacker) -> Option<usize> {
        let twelve = matches!(u, crate::fold::Unpacker::Twelve { .. });
        let way = |m: usize| decodes_by(m, twelve, unpacks_from(gpu, u), &|rows| crate::fold::route(gpu, twelve, 4096, 15360, rows)).unwrap();
        let first = (65..=4096).find(|&m| way(m))?;
        assert!((first..=4096).all(way), "{gpu} {u:?}: a pass past {first} rows goes back to the packed kernel");
        Some(first)
    }

    /// Which way a prompt's product goes, by GPU class, layout and rows, where both ways were measured as the executor runs them: the rows from which it unpacks the
    /// matrix, the packed prompt kernel below them.
    #[test]
    fn a_prompts_product_unpacks_its_matrix_only_from_the_rows_measured() {
        use crate::fold::{GEFORCE, L4, L40S};
        let at = |gpu| LAYOUTS.map(|u| first_unpacked(gpu, u));
        assert_eq!(at(L4 + 89), [Some(3072), Some(3072), Some(3072), Some(3072), Some(2048), Some(2560)]);
        assert_eq!(at(L40S + 89), [Some(4096); 6]);
        assert_eq!(at(GEFORCE + 89), [None; 6]);
    }

    /// The classes nobody measured keep the rule they had: the route table's rows, else DECODE_FROM's, the 12-bit layout the table's alone. (An A100 SXM and PCIe, an
    /// A10, a GeForce and another card of Ampere, an Ada card that is no GeForce, L4 or L40S, Hopper, Blackwell.)
    #[test]
    fn a_class_nobody_measured_keeps_the_tables_rule() {
        use crate::fold::{A10, GEFORCE, GH200, H100, PCIE};
        let same = |rows: Option<usize>, twelve: Option<usize>| [rows, rows, rows, rows, rows, twelve];
        for (gpu, want) in [
            (80, same(Some(512), Some(769))),
            (PCIE + 80, same(Some(512), Some(769))),
            (A10 + 86, same(Some(512), Some(640))),
            (86, same(Some(512), None)),
            (GEFORCE + 86, same(Some(512), None)),
            (89, same(Some(512), None)),
            (90, same(Some(65), Some(1025))),
            (GH200 + 90, same(Some(65), Some(1025))),
            (H100 + 90, same(Some(65), Some(1025))),
            (100, same(Some(512), None)),
            (GEFORCE + 120, same(Some(512), None)),
        ] {
            assert!(LAYOUTS.iter().all(|&u| unpacks_from(gpu, u).is_none()), "{gpu}");
            assert_eq!(LAYOUTS.map(|u| first_unpacked(gpu, u)), want, "{gpu}");
        }
    }

    /// A prompt's product of the tiered layout where the table has no crossover for it (an A100's: the prompt kernel at any length) is decoded and multiplied
    /// dense from DECODE_FROM rows; the 12-bit layout there, and either layout where the table has one, keep the table's; GLYD_ENGINE_DECODE_FROM replaces both.
    #[test]
    fn a_prompt_of_a_layout_the_table_never_decodes_is_decoded_from_512_rows() {
        let a100_tiered = table(None);
        assert!(!decodes_by(511, false, None, &a100_tiered).unwrap());
        assert!(decodes_by(512, false, None, &a100_tiered).unwrap());
        assert!(decodes_by(4096, false, None, &a100_tiered).unwrap());
        // (the 12-bit layout where the table never decodes it: the table's way, the prompt kernel)
        assert!(!decodes_by(4096, true, None, &a100_tiered).unwrap());
        // (an A100's 12-bit layout: from 769, as measured; GeForce Ada's tiered layout decoded ahead from 513, the prompt kernel at 512)
        let a100_twelve = table(Some((769, ROUTE_DECODE)));
        assert!(!decodes_by(768, true, None, &a100_twelve).unwrap() && decodes_by(769, true, None, &a100_twelve).unwrap());
        let ada_tiered = table(Some((513, ROUTE_AHEAD)));
        assert!(!decodes_by(512, false, None, &ada_tiered).unwrap() && decodes_by(513, false, None, &ada_tiered).unwrap());
        // (GLYD_ENGINE_DECODE_FROM: from its rows whatever the table, and never below them)
        assert!(decodes_by(300, true, Some(256), &a100_tiered).unwrap());
        assert!(!decodes_by(4096, false, Some(1 << 30), &a100_twelve).unwrap());
    }
}
