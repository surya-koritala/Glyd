//! The latent attention layer kind (`runtime::kinds::Mla`) as one operation of the executor (`Op::Mla`), for every family with one: Kimi-K3's gated NoPE latent
//! attention and GLM-5.3-Flash's latent attention over the keys its indexer picks. What a family's layer is, is the operation's parameters (`MlaOp`): its heads and
//! widths (the query's latent, the key-value latent, the shared key part, nope and value heads), where its input products are (one fused product, or q's and the
//! key-value latent's apart), the output gate, the norms' epsilon, and the indexer where it has one; its matrices and small tensors are the part's. One set of
//! kernels runs them all (kernels/mla.cu): the norms into the cache, the absorbed query, the attention over the latents (every position, or the indexer's picks),
//! the values through kv_b_proj, the gate.
//!
//! The cache is the executor's: a ring of keys alone (`Ring::values` false) of the key-value latent and the shared key part a token, and with an indexer a second
//! one of its normed key and gate score a token, a complete pool's key written over its last token's key. Paged (src/dynamic/pages.rs), they take blocks from
//! the pools as every attention's keys and values do, so a latent attention is served with the same page budget, swap and prefix sharing. Where the model has 12-bit
//! tables the latents' ring is 12-bit pages of one stream (src/dynamic/kvpages.rs): the latents are written to the staging rows and from there to their pages, and the
//! attention reads a sequence's pages unpacked to bf16 rows (`kv12_latents`), the same values as the bf16 ring's: the same kernels give the same bits. The indexer's
//! ring stays bf16.
//!
//! A rotary (`MlaOp::rot`, GLM-5.3's) turns interleaved pairs at each token's position: each query head's rope channels and the shared key part before it is cached,
//! and the first channels of the indexer's queries and keys (`mla_rope`). A layer whose indexer is `shared` runs none (`MlaOp::lent`): its rows attend to the picks
//! the latent attention before it made for them, which every layer keeps at the rows' places in the pass (`MlaRun::sel`, `cnt`), as transformers hands a layer
//! `prev_topk_indices`.
//!
//! The indexer's pick (`IdxPick`) is every indexer's, DeepSeek-V4's (`Op::IdxPick`) too: the score of each complete entry, sum_h w_h relu(q_h . k), the best `top_k`
//! kept in order (kernels/mla.cu `idx_pick`); GLM-5.3's entries are pools of tokens, which the pick gives as their tokens and the open pool's after them. The scores'
//! arithmetic is the family's reference's: GLM-5.3's in f32 (transformers'), DeepSeek-V4's each term rounded to bf16 as the release computes it.
//!
//! Each family's arithmetic is the one its own block had, bit for bit: the same kernels in the same order on the same rows (the kernels moved to kernels/mla.cu with
//! the cache's rows read through a block table, their sums as they were). The q latent's norm is the kind's: KimiRMSNorm (`Rounding::Twice`) by its own kernel and order of sums.

use super::{Dyn, ModelDesc, Op, Part, Slot};
use crate::dev::{Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::scores::{blocks, held_keys, Ask, Scores};
use crate::kern::{lists, RowKern, Rows};
use crate::kern35::Mat;
use crate::launch;
use crate::runtime::kinds;

/// Bytes of the indexer's scores and of the latent outputs a block of attention rows may take.
const SUB_SCORES: usize = 256 << 20;
const SUB_OLAT: usize = 64 << 20;
/// A sequence's rows at most in a call that the attention cuts its tokens into eight runs for (a decode step, the rows of a verified draft): by the
/// sequence's own rows (`seq_parts`), so a row's sums are those of its sequence's pass alone whatever else the pass holds.
const FEW: u32 = 8;

/// Where a latent layer's input products are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MlaIn {
    /// One product of the layer's input whose columns are q's latent, the output gate (heads v, where there is one), then the key-value latent and the shared key
    /// part (Kimi-K3's q_a, g and kv_a stacked).
    Fused { w: usize },
    /// q's latent and the key-value latent (and its shared key part) as two products (GLM-5.3's q_a and kv_a).
    Apart { q_a: usize, kv_a: usize },
    /// The queries one product of the layer's input, with no latent of their own (the operation's `q_b` is then [heads (nope + rope), hidden]: Ling's
    /// q_proj), and the key-value latent (and its shared key part) its own product.
    Direct { kv_a: usize },
    /// The queries one product of the layer's input, and no key-value latent of the layer's own (`kinds::Mla::kv_from`, Mistral Large's sharing layers): its
    /// rows attend to the latents and the shared key part another latent attention of the same widths keeps in ring `from`, as that layer normed and turned
    /// them, expanded by this layer's own kv_b_proj; it writes none (the operation's `ring` is `from`), and has no kv_a and no norm of a latent.
    Borrowed { from: usize },
}

/// Where the indexer's scores are computed as its family's reference computes them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IdxScore {
    /// f32 sums of heads of `dim`, each dot product times `scale` (GLM-5.3's, as transformers in float32).
    F32 { dim: usize, scale: f32 },
    /// Heads of 128, each head's dot product, its relu times its weight and their sum rounded to bf16 (DeepSeek-V4's release; kernels/mla.cu `idx_score_bf16`).
    Release,
}

/// Where the indexer's entries' keys are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IdxKeys {
    /// A ring of [key | gate score] a token, a complete entry's key in its last token's key (`Op::Mla`'s indexer).
    Ring(usize),
    /// A ring of the compressed entries' keys, an entry a row (`Ring::entries`: DeepSeek-V4's compressor's cache).
    Entries(usize),
    /// A ring of the pools' keys, a pool a row (`Ring::entries` of 4 tokens: `Op::IdxMean`'s, the mean-pooled indexer's), scored in f32 (`IdxScore::F32`).
    Pools(usize),
    /// A ring of a key a token (`Op::IdxMean`'s pools of one token: each token's normed and turned key), scored a head by the largest dot product among a
    /// block's tokens (`runtime::kinds::IndexForm::Max`, MiniMax's): the pick's `ratio` the positions a block, its `top_k` the blocks an index head keeps, the
    /// query's own block and the `local` - 1 before it among them; a list a head, as a mask of the blocks (src/dynamic/picked.rs `KeptRun`), which the attention
    /// after it reads (`AttnOp::kept`).
    BlockMax { ring: usize, local: usize },
    /// A ring of the closed regions' summaries (a region's the rows of its positions: `Op::IdxRegions`'s), scored a key-value head by its `per` index
    /// heads' weighted scores (`runtime::kinds::IndexForm::Regions`, Step5's): the pick's `heads` the key-value heads, its `ratio` the positions a region,
    /// its `top_k` the closed regions a head keeps, the query's own kept beside them; the heads' weights at the end of the index product's row in Qr (`row`
    /// wide, after the queries, the key and the gate); a list a head, as the block-max indexer's mask (`picked::KeptRun`), which the attention after it
    /// reads (`AttnOp::kept`).
    Regions { ring: usize, per: usize, row: usize },
    /// A ring of the blocks' summaries of DASH's router (`runtime::kinds::IndexForm::Dash`, Unlimited OCR's second release's; a block's the rows of its
    /// last positions: `Op::IdxDash`'s), scored by the router's one query: the pick's `ratio` the positions a block, its `top_k` the remote blocks read,
    /// of the best the 1.5-entmax is over (`route`, `picked::DashRoute`); `keys` the ring of the tokens' router keys (the block the prompt ends in is
    /// summarised of its prompt's keys alone) and `cls` the small tensor that weighs a block's keys. A mask a row, a bit a position, the same for
    /// each key-value head, and a bias a block read (`picked::KeptRun`), which the attention after it reads (`AttnOp::dash`).
    Dash { ring: usize, keys: usize, cls: usize, route: super::picked::DashRoute },
}

/// The sparse-attention indexer's pick (`runtime::kinds::Indexer`), every family's: for each query, the score of each complete entry of `ratio` tokens that it can
/// see, sum over `heads` of w_h relu(q_h . k) with w_h = wscale times the head weights' product, the `top_k` best kept in order; `expand`: the picks given as their
/// tokens, and where `tail` the tokens of the incomplete entry after them (GLM-5.3's pools), else as the entries (DeepSeek-V4's).
#[derive(Clone, Debug, PartialEq)]
pub struct IdxPick {
    pub heads: usize,
    pub ratio: usize,
    pub top_k: usize,
    pub expand: bool,
    pub tail: bool,
    pub wscale: f32,
    pub score: IdxScore,
    pub keys: IdxKeys,
    /// The heads' scores weighed by the head weights' product (Iw); else summed alone (the mean-pooled indexer's).
    pub weighted: bool,
    /// A shared compressed attention's candidate blocks (`kinds::CompShare`); None: every visible entry is a candidate.
    pub cand: Option<Cand>,
    /// The query's own entry kept whatever it scores and never scored (Hunyuan's groups, `kinds::IndexForm::Grouped`): the best `top_k` of the entries
    /// before it, then its own entry's tokens up to the query, whole or not (`tail`; kernels/mla.cu `idx_pick`'s `own`).
    pub own: bool,
}

/// Candidate blocks (`kinds::CompShare::publish`, `candidates`): the candidate source's pick publishes, for each query, the best `top` blocks of `block` entries (a
/// block's score its best entry's; the block of the query's newest visible entry kept whatever its score), in order; an index source after it (`Inside`) scores the
/// entries inside the blocks its query was published alone, the rest out of its top-k.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cand {
    Publish { block: usize, top: usize },
    Inside { block: usize, top: usize },
}

/// How an indexer norms each token's key (`runtime::kinds::IndexForm::Gated`'s `key`), at its eps: nn.LayerNorm with its bias (GLM-5.3's), or an
/// RMS norm with a weight and no bias (the normed value rounded, times the weight, rounded again: Kimi-K3.1's `rmsnorm`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KeyNorm {
    Layer(f32),
    Rms(f32),
}

impl IdxPick {
    /// A head's values (the release's score: 128).
    pub fn dim(&self) -> usize {
        match self.score {
            IdxScore::F32 { dim, .. } => dim,
            IdxScore::Release => 128,
        }
    }

    /// The first position whose row may leave out a token it sees, by the pick's own description: the row of a position before it has no more complete entries than
    /// the pick keeps, so it reads all of them, as their tokens, and the tokens of the open entry after them (kernels/mla.cu `idx_pick`). None where the description
    /// does not say so: entries that are not read as their tokens, an open entry left out, candidates another pick made, a row's own entry kept beside the others,
    /// the picks that are masks, whose heads keep each its own, and a latent attention's, whose operation takes its rows by itself (`Op::Mla`).
    pub fn whole_below(&self) -> Option<usize> {
        let tokens = matches!(self.keys, IdxKeys::Pools(_)) && self.expand && self.tail;
        (tokens && self.cand.is_none() && !self.own).then(|| (self.top_k + 1) * self.ratio.max(1) - 1)
    }
}

/// A latent attention's indexer: its pick, and its small tensors (bf16 as released): the queries' product `q_b` [heads dim, q_rank] (of the normed q latent), the
/// keys' `k` [dim, hidden], their norm's weight [dim] and, with a LayerNorm (`key`), its bias, the head weights' product [heads, hidden]; and where an entry is a
/// pool of tokens (`pick.ratio` above 1) the pooling bias `ape` [ratio, dim] and the gate's product [dim, hidden]. With a key a token (`pick.ratio` 1) there are no
/// pooling tensors: a token's normed key is its entry's. `k_bias` without a LayerNorm, and `ape` and `gate` without pools, are no tensors of the operation and are
/// not read. Its cache is the pick's ring (`IdxKeys::Ring`), 2 dim a token.
#[derive(Clone, Debug, PartialEq)]
pub struct MlaIndexer {
    pub pick: IdxPick,
    pub dim: usize,
    pub q_b: usize,
    pub k: usize,
    pub k_norm: usize,
    pub k_bias: usize,
    pub weights: usize,
    pub ape: usize,
    pub gate: usize,
    pub key: KeyNorm,
    /// The queries of the layer's input and not of a query latent (`kinds::Indexer::q_in`, Mistral Large's): the input through nn.LayerNorm at this epsilon,
    /// its weight and bias the small tensors `q_norm` and `q_bias` (as wide as the model), then `q_b` [heads dim, hidden]. None: `q_b` multiplies the normed
    /// query latent, and the two are no tensors of the operation.
    pub q_in: Option<f32>,
    pub q_norm: usize,
    pub q_bias: usize,
    /// Each query head times s[h] ln(pos + 1) + b[h] before its rotary (`kinds::Indexer::pos_scale`): the small tensors `scale_s` and `scale_b` [heads];
    /// false: no tensors of the operation.
    pub pos_scale: bool,
    pub scale_s: usize,
    pub scale_b: usize,
    /// Hunyuan's groups (`kinds::IndexForm::Grouped`): see `IdxGroups`. None: a pool's key is its tokens' keys pooled (GLM-5.3's), or a token's own.
    pub groups: Option<IdxGroups>,
}

/// Hunyuan's groups (`kinds::IndexForm::Grouped`): each token's key normed (`MlaIndexer::key`) and multiplied by the small tensors `value` and the
/// indexer's `gate` (fp32 [dim, dim] each: products of the normed key, not of the layer's input), the two side by side in its ring's row; a closed
/// group's key the gated pool of its tokens' values (the indexer's `ape` fp32), normed by `norm` (fp32 [dim], at `eps`), and its trailing rotary
/// channels (`MlaRot::index` of them) turned to the group's first token's position (kernels/mla.cu `idx_pool`), into its last token's row. Each query
/// head's trailing channels are turned to the query's position; a query keeps the best groups closed before its own and its own up to itself
/// (`IdxPick::own`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdxGroups {
    pub value: usize,
    pub norm: usize,
    pub eps: f32,
}

impl MlaIndexer {
    /// Whether an entry is a pool of tokens (the pooling bias and the gate's product are then its tensors).
    pub fn pooled(&self) -> bool {
        self.pick.ratio > 1
    }

    /// Its small tensors: the four every indexer has, a LayerNorm's bias, a pooled indexer's two, the norm of the layer's input its queries read (a weight and
    /// a bias), its queries' scale by position (two), the groups' two.
    pub fn small_count(&self) -> usize {
        4 + matches!(self.key, KeyNorm::Layer(_)) as usize
            + 2 * self.pooled() as usize
            + 2 * self.q_in.is_some() as usize
            + 2 * self.pos_scale as usize
            + 2 * self.groups.is_some() as usize
    }

    /// The same indexer with its small tensors from `s`, in the order a loader holds them (q_b, k, the key norm's weight, its bias where it has one, the head
    /// weights, then a pooled indexer's bias and gate, the weight and bias of the norm its queries read the layer's input through, its queries' scale by
    /// position s and b, the groups' value and norm), and its cache the ring `ring`.
    pub fn at(&self, s: usize, ring: usize) -> MlaIndexer {
        let w = s + 3 + matches!(self.key, KeyNorm::Layer(_)) as usize;
        let qn = w + 1 + 2 * self.pooled() as usize;
        let sc = qn + 2 * self.q_in.is_some() as usize;
        MlaIndexer {
            pick: IdxPick { keys: IdxKeys::Ring(ring), ..self.pick.clone() },
            q_b: s,
            k: s + 1,
            k_norm: s + 2,
            k_bias: s + 3,
            weights: w,
            ape: w + 1,
            gate: w + 2,
            q_norm: qn,
            q_bias: qn + 1,
            scale_s: sc,
            scale_b: sc + 1,
            groups: self.groups.map(|g| IdxGroups { value: sc + 2 * self.pos_scale as usize, norm: sc + 2 * self.pos_scale as usize + 1, ..g }),
            ..self.clone()
        }
    }

    /// The ring of its keys.
    pub fn ring(&self) -> usize {
        match self.pick.keys {
            IdxKeys::Ring(r)
            | IdxKeys::Entries(r)
            | IdxKeys::Pools(r)
            | IdxKeys::BlockMax { ring: r, .. }
            | IdxKeys::Regions { ring: r, .. }
            | IdxKeys::Dash { ring: r, .. } => r,
        }
    }
}

/// The roles of the small tensors a latent attention takes released in FP8 (`MlaOp::f8_small`: kv_b_proj, its indexer's queries', keys', head weights' and a
/// pooled indexer's gate products), which the loader holds as their E4M3 codes' values in bf16 beside the fp32 block scales: two bytes a value, twice the
/// release's.
pub const F8_SMALL_ROLES: [&str; 5] = ["kv_b", "indexer_wq_b", "indexer_wk", "indexer_weights", "indexer_pool_gate"];

/// Whether the checkpoint tensor `name` is a latent attention's small tensor of one of those roles, by the roles' names in a layer (`names::part::MLA`,
/// `MLA_INDEXER`): what the planner counts at two bytes a value where the release holds it in FP8.
pub fn f8_small_name(name: &str) -> bool {
    use crate::runtime::names::part;
    part::MLA.iter().chain(part::MLA_INDEXER).any(|(r, n)| F8_SMALL_ROLES.contains(r) && name.strip_suffix(n).is_some_and(|p| p.ends_with('.')))
}

/// `Op::Mla`: the latent attention of H into O. Matrices `input`'s, `q_b` [heads (nope + rope), q_rank] and `o` [hidden, heads v]; small tensors the q latent's
/// norm, the key-value latent's norm and kv_b_proj [heads (nope + v), kv_rank] (the absorbed form multiplies by its rows); the cache ring `ring`, kv_rank + rope a
/// token. Scores q . k times `scale` over the latent and the shared key part (rope channels as they are: none rotated), values the latent's; sigmoid(gate) on each
/// head's output where `gate` (its columns after q's latent in a fused product). `q_round`: the q latent's norm's rounding as the kind gives it; `Rounding::Twice`
/// (the normed value rounded, then times the weight, rounded: KimiRMSNorm, and transformers' RMSNorm in bf16, GLM-5.3's since its description says so) runs
/// its sums by 512 threads (Kimi-K3's order), any other by 256 (`Rows::threads`: the same roundings in another order of sums). Queries of one
/// product (`MlaIn::Direct`) have no latent: `q_rank` is 0, `q_b` multiplies the layer's input, and the operation has two small tensors of the latent, the
/// key-value latent's norm and kv_b_proj (`q_norm` is the first of them and is not read as a norm of the queries); with another layer's latents
/// (`MlaIn::Borrowed`) it has kv_b_proj alone, reads the ring `ring` and writes no cache but its own indexer's.
///
/// Mistral Large's forms: `pos_scale` (each query head times a factor of its position after the rotary, kernels/mla.cu `mla_pos_scale`), an indexer whose
/// queries are the layer's input's (`MlaIndexer::q_in`) and scaled by position before their rotary (`MlaIndexer::pos_scale`), learned rotary frequencies
/// (the description's table, made with them: `Rope::learned`), and layers with no shared key part (`rope` 0) beside layers with one.
#[derive(Clone, Debug, PartialEq)]
pub struct MlaOp {
    pub heads: usize,
    pub nope: usize,
    pub rope: usize,
    pub v: usize,
    pub kv_rank: usize,
    pub q_rank: usize,
    pub input: MlaIn,
    pub q_b: usize,
    pub o: usize,
    pub q_norm: usize,
    pub kv_norm: usize,
    pub kv_b: usize,
    pub q_round: kinds::Rounding,
    pub gate: bool,
    /// The output gate of one value a head (`kinds::GateFrom::Head`, Ling's, dots3.note's): the small tensor [heads, hidden] whose product of the layer's
    /// input, in fp32 as the kind's reference holds it, gates every channel of its head's output by its sigmoid (kernels/mla.cu `mla_gate_head`). Its
    /// product has a room of its own (`MlaRun::hg`), apart from an indexer's head weights, which a pick trace reads after the operation. After the latent's
    /// own small tensors and an indexer's; a release may hold it in FP8 with block scales (`f8_small`).
    pub head_gate: Option<usize>,
    pub scale: f32,
    pub eps: f32,
    pub ring: usize,
    pub indexer: Option<MlaIndexer>,
    /// The rotary (GLM-5.3's): None where no channel turns (the rope channels as they are: Kimi-K3's, a NoPE layer's).
    pub rot: Option<MlaRot>,
    /// A layer whose indexer is `shared`: no indexer of its own; its rows attend to the picks the latent attention with an indexer before it made for them, a pick
    /// of this shape (the lender's: its room a row, `tmax`).
    pub lent: Option<IdxPick>,
    /// The queries scaled by their position after their rotary (`kinds::Mla::pos_scale`): head h's values times s[h] ln(pos + 1) + b[h], s and b the small
    /// tensors [heads] at `.0` and `.1`, after an indexer's and a gate a head's.
    pub pos_scale: Option<(usize, usize)>,
    /// Sinks (`kinds::Mla::sinks`): the small tensor [heads], fp32, whose value a head is one more logit of the head's softmax, beside the scaled scores and
    /// as it is, and weighs nothing (kernels/mla.cu `mla_attn`, `mla_merge`). The operation's last small tensor, after an indexer's, a gate a head's and
    /// the queries' scale by position.
    pub sinks: Option<usize>,
    /// A window with no indexer (`kinds::Mla::window`, Hunyuan's sliding layers): a row attends to its last `window` positions alone, its own the last of
    /// them. Paged, its ring keeps the blocks of the window and a chunk, as a sliding layer's keys and values do (`rings`; a ring another layer also reads
    /// keeps every position's: `windowed_rings`); not paged, it holds every position all the same (`Ring::by_position`), and the window is what the
    /// attention reads of it.
    pub window: Option<usize>,
    /// The parts of ERNIE's latent layers (`MlaOp::with_parts`); none of them elsewhere.
    pub parts: MlaParts,
    /// The queries' product reads the normed query latent and the raw one side by side (`kinds::Mla::q_raw`, A.X-K2's): `q_b` has 2 `q_rank` columns, the
    /// normed latent's first; the raw latent's row is copied beside its normed one (kernels/mla.cu `scatter_rows`). An indexer's queries and a gate of the
    /// query latent read the normed half alone.
    pub q_raw: bool,
    /// The output gate's rows are the queries' product's (`kinds::GateFrom::InQuery`, A.X-K2's): `q_b` has heads (nope + rope + v) rows, a head's query
    /// rows then its v gate rows; the queries are read in place at that stride a head, and each channel of a head's output takes the sigmoid, fp32, of
    /// its gate value, the product rounded once (kernels/mla.cu `mla_gate_in`). No small tensor and no matrix of its own.
    pub q_gate: bool,
    /// The shared key part normed by a weight of its own before its rotary (`kinds::Mla::k_rope_norm`, dots3.note's `k_rope_only_layernorm`): the small
    /// tensor [rope] and the norm's eps. The operation's last small tensor, after ERNIE's parts (which no such layer has). `lists::NORM_ROUNDED` in
    /// place on the key-value latent product's last `rope` columns of each row, before the rotary turns them (transformers' RMSNorm in bf16: the normed
    /// value rounded, times the weight, rounded).
    pub k_rope_norm: Option<(usize, f32)>,
}

/// A latent attention's parts beyond the others' (`MlaOp::with_parts`, ERNIE 5.5's latent layers), each where the kind has it: a window of the row's last
/// `window` tokens beside its indexer's picks, which are among the tokens before them (`kinds::Mla::window` with an indexer; 0: none; a window with no
/// indexer is the operation's own `window`); the indexer's rotary in halves (`kinds::Indexer::rope_style`: channels j and j + rope / 2, the attention's
/// channels all); the output gate of the normed query latent (`GateFrom::Latent`: the small tensor [heads v, q_rank], each channel of the heads' outputs
/// times the sigmoid of its product); the low-rank mix of the heads' outputs before that gate (`kinds::Mla::head_mix`: U and V, fp32 [heads, rank], and the
/// rank; rank 0: the mix held whole, `kinds::Mla::mix_whole`, its matrix [heads, heads] as V and U unread). Their small tensors follow every other of the operation's (the sinks too), in the order gate, U, V. The sinks are the operation's own (`sinks`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MlaParts {
    pub window: usize,
    pub index_half: bool,
    pub gate: Option<usize>,
    pub mix: Option<(usize, usize, usize)>,
}

impl MlaParts {
    /// Its small tensors.
    fn small_count(&self) -> usize {
        self.gate.is_some() as usize + 2 * self.mix.is_some() as usize
    }

    /// The same parts with their small tensors from `s` (the gate's, then U and V).
    fn at(&self, s: usize) -> MlaParts {
        let gate = self.gate.map(|_| s);
        let m = s + gate.is_some() as usize;
        MlaParts { gate, mix: self.mix.map(|(_, _, r)| (m, m + 1, r)), ..self.clone() }
    }
}

/// A latent attention's rotary: table `table` of the description's (`ModelDesc::ropes`, `rope / 2` pairs) turns interleaved pairs of each query head's rope
/// channels and of the shared key part at their tokens' positions, and of the first `index` channels of the indexer's keys and query heads (0: none of them);
/// where `tail`, of their trailing `index` channels (`kinds::Indexer::rope_tail`, Hy4's first release's gated indexer: the same launches at the channels'
/// offset; Hunyuan's groups turn their trailing channels whatever this says, `IdxGroups`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlaRot {
    pub table: usize,
    pub index: usize,
    pub tail: bool,
}

impl MlaRot {
    /// The refusal of an indexer that turns fewer channels than its attention's rotary: the rotary's table holds the attention's `rope / 2` pairs a
    /// position, and kernels/mla.cu `mla_rope` (and `idx_pool`'s turn) step through it by the pairs they are given, so a narrower turn would read another
    /// position's angles. No family's indexer turns so: each turns its attention's channels or none.
    pub const NARROW_INDEX_NOT_RUN: &'static str =
        "a latent attention's indexer that turns fewer channels than its attention's rotary, which the executor does not run yet";
}

impl MlaOp {
    /// The operation of layer kind `k` whose input products are `input`, its other matrices `q_b` and `o`, its small tensors from `s0` (the q latent's norm, the
    /// key-value latent's, kv_b_proj, then an indexer's in `MlaIndexer::at`'s order), its caches the rings `ring` and `ring + 1`; a kind with a rotary turns by
    /// the description's table `table` (made for the kind's rotary, its scaling and its learned frequencies: `ModelDesc::ropes`). A gate takes a fused
    /// product. A kind that attends to another layer's latents (`kinds::Mla::kv_from`) is given them as `MlaIn::Borrowed`: the operation's `ring` is then
    /// that layer's, and `ring` here its own indexer's keys'. After an indexer's small tensors and a gate a head's: the queries' scale by position, s and b,
    /// then the sinks.
    #[allow(clippy::too_many_arguments)]
    pub fn of(k: &kinds::Mla, input: MlaIn, q_b: usize, o: usize, s0: usize, ring: usize, tail: bool, table: Option<usize>) -> Result<MlaOp> {
        MlaOp::of_with(k, input, q_b, o, s0, ring, tail, table, false, false)
    }

    /// `of`, an indexer's rotary in halves taken (`kinds::Indexer::rope_style` `Half`, DeepSeek-V3.2's indexer as A.X-K2 has it: channels j and j +
    /// rope / 2 by the attention's angles, `MlaParts::index_half`), which needs no tensor of its own; ERNIE's other parts stay refused by name.
    #[allow(clippy::too_many_arguments)]
    pub fn of_halves(k: &kinds::Mla, input: MlaIn, q_b: usize, o: usize, s0: usize, ring: usize, tail: bool, table: Option<usize>) -> Result<MlaOp> {
        MlaOp::of_with(k, input, q_b, o, s0, ring, tail, table, false, true)
    }

    /// `of`, the parts of ERNIE's latent layers taken (`MlaParts`: the window beside the picks of an indexer of the layer's own of a key a token, the
    /// indexer's rotary in halves, the gate of the query latent, the heads' mix), their small tensors after every other of the operation's.
    #[allow(clippy::too_many_arguments)]
    pub fn with_parts(k: &kinds::Mla, input: MlaIn, q_b: usize, o: usize, s0: usize, ring: usize, tail: bool, table: Option<usize>) -> Result<MlaOp> {
        MlaOp::of_with(k, input, q_b, o, s0, ring, tail, table, true, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn of_with(
        k: &kinds::Mla,
        input: MlaIn,
        q_b: usize,
        o: usize,
        s0: usize,
        ring: usize,
        tail: bool,
        table: Option<usize>,
        parts: bool,
        halves: bool,
    ) -> Result<MlaOp> {
        // (another layer's latents: the kind and the input say so together)
        let borrowed = match (k.kv_from, input) {
            (Some(_), MlaIn::Borrowed { from }) => Some(from),
            (None, MlaIn::Borrowed { .. }) => return err("a latent attention that makes its own latents, given another layer's"),
            (Some(j), _) => return err(format!("a latent attention that attends to block {j}'s latents, given a key-value latent product of its own")),
            (None, _) => None,
        };
        if k.rope_learned && k.rope.is_none() {
            return err("a latent attention with learned rotary frequencies and no rotary");
        }
        // (the parts of a latent attention the CPU reference computes and no kernel does: each refused by its name, before the kind is read further; ERNIE's
        // where they are taken: the window beside the picks of an indexer of the layer's own of a key a token, the indexer's rotary in halves alone)
        let own_keys = k.indexer.as_ref().is_some_and(|x| !x.shared && x.block <= 1 && matches!(x.form, kinds::IndexForm::Gated { .. }));
        let not_run = [
            ((k.head_mix != 0 || k.mix_whole) && !parts, kinds::HEAD_MIX_NOT_RUN),
            // (a window alone is the attention's own; beside an indexer's picks it is ERNIE's part)
            (k.window.is_some() && k.indexer.is_some() && !(parts && own_keys), kinds::Mla::WINDOW_NOT_RUN),
            (k.indexer.as_ref().is_some_and(|x| x.rope_style.is_some_and(|st| !halves || st != kinds::RopeStyle::Half)), kinds::Indexer::ROPE_STYLE_NOT_RUN),
            (k.indexer.as_ref().is_some_and(|x| matches!(x.form, kinds::IndexForm::Grouped { .. }) && x.shared), kinds::Indexer::GROUPED_NOT_RUN),
            (k.gate.is_some_and(|g| g.from == kinds::GateFrom::Latent) && !parts, kinds::GateFrom::LATENT_NOT_RUN),
        ];
        if let Some((_, part)) = not_run.iter().find(|x| x.0) {
            return err(format!("a latent attention: {part}"));
        }
        // (the queries: through a latent of their own, in a fused product or apart; or one product of the layer's input)
        let q_rank = match (k.q_lora, input) {
            (Some(r), MlaIn::Fused { .. } | MlaIn::Apart { .. }) => r,
            (None, MlaIn::Direct { .. } | MlaIn::Borrowed { .. }) => 0,
            (Some(r), MlaIn::Direct { .. } | MlaIn::Borrowed { .. }) => {
                return err(format!("a latent attention whose queries have a latent of {r}, given as one product of the layer's input"))
            }
            (None, _) => {
                return err("a latent attention whose query has no low rank, given a product of its latent: its queries are one product of the layer's input")
            }
        };
        let rot = match (&k.rope, table) {
            (None, _) => None,
            // (the frequencies are the table's: the default ones, or YaRN's, which no sequence's length changes, and learned factors of them)
            (Some(r), Some(t))
                if r.style == kinds::RopeStyle::Interleaved
                    && matches!(r.scaling, kinds::RopeScaling::None | kinds::RopeScaling::Yarn { .. })
                    && r.mrope.is_none()
                    && r.dim == k.rope_dim
                    && r.freq_dim == r.dim
                    && r.freqs * 2 == r.dim =>
            {
                // (the indexer's trailing channels: a gated indexer's of the layer's own, by the attention's pairing)
                let tail = k.indexer.as_ref().is_some_and(|x| !x.shared && x.rope_tail && matches!(x.form, kinds::IndexForm::Gated { .. }));
                if tail && k.indexer.as_ref().is_some_and(|x| x.rope_style.is_some()) {
                    return err("a latent attention's indexer that turns its trailing channels by another pairing than its attention's");
                }
                Some(MlaRot { table: t, index: k.indexer.as_ref().filter(|x| !x.shared).map_or(0, |x| x.rope), tail })
            }
            (Some(r), _) => {
                return err(format!(
                    "a latent attention's rotary of {r:?}: the kernels turn interleaved pairs of the shared key part at the default frequencies or \
                     YaRN's, by the description's table"
                ))
            }
        };
        // (the output gate: a value a channel in a fused input product, or one a head, a small tensor's product of the layer's input; ERNIE's of the query
        // latent, a part of its own)
        let latent_gate = match k.gate {
            Some(g) if g.from == kinds::GateFrom::Latent && parts => {
                if g.act != kinds::Act::Sigmoid || g.norm.is_some() || k.q_lora.is_none() {
                    return err(format!("a latent attention's gate of {g:?}: the kernels gate by the sigmoid of the query latent's product, with no norm"));
                }
                true
            }
            _ => false,
        };
        // (the gate in the queries' product of the query latent, A.X-K2's: a sigmoid, no norm, on a layer whose queries have a latent)
        let q_gate = match k.gate {
            Some(g) if g.from == kinds::GateFrom::InQuery => {
                if g.act != kinds::Act::Sigmoid || g.norm.is_some() || k.q_lora.is_none() {
                    return err(format!(
                        "a latent attention's gate of {g:?}: the kernels gate by the sigmoid of its rows in the queries' product of a query latent, with no norm"
                    ));
                }
                true
            }
            _ => false,
        };
        if k.q_raw && k.q_lora.is_none() {
            return err("a latent attention whose queries' product reads a raw query latent, and whose queries have no latent");
        }
        let (gate, by_head) = match (k.gate, input) {
            (None, _) => (false, false),
            (Some(_), _) if latent_gate || q_gate => (false, false),
            (Some(g), _) if g.from == kinds::GateFrom::Latent => return err(format!("a latent attention: {}", kinds::GateFrom::LATENT_NOT_RUN)),
            (Some(g), _) if g.from == kinds::GateFrom::Head && g.act == kinds::Act::Sigmoid && g.norm.is_none() => (false, true),
            (Some(g), MlaIn::Fused { .. }) if g.from != kinds::GateFrom::Head && g.act == kinds::Act::Sigmoid && g.norm.is_none() => (true, false),
            (Some(g), _) => {
                return err(format!(
                    "a latent attention's gate of {g:?}: the kernels take a sigmoid gate, a value a channel in a fused input product or one a head"
                ))
            }
        };
        if let Some(x) = k.indexer.as_ref().filter(|x| x.rope > 0 && rot.is_none()) {
            return err(format!("a latent attention's indexer whose first {} channels turn, under no rotary of the attention's", x.rope));
        }
        // (its indexer's keys: the ring after its latents', or with another layer's latents the one ring of its own)
        let iring = if borrowed.is_some() { ring } else { ring + 1 };
        // (Hunyuan's groups: the best top_k / block - 1 closed before the query's own, then its own up to it)
        let grouped = |x: &kinds::Indexer| matches!(x.form, kinds::IndexForm::Grouped { .. });
        let pick = |x: &kinds::Indexer| IdxPick {
            heads: x.heads,
            ratio: x.block.max(1),
            top_k: (x.top_k / x.block.max(1)).saturating_sub(grouped(x) as usize),
            expand: true,
            tail: tail || grouped(x),
            wscale: (x.heads as f32).powf(-0.5),
            score: IdxScore::F32 { dim: x.head_dim, scale: (x.head_dim as f32).powf(-0.5) },
            keys: IdxKeys::Ring(iring),
            weighted: true,
            cand: None,
            own: grouped(x),
        };
        let lent = k.indexer.as_ref().filter(|x| x.shared).map(pick);
        // (the latent's small tensors: the q latent's norm where the queries have one, the key-value latent's norm where the latents are the layer's own,
        // kv_b_proj; then an indexer's, the gate a head's, the queries' scale by position)
        let base = match input {
            MlaIn::Fused { .. } | MlaIn::Apart { .. } => 3,
            MlaIn::Direct { .. } => 2,
            MlaIn::Borrowed { .. } => 1,
        };
        let indexer = match &k.indexer {
            None => None,
            Some(x) if x.shared => None,
            Some(x) => {
                // (the keys' norm as the kind's form gives it: a LayerNorm with its bias, or an RMS norm with a weight; the mean-pooled form is an attention's.
                // Hunyuan's groups: each token's key and each group's RMS-normed with a weight, a group a pool of more than one token)
                let rms = |n: kinds::Norm| n.weight == kinds::NormWeight::Plain && n.kind == kinds::NormKind::Rms;
                let (key, groups) = match x.form {
                    kinds::IndexForm::Gated { key } if key.weight == kinds::NormWeight::Plain && key.kind == kinds::NormKind::Layer => {
                        (KeyNorm::Layer(key.eps), None)
                    }
                    kinds::IndexForm::Gated { key } if rms(key) => (KeyNorm::Rms(key.eps), None),
                    kinds::IndexForm::Grouped { key, pool } if rms(key) && rms(pool) && x.block > 1 => {
                        (KeyNorm::Rms(key.eps), Some(IdxGroups { value: 0, norm: 0, eps: pool.eps }))
                    }
                    form => {
                        return err(format!(
                            "a latent attention's indexer of {form:?} on groups of {}: the kernels take keys LayerNorm-ed with a bias or RMS-normed with a \
                             weight, and groups of more than one token RMS-normed with a weight",
                            x.block
                        ))
                    }
                };
                // (its queries: the normed query latent's product, or the layer's input's through a LayerNorm with a bias)
                let q_in = match x.q_in {
                    None => None,
                    Some(n) if n.kind == kinds::NormKind::Layer && n.weight == kinds::NormWeight::Plain => Some(n.eps),
                    Some(n) => {
                        return err(format!(
                            "a latent attention's indexer whose queries read the layer's input through {n:?}: the kernels take nn.LayerNorm with a bias"
                        ))
                    }
                };
                let ix = MlaIndexer {
                    pick: pick(x),
                    dim: x.head_dim,
                    q_b: 0,
                    k: 0,
                    k_norm: 0,
                    k_bias: 0,
                    weights: 0,
                    ape: 0,
                    gate: 0,
                    key,
                    q_in,
                    q_norm: 0,
                    q_bias: 0,
                    pos_scale: x.pos_scale,
                    scale_s: 0,
                    scale_b: 0,
                    groups,
                };
                Some(ix.at(s0 + base, iring))
            }
        };
        let after = s0 + base + indexer.as_ref().map_or(0, MlaIndexer::small_count);
        let head_gate = by_head.then_some(after);
        let scaled = after + by_head as usize;
        let sinks = k.sinks.then_some(scaled + 2 * k.pos_scale as usize);
        if k.window == Some(0) {
            return err("a latent attention with a window of no positions: a row reads itself at least");
        }
        // (ERNIE's parts: a window beside the picks, its small tensors after the sinks; a window alone stays the operation's own)
        let beside = parts && own_keys;
        let own = MlaParts {
            window: k.window.filter(|_| beside).unwrap_or(0),
            index_half: k.indexer.as_ref().is_some_and(|x| x.rope_style == Some(kinds::RopeStyle::Half)),
            gate: latent_gate.then_some(0),
            mix: if k.mix_whole { Some((0, 0, 0)) } else { (k.head_mix > 0).then_some((0, 0, k.head_mix)) },
        }
        .at(scaled + 2 * k.pos_scale as usize + k.sinks as usize);
        // (the shared key part's own norm before its rotary, dots3.note's: an RMS norm with a weight, rounded as transformers' bf16 one, of a layer that makes
        // its own latents and has a shared key part; its small tensor the operation's last)
        let k_rope_norm = match k.k_rope_norm {
            None => None,
            Some(n)
                if n.kind == kinds::NormKind::Rms
                    && n.weight == kinds::NormWeight::Plain
                    && n.rounding == kinds::Rounding::Twice
                    && k.rope_dim > 0
                    && borrowed.is_none() =>
            {
                Some((scaled + 2 * k.pos_scale as usize + k.sinks as usize + own.small_count(), n.eps))
            }
            Some(n) => {
                return err(format!(
                    "a latent attention's norm of its shared key part of {n:?} ({} channels, another layer's latents {}): the kernels take an RMS norm with a \
                     weight, rounded as transformers' bf16 one, of a shared key part of the layer's own",
                    k.rope_dim,
                    borrowed.is_some()
                ))
            }
        };
        let a = MlaOp {
            heads: k.heads,
            nope: k.nope,
            rope: k.rope_dim,
            v: k.v_dim,
            kv_rank: k.kv_lora,
            q_rank,
            input,
            q_b,
            o,
            q_norm: s0,
            kv_norm: (s0 + base).saturating_sub(2).max(s0),
            kv_b: s0 + base - 1,
            q_round: k.q_norm.rounding,
            gate,
            head_gate,
            scale: k.scale,
            eps: k.q_norm.eps,
            ring: borrowed.unwrap_or(ring),
            indexer,
            rot,
            lent,
            pos_scale: k.pos_scale.then_some((scaled, scaled + 1)),
            sinks,
            window: if beside { None } else { k.window },
            parts: own,
            q_raw: k.q_raw,
            q_gate,
            k_rope_norm,
        };
        a.check()?;
        Ok(a)
    }

    /// The small tensors of the latent: the q latent's norm, the key-value latent's norm and kv_b_proj; the last two where the queries are one product;
    /// kv_b_proj alone where the latents are another layer's.
    fn latent_small(&self) -> usize {
        match self.input {
            MlaIn::Fused { .. } | MlaIn::Apart { .. } => 3,
            MlaIn::Direct { .. } => 2,
            MlaIn::Borrowed { .. } => 1,
        }
    }

    /// The values a head has in the queries' product's row: its queries', and its gate's after them where the gate is there (`q_gate`).
    pub fn q_head(&self) -> usize {
        self.nope + self.rope + if self.q_gate { self.v } else { 0 }
    }

    /// The columns of the queries' product of the query latent: the latent's, twice where it reads the raw latent beside the normed one (`q_raw`); the
    /// row stride of the normed latents the operation keeps.
    pub fn q_in(&self) -> usize {
        self.q_rank * (1 + self.q_raw as usize)
    }

    /// Whether its latents are another layer's (`MlaIn::Borrowed`): it reads `ring` and writes none.
    pub fn borrowed(&self) -> bool {
        matches!(self.input, MlaIn::Borrowed { .. })
    }

    /// The small tensors the operation reads: the latent's (`latent_small`), an indexer's (`MlaIndexer::small_count`), the gate a head's, the two of
    /// the queries' scale by position, the sinks, and ERNIE's parts'.
    pub fn small_count(&self) -> usize {
        self.latent_small()
            + self.indexer.as_ref().map_or(0, MlaIndexer::small_count)
            + self.head_gate.is_some() as usize
            + 2 * self.pos_scale.is_some() as usize
            + self.sinks.is_some() as usize
            + self.parts.small_count()
            + self.k_rope_norm.is_some() as usize
    }

    /// The small tensors of ERNIE's parts it reads in fp32 (`MlaParts`: the heads' mix's factors), a bf16 one widened; its sinks are `read_f32`'s with every
    /// operation's.
    pub fn f32_small(&self) -> Vec<usize> {
        self.parts.mix.iter().flat_map(|&(u, v, _)| [u, v]).collect()
    }

    /// The small tensors it takes released in FP8 with fp32 block scales (the release's E4M3 codes in bf16 and their scales: `Part::scales`): kv_b_proj, and
    /// its indexer's products (its queries', keys', head weights' and a pooled indexer's gate), and the gate a head's.
    pub fn f8_small(&self) -> Vec<usize> {
        let ix = self.indexer.iter().flat_map(|x| [x.q_b, x.k, x.weights].into_iter().chain((x.pooled() && x.groups.is_none()).then_some(x.gate)));
        std::iter::once(self.kv_b).chain(ix).chain(self.head_gate).collect()
    }

    /// The matrices it multiplies by, in the order a loader holds them: a fused input product, q_b, o; or q_a, q_b, kv_a, o; or the queries' one product,
    /// kv_a, o; or, with another layer's latents, the queries' one product and o.
    pub fn mat_count(&self) -> usize {
        match self.input {
            MlaIn::Fused { .. } | MlaIn::Direct { .. } => 3,
            MlaIn::Apart { .. } => 4,
            MlaIn::Borrowed { .. } => 2,
        }
    }

    /// The same operation with its matrices from `m0` (`mat_count`'s order), its small tensors from `s0` (`MlaOp::of`'s order) and its rings from `ring`: a layer's
    /// place in its description. With another layer's latents it keeps reading that layer's ring, its own indexer's keys at `ring`.
    pub fn placed(&self, m0: usize, s0: usize, ring: usize) -> MlaOp {
        let (input, q_b, o) = match self.input {
            MlaIn::Fused { .. } => (MlaIn::Fused { w: m0 }, m0 + 1, m0 + 2),
            MlaIn::Apart { .. } => (MlaIn::Apart { q_a: m0, kv_a: m0 + 2 }, m0 + 1, m0 + 3),
            MlaIn::Direct { .. } => (MlaIn::Direct { kv_a: m0 + 1 }, m0, m0 + 2),
            MlaIn::Borrowed { from } => (MlaIn::Borrowed { from }, m0, m0 + 1),
        };
        let (own, iring) = match self.input {
            MlaIn::Borrowed { from } => (from, ring),
            _ => (ring, ring + 1),
        };
        let base = self.latent_small();
        let indexer = self.indexer.as_ref().map(|x| x.at(s0 + base, iring));
        let after = s0 + base + indexer.as_ref().map_or(0, MlaIndexer::small_count);
        let head_gate = self.head_gate.map(|_| after);
        let scaled = after + head_gate.is_some() as usize;
        let pos_scale = self.pos_scale.map(|_| (scaled, scaled + 1));
        let sinks = self.sinks.map(|_| scaled + 2 * pos_scale.is_some() as usize);
        let parts = self.parts.at(scaled + 2 * pos_scale.is_some() as usize + sinks.is_some() as usize);
        let k_rope_norm = self.k_rope_norm.map(|(_, eps)| (scaled + 2 * pos_scale.is_some() as usize + sinks.is_some() as usize + parts.small_count(), eps));
        let kv_norm = (s0 + base).saturating_sub(2).max(s0);
        MlaOp { input, q_b, o, q_norm: s0, kv_norm, kv_b: s0 + base - 1, ring: own, indexer, head_gate, pos_scale, sinks, parts, k_rope_norm, ..self.clone() }
    }

    /// Its caches as rings of the description: the latents' (none where they are another layer's: `Ring::latents`, of its window where it has one of its
    /// own), and an indexer's [key | gate score] a token; keys alone.
    pub fn rings(&self) -> Vec<super::Ring> {
        let latents = (!self.borrowed()).then(|| super::Ring::latents(self.kv_rank + self.rope, self.window.unwrap_or(0)));
        latents.into_iter().chain(self.indexer.as_ref().map(|x| super::Ring::keys(2 * x.dim, 1, 0))).collect()
    }

    /// The rings it reads or writes: the latents' (its own, or the layer's it borrows them of) and its indexer's keys'.
    pub fn ring_ids(&self) -> Vec<usize> {
        std::iter::once(self.ring).chain(self.indexer.as_ref().map(MlaIndexer::ring)).collect()
    }

    /// The shapes the kernels take, or why not.
    pub fn check(&self) -> Result<()> {
        let ks = self.kv_rank + self.rope;
        if self.nope == 0
            || self.nope > 256
            || self.kv_rank == 0
            || self.kv_rank > 1024
            || !self.kv_rank.is_multiple_of(64)
            || !ks.is_multiple_of(64)
            || self.q_rank > 8192
        {
            return err(format!(
                "latent attention of heads of {}, latents of {} + {} and a query latent of {}: the kernels take heads up to 256, latents of 64s up to 1,024 (with \
                 the shared part, in 64s) and a query latent up to 8,192",
                self.nope, self.kv_rank, self.rope, self.q_rank
            ));
        }
        if self.gate && !matches!(self.input, MlaIn::Fused { .. }) {
            return err("a latent attention's gate outside a fused input product");
        }
        if self.gate && self.head_gate.is_some() {
            return err("a latent attention with a gate a channel and a gate a head");
        }
        if self.q_gate && (self.gate || self.head_gate.is_some() || self.parts.gate.is_some()) {
            return err("a latent attention with a gate in its queries' product and another gate");
        }
        if (self.q_gate || self.q_raw) && self.q_rank == 0 {
            return err("a latent attention whose queries' product holds a gate or reads a raw latent, with no query latent");
        }
        // (an indexer's queries are a product of the normed query latent, which queries of one product do not have: theirs read the layer's input)
        let one = matches!(self.input, MlaIn::Direct { .. } | MlaIn::Borrowed { .. });
        let on_latent = self.indexer.as_ref().is_some_and(|x| x.q_in.is_none());
        if (self.q_rank == 0) != one || (self.q_rank == 0 && on_latent) {
            return err(format!(
                "a latent attention whose queries have a latent of {} in {:?}{}: queries of one product have none, and no indexer whose queries are its product",
                self.q_rank,
                self.input,
                if on_latent { ", with an indexer on the query latent" } else { "" }
            ));
        }
        if let Some(r) = self.rot {
            let ix = self.indexer.as_ref().map_or(0, |x| x.dim);
            if self.rope == 0 || self.rope % 2 != 0 || self.rope > 128 || r.index % 2 != 0 || r.index > self.rope || r.index > ix {
                return err(format!(
                    "a rotary of {} channels, {} of the indexer's {ix}: the kernels turn an even count up to 128, the indexer's no more than the attention's",
                    self.rope, r.index
                ));
            }
            // (the table's rows are the attention's pairs: an indexer turns as many or none)
            if r.index != 0 && r.index != self.rope {
                return err(format!("a latent attention: {}", MlaRot::NARROW_INDEX_NOT_RUN));
            }
        }
        if self.indexer.is_some() && self.lent.is_some() {
            return err("a latent attention with an indexer of its own and lent picks");
        }
        // (a window is every position's of a row with no picks: the attention reads the ring from the window's first position)
        if self.window.is_some() && self.pick().is_some() {
            return err(format!("a latent attention: {}", kinds::Mla::WINDOW_NOT_RUN));
        }
        // (ERNIE's: a window beside the picks of an indexer of its own of a key a token; the heads' mix of up to 64 heads at a rank up to 16, the kernel's)
        if self.parts.window > 0 && self.indexer.as_ref().is_none_or(|x| x.pooled() || x.groups.is_some()) {
            return err("a latent attention's window beside the picks of no indexer of its own of a key a token");
        }
        if self.parts.mix.is_some_and(|(_, _, r)| self.heads > 64 || r > 16) {
            return err(format!(
                "a mix of {} heads' outputs at rank {:?}: the kernel mixes up to 64 heads at a rank up to 16 (or held whole, rank 0)",
                self.heads,
                self.parts.mix.map(|m| m.2)
            ));
        }
        if self.parts.gate.is_some() && (self.gate || self.head_gate.is_some() || self.q_rank == 0) {
            return err("a latent attention's gate of the query latent beside another gate, or with no query latent");
        }
        // (the indexer's rotary in halves turns its attention's channels all: `NARROW_INDEX_NOT_RUN` above holds it to them)
        if self.parts.index_half && self.rot.is_none_or(|r| r.index != self.rope) {
            return err("a latent attention's indexer turning in halves, where it turns none of its attention's channels");
        }
        if let Some(x) = &self.indexer {
            let (p, kp) = (&x.pick, x.pick.ratio);
            if x.dim == 0 || x.dim > 256 || kp == 0 || kp > 8 || p.top_k == 0 {
                return err(format!(
                    "an indexer of channels {} picking {} groups of {kp} keys: the kernels take indexer channels up to 256 and groups up to 8 keys",
                    x.dim, p.top_k
                ));
            }
            // (the indexer's scores' dynamic shared memory must fit the 48 KiB a launch may take without an opt-in)
            if 4 * (p.heads * (x.dim + 1) + p.heads + 8 * x.dim) > 48 << 10 {
                return err(format!("an indexer of {} heads of {} channels: its scores' blocks need more than 48 KiB of shared memory", p.heads, x.dim));
            }
        }
        Ok(())
    }

    /// The tokens a row attends to at most where the indexer picks them: the best pools' and the incomplete last pool's (the query's own, whole or not,
    /// where it keeps its own: `IdxPick::own`), and a window's beside them (`MlaParts::window`); with none, the context.
    pub(crate) fn tmax(&self, ctx: usize) -> usize {
        match self.pick() {
            Some(p) => p.top_k * p.ratio + p.ratio - 1 + p.own as usize + self.parts.window,
            None => ctx,
        }
    }

    /// The pick its rows attend to: its indexer's, or the one it is lent (`lent`).
    fn pick(&self) -> Option<&IdxPick> {
        self.indexer.as_ref().map(|x| &x.pick).or(self.lent.as_ref())
    }

    /// The pools a row's scores hold at most at a context of `ctx`.
    fn pmax(&self, ctx: usize) -> usize {
        self.indexer.as_ref().map_or(0, |x| ctx / x.pick.ratio + 1)
    }

    /// Rows the attention takes at a time: with an indexer as many as the room for its scores and the latent outputs holds (GLM-5.3's engine's blocks of rows), else
    /// a sequence's rows at once (Kimi-K3's dense attention). A row's attention cuts its tokens into runs where a call has a few rows (`FEW`), so these blocks are
    /// what each family's engine took.
    fn rows_at_once(&self, ch: usize, ctx: usize) -> usize {
        if self.pick().is_none() {
            return ch;
        }
        // (a layer lent its picks scores nothing: its rows are bounded by the latent outputs' room alone)
        let scores = match self.pmax(ctx) {
            0 => usize::MAX,
            p => (SUB_SCORES / (p * 4)).max(1),
        };
        let sub = ch.min((SUB_OLAT / (self.heads * self.kv_rank * 4)).max(1)).min(scores);
        // (a development build's check can ask for more rows at a time, to see a long call's stages whole)
        crate::tune!("GLYD_ENGINE_MLA_ROWS").and_then(|v| v.parse::<usize>().ok()).map_or(sub, |v| v.clamp(1, ch))
    }
}

/// The refusal of a latent attention that attends to another layer's latents where that layer's ring is held in 12-bit pages: the layer that writes them
/// unpacks its sequence's pages into the one staging ring for itself, and no check has run a second reader of them.
pub const BORROWED_PAGES_NOT_RUN: &str = "a latent attention that attends to another layer's latents held in 12-bit pages, which the executor does not run yet";

/// kernels/mla.cu's kernels, each by its type (`crate::kt`).
pub(crate) struct KernMla {
    rows: RowKern,
    pos_scale: crate::kt::mla_pos_scale,
    scatter: crate::kt::scatter_rows,
    small: crate::kern::small_linear::SmallLinear,
    small_f8: crate::kt::small_linear_f8s,
    small_f32: crate::kt::small_linear_f32,
    absorb: crate::kt::mla_absorb,
    pool: crate::kt::idx_pool,
    score: Scores,
    score_bf16: crate::kt::idx_score_bf16,
    pick: crate::kt::idx_pick,
    blocks: crate::kt::idx_blocks,
    inside: crate::kt::idx_inside,
    attn: crate::kt::mla_attn,
    /// The attention in tiles, for the latents and on the GPUs that take it (src/kern/mla_tiles.rs), in place of `attn`.
    tiles: Option<crate::kern::mla_tiles::MlaTiles>,
    /// The shared memory a block of `attn` may take here (the GPU's most, opted in to at load).
    smem: u32,
    merge: crate::kt::mla_merge,
    expand: crate::kt::mla_expand_v,
    gate_head: crate::kt::mla_gate_head,
    /// a gate whose values are bf16 rows read at a stride a head, its sigmoid fp32 (`MlaOp::q_gate`, `Op::NormGate`)
    gate_in: crate::kt::mla_gate_in,
    /// the heads' mix (`Op::HeadMix`, `MlaParts::mix`)
    mix: crate::kt::head_mix,
    dense_cnt: crate::kt::mla_dense_cnt,
    rope: crate::kt::mla_rope,
    /// The pages a 12-bit latent ring unpacks for a sequence (`Dyn::kv12_latents`).
    pub(super) pages: crate::kt::ml_pages,
    /// Hunyuan's groups' products of each normed key by fp32 matrices (`IdxGroups`).
    small_w32: crate::kt::small_linear_w32,
}

impl KernMla {
    pub fn load(dev: &Dev) -> Result<KernMla> {
        // (the attention's tokens a pass, two words a token, are in shared memory: as much as the GPU gives a block)
        let (attn, smem) = (dev.typed::<crate::kt::mla_attn>()?, crate::kern::mla_smem(dev)?);
        attn.allow_smem(smem)?;
        Ok(KernMla {
            rows: RowKern::load(dev)?,
            pos_scale: dev.typed()?,
            scatter: dev.typed()?,
            small: crate::kern::small_linear::SmallLinear::load(dev)?,
            small_f8: dev.typed()?,
            small_f32: dev.typed()?,
            absorb: dev.typed()?,
            pool: dev.typed()?,
            score: Scores::load(dev)?,
            score_bf16: dev.typed()?,
            pick: dev.typed()?,
            blocks: dev.typed()?,
            inside: dev.typed()?,
            attn,
            tiles: crate::kern::mla_tiles::MlaTiles::load(dev)?,
            smem,
            merge: dev.typed()?,
            expand: dev.typed()?,
            gate_head: dev.typed()?,
            gate_in: dev.typed()?,
            mix: dev.typed()?,
            dense_cnt: dev.typed()?,
            rope: dev.typed()?,
            pages: dev.typed()?,
            small_w32: dev.typed()?,
        })
    }

    /// y [m, rows] = x [m, cols] (rows xs apart) W^T for a bf16 W (`w.0`), rows ys apart; where W is released in FP8, its values the E4M3 codes' and `w.1`
    /// their fp32 scales of 128 x 128 blocks, each value times its block's scale once (`small_linear_f8s`: the same grid and order of sums); 0: as it is.
    ///
    /// # Safety
    /// Live device buffers of those sizes, on the engine's stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn small_linear(
        &self,
        s: crate::ffi::Stream,
        x: u64,
        xs: usize,
        w: (u64, u64),
        y: u64,
        ys: usize,
        m: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let grid = [m as u32, (rows.max(1) as u32).div_ceil(8), 1];
        if w.1 != 0 {
            return launch!(self.small_f8, grid, [256, 1, 1], s; x, xs as i32, w.0, w.1, y, ys as i32, rows as i32, cols as i32);
        }
        self.small.run(s, x, xs as i32, w.0, y, ys as i32, m as u32, rows as i32, cols as i32)
    }

    /// `small_linear` into fp32 rows, its sums unrounded (kernels/mla.cu `small_linear_f32`, the same grid and order of sums): an indexer's head weights.
    ///
    /// # Safety
    /// Live device buffers of those sizes, y of fp32 rows, on the engine's stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn small_linear_f32(
        &self,
        s: crate::ffi::Stream,
        x: u64,
        xs: usize,
        w: (u64, u64),
        y: u64,
        ys: usize,
        m: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let grid = [m as u32, (rows.max(1) as u32).div_ceil(8), 1];
        launch!(self.small_f32, grid, [256, 1, 1], s; x, xs as i32, w.0, w.1, y, ys as i32, rows as i32, cols as i32)
    }

    /// `small_linear` by an fp32 W [rows, cols] (kernels/mla.cu `small_linear_w32`, the same grid and order of sums): Hunyuan's groups' products of each
    /// normed key (`IdxGroups`).
    ///
    /// # Safety
    /// Live device buffers of those sizes, W of fp32 values, on the engine's stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn small_linear_w32(&self, s: crate::ffi::Stream, x: u64, xs: usize, w: u64, y: u64, ys: usize, m: usize, rows: usize, cols: usize) -> Result<()> {
        let grid = [m as u32, (rows.max(1) as u32).div_ceil(8), 1];
        launch!(self.small_w32, grid, [256, 1, 1], s; x, xs as i32, w, y, ys as i32, rows as i32, cols as i32)
    }
}

/// The latent attentions' scratch, one for every layer, sized for the largest: the input products (`x`, a row as wide as the widest), the normed q latent, the
/// queries, the values' output, the indexer's key or gate product and its queries (bf16), its head weights (fp32, as the kind's reference holds them: a near
/// tie of the scores goes their way), a chunk's rows; for the rows the attention takes at a time
/// the absorbed queries and the latent outputs (fp32), the indexer's scores, the picked tokens and their counts, and a few rows' partial results; and where
/// an indexer's queries read the layer's input through a norm, a chunk's normed rows (`hn`, as wide as the model). Every one is sized over every latent
/// attention of the description (`most`), whose layers may differ in their shared key part, their latents' source and their indexers.
pub(crate) struct MlaRun {
    x: Buf,
    hn: Buf,
    qr: Buf,
    q: Buf,
    ov: Buf,
    ix: Buf,
    iq: Buf,
    wts: Buf,
    hg: Buf,
    qa: Buf,
    olat: Buf,
    scores: Buf,
    sel: Buf,
    cnt: Buf,
    part: Buf,
    /// Hunyuan's groups: each row's value and gate products of its normed key, side by side (bf16 [chunk, 2 dim]), before they are its ring's row.
    ik: Buf,
    /// ERNIE's gate of the query latent: each row's product, bf16, a value a channel of the heads' outputs.
    g: Buf,
}

impl MlaRun {
    /// The bytes one more row of a pass takes of this scratch for the attention `a`. None: it has an indexer or is lent its picks, whose room for a row grows with the context.
    pub(super) fn row_bytes(a: &MlaOp) -> Option<usize> {
        if a.indexer.is_some() || a.pick().is_some() {
            return None;
        }
        let latents = a.kv_rank + a.rope;
        Some(2 * (2 * a.q_in() + latents + a.heads * (a.q_head() + 2 * a.v)) + 4 * a.heads * (latents + a.kv_rank + 1))
    }

    /// The scratch of `d`'s latent attentions (`mats` its matrices) for chunks of `ch` rows at a context of `ctx`; None where it has none.
    pub fn new(d: &ModelDesc, mats: &[Mat], ch: usize, ctx: usize) -> Result<Option<MlaRun>> {
        let ops: Vec<&MlaOp> = d.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
        if ops.is_empty() {
            return Ok(None);
        }
        for a in &ops {
            a.check()?;
        }
        let most = |f: &dyn Fn(&MlaOp) -> usize| ops.iter().map(|a| f(a)).max().unwrap_or(0).max(1);
        let sub = most(&|a| a.rows_at_once(ch, ctx));
        let ix = |a: &MlaOp, f: &dyn Fn(&MlaIndexer) -> usize| a.indexer.as_ref().map_or(0, f);
        let x = most(&|a| match a.input {
            MlaIn::Fused { w } => mats[w].whole_rows(),
            MlaIn::Apart { q_a, kv_a } => mats[q_a].whole_rows().max(mats[kv_a].whole_rows()),
            MlaIn::Direct { kv_a } => mats[kv_a].whole_rows(),
            // (another layer's latents: no product of its own into x)
            MlaIn::Borrowed { .. } => 0,
        });
        let b = |n: usize| Buf::new(n.max(4));
        Ok(Some(MlaRun {
            x: b(ch * x * 2)?,
            hn: b(ch * most(&|a| if a.indexer.as_ref().is_some_and(|x| x.q_in.is_some()) { d.hidden } else { 0 }) * 2)?,
            // (the normed query latent, the raw one beside it where the queries' product reads both; the queries, a head's gate rows after its own
            // where they are in that product)
            qr: b(ch * most(&|a| a.q_in()) * 2)?,
            q: b(ch * most(&|a| a.heads * a.q_head()) * 2)?,
            ov: b(ch * most(&|a| a.heads * a.v) * 2)?,
            ix: b(ch * most(&|a| ix(a, &|x| x.dim)) * 2)?,
            iq: b(ch * most(&|a| ix(a, &|x| x.pick.heads * x.dim)) * 2)?,
            // (an indexer's head weights, and apart from them the product of a gate a head: fp32, a value a head each, `head_rooms`)
            wts: b(ch * head_rooms(&ops).0 * 4)?,
            hg: b(ch * head_rooms(&ops).1 * 4)?,
            qa: b(sub * most(&|a| a.heads * (a.kv_rank + a.rope)) * 4)?,
            olat: b(sub * most(&|a| a.heads * a.kv_rank) * 4)?,
            scores: b(sub * most(&|a| a.pmax(ctx)) * 4)?,
            // (every row's picks at its place in the pass, a chunk's: a layer whose indexer is shared reads the ones the layer before it left)
            sel: b(ch.max(sub) * most(&|a| if a.pick().is_some() { a.tmax(ctx) } else { 0 }) * 4)?,
            cnt: b(ch.max(sub) * 4)?,
            part: b(FEW as usize * most(&|a| a.heads * 8 * (a.kv_rank + 2)) * 4)?,
            ik: b(ch * most(&|a| ix(a, &|x| if x.groups.is_some() { 2 * x.dim } else { 0 })) * 2)?,
            // (the product of a gate of the query latent: bf16, a value a channel of the heads' outputs)
            g: b(ch * most(&|a| if a.parts.gate.is_some() { a.heads * a.v } else { 0 }) * 2)?,
        }))
    }
}

/// Each row's fp32 values of the two products of a layer's input a latent attention keeps apart, the most over `ops`: its indexer's head weights (`MlaRun::wts`,
/// the indexer's heads), which a pick trace reads after the operation (`Dyn::trace_pick`), and its gate a head's product (`MlaRun::hg`, the attention's
/// heads), written after the picks. One room for both (as it was) left a layer of both (dots3.note's indexed layers) traced with its gate's values for its
/// indexer's weights.
pub(crate) fn head_rooms(ops: &[&MlaOp]) -> (usize, usize) {
    let most = |f: &dyn Fn(&MlaOp) -> usize| ops.iter().map(|a| f(a)).max().unwrap_or(0);
    (most(&|a| a.indexer.as_ref().map_or(0, |x| x.pick.heads)), most(&|a| if a.head_gate.is_some() { a.heads } else { 0 }))
}

/// Where an indexer's pick reads and writes for `rows` rows: their queries (heads dim a row), head weights (heads a row, fp32 where `w32`, else bf16), the entries' keys (`keys`, a ring's through
/// `tab`, rows `stride` apart; row r's table at `tab` + r `ts` entries where a step's rows that decode each read their own sequence's, `rows::RowTabs`; 0: one table),
/// the rows' positions, the scores' room (`emax` a row), the picks (`sk` a row) and their counts.
pub(crate) struct PickAt {
    pub q: u64,
    pub w: u64,
    pub w32: bool,
    pub keys: u64,
    pub stride: usize,
    pub tab: u64,
    pub ts: usize,
    pub pos: u64,
    pub rows: usize,
    pub scores: u64,
    pub emax: usize,
    pub sel: u64,
    pub sk: usize,
    pub cnt: u64,
    /// The candidate blocks' room (`IdxPick::cand`): the rows' published blocks and their counts, the blocks' scores (`bmax` a row) and their counts.
    pub cand: CandAt,
}

/// One latent attention's indexer in a pass `Dyn::trace_picks` traced: its layer, each row's position and picks (the positions its query attends to, in order;
/// beside a window of the row's last `window` positions, `MlaParts::window`, the picks among the positions before it alone, the window's left out),
/// and the indexer's inputs as the GPU held them: each row's queries [heads dim] (bf16) and head weights' product [heads] (before heads^-0.5; fp32 where the GPU
/// holds it so, a latent attention's, else bf16), and the key of
/// each complete entry the pass's last row sees, in order (a pool's as pooled; a token's own where an entry is a token); and where a row picks inside a
/// candidate source's published blocks (`Cand::Inside`), the entries those blocks hold (`inside`, None: every entry it sees). What a check runs the reference's
/// choice on (`runtime::reference::mla::choose_among`) where the engine's picks are not the reference's own.
#[derive(Clone, Debug)]
pub struct PickTrace {
    pub layer: usize,
    /// The index head the picks are, where an indexer picks a list a head (the block-max indexer's, `picked::KeptRun`: its query a row and its keys are the
    /// head's, it has no weights); 0 for every other, whose heads pick as one.
    pub head: usize,
    pub pos: Vec<usize>,
    pub picks: Vec<Vec<usize>>,
    pub q: Vec<Vec<f32>>,
    pub w: Vec<Vec<f32>>,
    pub keys: Vec<Vec<f32>>,
    pub inside: Vec<Option<Vec<usize>>>,
    /// The window beside the picks of each row (`MlaParts::window`; 0: none): a row's candidates are its positions before its last `window` ones.
    pub window: usize,
}

/// Where a pick's candidate blocks are (`IdxPick::cand`; all 0 without them).
#[derive(Clone, Copy, Default)]
pub(crate) struct CandAt {
    pub blocks: u64,
    pub nblocks: u64,
    pub bsc: u64,
    pub bmax: usize,
    pub nent: u64,
}

impl Dyn {
    /// The sequences of a call's n rows: each one's first row, its rows, its keys' and values' room (its own, or the pools) and its slot (its block tables).
    pub(super) fn seq_parts(&self, n: usize) -> Vec<(usize, usize, u64, usize)> {
        if self.parts.is_empty() {
            vec![(0, n, self.kc.ptr, self.seq)]
        } else {
            self.parts.iter().map(|q| (q.row0, q.rows, q.kc, q.slot)).collect()
        }
    }

    /// Ring `ring`'s keys for a sequence whose room is `kc` (`seq_parts`), and its block table in the ring's group for the sequence in `slot` (0: none).
    pub(super) fn ring_at(&self, kc: u64, slot: usize, ring: usize) -> (u64, u64) {
        (kc + self.ring_off[ring].0, self.table_of(slot, ring))
    }

    /// `Dyn::trace_picks`' record of `op` of layer `l` on n rows, a latent attention with an indexer (`PickTrace`): each row's picks as the attention left them (`MlaRun`'s
    /// sel and cnt, which hold every row of a pass of one sequence whose rows the attention takes at once: `rows_at_once`), its queries and head weights (iq, wts)
    /// and the keys of the complete entries in the ring (unpaged); another pass is an error. `pos`: the rows' positions as the operation read them (a decode step's
    /// are in its own buffer, not the pass's start).
    pub(super) fn trace_pick(&self, p: &Part, l: usize, op: &Op, n: usize, pos: u64) -> Result<()> {
        let Op::Mla(a @ MlaOp { indexer: Some(ix), .. }) = op else { return Ok(()) };
        // (the model's passes, and a draft head's of the model (src/dynamic/head.rs), whose rings follow the model's)
        if !(std::ptr::eq(p, &self.big) || matches!(p.d.first, Op::MtpIn { .. })) || self.pick_trace.borrow().is_none() {
            return Ok(());
        }
        let (most, tab) = (a.rows_at_once(self.chunk, self.ctx), self.table_of(self.seq, ix.ring()));
        if n > most || !self.parts.is_empty() || tab != 0 {
            return err(format!(
                "layer {l}: picks traced on a pass of {n} rows of one sequence, at most {most}, its ring unpaged (this one: {} sequences, {})",
                self.parts.len().max(1),
                if tab != 0 { "paged" } else { "unpaged" }
            ));
        }
        let r = self.mla.as_ref().ok_or_else(|| Error("a latent attention in a model loaded without its buffers".into()))?;
        let (tmax, ih, id, kp) = (a.tmax(self.ctx), ix.pick.heads, ix.dim, ix.pick.ratio);
        let (mut cnt, mut sel, mut q, mut w, mut at) = (vec![0i32; n], vec![0i32; n * tmax], vec![0u16; n * ih * id], vec![0f32; n * ih], vec![0i32; n]);
        self.dev.sync()?;
        // SAFETY: the n positions the operation read (a buffer of the pass's), into host memory of n of them; the stream is synchronized after.
        unsafe { crate::dev::copy_d2h_async(at.as_mut_ptr() as *mut _, pos, n * 4, self.dev.stream)? };
        self.dev.sync()?;
        if at.iter().any(|&x| x < 0) || at.windows(2).any(|w| w[1] != w[0] + 1) {
            return err(format!("layer {l}: picks traced on rows at positions {at:?}, where a pass's rows are one sequence's in order"));
        }
        // (the ring's rows of the complete entries the last row sees: [key | gate score] a token, a pool's key in its last token's row)
        let last = at.last().map_or(0, |&x| x as usize);
        let entries = (last + 1) / kp;
        let mut ring = vec![0u16; entries * kp * 2 * id];
        r.cnt.read(0, &mut cnt)?;
        // (each row's picks alone: the rest of a row of sel is never written)
        for (t, &c) in cnt.iter().enumerate() {
            let c = (c.max(0) as usize).min(tmax);
            r.sel.read(t * tmax * 4, &mut sel[t * tmax..][..c])?;
        }
        r.iq.read(0, &mut q)?;
        r.wts.read(0, &mut w)?;
        self.kc.read(self.ring_off[ix.ring()].0 as usize, &mut ring)?;
        let f = |v: &[u16]| v.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>();
        let mut picks = Vec::with_capacity(n);
        for (t, &c) in cnt.iter().enumerate() {
            let got = &sel[t * tmax..][..(c.max(0) as usize).min(tmax)];
            if c < 0 || c as usize > tmax || got.iter().any(|&e| e < 0) {
                return err(format!("layer {l} row {t}: {c} picks of at most {tmax}, or one below 0"));
            }
            // (a window beside the picks: its tokens, the row's last, after them, each the one it is; the picks alone are the indexer's)
            let (pos, last) = (at[t] as usize, a.parts.window.min(at[t] as usize + 1));
            let (own, window) = got.split_at(got.len().saturating_sub(last));
            if window.len() != last || window.iter().zip(pos + 1 - last..=pos).any(|(&e, p)| e as usize != p) {
                return err(format!("layer {l} row {t} at {pos}: picks {got:?}, where its window's {last} positions follow the indexer's picks"));
            }
            picks.push(own.iter().map(|&e| e as usize).collect());
        }
        let rec = PickTrace {
            layer: l,
            head: 0,
            pos: at.iter().map(|&x| x as usize).collect(),
            window: a.parts.window,
            inside: vec![None; picks.len()],
            picks,
            q: q.chunks(ih * id).map(f).collect(),
            w: w.chunks(ih).map(<[f32]>::to_vec).collect(),
            keys: (0..entries).map(|j| f(&ring[(j * kp + kp - 1) * 2 * id..][..id])).collect(),
        };
        if let Some(t) = self.pick_trace.borrow_mut().as_mut() {
            t.push(rec);
        }
        Ok(())
    }

    /// An indexer's pick (`IdxPick`) for `at.rows` rows: the entries' scores in its arithmetic, then the best of each row (kernels/mla.cu `idx_pick`).
    ///
    /// # Safety
    /// `at`'s buffers live and of the sizes its fields give.
    pub(super) unsafe fn idx_pick(&self, x: &IdxPick, at: &PickAt) -> Result<()> {
        self.idx_pick_in(x, at, 0)
    }

    /// `idx_pick` beside a window of each row's last `win` tokens (`MlaParts::window`; 0: none): the pick among the tokens before it, the window's after the picks.
    ///
    /// # Safety
    /// As `idx_pick`.
    pub(super) unsafe fn idx_pick_in(&self, x: &IdxPick, at: &PickAt, win: usize) -> Result<()> {
        let (s, k, n) = (self.dev.stream, &self.km, at.rows as u32);
        match x.score {
            IdxScore::F32 { dim, scale } => {
                // (a pool's key in its last token's row of a ring, or a row a pool; the head weights a row's, or the same ones for every row where unweighted)
                let (pstep, poff) = if matches!(x.keys, IdxKeys::Pools(_)) { (1, 0) } else { (x.ratio, x.ratio - 1) };
                k.score.run(
                    s,
                    &Ask {
                        q: at.q,
                        w: at.w,
                        wsr: if x.weighted { x.heads } else { 0 },
                        w32: at.w32,
                        keys: at.keys,
                        stride: at.stride,
                        pstep,
                        poff,
                        tab: at.tab,
                        ts: at.ts,
                        pos: at.pos,
                        scores: at.scores,
                        emax: at.emax,
                        rows: at.rows,
                        heads: x.heads,
                        dim,
                        ratio: x.ratio,
                        top_k: x.top_k,
                        scale,
                        wscale: x.wscale,
                    },
                )?;
            }
            IdxScore::Release => {
                // (the queries and weights, then idx_score_bf16's warps' terms: at most 64 heads)
                let smem = (x.heads * 129 * 4 + 8 * 64 * 4) as u32;
                launch!(k.score_bf16, [n, blocks(at.rows, at.emax.div_ceil(8)) as u32, 1], [256, 1, 1], smem smem, s;
                    at.q, at.w, x.wscale, at.keys, at.tab, at.ts as i64, at.pos, at.scores, x.heads as i32, x.ratio as i32, at.emax as i32)?;
            }
        }
        // (the candidate source: the best blocks of its scores published; an index source after it: its scores outside them out of its candidates)
        let c = &at.cand;
        match x.cand {
            Some(Cand::Publish { block, top }) => {
                launch!(k.blocks, [n, 1, 1], [256, 1, 1], s; at.scores, at.emax as i32, at.pos, x.ratio as i32, block as i32, c.bsc, c.bmax as i32, c.nent)?;
                let (smem, room) = held_keys(c.bmax);
                launch!(k.pick, [n, 1, 1], [1024, 1, 1], smem smem, s; c.bsc, c.bmax as i32, at.pos, 1i32, top as i32, 1i32, 0i32, c.blocks, top as i32, c.nblocks, c.nent, 0i32, 0i32, 0i32, room)?;
            }
            Some(Cand::Inside { block, top }) => {
                launch!(k.inside, [n, 1, 1], [256, 1, 1], s; at.scores, at.emax as i32, at.pos, x.ratio as i32, block as i32, c.blocks, top as i32, c.nblocks)?;
            }
            None => {}
        }
        let masked = matches!(x.cand, Some(Cand::Inside { .. })) as i32;
        let expand = if x.expand { x.ratio } else { 1 } as i32;
        let (smem, room) = held_keys(at.emax);
        launch!(k.pick, [n, 1, 1], [1024, 1, 1], smem smem, s; at.scores, at.emax as i32, at.pos, x.ratio as i32, x.top_k as i32, expand, x.tail as i32, at.sel, at.sk as i32, at.cnt, 0u64, masked, x.own as i32, win as i32, room)
    }

    /// `Op::Mla` (of part `p`) on n rows at positions `pos`: the input products, the q latent's norm and q's product; each sequence's key-value latents normed into its
    /// cache; with an indexer its queries, head weights, keys and gate scores (into its cache) and the pools the call completes; then for each sequence, the rows
    /// the attention takes at a time, the absorbed queries, the indexer's pick or every position, the attention over the latents and the values; the gate and o.
    /// A pass's first rows that decode, a token of a sequence each (`Dyn::lead`), take each of these at once, each row through its own block tables (`rows::RowTabs`):
    /// each row's kernels and sums are its own sequence's pass's on its one token (the attention cut into runs as a decode row's is, `FEW` rows a launch). Not where the
    /// latents' ring is in 12-bit pages: each sequence's pages are unpacked into the one staging ring by itself. Layer `l`'s: each row's pick is kept where a check
    /// traces each row's choices (`trace_row_picked`).
    pub(super) unsafe fn mla(&self, p: &Part, l: usize, a: &MlaOp, n: usize, pos: u64) -> Result<()> {
        let r = self.mla.as_ref().ok_or_else(|| Error("a latent attention in a model loaded without its buffers".into()))?;
        let (s, k) = (self.dev.stream, &self.km);
        let (nh, kr, ks, qw, nr) = (a.heads, a.kv_rank, a.kv_rank + a.rope, a.nope + a.rope, n as u32);
        // (a head's values in the queries' rows, its gate's after its queries' where the gate is in that product; the normed latents' row stride, the raw
        // latent beside each where the product reads both)
        let (qh, qs) = (a.q_head(), a.q_in());
        let h = p.slot(Slot::H);
        // (12-bit pages: a row of the call to its staging row, `pw` wide, the channels past the latent's zero; then the rows into their pages)
        let staged = self.pages12(p, a.ring).map(|rp| (rp.shape.heads * rp.shape.channels, self.lossless.as_ref().expect("pages").rows_k.ptr));
        // (another layer's latents: read from that layer's ring, which its operation wrote for these rows earlier in the pass; none written here)
        let borrowed = a.borrowed();
        if borrowed && staged.is_some() {
            return err(BORROWED_PAGES_NOT_RUN);
        }
        // (the rows that decode taken at once, and the pass's other sequences, each by itself)
        let lead = if staged.is_some() || self.parts.is_empty() { 0 } else { self.lead.get() };
        let seqs: Vec<(usize, usize, u64, usize)> = self.seq_parts(n).into_iter().skip(lead).collect();
        let lr = lead as u32;
        // the q latent (and, fused, the gate and the key-value latent) product, its norm, q
        let x = r.x.ptr;
        // (the row stride of the product q's latent is in; none where the queries are one product of the layer's input)
        let q_row = match a.input {
            MlaIn::Fused { w } => p.mats[w].whole_rows(),
            MlaIn::Apart { q_a, .. } => p.mats[q_a].whole_rows(),
            MlaIn::Direct { .. } | MlaIn::Borrowed { .. } => 0,
        };
        if let MlaIn::Fused { w: q_at } | MlaIn::Apart { q_a: q_at, .. } = a.input {
            self.lin(&p.mats[q_at], h, n, x)?;
            self.mark("latent attention: q latent product")?;
            let qn = p.small[a.q_norm].ptr;
            if a.q_round == kinds::Rounding::Twice {
                k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x, q_row as i32), qn, (r.qr.ptr, qs as i32), nr, a.q_rank as i32, a.eps).threads(512))?;
            } else {
                k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x, q_row as i32), qn, (r.qr.ptr, qs as i32), nr, a.q_rank as i32, a.eps).threads(256))?;
            }
            // (the raw latent beside its normed one, row by row: the queries' product reads both, the normed first)
            if a.q_raw {
                launch!(k.scatter, [nr, 1, 1], [256, 1, 1], s; x, q_row as i32, r.qr.ptr + (a.q_rank * 2) as u64, qs as i32, 0u64, 0u64, 0i64, a.q_rank as i32)?;
            }
            self.lin(&p.mats[a.q_b], r.qr.ptr, n, r.q.ptr)?;
        } else {
            // (queries of one product: no latent, no norm)
            self.lin(&p.mats[a.q_b], h, n, r.q.ptr)?;
        }
        // (a rotary: each head's rope channels, after its nope ones, turned at the row's position)
        if let Some(rt) = a.rot {
            self.mla_rope(p, r.q.ptr, nh * qh, (nh, qh), a.nope, pos, rt.table, a.rope / 2, n, false)?;
        }
        // (the queries' scale by position, after the rotary: every channel of head h times s[h] ln(pos + 1) + b[h])
        if let Some((ss, sb)) = a.pos_scale {
            launch!(k.pos_scale, [nr, nh as u32, 1], [256, 1, 1], s; r.q.ptr, (nh * qh) as i32, qh as i32, qw as i32, pos, p.small[ss].ptr, p.small[sb].ptr)?;
        }
        self.mark("latent attention: q")?;
        // the key-value latent normed into the cache, the shared key part after it
        let (kv, kv_row) = match a.input {
            MlaIn::Fused { w } => (x + ((a.q_rank + if a.gate { nh * a.v } else { 0 }) * 2) as u64, p.mats[w].whole_rows()),
            MlaIn::Apart { kv_a, .. } | MlaIn::Direct { kv_a } => {
                self.lin(&p.mats[kv_a], h, n, x)?;
                (x, p.mats[kv_a].whole_rows())
            }
            MlaIn::Borrowed { .. } => (0, 0),
        };
        // (the shared key part normed by its own weight in place first, dots3.note's: each row's last `rope` columns of the product)
        if let Some((w, eps)) = a.k_rope_norm.filter(|_| !borrowed) {
            let at = kv + (kr * 2) as u64;
            k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (at, kv_row as i32), p.small[w].ptr, (at, kv_row as i32), nr, a.rope as i32, eps).threads(256))?;
        }
        // (a rotary: the shared key part, after the latent, turned at the row's position before it is cached)
        if let Some(rt) = a.rot.filter(|_| !borrowed) {
            self.mla_rope(p, kv, kv_row, (1, 0), kr, pos, rt.table, a.rope / 2, n, false)?;
        }
        if let Some((pw, rows)) = staged.filter(|x| x.0 > ks) {
            crate::dev::memset_async(rows, 0, n * pw * 2, s)?;
        }
        if lead > 0 && !borrowed {
            let (lat, tab, ts) = self.lead_ring(a.ring);
            k.rows.run(
                s,
                &Rows::norm(lists::NORM_ROUNDED, (kv, kv_row as i32), p.small[a.kv_norm].ptr, (lat, ks as i32), lr, kr as i32, a.eps)
                    .threads(256)
                    .placed(pos, tab, ts),
            )?;
            if a.rope > 0 {
                launch!(k.scatter, [lr, 1, 1], [256, 1, 1], s; kv + (kr * 2) as u64, kv_row as i32, lat + (kr * 2) as u64, ks as i32, pos, tab, ts as i64, a.rope as i32)?;
            }
        }
        for &(r0, m, kc, slot) in seqs.iter().filter(|_| !borrowed) {
            let (xr, p0, mr) = (kv + (r0 * kv_row * 2) as u64, pos + (r0 * 4) as u64, m as u32);
            let (lat, tab, ys, at) = match staged {
                Some((pw, rows)) => (rows + (r0 * pw * 2) as u64, 0, pw, 0),
                None => {
                    let (lat, tab) = self.ring_at(kc, slot, a.ring);
                    (lat, tab, ks, p0)
                }
            };
            k.rows.run(
                s,
                &Rows::norm(lists::NORM_ROUNDED, (xr, kv_row as i32), p.small[a.kv_norm].ptr, (lat, ys as i32), mr, kr as i32, a.eps)
                    .threads(256)
                    .placed(at, tab, 0),
            )?;
            if a.rope > 0 {
                launch!(k.scatter, [mr, 1, 1], [256, 1, 1], s; xr + (kr * 2) as u64, kv_row as i32, lat + (kr * 2) as u64, ys as i32, at, tab, 0i64, a.rope as i32)?;
            }
        }
        if staged.is_some() {
            self.kv12_write(a.ring, n)?;
        }
        self.mark("latent attention: the latents into the cache")?;
        // the indexer: queries and head weights for the rows, keys and gate scores into its cache, the pools the rows complete keyed
        if let Some(ix) = &a.indexer {
            let (ih, id, kp, hid) = (ix.pick.heads, ix.dim, ix.pick.ratio, p.d.hidden);
            let sm = |i: usize| p.small[i].ptr;
            // (a product's matrix and its block scales where it is released in FP8)
            let wt = |i: usize| (p.small[i].ptr, p.scales(i));
            let ir = ix.ring();
            match ix.q_in {
                // (its queries of the layer's input: through nn.LayerNorm with its bias into the normed rows, then the queries' product)
                Some(eps) => {
                    k.rows.run(s, &Rows::layer_norm((h, hid as i32), (sm(ix.q_norm), sm(ix.q_bias)), (r.hn.ptr, hid as i32), nr, hid as i32, eps))?;
                    k.small_linear(s, r.hn.ptr, hid, wt(ix.q_b), r.iq.ptr, ih * id, n, ih * id, hid)?;
                }
                None => k.small_linear(s, r.qr.ptr, qs, wt(ix.q_b), r.iq.ptr, ih * id, n, ih * id, a.q_rank)?,
            }
            // (its queries' scale by position, before their rotary: every channel of head h times s[h] ln(pos + 1) + b[h])
            if ix.pos_scale {
                launch!(k.pos_scale, [nr, ih as u32, 1], [256, 1, 1], s; r.iq.ptr, (ih * id) as i32, id as i32, id as i32, pos, sm(ix.scale_s), sm(ix.scale_b))?;
            }
            k.small_linear(s, h, hid, wt(ix.k), r.ix.ptr, id, n, id, hid)?;
            // (a rotary of the indexer's: each query head's first channels, and each key's after its norm, turned at the row's position: the keys normed in
            // place, turned, then into the cache. Hunyuan's groups: each query head's trailing channels, and each group's key's as it is pooled)
            let turn = a.rot.filter(|rt| rt.index > 0 && ix.groups.is_none());
            let trailing = a.rot.filter(|rt| rt.index > 0 && ix.groups.is_some());
            if let Some(rt) = trailing {
                self.mla_rope(p, r.iq.ptr, ih * id, (ih, id), id - rt.index, pos, rt.table, rt.index / 2, n, false)?;
            }
            if let Some(rt) = turn {
                // (the channels turned: a head's first, or its trailing ones, `MlaRot::tail`)
                let off = if rt.tail { id - rt.index } else { 0 };
                self.mla_rope(p, r.iq.ptr, ih * id, (ih, id), off, pos, rt.table, rt.index / 2, n, a.parts.index_half)?;
                match ix.key {
                    KeyNorm::Layer(eps) => k.rows.run(
                        s,
                        &Rows::layer_norm((r.ix.ptr, id as i32), (sm(ix.k_norm), sm(ix.k_bias)), (r.ix.ptr, id as i32), nr, id as i32, eps).threads(128),
                    )?,
                    KeyNorm::Rms(eps) => k.rows.run(
                        s,
                        &Rows::norm(lists::NORM_ROUNDED, (r.ix.ptr, id as i32), sm(ix.k_norm), (r.ix.ptr, id as i32), nr, id as i32, eps).threads(256),
                    )?,
                }
                self.mla_rope(p, r.ix.ptr, id, (1, 0), off, pos, rt.table, rt.index / 2, n, a.parts.index_half)?;
            }
            // (each token's key normed into its cache's row, as the kind's form says: a LayerNorm with its bias, or the weighted RMS norm; the rows that decode at once,
            // each through its own table, then each other sequence's rows)
            let lead_keys = (lead > 0).then(|| self.lead_ring(ir));
            let keyed = lead_keys.map(|(ring, tab, ts)| (0usize, lead, ring, tab, ts)).into_iter().chain(seqs.iter().map(|&(r0, m, kc, slot)| {
                let (ring, tab) = self.ring_at(kc, slot, ir);
                (r0, m, ring, tab, 0)
            }));
            if let Some(g) = ix.groups {
                // (Hunyuan's groups: each row's key normed in place, its value and gate products side by side, then each into its row of the ring)
                let KeyNorm::Rms(eps) = ix.key else { return err("a latent attention's indexer of groups whose keys are not RMS-normed") };
                k.rows
                    .run(s, &Rows::norm(lists::NORM_ROUNDED, (r.ix.ptr, id as i32), sm(ix.k_norm), (r.ix.ptr, id as i32), nr, id as i32, eps).threads(256))?;
                k.small_linear_w32(s, r.ix.ptr, id, sm(g.value), r.ik.ptr, 2 * id, n, id, id)?;
                k.small_linear_w32(s, r.ix.ptr, id, sm(ix.gate), r.ik.ptr + (id * 2) as u64, 2 * id, n, id, id)?;
                for (r0, m, ring, tab, ts) in keyed.clone() {
                    launch!(k.scatter, [m as u32, 1, 1], [256, 1, 1], s; r.ik.ptr + (r0 * 2 * id * 2) as u64, (2 * id) as i32, ring, (2 * id) as i32, pos + (r0 * 4) as u64, tab, ts as i64, (2 * id) as i32)?;
                }
            }
            for (r0, m, ring, tab, ts) in keyed.clone().filter(|_| ix.groups.is_none()) {
                let (x, at) = (r.ix.ptr + (r0 * id * 2) as u64, pos + (r0 * 4) as u64);
                if turn.is_some() {
                    launch!(k.scatter, [m as u32, 1, 1], [256, 1, 1], s; x, id as i32, ring, (2 * id) as i32, at, tab, ts as i64, id as i32)?;
                    continue;
                }
                match ix.key {
                    KeyNorm::Layer(eps) => k.rows.run(
                        s,
                        &Rows::layer_norm((x, id as i32), (sm(ix.k_norm), sm(ix.k_bias)), (ring, (2 * id) as i32), m as u32, id as i32, eps)
                            .threads(128)
                            .placed(at, tab, ts),
                    )?,
                    KeyNorm::Rms(eps) => k.rows.run(
                        s,
                        &Rows::norm(lists::NORM_ROUNDED, (x, id as i32), sm(ix.k_norm), (ring, (2 * id) as i32), m as u32, id as i32, eps)
                            .threads(256)
                            .placed(at, tab, ts),
                    )?,
                }
            }
            // (pools: each token's gate scores beside its key, then the keys of the pools these rows complete; a key a token is its entry's as it is. A row that decodes
            // completes its pool alone, a call of one row: grid y its rows)
            if ix.pooled() && ix.groups.is_none() {
                k.small_linear(s, h, hid, wt(ix.gate), r.ix.ptr, id, n, id, hid)?;
                for (r0, m, ring, tab, ts) in keyed.clone() {
                    launch!(k.scatter, [m as u32, 1, 1], [256, 1, 1], s; r.ix.ptr + (r0 * id * 2) as u64, id as i32, ring + (id * 2) as u64, (2 * id) as i32, pos + (r0 * 4) as u64, tab, ts as i64, id as i32)?;
                }
            }
            k.small_linear_f32(s, h, hid, wt(ix.weights), r.wts.ptr, ih, n, ih, hid)?;
            if ix.pooled() {
                // (Hunyuan's groups: the position term fp32, the pool normed and its trailing channels turned by the attention's rotary table)
                let (apef, nw, geps) = ix.groups.map_or((0, 0, 0.0), |g| (sm(ix.ape), sm(g.norm), g.eps));
                let (cs, sn, roff, pairs) = match trailing {
                    Some(rt) => {
                        let (cs, sn) = self
                            .ropes
                            .get(rt.table)
                            .ok_or_else(|| Error(format!("a latent attention's rotary table {}, of {}", rt.table, self.ropes.len())))?;
                        (cs.ptr, sn.ptr, (id - rt.index) as i32, (rt.index / 2) as i32)
                    }
                    None => (0, 0, 0, 0),
                };
                for (r0, m, ring, tab, ts) in keyed {
                    // (the rows that decode (their tables `ts` apart): a call of one row each, grid y; a sequence's rows: one call)
                    let (w2, (calls, rows)) = ((2 * id) as i32, if ts > 0 { (1, m) } else { (m, 1) });
                    launch!(k.pool, [(calls as u32).div_ceil(kp as u32) + 1, rows as u32, 1], [128, 1, 1], s;
                        ring, w2, ring + (id * 2) as u64, w2, sm(ix.ape), ring, w2, kp as i32, kp as i32 - 1, tab, ts as i64, pos + (r0 * 4) as u64, calls as i32, id as i32, kp as i32,
                        apef, nw, geps, cs, sn, roff, pairs)?;
                }
            }
            self.mark("latent attention: the indexer's products and pools")?;
        }
        // the attention, a block of rows at a time
        let (sub, tmax, pmax) = (a.rows_at_once(self.chunk, self.ctx), a.tmax(self.ctx), a.pmax(self.ctx));
        // (kv_b_proj, and its fp32 block scales where it is released in FP8: each value times its block's scale once, kernels/mla.cu)
        let (wkv, wsc) = (p.small[a.kv_b].ptr, p.scales(a.kv_b));
        // (the rows of the pass from `r0`, m of them: their absorbed queries, the indexer's picks (its keys through `itab`, `its` apart) or every position, the attention over the
        // latents `lat` (rows `ls` apart, through `tab`; row j of them through the table `ts` entries on, where they are rows that decode), the values)
        let block = |r0: usize, m: usize, (lat, ls): (u64, usize), (tab, ts): (u64, usize), (keys, itab, its): (u64, u64, usize)| -> Result<()> {
            let p0 = pos + (r0 * 4) as u64;
            // (the rows' picks and counts at their rows' places in the pass: a layer whose indexer is shared reads the ones the latent attention before it left)
            let (sel_at, cnt_at) = (r.sel.ptr + (r0 * tmax * 4) as u64, r.cnt.ptr + (r0 * 4) as u64);
            launch!(k.absorb, [nh as u32, (m as u32).div_ceil(8), 1], [256, 1, 1], s;
                r.q.ptr + (r0 * nh * qh * 2) as u64, (nh * qh) as i32, qh as i32, wkv, wsc, r.qa.ptr, m as i32, nh as i32, a.nope as i32, a.v as i32, kr as i32, ks as i32)?;
            let sel = match &a.indexer {
                Some(ix) => {
                    let (ih, id) = (ix.pick.heads, ix.dim);
                    let at = PickAt {
                        q: r.iq.ptr + (r0 * ih * id * 2) as u64,
                        w: r.wts.ptr + (r0 * ih * 4) as u64,
                        w32: true,
                        keys,
                        stride: 2 * id,
                        tab: itab,
                        ts: its,
                        pos: p0,
                        rows: m,
                        scores: r.scores.ptr,
                        emax: pmax,
                        sel: sel_at,
                        sk: tmax,
                        cnt: cnt_at,
                        cand: CandAt::default(),
                    };
                    self.idx_pick_in(&ix.pick, &at, a.parts.window)?;
                    // (the scores' room holds this block of rows alone: each block's picks kept before the next)
                    self.trace_row_picked(p, l, &ix.pick, &at, (n, r0), (true, a.parts.window))?;
                    sel_at
                }
                None if a.lent.is_some() => sel_at,
                None => {
                    launch!(k.dense_cnt, [(m as u32).div_ceil(256), 1, 1], [256, 1, 1], s; p0, cnt_at, m as i32)?;
                    0
                }
            };
            self.mla_attn(p, r, (lat, ls), (tab, ts), (sel, cnt_at), tmax, a, m)?;
            launch!(k.expand, [nh as u32, (m as u32).div_ceil(4), 1], [256, 1, 1], smem (4 * kr * 4) as u32, s;
                r.olat.ptr, wkv, wsc, r.ov.ptr + (r0 * nh * a.v * 2) as u64, m as i32, nh as i32, a.nope as i32, a.v as i32, kr as i32)
        };
        if lead > 0 {
            // (the rows that decode, `FEW` at a time: each row's attention cut into runs as a decode row's of its own sequence is)
            let ((lat, tab, ts), keys) = (self.lead_ring(a.ring), a.indexer.as_ref().map_or((0, 0, 0), |ix| self.lead_ring(ix.ring())));
            for r0 in (0..lead).step_by(sub.min(FEW as usize)) {
                let m = sub.min(FEW as usize).min(lead - r0);
                block(r0, m, (lat, ks), (super::rows::tab_at(tab, ts, r0), ts), (keys.0, super::rows::tab_at(keys.1, keys.2, r0), keys.2))?;
            }
        }
        // (12-bit pages: each sequence's rows' positions end here at most: its part's, or the selected sequence's from its length or the pass's start; a step's graph
        // being captured, the context)
        let ends: Vec<usize> = match (self.capturing.get(), self.parts.is_empty()) {
            (true, _) => vec![self.ctx; seqs.len()],
            (false, true) => vec![self.start.get().max(self.n) + n],
            (false, false) => self.parts.iter().skip(lead).map(|q| q.start + q.rows).collect(),
        };
        for (&(first, rows, kc, slot), &end) in seqs.iter().zip(&ends) {
            let (lat, tab, ls) = match staged {
                Some((pw, _)) => (self.kv12_latents(a.ring, slot, pos + ((first + rows - 1) * 4) as u64, end.div_ceil(16))?, 0, pw),
                None => {
                    let (lat, tab) = self.ring_at(kc, slot, a.ring);
                    (lat, tab, ks)
                }
            };
            let (keys, itab) = a.indexer.as_ref().map_or((0, 0), |ix| self.ring_at(kc, slot, ix.ring()));
            let mut r0 = first;
            while r0 < first + rows {
                let m = sub.min(first + rows - r0);
                block(r0, m, (lat, ls), (tab, 0), (keys, itab, 0))?;
                r0 += m;
            }
        }
        self.mark("latent attention: attention")?;
        // (ERNIE's: the heads' outputs mixed over the head axis, then gated by the sigmoid of the normed query latent's product)
        if let Some((u, v, rank)) = a.parts.mix {
            let w = a.v;
            launch!(self.km.mix, [(w as u32).div_ceil(256), nr, 1], [256, 1, 1], s;
                r.ov.ptr, p.small[u].ptr, p.small[v].ptr, nh as i32, rank as i32, w as i32, nh as i32, 0i64, (nh * w) as i64, w as i32, n as i32)?;
        }
        if let Some(g) = a.parts.gate {
            let w = nh * a.v;
            k.small_linear(s, r.qr.ptr, qs, (p.small[g].ptr, p.scales(g)), r.g.ptr, w, n, w, a.q_rank)?;
            k.rows.run(s, &Rows::sigmoid_gate(r.ov.ptr, (r.g.ptr, w as i32), nr, w as i32))?;
        }
        if a.gate {
            let w = nh * a.v;
            k.rows.run(s, &Rows::sigmoid_gate(r.ov.ptr, (x + (a.q_rank * 2) as u64, q_row as i32), nr, w as i32))?;
        }
        if a.q_gate {
            // (the gate in the queries' product: head h's v values after its queries' in its row of q, which the rotary and the scale by position left
            // as the product made them; the sigmoid fp32, the product rounded once)
            let w = nh * a.v;
            launch!(k.gate_in, [((n * w) as u32).div_ceil(256), 1, 1], [256, 1, 1], s;
                r.ov.ptr, r.q.ptr, (nh * qh) as i32, qh as i32, qw as i32, nh as i32, a.v as i32, n as i32)?;
        }
        if let Some(g) = a.head_gate {
            // (a gate a head: its product of the layer's input in fp32, a value a head (its block scales where it is released in FP8), into a room of its
            // own, the indexer's head weights left as the picks read them (a pick trace reads them after the operation); then every channel of a head's
            // output times its sigmoid)
            let hid = p.d.hidden;
            k.small_linear_f32(s, h, hid, (p.small[g].ptr, p.scales(g)), r.hg.ptr, nh, n, nh, hid)?;
            launch!(k.gate_head, [((n * nh * a.v) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; r.ov.ptr, r.hg.ptr, nh as i32, a.v as i32, n as i32)?;
        }
        self.lin(&p.mats[a.o], r.ov.ptr, n, p.slot(Slot::O))?;
        self.mark("latent attention: o product")
    }

    /// `Op::NormGate` on n rows of `x` (the model's width, normed already): each row times the sigmoid of `up` (silu(`down` row)), the two small bf16
    /// matrices [rank, hidden] and [hidden, rank]; the low rank in Mid and the gate's values in Hq, each product rounded as the kernel makes it, the SiLU
    /// rounded, the sigmoid fp32 and the row's product with it rounded once (`reference::norm::gated`'s roundings).
    pub(super) unsafe fn norm_gate(&self, p: &Part, x: Slot, (down, up): (usize, usize), rank: usize, n: usize) -> Result<()> {
        let (hid, s, k) = (p.d.hidden, self.dev.stream, &self.km);
        if rank == 0 || p.d.width(x) < hid || p.d.width(Slot::Mid) < rank || p.d.width(Slot::Hq) < hid {
            return err(format!(
                "a gated norm of rank {rank} on rows of {hid}: slots of {} (the rows), {} (the low rank) and {} (the gate)",
                p.d.width(x),
                p.d.width(Slot::Mid),
                p.d.width(Slot::Hq)
            ));
        }
        let (h, mid, g) = (p.slot(x), p.slot(Slot::Mid), p.slot(Slot::Hq));
        k.small_linear(s, h, hid, (p.small[down].ptr, 0), mid, rank, n, rank, hid)?;
        k.rows.run(s, &Rows::new(lists::SILU, n as u32, rank as i32).slot(0, mid, rank as i32))?;
        k.small_linear(s, mid, rank, (p.small[up].ptr, 0), g, hid, n, hid, rank)?;
        launch!(k.gate_in, [((n * hid) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; h, g, hid as i32, 0i32, 0i32, 1i32, hid as i32, n as i32)?;
        self.mark("norm: gate")
    }

    /// `Op::HeadMix` on n rows of Att: `heads` heads of `width` channels, `hpg` a group in the grouped low rank's order, mixed at `rank` by the small U and V.
    pub(super) unsafe fn head_mix(&self, p: &Part, (u, v): (usize, usize), (heads, rank, width, hpg): (usize, usize, usize, usize), n: usize) -> Result<()> {
        if heads == 0 || heads > 64 || rank > 16 || hpg == 0 || !heads.is_multiple_of(hpg) || p.d.width(Slot::Att) < heads * width {
            return err(format!(
                "a mix of {heads} heads of {width} at rank {rank}, {hpg} a group: the kernel mixes up to 64 heads at a rank up to 16 (or held whole, rank 0), in Att of {}",
                p.d.width(Slot::Att)
            ));
        }
        let (gs, rs) = ((n * hpg * width) as i64, (hpg * width) as i64);
        launch!(self.km.mix, [(width as u32).div_ceil(256), n as u32, 1], [256, 1, 1], self.dev.stream;
            p.slot(Slot::Att), p.small[u].ptr, p.small[v].ptr, heads as i32, rank as i32, width as i32, hpg as i32, gs, rs, width as i32, n as i32)?;
        self.mark("attention: heads' mix")
    }

    /// `Op::SigmoidGate` on n rows of `w` values, packed in x and in g as the products that wrote them left them: x times the sigmoid of g. The slots may be
    /// wider (ERNIE's M is the MLP's too).
    pub(super) unsafe fn sigmoid_gate(&self, p: &Part, x: Slot, g: Slot, w: usize, n: usize) -> Result<()> {
        let (xw, gw) = (p.d.width(x), p.d.width(g));
        if w == 0 || xw < w || gw < w {
            return err(format!("a gate of {w} values on rows of {w}: slots of {gw} and {xw}"));
        }
        self.km.rows.run(self.dev.stream, &Rows::sigmoid_gate(p.slot(x), (p.slot(g), w as i32), n as u32, w as i32))?;
        self.mark("attention: gate")
    }

    /// `mla_rope` (kernels/mla.cu) on n rows of x (rows xs apart) at the rows' positions `pos`: `heads` heads `hs` apart, `pairs` interleaved pairs from channel
    /// `off` (where `half`, channels j and j + pairs), by the description's rotary table `t`; where part `p` reads images with M-RoPE, each pair at its axis's position.
    #[allow(clippy::too_many_arguments)]
    unsafe fn mla_rope(
        &self,
        p: &Part,
        x: u64,
        xs: usize,
        (heads, hs): (usize, usize),
        off: usize,
        pos: u64,
        t: usize,
        pairs: usize,
        n: usize,
        half: bool,
    ) -> Result<()> {
        let (cs, sn) = self.ropes.get(t).ok_or_else(|| Error(format!("a latent attention's rotary table {t}, of {}", self.ropes.len())))?;
        // (a model that reads images with M-RoPE, Hy4's: each pair at the position its axis says, `Images`)
        let (rpos, rax) = self.rope3(p);
        launch!(self.km.rope, [n as u32, heads.max(1) as u32, 1], [pairs.next_multiple_of(32) as u32, 1, 1], self.dev.stream;
            x, xs as i32, hs as i32, off as i32, pos, cs.ptr, sn.ptr, pairs as i32, half as i32, rpos, rax)
    }

    /// olat [m, heads, kv_rank] fp32: each row's and head's softmax attention over the tokens the counts (and picks, `sel`; 0: every position up to the row's) give,
    /// of the latents `lat.0` (rows `lat.1` apart: the ring's, through `tab`, or a 12-bit ring's pages unpacked, position p at row p). A few rows (at most `FEW`) cut
    /// their tokens into 8 runs over blocks and merge them; more rows are parallel enough by themselves.
    /// The operation's sinks (part `p`'s small tensor, fp32 a head) join each softmax, and its window is the positions a row with no picks reads.
    #[allow(clippy::too_many_arguments)]
    unsafe fn mla_attn(
        &self,
        p: &Part,
        r: &MlaRun,
        lat: (u64, usize),
        (tab, ts): (u64, usize),
        (sel, cnt): (u64, u64),
        tmax: usize,
        a: &MlaOp,
        m: usize,
    ) -> Result<()> {
        let (s, k) = (self.dev.stream, &self.km);
        let (nh, kr, ks) = (a.heads as i32, a.kv_rank as i32, (a.kv_rank + a.rope) as i32);
        let splits: i32 = if m as u32 <= FEW { 8 } else { 1 };
        let tmax = tmax as i32;
        // (a block's tokens a tile at a time: as many as its shared memory holds, two words a token besides the query's KS)
        let mut tile = ((tmax + splits - 1) / splits).min(crate::kern::mla_positions(k.smem, ks) as i32).max(1);
        if tile < 64 && tile < (tmax + splits - 1) / splits {
            return err(format!("latent attention with scores over {ks} channels: {} bytes of shared memory a block hold too few tokens a pass", k.smem));
        }
        // (a development build's GLYD_MLA_TILE: smaller tiles, the passes of a long context on a short one)
        if let Some(t) = crate::tune!("GLYD_MLA_TILE").and_then(|v| v.parse::<i32>().ok()).filter(|&t| t > 0) {
            tile = tile.min(t);
        }
        let smem = ((ks + 2 * tile) * 4) as u32;
        let (sinks, window) = (a.sinks.map_or(0, |i| p.small[i].ptr), a.window.map_or(0, |w| w.min(i32::MAX as usize) as i32));
        // (the heads together in tiles where the GPU and the latents have that; rows whose sums are to be exact keep the kernel of a head a block)
        let ask = crate::kern::mla_tiles::Ask {
            qa: r.qa.ptr,
            lat,
            tab: (tab, ts),
            sel,
            cnt,
            olat: r.olat.ptr,
            part: r.part.ptr,
            tmax,
            rows: m as i32,
            heads: nh,
            widths: (kr, ks),
            scale: a.scale,
            splits,
            sinks,
            window,
        };
        self.read_named(
            || format!("attention of {nh} heads over latents of {kr} and {ks}"),
            m,
            || {
                let taken = match k.tiles.as_ref().filter(|_| !self.even_sums()) {
                    Some(tiles) => tiles.launch(s, &ask)?,
                    None => false,
                };
                if !taken {
                    launch!(k.attn, [nh as u32, m as u32, splits as u32], [256, 1, 1], smem smem, s;
                        r.qa.ptr, lat.0, lat.1 as i32, tab, ts as i64, sel, cnt, r.olat.ptr, r.part.ptr, tmax, nh, kr, ks, a.scale, splits, tile, sinks, window)?;
                }
                if splits > 1 {
                    launch!(k.merge, [nh as u32, m as u32, 1], [256, 1, 1], s; r.part.ptr, r.olat.ptr, nh, kr, splits, sinks)?;
                }
                Ok(())
            },
        )
    }
}

/// The latents' rings of `layers` as their windows keep them (`MlaOp::rings`: a ring of a layer with a window of its own, the window's blocks where paged),
/// each made whole where another latent attention reads it too with another window or none (a layer that attends to another's latents, `MlaIn::Borrowed`):
/// a ring is a window's only where every operation that reads it reads that window alone.
pub(super) fn windowed_rings(layers: &[Vec<Op>], rings: &mut [super::Ring]) {
    for a in layers.iter().flatten().filter_map(|op| if let Op::Mla(a) = op { Some(a) } else { None }) {
        if let Some(r) = rings.get_mut(a.ring).filter(|r| r.by_position && r.window > 0 && a.window != Some(r.window)) {
            r.window = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first position whose row may leave a token out: with pools of 4 and 2 of them kept, position 10 sees two whole pools and the three tokens after them and reads all
    /// eleven, position 11 completes a third pool and has to choose. Asked only of picks read as their tokens with the open pool's after them: candidates of another pick, a
    /// row's own group kept, blocks read as entries, and the picks that are masks have no such position.
    #[test]
    fn a_row_reads_every_token_until_its_whole_pools_are_more_than_the_pick_keeps() {
        let x = IdxPick {
            heads: 4,
            ratio: 4,
            top_k: 2,
            expand: true,
            tail: true,
            wscale: 1.0,
            score: IdxScore::F32 { dim: 128, scale: 1.0 },
            keys: IdxKeys::Pools(2),
            weighted: false,
            cand: None,
            own: false,
        };
        assert_eq!(x.whole_below(), Some(11));
        // (kernels/mla.cu `idx_pick`'s own count: a row at `pos` has (pos + 1) / ratio whole pools and keeps them all where they are at most top_k)
        for (ratio, top_k) in [(1usize, 3usize), (2, 4), (4, 2), (4, 512), (8, 5)] {
            let whole = IdxPick { ratio, top_k, ..x.clone() }.whole_below().unwrap();
            assert!((0..whole).all(|pos| (pos + 1) / ratio <= top_k) && (whole + 1) / ratio > top_k, "pools of {ratio}, {top_k} kept: {whole}");
        }
        for y in [
            IdxPick { expand: false, ..x.clone() },
            IdxPick { tail: false, ..x.clone() },
            IdxPick { own: true, ..x.clone() },
            IdxPick { cand: Some(Cand::Inside { block: 4, top: 2 }), ..x.clone() },
            IdxPick { keys: IdxKeys::Entries(2), ..x.clone() },
            IdxPick { keys: IdxKeys::Ring(2), ..x.clone() },
        ] {
            assert_eq!(y.whole_below(), None, "{y:?}");
        }
    }

    /// dots3.note's indexed layers have an indexer and a gate a head: the gate's product, written after the picks, has a room of its own, and the indexer's
    /// head weights' room (which a pick trace reads after the operation) holds the indexer's heads alone. Its sliding layers' gate and its indexed layers'
    /// indexer size the two rooms apart; one room for both left the GPU's kindcheck judging the gate's values as the indexer's weights (whole units apart).
    #[test]
    fn a_gate_a_head_beside_an_indexer_keeps_out_of_the_indexers_weights() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/dots3_tiny_manifest.json")).unwrap()).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = crate::dynamic::lower::latent_moe(&kinds, vec![2], 4096, &crate::dynamic::Stage::whole(4)).unwrap_or_else(|e| panic!("{}", e.msg));
        let ops: Vec<&MlaOp> = d.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
        let both: Vec<&&MlaOp> = ops.iter().filter(|a| a.indexer.is_some() && a.head_gate.is_some()).collect();
        assert_eq!(both.len(), 2, "the indexed layers: an indexer and a gate a head each");
        // (the indexer's 4 heads and the gate's 4 heads of the indexed layers, the sliding layers' gate of 2: each room its own kind's most)
        assert_eq!(head_rooms(&ops), (4, 4));
        let gate_only: Vec<&MlaOp> = ops.iter().copied().filter(|a| a.indexer.is_none()).collect();
        assert_eq!(head_rooms(&gate_only), (0, 2), "a gate with no indexer leaves the weights' room empty");
    }
    use crate::runtime::kinds::{Indexer, Norm, OutGate};

    fn kind(rope: usize, gate: bool, indexer: bool) -> kinds::Mla {
        kinds::Mla {
            heads: 4,
            q_lora: Some(128),
            kv_lora: 128,
            nope: 64,
            rope_dim: rope,
            v_dim: 64,
            rope: None,
            q_norm: Norm::rms(1e-6),
            kv_norm: Norm::rms(1e-6),
            gate: gate.then_some(OutGate { act: kinds::Act::Sigmoid, from: kinds::GateFrom::Own, norm: None }),
            scale: ((64 + rope) as f32).powf(-0.5),
            absorbed: true,
            indexer: indexer.then_some(Indexer {
                heads: 4,
                head_dim: 32,
                top_k: 8,
                block: 4,
                shared: false,
                form: crate::runtime::kinds::IndexForm::LAYER_KEYS,
                rope: 0,
                rope_style: None,
                q_in: None,
                pos_scale: false,
                rope_tail: false,
                key_eps_other: None,
            }),
            head_mix: 0,
            mix_whole: false,
            sinks: false,
            window: None,
            pos_scale: false,
            kv_from: None,
            rope_learned: false,
            q_raw: false,
            lora_scales: None,
            k_rope_norm: None,
            kept: false,
        }
    }

    /// A.X-K2's forms lower to the operation: the gate's rows in the queries' product (`GateFrom::InQuery`: a head's values in a row of that product its
    /// queries' and its gate's, no small tensor and no matrix more) and that product of the normed and the raw latent side by side (`Mla::q_raw`: twice
    /// the latent's columns, the row stride of the normed latents the operation keeps); each on its own too, and placed elsewhere as they are. A gate in
    /// the queries' product that is no sigmoid, has a norm, or is of a layer with no query latent, is refused; so is a raw latent with none.
    #[test]
    fn the_queries_product_of_two_latents_with_the_gates_rows_lowers_to_the_operation() {
        let gate = |act| Some(OutGate { act, from: kinds::GateFrom::InQuery, norm: None });
        let k = kinds::Mla { gate: gate(kinds::Act::Sigmoid), q_raw: true, ..kind(64, false, true) };
        let a = MlaOp::of(&k, MlaIn::Apart { q_a: 1, kv_a: 3 }, 2, 4, 20, 6, true, None).unwrap();
        let plain = MlaOp::of(&kind(64, false, true), MlaIn::Apart { q_a: 1, kv_a: 3 }, 2, 4, 20, 6, true, None).unwrap();
        assert_eq!((a.q_gate, a.q_raw, a.gate, a.head_gate, a.parts.gate), (true, true, false, None, None));
        assert_eq!((a.q_head(), a.q_in(), plain.q_head(), plain.q_in()), (64 + 64 + 64, 2 * 128, 64 + 64, 128));
        assert_eq!((a.small_count(), a.mat_count(), a.f8_small()), (plain.small_count(), plain.mat_count(), plain.f8_small()));
        assert_eq!(a, MlaOp { q_gate: true, q_raw: true, ..plain.clone() });
        let moved = a.placed(40, 50, 9);
        assert_eq!((moved.q_gate, moved.q_raw, moved.q_b), (true, true, 41));
        let only_gate = MlaOp::of(&kinds::Mla { q_raw: false, ..k.clone() }, MlaIn::Fused { w: 0 }, 1, 2, 20, 6, true, None).unwrap();
        assert_eq!((only_gate.q_gate, only_gate.q_raw, only_gate.q_head(), only_gate.q_in()), (true, false, 192, 128));
        let only_raw = MlaOp::of(&kinds::Mla { gate: None, ..k.clone() }, MlaIn::Apart { q_a: 1, kv_a: 3 }, 2, 4, 20, 6, true, None).unwrap();
        assert_eq!((only_raw.q_gate, only_raw.q_raw, only_raw.q_head(), only_raw.q_in()), (false, true, 128, 256));
        let e = |k: &kinds::Mla, input: MlaIn| MlaOp::of(k, input, 2, 4, 20, 6, true, None).map(|_| ()).unwrap_err().msg;
        let apart = MlaIn::Apart { q_a: 1, kv_a: 3 };
        assert!(e(&kinds::Mla { gate: gate(kinds::Act::Silu), ..k.clone() }, apart).contains("in the queries' product"));
        let normed = Some(OutGate { norm: Some(Norm::rms_bare(1e-6)), ..gate(kinds::Act::Sigmoid).unwrap() });
        assert!(e(&kinds::Mla { gate: normed, ..k.clone() }, apart).contains("in the queries' product"));
        let none = kinds::Mla { q_lora: None, indexer: None, ..k.clone() };
        assert!(e(&none, MlaIn::Direct { kv_a: 1 }).contains("query latent"));
        assert!(e(&kinds::Mla { gate: None, ..none }, MlaIn::Direct { kv_a: 1 }).contains("no latent"));
        // (the checks hold an operation made by hand to the same)
        assert!(MlaOp { gate: true, input: MlaIn::Fused { w: 0 }, ..a.clone() }.check().is_err());
        assert!(MlaOp { q_rank: 0, input: MlaIn::Direct { kv_a: 1 }, indexer: None, ..a }.check().is_err());
    }

    /// ERNIE's latent layers' parts (`MlaOp::with_parts`): a window beside the picks of an indexer of a key a token, the indexer's rotary in halves, the
    /// gate of the query latent and the heads' mix are each refused by name by `MlaOp::of` and taken here, their small tensors after every other of the
    /// operation's (the sinks, which are its own, the last of those) in the order gate, U, V, where it is placed elsewhere too; the mix's read in fp32; the
    /// window is in the room a row's picks take. A window beside a pooled indexer stays refused, a rotary pairing of another style too; a window with no
    /// indexer is the operation's own.
    #[test]
    fn ernies_parts_are_taken_where_asked_and_refused_elsewhere() {
        let rope = Some(kinds::Rope { style: kinds::RopeStyle::Interleaved, ..kinds::Rope::plain(1e4, 64) });
        let mut k = kind(64, false, true);
        k.rope = rope.clone();
        let ix = k.indexer.as_mut().unwrap();
        (ix.block, ix.head_dim, ix.rope, ix.rope_style) = (1, 64, 64, Some(kinds::RopeStyle::Half));
        let k = kinds::Mla {
            gate: Some(OutGate { act: kinds::Act::Sigmoid, from: kinds::GateFrom::Latent, norm: None }),
            head_mix: 1,
            mix_whole: false,
            sinks: true,
            window: Some(16),
            ..k
        };
        let input = MlaIn::Apart { q_a: 0, kv_a: 2 };
        let e = MlaOp::of(&k, input, 1, 3, 10, 0, false, Some(0)).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(kinds::HEAD_MIX_NOT_RUN), "{e}");
        let op = MlaOp::with_parts(&k, input, 1, 3, 10, 0, false, Some(0)).unwrap_or_else(|e| panic!("{}", e.msg));
        // (the latent's three, the indexer's five (a LayerNorm's bias among them), the sinks, then the gate, U and V)
        assert_eq!(op.small_count(), 3 + 5 + 1 + 3);
        assert_eq!(
            (op.sinks, op.parts.gate, op.parts.mix, op.parts.window, op.parts.index_half, op.window),
            (Some(18), Some(19), Some((20, 21, 1)), 16, true, None)
        );
        assert_eq!(op.f32_small(), [20, 21]);
        assert!(!op.gate && op.head_gate.is_none());
        assert_eq!(op.tmax(1024), 8 + 16);
        let moved = op.placed(0, 40, 2);
        assert_eq!((moved.sinks, moved.parts.gate, moved.parts.mix), (Some(48), Some(49), Some((50, 51, 1))));
        // (a window beside a pooled indexer; a rotary of another pairing than the halves'; a window with no indexer, the operation's own)
        let mut pooled = k.clone();
        pooled.indexer.as_mut().unwrap().block = 4;
        assert!(MlaOp::with_parts(&pooled, input, 1, 3, 10, 0, false, Some(0)).unwrap_err().msg.contains(kinds::Mla::WINDOW_NOT_RUN));
        let mut other = k.clone();
        other.indexer.as_mut().unwrap().rope_style = Some(kinds::RopeStyle::Interleaved);
        assert!(MlaOp::with_parts(&other, input, 1, 3, 10, 0, false, Some(0)).unwrap_err().msg.contains(kinds::Indexer::ROPE_STYLE_NOT_RUN));
        let bare = MlaOp::with_parts(&kinds::Mla { indexer: None, ..k.clone() }, input, 1, 3, 10, 0, false, Some(0)).unwrap();
        assert_eq!((bare.window, bare.parts.window), (Some(16), 0));
        // (no part: the operation `of` makes)
        let plain = kind(64, false, true);
        let k0 = kinds::Mla { rope, ..plain };
        assert_eq!(MlaOp::with_parts(&k0, input, 1, 3, 10, 0, false, Some(0)).unwrap(), MlaOp::of(&k0, input, 1, 3, 10, 0, false, Some(0)).unwrap());
    }

    /// Kimi-K3's and GLM-5.3-Flash's descriptions (their releases' configs) keep their latents, and GLM-5.3's indexer keys, in rings of keys alone that every latent
    /// attention reads through a block table: they are paged as every attention's keys and values are. So are DeepSeek-V4's window and compressed entries.
    #[test]
    fn the_latent_caches_are_paged_rings() {
        let fixture = |f: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
        let h: serde_json::Value = serde_json::from_str(&fixture("headers/Kimi-K3.json")).unwrap();
        let kc = crate::kimi::ConfigKimi::parse(h["config"].as_str().unwrap(), "Kimi-K3", None).unwrap();
        let kimi = super::super::kimi::describe(&kc, &super::super::Stage::whole(kc.layers), &vec![(true, true); kc.layers], false).unwrap();
        let gc = crate::glm::ConfigGlm::parse(&fixture("glm5_next_config.json"), "GLM-5.3-Flash", None).unwrap();
        let glm = super::super::glm::describe(&gc, &super::super::Stage::whole(gc.layers)).unwrap();
        for (d, latents, width, indexer) in [(&kimi, 24, 512 + 64, None), (&glm, 11, 512, Some(2 * 128))] {
            let ops: Vec<&MlaOp> = d.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
            assert_eq!(ops.len(), latents, "{}", d.family);
            assert_eq!(d.rings.len(), latents * (1 + indexer.is_some() as usize), "{}", d.family);
            for a in ops {
                let r = &d.rings[a.ring];
                assert_eq!((r.d, r.nk, r.window, r.values), (width, 1, 0, false), "{}", d.family);
                if let Some(w) = indexer {
                    let r = &d.rings[a.ring + 1];
                    assert_eq!((r.d, r.values, a.indexer.as_ref().map(|x| x.pick.keys)), (w, false, Some(IdxKeys::Ring(a.ring + 1))));
                }
            }
            assert!(super::super::rows::pages_all(d), "{}", d.family);
        }
        // (DeepSeek-V4: its window is a ring of keys alone, its keys its values; its compressed entries, the attention's and the indexer's, rings of an entry a row
        // (`Ring::entries`), so paged; its states are its compressors' open windows alone; its indexer's pick every indexer's, over its entries' ring)
        let v4h: serde_json::Value = serde_json::from_str(&fixture("headers/DeepSeek-V4-Flash-0731.json")).unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(v4h["config"].as_str().unwrap()).unwrap()).unwrap();
        let vo = super::super::deepseek_v4::V4Opts { exact8: true, f8_min: 16 << 20, ostack: true, sim: true, ctx: 4096 };
        let v4 = super::super::lower_comp::lower(&kinds, vec![1], 1 << 20, &super::super::Stage::whole(43), &vo).unwrap().0;
        assert!(v4.rings.iter().all(|r| !r.values) && super::super::rows::pages_all(&v4));
        let ratios: std::collections::BTreeSet<usize> = v4.rings.iter().map(|r| r.ratio).collect();
        assert_eq!(ratios.into_iter().collect::<Vec<_>>(), vec![1, 4, 128]);
        for op in v4.layers.iter().flatten() {
            match *op {
                Op::Compress { cache, d, ratio, state, .. } => {
                    let r = &v4.rings[cache];
                    assert_eq!((r.d, r.ratio, r.window, r.values), (d, ratio, 0, false));
                    // (the open windows' rows and scores, fp32: twice the ratio's rows of twice the width where they overlap)
                    let coff = 1 + (ratio == 4) as usize;
                    assert_eq!((v4.states[state], v4.states[state + 1]), (coff * ratio * coff * d * 4, coff * ratio * coff * d * 4));
                }
                Op::CompAttn { ring, cache, ratio, .. } => {
                    assert_eq!((v4.rings[ring].ratio, cache.map(|c| v4.rings[c].ratio)), (1, (ratio > 0).then_some(ratio)));
                }
                _ => {}
            }
        }
        let picks: Vec<&IdxPick> = v4.layers.iter().flatten().filter_map(|o| if let Op::IdxPick(x) = o { Some(x) } else { None }).collect();
        assert!(
            !picks.is_empty()
                && picks.iter().all(|x| x.score == IdxScore::Release
                    && !x.expand
                    && matches!(x.keys, IdxKeys::Entries(r) if v4.rings[r].ratio == 4 && v4.rings[r].d == 128))
        );
    }

    /// The scores' factor is the releases' own, to the bit: each latent attention the description builder reads from Kimi-K3's and GLM-5.3-Flash's released configs has
    /// 1 / sqrt(nope + rope) (GLM-5.3's rope part is 0: nope^-0.5), and the operation takes the kind's factor as it is.
    #[test]
    fn the_scores_factor_is_the_releases() {
        use crate::runtime::kinds::{Body, Mixer};
        let fixture = |f: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(format!("{}/tests/fixtures/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap()
        };
        let kimi: serde_json::Value = serde_json::from_str(fixture("headers/Kimi-K3.json")["config"].as_str().unwrap()).unwrap();
        for (name, cfg, width) in [("Kimi-K3", kimi, 128 + 64), ("GLM-5.3-Flash", fixture("glm5_next_config.json"), 256)] {
            let tc = cfg.get("text_config").unwrap_or(&cfg);
            assert_eq!(tc["qk_nope_head_dim"].as_u64().unwrap() + tc["qk_rope_head_dim"].as_u64().unwrap(), width, "{name}");
            let d = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            let mlas: Vec<&kinds::Mla> = d
                .desc
                .blocks
                .iter()
                .filter_map(|b| match &b.body {
                    Body::Mixer(Mixer::Mla(m)) => Some(m),
                    _ => None,
                })
                .collect();
            assert!(!mlas.is_empty(), "{name}: no latent attention described");
            for m in mlas {
                assert_eq!(m.scale.to_bits(), (1.0 / (width as f32).sqrt()).to_bits(), "{name}: {}", m.scale);
            }
        }
        let k = kind(64, true, false);
        assert_eq!(MlaOp::of(&k, MlaIn::Fused { w: 5 }, 6, 7, 10, 2, false, None).unwrap().scale.to_bits(), k.scale.to_bits());
    }

    /// The kind's parameters land where the kernels read them: a fused product with its gate (Kimi-K3), two products and an indexer (GLM-5.3) whose small tensors
    /// follow the latent's three and whose cache is the next ring; what the kernels do not take is refused.
    #[test]
    fn the_kind_lowers_to_the_operation() {
        let twice = Norm { rounding: kinds::Rounding::Twice, ..Norm::rms(1e-6) };
        let k = MlaOp::of(&kinds::Mla { q_norm: twice, ..kind(64, true, false) }, MlaIn::Fused { w: 5 }, 6, 7, 10, 2, false, None).unwrap();
        assert_eq!((k.gate, k.q_norm, k.kv_norm, k.kv_b, k.small_count(), k.rope, k.q_rank), (true, 10, 11, 12, 3, 64, 128));
        // (the q latent's norm: KimiRMSNorm's rounding is the kind's, which picks its kernel; GLM-5.3's kind gives its norm in f32)
        assert_eq!(k.q_round, kinds::Rounding::Twice);
        let twice_not = kind(0, false, true).q_norm.rounding;
        let g = MlaOp::of(&kind(0, false, true), MlaIn::Apart { q_a: 1, kv_a: 2 }, 3, 4, 20, 6, true, None).unwrap();
        let x = g.indexer.as_ref().unwrap();
        assert_eq!((x.q_b, x.gate, x.pick.top_k, x.pick.keys, g.small_count(), g.q_round), (23, 29, 2, IdxKeys::Ring(7), 10, twice_not));
        assert_eq!((g.tmax(1024), g.pmax(1024), g.rows_at_once(64, 1024)), (2 * 4 + 3, 257, 64));
        // (a key a token, RMS-normed: no bias, no pooling tensors; its four small tensors follow the latent's three. LayerNorm-ed: its bias too)
        let per_token = |key: Norm| {
            let ix = Indexer { block: 1, top_k: 8, form: kinds::IndexForm::Gated { key }, ..kind(0, false, true).indexer.unwrap() };
            MlaOp::of(&kinds::Mla { indexer: Some(ix), ..kind(0, false, false) }, MlaIn::Fused { w: 0 }, 1, 2, 20, 6, false, None).unwrap()
        };
        let r = per_token(Norm::rms(1e-5));
        let x = r.indexer.as_ref().unwrap();
        assert_eq!(
            (x.key, x.pooled(), x.q_b, x.k, x.k_norm, x.weights, r.small_count(), x.pick.ratio, x.pick.top_k),
            (KeyNorm::Rms(1e-5), false, 23, 24, 25, 26, 7, 1, 8)
        );
        let l = per_token(Norm { kind: kinds::NormKind::Layer, ..Norm::rms(1e-5) });
        let x = l.indexer.as_ref().unwrap();
        assert_eq!((x.key, x.k_bias, x.weights, l.small_count()), (KeyNorm::Layer(1e-5), 26, 27, 8));
        // (a pooled indexer placed elsewhere keeps its order; the form of GLM-5.3's is the LayerNorm at 1e-6)
        let moved = g.placed(40, 50, 9);
        let x = moved.indexer.as_ref().unwrap();
        assert_eq!((x.key, x.q_b, x.k_bias, x.weights, x.ape, x.gate, x.pick.keys), (KeyNorm::Layer(1e-6), 53, 56, 57, 58, 59, IdxKeys::Ring(10)));
        // (an RMS norm whose weight is (1 + w), and the mean-pooled form, are not the latent attention's indexer's)
        let odd = |form| Indexer { form, ..kind(0, false, true).indexer.unwrap() };
        for form in [kinds::IndexForm::Gated { key: Norm::rms_plus_one(1e-6) }, kinds::IndexForm::Mean { norm: Norm::rms(1e-6) }] {
            assert!(
                MlaOp::of(&kinds::Mla { indexer: Some(odd(form)), ..kind(0, false, false) }, MlaIn::Apart { q_a: 1, kv_a: 2 }, 3, 4, 0, 0, true, None).is_err()
            );
        }
        // (an indexer beside a shared key part, not rotated: the attention's scores are over the latent and the shared part of the tokens it picks)
        let both = MlaOp::of(&kind(64, false, true), MlaIn::Fused { w: 0 }, 1, 2, 0, 0, false, None).unwrap();
        assert_eq!((both.rope, both.indexer.as_ref().map(|x| x.pick.ratio), both.rings().len()), (64, Some(4), 2));
        // (a gate with two products, a rotated shared part)
        assert!(MlaOp::of(&kind(0, true, false), MlaIn::Apart { q_a: 1, kv_a: 2 }, 3, 4, 0, 0, false, None).is_err());
        assert!(MlaOp::of(&kinds::Mla { rope: Some(kinds::Rope::plain(1e4, 64)), ..kind(64, false, false) }, MlaIn::Fused { w: 0 }, 1, 2, 0, 0, false, None)
            .is_err());
        assert_eq!(kind(64, true, true).plain_only(), None);
    }

    /// Mistral Large's forms land where the kernels read them. The queries' scale by position: two small tensors, the operation's last. An indexer on the
    /// layer's input: the norm's weight and bias and the scale's two after its other small tensors. Another layer's latents: that layer's ring read, no
    /// ring and no norm of a latent of its own, its indexer's keys the one ring it has. A rotary under YaRN turns by the description's table. What the
    /// kind and its input do not say together is refused, and each form is named as the plain residuals' lowering's alone.
    #[test]
    fn mistral_larges_forms_lower_to_the_operation() {
        let ln = Norm { kind: kinds::NormKind::Layer, rounding: kinds::Rounding::F32, ..Norm::rms(1e-6) };
        let on_input = |x: Indexer| Indexer { q_in: Some(ln), pos_scale: true, block: 1, ..x };
        let one = |rope: usize| kinds::Mla { q_lora: None, pos_scale: true, indexer: kind(0, false, true).indexer.map(on_input), ..kind(rope, false, false) };
        // (a layer with no positions: q, kv_a, o; the latent's norm and kv_b at 10 and 11, the indexer's nine from 12, the queries' scale last)
        let a = MlaOp::of(&one(0), MlaIn::Direct { kv_a: 1 }, 0, 2, 10, 4, false, None).unwrap();
        let x = a.indexer.as_ref().unwrap();
        assert_eq!((a.q_rank, a.rope, a.kv_norm, a.kv_b, a.ring, a.borrowed(), a.mat_count()), (0, 0, 10, 11, 4, false, 3));
        assert_eq!((x.q_b, x.k, x.k_norm, x.k_bias, x.weights), (12, 13, 14, 15, 16));
        assert_eq!((x.q_in, x.q_norm, x.q_bias, x.pos_scale, x.scale_s, x.scale_b, x.small_count(), x.ring()), (Some(1e-6), 17, 18, true, 19, 20, 9, 5));
        assert_eq!((a.pos_scale, a.small_count(), a.rings().len(), a.ring_ids()), (Some((21, 22)), 13, 2, vec![4, 5]));
        // (the same layer attending to the latents in ring 2: q and o; kv_b alone before the indexer's; its indexer's keys in the ring it is given)
        let lent = kinds::Mla { kv_from: Some(6), ..one(0) };
        let b = MlaOp::of(&lent, MlaIn::Borrowed { from: 2 }, 0, 1, 10, 4, false, None).unwrap();
        let x = b.indexer.as_ref().unwrap();
        assert_eq!((b.ring, b.borrowed(), b.mat_count(), b.kv_b, x.q_b, x.scale_b, x.ring()), (2, true, 2, 10, 11, 19, 4));
        assert_eq!((b.pos_scale, b.small_count(), b.rings().len(), b.ring_ids()), (Some((20, 21)), 12, 1, vec![2, 4]));
        // (placed elsewhere it reads the same ring, its own keys where it is put; a layer of its own latents moves both)
        let (pb, pa) = (b.placed(30, 40, 9), a.placed(30, 40, 9));
        assert_eq!((pb.ring, pb.indexer.as_ref().unwrap().ring(), pb.kv_b, pb.pos_scale, pb.o), (2, 9, 40, Some((50, 51)), 31));
        assert_eq!((pa.ring, pa.indexer.as_ref().unwrap().ring(), pa.kv_b, pa.pos_scale, pa.o), (9, 10, 41, Some((51, 52)), 32));
        // (its indexer shared: no tensor of an indexer, the picks of the layer before; the scale by position after kv_b)
        let shared = kinds::Mla { indexer: one(0).indexer.map(|x| Indexer { shared: true, ..x }), ..lent.clone() };
        let c = MlaOp::of(&shared, MlaIn::Borrowed { from: 2 }, 0, 1, 10, 4, false, None).unwrap();
        assert_eq!(
            (c.lent.is_some(), c.indexer.is_none(), c.pos_scale, c.small_count(), c.rings().len(), c.ring_ids()),
            (true, true, Some((11, 12)), 3, 0, vec![2])
        );
        // (a rotary under YaRN, its frequencies learned: the description's table, the indexer's first channels by it too)
        let yarn = kinds::Rope {
            scaling: kinds::RopeScaling::Yarn {
                factor: 4.0,
                original_max: 8,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: None,
                mscale_all_dim: None,
                attention_factor: Some(1.0),
                truncate: true,
            },
            style: kinds::RopeStyle::Interleaved,
            ..kinds::Rope::plain(1e4, 64)
        };
        let turning = |ix_rope: usize| kinds::Mla {
            rope: Some(yarn.clone()),
            rope_learned: true,
            q_raw: false,
            indexer: one(64).indexer.map(|x| Indexer { rope: ix_rope, head_dim: 128, ..x }),
            ..one(64)
        };
        let t = MlaOp::of(&turning(64), MlaIn::Direct { kv_a: 1 }, 0, 2, 0, 0, false, Some(0)).unwrap();
        assert_eq!((t.rot, t.rope), (Some(MlaRot { table: 0, index: 64, tail: false }), 64));
        assert!(MlaOp::of(&turning(64), MlaIn::Direct { kv_a: 1 }, 0, 2, 0, 0, false, None).is_err(), "a rotary and no table");
        // (an indexer that turns fewer channels than the attention's rotary would step through the table's rows by its own pairs: refused by name)
        let e = MlaOp::of(&turning(32), MlaIn::Direct { kv_a: 1 }, 0, 2, 0, 0, false, Some(0)).unwrap_err().msg;
        assert!(e.contains(MlaRot::NARROW_INDEX_NOT_RUN), "{e}");
        // (what the kind and its input do not say together; learned frequencies of no rotary; an indexer on a query latent the layer does not have; a
        // norm of the layer's input that is no LayerNorm)
        let e = |k: &kinds::Mla, input: MlaIn| MlaOp::of(k, input, 0, 1, 0, 0, false, None).unwrap_err().msg;
        assert!(e(&lent, MlaIn::Direct { kv_a: 1 }).contains("attends to block 6's latents"));
        assert!(e(&one(0), MlaIn::Borrowed { from: 0 }).contains("makes its own latents"));
        assert!(e(&kinds::Mla { rope_learned: true, ..one(0) }, MlaIn::Direct { kv_a: 1 }).contains("no rotary"));
        let on_latent = kinds::Mla { indexer: kind(0, false, true).indexer, ..one(0) };
        assert!(e(&on_latent, MlaIn::Direct { kv_a: 1 }).contains("no indexer whose queries are its product"));
        let rms_in = kinds::Mla { indexer: one(0).indexer.map(|x| Indexer { q_in: Some(Norm::rms(1e-6)), ..x }), ..one(0) };
        assert!(e(&rms_in, MlaIn::Direct { kv_a: 1 }).contains("nn.LayerNorm with a bias"));
        // (each form is the plain residuals' lowering's)
        for k in [
            kinds::Mla { pos_scale: true, ..kind(0, false, false) },
            kinds::Mla { kv_from: Some(0), ..kind(0, false, false) },
            kinds::Mla { rope_learned: true, ..kind(64, false, false) },
            kinds::Mla { indexer: kind(0, false, true).indexer.map(on_input), ..kind(0, false, false) },
        ] {
            assert_eq!(k.plain_only(), Some(kinds::Mla::PLAIN_ONLY));
        }
        assert!(kinds::Mla::PLAIN_ONLY.ends_with("which the executor does not run yet"));
    }

    /// Sinks and a window with no indexer land where the kernels read them: the sinks a small tensor after the latent's three, an indexer's and a gate
    /// a head's (fp32, `read_f32`), where a placed operation keeps them; the window the attention's own, and its latents' ring the window's (paged, the
    /// window's blocks and a chunk's; not paged, every position's, as the kernels read a position's row at the position: `Ring::by_position`), unless a
    /// layer that reads those latents too reads them by another window or none (`windowed_rings`). A window beside an indexer's picks, and one of no
    /// positions, are refused.
    #[test]
    fn sinks_and_a_window_land_where_the_kernels_read_them() {
        let k = kinds::Mla { sinks: true, window: Some(16), ..kind(64, true, false) };
        let a = MlaOp::of(&k, MlaIn::Fused { w: 5 }, 6, 7, 10, 2, false, None).unwrap();
        assert_eq!((a.sinks, a.window, a.small_count(), a.rings().len()), (Some(13), Some(16), 4, 1));
        let r = &a.rings()[0];
        assert_eq!((r.d, r.nk, r.window, r.values, r.by_position, r.rows(4096, 256)), (128 + 64, 1, 16, false, true, 4096));
        assert_eq!(MlaOp::of(&kind(64, true, false), MlaIn::Fused { w: 5 }, 6, 7, 10, 2, false, None).unwrap().rings()[0].window, 0);
        // (another layer reading ring 2 too: by the same window the ring stays the window's; by none, or another, it is every position's)
        let own = |w: Option<usize>| Op::Mla(MlaOp { ring: 2, window: w, ..a.clone() });
        let rings = || vec![super::super::Ring::keys(8, 1, 0), super::super::Ring::keys(8, 1, 0), super::super::Ring::latents(192, 16)];
        for (beside, kept) in [(Some(16), 16), (None, 0), (Some(32), 0)] {
            let mut r = rings();
            windowed_rings(&[vec![own(Some(16))], vec![own(beside)]], &mut r);
            assert_eq!(r[2].window, kept, "{beside:?}");
        }
        // (a plain ring of a window is no latent's: left as it is)
        let mut plain = vec![super::super::Ring::kv(8, 1, 16)];
        windowed_rings(&[vec![Op::Mla(MlaOp { ring: 0, window: None, ..a.clone() })]], &mut plain);
        assert_eq!(plain[0].window, 16);
        let moved = a.placed(40, 50, 9);
        assert_eq!((moved.sinks, moved.window), (Some(53), Some(16)));
        let x = MlaOp::of(&kinds::Mla { sinks: true, ..kind(0, false, true) }, MlaIn::Apart { q_a: 1, kv_a: 2 }, 3, 4, 20, 6, true, None).unwrap();
        assert_eq!((x.sinks, x.small_count()), (Some(30), 11));
        assert_eq!(x.placed(40, 50, 9).sinks, Some(60));
        let refused = |k: kinds::Mla| MlaOp::of(&k, MlaIn::Fused { w: 0 }, 1, 2, 0, 0, false, None).unwrap_err().msg;
        assert!(refused(kinds::Mla { window: Some(16), ..kind(0, false, true) }).contains(kinds::Mla::WINDOW_NOT_RUN));
        assert!(refused(kinds::Mla { window: Some(0), ..kind(0, false, false) }).contains("a window of no positions"));
    }

    /// The arithmetic of mla_attn's softmax over a row's tokens in its window (kernels/mla.cu), written out on the host as a block computes it: the row's
    /// tokens cut into runs, each run's tiles carrying the largest score and the sums, the sink folded in after the last tile where one run takes them all,
    /// else by mla_merge with the runs'. Against the reference's softmax with the sink one more logit (`runtime::reference::mla`): the same weights to a
    /// few units of the last place, over windows shorter and longer than the row's positions and sinks below, among and above the scores.
    #[test]
    fn the_attentions_sums_with_a_sink_are_the_softmax_with_one_more_logit() {
        fn kernel(sc: &[f32], v: &[f32], sink: Option<f32>, window: usize, splits: usize, tile: usize) -> f32 {
            let skip = sc.len().saturating_sub(window);
            let t = sc.len() - skip;
            let per = t.div_ceil(splits);
            let mut parts = Vec::new();
            for sp in 0..splits {
                let (t0, t1) = ((sp * per).min(t), (sp * per + per).min(t));
                let (mut m, mut z, mut a) = (f32::NEG_INFINITY, 0f32, 0f32);
                for c0 in (t0..t1).step_by(tile) {
                    let c1 = (c0 + tile).min(t1);
                    let mt = (c0..c1).map(|j| sc[skip + j]).fold(m, f32::max);
                    let r = if m == f32::NEG_INFINITY { 0.0 } else { (m - mt).exp() };
                    let e: Vec<f32> = (c0..c1).map(|j| (sc[skip + j] - mt).exp()).collect();
                    z = z * r + e.iter().sum::<f32>();
                    a = (c0..c1).zip(&e).fold(a * r, |a, (j, &p)| p.mul_add(v[skip + j], a));
                    m = mt;
                }
                parts.push((m, z, a));
            }
            if splits == 1 {
                let (mut m, mut z, mut a) = parts[0];
                if let Some(sk) = sink {
                    let ms = m.max(sk);
                    let r = if m == f32::NEG_INFINITY { 0.0 } else { (m - ms).exp() };
                    (z, a) = (z * r + (sk - ms).exp(), a * r);
                    m = ms;
                }
                let _ = m;
                return if z > 0.0 { a / z } else { 0.0 };
            }
            let mut big = parts.iter().fold(sink.unwrap_or(f32::NEG_INFINITY), |b, p| b.max(p.0));
            if big == f32::NEG_INFINITY {
                big = 0.0;
            }
            let den = parts.iter().fold(sink.map_or(0.0, |s| (s - big).exp()), |d, p| d + (p.0 - big).exp() * p.1);
            let num: f32 = parts.iter().map(|p| (p.0 - big).exp() * p.2).sum();
            if den > 0.0 {
                num / den
            } else {
                0.0
            }
        }
        let mut s = 0x2026_1128u64;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let (sc, v): (Vec<f32>, Vec<f32>) = (0..300).map(|_| (6.0 * u(), u())).unzip();
        for (n, window) in [(300, 16), (12, 16), (300, 300), (1, 16), (40, 1)] {
            for sink in [None, Some(-1e30), Some(-0.7), Some(1.5), Some(40.0)] {
                // (the reference: the window's scores and the sink, one softmax; the sink weighs nothing)
                let mut l: Vec<f32> = sc[n - window.min(n)..n].to_vec();
                let w = l.len();
                l.extend(sink);
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f64> = l.iter().map(|&x| ((x - mx) as f64).exp()).collect();
                let want = (0..w).map(|j| e[j] * v[n - w + j] as f64).sum::<f64>() / e.iter().sum::<f64>();
                for (splits, tile) in [(1, 64), (1, 5), (8, 64), (8, 3)] {
                    let got = kernel(&sc[..n], &v[..n], sink, window, splits, tile);
                    assert!(
                        (got as f64 - want).abs() <= 1e-6 * (1.0 + want.abs()),
                        "{n} tokens, window {window}, sink {sink:?}, {splits} runs of tiles of {tile}: {got} for {want}"
                    );
                }
            }
        }
    }

    /// Hunyuan's indexer of groups lands where the kernels read it: its eight small tensors after the latent's three (the four every indexer has, the
    /// position term and the gate, then the value and the pool's norm), its pick the best `top_k / block` - 1 groups closed before the query's own and
    /// its own up to it, the room a row's picks take one more than the pooled form's. Groups of one token are refused.
    #[test]
    fn the_indexer_of_groups_lands_where_the_kernels_read_it() {
        let n = Norm::rms(1e-5);
        let grouped = |block: usize| Indexer {
            block,
            top_k: 12,
            form: kinds::IndexForm::Grouped { key: n, pool: Norm::rms(1e-6) },
            ..kind(0, false, true).indexer.unwrap()
        };
        let k = kinds::Mla { indexer: Some(grouped(4)), sinks: true, ..kind(0, true, false) };
        let a = MlaOp::of(&k, MlaIn::Fused { w: 5 }, 6, 7, 20, 2, false, None).unwrap();
        let x = a.indexer.as_ref().unwrap();
        let g = x.groups.unwrap();
        assert_eq!((x.q_b, x.k, x.k_norm, x.weights, x.ape, x.gate, g.value, g.norm, g.eps, a.sinks), (23, 24, 25, 26, 27, 28, 29, 30, 1e-6, Some(31)));
        assert_eq!((x.key, x.pick.top_k, x.pick.tail, x.pick.own, a.small_count(), a.tmax(1024)), (KeyNorm::Rms(1e-5), 2, true, true, 12, 12));
        let moved = a.placed(40, 50, 9).indexer.unwrap();
        assert_eq!((moved.groups.map(|g| (g.value, g.norm)), moved.pick.keys), (Some((59, 60)), IdxKeys::Ring(10)));
        assert!(!a.f8_small().contains(&x.gate));
        let e = MlaOp::of(&kinds::Mla { indexer: Some(grouped(1)), ..kind(0, true, false) }, MlaIn::Fused { w: 0 }, 1, 2, 0, 0, false, None).unwrap_err().msg;
        assert!(e.contains("groups of more than one token"), "{e}");
        // (idx_pick's `own`: the groups closed before the query's own, pos / 4 of them, then its own pos % 4 + 1 tokens; the reference's count of a
        // query's tokens, `reference::mla::picks_grouped`'s)
        for pos in 0..40usize {
            let (closed, mine, keep) = (pos / 4, pos % 4 + 1, 2);
            let count = if closed <= keep { pos + 1 } else { keep * 4 + pos - closed * 4 + 1 };
            assert_eq!(closed.min(keep) * 4 + mine, count, "position {pos}");
            assert!(count <= a.tmax(1024));
        }
    }

    /// The arithmetic of idx_pool's groups (kernels/mla.cu), written out on the host as a block computes it: from each token's value and gate products
    /// (bf16, as its ring's row holds them), the softmax a channel at a time of the gates plus the fp32 position term weighing the values, the pool in
    /// fp32 normed by its weight and its trailing pairs turned to the group's first position by bf16 tables, rounded once. Against the reference's group
    /// key (`reference::mla::group_key`) turned as the reference turns it: within a few bf16 places of the largest value.
    #[test]
    fn a_groups_key_is_the_references() {
        use crate::runtime::reference::{bf16, rope, Params};
        let (d, kp, rd, p0) = (128usize, 4usize, 64usize, 8usize);
        let mut s = 0x2026_1128_0071u64;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let mut prm = Params::default();
        prm.put("indexer_pool_ape", &[kp, d], (0..kp * d).map(|_| 0.3 * u()).collect());
        prm.put("indexer_pool_value", &[d, d], (0..d * d).map(|_| 0.2 * u()).collect());
        prm.put("indexer_pool_gate", &[d, d], (0..d * d).map(|_| 0.4 * u()).collect());
        prm.put("indexer_pool_norm", &[d], (0..d).map(|_| 1.0 + 0.4 * u()).collect());
        let keys: Vec<Vec<f32>> = (0..kp).map(|_| (0..d).map(|_| bf16(2.0 * u())).collect()).collect();
        let pool = Norm::rms(1e-6);
        let ix = Indexer { block: kp, rope: rd, head_dim: d, form: kinds::IndexForm::Grouped { key: pool, pool }, ..kind(0, false, true).indexer.unwrap() };
        let r = kinds::Rope { style: kinds::RopeStyle::Interleaved, ..kinds::Rope::plain(1e7, rd) };
        let mut want = crate::runtime::reference::mla::group_key(&ix, &pool, &prm, &keys).unwrap();
        let (inv, af) = rope::inv_freq_at(&r, p0 as u32 + 1);
        rope::apply(&r, &inv, af, &mut want[d - rd..], p0 as u32);
        // (the kernel: the ring's rows bf16, its tables the angles' cos and sin in bf16)
        let prod = |w: &[f32], k: &[f32]| (0..d).map(|o| bf16((0..d).map(|i| w[o * d + i] * k[i]).sum())).collect::<Vec<f32>>();
        let (vals, gates): (Vec<Vec<f32>>, Vec<Vec<f32>>) =
            keys.iter().map(|k| (prod(prm.vec("indexer_pool_value").unwrap(), k), prod(prm.vec("indexer_pool_gate").unwrap(), k))).unzip();
        let (ape, nw) = (prm.vec("indexer_pool_ape").unwrap(), prm.vec("indexer_pool_norm").unwrap());
        let pv: Vec<f32> = (0..d)
            .map(|c| {
                let l: Vec<f32> = (0..kp).map(|j| gates[j][c] + ape[j * d + c]).collect();
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = l.iter().map(|x| (x - mx).exp()).collect();
                let sum: f32 = e.iter().sum();
                (0..kp).fold(0f32, |acc, j| (e[j] / sum).mul_add(vals[j][c], acc))
            })
            .collect();
        let rn = 1.0 / (pv.iter().map(|x| x * x).sum::<f32>() / d as f32 + 1e-6).sqrt();
        let (roff, pairs) = (d - rd, rd / 2);
        let got: Vec<f32> = (0..d)
            .map(|c| {
                let v = pv[c] * rn * nw[c];
                if c < roff {
                    return bf16(v);
                }
                let j = (c - roff) >> 1;
                let o = c ^ 1;
                let w = pv[o] * rn * nw[o];
                let ang = p0 as f32 * inv[j];
                let (co, si) = (bf16(ang.cos()), bf16(ang.sin()));
                bf16(if c & 1 == 1 { v * co + w * si } else { v * co - w * si })
            })
            .collect();
        assert_eq!(inv.len(), pairs, "a pair an angle");
        let top = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        let worst = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / top;
        assert!(worst < 2e-2, "a group's key {worst:.2e} of its largest value from the reference's");
        // (and the turn is the trailing channels': the leading ones are the normed pool's alone)
        assert!(got[..roff].iter().zip(&want[..roff]).all(|(a, b)| (a - b).abs() <= 2e-2 * top));
    }

    /// Every small tensor an operation reads has a slot of its own, in its range: the latent's (by its input), an indexer's in `MlaIndexer::at`'s order
    /// (the four every indexer has, a LayerNorm's bias, the pooled two, the query norm's two, the queries' scale's two, the groups' two), the gate a head's,
    /// the queries' scale by position, the sinks, then ERNIE's parts' (the gate of the query latent, the heads' mix's two); whatever the layer holds of them
    /// together, and placed elsewhere.
    #[test]
    fn every_small_tensor_has_a_slot_of_its_own() {
        fn slots(a: &MlaOp) -> Vec<usize> {
            let mut v = match a.input {
                MlaIn::Fused { .. } | MlaIn::Apart { .. } => vec![a.q_norm, a.kv_norm, a.kv_b],
                MlaIn::Direct { .. } => vec![a.kv_norm, a.kv_b],
                MlaIn::Borrowed { .. } => vec![a.kv_b],
            };
            if let Some(x) = &a.indexer {
                v.extend([x.q_b, x.k, x.k_norm, x.weights]);
                v.extend(matches!(x.key, KeyNorm::Layer(_)).then_some(x.k_bias));
                v.extend(if x.pooled() { vec![x.ape, x.gate] } else { Vec::new() });
                v.extend(if x.q_in.is_some() { vec![x.q_norm, x.q_bias] } else { Vec::new() });
                v.extend(if x.pos_scale { vec![x.scale_s, x.scale_b] } else { Vec::new() });
                v.extend(x.groups.map_or(Vec::new(), |g| vec![g.value, g.norm]));
            }
            v.extend(a.head_gate);
            v.extend(a.pos_scale.map_or(Vec::new(), |(s, b)| vec![s, b]));
            v.extend(a.sinks);
            v.extend(a.parts.gate);
            v.extend(a.parts.mix.map_or(Vec::new(), |(u, w, _)| vec![u, w]));
            v
        }
        let head = Some(OutGate { act: kinds::Act::Sigmoid, from: kinds::GateFrom::Head, norm: None });
        let ln = Norm { kind: kinds::NormKind::Layer, ..Norm::rms(1e-6) };
        let n = Norm::rms(1e-5);
        let base = kind(0, false, true).indexer.unwrap();
        // (queries of one product scaled by position, a gate a head, sinks, an indexer on the layer's input scaled by position, its keys LayerNorm-ed)
        let mistral = kinds::Mla {
            q_lora: None,
            gate: head,
            pos_scale: true,
            sinks: true,
            indexer: Some(Indexer { q_in: Some(ln), pos_scale: true, block: 1, form: kinds::IndexForm::Gated { key: ln }, ..base.clone() }),
            ..kind(0, false, false)
        };
        // (a q latent apart, a gate a head, the scale by position, sinks, a pooled indexer)
        let pooled = kinds::Mla { gate: head, pos_scale: true, sinks: true, ..kind(0, false, true) };
        // (a fused product with its gate a channel, sinks, Hunyuan's groups)
        let groups = kinds::Mla {
            sinks: true,
            indexer: Some(Indexer { block: 4, top_k: 12, form: kinds::IndexForm::Grouped { key: n, pool: n }, ..base.clone() }),
            ..kind(0, true, false)
        };
        // (another layer's latents, a gate a head, the scale by position, sinks, no indexer)
        let lent = kinds::Mla { q_lora: None, kv_from: Some(0), gate: head, pos_scale: true, sinks: true, indexer: None, ..kind(0, false, false) };
        // (ERNIE's: a q latent apart, an indexer of a key a token LayerNorm-ed, sinks, a window beside its picks, the gate of the query latent, the heads'
        // mix: ERNIE's parts' after the sinks)
        let ernie = kinds::Mla {
            gate: Some(OutGate { act: kinds::Act::Sigmoid, from: kinds::GateFrom::Latent, norm: None }),
            head_mix: 1,
            mix_whole: false,
            sinks: true,
            window: Some(16),
            indexer: Some(Indexer { block: 1, ..base.clone() }),
            ..kind(0, false, false)
        };
        for (k, input, want) in [
            (mistral, MlaIn::Direct { kv_a: 1 }, 2 + 9 + 1 + 2 + 1),
            (pooled, MlaIn::Apart { q_a: 1, kv_a: 2 }, 3 + 7 + 1 + 2 + 1),
            (groups, MlaIn::Fused { w: 0 }, 3 + 8 + 1),
            (lent, MlaIn::Borrowed { from: 3 }, 1 + 1 + 2 + 1),
            (ernie, MlaIn::Apart { q_a: 1, kv_a: 2 }, 3 + 5 + 1 + 3),
        ] {
            let a = MlaOp::with_parts(&k, input, 4, 5, 20, 6, true, None).unwrap_or_else(|e| panic!("{input:?}: {}", e.msg));
            for (op, s0) in [(a.clone(), 20), (a.placed(40, 70, 9), 70)] {
                let mut v = slots(&op);
                assert_eq!((v.len(), op.small_count()), (want, want), "{input:?}");
                v.sort_unstable();
                assert_eq!(v, (s0..s0 + want).collect::<Vec<_>>(), "{input:?}: the slots are each its own and fill the operation's range");
                let after = op.parts.small_count();
                assert_eq!(op.sinks, Some(s0 + want - 1 - after), "{input:?}: the sinks last of the others, ERNIE's parts' after them");
            }
        }
    }

    /// An indexer turns its attention's rotary channels or none (`MlaRot::NARROW_INDEX_NOT_RUN`): the rotary's table holds `rope / 2` pairs a position and
    /// `mla_rope` steps through it by the pairs it turns, so a turn of fewer channels would read pair j of position p from the table's row p rope / 4 + ..
    /// (another position's angles). Here on the host: the row a narrower turn reads is not its position's, and a whole one's is. The leading form (GLM-5.3's,
    /// Mistral Large's) and the trailing one (Hunyuan's groups) alike.
    #[test]
    fn an_indexer_turns_the_attentions_channels_or_none() {
        let (rope, pos) = (64usize, 5usize);
        // (the place mla_rope reads pair j's angle from: pos x the pairs it is given + j; the table's own: pos x rope / 2 + j)
        let read = |pairs: usize, j: usize| pos * pairs + j;
        assert!((0..rope / 2).all(|j| read(rope / 2, j) == pos * (rope / 2) + j));
        assert!((0..16).any(|j| read(16, j) != pos * (rope / 2) + j), "a turn of 32 channels reads another position's angles");
        let r = kinds::Rope { style: kinds::RopeStyle::Interleaved, ..kinds::Rope::plain(1e4, rope) };
        for grouped in [false, true] {
            let ix = |turn: usize| {
                let n = Norm::rms(1e-5);
                let form = if grouped { kinds::IndexForm::Grouped { key: n, pool: n } } else { kinds::IndexForm::Gated { key: n } };
                Indexer { rope: turn, head_dim: 128, block: 4, top_k: 12, form, ..kind(rope, false, true).indexer.unwrap() }
            };
            let k = |turn: usize| kinds::Mla { rope: Some(r.clone()), indexer: Some(ix(turn)), ..kind(rope, false, false) };
            for turn in [0, rope] {
                let a = MlaOp::of(&k(turn), MlaIn::Apart { q_a: 1, kv_a: 2 }, 3, 4, 0, 0, true, Some(0)).unwrap_or_else(|e| panic!("{turn}: {}", e.msg));
                assert_eq!(a.rot.map(|x| x.index), Some(turn));
            }
            for turn in [2, 32, 62] {
                let e = MlaOp::of(&k(turn), MlaIn::Apart { q_a: 1, kv_a: 2 }, 3, 4, 0, 0, true, Some(0)).unwrap_err().msg;
                assert!(e.contains(MlaRot::NARROW_INDEX_NOT_RUN), "{turn}: {e}");
            }
        }
    }
}
