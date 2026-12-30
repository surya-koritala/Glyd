//! A mixture of experts' block from its layer kind (`runtime::kinds::Moe`) and its roles' tensors: the core's layer (src/moe.rs: the router, the experts, the
//! shared expert and its gate), which `Op::Moe` runs. For any family whose description names its experts: the kind says the router's scores, the experts'
//! activation, whether they work in a latent (with projections of the block's own where the latent has no norm) and whether each one's output is normed, and
//! whether the shared expert is gated; the roles say where each matrix is, a tensor (or its rows) an expert or one tensor of them all stacked. The experts and
//! the shared expert are held at the level asked: a lossless level's stacked and packed as one matrix each (the packer's check: it decodes to the weights bit
//! for bit), a block level's (kestrel, linnet, wren) an expert at a time, relu squared experts' second matrices in the level's row layout (the sparse product);
//! a glyd-v7 directory's packs as saved. A stage can hold them otherwise (`Held`): this GPU's slice of each expert's rows where every layer is across a group
//! of GPUs, a hummingbird directory's codebook rows, the expert cache's places.

use super::{MoeOp, ResidentMoe, Slot};
use crate::dev::{Buf, Dev};
use crate::ffi::{err, Error, Lib, Result, Stream, Words};
use crate::formats::Stored;
use crate::hb_pack::HbDir;
use crate::hbg_store::HbCaching;
use crate::kern::{lists, RowKern, Rows};
use crate::kern35::Mat;
use crate::launch;
use crate::moe::{Act, ExpertStack, Joined, MoeCfg, MoeLayer, MoeScratch, MoeWeights, Router, Scoring, Shared};
use crate::moe_rows::{Down, DownHost, RowsJoined};
use crate::offload::{ExpertStore, HostHalf, PinnedPack};
use crate::qwen35::Pack35;
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{self, Body, Ffn, NormKind, NormWeight, RouterScore};
use crate::weights::{as_bytes, item_words_as, one_ahead, ordered, pack_words, read_pack_as, upload_bytes, upload_packed, Item, Layout, PackBuf, Packed};
use glyd_gpu::json::Value;
use glyd_gpu::pack::Tiered;
use glyd_gpu::safetensors::Checkpoint;
use std::rc::Rc;

/// A latent mixture-of-experts layer's mixer, which the engine's layers call and does not itself hold: router (full-width scores, the choice of `top_k`), the latent projections, the experts, the
/// shared expert. `h` [n, hidden] bf16 is the layer's normed input, `out` [n, hidden] bf16 its mixer's output (the engine adds it to the residual).
///
/// What a block of a latent of its own does with the layer's tensors (transformers' NemotronHMoE): scores = sigmoid(h . gate^T) in fp32, the `top_k` of scores + e_score_correction_bias, their scores normed and times
/// `scale` (the router sees the full width); z = fc1_latent(h) [n, latent]; y = the chosen experts' down(relu2(up(z))) weighted, summed [n, latent]; out = fc2_latent(y) + shared_down(relu2(shared_up(h))).
/// With the mixture-of-experts core (`moe::MoeLayer`; `block` below): `route(h)`, `lin(fc1)`, `experts(z)`, `lin(fc2)`, `add_shared(h)`, all launches on the engine's stream and none reading a result on the
/// host, so `graphable` is true; its scratch is one for all the layers, in the engine's `moe_scratch`, made by the first block that runs (the engine's warm-up step runs before the graph is captured).
pub trait MoeBlock {
    /// # Safety
    /// Live device buffers of those sizes, used on the engine's stream.
    unsafe fn forward(&self, e: &dyn NhHost, h: u64, n: usize, out: u64) -> Result<()>;

    /// Whether the block takes an early guess of its experts (`early`): one whose experts are in a cache.
    fn early_wanted(&self) -> bool {
        false
    }

    /// A decode step's guess of the block's experts from `h` (one row: the router's input as it would be without the layer's attention), queued on the engine's
    /// stream before the attention; `forward` takes it up.
    ///
    /// # Safety
    /// `h` is a live device buffer of a row of the router's width.
    unsafe fn early(&self, _e: &dyn NhHost, _h: u64) -> Result<()> {
        Ok(())
    }
    /// Whether `forward` can be captured in a CUDA graph: no host read or copy that depends on the tokens.
    fn graphable(&self) -> bool {
        false
    }
    /// Device bytes it holds.
    fn bytes(&self) -> usize {
        0
    }
    /// The (rows, columns, whether 12-bit) of every pack it multiplies through the layers' `lin`, so that the engine sizes the library's workspace and its decoded-matrix scratch for them.
    fn pack_shapes(&self) -> Vec<(i64, i64, bool)> {
        Vec::new()
    }
    /// Where all its experts are on the GPU: the core's layer and the latent projections (the dynamic engine runs the layer itself, src/dynamic).
    fn resident(&self) -> Option<(&crate::moe::MoeLayer, Option<(&Mat, &Mat)>)> {
        None
    }
    /// The core's layer whose router leaves a call's choices in the experts' scratch (`MoeScratch::ids`), where every expert of it is on the GPU: what the corpus
    /// pass counts (src/hb_usage.rs). A resident block's; a block that makes its own launches over such a layer gives it too.
    fn core(&self) -> Option<&crate::moe::MoeLayer> {
        self.resident().map(|(l, _)| l)
    }
    /// The experts a token takes, where a call leaves its rows' choices in the experts' scratch (`MoeScratch::ids`) for a check to read
    /// (`Dyn::trace_routes`): a resident block's (`core`), or a block that routes into it itself.
    fn top_k(&self) -> Option<usize> {
        self.core().map(|l| l.cfg.router.top_k)
    }
    /// Whether a call reads the router's choices on the host (a layer of hummingbird experts in the expert cache, `MoeLayer::reads_host`): no graph captures a step with it.
    fn reads_host(&self) -> bool {
        self.resident().is_some_and(|(l, _)| l.reads_host())
    }
    /// The expert cache's store its experts are in (none: all on the GPU): the engine ends each step's statistics there (`ExpertStore::end_step`).
    fn store(&self) -> Option<std::rc::Rc<crate::offload::ExpertStore>> {
        self.resident().and_then(|(l, _)| l.store().cloned())
    }
    /// A block whose router and routed experts are another block's (a bank several layers read, `kinds::Moe::experts_from`): its own shared expert, which
    /// `Op::Moe` adds to the bank's routed sum (`MoeOp::bank`, src/dynamic/mod.rs `moe_bank`). None: a block of its own experts.
    fn reads_bank(&self) -> Option<&Shared> {
        None
    }
    /// Its shared expert, whichever block's experts it stands beside.
    fn shared(&self) -> Option<&Shared> {
        self.core().and_then(|l| l.shared.as_ref()).or_else(|| self.reads_bank())
    }
    /// Its layer's places in the expert cache where they can be made another number (`MoeLayer::cache_places`, #247: `Dyn::resize_experts`). None: its
    /// experts are all on the GPU, or kept in places that are not made again.
    fn cache_places(&self) -> Option<crate::moe::Places> {
        None
    }
    /// Its layer's places made again for `slots` experts (`MoeLayer::resize_places`).
    fn resize_places(&mut self, _slots: usize) -> Result<()> {
        err("this block's experts are not in places of the expert cache that are made another number")
    }
}

/// What a block of experts asks of the engine it runs in (this one, or the dynamic engine): the GPU, the library, two buffers a mixture-of-experts layer leaves free (`mix` and `xc`, a chunk's rows at the
/// model's width at least), the chunk, the experts' scratch and the products.
pub trait NhHost {
    fn dev(&self) -> &Dev;
    fn lib(&self) -> &Lib;
    /// Who makes a shared expert's products.
    fn dense_by(&self) -> &dyn crate::moe::DenseBy {
        self.lib()
    }
    fn mix(&self) -> &Buf;
    fn xc(&self) -> &Buf;
    fn chunk(&self) -> usize;
    fn moe_scratch(&self) -> &std::cell::OnceCell<MoeScratch>;
    /// y [m, rows] = x [m, cols] W^T.
    ///
    /// # Safety
    /// Live device buffers of those sizes, on the engine's stream.
    unsafe fn lin(&self, w: &Mat, x: u64, m: usize, y: u64) -> Result<()>;
    /// y [m, n] = x [m, k] w^T in bf16, w a block's own rows on the GPU (rows it decodes for a call: Ibis's shared expert).
    ///
    /// # Safety
    /// Live device buffers of those sizes, on the engine's stream.
    unsafe fn gemm(&self, _x: u64, _w: u64, _y: u64, _m: i32, _n: i32, _k: i32) -> Result<()> {
        err("this engine runs no product over a block's own rows")
    }
    /// A development build's stage marker (a profile's).
    fn mark(&self, _what: &'static str) {}
}

/// The choice bias of experts every token takes (`kinds::Moe::sink`, after the routed ones in the core's stacks): past any score plus a routed expert's bias, so
/// that the selection (kernels/moe.cu `moe_select`) chooses them first, each weighed by its score as any chosen expert (the bias picks, the score weighs).
pub const SINK_BIAS: f32 = 1e30;

/// The norm of each expert's output before it is weighed, where the kind has one (`Latent::expert_norm`).
fn normed(m: &kinds::Moe) -> Option<kinds::Norm> {
    m.latent.as_ref().and_then(|l| l.expert_norm)
}

/// The core layer's shape and arithmetic for the kind `m` over a model `hidden` wide, its experts `inter` wide: the router reads the model's width, the experts
/// the latent's where the kind has one. Experts whose outputs are normed take each pair's activation from a kernel of its own, rounded (never the first
/// product's), and their router's logits times the kind's scale. What the core's layer does not run is refused in words: hash routing is another
/// operation's (`MoeOp`'s variants, a family's own block), a logit scale the normed experts' alone, a shared expert whose SwiGLU limit is another than its
/// experts' the block's that holds it so (`cfg_shared`: the resident block's).
pub fn cfg(m: &kinds::Moe, hidden: usize, inter: usize) -> Result<MoeCfg> {
    match cfg_shared(m, hidden, inter)? {
        (c, None) => Ok(c),
        (_, Some(a)) => err(format!(
            "experts of {:?} beside a shared expert of {:?} ({a:?}): a shared expert whose limit is another than its experts' is the resident block's",
            m.expert, m.shared
        )),
    }
}

/// `cfg`, and the shared expert's own activation where it is not the routed experts': a gated SiLU MLP as they are, with another SwiGLU limit or none
/// (Ling's two lists of limits a layer); None where it is theirs. `moe::Shared::act` holds it.
pub fn cfg_shared(m: &kinds::Moe, hidden: usize, inter: usize) -> Result<(MoeCfg, Option<Act>)> {
    let r = &m.router;
    // (routers whose scores add: two of sigmoid scores, as the selection adds them; a learned scale an expert is the selection's scale an expert)
    if r.routers != 1 && (r.routers != 2 || r.score != RouterScore::Sigmoid || r.groups.is_some() || r.hash) {
        return err(format!("experts of {m:?}: {} routers whose scores add, where the selection adds two routers' sigmoid scores with no groups", r.routers));
    }
    if r.hash {
        return err(format!("experts of {m:?}: hash routing is not the resident block's"));
    }
    if r.logit_scale != 1.0 && normed(m).is_none() {
        return err(format!("experts of {m:?}: a logit scale is the router's of experts whose outputs are normed"));
    }
    // (the forms of the gpt-oss SwiGLU no kernel has, the experts' or the shared expert's: refused by their name)
    if let Some(why) = m.expert.not_run().or(m.shared.and_then(|s| s.not_run())) {
        return err(format!("experts of {:?}: {why}", m.expert));
    }
    // (a SwiGLU limit: on the gate before its activation, or on the activated gate, each its own mode of the activation's kernel)
    let swiglu = |c: Option<kinds::Clamp>| match c {
        None => Act::SwiGlu { limit: None },
        Some(kinds::Clamp::Gate(l)) => Act::SwiGlu { limit: Some(l) },
        Some(kinds::Clamp::Activated(l)) => Act::SwiGluAfter { limit: l },
    };
    let limit = match m.expert.clamp {
        Some(kinds::Clamp::Gate(l)) => Some(l),
        _ => None,
    };
    let after = matches!(m.expert.clamp, Some(kinds::Clamp::Activated(_)));
    // (the shared expert's own activation: its experts' kind but for the limit)
    let own = m.shared.filter(|s| *s != m.expert);
    let plain_silu = |x: &kinds::Mlp| x.act == kinds::Act::Silu && x.gated && !x.bias;
    if own.is_some_and(|s| !plain_silu(&s) || !plain_silu(&m.expert) || normed(m).is_some()) {
        return err(format!(
            "experts of {:?} beside a shared expert of {:?}: the kernels take one activation and no biases, or SwiGLU with two limits",
            m.expert, m.shared
        ));
    }
    let scoring = match r.score {
        RouterScore::Softmax => Scoring::Softmax,
        RouterScore::Sigmoid => Scoring::Sigmoid,
        RouterScore::SqrtSoftplus => Scoring::SqrtSoftplus,
        RouterScore::SoftmaxChosen => Scoring::SoftmaxChosen,
    };
    // (a softmax's choice bias is added to its scores as a sigmoid's is (LongCat-Flash's); the softmax over the chosen logits alone takes none)
    if r.bias && scoring == Scoring::SoftmaxChosen {
        return err("a router of the softmax over the chosen logits with a choice bias: the kernels add the bias to the other scores");
    }
    // (experts that are the identity: scored by the router after the routed ones, its fp32 product's one softmax, an identity's output the block's input;
    // not beside a latent of the experts' own, a learned scale an expert, hash routing or groups)
    if m.zero_experts > 0 && (m.latent.is_some() || r.expert_scale || r.hash || r.groups.is_some() || r.bias_on_logits || scoring == Scoring::SoftmaxChosen) {
        return err(format!(
            "experts of {m:?}: experts that are the identity beside a latent of the experts' own, a learned scale an expert, groups or a bias on the logits"
        ));
    }
    // (a choice bias on the logits, Kolibri-1's: the selection's MOE_LBIAS, beside one router's sigmoid scores with no groups)
    if r.bias_on_logits && (scoring != Scoring::Sigmoid || !r.bias || r.groups.is_some()) {
        return err(format!("experts of {m:?}: {}", kinds::Router::BIAS_ON_LOGITS_NOT_RUN));
    }
    // (a shared expert averaged with the routed sum, (routed + shared) / 2: the routed weights times 1/2 here, the shared expert's output as it is added
    // (`moe::Shared::scale`); both halvings exact, so the sum is the release's sum halved)
    if m.shared_average && m.shared.is_none() {
        return err(format!("experts of {m:?}: a shared expert averaged with the routed sum, where the block has none"));
    }
    if m.expert.bias {
        return err(format!("experts of {:?} beside a shared expert of {:?}: the kernels take one activation and no biases", m.expert, m.shared));
    }
    let act = match (m.expert.act, m.expert.gated, normed(m)) {
        (kinds::Act::Silu, true, Some(n)) if n.kind == NormKind::Rms && n.weight == NormWeight::InputPlusOne && m.shared.is_none() && !after => {
            Act::SwiGlu { limit: Some(limit.unwrap_or(f32::INFINITY)) }
        }
        (_, _, Some(n)) => {
            return err(format!(
                "experts of {:?} whose outputs take {n:?}: the kernels norm SwiGLU experts' outputs, input-scaled, with no shared expert",
                m.expert
            ))
        }
        (kinds::Act::Silu, true, None) => swiglu(m.expert.clamp),
        (kinds::Act::GeluTanh, true, None) if m.expert.clamp.is_none() => Act::GeGlu,
        (kinds::Act::Relu2, false, None) if m.expert.clamp.is_none() => Act::Relu2,
        (kinds::Act::Situ { beta, linear }, true, None) if m.expert.clamp.is_none() => Act::Situ { beta, linear },
        // (the gpt-oss SwiGLU, its limit on the gate before the activation or none: `not_run` has refused the other forms)
        (kinds::Act::SwigluOai { alpha }, true, None) if !after => Act::SwiGluOai { alpha, limit },
        _ => return err(format!("experts of {:?}: the kernels take SwiGLU (the gpt-oss form too), GeGLU, relu squared and SiTU", m.expert)),
    };
    // (a softmax router is a bf16 product, its logits rounded before the scores; the others' scores are made in fp32, and a router of experts that are the
    // identity is the release's fp32 product, its logits unrounded: `moe::Router::zero`)
    // (the choice within the best groups is the selection's own: `moe::Router::groups`)
    let soft = matches!(scoring, Scoring::Softmax | Scoring::SoftmaxChosen) && m.zero_experts == 0;
    let scale = if m.shared_average { r.scale * 0.5 } else { r.scale };
    // (experts every token takes, Inkling's: the core's experts after the routed ones, chosen by a choice bias past any score (`held`: `SINK_BIAS`), so that a
    // token takes them beside its routed ones and the chosen weights are divided by the sum over them all; one router's sigmoid scores, no groups)
    if r.capacity.is_some()
        && (scoring != Scoring::Sigmoid || !r.bias || r.routers != 1 || r.groups.is_some() || r.bias_on_logits || m.zero_experts + m.sink > 0)
    {
        return err(format!(
            "experts of {m:?}: {}: beside sigmoid scores with a choice bias, one router, no groups and no experts of another sort",
            kinds::Router::CAPACITY_NOT_RUN
        ));
    }
    if m.sink > 0
        && (scoring != Scoring::Sigmoid
            || r.routers != 1
            || r.groups.is_some()
            || r.hash
            || r.expert_scale
            || r.bias_on_logits
            || m.zero_experts > 0
            || m.latent.is_some()
            || m.shared.is_some()
            || r.top_k + m.sink > crate::moe::MAX_TOPK)
    {
        return err(format!(
            "experts of {m:?}: experts every token takes beside a router of another score, groups, hash routing, a scale an expert, identity or shared \
             experts, a latent, or more than {} a token",
            crate::moe::MAX_TOPK
        ));
    }
    let router = Router {
        scoring,
        top_k: r.top_k + m.sink,
        renorm: r.renorm,
        scale,
        bf16_logits: soft,
        groups: r.groups,
        routers: r.routers,
        bias_on_logits: r.bias_on_logits,
        groups_zero: r.groups_zero,
        zero: m.zero_experts,
        bf16_weights: r.rounded,
        capacity: r.capacity,
    };
    if r.groups_zero && r.groups.is_none() {
        return err(format!("experts of {m:?}: groups not kept at a rank of 0, with no groups"));
    }
    if let Some((g, keep)) = r.groups {
        if g == 0
            || g > crate::moe::MAX_GROUPS
            || !m.experts.is_multiple_of(g)
            || m.experts / g < 2
            || keep == 0
            || keep > g
            || r.top_k > keep * (m.experts / g)
        {
            return err(format!(
                "experts of {m:?}: {} experts in {g} groups of which {keep} are kept, {} a token: the router takes up to {} groups of two experts or more, the kept \
                 ones holding a token's experts",
                m.experts,
                r.top_k,
                crate::moe::MAX_GROUPS
            ));
        }
    }
    let cfg = MoeCfg { experts: m.experts + m.sink, router_hidden: hidden, hidden: m.latent.as_ref().map_or(hidden, |l| l.dim), inter, router, act };
    Ok((cfg, own.map(|s| swiglu(s.clamp))))
}

/// The operation of block `block` whose experts work in a latent and whose outputs are normed: the router reads H by its fp32 weights, its logits times `mult`
/// (the kind's `Router::logit_scale`), the experts the normed latent Xc, each expert's output normed (input-scaled by the small `post_w`, eps) before it is
/// weighed, their sum into M (`MoeLayer::forward_normed`).
pub(crate) fn latent_normed(block: usize, post_w: usize, eps: f32, mult: f32) -> MoeOp {
    MoeOp { x: Slot::Xc, y: Slot::M, logit_scale: mult, expert_norm: Some((post_w, eps)), ..MoeOp::of(block) }
}

/// A block of experts' place in its model: its decoder layer (a hummingbird directory's record is its, src/hb_pack.rs) and its number among the model's blocks
/// of experts (its layer in the expert cache: the next block of experts is the next layer there, which a predictor hints).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ix {
    pub layer: usize,
    pub moe: usize,
}

/// The blocks of experts of the decoder layers `layers` of a model of `per` blocks a layer (two: a mixer, then its feed-forward block; one: each block a layer
/// of its own), in `Op::Moe`'s order: each one's place, its kind and its roles.
pub fn of_layers(d: &Described, layers: (usize, usize), per: usize) -> impl Iterator<Item = (Ix, &kinds::Moe, &[(String, Source)])> {
    let per = per.max(1);
    d.desc
        .blocks
        .iter()
        .zip(&d.blocks)
        .enumerate()
        .filter_map(move |(b, (blk, roles))| match &blk.body {
            Body::Ffn(Ffn::Moe(m)) => Some((b / per, m, roles.as_slice())),
            _ => None,
        })
        .enumerate()
        .filter_map(move |(moe, (layer, m, roles))| (layers.0..layers.1).contains(&layer).then_some((Ix { layer, moe }, m, roles)))
}

/// The blocks of experts of the decoder layers `layers` of a model whose every decoder layer ends with its feed-forward block, whatever comes before it in the
/// layer (an n-gram embedding and a mixer: Qwen3.8-Flash-Next's layers of two blocks or three), in `Op::Moe`'s order: each one's place, its kind and its roles.
pub fn of_ffn_layers(d: &Described, layers: (usize, usize)) -> impl Iterator<Item = (Ix, &kinds::Moe, &[(String, Source)])> {
    d.desc
        .blocks
        .iter()
        .zip(&d.blocks)
        .scan(0usize, |ffns, (blk, roles)| {
            // (a block's decoder layer: the feed-forward blocks before it)
            let layer = *ffns;
            *ffns += matches!(blk.body, Body::Ffn(_)) as usize;
            Some((layer, blk, roles))
        })
        .filter_map(|(layer, blk, roles)| match &blk.body {
            Body::Ffn(Ffn::Moe(m)) => Some((layer, m, roles.as_slice())),
            _ => None,
        })
        .enumerate()
        .filter_map(move |(moe, (layer, m, roles))| (layers.0..layers.1).contains(&layer).then_some((Ix { layer, moe }, m, roles)))
}

/// The blocks of experts of draft head `i` of `d` (`Described::mtp`), in order: each one's block number in the head, its kind and its roles.
pub fn of_head(d: &Described, i: usize) -> impl Iterator<Item = (usize, &kinds::Moe, &[(String, Source)])> {
    let (blocks, roles) = (d.desc.mtp.get(i).map_or(&[][..], |h| &h.blocks[..]), d.mtp.get(i).map_or(&[][..], |r| &r.0[..]));
    blocks.iter().zip(roles).enumerate().filter_map(|(b, (blk, r))| match &blk.body {
        Body::Ffn(Ffn::Moe(m)) => Some((b, m, r.as_slice())),
        _ => None,
    })
}

/// The model's first draft head's blocks of experts, held as the stage's are (`held`, at `level`): `after` the model's layers, the blocks a layer has, and the
/// model's blocks of experts, which the head's are numbered after.
pub fn blocks_of_head(d: &Described, after: (usize, usize, usize), ck: &Checkpoint, level: Layout, held: &Held) -> Result<Vec<Box<dyn MoeBlock>>> {
    let (layers, per, moes) = after;
    of_head(d, 0)
        .enumerate()
        .map(|(i, (b, m, roles))| block(m, roles, d.desc.hidden, ck, level, (Ix { layer: layers + b / per.max(1), moe: moes + i }, held)))
        .collect()
}

/// How a stage holds its blocks of experts beyond their level: a hummingbird directory's (src/hb_pack.rs; None: the release's), the expert cache (the stage's
/// caching and its store: src/hbg_store.rs, src/tiering.rs; a cache of as many places as a layer has experts holds them all on the GPU), on the GPU `ordinal`;
/// FP8 matrices as released where `f8` is given (`F8`); the block's matrices besides the routed experts' (the shared expert's, a latent's own projections) at
/// the layout the table of the `family` gives them at the experts' level (`dense`; None: at that level); a glyd-v7 directory's codebook rows at its hummingbird level sharing `codebooks`' scratch (src/moe_hb.rs);
/// a codes pack's experts at the hummingbird level where `codes` is given (src/moe_cb.rs: in its places, the pack's files the cache's host tier).
/// A layer of a stage so held is across the thread's group of GPUs where it has one (src/dynamic/tp.rs): this GPU's rows of each expert's.
#[derive(Clone, Copy)]
pub struct Held<'a> {
    pub hb: Option<&'a HbDir>,
    pub cache: Option<(&'a HbCaching, &'a Rc<ExpertStore>)>,
    pub ordinal: i32,
    pub f8: Option<F8<'a>>,
    pub family: Option<crate::support::Family>,
    /// The layout of what the family's table names no level for, where the plan has it at another (`Placing::rest`).
    pub rest: Option<crate::parts::Parts>,
    pub codebooks: Option<&'a Rc<crate::moe_hb::HbShared>>,
    pub codes: Option<crate::moe_cb::Codes<'a>>,
    /// The stored formats the model's description names (`Described::stored`), where the stage's loader reads a release by them: a matrix of the block
    /// the checkpoint holds quantized with scales the description names (4-bit codes with their runs' scales; FP8 with scales under a release's own
    /// name) is dequantised to bf16 as it is read (`weights::item_words_as`), then held at the level as a bf16 one is. None: by the checkpoint's names.
    pub stored: Option<&'a Stored>,
    /// The routed experts at the stage's block level saved once from the release (`SavedExperts`: Qwen4's block levels, whose row saves no level), read in
    /// place of packing them from the release at every start. None: packed from the checkpoint as it loads.
    pub saved: Option<&'a SavedExperts>,
}

impl Held<'_> {
    /// The layout of a block's matrices besides its routed experts', which are at `level`, where they are packed here: by the table a saved directory says (`Parts::of_save`: at penguin it keeps
    /// them in bf16; `Parts::silent` where it says none), else the family's, with `rest`. A saved directory's pack of one is read in the layout it was saved in (`pack_as`), whatever this says.
    fn dense(&self, v7: V7, level: Layout) -> Layout {
        if let Some(said) = v7.and_then(|(l, m)| crate::parts::Parts::of_save(m, *l).ok().flatten()) {
            return said.at(crate::parts::Part::Shared);
        }
        let table = |f| match (v7.is_some(), self.rest) {
            (true, _) => crate::parts::Parts::silent(f, true, level),
            (false, Some(t)) => t,
            (false, None) => crate::parts::Parts::of(f, true, level),
        };
        self.family.map_or(level, |f| table(f).at(crate::parts::Part::Shared))
    }
}

/// The format of a block level's routed experts saved once (`save_experts`), the glyd.json of their directory.
pub const EXPERTS_FORMAT: &str = "glyd-experts/1";

/// A matrix of a block of experts as `Joined` or `RowsJoined` holds it, but its bytes: its layout's tag, its tiers' words (a row layout has none), its
/// experts, rows and columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JoinedShape {
    tag: u32,
    tiers: [u32; 3],
    experts: usize,
    rows: usize,
    cols: usize,
}

/// The routed experts of a model at a block level, saved once from the release by `save_experts` (src/store.rs `experts_saved`: the cache's copy of the
/// release at the level's layout, `ORG--NAME-REVISION-LAYOUT`) and read back by `held` as `block_packs` would make them: glyd.json (`EXPERTS_FORMAT`,
/// the layout, the release's repo and revision, a record a block of experts: its number among the model's blocks of experts, its file and its two
/// matrices' shapes, and which fit chose their codes: `glyd_gpu::save::fit_of`, 1 where it names none, as the copies made before it did not) and a file a
/// block of experts (`experts-MMMM.safetensors`: the first matrices' codes and scales, then the second's, U8).
pub struct SavedExperts {
    pub dir: std::path::PathBuf,
    pub layout: Layout,
    pub fit: u64,
    blocks: std::collections::BTreeMap<usize, (String, JoinedShape, JoinedShape, bool)>,
}

impl SavedExperts {
    /// The saved experts in `dir`, where it holds them whole (its glyd.json is written last), else None.
    pub fn open(dir: &std::path::Path) -> Result<Option<SavedExperts>> {
        let Ok(text) = std::fs::read_to_string(dir.join("glyd.json")) else { return Ok(None) };
        let m = glyd_gpu::json::parse(&text).map_err(|e| Error(format!("{}: glyd.json: {e}", dir.display())))?;
        if m.get("format").and_then(Value::as_str) != Some(EXPERTS_FORMAT) {
            return Ok(None);
        }
        let what = |why: String| Error(format!("{}: glyd.json: {why}", dir.display()));
        let layout = m
            .get("layout")
            .and_then(Value::as_str)
            .and_then(crate::levels::layout_of)
            .filter(|l| matches!(l, Layout::Int6 | Layout::Int5 | Layout::Int4))
            .ok_or_else(|| what("no block layout".into()))?;
        let shape = |v: Option<&Value>, k: usize| -> Result<JoinedShape> {
            let v = v.ok_or_else(|| what(format!("block {k}: a matrix's shape is missing")))?;
            let n = |f: &str| v.get(f).and_then(Value::as_u64).ok_or_else(|| what(format!("block {k}: no {f}")));
            let t = v.get("tiers").and_then(Value::as_u64s).filter(|t| t.len() == 3).ok_or_else(|| what(format!("block {k}: no tiers")))?;
            Ok(JoinedShape {
                tag: n("tag")? as u32,
                tiers: [t[0] as u32, t[1] as u32, t[2] as u32],
                experts: n("experts")? as usize,
                rows: n("rows")? as usize,
                cols: n("cols")? as usize,
            })
        };
        let mut blocks = std::collections::BTreeMap::new();
        for r in m.get("blocks").and_then(Value::as_array).ok_or_else(|| what("no blocks".into()))? {
            let k = r.get("moe").and_then(Value::as_u64).ok_or_else(|| what("a block with no number".into()))? as usize;
            let file = r.get("file").and_then(Value::as_str).filter(|f| !f.is_empty() && !f.contains('/') && *f != "..");
            let file = file.ok_or_else(|| what(format!("block {k}: no file")))?.to_string();
            let rows_down = r.get("down_rows").and_then(Value::as_bool).unwrap_or(false);
            blocks.insert(k, (file, shape(r.get("up"), k)?, shape(r.get("down"), k)?, rows_down));
        }
        let fit = m.get("fit").and_then(Value::as_u64).unwrap_or(1);
        Ok(Some(SavedExperts { dir: dir.to_path_buf(), layout, fit, blocks }))
    }

    /// Whether an earlier packer than this glyd's chose the codes: the same bytes to read, further from the release's weights. (A later glyd's copy is as good as
    /// this one's at least, and is not made again.)
    pub fn earlier(&self) -> bool {
        self.fit < glyd_gpu::save::fit_of(self.layout)
    }

    /// `read`, which must hold it.
    fn of_block(&self, moe: usize) -> Result<(Joined, DownHost)> {
        self.read(moe)?.ok_or_else(|| Error(format!("{}: no experts saved of block {moe}", self.dir.display())))
    }

    /// The block of experts `moe` (its number among the model's blocks of experts) as `block_packs` makes it, read from its file; None where it is not saved.
    pub fn read(&self, moe: usize) -> Result<Option<(Joined, DownHost)>> {
        let Some((file, up, down, rows_down)) = self.blocks.get(&moe) else { return Ok(None) };
        let path = self.dir.join(file);
        let f = glyd_gpu::safetensors::File::open(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let read = |n: &str| -> Result<Vec<u8>> {
            let t = f.get(n).ok_or_else(|| Error(format!("{}: no {n}", path.display())))?;
            f.read(t).map_err(|e| Error(format!("{}: {n}: {e}", path.display())))
        };
        let ju = Joined {
            tag: up.tag,
            tiers: up.tiers,
            experts: up.experts,
            rows: up.rows,
            cols: up.cols,
            data: read("up.data")?,
            scales: read("up.scales")?,
            from: Default::default(),
        };
        let (data, scales) = (read("down.data")?, read("down.scales")?);
        let jd = if *rows_down {
            DownHost::Rows(RowsJoined { tag: down.tag, experts: down.experts, rows: down.rows, cols: down.cols, data, scales, from: Default::default() })
        } else {
            DownHost::Block(Joined {
                tag: down.tag,
                tiers: down.tiers,
                experts: down.experts,
                rows: down.rows,
                cols: down.cols,
                data,
                scales,
                from: Default::default(),
            })
        };
        // (each matrix's bytes as its layout makes them for its shape: a file cut short or of another shape is refused, never read as experts)
        for (what, s, d, sc) in [("first", up, &ju.data[..], &ju.scales[..]), ("second", down, jd.bytes()[0], jd.bytes()[1])] {
            if *rows_down && what == "second" {
                if d.is_empty() || d.len() % s.experts.max(1) != 0 || sc.len() % s.experts.max(1) != 0 {
                    return err(format!("{}: the second matrices are {} and {} bytes for {} experts", path.display(), d.len(), sc.len(), s.experts));
                }
                continue;
            }
            let (db, sb) = crate::moe::expert_strides(s.tag, s.rows, s.cols)?;
            if d.len() as u64 != db * s.experts as u64 || sc.len() as u64 != sb * s.experts as u64 {
                return err(format!(
                    "{}: the {what} matrices are {} and {} bytes, where {} experts of {} x {} take {} and {}",
                    path.display(),
                    d.len(),
                    sc.len(),
                    s.experts,
                    s.rows,
                    s.cols,
                    db * s.experts as u64,
                    sb * s.experts as u64
                ));
            }
        }
        Ok(Some((ju, jd)))
    }

    /// The blocks of experts it holds.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// The routed experts of the release in `release` (its config.json `m`, parsed once) packed at the block level `level` as `held` packs them (`block_packs`:
/// each expert's packs joined, a relu squared expert's second matrices in the row layout) and saved into `out`, a file a block of experts, its glyd.json
/// last (`SavedExperts`); `said` is told each block saved and the bytes written so far. The model's draft head's experts are not saved (the one-GPU route
/// loads none). What `store::save_experts` makes once into the cache.
pub fn save_experts(
    release: &std::path::Path,
    m: &crate::runtime::config::ModelConfig,
    level: Layout,
    out: &std::path::Path,
    source: (&str, Option<&str>),
    said: &dyn Fn(usize, usize, u64),
) -> Result<u64> {
    if !matches!(level, Layout::Int6 | Layout::Int5 | Layout::Int4) {
        return err(format!("the experts are saved at kestrel, linnet or wren: {} is asked", level.name()));
    }
    let (kinds, _) = crate::runtime::describe::describe_dir_of(release, m)?;
    let ck = Checkpoint::open(release).map_err(|e| Error(format!("{}: {e}", release.display())))?;
    if crate::weights::v7_manifest(release)?.is_some() {
        return err(format!("{}: a glyd-v7 directory, whose experts are packed already", release.display()));
    }
    let nl = m.layers().unwrap_or(0);
    let all: Vec<_> = of_ffn_layers(&kinds, (0, nl)).collect();
    std::fs::create_dir_all(out).map_err(|e| Error(format!("{}: {e}", out.display())))?;
    let mut recs = Vec::new();
    let mut bytes = 0u64;
    // (a layer's file is written while the next layer's experts are packed: at most one waits beside the one that is written)
    let write = |(file, ju, jd): (String, Joined, DownHost)| -> Result<()> {
        let [dd, ds] = jd.bytes();
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
            ("up.data", "U8", vec![ju.data.len() as u64], &ju.data[..]),
            ("up.scales", "U8", vec![ju.scales.len() as u64], &ju.scales[..]),
            ("down.data", "U8", vec![dd.len() as u64], dd),
            ("down.scales", "U8", vec![ds.len() as u64], ds),
        ];
        crate::pack::write_safetensors(&out.join(&file), &[("format", "glyd-experts".to_string())], &tensors).map(|_| ())
    };
    std::thread::scope(|scope| -> Result<()> {
        let (to, from) = std::sync::mpsc::sync_channel::<(String, Joined, DownHost)>(0);
        let writer = scope.spawn(move || from.iter().try_for_each(write));
        let packed = (|| -> Result<()> {
            for (i, (ix, moe, roles)) in all.iter().enumerate() {
                let (ju, jd) = level_packs(moe, roles, &ck, None, level, &PLAIN)?;
                let file = format!("experts-{:04}.safetensors", ix.moe);
                let [dd, ds] = jd.bytes().map(<[u8]>::len);
                bytes += (ju.data.len() + ju.scales.len() + dd + ds) as u64;
                let shape = |s: JoinedShape| {
                    Value::Object(vec![
                        ("tag".into(), Value::from(s.tag as u64)),
                        ("tiers".into(), Value::Array(s.tiers.iter().map(|&t| Value::from(t as u64)).collect())),
                        ("experts".into(), Value::from(s.experts as u64)),
                        ("rows".into(), Value::from(s.rows as u64)),
                        ("cols".into(), Value::from(s.cols as u64)),
                    ])
                };
                let up = JoinedShape { tag: ju.tag, tiers: ju.tiers, experts: ju.experts, rows: ju.rows, cols: ju.cols };
                let (down, rows) = match &jd {
                    DownHost::Block(j) => (JoinedShape { tag: j.tag, tiers: j.tiers, experts: j.experts, rows: j.rows, cols: j.cols }, false),
                    DownHost::Rows(j) => (JoinedShape { tag: j.tag, tiers: [0; 3], experts: j.experts, rows: j.rows, cols: j.cols }, true),
                };
                recs.push(Value::Object(vec![
                    ("moe".into(), Value::from(ix.moe as u64)),
                    ("layer".into(), Value::from(ix.layer as u64)),
                    ("file".into(), Value::from(file.as_str())),
                    ("up".into(), shape(up)),
                    ("down".into(), shape(down)),
                    ("down_rows".into(), Value::Bool(rows)),
                ]));
                said(i + 1, all.len(), bytes);
                // (a writer that is gone says why itself)
                if to.send((file, ju, jd)).is_err() {
                    break;
                }
            }
            Ok(())
        })();
        drop(to);
        let written = writer.join().unwrap_or_else(|_| err("the thread that writes the experts ended"));
        written.and(packed)
    })?;
    let manifest = Value::Object(vec![
        ("format".into(), Value::from(EXPERTS_FORMAT)),
        ("level".into(), Value::from(crate::levels::name_of(level))),
        ("layout".into(), Value::from(level.name())),
        ("fit".into(), Value::from(glyd_gpu::save::fit_of(level))),
        ("source".into(), Value::Object(vec![("repo".into(), Value::from(source.0)), ("revision".into(), source.1.map_or(Value::Null, Value::from))])),
        ("blocks".into(), Value::Array(recs)),
    ]);
    std::fs::write(out.join("glyd.json"), glyd_gpu::json::to_compact(&manifest)).map_err(|e| Error(format!("{}: {e}", out.display())))?;
    Ok(bytes)
}

/// A block of experts' two matrices at the block level `level` as `held` packs them from the release (`block_packs`), the experts every token takes after
/// the routed ones (`kinds::Moe::sink`) among them.
fn level_packs(m: &kinds::Moe, roles: &[(String, Source)], ck: &Checkpoint, v7: V7, level: Layout, st: &Stored) -> Result<(Joined, DownHost)> {
    let (up, down) = stacks(m, roles, st)?;
    block_packs(&up, &down, ck, v7, m.experts + m.sink, level, m)
}

/// The tensors of a block of experts' first and second matrices, by its roles.
fn stacks<'a>(m: &kinds::Moe, roles: &'a [(String, Source)], st: &'a Stored) -> Result<(Stacked<'a>, Stacked<'a>)> {
    let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
    let up_role = if m.expert.gated { "experts_gate_up" } else { "experts_up" };
    let (mut up, mut down) = (Stacked::stored(find(up_role), m.experts, up_role, st)?, Stacked::stored(find("experts_down"), m.experts, "experts_down", st)?);
    if m.sink > 0 {
        up = up.then(Stacked::stored(find("sink_gate_up"), m.sink, "sink_gate_up", st)?, m.sink, m.experts)?;
        down = down.then(Stacked::stored(find("sink_down"), m.sink, "sink_down", st)?, m.sink, m.experts)?;
    }
    Ok((up, down))
}

/// A block's experts at a block level as the host makes them, before any of them is copied to the GPU or pinned: the two matrices' packs (`block_packs`).
type Made = (Joined, DownHost);

/// The blocks' experts made in order on a thread of their own, a block ahead of the one the loading thread copies (`blocks`): each with its block's number.
type Ahead = std::sync::mpsc::Receiver<Result<(usize, Made)>>;

/// The blocks of experts `list` (each its place, its kind, its roles) as `block` holds them one after another. Where they are at a block level packed here, the next
/// block's experts are read and packed while this one's are copied to the GPU or to pinned memory: the same bytes in the same order, one block's more of
/// the computer's memory at a time, and never beside the last block, when a cache's memory is at its fullest.
pub fn blocks<'a>(
    list: impl Iterator<Item = (Ix, &'a kinds::Moe, &'a [(String, Source)])>,
    hidden: usize,
    ck: &Checkpoint,
    level: Layout,
    h: &Held,
) -> Result<Vec<Box<dyn MoeBlock>>> {
    let list: Vec<_> = list.collect();
    let all = |ahead: Option<&Ahead>| -> Result<Vec<Box<dyn MoeBlock>>> {
        list.iter()
            .map(|&(ix, m, roles)| {
                crate::status::STATUS.beat(); // (a block of experts takes seconds to read)
                block_of(m, roles, hidden, ck, level, (ix, h), ahead)
            })
            .collect()
    };
    let packed = matches!(level, Layout::Int6 | Layout::Int5 | Layout::Int4) && h.hb.is_none() && h.codes.is_none();
    let v7 = crate::weights::v7_manifest(&ck.dir)?;
    let (st, saved) = (h.stored.unwrap_or(&PLAIN), h.saved);
    // (what cannot be asked of a block's tensors is said where the block is loaded, in its own words)
    let ahead = |m: &kinds::Moe, roles| m.experts_from.is_none() && worth_ahead(m, roles, ck, v7.as_ref(), level, st).unwrap_or(false);
    if !packed || list.len() < 2 || !list.iter().all(|x| ahead(x.1, x.2)) {
        return all(None);
    }
    let make = |i: usize| -> Result<(usize, Made)> {
        let (ix, m, roles) = list[i];
        let made = match saved {
            Some(s) => s.of_block(ix.moe)?,
            None => level_packs(m, roles, ck, v7.as_ref(), level, st)?,
        };
        Ok((ix.moe, made))
    };
    one_ahead(list.len(), make, |rx| all(Some(rx)))
}

/// Whether a block's experts are to be made ahead of their turn: not where the GPU has both matrices already (src/kept.rs), nor where the computer's free memory
/// is less than four blocks of them (at a byte a weight, more than any block level takes).
fn worth_ahead(m: &kinds::Moe, roles: &[(String, Source)], ck: &Checkpoint, v7: V7, level: Layout, st: &Stored) -> Result<bool> {
    let ((up, down), e) = (stacks(m, roles, st)?, m.experts + m.sink);
    let there = |s: &Stacked| crate::kept::has(&crate::kept::name(&ck.dir, || format!("{} experts {}", s.name(), level.name())));
    let weights = |s: &Stacked| s.dims(ck, v7, e).map(|(r, c)| (e * r * c) as u64);
    let block = weights(&up)? + weights(&down)?;
    Ok(!(there(&up) && there(&down)) && crate::offload::host_memory().is_none_or(|free| free / 4 >= block))
}

/// The experts and the shared expert held in the library's FP8 format as released (src/f8.rs: E4M3 bytes bit for bit, their 128 x 128 block scales), where the
/// description names each matrix's scales (`Described::scales`) and the level is the lossless one; packed on `dev` by `lib`. Elsewhere (no such scales, a
/// block level, none given) an FP8 matrix is held as the bf16 it dequantises to. The experts are a tensor (or its rows) an expert, or stacks of them
/// all a layer with an fp32 scale a block of each expert's matrix (`F8Src`: Step5's release, whose weights no bf16 holds).
#[derive(Clone, Copy)]
pub struct F8<'a> {
    pub scales: &'a std::collections::BTreeMap<String, String>,
    pub dev: &'a Dev,
    pub lib: &'a crate::ffi::Lib,
}

/// A role's experts as the FP8 holding reads them: a tensor (or its rows stacked) an expert, each with its own tensor of block scales (`Each`: GLM's
/// releases); or stacks of them all, the parts of each expert's matrix in order, each [experts, its rows, cols] in E4M3 with one tensor of fp32 scales
/// [experts, rows / 128, cols / 128] beside it (`Stacks`: Step5's `moe.gate_proj.weight` and `moe.up_proj.weight` one role, its `moe.down_proj.weight`
/// another, their scales `X_scale_inv`), an expert's rows and its rows of the scales read by their range of the file alone.
#[derive(Clone)]
enum F8Src<'a> {
    Each(&'a [Vec<String>]),
    Stacks(Vec<&'a str>),
}

/// The fp32 block scales of the stack of experts `n` where the checkpoint holds it in FP8 with a scale a block of 128 x 128 of each expert's matrix:
/// E4M3 [experts, rows, cols], the rows and columns whole 128s, and the scales `scales` names for it F32 [experts, rows / 128, cols / 128] (a block
/// tiles an expert's own rows and columns, never two experts'). The scales' name, an expert's rows and its columns; None for any other tensor (a stack
/// of bf16; one with a byte's scale a run, `stack_scales`). The header alone is read.
pub(crate) fn stack_blocks<'a>(scales: &'a std::collections::BTreeMap<String, String>, ck: &Checkpoint, n: &str) -> Option<(&'a str, usize, usize)> {
    let s = scales.get(n)?;
    let ((_, t), (_, sc)) = (ck.get(n)?, ck.get(s)?);
    let [e, r, c] = t.shape[..] else { return None };
    let whole = r > 0 && c > 0 && r.is_multiple_of(128) && c.is_multiple_of(128);
    (t.dtype == "F8_E4M3" && sc.dtype == "F32" && whole && sc.shape == [e, r / 128, c / 128]).then_some((s.as_str(), r as usize, c as usize))
}

/// `members`' E4M3 bytes stacked by rows and their fp32 block scales (`F8::read`), the scales those `scales` names for each.
fn f8_read(scales: &std::collections::BTreeMap<String, String>, ck: &Checkpoint, members: &[String]) -> Result<(Vec<u8>, Vec<f32>)> {
    let (mut q, mut sc) = (Vec::new(), Vec::new());
    for n in members {
        let s = scales.get(n).ok_or_else(|| Error(format!("{n}: no block scales named")))?;
        q.extend(io(ck.read(n))?);
        sc.extend(crate::kern_glm::f32_bytes(ck, s)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
    }
    Ok((q, sc))
}

/// The matrix of each of `experts` experts whose parts are the stacks `names` in order (`F8Src::Stacks`), as the FP8 format takes it: its rows (the
/// parts' sum) and columns, where every stack is of that many experts in E4M3 with fp32 block scales (`stack_blocks`) and of one width; None otherwise.
fn f8_stack_shape(scales: &std::collections::BTreeMap<String, String>, ck: &Checkpoint, names: &[&str], experts: usize) -> Option<(usize, usize)> {
    let (mut rows, mut cols) = (0, 0);
    for n in names {
        let (_, r, c) = stack_blocks(scales, ck, n)?;
        if ck.get(n)?.1.shape[0] as usize != experts || (cols != 0 && c != cols) {
            return None;
        }
        (rows, cols) = (rows + r, c);
    }
    (rows > 0).then_some((rows, cols))
}

/// Expert `e`'s E4M3 bytes of the stacks `names`, one part's rows under the other's, and its fp32 block scales stacked alike ([rows / 128, cols / 128]
/// in all): the bytes `F8::read` gives of the same matrix stored a tensor an expert. Each by its range of its file alone (a layer's stack of a large
/// release is gigabytes, never read whole).
fn f8_stack_expert(scales: &std::collections::BTreeMap<String, String>, ck: &Checkpoint, names: &[&str], e: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    let (mut q, mut sc) = (Vec::new(), Vec::new());
    let rows = |t: &str, a: usize, b: usize| -> Result<Vec<u8>> {
        let (f, i) = ck.rows(t, a, b).map_err(|x| Error(format!("{t}: rows {a}..{b}: {x}")))?;
        f.read(&i).map_err(|x| Error(format!("{t}: rows {a}..{b}: {x}")))
    };
    for n in names {
        let (s, r, _) = stack_blocks(scales, ck, n).ok_or_else(|| Error(format!("{n}: no stack of experts in FP8 with an fp32 scale a block of 128 x 128")))?;
        q.extend(rows(n, e * r, (e + 1) * r)?);
        sc.extend(rows(s, e * r / 128, (e + 1) * r / 128)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
    }
    Ok((q, sc))
}

impl F8<'_> {
    /// The matrix of `members` stacked by rows as the FP8 format takes it: its rows and columns, where every member is E4M3 with block scales of 128 x 128 that
    /// the description names, and the rows of each and the columns are 128s; None otherwise.
    fn shape(&self, ck: &Checkpoint, members: &[String]) -> Result<Option<(usize, usize)>> {
        let (mut rows, mut cols) = (0, 0);
        for n in members {
            let (Some((_, t)), Some(s)) = (ck.get(n), self.scales.get(n)) else { return Ok(None) };
            let Some((_, st)) = ck.get(s) else { return Ok(None) };
            let (r, c) = match t.shape[..] {
                [r, c] => (r as usize, c as usize),
                _ => return Ok(None),
            };
            if t.dtype != "F8_E4M3"
                || !r.is_multiple_of(128)
                || !c.is_multiple_of(128)
                || (cols != 0 && c != cols)
                || st.shape != [r as u64 / 128, c as u64 / 128]
            {
                return Ok(None);
            }
            (rows, cols) = (rows + r, c);
        }
        Ok((rows > 0).then_some((rows, cols)))
    }

    /// `members`' E4M3 bytes stacked by rows and their fp32 block scales ([rows / 128, cols / 128] each, stacked alike), as `shape` takes them.
    fn read(&self, ck: &Checkpoint, members: &[String]) -> Result<(Vec<u8>, Vec<f32>)> {
        f8_read(self.scales, ck, members)
    }

    /// The matrix of `members` stacked by rows ([rows, cols], `shape`'s) packed: this GPU's slice of its rows, whole blocks of 128 for the scales, where every layer
    /// is across a group of GPUs (`tp_rows`).
    fn mat(&self, ck: &Checkpoint, members: &[String], rows: usize, cols: usize) -> Result<crate::f8::F8Mat> {
        let (q, sc) = self.read(ck, members)?;
        let (r0, rn) = f8_tp_rows(rows)?;
        let gc = cols.div_ceil(128);
        let mut m = crate::f8::F8Mat::pack(
            self.dev,
            self.lib,
            &q[r0 * cols..(r0 + rn) * cols],
            &sc[r0 / 128 * gc..(r0 + rn) / 128 * gc],
            rn,
            cols,
            cfg!(feature = "dev"),
        )?;
        if rn < rows {
            m.tp_rows = rows;
        }
        Ok(m)
    }

    /// An expert's matrix of the role `src` as the FP8 format takes it ([rows, cols], of `experts` experts): `shape` of its first expert's members, or
    /// the stacks' (`f8_stack_shape`); None where the role is not so stored.
    fn shape_of(&self, ck: &Checkpoint, src: &F8Src, experts: usize) -> Result<Option<(usize, usize)>> {
        match src {
            F8Src::Each(v) => self.shape(ck, &v[0]),
            F8Src::Stacks(names) => Ok(f8_stack_shape(self.scales, ck, names, experts)),
        }
    }

    /// Expert `e`'s E4M3 bytes and fp32 block scales of the role `src`: `read` of its members, or its rows of the stacks (`f8_stack_expert`).
    fn read_of(&self, ck: &Checkpoint, src: &F8Src, e: usize) -> Result<(Vec<u8>, Vec<f32>)> {
        match src {
            F8Src::Each(v) => self.read(ck, &v[e]),
            F8Src::Stacks(names) => f8_stack_expert(self.scales, ck, names, e),
        }
    }

    /// Every expert's matrix (`src`: `experts` of them, [rows, cols] each) stacked and packed as one (`F8Mat::moe`): this GPU's slice of each expert's
    /// rows where every layer is across a group of GPUs.
    fn stack(&self, ck: &Checkpoint, src: &F8Src, experts: usize, rows: usize, cols: usize) -> Result<crate::f8::F8Mat> {
        let (r0, rn) = f8_tp_rows(rows)?;
        let gc = cols.div_ceil(128);
        let (mut q, mut sc) = (Vec::with_capacity(experts * rn * cols), Vec::with_capacity(experts * rn / 128 * gc));
        for e in 0..experts {
            let (eq, es) = self.read_of(ck, src, e)?;
            if eq.len() != rows * cols || es.len() != rows / 128 * gc {
                return err(format!("expert {e}: {} FP8 bytes and {} scales, where a matrix of {rows} x {cols} is read", eq.len(), es.len()));
            }
            q.extend_from_slice(&eq[r0 * cols..(r0 + rn) * cols]);
            sc.extend_from_slice(&es[r0 / 128 * gc..(r0 + rn) / 128 * gc]);
        }
        let mut m = crate::f8::F8Mat::pack(self.dev, self.lib, &q, &sc, experts * rn, cols, cfg!(feature = "dev"))?;
        if rn < rows {
            m.tp_rows = rows;
        }
        Ok(m)
    }

    /// Every expert's matrix packed on its own for the expert cache's places (`F8Places`, src/tiering.rs), on one GPU.
    fn places(&self, ck: &Checkpoint, src: &F8Src, experts: usize, rows: usize, cols: usize) -> Result<crate::f8::F8Places> {
        if f8_tp_rows(rows)?.1 < rows {
            return err("FP8 experts in the expert cache: on one GPU a layer, not sliced across GPUs");
        }
        crate::f8::F8Places::pack(
            self.dev,
            self.lib,
            experts,
            rows,
            cols,
            &mut |a, b| {
                let (mut q, mut sc) = (Vec::new(), Vec::new());
                for e in a..b {
                    let (eq, es) = self.read_of(ck, src, e)?;
                    q.extend(eq);
                    sc.extend(es);
                }
                Ok((q, sc))
            },
            cfg!(feature = "dev"),
        )
    }
}

/// This GPU's rows of an FP8 matrix of `rows` where it is a GPU of a group (src/dynamic/tp.rs): its slice in whole blocks of 128 rows (the scales'); all of
/// them on a GPU on its own.
fn f8_tp_rows(rows: usize) -> Result<(usize, usize)> {
    match super::tp::slicer() {
        None => Ok((0, rows)),
        Some(s) if rows.is_multiple_of(128 * s.n) => Ok(s.rows(rows)),
        Some(s) => err(format!("an FP8 matrix of {rows} rows across {} GPUs: each GPU's rows whole blocks of 128 are wanted", s.n)),
    }
}

/// A role's experts as the checkpoint holds them: a tensor (or its rows stacked) an expert, or one tensor of them all [experts, rows, cols]; or (`Parts`)
/// tensors of them [count, rows, cols] one after another, each expert's rows as stored or two halves interleaved (`describe::Source::Deinterleaved`:
/// Inkling's gate and up, put back as the gate's rows then the up's), a block's experts every token takes after its routed ones (`kinds::Moe::sink`); or
/// (`Turned`) one tensor of them all whose every matrix is stored transposed, [experts, cols, rows] (`describe::Source::Transposed` of a stack: Ergo's),
/// each expert's turned as it is read; or (`Then`) the first experts one form's and the rest another's (a save's routed experts, a pack an expert, then the
/// experts every token takes, which a save keeps stacked as the release does). A stack the description names scales for (`One`, `Parts`: the stored
/// formats `Stored`) holds FP8 (E4M3) with a byte's power-of-two scale a run of a row (MXFP8: Ergo's and Inkling 2's releases), or FP4 (E2M1) codes two
/// a byte with such a scale a run of 32 (MXFP4: Ergo's), each expert's rows decoded to bf16 as they are read (`stack_rows`).
enum Stacked<'a> {
    Each(&'a [Vec<String>], &'a Stored),
    One(&'a str, &'a Stored),
    Parts(Vec<(&'a str, usize, bool)>, &'a Stored),
    Turned(&'a str),
    Then(Box<Stacked<'a>>, usize, Box<Stacked<'a>>),
    /// Stacks that are the parts of each expert's matrix in order, each [experts, its rows, cols] (`describe::Source::Rows` of stacks: Step5's gate
    /// and up): expert e's rows of the first, then its rows of the next, each read as `One`'s are.
    Beside(&'a [String], &'a Stored),
}

/// No stored formats named: every matrix by the checkpoint's own names.
static PLAIN: Stored = Stored { scales: std::collections::BTreeMap::new(), block: None, shards: std::collections::BTreeMap::new() };

/// The scales a stack of experts stored quantized is read by, where the description names them for it (`st`), with the columns of an expert's matrix
/// and whether the stack holds 4-bit codes: FP8 (E4M3) [experts, rows, cols] with a byte's power-of-two scale (U8 or F8_E8M0, 2^(b - 127):
/// `formats::e8m0`) a run of `cols / runs` values of a row, [experts, rows, runs] (MXFP8); or FP4 (E2M1) codes two a byte, U8 [experts, rows, cols / 2],
/// with such a scale a run of 32 values of a row, [experts, rows, cols / 32] (MXFP4). The scales' name, `runs`, `cols` and whether FP4. None for a
/// stack of bf16 (a random model's of a release stored quantized too: its description names the scales, its checkpoint holds bf16). An error where
/// the scales named are not of that form.
fn stack_scales<'a>(ck: &Checkpoint, st: &'a Stored, n: &str) -> Result<Option<(&'a str, usize, usize, bool)>> {
    // (FP8 with an fp32 scale a block: held as released by the FP8 holding (`F8Src::Stacks`), never decoded to bf16)
    if stack_blocks(&st.scales, ck, n).is_some() {
        return err(format!("{n}: {}", super::lower::STACKED_F8_BLOCKS_PENGUIN_ONLY));
    }
    let (Some(s), Some((_, t))) = (st.scales.get(n), ck.get(n)) else { return Ok(None) };
    let fp4 = t.dtype == "U8";
    if t.dtype != "F8_E4M3" && !fp4 {
        return Ok(None);
    }
    let (_, sc) = ck.get(s).ok_or_else(|| Error(format!("{n}: no tensor {s}, its scales")))?;
    let bytes = matches!(sc.dtype.as_str(), "U8" | "F8_E8M0");
    match (&t.shape[..], &sc.shape[..]) {
        ([e, r, c], [se, sr, runs]) if !fp4 && bytes && (e, r) == (se, sr) && *runs > 0 && c % runs == 0 => {
            Ok(Some((s.as_str(), *runs as usize, *c as usize, false)))
        }
        ([e, r, c], [se, sr, runs]) if fp4 && bytes && (e, r) == (se, sr) && *runs > 0 && *c == runs * 16 => {
            Ok(Some((s.as_str(), *runs as usize, *c as usize * 2, true)))
        }
        _ => err(format!(
            "{n}: {} {:?} with its scales {s} {} {:?}, where experts stacked in FP8 take a byte's power-of-two scale a run of each row, and in 4-bit \
             codes two a byte one a run of 32",
            t.dtype, t.shape, sc.dtype, sc.shape
        )),
    }
}

/// Rows `a..b` of the stack of experts `n` seen as [experts rows, cols], as bf16 words into `out`: bf16 as stored; FP8 with its byte scales (`stack_scales`)
/// each weight its byte's E4M3 value times its run's power of two, that f32 product rounded to bf16 once (to nearest, ties to even: exact, a value of four
/// significant bits times a power of two; `formats::fp8_blocks`), as the readers of the release dequantise it to bf16 (the E4M3 value in f32 times
/// `exp2(scale - 127)` in f32, then rounded to bf16); FP4 codes two a byte with their byte scales each weight its code's E2M1 value (a row's even column
/// in its byte's low four bits) times its run of 32's power of two, the same product, exact (`glyd_gpu::fp8::dequant_fp4`), as the readers of the
/// MXFP4 release dequantise it. Each read by its range of the file alone.
fn stack_rows(ck: &Checkpoint, st: &Stored, n: &str, (a, b): (usize, usize), cols: usize, out: &mut [u16]) -> Result<()> {
    let Some((s, runs, width, fp4)) = stack_scales(ck, st, n)? else {
        return ck.read_rows_bf16(n, a, b, out).map_err(|x| Error(format!("{n}: rows {a}..{b}: {x}")));
    };
    if width != cols || out.len() != (b - a) * cols {
        return err(format!("{n}: rows {a}..{b} of {width} columns, where {} weights of rows of {cols} are read", out.len()));
    }
    let read = |t: &str| -> Result<Vec<u8>> {
        let (f, i) = ck.rows(t, a, b).map_err(|x| Error(format!("{t}: rows {a}..{b}: {x}")))?;
        f.read(&i).map_err(|x| Error(format!("{t}: rows {a}..{b}: {x}")))
    };
    if fp4 {
        let scales: Vec<f32> = read(s)?.iter().map(|&e| crate::formats::e8m0(e)).collect();
        return glyd_gpu::fp8::dequant_fp4(&read(n)?, &scales, b - a, cols, out).map_err(|e| Error(format!("{n}: rows {a}..{b}: {e}")));
    }
    let w = crate::formats::fp8_blocks(&read(n)?, &read(s)?, b - a, cols, [1, cols / runs]).map_err(|e| e.context(&format!("{n}: rows {a}..{b}")))?;
    out.copy_from_slice(&w);
    Ok(())
}

impl Stacked<'_> {
    #[cfg(test)]
    fn of<'a>(src: Option<&'a Source>, experts: usize, role: &str) -> Result<Stacked<'a>> {
        Stacked::stored(src, experts, role, &PLAIN)
    }

    /// `of`, an expert's tensors read by the stored formats the model's description names (`st`: `Held::stored`).
    fn stored<'a>(src: Option<&'a Source>, experts: usize, role: &str, st: &'a Stored) -> Result<Stacked<'a>> {
        match src {
            Some(Source::Experts(v)) if v.len() == experts && experts > 0 => Ok(Stacked::Each(v, st)),
            Some(Source::Tensor(n)) => Ok(Stacked::One(n, st)),
            Some(Source::Deinterleaved(n)) => Ok(Stacked::Parts(vec![(n, experts, true)], st)),
            Some(Source::Transposed(n)) => Ok(Stacked::Turned(n)),
            Some(Source::Rows(v)) if v.len() > 1 => Ok(Stacked::Beside(v, st)),
            other => {
                err(format!("the experts' role {role} is {other:?}, where a tensor (or its rows) an expert is, {experts} of them, or one tensor of them all"))
            }
        }
    }

    /// These experts, then `more`'s after them (a block's experts every token takes after its routed ones, `kinds::Moe::sink`): each one tensor of them
    /// all, or (a save's) these a tensor an expert and those one tensor of them all.
    fn then<'a>(self, more: Stacked<'a>, count: usize, experts: usize) -> Result<Stacked<'a>>
    where
        Self: 'a,
    {
        if let (Stacked::Each(..), Stacked::One(..) | Stacked::Parts(..)) = (&self, &more) {
            return Ok(Stacked::Then(Box::new(self), experts, Box::new(more)));
        }
        let parts = |s: Stacked<'a>, n: usize| match s {
            Stacked::One(t, st) => Ok((vec![(t, n, false)], st)),
            Stacked::Parts(p, st) => Ok((p, st)),
            Stacked::Each(..) | Stacked::Turned(_) | Stacked::Then(..) | Stacked::Beside(..) => {
                err("experts every token takes after routed ones a tensor an expert, or stored turned: each kind is wanted as one tensor of them all as stored")
            }
        };
        let ((a, st), (b, _)) = (parts(self, experts)?, parts(more, count)?);
        Ok(Stacked::Parts([a, b].concat(), st))
    }

    /// The role's experts as the FP8 holding reads them (`F8Src`): a tensor (or its rows) an expert, one stack of them all, or the stacks that are
    /// the parts of each expert's matrix; None for a form the holding does not read (stored turned, in parts one after another).
    fn f8_src(&self) -> Option<F8Src<'_>> {
        match self {
            Stacked::Each(v, _) => Some(F8Src::Each(v)),
            Stacked::One(n, _) => Some(F8Src::Stacks(vec![n])),
            Stacked::Beside(v, _) => Some(F8Src::Stacks(v.iter().map(String::as_str).collect())),
            Stacked::Parts(..) | Stacked::Turned(_) | Stacked::Then(..) => None,
        }
    }

    /// The name in an error.
    fn name(&self) -> String {
        match self {
            Stacked::Each(v, _) => v.iter().flatten().cloned().collect::<Vec<_>>().join(" + "),
            Stacked::One(n, _) | Stacked::Turned(n) => n.to_string(),
            Stacked::Parts(p, _) => p.iter().map(|x| x.0).collect::<Vec<_>>().join(" + "),
            Stacked::Beside(v, _) => v.join(" + "),
            Stacked::Then(a, _, b) => format!("{} + {}", a.name(), b.name()),
        }
    }

    /// Expert `e`'s name in an error.
    fn name_of(&self, e: usize) -> String {
        match self {
            Stacked::Each(v, _) => v[e].join(" + "),
            Stacked::One(n, _) | Stacked::Turned(n) => format!("{n}: expert {e}"),
            Stacked::Beside(v, _) => format!("{}: expert {e}", v.join(" + ")),
            Stacked::Parts(..) => match self.part_of(e) {
                Some((n, i, _)) => format!("{n}: expert {i}"),
                None => format!("{}: no expert {e}", self.name()),
            },
            Stacked::Then(a, n, b) => {
                if e < *n {
                    a.name_of(e)
                } else {
                    b.name_of(e - n)
                }
            }
        }
    }

    /// Expert `e` of the parts (`Parts`): its tensor, its place in it and whether its rows are two halves interleaved.
    fn part_of(&self, e: usize) -> Option<(&str, usize, bool)> {
        let Stacked::Parts(p, _) = self else { return None };
        let mut at = e;
        for &(n, count, halves) in p {
            if at < count {
                return Some((n, at, halves));
            }
            at -= count;
        }
        None
    }

    /// An expert's rows and its columns (where a glyd-v7 directory holds it packed, `v7`, its pack's shape).
    fn dims(&self, ck: &Checkpoint, v7: V7, experts: usize) -> Result<(usize, usize)> {
        let stacked = |n: &str, count: usize, st: &Stored| -> Result<(usize, usize)> {
            let (_, t) = ck.get(n).ok_or_else(|| Error(format!("no tensor {n}")))?;
            // (FP8 with an fp32 scale a block of each expert's matrix: its own shape, held as released, `F8Src::Stacks`)
            if let Some((_, r, c)) = stack_blocks(&st.scales, ck, n).filter(|_| t.shape[0] as usize == count) {
                return Ok((r, c));
            }
            let coded = stack_scales(ck, st, n)?;
            if (t.dtype != "BF16" && coded.is_none()) || t.shape.len() != 3 || t.shape[0] as usize != count {
                return err(format!(
                    "{n}: {} {:?}, where the bf16 matrices of {count} experts are stacked (or FP8 ones, or 4-bit codes two a byte, with their byte scales)",
                    t.dtype, t.shape
                ));
            }
            // (4-bit codes' columns are twice their bytes a row)
            Ok((t.shape[1] as usize, coded.map_or(t.shape[2] as usize, |c| c.2)))
        };
        match self {
            Stacked::Each(v, st) => rows_cols(ck, v7, &v[0], st),
            Stacked::One(n, st) => stacked(n, experts, st),
            // (each matrix stored [cols, rows]: the matrix's own shape turned)
            Stacked::Turned(n) => stacked(n, experts, &PLAIN).map(|(c, r)| (r, c)),
            Stacked::Parts(p, st) => {
                let dims = p.iter().map(|&(n, count, _)| stacked(n, count, st)).collect::<Result<Vec<_>>>()?;
                if p.iter().map(|x| x.1).sum::<usize>() != experts || dims.windows(2).any(|w| w[0] != w[1]) || p.iter().any(|x| x.2 && dims[0].0 % 2 != 0) {
                    return err(format!(
                        "{}: {dims:?} for {experts} experts, where their matrices are of one shape (two halves of rows where interleaved)",
                        self.name()
                    ));
                }
                Ok(dims[0])
            }
            // (each stack's rows of an expert one under the other: the rows' sum, of one width)
            Stacked::Beside(v, st) => {
                let dims = v.iter().map(|n| stacked(n, experts, st)).collect::<Result<Vec<_>>>()?;
                if dims.windows(2).any(|w| w[0].1 != w[1].1) {
                    return err(format!("{}: {dims:?} for {experts} experts, where the parts of an expert's matrix are of one width", self.name()));
                }
                Ok((dims.iter().map(|d| d.0).sum(), dims[0].1))
            }
            Stacked::Then(a, n, b) => {
                let (x, y) = (a.dims(ck, v7, *n)?, b.dims(ck, v7, experts.saturating_sub(*n))?);
                if x != y {
                    return err(format!("{}: {x:?} and {y:?}, where the experts' matrices are of one shape", self.name()));
                }
                Ok(x)
            }
        }
    }

    /// Expert `e`'s matrix [rows, cols] (`dims`'), bf16 words: its own tensors, or its rows of the one tensor of them all, read by their range of the file
    /// alone (a layer's stacked tensor of a large release is tens of GB, never read whole; FP8 with its byte scales decoded, `stack_rows`); of the parts
    /// (`Parts`), its tensor's rows, put back in order where they are two halves interleaved.
    fn expert(&self, ck: &Checkpoint, e: usize, rows: usize, cols: usize) -> Result<Vec<u16>> {
        match self {
            Stacked::Each(v, st) => item_words_as(ck, &Item { members: v[e].clone(), rows, cols }, st),
            Stacked::One(n, st) => {
                let mut w = vec![0u16; rows * cols];
                stack_rows(ck, st, n, (e * rows, (e + 1) * rows), cols, &mut w).map_err(|x| x.context(&format!("expert {e}")))?;
                Ok(w)
            }
            Stacked::Parts(_, st) => {
                let (n, i, halves) = self.part_of(e).ok_or_else(|| Error(format!("{}: no expert {e}", self.name())))?;
                let mut w = vec![0u16; rows * cols];
                stack_rows(ck, st, n, (i * rows, (i + 1) * rows), cols, &mut w).map_err(|x| x.context(&format!("expert {i}")))?;
                Ok(if halves { crate::weights::deinterleave_rows(&w, cols) } else { w })
            }
            // (expert e's [cols, rows] as stored: the stack's rows e cols..(e + 1) cols seen as [experts cols, rows], turned)
            Stacked::Turned(n) => {
                let mut w = vec![0u16; rows * cols];
                ck.read_rows_bf16(n, e * cols, (e + 1) * cols, &mut w).map_err(|x| Error(format!("{n}: expert {e}: {x}")))?;
                Ok(crate::weights::turn_words(&w, cols, rows))
            }
            Stacked::Then(a, n, b) => {
                if e < *n {
                    a.expert(ck, e, rows, cols)
                } else {
                    b.expert(ck, e - n, rows, cols)
                }
            }
            // (expert e's rows of each stack in turn, each by its range of its file)
            Stacked::Beside(v, st) => {
                let mut w = vec![0u16; rows * cols];
                let mut at = 0;
                for n in v.iter() {
                    let (r, _) = self.part_dims(ck, n, st)?;
                    if at + r > rows {
                        return err(format!("{}: expert {e}'s parts are more than its {rows} rows", self.name()));
                    }
                    stack_rows(ck, st, n, (e * r, (e + 1) * r), cols, &mut w[at * cols..(at + r) * cols]).map_err(|x| x.context(&format!("expert {e}")))?;
                    at += r;
                }
                if at != rows {
                    return err(format!("{}: expert {e}'s parts are {at} of its {rows} rows", self.name()));
                }
                Ok(w)
            }
        }
    }

    /// A part's rows an expert and its columns (`Beside`'s stack `n`, [experts, rows, cols] as stored, or as it decodes).
    fn part_dims(&self, ck: &Checkpoint, n: &str, st: &Stored) -> Result<(usize, usize)> {
        let (_, t) = ck.get(n).ok_or_else(|| Error(format!("no tensor {n}")))?;
        if let Some((_, r, c)) = stack_blocks(&st.scales, ck, n) {
            return Ok((r, c));
        }
        let coded = stack_scales(ck, st, n)?;
        match t.shape[..] {
            [_, r, c] => Ok((r as usize, coded.map_or(c as usize, |x| x.2))),
            _ => err(format!("{n}: {:?}, where experts' matrices are stacked", t.shape)),
        }
    }

    /// Rows `r0..r0 + rn` of each of the `experts` experts' matrices [rows, cols], stacked [experts rn, cols] (every expert's whole: `r0` 0, `rn` its
    /// rows; a GPU's rows of each across a group of GPUs): an expert at a time, each by its range of the file where the experts are one tensor.
    fn rows_of_each(&self, ck: &Checkpoint, experts: usize, (rows, cols): (usize, usize), r0: usize, rn: usize) -> Result<Vec<u16>> {
        let mut w = Vec::with_capacity(experts * rn * cols);
        for e in 0..experts {
            match self {
                Stacked::Each(..) | Stacked::Parts(..) | Stacked::Turned(_) | Stacked::Then(..) | Stacked::Beside(..) => {
                    w.extend_from_slice(&self.expert(ck, e, rows, cols)?[r0 * cols..(r0 + rn) * cols])
                }
                Stacked::One(n, st) => {
                    let at = w.len();
                    w.resize(at + rn * cols, 0);
                    let (a, b) = (e * rows + r0, e * rows + r0 + rn);
                    stack_rows(ck, st, n, (a, b), cols, &mut w[at..]).map_err(|x| x.context(&format!("expert {e}")))?;
                }
            }
        }
        Ok(w)
    }

    /// The exponents' counts of every expert's matrix (`glyd_gpu::pack::histogram` of the stack), read an expert at a time.
    fn histogram(&self, ck: &Checkpoint, experts: usize, (rows, cols): (usize, usize)) -> Result<[u64; 256]> {
        let mut h = [0u64; 256];
        for e in 0..experts {
            for (a, b) in h.iter_mut().zip(glyd_gpu::pack::histogram(&self.expert(ck, e, rows, cols)?)) {
                *a += b;
            }
        }
        Ok(h)
    }

    /// Every expert's matrix stacked ([experts rows, cols]) as one pack in the tiered layout of the stack's tiers (`h`, `histogram`'s), each step checked:
    /// `pack_tiered_checked`'s bytes of the stack, packed an expert at a time (`pack_tiered_parts_checked`), so that no more than one expert's weights are
    /// held beside the pack.
    fn tiered(&self, ck: &Checkpoint, experts: usize, h: &[u64; 256]) -> Result<Tiered> {
        let (rows, cols) = self.dims(ck, None, experts)?;
        glyd_gpu::pack::pack_tiered_parts_checked(experts, rows, cols, h, &mut |e| self.expert(ck, e, rows, cols))?
            .ok_or_else(|| Error(format!("{}: decoded to other bits than its weights", self.name())))
    }

    /// The tensors (or rows of one) every expert's matrix is stacked of, in order, each expert's of `rows` rows; None where some are stored in another order.
    fn members(&self, ck: &Checkpoint, experts: usize, rows: usize) -> Option<Vec<String>> {
        let part = |n: &str, e: usize, r: usize| crate::weights::rows_member(n, e * r, (e + 1) * r);
        Some(match self {
            Stacked::Each(v, _) => v.concat(),
            Stacked::One(n, _) => vec![part(n, 0, experts * rows)],
            Stacked::Parts(p, _) if p.iter().all(|x| !x.2) => p.iter().map(|x| part(x.0, 0, x.1 * rows)).collect(),
            Stacked::Beside(v, st) => {
                let each = v.iter().map(|n| Some((n, self.part_dims(ck, n, st).ok()?.0))).collect::<Option<Vec<_>>>()?;
                (0..experts).flat_map(|e| each.iter().map(move |&(n, r)| crate::weights::rows_member(n, e * r, (e + 1) * r))).collect()
            }
            Stacked::Then(a, n, b) => [a.members(ck, *n, rows)?, b.members(ck, experts.checked_sub(*n)?, rows)?].concat(),
            Stacked::Parts(..) | Stacked::Turned(_) => return None,
        })
    }

    /// The lossless level's one pack of every expert's matrix stacked, as `pack_words` makes it at `level` of the stack read whole (the smaller of the
    /// tiered and 12-bit layouts at penguin): the tiered pack made an expert at a time (`tiered`) where it is the one `pack_words` keeps, else the stack
    /// read, an expert at a time, and packed whole.
    fn lossless(&self, ck: &Checkpoint, experts: usize, level: Layout) -> Result<Packed> {
        use glyd_gpu::pack::{cold_steps, tiered_bytes, twelve_bytes, COLD_SHARE, STEP};
        let (rows, cols) = self.dims(ck, None, experts)?;
        // (a GGUF file's blocks held at their own size, where the run asks for it: src/gguf_held.rs)
        if let Some(m) = self.members(ck, experts, rows).filter(|_| crate::gguf_held::any()) {
            if let Some(p) = crate::gguf_held::packed(&ck.dir, &m, experts * rows, cols, level)? {
                return Ok(p);
            }
        }
        // (NVFP4 and MXFP4 matrices held as released, where the run asks for it: src/fp4_held.rs)
        if let Some(m) = self.members(ck, experts, rows).filter(|_| crate::fp4_held::any()) {
            if let Some(p) = crate::fp4_held::packed(&ck.dir, &m, experts * rows, cols, level)? {
                return Ok(p);
            }
        }
        if level == Layout::Tiered {
            let h = self.histogram(ck, experts, (rows, cols))?;
            let t = self.tiered(ck, experts, &h)?;
            let steps = experts * rows * cols / STEP;
            if tiered_bytes(&t) <= twelve_bytes(&h, experts * rows, cols) && cold_steps(&t.block_base) * COLD_SHARE.1 <= steps * COLD_SHARE.0 {
                return Ok(Packed {
                    data: t.data,
                    b1: t.blocks,
                    b2: crate::weights::i32_bytes(&t.block_base),
                    words: Words::Tiered { blocks: 0, block_base: 0, tiers: t.tiers },
                    rows: t.rows,
                    cols: t.cols,
                    from: Default::default(),
                });
            }
        }
        pack_words(&self.rows_of_each(ck, experts, (rows, cols), 0, rows)?, experts * rows, cols, level, &self.name())
    }
}

/// A glyd-v7 directory's level and glyd.json, where the checkpoint is one (`weights::v7_manifest`): the packs it holds are read as saved.
type V7<'a> = Option<&'a (Layout, Value)>;

/// Tensor `n`'s [rows, cols]: its shape (a matrix held quantized as the description `st` says: the matrix's it decodes to, `Stored::dims`), or where a
/// glyd-v7 directory holds it packed (`v7`) its weight's as its pack's entry says (a row layout's pack is the weight's transpose).
fn dims_of(ck: &Checkpoint, v7: V7, n: &str, st: &Stored) -> Result<(usize, usize)> {
    if let Some(d) = st.dims(ck, n) {
        return Ok(d);
    }
    if let Some((_, t)) = ck.get(n) {
        return match t.shape[..] {
            [r, c] => Ok((r as usize, c as usize)),
            _ => err(format!("{n}: {:?}, where a matrix is read", t.shape)),
        };
    }
    let key = Pack35::saved(n);
    let e = v7.and_then(|(_, m)| m.get("packs")?.get(key)).ok_or_else(|| Error(format!("{}: no tensor {n} and no pack {key}", ck.dir.display())))?;
    let s = e.get("shape").and_then(Value::as_u64s).filter(|s| s.len() == 2).ok_or_else(|| Error(format!("glyd.json: {key}: no shape")))?;
    let transposed = e.get("layout").and_then(Value::as_str).and_then(crate::weights::entry_layout).is_some_and(|l| l.row_bits().is_some());
    Ok(if transposed { (s[1] as usize, s[0] as usize) } else { (s[0] as usize, s[1] as usize) })
}

/// Each of `members`' [rows, cols] (`dims_of`), where a glyd-v7 directory holds them as one pack under the first's name (a save fuses an expert's gate and
/// up so, `pack::described`): each its tensor's shape as that pack's entry names it.
fn dims_all(ck: &Checkpoint, v7: V7, members: &[String], st: &Stored) -> Result<Vec<(usize, usize)>> {
    let fused = match (v7, members) {
        (Some((_, m)), [first, _, ..]) if ck.get(first).is_none() => m.get("packs").and_then(|p| p.get(Pack35::saved(first))),
        _ => None,
    };
    let Some(e) = fused else { return members.iter().map(|n| dims_of(ck, v7, n, st)).collect() };
    let tensors = e.get("tensors").and_then(Value::as_array).unwrap_or(&[]);
    let shape = |n: &str| tensors.iter().find(|t| t.get("name").and_then(Value::as_str) == Some(n)).and_then(|t| t.get("shape")).and_then(Value::as_u64s);
    // (a member that is rows of a stack of experts, an expert's part of a role held as two stacks (Step5's gate and up, `describe::stack_members`):
    // the entry names the stack, not its rows; the member is those rows of the pack's own width)
    let width = e.get("shape").and_then(Value::as_u64s).filter(|s| s.len() == 2).map(|s| {
        let transposed = e.get("layout").and_then(Value::as_str).and_then(crate::weights::entry_layout).is_some_and(|l| l.row_bits().is_some());
        s[if transposed { 0 } else { 1 }] as usize
    });
    members
        .iter()
        .map(|n| match (shape(n).as_deref(), crate::weights::member_rows(n), width) {
            (Some(&[r, c]), _, _) => Ok((r as usize, c as usize)),
            (None, Some((_, a, b)), Some(cols)) if a < b => Ok((b - a, cols)),
            _ => err(format!("glyd.json: the pack {} names no matrix {n}", Pack35::saved(&members[0]))),
        })
        .collect()
}

/// Matrices stacked along their rows: their rows' sum and their columns.
fn rows_cols(ck: &Checkpoint, v7: V7, members: &[String], st: &Stored) -> Result<(usize, usize)> {
    let (mut rows, mut cols) = (0, 0);
    for (n, (r, c)) in members.iter().zip(dims_all(ck, v7, members, st)?) {
        if cols != 0 && cols != c {
            return err(format!("{n}: {r} x {c}, where a matrix of {cols} columns is stacked"));
        }
        (rows, cols) = (rows + r, c);
    }
    Ok((rows, cols))
}

/// The matrix of `members` stacked by rows at `layout`, as the checkpoint holds it: a glyd-v7 directory's pack as saved, in the layout its entry names (`v7`),
/// else packed here from its weights.
pub(crate) fn pack_of(ck: &Checkpoint, v7: V7, members: &[String], layout: Layout) -> Result<Packed> {
    pack_as(ck, v7, members, layout, &PLAIN)
}

/// `pack_of`, a member the checkpoint holds quantized as the description `st` says dequantised as it is packed (`weights::read_pack_as`).
fn pack_as(ck: &Checkpoint, v7: V7, members: &[String], layout: Layout, st: &Stored) -> Result<Packed> {
    let (_, cols) = rows_cols(ck, v7, members, st)?;
    let parts = members.iter().cloned().zip(dims_all(ck, v7, members, st)?.into_iter().map(|d| d.0)).collect();
    read_pack_as(ck, v7, &Pack35 { key: Pack35::saved(&members[0]).to_string(), parts, cols }, layout, st)
}

/// `pack_as` on the GPU: the last engine's where it is kept (src/kept.rs), else read, and kept for the next.
fn kept_as(ck: &Checkpoint, v7: V7, members: &[String], layout: Layout, st: &Stored) -> Result<PackBuf> {
    let name = crate::kept::name(&ck.dir, || format!("{} {}", members.join(" + "), layout.name()));
    crate::kept::pack(&name, || pack_as(ck, v7, members, layout, st))
}

/// Expert `e`'s matrix of `s` ([rows, cols]) as a pack of `layout` (a row layout: its transpose, a row a neuron), as the checkpoint holds it (`pack_of`; its
/// rows of the one tensor of them all, read alone), and what of it is a file's own bytes (src/held.rs).
fn expert_pack(ck: &Checkpoint, v7: V7, s: &Stacked, e: usize, (rows, cols): (usize, usize), layout: Layout) -> Result<(Tiered, crate::held::Origin)> {
    let p = match s {
        Stacked::Each(v, st) => pack_as(ck, v7, &v[e], layout, st),
        Stacked::Then(a, n, b) => {
            return if e < *n { expert_pack(ck, v7, a, e, (rows, cols), layout) } else { expert_pack(ck, v7, b, e - n, (rows, cols), layout) }
        }
        Stacked::One(..) | Stacked::Parts(..) | Stacked::Turned(_) | Stacked::Beside(..) => {
            pack_words(&s.expert(ck, e, rows, cols)?, rows, cols, layout, &s.name_of(e))
        }
    }?;
    let Words::Tiered { tiers, .. } = p.words else { return err(format!("{}: an expert that is not in a block or row layout", s.name_of(e))) };
    Ok((Tiered { rows: p.rows, cols: p.cols, data: p.data, blocks: p.b1, block_base: Vec::new(), tiers }, p.from))
}

/// A block level's experts (`up`, `down`: their roles' tensors, `e` of them) of the kind `m`, each expert's two packs at `level` joined (`Joined`,
/// `DownHost`), as the checkpoint holds them (`pack_of`): where the experts' activation is relu squared, their second matrices in the level's row layout, the
/// transpose a row a neuron (the sparse product skips the neurons relu squared leaves at zero, src/moe_rows.rs; a development build's
/// GLYD_ENGINE_DENSE_DOWN keeps the block layout), but where each expert's output is normed by a weight of its own (`kinds::Moe::out_norm`, Ergo's: that
/// sum reads them in the block layout, `MoeLayer::forward_out_normed`). Where the checkpoint holds a matrix of every expert as one tensor, each expert's
/// rows of it are read alone, as its turn comes.
fn block_packs(up: &Stacked, down: &Stacked, ck: &Checkpoint, v7: V7, e: usize, level: Layout, m: &kinds::Moe) -> Result<(Joined, DownHost)> {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(16));
    let (du, dd) = (up.dims(ck, v7, e)?, down.dims(ck, v7, e)?);
    let rows = m.expert.act == kinds::Act::Relu2 && m.out_norm.is_none() && crate::tune!("GLYD_ENGINE_DENSE_DOWN").is_none();
    let down_layout = if rows { level.row_of().unwrap_or(level) } else { level };
    let (mut ups, mut downs): (Vec<Tiered>, Vec<Tiered>) = (Vec::new(), Vec::new());
    // (what of each side's codes and scales is a file's own bytes, an expert's after the one's before it)
    let mut from: [[Vec<crate::held::Part>; 2]; 2] = Default::default();
    ordered(
        2 * e,
        threads,
        2 * threads,
        &|k| {
            let (s, d, layout) = if k % 2 == 0 { (up, du, level) } else { (down, dd, down_layout) };
            expert_pack(ck, v7, s, k / 2, d, layout)
        },
        |k, (t, own)| {
            for (i, n) in [t.data.len(), t.blocks.len()].into_iter().enumerate() {
                from[k % 2][i].extend(crate::held::moved(&own[i], (k / 2 * n) as u64));
            }
            (if k % 2 == 0 { &mut ups } else { &mut downs }).push(t);
            Ok(())
        },
    )?;
    let [up_from, down_from] = from;
    Ok((Joined { from: up_from, ..Joined::of(&ups.iter().collect::<Vec<_>>())? }, DownHost::of(&downs)?.made_of(down_from)))
}

/// The host's half of a layer in the expert cache whose second matrices are in a row layout (`down`): the host computes the pairs of the experts that have no
/// place from the rows of both matrices (src/cpu_experts.rs), the first's (`up`) a copy in rows the store holds.
fn rows_half(up: &Joined, down: &RowsJoined) -> Result<HostHalf> {
    let (data, scales) = crate::cpu_experts::rows_of_experts(up.tag, up.experts, up.rows, up.cols, &up.data, &up.scales, 0)?;
    let bits = glyd_gpu::pack::rows_bits(down.tag).ok_or_else(|| Error(format!("a second matrix of tag {}: not a row layout", down.tag)))?;
    Ok(HostHalf::Rows(crate::offload::CpuRows { bits, inter: up.rows, hidden: up.cols, data, scales }))
}

/// A router's vector read as fp32 bytes (the choice bias; the router of experts whose outputs are normed): from an fp32 tensor as it is, from a bf16 one (a
/// glyd-v7 directory's) widened exactly.
pub(crate) fn bias_f32(dtype: &str, bytes: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        "F32" => Ok(bytes.to_vec()),
        "BF16" => Ok(bytes.chunks_exact(2).flat_map(|b| ((u16::from_le_bytes([b[0], b[1]]) as u32) << 16).to_le_bytes()).collect()),
        other => err(format!("a router's vector of {other}, where F32 or BF16 is read")),
    }
}

/// A router's matrix as the bf16 bytes its product takes: a bf16 one as it is; one stored in fp32 (MiniMax M3's `gate.weight`, [experts, hidden]) each
/// weight rounded to the bf16 nearest it (ties to even), as the release's serving code holds it by default (its router's product bf16 by bf16 with an
/// fp32 result: SGLang's bf16 router GEMM, on unless turned off). The product's sums are fp32 either way; only the weights' last bits differ from fp32's.
pub(crate) fn router_bf16(dtype: &str, bytes: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        "BF16" => Ok(bytes.to_vec()),
        "F32" => Ok(bytes.as_chunks::<4>().0.iter().flat_map(|b| crate::weights::bf16_bits(f32::from_le_bytes(*b)).to_le_bytes()).collect()),
        other => err(format!("a router of {other}, where BF16 or F32 is read")),
    }
}

/// The block of the kind `m` whose tensors `roles` names, read from `ck`, its experts and shared expert at `level`, every expert on the GPU.
pub fn resident(m: &kinds::Moe, roles: &[(String, Source)], hidden: usize, ck: &Checkpoint, level: Layout) -> Result<MoeLayer> {
    held(m, roles, hidden, ck, level, None)
}

/// `resident`, the experts of the block at `at.0` held as the stage holds them (`at.1`): a hummingbird directory's in place of the release's (in the expert
/// cache where the stage has one), the release's in the expert cache's places (the cache's layer the block's number among the blocks of experts), or on the
/// GPU, this GPU's rows of each expert's where the layer is across a group of GPUs. At the lossless level, experts released in FP8 whose scales the description
/// names are held as released where the stage asks (`Held::f8`: in the cache's places each packed on its own), and the shared expert too where its matrices are
/// FP8 (as it is beside a hummingbird directory's experts); other experts in the cache are each stack's one lossless pack in the tiered layout cut per expert,
/// or at a block level each expert's packs (`block_packs`: relu squared experts' second matrices in a row layout, which the host computes misses from where the
/// store's mode has it compute). A glyd-v7 directory's packs are read as saved, at its own level (no lossless level of its experts is read).
pub fn held(m: &kinds::Moe, roles: &[(String, Source)], hidden: usize, ck: &Checkpoint, level: Layout, at: Option<(Ix, &Held)>) -> Result<MoeLayer> {
    held_of(m, roles, hidden, ck, level, at, None)
}

/// `held`, a block level's experts taken from `ahead` where another thread makes them (`blocks`).
fn held_of(
    m: &kinds::Moe,
    roles: &[(String, Source)],
    hidden: usize,
    ck: &Checkpoint,
    level: Layout,
    at: Option<(Ix, &Held)>,
    ahead: Option<&Ahead>,
) -> Result<MoeLayer> {
    if at.is_some_and(|(_, h)| h.codes.is_some()) {
        return err("a codes pack's experts are the codes block's (`block` at the hummingbird level), not the core's layer");
    }
    let lossless = matches!(level, Layout::Tiered | Layout::Twelve);
    // (experts whose outputs are each normed by a weight of their own, Ergo's: every one on the GPU, at the lossless level or a block level (their second
    // matrices in its block layout, `block_packs`), their shared expert the lowering's)
    if m.out_norm.is_some() && (m.sink > 0 || m.latent.is_some() || at.is_some_and(|(_, h)| h.hb.is_some() || h.cache.is_some() || h.f8.is_some())) {
        return err(format!(
            "experts of {m:?} normed by their own weights at {}, in a hummingbird directory, the expert cache or FP8 as released: they run every one on the GPU \
             at the lossless level or a block level",
            level.name()
        ));
    }
    if !lossless && !matches!(level, Layout::Int6 | Layout::Int5 | Layout::Int4) {
        return err(format!("the experts are held at the penguin, kestrel, linnet and wren levels: {} is asked", level.name()));
    }
    let v7 = crate::weights::v7_manifest(&ck.dir)?;
    if let Some((got, _)) = &v7 {
        if *got != level || lossless {
            return err(format!(
                "{}: packed in the {} layout, where the experts are asked at {} (a glyd-v7 directory's experts are read at its own block level)",
                ck.dir.display(),
                got.name(),
                level.name()
            ));
        }
    }
    let v7 = v7.as_ref();
    let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
    let one = |r: &str| match find(r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        other => err(format!("the experts' role {r} is {other:?}, where one tensor is")),
    };
    let read = |n: &str| ck.read(n).map_err(|e| Error(format!("{n}: {e}")));
    let dtype = |n: &str| ck.get(n).map(|(_, t)| t.dtype.clone()).ok_or_else(|| Error(format!("no tensor {n}")));
    let bf16 = |n: &str| -> Result<Vec<u8>> {
        if dtype(n)? != "BF16" {
            return err(format!("{n} is {}, where the router and the shared expert's gate are read as BF16", dtype(n)?));
        }
        read(n)
    };
    // (experts every token takes, Inkling's: after the routed ones in the core's stacks, `kinds::Moe::sink`)
    let (e, gated, norm) = (m.experts + m.sink, m.expert.gated, normed(m));
    let up_role = if gated { "experts_gate_up" } else { "experts_up" };
    // (the stored formats the description names, where the stage's loader reads a release by them: a matrix held quantized is dequantised as it is read)
    let st = at.and_then(|(_, h)| h.stored).unwrap_or(&PLAIN);
    let (mut up, mut down) = (Stacked::stored(find(up_role), m.experts, up_role, st)?, Stacked::stored(find("experts_down"), m.experts, "experts_down", st)?);
    if m.sink > 0 {
        if !gated || at.is_some_and(|(_, h)| h.hb.is_some() || h.cache.is_some_and(|(cg, _)| cg.places < e) || h.f8.is_some()) {
            return err(format!(
                "experts of {m:?}: experts every token takes beside experts with no gate, a hummingbird directory's, the expert cache or FP8 experts as released"
            ));
        }
        up = up.then(Stacked::stored(find("sink_gate_up"), m.sink, "sink_gate_up", st)?, m.sink, m.experts)?;
        down = down.then(Stacked::stored(find("sink_down"), m.sink, "sink_down", st)?, m.sink, m.experts)?;
    }
    // (the experts' width: a hummingbird directory's record's, which holds no matrix of theirs; else their first matrix's rows)
    let inter = match at.and_then(|(x, h)| h.hb.map(|d| (d, x.layer))) {
        Some((d, l)) => d.of_layer(l).ok_or_else(|| Error(format!("{}: no experts for decoder layer {l}", d.dir.display())))?.inter,
        None => {
            let (rows, _) = up.dims(ck, v7, e)?;
            if gated {
                rows / 2
            } else {
                rows
            }
        }
    };
    // (the shared expert's own activation where its limit is not its experts': held beside its matrices)
    let (mut c, shared_act) = cfg_shared(m, hidden, inter)?;
    // (the router's learned scalar, Inkling's `gate.global_scale`: the selection's factor times it, read as stored, fp32 or bf16)
    if m.router.learned_scale {
        let n = one("router_scale")?;
        match bias_f32(&dtype(&n)?, &read(&n)?)?.as_chunks::<4>().0 {
            [b] => c.router.scale *= f32::from_le_bytes(*b),
            other => return err(format!("{n}: {} values, where a router's learned scalar is one", other.len())),
        }
    }
    // (averaged with the routed sum: its output times 1/2 as it is added, the routed weights halved by the router's scale: `cfg_shared`)
    let shared_scale = if m.shared_average { 0.5 } else { 1.0 };
    // (the shared expert's matrices at the stage's layout of the block's other matrices, where it gives one)
    let dense = at.map_or(level, |(_, h)| h.dense(v7, level));
    let packed = |members: Vec<String>| -> Result<PackBuf> { kept_as(ck, v7, &members, dense, st) };
    // (the normed experts' router is read by its fp32 weights, `MoeLayer::forward_normed`; two routers' too, one above the other as they are stored
    // apart or stacked (`MoeLayer::route`); another's is a bf16 product, of a router stored in fp32 too (MiniMax M3's): `router_bf16`)
    let f32s = |names: &[String]| -> Result<Buf> {
        let mut b = Vec::new();
        for n in names {
            b.extend(bias_f32(&dtype(n)?, &read(n)?)?);
        }
        upload_bytes(&b)
    };
    // (a router of experts that are the identity: the release's fp32 product of every expert's row, the routed ones' then the identity ones', `moe::Router::zero`)
    let router = match (find("router"), norm) {
        (Some(Source::Rows(v)), None) if m.router.routers > 1 => f32s(v)?,
        // (a router stored turned, [hidden, experts] (Ergo's): fp32, an expert's weights a row, as the router of experts normed by their own weights reads them)
        (Some(Source::Transposed(n)), None) if m.out_norm.is_some() => {
            // (a router its readers hold in bf16, `kinds::Router::rounded`: each value the bf16 nearest it, still fp32 words for the fp32 product)
            let near = |v: f32| f32::from_bits(v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000);
            let held = |v: f32| if m.router.rounded && !v.is_nan() { near(v) } else { v };
            let v: Vec<f32> = bias_f32(&dtype(n)?, &read(n)?)?.as_chunks::<4>().0.iter().map(|b| held(f32::from_le_bytes(*b))).collect();
            let w = super::turned(&v, m.experts).ok_or_else(|| Error(format!("{n}: stored transposed, and its values are not {} a row", m.experts)))?;
            upload_bytes(crate::weights::as_bytes(&w))?
        }
        (_, Some(_)) => f32s(&[one("router")?])?,
        (_, None) if m.out_norm.is_some() => f32s(&[one("router")?])?,
        (_, None) if m.router.routers > 1 || m.zero_experts > 0 => f32s(&[one("router")?])?,
        (_, None) => {
            let n = one("router")?;
            upload_bytes(&router_bf16(&dtype(&n)?, &read(&n)?).map_err(|e| e.context(&n))?)?
        }
    };
    let bias = match (m.router.bias, m.sink) {
        (false, 0) => None,
        (true, 0) => Some(f32s(&[one("choice_bias")?])?),
        // (experts every token takes: a choice bias past any score of theirs after the routed ones' (none: zeros), so that every token chooses them)
        (biased, n) => {
            let mut b = if biased { bias_f32(&dtype(&one("choice_bias")?)?, &read(&one("choice_bias")?)?)? } else { vec![0u8; 4 * m.experts] };
            if b.len() != 4 * m.experts {
                return err(format!("experts of {m:?}: a choice bias of {} values for {} routed experts", b.len() / 4, m.experts));
            }
            b.extend((0..n).flat_map(|_| SINK_BIAS.to_le_bytes()));
            Some(upload_bytes(&b)?)
        }
    };
    // (a learned scale an expert: fp32, the selection's factor of each chosen expert's weight)
    let escale = if m.router.expert_scale { Some(f32s(&[one("expert_scale")?])?) } else { None };
    let scaled_elsewhere = |what: &str| err(format!("a router's learned scale an expert on {what}: the resident block's experts take it"));
    // (the experts as released in FP8, where the stage asks and the description names their scales: at the lossless level, each expert's [rows, cols] a
    // multiple of 128s; `F8`)
    let f8 = at.and_then(|(_, h)| h.f8);
    let f8x = match (f8, up.f8_src(), down.f8_src()) {
        (Some(f), Some(u), Some(d)) if lossless => match (f.shape_of(ck, &u, e)?, f.shape_of(ck, &d, e)?) {
            (Some(a), Some(b)) => Some((f, u, d, a, b)),
            _ => None,
        },
        _ => None,
    };
    // (stacks in FP8 with an fp32 scale a block of each expert's matrix, Step5's release: held as released or not at all, never as the bf16 nearest
    // each weight; a block level of them, and a loader that gives no FP8 holding, are refused in words)
    let in_blocks = |s: &Stacked| {
        let named = |n: &&str| stack_blocks(&st.scales, ck, n).is_some() || f8.is_some_and(|f| stack_blocks(f.scales, ck, n).is_some());
        matches!(s.f8_src(), Some(F8Src::Stacks(names)) if names.iter().any(named))
    };
    if f8x.is_none() && (in_blocks(&up) || in_blocks(&down)) {
        let why = if lossless { super::lower::STACKED_F8_BLOCKS_NOT_HELD } else { super::lower::STACKED_F8_BLOCKS_PENGUIN_ONLY };
        return err(format!("{}: {why}", up.name()));
    }
    // (the shared expert: FP8 as released where the experts are, or are a hummingbird directory's codes, and its own matrices are; else packed at the level)
    let mut shared8 = None;
    let shared = match m.shared {
        None => None,
        // (beside experts normed by their own weights: the lowering's own operations, normed by its weight, then added)
        Some(_) if m.out_norm.is_some() => None,
        Some(_) => {
            let first = if gated { shared_first(roles)? } else { vec![one("shared_up")?] };
            // (its width: its first matrices' rows, a gate's and an up's where gated, as a glyd-v7 directory holds them too: one pack)
            let (rows, _) = rows_cols(ck, v7, &first, st)?;
            let inter = if gated { rows / 2 } else { rows };
            let second = vec![one("shared_down")?];
            let gate = if m.shared_gate { Some(upload_bytes(&bf16(&one("shared_router")?)?)?) } else { None };
            let as_f8 = f8.filter(|_| f8x.is_some() || at.is_some_and(|(_, h)| h.hb.is_some()));
            let shapes = match as_f8 {
                Some(f) => Some((f, f.shape(ck, &first)?, f.shape(ck, &second)?)),
                None => None,
            };
            match shapes {
                Some((f, Some((ur, uc)), Some((dr, dc)))) => {
                    shared8 = Some((f.mat(ck, &first, ur, uc)?, f.mat(ck, &second, dr, dc)?));
                    Some(Shared { inter, up: PackBuf::shape_only(ur, uc)?, down: PackBuf::shape_only(dr, dc)?, gate, act: shared_act, scale: shared_scale })
                }
                _ => Some(Shared { inter, up: packed(first)?, down: packed(second)?, gate, act: shared_act, scale: shared_scale }),
            }
        }
    };
    let with8 = |l: MoeLayer, s: Option<(crate::f8::F8Mat, crate::f8::F8Mat)>| match s {
        Some((u, d)) => l.with_shared8(u, d),
        None => Ok(l),
    };
    // (the experts at this block level saved once from the release, where the stage has them (`SavedExperts`): read in place of packing them again)
    let saved = at.and_then(|(ix, h)| h.saved.map(|s| (ix, s)));
    if let Some((_, s)) = saved.filter(|(_, s)| s.layout != level) {
        return err(format!("{}: experts saved at {}, where the stage asks for {}", s.dir.display(), s.layout.name(), level.name()));
    }
    let blocks = || -> Result<Made> {
        let made = match (ahead.zip(at), saved) {
            (Some((rx, (ix, _))), _) => match rx.recv() {
                Ok(Ok((moe, made))) if moe == ix.moe => made,
                Ok(Err(e)) => return Err(e),
                Ok(Ok((moe, _))) => return err(format!("the experts of block {moe} were made ahead where block {}'s are loaded", ix.moe)),
                Err(_) => return err(format!("the experts of block {} were not made: the thread that makes them ended", ix.moe)),
            },
            (None, Some((ix, s))) => s.of_block(ix.moe)?,
            (None, None) => block_packs(&up, &down, ck, v7, e, level, m)?,
        };
        crate::start::lap(crate::start::READ);
        Ok(made)
    };
    // (a stage that holds its experts its own way has its layers across the thread's group of GPUs, where it is one's)
    let across = at.and_then(|_| super::tp::slicer());
    if let Some((ix, h)) = at {
        if h.hb.is_some() {
            let finish = match norm {
                Some(n) => {
                    // (the host's pairs of the cache normed as the sum norms each expert's output: the norm's input scale as the GPU holds it, bf16)
                    let w: Vec<f32> = match h.cache {
                        Some(_) => {
                            let b = bf16(&one("expert_norm")?)?;
                            let w: Vec<f32> = b.as_chunks::<2>().0.iter().map(|x| crate::hb_codec::f32_of(u16::from_le_bytes(*x))).collect();
                            crate::muse::plus_one(&w).iter().map(|&v| crate::hb_codec::f32_of(crate::hb_codec::bf16(v))).collect()
                        }
                        None => Vec::new(),
                    };
                    crate::cpu_hbg::Finish::Normed { signs: Vec::new(), rot: 0, w, eps: n.eps }
                }
                // (outputs not normed: each pair's rotation undone as its row is summed)
                None => crate::cpu_hbg::Finish::Rotated,
            };
            if let Some(x) = crate::hbg_store::hb_layer(h.hb, ix.layer, across.is_some(), h.cache, c.act, finish, h.ordinal, c.router.top_k)? {
                if escale.is_some() {
                    return scaled_elsewhere("a hummingbird directory's experts");
                }
                return with8(x.into_layer(c, router, bias, None, shared)?, shared8);
            }
        }
        // (R12: the release's experts in the expert cache, every one in the computer's memory; places for every expert of the layer hold them all on the GPU)
        if let Some((cg, store)) = h.cache.filter(|(cg, _)| cg.places < e) {
            if escale.is_some() {
                return scaled_elsewhere("experts in the expert cache");
            }
            if across.is_some() || cg.ram.is_some() {
                return err("the release's experts in the expert cache: a layer on one GPU, every expert in the computer's memory (the disk holds hummingbird directories' experts alone)");
            }
            // (FP8 as released: each expert packed on its own, places for some on the GPU, the heads made the place's after the store's copies)
            if let Some((f, u, d, (ur, uc), (dr, dc))) = &f8x {
                let (pu, pd) = (f.places(ck, u, e, *ur, *uc)?, f.places(ck, d, e, *dr, *dc)?);
                let (x, cache) = crate::tiering::cached_f8(&pu, &pd, cg.places, store, ix.moe, h.ordinal)?;
                return with8(MoeLayer::new_f8(c, router, bias, x, shared)?, shared8)?.with_cache(cache);
            }
            // (a block level's: each expert's packs in places of the level's layout; the host computes the misses from rows where the second matrices are in
            // rows and the store's mode has it compute)
            if !lossless {
                let (ju, jd) = blocks()?;
                let cpu = match &jd {
                    DownHost::Rows(r) if store.wants_cpu() => Some(|| rows_half(&ju, r)),
                    _ => None,
                };
                let (up, down, cache) = crate::tiering::cached_stacks(&ju, &jd, cg.places, store, ix.moe, h.ordinal, cpu)?;
                return with8(MoeLayer::new(c, MoeWeights { router, bias, escale: None, up, down }, shared)?, shared8)?.with_cache(cache);
            }
            // (lossless bf16: each stack's one lossless pack in the tiered layout, whatever the level of the rest, made an expert at a time and cut per
            // expert: the computer's memory holds the packs, never a stack's bf16)
            let places = |s: &Stacked| -> Result<crate::tiering::TieredPlaces> {
                let h = s.histogram(ck, e, s.dims(ck, v7, e)?)?;
                crate::tiering::TieredPlaces::of(s.tiered(ck, e, &h)?, e)
            };
            let (pu, pd) = (places(&up)?, places(&down)?);
            let (up, down, cache) = crate::tiering::cached_tiered(&pu, &pd, cg.places, store, ix.moe, h.ordinal)?;
            return with8(MoeLayer::new(c, MoeWeights { router, bias, escale: None, up, down: Down::Block(down) }, shared)?, shared8)?.with_cache(cache);
        }
    }
    // (a group whose GPUs hold whole experts, `--wide-experts`: this one's, each in a place of its own in the tiered layout of the whole stack's tiers, as the expert cache's
    // places hold them; the products over them are the whole stack's, row for row)
    if let (Some((ix, _)), Some((g, w))) = (at, super::tp::comm().and_then(|g| g.wide().map(|w| (g, w)))) {
        let why = super::wide::refused_kind(m)
            .or(f8x.is_some().then_some(super::wide::FP8))
            .or((!lossless || v7.is_some()).then_some("they run at the lossless level"));
        if let Some(why) = why {
            return err(format!("experts spread whole over a group's GPUs: {why}"));
        }
        let mine = w.layer(&g, ix.moe, e)?;
        let stack = |s: &Stacked| -> Result<ExpertStack> {
            let (rows, cols) = s.dims(ck, v7, e)?;
            let h = s.histogram(ck, e, (rows, cols))?;
            let t = glyd_gpu::pack::pack_tiered_parts_checked(mine.mine().len(), rows, cols, &h, &mut |i| s.expert(ck, mine.mine()[i], rows, cols))?
                .ok_or_else(|| Error(format!("{}: decoded to other bits than its weights", s.name())))?;
            let p = crate::tiering::TieredPlaces::of(t, mine.mine().len())?;
            ExpertStack::placed(p.tiers, e, p.experts, p.rows, p.cols, p.stride as u64)?.filled(&p)
        };
        let (up, down) = (stack(&up)?, Down::Block(stack(&down)?));
        return with8(MoeLayer::new(c, MoeWeights { router, bias, escale, up, down }, shared)?, shared8)?.with_wide(mine);
    }
    // (FP8 as released, every expert on the GPU: each of the two matrices of all of them stacked and packed as one, this GPU's rows of each expert's)
    if let Some((f, u, d, (ur, uc), (dr, dc))) = &f8x {
        if escale.is_some() {
            return scaled_elsewhere("experts held FP8 as released");
        }
        let x = crate::f8::F8Experts { up: f.stack(ck, u, e, *ur, *uc)?, down: f.stack(ck, d, e, *dr, *dc)?, experts: e };
        return with8(MoeLayer::new_f8(c, router, bias, x, shared)?, shared8);
    }
    let (up, down) = if lossless {
        // (a group of GPUs: each GPU its rows of each expert's matrices, a whole number of 64s each; where the first product applies the activation (its gate's
        // rows paired with the up's, the first half's row block with the second half's), its rows of the gate's half and the same of the up's, so its product
        // is its slice of the activation's rows. Where the rows of either matrix do not share out so, every GPU holds both whole: its products one GPU's)
        let paired = c.fused() != 0;
        let unit = |s: &Stacked, pairs: bool| -> Result<bool> {
            let (rows, _) = s.dims(ck, v7, e)?;
            Ok(across.is_some_and(|t| rows.is_multiple_of(if pairs { 128 } else { 64 } * t.n)))
        };
        if across.is_some() {
            crate::gguf_held::whole_only(&ck.dir)?;
            crate::fp4_held::whole_only(&ck.dir)?;
        }
        let sliced = across.is_some() && unit(&up, paired)? && unit(&down, false)?;
        let stack = |s: &Stacked, pairs: bool| -> Result<ExpertStack> {
            let (rows, cols) = s.dims(ck, v7, e)?;
            let Some(t) = across.filter(|_| sliced) else {
                let name = crate::kept::name(&ck.dir, || format!("{} experts {}", s.name(), level.name()));
                return ExpertStack::lossless(crate::kept::pack(&name, || s.lossless(ck, e, level))?, e);
            };
            // (this GPU's rows of each expert's, stacked, read alone)
            let mine = || -> Result<Vec<u16>> {
                Ok(if pairs {
                    let half = rows / 2;
                    let (g0, gn) = t.rows(half);
                    let (g, u) = (s.rows_of_each(ck, e, (rows, cols), g0, gn)?, s.rows_of_each(ck, e, (rows, cols), half + g0, gn)?);
                    let mut w = Vec::with_capacity(2 * g.len());
                    for (a, b) in g.chunks(gn * cols).zip(u.chunks(gn * cols)) {
                        w.extend_from_slice(a);
                        w.extend_from_slice(b);
                    }
                    w
                } else {
                    let (r0, rn) = t.rows(rows);
                    s.rows_of_each(ck, e, (rows, cols), r0, rn)?
                })
            };
            let name = crate::kept::name(&ck.dir, || format!("{} experts {} {}/{} {pairs}", s.name(), level.name(), t.rank, t.n));
            let make = || {
                let mine = mine()?;
                pack_words(&mine, mine.len() / cols.max(1), cols, level, &s.name())
            };
            let mut st = ExpertStack::lossless(crate::kept::pack(&name, make)?, e)?;
            st.tp_rows = rows;
            Ok(st)
        };
        (stack(&up, paired)?, Down::Block(stack(&down, false)?))
    } else {
        // (kept by the engine before this one, or read, and kept for the next)
        let [nu, nd] = [&up, &down].map(|s| crate::kept::name(&ck.dir, || format!("{} experts {}", s.name(), level.name())));
        match (ExpertStack::kept(&nu)?, Down::kept(&nd)?) {
            (Some(u), Some(d)) => (u, d),
            _ => {
                let (ju, jd) = blocks()?;
                (ExpertStack::upload_as(&nu, &ju)?, jd.upload_as(&nd)?)
            }
        }
    };
    let layer = with8(MoeLayer::new(c, MoeWeights { router, bias, escale, up, down }, shared)?, shared8)?;
    if m.out_norm.is_some() {
        return layer.with_out_norm();
    }
    Ok(layer)
}

/// The matrices of the block of experts `m` (its roles `roles`; its experts every token takes after the routed ones) at the block level `level` (all but its routed experts at `dense`) as `held`
/// and `block` pack them on the host from `ck` with every expert on the GPU (a glyd-v7 directory's packs as saved, `st` the stored formats the loader reads a release by): the experts' first and second matrices,
/// each expert's packs joined (`block_packs`), the shared expert's two and the latent's own projections (`pack_as`), each its bytes by what it is. What a
/// save's check holds against its source's (src/pack.rs).
#[cfg(all(test, feature = "dev"))]
pub(crate) fn host_mats(
    m: &kinds::Moe,
    roles: &[(String, Source)],
    ck: &Checkpoint,
    (level, dense): (Layout, Layout),
    st: &Stored,
) -> Result<Vec<(String, Vec<u8>)>> {
    let v7 = crate::weights::v7_manifest(&ck.dir)?;
    let v7 = v7.as_ref();
    let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
    let one = |r: &str| match find(r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        other => err(format!("the experts' role {r} is {other:?}, where one tensor is")),
    };
    let up_role = if m.expert.gated { "experts_gate_up" } else { "experts_up" };
    let (mut up, mut down) = (Stacked::stored(find(up_role), m.experts, up_role, st)?, Stacked::stored(find("experts_down"), m.experts, "experts_down", st)?);
    // (the experts every token takes after the routed ones, as `held` holds them)
    if m.sink > 0 {
        up = up.then(Stacked::stored(find("sink_gate_up"), m.sink, "sink_gate_up", st)?, m.sink, m.experts)?;
        down = down.then(Stacked::stored(find("sink_down"), m.sink, "sink_down", st)?, m.sink, m.experts)?;
    }
    let (ju, jd) = block_packs(&up, &down, ck, v7, m.experts + m.sink, level, m)?;
    let mut out =
        vec![("the experts' first matrices".to_string(), [ju.data, ju.scales].concat()), ("the experts' second matrices".into(), jd.bytes().concat())];
    let mut mats = Vec::new();
    // (a shared expert beside experts normed by their own weights is the lowering's own products, not the block's: `held`)
    if m.shared.is_some() && m.out_norm.is_none() {
        mats.push(if m.expert.gated { shared_first(roles)? } else { vec![one("shared_up")?] });
        mats.push(vec![one("shared_down")?]);
    }
    if own_latent(m).is_some() {
        mats.extend([vec![one("latent_down")?], vec![one("latent_up")?]]);
    }
    for members in mats {
        let p = pack_as(ck, v7, &members, dense, st)?;
        out.push((members.join(" + "), [p.data, p.b1, p.b2].concat()));
    }
    Ok(out)
}

/// The members of a gated shared expert's first matrix, the gate's rows then the up's (`shared_gate`, `shared_up` in `roles`): two tensors, or one tensor
/// the two roles cut in order from its first row, read whole as the one matrix it is (Granite Swash's `input_linear`, `describe::rows_whole`; the
/// description holds its ranges to its rows, `Described::rows_read_once`).
fn shared_first(roles: &[(String, Source)]) -> Result<Vec<String>> {
    let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
    let (gate, up) = (find("shared_gate"), find("shared_up"));
    match (gate, up, gate.zip(up).and_then(|(g, u)| crate::runtime::describe::rows_whole(&[g, u]))) {
        (Some(Source::Tensor(g)), Some(Source::Tensor(u)), _) => Ok(vec![g.clone(), u.clone()]),
        (_, _, Some(w)) => Ok(vec![w]),
        _ => err(format!("the shared expert's gate and up are {gate:?} and {up:?}, where two tensors are, or one tensor's rows, the gate's then the up's")),
    }
}

/// A latent of the block's own projections (`kinds::Latent` with no norm): the down projection of the layer's input the experts read, the up projection of
/// their sum back (`latent_down`, `latent_up`), which `Op::Moe` runs around the experts (src/dynamic/mod.rs `moe`). None where the kind has no latent, or
/// one with a norm: its operations are the lowering's (`latent_normed`) or the latent block's (`latent_block`).
fn own_latent(m: &kinds::Moe) -> Option<&kinds::Latent> {
    m.latent.as_ref().filter(|l| l.norm_in.is_none() && l.expert_norm.is_none() && l.norm_out.is_none())
}

/// The Moe kind's block of the layer at `at.0` as `Op::Moe` runs it, its experts held as the stage holds them (`held`): the core's layer (`ResidentMoe`), and
/// around it the latent's own projections where the kind's latent has no norm (`own_latent`: `Projected`), packed at the stage's layout of the block's other
/// matrices (`Held::dense`) as the checkpoint holds them; at the hummingbird level of a glyd-v7 directory, its experts' codebook rows (src/moe_hb.rs `HbMoe`,
/// in the expert cache where the stage has one); at the hummingbird level of a codes pack (`Held::codes`), its experts in the cache's places (src/moe_cb.rs
/// `CbMoe`: as many places as a layer keeps, every one on the GPU).
pub fn block(m: &kinds::Moe, roles: &[(String, Source)], hidden: usize, ck: &Checkpoint, level: Layout, at: (Ix, &Held)) -> Result<Box<dyn MoeBlock>> {
    block_of(m, roles, hidden, ck, level, at, None)
}

/// `block`, its experts taken from `ahead` where another thread makes them (`blocks`).
fn block_of(
    m: &kinds::Moe,
    roles: &[(String, Source)],
    hidden: usize,
    ck: &Checkpoint,
    level: Layout,
    at: (Ix, &Held),
    ahead: Option<&Ahead>,
) -> Result<Box<dyn MoeBlock>> {
    let (ix, h) = at;
    // (a bank's reader: its shared expert alone, the bank's router and experts its holder's block's)
    if m.experts_from.is_some() {
        return Ok(Box::new(Reader::load(m, roles, hidden, ck, level, h)?));
    }
    let dense = h.dense(crate::weights::v7_manifest(&ck.dir)?.as_ref(), level);
    if let Some(codes) = h.codes {
        if level != Layout::Hummingbird {
            return err(format!("a codes pack's experts are its hummingbird level's: {} is asked", level.name()));
        }
        return Ok(Box::new(crate::moe_cb::CbMoe::load(m, roles, hidden, ck, ix, codes)?));
    }
    if level == Layout::Hummingbird {
        let common = h.codebooks.ok_or_else(|| Error("a glyd-v7 directory's codebook rows without the stage's scratch for them".into()))?;
        let cache = h.cache.filter(|(cg, _)| cg.places < m.experts).map(|(cg, st)| (cg.places, st));
        return Ok(Box::new(crate::moe_hb::HbMoe::load(m, roles, hidden, ck, dense, ix.moe, cache, common)?));
    }
    // (a slim checkpoint in the Hub's format holds none of its routed experts (src/runtime/describe.rs `Described::slim`): a codes pack serves them)
    let routed: Vec<String> = roles.iter().filter(|(r, _)| r.starts_with("experts_")).flat_map(|(_, s)| s.names()).collect();
    let stored = |n: &String| ck.get(n).is_some() || n.strip_suffix(".weight").is_some_and(|b| ck.get(&format!("{b}.weight_packed")).is_some());
    if !ck.dir.join("glyd.json").exists() && !routed.is_empty() && !routed.iter().any(stored) {
        return err(format!(
            "layer {}'s routed experts are not in {} (a slim checkpoint: a codes pack of them serves it, at the hummingbird level: DIR:hummingbird --pack PACK)",
            ix.layer,
            ck.dir.display()
        ));
    }
    let fc = match own_latent(m) {
        Some(_) => {
            let v7 = crate::weights::v7_manifest(&ck.dir)?;
            let mat = |r: &str| -> Result<Mat> {
                let n = match roles.iter().find(|(x, _)| x == r).map(|(_, s)| s) {
                    Some(Source::Tensor(n)) => n.clone(),
                    other => return err(format!("the latent's role {r} is {other:?}, where one tensor is")),
                };
                Ok(Mat::Packed(kept_as(ck, v7.as_ref(), &[n], dense, h.stored.unwrap_or(&PLAIN))?))
            };
            Some((mat("latent_down")?, mat("latent_up")?))
        }
        None => None,
    };
    let layer = held_of(m, roles, hidden, ck, level, Some(at), ahead)?;
    Ok(match fc {
        Some(fc) => Box::new(Projected { layer, fc }),
        None => Box::new(ResidentMoe(layer)),
    })
}

/// A block whose experts work in a latent of its own (`own_latent`): the core's layer and the latent's two projections, which `Op::Moe` runs: the router and the
/// shared expert on the layer's input, the experts on its down projection, the up projection of their sum (src/dynamic/mod.rs `moe`).
struct Projected {
    layer: MoeLayer,
    fc: (Mat, Mat),
}

impl MoeBlock for Projected {
    unsafe fn forward(&self, _: &dyn NhHost, _: u64, _: usize, _: u64) -> Result<()> {
        err("these experts run on the dynamic engine")
    }

    fn graphable(&self) -> bool {
        true
    }

    fn bytes(&self) -> usize {
        self.layer.weights_bytes() + self.fc.0.bytes() + self.fc.1.bytes()
    }

    fn pack_shapes(&self) -> Vec<(i64, i64, bool)> {
        [&self.fc.0, &self.fc.1]
            .iter()
            .filter_map(|m| if let Mat::Packed(p) = m { Some((p.pack.rows, p.pack.cols, p.pack.is_twelve())) } else { None })
            .collect()
    }

    fn resident(&self) -> Option<(&MoeLayer, Option<(&Mat, &Mat)>)> {
        Some((&self.layer, Some((&self.fc.0, &self.fc.1))))
    }
}

/// A block of experts whose router and routed experts are another block's (a bank several layers read: `kinds::Moe::experts_from`, Intern-S2-Mobius's):
/// its own shared expert alone, which `Op::Moe` adds to the bank's routed sum on the block's own input (`MoeOp::bank`, src/dynamic/mod.rs `moe_bank`). The
/// bank's weights are its holder's block's, held once. The experts a token takes are the bank's router's (`top_k`): a call leaves its rows' choices in the
/// experts' scratch for a check to read, as the holder's does.
pub struct Reader {
    shared: Shared,
    top_k: usize,
}

impl Reader {
    /// The reader of the block of experts `m` (its roles `roles`, over a model `hidden` wide): its shared expert as `held` packs one, at the stage's layout of
    /// the block's other matrices (`Held::dense`), else at the level asked (penguin's lossless layouts or a block level; a glyd-v7 directory's packs as saved).
    /// A stage whose experts are in the expert cache holds the bank there, its holder's layer of the cache (`held`), which a reader's call goes through; the
    /// reader holds its shared expert on the GPU as ever. Refused in words where the stage holds its experts otherwise than at a level of the core's layer
    /// (`Moe::BANK_HELD_NOT_RUN`: a hummingbird directory's or a codes pack's, FP8 as released, across GPUs), and for a kind whose reader adds more than
    /// its shared expert.
    pub fn load(m: &kinds::Moe, roles: &[(String, Source)], hidden: usize, ck: &Checkpoint, level: Layout, h: &Held) -> Result<Reader> {
        let lossless = matches!(level, Layout::Tiered | Layout::Twelve);
        if h.hb.is_some() || h.codes.is_some() || h.f8.is_some() || super::tp::slicer().is_some() || level == Layout::Hummingbird {
            return err(kinds::Moe::BANK_HELD_NOT_RUN);
        }
        if !lossless && !matches!(level, Layout::Int6 | Layout::Int5 | Layout::Int4) {
            return err(format!("the experts are held at the penguin, kestrel, linnet and wren levels: {} is asked", level.name()));
        }
        let own_parts = m.latent.is_some() || m.router.hash || m.sink > 0 || m.zero_experts > 0 || m.input_of.is_some() || m.conv.is_some();
        if m.shared.is_none() || own_parts || m.out_norm.is_some() {
            return err(format!(
                "experts of {m:?}: a bank's reader adds its own shared expert to the bank's routed sum, with no latent, hash routing, experts every token or no token \
                 takes, input of another block, convolution or norm of each expert's output of its own"
            ));
        }
        let v7 = crate::weights::v7_manifest(&ck.dir)?;
        if let Some((got, _)) = &v7 {
            if *got != level || lossless {
                return err(format!(
                    "{}: packed in the {} layout, where the experts are asked at {} (a glyd-v7 directory's experts are read at its own block level)",
                    ck.dir.display(),
                    got.name(),
                    level.name()
                ));
            }
        }
        let v7 = v7.as_ref();
        let one = |r: &str| match roles.iter().find(|(n, _)| n == r).map(|(_, s)| s) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("the shared expert's role {r} is {other:?}, where one tensor is")),
        };
        // (the bank's choices a token and the shared expert's own activation where its limit is not the experts': the kind's, as the bank's block has them)
        let (c, act) = cfg_shared(m, hidden, 0)?;
        let st = h.stored.unwrap_or(&PLAIN);
        let gated = m.expert.gated;
        let first = if gated { shared_first(roles)? } else { vec![one("shared_up")?] };
        let (rows, _) = rows_cols(ck, v7, &first, st)?;
        let inter = if gated { rows / 2 } else { rows };
        let gate = match m.shared_gate {
            true => {
                let n = one("shared_router")?;
                match ck.get(&n).map(|(_, t)| t.dtype.as_str()) {
                    Some("BF16") => Some(upload_bytes(&io(ck.read(&n))?)?),
                    other => return err(format!("{n} is {other:?}, where the shared expert's gate is read as BF16")),
                }
            }
            false => None,
        };
        let dense = h.dense(v7, level);
        let packed = |members: Vec<String>| -> Result<PackBuf> { kept_as(ck, v7, &members, dense, st) };
        // (averaged with the routed sum: its output times 1/2, the bank's routed weights halved by its router's scale, as `held` holds the holder's)
        let scale = if m.shared_average { 0.5 } else { 1.0 };
        let shared = Shared { inter, up: packed(first)?, down: packed(vec![one("shared_down")?])?, gate, act, scale };
        Ok(Reader { shared, top_k: c.router.top_k })
    }
}

impl MoeBlock for Reader {
    unsafe fn forward(&self, _: &dyn NhHost, _: u64, _: usize, _: u64) -> Result<()> {
        err("a bank's reader runs on the dynamic engine, beside the block that holds the bank (`MoeOp::bank`)")
    }

    fn graphable(&self) -> bool {
        true
    }

    fn bytes(&self) -> usize {
        self.shared.up.bytes + self.shared.down.bytes + self.shared.gate.as_ref().map_or(0, |g| g.bytes)
    }

    fn top_k(&self) -> Option<usize> {
        Some(self.top_k)
    }

    fn reads_bank(&self) -> Option<&Shared> {
        Some(&self.shared)
    }
}

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

/// The latent block's kernels: the latent's norm of the experts' sum with two roundings (KimiRMSNorm: a row's sum by 512 threads), engine.cu's copy of a
/// fused product's part, and kernels/kimi.cu's plan and copies of the expert cache on the GPU.
pub struct KernLatent {
    norms: RowKern,
    rows: crate::kt::parts_rows,
    /// the expert cache's plan and copies on the GPU (src/dynamic/tp_cache.rs's device path)
    pub(crate) dc_plan: crate::kt::dc_plan,
    pub(crate) dc_fill: crate::kt::dc_fill,
}

impl KernLatent {
    pub fn load(dev: &Dev) -> Result<KernLatent> {
        Ok(KernLatent { norms: RowKern::load(dev)?, rows: dev.typed()?, dc_plan: dev.typed()?, dc_fill: dev.typed()? })
    }

    /// y = rmsnorm(x) w, the normed value rounded, then times w and rounded (rows xs and ys apart, k values).
    ///
    /// # Safety
    /// Live device buffers of those sizes, on stream `s`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms2(&self, s: Stream, x: u64, xs: usize, w: u64, y: u64, ys: usize, k: usize, eps: f32, n: u32) -> Result<()> {
        self.norms.run(s, &Rows::norm(lists::NORM_ROUNDED, (x, xs as i32), w, (y, ys as i32), n, k as i32, eps).threads(512))
    }

    /// dst [n, w] (rows ds apart) = n rows of w values of src (rows ss apart).
    ///
    /// # Safety
    /// As `rms2`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rows(&self, s: Stream, src: u64, ss: usize, dst: u64, ds: usize, w: usize, n: usize) -> Result<()> {
        launch!(self.rows, [((n * w) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; src, ss as i64, dst, ds as i64, w as i32, n as i32)
    }
}

/// An fp32 vector (A_log, dt_bias, the router's bias), from fp32 or widened exactly from bf16.
fn f32s(ck: &Checkpoint, name: &str) -> Result<Buf> {
    let (_, t) = ck.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
    let b = io(ck.read(name))?;
    match t.dtype.as_str() {
        "F32" => upload_bytes(&b),
        "BF16" => upload_bytes(&b.chunks(2).flat_map(|c| ((u16::from_le_bytes([c[0], c[1]]) as u32) << 16).to_le_bytes()).collect::<Vec<u8>>()),
        d => err(format!("{name}: {d}, where fp32 or bf16 is read")),
    }
}

/// The Moe kind's block of experts that work in a latent (`kinds::Latent`) with its own projections: the core's layer (the router over the model's width, the
/// experts on the latent, the shared experts), the latent's down projection (the shared experts' gate and up riding in its product), its norm of the experts'
/// sum (`Latent::norm_out`) and its up projection.
struct LatentMoe {
    layer: MoeLayer,
    /// the latent's down projection and the shared experts' gate and up: one product of the layer's input (a row's latent values, then the gate's and
    /// the up's; zeros after, to a multiple of a GPU's slice); the shared expert's own first matrix a shape alone
    dg: Mat,
    up: Mat,
    norm: Buf,
    latent: usize,
    eps: f32,
    k: Rc<KernLatent>,
}

impl LatentMoe {
    /// The fused product of h into Mix, and where the experts read z, where their sum goes and where the shared expert reads its gate and up: one token's
    /// in place (z at Mix's start, the sum into Xc); a prompt's copied out first (z into Xc, the gate and up into the scratch), the sum into Mix.
    unsafe fn down(&self, e: &dyn NhHost, sc: &MoeScratch, h: u64, n: usize) -> Result<(u64, u64, u64)> {
        let (mix, xc, s) = (e.mix().ptr, e.xc().ptr, e.dev().stream);
        let (row, gw) = (self.dg.whole_rows(), self.layer.shared.as_ref().map_or(0, |x| 2 * x.inter));
        if e.mix().bytes < n * row * 2 || e.xc().bytes < n * self.latent * 2 {
            return err(format!("{n} rows of {row} values do not fit the engine's buffers"));
        }
        e.lin(&self.dg, h, n, mix)?;
        let gu = mix + (self.latent * 2) as u64;
        if n == 1 {
            return Ok((mix, xc, gu));
        }
        let k = &self.k;
        k.rows(s, mix, row, xc, self.latent, self.latent, n)?;
        if gw > 0 {
            k.rows(s, gu, row, sc.sg.ptr, gw, gw, n)?;
        }
        Ok((xc, mix, sc.sg.ptr))
    }
}

impl MoeBlock for LatentMoe {
    /// The router on h; z, and the shared experts' gate and up, of h (`down`); the experts' weighted sum of z; its norm; up of that into out; the shared
    /// MLP's rest added.
    unsafe fn forward(&self, e: &dyn NhHost, h: u64, n: usize, out: u64) -> Result<()> {
        let (c, s) = (&self.layer.cfg, e.dev().stream);
        if e.mix().bytes < n * c.router_hidden * 2 || e.xc().bytes < n * c.router_hidden * 2 {
            return err(format!("{n} rows of {} values do not fit the engine's buffers", c.router_hidden));
        }
        if e.moe_scratch().get().is_none() {
            let _ = e.moe_scratch().set(MoeScratch::new(e.dev(), e.lib(), &[&self.layer], e.chunk())?);
        }
        let sc = e.moe_scratch().get().ok_or_else(|| Error("the mixture-of-experts scratch is not made".into()))?;
        self.layer.route(sc, s, h, c.router_hidden, n)?;
        e.mark("MoE: router");
        let (z, y, gu) = self.down(e, sc, h, n)?;
        e.mark("MoE: latent down and shared gate, up product");
        self.layer.with_shared_from(e.dense_by(), sc, s, gu, n, out, &mut || {
            self.layer.experts(e.lib(), sc, s, z, n, y)?;
            e.mark("MoE: experts");
            self.k.rms2(s, y, self.latent, self.norm.ptr, z, self.latent, self.latent, self.eps, n as u32)?;
            e.mark("MoE: latent norm");
            e.lin(&self.up, z, n, out)?;
            e.mark("MoE: latent up product");
            Ok(())
        })
    }

    fn graphable(&self) -> bool {
        !self.layer.reads_host()
    }

    fn reads_host(&self) -> bool {
        self.layer.reads_host()
    }

    fn bytes(&self) -> usize {
        self.layer.weights_bytes() + self.dg.bytes() + self.up.bytes() + self.norm.bytes
    }

    /// Its core layer, its router's choices in the scratch after a call (`forward` routes first), where every expert is on the GPU.
    fn core(&self) -> Option<&MoeLayer> {
        // (experts whole over a group's GPUs read the choices on the host too, and leave them in the scratch as a layer on one GPU does)
        (!self.layer.reads_host() || self.layer.wide.is_some()).then_some(&self.layer)
    }

    fn pack_shapes(&self) -> Vec<(i64, i64, bool)> {
        [&self.dg, &self.up].iter().filter_map(|m| if let Mat::Packed(p) = m { Some((p.pack.rows, p.pack.cols, p.pack.is_twelve())) } else { None }).collect()
    }
}

/// A mixture-of-experts layer whose experts are not all on the GPU: the core's layer over `slots` places for them (the expert cache's, src/offload.rs: every expert in
/// the computer's memory, the ones the router chooses copied into the places), the latent's projections and norm. What it computes is `LatentMoe`'s to the bit; a
/// decode step is not captured in a graph (the choices are read on the host to place the experts).
struct LatentCached {
    moe: LatentMoe,
    store: Rc<ExpertStore>,
    index: usize,
    /// (a decode step's guess of the experts, `Op::MoeEarly`: none where no copies are made for it)
    guess: Option<Guess>,
    /// (a development build's GLYD_KIMI_STATS: the stage's first cached layer reports its store every 64 one-token calls; their count and the time of the last report)
    report: Option<(std::cell::Cell<u32>, std::cell::Cell<std::time::Instant>)>,
}

/// A decode step's early guess of a cached layer's experts: at most `copies` of the ones not in places copied for it, its choices read back to `ids` (pinned) after
/// `ev`, and whether one is queued and not yet taken up. A development build's GLYD_KIMI_EARLY of several counts ("0,1,2") takes them in turn, the stage's
/// layers together, a turn for each of GLYD_KIMI_STATS's reports (`turn`, shared by the stage's layers), to compare them in one run.
pub(crate) struct Guess {
    pub(crate) copies: Rc<[usize]>,
    pub(crate) turn: Rc<std::cell::Cell<usize>>,
    pub(crate) ids: crate::dev::Pinned,
    pub(crate) ev: crate::dev::Ev,
    pub(crate) pending: std::cell::Cell<bool>,
}

/// Copies a layer makes for its early guess at most: none. On 8x A100 (research/kimi-k3-session3-2026-10-22) the guess's copies were mostly experts the router then
/// did not choose, and took the PCIe time of its misses: 64 tokens in 14.7 s with no guess, 15.1-15.6 s with one or two copies a layer (Kimi-K3's attention output
/// weighs too much in its experts' input for the input without it to tell them). A development build's GLYD_KIMI_EARLY sets it, for a better guess.
pub(crate) const GUESS_COPIES: usize = 0;

impl Guess {
    fn copies(&self) -> usize {
        self.copies[self.turn.get() % self.copies.len()]
    }
}

impl MoeBlock for LatentCached {
    fn early_wanted(&self) -> bool {
        self.guess.as_ref().is_some_and(|g| g.copies() > 0)
    }

    /// The router on `h`, its choices read back for `forward` to place before the layer's call (`ExpertStore::guess`).
    unsafe fn early(&self, e: &dyn NhHost, h: u64) -> Result<()> {
        let Some(g) = &self.guess else { return Ok(()) };
        let m = &self.moe;
        let (c, s) = (&m.layer.cfg, e.dev().stream);
        let Some(sc) = e.moe_scratch().get() else { return Ok(()) };
        m.layer.route(sc, s, h, c.router_hidden, 1)?;
        crate::dev::copy_d2h_async(g.ids.ptr, sc.ids.ptr, c.router.top_k * 8, s)?;
        g.ev.record(s)?;
        g.pending.set(true);
        Ok(())
    }

    /// `LatentMoe::forward`'s launches with the experts' products over the places the router's choices were put in; the shared MLP queued before them.
    unsafe fn forward(&self, e: &dyn NhHost, h: u64, n: usize, out: u64) -> Result<()> {
        let m = &self.moe;
        let (c, s) = (&m.layer.cfg, e.dev().stream);
        if e.mix().bytes < n * c.router_hidden * 2 || e.xc().bytes < n * c.router_hidden * 2 {
            return err(format!("{n} rows of {} values do not fit the engine's buffers", c.router_hidden));
        }
        if e.moe_scratch().get().is_none() {
            let _ = e.moe_scratch().set(MoeScratch::new(e.dev(), e.lib(), &[&m.layer], e.chunk())?);
        }
        let sc = e.moe_scratch().get().ok_or_else(|| Error("the mixture-of-experts scratch is not made".into()))?;
        // (the early guess's copies queued: its choices were read back before the attention ran)
        if let Some(g) = self.guess.as_ref().filter(|g| g.pending.replace(false) && n == 1) {
            g.ev.wait_host()?;
            let ids: Vec<u16> = std::slice::from_raw_parts(g.ids.ptr as *const i64, c.router.top_k).iter().map(|&x| x as u16).collect();
            self.store.guess(self.index, &ids, g.copies())?;
        }
        let (z, y, gu) = m.down(e, sc, h, n)?;
        m.layer.route(sc, s, h, c.router_hidden, n)?;
        // (the shared experts queued while the host reads the choices and plans, beside the copies, instead of after them; a decode's call planned on the GPU where the store does: src/devplan.rs)
        m.layer.via_store(
            &self.store,
            self.index,
            crate::offload::At::of(e.dev()),
            sc,
            z,
            n,
            y,
            &mut || m.layer.shared_from(e.dense_by(), sc, s, gu, n),
            &mut |waves| m.layer.experts_products(e.lib(), sc, s, z, n, y, Some(sc.way.ptr), waves),
        )?;
        m.k.rms2(s, y, m.latent, m.norm.ptr, z, m.latent, m.latent, m.eps, n as u32)?;
        e.lin(&m.up, z, n, out)?;
        if let Some((c, at)) = self.report.as_ref().filter(|_| n == 1) {
            c.set(c.get() + 1);
            if c.get() % 64 == 0 {
                let early = self.guess.as_ref().map_or(0, Guess::copies);
                eprintln!(
                    "layers from {}: 64 steps in {:.1} ms, {early} early copies a layer; {}",
                    self.index,
                    at.get().elapsed().as_secs_f64() * 1e3,
                    self.store.report()?
                );
                at.set(std::time::Instant::now());
                self.store.reset_stats()?;
                if let Some(g) = &self.guess {
                    g.turn.set(g.turn.get() + 1);
                }
            }
        }
        m.layer.shared_add(sc, s, n, out)
    }

    /// A decode step's calls planned on the GPU (src/devplan.rs) need no host: the step is one graph.
    fn graphable(&self) -> bool {
        self.store.device_on(self.index)
    }

    fn reads_host(&self) -> bool {
        !self.store.device_on(self.index)
    }

    /// The experts a token takes: `forward` routes into the experts' scratch, whose choices stay there after the call for a check to read (`Dyn::trace_routes`).
    fn top_k(&self) -> Option<usize> {
        Some(self.moe.layer.cfg.router.top_k)
    }

    fn bytes(&self) -> usize {
        self.moe.bytes()
    }

    fn pack_shapes(&self) -> Vec<(i64, i64, bool)> {
        self.moe.pack_shapes()
    }

    fn store(&self) -> Option<Rc<ExpertStore>> {
        Some(self.store.clone())
    }
}

/// A mixture-of-experts layer of the expert cache across a group of GPUs (src/dynamic/tp_cache.rs): `LatentCached`'s, the layer's stacks this GPU's slices
/// of the places, the plan the first GPU's.
struct LatentTp {
    moe: LatentMoe,
    rank: Rc<super::tp_cache::Rank>,
    index: usize,
    places: super::tp_cache::Places,
    report: Option<(std::cell::Cell<u32>, std::cell::Cell<std::time::Instant>)>,
    /// The device path (`Places::dev`'s table): a decode step's plan and copies on the GPU, its fills and their count; None: every call planned by the
    /// first GPU's thread.
    dev: Option<(crate::dev::Buf, crate::dev::Buf)>,
}

/// The cache's decode steps planned on the GPU (kernels/kimi.cu's dc_plan and dc_fill: no host in a step, so the step is a graph): a development
/// build's GLYD_KIMI_DEVICE=1.
pub fn device_path() -> bool {
    crate::tune!("GLYD_KIMI_DEVICE").as_deref() == Some("1")
}

impl MoeBlock for LatentTp {
    unsafe fn forward(&self, e: &dyn NhHost, h: u64, n: usize, out: u64) -> Result<()> {
        use super::tp_cache::{Call as TpCall, Rank, Stage as TpStage};
        let m = &self.moe;
        let (c, s) = (&m.layer.cfg, e.dev().stream);
        if e.mix().bytes < n * c.router_hidden * 2 || e.xc().bytes < n * c.router_hidden * 2 {
            return err(format!("{n} rows of {} values do not fit the engine's buffers", c.router_hidden));
        }
        if e.moe_scratch().get().is_none() {
            let _ = e.moe_scratch().set(MoeScratch::new(e.dev(), e.lib(), &[&m.layer], e.chunk())?);
        }
        let sc = e.moe_scratch().get().ok_or_else(|| Error("the mixture-of-experts scratch is not made".into()))?;
        let (z, y, gu) = m.down(e, sc, h, n)?;
        m.layer.route(sc, s, h, c.router_hidden, n)?;
        // (a decode step on the device path: the places looked up and the misses copied in by the GPU, the products over them; nothing waits for the host)
        if let (1, Some((fills, nfill)), Some(t)) = (n, &self.dev, self.places.dev.as_ref()) {
            let pairs = c.router.top_k;
            let (po, eo, la, rf, me) = t.at();
            let k = &m.k;
            crate::launch!(k.dc_plan, [1, 1, 1], [256, 1, 1], s; sc.ids.ptr, pairs as i32, po, eo, la, rf, me, t.experts as i32, t.slots as i32, sc.way.ptr, fills.ptr, nfill.ptr)?;
            crate::launch!(k.dc_fill, [16, pairs as u32, 1], [256, 1, 1], s; fills.ptr, nfill.ptr, t.reg.ptr)?;
            m.layer.shared_from(e.dense_by(), sc, s, gu, n)?;
            m.layer.experts_products(e.lib(), sc, s, z, n, y, Some(sc.way.ptr), 1)?;
            m.layer.experts_sum(sc, s, n, y, 0, 0)?;
            m.k.rms2(s, y, m.latent, m.norm.ptr, z, m.latent, m.latent, m.eps, n as u32)?;
            e.lin(&m.up, z, n, out)?;
            return m.layer.shared_add(sc, s, n, out);
        }
        let call = TpCall { ids: sc.ids.ptr, wts: sc.wts.ptr, z, way: sc.way.ptr, part: sc.cpu.ptr, tokens: n, pairs: n * c.router.top_k };
        self.rank.run(self.index, &self.places, &call, s, &mut || m.layer.shared_from(e.dense_by(), sc, s, gu, n), &mut |stage| match stage {
            TpStage::Products(_, waves, true) => m.layer.experts_products(e.lib(), sc, s, z, n, y, Some(sc.way.ptr), waves),
            TpStage::Products(..) => Rank::zero(y, n * c.hidden * 2, s),
            TpStage::Sum(extra) => m.layer.experts_sum(sc, s, n, y, 0, extra),
        })?;
        m.k.rms2(s, y, m.latent, m.norm.ptr, z, m.latent, m.latent, m.eps, n as u32)?;
        e.lin(&m.up, z, n, out)?;
        if let Some((cnt, at)) = self.report.as_ref().filter(|_| n == 1) {
            cnt.set(cnt.get() + 1);
            if cnt.get() % 64 == 0 {
                eprintln!("64 steps in {:.1} ms; {}", at.get().elapsed().as_secs_f64() * 1e3, self.rank.report());
                at.set(std::time::Instant::now());
            }
        }
        m.layer.shared_add(sc, s, n, out)
    }

    fn graphable(&self) -> bool {
        self.dev.is_some()
    }

    /// As `LatentCached`'s: `forward` routes into the experts' scratch.
    fn top_k(&self) -> Option<usize> {
        Some(self.moe.layer.cfg.router.top_k)
    }

    fn bytes(&self) -> usize {
        self.moe.bytes()
    }

    fn pack_shapes(&self) -> Vec<(i64, i64, bool)> {
        self.moe.pack_shapes()
    }
}

/// A layer's experts packed straight into pinned memory, the expert cache's host tier, from the checkpoint (`names`: each expert's gate, up and down, FP4 as
/// released, their codes and their scales; `f` the layer's experts in an error): each expert's three matrices read with each thread's own buffers, gate and
/// up packed into the two halves of its first matrix's place and down into its second's, checked there (glyd_gpu::pack's `_into`s); in the layout with
/// packed scales where every expert's scales fit it, else as released. Whether packed, and the two matrices' strides (codes, scales) and buffers. No copy
/// of the layer is made: a load of Kimi-K3 joined each layer's 15 GB, copied it into pinned memory and freed it, and spent about half its time in the TLB
/// shootdowns of that.
fn pack_into_host(
    ck: &Checkpoint,
    names: &[[(String, String); 3]],
    f: &str,
    inter: usize,
    latent: usize,
    threads: usize,
    portable: bool,
) -> Result<(bool, [(u64, u64, crate::dev::Pinned, crate::dev::Pinned); 2])> {
    use glyd_gpu::pack::{fp4_bytes, pack_fp4_into, pack_fp4r_into};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let experts = names.len();
    for packed in [true, false] {
        let ((gd, gs), (dd, ds)) = (fp4_bytes(inter, latent, packed), fp4_bytes(latent, inter, packed));
        let (ud, us) = (2 * gd, 2 * gs);
        // (portable: pinned for every GPU's copies, where every GPU of a group copies its slices from it)
        let pin = |b: usize| if portable { crate::dev::Pinned::portable(b) } else { crate::dev::Pinned::new(b) };
        let bufs = [pin(experts * ud)?, pin(experts * us)?, pin(experts * dd)?, pin(experts * ds)?];
        let ptrs: Vec<usize> = bufs.iter().map(|b| b.ptr as usize).collect();
        let (next, bad, failed) = (AtomicUsize::new(0), AtomicBool::new(false), std::sync::Mutex::new(None::<Error>));
        let pk = if packed { pack_fp4r_into } else { pack_fp4_into };
        std::thread::scope(|sc| {
            for _ in 0..threads.min(experts).max(1) {
                sc.spawn(|| {
                    let mut raw: [Vec<u8>; 6] = Default::default();
                    loop {
                        let x = next.fetch_add(1, Ordering::Relaxed);
                        if x >= experts || bad.load(Ordering::Relaxed) || failed.lock().map_or(true, |g| g.is_some()) {
                            break;
                        }
                        let read = |n: &str, buf: &mut Vec<u8>| -> Result<()> {
                            let (file, t) = ck.get(n).ok_or_else(|| Error(format!("{f}: no tensor {n}")))?;
                            buf.resize(t.bytes as usize, 0);
                            io(file.read_into_uncached(t, buf))
                        };
                        let r = (|| -> Result<bool> {
                            // (gate, up, down: each one's codes, then its scales)
                            for (k, (codes, scales)) in names[x].iter().enumerate() {
                                read(codes, &mut raw[2 * k])?;
                                read(scales, &mut raw[2 * k + 1])?;
                            }
                            // SAFETY: expert x's place in each buffer (x times its stride, its stride long) is written by this item alone, and the buffers live for the scope.
                            let place = |b: usize, stride: usize| unsafe { std::slice::from_raw_parts_mut((ptrs[b] as *mut u8).add(x * stride), stride) };
                            let (ud_, us_, dd_, ds_) = (place(0, ud), place(1, us), place(2, dd), place(3, ds));
                            let (g_d, u_d) = ud_.split_at_mut(gd);
                            let (g_s, u_s) = us_.split_at_mut(gs);
                            Ok(pk(&raw[0], &raw[1], inter, latent, g_d, g_s)
                                && pk(&raw[2], &raw[3], inter, latent, u_d, u_s)
                                && pk(&raw[4], &raw[5], latent, inter, dd_, ds_))
                        })();
                        match r {
                            Ok(true) => {}
                            Ok(false) => bad.store(true, Ordering::Relaxed),
                            Err(e) => {
                                if let Ok(mut g) = failed.lock() {
                                    g.get_or_insert(e);
                                }
                            }
                        }
                    }
                });
            }
        });
        if let Some(e) = failed.into_inner().ok().flatten() {
            return Err(e);
        }
        if !bad.into_inner() {
            let [a, b, c, d] = bufs;
            return Ok((packed, [(ud as u64, us as u64, a, b), (dd as u64, ds as u64, c, d)]));
        }
    }
    err(format!("{f}: experts the FP4 layouts do not hold exactly"))
}

/// How a stage holds its blocks of experts: a hummingbird directory's (None: the release's), the expert cache's store and caching, the penguin level's places
/// (None, or as many as a layer's experts: all on the GPU), the group of GPUs' shared cache and this GPU's place in the group, the threads that pack, on the
/// GPU `ordinal`.
pub(crate) struct LatentHeld<'a> {
    pub(crate) hb: Option<&'a crate::hb_pack::HbDir>,
    pub(crate) hb_store: Option<&'a Rc<ExpertStore>>,
    pub(crate) caching: Option<&'a crate::hbg_store::HbCaching>,
    pub(crate) places: Option<usize>,
    pub(crate) tp_rank: Option<&'a Rc<super::tp_cache::Rank>>,
    pub(crate) tpr: Option<(usize, usize)>,
    pub(crate) store: &'a Rc<ExpertStore>,
    pub(crate) threads: usize,
    pub(crate) ordinal: i32,
}

/// The matrix of `names` stacked by rows (several: zero rows after them to `lower::FUSED_ROWS`s, never read), packed at `layout`: this GPU's slice of its rows where
/// every layer is across a group of GPUs and the group takes it; a shape the library does not pack (rows not a multiple of 64, columns of 16) held as saved, whole.
fn packed_mat(ck: &Checkpoint, names: &[String], layout: Layout) -> Result<Mat> {
    let (mut rows, mut cols) = (0usize, 0usize);
    for n in names {
        let (_, t) = ck.get(n).ok_or_else(|| Error(format!("no tensor {n}")))?;
        if t.shape.len() != 2 || t.dtype != "BF16" || (cols != 0 && t.shape[1] as usize != cols) {
            return err(format!("{n}: {} {:?}, not a bf16 matrix of {cols} columns", t.dtype, t.shape));
        }
        (rows, cols) = (rows + t.shape[0] as usize, t.shape[1] as usize);
    }
    let mut members = names.to_vec();
    if names.len() > 1 {
        rows = super::lower::fused(rows);
        members.push(crate::weights::ZERO_ROWS.to_string());
    }
    let w = crate::weights::item_words(ck, &crate::weights::Item { members, rows, cols })?;
    if rows % 64 != 0 || cols % 16 != 0 {
        return Ok(Mat::Dense(upload_bytes(as_bytes(&w))?, rows, cols));
    }
    let sliced = super::tp::slicer().filter(|t| t.slices(rows, cols));
    let (r0, rn) = sliced.map_or((0, rows), |t| t.rows(rows));
    let mut pk = upload_packed(pack_words(&w[r0 * cols..(r0 + rn) * cols], rn, cols, layout, &names[0])?)?;
    if sliced.is_some() {
        pk.tp_rows = rows;
    }
    Ok(Mat::Packed(pk))
}

/// The Moe kind's block of experts in a latent with its own projections and the norm of their sum (`Latent::norm_out`), the experts as the checkpoint holds
/// them in bf16 (ERNIE's): the core's layer held as the resident experts are (`held`: the router over the model's width, two routers' fp32 weights where it
/// has them, the choice bias, a scale an expert), the latent's down projection with the shared expert's gate and up riding in its product, the experts on
/// the latent, its norm of their sum (an RMS norm with a weight, the normed value rounded before the weight: `KernLatent::rms2`) and its up projection, the
/// shared expert's down; `LatentMoe` runs it. What it does not run is refused in words: a latent with a norm of its input or of each expert's output, no norm
/// of the sum or another, a gated shared expert.
pub(crate) fn latent_resident(
    m: &kinds::Moe,
    roles: &[(String, Source)],
    hidden: usize,
    ck: &Checkpoint,
    level: Layout,
    at: (Ix, &Held),
    k: &Rc<KernLatent>,
) -> Result<Box<dyn MoeBlock>> {
    let l = at.0.layer;
    let f = format!("layer {l}'s experts");
    let lat = m.latent.as_ref().ok_or_else(|| Error(format!("{f}: no latent, where the latent block's experts work in one")))?;
    let eps = match lat.norm_out {
        Some(n) if n.kind == NormKind::Rms && n.weight == NormWeight::Plain && lat.norm_in.is_none() && lat.expert_norm.is_none() && !m.shared_gate => n.eps,
        _ => {
            return err(format!(
                "{f}: a latent of {lat:?} (a shared gate {}): this block norms the experts' sum alone, an RMS norm with a weight",
                m.shared_gate
            ))
        }
    };
    let one = |r: &str| match roles.iter().find(|(n, _)| n == r).map(|(_, s)| s) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("{f}: the role {r} is {x:?}, where one tensor is")),
    };
    let mut layer = held(m, roles, hidden, ck, level, Some(at))?;
    // (the shared expert's gate and up are the down projection's product's rows: its own first matrix a shape alone)
    if let Some(sx) = layer.shared.as_mut() {
        let (r, c) = (sx.up.pack.rows as usize, sx.up.pack.cols as usize);
        sx.up = PackBuf::shape_only(r, c)?;
    }
    let dense = at.1.dense(crate::weights::v7_manifest(&ck.dir)?.as_ref(), level);
    let first: Vec<String> = match m.shared {
        Some(_) => vec![one("latent_down")?, one("shared_gate")?, one("shared_up")?],
        None => vec![one("latent_down")?],
    };
    let small = |n: &str| -> Result<Buf> { upload_bytes(&io(ck.read(n))?) };
    let norm = one("latent_norm_out")?;
    if ck.get(&norm).map(|(_, t)| t.dtype.as_str()) != Some("BF16") {
        return err(format!("{norm}: not bf16, where the latent's norm reads its weight so"));
    }
    Ok(Box::new(LatentMoe {
        layer,
        dg: packed_mat(ck, &first, dense)?,
        up: packed_mat(ck, &[one("latent_up")?], dense)?,
        norm: small(&norm)?,
        latent: lat.dim,
        eps,
        k: k.clone(),
    }))
}

/// What the latent block takes of its kind `m`: its latent (`kinds::Latent`) and the epsilon of the latent's norm of the experts' sum (`Latent::norm_out`, RMS
/// with a weight and two roundings, KimiRMSNorm's). What the block does not run is refused in words: no latent, another norm of the sum or none, a norm of
/// the latent's input or of each expert's output (the executor's latent operations and `latent_normed`'s), a gated shared expert.
fn latent_of(m: &kinds::Moe) -> Result<(&kinds::Latent, f32)> {
    let lat = m.latent.as_ref().ok_or_else(|| Error("no latent, where the latent block's experts work in one".into()))?;
    let eps = match lat.norm_out {
        Some(n) if n.kind == NormKind::Rms && n.weight == NormWeight::Plain && n.rounding == kinds::Rounding::Twice => n.eps,
        n => return err(format!("a latent whose sum takes {n:?}, where the latent block norms it with two roundings (RMS, a weight)")),
    };
    if lat.norm_in.is_some() || lat.expert_norm.is_some() || m.shared_gate {
        return err(format!(
            "a latent of {lat:?} and a shared expert's gate {}: the latent block's latent has a norm of the experts' sum alone, its shared experts no gate",
            m.shared_gate
        ));
    }
    Ok((lat, eps))
}

/// Decoder layer `l`'s block of experts of the kind `m` in a latent (`kinds::Latent`) with its own projections, from its roles' tensors (`roles`; the experts as
/// released in FP4, each matrix's codes with the scales `scales` names), over a model `hidden` wide: the router over the model's width and its choice bias, the
/// latent's down projection with the shared experts' gate and up riding in its product, the experts on the latent, the latent's norm (`Latent::norm_out`) and
/// up projection, the shared experts' down; held as the stage holds them (`held`). What the block does not run is refused in words: experts not in FP4 as
/// released, a latent whose sum is not normed with two roundings, normed experts (`latent_normed`'s), a gated shared expert, an activation the host tier
/// does not compute where it computes the misses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn latent_block(
    m: &kinds::Moe,
    roles: &[(String, Source)],
    hidden: usize,
    scales: &std::collections::BTreeMap<String, String>,
    ck: &Checkpoint,
    layout: Layout,
    l: usize,
    held: &LatentHeld,
    k: &Rc<KernLatent>,
    first: bool,
    guess: &dyn Fn(usize) -> Result<Option<Guess>>,
) -> Result<Box<dyn MoeBlock>> {
    let h = hidden;
    let (lat, eps) = latent_of(m).map_err(|e| Error(format!("layer {l}'s experts: {}", e.msg)))?;
    // (its router is one bf16 product of one factor, as the release holds it)
    m.router.one_scored().map_err(|e| e.context(format!("layer {l}'s experts")))?;
    let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
    let one = |r: &str| match find(r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("layer {l}'s experts' role {r} is {x:?}, where one tensor is")),
    };
    // (each expert's matrices as released, FP4: codes and scales, its gate and up (`experts_gate_up`) then its down)
    let fp4 = |r: &str, each: usize| -> Result<Vec<Vec<(String, String)>>> {
        let Some(Source::Experts(v)) = find(r) else {
            return err(format!("layer {l}'s experts' role {r} is {:?}, where a tensor of each expert's is", find(r)));
        };
        if v.len() != m.experts || v.iter().any(|x| x.len() != each) {
            return err(format!(
                "layer {l}'s experts' role {r}: {} experts of {:?} tensors, where {} of {each} are",
                v.len(),
                v.first().map(Vec::len),
                m.experts
            ));
        }
        v.iter()
            .map(|m| {
                m.iter()
                    .map(|n| {
                        scales.get(n).map(|s| (n.clone(), s.clone())).ok_or_else(|| Error(format!("{n}: not FP4 with its scales, as the experts are read")))
                    })
                    .collect()
            })
            .collect()
    };
    let (gu, dn) = (fp4("experts_gate_up", 2)?, fp4("experts_down", 1)?);
    let names: Vec<[(String, String); 3]> = gu.iter().zip(&dn).map(|(g, d)| [g[0].clone(), g[1].clone(), d[0].clone()]).collect();
    let f = format!("layer {l}'s experts");
    let small = |n: &str| -> Result<Buf> { upload_bytes(&io(ck.read(n))?) };
    let dims = |n: &str| ck.get(n).map(|(_, t)| t.shape.clone()).ok_or_else(|| Error(format!("no tensor {n}")));
    let (latent, experts, top_k) = (lat.dim, m.experts, m.router.top_k);
    // (the experts' width: a hummingbird directory's record's, which holds no matrix of theirs; else their gate's rows as released, its codes two a byte
    // [inter, latent / 2])
    let inter = match held.hb.map(|d| (d, d.of_layer(l))) {
        Some((_, Some(r))) => r.inter,
        Some((d, None)) => return err(format!("{}: no experts for decoder layer {l}", d.dir.display())),
        None => {
            let g = dims(&names.first().ok_or_else(|| Error(format!("{f}: no experts")))?[0].0)?;
            if g.len() != 2 || 2 * g[1] as usize != latent {
                return err(format!("{f}: experts' codes of {g:?}, where the kind's latent is {latent} (two a byte)"));
            }
            g[0] as usize
        }
    };
    let cfg = cfg(m, h, inter)?;
    // (the activation as the host tier computes a miss: SiTU's two betas)
    let situ = match cfg.act {
        Act::Situ { beta, linear } => Ok((beta, linear)),
        a => err(format!("{f}: experts of {a:?} in the computer's memory: the host tier computes SiTU's")),
    };
    // (the shared experts' width, all of them as one: their gate's rows)
    let si = match m.shared {
        Some(_) => dims(&one("shared_gate")?)?[0] as usize,
        None => 0,
    };
    // the experts as released, packed exactly in the smallest FP4 layout that holds them all (DeepSeek-V4's: packed scales, else as released): gate and up stacked as the first matrix;
    // all on the GPU, or places for `p` of them and every expert in the computer's memory, packed there straight from the checkpoint (pack_into_host)
    let slots = held.places.filter(|&p| p < experts);
    let mut tp_places = None;
    let hbx = crate::hbg_store::hb_layer(
        held.hb,
        l,
        held.tpr.is_some(),
        held.caching.zip(held.hb_store),
        cfg.act,
        crate::cpu_hbg::Finish::Rotated,
        held.ordinal,
        top_k,
    )?;
    if hbx.is_some() && slots.is_some() {
        return err(format!("{f}: a hummingbird directory's experts are in the hummingbird expert cache (src/hbg_store.rs), not the penguin level's places"));
    }
    let (up, down) = if hbx.is_some() {
        (ExpertStack::shape_only(experts, 2 * inter, latent), ExpertStack::shape_only(experts, latent, inter))
    } else {
        match slots {
            Some(p) if held.tp_rank.is_some() => {
                let (rank, n) = held.tpr.ok_or_else(|| Error("a group of GPUs without its place".into()))?;
                let cache = held.tp_rank.expect("a group's cache").cache_ref();
                // (the layers' host tiers packed by the GPUs' threads in turn, each the layers of its number, and shared)
                let host = if l % n == rank {
                    let (packed, packs) = pack_into_host(ck, &names, &f, inter, latent, held.threads, true)?;
                    let [(ud, us, a, b), (dd, ds, c2, d2)] = packs;
                    use super::tp_cache::HostBuf;
                    let h = std::sync::Arc::new(super::tp_cache::HostLayer {
                        mats: [[HostBuf(a), HostBuf(b)], [HostBuf(c2), HostBuf(d2)]],
                        stride: [[ud, us], [dd, ds]],
                        packed,
                        inter,
                        latent,
                        act: situ?,
                    });
                    cache.put_host(l, h.clone())?;
                    h
                } else {
                    cache.host(l)?
                };
                let tag = if host.packed { glyd_gpu::pack::FP4R_TAG } else { glyd_gpu::pack::FP4_TAG };
                let mut up = ExpertStack::pooled(tag, [tag << 24, 0, 0], experts, p, 2 * inter / n, latent)?;
                let mut down = ExpertStack::pooled(tag, [tag << 24, 0, 0], experts, p, latent / n, inter)?;
                let slice = [[up.data_stride, up.scale_stride], [down.data_stride, down.scale_stride]];
                if (0..2).any(|m| (0..2).any(|k| slice[m][k] * n as u64 != host.stride[m][k])) {
                    return err(format!("{f}: experts of {:?} bytes in the computer's memory, where {n} GPUs' places hold {slice:?}", host.stride));
                }
                (up.tp_rows, down.tp_rows) = (2 * inter, latent);
                let mut pl = super::tp_cache::Places::new([up.buffers(), down.buffers()], slice, experts, p)?;
                // (the device path places a step's experts at once: a layer of fewer places than a token's choices is the host's, in waves)
                if device_path() && p >= top_k {
                    pl.attach_device(&host, rank)?;
                }
                tp_places = Some(pl);
                (up, down)
            }
            None => {
                // (read by the packing threads: what they need of the holding alone)
                let tpr = held.tpr;
                let fp4 = |x: usize, packed_scales: bool| -> Result<Option<(glyd_gpu::pack::Tiered, glyd_gpu::pack::Tiered)>> {
                    let raw = |w: &(String, String)| -> Result<(Vec<u8>, Vec<u8>)> { Ok((io(ck.read(&w.0))?, io(ck.read(&w.1))?)) };
                    let pk = if packed_scales { glyd_gpu::pack::pack_fp4r_checked } else { glyd_gpu::pack::pack_fp4_checked };
                    let ((mut uq, mut ue), (gq, ge), (dq, de)) = (raw(&names[x][0])?, raw(&names[x][1])?, raw(&names[x][2])?);
                    uq.extend(gq);
                    ue.extend(ge);
                    // (a group of GPUs: this GPU's rows of each, codes half a byte a value and a scale a run of 32)
                    let rows_of = |q: &[u8], sc: &[u8], rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>, usize) {
                        match tpr {
                            Some((rank, n)) => {
                                let (r0, rn) = (rank * rows / n, rows / n);
                                (q[r0 * cols / 2..(r0 + rn) * cols / 2].to_vec(), sc[r0 * cols / 32..(r0 + rn) * cols / 32].to_vec(), rn)
                            }
                            None => (q.to_vec(), sc.to_vec(), rows),
                        }
                    };
                    let (uq, ue, ur) = rows_of(&uq, &ue, 2 * inter, latent);
                    let (dq, de, dr) = rows_of(&dq, &de, latent, inter);
                    Ok(pk(&uq, &ue, ur, latent).zip(pk(&dq, &de, dr, inter)))
                };
                let (mut ups, mut downs) = (Vec::with_capacity(experts), Vec::with_capacity(experts));
                for packed_scales in [true, false] {
                    (ups.clear(), downs.clear());
                    let mut all = true;
                    crate::weights::ordered(experts, held.threads, 2 * held.threads, &|x| fp4(x, packed_scales), |_, pr| {
                        match pr {
                            Some((u, d)) => (ups.push(u), downs.push(d)),
                            None => (all = false, ()),
                        };
                        Ok(())
                    })?;
                    if all {
                        break;
                    }
                }
                if ups.len() != experts {
                    return err(format!("{f}: experts the FP4 layouts do not hold exactly"));
                }
                let (ju, jd) = (Joined::of(&ups.iter().collect::<Vec<_>>())?, Joined::of(&downs.iter().collect::<Vec<_>>())?);
                drop((ups, downs));
                let (mut su, mut sd) = (ExpertStack::upload(&ju)?, ExpertStack::upload(&jd)?);
                if let Some((_, n)) = held.tpr {
                    (su.tp_rows, sd.tp_rows) = (su.rows * n, sd.rows * n);
                }
                (su, sd)
            }
            Some(p) => {
                let (packed, packs) = pack_into_host(ck, &names, &f, inter, latent, held.threads, false)?;
                let tag = if packed { glyd_gpu::pack::FP4R_TAG } else { glyd_gpu::pack::FP4_TAG };
                let up = ExpertStack::pooled(tag, [tag << 24, 0, 0], experts, p, 2 * inter, latent)?;
                let down = ExpertStack::pooled(tag, [tag << 24, 0, 0], experts, p, latent, inter)?;
                let [(ud, us, a, b), (dd, ds, c2, d2)] = packs;
                if [ud, us, dd, ds] != [up.data_stride, up.scale_stride, down.data_stride, down.scale_stride] {
                    return err(format!(
                        "{f}: experts of {ud} + {us} and {dd} + {ds} bytes, where the places hold {} + {} and {} + {}",
                        up.data_stride, up.scale_stride, down.data_stride, down.scale_stride
                    ));
                }
                let host = vec![
                    PinnedPack { data: a, scales: b, stride: [ud, us], dev: up.buffers() },
                    PinnedPack { data: c2, scales: d2, stride: [dd, ds], dev: down.buffers() },
                ];
                // (the host computes the misses it is better at from the host tier's bytes as they are: src/cpu_fp4.rs)
                let (beta, linear) = situ?;
                let half = crate::offload::HostHalf::Fp4 { inter, latent, packed, act: crate::cpu_fp4::Act::Situ { beta, linear } };
                held.store.add_layer_pinned(l, experts, p, host, Some(half))?;
                (up, down)
            }
        }
    };
    // (the latent's down projection and the shared experts' gate and up, one product of the layer's input: one fewer a layer, and one gather fewer across
    // GPUs; the shared expert's first matrix a shape there, never multiplied by)
    let first_product: Vec<String> = match m.shared {
        Some(_) => vec![one("latent_down")?, one("shared_gate")?, one("shared_up")?],
        None => vec![one("latent_down")?],
    };
    let dg = packed_mat(ck, &first_product, layout)?;
    let sh = match m.shared {
        Some(_) => {
            let Mat::Packed(sd) = packed_mat(ck, &[one("shared_down")?], layout)? else {
                return err(format!("{f}: the shared experts' down projection is not packed"));
            };
            Some(Shared { inter: si, up: PackBuf::shape_only(2 * si, h)?, down: sd, gate: None, act: None, scale: if m.shared_average { 0.5 } else { 1.0 } })
        }
        None => None,
    };
    // (a router's choice bias where the kind has one)
    let bias = if m.router.bias { Some(f32s(ck, &one("choice_bias")?)?) } else { None };
    let w = MoeWeights { router: small(&one("router")?)?, bias, escale: None, up, down: Down::Block(down) };
    let layer = match hbx {
        Some(x) => x.into_layer(cfg, w.router, w.bias, None, sh)?,
        None => MoeLayer::new(cfg, w, sh)?,
    };
    let b = LatentMoe { layer, dg, up: packed_mat(ck, &[one("latent_up")?], layout)?, norm: small(&one("latent_norm_out")?)?, latent, eps, k: k.clone() };
    Ok(match slots {
        None => Box::new(b),
        Some(_) if tp_places.is_some() => {
            let report = (crate::tune!("GLYD_KIMI_STATS").is_some() && held.tpr.is_some_and(|r| r.0 == 0) && first)
                .then(|| (std::cell::Cell::new(0), std::cell::Cell::new(std::time::Instant::now())));
            let dev = if tp_places.as_ref().is_some_and(|pl| pl.dev.is_some()) {
                Some((crate::dev::Buf::new(top_k * 8)?, crate::dev::Buf::zeroed(4)?))
            } else {
                None
            };
            Box::new(LatentTp {
                moe: b,
                rank: held.tp_rank.cloned().expect("a group's cache"),
                index: l,
                places: tp_places.take().expect("the places"),
                report,
                dev,
            })
        }
        Some(_) => {
            let report =
                (crate::tune!("GLYD_KIMI_STATS").is_some() && first).then(|| (std::cell::Cell::new(0), std::cell::Cell::new(std::time::Instant::now())));
            Box::new(LatentCached { moe: b, store: held.store.clone(), index: l, guess: guess(top_k)?, report })
        }
    })
}

#[cfg(test)]
mod tests {
    use crate::moe::{Act, Scoring};
    use crate::runtime::kinds::{self, Mlp, Moe, Router, RouterScore};

    /// A block level's routed experts saved once from the release (`save_experts`, Qwen4's block levels) read back (`SavedExperts::read`) as `held` packs
    /// them from the release (`level_packs`, `block_packs`): every block of Qwen4's small model (its n-gram embedding shifting its blocks) byte for byte, at
    /// kestrel, linnet and wren, the bytes said the files'. A file cut short is refused, never read as experts; a directory with no glyd.json of this format
    /// holds none; penguin is not saved.
    #[cfg(feature = "dev")]
    #[test]
    fn saved_experts_read_back_as_the_release_packs_them() {
        use super::{level_packs, of_ffn_layers, save_experts, SavedExperts, PLAIN};
        use crate::weights::Layout;
        let dir = std::env::temp_dir().join(format!("glyd-saved-experts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src = dir.join("src");
        crate::logits::qwen4_random(&src).unwrap();
        let m = crate::runtime::config::ModelConfig::load(&src).unwrap();
        let (kinds, _) = crate::runtime::describe::describe_dir_of(&src, &m).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&src).unwrap();
        let blocks: Vec<_> = of_ffn_layers(&kinds, (0, m.layers().unwrap())).collect();
        assert!(blocks.len() > 1 && blocks.iter().any(|(ix, _, _)| ix.moe != ix.layer || ix.layer > 0));
        for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let out = dir.join(level.name());
            let bytes = save_experts(&src, &m, level, &out, ("tiny", None), &|_, _, _| {}).unwrap();
            let saved = SavedExperts::open(&out).unwrap().unwrap();
            assert_eq!((saved.layout, saved.len()), (level, blocks.len()));
            let mut sum = 0u64;
            for (ix, moe, roles) in &blocks {
                let (ju, jd) = level_packs(moe, roles, &ck, None, level, &PLAIN).unwrap();
                let (su, sd) = saved.read(ix.moe).unwrap().unwrap();
                assert_eq!((su.tag, su.tiers, su.experts, su.rows, su.cols), (ju.tag, ju.tiers, ju.experts, ju.rows, ju.cols), "{level:?} block {}", ix.moe);
                assert!(su.data == ju.data && su.scales == ju.scales && sd.bytes() == jd.bytes(), "{level:?} block {}", ix.moe);
                sum += (su.data.len() + su.scales.len() + sd.bytes()[0].len() + sd.bytes()[1].len()) as u64;
            }
            assert_eq!(sum, bytes);
            assert!(saved.read(blocks.len() + 7).unwrap().is_none());
        }
        // (a file cut short: refused)
        let out = dir.join(Layout::Int6.name());
        let f = std::fs::read_dir(&out).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "safetensors")).unwrap();
        let len = std::fs::metadata(&f).unwrap().len();
        std::fs::OpenOptions::new().write(true).open(&f).unwrap().set_len(len - 64).unwrap();
        let saved = SavedExperts::open(&out).unwrap().unwrap();
        assert!(blocks.iter().any(|(ix, _, _)| saved.read(ix.moe).is_err()), "a file cut short is refused");
        assert!(SavedExperts::open(&src).unwrap().is_none(), "the release holds none");
        assert!(save_experts(&src, &m, Layout::Tiered, &dir.join("mma"), ("tiny", None), &|_, _, _| {}).is_err(), "penguin is not saved");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn qwen() -> Moe {
        let mlp = Mlp { act: kinds::Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        Moe {
            router: Router {
                score: RouterScore::Softmax,
                logit_scale: 1.0,
                bias: false,
                groups: None,
                top_k: 10,
                renorm: true,
                scale: 1.0,
                hash: false,
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
                capacity: None,
            },
            experts: 512,
            expert: mlp,
            shared: Some(mlp),
            shared_gate: true,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        }
    }

    /// The Qwen3.5 layout with experts saved at a block level (`pack::run_with`: each expert's gate and up one pack under the gate's name, its down another, the
    /// shared expert's two) is read back as the same packs the loader makes of the release's weights at that level (`block_packs`, `pack_of`), and its widths
    /// as the release's: the experts' and the shared expert's first matrices' rows, a gate's and an up's.
    #[cfg(feature = "dev")]
    #[test]
    fn a_saved_directorys_fused_experts_are_the_packs_of_the_release() {
        use super::{block_packs, pack_of, rows_cols, Source, Stacked};
        use crate::weights::Layout;
        let dir = std::env::temp_dir().join(format!("glyd-experts-v7-{}", std::process::id()));
        let (src, out) = (dir.join("src"), dir.join("i5"));
        let _ = std::fs::remove_dir_all(&dir);
        crate::logits::qwen35moe_random(&src).unwrap();
        crate::pack::run_with(src.to_str().unwrap(), &out, 4, glyd_gpu::save::Layout::Int5, true).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&src).unwrap();
        let (a, b) = (glyd_gpu::safetensors::Checkpoint::open(&src).unwrap(), glyd_gpu::safetensors::Checkpoint::open(&out).unwrap());
        let v7 = crate::weights::v7_manifest(&out).unwrap();
        assert_eq!(v7.as_ref().map(|x| x.0), Some(Layout::Int5));
        let mut blocks = 0;
        for (_, m, roles) in super::of_layers(&d, (0, 4), 2) {
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::of(find("experts_gate_up"), m.experts, "up").unwrap(), Stacked::of(find("experts_down"), m.experts, "down").unwrap());
            let (ra, rb) = (
                rows_cols(
                    &a,
                    None,
                    match find("experts_gate_up") {
                        Some(Source::Experts(v)) => &v[0],
                        _ => panic!("an expert's tensors"),
                    },
                    &super::PLAIN,
                )
                .unwrap(),
                up.dims(&b, v7.as_ref(), m.experts).unwrap(),
            );
            assert_eq!((ra, rb), ((256, 1024), (256, 1024)), "the experts' first matrices: a gate's and an up's rows");
            let ((ja, da), (jb, db)) = (
                block_packs(&up, &down, &a, None, m.experts, Layout::Int5, m).unwrap(),
                block_packs(&up, &down, &b, v7.as_ref(), m.experts, Layout::Int5, m).unwrap(),
            );
            assert!(ja.data == jb.data && ja.scales == jb.scales && (ja.rows, ja.cols, ja.experts) == (jb.rows, jb.cols, jb.experts));
            assert!(da.bytes() == db.bytes(), "the experts' second matrices");
            let one = |r: &str| match find(r) {
                Some(Source::Tensor(n)) => n.clone(),
                _ => panic!("{r}"),
            };
            let first = vec![one("shared_gate"), one("shared_up")];
            assert_eq!(
                (rows_cols(&a, None, &first, &super::PLAIN).unwrap(), rows_cols(&b, v7.as_ref(), &first, &super::PLAIN).unwrap()),
                ((256, 1024), (256, 1024))
            );
            for members in [first, vec![one("shared_down")]] {
                let (pa, pb) = (pack_of(&a, None, &members, Layout::Int5).unwrap(), pack_of(&b, v7.as_ref(), &members, Layout::Int5).unwrap());
                assert!(pa.data == pb.data && pa.b1 == pb.b1 && pa.b2 == pb.b2 && (pa.rows, pa.cols) == (pb.rows, pb.cols), "{members:?}");
            }
            blocks += 1;
        }
        assert_eq!(blocks, 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The draft head's experts of a model whose release stacks a layer's in one tensor (Qwen4's small model with its head) are read from a save at each block
    /// level byte for byte as the loader packs them from the release's whole tensors, the shared expert's two matrices with them (`host_mats`): the save holds
    /// the head's experts a pack an expert, as it does the model's own, and is described so (`Described::as_saved`), every name of them a pack the save has. The
    /// release's whole tensors are not in it, so a description that names those is refused. A plan counts the head of either alike.
    #[cfg(feature = "dev")]
    #[test]
    fn a_saved_draft_heads_stacked_experts_are_the_packs_of_the_release() {
        use super::{host_mats, of_head, Source};
        use crate::weights::{member_rows, Layout};
        use glyd_gpu::safetensors::Checkpoint;
        let dir = std::env::temp_dir().join(format!("glyd-experts-head-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src = dir.join("src");
        crate::logits::qwen4_mtp_random(&src).unwrap();
        let (release, _) = crate::runtime::describe::describe_dir(&src).unwrap();
        let a = Checkpoint::open(&src).unwrap();
        for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let dense = crate::parts::Parts::of(crate::support::Family::Qwen4, true, level).at(crate::parts::Part::Shared);
            let out = dir.join(level.name());
            crate::pack::run_with(src.to_str().unwrap(), &out, 4, level, true).unwrap();
            let (save, _) = crate::runtime::describe::describe_dir(&out).unwrap();
            let b = Checkpoint::open(&out).unwrap();
            assert!(save.own_head() && crate::pack::described_head(&save).unwrap() == crate::pack::described_head(&release).unwrap(), "{level:?}: the head");
            let (mut blocks, mut stacks) = (0, 0);
            for ((_, m, whole), (_, _, parts)) in of_head(&release, 0).zip(of_head(&save, 0)) {
                for ((r, x), (_, y)) in whole.iter().zip(parts).filter(|((r, _), _)| r.starts_with("experts_")) {
                    let (Source::Tensor(n), Source::Experts(each)) = (x, y) else { panic!("{level:?}: {r}: {x:?} in the release, {y:?} in the save") };
                    assert!(a.get(n).is_some() && b.get(n).is_none() && each.len() == m.experts, "{level:?}: {n}");
                    for part in each.iter().flatten() {
                        assert!(member_rows(part).is_some_and(|(of, _, _)| of == n), "{level:?}: {part}");
                        assert!(b.get(&format!("{part}.glyd_data")).is_some(), "{level:?}: {part}: a pack of the save");
                    }
                    stacks += 1;
                }
                let read = |roles: &[(String, Source)], ck: &Checkpoint| host_mats(m, roles, ck, (level, dense), &release.stored());
                assert!(read(parts, &b).unwrap() == read(whole, &a).unwrap(), "{level:?}: the save's packs are not the release's");
                assert!(read(whole, &b).is_err_and(|e| e.msg.contains("no tensor")), "{level:?}: the release's names, read from the save");
                blocks += 1;
            }
            assert_eq!((blocks, stacks), (1, 2), "{level:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Ergo's random model: each layer's experts stacked with every matrix stored [in, out] (`describe::Source::Transposed` of the stack) are read turned
    /// (`Stacked::Turned`), each expert's matrix the description's [out, in], the words the CPU reference loads (and `logits::experts_apart` compares an
    /// engine's stacks with), by its rows alone; the lossless level's pack of the stack is the one of those words. Its router (stored [hidden, experts]) and
    /// its shared expert, which the lowering runs, are read turned too.
    #[cfg(feature = "dev")]
    #[test]
    fn turned_stacks_are_read_as_the_reference_reads_them() {
        use super::Stacked;
        use crate::weights::{pack_words, Layout};
        use glyd_gpu::safetensors::Checkpoint;
        let dir = std::env::temp_dir().join(format!("glyd-experts-turned-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::logits::ergo_random(&dir).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let m = crate::runtime::reference::model::RefModel::load(&d, &crate::runtime::reference::model::described_source(&ck, &d)).unwrap();
        let bf = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| (x.to_bits() >> 16) as u16).collect() };
        let mut blocks = 0;
        for (ix, k, roles) in super::of_layers(&d, (0, 4), 2) {
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let p = &m.layers.iter().filter(|l| matches!(l.block.body, kinds::Body::Ffn(kinds::Ffn::Moe(_)))).nth(ix.moe).unwrap().p;
            for (role, dims) in [("experts_up", (128, 256)), ("experts_down", (256, 128))] {
                let s = Stacked::of(find(role), k.experts, role).unwrap();
                assert!(matches!(s, Stacked::Turned(_)), "{ix:?} {role}");
                assert_eq!(s.dims(&ck, None, k.experts).unwrap(), dims, "{ix:?} {role}");
                let whole: Vec<u16> = (0..k.experts).flat_map(|e| s.expert(&ck, e, dims.0, dims.1).unwrap()).collect();
                assert_eq!(whole, bf(p.vec(role).unwrap()), "{ix:?} {role}: the reference's words");
                assert_eq!(s.rows_of_each(&ck, k.experts, dims, 0, dims.0).unwrap(), whole, "{ix:?} {role}");
                let (a, b) =
                    (s.lossless(&ck, k.experts, Layout::Tiered).unwrap(), pack_words(&whole, k.experts * dims.0, dims.1, Layout::Tiered, "the stack").unwrap());
                assert!(a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols), "{ix:?} {role}");
            }
            // (the router, turned: an expert's weights a row, the reference's)
            let Some(super::Source::Transposed(n)) = find("router") else { panic!("{ix:?}: a router stored turned") };
            let v: Vec<f32> =
                super::bias_f32(&ck.get(n).unwrap().1.dtype, &ck.read(n).unwrap()).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            assert_eq!(super::super::turned(&v, k.experts).unwrap(), p.vec("router").unwrap(), "{ix:?}");
            blocks += 1;
        }
        assert_eq!(blocks, 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Experts stacked a layer in FP8 with an fp32 scale a block of each expert's matrix (Step5's release) are read for the FP8 holding an expert at a
    /// time: an expert's bytes of the gate's stack then the up's, and its scales of each stack's scale tensor stacked alike, are the bytes and scales
    /// the per-tensor reading (`f8_read`, GLM's form) gives of the same matrices stored a tensor an expert; the down's one stack likewise. The shape is
    /// the parts' rows' sum and the one width, and a stack of another count of experts, of rows that are not whole blocks, of bf16, or with scales of
    /// another type or shape is not this form.
    #[test]
    fn an_fp8_stacks_experts_are_read_as_the_per_tensor_bytes() {
        use glyd_gpu::safetensors::Checkpoint;
        let dir = std::env::temp_dir().join(format!("glyd-experts-f8-stacks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (e, inter, hidden) = (3usize, 128usize, 256usize);
        let mut state = 0x2026_1203u64;
        let mut byte = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let mut bytes = |n: usize| -> Vec<u8> { (0..n).map(|_| byte()).collect() };
        // (the stacks: codes [experts, rows, cols], scales [experts, rows / 128, cols / 128] in fp32)
        let stacks = [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter), ("ragged", 192, hidden)];
        let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut scales = std::collections::BTreeMap::new();
        for (n, r, c) in stacks {
            let grid = if n == "ragged" { [e, 2, c / 128] } else { [e, r / 128, c / 128] };
            let (q, s) = (bytes(e * r * c), bytes(grid.iter().product::<usize>() * 4));
            // (the same matrices a tensor an expert, each with its own scales)
            for x in 0..e.min(if n == "ragged" { 0 } else { e }) {
                let per = grid[1] * grid[2] * 4;
                tensors.push((format!("{n}.{x}"), "F8_E4M3", vec![r as u64, c as u64], q[x * r * c..(x + 1) * r * c].to_vec()));
                tensors.push((format!("{n}.{x}_scale_inv"), "F32", vec![grid[1] as u64, grid[2] as u64], s[x * per..(x + 1) * per].to_vec()));
                scales.insert(format!("{n}.{x}"), format!("{n}.{x}_scale_inv"));
            }
            tensors.push((n.to_string(), "F8_E4M3", vec![e as u64, r as u64, c as u64], q));
            tensors.push((format!("{n}_scale_inv"), "F32", grid.iter().map(|&d| d as u64).collect(), s));
            scales.insert(n.to_string(), format!("{n}_scale_inv"));
        }
        tensors.push(("plain".into(), "BF16", vec![e as u64, 128, 128], bytes(e * 128 * 128 * 2)));
        tensors.push(("plain_scale_inv".into(), "F32", vec![e as u64, 1, 1], bytes(e * 4)));
        scales.insert("plain".to_string(), "plain_scale_inv".to_string());
        tensors.push(("bytes".into(), "F8_E4M3", vec![e as u64, 128, 128], bytes(e * 128 * 128)));
        tensors.push(("bytes_scale_inv".into(), "U8", vec![e as u64, 1, 1], bytes(e)));
        scales.insert("bytes".to_string(), "bytes_scale_inv".to_string());
        let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &refs).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!(super::stack_blocks(&scales, &ck, "gate"), Some(("gate_scale_inv", inter, hidden)));
        assert_eq!(super::f8_stack_shape(&scales, &ck, &["gate", "up"], e), Some((2 * inter, hidden)));
        assert_eq!(super::f8_stack_shape(&scales, &ck, &["down"], e), Some((hidden, inter)));
        for x in 0..e {
            let (q, s) = super::f8_stack_expert(&scales, &ck, &["gate", "up"], x).unwrap();
            let (pq, ps) = super::f8_read(&scales, &ck, &[format!("gate.{x}"), format!("up.{x}")]).unwrap();
            assert_eq!((q.len(), s.len()), (2 * inter * hidden, 2 * (inter / 128) * (hidden / 128)));
            assert!(q == pq && s.iter().map(|v| v.to_bits()).eq(ps.iter().map(|v| v.to_bits())), "expert {x}'s gate and up");
            let (q, s) = super::f8_stack_expert(&scales, &ck, &["down"], x).unwrap();
            let (pq, ps) = super::f8_read(&scales, &ck, &[format!("down.{x}")]).unwrap();
            assert!(q == pq && s.iter().map(|v| v.to_bits()).eq(ps.iter().map(|v| v.to_bits())), "expert {x}'s down");
        }
        // (what is not the form: another count of experts, two widths, rows that are not whole blocks, bf16, a byte's scales)
        assert_eq!(super::f8_stack_shape(&scales, &ck, &["gate", "up"], e + 1), None);
        assert_eq!(super::f8_stack_shape(&scales, &ck, &["gate", "down"], e), None);
        for n in ["ragged", "plain", "bytes", "none"] {
            assert_eq!(super::stack_blocks(&scales, &ck, n), None, "{n}");
            assert!(super::f8_stack_expert(&scales, &ck, &[n], 0).unwrap_err().msg.contains("no stack of experts in FP8"), "{n}");
        }
        drop(ck);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Step5 as released, its small twin (`logits::step5_released_random`), on the host up to the upload: its first sparse layer's three stacks are
    /// FP8 with an fp32 scale a block of each expert's matrix, which the FP8 holding reads an expert at a time, the gate's rows then the up's: those
    /// bytes with those scales are the weights the CPU reference reads of the stacks by the description (`formats::Stored::tensor`), bit for bit,
    /// weights no bf16 holds; decoding them to bf16 and a block level of them are refused in words. Its second sparse layer's stacks are bf16, the
    /// draw's own words, not this form (the release's last sparse layers).
    #[cfg(feature = "dev")]
    #[test]
    fn step5_as_released_holds_its_fp8_stacks_as_stored_and_its_bf16_layer_as_drawn() {
        use super::{F8Src, Stacked};
        use crate::dynamic::lower::{stacked_f8_blocks, STACKED_F8_BLOCKS_PENGUIN_ONLY};
        use glyd_gpu::safetensors::Checkpoint;
        let tmp = |n: &str| std::env::temp_dir().join(format!("glyd-experts-step5-{n}-{}", std::process::id()));
        let (plain, released) = (tmp("plain"), tmp("released"));
        for d in [&plain, &released] {
            let _ = std::fs::remove_dir_all(d);
        }
        crate::logits::step5_random(&plain).unwrap();
        crate::logits::step5_released_random(&released).unwrap();
        let ((d, _), (pd, _)) = (crate::runtime::describe::describe_dir(&released).unwrap(), crate::runtime::describe::describe_dir(&plain).unwrap());
        assert!(stacked_f8_blocks(&d) && !stacked_f8_blocks(&pd));
        let (ck, pk, st) = (Checkpoint::open(&released).unwrap(), Checkpoint::open(&plain).unwrap(), d.stored());
        let plain_roles: Vec<_> = super::of_layers(&pd, (0, 4), 2).map(|(_, _, r)| r).collect();
        let mut blocks = 0;
        for (i, (ix, m, roles)) in super::of_layers(&d, (0, 4), 2).enumerate() {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_gate_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            assert_eq!((up.dims(&ck, None, e).unwrap(), down.dims(&ck, None, e).unwrap()), ((256, 512), (512, 128)), "{ix:?}");
            let (Some(F8Src::Stacks(un)), Some(F8Src::Stacks(dn))) = (up.f8_src(), down.f8_src()) else { panic!("{ix:?}") };
            if ix.layer == 2 {
                // (bf16, as drawn: the plain model's words)
                assert_eq!((super::f8_stack_shape(&d.scales, &ck, &un, e), super::f8_stack_shape(&d.scales, &ck, &dn, e)), (None, None));
                let pf = |r: &str| plain_roles[i].iter().find(|(n, _)| n == r).map(|(_, s)| s);
                let pu = Stacked::of(pf("experts_gate_up"), e, "up").unwrap();
                assert!((0..e).all(|x| up.expert(&ck, x, 256, 512).unwrap() == pu.expert(&pk, x, 256, 512).unwrap()));
                blocks += 1;
                continue;
            }
            assert_eq!(ix.layer, 1);
            for (names, (rows, cols)) in [(&un, (256, 512)), (&dn, (512, 128))] {
                assert_eq!(super::f8_stack_shape(&d.scales, &ck, names, e), Some((rows, cols)));
                // (the reference's weights of each stack, [experts, its rows, cols])
                let refs: Vec<(Vec<usize>, Vec<f32>)> = names.iter().map(|n| st.tensor(&ck, n).unwrap()).collect();
                let mut off_bf16 = 0;
                for x in 0..e {
                    let (q, sc) = super::f8_stack_expert(&d.scales, &ck, names, x).unwrap();
                    let held = crate::formats::fp8_scaled(&q, &sc, rows, cols).unwrap();
                    let want: Vec<f32> = refs.iter().flat_map(|(shape, v)| v[x * shape[1] * cols..(x + 1) * shape[1] * cols].iter().copied()).collect();
                    assert!(held.iter().map(|v| v.to_bits()).eq(want.iter().map(|v| v.to_bits())), "{ix:?}: expert {x} of {names:?}");
                    off_bf16 += held.iter().filter(|v| v.to_bits() & 0xFFFF != 0).count();
                }
                assert!(off_bf16 > e * rows * cols / 2, "{ix:?}: {off_bf16} weights of {names:?} that bf16 does not hold");
            }
            // (never the bf16 nearest each weight: the decoding and a block level's packs are refused)
            assert!(up.expert(&ck, 0, 256, 512).unwrap_err().msg.contains(STACKED_F8_BLOCKS_PENGUIN_ONLY));
            let lossy = super::host_mats(m, roles, &ck, (crate::weights::Layout::Int6, crate::weights::Layout::Int6), &st).map(|_| ()).unwrap_err();
            assert!(lossy.msg.contains(STACKED_F8_BLOCKS_PENGUIN_ONLY), "{}", lossy.msg);
            blocks += 1;
        }
        assert_eq!(blocks, 2);
        drop((ck, pk));
        for d in [plain, released] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    /// Step5's small model holds each layer's routed experts as three stacks, the gate's and the up's apart (`Source::Rows` of the two). The kind's
    /// block reads the two as one role (`Stacked::Beside`): an expert's matrix is its rows of the gate's stack, then its rows of the up's, each the
    /// bytes the one-stack reading of that tensor gives (`Stacked::One`), of the rows' sum and the one width; a GPU's rows of each and the lossless
    /// level's pack are those of that stack read whole. The down's is one stack, as it was. Stacks of two widths are refused.
    #[cfg(feature = "dev")]
    #[test]
    fn two_stacks_that_are_an_experts_gate_and_up_are_read_as_one_role() {
        use super::Stacked;
        use crate::weights::{pack_words, Layout};
        use glyd_gpu::safetensors::Checkpoint;
        let dir = std::env::temp_dir().join(format!("glyd-experts-beside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::logits::step5_random(&dir).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let mut blocks = 0;
        for (_, m, roles) in super::of_layers(&d, (0, 4), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::of(find("experts_gate_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            let Some(super::Source::Rows(parts)) = find("experts_gate_up") else { panic!("{:?}", find("experts_gate_up")) };
            assert!(matches!((&up, &down), (Stacked::Beside(..), Stacked::One(..))) && parts.len() == 2);
            let (r, c) = up.dims(&ck, None, e).unwrap();
            assert_eq!((r, c), (2 * 128, 512));
            let (gate, upper) = (super::Source::Tensor(parts[0].clone()), super::Source::Tensor(parts[1].clone()));
            let (g, u) = (Stacked::of(Some(&gate), e, "gate").unwrap(), Stacked::of(Some(&upper), e, "up").unwrap());
            let mut whole = Vec::new();
            for x in 0..e {
                let w = up.expert(&ck, x, r, c).unwrap();
                assert_eq!(w[..128 * c], g.expert(&ck, x, 128, c).unwrap()[..], "expert {x}'s gate");
                assert_eq!(w[128 * c..], u.expert(&ck, x, 128, c).unwrap()[..], "expert {x}'s up");
                whole.extend(w);
            }
            let mine: Vec<u16> = (0..e).flat_map(|x| whole[(x * r + 64) * c..(x * r + 192) * c].iter().copied()).collect();
            assert!(up.rows_of_each(&ck, e, (r, c), 64, 128).unwrap() == mine);
            let (a, b) = (up.lossless(&ck, e, Layout::Tiered).unwrap(), pack_words(&whole, e * r, c, Layout::Tiered, "the stack").unwrap());
            assert!(a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols));
            assert!(up.name_of(3).ends_with("moe.up_proj.weight: expert 3") && up.name().contains("moe.gate_proj.weight + "));
            // (the down's stack beside the gate's: two widths)
            let Some(super::Source::Tensor(dn)) = find("experts_down") else { panic!() };
            let odd = super::Source::Rows(vec![parts[0].clone(), dn.clone()]);
            assert!(Stacked::of(Some(&odd), e, "odd").unwrap().dims(&ck, None, e).unwrap_err().msg.contains("of one width"));
            blocks += 1;
        }
        assert_eq!(blocks, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The Qwen3.5 layout's random model with experts and the same model with each layer's experts stacked in two tensors (Qwen3.8-2.4T-A95B's form): the
    /// kind's block reads an expert's matrix of a stacked tensor, by its rows alone, as the per-expert tensors' bytes, and makes the same packs of both forms:
    /// a block level's (every expert's, joined), a lossless level's one pack of a stack (the bytes of the stack read whole and packed, as before), a GPU's
    /// rows of each expert, and the expert cache's tiered places.
    #[cfg(feature = "dev")]
    #[test]
    fn stacked_experts_are_read_as_the_same_packs() {
        use super::{block_packs, Stacked};
        use crate::tiering::TieredPlaces;
        use crate::weights::{pack_words, Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let dir = std::env::temp_dir().join(format!("glyd-experts-stacked-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (each, stacked) = (dir.join("each"), dir.join("stacked"));
        crate::logits::qwen35moe_random(&each).unwrap();
        crate::logits::random_model("qwen35moe-st", &stacked).unwrap();
        let ((de, _), (ds, _)) = (crate::runtime::describe::describe_dir(&each).unwrap(), crate::runtime::describe::describe_dir(&stacked).unwrap());
        let (ce, cs) = (Checkpoint::open(&each).unwrap(), Checkpoint::open(&stacked).unwrap());
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        let mut blocks = 0;
        for ((_, m, re), (_, _, rs)) in super::of_layers(&de, (0, 4), 2).zip(super::of_layers(&ds, (0, 4), 2)) {
            let e = m.experts;
            let find = |roles: &[(String, super::Source)], r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s.clone());
            let (fe, fs) =
                (["experts_gate_up", "experts_down"].map(|r| find(re, r).unwrap()), ["experts_gate_up", "experts_down"].map(|r| find(rs, r).unwrap()));
            let (ue, de_) = (Stacked::of(Some(&fe[0]), e, "up").unwrap(), Stacked::of(Some(&fe[1]), e, "down").unwrap());
            let (us, ds_) = (Stacked::of(Some(&fs[0]), e, "up").unwrap(), Stacked::of(Some(&fs[1]), e, "down").unwrap());
            assert!(matches!((&ue, &us), (Stacked::Each(..), Stacked::One(..))), "a tensor an expert's, and one of them all");
            for (a, b) in [(&ue, &us), (&de_, &ds_)] {
                let (r, c) = a.dims(&ce, None, e).unwrap();
                assert_eq!(b.dims(&cs, None, e).unwrap(), (r, c));
                let whole: Vec<u16> = (0..e).flat_map(|x| a.expert(&ce, x, r, c).unwrap()).collect();
                for x in 0..e {
                    assert_eq!(b.expert(&cs, x, r, c).unwrap(), whole[x * r * c..(x + 1) * r * c], "expert {x}");
                }
                // (a GPU's rows of each: the second 64 of each expert's)
                let mine: Vec<u16> = (0..e).flat_map(|x| whole[(x * r + 64) * c..(x * r + 128) * c].iter().copied()).collect();
                assert!(a.rows_of_each(&ce, e, (r, c), 64, 64).unwrap() == mine && b.rows_of_each(&cs, e, (r, c), 64, 64).unwrap() == mine);
                // (the lossless level's one pack of the stack, at penguin and in the 12-bit layout: the stack read whole and packed)
                for level in [Layout::Tiered, Layout::Twelve] {
                    let w = pack_words(&whole, e * r, c, level, "the stack").unwrap();
                    assert!(same(&a.lossless(&ce, e, level).unwrap(), &w) && same(&b.lossless(&cs, e, level).unwrap(), &w), "{}", level.name());
                }
                // (the expert cache's places: the stack's tiered pack cut per expert)
                let p = glyd_gpu::pack::pack_tiered_checked(&whole, e * r, c).unwrap();
                let (pa, pb, pw) = (
                    TieredPlaces::of(a.tiered(&ce, e, &a.histogram(&ce, e, (r, c)).unwrap()).unwrap(), e).unwrap(),
                    TieredPlaces::of(b.tiered(&cs, e, &b.histogram(&cs, e, (r, c)).unwrap()).unwrap(), e).unwrap(),
                    TieredPlaces::of(p, e).unwrap(),
                );
                for x in [&pa, &pb] {
                    assert!(x.data == pw.data && x.blocks == pw.blocks && x.entries == pw.entries && x.tiers == pw.tiers && x.stride == pw.stride);
                }
            }
            for level in [Layout::Int6, Layout::Int4] {
                let ((ja, da), (jb, db)) = (block_packs(&ue, &de_, &ce, None, e, level, m).unwrap(), block_packs(&us, &ds_, &cs, None, e, level, m).unwrap());
                assert!(ja.data == jb.data && ja.scales == jb.scales && (ja.rows, ja.cols, ja.experts) == (jb.rows, jb.cols, jb.experts));
                assert!(da.bytes() == db.bytes(), "{}", level.name());
            }
            blocks += 1;
        }
        assert_eq!(blocks, 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A model whose layers end with their experts, one of them after an n-gram embedding (Qwen3.8-Flash-Next's tiny model: eight layers of two blocks, the
    /// second of three), numbers each block of experts by its decoder layer, as the family's lowering numbers its `Op::Moe`s, and a stage's by its own layers;
    /// a fixed count of blocks a layer would number them wrong past the n-gram embedding.
    #[test]
    fn a_layer_ends_with_its_experts_whatever_comes_before_them() {
        use super::Source;
        let m: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen4x_tiny_manifest.json")).unwrap();
        let c: serde_json::Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
        let d = crate::runtime::describe::describe(&c).unwrap();
        assert_eq!(d.desc.blocks.len(), 17, "eight layers of two blocks, one of three");
        let of = |layers: (usize, usize)| -> Vec<(usize, usize, bool)> {
            super::of_ffn_layers(&d, layers)
                .map(|(ix, _, roles)| {
                    let own =
                        roles.iter().any(|(r, s)| r == "router" && matches!(s, Source::Tensor(n) if n.contains(&format!("layers.{}.mlp.gate", ix.layer))));
                    (ix.layer, ix.moe, own)
                })
                .collect()
        };
        assert_eq!(of((0, 8)), (0..8).map(|l| (l, l, true)).collect::<Vec<_>>());
        assert_eq!(of((5, 8)), (5..8).map(|l| (l, l, true)).collect::<Vec<_>>());
        assert_ne!(super::of_layers(&d, (0, 8), 2).map(|(ix, ..)| ix.layer).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
    }

    /// The kind's router and activation as the core's layer takes them: a softmax router's logits bf16, a sigmoid's scores fp32 with its scale, the SwiGLU clamp.
    #[test]
    fn a_kind_becomes_the_core_layers_shape() {
        let c = super::cfg(&qwen(), 8192, 2048).unwrap();
        assert_eq!((c.experts, c.router_hidden, c.hidden, c.inter, c.up_rows()), (512, 8192, 8192, 2048, 4096));
        assert_eq!((c.router.scoring, c.router.top_k, c.router.renorm, c.router.scale, c.router.bf16_logits), (Scoring::Softmax, 10, true, 1.0, true));
        assert_eq!(c.act, Act::SwiGlu { limit: None });
        c.check().unwrap();
        let mut g = qwen();
        g.router = Router { score: RouterScore::Sigmoid, bias: true, scale: 2.5, top_k: 8, ..g.router };
        (g.expert.clamp, g.shared, g.shared_gate) = (Some(kinds::Clamp::Gate(10.0)), None, false);
        let c = super::cfg(&g, 4096, 2048).unwrap();
        assert_eq!((c.router.scoring, c.router.scale, c.router.bf16_logits, c.act), (Scoring::Sigmoid, 2.5, false, Act::SwiGlu { limit: Some(10.0) }));
    }

    /// A choice bias on the logits (Kolibri-1's) as the core's layer takes it: the selection's MOE_LBIAS beside sigmoid scores in fp32. Beside softmax
    /// scores, groups or no bias it is refused by name.
    #[test]
    fn a_bias_on_the_logits_becomes_the_core_layers() {
        let mut m = qwen();
        m.router = Router { score: RouterScore::Sigmoid, bias: true, renorm: false, top_k: 6, bias_on_logits: true, ..m.router };
        (m.shared_gate, m.experts) = (false, 384);
        let c = super::cfg(&m, 2560, 512).unwrap();
        assert_eq!((c.router.scoring, c.router.bias_on_logits, c.router.bf16_logits, c.router.flags()), (Scoring::Sigmoid, true, false, 64 | 1));
        c.check().unwrap();
        for bad in [
            Router { score: RouterScore::Softmax, ..m.router.clone() },
            Router { groups: Some((8, 4)), ..m.router.clone() },
            Router { bias: false, ..m.router.clone() },
        ] {
            let e = super::cfg(&Moe { router: bad, ..m.clone() }, 2560, 512).unwrap_err();
            assert!(e.msg.contains(kinds::Router::BIAS_ON_LOGITS_NOT_RUN) || e.msg.contains("choice bias"), "{}", e.msg);
        }
    }

    /// Cohere2 MoE's two options as the core's layer takes them: a softmax over the chosen logits alone (the selection's MOE_CHOSEN with its division by
    /// the chosen ones' sum, the logits bf16 as a softmax router's), and a shared expert averaged with the routed sum (the routed weights halved by the
    /// router's scale, the shared expert's output by its factor as it is added: `moe::Shared::scale`). Averaged with no shared expert, or the chosen
    /// softmax with a choice bias, is refused.
    #[test]
    fn a_softmax_over_the_chosen_and_an_averaged_shared_expert() {
        let mut m = qwen();
        (m.router.score, m.router.renorm, m.shared_gate, m.shared_average) = (RouterScore::SoftmaxChosen, false, false, true);
        let c = super::cfg(&m, 8192, 2048).unwrap();
        assert_eq!((c.router.scoring, c.router.renorm, c.router.scale, c.router.bf16_logits), (Scoring::SoftmaxChosen, false, 0.5, true));
        assert_eq!(c.router.flags(), 32 | 2 | 4);
        assert!(super::cfg(&kinds::Moe { shared: None, ..m.clone() }, 8192, 2048).is_err());
        assert!(super::cfg(&kinds::Moe { router: Router { bias: true, ..m.router.clone() }, ..m }, 8192, 2048).is_err());
    }

    /// Ling's experts as the core's layer takes them: the choice within the best groups is the selection's own (`moe::Router::groups`), a SwiGLU limit on the
    /// activated gate its own activation, and a shared MLP whose limit is another than its experts', or none, holds its own (`cfg_shared`). `cfg` alone, which
    /// the blocks that hold no shared activation of their own ask, refuses that shared MLP by name.
    #[test]
    fn grouped_choices_and_two_limits_become_the_core_layers() {
        let mut m = qwen();
        m.router = Router { score: RouterScore::Sigmoid, bias: true, scale: 2.5, top_k: 8, groups: Some((8, 4)), ..m.router };
        m.shared_gate = false;
        let (c, own) = super::cfg_shared(&m, 2560, 768).unwrap();
        assert_eq!((c.router.groups, c.router.flags() >> 8, c.act, own), (Some((8, 4)), 8 | (4 << 8), Act::SwiGlu { limit: None }, None));
        c.check().unwrap();
        // (the groups not kept at a rank of 0, A.X-K2's: the selection's MOE_GZERO beside the groups; refused with none)
        let zero = Moe { router: Router { groups_zero: true, ..m.router.clone() }, ..m.clone() };
        let (cz, _) = super::cfg_shared(&zero, 2560, 768).unwrap();
        assert_eq!((cz.router.groups_zero, cz.router.flags() & 128, cz.router.flags() >> 8), (true, 128, 8 | (4 << 8)));
        cz.check().unwrap();
        assert!(super::cfg_shared(&Moe { router: Router { groups: None, ..zero.router.clone() }, ..zero }, 2560, 768).is_err());
        let limit = |x: f32| Some(kinds::Clamp::Activated(x));
        // (the experts' limit and the shared MLP's: 4 and 7 on the release's last layers; a layer whose experts alone have one; one whose shared MLP alone)
        (m.expert.clamp, m.shared.as_mut().unwrap().clamp) = (limit(4.0), limit(7.0));
        let (c, own) = super::cfg_shared(&m, 2560, 768).unwrap();
        assert_eq!((c.act, own, c.fused()), (Act::SwiGluAfter { limit: 4.0 }, Some(Act::SwiGluAfter { limit: 7.0 }), 0));
        c.check().unwrap();
        assert!(super::cfg(&m, 2560, 768).unwrap_err().msg.contains("is the resident block's"));
        m.shared.as_mut().unwrap().clamp = None;
        assert_eq!(super::cfg_shared(&m, 2560, 768).unwrap().1, Some(Act::SwiGlu { limit: None }));
        (m.expert.clamp, m.shared.as_mut().unwrap().clamp) = (None, limit(5.0));
        let (c, own) = super::cfg_shared(&m, 2560, 768).unwrap();
        assert_eq!((c.act, c.fused(), own), (Act::SwiGlu { limit: None }, 1, Some(Act::SwiGluAfter { limit: 5.0 })));
        // (one limit for both: the layer's activation, no shared one of its own)
        (m.expert.clamp, m.shared.as_mut().unwrap().clamp) = (limit(4.0), limit(4.0));
        assert_eq!(super::cfg(&m, 2560, 768).unwrap().act, Act::SwiGluAfter { limit: 4.0 });
        // (a shared MLP of another activation is still not the kernels')
        m.shared.as_mut().unwrap().act = kinds::Act::GeluTanh;
        assert!(super::cfg_shared(&m, 2560, 768).unwrap_err().msg.contains("one activation and no biases"));
    }

    /// Experts that work in a latent and whose outputs are normed: the experts' width is the latent's, the router's the model's; each pair's activation is a
    /// kernel's of its own (an infinite clamp: never the first product's, so a stack's rows can be sliced across GPUs), and the router's logit scale is
    /// theirs, the operation's to apply. A latent whose outputs are not normed keeps the first product's activation.
    #[test]
    fn experts_in_a_latent_with_normed_outputs() {
        use crate::runtime::kinds::{Latent, Norm, NormWeight};
        let mut m = qwen();
        m.router = Router { score: RouterScore::Sigmoid, logit_scale: 0.5, bias: true, top_k: 4, scale: 1.0, ..m.router };
        (m.experts, m.shared, m.shared_gate) = (16, None, false);
        let normed = Norm { weight: NormWeight::InputPlusOne, ..Norm::rms(1e-8) };
        m.latent = Some(Latent { dim: 512, norm_in: Some(Norm::rms_plus_one(1e-5)), expert_norm: Some(normed), norm_out: None });
        let c = super::cfg(&m, 1024, 512).unwrap();
        assert_eq!((c.experts, c.router_hidden, c.hidden, c.inter, c.fused()), (16, 1024, 512, 512, 0));
        assert_eq!((c.router.scoring, c.router.bf16_logits, c.act), (Scoring::Sigmoid, false, Act::SwiGlu { limit: Some(f32::INFINITY) }));
        c.check().unwrap();
        let op = super::latent_normed(3, 7, 1e-8, 0.5);
        assert_eq!((op.block, op.x, op.y, op.logit_scale, op.expert_norm), (3, super::Slot::Xc, super::Slot::M, 0.5, Some((7, 1e-8))));
        // (a plain weight on the outputs' norm, or a shared expert beside them, is not the kernels')
        let mut plain = m.clone();
        plain.latent.as_mut().unwrap().expert_norm = Some(Norm::rms(1e-8));
        assert!(super::cfg(&plain, 1024, 512).unwrap_err().msg.contains("input-scaled"));
        let mut unnormed = m.clone();
        unnormed.latent.as_mut().unwrap().expert_norm = None;
        unnormed.router.logit_scale = 1.0;
        let c = super::cfg(&unnormed, 1024, 512).unwrap();
        assert_eq!((c.router_hidden, c.hidden, c.fused(), c.act), (1024, 512, 1, Act::SwiGlu { limit: None }));
    }

    /// The latent block takes a kind whose experts work in a latent with a norm of their sum of two roundings (Kimi-K3's), with shared experts or without them;
    /// what it does not run is refused in words: no latent, another norm of the sum or none, a norm of the latent's input or of each expert's output, a gated
    /// shared expert.
    #[test]
    fn the_latent_blocks_kind() {
        use crate::runtime::kinds::{Latent, Norm, NormKind, Rounding};
        let twice = Norm { rounding: Rounding::Twice, ..Norm::rms(1e-5) };
        let mut m = qwen();
        m.router = Router { score: RouterScore::Sigmoid, bias: true, top_k: 4, ..m.router };
        (m.shared_gate, m.latent) = (false, Some(Latent { dim: 128, norm_in: None, expert_norm: None, norm_out: Some(twice) }));
        assert_eq!(super::latent_of(&m).map(|(l, e)| (l.dim, e)).unwrap(), (128, 1e-5));
        let unshared = Moe { shared: None, ..m.clone() };
        assert!(super::latent_of(&unshared).is_ok());
        let refused = |edit: &dyn Fn(&mut Moe), word: &str| {
            let mut x = m.clone();
            edit(&mut x);
            let e = super::latent_of(&x).unwrap_err().msg;
            assert!(e.contains(word), "{e}");
        };
        refused(&|x| x.latent = None, "no latent");
        refused(&|x| x.latent.as_mut().unwrap().norm_out = None, "two roundings");
        refused(&|x| x.latent.as_mut().unwrap().norm_out = Some(Norm::rms(1e-5)), "two roundings");
        refused(&|x| x.latent.as_mut().unwrap().norm_out = Some(Norm { kind: NormKind::Layer, ..twice }), "two roundings");
        refused(&|x| x.latent.as_mut().unwrap().norm_in = Some(Norm::rms_plus_one(1e-5)), "alone");
        refused(&|x| x.latent.as_mut().unwrap().expert_norm = Some(Norm::rms(1e-5)), "alone");
        refused(&|x| x.shared_gate = true, "no gate");
    }

    /// What the resident block does not run is refused in words.
    #[test]
    fn what_the_block_does_not_run_is_refused() {
        let refused = |edit: &dyn Fn(&mut Moe), word: &str| {
            let mut m = qwen();
            edit(&mut m);
            let e = super::cfg(&m, 1024, 256).unwrap_err().msg;
            assert!(e.contains(word), "{e}");
        };
        refused(&|m| m.router.hash = true, "hash routing");
        // (groups the selection does not hold: more than a warp's lanes, groups of one expert, fewer experts kept than a token takes)
        refused(&|m| m.router.groups = Some((64, 4)), "up to 32 groups");
        refused(&|m| m.router.groups = Some((7, 4)), "groups of two experts or more");
        refused(&|m| (m.experts, m.router.groups) = (32, Some((32, 4))), "groups of two experts or more");
        refused(&|m| (m.experts, m.router.top_k, m.router.groups) = (32, 10, Some((8, 2))), "the kept ones holding a token's experts");
        refused(&|m| m.router.logit_scale = 2.0, "logit scale");
        // (a softmax's choice bias is added to its scores, LongCat-Flash's; beside the softmax over the chosen logits alone it is refused)
        refused(&|m| (m.router.score, m.router.bias) = (RouterScore::SoftmaxChosen, true), "choice bias");
        let biased = Moe { router: kinds::Router { bias: true, ..qwen().router }, ..qwen() };
        assert!(super::cfg(&biased, 1024, 256).is_ok_and(|c| c.router.scoring == crate::moe::Scoring::Softmax && c.router.bf16_logits));
        // (experts that are the identity: the router's fp32 logits of them all, its logits unrounded; not beside a latent of the experts' own)
        let zero = Moe { zero_experts: 4, ..biased.clone() };
        let c = super::cfg(&zero, 1024, 256).unwrap();
        assert_eq!((c.router.zero, c.router.scored(c.experts), c.router.bf16_logits), (4, 516, false));
        refused(&|m| (m.zero_experts, m.router.groups) = (4, Some((8, 4))), "identity");
        refused(&|m| m.expert.bias = true, "no biases");
        refused(
            &|m| {
                m.expert.act = kinds::Act::Gelu;
                m.shared = Some(m.expert);
            },
            "SwiGLU",
        );
        // (the gpt-oss SwiGLU with its limit on the activated gate: no kernel's; on the gate before it, the activation's own mode, the shared expert's too)
        refused(
            &|m| {
                m.expert.act = kinds::Act::SwigluOai { alpha: 1.702 };
                m.expert.clamp = Some(kinds::Clamp::Activated(7.0));
                m.shared = Some(m.expert);
            },
            kinds::Act::SWIGLU_OAI_NOT_RUN,
        );
        let mut oai = qwen();
        oai.expert.act = kinds::Act::SwigluOai { alpha: 1.702 };
        oai.expert.clamp = Some(kinds::Clamp::Gate(7.0));
        oai.shared = Some(oai.expert);
        let (c, own) = super::cfg_shared(&oai, 1024, 256).unwrap();
        assert_eq!((c.act, own, c.fused()), (Act::SwiGluOai { alpha: 1.702, limit: Some(7.0) }, None, 0));
        oai.expert.clamp = None;
        oai.shared = Some(oai.expert);
        assert_eq!(super::cfg(&oai, 1024, 256).unwrap().act, Act::SwiGluOai { alpha: 1.702, limit: None });
    }

    /// A model of one mixture-of-experts layer with a latent (8 experts of 3 a token, a latent of 64, a model width of 128), small enough to pack in a test and
    /// with every matrix in whole blocks of the block layouts.
    const SMALL: &str = r#"{"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "hidden_size": 128, "num_hidden_layers": 1, "hybrid_override_pattern": "E", "vocab_size": 64,
        "layer_norm_epsilon": 1e-5, "max_position_embeddings": 256, "mamba_num_heads": 64, "mamba_head_dim": 64, "n_groups": 1, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 128, "n_routed_experts": 8, "num_experts_per_tok": 3, "moe_intermediate_size": 128, "moe_shared_expert_intermediate_size": 64, "moe_latent_size": 64,
        "routed_scaling_factor": 5.0, "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "n_shared_experts": 1, "mlp_hidden_act": "relu2", "tie_word_embeddings": false, "eos_token_id": 2}"#;

    /// A block of relu squared experts in a latent of its own, read from the bf16 checkpoint as the packers make it at the three block levels (each expert's first
    /// matrix packed alone, joined: the stacked pack of the packer; each second matrix as the row layout of its transpose, joined; the latent's projections and the
    /// shared expert at the stage's layout of them, six-bit at wren); the same block saved as a glyd-v7 directory read to the same bytes; a directory saved with the
    /// second matrices in the block layout (a directory of before the row layouts) read in it, as the stacked pack of the packer; a directory of another level, and
    /// a level the experts are not held at, refused before anything is read.
    #[test]
    fn a_block_is_read_from_bf16_and_from_a_saved_directory_alike() {
        use crate::moe_rows::{DownHost, RowsJoined};
        use crate::nemotron::tests::checkpoint;
        use crate::nemotron::ConfigNemotronH;
        use crate::runtime::describe::Source;
        use crate::weights::{Layout, Packed};
        use glyd_gpu::pack::{pack_int4, pack_int5, pack_int6, pack_rows, transpose, Tiered, INT4_TAG, INT5_TAG, INT6_TAG};
        use glyd_gpu::safetensors::Checkpoint;
        use glyd_gpu::save::{self, Source as Src};
        let dir = std::env::temp_dir().join(format!("glyd-engine-experts-block-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let c = ConfigNemotronH::parse(SMALL, "small", None).unwrap();
        let src = dir.join("src");
        let w = checkpoint(&src, SMALL, &c);
        let ck = Checkpoint::open(&src).unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(SMALL).unwrap()).unwrap();
        let (ix, m, roles) = super::of_layers(&kinds, (0, 1), 1).next().unwrap();
        assert_eq!((ix, super::own_latent(m).map(|l| l.dim)), (super::Ix { layer: 0, moe: 0 }, Some(64)));
        let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
        let one = |r: &str| match find(r) {
            Some(Source::Tensor(n)) => n.clone(),
            x => panic!("{r}: {x:?}"),
        };
        let (up, down) =
            (super::Stacked::of(find("experts_up"), 8, "experts_up").unwrap(), super::Stacked::of(find("experts_down"), 8, "experts_down").unwrap());
        let p = "backbone.layers.0.mixer";
        let (e, lat, inter, hid, sh) = (8usize, 64usize, 128usize, 128usize, 64usize);
        let stacked = |name: &dyn Fn(usize) -> String| -> Vec<u16> { (0..e).flat_map(|i| w[&name(i)].clone()).collect() };
        let (up_w, down_w) = (stacked(&|i| format!("{p}.experts.{i}.up_proj.weight")), stacked(&|i| format!("{p}.experts.{i}.down_proj.weight")));
        let parts = |d: &DownHost| match d {
            DownHost::Block(j) => (j.tag, j.experts, j.rows, j.cols, j.data.clone(), j.scales.clone()),
            DownHost::Rows(j) => (j.tag, j.experts, j.rows, j.cols, j.data.clone(), j.scales.clone()),
        };
        let tag_of = |p: &Packed| match p.words {
            crate::ffi::Words::Tiered { tiers, .. } => tiers[0] >> 24,
            crate::ffi::Words::Twelve { .. } => 0,
        };
        type Pack = fn(&[u16], usize, usize) -> Option<Tiered>;
        for (level, pack, dense_pack, tags) in [
            (Layout::Int6, pack_int6 as Pack, pack_int6 as Pack, (INT6_TAG, INT6_TAG)),
            (Layout::Int5, pack_int5 as Pack, pack_int5 as Pack, (INT5_TAG, INT5_TAG)),
            (Layout::Int4, pack_int4 as Pack, pack_int6 as Pack, (INT4_TAG, INT6_TAG)),
        ] {
            let dense = crate::nemotron::dense_layout(level);
            let read = |ck: &Checkpoint| {
                let v7 = crate::weights::v7_manifest(&ck.dir).unwrap();
                let (ju, jd) = super::block_packs(&up, &down, ck, v7.as_ref(), e, level, m).unwrap();
                let mats: Vec<Packed> = ["latent_down", "latent_up", "shared_up", "shared_down"]
                    .iter()
                    .map(|r| super::pack_of(ck, v7.as_ref(), &[one(r)], dense).unwrap())
                    .collect();
                (ju, jd, mats)
            };
            let (ju, jd, mats) = read(&ck);
            // the experts: the stacked pack of the packer, the codes and the scales; the second matrices as the row layout of each one's transpose
            let bits = level.row_of().unwrap().row_bits().unwrap();
            let want_up = pack(&up_w, e * inter, lat).unwrap();
            let rows_packs: Vec<Tiered> =
                (0..e).map(|i| pack_rows(bits, &transpose(&down_w[i * lat * inter..(i + 1) * lat * inter], lat, inter), inter, lat).unwrap()).collect();
            let want_down = RowsJoined::of(&rows_packs.iter().collect::<Vec<_>>()).unwrap();
            assert_eq!((ju.tag, tag_of(&mats[0]), tag_of(&mats[2])), (tags.0, tags.1, tags.1), "{level:?}: the layouts");
            assert!(
                ju.data == want_up.data && ju.scales == want_up.blocks && (ju.experts, ju.rows, ju.cols) == (e, inter, lat),
                "{level:?}: the first matrices"
            );
            assert!(matches!(jd, DownHost::Rows(_)), "{level:?}: relu squared experts' second matrices are in the row layout");
            assert_eq!(parts(&jd), (want_down.tag, e, inter, lat, want_down.data.clone(), want_down.scales.clone()), "{level:?}: the second matrices");
            for (got, name, rows, cols) in [
                (&mats[0], "fc1_latent_proj", lat, hid),
                (&mats[1], "fc2_latent_proj", hid, lat),
                (&mats[2], "shared_experts.up_proj", sh, hid),
                (&mats[3], "shared_experts.down_proj", hid, sh),
            ] {
                let want = dense_pack(&w[&format!("{p}.{name}.weight")], rows, cols).unwrap();
                assert!(got.data == want.data && got.b1 == want.blocks && (got.rows, got.cols) == (rows, cols), "{level:?}: {name}");
            }
            // saved as a glyd-v7 directory, read back: the same bytes
            let out = dir.join(level.name());
            let plan = crate::pack::level_plan(&src, level, crate::runtime::config::ModelConfig::load(&src).ok().as_ref(), None).unwrap().unwrap();
            save::save_planned(&Src::find(src.to_str().unwrap()).unwrap(), &out, 2, 5 << 30, level, &plan).unwrap();
            let saved = Checkpoint::open(&out).unwrap();
            assert!(saved.get(&format!("{p}.experts.7.down_proj.glyd_data")).is_some() && saved.get(&format!("{p}.experts.7.down_proj.weight")).is_none());
            let (su, sd, smats) = read(&saved);
            assert!(su.data == ju.data && su.scales == ju.scales && parts(&sd) == parts(&jd), "{level:?}: the experts of the saved directory");
            for (a, b) in smats.iter().zip(&mats) {
                assert!(a.data == b.data && a.b1 == b.b1 && (a.rows, a.cols) == (b.rows, b.cols), "{level:?}: a matrix of the saved directory");
            }
            // a directory saved before the row layouts (the second matrices in the level's block layout): read in it, as the stacked pack of the packer
            let old_plan = plan.replace(&format!(", \"layout\": \"{}\"", level.row_of().unwrap().name()), "");
            assert!(plan.contains(&format!("\"layout\": \"{}\"", level.row_of().unwrap().name())) && old_plan != plan);
            let before = dir.join(format!("{}-before", level.name()));
            save::save_planned(&Src::find(src.to_str().unwrap()).unwrap(), &before, 2, 5 << 30, level, &old_plan).unwrap();
            let (bu, bd, _) = read(&Checkpoint::open(&before).unwrap());
            let want_down = pack(&down_w, e * lat, inter).unwrap();
            assert!(matches!(bd, DownHost::Block(_)), "{level:?}: the second matrices of a directory of before are in the block layout");
            assert_eq!(parts(&bd), (tags.0, e, lat, inter, want_down.data.clone(), want_down.blocks.clone()), "{level:?}: a directory of before");
            assert!(bu.data == ju.data, "{level:?}: and the first");
            // (a directory of another level is refused, before anything is read)
            let other = if level == Layout::Int6 { Layout::Int5 } else { Layout::Int6 };
            let said = super::held(m, roles, hid, &saved, other, None).err().unwrap().msg;
            assert!(said.contains("packed in"), "{said}");
        }
        let said = super::held(m, roles, hid, &ck, Layout::Int3, None).err().unwrap().msg;
        assert!(said.contains("penguin, kestrel, linnet and wren levels"), "{said}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A release stored quantized loads as its bf16 twin, on the host, up to the upload: MiMo's small model (the logits case's config, 512 wide) written
    /// twice, once every matrix bf16 and once as the family releases it, in blocks of 128. Each fused q-k-v matrix is FP8 with a grid of fp32 scales a
    /// shard (the whole-context layers' 2 shards of 1,088 rows: 2 x 9 rows of blocks, where one grid over the 2,176 rows would be 17; the sliding
    /// layers' 2 of 1,408: 2 x 11, the whole matrix's 22, a shard whole blocks), the other products FP8 with one grid, and every expert's matrix 4-bit
    /// codes two a byte under `X.weight` with a byte's scale a run of 32 under `X.weight_scale`. Through the loader's own readers with the stored
    /// formats the dense lowering carries (`ModelDesc::stored`, `Held::stored`): every matrix's words (`weights::item_words_as`) and its pack at each
    /// level (`weights::pack_item_as`), every expert's words, the experts' one lossless pack at penguin and their joined packs at kestrel, linnet and
    /// wren (`block_packs`) are those of the bf16 twin, to the byte. Read by the checkpoint's names alone, the fused matrix and the experts are refused
    /// or are other shapes. A save of the release is refused by name (the packer's reader takes neither form).
    #[test]
    fn a_release_stored_quantized_loads_as_its_bf16_twin() {
        use super::Stacked;
        use crate::moe_rows::DownHost;
        use crate::runtime::describe_tests::{fp8_shard_grids, mxfp4_runs, twins};
        use crate::weights::{item_words, item_words_as, pack_item_as, pack_item_map, Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/mimo_tiny_manifest.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg["quantization_config"] = serde_json::json!({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "store_dtype": "mxfp4",
            "mxfp4_block_size": 32, "activation_scheme": "dynamic", "ignored_layers": ["model.layers.0.self_attn.o_proj"]});
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let st = kinds.stored();
        let (plain, released) = twins("mimo-load", &cfg, &kinds, &|n, s, shape, next| {
            if n.contains(".experts.") {
                return Some(mxfp4_runs(n, s, shape, next));
            }
            Some(fp8_shard_grids(n, s, shape, 128, st.shards.get(n).copied().unwrap_or(1), next))
        });
        let (cp, cr) = (Checkpoint::open(&plain).unwrap(), Checkpoint::open(&released).unwrap());
        let d = super::super::lower::dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        // the dense matrices, as `load_part` reads each: held as saved or packed at the level
        let fused = |l: usize| format!("model.layers.{l}.self_attn.qkv_proj.weight");
        let grid = |n: &str| cr.get(&format!("{n}_scale_inv")).unwrap().1.shape.clone();
        assert_eq!((grid(&fused(0)), grid(&fused(1)), st.shards.get(&fused(0)), st.shards.get(&fused(1))), (vec![18, 4], vec![22, 4], Some(&2), Some(&2)));
        assert!(st.restarts(&cr, &fused(0)) && !st.restarts(&cr, &fused(1)) && !st.restarts(&cp, &fused(0)));
        assert!(crate::f8::released_shape(&cr, &[fused(0)]).is_none() && crate::f8::released_shape(&cr, &[fused(1)]).is_some());
        let rows_of = |n: &str| cr.get(n).map(|(_, t)| t.shape[0] as usize);
        let (mut quantized, mut packed) = (0, 0);
        for (k, it) in d.mats.iter().enumerate() {
            let name = it.members.join(" + ");
            let held = it.members.iter().filter(|m| st.quantized(&cr, m)).count();
            assert!(held == 0 || held == it.members.len(), "{name}");
            quantized += (held > 0) as usize;
            let want = item_words(&cp, it).unwrap();
            assert!(item_words_as(&cr, it, &d.stored).unwrap_or_else(|e| panic!("{name}: {}", e.msg)) == want, "{name}: the words");
            assert!(held == 0 || item_words_as(&cp, it, &d.stored).unwrap() == want, "{name}: a bf16 twin is read as it is");
            if super::super::held_as_saved(&d, k, &rows_of) {
                continue;
            }
            packed += 1;
            for level in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
                let (got, want) = (pack_item_as(&cr, it, level, &d.stored).unwrap(), pack_item_map(&cp, it, level, &|_| {}).unwrap());
                assert!(same(&got, &want), "{name} at {}", level.name());
            }
        }
        // (every matrix but the embedding, the head and the first layer's `o`: four fused ones, three more `o`, the first layer's two MLP products)
        assert_eq!((d.mats.len(), quantized, packed), (12, 9, 12));
        // (by the checkpoint's names alone the fused matrix of scales a shard is refused: its grid is not the whole matrix's)
        let k = d.mats.iter().position(|it| it.members == [fused(0)]).unwrap();
        assert!(item_words(&cr, &d.mats[k]).unwrap_err().msg.contains("block scales"));
        // the experts, as `held` reads them with the stage's stored formats
        let (mut blocks, mut experts) = (0, 0);
        for (_, m, roles) in super::of_layers(&kinds, (0, 4), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_gate_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            let (pu, pd) = (Stacked::of(find("experts_gate_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            for (r, p, shape) in [(&up, &pu, (512, 512)), (&down, &pd, (512, 256))] {
                let (rows, cols) = r.dims(&cr, None, e).unwrap();
                assert_eq!(((rows, cols), p.dims(&cp, None, e).unwrap()), (shape, shape));
                for x in 0..e {
                    assert!(r.expert(&cr, x, rows, cols).unwrap() == p.expert(&cp, x, rows, cols).unwrap(), "{}", r.name_of(x));
                    experts += 1;
                }
                // (penguin: the stack's one lossless pack)
                assert!(same(&r.lossless(&cr, e, Layout::Tiered).unwrap(), &p.lossless(&cp, e, Layout::Tiered).unwrap()), "{}: penguin", r.name());
                // (by the checkpoint's names alone: the codes' bytes are not a matrix of these columns)
                assert_ne!(p.dims(&cr, None, e).unwrap(), shape);
            }
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let (ju, jd) = super::block_packs(&up, &down, &cr, None, e, level, m).unwrap();
                let (wu, wd) = super::block_packs(&pu, &pd, &cp, None, e, level, m).unwrap();
                assert!(ju.data == wu.data && ju.scales == wu.scales && (ju.tag, ju.experts, ju.rows, ju.cols) == (wu.tag, e, 512, 512), "{level:?}: up");
                let (DownHost::Block(a), DownHost::Block(b)) = (&jd, &wd) else { panic!("{level:?}: SwiGLU experts' second matrices are in the block layout") };
                assert!(a.data == b.data && a.scales == b.scales && (a.tag, a.experts, a.rows, a.cols) == (b.tag, e, 512, 256), "{level:?}: down");
            }
            blocks += 1;
        }
        assert_eq!((blocks, experts), (3, 3 * 2 * 8));
        // a save of the release: refused by name before anything is written
        let config = crate::runtime::config::ModelConfig::load(&released).unwrap();
        let said = crate::pack::level_plan(&released, Layout::Int5, Some(&config), None).unwrap_err().msg;
        assert!(said.contains("a stored form the packer does not save from yet") && said.contains("is stored"), "{said}");
        assert!(crate::pack::level_plan(&plain, Layout::Int5, Some(&config), None).unwrap().is_some());
        for dir in [plain, released] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// The tensors `names` of the checkpoint in `dir` rewritten as fp32, each the same values (a bf16 one widened exactly), the others as they are: the
    /// routers and choice biases a release stores in fp32.
    #[cfg(feature = "dev")]
    fn as_fp32(dir: &std::path::Path, names: &std::collections::BTreeSet<String>) {
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).unwrap();
        let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        for n in ck.names() {
            let (_, t) = ck.get(n).unwrap();
            let (dtype, shape, bytes) = (t.dtype.clone(), t.shape.clone(), ck.read(n).unwrap());
            let dt: &str = match dtype.as_str() {
                "BF16" if names.contains(n) => {
                    tensors.push((n.to_string(), "F32", shape, super::bias_f32("BF16", &bytes).unwrap()));
                    continue;
                }
                "BF16" => "BF16",
                "F32" => "F32",
                "U8" => "U8",
                "F8_E4M3" => "F8_E4M3",
                other => panic!("{n}: {other}"),
            };
            tensors.push((n.to_string(), dt, shape, bytes));
        }
        drop(ck);
        let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &refs).unwrap();
    }

    /// MiniMax M3 as released loads as its bf16 twin, on the host, up to the upload: the logits case's small model (256 wide, 8 experts of 128 in each
    /// of its three sparse layers, a shared expert) written twice, once every matrix bf16 and once as the family releases it: every product (the
    /// attention's, the indexer's, the dense MLP's and the shared expert's) FP8 with a byte's power-of-two scale a run of 32 under `X.weight_scale_inv`,
    /// every routed expert's matrix NVFP4 (its codes `X.weight_packed`, an E4M3 scale a run of 16 `X.weight_scale`, their own scale
    /// `X.weight_global_scale`), the routers and choice biases fp32. Through the loader's own readers with the stored formats the dense lowering carries
    /// (`ModelDesc::stored`, `Held::stored`): every matrix's words and its pack at each level, every expert's words, the experts' one lossless pack at
    /// penguin and their joined packs at kestrel, linnet and wren are the bf16 twin's, to the byte, and each fp32 router's bf16 (`router_bf16`) is the
    /// twin's router. No product is held as the library's FP8 (its scales are not fp32 blocks). A save of the release is refused by name.
    #[cfg(feature = "dev")]
    #[test]
    fn a_minimax_release_loads_as_its_bf16_twin() {
        use super::Stacked;
        use crate::moe_rows::DownHost;
        use crate::runtime::describe::Source;
        use crate::runtime::describe_tests::{fp8_runs, nvfp4_runs, twins};
        use crate::weights::{item_words, item_words_as, pack_item_as, pack_item_map, Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/minimax_tiny_manifest.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg["quantization_config"] = crate::logits::minimax_quant(&cfg);
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let st = kinds.stored();
        let (plain, released) = twins("minimax-load", &cfg, &kinds, &|n, s, shape, next| match n.strip_suffix(".weight_packed") {
            Some(_) => Some(nvfp4_runs(n, s, &kinds.scales[s], shape, next)),
            None => Some(fp8_runs(n, s, shape, next)),
        });
        let routers: std::collections::BTreeSet<String> = super::of_layers(&kinds, (0, 4), 2)
            .flat_map(|(_, _, roles)| roles.iter().filter(|(r, _)| r == "router" || r == "choice_bias").flat_map(|(_, s)| s.names()).collect::<Vec<_>>())
            .collect();
        assert_eq!(routers.len(), 2 * 3);
        as_fp32(&released, &routers);
        let (cp, cr) = (Checkpoint::open(&plain).unwrap(), Checkpoint::open(&released).unwrap());
        let d = super::super::lower::dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        // the dense matrices, as `load_part` reads each: held as saved or packed at the level, none as the library's FP8
        let rows_of = |n: &str| cr.get(n).map(|(_, t)| t.shape[0] as usize);
        let (mut quantized, mut packed) = (0, 0);
        for (k, it) in d.mats.iter().enumerate() {
            let name = it.members.join(" + ");
            let held = it.members.iter().filter(|m| st.quantized(&cr, m)).count();
            assert!(held == 0 || held == it.members.len(), "{name}");
            assert!(crate::f8::released_shape(&cr, &it.members).is_none(), "{name}: the library's FP8 takes fp32 blocks of 128");
            quantized += (held > 0) as usize;
            let want = item_words(&cp, it).unwrap();
            assert!(item_words_as(&cr, it, &d.stored).unwrap_or_else(|e| panic!("{name}: {}", e.msg)) == want, "{name}: the words");
            if super::super::held_as_saved(&d, k, &rows_of) {
                continue;
            }
            packed += 1;
            for level in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
                let (got, want) = (pack_item_as(&cr, it, level, &d.stored).unwrap(), pack_item_map(&cp, it, level, &|_| {}).unwrap());
                assert!(same(&got, &want), "{name} at {}", level.name());
            }
        }
        // (four layers' q-k-v and o, three sparse layers' index q and k, the first layer's two MLP products: all FP8 but the embedding and the head)
        assert_eq!((d.mats.len(), quantized, packed), (15, 13, 15));
        // the experts and routers, as `held` reads them with the stage's stored formats
        let (mut blocks, mut experts) = (0, 0);
        for (_, m, roles) in super::of_layers(&kinds, (0, 4), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_gate_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            let (pu, pd) = (Stacked::of(find("experts_gate_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            for (r, p, shape) in [(&up, &pu, (256, 256)), (&down, &pd, (256, 128))] {
                let (rows, cols) = r.dims(&cr, None, e).unwrap();
                assert_eq!(((rows, cols), p.dims(&cp, None, e).unwrap()), (shape, shape));
                for x in 0..e {
                    assert!(r.expert(&cr, x, rows, cols).unwrap() == p.expert(&cp, x, rows, cols).unwrap(), "{}", r.name_of(x));
                    experts += 1;
                }
                assert!(same(&r.lossless(&cr, e, Layout::Tiered).unwrap(), &p.lossless(&cp, e, Layout::Tiered).unwrap()), "{}: penguin", r.name());
                assert_ne!(p.dims(&cr, None, e).unwrap(), shape, "by the checkpoint's names alone, the codes' bytes");
            }
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let (ju, jd) = super::block_packs(&up, &down, &cr, None, e, level, m).unwrap();
                let (wu, wd) = super::block_packs(&pu, &pd, &cp, None, e, level, m).unwrap();
                assert!(ju.data == wu.data && ju.scales == wu.scales && (ju.tag, ju.experts, ju.rows, ju.cols) == (wu.tag, e, 256, 256), "{level:?}: up");
                let (DownHost::Block(a), DownHost::Block(b)) = (&jd, &wd) else { panic!("{level:?}: SwiGLU experts' second matrices are in the block layout") };
                assert!(a.data == b.data && a.scales == b.scales && (a.tag, a.experts, a.rows, a.cols) == (b.tag, e, 256, 128), "{level:?}: down");
            }
            // (the shared expert's three products, FP8 as the others, at each level)
            for r in ["shared_gate", "shared_up", "shared_down"] {
                let Some(Source::Tensor(n)) = find(r) else { panic!("{r}") };
                assert!(st.quantized(&cr, n), "{n}");
                for level in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
                    assert!(
                        same(
                            &super::pack_as(&cr, None, std::slice::from_ref(n), level, &st).unwrap(),
                            &super::pack_of(&cp, None, std::slice::from_ref(n), level).unwrap()
                        ),
                        "{n}"
                    );
                }
            }
            // (the router, stored fp32: its bf16 is the twin's)
            let Some(Source::Tensor(n)) = find("router") else { panic!("a router") };
            let ((_, tr), (_, tp)) = (cr.get(n).unwrap(), cp.get(n).unwrap());
            assert_eq!((tr.dtype.as_str(), tp.dtype.as_str()), ("F32", "BF16"));
            assert!(super::router_bf16("F32", &cr.read(n).unwrap()).unwrap() == cp.read(n).unwrap(), "{n}");
            blocks += 1;
        }
        assert_eq!((blocks, experts), (3, 3 * 2 * 8));
        assert!(super::router_bf16("F16", &[0, 0]).unwrap_err().msg.contains("BF16 or F32"));
        // a save of the release: refused by name before anything is written
        let config = crate::runtime::config::ModelConfig::load(&released).unwrap();
        let said = crate::pack::level_plan(&released, Layout::Int5, Some(&config), None).unwrap_err().msg;
        assert!(said.contains("a stored form the packer does not save from yet") && said.contains("is stored"), "{said}");
        drop((cp, cr));
        for dir in [plain, released] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// A stack of experts as `twins` stores one released in MXFP8: FP8 (E4M3) [experts, rows, cols] with a byte's power-of-two scale a run of 32 of each
    /// row (U8 [experts, rows, cols / 32]: `fp8_runs` of the stack seen as [experts rows, cols]), and the values it decodes to.
    #[cfg(feature = "dev")]
    fn fp8_stack(n: &str, s: &str, shape: &[usize], next: &mut dyn FnMut() -> u64) -> Option<(Vec<crate::runtime::describe_tests::Written>, Vec<f32>)> {
        let [e, rows, cols] = shape[..] else { panic!("{n}: {shape:?}, not a stack") };
        let (mut t, v) = crate::runtime::describe_tests::fp8_runs(n, s, &[e * rows, cols], next);
        t[0].2 = vec![e as u64, rows as u64, cols as u64];
        t[1].2 = vec![e as u64, rows as u64, cols.div_ceil(32) as u64];
        Some((t, v))
    }

    /// Ergo's MXFP8 release loads as its bf16 twin, on the host, up to the upload: the logits case's small model (256 wide, 8 experts of 128 in three of
    /// its four layers) written twice, once every matrix bf16 and once as the MXFP8 release stores it: each layer's routed experts stacked [experts, out,
    /// in] in FP8 (E4M3) with a byte's power-of-two scale a run of 32 of a row (`X_scale`), every other matrix bf16. With the stored formats its lowering
    /// carries (`Held::stored`): every expert's words, the experts' one lossless pack at penguin and their joined packs at kestrel, linnet and wren (the
    /// second matrices in the block layout, each expert's output normed by its own weight) are the bf16 twin's, to the byte; by the checkpoint's names
    /// alone the FP8 stacks are no bf16 matrices. And its saves at the lossy levels, the packer reading each expert's rows by their scales, load as the
    /// twin does at those levels.
    #[cfg(feature = "dev")]
    #[test]
    fn an_ergo_mxfp8_release_loads_as_its_bf16_twin() {
        use super::Stacked;
        use crate::moe_rows::DownHost;
        use crate::runtime::describe_tests::twins;
        use crate::weights::{Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/ergo_tiny_manifest.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg["quantization_config"] = serde_json::json!({"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32]});
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let st = kinds.stored();
        assert_eq!(st.scales.len(), 2 * 3, "each sparse layer's two stacks");
        let (plain, released) = twins("ergo-mxfp8", &cfg, &kinds, &fp8_stack);
        let (cp, cr) = (Checkpoint::open(&plain).unwrap(), Checkpoint::open(&released).unwrap());
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        let mut experts = 0;
        for (_, m, roles) in super::of_layers(&kinds, (0, 4), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            let (pu, pd) = (Stacked::of(find("experts_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            for (r, p, shape) in [(&up, &pu, (128, 256)), (&down, &pd, (256, 128))] {
                assert!(
                    super::stack_scales(&cr, &st, &r.name()).unwrap().is_some_and(|(_, runs, cols, fp4)| (runs, cols, fp4) == (shape.1 / 32, shape.1, false)),
                    "{}",
                    r.name()
                );
                let (rows, cols) = r.dims(&cr, None, e).unwrap();
                assert_eq!(((rows, cols), p.dims(&cp, None, e).unwrap()), (shape, shape));
                for x in 0..e {
                    assert!(r.expert(&cr, x, rows, cols).unwrap() == p.expert(&cp, x, rows, cols).unwrap(), "{}", r.name_of(x));
                    experts += 1;
                }
                assert!(same(&r.lossless(&cr, e, Layout::Tiered).unwrap(), &p.lossless(&cp, e, Layout::Tiered).unwrap()), "{}: penguin", r.name());
                assert!(p.dims(&cr, None, e).is_err(), "{}: by the checkpoint's names alone, FP8 bytes", r.name());
            }
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let ((ju, jd), (wu, wd)) =
                    (super::block_packs(&up, &down, &cr, None, e, level, m).unwrap(), super::block_packs(&pu, &pd, &cp, None, e, level, m).unwrap());
                assert!(ju.data == wu.data && ju.scales == wu.scales && (ju.tag, ju.experts, ju.rows, ju.cols) == (wu.tag, e, 128, 256), "{level:?}: up");
                let (DownHost::Block(a), DownHost::Block(b)) = (&jd, &wd) else { panic!("{level:?}: normed experts' second matrices are in the block layout") };
                assert!(a.data == b.data && a.scales == b.scales && (a.tag, a.experts, a.rows, a.cols) == (b.tag, e, 256, 128), "{level:?}: down");
            }
        }
        assert_eq!(experts, 3 * 2 * 8);
        // (its saves at the lossy levels: the packer reads each expert's FP8 rows by their scales, `pack::read_from`; each save's experts as the loader
        // reads them the twin's at the level)
        let (dp, _) = crate::runtime::describe::describe_dir(&plain).unwrap();
        for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let out = released.with_extension(level.name());
            let config = crate::runtime::config::ModelConfig::load(&released).unwrap();
            let text = crate::pack::level_plan(&released, level, Some(&config), None).unwrap().unwrap();
            assert!(text.contains("\"scales\": \"layers.1.feed_forward.up_proj_scale\""), "{text}");
            crate::pack::run_with(released.to_str().unwrap(), &out, 2, level, true).unwrap_or_else(|e| panic!("{level:?}: {}", e.msg));
            let (ds, _) = crate::runtime::describe::describe_dir(&out).unwrap();
            let cs = Checkpoint::open(&out).unwrap();
            for (b, blk) in dp.desc.blocks.iter().enumerate() {
                let crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) = &blk.body else { continue };
                let (x, y) = (
                    super::host_mats(m, &dp.blocks[b], &cp, (level, level), &dp.stored()).unwrap(),
                    super::host_mats(m, &ds.blocks[b], &cs, (level, level), &ds.stored()).unwrap(),
                );
                assert!(x == y, "{level:?}: block {b}");
            }
            drop(cs);
            std::fs::remove_dir_all(&out).unwrap();
        }
        drop((cp, cr));
        for dir in [plain, released] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// A stack of experts as `twins` stores one released in MXFP4: 4-bit codes two a byte, U8 [experts, rows, cols / 2] (a row's even column in its
    /// byte's low four bits), with a byte's power-of-two scale a run of 32 values of each row (U8 [experts, rows, cols / 32]: `mxfp4_runs` of the stack
    /// seen as [experts rows, cols]), and the values it decodes to.
    #[cfg(feature = "dev")]
    fn fp4_stack(n: &str, s: &str, shape: &[usize], next: &mut dyn FnMut() -> u64) -> Option<(Vec<crate::runtime::describe_tests::Written>, Vec<f32>)> {
        let [e, rows, cols] = shape[..] else { panic!("{n}: {shape:?}, not a stack") };
        let (mut t, v) = crate::runtime::describe_tests::mxfp4_runs(n, s, &[e * rows, cols], next);
        t[0].2 = vec![e as u64, rows as u64, cols as u64 / 2];
        t[1].2 = vec![e as u64, rows as u64, cols as u64 / 32];
        Some((t, v))
    }

    /// Ergo's MXFP4 release loads as its bf16 twin, on the host, up to the upload: the logits case's small model (256 wide, 8 experts of 128 in three of
    /// its four layers) written twice, once every matrix bf16 and once as the MXFP4 release stores it: each layer's routed experts stacked [experts, out,
    /// in / 2] in 4-bit codes (E2M1) two a byte with a byte's power-of-two scale a run of 32 values of a row (`X_scale`), every other matrix bf16. With
    /// the stored formats its lowering carries (`Held::stored`): every expert's words, the experts' one lossless pack at penguin and their joined packs
    /// at kestrel, linnet and wren (the second matrices in the block layout, each expert's output normed by its own weight) are the bf16 twin's, to the
    /// byte; by the checkpoint's names alone the stacks of codes are no bf16 matrices. And its saves at the lossy levels, the packer reading each
    /// expert's codes by their scales, load as the twin does at those levels; its penguin is the release read as stored, as the bf16 release's is.
    #[cfg(feature = "dev")]
    #[test]
    fn an_ergo_mxfp4_release_loads_as_its_bf16_twin() {
        use super::Stacked;
        use crate::moe_rows::DownHost;
        use crate::runtime::describe_tests::twins;
        use crate::weights::{Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/ergo_tiny_manifest.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg["quantization_config"] = serde_json::json!({"quant_method": "mxfp4"});
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let st = kinds.stored();
        assert_eq!(st.scales.len(), 2 * 3, "each sparse layer's two stacks");
        let (plain, released) = twins("ergo-mxfp4", &cfg, &kinds, &fp4_stack);
        let (cp, cr) = (Checkpoint::open(&plain).unwrap(), Checkpoint::open(&released).unwrap());
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        let mut experts = 0;
        for (_, m, roles) in super::of_layers(&kinds, (0, 4), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            let (pu, pd) = (Stacked::of(find("experts_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            for (r, p, shape) in [(&up, &pu, (128, 256)), (&down, &pd, (256, 128))] {
                assert!(
                    super::stack_scales(&cr, &st, &r.name()).unwrap().is_some_and(|(_, runs, cols, fp4)| (runs, cols, fp4) == (shape.1 / 32, shape.1, true)),
                    "{}",
                    r.name()
                );
                let (rows, cols) = r.dims(&cr, None, e).unwrap();
                assert_eq!(((rows, cols), p.dims(&cp, None, e).unwrap()), (shape, shape));
                for x in 0..e {
                    assert!(r.expert(&cr, x, rows, cols).unwrap() == p.expert(&cp, x, rows, cols).unwrap(), "{}", r.name_of(x));
                    experts += 1;
                }
                assert!(same(&r.lossless(&cr, e, Layout::Tiered).unwrap(), &p.lossless(&cp, e, Layout::Tiered).unwrap()), "{}: penguin", r.name());
                assert!(p.dims(&cr, None, e).is_err(), "{}: by the checkpoint's names alone, the codes' bytes", r.name());
            }
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let ((ju, jd), (wu, wd)) =
                    (super::block_packs(&up, &down, &cr, None, e, level, m).unwrap(), super::block_packs(&pu, &pd, &cp, None, e, level, m).unwrap());
                assert!(ju.data == wu.data && ju.scales == wu.scales && (ju.tag, ju.experts, ju.rows, ju.cols) == (wu.tag, e, 128, 256), "{level:?}: up");
                let (DownHost::Block(a), DownHost::Block(b)) = (&jd, &wd) else { panic!("{level:?}: normed experts' second matrices are in the block layout") };
                assert!(a.data == b.data && a.scales == b.scales && (a.tag, a.experts, a.rows, a.cols) == (b.tag, e, 256, 128), "{level:?}: down");
            }
        }
        assert_eq!(experts, 3 * 2 * 8);
        // (the stacks as stored: the codes' bytes half the matrices' columns, a scale a run of 32 values)
        let ((_, up), (_, sc)) = (cr.get("layers.1.feed_forward.up_proj").unwrap(), cr.get("layers.1.feed_forward.up_proj_scale").unwrap());
        assert_eq!((up.dtype.as_str(), &up.shape[..], sc.dtype.as_str(), &sc.shape[..]), ("U8", &[8, 128, 128][..], "U8", &[8, 128, 8][..]));
        // (its penguin through `run`: no lossless save of stacked experts, the release read as stored)
        let config = crate::runtime::config::ModelConfig::load(&released).unwrap();
        assert!(crate::pack::tiered_unsaved(&released, &config).is_some_and(|why| why.ends_with(crate::pack::STACKED_NOT_SAVED)));
        // (its saves at the lossy levels: the packer reads each expert's codes by their scales, `pack::read_from`; each save's experts as the loader
        // reads them the twin's at the level)
        let (dp, _) = crate::runtime::describe::describe_dir(&plain).unwrap();
        for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let out = released.with_extension(level.name());
            let config = crate::runtime::config::ModelConfig::load(&released).unwrap();
            let text = crate::pack::level_plan(&released, level, Some(&config), None).unwrap().unwrap();
            assert!(text.contains("\"scales\": \"layers.1.feed_forward.up_proj_scale\""), "{text}");
            crate::pack::run_with(released.to_str().unwrap(), &out, 2, level, true).unwrap_or_else(|e| panic!("{level:?}: {}", e.msg));
            let (ds, _) = crate::runtime::describe::describe_dir(&out).unwrap();
            let cs = Checkpoint::open(&out).unwrap();
            for (b, blk) in dp.desc.blocks.iter().enumerate() {
                let crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) = &blk.body else { continue };
                let (x, y) = (
                    super::host_mats(m, &dp.blocks[b], &cp, (level, level), &dp.stored()).unwrap(),
                    super::host_mats(m, &ds.blocks[b], &cs, (level, level), &ds.stored()).unwrap(),
                );
                assert!(x == y, "{level:?}: block {b}");
            }
            drop(cs);
            std::fs::remove_dir_all(&out).unwrap();
        }
        drop((cp, cr));
        for dir in [plain, released] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// Inkling 2's release loads as its bf16 twin, on the host, up to the upload: the logits case's small model written twice, once every matrix bf16 and
    /// once as the release stores its experts: each layer's stacks FP8 (E4M3) with a byte's power-of-two scale a run of 32 of a row (`X_scale`), the gate
    /// and up stack's rows interleaved as the bf16 one's are. With the stored formats its loader reads (`Held::stored`): every expert's words (each row
    /// decoded by its own scales, then the halves put back) and the experts' one lossless pack at penguin, the level its row runs, are the twin's.
    #[cfg(feature = "dev")]
    #[test]
    fn an_inkling2_release_loads_as_its_bf16_twin() {
        use super::Stacked;
        use crate::runtime::describe_tests::twins;
        use crate::weights::{Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/inkling2_tiny_manifest.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg["quantization_config"] = serde_json::json!({"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32], "scale_fmt": "ue8m0",
            "modules_to_not_convert": ["model.llm.unembed", "model.visual", "model.llm.layers.*.attn.*"]});
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let st = kinds.stored();
        let layers = super::of_layers(&kinds, (0, kinds.desc.blocks.len() / 2), 2).count();
        assert_eq!(st.scales.len(), 2 * layers, "each layer's two stacks");
        let (plain, released) = twins("inkling2-fp8", &cfg, &kinds, &fp8_stack);
        let (cp, cr) = (Checkpoint::open(&plain).unwrap(), Checkpoint::open(&released).unwrap());
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        let mut experts = 0;
        for (_, m, roles) in super::of_layers(&kinds, (0, layers), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_gate_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            let (pu, pd) = (Stacked::of(find("experts_gate_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            assert!(matches!((&up, &down), (Stacked::Parts(p, _), Stacked::One(..)) if p[0].2), "the gate and up stack's rows interleaved");
            for (r, p) in [(&up, &pu), (&down, &pd)] {
                let (rows, cols) = r.dims(&cr, None, e).unwrap();
                assert_eq!((rows, cols), p.dims(&cp, None, e).unwrap());
                for x in 0..e {
                    assert!(r.expert(&cr, x, rows, cols).unwrap() == p.expert(&cp, x, rows, cols).unwrap(), "{}", r.name_of(x));
                    experts += 1;
                }
                assert!(same(&r.lossless(&cr, e, Layout::Tiered).unwrap(), &p.lossless(&cp, e, Layout::Tiered).unwrap()), "{}: penguin", r.name());
            }
        }
        assert!(experts > 0);
        drop((cp, cr));
        for dir in [plain, released] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// Mistral Large as released loads on the host as the latent route's loader reads it, up to the upload: the logits case's small model (256 wide, 16
    /// experts of 128 in seven of its eight layers, a shared MLP) written twice, once every matrix bf16 and once as the family releases it: every product
    /// its quantization_config does not leave out (the queries' and output products, the indexer's query product, the dense MLP's, every expert's and the
    /// shared MLP's) FP8 with fp32 scales a block of 128 under Mistral's name, `X.qscale_weight`. With the stored formats its lowering carries
    /// (`ModelDesc::stored`, `Held::stored`): at penguin each such matrix is held as released, its codes and scales the release's bytes
    /// (`f8::released_shape_as`, `released_as`), the indexer's query product a small tensor's E4M3 values with its scales (`Stored::block_scales`), and
    /// every expert and the shared MLP of the shape the library's FP8 takes as released (rows and columns 128s, their scales the description's); at
    /// kestrel, linnet and wren every matrix's pack, every expert's words and the experts' joined packs are the bf16 twin's, to the byte. By the
    /// checkpoint's names alone none of them is read.
    #[cfg(feature = "dev")]
    #[test]
    fn a_mistral_release_loads_as_its_bf16_twin() {
        use super::Stacked;
        use crate::moe_rows::DownHost;
        use crate::runtime::describe::Source;
        use crate::runtime::describe_tests::{fp8_grid, twins};
        use crate::weights::{item_words, item_words_as, pack_item_as, pack_item_map, Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/mistral_tiny_manifest.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg["quantization_config"] = crate::logits::mistral_quant();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let st = kinds.stored();
        assert!(st.block == Some(128) && st.scales.values().all(|s| s.ends_with(".qscale_weight")), "{:?}", st.block);
        let (plain, released) = twins("mistral-load", &cfg, &kinds, &|n, s, shape, next| Some(fp8_grid(n, s, shape, 128, next)));
        let (cp, cr) = (Checkpoint::open(&plain).unwrap(), Checkpoint::open(&released).unwrap());
        let d = super::super::lower::latent_moe(&kinds, vec![2], 4096, &super::super::Stage::whole(8)).unwrap_or_else(|e| panic!("{}", e.msg));
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        let bytes = |n: &str| cr.read(n).unwrap();
        // the matrices, as `load_part` reads each: FP8 as released at penguin, packed from the bf16 they stand for at a block level
        let rows_of = |n: &str| cr.get(n).map(|(_, t)| t.shape[0] as usize);
        let (mut as_released, mut packed) = (0, 0);
        for (k, it) in d.mats.iter().enumerate() {
            let name = it.members.join(" + ");
            let held = it.members.iter().filter(|m| st.quantized(&cr, m)).count();
            assert!(held == 0 || held == it.members.len(), "{name}");
            assert!(crate::f8::released_shape(&cr, &it.members).is_none() || held == 0, "{name}: by the checkpoint's names alone");
            if held > 0 {
                let (rows, cols) = crate::f8::released_shape_as(&cr, &it.members, &d.stored).unwrap_or_else(|| panic!("{name}: as released"));
                let (q, sc) = crate::f8::released_as(&cr, &it.members, (0, rows), &d.stored).unwrap();
                let want_q: Vec<u8> = it.members.iter().flat_map(|m| bytes(m)).collect();
                let want_sc: Vec<f32> = it
                    .members
                    .iter()
                    .flat_map(|m| bytes(&st.scales[m]).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>())
                    .collect();
                assert!((rows, cols) == (it.rows, it.cols) && q == want_q && sc == want_sc, "{name}: the release's codes and scales");
                assert!(item_words(&cr, it).is_err(), "{name}: no scales under the checkpoint's own name");
                as_released += 1;
            }
            assert!(item_words_as(&cr, it, &d.stored).unwrap_or_else(|e| panic!("{name}: {}", e.msg)) == item_words(&cp, it).unwrap(), "{name}: the words");
            if super::super::held_as_saved(&d, k, &rows_of) {
                continue;
            }
            packed += 1;
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let (got, want) = (pack_item_as(&cr, it, level, &d.stored).unwrap(), pack_item_map(&cp, it, level, &|_| {}).unwrap());
                assert!(same(&got, &want), "{name} at {}", level.name());
            }
        }
        // (as released: the eight layers' queries' and output products and the first layer's dense MLP's two; bf16: the seven key-value latents'
        // products (the last layer borrows the fourth's latents), the embedding and the head)
        assert_eq!((d.mats.len(), as_released, packed), (27, 18, 27));
        // the small tensors an operation takes in FP8 with their scales: the indexer's query product, as released, where it is FP8
        let f8_small = super::super::f8_small(&d);
        let mut queries = 0;
        for &i in &f8_small {
            let n = &d.small[i];
            if st.quantized(&cr, n) {
                assert!(n.ends_with("indexer.wq_b.weight") && d.stored.block_scales(&cr, n) == Some(st.scales[n].clone()), "{n}");
                assert!(crate::formats::scales_beside(&cr, n).is_none(), "{n}");
                queries += 1;
            }
        }
        assert_eq!(queries, 5, "the five layers with an indexer of their own");
        // the experts and the shared MLP, as `held` reads them with the stage's stored formats
        let (mut blocks, mut experts) = (0, 0);
        for (_, m, roles) in super::of_layers(&kinds, (0, 8), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_gate_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            let (pu, pd) = (Stacked::of(find("experts_gate_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            // (penguin: each expert's matrices FP8 in 128s with the description's fp32 scales, the form `F8::shape` takes as released)
            for n in roles.iter().filter(|(r, _)| r.starts_with("experts_") || r.starts_with("shared_")).flat_map(|(_, s)| s.names()) {
                let ((_, t), (_, sc)) = (cr.get(&n).unwrap(), cr.get(&st.scales[&n]).unwrap());
                assert!(
                    t.dtype == "F8_E4M3" && t.shape.iter().all(|x| x % 128 == 0) && sc.dtype == "F32" && sc.shape == [t.shape[0] / 128, t.shape[1] / 128],
                    "{n}"
                );
            }
            for (r, p, shape) in [(&up, &pu, (256, 256)), (&down, &pd, (256, 128))] {
                let (rows, cols) = r.dims(&cr, None, e).unwrap();
                assert_eq!(((rows, cols), p.dims(&cp, None, e).unwrap()), (shape, shape));
                for x in 0..e {
                    assert!(r.expert(&cr, x, rows, cols).unwrap() == p.expert(&cp, x, rows, cols).unwrap(), "{}", r.name_of(x));
                    experts += 1;
                }
            }
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let (ju, jd) = super::block_packs(&up, &down, &cr, None, e, level, m).unwrap();
                let (wu, wd) = super::block_packs(&pu, &pd, &cp, None, e, level, m).unwrap();
                assert!(ju.data == wu.data && ju.scales == wu.scales && (ju.tag, ju.experts, ju.rows, ju.cols) == (wu.tag, e, 256, 256), "{level:?}: up");
                let (DownHost::Block(a), DownHost::Block(b)) = (&jd, &wd) else { panic!("{level:?}: SwiGLU experts' second matrices are in the block layout") };
                assert!(a.data == b.data && a.scales == b.scales && (a.tag, a.experts, a.rows, a.cols) == (b.tag, e, 256, 128), "{level:?}: down");
                for r in ["shared_gate", "shared_up", "shared_down"] {
                    let Some(Source::Tensor(n)) = find(r) else { panic!("{r}") };
                    assert!(
                        same(
                            &super::pack_as(&cr, None, std::slice::from_ref(n), level, &st).unwrap(),
                            &super::pack_of(&cp, None, std::slice::from_ref(n), level).unwrap()
                        ),
                        "{n}"
                    );
                }
            }
            blocks += 1;
        }
        assert_eq!((blocks, experts), (7, 7 * 2 * 16));
        // (and in the release's own form of its files, a consolidated checkpoint: opened and held to the description as transformers' form is)
        let tensors = cr.names().count();
        drop((cp, cr));
        std::fs::rename(released.join("model.safetensors"), released.join("consolidated.safetensors")).unwrap();
        let (again, _) = crate::runtime::describe::describe_dir(&released).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((again.names(), Checkpoint::open(&released).unwrap().names().count()), (kinds.names(), tensors));
        for dir in [plain, released] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// Ling as released loads on the host as the latent route's loader reads it, up to the upload: the logits case's small model (six layers in groups of
    /// three, 16 experts of 128 in five of them, a shared MLP) written twice, once every matrix bf16 and once as the family releases it: every product its
    /// quantization_config does not leave out (the delta attention's q, k, v, decay, gate and output products, the latent attention's queries', key-value
    /// latent's, kv_b and output products, the dense MLP's, every expert's and the shared MLP's) FP8 with fp32 scales a block of 128 under
    /// `X.weight_scale_inv`, the delta attention's beta and the latent attention's head gate bf16, as released. With the stored formats its lowering
    /// carries: at penguin every FP8 matrix is held as released (`f8::released_shape_as`, its codes and scales the release's bytes), kv_b a small tensor's
    /// E4M3 values with its scales, every expert and the shared MLP of the shape the library's FP8 takes; at kestrel, linnet and wren every matrix's pack,
    /// every expert's words and the experts' joined packs are the bf16 twin's, to the byte. The release's draft layer is not a layer of the lowering.
    #[cfg(feature = "dev")]
    #[test]
    fn a_ling_release_loads_as_its_bf16_twin() {
        use super::Stacked;
        use crate::moe_rows::DownHost;
        use crate::runtime::describe::Source;
        use crate::runtime::describe_tests::{fp8_grid, twins};
        use crate::weights::{item_words, item_words_as, pack_item_as, pack_item_map, Layout, Packed};
        use glyd_gpu::safetensors::Checkpoint;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/ling_tiny_manifest.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg["quantization_config"] = crate::logits::ling_quant(&cfg);
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let st = kinds.stored();
        assert!(st.block == Some(128) && st.scales.values().all(|s| s.ends_with(".weight_scale_inv")), "{:?}", st.block);
        let (plain, released) = twins("ling-load", &cfg, &kinds, &|n, s, shape, next| Some(fp8_grid(n, s, shape, 128, next)));
        let (cp, cr) = (Checkpoint::open(&plain).unwrap(), Checkpoint::open(&released).unwrap());
        let d = super::super::lower::latent_moe(&kinds, vec![2], 4096, &super::super::Stage::whole(6)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(d.layers.len(), 6);
        let same = |a: &Packed, b: &Packed| {
            a.data == b.data && a.b1 == b.b1 && a.b2 == b.b2 && (a.rows, a.cols) == (b.rows, b.cols) && format!("{:?}", a.words) == format!("{:?}", b.words)
        };
        let bytes = |n: &str| cr.read(n).unwrap();
        let rows_of = |n: &str| cr.get(n).map(|(_, t)| t.shape[0] as usize);
        let (mut as_released, mut packed) = (0, 0);
        for (k, it) in d.mats.iter().enumerate() {
            let name = it.members.join(" + ");
            let held = it.members.iter().filter(|m| st.quantized(&cr, m)).count();
            assert!(held == 0 || held == it.members.len(), "{name}");
            if held > 0 {
                let (rows, cols) = crate::f8::released_shape_as(&cr, &it.members, &d.stored).unwrap_or_else(|| panic!("{name}: as released"));
                let (q, sc) = crate::f8::released_as(&cr, &it.members, (0, rows), &d.stored).unwrap();
                let want_q: Vec<u8> = it.members.iter().flat_map(|m| bytes(m)).collect();
                let want_sc: Vec<f32> = it
                    .members
                    .iter()
                    .flat_map(|m| bytes(&st.scales[m]).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>())
                    .collect();
                assert!((rows, cols) == (it.rows, it.cols) && q == want_q && sc == want_sc, "{name}: the release's codes and scales");
                as_released += 1;
            }
            assert!(item_words_as(&cr, it, &d.stored).unwrap_or_else(|e| panic!("{name}: {}", e.msg)) == item_words(&cp, it).unwrap(), "{name}: the words");
            if super::super::held_as_saved(&d, k, &rows_of) {
                continue;
            }
            packed += 1;
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let (got, want) = (pack_item_as(&cr, it, level, &d.stored).unwrap(), pack_item_map(&cp, it, level, &|_| {}).unwrap());
                assert!(same(&got, &want), "{name} at {}", level.name());
            }
        }
        // (as released: the four delta layers' q-k-v, output, decay and gate products, the two latent layers' queries', key-value latent's and output
        // products, the first layer's dense MLP's two; bf16: the delta layers' beta (a row a head, held as saved), the embedding and the head)
        assert_eq!((d.mats.len(), as_released, packed), (30, 24, 26));
        // (each latent layer's kv_b, a small tensor its operation takes in FP8 with its scales)
        let kv_b = super::super::f8_small(&d)
            .into_iter()
            .filter(|&i| st.quantized(&cr, &d.small[i]))
            .inspect(|&i| assert!(d.small[i].ends_with("kv_b_proj.weight")))
            .count();
        assert_eq!(kv_b, 2);
        // the experts and the shared MLP, as `held` reads them with the stage's stored formats
        let (mut blocks, mut experts) = (0, 0);
        for (_, m, roles) in super::of_layers(&kinds, (0, 6), 2) {
            let e = m.experts;
            let find = |r: &str| roles.iter().find(|(n, _)| n == r).map(|(_, s)| s);
            let (up, down) = (Stacked::stored(find("experts_gate_up"), e, "up", &st).unwrap(), Stacked::stored(find("experts_down"), e, "down", &st).unwrap());
            let (pu, pd) = (Stacked::of(find("experts_gate_up"), e, "up").unwrap(), Stacked::of(find("experts_down"), e, "down").unwrap());
            for n in roles.iter().filter(|(r, _)| r.starts_with("experts_") || r.starts_with("shared_")).flat_map(|(_, s)| s.names()) {
                let ((_, t), (_, sc)) = (cr.get(&n).unwrap(), cr.get(&st.scales[&n]).unwrap());
                assert!(
                    t.dtype == "F8_E4M3" && t.shape.iter().all(|x| x % 128 == 0) && sc.dtype == "F32" && sc.shape == [t.shape[0] / 128, t.shape[1] / 128],
                    "{n}"
                );
            }
            for (r, p, shape) in [(&up, &pu, (256, 256)), (&down, &pd, (256, 128))] {
                let (rows, cols) = r.dims(&cr, None, e).unwrap();
                assert_eq!(((rows, cols), p.dims(&cp, None, e).unwrap()), (shape, shape));
                for x in 0..e {
                    assert!(r.expert(&cr, x, rows, cols).unwrap() == p.expert(&cp, x, rows, cols).unwrap(), "{}", r.name_of(x));
                    experts += 1;
                }
            }
            for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
                let (ju, jd) = super::block_packs(&up, &down, &cr, None, e, level, m).unwrap();
                let (wu, wd) = super::block_packs(&pu, &pd, &cp, None, e, level, m).unwrap();
                assert!(ju.data == wu.data && ju.scales == wu.scales && (ju.tag, ju.experts, ju.rows, ju.cols) == (wu.tag, e, 256, 256), "{level:?}: up");
                let (DownHost::Block(a), DownHost::Block(b)) = (&jd, &wd) else { panic!("{level:?}: SwiGLU experts' second matrices are in the block layout") };
                assert!(a.data == b.data && a.scales == b.scales && (a.tag, a.experts, a.rows, a.cols) == (b.tag, e, 256, 128), "{level:?}: down");
                for r in ["shared_gate", "shared_up", "shared_down"] {
                    let Some(Source::Tensor(n)) = find(r) else { panic!("{r}") };
                    assert!(
                        same(
                            &super::pack_as(&cr, None, std::slice::from_ref(n), level, &st).unwrap(),
                            &super::pack_of(&cp, None, std::slice::from_ref(n), level).unwrap()
                        ),
                        "{n}"
                    );
                }
            }
            blocks += 1;
        }
        assert_eq!((blocks, experts), (5, 5 * 2 * 16));
        drop((cp, cr));
        for dir in [plain, released] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// What a tiny model of grid weights relies on of the packers (all three block layouts): weights that are integers of at most the layout's largest code
    /// times a power of two, with the largest code in every run of 32, come back exactly (the fit of the scale lands on the power of two).
    #[test]
    fn weights_on_the_grid_are_held_exactly() {
        use glyd_gpu::pack::{pack_int4, pack_int5, pack_int6, unpack_int4, unpack_int5, unpack_int6, Tiered};
        let (rows, cols) = (128usize, 96usize);
        let mut x = 7u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        type Pack = fn(&[u16], usize, usize) -> Option<Tiered>;
        type Unpack = fn(&Tiered, &mut [u16]) -> bool;
        for (kmax, pack, unpack, power) in [
            (31i32, pack_int6 as Pack, unpack_int6 as Unpack, -8),
            (15, pack_int5 as Pack, unpack_int5 as Unpack, -7),
            (7, pack_int4 as Pack, unpack_int4 as Unpack, -6),
        ] {
            let w: Vec<u16> = (0..rows * cols)
                .map(|i| {
                    let k = if i % 32 == 0 {
                        if next() & 1 == 0 {
                            kmax
                        } else {
                            -kmax
                        }
                    } else {
                        (next() % (2 * kmax as u64 + 1)) as i32 - kmax
                    };
                    let v = k as f32 * 2f32.powi(power);
                    (v.to_bits() >> 16) as u16 // (a code of at most 5 bits times a power of two: bf16 holds it)
                })
                .collect();
            let p = pack(&w, rows, cols).unwrap();
            let mut back = vec![0u16; rows * cols];
            assert!(unpack(&p, &mut back));
            assert!(back == w, "kmax {kmax}: the grid's weights did not come back");
        }
    }

    #[test]
    fn a_bias_is_read_as_fp32_from_fp32_or_bf16() {
        let w = [0x3f80u16, 0xbf00, 0x3dcd];
        let widened: Vec<u8> = w.iter().flat_map(|&x| ((x as u32) << 16).to_le_bytes()).collect();
        let bf16: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(super::bias_f32("F32", &widened).unwrap(), widened);
        assert_eq!(super::bias_f32("BF16", &bf16).unwrap(), widened);
        assert!(super::bias_f32("F16", &[0; 4]).unwrap_err().msg.contains("F32 or BF16"));
    }
}
