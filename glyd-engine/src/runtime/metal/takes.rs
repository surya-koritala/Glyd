//! What the Metal backend runs of a description, layer kind by layer kind: `kinds` names every kind of a model beyond the plain ones, `RUNS` those the backend
//! has kernels for, `lacks` the others, and `runs_all` is the loader's and the planner's question. It reads descriptions alone, so every system's build answers it: a plan for a Mac made elsewhere, and the test
//! that holds the record of every recorded release (tests/fixtures/metal_families.txt) to what this file says.
use crate::ffi::{err, Result};
use crate::runtime::describe::Described;
use crate::runtime::kinds::{
    Act, Attn, Between, Body, Clamp, Collapse, Comp, Ffn, GateFrom, IndexForm, Indexer, Linear, LinearKind, Looped, Mixer, Mla, Mlp, Moe, Norm, NormKind,
    NormWeight, PassCache, Residual, Rope, RopeScaling, RouterScore,
};

/// The most experts a layer's router scores (`Pass::route`: a lane holds a 32nd of a row's scores), those of a plain router (`Pass::moe_route`), and the most a
/// token takes.
pub const MOE_EXPERTS: usize = 4096;
pub const PLAIN_EXPERTS: usize = 1024;
pub const MOE_TOPK: usize = 32;

/// The kinds the backend runs beside the plain ones (a residual that is added to, RMS norms, attention with a rotary, SwiGLU, experts by the best scores), each
/// held to the CPU reference on small models that have it (`families`): one that is built is named here, and its check is asked for by name.
pub const RUNS: &[&str] = &[
    "a norm after a block",
    "a LayerNorm",
    "an RMS norm with a gate",
    "a block with no norm before it",
    "a gated residual",
    "a residual scaled after its add",
    "a residual of two factors",
    "looped depth",
    "an attention's output gate",
    "an attention's output gate, a value a head",
    "a norm of the heads' outputs",
    "a norm of the values",
    "values that are the keys",
    "values times a factor",
    "linear attention (Gated DeltaNet)",
    "linear attention (Kimi delta)",
    "Mamba-2",
    "gated short convolutions",
    "an MLP of another activation than SwiGLU",
    "an MLP with limits",
    "a convolution after a feed-forward",
    "a router's bias an expert",
    "experts chosen by groups",
    "a router's logits times a factor",
    "a router rounded to 16 bits",
    "experts in a latent space",
    "a norm of each expert's output",
    "a shared expert's gate",
    "a shared expert averaged with the others",
    "a norm of the embedding",
    "attention and feed-forward side by side",
    "latent attention",
    "a latent attention's output gate",
    "a latent attention's output gate, a value a head",
    "a latent attention's output gate among its queries",
    "a latent attention's queries as one product",
    "a query latent read beside its norm",
    "latents times a factor",
    "a norm of a latent attention's rotary keys",
    "rotary frequencies that were learned",
    "a latent attention's queries scaled by their position",
    "a latent attention's sinks",
    "a latent attention within a window",
    "latents of another layer",
    "values wider than 256",
    "queries scaled by their position",
    "values that read the embedding",
    "relative-position logits",
    "convolutions of the keys and values",
    "queries and keys clipped to a length",
    "a sink of each token's own",
    "a window that keeps the prompt",
    "residual streams",
    "a mix over the depth's sums",
    "keys and values of inputs of their own",
    "an n-gram memory",
    "an indexer of a latent attention's tokens",
    "an indexer of pools of latent tokens",
    "an indexer of closed groups of latent tokens",
    "an indexer's choice that later layers share",
    "an indexer's queries of the layer's input",
    "an indexer's rotary on the last channels",
    "an indexer of pools of keys",
    "an indexer of blocks by their best key",
    "an indexer of closed regions",
    "an L2 norm",
    "queries and keys normed by another norm than RMS",
    "the normalized residual",
    "the normalized attention",
    "the normalized MLP",
    "looped depth that starts again from its entry",
    "experts that are the identity",
    "experts that read an earlier block's input",
    "n-gram tables averaged with the embedding",
    "an MLP times a learned factor",
    "a router's learned factors",
    "experts every token takes",
    "experts several layers read",
    "more than 1,024 experts",
    "compressed attention",
    "compressed attention over another layer's pools",
    "compressed attention that chooses among its pools",
    "a router of another score than softmax or sigmoid",
    "experts chosen by a table",
    "several routers",
    "an output gate made of a query latent",
    "a latent attention's heads mixed with each other",
];

/// Those of `RUNS` that were held to the reference in a model that runs from an MLX checkpoint's own codes (`model::tests::an_mlx_checkpoint_on_metal...`). A
/// checkpoint of a model with another kind is decoded to its 16-bit copy first, as on every other computer, and the GPU runs that.
pub const AS_STORED: &[&str] = &["looped depth"];

/// Whether an MLX checkpoint of the model `d` runs from its own codes: the backend runs the model, and each kind of it has been shown to (`AS_STORED`).
pub fn runs_as_stored(d: &Described) -> bool {
    runs_all(d).is_ok() && kinds(d).names().iter().all(|k| AS_STORED.contains(k))
}

/// Kinds of a description, each once, with the first block that has it (None: the model's own, outside its blocks).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kinds(pub Vec<(Option<usize>, &'static str)>);

impl Kinds {
    fn put(&mut self, block: Option<usize>, what: &'static str) {
        if !self.0.iter().any(|x| x.1 == what) {
            self.0.push((block, what));
        }
    }

    /// The kinds' names, in the order they were met.
    pub fn names(&self) -> Vec<&'static str> {
        self.0.iter().map(|x| x.1).collect()
    }
}

/// Every layer kind of `d` the Metal backend has no kernels for yet (`RUNS`).
pub fn lacks(d: &Described) -> Kinds {
    Kinds(kinds(d).0.into_iter().filter(|(_, k)| !RUNS.contains(k)).collect())
}

/// Every layer kind of `d` beyond the plain ones. A draft head and a tower are left unread: the text model runs alone.
pub fn kinds(d: &Described) -> Kinds {
    let mut out = Kinds::default();
    let m = &d.desc;
    let e = &m.embed;
    for (is, what) in [
        (e.norm.is_some(), "a norm of the embedding"),
        (e.per_layer.is_some(), "inputs a layer made at the embedding"),
        // (Gemma 4's E2B and E4B: the backend would hold the table, of gigabytes, among its packs at the level's codes, where it is to stay in 16 bits at every level)
        (e.per_layer.is_some_and(|p| p.own), "a layer's inputs from a table by token"),
        (e.ngram.is_some(), "n-gram tables averaged with the embedding"),
    ] {
        if is {
            out.put(None, what);
        }
    }
    if let Some(what) = norm(&m.final_norm) {
        out.put(None, if m.final_norm.kind == NormKind::GatedRms { "a final norm with a gate" } else { what });
    }
    match m.head.collapse {
        Collapse::None => {}
        Collapse::DepthMix | Collapse::NormedMix => out.put(None, "a mix over the depth's sums"),
        _ => out.put(None, "residual streams"),
    }
    for (i, b) in m.blocks.iter().enumerate() {
        let at = Some(i);
        if let Some(what) = norm(&b.norm_in) {
            out.put(at, what);
        }
        if b.norm_out.is_some() {
            out.put(at, "a norm after a block");
        }
        match &b.residual {
            Residual::Add | Residual::AddScaled(_) => {}
            Residual::Gated(_) => out.put(at, "a gated residual"),
            Residual::Streams(_) | Residual::GatedStreams(_) => out.put(at, "residual streams"),
            Residual::DepthMix(_) => out.put(at, "a mix over the depth's sums"),
            Residual::AddThenScale => out.put(at, "a residual scaled after its add"),
            Residual::Mixed { .. } => out.put(at, "a residual of two factors"),
            Residual::Parallel => out.put(at, "attention and feed-forward side by side"),
            Residual::Lerp { .. } => out.put(at, "the normalized residual"),
        }
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => attention(a).into_iter().for_each(|w| out.put(at, w)),
            Body::Mixer(Mixer::Linear(l)) => out.put(at, linear(l)),
            Body::Mixer(Mixer::Mamba2(_)) => out.put(at, "Mamba-2"),
            Body::Mixer(Mixer::ShortConv(_)) => out.put(at, "gated short convolutions"),
            Body::Mixer(Mixer::Mla(a)) => latent(a).into_iter().for_each(|w| out.put(at, w)),
            Body::Mixer(Mixer::Compressed(c)) => {
                out.put(at, "compressed attention");
                for (is, what) in [
                    (c.share.is_some_and(|s| s.entries.is_some()), "compressed attention over another layer's pools"),
                    (c.ratio > 0 && c.indexer.is_some(), "compressed attention that chooses among its pools"),
                    (c.gate.is_some(), "an output gate made of a query latent"),
                    (c.head_mix > 0 || c.mix_whole, "a latent attention's heads mixed with each other"),
                    (c.head_dim > 1024, "heads of another shape than the kernels' (whole groups, values of at most 1,024)"),
                ] {
                    if is {
                        out.put(at, what);
                    }
                }
            }
            Body::Ffn(Ffn::Mlp(m)) => mlp(m).into_iter().for_each(|w| out.put(at, w)),
            Body::Ffn(Ffn::Moe(m)) => moe(m).into_iter().for_each(|w| out.put(at, w)),
            Body::Ngram(_) => out.put(at, "an n-gram memory"),
            Body::PerLayer(_) => out.put(at, "inputs a layer made at the embedding"),
        }
    }
    if let Some(l) = &d.looped {
        if m.blocks.iter().any(|b| matches!(b.residual, Residual::Streams(_) | Residual::GatedStreams(_) | Residual::DepthMix(_))) {
            out.put(None, "looped depth of several residual rows");
        }
        match (l.between, l.cache) {
            (_, PassCache::Last) => out.put(None, "looped depth over the last pass's keys"),
            (Between::AsIs | Between::FinalNorm, PassCache::Own) => out.put(None, "looped depth"),
            (Between::FinalNormPlusEntry, _) => out.put(None, "looped depth that starts again from its entry"),
            (Between::Messages { .. }, _) => out.put(None, "looped depth whose passes read the pass before"),
        }
    }
    out
}

/// What the backend holds of a model beside its weights at their level and its keys and values: the bytes a position of a sequence takes in what its sparse
/// attentions choose by (`program::Block::index`), and those of the matrices it holds in 16 bits at every level (`program::Roles::dense`).
pub fn beside(d: &Described) -> (f64, u64) {
    let index = |x: &Indexer| -> f64 {
        let whole = match x.form {
            _ if x.shared => 0.0,
            IndexForm::Mean { .. } => 1.0 + 1.0 / x.block.max(1) as f64,
            IndexForm::Gated { .. } if x.block <= 1 => 1.0,
            IndexForm::Gated { .. } | IndexForm::Grouped { .. } | IndexForm::Regions { .. } => 2.0 + 1.0 / x.block.max(1) as f64,
            IndexForm::Max { .. } | IndexForm::Dash(_) => 1.0,
        };
        4.0 * x.head_dim as f64 * whole
    };
    // (of a compressed attention that makes its own pools: the tokens' products and their gates, the pools' keys, and an indexer's of them)
    let pooled = |b: usize, c: &Comp| -> f64 {
        let keyed = d.blocks[b].iter().any(|(r, _)| r == "idx_k");
        let (r, halves, own) = (c.ratio as f64, 1.0 + c.overlap as u32 as f64, c.share.is_none_or(|s| s.entries.is_none()));
        let of = |d: usize| 4.0 * d as f64 * if c.ratio == 1 { 1.0 } else { 2.0 * halves + 1.0 / r };
        match (&c.indexer, &c.share) {
            _ if c.ratio == 0 || !own => 0.0,
            (None, _) => of(c.head_dim),
            (_, Some(_)) if !keyed => of(c.head_dim),
            (Some(x), None) => of(c.head_dim) + of(x.head_dim),
            (Some(x), Some(_)) if c.ratio == 1 => 4.0 * (c.head_dim + x.head_dim) as f64,
            (Some(x), Some(_)) => of(c.head_dim) + 4.0 * c.head_dim as f64 / r + 4.0 * x.head_dim as f64 * (1.0 + 1.0 / r),
        }
    };
    let mixer = |b: usize| if let Body::Mixer(m) = &d.desc.blocks[b].body { Some(m) } else { None };
    let kept = d.order().into_iter().filter_map(|(b, _)| match mixer(b)? {
        Mixer::Attention(a) => a.indexer.as_ref().map(index),
        Mixer::Mla(a) => a.indexer.as_ref().map(index),
        Mixer::Compressed(c) => Some(pooled(b, c)),
        _ => None,
    });
    let dense = (0..d.desc.blocks.len()).filter_map(|b| match mixer(b)? {
        Mixer::Mla(a) => Some((2 * a.heads * (a.nope + a.v_dim) * a.kv_lora) as u64),
        Mixer::Compressed(c) => Some((2 * c.o_lora * c.heads * c.head_dim) as u64),
        _ => None,
    });
    let averaged = if d.desc.embed.ngram.is_some() { 2 * (d.desc.hidden * d.desc.hidden) as u64 } else { 0 };
    (kept.sum(), dense.sum::<u64>() + averaged)
}

/// The kinds `names` that a Mac's GPU does not run, in one line a person reads: the first three by name, and how many more there are.
fn not_run(names: &[&str]) -> String {
    let (said, more) = names.split_at(names.len().min(3));
    let more = match more.len() {
        0 => String::new(),
        1 => format!(", nor {}", more[0]),
        n => format!(", nor {n} other kinds of its layers"),
    };
    format!("a Mac's GPU does not run {}{more} yet", said.join(", nor "))
}

/// Whether the Metal backend runs the model `d`, or the kinds of it that it does not, in words.
pub fn runs_all(d: &Described) -> Result<()> {
    if let Some(l) = &d.looped {
        l.held_by(d.desc.blocks.len())?;
        if l.cache == PassCache::Last {
            return err(Looped::LAST_CACHE_NOT_RUN);
        }
    }
    let l = lacks(d);
    match l.0.first() {
        None => Ok(()),
        Some((at, _)) => {
            let first = at.map_or(String::new(), |b| format!(" (first at block {b})"));
            err(format!("{}{first}", not_run(&l.names())))
        }
    }
}

fn norm(n: &Norm) -> Option<&'static str> {
    match (n.kind, n.weight) {
        (NormKind::Rms, NormWeight::InputPlusOne) => Some("an RMS norm whose weight scales its input"),
        (NormKind::Rms, _) => None,
        (NormKind::Layer, _) => Some("a LayerNorm"),
        (NormKind::L2, _) => Some("an L2 norm"),
        (NormKind::Identity, _) => Some("a block with no norm before it"),
        (NormKind::GatedRms, _) => Some("an RMS norm with a gate"),
    }
}

fn rotary(r: &Rope, head: usize) -> Option<&'static str> {
    match r.scaling {
        RopeScaling::DynamicNtk { .. } | RopeScaling::LongRope { .. } => Some("a rotary whose angles move with the sequence's length"),
        _ if r.dim > head || r.dim % 2 != 0 => Some("a rotary wider than its head"),
        _ => None,
    }
}

fn attention(a: &Attn) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    let mut put = |is: bool, what: &'static str| {
        if is {
            out.push(what)
        }
    };
    put(a.gate.is_some_and(|g| g.from == GateFrom::Latent), "an output gate made of a query latent");
    if let Some(g) = &a.gate {
        put(true, if g.from == GateFrom::Head { "an attention's output gate, a value a head" } else { "an attention's output gate" });
        put(g.norm.is_some(), "a norm of the heads' outputs");
    }
    put(a.softcap.is_some(), "attention scores through a soft cap");
    put(a.bias, "attention with biases");
    put(a.k_eq_v, "values that are the keys");
    put(a.v_norm.is_some(), "a norm of the values");
    put(a.kv_from.is_some(), "keys and values of another layer");
    put(a.v_scale != 1.0, "values times a factor");
    put(a.q_pos_scale.is_some() || a.log_scale.is_some(), "queries scaled by their position");
    put(a.v_res, "values that read the embedding");
    put(a.q_chan.is_some() || a.gate_scale.is_some() || a.o_norm.is_some(), "the normalized attention");
    put(a.rel.is_some(), "relative-position logits");
    put(a.conv.is_some() || a.kv_dyn, "convolutions of the keys and values");
    put(a.clip.is_some(), "queries and keys clipped to a length");
    put(a.token_sinks, "a sink of each token's own");
    put(a.kv_in, "keys and values of inputs of their own");
    put(a.prompt_kept, "a window that keeps the prompt");
    put(a.two_sided, "a window on both sides");
    put(a.block.is_some(), "an attention over whole blocks");
    if let Some(x) = &a.indexer {
        put(
            true,
            match x.form {
                IndexForm::Mean { .. } => "an indexer of pools of keys",
                IndexForm::Max { .. } => "an indexer of blocks by their best key",
                IndexForm::Regions { .. } => "an indexer of closed regions",
                IndexForm::Dash(_) => "an indexer by the entmax of its blocks",
                IndexForm::Gated { .. } | IndexForm::Grouped { .. } => "an indexer of an attention's keys",
            },
        );
        put(a.window.is_some() || a.kv_from.is_some() || x.shared, "an indexer within a window, over another layer's keys or of another layer's choice");
    }
    for n in [&a.q_norm, &a.k_norm].into_iter().flatten() {
        put(n.kind != NormKind::Rms || n.weight == NormWeight::InputPlusOne, "queries and keys normed by another norm than RMS");
    }
    if let Some(what) = a.rope.as_ref().and_then(|r| rotary(r, a.head_dim)) {
        put(true, what);
    }
    let wide = |a: usize, b: usize| a.checked_mul(b).is_none_or(|n| n > 1 << 24);
    let d = a.head_dim.max(a.v_head_dim);
    put(a.v_head_dim > 256, "values wider than 256");
    put(
        a.heads == 0 || a.kv_heads == 0 || a.head_dim == 0 || a.v_head_dim == 0 || a.heads % a.kv_heads != 0 || a.v_head_dim > 1024 || wide(a.heads, d),
        "heads of another shape than the kernels' (whole groups, values of at most 1,024)",
    );
    out
}

fn linear(l: &Linear) -> &'static str {
    match l.kind {
        LinearKind::GatedDeltaNet => "linear attention (Gated DeltaNet)",
        LinearKind::KimiDelta => "linear attention (Kimi delta)",
    }
}

fn latent(a: &Mla) -> Vec<&'static str> {
    let mut out = vec!["latent attention"];
    let from = a.gate.map(|g| g.from);
    for (is, what) in [
        (matches!(from, Some(GateFrom::Own | GateFrom::OwnBias)), "a latent attention's output gate"),
        (from == Some(GateFrom::InQuery), "a latent attention's output gate among its queries"),
        (from == Some(GateFrom::Latent), "an output gate made of a query latent"),
        (from == Some(GateFrom::Head), "a latent attention's output gate, a value a head"),
        (a.gate.is_some_and(|g| g.norm.is_some()), "a norm of a latent attention's heads"),
        (a.q_lora.is_none(), "a latent attention's queries as one product"),
        (a.q_raw, "a query latent read beside its norm"),
        (a.lora_scales.is_some(), "latents times a factor"),
        (a.k_rope_norm.is_some(), "a norm of a latent attention's rotary keys"),
        (a.rope_learned, "rotary frequencies that were learned"),
        (a.pos_scale, "a latent attention's queries scaled by their position"),
        (a.sinks, "a latent attention's sinks"),
        (a.window.is_some(), "a latent attention within a window"),
        (a.kv_from.is_some(), "latents of another layer"),
        (a.head_mix != 0 || a.mix_whole, "a latent attention's heads mixed with each other"),
    ] {
        if is {
            out.push(what);
        }
    }
    if let Some(x) = &a.indexer {
        let grouped = matches!(x.form, IndexForm::Grouped { .. });
        out.push(match (grouped, x.block > 1) {
            (true, _) => "an indexer of closed groups of latent tokens",
            (false, true) => "an indexer of pools of latent tokens",
            (false, false) => "an indexer of a latent attention's tokens",
        });
        for (is, what) in [
            (x.shared, "an indexer's choice that later layers share"),
            (x.q_in.is_some(), "an indexer's queries of the layer's input"),
            (x.rope_tail, "an indexer's rotary on the last channels"),
        ] {
            if is {
                out.push(what);
            }
        }
        let form = grouped || matches!(x.form, IndexForm::Gated { .. });
        let more = x.q_in.is_some() || x.pos_scale || a.rope_learned || a.window.is_some();
        if !form || (grouped && more) || (a.window.is_some() && x.block > 1) || (x.q_in.is_none() && a.q_lora.is_none()) {
            out.push("an indexer of another form than the latent attention's kernels take");
        }
    }
    out.extend(a.rope.as_ref().and_then(|r| rotary(r, a.rope_dim)));
    if a.heads == 0 || a.kv_lora == 0 || a.kv_lora > 1024 || a.nope == 0 || a.v_dim == 0 {
        out.push("latents of another width than the kernels' (1 to 1,024)");
    }
    out
}

/// What of an MLP is another than SwiGLU with no bias.
fn mlp(m: &Mlp) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    if m.act != Act::Silu || !m.gated {
        out.push("an MLP of another activation than SwiGLU");
    }
    for (is, what) in [
        (m.bias, "an MLP with biases"),
        (matches!(m.clamp, Some(Clamp::Gate(_) | Clamp::Activated(_))), "an MLP with limits"),
        (m.scales.is_some() || m.norm.is_some(), "the normalized MLP"),
        (m.out_scale, "an MLP times a learned factor"),
        (m.conv.is_some(), "a convolution after a feed-forward"),
    ] {
        if is {
            out.push(what);
        }
    }
    out
}

fn moe(m: &Moe) -> Vec<&'static str> {
    let r = &m.router;
    let mut out: Vec<&'static str> = Vec::new();
    for (is, what) in [
        (r.score == RouterScore::SqrtSoftplus, "a router of another score than softmax or sigmoid"),
        (r.logit_scale != 1.0, "a router's logits times a factor"),
        (r.bias, "a router's bias an expert"),
        (r.groups.is_some() || r.groups_zero, "experts chosen by groups"),
        (r.hash, "experts chosen by a table"),
        (r.routers != 1, "several routers"),
        (r.expert_scale || r.learned_scale, "a router's learned factors"),
        (r.rounded, "a router rounded to 16 bits"),
        (r.capacity.is_some(), "experts a block of tokens chooses together"),
        (m.shared_gate, "a shared expert's gate"),
        (m.shared_average, "a shared expert averaged with the others"),
        (m.latent.is_some(), "experts in a latent space"),
        (m.experts_from.is_some(), "experts several layers read"),
        (m.zero_experts != 0, "experts that are the identity"),
        (m.input_of.is_some(), "experts that read an earlier block's input"),
        (m.sink != 0, "experts every token takes"),
        (m.conv.is_some(), "a convolution after a feed-forward"),
        (m.out_norm.is_some(), "a norm of each expert's output"),
        (m.out_norm.is_some_and(|n| n.kind != NormKind::Rms || n.weight != NormWeight::Plain), "another norm of each expert's output than RMS times a weight"),
        (m.experts > PLAIN_EXPERTS, "more than 1,024 experts"),
        (
            m.experts + m.zero_experts > MOE_EXPERTS || m.sink > MOE_TOPK || r.top_k > MOE_TOPK || r.top_k == 0 || r.top_k > m.experts,
            "more experts than a router's kernel takes (4,096, 32 a token)",
        ),
    ] {
        if is {
            out.push(what);
        }
    }
    // (an expert's MLP is its products and its activation alone; the shared one's is a dense MLP's)
    let x = &m.expert;
    if x.bias || x.scales.is_some() || x.norm.is_some() || x.out_scale || x.conv.is_some() || x.act == Act::Xielu {
        out.push("experts with biases, scales or norms inside");
    }
    for x in [Some(x), m.shared.as_ref()].into_iter().flatten() {
        out.extend(mlp(x));
    }
    out
}

#[cfg(all(test, feature = "dev"))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fmt::Write;

    /// An MLX checkpoint of a dense model, of plain experts and of a loop of layers runs from its own codes; one of linear attention is decoded first, though
    /// the backend runs it: no check has held that kind in MLX's codes.
    #[test]
    fn an_mlx_checkpoint_runs_from_its_codes_where_its_kinds_were_shown_to() {
        let of: BTreeMap<String, bool> = super::super::small::taken()
            .into_iter()
            .map(|(n, c)| (n, runs_as_stored(&crate::runtime::describe::describe(&c).expect("a description"))))
            .collect();
        for (name, want) in [("dense", true), ("granite_moe", true), ("lfm3", false), ("nemotron", false), ("qwen35", false), ("qwen35moe", false)] {
            assert_eq!(of.get(name), Some(&want), "{name}: {of:?}");
        }
        assert!(AS_STORED.iter().all(|k| RUNS.contains(k)));
    }

    /// Every recorded release (`addfamily::fixture_configs`) under its family of the README: what of it the Metal backend lacks. The record
    /// tests/fixtures/metal_families.txt says so line by line, so that a family the Mac's GPU runs never falls back to the processor unseen, and a kind that is
    /// built is seen to open what it opens. GLYD_BLESS_METAL=1 writes it anew.
    #[test]
    fn the_families_the_mac_runs_are_the_recorded_ones() {
        let engine = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let readme = std::fs::read_to_string(engine.join("../README.md")).expect("README.md");
        let configs = crate::addfamily::fixture_configs(engine).expect("the fixtures' configs");
        let families = crate::addfamily::readme_families(&readme);
        assert!(families.len() >= 40, "{families:?}");
        let (mut text, mut kinds) = (String::new(), BTreeMap::<&'static str, Vec<&str>>::new());
        let mut whole: Vec<&str> = Vec::new();
        for f in &families {
            let of: Vec<_> = configs.iter().filter(|(_, c)| crate::addfamily::is_of(f, c)).collect();
            assert!(!of.is_empty(), "{f}: no recorded release");
            if of.iter().all(|(_, c)| crate::runtime::describe::describe(c).is_ok_and(|d| runs_all(&d).is_ok())) {
                whole.push(f);
            }
            for (name, c) in of {
                let said = match crate::runtime::describe::describe(c) {
                    Ok(d) => {
                        let l = lacks(&d);
                        assert_eq!(l.0.is_empty(), runs_all(&d).is_ok(), "{name}");
                        for k in l.names() {
                            let v = kinds.entry(k).or_default();
                            if v.last() != Some(&f.as_str()) {
                                v.push(f);
                            }
                        }
                        if l.0.is_empty() {
                            "runs".to_string()
                        } else {
                            format!("lacks {}", l.names().join("; "))
                        }
                    }
                    Err(e) => format!("not described: {}", e.msg),
                };
                let name = name.trim_start_matches("headers/").trim_end_matches(".json");
                writeln!(text, "{f} | {name} | {said}").expect("a line");
            }
        }
        writeln!(text, "\n# A kind the Mac's GPU lacks, and the README's families with a release of it").expect("a line");
        let mut by: Vec<_> = kinds.into_iter().collect();
        by.sort_by_key(|(k, v)| (std::cmp::Reverse(v.len()), *k));
        for (k, v) in by {
            writeln!(text, "{} | {k} | {}", v.len(), v.join(", ")).expect("a line");
        }
        let path = engine.join("tests/fixtures/metal_families.txt");
        if std::env::var_os("GLYD_BLESS_METAL").is_some() {
            std::fs::write(&path, &text).expect("the record");
        }
        // (the guide names the families that run whole, these and no others)
        let guide = std::fs::read_to_string(engine.join("../docs/guide/src/install.md")).expect("the guide");
        let said = format!("The families whose text models run whole on it: {}.", whole.join(", "));
        assert!(guide.lines().any(|l| l == said), "docs/guide/src/install.md is to say: {said}");
        let want = std::fs::read_to_string(&path).unwrap_or_default();
        for (a, b) in text.lines().zip(want.lines()) {
            assert_eq!(a, b, "tests/fixtures/metal_families.txt (GLYD_BLESS_METAL=1 writes it anew)");
        }
        assert_eq!(text.lines().count(), want.lines().count(), "tests/fixtures/metal_families.txt (GLYD_BLESS_METAL=1 writes it anew)");
    }

    /// The small random model of every case of the logits checks (`logits::cases`), which hold the layer kinds of every family: what of each the backend
    /// lacks, printed (`--nocapture`).
    #[test]
    #[ignore = "prints a table: makes every small model, a minute or two"]
    fn what_the_small_models_ask() {
        for c in crate::logits::cases() {
            let crate::logits::Weights::Random(make) = c.weights else { continue };
            let dir = std::env::temp_dir().join(format!("glyd-metal-takes-{}-{}", c.id, std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let said = make(&dir).and_then(|()| crate::runtime::describe::describe_dir(&dir)).map(|(d, _)| lacks(&d).names().join("; "));
            let _ = std::fs::remove_dir_all(&dir);
            println!(
                "CASE {} | {} | {}",
                c.id,
                c.family,
                said.map_or_else(|e| format!("not described: {}", e.msg), |s| if s.is_empty() { "runs".into() } else { s })
            );
        }
    }
}
