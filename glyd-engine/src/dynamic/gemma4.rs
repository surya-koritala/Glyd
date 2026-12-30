//! Gemma 4 (dense: 12B, 31B) as a description: sliding and global attention layers, the sandwich norms, the per-layer scalar, gelu(tanh), the tied
//! and soft-capped head (models/gemma4/modeling_gemma4.py; the arithmetic is the kernels', as src/gemma4.rs names them).

use super::attn::{AttnOp, QkNorm, RopeAt};
use super::{ModelDesc, Op, Slot};
#[cfg(test)]
use super::{Ring, Rope};
use crate::gemma4::{ConfigG4, KindG4};

/// Gemma 4's attention of a layer of head `d`, `nk` key-value heads (the values the keys' projection where !`has_v`): q and k normed with weights `q_norm`, `k_norm`
/// and each rounding of transformers' bf16 arithmetic, the values normed without one, the rotary of table 0 (sliding) or 1 (global) on `pairs` of the head's
/// half pairs, scale 1, the scores f32 as the attention its class takes by itself has them. `writes`: a draft model's layers read the big model's ring `ring` and write none.
pub(crate) fn attention(c: &ConfigG4, kind: KindG4, nq: usize, q_norm: usize, k_norm: usize, ring: usize, writes: bool) -> Op {
    let (d, nk, has_v) = c.attn_of(kind);
    let sliding = kind == KindG4::Sliding;
    Op::Attn(AttnOp {
        src: Slot::Proj,
        stride: if writes { c.proj_width(kind) } else { nq * d },
        q_step: d,
        k_off: nq * d,
        v_off: (writes && has_v).then_some((nq + nk) * d),
        d,
        dv: d,
        nq,
        nk,
        writes,
        ring,
        window: if sliding { c.window } else { 0 },
        norm: QkNorm::Weight { q: q_norm, k: k_norm },
        v_norm: writes,
        rope: Some(RopeAt { table: if sliding { 0 } else { 1 }, span: d, pairs: if sliding { c.head_dim / 2 } else { c.global_rot }, inter: false }),
        q_scale: 1.0,
        scale: 1.0,
        softcap: 0.0,
        gate: None,
        round: true,
        sbf16: false,
        picked: false,
        kept: None,
        prompt_kept: None,
        dash: None,
        two_sided: false,
        in_order: false,
        keys_alone: false,
        spread: 1,
        sinks: None,
        v_scale: 1.0,
        q_pos_scale: None,
        gate_bias: None,
        shards: 1,
        q_chan: None,
        rel: None,
        log_scale: None,
        sink_col: None,
    })
}

/// Gemma 4's executor description from the config.json in `dir` (R3a): the layer kinds the description builder reads from it, lowered to the executor's operations
/// (`lower::gemma4`) and sized by the shapes it gives; `c` the same config as the family's reader takes it, for its end tokens and its context. What every loader of
/// the executor's Gemma 4 runs (the tests hold it to `describe` below).
pub fn lowered(dir: &std::path::Path, c: &ConfigG4) -> crate::ffi::Result<ModelDesc> {
    lowered_of(dir, &crate::runtime::config::ModelConfig::load(dir)?, c)
}

/// `lowered` of a config.json parsed once (`m`: `dir`'s).
pub fn lowered_of(dir: &std::path::Path, m: &crate::runtime::config::ModelConfig, c: &ConfigG4) -> crate::ffi::Result<ModelDesc> {
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
    super::lower::gemma4(&kinds, &|n: &str| kinds.shapes.get(n).cloned(), c.eos.clone(), c.max_pos).map_err(|e| e.context(&label))
}

/// The model in `dir` on the executor as the one-GPU route's plan loads it (src/cli.rs `open_lossy`): its description (`lowered_of`), drafted by the draft model in
/// `draft` (its directory and the tokens a round) where one is given, its layers reading the big model's rings (`describe_draft`).
pub fn load_of(
    dir: &std::path::Path,
    m: &crate::runtime::config::ModelConfig,
    draft: Option<(&std::path::Path, usize)>,
    o: &super::Opts,
) -> crate::ffi::Result<super::Dyn> {
    load_placed(dir, m, draft, o, false, None)
}

/// `load_of`, the per-layer inputs' table by token on the GPU where `layered` (`LoadPlan::layered`), else where the description holds it; its parts at the levels of `rest`, where the plan
/// has them at others than the family's (`LoadPlan::rest`).
pub fn load_placed(
    dir: &std::path::Path,
    m: &crate::runtime::config::ModelConfig,
    draft: Option<(&std::path::Path, usize)>,
    o: &super::Opts,
    layered: bool,
    rest: Option<crate::parts::Parts>,
) -> crate::ffi::Result<super::Dyn> {
    // (EmbeddingGemma 2's text encoder: Gemma 4's layers with per-layer inputs of the projection alone, which the family's reader of Gemma 4 does not take;
    // its end tokens and context from the config as the dense loader reads them, and no draft model: it writes no tokens)
    if is_embedding_gemma2(m) {
        if draft.is_some() {
            return crate::ffi::err("EmbeddingGemma 2 with a draft model: it writes no tokens to draft");
        }
        let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
        let (eos, max_pos) = super::dense::ends(dir, m);
        let d = super::lower::gemma4(&kinds, &|n: &str| kinds.shapes.get(n).cloned(), eos, max_pos).map_err(|e| e.context(&label))?;
        return super::Dyn::new(dir, m, d, None, o);
    }
    let c = ConfigG4::load_for_of(dir, m, false)?;
    let mut low = lowered_of(dir, m, &c)?;
    if ["vision_config", "audio_config"].iter().any(|k| m.top.get(*k).is_some_and(serde_json::Value::is_object)) {
        super::set_media_off(" (this Gemma 4 release reads pictures and sound too, which Glyd does not yet)".into());
    }
    let spec = match draft {
        // (a block draft model of a checkpoint of its own, or the draft model that reads this model's keys)
        Some((d, k)) if crate::cli::block_draft_kind(d) => {
            let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
            Some(super::block::beside(d, k, &kinds, &mut low, o.chunk).map_err(|e| e.context(&label))?)
        }
        Some((d, k)) => Some(super::DraftSpec { dir: d, desc: describe_draft(&draft_config(d, &c)?, &c), k, experts: None }),
        None => None,
    };
    let (whole, placing) = (super::Stage::whole(low.layers.len()), super::Placing { layered, rest, ..Default::default() });
    super::Dyn::new_placed(dir, m, low, spec, whole, o, &|_, _| Ok(Vec::new()), &placing)
}

/// The draft model in `dir` ("-assistant") beside the model whose config is `m`, described without loading either: what a plan counts of it.
pub fn draft_of(dir: &std::path::Path, m: &crate::runtime::config::ModelConfig) -> crate::ffi::Result<ModelDesc> {
    let c = ConfigG4::of(m, None, false)?;
    Ok(describe_draft(&draft_config(dir, &c)?, &c))
}

/// The config of the draft model in `dir`, which has to be one made for the model `c` (`made_for`).
pub(crate) fn draft_config(dir: &std::path::Path, c: &ConfigG4) -> crate::ffi::Result<ConfigG4> {
    let m = crate::runtime::config::ModelConfig::load(dir)?;
    let dc = ConfigG4::load_for_of(dir, &m, true)?;
    made_for(&dc, m.top.get("backbone_hidden_size").and_then(serde_json::Value::as_u64), c)?;
    Ok(dc)
}

/// What keeps the draft model `dc` from being one of the model `c`, if anything does: the state it goes on from is as wide as that model's (`width`: what its config says of it), its tokens are that
/// model's, and its queries read the keys and values of that model's last layer of each of its own layers' kinds, whose heads share its query heads evenly.
pub(crate) fn made_for(dc: &ConfigG4, width: Option<u64>, c: &ConfigG4) -> crate::ffi::Result<()> {
    if let Some(w) = width.filter(|&w| w != c.hidden as u64) {
        return crate::ffi::err(format!("it was made for a model {w} wide, and this one is {} wide", c.hidden));
    }
    if dc.vocab != c.vocab {
        return crate::ffi::err(format!("it writes {} tokens, and this model has {}", dc.vocab, c.vocab));
    }
    for &kind in &dc.kinds {
        let name = if kind == KindG4::Sliding { "sliding" } else { "global" };
        if !c.kinds.contains(&kind) {
            return crate::ffi::err(format!("it reads the keys of a {name} attention layer, and this model has none"));
        }
        let shared = c.attn_of(kind).1;
        if dc.heads < shared || dc.heads % shared != 0 {
            return crate::ffi::err(format!(
                "its number of query heads ({}) is not a multiple of the {shared} key-value heads of this model's {name} attention",
                dc.heads
            ));
        }
    }
    Ok(())
}

/// Whether the config is EmbeddingGemma 2's (its text model's type: `embed::ENCODERS`'s), which `load_of` lowers from its description alone.
pub fn is_embedding_gemma2(m: &crate::runtime::config::ModelConfig) -> bool {
    m.text_type == "embedding_gemma2_text"
}

#[cfg(test)]
pub fn describe(c: &ConfigG4) -> ModelDesc {
    let p = &c.prefix;
    let mats = c.items();
    // (items(): per layer the projection, o, gate and up, down; then the embedding, the tied head)
    let embed = mats.len() - 1;
    let mut small: Vec<String> = Vec::new();
    let mut name = |n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    let ropes = vec![
        Rope { theta: c.sliding_theta, dim: c.head_dim, pairs: c.head_dim / 2, trig64: false, scaled: None, learned: None },
        Rope { theta: c.global_theta, dim: c.global_head_dim, pairs: c.global_rot, trig64: false, scaled: None, learned: None },
    ];
    let mut rings = Vec::new();
    let in_norms: Vec<usize> = (0..c.layers).map(|l| name(format!("{p}layers.{l}.input_layernorm.weight"))).collect();
    let final_norm = name(format!("{p}norm.weight"));
    let mut layers = Vec::with_capacity(c.layers);
    for (l, &kind) in c.kinds.iter().enumerate() {
        let pl = format!("{p}layers.{l}");
        let (d, nk, _) = c.attn_of(kind);
        let sliding = kind == KindG4::Sliding;
        let ring = rings.len();
        rings.push(Ring::kv(d, nk, if sliding { c.window } else { 0 }));
        let (q_norm, k_norm) = (name(format!("{pl}.self_attn.q_norm.weight")), name(format!("{pl}.self_attn.k_norm.weight")));
        let (post_attn, pre_ff) = (name(format!("{pl}.post_attention_layernorm.weight")), name(format!("{pl}.pre_feedforward_layernorm.weight")));
        let (post_ff, scalar) = (name(format!("{pl}.post_feedforward_layernorm.weight")), name(format!("{pl}.layer_scalar")));
        let next = if l + 1 < c.layers { in_norms[l + 1] } else { final_norm };
        let w = 4 * l;
        layers.push(vec![
            Op::Linear { w, x: Slot::H, y: Slot::Proj, name: if sliding { "qkv (sliding)" } else { "qk (global)" } },
            attention(c, kind, c.heads, q_norm, k_norm, ring, true),
            Op::Linear { w: w + 1, x: Slot::Att, y: Slot::O, name: "o" },
            Op::AddNorm { y: Slot::O, post: post_attn, scalar: None, next: pre_ff },
            Op::Linear { w: w + 2, x: Slot::H, y: Slot::Gu, name: "gate_up" },
            Op::GeluMul { inter: c.inter },
            Op::Linear { w: w + 3, x: Slot::M, y: Slot::D, name: "down" },
            Op::AddNorm { y: Slot::D, post: post_ff, scalar: Some(scalar), next },
        ]);
    }
    let proj_w = c.kinds.iter().map(|&k| c.proj_width(k)).max().unwrap_or(0);
    let q_w = c.heads * c.global_head_dim;
    let mut widths = [0usize; super::SLOTS];
    for (s, w) in [
        (Slot::X, c.hidden),
        (Slot::H, c.hidden),
        (Slot::Proj, proj_w),
        (Slot::Qo, q_w),
        (Slot::Att, q_w),
        (Slot::O, c.hidden),
        (Slot::Gu, 2 * c.inter),
        (Slot::M, c.inter),
        (Slot::D, c.hidden),
    ] {
        widths[s as usize] = w;
    }
    ModelDesc {
        family: "Gemma 4",
        hidden: c.hidden,
        vocab: c.vocab,
        eps: c.eps,
        max_pos: c.max_pos,
        widths,
        mats,
        small,
        forms: Vec::new(),
        ropes,
        rings,
        first: Op::EmbedNorm { scale: c.embed_scale(), norm: in_norms[0] },
        layers,
        states: Vec::new(),
        final_norm: None,
        decoded: false,
        few_rows_as_before: true,
        embed,
        lm: embed,
        softcap: c.softcap,
        eos: c.eos.clone(),
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    }
}

/// A Gemma 4 "-assistant" draft model (`dc`, its config) of the big model `c`: its input the drafted-from token's scaled embedding and the big model's last
/// hidden state, projected down (pre); layers whose queries read the big model's last sliding and last global layers' keys and values (no keys of its own);
/// its tied head, and the hidden state projected back up (post) for the next draft. Rings and rotary tables are the big model's (its description's indices).
pub fn describe_draft(dc: &ConfigG4, c: &ConfigG4) -> ModelDesc {
    let p = &dc.prefix;
    let mut mats = Vec::new();
    for (l, &k) in dc.kinds.iter().enumerate() {
        let (a, d) = (format!("{p}layers.{l}.self_attn"), dc.attn_of(k).0);
        mats.push(crate::weights::Item { members: vec![format!("{a}.q_proj.weight")], rows: dc.heads * d, cols: dc.hidden });
        mats.push(crate::weights::Item { members: vec![format!("{a}.o_proj.weight")], rows: dc.hidden, cols: dc.heads * d });
        let mlp = format!("{p}layers.{l}.mlp");
        mats.push(crate::weights::Item {
            members: vec![format!("{mlp}.gate_proj.weight"), format!("{mlp}.up_proj.weight")],
            rows: 2 * dc.inter,
            cols: dc.hidden,
        });
        mats.push(crate::weights::Item { members: vec![format!("{mlp}.down_proj.weight")], rows: dc.hidden, cols: dc.inter });
    }
    let (pre, post, embed) = (mats.len(), mats.len() + 1, mats.len() + 2);
    mats.push(crate::weights::Item { members: vec!["pre_projection.weight".into()], rows: dc.hidden, cols: 2 * c.hidden });
    mats.push(crate::weights::Item { members: vec!["post_projection.weight".into()], rows: c.hidden, cols: dc.hidden });
    mats.push(crate::weights::Item { members: vec![format!("{p}embed_tokens.weight")], rows: dc.vocab, cols: dc.hidden });
    let mut small: Vec<String> = Vec::new();
    let mut name = |n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    let in_norms: Vec<usize> = (0..dc.layers).map(|l| name(format!("{p}layers.{l}.input_layernorm.weight"))).collect();
    let final_norm = name(format!("{p}norm.weight"));
    // (the big model's last layer of each kind: its ring is the one the draft model's queries read)
    let ring_of = |k: KindG4| c.kinds.iter().rposition(|&x| x == k).expect("a layer of each kind");
    let mut layers = Vec::with_capacity(dc.layers);
    for (l, &kind) in dc.kinds.iter().enumerate() {
        let pl = format!("{p}layers.{l}");
        let q_norm = name(format!("{pl}.self_attn.q_norm.weight"));
        let (post_attn, pre_ff) = (name(format!("{pl}.post_attention_layernorm.weight")), name(format!("{pl}.pre_feedforward_layernorm.weight")));
        let (post_ff, scalar) = (name(format!("{pl}.post_feedforward_layernorm.weight")), name(format!("{pl}.layer_scalar")));
        let next = if l + 1 < dc.layers { in_norms[l + 1] } else { final_norm };
        let w = 4 * l;
        let mut ops = Vec::new();
        if l == 0 {
            ops.push(Op::Linear { w: pre, x: Slot::In, y: Slot::X, name: "draft" });
            ops.push(Op::Norm { x: Slot::X, w: in_norms[0], y: Slot::H });
        }
        ops.extend([
            Op::Linear { w, x: Slot::H, y: Slot::Proj, name: "draft" },
            attention(c, kind, dc.heads, q_norm, q_norm, ring_of(kind), false),
            Op::Linear { w: w + 1, x: Slot::Att, y: Slot::O, name: "draft" },
            Op::AddNorm { y: Slot::O, post: post_attn, scalar: None, next: pre_ff },
            Op::Linear { w: w + 2, x: Slot::H, y: Slot::Gu, name: "draft" },
            Op::GeluMul { inter: dc.inter },
            Op::Linear { w: w + 3, x: Slot::M, y: Slot::D, name: "draft" },
            Op::AddNorm { y: Slot::D, post: post_ff, scalar: Some(scalar), next },
        ]);
        layers.push(ops);
    }
    let qd = dc.heads * c.global_head_dim.max(c.head_dim);
    let mut widths = [0usize; super::SLOTS];
    for (s, w) in [
        (Slot::X, dc.hidden),
        (Slot::H, dc.hidden),
        (Slot::Proj, qd),
        (Slot::Qo, qd),
        (Slot::Att, qd),
        (Slot::O, dc.hidden),
        (Slot::Gu, 2 * dc.inter),
        (Slot::M, dc.inter),
        (Slot::D, dc.hidden),
        (Slot::In, 2 * c.hidden),
        (Slot::Hid, c.hidden),
    ] {
        widths[s as usize] = w;
    }
    ModelDesc {
        family: "Gemma 4 draft",
        hidden: dc.hidden,
        vocab: dc.vocab,
        eps: dc.eps,
        max_pos: c.max_pos,
        widths,
        mats,
        small,
        forms: Vec::new(),
        ropes: Vec::new(),
        rings: Vec::new(),
        first: Op::DraftIn { scale: c.embed_scale() },
        layers,
        states: Vec::new(),
        final_norm: None,
        decoded: false,
        few_rows_as_before: true,
        embed,
        lm: embed,
        softcap: 0.0,
        eos: c.eos.clone(),
        post: Some(post),
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    }
}

#[cfg(all(test, feature = "dev"))]
mod tests {
    use super::*;

    /// A draft model is one of the model it was made for: one for another width, with other tokens, or whose query heads are no multiple of the model's key-value heads is told apart before anything of it is
    /// loaded, and what does not fit is said. The model's own is taken, whether its config names the width or not, and so is one with twice the query heads.
    #[test]
    fn a_draft_model_of_another_model_is_named_as_one() {
        let of = |draft| ConfigG4::parse(crate::logits::GEMMA4_RANDOM_CONFIG, None, draft).unwrap();
        let (c, own) = (of(false), of(true));
        assert_eq!((c.hidden, c.vocab, c.heads, c.kv_heads, c.global_kv_heads), (512, 4096, 4, 2, 1));
        let why = |dc: &ConfigG4, width: Option<u64>, c: &ConfigG4| made_for(dc, width, c).map_err(|e| e.msg);
        for (dc, width) in [(own.clone(), Some(512)), (own.clone(), None), (ConfigG4 { heads: 8, ..own.clone() }, Some(512))] {
            assert_eq!(why(&dc, width, &c), Ok(()));
        }
        assert_eq!(why(&own, Some(384), &c), Err("it was made for a model 384 wide, and this one is 512 wide".to_string()));
        assert_eq!(why(&ConfigG4 { vocab: 8192, ..own.clone() }, Some(512), &c), Err("it writes 8192 tokens, and this model has 4096".to_string()));
        for heads in [0, 1, 3] {
            let said = format!("its number of query heads ({heads}) is not a multiple of the 2 key-value heads of this model's sliding attention");
            assert_eq!(why(&ConfigG4 { heads, ..own.clone() }, Some(512), &c), Err(said));
        }
        let global = ConfigG4 { kinds: vec![KindG4::Global; c.layers], ..c.clone() };
        assert_eq!(why(&own, Some(512), &global), Err("it reads the keys of a sliding attention layer, and this model has none".to_string()));
    }
}
