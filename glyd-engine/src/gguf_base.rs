//! What every GGUF architecture shares (#557): llama.cpp's standard metadata keys and stored tensor names, and what each is in a Hugging Face release, so
//! that a file is read from them, aligned to the engine's own description of its family, and a row of `gguf_arch::ROWS` holds only its family's
//! exceptions (a key its release names otherwise, a value its converter changes: an `Op`).
//!
//! - The config: each standard key (`KEYS`: `{arch}.embedding_length`, `{arch}.attention.head_count`, ...) is written under the config key releases
//!   commonly give it, where the file holds it and the family's row reads neither the key nor the config key itself; a config key the family's
//!   description says it does not understand is taken out again (`gguf_arch::config`).
//! - The tensors: a stored name (`blk.N.attn_q.weight`, `token_embd.weight`) is the release's name of the description that is one of the names listed
//!   for it here (`LAYER`, `TOP`: `self_attn.q_proj.weight`, `attention.wq.weight`, ...) at the same layer, the first listed that the description has
//!   (a candidate two of its names end with is passed over); a stored tensor no name aligns is aligned by its shape, where one tensor of the
//!   description at its layer that no other stored tensor gave has it (`gguf_arch::plan`).
//!
//! Written from llama.cpp's own names and keys (its gguf-py's constants and tensor mapping), read, not copied: the names here are the ones the
//! engine's families' releases use.

use crate::gguf_arch::{Get, Keys, Op, GATING};

/// The standard metadata keys (of `{arch}.`) and the config key each is in a release. `hidden_size` and `num_hidden_layers` the file must give; the others
/// are written where it gives them.
pub const KEYS: Keys = &[
    ("hidden_size", Get::U("embedding_length")),
    ("num_hidden_layers", Get::Less("block_count", "nextn_predict_layers")),
    ("vocab_size", Get::Vocab),
    ("tie_word_embeddings", Get::Tied),
    ("max_position_embeddings", Get::Uo("context_length")),
    ("num_attention_heads", Get::Uo("attention.head_count")),
    ("num_key_value_heads", Get::Uo("attention.head_count_kv")),
    ("head_dim", Get::HeadDim),
    ("intermediate_size", Get::Uo("feed_forward_length")),
    ("rms_norm_eps", Get::Fo("attention.layer_norm_rms_epsilon")),
    ("rope_theta", Get::Fo("rope.freq_base")),
    ("rope_scaling", Get::Scaling),
    ("sliding_window", Get::Uo("attention.sliding_window")),
    ("num_experts", Get::Uo("expert_count")),
    ("num_experts_per_tok", Get::Uo("expert_used_count")),
    ("moe_intermediate_size", Get::Uo("expert_feed_forward_length")),
    ("n_shared_experts", Get::Uo("expert_shared_count")),
    ("first_k_dense_replace", Get::Uo("leading_dense_block_count")),
    ("routed_scaling_factor", Get::Fo("expert_weights_scale")),
    ("norm_topk_prob", Get::Bo("expert_weights_norm")),
    ("scoring_func", Get::Named("expert_gating_func", GATING)),
    ("n_group", Get::Uo("expert_group_count")),
    ("topk_group", Get::Uo("expert_group_used_count")),
    ("q_lora_rank", Get::Uo("attention.q_lora_rank")),
    ("kv_lora_rank", Get::Uo("attention.kv_lora_rank")),
    ("num_nextn_predict_layers", Get::Uo("nextn_predict_layers")),
];

/// The config keys of `KEYS` that every file gives: the others are written where the file gives them, and a value of another type than the key's is
/// left (said where nothing else aligns), not refused.
pub const NEEDED: [&str; 2] = ["hidden_size", "num_hidden_layers"];

/// A stored name and the release's names it may be, each with what the converter did to it.
pub type Names = &'static [(&'static str, &'static [(&'static str, &'static [Op])])];

/// A layer's stored names (after `blk.N.`) and the release's (after `layers.N.`; `{E}` an expert of a stack the converter makes).
pub const LAYER: Names = &[
    // (the attention)
    (
        "attn_norm.weight",
        &[
            ("input_layernorm.weight", &[]),
            ("attention_norm.weight", &[]),
            ("attn_norm.weight", &[]),
            ("operator_norm.weight", &[]),
            ("pre_attention_norm.weight", &[]),
            ("norm.weight", &[]),
        ],
    ),
    ("attn_q.weight", &[("self_attn.q_proj.weight", &[]), ("attention.q_proj.weight", &[]), ("mixer.q_proj.weight", &[]), ("attention.wq.weight", &[])]),
    ("attn_k.weight", &[("self_attn.k_proj.weight", &[]), ("attention.k_proj.weight", &[]), ("mixer.k_proj.weight", &[]), ("attention.wk.weight", &[])]),
    ("attn_v.weight", &[("self_attn.v_proj.weight", &[]), ("attention.v_proj.weight", &[]), ("mixer.v_proj.weight", &[]), ("attention.wv.weight", &[])]),
    ("attn_q.bias", &[("self_attn.q_proj.bias", &[]), ("attention.q_proj.bias", &[])]),
    ("attn_k.bias", &[("self_attn.k_proj.bias", &[]), ("attention.k_proj.bias", &[])]),
    ("attn_v.bias", &[("self_attn.v_proj.bias", &[]), ("attention.v_proj.bias", &[])]),
    ("attn_qkv.weight", &[("self_attn.qkv_proj.weight", &[]), ("attention.wqkv.weight", &[]), ("attention.query_key_value.weight", &[])]),
    (
        "attn_output.weight",
        &[
            ("self_attn.o_proj.weight", &[]),
            ("attention.o_proj.weight", &[]),
            ("mixer.o_proj.weight", &[]),
            ("attention.wo.weight", &[]),
            ("attention.dense.weight", &[]),
        ],
    ),
    ("attn_q_norm.weight", &[("self_attn.q_norm.weight", &[]), ("attention.q_norm.weight", &[]), ("self_attn.q_layernorm.weight", &[])]),
    ("attn_k_norm.weight", &[("self_attn.k_norm.weight", &[]), ("attention.k_norm.weight", &[]), ("self_attn.k_layernorm.weight", &[])]),
    (
        "attn_gate.weight",
        &[("self_attn.gate_proj.weight", &[]), ("self_attn.g_proj.weight", &[]), ("mixer.g_proj.weight", &[]), ("attn.gate_attn.weight", &[])],
    ),
    ("attn_sinks.weight", &[("self_attn.sinks", &[])]),
    // (a latent attention's and its indexer's)
    ("attn_q_a.weight", &[("self_attn.q_a_proj.weight", &[]), ("attention.q_a_proj.weight", &[])]),
    ("attn_q_a_norm.weight", &[("self_attn.q_a_layernorm.weight", &[]), ("attention.q_a_layernorm.weight", &[])]),
    ("attn_q_b.weight", &[("self_attn.q_b_proj.weight", &[]), ("attention.q_b_proj.weight", &[])]),
    ("attn_kv_a_mqa.weight", &[("self_attn.kv_a_proj_with_mqa.weight", &[]), ("attention.kv_a_proj_with_mqa.weight", &[])]),
    ("attn_kv_a_norm.weight", &[("self_attn.kv_a_layernorm.weight", &[]), ("attention.kv_a_layernorm.weight", &[])]),
    ("indexer.attn_q_b.weight", &[("self_attn.indexer.wq_b.weight", &[])]),
    ("indexer.attn_k.weight", &[("self_attn.indexer.wk.weight", &[])]),
    ("indexer.k_norm.weight", &[("self_attn.indexer.k_norm.weight", &[])]),
    ("indexer.k_norm.bias", &[("self_attn.indexer.k_norm.bias", &[])]),
    ("indexer.proj.weight", &[("self_attn.indexer.weights_proj.weight", &[])]),
    // (the norms around the feed-forward: llama.cpp's ffn_norm is the one before it, which a Llama-style release calls the post-attention norm)
    (
        "ffn_norm.weight",
        &[
            ("pre_feedforward_layernorm.weight", &[]),
            ("pre_feedforward_norm.weight", &[]),
            ("ffn_norm.weight", &[]),
            ("mlp_norm.weight", &[]),
            ("post_attention_layernorm.weight", &[]),
        ],
    ),
    (
        "post_attention_norm.weight",
        &[("post_attention_norm.weight", &[]), ("post_attn_norm.weight", &[]), ("post_operator_norm.weight", &[]), ("post_attention_layernorm.weight", &[])],
    ),
    ("post_ffw_norm.weight", &[("post_feedforward_layernorm.weight", &[]), ("post_feedforward_norm.weight", &[]), ("post_ffn_norm.weight", &[])]),
    // (a gated MLP)
    (
        "ffn_gate.weight",
        &[
            ("mlp.gate_proj.weight", &[]),
            ("feed_forward.w1.weight", &[]),
            ("feed_forward.gate_proj.weight", &[]),
            ("feedforward.gate_proj.weight", &[]),
            ("mixer.gate_proj.weight", &[]),
        ],
    ),
    (
        "ffn_up.weight",
        &[
            ("mlp.up_proj.weight", &[]),
            ("feed_forward.w3.weight", &[]),
            ("feed_forward.up_proj.weight", &[]),
            ("feedforward.up_proj.weight", &[]),
            ("mixer.up_proj.weight", &[]),
        ],
    ),
    (
        "ffn_down.weight",
        &[
            ("mlp.down_proj.weight", &[]),
            ("feed_forward.w2.weight", &[]),
            ("feed_forward.down_proj.weight", &[]),
            ("feedforward.down_proj.weight", &[]),
            ("mixer.down_proj.weight", &[]),
        ],
    ),
    // (the experts: the router, its choice bias, the routed experts the converter stacks, a shared expert)
    (
        "ffn_gate_inp.weight",
        &[("mlp.gate.weight", &[]), ("block_sparse_moe.gate.weight", &[]), ("mixer.gate.weight", &[]), ("block_sparse_moe.router.weight", &[])],
    ),
    (
        "exp_probs_b.bias",
        &[
            ("mlp.gate.e_score_correction_bias", &[]),
            ("block_sparse_moe.e_score_correction_bias", &[]),
            ("mixer.gate.e_score_correction_bias", &[]),
            ("mlp.gate.expert_bias", &[]),
            ("moe.router.expert_bias", &[]),
        ],
    ),
    (
        "ffn_gate_exps.weight",
        &[
            ("mlp.experts.{E}.gate_proj.weight", &[Op::Experts]),
            ("block_sparse_moe.experts.{E}.w1.weight", &[Op::Experts]),
            ("mixer.experts.{E}.gate_proj.weight", &[Op::Experts]),
        ],
    ),
    (
        "ffn_up_exps.weight",
        &[
            ("mlp.experts.{E}.up_proj.weight", &[Op::Experts]),
            ("block_sparse_moe.experts.{E}.w3.weight", &[Op::Experts]),
            ("mixer.experts.{E}.up_proj.weight", &[Op::Experts]),
        ],
    ),
    (
        "ffn_down_exps.weight",
        &[
            ("mlp.experts.{E}.down_proj.weight", &[Op::Experts]),
            ("block_sparse_moe.experts.{E}.w2.weight", &[Op::Experts]),
            ("mixer.experts.{E}.down_proj.weight", &[Op::Experts]),
            ("mlp.experts.down_proj", &[]),
            ("block_sparse_moe.experts.down_proj", &[]),
        ],
    ),
    ("ffn_gate_up_exps.weight", &[("mlp.experts.gate_up_proj", &[]), ("block_sparse_moe.experts.gate_up_proj", &[])]),
    (
        "ffn_gate_shexp.weight",
        &[
            ("mlp.shared_experts.gate_proj.weight", &[]),
            ("mlp.shared_expert.gate_proj.weight", &[]),
            ("block_sparse_moe.shared_experts.gate_proj.weight", &[]),
            ("mixer.shared_experts.gate_proj.weight", &[]),
        ],
    ),
    (
        "ffn_up_shexp.weight",
        &[
            ("mlp.shared_experts.up_proj.weight", &[]),
            ("mlp.shared_expert.up_proj.weight", &[]),
            ("block_sparse_moe.shared_experts.up_proj.weight", &[]),
            ("mixer.shared_experts.up_proj.weight", &[]),
        ],
    ),
    (
        "ffn_down_shexp.weight",
        &[
            ("mlp.shared_experts.down_proj.weight", &[]),
            ("mlp.shared_expert.down_proj.weight", &[]),
            ("block_sparse_moe.shared_experts.down_proj.weight", &[]),
            ("mixer.shared_experts.down_proj.weight", &[]),
        ],
    ),
    ("ffn_gate_inp_shexp.weight", &[("mlp.shared_expert_gate.weight", &[])]),
    // (the recurrent mixers': Mamba-2's, the delta attentions', a short convolution's)
    ("ssm_in.weight", &[("mixer.in_proj.weight", &[])]),
    ("ssm_out.weight", &[("mixer.out_proj.weight", &[])]),
    ("ssm_conv1d.weight", &[("mixer.conv1d.weight", &[])]),
    ("ssm_conv1d.bias", &[("mixer.conv1d.bias", &[])]),
    ("ssm_d", &[("mixer.D", &[])]),
    ("ssm_dt.bias", &[("mixer.dt_bias", &[]), ("self_attn.dt_bias", &[]), ("attention.dt_bias", &[])]),
    ("ssm_dt_bias.weight", &[("linear_attn.dt_bias", &[])]),
    ("ssm_norm.weight", &[("mixer.norm.weight", &[]), ("self_attn.o_norm.weight", &[]), ("attention.o_norm.weight", &[])]),
    ("ssm_out_norm.weight", &[("linear_attn.o_norm.weight", &[])]),
    ("ssm_beta.weight", &[("self_attn.b_proj.weight", &[]), ("attention.b_proj.weight", &[])]),
    ("ssm_b.weight", &[("linear_attn.b_proj.weight", &[])]),
    ("ssm_q.weight", &[("linear_attn.q_proj.weight", &[])]),
    ("ssm_k.weight", &[("linear_attn.k_proj.weight", &[])]),
    ("ssm_v.weight", &[("linear_attn.v_proj.weight", &[])]),
    ("ssm_o.weight", &[("linear_attn.o_proj.weight", &[])]),
    ("ssm_f_a.weight", &[("self_attn.f_a_proj.weight", &[]), ("linear_attn.f_a_proj.weight", &[]), ("attention.f_proj.weight", &[])]),
    ("ssm_f_b.weight", &[("self_attn.f_b_proj.weight", &[]), ("linear_attn.f_b_proj.weight", &[])]),
    ("ssm_g_a.weight", &[("self_attn.g_a_proj.weight", &[]), ("linear_attn.g_a_proj.weight", &[]), ("attention.g_proj.weight", &[])]),
    ("ssm_g_b.weight", &[("self_attn.g_b_proj.weight", &[]), ("linear_attn.g_b_proj.weight", &[])]),
    ("ssm_a_log_bias.weight", &[("linear_attn.a_log_bias", &[])]),
    ("shortconv.conv.weight", &[("conv.conv.weight", &[])]),
    ("shortconv.conv.bias", &[("conv.conv.bias", &[])]),
    ("shortconv.in_proj.weight", &[("conv.in_proj.weight", &[])]),
    ("shortconv.in_proj.bias", &[("conv.in_proj.bias", &[])]),
    ("shortconv.out_proj.weight", &[("conv.out_proj.weight", &[])]),
    ("shortconv.out_proj.bias", &[("conv.out_proj.bias", &[])]),
    // (the residual streams' mixes, a block's)
    ("hc_attn_fn.weight", &[("hc_attn_fn", &[])]),
    ("hc_attn_base.weight", &[("hc_attn_base", &[])]),
    ("hc_attn_scale.weight", &[("hc_attn_scale", &[])]),
    ("hc_ffn_fn.weight", &[("hc_ffn_fn", &[])]),
    ("hc_ffn_base.weight", &[("hc_ffn_base", &[])]),
    ("hc_ffn_scale.weight", &[("hc_ffn_scale", &[])]),
    // (the per-layer inputs and the scales and norms around a layer's output)
    ("inp_gate.weight", &[("per_layer_input_gate.weight", &[])]),
    ("proj.weight", &[("per_layer_projection.weight", &[])]),
    ("post_norm.weight", &[("post_per_layer_input_norm.weight", &[])]),
    ("layer_output_scale.weight", &[("layer_scalar", &[])]),
    ("layer_output_norm.weight", &[("final_layernorm.weight", &[])]),
    ("attn_q_inp_norm.weight", &[("q_input_norm.weight", &[])]),
    ("attn_k_inp_norm.weight", &[("k_input_norm.weight", &[])]),
    ("attn_v_inp_norm.weight", &[("v_input_norm.weight", &[])]),
    ("attn_vres_lambda.weight", &[("self_attn.value_res_lambda", &[])]),
    ("attn_gate.bias", &[("self_attn.gate_bias", &[])]),
    ("attn_sink_proj.weight", &[("attn.attn_sink_proj.weight", &[])]),
    ("ffn_latent_down.weight", &[("mixer.fc1_latent_proj.weight", &[])]),
    ("ffn_latent_up.weight", &[("mixer.fc2_latent_proj.weight", &[])]),
    // (a draft layer's own)
    ("nextn.eh_proj.weight", &[("eh_proj.weight", &[])]),
    ("nextn.enorm.weight", &[("enorm.weight", &[])]),
    ("nextn.hnorm.weight", &[("hnorm.weight", &[])]),
    ("nextn.shared_head_norm.weight", &[("shared_head.norm.weight", &[])]),
];

/// The stored names of no layer and the release's (the end of its name: a name of no layer that ends with one, after a dot).
pub const TOP: Names = &[
    (
        "token_embd.weight",
        &[("embed_tokens.weight", &[]), ("tok_embeddings.weight", &[]), ("word_embeddings.weight", &[]), ("embeddings.weight", &[]), ("embed.weight", &[])],
    ),
    ("output.weight", &[("lm_head.weight", &[]), ("output.weight", &[]), ("unembed.weight", &[])]),
    ("output_norm.weight", &[("norm.weight", &[]), ("norm_f.weight", &[]), ("final_norm.weight", &[])]),
    ("per_layer_token_embd.weight", &[("embed_tokens_per_layer.weight", &[])]),
    ("per_layer_model_proj.weight", &[("per_layer_model_projection.weight", &[])]),
    ("per_layer_proj_norm.weight", &[("per_layer_projection_norm.weight", &[])]),
];

/// The release's names a stored name may be, as `LAYER` or `TOP` lists them (`rest`: the stored name after `blk.N.` for a layer's, else the whole).
pub fn candidates(rest: &str, layer: bool) -> &'static [(&'static str, &'static [Op])] {
    let table = if layer { LAYER } else { TOP };
    table.iter().find(|(n, _)| *n == rest).map_or(&[], |(_, c)| c)
}

/// The metadata keys (of `{arch}.`) a config key's reading reads, the first the one it is the reading of; a reading of the file's tensors or of no key
/// reads none, and the vocabulary, the tied head and the rope's scaling are named by a `#`.
pub fn reads(get: &Get) -> Vec<&'static str> {
    match *get {
        Get::U(k)
        | Get::Uo(k)
        | Get::F(k)
        | Get::Fo(k)
        | Get::First(k)
        | Get::Varies(k)
        | Get::Bo(k)
        | Get::FirstF(k)
        | Get::Max(k)
        | Get::Floats(k)
        | Get::Ints(k, _)
        | Get::S(k)
        | Get::Labels(k)
        | Get::OneBased(k)
        | Get::Half(k)
        | Get::Flag(k)
        | Get::Period(k)
        | Get::Range(k)
        | Get::Ones(k)
        | Get::From(k)
        | Get::Named(k, _)
        | Get::Kinds(k, _, _)
        | Get::Three(k)
        | Get::Chars(k, _)
        | Get::Where(k, _) => vec![k],
        Get::Less(a, b) | Get::Div(a, b) | Get::Ratio(a, b) | Get::Bases(a, b) | Get::At(a, b, _) | Get::TimesLen(a, b) | Get::Windows(a, b) => vec![a, b],
        Get::Letters(a, b, _) => vec![a, b],
        Get::Pick(p, a, b) => vec![a, b, p],
        Get::Mixers(kv, p, _, _, _) => vec![kv, p],
        Get::Rotated(_, k) => vec![k],
        Get::HeadDim => vec!["attention.key_length"],
        Get::Vocab => vec!["#vocab"],
        Get::Tied => vec!["#tied"],
        Get::Scaling | Get::ScalingMla | Get::ScalingAll | Get::ScalingOne | Get::ScalingOf(_) => vec!["#scaling"],
        Get::Ngram { sizes, offsets, mults, table: _ } => vec![sizes, offsets, mults],
        Get::Lit(_) | Get::Each(_) | Get::Has(_) | Get::Lacks(_, _) | Get::KindsOf(_, _, _) | Get::Fill(_) | Get::Text(_, _, _) => Vec::new(),
    }
}

/// A row's config keys with the base's: each of `KEYS` whose config key the row does not set and whose metadata key no reading of the row reads (in a
/// row that writes its family's text model under `text_config`, under it too), then the row's, in order. Each with whether it is the base's.
pub fn keys_with(row_keys: &[Keys]) -> Vec<(String, Get, bool)> {
    let own: Vec<(&str, Get)> = row_keys.iter().flat_map(|g| g.iter().copied()).collect();
    let read: std::collections::BTreeSet<&str> = own.iter().flat_map(|(_, g)| reads(g)).collect();
    let nested = own.iter().any(|(p, _)| p.starts_with("text_config."));
    let mut out: Vec<(String, Get, bool)> = Vec::new();
    for (path, get) in KEYS {
        let path = if nested { format!("text_config.{path}") } else { path.to_string() };
        if own.iter().any(|(p, _)| *p == path) || reads(get).first().is_some_and(|k| read.contains(k)) {
            continue;
        }
        out.push((path, *get, true));
    }
    out.extend(own.into_iter().map(|(p, g)| (p.to_string(), g, false)));
    out
}

/// The tensors of a description by layer: each name with a layer (`PREFIX.layers.N.REST`) under (its prefix, N, REST), and the names of no layer.
pub struct Index {
    pub layered: std::collections::BTreeMap<(String, u64, String), String>,
    pub top: Vec<String>,
    /// The prefix most names with a layer have: the model's layers' (a draft model's layers under another prefix are not the model's).
    pub main: String,
}

/// Where `name` has a layer: its prefix (up to and with `layers.`), the layer and the rest.
pub fn layered(name: &str) -> Option<(&str, u64, &str)> {
    let mut from = 0;
    while let Some(i) = name[from..].find("layers.") {
        let at = from + i;
        if at == 0 || name.as_bytes()[at - 1] == b'.' {
            let after = &name[at + 7..];
            if let Some((n, rest)) = after.split_once('.') {
                if !n.is_empty() && n.len() <= 6 && n.bytes().all(|c| c.is_ascii_digit()) {
                    return Some((&name[..at + 7], n.parse().ok()?, rest));
                }
            }
        }
        from = at + 7;
    }
    None
}

impl Index {
    pub fn of<'a>(names: impl Iterator<Item = &'a String>) -> Index {
        let mut layered_names = std::collections::BTreeMap::new();
        let mut top = Vec::new();
        let mut count: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for n in names {
            match layered(n) {
                Some((p, l, rest)) => {
                    *count.entry(p.to_string()).or_default() += 1;
                    layered_names.insert((p.to_string(), l, rest.to_string()), n.clone());
                }
                None => top.push(n.clone()),
            }
        }
        let main = count.into_iter().max_by_key(|(_, c)| *c).map(|(p, _)| p).unwrap_or_default();
        Index { layered: layered_names, top, main }
    }

    /// The description's name a stored name is by the shared names, and the converter's change: for a layer's (`layer`, after `blk.N.`: `rest`), the
    /// first candidate the description has at that layer under the model's prefix; for one of no layer, the first that exactly one of its names of no
    /// layer is or ends with. The name keeps `{E}` where the candidate has it (an expert of a stack). None where no candidate is the description's.
    pub fn align(&self, layer: Option<u64>, rest: &str) -> Option<(String, &'static [Op])> {
        match layer {
            Some(l) => candidates(rest, true).iter().find_map(|(c, ops)| {
                let key = (self.main.clone(), l, c.replace("{E}", "0"));
                self.layered.contains_key(&key).then(|| (format!("{}{l}.{c}", self.main), *ops))
            }),
            None => candidates(rest, false).iter().find_map(|(c, ops)| {
                let mut hits = self.top.iter().filter(|n| *n == c || n.ends_with(&format!(".{c}")));
                match (hits.next(), hits.next()) {
                    (Some(n), None) => Some((n.clone(), *ops)),
                    _ => None,
                }
            }),
        }
    }
}
