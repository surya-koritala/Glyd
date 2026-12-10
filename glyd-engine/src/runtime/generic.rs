//! A model's description from its own files, where no builder takes its model type (#549, #617, #248).
//!
//! The class read here is the large regular one: pre-norm decoder-only transformers (a norm before each part, or a norm before and after it), each layer
//! one attention and one feed-forward, every norm an RMS norm with a weight. It is recognised by structure, never by a type's name: the set of a layer's
//! tensor names and their shapes, cross-checked with the config's numbers, each tensor accounted for by a layer kind the engine already has
//! (`runtime::kinds`):
//!
//!  - the attention: a module of `q_proj`, `k_proj`, `v_proj` and `o_proj` (their biases where the checkpoint has them), queries and keys normed a head
//!    where it has `q_norm` and `k_norm` of a head's width, a learned sink a head where it has `sinks`; the heads, key-value heads and head width from the
//!    config, held to the products' rows; the rotary from `rope_parameters` (one, or one a layer type), `rope_scaling`, `rope_theta` and
//!    `partial_rotary_factor` (M-RoPE where its sections are said), windows from `layer_types` and `sliding_window`;
//!  - the feed-forward: a gated MLP (`gate_proj`, `up_proj`, `down_proj`), an MLP of no gate (`up_proj`, `down_proj`), or a mixture of experts: a router
//!    (`gate` [experts, hidden]), each expert a gated MLP (a tensor an expert's matrix, or the layer's experts stacked as `gate_up_proj` and
//!    `down_proj`), and a shared expert with its sigmoid gate where the checkpoint has them; the activation is the config's `hidden_act`, which must be said;
//!  - the embedding `embed_tokens`, the final norm, and the head `lm_head` (none: tied to the embedding).
//!
//! A tensor no kind accounts for refuses the model, by its masked name, shape and count; so does a config key the reading does not understand, a number
//! that disagrees with a shape, and an option the config and the shapes do not settle (an activation not named, the rotary's base, a router's
//! renormalization, which layers are windowed). What no file can say and every reader of the class takes alike is taken and said (`Recognised::taken`):
//! the rotary's pairs (i, i + d/2), the RMS norm x / sqrt(mean(x^2) + eps) times its weight, scores scaled by 1 / sqrt(head width), the embedding and the
//! logits unscaled, residuals added as they are. Rounding is the written builders' for the same kinds (`AttnRounding::FlashTable`).
//!
//! A model read this way is said to be so wherever it runs (`LABEL`), is claimed no more than the release's weights, and has no row in the README.

use super::config::ModelConfig;
use super::describe::{act, rope, standard_rope, Described, Keys, Source};
use super::kinds::*;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// A checkpoint's tensors: each name's stored type and shape.
pub type Tensors = BTreeMap<String, (String, Vec<usize>)>;

/// The words a model read this way carries in `fit`, `run`, `serve` and /v1/glyd/info.
pub const LABEL: &str = "recognised from its files; this family has no entry in Glyd and has not been checked against a reference";

/// The naming convention of a description read this way (`Described::convention`): the checkpoint's own names.
pub const CONVENTION: &str = "checkpoint's own";

/// The file of a save of a model recognised from its files (`pack`) that holds its release's tensors (`sizes::Table::write`): a save's own tensors are its
/// packs, and its description is read again from the release's (`ModelConfig::with_files_in`).
pub const SOURCE_TENSORS: &str = "source-tensors.json";

/// What a release's files said, read by structure.
#[derive(Clone, Debug)]
pub enum FromFiles {
    Recognised(Box<Recognised>),
    /// Each thing that kept it from being recognised, in words: config keys not understood, an option the files do not settle, a number a shape
    /// disagrees with, and each group of tensors no kind accounts for ("unrecognised: model.layers.N.foo.weight [64, 128] x40").
    Refused(Vec<String>),
}

/// A description read from the files, and what it took that no file says.
#[derive(Clone, Debug)]
pub struct Recognised {
    pub described: Described,
    /// What no file says and the reading takes as every reader of the class takes it, in words.
    pub taken: Vec<String>,
}

impl FromFiles {
    /// The description, where the files were recognised.
    pub fn described(&self) -> Option<&Described> {
        match self {
            FromFiles::Recognised(r) => Some(&r.described),
            FromFiles::Refused(_) => None,
        }
    }
}

/// The tensors of a table of a checkpoint (`sizes::Table`: the files' headers, or a recorded header's groups).
pub fn of_table(t: &crate::sizes::Table) -> Tensors {
    t.rows.iter().map(|r| (r.name.clone(), (r.dtype.clone(), r.shape.iter().map(|&x| x as usize).collect()))).collect()
}

/// What the files `t` say of the model of the config `c`, read by structure (the module's words). The config's type names are not read.
pub fn recognise(c: &ModelConfig, t: &Tensors) -> FromFiles {
    recognise_with(c, t, true)
}

/// `recognise`, the config keys it does not understand refusing the model where `keys` (always but in the check of why they must:
/// `keys_it_does_not_know_are_what_keeps_these_from_being_read_wrong`).
fn recognise_with(c: &ModelConfig, t: &Tensors, keys: bool) -> FromFiles {
    let mut r =
        Reading { c, t, k: Keys::new(&c.text, what_of(c)), claimed: BTreeSet::new(), no: Vec::new(), by_layer: BTreeMap::new(), taken: BTreeSet::new() };
    let d = r.read();
    let mut no = std::mem::take(&mut r.no);
    // (the keys this reading does not understand: said whether or not the reading got as far as a key it does)
    let unknown: Vec<&str> = c.text.keys().map(String::as_str).filter(|k| keys && !VOCABULARY.contains(k) && !super::describe::is_inert(k)).collect();
    match unknown[..] {
        [] => {}
        [k] => no.insert(0, format!("config key {k} is not understood by the generic reading")),
        _ => no.insert(0, format!("config keys {} are not understood by the generic reading", unknown.join(", "))),
    }
    for (what, layers) in &r.by_layer {
        no.push(format!("{what} ({})", layers_said(layers)));
    }
    no.extend(unclaimed(t, &r.claimed));
    match d {
        Some(d) if no.is_empty() => FromFiles::Recognised(Box::new(Recognised { described: d, taken: r.taken.into_iter().map(String::from).collect() })),
        _ if no.is_empty() => FromFiles::Refused(vec!["the files are not of the class this reading takes".into()]),
        _ => FromFiles::Refused(no),
    }
}

/// The name a config's words go under: its text model's type, else its own, else its architecture's.
fn what_of(c: &ModelConfig) -> &str {
    [c.text_type.as_str(), c.model_type.as_str(), c.arch.as_str()].into_iter().find(|s| !s.is_empty()).unwrap_or("config.json")
}

/// Layer numbers as a line says them: "layer 3", "layers 0-31", "layers 1, 4, 9".
fn layers_said(v: &[usize]) -> String {
    match v {
        [one] => format!("layer {one}"),
        [a, .., b] if b - a + 1 == v.len() => format!("layers {a}-{b}"),
        _ => format!("layers {}", v.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    }
}

/// Every tensor of `t` no kind claimed, grouped by its masked name (layer N, expert E) and shape: "unrecognised: NAME SHAPE xCOUNT".
fn unclaimed(t: &Tensors, claimed: &BTreeSet<String>) -> Vec<String> {
    let mut by: BTreeMap<(String, Vec<usize>), usize> = BTreeMap::new();
    for (n, (_, s)) in t.iter().filter(|(n, _)| !claimed.contains(*n)) {
        // (a number the name still holds after its layer's and its expert's, a tower's block's or a shard's, masked too: `blocks.K`, `shard_K`)
        let digits = |x: &str| !x.is_empty() && x.bytes().all(|c| c.is_ascii_digit());
        let parts: Vec<String> = crate::sizes::masked(n)
            .split('.')
            .map(|p| match p.rsplit_once('_') {
                _ if digits(p) => "K".to_string(),
                Some((a, b)) if digits(b) => format!("{a}_K"),
                _ => p.to_string(),
            })
            .collect();
        let mask = parts.join(".").replace("{L}", "N").replace("{E}", "E");
        *by.entry((mask, s.clone())).or_default() += 1;
    }
    by.into_iter().map(|((m, s), n)| format!("unrecognised: {m} {s:?} x{n}")).collect()
}

/// A tensor's name as layer `l`'s: (the text model's prefix, the layer, the rest), where its name holds `layers.N.` (at its start or after a dot).
fn layer_of(n: &str) -> Option<(&str, usize, &str)> {
    let mut from = 0;
    while let Some(i) = n[from..].find("layers.") {
        let at = from + i;
        if at == 0 || n.as_bytes()[at - 1] == b'.' {
            let after = &n[at + 7..];
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && after.as_bytes().get(digits) == Some(&b'.') {
                return Some((&n[..at], after[..digits].parse().ok()?, &after[digits + 1..]));
            }
        }
        from = at + 7;
    }
    None
}

/// The config keys the reading understands: each read, or held to what the tensors say. Any other key (`describe::is_inert`'s aside) refuses the model by
/// its name: a key the reading does not know may change what is computed (Granite's multipliers, a looped depth, a soft-cap).
const VOCABULARY: &[&str] = &[
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "intermediate_size",
    "rms_norm_eps",
    "tie_word_embeddings",
    "rope_parameters",
    "rope_scaling",
    "rope_theta",
    "partial_rotary_factor",
    "layer_types",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "attention_bias",
    "mlp_bias",
    "use_qk_norm",
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "num_experts_per_tok",
    "num_experts_per_token",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "norm_topk_prob",
    "scoring_func",
    "routed_scaling_factor",
    "decoder_sparse_step",
    "mlp_only_layers",
    "mlp_layer_types",
    "num_nextn_predict_layers",
    "mtp_num_hidden_layers",
    "quantization_config",
    "is_causal",
    "layer_norm_eps",
    "layer_norm_epsilon",
    "norm_epsilon",
];

/// The stored types the reading takes: the release's own floats, which the loaders read as stored.
const FLOATS: &[&str] = &["BF16", "F16", "F32"];

/// The norms a layer's names place: before the attention, after it (a sandwich), before the feed-forward, after it. `post_attention_layernorm` is the
/// norm before the feed-forward where the layer has no other (Llama's layout), and the attention's after-norm where it has one before the feed-forward
/// as well (the sandwich: Gemma's layout).
const BEFORE_ATTN: &[&str] = &["input_layernorm", "pre_attention_layernorm", "pre_attention_norm"];
const AFTER_ATTN: &[&str] = &["post_attention_norm"];
const BEFORE_FFN: &[&str] = &["pre_feedforward_layernorm", "pre_feedforward_norm", "pre_mlp_layernorm"];
const AFTER_FFN: &[&str] = &["post_feedforward_layernorm", "post_feedforward_norm", "post_mlp_layernorm"];

/// What the reading took that no file says, each in the words `Recognised::taken` keeps.
const TAKEN_ROTARY: &str =
    "the rotary's pairs are (i, i + d/2), transformers' rotate_half, as every reader of the Hugging Face layout of these names turns them";
const TAKEN_NORM: &str = "each norm is x / sqrt(mean(x^2) + eps) times its weight (not one plus it), the RMS norm of transformers' Llama-style classes";
const TAKEN_SCALE: &str =
    "the scores are scaled by 1 / sqrt(head width), and the embedding, the residuals and the logits by nothing: the config names no other factor";
const TAKEN_WINDOW: &str =
    "a sliding layer's query sees `sliding_window` positions, its own among them, as the written builders of these keys read them (readers differ by one position)";
const TAKEN_SOFTMAX: &str = "the router's scores are the softmax of its logits: the config names no score function";
const TAKEN_STACKED: &str = "a layer's experts stacked as `gate_up_proj` hold each expert's gate rows, then its up rows (transformers' fused experts)";

/// A layer's tensors under its path: each name after the path, with its type and shape.
struct Layer<'t> {
    at: String,
    rest: BTreeMap<&'t str, &'t (String, Vec<usize>)>,
}

impl Layer<'_> {
    fn shape(&self, r: &str) -> Option<&[usize]> {
        self.rest.get(r).map(|x| x.1.as_slice())
    }
    fn name(&self, r: &str) -> String {
        format!("{}{r}", self.at)
    }
}

/// A layer's feed-forward, as its tensors make it.
#[derive(Clone, Debug, PartialEq)]
enum Feed {
    /// The module, the width, whether gated.
    Dense(String, usize, bool),
    /// The module, the experts, an expert's width, whether stacked, the shared expert's module, width and whether it has a gate.
    Moe { at: String, experts: usize, width: usize, stacked: bool, shared: Option<(String, usize, bool)> },
}

/// A layer's norms (before the attention, after it, before the feed-forward, after it), its attention and its feed-forward, each where its tensors make one.
type Parts = (Option<(String, Option<String>, String, Option<String>)>, Option<Attention>, Option<Feed>);

/// A feed-forward's roles under its layer (`norm_in` and `norm_out` aside), in the order of `names::part::MLP` and `QWEN_MOE`.
fn feed_roles(layer: &Layer, f: &Feed) -> Vec<(String, Source)> {
    let t = |r: String| Source::Tensor(layer.name(&r));
    match f {
        Feed::Dense(m, _, gated) => {
            let mut v = Vec::new();
            if *gated {
                v.push(("gate".to_string(), t(format!("{m}.gate_proj.weight"))));
            }
            v.push(("up".into(), t(format!("{m}.up_proj.weight"))));
            v.push(("down".into(), t(format!("{m}.down_proj.weight"))));
            v
        }
        Feed::Moe { at: m, experts, stacked, shared, .. } => {
            let mut v = vec![("router".to_string(), t(format!("{m}.gate.weight")))];
            if *stacked {
                v.push(("experts_gate_up".into(), t(format!("{m}.experts.gate_up_proj"))));
                v.push(("experts_down".into(), t(format!("{m}.experts.down_proj"))));
            } else {
                let each = |parts: &[&str]| -> Vec<Vec<String>> {
                    (0..*experts).map(|e| parts.iter().map(|p| layer.name(&format!("{m}.experts.{e}.{p}_proj.weight"))).collect()).collect()
                };
                v.push(("experts_gate_up".into(), Source::Experts(each(&["gate", "up"]))));
                v.push(("experts_down".into(), Source::Experts(each(&["down"]))));
            }
            if let Some((s, _, gate)) = shared {
                for (role, p) in [("shared_gate", "gate_proj"), ("shared_up", "up_proj"), ("shared_down", "down_proj")] {
                    v.push((role.into(), Source::Tensor(format!("{}{s}.{p}.weight", layer.at))));
                }
                if *gate {
                    v.push(("shared_router".into(), t(format!("{m}.shared_expert_gate.weight"))));
                }
            }
            v
        }
    }
}

struct Reading<'a> {
    c: &'a ModelConfig,
    t: &'a Tensors,
    k: Keys<'a>,
    claimed: BTreeSet<String>,
    no: Vec<String>,
    /// A problem said once for the layers that have it.
    by_layer: BTreeMap<String, Vec<usize>>,
    taken: BTreeSet<&'static str>,
}

impl Reading<'_> {
    fn claim(&mut self, n: String) -> String {
        self.claimed.insert(n.clone());
        n
    }

    fn layer_no(&mut self, l: usize, what: String) {
        self.by_layer.entry(what).or_default().push(l);
    }

    /// A count the config must give: its value, or the refusal said.
    fn need(&mut self, key: &str) -> Option<usize> {
        match self.k.opt_usize(key) {
            Ok(Some(n)) => Some(n),
            Ok(None) => {
                self.no.push(format!("{key}: the config does not say it"));
                None
            }
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        }
    }

    /// A key the reading takes in one way only: absent, null, or `want`.
    fn only(&mut self, key: &str, want: &Value, why: &str) {
        if let Some(v) = self.k.raw(key) {
            if v != want {
                self.no.push(format!("{key} = {v}: {why}"));
            }
        }
    }

    fn read(&mut self) -> Option<Described> {
        let (c, t) = (self.c, self.t);
        // (stored forms other than the release's floats: a quantized release's, which its family's builder reads)
        let mut odd: BTreeMap<&str, usize> = BTreeMap::new();
        for (dt, _) in t.values().filter(|(dt, _)| !FLOATS.contains(&dt.as_str())) {
            *odd.entry(dt.as_str()).or_default() += 1;
        }
        if !odd.is_empty() {
            let said: Vec<String> = odd.iter().map(|(dt, n)| format!("{n} as {dt}")).collect();
            self.no.push(format!(
                "tensors stored as other than bf16, f16 or f32 ({}): a quantized form or a table of integers, which a family's builder reads",
                said.join(", ")
            ));
        }
        if c.top.get("quantization_config").or(c.text.get("quantization_config")).is_some_and(|q| !q.is_null()) {
            self.k.raw("quantization_config");
            self.no.push("quantization_config: a quantized release, whose stored form a family's builder reads".into());
        }
        let (d, layers, vocab, heads) = (self.need("hidden_size"), self.need("num_hidden_layers"), self.need("vocab_size"), self.need("num_attention_heads"));
        let (d, layers, vocab, heads) = (d?, layers?, vocab?, heads?);
        if heads == 0 || layers == 0 || d == 0 {
            self.no.push("hidden_size, num_attention_heads or num_hidden_layers: zero".into());
            return None;
        }
        // (the text model's prefix: the one tensor of an embedding of tokens, `PREFIXembed_tokens.weight`)
        let embeds: Vec<&String> = t.keys().filter(|n| n.ends_with("embed_tokens.weight") && (n.len() == 19 || n.as_bytes()[n.len() - 20] == b'.')).collect();
        let prefix = match embeds[..] {
            [e] => e.trim_end_matches("embed_tokens.weight").to_string(),
            [] => {
                self.no.push("no embedding of tokens (embed_tokens.weight)".into());
                return None;
            }
            _ => {
                self.no.push(format!("several embeddings of tokens: {}", embeds.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
                return None;
            }
        };
        let embed = self.claim(format!("{prefix}embed_tokens.weight"));
        if t[&embed].1 != [vocab, d] {
            self.no.push(format!("{embed}: {:?}, where vocab_size and hidden_size make [{vocab}, {d}]", t[&embed].1));
        }
        // (the final norm: the one norm of the hidden width at the text model's top)
        let finals: Vec<String> =
            ["norm.weight", "final_layernorm.weight", "final_norm.weight"].iter().map(|f| format!("{prefix}{f}")).filter(|n| t.contains_key(n)).collect();
        let final_norm = match &finals[..] {
            [f] => self.claim(f.clone()),
            [] => {
                self.no.push(format!("no final norm ({prefix}norm.weight)"));
                String::new()
            }
            _ => {
                self.no.push(format!("several final norms: {}", finals.join(", ")));
                String::new()
            }
        };
        if let Some((_, s)) = t.get(&final_norm).filter(|(_, s)| *s != [d]) {
            self.no.push(format!("{final_norm}: {s:?}, where the hidden width is {d}"));
        }
        // (the head: its own matrix, or none where it is the embedding; a config that says otherwise is not read past)
        let head = t.contains_key("lm_head.weight").then(|| self.claim("lm_head.weight".into()));
        if let Some(h) = &head {
            if t[h].1 != [vocab, d] {
                self.no.push(format!("{h}: {:?}, where vocab_size and hidden_size make [{vocab}, {d}]", t[h].1));
            }
        }
        let tie = match self.k.raw("tie_word_embeddings").or(c.top.get("tie_word_embeddings").filter(|v| !v.is_null())) {
            None => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(v) => {
                self.no.push(format!("tie_word_embeddings = {v}: not true or false"));
                None
            }
        };
        match (tie, &head) {
            (Some(true), Some(_)) => self.no.push(
                "tie_word_embeddings is true and the checkpoint holds lm_head.weight: whether the head is the embedding or its own matrix, the readers differ"
                    .into(),
            ),
            (Some(false), None) => self.no.push("tie_word_embeddings is false and the checkpoint holds no lm_head.weight: no head".into()),
            _ => {}
        }
        let tied = head.is_none();
        // (each layer's tensors; a layer past the config's count, or under another prefix, is left unclaimed and so named)
        let mut by: Vec<BTreeMap<&str, &(String, Vec<usize>)>> = vec![BTreeMap::new(); layers];
        for (n, v) in t {
            if let Some((p, l, rest)) = layer_of(n) {
                if p == prefix && l < layers {
                    by[l].insert(rest, v);
                }
            }
        }
        let ls: Vec<Layer> = by.into_iter().enumerate().map(|(l, rest)| Layer { at: format!("{prefix}layers.{l}."), rest }).collect();
        // (the attention's numbers, held to the products' rows)
        let hd = match self.k.opt_usize("head_dim") {
            Ok(Some(h)) if h > 0 => h,
            Ok(Some(_)) => {
                self.no.push("head_dim: zero".into());
                return None;
            }
            Ok(None) if d % heads == 0 => d / heads,
            Ok(None) => {
                self.no.push(format!("head_dim: not said, and hidden_size {d} is not a multiple of {heads} heads"));
                return None;
            }
            Err(e) => {
                self.no.push(e.msg);
                return None;
            }
        };
        let kv = match self.k.opt_usize("num_key_value_heads") {
            Ok(Some(n)) if n > 0 => n,
            Ok(Some(_)) => {
                self.no.push("num_key_value_heads: zero".into());
                return None;
            }
            Ok(None) => heads,
            Err(e) => {
                self.no.push(e.msg);
                return None;
            }
        };
        // (the structure, layer by layer: its norms, its attention, its feed-forward, each part's tensors claimed where the part is found, whatever the
        // other parts and the config's options say)
        let mut layout: Vec<Parts> = Vec::new();
        for (l, layer) in ls.iter().enumerate() {
            let (n, a, f) = (self.norms(l, layer, d), self.attention(l, layer, d, heads, hd, kv), self.feed(l, layer, d));
            if let Some(n) = &n {
                for x in [Some(&n.0), n.1.as_ref(), Some(&n.2), n.3.as_ref()].into_iter().flatten() {
                    self.claimed.insert(layer.name(x));
                }
            }
            if let Some(a) = &a {
                self.claimed.extend(a.roles.iter().map(|(_, r)| layer.name(r)));
            }
            if let Some(f) = &f {
                self.claimed.extend(feed_roles(layer, f).iter().flat_map(|(_, src)| src.names()));
            }
            layout.push((n, a, f));
        }
        // (the options: the config's keys, held to the structure where they restate it)
        let eps = self.eps(&ls);
        let act = match self.k.str("hidden_act") {
            Ok(Some(a)) => match act(a) {
                Ok(a) => Some(a),
                Err(e) => {
                    self.no.push(format!("hidden_act: {}", e.msg));
                    None
                }
            },
            Ok(None) => {
                self.no.push("hidden_act: the config names no activation, and the readers' defaults differ".into());
                None
            }
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        };
        let types = self.layer_types(layers);
        let windows = self.windows(&types, layers);
        let ropes = self.ropes(&types, layers, hd);
        let attention_bias = self.flag("attention_bias");
        let mlp_bias = self.flag("mlp_bias");
        let qk_said = self.flag("use_qk_norm");
        for key in ["num_nextn_predict_layers", "mtp_num_hidden_layers"] {
            self.only(key, &Value::from(0), "draft layers, which this reading does not take");
        }
        self.only("is_causal", &Value::Bool(true), "every token reads the tokens after it too: an encoder, which this reading of decoders does not take");
        let feeds: Vec<Option<&Feed>> = layout.iter().map(|x| x.2.as_ref()).collect();
        self.experts_keys(&feeds);
        let moe_said = self.moe(&feeds);
        let any_moe = feeds.iter().flatten().any(|f| matches!(f, Feed::Moe { .. }));
        let (Some(eps), Some(act), Some(windows), Some(ropes)) = (eps, act, windows, ropes) else { return None };
        let (mut blocks, mut roles) = (Vec::new(), Vec::new());
        let mut first: Option<(usize, usize, bool, bool, bool, bool)> = None;
        for (l, (n, a, f)) in layout.into_iter().enumerate() {
            let (Some(n), Some(a), Some(f)) = (n, a, f) else { continue };
            let layer = &ls[l];
            let mut ar = vec![("norm_in".to_string(), Source::Tensor(layer.name(&n.0)))];
            ar.extend(a.roles.iter().map(|(role, r)| (role.to_string(), Source::Tensor(layer.name(r)))));
            ar.extend(n.1.iter().map(|x| ("norm_out".to_string(), Source::Tensor(layer.name(x)))));
            let mut fr = vec![("norm_in".to_string(), Source::Tensor(layer.name(&n.2)))];
            fr.extend(feed_roles(layer, &f));
            fr.extend(n.3.iter().map(|x| ("norm_out".to_string(), Source::Tensor(layer.name(x)))));
            let sandwich = n.1.is_some();
            let this = (a.kv, a.v_head, a.bias, a.o_bias, a.qk, a.sinks);
            if *first.get_or_insert(this) != this {
                self.layer_no(l, "a layer's attention of other heads, widths, biases or norms than the first layer's: not in the class".into());
            }
            if attention_bias.is_some_and(|b| b != a.bias) {
                let has = if a.bias { "biases" } else { "none" };
                self.layer_no(l, format!("attention_bias says {}, and the attention has {has}", !a.bias));
            }
            if qk_said.is_some_and(|q| q != a.qk) {
                let has = if a.qk { "q and k norms" } else { "none" };
                self.layer_no(l, format!("use_qk_norm says {}, and the attention has {has}", !a.qk));
            }
            let at = Attn {
                heads,
                kv_heads: a.kv,
                head_dim: hd,
                v_head_dim: a.v_head,
                window: windows[l],
                sinks: a.sinks,
                rope: Some(ropes[l].clone()),
                q_norm: a.qk.then(|| Norm::rms(eps)),
                k_norm: a.qk.then(|| Norm::rms(eps)),
                v_norm: None,
                gate: None,
                softcap: None,
                bias: a.bias,
                scale: (hd as f32).powf(-0.5),
                k_eq_v: false,
                indexer: None,
                rounding: AttnRounding::FlashTable,
                kv_from: None,
                v_scale: 1.0,
                q_pos_scale: None,
                v_res: false,
                q_chan: None,
                gate_scale: None,
                o_norm: None,
                rel: None,
                log_scale: None,
                conv: None,
                clip: None,
                kv_dyn: false,
                token_sinks: false,
                kv_in: false,
                prompt_kept: false,
            };
            let norm_out = sandwich.then(|| Norm::rms(eps));
            blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(at)), norm_out, residual: Residual::Add });
            roles.push(ar);
            let body = match &f {
                Feed::Dense(_, inter, gated) => {
                    if mlp_bias == Some(true) {
                        self.layer_no(l, "mlp_bias says true, and the MLP has no biases".into());
                    }
                    if let Some(i) = moe_said.dense_width.filter(|i| i != inter) {
                        self.layer_no(l, format!("intermediate_size says {i}, and the MLP is {inter} wide"));
                    }
                    Ffn::Mlp(Mlp { act, gated: *gated, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None })
                }
                Feed::Moe { experts, stacked, shared, .. } => {
                    if *stacked {
                        self.taken.insert(TAKEN_STACKED);
                    }
                    let router = Router {
                        score: moe_said.score,
                        logit_scale: 1.0,
                        bias: false,
                        groups: None,
                        top_k: moe_said.top_k,
                        renorm: moe_said.renorm,
                        scale: moe_said.scale,
                        hash: false,
                        routers: 1,
                        expert_scale: false,
                        bias_on_logits: false,
                        groups_zero: false,
                        learned_scale: false,
                        rounded: false,
                    };
                    Ffn::Moe(Moe {
                        router,
                        experts: *experts,
                        expert: Mlp::gated(act),
                        shared: shared.as_ref().map(|_| Mlp::gated(act)),
                        shared_gate: shared.as_ref().is_some_and(|s| s.2),
                        latent: None,
                        shared_average: false,
                        experts_from: None,
                        zero_experts: 0,
                        input_of: None,
                        sink: 0,
                        conv: None,
                        out_norm: None,
                    })
                }
            };
            blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(body), norm_out, residual: Residual::Add });
            roles.push(fr);
        }
        if blocks.len() != 2 * layers || !self.no.is_empty() || !self.by_layer.is_empty() {
            return None;
        }
        let shapes: BTreeMap<String, Vec<usize>> = self.claimed.iter().map(|n| (n.clone(), t[n].1.clone())).collect();
        self.taken.extend([TAKEN_ROTARY, TAKEN_NORM, TAKEN_SCALE]);
        if windows.iter().any(Option::is_some) {
            self.taken.insert(TAKEN_WINDOW);
        }
        if any_moe && moe_said.score_taken {
            self.taken.insert(TAKEN_SOFTMAX);
        }
        // (the model's rotary, for kinds that set none: the full layers' where they are typed, else the first layer's)
        let model_rope = ropes.full.clone().or_else(|| ropes.first().cloned());
        let desc = ModelDesc {
            hidden: d,
            vocab,
            embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
            blocks,
            final_norm: Norm::rms(eps),
            head: Head {
                tied,
                softcap: None,
                scale: 1.0,
                collapse: Collapse::None,
                rounding: Rounding::F32,
                correction: false,
                vocab_scale: None,
                masked: None,
            },
            mtp: Vec::new(),
            vision: None,
            rope: model_rope,
        };
        Some(Described {
            desc,
            embed,
            final_norm,
            head,
            blocks: roles,
            extra: Vec::new(),
            mtp_layers: 0,
            scales: Default::default(),
            fp8_block: None,
            shapes,
            convention: CONVENTION,
            unread: Vec::new(),
            mtp: Vec::new(),
            vision: None,
            tower: None,
            audio: None,
            looped: None,
        })
    }

    /// A key that restates what the tensors say (true or false), held to them by the caller.
    fn flag(&mut self, key: &str) -> Option<bool> {
        match self.k.raw(key) {
            None => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(v) => {
                self.no.push(format!("{key} = {v}: not true or false"));
                None
            }
        }
    }

    /// The norms' epsilon: every norm of the checkpoint an RMS norm with a weight and no bias (`rms_norm_eps`).
    fn eps(&mut self, ls: &[Layer]) -> Option<f32> {
        let biased = ls.iter().flat_map(|l| l.rest.keys()).any(|r| r.ends_with("norm.bias") || r.ends_with("layernorm.bias"));
        if biased {
            self.no.push("norms with a bias (LayerNorm): not in the class this reading takes".into());
        }
        for key in ["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"] {
            if self.k.raw(key).is_some() {
                self.no.push(format!("{key}: a LayerNorm's epsilon, where this reading takes RMS norms (rms_norm_eps)"));
            }
        }
        match self.k.opt_f64("rms_norm_eps") {
            Ok(Some(e)) => Some(e as f32),
            Ok(None) => {
                self.no.push("rms_norm_eps: the config does not say the norms' epsilon".into());
                None
            }
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        }
    }

    /// `layer_types`, where the config lists them: each "full_attention" or "sliding_attention".
    fn layer_types(&mut self, layers: usize) -> Option<Vec<String>> {
        let v = self.k.raw("layer_types")?;
        let Some(a) = v.as_array() else {
            self.no.push(format!("layer_types = {v}: not a list"));
            return None;
        };
        if a.len() != layers {
            self.no.push(format!("layer_types lists {} layers of {layers}", a.len()));
            return None;
        }
        let mut out = Vec::new();
        for (l, x) in a.iter().enumerate() {
            match x.as_str() {
                Some(s @ ("full_attention" | "sliding_attention")) => out.push(s.to_string()),
                _ => {
                    self.no.push(format!("layer_types[{l}] = {x}: a layer of another kind than an attention over the whole context or a window"));
                    return None;
                }
            }
        }
        Some(out)
    }

    /// Each layer's window: none, or `sliding_window` on the layers `layer_types` names sliding. A window the config does not place is refused.
    fn windows(&mut self, types: &Option<Vec<String>>, layers: usize) -> Option<Vec<Option<usize>>> {
        let window = match self.k.opt_usize("sliding_window") {
            Ok(w) => w,
            Err(e) => {
                self.no.push(e.msg);
                return None;
            }
        };
        let on = self.flag("use_sliding_window");
        // (an earlier class's key that places windows by layer number: read where nothing else places them, and then refused)
        let max_window_layers = self.k.raw("max_window_layers").is_some();
        let sliding: Vec<bool> = types.as_ref().map_or(vec![false; layers], |t| t.iter().map(|s| s == "sliding_attention").collect());
        let any = sliding.iter().any(|s| *s);
        if on == Some(false) {
            if any {
                self.no.push("use_sliding_window is false and layer_types names sliding layers: whether they are windowed, the readers differ".into());
                return None;
            }
            return Some(vec![None; layers]);
        }
        match (window, types.is_some(), any) {
            (_, true, false) | (None, false, _) => Some(vec![None; layers]),
            (Some(w), true, true) => Some(sliding.iter().map(|s| s.then_some(w)).collect()),
            (None, true, true) => {
                self.no.push("layer_types names sliding layers and sliding_window is not said".into());
                None
            }
            (Some(_), false, _) => {
                let how = if max_window_layers { "no layer_types (max_window_layers is an earlier class's placing)" } else { "no layer_types" };
                self.no.push(format!("sliding_window is said and {how}: which layers are windowed, the readers differ"));
                None
            }
        }
    }

    /// Each layer's rotary (`Ropes`), from the config's keys as transformers' config classes make them: one rotary, or one a layer type.
    fn ropes(&mut self, types: &Option<Vec<String>>, layers: usize, hd: usize) -> Option<Ropes> {
        let tc = &self.c.text;
        let given = |key: &str| tc.get(key).filter(|v| !v.is_null());
        for key in ["rope_parameters", "rope_scaling", "rope_theta", "partial_rotary_factor"] {
            self.k.raw(key);
        }
        let max_pos = self.k.opt_usize("max_position_embeddings").ok().flatten();
        let what = what_of(self.c).to_string();
        let params = given("rope_parameters").and_then(Value::as_object).filter(|o| !o.is_empty());
        let typed = params.is_some_and(|o| o.values().all(Value::is_object));
        if typed {
            let o = params.cloned().unwrap_or_default();
            if let Some(other) = o.keys().find(|t| !matches!(t.as_str(), "full_attention" | "sliding_attention")) {
                self.no.push(format!("rope_parameters.{other}: not a layer type (full_attention, sliding_attention)"));
                return None;
            }
            if ["rope_scaling", "rope_theta", "partial_rotary_factor"].iter().any(|k| given(k).is_some()) {
                self.no.push(
                    "rope_theta, rope_scaling or partial_rotary_factor beside rope_parameters of each layer type: which a layer takes, the readers differ"
                        .into(),
                );
                return None;
            }
            let of = |r: &mut Self, ty: &str| -> Option<Rope> {
                let m = o.get(ty).and_then(Value::as_object)?;
                match rope(m, hd, max_pos, &format!("{what} rope_parameters.{ty}")) {
                    Ok(x) => Some(x),
                    Err(e) => {
                        r.no.push(e.msg);
                        None
                    }
                }
            };
            let (full, sliding) = (of(self, "full_attention"), of(self, "sliding_attention"));
            let each: Vec<String> = types.clone().unwrap_or_else(|| vec!["full_attention".into(); layers]);
            let mut v = Vec::new();
            for (l, ty) in each.iter().enumerate() {
                match if ty == "full_attention" { &full } else { &sliding } {
                    Some(r) => v.push(r.clone()),
                    None => {
                        self.no.push(format!("layer {l} is {ty} and rope_parameters has no {ty}"));
                        return None;
                    }
                }
            }
            return Some(Ropes { each: v, full, uniform: None });
        }
        // (one rotary: transformers' standardization of `rope_scaling`, `rope_parameters`, `rope_theta` and `partial_rotary_factor`; its base must be said)
        let theta_in = |key: &str| given(key).and_then(Value::as_object).and_then(|o| o.get("rope_theta")).filter(|v| !v.is_null()).and_then(Value::as_f64);
        let thetas: Vec<f64> =
            [theta_in("rope_scaling"), theta_in("rope_parameters"), given("rope_theta").and_then(Value::as_f64)].into_iter().flatten().collect();
        if thetas.is_empty() {
            self.no.push("the rotary's base: the config names none (rope_theta), and the readers' defaults differ".into());
            return None;
        }
        if thetas.windows(2).any(|w| w[0] != w[1]) {
            self.no.push(format!("the rotary's base is said twice, differently ({thetas:?})"));
            return None;
        }
        match rope(&standard_rope(tc, None), hd, max_pos, &format!("{what} rope")) {
            Ok(r) => Some(Ropes { each: Vec::new(), full: None, uniform: Some(r) }),
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        }
    }

    /// Layer `l`'s norms: (before the attention, after it, before the feed-forward, after it), each its name under the layer; a sandwich has all four,
    /// a pre-norm layer the two before.
    fn norms(&mut self, l: usize, layer: &Layer, d: usize) -> Option<(String, Option<String>, String, Option<String>)> {
        let has = |names: &[&str]| -> Vec<String> { names.iter().map(|n| format!("{n}.weight")).filter(|n| layer.rest.contains_key(n.as_str())).collect() };
        let (ba, mut aa, mut bf, af) = (has(BEFORE_ATTN), has(AFTER_ATTN), has(BEFORE_FFN), has(AFTER_FFN));
        let post = has(&["post_attention_layernorm"]);
        if bf.is_empty() {
            bf = post;
        } else {
            aa.extend(post);
        }
        let one = |v: &[String]| (v.len() == 1).then(|| v[0].clone());
        let all: Vec<&String> = ba.iter().chain(&aa).chain(&bf).chain(&af).collect();
        for n in &all {
            if layer.shape(n) != Some(&[d][..]) {
                self.layer_no(l, format!("{n}: {:?}, where the hidden width is {d}", layer.shape(n).unwrap_or(&[])));
                return None;
            }
        }
        match (one(&ba), &aa[..], one(&bf), &af[..]) {
            (Some(a), [], Some(f), []) => Some((a, None, f, None)),
            (Some(a), [x], Some(f), [y]) => Some((a, Some(x.clone()), f, Some(y.clone()))),
            _ => {
                let said: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
                self.layer_no(l, format!("norms {said:?}: not a norm before each part (and one after each, a sandwich)"));
                None
            }
        }
    }

    /// Layer `l`'s attention, its numbers held to the config's.
    fn attention(&mut self, l: usize, layer: &Layer, d: usize, heads: usize, hd: usize, kv_said: usize) -> Option<Attention> {
        let modules: Vec<&str> = layer.rest.keys().filter_map(|r| r.strip_suffix(".q_proj.weight")).collect();
        let m = match modules[..] {
            [m] => m.to_string(),
            [] => {
                self.layer_no(l, "no attention of q, k, v and o products (q_proj)".into());
                return None;
            }
            _ => {
                self.layer_no(l, format!("several attentions ({})", modules.join(", ")));
                return None;
            }
        };
        let mat = |r: &str| -> Option<(usize, usize)> {
            match layer.shape(&format!("{m}.{r}")) {
                Some(&[a, b]) => Some((a, b)),
                _ => None,
            }
        };
        let (Some(q), Some(k), Some(v), Some(o)) = (mat("q_proj.weight"), mat("k_proj.weight"), mat("v_proj.weight"), mat("o_proj.weight")) else {
            self.layer_no(l, format!("{m}: not q_proj, k_proj, v_proj and o_proj matrices"));
            return None;
        };
        if q != (heads * hd, d) {
            self.layer_no(l, format!("{m}.q_proj: [{}, {}], where {heads} heads of {hd} over a hidden width of {d} make [{}, {d}]", q.0, q.1, heads * hd));
            return None;
        }
        if k.1 != d || k.0 % hd != 0 || k.0 / hd != kv_said || heads % kv_said != 0 {
            self.layer_no(l, format!("{m}.k_proj: [{}, {}], where {kv_said} key-value heads of {hd} make [{}, {d}]", k.0, k.1, kv_said * hd));
            return None;
        }
        if v.1 != d || v.0 % kv_said != 0 || o != (d, heads * (v.0 / kv_said)) {
            self.layer_no(l, format!("{m}.v_proj [{}, {}] and o_proj [{}, {}]: not values of {kv_said} heads read back by {heads}", v.0, v.1, o.0, o.1));
            return None;
        }
        let v_head = v.0 / kv_said;
        let vec_of = |r: &str, n: usize| layer.shape(&format!("{m}.{r}")).map(|s| s == [n]);
        let mut roles: Vec<(&'static str, String)> = Vec::new();
        let biases = [vec_of("q_proj.bias", q.0), vec_of("k_proj.bias", k.0), vec_of("v_proj.bias", v.0)];
        let bias = match biases {
            [None, None, None] => false,
            [Some(true), Some(true), Some(true)] => true,
            _ => {
                self.layer_no(l, format!("{m}: biases on some of q, k and v, or not of their widths"));
                return None;
            }
        };
        let o_bias = match vec_of("o_proj.bias", d) {
            None => false,
            Some(true) => true,
            Some(false) => {
                self.layer_no(l, format!("{m}.o_proj.bias: not of the hidden width"));
                return None;
            }
        };
        for (role, r, on) in [("q", "q_proj.weight", true), ("q_bias", "q_proj.bias", bias), ("k", "k_proj.weight", true), ("k_bias", "k_proj.bias", bias)]
            .into_iter()
            .chain([("v", "v_proj.weight", true), ("v_bias", "v_proj.bias", bias), ("o", "o_proj.weight", true), ("o_bias", "o_proj.bias", o_bias)])
        {
            if on {
                roles.push((role, format!("{m}.{r}")));
            }
        }
        // (queries and keys normed a head: both, each of a head's width)
        let qk = match (vec_of("q_norm.weight", hd), vec_of("k_norm.weight", hd)) {
            (None, None) => false,
            (Some(true), Some(true)) => {
                roles.push(("q_norm", format!("{m}.q_norm.weight")));
                roles.push(("k_norm", format!("{m}.k_norm.weight")));
                true
            }
            _ => {
                self.layer_no(l, format!("{m}: q and k norms not both of a head's width ({hd}): a norm of another span"));
                return None;
            }
        };
        let sinks = match vec_of("sinks", heads) {
            None => false,
            Some(true) => {
                roles.push(("sinks", format!("{m}.sinks")));
                true
            }
            Some(false) => {
                self.layer_no(l, format!("{m}.sinks: not one a head"));
                return None;
            }
        };
        Some(Attention { kv: kv_said, v_head, bias, o_bias, qk, sinks, roles })
    }

    /// Layer `l`'s feed-forward by its tensors (None where it has none the class takes: said).
    fn feed(&mut self, l: usize, layer: &Layer, d: usize) -> Option<Feed> {
        let mat = |r: &str| -> Option<(usize, usize)> {
            match layer.shape(r) {
                Some(&[a, b]) => Some((a, b)),
                _ => None,
            }
        };
        // (a mixture of experts: a router `M.gate.weight` beside experts under `M.experts.`)
        let routers: Vec<&str> = layer
            .rest
            .keys()
            .filter_map(|r| r.strip_suffix(".gate.weight"))
            .filter(|m| layer.rest.keys().any(|r| r.starts_with(&format!("{m}.experts."))))
            .collect();
        if let [m] = routers[..] {
            let Some((e, rd)) = mat(&format!("{m}.gate.weight")) else {
                self.layer_no(l, format!("{m}.gate: not a matrix"));
                return None;
            };
            if rd != d || e < 2 {
                self.layer_no(l, format!("{m}.gate: [{e}, {rd}], not a router of experts over the hidden width {d}"));
                return None;
            }
            let stacked = layer.rest.contains_key(format!("{m}.experts.gate_up_proj").as_str());
            let width = if stacked {
                match (layer.shape(&format!("{m}.experts.gate_up_proj")), layer.shape(&format!("{m}.experts.down_proj"))) {
                    (Some(&[n, gu, c]), Some(&[n2, c2, w])) if n == e && n2 == e && c == d && c2 == d && gu == 2 * w => w,
                    _ => {
                        self.layer_no(l, format!("{m}.experts: gate_up_proj and down_proj not [{e}, 2 width, {d}] and [{e}, {d}, width]"));
                        return None;
                    }
                }
            } else {
                let first = mat(&format!("{m}.experts.0.gate_proj.weight"));
                let Some((w, _)) = first else {
                    self.layer_no(l, format!("{m}.experts.0: no gate_proj (each expert a gated MLP)"));
                    return None;
                };
                for x in 0..e {
                    let ok = mat(&format!("{m}.experts.{x}.gate_proj.weight")) == Some((w, d))
                        && mat(&format!("{m}.experts.{x}.up_proj.weight")) == Some((w, d))
                        && mat(&format!("{m}.experts.{x}.down_proj.weight")) == Some((d, w));
                    if !ok {
                        self.layer_no(l, format!("{m}.experts.{x}: not gate_proj, up_proj [{w}, {d}] and down_proj [{d}, {w}] as expert 0's"));
                        return None;
                    }
                }
                w
            };
            // (a shared expert beside them, with its gate where it has one)
            let mut shared = None;
            for s in ["shared_expert", "shared_experts"] {
                let at = format!("{m}.{s}");
                if let (Some((sw, sd)), Some(u), Some(dn)) =
                    (mat(&format!("{at}.gate_proj.weight")), mat(&format!("{at}.up_proj.weight")), mat(&format!("{at}.down_proj.weight")))
                {
                    if sd != d || u != (sw, d) || dn != (d, sw) {
                        self.layer_no(l, format!("{at}: not a gated MLP over the hidden width"));
                        return None;
                    }
                    let gate = match layer.shape(&format!("{m}.shared_expert_gate.weight")) {
                        None => false,
                        Some(s) if s == [1, d] => true,
                        Some(s) => {
                            self.layer_no(l, format!("{m}.shared_expert_gate: {s:?}, not [1, {d}]"));
                            return None;
                        }
                    };
                    shared = Some((at, sw, gate));
                }
            }
            return Some(Feed::Moe { at: m.to_string(), experts: e, width, stacked, shared });
        }
        if routers.len() > 1 {
            self.layer_no(l, format!("several routers ({})", routers.join(", ")));
            return None;
        }
        // (an MLP: `M.down_proj` with `M.up_proj`, and `M.gate_proj` where it is gated)
        let mlps: Vec<&str> = layer.rest.keys().filter_map(|r| r.strip_suffix(".down_proj.weight")).collect();
        let [m] = mlps[..] else {
            self.layer_no(l, if mlps.is_empty() { "no feed-forward of the class (down_proj)".into() } else { format!("several MLPs ({})", mlps.join(", ")) });
            return None;
        };
        let (Some((dd, i)), Some(up)) = (mat(&format!("{m}.down_proj.weight")), mat(&format!("{m}.up_proj.weight"))) else {
            self.layer_no(l, format!("{m}: down_proj without up_proj"));
            return None;
        };
        let gate = mat(&format!("{m}.gate_proj.weight"));
        if dd != d || up != (i, d) || gate.is_some_and(|g| g != (i, d)) {
            self.layer_no(l, format!("{m}: not an MLP of width {i} over the hidden width {d}"));
            return None;
        }
        Some(Feed::Dense(m.to_string(), i, gate.is_some()))
    }

    /// The experts' keys held to the tensors: their count, their width, which layers have them.
    fn experts_keys(&mut self, feeds: &[Option<&Feed>]) {
        let moe: Vec<(usize, usize, usize)> = feeds
            .iter()
            .enumerate()
            .filter_map(|(l, f)| if let Some(Feed::Moe { experts, width, .. }) = f { Some((l, *experts, *width)) } else { None })
            .collect();
        let sparse: Vec<bool> = feeds.iter().map(|f| matches!(f, Some(Feed::Moe { .. }))).collect();
        let counted: Vec<(&str, usize)> = ["num_experts", "num_local_experts", "n_routed_experts"]
            .iter()
            .filter_map(|k| match self.k.opt_usize(k) {
                Ok(n) => n.map(|n| (*k, n)),
                Err(e) => {
                    self.no.push(e.msg);
                    None
                }
            })
            .collect();
        for &(l, e, w) in &moe {
            if !counted.iter().any(|(_, n)| *n == e) {
                self.layer_no(
                    l,
                    format!("{e} experts, where the config counts {}", if counted.is_empty() { "none".to_string() } else { format!("{counted:?}") }),
                );
            }
            if let Ok(Some(said)) = self.k.opt_usize("moe_intermediate_size") {
                if said != w {
                    self.layer_no(l, format!("experts of width {w}, where moe_intermediate_size says {said}"));
                }
            }
        }
        if moe.is_empty() && counted.iter().any(|(_, n)| *n > 0) {
            self.no.push(format!("the config counts experts ({counted:?}) and the checkpoint has none"));
        }
        // (which layers are sparse, where the config says it: transformers' `mlp_only_layers` and `decoder_sparse_step` of Qwen's MoE classes, or a list a
        // layer, held to the tensors)
        let only: Option<Vec<usize>> =
            self.k.raw("mlp_only_layers").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect());
        let step = self.k.opt_usize("decoder_sparse_step").ok().flatten();
        if only.is_some() || step.is_some() {
            let step = step.unwrap_or(1).max(1);
            let has = !moe.is_empty() || counted.iter().any(|(_, n)| *n > 0);
            for (l, s) in sparse.iter().enumerate() {
                let want = has && !only.as_ref().is_some_and(|o| o.contains(&l)) && (l + 1) % step == 0;
                if want != *s {
                    self.layer_no(l, format!("mlp_only_layers and decoder_sparse_step make it {}, the checkpoint {}", word(want), word(*s)));
                }
            }
        }
        if let Some(v) = self.k.raw("mlp_layer_types") {
            match v.as_array().filter(|a| a.len() == sparse.len()) {
                Some(a) => {
                    for (l, (x, s)) in a.iter().zip(&sparse).enumerate() {
                        let want = match x.as_str() {
                            Some("sparse") => true,
                            Some("dense") => false,
                            _ => {
                                self.no.push(format!("mlp_layer_types[{l}] = {x}: not sparse or dense"));
                                continue;
                            }
                        };
                        if want != *s {
                            self.layer_no(l, format!("mlp_layer_types makes it {}, the checkpoint {}", word(want), word(*s)));
                        }
                    }
                }
                None => self.no.push(format!("mlp_layer_types = {v}: not a list a layer")),
            }
        }
        fn word(sparse: bool) -> &'static str {
            if sparse {
                "experts"
            } else {
                "an MLP"
            }
        }
    }

    /// The routers' options and the dense MLPs' width, from the config.
    fn moe(&mut self, feeds: &[Option<&Feed>]) -> MoeSaid {
        let any = feeds.iter().flatten().any(|f| matches!(f, Feed::Moe { .. }));
        let mut s = MoeSaid { top_k: 0, renorm: true, score: RouterScore::Softmax, score_taken: false, scale: 1.0, dense_width: None };
        s.dense_width = match self.k.opt_usize("intermediate_size") {
            Ok(w) => w,
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        };
        if let Ok(Some(w)) = self.k.opt_usize("shared_expert_intermediate_size") {
            for f in feeds.iter().flatten() {
                if let Feed::Moe { shared: Some((at, sw, _)), .. } = f {
                    if *sw != w {
                        self.no.push(format!("{at}: {sw} wide, where shared_expert_intermediate_size says {w}"));
                        break;
                    }
                }
            }
        }
        let top = ["num_experts_per_tok", "num_experts_per_token"].iter().find_map(|k| self.k.opt_usize(k).ok().flatten());
        let renorm = self.flag("norm_topk_prob");
        let score = self.k.str("scoring_func").ok().flatten();
        let scale = self.k.opt_f64("routed_scaling_factor").ok().flatten();
        if !any {
            return s;
        }
        match top {
            Some(k) if k > 0 => s.top_k = k,
            _ => self.no.push("num_experts_per_tok: the config does not say how many experts a token takes".into()),
        }
        s.renorm = match renorm {
            Some(r) => r,
            None if s.top_k == 1 => true,
            None => {
                self.no.push(
                    "norm_topk_prob: whether the chosen experts' weights are divided by their sum, the config does not say and the readers' defaults differ"
                        .into(),
                );
                true
            }
        };
        s.score = match score {
            None => {
                s.score_taken = true;
                RouterScore::Softmax
            }
            Some("softmax") => RouterScore::Softmax,
            Some("sigmoid") => RouterScore::Sigmoid,
            Some(x) => {
                self.no.push(format!("scoring_func = {x}: a router score this reading does not take"));
                RouterScore::Softmax
            }
        };
        s.scale = scale.unwrap_or(1.0) as f32;
        s
    }
}

/// A layer's attention as its tensors make it: its key-value heads, a value head's width, biases, q and k norms, sinks, and its roles' tensors under the
/// layer (in the order of `names::part::ATTN`).
struct Attention {
    kv: usize,
    v_head: usize,
    bias: bool,
    o_bias: bool,
    qk: bool,
    sinks: bool,
    roles: Vec<(&'static str, String)>,
}

/// The routers' options as the config says them, and the dense MLPs' width it says.
struct MoeSaid {
    top_k: usize,
    renorm: bool,
    score: RouterScore,
    /// The score is the softmax because the config names none (`TAKEN_SOFTMAX`).
    score_taken: bool,
    scale: f32,
    dense_width: Option<usize>,
}

/// Each layer's rotary: one for every layer (`uniform`), or one a layer type (`each`, with the full layers' as `full`).
struct Ropes {
    each: Vec<Rope>,
    full: Option<Rope>,
    uniform: Option<Rope>,
}

impl Ropes {
    fn first(&self) -> Option<&Rope> {
        self.uniform.as_ref().or(self.each.first())
    }
}

impl std::ops::Index<usize> for Ropes {
    type Output = Rope;
    fn index(&self, l: usize) -> &Rope {
        self.uniform.as_ref().unwrap_or_else(|| &self.each[l])
    }
}

/// A config with no description builder, given the tensors of its checkpoint: the reading of them (`recognise`); None where a builder takes the config
/// (or refuses it by name), which the files then do not change.
pub fn when_no_builder(c: &ModelConfig, t: &Tensors) -> Option<FromFiles> {
    no_builder(c).then(|| recognise(c, t))
}

/// Whether no description builder takes the config: its words are the refusal of a model type no builder has.
pub fn no_builder(c: &ModelConfig) -> bool {
    c.family().is_none() && super::describe::describe_config(c).is_err_and(|e| e.msg.contains("has no description builder yet"))
}

/// The config `v` with its type's names taken out (`model_type`, `architectures`, its text model's too): what the generic reading is given in the
/// checks that it, and not a builder, reads a model.
pub fn nameless(v: &Value) -> Value {
    let mut v = v.clone();
    let strip = |m: &mut Map<String, Value>| {
        m.insert("model_type".into(), Value::from("unnamed_for_the_generic_reading"));
        m.insert("architectures".into(), Value::from(vec![Value::from("UnnamedForCausalLM")]));
        m.remove("auto_map");
    };
    if let Some(m) = v.as_object_mut() {
        strip(m);
        for key in ["text_config", "llm_config"] {
            if let Some(t) = m.get_mut(key).and_then(Value::as_object_mut) {
                t.remove("model_type");
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small Qwen3-style dense model's config and tensors under the names of the Hugging Face layout.
    fn small(gated: bool, qk: bool) -> (Value, Tensors) {
        let cfg = serde_json::json!({
            "architectures": ["SomeNewForCausalLM"], "model_type": "some_new", "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96, "hidden_act": "silu", "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0, "tie_word_embeddings": false, "max_position_embeddings": 4096, "bos_token_id": 1
        });
        let mut rows: Vec<(String, Vec<usize>)> =
            vec![("model.embed_tokens.weight".into(), vec![100, 64]), ("model.norm.weight".into(), vec![64]), ("lm_head.weight".into(), vec![100, 64])];
        for l in 0..2 {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            rows.extend([
                (p("input_layernorm.weight"), vec![64]),
                (p("post_attention_layernorm.weight"), vec![64]),
                (p("self_attn.q_proj.weight"), vec![64, 64]),
                (p("self_attn.k_proj.weight"), vec![32, 64]),
                (p("self_attn.v_proj.weight"), vec![32, 64]),
                (p("self_attn.o_proj.weight"), vec![64, 64]),
                (p("mlp.up_proj.weight"), vec![96, 64]),
                (p("mlp.down_proj.weight"), vec![64, 96]),
            ]);
            if gated {
                rows.push((p("mlp.gate_proj.weight"), vec![96, 64]));
            }
            if qk {
                rows.extend([(p("self_attn.q_norm.weight"), vec![16]), (p("self_attn.k_norm.weight"), vec![16])]);
            }
        }
        (cfg, rows.into_iter().map(|(n, s)| (n, ("BF16".to_string(), s))).collect())
    }

    fn read(cfg: &Value, t: &Tensors) -> FromFiles {
        recognise(&ModelConfig::from_value(cfg).unwrap(), t)
    }

    fn refused(f: FromFiles) -> Vec<String> {
        match f {
            FromFiles::Refused(v) => v,
            FromFiles::Recognised(r) => panic!("recognised: {:?}", r.described.desc.blocks.len()),
        }
    }

    /// A dense model of the class is recognised: every tensor read, its attention's numbers the config's, its norms with its epsilon, and what it took said.
    #[test]
    fn a_dense_model_of_the_class_is_recognised() {
        let (cfg, t) = small(true, true);
        let FromFiles::Recognised(r) = read(&cfg, &t) else { panic!("{:?}", read(&cfg, &t)) };
        let d = &r.described;
        assert_eq!(d.names(), t.keys().cloned().collect::<BTreeSet<_>>());
        assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied), (4, 64, 100, false));
        let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[0].body else { panic!() };
        assert_eq!((a.heads, a.kv_heads, a.head_dim, a.window, a.bias), (4, 2, 16, None, false));
        assert_eq!(a.q_norm, Some(Norm::rms(1e-6)));
        assert_eq!(a.rope.as_ref().map(|r| (r.theta, r.dim)), Some((10000.0, 16)));
        assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(m)) if m.gated && m.act == Act::Silu));
        assert!(r.taken.iter().any(|t| t.contains("rotate_half")) && r.taken.iter().any(|t| t.contains("1 / sqrt(head width)")));
        for (n, s) in &d.shapes {
            assert_eq!(&t[n].1, s, "{n}");
        }
        d.check(&t.keys().cloned().collect(), true).unwrap();
    }

    /// A tensor no kind accounts for refuses the model, by its masked name, shape and count; so does a key not understood.
    #[test]
    fn an_unaccounted_tensor_or_key_is_named() {
        let (mut cfg, mut t) = small(true, false);
        for l in 0..2 {
            t.insert(format!("model.layers.{l}.self_attn.foo.weight"), ("BF16".into(), vec![8, 64]));
        }
        cfg["some_new_scale"] = serde_json::json!(2.0);
        let no = refused(read(&cfg, &t));
        assert!(no.contains(&"unrecognised: model.layers.N.self_attn.foo.weight [8, 64] x2".to_string()), "{no:?}");
        assert!(no.iter().any(|l| l.contains("config key some_new_scale is not understood")), "{no:?}");
    }

    /// An option no file settles refuses the model, saying what: an activation not named, a rotary base not said, a window not placed.
    #[test]
    fn an_undetermined_option_is_refused_by_what() {
        let (cfg, t) = small(true, false);
        for (key, val, words) in [
            ("hidden_act", Value::Null, "names no activation"),
            ("rope_theta", Value::Null, "the rotary's base"),
            ("sliding_window", serde_json::json!(128), "which layers are windowed"),
            ("rms_norm_eps", Value::Null, "the norms' epsilon"),
        ] {
            let mut c = cfg.clone();
            if val.is_null() {
                c.as_object_mut().unwrap().remove(key);
            } else {
                c[key] = val;
            }
            let no = refused(read(&c, &t));
            assert!(no.iter().any(|l| l.contains(words)), "{key}: {no:?}");
        }
    }

    /// A number the shapes disagree with is refused with both.
    #[test]
    fn a_number_a_shape_disagrees_with_is_refused() {
        let (mut cfg, t) = small(true, false);
        cfg["num_key_value_heads"] = serde_json::json!(4);
        let no = refused(read(&cfg, &t));
        assert!(no.iter().any(|l| l.contains("k_proj: [32, 64], where 4 key-value heads of 16 make [64, 64] (layers 0-1)")), "{no:?}");
    }

    /// A tied head: no lm_head and nothing said, or said tied; a config that says untied with no head is refused, and one that says tied with a head.
    #[test]
    fn the_head_is_its_own_matrix_or_the_embedding() {
        let (mut cfg, mut t) = small(true, false);
        t.remove("lm_head.weight");
        cfg.as_object_mut().unwrap().remove("tie_word_embeddings");
        assert!(matches!(read(&cfg, &t), FromFiles::Recognised(r) if r.described.desc.head.tied && r.described.head.is_none()));
        cfg["tie_word_embeddings"] = serde_json::json!(false);
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("no head")));
        let (mut cfg, t) = small(true, false);
        cfg["tie_word_embeddings"] = serde_json::json!(true);
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("the readers differ")));
    }

    /// A mixture of experts with a shared expert and its gate: the router's options the config's, every expert's matrices read.
    #[test]
    fn experts_with_a_shared_expert_are_recognised() {
        let (mut cfg, mut t) = small(true, true);
        cfg["num_experts"] = serde_json::json!(4);
        cfg["num_experts_per_tok"] = serde_json::json!(2);
        cfg["moe_intermediate_size"] = serde_json::json!(32);
        cfg["shared_expert_intermediate_size"] = serde_json::json!(48);
        cfg["norm_topk_prob"] = serde_json::json!(false);
        cfg["decoder_sparse_step"] = serde_json::json!(1);
        cfg["mlp_only_layers"] = serde_json::json!([0]);
        let l = 1;
        for m in ["gate", "up", "down"] {
            t.remove(&format!("model.layers.{l}.mlp.{m}_proj.weight"));
        }
        let mut add = |n: String, s: &[usize]| {
            t.insert(n, ("BF16".into(), s.to_vec()));
        };
        add(format!("model.layers.{l}.mlp.gate.weight"), &[4, 64]);
        for e in 0..4 {
            add(format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"), &[32, 64]);
            add(format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"), &[32, 64]);
            add(format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"), &[64, 32]);
        }
        for p in ["gate", "up"] {
            add(format!("model.layers.{l}.mlp.shared_expert.{p}_proj.weight"), &[48, 64]);
        }
        add(format!("model.layers.{l}.mlp.shared_expert.down_proj.weight"), &[64, 48]);
        add(format!("model.layers.{l}.mlp.shared_expert_gate.weight"), &[1, 64]);
        let FromFiles::Recognised(r) = read(&cfg, &t) else { panic!("{:?}", read(&cfg, &t)) };
        let d = &r.described;
        assert_eq!(d.names(), t.keys().cloned().collect::<BTreeSet<_>>());
        assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(_))));
        let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[3].body else { panic!() };
        assert_eq!((m.experts, m.router.top_k, m.router.renorm, m.router.score, m.shared_gate), (4, 2, false, RouterScore::Softmax, true));
        assert!(r.taken.iter().any(|t| t.contains("softmax")));
        // (a layer the config's keys make dense and the checkpoint sparse: refused)
        cfg["mlp_only_layers"] = serde_json::json!([0, 1]);
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("mlp_only_layers and decoder_sparse_step make it an MLP, the checkpoint experts (layer 1)")));
        // (no word on renormalization with more than one expert a token: refused)
        cfg["mlp_only_layers"] = serde_json::json!([0]);
        cfg.as_object_mut().unwrap().remove("norm_topk_prob");
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("norm_topk_prob")));
    }

    /// A layer's tensors are found by `layers.N.` at a name's start or after a dot, and not inside another word.
    #[test]
    fn a_layer_is_found_by_its_number() {
        assert_eq!(layer_of("model.layers.12.mlp.up_proj.weight"), Some(("model.", 12, "mlp.up_proj.weight")));
        assert_eq!(layer_of("layers.0.attn.wq"), Some(("", 0, "attn.wq")));
        assert_eq!(layer_of("model.sublayers.3.x"), None);
        assert_eq!(layer_of("model.vision.encoder.layers.2.fc.weight"), Some(("model.vision.encoder.", 2, "fc.weight")));
        assert_eq!(layers_said(&[3]), "layer 3");
        assert_eq!(layers_said(&[0, 1, 2]), "layers 0-2");
        assert_eq!(layers_said(&[1, 4]), "layers 1, 4");
    }

    /// The fixtures' files, each with the tensors the generic reading is given: a recorded header's (tests/fixtures/headers: the release's safetensors'
    /// headers), a small model's manifest's (tests/fixtures/*_tiny_manifest.json: the random model a case draws, the release's layout), else the written
    /// builder's own weight map at its shapes, where it gives a shape for every tensor it reads (a config with no recorded header). Each with its config.
    fn fixture_files() -> Vec<(String, Value, Option<Tensors>, bool)> {
        let tree = crate::addfamily::tree();
        let mut out = Vec::new();
        for (name, cfg) in crate::addfamily::fixture_configs(&tree).unwrap() {
            let (tensors, header) = match name.strip_prefix("headers/") {
                Some(f) => {
                    let h: Value = serde_json::from_str(&std::fs::read_to_string(tree.join("tests/fixtures/headers").join(f)).unwrap()).unwrap();
                    let t = of_table(&crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap()));
                    // (a checkpoint the engine decodes to 16 bits at load, an MLX release's: the tensors of the directory it is decoded into, whose
                    // config the fixture's is: `addfamily::fixture_configs`)
                    let stored: crate::quantized::Tensors =
                        t.iter().map(|(n, (d, shape))| (n.clone(), (d.clone(), shape.iter().map(|x| *x as u64).collect()))).collect();
                    let raw: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
                    let t = match crate::quantized::decoded(&raw, &stored) {
                        Some((_, d)) => d.into_iter().map(|(n, (d, shape))| (n, (d, shape.iter().map(|x| *x as usize).collect()))).collect(),
                        None => t,
                    };
                    (Some(t), true)
                }
                None => {
                    let own = super::super::describe::describe(&cfg).ok().filter(|d| d.names().iter().all(|n| d.shapes.contains_key(n)));
                    (own.map(|d| d.names().into_iter().map(|n| (n.clone(), ("BF16".to_string(), d.shapes[&n].clone()))).collect()), false)
                }
            };
            out.push((name, cfg, tensors, header));
        }
        let dir = tree.join("tests/fixtures");
        let mut manifests: Vec<String> =
            std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()?.file_name().into_string().ok()).filter(|f| f.ends_with("_tiny_manifest.json")).collect();
        manifests.sort();
        for f in manifests {
            let m: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(&f)).unwrap()).unwrap();
            let cfg: Value = match &m["config"] {
                Value::String(t) => serde_json::from_str(t).unwrap(),
                v => v.clone(),
            };
            let tensors = m["tensors"].as_array().map(|a| {
                a.iter()
                    .map(|e| {
                        let shape = e[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                        (e[0].as_str().unwrap().to_string(), (e[1].as_str().unwrap().to_string(), shape))
                    })
                    .collect()
            });
            out.push((format!("manifest/{f}"), cfg, tensors, true));
        }
        // the GGUF headers on record (tests/fixtures/gguf: a real file's metadata and tensor table): the config its row makes of the metadata, and the
        // release's tensors the file holds at their shapes, as a run of the file is given them
        let dir = tree.join("tests/fixtures/gguf");
        let mut ggufs: Vec<String> =
            std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()?.file_name().into_string().ok()).filter(|f| f.ends_with(".json")).collect();
        ggufs.sort();
        for f in ggufs {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(&f)).unwrap()).unwrap();
            let g = crate::gguf::Gguf::from_record(&v).unwrap();
            let (_, cfg, outs) = crate::gguf::read(&g, &|t| crate::gguf::Gguf::recorded_values(&v, &t.name)).unwrap_or_else(|e| panic!("gguf/{f}: {}", e.what));
            out.push((format!("gguf/{f}"), cfg, Some(of_table(&crate::sizes::Table::from_gguf(&outs))), true));
        }
        out
    }

    /// Where a written builder's description and the generic reading's of the same files part: the first of the description's parts that differs.
    fn parted(w: &Described, g: &Described) -> Option<String> {
        if w.desc.blocks.len() != g.desc.blocks.len() {
            return Some(format!("blocks: {} written, {} read", w.desc.blocks.len(), g.desc.blocks.len()));
        }
        if let Some(b) = (0..w.desc.blocks.len()).find(|&b| w.desc.blocks[b] != g.desc.blocks[b]) {
            return Some(format!("block {b}'s kind: {:?} written, {:?} read", w.desc.blocks[b], g.desc.blocks[b]));
        }
        let parts: [(&str, bool); 9] = [
            ("the embedding", w.desc.embed != g.desc.embed),
            ("the head", w.desc.head != g.desc.head),
            ("the final norm", w.desc.final_norm != g.desc.final_norm),
            ("the model's rotary", w.desc.rope != g.desc.rope),
            ("the draft layers", w.desc.mtp != g.desc.mtp || w.mtp_layers != g.mtp_layers),
            ("the vision tower", w.desc.vision != g.desc.vision || w.tower.is_some()),
            ("the looped depth", w.looped.is_some()),
            (
                "the weight map",
                (&w.embed, &w.final_norm, &w.head, &w.blocks, &w.extra, &w.scales) != (&g.embed, &g.final_norm, &g.head, &g.blocks, &g.extra, &g.scales),
            ),
            ("the shapes", w.shapes != g.shapes),
        ];
        parts.iter().find(|p| p.1).map(|p| p.0.to_string())
    }

    /// The generic reading against every written builder (#549, #617, #248), on the same files: each fixture's description by its family's builder and the
    /// generic reading's of its config with the type's names taken out (`nameless`), compared part by part. Each fixture's outcome is the table's: `equal`,
    /// `differs: PART` (the reading is wrong there, and why), `refused: WORDS` (the first thing that kept the reading from recognising it), or `no files` / `no
    /// builder` where there is nothing to compare. A change that alters an outcome fails here by the fixture's name. The count of equal ones is how much of the
    /// catalogue's files would load with no builder at all.
    #[test]
    fn the_generic_reading_against_every_written_builder() {
        let mut seen: Vec<(String, String)> = Vec::new();
        for (name, cfg, tensors, header) in fixture_files() {
            let Some(t) = tensors else {
                seen.push((name, "no files: the fixture lists no tensors, and its builder gives no shape for every tensor it reads".into()));
                continue;
            };
            let have: BTreeSet<String> = t.keys().cloned().collect();
            let written = if header { super::super::describe::describe_held(&cfg, &have) } else { super::super::describe::describe(&cfg) };
            let read = recognise(&ModelConfig::from_value(&nameless(&cfg)).unwrap(), &t);
            let outcome = match (written, read) {
                (Err(e), _) => format!("no builder: {}", e.msg.chars().take(100).collect::<String>()),
                (Ok(w), FromFiles::Recognised(g)) => match parted(&w, &g.described) {
                    None => "equal".to_string(),
                    Some(p) => format!("differs: {p}"),
                },
                (Ok(_), FromFiles::Refused(no)) => format!("refused: {}", no[0]),
            };
            seen.push((name, outcome));
        }
        let mut wrong = Vec::new();
        for (name, outcome) in &seen {
            match COMPARED.iter().find(|(n, ..)| n == name) {
                Some((_, want, _)) if outcome.starts_with(want) => {}
                Some((_, want, why)) => wrong.push(format!("{name}: {outcome}\n    the table says {want} ({why})")),
                // (a fixture added since, a recorded header or a small model's manifest: each has a row, its outcome's first words and why)
                None => wrong.push(format!(
                    "{name}: {outcome}\n    a fixture with no row in `COMPARED` (src/runtime/generic.rs): every config the tests hold has one, so add \
                     (\"{name}\", \"{}\", \"why\") to it, the outcome's first words and why the generic reading reads it so",
                    outcome.chars().take(60).collect::<String>()
                )),
            }
        }
        for (n, ..) in COMPARED.iter().filter(|(n, ..)| !seen.iter().any(|(s, _)| s == n)) {
            wrong.push(format!("{n}: in the table and no fixture"));
        }
        assert!(
            wrong.is_empty(),
            "{} of {} fixtures are not as the table `COMPARED` says (a new fixture needs a row there):\n{}",
            wrong.len(),
            seen.len(),
            wrong.join("\n")
        );
        let count = |w: &str| seen.iter().filter(|(_, o)| o.starts_with(w)).count();
        println!(
            "{} fixtures: {} equal, {} differ, {} refused, {} with no files to read, {} with no builder",
            seen.len(),
            count("equal"),
            count("differs"),
            count("refused"),
            count("no files"),
            count("no builder")
        );
    }

    /// Each fixture's outcome (`the_generic_reading_against_every_written_builder`): its name, how its outcome begins, and why.
    const COMPARED: &[(&str, &str, &str)] = &[
        ("apertus1p5_config.json", "refused: config keys output_vocab_size, post_norm", "the xIELU activation and a norm after each part: the family's own keys"),
        ("deepseek_v41_config.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("deepseek_v41_tiny_config.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("gemma4_12b_config.json", "refused: config keys attention_k_eq_v, enable_moe_block", "Gemma's own options: a scaled embedding, values that are the keys, soft-caps, per-layer inputs"),
        ("glm5_next_config.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("glm5_next_tiny_config.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("glm5_next_toy_config.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("glm_moe_dsa_config.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("glm_moe_dsa_toy_config.json", "refused: config keys ep_size, first_k_dense_replace", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("gguf/AliceAI-Foundation-80B-A3B-Base-BF16.json", "refused: config keys block_attn_res_block_size, linear_conv_kernel_dim", "the config AliceAI's GGUF row makes of the file's metadata: the Kimi delta attention and the depth mix, the family's own keys, as the release's header is"),
        ("gguf/Aion-1.0-Instruct-2.3B-BF16.json", "equal", "the config Aion's GGUF row makes of the file's metadata, and the release's tensors the file holds: every key the class's, as the release's header is"),
        ("gguf/Inkling-2-Mini-BF16.json", "refused: config keys model_max_length, unpadded_vocab_size", "the config Inkling 2's GGUF row makes of the file's metadata: relative-position logits, short convolutions, an L2 clip and looped layers, the family's own keys, as the release's header is"),
        ("gguf/LFM3-1.7B-BF16.json", "refused: config keys norm_eps, conv_L_cache, conv_bias", "the gated short convolution (conv_L_cache), a mixer the class does not take, as the release's header is"),
        ("gguf/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.json", "refused: config keys n_input_layers, n_recurrent_layers", "a looped middle and nGPT's normalized residual: the family's own keys, as the release's header is"),
        ("gguf/Qwen3.8-Flash-Next-BF16.json", "refused: config keys make_ngram_vocab_size_divisible_by, full_attention_interval", "the config Qwen 4's GGUF row makes of the file's metadata: Gated DeltaNet layers, residual streams, an indexer and the hashed n-gram embedding, kinds the class does not take, as the release's header is"),
        ("gguf/Qwen4-35B-A3B-BF16.json", "refused: config keys make_ngram_vocab_size_divisible_by, full_attention_interval", "the config Qwen 4's GGUF row makes of the file's metadata: Gated DeltaNet layers, residual streams, an indexer and the hashed n-gram embedding, kinds the class does not take, as the release's header is"),
        ("gguf/granite-4.2-3b-bf16.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers, which the GGUF's metadata holds as the release's config does"),
        ("headers/A.X-K2.json", "refused: config keys attention_output_gate, attn_gate_fused", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/Aion-1.0-Instruct-2.3B.json", "equal", "Qwen3-style attention (q and k normed a head), a rotary a layer type (yarn on the full layers, a window on the sliding ones), a gated MLP: every key the class's"),
        ("headers/Aion-1.0-Instruct-2.3B-NVFP4A16.json", "equal", "Aion in compressed-tensors' NVFP4, held as the 16-bit directory it decodes into: the release's keys, every one the class's"),
        ("headers/AliceAI-Foundation-80B-A3B-Base.json", "refused: config keys block_attn_res_block_size, kda_allow_negative_eigenvalues", "the Kimi delta attention and the latent attention, mixers the class does not take"),
        ("headers/Alpamayo2-Edge.json", "refused: tie_word_embeddings is false and the checkpoint holds no lm_h", "the head under the policy's own name (vlm.lm_head)"),
        ("headers/Alpamayo2-Super.json", "refused: tie_word_embeddings is false and the checkpoint holds no lm_h", "the head under the policy's own name (vlm.lm_head)"),
        ("headers/Beam-1.0-501B-A23B.json", "refused: config keys n_group, topk_group", "experts chosen in groups (n_group, topk_group) and a soft-capped head"),
        ("headers/Cosmos3-Edge.json", "refused: no attention of q, k, v and o products (q_proj) (layers 0-27)", "the attention under diffusers' names (to_q, to_k, to_v, to_out), which no attention of the class has"),
        ("headers/Cosmos3-Edge-NF4-bnb.json", "refused: no attention of q, k, v and o products (q_proj) (layers 0-27)", "Cosmos3-Edge in bitsandbytes' NF4, held as the 16-bit directory it decodes into: the attention under diffusers' names, as the release's"),
        ("headers/Cosmos3-Nano.json", "refused: no attention of q, k, v and o products (q_proj) (layers 0-35)", "the attention under diffusers' names (to_q, to_k, to_v, to_out), which no attention of the class has"),
        ("headers/DeepSeek-V4-Flash-0731.json", "refused: config keys expert_dtype, hc_eps", "compressed attention and residual streams, kinds the class does not take"),
        ("headers/DeepSeek-V4-Flash-DSpark.json", "refused: config keys expert_dtype, hc_eps", "compressed attention and residual streams, kinds the class does not take"),
        ("headers/DeepSeek-V4-Pro-DSpark.json", "refused: config keys expert_dtype, hc_eps", "compressed attention and residual streams, kinds the class does not take"),
        ("headers/Qwen4-35B-A3B.json", "refused: config keys full_attention_interval, hc_count", "Gated DeltaNet layers, residual streams, an indexer and the hashed n-gram embedding, kinds the class does not take"),
        ("headers/DeepSeek-V4.1-Flash-1017.json", "refused: config keys dspark_num_experts_per_tok, qk_rope_head_dim", "compressed attention and residual streams, kinds the class does not take"),
        ("headers/Domyn-Edge-Base.json", "refused: config keys position_layers, window_sizes", "a head width, a rotary and a window a layer under the family's own keys"),
        ("headers/ERNIE-5.5-Flash-Preview-BF16.json", "refused: config keys activation_situ_beta, activation_situ_linear_beta", "compressed attention and residual streams, kinds the class does not take"),
        ("headers/Ergo-bf16.json", "refused: config keys first_dense_intermediate_size, global_attention_every_n_layers", "a residual gate a channel and experts each normed: the family's own keys"),
        ("headers/Ergo-mxfp8.json", "refused: config keys first_dense_intermediate_size, global_attention_every_n_layers", "a residual gate a channel and experts each normed: the family's own keys"),
        (
            "headers/GLM-5.3-Flash.json",
            "refused: config keys first_k_dense_replace, hc_eps",
            "linear attention layers beside the latent attention (kv_lora_rank) with an indexer, and residual streams (hc_*): kinds the class does not take",
        ),
        ("headers/GLM-5.3.json", "refused: config keys ep_size, first_k_dense_replace", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/Hy4-flash.json", "refused: config keys bitwise_backward_align, compressed_indexer_candidate_topk", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/Hy4-preview.json", "refused: config keys bitwise_backward_align, enable_ihc", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/Inkling-2-Small-MXFP8.json", "refused: config keys model_max_length, d_rel", "relative-position logits, short convolutions and an L2 clip: the family's own keys"),
        ("headers/Inkling-2-Mini.json", "refused: config keys loop_config, model_max_length", "Inkling 2 Mini, its NVFP4 and MXFP8 stacks held as the 16-bit directory they decode into: its loop, relative-position logits, short convolutions and an L2 clip"),
        ("headers/Inkling-Small.json", "refused: config keys model_max_length, d_rel", "relative-position logits, short convolutions and an L2 clip: the family's own keys"),
        ("headers/Inkling.json", "refused: config keys model_max_length, d_rel", "relative-position logits, short convolutions and an L2 clip: the family's own keys"),
        ("headers/Intern-S2-Mobius.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("headers/Kimi-K3.1-Pro.json", "refused: config keys activation_situ_beta, activation_situ_linear_beta", "the Kimi delta attention and the latent attention, mixers the class does not take"),
        ("headers/Kimi-K3.json", "refused: config keys activation_situ_beta, activation_situ_linear_beta", "the Kimi delta attention and the latent attention, mixers the class does not take"),
        ("headers/Kolibri-1.json", "refused: config key head_dtype is not understood by the generic reading", "a head of its own type (head_dtype); the release's matrices are FP8 blocks"),
        ("headers/LFM3-1.7B.json", "refused: config keys conv_L_cache, conv_bias", "the gated short convolution (conv_L_cache), a mixer the class does not take"),
        ("headers/LFM3-VL-2B.json", "refused: config keys conv_L_cache, conv_bias", "the gated short convolution (conv_L_cache), a mixer the class does not take"),
        ("headers/Ling-3.2-air.json", "refused: config keys first_k_dense_replace, q_lora_rank", "the Kimi delta attention and the latent attention, mixers the class does not take"),
        ("headers/Ling-3.2-air-yarn.json", "refused: config keys first_k_dense_replace, q_lora_rank", "the Kimi delta attention and the latent attention, mixers the class does not take (the second header: the wrapper's YaRN extension, which the text model does not read)"),
        ("headers/LongCat-Flash-Chat.json", "refused: config keys ffn_hidden_size, expert_ffn_hidden_size", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/LongCat-Flash-Lite.json", "refused: config keys ffn_hidden_size, expert_ffn_hidden_size", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/Mellum2.1-12B-A2.5B-Instruct.json", "equal", "Qwen3-style attention, a rotary a layer type, and a layer's experts or MLP as mlp_layer_types says: every key the class's"),
        ("headers/MiMo-V2.6-Flash-RL.json", "refused: config keys add_full_attention_sink_bias, add_swa_attention_sink_bias", "sinks, a value scale and one stored q, k, v matrix: the family's own keys"),
        ("headers/MiniCPM-OCR-1.0.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("headers/MiniCPM-V-4.7-1B.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("headers/MiniCPM-V-4.7-35B-A3B.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("headers/MiniCPM5-2B-mlx-4Bit.json", "equal", "the plain dense kind (Llama's layout) in MLX's affine form, held as the 16-bit directory it decodes into: every key the class's"),
        ("headers/MiniMax-M3.1-Flash.json", "refused: config keys use_gemma_norm, attention_output_gate", "norms of one plus their weight (use_gemma_norm) and an output gate: the family's own keys"),
        ("headers/Mistral-Large-4-1T-A52B.json", "refused: config keys final_logit_softcapping, first_k_dense_replace", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/Muse-Glimmer-30B.json", "refused: config keys final_logit_softcapping, hidden_activation", "a soft-capped head, an output multiplier, norms of one plus their weight: the family's own keys"),
        (
            "headers/Muse-Spark-Open-816B-A42B.json",
            "refused: config keys final_logit_softcapping, layer_rope_the",
            "a soft-capped head, an output multiplier, gated residuals and experts in a latent: the family's own keys",
        ),
        ("headers/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.json", "refused: config keys vit_hidden_size, downsample_ratio", "the Nemotron omni wrapper (llm_config, a vision tower) over Mamba-2 layers"),
        ("headers/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.json", "refused: config keys chunk_size, conv_kernel", "Mamba-2 layers (hybrid_override_pattern), a mixer the class does not take"),
        ("headers/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.json", "refused: config keys vit_hidden_size, downsample_ratio", "the Nemotron omni wrapper (llm_config, a vision tower) over Mamba-2 layers"),
        ("headers/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.json", "refused: config keys ngpt_alpha_init, attention_output_gate_logit_scale_init", "nGPT's normalized residual and a looped middle: the family's own keys"),
        ("headers/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8.json", "refused: config keys attention_output_gate_logit_scale_init, n_input_layers", "Dory in compressed-tensors' MXFP8, held as the 16-bit directory it decodes into: nGPT's normalized residual and a looped middle, as the release's"),
        ("headers/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4.json", "refused: config keys ngpt_alpha_init, attention_output_gate_logit_scale_init", "Dory in ModelOpt's NVFP4, held as the 16-bit directory it decodes into: nGPT's normalized residual and a looped middle, as the release's"),
        ("headers/Nanbeige4.2-3B.json", "refused: config keys kv_channels, loop_loss_weights", "looped depth (num_loops): its layers are the class's, the loop is in no tensor"),
        ("headers/Nemotron-3.5-Rerank-1B-BF16.json", "refused: config keys llama_4_scaling, pooling", "Ministral 3's queries scaled by position (llama_4_scaling) and a retrieval release's pooling: the family's own keys"),
        ("headers/North-Micro-Vision-Instruct.json", "refused: config keys logit_scale, score_shift_a", "Cohere's parallel blocks and a logit scale"),
        ("headers/North-Mini-Code-1.0.json", "refused: config keys expert_selection_fn, first_k_dense_replace", "Cohere's parallel blocks and experts averaged with a shared one"),
        ("headers/Qwen3.8-2.4T-A95B.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        (
            "headers/Qwen3.8-Flash-Next.json",
            "refused: config keys full_attention_interval, hc_count",
            "Gated DeltaNet layers, residual streams, an indexer and the hashed n-gram embedding, kinds the class does not take",
        ),
        ("headers/Qwen3.8-27B.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("headers/Ripple-65B-Preview.json", "refused: config keys embed_scale, ffn_clamp_threshold", "a value residual and a clamped MLP: the family's own keys"),
        ("headers/Step-5-Preview.json", "refused: config keys sparse_config, att_impl_type", "attention groups of its own and a sparse indexer"),
        ("headers/Unlimited-OCR-2.json", "refused: config keys _ring_window, aux_loss_alpha", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/Unlimited-OCR.json", "refused: config keys candidate_resolutions, global_view_pos", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/dots3-note-prev.json", "refused: config keys apply_mla_qkv_lora_rescale, attention_gate_type", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("headers/flint.json", "refused: config keys no_rope_layer_indices, router_score_function", "layers with no rotary (no_rope_layer_indices), a sink a head under its own key and a router score of its own"),
        ("headers/gemma-4-12B-it.json", "refused: config keys attention_k_eq_v, enable_moe_block", "Gemma's own options: a scaled embedding, values that are the keys, soft-caps, per-layer inputs"),
        ("headers/granite-4.1-8b-llmon-preview.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-4.2-30b.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-4.2-3b.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-4.2-3b-MXFP4A16-GPTQ.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite 4.2 in compressed-tensors' MXFP4, held as the 16-bit directory it decodes into: Granite's multipliers, as the release's"),
        ("headers/granite-4.2-8b.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-docling-v2-2b.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-docling-v2-2b-FP8.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite Docling in compressed-tensors' FP8, held as the 16-bit directory it decodes into: Granite's multipliers, as the release's"),
        ("headers/granite-docling-v2-2b-W8A8-INT8.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite Docling in compressed-tensors' 8-bit integers, held as the 16-bit directory it decodes into: Granite's multipliers, as the release's"),
        ("headers/granite-docling-v2-500m.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-speech-5.0-2b.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-swash-2b.json", "refused: config keys embedding_multiplier, residual_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-swash-3b-a600m.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("headers/granite-vision-5.0-4b.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("manifest/alice_tiny_manifest.json", "refused: config keys block_attn_res_block_size, linear_conv_kernel_dim", "the Kimi delta attention and the latent attention, mixers the class does not take"),
        ("manifest/alpamayo2_edge_tiny_manifest.json", "refused: no feed-forward of the class (down_proj) (layers 0-3)", "Cosmos3-Edge's MLP of no gate under the release's own names"),
        ("manifest/alpamayo2_super_tiny_manifest.json", "refused: tie_word_embeddings is false and the checkpoint holds no lm_h", "the head under the policy's own name (vlm.lm_head)"),
        ("manifest/apertus_tiny_manifest.json", "refused: config keys output_vocab_size, post_norm", "the xIELU activation and a norm after each part: the family's own keys"),
        ("manifest/axk2_tiny_manifest.json", "refused: config keys attention_output_gate, attn_gate_fused", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/beam_tiny_manifest.json", "refused: config keys n_group, topk_group", "experts chosen in groups (n_group, topk_group) and a soft-capped head"),
        ("manifest/cohere2_moe_tiny_manifest.json", "refused: config keys expert_selection_fn, first_k_dense_replace", "Cohere's parallel blocks and experts averaged with a shared one"),
        ("manifest/cosmos3_edge_tiny_manifest.json", "refused: no attention of q, k, v and o products (q_proj) (layers 0-3)", "the attention under diffusers' names (to_q, to_k, to_v, to_out), which no attention of the class has"),
        ("manifest/cosmos3_nano_tiny_manifest.json", "refused: no attention of q, k, v and o products (q_proj) (layers 0-3)", "the attention under diffusers' names (to_q, to_k, to_v, to_out), which no attention of the class has"),
        ("manifest/dense_tiny_manifest.json", "equal", "the plain dense kind's case (Qwen3's layers): every key the class's"),
        ("manifest/domynedge_tiny_manifest.json", "refused: config keys head_sizes, position_layers", "a head width, a rotary and a window a layer under the family's own keys"),
        ("manifest/dory_tiny_manifest.json", "refused: config keys ngpt_alpha_init, attention_output_gate_logit_scale_init", "nGPT's normalized residual and a looped middle: the family's own keys"),
        ("manifest/dots3_tiny_manifest.json", "refused: config keys apply_mla_qkv_lora_rescale, attention_gate_type", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/ergo_tiny_manifest.json", "refused: config keys first_dense_intermediate_size, global_attention_every_n_layers", "a residual gate a channel and experts each normed: the family's own keys"),
        ("manifest/ernie_tiny_manifest.json", "refused: config keys activation_situ_beta, activation_situ_linear_beta", "compressed attention and residual streams, kinds the class does not take"),
        ("manifest/flint_tiny_manifest.json", "refused: config keys no_rope_layer_indices, router_score_function", "layers with no rotary (no_rope_layer_indices), a sink a head under its own key and a router score of its own"),
        ("manifest/glimmer_tiny_manifest.json", "refused: config keys final_logit_softcapping, hidden_activation", "a soft-capped head, an output multiplier, norms of one plus their weight: the family's own keys"),
        ("manifest/glm_looped_tiny_manifest.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("manifest/granite_docling_tiny_manifest.json", "refused: config keys num_mtp_layers, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("manifest/granite_moe_tiny_manifest.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("manifest/granite_speech_tiny_manifest.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("manifest/granite_swa_tiny_manifest.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("manifest/granite_tiny_manifest.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("manifest/granite_vision_tiny_manifest.json", "refused: config keys attention_multiplier, embedding_multiplier", "Granite's multipliers (the embedding's, the residual's, the scores', the logits'): they change the arithmetic, and no file of the class says them"),
        ("manifest/hunyuan_tiny_manifest.json", "refused: config keys qk_nope_head_dim, qk_rope_head_dim", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/hy4_tiny_manifest.json", "refused: config keys qk_nope_head_dim, qk_rope_head_dim", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/inkling2_mini_tiny_manifest.json", "refused: config keys loop_config, swa_num_attention_heads", "relative-position logits, short convolutions and an L2 clip: the family's own keys"),
        ("manifest/inkling2_tiny_manifest.json", "refused: config keys swa_num_attention_heads, swa_num_key_value_heads", "relative-position logits, short convolutions and an L2 clip: the family's own keys"),
        ("manifest/inkling_tiny_manifest.json", "refused: config keys unpadded_vocab_size, swa_num_attention_heads", "the Kimi delta attention and the latent attention, mixers the class does not take"),
        ("manifest/intern_tiny_manifest.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("manifest/kolibri_tiny_manifest.json", "refused: config key head_dtype is not understood by the generic reading", "a head of its own type (head_dtype); the release's matrices are FP8 blocks"),
        ("manifest/lfm3_tiny_manifest.json", "refused: config keys conv_L_cache, conv_bias", "the gated short convolution (conv_L_cache), a mixer the class does not take"),
        ("manifest/lfm3_vl_tiny_manifest.json", "refused: config keys conv_L_cache, conv_bias", "the gated short convolution (conv_L_cache), a mixer the class does not take"),
        ("manifest/ling_looped_tiny_manifest.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("manifest/ling_tiny_manifest.json", "refused: config keys short_conv_kernel_size, layer_group_size", "the Kimi delta attention and the latent attention, mixers the class does not take"),
        ("manifest/longcat_lite_tiny_manifest.json", "refused: config keys ffn_hidden_size, expert_ffn_hidden_size", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/longcat_tiny_manifest.json", "refused: config keys ffn_hidden_size, expert_ffn_hidden_size", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/mellum_tiny_manifest.json", "equal", "Qwen3-style attention, a rotary a layer type, and a layer's experts or MLP as mlp_layer_types says: every key the class's"),
        ("manifest/mimo_tiny_manifest.json", "refused: config keys add_full_attention_sink_bias, add_swa_attention_sink_bias", "sinks, a value scale and one stored q, k, v matrix: the family's own keys"),
        ("manifest/minicpm_tiny_manifest.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("manifest/minicpm_v_tiny_manifest.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("manifest/minimax_tiny_manifest.json", "refused: config keys attention_output_gate, dense_intermediate_size", "norms of one plus their weight (use_gemma_norm) and an output gate: the family's own keys"),
        ("manifest/mistral_tiny_manifest.json", "refused: config keys kv_lora_rank, qk_nope_head_dim", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/nanbeige_tiny_manifest.json", "refused: config keys kv_channels, loop_loss_weights", "looped depth (num_loops): its layers are the class's, the loop is in no tensor"),
        ("manifest/north_tiny_manifest.json", "refused: config keys logit_scale, pooling", "Cohere's parallel blocks and a logit scale"),
        ("manifest/qwen35_tiny_manifest.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("manifest/qwen35_wide_tiny_manifest.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("manifest/qwen4x_tiny_manifest.json", "refused: config keys linear_conv_kernel_dim, linear_key_head_dim", "Gated DeltaNet layers, gated residual streams and the hashed n-gram embedding"),
        ("manifest/ricursive_tiny_manifest.json", "refused: config keys embed_scale, ffn_clamp_threshold", "a value residual and a clamped MLP: the family's own keys"),
        ("manifest/step5_tiny_manifest.json", "refused: config keys sparse_config, att_impl_type", "attention groups of its own and a sparse indexer"),
        ("manifest/unlimited_ocr_2_tiny_manifest.json", "refused: config keys candidate_resolutions, global_view_pos", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("manifest/unlimited_ocr_tiny_manifest.json", "refused: config keys candidate_resolutions, global_view_pos", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("nemotron_bolt_config.json", "refused: config keys vit_hidden_size, downsample_ratio", "the Nemotron omni wrapper (llm_config, a vision tower) over Mamba-2 layers"),
        ("nemotron_h_config.json", "refused: config keys chunk_size, conv_kernel", "Mamba-2 layers (hybrid_override_pattern), a mixer the class does not take"),
        ("nemotron_h_moetoy_config.json", "refused: config keys chunk_size, conv_kernel", "Mamba-2 layers (hybrid_override_pattern), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.5-0.8B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.5-27B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.5-2B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.5-35B-A3B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.5-4B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.5-9B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.6-27B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.8-2.4T-A95B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35_configs.json:Qwen/Qwen3.8-27B", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen35moe_tiny_config.json", "refused: config keys attn_output_gate, full_attention_interval", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("qwen4x_config.json", "refused: config keys full_attention_interval, hc_count", "Gated DeltaNet layers, gated residual streams and the hashed n-gram embedding"),
        ("runtime/dsv4_model.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("runtime/gemma4_model.json", "refused: config keys attention_k_eq_v, enable_moe_block", "Gemma's own options: a scaled embedding, values that are the keys, soft-caps, per-layer inputs"),
        ("runtime/glm53_model.json", "refused: config keys first_k_dense_replace, index_head_dim", "the latent attention (kv_lora_rank) with an indexer, a mixer the class does not take"),
        ("runtime/glm53flash_model.json", "no files", "the fixture lists no tensors, and its builder gives no shape for every tensor it reads"),
        ("runtime/llama_model.json", "equal", "Llama's layers with the llama3 rotary: every key the class's"),
        ("runtime/qwen38_model.json", "refused: config keys linear_conv_kernel_dim, linear_key_head_dim", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
        ("runtime/qwen38_moe_model.json", "refused: config keys linear_conv_kernel_dim, linear_key_head_dim", "Gated DeltaNet layers (linear_*), a mixer the class does not take"),
    ];

    /// Why a config key the reading does not understand refuses the model: with the keys aside, the files of these families would be read as the class,
    /// and wrongly, each a part their builder reads from a key of its own that no tensor shows (Granite's attention multiplier, its first difference;
    /// Nanbeige's looped depth).
    #[test]
    fn keys_it_does_not_know_are_what_keeps_these_from_being_read_wrong() {
        let files = fixture_files();
        for (name, part) in [
            ("headers/granite-4.2-3b.json", "block 0's kind"),
            ("manifest/granite_tiny_manifest.json", "block 0's kind"),
            ("headers/Nanbeige4.2-3B.json", "the looped depth"),
        ] {
            let (_, cfg, t, _) = files.iter().find(|f| f.0 == name).unwrap();
            let t = t.as_ref().unwrap();
            let written = super::super::describe::describe_held(cfg, &t.keys().cloned().collect()).unwrap();
            let c = ModelConfig::from_value(&nameless(cfg)).unwrap();
            assert!(matches!(recognise(&c, t), FromFiles::Refused(_)), "{name}");
            let FromFiles::Recognised(g) = recognise_with(&c, t, false) else { panic!("{name}: {:?}", recognise_with(&c, t, false)) };
            let p = parted(&written, &g.described).unwrap_or_default();
            assert!(p.starts_with(part), "{name}: {p}");
        }
    }

    /// The type's names are what `nameless` takes out: the reading is the same with them and without.
    #[test]
    fn the_reading_does_not_read_the_types_name() {
        let (cfg, t) = small(true, true);
        let (a, b) = (read(&cfg, &t), read(&nameless(&cfg), &t));
        let (Some(a), Some(b)) = (a.described(), b.described()) else { panic!() };
        assert_eq!(format!("{:?}", (&a.desc, &a.blocks)), format!("{:?}", (&b.desc, &b.blocks)));
    }
}
