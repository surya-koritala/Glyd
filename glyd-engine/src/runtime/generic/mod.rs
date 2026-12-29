//! A model's description from its own files, where no builder takes its model type (#549, #617, #248).
//!
//! The reading is a composition of kind recognisers (`Recogniser`, `RECOGNISERS`), one for each layer kind the engine already has (`runtime::kinds`) and
//! one for the frame around the layers. Each is one file of this module and one unit: the tensors it claims in a layer, by their names and shapes and
//! cross-checked with the config's numbers; the config keys it reads and the kind's options each sets; and what it takes as given where no file says
//! it. A model is recognised by structure, never by its type's name, where every tensor of its checkpoint is claimed by some kind and every key of its
//! config read by some kind:
//!
//!  - the frame (`frame`): the embedding `embed_tokens`, the final norm, and the head `lm_head` (none: tied to the embedding), its numbers the config's;
//!  - the factors (`factors`): the embedding's, each part's output's, the scores' and the logits' factors where the config names them (Granite's
//!    `embedding_multiplier`, `residual_multiplier`, `attention_multiplier`, `logits_scaling`);
//!  - the looped depth (`looped`): the whole stack of layers run `num_loops` times, the final norm between passes unless `skip_loop_final_norm`;
//!  - the norms (`norms`): pre-norm layers (a norm before each part, or a norm before and after it), every norm an RMS norm with a weight (or one plus
//!    it, where the family's options file says so);
//!  - the attention (`attention`): a module of `q_proj`, `k_proj`, `v_proj` and `o_proj` (their biases where the checkpoint has them), queries and keys
//!    normed a head where it has `q_norm` and `k_norm` of a head's width, a learned sink a head where it has `sinks`; the heads, key-value heads and head
//!    width from the config, held to the products' rows; the rotary from `rope_parameters` (one, or one a layer type), `rope_scaling`, `rope_theta` and
//!    `partial_rotary_factor` (M-RoPE where its sections are said), windows from `layer_types` and `sliding_window`, an output gate in the queries'
//!    product where `attn_output_gate` says one;
//!  - Gated DeltaNet (`gated_delta`): a linear attention of `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `conv1d`, `A_log`, `dt_bias`, `norm` and
//!    `out_proj`, its heads and widths the config's `linear_*`, on the layers `layer_types` or `full_attention_interval` make linear;
//!  - the MLP (`mlp`): a gated MLP (`gate_proj`, `up_proj`, `down_proj`) or an MLP of no gate (`up_proj`, `down_proj`) of the config's `hidden_act`, which
//!    must be said;
//!  - the experts (`experts`): a router (`gate` [experts, hidden]), each expert a gated MLP (a tensor an expert's matrix, or the layer's experts stacked
//!    as `gate_up_proj` and `down_proj`), and a shared expert with its sigmoid gate where the checkpoint has them.
//!
//! A tensor no kind claims refuses the model, by its masked name, shape and count; so does a config key no kind reads, a number that disagrees with a
//! shape, and an option the config and the shapes do not settle (an activation not named, the rotary's base, a router's renormalization, which layers are
//! windowed). What no file can say and every reader of the class takes alike is taken and said (`Recognised::taken`, each kind's `Recogniser::takes`):
//! the rotary's pairs (i, i + d/2), the RMS norm x / sqrt(mean(x^2) + eps) times its weight, and where the config names no factor, scores scaled by
//! 1 / sqrt(head width), the embedding and the logits unscaled, residuals added as they are. Rounding is the written builders' for the same kinds (`AttnRounding::FlashTable`).
//!
//! What the files do not settle and a family's own code does is the family's options file's (`options`, `glyd-engine/families/*.toml`, by the config's
//! model types): the reading takes the files, then the options; an option the files settle and the options contradict is refused, and an option a
//! recogniser needs that neither settles is refused by the option's name.
//!
//! A model read this way is said to be so wherever it runs (`LABEL`), is claimed no more than the release's weights, and has no row in the README.

mod attention;
mod experts;
mod factors;
mod frame;
mod gated_delta;
mod looped;
mod mlp;
mod norms;
pub mod options;
mod short_conv;

use super::config::ModelConfig;
use super::describe::{Described, Keys, Source};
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

/// A kind's recogniser, one unit of the reading (one file of this module): the kind, the tensors it claims, the config keys it reads, and what it
/// takes as given where no file says it. A key of a config that no recogniser lists refuses the model by its name (a key the reading does not know
/// may change what is computed: a family's multipliers, a looped depth, a soft-cap); a tensor no recogniser claims refuses it by its masked name.
#[derive(Debug)]
pub struct Recogniser {
    /// The kind, as the contributor's page names it.
    pub kind: &'static str,
    /// The tensors it claims, in words: their names under a layer (or the model) and their shapes.
    pub claims: &'static str,
    /// The config keys it reads: each sets one of the kind's options, or is held to what its tensors say.
    pub keys: &'static [&'static str],
    /// What no file says and it takes as every reader of the class takes it, each in the words `Recognised::taken` keeps.
    pub takes: &'static [&'static str],
}

/// The recognisers the reading is composed of: the frame, then the kinds of a layer's parts in the order a layer's tensors are looked through.
pub const RECOGNISERS: &[&Recogniser] = &[
    &frame::RECOGNISER,
    &factors::RECOGNISER,
    &looped::RECOGNISER,
    &norms::RECOGNISER,
    &attention::RECOGNISER,
    &gated_delta::RECOGNISER,
    &short_conv::RECOGNISER,
    &experts::RECOGNISER,
    &mlp::RECOGNISER,
];

/// Whether some recogniser reads the config key `k`.
fn read_by_some_kind(k: &str) -> bool {
    RECOGNISERS.iter().any(|r| r.keys.contains(&k))
}

/// What the files said, read by structure.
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

/// What the files `t` say of the model of the config `c`, read by structure (the module's words), then the options of its family's options file
/// (`options::Options::of`, by the config's model types). The type names are read for nothing else.
pub fn recognise(c: &ModelConfig, t: &Tensors) -> FromFiles {
    match options::Options::of(c) {
        Ok(o) => recognise_as(c, t, &o),
        Err(e) => FromFiles::Refused(vec![e]),
    }
}

/// `recognise` with the options `o` (a family's, whose type names the config `c` may not carry: the checks that the reading, and not a builder, reads
/// a model).
pub fn recognise_as(c: &ModelConfig, t: &Tensors, o: &options::Options) -> FromFiles {
    recognise_with(c, t, true, o)
}

/// `recognise_as`, the config keys it does not understand refusing the model where `keys` (always but in the check of why they must:
/// `keys_it_does_not_know_are_what_keeps_these_from_being_read_wrong`).
fn recognise_with(c: &ModelConfig, t: &Tensors, keys: bool, o: &options::Options) -> FromFiles {
    let mut r = Reading {
        c,
        t,
        o,
        k: Keys::new(&c.text, what_of(c)),
        claimed: BTreeSet::new(),
        unread: BTreeSet::new(),
        unread_at: Vec::new(),
        no: Vec::new(),
        by_layer: BTreeMap::new(),
        taken: BTreeSet::new(),
        used: BTreeMap::new(),
    };
    let d = r.read();
    let mut no = std::mem::take(&mut r.no);
    // (the keys no kind reads: said whether or not the reading got as far as a key one does)
    let unknown: Vec<&str> = c.text.keys().map(String::as_str).filter(|k| keys && !read_by_some_kind(k) && !super::describe::is_inert(k)).collect();
    match unknown[..] {
        [] => {}
        [k] => no.insert(0, format!("config key {k} is not understood by the generic reading")),
        _ => no.insert(0, format!("config keys {} are not understood by the generic reading", unknown.join(", "))),
    }
    for (what, layers) in &r.by_layer {
        no.push(format!("{what} ({})", layers_said(layers)));
    }
    let seen: BTreeSet<String> = r.claimed.union(&r.unread).cloned().collect();
    no.extend(unclaimed(t, &seen));
    // (what the family's options file settled, each option as it was taken, after what was taken as every reader of the class takes it)
    let files = o.files.join(", ");
    let from_options = r.used.iter().map(|(name, is)| format!("{name} = {is}: the family's options file ({files})"));
    match d {
        Some(d) if no.is_empty() => {
            FromFiles::Recognised(Box::new(Recognised { described: d, taken: r.taken.iter().map(|x| x.to_string()).chain(from_options).collect() }))
        }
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
    /// The matrix under the layer at `r`: its rows and columns, where it is one.
    fn mat(&self, r: &str) -> Option<(usize, usize)> {
        match self.shape(r) {
            Some(&[a, b]) => Some((a, b)),
            _ => None,
        }
    }
}

/// What a kind's recogniser finds in a layer: not its tensors, or its tensors and the part they make (None where they make none of the kind, which is
/// said).
enum Find<T> {
    Absent,
    Found(Option<T>),
}

/// A layer's mixer, as its tensors make it: an attention (`attention`), a Gated DeltaNet (`gated_delta`) or a short convolution (`short_conv`).
enum Mix {
    Attention(attention::Attention),
    Delta(gated_delta::Delta),
    Conv(short_conv::Conv),
}

/// Which mixer a layer's tensors hold.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MixKind {
    Attention,
    Delta,
    Conv,
}

impl MixKind {
    fn of(layer: &Layer) -> MixKind {
        if gated_delta::is_delta(layer) {
            MixKind::Delta
        } else if short_conv::is_conv(layer) {
            MixKind::Conv
        } else {
            MixKind::Attention
        }
    }
    /// In words.
    fn said(self) -> &'static str {
        match self {
            MixKind::Attention => "an attention",
            MixKind::Delta => "a linear attention",
            MixKind::Conv => "a short convolution",
        }
    }
}

/// A layer's feed-forward, as its tensors make it: an MLP (`mlp`) or experts (`experts`).
#[derive(Clone, Debug, PartialEq)]
enum Feed {
    /// The module, the width, whether gated, the products' names.
    Dense(String, usize, bool, mlp::Names),
    /// The module, the experts, an expert's width, whether stacked, the shared expert's module, width and whether it has a gate.
    Moe { at: String, experts: usize, width: usize, stacked: bool, shared: Option<(String, usize, bool)> },
}

impl Feed {
    /// The feed-forward's roles under its layer (`norm_in` and `norm_out` aside), in the order of `names::part::MLP` and `QWEN_MOE`.
    fn roles(&self, layer: &Layer) -> Vec<(String, Source)> {
        match self {
            Feed::Dense(m, _, gated, names) => mlp::roles(layer, m, *gated, *names),
            Feed::Moe { at, experts, stacked, shared, .. } => experts::roles(layer, at, *experts, *stacked, shared.as_ref()),
        }
    }
}

/// A layer's norms (`norms::Norms`), its mixer and its feed-forward, each where its tensors make one.
type Parts = (Option<norms::Norms>, Option<Mix>, Option<Feed>);

/// A draft head's roles, as `Described::mtp` has them: each block's, then its own.
type HeadRoles = (Vec<Vec<(String, Source)>>, Vec<(String, Source)>);

/// A draft head as its tensors make it (`Reading::head_parts`): the model's layer whose attention's options are its own (the first with an attention), its attention
/// and its feed-forward, and its roles.
struct DraftHead {
    like: usize,
    attention: attention::Attention,
    feed: Feed,
    roles: HeadRoles,
}

/// The reading of one config and its checkpoint's tensors: what the kinds claimed, the refusals said, and what was taken.
struct Reading<'a> {
    c: &'a ModelConfig,
    t: &'a Tensors,
    /// The family's options (`options`): what the files do not settle.
    o: &'a options::Options,
    k: Keys<'a>,
    claimed: BTreeSet<String>,
    /// The tensors left unread where the options say (draft layers, a wrapper's tower), and their prefixes (`Described::unread`).
    unread: BTreeSet<String>,
    unread_at: Vec<String>,
    no: Vec<String>,
    /// A problem said once for the layers that have it.
    by_layer: BTreeMap<String, Vec<usize>>,
    taken: BTreeSet<&'static str>,
    /// Each option of the family's options file the reading took, and its value.
    used: BTreeMap<&'static str, String>,
}

impl Reading<'_> {
    fn claim(&mut self, n: String) -> String {
        self.claimed.insert(n.clone());
        n
    }

    /// The tensors `names`, under `prefix`, left unread.
    fn set_aside(&mut self, prefix: &str, names: Vec<String>) {
        self.unread.extend(names);
        if !self.unread_at.iter().any(|p| p == prefix) {
            self.unread_at.push(prefix.to_string());
        }
    }

    /// An option of the family's options file, taken.
    fn used(&mut self, name: &'static str, is: String) {
        self.used.insert(name, is);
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

    /// The description: the frame, each layer's parts by the kinds' recognisers, the kinds' options from the config, then each layer's blocks.
    fn read(&mut self) -> Option<Described> {
        let f = self.frame()?;
        let (d, layers) = (f.hidden, f.layers);
        let mut by: Vec<BTreeMap<&str, &(String, Vec<usize>)>> = vec![BTreeMap::new(); layers];
        // (each layer's tensors; a layer past the config's count, or under another prefix, is left unclaimed and so named)
        for (n, v) in self.t {
            if let Some((p, l, rest)) = layer_of(n) {
                if p == f.prefix && l < layers {
                    by[l].insert(rest, v);
                }
            }
        }
        let ls: Vec<Layer> = by.into_iter().enumerate().map(|(l, rest)| Layer { at: format!("{}layers.{l}.", f.prefix), rest }).collect();
        let (drafts, joined) = self.drafts(&f.prefix, layers);
        let nums = self.attention_numbers(d, f.heads)?;
        let kinds: Vec<MixKind> = ls.iter().map(MixKind::of).collect();
        let linear: Vec<bool> = kinds.iter().map(|k| *k == MixKind::Delta).collect();
        let dn = self.delta_numbers(linear.contains(&true));
        // (the structure, layer by layer: its norms, its mixer, its feed-forward, each part's tensors claimed where the part is found, whatever the
        // other parts and the config's options say)
        let mut layout: Vec<Parts> = Vec::new();
        for (l, layer) in ls.iter().enumerate() {
            let n = self.norms(l, layer, d);
            let a = match (kinds[l], &dn) {
                (MixKind::Attention, _) => self.attention(l, layer, d, &nums).map(Mix::Attention),
                (MixKind::Conv, _) => self.short_conv(l, layer, d).map(Mix::Conv),
                (MixKind::Delta, Some(dn)) => self.delta(l, layer, d, dn).map(Mix::Delta),
                (MixKind::Delta, None) => None,
            };
            let fd = self.feed(l, layer, d);
            if let Some(n) = &n {
                for x in n.names() {
                    self.claimed.insert(layer.name(x));
                }
            }
            match &a {
                Some(Mix::Attention(a)) => self.claimed.extend(a.roles.iter().map(|(_, r)| layer.name(r))),
                Some(Mix::Delta(x)) => self.claimed.extend(x.roles().into_iter().map(|(_, r)| layer.name(&r))),
                Some(Mix::Conv(x)) => self.claimed.extend(x.roles().into_iter().map(|(_, r)| layer.name(&r))),
                None => {}
            }
            if let Some(fd) = &fd {
                self.claimed.extend(fd.roles(layer).iter().flat_map(|(_, src)| src.names()));
            }
            layout.push((n, a, fd));
        }
        let draft = if joined { self.head_parts(&kinds, d, &nums) } else { None };
        // (the kinds' options: the config's keys, held to the structure where they restate it)
        let eps = self.eps(&ls);
        let act = self.activation();
        let opts = self.attention_options(layers, nums.hd);
        if let Some(o) = &opts {
            self.mixer_layers(o.types.as_deref(), &kinds);
        }
        let lin = match (&dn, eps) {
            (Some(dn), Some(eps)) => self.delta_kind(dn, eps),
            _ => None,
        };
        let mlp_said = self.mlp_options();
        self.frame_options();
        let factors = self.factors();
        let looped = self.looped(2 * layers);
        let feeds: Vec<Option<&Feed>> = layout.iter().map(|x| x.2.as_ref()).collect();
        self.experts_keys(&feeds);
        let moe_said = self.moe(&feeds);
        let any_moe = feeds.iter().flatten().any(|f| matches!(f, Feed::Moe { .. }));
        if draft.as_ref().is_some_and(|h| !feeds.contains(&Some(&h.feed))) {
            self.no.push("the draft head: a feed-forward that is no layer's of the model".into());
        }
        let (Some(eps), Some(act), Some(opts), Some(factors), Ok(looped)) = (eps, act, opts, factors, looped) else { return None };
        if linear.contains(&true) && lin.is_none() {
            return None;
        }
        let norm = self.norm_of(eps);
        let (mut blocks, mut roles) = (Vec::new(), Vec::new());
        let mut first: Option<attention::Shape> = None;
        for (l, (n, a, fd)) in layout.into_iter().enumerate() {
            let (Some(n), Some(a), Some(fd)) = (n, a, fd) else { continue };
            let layer = &ls[l];
            let mut ar = vec![("norm_in".to_string(), Source::Tensor(layer.name(&n.before_attn)))];
            let mixer = match &a {
                Mix::Attention(a) => {
                    ar.extend(a.roles.iter().map(|(role, r)| (role.to_string(), Source::Tensor(layer.name(r)))));
                    Mixer::Attention(self.attn(l, a, &nums, &opts, &mut first, norm, factors.scores.unwrap_or((nums.hd as f32).powf(-0.5))))
                }
                Mix::Delta(x) => {
                    ar.extend(gated_delta::sources(layer, x));
                    Mixer::Linear(lin.clone()?)
                }
                Mix::Conv(x) => {
                    ar.extend(short_conv::sources(layer, x));
                    Mixer::ShortConv(x.conv)
                }
            };
            ar.extend(n.after_attn.iter().map(|x| ("norm_out".to_string(), Source::Tensor(layer.name(x)))));
            let mut fr = vec![("norm_in".to_string(), Source::Tensor(layer.name(&n.before_ffn)))];
            fr.extend(fd.roles(layer));
            fr.extend(n.after_ffn.iter().map(|x| ("norm_out".to_string(), Source::Tensor(layer.name(x)))));
            let norm_out = n.sandwich().then_some(norm);
            blocks.push(Block { norm_in: norm, body: Body::Mixer(mixer), norm_out, residual: factors.residual.clone() });
            roles.push(ar);
            let body = match &fd {
                Feed::Dense(_, inter, gated, _) => self.mlp_of(l, *inter, *gated, act, &mlp_said),
                Feed::Moe { experts, stacked, shared, .. } => self.moe_of(*experts, *stacked, shared.as_ref(), act, &moe_said),
            };
            blocks.push(Block { norm_in: norm, body: Body::Ffn(body), norm_out, residual: factors.residual.clone() });
            roles.push(fr);
        }
        let (mut mtp, mut mtp_roles) = (Vec::new(), Vec::new());
        if let Some(h) = &draft {
            let said = std::mem::take(&mut self.by_layer);
            let a = self.attn(h.like, &h.attention, &nums, &opts, &mut first, norm, factors.scores.unwrap_or((nums.hd as f32).powf(-0.5)));
            let body = match &h.feed {
                Feed::Dense(_, inter, gated, _) => self.mlp_of(h.like, *inter, *gated, act, &mlp_said),
                Feed::Moe { experts, stacked, shared, .. } => self.moe_of(*experts, *stacked, shared.as_ref(), act, &moe_said),
            };
            self.head_said(said);
            let block = |body| Block { norm_in: norm, body, norm_out: None, residual: factors.residual.clone() };
            mtp.push(MtpHead {
                blocks: vec![block(Body::Mixer(Mixer::Attention(a))), block(Body::Ffn(body))],
                norm_embed: norm,
                norm_hidden: norm,
                final_norm: norm,
                dspark: None,
                input: MtpInput::Joined,
            });
            mtp_roles.push(h.roles.clone());
        }
        if blocks.len() != 2 * layers || joined && draft.is_none() || !self.no.is_empty() || !self.by_layer.is_empty() {
            return None;
        }
        let shapes: BTreeMap<String, Vec<usize>> = self.claimed.iter().map(|n| (n.clone(), self.t[n].1.clone())).collect();
        self.taken.insert(attention::TAKEN_ROTARY);
        if linear.contains(&true) {
            self.taken.insert(gated_delta::TAKEN_DELTA);
        }
        self.factors_taken(&factors);
        if opts.windows.iter().any(Option::is_some) {
            self.taken.insert(attention::TAKEN_WINDOW);
        }
        if any_moe && moe_said.score_taken {
            self.taken.insert(experts::TAKEN_SOFTMAX);
        }
        // (the model's rotary, for kinds that set none: the full layers' where they are typed, else the first layer's)
        let model_rope = opts.ropes.full.clone().or_else(|| opts.ropes.first().cloned());
        let desc = ModelDesc {
            hidden: d,
            vocab: f.vocab,
            embed: Embed { scale: factors.embed, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
            blocks,
            final_norm: norm,
            head: Head {
                tied: f.head.is_none(),
                softcap: None,
                scale: factors.logits,
                collapse: Collapse::None,
                rounding: Rounding::F32,
                correction: false,
                vocab_scale: None,
                masked: None,
            },
            mtp,
            vision: None,
            rope: model_rope,
        };
        Some(Described {
            desc,
            embed: f.embed,
            final_norm: f.final_norm,
            head: f.head,
            blocks: roles,
            extra: Vec::new(),
            mtp_layers: drafts,
            scales: Default::default(),
            fp8_block: None,
            shapes,
            convention: CONVENTION,
            unread: self.unread_at.clone(),
            mtp: mtp_roles,
            vision: None,
            tower: None,
            audio: None,
            steps: None,
            blind: None,
            looped,
        })
    }

    /// The draft head under `mtp.` (`kinds::MtpInput::Joined`) by its tensors: its front's (`mtp.fc` [hidden, 2 hidden], the norms of the two halves it joins and
    /// the head's final norm) and one layer read as the model's own are, an attention with a norm before each part; None where they are not that (said).
    fn head_parts(&mut self, kinds: &[MixKind], d: usize, nums: &attention::Numbers) -> Option<DraftHead> {
        const AT: &str = "mtp.layers.0.";
        let rest = self.t.iter().filter_map(|(n, v)| n.strip_prefix(AT).map(|r| (r, v))).collect();
        let layer = Layer { at: AT.into(), rest };
        let Some(like) = kinds.iter().position(|k| *k == MixKind::Attention) else {
            self.no.push("the draft head: an attention's layer, where the model has none".into());
            return None;
        };
        let own = super::names::roles(super::names::part::QWEN_MTP, "mtp", 0, |_| true);
        for (role, n) in own.iter().flat_map(|(role, s)| s.names().into_iter().map(move |n| (role, n))) {
            let want = if role == "eh_proj" { vec![d, 2 * d] } else { vec![d] };
            match self.t.get(&n).map(|x| &x.1) {
                Some(s) if *s == want => {
                    self.claimed.insert(n);
                }
                s => self.no.push(format!("the draft head: {n} {s:?}, where the hidden width of {d} makes {want:?}")),
            }
        }
        let said = std::mem::take(&mut self.by_layer);
        let (n, a, feed) = (self.norms(like, &layer, d), self.attention(like, &layer, d, nums), self.feed(like, &layer, d));
        self.head_said(said);
        let (n, attention, feed) = (n?, a?, feed?);
        if n.sandwich() {
            self.no.push("the draft head: norms after its parts".into());
            return None;
        }
        let tensor = |r: &str| Source::Tensor(layer.name(r));
        let mut ar = vec![("norm_in".to_string(), tensor(&n.before_attn))];
        ar.extend(attention.roles.iter().map(|(role, r)| (role.to_string(), tensor(r))));
        let mut fr = vec![("norm_in".to_string(), tensor(&n.before_ffn))];
        fr.extend(feed.roles(&layer));
        self.claimed.extend(ar.iter().chain(&fr).flat_map(|(_, s)| s.names()));
        Some(DraftHead { like, attention, feed, roles: (vec![ar, fr], own) })
    }

    /// What was said by layer since `said` was taken aside is the draft head's.
    fn head_said(&mut self, said: BTreeMap<String, Vec<usize>>) {
        let own = std::mem::replace(&mut self.by_layer, said);
        self.no.extend(own.into_keys().map(|w| format!("the draft head: {w}")));
    }

    /// Layer `l`'s feed-forward by its tensors: experts where a router is there (`experts`), else an MLP (`mlp`); None where it has none the reading
    /// takes (said).
    fn feed(&mut self, l: usize, layer: &Layer, d: usize) -> Option<Feed> {
        match self.experts(l, layer, d) {
            Find::Found(f) => f,
            Find::Absent => self.mlp(l, layer, d),
        }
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
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("the readers differ") && l.contains("(tied_head, glyd-engine/families/)")));
        // (the family's options file says which: the embedding, its copy left unread; or the head its own matrix)
        let c = ModelConfig::from_value(&cfg).unwrap();
        let said = |is| options::Options { tied_head: Some(options::Said { is, source: String::new() }), ..Default::default() };
        let FromFiles::Recognised(r) = recognise_as(&c, &t, &said(options::TiedHead::Embedding)) else { panic!() };
        assert!(r.described.desc.head.tied && r.described.head.is_none() && r.described.unread == ["lm_head.weight"]);
        assert!(!r.described.shapes.contains_key("lm_head.weight"));
        let FromFiles::Recognised(r) = recognise_as(&c, &t, &said(options::TiedHead::Own)) else { panic!() };
        assert!(!r.described.desc.head.tied && r.described.head.as_deref() == Some("lm_head.weight"));
    }

    /// Draft layers are left unread where the family's options file says so: under `mtp.` or after the layers, counted by the keys the engine counts
    /// them by (`mtp_num_hidden_layers`, `num_nextn_predict_layers`) and not by a family's own (`num_mtp_layers`); refused where it does not say so.
    #[test]
    fn draft_layers_are_left_unread_where_the_options_say() {
        let (mut cfg, mut t) = small(true, false);
        for (n, s) in [("mtp.fc.weight", vec![64, 128]), ("model.layers.2.mlp.up_proj.weight", vec![96, 64])] {
            t.insert(n.into(), ("BF16".into(), s));
        }
        let o = options::Options { draft_layers: Some(options::Said { is: options::Draft::Unread, source: String::new() }), ..Default::default() };
        for (key, counted) in [("mtp_num_hidden_layers", 1), ("num_nextn_predict_layers", 1), ("num_mtp_layers", 0)] {
            let mut cfg = cfg.clone();
            cfg[key] = serde_json::json!(1);
            let no = refused(read(&cfg, &t));
            assert!(no.iter().any(|l| l.starts_with(&format!("{key} = 1: draft layers")) && l.contains("(draft_layers, ")), "{key}: {no:?}");
            let FromFiles::Recognised(r) = recognise_as(&ModelConfig::from_value(&cfg).unwrap(), &t, &o) else { panic!("{key}") };
            assert_eq!((r.described.mtp_layers, &r.described.unread[..]), (counted, &["mtp.".to_string(), "model.layers.2.".to_string()][..]), "{key}");
        }
        cfg["mtp_num_hidden_layers"] = serde_json::json!(0);
        assert!(refused(recognise_as(&ModelConfig::from_value(&cfg).unwrap(), &t, &o)).iter().any(|l| l.starts_with("unrecognised: mtp.fc.weight")));
    }

    /// A draft head of one layer under `mtp.` is read where the family's options file says its form: a block of the model's kinds after `mtp.fc`; the same layers are left unread where the config
    /// counts several, gives them an embedding of their own, or the checkpoint holds none; and a head whose tensors are not that form is refused by what is not.
    #[test]
    fn a_joined_draft_head_is_read_where_the_options_say() {
        let (mut cfg, mut t) = small(true, false);
        let of_layer: Vec<(String, (String, Vec<usize>))> =
            t.iter().filter_map(|(n, v)| n.strip_prefix("model.layers.1.").map(|r| (format!("mtp.layers.0.{r}"), v.clone()))).collect();
        t.extend(of_layer);
        for (n, s) in [("fc", vec![64, 128]), ("pre_fc_norm_embedding", vec![64]), ("pre_fc_norm_hidden", vec![64]), ("norm", vec![64])] {
            t.insert(format!("mtp.{n}.weight"), ("BF16".into(), s));
        }
        cfg["mtp_num_hidden_layers"] = serde_json::json!(1);
        let o = options::Options { draft_layers: Some(options::Said { is: options::Draft::Joined, source: String::new() }), ..Default::default() };
        let read = |cfg: &Value, t: &Tensors| recognise_as(&ModelConfig::from_value(cfg).unwrap(), t, &o);
        let FromFiles::Recognised(r) = read(&cfg, &t) else { panic!("{:?}", read(&cfg, &t)) };
        let d = &r.described;
        assert_eq!((d.mtp_layers, d.names()), (1, t.keys().cloned().collect::<BTreeSet<_>>()));
        assert!(d.joined_head() && d.unread.is_empty() && d.desc.mtp[0].blocks[..] == d.desc.blocks[2..4], "{:?}", d.unread);
        // (left unread, and counted: several layers, an embedding of its own, a checkpoint without the head)
        for (key, v) in [("mtp_num_hidden_layers", serde_json::json!(2)), ("mtp_use_dedicated_embeddings", serde_json::json!(true))] {
            let mut cfg = cfg.clone();
            cfg[key] = v;
            let FromFiles::Recognised(r) = read(&cfg, &t) else { panic!("{key}") };
            assert!(r.described.desc.mtp.is_empty() && r.described.mtp_layers > 0 && r.described.unread.contains(&"mtp.".to_string()), "{key}");
        }
        let none: Tensors = t.iter().filter(|(n, _)| !n.starts_with("mtp.")).map(|(n, v)| (n.clone(), v.clone())).collect();
        let FromFiles::Recognised(r) = read(&cfg, &none) else { panic!("{:?}", read(&cfg, &none)) };
        assert!(r.described.desc.mtp.is_empty() && r.described.mtp_layers == 1);
        // (another form)
        t.insert("mtp.fc.weight".into(), ("BF16".into(), vec![64, 64]));
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.starts_with("the draft head: mtp.fc.weight")));
        t.insert("mtp.fc.weight".into(), ("BF16".into(), vec![64, 128]));
        t.remove("mtp.layers.0.mlp.up_proj.weight");
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.starts_with("the draft head: mlp: down_proj without up_proj")), "{:?}", refused(read(&cfg, &t)));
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
        // (no word on renormalization with more than one expert a token: refused, naming the option that settles it; the option where the config does not
        // say it, and the two where they disagree, refused)
        cfg["mlp_only_layers"] = serde_json::json!([0]);
        cfg.as_object_mut().unwrap().remove("norm_topk_prob");
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("norm_topk_prob") && l.contains("(router_renorm, glyd-engine/families/)")));
        let o = options::Options { router_renorm: Some(options::Said { is: true, source: String::new() }), ..Default::default() };
        let c = ModelConfig::from_value(&cfg).unwrap();
        let FromFiles::Recognised(r) = recognise_as(&c, &t, &o) else { panic!() };
        assert!(matches!(&r.described.desc.blocks[3].body, Body::Ffn(Ffn::Moe(m)) if m.router.renorm));
        assert!(r.taken.iter().any(|t| t.starts_with("router_renorm = true: the family's options file")), "{:?}", r.taken);
        cfg["norm_topk_prob"] = serde_json::json!(false);
        let c = ModelConfig::from_value(&cfg).unwrap();
        assert!(refused(recognise_as(&c, &t, &o))
            .iter()
            .any(|l| l.contains("norm_topk_prob = false, and the family's options file says router_renorm = true")));
    }

    /// A small model's manifest of tests/fixtures (its config and its tensors), as `fixture_files` reads it.
    fn manifest(f: &str) -> (Value, Tensors) {
        let m: Value = serde_json::from_str(&std::fs::read_to_string(crate::addfamily::tree().join("tests/fixtures").join(f)).unwrap()).unwrap();
        let cfg: Value = match &m["config"] {
            Value::String(t) => serde_json::from_str(t).unwrap(),
            v => v.clone(),
        };
        let t = m["tensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e[0].as_str().unwrap().to_string(),
                    (e[1].as_str().unwrap().to_string(), e[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()),
                )
            })
            .collect();
        (cfg, t)
    }

    /// The family's options file is what reads the Qwen3.5 layout as its builder does (Gated DeltaNet layers, a gate in the queries' product, (1+w)
    /// norms, a draft layer), and LFM3's (short convolutions, a gate a head, its final norm's name, a proportional rotary): with no options, each option
    /// the files leave open refuses the model by its name; with the norms' weight left out, which a reading of the class takes plain, the Qwen3.5 layout
    /// is read, and wrong, at its first block; an option a key contradicts refuses it.
    #[test]
    fn the_options_file_settles_what_the_files_do_not() {
        for (f, open) in [
            ("qwen35_tiny_manifest.json", &["attention_gate", "linear_gate", "linear_rounding", "rotary.turns"][..]),
            ("qwen35_wide_tiny_manifest.json", &["attention_gate", "linear_rounding", "draft_layers", "rotary.turns"][..]),
            ("lfm3_tiny_manifest.json", &["final_norm", "attention_gate", "activation", "rotary.turns"][..]),
        ] {
            let (cfg, t) = manifest(f);
            let written = super::super::describe::describe_held(&cfg, &t.keys().cloned().collect()).unwrap();
            let c = ModelConfig::from_value(&nameless(&cfg)).unwrap();
            let all = options::Options::of(&ModelConfig::from_value(&cfg).unwrap()).unwrap();
            let FromFiles::Recognised(g) = recognise_as(&c, &t, &all) else { panic!("{f}: {:?}", recognise_as(&c, &t, &all)) };
            assert_eq!(parted(&written, &g.described), None, "{f}");
            let no = refused(recognise_as(&c, &t, &options::Options::default()));
            for o in open {
                assert!(no.iter().any(|l| l.contains(&format!("({o}, glyd-engine/families/)"))), "{f}: {o}: {no:?}");
            }
            if f.starts_with("lfm3") {
                continue;
            }
            assert!(g.taken.iter().any(|x| x.starts_with("norm_weight = OnePlus: the family's options file (qwen3_5.toml")), "{f}: {:?}", g.taken);
            let o = options::Options { norm_weight: None, ..all.clone() };
            let FromFiles::Recognised(g) = recognise_as(&c, &t, &o) else { panic!("{f}") };
            assert!(parted(&written, &g.described).is_some_and(|p| p.starts_with("block 0's kind")), "{f}");
            assert!(g.taken.iter().any(|x| x.contains("(not one plus it)")), "{f}");
            // (a key that says what an option says otherwise)
            let mut cfg = nameless(&cfg);
            let text = if cfg.get("text_config").is_some() { &mut cfg["text_config"] } else { &mut cfg };
            text["attn_output_gate"] = serde_json::json!(false);
            let no = refused(recognise_as(&ModelConfig::from_value(&cfg).unwrap(), &t, &all));
            assert!(no.iter().any(|l| l.contains("attn_output_gate is false, and the family's options file gives the attention's gate")), "{f}: {no:?}");
        }
    }

    /// The factors a config names are the description's: the embedding's, each part's output's, the scores' and the logits'; one it does not name is
    /// none, and said so.
    #[test]
    fn the_factors_are_the_configs() {
        let (mut cfg, t) = small(true, true);
        cfg["embedding_multiplier"] = serde_json::json!(12.0);
        cfg["residual_multiplier"] = serde_json::json!(0.25);
        cfg["attention_multiplier"] = serde_json::json!(0.015625);
        let FromFiles::Recognised(r) = read(&cfg, &t) else { panic!("{:?}", read(&cfg, &t)) };
        let d = &r.described.desc;
        assert_eq!((d.embed.scale, d.head.scale), (12.0, 1.0));
        assert!(d.blocks.iter().all(|b| b.residual == Residual::AddScaled(0.25)));
        let Body::Mixer(Mixer::Attention(a)) = &d.blocks[0].body else { panic!() };
        assert_eq!(a.scale, 0.015625);
        assert!(r.taken.iter().any(|t| t.contains("(logits_scaling)")) && !r.taken.iter().any(|t| t.contains("1 / sqrt(head width)")), "{:?}", r.taken);
        cfg["logits_scaling"] = serde_json::json!(4.0);
        assert_eq!(read(&cfg, &t).described().unwrap().desc.head.scale, 0.25);
        cfg["logits_scaling"] = serde_json::json!(0.0);
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("logits_scaling = 0")));
    }

    /// A looped depth is the config's: the whole stack run `num_loops` times, the final norm between the passes unless `skip_loop_final_norm`; where the
    /// config does not say which, or says the passes share their keys and values, it is refused.
    #[test]
    fn a_looped_depth_is_read_from_its_keys() {
        let (mut cfg, t) = small(true, false);
        cfg["num_loops"] = serde_json::json!(3);
        cfg["skip_loop_final_norm"] = serde_json::json!(true);
        cfg["loop_loss_weights"] = serde_json::json!([0.5, 1.0]);
        let FromFiles::Recognised(r) = read(&cfg, &t) else { panic!("{:?}", read(&cfg, &t)) };
        assert_eq!(r.described.looped, Some(Looped::whole(4, 3, Between::AsIs)));
        assert!(r.taken.iter().any(|t| t.contains("each pass's attention keeps keys and values of its own")));
        cfg["skip_loop_final_norm"] = serde_json::json!(false);
        assert_eq!(read(&cfg, &t).described().unwrap().looped, Some(Looped::whole(4, 3, Between::FinalNorm)));
        cfg["loop_loss_weights"] = serde_json::json!([1.0]);
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("1 loop_loss_weights beside num_loops = 3")));
        cfg["loop_loss_weights"] = serde_json::json!([]);
        cfg.as_object_mut().unwrap().remove("skip_loop_final_norm");
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("skip_loop_final_norm: whether the final norm runs")));
        cfg["skip_loop_final_norm"] = serde_json::json!(false);
        cfg["loop_share_kv"] = serde_json::json!(true);
        assert!(refused(read(&cfg, &t)).iter().any(|l| l.contains("loop_share_kv = true")));
        cfg["loop_share_kv"] = serde_json::json!(false);
        cfg["num_loops"] = serde_json::json!(1);
        assert_eq!(read(&cfg, &t).described().unwrap().looped, None);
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
                    let t = match crate::quantized::decoded_record(&h, &stored) {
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
            ("the looped depth", w.looped != g.looped),
            (
                "the weight map",
                (&w.embed, &w.final_norm, &w.head, &w.blocks, &w.extra, &w.scales, &w.mtp)
                    != (&g.embed, &g.final_norm, &g.head, &g.blocks, &g.extra, &g.scales, &g.mtp),
            ),
            ("the shapes", w.shapes != g.shapes),
        ];
        parts.iter().find(|p| p.1).map(|p| p.0.to_string())
    }

    /// The generic reading against every written builder (#549, #617, #248), on the same files: each fixture's description by its family's builder and the
    /// generic reading's of its config with the type's names taken out (`nameless`), compared part by part. Each fixture's outcome is the one the file beside it
    /// says (`expected_at`: a `.generic` file, no table): `equal`, `differs: PART` (the reading is wrong there, and why), `refused: WORDS` (the first thing that
    /// kept the reading from recognising it), or `no files` / `no builder` where there is nothing to compare. A change that alters an outcome fails here by the
    /// fixture's name, and a fixture with no expectation by the file to add. The count of equal ones is how much of the catalogue's files would load with no
    /// builder at all.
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
            let read = read_nameless(&cfg, &t);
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
            let (file, fixture) = expected_at(name);
            match std::fs::read_to_string(&file).ok().and_then(|t| expectation(&t)) {
                Some((want, _)) if outcome.starts_with(&want) => {}
                Some((want, why)) => wrong.push(format!("{name}: {outcome}\n    {} says {want} ({why})", shown(&file))),
                // (a fixture added since, a recorded header or a small model's manifest: its expectation is the file beside it)
                None => wrong.push(format!(
                    "{name}: {outcome}\n    no expectation beside {}: add the file {} with the two lines\n    outcome: {}\n    why: WHY (the outcome's first words, and why the generic reading reads it so)",
                    shown(&fixture),
                    shown(&file),
                    outcome.chars().take(60).collect::<String>()
                )),
            }
        }
        // (an expectation whose fixture is gone)
        let wanted: BTreeSet<std::path::PathBuf> = seen.iter().map(|(n, _)| expected_at(n).0).collect();
        for f in expectation_files().into_iter().filter(|f| !wanted.contains(f)) {
            wrong.push(format!("{}: an expectation of no fixture: take it out, or put its fixture back", shown(&f)));
        }
        // (a branch of before the expectations were files: each row of the old table becomes the file beside its fixture)
        for (n, want, why) in COMPARED {
            wrong.push(format!(
                "{n}: a row of COMPARED, which is no table now: take the row out and write the file {} with the lines `outcome: {want}` and `why: {why}`",
                shown(&expected_at(n).0)
            ));
        }
        assert!(
            wrong.is_empty(),
            "{} of {} fixtures are not as the expectation beside each says (a new fixture needs its .generic file):\n{}",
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

    /// The generic reading of a fixture's files, its config with its type's names taken out (`nameless`) and its family's options file (by the names
    /// the config has: `options::Options::of`).
    fn read_nameless(cfg: &Value, t: &Tensors) -> FromFiles {
        let o = options::Options::of(&ModelConfig::from_value(cfg).unwrap()).unwrap();
        recognise_as(&ModelConfig::from_value(&nameless(cfg)).unwrap(), t, &o)
    }

    /// Where a fixture's expectation is (`the_generic_reading_against_every_written_builder`), and the fixture's file: beside it, its name with `.generic` for
    /// `.json` (`headers/X.json`: tests/fixtures/headers/X.generic; a small model's manifest in tests/fixtures, a tiny model in tests/runtime). A file of several
    /// configs (`qwen35_configs.json:REPO`) has one for all of them.
    fn expected_at(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let tree = crate::addfamily::tree();
        let file = name.split(':').next().unwrap_or(name);
        let fixture = match file.split_once('/') {
            Some(("manifest", f)) => tree.join("tests/fixtures").join(f),
            Some(("runtime", f)) => tree.join("tests/runtime").join(f),
            _ => tree.join("tests/fixtures").join(file),
        };
        (fixture.with_extension("generic"), fixture)
    }

    /// An expectation's two lines: `outcome: ` how the fixture's outcome begins, and `why: ` why the generic reading reads it so.
    fn expectation(text: &str) -> Option<(String, String)> {
        let line = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        Some((line("outcome:")?, line("why:")?))
    }

    /// Every expectation file in the fixtures' folders.
    fn expectation_files() -> Vec<std::path::PathBuf> {
        let tree = crate::addfamily::tree();
        let mut out = Vec::new();
        for dir in ["tests/fixtures", "tests/fixtures/headers", "tests/fixtures/gguf", "tests/runtime"] {
            let found = std::fs::read_dir(tree.join(dir)).into_iter().flatten().flatten().map(|e| e.path());
            out.extend(found.filter(|p| p.extension().is_some_and(|x| x == "generic")));
        }
        out.sort();
        out
    }

    /// A path from the engine's folder, as the failures say it.
    fn shown(p: &std::path::Path) -> String {
        p.strip_prefix(crate::addfamily::tree()).unwrap_or(p).display().to_string()
    }

    /// Retired: each fixture's expectation is the `.generic` file beside it (`expected_at`), so that two changes that each add a fixture touch no common line.
    /// A row here (a branch's of before) fails the test with the file to write in its place.
    const COMPARED: &[(&str, &str, &str)] = &[];

    /// Why a config key the reading does not understand refuses the model: a family's keys that no tensor shows, under names no recogniser reads (here
    /// the keys of a recogniser's kind, renamed so that none reads them), would leave its files read as the class, and wrongly, each a part their builder
    /// reads from those keys (Granite's attention multiplier, its first difference; Nanbeige's looped depth).
    #[test]
    fn keys_it_does_not_know_are_what_keeps_these_from_being_read_wrong() {
        let files = fixture_files();
        for (name, part, keys) in [
            ("headers/granite-4.2-3b.json", "block 0's kind", factors::RECOGNISER.keys),
            ("manifest/granite_tiny_manifest.json", "block 0's kind", factors::RECOGNISER.keys),
            ("headers/Nanbeige4.2-3B.json", "the looped depth", looped::RECOGNISER.keys),
        ] {
            let (_, cfg, t, _) = files.iter().find(|f| f.0 == name).unwrap();
            let t = t.as_ref().unwrap();
            let written = super::super::describe::describe_held(cfg, &t.keys().cloned().collect()).unwrap();
            let mut renamed = nameless(cfg);
            let text = renamed.get_mut("text_config").filter(|v| v.is_object()).is_some();
            let m = if text { renamed["text_config"].as_object_mut().unwrap() } else { renamed.as_object_mut().unwrap() };
            let mut n = 0;
            for k in keys {
                if let Some(v) = m.remove(*k) {
                    m.insert(format!("unread_{k}"), v);
                    n += 1;
                }
            }
            assert!(n > 0, "{name}: none of {keys:?}");
            let c = ModelConfig::from_value(&renamed).unwrap();
            let o = options::Options::of(&ModelConfig::from_value(cfg).unwrap()).unwrap();
            assert!(matches!(recognise_as(&c, t, &o), FromFiles::Refused(_)), "{name}");
            let FromFiles::Recognised(g) = recognise_with(&c, t, false, &o) else { panic!("{name}: {:?}", recognise_with(&c, t, false, &o)) };
            let p = parted(&written, &g.described).unwrap_or_default();
            assert!(p.starts_with(part), "{name}: {p}");
        }
    }

    /// Each config key is read by one kind's recogniser, and each recogniser says its kind and what it claims: a key two kinds list would be read twice,
    /// in two ways.
    #[test]
    fn each_key_is_one_kinds() {
        let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
        for r in RECOGNISERS {
            assert!(!r.kind.is_empty() && !r.claims.is_empty(), "{r:?}");
            for k in r.keys {
                if let Some(other) = seen.insert(k, r.kind) {
                    panic!("{k}: read by {other:?} and by {:?}", r.kind);
                }
            }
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
