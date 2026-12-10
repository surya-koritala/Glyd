//! The norms' recogniser: a norm before each part of a layer (Llama's layout), or one before and one after each part (the sandwich: Gemma's), every
//! norm an RMS norm with a weight of the hidden width and no bias, its epsilon `rms_norm_eps`. Whether a norm multiplies by its weight or by one plus it
//! (a zero-centred weight) no file says: the family's options file does (`norm_weight`), else the plain weight is taken, and said.

use super::super::kinds::Norm;
use super::options::NormWeight;
use super::{Layer, Reading, Recogniser};

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "the norms: pre-norm, or a sandwich, RMS norms with a weight",
    claims: "LAYER.(input_layernorm|pre_attention_layernorm|pre_attention_norm|operator_norm).weight, LAYER.(post_attention_layernorm|ffn_norm).weight \
             and the sandwich's LAYER.(pre|post)_(feedforward_layernorm|feedforward_norm|mlp_layernorm).weight, LAYER.(post_attention_norm|post_operator_norm| \
             post_ffn_norm).weight: each [hidden]",
    keys: &["rms_norm_eps", "norm_eps", "use_sandwich_norm", "layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"],
    takes: &[TAKEN_NORM],
};

/// The norms a layer's names place: before the attention, after it (a sandwich), before the feed-forward, after it. `post_attention_layernorm` is the
/// norm before the feed-forward where the layer has no other (Llama's layout), and the attention's after-norm where it has one before the feed-forward
/// as well (the sandwich: Gemma's layout).
/// LFM's names: `operator_norm` before the mixer (its "operator"), `ffn_norm` before the feed-forward, each with its `post_` norm in a sandwich.
const BEFORE_ATTN: &[&str] = &["input_layernorm", "pre_attention_layernorm", "pre_attention_norm", "operator_norm"];
const AFTER_ATTN: &[&str] = &["post_attention_norm", "post_operator_norm"];
const BEFORE_FFN: &[&str] = &["pre_feedforward_layernorm", "pre_feedforward_norm", "pre_mlp_layernorm", "ffn_norm"];
const AFTER_FFN: &[&str] = &["post_feedforward_layernorm", "post_feedforward_norm", "post_mlp_layernorm", "post_ffn_norm"];

pub(super) const TAKEN_NORM: &str =
    "each norm is x / sqrt(mean(x^2) + eps) times its weight (not one plus it), the RMS norm of transformers' Llama-style classes";

/// A layer's norms, each its name under the layer: before the attention, after it, before the feed-forward, after it. A sandwich has all four, a
/// pre-norm layer the two before.
pub(super) struct Norms {
    pub before_attn: String,
    pub after_attn: Option<String>,
    pub before_ffn: String,
    pub after_ffn: Option<String>,
}

impl Norms {
    /// The names under the layer, in the order above.
    pub(super) fn names(&self) -> impl Iterator<Item = &String> {
        [Some(&self.before_attn), self.after_attn.as_ref(), Some(&self.before_ffn), self.after_ffn.as_ref()].into_iter().flatten()
    }
    /// A norm after each part as well as before it.
    pub(super) fn sandwich(&self) -> bool {
        self.after_attn.is_some()
    }
}

impl Reading<'_> {
    /// Layer `l`'s norms.
    pub(super) fn norms(&mut self, l: usize, layer: &Layer, d: usize) -> Option<Norms> {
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
            (Some(a), [], Some(f), []) => Some(Norms { before_attn: a, after_attn: None, before_ffn: f, after_ffn: None }),
            (Some(a), [x], Some(f), [y]) => Some(Norms { before_attn: a, after_attn: Some(x.clone()), before_ffn: f, after_ffn: Some(y.clone()) }),
            _ => {
                let said: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
                self.layer_no(l, format!("norms {said:?}: not a norm before each part (and one after each, a sandwich)"));
                None
            }
        }
    }

    /// The model's RMS norm of epsilon `eps`: times its weight, or times one plus it where the family's options file says so (`norm_weight`).
    pub(super) fn norm_of(&mut self, eps: f32) -> Norm {
        match self.o.norm_weight.as_ref().map(|w| w.is) {
            Some(w) => {
                self.used("norm_weight", format!("{w:?}"));
                if w == NormWeight::OnePlus {
                    Norm::rms_plus_one(eps)
                } else {
                    Norm::rms(eps)
                }
            }
            None => {
                self.taken.insert(TAKEN_NORM);
                Norm::rms(eps)
            }
        }
    }

    /// The norms' epsilon: every norm of the checkpoint an RMS norm with a weight and no bias (`rms_norm_eps`).
    pub(super) fn eps(&mut self, ls: &[Layer]) -> Option<f32> {
        let biased = ls.iter().flat_map(|l| l.rest.keys()).any(|r| r.ends_with("norm.bias") || r.ends_with("layernorm.bias"));
        if biased {
            self.no.push("norms with a bias (LayerNorm): not in the class this reading takes".into());
        }
        for key in ["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"] {
            if self.k.raw(key).is_some() {
                self.no.push(format!("{key}: a LayerNorm's epsilon, where this reading takes RMS norms (rms_norm_eps)"));
            }
        }
        // (a sandwich, where the config says it: held to the layers' norms)
        if let Some(s) = self.flag("use_sandwich_norm") {
            let has = ls.iter().any(|l| AFTER_ATTN.iter().chain(AFTER_FFN).any(|n| l.rest.contains_key(format!("{n}.weight").as_str())));
            if s != has {
                self.no.push(format!("use_sandwich_norm says {s}, and the layers have {} norms after their parts", if has { "" } else { "no" }));
            }
        }
        // (LFM's name of the same epsilon, `norm_eps`: the two agree where both are said)
        let (a, b) = (self.k.opt_f64("rms_norm_eps"), self.k.opt_f64("norm_eps"));
        match (a, b) {
            (Ok(Some(a)), Ok(Some(b))) if a != b => {
                self.no.push(format!("rms_norm_eps {a} and norm_eps {b}: the norms' epsilon said twice, differently"));
                None
            }
            (Ok(a), Ok(b)) => match a.or(b) {
                Some(e) => Some(e as f32),
                None => {
                    self.no.push("rms_norm_eps: the config does not say the norms' epsilon".into());
                    None
                }
            },
            (Err(e), _) | (_, Err(e)) => {
                self.no.push(e.msg);
                None
            }
        }
    }
}
