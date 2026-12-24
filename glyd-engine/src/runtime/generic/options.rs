//! A family's options: what its files do not settle, as data. One file a family in `glyd-engine/families/` (`FILES`, embedded by build.rs in name
//! order), keyed by the model types it names (`model_types`: the text model's type, and a wrapper's where the wrapper holds parts of its own). Each option
//! is a closed choice a kind's recogniser understands, with the line of the reference's code that settles it:
//!
//! ```toml
//! model_types = ["qwen3_5_text", "qwen3_5_moe_text"]
//!
//! [norm_weight]
//! is = "one_plus"
//! source = "transformers src/transformers/models/qwen3_5/modeling_qwen3_5.py:835-849 (Qwen3_5RMSNorm: the normed value times 1 + weight)"
//! ```
//!
//! The reading takes the files, then the options (`Options::of`): an option the files settle (a config key that says it) and the options contradict
//! is refused; an option a recogniser needs and no file and no options file settles is refused, naming the option to add (`OPTIONS`). The options name
//! nothing the files say, and no option changes what the files say.

use super::super::config::ModelConfig;
use serde::Deserialize;
use std::sync::OnceLock;

include!(concat!(env!("OUT_DIR"), "/family_options.rs"));

/// The options, each its name, its choices and what it settles: the table of docs/kind-recognisers.md.
pub const OPTIONS: &[(&str, &str, &str)] = &[
    (
        "norm_weight",
        "\"plain\" | \"one_plus\"",
        "every RMS norm of the model (the layers', the final one, the q and k norms) times its weight, or times one plus it (a zero-centred weight); \
         unsaid: plain, and the reading says it took it",
    ),
    (
        "attention_gate",
        "\"sigmoid_in_query\" | \"sigmoid_a_head\"",
        "the attention's output gate: in its queries' product (each head's query rows then its gate rows, the output times the sigmoid of the gate; \
         present where the config's `attn_output_gate` says), or a value a head of its own product of the layer's normed input (`gate_proj` [heads, \
         hidden]), each head's output times its sigmoid",
    ),
    ("activation", "an activation (\"silu\", ...)", "the MLPs' and the experts' activation, where the config names none (`hidden_act`)"),
    (
        "final_norm",
        "a tensor's name under the text model",
        "the norm after the last layer, where the checkpoint names it otherwise than `norm`, `final_norm` or `final_layernorm` (LFM's `embedding_norm`)",
    ),
    (
        "linear_gate",
        "an activation (\"silu\", ...)",
        "a Gated DeltaNet's output gate after its per-head norm, where the config names none (`output_gate_type`)",
    ),
    ("linear_rounding", "\"stored\" | \"f32\"", "where a linear attention rounds to the stored type inside (`kinds::LinearRounding`)"),
    ("router_renorm", "true | false", "whether the chosen experts' weights are divided by their sum, where the config does not say it (`norm_topk_prob`)"),
    (
        "rotary",
        "{ partial = a share, turns = \"first\" | \"proportional\" }",
        "the share of a head the rotary turns where the config does not say it (`partial_rotary_factor`); and where a rotary of the default type turns \
         a share below one, which channels turn: the first share of the head at exponents over that share, or the whole head paired and the first \
         share of its pairs turned at exponents over the whole head",
    ),
    (
        "draft_layers",
        "\"unread\" | \"joined\"",
        "the draft layers the config counts (`mtp_num_hidden_layers`, `num_nextn_predict_layers`, `num_mtp_layers`), under `mtp.` or after the layers: \
         left unread as the family's own text model leaves them, or a draft head of one layer under `mtp.` read (`mtp.fc` of the next token's embedding and \
         the model's state, each normed, then a layer as the model's own) and any other left unread",
    ),
    (
        "tied_head",
        "\"embedding\" | \"own\"",
        "the head where the config ties it to the embedding and the checkpoint holds `lm_head` too: the embedding (`lm_head` a copy, left unread), or \
         its own matrix",
    ),
    (
        "unread",
        "a list of prefixes",
        "a wrapper's parts the text model does not run (a vision tower, its merger), left unread as the family's text model leaves them",
    ),
];

/// One option as a file says it: its choice and the reference's code that settles it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Said<T> {
    pub is: T,
    pub source: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum NormWeight {
    Plain,
    OnePlus,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum AttentionGate {
    SigmoidInQuery,
    SigmoidAHead,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum LinearRounding {
    Stored,
    F32,
}

/// The rotary: the share of a head it turns where the config says none, and which channels turn where a rotary of the default type turns a share
/// below one.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Rotary {
    pub partial: Option<f64>,
    pub turns: Option<Turns>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Turns {
    First,
    Proportional,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Draft {
    Unread,
    Joined,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TiedHead {
    Embedding,
    Own,
}

/// A family's options file, or the options of a config (the files that name its types, together).
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    /// The model types the file is for: a config's text model's type, or a wrapper's.
    #[serde(default)]
    pub model_types: Vec<String>,
    pub norm_weight: Option<Said<NormWeight>>,
    pub attention_gate: Option<Said<AttentionGate>>,
    pub linear_gate: Option<Said<String>>,
    pub activation: Option<Said<String>>,
    pub final_norm: Option<Said<String>>,
    pub linear_rounding: Option<Said<LinearRounding>>,
    pub router_renorm: Option<Said<bool>>,
    pub rotary: Option<Said<Rotary>>,
    pub draft_layers: Option<Said<Draft>>,
    pub tied_head: Option<Said<TiedHead>>,
    pub unread: Option<Said<Vec<String>>>,
    /// The files these options are from.
    #[serde(skip)]
    pub files: Vec<&'static str>,
}

/// Each options file, parsed: its name and its options; an error names the file.
fn parsed() -> &'static Result<Vec<(&'static str, Options)>, String> {
    static ALL: OnceLock<Result<Vec<(&'static str, Options)>, String>> = OnceLock::new();
    ALL.get_or_init(|| {
        FILES
            .iter()
            .map(|(name, text)| {
                let mut o: Options = toml::from_str(text).map_err(|e| format!("glyd-engine/families/{name}: {e}"))?;
                o.files = vec![name];
                o.check().map_err(|e| format!("glyd-engine/families/{name}: {e}"))?;
                Ok((*name, o))
            })
            .collect()
    })
}

impl Options {
    /// The options of the config `c`: those of the files that name its text model's type or its own (a wrapper's). Err where a file does not parse, or
    /// two files say the same option.
    pub fn of(c: &ModelConfig) -> Result<Options, String> {
        let all = parsed().as_ref().map_err(Clone::clone)?;
        let types: Vec<&str> = [c.text_type.as_str(), c.model_type.as_str()].into_iter().filter(|t| !t.is_empty()).collect();
        let mut out = Options::default();
        for (_, o) in all.iter().filter(|(_, o)| o.model_types.iter().any(|t| types.contains(&t.as_str()))) {
            out.merge(o)?;
        }
        Ok(out)
    }

    /// `o`'s options added to these: an option said by both is an error.
    fn merge(&mut self, o: &Options) -> Result<(), String> {
        macro_rules! each {
            ($($f:ident),*) => {$(
                match (&self.$f, &o.$f) {
                    (Some(_), Some(_)) => return Err(format!("{} said by {} and by {}", stringify!($f), self.files.join(", "), o.files.join(", "))),
                    (None, Some(x)) => self.$f = Some(x.clone()),
                    _ => {}
                }
            )*};
        }
        each!(norm_weight, attention_gate, linear_gate, activation, final_norm, linear_rounding, router_renorm, rotary, draft_layers, tied_head, unread);
        self.model_types.extend(o.model_types.iter().cloned());
        self.files.extend(o.files.iter().copied());
        Ok(())
    }

    /// A file's own checks: the types it is for, each option's source a reference's file and lines, its numbers in range.
    fn check(&self) -> Result<(), String> {
        if self.model_types.is_empty() {
            return Err("model_types: no model type named".into());
        }
        for (name, source) in self.sources() {
            // (a reference, its file and the lines: "transformers src/.../x.py:10-20 (...)")
            let at = source.split_whitespace().nth(1).unwrap_or("");
            let lines = at.rsplit_once(':').map(|(_, l)| l).unwrap_or("");
            if lines.is_empty() || !lines.bytes().all(|b| b.is_ascii_digit() || b == b'-' || b == b',') {
                return Err(format!("{name}.source = {source:?}: not a reference's file and lines (\"REFERENCE path/file.py:LINES (what)\")"));
            }
        }
        if let Some(p) = self.rotary.as_ref().and_then(|r| r.is.partial) {
            if !(p > 0.0 && p <= 1.0) {
                return Err(format!("rotary.is.partial = {p}: not a share above 0 and up to 1"));
            }
        }
        if let Some(u) = &self.unread {
            if u.is.is_empty() || u.is.iter().any(|p| p.is_empty() || !p.ends_with('.')) {
                return Err(format!("unread.is = {:?}: not prefixes of tensors' names, each ending in a dot", u.is));
            }
        }
        for (name, a) in [("linear_gate", &self.linear_gate), ("activation", &self.activation)] {
            if let Some(g) = a {
                super::super::describe::act(&g.is).map_err(|e| format!("{name}.is: {}", e.msg))?;
            }
        }
        if let Some(f) = &self.final_norm {
            if f.is.is_empty() || f.is.contains('.') {
                return Err(format!("final_norm.is = {:?}: not a norm's name under the text model (its weight's, without .weight)", f.is));
            }
        }
        Ok(())
    }

    /// Each option said, and its source.
    pub fn sources(&self) -> Vec<(&'static str, &str)> {
        let mut v = Vec::new();
        macro_rules! each {
            ($($f:ident),*) => {$(
                if let Some(x) = &self.$f {
                    v.push((stringify!($f), x.source.as_str()));
                }
            )*};
        }
        each!(norm_weight, attention_gate, linear_gate, activation, final_norm, linear_rounding, router_renorm, rotary, draft_layers, tied_head, unread);
        v
    }

    /// The words a reading says of the options it took from these files.
    pub fn said(&self) -> Vec<String> {
        self.sources().into_iter().map(|(name, _)| format!("{name}: the family's options file ({})", self.files.join(", "))).collect()
    }
}

/// The words a refusal ends with where an option no file settles is one a family's options file can say.
pub fn add(option: &str) -> String {
    format!("; a family's options file settles it ({option}, glyd-engine/families/)")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every options file parses, names model types no other file names, and gives each option a source; every option is in the table of
    /// docs/kind-recognisers.md.
    #[test]
    fn the_options_files_are_read_and_each_type_is_one_files() {
        let all = parsed().as_ref().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(all.len(), FILES.len());
        let mut seen = std::collections::BTreeMap::new();
        for (name, o) in all {
            for t in &o.model_types {
                if let Some(other) = seen.insert(t.clone(), *name) {
                    panic!("model type {t}: named by {other} and by {name}");
                }
            }
            assert!(!o.sources().is_empty(), "{name}: no option");
        }
        let doc = std::fs::read_to_string(crate::addfamily::tree().join("../docs/kind-recognisers.md")).unwrap();
        for (name, _, _) in OPTIONS {
            assert!(doc.contains(&format!("`{name}`")), "docs/kind-recognisers.md: no row for the option {name}");
        }
    }

    /// A file of an unknown option, a choice that is none of its own, or a source with no lines is refused by its words.
    #[test]
    fn a_file_says_only_known_options_with_their_sources() {
        let bad = |t: &str| -> String {
            match toml::from_str::<Options>(t) {
                Err(e) => e.to_string(),
                Ok(o) => o.check().err().unwrap_or_default(),
            }
        };
        let src = "source = \"transformers src/x.py:1-2 (y)\"";
        assert!(bad(&format!("model_types = [\"a\"]\n[norm_weight]\nis = \"one_plus\"\n{src}")).is_empty());
        assert!(bad(&format!("model_types = [\"a\"]\n[norm_wieght]\nis = \"one_plus\"\n{src}")).contains("unknown field"));
        assert!(bad(&format!("model_types = [\"a\"]\n[norm_weight]\nis = \"two_plus\"\n{src}")).contains("unknown variant"));
        assert!(bad("model_types = [\"a\"]\n[norm_weight]\nis = \"one_plus\"\nsource = \"somewhere\"").contains("not a reference's file and lines"));
        assert!(bad(&format!("model_types = [\"a\"]\n[rotary]\nis = {{ partial = 2.0 }}\n{src}")).contains("not a share"));
        assert!(bad(&format!("model_types = [\"a\"]\n[rotary]\nis = {{ turns = \"last\" }}\n{src}")).contains("unknown variant"));
        assert!(bad(&format!("[norm_weight]\nis = \"one_plus\"\n{src}")).contains("no model type"));
    }
}
