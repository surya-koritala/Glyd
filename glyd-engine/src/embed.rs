//! Embedding models (#175): how a model's last hidden states become one vector, read from its release's files, and the vector's forms on the wire.
//!
//! A release is an embedding model where its files say how its rows are pooled: sentence-transformers' layout (`modules.json` names a Pooling module,
//! whose folder's `config.json` gives the mode, and a Normalize module after it), or the config's own `pooling` key (Nemotron Embed's `"avg"`, which
//! vLLM's embedding pooler normalises). Its attention reads every token from every other where its config says `is_causal: false` (`Spec::both_ways`):
//! the engine runs such an input in one pass, every row reading every key of it (src/dynamic/rows.rs `Dyn::hidden`). The engine gives each token's final
//! normed hidden state (`sched::ModelStep::hidden`); the pooling, the Dense modules after it, the normalisation and a cut to fewer dimensions are done
//! here, on the host, in f32 with f64 sums, as sentence-transformers' modules do them.
//!
//! A reranker is the same with a score head: sentence-transformers' CrossEncoder (`config_sentence_transformers.json`'s `model_type`), whose Dense
//! module after the pooling gives one score a label (`Rank`). Its input is a query and a document laid out as the release says: its Transformer module
//! takes them as messages (`sentence_bert_config.json`'s `message` modality), a `query` and a `document`, rendered by the release's chat template
//! (Nemotron 3.5 Rerank's `query: ...` / `passage: ...`) and tokenized with no special tokens added, as transformers' `apply_chat_template` does; else they
//! are its tokenizer's two texts, put together by its own pair template.
//!
//! A score head may be the checkpoint's own (transformers' `*ForSequenceClassification`), with sentence-transformers' files that name no pooling or with none
//! (`Spec::head`): ModernBERT's pools as its config says, then a product, its activation, a LayerNorm and the classifier; a decoder's is one product
//! (`score`) of the last token's row.

use crate::ffi::{err, Error, Result};
use serde_json::Value;
use std::path::Path;
use std::sync::OnceLock;

/// The text models that read their input both ways by their type, whose configs say no `is_causal` (transformers' attention class has it false):
/// EmbeddingGemma 2's and ModernBERT's.
pub const ENCODERS: [&str; 2] = ["embedding_gemma2_text", "modernbert"];

/// Whether a config's text model is an encoder by its type (`ENCODERS`): one published in 32-bit floats or float16 as often as in bf16, whose weights the
/// loader rounds to bf16 as it reads them.
pub fn is_encoder(config: &serde_json::Value) -> bool {
    let text = config.get("text_config").unwrap_or(config);
    text.get("model_type").and_then(serde_json::Value::as_str).is_some_and(|t| ENCODERS.contains(&t))
}

/// How the token rows of an input become one vector (sentence-transformers' Pooling modes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// The first token's row (`pooling_mode_cls_token`).
    Cls,
    /// The mean of the rows (`pooling_mode_mean_tokens`).
    Mean,
    /// Each dimension's largest value over the rows (`pooling_mode_max_tokens`).
    Max,
    /// The rows' sum over the square root of their count (`pooling_mode_mean_sqrt_len_tokens`).
    MeanSqrtLen,
    /// The mean weighted by place, row i (from 0) by i + 1 (`pooling_mode_weightedmean_tokens`).
    WeightedMean,
    /// The last token's row (`pooling_mode_lasttoken`): a causal model's, whose last row has read the whole input.
    LastToken,
}

impl Pooling {
    /// The mode by sentence-transformers' name for it (`pooling_mode` of its later configs) or a config's own word (Nemotron Embed's `avg`).
    pub fn named(n: &str) -> Option<Pooling> {
        Some(match n {
            "cls" | "cls_token" | "first" => Pooling::Cls,
            "mean" | "mean_tokens" | "avg" | "average" => Pooling::Mean,
            "max" | "max_tokens" => Pooling::Max,
            "mean_sqrt_len_tokens" | "mean_sqrt_len" => Pooling::MeanSqrtLen,
            "weightedmean" | "weightedmean_tokens" | "weighted_mean" => Pooling::WeightedMean,
            "lasttoken" | "last_token" | "last" => Pooling::LastToken,
            _ => return None,
        })
    }

    /// sentence-transformers' name of the mode.
    pub fn name(self) -> &'static str {
        match self {
            Pooling::Cls => "cls",
            Pooling::Mean => "mean",
            Pooling::Max => "max",
            Pooling::MeanSqrtLen => "mean_sqrt_len_tokens",
            Pooling::WeightedMean => "weightedmean",
            Pooling::LastToken => "lasttoken",
        }
    }
}

/// The flags of sentence-transformers' earlier Pooling configs, each with its mode.
const MODE_FLAGS: [(&str, Pooling); 6] = [
    ("pooling_mode_cls_token", Pooling::Cls),
    ("pooling_mode_mean_tokens", Pooling::Mean),
    ("pooling_mode_max_tokens", Pooling::Max),
    ("pooling_mode_mean_sqrt_len_tokens", Pooling::MeanSqrtLen),
    ("pooling_mode_weightedmean_tokens", Pooling::WeightedMean),
    ("pooling_mode_lasttoken", Pooling::LastToken),
];

/// What a Dense module does to each value after its product (sentence-transformers' `activation_function`, a torch module), or a reranker to its scores
/// (a CrossEncoder's `activation_fn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Identity,
    Tanh,
    Sigmoid,
    /// Over the scores of one input together (a reranker's of several labels).
    Softmax,
    /// The GELU by erf, and by tanh: a checkpoint's own head's (`classifier_activation`).
    Gelu,
    GeluTanh,
}

impl Act {
    /// The activation by the torch module's name a sentence-transformers config gives (`torch.nn.modules.linear.Identity`, `torch.nn.Tanh`, ...): None
    /// where it is none of these.
    pub fn named(n: &str) -> Option<Act> {
        Some(match n.rsplit('.').next().unwrap_or(n) {
            "Identity" => Act::Identity,
            "Tanh" => Act::Tanh,
            "Sigmoid" => Act::Sigmoid,
            "Softmax" => Act::Softmax,
            _ => return None,
        })
    }

    /// `v` through the activation, in place: each value alone, or (softmax) the values of one input together.
    pub fn apply(self, v: &mut [f32]) {
        match self {
            Act::Identity => {}
            Act::Tanh => v.iter_mut().for_each(|x| *x = x.tanh()),
            Act::Sigmoid => v.iter_mut().for_each(|x| *x = (1.0 / (1.0 + (-*x as f64).exp())) as f32),
            Act::Gelu => v.iter_mut().for_each(|x| *x = crate::runtime::reference::act(crate::runtime::kinds::Act::Gelu, *x)),
            Act::GeluTanh => v.iter_mut().for_each(|x| *x = crate::runtime::reference::act(crate::runtime::kinds::Act::GeluTanh, *x)),
            Act::Softmax => {
                let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum: f64 = v.iter().map(|&x| (x as f64 - top).exp()).sum();
                v.iter_mut().for_each(|x| *x = ((*x as f64 - top).exp() / sum) as f32);
            }
        }
    }
}

/// sentence-transformers' Dense module after the pooling: `act(W x + b)`, W [out, in] as its folder's `model.safetensors` holds it (as f32), its products
/// in f64 sums rounded once; a checkpoint's own head's (`Spec::head`) may have a LayerNorm after its activation.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    pub inputs: usize,
    pub outputs: usize,
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    pub act: Act,
    /// A LayerNorm after the activation, its weight [out] and its eps, no bias.
    norm: Option<(Vec<f32>, f32)>,
}

impl Dense {
    /// `x` (`inputs` values) through the module.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y: Vec<f32> = (0..self.outputs)
            .map(|j| {
                let row = &self.w[j * self.inputs..(j + 1) * self.inputs];
                let s: f64 = row.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum();
                (s + self.b.as_ref().map_or(0.0, |b| b[j] as f64)) as f32
            })
            .collect();
        self.act.apply(&mut y);
        if let Some((w, eps)) = &self.norm {
            let n = y.len() as f64;
            let mean = y.iter().map(|&x| x as f64).sum::<f64>() / n;
            let by = (y.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n + *eps as f64).sqrt();
            y.iter_mut().zip(w).for_each(|(x, &w)| *x = ((*x as f64 - mean) / by * w as f64) as f32);
        }
        y
    }
}

/// How a reranker's query and document make one input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PairForm {
    /// Two messages, roles `query` and `document`, rendered by the release's chat template, tokenized with no special tokens added (sentence-transformers'
    /// `message` modality, as the release's own recipe renders them with transformers' `apply_chat_template`).
    Messages,
    /// The tokenizer's two texts, put together by its own pair template (`Tok::encode_pair`: ModernBERT's `<bos> query <eos> document <eos>`).
    Texts,
}

/// A reranker's score head, as its release says it (sentence-transformers' CrossEncoder, or the checkpoint's own): the labels its last Dense module gives a
/// score each, the activation of its scores (`activation_fn`), how a query and a document are laid out.
#[derive(Clone, Debug, PartialEq)]
pub struct Rank {
    /// The labels, in the order of the scores (config.json's `id2label`; `LABEL_0` ... where it names none).
    pub labels: Vec<String>,
    /// What the release puts its raw scores through (`activation_fn`; where it says none, sentence-transformers' and vLLM's default: sigmoid for one
    /// label, softmax for more).
    pub act: Act,
    pub pairs: PairForm,
}

/// An embedding model as its release says it: the pooling, the Dense modules after it, the normalisation, the attention's direction, the vector's width, the
/// widths it may be cut to, the prompt put before every input; a reranker's score head.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub pooling: Pooling,
    /// sentence-transformers' Dense modules after the pooling, in order: their last one's outputs are the vector (a reranker's, its raw scores).
    pub dense: Vec<Dense>,
    /// The vector is divided by its Euclidean length (sentence-transformers' Normalize module after the pooling).
    pub normalize: bool,
    /// Every token reads every other, the tokens after it as well (the config's `is_causal: false`): an input is run in one pass.
    pub both_ways: bool,
    /// The width of a token's hidden state, which the pooling keeps (the model's hidden width).
    pub width: usize,
    /// A reranker (sentence-transformers' CrossEncoder): its labels, the activation of its scores, how its pairs are laid out. None: an embedding model.
    pub rank: Option<Rank>,
    /// The widths a vector may be cut to (Matryoshka: `matryoshka_dimensions`, or any for `is_matryoshka: true`, as vLLM reads them from the config); None:
    /// it may not be cut.
    pub matryoshka: Option<Vec<usize>>,
    /// The text put before every input and pooled with it (config_sentence_transformers.json's prompt named by its `default_prompt_name`); empty: none.
    pub prompt: String,
    /// The prompts the release names (config_sentence_transformers.json's `prompts`, sorted by name: Nemotron 3.5 Embed's `query` and `document`), one of
    /// which a request may ask for by name in place of the default (`prompt_named`).
    pub prompts: Vec<(String, String)>,
    /// The pooling reads the prompt's tokens too (the Pooling module's `include_prompt`); false: an input's first tokens, as many as its prompt's
    /// (`prompt_skip`), are left out of the pooling, as sentence-transformers leaves them out (the attention reads them all the same).
    pub include_prompt: bool,
    /// Where the pooling was read: `1_Pooling/config.json` (the module's folder) or `config.json`.
    pub from: String,
    /// The most tokens the release's files let an input have (sentence_bert_config.json's `max_seq_length`), where they say.
    pub release_most: Option<usize>,
    /// The most tokens an input may have on the engine that serves it (`set_most`).
    most: OnceLock<usize>,
}

/// What sentence-transformers' modules say of an embedding model: the pooling, whether it pools a prompt's tokens, the width it pools, the Dense modules
/// after it, whether the vector is normalised, the file the pooling was read from.
struct Modules {
    pooling: Pooling,
    include_prompt: bool,
    width: usize,
    dense: Vec<Dense>,
    normalize: bool,
    from: String,
}

/// A JSON value as compact text, for the words of an error.
fn json_text(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

/// A JSON file of `dir` (None where it is not there).
fn json_file(dir: &Path, f: &str) -> Result<Option<Value>> {
    match std::fs::read_to_string(dir.join(f)) {
        Ok(t) => serde_json::from_str(&t).map(Some).map_err(|e| Error(format!("{f}: {e}"))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => err(format!("{f}: {e}")),
    }
}

/// A sentence-transformers module's folder as modules.json names it: a plain name under the release (`1_Pooling`), nothing that leaves it.
fn plain_folder(p: &str) -> bool {
    !p.is_empty() && p.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

impl Spec {
    /// The embedding model the release in `dir` is (its `config.json`, `modules.json` and the sentence-transformers files beside them): None where it is a
    /// model that writes text (its files say no pooling). Err: an embedding model whose files say something not read yet, or a config whose attention reads
    /// both ways with no pooling said.
    pub fn read(dir: &Path) -> Result<Option<Spec>> {
        let cfg = json_file(dir, "config.json")?.ok_or_else(|| Error(format!("{}: no config.json", dir.display())))?;
        let text = cfg.get("text_config").filter(|t| t.is_object()).unwrap_or(&cfg);
        let key = |k: &str| text.get(k).or_else(|| cfg.get(k)).filter(|v| !v.is_null());
        let text_type = text.get("model_type").and_then(Value::as_str).unwrap_or("");
        let both_ways = match key("is_causal") {
            // (an encoder by its type, whose config says nothing of it: EmbeddingGemma 2's text model, whose attention transformers runs with no causal mask)
            None => ENCODERS.contains(&text_type),
            Some(v) => !v.as_bool().ok_or_else(|| Error("config.json: is_causal is not true or false".into()))?,
        };
        let hidden = key("hidden_size").and_then(Value::as_u64).map(|n| n as usize);
        let st = json_file(dir, "config_sentence_transformers.json")?;
        let mut cross = st.as_ref().and_then(|s| s.get("model_type")).and_then(Value::as_str) == Some("CrossEncoder");
        // (a class whose checkpoint has the score head: read where no module says a pooling)
        let arch = cfg.get("architectures").and_then(|a| a.get(0)).and_then(Value::as_str).unwrap_or("");
        let classifies = arch.ends_with("ForSequenceClassification");
        let listed = json_file(dir, "modules.json")?;
        let pools = listed
            .as_ref()
            .and_then(Value::as_array)
            .is_some_and(|m| m.iter().any(|e| e.get("type").and_then(Value::as_str).is_some_and(|t| t.rsplit('.').next() == Some("Pooling"))));
        let said = match listed {
            _ if classifies && !pools => {
                cross = true;
                Some(Self::head(dir, arch, text, hidden.ok_or_else(|| Error("config.json: a score head and no hidden_size".into()))?)?)
            }
            Some(m) => Self::modules(dir, &m, cross)?,
            None if cross => {
                return err(format!(
                    "config_sentence_transformers.json says a CrossEncoder, the release has no modules.json and its model ({arch:?}) is none whose \
                     checkpoint has a score head: its score head is not said"
                ))
            }
            None => match key("pooling") {
                Some(p) => {
                    let p = p.as_str().ok_or_else(|| Error("config.json: pooling is not a string".into()))?;
                    let mode =
                        Pooling::named(p).ok_or_else(|| Error(format!("config.json: pooling {p:?} is none of the modes read (cls, mean, max, lasttoken)")))?;
                    // (EmbeddingGemma 2's text model, as a GGUF of it gives its config: what is pooled is its projection's width)
                    let width = match key("embedding_dim").and_then(Value::as_u64).filter(|_| text_type == "embedding_gemma2_text") {
                        Some(n) => n as usize,
                        None => hidden.ok_or_else(|| Error("config.json: a pooling and no hidden_size".into()))?,
                    };
                    // (vLLM's pooler normalises an embedding model's vector unless told otherwise; the config says no more)
                    Some(Modules { pooling: mode, include_prompt: true, width, dense: Vec::new(), normalize: true, from: "config.json".to_string() })
                }
                None => None,
            },
        };
        let Some(Modules { pooling, include_prompt, mut width, mut dense, normalize, from }) = said else {
            if both_ways {
                return err(
                    "config.json says is_causal false (each token reads the tokens after it too) and the release says no pooling (no modules.json with \
                     a Pooling module, no `pooling` key): neither a model that writes text nor an embedding model whose vector is said",
                );
            }
            return Ok(None);
        };
        // (the model's own projection after its final norm, EmbeddingGemma 2's `embedding_projection`: a product of every token's row, which is the product
        // of their pooled row where the pooling is a weighted sum of the rows; done after the pooling here, the first of the Dense modules)
        if text_type == "embedding_gemma2_text" {
            let proj = Self::projection(dir, &cfg, text, hidden.ok_or_else(|| Error("config.json: an embedding projection and no hidden_size".into()))?)?;
            if proj.outputs != width || pooling == Pooling::Max {
                return err(format!(
                    "{from}: a pooling by {} of {width} dimensions after the model's projection to {}: the projection is made after a pooling that sums the rows",
                    pooling.name(),
                    proj.outputs
                ));
            }
            width = proj.inputs;
            dense.insert(0, proj);
        }
        if let Some(h) = hidden.filter(|&h| h != width) {
            return err(format!("{from}: vectors of {width} dimensions, where the model's hidden width is {h}"));
        }
        // (the prompt sentence-transformers puts before every input where the release names one: its tokens pooled with the text's unless include_prompt says not)
        let prompt = match st.as_ref().and_then(|s| s.get("default_prompt_name")).filter(|v| !v.is_null()) {
            Some(n) => {
                let n = n.as_str().ok_or_else(|| Error("config_sentence_transformers.json: default_prompt_name is not a string".into()))?;
                let p = st.as_ref().and_then(|s| s.get("prompts")).and_then(|p| p.get(n)).and_then(Value::as_str);
                p.ok_or_else(|| Error(format!("config_sentence_transformers.json: default_prompt_name {n:?} names no prompt")))?.to_string()
            }
            None => String::new(),
        };
        // (the prompts a request may name, as vLLM reads them for `input_type`: the string values of `prompts`)
        let mut prompts: Vec<(String, String)> = match st.as_ref().and_then(|s| s.get("prompts")) {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Object(o)) => o.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string()))).collect(),
            Some(_) => return err("config_sentence_transformers.json: prompts is not an object of names and texts"),
        };
        prompts.sort();
        let matryoshka = match (key("matryoshka_dimensions"), key("is_matryoshka").and_then(Value::as_bool)) {
            (Some(d), _) => Some(
                d.as_array()
                    .and_then(|a| a.iter().map(|x| x.as_u64().map(|n| n as usize)).collect::<Option<Vec<_>>>())
                    .ok_or_else(|| Error("config.json: matryoshka_dimensions is not a list of counts".into()))?,
            ),
            (None, Some(true)) => Some(Vec::new()),
            _ => None,
        };
        let bert = json_file(dir, "sentence_bert_config.json")?;
        if bert.as_ref().and_then(|b| b.get("do_lower_case")).and_then(Value::as_bool) == Some(true) {
            return err("sentence_bert_config.json: do_lower_case true: a text put into lower case before the tokenizer is not read yet");
        }
        let seq = bert.as_ref().and_then(|b| b.get("max_seq_length").and_then(Value::as_u64)).map(|n| n as usize);
        let rank = match cross {
            true => Some(Self::rank(&cfg, st.as_ref(), bert.as_ref(), dense.last().map_or(width, |d| d.outputs))?),
            false => None,
        };
        if rank.is_some() && (normalize || matryoshka.is_some()) {
            return err("a CrossEncoder with a Normalize module or Matryoshka widths: its scores are neither normalised nor cut");
        }
        // (Ministral 3's queries are scaled by position past `original_max_position_embeddings` (its `llama_4_scaling`), which the engine does not make: an
        // input is held below it, where the scale is 1)
        let scaled = key("llama_4_scaling")
            .filter(|l| l.get("beta").and_then(Value::as_f64).is_some_and(|b| b != 0.0))
            .and_then(|l| l.get("original_max_position_embeddings").and_then(Value::as_u64))
            .map(|n| n as usize);
        let release_most = match (seq, scaled) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let dense_said = dense.last().map(|d| d.outputs);
        if let (Some(w), None) = (dense_said, &rank) {
            if matryoshka.as_ref().is_some_and(|m| m.iter().any(|&d| d > w)) {
                return err(format!("config.json: matryoshka_dimensions past the vector's {w} dimensions (its last Dense module's)"));
            }
        }
        Ok(Some(Spec {
            pooling,
            dense,
            normalize,
            both_ways,
            width,
            rank,
            matryoshka,
            prompt,
            prompts,
            include_prompt,
            from,
            release_most,
            most: OnceLock::new(),
        }))
    }

    /// The score head in the checkpoint of `arch`, a `*ForSequenceClassification`, as transformers' class of the name runs it on the final normed rows:
    ///
    /// - ModernBERT's: the pooling `classifier_pooling` names (`cls` where it names none, or `mean`), then `head.dense`, `classifier_activation`,
    ///   `head.norm` (a LayerNorm) and `classifier`;
    /// - any other's: `score`, one product of the last token's row, or of the pooling the config's own `pooling` names.
    fn head(dir: &Path, arch: &str, text: &Value, hidden: usize) -> Result<Modules> {
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("the checkpoint: {e}")))?;
        let word = |k: &str, or: &str| -> Result<String> {
            match text.get(k).filter(|v| !v.is_null()) {
                None => Ok(or.to_string()),
                Some(v) => v.as_str().map(str::to_string).ok_or_else(|| Error(format!("config.json: {k} is not a string"))),
            }
        };
        let pooled = |k: &str, or: &str| -> Result<Pooling> {
            let n = word(k, or)?;
            Pooling::named(&n).ok_or_else(|| Error(format!("config.json: {k} {n:?} is none of the modes read (cls, mean, max, lasttoken)")))
        };
        // (a product by its name: [out, `inputs`], and its bias where it has one)
        let product = |name: &str, act: Act, norm: Option<(Vec<f32>, f32)>| -> Result<Dense> {
            let f = format!("{name}.weight");
            let (shape, w) = crate::formats::tensor(&ck, &f).ok_or_else(|| Error(format!("the checkpoint of a {arch} has no {f}, its score head's")))?;
            let [outputs, inputs] = shape[..] else { return err(format!("{f} of shape {shape:?}, where a product is")) };
            if inputs != hidden || outputs == 0 || norm.as_ref().is_some_and(|n| n.0.len() != outputs) {
                return err(format!("{f} of shape {shape:?}, where the model's hidden width is {hidden}"));
            }
            let b = crate::formats::tensor(&ck, &format!("{name}.bias")).map(|b| b.1);
            if b.as_ref().is_some_and(|b| b.len() != outputs) {
                return err(format!("{name}.bias is not {outputs} values"));
            }
            Ok(Dense { inputs, outputs, w, b, act, norm })
        };
        let (pooling, dense) = if arch == "ModernBertForSequenceClassification" {
            let a = word("classifier_activation", "gelu")?;
            let act = match a.as_str() {
                "gelu" => Act::Gelu,
                "gelu_pytorch_tanh" => Act::GeluTanh,
                "tanh" => Act::Tanh,
                _ => return err(format!("config.json: classifier_activation {a:?} is none read (gelu, gelu_pytorch_tanh, tanh)")),
            };
            let eps = text.get("norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32;
            let (_, w) = crate::formats::tensor(&ck, "head.norm.weight").ok_or_else(|| Error(format!("the checkpoint of a {arch} has no head.norm.weight")))?;
            if crate::formats::tensor(&ck, "head.norm.bias").is_some() {
                return err("head.norm.bias: a LayerNorm's bias in a score head is not read yet");
            }
            (pooled("classifier_pooling", "cls")?, vec![product("head.dense", act, Some((w, eps)))?, product("classifier", Act::Identity, None)?])
        } else {
            (pooled("pooling", "lasttoken")?, vec![product("score", Act::Identity, None)?])
        };
        Ok(Modules { pooling, include_prompt: true, width: hidden, dense, normalize: false, from: "config.json".to_string() })
    }

    /// A reranker's score head (`scores`: its last module's outputs, one a label): the labels from the config's `id2label` (the text model's, else the
    /// top level's), the activation from config_sentence_transformers.json's `activation_fn` (else the config's, where sentence-transformers' earlier
    /// releases wrote it, or what its `problem_type` implies), the pairs' layout from sentence_bert_config.json's modalities.
    fn rank(cfg: &Value, st: Option<&Value>, bert: Option<&Value>, scores: usize) -> Result<Rank> {
        let id2label = cfg.get("text_config").and_then(|t| t.get("id2label")).or_else(|| cfg.get("id2label")).and_then(Value::as_object);
        let labels: Vec<String> = match id2label {
            Some(o) => {
                let mut l: Vec<(u64, String)> = Vec::with_capacity(o.len());
                for (k, v) in o.iter() {
                    let i = k.parse::<u64>().map_err(|_| Error(format!("config.json: id2label key {k:?} is not a number")))?;
                    l.push((i, v.as_str().unwrap_or("").to_string()));
                }
                l.sort();
                if l.iter().enumerate().any(|(i, (k, _))| *k != i as u64) {
                    return err("config.json: id2label's keys are not 0, 1, ...");
                }
                l.into_iter().map(|x| x.1).collect()
            }
            None => (0..scores).map(|i| format!("LABEL_{i}")).collect(),
        };
        if labels.len() != scores {
            return err(format!("a CrossEncoder of {scores} scores (its last module's width) and {} labels in config.json's id2label", labels.len()));
        }
        let named = [
            ("config_sentence_transformers.json: activation_fn", st.and_then(|s| s.get("activation_fn"))),
            ("config.json: sentence_transformers.activation_fn", cfg.get("sentence_transformers").and_then(|s| s.get("activation_fn"))),
            ("config.json: sbert_ce_default_activation_function", cfg.get("sbert_ce_default_activation_function")),
        ];
        let act = match named.into_iter().find_map(|(at, v)| v.filter(|v| !v.is_null()).map(|v| (at, v))) {
            Some((at, a)) => {
                let a = a.as_str().ok_or_else(|| Error(format!("{at} is not a string")))?;
                Act::named(a)
                    .filter(|_| a.starts_with("torch.nn."))
                    .ok_or_else(|| Error(format!("{at} {a:?} is none of torch's Identity, Sigmoid, Softmax or Tanh")))?
            }
            None => match cfg.get("problem_type").and_then(Value::as_str) {
                Some("regression") => Act::Identity,
                Some("multi_label_classification") => Act::Sigmoid,
                _ if scores == 1 => Act::Sigmoid,
                _ => Act::Softmax,
            },
        };
        // (sentence-transformers' message modality: the pair as a `query` and a `document` message through the chat template, as vLLM reads it too; without
        // it, the tokenizer's two texts)
        let modalities = bert.and_then(|b| b.get("modality_config")).and_then(Value::as_object);
        if !modalities.is_some_and(|m| m.iter().any(|(k, _)| k == "message")) {
            return Ok(Rank { labels, act, pairs: PairForm::Texts });
        }
        if let Some(k) = bert.and_then(|b| b.get("processing_kwargs")).and_then(|p| p.get("chat_template")).filter(|v| !v.is_null()) {
            let named = k.get("chat_template").and_then(Value::as_str).filter(|n| !n.is_empty() && *n != "default");
            if named.is_some() || k.as_object().is_some_and(|o| o.iter().any(|(n, _)| n != "chat_template")) {
                return err(format!(
                    "sentence_bert_config.json: processing_kwargs.chat_template {}: a named template or settings of the template are not read yet",
                    json_text(k)
                ));
            }
        }
        Ok(Rank { labels, act, pairs: PairForm::Messages })
    }

    /// The pooling of sentence-transformers' layout (`m`: modules.json): a Transformer module, a Pooling module (its mode, whether it pools a prompt's tokens,
    /// its width, from its folder's config.json), the Dense modules after it (each its folder's config.json and weights), a Normalize module after them or
    /// none (a CrossEncoder's (`cross`) has none: its last Dense module gives the scores). None where no Pooling module is named.
    fn modules(dir: &Path, m: &Value, cross: bool) -> Result<Option<Modules>> {
        let list = m.as_array().ok_or_else(|| Error("modules.json is not a list".into()))?;
        let (mut pool, mut dense, mut normalize) = (None, Vec::new(), false);
        for (i, e) in list.iter().enumerate() {
            let ty = e.get("type").and_then(Value::as_str).unwrap_or("");
            let path = e.get("path").and_then(Value::as_str).unwrap_or("");
            match ty.rsplit('.').next().unwrap_or(ty) {
                "Transformer" if pool.is_none() => {}
                "Pooling" if pool.is_none() && !plain_folder(path) => {
                    return err(format!("modules.json: the Pooling module's folder {path:?} is not a folder of the release"))
                }
                "Pooling" if pool.is_none() => pool = Some(path),
                "Dense" if pool.is_some() && !normalize && !plain_folder(path) => {
                    return err(format!("modules.json: the Dense module's folder {path:?} is not a folder of the release"))
                }
                "Dense" if pool.is_some() && !normalize => dense.push(Self::dense(dir, path)?),
                "Normalize" if pool.is_some() && !normalize && !cross => normalize = true,
                other => {
                    return err(format!(
                        "modules.json: module {i} is sentence-transformers' {other} ({path:?}), which is not read yet here: an embedding model of a \
                         Transformer, a Pooling module, Dense modules and a Normalize module is, and a CrossEncoder of a Transformer, a Pooling module and \
                         Dense modules"
                    ))
                }
            }
        }
        let Some(path) = pool else {
            if cross {
                return err("modules.json names no Pooling module in a CrossEncoder, and its model is none whose checkpoint has a score head \
                     (transformers' *ForSequenceClassification)");
            }
            return Ok(None);
        };
        if cross && dense.is_empty() {
            return err("a CrossEncoder with no Dense module after its pooling: no score head is said");
        }
        let f = format!("{path}/config.json");
        let pc = json_file(dir, &f)?.ok_or_else(|| Error(format!("modules.json names a Pooling module in {path}, which has no config.json")))?;
        let modes: Vec<Pooling> = match pc.get("pooling_mode") {
            Some(Value::String(s)) => vec![Pooling::named(s).ok_or_else(|| Error(format!("{f}: pooling_mode {s:?} is none sentence-transformers has")))?],
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| x.as_str().and_then(Pooling::named).ok_or_else(|| Error(format!("{f}: pooling_mode {x} is none sentence-transformers has"))))
                .collect::<Result<_>>()?,
            _ => MODE_FLAGS.iter().filter(|(k, _)| pc.get(*k).and_then(Value::as_bool) == Some(true)).map(|x| x.1).collect(),
        };
        let mode = match modes[..] {
            [m] => m,
            [] => return err(format!("{f}: no pooling mode set")),
            _ => return err(format!("{f}: {} pooling modes, whose vectors are put side by side: not read yet", modes.len())),
        };
        let width = pc
            .get("word_embedding_dimension")
            .or_else(|| pc.get("embedding_dimension"))
            .and_then(Value::as_u64)
            .ok_or_else(|| Error(format!("{f}: no word_embedding_dimension")))? as usize;
        let include_prompt = pc.get("include_prompt").and_then(Value::as_bool).unwrap_or(true);
        // (each Dense module takes the one before it's outputs, the first the pooled vector)
        let mut into = width;
        for d in &dense {
            if d.inputs != into {
                return err(format!("modules.json: a Dense module of {} inputs after {into} values", d.inputs));
            }
            into = d.outputs;
        }
        Ok(Some(Modules { pooling: mode, include_prompt, width, dense, normalize, from: f }))
    }

    /// The model's projection after its final norm (EmbeddingGemma 2's `embedding_projection`, [embedding_dim, hidden], no bias), from the release's
    /// checkpoint, under the text model's names (`language_model.` where the wrapper's base model is saved alone, `EmbeddingGemma2Model`).
    fn projection(dir: &Path, cfg: &Value, text: &Value, hidden: usize) -> Result<Dense> {
        let outputs =
            text.get("embedding_dim").and_then(Value::as_u64).filter(|&n| n > 0).ok_or_else(|| Error("config.json: no embedding_dim".into()))? as usize;
        let arch = cfg.get("architectures").and_then(|a| a.get(0)).and_then(Value::as_str).unwrap_or("");
        let name =
            if arch == "EmbeddingGemma2Model" { "language_model.embedding_projection.weight" } else { "model.language_model.embedding_projection.weight" };
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("the checkpoint: {e}")))?;
        let Some((shape, w)) = crate::formats::tensor(&ck, name) else { return err(format!("the checkpoint has no {name}, the model's embedding projection")) };
        if shape != [outputs, hidden] {
            return err(format!("{name} of shape {shape:?}, where the config says [{outputs}, {hidden}]"));
        }
        Ok(Dense { inputs: hidden, outputs, w, b: None, act: Act::Identity, norm: None })
    }

    /// A Dense module of the release, from its folder `path`: its `config.json` (in and out features, the bias, the activation) and its weights
    /// (`model.safetensors`: `linear.weight` [out, in], `linear.bias` [out] where it has one; f32, bf16 or f16, read as f32).
    fn dense(dir: &Path, path: &str) -> Result<Dense> {
        let f = format!("{path}/config.json");
        let c = json_file(dir, &f)?.ok_or_else(|| Error(format!("modules.json names a Dense module in {path}, which has no config.json")))?;
        let n = |k: &str| c.get(k).and_then(Value::as_u64).map(|x| x as usize).filter(|&x| x > 0).ok_or_else(|| Error(format!("{f}: no {k}")));
        let (inputs, outputs) = (n("in_features")?, n("out_features")?);
        let bias = c.get("bias").and_then(Value::as_bool).unwrap_or(true);
        // (sentence-transformers' default activation of a Dense module is Tanh)
        let a = c.get("activation_function").and_then(Value::as_str).unwrap_or("torch.nn.modules.activation.Tanh");
        let act = Act::named(a)
            .filter(|x| *x != Act::Softmax && a.starts_with("torch.nn."))
            .ok_or_else(|| Error(format!("{f}: activation_function {a:?} is none of torch's Identity, Tanh or Sigmoid")))?;
        let file = dir.join(path).join("model.safetensors");
        if !file.exists() {
            return err(format!("{path}: no model.safetensors (a Dense module's weights in another form are not read)"));
        }
        let st = glyd_gpu::safetensors::File::open(&file).map_err(|e| Error(e.to_string()))?;
        let read = |name: &str, shape: &[u64]| -> Result<Option<Vec<f32>>> {
            let Some(t) = st.get(name) else { return Ok(None) };
            if t.shape != shape {
                return err(format!("{path}/model.safetensors: {name} of shape {:?}, where its config says {shape:?}", t.shape));
            }
            let b = st.read(t).map_err(|e| Error(e.to_string()))?;
            Ok(Some(match t.dtype.as_str() {
                "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
                "F16" => b.chunks_exact(2).map(|c| crate::gguf::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                d => return err(format!("{path}/model.safetensors: {name} is {d}, not f32, bf16 or f16")),
            }))
        };
        let w = read("linear.weight", &[outputs as u64, inputs as u64])?.ok_or_else(|| Error(format!("{path}/model.safetensors: no linear.weight")))?;
        let b = match bias {
            true => Some(
                read("linear.bias", &[outputs as u64])?.ok_or_else(|| Error(format!("{path}/model.safetensors: no linear.bias, where its config says one")))?,
            ),
            false => None,
        };
        if st.tensors.len() != 1 + b.is_some() as usize {
            return err(format!("{path}/model.safetensors: tensors besides linear.weight and linear.bias"));
        }
        Ok(Dense { inputs, outputs, w, b, act, norm: None })
    }

    /// The prompt a request names (`input_type`, as vLLM's and Cohere's embedding requests and NVIDIA's embedding API name it): the release's prompt of
    /// that name; None: the default prompt. Err: a name the release does not give, in vLLM's words.
    pub fn prompt_named(&self, name: Option<&str>) -> std::result::Result<&str, String> {
        let Some(n) = name else { return Ok(&self.prompt) };
        if self.prompts.is_empty() {
            return Err(format!("Unsupported input_type {n:?}. This model does not define any input_type task instructions."));
        }
        // (NVIDIA's embedding API names a document `passage`: the release's `document` prompt where it gives none of that name)
        let find = |k: &str| self.prompts.iter().find(|p| p.0 == k);
        match find(n).or_else(|| if n == "passage" { find("document") } else { None }) {
            Some(p) => Ok(&p.1),
            None => {
                Err(format!("Unsupported input_type {n:?}. Supported values: {}", self.prompts.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", ")))
            }
        }
    }

    /// How many of an input's first tokens the pooling leaves out, where the input is a text with `prompt` before it whose tokens alone, as the input's
    /// are made, are `prompt_tokens`, `trailing` saying whether the last of them is a special token the tokenizer added after the text: none where the
    /// pooling reads the prompt (`include_prompt`) or there is none; else sentence-transformers' count (`Transformer._get_prompt_length`): the prompt's
    /// tokens, less that trailing special token (the input has its own after its text).
    pub fn prompt_skip(&self, prompt: &str, prompt_tokens: usize, trailing: bool) -> usize {
        match self.include_prompt || prompt.is_empty() {
            true => 0,
            false if trailing => prompt_tokens.saturating_sub(1),
            false => prompt_tokens,
        }
    }

    /// The most tokens an input may have on the engine that serves the model (`engine`: a pass's rows where the model reads both ways, else its context), and
    /// no more than the release's files say. Set once.
    pub fn set_most(&self, engine: usize) {
        let _ = self.most.set(engine.min(self.release_most.unwrap_or(usize::MAX)));
    }

    /// The most tokens an input may have (no bound until `set_most`).
    pub fn most(&self) -> usize {
        self.most.get().copied().unwrap_or(usize::MAX)
    }

    /// The vector's width: the last Dense module's outputs (a reranker's, its labels), else the pooled width.
    pub fn dims(&self) -> usize {
        self.dense.last().map_or(self.width, |d| d.outputs)
    }

    /// One vector of `rows` (each token's final hidden state, `width` values a token, in order), as the release pools them, through its Dense modules,
    /// normalised where it says so. A reranker's: its raw scores, one a label (the activation is the request's to ask: `Rank::act`).
    pub fn pool(&self, rows: &[f32]) -> Result<Vec<f32>> {
        self.pool_after(rows, 0)
    }

    /// `pool` with the first `skip` tokens left out of the pooling (`prompt_skip`: a prompt the release's pooling does not read), as sentence-transformers'
    /// Pooling masks them: the mean, its square-root form, the weighted mean (each token's weight its place in the input) and the max of the tokens after
    /// them; the first token's state (`cls`) and the last's as they are. An input with no token past them gives no vector.
    pub fn pool_after(&self, rows: &[f32], skip: usize) -> Result<Vec<f32>> {
        let w = self.width;
        if w == 0 || rows.is_empty() || rows.len() % w != 0 {
            return err(format!("{} values of hidden states, where a token has {w}", rows.len()));
        }
        if skip > 0 && skip >= rows.len() / w && !matches!(self.pooling, Pooling::Cls | Pooling::LastToken) {
            return err(format!("an input of {} tokens, all of them its prompt's, which the pooling leaves out: give text after the prompt", rows.len() / w));
        }
        let mut v = pool_from(self.pooling, rows, w, skip);
        for d in &self.dense {
            v = d.apply(&v);
        }
        if self.normalize {
            normalize(&mut v);
        }
        if v.iter().any(|x| !x.is_finite()) {
            return err("the model's vector is not finite");
        }
        Ok(v)
    }

    /// Whether a request may cut the vector to `dims` dimensions: Err with why not, in vLLM's words (the model `name`'s).
    pub fn cut_check(&self, dims: i64, name: &str) -> std::result::Result<usize, String> {
        let Some(allowed) = &self.matryoshka else {
            return Err(format!(
                "Model {name:?} does not support Matryoshka embeddings; dimensions must be unset (received dimensions={dims}): its release says no widths \
                 it may be cut to (matryoshka_dimensions or is_matryoshka in config.json)."
            ));
        };
        if dims < 1 || dims as usize > self.dims() {
            return Err(format!("Model {name:?} only supports dimensions in range [1, {}], got {dims}.", self.dims()));
        }
        if !allowed.is_empty() && !allowed.contains(&(dims as usize)) {
            return Err(format!("Model {name:?} only supports Matryoshka dimensions {allowed:?}, got {dims}."));
        }
        Ok(dims as usize)
    }

    /// `v` cut to its first `dims` dimensions, normalised again where the model normalises (vLLM cuts before its normalisation).
    pub fn cut(&self, mut v: Vec<f32>, dims: usize) -> Vec<f32> {
        if dims < v.len() {
            v.truncate(dims);
            if self.normalize {
                normalize(&mut v);
            }
        }
        v
    }
}

/// One vector of `rows` (`w` values a row) by `mode`, in f64 sums rounded once to f32.
pub fn pool(mode: Pooling, rows: &[f32], w: usize) -> Vec<f32> {
    pool_from(mode, rows, w, 0)
}

/// `pool` of the tokens from `skip` on (`Spec::pool_after`); the first token's state and the last's as they are.
pub fn pool_from(mode: Pooling, rows: &[f32], w: usize, skip: usize) -> Vec<f32> {
    let n = rows.len() / w;
    let row = |i: usize| &rows[i * w..(i + 1) * w];
    let skip = skip.min(n.saturating_sub(1));
    match mode {
        Pooling::Cls => row(0).to_vec(),
        Pooling::LastToken => row(n - 1).to_vec(),
        Pooling::Max => (0..w).map(|j| (skip..n).map(|i| rows[i * w + j]).fold(f32::NEG_INFINITY, f32::max)).collect(),
        Pooling::Mean | Pooling::MeanSqrtLen | Pooling::WeightedMean => {
            let (mut sum, mut total) = (vec![0f64; w], 0f64);
            for i in skip..n {
                let k = if mode == Pooling::WeightedMean { (i + 1) as f64 } else { 1.0 };
                total += k;
                for (s, &x) in sum.iter_mut().zip(row(i)) {
                    *s += k * x as f64;
                }
            }
            let by = if mode == Pooling::MeanSqrtLen { ((n - skip) as f64).sqrt() } else { total };
            sum.iter().map(|s| (s / by) as f32).collect()
        }
    }
}

/// `v` divided by its Euclidean length (at least 1e-12, as torch's `normalize` takes it).
pub fn normalize(v: &mut [f32]) {
    let len = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x = (*x as f64 / len) as f32;
    }
}

/// A vector as a JSON list of numbers, each the shortest decimal that reads back as the same f32.
pub fn json_floats(v: &[f32]) -> String {
    let mut s = String::with_capacity(v.len() * 12 + 2);
    push_floats(&mut s, v);
    s
}

/// The most bytes one number of `json_floats` takes, with the comma after it: f32's shortest form that reads back the same, in exponent form below 1e-4
/// and from 1e16 (Rust's `{:?}`), at most 19 characters (`-1234567900000000.0`, `-1.1754942e-38`).
pub const FLOAT_BYTES: usize = 20;

/// `json_floats` written at the end of `s`.
pub fn push_floats(s: &mut String, v: &[f32]) {
    use std::fmt::Write;
    s.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{x:?}");
    }
    s.push(']');
}

/// A vector as OpenAI's `encoding_format: "base64"` has it: its f32 values' little-endian bytes in standard base64 with padding.
pub fn base64(v: &[f32]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for (k, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            out.push(if k <= c.len() { ABC[(n >> shift & 63) as usize] as char } else { '=' });
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Three tokens of two dimensions each: [1, 2], [3, 4], [5, 6].
    const ROWS: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

    fn close(a: &[f32], b: &[f32]) {
        assert!(a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-6 * y.abs().max(1.0)), "{a:?} against {b:?}");
    }

    /// No number of a vector as JSON passes `FLOAT_BYTES` with its comma: every exponent and the longest digits, both signs, and a sweep of the bit patterns.
    #[test]
    fn a_number_of_a_vector_is_at_most_float_bytes() {
        let longest = |x: f32| json_floats(&[x]).len() - 2 + 1;
        for x in [f32::MAX, f32::MIN, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1.234_567_9e15, -1.234_567_9e15, -9.999_999e15, -1.234_567_9e-5, 1e-45, -1e-45] {
            assert!(longest(x) <= FLOAT_BYTES, "{x:?}: {}", longest(x));
        }
        let mut worst = 0;
        for bits in (0..=u32::MAX).step_by(9_973) {
            let x = f32::from_bits(bits);
            if x.is_finite() {
                worst = worst.max(longest(x));
            }
        }
        assert!(worst <= FLOAT_BYTES, "{worst}");
    }

    /// Each mode against the vector worked out by hand on three rows.
    #[test]
    fn each_pooling_is_the_hand_computed_vector() {
        close(&pool(Pooling::Cls, &ROWS, 2), &[1.0, 2.0]);
        close(&pool(Pooling::LastToken, &ROWS, 2), &[5.0, 6.0]);
        close(&pool(Pooling::Mean, &ROWS, 2), &[3.0, 4.0]);
        close(&pool(Pooling::Max, &[1.0, 7.0, 3.0, -4.0, 2.0, 6.0], 2), &[3.0, 7.0]);
        // (sum [9, 12] over sqrt 3)
        close(&pool(Pooling::MeanSqrtLen, &ROWS, 2), &[9.0 / 3f32.sqrt(), 12.0 / 3f32.sqrt()]);
        // (weights 1, 2, 3: [1 + 6 + 15, 2 + 8 + 18] / 6)
        close(&pool(Pooling::WeightedMean, &ROWS, 2), &[22.0 / 6.0, 28.0 / 6.0]);
        // (one row: every mode is that row)
        for m in [Pooling::Cls, Pooling::Mean, Pooling::Max, Pooling::WeightedMean, Pooling::LastToken] {
            close(&pool(m, &[0.5, -2.0], 2), &[0.5, -2.0]);
        }
    }

    fn spec(pooling: Pooling, normalize: bool) -> Spec {
        Spec {
            pooling,
            dense: Vec::new(),
            normalize,
            both_ways: false,
            width: 2,
            rank: None,
            matryoshka: None,
            prompt: String::new(),
            prompts: Vec::new(),
            include_prompt: true,
            from: "test".into(),
            release_most: None,
            most: OnceLock::new(),
        }
    }

    /// The mean [3, 4] normalised is [0.6, 0.8]; a cut to one dimension of a normalised vector is normalised again; the length of a zero vector is held at 1e-12.
    #[test]
    fn a_vector_is_normalised_and_cut_as_the_release_says() {
        close(&spec(Pooling::Mean, true).pool(&ROWS).unwrap(), &[0.6, 0.8]);
        close(&spec(Pooling::Mean, false).pool(&ROWS).unwrap(), &[3.0, 4.0]);
        close(&spec(Pooling::Cls, true).pool(&ROWS).unwrap(), &[1.0 / 5f32.sqrt(), 2.0 / 5f32.sqrt()]);
        close(&spec(Pooling::Mean, true).cut(vec![0.6, 0.8], 1), &[1.0]);
        close(&spec(Pooling::Mean, false).cut(vec![3.0, 4.0], 1), &[3.0]);
        let mut z = vec![0.0f32, 0.0];
        normalize(&mut z);
        assert_eq!(z, [0.0, 0.0]);
        assert!(spec(Pooling::Mean, true).pool(&ROWS[..5]).is_err(), "rows that are not whole tokens");
        assert!(spec(Pooling::Mean, true).pool(&[]).is_err());
        assert!(spec(Pooling::Mean, false).pool(&[f32::NAN, 0.0]).is_err());
    }

    /// `dimensions` only where the release says the vector may be cut, within its width, and to a listed width where it lists them.
    #[test]
    fn a_cut_is_taken_only_where_the_release_allows_it() {
        let mut s = spec(Pooling::Mean, true);
        assert!(s.cut_check(1, "m").unwrap_err().contains("does not support Matryoshka"));
        s.matryoshka = Some(Vec::new());
        assert_eq!(s.cut_check(1, "m"), Ok(1));
        assert!(s.cut_check(3, "m").unwrap_err().contains("range [1, 2], got 3"));
        assert!(s.cut_check(0, "m").is_err());
        s.matryoshka = Some(vec![2]);
        assert!(s.cut_check(1, "m").unwrap_err().contains("Matryoshka dimensions [2], got 1"));
        assert_eq!(s.cut_check(2, "m"), Ok(2));
    }

    /// The bytes of 1.0f32 (00 00 80 3f) are "AACAPw=="; of [1.0, -2.0] (00 00 80 3f 00 00 00 c0) "AACAPwAAAMA=". JSON numbers read back as the same f32.
    #[test]
    fn the_wire_forms_of_a_vector() {
        assert_eq!(base64(&[1.0]), "AACAPw==");
        assert_eq!(base64(&[1.0, -2.0]), "AACAPwAAAMA=");
        assert_eq!(base64(&[1.0, -2.0, 0.5]), "AACAPwAAAMAAAAA/");
        assert_eq!(json_floats(&[0.6, -0.8, 1e-7, 1.0]), "[0.6,-0.8,1e-7,1.0]");
        let v = [0.123_456_79f32, -3.3e-5, 1.0];
        let back: Vec<f32> = json_floats(&v).trim_matches(['[', ']']).split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(back, v);
    }

    fn release(files: &[(&str, &str)]) -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("glyd-embed-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        for (f, t) in files {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, t).unwrap();
        }
        d
    }

    const MODULES: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},
        {"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},
        {"idx":2,"name":"2","path":"2_Normalize","type":"sentence_transformers.models.Normalize"}]"#;

    /// sentence-transformers 6's names of the modules, with no Normalize.
    const MODULES_NO_NORMALIZE: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},
        {"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.sentence_transformer.modules.pooling.Pooling"}]"#;

    /// sentence-transformers' layout in both of its configs' forms (the earlier flags, the later `pooling_mode`), the Normalize module, the attention's
    /// direction from `is_causal`, the default prompt, the release's bound on an input; the config's own `pooling` key; a model that writes text.
    #[test]
    fn the_pooling_is_read_from_the_release() {
        let flags = r#"{"word_embedding_dimension":4,"pooling_mode_cls_token":false,"pooling_mode_mean_tokens":true,"pooling_mode_max_tokens":false,
            "pooling_mode_mean_sqrt_len_tokens":false,"pooling_mode_weightedmean_tokens":false,"pooling_mode_lasttoken":false,"include_prompt":true}"#;
        let d = release(&[
            ("config.json", r#"{"hidden_size":4,"is_causal":false,"pooling":"avg","llama_4_scaling":{"beta":0.1,"original_max_position_embeddings":16384}}"#),
            ("modules.json", MODULES),
            ("1_Pooling/config.json", flags),
            ("config_sentence_transformers.json", r#"{"prompts":{"query":"query: ","document":"passage: "},"default_prompt_name":null}"#),
            ("sentence_bert_config.json", r#"{"max_seq_length":32768}"#),
        ]);
        let s = Spec::read(&d).unwrap().unwrap();
        assert_eq!(
            (s.pooling, s.normalize, s.both_ways, s.width, s.prompt.as_str(), s.from.as_str(), s.release_most),
            (Pooling::Mean, true, true, 4, "", "1_Pooling/config.json", Some(16384))
        );
        // (the named prompts, sorted; asked for by name, `passage` for `document`)
        let named = |n: &str| s.prompts.iter().find(|p| p.0 == n).map(|p| p.1.as_str());
        assert_eq!((s.prompts.len(), named("document"), named("query")), (2, Some("passage: "), Some("query: ")));
        assert_eq!((s.prompt_named(None), s.prompt_named(Some("query")), s.prompt_named(Some("passage"))), (Ok(""), Ok("query: "), Ok("passage: ")));
        assert!(s.prompt_named(Some("search_query")).unwrap_err().contains("Supported values: document, query"));
        s.set_most(512);
        assert_eq!(s.most(), 512);
        // (the later form, no Normalize module, a default prompt, causal)
        let d = release(&[
            ("config.json", r#"{"text_config":{"hidden_size":3},"matryoshka_dimensions":[3,2]}"#),
            ("modules.json", MODULES_NO_NORMALIZE),
            ("1_Pooling/config.json", r#"{"embedding_dimension":3,"pooling_mode":"lasttoken","include_prompt":true}"#),
            ("config_sentence_transformers.json", r#"{"prompts":{"query":"Instruct: find\nQuery: "},"default_prompt_name":"query"}"#),
        ]);
        let s = Spec::read(&d).unwrap().unwrap();
        assert_eq!((s.pooling, s.normalize, s.both_ways, s.width, s.prompt.as_str()), (Pooling::LastToken, false, false, 3, "Instruct: find\nQuery: "));
        assert_eq!(s.matryoshka, Some(vec![3, 2]));
        // (no sentence-transformers files: the config's own key, normalised)
        let s = Spec::read(&release(&[("config.json", r#"{"hidden_size":8,"is_causal":false,"pooling":"avg"}"#)])).unwrap().unwrap();
        assert_eq!((s.pooling, s.normalize, s.both_ways, s.width, s.from.as_str()), (Pooling::Mean, true, true, 8, "config.json"));
        // (a model that writes text)
        assert_eq!(Spec::read(&release(&[("config.json", r#"{"hidden_size":8}"#)])).unwrap(), None);
    }

    /// What is not read yet is refused by name: a Dense module, two modes side by side, a width that is not the model's, a config that reads both ways
    /// and says no pooling, a folder that leaves the release. (A pooling that leaves the prompt out beside a prompt is read.)
    #[test]
    fn what_is_not_read_is_refused_in_words() {
        let pooling = r#"{"word_embedding_dimension":4,"pooling_mode_mean_tokens":true}"#;
        let other = MODULES.replace("2_Normalize", "2_LayerNorm").replace("models.Normalize", "models.LayerNorm");
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4}"#), ("modules.json", &other), ("1_Pooling/config.json", pooling)])).unwrap_err();
        assert!(e.msg.contains("LayerNorm") && e.msg.contains("not read yet"), "{e}");
        let two = r#"{"word_embedding_dimension":4,"pooling_mode_mean_tokens":true,"pooling_mode_max_tokens":true}"#;
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4}"#), ("modules.json", MODULES), ("1_Pooling/config.json", two)])).unwrap_err();
        assert!(e.msg.contains("2 pooling modes"), "{e}");
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":5}"#), ("modules.json", MODULES), ("1_Pooling/config.json", pooling)])).unwrap_err();
        assert!(e.msg.contains("hidden width is 5"), "{e}");
        // (a pooling that leaves the prompt out beside a default prompt: read, its prompt's tokens left out of the pooling)
        let s = Spec::read(&release(&[
            ("config.json", r#"{"hidden_size":4}"#),
            ("modules.json", MODULES),
            ("1_Pooling/config.json", r#"{"word_embedding_dimension":4,"pooling_mode":"mean","include_prompt":false}"#),
            ("config_sentence_transformers.json", r#"{"prompts":{"q":"q: "},"default_prompt_name":"q"}"#),
        ]))
        .unwrap()
        .unwrap();
        assert!(!s.include_prompt && s.prompt == "q: " && s.prompt_named(Some("q")) == Ok("q: "));
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4,"is_causal":false}"#)])).unwrap_err();
        assert!(e.msg.contains("is_causal false") && e.msg.contains("no pooling"), "{e}");
        let away = MODULES.replace("1_Pooling", "../x");
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4}"#), ("modules.json", &away)])).unwrap_err();
        assert!(e.msg.contains("not a folder of the release"), "{e}");
    }

    /// A prompt left out of the pooling (sentence-transformers' `include_prompt` false): the first tokens, the prompt's tokens less the special token a
    /// tokenizer adds after a text (none less where it adds none after, a tokenizer of a beginning-of-text token alone), are not in the mean, its square-root form, the weighted mean (whose weights are the
    /// tokens' places in the input) or the max; the first token's state and the last's are as they are; an input of the prompt alone gives no vector.
    #[test]
    fn a_prompt_left_out_of_the_pooling() {
        let rows: Vec<f32> = (0..5).flat_map(|i| [i as f32, 10.0 * i as f32]).collect();
        assert_eq!(pool_from(Pooling::Mean, &rows, 2, 2), vec![3.0, 30.0]);
        assert_eq!(pool_from(Pooling::MeanSqrtLen, &rows, 2, 2), vec![(9.0 / 3f64.sqrt()) as f32, (90.0 / 3f64.sqrt()) as f32]);
        // (weights 3, 4 and 5 on tokens 2, 3 and 4)
        assert_eq!(pool_from(Pooling::WeightedMean, &rows, 2, 2), vec![(6.0 + 12.0 + 20.0) / 12.0, (60.0 + 120.0 + 200.0) / 12.0]);
        assert_eq!(pool_from(Pooling::Max, &rows, 2, 2), vec![4.0, 40.0]);
        assert_eq!((pool_from(Pooling::Cls, &rows, 2, 2), pool_from(Pooling::LastToken, &rows, 2, 2)), (vec![0.0, 0.0], vec![4.0, 40.0]));
        assert_eq!(pool_from(Pooling::Mean, &rows, 2, 0), pool(Pooling::Mean, &rows, 2));
        let d = release(&[
            ("config.json", r#"{"hidden_size":2}"#),
            ("modules.json", MODULES_NO_NORMALIZE),
            ("1_Pooling/config.json", r#"{"word_embedding_dimension":2,"pooling_mode":"mean","include_prompt":false}"#),
            ("config_sentence_transformers.json", r#"{"prompts":{"q":"q: "},"default_prompt_name":null}"#),
        ]);
        let s = Spec::read(&d).unwrap().unwrap();
        assert_eq!((s.prompt_skip("q: ", 4, true), s.prompt_skip("q: ", 4, false), s.prompt_skip("", 4, true)), (3, 4, 0));
        assert_eq!(s.pool_after(&rows, 3).unwrap(), vec![3.5, 35.0]);
        assert!(s.pool_after(&rows, 5).unwrap_err().msg.contains("all of them its prompt's"));
        let mut kept = s.clone();
        kept.include_prompt = true;
        assert_eq!(kept.prompt_skip("q: ", 4, true), 0);
    }

    /// A safetensors file of f32 tensors (name, shape, values), as sentence-transformers saves a Dense module's weights.
    pub(crate) fn safetensors(tensors: &[(&str, &[u64], &[f32])]) -> Vec<u8> {
        let (mut head, mut data) = (Vec::new(), Vec::new());
        for (name, shape, v) in tensors {
            let at = data.len();
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            head.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{at},{}]}}", data.len()));
        }
        let head = format!("{{{}}}", head.join(","));
        let mut out = (head.len() as u64).to_le_bytes().to_vec();
        out.extend(head.as_bytes());
        out.extend(data);
        out
    }

    /// `release` with binary files beside the text ones.
    fn release_with(files: &[(&str, &str)], bins: &[(&str, Vec<u8>)]) -> std::path::PathBuf {
        let d = release(files);
        for (f, b) in bins {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b).unwrap();
        }
        d
    }

    const POOL2: &str = r#"{"embedding_dimension":2,"pooling_mode":"mean","include_prompt":true}"#;

    /// sentence-transformers' Dense module after the pooling, worked by hand: the mean [3, 4] through W [[1, 0], [0, 1], [1, 1]] and the bias [0, 0, -7] is
    /// [3, 4, 0], normalised [0.6, 0.8, 0]; with no activation said, torch's Tanh (sentence-transformers' default) of [3, 4, 0 + 0]; the vector's width
    /// is the module's outputs, and a cut is held to it.
    #[test]
    fn a_dense_module_after_the_pooling_is_read_and_run() {
        let modules = r#"[{"path":"","type":"sentence_transformers.models.Transformer"},{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"},
            {"path":"2_Dense","type":"sentence_transformers.models.Dense"},{"path":"3_Normalize","type":"sentence_transformers.models.Normalize"}]"#;
        let w: &[f32] = &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let dense = r#"{"in_features":2,"out_features":3,"bias":true,"activation_function":"torch.nn.modules.linear.Identity"}"#;
        let files = [
            ("config.json", r#"{"hidden_size":2,"is_matryoshka":true}"#),
            ("modules.json", modules),
            ("1_Pooling/config.json", POOL2),
            ("2_Dense/config.json", dense),
        ];
        let st = safetensors(&[("linear.weight", &[3, 2], w), ("linear.bias", &[3], &[0.0, 0.0, -7.0])]);
        let s = Spec::read(&release_with(&files, &[("2_Dense/model.safetensors", st.clone())])).unwrap().unwrap();
        assert_eq!((s.width, s.dims(), s.dense.len(), s.dense[0].act, s.rank.is_none()), (2, 3, 1, Act::Identity, true));
        close(&s.pool(&ROWS).unwrap(), &[0.6, 0.8, 0.0]);
        assert!(s.cut_check(3, "m").is_ok() && s.cut_check(4, "m").unwrap_err().contains("range [1, 3]"));
        // (the activation left out: Tanh)
        let tanh = files.map(|(f, t)| (f, if f == "2_Dense/config.json" { r#"{"in_features":2,"out_features":3,"bias":true}"# } else { t }));
        let s = Spec::read(&release_with(&tanh, &[("2_Dense/model.safetensors", st.clone())])).unwrap().unwrap();
        let mut want = [3f32.tanh(), 4f32.tanh(), (-7f32 + 7.0).tanh()];
        normalize(&mut want);
        close(&s.pool(&ROWS).unwrap(), &want);
        // (refused: weights of another shape, no weights, an activation that is not torch's, inputs that are not the pooled width)
        let wrong = safetensors(&[("linear.weight", &[2, 3], w), ("linear.bias", &[3], &[0.0; 3])]);
        let e = Spec::read(&release_with(&files, &[("2_Dense/model.safetensors", wrong)])).unwrap_err();
        assert!(e.msg.contains("of shape [2, 3]"), "{e}");
        assert!(Spec::read(&release(&files)).unwrap_err().msg.contains("no model.safetensors"));
        let odd =
            files.map(|(f, t)| (f, if f == "2_Dense/config.json" { r#"{"in_features":2,"out_features":3,"activation_function":"mine.Gelu"}"# } else { t }));
        assert!(Spec::read(&release_with(&odd, &[("2_Dense/model.safetensors", st.clone())])).unwrap_err().msg.contains("none of torch's"));
        let three = files.map(|(f, t)| (f, if f == "2_Dense/config.json" { r#"{"in_features":3,"out_features":2}"# } else { t }));
        let st3 = safetensors(&[("linear.weight", &[2, 3], w), ("linear.bias", &[2], &[0.0; 2])]);
        assert!(Spec::read(&release_with(&three, &[("2_Dense/model.safetensors", st3)])).unwrap_err().msg.contains("of 3 inputs after 2 values"));
    }

    /// EmbeddingGemma 2's layout: its text model's type reads both ways (its config says no `is_causal`), and its projection after the final norm
    /// (`embedding_projection`, in the checkpoint under `language_model.`) is the first module after the mean pooling of the hidden rows, whose width the
    /// Pooling module's config gives as the projection's: the mean [3, 4] through [[1, 0], [0, 1], [1, 1]] is [3, 4, 7], normalised. A max pooling (not
    /// a sum of the rows, so not before the projection) and a projection of another shape are refused.
    #[test]
    fn embeddinggemma_2s_projection_is_the_first_module_after_the_pooling() {
        let config = r#"{"architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2",
            "text_config":{"model_type":"embedding_gemma2_text","hidden_size":2,"embedding_dim":3}}"#;
        let modules = r#"[{"path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},
            {"path":"1_Pooling","type":"sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
            {"path":"2_Normalize","type":"sentence_transformers.base.modules.normalize.Normalize"}]"#;
        let pool = |m: &str| format!(r#"{{"embedding_dimension":3,"pooling_mode":"{m}","include_prompt":true}}"#);
        let w: &[f32] = &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let st = safetensors(&[("language_model.embedding_projection.weight", &[3, 2], w)]);
        let mean = pool("mean");
        let files = [("config.json", config), ("modules.json", modules), ("1_Pooling/config.json", mean.as_str())];
        let s = Spec::read(&release_with(&files, &[("model.safetensors", st.clone())])).unwrap().unwrap();
        assert_eq!((s.both_ways, s.width, s.dims(), s.dense.len(), s.dense[0].act, s.normalize), (true, 2, 3, 1, Act::Identity, true));
        let mut want = [3.0, 4.0, 7.0];
        normalize(&mut want);
        close(&s.pool(&ROWS).unwrap(), &want);
        // (the text model's config alone with the pooling in it, as a GGUF of the model gives it: the same module of the projection's width)
        let alone = r#"{"architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2_text","hidden_size":2,"embedding_dim":3,"pooling":"mean"}"#;
        let g = Spec::read(&release_with(&[("config.json", alone)], &[("model.safetensors", st.clone())])).unwrap().unwrap();
        assert_eq!((g.both_ways, g.width, g.dims(), g.dense.len(), g.normalize), (true, 2, 3, 1, true));
        close(&g.pool(&ROWS).unwrap(), &want);
        let max = pool("max");
        let maxed = [files[0], files[1], ("1_Pooling/config.json", max.as_str())];
        assert!(Spec::read(&release_with(&maxed, &[("model.safetensors", st)])).unwrap_err().msg.contains("a pooling that sums the rows"));
        let wrong = safetensors(&[("language_model.embedding_projection.weight", &[2, 3], w)]);
        assert!(Spec::read(&release_with(&files, &[("model.safetensors", wrong)])).unwrap_err().msg.contains("of shape [2, 3]"));
    }

    const CROSS_MODULES: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},
        {"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
        {"idx":2,"name":"2","path":"2_Dense","type":"sentence_transformers.base.modules.dense.Dense"}]"#;
    const CROSS_ST: &str = r#"{"activation_fn":"torch.nn.modules.linear.Identity","default_prompt_name":null,"model_type":"CrossEncoder","prompts":{}}"#;
    const CROSS_BERT: &str = r#"{"max_seq_length":32768,"modality_config":{"text":{"method":"forward"},"message":{"method":"forward","format":"structured"}}}"#;
    const SCORE: &str = r#"{"in_features":2,"out_features":1,"bias":false,"activation_function":"torch.nn.modules.linear.Identity"}"#;

    /// A reranker as Nemotron 3.5 Rerank is released: a CrossEncoder of a Transformer that reads both ways, a mean Pooling and a Dense module of one output
    /// and no bias, its scores raw (`activation_fn` Identity), its pairs query and document messages. Its raw score of the mean [3, 4] by [0.5, -1] is
    /// -2.5; where the release says no activation, sigmoid for one label and softmax for two.
    #[test]
    fn a_reranker_is_read_from_its_cross_encoder_files() {
        let config = r#"{"model_type":"mistral3","text_config":{"model_type":"ministral3","hidden_size":2,"is_causal":false,"id2label":{"0":"LABEL_0"}},"is_causal":false}"#;
        let files = [
            ("config.json", config),
            ("modules.json", CROSS_MODULES),
            ("1_Pooling/config.json", POOL2),
            ("2_Dense/config.json", SCORE),
            ("config_sentence_transformers.json", CROSS_ST),
            ("sentence_bert_config.json", CROSS_BERT),
        ];
        let head = || vec![("2_Dense/model.safetensors", safetensors(&[("linear.weight", &[1, 2], &[0.5, -1.0])]))];
        let s = Spec::read(&release_with(&files, &head())).unwrap().unwrap();
        let r = s.rank.as_ref().unwrap();
        assert_eq!(
            (r.labels.as_slice(), r.act, &r.pairs, s.both_ways, s.normalize, s.dims()),
            (&["LABEL_0".to_string()][..], Act::Identity, &PairForm::Messages, true, false, 1)
        );
        close(&s.pool(&ROWS).unwrap(), &[-2.5]);
        // (no activation said: sigmoid of one label; two labels, softmax over them)
        let bare = files.map(|(f, t)| (f, if f == "config_sentence_transformers.json" { r#"{"model_type":"CrossEncoder"}"# } else { t }));
        assert_eq!(Spec::read(&release_with(&bare, &head())).unwrap().unwrap().rank.unwrap().act, Act::Sigmoid);
        let two = bare.map(|(f, t)| match f {
            "2_Dense/config.json" => (f, r#"{"in_features":2,"out_features":2,"bias":false,"activation_function":"torch.nn.modules.linear.Identity"}"#),
            "config.json" => (f, r#"{"hidden_size":2,"is_causal":false,"id2label":{"1":"yes","0":"no"}}"#),
            _ => (f, t),
        });
        let s2 = Spec::read(&release_with(&two, &[("2_Dense/model.safetensors", safetensors(&[("linear.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0])]))]))
            .unwrap()
            .unwrap();
        let r2 = s2.rank.unwrap();
        assert_eq!((r2.labels, r2.act), (vec!["no".to_string(), "yes".to_string()], Act::Softmax));
        let mut p = vec![1.0f32, 2.0];
        Act::Softmax.apply(&mut p);
        close(&p, &[1.0 / (1.0 + 1f32.exp()), 1f32.exp() / (1.0 + 1f32.exp())]);
        let mut q = vec![0.0f32, -2.5];
        Act::Sigmoid.apply(&mut q);
        close(&q, &[0.5, 1.0 / (1.0 + 2.5f32.exp())]);
        // (no `message` modality: the pairs are the tokenizer's two texts)
        let plain = files.map(|(f, t)| (f, if f == "sentence_bert_config.json" { r#"{"max_seq_length":512}"# } else { t }));
        let s3 = Spec::read(&release_with(&plain, &head())).unwrap().unwrap();
        assert_eq!((s3.rank.unwrap().pairs, s3.release_most), (PairForm::Texts, Some(512)));
        // (refused in words: a named template, no Dense module, a Normalize module, labels that are not its scores, an activation that is not torch's, texts
        // in lower case)
        let refused = |swap: &[(&str, &str)], said: &str, with_head: bool| {
            let f: Vec<(&str, &str)> = files.iter().map(|&(f, t)| (f, swap.iter().find(|s| s.0 == f).map_or(t, |s| s.1))).collect();
            let e = Spec::read(&release_with(&f, &if with_head { head() } else { Vec::new() })).unwrap_err();
            assert!(e.msg.contains(said), "{said}: {e}");
        };
        refused(&[("sentence_bert_config.json", r#"{"max_seq_length":512,"do_lower_case":true}"#)], "do_lower_case", true);
        refused(
            &[("sentence_bert_config.json", r#"{"modality_config":{"message":{}},"processing_kwargs":{"chat_template":{"chat_template":"rerank"}}}"#)],
            "a named template",
            true,
        );
        refused(
            &[(
                "modules.json",
                &CROSS_MODULES.replace(
                    r#",
        {"idx":2,"name":"2","path":"2_Dense","type":"sentence_transformers.base.modules.dense.Dense"}"#,
                    "",
                ),
            )],
            "no Dense module",
            false,
        );
        let with_norm = CROSS_MODULES.replace("}]", r#"},{"path":"3_Normalize","type":"sentence_transformers.models.Normalize"}]"#);
        refused(&[("modules.json", &with_norm)], "Normalize", true);
        refused(&[("config.json", r#"{"hidden_size":2,"id2label":{"0":"a","1":"b"}}"#)], "1 scores", true);
        refused(&[("config_sentence_transformers.json", r#"{"model_type":"CrossEncoder","activation_fn":"my.Act"}"#)], "activation_fn", true);
        refused(&[("modules.json", r#"[{"path":"","type":"sentence_transformers.models.Transformer"}]"#)], "no Pooling module in a CrossEncoder", false);
    }

    /// A score head stored in the checkpoint alone, by hand on the rows [1, 2], [3, 4], [5, 6]: ModernBERT's (the mean [3, 4] through `head.dense` [[1, 0],
    /// [0, -0.5]] to [3, -2], a GELU, a LayerNorm times [2, 1] and the classifier [1, 0.5] + 0.25), with sentence-transformers' files that say its
    /// activation alone or with none (sigmoid of one label); a decoder's, one product of the last row. The weights of a release in fp16.
    #[test]
    fn a_score_head_is_read_from_the_checkpoint() {
        let config = r#"{"architectures":["ModernBertForSequenceClassification"],"model_type":"modernbert","hidden_size":2,"norm_eps":1e-5,
            "classifier_pooling":"mean","classifier_activation":"gelu","id2label":{"0":"LABEL_0"}}"#;
        let weights: [(&str, &[u64], &[f32]); 4] = [
            ("head.dense.weight", &[2, 2], &[1.0, 0.0, 0.0, -0.5]),
            ("head.norm.weight", &[2], &[2.0, 1.0]),
            ("classifier.weight", &[1, 2], &[1.0, 0.5]),
            ("classifier.bias", &[1], &[0.25]),
        ];
        let at = |files: &[(&str, &str)], w: &[(&str, &[u64], &[f32])]| Spec::read(&release_with(files, &[("model.safetensors", safetensors(w))]));
        let s = at(&[("config.json", config)], &weights).unwrap().unwrap();
        let r = s.rank.clone().unwrap();
        assert_eq!((r.act, r.pairs, s.both_ways, s.pooling, s.normalize, s.dims()), (Act::Sigmoid, PairForm::Texts, true, Pooling::Mean, false, 1));
        // (the GELU of 3 and of -2: 2.995950, -0.045500; their LayerNorm is +1 and -1 but for eps)
        let (a, b) = (2.995_950_3f64, -0.045_500_26f64);
        let (m, dev) = ((a + b) / 2.0, (((a - b) / 2.0).powi(2) + 1e-5).sqrt());
        let want = (2.0 * (a - m) / dev + 0.5 * (b - m) / dev + 0.25) as f32;
        close(&s.pool(&ROWS).unwrap(), &[want]);
        // (sentence-transformers' file of a CrossEncoder that says the activation and no modules)
        let st = ("config_sentence_transformers.json", r#"{"model_type":"CrossEncoder","activation_fn":"torch.nn.modules.linear.Identity"}"#);
        assert_eq!(at(&[("config.json", config), st], &weights).unwrap().unwrap().rank.unwrap().act, Act::Identity);
        // (its class's own pooling where the config says none, and the activation the earlier files keep in the config)
        let old = config.replace(r#""classifier_pooling":"mean""#, r#""sentence_transformers":{"activation_fn":"torch.nn.modules.activation.Tanh"}"#);
        let o = at(&[("config.json", &old)], &weights).unwrap().unwrap();
        assert_eq!((o.pooling, o.rank.unwrap().act), (Pooling::Cls, Act::Tanh));
        // (a decoder's: `score` of the last token's row, two labels)
        let decoder = r#"{"architectures":["LlamaForSequenceClassification"],"model_type":"llama","hidden_size":2,"id2label":{"0":"no","1":"yes"}}"#;
        let d = at(&[("config.json", decoder)], &[("score.weight", &[2, 2], &[1.0, 0.0, 0.0, 2.0])]).unwrap().unwrap();
        close(&d.pool(&ROWS).unwrap(), &[5.0, 12.0]);
        assert_eq!((d.pooling, d.both_ways, d.rank.unwrap().act), (Pooling::LastToken, false, Act::Softmax));
        // (refused in words: a head the checkpoint lacks, a width that is not the model's, an activation of another kind)
        for (files, w, said) in [
            (config.to_string(), &weights[..1], "head.norm.weight"),
            (config.replace(r#""hidden_size":2"#, r#""hidden_size":4"#), &weights[..], "hidden width is 4"),
            (config.replace(r#":"gelu""#, r#":"mish""#), &weights[..], "classifier_activation"),
        ] {
            let e = at(&[("config.json", &files)], w).unwrap_err();
            assert!(e.msg.contains(said), "{said}: {e}");
        }
    }
}
