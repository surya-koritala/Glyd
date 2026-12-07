//! Embedding models (#175): how a model's last hidden states become one vector, read from its release's files, and the vector's forms on the wire.
//!
//! A release is an embedding model where its files say how its rows are pooled: sentence-transformers' layout (`modules.json` names a Pooling module,
//! whose folder's `config.json` gives the mode, and a Normalize module after it), or the config's own `pooling` key (Nemotron Embed's `"avg"`, which
//! vLLM's embedding pooler normalises). Its attention reads every token from every other where its config says `is_causal: false` (`Spec::both_ways`):
//! the engine runs such an input in one pass, every row reading every key of it (src/dynamic/rows.rs `Dyn::hidden`). The engine gives each token's final
//! normed hidden state (`sched::ModelStep::hidden`); the pooling, the normalisation and a cut to fewer dimensions are done here, on the host, in f32 with
//! f64 sums, as sentence-transformers' modules do them.

use crate::ffi::{err, Error, Result};
use serde_json::Value;
use std::path::Path;
use std::sync::OnceLock;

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

/// An embedding model as its release says it: the pooling, the normalisation, the attention's direction, the vector's width, the widths it may be cut to,
/// the prompt put before every input.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub pooling: Pooling,
    /// The vector is divided by its Euclidean length (sentence-transformers' Normalize module after the pooling).
    pub normalize: bool,
    /// Every token reads every other, the tokens after it as well (the config's `is_causal: false`): an input is run in one pass.
    pub both_ways: bool,
    /// The vector's width (the model's hidden width).
    pub width: usize,
    /// The widths a vector may be cut to (Matryoshka: `matryoshka_dimensions`, or any for `is_matryoshka: true`, as vLLM reads them from the config); None:
    /// it may not be cut.
    pub matryoshka: Option<Vec<usize>>,
    /// The text put before every input and pooled with it (config_sentence_transformers.json's prompt named by its `default_prompt_name`); empty: none.
    pub prompt: String,
    /// Where the pooling was read: `1_Pooling/config.json` (the module's folder) or `config.json`.
    pub from: String,
    /// The most tokens the release's files let an input have (sentence_bert_config.json's `max_seq_length`), where they say.
    pub release_most: Option<usize>,
    /// The most tokens an input may have on the engine that serves it (`set_most`).
    most: OnceLock<usize>,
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
        let both_ways = match key("is_causal") {
            None => false,
            Some(v) => !v.as_bool().ok_or_else(|| Error("config.json: is_causal is not true or false".into()))?,
        };
        let hidden = key("hidden_size").and_then(Value::as_u64).map(|n| n as usize);
        let said = match json_file(dir, "modules.json")? {
            Some(m) => Self::modules(dir, &m)?,
            None => match key("pooling") {
                Some(p) => {
                    let p = p.as_str().ok_or_else(|| Error("config.json: pooling is not a string".into()))?;
                    let mode =
                        Pooling::named(p).ok_or_else(|| Error(format!("config.json: pooling {p:?} is none of the modes read (cls, mean, max, lasttoken)")))?;
                    let width = hidden.ok_or_else(|| Error("config.json: a pooling and no hidden_size".into()))?;
                    // (vLLM's pooler normalises an embedding model's vector unless told otherwise; the config says no more)
                    Some((mode, true, width, true, "config.json".to_string()))
                }
                None => None,
            },
        };
        let Some((pooling, include_prompt, width, normalize, from)) = said else {
            if both_ways {
                return err(
                    "config.json says is_causal false (each token reads the tokens after it too) and the release says no pooling (no modules.json with \
                     a Pooling module, no `pooling` key): neither a model that writes text nor an embedding model whose vector is said",
                );
            }
            return Ok(None);
        };
        if let Some(h) = hidden.filter(|&h| h != width) {
            return err(format!("{from}: vectors of {width} dimensions, where the model's hidden width is {h}"));
        }
        // (the prompt sentence-transformers puts before every input where the release names one: its tokens pooled with the text's unless include_prompt says not)
        let st = json_file(dir, "config_sentence_transformers.json")?;
        let prompt = match st.as_ref().and_then(|s| s.get("default_prompt_name")).filter(|v| !v.is_null()) {
            Some(n) => {
                let n = n.as_str().ok_or_else(|| Error("config_sentence_transformers.json: default_prompt_name is not a string".into()))?;
                let p = st.as_ref().and_then(|s| s.get("prompts")).and_then(|p| p.get(n)).and_then(Value::as_str);
                p.ok_or_else(|| Error(format!("config_sentence_transformers.json: default_prompt_name {n:?} names no prompt")))?.to_string()
            }
            None => String::new(),
        };
        if !include_prompt && !prompt.is_empty() {
            return err(format!("{from}: include_prompt false with a default prompt: a pooling that leaves the prompt's tokens out is not read yet"));
        }
        let matryoshka = match (key("matryoshka_dimensions"), key("is_matryoshka").and_then(Value::as_bool)) {
            (Some(d), _) => Some(
                d.as_array()
                    .and_then(|a| a.iter().map(|x| x.as_u64().map(|n| n as usize)).collect::<Option<Vec<_>>>())
                    .ok_or_else(|| Error("config.json: matryoshka_dimensions is not a list of counts".into()))?,
            ),
            (None, Some(true)) => Some(Vec::new()),
            _ => None,
        };
        let seq = json_file(dir, "sentence_bert_config.json")?.and_then(|b| b.get("max_seq_length").and_then(Value::as_u64)).map(|n| n as usize);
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
        Ok(Some(Spec { pooling, normalize, both_ways, width, matryoshka, prompt, from, release_most, most: OnceLock::new() }))
    }

    /// The pooling of sentence-transformers' layout (`m`: modules.json): a Transformer module, a Pooling module (its mode, whether it pools a prompt's tokens,
    /// its width, from its folder's config.json), a Normalize module after it or none. None where no Pooling module is named.
    #[allow(clippy::type_complexity)]
    fn modules(dir: &Path, m: &Value) -> Result<Option<(Pooling, bool, usize, bool, String)>> {
        let list = m.as_array().ok_or_else(|| Error("modules.json is not a list".into()))?;
        let (mut pool, mut normalize) = (None, false);
        for (i, e) in list.iter().enumerate() {
            let ty = e.get("type").and_then(Value::as_str).unwrap_or("");
            let path = e.get("path").and_then(Value::as_str).unwrap_or("");
            match ty.rsplit('.').next().unwrap_or(ty) {
                "Transformer" if pool.is_none() => {}
                "Pooling" if pool.is_none() && !plain_folder(path) => {
                    return err(format!("modules.json: the Pooling module's folder {path:?} is not a folder of the release"))
                }
                "Pooling" if pool.is_none() => pool = Some(path),
                "Normalize" if pool.is_some() && !normalize => normalize = true,
                other => {
                    return err(format!(
                        "modules.json: module {i} is sentence-transformers' {other} ({path:?}), which is not read yet: an embedding model of a Transformer, \
                         a Pooling and a Normalize module is"
                    ))
                }
            }
        }
        let Some(path) = pool else { return Ok(None) };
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
        Ok(Some((mode, include_prompt, width, normalize, f)))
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

    /// One vector of `rows` (each token's final hidden state, `width` values a token, in order), as the release pools them, normalised where it says so.
    pub fn pool(&self, rows: &[f32]) -> Result<Vec<f32>> {
        let w = self.width;
        if w == 0 || rows.is_empty() || rows.len() % w != 0 {
            return err(format!("{} values of hidden states, where a token has {w}", rows.len()));
        }
        let mut v = pool(self.pooling, rows, w);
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
        if dims < 1 || dims as usize > self.width {
            return Err(format!("Model {name:?} only supports dimensions in range [1, {}], got {dims}.", self.width));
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
    let n = rows.len() / w;
    let row = |i: usize| &rows[i * w..(i + 1) * w];
    match mode {
        Pooling::Cls => row(0).to_vec(),
        Pooling::LastToken => row(n - 1).to_vec(),
        Pooling::Max => (0..w).map(|j| (0..n).map(|i| rows[i * w + j]).fold(f32::NEG_INFINITY, f32::max)).collect(),
        Pooling::Mean | Pooling::MeanSqrtLen | Pooling::WeightedMean => {
            let (mut sum, mut total) = (vec![0f64; w], 0f64);
            for i in 0..n {
                let k = if mode == Pooling::WeightedMean { (i + 1) as f64 } else { 1.0 };
                total += k;
                for (s, &x) in sum.iter_mut().zip(row(i)) {
                    *s += k * x as f64;
                }
            }
            let by = if mode == Pooling::MeanSqrtLen { (n as f64).sqrt() } else { total };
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
    s.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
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
mod tests {
    use super::*;

    /// Three tokens of two dimensions each: [1, 2], [3, 4], [5, 6].
    const ROWS: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

    fn close(a: &[f32], b: &[f32]) {
        assert!(a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-6 * y.abs().max(1.0)), "{a:?} against {b:?}");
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
            normalize,
            both_ways: false,
            width: 2,
            matryoshka: None,
            prompt: String::new(),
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
        assert_eq!(json_floats(&[0.6, -0.8, 1e-7]), "[0.6,-0.8,0.0000001]");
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

    /// What is not read yet is refused by name: a Dense module, two modes side by side, a width that is not the model's, a pooling that leaves the prompt
    /// out beside a prompt, a config that reads both ways and says no pooling, a folder that leaves the release.
    #[test]
    fn what_is_not_read_is_refused_in_words() {
        let pooling = r#"{"word_embedding_dimension":4,"pooling_mode_mean_tokens":true}"#;
        let dense = MODULES.replace("2_Normalize", "2_Dense").replace("models.Normalize", "models.Dense");
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4}"#), ("modules.json", &dense), ("1_Pooling/config.json", pooling)])).unwrap_err();
        assert!(e.msg.contains("Dense") && e.msg.contains("not read yet"), "{e}");
        let two = r#"{"word_embedding_dimension":4,"pooling_mode_mean_tokens":true,"pooling_mode_max_tokens":true}"#;
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4}"#), ("modules.json", MODULES), ("1_Pooling/config.json", two)])).unwrap_err();
        assert!(e.msg.contains("2 pooling modes"), "{e}");
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":5}"#), ("modules.json", MODULES), ("1_Pooling/config.json", pooling)])).unwrap_err();
        assert!(e.msg.contains("hidden width is 5"), "{e}");
        let e = Spec::read(&release(&[
            ("config.json", r#"{"hidden_size":4}"#),
            ("modules.json", MODULES),
            ("1_Pooling/config.json", r#"{"word_embedding_dimension":4,"pooling_mode":"mean","include_prompt":false}"#),
            ("config_sentence_transformers.json", r#"{"prompts":{"q":"q: "},"default_prompt_name":"q"}"#),
        ]))
        .unwrap_err();
        assert!(e.msg.contains("include_prompt false"), "{e}");
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4,"is_causal":false}"#)])).unwrap_err();
        assert!(e.msg.contains("is_causal false") && e.msg.contains("no pooling"), "{e}");
        let away = MODULES.replace("1_Pooling", "../x");
        let e = Spec::read(&release(&[("config.json", r#"{"hidden_size":4}"#), ("modules.json", &away)])).unwrap_err();
        assert!(e.msg.contains("not a folder of the release"), "{e}");
    }
}
