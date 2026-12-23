//! The reranking, scoring and classification routes (#175), for a reranker (a release whose files say a score head: src/embed.rs `Rank`) and, where the
//! routes take one, an embedding model:
//!
//! - Reranking, in the two shapes llama.cpp's server reads, told apart by the key that carries the documents: Jina's and Cohere's (`query`, `documents`,
//!   `top_n`, `return_documents`; answered `{"results": [{"index", "document", "relevance_score"}], "usage", ...}` as vLLM and llama.cpp answer it) and
//!   TEI's (`query`, `texts`, `return_text`, `raw_scores`, `truncate`; answered with the list of `{"index", "score"}` alone), at `/rerank`, `/v1/rerank`,
//!   `/v2/rerank`, `/reranking` and `/v1/reranking`. The results are ordered by score, the highest first.
//! - vLLM's `/score` and `/v1/score`: the pairs of `text_1` and `text_2` (or `queries` with `documents` or `items`, or `data_1` with `data_2`), one
//!   against each or each with its own; answered `{"data": [{"index", "object": "score", "score"}], ...}` in the pairs' order.
//! - vLLM's and SGLang's `/classify` and `/v1/classify`: each input's scores, one a label (`input` texts or token ids, or a chat's `messages` rendered by
//!   the template); answered `{"data": [{"index", "label", "probs", "num_classes"}], ...}`.
//!
//! - SGLang's `/v1/score` of a model that writes text (`label_scores`): `query`, `items` and `label_token_ids`; each item's row is its label
//!   tokens' probabilities as the next token after the query and the item, one pass a sequence and no decode.
//!
//! A reranker's pair is laid out as its release says (`PairForm::Messages`: a `query` and a `document` message through its chat template, tokenized with
//! no special tokens added; `PairForm::Texts`: its tokenizer's two texts); its scores are its score head's, put through the release's activation unless the request asks for them raw (vLLM's
//! `use_activation: false`, TEI's `raw_scores: true`). An embedding model scores a pair by the cosine of the two inputs' vectors, as vLLM's bi-encoder
//! scoring does; it has no labels to classify by. A model that writes text is refused in words.

use super::embeddings::{count_answer, held_count, held_tokens, openai_inputs, send_counted, vectors, Counted, Input, ITEM};
use super::*;
use crate::embed::FLOAT_BYTES;
use crate::embed::{PairForm, Spec as Pooled};

/// The routes of this file, by path.
pub(crate) const PATHS: [&str; 9] = ["/rerank", "/v1/rerank", "/v2/rerank", "/reranking", "/v1/reranking", "/score", "/v1/score", "/classify", "/v1/classify"];

/// Why `name`, a model that writes text, scores nothing.
pub(crate) fn not_reranker(name: &str) -> String {
    format!(
        "{name} is a model that writes text, not a reranker or an embedding model: its release says no score head (no sentence-transformers CrossEncoder, \
         no *ForSequenceClassification checkpoint) and no pooling, so it scores no documents. Serve a reranker (or an embedding model, whose scores are its vectors' cosines)."
    )
}

/// The ids of this file's answers: `rerank-N`, `score-N`, `classify-N`, N counting the server's answers.
fn next_id(kind: &str) -> String {
    static N: AtomicU32 = AtomicU32::new(0);
    format!("{kind}-{}", N.fetch_add(1, Ordering::Relaxed) + 1)
}

/// A text of a request: a string, or llama.cpp's `{"text": ...}` (a string or a list of strings put together); an image is refused (no reranker here
/// reads one).
fn text_of(v: &Value, what: &str) -> std::result::Result<String, String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Object(_) => {
            if v.get("image").is_some_and(|i| !matches!(i, Value::Null)) {
                return Err(format!("{what}: an image: this server's rerankers read text alone"));
            }
            match v.get("text") {
                Some(Value::String(s)) => Ok(s.clone()),
                Some(Value::Array(a)) => a.iter().map(|t| t.as_str().ok_or_else(|| format!("{what}: \"text\" array elements must be strings"))).collect(),
                None | Some(Value::Null) => Ok(String::new()),
                Some(_) => Err(format!("{what}: \"text\" must be a string or an array of strings")),
            }
        }
        _ => Err(format!("{what} must be a string or an object of the form {{\"text\": ...}}")),
    }
}

/// A list of texts (`key` of the body): a string (one) or a list of them.
fn texts_of(v: &Value, key: &str) -> std::result::Result<Vec<String>, String> {
    match v.get(key) {
        Some(Value::Array(a)) if a.is_empty() => Err(format!("\"{key}\" must be a non-empty list")),
        Some(Value::Array(a)) => a.iter().enumerate().map(|(i, d)| text_of(d, &format!("{key}[{i}]"))).collect(),
        Some(d @ (Value::String(_) | Value::Object(_))) => Ok(vec![text_of(d, key)?]),
        Some(_) => Err(format!("\"{key}\" must be a string or a list of strings")),
        None => Err(format!("\"{key}\" is required")),
    }
}

/// The tokens of a reranker's pair as its release lays it out: the chat template's `query` and `document` messages, tokenized with no special tokens
/// added, or the tokenizer's own pair of two texts, `query`'s tokens kept in `read` for its next document. Past what an input may have: cut to it where
/// `truncate`, else refused.
fn pair_tokens<'a>(
    sh: &Shared,
    spec: &Pooled,
    read: &mut Option<(&'a str, crate::tok::Side)>,
    query: &'a str,
    doc: &str,
    truncate: bool,
) -> std::result::Result<Vec<u32>, (u16, String)> {
    let mut t = match spec.rank.as_ref().map(|r| &r.pairs) {
        Some(PairForm::Messages) => {
            let chat = sh.chat.as_ref().ok_or((500, format!("{} has no chat template, which lays out its query and document", sh.name)))?;
            let text = chat.render(&[Message::new("query", query), Message::new("document", doc)], false, None).map_err(|e| (400, e.msg))?;
            if truncate {
                sh.tok.encode_kept(&text, false, spec.most(), false).map(|k| k.0)
            } else {
                sh.tok.encode_with(&text, false)
            }
        }
        Some(PairForm::Texts) => {
            let keep = truncate.then(|| spec.most());
            if read.as_ref().is_none_or(|(q, _)| *q != query) {
                *read = Some((query, sh.tok.pair_side(query, keep).map_err(|e| (400, e.msg))?));
            }
            let side = &read.as_ref().ok_or((500, "a query not read".to_string()))?.1;
            sh.tok.join_pair(side, doc, keep)
        }
        None => return Err((500, "the model lays out no pairs".to_string())),
    }
    .map_err(|e| (400, e.msg))?;
    held(&mut t, spec.most(), truncate)?;
    Ok(t)
}

/// `t` within `most` tokens: cut to it where `truncate`, else refused (400) in vLLM's words.
fn held(t: &mut Vec<u32>, most: usize, truncate: bool) -> std::result::Result<(), (u16, String)> {
    if t.is_empty() {
        return Err((400, "an input of no tokens".to_string()));
    }
    if t.len() > most {
        if !truncate {
            return Err((
                400,
                format!(
                    "This model's maximum context length is {most} tokens. However, you requested {} tokens in the input. Please reduce the length of the \
                     input.",
                    t.len()
                ),
            ));
        }
        t.truncate(most);
    }
    Ok(())
}

/// The tokens of a text an embedding model reads alone (its prompt before it, the tokenizer's special tokens added, as `/v1/embeddings` reads it).
fn text_tokens(sh: &Shared, spec: &Pooled, text: &str, truncate: bool) -> std::result::Result<Vec<u32>, (u16, String)> {
    let text = format!("{}{text}", spec.prompt);
    let mut t =
        if truncate { sh.tok.encode_kept(&text, true, spec.most(), false).map(|k| k.0) } else { sh.tok.encode_with(&text, true) }.map_err(|e| (400, e.msg))?;
    held(&mut t, spec.most(), truncate)?;
    Ok(t)
}

/// The cosine of two vectors (f64 sums), 0 where one is all zeros.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let len = |v: &[f32]| v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    let n = len(a) * len(b);
    if n == 0.0 {
        0.0
    } else {
        (dot / n) as f32
    }
}

/// The score of each pair (query, document), the first label's where the model has several, and the tokens read: a reranker's through its head (put
/// through its activation where `activate`), an embedding model's the cosine of the two vectors. The operator's bounds are held as the pairs are tokenized
/// (their count before any is, their tokens after each), so that a long query against a list past them is not tokenized for each of its documents.
fn pair_scores(
    sh: &Shared,
    tx: &Sender<Job>,
    spec: &Pooled,
    pairs: &[(&str, &str)],
    activate: bool,
    truncate: bool,
) -> std::result::Result<(Vec<f32>, usize), (u16, String)> {
    let bounds = sh.rt.admission();
    held_count(bounds, pairs.len())?;
    match &spec.rank {
        Some(rank) => {
            let (mut inputs, mut used, mut read) = (Vec::with_capacity(pairs.len()), 0, None);
            for (q, d) in pairs {
                let t = pair_tokens(sh, spec, &mut read, q, d, truncate)?;
                used += t.len();
                held_tokens(bounds, used)?;
                inputs.push(t);
            }
            let scores = vectors(sh, tx, spec, inputs)?
                .into_iter()
                .map(|mut s| {
                    if activate {
                        rank.act.apply(&mut s);
                    }
                    s[0]
                })
                .collect();
            Ok((scores, used))
        }
        None => {
            // (each text once: a query against many documents is read once)
            let mut texts: Vec<&str> = Vec::new();
            for (q, d) in pairs {
                for t in [q, d] {
                    if !texts.contains(t) {
                        texts.push(t);
                    }
                }
            }
            let (mut inputs, mut used) = (Vec::with_capacity(texts.len()), 0);
            for t in &texts {
                let t = text_tokens(sh, spec, t, truncate)?;
                used += t.len();
                held_tokens(bounds, used)?;
                inputs.push(t);
            }
            let v = vectors(sh, tx, spec, inputs)?;
            let at = |t: &str| texts.iter().position(|x| *x == t).unwrap_or(0);
            Ok((pairs.iter().map(|(q, d)| cosine(&v[at(q)], &v[at(d)])).collect(), used))
        }
    }
}

/// Whether the request asks for the release's activation of the scores: vLLM's `use_activation` (default yes), TEI's `raw_scores` (default no).
fn activation(v: &Value) -> std::result::Result<bool, (u16, String)> {
    let flag = |k: &str| match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err((400, format!("\"{k}\" must be true or false"))),
    };
    Ok(match (flag("use_activation")?, flag("raw_scores")?) {
        (Some(u), _) => u,
        (None, Some(raw)) => !raw,
        (None, None) => true,
    })
}

/// A whole-number field of the body, None where absent or null.
fn count(v: &Value, k: &str) -> std::result::Result<Option<i64>, (u16, String)> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x.as_i64().map(Some).ok_or((400, format!("\"{k}\" must be an integer"))),
    }
}

/// A true-or-false field of the body, `default` where absent or null.
fn flag(v: &Value, k: &str, default: bool) -> std::result::Result<bool, (u16, String)> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err((400, format!("\"{k}\" must be true or false"))),
    }
}

/// The scores as JSON numbers (the shortest decimal that reads back as the same f32).
fn num(x: f32) -> String {
    if x.is_finite() {
        // (the shortest form that reads back the same, at most FLOAT_BYTES)
        format!("{x:?}")
    } else {
        "null".to_string()
    }
}

/// A route of this file, on the request's own thread: the answer, or a refusal in vLLM's error form.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, path: &str) {
    let cors = req.cors.as_str();
    let answer = match path {
        "/score" | "/v1/score" => score(sh, tx, req),
        "/classify" | "/v1/classify" => classify(sh, tx, req),
        _ => rerank(sh, tx, req),
    };
    match answer {
        Ok((body, c)) => send_counted(s, 200, "application/json", cors, body, c),
        Err((code, msg)) => respond_with(s, code, "application/json", &retry_headers(cors, code, &msg), error_body(&msg, code).as_bytes()),
    }
}

/// The body as a JSON object, and the model's pooling (a model that writes text is refused).
fn body_and_spec<'a>(sh: &'a Shared, req: &Req) -> std::result::Result<(Value, &'a Pooled), (u16, String)> {
    let Some(spec) = sh.rt.embedding.get() else { return Err((400, not_reranker(&sh.name))) };
    let body = json_body(req)?;
    let v = super::read_json(req, body).filter(|v| matches!(v, Value::Object(_)));
    Ok((v.ok_or((400, "the body is not a JSON object".to_string()))?, spec))
}

/// `/rerank` and its other names: Jina's shape where the documents are `documents`, TEI's where they are `texts` (llama.cpp's rule).
fn rerank(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<(String, Counted), (u16, String)> {
    let (v, spec) = body_and_spec(sh, req)?;
    let tei = v.get("texts").is_some() && v.get("documents").is_none();
    let query = text_of(v.get("query").ok_or((400, "\"query\" must be provided".to_string()))?, "query").map_err(|m| (400, m))?;
    let docs = texts_of(&v, if tei { "texts" } else { "documents" })
        .map_err(|m| (400, if tei { m } else { m.replace("\"documents\" is required", "\"documents\" must be a non-empty list of strings or objects") }))?;
    let top = match count(&v, "top_n")? {
        Some(n) if n < 0 => return Err((400, "\"top_n\" must be >= 0".to_string())),
        // (vLLM's: 0, or none, is every document)
        Some(0) | None => docs.len(),
        Some(n) => (n as usize).min(docs.len()),
    };
    let (tei_text, with_docs) = (flag(&v, "return_text", false)?, flag(&v, "return_documents", true)?);
    // (each result's fields and score, and the documents as they are echoed, at their longest)
    let echo = if (tei && tei_text) || (!tei && with_docs) { docs.iter().map(|d| jstr(d).len()).sum() } else { 0 };
    let model = jstr(v.get("model").and_then(Value::as_str).filter(|m| !m.is_empty()).unwrap_or(&sh.name));
    // (an embedding model's scores are the cosines of its vectors, held as f32s while they are made)
    let beside = if spec.rank.is_none() { (docs.len() + 1).saturating_mul(spec.dims() * 4) } else { 0 };
    let c = count_answer(sh, req, docs.len().saturating_mul(ITEM + FLOAT_BYTES).saturating_add(echo).saturating_add(model.len()), beside)?;
    let pairs: Vec<(&str, &str)> = docs.iter().map(|d| (query.as_str(), d.as_str())).collect();
    let (scores, used) = pair_scores(sh, tx, spec, &pairs, activation(&v)?, flag(&v, "truncate", false)?)?;
    let mut order: Vec<usize> = (0..docs.len()).collect();
    // (the highest first; equal scores in the documents' order)
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(top);
    let id = jstr(&next_id("rerank"));
    // (SGLang's answer where the operator asked for it: its `/v1/rerank` takes the `documents` request and answers a bare list)
    let form = match (tei, SGLANG_ANSWER.load(Ordering::Relaxed)) {
        (true, _) => Form::Tei,
        (false, true) => Form::Sglang,
        (false, false) => Form::Jina,
    };
    Ok((rerank_body(form, if tei { tei_text } else { with_docs }, &docs, &scores, &order, &model, &id, used), c))
}

/// Whose answer a rerank request gets: Jina's and Cohere's object (vLLM's and llama.cpp's too), TEI's list, or SGLang's list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Form {
    Jina,
    Tei,
    Sglang,
}

/// `--rerank-answer sglang` for this process: a `documents` request is answered as SGLang's `/v1/rerank` answers it, a bare list of `{"score",
/// "document", "index", "meta_info"}` (the document's text where `return_documents`, which SGLang has on unless told), the highest first.
static SGLANG_ANSWER: AtomicBool = AtomicBool::new(false);

/// The operator's `--rerank-answer` (`jina`, the default, or `sglang`); Err, in words, for another.
pub fn set_rerank_answer(form: Option<&str>) -> std::result::Result<(), String> {
    match form {
        None | Some("jina") => SGLANG_ANSWER.store(false, Ordering::Relaxed),
        Some("sglang") => SGLANG_ANSWER.store(true, Ordering::Relaxed),
        Some(other) => return Err(format!("--rerank-answer {other}: jina (Jina's, Cohere's and vLLM's object, the default) or sglang (SGLang's list)")),
    }
    Ok(())
}

/// The rerank answer, written once into one string of the room it takes (#1443): each document echoed is written into it as it is quoted, one at a
/// time, so that what the answer holds while it is made is the answer and one document, as it is counted (`echo`), not each result and their join
/// beside it. `tei`: TEI's list (its `text` where `echo`), else vLLM's and Jina's object (each `document` where `echo`).
#[allow(clippy::too_many_arguments)]
fn rerank_body(form: Form, echo: bool, docs: &[String], scores: &[f32], order: &[usize], model: &str, id: &str, used: usize) -> String {
    use std::fmt::Write;
    if form == Form::Sglang {
        // (SGLang's: `score`, the document's text where echoed, `index`, and the answer's id with the prompts' tokens once, in each `meta_info`)
        let quoted: usize = if echo { order.iter().map(|&i| docs[i].len() + 2).sum() } else { 0 };
        let mut out = String::with_capacity(quoted + order.len() * (ITEM + FLOAT_BYTES + id.len() + 64) + 2);
        out.push('[');
        for (n, &i) in order.iter().enumerate() {
            if n > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"score\":{}", num(scores[i]));
            if echo {
                out.push_str(",\"document\":");
                out.push_str(&jstr(&docs[i]));
            }
            let _ = write!(out, ",\"index\":{i},\"meta_info\":{{\"id\":{id},\"prompt_tokens\":{used}}}}}");
        }
        out.push(']');
        return out;
    }
    let tei = form == Form::Tei;
    let quoted: usize = if echo { order.iter().map(|&i| docs[i].len() + 2).sum() } else { 0 };
    let mut out = String::with_capacity(quoted + order.len() * (ITEM + FLOAT_BYTES) + model.len() + id.len() + 160);
    if !tei {
        let _ = write!(out, "{{\"id\":{id},\"object\":\"list\",\"model\":{model},\"usage\":{{\"prompt_tokens\":{used},\"total_tokens\":{used}}},\"results\":");
    }
    out.push('[');
    for (n, &i) in order.iter().enumerate() {
        if n > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"index\":{i}");
        if tei {
            let _ = write!(out, ",\"score\":{}", num(scores[i]));
            if echo {
                out.push_str(",\"text\":");
                out.push_str(&jstr(&docs[i]));
            }
        } else {
            if echo {
                out.push_str(",\"document\":{\"text\":");
                out.push_str(&jstr(&docs[i]));
                out.push('}');
            }
            let _ = write!(out, ",\"relevance_score\":{}", num(scores[i]));
        }
        out.push('}');
    }
    out.push(']');
    if !tei {
        out.push('}');
    }
    out
}

/// vLLM's `/score`: pairs of the two sides (one against each of the other, or each with its own), each pair's score in order.
fn score(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<(String, Counted), (u16, String)> {
    // (a model that writes text: SGLang's scoring of its label tokens, where the request names them; else it has no pairs to score)
    if sh.rt.embedding.get().is_none() {
        let body = json_body(req)?;
        let v = super::read_json(req, body).filter(|v| matches!(v, Value::Object(_))).ok_or((400, "the body is not a JSON object".to_string()))?;
        return match v.get("label_token_ids") {
            None | Some(Value::Null) => Err((400, not_reranker(&sh.name))),
            Some(_) => label_scores(sh, tx, req, &v),
        };
    }
    let (v, spec) = body_and_spec(sh, req)?;
    if v.get("label_token_ids").is_some_and(|l| !matches!(l, Value::Null)) {
        return Err((
            400,
            "label_token_ids: the scoring of label tokens is a model's that writes text (SGLang's /v1/score); this model's scores are its score \
             head's or its vectors' cosine, with text_1 and text_2"
                .to_string(),
        ));
    }
    let sides = [("text_1", "text_2"), ("queries", "documents"), ("queries", "items"), ("data_1", "data_2")];
    let Some((a, b)) = sides.iter().find(|(a, b)| v.get(a).is_some() && v.get(b).is_some()) else {
        return Err((
            400,
            "the pairs to score: \"text_1\" and \"text_2\" (or \"queries\" with \"documents\" or \"items\", or \"data_1\" and \"data_2\")".to_string(),
        ));
    };
    let (one, two) = (texts_of(&v, a).map_err(|m| (400, m))?, texts_of(&v, b).map_err(|m| (400, m))?);
    let pairs: Vec<(&str, &str)> = match (one.len(), two.len()) {
        (1, _) => two.iter().map(|d| (one[0].as_str(), d.as_str())).collect(),
        (n, m) if n == m => one.iter().zip(&two).map(|(q, d)| (q.as_str(), d.as_str())).collect(),
        (n, m) => return Err((400, format!("{a} has {n} texts and {b} {m}: one against many, or as many on each side"))),
    };
    let beside = if spec.rank.is_none() { pairs.len().saturating_mul(2 * spec.dims() * 4) } else { 0 };
    let c = count_answer(sh, req, pairs.len().saturating_mul(ITEM + FLOAT_BYTES), beside)?;
    let (scores, used) = pair_scores(sh, tx, spec, &pairs, activation(&v)?, false)?;
    let data: Vec<String> = scores.iter().enumerate().map(|(i, s)| format!("{{\"index\":{i},\"object\":\"score\",\"score\":{}}}", num(*s))).collect();
    Ok((
        format!(
            "{{\"id\":{},\"object\":\"list\",\"created\":{},\"model\":{},\"data\":[{}],\"usage\":{{\"prompt_tokens\":{used},\"total_tokens\":{used},\"completion_tokens\":0}}}}",
            jstr(&next_id("score")),
            now(),
            jstr(&sh.name),
            data.join(",")
        ),
        c,
    ))
}

/// The most label tokens a row of SGLang's scoring may name, and the most items of one request.
pub const MAX_LABELS: usize = 256;
pub const MAX_SCORE_ITEMS: usize = 1024;

/// SGLang's `/v1/score` of a model that writes text: for each item, the probabilities of the label tokens as the next token after the query and
/// the item (`item_first`: the item and the query), one pass of each sequence and no decode. `query` and each of `items` are texts or token ids (a
/// text query is tokenized with the tokenizer's special tokens, a text item with none, as SGLang joins them); `label_token_ids` is one list for
/// every item or a list an item. A row is each label's probability in the model's whole distribution, or with `apply_softmax` the softmax of the
/// labels' log-probabilities over `temperature` (which needs `apply_softmax`); `return_token_logprobs` gives the log-probabilities too. Answered
/// as SGLang answers: `{"scores": [[...]], "token_logprobs", "model", "usage", "object": "scoring"}`. What SGLang's route has beside (embedding
/// overrides, pooled hidden states, a score read at a token's every place) is refused in words.
fn label_scores(sh: &Shared, tx: &Sender<Job>, req: &Req, v: &Value) -> std::result::Result<(String, Counted), (u16, String)> {
    let bad = |m: String| (400u16, m);
    for (k, why) in [
        ("embed_override_token_id", "embedding overrides"),
        ("query_embed_overrides", "embedding overrides"),
        ("item_embed_overrides", "embedding overrides"),
        ("score_extraction_token", "a score read at every place of a token (setwise scoring)"),
        ("score_extraction_token_id", "a score read at every place of a token (setwise scoring)"),
        ("image_data", "images"),
    ] {
        if v.get(k).is_some_and(|x| !matches!(x, Value::Null)) {
            return Err(bad(format!("{k}: {why} are not served by this scoring: a query, items and label_token_ids")));
        }
    }
    if flag(v, "return_pooled_hidden_states", false)? {
        return Err(bad("return_pooled_hidden_states is not supported for a model that writes text".to_string()));
    }
    let vocab = sh.vocab.min(sh.tok.vocab_size());
    let ids_of = |x: &Value, what: &str| -> std::result::Result<Vec<u32>, (u16, String)> {
        let a = x.as_array().ok_or_else(|| bad(format!("{what}: a text or a list of token ids")))?;
        a.iter()
            .map(|t| t.as_u64().filter(|&t| (t as usize) < vocab).map(|t| t as u32))
            .collect::<Option<Vec<u32>>>()
            .ok_or_else(|| bad(format!("{what}: a token id that is not in the vocabulary (size {vocab})")))
    };
    let tokens = |x: &Value, what: &str, special: bool| -> std::result::Result<Vec<u32>, (u16, String)> {
        match x {
            Value::String(t) => sh.tok.encode_with(t, special).map_err(|e| bad(e.msg)),
            other => ids_of(other, what),
        }
    };
    let query = match v.get("query") {
        None | Some(Value::Null) => return Err(bad("query: the text, or its token ids, each item follows".to_string())),
        Some(q) => tokens(q, "query", true)?,
    };
    let items: Vec<Vec<u32>> = match v.get("items") {
        Some(Value::String(t)) => vec![sh.tok.encode_with(t, false).map_err(|e| bad(e.msg))?],
        Some(Value::Array(a)) if !a.is_empty() && a.len() <= MAX_SCORE_ITEMS => {
            a.iter().map(|x| tokens(x, "items", false)).collect::<std::result::Result<_, _>>()?
        }
        _ => return Err(bad(format!("items: a text, or a list of 1 to {MAX_SCORE_ITEMS} texts or lists of token ids"))),
    };
    // (the labels: one list for every item, or a list an item; a list's length is held to `MAX_LABELS` before it is read or copied, so a long list
    // is never made a list an item)
    let one_list = |x: &Value| -> std::result::Result<Vec<u32>, (u16, String)> {
        match x.as_array().map(|a| a.len()) {
            Some(n) if n == 0 || n > MAX_LABELS => Err(bad(format!("label_token_ids: {n} tokens in a list, where a list has 1 to {MAX_LABELS}"))),
            _ => ids_of(x, "label_token_ids"),
        }
    };
    let labels: Vec<Vec<u32>> = match v.get("label_token_ids") {
        Some(Value::Array(a)) if a.iter().all(|x| matches!(x, Value::Array(_))) && !a.is_empty() => {
            if a.len() != items.len() {
                return Err(bad(format!("label_token_ids has {} lists for {} items: one list for all, or one an item", a.len(), items.len())));
            }
            a.iter().map(&one_list).collect::<std::result::Result<_, _>>()?
        }
        Some(x) => vec![one_list(x)?; items.len()],
        None => unreachable!("asked where the request names them"),
    };
    let softmax = flag(v, "apply_softmax", false)?;
    let item_first = flag(v, "item_first", false)?;
    let with_lps = flag(v, "return_token_logprobs", false)?;
    let temperature = match v.get("temperature") {
        None | Some(Value::Null) => 1.0,
        Some(Value::Number(n)) => {
            n.parse::<f64>().ok().filter(|t| t.is_finite() && *t > 0.0).ok_or_else(|| bad("temperature must be finite and greater than zero".to_string()))?
        }
        Some(_) => return Err(bad("temperature must be finite and greater than zero".to_string())),
    };
    if temperature != 1.0 && !softmax {
        return Err(bad("temperature requires apply_softmax=True".to_string()));
    }
    let prompts: Vec<Vec<u32>> = items.iter().map(|i| if item_first { [&i[..], &query[..]].concat() } else { [&query[..], &i[..]].concat() }).collect();
    if let Some(p) = prompts.iter().find(|p| p.is_empty() || p.len() + 1 > sh.window) {
        return Err(bad(match p.len() {
            0 => "an empty query and item: nothing comes before the label".to_string(),
            n => format!("This model's maximum context length is {} tokens. However, a query and an item have {n} tokens: maximum context length", sh.window),
        }));
    }
    let rows: usize = labels.iter().map(Vec::len).sum();
    let c = count_answer(sh, req, rows.saturating_mul(FLOAT_BYTES * if with_lps { 2 } else { 1 }).saturating_add(items.len() * ITEM), 0)?;
    // (each sequence's first place, its labels' log-probabilities read there: one pass of its prompt, a token chosen and thrown away)
    let (salt, remote) = (salt_of(v), Remote { tx: tx.clone(), window: sh.window });
    let mut started = Vec::with_capacity(prompts.len());
    for (p, l) in prompts.iter().zip(&labels) {
        let reply = Reply {
            params: crate::sampler::Params { temperature: 0.0, logprob_ids: l.clone(), ..Default::default() },
            max_new: 1,
            ignore_eos: true,
            logprobs: Some(0),
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        started.push(remote.start_in(p, Vec::new(), &reply, (salt, 0, 0)).map_err(|e| (failure_status(&e), e.to_string()))?);
    }
    let (mut scores, mut lps) = (Vec::with_capacity(started.len()), Vec::with_capacity(started.len()));
    for (h, l) in started.iter().zip(&labels) {
        let mut found: Option<crate::sampler::Lp> = None;
        let ended = loop {
            match h.events.recv() {
                Ok(Ev::Lp(lp)) => found = found.or(Some(lp)),
                Ok(Ev::End(Ok(_))) => break Ok(()),
                Ok(Ev::End(Err(e))) => break Err((failure_status(&e), e.to_string())),
                Ok(_) => {}
                Err(_) => break Err((500, "the engine stopped".to_string())),
            }
        };
        if let Err(e) = ended {
            started.iter().for_each(|h| h.abort.store(true, Ordering::Relaxed));
            return Err(e);
        }
        let lp = found.ok_or((500u16, "the engine gave no log-probabilities for a scored sequence".to_string()))?;
        // (each label's log-probability at that place: the chosen token's where it is the label, else among the ones asked for)
        let of = |t: u32| if lp.token == t { Some(lp.logprob) } else { lp.top.iter().find(|x| x.0 == t).map(|x| x.1) };
        let row: Vec<f64> = l.iter().map(|&t| of(t)).collect::<Option<_>>().ok_or((500u16, "a label's log-probability was not read".to_string()))?;
        scores.push(label_row(&row, softmax, temperature));
        lps.push(row);
    }
    let used: usize = prompts.iter().map(Vec::len).sum();
    let list = |m: &[Vec<f64>]| m.iter().map(|r| format!("[{}]", r.iter().map(|x| number(*x)).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(",");
    let token_logprobs = if with_lps { format!("[{}]", list(&lps)) } else { "null".to_string() };
    Ok((
        format!(
            "{{\"scores\":[{}],\"pooled_hidden_states\":null,\"token_logprobs\":{token_logprobs},\"model\":{},\"usage\":{{\"prompt_tokens\":{used},\"total_tokens\":{used},\"completion_tokens\":0}},\"object\":\"scoring\"}}",
            list(&scores),
            jstr(&sh.name)
        ),
        c,
    ))
}

/// A row of SGLang's label scores from the labels' log-probabilities: each one's probability, or with `softmax` the softmax of them over
/// `temperature` (the labels' own shares, which sum to one).
pub fn label_row(lps: &[f64], softmax: bool, temperature: f64) -> Vec<f64> {
    if !softmax {
        return lps.iter().map(|x| x.exp()).collect();
    }
    let most = lps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = lps.iter().map(|x| ((x - most) / temperature).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

/// A number of a score's row as JSON: a finite one as it is written, another (an impossible label's) as 0.
fn number(x: f64) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "0.0".to_string()
    }
}

/// vLLM's and SGLang's `/classify`: each input's scores, one a label, the best label named. The inputs: `input` (texts, token ids; the tokenizer's
/// special tokens added to a text unless `add_special_tokens` is false) or `messages` (one chat, rendered by the template; none added unless asked).
fn classify(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<(String, Counted), (u16, String)> {
    let (v, spec) = body_and_spec(sh, req)?;
    let Some(rank) = &spec.rank else {
        return Err((
            400,
            format!("{} is an embedding model: it gives vectors and has no labels to classify by. Ask POST /v1/embeddings for its vectors.", sh.name),
        ));
    };
    let inputs: Vec<Vec<u32>> = match (v.get("messages"), v.get("input")) {
        (Some(m), None) => {
            let chat = sh.chat.as_ref().ok_or((400, format!("{} has no chat template to render messages by", sh.name)))?;
            let text = chat.render_json(m, &crate::chat::Options::new(false)).map_err(|e| (400, e.msg))?;
            let mut t = sh.tok.encode_with(&text, flag(&v, "add_special_tokens", false)?).map_err(|e| (400, e.msg))?;
            held(&mut t, spec.most(), false)?;
            vec![t]
        }
        (None, Some(_)) => {
            let special = flag(&v, "add_special_tokens", true)?;
            openai_inputs(v.get("input"))
                .map_err(|m| (400, m))?
                .into_iter()
                .map(|i| {
                    let mut t = match i {
                        Input::Text(text) => sh.tok.encode_with(&text, special).map_err(|e| (400, e.msg))?,
                        Input::Ids(t) => match t.iter().find(|&&x| x as usize >= sh.vocab) {
                            Some(x) => return Err((400, format!("token id {x} is outside the model's vocabulary of {}", sh.vocab))),
                            None => t,
                        },
                    };
                    held(&mut t, spec.most(), false)?;
                    Ok(t)
                })
                .collect::<std::result::Result<_, _>>()?
        }
        (Some(_), Some(_)) => return Err((400, "either \"input\" or \"messages\", not both".to_string())),
        (None, None) => return Err((400, "\"input\" (or a chat's \"messages\") is required".to_string())),
    };
    let used: usize = inputs.iter().map(Vec::len).sum();
    let activate = activation(&v)?;
    // (each input's scores, one a label, and the longest label's name)
    let label = rank.labels.iter().map(|l| jstr(l).len()).max().unwrap_or(0);
    let each = ITEM + label + rank.labels.len() * FLOAT_BYTES;
    let c = count_answer(sh, req, inputs.len().saturating_mul(each), inputs.len().saturating_mul(rank.labels.len() * 4))?;
    let data: Vec<String> = vectors(sh, tx, spec, inputs)?
        .into_iter()
        .enumerate()
        .map(|(i, mut s)| {
            if activate {
                rank.act.apply(&mut s);
            }
            let best = (0..s.len()).fold(0, |b, j| if s[j] > s[b] { j } else { b });
            let probs: Vec<String> = s.iter().map(|x| num(*x)).collect();
            format!("{{\"index\":{i},\"label\":{},\"probs\":[{}],\"num_classes\":{}}}", jstr(&rank.labels[best]), probs.join(","), rank.labels.len())
        })
        .collect();
    Ok((
        format!(
            "{{\"id\":{},\"object\":\"list\",\"created\":{},\"model\":{},\"data\":[{}],\"usage\":{{\"prompt_tokens\":{used},\"total_tokens\":{used},\"completion_tokens\":0}}}}",
            jstr(&next_id("classify")),
            now(),
            jstr(&sh.name),
            data.join(",")
        ),
        c,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::Pooling;
    use crate::sched::tests::{hidden_of, FAKE_WIDTH};
    use crate::server::embeddings::tests::floats;
    use crate::server::tests::{at, call, f64_of, serve_fake_in, serve_fake_tok, Fake};

    /// A template that lays a pair out as Nemotron 3.5 Rerank's does, `query: Q` and `passage: D` (one line here).
    const PAIR: &str = "query: {{ messages[0]['content'] }} passage: {{ messages[1]['content'] }}";

    /// The score head of the made-up reranker: the first dimension of the mean, less half the second.
    const W: [f32; FAKE_WIDTH] = [1.0, -0.5, 0.0, 0.0];

    /// The made-up tokenizer of these tests: `w1` ... `w40` are the ids 1 ... 40, `query:` 41 and `passage:` 42 (a text read by its whitespace).
    fn tok() -> Tok {
        let mut words: Vec<String> = (1..=40).map(|i| format!("w{i}")).collect();
        words.extend(["query:".to_string(), "passage:".to_string()]);
        crate::tok::tests::toy(&words.iter().map(String::as_str).collect::<Vec<_>>())
    }

    fn toks(text: &str) -> Vec<u32> {
        tok().encode(text).unwrap()
    }

    /// The made-up model served with the release files `files` (text) and `bins` in its directory, an input at most `most` tokens, the template `template`.
    fn serve_release(files: &[(&str, String)], bins: &[(&str, Vec<u8>)], most: usize, template: Option<&str>) -> std::net::SocketAddr {
        static N: AtomicU32 = AtomicU32::new(0);
        let rt = crate::runtime::context::Context::new();
        let dir = std::env::temp_dir().join(format!("glyd-rerank-serve-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let put = |f: &str, b: &[u8]| {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b).unwrap();
        };
        files.iter().for_each(|(f, t)| put(f, t.as_bytes()));
        bins.iter().for_each(|(f, b)| put(f, b));
        let spec = Pooled::read(&dir).unwrap().unwrap();
        spec.set_most(most);
        let _ = rt.embedding.set(spec);
        let chat = template.map(|t| crate::chat::Chat::from_template(t).unwrap());
        serve_fake_tok(Fake::new(64, 32), tok(), chat, Operator::default(), 2, false, None, &[], rt)
    }

    /// The made-up model served as a reranker of one label, reading both ways (as Nemotron 3.5 Rerank's files say it: a CrossEncoder of a Transformer, a
    /// mean Pooling and a Dense module of one output and no bias), its scores put through `act` (None: the release says none, so a sigmoid); an input at
    /// most `most` tokens; its pairs laid out by `template`.
    fn serve_reranker(act: Option<&str>, most: usize, template: Option<&str>) -> std::net::SocketAddr {
        let act = act.map_or(String::new(), |a| format!(",\"activation_fn\":\"{a}\""));
        let files = [
            ("config.json", format!("{{\"hidden_size\":{FAKE_WIDTH},\"is_causal\":false,\"id2label\":{{\"0\":\"LABEL_0\"}}}}")),
            (
                "modules.json",
                r#"[{"path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},{"path":"1_Pooling","type":"sentence_transformers.sentence_transformer.modules.pooling.Pooling"},{"path":"2_Dense","type":"sentence_transformers.base.modules.dense.Dense"}]"#.to_string(),
            ),
            ("1_Pooling/config.json", format!("{{\"embedding_dimension\":{FAKE_WIDTH},\"pooling_mode\":\"mean\"}}")),
            ("2_Dense/config.json", format!("{{\"in_features\":{FAKE_WIDTH},\"out_features\":1,\"bias\":false,\"activation_function\":\"torch.nn.modules.linear.Identity\"}}")),
            ("config_sentence_transformers.json", format!("{{\"model_type\":\"CrossEncoder\"{act}}}")),
            ("sentence_bert_config.json", r#"{"modality_config":{"text":{},"message":{"format":"structured"}}}"#.to_string()),
        ];
        let head = crate::embed::tests::safetensors(&[("linear.weight", &[1, FAKE_WIDTH as u64], &W)]);
        serve_release(&files, &[("2_Dense/model.safetensors", head)], most, template)
    }

    /// The made-up model served as an embedding model: the mean of its rows read in order, normalised.
    fn serve_embedder() -> std::net::SocketAddr {
        let files = [
            ("config.json", format!("{{\"hidden_size\":{FAKE_WIDTH}}}")),
            ("modules.json", r#"[{"path":"","type":"sentence_transformers.models.Transformer"},{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"},{"path":"2_Normalize","type":"sentence_transformers.models.Normalize"}]"#.to_string()),
            ("1_Pooling/config.json", format!("{{\"embedding_dimension\":{FAKE_WIDTH},\"pooling_mode\":\"mean\"}}")),
        ];
        serve_release(&files, &[], 32, None)
    }

    /// The text the template lays the pair (`q`, `d`) out as.
    fn pair(q: &str, d: &str) -> String {
        format!("query: {q} passage: {d}")
    }

    /// The made-up reranker's raw score of the tokens `t` (read both ways, their mean through `W`).
    fn raw_of(t: &[u32]) -> f32 {
        let v = crate::embed::pool(Pooling::Mean, &hidden_of(t, true), FAKE_WIDTH);
        W.iter().zip(&v).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
    }

    /// The made-up reranker's raw score of the pair (`q`, `d`).
    fn raw(q: &str, d: &str) -> f32 {
        raw_of(&toks(&pair(q, d)))
    }

    fn sigmoid(x: f32) -> f32 {
        (1.0 / (1.0 + (-x as f64).exp())) as f32
    }

    fn parse(b: &str) -> Value {
        json::parse(b).unwrap_or_else(|e| panic!("{e}: {b}"))
    }

    /// A refusal's words (`error.message`).
    fn said(b: &str) -> String {
        at(&parse(b), &["error", "message"]).as_str().unwrap_or("").to_string()
    }

    /// Jina's shape (`documents`) and TEI's (`texts`) at every name of the route: each document's score the head's of the pair as the template lays it
    /// out, the highest first, the document echoed where asked, the tokens counted; `top_n` keeps the first; TEI's answer is the list alone, its text
    /// where `return_text`. Refusals in words: no query, no documents, a negative `top_n`, an image, a pair past what the model takes.
    #[test]
    fn rerank_in_jina_and_tei_shapes_on_the_made_up_reranker() {
        let addr = serve_reranker(Some("torch.nn.modules.linear.Identity"), 32, Some(PAIR));
        let docs = ["w7", "w2 w9", "w4", "w11 w12 w13"];
        let want: Vec<f32> = docs.iter().map(|d| raw("w3 w5", d)).collect();
        let mut order: Vec<usize> = (0..docs.len()).collect();
        order.sort_by(|&a, &b| want[b].total_cmp(&want[a]).then(a.cmp(&b)));
        assert!(order != [0, 1, 2, 3] && want.windows(2).all(|w| w[0] != w[1]), "the made-up scores: {want:?}");
        let used: usize = docs.iter().map(|d| toks(&pair("w3 w5", d)).len()).sum();
        for path in ["/v1/rerank", "/rerank", "/v2/rerank", "/reranking", "/v1/reranking"] {
            let (st, b) = call(addr, path, r#"{"model":"fake","query":"w3 w5","documents":["w7","w2 w9","w4","w11 w12 w13"]}"#);
            assert_eq!(st, 200, "{path}: {b}");
            let v = parse(&b);
            assert_eq!((at(&v, &["object"]).as_str(), at(&v, &["model"]).as_str()), (Some("list"), Some("fake")), "{path}");
            assert!(at(&v, &["id"]).as_str().is_some_and(|i| i.starts_with("rerank-")), "{b}");
            assert_eq!((f64_of(at(&v, &["usage", "prompt_tokens"])), f64_of(at(&v, &["usage", "total_tokens"]))), (used as f64, used as f64));
            let results = at(&v, &["results"]).as_array().unwrap();
            assert_eq!(results.len(), 4);
            for (k, r) in results.iter().enumerate() {
                let i = order[k];
                assert_eq!(f64_of(at(r, &["index"])) as usize, i, "{path}: {b}");
                assert_eq!(f64_of(at(r, &["relevance_score"])) as f32, want[i], "{path}: {b}");
                assert_eq!(at(r, &["document", "text"]).as_str(), Some(docs[i]));
            }
        }
        // (top_n, the documents left out, llama.cpp's {"text": ...} objects)
        let (_, b) = call(
            addr,
            "/v1/rerank",
            r#"{"query":{"text":"w3 w5"},"documents":[{"text":"w7"},"w2 w9",{"text":["w4"]},"w11 w12 w13"],"top_n":2,"return_documents":false}"#,
        );
        let v = parse(&b);
        let results = at(&v, &["results"]).as_array().unwrap();
        assert_eq!(results.len(), 2, "{b}");
        assert_eq!((f64_of(at(&results[1], &["index"])) as usize, f64_of(at(&results[1], &["relevance_score"])) as f32), (order[1], want[order[1]]));
        assert!(results.iter().all(|r| r.get("document").is_none()), "{b}");
        // (TEI's: the list alone, `score`, the text where asked)
        let (st, b) = call(addr, "/rerank", r#"{"query":"w3 w5","texts":["w7","w2 w9","w4","w11 w12 w13"],"return_text":true}"#);
        assert_eq!(st, 200, "{b}");
        let list = parse(&b);
        let list = list.as_array().unwrap();
        assert_eq!(
            list.iter()
                .map(|r| (f64_of(at(r, &["index"])) as usize, f64_of(at(r, &["score"])) as f32, at(r, &["text"]).as_str().unwrap().to_string()))
                .collect::<Vec<_>>(),
            order.iter().map(|&i| (i, want[i], docs[i].to_string())).collect::<Vec<_>>()
        );
        let (_, b) = call(addr, "/rerank", r#"{"query":"w3 w5","texts":["w7"]}"#);
        assert!(!b.contains("\"text\"") && b.starts_with("[{\"index\":0,\"score\":"), "{b}");
        for (body, words) in [
            (r#"{"documents":["w7"]}"#, "\"query\" must be provided"),
            (r#"{"query":"w3"}"#, "\"documents\" must be a non-empty list"),
            (r#"{"query":"w3","documents":[]}"#, "must be a non-empty list"),
            (r#"{"query":"w3","documents":["w7"],"top_n":-1}"#, "\"top_n\" must be >= 0"),
            (r#"{"query":"w3","documents":[{"image":"http://x/y.png"}]}"#, "an image"),
            (r#"{"query":"w3","documents":[5]}"#, "must be a string or an object"),
        ] {
            let (st, b) = call(addr, "/v1/rerank", body);
            assert!(st == 400 && said(&b).contains(words), "{body}: {st} {b}");
        }
        // (a pair past what an input may have: refused, or cut to it where TEI's `truncate` asks)
        let short = serve_reranker(Some("torch.nn.modules.linear.Identity"), 5, Some(PAIR));
        let (st, b) = call(short, "/v1/rerank", r#"{"query":"w3 w5","documents":["w7 w8"]}"#);
        assert!(st == 400 && said(&b).contains("maximum context length is 5 tokens"), "{st} {b}");
        let (st, b) = call(short, "/rerank", r#"{"query":"w3 w5","texts":["w7 w8"],"truncate":true}"#);
        assert_eq!(st, 200, "{b}");
        assert_eq!(f64_of(at(&parse(&b), &["0", "score"])) as f32, raw_of(&toks(&pair("w3 w5", "w7 w8"))[..5]));
    }

    /// vLLM's `/score` (one against many, or as many on each side, under each pair of names) and `/classify` (`input` texts and ids, a chat's
    /// `messages`): the release's activation unless `use_activation` is false (a release that says none: the sigmoid of one label). Refusals in words.
    #[test]
    fn score_and_classify_on_the_made_up_reranker() {
        let addr = serve_reranker(None, 32, Some(PAIR));
        let (st, b) = call(addr, "/score", r#"{"model":"fake","text_1":"w3 w5","text_2":["w7","w4 w6"]}"#);
        assert_eq!(st, 200, "{b}");
        let v = parse(&b);
        assert!(at(&v, &["id"]).as_str().is_some_and(|i| i.starts_with("score-")) && f64_of(at(&v, &["created"])) > 0.0, "{b}");
        let scores = |v: &Value| at(v, &["data"]).as_array().unwrap().iter().map(|d| f64_of(at(d, &["score"])) as f32).collect::<Vec<_>>();
        assert_eq!(scores(&v), [sigmoid(raw("w3 w5", "w7")), sigmoid(raw("w3 w5", "w4 w6"))]);
        assert_eq!((at(&v, &["data", "1", "object"]).as_str(), f64_of(at(&v, &["data", "1", "index"]))), (Some("score"), 1.0));
        let (_, b) = call(addr, "/v1/score", r#"{"queries":["w3","w5 w6"],"documents":["w7","w4"],"use_activation":false}"#);
        assert_eq!(scores(&parse(&b)), [raw("w3", "w7"), raw("w5 w6", "w4")]);
        let (_, b) = call(addr, "/score", r#"{"queries":"w3","items":["w7"]}"#);
        assert_eq!(scores(&parse(&b)), [sigmoid(raw("w3", "w7"))]);
        for (body, words) in [
            (r#"{"text_1":["w1","w2"],"text_2":["w3","w4","w5"]}"#, "one against many"),
            (r#"{"text_1":"w3"}"#, "the pairs to score"),
            (r#"{"query":"w3","items":["w7"],"label_token_ids":[1,2]}"#, "label_token_ids"),
            (r#"{"text_1":"w3","text_2":["w7"],"use_activation":"yes"}"#, "must be true or false"),
        ] {
            let (st, b) = call(addr, "/score", body);
            assert!(st == 400 && said(&b).contains(words), "{body}: {st} {b}");
        }
        // (classify: texts, ids, a chat's messages through the template; probs the activated scores, the best label named)
        let (st, b) = call(addr, "/classify", r#"{"model":"fake","input":["w3 w5 w7","w2"]}"#);
        assert_eq!(st, 200, "{b}");
        let v = parse(&b);
        assert!(at(&v, &["id"]).as_str().is_some_and(|i| i.starts_with("classify-")), "{b}");
        assert_eq!(
            (at(&v, &["data", "0", "label"]).as_str(), f64_of(at(&v, &["data", "0", "num_classes"])), f64_of(at(&v, &["usage", "prompt_tokens"]))),
            (Some("LABEL_0"), 1.0, 4.0)
        );
        assert_eq!(floats(at(&v, &["data", "0", "probs"])), [sigmoid(raw_of(&toks("w3 w5 w7")))]);
        assert_eq!(floats(at(&v, &["data", "1", "probs"])), [sigmoid(raw_of(&toks("w2")))]);
        let (_, b) = call(addr, "/v1/classify", r#"{"input":[3,5,7],"use_activation":false}"#);
        assert_eq!(floats(at(&parse(&b), &["data", "0", "probs"])), [raw_of(&[3, 5, 7])]);
        let (_, b) = call(addr, "/classify", r#"{"messages":[{"role":"query","content":"w3 w5"},{"role":"document","content":"w7"}],"use_activation":false}"#);
        assert_eq!(floats(at(&parse(&b), &["data", "0", "probs"])), [raw("w3 w5", "w7")]);
        for (body, words) in
            [(r#"{}"#, "is required"), (r#"{"input":"w3","messages":[]}"#, "not both"), (r#"{"input":[[999999]]}"#, "outside the model's vocabulary")]
        {
            let (st, b) = call(addr, "/classify", body);
            assert!(st == 400 && said(&b).contains(words), "{body}: {st} {b}");
        }
    }

    /// An embedding model scores a pair by the cosine of the two texts' vectors (vLLM's bi-encoder scoring) and has no labels to classify by; a reranker
    /// gives no vectors and writes no text; a model that writes text scores nothing; a reranker with no template refuses its pairs in words.
    #[test]
    fn each_kind_of_model_answers_the_routes_it_has() {
        let embedding = serve_embedder();
        let (st, b) = call(embedding, "/v1/rerank", r#"{"query":"w3 w5","documents":["w7","w3 w5"]}"#);
        assert_eq!(st, 200, "{b}");
        let v = parse(&b);
        let vector = |t: &str| {
            let mut v = crate::embed::pool(Pooling::Mean, &hidden_of(&toks(t), false), FAKE_WIDTH);
            crate::embed::normalize(&mut v);
            v
        };
        let c = cosine(&vector("w3 w5"), &vector("w7"));
        assert!(c < 0.99, "the made-up vectors differ: {c}");
        // (the query against itself first: a cosine of 1)
        assert_eq!(f64_of(at(&v, &["results", "0", "index"])), 1.0, "{b}");
        assert!((f64_of(at(&v, &["results", "0", "relevance_score"])) - 1.0).abs() < 1e-6, "{b}");
        assert_eq!(f64_of(at(&v, &["results", "1", "relevance_score"])) as f32, c);
        // (each text read once: the query's tokens and the other document's)
        assert_eq!(f64_of(at(&v, &["usage", "prompt_tokens"])), 3.0, "{b}");
        let (st, b) = call(embedding, "/classify", r#"{"input":"w3"}"#);
        assert!(st == 400 && said(&b).contains("no labels to classify by"), "{st} {b}");
        let reranker = serve_reranker(None, 32, Some(PAIR));
        for (path, body) in [("/v1/embeddings", r#"{"input":"w3"}"#), ("/api/embed", r#"{"input":"w3"}"#)] {
            let (st, b) = call(reranker, path, body);
            assert!(st == 400 && b.contains("is a reranker: its score head gives scores, not vectors"), "{path}: {st} {b}");
        }
        let (st, b) = call(reranker, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"w1"}]}"#);
        assert!(st == 400 && b.contains("is a reranker: it scores documents and writes no text"), "{st} {b}");
        let chat = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], crate::runtime::context::Context::new());
        let (st, b) = call(chat, "/v1/rerank", r#"{"query":"q","documents":["d"]}"#);
        assert!(st == 400 && b.contains("not a reranker or an embedding model"), "{st} {b}");
        let bare = serve_reranker(None, 32, None);
        let (st, b) = call(bare, "/v1/rerank", r#"{"query":"w3","documents":["w7"]}"#);
        assert!(st == 500 && b.contains("has no chat template"), "{st} {b}");
    }

    /// The made-up model as an embedding model 1,024 wide (a mean, a Dense module from its 4 values to 1,024, normalised): the reviewer's width.
    fn serve_wide() -> std::net::SocketAddr {
        const WIDE: usize = 1024;
        let files = [
            ("config.json", format!("{{\"hidden_size\":{FAKE_WIDTH}}}")),
            (
                "modules.json",
                r#"[{"path":"","type":"sentence_transformers.models.Transformer"},{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"},{"path":"2_Dense","type":"sentence_transformers.models.Dense"},{"path":"3_Normalize","type":"sentence_transformers.models.Normalize"}]"#.to_string(),
            ),
            ("1_Pooling/config.json", format!("{{\"embedding_dimension\":{FAKE_WIDTH},\"pooling_mode\":\"mean\"}}")),
            ("2_Dense/config.json", format!("{{\"in_features\":{FAKE_WIDTH},\"out_features\":{WIDE},\"bias\":false,\"activation_function\":\"torch.nn.modules.linear.Identity\"}}")),
        ];
        let w: Vec<f32> = (0..WIDE * FAKE_WIDTH).map(|i| (i % 13) as f32 * 0.37 - 2.1).collect();
        let dense = crate::embed::tests::safetensors(&[("linear.weight", &[WIDE as u64, FAKE_WIDTH as u64], &w)]);
        serve_release(&files, &[("2_Dense/model.safetensors", dense)], 64, None)
    }

    /// The rerank answer is written once into a string of the room it takes (#1443): three documents of 4 MiB echoed make one answer whose room is
    /// what it holds (no growing, no copies of each result beside it), in vLLM's and TEI's forms, each the same JSON as the results' list says.
    #[test]
    fn a_rerank_answer_that_echoes_long_documents_is_made_once() {
        let docs: Vec<String> = (0..3).map(|k| format!("{k}").repeat(4 << 20)).collect();
        let (scores, order) = (vec![0.5f32, 0.9, 0.1], vec![1usize, 0, 2]);
        for tei in [false, true] {
            let body = rerank_body(if tei { Form::Tei } else { Form::Jina }, true, &docs, &scores, &order, "\"m\"", "\"id\"", 7);
            assert!(body.capacity() >= body.len() && body.capacity() < body.len() + 4096, "room {} for {}", body.capacity(), body.len());
            let v = parse(&body);
            let list = if tei { v.clone() } else { v.get("results").unwrap().clone() };
            let first = &list.as_array().unwrap()[0];
            assert_eq!(first.get("index").and_then(Value::as_u64), Some(1));
            let text = if tei { first.get("text") } else { first.get("document").and_then(|d| d.get("text")) };
            assert_eq!(text.and_then(Value::as_str).map(str::len), Some(4 << 20));
        }
        let plain = rerank_body(Form::Jina, false, &docs, &scores, &order, "\"m\"", "\"id\"", 7);
        assert!(plain.len() < 1024 && !plain.contains("document"), "{plain}");
        // (#1089, SGLang's answer: a bare list, each `score`, the document's text as a string where echoed, `index` and `meta_info`, the highest
        // first as the order gives them; made once, in the room it takes)
        let body = rerank_body(Form::Sglang, true, &docs, &scores, &order, "\"m\"", "\"id\"", 7);
        assert!(body.capacity() >= body.len() && body.capacity() < body.len() + 4096, "room {} for {}", body.capacity(), body.len());
        let list = parse(&body);
        let list = list.as_array().unwrap();
        let first = &list[0];
        assert_eq!(
            (list.len(), first.get("index").and_then(Value::as_u64), first.get("document").and_then(Value::as_str).map(str::len)),
            (3, Some(1), Some(4 << 20))
        );
        assert_eq!(f64_of(first.get("score").unwrap()) as f32, 0.9);
        assert_eq!(first.get("meta_info").and_then(|m| m.get("prompt_tokens")).and_then(Value::as_u64), Some(7));
        let bare = rerank_body(Form::Sglang, false, &docs, &scores, &order, "\"m\"", "\"id\"", 7);
        assert!(bare.len() < 1024 && !bare.contains("document") && bare.starts_with("[{\"score\":"), "{bare}");
        // (the operator's word: jina, sglang, or refused in words)
        assert!(set_rerank_answer(Some("sglang")).is_ok() && SGLANG_ANSWER.load(Ordering::Relaxed));
        assert!(set_rerank_answer(None).is_ok() && !SGLANG_ANSWER.load(Ordering::Relaxed));
        assert!(set_rerank_answer(Some("tei")).unwrap_err().contains("jina (Jina's, Cohere's and vLLM's object, the default) or sglang"));
    }

    /// The reviewer's first case on `path`: one request of 2,048 short texts (`body`) to a client that reads nothing. While it does not read, its address's
    /// share of bodies holds at least the answer the server made; once read, that is no less than its bytes, no more than three times them, and given back.
    fn an_unread_answer_is_counted(path: &str, body: &str) {
        use std::io::{Read, Write};
        let addr = serve_wide();
        let lo: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let conns = crate::server::conns::process();
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        c.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes())
            .unwrap();
        // (the answer is made and counted, and its writer waits for the client)
        crate::server::embeddings::tests::wait_for(|| conns.bodies_of(lo) > 32 << 20, "the answer's bytes counted while it is not read");
        std::thread::sleep(std::time::Duration::from_millis(200));
        let while_unread = conns.bodies_of(lo);
        let mut raw = Vec::new();
        c.read_to_end(&mut raw).unwrap();
        let sent =
            crate::server::embeddings::tests::SENT.lock().unwrap().iter().copied().filter(|s| s.0 + 256 >= raw.len() && s.0 <= raw.len()).max_by_key(|s| s.0);
        let (made, counted) = sent.expect("the answer was written counted");
        assert!(raw.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&raw[..200.min(raw.len())]));
        assert!(counted >= made && while_unread >= counted, "made {made}, counted {counted}, held while unread {while_unread}");
        assert!(counted <= 3 * made, "made {made}, counted {counted}");
        crate::server::embeddings::tests::wait_for(|| conns.bodies_of(lo) < counted, "given back once it is written");
    }

    #[test]
    fn an_unread_v1_embeddings_answer_is_counted_in_its_address_share() {
        let texts = vec!["\"w1\""; 2048].join(",");
        an_unread_answer_is_counted("/v1/embeddings", &format!("{{\"input\":[{texts}],\"encoding_format\":\"float\"}}"));
    }

    #[test]
    fn an_unread_v2_embed_answer_is_counted_in_its_address_share() {
        let texts = vec!["\"w1\""; 2048].join(",");
        an_unread_answer_is_counted("/v2/embed", &format!("{{\"texts\":[{texts}],\"embedding_types\":[\"float\",\"base64\",\"binary\",\"ubinary\"]}}"));
    }
}
