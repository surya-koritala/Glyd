//! The embedding routes (#175): OpenAI's `POST /v1/embeddings` (`input` a string, a list of strings, a list of token ids or a list of such lists;
//! `encoding_format` float or base64; `dimensions` where the release says its vector may be cut; vLLM's `add_special_tokens`; `input_type`, the name of
//! one of the release's prompts put before each text, as vLLM's and Cohere's embedding requests name it), Ollama's `POST /api/embed`
//! (`input` a string or a list; `truncate`, `dimensions`; every vector normalised, as Ollama's are) and its older `POST /api/embeddings` (`prompt`: one
//! vector, the model's own). The inputs are tokenized here (the tokenizer's special tokens added, as sentence-transformers' tokenizer call adds them, the
//! release's default prompt before the text), run on the engine's thread (`Job::Embed`: each input's final hidden states, `sched::ModelStep::hidden`) and
//! pooled here as the release says (src/embed.rs). A model that writes text is refused in words: its hidden states are not made into vectors for it.

use super::*;
use crate::embed::{base64, json_floats, normalize, Spec};

/// Why `name`, a model that writes text, gives no vectors.
pub(crate) fn not_embedding(name: &str) -> String {
    format!(
        "{name} is a model that writes text, not an embedding model: its release says no pooling (no sentence-transformers modules.json with a Pooling \
         module, no `pooling` key in its config.json), so its hidden states are not made into vectors. Serve an embedding model for embeddings."
    )
}

/// Why `name`, an embedding model, writes no reply.
pub(crate) fn not_text(name: &str, rank: bool) -> String {
    match rank {
        true => format!("{name} is a reranker: it scores documents and writes no text. Ask POST /v1/rerank (or /score, /classify) for its scores."),
        false => {
            format!("{name} is an embedding model: it gives vectors and writes no text. Ask POST /v1/embeddings, or Ollama's POST /api/embed, for its vectors.")
        }
    }
}

/// One input of a request: a text, or its token ids.
pub(super) enum Input {
    Text(String),
    Ids(Vec<u32>),
}

/// The inputs of OpenAI's `input`: a string, a list of strings, a list of token ids (one input) or a list of lists of ids.
pub(super) fn openai_inputs(v: Option<&Value>) -> std::result::Result<Vec<Input>, String> {
    let ids = |a: &[Value]| a.iter().map(|x| x.as_u64().filter(|&n| n <= u32::MAX as u64).map(|n| n as u32)).collect::<Option<Vec<u32>>>();
    let shapes = "'input' must be a string, a list of strings, a list of token ids or a list of lists of token ids";
    match v {
        Some(Value::String(t)) => Ok(vec![Input::Text(t.clone())]),
        Some(Value::Array(a)) if a.is_empty() => Err("'input' cannot be an empty list".into()),
        Some(Value::Array(a)) if a.iter().all(|x| matches!(x, Value::String(_))) => {
            Ok(a.iter().filter_map(Value::as_str).map(|t| Input::Text(t.to_string())).collect())
        }
        Some(Value::Array(a)) if a.iter().all(|x| matches!(x, Value::Number(_))) => ids(a).map(|t| vec![Input::Ids(t)]).ok_or_else(|| shapes.into()),
        Some(Value::Array(a)) => {
            a.iter().map(|x| x.as_array().and_then(ids).filter(|t| !t.is_empty()).map(Input::Ids).ok_or_else(|| shapes.to_string())).collect()
        }
        Some(_) => Err(shapes.into()),
        None => Err("'input' is required".into()),
    }
}

/// Each input's tokens: a text's with the tokenizer's special tokens where `special` and `prompt` (the release's default, or the one a request names)
/// before it, ids as they are (within the vocabulary). Past what an input may have (`Spec::most`): cut to it where `truncate`, else refused (400) in vLLM's words.
fn tokens_of(sh: &Shared, spec: &Spec, inputs: Vec<Input>, prompt: &str, special: bool, truncate: bool) -> std::result::Result<Vec<Vec<u32>>, (u16, String)> {
    let most = spec.most();
    inputs
        .into_iter()
        .map(|i| {
            let mut t = match i {
                Input::Text(text) => sh.tok.encode_with(&format!("{prompt}{text}"), special).map_err(|e| (400, e.msg))?,
                Input::Ids(t) => {
                    if let Some(&x) = t.iter().find(|&&x| x as usize >= sh.vocab) {
                        return Err((400, format!("token id {x} is outside the model's vocabulary of {}", sh.vocab)));
                    }
                    t
                }
            };
            if t.is_empty() {
                return Err((400, "an input of no tokens: give text, or the tokenizer's special tokens".to_string()));
            }
            if t.len() > most {
                if !truncate {
                    return Err((
                        400,
                        format!(
                            "This model's maximum context length is {most} tokens. However, you requested {} tokens in the input for embedding generation. \
                             Please reduce the length of the input.",
                            t.len()
                        ),
                    ));
                }
                t.truncate(most);
            }
            Ok(t)
        })
        .collect()
}

/// The inputs' vectors as the release makes them (`Spec::pool`): the hidden states of each from the engine's thread, pooled here (a reranker's: its raw
/// scores).
pub(super) fn vectors(sh: &Shared, tx: &Sender<Job>, spec: &Spec, inputs: Vec<Vec<u32>>) -> std::result::Result<Vec<Vec<f32>>, (u16, String)> {
    held_to(sh.rt.admission(), &inputs)?;
    let (out, back) = std::sync::mpsc::channel();
    tx.send(Job::Embed(crate::sched::Embed { inputs, both_ways: spec.both_ways, out })).map_err(|_| (503, "the engine is not running".to_string()))?;
    let rows = match back.recv() {
        Ok(Ok(rows)) => rows,
        Ok(Err(e)) => return Err((failure_status(&e), e.msg)),
        Err(_) => return Err((500, "the engine dropped the request".to_string())),
    };
    rows.iter().map(|r| spec.pool(r).map_err(|e| (500, e.msg))).collect()
}

/// The operator's bounds of one request's inputs (`ops::Admission::max_inputs`, `max_input_tokens`): 413 in words past either. Each input is its own pass
/// (and its own round of the step watchdog), bounded by the context; these bound how long one request holds the engine.
pub(super) fn held_to(a: &crate::ops::Admission, inputs: &[Vec<u32>]) -> std::result::Result<(), (u16, String)> {
    if inputs.len() > a.max_inputs {
        return Err((
            413,
            format!("{} inputs in one request, where the server takes {} (--max-client-batch-size): send them in several requests", inputs.len(), a.max_inputs),
        ));
    }
    let tokens: usize = inputs.iter().map(Vec::len).sum();
    if tokens > a.max_input_tokens {
        return Err((
            413,
            format!(
                "{tokens} tokens of inputs in one request, where the server takes {} (--max-client-batch-tokens): send them in several requests",
                a.max_input_tokens
            ),
        ));
    }
    Ok(())
}

/// OpenAI's `POST /v1/embeddings`.
pub(super) fn openai(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    match openai_answer(sh, tx, req) {
        Ok(body) => respond_with(s, 200, "application/json", cors, body.as_bytes()),
        Err((code, msg)) => respond_with(s, code, "application/json", &retry_headers(cors, code, &msg), error_body(&msg, code).as_bytes()),
    }
}

/// Why `name`, a reranker, gives no vectors.
pub(crate) fn not_vectors(name: &str) -> String {
    format!("{name} is a reranker: its score head gives scores, not vectors. Ask POST /v1/rerank (or /score, /classify) for its scores.")
}

/// The model's pooling where it is an embedding model: a model that writes text and a reranker are refused in words.
fn embedding_spec(sh: &Shared) -> std::result::Result<&Spec, (u16, String)> {
    match sh.rt.embedding.get() {
        None => Err((400, not_embedding(&sh.name))),
        Some(s) if s.rank.is_some() => Err((400, not_vectors(&sh.name))),
        Some(s) => Ok(s),
    }
}

fn openai_answer(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<String, (u16, String)> {
    let spec = embedding_spec(sh)?;
    let body = json_body(req)?;
    let v = std::str::from_utf8(&body).ok().and_then(|t| json::parse(t).ok()).filter(|v| matches!(v, Value::Object(_)));
    let v = v.ok_or((400, "the body is not a JSON object".to_string()))?;
    let inputs = openai_inputs(v.get("input")).map_err(|m| (400, m))?;
    let b64 = match v.get("encoding_format") {
        None | Some(Value::Null) => false,
        Some(f) => match f.as_str() {
            Some("float") => false,
            Some("base64") => true,
            _ => return Err((400, format!("encoding_format {}: 'float' or 'base64'", json::to_compact(f)))),
        },
    };
    let dims = match v.get("dimensions") {
        None | Some(Value::Null) => None,
        Some(d) => Some(spec.cut_check(d.as_i64().ok_or((400, "dimensions must be an integer".to_string()))?, &sh.name).map_err(|m| (400, m))?),
    };
    let special = v.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(true);
    // (vLLM's and Cohere's `input_type`: the release's prompt of that name before each text, in place of its default)
    let named = match v.get("input_type") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) => Some(n.as_str()),
        Some(_) => return Err((400, "input_type must be a string: the name of one of the model's prompts".to_string())),
    };
    let prompt = spec.prompt_named(named).map_err(|m| (400, m))?;
    let tokens = tokens_of(sh, spec, inputs, prompt, special, false)?;
    let used: usize = tokens.iter().map(Vec::len).sum();
    let data: Vec<String> = vectors(sh, tx, spec, tokens)?
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            let e = dims.map_or(e.clone(), |d| spec.cut(e, d));
            let e = if b64 { jstr(&base64(&e)) } else { json_floats(&e) };
            format!("{{\"object\":\"embedding\",\"index\":{i},\"embedding\":{e}}}")
        })
        .collect();
    Ok(format!(
        "{{\"object\":\"list\",\"data\":[{}],\"model\":{},\"usage\":{{\"prompt_tokens\":{used},\"total_tokens\":{used}}}}}",
        data.join(","),
        jstr(&sh.name)
    ))
}

/// `{"error": "..."}`, as Ollama says what went wrong.
fn ollama_fail(s: &mut dyn Conn, cors: &str, code: u16, msg: &str) {
    respond_with(s, code, "application/json; charset=utf-8", &retry_headers(cors, code, msg), format!("{{\"error\":{}}}", jstr(msg)).as_bytes());
}

/// Ollama's `POST /api/embed` (`legacy` false: `input`, every vector normalised, `{"embeddings": [...]}`) and `POST /api/embeddings` (`legacy`: `prompt`,
/// the model's own vector, `{"embedding": [...]}`). An input past what the model takes is cut to it unless `truncate` is false, as Ollama's server does.
pub(super) fn ollama(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, legacy: bool) {
    let cors = req.cors.as_str();
    match ollama_answer(sh, tx, req, legacy) {
        Ok(body) => respond_with(s, 200, "application/json; charset=utf-8", cors, body.as_bytes()),
        Err((code, msg)) => ollama_fail(s, cors, code, &msg),
    }
}

fn ollama_answer(sh: &Shared, tx: &Sender<Job>, req: &Req, legacy: bool) -> std::result::Result<String, (u16, String)> {
    let began = std::time::Instant::now();
    let spec = embedding_spec(sh)?;
    let body = body_of(req)?;
    let v = match std::str::from_utf8(&body).ok().and_then(|t| json::parse(t).ok()) {
        Some(v @ Value::Object(_)) => v,
        _ if body.iter().all(u8::is_ascii_whitespace) => return Err((400, "missing request body".into())),
        _ => return Err((400, "invalid JSON".into())),
    };
    let model = v.get("model").and_then(Value::as_str).filter(|m| !m.is_empty()).unwrap_or(&sh.name).to_string();
    if legacy {
        // (an empty prompt loads the model, as Ollama's: no vector)
        let text = v.get("prompt").and_then(Value::as_str).unwrap_or("");
        if text.is_empty() {
            return Ok("{\"embedding\":[]}".to_string());
        }
        let tokens = tokens_of(sh, spec, vec![Input::Text(text.to_string())], &spec.prompt, true, true)?;
        let e = vectors(sh, tx, spec, tokens)?.pop().unwrap_or_default();
        return Ok(format!("{{\"embedding\":{}}}", json_floats(&e)));
    }
    let inputs: Vec<Input> = match v.get("input") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(t)) if t.is_empty() => Vec::new(),
        Some(Value::String(t)) => vec![Input::Text(t.clone())],
        Some(Value::Array(a)) if a.iter().all(|x| matches!(x, Value::String(_))) => {
            a.iter().filter_map(Value::as_str).map(|t| Input::Text(t.to_string())).collect()
        }
        Some(_) => return Err((400, "invalid input type".into())),
    };
    let dims = match v.get("dimensions").and_then(Value::as_i64) {
        None | Some(0) => None,
        Some(d) => Some(spec.cut_check(d, &model).map_err(|m| (400, m))?),
    };
    let truncate = v.get("truncate").and_then(Value::as_bool).unwrap_or(true);
    let tokens = tokens_of(sh, spec, inputs, &spec.prompt, true, truncate)
        .map_err(|(c, m)| (c, if m.contains("maximum context length") { "the input length exceeds the context length".into() } else { m }))?;
    let used: usize = tokens.iter().map(Vec::len).sum();
    let found = if tokens.is_empty() { Vec::new() } else { vectors(sh, tx, spec, tokens)? };
    let list: Vec<String> = found
        .into_iter()
        .map(|mut e| {
            // (Ollama normalises every vector of this route, then cuts it and normalises again)
            normalize(&mut e);
            if let Some(d) = dims.filter(|&d| d < e.len()) {
                e.truncate(d);
                normalize(&mut e);
            }
            json_floats(&e)
        })
        .collect();
    Ok(format!(
        "{{\"model\":{},\"embeddings\":[{}],\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{used}}}",
        jstr(&model),
        list.join(","),
        began.elapsed().as_nanos()
    ))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::embed::Pooling;
    use crate::sched::tests::{hidden_of, FAKE_WIDTH};
    use crate::server::tests::{at, call, f64_of, serve_fake_in, Fake};

    /// The made-up model served as an embedding model of `pooling` (its width `FAKE_WIDTH`), its vectors normalised where `normalize`, reading both ways
    /// where `both_ways`, an input at most `most` tokens.
    fn serve_embedding(pooling: Pooling, normalize: bool, both_ways: bool, matryoshka: Option<Vec<usize>>, most: usize) -> std::net::SocketAddr {
        serve_embedding_in(pooling, normalize, both_ways, matryoshka, most, crate::runtime::context::Context::new(), Fake::new(64, 32))
    }

    /// `serve_embedding` as the model of `rt`, on the made-up model `fake`.
    fn serve_embedding_in(
        pooling: Pooling,
        normalize: bool,
        both_ways: bool,
        matryoshka: Option<Vec<usize>>,
        most: usize,
        rt: std::sync::Arc<crate::runtime::context::Context>,
        fake: Fake,
    ) -> std::net::SocketAddr {
        let dir = std::env::temp_dir().join(format!("glyd-embed-serve-{}-{}", std::process::id(), rand_tag()));
        let _ = std::fs::create_dir_all(dir.join("1_Pooling"));
        let modules = if normalize {
            r#"[{"path":"","type":"sentence_transformers.models.Transformer"},{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"},{"path":"2_Normalize","type":"sentence_transformers.models.Normalize"}]"#
        } else {
            r#"[{"path":"","type":"sentence_transformers.models.Transformer"},{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"}]"#
        };
        let mat = matryoshka.map_or(String::new(), |m| format!(",\"matryoshka_dimensions\":{m:?}"));
        std::fs::write(dir.join("config.json"), format!("{{\"hidden_size\":{FAKE_WIDTH},\"is_causal\":{}{mat}}}", !both_ways)).unwrap();
        std::fs::write(dir.join("modules.json"), modules).unwrap();
        std::fs::write(dir.join("1_Pooling/config.json"), format!("{{\"embedding_dimension\":{FAKE_WIDTH},\"pooling_mode\":\"{}\"}}", pooling.name())).unwrap();
        // (two named prompts and no default, as Nemotron 3.5 Embed's files say them)
        std::fs::write(dir.join("config_sentence_transformers.json"), r#"{"prompts":{"query":" w7","document":" w9"},"default_prompt_name":null}"#).unwrap();
        let spec = Spec::read(&dir).unwrap().unwrap();
        spec.set_most(most);
        let _ = rt.embedding.set(spec);
        serve_fake_in(fake, None, 2, false, None, &[], rt)
    }

    /// One request of eight inputs, each pass 0.1 s, against a step watchdog of 0.3 s: each input is a round of its own (the longest 0.1 s and some), so the
    /// request, 0.8 s in all, is answered and the watchdog does not fire. (Timed as one round, as before, the request fired it: one large request could end a
    /// healthy server.)
    #[test]
    fn a_request_of_many_inputs_is_many_rounds_and_never_fires_the_watchdog() {
        let rt = crate::runtime::context::Context::new();
        rt.watch.set_bound(std::time::Duration::from_millis(300));
        let mut fake = Fake::new(64, 32);
        fake.decode_delay = std::time::Duration::from_millis(100);
        let addr = serve_embedding_in(Pooling::Mean, true, false, None, 32, rt.clone(), fake);
        let t = std::time::Instant::now();
        let (st, b) = call(addr, "/v1/embeddings", r#"{"model":"fake","input":[" w1"," w2"," w3"," w4"," w5"," w6"," w7"," w8"]}"#);
        assert_eq!(st, 200, "{b}");
        assert!(t.elapsed() >= std::time::Duration::from_millis(800), "{:?}", t.elapsed());
        assert!(!rt.watch.fired(), "a request a healthy server takes fired the watchdog");
        assert!(rt.watch.longest() < std::time::Duration::from_millis(300), "the longest round: {:?}", rt.watch.longest());
    }

    /// The inputs of one request, and their tokens together, are bounded (`--max-client-batch-size`, `--max-client-batch-tokens`): past either, 413 in words;
    /// within both, answered.
    #[test]
    fn the_inputs_of_a_request_are_bounded() {
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { max_inputs: 3, max_input_tokens: 10, ..Default::default() }).unwrap();
        let addr = serve_embedding_in(Pooling::Mean, true, false, None, 32, rt, Fake::new(64, 32));
        let (st, b) = call(addr, "/v1/embeddings", r#"{"model":"fake","input":[" w1"," w2"," w3"," w4"]}"#);
        assert!(st == 413 && b.contains("4 inputs in one request, where the server takes 3 (--max-client-batch-size)"), "{st} {b}");
        let (st, b) = call(addr, "/v1/embeddings", r#"{"model":"fake","input":[" w1 w2 w3 w4"," w1 w2 w3 w4"," w1 w2 w3 w4"]}"#);
        assert!(st == 413 && b.contains("12 tokens of inputs in one request, where the server takes 10 (--max-client-batch-tokens)"), "{st} {b}");
        let (st, b) = call(addr, "/v1/embeddings", r#"{"model":"fake","input":[" w1 w2"," w3"," w4 w5"]}"#);
        assert_eq!(st, 200, "{b}");
        let (st, b) = call(addr, "/api/embed", r#"{"model":"fake","input":[" w1"," w2"," w3"," w4"]}"#);
        assert!(st == 413 && b.contains("--max-client-batch-size"), "Ollama's route too: {st} {b}");
    }

    fn rand_tag() -> usize {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    pub(in crate::server) fn floats(v: &Value) -> Vec<f32> {
        v.as_array().unwrap().iter().map(|x| f64_of(x) as f32).collect()
    }

    /// The made-up server's tokens of `text`: its tokenizer's (`serve_fake_as`: words " w1" ... at ids 1 on, read by whitespace, so that a text's words
    /// are its unknown token 0 each).
    fn toks(text: &str) -> Vec<u32> {
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        crate::tok::tests::toy(&words.iter().map(String::as_str).collect::<Vec<_>>()).encode(text).unwrap()
    }

    fn expected(spec_pool: Pooling, tokens: &[u32], both_ways: bool, norm: bool) -> Vec<f32> {
        let mut v = crate::embed::pool(spec_pool, &hidden_of(tokens, both_ways), FAKE_WIDTH);
        if norm {
            normalize(&mut v);
        }
        v
    }

    /// OpenAI's wire form on the made-up model: a string, a list of strings, token ids and lists of them; the vectors in order with their indices, the
    /// tokens counted in usage; base64 the same f32 values; each vector the pooling of the model's hidden states as the release says (mean, normalised).
    #[test]
    fn openai_embeddings_on_the_made_up_model() {
        let addr = serve_embedding(Pooling::Mean, true, false, None, 32);
        let (st, b) = call(addr, "/v1/embeddings", r#"{"model":"fake","input":["w3 w5 w7"," w2"]}"#);
        assert_eq!(st, 200, "{b}");
        let v = json::parse(&b).unwrap();
        assert_eq!((at(&v, &["object"]).as_str(), at(&v, &["model"]).as_str()), (Some("list"), Some("fake")));
        assert_eq!((f64_of(at(&v, &["usage", "prompt_tokens"])), f64_of(at(&v, &["usage", "total_tokens"]))), (4.0, 4.0));
        let first = floats(at(&v, &["data", "0", "embedding"]));
        assert_eq!((at(&v, &["data", "0", "object"]).as_str(), f64_of(at(&v, &["data", "1", "index"]))), (Some("embedding"), 1.0));
        assert_eq!(first, expected(Pooling::Mean, &toks("w3 w5 w7"), false, true));
        assert_eq!(floats(at(&v, &["data", "1", "embedding"])), expected(Pooling::Mean, &toks(" w2"), false, true));
        assert!((first.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
        let (_, one) = call(addr, "/v1/embeddings", r#"{"input":"w3 w5 w7"}"#);
        assert_eq!(floats(at(&json::parse(&one).unwrap(), &["data", "0", "embedding"])), first);
        // (token ids, one input and several: each the pooling of those tokens' rows)
        let (_, by_ids) = call(addr, "/v1/embeddings", r#"{"input":[3,5,7]}"#);
        let three = floats(at(&json::parse(&by_ids).unwrap(), &["data", "0", "embedding"]));
        assert_eq!(three, expected(Pooling::Mean, &[3, 5, 7], false, true));
        assert_ne!(three, first);
        let (_, lists) = call(addr, "/v1/embeddings", r#"{"input":[[2],[3,5,7]]}"#);
        let lists = json::parse(&lists).unwrap();
        assert_eq!(floats(at(&lists, &["data", "1", "embedding"])), three);
        assert_eq!(f64_of(at(&lists, &["usage", "prompt_tokens"])), 4.0);
        // (base64: the little-endian bytes of the same f32s)
        let (st, b) = call(addr, "/v1/embeddings", r#"{"input":[3,5,7],"encoding_format":"base64"}"#);
        assert_eq!(st, 200);
        assert_eq!(at(&json::parse(&b).unwrap(), &["data", "0", "embedding"]).as_str(), Some(base64(&three).as_str()));
    }

    /// `input_type` names one of the release's prompts, put before each text (`query`, `document`, and NVIDIA's `passage` for `document`): the vector is the
    /// one of the text with that prompt typed before it; with none, the text alone (the release names no default). A name the release does not give, or
    /// one that is not a string, is refused in vLLM's words; token ids take no prompt.
    #[test]
    fn input_type_puts_the_named_prompt_before_each_text() {
        let addr = serve_embedding(Pooling::Mean, true, false, None, 32);
        let vector = |body: &str| {
            let (st, b) = call(addr, "/v1/embeddings", body);
            assert_eq!(st, 200, "{body}: {b}");
            let v = json::parse(&b).unwrap();
            (floats(at(&v, &["data", "0", "embedding"])), f64_of(at(&v, &["usage", "prompt_tokens"])))
        };
        assert_eq!(vector(r#"{"input":" w3 w5","input_type":"query"}"#), (expected(Pooling::Mean, &toks(" w7 w3 w5"), false, true), 3.0));
        assert_eq!(vector(r#"{"input":[" w3 w5"],"input_type":"query"}"#), vector(r#"{"input":" w7 w3 w5"}"#));
        assert_eq!(vector(r#"{"input":" w3","input_type":"document"}"#).0, expected(Pooling::Mean, &toks(" w9 w3"), false, true));
        assert_eq!(vector(r#"{"input":" w3","input_type":"passage"}"#), vector(r#"{"input":" w3","input_type":"document"}"#));
        assert_eq!(vector(r#"{"input":" w3","input_type":null}"#), (expected(Pooling::Mean, &toks(" w3"), false, true), 1.0));
        assert_eq!(vector(r#"{"input":[3,5],"input_type":"query"}"#).0, expected(Pooling::Mean, &[3, 5], false, true));
        for (body, said) in [
            (r#"{"input":"w3","input_type":"search"}"#, "Unsupported input_type \"search\". Supported values: document, query"),
            (r#"{"input":"w3","input_type":1}"#, "input_type must be a string"),
        ] {
            let (st, b) = call(addr, "/v1/embeddings", body);
            let m = at(&json::parse(&b).unwrap(), &["error", "message"]).as_str().unwrap_or("").to_string();
            assert!(st == 400 && m.contains(said), "{body}: {st} {b}");
        }
    }

    /// What OpenAI's route refuses, in words: a malformed input, an unknown encoding, a cut the release does not allow, an input past what the model takes;
    /// a cut it allows is the first dimensions normalised again.
    #[test]
    fn openai_embeddings_refusals_and_a_cut() {
        let addr = serve_embedding(Pooling::Mean, true, false, None, 3);
        for (body, said) in [
            (r#"{"input":[]}"#, "cannot be an empty list"),
            (r#"{"input":[1,"a"]}"#, "must be a string"),
            (r#"{"input":{"a":1}}"#, "must be a string"),
            (r#"{"model":"fake"}"#, "'input' is required"),
            (r#"{"input":"w1","encoding_format":"bytes"}"#, "'float' or 'base64'"),
            (r#"{"input":"w1","dimensions":2}"#, "does not support Matryoshka"),
            (r#"{"input":"w1 w2 w3 w4"}"#, "maximum context length is 3 tokens"),
            (r#"{"input":[[999999]]}"#, "outside the model's vocabulary"),
        ] {
            let (st, b) = call(addr, "/v1/embeddings", body);
            let m = at(&json::parse(&b).unwrap(), &["error", "message"]).as_str().unwrap_or("").to_string();
            assert!(st == 400 && m.contains(said), "{body}: {st} {b}");
        }
        let cut = serve_embedding(Pooling::Mean, true, false, Some(vec![4, 2]), 32);
        let (st, b) = call(cut, "/v1/embeddings", r#"{"input":[3,5],"dimensions":2}"#);
        assert_eq!(st, 200, "{b}");
        let mut want = expected(Pooling::Mean, &[3, 5], false, true);
        want.truncate(2);
        normalize(&mut want);
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["data", "0", "embedding"])), want);
        assert!(call(cut, "/v1/embeddings", r#"{"input":"w3","dimensions":3}"#).1.contains("Matryoshka dimensions [4, 2], got 3"));
    }

    /// The release's pooling and direction reach the vectors: the last token's row, a model's whose rows read both ways (the made-up model adds the input's
    /// length to each value then), with no normalisation.
    #[test]
    fn the_pooling_and_the_direction_are_the_releases() {
        let addr = serve_embedding(Pooling::LastToken, false, true, None, 32);
        let (st, b) = call(addr, "/v1/embeddings", r#"{"input":[4,9]}"#);
        assert_eq!(st, 200, "{b}");
        let got = floats(at(&json::parse(&b).unwrap(), &["data", "0", "embedding"]));
        assert_eq!(got, expected(Pooling::LastToken, &[4, 9], true, false));
        assert_ne!(got, expected(Pooling::LastToken, &[4, 9], false, false));
    }

    /// Ollama's two routes on the made-up model: `/api/embed` (a string or a list, every vector normalised, the count of tokens, an input past what the model
    /// takes cut to it unless `truncate` is false) and `/api/embeddings` (`prompt`, the model's own vector); an empty input gives no vector.
    #[test]
    fn ollama_embed_and_embeddings_on_the_made_up_model() {
        let addr = serve_embedding(Pooling::Mean, false, false, None, 3);
        let (st, b) = call(addr, "/api/embed", r#"{"model":"fake","input":["w3 w5","w2"]}"#);
        assert_eq!(st, 200, "{b}");
        let v = json::parse(&b).unwrap();
        assert_eq!((at(&v, &["model"]).as_str(), f64_of(at(&v, &["prompt_eval_count"]))), (Some("fake"), 3.0));
        assert!(f64_of(at(&v, &["total_duration"])) > 0.0 && f64_of(at(&v, &["load_duration"])) == 0.0);
        assert_eq!(floats(at(&v, &["embeddings", "0"])), expected(Pooling::Mean, &toks("w3 w5"), false, true));
        let (_, one) = call(addr, "/api/embed", r#"{"input":"w2"}"#);
        assert_eq!(floats(at(&json::parse(&one).unwrap(), &["embeddings", "0"])), expected(Pooling::Mean, &toks("w2"), false, true));
        // (past three tokens: cut to them, or refused where truncate is false)
        let (_, cut) = call(addr, "/api/embed", r#"{"input":"w3 w5 w7 w9"}"#);
        assert_eq!(floats(at(&json::parse(&cut).unwrap(), &["embeddings", "0"])), expected(Pooling::Mean, &toks("w3 w5 w7"), false, true));
        let (st, b) = call(addr, "/api/embed", r#"{"input":"w3 w5 w7 w9","truncate":false}"#);
        assert!(st == 400 && b.contains("the input length exceeds the context length"), "{st} {b}");
        assert_eq!(call(addr, "/api/embed", r#"{"input":""}"#).1.split("\"embeddings\":").nth(1).map(|r| r.starts_with("[]")), Some(true));
        assert!(call(addr, "/api/embed", r#"{"input":3}"#).1.contains("invalid input type"));
        // (the older route: the model's own vector, not normalised here)
        let (st, b) = call(addr, "/api/embeddings", r#"{"model":"fake","prompt":"w3 w5"}"#);
        assert_eq!(st, 200, "{b}");
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["embedding"])), expected(Pooling::Mean, &toks("w3 w5"), false, false));
        assert_eq!(call(addr, "/api/embeddings", r#"{"prompt":""}"#).1, "{\"embedding\":[]}");
    }

    /// A model that writes text is asked for vectors, and an embedding model for text: each refused in words, in the API's own form.
    #[test]
    fn each_kind_of_model_refuses_the_others_requests_in_words() {
        let chat = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], crate::runtime::context::Context::new());
        let (st, b) = call(chat, "/v1/embeddings", r#"{"input":"w1"}"#);
        assert!(st == 400 && b.contains("is a model that writes text, not an embedding model"), "{st} {b}");
        let (st, b) = call(chat, "/api/embed", r#"{"input":"w1"}"#);
        assert!(st == 400 && b.starts_with("{\"error\":") && b.contains("not an embedding model"), "{st} {b}");
        let embedding = serve_embedding(Pooling::Mean, true, false, None, 32);
        for (path, body) in [
            ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"w1"}]}"#),
            ("/v1/completions", r#"{"prompt":"w1"}"#),
            ("/v1/messages", r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"w1"}]}"#),
            ("/v1/responses", r#"{"input":"w1"}"#),
            ("/api/chat", r#"{"messages":[{"role":"user","content":"w1"}]}"#),
            ("/api/generate", r#"{"prompt":"w1"}"#),
        ] {
            let (st, b) = call(embedding, path, body);
            assert!(st == 400 && b.contains("is an embedding model: it gives vectors and writes no text"), "{path}: {st} {b}");
        }
        // (and SageMaker's route: a body with `input` is an embedding's)
        let (st, b) = call(embedding, "/invocations", r#"{"input":"w3 w5 w7"}"#);
        assert_eq!(st, 200, "{b}");
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["data", "0", "embedding"])), expected(Pooling::Mean, &toks("w3 w5 w7"), false, true));
    }
}
