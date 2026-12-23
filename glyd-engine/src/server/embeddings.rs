//! The embedding routes (#175): OpenAI's `POST /v1/embeddings` (`input` a string, a list of strings, a list of token ids or a list of such lists;
//! `encoding_format` float or base64; `dimensions` where the release says its vector may be cut; vLLM's `add_special_tokens`; `input_type`, the name of
//! one of the release's prompts put before each text, as vLLM's and Cohere's embedding requests name it), Cohere's `POST /v2/embed` as vLLM serves it
//! (`texts`, `images`, or `inputs` of text and image parts, `input_type`, `embedding_types` float, base64, binary and ubinary, `output_dimension`, `truncate` and `max_tokens`), Ollama's `POST /api/embed`
//! (`input` a string or a list; `truncate`, `dimensions`; every vector normalised, as Ollama's are) and its older `POST /api/embeddings` (`prompt`: one
//! vector, the model's own). The inputs are tokenized here (the tokenizer's special tokens added, as sentence-transformers' tokenizer call adds them, the
//! release's default prompt before the text), run on the engine's thread (`Job::Embed`: each input's final hidden states, `sched::ModelStep::hidden`) and
//! pooled here as the release says (src/embed.rs). Images, where the model has a vision tower (`vision::PREP`): `/v2/embed`'s `images` and image parts, and
//! vLLM's chat form of `/v1/embeddings` and `/pooling` (`messages`, one conversation, one vector), each rendered by the release's chat template and read as a
//! chat's images are (`media::image`). A model that writes text is refused in words: its hidden states are not made into vectors for it.

use super::*;
use crate::embed::{base64, json_floats, normalize, push_floats, Spec, FLOAT_BYTES};
use crate::vision::Image;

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
                // (cut where it asks: then only as much of a long text is tokenized as is kept, `Tok::encode_kept`)
                Input::Text(text) if truncate => sh.tok.encode_kept(&format!("{prompt}{text}"), special, most, false).map_err(|e| (400, e.msg))?.0,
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
    let none = vec![0; inputs.len()];
    vectors_after(sh, tx, spec, inputs, Vec::new(), &none)
}

/// How many of each text input's first tokens the pooling leaves out (`Spec::prompt_skip`: its prompt's, where the release's pooling does not read a
/// prompt), `texts` saying which inputs are texts with `prompt` before them (token ids have none); the prompt's tokens alone as the inputs' are made.
fn skips_of(sh: &Shared, spec: &Spec, texts: &[bool], prompt: &str, special: bool) -> std::result::Result<Vec<usize>, (u16, String)> {
    let skip = match spec.include_prompt || prompt.is_empty() {
        true => 0,
        false => {
            // (the prompt's tokens as the input's are made; the last a special token the tokenizer added after it where the plain tokens end otherwise)
            let made = sh.tok.encode_with(prompt, special).map_err(|e| (400, e.msg))?;
            let plain = sh.tok.encode_with(prompt, false).map_err(|e| (400, e.msg))?;
            let trailing = special && made.len() > plain.len() && made.last() != plain.last();
            spec.prompt_skip(prompt, made.len(), trailing)
        }
    };
    Ok(texts.iter().map(|&t| if t { skip } else { 0 }).collect())
}

/// `vectors` with each input's first `skips` tokens left out of the pooling (`Spec::pool_after`); an input of no token past them is 400. `images`: each
/// input's, in the order of their places in it (none where no input has any).
fn vectors_after(
    sh: &Shared,
    tx: &Sender<Job>,
    spec: &Spec,
    inputs: Vec<Vec<u32>>,
    images: Vec<Vec<Arc<Image>>>,
    skips: &[usize],
) -> std::result::Result<Vec<Vec<f32>>, (u16, String)> {
    for (t, &k) in inputs.iter().zip(skips) {
        if k > 0 && k >= t.len() && !matches!(spec.pooling, crate::embed::Pooling::Cls | crate::embed::Pooling::LastToken) {
            return Err((
                400,
                format!("an input of {} tokens, all of them its prompt's, which the model's pooling leaves out: give text after the prompt", t.len()),
            ));
        }
    }
    held_to(sh.rt.admission(), &inputs)?;
    let (out, back) = std::sync::mpsc::channel();
    // (each input pooled on the engine's thread as soon as its pass gives its rows (`sched::Embed::pool`): the request holds its vectors while its other
    // inputs run, not every token's row, #1443. The model's own spec is read from its context, not copied with its Dense modules for each request;
    // another (a test's) is copied. A pooling that fails is the server's own fault, 500)
    let rt = sh.rt.clone();
    let own = (!rt.embedding.get().is_some_and(|s| std::ptr::eq(s, spec))).then(|| spec.clone());
    let skips = skips.to_vec();
    let pool: crate::sched::Pool = Box::new(move |i, rows| {
        let spec = own.as_ref().or(rt.embedding.get()).ok_or_else(|| crate::ffi::Error(format!("{POOL_FAILED}the model's pooling is not set")))?;
        spec.pool_after(&rows, skips.get(i).copied().unwrap_or(0)).map_err(|e| crate::ffi::Error(format!("{POOL_FAILED}{}", e.msg)))
    });
    tx.send(Job::Embed(crate::sched::Embed { inputs, images, both_ways: spec.both_ways, out, pool: Some(pool) }))
        .map_err(|_| (503, "the engine is not running".to_string()))?;
    match back.recv() {
        Ok(Ok(vectors)) => Ok(vectors),
        Ok(Err(e)) if e.msg.starts_with(POOL_FAILED) => Err((500, e.msg[POOL_FAILED.len()..].to_string())),
        Ok(Err(e)) => Err((failure_status(&e), e.msg)),
        Err(_) => Err((500, "the engine dropped the request".to_string())),
    }
}

/// What begins the error of a pooling that failed on the engine's thread, so that it is answered as the server's fault and not the request's.
const POOL_FAILED: &str = "pooling: ";

/// The operator's bounds of one request's inputs (`ops::Admission::max_inputs`, `max_input_tokens`): 413 in words past either. Each input is its own pass
/// (and its own round of the step watchdog), bounded by the context; these bound how long one request holds the engine.
pub(super) fn held_to(a: &crate::ops::Admission, inputs: &[Vec<u32>]) -> std::result::Result<(), (u16, String)> {
    held_count(a, inputs.len())?;
    held_tokens(a, inputs.iter().map(Vec::len).sum())
}

/// `held_to`'s bound of the inputs' count, checked alone before a route tokenizes them.
pub(super) fn held_count(a: &crate::ops::Admission, inputs: usize) -> std::result::Result<(), (u16, String)> {
    if inputs > a.max_inputs {
        return Err((
            413,
            format!("{inputs} inputs in one request, where the server takes {} (--max-client-batch-size): send them in several requests", a.max_inputs),
        ));
    }
    Ok(())
}

/// `held_to`'s bound of the inputs' tokens together.
pub(super) fn held_tokens(a: &crate::ops::Admission, tokens: usize) -> std::result::Result<(), (u16, String)> {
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

/// An answer's own fields beside its vectors or scores (its id, the model's name, usage, the head's headers), at most.
pub(super) const ENVELOPE: usize = 4096;

/// What one item of a list of answers takes beside its value (`{"object":"embedding","index":2047,"embedding":...}`, a score's fields), at most.
pub(super) const ITEM: usize = 128;

/// The pieces an answer is written in: a client that reads nothing holds the answer's thread at the pipe's depth of them (`conn::PIPE_DEPTH`).
const CHUNK: usize = 16 << 10;

/// The most bytes a vector of `width` numbers takes as JSON numbers (`float`) or as base64 of its f32s in quotes.
pub(super) fn vector_bytes(width: usize, b64: bool) -> usize {
    if b64 {
        (width * 4).div_ceil(3) * 4 + 2
    } else {
        width * FLOAT_BYTES + 2
    }
}

/// What an answer of an embedding, rerank, score or classify route holds, counted in its address's share of request bodies (the share
/// `--max-body-bytes-per-address` bounds, `conns::Conns::hold`) from before it runs until it is written or its client is gone (`send_counted`).
pub(super) struct Counted {
    held: super::conns::Held,
}

impl Counted {
    /// The bytes counted now.
    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.held.bytes()
    }
}

/// An answer that may come to `answer` bytes at most, with `beside` more held while it is made (the vectors as f32s), counted before anything runs:
/// past the operator's bound of one answer (`--max-client-answer-bytes`), 413; past what its address's share has room for, 429. The count holds the
/// pipe's pieces too (what a client that reads nothing leaves written and not taken).
pub(super) fn count_answer(sh: &Shared, req: &Req, answer: usize, beside: usize) -> std::result::Result<Counted, (u16, String)> {
    count_answer_in(&super::conns::process(), req.caller(), sh.rt.admission().max_answer_bytes, answer, beside)
}

/// `count_answer` in the share of `caller` (None: an address unknown, held to no share) that `conns` keeps, against `budget`.
pub(super) fn count_answer_in(
    conns: &std::sync::Arc<super::conns::Conns>,
    caller: Option<std::net::IpAddr>,
    budget: usize,
    answer: usize,
    beside: usize,
) -> std::result::Result<Counted, (u16, String)> {
    let answer = answer.saturating_add(ENVELOPE);
    if answer > budget {
        return Err((
            413,
            format!(
                "the answer could come to {answer} bytes, more than the {budget} one answer may (--max-client-answer-bytes): ask for fewer inputs, encodings \
                 or dimensions"
            ),
        ));
    }
    let n = answer.saturating_add(beside).saturating_add(answer.min(crate::conn::PIPE_DEPTH * CHUNK));
    let held = conns.hold(caller, n).ok_or_else(|| {
        (429, "this address's requests hold their share of bodies and answers (--max-body-bytes-per-address): wait for one to end, or ask for less".to_string())
    })?;
    Ok(Counted { held })
}

/// `body` written as the whole answer: its count brought down to what it holds (the answer as made, and the pipe's pieces), and written a piece at a
/// time, so that a client that reads nothing holds the answer's thread and the counted bytes until the front end's write time ends (`WRITE_TIMEOUT`), and
/// one that reads slowly holds them no longer than that from the first piece. The count is given back when the last piece is taken or the client is gone.
pub(super) fn send_counted(s: &mut dyn Conn, code: u16, ctype: &str, extra: &str, body: String, mut c: Counted) {
    let head = response_head(code, ctype, extra, body.len());
    c.held.shrink(head.len() + body.capacity() + body.len().min(crate::conn::PIPE_DEPTH * CHUNK));
    #[cfg(test)]
    tests::SENT.lock().unwrap_or_else(|e| e.into_inner()).push((head.len() + body.len(), c.held.bytes()));
    let began = std::time::Instant::now();
    if s.write_all(head.as_bytes()).is_err() {
        return;
    }
    for piece in body.as_bytes().chunks(CHUNK) {
        if began.elapsed() > WRITE_TIMEOUT || s.write_all(piece).is_err() {
            return;
        }
    }
    drop(c);
}

/// `count_answer`'s refusal, or the answer, written in vLLM's error form or as `send_counted` writes it.
fn send_answer(s: &mut dyn Conn, cors: &str, answer: std::result::Result<(String, Counted), (u16, String)>) {
    match answer {
        Ok((body, c)) => send_counted(s, 200, "application/json", cors, body, c),
        Err((code, msg)) => respond_with(s, code, "application/json", &retry_headers(cors, code, &msg), error_body(&msg, code).as_bytes()),
    }
}

/// OpenAI's `POST /v1/embeddings`.
pub(super) fn openai(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    send_answer(s, req.cors.as_str(), openai_answer(sh, tx, req));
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

fn openai_answer(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<(String, Counted), (u16, String)> {
    let spec = embedding_spec(sh)?;
    let body = json_body(req)?;
    let v = super::read_json(req, body).filter(|v| matches!(v, Value::Object(_)));
    let v = v.ok_or((400, "the body is not a JSON object".to_string()))?;
    let (inputs, images) = given_inputs(sh, &v)?;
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
    let texts: Vec<bool> = inputs.iter().map(|i| matches!(i, Input::Text(_))).collect();
    let skips = skips_of(sh, spec, &texts, prompt, special)?;
    let tokens = tokens_of(sh, spec, inputs, prompt, special, false)?;
    let used: usize = tokens.iter().map(Vec::len).sum();
    let width = dims.unwrap_or_else(|| spec.dims());
    let each = ITEM + vector_bytes(width, b64);
    let c = count_answer(sh, req, tokens.len().saturating_mul(each), tokens.len().saturating_mul(spec.dims() * 4))?;
    let found = vectors_after(sh, tx, spec, tokens, images, &skips)?;
    let mut out = String::with_capacity(found.len() * each + ENVELOPE);
    out.push_str("{\"object\":\"list\",\"data\":[");
    for (i, e) in found.into_iter().enumerate() {
        let e = dims.map_or(e.clone(), |d| spec.cut(e, d));
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"object\":\"embedding\",\"index\":{i},\"embedding\":"));
        if b64 {
            out.push_str(&jstr(&base64(&e)));
        } else {
            push_floats(&mut out, &e);
        }
        out.push('}');
    }
    out.push_str(&format!("],\"model\":{},\"usage\":{{\"prompt_tokens\":{used},\"total_tokens\":{used}}}}}", jstr(&sh.name)));
    Ok((out, c))
}

/// vLLM's `POST /pooling` (#1089): an embedding model's pooled vectors under vLLM's pooling answer (`{"id": "pool-...", "object": "list", "data":
/// [{"index", "object": "pooling", "data": [...]}], "usage"}`). The request is the embeddings route's (`input`, `dimensions`, `input_type`,
/// `add_special_tokens`, or its chat form's `messages`); `task` is `embed` or not given. vLLM's other tasks (a vector a token, a class a token, a
/// plugin's) are refused in words: Glyd pools an input to one vector.
pub(super) fn pooling(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    send_answer(s, req.cors.as_str(), pooling_answer(sh, tx, req));
}

/// An embeddings request's body, its inputs' tokens and what they came to, and the vectors: what `/v1/embeddings`, `/pooling` and `/encode` share.
/// `width`: the vector's length where the request cuts it (`dimensions`).
struct Pooled {
    vectors: Vec<Vec<f32>>,
    used: usize,
    counts: Vec<usize>,
    counted: Counted,
}

fn pooled_of(
    sh: &Shared,
    tx: &Sender<Job>,
    req: &Req,
    spec: &Spec,
    v: &Value,
    (inputs, images): Given,
    each: &dyn Fn(usize) -> usize,
) -> std::result::Result<Pooled, (u16, String)> {
    let dims = match v.get("dimensions") {
        None | Some(Value::Null) => None,
        Some(d) => Some(spec.cut_check(d.as_i64().ok_or((400, "dimensions must be an integer".to_string()))?, &sh.name).map_err(|m| (400, m))?),
    };
    let special = v.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(true);
    let named = match v.get("input_type") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) => Some(n.as_str()),
        Some(_) => return Err((400, "input_type must be a string: the name of one of the model's prompts".to_string())),
    };
    let prompt = spec.prompt_named(named).map_err(|m| (400, m))?;
    let texts: Vec<bool> = inputs.iter().map(|i| matches!(i, Input::Text(_))).collect();
    let skips = skips_of(sh, spec, &texts, prompt, special)?;
    let tokens = tokens_of(sh, spec, inputs, prompt, special, false)?;
    let counts: Vec<usize> = tokens.iter().map(Vec::len).collect();
    let width = dims.unwrap_or_else(|| spec.dims());
    let counted = count_answer(sh, req, tokens.len().saturating_mul(each(width)), tokens.len().saturating_mul(spec.dims() * 4))?;
    let found = vectors_after(sh, tx, spec, tokens, images, &skips)?;
    let vectors = found.into_iter().map(|e| dims.map_or(e.clone(), |d| spec.cut(e, d))).collect();
    Ok(Pooled { vectors, used: counts.iter().sum(), counts, counted })
}

fn object_body(req: &Req) -> std::result::Result<Value, (u16, String)> {
    let body = json_body(req)?;
    super::read_json(req, body).filter(|v| matches!(v, Value::Object(_))).ok_or((400, "the body is not a JSON object".to_string()))
}

fn pooling_answer(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<(String, Counted), (u16, String)> {
    let spec = embedding_spec(sh)?;
    let v = object_body(req)?;
    match v.get("task") {
        None | Some(Value::Null) => {}
        Some(Value::String(t)) if t == "embed" => {}
        Some(t) => {
            return Err((
                400,
                format!(
                    "task {}: this model's pooling is one vector an input (task \"embed\"); vectors or classes a token and plugins are not served",
                    json::to_compact(t)
                ),
            ))
        }
    }
    let given = given_inputs(sh, &v)?;
    let p = pooled_of(sh, tx, req, spec, &v, given, &|width| ITEM + vector_bytes(width, false))?;
    // (the room the answer was counted at: each vector at the width the request asked for)
    let width = p.vectors.first().map_or(0, Vec::len);
    let mut out = String::with_capacity(p.vectors.len() * (ITEM + vector_bytes(width, false)) + ENVELOPE);
    out.push_str(&format!("{{\"id\":{},\"object\":\"list\",\"created\":{},\"model\":{},\"data\":[", jstr(&next_pool_id()), super::now(), jstr(&sh.name)));
    for (i, e) in p.vectors.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"index\":{i},\"object\":\"pooling\",\"data\":"));
        push_floats(&mut out, e);
        out.push('}');
    }
    out.push_str(&format!("],\"usage\":{{\"prompt_tokens\":{0},\"total_tokens\":{0},\"completion_tokens\":0}}}}", p.used));
    Ok((out, p.counted))
}

fn next_pool_id() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!("pool-{:x}{:08x}", super::now(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

/// SGLang's `POST /encode` (#1089), its own form of an embedding request: `text` (a string or a list of strings) or `input_ids` (a list of token
/// ids or a list of lists). Answered as SGLang answers: `{"embedding": [...], "meta_info": {"id", "prompt_tokens"}}` for one input, a list of
/// those for several. Its images, video, audio and embedding overrides are refused in words.
pub(super) fn encode(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    send_answer(s, req.cors.as_str(), encode_answer(sh, tx, req));
}

fn encode_answer(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<(String, Counted), (u16, String)> {
    let spec = embedding_spec(sh)?;
    let v = object_body(req)?;
    for k in ["image_data", "video_data", "audio_data", "input_embeds", "embed_overrides", "embed_override_token_id"] {
        if v.get(k).is_some_and(|x| !matches!(x, Value::Null)) {
            return Err((400, format!("{k} is not served: an embedding of text, as \"text\" or \"input_ids\"")));
        }
    }
    let (text, ids) = (v.get("text").filter(|x| !matches!(x, Value::Null)), v.get("input_ids").filter(|x| !matches!(x, Value::Null)));
    let (given, several) = match (text, ids) {
        (Some(t), None) => (t, matches!(t, Value::Array(_))),
        (None, Some(i)) => (i, i.as_array().is_some_and(|a| a.iter().all(|x| matches!(x, Value::Array(_))) && !a.is_empty())),
        _ => {
            return Err((400, "either \"text\" or \"input_ids\": a string or a list of strings, or a list of token ids or a list of lists of them".to_string()))
        }
    };
    let inputs = openai_inputs(Some(given)).map_err(|m| (400, m.replace("'input'", if text.is_some() { "'text'" } else { "'input_ids'" })))?;
    if text.is_some() && inputs.iter().any(|i| !matches!(i, Input::Text(_))) {
        return Err((400, "'text' must be a string or a list of strings".to_string()));
    }
    let p = pooled_of(sh, tx, req, spec, &v, (inputs, Vec::new()), &|width| ITEM + vector_bytes(width, false))?;
    let id = next_embed_id();
    let one = |i: usize, e: &[f32]| {
        let mut o = String::with_capacity(vector_bytes(e.len(), false) + ITEM);
        o.push_str("{\"embedding\":");
        push_floats(&mut o, e);
        let rid = if several { format!("{id}_{i}") } else { id.clone() };
        o.push_str(&format!(",\"meta_info\":{{\"id\":{},\"prompt_tokens\":{}}}}}", jstr(&rid), p.counts[i]));
        o
    };
    let each: Vec<String> = p.vectors.iter().enumerate().map(|(i, e)| one(i, e)).collect();
    let out = if several { format!("[{}]", each.join(",")) } else { each.into_iter().next().unwrap_or_default() };
    Ok((out, p.counted))
}

/// Cohere's `POST /v2/embed` as vLLM serves it (#1089).
pub(super) fn cohere(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    send_answer(s, req.cors.as_str(), cohere_answer(sh, tx, req));
}

/// The most content parts one input of `/v2/embed`'s `inputs`, or one message of the chat form, may have, and the most messages (a bound on a loop over
/// what a client sends; Cohere's inputs have a text and an image or two).
pub(super) const MOST_PARTS: usize = 64;

/// The forms of a vector Cohere's `embedding_types` asks for, as vLLM gives them: `float`, `base64` (little-endian f32 bytes), `binary` and `ubinary` (one
/// bit a dimension, 1 where it is not negative, eight to a byte from the highest bit; `binary` each byte less 128).
const TYPES: [&str; 4] = ["float", "base64", "binary", "ubinary"];

/// A vector's dimensions as bits, eight to a byte from the highest: 1 where the value is not negative. `signed`: each byte less 128 (Cohere's `binary`).
pub(crate) fn packed_bits(v: &[f32], signed: bool) -> String {
    let bytes: Vec<String> = v
        .chunks(8)
        .map(|c| {
            let b = c.iter().enumerate().fold(0u32, |b, (i, &x)| b | ((x >= 0.0) as u32) << (7 - i));
            if signed {
                (b as i32 - 128).to_string()
            } else {
                b.to_string()
            }
        })
        .collect();
    format!("[{}]", bytes.join(","))
}

/// Why an image is refused where the model has no vision tower this engine runs (or `--exact-replies` leaves it off).
const TEXT_ALONE: &str = "this embedding model reads text alone here";

/// The parts of `x`'s `content` (`at`: how the request names `x`), text and images (Cohere's and OpenAI's `{"type": "text", "text": ...}` and
/// `{"type": "image_url", "image_url": {"url": ...}}`), as a chat template reads them: an image's part `{"type": "image"}`, its URL pushed to `urls`, or
/// refused where the model reads none (`sees` false).
fn content_of(x: &Value, at: &str, sees: bool, urls: &mut Vec<String>) -> std::result::Result<Value, String> {
    let parts = x.get("content").and_then(Value::as_array).filter(|a| !a.is_empty());
    let parts = parts.ok_or_else(|| format!("{at}: \"content\" must be a non-empty list of parts"))?;
    if parts.len() > MOST_PARTS {
        return Err(format!("{at}: {} parts, where the server takes {MOST_PARTS} an input", parts.len()));
    }
    let mut out = Vec::with_capacity(parts.len());
    for (j, p) in parts.iter().enumerate() {
        match (p.get("type").and_then(Value::as_str), p.get("text")) {
            (Some("text"), Some(Value::String(t))) => out.push(json::parse(&format!("{{\"type\":\"text\",\"text\":{}}}", jstr(t))).map_err(|e| e.to_string())?),
            (Some("text"), _) => return Err(format!("{at}.content[{j}]: a text part needs \"text\", a string")),
            (Some("image_url"), _) if !sees => return Err(format!("{at}.content[{j}]: an image: {TEXT_ALONE}")),
            (Some("image_url"), _) => {
                let url = p.get("image_url").and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str))).filter(|u| !u.is_empty());
                urls.push(url.ok_or_else(|| format!("{at}.content[{j}]: an image part needs \"image_url\", {{\"url\": ...}}"))?.to_string());
                out.push(json::parse("{\"type\":\"image\"}").map_err(|e| e.to_string())?);
            }
            _ => return Err(format!("{at}.content[{j}]: \"type\" must be \"text\" or \"image_url\"")),
        }
    }
    Ok(Value::Array(out))
}

/// One input made ready: its tokens, and the images in them in the order of their places.
type Seen = (Vec<u32>, Vec<Arc<Image>>);
/// A request's inputs, and each one's images (none where no input has any).
type Given = (Vec<Input>, Vec<Vec<Arc<Image>>>);

/// The inputs of an embeddings request: OpenAI's `input`, or vLLM's chat form (`messages`: one conversation of text and image parts, one input), whose
/// tokens are its chat template's.
fn given_inputs(sh: &Shared, v: &Value) -> std::result::Result<Given, (u16, String)> {
    let has = |k: &str| v.get(k).is_some_and(|x| !matches!(x, Value::Null));
    if !has("messages") {
        return Ok((openai_inputs(v.get("input")).map_err(|m| (400, m))?, Vec::new()));
    }
    if has("input") || has("input_type") {
        return Err((400, "messages: a conversation is the input whole, with no 'input' beside it; a prompt ('input_type') is its system message".to_string()));
    }
    let list = v.get("messages").and_then(Value::as_array).filter(|a| !a.is_empty() && a.len() <= MOST_PARTS);
    let list = list.ok_or((400, format!("messages must be a list of 1 to {MOST_PARTS} messages")))?;
    let (sees, mut urls, mut out) = (crate::vision::PREP.get().is_some(), Vec::new(), Vec::with_capacity(list.len()));
    for (i, m) in list.iter().enumerate() {
        let at = format!("messages[{i}]");
        let role = m.get("role").and_then(Value::as_str).ok_or((400, format!("{at}: \"role\" must be a string")))?;
        let content = match m.get("content") {
            Some(t @ Value::String(_)) => t.clone(),
            _ => content_of(m, &at, sees, &mut urls).map_err(|e| (400, e))?,
        };
        out.push(format!("{{\"role\":{},\"content\":{}}}", jstr(role), json::to_compact(&content)));
    }
    let (tokens, images) = seen_of(sh, chat_tokens(sh, &out)?, &urls)?;
    if tokens.len() > sh.rt.embedding.get().map_or(usize::MAX, Spec::most) && !images.is_empty() {
        return Err((400, images_too_long(tokens.len(), sh.rt.embedding.get().map_or(0, Spec::most))));
    }
    Ok((vec![Input::Ids(tokens)], vec![images]))
}

/// Why an input that holds images is refused past what the model takes, `most` tokens: an image is not cut.
fn images_too_long(tokens: usize, most: usize) -> String {
    format!("an input of {tokens} tokens with images, where it may have {most}: a text is cut, an image is not; send smaller or fewer images")
}

/// The input `ids` with the images `urls` name read as a chat's are (`media::image`: fetched as the operator lets them be, within the memory for decoding
/// media, as many an input as `--limit-mm-per-prompt`), each one's place made as long as its tokens.
fn seen_of(sh: &Shared, ids: Vec<u32>, urls: &[String]) -> std::result::Result<Seen, (u16, String)> {
    if urls.is_empty() {
        return Ok((ids, Vec::new()));
    }
    let Some(prep) = crate::vision::PREP.get() else { return Err((400, format!("an image: {TEXT_ALONE}"))) };
    let made = || -> Result<Seen> {
        let media = crate::vision::media();
        crate::vision::within(urls.len(), &media)?;
        let images = urls.iter().map(|u| media::image(prep, u, urls.len(), &media)).collect::<Result<Vec<_>>>()?;
        routed(sh, &images, None)?;
        let made = crate::vision::expand_media(&ids, prep.image_token, None, &images, &[])?;
        prep.pages_marked(&made.0)?;
        Ok(made)
    };
    made().map_err(|e| (prompt_status(&e), e.msg))
}

/// Whether `t`, a token `image` an image's place, may be cut to `keep` tokens (its last where `start`, else its first) with every image whole: the tokens
/// between the first image's first and the last one's last, and the mark on either side where one is, are kept.
fn cut_keeps_images(t: &[u32], image: u32, keep: usize, start: bool) -> bool {
    let (Some(first), Some(last)) = (t.iter().position(|&x| x == image), t.iter().rposition(|&x| x == image)) else { return true };
    match start {
        true => t.len().saturating_sub(keep) <= first.saturating_sub(1),
        false => keep >= (last + 2).min(t.len()),
    }
}

/// The messages of one input of `/v2/embed`: `user` (a chat's user content) after a system message of `prompt` where one is named, as vLLM lays Cohere's
/// inputs.
fn cohere_messages(prompt: Option<&str>, user: &Value) -> Vec<String> {
    let mut m = Vec::with_capacity(2);
    if let Some(p) = prompt {
        m.push(format!("{{\"role\":\"system\",\"content\":[{{\"type\":\"text\",\"text\":{}}}]}}", jstr(p)));
    }
    m.push(format!("{{\"role\":\"user\",\"content\":{}}}", json::to_compact(user)));
    m
}

/// The tokens of one input given as a chat's messages, `m` (each its JSON), rendered by
/// the model's chat template, as vLLM renders them; then the tokenizer's special tokens where the template wrote none of its own
/// (`template_specials`): a release's tokenizer adds them to every text its own recipe embeds (EmbeddingGemma 2's `<bos>` and `<eos>`, which its
/// template, a system message's text and the user's parts typed one after another, leaves out). vLLM adds none here.
fn chat_tokens(sh: &Shared, m: &[String]) -> std::result::Result<Vec<u32>, (u16, String)> {
    let chat = sh.chat.as_ref().ok_or((400, format!("{} has no chat template to render an input's parts by: send texts", sh.name)))?;
    let m = json::parse(&format!("[{}]", m.join(","))).map_err(|e| (500, e.to_string()))?;
    let text = chat.render_json(&m, &crate::chat::Options::new(false)).map_err(|e| (400, e.msg))?;
    let plain = sh.tok.encode_with(&text, false).map_err(|e| (400, e.msg))?;
    let with = sh.tok.encode_with(&text, true).map_err(|e| (400, e.msg))?;
    Ok(template_specials(plain, with))
}

/// A rendered template's tokens (`plain`, none added) with the tokens the tokenizer adds around a text (`with`, the same text with them): `with` where it
/// is `plain` between tokens added before and after it and the template did not write those before it itself (a template that begins with the
/// beginning-of-text token, as a chat model's does); `plain` otherwise, the template's text as it is.
pub(super) fn template_specials(plain: Vec<u32>, with: Vec<u32>) -> Vec<u32> {
    let Some(at) = (0..=with.len().saturating_sub(plain.len())).find(|&k| with[k..].starts_with(&plain)) else { return plain };
    let before = &with[..at];
    if with.len() == plain.len() || plain.starts_with(before) && !before.is_empty() {
        return plain;
    }
    with
}

fn cohere_answer(sh: &Shared, tx: &Sender<Job>, req: &Req) -> std::result::Result<(String, Counted), (u16, String)> {
    let spec = embedding_spec(sh)?;
    let body = json_body(req)?;
    let v = super::read_json(req, body).filter(|v| matches!(v, Value::Object(_)));
    let v = v.ok_or((400, "the body is not a JSON object".to_string()))?;
    let given: Vec<&str> = ["texts", "images", "inputs"].into_iter().filter(|k| v.get(k).is_some_and(|x| !matches!(x, Value::Null))).collect();
    let list = match given[..] {
        [k] => v.get(k).and_then(Value::as_array).filter(|a| !a.is_empty()).map(|a| (k, a)),
        _ => None,
    };
    let (kind, list) = list.ok_or((400, "Exactly one of texts, images, or inputs must be provided, and it must be a non-empty list".to_string()))?;
    let sees = crate::vision::PREP.get().is_some();
    if kind == "images" && !sees {
        return Err((400, format!("images: {TEXT_ALONE}")));
    }
    // (the bound on inputs before any is read: the same as the tokens' bound below, --max-client-batch-size)
    let a = sh.rt.admission();
    if list.len() > a.max_inputs {
        return Err((
            413,
            format!("{} inputs in one request, where the server takes {} (--max-client-batch-size): send them in several requests", list.len(), a.max_inputs),
        ));
    }
    let named = match v.get("input_type") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) => Some(n.as_str()),
        Some(_) => return Err((400, "input_type must be a string: the name of one of the model's prompts".to_string())),
    };
    let prompt = spec.prompt_named(named).map_err(|m| (400, m))?;
    // (a text's prompt typed before it and the tokenizer's special tokens added, as `/v1/embeddings` and the release's sentence-transformers recipe make
    // it: the prompts are config_sentence_transformers.json's, which that recipe types before the text; an input's parts through the chat template, the
    // named prompt a system message, as vLLM renders them)
    let named_prompt = named.map(|_| prompt).filter(|p| !p.is_empty());
    let truncate = match v.get("truncate") {
        None | Some(Value::Null) => "END",
        Some(Value::String(t)) if matches!(t.as_str(), "NONE" | "START" | "END") => t.as_str(),
        Some(t) => return Err((400, format!("truncate {}: \"NONE\", \"START\" or \"END\"", json::to_compact(t)))),
    };
    let max_tokens = match v.get("max_tokens") {
        None | Some(Value::Null) => None,
        Some(m) => Some(m.as_u64().filter(|&m| m > 0).ok_or((400, "max_tokens must be a positive integer".to_string()))? as usize),
    };
    let dims = match v.get("output_dimension") {
        None | Some(Value::Null) => None,
        Some(d) => Some(spec.cut_check(d.as_i64().ok_or((400, "output_dimension must be an integer".to_string()))?, &sh.name).map_err(|m| (400, m))?),
    };
    let types: Vec<&str> = match v.get("embedding_types") {
        None | Some(Value::Null) => vec!["float"],
        Some(Value::Array(t)) if t.is_empty() => vec!["float"],
        Some(Value::Array(t)) if t.len() <= TYPES.len() => {
            let mut out = Vec::with_capacity(t.len());
            for x in t {
                let n = x
                    .as_str()
                    .and_then(|n| TYPES.iter().find(|&&k| k == n))
                    .ok_or_else(|| (400, format!("embedding_types: {} is none of \"float\", \"base64\", \"binary\" and \"ubinary\"", json::to_compact(x))))?;
                if !out.contains(n) {
                    out.push(*n);
                }
            }
            out
        }
        Some(_) => return Err((400, "embedding_types must be a list of at most four of \"float\", \"base64\", \"binary\" and \"ubinary\"".to_string())),
    };
    let width = dims.unwrap_or_else(|| spec.dims());
    if types.iter().any(|t| t.ends_with("binary")) && width % 8 != 0 {
        return Err((400, format!("Embedding dimension must be a multiple of 8 for binary embedding types, but got {width}.")));
    }
    let mut tokens: Vec<Vec<u32>> = Vec::with_capacity(list.len());
    let (mut texts, mut images) = (Vec::new(), Vec::new());
    // (a prompt the release's pooling leaves out: its tokens before a text's typed after it; one a template renders is not found among the input's)
    let skip = skips_of(sh, spec, &[true], prompt, true)?[0];
    let rendered = || {
        (
            400,
            "this model's pooling leaves a prompt's tokens out (include_prompt false), which a chat template's rendering does not mark: send texts".to_string(),
        )
    };
    let mut skips = Vec::with_capacity(list.len());
    for (i, x) in list.iter().enumerate() {
        skips.push(match (kind, named_prompt, &sh.chat) {
            (_, Some(_), _) if !spec.include_prompt && kind != "texts" => return Err(rendered()),
            ("texts", _, _) => skip,
            _ => 0,
        });
        let t = match kind {
            "texts" => {
                let text = x.as_str().ok_or((400, format!("texts[{i}] must be a string")))?;
                texts.push(jstr(text));
                // (cut where it asks: then only as much of a long text is tokenized as is kept, `Tok::encode_kept`)
                match truncate {
                    "NONE" => sh.tok.encode_with(&format!("{prompt}{text}"), true).map_err(|e| (400, e.msg))?,
                    side => {
                        let keep = max_tokens.unwrap_or(spec.most()).min(spec.most());
                        sh.tok.encode_kept(&format!("{prompt}{text}"), true, keep, side == "START").map_err(|e| (400, e.msg))?.0
                    }
                }
            }
            _ => {
                let mut urls = Vec::new();
                let user = match kind {
                    // (an image alone: an input of the one part, as vLLM makes it)
                    "images" => {
                        urls.push(
                            x.as_str().filter(|u| !u.is_empty()).ok_or((400, format!("images[{i}] must be a string: a data: or http(s) URL")))?.to_string(),
                        );
                        json::parse("[{\"type\":\"image\"}]").map_err(|e| (500, e.to_string()))?
                    }
                    _ => content_of(x, &format!("inputs[{i}]"), sees, &mut urls).map_err(|m| (400, m))?,
                };
                let (t, seen) = seen_of(sh, chat_tokens(sh, &cohere_messages(named_prompt, &user))?, &urls)?;
                images.push(seen);
                t
            }
        };
        tokens.push(t);
        // (the bound on a request's tokens, before its next input's images are read)
        if images.last().is_some_and(|s| !s.is_empty()) {
            held_tokens(a, tokens.iter().map(Vec::len).sum())?;
        }
    }
    let image = crate::vision::PREP.get().map(|p| p.image_token);
    let most = spec.most();
    for (i, (t, skip)) in tokens.iter_mut().zip(skips.iter_mut()).enumerate() {
        if t.is_empty() {
            return Err((400, "an input of no tokens".to_string()));
        }
        // (the first tokens dropped by START are the prompt's first)
        if truncate == "START" {
            let keep = max_tokens.unwrap_or(most).min(most);
            *skip = skip.saturating_sub(t.len().saturating_sub(keep));
        }
        let n = t.len();
        match (truncate, max_tokens) {
            ("NONE", m) if n > m.unwrap_or(most).min(most) => {
                return Err((
                    400,
                    match m {
                        Some(m) if n > m => format!(
                            "Input of {n} tokens exceeds max_tokens={m} with truncate=NONE. Set truncate to END or START to allow truncation."
                        ),
                        _ => format!("This model's maximum context length is {most} tokens. However, you requested {n} tokens in the input for embedding generation. Please reduce the length of the input."),
                    },
                ))
            }
            ("NONE", _) => {}
            (side, m) => {
                let keep = m.unwrap_or(most).min(most);
                if n > keep {
                    if let (Some(image), Some([_, ..])) = (image, images.get(i).map(Vec::as_slice)) {
                        if !cut_keeps_images(t, image, keep, side == "START") {
                            return Err((400, images_too_long(n, keep)));
                        }
                    }
                    match side {
                        "START" => drop(t.drain(..n - keep)),
                        _ => t.truncate(keep),
                    }
                }
            }
        }
    }
    // (the tokens that are an image's rows, of the inputs with images; the others the text's and the marks')
    let of_images: usize = match image {
        Some(x) => tokens.iter().zip(&images).filter(|(_, s)| !s.is_empty()).map(|(t, _)| t.iter().filter(|&&y| y == x).count()).sum(),
        None => 0,
    };
    let used: usize = tokens.iter().map(Vec::len).sum::<usize>() - of_images;
    // (each type's form of every vector, at its longest, and the texts as they are echoed; the vectors as f32s beside them while it is made)
    let each = cohere_each(width, &types);
    let echoed: usize = texts.iter().map(|t| t.len() + 1).sum();
    let c = count_answer(sh, req, tokens.len().saturating_mul(each).saturating_add(echoed), tokens.len().saturating_mul(spec.dims() * 4))?;
    let found: Vec<Vec<f32>> = vectors_after(sh, tx, spec, tokens, images, &skips)?.into_iter().map(|e| dims.map_or(e.clone(), |d| spec.cut(e, d))).collect();
    let mut out = String::with_capacity(found.len() * each + echoed + ENVELOPE);
    out.push_str(&format!("{{\"id\":{},\"embeddings\":{{", jstr(&next_embed_id())));
    for (k, t) in types.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        out.push_str(&format!("{}:[", jstr(t)));
        for (i, e) in found.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            match *t {
                "float" => push_floats(&mut out, e),
                "base64" => out.push_str(&jstr(&base64(e))),
                "binary" => out.push_str(&packed_bits(e, true)),
                _ => out.push_str(&packed_bits(e, false)),
            }
        }
        out.push(']');
    }
    out.push('}');
    if kind == "texts" {
        out.push_str(&format!(",\"texts\":[{}]", texts.join(",")));
    }
    out.push_str(&format!(
        ",\"meta\":{{\"api_version\":{{\"version\":\"2\"}},\"billed_units\":{{\"input_tokens\":{used},\"image_tokens\":{of_images}}}}},\"response_type\":\"embeddings_by_type\"}}"
    ));
    Ok((out, c))
}

/// The most bytes one input's vectors take in a `/v2/embed` answer of `types`, each `width` numbers wide, with their commas.
pub(super) fn cohere_each(width: usize, types: &[&str]) -> usize {
    types
        .iter()
        .map(|t| match *t {
            "float" => vector_bytes(width, false),
            "base64" => vector_bytes(width, true),
            // (`-128,` a byte at most; `255,`)
            "binary" => width / 8 * 5 + 2,
            _ => width / 8 * 4 + 2,
        } + 1)
        .sum()
}

/// The ids of `/v2/embed`'s answers: `embd-N`, N counting them.
fn next_embed_id() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!("embd-{}", N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1)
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
        Ok((body, Some(c))) => send_counted(s, 200, "application/json; charset=utf-8", cors, body, c),
        Ok((body, None)) => respond_with(s, 200, "application/json; charset=utf-8", cors, body.as_bytes()),
        Err((code, msg)) => ollama_fail(s, cors, code, &msg),
    }
}

/// The answer, and its count where it holds vectors (an empty input's answer holds none).
fn ollama_answer(sh: &Shared, tx: &Sender<Job>, req: &Req, legacy: bool) -> std::result::Result<(String, Option<Counted>), (u16, String)> {
    let began = std::time::Instant::now();
    let spec = embedding_spec(sh)?;
    let body = body_of(req)?;
    let blank = body.iter().all(u8::is_ascii_whitespace);
    let v = match super::read_json(req, body) {
        Some(v @ Value::Object(_)) => v,
        _ if blank => return Err((400, "missing request body".into())),
        _ => return Err((400, "invalid JSON".into())),
    };
    let model = v.get("model").and_then(Value::as_str).filter(|m| !m.is_empty()).unwrap_or(&sh.name).to_string();
    if legacy {
        // (an empty prompt loads the model, as Ollama's: no vector)
        let text = v.get("prompt").and_then(Value::as_str).unwrap_or("");
        if text.is_empty() {
            return Ok(("{\"embedding\":[]}".to_string(), None));
        }
        let skips = skips_of(sh, spec, &[true], &spec.prompt, true)?;
        let tokens = tokens_of(sh, spec, vec![Input::Text(text.to_string())], &spec.prompt, true, true)?;
        let c = count_answer(sh, req, vector_bytes(spec.dims(), false), spec.dims() * 4)?;
        let e = vectors_after(sh, tx, spec, tokens, Vec::new(), &skips)?.pop().unwrap_or_default();
        return Ok((format!("{{\"embedding\":{}}}", json_floats(&e)), Some(c)));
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
    let skips = skips_of(sh, spec, &vec![true; inputs.len()], &spec.prompt, true)?;
    let tokens = tokens_of(sh, spec, inputs, &spec.prompt, true, truncate)
        .map_err(|(c, m)| (c, if m.contains("maximum context length") { "the input length exceeds the context length".into() } else { m }))?;
    let used: usize = tokens.iter().map(Vec::len).sum();
    let each = vector_bytes(dims.unwrap_or_else(|| spec.dims()), false) + 1;
    let model = jstr(&model);
    let c = count_answer(sh, req, tokens.len().saturating_mul(each).saturating_add(model.len()), tokens.len().saturating_mul(spec.dims() * 4))?;
    let found = if tokens.is_empty() { Vec::new() } else { vectors_after(sh, tx, spec, tokens, Vec::new(), &skips)? };
    let mut out = String::with_capacity(found.len() * each + model.len() + ENVELOPE);
    out.push_str(&format!("{{\"model\":{model},\"embeddings\":["));
    for (i, mut e) in found.into_iter().enumerate() {
        // (Ollama normalises every vector of this route, then cuts it and normalises again)
        normalize(&mut e);
        if let Some(d) = dims.filter(|&d| d < e.len()) {
            e.truncate(d);
            normalize(&mut e);
        }
        if i > 0 {
            out.push(',');
        }
        push_floats(&mut out, &e);
    }
    out.push_str(&format!("],\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{used}}}", began.elapsed().as_nanos()));
    Ok((out, Some(c)))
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
        serve_embedding_chat(pooling, normalize, both_ways, matryoshka, most, rt, fake, None)
    }

    /// `serve_embedding_in` with the chat template `template`.
    #[allow(clippy::too_many_arguments)]
    fn serve_embedding_chat(
        pooling: Pooling,
        normalize: bool,
        both_ways: bool,
        matryoshka: Option<Vec<usize>>,
        most: usize,
        rt: std::sync::Arc<crate::runtime::context::Context>,
        fake: Fake,
        template: Option<&str>,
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
        serve_fake_in(fake, template, 2, false, None, &[], rt)
    }

    /// A release whose pooling leaves the prompt out (`include_prompt` false): its default prompt's tokens, less a special token a tokenizer adds after a
    /// text (sentence-transformers' count; the made-up tokenizer adds none, so both of the prompt's tokens are left out), are not pooled on
    /// `/v1/embeddings`, Ollama's routes and `/v2/embed`'s texts, and a named prompt the same way; token ids have no prompt.
    #[test]
    fn a_prompt_left_out_of_the_pooling_is_not_pooled() {
        let dir = std::env::temp_dir().join(format!("glyd-embed-noprompt-{}-{}", std::process::id(), rand_tag()));
        let _ = std::fs::create_dir_all(dir.join("1_Pooling"));
        std::fs::write(dir.join("config.json"), format!("{{\"hidden_size\":{FAKE_WIDTH}}}")).unwrap();
        std::fs::write(
            dir.join("modules.json"),
            r#"[{"path":"","type":"sentence_transformers.models.Transformer"},{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"}]"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("1_Pooling/config.json"),
            format!("{{\"embedding_dimension\":{FAKE_WIDTH},\"pooling_mode\":\"mean\",\"include_prompt\":false}}"),
        )
        .unwrap();
        std::fs::write(dir.join("config_sentence_transformers.json"), r#"{"prompts":{"query":" w7 w8","document":" w9 w10"},"default_prompt_name":"query"}"#)
            .unwrap();
        let spec = Spec::read(&dir).unwrap().unwrap();
        spec.set_most(32);
        let rt = crate::runtime::context::Context::new();
        let _ = rt.embedding.set(spec);
        let addr = serve_embedding_in(Pooling::Mean, false, false, None, 32, rt, Fake::new(64, 32));
        let after = |text: &str, skip: usize| crate::embed::pool_from(Pooling::Mean, &hidden_of(&toks(text), false), FAKE_WIDTH, skip);
        let first = |b: &str, path: &[&str]| floats(at(&json::parse(b).unwrap(), path));
        let (st, b) = call(addr, "/v1/embeddings", r#"{"input":[" w3 w5"]}"#);
        assert_eq!(st, 200, "{b}");
        assert_eq!(first(&b, &["data", "0", "embedding"]), after(" w7 w8 w3 w5", 2));
        let (_, b) = call(addr, "/v1/embeddings", r#"{"input":[" w3 w5"],"input_type":"document"}"#);
        assert_eq!(first(&b, &["data", "0", "embedding"]), after(" w9 w10 w3 w5", 2));
        let (_, b) = call(addr, "/v1/embeddings", &format!("{{\"input\":[{:?}]}}", toks(" w3 w5")));
        assert_eq!(first(&b, &["data", "0", "embedding"]), after(" w3 w5", 0), "token ids: no prompt");
        let (_, b) = call(addr, "/v2/embed", r#"{"texts":[" w3 w5"]}"#);
        assert_eq!(first(&b, &["embeddings", "float", "0"]), after(" w7 w8 w3 w5", 2));
        let (_, b) = call(addr, "/api/embeddings", r#"{"prompt":" w3 w5"}"#);
        let mut want = after(" w7 w8 w3 w5", 2);
        assert_eq!(first(&b, &["embedding"]), want);
        let (_, b) = call(addr, "/api/embed", r#"{"input":" w3 w5"}"#);
        normalize(&mut want);
        assert_eq!(first(&b, &["embeddings", "0"]), want);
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

    /// #1089: vLLM's `/pooling` and SGLang's `/encode` give the vectors `/v1/embeddings` gives, each under its own server's answer: `/pooling`'s
    /// list of `{"index", "object": "pooling", "data"}` with an id and a usage; `/encode`'s `{"embedding", "meta_info"}` for one input and a list of
    /// those for several, from `text` or `input_ids`. What each has beside is refused in words.
    #[test]
    fn pooling_and_encode_give_the_embeddings_vectors() {
        let addr = serve_embedding(Pooling::Mean, true, false, None, 32);
        let want = |t: &[u32]| expected(Pooling::Mean, t, false, true);
        let (st, b) = call(addr, "/pooling", r#"{"model":"fake","input":["w3 w5 w7"," w2"],"task":"embed"}"#);
        assert_eq!(st, 200, "{b}");
        let v = json::parse(&b).unwrap();
        assert!(at(&v, &["id"]).as_str().is_some_and(|i| i.starts_with("pool-")) && f64_of(at(&v, &["created"])) > 0.0, "{b}");
        assert_eq!(
            (at(&v, &["object"]).as_str(), at(&v, &["data", "1", "object"]).as_str(), f64_of(at(&v, &["data", "1", "index"]))),
            (Some("list"), Some("pooling"), 1.0)
        );
        assert_eq!(floats(at(&v, &["data", "0", "data"])), want(&toks("w3 w5 w7")));
        assert_eq!(floats(at(&v, &["data", "1", "data"])), want(&toks(" w2")));
        assert_eq!(f64_of(at(&v, &["usage", "prompt_tokens"])), 4.0);
        let (_, b) = call(addr, "/pooling", r#"{"input":[3,5,7]}"#);
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["data", "0", "data"])), want(&[3, 5, 7]));
        for (body, words) in [
            (r#"{"input":"w3","task":"token_embed"}"#, "one vector an input"),
            (r#"{"messages":[{"role":"user","content":"w3"}]}"#, "has no chat template"),
            (r#"{}"#, "'input' is required"),
        ] {
            let (st, b) = call(addr, "/pooling", body);
            assert!(st == 400 && b.contains(words), "{body}: {st} {b}");
        }
        // SGLang's form: one input is an object, several a list of them
        let (st, b) = call(addr, "/encode", r#"{"text":"w3 w5 w7"}"#);
        assert_eq!(st, 200, "{b}");
        let v = json::parse(&b).unwrap();
        assert_eq!(floats(at(&v, &["embedding"])), want(&toks("w3 w5 w7")));
        assert!(at(&v, &["meta_info", "id"]).as_str().is_some() && f64_of(at(&v, &["meta_info", "prompt_tokens"])) == 3.0, "{b}");
        let (_, b) = call(addr, "/encode", r#"{"text":["w3 w5 w7"," w2"]}"#);
        let v = json::parse(&b).unwrap();
        assert_eq!((floats(at(&v, &["1", "embedding"])), f64_of(at(&v, &["1", "meta_info", "prompt_tokens"]))), (want(&toks(" w2")), 1.0));
        assert!(at(&v, &["0", "meta_info", "id"]).as_str().is_some_and(|i| i.ends_with("_0")));
        let (_, b) = call(addr, "/encode", r#"{"input_ids":[3,5,7]}"#);
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["embedding"])), want(&[3, 5, 7]));
        let (_, b) = call(addr, "/encode", r#"{"input_ids":[[2],[3,5,7]]}"#);
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["1", "embedding"])), want(&[3, 5, 7]));
        for (body, words) in [
            (r#"{}"#, "a list of token ids or a list of lists of them"),
            (r#"{"text":"w3","input_ids":[3]}"#, "a list of token ids or a list of lists of them"),
            (r#"{"text":"w3","image_data":"x"}"#, "image_data is not served"),
            (r#"{"text":[3,5]}"#, "'text' must be a string or a list of strings"),
        ] {
            let (st, b) = call(addr, "/encode", body);
            assert!(st == 400 && b.contains(words), "{body}: {st} {b}");
        }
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

    /// (each answer `send_counted` wrote: its bytes with its head, and the bytes counted for it as it was written)
    pub(in crate::server) static SENT: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

    /// Waits up to 20 s for `what`.
    pub(in crate::server) fn wait_for(what: impl Fn() -> bool, why: &str) {
        let t = std::time::Instant::now();
        while !what() {
            assert!(t.elapsed() < std::time::Duration::from_secs(20), "{why}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// An answer written to a client that reads nothing: what the process holds of it (the answer as made, and the pieces left in the pipe to the client)
    /// is never more than its count in the address's share, the writer waits at the pipe's depth, and the count is given back when the client is gone.
    #[test]
    fn a_client_that_reads_nothing_holds_no_more_than_the_counted_bytes() {
        let conns = super::super::conns::Conns::new(super::super::conns::Limits { open: 64, per_address: 0, body_per_address: 64 << 20 });
        let ip: std::net::IpAddr = "203.0.113.9".parse().unwrap();
        let body = "x".repeat(8 << 20);
        let (cap, len) = (body.capacity(), body.len());
        let c = count_answer_in(&conns, Some(ip), 32 << 20, len, 0).unwrap();
        assert!(conns.bodies_of(ip) >= len);
        let (mut p, rx, _gone) = crate::conn::Piped::new();
        let w = std::thread::spawn(move || send_counted(&mut p, 200, "application/json", "", body, c));
        wait_for(|| rx.len() == crate::conn::PIPE_DEPTH, "the pipe fills and the writer waits");
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!w.is_finished(), "a client that reads nothing holds the writer");
        // (held: the answer as made, the head and the pieces in the pipe, and the piece the writer has copied and waits to put in)
        let head = response_head(200, "application/json", "", len).len();
        let held = cap + head + (rx.len() - 1) * CHUNK + CHUNK;
        assert!(conns.bodies_of(ip) >= held, "counted {} for {held} held", conns.bodies_of(ip));
        assert!(conns.bodies_of(ip) <= held + CHUNK, "counted {} for {held} held", conns.bodies_of(ip));
        drop(rx);
        w.join().unwrap();
        assert_eq!(conns.bodies_of(ip), 0, "given back when the client is gone");
    }

    /// The reviewer's second case, as counted: one address's 48 requests of 2,048 short texts in all four forms at width 1,024 hold no more than its share
    /// of bodies (256 MiB): each is counted before it runs, at most five at once, the rest 429; and one past the operator's bound of an answer is 413.
    #[test]
    fn one_addresss_answers_hold_no_more_than_its_share() {
        let share = 256 << 20;
        let conns = super::super::conns::Conns::new(super::super::conns::Limits { open: 64, per_address: 0, body_per_address: share });
        let ip: std::net::IpAddr = "203.0.113.10".parse().unwrap();
        let answer = 2048 * cohere_each(1024, &["float", "base64", "binary", "ubinary"]) + 2048 * 4;
        // (a real answer of these, at its longest, is within the count: 2,048 vectors of 1,024 numbers of FLOAT_BYTES)
        assert!(answer > 2048 * 1024 * FLOAT_BYTES);
        let mut held = Vec::new();
        let mut refused = 0;
        for _ in 0..48 {
            match count_answer_in(&conns, Some(ip), crate::ops::MAX_ANSWER_BYTES, answer, 2048 * 1024 * 4) {
                Ok(c) => held.push(c),
                Err((code, m)) => {
                    assert!(code == 429 && m.contains("--max-body-bytes-per-address"), "{code} {m}");
                    refused += 1;
                }
            }
        }
        assert!(!held.is_empty() && held.len() <= 5 && refused == 48 - held.len(), "{} held", held.len());
        assert!(conns.bodies_of(ip) <= share && held.iter().map(Counted::bytes).sum::<usize>() == conns.bodies_of(ip));
        drop(held);
        assert_eq!(conns.bodies_of(ip), 0);
        let (code, m) = count_answer_in(&conns, Some(ip), 1 << 20, answer, 0).err().unwrap();
        assert!(code == 413 && m.contains("--max-client-answer-bytes"), "{code} {m}");
    }

    /// The bits of Cohere's binary forms: 1 where a value is not negative, eight to a byte from the highest; `binary` each byte less 128.
    #[test]
    fn binary_forms_pack_a_vector_s_signs() {
        let v = [1.0f32, -1.0, 0.0, -0.5, 2.0, 2.0, -3.0, 0.1, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0];
        // (1010 1101 = 173, 0000 0001 = 1)
        assert_eq!(packed_bits(&v, false), "[173,1]");
        assert_eq!(packed_bits(&v, true), "[45,-127]");
    }

    /// Cohere's `/v2/embed` on the made-up model: `texts` (echoed), each vector the pooling of the text's tokens; `input_type` the named prompt typed
    /// before the text where the model has no template; base64 the same f32s; the tokens counted in `meta`; `truncate` END, START and NONE with
    /// `max_tokens`; and what it refuses, in words.
    #[test]
    fn cohere_v2_embed_on_the_made_up_model() {
        let addr = serve_embedding(Pooling::Mean, true, false, None, 3);
        let (st, b) = call(addr, "/v2/embed", r#"{"model":"fake","texts":["w3 w5"," w2"],"embedding_types":["float","base64"]}"#);
        assert_eq!(st, 200, "{b}");
        let v = json::parse(&b).unwrap();
        let first = floats(at(&v, &["embeddings", "float", "0"]));
        assert_eq!(first, expected(Pooling::Mean, &toks("w3 w5"), false, true));
        assert_eq!(floats(at(&v, &["embeddings", "float", "1"])), expected(Pooling::Mean, &toks(" w2"), false, true));
        assert_eq!(at(&v, &["embeddings", "base64", "0"]).as_str(), Some(base64(&first).as_str()));
        assert_eq!((at(&v, &["texts", "1"]).as_str(), at(&v, &["response_type"]).as_str()), (Some(" w2"), Some("embeddings_by_type")));
        assert_eq!(at(&v, &["meta", "api_version", "version"]).as_str(), Some("2"));
        assert_eq!((f64_of(at(&v, &["meta", "billed_units", "input_tokens"])), f64_of(at(&v, &["meta", "billed_units", "image_tokens"]))), (3.0, 0.0));
        assert!(at(&v, &["id"]).as_str().is_some_and(|i| i.starts_with("embd-")));
        // (no embedding_types: float alone)
        let (_, b) = call(addr, "/v2/embed", r#"{"texts":[" w3"],"input_type":"query"}"#);
        let v = json::parse(&b).unwrap();
        assert_eq!(floats(at(&v, &["embeddings", "float", "0"])), expected(Pooling::Mean, &toks(" w7 w3"), false, true));
        assert!(at(&v, &["embeddings"]).get("base64").is_none(), "{b}");
        // (truncate: END keeps the first tokens, START the last, NONE refuses; max_tokens keeps fewer)
        let one = |body: &str| floats(at(&json::parse(&call(addr, "/v2/embed", body).1).unwrap(), &["embeddings", "float", "0"]));
        assert_eq!(one(r#"{"texts":[" w1 w2 w3 w4"]}"#), expected(Pooling::Mean, &toks(" w1 w2 w3"), false, true));
        assert_eq!(one(r#"{"texts":[" w1 w2 w3 w4"],"truncate":"START"}"#), expected(Pooling::Mean, &toks(" w2 w3 w4"), false, true));
        assert_eq!(one(r#"{"texts":[" w1 w2 w3 w4"],"max_tokens":2}"#), expected(Pooling::Mean, &toks(" w1 w2"), false, true));
        assert_eq!(one(r#"{"texts":[" w1 w2"],"truncate":"NONE","max_tokens":2}"#), expected(Pooling::Mean, &toks(" w1 w2"), false, true));
        for (body, code, said) in [
            (r#"{"texts":[" w1 w2 w3 w4"],"truncate":"NONE"}"#, 400, "maximum context length is 3 tokens"),
            (r#"{"texts":[" w1 w2 w3"],"truncate":"NONE","max_tokens":2}"#, 400, "exceeds max_tokens=2 with truncate=NONE"),
            (r#"{"texts":["w1"],"truncate":"MIDDLE"}"#, 400, "\"NONE\", \"START\" or \"END\""),
            (r#"{"texts":["w1"],"max_tokens":0}"#, 400, "max_tokens must be a positive integer"),
            (r#"{"texts":[]}"#, 400, "Exactly one of texts, images, or inputs"),
            (r#"{"texts":["w1"],"inputs":[{"content":[{"type":"text","text":"w1"}]}]}"#, 400, "Exactly one of texts, images, or inputs"),
            (r#"{"images":["data:image/png;base64,AA=="]}"#, 400, "reads text alone"),
            (r#"{"texts":[1]}"#, 400, "texts[0] must be a string"),
            (r#"{"texts":["w1"],"embedding_types":["int8"]}"#, 400, "is none of"),
            (r#"{"texts":["w1"],"embedding_types":["binary"]}"#, 400, "multiple of 8 for binary embedding types, but got 4"),
            (r#"{"texts":["w1"],"input_type":"search"}"#, 400, "Supported values: document, query"),
            (r#"{"texts":["w1"],"output_dimension":2}"#, 400, "does not support Matryoshka"),
            (r#"{"inputs":[{"content":[{"type":"text","text":"w1"}]}]}"#, 400, "has no chat template"),
        ] {
            let (st, b) = call(addr, "/v2/embed", body);
            let m = at(&json::parse(&b).unwrap(), &["error", "message"]).as_str().unwrap_or("").to_string();
            assert!(st == code && m.contains(said), "{body}: {st} {b}");
        }
    }

    /// `inputs` through the model's chat template: a system message of the named prompt and the user's text parts, rendered and tokenized (vLLM's; the
    /// made-up tokenizer adds no special tokens); `texts` with a prompt named, where the model has a template too, the prompt typed before the text with
    /// the tokenizer's special tokens, as `/v1/embeddings` makes it (the release's own recipe), not the template's rendering. An image part, and more parts
    /// than the bound, are refused in words; so are more inputs than the server takes.
    #[test]
    fn cohere_v2_embed_renders_inputs_by_the_template() {
        let template = "{% for m in messages %}{% if m.role == 'system' %}{{ m.content[0].text }}{% else %}{% for p in m.content %} {{ p.text }}{% endfor %}{% endif %}{% endfor %}";
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { max_inputs: 2, max_input_tokens: 100, ..Default::default() }).unwrap();
        let addr = serve_embedding_chat(Pooling::Mean, true, false, None, 32, rt, Fake::new(64, 32), Some(template));
        let vector = |body: &str| {
            let (st, b) = call(addr, "/v2/embed", body);
            assert_eq!(st, 200, "{body}: {b}");
            floats(at(&json::parse(&b).unwrap(), &["embeddings", "float", "0"]))
        };
        let want = expected(Pooling::Mean, &toks(" w7 w3 w5"), false, true);
        assert_eq!(vector(r#"{"input_type":"query","inputs":[{"content":[{"type":"text","text":"w3"},{"type":"text","text":"w5"}]}]}"#), want);
        let typed = expected(Pooling::Mean, &toks(" w7w3 w5"), false, true);
        assert_eq!(vector(r#"{"input_type":"query","texts":["w3 w5"]}"#), typed);
        let (st, b) = call(addr, "/v1/embeddings", r#"{"input_type":"query","input":["w3 w5"]}"#);
        assert_eq!(st, 200, "{b}");
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["data", "0", "embedding"])), typed, "/v2/embed's texts are /v1/embeddings' inputs");
        assert_eq!(vector(r#"{"inputs":[{"content":[{"type":"text","text":"w3"}]}]}"#), expected(Pooling::Mean, &toks(" w3"), false, true));
        let many: Vec<String> = (0..=MOST_PARTS).map(|_| r#"{"type":"text","text":"w1"}"#.to_string()).collect();
        for (body, code, said) in [
            (r#"{"inputs":[{"content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#.to_string(), 400, "reads text alone".to_string()),
            (r#"{"inputs":[{"content":[]}]}"#.to_string(), 400, "non-empty list of parts".to_string()),
            (format!(r#"{{"inputs":[{{"content":[{}]}}]}}"#, many.join(",")), 400, format!("where the server takes {MOST_PARTS} an input")),
            (r#"{"texts":["w1","w2","w3"]}"#.to_string(), 413, "3 inputs in one request, where the server takes 2".to_string()),
        ] {
            let (st, b) = call(addr, "/v2/embed", &body);
            let m = at(&json::parse(&b).unwrap(), &["error", "message"]).as_str().unwrap_or("").to_string();
            assert!(st == code && m.contains(&said), "{body}: {st} {b}");
        }
    }

    /// vLLM's chat form of `/v1/embeddings` and `/pooling`: one conversation, its messages through the model's chat template (a message's content a string or
    /// a list of parts), one vector; the same vector as `/v2/embed`'s input of those parts and that prompt. Refused in words: an `input` or an `input_type`
    /// beside it, no message, a message with no role, an image where the model reads none.
    #[test]
    fn an_embeddings_request_of_messages_is_one_input() {
        let template = "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %} {{ p.text }}{% endfor %}{% endif %}{% endfor %}";
        let addr = serve_embedding_chat(Pooling::Mean, true, false, None, 32, crate::runtime::context::Context::new(), Fake::new(64, 32), Some(template));
        let want = expected(Pooling::Mean, &toks(" w7 w3 w5"), false, true);
        let body = r#"{"messages":[{"role":"system","content":" w7"},{"role":"user","content":[{"type":"text","text":"w3"},{"type":"text","text":"w5"}]}]}"#;
        let (st, b) = call(addr, "/v1/embeddings", body);
        assert_eq!(st, 200, "{b}");
        let v = json::parse(&b).unwrap();
        assert_eq!((at(&v, &["data"]).as_array().unwrap().len(), f64_of(at(&v, &["usage", "prompt_tokens"]))), (1, 3.0));
        assert_eq!(floats(at(&v, &["data", "0", "embedding"])), want);
        let (st, b) = call(addr, "/pooling", body);
        assert_eq!(st, 200, "{b}");
        assert_eq!(floats(at(&json::parse(&b).unwrap(), &["data", "0", "data"])), want);
        for (body, said) in [
            (r#"{"messages":[{"role":"user","content":"w3"}],"input":"w3"}"#, "no 'input' beside it"),
            (r#"{"messages":[{"role":"user","content":"w3"}],"input_type":"query"}"#, "is its system message"),
            (r#"{"messages":[]}"#, "a list of 1 to"),
            (r#"{"messages":[{"content":"w3"}]}"#, "messages[0]: \"role\" must be a string"),
            (r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#, "reads text alone"),
        ] {
            let (st, b) = call(addr, "/v1/embeddings", body);
            let m = at(&json::parse(&b).unwrap(), &["error", "message"]).as_str().unwrap_or("").to_string();
            assert!(st == 400 && m.contains(said), "{body}: {st} {b}");
        }
    }

    /// An input's parts as a chat template reads them: an image's part in its place, its URL (`{"url": ...}`, or a string) taken in order; an image part
    /// with no URL refused, and any image where the model reads none.
    #[test]
    fn an_inputs_parts_give_their_images_in_order() {
        let x = json::parse(r#"{"content":[{"type":"image_url","image_url":{"url":"a"}},{"type":"text","text":"w3"},{"type":"image_url","image_url":"b"}]}"#)
            .unwrap();
        let mut urls = Vec::new();
        let v = content_of(&x, "inputs[0]", true, &mut urls).unwrap();
        assert_eq!(json::to_compact(&v), r#"[{"type":"image"},{"type":"text","text":"w3"},{"type":"image"}]"#);
        assert_eq!(urls, ["a", "b"]);
        assert!(content_of(&x, "inputs[0]", false, &mut Vec::new()).unwrap_err().contains("inputs[0].content[0]: an image"));
        let x = json::parse(r#"{"content":[{"type":"image_url","image_url":{}}]}"#).unwrap();
        assert!(content_of(&x, "inputs[0]", true, &mut Vec::new()).unwrap_err().contains("needs \"image_url\""));
    }

    /// A text is cut and an image is not: a cut that leaves every image's tokens and the marks beside them is taken, any other refused.
    #[test]
    fn a_cut_leaves_every_image_whole() {
        // (two rows of an image of lines, 10 a token, 12 and 13 their marks, between texts)
        let t = [5, 10, 10, 12, 10, 10, 13, 6, 7];
        let cut = |keep, start| cut_keeps_images(&t, 10, keep, start);
        assert_eq!([9, 8, 7, 6, 5].map(|k| cut(k, false)), [true, true, true, false, false]);
        assert_eq!([9, 8, 7].map(|k| cut(k, true)), [true, false, false]);
        assert!(cut_keeps_images(&[5, 6, 7], 10, 1, false) && cut_keeps_images(&[5, 6, 7], 10, 1, true));
        assert!(cut_keeps_images(&[5, 5, 11, 10, 10], 10, 3, true) && !cut_keeps_images(&[5, 5, 11, 10, 10], 10, 2, true));
    }

    /// A rendered template's tokens take the tokenizer's special tokens where the template wrote none of its own: EmbeddingGemma 2's (`<bos>` 2 and
    /// `<eos>` 1 around the text, which its template leaves out), not a chat model's that begins with the beginning-of-text token itself, nor a tokenizer's
    /// that adds none (Nemotron 3.5 Embed's), nor one whose tokens do not hold the template's as they are.
    #[test]
    fn a_rendered_input_takes_the_special_tokens_its_template_left_out() {
        assert_eq!(template_specials(vec![10, 11], vec![2, 10, 11, 1]), vec![2, 10, 11, 1]);
        assert_eq!(template_specials(vec![10, 11], vec![10, 11, 1]), vec![10, 11, 1]);
        assert_eq!(template_specials(vec![2, 10, 11], vec![2, 2, 10, 11]), vec![2, 10, 11]);
        assert_eq!(template_specials(vec![10, 11], vec![10, 11]), vec![10, 11]);
        assert_eq!(template_specials(vec![10, 11], vec![2, 12, 1]), vec![10, 11]);
        assert_eq!(template_specials(Vec::new(), vec![2, 1]), vec![2, 1]);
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
