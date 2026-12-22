//! The token-in, token-out route of a router's engine tier (#260): `POST /inference/v1/generate`, in the shape of vLLM's (its scale-out split, where a
//! CPU tier renders a request to token ids and the GPU tier takes those and gives token ids back: Dynamo's and SMG's workers speak it). The request names
//! its prompt as `token_ids` and its sampling as `sampling_params`; the answer's choices are `token_ids`, with the text beside them where
//! `output_mode` is `text`. It runs as a completion of those ids does (the same checks, bounds, scheduler and cache), so nothing of the prompt is
//! tokenized or templated here, and the ids are the model's own.
//!
//! A stream of it (`"stream": true`) is the completion's stream of those ids, each event in this route's shape as it comes (`Streamed`).
//!
//! Not served here yet, each refused in words: `output_mode: "derender"` (the answer parsed back into a chat message), multimodal `features`, and KV
//! or encoder-cache transfer parameters.

use super::*;

/// What a handler writes, kept, for a request answered in another shape than the handler's; the client's leaving is the request's.
struct Kept<'a> {
    out: Vec<u8>,
    client: &'a mut dyn Conn,
}

impl std::io::Write for Kept<'_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.client.gone() {
            return Err(std::io::ErrorKind::BrokenPipe.into());
        }
        self.out.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Conn for Kept<'_> {
    fn gone(&self) -> bool {
        self.client.gone()
    }
    fn watch(&self) -> Option<Arc<AtomicBool>> {
        self.client.watch()
    }
}

/// The fields of `sampling_params` a completion reads under the same names (vLLM's `SamplingParams`); another is refused by name, never dropped.
const SAMPLING: &[&str] = &[
    "n",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "stop_token_ids",
    "max_tokens",
    "min_tokens",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "logit_bias",
    "ignore_eos",
    "skip_special_tokens",
    "spaces_between_special_tokens",
    "include_stop_str_in_output",
    "logprobs",
    "truncate_prompt_tokens",
];

/// The completion a generate request stands for, and whether its answer carries text: the prompt its token ids, its sampling the completion's own
/// fields, the ids of the answer asked for. Err: what is refused, in words (400).
pub(super) fn completion_of(v: &Value) -> std::result::Result<(Value, bool), String> {
    let ids = v.get("token_ids").and_then(Value::as_array).filter(|l| !l.is_empty()).ok_or("`token_ids` must be a list of at least one token id")?;
    if ids.iter().any(|t| t.as_u64().is_none()) {
        return Err("`token_ids` must hold token ids (whole numbers of 0 or more)".into());
    }
    let text = match v.get("output_mode").and_then(Value::as_str) {
        None | Some("tokens") => false,
        Some("text") => true,
        Some("derender") => return Err("`output_mode: \"derender\"` is not served here yet: ask for `tokens` or `text`".into()),
        Some(other) => return Err(format!("`output_mode` must be tokens, text or derender, not {other:?}")),
    };
    let stream = match v.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`stream` must be true or false".into()),
    };
    for (k, what) in [("features", "multimodal features"), ("kv_transfer_params", "KV transfer"), ("ec_transfer_params", "encoder-cache transfer")] {
        if v.get(k).is_some_and(|x| !matches!(x, Value::Null)) {
            return Err(format!("`{k}` ({what}) is not served here yet"));
        }
    }
    let mut body: Vec<(String, Value)> = vec![("prompt".into(), Value::Array(ids.to_vec())), ("return_token_ids".into(), Value::Bool(true))];
    match v.get("sampling_params") {
        None | Some(Value::Null) => {}
        Some(Value::Object(fields)) => {
            for (k, x) in fields {
                if matches!(x, Value::Null) {
                    continue;
                }
                if !SAMPLING.contains(&k.as_str()) {
                    return Err(format!("`sampling_params.{k}` is not a field this route reads"));
                }
                body.push((k.clone(), x.clone()));
            }
        }
        Some(_) => return Err("`sampling_params` must be an object".into()),
    }
    // (the request's own fields a completion takes under the same names)
    if stream {
        body.push(("stream".into(), Value::Bool(true)));
    }
    for k in ["model", "request_id", "cache_salt", "priority", "stream_options"] {
        if let Some(x) = v.get(k).filter(|x| !matches!(x, Value::Null)) {
            body.push((k.into(), x.clone()));
        }
    }
    Ok((Value::Object(body), text))
}

/// One event of a completion's stream in this route's shape: its choices' token ids (and text, where asked), the prompt's ids where the completion
/// said them (its first chunk), the usage where it carries one.
pub(super) fn event_of(chunk: &Value, text: bool, request_id: &str) -> String {
    let mut prompt_ids = None;
    let choices: Vec<Value> = chunk
        .get("choices")
        .and_then(Value::as_array)
        .map(|cs| {
            cs.iter()
                .enumerate()
                .map(|(i, c)| {
                    if let Some(p) = c.get("prompt_token_ids").filter(|p| !matches!(p, Value::Null)) {
                        prompt_ids = Some(p.clone());
                    }
                    let mut o: Vec<(String, Value)> = vec![
                        ("index".into(), c.get("index").cloned().unwrap_or(Value::from(i as u64))),
                        ("finish_reason".into(), c.get("finish_reason").cloned().unwrap_or(Value::Null)),
                        ("stop_reason".into(), c.get("stop_reason").cloned().unwrap_or(Value::Null)),
                        ("token_ids".into(), c.get("token_ids").cloned().unwrap_or(Value::Array(vec![]))),
                    ];
                    if text {
                        o.push(("text".into(), c.get("text").cloned().unwrap_or(Value::from(""))));
                    }
                    Value::Object(o)
                })
                .collect()
        })
        .unwrap_or_default();
    let mut o: Vec<(String, Value)> = vec![
        ("request_id".into(), Value::from(request_id)),
        ("output_mode".into(), Value::from(if text { "text" } else { "tokens" })),
        ("choices".into(), Value::Array(choices)),
    ];
    if let Some(p) = prompt_ids.or_else(|| chunk.get("prompt_token_ids").filter(|p| !matches!(p, Value::Null)).cloned()) {
        o.push(("prompt_token_ids".into(), p));
    }
    if let Some(u) = chunk.get("usage").filter(|u| !matches!(u, Value::Null)) {
        o.push(("usage".into(), u.clone()));
    }
    json::to_compact(&Value::Object(o))
}

/// A completion's stream written through to the client an event at a time in this route's shape (`event_of`): the head as the completion wrote it,
/// then each whole event; an answer that is no stream (a refusal) passes as it is.
struct Streamed<'a> {
    client: &'a mut dyn Conn,
    /// What was written and not yet passed on: the head, then chunks.
    wire: Vec<u8>,
    /// The chunks' bytes not yet a whole event.
    events: Vec<u8>,
    /// 0: the head is not whole yet; 1: a stream of events; 2: another answer, passed as it comes.
    kind: u8,
    text: bool,
    id: String,
}

impl Streamed<'_> {
    fn pass(&mut self) -> std::io::Result<()> {
        if self.kind == 0 {
            let Some(end) = self.wire.windows(4).position(|w| w == b"\r\n\r\n") else { return Ok(()) };
            let head = String::from_utf8_lossy(&self.wire[..end]).to_ascii_lowercase();
            self.kind =
                if head.starts_with("http/1.1 200") && head.contains("text/event-stream") && head.contains("transfer-encoding: chunked") { 1 } else { 2 };
            if self.kind == 1 {
                let head: Vec<u8> = self.wire.drain(..end + 4).collect();
                self.client.write_all(&head)?;
            }
        }
        if self.kind == 2 {
            let all = std::mem::take(&mut self.wire);
            return self.client.write_all(&all);
        }
        // (every whole chunk in hand: its bytes are the events' text)
        loop {
            let Some(line) = self.wire.windows(2).position(|w| w == b"\r\n") else { break };
            let Some(size) = std::str::from_utf8(&self.wire[..line]).ok().and_then(|t| usize::from_str_radix(t.trim(), 16).ok()) else {
                return Err(std::io::Error::other("a chunk of no size"));
            };
            if size == 0 {
                self.client.write_all(b"0\r\n\r\n")?;
                self.wire.clear();
                break;
            }
            if self.wire.len() < line + 2 + size + 2 {
                break;
            }
            self.events.extend_from_slice(&self.wire[line + 2..line + 2 + size]);
            self.wire.drain(..line + 2 + size + 2);
        }
        while let Some(end) = self.events.windows(2).position(|w| w == b"\n\n") {
            let event: Vec<u8> = self.events.drain(..end + 2).collect();
            let event = String::from_utf8_lossy(&event[..end]).into_owned();
            let out = match event.strip_prefix("data:").map(str::trim_start) {
                Some(d) if d.trim() == "[DONE]" => "data: [DONE]\n\n".to_string(),
                Some(d) => match json::parse(d) {
                    Ok(chunk) => format!("data: {}\n\n", event_of(&chunk, self.text, &self.id)),
                    Err(_) => format!("{event}\n\n"),
                },
                None => format!("{event}\n\n"),
            };
            self.client.write_all(format!("{:x}\r\n{out}\r\n", out.len()).as_bytes())?;
        }
        self.client.flush()
    }
}

impl std::io::Write for Streamed<'_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.wire.extend_from_slice(b);
        self.pass()?;
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.client.flush()
    }
}

impl Conn for Streamed<'_> {
    fn gone(&self) -> bool {
        self.client.gone()
    }
    fn end(&mut self) {
        self.client.end()
    }
    fn watch(&self) -> Option<Arc<AtomicBool>> {
        self.client.watch()
    }
}

/// The generate answer of a completion's: its choices' token ids (and text, where asked), its usage, the request's id.
pub(super) fn answer_of(completion: &Value, text: bool, request_id: &str) -> String {
    let choices: Vec<Value> = completion
        .get("choices")
        .and_then(Value::as_array)
        .map(|cs| {
            cs.iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut o: Vec<(String, Value)> = vec![
                        ("index".into(), c.get("index").cloned().unwrap_or(Value::from(i as u64))),
                        ("finish_reason".into(), c.get("finish_reason").cloned().unwrap_or(Value::Null)),
                        ("stop_reason".into(), c.get("stop_reason").cloned().unwrap_or(Value::Null)),
                        ("token_ids".into(), c.get("token_ids").cloned().unwrap_or(Value::Array(vec![]))),
                    ];
                    if text {
                        o.push(("text".into(), c.get("text").cloned().unwrap_or(Value::from(""))));
                    }
                    if let Some(l) = c.get("logprobs").filter(|l| !matches!(l, Value::Null)) {
                        o.push(("logprobs".into(), l.clone()));
                    }
                    Value::Object(o)
                })
                .collect()
        })
        .unwrap_or_default();
    let take = |k: &str| completion.get(k).cloned().unwrap_or(Value::Null);
    json::to_compact(&Value::Object(vec![
        ("request_id".into(), Value::from(request_id)),
        ("model".into(), take("model")),
        ("created".into(), take("created")),
        ("output_mode".into(), Value::from(if text { "text" } else { "tokens" })),
        ("choices".into(), Value::Array(choices)),
        ("usage".into(), take("usage")),
    ]))
}

/// `body` run as a request of its own on `path` of the completion handler (a completion, a count of tokens), with this request's key, address, trace
/// and bounds: its status and its answer's body, kept. None: the client went.
fn run_kept(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, path: &str, body: &Value, chat: bool) -> Option<(u16, String)> {
    let bytes = json::to_compact(body).into_bytes();
    let mut one = req_of(head_of(req, path, bytes.len()), bytes);
    (one.received, one.peer, one.client, one.most) = (req.received, req.peer, req.client, req.most);
    let mut kept = Kept { out: Vec::new(), client: s };
    handle_completion(sh, tx, &mut kept, &one, chat);
    let written = String::from_utf8(std::mem::take(&mut kept.out)).unwrap_or_default();
    if s.gone() {
        return None;
    }
    let (head, answer) = written.split_once("\r\n\r\n")?;
    Some((head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(500), answer.to_string()))
}

/// The head of a request of this one's caller for `path`, its body `len` bytes of JSON.
fn head_of(req: &Req, path: &str, len: usize) -> Head {
    Head {
        method: "POST".into(),
        path: path.into(),
        len,
        expect: false,
        auth: req.auth.clone(),
        x_api_key: None,
        host: req.host.clone(),
        origin: req.origin.clone(),
        ask_method: None,
        ask_headers: None,
        ctype: "application/json".into(),
        coding: String::new(),
        control: None,
        trace: req.trace,
        tracestate: req.tracestate.clone(),
        request_id: None,
        caller: None,
        range: None,
    }
}

/// What a chat or completion request asks of the reply that a render does not carry into token ids: refused by name, so that a tier that renders here
/// does not lose it without a word.
const NOT_RENDERED: &[&str] = &[
    "tools",
    "tool_choice",
    "functions",
    "response_format",
    "structured_outputs",
    "grammar",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
];

/// The generate request a rendered prompt makes: its token ids, the request's sampling under `sampling_params`, and the fields a generate request
/// carries beside them.
pub(super) fn rendered(v: &Value, ids: &Value, request_id: &str) -> Value {
    let mut sampling: Vec<(String, Value)> = Vec::new();
    for k in SAMPLING {
        if let Some(x) = v.get(k).filter(|x| !matches!(x, Value::Null)) {
            sampling.push(((*k).into(), x.clone()));
        }
    }
    // (a chat's bound on the reply under its newer name)
    if !sampling.iter().any(|(k, _)| k == "max_tokens") {
        if let Some(x) = v.get("max_completion_tokens").filter(|x| !matches!(x, Value::Null)) {
            sampling.push(("max_tokens".into(), x.clone()));
        }
    }
    let mut o: Vec<(String, Value)> =
        vec![("request_id".into(), Value::from(request_id)), ("token_ids".into(), ids.clone()), ("sampling_params".into(), Value::Object(sampling))];
    for k in ["model", "stream", "stream_options", "cache_salt", "priority"] {
        if let Some(x) = v.get(k).filter(|x| !matches!(x, Value::Null)) {
            o.push((k.into(), x.clone()));
        }
    }
    Value::Object(o)
}

/// `POST /v1/chat/completions/render` and `/v1/completions/render` (vLLM's routes of those names): an ordinary request answered with the generate
/// request it lowers to, its prompt templated and tokenized here and nothing run: a chat one request, a completion a list of them, one a prompt.
pub(super) fn render(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, chat: bool) {
    let cors = req.cors.as_str();
    let fail =
        |s: &mut dyn Conn, code: u16, why: &str| respond_with(s, code, "application/json", &retry_headers(cors, code, why), error_body(why, code).as_bytes());
    let v = match json_body(req).map(|b| read_json(req, b)) {
        Ok(Some(v @ Value::Object(_))) => v,
        Ok(_) => return fail(s, 400, "the body is not a JSON object"),
        Err((code, why)) => return fail(s, code, &why),
    };
    if let Some(k) = NOT_RENDERED.iter().find(|k| v.get(k).is_some_and(|x| !matches!(x, Value::Null))) {
        return fail(
            s,
            400,
            &format!(
                "`{k}` is not rendered here yet: what it asks of the reply does not go into token ids, so the request is refused, not rendered without it"
            ),
        );
    }
    if chat != v.get("messages").is_some() {
        return fail(
            s,
            400,
            if chat {
                "`messages` is needed: the conversation to render"
            } else {
                "`prompt` is needed, not `messages`: a chat is rendered at /v1/chat/completions/render"
            },
        );
    }
    // (the prompt's ids as the count of tokens gives them, which is how a completion of this request would make them)
    let Some((status, answer)) = run_kept(sh, tx, s, req, "/tokenize", &v, chat) else { return };
    if status != 200 {
        return respond_with(s, status, "application/json", &retry_headers(cors, status, &answer), answer.as_bytes());
    }
    let counted = json::parse(&answer).unwrap_or(Value::Null);
    let Some(tokens) = counted.get("tokens").filter(|t| t.as_array().is_some()) else {
        return fail(s, 500, "the prompt's tokens were not given");
    };
    let id = v.get("request_id").and_then(Value::as_str).map_or_else(|| format!("render-{}", crate::service::random_hex(12)), str::to_string);
    let out = if chat {
        rendered(&v, tokens, &id)
    } else {
        // (one prompt: its ids; several: a list of lists, a request each, numbered as vLLM numbers a completion's prompts)
        let lists: Vec<Value> = match tokens.as_array() {
            Some(l) if l.first().is_some_and(|x| x.as_array().is_some()) => l.to_vec(),
            _ => vec![tokens.clone()],
        };
        Value::Array(lists.iter().enumerate().map(|(i, ids)| rendered(&v, ids, &if lists.len() == 1 { id.clone() } else { format!("{id}-{i}") })).collect())
    };
    respond_with(s, 200, "application/json", cors, json::to_compact(&out).as_bytes());
}

/// `POST /inference/v1/generate`, on the request's own thread.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let fail =
        |s: &mut dyn Conn, code: u16, why: &str| respond_with(s, code, "application/json", &retry_headers(cors, code, why), error_body(why, code).as_bytes());
    let v = match json_body(req).map(|b| read_json(req, b)) {
        Ok(Some(v @ Value::Object(_))) => v,
        Ok(_) => return fail(s, 400, "the body is not a JSON object"),
        Err((code, why)) => return fail(s, code, &why),
    };
    let (body, text) = match completion_of(&v) {
        Ok(x) => x,
        Err(why) => return fail(s, 400, &why),
    };
    // (the completion, made as a request read from a connection is, with this request's key, address, trace and bounds)
    let bytes = json::to_compact(&body).into_bytes();
    let head = head_of(req, "/v1/completions", bytes.len());
    let mut one = req_of(head, bytes);
    (one.received, one.peer, one.client, one.most) = (req.received, req.peer, req.client, req.most);
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        // (the request's id, or one of this route's own: every event carries it)
        let id = v.get("request_id").and_then(Value::as_str).map_or_else(|| format!("gen-{}", crate::service::random_hex(12)), str::to_string);
        let mut out = Streamed { client: s, wire: Vec::new(), events: Vec::new(), kind: 0, text, id };
        return handle_completion(sh, tx, &mut out, &one, false);
    }
    let mut kept = Kept { out: Vec::new(), client: s };
    handle_completion(sh, tx, &mut kept, &one, false);
    let written = String::from_utf8(std::mem::take(&mut kept.out)).unwrap_or_default();
    if s.gone() {
        return;
    }
    let Some((head, answer)) = written.split_once("\r\n\r\n") else {
        return fail(s, 500, "the completion gave no answer");
    };
    let status: u16 = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(500);
    if status != 200 {
        // (the completion's own refusal: its status and its words, which name the same fields under their own names)
        return respond_with(s, status, "application/json", &retry_headers(cors, status, answer), answer.as_bytes());
    }
    let Ok(completion) = json::parse(answer) else {
        return fail(s, 500, "the completion's answer is not JSON");
    };
    let id = v.get("request_id").and_then(Value::as_str).map(str::to_string).or_else(|| completion.get("id").and_then(Value::as_str).map(str::to_string));
    respond_with(s, 200, "application/json", cors, answer_of(&completion, text, id.as_deref().unwrap_or("")).as_bytes());
}

#[cfg(test)]
mod tests {
    use super::super::tests::{call, serve_fake, Fake};
    use super::*;

    /// A generate request is the completion of its token ids: its sampling the completion's fields, the ids of the answer asked for; what the route does
    /// not serve, and a sampling field it does not read, are each refused by name.
    #[test]
    fn a_generate_request_is_the_completion_of_its_token_ids() {
        let v = json::parse(r#"{"request_id":"r1","token_ids":[5,6,7],"sampling_params":{"temperature":0,"max_tokens":4,"stop_token_ids":[2],"seed":null},"model":"m","priority":0,"cache_salt":"s"}"#).unwrap();
        let (body, text) = completion_of(&v).unwrap();
        assert!(!text);
        assert_eq!(
            json::to_compact(&body),
            r#"{"prompt":[5,6,7],"return_token_ids":true,"temperature":0,"max_tokens":4,"stop_token_ids":[2],"model":"m","request_id":"r1","cache_salt":"s","priority":0}"#
        );
        assert!(completion_of(&json::parse(r#"{"token_ids":[1],"output_mode":"text"}"#).unwrap()).unwrap().1);
        for (bad, word) in [
            (r#"{"token_ids":[]}"#, "at least one"),
            (r#"{"token_ids":[1,-2]}"#, "token ids"),
            (r#"{"prompt":"hi"}"#, "token_ids"),
            (r#"{"token_ids":[1],"stream":"yes"}"#, "true or false"),
            (r#"{"token_ids":[1],"output_mode":"derender"}"#, "derender"),
            (r#"{"token_ids":[1],"output_mode":"json"}"#, "tokens, text or derender"),
            (r#"{"token_ids":[1],"features":{"mm_hashes":{}}}"#, "features"),
            (r#"{"token_ids":[1],"sampling_params":{"beam_width":4}}"#, "sampling_params.beam_width"),
            (r#"{"token_ids":[1],"sampling_params":[1]}"#, "must be an object"),
        ] {
            let e = completion_of(&json::parse(bad).unwrap()).unwrap_err();
            assert!(e.contains(word), "{bad}: {e}");
        }
        let completion = json::parse(r#"{"id":"cmpl-1","model":"m","created":7,"choices":[{"index":0,"text":"ab","token_ids":[9,10],"finish_reason":"length","stop_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#).unwrap();
        assert_eq!(
            answer_of(&completion, false, "r1"),
            r#"{"request_id":"r1","model":"m","created":7,"output_mode":"tokens","choices":[{"index":0,"finish_reason":"length","stop_reason":null,"token_ids":[9,10]}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#
        );
        assert!(answer_of(&completion, true, "r1").contains(r#""token_ids":[9,10],"text":"ab""#));
    }

    /// A render lowers a request to the generate request of its prompt (vLLM's split): a chat and a completion rendered here and then generated give
    /// the ids the same request gives when it is answered whole; a list of prompts is a request each; what a render does not carry is refused by name.
    #[test]
    fn a_rendered_request_generates_what_the_request_itself_gives() {
        let addr = serve_fake(Fake::new(64, 32), None, 1);
        let ids = |v: &Value| v.get("choices").and_then(Value::as_array).unwrap()[0].get("token_ids").cloned().unwrap();
        // a completion: rendered, then generated
        let (code, r) = call(addr, "/v1/completions/render", r#"{"request_id":"c1","prompt":"w1 w2 w3","max_tokens":4,"temperature":0,"seed":7}"#);
        assert_eq!(code, 200, "{r}");
        let list = json::parse(&r).unwrap();
        let one = &list.as_array().unwrap()[0];
        assert_eq!(one.get("request_id").and_then(Value::as_str), Some("c1"));
        assert_eq!(json::to_compact(one.get("sampling_params").unwrap()), r#"{"temperature":0,"seed":7,"max_tokens":4}"#);
        assert!(one.get("token_ids").and_then(Value::as_array).is_some_and(|l| !l.is_empty()));
        let (code, g) = call(addr, "/inference/v1/generate", &json::to_compact(one));
        assert_eq!(code, 200, "{g}");
        let (code, whole) = call(addr, "/v1/completions", r#"{"prompt":"w1 w2 w3","max_tokens":4,"temperature":0,"seed":7,"return_token_ids":true}"#);
        assert_eq!(code, 200, "{whole}");
        assert_eq!(ids(&json::parse(&g).unwrap()), ids(&json::parse(&whole).unwrap()));
        // several prompts: a request each
        let (code, r) = call(addr, "/v1/completions/render", r#"{"prompt":["w1","w2 w3"],"max_tokens":2}"#);
        assert!(code == 200 && json::parse(&r).unwrap().as_array().is_some_and(|l| l.len() == 2), "{r}");
        // what is not rendered, and the wrong route
        let (code, b) = call(addr, "/v1/completions/render", r#"{"prompt":"hi","response_format":{"type":"json_object"}}"#);
        assert!(code == 400 && b.contains("`response_format` is not rendered here yet"), "{code} {b}");
        let (code, b) = call(addr, "/v1/completions/render", r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        assert!(code == 400 && b.contains("/v1/chat/completions/render"), "{code} {b}");
        let (code, b) = call(addr, "/v1/chat/completions/render", r#"{"prompt":"hi"}"#);
        assert!(code == 400 && b.contains("`messages` is needed"), "{code} {b}");
        // the fields a generate request carries beside the ids
        let v = json::parse(r#"{"model":"m","stream":true,"max_completion_tokens":9,"top_p":0.5,"n":null,"priority":0,"user":"u"}"#).unwrap();
        assert_eq!(
            json::to_compact(&rendered(&v, &json::parse("[1,2]").unwrap(), "x")),
            r#"{"request_id":"x","token_ids":[1,2],"sampling_params":{"top_p":0.5,"max_tokens":9},"model":"m","stream":true,"priority":0}"#
        );
    }

    /// Through the server: token ids in, token ids out, the same ids a completion of that prompt returns; a refusal of the route in the API's error
    /// shape, and the completion's own refusal passed with its status.
    #[test]
    fn the_route_answers_with_the_ids_a_completion_of_the_same_prompt_gives() {
        let addr = serve_fake(Fake::new(64, 32), None, 1);
        let (code, b) = call(addr, "/inference/v1/generate", r#"{"request_id":"g1","token_ids":[3,4,5],"sampling_params":{"temperature":0,"max_tokens":4}}"#);
        assert_eq!(code, 200, "{b}");
        let g = json::parse(&b).unwrap();
        let (code, c) = call(addr, "/v1/completions", r#"{"prompt":[3,4,5],"temperature":0,"max_tokens":4,"return_token_ids":true}"#);
        assert_eq!(code, 200, "{c}");
        let c = json::parse(&c).unwrap();
        let ids = |v: &Value| v.get("choices").and_then(Value::as_array).unwrap()[0].get("token_ids").cloned().unwrap();
        assert_eq!(ids(&g), ids(&c));
        assert!(ids(&g).as_array().is_some_and(|l| !l.is_empty()));
        assert_eq!((g.get("request_id").and_then(Value::as_str), g.get("output_mode").and_then(Value::as_str)), (Some("g1"), Some("tokens")));
        assert!(g.get("choices").and_then(Value::as_array).unwrap()[0].get("text").is_none());
        assert_eq!(g.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(Value::as_u64), Some(3));
        let (code, b) = call(addr, "/inference/v1/generate", r#"{"token_ids":[3],"output_mode":"text","sampling_params":{"max_tokens":2,"temperature":0}}"#);
        assert!(code == 200 && json::parse(&b).unwrap().get("choices").and_then(Value::as_array).unwrap()[0].get("text").is_some(), "{b}");
        // (a stream of it: the same ids, an event at a time in this route's shape, every event under the request's id, then [DONE])
        let (code, b) =
            call(addr, "/inference/v1/generate", r#"{"request_id":"g2","token_ids":[3,4,5],"stream":true,"sampling_params":{"temperature":0,"max_tokens":4}}"#);
        assert_eq!(code, 200, "{b}");
        let datas: Vec<&str> = b.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(datas.last(), Some(&"[DONE]"), "{b}");
        let events: Vec<Value> = datas[..datas.len() - 1].iter().map(|d| json::parse(d).unwrap_or_else(|_| panic!("{d}"))).collect();
        assert!(
            events.iter().all(|e| e.get("request_id").and_then(Value::as_str) == Some("g2") && e.get("output_mode").and_then(Value::as_str) == Some("tokens")),
            "{b}"
        );
        let streamed: Vec<Value> = events
            .iter()
            .flat_map(|e| e.get("choices").and_then(Value::as_array).map(<[Value]>::to_vec).unwrap_or_default())
            .flat_map(|c| c.get("token_ids").and_then(Value::as_array).map(<[Value]>::to_vec).unwrap_or_default())
            .collect();
        assert_eq!(Value::Array(streamed), ids(&g), "the stream's ids are the answer's");
        assert!(events.iter().any(|e| e.get("prompt_token_ids").is_some()), "{b}");
        assert!(events.iter().all(|e| e.get("choices").and_then(Value::as_array).is_some_and(|cs| cs.iter().all(|c| c.get("text").is_none()))), "{b}");
        let (code, b) = call(addr, "/inference/v1/generate", r#"{"token_ids":[999999],"stream":true}"#);
        assert!(code == 400 && b.contains("error"), "a refusal of a stream is the completion's own: {code} {b}");
        // (a token past the vocabulary: the completion's own refusal, with its status)
        let (code, b) = call(addr, "/inference/v1/generate", r#"{"token_ids":[999999],"sampling_params":{"max_tokens":1}}"#);
        assert!(code == 400 && b.contains("error"), "{code} {b}");
    }
}
