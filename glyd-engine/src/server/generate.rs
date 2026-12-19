//! The token-in, token-out route of a router's engine tier (#260): `POST /inference/v1/generate`, in the shape of vLLM's (its scale-out split, where a
//! CPU tier renders a request to token ids and the GPU tier takes those and gives token ids back: Dynamo's and SMG's workers speak it). The request names
//! its prompt as `token_ids` and its sampling as `sampling_params`; the answer's choices are `token_ids`, with the text beside them where
//! `output_mode` is `text`. It runs as a completion of those ids does (the same checks, bounds, scheduler and cache), so nothing of the prompt is
//! tokenized or templated here, and the ids are the model's own.
//!
//! Not served here yet, each refused in words: a stream of the answer, `output_mode: "derender"` (the answer parsed back into a chat message),
//! multimodal `features`, and KV or encoder-cache transfer parameters.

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
    if v.get("stream").and_then(Value::as_bool) == Some(true) {
        return Err("a stream of `/inference/v1/generate` is not served here yet: `/v1/completions` streams the same ids (`return_token_ids`)".into());
    }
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
    for k in ["model", "request_id", "cache_salt", "priority"] {
        if let Some(x) = v.get(k).filter(|x| !matches!(x, Value::Null)) {
            body.push((k.into(), x.clone()));
        }
    }
    Ok((Value::Object(body), text))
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
    let head = Head {
        method: "POST".into(),
        path: "/v1/completions".into(),
        len: bytes.len(),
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
    };
    let mut one = req_of(head, bytes);
    (one.received, one.peer, one.client, one.most) = (req.received, req.peer, req.client, req.most);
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
            (r#"{"token_ids":[1],"stream":true}"#, "stream"),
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
        let (code, b) = call(addr, "/inference/v1/generate", r#"{"token_ids":[3],"stream":true}"#);
        assert!(code == 400 && b.contains("not served here yet"), "{code} {b}");
        // (a token past the vocabulary: the completion's own refusal, with its status)
        let (code, b) = call(addr, "/inference/v1/generate", r#"{"token_ids":[999999],"sampling_params":{"max_tokens":1}}"#);
        assert!(code == 400 && b.contains("error"), "{code} {b}");
    }
}
