//! The routes managed platforms call (#593). SageMaker's, `POST /invocations` (a chat, a completion or an embedding, told apart by its body) and `GET /ping`,
//! and KServe's v2 health and server metadata (`/v2/health/live`, `/v2/health/ready`, `/v2`) are on always, as before. Beside them, on only where
//! `--platform-routes` names the platform, or for Vertex where its environment says the server runs there (`AIP_PREDICT_ROUTE`), so that with neither the
//! route table is as before:
//!
//! - Vertex AI (a custom container): its prediction route, at `AIP_PREDICT_ROUTE` (`/predict` where the flag alone turns it on; TGI's `/vertex` and
//!   SGLang's `/vertex_generate` too), takes `{"instances": [...], "parameters": {...}}` and answers `{"predictions": [...]}`: each instance a chat
//!   (`messages`), a completion (`prompt`, or TGI's `inputs` with its `parameters`) or a string (a prompt), with the request's `parameters` beside its own
//!   fields, answered as its route answers it (its prediction the chat or completion object); its health route, at `AIP_HEALTH_ROUTE` (`/health` where
//!   not set), answers as `/ready` does. The server listens on `AIP_HTTP_PORT` where `--port` is not given (`cli::listen_after`).
//! - KServe's v2 protocol (the Open Inference Protocol, as Triton and KServe's runtimes serve it) for the model served: its metadata
//!   (`GET /v2/models/NAME`), its readiness (`GET /v2/models/NAME/ready`: 200, or 400 while it loads or drains, the body empty as the protocol has it), and an
//!   inference of text (`POST /v2/models/NAME/infer`; each with `/versions/V` before its last part too): the texts of its `BYTES` input (`text_input`, or
//!   its one input of that type) each a completion, its other inputs of one value (`max_tokens`, `temperature`, ...: Triton's TensorRT-LLM backend's names)
//!   and its `parameters` the completion's fields; the texts written are the output `text_output` (or the one output the request names), `BYTES`, one a
//!   text. Another model's name is 404.
//!
//! Each instance and each text is run by its route's own handler, one after another, at most `MOST` in one request (more is 400), so a request's refusals,
//! and its sampling are that route's. The request is one for a reply everywhere the API's are (`server::generates`: the bounds of the queue and of what is
//! in flight, an embedding model's refusal), and before each instance the bounds are read again, the server's drain and the client's leaving looked at: a
//! request of many instances is held to the bounds as many requests one after another are, and stops where its client has gone (the instance that runs
//! is cancelled as any request whose client goes is). Each instance runs as the request `PLATFORM-ID-K` (`request_id`: the request's id, as its
//! X-Request-Id says it, and the instance's place), which `/v1/glyd/requests/.../cancel` and the cancel of every request reach. None of the three platforms
//! has run it: the tests send the requests as each platform's documents and SDKs shape them.

use super::*;

/// The most instances of a Vertex prediction, and texts of a KServe inference, one request runs.
pub const MOST: usize = 64;

/// Which platforms' routes are on beyond the ones always on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Platforms {
    /// Vertex AI's prediction route and health route.
    pub vertex: Option<(String, String)>,
    /// KServe v2's model routes.
    pub kserve: bool,
}

/// A route of a platform a request asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Route {
    VertexPredict,
    VertexHealth,
    /// KServe v2's routes of model `name` (`version`: the one named, where one is): its metadata, its readiness, an inference.
    Kserve {
        name: String,
        version: Option<String>,
        what: Kserve,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kserve {
    Metadata,
    Ready,
    Infer,
}

impl Route {
    /// Whether it runs requests for replies (`server::generates`): Vertex's prediction, KServe's inference.
    pub fn generates(&self) -> bool {
        matches!(self, Route::VertexPredict | Route::Kserve { what: Kserve::Infer, .. })
    }
}

/// Whether `route` may be a route of Vertex's: a path from `/`, at most 256 bytes of a path's characters, and not one of the server's own routes (the API's
/// and the health and operations ones), which it would take the place of. Vertex's own default is under `/v1/endpoints/` (`/v1/endpoints/ENDPOINT/
/// deployedModels/MODEL:predict`), which none of the server's is.
fn own_route(route: &str) -> bool {
    route.starts_with('/')
        && route.len() <= 256
        && route.bytes().all(|c| c.is_ascii_alphanumeric() || b"/-._~:@!$&'()*+,;=%".contains(&c))
        && (!route.starts_with("/v1") || route.starts_with("/v1/endpoints/"))
        && !route.starts_with("/v2")
        && !route.starts_with("/api/")
        && !matches!(route, "/" | "/invocations" | "/ping" | "/metrics" | "/ready" | "/stats" | "/index.html")
}

impl Platforms {
    /// The routes `flag` (`--platform-routes`: a list of `vertex`, `kserve` and `sagemaker`, between commas) and the environment (`env`) turn on: Vertex where
    /// the flag names it or `AIP_PREDICT_ROUTE` is set, at `AIP_PREDICT_ROUTE` and `AIP_HEALTH_ROUTE` where they are set; KServe where the flag names it.
    pub fn of(flag: Option<&str>, env: &dyn Fn(&str) -> Option<String>) -> std::result::Result<Platforms, String> {
        let mut p = Platforms::default();
        let mut vertex = env("AIP_PREDICT_ROUTE").is_some();
        for w in flag.unwrap_or("").split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match w {
                "vertex" => vertex = true,
                "kserve" => p.kserve = true,
                // (on always)
                "sagemaker" => {}
                other => return Err(format!("`{other}` is not a platform: vertex, kserve and sagemaker are")),
            }
        }
        if vertex {
            let predict = env("AIP_PREDICT_ROUTE").unwrap_or_else(|| "/predict".into());
            let health = env("AIP_HEALTH_ROUTE").unwrap_or_else(|| "/health".into());
            if !own_route(&predict) {
                return Err(format!("AIP_PREDICT_ROUTE {predict}: a path from / that is not one of the server's own routes"));
            }
            if !(own_route(&health) || health == "/health") {
                return Err(format!("AIP_HEALTH_ROUTE {health}: a path from / that is not one of the server's own routes"));
            }
            p.vertex = Some((predict, health));
        }
        Ok(p)
    }

    /// The route of a platform `method` and `path` (its query left off) ask for, where it is on; None where the request is not one (it is answered as before).
    pub fn route(&self, method: &str, path: &str) -> Option<Route> {
        if let Some((predict, health)) = &self.vertex {
            if method == "POST" && (path == predict || path == "/vertex" || path == "/vertex_generate") {
                return Some(Route::VertexPredict);
            }
            if method == "GET" && path == health && health != "/health" {
                return Some(Route::VertexHealth);
            }
        }
        if !self.kserve {
            return None;
        }
        let rest = path.strip_prefix("/v2/models/")?;
        let (rest, what) = match (rest.strip_suffix("/ready"), rest.strip_suffix("/infer")) {
            (Some(r), _) if method == "GET" => (r, Kserve::Ready),
            (_, Some(r)) if method == "POST" => (r, Kserve::Infer),
            _ if method == "GET" => (rest, Kserve::Metadata),
            _ => return None,
        };
        let (name, version) = match rest.rsplit_once("/versions/") {
            Some((n, v)) if !v.is_empty() && !v.contains('/') => (n, Some(v.to_string())),
            _ => (rest, None),
        };
        let name = name.replace("%2F", "/").replace("%2f", "/").replace("%3A", ":").replace("%3a", ":");
        (!name.is_empty()).then_some(Route::Kserve { name, version, what })
    }

    /// The port Vertex gives (`AIP_HTTP_PORT`), where its routes are on.
    pub fn port(&self, env: &dyn Fn(&str) -> Option<String>) -> Option<u16> {
        self.vertex.as_ref().and(env("AIP_HTTP_PORT")).and_then(|p| p.parse().ok()).filter(|&p| p > 0)
    }
}

/// KServe's model metadata of the model served: its name, no versions, and its one input and output of text.
pub(super) fn kserve_model(name: &str) -> String {
    format!(
        "{{\"name\":{},\"versions\":[],\"platform\":\"glyd\",\"inputs\":[{{\"name\":\"text_input\",\"datatype\":\"BYTES\",\"shape\":[-1]}}],\"outputs\":[{{\"name\":\"text_output\",\"datatype\":\"BYTES\",\"shape\":[-1]}}]}}",
        jstr(name)
    )
}

/// KServe's error body.
pub(super) fn kserve_error(why: &str) -> String {
    format!("{{\"error\":{}}}", jstr(why))
}

/// What a handler writes, kept: the answer of one instance's request; and the platform's client, whose leaving is the instance's (`gone`), so that the
/// instance that runs is cancelled as any request whose client goes is.
struct Captured<'a> {
    out: Vec<u8>,
    client: &'a mut dyn Conn,
}

impl std::io::Write for Captured<'_> {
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

impl crate::conn::Conn for Captured<'_> {
    fn gone(&self) -> bool {
        self.client.gone()
    }
}

/// Why the instances stop before the next: the client went (nothing more is answered), or a bound or the drain refuses it (the status, its reason, its words).
enum Stop {
    Gone,
    Refused(u16, String),
}

/// Before an instance runs: the client still there, the server not draining, and the bounds a request for a reply is held to not passed (`over_bounds`, with
/// what is in flight now): the instances of one request are held to them as requests one after another are.
fn may_run(sh: &Shared, s: &dyn Conn, req: &Req) -> Option<Stop> {
    if s.gone() {
        return Some(Stop::Gone);
    }
    let (inflight, draining) = req.inflight.as_ref().map_or((1, false), crate::ops::Inflight::now);
    if draining {
        sh.rt.figures.refused_for(503, "draining");
        return Some(Stop::Refused(503, "the server is shutting down: it takes no new requests".into()));
    }
    over_bounds(true, &sh.rt.admission(), inflight, &sh.rt).map(|(code, reason, why)| {
        sh.rt.figures.refused_for(code, reason);
        Stop::Refused(code, why.to_string())
    })
}

/// `body` run as a request of its own on `path` (`/v1/chat/completions` or `/v1/completions`), answered by that route's handler, with the caller's key, its
/// trace and its bounds, as the request `name` (its `request_id`): its status and its body. The client's leaving cancels it (`Captured`).
fn run_one(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, path: &str, body: Value, name: &str, id: u64) -> (u16, Value) {
    let body = match body {
        Value::Object(mut f) => {
            f.retain(|(k, _)| k != "request_id");
            f.push(("request_id".into(), Value::from(name)));
            Value::Object(f)
        }
        other => other,
    };
    let one = Req {
        method: "POST".into(),
        path: path.into(),
        body: json::to_compact(&body).into_bytes(),
        auth: req.auth.clone(),
        host: req.host.clone(),
        origin: req.origin.clone(),
        preflight: None,
        cors: String::new(),
        inflight: None,
        ctype: "application/json".into(),
        coding: String::new(),
        received: req.received,
        peer: req.peer,
        control: None,
        trace: req.trace.clone(),
        tracestate: req.tracestate.clone(),
        request_id: None,
        most: req.most,
    };
    let mut out = Captured { out: Vec::new(), client: s };
    handle_completion(sh, tx, &mut out, &one, path == "/v1/chat/completions", id);
    let text = String::from_utf8_lossy(&out.out);
    let (head, rest) = text.split_once("\r\n\r\n").unwrap_or(("", ""));
    let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(500);
    (status, json::parse(rest).unwrap_or(Value::Null))
}

/// The name of instance `k` of request `id` of `platform` (`vertex`, `kserve`): the request's own X-Request-Id where it sent one, else the server's number.
fn instance_name(platform: &str, req: &Req, id: u64, k: usize) -> String {
    format!("{platform}-{}-{k}", req.request_id.clone().unwrap_or_else(|| id.to_string()))
}

/// `v` with the fields of `more` it does not set itself.
fn beside(v: &Value, more: Option<&Value>) -> Value {
    let mut fields = v.as_object().map(<[(String, Value)]>::to_vec).unwrap_or_default();
    for (k, x) in more.and_then(Value::as_object).unwrap_or(&[]) {
        if !fields.iter().any(|(f, _)| f == k) {
            fields.push((k.clone(), x.clone()));
        }
    }
    Value::Object(fields)
}

/// One of Vertex's instances as the request it stands for: its route and its body (the request's `parameters` beside its own fields, never streamed).
fn instance(i: &Value, parameters: Option<&Value>) -> std::result::Result<(&'static str, Value), String> {
    let o = match i {
        Value::String(t) => Value::Object(vec![("prompt".into(), Value::String(t.clone()))]),
        Value::Object(_) if i.get("inputs").is_some() && i.get("messages").is_none() && i.get("prompt").is_none() => {
            // (TGI's instance: its text and its parameters, in the completion's names)
            let mut f = vec![("prompt".to_string(), i.get("inputs").cloned().unwrap_or(Value::Null))];
            for (k, x) in i.get("parameters").and_then(Value::as_object).unwrap_or(&[]) {
                let k = match k.as_str() {
                    "max_new_tokens" => "max_tokens",
                    "temperature" | "top_p" | "top_k" | "seed" | "stop" | "frequency_penalty" | "presence_penalty" | "repetition_penalty" => k.as_str(),
                    _ => continue,
                };
                f.push((k.to_string(), x.clone()));
            }
            Value::Object(f)
        }
        Value::Object(_) => i.clone(),
        _ => return Err("an instance is an object (a chat's or a completion's request) or a string (a prompt)".into()),
    };
    let path = if o.get("messages").is_some() {
        "/v1/chat/completions"
    } else if o.get("prompt").is_some() {
        "/v1/completions"
    } else {
        return Err("an instance has messages (a chat), prompt (a completion), or inputs (TGI's)".into());
    };
    let mut o = beside(&o, parameters);
    if let Value::Object(f) = &mut o {
        f.retain(|(k, _)| k != "stream");
    }
    Ok((path, o))
}

/// Vertex AI's prediction: `{"instances": [...], "parameters": {...}}`, each instance run (`instance`), and `{"predictions": [...]}` the answers in order; the
/// first that fails is the answer, with its status.
pub(super) fn vertex_predict(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, id: u64) {
    let cors = req.cors.as_str();
    let fail = |s: &mut dyn Conn, code: u16, why: &str| respond_with(s, code, "application/json", cors, error_body(why, code).as_bytes());
    let v = match json_body(req).map(|b| std::str::from_utf8(&b).ok().and_then(|t| json::parse(t).ok())) {
        Ok(Some(v @ Value::Object(_))) => v,
        Ok(_) => return fail(s, 400, "the body is not a JSON object"),
        Err((code, why)) => return fail(s, code, &why),
    };
    let Some(list) = v.get("instances").and_then(Value::as_array).filter(|l| !l.is_empty()) else {
        return fail(s, 400, "instances: a list of one or more instances is required");
    };
    if list.len() > MOST {
        return fail(s, 400, &format!("{} instances, more than the {MOST} one prediction runs", list.len()));
    }
    let parameters = v.get("parameters").filter(|p| matches!(p, Value::Object(_)));
    let mut predictions = Vec::with_capacity(list.len());
    let mut bodies = Vec::with_capacity(list.len());
    for (k, i) in list.iter().enumerate() {
        match instance(i, parameters) {
            Ok(x) => bodies.push(x),
            Err(why) => return fail(s, 400, &format!("instance {k}: {why}")),
        }
    }
    for (k, (path, body)) in bodies.into_iter().enumerate() {
        match may_run(sh, s, req) {
            Some(Stop::Gone) => return,
            Some(Stop::Refused(code, why)) => return fail(s, code, &why),
            None => {}
        }
        let (status, answer) = run_one(sh, tx, s, req, path, body, &instance_name("vertex", req, id, k), id);
        if s.gone() {
            return;
        }
        if status != 200 {
            return respond_with(s, status, "application/json", cors, json::to_compact(&answer).as_bytes());
        }
        predictions.push(answer);
    }
    let body = Value::Object(vec![("predictions".into(), Value::Array(predictions))]);
    respond_with(s, 200, "application/json", cors, json::to_compact(&body).as_bytes())
}

/// A KServe input's values as JSON (`data`, flat or nested as its shape is: the JSON reader's bound of nesting bounds the walk), no more than `MOST` + 1 of
/// them (one past the bound says it is passed).
fn flat(d: &Value, out: &mut Vec<Value>) {
    match d {
        Value::Array(l) => {
            for x in l {
                if out.len() > MOST {
                    return;
                }
                flat(x, out);
            }
        }
        x => out.push(x.clone()),
    }
}

/// KServe v2's inference of model `name` (`version`, where the path names one): the texts of its `BYTES` input each a completion, its other inputs of one
/// value and its `parameters` that completion's fields, and the texts written its output, in KServe's response; its refusals in KServe's error body.
pub(super) fn kserve_infer(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, name: &str, version: Option<&str>, id: u64) {
    let cors = req.cors.as_str();
    let fail = |s: &mut dyn Conn, code: u16, why: &str| respond_with(s, code, "application/json", cors, kserve_error(why).as_bytes());
    let v = match json_body(req).map(|b| std::str::from_utf8(&b).ok().and_then(|t| json::parse(t).ok())) {
        Ok(Some(v @ Value::Object(_))) => v,
        Ok(_) => return fail(s, 400, "the body is not a JSON object"),
        Err((code, why)) => return fail(s, code, &why),
    };
    let Some(inputs) = v.get("inputs").and_then(Value::as_array).filter(|l| !l.is_empty() && l.len() <= MOST) else {
        return fail(s, 400, &format!("inputs: a list of 1 to {MOST} tensors is required"));
    };
    let texts_named = |n: &str| inputs.iter().find(|t| t.get("name").and_then(Value::as_str) == Some(n));
    let bytes: Vec<&Value> = inputs.iter().filter(|t| t.get("datatype").and_then(Value::as_str) == Some("BYTES")).collect();
    let Some(text) = texts_named("text_input").or(if bytes.len() == 1 { Some(bytes[0]) } else { None }) else {
        return fail(s, 400, "no input of text: an input named text_input, or one input of datatype BYTES, holds the texts");
    };
    let mut texts = Vec::new();
    flat(text.get("data").unwrap_or(&Value::Null), &mut texts);
    if texts.is_empty() || texts.len() > MOST || texts.iter().any(|t| t.as_str().is_none()) {
        return fail(s, 400, &format!("the input of text holds 1 to {MOST} strings"));
    }
    // (the completion's fields: the request's parameters, then its inputs of one value, Triton's TensorRT-LLM backend's names)
    let mut fields: Vec<(String, Value)> = v.get("parameters").and_then(Value::as_object).map(<[(String, Value)]>::to_vec).unwrap_or_default();
    fields.retain(|(k, _)| {
        matches!(
            k.as_str(),
            "max_tokens" | "temperature" | "top_p" | "top_k" | "seed" | "stop" | "min_tokens" | "frequency_penalty" | "presence_penalty" | "repetition_penalty"
        )
    });
    for t in inputs.iter().filter(|t| !std::ptr::eq(*t, text)) {
        let n = t.get("name").and_then(Value::as_str).unwrap_or("");
        let field = match n {
            "max_tokens" | "temperature" | "top_p" | "top_k" | "seed" | "min_tokens" | "frequency_penalty" | "presence_penalty" | "repetition_penalty" => n,
            "random_seed" => "seed",
            "stop_words" | "stop" => "stop",
            _ => {
                return fail(
                    s,
                    400,
                    &format!("an input named `{n}` is not read: text_input, max_tokens, temperature, top_p, top_k, seed, stop and the penalties are"),
                )
            }
        };
        let mut d = Vec::new();
        flat(t.get("data").unwrap_or(&Value::Null), &mut d);
        let x = if field == "stop" { Value::Array(d) } else { d.into_iter().next().unwrap_or(Value::Null) };
        fields.retain(|(k, _)| k != field);
        fields.push((field.to_string(), x));
    }
    let mut out = Vec::with_capacity(texts.len());
    for (k, t) in texts.iter().enumerate() {
        match may_run(sh, s, req) {
            Some(Stop::Gone) => return,
            Some(Stop::Refused(code, why)) => return fail(s, code, &why),
            None => {}
        }
        let mut body = fields.clone();
        body.push(("prompt".into(), t.clone()));
        let (status, answer) = run_one(sh, tx, s, req, "/v1/completions", Value::Object(body), &instance_name("kserve", req, id, k), id);
        if s.gone() {
            return;
        }
        if status != 200 {
            let why = answer.get("error").and_then(|e| e.get("message")).and_then(Value::as_str).unwrap_or("the completion failed");
            return fail(s, status, why);
        }
        out.push(answer.get("choices").and_then(Value::as_array).and_then(|c| c.first()).and_then(|c| c.get("text")).cloned().unwrap_or(Value::from("")));
    }
    let output =
        v.get("outputs").and_then(Value::as_array).and_then(|o| o.first()).and_then(|o| o.get("name")).and_then(Value::as_str).unwrap_or("text_output");
    let n = out.len() as u64;
    let body = Value::Object(vec![
        ("model_name".into(), Value::from(name)),
        ("model_version".into(), version.map_or(Value::Null, Value::from)),
        ("id".into(), v.get("id").cloned().unwrap_or_else(|| Value::String(format!("{id}")))),
        ("parameters".into(), Value::Object(vec![])),
        (
            "outputs".into(),
            Value::Array(vec![Value::Object(vec![
                ("name".into(), Value::from(output)),
                ("datatype".into(), Value::from("BYTES")),
                ("shape".into(), Value::Array(vec![Value::from(n)])),
                ("data".into(), Value::Array(out)),
            ])]),
        ),
    ]);
    respond_with(s, 200, "application/json", cors, json::to_compact(&body).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::tests::call;

    /// A request with `headers` and `body`, and its answer: its status and its body (one with a Content-Length).
    fn send(addr: std::net::SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String) {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let h: String = headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
        c.write_all(format!("{method} {path} HTTP/1.1\r\n{h}Connection: close\r\n\r\n{body}").as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), rest.to_string())
    }

    fn get(addr: std::net::SocketAddr, path: &str) -> (u16, String) {
        send(addr, "GET", path, &[("Host", "x")], "")
    }

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string())
    }

    /// Vertex's environment as the platform sets it for a custom container whose routes are not given (its defaults under `/v1/endpoints/`).
    const VERTEX: &[(&str, &str)] = &[
        ("AIP_MODE", "PREDICTION"),
        ("AIP_HTTP_PORT", "8080"),
        ("AIP_PREDICT_ROUTE", "/v1/endpoints/123/deployedModels/456:predict"),
        ("AIP_HEALTH_ROUTE", "/v1/endpoints/123/deployedModels/456"),
    ];

    /// A server of the fake model with `p`'s routes on.
    fn serve(p: Platforms) -> std::net::SocketAddr {
        let rt = crate::runtime::context::Context::new();
        let _ = rt.platforms.set(p);
        let template = crate::server::tests::qwen3_template();
        crate::server::tests::serve_fake_in(crate::sched::tests::Fake::new(64, 32), Some(&template), 2, false, None, &[], rt)
    }

    fn parse(t: &str) -> Value {
        json::parse(t).unwrap_or_else(|e| panic!("{e}: {t}"))
    }

    /// What turns the routes on: nothing (the table as before), the flag, or Vertex's environment (its routes and its port); a word that is no platform, and a
    /// route of the server's own or not a path, are refused.
    #[test]
    fn the_platforms_routes_are_on_only_where_asked() {
        let none = Platforms::of(None, &env(&[])).unwrap();
        assert_eq!(none, Platforms::default());
        assert_eq!((none.route("POST", "/vertex"), none.route("GET", "/v2/models/m"), none.port(&env(VERTEX))), (None, None, None));
        let v = Platforms::of(None, &env(VERTEX)).unwrap();
        assert_eq!(v.vertex, Some(("/v1/endpoints/123/deployedModels/456:predict".into(), "/v1/endpoints/123/deployedModels/456".into())));
        assert_eq!(
            (v.route("POST", "/v1/endpoints/123/deployedModels/456:predict"), v.route("GET", "/v1/endpoints/123/deployedModels/456")),
            (Some(Route::VertexPredict), Some(Route::VertexHealth))
        );
        assert_eq!((v.port(&env(VERTEX)), v.kserve, v.route("GET", "/v2/models/m")), (Some(8080), false, None));
        let both = Platforms::of(Some("vertex, kserve,sagemaker"), &env(&[])).unwrap();
        assert_eq!((both.vertex.clone(), both.kserve), (Some(("/predict".into(), "/health".into())), true));
        assert_eq!(both.route("GET", "/health"), None, "the server's own /health stays its own");
        assert_eq!(
            both.route("POST", "/v2/models/org%2Fm:linnet/versions/2/infer"),
            Some(Route::Kserve { name: "org/m:linnet".into(), version: Some("2".into()), what: Kserve::Infer })
        );
        assert_eq!(both.route("GET", "/v2/models/m/ready"), Some(Route::Kserve { name: "m".into(), version: None, what: Kserve::Ready }));
        assert_eq!(both.route("GET", "/v2/models/m"), Some(Route::Kserve { name: "m".into(), version: None, what: Kserve::Metadata }));
        assert_eq!(both.route("DELETE", "/v2/models/m"), None);
        assert!(Platforms::of(Some("azure"), &env(&[])).unwrap_err().contains("`azure` is not a platform"));
        for bad in ["/v1/chat/completions", "predict", "/ping", "/v2/models/m/infer", "/a b"] {
            let e: &'static [(&'static str, &'static str)] = Box::leak(vec![("AIP_PREDICT_ROUTE", bad)].into_boxed_slice());
            assert!(Platforms::of(None, &env(e)).is_err(), "{bad}");
        }
    }

    /// SageMaker's InvokeEndpoint as the SDK sends it (`sagemaker-runtime invoke_endpoint(Body=..., ContentType="application/json")`: its headers, a chat
    /// body), and its health check: answered as before, with no flag.
    #[test]
    fn sagemaker_requests_as_the_sdk_sends_them() {
        let addr = serve(Platforms::default());
        let body = r#"{"messages": [{"role": "user", "content": "w1 w2"}], "max_tokens": 3, "temperature": 0}"#;
        let len = body.len().to_string();
        let headers = [
            ("Host", "x"),
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
            ("X-Amzn-SageMaker-Custom-Attributes", "c000b4f9-df62-4c85-a0bf-7c525f9104a4"),
            ("X-Amzn-SageMaker-Target-Model", ""),
            ("Content-Length", len.as_str()),
        ];
        let (st, b) = send(addr, "POST", "/invocations", &headers, body);
        let d = parse(&b);
        assert_eq!((st, d.get("object").and_then(Value::as_str)), (200, Some("chat.completion")), "{b}");
        assert_eq!(get(addr, "/ping").0, 200);
    }

    /// Vertex AI's prediction as the platform sends it (`Endpoint.predict(instances=[...], parameters={...})`: its body at AIP_PREDICT_ROUTE), each kind of
    /// instance (a chat, a completion, TGI's, a string) answered as its route answers it, the request's parameters beside each; its health route; and the
    /// refusals (no instance, too many, one of no kind), with the route table as before where it is off.
    #[test]
    fn vertex_requests_as_the_platform_sends_them() {
        let addr = serve(Platforms::of(None, &env(VERTEX)).unwrap());
        let route = "/v1/endpoints/123/deployedModels/456:predict";
        let body = r#"{"instances": [{"messages": [{"role": "user", "content": "w1 w2"}], "max_tokens": 3}, {"prompt": "w1 w2", "max_tokens": 4}, {"inputs": "w1 w2", "parameters": {"max_new_tokens": 2}}, "w3 w4"], "parameters": {"temperature": 0, "max_tokens": 5}}"#;
        let (st, b) = call(addr, route, body);
        assert_eq!(st, 200, "{b}");
        let p = parse(&b);
        let preds = p.get("predictions").and_then(Value::as_array).unwrap();
        let of = |i: usize, k: &str| preds[i].get(k).and_then(Value::as_str).map(str::to_string);
        let made = |i: usize| preds[i].get("usage").and_then(|u| u.get("completion_tokens")).and_then(Value::as_u64);
        assert_eq!(
            (preds.len(), of(0, "object"), of(1, "object"), of(2, "object"), of(3, "object")),
            (4, Some("chat.completion".into()), Some("text_completion".into()), Some("text_completion".into()), Some("text_completion".into()))
        );
        assert_eq!((made(0), made(1), made(2), made(3)), (Some(3), Some(4), Some(2), Some(5)), "each instance's own length, else the parameters'");
        assert_eq!(get(addr, "/v1/endpoints/123/deployedModels/456").0, 200);
        let many = format!(r#"{{"instances": [{}]}}"#, vec![r#""w1""#; MOST + 1].join(","));
        for (bad, want) in [(r#"{"instances": []}"#, "instances:"), (many.as_str(), "more than the 64"), (r#"{"instances": [{"text": "w1"}]}"#, "instance 0:")]
        {
            let (st, b) = call(addr, route, bad);
            assert!(st == 400 && b.contains(want), "{st} {b}");
        }
        // (TGI's and SGLang's names of the route too; with the routes off, as before)
        assert_eq!(call(addr, "/vertex", r#"{"instances": ["w1"], "parameters": {"max_tokens": 1}}"#).0, 200);
        let off = serve(Platforms::default());
        let (st, b) = call(off, "/vertex", r#"{"instances": ["w1"]}"#);
        assert!(st != 200 && b.contains("no Vertex AI route"), "{st} {b}");
        assert_ne!(call(off, route, body).0, 200);
    }

    /// KServe v2's model routes as the Open Inference Protocol has them: the metadata, the readiness, an inference of texts (KServe's shape, and Triton's
    /// TensorRT-LLM backend's, its length an input of its own and its data nested as its shape), a version in the path; another model's name and an input
    /// not read are refused in KServe's error body; off, the routes are as before.
    #[test]
    fn kserve_v2_requests_as_the_protocol_has_them() {
        let addr = serve(Platforms::of(Some("kserve"), &env(&[])).unwrap());
        let (st, b) = get(addr, "/v2/models/fake");
        let m = parse(&b);
        assert_eq!((st, m.get("name").and_then(Value::as_str)), (200, Some("fake")), "{b}");
        assert_eq!(m.get("inputs").and_then(Value::as_array).and_then(|i| i.first()).and_then(|i| i.get("datatype")).and_then(Value::as_str), Some("BYTES"));
        let (st, b) = get(addr, "/v2/models/fake/ready");
        assert_eq!((st, b.as_str()), (200, ""));
        let (st, b) = get(addr, "/v2/models/other/ready");
        assert!(st == 404 && parse(&b).get("error").is_some(), "{st} {b}");
        let infer = r#"{"id": "42", "inputs": [{"name": "text_input", "shape": [2], "datatype": "BYTES", "data": ["w1 w2", "w3"]}], "outputs": [{"name": "text_output"}], "parameters": {"max_tokens": 3, "temperature": 0}}"#;
        let (st, b) = call(addr, "/v2/models/fake/infer", infer);
        let d = parse(&b);
        let out = d.get("outputs").and_then(Value::as_array).and_then(|o| o.first()).unwrap();
        assert_eq!((st, d.get("id").and_then(Value::as_str), d.get("model_name").and_then(Value::as_str)), (200, Some("42"), Some("fake")), "{b}");
        assert_eq!((out.get("name").and_then(Value::as_str), out.get("datatype").and_then(Value::as_str)), (Some("text_output"), Some("BYTES")));
        assert_eq!((out.get("shape").map(json::to_compact), out.get("data").and_then(Value::as_array).map(<[Value]>::len)), (Some("[2]".into()), Some(2)));
        let triton = r#"{"inputs": [{"name": "text_input", "datatype": "BYTES", "shape": [1, 1], "data": [["w1 w2"]]}, {"name": "max_tokens", "datatype": "INT32", "shape": [1, 1], "data": [[2]]}, {"name": "temperature", "datatype": "FP32", "shape": [1, 1], "data": [[0.0]]}]}"#;
        let (st, b) = call(addr, "/v2/models/fake/versions/1/infer", triton);
        let d = parse(&b);
        assert_eq!((st, d.get("model_version").and_then(Value::as_str)), (200, Some("1")), "{b}");
        for (path, body, code, want) in [
            ("/v2/models/other/infer", infer, 404, "Model other not found"),
            (
                "/v2/models/fake/infer",
                r#"{"inputs": [{"name": "text_input", "datatype": "BYTES", "shape": [1], "data": ["w1"]}, {"name": "beam_width", "datatype": "INT32", "shape": [1], "data": [2]}]}"#,
                400,
                "beam_width",
            ),
            ("/v2/models/fake/infer", r#"{"inputs": []}"#, 400, "inputs:"),
        ] {
            let (st, b) = call(addr, path, body);
            assert!(st == code && parse(&b).get("error").and_then(Value::as_str).is_some_and(|e| e.contains(want)), "{path}: {st} {b}");
        }
        let off = serve(Platforms::default());
        let (st, b) = get(off, "/v2/models/fake");
        assert!(st != 200 && b.contains("KServe"), "{st} {b}");
        assert_eq!(get(off, "/v2/health/live").0, 200, "the health routes are on always");
    }

    /// A request with an X-Request-Id, its client gone once `leave` says so (the connection closed before its answer).
    fn send_and_leave(addr: std::net::SocketAddr, path: &str, body: &str, rid: &str, leave: impl FnOnce()) {
        use std::io::Write;
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let head =
            format!("POST {path} HTTP/1.1\r\nHost: x\r\nX-Request-Id: {rid}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len());
        c.write_all(format!("{head}{body}").as_bytes()).unwrap();
        leave();
        drop(c);
    }

    /// `f` true within thirty seconds, checked every 20 ms.
    fn until(what: &str, mut f: impl FnMut() -> bool) {
        for _ in 0..1500 {
            if f() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        panic!("{what}: not within thirty seconds");
    }

    /// A server of the fake model, its decode steps `delay` ms apart, with `p`'s routes on and the operator's bounds `bounds`.
    fn serve_with(p: Platforms, delay: u64, bounds: Option<crate::ops::Admission>) -> std::net::SocketAddr {
        let rt = crate::runtime::context::Context::new();
        let _ = rt.platforms.set(p);
        if let Some(b) = bounds {
            let _ = rt.admission.set(b);
        }
        let mut f = crate::sched::tests::Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(delay);
        let template = crate::server::tests::qwen3_template();
        crate::server::tests::serve_fake_in(f, Some(&template), 2, false, None, &[], rt)
    }

    /// Every route that writes a reply is held to the bounds a request for a reply is: every route the tables of docs/serve-api.md list, and a
    /// platform's (on here), each sent a body every one of them reads (a chat's, a completion's, a Responses input, Vertex's instances, KServe's inputs) to a
    /// server whose bound of concurrent requests (`--max-concurrent-requests 0`) refuses every one: none answers a reply. A route added to the table that
    /// writes a reply and is not among `server::generates`'s fails here.
    #[test]
    fn every_route_that_writes_a_reply_is_held_to_the_bounds() {
        let bounds = crate::ops::Admission { max_concurrent: Some(0), ..Default::default() };
        let addr = serve_with(Platforms::of(Some("vertex,kserve"), &env(&[])).unwrap(), 0, Some(bounds));
        let body = r#"{"model": "fake", "messages": [{"role": "user", "content": "w1"}], "prompt": "w1", "input": "w1", "instances": ["w1"], "inputs": [{"name": "text_input", "datatype": "BYTES", "shape": [1], "data": ["w1"]}], "max_tokens": 2, "max_output_tokens": 2, "stream": false}"#;
        let mut routes: Vec<String> = vec!["/predict".into(), "/vertex".into()];
        // (every path of every row of the table, sent as a POST whatever its method: one that takes none answers 405)
        for row in include_str!("../../../docs/serve-api.md").lines().filter(|l| l.starts_with("| ") && !l.starts_with("|--")) {
            let cell = row[2..].split(" | ").next().unwrap_or("");
            for p in cell.split('`').skip(1).step_by(2) {
                let path = p.rsplit(' ').next().unwrap_or("");
                // (the routes that fetch from or send to a registry are not sent here)
                if path.starts_with('/') && !path.contains("...") && !matches!(path, "/api/pull" | "/api/push") {
                    routes.push(path.replace("NAME", "fake").replace("ID", "x"));
                }
            }
        }
        assert!(routes.len() > 20 && routes.iter().any(|r| r == "/v2/models/fake/infer"), "{routes:?}");
        let reply = ["\"choices\"", "\"output\":[", "\"predictions\"", "\"outputs\"", "\"content\":[{", "\"message\":{", "\"response\":"];
        let mut refused = Vec::new();
        for r in &routes {
            let (st, b) = send(addr, "POST", r, &[("Host", "x"), ("Content-Type", "application/json"), ("Content-Length", &body.len().to_string())], body);
            assert!(st != 200 || !reply.iter().any(|m| b.contains(m)), "{r} wrote a reply past the bound of concurrent requests: {st} {b}");
            if st == 429 {
                refused.push(r.as_str());
            }
        }
        for r in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
            "/api/chat",
            "/api/generate",
            "/invocations",
            "/predict",
            "/vertex",
            "/v2/models/fake/infer",
        ] {
            assert!(refused.contains(&r), "{r} was not refused by the bound: {refused:?}");
        }
    }

    /// A platform's request whose client leaves stops: the instance that runs is cancelled as any request whose client goes is, no later instance runs, the
    /// scheduler's steps stop, and its place among the requests in flight is given back. A cancel by an instance's request id reaches it.
    #[test]
    fn a_platform_request_stops_when_its_client_leaves_and_an_instance_is_cancelled_by_its_id() {
        let addr = serve_with(Platforms::of(Some("vertex,kserve"), &env(&[])).unwrap(), 20, None);
        let state = |id: &str| -> Option<Value> {
            let (st, b) = get(addr, &format!("/v1/glyd/requests/{id}"));
            (st == 200).then(|| parse(&b))
        };
        let how = |id: &str| state(id).and_then(|s| s.get("how").and_then(Value::as_str).map(str::to_string));
        let running = |id: &str| state(id).is_some_and(|s| s.get("state").and_then(Value::as_str) == Some("running"));
        let steps = || parse(&get(addr, "/stats").1).get("steps").and_then(Value::as_u64).unwrap_or(0);
        let in_flight = || get(addr, "/metrics").1.contains("\nglyd_requests_in_flight 1\n");
        // (what it rests on: a reply that is not streamed, whose client goes while its tokens come, is cancelled)
        send_and_leave(addr, "/v1/completions", r#"{"prompt": "w1", "max_tokens": 300, "request_id": "plain"}"#, "p0", || {
            until("the reply runs", || running("cmpl-plain"))
        });
        until("the reply ends cancelled", || how("cmpl-plain").as_deref() == Some("cancelled"));
        // (three instances of 300 tokens at 20 ms a step: eighteen seconds were they run)
        let three = r#"{"instances": [{"prompt": "w1 w2", "max_tokens": 300}, {"prompt": "w3", "max_tokens": 300}, {"prompt": "w4", "max_tokens": 300}]}"#;
        send_and_leave(addr, "/predict", three, "p1", || until("the first instance runs", || running("cmpl-vertex-p1-0")));
        until("the first instance ends cancelled", || how("cmpl-vertex-p1-0").as_deref() == Some("cancelled"));
        let at = steps();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(steps(), at, "the steps stop with the client");
        assert!(state("cmpl-vertex-p1-1").is_none(), "no later instance ran");
        until("its place in flight is given back", || !in_flight());
        // KServe's texts the same
        let texts = r#"{"inputs": [{"name": "text_input", "datatype": "BYTES", "shape": [2], "data": ["w1", "w2"]}], "parameters": {"max_tokens": 300}}"#;
        send_and_leave(addr, "/v2/models/fake/infer", texts, "p2", || until("the first text runs", || running("cmpl-kserve-p2-0")));
        until("the first text ends cancelled", || how("cmpl-kserve-p2-0").as_deref() == Some("cancelled"));
        assert!(state("cmpl-kserve-p2-1").is_none(), "no later text ran");
        // a cancel by an instance's id reaches it; the request goes on to the next and answers
        let two = r#"{"instances": [{"prompt": "w1", "max_tokens": 300}, {"prompt": "w2", "max_tokens": 2}]}"#;
        let asked = std::thread::spawn(move || {
            send(
                addr,
                "POST",
                "/predict",
                &[("Host", "x"), ("X-Request-Id", "p3"), ("Content-Type", "application/json"), ("Content-Length", &two.len().to_string())],
                two,
            )
        });
        until("the first instance runs", || running("cmpl-vertex-p3-0"));
        let (st, _) = send(addr, "POST", "/v1/glyd/requests/cmpl-vertex-p3-0/cancel", &[("Host", "x"), ("Content-Length", "0")], "");
        assert_eq!(st, 200);
        let (st, b) = asked.join().unwrap();
        assert_eq!((st, how("cmpl-vertex-p3-0").as_deref(), how("cmpl-vertex-p3-1").as_deref()), (200, Some("cancelled"), Some("finished")), "{b}");
    }
}
