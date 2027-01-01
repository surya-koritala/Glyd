//! The routes managed platforms call (#593). SageMaker's, `POST /invocations` (a chat, a completion or an embedding, told apart by its body) and `GET /ping`,
//! and KServe's v2 health and server metadata (`/v2/health/live`, `/v2/health/ready`, `/v2`) are on always, as before. Beside them, on only where
//! `--platform-routes` names the platform, or for Vertex where its environment says the server runs there (`AIP_PREDICT_ROUTE`), so that with neither the
//! route table is as before:
//!
//! - Vertex AI (a custom container): its prediction route, at `AIP_PREDICT_ROUTE` (`/predict` where the flag alone turns it on; TGI's `/vertex` and
//!   SGLang's `/vertex_generate` too), takes `{"instances": [...], "parameters": {...}}` and answers `{"predictions": [...]}`: each instance a chat
//!   (`messages`), a completion (`prompt`, or TGI's `inputs` with its `parameters`) or a string (a prompt), with the request's `parameters` beside its own
//!   fields, answered as its route answers it (its prediction the chat or completion object); its health route, at `AIP_HEALTH_ROUTE` (`/health` where
//!   not set), answers as `/ready` does.
//! - KServe's v2 protocol (the Open Inference Protocol, as Triton and KServe's runtimes serve it) for the model served: its metadata
//!   (`GET /v2/models/NAME`), its readiness (`GET /v2/models/NAME/ready`: 200, or 400 while it loads or drains, the body empty as the protocol has it), and an
//!   inference of text (`POST /v2/models/NAME/infer`; each with `/versions/V` before its last part too): the texts of its `BYTES` input (`text_input`, or
//!   its one input of that type) each a completion, its other inputs of one value (`max_tokens`, `temperature`, ...: Triton's TensorRT-LLM backend's names)
//!   and its `parameters` the completion's fields; the texts written are the output `text_output` (or the one output the request names), `BYTES`, one a
//!   text. Another model's name is 404.
//!
//! The port each platform sets is the one the server listens on where `--port` is not given (`Platforms::port`, read by `cli::listen_after`): Vertex's `AIP_HTTP_PORT`,
//! SageMaker's `SAGEMAKER_BIND_TO_PORT` (which it sets for a container of a multi-container endpoint; set, it is the port wherever the server runs), KServe's
//! `PORT` (the one Knative gives a container, which KServe's serverless mode runs it under); where a platform is named and its variable is not set, 8080, which all
//! three send to.
//!
//! Each instance and each text is run by its route's own handler, one after another, at most `MOST` in one request (more is 400), so a request's refusals,
//! and its sampling are that route's. The request is one for a reply everywhere the API's are (`server::generates`: the bounds of the queue and of what is
//! in flight, an embedding model's refusal), and before each instance the bounds are read again, the server's drain and the client's leaving looked at: a
//! request of many instances is held to the bounds as many requests one after another are, and stops where its client has gone (the instance that runs
//! is cancelled as any request whose client goes is). Each instance runs as the request `PLATFORM-ID-K` (`request_id`: the request's id, as its
//! X-Request-Id says it, and the instance's place), which `/v1/glyd/requests/.../cancel` and the cancel of every request reach. None of the three platforms
//! has run it: the tests send the requests as each platform's documents and SDKs shape them.

use super::*;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Mutex;

/// The most instances of a Vertex prediction, and texts of a KServe inference, one request runs.
pub const MOST: usize = 64;

/// The most choices (`n`, `best_of`) one instance may ask for on these routes, and in all the instances of one request (what one API request may make:
/// `server::MAX_CHOICES`).
pub const CHOICES_AN_INSTANCE: usize = 4;

/// The most bytes one request's answers may hold (`--platform-answer-bytes`; 32 MiB where not given): the bytes the instances make are counted as each
/// piece is made (each token's text, its log-probabilities and ids, as the handler writes them) and as each answer is written (`Spend`), and the request is
/// stopped where they pass it. Before any instance runs, a request whose answers could pass it (`answer_bound`, an estimate) is refused at once.
pub const ANSWER_BYTES: usize = 32 << 20;

/// The most bytes a Vertex prediction's `parameters`, or a KServe inference's fields beside its texts, may be as JSON (413 past it): they go into every
/// instance's request, one at a time.
pub const PARAMETERS_BYTES: usize = 64 << 10;

/// The bytes a JSON value holds in memory, as the reader makes it: each value's own place, and each string's, list's and object's storage.
fn heap_of(v: &Value) -> usize {
    let own = std::mem::size_of::<Value>();
    own + match v {
        Value::String(s) => s.capacity(),
        Value::Array(l) => l.capacity() * own + l.iter().map(|x| heap_of(x) - own).sum::<usize>(),
        Value::Object(f) => f.capacity() * std::mem::size_of::<(String, Value)>() + f.iter().map(|(k, x)| k.capacity() + heap_of(x) - own).sum::<usize>(),
        _ => 0,
    }
}

/// What a platform request holds beside its body as it came (its parsed form, the request it makes of the instance that runs), counted in its address's
/// share of bodies, the one `--max-body-bytes-per-address` bounds (`conns::Conns::hold`): 429 where the share has no room.
fn hold(req: &Req, n: usize) -> std::result::Result<Holding, (u16, String)> {
    let held = super::conns::process().hold(req.caller(), n).ok_or_else(|| {
        (429, "this address's requests hold their share of bodies (--max-body-bytes-per-address): wait for one to end, or send a smaller one".to_string())
    })?;
    #[cfg(test)]
    HELD_NOW.with(|h| {
        let mut h = h.borrow_mut();
        h.0 += n;
        h.1 = h.1.max(h.0);
    });
    Ok(Holding { _held: held, n })
}

/// Bytes `hold` counted, given back as it is dropped.
struct Holding {
    _held: super::conns::Held,
    #[cfg_attr(not(test), allow(dead_code))]
    n: usize,
}

#[cfg(test)]
impl Drop for Holding {
    fn drop(&mut self) {
        HELD_NOW.with(|h| h.borrow_mut().0 -= self.n);
    }
}

/// (a test's record of a prediction, by its X-Request-Id, as it ends: the most its instances' requests made at once, and the most it held beside its body)
#[cfg(test)]
struct Record(Option<String>);

#[cfg(test)]
impl Drop for Record {
    fn drop(&mut self) {
        if let Some(rid) = self.0.take() {
            let (built, held) = (BUILT_NOW.with(|b| b.borrow().1), HELD_NOW.with(|h| h.borrow().1));
            tests::BUILT.lock().unwrap_or_else(|e| e.into_inner()).push((rid, built, held));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// (a test's record of what this thread's platform request holds beside its body: now, and the most; and the instances' requests made at once: now, the most)
    static HELD_NOW: std::cell::RefCell<(usize, usize)> = const { std::cell::RefCell::new((0, 0)) };
    static BUILT_NOW: std::cell::RefCell<(usize, usize)> = const { std::cell::RefCell::new((0, 0)) };
}

/// The bytes of answers one client's platform requests may hold at once, and all of them: so many requests' budgets.
pub const CLIENT_BUDGETS: usize = 4;
pub const ALL_BUDGETS: usize = 16;

/// What `answer_bound` counts: an answer's own fields (its id, its usage...), a choice's, a token's text, and each log-probability listed for a token.
const ANSWER_ENVELOPE: usize = 1024;
const CHOICE_ENVELOPE: usize = 256;
const TOKEN_BYTES: usize = 32;
const LOGPROB_BYTES: usize = 96;

/// Which platforms' routes are on beyond the ones always on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Platforms {
    /// Vertex AI's prediction route and health route.
    pub vertex: Option<(String, String)>,
    /// KServe v2's model routes.
    pub kserve: bool,
    /// SageMaker named in `--platform-routes` (its routes are on always: it gives the port, `Platforms::port`).
    pub sagemaker: bool,
    /// The most bytes one request's answers may hold (`--platform-answer-bytes`): `ANSWER_BYTES` where None.
    pub answer_bytes: Option<usize>,
    /// A test's word that the early estimate is not made (`answer_bound`), so that what stops a request is the count of the bytes made alone.
    #[cfg(test)]
    pub no_estimate: bool,
}

impl Platforms {
    /// The most bytes one request's answers may hold.
    pub fn answer_budget(&self) -> usize {
        self.answer_bytes.unwrap_or(ANSWER_BYTES)
    }
}

/// The bytes of answers the platforms' requests hold now: in all, and by client (its address, an IPv6 one by its /64: `client_of`).
#[derive(Debug, Default)]
pub struct Held(Mutex<(usize, HashMap<IpAddr, usize>)>);

/// A client as the share of answer bytes counts it: its address as the listener's shares read it (`conns::address_of`: an IPv4-mapped IPv6 address by its
/// IPv4 form, an IPv6 one by the operator's prefix, a /64 unless said). The server's one key, where it has one, is every caller's, so its share is the
/// whole: the address is the share that tells callers apart.
fn client_of(peer: Option<IpAddr>) -> IpAddr {
    peer.map_or(IpAddr::from([0, 0, 0, 0]), super::conns::address_of)
}

/// What one platform request's answers hold, counted as they are made: against its budget, its client's share (`CLIENT_BUDGETS` budgets) and all
/// requests' (`ALL_BUDGETS`), the bytes given back when it ends. Past one of them it is `over`: the status and why, and the request is stopped.
struct Spend<'a> {
    held: &'a Held,
    budget: usize,
    client: IpAddr,
    used: usize,
    over: Option<(u16, String)>,
    /// (a test's record of it: the most it held, the bytes it was asked to take, the largest piece, the pieces; and the tokens the test's model had made
    /// when it was refused)
    #[cfg(test)]
    seen: (usize, usize, usize, usize),
    #[cfg(test)]
    made_at_refusal: Option<usize>,
}

impl<'a> Spend<'a> {
    fn new(held: &'a Held, budget: usize, peer: Option<IpAddr>) -> Spend<'a> {
        Spend {
            held,
            budget,
            client: client_of(peer),
            used: 0,
            over: None,
            #[cfg(test)]
            seen: (0, 0, 0, 0),
            #[cfg(test)]
            made_at_refusal: None,
        }
    }

    /// `n` more bytes held: false, and `over` said, where they would pass the request's budget, its client's share or all requests'.
    fn take(&mut self, n: usize) -> bool {
        #[cfg(test)]
        {
            self.seen = (self.seen.0, self.seen.1 + n, self.seen.2.max(n), self.seen.3 + 1);
        }
        if self.over.is_some() {
            return false;
        }
        let budget = self.budget;
        let mut h = self.held.0.lock().unwrap_or_else(|e| e.into_inner());
        let mine = h.1.get(&self.client).copied().unwrap_or(0);
        self.over = if self.used.saturating_add(n) > budget {
            Some((
                400,
                format!("the answers passed {budget} bytes, the most one request's may hold (--platform-answer-bytes): ask for fewer instances, choices, tokens or log-probabilities"),
            ))
        } else if mine.saturating_add(n) > CLIENT_BUDGETS.saturating_mul(budget) {
            Some((429, format!("this client's requests hold {mine} bytes of answers, its share of {} (--platform-answer-bytes times {CLIENT_BUDGETS}): wait for one to end", CLIENT_BUDGETS.saturating_mul(budget))))
        } else if h.0.saturating_add(n) > ALL_BUDGETS.saturating_mul(budget) {
            Some((503, format!("the platforms' requests hold {} bytes of answers, all the server holds for them: try again when one has ended", h.0)))
        } else {
            None
        };
        if self.over.is_some() {
            #[cfg(test)]
            {
                let rid = SEEN_AS.with(|n| n.borrow().clone());
                self.made_at_refusal =
                    rid.and_then(|rid| tests::MADE.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|x| x.0 == rid).map(|x| x.1.load(Ordering::Relaxed)));
            }
            return false;
        }
        self.used += n;
        h.0 += n;
        *h.1.entry(self.client).or_insert(0) += n;
        #[cfg(test)]
        {
            self.seen.0 = self.seen.0.max(self.used);
        }
        true
    }

    /// The bytes it may still take: what is left of its budget, of its client's share and of all requests'.
    fn left(&self) -> usize {
        let h = self.held.0.lock().unwrap_or_else(|e| e.into_inner());
        let mine = h.1.get(&self.client).copied().unwrap_or(0);
        let budget = self.budget;
        budget
            .saturating_sub(self.used)
            .min(CLIENT_BUDGETS.saturating_mul(budget).saturating_sub(mine))
            .min(ALL_BUDGETS.saturating_mul(budget).saturating_sub(h.0))
    }

    /// `n` of the bytes held given back.
    fn give(&mut self, n: usize) {
        let n = n.min(self.used);
        self.used -= n;
        let mut h = self.held.0.lock().unwrap_or_else(|e| e.into_inner());
        h.0 = h.0.saturating_sub(n);
        if let Some(m) = h.1.get_mut(&self.client) {
            *m = m.saturating_sub(n);
            if *m == 0 {
                h.1.remove(&self.client);
            }
        }
    }
}

impl Drop for Spend<'_> {
    fn drop(&mut self) {
        self.give(self.used);
        #[cfg(test)]
        if let Some(name) = SEEN_AS.with(|n| n.borrow_mut().take()) {
            tests::SEEN.lock().unwrap_or_else(|e| e.into_inner()).push((name, self.budget, self.seen, self.over.clone(), self.made_at_refusal));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// (a test's name for the request whose `Spend` this thread records: its X-Request-Id)
    static SEEN_AS: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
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
                // (its routes are on always: naming it says the server runs there, and so its port)
                "sagemaker" => p.sagemaker = true,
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

    /// The port the platforms' environment gives the server (`env`), where `--port` is not given: Vertex's `AIP_HTTP_PORT` where its routes are on, SageMaker's
    /// `SAGEMAKER_BIND_TO_PORT` wherever it is set (the platform alone sets it), KServe's `PORT` where its routes are on (Knative's variable, which KServe's serverless
    /// mode sets); the first of them in this order that is set. Where a platform is on or named and none of them is set, `DEFAULT_PORT` (8080: the port Vertex, SageMaker
    /// and KServe send to); where none is, None (the server's own port). Err: a variable that is not a port, in words.
    pub fn port(&self, env: &dyn Fn(&str) -> Option<String>) -> std::result::Result<Option<u16>, String> {
        let names = [(self.vertex.is_some(), "AIP_HTTP_PORT"), (true, "SAGEMAKER_BIND_TO_PORT"), (self.kserve, "PORT")];
        for (_, name) in names.iter().filter(|(on, _)| *on) {
            if let Some(v) = env(name) {
                return v
                    .trim()
                    .parse::<u16>()
                    .ok()
                    .filter(|&p| p > 0)
                    .map(Some)
                    .ok_or_else(|| format!("{name}={v}: not a port (the platform names the one the container listens on, 1 to 65535)"));
            }
        }
        Ok((self.vertex.is_some() || self.kserve || self.sagemaker).then_some(DEFAULT_PORT))
    }
}

/// The port Vertex AI, SageMaker and KServe send a container's requests to where the platform's environment names none.
pub const DEFAULT_PORT: u16 = 8080;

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

/// What a handler writes, kept: the answer of one instance's request, its bytes counted against the request's budget (`Spend`) as each piece of it is made
/// (`take`: before it is written, so that a request is stopped within a token of passing it) and as it is written; and the platform's client, whose
/// leaving is the instance's (`gone`). A request past its budget is `gone` too: its instance is cancelled as any request whose client goes is, and writes
/// nothing more.
struct Captured<'a, 'b> {
    out: Vec<u8>,
    client: &'a mut dyn Conn,
    spend: &'a mut Spend<'b>,
    /// The bytes taken for pieces not yet written: given back as the answer is written, its own bytes counted then.
    making: usize,
}

impl std::io::Write for Captured<'_, '_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.client.gone() {
            return Err(std::io::ErrorKind::BrokenPipe.into());
        }
        let made = std::mem::take(&mut self.making);
        self.spend.give(made);
        if !self.spend.take(b.len()) {
            return Err(std::io::Error::other("past the answer's budget"));
        }
        self.out.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl crate::conn::Conn for Captured<'_, '_> {
    fn gone(&self) -> bool {
        self.spend.over.is_some() || self.client.gone()
    }
    fn counts(&self) -> bool {
        true
    }
    fn take(&mut self, n: usize) -> bool {
        let ok = self.spend.take(n);
        if ok {
            self.making += n;
        }
        ok
    }
    fn left(&self) -> Option<usize> {
        Some(if self.spend.over.is_some() { 0 } else { self.spend.left() })
    }
    fn why_gone(&self) -> &'static str {
        if self.spend.over.is_some() {
            "answer budget"
        } else {
            "client gone"
        }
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
#[allow(clippy::too_many_arguments)]
fn run_one(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, spend: &mut Spend, req: &Req, path: &str, body: Value, name: &str) -> (u16, String) {
    let body = match body {
        Value::Object(mut f) => {
            f.retain(|(k, _)| k != "request_id");
            f.push(("request_id".into(), Value::from(name)));
            Value::Object(f)
        }
        other => other,
    };
    // (made as a request read from a connection is, so that whatever a request carries beside these, it carries here as a read one would)
    let body = json::to_compact(&body).into_bytes();
    let head = Head {
        method: "POST".into(),
        path: path.into(),
        len: body.len(),
        chunked: false,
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
        scope: None,
        range: None,
    };
    let mut one = req_of(head, body);
    (one.received, one.peer, one.client, one.most) = (req.received, req.peer, req.client, req.most);
    let mut out = Captured { out: Vec::new(), client: s, spend, making: 0 };
    handle_completion(sh, tx, &mut out, &one, path == "/v1/chat/completions");
    let made = std::mem::take(&mut out.making);
    out.spend.give(made);
    // (the answer kept as the bytes the handler wrote, not read into values and not copied: what a prediction holds of each instance until the last has
    // run; its head given back)
    let mut text = String::from_utf8(std::mem::take(&mut out.out)).unwrap_or_default();
    let Some(at) = text.find("\r\n\r\n") else {
        out.spend.give(text.len());
        return (500, String::new());
    };
    let status = text[..at].split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(500);
    text.drain(..at + 4);
    out.spend.give(at + 4);
    (status, text)
}

/// What one instance's answers may come to at most, in bytes (`ANSWER_BYTES`), and its choices, read from the request as the route's handler reads it
/// (`handle_completion`: the same checks, `request_with`, `api_of` and `prompts_of`, so that what is bounded is what runs; a field it would refuse, a
/// float, a string or a negative where it takes none, is refused here, never taken for a default): each prompt (a list of prompts is that many) times its
/// choices (`n`) times, for each, its own fields and its most tokens (`max_tokens`; the route's default where it says none: 16 for a completion, the
/// context for a chat) at `TOKEN_BYTES` and `LOGPROB_BYTES` more for each log-probability listed (`logprobs`, `top_logprobs`, and the tokens
/// `logprob_token_ids` names), and the answer's own fields once; the prompt's text where it
/// is echoed, and its tokens' log-probabilities where they are asked (`prompt_logprobs`, or `echo` with `logprobs`). Saturating: a product past `usize`
/// is past the bound. Err: what the handler would refuse, or more choices than `CHOICES_AN_INSTANCE`.
fn answer_bound(sh: &Shared, path: &str, body: &Value) -> std::result::Result<(usize, usize), String> {
    let chat = path == "/v1/chat/completions";
    if let Some(why) = unsupported(body).or_else(|| invalid(body, chat, sh.vocab)) {
        return Err(why);
    }
    let mut r = request_with(body, sh.window, &sh.defaults, &sh.operator.for_template(sh.chat.as_ref()));
    if !chat && int_field(body, "max_tokens").ok().flatten().is_none() {
        r.max_new = 16;
    }
    let api = api_of(body, chat, sh.vocab)?;
    // (the prompt's log-probabilities are made as its prompt is read and held where the handler does not see them come: not counted as they are made,
    // so not answered here)
    if api.prompt_logprobs.is_some() {
        return Err("prompt_logprobs (and echo with logprobs) are not answered on the managed platforms' routes: ask the API's own route for them".into());
    }
    let prompts = prompts_of(sh, body, chat, &api, &r).map_err(|e| e.to_string())?;
    let choices = prompts.len().saturating_mul(api.n);
    if choices > CHOICES_AN_INSTANCE {
        return Err(format!("{choices} choices (its prompts times n), more than the {CHOICES_AN_INSTANCE} an instance may ask for on this route"));
    }
    let listed = |k: usize| TOKEN_BYTES.saturating_add(LOGPROB_BYTES.saturating_mul(k));
    let per_token = api.logprobs.map_or(TOKEN_BYTES, |k| listed(k.saturating_add(1).saturating_add(api.logprob_ids.len())));
    let mut bytes = ANSWER_ENVELOPE;
    for p in &prompts {
        let mut one = CHOICE_ENVELOPE.saturating_add(r.max_new.min(sh.window).saturating_mul(per_token));
        if api.echo {
            one = one.saturating_add(p.text.len());
        }
        bytes = bytes.saturating_add(one.saturating_mul(api.n));
    }
    Ok((choices, bytes))
}

/// The base of the names of a request's instances: its own X-Request-Id where it sent one (a client's own name), else 128 random bits, which no other
/// client can know before the request runs (the server's count of requests is no part of it).
fn instance_base(req: &Req) -> String {
    req.request_id.clone().unwrap_or_else(|| crate::service::random_hex(16))
}

/// The name of instance `k` of a request of `platform` (`vertex`, `kserve`) whose instances' base is `base` (`instance_base`).
fn instance_name(platform: &str, base: &str, k: usize) -> String {
    format!("{platform}-{base}-{k}")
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
pub(super) fn vertex_predict(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let fail = |s: &mut dyn Conn, code: u16, why: &str| respond_with(s, code, "application/json", cors, error_body(why, code).as_bytes());
    let v = match json_body(req).map(|b| super::read_json(req, b)) {
        Ok(Some(v @ Value::Object(_))) => v,
        Ok(_) => return fail(s, 400, "the body is not a JSON object"),
        Err((code, why)) => return fail(s, code, &why),
    };
    #[cfg(test)]
    let _record = {
        HELD_NOW.with(|h| *h.borrow_mut() = (0, 0));
        BUILT_NOW.with(|h| *h.borrow_mut() = (0, 0));
        Record(req.request_id.clone())
    };
    // (the request as read, held until it has been answered: counted in its address's share of bodies with the body it came as)
    let _read = match hold(req, heap_of(&v)) {
        Ok(h) => h,
        Err((code, why)) => return fail(s, code, &why),
    };
    let Some(list) = v.get("instances").and_then(Value::as_array).filter(|l| !l.is_empty()) else {
        return fail(s, 400, "instances: a list of one or more instances is required");
    };
    if list.len() > MOST {
        return fail(s, 400, &format!("{} instances, more than the {MOST} one prediction runs", list.len()));
    }
    // (the parameters, bounded, and kept once: each instance's request is made of them as it is about to run, and let go of once it has)
    let parameters = v.get("parameters").filter(|p| matches!(p, Value::Object(_)));
    if let Some(n) = parameters.map(|p| json::to_compact(p).len()).filter(|&n| n > PARAMETERS_BYTES) {
        return fail(s, 413, &format!("parameters: {n} bytes, more than the {PARAMETERS_BYTES} a prediction's parameters may be"));
    }
    let mut predictions: Vec<String> = Vec::with_capacity(list.len());
    // (what the answers may come to, counted before any instance runs, each instance's request made, read and let go of in turn: refused at the start where
    // it could pass the bound)
    let (mut choices, mut bytes) = (0usize, 0usize);
    for (k, i) in list.iter().enumerate() {
        match instance(i, parameters).and_then(|(path, body)| answer_bound(sh, path, &body)) {
            Ok((c, b)) => (choices, bytes) = (choices + c, bytes.saturating_add(b)),
            Err(why) => return fail(s, 400, &format!("instance {k}: {why}")),
        }
    }
    if choices > MAX_CHOICES {
        return fail(s, 400, &format!("{choices} choices in all, more than the {MAX_CHOICES} one request may make"));
    }
    let (budget, estimate) = platform_budget(sh);
    if estimate && bytes > budget {
        return fail(
            s,
            400,
            &format!("the answers could come to {bytes} bytes (each instance's choices times its most tokens), more than the {budget} one request's may hold (--platform-answer-bytes): ask for fewer instances, choices, tokens or log-probabilities"),
        );
    }
    // (the bytes the answers hold, counted as they are made, against the request's budget and its client's share: past either, it stops and answers
    // nothing of them; a prediction is one object of every instance's answer, so they are held until the last has run, and the budget bounds them)
    #[cfg(test)]
    SEEN_AS.with(|n| *n.borrow_mut() = req.request_id.clone());
    let mut spend = Spend::new(&sh.rt.platform_held, budget, req.caller());
    let base = instance_base(req);
    for (k, i) in list.iter().enumerate() {
        match may_run(sh, s, req) {
            Some(Stop::Gone) => return,
            Some(Stop::Refused(code, why)) => return fail(s, code, &why),
            None => {}
        }
        // (this instance's request, made now: what it holds while it runs, as a value and as the request it is sent as and read from, counted)
        let Ok((path, body)) = instance(i, parameters) else { return fail(s, 400, &format!("instance {k}: not an instance")) };
        let made = match hold(req, 2 * heap_of(&body) + json::to_compact(&body).len()) {
            Ok(h) => h,
            Err((code, why)) => return fail(s, code, &why),
        };
        #[cfg(test)]
        BUILT_NOW.with(|b| {
            let mut b = b.borrow_mut();
            b.0 += 1;
            b.1 = b.1.max(b.0);
        });
        let (status, answer) = run_one(sh, tx, s, &mut spend, req, path, body, &instance_name("vertex", &base, k));
        drop(made);
        #[cfg(test)]
        BUILT_NOW.with(|b| b.borrow_mut().0 -= 1);
        if let Some((code, why)) = spend.over.clone() {
            drop((predictions, answer));
            return fail(s, code, &why);
        }
        if s.gone() {
            return;
        }
        if status != 200 {
            return respond_with(s, status, "application/json", cors, answer.as_bytes());
        }
        predictions.push(answer);
    }
    // (the answers joined as the bytes they are, each let go of as it is put in; what the answer adds of its own counted before it is built)
    if !spend.take(predictions.len() + 16) {
        let (code, why) = spend.over.clone().unwrap_or_default();
        drop(predictions);
        return fail(s, code, &why);
    }
    let mut body = String::with_capacity(predictions.iter().map(String::len).sum::<usize>() + predictions.len() + 16);
    body.push_str("{\"predictions\":[");
    for (k, p) in predictions.drain(..).enumerate() {
        if k > 0 {
            body.push(',');
        }
        body.push_str(&p);
    }
    body.push_str("]}");
    respond_with(s, 200, "application/json", cors, body.as_bytes())
}

/// The budget of a platform request's answers (`Platforms::answer_budget`), and whether the early estimate is made (always, but where a test turns it off).
fn platform_budget(sh: &Shared) -> (usize, bool) {
    let p = sh.rt.platforms.get();
    let budget = p.map_or(ANSWER_BYTES, Platforms::answer_budget);
    #[cfg(test)]
    return (budget, !p.is_some_and(|p| p.no_estimate));
    #[cfg(not(test))]
    (budget, true)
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
    let v = match json_body(req).map(|b| super::read_json(req, b)) {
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
    // (the request as read and its texts, held until it has been answered: counted in its address's share of bodies; the fields beside the texts,
    // bounded, go into each text's request as it is about to run)
    let _read = match hold(req, heap_of(&v) + texts.iter().map(heap_of).sum::<usize>()) {
        Ok(h) => h,
        Err((code, why)) => return fail(s, code, &why),
    };
    let n = json::to_compact(&Value::Object(fields.clone())).len();
    if n > PARAMETERS_BYTES {
        return fail(s, 413, &format!("the fields beside the texts: {n} bytes, more than the {PARAMETERS_BYTES} an inference's may be"));
    }
    // (what the texts written may come to, counted before any runs, as a prediction's are)
    let mut all = 0usize;
    for t in &texts {
        let mut body = fields.clone();
        body.push(("prompt".into(), t.clone()));
        match answer_bound(sh, "/v1/completions", &Value::Object(body)) {
            Ok((_, b)) => all = all.saturating_add(b),
            Err(why) => return fail(s, 400, &why),
        }
    }
    let (budget, estimate) = platform_budget(sh);
    if estimate && all > budget {
        return fail(
            s,
            400,
            &format!("the texts written could come to {all} bytes, more than the {budget} one request's may hold (--platform-answer-bytes): ask for fewer texts or tokens"),
        );
    }
    // (the bytes held counted as they are made, as a prediction's are; of each completion only its text is kept, the rest given back)
    #[cfg(test)]
    SEEN_AS.with(|n| *n.borrow_mut() = req.request_id.clone());
    let mut spend = Spend::new(&sh.rt.platform_held, budget, req.caller());
    let base = instance_base(req);
    let mut out = Vec::with_capacity(texts.len());
    for (k, t) in texts.iter().enumerate() {
        match may_run(sh, s, req) {
            Some(Stop::Gone) => return,
            Some(Stop::Refused(code, why)) => return fail(s, code, &why),
            None => {}
        }
        let mut body = fields.clone();
        body.push(("prompt".into(), t.clone()));
        let body = Value::Object(body);
        let made = match hold(req, 2 * heap_of(&body) + json::to_compact(&body).len()) {
            Ok(h) => h,
            Err((code, why)) => return fail(s, code, &why),
        };
        let (status, written) = run_one(sh, tx, s, &mut spend, req, "/v1/completions", body, &instance_name("kserve", &base, k));
        drop(made);
        if let Some((code, why)) = spend.over.clone() {
            return fail(s, code, &why);
        }
        let answer = json::parse(&written).unwrap_or(Value::Null);
        if s.gone() {
            return;
        }
        if status != 200 {
            let why = answer.get("error").and_then(|e| e.get("message")).and_then(Value::as_str).unwrap_or("the completion failed");
            return fail(s, status, why);
        }
        // (of each completion, its text as the answer writes it: the escaped string, one copy at its own size, the rest of what was written given back)
        let text = answer
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("text"))
            .and_then(Value::as_str)
            .map_or_else(|| "\"\"".to_string(), jstr);
        drop(answer);
        spend.give(written.len().saturating_sub(text.len()));
        drop(written);
        out.push(text);
    }
    let output =
        v.get("outputs").and_then(Value::as_array).and_then(|o| o.first()).and_then(|o| o.get("name")).and_then(Value::as_str).unwrap_or("text_output");
    let n = out.len();
    let head = format!(
        "{{\"model_name\":{},\"model_version\":{},\"id\":{},\"parameters\":{{}},\"outputs\":[{{\"name\":{},\"datatype\":\"BYTES\",\"shape\":[{n}],\"data\":[",
        jstr(name),
        version.map_or("null".to_string(), jstr),
        v.get("id").map_or_else(|| jstr(&id.to_string()), json::to_compact),
        jstr(output)
    );
    let tail = "]}]}";
    // (what the answer adds of its own counted before it is built; the texts moved into it, each let go of as it is put in)
    if !spend.take(head.len() + n + tail.len()) {
        let (code, why) = spend.over.clone().unwrap_or_default();
        drop(out);
        return fail(s, code, &why);
    }
    let mut body = String::with_capacity(head.len() + out.iter().map(String::len).sum::<usize>() + n + tail.len());
    body.push_str(&head);
    for (k, t) in out.drain(..).enumerate() {
        if k > 0 {
            body.push(',');
        }
        body.push_str(&t);
    }
    body.push_str(tail);
    respond_with(s, 200, "application/json", cors, body.as_bytes())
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
        assert_eq!((none.route("POST", "/vertex"), none.route("GET", "/v2/models/m"), none.port(&env(VERTEX))), (None, None, Ok(None)));
        let v = Platforms::of(None, &env(VERTEX)).unwrap();
        assert_eq!(v.vertex, Some(("/v1/endpoints/123/deployedModels/456:predict".into(), "/v1/endpoints/123/deployedModels/456".into())));
        assert_eq!(
            (v.route("POST", "/v1/endpoints/123/deployedModels/456:predict"), v.route("GET", "/v1/endpoints/123/deployedModels/456")),
            (Some(Route::VertexPredict), Some(Route::VertexHealth))
        );
        assert_eq!((v.port(&env(VERTEX)), v.kserve, v.route("GET", "/v2/models/m")), (Ok(Some(8080)), false, None));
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

    /// The port each platform sets (`Platforms::port`): Vertex's `AIP_HTTP_PORT` where its routes are on, SageMaker's `SAGEMAKER_BIND_TO_PORT` wherever it is set, KServe's
    /// `PORT` where its routes are on; 8080 where a platform is named and sets none; none (the server's own port) where none is on; a value that is no port is refused,
    /// naming the variable.
    #[test]
    fn each_platform_gives_the_port_the_server_listens_on() {
        let sm = |flag: &str| Platforms::of(Some(flag), &env(&[])).unwrap();
        let none = Platforms::default();
        let pairs: [&'static [(&'static str, &'static str)]; 4] =
            [&[], &[("SAGEMAKER_BIND_TO_PORT", "8081")], &[("AIP_HTTP_PORT", "8082")], &[("PORT", "8083")]];
        // (nothing named: SageMaker's variable alone is read, the platform's own, wherever the server runs; the others are not)
        assert_eq!(pairs.map(|e| none.port(&env(e))), [Ok(None), Ok(Some(8081)), Ok(None), Ok(None)]);
        // SageMaker named: its variable, else 8080
        assert_eq!(pairs.map(|e| sm("sagemaker").port(&env(e))), [Ok(Some(8080)), Ok(Some(8081)), Ok(Some(8080)), Ok(Some(8080))]);
        // Vertex: AIP_HTTP_PORT (its environment says it runs there), else 8080 where the flag names it
        let v = Platforms::of(None, &env(VERTEX)).unwrap();
        assert_eq!(v.port(&env(&[("AIP_HTTP_PORT", "9000"), ("AIP_PREDICT_ROUTE", "/predict")])), Ok(Some(9000)));
        assert_eq!(pairs.map(|e| sm("vertex").port(&env(e))), [Ok(Some(8080)), Ok(Some(8081)), Ok(Some(8082)), Ok(Some(8080))]);
        // KServe: PORT, else 8080
        assert_eq!(pairs.map(|e| sm("kserve").port(&env(e))), [Ok(Some(8080)), Ok(Some(8081)), Ok(Some(8080)), Ok(Some(8083))]);
        // a value that is no port: refused, in the variable's name
        for (name, bad) in [("PORT", "0"), ("PORT", "http"), ("PORT", "70000"), ("PORT", ""), ("SAGEMAKER_BIND_TO_PORT", "-1")] {
            let e: &'static [(&'static str, &'static str)] = Box::leak(vec![(name, bad)].into_boxed_slice());
            let p = if name == "PORT" { sm("kserve") } else { none.clone() };
            let err = p.port(&env(e)).unwrap_err();
            assert!(err.contains(&format!("{name}={bad}")) && err.contains("not a port"), "{err}");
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

    /// `serve_with` with its own count of the requests in flight (`ops::Life`), which no other test's server shares: what its requests hold of it is read
    /// apart from the tests that run beside it.
    fn serve_with_life(p: Platforms, delay: u64) -> (std::net::SocketAddr, Arc<crate::ops::Life>) {
        let rt = crate::runtime::context::Context::new();
        let _ = rt.platforms.set(p);
        let life = Arc::new(crate::ops::Life::default());
        let mut f = crate::sched::tests::Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(delay);
        let window = f.store.len() * crate::kv::PAGE;
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let shared = Arc::new(Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: Some(Chat::from_template(&crate::server::tests::qwen3_template()).unwrap()),
            name: "fake".to_string(),
            defaults: Params { temperature: 1.0, ..Params::default() },
            window,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: rt.clone(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let addr = listen_in("127.0.0.1:0", "fake", window, None, false, tx.clone(), Arc::new(AtomicBool::new(false)), life.clone(), rt).unwrap();
        std::thread::spawn(move || work_with(&mut crate::sched::Sched::new(f, 2), shared, &rx, &tx));
        (addr, life)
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
        let (addr, life) = serve_with_life(Platforms::of(Some("vertex,kserve"), &env(&[])).unwrap(), 20);
        let state = |id: &str| -> Option<Value> {
            let (st, b) = get(addr, &format!("/v1/glyd/requests/{id}"));
            (st == 200).then(|| parse(&b))
        };
        let how = |id: &str| state(id).and_then(|s| s.get("how").and_then(Value::as_str).map(str::to_string));
        let running = |id: &str| state(id).is_some_and(|s| s.get("state").and_then(Value::as_str) == Some("running"));
        let steps = || parse(&get(addr, "/stats").1).get("steps").and_then(Value::as_u64).unwrap_or(0);
        // (this server's own count: the process's is every test server's)
        let in_flight = || life.inflight() > 0;
        // (what it rests on: a reply that is not streamed, whose client goes while its tokens come, is cancelled)
        send_and_leave(addr, "/v1/completions", r#"{"prompt": "w1", "max_tokens": 300, "request_id": "plain"}"#, "p0", || {
            until("the reply runs", || running("cmpl-plain"))
        });
        until("the reply ends cancelled", || how("cmpl-plain").as_deref() == Some("cancelled"));
        // (three instances of 300 tokens at 20 ms a step: eighteen seconds were they run)
        let three = r#"{"instances": [{"prompt": "w1 w2", "max_tokens": 300}, {"prompt": "w3", "max_tokens": 300}, {"prompt": "w4", "max_tokens": 300}]}"#;
        send_and_leave(addr, "/predict", three, "p1", || until("the first instance runs", || running("cmpl-vertex-p1-0")));
        until("the first instance ends cancelled", || how("cmpl-vertex-p1-0").as_deref() == Some("cancelled"));
        // (the count read once the scheduler runs no sequence: a step in flight as the cancel was said ends after it, and is not a step past the client's
        // leaving; read before, under load, it counted one step more)
        let none_running = || parse(&get(addr, "/stats").1).get("running").and_then(Value::as_u64) == Some(0);
        until("no sequence runs", none_running);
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

    /// What a prediction's answers may come to is counted before any instance runs, and one that could pass the bound is refused at its start: 64 chats of
    /// 1,000 tokens with 20 log-probabilities each (some 87 MB of answers), more than 4 choices an instance, more than 64 choices in all, and KServe's texts
    /// the same. Before, each ran to its end and every answer was held, read into values, until the last.
    #[test]
    fn a_prediction_whose_answers_could_pass_the_bound_is_refused_before_it_runs() {
        let addr = serve(Platforms::of(Some("vertex,kserve"), &env(&[])).unwrap());
        let chat = r#"{"messages": [{"role": "user", "content": "w1"}], "max_tokens": 1000, "logprobs": true, "top_logprobs": 20}"#;
        let many = format!(r#"{{"instances": [{}]}}"#, vec![chat; MOST].join(","));
        let t = std::time::Instant::now();
        let (st, b) = call(addr, "/predict", &many);
        assert!(st == 400 && b.contains("could come to") && t.elapsed() < std::time::Duration::from_secs(5), "{st} {b}");
        let (st, b) = call(addr, "/predict", r#"{"instances": [{"prompt": "w1", "n": 8, "max_tokens": 2}]}"#);
        assert!(st == 400 && b.contains("more than the 4 an instance"), "{st} {b}");
        let four = r#"{"prompt": "w1", "n": 4, "max_tokens": 1}"#;
        let (st, b) = call(addr, "/predict", &format!(r#"{{"instances": [{}]}}"#, vec![four; 17].join(",")));
        assert!(st == 400 && b.contains("68 choices in all"), "{st} {b}");
        // KServe's texts: each text is a completion of the fields its route reads (not `logprobs`), counted as one; at this context (1,024 tokens) 64 texts
        // of 1,000 tokens are within the bound, and what they write is no more than it
        let texts = format!(
            r#"{{"inputs": [{{"name": "text_input", "datatype": "BYTES", "shape": [{MOST}], "data": [{}]}}], "parameters": {{"max_tokens": 1000, "logprobs": 20}}}}"#,
            vec![r#""w1""#; MOST].join(",")
        );
        let sh = shared();
        let one = parse(r#"{"prompt": "w1", "max_tokens": 1000}"#);
        let bound = MOST * answer_bound(&sh, "/v1/completions", &one).unwrap().1;
        let (st, b) = call(addr, "/v2/models/fake/infer", &texts);
        assert!(st == 200 && b.len() <= bound, "{st}: {} bytes written, {bound} bounded", b.len());
        // (within the bound: answered)
        assert_eq!(call(addr, "/predict", r#"{"instances": [{"prompt": "w1", "n": 2, "max_tokens": 2}]}"#).0, 200);
    }

    /// The names a request's instances run under are its own X-Request-Id, or 128 random bits: never the server's count of requests, which a client can
    /// read from its own replies and take first.
    #[test]
    fn an_instance_is_named_by_no_number_a_client_can_know() {
        let req = |rid: Option<&str>| {
            let head = Head {
                method: "POST".into(),
                path: "/predict".into(),
                len: 0,
                chunked: false,
                expect: false,
                auth: None,
                x_api_key: None,
                host: String::new(),
                origin: String::new(),
                ask_method: None,
                ask_headers: None,
                ctype: String::new(),
                coding: String::new(),
                control: None,
                trace: None,
                tracestate: None,
                request_id: rid.map(str::to_string),
                caller: None,
                scope: None,
                range: None,
            };
            req_of(head, Vec::new())
        };
        let (a, b) = (instance_base(&req(None)), instance_base(&req(None)));
        assert!(a != b && a.len() == 32 && a.bytes().all(|c| c.is_ascii_hexdigit()), "{a} {b}");
        assert_eq!((instance_base(&req(Some("mine"))), instance_name("vertex", "mine", 2)), ("mine".to_string(), "vertex-mine-2".to_string()));
    }

    /// The server's model as the test servers have it (`serve_fake_as`): the same tokenizer, template, context and defaults.
    fn shared() -> Shared {
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: Some(Chat::from_template(&crate::server::tests::qwen3_template()).unwrap()),
            name: "fake".into(),
            defaults: Params { temperature: 1.0, ..Params::default() },
            window: 64 * crate::kv::PAGE,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::new(),
        }
    }

    /// The bound and the handler read a request the same: every number that multiplies an answer (`n`, `max_tokens`, `logprobs`, `top_logprobs`,
    /// `prompt_logprobs`) as an integer, a float, a string, a negative and a huge one, a list of prompts, an echo, and `logprob_token_ids`: where the bound
    /// refuses an instance the prediction is 400, and where it takes it the prediction makes as many choices as it counted and no more bytes than it
    /// bounded. (Before, the bound read `n: 2.0` as 1 and the handler made 2.)
    #[test]
    fn the_answer_bound_reads_a_request_as_its_handler_does() {
        let addr = serve(Platforms::of(Some("vertex"), &env(&[])).unwrap());
        let sh = shared();
        let mut cases: Vec<(&str, String)> = Vec::new();
        for x in ["2", "2.0", "\"2\"", "-1", "1e30"] {
            cases.push(("/v1/completions", format!(r#"{{"prompt": "w1 w2", "n": {x}, "max_tokens": 3}}"#)));
            cases.push(("/v1/completions", format!(r#"{{"prompt": "w1", "max_tokens": {x}}}"#)));
            cases.push(("/v1/completions", format!(r#"{{"prompt": "w1", "max_tokens": 3, "logprobs": {x}}}"#)));
            cases.push(("/v1/completions", format!(r#"{{"prompt": "w1 w2", "max_tokens": 2, "prompt_logprobs": {x}}}"#)));
            cases.push((
                "/v1/chat/completions",
                format!(r#"{{"messages": [{{"role": "user", "content": "w1"}}], "max_tokens": 2, "logprobs": true, "top_logprobs": {x}}}"#),
            ));
            cases.push(("/v1/chat/completions", format!(r#"{{"messages": [{{"role": "user", "content": "w1"}}], "max_tokens": 2, "n": {x}}}"#)));
        }
        cases.push(("/v1/completions", r#"{"prompt": ["w1", "w2"], "max_tokens": 2}"#.into()));
        cases.push(("/v1/completions", r#"{"prompt": ["w1", "w2", "w3", "w4", "w5"], "max_tokens": 2}"#.into()));
        cases.push(("/v1/completions", r#"{"prompt": "w1 w2 w3 w4 w5 w6", "max_tokens": 2, "echo": true, "logprobs": 2}"#.into()));
        cases.push(("/v1/completions", r#"{"prompt": "w1", "max_tokens": 3, "logprobs": 0, "logprob_token_ids": [5, 6, 7, 8]}"#.into()));
        let (mut refused, mut taken) = (0, 0);
        for (path, body) in &cases {
            let v = parse(body);
            let bound = answer_bound(&sh, path, &v);
            let (st, b) = call(addr, "/predict", &format!(r#"{{"instances": [{body}]}}"#));
            match bound {
                Err(why) => {
                    assert_eq!(st, 400, "{body}: the bound refused it ({why}) and the prediction answered: {b}");
                    refused += 1;
                }
                Ok((choices, bytes)) => {
                    assert_eq!(st, 200, "{body}: the bound took it, the prediction refused it: {b}");
                    let made = parse(&b).get("predictions").and_then(Value::as_array).and_then(|p| p.first()).cloned().unwrap();
                    let n = made.get("choices").and_then(Value::as_array).map_or(0, <[Value]>::len);
                    let len = json::to_compact(&made).len();
                    assert!(n == choices && len <= bytes, "{body}: {n} choices made of {choices} counted, {len} bytes of {bytes} bounded");
                    taken += 1;
                }
            }
        }
        assert!(refused >= 10 && taken >= 10, "{refused} refused, {taken} taken");
        // large through one field alone: refused before anything runs
        let big = |one: &str| format!(r#"{{"instances": [{}]}}"#, vec![one; MOST].join(","));
        let words: String = (1..=900).map(|i| format!("w{i} ")).collect();
        for one in [
            format!(r#"{{"prompt": "{words}", "max_tokens": 1, "echo": true, "prompt_logprobs": 20}}"#),
            r#"{"prompt": "w1", "max_tokens": 1000, "logprobs": 0, "logprob_token_ids": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]}"#.to_string(),
            r#"{"prompt": ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8"], "max_tokens": 1}"#.to_string(),
        ] {
            let (st, b) = call(addr, "/predict", &big(&one));
            assert!(st == 400 && (b.contains("could come to") || b.contains("choices") || b.contains("prompt_logprobs")), "{one}: {st} {b}");
        }
    }

    /// What each platform request's `Spend` held, by its X-Request-Id: its budget, (the most it held, the bytes it was asked to take, the largest piece, the
    /// pieces), and why it stopped.
    #[allow(clippy::type_complexity)]
    pub(super) static SEEN: Mutex<Vec<(String, usize, (usize, usize, usize, usize), Option<(u16, String)>, Option<usize>)>> = Mutex::new(Vec::new());

    /// The made-up model's count of the tokens its steps have made, by the X-Request-Id of the request a test sends it: what a `Spend` reads as it refuses.
    pub(super) static MADE: Mutex<Vec<(String, Arc<std::sync::atomic::AtomicUsize>)>> = Mutex::new(Vec::new());

    fn seen(name: &str) -> (usize, (usize, usize, usize, usize), Option<(u16, String)>) {
        let all = SEEN.lock().unwrap();
        let x = all.iter().rev().find(|x| x.0 == name).unwrap_or_else(|| panic!("no record of {name}"));
        (x.1, x.2, x.3.clone())
    }

    /// The tokens the made-up model had made when request `name`'s `Spend` refused.
    fn made_at_refusal(name: &str) -> Option<usize> {
        SEEN.lock().unwrap().iter().rev().find(|x| x.0 == name).and_then(|x| x.4)
    }

    /// The share of answer bytes: one client's requests hold at most 4 budgets in all, its IPv6 /64 one client and a mapped IPv4 address its IPv4 one; all
    /// clients' at most 16; what a request holds is given back as it ends.
    #[test]
    fn a_clients_requests_hold_at_most_its_share_of_answer_bytes() {
        let held = Held::default();
        let at = |s: &str| Some(s.parse::<IpAddr>().unwrap());
        let mut mine: Vec<Spend> = (0..CLIENT_BUDGETS).map(|k| Spend::new(&held, 100, at(&format!("2001:db8:0:1::{}", k + 1)))).collect();
        for s in &mut mine {
            assert!(s.take(100));
        }
        let mut more = Spend::new(&held, 100, at("2001:db8:0:1::99"));
        assert!(!more.take(1) && more.over.as_ref().unwrap().0 == 429, "{:?}", more.over);
        let mut mapped = Spend::new(&held, 100, at("::ffff:192.0.2.7"));
        assert!(mapped.take(100));
        assert_eq!(client_of(at("::ffff:192.0.2.7")), "192.0.2.7".parse::<IpAddr>().unwrap());
        let mut own = Spend::new(&held, 100, at("192.0.2.8"));
        assert!(!own.take(101) && own.over.as_ref().unwrap().0 == 400, "past its own budget");
        let mut others: Vec<Spend> = (0..ALL_BUDGETS).map(|k| Spend::new(&held, 100, at(&format!("198.51.100.{k}")))).collect();
        let took = others.iter_mut().filter_map(|s| s.take(100).then_some(())).count();
        assert_eq!(took, ALL_BUDGETS - CLIENT_BUDGETS - 1, "all clients' 16 budgets");
        assert_eq!(others.last().unwrap().over.as_ref().unwrap().0, 503);
        drop(mine);
        assert!(Spend::new(&held, 100, at("2001:db8:0:1::5")).take(100), "given back as they end");
        drop((others, mapped));
        assert_eq!(held.0.lock().unwrap().0, 0);
    }

    /// The bytes a request's answers hold are counted as they are made, and the request stops where they pass its budget: a request made large through
    /// each of `n`, `best_of`, a list of prompts, `echo`, `logprobs` of tokens whose JSON is six times their text, a chat's log-probabilities with their
    /// `bytes`, `logprob_token_ids` and `return_token_ids`, each alone and together, with the early estimate off, is refused (400, the budget named) having
    /// held no more than its budget, all it was asked to take but the last piece within it, and the engine made no more than a step of each sequence after
    /// it was refused. `prompt_logprobs` is refused before it runs. Before, the answers were counted only by the estimate, which a float, an escape or a
    /// field it did not know passed.
    #[test]
    fn a_requests_answers_are_counted_as_they_are_made_and_stopped_at_the_budget() {
        const BUDGET: usize = 3000;
        let serve_counted = || {
            let rt = crate::runtime::context::Context::new();
            let mut p = Platforms::of(Some("vertex,kserve"), &env(&[])).unwrap();
            (p.answer_bytes, p.no_estimate) = (Some(BUDGET), true);
            let _ = rt.platforms.set(p);
            // (the model's words: a thousand whose JSON is six times their text, control characters, and a hundred for prompts)
            let mut words: Vec<String> = (1..=1000).map(|i| format!("\u{1}\u{2}\u{3}\u{4}\u{5}\u{6}{i}")).collect();
            words.extend((1..=100).map(|i| format!("w{i}")));
            let refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let mut f = crate::sched::tests::Fake::new(64, 32);
            f.decode_delay = std::time::Duration::from_millis(1);
            let decoded = f.decoded.clone();
            let chat = Some(Chat::from_template(&crate::server::tests::qwen3_template()).unwrap());
            let addr = crate::server::tests::serve_fake_tok(f, crate::tok::tests::toy(&refs), chat, Operator::default(), 4, false, None, &[], rt);
            (addr, decoded)
        };
        let long: String = (0..900).map(|i| format!("w{} ", i % 100 + 1)).collect();
        let ids: String = (1..=20).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        let chat = |more: &str| format!(r#"{{"messages": [{{"role": "user", "content": "w1"}}], "max_tokens": 40{more}}}"#);
        let cases: Vec<(&str, String)> = vec![
            ("n", r#"{"prompt": "w1", "n": 4, "max_tokens": 40}"#.into()),
            ("best_of", r#"{"prompt": "w1", "n": 4, "best_of": 4, "max_tokens": 40}"#.into()),
            ("prompts", r#"{"prompt": ["w1", "w2", "w3", "w4"], "max_tokens": 40}"#.into()),
            ("echo", format!(r#"{{"prompt": "{long}", "echo": true, "max_tokens": 1}}"#)),
            ("logprobs", r#"{"prompt": "w1", "max_tokens": 40, "logprobs": 5}"#.into()),
            ("chat-bytes", chat(r#", "logprobs": true, "top_logprobs": 5"#)),
            ("logprob_token_ids", format!(r#"{{"prompt": "w1", "max_tokens": 40, "logprobs": 0, "logprob_token_ids": [{ids}]}}"#)),
            ("return_token_ids", format!(r#"{{"prompt": "{long}", "return_token_ids": true, "max_tokens": 1}}"#)),
            (
                "together",
                r#"{"prompt": ["w1", "w2"], "n": 2, "max_tokens": 40, "logprobs": 3, "logprob_token_ids": [1,2,3], "return_token_ids": true}"#.to_string(),
            ),
        ];
        let post_as = |addr, path: &str, rid: &str, body: &str| {
            let len = body.len().to_string();
            send(addr, "POST", path, &[("Host", "x"), ("X-Request-Id", rid), ("Content-Type", "application/json"), ("Content-Length", &len)], body)
        };
        for (name, one) in &cases {
            let (addr, decoded) = serve_counted();
            let rid = format!("budget-{name}");
            MADE.lock().unwrap().push((rid.clone(), decoded.clone()));
            let (st, b) = post_as(addr, "/predict", &rid, &format!(r#"{{"instances": [{one}]}}"#));
            assert!(st == 400 && b.contains("--platform-answer-bytes"), "{name}: {st} {b}");
            let (budget, (most, asked, piece, pieces), over) = seen(&rid);
            assert_eq!((budget, over.map(|o| o.0)), (BUDGET, Some(400)), "{name}");
            assert!(most <= BUDGET && asked - piece <= BUDGET, "{name}: held {most}, asked {asked}, the largest piece {piece}");
            // (the steps after the refusal: at most one more of each sequence; what the steps made before the count saw it, queued between the engine and
            // the handler, is told apart)
            let (made, at) = (decoded.load(Ordering::Relaxed), made_at_refusal(&rid).unwrap_or(0));
            eprintln!("{name}: held at most {most} of {BUDGET}, asked {asked} in {pieces} pieces (the largest {piece}); {at} tokens made at the refusal, {made} in all");
            assert!(made <= at + CHOICES_AN_INSTANCE, "{name}: {made} tokens made by the steps, {at} when it was refused");
            // (and what was made counted where it was made: no more tokens than the pieces the count took, but `sched::AHEAD` of each sequence, which the
            // scheduler makes before they are counted, whatever thread runs late; before the meter, a handler that read late let the steps run on, and
            // before the scheduler waited for the meter's count, a loaded machine that ran the request's threads late let them run on: 75 made of 60)
            assert!(made <= pieces + crate::sched::AHEAD * CHOICES_AN_INSTANCE, "{name}: {made} tokens made by the steps, {pieces} pieces counted");
        }
        // KServe's texts the same
        let (addr, _) = serve_counted();
        let texts =
            r#"{"inputs": [{"name": "text_input", "datatype": "BYTES", "shape": [4], "data": ["w1", "w2", "w3", "w4"]}], "parameters": {"max_tokens": 40}}"#;
        let (st, b) = post_as(addr, "/v2/models/fake/infer", "budget-kserve", texts);
        assert!(st == 400 && b.contains("--platform-answer-bytes"), "{st} {b}");
        assert!(seen("budget-kserve").1 .0 <= BUDGET);
        // KServe's texts all of characters that escape: what is kept of each is its text as the answer writes it, six times its raw length, and the answer is
        // counted as it is built: refused where the texts written would pass the budget (before, each text was counted at its raw length and the answer
        // not at all: 3 KB of budget held about 1 KB, and the answer emitted was about 4 KB), answered within it where they would not
        let ten = r#"{"inputs": [{"name": "text_input", "datatype": "BYTES", "shape": [10], "data": ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10"]}], "parameters": {"max_tokens": 12}}"#;
        let (addr, _) = serve_counted();
        let (st, b) = post_as(addr, "/v2/models/fake/infer", "budget-escaped", ten);
        let (_, (most, _, _, _), over) = seen("budget-escaped");
        eprintln!("escaped texts: {st}, held at most {most} of {BUDGET}, {} bytes answered", b.len());
        assert!(most <= BUDGET && b.len() <= BUDGET + 64 && (st == 200 || (st == 400 && over.is_some())), "{st} {} {b}", b.len());
        assert_eq!(st, 400, "ten texts of 12 escaping tokens pass 3,000 bytes");
        let two = ten.replace(r#""shape": [10]"#, r#""shape": [2]"#).replace(r#", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10""#, "");
        let (st, b) = post_as(addr, "/v2/models/fake/infer", "budget-escaped-2", &two);
        assert!(st == 200 && b.len() <= BUDGET && seen("budget-escaped-2").1 .0 <= BUDGET, "{st} {} {b}", b.len());
        assert!(b.contains("\\u0001"), "the texts are of escaping characters: {b}");
        // prompt_logprobs, alone and with the rest: refused before anything runs
        for one in [
            r#"{"prompt": "w1 w2", "max_tokens": 2, "prompt_logprobs": 5}"#,
            r#"{"prompt": ["w1", "w2"], "n": 2, "echo": true, "logprobs": 3, "max_tokens": 40}"#,
        ] {
            let (addr, decoded) = serve_counted();
            let (st, b) = call(addr, "/predict", &format!(r#"{{"instances": [{one}]}}"#));
            assert!(st == 400 && b.contains("prompt_logprobs"), "{one}: {st} {b}");
            assert_eq!(decoded.load(Ordering::Relaxed), 0);
        }
        // within the budget: answered whole
        let (addr, _) = serve_counted();
        let (st, b) = post_as(addr, "/predict", "budget-within", r#"{"instances": [{"prompt": "w1", "max_tokens": 10}]}"#);
        assert_eq!(st, 200, "{b}");
        let (_, (most, _, _, _), over) = seen("budget-within");
        assert!(over.is_none() && most <= BUDGET && b.len() <= BUDGET + 64, "{most} {}", b.len());
    }

    /// What each prediction made at once and held, by its X-Request-Id (`Record`).
    pub(super) static BUILT: Mutex<Vec<(String, usize, usize)>> = Mutex::new(Vec::new());

    /// A prediction's `parameters` are bounded (413 past 64 KiB) and kept once: each instance's request is made as it is about to run and let go of once
    /// it has, and what the request holds beside its body (its parsed form, the instance's request that runs) is counted in its address's share of bodies.
    /// 64 instances with 60 KiB of parameters made one request at a time and held some 0.3 MB beside the body at most; before, all 64 requests (4 MB of
    /// copies) were made up front and held to the end, none of them counted.
    #[test]
    fn a_predictions_parameters_are_bounded_and_each_instance_is_made_as_it_runs() {
        let addr = serve(Platforms::of(Some("vertex"), &env(&[])).unwrap());
        let post = |rid: &str, body: &str| {
            let len = body.len().to_string();
            send(addr, "POST", "/predict", &[("Host", "x"), ("X-Request-Id", rid), ("Content-Type", "application/json"), ("Content-Length", &len)], body)
        };
        let big = "x".repeat(PARAMETERS_BYTES);
        let (st, b) = post("params-big", &format!(r#"{{"instances": ["w1"], "parameters": {{"user": "{big}"}}}}"#));
        assert!(st == 413 && b.contains("parameters"), "{st} {b}");
        let p = "x".repeat(60 << 10);
        let body = format!(r#"{{"instances": [{}], "parameters": {{"user": "{p}", "max_tokens": 1}}}}"#, vec![r#""w1""#; MOST].join(","));
        let (st, b) = post("params-64", &body);
        assert_eq!(st, 200, "{b}");
        assert_eq!(parse(&b).get("predictions").and_then(Value::as_array).map(<[Value]>::len), Some(MOST));
        let (_, built, held) = BUILT.lock().unwrap().iter().rev().find(|x| x.0 == "params-64").cloned().expect("recorded");
        eprintln!("64 instances with 60 KiB of parameters: {built} made at once, {held} bytes held beside the body at most");
        assert_eq!(built, 1, "one instance's request at a time");
        assert!(held >= p.len() && held < 8 * p.len(), "{held} bytes counted: the parsed request and one instance's, not 64 copies");
    }
}
