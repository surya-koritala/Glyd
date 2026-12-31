//! The server (HTTP/1.1 on sockets of its own: no framework; `server/frontend.rs` has the connections): `GET /` the chat page, `GET /v1/models`, `POST /v1/chat/completions` and
//! `POST /v1/completions` (streamed as server-sent events or whole), `GET /health`, and the other APIs of docs/serve-api.md. A request is read and answered on a thread of its own (the
//! page, the health check and the model's name answered there), and what it asks of the model goes to the engine's thread, which runs the scheduler's rounds (`work_with`): the
//! sequences of several requests at once, up to `--users` (the terminal's chat sends its replies the same way).

use crate::chat::{Chat, Message};
use crate::choice::{Cfg, Choice, Delta, Done, ToolsCfg};
use crate::conn::Conn;
use crate::constrain::{Hold, Spec};
use crate::conv::{Gen, Outcome, Request, Talk};
use crate::ffi::{err, Error, Result};
use crate::sampler::{Dry, Lp, Params};
use crate::sched::{Ev, ModelStep, Sched, Submit, Thinking};
use crate::sched::{Finish, Reply};
use crate::tok::Tok;
use crate::tools::{self, Row, ToolChoice, ToolEv, Tools};
use crate::wire;
use glyd_gpu::json::{self, Value};
use std::io::{BufRead, Read, Write};
#[cfg(test)]
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::Duration;

mod adapters;
/// The front end for a model that runs on a cluster (src/server/afar.rs).
pub mod afar;
mod anthropic;
pub mod apart;
/// A request's body sent in chunks (src/server/chunked.rs), which the service reads too.
pub(crate) mod chunked;
mod embeddings;
#[cfg(not(target_arch = "wasm32"))]
mod frontend;
/// A request's images and clips read within the server's budget of memory for decoding them (src/server/media.rs).
pub(crate) mod media;
/// (WebAssembly, the guide's calculator: no server listens there)
#[cfg(target_arch = "wasm32")]
mod frontend {
    pub(crate) fn serve(_addr: &str, _make: impl FnOnce(u16) -> super::Ctx) -> std::io::Result<std::net::SocketAddr> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}
/// The token-in, token-out route of a router's engine tier, `POST /inference/v1/generate` (src/server/generate.rs).
mod generate;
/// The gRPC listener and its services: vLLM's, SMG's and gRPC's own health service (src/server/grpc.rs).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod grpc;
/// The fields of /v1/glyd/info and the version each came in (`INFO_VERSION`).
pub(crate) mod info_fields;
pub(crate) mod ollama;
mod rerank;
pub mod share;
pub mod sleep;
/// The served weights replaced while the server runs, and its pause (src/server/weights.rs).
pub mod weights;
/// `GET /api/version`'s answer, which the service gives too (src/service.rs).
pub(crate) use ollama::version_json as ollama_version_json;
pub use rerank::set_rerank_answer;
/// The reranking, scoring and classification routes (src/server/rerank.rs), which the service passes to the model named as it passes /v1's.
pub(crate) use rerank::PATHS as RANK_PATHS;
/// The self-benchmark that fills the capacity profile (#589: src/server/capacity.rs).
mod capacity;
/// A listener's bounds on connections and on the bodies one address holds (src/server/conns.rs).
pub mod conns;
pub(crate) mod kvfile;
/// A conversation's KV blocks sent from one engine to another: the transport and its frames (src/server/kvwire.rs).
pub mod kvwire;
/// What the server says of each request on the standard error: the access log, and the requests' and answers' bodies where turned on (src/server/logs.rs).
pub mod logs;
mod overflow;
pub(crate) mod platforms;
/// `glyd render`: this server with its engines somewhere else (src/server/render.rs).
pub mod render;
mod responses;
/// Speech to text over OpenAI's routes (src/server/speech.rs), which the service passes to the model that the form names.
pub(crate) mod speech;
pub(crate) mod stored;
/// TLS on the listener: the certificate, the clients' authority, and the renewals (src/server/tls.rs).
#[cfg(not(target_arch = "wasm32"))]
pub mod tls;
/// The token-level routes `glyd render` asks an engine by, and their wire (src/server/tokens.rs).
pub mod tokens;
mod toolrun;
/// Memory freed after requests given back to the system once the server is idle (src/server/trim.rs).
pub(crate) mod trim;
/// The Unix socket listener (`glyd serve --uds PATH`): made owner-only, an old one replaced, taken away at the end (src/server/unix.rs).
#[cfg(unix)]
pub(crate) mod unix;
/// The step watchdog: a timer on the scheduler's rounds, and the deep probe's kept answer (src/server/watchdog.rs).
pub mod watchdog;
/// (WebAssembly, the guide's calculator: no server listens there, so none serves TLS)
#[cfg(target_arch = "wasm32")]
pub mod tls {
    pub struct Tls;
    pub fn current() -> Option<std::sync::Arc<Tls>> {
        None
    }
    pub fn configure(_flag: &dyn Fn(&str) -> Option<String>, _who: &'static str) -> Result<bool, String> {
        Ok(false)
    }
}

pub(crate) const PAGE: &str = include_str!("../data/chat.html");
/// The page's line about where the model runs, as `page_for` finds it.
const WHERE: &str = "<p id=\"where\"></p>";

/// The chat page for a reader who asked for it at the address `host` (the request's Host). Under its box it says where the model runs, so far as that is known to
/// be so: on the reader's own computer, which nothing typed leaves, or on the computer of that name. The first is `data-here` alone, which the page's script shows
/// where the browser has the page open at this computer's own address. It says neither at that address where the server was started over SSH (`far`): that reader
/// may be at the other end of a tunnel.
pub(crate) fn page_for(host: &str, far: bool) -> String {
    let name = hostname(host);
    let plain = !name.is_empty() && name.len() <= 253 && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._[]:".contains(&b));
    let line = match is_loopback_addr(&name) {
        true if far => return PAGE.to_string(),
        true => "<p id=\"where\" data-here=\"The model runs on this computer. Nothing you type leaves it.\"></p>".to_string(),
        false if plain => format!("<p id=\"where\">The model runs on {}. What you type goes to that computer.</p>", name.trim_matches(['[', ']'])),
        false => return PAGE.to_string(),
    };
    PAGE.replacen(WHERE, &line, 1)
}

/// Whether this server was started from an SSH session.
pub(crate) fn over_ssh() -> bool {
    std::env::var_os("SSH_CONNECTION").is_some_and(|v| !v.is_empty())
}

/// The page's letters, those of Glyd Code's page (Inter 4 and OpenMono, their Latin parts; both under the SIL Open Font License, NOTICE): the file at the address
/// `path`, for the page of a server and of the service.
pub(crate) fn font(path: &str) -> Option<&'static [u8]> {
    match path {
        "/fonts/inter.woff2" => Some(include_bytes!("../data/fonts/inter.woff2")),
        "/fonts/openmono.woff2" => Some(include_bytes!("../data/fonts/openmono.woff2")),
        _ => None,
    }
}
/// The sequences one request may make (its prompts times `n`).
const MAX_CHOICES: usize = 64;

/// vLLM's token-in, token-out route (`generate`).
pub(crate) const GENERATE: &str = "/inference/v1/generate";

pub struct Req {
    method: String,
    path: String,
    /// The body, with what it holds of the server's bodies (`Body`): let go by the route once it has read it (`Body::done`).
    body: Body,
    /// The Authorization header's value, as it came.
    auth: Option<String>,
    /// The Host and Origin headers, and a CORS preflight's questions (the method and the headers it asks about).
    host: String,
    origin: String,
    preflight: Option<(String, Option<String>)>,
    /// The headers that go with an answer for a browser's script (CORS), as the server's rules allow them for this request's Origin.
    cors: String,
    /// The request's place in the server's count of requests in flight, for as long as it is answered (it goes with the request to the thread that answers it): a drain waits for these.
    inflight: Option<crate::ops::Inflight>,
    /// It counts among the users' requests present (`Context::users`) while it is held.
    present: Option<crate::ops::Present>,
    /// It was let in to be answered with the weights served (`weights::Weights::admit`), which stay until it is let go.
    admitted: Option<weights::Admitted>,
    /// The body's media type and its coding, as the head said them (`body_of`, `json_type`).
    ctype: String,
    coding: String,
    /// When it was read, its body whole (a stream's `X-Validation-Time` is from here).
    received: std::time::Instant,
    /// The address the request came from, where the connection has one (a request that manages the server is taken from this computer's own address alone).
    peer: Option<std::net::IpAddr>,
    /// The address of this server the connection reached (the server's proof is for it: `service::serve_proof`).
    local: Option<std::net::IpAddr>,
    /// Whether it carried `glyd service`'s caller line (`X-Glyd-Caller`), good or not: it came through the service, or says it did.
    via_service: bool,
    /// The client the request is counted as in the shares of one client (media decoding, a platform request's bytes; the connection's and the body's are
    /// the front end's): the caller `glyd service` verified and said in its `X-Glyd-Caller` (`service::caller_check`, #1130), else None (the request's
    /// own address, `peer`). Never what a client says of itself.
    client: Option<std::net::IpAddr>,
    /// The `X-Glyd-Auth` header: what a request that manages the server carries of this account's secret (`service::manage_check`).
    control: Option<String>,
    /// The caller's span it came under (`traceparent`): its sequences' spans are its children; and the trace's state (`tracestate`), as it came.
    trace: Option<crate::otel::Parent>,
    tracestate: Option<String>,
    /// The client's `X-Request-Id`, where it is one to echo: its answer carries it (else the server's own number for it).
    request_id: Option<String>,
    /// What parsing its JSON body holds, counted in its client's share of bodies and the server's whole until the request is dropped with its answer
    /// (`json_hold`, #1156).
    parsed: Option<conns::Held>,
    /// The most bytes its body may be once inflated: the operator's bound of a body (`ops::Admission::max_body`).
    most: usize,
    /// Whether its bearer key is one the server verified (it has `--api-key`, and the key matched): what a share per key may be keyed by. A key a client
    /// chose on a server with none is not.
    key_verified: bool,
    /// The cache scope that it was put into by its line (`service::scope_check`).
    scope: Option<[u8; 32]>,
    /// The bytes of a file it asks for (`share`).
    range: Option<String>,
}

/// A request's body as it came, with what it holds of the bodies the server takes at once (its address's share and the server's whole: `conns::Held`).
/// The two are one value: where the bytes are dropped the count is given back, and never one without the other (#1443).
pub struct Counted {
    bytes: Vec<u8>,
    held: Option<conns::Held>,
}

impl std::ops::Deref for Counted {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

/// Where a request keeps its body until its route has read it. A route that parses the body lets it go (`done`) before it runs what it asks, so a
/// request that is answered for minutes holds its body, and the body's count, only while it is read.
pub struct Body(std::sync::Mutex<Option<std::sync::Arc<Counted>>>);

impl Body {
    fn new(bytes: Vec<u8>, held: Option<conns::Held>) -> Body {
        Body(std::sync::Mutex::new(Some(std::sync::Arc::new(Counted { bytes, held }))))
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Option<std::sync::Arc<Counted>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The body (none of it once it is let go): held by whoever reads it for as long as they do.
    fn get(&self) -> std::sync::Arc<Counted> {
        self.slot().clone().unwrap_or_else(|| std::sync::Arc::new(Counted { bytes: Vec::new(), held: None }))
    }

    /// The request lets its body go: the bytes and their count are given back once no reader holds them.
    pub(crate) fn done(&self) {
        *self.slot() = None;
    }

    /// Other bytes in the body's place (it inflated, or a variant's settings went into it), under the count the body had.
    fn replace(&self, bytes: Vec<u8>) {
        let mut slot = self.slot();
        let held = slot.take().and_then(|old| std::sync::Arc::try_unwrap(old).ok()).and_then(|old| old.held);
        *slot = Some(std::sync::Arc::new(Counted { bytes, held }));
    }

    /// What the body holds of the server's bodies now, in bytes (0 once it is let go and read no more).
    #[cfg(test)]
    fn held_bytes(&self) -> usize {
        self.slot().as_ref().and_then(|c| c.held.as_ref()).map_or(0, conns::Held::server_bytes)
    }
}

/// A request's body as a route reads it (`body_of`): the body itself, or what it inflated to.
pub(crate) enum Bytes {
    Shared(std::sync::Arc<Counted>),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Shared(c) => c,
            Bytes::Owned(v) => v,
        }
    }
}

impl Req {
    /// The client the request is counted as in the shares of one client: the caller `glyd service` verified for it (#1130), else the address its connection
    /// came from.
    pub(crate) fn caller(&self) -> Option<std::net::IpAddr> {
        self.client.or(self.peer)
    }
}

/// What the engine's thread is asked to do.
pub enum Job {
    /// A completions request, its connection open for the reply.
    Http { s: Box<dyn Conn>, req: Req, chat: bool, id: u64 },
    /// An Anthropic Messages request (`count`: /v1/messages/count_tokens), its connection open for the reply.
    Messages { s: Box<dyn Conn>, req: Req, count: bool, id: u64 },
    /// A request of one of the other APIs (`Endpoint`), its connection open for the reply.
    Api { s: Box<dyn Conn>, req: Req, kind: Endpoint, id: u64 },
    /// A reply for the terminal's chat: its pieces (and, last, how it ended) come back on `out`.
    Term { messages: Vec<Message>, request: Request, out: Sender<Piece>, abort: Arc<AtomicBool> },
    /// A sequence for the scheduler (what a request's thread sends: `Remote`).
    Seq(Submit),
    /// A sequence the scheduler takes as it is, after its prompt was handed over or could not be (`apart::hand_over`).
    Direct(Submit),
    /// A sequence for the cluster the model runs on, with its request's bearer token (src/server/afar.rs).
    Afar(Submit, afar::Asker),
    /// An embedding request's inputs, run on the engine's thread between the scheduler's rounds (`Sched::embed`).
    Embed(crate::sched::Embed),
    /// A page's route picked by the model's router on the engine's thread, between the scheduler's rounds (`Sched::look_page`), before its prompt is made.
    Look { img: Arc<crate::vision::Image>, out: Sender<Result<()>> },
    /// A conversation's KV blocks saved for a file, or a file's put back (#594: `kvfile`), between the scheduler's rounds.
    Kv(kvfile::KvJob),
    /// A LoRA adapter loaded, or one's requests counted or a version let go (#179: `adapters`), between the scheduler's rounds.
    Lora(adapters::LoraJob),
    /// The server put to sleep, or woken (#451: `sleep`), once nothing runs.
    Sleep(sleep::SleepJob),
    /// The server paused, or other weights loaded in place of the served ones (#262: `weights`), once nothing runs.
    Weights(weights::WeightsJob),
    /// The engine's thread is about to let the engine go: the thread that reads the queue ends, what comes after this left in it for the next engine.
    Leave,
    /// The engine's thread returns.
    Stop,
}

/// The APIs served beside the completions' and Anthropic's, each in a module of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// OpenAI's Responses API (its finished responses kept: `stored`).
    Responses,
    /// Ollama's REST API (`/api/...`): which of its calls is in the request's path.
    Ollama,
}

pub enum Piece {
    Text(crate::conv::Part, String),
    End(std::result::Result<Outcome, String>),
}

/// A request that is not read, with the status it is answered with.
type Rejected = (u16, String);

/// The bounds of the header block, the request line and the header lines together, checked as it is read and before anything in it is looked at, the key included: a client with no credential cannot
/// make the server hold what it likes. vLLM's server stopped a block at 4 MiB and 256 headers (uvicorn's limits, which its launcher sets) and its httptools parser sooner; a client's cookies and tokens
/// are a few KiB. A block past either is answered with 431.
const MAX_HEAD: usize = 64 << 10;
const MAX_HEADERS: usize = 256;

/// What the request line and the headers of a request say that the server uses.
pub struct Head {
    method: String,
    path: String,
    len: usize,
    /// Its body comes in chunks (`Transfer-Encoding: chunked`), its length said by none of its headers.
    chunked: bool,
    expect: bool,
    auth: Option<String>,
    /// Anthropic's `x-api-key` header: the key as the Anthropic SDKs and Claude Code send it.
    x_api_key: Option<String>,
    host: String,
    origin: String,
    ask_method: Option<String>,
    ask_headers: Option<String>,
    /// The body's media type (`Content-Type`) and its coding (`Content-Encoding`, or SGLang's `x-body-compressed`), as they came.
    ctype: String,
    coding: String,
    control: Option<String>,
    /// W3C's `traceparent`, where it is one (`otel::parse_traceparent`), and its `tracestate` lines as they came, between commas.
    trace: Option<crate::otel::Parent>,
    tracestate: Option<String>,
    /// The client's `X-Request-Id`, where it is one the server echoes (`request_id_of`).
    request_id: Option<String>,
    /// `glyd service`'s `X-Glyd-Caller` (`service::caller_check`), as it came; empty where the header came more than once (none of them is read then).
    caller: Option<String>,
    /// The line that puts it into a cache scope (`service::scope_check`), read as that one is.
    scope: Option<String>,
    /// The bytes of a file it asks for (`Range`), as it came: read where files are given (`share`).
    range: Option<String>,
}

impl Head {
    pub(crate) fn method(&self) -> &str {
        &self.method
    }

    /// The path it asks for, and what follows a `?`.
    pub(crate) fn target(&self) -> (&str, &str) {
        self.path.split_once('?').unwrap_or((&self.path, ""))
    }

    /// Its body's bytes, as its Content-Length says.
    pub(crate) fn length(&self) -> usize {
        self.len
    }

    /// Whether its body comes in chunks, which `length` says nothing of.
    pub(crate) fn chunked(&self) -> bool {
        self.chunked
    }

    /// Why it is not answered on plain HTTP (`refusal`): a page's script, or a name that is not this computer's where the server is on its own address alone.
    pub(crate) fn refused(&self, local_only: bool) -> Option<(u16, String)> {
        refusal(&self.host, &self.origin, local_only, false)
    }

    /// Whether its body is said to be JSON, which no page can send elsewhere unasked.
    pub(crate) fn is_json(&self) -> bool {
        self.ctype.split(';').next().is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"))
    }

    /// What came of its key, where one is asked for (src/weights_key.rs): the request is its head with this body.
    pub(crate) fn gate(&self, key: &crate::weights_key::Key, body: &[u8]) -> crate::weights_key::Gate {
        let asked = crate::weights_key::Asked { method: &self.method, target: &self.path, range: self.range.as_deref().unwrap_or(""), body };
        key.gate(self.auth.as_deref(), &asked, crate::weights_key::now())
    }
}

/// One line of the header block read into `buf` within what is left of `budget` (a line past it is refused where it is, never read to its end); false at the end of the input.
fn head_line(r: &mut impl BufRead, budget: &mut usize, buf: &mut Vec<u8>) -> std::result::Result<bool, Rejected> {
    buf.clear();
    let n = r.by_ref().take(*budget as u64 + 1).read_until(b'\n', buf).map_err(|e| read_failure(&e))?;
    if n > *budget {
        return Err((431, format!("the request's header block is over {} KiB", MAX_HEAD >> 10)));
    }
    *budget -= n;
    Ok(n > 0)
}

/// A line of the head as it is taken: ended by CRLF, with no other CR, LF or NUL in it (#1130: a bare LF would be a header line here that what is in front,
/// `glyd service` among them, read as part of another's value). A Content-Length that is repeated, and one beside a Transfer-Encoding, are refused where they are read.
fn strict_line(buf: &[u8]) -> std::result::Result<(), Rejected> {
    match buf.strip_suffix(b"\r\n") {
        Some(l) if !l.iter().any(|&b| matches!(b, b'\r' | b'\n' | 0)) => Ok(()),
        _ => Err((400, "a line of the request's head that does not end in CRLF, or holds a CR, LF or NUL, is not taken".to_string())),
    }
}

/// The request line and the headers from `r`, within MAX_HEAD bytes and MAX_HEADERS headers; None where the input ends before a request.
pub fn read_head(r: &mut impl BufRead) -> std::result::Result<Option<Head>, Rejected> {
    let (mut budget, mut buf) = (MAX_HEAD, Vec::new());
    if !head_line(r, &mut budget, &mut buf)? {
        return Ok(None);
    }
    strict_line(&buf)?;
    let line = String::from_utf8_lossy(&buf).into_owned();
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let version = it.next().unwrap_or("").to_string();
    let mut h = Head {
        method,
        path,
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
        request_id: None,
        caller: None,
        scope: None,
        range: None,
    };
    let (mut headers, mut length_seen) = (0, false);
    while head_line(r, &mut budget, &mut buf)? && buf != b"\r\n" {
        strict_line(&buf)?;
        // (a line folded onto the last, obs-fold, is refused: it would be read as one header here and as two, or another, by what is in front)
        if buf[0] == b' ' || buf[0] == b'\t' {
            return Err((400, "a header line folded onto the last is not taken".to_string()));
        }
        headers += 1;
        if headers > MAX_HEADERS {
            return Err((431, format!("the request has more than {MAX_HEADERS} headers")));
        }
        let line = String::from_utf8_lossy(&buf).into_owned();
        let low = line.to_ascii_lowercase();
        let value = line.split_once(':').map(|(_, v)| v.trim().to_string()).unwrap_or_default();
        if let Some(v) = low.strip_prefix("content-length:") {
            // (one Content-Length, all digits: a request whose body's end is in doubt is refused, never read as one thing here and another by what is in front of it)
            let v = v.trim();
            if length_seen || v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err((400, "the request's Content-Length is repeated or is not a number".to_string()));
            }
            length_seen = true;
            h.len = v.parse().map_err(|_| (413, "the request's body is larger than this server takes".to_string()))?;
        } else if low.starts_with("transfer-encoding:") {
            // (`chunked`, once and alone, in a request of HTTP/1.1: another coding, a list of them, or one from an older client is read one way here and
            // another by what is in front)
            if h.chunked || !value.eq_ignore_ascii_case("chunked") || version != "HTTP/1.1" {
                return Err((400, "of a request's Transfer-Encoding only `chunked` is taken, said once, in HTTP/1.1".to_string()));
            }
            h.chunked = true;
        } else if low.starts_with("content-type:") {
            h.ctype = value;
        } else if low.starts_with("content-encoding:") || low.starts_with("x-body-compressed:") {
            h.coding = value.to_ascii_lowercase();
        } else if low.starts_with("authorization:") {
            h.auth = Some(value);
        } else if low.starts_with("x-api-key:") {
            h.x_api_key = Some(value);
        } else if low.starts_with("host:") {
            h.host = value;
        } else if low.starts_with("origin:") {
            h.origin = value;
        } else if low.starts_with("access-control-request-method:") {
            h.ask_method = Some(value);
        } else if low.starts_with("access-control-request-headers:") {
            h.ask_headers = Some(value);
        } else if low.starts_with("x-glyd-auth:") {
            h.control = Some(value);
        } else if low.starts_with("traceparent:") {
            h.trace = crate::otel::parse_traceparent(&value);
        } else if low.starts_with("tracestate:") {
            // (a list may come in several lines: one list, in their order)
            h.tracestate = Some(match h.tracestate.take() {
                Some(t) => format!("{t},{value}"),
                None => value,
            });
        } else if low.starts_with("x-request-id:") {
            h.request_id = request_id_of(&value);
        } else if low.starts_with("x-glyd-caller:") {
            h.caller = Some(if h.caller.is_some() { String::new() } else { value });
        } else if low.starts_with("x-glyd-scope:") {
            h.scope = Some(if h.scope.is_some() { String::new() } else { value });
        } else if low.starts_with("range:") {
            h.range = Some(value);
        } else if low.starts_with("expect:") && low.contains("100-continue") {
            h.expect = true;
        }
    }
    if h.chunked && length_seen {
        return Err((400, "a request with both a Content-Length and a Transfer-Encoding is not taken".to_string()));
    }
    Ok(Some(h))
}

/// A client's `X-Request-Id` as the server echoes it: 1 to 128 of ASCII letters, digits and `-_.:`. Another (a header's line break, a quote, a log line's
/// forgery, a megabyte) is not echoed: the answer carries the server's own id in its place.
pub(crate) fn request_id_of(v: &str) -> Option<String> {
    let v = v.trim();
    (!v.is_empty() && v.len() <= 128 && v.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))).then(|| v.to_string())
}

/// A line of the access log: where the request came from, its method and its path (no query, no header, no body: no prompt text, no key), the status it was
/// answered with (`-` where the client went before the answer began), how long it took, its id (the `X-Request-Id` its answer carries), and its tokens:
/// prompt/generated, its sequences' together (`-` where it ran none).
pub(crate) fn access_line(
    peer: Option<std::net::IpAddr>,
    method: &str,
    path: &str,
    status: Option<u16>,
    took: Duration,
    id: &str,
    tokens: Option<(u64, u64)>,
) -> String {
    let (peer, status) = (peer.map_or("-".to_string(), |p| p.to_string()), status.map_or("-".to_string(), |s| s.to_string()));
    // (the method and the path as they came, but for what could break the line: a request line has no space in them)
    let clean = |t: &str| t.chars().map(|c| if c.is_ascii_graphic() { c } else { '?' }).collect::<String>();
    let tokens = tokens.map_or("-".to_string(), |(p, g)| format!("{p}/{g}"));
    format!("glyd: access {peer} \"{} {}\" {status} {:.3}s id={id} tokens={tokens}", clean(method), clean(path), took.as_secs_f64())
}

/// The id a request's answer carries: the client's `X-Request-Id` where it is one to echo, else the server's own number for it (which a reply's id has); its
/// spans and its log lines say the same.
pub(crate) fn answer_id(request_id: Option<&str>, n: u64) -> String {
    request_id.map_or_else(|| n.to_string(), str::to_string)
}

/// The request `req` (the server's number `n`) as its sequences' spans and counts name it (`otel::Caller`): the caller's span and trace state, its id.
fn traced(req: &Req, n: u64) -> crate::otel::Caller {
    crate::otel::Caller {
        parent: req.trace,
        state: req.trace.and(req.tracestate.as_deref()).and_then(crate::otel::parse_tracestate),
        request: Some(answer_id(req.request_id.as_deref(), n).into()),
        n,
    }
}

/// How long a client has to send its request line and headers, and then its body, and how long a write may wait on a client that reads nothing: a connection that sends a byte a minute is not let
/// to hold a connection for ever (the time is of the whole, not of each read).
pub const HEAD_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a connection has to finish its TLS handshake, where the server serves TLS (of the whole handshake: a client that sends it a byte at a time is let go
/// at its end). A handshake is a round trip or two.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
pub const BODY_TIMEOUT: Duration = Duration::from_secs(120);
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// How long a connection that has had an answer may wait for its next request before it is closed (the front end's, `frontend`).
pub const IDLE: Duration = Duration::from_secs(60);

/// The most connections the front end holds open at once: far past what a load needs, and under what a process's files allow; the next is answered 503 and let go. (Not a cap in the
/// sense of the 64 it had: a connection that sends nothing is closed by its time, so these are connections that are doing something.)
pub const MAX_OPEN: usize = 50_000;

/// A read of `s` that waits no longer than `until`: the stream's timeout is what is left of it, and past it the read fails as a timeout does (the background service's proxy reads its requests so).
pub fn read_until_deadline(s: &mut std::net::TcpStream, until: std::time::Instant, buf: &mut [u8]) -> std::io::Result<usize> {
    let left = until.saturating_duration_since(std::time::Instant::now());
    if left.is_zero() {
        return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "the client was too slow"));
    }
    s.set_read_timeout(Some(left))?;
    s.read(buf)
}

/// The status a failed read is answered with: 408 where the client was too slow, else 400.
pub fn read_failure(e: &std::io::Error) -> Rejected {
    match e.kind() {
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => (408, "the request was not sent in time".to_string()),
        _ => (400, e.to_string()),
    }
}

/// The request a head and its body make.
fn req_of(h: Head, body: Vec<u8>) -> Req {
    req_held(h, body, None)
}

/// `req_of`, the body with what it holds of the server's bodies (the connection's count of it, `conns::Slot::body_held`).
fn req_held(h: Head, body: Vec<u8>, held: Option<conns::Held>) -> Req {
    let preflight = if h.method == "OPTIONS" && !h.origin.is_empty() { h.ask_method.map(|m| (m, h.ask_headers)) } else { None };
    // (the key as `x-api-key` is the same key as a bearer token: the Authorization header, where both come, is the one read)
    let auth = h.auth.or(h.x_api_key.map(|k| format!("Bearer {k}")));
    Req {
        method: h.method,
        path: h.path,
        body: Body::new(body, held),
        auth,
        host: h.host,
        origin: h.origin,
        preflight,
        cors: String::new(),
        inflight: None,
        present: None,
        admitted: None,
        ctype: h.ctype,
        coding: h.coding,
        received: std::time::Instant::now(),
        peer: None,
        local: None,
        via_service: h.caller.is_some(),
        client: None,
        control: h.control,
        trace: h.trace,
        tracestate: h.tracestate,
        request_id: h.request_id,
        most: crate::ops::MAX_BODY,
        key_verified: false,
        scope: None,
        parsed: None,
        range: h.range,
    }
}

/// A body's bound in words, as a refusal says it: MiB where it is a whole number of them, else bytes.
pub(crate) fn body_bound(most: usize) -> String {
    if most % (1 << 20) == 0 {
        format!("{} MiB", most >> 20)
    } else {
        format!("{most} bytes")
    }
}

/// A request's body as its handler reads it: inflated where it came compressed (`Content-Encoding` or SGLang's `x-body-compressed`: gzip, or deflate, zlib's),
/// never past its bound once inflated (`Req::most`: no more than that is ever made of it, so a small body that inflates to much is refused, not held); an error in words, with
/// its status, for a coding this server does not read (415), a body that does not inflate (400), or one past the bound (413).
fn body_of(req: &Req) -> std::result::Result<Bytes, Refused> {
    let mut out = Vec::new();
    let most = req.most as u64 + 1;
    let body = req.body.get();
    let read = match req.coding.trim() {
        "" | "identity" => return Ok(Bytes::Shared(body)),
        "gzip" | "x-gzip" => flate2::read::GzDecoder::new(&body[..]).take(most).read_to_end(&mut out),
        "deflate" => flate2::read::ZlibDecoder::new(&body[..]).take(most).read_to_end(&mut out),
        other => return Err((415, format!("a body in the coding {other:?} is not read here: send it as gzip or deflate, or as it is"))),
    };
    if read.is_err() {
        return Err((400, format!("the body does not inflate as {} says", req.coding.trim())));
    }
    if out.len() > req.most {
        return Err((413, format!("the request's body is over {} once inflated", body_bound(req.most))));
    }
    Ok(Bytes::Owned(out))
}

/// Where a JSON request gives a Content-Type, it is JSON's (`application/json`, its parameters aside), as vLLM's endpoints hold it: else it is refused in vLLM's
/// words. A request that gives none is read as JSON, as it always was; so is one that says `application/x-www-form-urlencoded`, which is what `curl -d` says of a
/// body where no header is given (the body is still held to JSON by its reader).
fn json_type(req: &Req) -> Option<String> {
    let t = req.ctype.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    (!t.is_empty() && t != "application/json" && t != "application/x-www-form-urlencoded")
        .then(|| "Unsupported Media Type: Only 'application/json' is allowed".to_string())
}

/// The most values one JSON body may hold (#1156): every scalar, string, key, array and object counts one. A prompt of token ids is a value a token, so this
/// takes a prompt of two million ids; a body of tiny values past it would make many times its size when parsed.
pub const MAX_JSON_VALUES: usize = 1 << 21;

/// The deepest a JSON body's arrays and objects may nest (the parsers' own bound).
pub const MAX_JSON_DEPTH: usize = 128;

/// What a JSON body's parsed form holds a value, counted before any route parses it (`json_hold`): a value's slot in its array or object (32 bytes), up
/// to as much again for the array's room to grow, and the allocation a number or a string of its own takes (`glyd_gpu::json` keeps a number as its text).
/// Five million values parsed hold about 550 MB, 110 bytes a value.
pub const PARSED_VALUE_BYTES: usize = 128;

/// A body whose parsed form is counted at less than this is not counted (an ordinary request: the count is for the bodies that parse to much).
const PARSED_UNCOUNTED: usize = 1 << 20;

/// What a JSON text holds, read without parsing it: its values (`MAX_JSON_VALUES`' count) and its deepest nesting. Bytes that are not JSON are read as
/// JSON's tokens would be (the route refuses them after, in its own words). `within`: about how many values its strings that may be JSON themselves hold
/// (a schema or a call's arguments given as text, which a route parses too), a string being one where it starts as an object or an array does, or
/// with an escape, which may stand for either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub values: usize,
    pub depth: usize,
    pub within: usize,
}

/// `Shape` of `body`, in one pass over its bytes, allocating nothing.
pub fn json_shape(body: &[u8]) -> Shape {
    let (mut sh, mut depth, mut in_string, mut escaped, mut in_scalar) = (Shape::default(), 0usize, false, false, false);
    // (of the string being read: whether its first character is still to come, and whether it may be JSON)
    let (mut starts, mut json) = (false, false);
    for &b in body {
        if in_string {
            if starts && !matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                (starts, json) = (false, matches!(b, b'{' | b'[' | b'\\'));
            }
            if escaped {
                escaped = false;
                // (a character written by its number may be a comma)
                sh.within += usize::from(json && b == b'u');
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            } else if json && matches!(b, b',' | b':' | b'{' | b'[') {
                sh.within += 1;
            }
            continue;
        }
        match b {
            b'"' => {
                (in_string, in_scalar, starts, json) = (true, false, true, false);
                sh.values += 1;
            }
            b'[' | b'{' => {
                in_scalar = false;
                sh.values += 1;
                depth += 1;
                sh.depth = sh.depth.max(depth);
            }
            b']' | b'}' => {
                in_scalar = false;
                depth = depth.saturating_sub(1);
            }
            b',' | b':' | b' ' | b'\t' | b'\n' | b'\r' => in_scalar = false,
            _ => {
                if !in_scalar {
                    sh.values += 1;
                    in_scalar = true;
                }
            }
        }
    }
    sh
}

/// What parsing a JSON request's body will hold, counted before any route parses it (#1156): a body nested past `MAX_JSON_DEPTH` is refused (400), one of
/// more values than `MAX_JSON_VALUES` too (413), and the rest's parsed form (`PARSED_VALUE_BYTES` a value) is taken from the client's share of bodies and
/// the server's whole, as its body was (`conns::Conns::hold_or`; 503 where either is full), held until the request is answered. None: nothing to count
/// (not a JSON body, or a small one). Err: (status, the refusal's reason, its words).
fn json_hold(req: &Req) -> std::result::Result<Option<conns::Held>, (u16, &'static str, String)> {
    if req.method != "POST" || req.body.get().is_empty() || json_type(req).is_some() {
        return Ok(None);
    }
    // (a body that does not inflate is the route's to refuse, in its own words)
    let Ok(body) = body_of(req) else { return Ok(None) };
    let sh = json_shape(&body);
    if sh.depth > MAX_JSON_DEPTH {
        return Err((400, "malformed", format!("the body's JSON nests {} deep, past the {MAX_JSON_DEPTH} a request may", sh.depth)));
    }
    if sh.values > MAX_JSON_VALUES {
        return Err((
            413,
            "body_size",
            format!("the body holds {} JSON values, past the {MAX_JSON_VALUES} a request may (a prompt of token ids is a value a token)", sh.values),
        ));
    }
    let n = sh.values.saturating_add(sh.within).saturating_mul(PARSED_VALUE_BYTES);
    if n < PARSED_UNCOUNTED {
        return Ok(None);
    }
    conns::process().hold_or(req.caller(), n).map(Some).map_err(|why| {
        let words = match why {
            conns::NoRoom::Address => {
                "this address's requests hold their share of bodies (--max-body-bytes-per-address), the parsed form of this one counted: try again"
            }
            conns::NoRoom::Server => "the server holds as many request bodies as it takes, the parsed form of this one counted: try again",
        };
        (503, why.reason(), words.to_string())
    })
}

/// The JSON a body holds (None: it is not JSON), and the body let go (`Body::done`): from here the request holds what was parsed of it, counted as
/// that (`json_hold`), and neither the bytes nor their count (#1443). Every route that parses its body reads it through this.
fn read_json(req: &Req, body: Bytes) -> Option<Value> {
    let v = std::str::from_utf8(&body).ok().and_then(|t| json::parse(t).ok());
    drop(body);
    req.body.done();
    v
}

/// A JSON request's body, read as `body_of` and `json_type` say: the bytes, or the status and the words it is refused with.
fn json_body(req: &Req) -> std::result::Result<Bytes, Refused> {
    if let Some(m) = json_type(req) {
        return Err((400, m));
    }
    body_of(req)
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        206 => "Partial Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        416 => "Range Not Satisfiable",
        421 => "Misdirected Request",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn respond(s: &mut dyn Conn, code: u16, ctype: &str, body: &[u8]) {
    respond_with(s, code, ctype, "", body);
}

/// `respond` with more header lines (each ending in CRLF).
fn respond_with(s: &mut dyn Conn, code: u16, ctype: &str, extra: &str, body: &[u8]) {
    // (the head and the body in one write: the answer is one chunk of the pipe to the client)
    s.write_all(&response_bytes(code, ctype, extra, body)).ok();
}

/// A whole answer: its head (the headers of every answer, `extra` more, each ending in CRLF; `Connection: close` is the handler's word for the front end to make `keep-alive` where it keeps the
/// connection) and its body.
pub(crate) fn response_bytes(code: u16, ctype: &str, extra: &str, body: &[u8]) -> Vec<u8> {
    let mut out = response_head(code, ctype, extra, body.len()).into_bytes();
    out.extend_from_slice(body);
    out
}

/// The head of a whole answer of `len` bytes (`response_bytes`'s).
fn response_head(code: u16, ctype: &str, extra: &str, len: usize) -> String {
    format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: {ctype}\r\nContent-Length: {len}\r\nCache-Control: no-store\r\n{extra}Connection: close\r\n\r\n",
        status_text(code)
    )
}

/// The names this server answers to where it is on this computer's own address: the Host of a request must be one of them (the name a page whose DNS points at this computer has is not).
const LOOPBACK: [&str; 3] = ["localhost", "127.0.0.1", "[::1]"];

/// The names a container uses for the computer it runs on (Docker Desktop's, which its WSL integration and Kubernetes use too, Podman's, Lima's and Minikube's): a program in a container that is set up to reach the
/// server there sends one as its Host. They name this computer to a program inside the container, and resolve nowhere else; the server's address is still its own.
const CONTAINER_HOSTS: [&str; 6] = [
    "host.docker.internal",
    "gateway.docker.internal",
    "kubernetes.docker.internal",
    "host.containers.internal",
    "host.lima.internal",
    "host.minikube.internal",
];

/// What the user let in beyond the program's own (`--allowed-origins`, `--allowed-hosts`; both are empty by default).
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Access {
    /// Web pages (`http://localhost:5173`) whose scripts may call the API: they are answered with CORS headers for their own origin, and never with `*`.
    pub origins: Vec<String>,
    /// Names a request's Host may be besides the computer's own (a name that DNS gives this computer, a proxy's).
    pub hosts: Vec<String>,
}

static ACCESS: std::sync::OnceLock<Access> = std::sync::OnceLock::new();

fn access() -> &'static Access {
    ACCESS.get_or_init(Access::default)
}

/// `Access` from the two flags' values (comma-separated lists); the reason where one is not a plain origin or name. An origin is scheme, host and port and nothing else; `*` is refused (the way to let every page in is not offered).
pub fn parse_access(origins: Option<&str>, hosts: Option<&str>) -> std::result::Result<Access, String> {
    let list = |v: Option<&str>| v.unwrap_or("").split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect::<Vec<_>>();
    let mut a = Access::default();
    for o in list(origins) {
        let o = o.to_lowercase();
        let rest = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://"));
        if rest.is_none_or(|r| r.is_empty() || r.contains(['/', '?', '#', '*', '@', ' '])) {
            return Err(format!(
                "--allowed-origins {o}: an origin is a scheme, a host and a port, like http://localhost:5173 (no path, and not *: list each page)"
            ));
        }
        a.origins.push(o);
    }
    for h in list(hosts) {
        if h.contains(['/', '*', '@', ' ', '?', '#']) || h.contains("://") {
            return Err(format!("--allowed-hosts {h}: a host is a name or an address, like glyd.example.com (a port is not part of it)"));
        }
        a.hosts.push(hostname(&h));
    }
    Ok(a)
}

/// Sets what the user let in (once, where the program starts its listeners).
pub fn set_access(a: Access) {
    let _ = ACCESS.set(a);
}

/// The name in a Host header: `localhost:8000` is `localhost`, `[::1]:8000` is `[::1]`.
fn hostname(host: &str) -> String {
    let h = host.trim().to_lowercase();
    if h.starts_with('[') {
        if let Some(i) = h.find(']') {
            return h[..=i].to_string();
        }
    }
    h.split(':').next().unwrap_or("").to_string()
}

/// Whether an address the server is bound to (`--host`) is this computer's own: `localhost`, 127.x.x.x, `::1`. 0.0.0.0 and `::` are every interface, not this computer's own.
pub fn is_loopback_addr(host: &str) -> bool {
    let h = host.trim().trim_matches(['[', ']']);
    h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// The reason a server must not start on `host` as it is told: an address that is not this computer's own with no API key, and no `--insecure-no-auth` to say that is meant. None where it may.
pub fn bind_refusal(host: &str, has_key: bool, insecure_no_auth: bool) -> Option<String> {
    if is_loopback_addr(host) || has_key || insecure_no_auth {
        return None;
    }
    Some(format!(
        "{host} is not this computer's own address, and there is no API key: anyone who can reach it could send the model prompts. Set a key (GLYD_API_KEY=KEY in the environment), or give --insecure-no-auth if an open server on {host} is what you mean. Without --host the server listens on 127.0.0.1 only."
    ))
}

/// A string as Python's repr writes it (the first `n` characters, in single quotes), as the Python server's refusals did.
fn py_repr(s: &str, n: usize) -> String {
    let t: String = s.chars().take(n).collect();
    let quote = if t.contains('\'') && !t.contains('"') { '"' } else { '\'' };
    let mut o = String::new();
    o.push(quote);
    for c in t.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == quote => {
                o.push('\\');
                o.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push(quote);
    o
}

/// (status, why) for a request the server does not answer, or None. On this computer's own address (`local_only`) a Host that is not a loopback or container name (or one the user allowed) is a DNS-rebinding page's (421). On every
/// address an Origin that is not the server's own (`http(s)://` and the Host) or one the user allowed is another page's script (403, a preflight too). Where the server is open to the network the Host is any name the computer has,
/// unless the user listed them. A request with no Host or no Origin is not refused for the missing one (curl and the OpenAI libraries send no Origin).
/// `tls`: the request came over TLS, so the server's own page is `https://` and the Host.
pub fn refusal(host: &str, origin: &str, local_only: bool, tls: bool) -> Option<(u16, String)> {
    refusal_with(host, origin, local_only, tls, access())
}

fn refusal_with(host: &str, origin: &str, local_only: bool, tls: bool, allowed: &Access) -> Option<(u16, String)> {
    let name = hostname(host);
    let own =
        LOOPBACK.contains(&name.as_str()) || CONTAINER_HOSTS.contains(&name.as_str()) || name.parse::<std::net::Ipv4Addr>().is_ok_and(|ip| ip.is_loopback());
    if !host.is_empty() && !allowed.hosts.contains(&name) && if local_only { !own } else { !allowed.hosts.is_empty() && !own } {
        return Some((
            421,
            format!(
                "this server answers to localhost, 127.0.0.1, [::1] and host.docker.internal{}, not to {} (--allowed-hosts NAME lets another name in)",
                if allowed.hosts.is_empty() { String::new() } else { format!(" and {}", allowed.hosts.join(", ")) },
                py_repr(host, 80)
            ),
        ));
    }
    let o = origin.to_lowercase();
    if !origin.is_empty() && !allowed.origins.contains(&o) && !same_origin(&o, host, local_only, tls) {
        return Some((
            403,
            format!(
                "this server answers to its own page, not to a script from {} (--allowed-origins {} lets that page in)",
                py_repr(origin, 80),
                py_repr(origin, 80).trim_matches(['\'', '"'])
            ),
        ));
    }
    None
}

/// Whether `origin` (lower case) is the server's own page: `http://` and the Host as the browser sent it; where the server is open to the network, `https://` too (a proxy that ends TLS in front of it).
fn same_origin(origin: &str, host: &str, local_only: bool, tls: bool) -> bool {
    let h = host.trim().to_lowercase();
    // (on this computer's own address the page is the scheme the connection is: https:// where the server serves TLS)
    let own = if tls { "https" } else { "http" };
    !h.is_empty() && (origin == format!("{own}://{h}") || (!local_only && (origin == format!("http://{h}") || origin == format!("https://{h}"))))
}

/// The origins this server's own page has (what the CORS answers of a server on this computer's own address allow): `https://` where it serves TLS.
fn own_origins(port: u16, tls: bool) -> Vec<String> {
    let own = if tls { "https" } else { "http" };
    LOOPBACK.iter().map(|h| format!("{own}://{h}:{port}")).collect()
}

/// Whether a script from `origin` is let in with CORS headers: its own page on this computer's own address, or an origin the user listed. Nothing else is, the open server included (there is no `*`).
fn cors_allowed(local_only: bool, port: u16, origin: &str, tls: bool, allowed: &Access) -> bool {
    let o = origin.to_lowercase();
    allowed.origins.contains(&o) || (local_only && own_origins(port, tls).iter().any(|x| *x == o))
}

/// The CORS header lines for an answer to a request from `origin`: none where it sends none, and none where the origin is not its own page's or one the user listed (CORS is off until `--allowed-origins` says otherwise).
pub(crate) fn cors_headers(local_only: bool, port: u16, origin: &str, tls: bool) -> String {
    cors_headers_with(local_only, port, origin, tls, access())
}

fn cors_headers_with(local_only: bool, port: u16, origin: &str, tls: bool, allowed: &Access) -> String {
    if !origin.is_empty() && cors_allowed(local_only, port, origin, tls, allowed) {
        format!("Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n")
    } else {
        String::new()
    }
}

/// A CORS preflight's answer as Starlette's CORSMiddleware gives it (vLLM's): 200 `OK` with what is allowed where the origin is, 400 `Disallowed CORS origin` where it is not (a method outside the list too).
pub(crate) fn preflight(s: &mut dyn Conn, local_only: bool, port: u16, origin: &str, tls: bool, method: &str, headers: Option<&str>) {
    const METHODS: [&str; 7] = ["DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"];
    let allowed = cors_allowed(local_only, port, origin, tls, access());
    let mut failures = Vec::new();
    if !allowed {
        failures.push("origin");
    }
    if !METHODS.contains(&method) {
        failures.push("method");
    }
    let mut extra = format!("Access-Control-Allow-Methods: {}\r\nAccess-Control-Max-Age: 600\r\n", METHODS.join(", "));
    if allowed {
        extra.push_str(&format!("Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n"));
    }
    if let Some(h) = headers {
        extra.push_str(&format!("Access-Control-Allow-Headers: {h}\r\n"));
    }
    if failures.is_empty() {
        respond_with(s, 200, "text/plain; charset=utf-8", &extra, b"OK");
    } else {
        respond_with(s, 400, "text/plain; charset=utf-8", &extra, format!("Disallowed CORS {}", failures.join(", ")).as_bytes());
    }
}

/// Whether an Authorization header's value carries the key, as vLLM's middleware checks it: the scheme `Bearer` (any case), then the token after the first space, compared as SHA-256 digests in constant time.
pub(crate) fn key_matches(digest: &[u8; 32], auth: Option<&str>) -> bool {
    let Some((scheme, token)) = auth.and_then(|a| a.split_once(' ')) else { return false };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    let got = key_digest(token);
    got.iter().zip(digest).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0
}

/// The scope a stored response is found in (`stored`): the digest of the bearer key the request carried (as `key_matches` reads it), all zeros where it carried
/// none. A server with a key takes that one alone, so its callers are one scope; a server with none answers any key, and each key has its own.
pub(crate) fn key_scope(auth: Option<&str>) -> [u8; 32] {
    match auth.and_then(|a| a.split_once(' ')).filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer")) {
        Some((_, token)) => key_digest(token),
        None => [0; 32],
    }
}

pub(crate) fn key_digest(key: &str) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(key.as_bytes()).into()
}

/// The page's own headers: what a script in it may load and be framed by (itself only), no sniffing, no referrer.
pub(crate) const PAGE_HEADERS: &str = "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; font-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n";

/// A JSON string literal.
pub fn jstr(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// An error as OpenAI's API writes it: `{"error": {"message", "type", "param", "code"}}`, the type by the status (a client's own mistake `invalid_request_error`, a refused key `authentication_error`, the
/// server's `server_error`) and the code where there is one a client can act on (`invalid_api_key`, `context_length_exceeded`), else null.
fn error_body(msg: &str, code: u16) -> String {
    let kind = match code {
        401 => "authentication_error",
        403 => "permission_error",
        429 => "rate_limit_error",
        500..=599 => "server_error",
        _ => "invalid_request_error",
    };
    let slug = match code {
        401 => "invalid_api_key",
        _ if msg.contains("maximum context length") => "context_length_exceeded",
        _ => "",
    };
    let slug = afar::code_of(msg).unwrap_or(slug);
    let slug = if slug.is_empty() { "null".to_string() } else { jstr(slug) };
    format!("{{\"error\":{{\"message\":{},\"type\":\"{kind}\",\"param\":null,\"code\":{slug}}}}}", jstr(msg))
}

/// The status a sequence's error is answered with where the reply has not begun: 400 the request's own doing (`Kind::Request`), 503 a bound the operator set
/// ended it (`Kind::Busy`: it waited or ran too long), 500 the server's.
pub(crate) fn failure_status(e: &Error) -> u16 {
    match e.kind {
        crate::ffi::Kind::Request => 400,
        crate::ffi::Kind::Refused(code) => code,
        // (and one the GPU had no memory for: another program took it, and it may be free again soon)
        crate::ffi::Kind::Busy | crate::ffi::Kind::OutOfMemory => 503,
        _ => 500,
    }
}

/// The headers of a failure's answer: `cors`, and where it is a 503 `Retry-After` unless they have one (#578: every refusal of the queue's bounds and every
/// sequence an operator's bound ended is 503 with it, a load balancer's sign to try again or elsewhere): 5 seconds for GPU memory another program took
/// (`sched::MEMORY_TAKEN`, or the driver's out of memory), else 1, as the server's door says (`dispatch`).
pub(crate) fn retry_headers(cors: &str, code: u16, msg: &str) -> String {
    if code != 503 || cors.to_ascii_lowercase().contains("retry-after:") {
        return cors.to_string();
    }
    let memory = msg == crate::sched::MEMORY_TAKEN || msg.contains("out of memory");
    format!("{cors}Retry-After: {}\r\n", afar::after_of(msg).unwrap_or(if memory { 5 } else { 1 }))
}

/// The server runs alone (qwenserve, and `glyd serve` of a mode of the same model's published packs): `tool_choice: "none"` keeps the tools out of the prompt (the model would write calls that are not read), and a call
/// required of one tool is a call of that tool.
pub static STANDALONE: AtomicBool = AtomicBool::new(false);

/// The instruction for JSON mode where the request asks for it (`response_format` json_object, or json_schema with its schema; vLLM's `guided_json` and `structured_outputs` json): the grammar
/// (`constraint_spec`) holds the reply to it, and the prompt says what it is, so that the model writes toward it.
fn json_rule(v: &Value) -> Option<String> {
    let rule = "Reply with one JSON object and nothing else: no code fence, no text before or after it.";
    match constraint_spec(v).ok().flatten()? {
        Spec::JsonObject => Some(rule.to_string()),
        Spec::JsonSchema(schema) => Some(format!("{rule} It must match this JSON schema: {schema}")),
        _ => None,
    }
}

/// What a request asks of the reply's form: OpenAI's `response_format` (`json_object`, `json_schema`, whose schema holds whether or not it says `strict`: vLLM's does), vLLM's `structured_outputs` (one of `json`, `regex`,
/// `choice`, `grammar`, `json_object`) and its older `guided_json`, `guided_regex`, `guided_choice` and `guided_grammar` (a grammar of theirs is GBNF where it is written so, `name ::=`:
/// vLLM's xgrammar takes GBNF there; else Lark), and llama.cpp's `grammar` (GBNF). An error in words where the request names more than one, or one wrongly.
pub fn constraint_spec(v: &Value) -> std::result::Result<Option<Spec>, String> {
    let mut specs: Vec<(String, Spec)> = Vec::new();
    let grammar = |g: String| if crate::constrain::is_gbnf(&g) { Spec::Gbnf(g) } else { Spec::Grammar(g) };
    let text = |x: &Value, what: &str| x.as_str().map(str::to_string).ok_or_else(|| format!("{what} must be a string"));
    let schema = |x: &Value, what: &str| -> std::result::Result<Spec, String> {
        match x {
            Value::Object(_) | Value::Bool(_) => Ok(Spec::JsonSchema(json::to_compact(x))),
            Value::String(t) => json::parse(t).map(|j| Spec::JsonSchema(json::to_compact(&j))).map_err(|e| format!("{what}: not JSON: {e}")),
            _ => Err(format!("{what} must be a JSON schema (an object)")),
        }
    };
    let choice = |x: &Value, what: &str| -> std::result::Result<Spec, String> {
        let l = x.as_array().filter(|l| !l.is_empty() && l.iter().all(|c| c.as_str().is_some()));
        l.map(|l| Spec::Choice(l.iter().filter_map(Value::as_str).map(str::to_string).collect())).ok_or_else(|| format!("{what} must be a list of strings"))
    };
    let set = |v: &Value, k: &str| v.get(k).filter(|x| **x != Value::Null).cloned();
    if let Some(rf) = set(v, "response_format") {
        match rf.get("type").and_then(Value::as_str) {
            Some("text") | None => {}
            Some("json_object") => specs.push(("response_format".into(), Spec::JsonObject)),
            Some("json_schema") => {
                let s = rf.get("json_schema").and_then(|j| j.get("schema")).ok_or("response_format json_schema: no json_schema.schema")?;
                specs.push(("response_format".into(), schema(s, "response_format json_schema.schema")?));
            }
            Some(t) => return Err(format!("response_format of type {t} is not supported: text, json_object and json_schema are")),
        }
    }
    if let Some(so) = set(v, "structured_outputs") {
        let o = match &so {
            Value::Object(_) => &so,
            _ => return Err("structured_outputs must be an object".to_string()),
        };
        for (k, x) in match o {
            Value::Object(m) => m.iter().filter(|(_, x)| *x != Value::Null).collect::<Vec<_>>(),
            _ => Vec::new(),
        } {
            let what = format!("structured_outputs.{k}");
            let spec = match k.as_str() {
                "json" => schema(x, &what)?,
                "regex" => Spec::Regex(text(x, &what)?),
                "choice" => choice(x, &what)?,
                "grammar" => grammar(text(x, &what)?),
                "json_object" if x.as_bool() == Some(true) => Spec::JsonObject,
                // (vLLM's grammar options, read below and in `in_reasoning`)
                "disable_any_whitespace" | "disable_additional_properties" | "enable_in_reasoning" if x.as_bool().is_none() => {
                    return Err(format!("{what} must be true or false"));
                }
                "json_object"
                | "disable_fallback"
                | "disable_any_whitespace"
                | "disable_additional_properties"
                | "enable_in_reasoning"
                | "whitespace_pattern"
                | "backend" => continue,
                _ => return Err(format!("{what} is not supported")),
            };
            specs.push((what, spec));
        }
    }
    for (k, f) in [
        ("guided_json", &schema as &dyn Fn(&Value, &str) -> std::result::Result<Spec, String>),
        ("guided_regex", &|x: &Value, w: &str| text(x, w).map(Spec::Regex)),
        ("guided_choice", &choice),
        ("guided_grammar", &|x: &Value, w: &str| text(x, w).map(grammar)),
        ("grammar", &|x: &Value, w: &str| text(x, w).map(Spec::Gbnf)),
    ] {
        if let Some(x) = set(v, k) {
            specs.push((k.to_string(), f(&x, k)?));
        }
    }
    let spec = match specs.len() {
        0 => return Ok(None),
        1 => specs.pop().map(|s| s.1),
        _ => return Err(format!("one form of reply at a time: {} are all set", specs.iter().map(|s| s.0.as_str()).collect::<Vec<_>>().join(", "))),
    };
    // (vLLM's grammar options for JSON, from `structured_outputs`: no white space between its tokens, an object that lists its properties takes no others; vLLM
    // reads them from its server's settings, this server from the request)
    let option = |k: &str| v.get("structured_outputs").and_then(|o| o.get(k)).and_then(Value::as_bool) == Some(true);
    let (compact, closed) = (option("disable_any_whitespace"), option("disable_additional_properties"));
    Ok(match spec {
        Some(Spec::JsonObject) if compact => Some(Spec::JsonSchema(crate::constrain::json_options(r#"{"type":"object"}"#, true, false)?)),
        Some(Spec::JsonSchema(s)) if compact || closed => Some(Spec::JsonSchema(crate::constrain::json_options(&s, compact, closed)?)),
        other => other,
    })
}

/// Whether a request's grammar holds its reply from its first token, the thinking's too (vLLM's `enable_in_reasoning`, read from `structured_outputs`): the prompt
/// is left as the template writes it, and a reply whose prompt ends inside the thinking is held there. Else the grammar waits for the thinking to close.
fn in_reasoning(v: &Value) -> bool {
    v.get("structured_outputs").and_then(|o| o.get("enable_in_reasoning")).and_then(Value::as_bool) == Some(true)
}

fn num(v: &Value, k: &str) -> Option<f64> {
    match v.get(k)? {
        Value::Number(n) => n.parse().ok(),
        _ => None,
    }
}

/// The request's sampling and limits (the OpenAI names, and vLLM's top_k, min_p and repetition_penalty), on a server whose operator set no default for the chat template.
pub fn request_of(v: &Value, window: usize, defaults: &Params) -> Request {
    request_with(v, window, defaults, &Operator::default())
}

/// The request fields that bound the reply's thinking, the first a request has: vLLM's `thinking_token_budget`, and llama.cpp's two names for the same.
const BUDGET_FIELDS: [&str; 3] = ["thinking_token_budget", "reasoning_budget_tokens", "thinking_budget_tokens"];

/// The efforts a request's `reasoning_effort` may name (and the keys of the operator's table from them to template arguments).
pub const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// What the operator set at the start for every request's chat template (`--chat-template-kwargs`, `--no-think`, `--reasoning-effort-map`; the config file's keys of the
/// same names): the defaults a request's own values go over.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Operator {
    /// The default template arguments, as vLLM's `--default-chat-template-kwargs` and llama.cpp's `--chat-template-kwargs` give them: a request's
    /// `chat_template_kwargs` override them key by key. `--no-think` is `enable_thinking: false` here.
    pub template_kwargs: Vec<(String, Value)>,
    /// The table from a request's `reasoning_effort` to what the template is given for it: a string is the effort the template is told in its place (vLLM's
    /// `--reasoning-effort-map`, for a template that knows fewer efforts), an object is template arguments given for it. An effort it does not list goes to the
    /// template as it is.
    pub effort_map: Vec<(String, Value)>,
    /// The most tokens a reply's thinking may be where the request does not say (`--reasoning-budget N`, llama.cpp's flag; 0: no thinking): None, no bound.
    pub reasoning_budget: Option<usize>,
    /// What is put in before the closing mark where a budget ends the thinking (`--reasoning-budget-message TEXT`, llama.cpp's flag): None, the mark alone.
    pub budget_message: Option<String>,
    /// How strictly a tool call's arguments are held to the tool's schema by a grammar (`--tool-strict`).
    pub tool_strict: Strict,
    /// The tokens a streamed reply's delta carries where its request names no `stream_interval` (`--stream-interval N`, vLLM's): None, one.
    pub stream_interval: Option<usize>,
    /// Every streamed reply has the usage, in its last chunk and in every chunk, as if its request said `stream_options` with `include_usage` and
    /// `continuous_usage_stats` (`--enable-force-include-usage`, vLLM's).
    pub force_usage: bool,
    /// The seconds of a chat or completions stream's silence after which an SSE comment (`: waiting`) is sent (`--sse-keep-alive-interval`, vLLM's): None, one
    /// (as Glyd always has); 0, none.
    pub keep_alive: Option<u64>,
    /// What the replies' `system_fingerprint` is (`--fingerprint-mode`, `--fingerprint-value`, vLLM's).
    pub fingerprint: Fingerprint,
}

/// What a reply's `system_fingerprint` is, as vLLM's `--fingerprint-mode` says it: `full` (the default) and `hash` the fingerprint of what serves the model
/// (`fingerprint_of`: Glyd's has no parallelism degrees for `full` to add to `hash`), `custom` the operator's own string (`--fingerprint-value`), `none` null.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Fingerprint {
    #[default]
    Full,
    Hash,
    Custom(String),
    None,
}

impl Fingerprint {
    /// The mode `--fingerprint-mode` names, with `--fingerprint-value`'s string for `custom` (which needs one, and which no other mode reads).
    pub fn of(mode: &str, value: Option<&str>) -> std::result::Result<Fingerprint, String> {
        match (mode, value) {
            ("full", None) => Ok(Fingerprint::Full),
            ("hash", None) => Ok(Fingerprint::Hash),
            ("none", None) => Ok(Fingerprint::None),
            ("custom", Some(v)) if !v.is_empty() => Ok(Fingerprint::Custom(v.to_string())),
            ("custom", _) => Err("--fingerprint-mode custom needs --fingerprint-value".to_string()),
            ("full" | "hash" | "none", Some(_)) => Err(format!("--fingerprint-value is read only with --fingerprint-mode custom, not {mode}")),
            (other, _) => Err(format!("--fingerprint-mode {other}: one of full, hash, custom, none")),
        }
    }
}

/// How strictly the server holds tool calls to their tools' schemas with a grammar (`--tool-strict`; vLLM's strict levels, docs/serve-api.md says how they map). A
/// request's own `strict` (on a tool's function, OpenAI's field) is honoured within it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Strict {
    /// No call is held: a forced call is opened by the prompt alone.
    Off,
    /// A forced call (`tool_choice` required or a function) is held; a call the model makes of its own accord is held where a tool of the request says `strict: true`.
    #[default]
    Forced,
    /// A forced call is held as at `Forced`; every other call is held to its envelope (vLLM's `function`): the call's markup and a function of the request, its
    /// arguments free but a tool's that says `strict: true`, which follow its schema.
    Function,
    /// Every call is held, forced or not, but where every tool of the request says `strict: false` (its own calls are then free).
    All,
}

impl Strict {
    pub const NAMES: [&'static str; 4] = ["off", "forced", "function", "all"];

    pub fn of(s: &str) -> Option<Strict> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Strict::Off),
            "forced" => Some(Strict::Forced),
            "function" => Some(Strict::Function),
            "all" => Some(Strict::All),
            _ => None,
        }
    }

    /// Why one of vLLM's other levels is not read as a level of Glyd's (they hold some calls otherwise), and the nearest: None for a name that is not vLLM's.
    pub fn not_vllm(s: &str) -> Option<&'static str> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(
                "vLLM's auto is not read as forced, the nearest: vLLM holds a forced call's arguments to the schema only where the tool says strict, Glyd's forced holds them always",
            ),
            "parameter" => Some(
                "vLLM's parameter is not read as all, the nearest: vLLM holds every call's arguments to the schema even where every tool says strict false, Glyd's all frees those calls",
            ),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        Strict::NAMES[self as usize]
    }

    /// Whether a forced call of a request with `tools` is held, and whether the calls the model makes of its own accord are (to their envelope alone at `Function`:
    /// `envelope`).
    fn holds(self, tools: &Tools) -> (bool, bool) {
        let says = |b: bool| tools.list.iter().filter_map(|t| t.get("function").and_then(|f| f.get("strict")).and_then(Value::as_bool)).any(|x| x == b);
        let all_false = tools.list.iter().all(|t| t.get("function").and_then(|f| f.get("strict")).and_then(Value::as_bool) == Some(false));
        match self {
            Strict::Off => (false, false),
            Strict::Forced => (true, says(true)),
            Strict::Function => (true, true),
            Strict::All => (true, !all_false),
        }
    }

    /// Whether the calls the model makes of its own accord are held to their envelope alone, their arguments free but a strict tool's (`constrain::Hold::free`).
    fn envelope(self) -> bool {
        self == Strict::Function
    }
}

impl Operator {
    /// The operator's default for thinking (`enable_thinking` among the default arguments): None where the template's own default holds.
    pub fn thinking(&self) -> Option<bool> {
        self.template_kwargs.iter().rev().find(|(k, _)| k == "enable_thinking").and_then(|(_, x)| x.as_bool())
    }

    /// Thinking off unless a request turns it on (`--no-think`).
    pub fn no_think() -> Operator {
        Operator { template_kwargs: vec![("enable_thinking".to_string(), Value::Bool(false))], ..Operator::default() }
    }

    /// The default arguments as a JSON object, and the table (for /v1/glyd/info and the fingerprint).
    fn json(&self) -> (Value, Value) {
        (Value::Object(self.template_kwargs.clone()), Value::Object(self.effort_map.clone()))
    }

    /// What requests are served with for the chat template `chat`: the operator's settings, its table from an effort to what the template is given made whole
    /// by the template's own (`Chat::effort_table`: each effort the template refuses given the nearest it takes), the operator's entry first where both name an
    /// effort.
    pub fn for_template(&self, chat: Option<&Chat>) -> std::borrow::Cow<'_, Operator> {
        let named = |e: &str| self.effort_map.iter().any(|(k, _)| k == e);
        let more: Vec<(String, Value)> = chat.map_or(&[][..], Chat::effort_table).iter().filter(|(e, _)| !named(e)).cloned().collect();
        if more.is_empty() {
            return std::borrow::Cow::Borrowed(self);
        }
        let mut op = self.clone();
        op.effort_map.extend(more);
        std::borrow::Cow::Owned(op)
    }
}

/// `request_of` on a server with the operator's defaults `op` for the chat template. The template's arguments, the later over the earlier: the operator's defaults, the
/// arguments the operator's table gives the request's `reasoning_effort`, the request's own `chat_template_kwargs`, then `reasoning_effort` itself (the effort the
/// table names for it, where it names one) and `documents`.
pub fn request_with(v: &Value, window: usize, defaults: &Params, op: &Operator) -> Request {
    let mut r = Request { max_new: window, ..Request::default() };
    let p = &mut r.params;
    *p = defaults.clone();
    if let Some(x) = num(v, "temperature") {
        // (a temperature above 0 and below 0.01 is 0.01, as vLLM holds it: only 0 is greedy)
        p.temperature = if x > 0.0 && x < 0.01 { 0.01 } else { x as f32 };
    }
    if let Some(x) = num(v, "top_p") {
        p.top_p = x as f32;
    }
    if let Some(x) = num(v, "top_k") {
        p.top_k = x.max(0.0) as usize;
    }
    if let Some(x) = num(v, "min_p") {
        p.min_p = x as f32;
    }
    if let Some(x) = num(v, "presence_penalty") {
        p.presence_penalty = x as f32;
    }
    if let Some(x) = num(v, "frequency_penalty") {
        p.frequency_penalty = x as f32;
    }
    if let Some(x) = num(v, "repetition_penalty") {
        p.repetition_penalty = x as f32;
    }
    p.seeded(num(v, "seed").filter(|&x| x != -1.0).map(|x| x as i64 as u64));
    p.logit_bias = logit_bias_of(v, usize::MAX).unwrap_or_default();
    if let Some(b) = v.get("ignore_eos").and_then(Value::as_bool) {
        r.ignore_eos = b;
    }
    if let Some(n) = num(v, "max_completion_tokens").or_else(|| num(v, "max_tokens")) {
        r.max_new = (n.max(1.0) as usize).min(window.max(1));
    }
    match v.get("stop") {
        Some(Value::String(s)) => r.stop.push(s.clone()),
        Some(Value::Array(a)) => r.stop.extend(a.iter().filter_map(|x| x.as_str().map(str::to_string))),
        _ => {}
    }
    r.stop_ids = ids_of(v, "stop_token_ids");
    r.include_stop = v.get("include_stop_str_in_output").and_then(Value::as_bool) == Some(true);
    r.skip_special = v.get("skip_special_tokens").and_then(Value::as_bool) != Some(false);
    p.min_tokens = num(v, "min_tokens").map_or(0, |x| x.max(0.0) as usize);
    // (`draft: false`: no speculative decoding for this request, its tokens made a step each; the same tokens, greedy or drawn)
    p.no_draft = v.get("draft").and_then(Value::as_bool) == Some(false);
    // (a chat whose last message is a person's: the next question goes on from here, and a tool's answer is in the middle of one)
    p.question = v.get("messages").and_then(Value::as_array).and_then(|m| m.last()?.get("role")?.as_str()) == Some("user");
    p.allowed = ids_of(v, "allowed_token_ids");
    samplers_into(v, p);
    // the operator's default arguments first: whatever the request gives goes over them (`enable_thinking` is the engine's own flag, as below)
    let mut by_default = None;
    for (k, x) in &op.template_kwargs {
        match (k.as_str(), x.as_bool()) {
            ("enable_thinking", Some(b)) => by_default = Some(b),
            _ => r.template_kwargs.push((k.clone(), x.clone())),
        }
    }
    // what the operator's table gives the request's effort: arguments (an object), or the effort the template is told in its place (a string)
    let effort = v.get("reasoning_effort").and_then(Value::as_str);
    let mapped = effort.and_then(|e| op.effort_map.iter().find(|(k, _)| k == e).map(|(_, x)| x));
    if let Some(Value::Object(args)) = mapped {
        for (k, x) in args {
            match (k.as_str(), x.as_bool()) {
                ("enable_thinking", Some(b)) => by_default = Some(b),
                _ => r.template_kwargs.push((k.clone(), x.clone())),
            }
        }
    }
    // `chat_template_kwargs` as vLLM takes them: each key a variable of the template (`enable_thinking` also sets the engine's own flag)
    if let Some(kw) = v.get("chat_template_kwargs").and_then(Value::as_object) {
        for (k, x) in kw {
            match (k.as_str(), x.as_bool()) {
                ("enable_thinking", Some(b)) => r.thinking = Some(b),
                _ => r.template_kwargs.push((k.clone(), x.clone())),
            }
        }
    }
    let named = r.thinking.is_some();
    // vLLM gives the template `reasoning_effort` and, where `enable_thinking` is not given, thinking on unless the effort is none; `documents` go to the template as they are
    if let Some(e) = effort.filter(|_| !matches!(mapped, Some(Value::Object(_)))) {
        let e = mapped.and_then(Value::as_str).unwrap_or(e);
        r.template_kwargs.push(("reasoning_effort".to_string(), Value::from(e)));
        if r.thinking.is_none() {
            r.thinking = Some(e != "none");
        }
    }
    r.thinking = r.thinking.or(by_default);
    // the thinking's budget: the request's (-1: no bound, whatever the server's), else the operator's. A budget of 0 is no thinking: the template is told so, unless
    // the request's own `chat_template_kwargs` say otherwise (a thinking the template still opens is closed at once: `thinking_of`)
    let asked = BUDGET_FIELDS.iter().find_map(|k| num(v, k));
    r.thinking_budget = match asked {
        Some(b) if b < 0.0 => None,
        Some(b) => Some(b as usize),
        None => op.reasoning_budget,
    };
    if r.thinking_budget == Some(0) && !named {
        r.thinking = Some(false);
    }
    if let Some(d @ Value::Array(_)) = v.get("documents") {
        r.template_kwargs.push(("documents".to_string(), d.clone()));
    }
    r
}

/// llama.cpp's breakers of a DRY run, where a request names none.
pub const DRY_BREAKERS: [&str; 4] = ["\n", ":", "\"", "*"];

/// The request's later samplers, by llama.cpp's fields (Ollama's options share them): `typical_p`, `top_n_sigma`, `xtc_probability` and `xtc_threshold`, `mirostat`
/// with `mirostat_tau` and `mirostat_eta`, `repeat_last_n` (-1: all the tokens), DRY's `dry_multiplier` (0: off), `dry_base`, `dry_allowed_length` and
/// `dry_penalty_last_n` (-1: all; 0: off), the dynamic temperature's `dynatemp_range` (0: off) and `dynatemp_exponent`, adaptive-p's `adaptive_target` (below 0:
/// off) and `adaptive_decay`, and `samplers`, their order. DRY's breakers are made tokens by `with_breakers`. The values are checked by `check_values`.
fn samplers_into(v: &Value, p: &mut Params) {
    for (k, x) in [
        ("typical_p", &mut p.typical_p),
        ("top_n_sigma", &mut p.top_n_sigma),
        ("xtc_probability", &mut p.xtc_probability),
        ("xtc_threshold", &mut p.xtc_threshold),
        ("mirostat_tau", &mut p.mirostat_tau),
        ("mirostat_eta", &mut p.mirostat_eta),
        ("dynatemp_range", &mut p.dynatemp_range),
        ("dynatemp_exponent", &mut p.dynatemp_exponent),
        ("adaptive_target", &mut p.adaptive_target),
        ("adaptive_decay", &mut p.adaptive_decay),
    ] {
        if let Some(n) = num(v, k) {
            *x = n as f32;
        }
    }
    if let Some(m) = num(v, "mirostat") {
        p.mirostat = m.clamp(0.0, 2.0) as u8;
    }
    if let Some(n) = num(v, "repeat_last_n") {
        p.repeat_last_n = (n >= 0.0).then_some(n as usize);
    }
    if let Some(m) = num(v, "dry_multiplier") {
        let last_n = num(v, "dry_penalty_last_n").unwrap_or(-1.0);
        p.dry = (m > 0.0 && last_n != 0.0).then(|| Dry {
            multiplier: m as f32,
            base: num(v, "dry_base").map_or(1.75, |x| x as f32),
            allowed_length: num(v, "dry_allowed_length").map_or(2, |x| x.max(0.0) as usize),
            last_n: (last_n > 0.0).then_some(last_n as usize),
            breakers: Default::default(),
        });
    }
    if let Ok(Some(order)) = samplers_of(v) {
        p.order = order;
    }
}

/// A request's `samplers`: a list of names, or a string of them (or of llama.cpp's letters); None where it has none.
fn samplers_of(v: &Value) -> std::result::Result<Option<Vec<crate::sampler::Stage>>, String> {
    match v.get("samplers") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => crate::sampler::order_of(s).map(Some),
        Some(Value::Array(a)) => match a.iter().map(Value::as_str).collect::<Option<Vec<&str>>>() {
            Some(names) => crate::sampler::order_of_names(&names).map(Some),
            None => Err("`samplers` must be a list of sampler names.".to_string()),
        },
        Some(_) => Err("`samplers` must be a list of sampler names, or a string of them.".to_string()),
    }
}

/// DRY's breakers (`dry_sequence_breakers`, else llama.cpp's) as the vocabulary's tokens whose text holds one, where the request has DRY on.
fn with_breakers(sh: &Shared, v: &Value, p: &mut Params) {
    if let Some(d) = p.dry.as_mut() {
        let words: Vec<String> = match v.get("dry_sequence_breakers").and_then(Value::as_array) {
            Some(a) => a.iter().filter_map(Value::as_str).map(str::to_string).collect(),
            None => DRY_BREAKERS.iter().map(|s| s.to_string()).collect(),
        };
        d.breakers = sh.tok.breakers(&words);
    }
}

/// vLLM's bounds on a request's bad words: the words (and their token sequences), and those sequences' tokens in all.
const MAX_BAD_WORDS: usize = 128;
const MAX_BAD_WORD_TOKENS: usize = 1024;

/// A request's `bad_words` as the token sequences the sampler takes out (`Params::bad_words`), made as vLLM makes them: each word, its start's white space taken
/// off, as it begins a text, and after a space where that is another first token and as many tokens; the counts held to vLLM's bounds, in its words.
fn bad_words_of(sh: &Shared, v: &Value) -> std::result::Result<Vec<Vec<u32>>, String> {
    let given = bad_ids_of(v)?;
    let words: Vec<&str> = match v.get("bad_words") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.iter().map(Value::as_str).collect::<Option<_>>().ok_or("`bad_words` must be a list of strings.")?,
        Some(_) => return Err("`bad_words` must be a list of strings.".to_string()),
    };
    let mut once: Vec<&str> = Vec::new();
    for w in words {
        if !once.contains(&w) {
            once.push(w);
        }
    }
    if once.len() > MAX_BAD_WORDS {
        return Err(format!("Too many bad_words: {}. The max number is {MAX_BAD_WORDS}.", once.len()));
    }
    let mut out: Vec<Vec<u32>> = given;
    for w in once {
        for space in [false, true] {
            let ids = sh.tok.encode_with(&format!("{}{}", if space { " " } else { "" }, w.trim_start()), false).map_err(|e| e.to_string())?;
            if ids.is_empty() {
                if space {
                    continue;
                }
                return Err("bad_words entries must tokenize to at least one token.".to_string());
            }
            if !space || out.last().is_some_and(|l| ids[0] != l[0] && ids.len() == l.len()) {
                out.push(ids);
            }
        }
    }
    // (none asked for, by either name)
    if out.is_empty() {
        return Ok(out);
    }
    if out.len() > MAX_BAD_WORDS {
        return Err(format!("Too many bad words after tokenization: {}. The max number is {MAX_BAD_WORDS}.", out.len()));
    }
    let total: usize = out.iter().map(Vec::len).sum();
    if total > MAX_BAD_WORD_TOKENS {
        return Err(format!("Too many total bad word tokens: {total}. The max is {MAX_BAD_WORD_TOKENS}."));
    }
    if let Some(t) = out.iter().flatten().find(|&&t| t as usize >= sh.vocab) {
        return Err(format!("bad_words: the token {t} is not in the vocabulary (size {})", sh.vocab));
    }
    Ok(out)
}

/// A request's `bad_words_token_ids`: words the reply may not write given as their tokens (a list of lists of ids), as a router that has made them so sends them.
fn bad_ids_of(v: &Value) -> std::result::Result<Vec<Vec<u32>>, String> {
    let bad = || "`bad_words_token_ids` must be a list of lists of token ids, each of at least one.".to_string();
    match v.get("bad_words_token_ids") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(words)) => words
            .iter()
            .map(|w| {
                let ids = w.as_array().filter(|l| !l.is_empty()).ok_or_else(bad)?;
                ids.iter().map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()).ok_or_else(bad)).collect()
            })
            .collect(),
        Some(_) => Err(bad()),
    }
}

/// A request's list of token ids (absent or null: none).
fn ids_of(v: &Value, k: &str) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for t in v.get(k).and_then(Value::as_array).unwrap_or(&[]).iter().filter_map(Value::as_u64) {
        if !out.contains(&(t as u32)) {
            out.push(t as u32);
        }
    }
    out
}

/// The request's `logit_bias` as vLLM takes it: an object whose keys are token ids (as strings) and whose values are numbers, each value held to -100..100; an id must be in the vocabulary. A later key of the
/// same id wins. The message says what is wrong, as vLLM's does.
pub fn logit_bias_of(v: &Value, vocab: usize) -> std::result::Result<Vec<(u32, f32)>, String> {
    let o = match v.get("logit_bias") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Object(o)) => o,
        Some(_) => return Err("logit_bias must be an object of token ids and numbers".to_string()),
    };
    let (mut out, mut not_ids, mut outside): (Vec<(u32, f32)>, Vec<&str>, Vec<i64>) = (Vec::new(), Vec::new(), Vec::new());
    for (k, x) in o {
        let Value::Number(n) = x else { return Err(format!("logit_bias: the value of {k:?} is not a number")) };
        let Ok(bias) = n.parse::<f64>() else { return Err(format!("logit_bias: the value of {k:?} is not a number")) };
        let Ok(id) = k.trim().parse::<i64>() else {
            not_ids.push(k);
            continue;
        };
        if id < 0 || id as usize >= vocab {
            outside.push(id);
            continue;
        }
        let bias = bias.clamp(-100.0, 100.0) as f32;
        match out.iter_mut().find(|(t, _)| *t == id as u32) {
            Some(e) => e.1 = bias,
            None => out.push((id as u32, bias)),
        }
    }
    if !not_ids.is_empty() {
        return Err(format!("logit_bias contains key(s) that cannot be converted to integer token IDs: {not_ids:?}"));
    }
    if !outside.is_empty() {
        return Err(format!("token_id(s) {outside:?} in logit_bias contain out-of-vocab token ids. Vocabulary size: {vocab}"));
    }
    Ok(out)
}

/// What is wrong in a request's values (a message as vLLM words it), before any work is done for it.
pub fn invalid(v: &Value, chat: bool, vocab: usize) -> Option<String> {
    api_of(v, chat, vocab).err()
}

/// The request fields this server does not do, each with the value that means it was not asked for (null is never a request): where a request has another value it is refused, in words, instead of ignored.
const NOT_DONE: &[(&str, &str)] = &[
    ("use_beam_search", "false"),
    ("return_prompt_text", "false"),
    ("return_token_offsets", "false"),
    ("return_assistant_tokens_mask", "false"),
    ("kv_transfer_params", "null"),
    ("ec_transfer_params", "null"),
    ("vllm_xargs", "null"),
    ("repetition_detection", "null"),
    ("chat_template", "null"),
    ("media_io_kwargs", "null"),
    ("prompt_embeds", "null"),
    ("functions", "null"),
    ("function_call", "null"),
    ("audio", "null"),
    ("prediction", "null"),
    ("web_search_options", "null"),
];

/// The fields of constrained decoding that are not done (the grammars' own, `constraint_spec`'s, are): where the server runs alone the grammar's whitespace is llguidance's, and its backend the only one.
const CONSTRAINED: &[&str] = &["guided_whitespace_pattern"];

/// Whether the request sets `name` to something other than null and `default`, the value that means it was not asked for.
fn asked(v: &Value, name: &str, default: &str) -> bool {
    v.get(name).is_some_and(|x| *x != Value::Null && json::parse(default).map_or(true, |d| *x != d))
}

/// What a request asks for that this server does not do, said instead of ignored (a client that asks for a JSON schema, a beam search or the prompt's log-probabilities and gets none of them would go on as if it had).
pub fn unsupported(v: &Value) -> Option<String> {
    let yet = "is not supported by this engine yet";
    // (the grammars are done, on every model: what is wrong with one is said)
    if let Err(why) = constraint_spec(v) {
        return Some(why);
    }
    for name in CONSTRAINED {
        if v.get(name).is_some_and(|x| *x != Value::Null) {
            return Some(format!("{name} (constrained decoding) {yet}"));
        }
    }
    if let Some((name, _)) = NOT_DONE.iter().find(|(n, d)| asked(v, n, d)) {
        return Some(format!("{name} {yet}"));
    }
    if let Err(why) = route_of(v, crate::vision::PREP.get()) {
        return Some(why);
    }
    // (a cache scope: vLLM's field, a string; one that is not would be no scope without a word)
    if v.get("cache_salt").is_some_and(|x| *x != Value::Null && x.as_str().is_none_or(str::is_empty)) {
        return Some("cache_salt must be a string that is not empty".to_string());
    }
    if v.get("best_of").and_then(Value::as_u64).is_some_and(|b| b > num(v, "n").map_or(1, |n| n as u64)) {
        return Some(format!("best_of more than n {yet}"));
    }
    None
}

/// What a request says of how its images are read (`mm_processor_kwargs`, vLLM's field): `fine_route`, whether a page's tiles are 256 tokens each or 64, of a
/// model that reads pages by two routes (`vision::PageCut`; Granite Docling's processor's own word). None: not said, the model's router picks it. Any other
/// word, and this one asked of any other model, is refused.
fn route_of(v: &Value, prep: Option<&crate::vision::Prep>) -> std::result::Result<Option<bool>, String> {
    let yet = "is not supported by this engine yet";
    let said = match v.get("mm_processor_kwargs") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(o)) => o,
        Some(_) => return Err("mm_processor_kwargs must be an object".to_string()),
    };
    let mut route = None;
    for (k, x) in said {
        match (k.as_str(), x) {
            (_, Value::Null) => {}
            ("fine_route", Value::Bool(b)) => match prep.and_then(|p| p.pages.as_ref()).is_some_and(|c| c.fine.is_some() || !*b) {
                true => route = Some(*b),
                false => return Err("mm_processor_kwargs: fine_route is of a model that reads pages by two routes, which this one does not".to_string()),
            },
            ("fine_route", _) => return Err("mm_processor_kwargs: fine_route must be true or false".to_string()),
            _ => return Err(format!("mm_processor_kwargs: {k} {yet}")),
        }
    }
    Ok(route)
}

/// The route of each page among `images` before its place in the prompt is made as long as its tokens: `said` (`route_of`), else the model's router's,
/// asked of the engine's thread (`Context::look`); pages longer than the context by their coarse route alone run through no tower: the prompt is refused
/// for its length. An image that is no page is left.
fn routed(sh: &Shared, images: &[Arc<crate::vision::Image>], said: Option<bool>) -> Result<()> {
    let too_long = images.iter().filter_map(|i| i.page.as_ref()).map(|p| p.least_tokens()).sum::<usize>() >= sh.window;
    for img in images {
        let Some(page) = &img.page else { continue };
        if let Some(fine) = said.or(too_long.then_some(false)) {
            page.decide(fine)?;
        }
        if let (true, Some(look)) = (page.open(), sh.rt.look.get()) {
            look(img)?;
        }
    }
    Ok(())
}

/// The model as OpenAI's list has it, and as Anthropic's does (`type`, `display_name`, `created_at`): the one object serves the clients of both. The name to
/// display is the catalog's, where it has one.
fn model_json(name: &str, window: usize) -> String {
    static CATALOG: std::sync::OnceLock<crate::models::Manifest> = std::sync::OnceLock::new();
    let created = now();
    format!(
        "{{\"id\":{},\"object\":\"model\",\"created\":{created},\"owned_by\":\"glyd\",\"max_model_len\":{window},\"type\":\"model\",\"display_name\":{},\"created_at\":\"{}\"}}",
        jstr(name),
        jstr(&crate::models::shown(name, CATALOG.get_or_init(crate::models::Manifest::load))),
        rfc3339(created)
    )
}

/// Another name of the model served (`--served-model-name`'s names after the first): the model's card under that name, the name it is served by as
/// its `root` (vLLM's list gives each served name a card of the one model).
fn alias_json(alias: &str, name: &str, window: usize) -> String {
    let created = now();
    format!(
        "{{\"id\":{0},\"object\":\"model\",\"created\":{created},\"owned_by\":\"glyd\",\"root\":{1},\"max_model_len\":{window},\"type\":\"model\",\"display_name\":{0},\"created_at\":\"{2}\"}}",
        jstr(alias),
        jstr(name),
        rfc3339(created)
    )
}

/// GET /v1/models' body: the model, its other names, then its LoRA adapters (`cards`, the last one's name `last_adapter`).
fn model_list(name: &str, window: usize, aliases: &[String], cards: Vec<String>, last_adapter: Option<&str>) -> String {
    let last = last_adapter.or(aliases.last().map(String::as_str)).unwrap_or(name);
    let data = std::iter::once(model_json(name, window)).chain(aliases.iter().map(|a| alias_json(a, name, window))).chain(cards).collect::<Vec<_>>().join(",");
    format!("{{\"object\":\"list\",\"data\":[{data}],\"has_more\":false,\"first_id\":{},\"last_id\":{}}}", jstr(name), jstr(last))
}

/// `--served-model-name`'s names: one, or several with commas between (the first is the name the model is served by). Each is 1 to 128 letters, digits
/// and `. _ - / : @ +`, beginning with a letter or a digit; at most 8, none twice. Err: why not, in words.
pub fn served_names(flag: &str) -> std::result::Result<Vec<String>, String> {
    let names: Vec<String> = flag.split(',').map(|n| n.trim().to_string()).collect();
    if names.len() > 8 {
        return Err(format!("{} names: at most 8", names.len()));
    }
    for (i, n) in names.iter().enumerate() {
        let b = n.as_bytes();
        if b.is_empty() || b.len() > 128 {
            return Err(format!("a name of {} characters: 1 to 128", b.len()));
        }
        if !b[0].is_ascii_alphanumeric() || !b.iter().all(|c| c.is_ascii_alphanumeric() || b"._-/:@+".contains(c)) {
            return Err(format!("`{}` is not a name: letters, digits and . _ - / : @ +, beginning with a letter or a digit", n.escape_default()));
        }
        if names[..i].contains(n) {
            return Err(format!("`{n}` is given twice"));
        }
    }
    Ok(names)
}

/// A time in seconds since 1970 as RFC 3339 in UTC (`2026-11-20T12:00:00Z`).
pub(crate) fn rfc3339(secs: u64) -> String {
    let (days, rest) = ((secs / 86400) as i64, secs % 86400);
    // (the civil date of a day count: Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + (month <= 2) as i64;
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest % 3600 / 60, rest % 60)
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The most tokens a request's `logprob_token_ids` may name (vLLM's `MAX_LOGPROB_TOKEN_IDS`).
const MAX_LOGPROB_IDS: usize = 256;

/// The most likeliest tokens a step's log-probabilities may list where the operator sets no other (vLLM's default `--max-logprobs`, OpenAI's limit).
pub const MAX_LOGPROBS: i64 = 20;

/// The most likeliest tokens a request's log-probabilities may ask for at a place (`top_logprobs`, a completion's `logprobs`, `prompt_logprobs`): `--max-logprobs`.
static MAX_LP: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(MAX_LOGPROBS);

/// `--max-logprobs` for this process (`MAX_LP`).
pub fn set_max_logprobs(n: i64) {
    MAX_LP.store(n, Ordering::Relaxed);
}

/// The server's cap on the likeliest tokens a place's log-probabilities list.
pub fn max_logprobs() -> i64 {
    MAX_LP.load(Ordering::Relaxed)
}

/// The grammar the reply must follow, compiled: its form (`constraint_spec`), or, where the call is forced (`tool_choice` a function or required) and the model's call format is one the grammars know, the call.
/// None where the request asks for neither.
fn constraint_of(sh: &Shared, v: &Value, api: &Api) -> std::result::Result<Option<Arc<crate::constrain::Constraint>>, String> {
    let standalone = STANDALONE.load(Ordering::Relaxed);
    let spec = constraint_spec(v)?;
    let forced = api.tools.as_ref().filter(|t| sh.operator.tool_strict.holds(t).0).and_then(|t| {
        // (Kimi-K3's, Gemma 4's and Muse's own markup: a forced call is not held by a grammar of the whole reply but by the calls' grammar, which lets go of the reply
        // after the call's block, where the family ends its message with tokens of its own: `calls_of`)
        let row = sh.chat.as_ref().map(|c| c.row()).filter(|r| r.turn.is_none())?;
        // (the grammar goes on from the opening the prompt ends with, as `chat_text_of` writes it)
        let (choice, opening) = forced_of(row, t, standalone);
        let named = match &choice {
            ToolChoice::Named(n) => Some(n.as_str()),
            _ => None,
        };
        crate::constrain::forced_grammar_with(&t.list, named, row, &opening?, Hold { ids: marks(sh).ids(), free: false }).map(Spec::Grammar)
    });
    // (a form the request names is refused where it cannot be held; a forced call is opened by the prompt all the same, and goes without the grammar)
    let call = spec.is_none();
    let Some(spec) = forced.or(spec) else { return Ok(None) };
    let g = match sh.tok.grammars(sh.vocab) {
        Ok(g) => g,
        Err(_) if call => return Ok(None),
        Err(e) => return Err(format!("constrained decoding is not available for this model: {e}")),
    };
    match g.compile(&spec) {
        Ok(c) => Ok(Some(c)),
        Err(_) if call => Ok(None),
        Err(e) => Err(format!("the reply's grammar: {e}")),
    }
}

/// The grammar of a request's tool calls where they alone are held (`constrain::Calls`): a call the model makes of its own accord, where the strict level holds it (`Strict`), in
/// the markup of the template's row as the model writes it; and the forced calls of the families whose replies are turns of a markup of their own (Muse's, Kimi-K3's, Gemma
/// 4's), whose call the prompt opens (the grammar holds the reply from its first token; a required call of Muse's is opened by the model, its block held from its mark), and
/// which the grammar lets go after the block, so that the family ends its message as it does. None where nothing is held, or the grammar cannot be made for the model's
/// tokenizer (the call then goes without it). An error in words where a tool's schema cannot be written in the family's call syntax (Gemma 4's, which is not JSON:
/// constrain/func.rs): the request is refused, not held to less than it asks.
fn calls_of(sh: &Shared, api: &Api) -> std::result::Result<Option<Arc<crate::constrain::Calls>>, String> {
    use crate::constrain::{try_auto_grammar, try_forced_grammar};
    let (Some(t), Some(whole)) = (api.tools.as_ref(), sh.chat.as_ref().map(|c| c.row())) else { return Ok(None) };
    let (forced, auto) = sh.operator.tool_strict.holds(t);
    let (muse, kimi, gemma) = (whole.turn == Some(tools::Turn::Muse), whole.turn == Some(tools::Turn::Kimi), whole.turn == Some(tools::Turn::Gemma));
    // (Inkling's calls have a grammar where its template's markup of them was derived, `tools::Row::of`: a call's name before its block and again in it)
    let inkling = whole.turn == Some(tools::Turn::Inkling);
    // (AliceAI's calls have no row of their markup to make a grammar from: `tools::Row::forces`)
    if (inkling && whole.raw.is_none()) || whole.turn == Some(tools::Turn::Alice) {
        return Ok(None);
    }
    // (the markup as the model writes it: Kimi-K3's tags, Gemma 4's calls and Inkling's blocks, which their readers pass on as hermes calls; a mark that is a special
    // token of the model's, its token: `marks`)
    let row = whole.markup();
    let marks = marks(sh);
    let ids = marks.ids();
    let hold = Hold { ids, free: false };
    let (open, close) = (row.call.open(), row.call.close());
    let envelope = Hold { free: sh.operator.tool_strict.envelope(), ..hold };
    // (the choice as the prompt was written for it: `chat_text_of`)
    let (choice, _) = forced_of(whole, t, STANDALONE.load(Ordering::Relaxed));
    let named = match &choice {
        ToolChoice::Named(n) => Some(n.as_str()),
        _ => None,
    };
    // (nothing held, or a tokenizer that makes no grammar: no schema is read, and none is refused)
    let held = match &choice {
        ToolChoice::Auto => auto,
        ToolChoice::Required | ToolChoice::Named(_) => forced && (muse || kimi || gemma || inkling),
        ToolChoice::None => false,
    };
    let Some(g) = held.then(|| sh.tok.grammars(sh.vocab).ok()).flatten() else { return Ok(None) };
    // (the grammar of a call from its opening mark; whether the reply begins inside a call; and that first call's grammar, where it is another)
    let (lark, started, first) = match &choice {
        ToolChoice::Auto if auto => (try_auto_grammar(&t.list, row, envelope)?, false, None),
        ToolChoice::Required if muse && forced => (try_auto_grammar(&t.list, row, hold)?, false, None),
        ToolChoice::Named(_) if muse && forced => {
            (row.forced(&choice).map(|o| try_forced_grammar(&t.list, named, row, &o, hold)).transpose()?.flatten(), true, None)
        }
        // (Kimi-K3's forced call: the prompt opens it, to its name or to the tool's: `xtml::forced`)
        ToolChoice::Required | ToolChoice::Named(_) if kimi && forced => {
            let opening = crate::xtml::forced(false, named);
            (opening.find(open).map(|at| try_forced_grammar(&t.list, named, row, &opening[at..], hold)).transpose()?.flatten(), true, None)
        }
        // (Gemma 4's forced call: the prompt opens it, to `call:` or to the function's arguments (`Row::forced` of its markup); Inkling's: to the head of a block, or
        // to the function's arguments; a call the model opens after it is held from its mark, as one it makes of its own accord)
        ToolChoice::Required | ToolChoice::Named(_) if (gemma || inkling) && forced => {
            let first = row.forced(&choice).map(|o| try_forced_grammar(&t.list, named, row, &o, hold)).transpose()?.flatten();
            let own: Vec<Value> = t
                .list
                .iter()
                .filter(|x| named.is_none_or(|n| x.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) == Some(n)))
                .cloned()
                .collect();
            (try_auto_grammar(&own, row, hold)?, true, first.map(Some))
        }
        _ => return Ok(None),
    };
    let Some(lark) = lark else { return Ok(None) };
    // (a grammar that does not compile: the call goes without it, but where the markup's own grammar compiles and the tools' schemas in it do not, which is said)
    let unheld = |why: String| -> std::result::Result<Option<Arc<crate::constrain::Calls>>, String> {
        let plain = try_auto_grammar(&t.list, row, Hold { ids, free: true }).ok().flatten();
        match plain.map(|p| g.compile(&Spec::Grammar(p))) {
            Some(Ok(_)) if gemma => {
                Err(format!("the tools' schemas cannot be held in this model's call syntax: {why}. Serve with --tool-strict off to let the calls go unheld"))
            }
            _ => Ok(None),
        }
    };
    let mut calls = match g.calls(&lark, open, close, ids) {
        Ok(c) => c,
        Err(why) => return unheld(why),
    };
    calls.started = started;
    calls.first = match first {
        None => None,
        Some(None) => return Ok(None),
        Some(Some(f)) => match g.compile(&Spec::Grammar(f)) {
            Ok(c) => Some(c),
            Err(why) => return unheld(why),
        },
    };
    // (a thinking is not read for calls: Gemma 4's is, a call's mark in its thought channel opens the call, as its reader reads it)
    calls.think = whole.reasoning.as_ref().filter(|_| !gemma).map(|(o, c)| (calls.mark(o), calls.mark(c), false));
    Ok(Some(Arc::new(calls)))
}

/// The marks of the model's calls and thinking that are special tokens of its tokenizer (`tools::Marks`): the grammar writes them as their tokens, the sampler and the
/// reader find them by their ids.
pub(crate) fn marks(sh: &Shared) -> tools::Marks {
    sh.chat.as_ref().map_or_else(tools::Marks::default, |c| tools::Marks::read_by(c.row(), &sh.tok))
}

/// The marks the reply's reader finds by their ids: the row's where the server reads the reply as the row has it, none where a family's reader reads its markup
/// first (Kimi-K3's, Gemma 4's, Muse's: their readers read text).
fn reader_marks(sh: &Shared) -> tools::Marks {
    match sh.chat.as_ref() {
        Some(c) if c.row().turn.is_none() => marks(sh),
        _ => tools::Marks::default(),
    }
}

/// `calls` for a prompt: the reply begins inside its thinking where the prompt ends inside it (with the thinking's own mark: Kimi-K3's think channel too).
fn calls_for(calls: &Option<Arc<crate::constrain::Calls>>, pr: &Prompt) -> Option<Arc<crate::constrain::Calls>> {
    let c = calls.as_ref()?;
    match &c.think {
        Some((o, cl, _)) if pr.in_thinking || pr.text.trim_end().as_bytes().ends_with(o) => {
            let mut inside = (**c).clone();
            inside.think = Some((o.clone(), cl.clone(), true));
            Some(Arc::new(inside))
        }
        _ => Some(c.clone()),
    }
}

/// What a request asks for beside its sampling: whether it streams and what the stream carries, how many choices, the log-probabilities.
struct Api {
    stream: bool,
    include_usage: bool,
    n: usize,
    /// The likeliest tokens a token's log-probabilities list (0: the chosen token's alone); None: none asked for.
    logprobs: Option<usize>,
    /// Log-probabilities name a token as `token_id:N` (vLLM's `return_tokens_as_token_ids`).
    as_ids: bool,
    /// The thinking is left out of the reply (vLLM's `include_reasoning: false`).
    hide_reasoning: bool,
    /// The functions the model may call, and how it chooses (a chat's).
    tools: Option<Tools>,
    /// The generation prompt is added (a chat's `add_generation_prompt`, true unless said), and whether the tokenizer adds its special tokens (`add_special_tokens`; unset: a chat's no, a plain prompt's yes).
    add_generation_prompt: bool,
    add_special: Option<bool>,
    /// A plain completion's `echo`: the prompt comes first in each choice's text.
    echo: bool,
    /// The id the reply is given (`request_id`).
    request_id: Option<String>,
    /// How many choices the request makes in all (its prompts times `n`), and the text each prompt's choices begin with where they echo it.
    total: usize,
    echo_texts: Vec<String>,
    /// How the prompt is cut where it is too long (`truncate_prompt_tokens`; Ollama's `truncate`): None, it is refused.
    cut: Option<overflow::Cut>,
    /// The least room for its reply that the request is served with where the context has less after the prompt than it asks for (`fit_max_tokens`): None, it is refused.
    fit: Option<usize>,
    /// A streamed reply says how far its prompt has been read (llama.cpp's `return_progress`): `prompt_progress` events (`progress_json`).
    progress: bool,
    /// The log-probabilities of the prompt's own tokens, with this many likeliest at each place (vLLM's `prompt_logprobs`; a plain completion's `echo` with
    /// `logprobs` asks for them too, with as many as its `logprobs`): its prompt is then read whole, a token a step (`sched::Seq::scoring`, #576).
    prompt_logprobs: Option<usize>,
    /// A streamed reply's deltas are sent every this many tokens (vLLM's `stream_interval`: the first token's at once, then each so many, and the end; `Held`); 1
    /// where the request does not say, or does not stream.
    stream_interval: usize,
    /// Every chunk of a streamed reply carries the usage so far (vLLM's `stream_options.continuous_usage_stats`, with `include_usage`), and each choice's prompt's
    /// tokens for it (set once the prompts are made).
    continuous_usage: bool,
    prompt_counts: Vec<usize>,
    /// The chat's last message is left open and the reply goes on with it (vLLM's `continue_final_message`: `Chat::render_continuing`).
    continuing: bool,
    /// The reply carries its tokens' ids and its prompt's (vLLM's `return_token_ids`), and each choice's prompt's ids for it (set once the prompts are made).
    token_ids: bool,
    prompt_ids: Vec<Vec<u32>>,
    /// The tokens of the reply another server began, which this request goes on with (`glyd_resume_token_ids`, #583; `resume_of`).
    resume: Vec<u32>,
    /// The tokens each place's log-probabilities list after the chosen one's, in place of the likeliest (vLLM's `logprob_token_ids`: `sampler::Params::logprob_ids`).
    logprob_ids: Vec<u32>,
}

impl Api {
    /// How the request's choices hand their replies on (`drive`).
    fn pace(&self) -> Pace {
        Pace { whole: !self.stream, every: self.stream_interval }
    }

    /// What a streamed chunk of choice `i` says of the usage, its reply `made` tokens so far: nothing, null where the last chunk has the usage (`include_usage`),
    /// or the usage so far where the request asks for it in every chunk (`continuous_usage_stats`, as vLLM sends it: the prompt's tokens and the choice's own).
    fn chunk_usage(&self, i: usize, made: usize) -> String {
        match (self.include_usage, self.continuous_usage) {
            (true, true) => format!(",\"usage\":{}", wire::usage_with(self.prompt_counts.get(i).copied().unwrap_or(0), made, 0, None)),
            (true, false) => ",\"usage\":null".to_string(),
            _ => String::new(),
        }
    }
}

/// Every log-probability answer names its tokens `token_id:N`, where a request does not say otherwise (`--return-tokens-as-token-ids`, vLLM's server flag): a
/// token that is not whole text alone (a piece of a character) is then had back from its id.
static TOKEN_IDS: AtomicBool = AtomicBool::new(false);

/// `--return-tokens-as-token-ids` for this process (`TOKEN_IDS`).
pub fn set_token_ids(on: bool) {
    TOKEN_IDS.store(on, Ordering::Relaxed);
}

/// The key of a request that goes on with a reply another server of the same model began (#583): the reply's tokens so far, as that server's stream
/// gave them (`return_token_ids`). The prompt is the request's own; these follow it as the reply's first tokens: a stream does not send them again (a
/// reply that is not streamed is the whole reply, read from all its tokens), they count
/// in `max_tokens` and in the usage, and the reply's state is as after them (its thinking and tool calls read, its grammar and stop strings where
/// they were, its seeded draws passed), so the next token is the one the first server was to write.
pub const RESUME: &str = "glyd_resume_token_ids";

/// A request's `glyd_resume_token_ids`: none, or a list of token ids (at most `RESUME_MOST`).
fn resume_of(v: &Value) -> std::result::Result<Vec<u32>, String> {
    let bad = || format!("`{RESUME}` must be a list of at most {RESUME_MOST} token ids.");
    match v.get(RESUME) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(a)) if a.len() <= RESUME_MOST => a.iter().map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()).ok_or_else(bad)).collect(),
        Some(_) => Err(bad()),
    }
}

/// The most tokens of a reply a request goes on with.
pub const RESUME_MOST: usize = 1 << 20;

/// Whether a request's log-probabilities name tokens by their ids: its `return_tokens_as_token_ids`, else the server's (`default`).
fn as_ids_of(v: &Value, default: bool) -> bool {
    v.get("return_tokens_as_token_ids").and_then(Value::as_bool).unwrap_or(default)
}

/// A request's integer field: absent or null is None; a number that is not whole is refused.
fn int_field(v: &Value, k: &str) -> std::result::Result<Option<i64>, String> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            match n.parse::<i64>().ok().or_else(|| n.parse::<f64>().ok().filter(|f| f.fract() == 0.0 && f.abs() < 9e18).map(|f| f as i64)) {
                Some(i) => Ok(Some(i)),
                None => Err(format!("`{k}` must be an integer.")),
            }
        }
        Some(_) => Err(format!("`{k}` must be an integer.")),
    }
}

/// A request's number field: absent or null is None; what is not a number is refused.
fn float_field(v: &Value, k: &str) -> std::result::Result<Option<f64>, String> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.parse::<f64>().map(Some).map_err(|_| format!("`{k}` must be a number.")),
        Some(_) => Err(format!("`{k}` must be a number.")),
    }
}

/// The ranges and types of the later samplers' fields (`samplers_into`), and their order's names.
fn check_samplers(v: &Value) -> std::result::Result<(), String> {
    for (k, lo, hi, range) in [
        ("typical_p", 0.0, 1.0, "(0, 1]"),
        ("xtc_probability", 0.0, 1.0, "[0, 1]"),
        ("xtc_threshold", 0.0, 1.0, "[0, 1]"),
        ("dry_multiplier", 0.0, f64::MAX, "[0, inf)"),
        ("dry_base", 1.0, f64::MAX, "[1, inf)"),
        ("mirostat_tau", 0.0, f64::MAX, "[0, inf)"),
        ("mirostat_eta", 0.0, f64::MAX, "[0, inf)"),
        ("dynatemp_range", 0.0, f64::MAX, "[0, inf)"),
        ("dynatemp_exponent", 0.0, f64::MAX, "[0, inf)"),
        ("adaptive_target", f64::MIN, 1.0, "(-inf, 1] (below 0: off)"),
        ("adaptive_decay", 0.0, 0.99, "[0, 0.99]"),
    ] {
        if let Some(x) = float_field(v, k)? {
            if !(x >= lo && x <= hi) || (k == "typical_p" && x == 0.0) {
                return Err(format!("{k} must be in {range}, got {x}."));
            }
        }
    }
    float_field(v, "top_n_sigma")?;
    if let Some(m) = int_field(v, "mirostat")? {
        if !(0..=2).contains(&m) {
            return Err(format!("mirostat must be 0 (off), 1 or 2, got {m}."));
        }
    }
    for k in ["repeat_last_n", "dry_penalty_last_n"] {
        if let Some(n) = int_field(v, k)? {
            if n < -1 {
                return Err(format!("{k} must be -1 (all the tokens), 0 (off) or more, got {n}."));
            }
        }
    }
    if let Some(n) = int_field(v, "dry_allowed_length")? {
        if n < 0 {
            return Err(format!("dry_allowed_length must be 0 or more, got {n}."));
        }
    }
    match v.get("dry_sequence_breakers") {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) if a.iter().all(|x| x.as_str().is_some()) => {}
        Some(_) => return Err("`dry_sequence_breakers` must be a list of strings.".to_string()),
    }
    samplers_of(v).map(|_| ())
}

/// The most stop strings a request may name (vLLM's bound is 4, OpenAI's too: this server takes more, for the stop words of a variant's or an Ollama client's
/// requests), and the most stop tokens (vLLM's).
const MAX_STOPS: usize = 64;
const MAX_STOP_IDS: usize = 128;

/// The ranges and types of the sampling fields, in vLLM's words (SamplingParams' own checks).
fn check_values(v: &Value, vocab: usize) -> std::result::Result<(), String> {
    if let Some(t) = float_field(v, "temperature")? {
        if t < 0.0 || t.is_nan() {
            return Err(format!("temperature must be non-negative, got {t}."));
        }
        if t > 2.0 {
            return Err(format!("temperature must be in [0, 2], got {t}."));
        }
    }
    if let Some(p) = float_field(v, "top_p")? {
        if !(p > 0.0 && p <= 1.0) {
            return Err(format!("top_p must be in (0, 1], got {p}."));
        }
    }
    if let Some(k) = int_field(v, "top_k")? {
        if k < -1 {
            return Err(format!("top_k must be 0 (disable), or at least 1, got {k}."));
        }
    }
    if let Some(p) = float_field(v, "min_p")? {
        if !(0.0..=1.0).contains(&p) {
            return Err(format!("min_p must be in [0, 1], got {p}."));
        }
    }
    for k in ["presence_penalty", "frequency_penalty"] {
        if let Some(x) = float_field(v, k)? {
            if !(-2.0..=2.0).contains(&x) {
                return Err(format!("{k} must be in [-2, 2], got {x}."));
            }
        }
    }
    if let Some(x) = float_field(v, "repetition_penalty")? {
        if x.is_nan() || x <= 0.0 {
            return Err(format!("repetition_penalty must be greater than zero, got {x}."));
        }
    }
    check_samplers(v)?;
    // (the engine's own field: false makes the request's steps plain ones, no speculative decoding)
    if !matches!(v.get("draft"), None | Some(Value::Null) | Some(Value::Bool(_))) {
        return Err("`draft` must be true or false.".to_string());
    }
    let max = match (int_field(v, "max_completion_tokens")?, int_field(v, "max_tokens")?) {
        (Some(m), _) | (None, Some(m)) => Some(m),
        _ => None,
    };
    if let Some(m) = max {
        if m < 1 {
            return Err(format!("max_tokens must be at least 1, got {m}."));
        }
    }
    if let Some(m) = int_field(v, "min_tokens")? {
        if m < 0 {
            return Err(format!("min_tokens must be greater than or equal to 0, got {m}."));
        }
        if let Some(max) = max.filter(|&x| m > x) {
            return Err(format!("min_tokens must be less than or equal to max_tokens={max}, got {m}."));
        }
    }
    int_field(v, "seed")?;
    match v.get("stop") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if !s.is_empty() => {}
        Some(Value::Array(a)) if a.iter().all(|x| matches!(x, Value::String(s) if !s.is_empty())) => {}
        Some(Value::String(_)) | Some(Value::Array(_)) => return Err("stop cannot contain an empty string.".to_string()),
        Some(_) => return Err("`stop` must be a string or a list of strings.".to_string()),
    }
    // (the stop strings and stop tokens a request may name, each counted once, in vLLM's words: its stop tokens' bound; its stop strings' bound is 4, this server's
    // more, for the stop words a variant's or an Ollama client's requests carry)
    for (k, most, name) in [("stop", MAX_STOPS, "stop strings"), ("stop_token_ids", MAX_STOP_IDS, "stop_token_ids")] {
        if let Some(Value::Array(a)) = v.get(k) {
            let mut once: Vec<&Value> = Vec::new();
            for x in a {
                if !once.contains(&x) {
                    once.push(x);
                }
            }
            if once.len() > most {
                return Err(format!("Too many {name}: {}. The max number is {most}.", once.len()));
            }
        }
    }
    for k in ["stop_token_ids", "allowed_token_ids"] {
        match v.get(k) {
            None | Some(Value::Null) => {}
            Some(Value::Array(a)) => {
                let mut outside = Vec::new();
                for x in a {
                    match x.as_i64() {
                        Some(t) if t >= 0 && (t as usize) < vocab => {}
                        Some(t) => outside.push(t),
                        None => return Err(format!("{k} must contain only integers.")),
                    }
                }
                if !outside.is_empty() {
                    return Err(format!("token_id(s) {outside:?} in {k} contain out-of-vocab token ids. Vocabulary size: {vocab}"));
                }
                if k == "allowed_token_ids" && a.is_empty() {
                    return Err("allowed_token_ids is not None and empty!".to_string());
                }
            }
            Some(_) => return Err(format!("`{k}` must be a list of token ids.")),
        }
    }
    if let Some(e) = v.get("reasoning_effort").filter(|e| **e != Value::Null) {
        if !matches!(e.as_str(), Some("none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max")) {
            return Err("`reasoning_effort` must be one of none, minimal, low, medium, high, xhigh, max.".to_string());
        }
    }
    for name in BUDGET_FIELDS {
        match v.get(name) {
            None | Some(Value::Null) => {}
            Some(Value::Number(n)) if n.parse::<i64>().is_ok_and(|b| b >= -1) => {}
            Some(_) => return Err(format!("`{name}` must be a non-negative integer or -1 for unlimited.")),
        }
    }
    Told::of(v)?;
    match v.get("documents") {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) if a.iter().all(|d| d.as_object().is_some_and(|o| o.iter().all(|(_, x)| matches!(x, Value::String(_))))) => {}
        Some(_) => return Err("`documents` must be a list of objects whose values are strings.".to_string()),
    }
    Ok(())
}

/// How many likeliest tokens a request asks each token's log-probabilities to list: a chat's `logprobs: true` with `top_logprobs`, a plain completion's `logprobs: N`, as vLLM reads them (and refuses the rest).
fn logprobs_asked(v: &Value, chat: bool, vocab: usize, cap: i64) -> std::result::Result<Option<usize>, String> {
    let (on, k) = if chat {
        let on = match v.get("logprobs") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => false,
            Some(Value::Bool(true)) => true,
            Some(_) => return Err("`logprobs` must be true or false.".to_string()),
        };
        let top = int_field(v, "top_logprobs")?;
        if let Some(t) = top {
            if t < 0 && t != -1 {
                return Err("`top_logprobs` must be a positive value or -1.".to_string());
            }
            if (t == -1 || t > 0) && !on {
                return Err("when using `top_logprobs`, `logprobs` must be set to true.".to_string());
            }
        }
        (on, top.unwrap_or(0))
    } else {
        match int_field(v, "logprobs")? {
            None => (false, 0),
            Some(k) if k < 0 && k != -1 => return Err("`logprobs` must be a positive value or -1.".to_string()),
            Some(k) => (true, k),
        }
    };
    if !on {
        return Ok(None);
    }
    if k == -1 || k > cap {
        return Err(format!("Requested sample logprobs of {}, which is greater than max allowed: {cap}", if k == -1 { vocab as i64 } else { k }));
    }
    Ok(Some(k as usize))
}

/// The operator's defaults of a streamed reply (`Operator`) where its request does not say: the tokens a delta carries (`--stream-interval`), and the usage in
/// every chunk and at the end (`--enable-force-include-usage`, which vLLM gives as if `stream_options` said both).
fn paced(api: &mut Api, v: &Value, op: &Operator) {
    if !api.stream {
        return;
    }
    if let (Some(n), None | Some(Value::Null)) = (op.stream_interval, v.get("stream_interval")) {
        api.stream_interval = n;
    }
    if op.force_usage {
        (api.include_usage, api.continuous_usage) = (true, true);
    }
}

fn api_of(v: &Value, chat: bool, vocab: usize) -> std::result::Result<Api, String> {
    logit_bias_of(v, vocab)?;
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let options = v.get("stream_options").filter(|o| !matches!(o, Value::Null) && !matches!(o, Value::Object(m) if m.is_empty())); // (null and {} are none: vLLM tests the dict's truth)
    if options.is_some() && !stream {
        return Err("Stream options can only be defined when `stream=True`.".to_string());
    }
    let n = int_field(v, "n")?.unwrap_or(1);
    if n < 1 {
        return Err(format!("n must be at least 1, got {n}."));
    }
    // (a request's choices are sequences of its own, each a user's turn: past the users the server runs at once they wait theirs. What bounds them is the
    // request's own limit, `MAX_CHOICES` sequences in all, the one /v1/glyd/info names)
    if n > MAX_CHOICES as i64 {
        return Err(format!("n must be at most {MAX_CHOICES}, got {n}. (This engine takes up to {MAX_CHOICES} sequences in a request.)"));
    }
    check_values(v, vocab)?;
    if chat && v.get("echo").and_then(Value::as_bool) == Some(true) {
        return Err("echo of a chat reply is not supported by this engine yet".to_string());
    }
    let hide_reasoning = v.get("include_reasoning").and_then(Value::as_bool) == Some(false);
    let cap = max_logprobs();
    let logprobs = logprobs_asked(v, chat, vocab, cap)?;
    // (vLLM's `logprob_token_ids`: the tokens each place's log-probabilities list after the chosen one's, in place of the likeliest; vLLM's checks, in its words)
    let logprob_ids: Vec<u32> = match v.get("logprob_token_ids") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => {
            let ids = a.iter().map(Value::as_i64).collect::<Option<Vec<i64>>>().ok_or("`logprob_token_ids` must be a list of token ids.")?;
            if !ids.is_empty() && logprobs.is_none() {
                return Err(format!("when using `logprob_token_ids`, `logprobs` must be set{}.", if chat { " to true" } else { "" }));
            }
            if ids.len() > MAX_LOGPROB_IDS {
                return Err(format!("Requested logprob_token_ids of length {}, which is greater than max allowed: {MAX_LOGPROB_IDS}", ids.len()));
            }
            let outside: Vec<i64> = ids.iter().copied().filter(|&t| t < 0 || t as usize >= vocab).collect();
            if !outside.is_empty() {
                return Err(format!("token_id(s) {outside:?} in logprob_token_ids contain out-of-vocab token ids. Vocabulary size: {vocab}"));
            }
            ids.into_iter().map(|t| t as u32).collect()
        }
        Some(_) => return Err("`logprob_token_ids` must be a list of token ids.".to_string()),
    };
    // (the prompt's log-probabilities: vLLM's field, or a plain completion's echo with logprobs, which lists the prompt's tokens first; a reply in pieces gives
    // them in none of its chunks yet, so a streamed one is refused)
    let echo = !chat && v.get("echo").and_then(Value::as_bool) == Some(true);
    let prompt_logprobs = match int_field(v, "prompt_logprobs")? {
        None => logprobs.filter(|_| echo),
        Some(k) if k == -1 || k > cap => {
            return Err(format!("Requested prompt logprobs of {}, which is greater than max allowed: {cap}", if k == -1 { vocab as i64 } else { k }))
        }
        Some(k) if k < 0 => return Err("`prompt_logprobs` must be a positive value or -1.".to_string()),
        Some(k) => Some(k as usize),
    };
    if prompt_logprobs.is_some() && stream {
        return Err(format!(
            "{} with stream is not supported by this engine yet: ask without stream",
            if echo && v.get("prompt_logprobs").is_none() { "logprobs with echo" } else { "prompt_logprobs" }
        ));
    }
    // (vLLM's: the tokens a streamed chunk holds; a reply that is not streamed does not read it)
    let stream_interval = match int_field(v, "stream_interval")? {
        None => 1,
        Some(n) if n >= 1 => n as usize,
        Some(n) => return Err(format!("stream_interval must be at least 1, got {n}.")),
    };
    let include_usage = options.and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    // (vLLM's `continue_final_message`: a chat's last message left open for the model to go on with, as a prefill of its reply; no generation prompt then)
    let continuing = match v.get("continue_final_message") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => chat,
        Some(_) => return Err("`continue_final_message` must be true or false.".to_string()),
    };
    if continuing && v.get("add_generation_prompt").and_then(Value::as_bool) == Some(true) {
        return Err("Cannot set both `continue_final_message` and `add_generation_prompt` to True.".to_string());
    }
    let tools = if chat { tools::tools_of(v)? } else { None };
    if continuing {
        if tools.as_ref().is_some_and(|t| matches!(t.choice, ToolChoice::Required | ToolChoice::Named(_))) {
            return Err("continue_final_message with a call that tool_choice requires is not supported: the reply would begin with the call".to_string());
        }
        if constraint_spec(v).ok().flatten().is_some() {
            return Err(
                "continue_final_message with a grammar for the reply (response_format, structured_outputs, a guided_ field, grammar) is not supported yet: \
                        the grammar would begin where the final message ends, not where it began"
                    .to_string(),
            );
        }
    }
    let token_ids = match v.get("return_token_ids") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`return_token_ids` must be true or false.".to_string()),
    };
    let resume = resume_of(v)?;
    if !resume.is_empty()
        && (continuing || v.get("echo").and_then(Value::as_bool) == Some(true) || v.get("prompt_logprobs").is_some_and(|p| !matches!(p, Value::Null)))
    {
        return Err("`glyd_resume_token_ids` goes on with a reply's own tokens: not with continue_final_message, echo or prompt_logprobs.".to_string());
    }
    Ok(Api {
        continuing,
        logprob_ids,
        resume,
        token_ids,
        prompt_ids: Vec::new(),
        stream_interval: if stream { stream_interval } else { 1 },
        stream,
        include_usage,
        // (vLLM's: with `include_usage` alone; without it the field does nothing)
        continuous_usage: include_usage && options.and_then(|o| o.get("continuous_usage_stats")).and_then(Value::as_bool) == Some(true),
        prompt_counts: Vec::new(),
        n: n as usize,
        logprobs: logprobs.filter(|_| !(chat && hide_reasoning)), // (as vLLM: a chat whose reasoning is hidden has no log-probabilities, which would spell it out token by token)
        as_ids: as_ids_of(v, TOKEN_IDS.load(Ordering::Relaxed)),
        hide_reasoning,
        prompt_logprobs,
        tools,
        add_generation_prompt: !continuing && v.get("add_generation_prompt").and_then(Value::as_bool) != Some(false),
        add_special: v.get("add_special_tokens").and_then(Value::as_bool),
        echo,
        request_id: v.get("request_id").and_then(Value::as_str).filter(|r| !r.is_empty()).map(str::to_string),
        total: n as usize,
        echo_texts: Vec::new(),
        cut: overflow::cut_of(v, chat)?,
        fit: match int_field(v, "fit_max_tokens")? {
            Some(n) if n < 1 => return Err(format!("fit_max_tokens must be at least 1, got {n}.")),
            n => n.map(|n| n as usize),
        },
        progress: match v.get("return_progress") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b && stream,
            Some(_) => return Err("`return_progress` must be true or false.".to_string()),
        },
    })
}

/// One prompt of a request: its ids, its text (what an echo says), whether it ends inside the thinking, and the opening of the reply where it is a call that is asked for.
struct Prompt {
    ids: Vec<u32>,
    text: String,
    in_thinking: bool,
    prefix: String,
    /// Its images in order, where the model reads them (`vision::PREP`): each one's place in `ids` its tokens.
    images: Vec<Arc<crate::vision::Image>>,
    /// The tokens a text too long to tokenize whole lost before `ids` were made, where the request asks for its prompt to be truncated
    /// (`Tok::encode_kept`): a plain completion's cut side, or the whole of a chat's (`ids` none: its turns are dropped to fit, `overflow::fitted`).
    dropped: usize,
}

/// The prompts of a request: a chat's one, or a plain completion's `prompt` as a string, a list of strings, a list of token ids or a list of those (each a prompt of its own, as vLLM takes them).
fn prompts_of(sh: &Shared, v: &Value, chat: bool, api: &Api, r: &Request) -> Result<Vec<Prompt>> {
    if chat {
        let (text, in_thinking, prefix, urls, segmented) = chat_text_of(sh, v, api, r)?;
        // (too long to tokenize whole, where the request asks for its prompt to be truncated: counted in pieces, its oldest turns then dropped to fit)
        if segmented.is_none() && api.cut.is_some() && sh.tok.over_most(&text) {
            let (_, total) = sh.tok.encode_kept(&text, api.add_special.unwrap_or(false), 0, true)?;
            return Ok(vec![Prompt { ids: Vec::new(), text, in_thinking, prefix, images: Vec::new(), dropped: total }]);
        }
        let mut ids = match segmented {
            Some(ids) => ids,
            // (the turns of the conversation that were read for a request before it are not read again)
            None if !api.add_special.unwrap_or(false) => sh.tok.encode_turns(&text, salt_of(v))?,
            None => sh.tok.encode_with(&text, true)?,
        };
        // (the images and clips read here, on the request's thread, each within the budget of memory for decoding media (`media::read`): each one's place
        // made as long as its tokens; the media in the order of their places)
        let mut images = Vec::new();
        if !urls.images.is_empty() || !urls.clips.is_empty() {
            // (as many as the operator lets a prompt carry, `--limit-mm-per-prompt`, fetched as it lets them be)
            let media = crate::vision::media();
            let (prep, hearing) = (crate::vision::PREP.get(), crate::audio::PREP.get());
            let pictures = match prep {
                Some(prep) if !urls.images.is_empty() => {
                    crate::vision::within(urls.images.len(), &media)?;
                    urls.images.iter().map(|u| media::image(prep, u, urls.images.len(), &media)).collect::<Result<Vec<_>>>()?
                }
                _ => Vec::new(),
            };
            let clips = match hearing {
                Some(h) if !urls.clips.is_empty() => {
                    crate::vision::within_clips(urls.clips.len(), &media)?;
                    urls.clips.iter().map(|s| media::clip(h, s, &media)).collect::<Result<Vec<_>>>()?
                }
                _ => Vec::new(),
            };
            routed(sh, &pictures, route_of(v, prep).map_err(|e| Error::of(crate::ffi::Kind::Request, e))?)?;
            let image_token = prep.map_or(u32::MAX, |p| p.image_token);
            (ids, images) = crate::vision::expand_media(&ids, image_token, hearing.map(|h| h.token), &pictures, &clips)?;
            if let Some(prep) = prep.filter(|_| !pictures.is_empty()) {
                prep.pages_marked(&ids)?;
            }
        }
        return Ok(vec![Prompt { ids, text, in_thinking, prefix, images, dropped: 0 }]);
    }
    let empty = || Error("Either prompt or prompt_embeds must be provided and non-empty.".into());
    let special = api.add_special.unwrap_or(true);
    let ids_of_list = |a: &[Value]| -> Result<Vec<u32>> {
        let ids: Option<Vec<u32>> = a.iter().map(|x| x.as_u64().filter(|&t| (t as usize) < sh.vocab).map(|t| t as u32)).collect();
        ids.ok_or_else(|| Error(format!("a prompt of token ids with one that is not a token of the vocabulary (size {})", sh.vocab)))
    };
    let from_text = |t: &str| -> Result<Prompt> {
        // (too long to tokenize whole, where the request asks for its prompt to be truncated: the kept side's tokens alone, `Tok::encode_kept`)
        if let Some(cut) = api.cut.filter(|_| sh.tok.over_most(t)) {
            let keep = overflow::keep_of(cut, v, sh.window);
            let (ids, total) = sh.tok.encode_kept(t, special, keep, !cut.right)?;
            return Ok(Prompt {
                text: sh.tok.decode(&ids)?,
                dropped: total.saturating_sub(ids.len()),
                ids,
                in_thinking: false,
                prefix: String::new(),
                images: Vec::new(),
            });
        }
        Ok(Prompt { ids: sh.tok.encode_with(t, special)?, text: t.to_string(), in_thinking: false, prefix: String::new(), images: Vec::new(), dropped: 0 })
    };
    let from_ids = |ids: Vec<u32>| -> Result<Prompt> {
        Ok(Prompt { text: sh.tok.decode(&ids)?, ids, in_thinking: false, prefix: String::new(), images: Vec::new(), dropped: 0 })
    };
    let wrong = || Error("`prompt` must be a string, a list of strings, a list of token ids or a list of lists of token ids".into());
    // `suffix`: the text that comes after the completion, for an editor's fill in the middle: the prompt is the text before it, and the model's own fill-in-the-middle tokens put the two in order
    match v.get("suffix") {
        None | Some(Value::Null) => {}
        Some(Value::String(sfx)) => {
            let Some(Value::String(prefix)) = v.get("prompt") else {
                return err("`suffix` goes with a `prompt` that is one string: the text before the completion");
            };
            let Some([pre, suf, mid]) = fim_tokens(&sh.tok) else {
                return err(
                    "this model has no fill-in-the-middle tokens (<|fim_prefix|>, <fim_prefix> or <｜fim▁begin｜>), so `suffix` cannot be served by it",
                );
            };
            let text = format!("{pre}{prefix}{suf}{sfx}{mid}");
            return Ok(vec![Prompt {
                ids: sh.tok.encode_with(&text, special)?,
                text: prefix.clone(),
                in_thinking: false,
                prefix: String::new(),
                images: Vec::new(),
                dropped: 0,
            }]);
        }
        Some(_) => return Err(Error("`suffix` must be a string".into())),
    }
    let prompts = match v.get("prompt") {
        Some(Value::String(t)) if !t.is_empty() => vec![from_text(t)?],
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(|x| matches!(x, Value::Number(_))) => vec![from_ids(ids_of_list(a)?)?],
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(|x| matches!(x, Value::String(_))) => {
            a.iter().filter_map(Value::as_str).map(from_text).collect::<Result<_>>()?
        }
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(|x| matches!(x, Value::Array(l) if !l.is_empty())) => {
            a.iter().filter_map(Value::as_array).map(|l| from_ids(ids_of_list(l)?)).collect::<Result<_>>()?
        }
        None | Some(Value::Null) | Some(Value::String(_)) => return Err(empty()),
        Some(Value::Array(a)) if a.is_empty() => return Err(empty()),
        _ => return Err(wrong()),
    };
    Ok(prompts)
}

/// The tokens a model writes a fill-in-the-middle prompt with, as (prefix, suffix, middle): `<prefix>TEXT BEFORE<suffix>TEXT AFTER<middle>`, the reply the text between; the first set the tokenizer has as one token each
/// (Qwen's and CodeGemma's `<|fim_prefix|>`, StarCoder's `<fim_prefix>`, DeepSeek-Coder's `<｜fim▁begin｜>`). None where it has none of them.
fn fim_tokens(tok: &Tok) -> Option<[&'static str; 3]> {
    const SETS: [[&str; 3]; 3] = [
        ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"],
        ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"],
        ["<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"],
    ];
    let added = tok.added_ids();
    SETS.into_iter().find(|set| set.iter().all(|t| tok.encode_with(t, false).is_ok_and(|ids| ids.len() == 1 && added.contains(&ids[0]))))
}

/// The request's messages as the chat template `c` reads them: `tools::template_messages_with`'s (a content of parts flattened to a string, as vLLM
/// makes it for a template that reads strings), but a message the client gave as parts of text alone handed on as those parts where the template
/// reads that role's content as a list of typed parts (`Chat::typed_roles`). A string stays a string. This is what transformers'
/// `apply_chat_template` gives a template, the form the client sent: Gemma 4's template writes `text | trim + ' '` for each part of a system message
/// and `content | trim` for a string, so the two are different prompts by a token, and Glyd flattened the first into the second. (vLLM hands this
/// template every content as parts, a plain string too, by its own reading of the template; a string here stays what the template's own branch for
/// strings writes.) A user's message with an image among its parts is handed on as typed parts too, the image a `{"type": "image"}`, where the
/// model reads images and the template writes such a part as the model's own place for an image (`Chat::image_part`, `tools::image_place`):
/// then the template's own branch for a list writes the turn, as the release's processor has it write one (Granite Vision's template writes a
/// string after eight spaces and a list's parts with none). `keep_first` and `keep_last`: the first message where it is a system one, and the
/// last, are left as text (the JSON rule is appended to the one, and a reply goes on from the other's text). A clip of audio (an `input_audio` or
/// `audio_url` part, where the model reads audio: `media`'s `hears`) is handed on as a `{"type": "audio"}` the same way, where the template writes
/// such a part as the model's place for a clip (`Chat::audio_part`, `tools::audio_place`: Muse Spark's `<|audio|>`).
pub(crate) fn messages_for(
    c: Option<&Chat>,
    v: &Value,
    media: Option<&mut tools::Media>,
    keep_first: bool,
    keep_last: bool,
) -> std::result::Result<Vec<Value>, String> {
    messages_for_place(c, v, media, keep_first, keep_last, tools::image_place())
}

/// `messages_for`, `place` the served model's place for an image.
fn messages_for_place(
    c: Option<&Chat>,
    v: &Value,
    media: Option<&mut tools::Media>,
    keep_first: bool,
    keep_last: bool,
    place: &str,
) -> std::result::Result<Vec<Value>, String> {
    let own = tools::without_client_line(v);
    let v = own.as_ref().unwrap_or(v);
    // (an image part as typed parts: where the model reads images and the template writes one as the model's place for an image; a clip likewise)
    let with_images = media.as_ref().is_some_and(|m| m.sees) && c.is_some_and(|c| c.writes_image_as(place));
    // (a template that writes every part as a turn of its own, Inkling 2's, writes a tool's message's images so too: a place inside its text would open
    // a user's turn there)
    let turns = with_images && c.is_some_and(|c| c.image_part().is_none());
    let with_audio = media.as_ref().is_some_and(|m| m.hears) && c.and_then(Chat::audio_part).is_some_and(|p| p == tools::audio_place());
    let mut messages = tools::template_messages_with(v, media)?;
    let typed = c.map_or([false; 3], Chat::typed_roles);
    if typed == [false; 3] {
        return Ok(messages);
    }
    let n = messages.len();
    let parts_of: Vec<Option<Vec<Value>>> = match with_images || with_audio {
        true => tools::text_parts(v).into_iter().zip(tools::media_parts(v, with_images, with_audio)).map(|(t, i)| t.or(i)).collect(),
        false => tools::text_parts(v),
    };
    for (i, (m, parts)) in messages.iter_mut().zip(parts_of).enumerate() {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("system" | "developer") => 0,
            Some("user") => 1,
            Some("assistant") => 2,
            Some("tool") if turns => 1,
            _ => continue,
        };
        if !typed[role] || (keep_first && i == 0 && role == 0) || (keep_last && i + 1 == n) {
            continue;
        }
        if let (Value::Object(pairs), Some(parts)) = (m, parts) {
            if let Some((_, content)) = pairs.iter_mut().find(|(k, _)| k == "content") {
                *content = Value::Array(parts);
            }
        }
    }
    Ok(messages)
}

/// The text of a chat prompt (the template's, with the tools, and a forced call's opening at its end), whether it ends inside the thinking, and that opening; its images' URLs and its
/// clips in order where the model reads images or audio (`vision::PREP`, `audio::PREP`); and its ids where the model's tokenizer makes them of the conversation's segments and not of the
/// text whole (Qwen4's: `qwen4_chat::ids`), else None.
#[allow(clippy::type_complexity)]
fn chat_text_of(sh: &Shared, v: &Value, api: &Api, r: &Request) -> Result<(String, bool, String, tools::Media, Option<Vec<u32>>)> {
    let mut urls = tools::Media { sees: crate::vision::PREP.get().is_some(), hears: crate::audio::PREP.get().is_some(), ..tools::Media::default() };
    let reads = urls.sees || urls.hears;
    let mut messages = messages_for(sh.chat.as_ref(), v, reads.then_some(&mut urls), json_rule(v).is_some(), api.continuing).map_err(Error)?;
    let standalone = STANDALONE.load(Ordering::Relaxed);
    let Some(c) = sh.chat.as_ref() else {
        // (a model with no template: lines of `role: text`)
        if api.tools.is_some() {
            return err("this model has no chat template, so it has no way to be told of tools");
        }
        let mut t = messages
            .iter()
            .map(|m| format!("{}: {}", m.get("role").and_then(Value::as_str).unwrap_or(""), m.get("content").and_then(Value::as_str).unwrap_or("")))
            .collect::<Vec<_>>()
            .join("\n");
        // (a last message left open: its line is where the reply goes on)
        if !api.continuing {
            t.push_str("\nassistant:");
        }
        return Ok((t, false, String::new(), urls, None));
    };
    // (the conversation as the template writes it, its last message left open where the request asks: `Chat::render_continuing`)
    let render = |m: &Value, o: &crate::chat::Options| if api.continuing { c.render_continuing(m, o) } else { c.render_json(m, o) };
    let mut o = r.template_options();
    o.add_generation_prompt = api.add_generation_prompt;
    let mut prefix = String::new();
    // (Kimi-K3's forced call: its opening, written after the template, by where the prompt ends)
    let mut xtml_call: Option<Option<String>> = None;
    if let Some(t) = api.tools.as_ref().filter(|t| !(standalone && t.choice == ToolChoice::None)) {
        if !c.mentions("tools") {
            return err("this model's chat template has no tools, or no tool-call format for them: a request with tools cannot be served here");
        }
        // (a template with no row of the table, whose markup could not be derived: refused with the reason, not guessed)
        if let Some(why) = c.tools_refused() {
            return err(why);
        }
        o.tools = Some(t.list.clone());
        let (choice, opening) = forced_of(c.row(), t, standalone);
        // (a family of which no call can be required says so, in its words)
        if let (ToolChoice::Required | ToolChoice::Named(_), Some(why)) = (&choice, c.row().forces()) {
            return err(why);
        }
        if c.is_xtml() {
            xtml_call = match &choice {
                ToolChoice::Required => Some(None),
                ToolChoice::Named(n) => Some(Some(n.clone())),
                _ => None,
            };
        }
        // (Gemma 4's own: the call's mark and `call:`, and for a named function its name and the `{` of its arguments, as its markup's row writes them; Inkling's:
        // a block's head, and for a named function its name, the call's mark and its object up to the arguments)
        let gemma = (c.is_gemma() || c.row().turn == Some(tools::Turn::Inkling)).then(|| c.row().markup().forced(&choice));
        // (Muse's: the message to the function, and for a named one its ATEM block opened)
        let muse = c.is_muse().then(|| match &choice {
            ToolChoice::Required => Some(" to=".to_string()),
            ToolChoice::Named(n) => c.row().forced(&choice).map(|p| format!(" to={n}<|message|>{p}")),
            _ => None,
        });
        let forced = gemma.or(muse).unwrap_or(opening).filter(|_| !c.is_xtml());
        if let Some(p) = forced {
            // a forced call is the reply's first words: the thinking is closed in the prompt, where the template can
            if c.mentions("enable_thinking") {
                o.kwargs.retain(|(k, _)| k != "enable_thinking");
                o.kwargs.push(("enable_thinking".to_string(), Value::Bool(false)));
            }
            prefix = p;
        }
    }
    // (a reply held to a grammar of its own, not a forced call's: where the model thinks first (its thinking not turned off, a family whose marks the server
    // follows) the grammar waits for the thinking to close (#568, `sampler::Gate`); else it begins at once, and the thinking is closed)
    let grammar_reply = r.params.constraint.is_some() && api.tools.as_ref().map_or(true, |t| t.choice == ToolChoice::None || t.choice == ToolChoice::Auto);
    // (a family whose answer does not follow the closing mark at once, Kimi-K3's response channel and Muse's message to the user, is given that opening after the
    // mark, before the grammar: `thinking_of`)
    // (vLLM's `enable_in_reasoning`: the grammar holds the reply from its first token and the prompt is left as the template writes it, the thinking open)
    let held_in_reasoning = grammar_reply && in_reasoning(v);
    // (Inkling's thinking is a block among others, closed by the mark that closes them all: a grammar does not wait for it, the reply is its answer)
    let blocks = c.row().turn == Some(tools::Turn::Inkling);
    let mut wait = grammar_reply && r.thinking != Some(false) && thinking_marks(sh).is_some() && !held_in_reasoning && !blocks;
    if let Some(rule) = json_rule(v) {
        if api.tools.is_some() {
            return err("response_format with tools is not supported yet: send one or the other");
        }
        // the rule goes in the system prompt (the template takes a system message first only), the thinking is closed and the answer begins with `{` (where a grammar holds it, the grammar writes the `{`)
        match messages.first_mut().filter(|m| m.get("role").and_then(Value::as_str) == Some("system")) {
            Some(Value::Object(m)) => {
                if let Some((_, Value::String(t))) = m.iter_mut().find(|(k, _)| k == "content") {
                    *t = format!("{t}\n\n{rule}");
                }
            }
            _ => messages.insert(0, tools::obj(vec![("role", Value::from("system")), ("content", Value::String(rule))])),
        }
        if !grammar_reply {
            prefix = "{".to_string();
        }
    }
    let close_thinking = |o: &mut crate::chat::Options| {
        if c.mentions("enable_thinking") {
            o.kwargs.retain(|(k, _)| k != "enable_thinking");
            o.kwargs.push(("enable_thinking".to_string(), Value::Bool(false)));
        }
    };
    if (grammar_reply && !wait && !held_in_reasoning) || (!prefix.is_empty() && xtml_call.is_none() && api.tools.is_none()) {
        close_thinking(&mut o);
    }
    let kept = wait.then(|| messages.clone());
    let closes = !wait && !api.continuing && o.kwargs.iter().any(|(k, x)| k == "enable_thinking" && x.as_bool() == Some(false));
    // (the conversation and the options the text is rendered from, where the tokenizer makes its ids of its segments: Qwen4's)
    let segmented = sh.tok.segmented() && !api.continuing;
    let mut rendered = segmented.then(|| (Value::Array(messages.clone()), o.clone()));
    // (the row's marks of the thinking: `<think>`, or what a row derived from the template found)
    let (think_open, think_close) = c.row().split_marks();
    // (a request of a chat that asks for no thinking, where the template writes how much of it before everything else: the prompt stays the chat's, and the thinking is closed at the reply)
    let names = c.thinking_names(&sh.operator.effort_map);
    let closed = match closes.then(|| efforts::before(v, &messages, &o.kwargs, &names)).flatten() {
        Some(kwargs) => {
            let as_before = crate::chat::Options { kwargs, ..o.clone() };
            let (on, off) = (render(&Value::Array(messages.clone()), &as_before)?, render(&Value::Array(messages.clone()), &o)?);
            efforts::closed(&on, &off, &think_open).map(|t| (t, as_before))
        }
        _ => None,
    };
    let mut text = match closed {
        Some((text, as_before)) => {
            rendered = rendered.map(|(m, _)| (m, as_before));
            text
        }
        None => {
            if !closes && r.thinking != Some(false) && c.mentions("reasoning_effort") {
                efforts::remember(v, &messages, &o.kwargs, &names);
            }
            render(&Value::Array(messages), &o)?
        }
    };
    let mut in_thinking = text.trim_end().ends_with(think_open.as_str());
    if let Some(messages) = kept {
        use crate::reader::ReaderKind;
        let left_open = matches!(
            ReaderKind::of(c.row(), &text),
            Some(ReaderKind::Kimi { in_think: true } | ReaderKind::Gemma { in_think: true } | ReaderKind::Muse { in_think: true, .. })
        );
        if !in_thinking && !left_open {
            // (a template that does not open the thinking: where the request turns it on, or the family thinks unasked, the prompt opens it as the model would
            // (`Row::thinking_opening`: `<think>`, Gemma 4's thought channel, Muse's message to itself); else the grammar begins at once)
            let opening = c.row().thinking_opening().filter(|_| r.thinking == Some(true) || (r.thinking.is_none() && c.row().thinks_unasked()));
            if let Some(open) = opening {
                text.push_str(open);
                // (a family with a reader of its own is told where the prompt left it by the prompt's end: `ReaderKind::of`)
                in_thinking = c.row().turn.is_none();
            } else {
                close_thinking(&mut o);
                if segmented {
                    rendered = Some((Value::Array(messages.clone()), o.clone()));
                }
                text = render(&Value::Array(messages), &o)?;
                in_thinking = text.trim_end().ends_with(think_open.as_str());
                wait = false;
            }
        }
    }
    // (a reply that must begin with a call or a JSON object, where the template has no switch for the thinking and opens it, as GLM-5.3-Flash's: closed
    // empty, as the template writes a turn without reasoning)
    if in_thinking && (!prefix.is_empty() || (grammar_reply && !wait && !held_in_reasoning)) && xtml_call.is_none() {
        text.push_str(&think_close);
        in_thinking = false;
    }
    // (Muse's answer is a message to the user, whose head the model writes after the generation prompt: where the reply is held to a grammar from its first token,
    // or must begin with a JSON object's brace, the prompt writes the head, since the grammar would not let the model write it and what follows no head is no answer)
    if c.is_muse() && ((grammar_reply && !wait) || (!prefix.is_empty() && api.tools.is_none())) {
        text.push_str(crate::reader::MUSE_ANSWER);
    }
    // (Inkling's answer is a text block, whose head the model writes: the prompt writes it where a grammar holds the reply from its first token or the reply
    // must begin with a brace, as Muse's above)
    if blocks && ((grammar_reply && !wait) || (!prefix.is_empty() && api.tools.is_none())) {
        text.push_str(&crate::reader::inkling_answer(&text));
    }
    if let Some(name) = xtml_call {
        // (the think channel closed empty where the prompt opened it, else the response the prompt opened)
        let in_think = text.ends_with(crate::conv::XTML_THINK);
        if !in_think && !text.ends_with("<|open|>response<|sep|>") {
            return err("this model's prompt does not end where its reply begins, so a call cannot be required of it");
        }
        prefix = crate::xtml::forced(in_think, name.as_deref());
    }
    // (a forced call whose head the prompt ends with already, Inkling's generation prompt: the head once)
    if let tools::Shape::Json { head, .. } = &c.row().markup().call {
        if blocks && !head.is_empty() && prefix.starts_with(head.as_str()) && text.ends_with(head.as_str()) {
            prefix.drain(..head.len());
        }
    }
    text.push_str(&prefix);
    let ids = rendered.and_then(|(m, o)| crate::qwen4_chat::ids(&sh.tok, &text, &m, &o, salt_of(v)));
    Ok((text, in_thinking, prefix, urls, ids))
}

/// How hard the model of a chat thinks, kept from one request of it to the next. A template that writes it in its first line (Qwen4's: "Reasoning effort is set to high.") makes another prompt, from
/// its first tokens on, of a request that asks for no thinking in the middle of a chat, as an agent does for the step after an answer that was all thinking: nothing of the chat is found in the cache
/// for it.
mod efforts {
    use super::*;

    /// The chats whose word is kept: of the longest unused none is.
    const CHATS: usize = 256;
    /// The most characters that two renderings may differ in, in one place: a word of a line.
    const WORD: usize = 64;

    /// The most of them that are of one scope: nobody's chats push out all of the others'.
    const EACH: usize = CHATS / 4;
    /// The most bytes that a chat's switches are, written as JSON.
    const SWITCHES: usize = 160;

    type Kwargs = Vec<(String, Value)>;
    static KEPT: std::sync::Mutex<Chats> = std::sync::Mutex::new(Chats(Vec::new()));

    /// The chats, the longest unused first: `CHATS` of them, each of a fixed number of bytes and `SWITCHES` at most.
    #[derive(Default)]
    struct Chats(Vec<Kept>);

    struct Kept {
        /// Who asks: as the pictures of a chat are kept (`media::image`), the caller's address, the key and the `cache_salt`.
        scope: [u8; 32],
        /// How the chat begins.
        begins: [u8; 32],
        /// The messages that its last request with thinking had: how many, and their digest.
        had: (usize, [u8; 32]),
        /// The switches of its thinking (`switches`), as JSON.
        said: Box<str>,
    }

    impl Chats {
        /// `one` in the place of what was known of its chat, and the longest unused let go where there are too many, of its own scope first. `one` with no switches: its chat is not known any more.
        fn put(&mut self, one: Kept) {
            self.0.retain(|x| (x.scope, x.begins) != (one.scope, one.begins));
            if one.said.is_empty() {
                return;
            }
            let of_it = |x: &Kept| x.scope == one.scope;
            let full = self.0.iter().filter(|x| of_it(x)).count() >= EACH;
            if full || self.0.len() >= CHATS {
                let at = self.0.iter().position(|x| !full || of_it(x)).unwrap_or(0);
                self.0.remove(at);
            }
            self.0.push(one);
        }

        fn get(&self, scope: &[u8; 32], begins: &[u8; 32]) -> Option<&Kept> {
            self.0.iter().find(|x| x.scope == *scope && x.begins == *begins)
        }
    }

    /// Of `kwargs` those that say whether and how hard the model thinks, by the `names` that a template has for it (`Chat::thinking_names`), as JSON. None: there is one that is not a short word, a
    /// number, a yes or a no, or they are longer than `SWITCHES` together; a client may write there what it likes, and that is not kept for it.
    fn switches(kwargs: &Kwargs, names: &[String]) -> Option<Box<str>> {
        let mut o = Vec::new();
        for (k, v) in kwargs.iter().filter(|(k, _)| names.contains(k)) {
            if matches!(v, Value::Array(_) | Value::Object(_)) || v.as_str().is_some_and(|s| s.len() > 32) {
                return None;
            }
            o.push((k.clone(), v.clone()));
        }
        let said = json::to_compact(&Value::Object(o));
        (said.len() <= SWITCHES).then(|| said.into())
    }

    /// `v` told to `h`: of a string of many bytes, a picture's, its length and its ends.
    fn tell(h: &mut sha2::Sha256, v: &Value) {
        use sha2::Digest;
        const ENDS: usize = 1024;
        match v {
            Value::String(s) if s.len() > 4 * ENDS => {
                h.update(b"long");
                h.update(s.len().to_le_bytes());
                h.update(&s.as_bytes()[..ENDS]);
                h.update(&s.as_bytes()[s.len() - ENDS..]);
            }
            Value::Array(a) => {
                h.update(b"[");
                h.update(a.len().to_le_bytes());
                a.iter().for_each(|x| tell(h, x));
            }
            Value::Object(o) => {
                h.update(b"{");
                h.update(o.len().to_le_bytes());
                o.iter().for_each(|(k, x)| {
                    h.update(k.len().to_le_bytes());
                    h.update(k);
                    tell(h, x);
                });
            }
            x => {
                let t = json::to_compact(x);
                h.update(t.len().to_le_bytes());
                h.update(t);
            }
        }
    }

    fn digest(messages: &[Value]) -> [u8; 32] {
        use sha2::Digest;
        let mut h = sha2::Sha256::new();
        messages.iter().for_each(|m| tell(&mut h, m));
        h.finalize().into()
    }

    /// Who asks (`Kept::scope`), and the digest of the messages up to the first of the user's. None: there is none yet.
    fn of(v: &Value, messages: &[Value]) -> Option<([u8; 32], [u8; 32])> {
        use sha2::Digest;
        let first = messages.iter().position(|m| m.get("role").and_then(Value::as_str) == Some("user"))?;
        let who = sha2::Sha256::new().chain_update(scope()).chain_update(salt_of(v).to_le_bytes()).chain_update(media::client().to_le_bytes());
        Some((who.finalize().into(), digest(&messages[..=first])))
    }

    /// The chat of `messages` was asked for a reply with thinking, the template given `kwargs`: its switches are kept, or nothing where they do not fit.
    pub(super) fn remember(v: &Value, messages: &[Value], kwargs: &Kwargs, names: &[String]) {
        let Some((scope, begins)) = of(v, messages) else { return };
        let one = Kept { scope, begins, had: (messages.len(), digest(messages)), said: switches(kwargs, names).unwrap_or_default() };
        KEPT.lock().unwrap_or_else(|e| e.into_inner()).put(one);
    }

    /// `now`, the template's arguments of this request, with the switches that the last request with thinking of this very chat had: the messages it had are the first ones here, and more have come
    /// since. None: no such chat is known.
    pub(super) fn before(v: &Value, messages: &[Value], now: &Kwargs, names: &[String]) -> Option<Kwargs> {
        let (scope, begins) = of(v, messages)?;
        let (had, said) = KEPT.lock().unwrap_or_else(|e| e.into_inner()).get(&scope, &begins).map(|x| (x.had, x.said.clone()))?;
        if had.0 >= messages.len() || digest(&messages[..had.0]) != had.1 {
            return None;
        }
        let kept = json::parse(&said).ok()?;
        let kept = kept.as_object()?.iter().map(|(k, x)| (k.to_string(), x.clone()));
        Some(now.iter().filter(|(k, _)| !names.contains(k)).cloned().chain(kept).collect())
    }

    /// The prompt `on`, whose end opens the thinking (`open`), with it closed as `off` has it, the same conversation with no thinking: where the two are the same but for one word, before the
    /// conversation (else a template drops or adds something of it by the switch, and `off` is what it means).
    pub(super) fn closed(on: &str, off: &str, open: &str) -> Option<String> {
        let (a, b) = (on.rfind(open)? + open.len(), off.rfind(open)? + open.len());
        let rest = off[b..].strip_prefix(&on[a..])?;
        let text = format!("{on}{rest}");
        let same = text.bytes().zip(off.bytes()).take_while(|(x, y)| x == y).count();
        let after = text.bytes().rev().zip(off.bytes().rev()).take_while(|(x, y)| x == y).count();
        let longest = text.len().max(off.len());
        // (the same altogether: the template says nothing of it, and `off` is as good)
        (!rest.is_empty() && same < off.len() && same + after + WORD >= longest && same < longest / 2).then_some(text)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Qwen4's template, whose first line says the effort: the prompt of a step without thinking is the chat's own, closed as the template closes it. A template that says nothing of the effort,
        /// or whose switch changes the conversation, keeps its own.
        #[test]
        fn a_step_without_thinking_keeps_the_chats_first_line() {
            let c = Chat::from_template(include_str!("../tests/fixtures/chat_qwen4.jinja")).unwrap();
            let chat = json::parse(r#"[{"role":"user","content":"fix the build"},{"role":"assistant","content":"done","reasoning_content":"hm"},{"role":"user","content":"and now the tests, all of them"}]"#).unwrap();
            let with = |kwargs: Kwargs| c.render_json(&chat, &crate::chat::Options { kwargs, ..crate::chat::Options::new(true) }).unwrap();
            let off = with(vec![("enable_thinking".into(), Value::Bool(false))]);
            for effort in ["low", "high", "xhigh"] {
                let on = with(vec![("enable_thinking".into(), Value::Bool(true)), ("reasoning_effort".into(), Value::from(effort))]);
                let got = closed(&on, &off, "<think>").unwrap();
                assert_eq!(got, format!("{on}</think>"));
                assert_eq!(got.replacen(&format!("set to {effort}."), "set to off.", 1), off);
            }
            assert_eq!(closed("<|user|>hi<|assistant|><think>", "<|user|>hi<|assistant|><think></think>", "<think>"), None, "nothing is said of it");
            let (on, off) = (format!("E high {} <think>", "the reasoning of a turn ".repeat(9)), "E off  <think></think>");
            assert_eq!(closed(&on, off, "<think>"), None, "the conversation is another one");
            assert_eq!(closed("no marks", "none here", "<think>"), None);
        }

        fn names() -> Vec<String> {
            ["reasoning_effort", "enable_thinking"].map(String::from).to_vec()
        }

        /// A chat is the same where the messages it had stand at the beginning of the present ones: not a new one that begins alike, nor one whose history was changed, nor another caller's.
        #[test]
        fn a_chats_effort_is_its_own() {
            let m = |s: &str| json::parse(s).unwrap().as_array().unwrap().to_vec();
            let v = |s: &str| json::parse(s).unwrap();
            // (a scope of this test's own)
            let me = v(r#"{"cache_salt":"a_chats_effort_is_its_own"}"#);
            let arg = |k: &str, x: &str| (k.to_string(), Value::from(x));
            let off = vec![("enable_thinking".to_string(), Value::Bool(false)), arg("lang", "fr")];
            let before = |v: &Value, m: &[Value]| before(v, m, &off, &names());
            let picture = "A".repeat(9000);
            let had = m(&format!(
                r#"[{{"role":"system","content":"a"}},{{"role":"user","content":[{{"image":"{picture}"}}]}},{{"role":"assistant","content":"c"}},{{"role":"user","content":"d"}}]"#
            ));
            let more = [&had[..], &m(r#"[{"role":"assistant","content":"e"},{"role":"user","content":"f"}]"#)].concat();
            assert_eq!(before(&me, &more), None);
            remember(&me, &had, &vec![arg("reasoning_effort", "low"), arg("lang", "de")], &names());
            // (its switches are the chat's, everything else is this request's)
            assert_eq!(before(&me, &more), Some(vec![arg("lang", "fr"), arg("reasoning_effort", "low")]), "the chat went on");
            assert_eq!((before(&me, &had), before(&me, &more[..2])), (None, None), "asked the same again, or a new one that begins alike");
            assert_eq!(before(&me, &m(r#"[{"role":"system","content":"a"}]"#)), None);
            let mut changed = more.clone();
            changed[2] = m(r#"[{"role":"assistant","content":"another"}]"#).remove(0);
            assert_eq!(before(&me, &changed), None, "its history was changed");
            let elsewhere = |ip: u128| media::within(ip, None, || before(&me, &more));
            assert_eq!((before(&v("{}"), &more), as_caller(Some("Bearer k"), || before(&me, &more)), elsewhere(7)), (None, None, None), "somebody else");
            // (it goes on with thinking, and then a step without)
            remember(&me, &more, &vec![arg("reasoning_effort", "high")], &names());
            assert_eq!(before(&me, &[&more[..], &had[2..]].concat()), Some(vec![arg("lang", "fr"), arg("reasoning_effort", "high")]));
            // switches that do not fit: the chat is not known any more, and nothing old is said of it
            remember(&me, &more, &vec![arg("reasoning_effort", &"x".repeat(33))], &names());
            assert_eq!(before(&me, &[&more[..], &had[2..]].concat()), None);
            assert_eq!((digest(&had) == digest(&more[..4]), digest(&had) == digest(&had[..3])), (true, false));
        }

        /// What is kept has an end, whatever is sent: only the switches, short ones, of so many chats, and of one scope a part of them.
        #[test]
        fn what_is_kept_of_the_chats_has_an_end() {
            let long = "x".repeat(1 << 20);
            let arg = |k: &str, x: Value| (k.to_string(), x);
            let all =
                vec![arg("reasoning_effort", Value::from("low")), arg("documents", Value::from(long.as_str())), arg("enable_thinking", Value::Bool(true))];
            assert_eq!(switches(&all, &names()).as_deref().map(|s| (s.contains("documents"), s.contains("low"), s.len() < 64)), Some((false, true, true)));
            for bad in [Value::from("x".repeat(33).as_str()), Value::Array(vec![Value::Bool(true)]), json::parse(r#"{"a":1}"#).unwrap()] {
                assert_eq!(switches(&vec![arg("reasoning_effort", bad)], &names()), None);
            }
            let (many, n): (Vec<String>, Value) = ((0..40).map(|i| format!("thinking_{i}")).collect(), Value::from("on"));
            assert_eq!(switches(&many.iter().map(|k| arg(k, n.clone())).collect(), &many), None, "each short, and too many");
            let mut k = Chats::default();
            let one = |scope: u8, chat: usize| {
                let mut begins = [0u8; 32];
                begins[..8].copy_from_slice(&chat.to_le_bytes());
                Kept { scope: [scope; 32], begins, had: (1, [0; 32]), said: "{}".into() }
            };
            k.put(one(1, 0));
            (0..5000).for_each(|i| k.put(one(2, i)));
            assert_eq!((k.0.len(), k.get(&[1; 32], &one(1, 0).begins).is_some(), k.get(&[2; 32], &one(2, 4999).begins).is_some()), (EACH + 1, true, true));
            (3..200u8).for_each(|s| (0..9).for_each(|i| k.put(one(s, i))));
            assert_eq!(k.0.len(), CHATS);
        }
    }
}

/// The tokens of the marks that open and close the model's thinking (`tools::Row::reasoning`), made once and kept: None for a model with no chat template or no
/// thinking, and for one whose closing mark does not begin and end with a token of its own (an added token), since a mark written in the vocabulary's ordinary
/// pieces is split otherwise by what stands beside it and cannot be told by its tokens. Such a model takes a budget and is not held to it.
fn thinking_marks(sh: &Shared) -> Option<&(Vec<u32>, Vec<u32>)> {
    sh.rt.thinking_marks.get_or_init(|| crate::conv::thinking_ids(sh.chat.as_ref()?.row(), &sh.tok)).as_ref()
}

/// What the scheduler follows of a chat reply's thinking (`sched::Thinking`): the marks' tokens, whether the prompt ends inside the thinking, the request's budget, and
/// a count of its own for the request's usage. None: a plain completion, a model with no marks to follow, or a reply begun by a forced call or held to a grammar
/// from its first token (its thinking is closed in the prompt, and the reply is the answer from its first token). A reply held to a grammar that waits for the
/// thinking to close begins inside it: its grammar starts at the closing mark (`sampler::Gate`), which a budget puts where the thinking runs past it.
///
/// `told`: what the request says of a prompt it gives as it is (`Told`), whose chat template was applied elsewhere: a plain completion's thinking is followed
/// only where it says so.
fn thinking_of(sh: &Shared, chat: bool, pr: &Prompt, r: &Request, held_in_reasoning: bool, told: Told) -> Option<Thinking> {
    if (!chat && matches!(told, Told::Nothing | Told::Ended)) || !pr.prefix.is_empty() {
        return None;
    }
    let (open, close) = thinking_marks(sh)?;
    // (inside where the prompt ends in the opening mark: Qwen3.5's `<think>\n`, or the think channel of Kimi-K3 or the thought channel of Gemma 4 left open)
    use crate::reader::ReaderKind;
    let row = sh.chat.as_ref()?.row();
    let left_open = matches!(
        ReaderKind::of(row, &pr.text),
        Some(ReaderKind::Kimi { in_think: true } | ReaderKind::Gemma { in_think: true } | ReaderKind::Muse { in_think: true, .. })
    );
    let inside = match told {
        Told::Begun => true,
        Told::Look if !chat => still_open(&pr.ids, open, close),
        _ => pr.in_thinking || left_open,
    };
    if r.params.constraint.is_some() && (!inside || held_in_reasoning) {
        return None;
    }
    // (the operator's message where the budget ends the thinking: its tokens before the closing mark)
    let message = sh.operator.budget_message.as_deref().and_then(|m| sh.tok.encode_with(m, false).ok()).unwrap_or_default();
    // (a reply held to a grammar, of a family whose answer does not follow the closing mark at once: what the family writes between the two is put after the mark,
    // and the grammar holds from the token after it)
    let after = match (r.params.constraint.is_some(), row.answer_opening()) {
        (true, opening) if !opening.is_empty() => sh.tok.encode_with(opening, false).ok()?,
        _ => Vec::new(),
    };
    Some(Thinking { open: open.clone(), close: close.clone(), inside, budget: r.thinking_budget, count: Arc::default(), message, after })
}

/// What a request says of the thinking of a prompt it gives as it is (`reasoning_ended`, vLLM's name for it): a router that applied the chat template itself and
/// sends the tokens knows what the template left open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Told {
    /// It says nothing: a plain completion's thinking is not followed.
    Nothing,
    /// `true`: the reply is the answer from its first token.
    Ended,
    /// `false`: the reply begins inside the thinking.
    Begun,
    /// `"prompt"`: the prompt's own tokens say it (its last mark of the thinking is an opening one, or not).
    Look,
}

impl Told {
    fn of(v: &Value) -> std::result::Result<Told, String> {
        match v.get("reasoning_ended") {
            None | Some(Value::Null) => Ok(Told::Nothing),
            Some(Value::Bool(true)) => Ok(Told::Ended),
            Some(Value::Bool(false)) => Ok(Told::Begun),
            Some(Value::String(s)) if s == "prompt" => Ok(Told::Look),
            Some(_) => Err("`reasoning_ended` must be true, false or \"prompt\" (the prompt's own tokens say it).".to_string()),
        }
    }
}

/// Whether the last of the thinking's marks in `ids` opens it.
fn still_open(ids: &[u32], open: &[u32], close: &[u32]) -> bool {
    let last = |mark: &[u32]| (!mark.is_empty()).then(|| ids.windows(mark.len()).rposition(|w| w == mark)).flatten();
    match (last(open), last(close)) {
        (Some(o), Some(c)) => o > c,
        (o, _) => o.is_some(),
    }
}

/// The LoRA adapter a request runs with (`sched::Reply::adapter`): the served adapter its `model` names (src/lora.rs `Set::select`: vLLM's way, an
/// adapter is a model's name), else the server's default (a variant served by its own name runs with its adapter, Ollama's way; else the base model).
fn adapter_of(sh: &Shared, v: &Value) -> u32 {
    sh.rt.adapters.select(v.get("model").and_then(Value::as_str))
}

/// The name a reply gives as its `model`: the LoRA adapter the request `v` runs with (`adapter_of`), as vLLM's replies name it; else the model served. Every
/// API's reply says it so: chat and completions, Anthropic's Messages, the Responses API and Ollama's chat and generate.
pub(crate) fn reply_name(sh: &Shared, v: &Value) -> String {
    let adapter = adapter_of(sh, v);
    sh.rt.adapters.name(adapter).unwrap_or_else(|| sh.name.clone())
}

/// `o`, an OpenAI-shaped request another API's request `v` was turned into (Anthropic's, Ollama's, the Responses API's), with `v`'s `model` where `o` has none:
/// the adapter a request names is selected by it on every API (`adapter_of`).
pub(crate) fn with_model(mut o: Value, v: &Value) -> Value {
    if let (Value::Object(m), Some(name)) = (&mut o, v.get("model").filter(|x| x.as_str().is_some())) {
        if !m.iter().any(|(k, _)| k == "model") {
            m.push(("model".to_string(), name.clone()));
        }
    }
    o
}

/// The served adapters as `/v1/models` lists them beside the model: each one a model whose `parent` is the model served and whose `root` is its
/// directory (vLLM's cards of its `--lora-modules`), in the OpenAI and Anthropic shapes `model_json` has. A variant's adapter served under the variant's
/// own name (`glyd serve VARIANT`) is the model listed, not another.
fn adapter_cards(rt: &crate::runtime::context::Context, base: &str) -> Vec<String> {
    let created = now();
    rt.adapters
        .get()
        .map(|set| {
            set.list
                .iter()
                .filter(|a| a.name != base)
                .map(|a| {
                    format!(
                        "{{\"id\":{0},\"object\":\"model\",\"created\":{created},\"owned_by\":\"glyd\",\"root\":{1},\"parent\":{2},\"type\":\"model\",\"display_name\":{0},\"created_at\":\"{3}\"}}",
                        jstr(&a.name),
                        jstr(&a.dir),
                        jstr(base),
                        rfc3339(created)
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

thread_local! {
    /// The scope that the request this thread answers was put into by its line (`Req::scope`).
    static PUT_INTO: std::cell::Cell<Option<[u8; 32]>> = const { std::cell::Cell::new(None) };
}

/// `f` run as a request that was put into `scope`, on its own thread: `salt_of` joins it with what the body says.
fn put_into<T>(scope: Option<[u8; 32]>, f: impl FnOnce() -> T) -> T {
    let before = PUT_INTO.with(|c| c.replace(scope));
    let r = f();
    PUT_INTO.with(|c| c.set(before));
    r
}

/// A request's cache scope: the digest of its `cache_salt` (vLLM's field: a string a caller, or the gateway before the callers, gives; the same string, the same scope), 0
/// where it has none. Never 0 for a salt, so no salt is the scope of the requests that have none. One that was put into a scope (`put_into`) is in that one, and by its `cache_salt` in a part of it.
fn salt_of(v: &Value) -> u64 {
    use sha2::Digest;
    let own = v.get("cache_salt").and_then(Value::as_str).filter(|s| !s.is_empty());
    let digest: [u8; 32] = match (PUT_INTO.with(|c| c.get()), own) {
        (None, None) => return 0,
        (None, Some(s)) => key_digest(s),
        (Some(scope), s) => sha2::Sha256::new().chain_update(b"put into\0").chain_update(scope).chain_update(s.unwrap_or("")).finalize().into(),
    };
    u64::from_le_bytes(digest[..8].try_into().expect("8 bytes")) | 1
}

/// A request's `priority` (vLLM's field, an integer the size of vLLM's, int32: the lower is served first; 0 where it is not set or null), or what is wrong with it.
/// Read where the server serves by priority (`on`: `--scheduling-policy priority`); else one other than 0 is refused, as vLLM says it is where the model is not
/// served by priority, never ignored.
fn priority_of(v: &Value, on: bool) -> std::result::Result<i32, String> {
    let p = match v.get("priority") {
        None | Some(Value::Null) => return Ok(0),
        // (a whole number written as a float, 2.0, is the integer, as vLLM's request reads it)
        Some(Value::Number(n)) => n
            .parse::<i64>()
            .ok()
            .or_else(|| n.parse::<f64>().ok().filter(|x| x.fract() == 0.0 && x.abs() < 1e18).map(|x| x as i64))
            .and_then(|p| i32::try_from(p).ok()),
        Some(_) => None,
    };
    match p {
        None => Err(format!("priority must be an integer from {} to {}", i32::MIN, i32::MAX)),
        Some(p) if p != 0 && !on => Err(format!("Got priority {p} but priority scheduling is not enabled: the server's --scheduling-policy priority reads it")),
        Some(p) => Ok(p),
    }
}

/// A request's `priority` (`priority_of`) as its API key may use it (`ops::KeyRule::priorities`, `--key-policy`, served by priority): one it names outside its
/// key's range is refused (what is wrong, answered 400); one it does not name is 0 brought into the range.
fn priority_in(sh: &Shared, v: &Value, key: u64) -> std::result::Result<i32, String> {
    let a = sh.rt.admission();
    let p = priority_of(v, a.priority)?;
    match a.keys.as_ref().and_then(|k| k.rule(key).priorities).filter(|_| a.priority) {
        Some((lo, hi)) if v.get("priority").is_none_or(|x| *x == Value::Null) => Ok(p.clamp(lo, hi)),
        Some((lo, hi)) if p < lo || p > hi => Err(format!("priority {p} is outside the range this API key may use, {lo} to {hi} (the server's --key-policy)")),
        _ => Ok(p),
    }
}

thread_local! {
    /// The key of the request this thread answers (`caller_of`; 0: none): the sequences it sends carry it (`Remote::start_in`), and its priority is held to it.
    static CALLER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The scope of the request this thread answers (`key_scope` of its key): the requests it begins are found by their id under it alone (`Track`).
    static SCOPE: std::cell::Cell<[u8; 32]> = const { std::cell::Cell::new([0; 32]) };
}

/// A request's key as the scheduler tells keys apart (`ops::key_id`): of its bearer token (`Authorization`, or Anthropic's `x-api-key`, which the head reads as
/// one), as `key_scope` reads it; 0 where it carried none.
pub(crate) fn caller_of(auth: Option<&str>) -> u64 {
    match auth.and_then(|a| a.split_once(' ')).filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer")) {
        Some((_, token)) => crate::ops::key_id(token),
        None => 0,
    }
}

/// `f` run as the request whose `Authorization` is `auth`, on its own thread: what it sends the scheduler carries its key (`CALLER`).
fn as_caller<T>(auth: Option<&str>, f: impl FnOnce() -> T) -> T {
    let before = CALLER.with(|c| c.replace(caller_of(auth)));
    let scope = SCOPE.with(|c| c.replace(key_scope(auth)));
    let r = f();
    CALLER.with(|c| c.set(before));
    SCOPE.with(|c| c.set(scope));
    r
}

/// The key scope of the request this thread answers (`as_caller`).
fn scope() -> [u8; 32] {
    SCOPE.with(|c| c.get())
}

/// The key of the request this thread answers (`as_caller`).
fn caller() -> u64 {
    CALLER.with(|c| c.get())
}

/// The seconds a request asks what it leaves in the cache to be held (`sched::Submit::pin`): `cache_pin_seconds`, which the Anthropic endpoint sets from a request's
/// `cache_control` (and any request may carry); an hour at most.
fn pin_of(v: &Value) -> u32 {
    num(v, "cache_pin_seconds").map_or(0, |x| x.clamp(0.0, 3600.0) as u32)
}

/// A sequence's handle as its request may read it: what the sequence found in the cache is told (`Handle::cached`, for the usage) to a request with a cache scope of its
/// own, which can have found only what its scope left. A request with none is told nothing (0, as before these counts were kept) unless the operator has said that every
/// caller is one user (`Context::tell_cached`): the cache serves it all the same, from what any such request left, and a count would let one caller learn how another's
/// prompt begins (docs/serve-api.md).
fn told(sh: &Shared, salt: u64, mut h: Handle) -> Handle {
    if salt == 0 && !sh.rt.tell_cached.load(Ordering::Relaxed) {
        h.cached = Arc::new(AtomicU32::new(0));
        h.created = Arc::new(AtomicU32::new(0));
    }
    h
}

/// The prompt tokens a request's sequences found in the cache (`Handle::cached` of each prompt's first choice), read when they have ended.
fn cached_tokens(found: &[Arc<AtomicU32>]) -> usize {
    found.iter().map(|c| c.load(Ordering::Relaxed) as usize).sum()
}

/// A choice as a reply that is not streamed has it.
#[derive(Default)]
struct Whole {
    lps: Vec<Lp>,
    /// Its tokens' ids, where the request asks for them (`return_token_ids`).
    ids: Vec<u32>,
    ended: Option<(Done, String)>,
}

/// What a choice's thread tells the request's: what its text adds, and how it ended (with its thinking where the reply is not streamed), or why it could not.
enum Out {
    Delta(usize, Delta),
    Done {
        i: usize,
        last: Delta,
        done: Done,
        thinking: Option<String>,
    },
    /// The request cannot go on: why, and the status that says whose doing it is (`failure_status`): 400 the request's own (a prompt the cache does not hold), 500
    /// the server's (the model's step failed, the engine stopped), 503 a bound the operator set (it waited or ran too long).
    Failed(String, u16),
    /// How far choice i's prompt has been read (`sched::Ev::Progress`), where the request asked (`return_progress`).
    Progress(usize, crate::sched::Progress),
}

/// How far choice `i`'s prompt has been read, as llama.cpp's streams say it (`prompt_progress`): its tokens (`total`), those found in the cache (`cache`), those read
/// so far, the cache's among them (`processed`), and the milliseconds since the request began (`time_ms`).
pub(crate) fn progress_json(i: usize, p: &crate::sched::Progress, began: std::time::Instant) -> String {
    format!("{{\"index\":{i},\"total\":{},\"cache\":{},\"processed\":{},\"time_ms\":{}}}", p.total, p.cached, p.done, began.elapsed().as_millis())
}

/// The sequence of `h` asked to end, and waited for until the engine has let it go (its end comes last; a closed channel is an engine that has stopped): what it held is the engine's to use again
/// when this returns.
fn settle(h: &Handle) {
    h.abort.store(true, Ordering::Relaxed);
    while let Ok(ev) = h.events.recv() {
        if matches!(ev, Ev::End(_)) {
            break;
        }
    }
}

/// How a choice's thread hands its reply on (`drive`): `whole` where it is not streamed (its thinking comes with its end), and every how many tokens a streamed
/// reply's delta is sent (vLLM's `stream_interval`: `Held`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pace {
    pub whole: bool,
    pub every: usize,
}

/// The deltas of a reply held back to be sent every `every` tokens, as vLLM's `stream_interval` sends them: the first token's at once, then one for each `every`
/// tokens, and what is left with the end. A delta that cannot be one with the one held (`Delta::join`: it would put the reply's parts out of order) sends that one
/// first. With `every` 1, each token's delta goes as it comes.
pub(crate) struct Held {
    every: usize,
    held: Option<Delta>,
    since: usize,
    first: bool,
}

impl Held {
    pub(crate) fn new(every: usize) -> Held {
        Held { every: every.max(1), held: None, since: 0, first: true }
    }

    fn hold(&mut self, d: Delta, now: &mut Vec<Delta>) {
        match self.held.take() {
            None => self.held = Some(d),
            Some(mut h) => match h.join(d) {
                None => self.held = Some(h),
                Some(d) => {
                    now.push(h);
                    self.held = Some(d);
                }
            },
        }
    }

    /// A token's delta: the deltas to send now (none that is empty).
    pub(crate) fn token(&mut self, d: Delta) -> Vec<Delta> {
        let mut now = Vec::new();
        self.since += 1;
        self.hold(d, &mut now);
        if self.first || self.since >= self.every {
            (self.first, self.since) = (false, 0);
            now.extend(self.held.take());
        }
        now.retain(|d| !d.is_empty());
        now
    }

    /// The end's delta with what is held before it: a delta to send first where the two cannot be one, and the last.
    pub(crate) fn end(&mut self, last: Delta) -> (Option<Delta>, Delta) {
        let mut now = Vec::new();
        self.hold(last, &mut now);
        (now.pop().filter(|d| !d.is_empty()), self.held.take().unwrap_or_default())
    }
}

/// A choice's sequence asked to end where its thread leaves by a panic, before it has seen the sequence's end: else a counted reply (`Handle::counted`), whose
/// count that thread makes, would wait for it until `sched::HELD_MOST`. Every other way out of `drive` has seen the end or asked for it (`settle`).
struct Release(Arc<AtomicBool>);

impl Drop for Release {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// A choice's thread: the events of its sequence become text and log-probabilities for the request's thread. `first` is told when the first event has come (the others of the request wait for it: the prompt's blocks
/// are then in the cache for them to find). It returns when the engine has let the sequence go: a choice that ends before the engine ends it (a stop string, its request gone) waits for that (`settle`).
fn drive(i: usize, h: Handle, mut c: Choice, tok: &Tok, pace: Pace, out: Sender<Out>, mut first: Option<Sender<()>>, resume: &[u32]) {
    let _release = Release(h.abort.clone());
    let mut held = Held::new(pace.every);
    // (a reply another server began: its tokens read as the reply's first, so that the thinking, the calls and the stop strings are where they were;
    // what they wrote was sent by that server, and a stream does not send it again; a reply that is not streamed is the whole reply, these tokens'
    // part with the rest. A token that cannot be read here fails the request as one of its own would)
    for &t in resume {
        match c.token(tok, t) {
            Ok(d) if pace.whole => {
                for d in held.token(d) {
                    if out.send(Out::Delta(i, d)).is_err() {
                        return settle(&h);
                    }
                }
            }
            Ok(_) => {}
            Err(e) => {
                let _ = out.send(Out::Failed(e.to_string(), 400));
                return settle(&h);
            }
        }
    }
    loop {
        let ev = h.events.recv();
        // (how far the prompt is: passed on, and not the first event the others wait for, which comes once the prompt has run)
        if let Ok(Ev::Progress(p)) = ev {
            if out.send(Out::Progress(i, p)).is_err() {
                return settle(&h);
            }
            continue;
        }
        if let Some(f) = first.take() {
            let _ = f.send(());
        }
        let ended = matches!(ev, Ok(Ev::End(_)) | Err(_));
        let step: std::result::Result<Option<Finish>, (String, u16)> = match ev {
            // (the prompt's own come first, where they were asked for: kept apart from the reply's)
            Ok(Ev::Lp(lp)) => {
                match h.prompt_lps.as_ref().map(|(n, kept)| (n, kept.lock().unwrap_or_else(|e| e.into_inner()))) {
                    Some((n, mut kept)) if kept.len() < *n => kept.push(lp),
                    _ => c.lp(lp),
                }
                Ok(None)
            }
            Ok(Ev::Progress(_)) => Ok(None),
            Ok(Ev::Token(t)) => match c.token(tok, t) {
                Ok(d) => {
                    // (an answer counted as it is made: the piece taken where it is made, the request's sequences stopped where it passes the budget)
                    if let Some(m) = &h.meter {
                        m.take(tok, &d);
                    }
                    // (and the token counted after its piece, so that the scheduler, which waits for the count, sees the stop the piece set)
                    if let Some(n) = &h.counted {
                        n.fetch_add(1, Ordering::Release);
                    }
                    for d in held.token(d) {
                        if out.send(Out::Delta(i, d)).is_err() {
                            return settle(&h);
                        }
                    }
                    if c.stopped() {
                        h.abort.store(true, Ordering::Relaxed);
                        Ok(Some(Finish::Stopped))
                    } else {
                        Ok(None)
                    }
                }
                Err(e) => Err((e.to_string(), 400)),
            },
            Ok(Ev::End(Ok(f))) => Ok(Some(f)),
            Ok(Ev::End(Err(e))) => Err((e.msg.clone(), failure_status(&e))),
            Err(_) => Err(("the engine stopped".to_string(), 500)),
        };
        match step {
            Ok(None) => continue,
            Ok(Some(f)) => {
                let stopped = c.stopped();
                let _ = match c.end(tok, f) {
                    Ok((mut last, done)) => {
                        // (the end-of-sequence or stop token that ended it: a token of the reply, counted, with no text; its id where the ids are asked for)
                        let ended = h.end_token.as_ref().map(|e| e.load(Ordering::Relaxed)).filter(|&t| t != u32::MAX);
                        if let (Some(t), true) = (ended, f == Finish::Stop && !stopped) {
                            last.ids.push(t);
                        }
                        let (before, last) = held.end(last);
                        if let Some(d) = before {
                            let _ = out.send(Out::Delta(i, d));
                        }
                        out.send(Out::Done { i, last, done, thinking: pace.whole.then(|| c.reasoning.clone()) })
                    }
                    Err(e) => out.send(Out::Failed(e.to_string(), 400)),
                };
            }
            Err((e, status)) => {
                let _ = out.send(Out::Failed(e, status));
            }
        }
        if !ended {
            settle(&h);
        }
        return;
    }
}

/// The fields of a chat delta: the thinking (as `reasoning_content`, and `reasoning` as vLLM 0.30 names it), the answer, and the tool calls begun or continued (a call's function with its id, or more of its arguments).
/// A call is one entry of `tool_calls` in a delta, as OpenAI and vLLM stream it: its start (the id and the name) and the arguments that came with it in the same delta are one entry, not
/// two of the same index (#1006: LlamaIndex reads the first entry of a delta's `tool_calls` and drops the rest, so a delta of the start and a `{` lost the `{`).
fn delta_fields(d: &Delta) -> String {
    let mut f = Vec::new();
    if !d.reasoning.is_empty() {
        f.push(format!("\"reasoning_content\":{0},\"reasoning\":{0}", jstr(&d.reasoning)));
    }
    if !d.content.is_empty() {
        f.push(format!("\"content\":{}", jstr(&d.content)));
    }
    // (each call's entry: its index, its id and name where it begins here, and its arguments here, joined)
    let mut calls: Vec<(usize, Option<(&str, &str)>, Option<String>)> = Vec::new();
    for c in &d.calls {
        let (index, start, args) = match c {
            ToolEv::Start { index, id, name } => (*index, Some((id.as_str(), name.as_str())), None),
            ToolEv::Args { index, args } => (*index, None, Some(args.as_str())),
            ToolEv::Content(_) => continue,
        };
        match (calls.last_mut(), args) {
            // (more arguments of the call the last entry is: joined to it)
            (Some((i, _, more)), Some(a)) if *i == index => more.get_or_insert_with(String::new).push_str(a),
            _ => calls.push((index, start, args.map(str::to_string))),
        }
    }
    if !calls.is_empty() {
        let entries: Vec<String> = calls
            .iter()
            .map(|(index, start, args)| {
                let mut function = Vec::new();
                let mut e = format!("{{\"index\":{index}");
                if let Some((id, name)) = start {
                    e.push_str(&format!(",\"id\":{},\"type\":\"function\"", jstr(id)));
                    function.push(format!("\"name\":{}", jstr(name)));
                }
                if let Some(a) = args {
                    function.push(format!("\"arguments\":{}", jstr(a)));
                }
                format!("{e},\"function\":{{{}}}}}", function.join(","))
            })
            .collect();
        f.push(format!("\"tool_calls\":[{}]", entries.join(",")));
    }
    f.join(",")
}

/// A chat request, in OpenAI's chat form, made ready to run as one sequence on the engine: what the other APIs' handlers (a request of theirs is turned into this form first) share with the completions' one,
/// its refusals, its sampling, its grammar (`constraint_of`), its prompt, its tools and its window. `hide_reasoning`: the reply's thinking is left out of what is sent (an API with no place for it).
struct Started {
    h: Handle,
    cfg: Cfg,
    prompt_tokens: usize,
    api: Api,
    /// What was dropped from the prompt to fit (`overflow::fitted`).
    truncated: Option<overflow::Truncated>,
    /// What the reply needs to go on past the context's end, where the request asks for that (the chat form's `shift`, Ollama's) and it can be shifted.
    again: Option<overflow::Again>,
    /// The context the request is held to (`window_of`).
    window: usize,
}

/// What a request is refused with: the status and the words.
type Refused = (u16, String);

/// A chat request read and its prompt made, before anything runs (a count of the prompt's tokens stops here).
struct Prepared {
    pr: Prompt,
    r: Request,
    api: Api,
    /// What was dropped from the prompt to fit, where the request asked for that (`overflow::fitted`).
    truncated: Option<overflow::Truncated>,
    /// The context the request is held to (`window_of`).
    window: usize,
}

fn prepare(sh: &Shared, o: &Value) -> std::result::Result<Prepared, Refused> {
    prepare_as(sh, o, true)
}

/// Ollama's `num_ctx` of a request (its `options`' field, which the Ollama API passes on as `num_ctx`), where it names one above 0 (0: the server's, as Ollama's
/// default; below 4 is 4, as Ollama holds it).
pub(crate) fn num_ctx_of(o: &Value) -> Option<usize> {
    o.get("num_ctx").and_then(Value::as_i64).filter(|&n| n > 0).map(|n| (n as usize).max(4))
}

/// The context a request is held to: the server's, or the request's own `num_ctx` where that is less (its prompt fits it or is cut to it as the request asks, and
/// its reply ends where it does). A `num_ctx` past the server's is the server's: the model is not loaded again for a request (Ollama loads it again with that
/// context), and the Ollama API's reply says what it asked and what it had.
fn window_of(sh: &Shared, o: &Value) -> usize {
    num_ctx_of(o).map_or(sh.window, |n| n.min(sh.window))
}

/// `prepare` for a chat (messages) or, where `chat` is false, a plain prompt (`prompt`, and `suffix` for a fill in the middle).
fn prepare_as(sh: &Shared, o: &Value, chat: bool) -> std::result::Result<Prepared, Refused> {
    let bad = |m: String| (400u16, m);
    let not_here = || sh.refused.iter().find(|(n, d)| asked(o, n, d)).map(|(n, _)| format!("{n} is not supported by the engine this model runs on yet"));
    let priority = || priority_of(o, sh.rt.admission().priority).err();
    if let Some(why) = unsupported(o).or_else(not_here).or_else(priority).or_else(|| invalid(o, chat, sh.vocab)) {
        return Err(bad(why));
    }
    let window = window_of(sh, o);
    let mut r = request_with(o, window, &sh.defaults, &sh.operator.for_template(sh.chat.as_ref()));
    r.params.logit_bias = logit_bias_of(o, sh.vocab).unwrap_or_default();
    with_breakers(sh, o, &mut r.params);
    r.params.bad_words = bad_words_of(sh, o).map_err(bad)?;
    let mut api = api_of(o, chat, sh.vocab).map_err(bad)?;
    paced(&mut api, o, &sh.operator);
    r.params.logprob_ids = api.logprob_ids.clone();
    r.params.constraint = constraint_of(sh, o, &api).map_err(bad)?;
    r.params.calls = if r.params.constraint.is_none() { calls_of(sh, &api).map_err(bad)? } else { None };
    if api.n > 1 {
        return Err(bad("n must be 1: this API makes one choice".to_string()));
    }
    let prompts = prompts_of(sh, o, chat, &api, &r).map_err(|e| (prompt_status(&e), e.to_string()))?;
    let (mut prompts, truncated) = overflow::fitted(sh, o, chat, &api, &r, prompts, window).map_err(|e| (prompt_status(&e), e.to_string()))?;
    let pr = prompts.remove(0);
    if pr.ids.len() + 1 > window && window < sh.window {
        return Err(bad(format!(
            "This prompt has {} tokens, longer than the request's context of {window} tokens (num_ctx; the server's is {}): maximum context length",
            pr.ids.len(),
            sh.window
        )));
    }
    if pr.ids.len() + 1 > window {
        return Err(bad(format!(
            "This prompt has {} tokens, longer than the model's context of {} tokens: maximum context length (a longer one: --context N)",
            pr.ids.len(),
            sh.window
        )));
    }
    // (these APIs give a reply the room there is where it asks for more; one that says with what least it is served is not served with less)
    if let Some(why) = no_room(o, pr.ids.len(), window, api.fit.unwrap_or(1)) {
        return Err(bad(why));
    }
    Ok(Prepared { pr, r, api, truncated, window })
}

/// Why the request `v` is refused after a prompt of `ids` tokens in a context of `window`: its `max_tokens` is more than the room that is left, and that is less than
/// `least`. None: it is not, or it asks for no length.
fn no_room(v: &Value, ids: usize, window: usize, least: usize) -> Option<String> {
    let m = int_field(v, "max_completion_tokens").ok().flatten().or(int_field(v, "max_tokens").ok().flatten())? as usize;
    let room = window.saturating_sub(ids);
    (m > room && room < least).then(|| {
        let all = ids + m;
        format!("This prompt has {ids} tokens and asks for up to {m} more, {all} in all: longer than the model's context of {window} tokens: maximum context length (a longer one: --context N)")
    })
}

fn start_chat(sh: &Shared, tx: &Sender<Job>, o: &Value, hide_reasoning: bool) -> std::result::Result<Started, Refused> {
    start_as(sh, tx, o, true, hide_reasoning)
}

/// `start_chat` for a chat or, where `chat` is false, a plain prompt.
fn start_as(sh: &Shared, tx: &Sender<Job>, o: &Value, chat: bool, hide_reasoning: bool) -> std::result::Result<Started, Refused> {
    start_with(sh, tx, o, chat, hide_reasoning, false)
}

/// `start_as`, with the log-probabilities the request asks for where `lps` (the APIs that have no place for them ask for none).
fn start_with(sh: &Shared, tx: &Sender<Job>, o: &Value, chat: bool, hide_reasoning: bool, lps: bool) -> std::result::Result<Started, Refused> {
    engine_failed(sh)?;
    overflow::shift_fields(o).map_err(|m| (400, m))?;
    let Prepared { pr, r, api, truncated, window } = prepare_as(sh, o, chat)?;
    let priority = priority_in(sh, o, caller()).map_err(|m| (400, m))?;
    let reading = api.tools.as_ref().filter(|t| t.choice != ToolChoice::None);
    let tools_cfg = reading.map(|t| ToolsCfg {
        choice: t.choice.clone(),
        parallel: t.parallel,
        row: sh.chat.as_ref().map_or_else(Row::hermes, |c| c.row().clone()),
        list: t.list.clone(),
        prefix: pr.prefix.clone(),
        stream: api.stream,
    });
    let reader_kind = sh.chat.as_ref().and_then(|c| crate::reader::ReaderKind::of(c.row(), &pr.text));
    let cfg = Cfg {
        chat,
        in_thinking: pr.in_thinking,
        stops: r.stop.clone(),
        // (a reply with tools ends where its answer opens a tool's answer or the list of tools: `Chat::reply_ends`)
        ends: reading.and(sh.chat.as_ref()).map_or_else(Vec::new, |c| c.reply_ends().to_vec()),
        include_stop: r.include_stop,
        skip_special: r.skip_special
            && reading.is_none()
            && !matches!(
                reader_kind,
                Some(crate::reader::ReaderKind::Gemma { .. } | crate::reader::ReaderKind::Muse { .. } | crate::reader::ReaderKind::Inkling { .. })
            ),
        hide_reasoning: hide_reasoning || api.hide_reasoning,
        tools: tools_cfg,
        lead: if reading.is_none() { pr.prefix.clone() } else { String::new() },
        reader: reader_kind,
        marks: sh.chat.as_ref().map(|c| c.row().split_marks()),
        by_id: reader_marks(sh),
        ids: api.token_ids,
    };
    let reply = Reply {
        params: Params {
            thinking: thinking_of(sh, chat, &pr, &r, in_reasoning(o), Told::of(o).unwrap_or(Told::Nothing)),
            calls: calls_for(&r.params.calls, &pr),
            end_token: api.token_ids.then(|| Arc::new(AtomicU32::new(u32::MAX))),
            ..r.params.clone()
        },
        max_new: r.max_new.min(window - pr.ids.len()).max(1),
        ignore_eos: r.ignore_eos,
        logprobs: api.logprobs.filter(|_| lps),
        stop_ids: r.stop_ids.clone(),
        progress: api.progress,
        adapter: adapter_of(sh, o),
    };
    let salt = salt_of(o);
    // (a reply that may go on past the context's end: not one held to a grammar, whose place in it is not read again, nor one with images)
    let shift = o.get("shift").and_then(Value::as_bool) == Some(true) && r.params.constraint.is_none() && r.params.calls.is_none() && pr.images.is_empty();
    let again = shift.then(|| overflow::Again {
        ids: pr.ids.clone(),
        reply: reply.clone(),
        // (the length asked for, which the request's own bound holds to the context: a shift goes past it; with none asked, ten contexts at most)
        want: int_field(o, "max_completion_tokens")
            .ok()
            .flatten()
            .or_else(|| int_field(o, "max_tokens").ok().flatten())
            .filter(|&n| n > 0)
            .map_or(10 * window, |n| n as usize),
        scope: (salt, pin_of(o), priority),
        keep: overflow::kept(sh, o, &r, &pr.ids, chat, window),
        discard: int_field(o, "n_discard").ok().flatten().filter(|&n| n > 0).map(|n| n as usize),
        tell: salt != 0 || sh.rt.tell_cached.load(Ordering::Relaxed),
    });
    let h = (Remote { tx: tx.clone(), window }).start_in(&pr.ids, pr.images.clone(), &reply, (salt, pin_of(o), priority)).map_err(|e| (500, e.to_string()))?;
    Ok(Started { h: told(sh, salt, h), cfg, prompt_tokens: pr.ids.len(), api, truncated, again, window })
}

/// The status a request's prompt is refused with where it cannot be made: a bound's own (`Kind::Refused`: the media budget's 413 and 429), else 400.
fn prompt_status(e: &Error) -> u16 {
    match e.kind {
        crate::ffi::Kind::Refused(code) => code,
        _ => 400,
    }
}

/// A completion's refusal where its prompt cannot be made (`prompt_status`), with `Retry-After` where it is a share of a bound that others hold (429).
fn refuse_prompt(s: &mut dyn Conn, req: &Req, e: &Error) {
    let code = prompt_status(e);
    let extra = if code == 429 { format!("{}Retry-After: 1\r\n", req.cors) } else { req.cors.clone() };
    respond_with(s, code, "application/json", &extra, error_body(&e.to_string(), code).as_bytes())
}

/// One completions request on `s`: chat (messages) or plain (a prompt); or, at /v1/glyd/tokenize (`counts`), its prompt's tokens alone, counted and, where asked for, listed (a chat's where it has
/// messages), made as its reply's would be.
/// A request that comes after the engine failed (a lost device: the server ends itself in a moment): 503 with the failure's words, at once, never sent to an
/// engine that will not answer.
fn engine_failed(sh: &Shared) -> std::result::Result<(), Refused> {
    if !sh.rt.lost.load(Ordering::SeqCst) {
        return Ok(());
    }
    let why = sh.rt.failed.lock().unwrap_or_else(|e| e.into_inner()).clone().map_or_else(|| "its device was lost".to_string(), |f| f.1);
    Err((503, format!("the engine has failed: {why}")))
}

fn handle_completion(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, chat: bool) {
    if let Err((code, m)) = engine_failed(sh) {
        return respond_with(s, code, "application/json", &req.cors, error_body(&m, code).as_bytes());
    }
    let bad = |s: &mut dyn Conn, msg: &str| respond_with(s, 400, "application/json", &req.cors, error_body(msg, 400).as_bytes());
    let body = match json_body(req) {
        Ok(b) => b,
        Err((code, m)) => return respond_with(s, code, "application/json", &req.cors, error_body(&m, code).as_bytes()),
    };
    let mut v = match read_json(req, body) {
        Some(v) => v,
        None => return bad(s, "the body is not JSON"),
    };
    let path = req.path.split('?').next().unwrap_or("");
    let count = counts(path);
    let form = if count { token_form(&mut v) } else { TokenForm::default() };
    let chat = if count { v.get("messages").is_some() } else { chat };
    if (path == "/apply-template" || path == "/chat_tokenize") && !chat {
        return bad(s, "`messages` is needed: the conversation the chat template is to write");
    }
    warn_unknown(&v, chat);
    // (the tools this server runs itself, where the operator has any: offered beside the request's own, src/server/toolrun.rs)
    let mut run = if chat && !count && !s.counts() { toolrun::Run::of(sh, &mut v, &toolrun::Pick::default(), true) } else { None };
    let not_here = || sh.refused.iter().find(|(n, d)| asked(&v, n, d)).map(|(n, _)| format!("{n} is not supported by the engine this model runs on yet"));
    let priority = || priority_in(sh, &v, caller()).err();
    if let Some(why) = unsupported(&v).or_else(not_here).or_else(priority).or_else(|| invalid(&v, chat, sh.vocab)) {
        return bad(s, &why);
    }
    let priority = priority_in(sh, &v, caller()).unwrap_or(0);
    let mut r = request_with(&v, sh.window, &sh.defaults, &sh.operator.for_template(sh.chat.as_ref()));
    // (the whole row is read for a draw with a bias: its tokens are the vocabulary's, which the engine's logits are as wide as)
    r.params.logit_bias = logit_bias_of(&v, sh.vocab).unwrap_or_default();
    with_breakers(sh, &v, &mut r.params);
    match bad_words_of(sh, &v) {
        Ok(b) => r.params.bad_words = b,
        Err(m) => return bad(s, &m),
    }
    if !chat && int_field(&v, "max_tokens").ok().flatten().is_none() {
        r.max_new = 16; // (a plain completion's default, the legacy API's and vLLM's)
    }
    let mut api = match api_of(&v, chat, sh.vocab) {
        Ok(a) => a,
        Err(m) => return bad(s, &m),
    };
    paced(&mut api, &v, &sh.operator);
    r.params.logprob_ids = api.logprob_ids.clone();
    match constraint_of(sh, &v, &api).and_then(|c| Ok((if c.is_none() { calls_of(sh, &api)? } else { None }, c))) {
        Ok((calls, c)) => (r.params.calls, r.params.constraint) = (calls, c),
        Err(m) => return bad(s, &m),
    }
    if api.n > 1 && r.params.temperature <= 0.0 {
        return bad(s, &format!("n must be 1 when using greedy sampling, got {}.", api.n));
    }
    let prompts = match prompts_of(sh, &v, chat, &api, &r) {
        Ok(p) => p,
        Err(e) => return refuse_prompt(s, req, &e),
    };
    if count {
        // (a prompt's tokens are counted and listed past the context, up to vLLM's bound: `max_tokenize_tokens`)
        if let Some(p) = prompts.iter().find(|p| p.ids.len() > max_tokenize(sh)) {
            return bad(
                s,
                &format!(
                    "This prompt has {} tokens, more than the {} a request for its tokens takes (twice the context, at least 131072)",
                    p.ids.len(),
                    max_tokenize(sh)
                ),
            );
        }
        // (the count alone at /v1/glyd/tokenize unless the body asks for the ids: a client that reads that answer strictly, as Glyd-Compute's adapter does, reads it as before)
        let body = if path == "/v1/glyd/tokenize" && !(form.ids || form.strs || form.pieces) {
            format!("{{\"prompt_tokens\":{},\"max_model_len\":{}}}", prompts.iter().map(|p| p.ids.len()).sum::<usize>(), sh.window)
        } else if path == "/chat_tokenize" {
            chat_tokenized(sh, &prompts[0])
        } else {
            tokenized(sh, &prompts, chat, &form)
        };
        return respond_with(s, 200, "application/json", &req.cors, body.as_bytes());
    }
    // (a prompt too long for the context is cut where the request asks for it: else it is refused below)
    let (prompts, truncated) = match overflow::fitted(sh, &v, chat, &api, &r, prompts, sh.window) {
        Ok(x) => x,
        Err(e) => return refuse_prompt(s, req, &e),
    };
    // (a reply another server began: one reply of one prompt, its tokens the model's own, and room after them)
    if !api.resume.is_empty() {
        // (the model's own vocabulary, as the other token-id inputs are held to, and the tokenizer's)
        let vocab = sh.vocab.min(sh.tok.vocab_size());
        let why = if api.total != 1 || prompts.len() != 1 {
            Some(format!("`{RESUME}` goes on with one reply: one prompt and n = 1."))
        } else if let Some(t) = api.resume.iter().find(|&&t| t as usize >= vocab) {
            Some(format!("`{RESUME}`: token {t} is past the model's vocabulary of {vocab}."))
        } else if prompts[0].ids.len() + api.resume.len() + 1 > sh.window {
            Some(format!(
                "`{RESUME}`: the prompt's {} tokens and the reply's {} so far leave no room in the model's context of {} tokens.",
                prompts[0].ids.len(),
                api.resume.len(),
                sh.window
            ))
        } else if api.resume.len() >= r.max_new {
            Some(format!("`{RESUME}`: the reply holds {} tokens already, and max_tokens is {}.", api.resume.len(), r.max_new))
        } else {
            None
        };
        if let Some(why) = why {
            return bad(s, &why);
        }
    }
    if let Some(p) = prompts.iter().find(|p| p.ids.len() + 1 > sh.window) {
        return bad(
            s,
            &format!(
                "This prompt has {} tokens, longer than the model's context of {} tokens: maximum context length (a longer one: --context N)",
                p.ids.len(),
                sh.window
            ),
        );
    }
    // a length asked for that the context has no room for after the prompt is refused, not cut short (a request that asks for none has the room there is), unless the
    // request says with what least it is served all the same (`fit_max_tokens`)
    if let Some(why) = prompts.iter().find_map(|p| no_room(&v, p.ids.len(), sh.window, api.fit.unwrap_or(usize::MAX))) {
        return bad(s, &why);
    }
    api.total = prompts.len() * api.n;
    if api.total > MAX_CHOICES {
        return bad(
            s,
            &format!("{} prompts of {} choices each are {} sequences: this engine takes up to {MAX_CHOICES} in a request", prompts.len(), api.n, api.total),
        );
    }
    if api.echo {
        api.echo_texts = (0..api.total).map(|i| prompts[i / api.n].text.clone()).collect();
    }
    api.prompt_counts = (0..api.total).map(|i| prompts[i / api.n].ids.len()).collect();
    if api.token_ids {
        api.prompt_ids = (0..api.total).map(|i| prompts[i / api.n].ids.clone()).collect();
    }
    // (an answer counted as it is made, a managed platform's instance's: what of it comes of the prompt, its echo and its ids, counted before it runs)
    if s.counts() {
        let fixed = api.echo_texts.iter().map(|t| jstr(t).len()).sum::<usize>() + api.prompt_ids.iter().map(|p| ids_json(p).len()).sum::<usize>();
        if !s.take(fixed) {
            return;
        }
    }
    let meter = s.left().map(|left| Arc::new(Meter::new(left, chat, &api)));
    let prompt_tokens: usize = prompts.iter().map(|p| p.ids.len()).sum();
    let remote = Remote { tx: tx.clone(), window: sh.window };
    // (the reply's id: the request's own `request_id` where it gave one, else 128 random bits, which no other caller can tell from its own ids)
    let ident = format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, api.request_id.clone().unwrap_or_else(|| crate::service::random_hex(16)));
    let scope = key_scope(req.auth.as_deref());
    if !track_begin(&sh.rt, &ident, &scope) {
        return bad(s, &format!("a request with the id {ident} is running: an id names one request at a time"));
    }
    let created = now();
    let (out_tx, out_rx) = std::sync::mpsc::channel::<Out>();
    let (first_tx, first_rx) = std::sync::mpsc::channel::<()>();
    let salt = salt_of(&v);
    let mut aborts: Vec<Arc<AtomicBool>> = Vec::new();
    // (each prompt's first choice: what it found in the cache is what the request's prompt tokens did not cost; the other choices of a prompt find the first one's)
    let mut found: Vec<Arc<AtomicU32>> = Vec::new();
    // (each choice's count of its thinking's tokens, where the server follows the model's thinking: the usage's `reasoning_tokens`)
    let mut thought: Vec<Arc<AtomicU32>> = Vec::new();
    let follows = chat && thinking_marks(sh).is_some();
    // (each prompt's first token and its other tokens' log-probabilities as they come, where the request asks for them: `prompt_logprobs`, #576)
    let mut prompt_lps: Vec<(u32, Option<Arc<std::sync::Mutex<Vec<Lp>>>>)> = Vec::new();
    let mut failure: Option<String> = None;
    // (the status that says whose doing the failure is: `failure_status`)
    let mut fault = 400;
    // (the reply names the adapter it ran with as its model, as vLLM's does; else the model served)
    let adapter = adapter_of(sh, &v);
    let named = reply_name(sh, &v);
    let (name, tok) = (named.as_str(), &sh.tok);
    // the whole of a reply, where it is not streamed: each choice's log-probabilities, and how it ended with its thinking and its text
    let mut acc: Vec<Whole> = (0..api.total).map(|_| Whole::default()).collect();
    let (kind, stream_kind) = if chat { ("chat.completion", "chat.completion.chunk") } else { ("text_completion", "text_completion") };
    let fp = fingerprint_json(sh);
    let began = std::time::Instant::now();
    // (a stream's head: the CORS headers, a proxy told not to hold the events back, and the timings known as it begins)
    let stream_cors = format!("{}{}", req.cors, stream_headers(req, prompt_tokens));
    // (a reply whose prompt was cut says what was dropped, in every chunk of a stream)
    // (and, where the server takes new weights, the version of those it is made with)
    let cut = format!("{}{}", weights::field(&sh.rt), overflow::Truncated::field(truncated));
    let head = format!("{{\"id\":\"{ident}\",\"object\":\"{stream_kind}\",\"created\":{created},\"model\":{},\"system_fingerprint\":{fp}{cut}", jstr(name));
    let (mut started, mut gone) = (false, false);
    let mut offsets = vec![0usize; api.total];
    let mut completion_tokens = 0usize;
    // (the prompts' tokens in all: a request whose tools this server runs has a prompt for each of its rounds)
    let mut prompts_read = prompt_tokens;
    // (vLLM's `return_token_ids`: each chunk's choice has its tokens' ids, and a plain completion's first chunk of each choice its prompt's too, the echo's where
    // it echoes; a chat's are in its role chunk, `start_stream`)
    let mut ids_sent = vec![api.echo; api.total];
    let ids_of = |i: usize, ids: &[u32], sent: &mut Vec<bool>| -> String {
        if !api.token_ids {
            return String::new();
        }
        let prompt =
            if chat || std::mem::replace(&mut sent[i], true) { String::new() } else { format!(",\"prompt_token_ids\":{}", ids_json(&api.prompt_ids[i])) };
        format!("{prompt},\"token_ids\":{}", ids_json(ids))
    };
    // a tool is read for calls where there are tools and the choice is not none; a call is one of the model's own words, the special tokens kept
    let reading = api.tools.as_ref().filter(|t| t.choice != ToolChoice::None);
    std::thread::scope(|sc| {
        'prompts: for (pi, pr) in prompts.iter().enumerate() {
            let max_new = r.max_new.min(sh.window - pr.ids.len()).max(1);
            let tools_cfg = reading.map(|t| ToolsCfg {
                choice: t.choice.clone(),
                parallel: t.parallel,
                row: sh.chat.as_ref().map_or_else(Row::hermes, |c| c.row().clone()),
                list: t.list.clone(),
                prefix: pr.prefix.clone(),
                stream: api.stream,
            });
            let lead = if reading.is_none() { pr.prefix.clone() } else { String::new() };
            let reader_kind = sh.chat.as_ref().and_then(|c| crate::reader::ReaderKind::of(c.row(), &pr.text));
            let cfg = Cfg {
                chat,
                in_thinking: pr.in_thinking,
                stops: r.stop.clone(),
                ends: reading.and(sh.chat.as_ref()).map_or_else(Vec::new, |c| c.reply_ends().to_vec()),
                include_stop: r.include_stop,
                skip_special: r.skip_special
                    && reading.is_none()
                    && !matches!(
                        reader_kind,
                        Some(crate::reader::ReaderKind::Gemma { .. } | crate::reader::ReaderKind::Muse { .. } | crate::reader::ReaderKind::Inkling { .. })
                    ),
                hide_reasoning: api.hide_reasoning,
                tools: tools_cfg,
                lead,
                reader: reader_kind,
                marks: sh.chat.as_ref().map(|c| c.row().split_marks()),
                by_id: reader_marks(sh),
                ids: api.token_ids,
            };
            for i in 0..api.n {
                let idx = pi * api.n + i;
                let mut reply = Reply {
                    params: r.params.clone(),
                    max_new,
                    ignore_eos: r.ignore_eos,
                    logprobs: api.logprobs,
                    stop_ids: r.stop_ids.clone(),
                    progress: api.progress && i == 0,
                    adapter,
                };
                reply.params.seed = r.params.seed.wrapping_add(i as u64);
                reply.params.resume = api.resume.clone();
                // (each choice's thinking followed, and counted, on its own)
                reply.params.thinking = thinking_of(sh, chat, pr, &r, in_reasoning(&v), Told::of(&v).unwrap_or(Told::Nothing));
                reply.params.calls = calls_for(&r.params.calls, pr);
                // (the prompt's log-probabilities are its first choice's to read, a token a step: the others' are the same)
                reply.params.prompt_logprobs = api.prompt_logprobs.filter(|_| i == 0);
                // (the token that ends the reply, where its ids are asked for: each choice its own)
                reply.params.end_token = api.token_ids.then(|| Arc::new(AtomicU32::new(u32::MAX)));
                // (a counted answer: the scheduler makes no more than `sched::AHEAD` of its tokens before they are counted)
                reply.params.counted = meter.as_ref().map(|_| Arc::default());
                let h = match remote.start_in(&pr.ids, pr.images.clone(), &reply, (salt, pin_of(&v), priority)) {
                    Ok(mut h) => {
                        if let Some(m) = &meter {
                            m.stops(h.abort.clone());
                            h.meter = Some(m.clone());
                        }
                        told(sh, salt, h)
                    }
                    Err(e) => {
                        failure = Some(e.to_string());
                        break 'prompts;
                    }
                };
                if i == 0 {
                    prompt_lps.push((pr.ids.first().copied().unwrap_or(0), h.prompt_lps.as_ref().map(|p| p.1.clone())));
                }
                aborts.push(h.abort.clone());
                thought.extend(h.thought.clone());
                if i == 0 {
                    found.push(h.cached.clone());
                }
                track_seq(&sh.rt, &ident, &scope, &h.abort);
                let (c, o, pace) = (Choice::new(cfg.clone()), out_tx.clone(), api.pace());
                let announce = (i == 0 && api.n > 1).then(|| first_tx.clone());
                let resume = &api.resume[..];
                sc.spawn(move || drive(idx, h, c, tok, pace, o, announce, resume));
                if i == 0 && api.n > 1 {
                    // (the others begin as this one does: they wait until its prompt has run and its blocks are in the cache)
                    let _ = first_rx.recv();
                }
            }
        }
        drop(out_tx);
        let mut out_rx = out_rx;
        let mut ended = 0;
        // (the stream's silence after which a comment goes out: a second unless the operator says another, `--sse-keep-alive-interval`; none for 0)
        let keep_alive = match sh.operator.keep_alive {
            None => Some(WAIT_TICK),
            Some(0) => None,
            Some(n) => Some(Duration::from_secs(n)),
        };
        let mut quiet = std::time::Instant::now();
        // (a reply that is not streamed writes nothing until its end, so its client's going is looked at as its events come too, once a tick: else a
        // reply whose tokens come faster than a tick ran to its end for a client that had gone)
        let mut looked = std::time::Instant::now();
        while ended < aborts.len() && failure.is_none() {
            let out = match out_rx.recv_timeout(WAIT_TICK) {
                Ok(out) => {
                    quiet = std::time::Instant::now();
                    if looked.elapsed() >= WAIT_TICK {
                        looked = std::time::Instant::now();
                        if client_gone(s) {
                            gone = true;
                            break;
                        }
                    }
                    out
                }
                Err(RecvTimeoutError::Timeout) => {
                    // (nothing to send yet: the request waits for its turn or its prompt is read, or for its next token. A streamed reply's headers go out, then a comment after
                    // each `keep_alive` of silence, so a client's read timeout does not fire while it waits; a client that has gone ends the request before its prompt runs)
                    if api.stream && !started {
                        started = true;
                        gone = !start_stream(s, &head, chat, &api, &stream_cors);
                        quiet = std::time::Instant::now();
                    } else if api.stream && keep_alive.is_some_and(|k| quiet.elapsed() >= k) {
                        gone = !sse_comment(s);
                        quiet = std::time::Instant::now();
                    }
                    gone = gone || client_gone(s);
                    if gone {
                        break;
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            };
            match out {
                Out::Failed(e, status) => {
                    failure = Some(e);
                    fault = status;
                }
                // (how far a prompt is read, where the request asked: a chunk of no choices, as the usage's, with `prompt_progress`)
                Out::Progress(i, p) => {
                    if api.stream && !gone {
                        if !started {
                            started = true;
                            gone = !start_stream(s, &head, chat, &api, &stream_cors);
                        }
                        gone = gone || sse(s, &format!("{head},\"choices\":[],\"prompt_progress\":{}}}", progress_json(i, &p, began))).is_err();
                    }
                }
                Out::Delta(i, d) => {
                    // (a call of a tool of this server's is not the client's to see as one: what is left of the delta is)
                    let calls = d.has_calls();
                    let d = match run.as_mut() {
                        Some(r) => r.delta(d),
                        None => d,
                    };
                    if run.is_some() && calls && d.is_empty() {
                        continue;
                    }
                    if !api.stream {
                        // (an answer counted as it is made: each token's piece, as the reply will write it, before it is held; past its budget the request
                        // stops as one whose client went)
                        if s.counts() && !s.take(piece_bytes(tok, chat, &api, &d)) {
                            gone = true;
                        }
                        acc[i].lps.extend(d.lps.iter().cloned());
                        acc[i].ids.extend_from_slice(&d.ids);
                    }
                    if api.stream && !gone {
                        let (lp, text) = (&d.lps, delta_fields(&d));
                        let ids = ids_of(i, &d.ids, &mut ids_sent) + &ranks_json(&api, lp);
                        gone = !stream_chunk(s, &stream_cors, &mut started, &head, chat, &api, tok, i, &text, lp, &mut offsets[i], None, d.made, &ids);
                    }
                }
                Out::Done { i, mut last, mut done, mut thinking } => {
                    ended += 1;
                    completion_tokens += done.tokens;
                    if let Some(r) = run.as_mut() {
                        last = r.delta(last);
                        if r.round(&mut done, &mut thinking, track_asked(&sh.rt, &ident, &scope)) {
                            // (the round's last words, then its calls, then the round that reads what they gave)
                            let last = std::mem::take(&mut last);
                            if !api.stream {
                                acc[i].lps.extend(last.lps.iter().cloned());
                                acc[i].ids.extend_from_slice(&last.ids);
                            } else if !last.is_empty() {
                                let (lp, text) = (&last.lps, delta_fields(&last));
                                let ids = ids_of(i, &last.ids, &mut ids_sent) + &ranks_json(&api, lp);
                                if !stream_chunk(
                                    s,
                                    &stream_cors,
                                    &mut started,
                                    &head,
                                    chat,
                                    &api,
                                    tok,
                                    i,
                                    &text,
                                    lp,
                                    &mut offsets[i],
                                    None,
                                    completion_tokens,
                                    &ids,
                                ) {
                                    gone = true;
                                    break;
                                }
                            }
                            let asked = || track_asked(&sh.rt, &ident, &scope);
                            let mut ui = toolrun::ChatUi {
                                s: &mut *s,
                                started: &mut started,
                                head: &head,
                                api: &api,
                                cors: &stream_cors,
                                keep_alive,
                                quiet: std::time::Instant::now(),
                                made: completion_tokens,
                                asked: &asked,
                            };
                            match r.work(sh, tx, &ident, &mut ui).map(|st| toolrun::go(sc, sh, st, api.pace())) {
                                Ok(Ok((rx, m))) => {
                                    track_seq(&sh.rt, &ident, &scope, &m.abort);
                                    out_rx = rx;
                                    prompts_read += m.prompt;
                                    aborts.push(m.abort);
                                    found.push(m.cached);
                                    thought.extend(m.thought);
                                    quiet = std::time::Instant::now();
                                    continue;
                                }
                                Ok(Err((e, code))) | Err(toolrun::Stop::Failed(e, code)) => {
                                    failure = Some(e);
                                    fault = code;
                                    continue;
                                }
                                Err(toolrun::Stop::Left) if !track_asked(&sh.rt, &ident, &scope) => {
                                    gone = true;
                                    break;
                                }
                                Err(toolrun::Stop::Left) => done.finish_reason = "cancelled",
                                Err(toolrun::Stop::Bound) => done.finish_reason = "length",
                            }
                        }
                        r.finish(&mut done, &mut thinking);
                        done.tokens = completion_tokens;
                    }
                    if !api.stream {
                        if s.counts() && !s.take(piece_bytes(tok, chat, &api, &last)) {
                            gone = true;
                        }
                        acc[i].lps.extend(last.lps.iter().cloned());
                        acc[i].ids.extend_from_slice(&last.ids);
                    }
                    if api.stream && !gone {
                        let ids = ids_of(i, &last.ids, &mut ids_sent) + &ranks_json(&api, &last.lps) + &stop_json(&api, &done, last.ids.last(), &r.stop_ids);
                        let text = delta_fields(&last);
                        let finish = Some(done.finish_reason);
                        // (what this server's tools did is said with the reply's end)
                        let head = run.as_ref().map_or_else(|| std::borrow::Cow::from(&head), |r| format!("{head}{}", r.field(false)).into());
                        gone = !stream_chunk(
                            s,
                            &stream_cors,
                            &mut started,
                            &head,
                            chat,
                            &api,
                            tok,
                            i,
                            &text,
                            &last.lps,
                            &mut offsets[i],
                            finish,
                            done.tokens,
                            &ids,
                        );
                    }
                    if let Some(reasoning) = thinking {
                        acc[i].ended = Some((done, reasoning));
                    }
                }
            }
            if gone {
                break;
            }
        }
        if gone {
            track_cancel(&sh.rt, &ident, &scope, s.why_gone());
        }
        if gone || failure.is_some() {
            for a in &aborts {
                a.store(true, Ordering::Relaxed);
            }
        }
        drop(out_rx);
    });
    // (each choice's thread has seen its sequence end: the engine has let go of them all)
    track_end(&sh.rt, &ident, &scope, failure.as_deref());
    if let Some(msg) = failure {
        eprintln!("glyd: a request failed: {msg}");
        return if started {
            let code = afar::code_of(&msg).map_or(String::new(), |c| format!(",\"code\":{}", jstr(c)));
            let _ = sse(s, &format!("{{\"error\":{{\"message\":{},\"type\":\"server_error\"{code}}}}}", jstr(&msg)));
            let _ = sse(s, "[DONE]");
            let _ = s.write_all(b"0\r\n\r\n");
        } else if fault != 400 {
            respond_with(s, fault, "application/json", &retry_headers(&req.cors, fault, &msg), error_body(&msg, fault).as_bytes())
        } else {
            bad(s, &msg)
        };
    }
    if gone {
        return;
    }
    let prompt_tokens = prompts_read;
    if api.stream {
        if !started {
            start_stream(s, &head, chat, &api, &stream_cors);
        }
        if api.include_usage {
            let reasoning = follows.then(|| cached_tokens(&thought));
            let _ =
                sse(s, &format!("{head},\"choices\":[],\"usage\":{}}}", wire::usage_with(prompt_tokens, completion_tokens, cached_tokens(&found), reasoning)));
        }
        let _ = sse(s, "[DONE]");
        let _ = s.write_all(b"0\r\n\r\n");
        return;
    }
    // (the prompt's log-probabilities of each prompt, as vLLM writes them: a chat's in the reply's own field, a plain completion's in each of its choices)
    let prompt_of = |i: usize| -> Option<(u32, Vec<Lp>)> {
        let (first, kept) = prompt_lps.get(i / api.n.max(1))?;
        Some((*first, kept.as_ref()?.lock().unwrap_or_else(|e| e.into_inner()).clone()))
    };
    let asked_prompt = v.get("prompt_logprobs").is_some_and(|x| *x != Value::Null);
    let choices: Vec<String> = acc
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let (lps, (done, reasoning)) = (&w.lps, w.ended.as_ref().expect("a choice that ended"));
            let logprobs = match (api.logprobs, prompt_of(i).filter(|_| api.echo)) {
                (None, _) => "null".to_string(),
                _ if chat => wire::chat_logprobs(tok, lps, api.as_ids),
                // (an echo: the prompt's tokens first, as the reply's text begins with the prompt's)
                (Some(_), Some((first, prompt))) => wire::echo_logprobs(tok, first, &prompt, lps, api.as_ids),
                (Some(_), None) => wire::text_logprobs(tok, lps, api.as_ids, &mut 0),
            };
            let prompt_field = match prompt_of(i).filter(|_| asked_prompt && !chat) {
                Some((_, p)) => format!(",\"prompt_logprobs\":{}", wire::prompt_logprobs(tok, &p, api.as_ids)),
                None => String::new(),
            };
            // (the reply's token ids, and a plain completion's prompt's, where the request asks for them: vLLM's `return_token_ids`)
            let ids = match (api.token_ids, chat) {
                (false, _) => String::new(),
                (true, true) => format!(",\"token_ids\":{}", ids_json(&w.ids)),
                (true, false) => format!(",\"prompt_token_ids\":{},\"token_ids\":{}", ids_json(&api.prompt_ids[i]), ids_json(&w.ids)),
            };
            let ids = ids + &ranks_json(&api, lps) + &stop_json(&api, done, w.ids.last(), &r.stop_ids);
            if chat {
                let think = if reasoning.is_empty() || api.hide_reasoning { String::new() } else { format!(",\"reasoning_content\":{0},\"reasoning\":{0}", jstr(reasoning)) };
                let calls = if done.calls.is_empty() {
                    String::new()
                } else {
                    let list: Vec<String> = done.calls.iter().map(|c| format!("{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}", jstr(&tools::new_id()), jstr(&c.name), jstr(&c.arguments))).collect();
                    format!(",\"tool_calls\":[{}]", list.join(","))
                };
                let content = done.content.as_deref().map_or("null".to_string(), jstr);
                format!("{{\"index\":{i},\"message\":{{\"role\":\"assistant\",\"content\":{content}{think}{calls}}},\"logprobs\":{logprobs},\"finish_reason\":\"{}\"{ids}}}", done.finish_reason)
            } else {
                let text = format!("{}{}", api.echo_texts.get(i).map_or("", String::as_str), done.content.as_deref().unwrap_or(""));
                format!("{{\"index\":{i},\"text\":{},\"logprobs\":{logprobs},\"finish_reason\":\"{}\"{prompt_field}{ids}}}", jstr(&text), done.finish_reason)
            }
        })
        .collect();
    let chat_prompt = match prompt_of(0).filter(|_| asked_prompt && chat) {
        Some((_, p)) => format!(",\"prompt_logprobs\":{}", wire::prompt_logprobs(tok, &p, api.as_ids)),
        None => String::new(),
    };
    // (a chat's prompt's ids, where the request asks for them, in the reply's own field)
    let chat_prompt = match api.prompt_ids.first().filter(|_| chat && api.token_ids) {
        Some(ids) => format!("{chat_prompt},\"prompt_token_ids\":{}", ids_json(ids)),
        None => chat_prompt,
    };
    let chat_prompt = chat_prompt + &run.as_ref().map_or(String::new(), |r| r.field(true));
    let body = format!(
        "{{\"id\":\"{ident}\",\"object\":\"{kind}\",\"created\":{created},\"model\":{},\"system_fingerprint\":{}{cut},\"choices\":[{}],\"usage\":{}{chat_prompt}}}",
        jstr(name),
        fp,
        choices.join(","),
        wire::usage_with(prompt_tokens, completion_tokens, cached_tokens(&found), follows.then(|| cached_tokens(&thought)))
    );
    respond_with(s, 200, "application/json", &req.cors, body.as_bytes());
}

/// What a request for a prompt's tokens asks of the answer besides the prompt: the ids (`return_tokens`), each token's own string beside them (vLLM's
/// `return_token_strs`), or the ids with their strings as llama.cpp writes them (`with_pieces`).
#[derive(Default)]
struct TokenForm {
    /// The ids are asked for (`return_tokens`): without it `/v1/glyd/tokenize` answers the count alone, as it did before it had ids to give.
    ids: bool,
    strs: bool,
    pieces: bool,
}

/// The form of a tokens request read off its body and its own fields taken out, so that the rest is read as the request it stands for is. llama.cpp's body is a plain
/// prompt under other names: `content` is the `prompt`, and `add_special` (off unless set, as there) is `add_special_tokens`.
fn token_form(v: &mut Value) -> TokenForm {
    let Value::Object(m) = v else { return TokenForm::default() };
    let mut take = |k: &str| m.iter().position(|(n, _)| n == k).map(|i| m.remove(i).1);
    let form = TokenForm {
        ids: take("return_tokens").and_then(|x| x.as_bool()) == Some(true),
        strs: take("return_token_strs").and_then(|x| x.as_bool()) == Some(true),
        pieces: take("with_pieces").and_then(|x| x.as_bool()) == Some(true),
    };
    let (content, special) = (take("content"), take("add_special"));
    take("parse_special");
    if let (Some(text), false) = (content, m.iter().any(|(n, _)| n == "prompt" || n == "messages")) {
        m.push(("prompt".to_string(), text));
        if !m.iter().any(|(n, _)| n == "add_special_tokens") {
            m.push(("add_special_tokens".to_string(), Value::Bool(special.and_then(|x| x.as_bool()) == Some(true))));
        }
    }
    form
}

/// The answer to a request for a prompt's tokens: the count (`prompt_tokens`, and `count` as vLLM names it), the context, the ids the engine would run (`tokens`; of several
/// prompts, a list each), each token's string where asked for (`token_strs`, else null), and, for a chat, the text its template made (`prompt`).
fn tokenized(sh: &Shared, prompts: &[Prompt], chat: bool, form: &TokenForm) -> String {
    let piece = |id: u32| jstr(&sh.tok.piece(id).unwrap_or_default());
    let ids = |p: &Prompt| {
        let l: Vec<String> = match form.pieces {
            true => p.ids.iter().map(|&id| format!("{{\"id\":{id},\"piece\":{}}}", piece(id))).collect(),
            false => p.ids.iter().map(u32::to_string).collect(),
        };
        format!("[{}]", l.join(","))
    };
    let strs = |p: &Prompt| format!("[{}]", p.ids.iter().map(|&id| piece(id)).collect::<Vec<_>>().join(","));
    // (one prompt: its list; several, as a plain completion may have: a list of theirs)
    let each = |f: &dyn Fn(&Prompt) -> String| match prompts {
        [one] => f(one),
        many => format!("[{}]", many.iter().map(f).collect::<Vec<_>>().join(",")),
    };
    let n: usize = prompts.iter().map(|p| p.ids.len()).sum();
    let token_strs = if form.strs { each(&strs) } else { "null".to_string() };
    let prompt = if chat { format!(",\"prompt\":{}", each(&|p| jstr(&p.text))) } else { String::new() };
    format!("{{\"prompt_tokens\":{n},\"count\":{n},\"max_model_len\":{},\"tokens\":{},\"token_strs\":{token_strs}{prompt}}}", sh.window, each(&ids))
}

/// The most tokens a request for a prompt's tokens or for their text takes: twice the context, at least 131,072 (vLLM's `max_tokenize_tokens` where it is not set).
fn max_tokenize(sh: &Shared) -> usize {
    (2 * sh.window).max(131_072)
}

/// `POST /v1/glyd/detokenize` (and `/detokenize`): the text of `tokens`, a list of the vocabulary's ids, as the tokenizer writes them together, the special tokens with them
/// unless `skip_special_tokens` is true. The text is in `prompt` (vLLM's name) and in `content` (llama.cpp's).
fn detokenize(sh: &Shared, s: &mut dyn Conn, req: &Req) {
    let bad = |s: &mut dyn Conn, msg: &str| respond_with(s, 400, "application/json", &req.cors, error_body(msg, 400).as_bytes());
    let body = match json_body(req) {
        Ok(b) => b,
        Err((code, m)) => return respond_with(s, code, "application/json", &req.cors, error_body(&m, code).as_bytes()),
    };
    let Some(v) = read_json(req, body) else {
        return bad(s, "the body is not JSON");
    };
    let Some(list) = v.get("tokens").and_then(Value::as_array) else {
        return bad(s, "`tokens` must be a list of token ids");
    };
    if list.len() > max_tokenize(sh) {
        return bad(
            s,
            &format!("`tokens` has {} ids, more than the {} a request for their text takes (twice the context, at least 131072)", list.len(), max_tokenize(sh)),
        );
    }
    let ids: Option<Vec<u32>> = list.iter().map(|x| x.as_u64().filter(|&t| (t as usize) < sh.vocab).map(|t| t as u32)).collect();
    let Some(ids) = ids else {
        return bad(s, &format!("`tokens` has one that is not a token of the vocabulary (size {})", sh.vocab));
    };
    let skip = v.get("skip_special_tokens").and_then(Value::as_bool) == Some(true);
    match sh.tok.decode_with(&ids, skip) {
        Ok(text) => respond_with(s, 200, "application/json", &req.cors, format!("{{\"prompt\":{0},\"content\":{0}}}", jstr(&text)).as_bytes()),
        Err(e) => bad(s, &e.to_string()),
    }
}

/// `POST /chat_tokenize`'s answer as TGI writes it: the chat as its template wrote it (`templated_text`) and each of its tokens with its text and the bytes of the
/// text it stands for (`tokenize_response`: `id`, `text`, `start`, `stop`). Where the tokenizer's ranges are not the prompt's tokens (a prompt with images), each
/// token's text is empty and its range 0, as TGI's are where it has none.
fn chat_tokenized(sh: &Shared, p: &Prompt) -> String {
    let ranges = sh.tok.encode_offsets(&p.text).filter(|r| r.len() == p.ids.len() && r.iter().zip(&p.ids).all(|(a, b)| a.0 == *b));
    let tokens: Vec<String> = match ranges {
        Some(r) => r
            .iter()
            .map(|&(id, a, b)| {
                let text = p.text.as_bytes().get(a..b.max(a)).map_or(String::new(), |t| String::from_utf8_lossy(t).into_owned());
                format!("{{\"id\":{id},\"text\":{},\"start\":{a},\"stop\":{b}}}", jstr(&text))
            })
            .collect(),
        None => p.ids.iter().map(|id| format!("{{\"id\":{id},\"text\":\"\",\"start\":0,\"stop\":0}}")).collect(),
    };
    format!("{{\"tokenize_response\":[{}],\"templated_text\":{}}}", tokens.join(","), jstr(&p.text))
}

/// `GET /tokenizer_info` as vLLM's clients read it: what the model's tokenizer_config.json sets of its special tokens, the context as `model_max_length`, the
/// tokens added to the vocabulary (`added_tokens_decoder`: by id, their text and whether each is special) and the chat template's text. No `tokenizer_class`:
/// Glyd's tokenizer is no Python class.
fn tokenizer_info(sh: &Shared) -> String {
    use tools::obj;
    let mut o: Vec<(&str, Value)> = sh.chat.as_ref().map_or_else(Vec::new, |c| c.tokens().iter().map(|(k, t)| (*k, Value::from(t.as_str()))).collect());
    o.push(("model_max_length", Value::from(sh.window as u64)));
    let added: Vec<(String, Value)> = sh
        .tok
        .added_tokens()
        .into_iter()
        .map(|(id, content, special)| (id.to_string(), obj(vec![("content", Value::from(content.as_str())), ("special", Value::Bool(special))])))
        .collect();
    o.push(("added_tokens_decoder", Value::Object(added)));
    if let Some(c) = sh.chat.as_ref() {
        o.push(("chat_template", Value::from(c.source())));
    }
    json::to_compact(&obj(o))
}

/// SGLang's `POST /parse_function_call` (`calls`) and `POST /separate_reasoning`: `text`, a reply as the model would write it, read as the server reads the
/// model's replies (its tokens through the family's reader, its row of the table of parsers, the split of its thinking). The model's own row and marks are what
/// read it: the parser a request names (`tool_call_parser`, `reasoning_parser`) is not looked up. A call: `normal_text` (the text the calls leave) and `calls`,
/// each with `tool_index` (its tool's place in `tools`, -1 for none), `name` and `parameters` (its arguments as JSON text). The thinking: `reasoning_text` and
/// `text`, with the blocks where `return_blocks` asks (a text that closes its thinking before it opens one began inside it). Err: why the body is not one.
fn read_text(sh: &Shared, body: &[u8], calls: bool) -> std::result::Result<String, String> {
    use tools::obj;
    let v =
        std::str::from_utf8(body).ok().and_then(|t| json::parse(t).ok()).filter(|v| matches!(v, Value::Object(_))).ok_or("the body is not a JSON object")?;
    let text = v.get("text").and_then(Value::as_str).ok_or("`text`: the model's text to read")?;
    let row = sh.chat.as_ref().map_or_else(Row::hermes, |c| c.row().clone());
    let list: Vec<Value> = v.get("tools").and_then(Value::as_array).map(<[Value]>::to_vec).unwrap_or_default();
    let (open, close) = row.split_marks();
    let cfg = Cfg {
        chat: !calls,
        in_thinking: !calls && text.find(&close).is_some_and(|c| text.find(&open).is_none_or(|o| c < o)),
        tools: calls.then(|| ToolsCfg { choice: ToolChoice::Auto, parallel: true, row: row.clone(), list: list.clone(), prefix: String::new(), stream: false }),
        reader: crate::reader::ReaderKind::of(&row, ""),
        marks: sh.chat.as_ref().map(|c| c.row().split_marks()),
        by_id: reader_marks(sh),
        ..Cfg::default()
    };
    let mut c = Choice::new(cfg);
    for id in sh.tok.encode_with(text, false).map_err(|e| e.to_string())? {
        c.token(&sh.tok, id).map_err(|e| e.to_string())?;
    }
    let (_, done) = c.end(&sh.tok, Finish::Stop).map_err(|e| e.to_string())?;
    let normal = done.content.unwrap_or_default();
    if calls {
        let index = |name: &str| {
            list.iter().position(|t| t.get("function").and_then(|f| f.get("name")).or_else(|| t.get("name")).and_then(Value::as_str) == Some(name))
        };
        let found: Vec<Value> = done
            .calls
            .iter()
            .map(|k| {
                let i = index(&k.name).map_or(Value::Number("-1".to_string()), |i| Value::from(i as u64));
                obj(vec![("tool_index", i), ("name", Value::from(k.name.as_str())), ("parameters", Value::from(k.arguments.as_str()))])
            })
            .collect();
        return Ok(json::to_compact(&obj(vec![("normal_text", Value::from(normal.as_str())), ("calls", Value::Array(found))])));
    }
    let mut o = vec![("reasoning_text", Value::from(c.reasoning.as_str())), ("text", Value::from(normal.as_str()))];
    if v.get("return_blocks").and_then(Value::as_bool) == Some(true) {
        let reasoning: Vec<Value> = [c.reasoning.as_str()].into_iter().filter(|r| !r.is_empty()).map(Value::from).collect();
        let block = |kind: &str, t: &Value| obj(vec![("type", Value::from(kind)), ("text", t.clone())]);
        let mut blocks: Vec<Value> = reasoning.iter().map(|r| block("reasoning", r)).collect();
        blocks.push(block("text", &Value::from(normal.as_str())));
        o.push(("reasoning_blocks", Value::Array(reasoning)));
        o.push(("text_blocks", Value::Array(vec![Value::from(normal.as_str())])));
        o.push(("blocks", Value::Array(blocks)));
    }
    Ok(json::to_compact(&obj(o)))
}

/// How long `GET /health_generate` waits for its token, or for the engine to show it is stepping (SGLang's 20 seconds).
const HEALTH_GENERATE: Duration = Duration::from_secs(20);

/// `GET /health_generate` (SGLang's): one token run through the engine, greedily, from a prompt of token 0. 200 once the token comes, or once the engine has
/// stepped while it waited (a busy engine is alive: its own work shows it); 503 where the engine failed or did neither within `HEALTH_GENERATE`. The sequence is
/// ended either way, and counts in the metrics as any sequence does.
fn health_generate(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let unhealthy = |s: &mut dyn Conn, why: &str| respond_with(s, 503, "application/json", &req.cors, error_body(why, 503).as_bytes());
    if let Some((_, e)) = sh.rt.failed.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return unhealthy(s, &format!("the engine has failed: {e}"));
    }
    // (a round that has run longer than the probe would wait is a stuck engine, said at once with how long, before the watchdog's bound ends the server)
    if let Some(ran) = sh.rt.watch.running(watchdog::now()).filter(|ran| *ran >= HEALTH_GENERATE) {
        return unhealthy(s, &watchdog::stuck_words(ran, sh.rt.watch.bound()));
    }
    // (one probe runs at a time and its answer is kept a few seconds: probes that come meanwhile are given it, and add no work)
    match sh.rt.watch.probe_with(&watchdog::now, || generate_one(sh, tx)) {
        Ok(()) => respond_with(s, 200, "application/json", &req.cors, b"{\"status\":\"ok\"}"),
        Err(why) => unhealthy(s, &why),
    }
}

/// The deep probe's token: Ok once it comes, or once the engine has stepped while it waited; Err says why not.
fn generate_one(sh: &Shared, tx: &Sender<Job>) -> std::result::Result<(), String> {
    let steps = || sh.rt.sched[3].load(Ordering::Relaxed) + sh.rt.sched[27].load(Ordering::Relaxed);
    let before = steps();
    let one = Reply {
        params: Params { temperature: 0.0, ..Params::default() },
        max_new: 1,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let h = (Remote { tx: tx.clone(), window: sh.window }).start(&[0], &one).map_err(|e| e.to_string())?;
    let until = std::time::Instant::now() + HEALTH_GENERATE;
    let verdict = loop {
        match h.events.recv_timeout(Duration::from_millis(100)) {
            Ok(Ev::Token(_) | Ev::End(Ok(_))) => break Ok(()),
            Ok(Ev::End(Err(e))) => break Err(e.to_string()),
            Ok(_) => {}
            Err(RecvTimeoutError::Disconnected) => break Err("the engine stopped".to_string()),
            Err(RecvTimeoutError::Timeout) if steps() != before => break Ok(()),
            Err(RecvTimeoutError::Timeout) if std::time::Instant::now() >= until => {
                break Err(format!("the engine ran no step in {} s", HEALTH_GENERATE.as_secs()))
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    };
    // (the sequence is ended where it has not: its events are no longer read, and the engine lets it go at its next round)
    h.abort.store(true, Ordering::Relaxed);
    verdict
}

/// What a `POST /abort_request` body asks to end: the requests its `rid` names (a request's id, or a list of them), or every request (None: no `rid`, an empty one,
/// or `abort_all: true`, as SGLang reads them). Err: why the body is not one.
pub(crate) fn abort_of(body: &[u8]) -> std::result::Result<Option<Vec<String>>, String> {
    let Some(v) = std::str::from_utf8(body).ok().and_then(|t| json::parse(t).ok()).filter(|v| matches!(v, Value::Object(_))) else {
        return Err("the body is not a JSON object".to_string());
    };
    let rids: Vec<String> = match v.get("rid") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(r)) => vec![r.clone()],
        Some(Value::Array(l)) if l.iter().all(|x| x.as_str().is_some()) => l.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        Some(_) => return Err("`rid`: a request's id, or a list of them".to_string()),
    };
    let rids: Vec<String> = rids.into_iter().filter(|r| !r.is_empty()).collect();
    Ok((v.get("abort_all").and_then(Value::as_bool) != Some(true) && !rids.is_empty()).then_some(rids))
}

/// `POST /abort_request` (SGLang's): `rid`, a request's id or a list of them, asks the requests it names to end, as `/v1/glyd/requests/ID/cancel` does (an id
/// as a reply has it, or as the request's `request_id` gave it). No `rid`, or `abort_all: true`, asks every request to end: a request that manages the server,
/// held as `glyd stop` is (`service::manage_check`). 200 with how many were asked, whether or not one had the id, as SGLang's is.
fn abort_request(s: &mut dyn Conn, req: &Req, ctx: &Ctx) {
    // (the body as it inflates, where it came compressed; the secret's MAC is over the bytes as they came)
    let body = match body_of(req) {
        Ok(b) => b,
        Err((code, why)) => return respond_with(s, code, "application/json", &req.cors, error_body(&why, code).as_bytes()),
    };
    let n = match abort_of(&body) {
        Err(why) => return respond_with(s, 400, "application/json", &req.cors, error_body(&why, 400).as_bytes()),
        Ok(None) => {
            if let Err(why) = crate::service::manage_check(req.peer, ctx.port, "POST", "/abort_request", &req.body.get(), req.control.as_deref()) {
                ctx.rt.figures.refused_for(403, "secret");
                return respond_with(s, 403, "application/json", &req.cors, error_body(&why, 403).as_bytes());
            }
            track_cancel_all(&ctx.rt, "asked").len()
        }
        Ok(Some(rids)) => rids.iter().map(|r| track_cancel_named(&ctx.rt, r, &key_scope(req.auth.as_deref()), "asked")).sum(),
    };
    respond_with(s, 200, "application/json", &req.cors, format!("{{\"aborted\":{n}}}").as_bytes());
}

/// The fields a request may carry that this server reads (a value of some is refused, in words: `unsupported`, `invalid`), with NO_EFFECT's, NOT_DONE's and CONSTRAINED's the ones it knows: another is said once on the
/// program's standard error where it comes, not taken for something it is not.
const DONE: &[&str] = &[
    "messages",
    "prompt",
    "model",
    "bad_words",
    "bad_words_token_ids",
    "reasoning_ended",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "prompt_logprobs",
    "logprob_token_ids",
    "max_tokens",
    "max_completion_tokens",
    "fit_max_tokens",
    "n",
    "presence_penalty",
    "response_format",
    "structured_outputs",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
    "grammar",
    "guided_decoding_backend",
    "seed",
    "stop",
    "stream",
    "stream_options",
    "stream_interval",
    "temperature",
    "top_p",
    "tools",
    "tool_choice",
    "reasoning_effort",
    "thinking_token_budget",
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "include_reasoning",
    "parallel_tool_calls",
    "top_k",
    "min_p",
    "repetition_penalty",
    "repeat_last_n",
    "typical_p",
    "top_n_sigma",
    "xtc_probability",
    "xtc_threshold",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "dry_sequence_breakers",
    "dynatemp_range",
    "dynatemp_exponent",
    "adaptive_target",
    "adaptive_decay",
    "samplers",
    "stop_token_ids",
    "include_stop_str_in_output",
    "ignore_eos",
    "min_tokens",
    "skip_special_tokens",
    "allowed_token_ids",
    "echo",
    "add_generation_prompt",
    "continue_final_message",
    "add_special_tokens",
    "documents",
    "chat_template_kwargs",
    "request_id",
    "return_tokens_as_token_ids",
    "return_token_ids",
    RESUME,
    "return_progress",
    "best_of",
    "suffix",
    "cache_salt",
    "draft",
    "cache_pin_seconds",
    "truncate_prompt_tokens",
    "truncation_side",
    "priority",
];

/// The fields that change nothing on a server of one model on this computer.
const NO_EFFECT: &[&str] = &[
    "user",
    "watermarking",
    "length_penalty",
    "spaces_between_special_tokens",
    "session_id",
    "store",
    "metadata",
    "safety_identifier",
    "prompt_cache_key",
    "verbosity",
    "modalities",
    "routed_experts_prompt_start",
    "mm_processor_kwargs",
];

/// The fields of a request that are in none of the lists above.
fn unknown(v: &Value) -> impl Iterator<Item = &String> {
    let known = |k: &str| DONE.contains(&k) || NO_EFFECT.contains(&k) || NOT_DONE.iter().any(|(n, _)| *n == k) || CONSTRAINED.contains(&k);
    v.as_object().unwrap_or(&[]).iter().map(|(k, _)| k).filter(move |k| !known(k))
}

/// A field of a request that the server does not know, said once.
fn warn_unknown(v: &Value, chat: bool) {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    for k in unknown(v) {
        if let Ok(mut said) = SAID.lock() {
            if said.len() < 64 && !said.contains(k) {
                // (a client that sends names without end is told of the first few: the list and its search stay small)
                said.push(k.clone());
                eprintln!("glyd: a {} request has a field this server does not know, {k:?}: it has no effect", if chat { "chat" } else { "completions" });
            }
        }
    }
}

/// What a streamed reply's head says besides its type and its CORS headers, on each of the four streams (the completions', the Messages', the Responses' and
/// Ollama's lines): `X-Accel-Buffering: no`, so that a proxy (nginx) passes each event on as it comes and does not hold it in its buffer, as TGI's streams say;
/// and the timings TGI's answers carry that are known as a stream begins: `X-Prompt-Tokens` and `X-Validation-Time`, the milliseconds from the request read
/// to its prompt made and sent to the engine (its parsing, its chat template, its tokens).
pub(crate) fn stream_headers(req: &Req, prompt_tokens: usize) -> String {
    format!("X-Accel-Buffering: no\r\nX-Prompt-Tokens: {prompt_tokens}\r\nX-Validation-Time: {}\r\n", req.received.elapsed().as_millis())
}

/// The headers of a streamed reply, and (a chat's) the first chunk of every choice, which carries the role.
fn start_stream(s: &mut dyn Conn, head: &str, chat: bool, api: &Api, cors: &str) -> bool {
    let h = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n{cors}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    if s.write_all(h.as_bytes()).is_err() {
        return false;
    }
    for i in 0..api.total {
        // (OpenAI's chunks carry `"usage": null` where the stream's last chunk has the usage: `stream_options.include_usage`; the usage so far with
        // `continuous_usage_stats`, none of the reply's tokens yet)
        let usage = api.chunk_usage(i, 0);
        // (the prompt's ids, where the request asks for them: a chat's in its role chunk, a plain completion's in its echo's, as vLLM sends them)
        let prompt_ids = match api.prompt_ids.get(i) {
            Some(ids) if api.token_ids => format!(",\"prompt_token_ids\":{}", ids_json(ids)),
            _ => String::new(),
        };
        let first = if chat {
            format!("{head},\"choices\":[{{\"index\":{i},\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"logprobs\":null,\"finish_reason\":null}}]{usage}{prompt_ids}}}")
        } else if let Some(t) = api.echo_texts.get(i) {
            // (a plain completion that echoes its prompt: the first chunk of each choice is the prompt)
            let ids = if api.token_ids { format!("{prompt_ids},\"token_ids\":[]") } else { String::new() };
            format!("{head},\"choices\":[{{\"index\":{i},\"text\":{},\"logprobs\":null,\"finish_reason\":null{ids}}}]{usage}}}", jstr(t))
        } else {
            continue;
        };
        if sse(s, &first).is_err() {
            return false;
        }
    }
    true
}

/// A chunk of a streamed reply for choice `i`: its delta (`fields`, the inside of a chat's delta object, or a plain completion's text) with the log-probabilities that go with it, and the finish reason where it ends.
/// False where the client has gone.
#[allow(clippy::too_many_arguments)]
fn stream_chunk(
    s: &mut dyn Conn,
    cors: &str,
    started: &mut bool,
    head: &str,
    chat: bool,
    api: &Api,
    tok: &Tok,
    i: usize,
    fields: &str,
    lps: &[Lp],
    offset: &mut usize,
    finish: Option<&str>,
    made: usize,
    ids: &str,
) -> bool {
    if !*started {
        *started = true;
        if !start_stream(s, head, chat, api, cors) {
            return false;
        }
    }
    let logprobs = if api.logprobs.is_none() || (lps.is_empty() && finish.is_none()) {
        "null".to_string()
    } else if chat {
        wire::chat_logprobs(tok, lps, api.as_ids)
    } else {
        wire::text_logprobs(tok, lps, api.as_ids, offset)
    };
    let finish = finish.map_or("null".to_string(), |f| format!("\"{f}\""));
    let choice = if chat {
        format!("{{\"index\":{i},\"delta\":{{{fields}}},\"logprobs\":{logprobs},\"finish_reason\":{finish}{ids}}}")
    } else {
        // (a plain completion's text is in `fields` as the chat's content key: its value is the text)
        let text = fields.strip_prefix("\"content\":").unwrap_or("\"\"");
        format!("{{\"index\":{i},\"text\":{text},\"logprobs\":{logprobs},\"finish_reason\":{finish}{ids}}}")
    };
    sse(s, &format!("{head},\"choices\":[{choice}]{}}}", api.chunk_usage(i, made))).is_ok()
}

/// How long a request's thread waits for its reply's next piece before it looks at its client.
const WAIT_TICK: Duration = Duration::from_secs(1);

/// A comment of a server-sent stream (clients skip it): a stream that waits shows it is alive.
fn sse_comment(s: &mut dyn Conn) -> bool {
    s.write_all(b"b\r\n: waiting\n\n\r\n").and_then(|_| s.flush()).is_ok()
}

/// Whether the client of a connection has closed it (a request that waited in line for a reply nobody reads).
fn client_gone(s: &dyn Conn) -> bool {
    s.gone()
}

/// The bytes one piece of a reply that is not streamed comes to as its answer writes it: its text, thinking and calls (as a delta's fields are written),
/// its log-probabilities (as the choice's are), its ids. What an answer counted as it is made counts (`Conn::take`).
fn piece_bytes(tok: &Tok, chat: bool, api: &Api, d: &Delta) -> usize {
    piece_bytes_of(tok, chat, api.logprobs, api.as_ids, d)
}

/// `piece_bytes` of a request that asks for `logprobs`, named by id where `as_ids`.
fn piece_bytes_of(tok: &Tok, chat: bool, logprobs: Option<usize>, as_ids: bool, d: &Delta) -> usize {
    let lps = match (logprobs, d.lps.is_empty()) {
        (Some(_), false) if chat => wire::chat_logprobs(tok, &d.lps, as_ids).len(),
        (Some(_), false) => wire::text_logprobs(tok, &d.lps, as_ids, &mut 0).len(),
        _ => 0,
    };
    let ids = if d.ids.is_empty() { 0 } else { ids_json(&d.ids).len() };
    delta_fields(d).len() + lps + ids
}

/// A list of token ids as JSON.
fn ids_json(ids: &[u32]) -> String {
    format!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","))
}

/// The places of the tokens of `lps` among all the model could have written (`sampler::Lp::rank`), as the choice's `token_ranks`, where the request asks for its
/// tokens' ids and their log-probabilities; else nothing.
fn ranks_json(api: &Api, lps: &[Lp]) -> String {
    if !api.token_ids || api.logprobs.is_none() {
        return String::new();
    }
    format!(",\"token_ranks\":{}", ids_json(&lps.iter().map(|l| l.rank).collect::<Vec<_>>()))
}

/// What ended a choice, as its `stop_reason` (vLLM's field), where the request asks for its tokens' ids: the stop string, or the id of the request's own stop token
/// (`stops`; `last`, the reply's last token); null where the model's own end of the reply did, or its length, or a cancel.
fn stop_json(api: &Api, done: &crate::choice::Done, last: Option<&u32>, stops: &[u32]) -> String {
    if !api.token_ids {
        return String::new();
    }
    let why = match (&done.stop, last.filter(|t| stops.contains(t))) {
        (Some(s), _) => jstr(s),
        (None, Some(t)) if !matches!(done.finish_reason, "length" | "cancelled") => t.to_string(),
        _ => "null".to_string(),
    };
    format!(",\"stop_reason\":{why}")
}

/// A server-sent event as one chunk of the chunked body.
fn sse(s: &mut dyn Conn, data: &str) -> std::io::Result<()> {
    let ev = format!("data: {data}\n\n");
    // one write for the chunk (its size, the event, the line end): three small ones would wait on each other's acknowledgements
    s.write_all(format!("{:x}\r\n{ev}\r\n", ev.len()).as_bytes())?;
    s.flush()
}

/// Listens on `addr` (host:port): a thread accepts, a thread of its own reads each connection. The page, the health check and the model list are answered there; a completions request is
/// sent as a `Job` to `tx`. Returns the address it is listening on.
pub fn listen(addr: &str, name: &str, window: usize, key: Option<String>, local_only: bool, tx: Sender<Job>) -> Result<std::net::SocketAddr> {
    listen_loading(addr, name, window, key, local_only, tx, Arc::new(AtomicBool::new(false)))
}

/// `listen` for a server that listens while its model loads (qwenserve): `/health` answers 503 `{"status":"loading"}` for as long as `loading` is set (the program clears it when the model can serve), so
/// a script that waits for a 200 sends its first request after the load and not before. Nothing else answers differently: the model list, the page and the completions requests (which wait for their turn) are as they were.
pub fn listen_loading(
    addr: &str,
    name: &str,
    window: usize,
    key: Option<String>,
    local_only: bool,
    tx: Sender<Job>,
    loading: Arc<AtomicBool>,
) -> Result<std::net::SocketAddr> {
    listen_with_life(addr, name, window, key, local_only, tx, loading, crate::ops::Life::global())
}

/// `listen_loading` with the life (draining and the requests in flight) it answers to: the process's own for a server, a test's own for a test.
#[allow(clippy::too_many_arguments)]
pub fn listen_with_life(
    addr: &str,
    name: &str,
    window: usize,
    key: Option<String>,
    local_only: bool,
    tx: Sender<Job>,
    loading: Arc<AtomicBool>,
    life: Arc<crate::ops::Life>,
) -> Result<std::net::SocketAddr> {
    listen_in(addr, name, window, key, local_only, tx, loading, life, crate::runtime::context::Context::current())
}

/// `listen_with_life` for the model of the runtime context `rt`: the process's own for a server of one model, its own for each model of a process that serves several (and for a test's).
#[allow(clippy::too_many_arguments)]
pub fn listen_in(
    addr: &str,
    name: &str,
    window: usize,
    key: Option<String>,
    local_only: bool,
    tx: Sender<Job>,
    loading: Arc<AtomicBool>,
    life: Arc<crate::ops::Life>,
    rt: Arc<crate::runtime::context::Context>,
) -> Result<std::net::SocketAddr> {
    crate::ops::init();
    let _ = rt.figures.model.set(name.to_string());
    let key = Arc::new(key.map(|k| key_digest(&k)));
    let name = Arc::new(name.to_string());
    // (the connections are the front end's: tasks of its own runtime, up to MAX_OPEN at once; what answers a request runs on threads, as before)
    // (TLS where the process serves it: `tls::configure` set it before the server listens)
    let tls = tls::current();
    // (its connections bounded with the process's other listeners, with a share for one address: src/server/conns.rs)
    let conns = conns::process();
    let bound = frontend::serve(addr, move |port| Ctx { name, window, key, local_only, port, tx, loading, life, times: Times::default(), rt, tls, conns })
        .map_err(|e| not_bound(addr, &e))?;
    Ok(bound)
}

/// Why the server does not listen on `addr`. A taken port is said to be `in use` on every system, the words the command line looks for to try the next port or
/// to name another: Windows has other words for it ("Only one usage of each socket address ..."), and answers "forbidden" for a port that it keeps for a program
/// of its own (Hyper-V, WSL and Docker reserve ranges of them), which is as little to be had.
fn not_bound(addr: &str, e: &std::io::Error) -> Error {
    use std::io::ErrorKind::{AddrInUse, PermissionDenied};
    let own = e.to_string();
    match e.kind() {
        AddrInUse if !own.to_lowercase().contains("in use") => Error(format!("{addr}: address already in use ({own})")),
        PermissionDenied if cfg!(windows) => {
            Error(format!("{addr}: address in use by Windows ({own}; the ranges it keeps: netsh interface ipv4 show excludedportrange protocol=tcp)"))
        }
        _ => Error(format!("{addr}: {own}")),
    }
}

/// `listen_in` on a Unix socket at `path` (`glyd serve --uds PATH`, #586): the socket made owner-only and taken away when the process ends (src/server/unix.rs),
/// the API answering on it with the key, the Host and Origin checks, the bounds and the shares of connections and bodies it has over a port (every connection of the
/// socket is one client, `frontend::UNIX_CLIENT`), no TLS. A request over it comes from no address, so the requests that manage the server (taken from this
/// computer's own address, with the account's secret) are refused as they are from another address. Returns the path it listens on.
#[cfg(unix)]
pub fn listen_unix(path: &std::path::Path, name: &str, window: usize, key: Option<String>, tx: Sender<Job>) -> Result<std::path::PathBuf> {
    let at = listen_unix_in(path, name, window, key, tx, crate::ops::Life::global(), crate::runtime::context::Context::current(), conns::process())?;
    // (taken away when the process ends: its exit, Ctrl-C, the terminal closing)
    unix::remove_at_exit(&at);
    Ok(at)
}

/// `listen_unix` for the model of the runtime context `rt`, with the life and the bounds of connections it answers to (a test's own), and the socket left as it is when the
/// process ends (`unix::remove_at_exit` is the process's one, for the one server it runs).
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn listen_unix_in(
    path: &std::path::Path,
    name: &str,
    window: usize,
    key: Option<String>,
    tx: Sender<Job>,
    life: Arc<crate::ops::Life>,
    rt: Arc<crate::runtime::context::Context>,
    conns: Arc<conns::Conns>,
) -> Result<std::path::PathBuf> {
    crate::ops::init();
    let _ = rt.figures.model.set(name.to_string());
    let (listener, at) = unix::bind(path).map_err(Error)?;
    let key = Arc::new(key.map(|k| key_digest(&k)));
    let name = Arc::new(name.to_string());
    let made = frontend::serve_unix(listener, move || Ctx {
        name,
        window,
        key,
        // (a socket is this computer's own: the Host and Origin checks are on, as on its own address)
        local_only: true,
        port: 0,
        tx,
        loading: Arc::new(AtomicBool::new(false)),
        life,
        times: Times::default(),
        rt,
        tls: None,
        conns,
    });
    if let Err(e) = made {
        unix::discard(&at);
        return Err(Error(format!("{}: {e}", at.display())));
    }
    Ok(at)
}

/// A refusal of the Host or the Origin as the Python server's was: a JSON error of type `Forbidden`.
fn forbidden_body(why: &str, code: u16) -> String {
    format!("{{\"error\":{{\"message\":{},\"type\":\"Forbidden\",\"code\":{code}}}}}", jstr(why))
}

/// One connection's request. The checks come in the order of the Python server's layers: the Host and the Origin where the server is on this computer's own address (everything is refused for them, the page too), a CORS
/// preflight, the key for the API.
/// What the server answers a request under: its model's name and window, its key, whether it is on its own address only, the engine's queue, and its life.
#[derive(Clone)]
pub(crate) struct Ctx {
    pub name: Arc<String>,
    pub window: usize,
    pub key: Arc<Option<[u8; 32]>>,
    pub local_only: bool,
    pub port: u16,
    pub tx: Sender<Job>,
    pub loading: Arc<AtomicBool>,
    pub life: Arc<crate::ops::Life>,
    pub times: Times,
    /// The model's runtime context: what /v1/glyd/info, /metrics and /stats read, and where the requests are counted.
    pub rt: Arc<crate::runtime::context::Context>,
    /// The TLS the connections are served with, where it is on (each takes the certificate in use when it comes: `tls::Tls::accept`).
    pub tls: Option<Arc<tls::Tls>>,
    /// The listener's connections, held to its bounds and to the share of one address (`conns::Conns`).
    pub conns: Arc<conns::Conns>,
}

/// The times the front end (and the service) gives a connection, each of the whole and not of each read: for its TLS handshake where it serves TLS, for the head of
/// a request, for its body, and for the next request of a connection that has been answered.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Times {
    pub handshake: Duration,
    pub head: Duration,
    pub body: Duration,
    pub idle: Duration,
    /// An answer's write: each piece's, and the least an answer of a stated length is written in whole by (`frontend::whole_write`).
    pub write: Duration,
    /// The slowest a reader of an answer of a stated length is taken for, bytes a second (`--min-read-rate`; 0: no deadline for the whole), and the
    /// most the whole may take whatever its length (`--write-deadline-max`; zero: none).
    pub read_rate: u64,
    pub write_most: Duration,
}

/// The slowest reader an answer of a stated length is written whole for where the operator says no other: 64 KiB a second (half a megabit: a link
/// slower than that is cut once it has held the answer for its length at this rate, and a minute at least).
pub const READ_RATE: u64 = 64 << 10;

/// The operator's rule for an answer's whole write (`--min-read-rate`, `--write-deadline-max`), set where the server starts: the rate, and the ceiling
/// in seconds.
static WRITE_RULE: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((READ_RATE, 0));

/// `--min-read-rate BYTES` and `--write-deadline-max SECS` as given (None: each as it stands).
pub fn set_write_rule(rate: Option<u64>, most: Option<u64>) {
    let mut r = WRITE_RULE.lock().unwrap_or_else(|e| e.into_inner());
    *r = (rate.unwrap_or(r.0), most.unwrap_or(r.1));
}

impl Default for Times {
    fn default() -> Times {
        let (read_rate, most) = *WRITE_RULE.lock().unwrap_or_else(|e| e.into_inner());
        Times {
            handshake: HANDSHAKE_TIMEOUT,
            head: HEAD_TIMEOUT,
            body: BODY_TIMEOUT,
            idle: IDLE,
            write: WRITE_TIMEOUT,
            read_rate,
            write_most: Duration::from_secs(most),
        }
    }
}

/// The token endpoints under the names other servers' clients ask for (vLLM's and llama.cpp's `/tokenize` and `/detokenize`, llama.cpp's `/apply-template`), beside
/// `/v1/glyd/tokenize` and `/v1/glyd/detokenize`.
const TOKEN_PATHS: [&str; 3] = ["/tokenize", "/detokenize", "/apply-template"];

/// `/v1/glyd/info` and the names other servers' clients ask for it by: TGI's `/info`, SGLang's `/model_info`, `/server_info` and their older `/get_model_info`
/// and `/get_server_info`, and TensorRT-LLM's `/server_info` and `/memory_status`. Each answers what `/v1/glyd/info` answers, behind the key as it is.
pub(crate) const INFO_PATHS: [&str; 7] = ["/v1/glyd/info", "/info", "/model_info", "/get_model_info", "/server_info", "/get_server_info", "/memory_status"];

/// The routes outside `/v1` that other servers' clients call and Glyd answers in their shapes, each behind the key as its kin is: SageMaker's `/invocations` (a
/// chat or a completion), vLLM's `/load` (the requests in flight, as `/metrics` says them) and `/tokenizer_info`, SGLang's `/health_generate` (a token run),
/// `/abort_request`, `/parse_function_call` and `/separate_reasoning` (the model's readers run on a text), TGI's `/chat_tokenize`.
pub(crate) const OTHER_GUARDED: [&str; 8] =
    ["/invocations", "/load", "/health_generate", "/tokenizer_info", "/chat_tokenize", "/abort_request", "/parse_function_call", "/separate_reasoning"];

/// Whether the key guards `path` where the server has one: everything under `/v1` and `/api/`, the metrics, and the paths outside `/v1` that say what a prompt is or
/// what the model is (`/props`, the description's other names), or that run it or end its requests (`OTHER_GUARDED`), and the other servers' routes Glyd has not.
/// A path that asks for a reply is guarded whatever its name (`generates`), so that a new one cannot be left open by a list it is not on.
fn guarded(path: &str) -> bool {
    path.starts_with("/v1")
        || generates("POST", path, None)
        || path.starts_with("/api/")
        || path == "/metrics"
        || path == "/props"
        || TOKEN_PATHS.contains(&path)
        || INFO_PATHS.contains(&path)
        || OTHER_GUARDED.contains(&path)
        || path == sleep::ASLEEP_PATH
        || sleep::SLEEP_PATHS.contains(&path)
        || sleep::WAKE_PATHS.contains(&path)
        || weights::OTHERS.contains(&path)
        || path == weights::PAUSED_PATH
        || RANK_PATHS.contains(&path)
        || path == COHERE_EMBED
        || POOLED_PATHS.contains(&path)
        || not_here(path).is_some()
}

/// The key a request for `path` is held to, where the server has one and it guards the path (`guarded`): none on the weights' route where they have a key of their own, which is
/// proved (`share::gate`), and none on `/metrics` where the operator opened it (`--metrics-no-auth`).
fn held_key<'a>(path: &str, ctx: &'a Ctx) -> Option<&'a [u8; 32]> {
    let open = path == "/metrics" && ctx.rt.metrics_open.load(Ordering::Relaxed);
    if open || !guarded(path) {
        return None;
    }
    ctx.key.as_ref().as_ref().filter(|_| !share::keyed(path))
}

/// Cohere's embedding route, as vLLM serves it (`embeddings::cohere`).
pub(crate) const COHERE_EMBED: &str = "/v2/embed";

/// vLLM's pooling route and SGLang's own embedding route (`embeddings::pooling`, `embeddings::encode`).
pub(crate) const POOLED_PATHS: [&str; 2] = ["/pooling", "/encode"];

const POOLING: &str = "Glyd serves an embedding model's vectors at POST /v1/embeddings (and vLLM's /pooling, SGLang's /encode, Cohere's /v2/embed and \
     Ollama's /api/embed), a reranker's scores at POST /v1/rerank, /score and /classify, and a text model's label-token scores at POST /v1/score \
     with label_token_ids: it has no generative scoring route of this name.";
const AUDIO: &str =
    "Glyd writes text and makes no speech: POST /v1/audio/transcriptions and /v1/audio/translations take a file of speech, where the model served \
     reads audio, and a chat takes a clip as an input_audio part. It has no speech or realtime API.";
const PICTURES: &str = "Glyd writes text: it makes no images or videos.";
const ADAPTERS: &str = "Glyd loads a LoRA adapter while it runs from its own adapter directory by name (POST /v1/load_lora_adapter with lora_name, glyd serve MODEL --lora-dir DIR), not from tensors in a request.";
const WEIGHTS: &str = "Glyd replaces a served model's weights from a directory on the server's disk (POST /v1/glyd/update_weights, glyd serve MODEL --weights-dir DIR), not by this route.";
const MEMORY: &str = "Glyd gives its GPU memory back at POST /v1/glyd/sleep (or /sleep, or /release_memory_occupation) and takes it again at /v1/glyd/wake: it has no route of this name.";
const CACHE: &str = "Glyd's prefix cache lets go of what is not used as room is needed: it has no route that empties it.";
const SESSIONS: &str = "Glyd has no sessions: a conversation's next turn finds its start in the prefix cache, and cache_pin_seconds holds it there longer.";
const PAUSE: &str = "Glyd pauses a server that takes new weights (POST /v1/glyd/pause and /v1/glyd/resume, glyd serve MODEL --weights-dir DIR), and this one does not; a request is cancelled by its id (POST /v1/glyd/requests/ID/cancel, or /abort_request).";
const PROFILE: &str = "Glyd's profiling is a development build's (GLYD_PROF=1 and GET /v1/glyd/prof), not a route of a release.";
const NATIVE: &str = "Glyd has no native generate route: POST /v1/completions takes a prompt or token ids and streams with \"stream\": true.";
const BATCHES: &str = "Glyd has no batch API: send the requests themselves; it runs several at once.";
const KSERVE: &str =
    "Glyd does not speak KServe's tensor protocol: only its health (/v2/health/live, /v2/health/ready) and metadata (/v2); the OpenAI API serves the model.";

/// The routes other servers have that Glyd will not, by path (one that ends in `/` stands for every path under it), each with why in one sentence: answered 501
/// with it, not 404, so a client of another server learns the route is not here and what to use, not that it mistyped.
const NOT_HERE: &[(&str, &str)] = &[
    ("/embeddings", POOLING),
    ("/generative_scoring", POOLING),
    ("/v1/decisions", POOLING),
    ("/v1/systemone", POOLING),
    ("/v1/audio/", AUDIO),
    ("/v1/realtime", AUDIO),
    ("/v1/images/", PICTURES),
    ("/v1/videos", PICTURES),
    ("/load_lora_adapter_from_tensors", ADAPTERS),
    ("/update_weights", WEIGHTS),
    ("/update_weights_from_disk", WEIGHTS),
    ("/update_weights_from_tensor", WEIGHTS),
    ("/update_weights_from_distributed", WEIGHTS),
    ("/update_weights_from_ipc", WEIGHTS),
    ("/init_weights_update_group", WEIGHTS),
    ("/destroy_weights_update_group", WEIGHTS),
    ("/begin_weight_update", WEIGHTS),
    ("/end_weight_update", WEIGHTS),
    ("/update_weight_version", WEIGHTS),
    ("/get_weights_by_name", WEIGHTS),
    ("/weights_checker", WEIGHTS),
    ("/release_memory", MEMORY),
    ("/resume_memory", MEMORY),
    ("/checkpoint/", MEMORY),
    ("/reset_prefix_cache", CACHE),
    ("/reset_mm_cache", CACHE),
    ("/reset_encoder_cache", CACHE),
    ("/flush_cache", CACHE),
    ("/open_session", SESSIONS),
    ("/close_session", SESSIONS),
    ("/pause_generation", PAUSE),
    ("/continue_generation", PAUSE),
    ("/pause", PAUSE),
    ("/resume", PAUSE),
    ("/start_profile", PROFILE),
    ("/stop_profile", PROFILE),
    ("/generate", NATIVE),
    ("/generate_stream", NATIVE),
    ("/vertex", "Glyd has no Vertex AI route: its API is OpenAI's, Anthropic's and Ollama's."),
    ("/vertex_generate", "Glyd has no Vertex AI route: its API is OpenAI's, Anthropic's and Ollama's."),
    ("/cohere/", "Glyd has no Cohere API: its API is OpenAI's, Anthropic's and Ollama's."),
    ("/v1/messages/batches", BATCHES),
    ("/v1/batches", BATCHES),
    ("/v1/chat/completions/batch", BATCHES),
    ("/v2/models/", KSERVE),
    ("/v2/repository/", KSERVE),
    ("/kv_cache_events", "Glyd's cache events are GET /v1/glyd/kv/events (on where the operator sets GLYD_ENGINE_KV_EVENTS=1)."),
    ("/kv_event_sources", "Glyd's cache events are GET /v1/glyd/kv/events (on where the operator sets GLYD_ENGINE_KV_EVENTS=1)."),
    ("/energy_metrics", "Glyd measures no energy: GET /metrics has its requests, tokens, latencies and memory."),
    ("/_internal/tokenize", "Glyd's tokens are POST /tokenize (and /v1/glyd/tokenize)."),
    ("/scale_elastic_ep", "Glyd's GPUs are the ones it was started on: it does not scale its experts' parallelism while it runs."),
    ("/collective_rpc", "Glyd runs no workers to call: its engine is one process."),
    ("/set_internal_state", "Glyd's settings are its start's (flags, the environment, the config file): they are not changed while it runs."),
    ("/set_trace_level", "Glyd's traces are OpenTelemetry's, set by its OTEL_ variables at the start."),
    ("/configure_logging", "Glyd's logs are set at the start (--access-log): they are not changed while it runs."),
];

/// Whether `path` is another server's name for a sleep, a wake or the question whether it sleeps (`sleep`): vLLM's and SGLang's, not Glyd's own.
pub(crate) fn sleep_of_others(path: &str) -> bool {
    !path.starts_with("/v1/glyd/") && (path == sleep::ASLEEP_PATH || sleep::SLEEP_PATHS.contains(&path) || sleep::WAKE_PATHS.contains(&path))
}

/// Why Glyd has not `path`, a route of another server's (`NOT_HERE`): None where it is none of them.
pub(crate) fn not_here(path: &str) -> Option<&'static str> {
    if speech::PATHS.contains(&path) {
        return None;
    }
    NOT_HERE.iter().find(|(p, _)| if p.ends_with('/') { path.starts_with(p) } else { path == *p }).map(|x| x.1)
}

/// Whether `path` asks for a prompt's tokens and runs nothing: the count, the ids and the rendered prompt (`tokenized`), and TGI's chat rendered with its tokens.
/// Whether a request is counted as in flight (`ops::Life`, `glyd_requests_in_flight`, `--max-in-flight`) and refused while the server drains: a request for an
/// API that goes to the engine. The deep probe is not one.
fn counted(method: &str, path: &str) -> bool {
    (method == "POST"
        && (matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/v1/embeddings"
                | COHERE_EMBED
                | "/pooling"
                | "/encode"
                | GENERATE
                | tokens::GENERATE
        ) || RANK_PATHS.contains(&path)
            || speech::PATHS.contains(&path)))
        || path.starts_with("/api/")
}

fn counts(path: &str) -> bool {
    matches!(path, "/v1/glyd/tokenize" | "/tokenize" | "/apply-template" | "/chat_tokenize")
}

/// vLLM's render routes (`generate::render`): a request answered with the token-in request it lowers to.
pub(crate) fn renders(path: &str) -> bool {
    generate::RENDERS.contains(&path)
}

/// The route a SageMaker `POST /invocations` stands for, by its body's keys as vLLM and SGLang read them: `messages` a chat, `prompt` a plain completion,
/// `input` an embedding's. Err: (status, why).
fn invocation_route(body: &[u8]) -> std::result::Result<&'static str, (u16, String)> {
    let v = std::str::from_utf8(body).ok().and_then(|t| json::parse(t).ok()).ok_or((400, "the body is not JSON".to_string()))?;
    if !matches!(v, Value::Object(_)) {
        return Err((400, "the body is not a JSON object".to_string()));
    }
    if v.get("messages").is_some() {
        Ok("/v1/chat/completions")
    } else if v.get("prompt").is_some() {
        Ok("/v1/completions")
    } else if v.get("input").is_some() {
        Ok("/v1/embeddings")
    } else {
        Err((
            400,
            "Cannot determine the request type: expected one of 'messages' (chat completions), 'prompt' (completions) or 'input' (embeddings)".to_string(),
        ))
    }
}

/// Whether `path` asks for the text of token ids (`detokenize`).
fn decodes(path: &str) -> bool {
    matches!(path, "/v1/glyd/detokenize" | "/detokenize")
}

/// Whether a request asks for a reply (a sequence of the scheduler's): what the operator's bounds of the queue and of concurrent requests hold (`over_bounds`),
/// what is counted as in flight and what an embedding model refuses, the one test each of them reads (`dispatch`); a managed platform's routes that run such
/// requests (`platform`: Vertex's prediction, KServe's inference) are among them, and each of their instances is held to the same bounds as it runs
/// (`platforms::run_one`). A count of a prompt's tokens, Ollama's list of models and the like do not.
fn generates(method: &str, path: &str, platform: Option<&platforms::Route>) -> bool {
    platform.is_some_and(platforms::Route::generates)
        || method == "POST"
            && (matches!(
                path,
                "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/messages" | "/api/chat" | "/api/generate" | GENERATE | tokens::GENERATE
            ) || speech::PATHS.contains(&path))
}

/// The bound a request for a reply is past (`ops::Admission`), where it is: (status, the refusal's reason, its words). `inflight`: the requests in flight, this one
/// among them. TGI's `--max-concurrent-requests` first (429 at once, TGI's `Model is overloaded`), then the queue's bounds as the scheduler's last round left
/// its figures (`ops::Admission::over_queue`, 503): SGLang's `--max-queued-requests` (the sequences waiting), vLLM's `--max-num-queued-tokens` or a first-token
/// target (the prompt tokens still to run), and the floor of the cache's free pages while requests wait. Here, before the prompt is made, a bound that is reached
/// refuses; the scheduler holds each exactly once the prompt is counted (`sched::Sched::submit`).
fn over_bounds(
    generating: bool,
    bounds: &crate::ops::Admission,
    inflight: usize,
    rt: &crate::runtime::context::Context,
) -> Option<(u16, &'static str, &'static str)> {
    if !generating {
        return None;
    }
    if bounds.max_concurrent.is_some_and(|n| inflight > n) {
        return Some((429, "concurrency", "Model is overloaded"));
    }
    let figure = |i: usize| rt.sched[i].load(Ordering::Relaxed);
    let pages = rt.figures.kv_pages.load(Ordering::Relaxed);
    let q = crate::ops::Queue {
        waiting: figure(6),
        prompt_tokens: figure(30),
        pages,
        free_pages: pages.saturating_sub(rt.figures.kv_pages_held.load(Ordering::Relaxed)),
    };
    bounds.over_queue(&q, 0, rt.prefill_rate()).map(|(reason, words)| (503, reason, words))
}

/// The limit of its API key a request for a reply is past (`ops::KeyRule::requests_per_minute`, `tokens_per_minute`; `--key-policy`), where it is: the
/// seconds until the key's minute ends, and the refusal's words. A request within its limits is counted (`ops::KeyLimits::enter`).
fn over_key_limit(
    generating: bool,
    bounds: &crate::ops::Admission,
    rt: &crate::runtime::context::Context,
    auth: Option<&str>,
    now: std::time::Instant,
) -> Option<(u64, String)> {
    let policy = bounds.keys.as_ref().filter(|_| generating)?;
    let key = caller_of(auth);
    let rule = policy.rule(key);
    let (secs, limit) = rt.key_limits.enter(rule, key, now).err()?;
    let (most, what) = match limit {
        "tokens_per_minute" => (rule.tokens_per_minute.unwrap_or(0), "tokens"),
        _ => (rule.requests_per_minute.unwrap_or(0), "requests"),
    };
    Some((secs, format!("Rate limit reached for this API key: {most} {what} per minute (the server's --key-policy). Please try again in {secs}s.")))
}

/// A refusal's body in the shape of the API `path` is: Anthropic's for the Messages API, Ollama's `{"error": ...}` for its own, OpenAI's for the rest.
fn refusal_body(path: &str, code: u16, why: &str) -> String {
    if path.starts_with("/v1/messages") {
        anthropic::anthropic_body(code, why)
    } else if path.starts_with("/api/") {
        format!("{{\"error\":{}}}", jstr(why))
    } else {
        error_body(why, code)
    }
}

/// The job sent to the engine's thread, and where it fails to go (the engine is not running) the connection given back, to say so.
fn send_job(tx: &Sender<Job>, job: Job) -> std::result::Result<(), Box<dyn Conn>> {
    tx.send(job).map_err(|e| match e.0 {
        Job::Http { s, .. } | Job::Messages { s, .. } | Job::Api { s, .. } => s,
        _ => unreachable!("only a request with a connection is sent here"),
    })
}

/// The 401 of a request with no key, or the wrong one, in the form its API's clients read: Anthropic's for the Messages API (its SDKs and Claude Code read
/// `invalid x-api-key`; the key is `x-api-key` or a bearer token), Ollama's for its routes, OpenAI's for the rest.
fn unauthorized_body(path: &str) -> String {
    if path.starts_with("/v1/messages") {
        anthropic::anthropic_body(401, "invalid x-api-key: the server's key is needed as `x-api-key: <key>` or `Authorization: Bearer <key>`")
    } else if path.starts_with("/api/") {
        "{\"error\":\"unauthorized: the server's key is needed as `Authorization: Bearer <key>`\"}".to_string()
    } else {
        error_body("Incorrect API key provided: the server's key is needed as `Authorization: Bearer <key>`.", 401)
    }
}

/// What refuses a request whatever its body says, checked by the front end before the body is read, so that a request that is refused holds none of the
/// bodies' budget: its Host and Origin (as `dispatch` checks them first), and the key where its route needs one. (status, header lines, body) of the answer;
/// None: the body is read and the request answered as before.
pub(crate) fn before_the_body(h: &Head, ctx: &Ctx) -> Option<(u16, String, String)> {
    let tls = ctx.tls.is_some();
    if let Some((code, why)) = refusal(&h.host, &h.origin, ctx.local_only, tls) {
        return Some((code, String::new(), forbidden_body(&why, code)));
    }
    let path = h.path.split('?').next().unwrap_or("");
    let auth = h.auth.clone().or_else(|| h.x_api_key.as_ref().map(|k| format!("Bearer {k}")));
    if h.method != "OPTIONS" && held_key(path, ctx).is_some_and(|k| !key_matches(k, auth.as_deref())) {
        let cors = cors_headers(ctx.local_only, ctx.port, &h.origin, tls);
        return Some((401, format!("{cors}WWW-Authenticate: Bearer\r\n"), unauthorized_body(path)));
    }
    if h.method == "OPTIONS" {
        return None;
    }
    let (code, how, why) = share::gate(&h.method, &h.path, h.range.as_deref(), auth.as_deref()).err()?;
    Some((code, format!("{}{how}", cors_headers(ctx.local_only, ctx.port, &h.origin, tls)), error_body(&why, code)))
}

/// A request that was read, answered: the checks come in the order of the Python server's layers (the Host and the Origin where the server is on this computer's own address, everything is
/// refused for them, a preflight too; the key for the API), then the request is answered here (the page, the health checks, the model list) or sent to the engine's thread with its connection.
pub(crate) fn dispatch(mut s: Box<dyn Conn>, mut req: Req, ctx: &Ctx, id: u64) {
    trim::touch();
    let (name, window, key, (local_only, port), tx, loading, life) =
        (ctx.name.as_str(), ctx.window, &*ctx.key, (ctx.local_only, ctx.port), &ctx.tx, &*ctx.loading, &ctx.life);
    let tls = ctx.tls.is_some();
    if let Some((code, why)) = refusal(&req.host, &req.origin, local_only, tls) {
        ctx.rt.figures.refused(code);
        return respond(&mut *s, code, "application/json", forbidden_body(&why, code).as_bytes());
    }
    if let Some((method, headers)) = &req.preflight {
        return preflight(&mut *s, local_only, port, &req.origin, tls, method, headers.as_deref());
    }
    req.cors = cors_headers(local_only, port, &req.origin, tls);
    let mut path = req.path.split('?').next().unwrap_or("").to_string();
    let cors = req.cors.clone();
    // (a managed platform's route, where the operator or the platform's environment turned it on: `platforms`; guarded by the key as the API is)
    let platform = ctx.rt.platforms.get().and_then(|p| p.route(&req.method, &path));
    // the API wants the key where there is one (the page and the health check do not; nor does an OPTIONS)
    let held = if platform.is_some() { key.as_ref() } else { held_key(&path, ctx) };
    if req.method != "OPTIONS" && held.is_some_and(|k| !key_matches(k, req.auth.as_deref())) {
        ctx.rt.figures.refused(401);
        return respond_with(&mut *s, 401, "application/json", &format!("{cors}WWW-Authenticate: Bearer\r\n"), unauthorized_body(&path).as_bytes());
    }
    // (the model's files for a machine that loads it: under a key of their own, on a thread of the request's own)
    if share::is_path(&path) {
        if req.method != "GET" {
            return respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes());
        }
        return match share::gate(&req.method, &req.path, req.range.as_deref(), req.auth.as_deref()) {
            Ok(pass) => spawn_handler(s, media_client(&req), move |s| share::answer(s, &req, port, pass)),
            Err((code, how, why)) => {
                ctx.rt.figures.refused(code);
                respond_with(&mut *s, code, "application/json", &format!("{cors}{how}"), error_body(&why, code).as_bytes())
            }
        };
    }
    // (past the check, a key the server has was matched: the one key a share per key may be keyed by)
    req.key_verified = held.is_some() && guarded(&path) && req.method != "OPTIONS";
    // (a JSON body's parsed form bounded and counted before any route parses it, held until this request is answered: #1156)
    req.parsed = match json_hold(&req) {
        Ok(h) => h,
        Err((code, reason, why)) => {
            ctx.rt.figures.refused_for(code, reason);
            let extra = if code == 503 { format!("{cors}Retry-After: 1\r\n") } else { cors.clone() };
            return respond_with(&mut *s, code, "application/json", &extra, error_body(&why, code).as_bytes());
        }
    };
    // SageMaker's one route: answered as the route its body stands for (a chat or a plain completion), from here on that route's request
    if req.method == "POST" && path == "/invocations" {
        // (the body as it inflates, where it came compressed: `body_of`)
        match body_of(&req).and_then(|b| invocation_route(&b)) {
            Ok(p) => {
                path = p.to_string();
                req.path = p.to_string();
            }
            Err((code, why)) => return respond_with(&mut *s, code, "application/json", &cors, error_body(&why, code).as_bytes()),
        }
    }
    // a variant served (`glyd serve NAME`, src/variant.rs): its system prompt, its messages and its sampling defaults go into each request that does not set them
    if let (Some(v), "POST") = (crate::variant::served(), req.method.as_str()) {
        // (a compressed body inflated first, so that the variant's settings go into it: what does not inflate is the handler's to refuse)
        if let Ok(Bytes::Owned(b)) = body_of(&req) {
            req.body.replace(b);
            req.coding = String::new();
        }
        let with = v.apply(&path, &req.body.get());
        req.body.replace(with);
    }
    // (whether it asks for a reply: the one test the bounds of the queue and of what is in flight, the count of requests for the engine and an embedding
    // model's refusal all read, a managed platform's routes among them: `generates`)
    let generating = generates(&req.method, &path, platform.as_ref());
    // a request for an API that goes to the engine is counted as in flight until its answer ends, and is not taken while the server drains (a 503 that says so: the load balancer's next try goes elsewhere)
    // (the deep probe, `/health_generate`, is no user's request: it is left out of the count, so that an autoscaler's in-flight signal reads 0 on an idle
    // server that is probed, and it is never refused for the count's bound, which would fail a liveness check under load; while draining it answers 503)
    if req.method == "GET" && path == "/health_generate" && life.draining() {
        ctx.rt.figures.refused_for(503, "draining");
        let body = error_body("the server is shutting down: it takes no new requests", 503);
        return respond_with(&mut *s, 503, "application/json", &format!("{cors}Retry-After: 1\r\n"), body.as_bytes());
    }
    if counted(&req.method, &path) || generating {
        ctx.rt.figures.request(&path);
        let bounds = ctx.rt.admission();
        // (requests being answered are bounded as the connections are: each holds a thread of its own while the engine makes its reply; `--max-in-flight`)
        if life.inflight() >= bounds.max_in_flight {
            ctx.rt.figures.refused_for(503, "in_flight");
            let body = error_body("the server is answering as many requests as it takes: try again", 503);
            return respond_with(&mut *s, 503, "application/json", &format!("{cors}Retry-After: 1\r\n"), body.as_bytes());
        }
        // (a user, for the self-benchmark, is a request that generates: a client asking for the model list or a count of tokens is none, #1287)
        if generating {
            req.present = Some(crate::ops::Present::enter(&ctx.rt.users));
        }
        match life.enter() {
            Some(g) => req.inflight = Some(g),
            None => {
                ctx.rt.figures.refused_for(503, "draining");
                let body = error_body("the server is shutting down: it takes no new requests", 503);
                return respond_with(&mut *s, 503, "application/json", &format!("{cors}Retry-After: 1\r\n"), body.as_bytes());
            }
        }
        // (a request for a reply past the operator's bounds: refused before any work, in the words and status the reference servers' clients read)
        if let Some((code, reason, why)) = over_bounds(generating, bounds, life.inflight(), &ctx.rt) {
            ctx.rt.figures.refused_for(code, reason);
            return respond_with(&mut *s, code, "application/json", &format!("{cors}Retry-After: 1\r\n"), refusal_body(&path, code, why).as_bytes());
        }
        // (#257: a key past its requests or its tokens of this minute, where the operator bounds them: 429 with the seconds until its minute ends)
        if let Some((secs, why)) = over_key_limit(generating, bounds, &ctx.rt, req.auth.as_deref(), std::time::Instant::now()) {
            ctx.rt.figures.refused_for(429, "key_rate");
            return respond_with(&mut *s, 429, "application/json", &format!("{cors}Retry-After: {secs}\r\n"), refusal_body(&path, 429, &why).as_bytes());
        }
    }
    // (#262: what the model answers is let in with the weights served, and not while they are replaced or the server is paused; the version is the answer's)
    if weights::needs_the_model(&req.method, &path, generating) {
        match ctx.rt.weights.admit() {
            None => {}
            Some(Ok((held, version))) => {
                req.admitted = Some(held);
                req.cors.push_str(&format!("{}: {version}\r\n", weights::HEADER));
            }
            Some(Err(why)) => {
                ctx.rt.figures.refused_for(503, "weights");
                return respond_with(&mut *s, 503, "application/json", &format!("{cors}Retry-After: 1\r\n"), refusal_body(&path, 503, &why).as_bytes());
            }
        }
    }
    // (an embedding model writes no text: a request for a reply is refused in words, in its API's own form, before anything runs)
    if ctx.rt.embedding.get().is_some() && generating {
        let why = embeddings::not_text(name, ctx.rt.embedding.get().is_some_and(|e| e.rank.is_some()));
        ctx.rt.figures.refused(400);
        let body = if path.starts_with("/v1/messages") {
            anthropic::anthropic_body(400, &why)
        } else if path.starts_with("/api/") {
            format!("{{\"error\":{}}}", jstr(&why))
        } else {
            error_body(&why, 400)
        };
        return respond_with(&mut *s, 400, "application/json", &cors, body.as_bytes());
    }
    if let Some(route) = platform {
        return platform_route(s, req, ctx, route, id);
    }
    match (req.method.as_str(), path.as_str()) {
        ("GET" | "HEAD", "/") | ("GET" | "HEAD", "/index.html") => {
            // (a page given with the server, read for each request: its own headers, since it loads its files from /web/)
            let (page, headers) = match PAGE_DIR.get() {
                Some(d) => (std::fs::read(d.join("chat.html")).unwrap_or_else(|e| format!("<p>{}: {e}</p>", d.join("chat.html").display()).into_bytes()), ""),
                None => (page_for(&req.host, over_ssh()).into_bytes(), PAGE_HEADERS),
            };
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{headers}{cors}Connection: close\r\n\r\n", page.len());
            if s.write_all(head.as_bytes()).is_ok() && req.method == "GET" {
                s.write_all(&page).ok();
            }
        }
        ("GET", p) if font(p).is_some() => respond_with(&mut *s, 200, "font/woff2", &cors, font(p).unwrap_or_default()),
        ("GET", p) if p.starts_with("/web/") && PAGE_DIR.get().is_some() => {
            // (a file of the page's: a plain name, no path)
            let f = &p[5..];
            let file = PAGE_DIR
                .get()
                .map(|d| d.join("web").join(f))
                .filter(|_| !f.is_empty() && f.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c)) && !f.starts_with('.'));
            match file.and_then(|f| std::fs::read(f).ok()) {
                Some(b) => {
                    let kind = match f.rsplit('.').next() {
                        Some("js") => "text/javascript; charset=utf-8",
                        Some("css") => "text/css; charset=utf-8",
                        Some("svg") => "image/svg+xml",
                        Some("woff2") => "font/woff2",
                        _ => "application/octet-stream",
                    };
                    respond_with(&mut *s, 200, kind, &cors, &b);
                }
                None => respond_with(&mut *s, 404, "application/json", &cors, error_body("not found", 404).as_bytes()),
            }
        }
        // (the chat pages' live numbers, on every server: the built-in page's Stats and Ibis's Monitor read them; src/monitor.rs)
        ("GET", "/v1/glyd/status") => {
            let body = crate::monitor::json(name, window, loading.load(Ordering::Relaxed), &ctx.rt);
            respond_with(&mut *s, 200, "application/json", &cors, body.as_bytes())
        }
        ("GET", p) if INFO_PATHS.contains(&p) => match ctx.rt.info.get() {
            Some(i) => respond_with(&mut *s, 200, "application/json", &cors, info_json(i, &ctx.rt).as_bytes()),
            None => respond_with(&mut *s, 404, "application/json", &cors, error_body("this server has no description (glyd serve gives one)", 404).as_bytes()),
        },
        // (a conversation's KV blocks saved to a file and restored from one, #594: they write and read files, so they are the account's own, as the cancel of
        // every request is: this computer's own address and the account's secret in X-Glyd-Auth)
        ("POST", p @ ("/v1/glyd/kv/save" | "/v1/glyd/kv/restore")) => {
            if let Err(why) = crate::service::manage_check_of(
                "a request that saves or restores KV files",
                req.peer,
                ctx.port,
                "POST",
                p,
                &req.body.get(),
                req.control.as_deref(),
            ) {
                ctx.rt.figures.refused_for(403, "secret");
                return respond_with(&mut *s, 403, "application/json", &cors, error_body(&why, 403).as_bytes());
            }
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        ("POST", p @ "/v1/glyd/capacity/benchmark") => {
            if let Err(why) = crate::service::manage_check_of("a self-benchmark", req.peer, ctx.port, "POST", p, &req.body.get(), req.control.as_deref()) {
                ctx.rt.figures.refused_for(403, "secret");
                return respond_with(&mut *s, 403, "application/json", &cors, error_body(&why, 403).as_bytes());
            }
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        (_, "/v1/glyd/capacity/benchmark") => respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes()),
        // (LoRA adapters loaded and unloaded while the server runs, #179: they read files and change what requests run with, so they are the account's own,
        // as the KV files' routes are: this computer's own address and the account's secret in X-Glyd-Auth)
        ("POST", p @ ("/v1/load_lora_adapter" | "/v1/unload_lora_adapter" | "/load_lora_adapter" | "/unload_lora_adapter")) => {
            if let Err(why) = crate::service::manage_check_of(
                "a request that loads or unloads an adapter",
                req.peer,
                ctx.port,
                "POST",
                p,
                &req.body.get(),
                req.control.as_deref(),
            ) {
                ctx.rt.figures.refused_for(403, "secret");
                return respond_with(&mut *s, 403, "application/json", &cors, error_body(&why, 403).as_bytes());
            }
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        (_, "/v1/load_lora_adapter" | "/v1/unload_lora_adapter" | "/load_lora_adapter" | "/unload_lora_adapter") => {
            respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes())
        }
        // (its GPU memory given back, and taken again, #451: they change what the server holds, so they are the account's own, as an adapter's load is)
        ("POST", p) if sleep::SLEEP_PATHS.contains(&p) || sleep::WAKE_PATHS.contains(&p) => {
            if let Err(why) = crate::service::manage_check_of(
                "a request that puts the server to sleep or wakes it",
                req.peer,
                ctx.port,
                "POST",
                // (the query with the path: vLLM's names say the level and the mode there, and what is not signed could be changed)
                &req.path,
                &req.body.get(),
                req.control.as_deref(),
            ) {
                ctx.rt.figures.refused_for(403, "secret");
                return respond_with(&mut *s, 403, "application/json", &cors, error_body(&why, 403).as_bytes());
            }
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        // (its weights replaced, and its pause, #262: the account's own, as a sleep is; off unless the operator named the folder they come from)
        (_, p) if weights::OWN.contains(&p) && !ctx.rt.weights.on() => {
            respond_with(&mut *s, 404, "application/json", &cors, error_body(weights::OFF, 404).as_bytes())
        }
        ("POST", p) if weights::OWN.contains(&p) || weights::OTHERS.contains(&p) && ctx.rt.weights.on() => {
            if let Err(why) = crate::service::manage_check_of(
                "a request that pauses the server or replaces its weights",
                req.peer,
                ctx.port,
                "POST",
                // (the query with the path: vLLM's pause says its mode there)
                &req.path,
                &req.body.get(),
                req.control.as_deref(),
            ) {
                ctx.rt.figures.refused_for(403, "secret");
                return respond_with(&mut *s, 403, "application/json", &cors, error_body(&why, 403).as_bytes());
            }
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        ("GET", weights::PAUSED_PATH) => {
            respond_with(&mut *s, 200, "application/json", &cors, format!("{{\"is_paused\":{}}}", ctx.rt.weights.paused()).as_bytes())
        }
        (_, p) if p == weights::PAUSED_PATH || weights::OWN.contains(&p) || weights::OTHERS.contains(&p) && ctx.rt.weights.on() => {
            respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes())
        }
        ("GET", sleep::ASLEEP_PATH) => {
            respond_with(&mut *s, 200, "application/json", &cors, format!("{{\"is_sleeping\":{}}}", ctx.rt.rest.now().level > 0).as_bytes())
        }
        (_, p) if p == sleep::ASLEEP_PATH || sleep::SLEEP_PATHS.contains(&p) || sleep::WAKE_PATHS.contains(&p) => {
            respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes())
        }
        (_, "/v1/glyd/kv/save" | "/v1/glyd/kv/restore") => {
            respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes())
        }
        (m @ ("GET" | "POST"), p) if p.starts_with("/v1/glyd/requests/") => {
            let rest = &p["/v1/glyd/requests/".len()..];
            let answer = match (m, rest.strip_suffix("/cancel")) {
                // (every request that runs, whichever API it came by: `POST /v1/glyd/requests/cancel`, held as `/abort_request` with no `rid` is: this computer's
                // own address and the account's secret in X-Glyd-Auth, `service::manage_check`)
                ("POST", None) if rest == "cancel" => {
                    if let Err(why) =
                        crate::service::manage_check(req.peer, ctx.port, "POST", "/v1/glyd/requests/cancel", &req.body.get(), req.control.as_deref())
                    {
                        ctx.rt.figures.refused_for(403, "secret");
                        return respond_with(&mut *s, 403, "application/json", &cors, error_body(&why, 403).as_bytes());
                    }
                    Some(format!("{{\"cancelled\":[{}]}}", track_cancel_all(&ctx.rt, "asked").join(",")))
                }
                // (a request of the caller's own key alone: another key's is not there, as an id no request has)
                ("POST", Some(id)) => track_cancel(&ctx.rt, id, &key_scope(req.auth.as_deref()), "asked"),
                ("GET", None) => track_status(&ctx.rt, rest, &key_scope(req.auth.as_deref())),
                _ => return respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes()),
            };
            match answer {
                Some(b) => respond_with(&mut *s, 200, "application/json", &cors, b.as_bytes()),
                None => respond_with(
                    &mut *s,
                    404,
                    "application/json",
                    &cors,
                    error_body("no request has this id (the last 64 that ended are kept)", 404).as_bytes(),
                ),
            }
        }
        ("GET", "/health" | "/v1/health") if loading.load(Ordering::Relaxed) => {
            respond_with(&mut *s, 503, "application/json", &cors, b"{\"status\":\"loading\"}")
        }
        // (a challenge on /health itself (never /v1/health, a path the service passes on) from this computer's own address, for this server's own port and
        // not through the service, is answered with the server's proof of the account's secret: `glyd kv` asks before it sends a key or a conversation)
        ("GET", "/health") => {
            match crate::service::serve_proof(ctx.port, req.path.split_once('?').map_or("", |(_, q)| q), req.peer, req.local, req.via_service) {
                Some(p) => respond_with(&mut *s, 200, "application/json", &cors, serde_json::json!({"status": "ok", "proof": p}).to_string().as_bytes()),
                None => respond_with(&mut *s, 200, "application/json", &cors, b"{\"status\":\"ok\"}"),
            }
        }
        ("GET", "/v1/health") => respond_with(&mut *s, 200, "application/json", &cors, b"{\"status\":\"ok\"}"),
        // (SageMaker's health check, answered as /health is: vLLM's takes GET and POST)
        ("GET" | "POST", "/ping") if loading.load(Ordering::Relaxed) => respond_with(&mut *s, 503, "application/json", &cors, b"{\"status\":\"loading\"}"),
        ("GET" | "POST", "/ping") => respond_with(&mut *s, 200, "application/json", &cors, b"{\"status\":\"ok\"}"),
        // (vLLM's count of the requests being answered: what glyd_requests_in_flight says)
        ("GET", "/load") => respond_with(&mut *s, 200, "application/json", &cors, format!("{{\"server_load\":{}}}", life.inflight()).as_bytes()),
        // (SGLang's check that runs a token, and vLLM's description of the tokenizer: the model's thread's to answer)
        ("GET", "/health_generate") if loading.load(Ordering::Relaxed) => respond_with(&mut *s, 503, "application/json", &cors, b"{\"status\":\"loading\"}"),
        ("GET", "/health_generate" | "/tokenizer_info") => {
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        ("POST", "/abort_request") => abort_request(&mut *s, &req, ctx),
        // (SGLang's: the model's tool-call reader, or its split of the thinking, run on a text the client gives)
        ("POST", "/parse_function_call" | "/separate_reasoning") => {
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        (_, p) if p == "/ping" || (OTHER_GUARDED.contains(&p) && !counts(p)) => {
            respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes())
        }
        // (ready: the model is loaded and the server is not draining; `/health` says only that the process is up)
        ("GET" | "HEAD", "/ready") if loading.load(Ordering::Relaxed) => respond_with(&mut *s, 503, "application/json", &cors, b"{\"status\":\"loading\"}"),
        ("GET" | "HEAD", "/ready") if life.leaving() => respond_with(&mut *s, 503, "application/json", &cors, b"{\"status\":\"draining\"}"),
        // (the step watchdog fired: the server is ending, for its supervisor to start it again)
        ("GET" | "HEAD", "/ready") if ctx.rt.watch.fired() => respond_with(&mut *s, 503, "application/json", &cors, b"{\"status\":\"stuck\"}"),
        // (it takes no request for a reply: paused, or its weights not whole)
        ("GET" | "HEAD", "/ready") if ctx.rt.weights.unready().is_some() => {
            let b = format!("{{\"status\":{}}}", jstr(ctx.rt.weights.unready().unwrap_or("paused")));
            respond_with(&mut *s, 503, "application/json", &cors, b.as_bytes())
        }
        ("GET", p) if ctx.rt.afar.get().is_some() && afar::is_record(p) => {
            if let Some(front) = ctx.rt.afar.get() {
                afar::cluster(front, &mut *s, &cors, req.auth.as_deref(), p)
            }
        }
        ("GET" | "HEAD", "/ready") if ctx.rt.afar.get().is_some() => {
            if let Some(front) = ctx.rt.afar.get() {
                afar::ready(front, &mut *s, &cors)
            }
        }
        ("GET" | "HEAD", "/ready") if ctx.rt.engineless() => {
            respond_with(&mut *s, 503, "application/json", &retry_headers(&cors, 503, ""), b"{\"status\":\"no_engine\",\"message\":\"no engine is reached\"}")
        }
        ("GET" | "HEAD", "/ready") => respond_with(&mut *s, 200, "application/json", &cors, b"{\"status\":\"ready\"}"),
        // (KServe's v2 protocol, as TGI's kserve build has it: the server live, and ready (a false is 400, as the protocol has it; the body empty), and its metadata)
        ("GET", "/v2/health/live") => respond_with(&mut *s, 200, "text/plain; charset=utf-8", &cors, b""),
        ("GET", "/v2/health/ready")
            if loading.load(Ordering::Relaxed) || life.leaving() || ctx.rt.watch.fired() || ctx.rt.engineless() || ctx.rt.weights.unready().is_some() =>
        {
            respond_with(&mut *s, 400, "text/plain; charset=utf-8", &cors, b"")
        }
        ("GET", "/v2/health/ready") => respond_with(&mut *s, 200, "text/plain; charset=utf-8", &cors, b""),
        ("GET", "/v2") => respond_with(&mut *s, 200, "application/json", &cors, kserve_metadata().as_bytes()),
        ("GET", "/metrics") => {
            let ready = !loading.load(Ordering::Relaxed) && !ctx.rt.engineless();
            let text = crate::ops::render_of(&ctx.rt, &crate::ops::State { model: name, ready, life, engine: true });
            respond_with(&mut *s, 200, crate::ops::CONTENT_TYPE, &cors, text.as_bytes())
        }
        ("GET", "/stats") => respond_with(&mut *s, 200, "application/json", &cors, crate::sched::stats_json_of(&ctx.rt).as_bytes()),
        // (the build's version, with no key, as /health is: what a script asks before it knows the key; vLLM's route)
        ("GET" | "HEAD", "/version") => respond_with(&mut *s, 200, "application/json", &cors, version_json().as_bytes()),
        // (`glyd render`'s two: off unless the operator turned them on, and what an engine that is loading or draining is, is said before a front pairs with it)
        (m, p) if tokens::is_path(p) => {
            let (want, on) = (if p == tokens::HELLO { "GET" } else { "POST" }, ctx.rt.engine_api.load(Ordering::Relaxed));
            let not_now = p == tokens::HELLO && (loading.load(Ordering::Relaxed) || life.leaving() || ctx.rt.watch.fired());
            let refusal = match () {
                _ if !on => Some((404, tokens::OFF)),
                _ if m != want => Some((405, "method not allowed")),
                _ if not_now => Some((503, "the engine takes no requests now: it is loading or shutting down")),
                _ => None,
            };
            if let Some((code, why)) = refusal {
                return respond_with(&mut *s, code, "application/json", &retry_headers(&cors, code, why), error_body(why, code).as_bytes());
            }
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        // (a development build's GLYD_PROF=1: the executor's GPU time by operation and its steps' host time (src/dynamic/prof.rs); ?reset=1 starts the figures again)
        ("GET", "/v1/glyd/prof") if crate::dynamic::prof::on() => {
            let reset = req.path.split_once('?').is_some_and(|(_, q)| q.split('&').any(|kv| kv == "reset=1"));
            respond_with(&mut *s, 200, "application/json", &cors, crate::dynamic::prof::snapshot(reset).to_string().as_bytes())
        }
        // the cache's blocks stored and removed by name (src/kv_events.rs), after batch `after`, waiting up to `wait` seconds (at most 10) for one: off unless the
        // server's operator turns them on, since they carry every caller's prompt tokens
        ("GET", "/v1/glyd/kv/events") => match &ctx.rt.kv_events {
            Some(log) => {
                let q = req.path.split_once('?').map_or("", |x| x.1);
                let num = |k: &str| q.split('&').find_map(|kv| kv.strip_prefix(k).and_then(|v| v.strip_prefix('=')).and_then(|v| v.parse::<u64>().ok()));
                let body = log.json(num("after").unwrap_or(0), std::time::Duration::from_secs(num("wait").unwrap_or(0).min(10)));
                respond_with(&mut *s, 200, "application/json", &cors, body.as_bytes())
            }
            None => {
                let msg =
                    "the cache's events are off: the server's operator turns them on with GLYD_ENGINE_KV_EVENTS=1 (they carry every caller's prompt tokens)";
                respond_with(&mut *s, 404, "application/json", &cors, error_body(msg, 404).as_bytes())
            }
        },
        ("GET", "/v1/models") => {
            // (the model, then its LoRA adapters, each with the model as its `parent`: vLLM's list)
            let cards = adapter_cards(&ctx.rt, name);
            let set = ctx.rt.adapters.get();
            let aliases = ctx.rt.served_aliases.get().map_or(&[][..], Vec::as_slice);
            let last = set.as_ref().and_then(|a| a.list.iter().rfind(|x| x.name != name)).map(|a| a.name.as_str());
            let body = model_list(name, window, aliases, cards, last);
            respond_with(&mut *s, 200, "application/json", &cors, body.as_bytes());
        }
        ("POST", p)
            if matches!(p, "/v1/chat/completions" | "/v1/completions" | "/v1/embeddings" | COHERE_EMBED | GENERATE | "/pooling" | "/encode")
                || counts(p)
                || renders(p)
                || decodes(p)
                || RANK_PATHS.contains(&p)
                || speech::PATHS.contains(&p) =>
        {
            let chat = p == "/v1/chat/completions";
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        ("GET", p) if p.starts_with("/v1/models/") => {
            // (one model, as the OpenAI SDKs' `models.retrieve` asks: the model's name may hold slashes)
            let asked = p["/v1/models/".len()..].replace("%2F", "/").replace("%2f", "/").replace("%3A", ":").replace("%3a", ":");
            let card =
                adapter_cards(&ctx.rt, name).into_iter().find(|c| json::parse(c).is_ok_and(|v| v.get("id").and_then(Value::as_str) == Some(asked.as_str())));
            if asked == name {
                respond_with(&mut *s, 200, "application/json", &cors, model_json(name, window).as_bytes());
            } else if ctx.rt.served_aliases.get().is_some_and(|a| a.contains(&asked)) {
                respond_with(&mut *s, 200, "application/json", &cors, alias_json(&asked, name, window).as_bytes());
            } else if let Some(card) = card {
                respond_with(&mut *s, 200, "application/json", &cors, card.as_bytes());
            } else {
                respond_with(&mut *s, 404, "application/json", &cors, error_body(&format!("The model `{asked}` does not exist"), 404).as_bytes());
            }
        }
        // (a variant made over the model served: a request that writes the model store, answered here, where the server's port is known)
        ("POST", p @ ("/api/create" | "/api/copy")) => ollama::store(&mut *s, &req, ctx.port, name, p),
        // (Ollama's API: the key guards it as it guards /v1; its errors are its own, `{"error": "..."}`)
        (_, p) if p.starts_with("/api/") => {
            if let Err(mut s) = send_job(tx, Job::Api { s, req, kind: Endpoint::Ollama, id }) {
                respond_with(&mut *s, 503, "application/json", &cors, b"{\"error\":\"the engine is not running\"}");
            }
        }
        ("POST", "/v1/responses") => {
            if let Err(mut s) = send_job(tx, Job::Api { s, req, kind: Endpoint::Responses, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        // (a stored response by its id: read, its input items, deleted, a cancel; the store is the model's, answered here)
        (m, p) if p.starts_with("/v1/responses/") && not_here(p).is_none() && !renders(p) => {
            responses::by_id(&mut *s, &req, &ctx.rt, m, &p["/v1/responses/".len()..])
        }
        ("POST", p @ ("/v1/messages" | "/v1/messages/count_tokens")) => {
            let count = p.ends_with("count_tokens");
            if let Err(mut s) = send_job(tx, Job::Messages { s, req, count, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        (_, "/v1/messages" | "/v1/messages/count_tokens") => {
            respond_with(&mut *s, 405, "application/json", &cors, anthropic::anthropic_body(405, "method not allowed").as_bytes())
        }
        (_, "/v1/chat/completions")
        | (_, "/v1/completions")
        | (_, "/v1/models")
        | (_, "/v1/responses")
        | (_, "/v1/embeddings")
        | (_, COHERE_EMBED)
        | (_, "/pooling")
        | (_, "/encode") => respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes()),
        (_, p) if RANK_PATHS.contains(&p) || speech::PATHS.contains(&p) => {
            respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes())
        }
        (_, p) if INFO_PATHS.contains(&p) => respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes()),
        // (the server's properties as llama.cpp's clients ask for them: the template is the model's thread's to read)
        ("GET", "/props") => {
            if let Err(mut s) = send_job(tx, Job::Http { s, req, chat: false, id }) {
                respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
            }
        }
        (_, "/props") => respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes()),
        (_, p) if counts(p) || decodes(p) || renders(p) || p == GENERATE => {
            respond_with(&mut *s, 405, "application/json", &cors, error_body("method not allowed", 405).as_bytes())
        }
        // (another server's route that Glyd has not: what to use instead, not a 404)
        (_, p) if not_here(p).is_some() => respond_with(&mut *s, 501, "application/json", &cors, error_body(not_here(p).unwrap_or(""), 501).as_bytes()),
        _ => respond_with(&mut *s, 404, "application/json", &cors, error_body(&format!("Invalid URL ({} {path})", req.method), 404).as_bytes()),
    }
}

/// What a request's thread needs besides its connection: the tokenizer and the chat template, the model's name and sampling defaults, the window.
pub struct Shared {
    pub tok: Tok,
    pub chat: Option<Chat>,
    pub name: String,
    pub defaults: Params,
    pub window: usize,
    /// The tokens the model has a logit for (the width of a row of logits).
    pub vocab: usize,
    /// What the operator set for the chat template of every request (none: the template's own defaults hold).
    pub operator: Operator,
    /// The fields the engine does not do besides NOT_DONE's (none: every engine is a scheduler's step, which does them): refused, in words, where a request sets one.
    pub refused: &'static [(&'static str, &'static str)],
    /// The model's runtime context (src/runtime/context.rs): its figures, its engine's first failure, what /v1/glyd/info says of it. The process's own where one model is served.
    pub rt: Arc<crate::runtime::context::Context>,
}

/// The chat page's directory where the server was given one (`chat.html`, and its files in `web/`), in place of the page built in.
pub static PAGE_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// What `GET /v1/glyd/info` says that does not change while the server runs, set by `serve` once the model is loaded: the fields `serve` knows (the model, its levels, the precision, the GPU: cli.rs
/// `about`), the GPU to ask for its memory now, what the model holds there, the sequences it runs at once, its context, the fields its engine does not do, and when the load began.
pub struct Info {
    pub about: Vec<(&'static str, Value)>,
    pub gpu: Option<i32>,
    pub held: Option<crate::dev::Held>,
    pub concurrency: usize,
    pub window: usize,
    pub refused: &'static [(&'static str, &'static str)],
    pub started: f64,
}

/// The version of what /v1/glyd/info, /v1/glyd/requests/ID, /v1/glyd/tokenize and /v1/glyd/detokenize say (docs/serve-api.md).
pub const API: &str = "glyd-serve/1";

/// The version of /v1/glyd/info's answer within `API` (`info_version`): one more for each field the answer gains, which breaks no client of the fields before.
/// It is counted, not raised by hand: 21, the last version raised so, and one for each field `INFO_FIELDS` (src/server/info_fields.rs) says was added since.
/// Each field and the version it came in are said there, once, and docs/serve-api.md's table of the fields is made from it.
pub const INFO_VERSION: usize = info_fields::version();

/// The forms a reply can be held to (`constraint_spec`): `response_format`'s two, vLLM's `structured_outputs` and `guided_*`, and llama.cpp's GBNF `grammar`.
const REPLY_FORMS: [&str; 6] = ["json_object", "json_schema", "regex", "choice", "grammar", "gbnf"];

/// How the model is served, for `/v1/glyd/info` (and `/props` and `/api/show`, which say the same in their shapes): made once and kept (the model's runtime context).
pub(crate) fn properties(sh: &Shared) -> &[(&'static str, Value)] {
    sh.rt.properties.get_or_init(|| properties_of(sh))
}

/// A number of the sampler as JSON, written as it is typed (`0.7`, not the double nearest it).
fn float(x: f32) -> Value {
    Value::Number(x.to_string())
}

/// Whether the template writes a system message: a conversation that begins with one renders, and its text is in the prompt.
fn takes_system(c: &Chat) -> bool {
    const MARK: &str = "glyd-system-role-probe";
    let messages = [crate::chat::Message::new("system", MARK), crate::chat::Message::new("user", "hi")];
    c.render(&messages, true, None).is_ok_and(|t| t.contains(MARK))
}

/// What the template does with a request's `enable_thinking`. None: nothing, it has no such switch. Else what a request that does not give it gets: `on`, `off`, or
/// `model`, where the template writes neither and the model decides. Found by rendering a conversation all three ways.
fn thinking_switch(c: &Chat) -> Option<&'static str> {
    let with = |t: Option<bool>| c.render(&[crate::chat::Message::new("user", "hi")], true, t).ok();
    let (on, off, unasked) = (with(Some(true))?, with(Some(false))?, with(None)?);
    (on != off).then_some(match unasked {
        u if u == on => "on",
        u if u == off => "off",
        _ => "model",
    })
}

/// The reader of the model's tool calls by the markup its template writes (docs/serve-api.md, "Tool calls and thinking by family"): its row's name, None where the template has no tools
/// or its calls are refused (no row of the table fits, and none could be derived from it).
fn call_reader(c: &Chat) -> Option<&str> {
    (c.mentions("tools") && c.tools_refused().is_none()).then(|| c.row().name.as_str())
}

/// The choice of a request's tools as the server makes it (where it runs alone, a call required of one tool is a call of that tool: else the model may name one it was not
/// given), and the opening of the call it forces in the row's markup, None where it forces none: what the prompt ends with (`chat_text_of`) and what a forced call's grammar
/// goes on from (`constraint_of`). Where the server runs alone, a call required of several tools opens with its block alone, not a function's mark (cut after `<function=`, a
/// model named a tool it was not given, as `weather` for `get_weather`).
fn forced_of(row: &Row, t: &Tools, standalone: bool) -> (ToolChoice, Option<String>) {
    let only = (standalone && t.choice == ToolChoice::Required && t.list.len() == 1)
        .then(|| t.list[0].get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
        .flatten();
    let choice = only.map_or(t.choice.clone(), |n| ToolChoice::Named(n.to_string()));
    let opening = row.forced(&choice).map(|p| match &row.call {
        tools::Shape::Tagged(tg) if standalone && choice == ToolChoice::Required => p.trim_end_matches(tg.func.as_str()).to_string(),
        _ => p,
    });
    (choice, opening)
}

/// `properties`' fields: `chat_template` (its text, whose it is, the special tokens it names, and whether it takes tools, thinking and a system message; null where
/// the model has none), `capabilities` (the list `/api/show` gives), `modalities`, `defaults` (the sampling and the length of a request that sets none, and the
/// thinking), `tool_calls` (the reader of the model's calls, and whether a forced call is held by a grammar or opened by the prompt alone) and `reply_forms`.
fn properties_of(sh: &Shared) -> Vec<(&'static str, Value)> {
    use tools::obj;
    let caps = ollama::capabilities(sh);
    let template = sh.chat.as_ref().map_or(Value::Null, |c| {
        let token = |name: &str| c.tokens().iter().find(|(k, _)| *k == name).map_or(Value::Null, |(_, t)| Value::from(t.as_str()));
        obj(vec![
            ("text", Value::from(c.source())),
            ("source", Value::from(c.origin())),
            ("bos_token", token("bos_token")),
            ("eos_token", token("eos_token")),
            ("tools", Value::Bool(caps.contains(&"tools"))),
            ("thinking", Value::Bool(caps.contains(&"thinking"))),
            ("enable_thinking", thinking_switch(c).map_or(Value::Null, Value::from)),
            ("system_role", Value::Bool(takes_system(c))),
        ])
    });
    let reader = sh.chat.as_ref().and_then(call_reader);
    // (the rows the grammars know hold a forced call's arguments to the tool's schema, Muse's, Kimi-K3's and Gemma 4's by the calls' grammar, a mark that is a special
    // token as its token; every family's is opened by the prompt alone where the strict level is off: `constraint_of`, `calls_of`)
    // (Kimi-K3's and Gemma 4's forced calls are held by the grammar of their markup as the model writes it, where the tokenizer makes a grammar at all: else they are
    // opened by the prompt alone)
    let text = |c: &Chat| c.row().raw.is_none() || sh.tok.grammars(sh.vocab).is_ok();
    let held = |c: &Chat| sh.operator.tool_strict != Strict::Off && text(c);
    let forced = sh.chat.as_ref().filter(|c| call_reader(c).is_some()).map(|c| if held(c) { "grammar" } else { "prompt" });
    let d = &sh.defaults;
    let image = crate::vision::PREP.get().is_some();
    let hearing = crate::audio::PREP.get();
    // (how a clip is read, where the model reads audio: its formats, the tower's rate and samples a token, the bounds of a clip and of a prompt's)
    let audio = hearing.map_or(Value::Null, |h| {
        obj(vec![
            ("formats", names(["wav"].into_iter())),
            ("sample_rate", Value::from(h.rate as u64)),
            ("samples_per_token", Value::from(h.per_token as u64)),
            ("max_seconds", Value::from(crate::audio::MAX_SECONDS as u64)),
            ("max_bytes", Value::from(crate::audio::MAX_BYTES as u64)),
            ("per_prompt", Value::from(crate::vision::media().per_prompt_audio as u64)),
        ])
    });
    let input = ["text"].into_iter().chain(image.then_some("image")).chain(hearing.is_some().then_some("audio"));
    vec![
        ("chat_template", template),
        ("capabilities", names(caps.iter().copied())),
        ("modalities", obj(vec![("input", names(input)), ("output", names(["text"].into_iter())), ("audio", audio)])),
        (
            "defaults",
            obj(vec![
                ("temperature", float(d.temperature)),
                ("top_p", float(d.top_p)),
                ("top_k", Value::from(d.top_k as u64)),
                ("min_p", float(d.min_p)),
                ("repetition_penalty", float(d.repetition_penalty)),
                ("presence_penalty", float(d.presence_penalty)),
                ("frequency_penalty", float(d.frequency_penalty)),
                // (the order the samplers of the draw's list run in: `--samplers`, else the default)
                ("samplers", names(crate::sampler::Stage::names(&d.order).into_iter())),
                // (a chat with no `max_tokens` may run to the context's end; a plain completion stops at 16)
                ("max_tokens", Value::Null),
                ("completions_max_tokens", Value::from(16u64)),
                ("thinking", sh.operator.thinking().map_or(Value::Null, Value::Bool)),
                // (the operator's: the template arguments a request that names none gets, and what its table gives each `reasoning_effort`)
                ("chat_template_kwargs", sh.operator.json().0),
                ("reasoning_effort_map", sh.operator.for_template(sh.chat.as_ref()).json().1),
                // (the most tokens a reply's thinking may be where the request names no budget; null: no bound)
                ("reasoning_budget", sh.operator.reasoning_budget.map_or(Value::Null, |b| Value::from(b as u64))),
                // (log-probabilities name their tokens `token_id:N` where a request does not say: `--return-tokens-as-token-ids`)
                ("return_tokens_as_token_ids", Value::Bool(TOKEN_IDS.load(Ordering::Relaxed))),
                // (the most likeliest tokens a place's log-probabilities may list: `--max-logprobs`)
                ("max_logprobs", Value::from(max_logprobs() as u64)),
                // (whether a request's reply is the same bits alone, beside others and going on from the cache: `--exact-replies`)
                ("exact_replies", Value::Bool(crate::dynamic::exact_held())),
            ]),
        ),
        (
            "tool_calls",
            obj(vec![
                ("reader", reader.map_or(Value::Null, Value::from)),
                ("forced", forced.map_or(Value::Null, Value::from)),
                // (whose row reads the calls: the table's, or one derived from the template; and why a request with tools is refused, where it is)
                (
                    "row",
                    sh.chat
                        .as_ref()
                        .filter(|c| call_reader(c).is_some())
                        .map_or(Value::Null, |c| Value::from(if c.row().derived { "derived" } else { "written" })),
                ),
                ("refused", sh.chat.as_ref().filter(|c| c.mentions("tools")).and_then(|c| c.tools_refused()).map_or(Value::Null, Value::from)),
                // (the server's strict level: what its grammars hold, `Strict`)
                ("strict", Value::from(sh.operator.tool_strict.name())),
                // (the marks of the calls and the thinking that are special tokens of the model's, found by their ids: `tools::Marks`)
                ("by_id", {
                    let mut ids = marks(sh).ids().to_vec();
                    ids.sort_by_key(|x| x.1);
                    names(ids.iter().map(|x| x.0.as_str()))
                }),
                // (what the template writes around a tool's answer and around a tool of the list, found by rendering it with and without one: `Chat::derive_tool_result`
                // and `Chat::derive_tool_list`; the opening and the closing mark, a tool's name in a mark as `{name}`; null where it writes none. Said, not used)
                ("result_marks", marks_of(sh, Chat::derive_tool_result)),
                ("list_marks", marks_of(sh, Chat::derive_tool_list)),
            ]),
        ),
        ("reply_forms", names(REPLY_FORMS.into_iter())),
    ]
}

/// The opening and closing marks a derivation (`Chat::derive_tool_result`, `Chat::derive_tool_list`) finds in the model's template, as a list of the two; null where the model
/// has no template that takes tools, or the derivation finds none.
fn marks_of(sh: &Shared, derive: fn(&Chat) -> Option<(String, String)>) -> Value {
    sh.chat
        .as_ref()
        .filter(|c| c.mentions("tools"))
        .and_then(derive)
        .map_or(Value::Null, |(open, close)| tools::obj(vec![("open", Value::from(open.as_str())), ("close", Value::from(close.as_str()))]))
}

/// `GET /props`' answer, in the shape llama.cpp's clients read: the default generation settings (the context as `n_ctx`, the sampling under llama.cpp's names), the
/// sequences at once (`total_slots`), the model's name, the modalities, the chat template's text with what it can do (`chat_template_caps`) and its special tokens, and
/// the build.
fn props_json(sh: &Shared) -> String {
    use tools::obj;
    let (d, caps) = (&sh.defaults, ollama::capabilities(sh));
    let chat = sh.chat.as_ref();
    let token = |name: &str| chat.and_then(|c| c.tokens().iter().find(|(k, _)| *k == name)).map_or("", |(_, t)| t.as_str());
    let params = obj(vec![
        ("n_predict", Value::Number("-1".to_string())),
        ("temperature", float(d.temperature)),
        ("top_k", Value::from(d.top_k as u64)),
        ("top_p", float(d.top_p)),
        ("min_p", float(d.min_p)),
        ("repeat_penalty", float(d.repetition_penalty)),
        ("presence_penalty", float(d.presence_penalty)),
        ("frequency_penalty", float(d.frequency_penalty)),
        ("samplers", names(crate::sampler::Stage::names(&d.order).into_iter())),
    ]);
    let tools = caps.contains(&"tools");
    json::to_compact(&obj(vec![
        ("default_generation_settings", obj(vec![("n_ctx", Value::from(sh.window as u64)), ("params", params)])),
        ("total_slots", Value::from(sh.rt.info.get().map_or(1, |i| i.concurrency) as u64)),
        // (llama.cpp's name for a server whose model is unloaded for being idle: `sleep`)
        ("is_sleeping", Value::Bool(sh.rt.rest.now().level > 0)),
        ("model_alias", Value::from(sh.name.as_str())),
        ("model_path", Value::from(sh.name.as_str())),
        ("modalities", obj(vec![("vision", Value::Bool(caps.contains(&"vision"))), ("audio", Value::Bool(caps.contains(&"audio")))])),
        ("chat_template", Value::from(chat.map_or("", Chat::source))),
        (
            "chat_template_caps",
            obj(vec![
                ("supports_tools", Value::Bool(tools)),
                ("supports_tool_calls", Value::Bool(tools)),
                ("supports_system_role", Value::Bool(chat.is_some_and(takes_system))),
                ("supports_string_content", Value::Bool(true)),
                ("supports_typed_content", Value::Bool(true)),
            ]),
        ),
        ("bos_token", Value::from(token("bos_token"))),
        ("eos_token", Value::from(token("eos_token"))),
        ("build_info", Value::from(format!("glyd {}", env!("CARGO_PKG_VERSION")).as_str())),
    ]))
}

/// A managed platform's route (`platforms`): Vertex's health as `/ready`; KServe's model routes of the model served (another's name is 404 in KServe's error
/// body): its metadata, its readiness (200, or 400 while it loads or drains or the watchdog fired, the body empty), and an inference; Vertex's prediction and
/// KServe's inference go to a thread of their own, as a completion does.
fn platform_route(mut s: Box<dyn Conn>, req: Req, ctx: &Ctx, route: platforms::Route, id: u64) {
    let cors = req.cors.clone();
    let not_ready = ctx.loading.load(Ordering::Relaxed) || ctx.life.draining() || ctx.rt.watch.fired();
    let to_thread = |s: Box<dyn Conn>, req: Req| {
        if let Err(mut s) = send_job(&ctx.tx, Job::Http { s, req, chat: false, id }) {
            respond(&mut *s, 503, "application/json", error_body("the engine is not running", 503).as_bytes());
        }
    };
    match route {
        platforms::Route::VertexHealth if not_ready => respond_with(&mut *s, 503, "application/json", &cors, b"{\"status\":\"not ready\"}"),
        platforms::Route::VertexHealth => respond_with(&mut *s, 200, "application/json", &cors, b"{\"status\":\"ready\"}"),
        platforms::Route::VertexPredict => to_thread(s, req),
        platforms::Route::Kserve { name, .. } if name != *ctx.name => respond_with(
            &mut *s,
            404,
            "application/json",
            &cors,
            platforms::kserve_error(&format!("Model {name} not found: this server serves {}", ctx.name)).as_bytes(),
        ),
        platforms::Route::Kserve { what: platforms::Kserve::Metadata, name, .. } => {
            respond_with(&mut *s, 200, "application/json", &cors, platforms::kserve_model(&name).as_bytes())
        }
        platforms::Route::Kserve { what: platforms::Kserve::Ready, .. } => {
            respond_with(&mut *s, if not_ready { 400 } else { 200 }, "text/plain; charset=utf-8", &cors, b"")
        }
        platforms::Route::Kserve { what: platforms::Kserve::Infer, .. } => to_thread(s, req),
    }
}

/// `GET /v2`'s answer, KServe's server metadata: the server's name and version, and the protocol's extensions it has (none).
pub(crate) fn kserve_metadata() -> String {
    format!("{{\"name\":\"glyd\",\"version\":\"{}\",\"extensions\":[]}}", env!("CARGO_PKG_VERSION"))
}

/// `GET /version`'s answer: the build's version (`version`, the key vLLM's route has), the commit it was built from where the build was given one, and the API's version.
pub fn version_json() -> String {
    let commit = option_env!("GLYD_SOURCE_COMMIT").filter(|c| !c.is_empty()).map_or("null".to_string(), jstr);
    format!("{{\"version\":\"{}\",\"commit\":{commit},\"api\":\"{API}\"}}", env!("CARGO_PKG_VERSION"))
}

/// What the server says of itself beyond its description, made and kept (`fingerprint`, `properties`): `serve` calls it once the description is set and before it
/// listens, so that /v1/glyd/info is whole from its first answer; the engine's thread calls it too, for a server that did not.
pub fn describe(sh: &Shared) {
    fingerprint(sh);
    properties(sh);
}

/// The `system_fingerprint` of the server's replies: the same for every reply of a server, the same again after a restart with the same build, model and settings, and
/// another when one of them changes (`fingerprint_of`). Made at the first reply and kept (the model's runtime context).
pub(crate) fn fingerprint(sh: &Shared) -> Option<&str> {
    let made = sh.rt.fingerprint.get_or_init(|| match &sh.operator.fingerprint {
        Fingerprint::Full | Fingerprint::Hash => Some(fingerprint_of(sh, sh.rt.info.get())),
        Fingerprint::Custom(v) => Some(v.clone()),
        Fingerprint::None => None,
    });
    made.as_deref()
}

/// A reply's `system_fingerprint` as JSON: the string, or null where the operator said none (`--fingerprint-mode none`).
pub(crate) fn fingerprint_json(sh: &Shared) -> String {
    fingerprint(sh).map_or_else(|| "null".to_string(), |f| jstr(&sh.rt.weights.marked(f)))
}

/// `glyd-VERSION-HASH`, as vLLM writes its own (the version, then eight hexadecimal digits of a SHA-256): the hash is over the build (version, commit, whether a
/// development build, the kernels' build), the model (its repository, revision, source, maker and files with their digests, as /v1/glyd/info has them; its name where the
/// server has no description), the level, the precision (the keys' and values' format with it), the device and its driver, the context, the chat template's text and the
/// special tokens it names, the default sampling, the operator's defaults for the chat template (thinking, the other template arguments, the table from an effort to
/// arguments), GLYD_ENGINE_BATCH_PREFILL, and exact replies where they are on (`--exact-replies`). Nothing of a run is in it: no time, port, name or tag the model was started under, or GPU ordinal.
fn fingerprint_of(sh: &Shared, info: Option<&Info>) -> String {
    fingerprint_with(sh, info, crate::dynamic::exact_held())
}

/// `fingerprint_of` with exact replies (`--exact-replies`) on or off, whatever the process says.
fn fingerprint_with(sh: &Shared, info: Option<&Info>, exact: bool) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut put = |k: &str, v: &str| {
        // (each part with its length: no two lists of parts read as the same bytes)
        h.update(format!("{k}\0{}\0", v.len()));
        h.update(v);
    };
    put("version", env!("CARGO_PKG_VERSION"));
    put("commit", option_env!("GLYD_SOURCE_COMMIT").unwrap_or(""));
    put("development", if cfg!(feature = "dev") { "1" } else { "0" });
    put("kernels", crate::vendor::here().kernels);
    // (a description's parts without what names this run of it: the name typed, the level's tag as typed, the GPU's ordinal)
    let without = |v: &Value, drop: &str| match v {
        Value::Object(m) => Value::Object(m.iter().filter(|(k, _)| k != drop).cloned().collect()),
        other => other.clone(),
    };
    match info {
        Some(i) => {
            for (k, v) in &i.about {
                let v = match *k {
                    "model" => without(v, "id"),
                    "level" => without(v, "requested"),
                    "device" => without(v, "ordinal"),
                    _ => v.clone(),
                };
                put(k, &json::to_compact(&v));
            }
        }
        None => put("name", &sh.name),
    }
    put("context", &sh.window.to_string());
    match &sh.chat {
        Some(c) => {
            put("template", c.source());
            for (name, token) in c.tokens() {
                put(name, token);
            }
        }
        None => put("no template", ""),
    }
    let d = &sh.defaults;
    put(
        "sampling",
        &format!(
            "{} {} {} {} {} {} {} {}",
            d.temperature, d.top_k, d.top_p, d.min_p, d.repetition_penalty, d.presence_penalty, d.frequency_penalty, d.min_tokens
        ),
    );
    put("thinking", &format!("{:?}", sh.operator.thinking()));
    // (the operator's other default arguments and the table from an effort to arguments: said only where set, so a server with none says what it said before)
    let others: Vec<(String, Value)> =
        sh.operator.template_kwargs.iter().filter(|(k, x)| !(k == "enable_thinking" && x.as_bool().is_some())).cloned().collect();
    if !others.is_empty() {
        put("template arguments", &json::to_compact(&Value::Object(others)));
    }
    if !sh.operator.effort_map.is_empty() {
        put("effort map", &json::to_compact(&sh.operator.json().1));
        // (the strict level of tool calls, where it is not the default: it changes what a call may be)
        if sh.operator.tool_strict != Strict::default() {
            put("tool strict", sh.operator.tool_strict.name());
        }
    }
    if let Some(b) = sh.operator.reasoning_budget {
        put("reasoning budget", &b.to_string());
    }
    if let Some(m) = &sh.operator.budget_message {
        put("reasoning budget message", m);
    }
    // (an order of the samplers other than the default: said only where set, as the others)
    if sh.defaults.order != crate::sampler::DEFAULT_ORDER {
        put("samplers", &crate::sampler::Stage::names(&sh.defaults.order).join(","));
    }
    // (prompts one a pass and decode steps a sequence each where it is 0: another reply in the last bits)
    put("batch prefill", &std::env::var("GLYD_ENGINE_BATCH_PREFILL").unwrap_or_default());
    // (exact replies, `--exact-replies`: said only where on, so a server without them says what it said before. With them the same request and seed give the same
    // bytes whatever ran beside it and whatever the cache held, so two replies of one fingerprint that differ did not come from the same request)
    if exact {
        put("exact replies", "on");
    }
    let digest: [u8; 32] = h.finalize().into();
    format!("glyd-{}-{:08x}", env!("CARGO_PKG_VERSION"), u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]))
}

fn names<'a>(l: impl Iterator<Item = &'a str>) -> Value {
    Value::Array(l.map(Value::from).collect())
}

/// `/v1/glyd/info`'s `adapters`: each served LoRA adapter's name (a request's `model` selects it), where it came from and the directory read, its rank,
/// alpha and scale (rsLoRA's or plain), its modules and the target modules its config names, its bytes on the GPU, and whether it is the default (a
/// request that names no adapter runs with it: a variant served by its name). Empty where none is served.
fn adapters_info(rt: &crate::runtime::context::Context) -> Value {
    use tools::obj;
    let Some(set) = rt.adapters.get() else { return Value::Array(Vec::new()) };
    Value::Array(
        set.list
            .iter()
            .enumerate()
            .map(|(k, a)| {
                obj(vec![
                    ("name", Value::from(a.name.as_str())),
                    ("source", Value::from(a.source.as_str())),
                    ("root", Value::from(a.dir.as_str())),
                    ("rank", Value::from(a.rank as u64)),
                    ("alpha", Value::Number(a.alpha.to_string())),
                    ("rslora", Value::Bool(a.rslora)),
                    ("scale", Value::Number(a.scale.to_string())),
                    ("modules", Value::from(a.modules as u64)),
                    ("target_modules", names(a.targets.iter().map(String::as_str))),
                    ("bytes", Value::from(a.bytes as u64)),
                    ("default", Value::Bool(set.default == set.k_at(k))),
                    ("version", Value::from(a.version as u64)),
                ])
            })
            .collect(),
    )
}

/// The process's instance id (SGLang's server info's `instance_id`): a random UUID (version 4) made at the first ask and the same for the rest of the process, so
/// that a client or a router tells a server that started again from one it reconnected to.
pub(crate) fn instance_id() -> &'static str {
    static ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ID.get_or_init(|| {
        let mut h: Vec<char> = crate::service::random_hex(16).chars().collect();
        h[12] = '4';
        h[16] = ['8', '9', 'a', 'b'][h[16].to_digit(16).unwrap_or(0) as usize & 3];
        let h: String = h.into_iter().collect();
        format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])
    })
}

/// /v1/glyd/info's answer: `i`, the build, the limits and the fields, and what is so now: whether the engine has failed, the requests, and the memory (the engine's buffers, and the GPU's as the driver has it:
/// every program's on it).
fn info_json(i: &Info, rt: &crate::runtime::context::Context) -> String {
    use tools::obj;
    let (num, secs) = (|n: usize| Value::from(n as u64), |t: f64| Value::Number(format!("{t:.3}")));
    let (live, peak, peak_at) = crate::dev::held_now();
    let gpu = i.gpu.and_then(|o| {
        let g = crate::dev::Dev::probe(o).ok();
        crate::dev::Dev::release(o);
        g
    });
    let failed = rt.failed.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (running, cancelling) = track_counts(rt);
    let here: Vec<&str> = i.refused.iter().map(|(n, _)| *n).collect();
    let held = |f: fn(&crate::dev::Held) -> u64| i.held.as_ref().map_or(Value::Null, |h| Value::from(f(h)));
    let bounds = rt.admission();
    let kept = rt.responses.bounds();
    let mut o = vec![("object", Value::from("glyd.info")), ("api", Value::from(API)), ("info_version", num(INFO_VERSION))];
    // (this process's own: a client or a router that sees another knows the server started again, not that it reconnected)
    o.push(("instance_id", Value::from(instance_id())));
    o.push((
        "build",
        obj(vec![
            ("version", Value::from(env!("CARGO_PKG_VERSION"))),
            ("commit", option_env!("GLYD_SOURCE_COMMIT").filter(|c| !c.is_empty()).map_or(Value::Null, Value::from)),
            ("development", Value::Bool(cfg!(feature = "dev"))),
        ]),
    ));
    // (the replies' `system_fingerprint`, once a request or the engine's thread has made it)
    o.push(("system_fingerprint", rt.fingerprint.get().and_then(|f| f.as_deref()).map_or(Value::Null, |f| Value::String(rt.weights.marked(f)))));
    o.extend(i.about.iter().cloned());
    // (the LoRA adapters served with the model, and the one a request that names none runs with: src/lora.rs)
    o.push(("adapters", adapters_info(rt)));
    o.push((
        "limits",
        obj(vec![
            ("context_tokens", num(i.window)),
            // (a reply's most: the context but the one token a prompt is at least)
            ("max_output_tokens", num(i.window.saturating_sub(1))),
            ("concurrency", num(i.concurrency)),
            ("max_choices", num(MAX_CHOICES)),
            ("max_body_bytes", num(bounds.max_body)),
            ("max_header_bytes", num(MAX_HEAD)),
            ("max_headers", num(MAX_HEADERS)),
            // (the front end's tasks, up to its cap)
            ("max_connections", num(conns::process_open())),
            ("read_timeout_seconds", num(30)),
            // (the operator's bounds of the requests: null where there is none)
            ("max_in_flight", num(bounds.max_in_flight)),
            ("max_concurrent_requests", bounds.max_concurrent.map_or(Value::Null, num)),
            ("max_queued_requests", bounds.max_queued.map_or(Value::Null, num)),
            ("max_queued_tokens", bounds.max_queued_tokens.map_or(Value::Null, Value::from)),
            ("waiting_timeout_seconds", bounds.waiting_timeout.map_or(Value::Null, |t| Value::from(t.as_secs()))),
            ("running_timeout_seconds", bounds.running_timeout.map_or(Value::Null, |t| Value::from(t.as_secs()))),
            // (the order the requests are served in: `fcfs`, arrival, or `priority`, their `priority` then arrival)
            ("scheduling_policy", Value::from(if bounds.priority { "priority" } else { "fcfs" })),
            // (#578 to #580: a first-token target the queue's prompt tokens are bounded by, the floor of the cache's free pages while requests wait, the wait cap,
            // the threshold of a preemption on arrival, the order within a priority and its aging, and the keys the operator gave rules of; null where none)
            ("first_token_target_seconds", bounds.first_token_target.map_or(Value::Null, |t| secs(t.as_secs_f64()))),
            ("kv_free_floor", bounds.kv_free_floor.map_or(Value::Null, secs)),
            ("wait_cap_seconds", bounds.wait_cap.map_or(Value::Null, |t| secs(t.as_secs_f64()))),
            ("priority_preemption_threshold", bounds.preempt_over.map_or(Value::Null, |n| Value::Number(n.to_string()))),
            ("admission_order", Value::from(bounds.order.name())),
            ("admission_aging_seconds", secs(bounds.aging.as_secs_f64())),
            ("key_rules", bounds.keys.as_ref().map_or(Value::Null, |k| num(k.keys.len()))),
            // (the Responses API's store of finished responses: how many, their bytes, the seconds one is kept once it is not used; 0 and null: none kept, no time)
            ("stored_responses", num(kept.count)),
            ("stored_response_bytes", num(kept.bytes)),
            ("stored_response_idle_seconds", kept.idle.map_or(Value::Null, |t| Value::from(t.as_secs()))),
        ]),
    ));
    o.push((
        "fields",
        obj(vec![
            ("read", names(DONE.iter().copied().filter(|f| !here.contains(f) && !(*f == "priority" && !bounds.priority)))),
            ("no_effect", names(NO_EFFECT.iter().copied())),
            // (`priority` where the server serves in arrival order: one other than 0 is refused, `priority_of`)
            (
                "refused",
                names(
                    NOT_DONE
                        .iter()
                        .map(|(n, _)| *n)
                        .chain(CONSTRAINED.iter().copied())
                        .chain(here.iter().copied())
                        .chain((!bounds.priority).then_some("priority")),
                ),
            ),
        ]),
    ));
    // (how the model is served: its template, what it can do, its defaults; there once the engine's thread has begun)
    o.extend(rt.properties.get().into_iter().flatten().cloned());
    o.push(("state", Value::from(if failed.is_some() { "failed" } else { "ready" })));
    o.push(("error", failed.map_or(Value::Null, |(t, e)| obj(vec![("at", secs(t)), ("message", Value::String(e))]))));
    o.push(("requests", obj(vec![("running", num(running)), ("cancelling", num(cancelling))])));
    let scratch = i.held.as_ref().map_or(Value::Null, |h| Value::from(live.saturating_sub(h.weights + h.kv + h.state)));
    o.push((
        "memory",
        obj(vec![
            ("gpu", i.gpu.map_or(Value::Null, |g| num(g as usize))),
            ("measured_at", secs(crate::monitor::clock())),
            ("engine_bytes", Value::from(live)),
            ("weights_bytes", held(|h| h.weights)),
            ("kv_bytes", held(|h| h.kv)),
            ("state_bytes", held(|h| h.state)),
            ("scratch_bytes", scratch),
            ("peak_bytes", Value::from(peak)),
            ("peak_at", secs(peak_at as f64 / 1000.0)),
            ("peak_since", secs(i.started)),
            ("device_total_bytes", gpu.as_ref().map_or(Value::Null, |g| Value::from(g.total))),
            ("device_free_bytes", gpu.as_ref().map_or(Value::Null, |g| Value::from(g.free))),
            (
                "devices",
                Value::Array(
                    crate::dev::held_by_context()
                        .into_iter()
                        .map(|h| {
                            obj(vec![
                                ("gpu", if h.gpu < 0 { Value::Null } else { num(h.gpu as usize) }),
                                ("engine_bytes", Value::from(h.live)),
                                ("peak_bytes", Value::from(h.peak)),
                                ("peak_at", secs(h.peak_at as f64 / 1000.0)),
                            ])
                        })
                        .collect(),
                ),
            ),
            // (what the figures above leave out: a GPU's own parts where the model is on one; on the CPU backend and a Mac's GPU, whose memory is the
            // computer's, what the program holds besides the model. Read on an M1 Max on 2026-12-19: the list named CUDA's parts there)
            (
                "not_counted",
                names(match i.gpu {
                    Some(_) => vec!["the CUDA context and the kernels' code", "cuBLAS's own workspace", "the computer's memory"].into_iter(),
                    None => vec!["what the program holds besides the model's weights, keys and values", "the backend's compiled kernels"].into_iter(),
                }),
            ),
            // (GPU memory other programs took while the model is served, and the steps that found none: #247)
            ("pressure", json::parse(&rt.pressure().json()).unwrap_or(Value::Null)),
            // (whether the server sleeps, its GPU memory given back: #451)
            ("sleep", rt.rest.json()),
        ]),
    ));
    // (the host tier of KV pages: what it may hold, and where callers are told what was found in the cache, the rates its copies are priced at and how many copies back were declined for their
    // price: src/kv_host.rs)
    o.push(("kv_host", json::parse(&rt.figures.kv_host.info(rt.tell_cached.load(Ordering::Relaxed)).to_string()).unwrap_or(Value::Null)));
    // (how the weights were read and held: the load mode and what it did, the computer's side of the memory; src/load_mode.rs)
    // (and where the load's time went: src/start.rs)
    let mut load = crate::load_mode::report();
    load["parts"] =
        rt.start.parts().into_iter().map(|(k, s)| (k.to_string(), serde_json::json!((s * 1e4).round() / 1e4))).collect::<serde_json::Map<_, _>>().into();
    o.push(("load", json::parse(&load.to_string()).unwrap_or(Value::Null)));
    // (the weights served: their version, and whether they may be replaced while the server runs; src/server/weights.rs)
    o.push(("weights", rt.weights.json()));
    json::to_compact(&obj(o))
}

/// The scheduler's sequences seen from a request's thread: a reply is a sequence sent to the engine's thread, its tokens read as they come.
pub struct Remote {
    pub tx: Sender<Job>,
    pub window: usize,
}

/// A sequence sent to the scheduler: its events come back on `events`; `abort` ends it.
pub struct Handle {
    pub events: Receiver<Ev>,
    pub abort: Arc<AtomicBool>,
    /// The prompt tokens the scheduler found in its cache as it let the sequence in (`sched::Submit::cached`): read for the request's usage once the sequence has ended.
    pub cached: Arc<AtomicU32>,
    /// A request with a cache marker: the prompt tokens it left findable in the cache that it did not find (`sched::Submit::created`), read with `cached`.
    pub created: Arc<AtomicU32>,
    /// The reply's tokens of thinking as the scheduler counts them (`sched::Thinking::count`), where the request gave it the thinking to follow.
    pub thought: Option<Arc<AtomicU32>>,
    /// Where the request asks for its prompt's log-probabilities (`sched::Params::prompt_logprobs`): how many of the sequence's first `Ev::Lp`s are its prompt's (a
    /// token's after its first), and where they are kept as they come (`drive`); the reply's own follow them.
    pub prompt_lps: Option<(usize, Arc<std::sync::Mutex<Vec<Lp>>>)>,
    /// The end-of-sequence or stop token that ended the reply, where the request asks for its token ids (`sampler::Params::end_token`; u32::MAX: none yet).
    pub end_token: Option<Arc<AtomicU32>>,
    /// Where the request's answer is counted against a budget as it is made (`Conn::counts`): the meter each piece of its text is taken from where it is
    /// made (`drive`), before it is sent on, so that the sequence stops within a token of the budget whatever the handler has yet to read.
    pub meter: Option<Arc<Meter>>,
    /// The reply's tokens the meter has taken (`sampler::Params::counted`), each counted after its piece is taken: the scheduler runs no more than
    /// `sched::AHEAD` tokens ahead of it.
    pub counted: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

/// The bytes an answer may still come to, counted where each sequence's text is made (`drive`): each piece as the reply writes it (`piece_bytes`), taken
/// from what the connection had left as the request began (`Conn::left`); the piece that passes it sets every sequence's stop flag of the request at once.
/// The handler counts the same pieces again as it reads them (`Conn::take`), which is the limit the request is answered by; this stops the engine
/// before the handler has read what it made.
pub struct Meter {
    left: usize,
    made: std::sync::atomic::AtomicUsize,
    stops: std::sync::Mutex<Vec<Arc<AtomicBool>>>,
    chat: bool,
    logprobs: Option<usize>,
    as_ids: bool,
}

impl Meter {
    fn new(left: usize, chat: bool, api: &Api) -> Meter {
        Meter { left, made: Default::default(), stops: Default::default(), chat, logprobs: api.logprobs, as_ids: api.as_ids }
    }

    /// The stop flag of a sequence of the request.
    fn stops(&self, abort: Arc<AtomicBool>) {
        self.stops.lock().unwrap_or_else(|e| e.into_inner()).push(abort);
    }

    /// Piece `d` made: false, and every sequence of the request told to stop, where the answer has passed what it had left.
    fn take(&self, tok: &Tok, d: &Delta) -> bool {
        let n = piece_bytes_of(tok, self.chat, self.logprobs, self.as_ids, d);
        if self.made.fetch_add(n, Ordering::Relaxed).saturating_add(n) <= self.left {
            return true;
        }
        for a in self.stops.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            a.store(true, Ordering::Relaxed);
        }
        false
    }
}

impl Remote {
    /// `prompt` and its reply sent to the scheduler as a sequence.
    pub fn start(&self, prompt: &[u32], o: &Reply) -> Result<Handle> {
        self.start_with(prompt, Vec::new(), o)
    }

    /// `start` with the prompt's images (their places in it their tokens).
    pub fn start_with(&self, prompt: &[u32], images: Vec<Arc<crate::vision::Image>>, o: &Reply) -> Result<Handle> {
        self.start_in(prompt, images, o, (0, 0, 0))
    }

    /// `start_with` in the cache scope `scope` (`sched::Submit::scope`; 0: none), what it leaves held for `pin` seconds (`sched::Submit::pin`; 0: none), at `priority`
    /// (`sched::Submit::priority`; 0: none named).
    pub fn start_in(&self, prompt: &[u32], images: Vec<Arc<crate::vision::Image>>, o: &Reply, (scope, pin, priority): (u64, u32, i32)) -> Result<Handle> {
        if prompt.is_empty() {
            return err("an empty prompt");
        }
        if prompt.len() + 1 > self.window {
            return err(format!("{} tokens, where the context holds {}", prompt.len(), self.window));
        }
        let (out, events) = std::sync::mpsc::channel();
        let (abort, cached, created) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        // (the request's thread came under a caller's span (`traceparent`): the sequence's spans are its children)
        crate::otel::adopt(&abort);
        let no_images = images.is_empty();
        self.tx
            .send(afar::job(Submit {
                prompt: prompt.to_vec(),
                reply: o.clone(),
                out,
                abort: abort.clone(),
                resumed: Default::default(),
                cached: cached.clone(),
                created: created.clone(),
                scope,
                pin,
                priority,
                key: caller(),
                images,
            }))
            .map_err(|_| Error("the engine is not running".into()))?;
        // (the prompt's log-probabilities come first, one for each of its tokens after the first; a prompt with images is not read for them: `sched::Sched::submit`)
        let prompt_lps = o.params.prompt_logprobs.filter(|_| no_images).map(|_| (prompt.len() - 1, Arc::default()));
        Ok(Handle {
            events,
            abort,
            cached,
            created,
            thought: o.params.thinking.as_ref().map(|t| t.count.clone()),
            prompt_lps,
            end_token: o.params.end_token.clone(),
            meter: None,
            counted: o.params.counted.clone(),
        })
    }
}

impl Gen for Remote {
    fn capacity(&self) -> usize {
        self.window
    }

    fn own_speed(&self) -> bool {
        false
    }

    fn reply(&mut self, prompt: &[u32], o: &Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, Finish)> {
        let h = self.start(prompt, o)?;
        let mut tokens = Vec::new();
        loop {
            match h.events.recv() {
                Ok(Ev::Token(t)) => {
                    tokens.push(t);
                    if !each(t) {
                        h.abort.store(true, Ordering::Relaxed);
                        return Ok((tokens, Finish::Stopped));
                    }
                }
                Ok(Ev::Lp(_) | Ev::Progress(_)) => {}
                Ok(Ev::End(Ok(f))) => return Ok((tokens, f)),
                Ok(Ev::End(Err(e))) => return Err(e),
                Err(_) => return err("the engine stopped"),
            }
        }
    }
}

/// A request's thread or the terminal's reply, started for `job` (the engine's thread never waits on a connection); any other job is not one.
/// A request's handler on a thread of its own, for as long as the request is answered (it waits for the engine's events). Where the system will not give another thread, the client is told so
/// (503, `Retry-After`) and the engine's own thread goes on: a refused spawn must not take the server down with it.
/// The caller a request's media are read as (`media::client_of`): the address its connection came from, or the caller `glyd service` verified for it
/// (`Req::caller`), never what a client says of itself.
fn media_client(req: &Req) -> u128 {
    media::client_of(req.caller())
}

/// `client`: the caller the request's media are read as (`media_client`), its connection's flag of a client that went with it (`media::within`).
fn spawn_handler(s: Box<dyn Conn>, client: u128, run: impl FnOnce(&mut dyn Conn) + Send + 'static) {
    let cell = Arc::new(std::sync::Mutex::new(Some(s)));
    let inner = cell.clone();
    let spawned = std::thread::Builder::new().name("glyd-request".into()).spawn(move || {
        let taken = inner.lock().ok().and_then(|mut g| g.take());
        if let Some(mut s) = taken {
            if !s.gone() {
                let gone = s.watch();
                media::within(client, gone, || run(&mut *s));
            }
        }
    });
    if spawned.is_err() {
        crate::ops::refused_for(503, "threads");
        if let Some(mut s) = cell.lock().ok().and_then(|mut g| g.take()) {
            respond_with(
                &mut *s,
                503,
                "application/json",
                "Retry-After: 1\r\n",
                error_body("the server cannot start another thread for this request: try again", 503).as_bytes(),
            );
        }
    }
}

pub fn detach(job: Job, shared: &Arc<Shared>, tx: &Sender<Job>) {
    let (sh, tx) = (shared.clone(), tx.clone());
    match job {
        Job::Http { s, req, chat, id } => spawn_handler(s, media_client(&req), move |s| {
            crate::otel::with_caller(Some(traced(&req, id)), || {
                afar::as_client(&sh, &req, || match req.path.split('?').next() {
                    Some(p) if decodes(p) => detokenize(&sh, s, &req),
                    Some(GENERATE) => generate::handle(&sh, &tx, s, &req),
                    Some(p) if tokens::is_path(p) => tokens::handle(&sh, &tx, s, &req, p),
                    Some(p) if renders(p) => generate::render(&sh, &tx, s, &req, p),
                    Some("/v1/embeddings") => embeddings::openai(&sh, &tx, s, &req),
                    Some(COHERE_EMBED) => embeddings::cohere(&sh, &tx, s, &req),
                    Some("/pooling") => embeddings::pooling(&sh, &tx, s, &req),
                    Some("/encode") => embeddings::encode(&sh, &tx, s, &req),
                    Some(p) if speech::PATHS.contains(&p) => speech::handle(&sh, &tx, s, &req, p == speech::PATHS[1]),
                    Some(p) if RANK_PATHS.contains(&p) => rerank::handle(&sh, &tx, s, &req, p),
                    Some(p) if sh.rt.platforms.get().and_then(|x| x.route("POST", p)).is_some() => match sh.rt.platforms.get().and_then(|x| x.route("POST", p))
                    {
                        Some(platforms::Route::Kserve { name, version, .. }) => platforms::kserve_infer(&sh, &tx, s, &req, &name, version.as_deref(), id),
                        _ => platforms::vertex_predict(&sh, &tx, s, &req),
                    },
                    Some("/props") => respond_with(s, 200, "application/json", &req.cors, props_json(&sh).as_bytes()),
                    Some("/tokenizer_info") => respond_with(s, 200, "application/json", &req.cors, tokenizer_info(&sh).as_bytes()),
                    Some("/health_generate") => health_generate(&sh, &tx, s, &req),
                    Some(p @ ("/v1/glyd/kv/save" | "/v1/glyd/kv/restore")) => kvfile::handle(&sh, &tx, s, &req, p.ends_with("restore")),
                    Some("/v1/glyd/capacity/benchmark") => capacity::handle(&sh, &tx, s, &req),
                    Some(p) if sleep::SLEEP_PATHS.contains(&p) || sleep::WAKE_PATHS.contains(&p) => sleep::handle(&sh, &tx, s, &req),
                    Some(p) if weights::OWN.contains(&p) || weights::OTHERS.contains(&p) => weights::handle(&sh, &tx, s, &req),
                    Some(p @ ("/v1/load_lora_adapter" | "/v1/unload_lora_adapter" | "/load_lora_adapter" | "/unload_lora_adapter")) => {
                        adapters::handle(&sh, &tx, s, &req, p.ends_with("/load_lora_adapter"))
                    }
                    Some(p @ ("/parse_function_call" | "/separate_reasoning")) => {
                        match body_of(&req).map_err(|e| e.1).and_then(|b| read_text(&sh, &b, p == "/parse_function_call")) {
                            Ok(b) => respond_with(s, 200, "application/json", &req.cors, b.as_bytes()),
                            Err(why) => respond_with(s, 400, "application/json", &req.cors, error_body(&why, 400).as_bytes()),
                        }
                    }
                    _ => handle_completion(&sh, &tx, s, &req, chat),
                })
            })
        }),
        Job::Messages { s, req, count, id } => spawn_handler(s, media_client(&req), move |s| {
            crate::otel::with_caller(Some(traced(&req, id)), || afar::as_client(&sh, &req, || anthropic::handle(&sh, &tx, s, &req, count)))
        }),
        Job::Api { s, req, kind, id } => spawn_handler(s, media_client(&req), move |s| {
            crate::otel::with_caller(Some(traced(&req, id)), || {
                afar::as_client(&sh, &req, || match kind {
                    Endpoint::Responses => responses::handle(&sh, &tx, s, &req),
                    Endpoint::Ollama => ollama::handle(&sh, &tx, s, &req),
                })
            })
        }),
        Job::Term { messages, request, out, abort } => {
            std::thread::spawn(move || {
                let mut remote = Remote { tx, window: sh.window };
                let mut talk = Talk { e: &mut remote, tok: &sh.tok, chat: sh.chat.as_ref() };
                let sink = out.clone();
                let r =
                    talk.reply_parts(&messages, &request, &mut |part, t| sink.send(Piece::Text(part, t.to_string())).is_ok() && !abort.load(Ordering::Relaxed));
                let _ = out.send(Piece::End(r.map_err(|e| e.to_string())));
            });
        }
        _ => {}
    }
}

/// The engine's thread: the scheduler's rounds (a step for every sequence that runs, a chunk of a prompt), and between them the jobs that come, until `Job::Stop`. A completions request and the terminal's chat
/// each run on a thread of their own (their text, their connection) and ask the scheduler for a sequence through `tx`; the engine's thread never waits on a connection.
pub fn work_with<B: ModelStep>(sched: &mut Sched<B>, shared: Arc<Shared>, rx: &Receiver<Job>, tx: &Sender<Job>) {
    // (an engine that is not let go: `glyd serve` alone loads its again, and any other server sleeps with its weights on the GPU)
    let _ = shared.rt.rest.weights_stay.set("the program that serves it does not load it again".to_string());
    work_until(sched, shared, rx, tx, Vec::new());
}

/// `work_with` until the server stops, or sleeps with its engine let go (`sleep::Left`). `first`: the jobs that came while there was no engine.
pub fn work_until<B: ModelStep>(sched: &mut Sched<B>, shared: Arc<Shared>, rx: &Receiver<Job>, tx: &Sender<Job>, first: Vec<Job>) -> sleep::Left {
    // (the scheduler's figures and its sequences' counts go where the server's own do: the model's runtime context)
    let rt = shared.rt.clone();
    sched.set_context(rt.clone());
    // (a reply ends at the tokenizer's end token and at the chat template's end of turn too, whatever the config's end tokens are)
    sched.end_also(&shared.tok.turn_ends(shared.chat.as_ref()));
    // (what a request's thread asks of the engine's before its prompt is made; a failure answered with the status a sequence's would be)
    rt.look.get_or_init(|| {
        let tx = tx.clone();
        Box::new(move |img| {
            let (out, back) = std::sync::mpsc::channel();
            let gone = || Error::of(crate::ffi::Kind::Refused(503), "the engine is not running");
            tx.send(Job::Look { img: img.clone(), out }).map_err(|_| gone())?;
            back.recv().map_err(|_| gone())?.map_err(|e| Error::of(crate::ffi::Kind::Refused(failure_status(&e)), e.msg))
        })
    });
    describe(&shared);
    // A thread of its own takes the jobs off the queue as they come: the requests' threads (which parse, tokenize and apply the chat template) start at once, and not at the end of the prompt pass or decode
    // step the scheduler is in (20 ms of every first token with eight requests at once), and the sequences they make are passed on; the scheduler takes them in at its next round.
    let (wtx, wrx) = std::sync::mpsc::channel::<Job>();
    /// The queue's receiver for the one thread that reads it from here on (this function's own thread does not touch it until the scope ends).
    struct OnlyReader<'a>(&'a Receiver<Job>);
    // SAFETY: a Receiver may move to another thread (its jobs are Send); only the thread given this reads it while the scope runs, and the scope ends before `rx` is used again.
    unsafe impl Send for OnlyReader<'_> {}
    let reader = OnlyReader(rx);
    // (the step watchdog: a thread that watches this engine's rounds for as long as it runs, and ends the process where one passes its bound)
    struct Alive(Arc<AtomicBool>);
    impl Drop for Alive {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Relaxed);
        }
    }
    let alive = Alive(Arc::new(AtomicBool::new(true)));
    // (its bound sized from the longest pass one round may hold: a prompt chunk, or an embedding's input, neither past the context)
    rt.watch.set_longest_pass(shared.window);
    // (a text longer than a request for its tokens takes is refused after a count in pieces, not tokenized whole: what tokenizing holds is bounded, #1156)
    shared.tok.set_most(max_tokenize(&shared));
    rt.watch.resize(rt.prefill_rate());
    watchdog::watch(rt.clone(), alive.0.clone());
    std::thread::scope(|scope| {
        for job in first {
            let _ = wtx.send(job);
        }
        scope.spawn(move || {
            let reader = reader;
            while let Ok(job) = reader.0.recv() {
                match job {
                    Job::Leave => return,
                    Job::Http { .. } | Job::Messages { .. } | Job::Api { .. } | Job::Term { .. } => detach(job, &shared, tx),
                    // (a prompt another engine process reads: asked for beside the scheduler, which has the sequence after it)
                    Job::Seq(sub) if apart::wanted(&shared, &sub) => apart::hand_over(&shared, tx, sub),
                    Job::Stop => {
                        let _ = wtx.send(Job::Stop);
                        return;
                    }
                    job => {
                        if wtx.send(job).is_err() {
                            return;
                        }
                    }
                }
            }
            // (every sender is gone: the scheduler's queue closes, and it ends when it has nothing left to run)
            drop(wtx);
        });
        let mut next: Option<Job> = None;
        // (#451: a sleep that was asked for and waits for what runs to end, and how long nothing has run)
        let mut resting: Option<(u8, Option<sleep::Answer>)> = None;
        let mut quiet = sleep::Quiet::new();
        // (#262: the pauses and the update asked for, which wait for the requests let in before them to be answered)
        let mut asked: Vec<weights::WeightsJob> = Vec::new();
        loop {
            if !asked.is_empty() && next.is_none() && sched.idle() && !sched.embeds_waiting() && !sched.rooms_open() {
                if let Some(load) = weights::settle(&rt.weights, &mut asked) {
                    let _ = tx.send(Job::Leave);
                    return sleep::Left::Replaced { load, jobs: wrx.iter().collect() };
                }
            }
            if asked.is_empty() && next.is_none() && sched.idle() && !sched.embeds_waiting() && !sched.rooms_open() {
                if resting.is_none() {
                    resting = quiet.due(&rt.rest).map(|level| (level, None));
                }
                if let Some((level, out)) = resting.take() {
                    match sleeps(sched, &rt, &wrx, level, out) {
                        Slept::Woke(job) => next = job,
                        Slept::Stopped => return sleep::Left::Stopped,
                        Slept::Leave(out) => {
                            // (the thread that reads the queue ends at this, and what it had taken off it is the next engine's)
                            let _ = tx.send(Job::Leave);
                            let jobs: Vec<Job> = wrx.iter().collect();
                            match sched.hand_over() {
                                Ok(kept) => return sleep::Left::Asleep { kept, jobs, out },
                                Err(err) => {
                                    // (the engine failed: it goes all the same, and what it held of the conversations is run again)
                                    eprintln!("glyd: the conversations' KV blocks were not kept for the sleep: {err}");
                                    return sleep::Left::Asleep { kept: None, jobs, out };
                                }
                            }
                        }
                    }
                    quiet.stirred();
                }
            }
            if next.is_none() {
                if sched.idle() {
                    // (nothing runs: a job is waited for, a second at most, and what other programs hold of the GPU is read between, `Sched::read_idle`;
                    // embedding inputs that wait for others to fill a pass with them, until their pass is due)
                    let due = sched.embed_due();
                    // (a request whose answer is being written is all a pause or an update may wait for: looked at again soon)
                    let most = if asked.is_empty() { crate::sched::MEMORY_READ } else { Duration::from_millis(5) };
                    match wrx.recv_timeout(due.unwrap_or(most).min(most)) {
                        Ok(job) => next = Some(job),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) if due.is_none() && !asked.is_empty() => continue,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) if due.is_some() => {}
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            sched.read_idle();
                            continue;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return sleep::Left::Stopped,
                    }
                } else if sched.embeds_waiting() {
                    next = wrx.try_recv().ok();
                } else {
                    next = sched.next_job(&wrx);
                }
            }
            while let Some(job) = next.take() {
                // (paused, or between two sets of weights, with every request that was let in answered: what comes by another way is not run)
                if matches!(job, Job::Seq(_) | Job::Embed(_) | Job::Look { .. } | Job::Kv(_)) {
                    if let Some(why) = rt.weights.quiet() {
                        sleep::refuse(job, &why);
                        next = wrx.try_recv().ok();
                        continue;
                    }
                }
                match job {
                    Job::Stop => {
                        sched.fail(&crate::ffi::Error("the server is stopping".to_string()));
                        return sleep::Left::Stopped;
                    }
                    Job::Seq(sub) | Job::Direct(sub) => sched.submit(sub),
                    // (an embedding request's inputs wait in the scheduler for a pass with others' (`Sched::embed_round`, below))
                    Job::Embed(e) => sched.embed(e),
                    // (a page's tiles through the tower, one round of the watchdog, bounded by the most tiles a page is cut into)
                    Job::Look { img, out } => {
                        let _timed = rt.watch.round();
                        let _ = out.send(sched.look_page(&img));
                    }
                    // (a save copies the blocks of one conversation, a restore puts a file's in the host tier: each one round of the watchdog, bounded by the
                    // context and the tier's bytes)
                    Job::Kv(k) => {
                        let _timed = rt.watch.round();
                        match k {
                            kvfile::KvJob::Save { tokens, scope, out } => {
                                let _ = out.send(sched.kv_save(&tokens, scope));
                            }
                            kvfile::KvJob::Restore { form, blocks, out } => {
                                let _ = out.send(sched.kv_restore(&form, blocks));
                            }
                            kvfile::KvJob::Read { tokens, scope, from, most, out } => {
                                let _ = out.send(sched.kv_read(&tokens, scope, from, most));
                            }
                            // (an answer nobody takes gives its room back as it is dropped)
                            kvfile::KvJob::Reserve { tokens, scope, least, who, out } => {
                                let _ = out.send(sched.kv_reserve(&tokens, scope, least, who).map(|s| s.map(|s| apart::Held::new(s, tx.clone()))));
                            }
                            kvfile::KvJob::Fill { room, form, blocks, out } => {
                                let _ = out.send(sched.kv_fill(room, &form, blocks));
                            }
                            kvfile::KvJob::Handed { room, sub } => sched.kv_handed(room, *sub),
                            kvfile::KvJob::Release { room } => sched.kv_release(room),
                        }
                    }
                    // (an adapter's packed copy kept, its requests counted, versions let go: each one round of the watchdog, bounded by the adapter's bytes)
                    Job::Lora(j) => {
                        let _timed = rt.watch.round();
                        match j {
                            adapters::LoraJob::Load { adapter, k, out } => {
                                let _ = out.send(sched.adapter_add(&adapter, k).map_err(|e| e.to_string()));
                            }
                            adapters::LoraJob::Users { k, out } => {
                                let _ = out.send(sched.adapter_users(k));
                            }
                            adapters::LoraJob::LetGo { ks, out } => {
                                let _ = out.send(sched.adapter_let_go(&ks));
                            }
                        }
                    }
                    Job::Weights(j) => asked.push(j),
                    // (once what runs has ended, above; a second word while one waits goes deeper where it asks for more, and the first is told it is so)
                    Job::Sleep(sleep::SleepJob::Sleep { level, out }) => {
                        let (deeper, was) = resting.take().map_or((level, None), |(l, o)| (l.max(level), o));
                        sleep::tell(was, Ok(()));
                        resting = Some((deeper, Some(out)));
                    }
                    // (awake: a sleep that waited is not wanted any more)
                    Job::Sleep(sleep::SleepJob::Wake { out }) => {
                        sleep::tell(resting.take().and_then(|r| r.1), Err((409, "the server was asked to wake before it slept".into())));
                        sleep::tell(Some(out), Ok(()));
                    }
                    _ => {} // (the requests' own jobs went to their threads at the dispatcher)
                }
                next = wrx.try_recv().ok();
            }
            if !sched.idle() || sched.embeds_waiting() {
                quiet.stirred();
            } else if resting.is_some() || !asked.is_empty() {
                continue;
            }
            // (a request that came while a long step runs is in: the next step need not be planned yet, and others may come)
            if !sched.embeds_waiting() && sched.spare().is_some() {
                continue;
            }
            // (one pass of the embedding inputs that wait, where it is due, its own round of the watchdog: a pass of at most a chunk's tokens or one input,
            // which the context bounds; then the sequences' round, so that neither waits on the other for more than a pass)
            if sched.embeds_waiting() {
                let _timed = rt.watch.round();
                sched.embed_round();
            }
            let round = {
                let _timed = rt.watch.round();
                sched.tick()
            };
            if let Err(err) = round {
                if err.out_of_memory() && !err.sticky() {
                    // (GPU memory another program took: the sequences wait for it and run again, the server goes on and is not failed; `Sched::squeeze`)
                    sched.squeeze(&err);
                    continue;
                }
                eprintln!("glyd: {err}");
                rt.fail(&err.to_string());
                sched.fail(&err);
                if err.sticky() {
                    rt.lost.store(true, Ordering::SeqCst);
                    device_lost(&err);
                    return sleep::Left::Stopped;
                }
            }
        }
    })
}

/// How a sleep on the engine's thread ended (`sleeps`).
enum Slept {
    /// Awake, or it never slept; with the job that woke it, where one did.
    Woke(Option<Job>),
    /// The engine is to be let go.
    Leave(Option<sleep::Answer>),
    Stopped,
}

/// The scheduler's sleep at `level`, nothing running (#451): at `sleep::CACHE` its pools go and the queue is read here until a job wants the engine or the
/// server is told to wake, or to sleep deeper; at `sleep::WEIGHTS` the caller lets the engine go.
fn sleeps<B: ModelStep>(sched: &mut Sched<B>, rt: &crate::runtime::context::Context, wrx: &Receiver<Job>, level: u8, mut out: Option<sleep::Answer>) -> Slept {
    if level >= sleep::WEIGHTS {
        return Slept::Leave(out);
    }
    match sched.rest() {
        Ok(given) => {
            rt.rest.asleep(sleep::CACHE, given, 0);
            eprintln!("glyd: asleep: the KV cache's {} MiB are the GPU's again, the weights stay on it", given >> 20);
            sleep::tell(out.take(), Ok(()));
        }
        Err(err) => {
            // (an engine that does not give its cache back serves on, and says so; it is not asked again for being idle)
            eprintln!("glyd: the server did not sleep: {err}");
            sleep::tell(out.take(), Err((409, err.to_string())));
            if err.sticky() || sched.unmade() {
                rt.fail(&err.to_string());
            }
            return Slept::Woke(None);
        }
    }
    loop {
        let job = match wrx.recv() {
            Err(_) => return Slept::Stopped,
            Ok(Job::Stop) => return Slept::Stopped,
            Ok(Job::Sleep(sleep::SleepJob::Sleep { level, out })) if level >= sleep::WEIGHTS => return Slept::Leave(Some(out)),
            Ok(Job::Sleep(sleep::SleepJob::Sleep { out, .. })) => {
                sleep::tell(Some(out), Ok(()));
                continue;
            }
            Ok(job) => job,
        };
        let t = std::time::Instant::now();
        match sched.wake() {
            Ok(()) => {
                rt.rest.awake(t.elapsed());
                eprintln!("glyd: awake after {:.2} s: the KV cache is made again", t.elapsed().as_secs_f64());
                return match job {
                    Job::Sleep(sleep::SleepJob::Wake { out }) => {
                        sleep::tell(Some(out), Ok(()));
                        Slept::Woke(None)
                    }
                    job => Slept::Woke(Some(job)),
                };
            }
            Err(err) => {
                let why = format!("the server sleeps and could not wake: {err}");
                eprintln!("glyd: {why}");
                rt.rest.failed(&why);
                sleep::refuse(job, &why);
            }
        }
    }
}

// ---- a request by its id: how it stands, and a cancel ---------------------------------------------------------------------------------------------------

/// A completions request by the id its reply carries: its sequences' stop flags, why it was asked to end before its time (a cancel, its client gone), when it began, and when the engine had let go of every
/// sequence of it and how it ended. And the scope of the key it was made with (`key_scope`): its status and its cancel by id answer that key alone, and
/// to any other the id is not there (404, as an id no request has), so one caller can neither end another's request nor learn that its id runs.
pub(crate) struct Track {
    id: String,
    scope: [u8; 32],
    aborts: Vec<Arc<AtomicBool>>,
    cancel: Option<&'static str>,
    began: f64,
    ended: Option<(f64, String)>,
}

/// The ended requests a served model keeps (`Context::tracks`: the requests that run, and the last KEPT that ended, each model's its own).
const KEPT: usize = 64;

fn tracks(rt: &crate::runtime::context::Context) -> std::sync::MutexGuard<'_, std::collections::VecDeque<Track>> {
    rt.tracks.lock().unwrap_or_else(|e| e.into_inner())
}

/// A request begun under `id` by the key of `scope`; false where one of that id runs under it (an id names one request of a key at a time). One that
/// ended under it is forgotten.
fn track_begin(rt: &crate::runtime::context::Context, id: &str, scope: &[u8; 32]) -> bool {
    let mut t = tracks(rt);
    if t.iter().any(|x| x.id == id && x.scope == *scope && x.ended.is_none()) {
        return false;
    }
    t.retain(|x| x.id != id || x.scope != *scope);
    while t.iter().filter(|x| x.ended.is_some()).count() >= KEPT {
        let first = t.iter().position(|x| x.ended.is_some()).expect("an ended request");
        t.remove(first);
    }
    t.push_back(Track { id: id.to_string(), scope: *scope, aborts: Vec::new(), cancel: None, began: crate::monitor::clock(), ended: None });
    afar::named(id);
    true
}

/// A sequence of request `id` (of `scope`'s key) begun: its stop flag, set at once where the request is asked to end already.
fn track_seq(rt: &crate::runtime::context::Context, id: &str, scope: &[u8; 32], abort: &Arc<AtomicBool>) {
    if let Some(x) = tracks(rt).iter_mut().find(|x| x.id == id && x.scope == *scope && x.ended.is_none()) {
        if x.cancel.is_some() {
            abort.store(true, Ordering::Relaxed);
        }
        x.aborts.push(abort.clone());
    }
}

/// Whether request `id` of `scope`'s key was asked to end (`track_cancel`).
fn track_asked(rt: &crate::runtime::context::Context, id: &str, scope: &[u8; 32]) -> bool {
    tracks(rt).iter().any(|x| x.id == id && x.scope == *scope && x.cancel.is_some())
}

/// Request `id` of `scope`'s key asked to end before its time, `why`: every sequence of it stops at its next step (or is skipped where its turn has not
/// come). Its status, or None where no request of that key has the id.
fn track_cancel(rt: &crate::runtime::context::Context, id: &str, scope: &[u8; 32], why: &'static str) -> Option<String> {
    let mut t = tracks(rt);
    let x = t.iter_mut().find(|x| x.id == id && x.scope == *scope)?;
    if x.ended.is_none() {
        x.cancel = x.cancel.or(Some(why));
        for a in &x.aborts {
            a.store(true, Ordering::Relaxed);
        }
    }
    Some(track_json(x))
}

/// A request of `scope`'s key that runs asked to end, `why`, by `rid`: its id as its reply has it, or as its `request_id` gave it (`chatcmpl-` or `cmpl-`
/// before it, or an Ollama request's `ollama-`). How many were.
fn track_cancel_named(rt: &crate::runtime::context::Context, rid: &str, scope: &[u8; 32], why: &'static str) -> usize {
    let named = |x: &Track| x.scope == *scope && (x.id == rid || ["chatcmpl-", "cmpl-", "ollama-"].iter().any(|p| x.id.strip_prefix(p) == Some(rid)));
    cancel_where(rt, why, named).len()
}

/// Every request that runs asked to end, `why`, whichever API it came by (the completions', Messages, Responses, Ollama's: `Tracked`): the status of each it
/// asked (`/abort_request` with no `rid` says how many, `POST /v1/glyd/requests/cancel` their statuses).
fn track_cancel_all(rt: &crate::runtime::context::Context, why: &'static str) -> Vec<String> {
    cancel_where(rt, why, |_| true)
}

/// The requests that run and that `pick` takes asked to end, `why`: each one's status.
fn cancel_where(rt: &crate::runtime::context::Context, why: &'static str, pick: impl Fn(&Track) -> bool) -> Vec<String> {
    let mut said = Vec::new();
    for x in tracks(rt).iter_mut().filter(|x| x.ended.is_none() && pick(x)) {
        x.cancel = x.cancel.or(Some(why));
        for a in &x.aborts {
            a.store(true, Ordering::Relaxed);
        }
        said.push(track_json(x));
    }
    said
}

/// Request `id` (of `scope`'s key) over: the engine has let go of every sequence of it (each choice's thread has seen its end), so what they held is the engine's to use again. `failure`: the error it ended with.
fn track_end(rt: &crate::runtime::context::Context, id: &str, scope: &[u8; 32], failure: Option<&str>) {
    if let Some(x) = tracks(rt).iter_mut().find(|x| x.id == id && x.scope == *scope && x.ended.is_none()) {
        let how = match (failure, x.cancel) {
            (Some(e), _) => format!("failed: {e}"),
            (None, Some(_)) => "cancelled".to_string(),
            (None, None) => "finished".to_string(),
        };
        x.ended = Some((crate::monitor::clock(), how));
        x.aborts.clear();
    }
}

/// A request of the other APIs (Anthropic's, the Responses API, Ollama's) tracked by its id as a completions request is (`track_begin`): its status and its
/// cancel by id, its end said when this is dropped (after the choice's thread has seen the sequence end: the engine has let it go), with the failure it had.
pub(crate) struct Tracked<'a> {
    rt: &'a crate::runtime::context::Context,
    id: String,
    scope: [u8; 32],
    failure: std::cell::RefCell<Option<String>>,
}

impl<'a> Tracked<'a> {
    /// Request `id` begun by the key of the request this thread answers (`scope`): None where a request of that key with the id runs (an id names one
    /// request of a key at a time).
    fn begin(rt: &'a crate::runtime::context::Context, id: &str) -> Option<Tracked<'a>> {
        let scope = scope();
        track_begin(rt, id, &scope).then(|| Tracked { rt, id: id.to_string(), scope, failure: Default::default() })
    }

    /// The request's sequence begun: its stop flag, which a cancel by id sets.
    fn seq(&self, abort: &Arc<AtomicBool>) {
        track_seq(self.rt, &self.id, &self.scope, abort);
    }

    /// Whether the request was asked to end.
    fn asked(&self) -> bool {
        track_asked(self.rt, &self.id, &self.scope)
    }

    fn failed(&self, why: &str) {
        *self.failure.borrow_mut() = Some(why.to_string());
    }

    /// The client went away: the request is said to end for it, and ends.
    fn gone(&self) {
        track_cancel(self.rt, &self.id, &self.scope, "client gone");
    }
}

impl Drop for Tracked<'_> {
    fn drop(&mut self) {
        track_end(self.rt, &self.id, &self.scope, self.failure.borrow().as_deref());
    }
}

/// How request `id` of `scope`'s key stands, or None where no request of that key has the id.
fn track_status(rt: &crate::runtime::context::Context, id: &str, scope: &[u8; 32]) -> Option<String> {
    tracks(rt).iter().find(|x| x.id == id && x.scope == *scope).map(track_json)
}

/// (running, asked to end and not ended yet) of the requests.
fn track_counts(rt: &crate::runtime::context::Context) -> (usize, usize) {
    let t = tracks(rt);
    let running = t.iter().filter(|x| x.ended.is_none() && x.cancel.is_none()).count();
    (running, t.iter().filter(|x| x.ended.is_none() && x.cancel.is_some()).count())
}

/// A request's status: `running`; `cancelling`, asked to end (a cancel, or its client gone) and the engine not done with it yet; `ended`, the engine has let go of it, with how (finished, cancelled, failed: ...).
fn track_json(x: &Track) -> String {
    let state = match (&x.ended, x.cancel) {
        (Some(_), _) => "ended",
        (None, Some(_)) => "cancelling",
        (None, None) => "running",
    };
    let (ended, how) = x.ended.as_ref().map_or(("null".to_string(), "null".to_string()), |(t, h)| (format!("{t:.3}"), jstr(h)));
    format!(
        "{{\"id\":{},\"state\":\"{state}\",\"cancel\":{},\"began\":{:.3},\"ended\":{ended},\"how\":{how}}}",
        jstr(&x.id),
        x.cancel.map_or("null".to_string(), jstr),
        x.began
    )
}

/// The sticky device errors this process's servers ended for (a test's server does not end the process: it says so here).
#[cfg(test)]
static LOST: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The engine's GPU context is lost (`ffi::Error::sticky`): every later step would fail as this one did, so the server does not go on. Its requests have had the error (`Sched::fail`, or the
/// reply's end) and /v1/glyd/info says the server failed; after a moment for those replies to be sent the process ends with `ui::DEVICE_LOST`. The service sees the program gone and starts
/// the model again when it is next asked for, and `glyd serve` alone ends with the error said.
fn device_lost(err: &crate::ffi::Error) {
    eprintln!("glyd: the GPU cannot be used after this error; the server is stopping ({})", err.msg);
    // (written down as a crash, where the command started a record: src/crash.rs)
    crate::crash::fatal(&format!("the GPU's context was lost: {}", err.msg));
    #[cfg(test)]
    LOST.lock().unwrap_or_else(|e| e.into_inner()).push(err.msg.clone());
    #[cfg(not(test))]
    {
        std::thread::sleep(std::time::Duration::from_millis(500));
        std::process::exit(crate::ui::DEVICE_LOST);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::BufReader;

    /// Every field that a completions or a chat request is read for (the names this file's own text looks up in the request, from the first function that reads one to the route's) is one the server
    /// knows: no request that carries them all has it say that a field has no effect. A name that is misspelt is said.
    #[test]
    fn no_field_that_is_read_is_said_to_be_unknown() {
        let all = include_str!("server.rs");
        let from = all.find("fn constraint_spec(").unwrap();
        let end = all.find("fn handle_completion(").unwrap();
        let text = &all[from..end + all[end..].find("\n}\n").unwrap()];
        let word = |t: &str| t.split('"').next().unwrap().to_string();
        let mut read: Vec<String> = ["v.get(\"", "(v, \"", "(&v, \""].iter().flat_map(|w| text.split(w).skip(1).map(word)).collect();
        // (names looked up in turn: a list of them, or of them and where each goes)
        for l in text.lines().map(str::trim) {
            if let Some(names) = l.strip_prefix("for k in [").and_then(|l| l.split(']').next()) {
                read.extend(names.split('"').skip(1).step_by(2).map(str::to_string));
            }
            read.extend(l.strip_prefix("(\"").filter(|l| l.contains("\", &")).map(word));
        }
        read.sort();
        read.dedup();
        for k in ["prompt", "messages", "logit_bias", "prompt_logprobs", "mirostat_tau", "guided_json", "presence_penalty"] {
            assert!(read.iter().any(|r| r == k), "{k} is not among the names found: {read:?}");
        }
        let request = |names: &[String]| Value::Object(names.iter().map(|k| (k.clone(), Value::Null)).collect());
        assert_eq!(unknown(&request(&read)).collect::<Vec<_>>(), Vec::<&String>::new());
        assert_eq!(unknown(&request(&["promt".to_string(), "prompt".to_string()])).collect::<Vec<_>>(), ["promt"]);
    }

    /// A listener on `host` at the port of a server `start` makes, for the tests that need one port on two addresses (a relay beside the real server): the
    /// server binds port 0 itself and says its address, and where `host` at that port is another's, the server is started again on another port; a port
    /// number is never let go and bound again. `between` runs between the server's start and the listener's bind (a test's forced clash). (the server's
    /// address, what `start` keeps, the listener, the starts it took)
    pub(crate) fn beside<T>(
        host: &str,
        mut start: impl FnMut() -> (std::net::SocketAddr, T),
        mut between: impl FnMut(u16),
    ) -> (std::net::SocketAddr, T, std::net::TcpListener, usize) {
        for n in 1..=50 {
            let (addr, keep) = start();
            between(addr.port());
            match std::net::TcpListener::bind((host, addr.port())) {
                Ok(l) => return (addr, keep, l, n),
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => continue,
                Err(e) => panic!("{host}:{}: {e}", addr.port()),
            }
        }
        panic!("{host}: no port beside a server was free in 50 starts")
    }

    /// The first call of a `between` for `beside` that takes `host` at the port given and holds it, on a thread of its own as another program would: the
    /// clash a test forces. The ports taken are kept in `held` (so that they stay taken).
    pub(crate) fn clash_once<'a>(host: &'static str, held: &'a std::sync::Mutex<Vec<std::net::TcpListener>>) -> impl FnMut(u16) + 'a {
        let mut first = true;
        move |port| {
            if std::mem::take(&mut first) {
                // (taken already by another program: the clash is there without this one)
                if let Ok(l) = std::thread::spawn(move || std::net::TcpListener::bind((host, port))).join().unwrap() {
                    held.lock().unwrap().push(l);
                }
            }
        }
    }

    /// `beside` with a clash forced (a thread takes the port between the server's start and the listener's bind): the server is started again on
    /// another port and the listener takes that one; the port another holds stays its own.
    #[test]
    fn a_port_taken_beside_a_server_starts_it_again_on_another() {
        // (another family where there is one, else another loopback address where the system has them)
        let (server, host) = if std::net::TcpListener::bind("[::1]:0").is_ok() {
            ("[::1]:0", "127.0.0.1")
        } else if cfg!(target_os = "linux") {
            ("127.0.0.1:0", "127.0.0.2")
        } else {
            return eprintln!("no second loopback address here: not run");
        };
        let held = std::sync::Mutex::new(Vec::new());
        let (addr, _keep, l, starts) = beside(
            host,
            || {
                let l = std::net::TcpListener::bind(server).unwrap();
                (l.local_addr().unwrap(), l)
            },
            clash_once(host, &held),
        );
        assert!(starts >= 2, "the clash was met and the server started again");
        let taken: Vec<u16> = held.lock().unwrap().iter().map(|h| h.local_addr().unwrap().port()).collect();
        assert!(!taken.contains(&addr.port()) && l.local_addr().unwrap().port() == addr.port());
    }

    #[test]
    fn json_strings() {
        assert_eq!(jstr("a\"b\\c\nd\u{1}é"), "\"a\\\"b\\\\c\\nd\\u0001é\"");
    }

    /// The LoRA adapters a server serves (src/lora.rs): each listed after the model as vLLM lists its adapters (`parent` the model, `root` its directory),
    /// and named in /v1/glyd/info with its rank, scale and whether a request that names none runs with it; with none served, none listed.
    #[test]
    fn adapters_are_listed_as_vllm_lists_them() {
        let rt = crate::runtime::context::Context::new();
        assert!(adapter_cards(&rt, "m").is_empty());
        assert_eq!(adapters_info(&rt), Value::Array(Vec::new()));
        let served = |name: &str| crate::lora::Served {
            name: name.into(),
            source: format!("org/{name}"),
            dir: format!("/cache/{name}"),
            rank: 16,
            alpha: 32.0,
            rslora: false,
            scale: 2.0,
            modules: 7,
            targets: vec!["q_proj".into(), "v_proj".into()],
            bytes: 1024,
            k: 0,
            version: 1,
        };
        let _ = rt.adapters.set(crate::lora::Set { list: vec![served("sql"), served("fr")], default: 2 });
        // (a variant served by its name: its adapter is the model listed, not a second card)
        assert_eq!(adapter_cards(&rt, "fr").len(), 1);
        let cards: Vec<Value> = adapter_cards(&rt, "m").iter().map(|c| json::parse(c).unwrap()).collect();
        assert_eq!(cards.len(), 2);
        let card = |i: usize, k: &str| at(&cards[i], &[k]).as_str().map(str::to_string);
        assert_eq!(
            (card(0, "id"), card(0, "parent"), card(0, "root"), card(0, "object"), card(1, "id")),
            (Some("sql".into()), Some("m".into()), Some("/cache/sql".into()), Some("model".into()), Some("fr".into()))
        );
        let info = adapters_info(&rt);
        assert_eq!((at(&info, &["0", "name"]).as_str(), at(&info, &["0", "source"]).as_str()), (Some("sql"), Some("org/sql")));
        assert_eq!((at(&info, &["0", "default"]), at(&info, &["1", "default"])), (&Value::Bool(false), &Value::Bool(true)));
        assert_eq!(json::to_compact(at(&info, &["1", "target_modules"])), r#"["q_proj","v_proj"]"#);
        assert_eq!((f64_of(at(&info, &["0", "rank"])), f64_of(at(&info, &["0", "scale"]))), (16.0, 2.0));
    }

    /// A reply's `model` names the LoRA adapter its request ran with on every API, as chat's and completions' did: Anthropic's Messages, the Responses API and
    /// Ollama's chat and generate named the model served though the adapter ran (the audit of 2026-12-09). A request that names no adapter is named as before.
    #[test]
    fn every_api_names_the_adapter_a_request_ran_with() {
        let rt = crate::runtime::context::Context::new();
        let served = crate::lora::Served {
            name: "phish".into(),
            source: "org/phish".into(),
            dir: "/cache/phish".into(),
            rank: 8,
            alpha: 16.0,
            rslora: false,
            scale: 2.0,
            modules: 4,
            targets: vec!["q_proj".into()],
            bytes: 1024,
            k: 0,
            version: 1,
        };
        let _ = rt.adapters.set(crate::lora::Set { list: vec![served], default: 0 });
        let mut f = Fake::new(64, 32);
        f.adapters = 1;
        let addr = serve_fake_in(f, Some(&qwen3_template()), 2, false, None, &[], rt);
        for (path, q) in [
            ("/v1/completions", r#"{"model":"M","prompt":"w1 w2 w3","max_tokens":4,"temperature":0}"#),
            ("/v1/chat/completions", r#"{"model":"M","messages":[{"role":"user","content":"w1 w2"}],"max_tokens":4,"temperature":0}"#),
            ("/v1/messages", r#"{"model":"M","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"w1 w2"}]}"#),
            ("/v1/responses", r#"{"model":"M","input":"w1 w2","max_output_tokens":4,"temperature":0}"#),
            ("/api/chat", r#"{"model":"M","stream":false,"options":{"temperature":0,"num_predict":4},"messages":[{"role":"user","content":"w1 w2"}]}"#),
            ("/api/generate", r#"{"model":"M","stream":false,"options":{"temperature":0,"num_predict":4},"prompt":"w1 w2"}"#),
        ] {
            let named = |model: &str| {
                let (st, b) = call(addr, path, &q.replace("\"M\"", &jstr(model)));
                assert_eq!(st, 200, "{path} {model}: {b}");
                at(&json::parse(&b).unwrap(), &["model"]).as_str().unwrap_or_else(|| panic!("{path}: {b}")).to_string()
            };
            assert_eq!(named("phish"), "phish", "{path}");
            let base = named("other");
            assert!(base.starts_with("fake"), "{path}: {base}");
        }
    }

    fn get(addr: std::net::SocketAddr, path: &str, auth: Option<&str>) -> String {
        let mut c = TcpStream::connect(addr).unwrap();
        let a = auth.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
        c.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n{a}\r\n").as_bytes()).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        out
    }

    /// #142: the cache's events (src/kv_events.rs): not found while the operator has not turned them on; on, the batches after `after` (the first: the cache cleared),
    /// the newest's number, and only with the server's key where it has one.
    #[test]
    fn the_cache_events_are_the_operators_alone() {
        let body = |t: &str| json::parse(t.split_once("\r\n\r\n").map_or(t, |x| x.1)).unwrap();
        let status = |t: &str| t.split(' ').nth(1).and_then(|c| c.parse::<u16>().ok()).unwrap_or(0);
        let off = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], crate::runtime::context::Context::new());
        let t = get(off, "/v1/glyd/kv/events", None);
        assert!(status(&t) == 404 && t.contains("GLYD_ENGINE_KV_EVENTS=1"), "{t}");
        let rt = crate::runtime::context::Context::with_kv_events();
        let on = serve_fake_in(Fake::new(64, 32), None, 2, false, Some("k"), &[], rt.clone());
        assert_eq!(status(&get(on, "/v1/glyd/kv/events", None)), 401);
        let v = body(&get(on, "/v1/glyd/kv/events?after=0", Some("k")));
        assert_eq!((f64_of(at(&v, &["next"])), at(&v, &["batches", "0", "events", "0", "type"]).as_str()), (1.0, Some("cleared")));
        rt.kv_events.as_ref().unwrap().push(vec![crate::kv_events::Event::Removed { blocks: vec![5], medium: crate::kv_events::Medium::Gpu }]);
        let v = body(&get(on, "/v1/glyd/kv/events?after=1&wait=1", Some("k")));
        assert_eq!((f64_of(at(&v, &["next"])), f64_of(at(&v, &["batches", "0", "seq"])), at(&v, &["gap"]).as_bool()), (2.0, 2.0, Some(false)));
    }

    #[test]
    fn the_api_key_guards_the_api_and_not_the_page() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen("127.0.0.1:0", "m", 4096, Some("secret".to_string()), false, tx).unwrap();
        assert!(get(addr, "/v1/models", None).starts_with("HTTP/1.1 401"));
        assert!(get(addr, "/v1/models", Some("wrong")).starts_with("HTTP/1.1 401"));
        let ok = get(addr, "/v1/models", Some("secret"));
        assert!(ok.starts_with("HTTP/1.1 200") && ok.contains("\"max_model_len\":4096"), "{ok}");
        assert!(get(addr, "/health", None).starts_with("HTTP/1.1 200"));
        assert!(get(addr, "/", None).starts_with("HTTP/1.1 200"));
        assert!(get(addr, "/nothing", None).starts_with("HTTP/1.1 404"));
        // no key set: the API is open
        let (tx2, _rx2) = std::sync::mpsc::channel();
        let open = listen("127.0.0.1:0", "m", 4096, None, false, tx2).unwrap();
        assert!(get(open, "/v1/models", None).starts_with("HTTP/1.1 200"));
    }

    /// The built-in chat page (#163) runs the HTML a model writes in a frame sandboxed to its scripts alone (no same origin: neither this page, its storage
    /// nor the server), with no network of its own, draws a finished flowchart, and reads its live figures from `/v1/glyd/status`, which every server answers
    /// now (not only one given a page): loading while the model loads, then the requests running and waiting, the tokens written a second and two minutes of
    /// each number. The key guards it as it guards the rest of /v1.
    #[test]
    fn the_built_in_page_runs_html_sandboxed_and_every_server_says_its_live_figures() {
        assert!(PAGE.contains("frame.setAttribute('sandbox', 'allow-scripts');") && !PAGE.contains("allow-same-origin"), "the preview: scripts alone");
        assert!(PAGE.contains("connect-src \\'none\\'") && PAGE.contains("glydPreviewError"), "the preview: no network, its errors said under it");
        assert!(PAGE.contains("function flowchart(src)") && PAGE.contains("fetch('/v1/glyd/status'"), "diagrams and the live figures");
        let (tx, _rx) = std::sync::mpsc::channel();
        let loading = Arc::new(AtomicBool::new(true));
        let addr = listen_with_life("127.0.0.1:0", "m", 4096, Some("k".into()), true, tx, loading.clone(), Arc::default()).unwrap();
        assert_eq!(ask(addr, "GET", "/v1/glyd/status", &[]).0, 401);
        let read = || {
            let (st, _, text) = ask(addr, "GET", "/v1/glyd/status", &[("Authorization", "Bearer k")]);
            assert_eq!(st, 200, "{text}");
            json::parse(&text).unwrap()
        };
        assert_eq!(at(&read(), &["engine", "state"]).as_str(), Some("loading"));
        loading.store(false, Ordering::Relaxed);
        let v = read();
        assert!(matches!(at(&v, &["engine", "state"]).as_str(), Some("idle" | "writing")), "{v:?}");
        assert_eq!(at(&v, &["model"]).as_str(), Some("m"));
        for k in ["running", "waiting", "live_tok_s"] {
            assert!(matches!(at(&v, &[k]), Value::Number(_)), "{k}: {v:?}");
        }
        for k in ["tok_s", "gpu_load", "vram_used", "cpu", "ram_used"] {
            assert!(at(&v, &["history", k]).as_array().is_some(), "{k}: {v:?}");
        }
    }

    /// A server that listens while its model loads: /health is 503 `loading` until the flag is cleared, then 200 `ok`; the model list answers throughout, and the key still guards /v1/health only.
    #[test]
    fn health_says_loading_until_the_model_can_serve() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let loading = Arc::new(AtomicBool::new(true));
        let addr = listen_loading("127.0.0.1:0", "m", 4096, Some("secret".to_string()), false, tx, loading.clone()).unwrap();
        let h = get(addr, "/health", None);
        assert!(h.starts_with("HTTP/1.1 503 Service Unavailable") && h.ends_with("{\"status\":\"loading\"}"), "{h}");
        assert!(get(addr, "/v1/health", None).starts_with("HTTP/1.1 401"));
        assert!(get(addr, "/v1/health", Some("secret")).starts_with("HTTP/1.1 503"));
        assert!(get(addr, "/v1/models", Some("secret")).starts_with("HTTP/1.1 200"), "the model list is not changed");
        // (KServe's: live while it loads, ready not; a false is 400, the body empty)
        assert!(get(addr, "/v2/health/live", None).starts_with("HTTP/1.1 200"));
        assert!(get(addr, "/v2/health/ready", None).starts_with("HTTP/1.1 400"));
        loading.store(false, Ordering::Relaxed);
        let h = get(addr, "/health", None);
        assert!(h.starts_with("HTTP/1.1 200 OK") && h.ends_with("{\"status\":\"ok\"}"), "{h}");
        let r = get(addr, "/v2/health/ready", None);
        assert!(r.starts_with("HTTP/1.1 200") && r.ends_with("\r\n\r\n"), "{r}");
        let m = get(addr, "/v2", None);
        assert!(
            m.starts_with("HTTP/1.1 200") && m.ends_with(&format!("{{\"name\":\"glyd\",\"version\":\"{}\",\"extensions\":[]}}", env!("CARGO_PKG_VERSION"))),
            "{m}"
        );
        assert!(get(addr, "/v1/health", Some("secret")).starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn the_json_rule_of_a_request() {
        let v = |t: &str| json::parse(t).unwrap();
        assert!(json_rule(&v(r#"{"response_format":{"type":"json_object"}}"#)).unwrap().starts_with("Reply with one JSON object"));
        assert!(json_rule(&v(r#"{"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}}}"#))
            .unwrap()
            .ends_with(r#"schema: {"type":"object"}"#));
        assert_eq!(json_rule(&v(r#"{"response_format":{"type":"text"}}"#)), None);
    }

    /// The forms of a reply a request asks for, as OpenAI's and vLLM's names give them.
    #[test]
    fn the_forms_of_a_reply_a_request_asks_for() {
        let spec = |t: &str| constraint_spec(&json::parse(t).unwrap());
        assert_eq!(spec(r#"{"messages":[]}"#), Ok(None));
        assert_eq!(spec(r#"{"response_format":{"type":"text"}}"#), Ok(None));
        assert_eq!(spec(r#"{"response_format":null,"guided_json":null}"#), Ok(None));
        assert_eq!(spec(r#"{"response_format":{"type":"json_object"}}"#), Ok(Some(Spec::JsonObject)));
        let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#;
        let want = Ok(Some(Spec::JsonSchema(schema.to_string())));
        assert_eq!(spec(&format!(r#"{{"response_format":{{"type":"json_schema","json_schema":{{"name":"x","strict":true,"schema":{schema}}}}}}}"#)), want);
        assert_eq!(spec(&format!(r#"{{"response_format":{{"type":"json_schema","json_schema":{{"name":"x","schema":{schema}}}}}}}"#)), want);
        assert_eq!(spec(&format!(r#"{{"guided_json":{schema}}}"#)), want);
        assert_eq!(spec(&format!(r#"{{"structured_outputs":{{"json":{schema}}}}}"#)), want);
        assert_eq!(spec(r#"{"guided_json":"{\"type\":\"object\"}"}"#), Ok(Some(Spec::JsonSchema(r#"{"type":"object"}"#.to_string()))));
        assert_eq!(spec(r#"{"guided_regex":"[0-9]+"}"#), Ok(Some(Spec::Regex("[0-9]+".to_string()))));
        assert_eq!(spec(r#"{"structured_outputs":{"regex":"a+"}}"#), Ok(Some(Spec::Regex("a+".to_string()))));
        assert_eq!(spec(r#"{"guided_choice":["yes","no"]}"#), Ok(Some(Spec::Choice(vec!["yes".to_string(), "no".to_string()]))));
        assert_eq!(spec(r#"{"guided_grammar":"start: \"a\""}"#), Ok(Some(Spec::Grammar("start: \"a\"".to_string()))));
        // (#572: llama.cpp's `grammar` is GBNF; vLLM's grammar fields are where it is written as GBNF)
        assert_eq!(spec(r#"{"grammar":"root ::= \"a\""}"#), Ok(Some(Spec::Gbnf("root ::= \"a\"".to_string()))));
        assert_eq!(spec(r#"{"guided_grammar":"root ::= \"a\""}"#), Ok(Some(Spec::Gbnf("root ::= \"a\"".to_string()))));
        assert_eq!(spec(r#"{"structured_outputs":{"grammar":"root ::= \"a\""}}"#), Ok(Some(Spec::Gbnf("root ::= \"a\"".to_string()))));
        assert_eq!(spec(r#"{"structured_outputs":{"json_object":true,"disable_fallback":true}}"#), Ok(Some(Spec::JsonObject)));
        // (vLLM's grammar options for JSON: compact, closed; not for a regular expression)
        let schema_with = |t: &str, has: &str| matches!(spec(t), Ok(Some(Spec::JsonSchema(s))) if s.contains(has));
        assert!(schema_with(r#"{"structured_outputs":{"json_object":true,"disable_any_whitespace":true}}"#, r#""x-guidance":{"whitespace_flexible":false}"#));
        assert_eq!(
            spec(r#"{"response_format":{"type":"json_object"},"structured_outputs":{"disable_additional_properties":true}}"#),
            Ok(Some(Spec::JsonObject))
        );
        assert!(schema_with(
            r#"{"guided_json":{"properties":{"a":{}}},"structured_outputs":{"disable_additional_properties":true}}"#,
            r#""additionalProperties":false"#
        ));
        assert_eq!(spec(r#"{"structured_outputs":{"regex":"a+","disable_any_whitespace":true}}"#), Ok(Some(Spec::Regex("a+".to_string()))));
        assert!(spec(r#"{"structured_outputs":{"regex":"a+","enable_in_reasoning":"yes"}}"#)
            .unwrap_err()
            .contains("enable_in_reasoning must be true or false"));
        // what is wrong is said
        let bad = |t: &str| spec(t).unwrap_err();
        assert!(bad(r#"{"response_format":{"type":"json_schema"}}"#).contains("json_schema.schema"));
        assert!(bad(r#"{"response_format":{"type":"xml"}}"#).contains("xml"));
        assert!(bad(r#"{"guided_choice":[]}"#).contains("guided_choice"));
        assert!(bad(r#"{"guided_choice":[1]}"#).contains("list of strings"));
        assert!(bad(r#"{"guided_json":5}"#).contains("guided_json"));
        assert!(bad(r#"{"guided_regex":5}"#).contains("string"));
        assert!(bad(r#"{"structured_outputs":{"nonsense":1}}"#).contains("structured_outputs.nonsense"));
        assert!(bad(r#"{"guided_regex":"a","guided_choice":["b"]}"#).contains("one form"));
        // the grammars are done, and what is wrong with one is said
        let u = |t: &str| unsupported(&json::parse(t).unwrap());
        for t in [r#"{"response_format":{"type":"json_object"}}"#, r#"{"guided_json":{}}"#, r#"{"structured_outputs":{"regex":"a"}}"#] {
            assert_eq!(u(t), None, "{t}");
        }
        assert!(u(r#"{"guided_choice":[]}"#).unwrap().contains("guided_choice"));
        assert!(u(r#"{"guided_whitespace_pattern":"x"}"#).is_some());
        // (the prompt says what the reply is to be)
        let r = |t: &str| json_rule(&json::parse(t).unwrap());
        assert!(r(&format!(r#"{{"guided_json":{schema}}}"#)).unwrap().ends_with(schema));
        assert_eq!(r(r#"{"guided_regex":"a"}"#), None);
    }

    /// A request's word on its pages (`mm_processor_kwargs`): `fine_route` is read where the model reads pages by two routes; `false` asked of one with a
    /// single route is what it does already; any other model, another key, another kind of value are refused in words.
    #[test]
    fn a_requests_route_of_its_pages() {
        let two = crate::vision::Prep::of_pages(true);
        let one = crate::vision::Prep::of_pages(false);
        let of = |t: &str, p: Option<&crate::vision::Prep>| route_of(&json::parse(t).unwrap(), p);
        for p in [None, Some(&two), Some(&one)] {
            for t in ["{}", r#"{"mm_processor_kwargs":null}"#, r#"{"mm_processor_kwargs":{}}"#, r#"{"mm_processor_kwargs":{"fine_route":null}}"#] {
                assert_eq!(of(t, p), Ok(None), "{t}");
            }
        }
        let (yes, no) = (r#"{"mm_processor_kwargs":{"fine_route":true}}"#, r#"{"mm_processor_kwargs":{"fine_route":false}}"#);
        assert_eq!((of(yes, Some(&two)), of(no, Some(&two)), of(no, Some(&one))), (Ok(Some(true)), Ok(Some(false)), Ok(Some(false))));
        assert!([of(yes, Some(&one)), of(yes, None), of(no, None)].iter().all(|r| r.as_ref().is_err_and(|e| e.contains("two routes"))));
        for (t, why) in [
            (r#"{"mm_processor_kwargs":[]}"#, "must be an object"),
            (r#"{"mm_processor_kwargs":{"fine_route":1}}"#, "must be true or false"),
            (r#"{"mm_processor_kwargs":{"max_pixels":4}}"#, "max_pixels is not supported"),
        ] {
            assert!(of(t, Some(&two)).is_err_and(|e| e.contains(why)), "{t}");
        }
    }

    #[test]
    fn what_is_not_done_is_said() {
        let u = |t: &str| unsupported(&json::parse(t).unwrap());
        assert_eq!(u(r#"{"messages":[]}"#), None);
        assert_eq!(u(r#"{"n":1,"logprobs":false,"tools":[],"response_format":{"type":"text"},"logit_bias":{}}"#), None);
        assert_eq!(u(r#"{"n":2}"#), None); // (several choices are done: see `several_choices_from_one_prompt`)
        assert_eq!(u(r#"{"tools":[{"type":"function"}]}"#), None); // (tools are done: see `tool_calls_through_the_api`; `invalid` says what is wrong in them)
        assert_eq!(u(r#"{"response_format":{"type":"json_object"}}"#), None); // (grammars are done: see `the_forms_of_a_reply_a_request_asks_for`)
                                                                              // (log-probabilities are done: see `log_probabilities_through_the_api`)
        assert_eq!(u(r#"{"logprobs":true}"#), None);
        // (a logit bias is done now: see `logit_bias_as_vllm_takes_it`)
        assert_eq!(u(r#"{"logit_bias":{"50256":-100}}"#), None);
    }

    /// vLLM's logit_bias: the keys are token ids as strings, a value is held to -100..100 (clamped, not refused), an id must be in the vocabulary, a later key of the same id wins; what is not a number or an id is refused in words.
    #[test]
    fn logit_bias_as_vllm_takes_it() {
        let bias = |t: &str, vocab: usize| logit_bias_of(&json::parse(t).unwrap(), vocab);
        assert_eq!(bias(r#"{"logit_bias":{"15":5,"7":-250,"3":1e3,"+9":0.5}}"#, 100).unwrap(), vec![(15, 5.0), (7, -100.0), (3, 100.0), (9, 0.5)]);
        assert_eq!(bias(r#"{"logit_bias":{"15":5,"+15":-5}}"#, 100).unwrap(), vec![(15, -5.0)]);
        assert_eq!(bias(r#"{"logit_bias":null}"#, 100).unwrap(), vec![]);
        assert_eq!(bias(r#"{}"#, 100).unwrap(), vec![]);
        assert_eq!(bias(r#"{"logit_bias":{}}"#, 100).unwrap(), vec![]);
        let e = |t: &str| bias(t, 100).unwrap_err();
        assert!(e(r#"{"logit_bias":{"abc":1}}"#).contains("cannot be converted to integer token IDs") && e(r#"{"logit_bias":{"abc":1}}"#).contains("abc"));
        assert!(e(r#"{"logit_bias":{"100":1}}"#).contains("out-of-vocab") && e(r#"{"logit_bias":{"100":1}}"#).contains("Vocabulary size: 100"));
        assert!(e(r#"{"logit_bias":{"-1":1}}"#).contains("out-of-vocab"));
        assert!(e(r#"{"logit_bias":{"5":"x"}}"#).contains("logit_bias"));
        assert!(e(r#"{"logit_bias":[1,2]}"#).contains("logit_bias"));
        // the request carries it as the sampler wants it, and `invalid` says what is wrong before any work is done
        let v = json::parse(r#"{"logit_bias":{"15":5,"7":-250}}"#).unwrap();
        assert_eq!(request_of(&v, 4096, &Params::default()).params.logit_bias, vec![(15, 5.0), (7, -100.0)]);
        assert_eq!(invalid(&v, true, 100), None);
        assert!(invalid(&json::parse(r#"{"logit_bias":{"500":5}}"#).unwrap(), true, 100).unwrap().contains("out-of-vocab"));
    }

    /// Served by priority (`--scheduling-policy priority`), a request's `priority` is read where vLLM reads it, on the completions, chat and Responses APIs (an
    /// integer of vLLM's size, int32: the lower is served first), and the reply is the one the request has without it; a value that is not such an integer is
    /// refused in words.
    #[test]
    fn by_priority_a_requests_priority_is_read_on_each_api() {
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { priority: true, ..Default::default() }).unwrap();
        let addr = serve_fake_in(Fake::new(64, 32), Some(&qwen3_template()), 2, false, None, &[], rt);
        let said = |path: &str, body: String| -> String {
            let (st, b) = call(addr, path, &body);
            assert_eq!(st, 200, "{path}: {b}");
            let d = json::parse(&b).unwrap();
            let text = match path {
                "/v1/completions" => at(&d, &["choices", "0", "text"]).as_str(),
                "/v1/chat/completions" => at(&d, &["choices", "0", "message", "content"]).as_str(),
                "/v1/messages" => at(&d, &["content", "0", "text"]).as_str(),
                "/api/chat" => at(&d, &["message", "content"]).as_str(),
                _ => d.get("output").and_then(Value::as_array).unwrap().iter().find_map(|i| i.get("content")?.as_array()?.first()?.get("text")?.as_str()),
            };
            text.unwrap_or_else(|| panic!("{b}")).to_string()
        };
        for (path, q) in [
            ("/v1/completions", r#"{"prompt":"w1 w2 w3","max_tokens":6,"temperature":0P}"#),
            ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"w1 w2"}],"max_tokens":6,"temperature":0P}"#),
            ("/v1/responses", r#"{"input":"w1 w2","max_output_tokens":6,"temperature":0P}"#),
            // (#579: the Messages API and Ollama's too, which have no such field: the server's own, read as vLLM's)
            ("/v1/messages", r#"{"model":"m","max_tokens":6,"temperature":0,"messages":[{"role":"user","content":"w1 w2"}]P}"#),
            ("/api/chat", r#"{"model":"m","stream":false,"options":{"temperature":0,"num_predict":6},"messages":[{"role":"user","content":"w1 w2"}]P}"#),
        ] {
            let plain = said(path, q.replace('P', ""));
            assert!(!plain.is_empty());
            assert_eq!(said(path, q.replace('P', ",\"priority\":-7")), plain, "{path}");
            for (bad, want) in [(",\"priority\":\"high\"", "priority must be an integer"), (",\"priority\":3000000000", "from -2147483648 to 2147483647")] {
                let (st, b) = call(addr, path, &q.replace('P', bad));
                assert!(st == 400 && b.contains(want), "{path} {bad}: {st} {b}");
            }
        }
    }

    /// #579: the priorities an API key may name (`--key-policy`): one outside its key's range is refused 400 in words, one inside it is served, and a request that
    /// names none runs at 0 brought into the range (the metrics' class says which); a key the policy does not name has the rest's rule (`*`).
    #[test]
    fn an_api_key_names_only_the_priorities_its_rule_lets_it() {
        let alpha = format!("{:016x}", crate::ops::key_id("alpha"));
        let policy =
            crate::ops::KeyPolicy::parse(&format!(r#"{{"sha256:{alpha}": {{"priority": [-5, 5], "weight": 2}}, "*": {{"priority": [10, 20]}}}}"#)).unwrap();
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { priority: true, keys: Some(policy), ..Default::default() }).unwrap();
        let addr = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], rt.clone());
        let post = |key: &str, extra: &str| -> (u16, String) {
            let body = format!(r#"{{"prompt":"w1 w2","max_tokens":3,"temperature":0{extra}}}"#);
            let mut c = TcpStream::connect(addr).unwrap();
            let head = format!(
                "POST /v1/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            c.write_all(head.as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            let (h, b) = out.split_once("\r\n\r\n").unwrap();
            (h.split_whitespace().nth(1).unwrap().parse().unwrap(), b.to_string())
        };
        let (st, b) = post("alpha", r#","priority":7"#);
        assert!(st == 400 && b.contains("priority 7 is outside the range this API key may use, -5 to 5"), "{st} {b}");
        assert_eq!(post("alpha", r#","priority":-5"#).0, 200);
        assert_eq!(post("beta", "").0, 200);
        let (st, b) = post("beta", r#","priority":3"#);
        assert!(st == 400 && b.contains("10 to 20"), "{st} {b}");
        let metrics = ask(addr, "GET", "/metrics", &[]).2;
        for class in ["{priority=\"-5\",key=\"sha256:", "{priority=\"10\",key=\"other\"} 1"] {
            assert!(metrics.lines().any(|l| l.starts_with("glyd_sequences_admitted_total") && l.contains(class)), "{class}: {metrics}");
        }
    }

    /// #863: GPU memory another program takes while the model is idle is read all the same (the server's loop waits a second at most for a job and reads
    /// what other programs hold between, `Sched::read_idle`): it is in `memory.pressure` (and `glyd ps`) within two seconds, with no request. Before, the loop
    /// waited for a job with no end and nothing was read until the next request.
    #[test]
    fn memory_taken_while_the_model_is_idle_is_in_the_pressure_within_two_seconds() {
        let rt = crate::runtime::context::Context::new();
        let others = Arc::new(std::sync::atomic::AtomicU64::new(700 << 20));
        let mut f = Fake::new(64, 32);
        f.others = Some(others.clone());
        let _addr = serve_fake_in(f, None, 2, false, None, &[], rt.clone());
        let within = |ok: &dyn Fn(&crate::runtime::context::Pressure) -> bool| {
            let t = std::time::Instant::now();
            // (two seconds, and a little for a busy machine's threads)
            while t.elapsed() < std::time::Duration::from_millis(2500) {
                if ok(&rt.pressure()) {
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            false
        };
        // (no request has come: the first reading is what other programs hold when serving begins)
        assert!(within(&|p| p.base == Some(700 << 20) && p.measured_at.is_some()), "{:?}", rt.pressure());
        others.store((700 << 20) + (3 << 30), Relaxed);
        assert!(within(&|p| p.taken == 3 << 30 && p.since.is_some()), "{:?}", rt.pressure());
        assert!(rt.pressure().words().unwrap().starts_with("GPU memory taken by another process: 3072 MiB since"), "{:?}", rt.pressure().words());
        // (and given back while still idle)
        others.store(700 << 20, Relaxed);
        assert!(within(&|p| p.taken == 0 && p.since.is_none()), "{:?}", rt.pressure());
    }

    /// P5e: the prompt tokens a completion found in the cache are in its usage as OpenAI's API has them (`prompt_tokens_details.cached_tokens`, among `prompt_tokens`), whole
    /// and streamed, for a request with a cache scope of its own (`cache_salt`); the first time a prompt is seen in a scope there are none and the usage is as it was. A scope
    /// finds nothing of another's. A request with no scope is served from the cache and told nothing of it.
    #[test]
    fn the_usage_counts_the_prompt_tokens_found_in_the_cache() {
        let rt = crate::runtime::context::Context::new();
        let addr = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], rt.clone());
        let q = |stream: bool, salt: &str| {
            format!(
                r#"{{"model":"m","max_tokens":20,"temperature":0,"stream":{stream},"stream_options":{}{salt},"messages":[{{"role":"user","content":"LONG"}}]}}"#,
                if stream { r#"{"include_usage":true}"# } else { "null" }
            )
            .replace("LONG", "the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills")
        };
        let found = |body: &str| -> Option<u64> {
            at(&json::parse(body).unwrap(), &["usage"]).get("prompt_tokens_details").map(|d| at(d, &["cached_tokens"]).as_u64().unwrap())
        };
        // (the server's own count of the prompt tokens found, which /stats and /metrics do not tell either: null, and no such metric)
        let hits = || rt.sched[1].load(Ordering::Relaxed);
        // no scope, twice: the second is served from the cache (the server's own count says so) and its usage does not say it
        let (st, first) = call(addr, "/v1/chat/completions", &q(false, ""));
        assert_eq!(st, 200, "{first}");
        let prompt = at(&json::parse(&first).unwrap(), &["usage", "prompt_tokens"]).as_u64().unwrap();
        let again = call(addr, "/v1/chat/completions", &q(false, "")).1;
        assert!(hits() >= 32 && found(&first).is_none() && found(&again).is_none(), "{again}");
        let stats = get(addr, "/stats", None);
        assert!(
            stats.contains("\"prefix_hit_tokens\":null,\"prefix_hit_rate_percent\":null")
                && stats.contains("\"prefix_window_lost\":null,\"prefix_window_lost_tokens\":null")
                && !get(addr, "/metrics", None).contains("glyd_prefix_cache_"),
            "{stats}"
        );
        // a scope: nothing of the requests with none; then its own
        let a = r#","cache_salt":"tenant-a""#;
        let before = hits();
        let first = call(addr, "/v1/chat/completions", &q(false, a)).1;
        assert!(found(&first).is_none() && hits() == before, "{first}");
        let again = call(addr, "/v1/chat/completions", &q(false, a)).1;
        let n = found(&again).expect("cached tokens");
        assert!(
            at(&json::parse(&again).unwrap(), &["usage", "prompt_tokens"]).as_u64() == Some(prompt) && n >= 32 && n < prompt && n % crate::kv::PAGE as u64 == 0,
            "{n} of {prompt}"
        );
        // another scope finds nothing of it
        assert!(found(&call(addr, "/v1/chat/completions", &q(false, r#","cache_salt":"tenant-b""#)).1).is_none());
        // streamed, with the usage asked for: the last chunk's
        let (st, body) = call(addr, "/v1/chat/completions", &q(true, a));
        assert_eq!(st, 200, "{body}");
        let last = body.lines().filter_map(|l| l.strip_prefix("data: ")).rfind(|d| d.contains("\"usage\":{")).expect("a chunk with the usage");
        assert_eq!(found(last), Some(n), "{body}");
    }

    /// A request that a line puts into a scope is told what it found of what that scope left, with no word of it in its body; a `cache_salt` in the body parts the scope, and is not the one of a request
    /// outside. Without the line, with one that proves nothing, or with two, a request is as any other.
    #[test]
    fn a_request_put_into_a_scope_is_told_what_was_found_in_it() {
        use crate::service::{now_secs, scope_value, tests::SECRET};
        let addr = serve_fake(Fake::new(64, 32), None, 2);
        let long = vec!["word"; 40].join(" ");
        let path = "/v1/chat/completions";
        let ask = |scope: Option<[u8; 32]>, salt: &str, times: usize| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"{long}"}}],"max_tokens":2,"temperature":0{salt}}}"#);
            let line =
                scope.map_or(String::new(), |s| format!("X-Glyd-Scope: {}\r\n", scope_value(SECRET, addr.port(), "POST", path, body.len(), &s, now_secs())));
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(format!("POST {path} HTTP/1.1\r\nHost: localhost\r\n{}Content-Length: {}\r\n\r\n{body}", line.repeat(times), body.len()).as_bytes())
                .unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            assert!(out.starts_with("HTTP/1.1 200"), "{out}");
            let d = json::parse(out.split_once("\r\n\r\n").unwrap().1).unwrap();
            d.get("usage").and_then(|u| u.get("prompt_tokens_details")).and_then(|u| u.get("cached_tokens")).and_then(Value::as_u64)
        };
        let (a, b, t) = (Some([1; 32]), Some([2; 32]), r#","cache_salt":"t""#);
        let none = |x: Option<u64>| x.unwrap_or(0) == 0;
        assert!(none(ask(None, "", 1)) && none(ask(None, "", 1)), "no scope: not told");
        assert!(none(ask(a, "", 1)), "nothing of the common scope is found in it");
        let n = ask(a, "", 1);
        assert!(n.is_some_and(|n| n > 0), "the second is told what the first left");
        assert!(none(ask(b, "", 1)), "another scope");
        assert!(none(ask(a, t, 1)) && ask(a, t, 1) == n && none(ask(None, t, 1)), "a part of the scope, and the same word outside of it");
        assert!(none(ask(a, "", 2)), "the line twice is none");
    }

    /// A server whose operator has said every caller is one user (GLYD_ENGINE_CACHED_USAGE=1, `Context::tell_cached`) tells a request with no scope what it found. It is
    /// not the listener's address that decides: this one is on a loopback address like the others, which tell nothing.
    #[test]
    fn a_server_told_its_callers_are_one_user_tells_what_was_found_without_a_scope() {
        let body = format!(r#"{{"model":"fake","max_tokens":8,"temperature":0,"prompt":"{}"}}"#, "the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills");
        let found = |addr| -> (Option<u64>, Option<u64>) {
            let ask = || json::parse(&call(addr, "/v1/completions", &body).1).unwrap();
            let details = |d: &Value| at(d, &["usage"]).get("prompt_tokens_details").map(|x| at(x, &["cached_tokens"]).as_u64().unwrap());
            (details(&ask()), details(&ask()))
        };
        let rt = crate::runtime::context::Context::new();
        rt.tell_cached.store(true, Ordering::Relaxed);
        let addr = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], rt);
        let (first, again) = found(addr);
        assert!(first.is_none() && again.is_some_and(|n| n >= 32), "{first:?} {again:?}");
        let (stats, metrics) = (get(addr, "/stats", None), get(addr, "/metrics", None));
        assert!(stats.contains(&format!("\"prefix_hit_tokens\":{}", again.unwrap())) && metrics.contains("glyd_prefix_cache_hit_tokens_total"), "{stats}");
        assert!(
            stats.contains("\"prefix_window_lost\":0,\"prefix_window_lost_tokens\":0")
                && metrics.contains("glyd_prefix_cache_window_lost_total 0")
                && metrics.contains("glyd_prefix_cache_window_lost_tokens_total 0"),
            "{stats}"
        );
        // the same server without the operator's word
        assert_eq!(found(serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], crate::runtime::context::Context::new())), (None, None));
    }

    #[test]
    fn requests_as_the_openai_api_names_them() {
        let v = json::parse(r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"temperature":0.5,"top_p":0.9,"top_k":40,"max_tokens":64,"stop":["x","y"],"seed":7,"chat_template_kwargs":{"enable_thinking":false}}"#).unwrap();
        let m = tools::template_messages(&v).unwrap();
        assert_eq!(
            (at(&m[0], &["role"]).as_str(), at(&m[0], &["content"]).as_str(), at(&m[1], &["content"]).as_str()),
            (Some("system"), Some("s"), Some("a\nb"))
        ); // (text parts are joined by new lines, as vLLM's chat path joins them)
        let r = request_of(&v, 4096, &Params { temperature: 1.0, ..Params::default() });
        assert_eq!((r.params.temperature, r.params.top_p, r.params.top_k, r.params.seed, r.max_new), (0.5, 0.9, 40, 7, 64));
        assert_eq!((r.stop.clone(), r.thinking), (vec!["x".to_string(), "y".to_string()], Some(false)));
        assert!(r.template_kwargs.is_empty());
        // every other key of chat_template_kwargs is a variable of the template, as given (vLLM's own rule: reasoning_effort, date_string ...)
        let k =
            request_of(&json::parse(r#"{"chat_template_kwargs":{"reasoning_effort":"low","enable_thinking":true,"n":3}}"#).unwrap(), 4096, &Params::default());
        assert_eq!(k.thinking, Some(true));
        assert_eq!(k.template_kwargs, vec![("reasoning_effort".to_string(), json::Value::from("low")), ("n".to_string(), json::Value::from(3u64))]);
        let o = k.template_options();
        assert!(o.add_generation_prompt && o.tools.is_none());
        assert_eq!(o.kwargs.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["enable_thinking", "reasoning_effort", "n"]);
        // no limit asked: the window; no temperature: 1 (the API's default)
        let d = request_of(&json::parse("{}").unwrap(), 4096, &Params { temperature: 1.0, ..Params::default() });
        assert_eq!((d.max_new, d.params.temperature, d.ignore_eos), (4096, 1.0, false));
        // vLLM's ignore_eos: a reply of the length asked for
        assert!(request_of(&json::parse(r#"{"prompt":"p","ignore_eos":true,"max_tokens":8}"#).unwrap(), 4096, &Params::default()).ignore_eos);
        // a chat that ends with a person's message is a question; one that ends with a tool's answer, and a plain prompt, are none
        for (body, question) in [
            (r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"q"}]}"#, true),
            (r#"{"messages":[{"role":"user","content":"q"},{"role":"tool","content":"a"}]}"#, false),
            (r#"{"messages":[]}"#, false),
            (r#"{"prompt":"q"}"#, false),
        ] {
            assert_eq!(request_of(&json::parse(body).unwrap(), 4096, &Params::default()).params.question, question, "{body}");
        }
        // #145: `draft: false` turns speculative decoding off for the request; true or absent leaves it on; another value is refused in words
        assert!(request_of(&json::parse(r#"{"prompt":"p","draft":false}"#).unwrap(), 4096, &Params::default()).params.no_draft);
        for on in [r#"{"prompt":"p","draft":true}"#, r#"{"prompt":"p"}"#, r#"{"prompt":"p","draft":null}"#] {
            assert!(!request_of(&json::parse(on).unwrap(), 4096, &Params::default()).params.no_draft, "{on}");
            assert_eq!(check_values(&json::parse(on).unwrap(), 100), Ok(()), "{on}");
        }
        assert_eq!(check_values(&json::parse(r#"{"prompt":"p","draft":"no"}"#).unwrap(), 100), Err("`draft` must be true or false.".to_string()));
        assert!(tools::template_messages(&json::parse(r#"{"messages":[]}"#).unwrap()).is_err());
    }

    /// #571: the later samplers' fields, as llama.cpp names them (Ollama's options pass them on): read into the request's sampling, their ranges checked in words,
    /// `samplers` read from names or llama.cpp's letters; DRY's breakers are the tokens whose text holds one. A request that names none samples as before.
    #[test]
    fn the_later_samplers_are_read_and_checked() {
        use crate::sampler::{Stage, DEFAULT_ORDER};
        let v = json::parse(
            r#"{"typical_p":0.5,"top_n_sigma":1.5,"xtc_probability":0.4,"xtc_threshold":0.2,"mirostat":2,"mirostat_tau":3,"mirostat_eta":0.2,"repeat_last_n":64,"dry_multiplier":0.8,"samplers":["top_k","temperature"]}"#,
        )
        .unwrap();
        let p = request_of(&v, 4096, &Params::default()).params;
        assert_eq!(
            (p.typical_p, p.top_n_sigma, p.xtc_probability, p.xtc_threshold, p.mirostat, p.mirostat_tau, p.mirostat_eta, p.repeat_last_n),
            (0.5, 1.5, 0.4, 0.2, 2, 3.0, 0.2, Some(64))
        );
        assert_eq!(p.order, [Stage::TopK, Stage::Temperature]);
        let d = p.dry.unwrap();
        assert_eq!((d.multiplier, d.base, d.allowed_length, d.last_n), (0.8, 1.75, 2, None));
        let p =
            request_of(&json::parse(r#"{"dry_multiplier":0.8,"dry_penalty_last_n":0,"repeat_last_n":-1,"samplers":"kt"}"#).unwrap(), 4096, &Params::default())
                .params;
        assert_eq!((p.dry, p.repeat_last_n, p.order), (None, None, vec![Stage::TopK, Stage::Temperature]));
        // (the dynamic temperature and adaptive-p by llama.cpp's fields; llama.cpp's default order by its letters and by the preset's name)
        let p = request_of(
            &json::parse(r#"{"dynatemp_range":0.5,"dynatemp_exponent":2,"adaptive_target":0.3,"adaptive_decay":0.5,"samplers":"edskypmxta"}"#).unwrap(),
            4096,
            &Params::default(),
        )
        .params;
        assert_eq!((p.dynatemp_range, p.dynatemp_exponent, p.adaptive_target, p.adaptive_decay), (0.5, 2.0, 0.3, 0.5));
        assert_eq!(p.order, [&crate::sampler::LLAMA_CPP_ORDER[..], &[Stage::AdaptiveP]].concat());
        let p = request_of(&json::parse(r#"{"samplers":["llama.cpp"]}"#).unwrap(), 4096, &Params::default()).params;
        assert_eq!(p.order, crate::sampler::LLAMA_CPP_ORDER);
        let p = request_of(&json::parse("{}").unwrap(), 4096, &Params { temperature: 1.0, ..Params::default() }).params;
        assert!(p.dry.is_none() && p.order == DEFAULT_ORDER && p.host_reason().is_none());
        for (field, said) in [
            (r#""typical_p":0"#, "typical_p must be in (0, 1], got 0."),
            (r#""mirostat":3"#, "mirostat must be 0 (off), 1 or 2, got 3."),
            (r#""dry_base":0.5"#, "dry_base must be in [1, inf), got 0.5."),
            (r#""repeat_last_n":-2"#, "repeat_last_n must be -1 (all the tokens), 0 (off) or more, got -2."),
            (r#""dry_sequence_breakers":"\n""#, "`dry_sequence_breakers` must be a list of strings."),
            (r#""samplers":["top_k","bogus"]"#, "samplers: \"bogus\" is not a sampler"),
            (r#""adaptive_decay":1"#, "adaptive_decay must be in [0, 0.99], got 1."),
            (r#""dynatemp_range":-1"#, "dynatemp_range must be in [0, inf), got -1."),
        ] {
            let why = invalid(&json::parse(&format!("{{{field}}}")).unwrap(), true, 100).unwrap_or_default();
            assert!(why.contains(said), "{field}: {why}");
        }
        let tok = crate::tok::tests::toy(&["a", "b:", "\n", "<|im_end|>", "c*d"]);
        assert_eq!(*tok.breakers(&DRY_BREAKERS.map(str::to_string)), vec![2, 3, 5]);
        // through the server: greedy is the largest logit whatever the later samplers say, and a draw with them is made from the row on the host
        let addr = serve_fake_in(Fake::new(64, 32), None, 2, false, Some("k"), &[], crate::runtime::context::Context::new());
        let text = |extra: &str| {
            let r = post_k(addr, "/v1/completions", &format!(r#"{{"prompt":"hi","max_tokens":6,"seed":5{extra}}}"#));
            at(&r, &["choices", "0", "text"]).as_str().unwrap().to_string()
        };
        let greedy = text(r#","temperature":0"#);
        assert_eq!(text(r#","temperature":0,"typical_p":0.5,"mirostat":2,"samplers":["xtc"]"#), greedy);
        assert!(!text(r#","temperature":0.8,"typical_p":0.5,"dry_multiplier":0.8,"samplers":"min_p;typical_p;temperature""#).is_empty());
    }

    pub(crate) use crate::sched::tests::Fake;
    use std::sync::atomic::Ordering::Relaxed;

    /// A server on a made-up model (`Fake`: a token after tokens is a hash of them, its row of logits has 10.0 for that token and 5.0 for the next) with a tokenizer whose words are its tokens: what a client of the API sees,
    /// through the real handler, scheduler and sockets, with no GPU.
    pub(crate) fn serve_fake(f: Fake, template: Option<&str>, users: usize) -> std::net::SocketAddr {
        serve_fake_with(f, template, users, false, None, &[])
    }

    pub(crate) fn serve_fake_with(
        f: Fake,
        template: Option<&str>,
        users: usize,
        local_only: bool,
        key: Option<&str>,
        refused: &'static [(&'static str, &'static str)],
    ) -> std::net::SocketAddr {
        serve_fake_in(f, template, users, local_only, key, refused, crate::runtime::context::Context::new())
    }

    /// `serve_fake_with` as the model of the runtime context `rt` (each made-up server has its own: what one counts or fails is not another's).
    pub(crate) fn serve_fake_in(
        f: Fake,
        template: Option<&str>,
        users: usize,
        local_only: bool,
        key: Option<&str>,
        refused: &'static [(&'static str, &'static str)],
        rt: Arc<crate::runtime::context::Context>,
    ) -> std::net::SocketAddr {
        serve_fake_as(f, template.map(|t| Chat::from_template(t).unwrap()), Operator::default(), users, local_only, key, refused, rt)
    }

    /// `serve_fake_in` with the chat template as it was loaded (an operator's file's) and what the operator set for it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn serve_fake_as(
        f: Fake,
        chat: Option<Chat>,
        operator: Operator,
        users: usize,
        local_only: bool,
        key: Option<&str>,
        refused: &'static [(&'static str, &'static str)],
        rt: Arc<crate::runtime::context::Context>,
    ) -> std::net::SocketAddr {
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        serve_fake_tok(f, crate::tok::tests::toy(&refs), chat, operator, users, local_only, key, refused, rt)
    }

    /// `serve_fake_as` with the tokenizer `tok` (a toy one whose words a text's are: `tok::tests::toy`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn serve_fake_tok(
        f: Fake,
        tok: Tok,
        chat: Option<Chat>,
        operator: Operator,
        users: usize,
        local_only: bool,
        key: Option<&str>,
        refused: &'static [(&'static str, &'static str)],
        rt: Arc<crate::runtime::context::Context>,
    ) -> std::net::SocketAddr {
        let window = f.store.len() * crate::kv::PAGE;
        let shared = Arc::new(Shared {
            tok,
            chat,
            name: "fake".to_string(),
            defaults: Params { temperature: 1.0, ..Params::default() },
            window,
            vocab: 2048,
            operator,
            refused,
            rt: rt.clone(),
        });
        describe(&shared);
        let (tx, rx) = std::sync::mpsc::channel();
        let life = crate::ops::Life::global();
        let addr =
            listen_in("127.0.0.1:0", "fake", window, key.map(str::to_string), local_only, tx.clone(), Arc::new(AtomicBool::new(false)), life, rt).unwrap();
        std::thread::spawn(move || work_with(&mut Sched::new(f, users), shared, &rx, &tx));
        addr
    }

    /// A request and its whole answer: (status, the body, with a chunked body put together).
    /// A JSON text's values and depth, read without parsing it (#1156): strings (an escaped quote, brackets and commas inside one are its own), keys,
    /// numbers, words and containers each one value.
    #[test]
    fn a_json_bodys_values_and_depth_are_read_without_parsing_it() {
        assert_eq!(json_shape(br#"{"a":[1,2.5e3,-3],"b":"x\"]}[,","c":{"d":null,"e":true}}"#), Shape { values: 14, depth: 2, within: 0 });
        assert_eq!(json_shape(b"[]"), Shape { values: 1, depth: 1, within: 0 });
        assert_eq!(json_shape(b" 7 "), Shape { values: 1, depth: 0, within: 0 });
        assert_eq!(json_shape(format!("[{}]", vec!["0"; 1000].join(",")).as_bytes()), Shape { values: 1001, depth: 1, within: 0 });
        assert_eq!(json_shape(format!("{}{}", "[".repeat(300), "]".repeat(300)).as_bytes()).depth, 300);
        assert_eq!(json_shape(br#""\\" 1"#), Shape { values: 2, depth: 0, within: 0 }, "an escaped backslash ends no string early");
        // (a string that may be JSON itself: a schema, a call's arguments; prose is none, whatever its commas)
        let within = |t: &str| json_shape(t.as_bytes()).within;
        assert_eq!(within(r#"{"guided_json":"{\"enum\":[1,2,3]}","prompt":"one, two: three [4]"}"#), 5);
        assert_eq!((within(r#"" [1,2]""#), within(r#""\u005b1\u002c2\u005d""#), within(r#""""#)), (2, 3, 0));
    }

    /// A schema given as text is counted as what it parses to, as the same schema given as an object is.
    #[test]
    fn json_within_a_bodys_string_is_counted_before_it_is_parsed() {
        let c = conns::Conns::new(conns::Limits { open: 64, per_address: 0, body_per_address: 4 << 20 });
        let held = |body: String| {
            let sh = json_shape(body.as_bytes());
            c.hold_or(Some("192.0.2.7".parse().unwrap()), (sh.values + sh.within) * PARSED_VALUE_BYTES).is_ok()
        };
        let schema = |n: usize| format!(r#"{{\"enum\":[{}]}}"#, vec!["1"; n].join(","));
        assert!(held(format!(r#"{{"guided_json":"{}"}}"#, schema(1000))));
        assert!(!held(format!(r#"{{"guided_json":"{}"}}"#, schema(40_000))), "80 kB of text that parses to more than the address may hold");
    }

    /// A JSON body is bounded before any route parses it (#1156): past `MAX_JSON_VALUES` values 413, nested past `MAX_JSON_DEPTH` 400, each in words,
    /// at once; a prompt of half a million token ids (its parsed form counted, 64 MB) is served.
    #[test]
    fn a_json_body_of_too_many_values_or_too_deep_is_refused_before_it_is_parsed() {
        let addr = serve_fake(Fake::new(64, 32), None, 1);
        let many = format!(r#"{{"prompt":[{}],"max_tokens":1}}"#, vec!["1"; MAX_JSON_VALUES].join(","));
        let t = std::time::Instant::now();
        let (code, body) = call(addr, "/v1/completions", &many);
        assert!(code == 413 && body.contains("JSON values, past the 2097152 a request may"), "{code} {body}");
        let (code, body) = call(addr, "/v1/embeddings", &many.replace("prompt", "input"));
        assert!(code == 413 && body.contains("JSON values"), "{code} {body}");
        let deep = format!(r#"{{"prompt":"hi","x":{}1{}}}"#, "[".repeat(MAX_JSON_DEPTH + 1), "]".repeat(MAX_JSON_DEPTH + 1));
        let (code, body) = call(addr, "/v1/completions", &deep);
        assert!(code == 400 && body.contains("nests 130 deep"), "{code} {body}");
        assert!(t.elapsed() < std::time::Duration::from_secs(30), "{:?}", t.elapsed());
        // (a long prompt of token ids: counted, and served where the share has room)
        let ids = format!(r#"{{"prompt":[{}],"max_tokens":1,"truncate_prompt_tokens":8}}"#, vec!["1"; 500_000].join(","));
        let (code, body) = call(addr, "/v1/completions", &ids);
        assert!(code != 413 && code != 503, "{code} {body}");
    }

    /// A text past the tokenizing bound is served where the request asks for it to be truncated, and refused where it does not (#1156): 140,000 words with
    /// `truncate_prompt_tokens` 8, kept from the end (the default) and from the start, each answered 200 with the words dropped said.
    #[test]
    fn a_long_text_asked_to_be_truncated_is_served_and_one_that_is_not_refused() {
        let addr = serve_fake(Fake::new(64, 32), None, 1);
        let text = " w1 w2".repeat(70_000);
        for side in ["left", "right"] {
            let body = format!(r#"{{"prompt":"{text}","max_tokens":1,"truncate_prompt_tokens":8,"truncation_side":"{side}"}}"#);
            let (code, b) = call(addr, "/v1/completions", &body);
            assert!(code == 200, "{side}: {code} {}", &b[..b.len().min(300)]);
            let v = json::parse(&b).unwrap();
            let dropped = at(&v, &["truncated", "tokens"]).as_u64().unwrap_or(0);
            assert!(dropped.abs_diff(140_000 - 8) < 1_400, "{side}: {dropped}");
            // (the count is of the slice that was tokenized, and the reply says so)
            assert_eq!(at(&v, &["truncated", "tokens_estimated"]), &Value::Bool(true), "{side}");
            assert_eq!(at(&v, &["usage", "prompt_tokens"]).as_u64(), Some(8), "{b}");
        }
        // (a text tokenized whole and cut: its count is exact, and the reply does not say it is an estimate)
        let short = json::parse(&call(addr, "/v1/completions", r#"{"prompt":" w1 w2 w3 w4 w5 w6","max_tokens":1,"truncate_prompt_tokens":2}"#).1).unwrap();
        assert!(
            at(&short, &["truncated", "tokens"]).as_u64().is_some_and(|n| n > 0) && at(&short, &["truncated"]).get("tokens_estimated").is_none(),
            "{short:?}"
        );
        // (not asked: refused, here for its context; and a text past the bytes tokenizing takes, unread)
        let (code, b) = call(addr, "/v1/completions", &format!(r#"{{"prompt":"{text}","max_tokens":1}}"#));
        assert!(code == 400 && b.contains("maximum context length"), "{code} {b}");
        let longer = " w1 w2".repeat(100_000);
        let (code, b) = call(addr, "/v1/completions", &format!(r#"{{"prompt":"{longer}","max_tokens":1}}"#));
        assert!(code == 400 && b.contains("ask for it to be truncated"), "{code} {b}");
    }

    #[test]
    fn a_text_past_the_tokenizing_bound_is_refused_as_over_the_context_on_every_route() {
        // (#1432: refused before it is counted, with the over-context refusal's code, as each shape's client knows it; this fake serves no embeddings)
        let addr = serve_fake(Fake::new(64, 32), None, 1);
        let longer = " w1 w2".repeat(100_000);
        let said = format!(r#"[{{"role":"user","content":"{longer}"}}]"#);
        for (path, body) in [
            ("/v1/completions", format!(r#"{{"prompt":"{longer}","max_tokens":1}}"#)),
            ("/v1/chat/completions", format!(r#"{{"messages":{said},"max_tokens":1}}"#)),
            ("/v1/responses", format!(r#"{{"input":"{longer}","max_output_tokens":16}}"#)),
        ] {
            let (code, b) = call(addr, path, &body);
            let v = json::parse(&b).unwrap_or_else(|_| panic!("{path}: {code} {b}"));
            assert_eq!((code, at(&v, &["error", "code"]).as_str()), (400, Some("context_length_exceeded")), "{path}: {b}");
            assert_eq!(at(&v, &["error", "type"]).as_str(), Some("invalid_request_error"), "{path}: {b}");
        }
        for (path, body) in [
            ("/v1/messages", format!(r#"{{"messages":{said},"max_tokens":1}}"#)),
            ("/api/chat", format!(r#"{{"messages":{said},"stream":false}}"#)),
            ("/api/generate", format!(r#"{{"prompt":"{longer}","stream":false}}"#)),
        ] {
            let (code, b) = call(addr, path, &body);
            assert!(code == 400 && b.contains("maximum context length"), "{path}: {code} {}", &b[..b.len().min(300)]);
        }
    }

    pub(crate) fn call(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes())
            .unwrap();
        let mut raw = Vec::new();
        c.read_to_end(&mut raw).unwrap();
        let raw = String::from_utf8(raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            return (status, rest.to_string());
        }
        let (mut out, mut at) = (String::new(), rest);
        loop {
            let (size, tail) = at.split_once("\r\n").unwrap();
            let n = usize::from_str_radix(size.trim(), 16).unwrap();
            if n == 0 {
                break;
            }
            out.push_str(&tail[..n]);
            at = &tail[n + 2..];
        }
        (status, out)
    }

    /// The JSON of each `data:` event of a streamed answer (`[DONE]` last, as the string it is).
    pub(crate) fn events(body: &str) -> Vec<json::Value> {
        body.split("\n\n")
            .filter_map(|e| e.strip_prefix("data: "))
            .map(|d| if d == "[DONE]" { Value::String("[DONE]".to_string()) } else { json::parse(d).unwrap() })
            .collect()
    }

    pub(crate) fn f64_of(v: &Value) -> f64 {
        match v {
            Value::Number(n) => n.parse().unwrap(),
            other => panic!("{other:?} is not a number"),
        }
    }

    pub(crate) fn at<'a>(v: &'a Value, path: &[&str]) -> &'a Value {
        path.iter().fold(v, |v, k| match k.parse::<usize>() {
            Ok(i) => &v.as_array().unwrap_or_else(|| panic!("no list at {k} in {v:?}"))[i],
            Err(_) => v.get(k).unwrap_or_else(|| panic!("no {k} in {v:?}")),
        })
    }

    /// A body that comes compressed (gzip, deflate) is read as the same body uncompressed, and one that inflates past the body's bound is refused, not held; a
    /// coding the server does not read is 415; a Content-Type that is not JSON's is refused in vLLM's words (none is JSON's); the stop strings and stop tokens a
    /// request may name are bounded, and so are the tokens a request for a prompt's tokens or for their text takes, in words.
    #[test]
    fn a_body_compressed_its_type_and_the_caps_on_a_request() {
        let addr = serve_fake(Fake::new(64, 32), None, 2);
        let post = |path: &str, headers: &str, body: &[u8]| -> (u16, String) {
            let mut c = TcpStream::connect(addr).unwrap();
            let mut raw = format!("POST {path} HTTP/1.1\r\nHost: x\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()).into_bytes();
            raw.extend_from_slice(body);
            c.write_all(&raw).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            let (head, rest) = out.split_once("\r\n\r\n").unwrap();
            (head.split_whitespace().nth(1).unwrap().parse().unwrap(), rest.to_string())
        };
        let packed = |b: &[u8], gzip: bool| -> Vec<u8> {
            let mut out = Vec::new();
            if gzip {
                let mut z = flate2::write::GzEncoder::new(&mut out, flate2::Compression::default());
                z.write_all(b).unwrap();
                z.finish().unwrap();
            } else {
                let mut z = flate2::write::ZlibEncoder::new(&mut out, flate2::Compression::default());
                z.write_all(b).unwrap();
                z.finish().unwrap();
            }
            out
        };
        let chat = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#;
        let text = |(st, body): (u16, String)| {
            assert_eq!(st, 200, "{body}");
            at(&json::parse(&body).unwrap(), &["choices", "0", "message", "content"]).as_str().unwrap().to_string()
        };
        let plain = text(post("/v1/chat/completions", "", chat));
        assert_eq!(
            text(post("/v1/chat/completions", "Content-Encoding: gzip\r\nContent-Type: application/json; charset=utf-8\r\n", &packed(chat, true))),
            plain
        );
        assert_eq!(text(post("/v1/chat/completions", "Content-Encoding: deflate\r\n", &packed(chat, false))), plain);
        // (SageMaker's /invocations routes by the body it inflates to)
        assert_eq!(text(post("/invocations", "Content-Encoding: gzip\r\n", &packed(chat, true))), plain);
        // (`curl -d` with no header says a form of its body: read as JSON all the same)
        assert_eq!(text(post("/v1/chat/completions", "Content-Type: application/x-www-form-urlencoded\r\n", chat)), plain);
        for (headers, body, code, said) in [
            ("x-body-compressed: zstd\r\n", chat.to_vec(), 415, "\\\"zstd\\\" is not read here"),
            ("Content-Encoding: gzip\r\n", packed(&vec![b' '; crate::ops::MAX_BODY + 1], true), 413, "over 16 MiB once inflated"),
            ("Content-Encoding: gzip\r\n", chat.to_vec(), 400, "does not inflate"),
            ("Content-Type: text/plain\r\n", chat.to_vec(), 400, "Unsupported Media Type: Only 'application/json' is allowed"),
        ] {
            let (st, got) = post("/v1/chat/completions", headers, &body);
            assert!(st == code && got.contains(said), "{headers}: {st} {got}");
        }
        let (st, got) = post(
            "/api/chat",
            "Content-Type: application/x-www-form-urlencoded\r\nContent-Encoding: gzip\r\n",
            &packed(br#"{"model":"fake","stream":false,"messages":[{"role":"user","content":"hi"}],"options":{"num_predict":2}}"#, true),
        );
        assert_eq!(st, 200, "Ollama's takes any Content-Type: {got}");
        let list = |n: usize, f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<Vec<_>>().join(",");
        for (extra, said) in [
            (format!(r#","stop":[{}]"#, list(65, &|i| format!("\"s{i}\""))), "Too many stop strings: 65. The max number is 64."),
            (format!(r#","stop_token_ids":[{}]"#, list(129, &|i| i.to_string())), "Too many stop_token_ids: 129. The max number is 128."),
        ] {
            let (st, got) = call(addr, "/v1/completions", &format!(r#"{{"prompt":"hi"{extra}}}"#));
            assert!(st == 400 && got.contains(said), "{st} {got}");
        }
        assert_eq!(call(addr, "/v1/completions", &format!(r#"{{"prompt":"hi","max_tokens":2,"stop":[{}]}}"#, list(80, &|_| "\"s\"".to_string()))).0, 200);
        let words = vec!["w"; 131_073].join(" ");
        let (st, got) = call(addr, "/tokenize", &format!(r#"{{"prompt":"{words}"}}"#));
        assert!(st == 400 && got.contains("This prompt has 131073 tokens, more than the 131072"), "{st} {}", &got[..got.len().min(300)]);
        let (st, got) = call(addr, "/detokenize", &format!(r#"{{"tokens":[{}]}}"#, list(131_073, &|_| "1".to_string())));
        assert!(st == 400 && got.contains("131073 ids, more than the 131072"), "{st} {got}");
        // the operator's bound of a body (`--max-body-bytes`, TGI's `--payload-limit`): as it comes, before any of it is read, and once inflated
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { max_body: 1000, ..Default::default() }).unwrap();
        let small = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], rt);
        let mut c = TcpStream::connect(small).unwrap();
        c.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1001\r\n\r\n").unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 413") && out.contains("the request's body is over 1000 bytes"), "{out}");
        let wide = format!(r#"{{"prompt":"hi","max_tokens":1,"user":"{}"}}"#, "x".repeat(1200));
        let mut c = TcpStream::connect(small).unwrap();
        let body = packed(wide.as_bytes(), true);
        let mut raw = format!("POST /invocations HTTP/1.1\r\nHost: x\r\nContent-Encoding: gzip\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
        raw.extend_from_slice(&body);
        c.write_all(&raw).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        assert!(body.len() <= 1000 && out.starts_with("HTTP/1.1 413") && out.contains("over 1000 bytes once inflated"), "{out}");
        assert!(call(small, "/v1/completions", r#"{"prompt":"hi","max_tokens":1}"#).0 == 200);
    }

    /// A choice's thread that ends by a panic asks its sequence to end (`Release`): a counted reply's count is that thread's to make, and else its sequence
    /// would wait for it. A thread that ends as it should leaves the flag as it was (it has seen the end, or asked for it itself).
    #[test]
    fn a_choices_thread_that_panics_releases_its_sequence() {
        let (gone, kept) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let g = gone.clone();
        assert!(std::thread::spawn(move || {
            let _r = Release(g);
            panic!("a choice's thread that fails");
        })
        .join()
        .is_err());
        let k = kept.clone();
        std::thread::spawn(move || drop(Release(k))).join().unwrap();
        assert_eq!((gone.load(Ordering::Relaxed), kept.load(Ordering::Relaxed)), (true, false));
    }

    /// vLLM's `stream_interval`: a streamed reply's deltas every N tokens (the first token's at once, then each N, the rest with the end), the text the same as a
    /// token a chunk; a delta that would put the reply's parts out of order sends what is held first; below 1 is refused in vLLM's words.
    #[test]
    fn a_stream_interval_sends_a_delta_every_n_tokens() {
        let d = |r: &str, c: &str| Delta { reasoning: r.to_string(), content: c.to_string(), ..Delta::default() };
        let mut h = Held::new(4);
        assert_eq!(h.token(d("a", "")), vec![d("a", "")]);
        assert!(h.token(d("b", "")).is_empty() && h.token(d("", "x")).is_empty());
        assert_eq!(h.token(d("c", "")), vec![d("b", "x")], "thinking after an answer: the answer goes first");
        assert_eq!(h.end(d("", "y")), (None, d("c", "y")));
        let addr = serve_fake(Fake::new(64, 32), None, 2);
        let ask = |extra: &str| call(addr, "/v1/completions", &format!(r#"{{"prompt":"hi","max_tokens":10,"temperature":0,"stream":true{extra}}}"#));
        let texts = |body: &str| -> Vec<String> {
            events(body)
                .iter()
                .filter_map(|e| e.get("choices")?.as_array()?.first()?.get("text")?.as_str().map(str::to_string))
                .filter(|t| !t.is_empty())
                .collect()
        };
        let one = texts(&ask("").1);
        assert_eq!(one.len(), 10, "{one:?}");
        assert_eq!(texts(&ask(r#","stream_interval":3"#).1), vec![one[0].clone(), one[1..4].concat(), one[4..7].concat(), one[7..].concat()]);
        let (st, body) = ask(r#","stream_interval":0"#);
        assert!(st == 400 && body.contains("stream_interval must be at least 1, got 0."), "{body}");
        // (#581: the text and the usage are the same at every interval, on both APIs; the chunks carry N tokens each after the first)
        for (path, q, text_at) in [
            ("/v1/completions", r#"{"prompt":"hi","max_tokens":10,"temperature":0,"stream":true,"stream_options":{"include_usage":true}N}"#, ["text", ""]),
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"temperature":0,"stream":true,"stream_options":{"include_usage":true}N}"#,
                ["delta", "content"],
            ),
        ] {
            let read = |n: usize| -> (Vec<String>, Value) {
                let (st, body) = call(addr, path, &q.replace('N', &format!(r#","stream_interval":{n}"#)));
                assert_eq!(st, 200, "{body}");
                let ev = events(&body);
                let parts: Vec<String> = ev
                    .iter()
                    .filter_map(|e| {
                        let c = e.get("choices")?.as_array()?.first()?.get(text_at[0])?;
                        (if text_at[1].is_empty() { Some(c) } else { c.get(text_at[1]) })?.as_str().map(str::to_string)
                    })
                    .filter(|t| !t.is_empty())
                    .collect();
                let usage = ev.iter().filter_map(|e| e.get("usage").filter(|u| matches!(u, Value::Object(_))).cloned()).next_back().expect("the usage");
                (parts, usage)
            };
            let (one, usage) = read(1);
            for n in [2, 3, 4, 10] {
                let (parts, u) = read(n);
                assert_eq!((parts.concat(), &u), (one.concat(), &usage), "{path} at {n}");
                assert!(parts.len() == 1 + (one.len() - 1).div_ceil(n), "{path} at {n}: {parts:?}");
            }
        }
    }

    /// The operator's defaults of a stream (vLLM's flags): `--stream-interval` where a request names none (its own goes over it), `--enable-force-include-usage`
    /// (the usage in every chunk and at the end, unasked), `--fingerprint-mode` (`custom`, `none`); and `--sse-keep-alive-interval`: a stream silent for more
    /// than a second between its tokens has a comment unless the operator said 0.
    #[test]
    fn the_operators_defaults_of_a_stream() {
        let rt = crate::runtime::context::Context::new();
        let op = Operator { stream_interval: Some(3), force_usage: true, fingerprint: Fingerprint::Custom("fp-1".to_string()), ..Operator::default() };
        let addr = serve_fake_as(Fake::new(64, 32), None, op, 2, false, None, &[], rt);
        let ask = |extra: &str| events(&call(addr, "/v1/completions", &format!(r#"{{"prompt":"hi","max_tokens":10,"temperature":0,"stream":true{extra}}}"#)).1);
        let texts = |ev: &[Value]| -> Vec<String> {
            ev.iter().filter_map(|e| e.get("choices")?.as_array()?.first()?.get("text")?.as_str().map(str::to_string)).filter(|t| !t.is_empty()).collect()
        };
        let ev = ask("");
        assert_eq!(texts(&ev).len(), 4, "{ev:?}");
        assert_eq!(texts(&ask(r#","stream_interval":1"#)).len(), 10);
        let chunks: Vec<&Value> = ev.iter().filter(|e| e.get("object").is_some()).collect();
        assert!(chunks.iter().all(|e| at(e, &["system_fingerprint"]).as_str() == Some("fp-1")), "{ev:?}");
        assert!(chunks.iter().all(|e| matches!(e.get("usage"), Some(Value::Object(_)))), "the usage in every chunk: {ev:?}");
        let last = chunks.last().unwrap();
        assert!(at(last, &["choices"]).as_array().unwrap().is_empty() && f64_of(at(last, &["usage", "completion_tokens"])) == 10.0, "{last:?}");
        // (none: null, in a whole reply too)
        let op = Operator { fingerprint: Fingerprint::None, ..Operator::default() };
        let addr = serve_fake_as(Fake::new(64, 32), None, op, 2, false, None, &[], crate::runtime::context::Context::new());
        let d = json::parse(&call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2}"#).1).unwrap();
        assert_eq!(at(&d, &["system_fingerprint"]), &Value::Null);
        // the keep-alive: a token every 2.5 s (well past the second, so a runner whose timers run late still writes the comment before the token)
        let slow = |keep_alive: Option<u64>| {
            let mut f = Fake::new(64, 32);
            f.decode_delay = Duration::from_millis(2500);
            let op = Operator { keep_alive, ..Operator::default() };
            let addr = serve_fake_as(f, None, op, 2, false, None, &[], crate::runtime::context::Context::new());
            call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2,"temperature":0,"stream":true}"#).1
        };
        assert!(slow(None).contains(": waiting"));
        let off = slow(Some(0));
        assert!(!off.contains(": waiting") && off.ends_with("data: [DONE]\n\n"), "{off}");
    }

    /// #1089, SGLang's `/v1/score` of a model that writes text: each item's row is its label tokens' probabilities as the next token after the query
    /// and the item (the fake's row: 10 for the token it writes, 5 for the one after it, -5 for every other), the item first where asked, a list of
    /// labels for all or one an item; with `apply_softmax` the labels' own shares at the temperature; the log-probabilities where asked; the usage
    /// the prompts' tokens; SGLang's answer's keys. Refusals in words, SGLang's where it has them.
    #[test]
    fn a_text_models_label_tokens_are_scored_as_sglang_scores_them() {
        let addr = serve_fake(Fake::new(64, 32), None, 4);
        let lse = (10f64.exp() + 5f64.exp() + 2046.0 * (-5f64).exp()).ln();
        // (the token the fake writes after a prompt of these ids)
        let next = |ids: &[u32]| -> u64 {
            let q = format!(r#"{{"prompt":{ids:?},"max_tokens":1,"temperature":0,"return_token_ids":true}}"#);
            at(&json::parse(&call(addr, "/v1/completions", &q).1).unwrap(), &["choices", "0", "token_ids", "0"]).as_u64().unwrap()
        };
        let (a, b, first) = (next(&[3, 4, 5, 9]), next(&[3, 4, 5, 9, 2]), next(&[9, 3, 4, 5]));
        let rows = |v: &Value, k: &str| -> Vec<Vec<f64>> {
            at(v, &[k]).as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(f64_of).collect()).collect()
        };
        let near = |got: &[f64], want: &[f64]| got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9 * w.abs().max(1e-12) + 1e-12);
        let p = |x: f64| (x - lse).exp();
        // one list of labels for both items: the first item's chosen token, the one after it, and one that is neither
        let other = (0..).find(|u| ![a, a + 1, b, b + 1].contains(u)).unwrap();
        let q = format!(r#"{{"model":"fake","query":[3,4,5],"items":[[9],[9,2]],"label_token_ids":[{a},{},{other}],"return_token_logprobs":true}}"#, a + 1);
        let (st, body) = call(addr, "/v1/score", &q);
        assert_eq!(st, 200, "{body}");
        let v = json::parse(&body).unwrap();
        let logit_of = |u: u64, chosen: u64| {
            if u == chosen {
                10.0
            } else if u == chosen + 1 {
                5.0
            } else {
                -5.0
            }
        };
        let want: Vec<Vec<f64>> = [a, b].iter().map(|&c| [a, a + 1, other].iter().map(|&u| p(logit_of(u, c))).collect()).collect();
        let got = rows(&v, "scores");
        assert!(near(&got[0], &want[0]) && near(&got[1], &want[1]), "{got:?} {want:?}");
        assert!(near(&got[0], &[p(10.0), p(5.0), p(-5.0)]));
        let lps = rows(&v, "token_logprobs");
        assert!(near(&lps[0], &[10.0 - lse, 5.0 - lse, -5.0 - lse]), "{lps:?}");
        assert_eq!(
            (at(&v, &["object"]).as_str(), at(&v, &["usage", "prompt_tokens"]).as_u64(), at(&v, &["model"]).as_str()),
            (Some("scoring"), Some(9), Some("fake"))
        );
        assert!(matches!(at(&v, &["pooled_hidden_states"]), Value::Null));
        // the labels' own shares at a temperature; a list of labels an item; the item first; the other path's name
        let q = format!(r#"{{"query":[3,4,5],"items":[[9],[9,2]],"label_token_ids":[[{a},{other}],[{b},{}]],"apply_softmax":true,"temperature":2.0}}"#, b + 1);
        let v = json::parse(&call(addr, "/score", &q).1).unwrap();
        let share = |x: &[f64]| -> Vec<f64> {
            let e: Vec<f64> = x.iter().map(|l| (l / 2.0).exp()).collect();
            e.iter().map(|y| y / e.iter().sum::<f64>()).collect()
        };
        let got = rows(&v, "scores");
        assert!(near(&got[0], &share(&[10.0, -5.0])) && near(&got[1], &share(&[10.0, 5.0])), "{got:?}");
        assert!(matches!(at(&v, &["token_logprobs"]), Value::Null));
        let q = format!(r#"{{"query":[3,4,5],"items":[[9]],"label_token_ids":[{first}],"item_first":true}}"#);
        assert!(near(&rows(&json::parse(&call(addr, "/v1/score", &q).1).unwrap(), "scores")[0], &[p(10.0)]));
        // a text query and a text item: the query's tokens with the tokenizer's special ones, the item's with none, joined
        let v = json::parse(&call(addr, "/v1/score", r#"{"query":" w3 w4","items":" w9","label_token_ids":[1]}"#).1).unwrap();
        assert_eq!((rows(&v, "scores").len(), at(&v, &["usage", "prompt_tokens"]).as_u64().is_some_and(|n| n >= 3)), (1, true), "{v:?}");
        for (q, words) in [
            (r#"{"query":[3],"items":[[9]],"label_token_ids":[1],"temperature":2.0}"#.to_string(), "temperature requires apply_softmax=True"),
            (
                r#"{"query":[3],"items":[[9]],"label_token_ids":[1],"apply_softmax":true,"temperature":0}"#.to_string(),
                "temperature must be finite and greater than zero",
            ),
            (r#"{"query":[3],"items":[[9],[8]],"label_token_ids":[[1]]}"#.to_string(), "1 lists for 2 items"),
            (r#"{"query":[3],"items":[[9]],"label_token_ids":[4000000]}"#.to_string(), "not in the vocabulary"),
            (r#"{"query":[3],"items":[[9]],"label_token_ids":[]}"#.to_string(), "where a list has 1 to 256"),
            (r#"{"items":[[9]],"label_token_ids":[1]}"#.to_string(), "query: the text"),
            (format!(r#"{{"query":[3],"items":[[9],[8]],"label_token_ids":{:?}}}"#, vec![1u32; 257]), "257 tokens in a list, where a list has 1 to 256"),
            (format!(r#"{{"query":[3],"items":[[9]],"label_token_ids":[{:?}]}}"#, vec![1u32; 300]), "300 tokens in a list"),
            (r#"{"query":[3],"items":[],"label_token_ids":[1]}"#.to_string(), "items: a text"),
            (r#"{"query":[3],"items":[[9]],"label_token_ids":[1],"query_embed_overrides":[[0.5]]}"#.to_string(), "embedding overrides are not served"),
            (
                r#"{"query":[3],"items":[[9]],"label_token_ids":[1],"return_pooled_hidden_states":true}"#.to_string(),
                "not supported for a model that writes text",
            ),
            (format!(r#"{{"query":{:?},"items":[[9]],"label_token_ids":[1]}}"#, vec![3u32; 20000]), "maximum context length"),
            (r#"{"text_1":"a","text_2":"b"}"#.to_string(), "is a model that writes text"),
        ] {
            let (st, body) = call(addr, "/v1/score", &q);
            assert!(st == 400 && body.contains(words), "{q}: {st} {body}");
        }
    }

    /// vLLM's `logprob_token_ids`: each place's log-probabilities list the chosen token's, then each id asked for once, in place of the likeliest, of the model's
    /// row (the GPU's candidates or the row read alike); a chat's and a plain completion's; vLLM's checks in its words.
    #[test]
    fn logprob_token_ids_list_the_tokens_asked_for() {
        let lse = (10f64.exp() + 5f64.exp() + 2046.0 * (-5f64).exp()).ln();
        let id = |t: &str| t.trim_start_matches(" w").parse::<u32>().unwrap();
        let logit = |u: u32, chosen: u32| {
            if u == chosen {
                10.0
            } else if u == chosen + 1 {
                5.0
            } else {
                -5.0
            }
        };
        for gpu_top in [true, false] {
            let mut f = Fake::new(64, 32);
            f.gpu_top = gpu_top;
            let addr = serve_fake(f, None, 2);
            let q = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0,"logprobs":true,"logprob_token_ids":[5,7,5]}"#;
            let d = json::parse(&call(addr, "/v1/chat/completions", q).1).unwrap();
            let places = at(&d, &["choices", "0", "logprobs", "content"]).as_array().unwrap();
            assert_eq!(places.len(), 3);
            for p in places {
                let chosen = id(at(p, &["token"]).as_str().unwrap());
                let got: Vec<(u32, f64)> = at(p, &["top_logprobs"])
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| (id(at(t, &["token"]).as_str().unwrap()), f64_of(at(t, &["logprob"]))))
                    .collect();
                let want: Vec<u32> = [chosen].into_iter().chain([5, 7].into_iter().filter(|&u| u != chosen)).collect();
                assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), want, "{p:?}");
                assert!(got.iter().all(|&(u, l)| (l - (logit(u, chosen) - lse)).abs() < 1e-6), "gpu_top {gpu_top}: {p:?}");
            }
            let c = json::parse(&call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2,"temperature":0,"logprobs":0,"logprob_token_ids":[5]}"#).1)
                .unwrap();
            for top in at(&c, &["choices", "0", "logprobs", "top_logprobs"]).as_array().unwrap() {
                assert!(top.get(" w5").is_some() && top.as_object().unwrap().len() <= 2, "{top:?}");
            }
        }
        let addr = serve_fake(Fake::new(64, 32), None, 2);
        let many = format!("[{}]", (0..257).map(|i| i.to_string()).collect::<Vec<_>>().join(","));
        for (path, extra, said) in [
            ("/v1/chat/completions", r#""logprob_token_ids":[5]"#.to_string(), "when using `logprob_token_ids`, `logprobs` must be set to true."),
            ("/v1/completions", r#""logprob_token_ids":[5]"#.to_string(), "when using `logprob_token_ids`, `logprobs` must be set."),
            (
                "/v1/completions",
                format!(r#""logprobs":1,"logprob_token_ids":{many}"#),
                "Requested logprob_token_ids of length 257, which is greater than max allowed: 256",
            ),
            (
                "/v1/completions",
                r#""logprobs":1,"logprob_token_ids":[3000]"#.to_string(),
                "token_id(s) [3000] in logprob_token_ids contain out-of-vocab token ids. Vocabulary size: 2048",
            ),
        ] {
            let body = if path == "/v1/completions" {
                format!(r#"{{"prompt":"hi",{extra}}}"#)
            } else {
                format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{extra}}}"#)
            };
            let (st, got) = call(addr, path, &body);
            assert!(st == 400 && got.contains(said), "{extra}: {got}");
        }
    }

    /// vLLM's `return_token_ids`: a reply's tokens' ids, the end token that ended it among them (as many as its completion tokens), and its prompt's; whole and
    /// streamed (a chat's prompt's in its role chunk, each chunk its own tokens'), a plain completion's in each choice.
    #[test]
    fn return_token_ids_gives_the_replys_and_the_prompts_ids() {
        let addr = serve_script("Hello world");
        let ids = |v: &Value| -> Vec<u64> { v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect() };
        let chat =
            |extra: &str| call(addr, "/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"return_token_ids":true{extra}}}"#)).1;
        let d = json::parse(&chat("")).unwrap();
        assert_eq!((ids(at(&d, &["choices", "0", "token_ids"])), at(&d, &["usage", "completion_tokens"]).as_u64()), (vec![1, 2, 3, 0], Some(4)), "{d:?}");
        let prompt = ids(at(&d, &["prompt_token_ids"]));
        assert_eq!(Some(prompt.len() as u64), at(&d, &["usage", "prompt_tokens"]).as_u64());
        let ev = events(&chat(r#","stream":true"#));
        assert_eq!(ids(at(&ev[0], &["prompt_token_ids"])), prompt);
        let streamed: Vec<u64> = ev.iter().filter_map(|e| e.get("choices")?.as_array()?.first()?.get("token_ids")).flat_map(ids).collect();
        assert_eq!(streamed, vec![1, 2, 3, 0]);
        let c = json::parse(&call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2,"return_token_ids":true}"#).1).unwrap();
        assert_eq!((ids(at(&c, &["choices", "0", "token_ids"])), ids(at(&c, &["choices", "0", "prompt_token_ids"])).len()), (vec![1, 2], 1));
        let (st, body) = call(addr, "/v1/completions", r#"{"prompt":"hi","return_token_ids":1}"#);
        assert!(st == 400 && body.contains("`return_token_ids` must be true or false."), "{body}");
    }

    /// #583's request that goes on with a reply another server began (`glyd_resume_token_ids`): the tokens after the reply's first five are the ones
    /// the whole reply has there, greedy and drawn with a seed (the generator is where it was); none of the five is sent again; the usage counts the
    /// whole reply and `max_tokens` bounds it; whole and streamed. What it refuses, in words.
    #[test]
    fn a_reply_another_server_began_is_gone_on_with_from_its_tokens() {
        let addr = serve_fake(Fake::new(64, 32), None, 2);
        let ids = |v: &Value| -> Vec<u64> { v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect() };
        for sampling in [r#""temperature":0"#, r#""temperature":1.0,"seed":7"#, r#""temperature":0.8,"top_p":0.9,"seed":11,"repetition_penalty":1.3"#] {
            let ask = |extra: &str| {
                let q = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":12,{sampling},"return_token_ids":true{extra}}}"#);
                call(addr, "/v1/chat/completions", &q)
            };
            let whole = json::parse(&ask("").1).unwrap();
            let all = ids(at(&whole, &["choices", "0", "token_ids"]));
            let text = at(&whole, &["choices", "0", "message", "content"]).as_str().unwrap().to_string();
            assert_eq!(all.len(), 12, "{whole:?}");
            let resume = format!(r#","glyd_resume_token_ids":{:?}"#, &all[..5]);
            // (not streamed: the whole reply, from all its tokens)
            let rest = json::parse(&ask(&resume).1).unwrap();
            assert_eq!(ids(at(&rest, &["choices", "0", "token_ids"])), all, "{sampling}: {rest:?}");
            assert_eq!(at(&rest, &["usage", "completion_tokens"]).as_u64(), Some(12), "{sampling}");
            assert_eq!(at(&rest, &["usage", "prompt_tokens"]).as_u64(), at(&whole, &["usage", "prompt_tokens"]).as_u64());
            assert_eq!(at(&rest, &["choices", "0", "message", "content"]).as_str(), Some(text.as_str()), "{sampling}");
            // (streamed: what follows, and no more)
            let tail: String = text.split_inclusive(' ').skip(6).collect::<String>().trim_end().to_string();
            let tail = format!(" {tail}");
            let ev = events(&ask(&format!(r#"{resume},"stream":true"#)).1);
            let streamed: Vec<u64> = ev.iter().filter_map(|e| e.get("choices")?.as_array()?.first()?.get("token_ids")).flat_map(ids).collect();
            assert_eq!(streamed, all[5..], "{sampling}");
            let said: String =
                ev.iter().filter_map(|e| e.get("choices")?.as_array()?.first()?.get("delta")?.get("content")?.as_str().map(str::to_string)).collect();
            assert_eq!(said, tail, "{sampling}");
        }
        let refused = |extra: &str, words: &str| {
            let q = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":4{extra}}}"#);
            let (st, body) = call(addr, "/v1/chat/completions", &q);
            assert!(st == 400 && body.contains(words), "{extra}: {st} {body}");
        };
        refused(r#","glyd_resume_token_ids":"1 2""#, "must be a list of at most");
        refused(r#","glyd_resume_token_ids":[1,-2]"#, "must be a list of at most");
        refused(r#","glyd_resume_token_ids":[1,2],"n":2,"temperature":1"#, "one prompt and n = 1");
        refused(r#","glyd_resume_token_ids":[4000000]"#, "past the model's vocabulary");
        refused(r#","glyd_resume_token_ids":[1,2,3,4]"#, "and max_tokens is 4");
        refused(r#","glyd_resume_token_ids":[1],"continue_final_message":true"#, "not with continue_final_message");
    }

    /// vLLM's `stream_options.continuous_usage_stats` (with `include_usage`; refused before): every chunk says the usage so far, the role's chunk none of the
    /// reply's tokens, each delta's the tokens up to it, then the last chunk's as before; without `include_usage` it does nothing.
    #[test]
    fn continuous_usage_stats_say_the_usage_in_every_chunk() {
        let addr = serve_fake(Fake::new(64, 32), None, 2);
        let ask = |options: &str| {
            let q = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":4,"temperature":0,"stream":true,"stream_options":{options}}}"#);
            events(&call(addr, "/v1/chat/completions", &q).1)
        };
        let ev = ask(r#"{"include_usage":true,"continuous_usage_stats":true}"#);
        let usage = |k: &str| -> Vec<u64> { ev.iter().filter_map(|e| e.get("usage")?.get(k)?.as_u64()).collect() };
        assert_eq!(usage("completion_tokens"), vec![0, 1, 2, 3, 4, 4, 4], "{ev:?}");
        let prompt = usage("prompt_tokens");
        assert!(prompt.len() == 7 && prompt.iter().all(|&p| p == prompt[0] && p > 0), "{prompt:?}");
        assert!(ask(r#"{"continuous_usage_stats":true}"#).iter().all(|e| e.get("usage").is_none()));
    }

    /// Log-probabilities as vLLM gives them (`raw_logprobs`): of the model's own row, whatever the draw; a chat's list per token with the likeliest tokens, a plain completion's in the legacy form; the same streamed and not; the end-of-sequence
    /// token's among them and counted; and the refusals in vLLM's words.
    #[test]
    fn log_probabilities_through_the_api() {
        let lse = (10f64.exp() + 5f64.exp() + 2046.0 * (-5f64).exp()).ln();
        for gpu_top in [true, false] {
            let mut f = Fake::new(64, 32);
            f.gpu_top = gpu_top;
            let addr = serve_fake(f, None, 4);
            let q = r#""messages":[{"role":"user","content":"hello there"}],"max_tokens":5,"temperature":0"#;
            let (st, body) = call(addr, "/v1/chat/completions", &format!("{{{q},\"logprobs\":true,\"top_logprobs\":2}}"));
            assert_eq!(st, 200, "{body}");
            let d = json::parse(&body).unwrap();
            let content = at(&d, &["choices", "0", "logprobs", "content"]).as_array().unwrap().to_vec();
            assert_eq!(content.len(), 5, "{body}");
            assert_eq!(at(&d, &["usage", "completion_tokens"]), &Value::Number("5".into()));
            for e in &content {
                // the likeliest token is the chosen one (greedy), 10.0 of the row; the second is the token after it, 5.0
                assert!((f64_of(at(e, &["logprob"])) - (10.0 - lse)).abs() < 1e-6, "gpu_top {gpu_top}: {e:?}");
                let top = at(e, &["top_logprobs"]).as_array().unwrap();
                assert_eq!(top.len(), 2);
                assert_eq!(at(&top[0], &["token"]), at(e, &["token"]));
                assert!((f64_of(at(&top[1], &["logprob"])) - (5.0 - lse)).abs() < 1e-6);
                assert!(at(e, &["bytes"]).as_array().unwrap().len() >= 2);
            }
            let tokens: Vec<String> = content.iter().map(|e| at(e, &["token"]).as_str().unwrap().to_string()).collect();
            assert_eq!(at(&d, &["choices", "0", "message", "content"]).as_str().unwrap(), tokens.concat(), "the text is the tokens'");
            // `logprobs: true` alone lists the chosen token and no others
            let (_, body) = call(addr, "/v1/chat/completions", &format!("{{{q},\"logprobs\":true}}"));
            let d = json::parse(&body).unwrap();
            assert_eq!(at(&d, &["choices", "0", "logprobs", "content", "0", "top_logprobs"]), &Value::Array(vec![]));
            // none asked for: none sent
            let (_, body) = call(addr, "/v1/chat/completions", &format!("{{{q}}}"));
            assert_eq!(at(&json::parse(&body).unwrap(), &["choices", "0", "logprobs"]), &Value::Null);
            // streamed: the same entries, in the chunks that carry their text, the last with the finish reason
            let (st, body) = call(addr, "/v1/chat/completions", &format!("{{{q},\"logprobs\":true,\"top_logprobs\":2,\"stream\":true}}"));
            assert_eq!(st, 200);
            let ev = events(&body);
            assert_eq!(ev.last().unwrap(), &Value::String("[DONE]".into()));
            let mut streamed = Vec::new();
            for e in &ev[..ev.len() - 1] {
                if let Some(l) =
                    e.get("choices").and_then(|c| c.as_array()).and_then(|c| c.first()).and_then(|c| c.get("logprobs")).and_then(|l| l.get("content"))
                {
                    streamed.extend(l.as_array().unwrap().iter().map(|x| at(x, &["token"]).as_str().unwrap().to_string()));
                }
            }
            assert_eq!(streamed, tokens, "gpu_top {gpu_top}");
            // a plain completion: the legacy lists
            let (st, body) = call(addr, "/v1/completions", r#"{"prompt":"hello there","max_tokens":4,"temperature":0,"logprobs":2}"#);
            assert_eq!(st, 200, "{body}");
            let d = json::parse(&body).unwrap();
            let l = at(&d, &["choices", "0", "logprobs"]);
            assert_eq!(at(l, &["tokens"]).as_array().unwrap().len(), 4);
            let offsets: Vec<f64> = at(l, &["text_offset"]).as_array().unwrap().iter().map(f64_of).collect();
            assert_eq!(offsets[0], 0.0);
            assert!(offsets.windows(2).all(|w| w[1] > w[0]));
            assert!((f64_of(at(l, &["token_logprobs", "0"])) - (10.0 - lse)).abs() < 1e-6);
            assert_eq!(at(l, &["top_logprobs", "0"]).as_object().unwrap().len(), 2);
            // (the token itself is always listed, as OpenAI's API and vLLM have it: alone where none of the likeliest was asked for, one more than were asked for
            // where it is not one of them)
            for (extra, most) in [(r#""logprobs":0"#, 1), (r#""logprobs":1,"temperature":2,"top_k":100,"seed":7"#, 2)] {
                let (_, body) = call(addr, "/v1/completions", &format!(r#"{{"prompt":"hello there","max_tokens":40,"ignore_eos":true,{extra}}}"#));
                let d = json::parse(&body).unwrap();
                let l = at(&d, &["choices", "0", "logprobs"]);
                let list = |k: &str| at(l, &[k]).as_array().unwrap().to_vec();
                let mut longest = 0;
                for ((t, x), top) in list("tokens").iter().zip(list("token_logprobs")).zip(list("top_logprobs")) {
                    assert_eq!(top.get(t.as_str().unwrap()), Some(&x), "{extra}: {body}");
                    longest = longest.max(top.as_object().unwrap().len());
                }
                assert_eq!(longest, most, "{extra}: {body}");
            }
            // the refusals, in vLLM's words
            for (path, extra, want) in [
                ("/v1/chat/completions", r#""logprobs":true,"top_logprobs":21"#, "greater than max allowed: 20"),
                ("/v1/chat/completions", r#""top_logprobs":2"#, "`logprobs` must be set to true"),
                ("/v1/chat/completions", r#""logprobs":true,"top_logprobs":-3"#, "must be a positive value or -1"),
                ("/v1/chat/completions", r#""logprobs":true,"top_logprobs":"two""#, "must be an integer"),
                ("/v1/completions", r#""logprobs":21,"prompt":"x""#, "greater than max allowed: 20"),
            ] {
                let (st, body) = call(addr, path, &format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],{extra}}}"));
                assert!(st == 400 && body.contains(want), "{extra}: {st} {body}");
            }
        }
    }

    /// `--max-logprobs`: the cap on the likeliest tokens a place's log-probabilities list (20 unless the operator sets one), a request past it refused in vLLM's words,
    /// a chat's `top_logprobs` and a completion's `logprobs` alike; -1 asks for the whole vocabulary, past any cap.
    #[test]
    fn the_operator_caps_the_log_probabilities() {
        let v = |t: &str| json::parse(t).unwrap();
        assert_eq!(max_logprobs(), MAX_LOGPROBS);
        assert_eq!(logprobs_asked(&v(r#"{"logprobs":true,"top_logprobs":30}"#), true, 1000, 50), Ok(Some(30)));
        assert_eq!(
            logprobs_asked(&v(r#"{"logprobs":true,"top_logprobs":6}"#), true, 1000, 5).unwrap_err(),
            "Requested sample logprobs of 6, which is greater than max allowed: 5"
        );
        assert!(logprobs_asked(&v(r#"{"logprobs":7}"#), false, 1000, 5).unwrap_err().ends_with("max allowed: 5"));
        assert!(logprobs_asked(&v(r#"{"logprobs":true,"top_logprobs":-1}"#), true, 1000, 500).unwrap_err().contains("of 1000"));
        assert_eq!(logprobs_asked(&v(r#"{"logprobs":true}"#), true, 1000, 0), Ok(Some(0)), "a cap of 0: the chosen token's alone");
    }

    /// The end-of-sequence token is a token of the reply with a log-probability of its own, and counted in the usage, as vLLM counts it; the text has none of it.
    #[test]
    fn the_end_token_is_counted_and_has_log_probabilities() {
        let mut probe = Fake::new(64, 32);
        probe.eos = vec![0];
        let addr = serve_fake(probe, None, 4);
        let q = r#""messages":[{"role":"user","content":"hello there"}],"temperature":0"#;
        let (_, body) = call(addr, "/v1/chat/completions", &format!("{{{q},\"max_tokens\":4,\"logprobs\":true}}"));
        let d = json::parse(&body).unwrap();
        let first_four: Vec<String> =
            at(&d, &["choices", "0", "logprobs", "content"]).as_array().unwrap().iter().map(|e| at(e, &["token"]).as_str().unwrap().to_string()).collect();
        // the model's fourth token is an end token for a server whose model ends there: the same prompt, the end token among the model's
        let fourth_id: usize = first_four[3].trim().trim_start_matches('w').parse().unwrap();
        let mut f = Fake::new(64, 32);
        f.eos = vec![fourth_id as i64];
        let addr = serve_fake(f, None, 4);
        let (st, body) = call(addr, "/v1/chat/completions", &format!("{{{q},\"max_tokens\":50,\"logprobs\":true}}"));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        assert_eq!(at(&d, &["choices", "0", "finish_reason"]).as_str(), Some("stop"));
        let list = at(&d, &["choices", "0", "logprobs", "content"]).as_array().unwrap();
        let text = at(&d, &["choices", "0", "message", "content"]).as_str().unwrap();
        // (the first three tokens, or fewer where the end token shows earlier)
        let n_text = text.matches('w').count();
        assert_eq!(list.len(), n_text + 1, "the end token's own entry comes last: {body}");
        assert_eq!(at(&d, &["usage", "completion_tokens"]), &Value::Number((n_text + 1).to_string()), "the end token is counted");
        assert!(at(list.last().unwrap(), &["token"]).as_str().unwrap().trim() == format!("w{fourth_id}"));
    }

    /// Several choices from one prompt: each with its own index and finish reason and its own draws (the seed of choice i is the request's plus i, as vLLM's; none given, each its own), the prompt run once and its
    /// blocks found in the cache by the others, the usage counting the prompt once and every choice's tokens, the same streamed and whole, and the limits in vLLM's words.
    #[test]
    fn several_choices_from_one_prompt() {
        let f = Fake::new(64, 32);
        let ran = f.prefilled.clone();
        let addr = serve_fake(f, None, 4);
        let prompt = "w ".repeat(100); // 100 tokens
        let q = |extra: &str| format!("{{\"prompt\":\"{prompt}\",\"max_tokens\":12,\"temperature\":2.0,\"top_k\":20{extra}}}");
        let texts = |body: &str| -> Vec<String> {
            at(&json::parse(body).unwrap(), &["choices"]).as_array().unwrap().iter().map(|c| at(c, &["text"]).as_str().unwrap().to_string()).collect()
        };
        let before = ran.load(Relaxed);
        let (st, body) = call(addr, "/v1/completions", &q(",\"n\":4,\"seed\":7"));
        assert_eq!(st, 200, "{body}");
        // the first choice runs the prompt (100 tokens); each of the three others finds its six full blocks (96 tokens) and runs the last four
        assert_eq!(ran.load(Relaxed) - before, 100 + 3 * 4, "the prompt was not shared");
        let d = json::parse(&body).unwrap();
        let cs = at(&d, &["choices"]).as_array().unwrap();
        assert_eq!(cs.len(), 4);
        for (i, c) in cs.iter().enumerate() {
            assert_eq!(at(c, &["index"]), &Value::Number(i.to_string()));
            assert_eq!(at(c, &["finish_reason"]).as_str(), Some("length"));
        }
        assert_eq!(
            (at(&d, &["usage", "prompt_tokens"]), at(&d, &["usage", "completion_tokens"]), at(&d, &["usage", "total_tokens"])),
            (&Value::Number("100".into()), &Value::Number("48".into()), &Value::Number("148".into())),
            "{body}"
        );
        let t = texts(&body);
        assert!(t.iter().any(|x| x != &t[0]), "four choices of one text: {t:?}");
        // the same seed, the same four texts; another seed, other texts
        assert_eq!(texts(&call(addr, "/v1/completions", &q(",\"n\":4,\"seed\":7")).1), t);
        assert_ne!(texts(&call(addr, "/v1/completions", &q(",\"n\":4,\"seed\":8")).1), t);
        // choice i alone, with the seed 7 + i, is the choice i (the seeds are what makes the choices apart)
        for i in 0..4u64 {
            assert_eq!(texts(&call(addr, "/v1/completions", &q(&format!(",\"seed\":{}", 7 + i))).1), vec![t[i as usize].clone()], "choice {i}");
        }
        // no seed: the choices differ from each other, and a second request from the first (a draw: here a choice is all the likeliest
        // tokens about one time in three, so three choices alike come about one request in 25; up to 5 requests are made for one that differs)
        let draw = || texts(&call(addr, "/v1/completions", &q(",\"n\":3")).1);
        let ta = (0..5).map(|_| draw()).find(|t| t.iter().any(|x| x != &t[0]));
        let tb = draw();
        assert!(ta.as_ref().is_some_and(|ta| ta != &tb), "{ta:?} {tb:?}");
        // streamed: a role chunk for each choice first, then deltas that carry their index, each choice ended once, the usage, [DONE]; each choice's text is the whole answer's
        let chat = r#""messages":[{"role":"user","content":"hello there"}],"max_tokens":12,"temperature":2.0,"top_k":20,"n":3,"seed":11"#;
        let (st, body) = call(addr, "/v1/chat/completions", &format!("{{{chat},\"stream\":true,\"stream_options\":{{\"include_usage\":true}}}}"));
        assert_eq!(st, 200, "{body}");
        let ev = events(&body);
        assert_eq!(ev.last().unwrap(), &Value::String("[DONE]".into()));
        let first: Vec<String> = ev[..3]
            .iter()
            .map(|e| format!("{}:{}", f64_of(at(e, &["choices", "0", "index"])), at(e, &["choices", "0", "delta", "role"]).as_str().unwrap()))
            .collect();
        assert_eq!(first, vec!["0:assistant", "1:assistant", "2:assistant"]);
        let (mut built, mut finishes) = (vec![String::new(); 3], vec![0; 3]);
        for e in &ev[3..ev.len() - 2] {
            let c = at(e, &["choices", "0"]);
            let i: usize = match at(c, &["index"]) {
                Value::Number(n) => n.parse().unwrap(),
                _ => unreachable!(),
            };
            if let Some(t) = c.get("delta").and_then(|d| d.get("content")).and_then(Value::as_str) {
                built[i].push_str(t);
            }
            if c.get("finish_reason").and_then(Value::as_str).is_some() {
                finishes[i] += 1;
            }
        }
        assert_eq!(finishes, vec![1, 1, 1]);
        let usage = ev[ev.len() - 2].get("usage").expect("a usage chunk before [DONE]");
        assert_eq!((at(usage, &["completion_tokens"]), ev[ev.len() - 2].get("choices").unwrap()), (&Value::Number("36".into()), &Value::Array(vec![])));
        let (_, whole) = call(addr, "/v1/chat/completions", &format!("{{{chat}}}"));
        let whole: Vec<String> = at(&json::parse(&whole).unwrap(), &["choices"])
            .as_array()
            .unwrap()
            .iter()
            .map(|c| at(c, &["message", "content"]).as_str().unwrap().to_string())
            .collect();
        assert_eq!(built, whole, "streamed and whole choices are the same texts");
        // the limits: the request's own, 64 sequences (12 are served by 4 users, 8 waiting: no 8-row bound), none or fewer than one is wrong, and greedy
        // draws are all one text
        let (st, body) = call(addr, "/v1/completions", &q(",\"n\":12"));
        assert_eq!((st, texts(&body).len()), (200, 12), "{body}");
        for (extra, want) in [
            (",\"n\":65", "n must be at most 64, got 65"),
            (",\"n\":0", "n must be at least 1, got 0"),
            (",\"n\":2.5", "`n` must be an integer"),
            (",\"n\":2,\"temperature\":0", "n must be 1 when using greedy sampling, got 2"),
        ] {
            let (st, body) = call(addr, "/v1/completions", &format!("{{\"prompt\":\"{prompt}\",\"max_tokens\":4{extra}}}"));
            assert!(st == 400 && body.contains(want), "{extra}: {st} {body}");
        }
    }

    /// A request as text, and the whole answer: (status, the header block in lower case, the body).
    fn ask(addr: std::net::SocketAddr, method: &str, path: &str, headers: &[(&str, &str)]) -> (u16, String, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        let h: String = headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
        c.write_all(format!("{method} {path} HTTP/1.1\r\n{h}Connection: close\r\n\r\n").as_bytes()).unwrap();
        let mut raw = Vec::new();
        c.read_to_end(&mut raw).unwrap();
        let raw = String::from_utf8(raw).unwrap();
        let (head, body) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), head.to_lowercase(), body.to_string())
    }

    /// The server on this computer's own address, as the Python server's page guard was (glyd_gpu/page.py of the releases before v0.36.0): the Host must be localhost, 127.0.0.1 or [::1] (421 for another name:
    /// a page whose DNS points at this computer, the page too), the Origin the server's own, `http://` and the Host (403, another page's script, a preflight too); programs that send no Origin and an address as
    /// their Host (curl, the OpenAI libraries, Open WebUI's server) are answered, and so is the server's own page.
    #[test]
    fn this_computers_own_address_answers_its_own_page_and_programs() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen("127.0.0.1:0", "m", 4096, None, true, tx).unwrap();
        let status = |method: &str, path: &str, h: &[(&str, &str)]| ask(addr, method, path, h).0;
        for host in ["localhost:8000", "127.0.0.1:8000", "[::1]:8000", "LocalHost:8000", "localhost", "[::1]", "localhost:"] {
            assert_eq!(status("GET", "/v1/models", &[("Host", host)]), 200, "{host}");
            assert_eq!(status("GET", "/health", &[("Host", host)]), 200, "{host}");
        }
        // the names a container has for this computer (Open WebUI in Docker Desktop reaches the server by one): answered; the Origin is judged as for any Host
        for host in [
            "host.docker.internal:8000",
            "host.containers.internal:8000",
            "Host.Docker.Internal",
            "host.docker.internal.evil.example:8000",
            "xhost.docker.internal:8000",
        ] {
            let want = if host.to_ascii_lowercase().contains("evil") || host.starts_with('x') { 421 } else { 200 };
            assert_eq!(status("GET", "/v1/models", &[("Host", host)]), want, "{host}");
        }
        assert_eq!(status("GET", "/v1/models", &[("Host", "host.docker.internal:8000"), ("Origin", "http://host.docker.internal:8000")]), 200);
        assert_eq!(status("GET", "/v1/models", &[("Host", "host.docker.internal:8000"), ("Origin", "http://evil.example")]), 403);
        // (HTTP/1.0 and a client with no Host: nothing to refuse for it)
        assert_eq!(status("GET", "/v1/models", &[]), 200);
        // the page's own requests: the Origin is `http://` and the Host, in any case
        assert_eq!(status("GET", "/v1/models", &[("Host", "localhost:8000"), ("Origin", "http://localhost:8000")]), 200);
        assert_eq!(status("GET", "/v1/models", &[("Host", "127.0.0.1:8000"), ("Origin", "http://127.0.0.1:8000")]), 200);
        assert_eq!(status("GET", "/v1/models", &[("Host", "localhost:8000"), ("Origin", "HTTP://LOCALHOST:8000")]), 200);
        assert_eq!(status("GET", "/", &[("Host", "localhost:8000")]), 200);
        // a name that is not this computer's: the rebinding page's own, whatever the path (the page is not answered to it either)
        for host in [
            "evil.example",
            "evil.example:8000",
            "localhost.evil.example:8000",
            "127.0.0.1.evil.example",
            "192.168.1.5:8000",
            "0.0.0.0:8000",
            "localhost.:8000",
            "[::1",
            "[::2]:8000",
            "[fe80::1]:8000",
        ] {
            for path in ["/v1/models", "/", "/health", "/stats"] {
                let (st, _, body) = ask(addr, "GET", path, &[("Host", host)]);
                assert_eq!(st, 421, "{host} {path}");
                let e = json::parse(&body).unwrap();
                assert_eq!((at(&e, &["error", "type"]).as_str(), f64_of(at(&e, &["error", "code"]))), (Some("Forbidden"), 421.0));
                assert!(at(&e, &["error", "message"]).as_str().unwrap().contains(&format!("{:?}", host).replace('"', "")), "{body}");
            }
        }
        // an Origin that is not the server's own: another site's script, another port, another scheme, another way of writing the address, `null`, a name that begins as the Host
        for origin in [
            "http://evil.example",
            "https://localhost:8000",
            "http://localhost:5173",
            "http://127.0.0.1:8000",
            "null",
            "http://localhost:8000.evil.example",
            "http://",
        ] {
            let (st, _, body) = ask(addr, "POST", "/v1/chat/completions", &[("Host", "localhost:8000"), ("Origin", origin), ("Content-Length", "0")]);
            assert_eq!(st, 403, "{origin}");
            assert_eq!(at(&json::parse(&body).unwrap(), &["error", "type"]).as_str(), Some("Forbidden"));
            assert_eq!(status("GET", "/v1/models", &[("Host", "localhost:8000"), ("Origin", origin)]), 403, "{origin}");
        }
        // an Origin with no Host to be the origin of
        assert_eq!(status("GET", "/v1/models", &[("Origin", "http://localhost:8000")]), 403);
        // the Host is judged first: a name that is not ours is 421 whatever the Origin
        assert_eq!(status("GET", "/v1/models", &[("Host", "evil.example"), ("Origin", "http://evil.example")]), 421);
        // the preflight of another site's script is refused (the page's own requests have none)
        let pre = [("Host", "localhost:8000"), ("Origin", "http://evil.example"), ("Access-Control-Request-Method", "POST")];
        assert_eq!(status("OPTIONS", "/v1/chat/completions", &pre), 403);
        assert_eq!(
            status(
                "OPTIONS",
                "/v1/chat/completions",
                &[("Host", "evil.example"), ("Origin", "http://evil.example"), ("Access-Control-Request-Method", "POST")]
            ),
            421
        );
        // a preflight of the server's own origin, as the CORS middleware of vLLM answers it (the origins are the three addresses at the server's port); one of the right form for the Host but not this port, or for a method
        // there is none of, is 400
        let own = format!("http://localhost:{}", addr.port());
        let host = format!("localhost:{}", addr.port());
        let (st, head, body) = ask(
            addr,
            "OPTIONS",
            "/v1/chat/completions",
            &[("Host", &host), ("Origin", &own), ("Access-Control-Request-Method", "POST"), ("Access-Control-Request-Headers", "content-type,authorization")],
        );
        assert_eq!((st, body.as_str()), (200, "OK"));
        for line in [
            format!("access-control-allow-origin: {}", own.to_lowercase()),
            "access-control-allow-methods: delete, get, head, options, patch, post, put".to_string(),
            "access-control-allow-headers: content-type,authorization".to_string(),
            "access-control-max-age: 600".to_string(),
            "vary: origin".to_string(),
        ] {
            assert!(head.contains(&line), "{line} in {head}");
        }
        let (st, head, body) = ask(
            addr,
            "OPTIONS",
            "/v1/chat/completions",
            &[("Host", "localhost:8000"), ("Origin", "http://localhost:8000"), ("Access-Control-Request-Method", "POST")],
        );
        assert_eq!((st, body.as_str(), head.contains("access-control-allow-origin")), (400, "Disallowed CORS origin", false));
        let (st, _, body) = ask(addr, "OPTIONS", "/v1/chat/completions", &[("Host", &host), ("Origin", &own), ("Access-Control-Request-Method", "TRACE")]);
        assert_eq!((st, body.as_str()), (400, "Disallowed CORS method"));
        // an OPTIONS with no question is an ordinary request (an API path does not take it)
        assert_eq!(status("OPTIONS", "/v1/chat/completions", &[("Host", &host)]), 405);
        // the answers to the server's own origin carry its CORS line; those to a program that sends no Origin carry none
        let (_, head, _) = ask(addr, "GET", "/v1/models", &[("Host", &host), ("Origin", &own)]);
        assert!(head.contains(&format!("access-control-allow-origin: {}", own.to_lowercase())), "{head}");
        assert!(!ask(addr, "GET", "/v1/models", &[("Host", &host)]).1.contains("access-control"));
        // the page: its own headers (it may talk to its own origin only, is not framed, not sniffed), and HEAD answers them with no body
        let (st, head, body) = ask(addr, "GET", "/", &[("Host", &host)]);
        assert_eq!(st, 200);
        assert!(body.contains("<html") || body.contains("<!DOCTYPE") || body.contains("<!doctype"));
        assert_eq!(body, page_for(&host, over_ssh()));
        for want in ["content-security-policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; font-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'", "x-content-type-options: nosniff", "referrer-policy: no-referrer"] {
            assert!(head.contains(want), "{want} in {head}");
        }
        let (st, head, body) = ask(addr, "HEAD", "/", &[("Host", &host)]);
        assert_eq!((st, body.as_str(), head.contains("content-length")), (200, "", true));
        // (its letters: each file that the page names is this server's own, and no address of another computer is in the page's style)
        let style = &PAGE[PAGE.find("<style>").unwrap()..PAGE.find("</style>").unwrap()];
        let named: Vec<&str> = style.split("url(").skip(1).filter_map(|s| s.split(')').next()).collect();
        assert_eq!(named, ["/fonts/inter.woff2", "/fonts/openmono.woff2"]);
        assert!(!style.contains("http"));
        for f in named {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(format!("GET {f} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
            let mut got = Vec::new();
            c.read_to_end(&mut got).unwrap();
            let head = String::from_utf8_lossy(&got[..got.len().min(400)]).to_lowercase();
            assert!(head.starts_with("http/1.1 200") && head.contains("content-type: font/woff2") && got.ends_with(font(f).unwrap()), "{f}: {head}");
            assert!(font(f).unwrap().starts_with(b"wOF2"), "{f}");
        }
        assert_eq!(ask(addr, "GET", "/fonts/another.woff2", &[("Host", &host)]).0, 404);
        // (their owners are named where the licence asks for it, with its text)
        let notice = include_str!("../../NOTICE");
        for of in ["The Inter Project Authors", "Renzhi Li", "Ahmed Hatem", "2026, Anomaly", "SIL OPEN FONT LICENSE Version 1.1", "PERMISSION AND CONDITIONS"] {
            assert!(notice.contains(of), "{of}");
        }
    }

    /// The page says where the model runs, and that nothing typed leaves the reader's computer only to one who asked at that computer's own address: a reader on
    /// another computer is told which one has the model, and one who may be at the end of an SSH tunnel is told nothing. A name that is not one is not repeated.
    #[test]
    fn the_page_says_where_the_model_runs_to_whoever_reads_it() {
        let line = |host: &str, far: bool| {
            let page = page_for(host, far);
            assert_eq!(page.matches("id=\"where\"").count(), 1);
            page.split_once("<p id=\"where\"").unwrap().1.split_once("</p>").unwrap().0.to_string()
        };
        // (nothing stands there for a reader at this computer until the script has looked at the address in the browser)
        for here in ["localhost:8000", "127.0.0.1:8000", "[::1]:8000", "localhost"] {
            assert_eq!(line(here, false), " data-here=\"The model runs on this computer. Nothing you type leaves it.\">", "{here}");
            assert_eq!(line(here, true), ">", "{here}");
        }
        let script = PAGE.split_once("const where = ").unwrap().1;
        assert!(
            script.starts_with(
                "$('#where'), at = location.hostname, here = /^(localhost|.+\\.localhost|127(\\.\\d{1,3}){3}|\\[::1\\])$/.test(at);\n\
                 if (where.dataset.here) where.textContent = here ? where.dataset.here : 'The model runs on ' + at + '. What you type goes to that computer.';\n"
            ),
            "the promise is shown without a look at the address"
        );
        assert_eq!(PAGE.matches("dataset.here").count(), 2);
        for (there, name) in
            [("gpu-box.lan:8000", "gpu-box.lan"), ("192.168.1.5:8000", "192.168.1.5"), ("[fd00::5]:8000", "fd00::5"), ("glyd.example.com", "glyd.example.com")]
        {
            for far in [false, true] {
                assert_eq!(line(there, far), format!(">The model runs on {name}. What you type goes to that computer."), "{there}");
            }
        }
        for none in ["", "<script>alert(1)</script>", "a b", "x\"y"] {
            assert_eq!(line(none, false), ">", "{none}");
        }
        // (and over the wire, from a server that is open to the network)
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen("127.0.0.1:0", "m", 4096, None, false, tx).unwrap();
        let page = ask(addr, "GET", "/", &[("Host", "192.168.1.5:8000")]).2;
        assert!(page.contains("The model runs on 192.168.1.5. What") && !page.contains("Nothing you type leaves"));
    }

    /// The list of models has the catalog's name of the one that is served, for a program and for the page to show; its id is as it was.
    #[test]
    fn a_model_is_shown_by_the_catalogs_name() {
        let shown = |name: &str| {
            let v = json::parse(&model_json(name, 4096)).unwrap();
            assert_eq!(v.get("id").and_then(Value::as_str), Some(name));
            v.get("display_name").and_then(Value::as_str).unwrap().to_string()
        };
        for (name, short) in [
            ("ibm-granite/granite-4.2-3b", "granite4.2:3b"),
            ("ibm-granite/granite-4.2-3b:wren", "granite4.2:3b:wren"),
            ("ibm-granite/granite-4.2-3b:penguin", "granite4.2:3b"),
            ("glyd/granite-4.2-3b-linnet", "granite4.2:3b:linnet"),
            ("org/another", "org/another"),
            ("org/another:kestrel", "org/another:kestrel"),
            ("my-own-name", "my-own-name"),
        ] {
            assert_eq!(shown(name), short, "{name}");
        }
    }

    /// A server that is open to the network (a bound address that is not this computer's own, which it needs a key or `--insecure-no-auth` to start on): the Host is any name the computer has, but CORS is off, there is
    /// no `*` anywhere: a script of another origin is refused (403, a preflight too), and only the page's own origin (`http(s)://` and the Host) is answered.
    #[test]
    fn an_open_server_has_cors_off() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen("127.0.0.1:0", "m", 4096, None, false, tx).unwrap();
        let (st, head, _) = ask(addr, "GET", "/v1/models", &[("Host", "192.168.1.5:8000")]);
        assert_eq!(st, 200);
        assert!(!head.contains("access-control"), "{head}");
        assert_eq!(ask(addr, "GET", "/v1/models", &[("Host", "glyd.example.com"), ("Origin", "http://glyd.example.com")]).0, 200);
        assert_eq!(ask(addr, "GET", "/v1/models", &[("Host", "glyd.example.com"), ("Origin", "https://glyd.example.com")]).0, 200); // (behind a proxy that ends TLS)
        for origin in ["http://evil.example", "null", "http://localhost:5173"] {
            let (st, head, _) = ask(addr, "GET", "/v1/models", &[("Host", "192.168.1.5:8000"), ("Origin", origin)]);
            assert_eq!(st, 403, "{origin}");
            assert!(!head.contains("access-control-allow-origin"), "{head}");
        }
        let pre = [
            ("Host", "x:1"),
            ("Origin", "http://localhost:5173"),
            ("Access-Control-Request-Method", "POST"),
            ("Access-Control-Request-Headers", "authorization"),
        ];
        assert_eq!(ask(addr, "OPTIONS", "/v1/chat/completions", &pre).0, 403);
    }

    /// What the user lets in is exactly what they list: a page's origin gets CORS headers for itself (never `*`), a name gets past the Host check, and nothing else changes.
    #[test]
    fn what_the_user_lets_in_is_what_they_list() {
        let allowed = parse_access(Some("http://localhost:5173, HTTPS://App.Example.com"), Some("glyd.example.com, GLYD.lan:8000")).unwrap();
        assert_eq!(allowed.origins, ["http://localhost:5173", "https://app.example.com"]);
        assert_eq!(allowed.hosts, ["glyd.example.com", "glyd.lan"]);
        // on this computer's own address: the listed origin passes the Origin check and is answered for itself; an unlisted one is not
        assert_eq!(refusal_with("localhost:8000", "http://localhost:5173", true, false, &allowed), None);
        assert_eq!(refusal_with("localhost:8000", "https://app.example.com", true, false, &allowed), None);
        assert_eq!(refusal_with("localhost:8000", "http://evil.example", true, false, &allowed).unwrap().0, 403);
        assert_eq!(
            cors_headers_with(true, 8000, "http://localhost:5173", false, &allowed),
            "Access-Control-Allow-Origin: http://localhost:5173\r\nVary: Origin\r\n"
        );
        assert_eq!(cors_headers_with(true, 8000, "http://evil.example", false, &allowed), "");
        assert_eq!(cors_headers_with(false, 8000, "http://evil.example", false, &allowed), "");
        assert_eq!(
            cors_headers_with(false, 8000, "http://localhost:5173", false, &allowed),
            "Access-Control-Allow-Origin: http://localhost:5173\r\nVary: Origin\r\n"
        );
        // the Host: the listed names join the program's own; a name nobody listed is still 421
        assert_eq!(refusal_with("glyd.example.com:8000", "", true, false, &allowed), None);
        assert_eq!(refusal_with("glyd.lan", "", true, false, &allowed), None);
        assert_eq!(refusal_with("evil.example", "", true, false, &allowed).unwrap().0, 421);
        // the open server: any Host where none are listed; where some are, those and the computer's own
        assert_eq!(refusal_with("192.168.1.5:8000", "", false, false, &Access::default()), None);
        assert_eq!(refusal_with("glyd.example.com", "", false, false, &allowed), None);
        assert_eq!(refusal_with("localhost", "", false, false, &allowed), None);
        assert_eq!(refusal_with("192.168.1.5:8000", "", false, false, &allowed).unwrap().0, 421);
        // `*`, a path and a bare scheme are not origins
        for bad in ["*", "http://*", "http://a/b", "localhost:5173", "http://", "ftp://a", "http://a b"] {
            assert!(parse_access(Some(bad), None).is_err(), "{bad}");
        }
        assert!(parse_access(Some("http://localhost:3000,*"), None).is_err());
        for bad in ["a/b", "*.example.com", "http://a", "u@h"] {
            assert!(parse_access(None, Some(bad)).is_err(), "{bad}");
        }
        assert_eq!(parse_access(None, None).unwrap(), Access::default());
    }

    /// The defaults themselves: nothing is let in unless it is listed (no origin, no extra name), a server starts on this computer's own address, and an address that is not needs a key or the user's word.
    #[test]
    fn the_defaults_let_nothing_in() {
        assert_eq!(*access(), Access::default());
        for own in ["127.0.0.1", "localhost", "LOCALHOST", "[::1]", "::1", "127.1.2.3"] {
            assert!(is_loopback_addr(own), "{own}");
            assert_eq!(bind_refusal(own, false, false), None, "{own}");
        }
        for open in ["0.0.0.0", "::", "[::]", "192.168.1.5", "10.0.0.2", "example.com", "fe80::1", ""] {
            assert!(!is_loopback_addr(open), "{open}");
            let why = bind_refusal(open, false, false).unwrap_or_else(|| panic!("{open} was let start with no key"));
            assert!(why.contains("--insecure-no-auth") && why.contains("GLYD_API_KEY"), "{why}");
            assert_eq!(bind_refusal(open, true, false), None, "{open} with a key");
            assert_eq!(bind_refusal(open, false, true), None, "{open} with the user's word");
        }
        // the names a container has for this computer and its programs (Open WebUI in Docker Desktop, Kubernetes, WSL's Docker integration) are answered at the default address
        for host in [
            "host.docker.internal:3000",
            "gateway.docker.internal",
            "kubernetes.docker.internal",
            "host.containers.internal",
            "host.lima.internal",
            "host.minikube.internal",
        ] {
            assert_eq!(refusal_with(host, "", true, false, &Access::default()), None, "{host}");
        }
        assert_eq!(refusal_with("127.0.0.2:1", "", true, false, &Access::default()), None);
        // no CORS answer to any origin by default, the server's own page aside
        assert_eq!(cors_headers_with(true, 8000, "http://evil.example", false, &Access::default()), "");
        assert_eq!(cors_headers_with(false, 8000, "http://localhost:8000", false, &Access::default()), "");
        assert!(cors_headers_with(true, 8000, "http://localhost:8000", false, &Access::default()).contains("http://localhost:8000"));
        // (over TLS the server's own page is its https:// origin, and its http:// one is another's)
        assert!(cors_headers_with(true, 8000, "https://localhost:8000", true, &Access::default()).contains("https://localhost:8000"));
        assert_eq!(cors_headers_with(true, 8000, "https://localhost:8000", false, &Access::default()), "");
        assert_eq!(cors_headers_with(true, 8000, "http://localhost:8000", true, &Access::default()), "");
        assert_eq!(refusal_with("localhost:8000", "https://localhost:8000", true, true, &Access::default()), None);
        assert_eq!(refusal_with("localhost:8000", "https://localhost:8000", true, false, &Access::default()).unwrap().0, 403);
        assert_eq!(refusal_with("localhost:8000", "http://localhost:8000", true, true, &Access::default()).unwrap().0, 403);
    }

    /// The process's limit of open files raised (each test connection is two: a macOS default of 256 holds no thousand connections).
    #[cfg(unix)]
    pub(crate) fn raise_fd_limit(want: u64) {
        #[repr(C)]
        struct Rlimit {
            cur: u64,
            max: u64,
        }
        extern "C" {
            fn getrlimit(resource: i32, r: *mut Rlimit) -> i32;
            fn setrlimit(resource: i32, r: *const Rlimit) -> i32;
        }
        #[cfg(target_os = "macos")]
        const NOFILE: i32 = 8;
        #[cfg(not(target_os = "macos"))]
        const NOFILE: i32 = 7;
        let mut r = Rlimit { cur: 0, max: 0 };
        // SAFETY: getrlimit and setrlimit read and write the struct, which has the layout of rlimit on the 64-bit Unixes the tests run on.
        unsafe {
            if getrlimit(NOFILE, &mut r) == 0 && r.cur < want {
                r.cur = want.min(if r.max == 0 { want } else { r.max });
                setrlimit(NOFILE, &r);
            }
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn raise_fd_limit(_: u64) {}

    /// A server on a free port with the times given, for the tests of what the front end does with a slow client.
    fn listen_timed(times: Times, tx: Sender<Job>) -> std::net::SocketAddr {
        frontend::serve("127.0.0.1:0", move |port| Ctx {
            name: Arc::new("m".into()),
            window: 4096,
            key: Arc::new(None),
            local_only: true,
            port,
            tx,
            loading: Arc::new(AtomicBool::new(false)),
            life: Arc::default(),
            times,
            rt: crate::runtime::context::Context::new(),
            tls: None,
            conns: conns::unshared(),
        })
        .unwrap()
    }

    /// A listener with its own bounds of connections (`conns`) and key, and long times (the tests end their connections themselves), and its engine's queue.
    pub(crate) fn listen_bounded(conns: Arc<conns::Conns>, key: Option<&str>) -> (std::net::SocketAddr, std::sync::mpsc::Receiver<Job>) {
        listen_bounded_on("127.0.0.1:0", conns, key)
    }

    /// `listen_bounded` on `at` (host:port).
    fn listen_bounded_on(at: &str, conns: Arc<conns::Conns>, key: Option<&str>) -> (std::net::SocketAddr, std::sync::mpsc::Receiver<Job>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let long = Duration::from_secs(600);
        let key = Arc::new(key.map(key_digest));
        let addr = frontend::serve(at, move |port| Ctx {
            name: Arc::new("m".into()),
            window: 4096,
            key,
            local_only: true,
            port,
            tx,
            loading: Arc::new(AtomicBool::new(false)),
            life: Arc::default(),
            times: Times { handshake: HANDSHAKE_TIMEOUT, head: long, body: long, idle: long, ..Times::default() },
            rt: crate::runtime::context::Context::new(),
            tls: None,
            conns,
        })
        .unwrap();
        (addr, rx)
    }

    /// Waits up to 20 s for `what` to hold (a count the server's tasks change as they go).
    fn until(what: impl Fn() -> bool, why: &str) {
        let t = std::time::Instant::now();
        while !what() {
            assert!(t.elapsed() < Duration::from_secs(20), "{why}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A request from another loopback address (127.0.0.2, where this computer has one to send from: Linux), and its status.
    fn from_another(addr: std::net::SocketAddr, request: &[u8]) -> Option<u16> {
        #[cfg(unix)]
        {
            let mut c = tls::tests::connect_from(std::net::Ipv4Addr::new(127, 0, 0, 2), addr)?;
            c.write_all(request).unwrap();
            Some(raw_status(&mut c).0)
        }
        #[cfg(not(unix))]
        {
            let _ = (addr, request);
            None
        }
    }

    /// One address holds its share of the connections and no more (#1114): its next is answered 503 at once while another address is served, and a place
    /// it gives back is its own again.
    #[test]
    fn one_address_holds_its_share_of_the_connections() {
        let c = conns::Conns::new(conns::Limits { open: 64, per_address: 8, body_per_address: 0 });
        let (addr, _rx) = listen_bounded(c.clone(), None);
        let lo: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let mut held: Vec<TcpStream> = (0..8)
            .map(|_| {
                let mut k = TcpStream::connect(addr).unwrap();
                assert!(kept(&mut k, "/health").0.starts_with("HTTP/1.1 200"));
                k
            })
            .collect();
        assert_eq!(c.of(lo), 8);
        let mut over = TcpStream::connect(addr).unwrap();
        let (st, out) = raw_status(&mut over);
        assert!(st == 503 && out.contains("from this address") && out.contains("Retry-After: 1"), "{out}");
        if let Some(st) = from_another(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n") {
            assert_eq!(st, 200, "another address is served beside the share that is full");
        }
        drop(held.pop());
        until(|| c.of(lo) == 7, "the place given back");
        let mut again = TcpStream::connect(addr).unwrap();
        assert!(kept(&mut again, "/health").0.starts_with("HTTP/1.1 200"));
    }

    /// Where the listener is full, the kept connection that has waited longest for its next request gives way to the one that comes (#1114), and the others
    /// stay.
    #[test]
    fn at_the_bound_the_kept_connection_that_waited_longest_gives_way() {
        let c = conns::Conns::new(conns::Limits { open: 4, per_address: 0, body_per_address: 0 });
        let (addr, _rx) = listen_bounded(c.clone(), None);
        let mut held = Vec::new();
        for n in 1..=4 {
            let mut k = TcpStream::connect(addr).unwrap();
            assert!(kept(&mut k, "/health").0.starts_with("HTTP/1.1 200"));
            held.push(k);
            until(|| c.waiting() == n, "the kept connection waits for its next request");
        }
        // (the told connection's client never reads again: the server closes it all the same, within the bound)
        let t = std::time::Instant::now();
        let mut new = TcpStream::connect(addr).unwrap();
        new.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        assert_eq!(raw_status(&mut new).0, 200, "the newcomer is served");
        assert!(closed(&mut held[0]), "the oldest kept connection gave way");
        assert!(t.elapsed() < conns::GIVE_WAY + Duration::from_secs(2), "closed within the bound: {:?}", t.elapsed());
        for k in &mut held[1..] {
            assert!(kept(k, "/health").0.starts_with("HTTP/1.1 200"), "the others stay");
        }
    }

    /// The test process's sockets (Linux: /proc), or the child's of `pid`.
    #[cfg(target_os = "linux")]
    fn sockets_of(pid: u32) -> usize {
        std::fs::read_dir(format!("/proc/{pid}/fd"))
            .map(|d| d.filter_map(|e| std::fs::read_link(e.ok()?.path()).ok()).filter(|l| l.to_string_lossy().starts_with("socket:")).count())
            .unwrap_or(0)
    }

    /// Under a flood of connections, the sockets the server holds never pass its bound (#1114): counted as the system counts them, in a process of the
    /// server's own, while clients take places, keep them, send nothing, and come again where the listener is full. Its bound and the listener, and the
    /// one connection the accept loop holds while it makes room or turns it away, are all it ever has.
    #[cfg(target_os = "linux")]
    #[test]
    fn under_a_flood_the_sockets_open_never_pass_the_bound() {
        const CHILD: &str = "GLYD_CONNS_FLOOD_CHILD";
        const BOUND: usize = 32;
        if std::env::var_os(CHILD).is_some() {
            raise_fd_limit(4096);
            let (addr, _rx) = listen_bounded(conns::Conns::new(conns::Limits { open: BOUND, per_address: 0, body_per_address: 0 }), None);
            println!("\nPORT {}", addr.port());
            std::io::stdout().flush().unwrap();
            std::thread::sleep(Duration::from_secs(120));
            return;
        }
        raise_fd_limit(8192);
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["server::tests::under_a_flood_the_sockets_open_never_pass_the_bound", "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut out = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        let port = loop {
            line.clear();
            assert!(std::io::BufRead::read_line(&mut out, &mut line).unwrap() > 0, "the child said no port");
            // (the test harness says the test's name first, on the same line)
            if let Some(p) = line.split("PORT ").nth(1) {
                break p.trim().parse::<u16>().unwrap();
            }
        };
        let addr: std::net::SocketAddr = ([127, 0, 0, 1], port).into();
        let pid = child.id();
        let before = sockets_of(pid);
        let stop = Arc::new(AtomicBool::new(false));
        let most = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sampler = {
            let (stop, most) = (stop.clone(), most.clone());
            std::thread::spawn(move || {
                let mut looks = 0;
                while !stop.load(Ordering::SeqCst) {
                    most.fetch_max(sockets_of(pid), Ordering::SeqCst);
                    looks += 1;
                }
                looks
            })
        };
        // (eight clients: each takes places and keeps them, some with a request answered (they wait for their next), some sending nothing, and lets one
        // go now and then; 400 connections each at most, so as to leave the machine's ports to its other programs)
        let clients: Vec<_> = (0..8)
            .map(|n| {
                std::thread::spawn(move || {
                    let mut held = Vec::new();
                    let (mut served, mut refused) = (0, 0);
                    let end = std::time::Instant::now() + Duration::from_secs(3);
                    let mut i = 0usize;
                    while std::time::Instant::now() < end && i < 400 {
                        i += 1;
                        let Ok(mut c) = TcpStream::connect(addr) else { continue };
                        let _ = c.set_read_timeout(Some(Duration::from_secs(5)));
                        if (i + n) % 3 == 0 {
                            held.push(c);
                        } else if c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n").is_ok() {
                            let mut got = [0u8; 512];
                            match c.read(&mut got) {
                                Ok(n) if got[..n].starts_with(b"HTTP/1.1 200") => served += 1,
                                Ok(n) if got[..n].starts_with(b"HTTP/1.1 503") => refused += 1,
                                _ => {}
                            }
                            held.push(c);
                        }
                        if held.len() > 12 {
                            held.remove(0);
                        }
                    }
                    (served, refused)
                })
            })
            .collect();
        let (mut served, mut refused) = (0, 0);
        for c in clients {
            let (s, r) = c.join().unwrap();
            (served, refused) = (served + s, refused + r);
        }
        stop.store(true, Ordering::SeqCst);
        let looks = sampler.join().unwrap();
        let _ = child.kill();
        let _ = child.wait();
        let most = most.load(Ordering::SeqCst);
        assert!(served > BOUND && looks > 100, "a flood was made and watched: {served} served, {refused} refused, {looks} looks");
        assert!(
            most <= before + BOUND + 1,
            "the server held {most} sockets, {before} before the flood, a bound of {BOUND} ({served} served, {refused} refused)"
        );
    }

    /// One address holds its share of the bytes of request bodies (#1114): past it its next body is refused 503 while another address's is read, and what a
    /// request held comes back when it goes.
    #[test]
    fn one_address_holds_its_share_of_the_bodies() {
        let c = conns::Conns::new(conns::Limits { open: 64, per_address: 0, body_per_address: 1000 });
        let (addr, _rx) = listen_bounded(c.clone(), None);
        let lo: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let mut slow = TcpStream::connect(addr).unwrap();
        slow.write_all(b"POST /nothing HTTP/1.1\r\nHost: localhost\r\nContent-Length: 900\r\n\r\n").unwrap();
        slow.write_all(&[b'a'; 800]).unwrap();
        until(|| c.bodies_of(lo) == 800, "the body held as it came");
        let mut next = TcpStream::connect(addr).unwrap();
        next.write_all(b"POST /nothing HTTP/1.1\r\nHost: localhost\r\nContent-Length: 300\r\n\r\n").unwrap();
        next.write_all(&[b'b'; 300]).unwrap();
        let (st, out) = raw_status(&mut next);
        assert!(st == 503 && out.contains("this address holds as many request bodies"), "{out}");
        let whole = [&b"POST /nothing HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 300\r\n\r\n"[..], &[b'c'; 300]].concat();
        if let Some(st) = from_another(addr, &whole) {
            assert_ne!(st, 503, "another address's body is read");
        }
        drop(slow);
        until(|| c.bodies_of(lo) == 0, "the slow request's share given back");
        let mut after = TcpStream::connect(addr).unwrap();
        after.write_all(&whole).unwrap();
        assert_ne!(raw_status(&mut after).0, 503);
    }

    /// A request's body and its count are one (#1443): on every route that takes a JSON body, the request that reaches the engine's side holds its
    /// body's bytes in its address's share; once its route has read the body (`read_json`, which every route that parses a body reads it through) the
    /// share holds none of them, while the request and its connection are still held for the answer; and a request dropped unread gives them back too.
    #[test]
    fn a_requests_body_is_counted_until_its_route_has_read_it_on_every_route() {
        let c = conns::Conns::new(conns::Limits { open: 64, per_address: 0, body_per_address: 100_000 });
        let (addr, rx) = listen_bounded(c.clone(), None);
        let lo: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let body = format!(r#"{{"model":"m","prompt":"{}","messages":[],"input":"x","query":"q","documents":["d"]}}"#, "a".repeat(3000));
        let routes = [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/embeddings",
            "/v1/rerank",
            "/v1/score",
            "/tokenize",
            "/detokenize",
            "/api/chat",
            "/api/generate",
            "/api/embed",
        ];
        let mut read = 0;
        for (k, route) in routes.iter().enumerate() {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(
                format!("POST {route} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                    .as_bytes(),
            )
            .unwrap();
            let job = rx.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| panic!("{route}: no job"));
            let (conn, req) = match job {
                Job::Http { s, req, .. } | Job::Messages { s, req, .. } | Job::Api { s, req, .. } => (s, req),
                _ => panic!("{route}: not a request's job"),
            };
            assert_eq!(c.bodies_of(lo), body.len(), "{route}: the body is counted while its request holds it");
            assert_eq!(req.body.held_bytes(), body.len(), "{route}");
            if k % 4 == 3 {
                // (a request dropped before its route read it)
                drop(req);
            } else {
                let v = read_json(&req, json_body(&req).unwrap_or_else(|e| panic!("{route}: {e:?}"))).expect("JSON");
                assert_eq!(c.bodies_of(lo), 0, "{route}: read, the body is counted no more, its request still held");
                assert!(v.get("prompt").is_some() && req.body.get().is_empty() && req.body.held_bytes() == 0, "{route}");
                read += 1;
            }
            assert_eq!(c.bodies_of(lo), 0, "{route}");
            drop(conn);
        }
        assert!(read >= 9);
        // (a body another reader still holds is counted until that reader lets go: the count follows the bytes)
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(
            format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                .as_bytes(),
        )
        .unwrap();
        let Job::Http { req, .. } = rx.recv_timeout(Duration::from_secs(20)).unwrap() else { panic!("a completion") };
        let reader = req.body.get();
        req.body.done();
        assert_eq!((c.bodies_of(lo), reader.len()), (body.len(), body.len()));
        drop(reader);
        assert_eq!(c.bodies_of(lo), 0);
    }

    /// No route parses a body another way (#1443): in the server's code outside its tests, a body's bytes are made JSON only in `read_json`.
    #[test]
    fn every_route_reads_its_bodys_json_through_read_json() {
        let files = [
            ("server.rs", include_str!("server.rs")),
            ("adapters.rs", include_str!("server/adapters.rs")),
            ("anthropic.rs", include_str!("server/anthropic.rs")),
            ("capacity.rs", include_str!("server/capacity.rs")),
            ("embeddings.rs", include_str!("server/embeddings.rs")),
            ("kvfile.rs", include_str!("server/kvfile.rs")),
            ("ollama.rs", include_str!("server/ollama.rs")),
            ("platforms.rs", include_str!("server/platforms.rs")),
            ("rerank.rs", include_str!("server/rerank.rs")),
            ("responses.rs", include_str!("server/responses.rs")),
        ];
        let direct = ["from_utf8(&body).ok().and_then(|t| json::parse", "from_utf8(&b).ok().and_then(|t| json::parse"].map(|p| p.replace(' ', ""));
        for (name, text) in files {
            // (the code before the file's tests: its first `mod tests`)
            let code = text.split_once("mod tests {").map_or(text, |(code, _)| code).replace(' ', "");
            let n: usize = direct.iter().map(|p| code.matches(p.as_str()).count()).sum();
            // (the one in `read_json` itself, in server.rs)
            assert_eq!(n, usize::from(name == "server.rs"), "{name}: a body parsed outside read_json");
        }
    }

    /// An answer of a stated length is written in whole by a deadline from its head (#1443), the operator's: a client that reads 256 KiB a second, so
    /// that each of the server's writes goes on within its own time, holds an answer of 24 MiB no longer than the time to read it at the least rate
    /// set (2 MiB a second here: 12 s, each write having 10 s), where it would have held it 96 s; then the thread that wrote it is free and the answer is cut. The rule itself:
    /// a write's time at least, the length at the least rate, the ceiling where there is one, and none where the rate is 0.
    #[test]
    fn a_slow_reader_holds_an_answer_of_a_stated_length_no_longer_than_its_whole_write() {
        let rule = |write: u64, rate: u64, most: u64| Times {
            write: Duration::from_secs(write),
            read_rate: rate,
            write_most: Duration::from_secs(most),
            ..Times::default()
        };
        let secs = |t: &Times, len: usize| frontend::whole_write(t, len).map(|d| d.as_secs());
        assert_eq!(secs(&rule(60, 1 << 20, 0), 1 << 20), Some(60), "a write's time at least");
        assert_eq!(secs(&rule(60, 1 << 20, 0), 128 << 20), Some(128), "the length at the least rate");
        assert_eq!(secs(&rule(60, 64 << 10, 0), 128 << 20), Some(2048), "a slow link's rate is the operator's");
        assert_eq!(secs(&rule(60, 64 << 10, 600), 128 << 20), Some(600), "never past the ceiling");
        assert_eq!(secs(&rule(60, 64 << 10, 5), 128 << 20), Some(60), "a ceiling below a write's time is a write's time");
        assert_eq!(secs(&rule(60, 0, 600), 128 << 20), None, "no rate: no deadline for the whole");
        let (tx, rx) = std::sync::mpsc::channel();
        let addr = listen_timed(rule(10, 2 << 20, 0), tx);
        let len = 24usize << 20;
        let writer = std::thread::spawn(move || {
            let Ok(Job::Http { mut s, .. }) = rx.recv_timeout(Duration::from_secs(30)) else { panic!("no request came") };
            // (in pieces of 64 KiB, as an answer that is counted is written: `embeddings::send_counted`)
            let _ = s.write_all(response_head(200, "application/json", "", len).as_bytes());
            let piece = vec![b'x'; 64 << 10];
            for _ in 0..len / piece.len() {
                if s.write_all(&piece).is_err() {
                    break;
                }
            }
        });
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}").unwrap();
        c.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        // (64 KiB every quarter of a second: each of the server's writes goes on within its own time, the whole would take 96 s, and what the sockets
        // hold between the two ends, some MiB, is less than what the client has not read by the deadline)
        let t = std::time::Instant::now();
        let mut got = 0usize;
        let mut b = vec![0u8; 64 << 10];
        while !writer.is_finished() {
            match c.read(&mut b) {
                Ok(0) | Err(_) => break,
                Ok(n) => got += n,
            }
            assert!(t.elapsed() < Duration::from_secs(30), "the writer is still held after {:?}, {got} bytes read", t.elapsed());
            std::thread::sleep(Duration::from_millis(250));
        }
        let took = t.elapsed();
        assert!(took >= Duration::from_secs(11) && took < Duration::from_secs(25), "the writer was let go after {took:?}");
        // (the rest of what reached the client read at once: the answer was cut, not written whole)
        while let Ok(n @ 1..) = c.read(&mut b) {
            got += n;
        }
        assert!(got < len, "{got} of {len} bytes came");
    }

    /// The caller's line of `glyd service` (#1130): a request that carries a good one, from this computer's own address, holds its connection's place and its
    /// body's bytes in the caller's share; one with a line forged, replayed for another request, stale, doubled or naming another key holds them in its own
    /// address's, as any request does (a program on this computer without the account's secret is one client, as before); and so does a good line from
    /// another address (where this computer has one to send from).
    #[test]
    fn a_callers_line_counts_only_from_this_computer_with_the_secret() {
        use crate::service::{caller_value, now_secs, tests::SECRET};
        let c = conns::Conns::new(conns::Limits { open: 64, per_address: 0, body_per_address: 1000 });
        let (addr, _rx) = listen_bounded(c.clone(), None);
        let (lo, far): (std::net::IpAddr, std::net::IpAddr) = ("127.0.0.1".parse().unwrap(), "203.0.113.7".parse().unwrap());
        // (a body of 900 of which 800 are sent: the request holds them while it waits for the rest)
        let held = |to: std::net::SocketAddr, lines: &str| {
            let mut s = TcpStream::connect(to).unwrap();
            s.write_all(format!("POST /nothing HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: r1\r\n{lines}Content-Length: 900\r\n\r\n").as_bytes()).unwrap();
            s.write_all(&[b'a'; 800]).unwrap();
            s
        };
        let line = |port: u16, key: Option<u64>, rid: &str, ts: u64| format!("X-Glyd-Caller: {}\r\n", caller_value(SECRET, port, far, key, rid, ts));
        let now = now_secs();
        let s = held(addr, &line(addr.port(), None, "r1", now));
        until(|| c.bodies_of(far) == 800 && c.of(far) == 1, "the caller's share holds the request");
        assert_eq!((c.of(lo), c.bodies_of(lo)), (0, 0));
        drop(s);
        until(|| c.of(far) == 0 && c.bodies_of(far) == 0, "given back");
        // (the key the line names is the request's own)
        let k = crate::ops::key_id("sesame");
        let s = held(addr, &format!("{}Authorization: Bearer sesame\r\n", line(addr.port(), Some(k), "r1", now)));
        until(|| c.bodies_of(far) == 800, "a keyed caller's line");
        drop(s);
        until(|| c.of(far) == 0 && c.bodies_of(far) == 0, "given back");
        let forged = [
            format!("X-Glyd-Caller: {}\r\n", caller_value("not-the-secret-not-the-secret-xx", addr.port(), far, None, "r1", now)),
            line(addr.port() ^ 1, None, "r1", now),
            line(addr.port(), None, "r2", now),
            line(addr.port(), None, "r1", now - 300),
            format!("{0}{0}", line(addr.port(), None, "r1", now)),
            format!("{}Authorization: Bearer other\r\n", line(addr.port(), Some(k), "r1", now)),
            "X-Glyd-Caller: 203.0.113.7 - 1 0000000000000000000000000000000000000000000000000000000000000000\r\n".to_string(),
        ];
        for f in &forged {
            let s = held(addr, f);
            until(|| c.bodies_of(lo) == 800 && c.of(lo) == 1, "a forged line: the request is its own address's");
            assert_eq!((c.of(far), c.bodies_of(far)), (0, 0), "{f}");
            drop(s);
            until(|| c.of(lo) == 0 && c.bodies_of(lo) == 0, "given back");
        }
        // (a good line from another address of this computer, not its loopback: the request is that address's)
        let here = std::net::UdpSocket::bind("0.0.0.0:0").and_then(|u| u.connect("192.0.2.1:9").and(u.local_addr())).map(|a| a.ip());
        if let Some(ip) = here.ok().filter(|ip| !ip.is_loopback() && !ip.is_unspecified()) {
            let (any, _rx2) = listen_bounded_on("0.0.0.0:0", c.clone(), None);
            let to = std::net::SocketAddr::new(ip, any.port());
            let s = held(to, &line(any.port(), None, "r1", now));
            until(|| c.bodies_of(ip) == 800 && c.of(ip) == 1, "from another address the line is not read");
            assert_eq!((c.of(far), c.bodies_of(far)), (0, 0));
            drop(s);
        }
    }

    /// The model's server takes a head of lines ended by CRLF alone (#1130): a bare LF or CR inside a line, a NUL, a line ended by LF alone, or a folded
    /// line is refused 400, so that no header can reach it inside another's value past what is in front of it (`glyd service`). A repeated Content-Length,
    /// and one beside a Transfer-Encoding, are refused, never one of them picked.
    #[test]
    fn a_head_line_not_ended_by_crlf_or_holding_a_line_break_is_refused() {
        let (addr, _rx) = listen_bounded(conns::unshared(), None);
        let send = |head: &[u8]| {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(head).unwrap();
            raw_status(&mut c)
        };
        let (st, out) = send(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        assert_eq!(st, 200, "{out}");
        for bad in [
            &b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Foo: a\nX-Request-Id: injected-zzz\r\nConnection: close\r\n\r\n"[..],
            b"GET /health HTTP/1.1\r\nX-Foo: a\nHost: evil.example\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Foo: a\rb\r\nConnection: close\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Foo: a\0b\r\nConnection: close\r\n\r\n",
            b"GET /health HTTP/1.1\nHost: localhost\r\nConnection: close\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Foo: a\r\n X-Request-Id: folded\r\nConnection: close\r\n\r\n",
            b"POST /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\nContent-Length: 1\r\nConnection: close\r\n\r\na",
            b"POST /health HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 1\r\nConnection: close\r\n\r\na",
        ] {
            let (st, out) = send(bad);
            assert!(st == 400 && !out.contains("X-Request-Id: injected") && !out.contains("X-Request-Id: folded"), "{}: {out}", String::from_utf8_lossy(bad));
        }
    }

    /// A request to a route that needs the key, sent without it, is refused before its body is read (#1114): it holds none of the bodies' budget, and its
    /// client is answered 401 at once, not after the body's time. With the key its body is read.
    #[test]
    fn a_request_without_the_key_is_refused_before_its_body_is_read() {
        let (addr, _rx) = listen_bounded(conns::unshared(), Some("sesame"));
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 16000000\r\n\r\n").unwrap();
        let (st, out) = raw_status(&mut c);
        assert!(st == 401 && out.contains("WWW-Authenticate: Bearer"), "{out}");
        // (another Host is refused before the body too, as `dispatch` refuses it first)
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nAuthorization: Bearer sesame\r\nContent-Length: 16000000\r\n\r\n").unwrap();
        assert_eq!(raw_status(&mut c).0, 421);
        // (with the key the body is read and the request answered: here a route there is not, 404)
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/nothing HTTP/1.1\r\nHost: localhost\r\nx-api-key: sesame\r\nConnection: close\r\nContent-Length: 3\r\n\r\nabc").unwrap();
        let (st, out) = raw_status(&mut c);
        assert_eq!(st, 404, "{out}");
    }

    /// What a server answers a request written to it in pieces: (the status, the whole of what it sent), read to its end.
    fn raw_status(c: &mut TcpStream) -> (u16, String) {
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut out = String::new();
        let _ = c.read_to_string(&mut out);
        (out.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0), out)
    }

    /// A step that fails as a call of the driver does. With a status after which the GPU's context is lost (700: an illegal address) the request is told, the server says it failed, and it
    /// ends itself (`device_lost`: a test's server says so in `LOST`, a real one ends the process with `ui::DEVICE_LOST` and the service starts the model again). With a status that leaves the
    /// context whole (1: an invalid value) the request is told and the server goes on: the next request is answered.
    #[test]
    fn a_sticky_device_error_ends_the_server_and_another_error_does_not() {
        let ask = |addr: std::net::SocketAddr| {
            let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0}"#;
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
            raw_status(&mut c)
        };
        let lost = |status: i32| LOST.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|m| m.ends_with(&format!("failed ({status})"))).count();
        // an invalid value: this request fails, the server lives
        let mut f = Fake::new(512, 64);
        f.fault = Some((2, 1));
        let addr = serve_fake(f, None, 4);
        let (status, text) = ask(addr);
        assert!(status >= 500 && text.contains("failed (1)"), "{status}: {text}");
        assert_eq!(lost(1), 0);
        assert_eq!(ask(addr).0, 200, "the server answers the next request");
        // an illegal address: the request fails, and the server ends itself
        let mut f = Fake::new(512, 64);
        f.fault = Some((2, 700));
        let addr = serve_fake(f, None, 4);
        let (status, text) = ask(addr);
        assert!(status >= 500 && text.contains("failed (700)"), "{status}: {text}");
        let t = std::time::Instant::now();
        while lost(700) == 0 && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(lost(700), 1, "the server ended itself for the lost context, once");
    }

    /// The Metal backend's pass that did not end in time while serving: the request in that step is answered with a server error that says the Apple GPU
    /// was lost, the model is failed (`/health_generate` refuses, `/v1/glyd/info` says so), and the server ends itself as for a lost CUDA context (a
    /// test's says so in `LOST`; a real one ends the process with `ui::DEVICE_LOST` for the service to start the model again). Before it, a request is
    /// answered.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_metal_pass_past_its_deadline_is_a_lost_device_while_serving() {
        use crate::runtime::metal::{gpu::Gpu, model::tests, model::MetalModel};
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&tests::config(false)).unwrap();
        let t = tests::tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 128).unwrap();
        m.set_users(2).unwrap();
        let rt = crate::runtime::context::Context::new();
        let words: Vec<String> = (1..=300).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let addr = serve_step(m, 2, crate::tok::tests::toy(&refs), None, None, rt.clone());
        let body = r#"{"messages":[{"role":"user","content":" w1 w2 w3"}],"max_tokens":4,"temperature":0}"#;
        let (status, text) = call(addr, "/v1/chat/completions", body);
        assert_eq!(status, 200, "{text}");
        let lost = || LOST.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|m| m.contains("Apple GPU (Metal)")).count();
        assert_eq!(lost(), 0);
        gpu.set_deadline(Duration::ZERO);
        let (status, text) = call(addr, "/v1/chat/completions", body);
        assert!(status >= 500 && text.contains("Apple GPU (Metal)") && text.contains("did not end"), "{status}: {text}");
        let t0 = std::time::Instant::now();
        while lost() == 0 && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(lost(), 1, "the server ended itself for the lost GPU, once");
        assert!(rt.failed.lock().unwrap().as_ref().is_some_and(|f| f.1.contains("Apple GPU (Metal)")));
        assert!(!get(addr, "/health_generate", None).starts_with("HTTP/1.1 200"), "the probe that runs the model fails");
        // (a request between the loss and the end: 503 with the loss's words, at once)
        let t0 = std::time::Instant::now();
        let (status, text) = call(addr, "/v1/chat/completions", body);
        assert!(status == 503 && text.contains("Apple GPU (Metal)") && t0.elapsed() < Duration::from_secs(5), "{status}: {text}");
    }

    /// #247: a step that finds no GPU memory (another program took it) neither fails the request nor the server: the sequence is sent back and runs again, the
    /// reply is whole (200), `/v1/glyd/info` still says `ready`, and its `memory.pressure` says a step found none. A request the memory holds back too long is
    /// answered 503 with a `Retry-After`.
    #[test]
    fn a_step_without_gpu_memory_is_run_again_and_the_server_stays_ready() {
        use crate::runtime::context::Context;
        let ask = |addr: std::net::SocketAddr| {
            let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0}"#;
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
            raw_status(&mut c)
        };
        let rt = Context::new();
        let mut f = Fake::new(512, 64);
        f.fault = Some((2, 2));
        let addr = serve_fake_in(f, None, 4, false, None, &[], rt.clone());
        let (status, text) = ask(addr);
        assert_eq!(status, 200, "{text}");
        assert!(rt.failed.lock().unwrap().is_none(), "the server is not failed for it");
        let p = rt.pressure();
        assert!(p.shorts == 1 && p.sent_back == 1 && p.ended == 0, "{p:?}");
        assert_eq!(ask(addr).0, 200);
        // (the answer of a request memory held back too long, as `respond_with` writes a failure's)
        let h = retry_headers("", failure_status(&Error::of(crate::ffi::Kind::Busy, crate::sched::MEMORY_TAKEN)), crate::sched::MEMORY_TAKEN);
        assert_eq!(h, "Retry-After: 5\r\n");
        assert_eq!(failure_status(&Error::of(crate::ffi::Kind::OutOfMemory, "cuMemAlloc of 3 MiB: out of memory (2)")), 503);
        assert_eq!(retry_headers("Retry-After: 2\r\n", 503, crate::sched::MEMORY_TAKEN), "Retry-After: 2\r\n");
        // (#578: every 503 of a bound has one, a timeout's and a full queue's too; a 400 has none)
        assert_eq!(retry_headers("", 503, crate::ops::WAITING_TIMEOUT), "Retry-After: 1\r\n");
        assert_eq!(retry_headers("", 503, crate::ops::QUEUE_FULL), "Retry-After: 1\r\n");
        assert_eq!(retry_headers("", 400, "bad"), "");
    }

    /// Two models in one process (R16), one of which hits a sticky device error: its request is answered with the error at once (no wait on the GPU it lost), the server ends itself
    /// for it once (a real one ends the process, both models with it: `device_lost`), and the other model's server, whose context is whole, answers its requests as before.
    #[test]
    fn two_models_in_one_process_a_sticky_error_of_one_is_no_hang() {
        use crate::runtime::context::Context;
        let ask = |addr: std::net::SocketAddr| {
            let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0}"#;
            let mut c = TcpStream::connect(addr).unwrap();
            c.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            c.write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
            raw_status(&mut c)
        };
        // (a status of its own, so that the other tests' sticky errors are not counted here)
        let lost = || LOST.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|m| m.ends_with("failed (719)")).count();
        let mut sticky = Fake::new(512, 64);
        sticky.fault = Some((2, 719));
        let a = serve_fake_in(Fake::new(512, 64), None, 4, false, None, &[], Context::new());
        let b = serve_fake_in(sticky, None, 4, false, None, &[], Context::new());
        assert_eq!(ask(a).0, 200);
        let t = std::time::Instant::now();
        let (status, text) = ask(b);
        assert!(status >= 500 && text.contains("failed (719)") && t.elapsed() < Duration::from_secs(10), "{status} in {:?}: {text}", t.elapsed());
        while lost() == 0 && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(lost(), 1, "the model whose context was lost ended its server, once");
        assert_eq!((ask(a).0, ask(a).0), (200, 200), "the other model answers on");
    }

    /// Two models in one process (R16): each server has its own runtime context, so its scheduler's figures, its counts and its engine's failure are its own. Three requests to one and a
    /// request that fails to the other: the first one's /stats and /metrics count its three and not the other's, the second one's /v1/glyd/info says it failed and the first one's that it is
    /// ready, and the process's own context has seen none of it.
    #[test]
    fn two_models_in_one_process_have_their_own_figures_and_failures() {
        use crate::runtime::context::Context;
        let ask = |addr: std::net::SocketAddr| {
            let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0}"#;
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
            raw_status(&mut c).0
        };
        let (rt_a, rt_b) = (Context::new(), Context::new());
        let mut failing = Fake::new(512, 64);
        failing.fault = Some((2, 1));
        let a = serve_fake_in(Fake::new(512, 64), None, 4, false, None, &[], rt_a.clone());
        let b = serve_fake_in(failing, None, 4, false, None, &[], rt_b.clone());
        for rt in [&rt_a, &rt_b] {
            assert!(rt
                .info
                .set(Info { about: Vec::new(), gpu: None, held: None, concurrency: 4, window: 512 * crate::kv::PAGE, refused: &[], started: 0.0 })
                .is_ok());
        }
        assert_eq!((ask(a), ask(a), ask(a)), (200, 200, 200));
        assert_eq!(ask(b), 500);
        let num = |text: &str, key: &str| -> f64 {
            let v = json::parse(text.split_once("\r\n\r\n").map_or(text, |x| x.1)).unwrap();
            f64_of(at(&v, &[key]))
        };
        // the schedulers' figures: prompt tokens run
        let (sa, sb) = (get(a, "/stats", None), get(b, "/stats", None));
        let (pa, pb) = (num(&sa, "prompt_tokens"), num(&sb, "prompt_tokens"));
        assert!(pb > 0.0 && pa == 3.0 * pb, "{pa} prompt tokens of three requests, {pb} of one");
        // the counts: tokens written to replies (six a reply of the first; the second's reply failed at its second step)
        let made = |text: &str| -> f64 {
            text.lines().find_map(|l| l.strip_prefix("glyd_generated_tokens_total ")).and_then(|v| v.trim().parse().ok()).expect("glyd_generated_tokens_total")
        };
        let (ma, mb) = (made(&get(a, "/metrics", None)), made(&get(b, "/metrics", None)));
        assert!(ma == 18.0 && mb < 6.0, "{ma} tokens of the first model's replies, {mb} of the second's");
        // the failure is the second model's alone
        let state = |addr| {
            let t = get(addr, "/v1/glyd/info", None);
            let v = json::parse(t.split_once("\r\n\r\n").map_or(t.as_str(), |x| x.1)).unwrap();
            at(&v, &["state"]).as_str().unwrap_or("").to_string()
        };
        assert_eq!((state(a), state(b)), ("ready".to_string(), "failed".to_string()));
        assert!(rt_a.failed.lock().unwrap().is_none() && rt_b.failed.lock().unwrap().is_some());
        // the figures are in the contexts the two were given, read here and not through a server. (That the process's own context counts none of them cannot be read
        // from it: the tests beside this one run their schedulers in it at the same time, and it failed on a runner where one did.)
        assert_eq!((rt_a.sched[0].load(Ordering::Relaxed) as f64, rt_b.sched[0].load(Ordering::Relaxed) as f64), (pa, pb));
    }

    /// A client that sends its request slowly is let wait for the time that is given the whole of it, not for each read: a request that stops, or goes a byte at a time, is answered 408 and its
    /// connection is let go; a whole request, sent at once, is answered.
    #[test]
    fn a_slow_request_is_timed_out_as_a_whole() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen_timed(
            Times {
                handshake: HANDSHAKE_TIMEOUT,
                head: Duration::from_millis(300),
                body: Duration::from_millis(300),
                idle: Duration::from_secs(5),
                ..Times::default()
            },
            tx,
        );
        // a head that never ends
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n").unwrap();
        let t = std::time::Instant::now();
        assert_eq!(raw_status(&mut c).0, 408);
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
        // a head that goes a byte every 100 ms: each read is in time, the whole is not
        let mut c = TcpStream::connect(addr).unwrap();
        let mut w = crate::os::another(&c).unwrap();
        let drip = std::thread::spawn(move || {
            for b in b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Slow: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".iter() {
                if w.write_all(&[*b]).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        let t = std::time::Instant::now();
        assert_eq!(raw_status(&mut c).0, 408);
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
        drop(c);
        drip.join().unwrap();
        // a body that stops short of its Content-Length
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n{\"a\"").unwrap();
        assert_eq!(raw_status(&mut c).0, 408);
        // a whole request, sent at once, is answered
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
        let (st, out) = raw_status(&mut c);
        assert!(st == 200 && out.contains("{\"status\":\"ok\"}"), "{out}");
    }

    /// `n` connections to `addr` that send nothing, made in waves the system's listen queue holds (macOS keeps 128), each wave followed by a request that is answered: the server takes
    /// connections in the order they arrived, so every one of the wave has been taken before the next comes. A burst longer than the queue is reset by the system where the thread
    /// that accepts is not running, which a loaded machine does, and is no concern of the server's. A connection is made again where the system had no room for it.
    fn idle_connections(addr: std::net::SocketAddr, n: usize) -> Vec<TcpStream> {
        let connect = || {
            for _ in 0..3000 {
                if let Ok(c) = TcpStream::connect(addr) {
                    return c;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            TcpStream::connect(addr).unwrap()
        };
        let mut idle = Vec::with_capacity(n);
        while idle.len() < n {
            idle.extend((0..(n - idle.len()).min(64)).map(|_| connect()));
            let mut c = connect();
            c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
            assert_eq!(raw_status(&mut c).0, 200, "answered beside {} idle connections", idle.len());
        }
        idle
    }

    /// Connections are held far past the 64 of the server this replaces (`MAX_OPEN`): a thousand that send nothing are held (a task each, and no thread), the server answers a request from another meanwhile, and a connection that sends
    /// nothing is let go by its time. The two are two servers, and neither stands on how fast the machine runs the test: the first gives its connections a time far above the test's steps
    /// (it ends them by dropping them), the second a short one, and the test ends only when each of its hundred has been let go.
    #[test]
    fn idle_connections_are_held_without_a_cap_and_closed_by_their_time() {
        raise_fd_limit(8192);
        let (tx, _rx) = std::sync::mpsc::channel();
        let long = Duration::from_secs(600);
        let addr = listen_timed(Times { handshake: HANDSHAKE_TIMEOUT, head: long, body: long, idle: long, ..Times::default() }, tx.clone());
        let idle = idle_connections(addr, 1000);
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        assert_eq!(raw_status(&mut c).0, 200, "answered beside a thousand idle connections");
        // (every one is open, not refused and not answered)
        for i in &idle {
            i.set_nonblocking(true).unwrap();
            let got = (&*i).read(&mut [0u8; 1]);
            assert!(got.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::WouldBlock), "a connection that sent nothing is held open: {got:?}");
        }
        drop(idle);
        // a connection that sent nothing is let go by its time, answered 408 or with no word
        let addr = listen_timed(
            Times {
                handshake: HANDSHAKE_TIMEOUT,
                head: Duration::from_secs(1),
                body: Duration::from_secs(1),
                idle: Duration::from_secs(1),
                ..Times::default()
            },
            tx,
        );
        let mut closed = 0;
        for mut i in idle_connections(addr, 100) {
            i.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
            let mut out = Vec::new();
            // (a read that timed out is a connection still open)
            match i.read_to_end(&mut out) {
                Ok(_) if out.is_empty() || out.starts_with(b"HTTP/1.1 408") => closed += 1,
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => closed += 1,
                other => eprintln!("a connection not let go by its time: {other:?} {:?}", String::from_utf8_lossy(&out)),
            }
        }
        assert_eq!(closed, 100);
    }

    /// R11's load test: a thousand streaming connections at once, on a scheduler over a CPU fake model, and every one of them is answered 200 with its events and its `[DONE]`, none refused, none
    /// cut. Every client has sent its request before any is read: all of them are in flight together (the scheduler runs eight at a time; the rest wait in its queue, and their connections are
    /// held by the front end as tasks, up to its 50,000). The clients are eight threads that poll their connections, not a thread each: where a system gives a process few threads (a Mac
    /// runner's), the thousand handlers of the replies are threads enough.
    #[test]
    fn a_thousand_streaming_connections_all_end_without_an_error() {
        const N: usize = 1000;
        const WORKERS: usize = 8;
        raise_fd_limit(8192);
        let mut f = Fake::new(512, 64);
        f.decode_delay = Duration::from_millis(1);
        let addr = serve_fake(f, None, 8);
        let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0,"stream":true}"#;
        let sent = Arc::new(std::sync::Barrier::new(WORKERS));
        let workers: Vec<_> = (0..WORKERS)
            .map(|w| {
                let sent = sent.clone();
                std::thread::spawn(move || -> Vec<String> {
                    let mut errors = Vec::new();
                    let mut open: Vec<(usize, TcpStream, Vec<u8>)> = Vec::new();
                    for i in (w..N).step_by(WORKERS) {
                        // (made in waves: a burst of a thousand SYNs is longer than a system's listen queue, which is no concern of the server's; once made, all are held open together)
                        std::thread::sleep(Duration::from_millis((i / 50) as u64 * 40 / WORKERS as u64));
                        let ask = || {
                            TcpStream::connect(addr).and_then(|mut c| {
                                c.write_all(
                                    format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes(),
                                )?;
                                c.set_nonblocking(true)?;
                                Ok(c)
                            })
                        };
                        // (a connection the client's own system has no room for yet is made again after a pause: Windows' WSAENOBUFS, 10055, on a runner holding a thousand sockets of
                        // the test's beside the server's; the server never saw it)
                        let mut connected = ask();
                        for _ in 0..40 {
                            match &connected {
                                Err(e) if e.raw_os_error() == Some(10055) || e.kind() == std::io::ErrorKind::OutOfMemory => {
                                    std::thread::sleep(Duration::from_millis(50));
                                    connected = ask();
                                }
                                _ => break,
                            }
                        }
                        match connected {
                            Ok(c) => open.push((i, c, Vec::new())),
                            Err(e) => errors.push(format!("{i}: {e}")),
                        }
                    }
                    sent.wait(); // (every connection is open and asked before any answer is read)
                    let deadline = std::time::Instant::now() + Duration::from_secs(120);
                    while !open.is_empty() && std::time::Instant::now() < deadline {
                        let mut buf = [0u8; 8192];
                        let mut progressed = false;
                        open.retain_mut(|(i, c, got)| match c.read(&mut buf) {
                            Ok(0) => {
                                let text = String::from_utf8_lossy(got);
                                if !text.starts_with("HTTP/1.1 200 OK") {
                                    errors.push(format!("{i}: {}", text.lines().next().unwrap_or("")));
                                } else if !text.contains("data: [DONE]") {
                                    errors.push(format!("{i}: the stream did not end with [DONE]"));
                                }
                                progressed = true;
                                false
                            }
                            Ok(n) => {
                                got.extend_from_slice(&buf[..n]);
                                progressed = true;
                                true
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => true,
                            Err(e) => {
                                errors.push(format!("{i}: read: {e}"));
                                progressed = true;
                                false
                            }
                        });
                        if !progressed {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                    errors.extend(open.iter().map(|(i, ..)| format!("{i}: no end in 120 s")));
                    errors
                })
            })
            .collect();
        let errors: Vec<String> = workers.into_iter().flat_map(|w| w.join().unwrap()).collect();
        assert!(errors.is_empty(), "{} of {N} failed; the first: {:?}", errors.len(), errors.first());
    }

    /// A client that goes while its reply is being made ends the sequence: the pipe says it is gone, the handler stops writing, and the scheduler is not left running a reply nobody reads (the
    /// request's record, `/v1/glyd/requests/ID`, says it ended).
    #[test]
    fn a_client_that_disconnects_ends_its_sequence() {
        let mut f = Fake::new(64, 32);
        f.decode_delay = Duration::from_millis(20);
        let addr = serve_fake(f, None, 4);
        let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":400,"temperature":0,"stream":true}"#;
        let (r, id) = first_event(addr, body);
        let state = |id: &str| -> String {
            let (st, _, b) = ask(addr, "GET", &format!("/v1/glyd/requests/{id}"), &[("Host", "x")]);
            assert_eq!(st, 200, "{b}");
            at(&json::parse(&b).unwrap(), &["state"]).as_str().unwrap_or("").to_string()
        };
        assert_eq!(state(&id), "running", "the reply is being made");
        drop(r); // the client goes
        let t = std::time::Instant::now();
        while state(&id) != "ended" {
            assert!(t.elapsed() < Duration::from_secs(10), "the sequence of a client that went is still running");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// A request whose body's end is in doubt is refused (400), on a connection that is kept or not: a repeated Content-Length, one that is not a number, one beside a Transfer-Encoding, and a
    /// Transfer-Encoding that is not `chunked` alone would each be read one way here and another by a proxy in front of it.
    #[test]
    fn an_ambiguous_body_length_is_refused() {
        let head = |t: &str| read_head(&mut BufReader::new(t.as_bytes())).err().map(|e| e.0);
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n"), Some(400));
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 5\r\ncontent-length: 6\r\n\r\n"), Some(400));
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: +5\r\n\r\n"), Some(400));
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 5, 5\r\n\r\n"), Some(400));
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length:\r\n\r\n"), Some(400));
        for coding in ["gzip", "gzip, chunked", "chunked, chunked", "xchunked", "", "chunked\r\nTransfer-Encoding: chunked"] {
            assert_eq!(head(&format!("POST / HTTP/1.1\r\nTransfer-Encoding: {coding}\r\n\r\n")), Some(400), "{coding}");
        }
        assert_eq!(head("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n"), Some(400));
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 0\r\nTransfer-Encoding: chunked\r\n\r\n"), Some(400));
        assert_eq!(head("POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n"), Some(400));
        assert_eq!(head("POST / HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n"), None);
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999\r\n\r\n"), Some(413));
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\n"), None, "one is fine");
        // and over the wire, on a connection that asked to be kept
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen_timed(Times::default(), tx);
        for bad in ["Content-Length: 2\r\nContent-Length: 2", "Content-Length: 2\r\nTransfer-Encoding: chunked", "Transfer-Encoding: chunked"] {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n{bad}\r\n\r\n{{}}\r\n").as_bytes())
                .unwrap();
            assert_eq!(raw_status(&mut c).0, 400, "{bad}");
        }
    }

    /// A body sent in chunks is the body (what llm-d's router and Envoy send): its answer is that of the same body with a length, the next request on the
    /// connection is read from where it ends, and the bound of a body and an address's share of the bodies hold as they do for one with a length.
    #[test]
    fn a_body_in_chunks_is_the_body() {
        let addr = serve_fake(Fake::new(64, 32), None, 2);
        let body = r#"{"prompt":"hello there","max_tokens":4,"temperature":0}"#;
        let cut = |by: usize| {
            body.as_bytes().chunks(by).map(|c| format!("{:x}\r\n{}\r\n", c.len(), std::str::from_utf8(c).unwrap())).collect::<String>() + "0\r\n\r\n"
        };
        let text = |out: &str| {
            at(&json::parse(out.split("\r\n\r\n").nth(1).unwrap().split("HTTP/1.1").next().unwrap()).unwrap(), &["choices", "0", "text"])
                .as_str()
                .unwrap()
                .to_string()
        };
        let send = |c: &mut TcpStream, framing: &str, keep: &str, sent: &str| {
            c.write_all(
                format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: {keep}\r\n{framing}\r\n\r\n{sent}")
                    .as_bytes(),
            )
            .unwrap();
        };
        let mut c = TcpStream::connect(addr).unwrap();
        send(&mut c, &format!("Content-Length: {}", body.len()), "close", body);
        let (st, whole) = raw_status(&mut c);
        assert_eq!(st, 200, "{whole}");
        for by in [1, 7, body.len()] {
            // (two on one connection, the second sent with the first: what follows the last chunk is the next request)
            let mut c = TcpStream::connect(addr).unwrap();
            send(&mut c, "Transfer-Encoding: chunked", "keep-alive", &cut(by));
            send(&mut c, "Transfer-Encoding: chunked", "close", &cut(by));
            let (st, out) = raw_status(&mut c);
            assert_eq!((st, out.matches("HTTP/1.1 200 OK").count()), (200, 2), "{out}");
            assert_eq!(text(&out), text(&whole));
        }
        // a chunk that is said to pass the bound is refused by its size, none of it sent
        let mut c = TcpStream::connect(addr).unwrap();
        send(&mut c, "Transfer-Encoding: chunked", "close", "fffffffffff\r\n");
        assert_eq!(raw_status(&mut c).0, 413);
        // and what one address holds of bodies is counted as the chunks come
        let conns = conns::Conns::new(conns::Limits { open: 8, per_address: 8, body_per_address: 1000 });
        let (addr, _rx) = listen_bounded(conns, None);
        let mut c = TcpStream::connect(addr).unwrap();
        send(&mut c, "Transfer-Encoding: chunked", "close", &format!("7d0\r\n{}", "x".repeat(2000)));
        assert_eq!(raw_status(&mut c).0, 503);
    }

    /// A client that sends more than the beginning of a next request while its answer is being made is let go, and its sequence with it (what it sent is not held without bound).
    #[test]
    fn a_client_that_floods_while_it_is_answered_is_let_go() {
        let mut f = Fake::new(64, 32);
        f.decode_delay = Duration::from_millis(20);
        let addr = serve_fake(f, None, 4);
        let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":400,"temperature":0,"stream":true}"#;
        let (r, id) = first_event(addr, body);
        let mut c = r.into_inner();
        let junk = vec![b'x'; 256 << 10];
        let _ = c.write_all(&junk);
        let state = |id: &str| -> String {
            let (st, _, b) = ask(addr, "GET", &format!("/v1/glyd/requests/{id}"), &[("Host", "x")]);
            assert_eq!(st, 200, "{b}");
            at(&json::parse(&b).unwrap(), &["state"]).as_str().unwrap_or("").to_string()
        };
        let t = std::time::Instant::now();
        while state(&id) != "ended" {
            assert!(t.elapsed() < Duration::from_secs(10), "the sequence of a client that flooded is still running");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// One connection carries as many requests as the client sends while it asks for `Connection: keep-alive` and each answer has a length, and ends with one that does not (a stream); a client that
    /// asks for nothing, or for `close`, gets the connection closed after its answer.
    #[test]
    fn a_connection_is_kept_for_the_next_request() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen_timed(Times::default(), tx);
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut r = std::io::BufReader::new(crate::os::another(&c).unwrap());
        // reads one answer with a Content-Length: (status, its head, its body)
        let mut one = || {
            let mut head = String::new();
            loop {
                let mut l = String::new();
                r.read_line(&mut l).unwrap();
                head.push_str(&l);
                if l == "\r\n" || l.is_empty() {
                    break;
                }
            }
            let len: usize = head.to_ascii_lowercase().lines().find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())).unwrap_or(0);
            let mut body = vec![0u8; len];
            r.read_exact(&mut body).unwrap();
            (head.split_whitespace().nth(1).unwrap().to_string(), head, String::from_utf8(body).unwrap())
        };
        for i in 0..5 {
            c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n").unwrap();
            let (st, head, body) = one();
            assert_eq!((st.as_str(), body.as_str()), ("200", "{\"status\":\"ok\"}"), "request {i}");
            assert!(head.contains("Connection: keep-alive"), "{head}");
        }
        // two requests sent together are answered in turn
        c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\nGET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n").unwrap();
        assert_eq!(one().2, "{\"status\":\"ok\"}");
        assert_eq!(one().2, "{\"status\":\"ready\"}");
        // `Connection: close` is answered with the connection closed
        c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        let (_, head, _) = one();
        assert!(head.contains("Connection: close"), "{head}");
        let mut b = [0u8; 4];
        assert_eq!(r.read(&mut b).unwrap(), 0, "the server closed it");
    }

    /// Every route that runs the model, or says what a prompt or the model is, wants the key where the server has one, by its own words and under a wrong key too:
    /// the routes that ask for a reply, the renders, the counts, the readers, the embeddings, and the other servers' routes. What is open is what is listed.
    #[test]
    fn every_route_but_the_open_ones_wants_the_key() {
        let addr = serve_fake_as(Fake::new(64, 32), None, Operator::default(), 2, false, Some("k3y"), &[], crate::runtime::context::Context::new());
        let posts = ["/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/api/chat", "/api/generate", GENERATE, COHERE_EMBED];
        let groups = [
            &generate::RENDERS[..],
            &TOKEN_PATHS,
            &OTHER_GUARDED,
            &RANK_PATHS,
            &POOLED_PATHS,
            &sleep::SLEEP_PATHS,
            &sleep::WAKE_PATHS,
            &speech::PATHS,
            &weights::OWN,
            &weights::OTHERS,
        ];
        for path in posts.into_iter().chain(groups.into_iter().flatten().copied()) {
            for with in [&[][..], &[("Authorization", "Bearer wrong")]] {
                assert_eq!(ask(addr, "POST", path, with).0, 401, "POST {path} {with:?}");
            }
        }
        for path in ["/metrics", "/props", "/v1/models", "/v1/glyd/info", "/v1/glyd/kv/events", "/v1/messages/render", weights::PAUSED_PATH] {
            assert_eq!(ask(addr, "GET", path, &[]).0, 401, "GET {path}");
        }
        for path in ["/health", "/ready", "/version"] {
            assert_ne!(ask(addr, "GET", path, &[]).0, 401, "GET {path}");
        }
    }

    /// The files of a model that is shared are under the weights' own key alone, which is proved: the server's key opens nothing there, and theirs nothing else. One that does not
    /// prove it is refused before its body is waited for, with the number to prove it by; one that asked at another address is told the flag. (This server shares no files: 404.)
    #[test]
    fn the_shared_weights_are_given_for_a_proof_of_their_own_key() {
        const KEY: &str = "the key of the weights of the server's tests";
        share::tests::guard(KEY);
        let addr = serve_fake_as(Fake::new(64, 32), None, Operator::default(), 2, false, Some("k3y"), &[], crate::runtime::context::Context::new());
        let (path, here) = ("/v1/glyd/weights/config.json", addr.to_string());
        let (code, head, _) = ask(addr, "GET", path, &[("Host", &here)]);
        assert!(code == 401 && !head.contains("bearer") && !head.contains("x-glyd-proof"), "{head}");
        let number = head.split("www-authenticate: glyd-weights number=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
        assert_eq!(ask(addr, "GET", path, &[("Host", &here), ("Authorization", "Bearer k3y")]).0, 401);
        assert_eq!(ask(addr, "POST", path, &[("Host", &here), ("Content-Length", "1000")]).0, 401);
        let proof = |at: &str| crate::weights_key::tests::proof_for(KEY, at, &number, "GET", path, b"");
        let (code, head, body) = ask(addr, "GET", path, &[("Host", &here), ("Authorization", &proof(&here))]);
        assert!(code == 404 && head.contains("x-glyd-proof: ") && body.contains("--share-weights"), "{code} {head} {body}");
        let (code, head, body) = ask(addr, "GET", path, &[("Host", &here), ("Authorization", &proof("127.0.0.1:1"))]);
        assert!(code == 421 && head.contains("x-glyd-proof: ") && body.contains("--weights-address http://127.0.0.1:1"), "{code} {head} {body}");
        assert_eq!(ask(addr, "GET", path, &[("Host", &here), ("Authorization", &proof("127.0.0.1:1").replace("127.0.0.1:1 ", &format!("{here} ")))]).0, 401);
        // (an older glyd's, which sent the key itself)
        let bearer = format!("Bearer {KEY}");
        let (code, head, _) = ask(addr, "GET", path, &[("Host", &here), ("Authorization", &bearer)]);
        assert!(code == 404 && !head.contains("x-glyd-proof"), "{code} {head}");
        for auth in [&bearer, &proof(&here)] {
            assert_eq!(ask(addr, "GET", "/v1/models", &[("Host", &here), ("Authorization", auth)]).0, 401);
        }
    }

    /// `--metrics-no-auth`: the metrics answer a router that sends no key, and nothing else does; a Host that is not this computer's is refused as before.
    #[test]
    fn metrics_opened_answer_without_the_key_and_nothing_else_does() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let rt = crate::runtime::context::Context::new();
        rt.metrics_open.store(true, Ordering::Relaxed);
        let addr = listen_in("127.0.0.1:0", "m", 4096, Some("k3y".into()), true, tx, Arc::new(AtomicBool::new(false)), Arc::default(), rt).unwrap();
        for with in [&[][..], &[("Authorization", "Bearer wrong")], &[("Authorization", "Bearer k3y")]] {
            assert_eq!(ask(addr, "GET", "/metrics", with).0, 200);
        }
        for path in ["/v1/models", "/v1/glyd/info", "/v1/glyd/kv/events", "/props", "/metrics/x/../../v1/models"] {
            assert_ne!(ask(addr, "GET", path, &[]).0, 200, "{path}");
        }
        assert_eq!(ask(addr, "GET", "/v1/models", &[]).0, 401);
        assert_eq!(ask(addr, "GET", "/metrics", &[("Host", "evil.example")]).0, 421);
    }

    /// `/health` says the process is up, `/ready` that the model is loaded (200 `ready`; 503 `loading` where the server listens while it loads), `/metrics` is Prometheus's text format with the families an operator
    /// needs; with a key set the key guards `/metrics` and not the two probes (a load balancer has no key).
    #[test]
    fn health_ready_and_metrics_answer_as_an_operator_needs() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let loading = Arc::new(AtomicBool::new(true));
        let addr = listen_with_life("127.0.0.1:0", "Qwen/Qwen3-8B", 4096, Some("k3y".into()), true, tx, loading.clone(), Arc::default()).unwrap();
        // loading: alive, not ready
        assert_eq!(ask(addr, "GET", "/ready", &[]).0, 503);
        assert!(ask(addr, "GET", "/ready", &[]).2.contains("loading"));
        loading.store(false, Ordering::Relaxed);
        let (st, _, body) = ask(addr, "GET", "/ready", &[]);
        assert_eq!((st, body.as_str()), (200, "{\"status\":\"ready\"}"));
        assert_eq!(ask(addr, "GET", "/health", &[]).0, 200);
        // the metrics: the key guards them
        assert_eq!(ask(addr, "GET", "/metrics", &[]).0, 401);
        assert_eq!(ask(addr, "GET", "/metrics", &[("Authorization", "Bearer wrong")]).0, 401);
        let (st, head, text) = ask(addr, "GET", "/metrics", &[("Authorization", "Bearer k3y")]);
        assert_eq!(st, 200);
        assert!(head.contains("content-type: text/plain; version=0.0.4"), "{head}");
        for name in [
            "glyd_requests_total",
            "glyd_generated_tokens_total",
            "glyd_prompt_tokens_total",
            "glyd_time_to_first_token_seconds_bucket",
            "glyd_time_per_output_token_seconds_bucket",
            "glyd_queue_depth",
            "glyd_requests_in_flight",
            "glyd_ready 1",
            "glyd_draining 0",
            "glyd_build_info{version=",
        ] {
            assert!(text.contains(name), "{name} in {text}");
        }
        // a refusal is counted: the 401 above
        assert!(text.contains("glyd_requests_refused_total{code=\"401\",reason=\"key\"} "), "{text}");
        // without a key the metrics are open (this computer's own address, no key)
        let (tx, _rx2) = std::sync::mpsc::channel();
        let open = listen("127.0.0.1:0", "m", 4096, None, true, tx).unwrap();
        assert_eq!(ask(open, "GET", "/metrics", &[]).0, 200);
        // and the Host check applies to them as to every path
        assert_eq!(ask(open, "GET", "/metrics", &[("Host", "evil.example")]).0, 421);
    }

    /// A drain: `/ready` turns 503 `draining`, the requests for the engine in flight are let end, a new one is refused (503, `Retry-After`), the probes and the model list still answer, and the count is 0 when the last ends.
    #[test]
    fn a_drain_stops_taking_requests_and_waits_for_those_in_flight() {
        let (tx, rx) = std::sync::mpsc::channel();
        let life = Arc::new(crate::ops::Life::default());
        let addr = listen_with_life("127.0.0.1:0", "m", 4096, None, true, tx, Arc::new(AtomicBool::new(false)), life.clone()).unwrap();
        // a request that is taken and waits in the engine's queue (nobody runs it here): in flight
        let body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(
            format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                .as_bytes(),
        )
        .unwrap();
        let t = std::time::Instant::now();
        while life.inflight() == 0 {
            assert!(t.elapsed() < Duration::from_secs(5), "the request was not taken");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(ask(addr, "GET", "/ready", &[]).0, 200);
        life.begin_drain();
        let (st, _, b) = ask(addr, "GET", "/ready", &[]);
        assert_eq!((st, b.as_str()), (503, "{\"status\":\"draining\"}"));
        // a new request for the engine is refused and not counted; the rest answers
        let (st, head, b) = ask(addr, "POST", "/v1/chat/completions", &[("Content-Length", "0")]);
        assert_eq!(st, 503, "{b}");
        assert!(head.contains("retry-after: 1") && b.contains("shutting down"), "{head} {b}");
        assert_eq!(ask(addr, "GET", "/v1/models", &[]).0, 200);
        assert_eq!(ask(addr, "GET", "/health", &[]).0, 200);
        assert!(ask(addr, "GET", "/metrics", &[]).2.contains("glyd_draining 1"));
        assert_eq!(life.inflight(), 1);
        assert_eq!(life.wait_idle(Duration::from_millis(100)), 1, "the bound passed with the request still in flight");
        // the request ends (here: the engine's queue is dropped with the request in it): the drain is done
        drop(rx);
        assert_eq!(life.wait_idle(Duration::from_secs(5)), 0);
        drop(c);
    }

    /// A request written to `addr` on a connection of its own, and the head and body of its answer, read by its length (the connection left open where the
    /// answer keeps it).
    fn kept(c: &mut TcpStream, path: &str) -> (String, String) {
        c.write_all(format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n").as_bytes()).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let mut got = Vec::new();
        let mut byte = [0u8; 1];
        while !got.ends_with(b"\r\n\r\n") {
            assert_eq!(c.read(&mut byte).unwrap(), 1, "the answer's head ended early: {}", String::from_utf8_lossy(&got));
            got.push(byte[0]);
        }
        let head = String::from_utf8(got).unwrap();
        let len: usize = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length: ").map(|v| v.trim().parse().unwrap())).unwrap();
        let mut body = vec![0u8; len];
        c.read_exact(&mut body).unwrap();
        (head, String::from_utf8(body).unwrap())
    }

    /// Whether the server closed `c` (the next read finds its end, or a reset) within 20 s; a read that times out is not a close.
    fn closed(c: &mut TcpStream) -> bool {
        c.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        match c.read(&mut [0u8; 1]) {
            Ok(n) => n == 0,
            Err(e) => matches!(e.kind(), std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted | std::io::ErrorKind::BrokenPipe),
        }
    }

    /// A drain closes the kept connections that wait for their next request (their clients open the next one to a ready replica, not to this server that
    /// answers 503), and every answer while the server leaves says `Connection: close`.
    #[test]
    fn a_drain_closes_kept_connections() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let life = Arc::new(crate::ops::Life::default());
        let addr = listen_with_life("127.0.0.1:0", "m", 4096, None, true, tx, Arc::new(AtomicBool::new(false)), life.clone()).unwrap();
        let mut idle = TcpStream::connect(addr).unwrap();
        let (head, _) = kept(&mut idle, "/health");
        assert!(head.starts_with("HTTP/1.1 200") && head.contains("Connection: keep-alive"), "{head}");
        let mut later = TcpStream::connect(addr).unwrap();
        assert!(kept(&mut later, "/health").0.contains("Connection: keep-alive"));
        life.begin_drain();
        let t = std::time::Instant::now();
        assert!(closed(&mut idle), "the kept connection was not closed");
        assert!(t.elapsed() < Duration::from_secs(10), "closed at the drain, not at the idle time: {:?}", t.elapsed());
        // (a kept connection that asks again before it is closed, or a new one, is answered once and closed)
        let mut new = TcpStream::connect(addr).unwrap();
        let (head, _) = kept(&mut new, "/health");
        assert!(head.starts_with("HTTP/1.1 200") && head.contains("Connection: close") && !head.contains("keep-alive"), "{head}");
        assert!(closed(&mut new));
        drop(later);
    }

    /// The drain delay (`--drain-delay`), step by step: while it lasts `/ready` answers 503 and a request for the engine is still taken, and an answer says
    /// `Connection: close`; when it ends the drain begins and a new request is refused 503.
    #[test]
    fn the_drain_delay_answers_ready_503_while_requests_are_still_served() {
        let (tx, rx) = std::sync::mpsc::channel();
        let life = Arc::new(crate::ops::Life::default());
        let addr = listen_with_life("127.0.0.1:0", "m", 4096, None, true, tx, Arc::new(AtomicBool::new(false)), life.clone()).unwrap();
        let (end_delay, delay_ends) = std::sync::mpsc::channel::<()>();
        let leaving = life.clone();
        let drain = std::thread::spawn(move || {
            crate::ops::leave(
                &leaving,
                move || {
                    let _ = delay_ends.recv();
                },
                Duration::from_secs(10),
            )
        });
        let t = std::time::Instant::now();
        while !life.leaving() {
            assert!(t.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        let (st, _, b) = ask(addr, "GET", "/ready", &[]);
        assert_eq!((st, b.as_str()), (503, "{\"status\":\"draining\"}"));
        assert_eq!(ask(addr, "GET", "/v2/health/ready", &[]).0, 400);
        assert!(ask(addr, "GET", "/metrics", &[]).2.contains("glyd_ready 0\n"));
        // (a request for the engine is taken: it reaches the engine's queue)
        let body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(
            format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                .as_bytes(),
        )
        .unwrap();
        let taken = rx.recv_timeout(Duration::from_secs(10));
        assert!(matches!(taken, Ok(Job::Http { .. })), "taken during the delay");
        assert_eq!(life.inflight(), 1);
        let mut k = TcpStream::connect(addr).unwrap();
        assert!(kept(&mut k, "/health").0.contains("Connection: close"));
        assert!(!life.draining());
        end_delay.send(()).unwrap();
        let t = std::time::Instant::now();
        while !life.draining() {
            assert!(t.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        let (st, _, b) = ask(addr, "POST", "/v1/chat/completions", &[("Content-Length", "0")]);
        assert!(st == 503 && b.contains("shutting down"), "{st} {b}");
        assert_eq!(life.inflight(), 1, "the request taken during the delay is still in flight");
        drop((c, taken, rx));
        assert_eq!(drain.join().unwrap(), 0, "the request taken during the delay ended: the drain is done");
    }

    /// The deep probe is no user's request: it is not counted in flight (an autoscaler's in-flight signal reads 0 on an idle server that is probed) and is
    /// not refused for the count's bound; while the server drains it answers 503.
    #[test]
    fn the_deep_probe_is_not_counted_in_flight() {
        assert!(!counted("GET", "/health_generate"));
        assert!(counted("POST", "/v1/chat/completions") && counted("POST", "/v1/embeddings") && counted("GET", "/api/tags"));
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { max_in_flight: 1, ..Default::default() }).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let life = Arc::new(crate::ops::Life::default());
        let addr = listen_in("127.0.0.1:0", "m", 4096, None, true, tx, Arc::new(AtomicBool::new(false)), life.clone(), rt).unwrap();
        // (one request for the engine in flight, at the bound of one)
        let body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(
            format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                .as_bytes(),
        )
        .unwrap();
        // (the request held here, as the engine would hold it: its place in the count goes with it)
        let chat = rx.recv_timeout(Duration::from_secs(10));
        assert!(matches!(chat, Ok(Job::Http { .. })));
        assert_eq!(life.inflight(), 1);
        // (the probe: passed on to the engine, neither counted nor refused at the bound)
        let mut p = TcpStream::connect(addr).unwrap();
        p.write_all(b"GET /health_generate HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        let probe = rx.recv_timeout(Duration::from_secs(10));
        assert!(matches!(&probe, Ok(Job::Http { req, .. }) if req.path == "/health_generate"), "the probe did not reach the engine");
        assert_eq!(life.inflight(), 1, "the probe is not counted");
        drop(probe);
        life.begin_drain();
        assert_eq!(ask(addr, "GET", "/health_generate", &[]).0, 503);
        drop((c, chat));
    }

    /// The operator's bounds of the requests (`ops::Admission`), each refused before any work in the status and words of the server whose flag it is, with
    /// `Retry-After`, in the shape of the API asked, and counted by its reason: TGI's concurrent requests (429 `Model is overloaded`), SGLang's waiting queue and
    /// vLLM's waiting prompt tokens (503), and the requests in flight (503). A request that asks for no reply (a count of tokens) is not held to the queue's bounds.
    /// And a sequence past its running bound is answered 503 in SGLang's words where its reply has not begun.
    #[test]
    fn the_operators_bounds_refuse_a_request_as_the_reference_servers_do() {
        let rt = crate::runtime::context::Context::new();
        let bounds = crate::ops::Admission {
            max_concurrent: Some(1),
            max_queued: Some(3),
            max_queued_tokens: Some(500),
            first_token_target: Some(Duration::from_secs(1)),
            kv_free_floor: Some(0.25),
            ..Default::default()
        };
        rt.admission.set(bounds).unwrap();
        // (the rate this model's prompts ran at here: 300 tokens in the target's second, below the operator's 500)
        rt.recorded_prefill.set(300.0).unwrap();
        let (tx, _rx) = std::sync::mpsc::channel();
        let life = Arc::new(crate::ops::Life::default());
        let addr = listen_in("127.0.0.1:0", "m", 4096, None, true, tx, Arc::new(AtomicBool::new(false)), life.clone(), rt.clone()).unwrap();
        let send = |path: &str, body: &str| {
            let mut c = TcpStream::connect(addr).unwrap();
            let head = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
            c.write_all(head.as_bytes()).unwrap();
            c
        };
        let answer = |path: &str, body: &str| {
            let mut c = send(path, body);
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            let (head, body) = out.split_once("\r\n\r\n").unwrap();
            (head.split_whitespace().nth(1).unwrap().parse::<u16>().unwrap(), head.to_ascii_lowercase(), body.to_string())
        };
        let chat = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        // (the scheduler's figures as a round leaves them: the sequences waiting, then the prompt tokens still to run)
        rt.sched[6].store(3, Relaxed);
        let (st, head, b) = answer("/v1/chat/completions", chat);
        assert!(st == 503 && head.contains("retry-after: 1") && b.contains("The request queue is full.") && b.contains("server_error"), "{st} {b}");
        let (st, _, b) = answer("/api/chat", r#"{"model":"m","messages":[]}"#);
        assert_eq!((st, b.as_str()), (503, "{\"error\":\"The request queue is full.\"}"));
        rt.sched[6].store(2, Relaxed);
        rt.sched[30].store(500, Relaxed);
        let (st, _, b) = answer("/v1/completions", r#"{"prompt":"hi"}"#);
        assert!(st == 503 && b.contains("prefill token backlog limit"), "{st} {b}");
        rt.sched[30].store(300, Relaxed);
        let (st, head, b) = answer("/v1/messages", r#"{"max_tokens":5,"messages":[]}"#);
        assert!(st == 503 && head.contains("retry-after: 1") && b.contains("prefill token backlog limit") && b.contains("overloaded_error"), "{st} {b}");
        rt.sched[30].store(0, Relaxed);
        // (the floor of the free pages: three quarters held and one request waiting)
        rt.figures.kv_pages.store(100, Relaxed);
        rt.figures.kv_pages_held.store(80, Relaxed);
        let (st, head, b) = answer("/v1/chat/completions", chat);
        assert!(st == 503 && head.contains("retry-after: 1") && b.contains("KV cache is nearly full"), "{st} {b}");
        rt.figures.kv_pages.store(0, Relaxed);
        rt.sched[6].store(0, Relaxed);
        // one request for a reply in flight (it waits in the engine's queue: nobody runs it here), and the next is 429 at once, in the Messages API's shape there
        let _held = send("/v1/chat/completions", chat);
        let t = std::time::Instant::now();
        while life.inflight() == 0 {
            assert!(t.elapsed() < Duration::from_secs(5), "the request was not taken");
            std::thread::sleep(Duration::from_millis(10));
        }
        let (st, head, b) = answer("/v1/chat/completions", chat);
        assert!(st == 429 && head.contains("retry-after: 1") && b.contains("Model is overloaded") && b.contains("rate_limit_error"), "{st} {b}");
        let (st, _, b) = answer("/v1/messages", r#"{"max_tokens":5,"messages":[]}"#);
        assert!(st == 429 && b.starts_with("{\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\""), "{st} {b}");
        // (a count of a prompt's tokens asks for no reply: not held to these bounds, it goes to the engine's queue)
        rt.sched[6].store(3, Relaxed);
        let _count = send("/v1/messages/count_tokens", r#"{"messages":[]}"#);
        let t = std::time::Instant::now();
        while life.inflight() < 2 {
            assert!(t.elapsed() < Duration::from_secs(5), "the count was not taken");
            std::thread::sleep(Duration::from_millis(10));
        }
        let metrics = ask(addr, "GET", "/metrics", &[]).2;
        for (code, reason, n) in [(503, "queue_full", 2), (503, "queued_tokens", 2), (503, "kv_floor", 1), (429, "concurrency", 2)] {
            assert!(metrics.contains(&format!("glyd_requests_refused_total{{code=\"{code}\",reason=\"{reason}\"}} {n}\n")), "{reason}: {metrics}");
        }
        // the requests in flight: the bound is the operator's
        let rt2 = crate::runtime::context::Context::new();
        rt2.admission.set(crate::ops::Admission { max_in_flight: 1, ..Default::default() }).unwrap();
        let (tx2, _rx2) = std::sync::mpsc::channel();
        let life2 = Arc::new(crate::ops::Life::default());
        let addr2 = listen_in("127.0.0.1:0", "m", 4096, None, true, tx2, Arc::new(AtomicBool::new(false)), life2.clone(), rt2).unwrap();
        let mut held2 = TcpStream::connect(addr2).unwrap();
        held2.write_all(b"POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}").unwrap();
        let t = std::time::Instant::now();
        while life2.inflight() == 0 {
            assert!(t.elapsed() < Duration::from_secs(5), "the request was not taken");
            std::thread::sleep(Duration::from_millis(10));
        }
        let (st, head, b) = ask(addr2, "POST", "/v1/completions", &[("Content-Length", "0")]);
        assert!(st == 503 && head.contains("retry-after: 1") && b.contains("as many requests as it takes"), "{st} {b}");
        // a sequence past its running bound, its reply not begun: 503 in SGLang's words (the made-up model takes 20 ms a token, the bound 50 ms)
        let rt3 = crate::runtime::context::Context::new();
        rt3.admission.set(crate::ops::Admission { running_timeout: Some(Duration::from_millis(50)), ..Default::default() }).unwrap();
        let mut f = Fake::new(64, 32);
        f.decode_delay = Duration::from_millis(20);
        let addr3 = serve_fake_in(f, None, 2, false, None, &[], rt3);
        let body = r#"{"prompt":"hi","max_tokens":64,"temperature":0}"#;
        let mut c = TcpStream::connect(addr3).unwrap();
        let head = format!("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        c.write_all(head.as_bytes()).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        let (head, b) = out.split_once("\r\n\r\n").unwrap();
        let st: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        // (#578: one status for every bound, with `Retry-After`)
        assert!(
            st == 503 && head.to_ascii_lowercase().contains("retry-after: 1") && b.contains("Request running timeout reached.") && b.contains("server_error"),
            "{st} {b}"
        );
    }

    /// The API key as vLLM's middleware checks it: `Authorization: Bearer KEY` (the scheme in any case; the token is what follows the first space), by the digests of both in constant time; for every path of /v1, and
    /// not for an OPTIONS, the page, /health or /stats; the Host and Origin checks come before it.
    #[test]
    fn the_api_key_as_vllm_checks_it() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen("127.0.0.1:0", "m", 4096, Some("s3cret key".to_string()), true, tx).unwrap();
        let get = |path: &str, auth: Option<&str>| {
            let mut h = vec![("Host", "localhost:8000")];
            if let Some(a) = auth {
                h.push(("Authorization", a));
            }
            ask(addr, "GET", path, &h)
        };
        for ok in ["Bearer s3cret key", "bearer s3cret key", "BEARER s3cret key", "Bearer s3cret key  "] {
            assert_eq!(get("/v1/models", Some(ok)).0, 200, "{ok:?}");
        }
        for bad in [
            "Bearer s3cret",
            "Bearer s3cret keyx",
            "Bearer  s3cret key",
            "Basic s3cret key",
            "s3cret key",
            "Bearer",
            "Bearer ",
            "",
            "Bearer S3CRET KEY",
            "Token s3cret key",
        ] {
            let (st, _, body) = get("/v1/models", Some(bad));
            assert!(
                st == 401 && body.starts_with("{\"error\":{\"message\":\"Incorrect API key provided") && body.contains("\"code\":\"invalid_api_key\""),
                "{bad:?}: {st} {body}"
            );
        }
        assert_eq!(get("/v1/models", None).0, 401);
        // every path under /v1 asks for it, one that does not exist too (the key is asked before the route is looked for)
        assert_eq!(get("/v1/nothing", None).0, 401);
        assert_eq!(get("/v1", None).0, 401);
        assert_eq!(get("/v1/nothing", Some("Bearer s3cret key")).0, 404);
        assert_eq!(ask(addr, "POST", "/v1/chat/completions", &[("Host", "localhost:8000"), ("Content-Length", "0")]).0, 401);
        // what is open
        for open in ["/", "/health", "/stats", "/nothing"] {
            assert_ne!(get(open, None).0, 401, "{open}");
        }
        // an OPTIONS is not asked for the key (it is the browser's question before it sends one)
        assert_eq!(ask(addr, "OPTIONS", "/v1/models", &[("Host", "localhost:8000")]).0, 405);
        // the Host is judged before the key
        assert_eq!(ask(addr, "GET", "/v1/models", &[("Host", "evil.example")]).0, 421);
        // the comparison: digests of the same length for any key
        let d = key_digest("s3cret key");
        assert!(key_matches(&d, Some("Bearer s3cret key")) && !key_matches(&d, Some("Bearer s3cret kez")) && !key_matches(&d, None));
        assert!(key_matches(&key_digest("é"), Some("bearer é")));
        // every byte of the digest counts: a digest that differs in any one byte, the last included, is another key
        for i in 0..32 {
            let mut other = d;
            other[i] ^= 1;
            assert!(!key_matches(&other, Some("Bearer s3cret key")), "byte {i}");
        }
    }

    /// A connection whose request is written on a thread of its own while this one reads the answer (a server that answers before it has read it all must be read from at once); what came back.
    fn send_raw(addr: std::net::SocketAddr, write: impl FnOnce(&mut dyn Conn) + Send + 'static) -> String {
        let mut c = TcpStream::connect(addr).unwrap();
        let mut w = crate::os::another(&c).unwrap();
        let t = std::thread::spawn(move || write(&mut w));
        let mut out = Vec::new();
        let _ = c.read_to_end(&mut out);
        drop(c);
        t.join().unwrap();
        String::from_utf8_lossy(&out).into_owned()
    }

    /// The header block has bounds, 64 KiB and 256 headers, which are held before anything in it is looked at, the key included: a client with no credential that sends a header of 96 MiB, or 300 headers, is answered
    /// 431 where the server reads no more than the bound and not 401 after reading it all; a block within the bounds is judged as before.
    #[test]
    fn a_header_block_is_bounded_before_the_key_is_asked_for() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen("127.0.0.1:0", "m", 4096, Some("secret".to_string()), false, tx).unwrap();
        let first = |t: &str| t.lines().next().unwrap_or("").to_string();
        // a header line of 96 MiB, written while the server answers
        let t0 = std::time::Instant::now();
        let out = send_raw(addr, |w| {
            let _ = w.write_all(b"GET /v1/models HTTP/1.1\r\nHost: x\r\nX-Pad: ");
            let chunk = vec![b'a'; 1 << 20];
            for _ in 0..96 {
                if w.write_all(&chunk).is_err() {
                    return;
                }
            }
            let _ = w.write_all(b"\r\n\r\n");
        });
        assert_eq!(first(&out), "HTTP/1.1 431 Request Header Fields Too Large", "{}", &out[..out.len().min(300)]);
        assert!(out.contains("\"type\":\"invalid_request_error\"") && out.contains("header block"), "{out}");
        assert!(t0.elapsed() < Duration::from_secs(20), "{:?}", t0.elapsed());
        // a request line of 96 MiB is the same block
        let out = send_raw(addr, |w| {
            let _ = w.write_all(b"GET /");
            let chunk = vec![b'a'; 1 << 20];
            for _ in 0..96 {
                if w.write_all(&chunk).is_err() {
                    return;
                }
            }
            let _ = w.write_all(b" HTTP/1.1\r\n\r\n");
        });
        assert!(first(&out).starts_with("HTTP/1.1 431"), "{}", &out[..out.len().min(300)]);
        // 300 headers, 257 of them too many; 256 are within the bound
        let many = |n: usize| {
            move |w: &mut dyn Conn| {
                let h: String = (0..n).map(|i| format!("X-N{i}: 1\r\n")).collect();
                let _ = w.write_all(format!("GET /v1/models HTTP/1.1\r\nHost: x\r\n{h}\r\n").as_bytes());
            }
        };
        assert!(first(&send_raw(addr, many(300))).starts_with("HTTP/1.1 431"));
        assert!(first(&send_raw(addr, many(257))).starts_with("HTTP/1.1 431"));
        // (Host is one of the 256 here: 255 more are the most)
        assert!(first(&send_raw(addr, many(255))).starts_with("HTTP/1.1 401"), "within the count the key is asked for");
        // 60 KiB in one header is within the bound: the key is asked for, and with it the request is answered
        let big = |auth: &'static str| {
            move |w: &mut dyn Conn| {
                let _ = w.write_all(format!("GET /v1/models HTTP/1.1\r\nHost: x\r\nX-Pad: {}\r\n{auth}\r\n", "a".repeat(60 << 10)).as_bytes());
            }
        };
        assert!(first(&send_raw(addr, big(""))).starts_with("HTTP/1.1 401"));
        assert!(first(&send_raw(addr, big("Authorization: Bearer secret\r\n"))).starts_with("HTTP/1.1 200"));
        // the bound is the block's, not a line's: two headers of 40 KiB are 80 KiB
        let two = |w: &mut dyn Conn| {
            let pad = "a".repeat(40 << 10);
            let _ = w.write_all(format!("GET /v1/models HTTP/1.1\r\nHost: x\r\nX-A: {pad}\r\nX-B: {pad}\r\n\r\n").as_bytes());
        };
        assert!(first(&send_raw(addr, two)).starts_with("HTTP/1.1 431"));
        // the Host and Origin checks of an address of this computer's own come after the bound, as the key does
        let (tx2, _rx2) = std::sync::mpsc::channel();
        let local = listen("127.0.0.1:0", "m", 4096, None, true, tx2).unwrap();
        let out = send_raw(local, many(300));
        assert!(first(&out).starts_with("HTTP/1.1 431"), "{out}");
        // and the server still answers
        assert_eq!(ask(addr, "GET", "/v1/models", &[("Host", "x"), ("Authorization", "Bearer secret")]).0, 200);
    }

    /// What is read of an input that never ends is no more than the bound and a buffer: the header block is refused where it passes it, whatever the line, and is not read to its end.
    #[test]
    fn a_header_block_is_read_no_further_than_its_bound() {
        struct Endless(usize, u8);
        impl Read for Endless {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                buf.fill(self.1);
                self.0 += buf.len();
                Ok(buf.len())
            }
        }
        for byte in *b"a\n" {
            let mut r = BufReader::new(Endless(0, byte));
            let e = read_head(&mut r);
            // (a stream of newlines is lines ended by LF alone, refused at the first (#1130); a stream of letters is a line with no end)
            assert_eq!(e.err().map(|e| e.0), Some(if byte == b'a' { 431 } else { 400 }));
            assert!(r.get_ref().0 <= MAX_HEAD + (16 << 10), "read {} bytes", r.get_ref().0);
        }
        // the lines that fit are read as they were: the fields the server uses
        let text = "POST /v1/completions HTTP/1.1\r\nHost: localhost:8000\r\nOrigin: http://localhost:8000\r\nAuthorization: Bearer k\r\nContent-Length: 12\r\nExpect: 100-continue\r\nAccess-Control-Request-Method: POST\r\n\r\nbody";
        let mut r = BufReader::new(text.as_bytes());
        let h = read_head(&mut r).unwrap().unwrap();
        assert_eq!(
            (h.method.as_str(), h.path.as_str(), h.len, h.expect, h.host.as_str(), h.origin.as_str()),
            ("POST", "/v1/completions", 12, true, "localhost:8000", "http://localhost:8000")
        );
        assert_eq!((h.auth.as_deref(), h.ask_method.as_deref(), h.ask_headers), (Some("Bearer k"), Some("POST"), None));
        // (the body is left in the reader, for the body's own read)
        let mut rest = String::new();
        r.read_to_string(&mut rest).unwrap();
        assert_eq!(rest, "body");
        // a header that is not text is read, not refused: its bytes are what they are
        let mut r = BufReader::new(&b"GET / HTTP/1.1\r\nHost: x\r\nX-Name: caf\xe9\r\n\r\n"[..]);
        assert_eq!(read_head(&mut r).unwrap().unwrap().host, "x");
        assert!(read_head(&mut BufReader::new(&b""[..])).unwrap().is_none());
    }

    /// A user's message with an image reaches a template that writes an image part as the model's own place as typed parts: Granite Vision's
    /// template (the release's) then writes the turn as the release's processor has it, `<image>` and a new line and the text with nothing before
    /// them, where the same content flattened to a string would follow eight spaces (what the template writes before a string, and transformers
    /// with it: a message given as a string stays so). The images' URLs are the request's, in order, a later turn's too. LFM3-VL's template (the
    /// release's) writes a list's parts and the string they flatten to alike, so its prompts are the ones they were. A model whose place for an
    /// image is another text than the template's, and one that reads no images, get the flattened string.
    #[test]
    fn a_message_with_an_image_is_the_templates_typed_parts() {
        let fixture = |name: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap();
        let granite = Chat::from_template(&fixture("chat_granite_vision.jinja")).unwrap();
        assert_eq!((granite.typed_roles(), granite.image_part().as_deref()), ([true, true, true], Some("<image>\n")));
        let v = json::parse(
            r#"{"messages":[{"role":"user","content":"Name a colour."},{"role":"assistant","content":[{"type":"text","text":"Red."}]},
            {"role":"user","content":[{"type":"image_url","image_url":{"url":"data:a"}},{"type":"image_url","image_url":"data:b"},{"type":"text","text":"Is it here?"}]}]}"#,
        )
        .unwrap();
        let render = |c: &Chat, place: &str, images: bool| -> (String, Vec<String>) {
            let mut urls = crate::tools::Media { sees: true, ..Default::default() };
            let m = messages_for_place(Some(c), &v, images.then_some(&mut urls), false, false, place).unwrap();
            (c.render_json(&Value::Array(m), &crate::chat::Options::new(true)).unwrap(), urls.images)
        };
        let (text, urls) = render(&granite, "<image>\n", true);
        assert_eq!(urls, ["data:a", "data:b"]);
        assert!(
            text.ends_with(
                "<|start_of_role|>user<|end_of_role|>        Name a colour.<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>Red.<|end_of_text|>\n\
                 <|start_of_role|>user<|end_of_role|><image>\n<image>\nIs it here?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
            ),
            "{text:?}"
        );
        // (a model whose place is not what the template writes: the flattened string, each image this process's place for one, which this
        // template writes after its eight spaces)
        let here = crate::tools::image_place();
        let (other, _) = render(&granite, "<img>", true);
        assert!(other.contains(&format!("<|end_of_role|>        {here}{here}Is it here?<|end_of_text|>")), "{other:?}");
        // (LFM3-VL's: the parts and the string are one prompt)
        let lfm = Chat::from_template(&fixture("chat_lfm3_vl.jinja")).unwrap();
        let place = "<|vision_start|><|image|><|vision_end|>";
        assert_eq!(lfm.image_part().as_deref(), Some(place));
        let (typed, urls) = render(&lfm, place, true);
        assert_eq!((typed.clone(), urls.len()), (render(&lfm, "<another>", true).0.replace(here, place), 2));
        assert!(typed.contains(&format!("{place}{place}Is it here?")), "{typed:?}");
        // (a template that reads strings alone writes no image part)
        assert_eq!(Chat::from_template(&qwen3_template()).unwrap().image_part(), None);
    }

    /// A user's message with a clip reaches Muse Spark's template (the release's) as typed parts: it writes an audio part as `<|audio|>`, the model's
    /// place for a clip, and an image part as `<|patch|>`; the turn is the release's processor's text before the places are made long. Given as a
    /// string, the template's escaping would break the place (`< |audio|>`): the typed parts are what keep it. A model that reads no audio refuses the part.
    #[test]
    fn a_message_with_a_clip_is_the_templates_typed_parts() {
        let fixture = |name: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap();
        let muse = Chat::from_template(&fixture("chat_muse_spark.jinja")).unwrap();
        assert_eq!((muse.audio_part().as_deref(), muse.image_part().as_deref()), (Some("<|audio|>"), Some("<|patch|>")));
        let v = json::parse(
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"What is said?"},
            {"type":"image_url","image_url":{"url":"data:a"}}]}]}"#,
        )
        .unwrap();
        let mut m = crate::tools::Media { sees: true, hears: true, ..Default::default() };
        let msgs = messages_for_place(Some(&muse), &v, Some(&mut m), false, false, "<|patch|>").unwrap();
        let text = muse.render_json(&Value::Array(msgs), &crate::chat::Options::new(true)).unwrap();
        assert!(text.contains("<|audio|>What is said?<|patch|>"), "{text:?}");
        assert_eq!((m.images.len(), m.clips.len()), (1, 1));
        // (a template that writes no audio part: the flattened string)
        assert_eq!(Chat::from_template(&qwen3_template()).unwrap().audio_part(), None);
        // (a model that reads images alone: the part is refused in words)
        let mut images = crate::tools::Media { sees: true, ..Default::default() };
        let said = messages_for_place(Some(&muse), &v, Some(&mut images), false, false, "<|patch|>").unwrap_err();
        assert!(said.contains(r#"a message part of type "input_audio": this model reads text and image_url parts"#), "{said}");
    }

    /// Qwen3's own chat template, from the fixture of its tests (as transformers renders it).
    pub(crate) fn qwen3_template() -> String {
        let f = json::parse(include_str!("../tests/fixtures/chat_qwen3.json")).unwrap();
        f.get("template").unwrap().as_str().unwrap().to_string()
    }

    const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#;

    /// A message's content reaches the chat template in the form the client gave it, where the template reads both: Gemma 4's own template (the
    /// fixture) writes a space after each part of a system message given as parts and none after one given as a string, so the two are one token
    /// apart (236743, a space, before `<turn|>`: the recorded vLLM run's 36 ids against Glyd's 35, vLLM handing this template every content as parts).
    /// A string is the template's string branch, as transformers renders it; parts are its parts branch, as transformers and vLLM render them: Glyd
    /// flattened parts to a string. A user's parts are written one after another as the template writes them, not joined by new lines. A template
    /// that reads strings alone (Qwen3's) still gets the parts' texts joined by new lines, and the JSON rule still goes into a system message's text.
    #[test]
    fn content_reaches_the_template_in_the_form_it_was_given() {
        let shared = |template: &str| Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(template).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let text = |sh: &Shared, system: &str, user: &str, extra: &str| -> String {
            let v = json::parse(&format!(r#"{{"messages":[{{"role":"system","content":{system}}},{{"role":"user","content":{user}}}]{extra}}}"#)).unwrap();
            let api = api_of(&v, true, 2048).unwrap();
            chat_text_of(sh, &v, &api, &request_of(&v, 4096, &Params::default())).unwrap().0
        };
        let (string, part) = (r#""Answer in one sentence.""#, r#"[{"type":"text","text":"Answer in one sentence."}]"#);
        let gemma = shared(gemma_template());
        assert_eq!(gemma.chat.as_ref().unwrap().typed_roles(), [true, true, true]);
        let as_string = text(&gemma, string, r#""Why is the sky blue?""#, "");
        assert!(as_string.starts_with("<|turn>system\nAnswer in one sentence.<turn|>\n<|turn>user\nWhy is the sky blue?<turn|>\n"), "{as_string:?}");
        let as_parts = text(&gemma, part, r#"[{"type":"text","text":"Why is the sky blue?"}]"#, "");
        assert!(as_parts.starts_with("<|turn>system\nAnswer in one sentence. <turn|>\n<|turn>user\nWhy is the sky blue?<turn|>\n"), "{as_parts:?}");
        // (a user's parts as the template writes them, each trimmed and nothing between; a part given as a bare string is a text part)
        let two = text(&gemma, string, r#"[{"type":"text","text":"Why is "},"the sky blue?"]"#, "");
        assert!(two.contains("<|turn>user\nWhy isthe sky blue?<turn|>"), "{two:?}");
        // (the JSON rule is appended to the system message's text, whatever form it came in)
        let ruled = text(&gemma, part, r#""hi""#, r#","response_format":{"type":"json_object"}"#);
        assert!(ruled.contains("Answer in one sentence.\n\n") && !ruled.contains("sentence. <turn|>"), "{ruled:?}");
        // (a template that reads strings alone: the parts' texts joined by new lines, as before)
        let qwen = shared(&qwen3_template());
        assert_eq!(qwen.chat.as_ref().unwrap().typed_roles(), [false, false, false]);
        assert!(text(&qwen, part, r#"[{"type":"text","text":"a"},{"type":"text","text":"b"}]"#, "").contains("<|im_start|>user\na\nb<|im_end|>"));
    }

    /// vLLM's `continue_final_message`: the last message left open as transformers renders it (the turn's end cut where its text ends; a template that strips the
    /// text, cut at the text's own end), no generation prompt (Qwen3's writes a last answer after its empty thinking); with no template, the last line open.
    /// Refused in words: with `add_generation_prompt` true, a value that is not true or false, a call `tool_choice` requires, a grammar, a template that drops it.
    #[test]
    fn continue_final_message_leaves_the_last_message_open() {
        let shared = |template: Option<&str>| Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: template.map(|t| Chat::from_template(t).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let text = |sh: &Shared, extra: &str| -> std::result::Result<String, String> {
            let v =
                json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","content":"The answer is "}}]{extra}}}"#)).unwrap();
            let api = api_of(&v, true, 2048)?;
            chat_text_of(sh, &v, &api, &request_of(&v, 4096, &Params::default())).map(|t| t.0).map_err(|e| e.to_string())
        };
        let open = r#","continue_final_message":true"#;
        let qwen = shared(Some(&qwen3_template()));
        assert_eq!(text(&qwen, open).unwrap(), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is ");
        assert!(text(&qwen, "").unwrap().ends_with("The answer is <|im_end|>\n<|im_start|>assistant\n"));
        let trims = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        assert_eq!(text(&shared(Some(trims)), open).unwrap(), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nThe answer is");
        assert_eq!(text(&shared(None), open).unwrap(), "user: hi\nassistant: The answer is ");
        let drops = "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}{% endif %}{% endfor %}";
        assert!(text(&shared(Some(drops)), open).unwrap_err().contains("does not appear"));
        let required = format!(r#","tools":[{WEATHER}],"tool_choice":"required""#);
        for (extra, said) in [
            (r#","add_generation_prompt":true"#, "Cannot set both `continue_final_message` and `add_generation_prompt` to True."),
            (required.as_str(), "a call that tool_choice requires"),
            (r#","guided_regex":"a+""#, "a grammar for the reply"),
        ] {
            assert!(text(&qwen, &format!("{open}{extra}")).unwrap_err().contains(said), "{extra}");
        }
        assert!(text(&qwen, r#","continue_final_message":"yes""#).unwrap_err().contains("must be true or false"));
        let addr = serve_fake(Fake::new(64, 32), Some(&qwen3_template()), 2);
        let (st, body) = call(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"so"}],"continue_final_message":true,"max_tokens":3,"temperature":0}"#,
        );
        assert!(st == 200 && at(&json::parse(&body).unwrap(), &["usage", "completion_tokens"]).as_u64() == Some(3), "{body}");
    }

    /// vLLM's `bad_words` as the sampler's token sequences: each word once, as it begins a text and, where that is another first token of as many tokens, after a
    /// space; vLLM's bounds in its words (the sampler's taking out: `sampler::tests::bad_words_take_a_words_last_token_out`).
    #[test]
    fn bad_words_are_their_tokens_within_vllms_bounds() {
        let sh = Shared {
            tok: crate::tok::tests::toy(&["the", "bad", "word"]),
            chat: None,
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let of = |words: &str| bad_words_of(&sh, &json::parse(&format!(r#"{{"bad_words":{words}}}"#)).unwrap());
        assert_eq!(of(r#"["bad word","bad word"," the"]"#), Ok(vec![vec![2, 3], vec![1]]));
        assert_eq!(of("[]"), Ok(vec![]));
        let many = format!("[{}]", (0..129).map(|i| format!("\"w{i}\"")).collect::<Vec<_>>().join(","));
        assert_eq!(of(&many), Err("Too many bad_words: 129. The max number is 128.".to_string()));
        assert_eq!(of(r#"[""]"#), Err("bad_words entries must tokenize to at least one token.".to_string()));
        assert_eq!(of(&format!("[\"{}\"]", ["the"; 1025].join(" "))), Err("Too many total bad word tokens: 1025. The max is 1024.".to_string()));
        assert_eq!(of("[1]"), Err("`bad_words` must be a list of strings.".to_string()));
    }

    /// SGLang's /parse_function_call and /separate_reasoning: a text read as a reply of the model's is (its tokens, its row, its marks): the calls with their
    /// tools' places and the text they leave; the thinking and the answer, a text that closes its thinking having begun inside it.
    #[test]
    fn a_text_is_read_for_its_calls_and_its_thinking_as_a_reply_is() {
        let call = r#"Sure<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#;
        let (think, closed) = ("<think>sunny</think>Hot", "sunny</think>Hot");
        // (the toy tokenizer's words: the pieces its pre-tokenizer cuts the texts into, runs of word characters and runs of the rest)
        let mut words: Vec<String> = Vec::new();
        for t in [call, think, closed] {
            let mut cur = String::new();
            for ch in t.chars() {
                if !cur.is_empty() && (ch.is_alphanumeric() || ch == '_') != cur.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    words.push(std::mem::take(&mut cur));
                }
                cur.push(ch);
            }
            words.push(cur);
        }
        words.sort();
        words.dedup();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let shared = Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: Some(Chat::from_template(&qwen3_template()).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::new(),
        };
        let read = |b: &str, calls: bool| json::parse(&read_text(&shared, b.as_bytes(), calls).unwrap()).unwrap();
        let v = read(&format!("{{\"text\":{},\"tool_call_parser\":\"qwen25\",\"tools\":[{WEATHER}]}}", jstr(call)), true);
        assert_eq!(
            (at(&v, &["normal_text"]).as_str(), f64_of(at(&v, &["calls", "0", "tool_index"])), at(&v, &["calls", "0", "name"]).as_str()),
            (Some("Sure"), 0.0, Some("get_weather"))
        );
        assert_eq!(json::parse(at(&v, &["calls", "0", "parameters"]).as_str().unwrap()).unwrap(), json::parse(r#"{"city":"Paris"}"#).unwrap());
        // (a call to a tool the request does not list: -1, as SGLang has it)
        assert_eq!(f64_of(at(&read(&format!("{{\"text\":{}}}", jstr(call)), true), &["calls", "0", "tool_index"])), -1.0);
        for t in [think, closed] {
            let v = read(&format!("{{\"text\":{},\"reasoning_parser\":\"qwen3\",\"return_blocks\":true}}", jstr(t)), false);
            assert_eq!((at(&v, &["reasoning_text"]).as_str(), at(&v, &["text"]).as_str()), (Some("sunny"), Some("Hot")), "{t}");
            assert_eq!((at(&v, &["blocks", "0", "type"]).as_str(), at(&v, &["blocks", "1", "text"]).as_str()), (Some("reasoning"), Some("Hot")));
        }
        assert!(read_text(&shared, b"{\"tools\":[]}", true).unwrap_err().contains("`text`"));
    }

    /// A reply held to a grammar begins at once: the prompt closes the thinking and puts no `{` or call opening of its own (the grammar writes it).
    #[test]
    fn the_prompt_of_a_request_held_to_a_grammar() {
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(&qwen3_template()).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let mut bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        bytes.push([&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|im_end|>"].concat());
        let c = crate::constrain::Grammars::new(bytes, &[256], 300).unwrap().compile(&Spec::Regex("[0-9]+".into())).unwrap();
        let msgs = r#""messages":[{"role":"user","content":"A number?"}]"#;
        let text = |body: &str, constraint: bool| {
            let v = json::parse(body).unwrap();
            let mut r = request_of(&v, 4096, &Params::default());
            r.params.constraint = constraint.then(|| c.clone());
            let api = api_of(&v, true, 2048).unwrap();
            chat_text_of(&shared, &v, &api, &r).map(|(t, i, p, _, _)| (t, i, p)).unwrap()
        };
        let body = format!("{{{msgs},\"guided_regex\":\"[0-9]+\",\"chat_template_kwargs\":{{\"enable_thinking\":true}}}}");
        let (t, thinking, prefix) = text(&body, true);
        assert!(t.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{t}");
        assert_eq!((thinking, prefix.as_str()), (false, ""));
        // no grammar: the model's own generation prompt
        let (t, _, prefix) = text(&body, false);
        assert!(t.ends_with("<|im_start|>assistant\n"), "{t}");
        assert_eq!(prefix, "");
        // (vLLM's `enable_in_reasoning`: the grammar holds the reply from its first token, the prompt as the template writes it, its thinking not closed)
        let held = format!(
            "{{{msgs},\"structured_outputs\":{{\"regex\":\"[0-9]+\",\"enable_in_reasoning\":true}},\"chat_template_kwargs\":{{\"enable_thinking\":true}}}}"
        );
        let (t, _, prefix) = text(&held, true);
        assert!(t.ends_with("<|im_start|>assistant\n") && prefix.is_empty(), "{t}");
        // (the grammar of a request is the one the request names: forms that name none, and calls where the tools' format has no grammar, have none)
        let api = |b: &str| api_of(&json::parse(b).unwrap(), true, 2048).unwrap();
        let g = |b: &str| constraint_of(&shared, &json::parse(b).unwrap(), &api(b)).unwrap().is_some();
        assert!(!g(&format!("{{{msgs}}}")));
        assert!(!g(&format!("{{{msgs},\"tools\":[{WEATHER}]}}")));
    }

    /// #560: which calls a request has held, by the server's strict level and the request's own `strict`: (a grammar of the whole reply, for a forced call; the calls' grammar
    /// that holds a call from its opening mark, and whether it holds from the reply's first token). At `forced` an auto call is held where a tool says strict; at `all` unless
    /// every tool says not; at `off` none, the forced one neither. Muse's, Kimi-K3's and Gemma 4's forced calls are held by the calls' grammar, Gemma 4's in its own
    /// call syntax; a tool whose schema that syntax cannot hold is refused in words where its calls would be held, and at no other level.
    #[test]
    fn the_strict_level_says_which_calls_are_held() {
        let words: Vec<String> = (32u8..127).map(|b| (b as char).to_string()).chain(["\n".to_string(), "<|im_end|>".to_string()]).collect();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let sh = |level: Strict, template: &str| Shared {
            tok: crate::tok::tests::toy(&words),
            chat: Some(Chat::from_template(template).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: words.len() + 1,
            operator: Operator { tool_strict: level, ..Operator::default() },
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let held = |sh: &Shared, choice: &str, strict: &str| {
            let tool = WEATHER.replace("\"required\":[\"city\"]}", &format!("\"required\":[\"city\"]}}{strict}"));
            let v = json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"Weather?"}}],"tools":[{tool}]{choice}}}"#)).unwrap();
            let api = api_of(&v, true, sh.vocab).unwrap();
            (constraint_of(sh, &v, &api).unwrap().is_some(), calls_of(sh, &api).unwrap().map(|c| c.started))
        };
        let (named, required) = (r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#, r#","tool_choice":"required""#);
        let xml = qwen35_template();
        let s = sh(Strict::Forced, xml);
        assert_eq!(held(&s, "", ""), (false, None), "the default: an auto call goes free, as before");
        assert_eq!(held(&s, "", r#","strict":true"#), (false, Some(false)));
        assert_eq!((held(&s, named, ""), held(&s, required, "")), ((true, None), (true, None)));
        let s = sh(Strict::All, xml);
        assert_eq!((held(&s, "", ""), held(&s, "", r#","strict":false"#)), ((false, Some(false)), (false, None)));
        // (`function`: a forced call as at `forced`, every other call held to its envelope, a tool's `strict: false` too)
        let s = sh(Strict::Function, xml);
        assert_eq!((held(&s, named, ""), held(&s, "", ""), held(&s, "", r#","strict":false"#)), ((true, None), (false, Some(false)), (false, Some(false))));
        let s = sh(Strict::Off, xml);
        assert_eq!((held(&s, named, ""), held(&s, "", r#","strict":true"#)), ((false, None), (false, None)));
        let s = sh(Strict::Forced, muse_template());
        assert_eq!((held(&s, named, ""), held(&s, required, ""), held(&s, "", "")), ((false, Some(true)), (false, Some(false)), (false, None)));
        // (Gemma 4: its calls in its own syntax, at every level the others have)
        let s = sh(Strict::Forced, gemma_template());
        assert_eq!(
            (held(&s, named, ""), held(&s, required, ""), held(&s, "", ""), held(&s, "", r#","strict":true"#)),
            ((false, Some(true)), (false, Some(true)), (false, None), (false, Some(false)))
        );
        let forced_as =
            |sh: &Shared| properties_of(sh).iter().find(|(n, _)| *n == "tool_calls").map(|(_, v)| at(v, &["forced"]).as_str().map(str::to_string)).unwrap();
        assert_eq!(forced_as(&s).as_deref(), Some("grammar"));
        let s = sh(Strict::All, gemma_template());
        assert_eq!((held(&s, named, ""), held(&s, "", ""), held(&s, "", r#","strict":false"#)), ((false, Some(true)), (false, Some(false)), (false, None)));
        let s = sh(Strict::Function, gemma_template());
        assert_eq!((held(&s, named, ""), held(&s, "", "")), ((false, Some(true)), (false, Some(false))));
        let s = sh(Strict::Off, gemma_template());
        assert_eq!((held(&s, named, ""), held(&s, "", r#","strict":true"#), forced_as(&s).as_deref()), ((false, None), (false, None), Some("prompt")));
        // (a schema Gemma 4's syntax cannot hold: said where the call would be held to it, by the level and the tool's own `strict`)
        let refused = |sh: &Shared, choice: &str, strict: &str| {
            let tool = WEATHER
                .replace(r#"{"type":"string"}"#, r#"{"type":"string","maxLength":8}"#)
                .replace("\"required\":[\"city\"]}", &format!("\"required\":[\"city\"]}}{strict}"));
            let v = json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"Weather?"}}],"tools":[{tool}]{choice}}}"#)).unwrap();
            calls_of(sh, &api_of(&v, true, sh.vocab).unwrap()).map(|c| c.is_some()).map_err(|why| why.contains("`maxLength`") && why.contains("get_weather"))
        };
        let s = sh(Strict::Forced, gemma_template());
        assert_eq!(
            (refused(&s, named, ""), refused(&s, required, ""), refused(&s, "", ""), refused(&s, "", r#","strict":true"#)),
            (Err(true), Err(true), Ok(false), Err(true))
        );
        let s = sh(Strict::Function, gemma_template());
        assert_eq!((refused(&s, named, ""), refused(&s, "", ""), refused(&s, "", r#","strict":true"#)), (Err(true), Ok(true), Err(true)));
        assert_eq!((refused(&sh(Strict::All, gemma_template()), "", ""), refused(&sh(Strict::Off, gemma_template()), named, "")), (Err(true), Ok(false)));
        // (a thinking is not read for calls, Kimi-K3's think channel neither; Gemma 4's is, where a call's mark opens the call as its reader reads it)
        let think_of = |sh: &Shared| {
            let v = json::parse(&format!(
                r#"{{"messages":[{{"role":"user","content":"Weather?"}}],"tools":[{}]}}"#,
                WEATHER.replace("\"required\":[\"city\"]}", "\"required\":[\"city\"]},\"strict\":true")
            ))
            .unwrap();
            calls_of(sh, &api_of(&v, true, sh.vocab).unwrap())
                .unwrap()
                .unwrap()
                .think
                .as_ref()
                .map(|t| (String::from_utf8_lossy(&t.0).into_owned(), String::from_utf8_lossy(&t.1).into_owned()))
        };
        assert_eq!(think_of(&sh(Strict::Forced, crate::chat::KIMI_CHAT)), Some(("<|open|>think<|sep|>".to_string(), "<|close|>think<|sep|>".to_string())));
        assert_eq!((think_of(&sh(Strict::Forced, xml)), think_of(&s)), (Some(("<think>".to_string(), "</think>".to_string())), None));
        // (the other families hold such a schema as they did: the text of a parameter is not held to its length, and nothing is refused)
        assert_eq!(refused(&sh(Strict::Forced, crate::chat::KIMI_CHAT), named, ""), Ok(true));
        let s = sh(Strict::Forced, crate::chat::KIMI_CHAT);
        assert_eq!(
            (held(&s, named, ""), held(&s, required, ""), held(&s, "", r#","strict":true"#)),
            ((false, Some(true)), (false, Some(true)), (false, Some(false)))
        );
    }

    /// What the model is shown: the tools in the template as vLLM's chat path gives them (`tojson` as Python writes it), a conversation with a call and its result, and the opening of a forced call at the end of the
    /// prompt, the thinking closed before it.
    #[test]
    fn the_prompt_of_a_request_with_tools() {
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(&qwen3_template()).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let text = |body: &str| {
            let v = json::parse(body).unwrap();
            let r = request_of(&v, 4096, &Params::default());
            let api = api_of(&v, true, 2048).unwrap();
            chat_text_of(&shared, &v, &api, &r).map(|(t, i, p, _, _)| (t, i, p)).unwrap()
        };
        let head = "<|im_start|>system\nBe brief.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
        let msgs = r#""messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Paris?"}]"#;
        let (t, thinking, prefix) = text(&format!("{{{msgs},\"tools\":[{WEATHER}]}}"));
        assert_eq!(
            (t.as_str(), thinking, prefix.as_str()),
            (format!("{head}<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n").as_str(), false, "")
        );
        // none: the tools are shown all the same (vLLM does), and no call is read
        assert_eq!(text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":\"none\"}}")).0, t);
        // no tools: no tools block
        let (plain, _, _) = text(&format!("{{{msgs}}}"));
        assert!(plain.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n") && !plain.contains("# Tools"), "{plain}");
        // a call and its result in the conversation (as Open WebUI sends them: the arguments a string, the content null)
        let conv = r#""messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"sunny, 20C"}]"#;
        let (t, _, _) = text(&format!("{{{conv},\"tools\":[{WEATHER}]}}"));
        assert_eq!(t, format!("{head}<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Paris\"}}}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nsunny, 20C\n</tool_response><|im_end|>\n<|im_start|>assistant\n"));
        // a forced call: the thinking is closed in the prompt and the call opened (for a named function, to its arguments)
        let (t, thinking, prefix) =
            text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}}}"));
        assert!(t.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "), "{t}");
        assert_eq!((thinking, prefix.as_str()), (false, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "));
        let (t, _, prefix) =
            text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":\"required\",\"chat_template_kwargs\":{{\"enable_thinking\":true}}}}"));
        assert!(t.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n{\"name\": \""), "{t}");
        assert_eq!(prefix, "<tool_call>\n{\"name\": \"");
        // the thinking of the model, left on: the generation prompt as it is
        let (t, _, _) = text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"chat_template_kwargs\":{{\"enable_thinking\":false}}}}"));
        assert!(t.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{t}");
    }

    /// A server whose model says `reply` (a few characters a token) after any prompt, with Qwen3's template.
    /// Kimi-K3's forced call: its own opening at the prompt's end (the think channel closed empty, an empty response, the call opened; a named function's to its
    /// arguments), and none where the call is not forced.
    #[test]
    fn a_kimi_prompt_ends_with_its_forced_call() {
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(crate::chat::KIMI_CHAT).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let text = |body: &str| {
            let v = json::parse(body).unwrap();
            let r = request_of(&v, 4096, &Params::default());
            let api = api_of(&v, true, 2048).unwrap();
            chat_text_of(&shared, &v, &api, &r).map(|(t, _, p, _, _)| (t, p)).unwrap()
        };
        let msgs = r#""messages":[{"role":"user","content":"Weather in Paris?"}]"#;
        let (t, p) = text(&format!("{{{msgs},\"tools\":[{WEATHER}]}}"));
        assert!(t.ends_with(crate::conv::XTML_THINK) && p.is_empty(), "{t}");
        let (t, p) = text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}}}"));
        assert_eq!(p, crate::xtml::forced(true, Some("get_weather")));
        assert!(t.ends_with(&format!("{}{p}", crate::conv::XTML_THINK)), "{t}");
        let (_, p) = text(&format!("{{{msgs},\"tools\":[{WEATHER}, {}],\"tool_choice\":\"required\"}}", WEATHER.replace("get_weather", "get_time")));
        assert_eq!(p, crate::xtml::forced(true, None));
    }

    /// Inkling's forced call (its calls' markup derived from its template, `tools::Row::raw`): the prompt opens a block, and for a named function writes the
    /// name, the call's mark and its object up to the arguments; the block's head once where the generation prompt ends with it (Inkling's, not Inkling 2's).
    /// A request with tools and no forced call is the template's prompt alone.
    #[test]
    fn an_inkling_prompt_ends_with_its_forced_call() {
        use crate::reader::INK_HEADER;
        for (family, src) in
            [("Inkling", include_str!("../tests/fixtures/chat_inkling.jinja")), ("Inkling 2", include_str!("../tests/fixtures/chat_inkling2.jinja"))]
        {
            let shared = Shared {
                tok: crate::tok::tests::toy(&["x"]),
                chat: Some(Chat::from_template(src).unwrap()),
                name: "m".into(),
                defaults: Params::default(),
                window: 4096,
                vocab: 2048,
                operator: Operator::default(),
                refused: &[],
                rt: crate::runtime::context::Context::process().clone(),
            };
            let text = |body: &str| {
                let v = json::parse(body).unwrap();
                let r = request_of(&v, 4096, &Params::default());
                let api = api_of(&v, true, 2048).unwrap();
                chat_text_of(&shared, &v, &api, &r).map(|(t, _, p, _, _)| (t, p)).unwrap()
            };
            let msgs = r#""messages":[{"role":"user","content":"Weather in Paris?"}]"#;
            let (plain, p) = text(&format!("{{{msgs},\"tools\":[{WEATHER}]}}"));
            assert!(p.is_empty() && plain.ends_with(INK_HEADER) == (family == "Inkling"), "{family}: {plain}");
            let call = "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":";
            let (t, p) = text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}}}"));
            assert_eq!(t, format!("{plain}{p}"), "{family}");
            assert!(t.ends_with(&format!("{INK_HEADER}{call}")) && t.matches(&format!("{INK_HEADER}{INK_HEADER}")).count() == 0, "{family}: {t}");
            let (t, p) = text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":\"required\"}}"));
            assert_eq!(
                (t.ends_with(INK_HEADER), p.as_str(), t.matches(&format!("{INK_HEADER}{INK_HEADER}")).count()),
                (true, if family == "Inkling" { "" } else { INK_HEADER }, 0),
                "{family}: {t}"
            );
        }
    }

    /// A template that opens the thinking with no switch for it (GLM-5.3-Flash's): a forced call closes it empty before the call's opening.
    #[test]
    fn a_forced_call_closes_a_thinking_the_template_opens() {
        // (its calls GLM's, as it writes them in an assistant's turn: the row derived from it)
        let template = "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}{% for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}{% for k, v in c.function.arguments.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>{% endfor %}</tool_call>{% endfor %}{% endfor %}{% if tools %}<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>{% endif %}{%- if add_generation_prompt %}<|assistant|><think>{% endif %}";
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(template).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let text = |body: &str| {
            let v = json::parse(body).unwrap();
            let r = request_of(&v, 4096, &Params::default());
            let api = api_of(&v, true, 2048).unwrap();
            chat_text_of(&shared, &v, &api, &r).map(|(t, i, p, _, _)| (t, i, p)).unwrap()
        };
        let msgs = r#""messages":[{"role":"user","content":"Weather in Paris?"}]"#;
        let (t, thinking, _) = text(&format!("{{{msgs},\"tools\":[{WEATHER}]}}"));
        assert!(t.ends_with("<|assistant|><think>") && thinking, "{t}");
        let (t, thinking, p) =
            text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}}}"));
        assert!(!thinking && t.ends_with(&format!("<|assistant|><think></think>{p}")) && p.starts_with("<tool_call>get_weather"), "{t}");
    }

    /// MiniCPM5's template (as published) opens the thinking with `<think>\n` where `enable_thinking` is on; its tokenizer has `<think>` and `</think>`
    /// as added tokens that are not special (8 and 9) and `/think` as a special one. The reply's `</think>` (one token) closes the thinking and the text after
    /// it is the answer, whole and streamed. Before, `/think` was taken for a mark read by its id inside `</think>`, the close was never found, and the
    /// whole reply, `</think>` and answer, was `reasoning_content`.
    #[test]
    fn minicpm5s_thinking_closes_at_its_added_token() {
        let marks = ["<s>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>", "/think", "/no_think"];
        let words = [&marks[..], &["First,", " brief.", "\n", "\n\n", "2+2=4."]].concat();
        let tok = crate::tok::tests::toy_added(&words, &["<s>", "<tool_call>", "</tool_call>", "/think", "/no_think"], &["<think>", "</think>"]);
        let id = |w: &str| words.iter().position(|x| *x == w).unwrap() as u32 + 1;
        let shared = Shared {
            tok,
            chat: Some(Chat::from_template(include_str!("../tests/fixtures/chat_minicpm5.jinja")).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let body = r#"{"messages":[{"role":"user","content":"What is 2+2?"}],"chat_template_kwargs":{"enable_thinking":true}}"#;
        let v = json::parse(body).unwrap();
        let r = request_of(&v, 4096, &Params::default());
        let api = api_of(&v, true, 2048).unwrap();
        let (text, in_thinking, ..) = chat_text_of(&shared, &v, &api, &r).unwrap();
        assert!(text.ends_with("<|im_start|>assistant\n<think>\n") && in_thinking, "{text}");
        // (no special token is read as a mark: the row derived from the template has its calls' marks as text (`<function name="` ...), and `/think` is a part of
        // `</think>`, which the tokenizer reads as its own token)
        let names: Vec<String> = reader_marks(&shared).ids().iter().map(|(n, _)| n.clone()).collect();
        assert!(names.is_empty(), "{names:?}");
        assert!(shared.chat.as_ref().unwrap().row().derived);
        let reply = [id("First,"), id(" brief."), id("\n"), id("</think>"), id("\n\n"), id("2+2=4.")];
        for skip in [true, false] {
            let mut c = Choice::new(crate::choice::Cfg {
                chat: true,
                in_thinking,
                skip_special: skip,
                marks: shared.chat.as_ref().map(|c| c.row().split_marks()),
                by_id: reader_marks(&shared),
                ..crate::choice::Cfg::default()
            });
            let (mut reasoning, mut content) = (String::new(), String::new());
            for t in reply {
                let d = c.token(&shared.tok, t).unwrap();
                reasoning.push_str(&d.reasoning);
                content.push_str(&d.content);
            }
            let (d, done) = c.end(&shared.tok, crate::sched::Finish::Stop).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
            assert_eq!((reasoning.as_str(), content.as_str(), done.content.as_deref()), ("First, brief.", "2+2=4.", Some("2+2=4.")), "skip {skip}");
        }
    }

    pub(crate) fn serve_script(reply: &str) -> std::net::SocketAddr {
        serve_script_with(reply, &qwen3_template())
    }

    /// `serve_script` with the chat template given.
    pub(crate) fn serve_script_with(reply: &str, template: &str) -> std::net::SocketAddr {
        serve_script_marked(reply, template, "<|im_end|>")
    }

    /// `serve_script_with` where the reply's special token is `mark` (a piece of its own, and a special token of the tokenizer).
    pub(crate) fn serve_script_marked(reply: &str, template: &str, mark: &str) -> std::net::SocketAddr {
        serve_script_named(reply, template, mark, "fake")
    }

    /// `serve_script_marked` for the model of the name `name` (a Hub id, `ORG/NAME`, where a test makes a variant over it).
    pub(crate) fn serve_script_named(reply: &str, template: &str, mark: &str, name: &str) -> std::net::SocketAddr {
        serve_script_full(reply, template, mark, name, crate::runtime::context::Context::process().clone())
    }

    /// `serve_script` on the runtime context `rt` (its own store of responses, its own figures).
    pub(crate) fn serve_script_in(reply: &str, rt: Arc<crate::runtime::context::Context>) -> std::net::SocketAddr {
        serve_script_full(reply, &qwen3_template(), "<|im_end|>", "fake", rt)
    }

    fn serve_script_full(reply: &str, template: &str, mark: &str, name: &str, rt: Arc<crate::runtime::context::Context>) -> std::net::SocketAddr {
        serve_rounds_full(&[reply], template, &[mark], name, rt)
    }

    /// A model that says `rounds` in turn, as many tool results as its prompt has before it: a chat whose calls the server runs itself.
    pub(crate) fn serve_rounds(rounds: &[&str], rt: Arc<crate::runtime::context::Context>) -> std::net::SocketAddr {
        serve_rounds_full(rounds, &qwen3_template(), &["<|im_end|>", "<tool_response>"], "fake", rt)
    }

    fn serve_rounds_full(rounds: &[&str], template: &str, marks: &[&str], name: &str, rt: Arc<crate::runtime::context::Context>) -> std::net::SocketAddr {
        // (a special token of the reply is a piece of its own)
        let mut words: Vec<String> = Vec::new();
        let mut id_of = |w: String| -> u32 {
            let id = words.iter().position(|x| *x == w).unwrap_or_else(|| {
                words.push(w.clone());
                words.len() - 1
            });
            id as u32 + 1
        };
        let mut scripts: Vec<Vec<u32>> = Vec::new();
        for reply in rounds {
            let mut script = Vec::new();
            for (k, part) in reply.split(marks[0]).enumerate() {
                if k > 0 {
                    script.push(id_of(marks[0].to_string()));
                }
                let chars: Vec<char> = part.chars().collect();
                script.extend(chars.chunks(4).map(|c| id_of(c.iter().collect::<String>())));
            }
            scripts.push(script);
        }
        // (a chat of several rounds with its tools written out takes more pages than one reply)
        let mut f = Fake::new(if marks.len() > 1 { 512 } else { 64 }, 32);
        match marks.get(1) {
            Some(result) => f.rounds = Some((id_of(result.to_string()), scripts)),
            None => f.script = scripts.pop(),
        }
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let window = f.store.len() * crate::kv::PAGE;
        let shared = Arc::new(Shared {
            tok: crate::tok::tests::toy_with(&refs, marks),
            chat: Some(Chat::from_template(template).unwrap()),
            name: name.into(),
            defaults: Params { temperature: 0.0, ..Params::default() },
            window,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: rt.clone(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let addr = listen_in("127.0.0.1:0", name, window, None, false, tx.clone(), Arc::new(AtomicBool::new(false)), crate::ops::Life::global(), rt).unwrap();
        std::thread::spawn(move || work_with(&mut Sched::new(f, 4), shared, &rx, &tx));
        addr
    }

    /// A chat reply ends where the model's own chat template ends a turn, for every family's template the repository holds: the engine's end token here
    /// is another (the fake's, as Qwen3.5-0.8B's config names `<|endoftext|>` and its template ends a turn with `<|im_end|>`), the model writes the
    /// template's end of turn and then more, and the reply is the text before it, finished by `stop`, its usage counting the end token: what vLLM
    /// answers. Before this a reply ran on to the config's end token. A plain completion ends there too, and not with `ignore_eos`. Kimi-K3's
    /// `<|close|>` closes a part of a turn and ends no reply.
    #[test]
    fn a_chat_ends_at_its_templates_end_of_turn() {
        let chat = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":6,"temperature":0}"#;
        let reply = |addr, path: &str, body: &str| {
            let (st, text) = call(addr, path, body);
            assert_eq!(st, 200, "{text}");
            let d = json::parse(&text).unwrap();
            let c = at(&d, &["choices", "0"]).clone();
            // (the reply's text: a chat's content, or its thinking where the template's prompt opens the thinking and the reply is all of it)
            let said = |m: &Value| ["content", "reasoning_content"].iter().filter_map(|k| m.get(k)?.as_str()).find(|t| !t.is_empty()).map(str::to_string);
            let text = c.get("message").map_or_else(|| at(&c, &["text"]).as_str().map(str::to_string), said);
            (text, at(&c, &["finish_reason"]).as_str().map(str::to_string), at(&d, &["usage", "completion_tokens"]).as_i64())
        };
        let qwen3 = qwen3_template();
        for (family, template, mark) in [
            ("Qwen3", qwen3.as_str(), "<|im_end|>"),
            ("Qwen3.5", qwen35_template(), "<|im_end|>"),
            ("Qwen3.8", include_str!("../tests/fixtures/chat_qwen38_tools.jinja"), "<|im_end|>"),
            ("Gemma 4", gemma_template(), "<turn|>"),
            ("GLM-5.3", include_str!("../tests/fixtures/chat_glm53_tools.jinja"), "<|user|>"),
            ("DeepSeek-V4.1", include_str!("../tests/fixtures/chat_deepseek_v41.jinja"), "<｜end▁of▁sentence｜>"),
            ("Nemotron 3", include_str!("../tests/fixtures/chat_nemotron3_tools.jinja"), "<|im_end|>"),
            ("Ergo", include_str!("../tests/fixtures/chat_ergo.jinja"), "<ctrl100>"),
            ("Muse", include_str!("../tests/fixtures/chat_muse_atem.jinja"), "<|eot|>"),
        ] {
            let addr = serve_script_marked(&format!("abcd{mark}wxyz"), template, mark);
            let (text, finish, made) = reply(addr, "/v1/chat/completions", chat);
            assert_eq!((finish.as_deref(), made), (Some("stop"), Some(2)), "{family}");
            // (Muse's reply is read by its own markup, which this script does not write: its count and its finish say where it ended)
            assert!(text.as_deref() == Some("abcd") || family == "Muse", "{family}: {text:?}");
            let (text, finish, made) = reply(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":6,"temperature":0}"#);
            assert_eq!((finish.as_deref(), made), (Some("stop"), Some(2)), "{family}: a completion");
            assert!(text.as_deref() == Some("abcd") || family == "Muse", "{family}: a completion: {text:?}");
            let (_, finish, made) = reply(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":6,"temperature":0,"ignore_eos":true}"#);
            assert_eq!((finish.as_deref(), made), (Some("length"), Some(6)), "{family}: ignore_eos");
        }
        let addr = serve_script_marked("abcd<|close|>wxyz", crate::chat::KIMI_CHAT, "<|close|>");
        let (text, _, made) = reply(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":6,"temperature":0}"#);
        assert!(text.as_deref().is_some_and(|t| t.ends_with("wxyz")) && made > Some(2), "Kimi-K3: a mark inside a turn: {text:?} {made:?}");
    }

    /// A streamed chat answer put together: (thinking, content, the calls as (id, name, arguments) by index, the finish reasons, the usage's completion tokens).
    #[allow(clippy::type_complexity)]
    pub(crate) fn put_together(body: &str) -> (String, String, Vec<(String, String, String)>, Vec<String>, Option<f64>) {
        let (mut think, mut content, mut calls, mut finishes, mut usage) =
            (String::new(), String::new(), Vec::<(String, String, String)>::new(), Vec::new(), None);
        for e in events(body) {
            let Some(c) = e.get("choices").and_then(|c| c.as_array()).and_then(|c| c.first()) else {
                if let Some(u) = e.get("usage") {
                    usage = Some(f64_of(at(u, &["completion_tokens"])));
                }
                continue;
            };
            if let Some(d) = c.get("delta") {
                think.push_str(d.get("reasoning_content").and_then(Value::as_str).unwrap_or(""));
                content.push_str(d.get("content").and_then(Value::as_str).unwrap_or(""));
                for t in d.get("tool_calls").and_then(Value::as_array).unwrap_or(&[]) {
                    let i = f64_of(at(t, &["index"])) as usize;
                    while calls.len() <= i {
                        calls.push(Default::default());
                    }
                    if let Some(id) = t.get("id").and_then(Value::as_str) {
                        assert_eq!(t.get("type").and_then(Value::as_str), Some("function"));
                        calls[i].0 = id.to_string();
                        calls[i].1 = at(t, &["function", "name"]).as_str().unwrap().to_string();
                    }
                    calls[i].2.push_str(t.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str).unwrap_or(""));
                }
            }
            if let Some(f) = c.get("finish_reason").and_then(Value::as_str) {
                finishes.push(f.to_string());
            }
        }
        (think, content, calls, finishes, usage)
    }

    /// A chat whose reasoning is hidden (`include_reasoning: false`) has no log-probabilities, as vLLM's: they would spell the reasoning out token by token; a chat that shows its reasoning has them, and a plain completion's are as asked.
    #[test]
    fn hidden_reasoning_is_not_spelled_out_by_log_probabilities() {
        let addr = serve_script("<think>\nsecret thought\n</think>\n\nthe answer");
        let q =
            |extra: &str| format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":200,\"logprobs\":true,\"top_logprobs\":1{extra}}}");
        let (st, body) = call(addr, "/v1/chat/completions", &q(",\"include_reasoning\":false"));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "message", "content"]).as_str().map(str::trim), at(&d, &["choices", "0", "logprobs"])),
            (Some("the answer"), &Value::Null),
            "{body}"
        );
        assert!(!body.contains("secr") && !body.contains("thought"), "{body}");
        let (_, body) = call(addr, "/v1/chat/completions", &q(",\"include_reasoning\":false,\"stream\":true"));
        let (think, content, _, _, _) = put_together(&body);
        assert!(!body.contains("secr") && !body.contains("thought") && think.is_empty() && content.trim() == "the answer", "{body}");
        for e in events(&body) {
            for c in e.get("choices").and_then(Value::as_array).unwrap_or(&[]) {
                assert_eq!(c.get("logprobs"), Some(&Value::Null), "{body}");
            }
        }
        // the reasoning shown: the log-probabilities are there, and so is its text
        let (_, body) = call(addr, "/v1/chat/completions", &q(""));
        let d = json::parse(&body).unwrap();
        assert!(at(&d, &["choices", "0", "logprobs", "content"]).as_array().is_some_and(|l| l.len() > 5), "{body}");
        assert_eq!(at(&d, &["choices", "0", "message", "reasoning_content"]).as_str().map(str::trim), Some("secret thought"), "{body}");
        // a plain completion has no reasoning to hide: the field changes nothing for it
        let (st, body) = call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":4,"logprobs":1,"include_reasoning":false}"#);
        assert_eq!(st, 200, "{body}");
        assert!(at(&json::parse(&body).unwrap(), &["choices", "0", "logprobs", "tokens"]).as_array().is_some_and(|t| !t.is_empty()), "{body}");
    }

    /// `stream_options` with nothing in it is none, as in vLLM (an empty dict is false there): a request that always sends it, whether it streams or not, is answered; one with an option and no stream is not.
    #[test]
    fn an_empty_stream_options_is_none() {
        let a = |t: &str| api_of(&json::parse(t).unwrap(), true, 100).map(|a| (a.stream, a.include_usage));
        assert_eq!(a(r#"{"stream_options":{}}"#), Ok((false, false)));
        assert_eq!(a(r#"{"stream_options":null}"#), Ok((false, false)));
        assert_eq!(a(r#"{"stream":true,"stream_options":{}}"#), Ok((true, false)));
        assert_eq!(a(r#"{"stream":true,"stream_options":{"include_usage":true}}"#), Ok((true, true)));
        assert!(a(r#"{"stream_options":{"include_usage":true}}"#).unwrap_err().contains("only be defined when `stream=True`"));
    }

    /// Fill in the middle: the prompt is the text before, `suffix` the text after, and the model's own tokens put them in order (`<prefix>BEFORE<suffix>AFTER<middle>`); a model with no such tokens refuses `suffix`, in words.
    #[test]
    fn a_suffix_is_a_fill_in_the_middle() {
        let shared = |words: &[&str]| Shared {
            tok: crate::tok::tests::toy(words),
            chat: None,
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let ask = |sh: &Shared, body: &str| {
            let v = json::parse(body).unwrap();
            let api = api_of(&v, false, sh.vocab).unwrap();
            prompts_of(sh, &v, false, &api, &request_of(&v, sh.window, &sh.defaults))
        };
        let qwen = shared(&["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "def", "add", "return", "a"]);
        let p = ask(&qwen, r#"{"prompt":"def add","suffix":"return a"}"#).unwrap();
        // (the ids the toy gives: the three tokens are 1, 2, 3 and the words after them)
        assert_eq!(p[0].ids, [1, 4, 5, 2, 6, 7, 3]);
        assert_eq!(p[0].text, "def add");
        // an empty suffix is the end of the file (still a fill in the middle); none, or null, is a plain prompt
        assert_eq!(ask(&qwen, r#"{"prompt":"def add","suffix":""}"#).unwrap()[0].ids, [1, 4, 5, 2, 3]);
        assert_eq!(ask(&qwen, r#"{"prompt":"def add"}"#).unwrap()[0].ids, [4, 5]);
        assert_eq!(ask(&qwen, r#"{"prompt":"def add","suffix":null}"#).unwrap()[0].ids, [4, 5]);
        let e = |sh: &Shared, b: &str| ask(sh, b).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e(&qwen, r#"{"prompt":["a","b"],"suffix":"x"}"#).contains("`prompt` that is one string"));
        assert!(e(&qwen, r#"{"prompt":"a","suffix":5}"#).contains("`suffix` must be a string"));
        assert!(e(&shared(&["def", "add"]), r#"{"prompt":"def","suffix":"add"}"#).contains("no fill-in-the-middle tokens"));
        // (a model that has only part of the set has none)
        assert!(e(&shared(&["<|fim_prefix|>", "<|fim_suffix|>", "def"]), r#"{"prompt":"def","suffix":"def"}"#).contains("no fill-in-the-middle tokens"));
    }

    /// OpenAI's error form: `{"error": {"message", "type", "param", "code"}}` with the status a client keys on, for what the server itself refuses as for what a request does; a streamed reply's chunks carry `usage: null` where the usage is asked for.
    /// #1006: a streamed delta's tool calls are one entry for each call, as OpenAI and vLLM stream them: a call's start and the arguments that came in the same
    /// delta are one entry (LlamaIndex reads the first entry of a delta's `tool_calls` alone, and lost the `{` that was a second entry of the same index); two
    /// calls are two entries; more arguments alone are an entry of the index alone.
    #[test]
    fn a_deltas_call_is_one_entry() {
        let start = |index: usize, name: &str| ToolEv::Start { index, id: format!("chatcmpl-tool-{index}"), name: name.into() };
        let args = |index: usize, a: &str| ToolEv::Args { index, args: a.into() };
        let d = Delta {
            calls: vec![start(0, "get_weather"), args(0, "{"), args(0, "\"city\": \"Paris\""), args(0, "}"), start(1, "get_time")],
            ..Delta::default()
        };
        assert_eq!(
            delta_fields(&d),
            r#""tool_calls":[{"index":0,"id":"chatcmpl-tool-0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}},{"index":1,"id":"chatcmpl-tool-1","type":"function","function":{"name":"get_time"}}]"#
        );
        let d = Delta { content: "Sure.".into(), calls: vec![args(1, "{}")], ..Delta::default() };
        assert_eq!(delta_fields(&d), r#""content":"Sure.","tool_calls":[{"index":1,"function":{"arguments":"{}"}}]"#);
        // (each entry of a delta's calls is of another index, so the first entry is the whole of what the delta says of its call)
        let d = Delta { calls: vec![args(0, "}"), start(1, "get_time"), args(1, "{")], ..Delta::default() };
        let v = json::parse(&format!("{{{}}}", delta_fields(&d))).unwrap();
        let indexes: Vec<f64> = v.get("tool_calls").and_then(Value::as_array).unwrap().iter().map(|e| f64_of(e.get("index").unwrap())).collect();
        assert_eq!(indexes, [0.0, 1.0]);
    }

    #[test]
    fn errors_and_streams_as_openai_writes_them() {
        let addr = serve_fake_with(Fake::new(64, 32), None, 2, false, Some("k"), &[]);
        let raw = |method: &str, path: &str, auth: bool| {
            let mut c = TcpStream::connect(addr).unwrap();
            let a = if auth { "Authorization: Bearer k\r\n" } else { "" };
            c.write_all(format!("{method} {path} HTTP/1.1\r\nHost: x\r\n{a}Content-Length: 0\r\n\r\n").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            let (head, body) = out.split_once("\r\n\r\n").unwrap();
            (head.to_string(), json::parse(body).unwrap_or_else(|e| panic!("{body}: {e}")))
        };
        let shape = |b: &Value, kind: &str, code: Option<&str>| {
            assert_eq!(at(b, &["error", "type"]).as_str(), Some(kind), "{b:?}");
            assert_eq!(at(b, &["error", "param"]), &Value::Null);
            assert_eq!(at(b, &["error", "code"]).as_str(), code, "{b:?}");
            assert!(at(b, &["error", "message"]).as_str().is_some_and(|m| !m.is_empty()));
        };
        let (h, b) = raw("GET", "/v1/models", false);
        assert!(h.starts_with("HTTP/1.1 401") && h.contains("WWW-Authenticate: Bearer"), "{h}");
        shape(&b, "authentication_error", Some("invalid_api_key"));
        let (h, b) = raw("GET", "/v1/nothing", true);
        assert!(h.starts_with("HTTP/1.1 404"), "{h}");
        shape(&b, "invalid_request_error", None);
        let (h, b) = raw("PUT", "/v1/chat/completions", true);
        assert!(h.starts_with("HTTP/1.1 405"), "{h}");
        shape(&b, "invalid_request_error", None);
        // a body past the limit is 413, before any of it is read
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\nContent-Length: 99999999999\r\n\r\n").unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 413 Payload Too Large"), "{out}");
        shape(&json::parse(out.split_once("\r\n\r\n").unwrap().1).unwrap(), "invalid_request_error", None);
        let (_, b) = raw("GET", "/v1/nothing", true);
        assert_eq!(at(&b, &["error", "message"]).as_str(), Some("Invalid URL (GET /v1/nothing)"));
        // one model by its name, as `models.retrieve` asks (the slash of an org's model name may be written %2F)
        let (h, b) = raw("GET", "/v1/models/fake", true);
        assert!(h.starts_with("HTTP/1.1 200"), "{h}");
        assert_eq!((at(&b, &["id"]).as_str(), at(&b, &["object"]).as_str()), (Some("fake"), Some("model")));
        // (#257) the model's other names: each a card of the one model in the list, the name it is served by first
        assert_eq!(served_names("a/b:c, d@1 ,e+f").unwrap(), ["a/b:c", "d@1", "e+f"]);
        for bad in ["", "a,", "a,a", "-a", "a b", "a\nb", &"x".repeat(129), "1,2,3,4,5,6,7,8,9"] {
            assert!(served_names(bad).is_err(), "{bad:?}");
        }
        let list = json::parse(&model_list("m", 4096, &["n".to_string(), "o".to_string()], vec![], None)).unwrap();
        let ids: Vec<_> = at(&list, &["data"]).as_array().unwrap().iter().map(|c| c.get("id").and_then(Value::as_str).unwrap().to_string()).collect();
        assert_eq!(ids, ["m", "n", "o"]);
        assert_eq!((at(&list, &["first_id"]).as_str(), at(&list, &["last_id"]).as_str()), (Some("m"), Some("o")));
        assert_eq!(at(&list, &["data"]).as_array().unwrap()[1].get("root").and_then(Value::as_str), Some("m"));
        let alone = json::parse(&model_list("m", 4096, &[], vec![], None)).unwrap();
        assert_eq!(at(&alone, &["last_id"]).as_str(), Some("m"));
        let (h, b) = raw("GET", "/v1/models/gpt-4", true);
        assert!(h.starts_with("HTTP/1.1 404"), "{h}");
        assert!(at(&b, &["error", "message"]).as_str().unwrap().contains("`gpt-4` does not exist"));
        // a refused request: the type, and no code where there is none to act on
        let mut c = TcpStream::connect(addr).unwrap();
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"n":0}"#;
        c.write_all(
            format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes(),
        )
        .unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 400"), "{out}");
        shape(&json::parse(out.split_once("\r\n\r\n").unwrap().1).unwrap(), "invalid_request_error", None);
        // a stream that asks for its usage: every chunk has `usage` (null), the last has it and no choices
        let open = serve_fake(Fake::new(64, 32), None, 2);
        let chat = r#""messages":[{"role":"user","content":"hello there"}],"max_tokens":3,"temperature":0"#;
        let (st, raw_out) = call(open, "/v1/chat/completions", &format!("{{{chat},\"stream\":true,\"stream_options\":{{\"include_usage\":true}}}}"));
        assert_eq!(st, 200, "{raw_out}");
        let evs = events(&raw_out);
        let chunks: Vec<&Value> = evs.iter().filter(|e| e.get("object").is_some()).collect();
        assert!(chunks.len() > 2, "{raw_out}");
        let (last, rest) = chunks.split_last().unwrap();
        assert!(rest.iter().all(|e| e.get("usage") == Some(&Value::Null)), "{raw_out}");
        assert_eq!((at(last, &["choices"]).as_array().map(<[Value]>::len), f64_of(at(last, &["usage", "completion_tokens"]))), (Some(0), 3.0));
    }

    const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    fn chat_body(extra: &str) -> String {
        chat_body_with(WEATHER, extra)
    }

    fn chat_body_with(tool: &str, extra: &str) -> String {
        format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"Weather in Paris?\"}}],\"max_tokens\":200,\"tools\":[{tool}]{extra}}}")
    }

    /// Tool calls through the API as vLLM's hermes parser gives them: the call (an id, the function, its arguments as Python writes them) in `tool_calls`, the content null and the finish reason `tool_calls`, the same
    /// streamed (the function when its name is complete, then the arguments) with the usage counting the end token; an ordinary answer where tools are offered is an ordinary reply; a block that is not a call is text;
    /// the thinking apart from the call; only the first of several where `parallel_tool_calls` is false; none read where the choice is none.
    #[test]
    fn tool_calls_through_the_api() {
        let addr = serve_script(CALL);
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(""));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        let c = at(&d, &["choices", "0"]);
        assert_eq!(at(c, &["finish_reason"]).as_str(), Some("tool_calls"));
        assert_eq!(at(c, &["message", "content"]), &Value::Null);
        let tc = at(c, &["message", "tool_calls"]).as_array().unwrap();
        assert_eq!(tc.len(), 1);
        let id = at(&tc[0], &["id"]).as_str().unwrap();
        assert!(id.starts_with("chatcmpl-tool-") && id.len() == 30, "{id}");
        assert_eq!(
            (at(&tc[0], &["type"]).as_str(), at(&tc[0], &["function", "name"]).as_str(), at(&tc[0], &["function", "arguments"]).as_str()),
            (Some("function"), Some("get_weather"), Some("{\"city\": \"Paris\"}"))
        );
        assert_eq!(f64_of(at(&d, &["usage", "completion_tokens"])), (CALL.chars().count().div_ceil(4) + 1) as f64, "the pieces of the call and the end token");
        // streamed: a chunk with the function (its id), chunks of arguments, the finish; nothing as content; the same call
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(",\"stream\":true,\"stream_options\":{\"include_usage\":true}"));
        assert_eq!(st, 200);
        let (think, content, calls, finishes, usage) = put_together(&body);
        assert_eq!((think.as_str(), content.as_str(), finishes), ("", "", vec!["tool_calls".to_string()]));
        assert_eq!(calls.len(), 1);
        assert!(calls[0].0.starts_with("chatcmpl-tool-") && calls[0].1 == "get_weather" && calls[0].2 == "{\"city\": \"Paris\"}", "{calls:?}");
        assert_eq!(usage, Some((CALL.chars().count().div_ceil(4) + 1) as f64));
        // the first chunk of the call names the function and has no arguments; the rest have no id
        let ev = events(&body);
        let starts: Vec<&Value> = ev
            .iter()
            .filter_map(|e| {
                e.get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|c| c.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(|t| t.as_array())
                    .and_then(|t| t.first())
            })
            .collect();
        assert!(
            starts[0].get("id").is_some() && at(starts[0], &["function"]).get("arguments").is_none() && starts[1..].iter().all(|t| t.get("id").is_none()),
            "{starts:?}"
        );
        // an Open WebUI chat: every request carries its tools, and the model answers in text (a normal reply, whole and streamed)
        let talk = serve_script("The weather in Paris is sunny.");
        let (st, body) = call(talk, "/v1/chat/completions", &chat_body(""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (st, at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
            (200, Some("The weather in Paris is sunny."), Some("stop")),
            "{body}"
        );
        assert!(at(&d, &["choices", "0", "message"]).get("tool_calls").is_none());
        let (_, body) = call(talk, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.as_str(), calls.len(), finishes), ("The weather in Paris is sunny.", 0, vec!["stop".to_string()]));
        // text before the call is content; the call's own text is not
        let both = serve_script(&format!("Let me look.\n{CALL}"));
        let (_, body) = call(both, "/v1/chat/completions", &chat_body(""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
            (Some("Let me look.\n"), Some("tool_calls"))
        );
        let (_, body) = call(both, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.as_str(), calls.len(), finishes), ("Let me look.\n", 1, vec!["tool_calls".to_string()]));
        // the thinking apart from the call
        let thought = serve_script(&format!("<think>\nParis, so the weather tool.\n</think>\n\n{CALL}"));
        let (_, body) = call(thought, "/v1/chat/completions", &chat_body(""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (
                at(&d, &["choices", "0", "message", "reasoning_content"]).as_str(),
                at(&d, &["choices", "0", "message", "reasoning"]).as_str(),
                at(&d, &["choices", "0", "message", "content"])
            ),
            (Some("Paris, so the weather tool."), Some("Paris, so the weather tool."), &Value::Null),
            "{body}"
        );
        assert_eq!(at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str(), Some("get_weather"));
        let (_, body) = call(thought, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (think, content, calls, _, _) = put_together(&body);
        assert_eq!((think.as_str(), content.as_str(), calls.len()), ("Paris, so the weather tool.", "", 1), "{body}");
        // a block that is not a call is text, never an error
        for text in [
            "<tool_call>\nnot json\n</tool_call>",
            "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>",
            "Ok <tool_call>\n{\"name\": \"f\", \"arguments\": {",
        ] {
            let bad = serve_script(text);
            let (st, body) = call(bad, "/v1/chat/completions", &chat_body(""));
            let d = json::parse(&body).unwrap();
            assert_eq!(
                (st, at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
                (200, Some(text), Some("stop")),
                "{text}: {body}"
            );
            assert!(at(&d, &["choices", "0", "message"]).get("tool_calls").is_none());
        }
        let bad = serve_script("<tool_call>\nnot json\n</tool_call>");
        let (_, body) = call(bad, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.as_str(), calls.len(), finishes), ("<tool_call>\nnot json\n</tool_call>", 0, vec!["stop".to_string()]));
        // two calls: both, or the first where parallel calls are off
        let two = serve_script(&format!("{CALL}\n{}", CALL.replace("Paris", "Rome")));
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(""));
        assert_eq!(at(&json::parse(&body).unwrap(), &["choices", "0", "message", "tool_calls"]).as_array().unwrap().len(), 2);
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(",\"parallel_tool_calls\":false"));
        let one = json::parse(&body).unwrap();
        assert_eq!(at(&one, &["choices", "0", "message", "tool_calls"]).as_array().unwrap().len(), 1);
        assert!(at(&one, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str().unwrap().contains("Paris"));
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(",\"parallel_tool_calls\":false,\"stream\":true"));
        let (_, _, calls, _, _) = put_together(&body);
        assert_eq!(calls.len(), 1);
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        assert_eq!(put_together(&body).2.len(), 2);
        // several choices, each its own call (top_k 1 so that every draw is the model's one token)
        let pair = ",\"n\":2,\"temperature\":1,\"top_k\":1";
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(pair));
        let d = json::parse(&body).unwrap();
        for i in 0..2 {
            let c = at(&d, &["choices", &i.to_string()]);
            assert_eq!(
                (
                    at(c, &["finish_reason"]).as_str(),
                    at(c, &["message", "tool_calls"]).as_array().unwrap().len(),
                    at(c, &["message", "tool_calls", "0", "function", "name"]).as_str()
                ),
                (Some("tool_calls"), 1, Some("get_weather")),
                "{body}"
            );
        }
        assert_ne!(
            at(&d, &["choices", "0", "message", "tool_calls", "0", "id"]),
            at(&d, &["choices", "1", "message", "tool_calls", "0", "id"]),
            "each call has an id of its own"
        );
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(&format!("{pair},\"stream\":true,\"stream_options\":{{\"include_usage\":true}}")));
        let (mut per, mut finishes) = (vec![0usize; 2], vec![0usize; 2]);
        for e in events(&body) {
            if let Some(c) = e.get("choices").and_then(|c| c.as_array()).and_then(|c| c.first()) {
                let i = f64_of(at(c, &["index"])) as usize;
                per[i] += c
                    .get("delta")
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(|t| t.as_array())
                    .map_or(0, |t| t.iter().filter(|x| x.get("id").is_some()).count());
                finishes[i] += (c.get("finish_reason").and_then(Value::as_str) == Some("tool_calls")) as usize;
            }
        }
        assert_eq!((per, finishes), (vec![1, 1], vec![1, 1]), "{body}");
        // tool_choice none: the tools were shown, the text stays text
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(",\"tool_choice\":\"none\""));
        let d = json::parse(&body).unwrap();
        assert_eq!((at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()), (Some(CALL), Some("stop")));
        // refused, in vLLM's words
        for (extra, want) in [
            (",\"tool_choice\":\"sometimes\"", "Invalid value for `tool_choice`"),
            (",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"nope\"}}", "does not match any of the specified `tools`"),
        ] {
            let (st, body) = call(addr, "/v1/chat/completions", &chat_body(extra));
            assert!(st == 400 && body.contains(want), "{extra}: {st} {body}");
        }
        let (st, body) = call(addr, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[]}");
        assert!(st == 400 && body.contains("must not be an empty array"), "{body}");
        let (st, body) = call(addr, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tool_choice\":\"auto\"}");
        assert!(st == 400 && body.contains("`tools` must be set"), "{body}");
    }

    /// A model that writes a tool's answer after its call, as Qwen3's template writes one (`<tool_response>`), has its reply end there where the request has
    /// tools (`Chat::reply_ends`): the call before it is read and the one after it is not, whole or streamed, and the finish is the call's; a made-up answer with
    /// no call before it is not sent. A request with no tools is sent the text as the model wrote it.
    #[test]
    fn a_reply_ends_where_the_model_writes_a_tools_answer() {
        let addr = serve_script(&format!("{CALL}\n<tool_response>\nsunny, 30C\n</tool_response>\n{CALL}"));
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(""));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        let c = at(&d, &["choices", "0"]);
        assert_eq!((at(c, &["finish_reason"]).as_str(), at(c, &["message", "content"])), (Some("tool_calls"), &Value::Null), "{body}");
        assert_eq!(at(c, &["message", "tool_calls"]).as_array().map(<[Value]>::len), Some(1), "{body}");
        let (st, raw) = call(addr, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        assert_eq!(st, 200, "{raw}");
        assert!(!raw.contains("\"index\":1") && raw.contains("\"finish_reason\":\"tool_calls\""), "{raw}");
        // (a made-up answer and no call)
        let addr = serve_script("<tool_response>\nsunny, 30C\n</tool_response>\nIt is sunny.");
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(""));
        assert_eq!(st, 200, "{body}");
        let c = at(&json::parse(&body).unwrap(), &["choices", "0"]).clone();
        assert!(!body.contains("sunny") && at(&c, &["finish_reason"]).as_str() == Some("stop"), "{body}");
        let plain = r#"{"messages":[{"role":"user","content":"Weather in Paris?"}],"max_tokens":200}"#;
        let (st, body) = call(addr, "/v1/chat/completions", plain);
        assert_eq!(st, 200, "{body}");
        let text = at(&json::parse(&body).unwrap(), &["choices", "0", "message", "content"]).as_str().unwrap_or_default().to_string();
        assert!(text.contains("<tool_response>\nsunny, 30C") && text.ends_with("It is sunny."), "{text}");
    }

    /// A forced call: the reply begins in the prompt with the call's opening and the model writes the rest, which is read as a call (a named function's finish reason is the reply's own, as vLLM's: `stop`; a required one's is
    /// `tool_calls`).
    #[test]
    fn a_call_that_is_asked_for() {
        let named = r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#;
        let addr = serve_script("{\"city\": \"Paris\"}}\n</tool_call>");
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(named));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "finish_reason"]).as_str(), at(&d, &["choices", "0", "message", "content"]).as_str()),
            (Some("stop"), Some("")),
            "{body}"
        );
        assert_eq!(
            (
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str(),
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str()
            ),
            (Some("get_weather"), Some("{\"city\": \"Paris\"}"))
        );
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(&format!("{named},\"stream\":true")));
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.as_str(), finishes), ("", vec!["stop".to_string()]));
        assert!(calls[0].1 == "get_weather" && calls[0].2 == "{\"city\": \"Paris\"}", "{calls:?}");
        // required: the model names the function
        let any = serve_script("get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>");
        let (_, body) = call(any, "/v1/chat/completions", &chat_body(",\"tool_choice\":\"required\""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "finish_reason"]).as_str(), at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str()),
            (Some("tool_calls"), Some("get_weather")),
            "{body}"
        );
        let (_, body) = call(any, "/v1/chat/completions", &chat_body(",\"tool_choice\":\"required\",\"stream\":true"));
        let (_, _, calls, finishes, _) = put_together(&body);
        assert_eq!((finishes, calls[0].1.as_str(), calls[0].2.as_str()), (vec!["tool_calls".to_string()], "get_weather", "{\"city\": \"Paris\"}"));
        // a forced call the model does not complete is text, and no failure
        let cut = serve_script("{\"city\": ");
        let (st, body) = call(cut, "/v1/chat/completions", &chat_body(named));
        let d = json::parse(&body).unwrap();
        assert_eq!((st, at(&d, &["choices", "0", "finish_reason"]).as_str()), (200, Some("stop")), "{body}");
        assert!(at(&d, &["choices", "0", "message"]).get("tool_calls").is_none());
    }

    /// The tools parts of Qwen3.5's own chat template (tests/fixtures), which writes its calls as XML.
    fn qwen35_template() -> &'static str {
        include_str!("../tests/fixtures/chat_qwen35_tools.jinja")
    }

    pub(crate) fn gemma_template() -> &'static str {
        include_str!("../tests/fixtures/chat_gemma4_tools.jinja")
    }

    const GEMMA_CALL: &str = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";

    /// Gemma 4 (its template, its markup): the prompt has the tools as the template declares them and the thought channel closed; a call written in its own marks is an OpenAI tool call, whole and streamed, whether
    /// the model chose it, was asked for a function or for a call; the thought channel is the reasoning, not text.
    #[test]
    fn gemma_4_tool_calls_and_thinking() {
        // the prompt
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(gemma_template()).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let prompt = |extra: &str| {
            let v = json::parse(&chat_body(extra)).unwrap();
            let api = api_of(&v, true, 100).unwrap();
            let r = request_of(&v, 4096, &Params::default());
            chat_text_of(&shared, &v, &api, &r).unwrap()
        };
        let (t, thinking, p, _, _) = prompt("");
        assert!(
            t.contains("<|tool>declaration:get_weather{description:<|\"|>Get the weather<|\"|>") && t.ends_with("<|turn>model\n<|channel>thought\n<channel|>"),
            "{t}"
        );
        assert!(!thinking && p.is_empty());
        // a function asked for: the call opened in the prompt, to the arguments' brace; a call: to `call:`
        let (t, _, p, _, _) = prompt(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        assert_eq!(p, "<|tool_call>call:get_weather{");
        assert!(t.ends_with(&format!("<|channel>thought\n<channel|>{p}")), "{t}");
        let (_, _, p, _, _) = prompt(r#","tool_choice":"required""#);
        assert_eq!(p, "<|tool_call>call:");
        // (a call and its answer in the history: the arguments an object, the answer after it)
        let v = json::parse(r#"{"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"18 C"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]}"#).unwrap();
        let api = api_of(&v, true, 100).unwrap();
        let (t, ..) = chat_text_of(&shared, &v, &api, &request_of(&v, 4096, &Params::default())).unwrap();
        assert!(
            t.contains(
                "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|><|tool_response>response:get_weather{value:<|\"|>18 C<|\"|>}<tool_response|>"
            ),
            "{t}"
        );

        // the reply
        let addr = serve_script_with(GEMMA_CALL, gemma_template());
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(""));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        let c = at(&d, &["choices", "0"]);
        assert_eq!((at(c, &["finish_reason"]).as_str(), at(c, &["message", "content"])), (Some("tool_calls"), &Value::Null), "{body}");
        assert_eq!(
            (
                at(c, &["message", "tool_calls", "0", "function", "name"]).as_str(),
                json::parse(at(c, &["message", "tool_calls", "0", "function", "arguments"]).as_str().unwrap()).unwrap()
            ),
            (Some("get_weather"), json::parse(r#"{"city":"Paris"}"#).unwrap())
        );
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.trim(), finishes), ("", vec!["tool_calls".to_string()]), "{body}");
        assert_eq!(calls[0].1, "get_weather");
        assert_eq!(json::parse(&calls[0].2).unwrap(), json::parse(r#"{"city":"Paris"}"#).unwrap(), "{calls:?}");
        assert!(body.matches("\"arguments\"").count() > 2, "the arguments come in pieces: {body}");
        // asked for a function: the model writes the arguments on from the brace
        let named = r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#;
        let addr = serve_script_with("city:<|\"|>Paris<|\"|>}<tool_call|>", gemma_template());
        for extra in [named.to_string(), format!("{named},\"stream\":true")] {
            let (_, body) = call(addr, "/v1/chat/completions", &chat_body(&extra));
            let calls = if extra.contains("stream") {
                put_together(&body).2.into_iter().map(|c| (c.1, c.2)).collect::<Vec<_>>()
            } else {
                let d = json::parse(&body).unwrap();
                vec![(
                    at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str().unwrap().to_string(),
                    at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str().unwrap().to_string(),
                )]
            };
            assert_eq!(calls[0].0, "get_weather", "{body}");
            assert_eq!(json::parse(&calls[0].1).unwrap(), json::parse(r#"{"city":"Paris"}"#).unwrap(), "{body}");
        }
        // asked for a call: the model names the function
        let addr = serve_script_with("get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>", gemma_template());
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(r#","tool_choice":"required""#));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "finish_reason"]).as_str(), at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str()),
            (Some("tool_calls"), Some("get_weather")),
            "{body}"
        );

        // the thought channel is the reasoning, the answer the content (the tokens are special ones in the reply: the reader sees them)
        let addr = serve_script_with("<|channel>thought\nLet me look.\n<channel|>The answer.", gemma_template());
        let ask = |extra: &str| format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":200{extra}}}");
        let (_, body) = call(addr, "/v1/chat/completions", &ask(""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (
                at(&d, &["choices", "0", "message", "reasoning_content"]).as_str().map(str::trim),
                at(&d, &["choices", "0", "message", "content"]).as_str().map(str::trim)
            ),
            (Some("Let me look."), Some("The answer.")),
            "{body}"
        );
        assert!(!body.contains("channel"), "{body}");
        let (_, body) = call(addr, "/v1/chat/completions", &ask(",\"stream\":true"));
        let (think, content, _, _, _) = put_together(&body);
        assert_eq!((think.trim(), content.trim()), ("Let me look.", "The answer."), "{body}");
    }

    pub(crate) fn muse_template() -> &'static str {
        include_str!("../tests/fixtures/chat_muse_atem.jinja")
    }

    const MUSE_CALL: &str = " to=self<|message|>Need the weather.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";

    /// Muse (its ATEM protocol): the prompt has the tools and the recipients; a message to `self` is the reasoning, one to a function an ATEM block that is an OpenAI tool call (whole and streamed), a function or a call asked for
    /// opened in the prompt, and a message to `user` the answer.
    #[test]
    fn muse_tool_calls_and_thinking() {
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(muse_template()).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let prompt = |extra: &str| {
            let v = json::parse(&chat_body(extra)).unwrap();
            let api = api_of(&v, true, 100).unwrap();
            let r = request_of(&v, 4096, &Params::default());
            chat_text_of(&shared, &v, &api, &r).unwrap()
        };
        let (t, thinking, p, _, _) = prompt("");
        assert!(t.contains("<atem:function_calls>") && t.contains("\"name\": \"get_weather\"") && t.ends_with("<|start|>assistant"), "{t}");
        assert!(!thinking && p.is_empty());
        let (t, _, p, _, _) = prompt(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        assert_eq!(p, " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n");
        assert!(t.ends_with(&format!("<|start|>assistant{p}")), "{t}");
        let (_, _, p, _, _) = prompt(r#","tool_choice":"required""#);
        assert_eq!(p, " to=");

        let addr = serve_script_with(MUSE_CALL, muse_template());
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(""));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        let c = at(&d, &["choices", "0"]);
        assert_eq!(
            (at(c, &["finish_reason"]).as_str(), at(c, &["message", "reasoning_content"]).as_str().map(str::trim)),
            (Some("tool_calls"), Some("Need the weather.")),
            "{body}"
        );
        assert_eq!(
            (at(c, &["message", "tool_calls", "0", "function", "name"]).as_str(), at(c, &["message", "tool_calls", "0", "function", "arguments"]).as_str()),
            (Some("get_weather"), Some("{\"city\": \"Paris\"}")),
            "{body}"
        );
        assert!(!body.contains("atem") && !body.contains("<|"), "{body}");
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (think, content, calls, finishes, _) = put_together(&body);
        assert_eq!((think.trim(), content.trim(), finishes), ("Need the weather.", "", vec!["tool_calls".to_string()]), "{body}");
        assert_eq!((calls[0].1.as_str(), calls[0].2.as_str()), ("get_weather", "{\"city\": \"Paris\"}"), "{calls:?}");
        // asked for a function: the model writes the parameters on
        let addr = serve_script_with("<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>", muse_template());
        let named = r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#;
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(named));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str(),
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str()
            ),
            (Some("get_weather"), Some("{\"city\": \"Paris\"}")),
            "{body}"
        );
        // the answer to the user
        let addr = serve_script_with(" to=self<|message|>Easy.<|eom|><|start|>assistant to=user<|message|>It is sunny.<|eot|>", muse_template());
        let ask = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":200}";
        let (_, body) = call(addr, "/v1/chat/completions", ask);
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (
                at(&d, &["choices", "0", "message", "reasoning_content"]).as_str().map(str::trim),
                at(&d, &["choices", "0", "message", "content"]).as_str().map(str::trim)
            ),
            (Some("Easy."), Some("It is sunny.")),
            "{body}"
        );
    }

    /// Every family's tool call through both APIs, as its own template and markup have it: the OpenAI chat (whole and streamed) and Anthropic's Messages (whole and streamed) each give the call of `get_weather` with
    /// `{"city": "Paris"}`, and the finish reason or stop reason of a call.
    #[test]
    fn every_family_calls_a_tool_through_both_apis() {
        let weather_anthropic = r#"{"name":"get_weather","description":"Get the weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}"#;
        // (a template that opens the thinking itself: the model closes it and then calls)
        let after_thinking = |call: &str| -> &'static str { Box::leak(format!("Need it.\n</think>\n\n{call}").into_boxed_str()) };
        let families: Vec<(&str, String, &str)> = vec![
            ("Qwen3 (hermes)", qwen3_template(), CALL),
            ("Qwen3.5 (XML)", qwen35_template().to_string(), XML_CALL),
            ("Qwen3.8 (XML)", include_str!("../tests/fixtures/chat_qwen38_tools.jinja").to_string(), after_thinking(XML_CALL)),
            ("GLM-5.3-Flash", include_str!("../tests/fixtures/chat_glm53_tools.jinja").to_string(), after_thinking("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>")),
            ("DeepSeek-V4 (DSML)", crate::chat::DSV4_CHAT.to_string(), "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"),
            ("Gemma 4", gemma_template().to_string(), GEMMA_CALL),
            ("Muse (ATEM)", muse_template().to_string(), MUSE_CALL),
        ];
        let paris = json::parse(r#"{"city":"Paris"}"#).unwrap();
        for (name, template, reply) in families {
            let addr = serve_script_with(reply, &template);
            // OpenAI: whole
            let (st, body) = call(addr, "/v1/chat/completions", &chat_body(""));
            assert_eq!(st, 200, "{name}: {body}");
            let d = json::parse(&body).unwrap();
            let c = at(&d, &["choices", "0"]);
            assert_eq!(at(c, &["finish_reason"]).as_str(), Some("tool_calls"), "{name}: {body}");
            assert_eq!(at(c, &["message", "tool_calls", "0", "function", "name"]).as_str(), Some("get_weather"), "{name}: {body}");
            assert_eq!(json::parse(at(c, &["message", "tool_calls", "0", "function", "arguments"]).as_str().unwrap()).unwrap(), paris, "{name}: {body}");
            // OpenAI: streamed
            let (_, body) = call(addr, "/v1/chat/completions", &chat_body(",\"stream\":true"));
            let (_, _, calls, finishes, _) = put_together(&body);
            assert_eq!(finishes, vec!["tool_calls".to_string()], "{name}: {body}");
            assert_eq!((calls[0].1.as_str(), json::parse(&calls[0].2).unwrap()), ("get_weather", paris.clone()), "{name}: {body}");
            // Anthropic: whole and streamed
            let q = |extra: &str| {
                format!(r#"{{"max_tokens":200,"tools":[{weather_anthropic}],"messages":[{{"role":"user","content":"Weather in Paris?"}}]{extra}}}"#)
            };
            let (st, body) = call(addr, "/v1/messages", &q(""));
            assert_eq!(st, 200, "{name}: {body}");
            let d = json::parse(&body).unwrap();
            let tu = d
                .get("content")
                .and_then(Value::as_array)
                .unwrap()
                .iter()
                .find(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
                .unwrap_or_else(|| panic!("{name}: {body}"));
            assert_eq!(
                (at(tu, &["name"]).as_str(), at(tu, &["input"]), at(&d, &["stop_reason"]).as_str()),
                (Some("get_weather"), &paris, Some("tool_use")),
                "{name}: {body}"
            );
            let (_, body) = call(addr, "/v1/messages", &q(r#","stream":true"#));
            let args: String = body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| json::parse(d).ok())
                .filter_map(|e| e.get("delta").and_then(|d| d.get("partial_json")).and_then(Value::as_str).map(str::to_string))
                .collect();
            assert_eq!(json::parse(&args).unwrap(), paris, "{name}: {body}");
            assert!(body.contains("\"stop_reason\":\"tool_use\""), "{name}: {body}");
        }
    }

    /// A request for thinking gets a reply that begins with a thinking block, whole and streamed, empty where the model closes its thinking at once and writes
    /// no answer (the GPU job's random model did: a reply with no content block at all, which a client reading the first block fails on).
    #[test]
    fn a_thinking_reply_begins_with_its_thinking_block() {
        let addr = serve_script_with("</think>\n\n", include_str!("../tests/fixtures/chat_qwen38_tools.jinja"));
        let q = |extra: &str| {
            format!(r#"{{"max_tokens":50,"thinking":{{"type":"enabled","budget_tokens":20}},"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#)
        };
        let (st, body) = call(addr, "/v1/messages", &q(""));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        assert_eq!((at(&d, &["content", "0", "type"]).as_str(), at(&d, &["content", "0", "thinking"]).as_str()), (Some("thinking"), Some("")), "{body}");
        let (_, body) = call(addr, "/v1/messages", &q(r#","stream":true"#));
        let first = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| json::parse(d).ok())
            .find(|e| e.get("type").and_then(Value::as_str) == Some("content_block_start"));
        assert_eq!(first.as_ref().and_then(|e| at(e, &["content_block", "type"]).as_str()), Some("thinking"), "{body}");
        // (without thinking asked for, no thinking block)
        let (_, body) = call(addr, "/v1/messages", r#"{"max_tokens":50,"messages":[{"role":"user","content":"Hi"}]}"#);
        assert!(!body.contains("\"type\":\"thinking\""), "{body}");
    }

    /// The random model that `logitsmodel qwen35 DIR --servable` makes serves a client: its tokenizer reads the template's text and the characters of JSON, its template takes tools, its end token is named, and the
    /// grammars of a JSON schema and of a forced call (Qwen3.8's XML) compile on its tokens, so that a client gets valid structured output and a valid call from weights that write random characters.
    #[cfg(feature = "dev")]
    #[test]
    fn a_servable_random_model_takes_grammars() {
        let dir = std::env::temp_dir().join(format!("glyd-servable-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5_text","eos_token_id":2,"vocab_size":4096}"#).unwrap();
        crate::logits::write_serving_files(&dir, include_str!("../tests/fixtures/chat_qwen38_tools.jinja")).unwrap();
        let tok = Tok::load(&dir).unwrap();
        let sh = Shared {
            tok,
            chat: Chat::load(&dir).unwrap(),
            name: "tiny".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 4096,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        assert!(sh.chat.is_some());
        // the text: every character known, the markers one token each, the end token the config's
        let ids = sh.tok.encode_with("<|im_start|>user\nHi {\"a\": [1, 2.5, true]}<|im_end|>", false).unwrap();
        assert_eq!(ids[0], 1);
        assert_eq!(*ids.last().unwrap(), 2);
        assert!(!ids.contains(&0), "{ids:?}");
        assert_eq!(sh.tok.decode(&ids).unwrap(), "<|im_start|>user\nHi {\"a\": [1, 2.5, true]}<|im_end|>");
        let chat = |extra: &str| json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"Weather in Paris?"}}],"max_tokens":40{extra}}}"#)).unwrap();
        let tool = r#","tools":[{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"]}}}]"#;
        // a plain chat, the thinking left to the template (it opens `<think>`)
        let p = prepare(&sh, &chat("")).unwrap();
        assert!(p.pr.ids.len() > 5 && p.pr.in_thinking && p.r.params.constraint.is_none());
        // a JSON schema: a grammar
        let p = prepare(&sh, &chat(r#","response_format":{"type":"json_schema","json_schema":{"name":"w","schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}"#)).unwrap();
        assert!(p.r.params.constraint.is_some());
        // a forced call: its opening in the prompt, its arguments a grammar
        for choice in [r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#, r#","tool_choice":"required""#] {
            let p = prepare(&sh, &chat(&format!("{tool}{choice}"))).unwrap();
            assert!(p.pr.text.contains("<tool_call>") && p.r.params.constraint.is_some(), "{choice}: {}", p.pr.text);
        }
        // (the named call's grammar, in the served tokenizer's tokens: the call with both required keys is taken, one that closes with none or with one is not)
        let p = prepare(&sh, &chat(&format!(r#"{tool},"tool_choice":{{"type":"function","function":{{"name":"get_weather"}}}}"#))).unwrap();
        let c = p.r.params.constraint.clone().unwrap();
        let takes = |text: &str| {
            let mut g = c.start();
            for t in sh.tok.encode_with(text, false).unwrap() {
                if !g.allowed()[t as usize] {
                    return false;
                }
                g.consume(t);
            }
            g.accepting()
        };
        let (city, days, close) = ("<parameter=city>\nParis\n</parameter>\n", "<parameter=days>\n3\n</parameter>\n", "</function>\n</tool_call>");
        assert!(takes(&format!("{city}{days}{close}")));
        assert!(!takes(close) && !takes(&format!("{city}{close}")) && !takes(&format!("{days}{close}")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    const XML_CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

    /// What a model whose template writes XML calls is shown: the tools as that template gives them, a call of the conversation and its result in XML, and the opening of a forced call (a named function's through the line after
    /// its name, a required one's through `<function=`) at the end of the prompt, the thinking closed before it.
    #[test]
    fn the_prompt_of_a_request_with_xml_tools() {
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(qwen35_template()).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let text = |body: &str| {
            let v = json::parse(body).unwrap();
            let r = request_of(&v, 4096, &Params::default());
            let api = api_of(&v, true, 2048).unwrap();
            chat_text_of(&shared, &v, &api, &r).map(|(t, i, p, _, _)| (t, i, p)).unwrap()
        };
        let head = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n";
        let msgs = r#""messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Paris?"}]"#;
        let (t, thinking, prefix) = text(&format!("{{{msgs},\"tools\":[{WEATHER}]}}"));
        assert!(
            t.starts_with(head)
                && t.ends_with(
                    "</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
            "{t}"
        );
        assert_eq!((thinking, prefix.as_str()), (false, ""));
        // a call and its result in the conversation (the arguments a string, as Open WebUI sends them): the call as the template writes it, the arguments an object
        let conv = r#""messages":[{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"sunny, 20C"}]"#;
        let (t, _, _) = text(&format!("{{{conv},\"tools\":[{WEATHER}]}}"));
        assert!(t.contains("<|im_start|>assistant\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nsunny, 20C\n</tool_response><|im_end|>\n"), "{t}");
        // a forced call: the thinking closed in the prompt and the call opened
        let (t, thinking, prefix) =
            text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}}}"));
        assert!(t.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n"), "{t}");
        assert_eq!((thinking, prefix.as_str()), (false, "<tool_call>\n<function=get_weather>\n"));
        let (t, _, prefix) =
            text(&format!("{{{msgs},\"tools\":[{WEATHER}],\"tool_choice\":\"required\",\"chat_template_kwargs\":{{\"enable_thinking\":true}}}}"));
        assert!(t.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function="), "{t}");
        assert_eq!(prefix, "<tool_call>\n<function=");
    }

    /// Tool calls through the API as vLLM's `qwen3_coder` parser gives them: the call (an id, the function, its arguments as Python writes them, each parameter typed by the tool's schema) in `tool_calls`, the content null and the
    /// finish reason `tool_calls`; an ordinary answer where tools are offered is an ordinary reply; what is not a call is text; the text before the call is the content; only the first of several calls where
    /// `parallel_tool_calls` is false; none read where the choice is none.
    #[test]
    fn xml_tool_calls_through_the_api() {
        let addr = serve_script_with(XML_CALL, qwen35_template());
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(""));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        let c = at(&d, &["choices", "0"]);
        assert_eq!((at(c, &["finish_reason"]).as_str(), at(c, &["message", "content"])), (Some("tool_calls"), &Value::Null));
        let tc = at(c, &["message", "tool_calls"]).as_array().unwrap();
        assert_eq!(tc.len(), 1);
        let id = at(&tc[0], &["id"]).as_str().unwrap();
        assert!(id.starts_with("chatcmpl-tool-") && id.len() == 30, "{id}");
        assert_eq!(
            (at(&tc[0], &["type"]).as_str(), at(&tc[0], &["function", "name"]).as_str(), at(&tc[0], &["function", "arguments"]).as_str()),
            (Some("function"), Some("get_weather"), Some("{\"city\": \"Paris\"}"))
        );
        assert_eq!(
            f64_of(at(&d, &["usage", "completion_tokens"])),
            (XML_CALL.chars().count().div_ceil(4) + 1) as f64,
            "the pieces of the call and the end token"
        );
        // the types of the tool's schema
        let forecast = r#"{"type":"function","function":{"name":"forecast","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"tags":{"type":"array"}}}}}"#;
        let typed = serve_script_with("<tool_call>\n<function=forecast>\n<parameter=city>\n12\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\nFalse\n</parameter>\n<parameter=tags>\n[\"a\", \"é\"]\n</parameter>\n</function>\n</tool_call>", qwen35_template());
        let (_, body) = call(typed, "/v1/chat/completions", &chat_body_with(forecast, ""));
        assert_eq!(
            at(&json::parse(&body).unwrap(), &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str(),
            Some("{\"city\": \"12\", \"days\": 3, \"metric\": false, \"tags\": [\"a\", \"é\"]}"),
            "{body}"
        );
        // an ordinary answer, with the tools offered
        let talk = serve_script_with("The weather in Paris is sunny.", qwen35_template());
        let (_, body) = call(talk, "/v1/chat/completions", &chat_body(""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
            (Some("The weather in Paris is sunny."), Some("stop")),
            "{body}"
        );
        assert!(at(&d, &["choices", "0", "message"]).get("tool_calls").is_none());
        // text before the call is content
        let both = serve_script_with(&format!("Let me look.\n\n{XML_CALL}"), qwen35_template());
        let (_, body) = call(both, "/v1/chat/completions", &chat_body(""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
            (Some("Let me look.\n\n"), Some("tool_calls"))
        );
        // what is not a call is text, never an error: a JSON call (Qwen3's) in a block, a function with no `>`
        for text in [
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "Ok <tool_call>\n<function=get_weather\n</tool_call>",
        ] {
            let bad = serve_script_with(text, qwen35_template());
            let (st, body) = call(bad, "/v1/chat/completions", &chat_body(""));
            let d = json::parse(&body).unwrap();
            assert_eq!(
                (st, at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
                (200, Some(text), Some("stop")),
                "{text}: {body}"
            );
            assert!(at(&d, &["choices", "0", "message"]).get("tool_calls").is_none());
        }
        // two calls: both, or the first where parallel calls are off
        let two = serve_script_with(&format!("{XML_CALL}\n{}", XML_CALL.replace("Paris", "Rome")), qwen35_template());
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(""));
        assert_eq!(at(&json::parse(&body).unwrap(), &["choices", "0", "message", "tool_calls"]).as_array().unwrap().len(), 2);
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(",\"parallel_tool_calls\":false"));
        let one = json::parse(&body).unwrap();
        assert_eq!(at(&one, &["choices", "0", "message", "tool_calls"]).as_array().unwrap().len(), 1);
        assert!(at(&one, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str().unwrap().contains("Paris"));
        // tool_choice none: the tools were shown, the text stays text
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(",\"tool_choice\":\"none\""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "message", "content"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
            (Some(XML_CALL), Some("stop"))
        );
    }

    /// The same calls streamed: a chunk with the function (its id), chunks of arguments (the `{`, each parameter when its end is written, the `}`), the finish; the text before the call as content; the thinking apart; what is not a
    /// call as text; the first call only where parallel calls are off; each choice its own calls.
    #[test]
    fn xml_tool_calls_streamed() {
        let addr = serve_script_with(XML_CALL, qwen35_template());
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(",\"stream\":true,\"stream_options\":{\"include_usage\":true}"));
        assert_eq!(st, 200);
        let (think, content, calls, finishes, usage) = put_together(&body);
        assert_eq!((think.as_str(), content.as_str(), finishes), ("", "", vec!["tool_calls".to_string()]));
        assert_eq!(calls.len(), 1);
        assert!(calls[0].0.starts_with("chatcmpl-tool-") && calls[0].1 == "get_weather" && calls[0].2 == "{\"city\": \"Paris\"}", "{calls:?}");
        assert_eq!(usage, Some((XML_CALL.chars().count().div_ceil(4) + 1) as f64));
        // the first chunk of the call names the function and has no arguments; the rest have no id
        let ev = events(&body);
        let starts: Vec<&Value> = ev
            .iter()
            .filter_map(|e| {
                e.get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|c| c.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(|t| t.as_array())
                    .and_then(|t| t.first())
            })
            .collect();
        assert!(
            starts[0].get("id").is_some() && at(starts[0], &["function"]).get("arguments").is_none() && starts[1..].iter().all(|t| t.get("id").is_none()),
            "{starts:?}"
        );
        // the arguments come as the parameters are written, a chunk each: the `{`, then `"city": "Paris"`, then the `}`
        let pieces: Vec<&str> = starts.iter().filter_map(|t| t.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str)).collect();
        assert_eq!(pieces, vec!["{", "\"city\": \"Paris\"", "}"]);
        for e in &ev {
            assert!(
                e.get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|c| c.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(|t| t.as_array())
                    .map_or(true, |t| t.len() == 1),
                "a chunk of one update: {e:?}"
            );
        }
        // the types of the tool's schema, as in the whole reply
        let forecast = r#"{"type":"function","function":{"name":"forecast","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"tags":{"type":"array"}}}}}"#;
        let typed = serve_script_with("<tool_call>\n<function=forecast>\n<parameter=city>\n12\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\nFalse\n</parameter>\n<parameter=tags>\n[\"a\", \"é\"]\n</parameter>\n</function>\n</tool_call>", qwen35_template());
        let (_, body) = call(typed, "/v1/chat/completions", &chat_body_with(forecast, ",\"stream\":true"));
        assert_eq!(put_together(&body).2[0].2, "{\"city\": \"12\", \"days\": 3, \"metric\": false, \"tags\": [\"a\", \"é\"]}", "{body}");
        // an ordinary answer, with the tools offered
        let talk = serve_script_with("The weather in Paris is sunny.", qwen35_template());
        let (_, body) = call(talk, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.as_str(), calls.len(), finishes), ("The weather in Paris is sunny.", 0, vec!["stop".to_string()]));
        // text before the call is content, and the thinking is apart from both
        let both = serve_script_with(&format!("<think>\nParis, so the weather tool.\n</think>\n\nLet me look.\n\n{XML_CALL}"), qwen35_template());
        let (_, body) = call(both, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (think, content, calls, finishes, _) = put_together(&body);
        assert_eq!(
            (think.as_str(), content.trim(), calls.len(), finishes),
            ("Paris, so the weather tool.", "Let me look.", 1, vec!["tool_calls".to_string()]),
            "{body}"
        );
        // what is not a call is text, never an error
        for text in [
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "Ok <tool_call>\n<function=get_weather\n</tool_call>",
        ] {
            let bad = serve_script_with(text, qwen35_template());
            let (_, body) = call(bad, "/v1/chat/completions", &chat_body(",\"stream\":true"));
            let (_, content, calls, finishes, _) = put_together(&body);
            assert_eq!((content.as_str(), calls.len(), finishes), (text, 0, vec!["stop".to_string()]), "{text}");
        }
        // two calls: both, or the first where parallel calls are off
        let two = serve_script_with(&format!("{XML_CALL}\n{}", XML_CALL.replace("Paris", "Rome")), qwen35_template());
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(",\"stream\":true"));
        let (_, _, calls, _, _) = put_together(&body);
        assert_eq!(calls.iter().map(|c| c.2.as_str()).collect::<Vec<_>>(), vec!["{\"city\": \"Paris\"}", "{\"city\": \"Rome\"}"]);
        let (_, body) = call(two, "/v1/chat/completions", &chat_body(",\"parallel_tool_calls\":false,\"stream\":true"));
        assert_eq!(put_together(&body).2.len(), 1);
        // several choices, each its own call (top_k 1 so that every draw is the model's one token)
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(",\"n\":2,\"temperature\":1,\"top_k\":1,\"stream\":true"));
        let (mut per, mut finishes) = (vec![0usize; 2], vec![0usize; 2]);
        for e in events(&body) {
            if let Some(c) = e.get("choices").and_then(|c| c.as_array()).and_then(|c| c.first()) {
                let i = f64_of(at(c, &["index"])) as usize;
                per[i] += c
                    .get("delta")
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(|t| t.as_array())
                    .map_or(0, |t| t.iter().filter(|x| x.get("id").is_some()).count());
                finishes[i] += (c.get("finish_reason").and_then(Value::as_str) == Some("tool_calls")) as usize;
            }
        }
        assert_eq!((per, finishes), (vec![1, 1], vec![1, 1]), "{body}");
    }

    /// A forced call in the XML format: the reply begins in the prompt with the call's opening and the model writes the rest, which is read as a call (a named function's finish reason is the reply's own, `stop`; a required
    /// one's is `tool_calls`).
    #[test]
    fn a_call_that_is_asked_for_in_xml() {
        let named = r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#;
        let addr = serve_script_with("<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", qwen35_template());
        let (st, body) = call(addr, "/v1/chat/completions", &chat_body(named));
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (at(&d, &["choices", "0", "finish_reason"]).as_str(), at(&d, &["choices", "0", "message", "content"]).as_str()),
            (Some("stop"), Some("")),
            "{body}"
        );
        assert_eq!(
            (
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str(),
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str()
            ),
            (Some("get_weather"), Some("{\"city\": \"Paris\"}"))
        );
        let (_, body) = call(addr, "/v1/chat/completions", &chat_body(&format!("{named},\"stream\":true")));
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.as_str(), finishes), ("", vec!["stop".to_string()]));
        assert!(calls[0].1 == "get_weather" && calls[0].2 == "{\"city\": \"Paris\"}", "{calls:?}");
        // required: the model names the function
        let any = serve_script_with("get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", qwen35_template());
        let (_, body) = call(any, "/v1/chat/completions", &chat_body(",\"tool_choice\":\"required\""));
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (
                at(&d, &["choices", "0", "finish_reason"]).as_str(),
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "name"]).as_str(),
                at(&d, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]).as_str()
            ),
            (Some("tool_calls"), Some("get_weather"), Some("{\"city\": \"Paris\"}")),
            "{body}"
        );
        let (_, body) = call(any, "/v1/chat/completions", &chat_body(",\"tool_choice\":\"required\",\"stream\":true"));
        let (_, _, calls, finishes, _) = put_together(&body);
        assert_eq!((finishes, calls[0].1.as_str(), calls[0].2.as_str()), (vec!["tool_calls".to_string()], "get_weather", "{\"city\": \"Paris\"}"));
    }

    /// What Open WebUI sends: a chat with its built-in tools (and the usage asked for in the stream), the follow-up after a tool call (the call in the history with its arguments as a string, its result as a tool message), and
    /// the title it asks for in a request of its own: each is served, and the template of a model that has no tools is told so.
    #[test]
    fn open_webui_requests() {
        let tools = r#"[{"type":"function","function":{"name":"search_web","description":"Search the web for information.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"The search query"},"count":{"type":"integer","description":"Results to return","default":5}},"required":["query"]}}},{"type":"function","function":{"name":"get_current_timestamp","description":"Get the current time.","parameters":{"type":"object","properties":{}}}}]"#;
        let addr = serve_script("It is the capital.");
        let chat = format!(
            r#"{{"stream":true,"model":"Qwen/Qwen3-8B","messages":[{{"role":"system","content":"You are a helpful assistant."}},{{"role":"user","content":"What is the capital of France?"}}],"tools":{tools},"stream_options":{{"include_usage":true}},"temperature":0.7,"top_p":0.9,"max_tokens":64}}"#
        );
        let (st, body) = call(addr, "/v1/chat/completions", &chat);
        assert_eq!(st, 200, "{body}");
        let (_, content, calls, finishes, usage) = put_together(&body);
        assert_eq!((content.as_str(), calls.len(), finishes, usage.is_some()), ("It is the capital.", 0, vec!["stop".to_string()], true));
        // the follow-up, with the call and its result in the history
        let follow = format!(
            r#"{{"stream":true,"model":"Qwen/Qwen3-8B","messages":[{{"role":"user","content":"Search for glyd"}},{{"role":"assistant","content":"","tool_calls":[{{"id":"call_ab12","type":"function","function":{{"name":"search_web","arguments":"{{\"query\": \"glyd\"}}"}}}}]}},{{"role":"tool","tool_call_id":"call_ab12","content":"{{\"results\": [\"a\", \"b\"]}}"}}],"tools":{tools},"stream_options":{{"include_usage":true}}}}"#
        );
        let (st, body) = call(addr, "/v1/chat/completions", &follow);
        assert_eq!(st, 200, "{body}");
        assert_eq!(put_together(&body).1, "It is the capital.");
        // its title request: no tools, not streamed, its own limits (it asks for 1,000 tokens, which a model's context of 4,096 has room for; this model's is 1,024, where 1,000 after this prompt
        // is refused, as vLLM refuses it: 900 here)
        let title = r####"{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"### Task:\nGenerate a concise, 3-5 word title with an emoji summarizing the chat history.\n### Output:\nJSON format: { \"title\": \"your concise title here\" }\n### Chat History:\n<chat_history>\nUSER: hi\n</chat_history>"}],"stream":false,"max_tokens":900,"temperature":0.1}"####;
        let (st, body) = call(addr, "/v1/chat/completions", title);
        assert_eq!(st, 200, "{body}");
        assert_eq!(at(&json::parse(&body).unwrap(), &["choices", "0", "message", "content"]).as_str(), Some("It is the capital."));
        // the native function-calling flow: the same chat with the model's call
        let calling = serve_script("<tool_call>\n{\"name\": \"search_web\", \"arguments\": {\"query\": \"glyd\", \"count\": 3}}\n</tool_call>");
        let (_, body) = call(calling, "/v1/chat/completions", &chat);
        let (_, content, calls, finishes, _) = put_together(&body);
        assert_eq!((content.as_str(), calls.len(), finishes), ("", 1, vec!["tool_calls".to_string()]));
        assert_eq!((calls[0].1.as_str(), calls[0].2.as_str()), ("search_web", "{\"query\": \"glyd\", \"count\": 3}"));
    }

    /// The ranges of the sampling fields and what is refused, in vLLM's words, before any work is done: a value that is not a number, out of its range or out of the vocabulary, and each field of vLLM's that this
    /// engine does not do (constrained decoding names the way to vLLM), where another value than the one that means it was not asked for.
    #[test]
    fn values_and_what_is_not_done() {
        let addr = serve_script("x");
        let ask = |extra: &str| call(addr, "/v1/completions", &format!("{{\"prompt\":\"hi\"{extra}}}"));
        for (extra, want) in [
            (",\"temperature\":-1", "temperature must be non-negative, got -1."),
            (",\"temperature\":2.5", "temperature must be in [0, 2], got 2.5."),
            (",\"temperature\":\"hot\"", "`temperature` must be a number."),
            (",\"top_p\":0", "top_p must be in (0, 1], got 0."),
            (",\"top_p\":1.5", "top_p must be in (0, 1], got 1.5."),
            (",\"top_k\":-5", "top_k must be 0 (disable), or at least 1, got -5."),
            (",\"min_p\":2", "min_p must be in [0, 1], got 2."),
            (",\"presence_penalty\":3", "presence_penalty must be in [-2, 2], got 3."),
            (",\"frequency_penalty\":-2.5", "frequency_penalty must be in [-2, 2], got -2.5."),
            (",\"repetition_penalty\":0", "repetition_penalty must be greater than zero, got 0."),
            (",\"max_tokens\":0", "max_tokens must be at least 1, got 0."),
            (",\"min_tokens\":-1", "min_tokens must be greater than or equal to 0, got -1."),
            (",\"fit_max_tokens\":0", "fit_max_tokens must be at least 1, got 0."),
            (",\"fit_max_tokens\":-1", "fit_max_tokens must be at least 1, got -1."),
            (",\"fit_max_tokens\":1.5", "`fit_max_tokens` must be an integer."),
            (",\"fit_max_tokens\":\"all\"", "`fit_max_tokens` must be an integer."),
            (",\"fit_max_tokens\":true", "`fit_max_tokens` must be an integer."),
            (",\"max_tokens\":4,\"min_tokens\":10", "min_tokens must be less than or equal to max_tokens=4, got 10."),
            (",\"stop\":\"\"", "stop cannot contain an empty string."),
            (",\"stop\":[\"a\",\"\"]", "stop cannot contain an empty string."),
            (",\"stop\":5", "`stop` must be a string or a list of strings."),
            (",\"stop_token_ids\":[999999]", "token_id(s) [999999] in stop_token_ids contain out-of-vocab token ids. Vocabulary size: 2048"),
            (",\"allowed_token_ids\":[]", "allowed_token_ids is not None and empty!"),
            (",\"allowed_token_ids\":[3000]", "in allowed_token_ids contain out-of-vocab"),
            (",\"seed\":1.5", "`seed` must be an integer."),
            (",\"guided_whitespace_pattern\":\"x\"", "guided_whitespace_pattern (constrained decoding) is not supported"),
            (",\"guided_choice\":[]", "guided_choice must be a list of strings"),
            (",\"response_format\":{\"type\":\"xml\"}", "response_format of type xml is not supported"),
            (",\"bad_words\":\"x\"", "`bad_words` must be a list of strings."),
            (",\"prompt_logprobs\":21", "Requested prompt logprobs of 21, which is greater than max allowed: 20"),
            (",\"prompt_logprobs\":-2", "`prompt_logprobs` must be a positive value or -1."),
            (",\"prompt_logprobs\":1,\"stream\":true", "prompt_logprobs with stream is not supported"),
            (",\"suffix\":\"x\"", "no fill-in-the-middle tokens"),
            (",\"best_of\":3", "best_of more than n is not supported"),
            (",\"use_beam_search\":true", "use_beam_search is not supported"),
            (",\"priority\":2", "Got priority 2 but priority scheduling is not enabled"),
            (",\"priority\":1.5", "priority must be an integer"),
            (",\"cache_salt\":7", "cache_salt must be a string that is not empty"),
            (",\"cache_salt\":\"\"", "cache_salt must be a string that is not empty"),
            (",\"logprobs\":1,\"echo\":true,\"stream\":true", "logprobs with echo with stream is not supported"),
        ] {
            let (st, body) = ask(extra);
            assert!(st == 400 && body.contains(want), "{extra}: {st} {body}");
        }
        // what is not asked for is not refused: null, and the value that means it
        for ok in [
            ",\"response_format\":{\"type\":\"text\"}",
            ",\"response_format\":null",
            ",\"use_beam_search\":false",
            ",\"priority\":0",
            ",\"bad_words\":[]",
            ",\"suffix\":null",
            ",\"best_of\":1",
            ",\"user\":\"u\"",
            ",\"temperature\":0.001",
            ",\"top_k\":-1",
            ",\"stop\":null",
            ",\"stop\":[\"zz\"]",
            ",\"n\":1",
        ] {
            let (st, body) = ask(ok);
            assert_eq!(st, 200, "{ok}: {body}");
        }
        for (extra, want) in [
            (",\"echo\":true", "echo of a chat reply is not supported"),
            (
                ",\"continue_final_message\":true,\"add_generation_prompt\":true",
                "Cannot set both `continue_final_message` and `add_generation_prompt` to True.",
            ),
            (",\"functions\":[{\"name\":\"f\"}]", "functions is not supported"),
            (",\"tool_choice\":\"auto\"", "`tools` must be set"),
            (",\"reasoning_effort\":\"extreme\"", "reasoning_effort"),
            (",\"documents\":[1]", "`documents`"),
        ] {
            let (st, body) =
                call(addr, "/v1/chat/completions", &format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":4{extra}}}"));
            assert!(st == 400 && body.contains(want), "{extra}: {st} {body}");
        }
        // a temperature above 0 and below 0.01 is 0.01 (it is not greedy: n of several is allowed)
        assert_eq!(request_of(&json::parse(r#"{"temperature":0.001}"#).unwrap(), 4096, &Params::default()).params.temperature, 0.01);
        assert_eq!(request_of(&json::parse(r#"{"temperature":0}"#).unwrap(), 4096, &Params::default()).params.temperature, 0.0);
    }

    /// #576: the prompt's log-probabilities through the API as vLLM's clients read them: a plain completion's in each choice, a chat's in the reply, null for the
    /// prompt's first token and then an object for each other (the token and the likeliest, each with its logprob, rank and decoded token); a completion's echo
    /// with logprobs lists the prompt's tokens first; the tokens shown as their ids where asked. (The made-up engine judges where its reply begins by its prompt
    /// pass, which a prompt read a token a step makes the first token alone: the reply's text is not what these tests read.)
    #[test]
    fn the_prompts_log_probabilities_through_the_api() {
        let addr = serve_script("Hello world");
        let ask = |path: &str, body: &str| {
            let (st, b) = call(addr, path, body);
            assert_eq!(st, 200, "{body}: {b}");
            json::parse(&b).unwrap()
        };
        let d = ask("/v1/completions", r#"{"prompt":"hi there you","max_tokens":2,"temperature":0,"prompt_logprobs":2}"#);
        let n = at(&d, &["usage", "prompt_tokens"]).as_u64().unwrap() as usize;
        let pl = at(&d, &["choices", "0", "prompt_logprobs"]).as_array().unwrap().to_vec();
        assert!(n > 2 && pl.len() == n && pl[0] == Value::Null, "{}", json::to_compact(&d));
        for place in &pl[1..] {
            let entries = place.as_object().unwrap();
            assert!((1..=3).contains(&entries.len()), "{}", json::to_compact(place));
            for (id, e) in entries.iter() {
                assert!(id.parse::<u32>().is_ok() && e.get("logprob").is_some_and(|x| f64_of(x) <= 0.0), "{}", json::to_compact(e));
                assert!(e.get("rank").and_then(Value::as_u64).is_some_and(|r| r >= 1) && e.get("decoded_token").and_then(Value::as_str).is_some());
            }
        }
        // a second run of the same text scores it the same
        let again = ask("/v1/completions", r#"{"prompt":"hi there you","max_tokens":2,"temperature":0,"prompt_logprobs":2}"#);
        assert_eq!(json::to_compact(at(&again, &["choices", "0", "prompt_logprobs"])), json::to_compact(&Value::Array(pl.clone())));
        // echo with logprobs: the prompt's tokens first, its first with none; the ids shown, every token's
        let e =
            ask("/v1/completions", r#"{"prompt":"hi there you","max_tokens":2,"temperature":0,"echo":true,"logprobs":1,"return_tokens_as_token_ids":true}"#);
        let lp = at(&e, &["choices", "0", "logprobs"]);
        let tokens = at(lp, &["tokens"]).as_array().unwrap();
        assert!(tokens.len() >= n && tokens.iter().all(|t| t.as_str().is_some_and(|t| t.starts_with("token_id:"))), "{}", json::to_compact(lp));
        assert_eq!((at(lp, &["token_logprobs", "0"]), at(lp, &["top_logprobs", "0"])), (&Value::Null, &Value::Null));
        assert_eq!(at(lp, &["token_logprobs"]).as_array().unwrap().len(), tokens.len());
        assert!(e.get("choices").is_some() && at(&e, &["choices", "0"]).get("prompt_logprobs").is_none(), "an echo's are in its logprobs");
        // a chat's: in the reply, beside its choices
        let c = ask("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0,"prompt_logprobs":0}"#);
        let n = at(&c, &["usage", "prompt_tokens"]).as_u64().unwrap() as usize;
        assert_eq!(at(&c, &["prompt_logprobs"]).as_array().map(<[Value]>::len), Some(n));
        assert!(at(&c, &["prompt_logprobs", "1"]).as_object().is_some_and(|o| o.len() == 1), "0 likeliest: the token's own alone");
    }

    /// The request an evaluation harness scores a text's likelihood with (lm-evaluation-harness's `local-completions`): several texts as token ids, `echo` with
    /// `logprobs: 1` and one token of reply. The harness reads a text's figures by position and drops the last entry as the reply's, so each choice lists exactly
    /// the text's tokens and one more, also where that one ends the reply; its place's likeliest is among `top_logprobs`, never below the token's own; and a text
    /// has the same figures alone and beside others.
    #[test]
    fn a_harness_scores_texts_given_as_token_ids() {
        let texts: Vec<Vec<u32>> = vec![(1..=40).collect(), vec![7, 9], (100..=171).collect(), vec![5, 5, 5, 6]];
        for ends in [false, true] {
            let mut f = Fake::new(64, 32);
            if ends {
                f.eos = texts.iter().map(|t| crate::sched::tests::next_of(t) as i64).collect();
            }
            let addr = serve_fake_with(f, None, 2, false, None, &[]);
            let ask = |prompt: String| {
                let (st, b) = call(
                    addr,
                    "/v1/completions",
                    &format!(r#"{{"model":"m","prompt":{prompt},"temperature":0,"max_tokens":1,"logprobs":1,"seed":1234,"echo":true}}"#),
                );
                assert_eq!(st, 200, "{b}");
                at(&json::parse(&b).unwrap(), &["choices"]).as_array().unwrap().to_vec()
            };
            let together = ask(format!("{texts:?}"));
            assert_eq!(together.len(), texts.len());
            for (i, (c, text)) in together.iter().zip(&texts).enumerate() {
                assert_eq!(at(c, &["index"]).as_u64(), Some(i as u64));
                let list = |k: &str| at(c, &["logprobs", k]).as_array().unwrap().to_vec();
                let (own, top) = (list("token_logprobs"), list("top_logprobs"));
                assert_eq!((own.len(), top.len(), list("tokens").len()), (text.len() + 1, text.len() + 1, text.len() + 1), "ends {ends}, text {i}");
                assert_eq!((&own[0], &top[0]), (&Value::Null, &Value::Null));
                for (x, t) in own.iter().zip(&top).skip(1) {
                    let best = t.as_object().unwrap().iter().map(|(_, v)| f64_of(v)).fold(f64::NEG_INFINITY, f64::max);
                    assert!(f64_of(x) <= best && best <= 0.0, "ends {ends}, text {i}: {x:?} against {best}");
                }
                let alone = ask(format!("{text:?}"));
                assert_eq!(json::to_compact(at(&alone[0], &["logprobs"])), json::to_compact(at(c, &["logprobs"])), "ends {ends}, text {i}");
            }
        }
    }

    /// The fields that shape a reply, honoured as vLLM's are: the stop string kept in the text, the special tokens left out of it unless asked for, the stop tokens, the tokens allowed, a plain completion that echoes its
    /// prompt, its prompts given in each way vLLM takes them (each a choice of its own, with its index), its default length, the id of the request, and a template that is not given the generation prompt.
    #[test]
    fn fields_that_shape_a_reply() {
        // (a special token that is not the template's end of a turn, where the reply would end: `a_chat_ends_at_its_templates_end_of_turn`)
        let addr = serve_script_marked("Hello world END and more<|file_sep|> tail", &qwen3_template(), "<|file_sep|>");
        let text = |extra: &str| -> String {
            let (st, body) = call(addr, "/v1/completions", &format!("{{\"prompt\":\"hi\",\"max_tokens\":100,\"temperature\":0{extra}}}"));
            assert_eq!(st, 200, "{body}");
            at(&json::parse(&body).unwrap(), &["choices", "0", "text"]).as_str().unwrap().to_string()
        };
        assert_eq!(text(""), "Hello world END and more tail", "the special token is left out of the text");
        assert_eq!(text(",\"skip_special_tokens\":false"), "Hello world END and more<|file_sep|> tail");
        assert_eq!(text(",\"stop\":[\"END\"]"), "Hello world ");
        assert_eq!(text(",\"stop\":[\"END\"],\"include_stop_str_in_output\":true"), "Hello world END");
        assert_eq!(text(",\"echo\":true,\"stop\":[\"END\"]"), "hiHello world ");
        // streamed with the prompt echoed: its text first
        let (_, body) =
            call(addr, "/v1/completions", "{\"prompt\":\"hi\",\"max_tokens\":100,\"temperature\":0,\"echo\":true,\"stream\":true,\"stop\":[\"END\"]}");
        let built: String = events(&body)
            .iter()
            .filter_map(|e| {
                e.get("choices").and_then(|c| c.as_array()).and_then(|c| c.first()).and_then(|c| c.get("text")).and_then(Value::as_str).map(str::to_string)
            })
            .collect();
        assert_eq!(built, "hiHello world ");
        // the length a plain completion has where it gives none (16 tokens: the script is longer), and the id it asked for
        let long = serve_script(&"ab".repeat(40));
        let (_, body) = call(long, "/v1/completions", "{\"prompt\":\"hi\",\"temperature\":0,\"request_id\":\"mine-7\"}");
        let d = json::parse(&body).unwrap();
        assert_eq!(
            (f64_of(at(&d, &["usage", "completion_tokens"])), at(&d, &["id"]).as_str(), at(&d, &["choices", "0", "finish_reason"]).as_str()),
            (16.0, Some("cmpl-mine-7"), Some("length")),
            "{body}"
        );
        let (_, body) = call(long, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0}");
        assert!(f64_of(at(&json::parse(&body).unwrap(), &["usage", "completion_tokens"])) > 16.0, "a chat has the context for its length");
        // the prompts of a plain completion: a string, a list of strings, token ids, a list of them: each its own choice, the prompt tokens added up
        let tokens = |prompt: &str| -> (Vec<String>, f64) {
            let (st, body) = call(addr, "/v1/completions", &format!("{{\"prompt\":{prompt},\"max_tokens\":3,\"temperature\":0}}"));
            assert_eq!(st, 200, "{prompt}: {body}");
            let d = json::parse(&body).unwrap();
            (
                at(&d, &["choices"])
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| format!("{}:{}", f64_of(at(c, &["index"])), at(c, &["text"]).as_str().unwrap().chars().take(5).collect::<String>()))
                    .collect(),
                f64_of(at(&d, &["usage", "prompt_tokens"])),
            )
        };
        let (one, p1) = tokens(r#""one two three""#);
        assert_eq!((one.len(), p1), (1, 3.0));
        let (two, p2) = tokens(r#"["a b", "c d e", "f"]"#);
        assert_eq!((two.iter().map(|c| &c[..2]).collect::<Vec<_>>(), p2), (vec!["0:", "1:", "2:"], 6.0));
        let (ids, p3) = tokens("[5, 6, 7, 8]");
        assert_eq!((ids.len(), p3), (1, 4.0));
        let (batch, p4) = tokens("[[1, 2], [3, 4, 5]]");
        assert_eq!((batch.len(), p4), (2, 5.0));
        // two prompts of two choices: four, in order
        let (_, body) = call(addr, "/v1/completions", r#"{"prompt":["a b","c d"],"n":2,"max_tokens":2,"temperature":1.0,"top_k":5,"seed":3}"#);
        let idx: Vec<f64> = at(&json::parse(&body).unwrap(), &["choices"]).as_array().unwrap().iter().map(|c| f64_of(at(c, &["index"]))).collect();
        assert_eq!(idx, vec![0.0, 1.0, 2.0, 3.0]);
        for (prompt, want) in [
            ("\"\"", "Either prompt or prompt_embeds must be provided and non-empty."),
            ("[]", "Either prompt or prompt_embeds must be provided and non-empty."),
            ("[1, \"a\"]", "`prompt` must be a string"),
            ("[[1], \"a\"]", "`prompt` must be a string"),
            ("[99999]", "not a token of the vocabulary"),
            ("5", "`prompt` must be a string"),
        ] {
            let (st, body) = call(addr, "/v1/completions", &format!("{{\"prompt\":{prompt}}}"));
            assert!(st == 400 && body.contains(want), "{prompt}: {st} {body}");
        }
        let (st, body) = call(addr, "/v1/completions", "{\"max_tokens\":3}");
        assert!(st == 400 && body.contains("Either prompt or prompt_embeds"), "{body}");
        // too many sequences for one request
        let (st, body) = call(addr, "/v1/completions", &format!("{{\"prompt\":[{}],\"n\":2,\"max_tokens\":2,\"temperature\":1}}", vec!["\"a\""; 40].join(",")));
        assert!(st == 400 && body.contains("takes up to 64"), "{body}");
        // the tokens allowed are the only ones: a model that would say others
        let free = serve_fake(Fake::new(64, 32), None, 4);
        let (_, body) = call(free, "/v1/completions", r#"{"prompt":"hi","max_tokens":12,"temperature":0,"allowed_token_ids":[5,6]}"#);
        let said = at(&json::parse(&body).unwrap(), &["choices", "0", "text"]).as_str().unwrap().to_string();
        assert!(said.split_whitespace().count() == 12 && said.split_whitespace().all(|w| w == "w5" || w == "w6"), "{said:?}");
        // a stop token ends the reply before it, counted
        let (_, body) = call(free, "/v1/completions", r#"{"prompt":"hi","max_tokens":12,"temperature":0}"#);
        let plain = at(&json::parse(&body).unwrap(), &["choices", "0", "text"]).as_str().unwrap().to_string();
        let words: Vec<&str> = plain.split_whitespace().collect();
        let stop: u32 = words[3].trim_start_matches('w').parse().unwrap();
        let (_, body) = call(free, "/v1/completions", &format!(r#"{{"prompt":"hi","max_tokens":12,"temperature":0,"stop_token_ids":[{stop}]}}"#));
        let d = json::parse(&body).unwrap();
        let cut = at(&d, &["choices", "0", "text"]).as_str().unwrap().to_string();
        let first = words.iter().position(|w| *w == format!("w{stop}")).unwrap();
        assert_eq!(
            (cut.split_whitespace().count(), at(&d, &["choices", "0", "finish_reason"]).as_str(), f64_of(at(&d, &["usage", "completion_tokens"]))),
            (first, Some("stop"), (first + 1) as f64),
            "{cut:?} {body}"
        );
        // a chat that is not given the generation prompt, and effort none that closes the thinking
        let shared = Shared {
            tok: crate::tok::tests::toy(&["x"]),
            chat: Some(Chat::from_template(&qwen3_template()).unwrap()),
            name: "m".into(),
            defaults: Params::default(),
            window: 4096,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::process().clone(),
        };
        let prompt_text = |body: &str| {
            let v = json::parse(body).unwrap();
            chat_text_of(&shared, &v, &api_of(&v, true, 2048).unwrap(), &request_of(&v, 4096, &Params::default())).unwrap().0
        };
        let msgs = r#""messages":[{"role":"user","content":"hi"}]"#;
        assert!(prompt_text(&format!("{{{msgs}}}")).ends_with("<|im_start|>assistant\n"));
        assert!(prompt_text(&format!("{{{msgs},\"add_generation_prompt\":false}}")).ends_with("hi<|im_end|>\n"));
        assert!(prompt_text(&format!("{{{msgs},\"reasoning_effort\":\"none\"}}")).ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(prompt_text(&format!("{{{msgs},\"reasoning_effort\":\"high\"}}")).ends_with("<|im_start|>assistant\n"));
        assert!(
            prompt_text(&format!("{{{msgs},\"reasoning_effort\":\"none\",\"chat_template_kwargs\":{{\"enable_thinking\":true}}}}"))
                .ends_with("<|im_start|>assistant\n"),
            "a variable the request names wins over the effort"
        );
    }

    /// /v1/glyd/info, behind the key: what `serve` set (the model, its levels), the build, the limits, the fields read, of no effect and refused (the engine's own refusals among them), whether the engine has
    /// failed, the requests, and the memory: the model's parts as it holds them, the rest of the engine's buffers as its working memory, the peak since the load began; the GPU's own numbers null where no GPU is named.
    #[test]
    fn the_server_says_what_it_is_and_what_it_holds() {
        let held = crate::dev::Held { weights: 5 << 30, kv: 1 << 28, state: 1 << 20, kv_type: "bf16", state_type: "fp32" };
        let about = vec![
            ("model", tools::obj(vec![("id", Value::from("Qwen/Qwen3.5-9B:linnet"))])),
            ("level", tools::obj(vec![("requested", Value::from("linnet")), ("effective", Value::from("linnet"))])),
        ];
        assert!(crate::runtime::context::Context::process()
            .info
            .set(Info { about, gpu: None, held: Some(held), concurrency: 1, window: 4096, refused: ONE_AT_A_TIME, started: 1.5 })
            .is_ok());
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = listen("127.0.0.1:0", "Qwen/Qwen3.5-9B:linnet", 4096, Some("k".into()), false, tx).unwrap();
        assert_eq!(ask(addr, "GET", "/v1/glyd/info", &[("Host", "x")]).0, 401);
        let info = || json::parse(&ask(addr, "GET", "/v1/glyd/info", &[("Host", "x"), ("Authorization", "Bearer k")]).2).unwrap();
        // (the other servers' names for it answer the same, behind the same key)
        for p in INFO_PATHS {
            assert_eq!(ask(addr, "GET", p, &[("Host", "x")]).0, 401, "{p}");
            let (st, _, b) = ask(addr, "GET", p, &[("Host", "x"), ("Authorization", "Bearer k")]);
            assert!(st == 200 && at(&json::parse(&b).unwrap(), &["object"]).as_str() == Some("glyd.info"), "{p}: {st} {b}");
            assert_eq!(ask(addr, "POST", p, &[("Host", "x"), ("Authorization", "Bearer k"), ("Content-Length", "0")]).0, 405, "{p}");
        }
        let d = info();
        assert_eq!(
            (at(&d, &["object"]).as_str(), at(&d, &["api"]).as_str(), at(&d, &["model", "id"]).as_str(), at(&d, &["level", "effective"]).as_str()),
            (Some("glyd.info"), Some(API), Some("Qwen/Qwen3.5-9B:linnet"), Some("linnet"))
        );
        assert_eq!(at(&d, &["build", "version"]).as_str(), Some(env!("CARGO_PKG_VERSION")));
        // (the process's instance id: a version 4 UUID, the same in every answer of the process)
        let iid = at(&d, &["instance_id"]).as_str().unwrap().to_string();
        assert!(iid.len() == 36 && iid.as_bytes()[14] == b'4' && "89ab".contains(&iid[19..20]) && iid.split('-').count() == 5, "{iid}");
        assert_eq!(at(&info(), &["instance_id"]).as_str(), Some(iid.as_str()));
        assert_eq!((f64_of(at(&d, &["limits", "context_tokens"])), f64_of(at(&d, &["limits", "concurrency"]))), (4096.0, 1.0));
        // (the operator's bounds of the requests: the defaults, none but the requests in flight)
        assert_eq!((f64_of(at(&d, &["limits", "max_in_flight"])), at(&d, &["limits", "max_queued_requests"])), (8192.0, &Value::Null));
        let list = |k: &str| at(&d, &["fields", k]).as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>();
        // (served in arrival order: a request's `priority` other than 0 is refused)
        assert_eq!(at(&d, &["limits", "scheduling_policy"]).as_str(), Some("fcfs"));
        // (#578 to #580: none of the further bounds by default, the order by arrival)
        assert_eq!((at(&d, &["limits", "admission_order"]).as_str(), f64_of(at(&d, &["limits", "admission_aging_seconds"]))), (Some("fcfs"), 10.0));
        for k in ["first_token_target_seconds", "kv_free_floor", "wait_cap_seconds", "priority_preemption_threshold", "key_rules"] {
            assert_eq!(at(&d, &["limits", k]), &Value::Null, "{k}");
        }
        for f in ["logprobs", "min_tokens", "guided_whitespace_pattern", "use_beam_search", "priority"] {
            assert!(list("refused").contains(&f.to_string()), "{f}");
        }
        assert!(!list("read").contains(&"priority".to_string()));
        assert!(
            !list("read").contains(&"logprobs".to_string())
                && list("read").contains(&"max_tokens".to_string())
                && list("no_effect").contains(&"user".to_string())
        );
        assert!(matches!(at(&d, &["state"]).as_str(), Some("ready" | "failed")));
        let m = at(&d, &["memory"]);
        assert_eq!(
            (f64_of(at(m, &["weights_bytes"])), f64_of(at(m, &["kv_bytes"])), f64_of(at(m, &["state_bytes"]))),
            ((5u64 << 30) as f64, (1u64 << 28) as f64, (1u64 << 20) as f64)
        );
        let parts = ((5u64 << 30) + (1 << 28) + (1 << 20)) as f64;
        assert_eq!(
            f64_of(at(m, &["scratch_bytes"])),
            (f64_of(at(m, &["engine_bytes"])) - parts).max(0.0),
            "the working memory is what the engine's buffers hold besides the model's parts"
        );
        assert!(f64_of(at(m, &["peak_bytes"])) >= f64_of(at(m, &["engine_bytes"])) && f64_of(at(m, &["peak_since"])) == 1.5);
        assert_eq!((at(m, &["gpu"]), at(m, &["device_total_bytes"]), at(m, &["device_free_bytes"])), (&Value::Null, &Value::Null, &Value::Null));
        assert!(matches!(at(m, &["devices"]), Value::Array(_)), "the engine's buffers by GPU: a list, empty where no GPU is open");
        // after a failure of the engine it says so (nothing is sure of the GPU after one), with when and what
        crate::runtime::context::Context::process().fail("cuLaunchKernel: an illegal memory access was encountered (700)");
        let d = info();
        assert!(at(&d, &["state"]).as_str() == Some("failed") && at(&d, &["error", "message"]).as_str().is_some(), "{d:?}");
    }

    /// A streamed request written, and its answer read up to its first event: the reader, kept open, and the reply's id.
    fn first_event(addr: std::net::SocketAddr, body: &str) -> (BufReader<TcpStream>, String) {
        first_event_as(addr, body, None)
    }

    /// `first_event` of a request with the `Authorization` header `auth` where it has one.
    fn first_event_as(addr: std::net::SocketAddr, body: &str, auth: Option<&str>) -> (BufReader<TcpStream>, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        let key = auth.map_or(String::new(), |a| format!("Authorization: {a}\r\n"));
        c.write_all(
            format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{key}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                .as_bytes(),
        )
        .unwrap();
        let mut r = BufReader::new(c);
        let mut line = String::new();
        while r.read_line(&mut line).unwrap() > 0 {
            if let Some(d) = line.trim().strip_prefix("data: ") {
                return (r, at(&json::parse(d).unwrap(), &["id"]).as_str().unwrap().to_string());
            }
            line.clear();
        }
        panic!("the stream ended before its first event");
    }

    /// A request's status and its cancel by id answer the key it was made with alone: to another key, and to a request with none, its id is not there
    /// (404, what an id no request has is answered), SGLang's `/abort_request` by its id ends nothing, and its stream runs on; its id is 128 random bits
    /// (a caller learns nothing of another's from its own); an id a request names itself is its key's own, so two keys may name the same one at once.
    #[test]
    fn a_request_by_its_id_answers_its_own_key_alone() {
        let mut f = Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(20);
        let addr = serve_fake(f, None, 4);
        let (a, b) = ("Bearer tenant-a-key", "Bearer tenant-b-key");
        let as_key = |method: &str, path: &str, key: Option<&str>| {
            let mut h = vec![("Host", "x"), ("Content-Length", "0")];
            if let Some(k) = key {
                h.push(("Authorization", k));
            }
            ask(addr, method, path, &h)
        };
        let abort = |rid: &str, key: &str| {
            let body = format!("{{\"rid\":\"{rid}\"}}");
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(
                format!("POST /abort_request HTTP/1.1\r\nHost: x\r\nAuthorization: {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                    .as_bytes(),
            )
            .unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out.split_once("\r\n\r\n").unwrap().1.to_string()
        };
        let body = r#"{"messages":[{"role":"user","content":"tell me a story"}],"max_tokens":400,"temperature":0,"stream":true}"#;
        let (mut ra, id) = first_event_as(addr, body, Some(a));
        let (rb, other) = first_event_as(addr, body, Some(b));
        for i in [&id, &other] {
            let hex = i.strip_prefix("chatcmpl-").unwrap_or("");
            assert!(hex.len() == 32 && hex.bytes().all(|c| c.is_ascii_hexdigit()), "{i}");
        }
        assert_ne!(id, other);
        drop(rb);
        // another key, and no key: not there
        for key in [Some(b), None] {
            assert_eq!(as_key("GET", &format!("/v1/glyd/requests/{id}"), key).0, 404, "{key:?}");
            let (st, _, msg) = as_key("POST", &format!("/v1/glyd/requests/{id}/cancel"), key);
            assert!(st == 404 && msg.contains("no request has this id"), "{key:?}: {st} {msg}");
        }
        assert_eq!(abort(&id, b), "{\"aborted\":0}");
        // its own key: running, then cancelled by it
        let (st, _, s) = as_key("GET", &format!("/v1/glyd/requests/{id}"), Some(a));
        assert!(st == 200 && s.contains("\"state\":\"running\""), "{st} {s}");
        let mut line = String::new();
        assert!(ra.read_line(&mut line).unwrap() > 0, "A's stream runs on");
        assert_eq!(abort(&id, a), "{\"aborted\":1}");
        let mut rest = String::new();
        ra.read_to_string(&mut rest).unwrap();
        assert!(rest.contains("data: [DONE]"), "{rest}");
        // an id each request names itself, the same for both keys, at once
        let named = body.replace("\"stream\":true", "\"stream\":true,\"request_id\":\"job-1\"");
        let (r1, i1) = first_event_as(addr, &named, Some(a));
        let (r2, i2) = first_event_as(addr, &named, Some(b));
        assert_eq!((i1.as_str(), i2.as_str()), ("chatcmpl-job-1", "chatcmpl-job-1"));
        for key in [a, b] {
            let (st, _, s) = as_key("POST", "/v1/glyd/requests/chatcmpl-job-1/cancel", Some(key));
            assert!(st == 200 && s.contains("\"cancel\":\"asked\""), "{key}: {st} {s}");
        }
        drop((r1, r2));
    }

    /// A request by the id its reply carries: running while it runs; a cancel (POST /v1/glyd/requests/ID/cancel) makes it cancelling, then ended, cancelled, once the engine has let go of its sequences, its stream
    /// ended with the finish reason `cancelled` and [DONE]; a client that goes away ends it the same way (`client gone`); a running request's id is not taken by another; a request that runs to its end is
    /// ended, finished, before its answer is sent; an id no request has is not found.
    #[test]
    fn a_request_by_its_id_its_cancel_and_its_end() {
        let mut f = Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(20);
        let addr = serve_fake(f, None, 4);
        let status = |id: &str| -> Value {
            let (st, _, body) = ask(addr, "GET", &format!("/v1/glyd/requests/{id}"), &[("Host", "x")]);
            assert_eq!(st, 200, "{body}");
            json::parse(&body).unwrap()
        };
        let ended = |id: &str| -> Value {
            for _ in 0..500 {
                let s = status(id);
                if at(&s, &["state"]).as_str() == Some("ended") {
                    return s;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("{id} did not end");
        };
        let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":400,"temperature":0,"stream":true,"request_id":"job-1"}"#;
        let (mut r, id) = first_event(addr, body);
        assert_eq!(id, "chatcmpl-job-1");
        let s = status(&id);
        assert_eq!((at(&s, &["state"]).as_str(), at(&s, &["cancel"]), at(&s, &["ended"])), (Some("running"), &Value::Null, &Value::Null), "{s:?}");
        let (st, b) = call(addr, "/v1/chat/completions", &body.replace(",\"stream\":true", ""));
        assert!(st == 400 && b.contains("chatcmpl-job-1 is running"), "{st} {b}");
        let (st, _, b) = ask(addr, "POST", &format!("/v1/glyd/requests/{id}/cancel"), &[("Host", "x"), ("Content-Length", "0")]);
        assert!(st == 200 && matches!(at(&json::parse(&b).unwrap(), &["state"]).as_str(), Some("cancelling" | "ended")), "{st} {b}");
        let s = ended(&id);
        assert_eq!((at(&s, &["cancel"]).as_str(), at(&s, &["how"]).as_str()), (Some("asked"), Some("cancelled")), "{s:?}");
        let mut rest = String::new();
        r.read_to_string(&mut rest).unwrap();
        assert!(rest.contains("\"finish_reason\":\"cancelled\"") && rest.contains("data: [DONE]"), "{rest}");
        // ended, its id may be given again; a client that goes away ends its request as a cancel does
        let (r, id) = first_event(addr, body);
        drop(r);
        let s = ended(&id);
        assert_eq!((at(&s, &["cancel"]).as_str(), at(&s, &["how"]).as_str()), (Some("client gone"), Some("cancelled")), "{s:?}");
        let (st, b) = call(addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0}"#);
        assert_eq!(st, 200, "{b}");
        let s = status(at(&json::parse(&b).unwrap(), &["id"]).as_str().unwrap());
        assert_eq!((at(&s, &["state"]).as_str(), at(&s, &["how"]).as_str()), (Some("ended"), Some("finished")), "{s:?}");
        assert_eq!(ask(addr, "GET", "/v1/glyd/requests/nothing", &[("Host", "x")]).0, 404);
        assert_eq!(ask(addr, "POST", "/v1/glyd/requests/nothing/cancel", &[("Host", "x"), ("Content-Length", "0")]).0, 404);
        assert_eq!(ask(addr, "GET", "/v1/glyd/requests/nothing/cancel", &[("Host", "x")]).0, 405);
    }

    /// The Anthropic, Responses and Ollama requests by their id, as a completion's is: the message's and the response's own id (an Ollama request's, `ollama-` and its
    /// `request_id`) ended, finished, once answered; a cancel of every request that runs (`POST /v1/glyd/requests/cancel`) ends them, cancelled, and their replies
    /// end as a cancel ends them.
    #[test]
    fn the_other_apis_requests_by_their_id_and_a_cancel_of_all() {
        let mut f = Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(20);
        // (the Responses API's store on: its response is kept, and its cancel is the store's)
        let rt = crate::runtime::context::Context::new();
        rt.responses.set_bounds(stored::Bounds { count: 1024, ..Default::default() });
        let addr = serve_fake_in(f, None, 4, false, None, &[], rt);
        let state = |id: &str| -> Option<Value> {
            let (st, _, body) = ask(addr, "GET", &format!("/v1/glyd/requests/{id}"), &[("Host", "x")]);
            (st == 200).then(|| json::parse(&body).unwrap())
        };
        let how = |id: &str| -> Option<String> {
            for _ in 0..500 {
                if let Some(s) = state(id).filter(|s| at(s, &["state"]).as_str() == Some("ended")) {
                    return at(&s, &["how"]).as_str().map(str::to_string);
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            None
        };
        let m = json::parse(&call(addr, "/v1/messages", r#"{"max_tokens":3,"messages":[{"role":"user","content":"hi"}]}"#).1).unwrap();
        let r = json::parse(&call(addr, "/v1/responses", r#"{"input":"hi","max_output_tokens":3}"#).1).unwrap();
        let (st, _) = call(
            addr,
            "/api/chat",
            r#"{"model":"fake","stream":false,"request_id":"o-1","messages":[{"role":"user","content":"hi"}],"options":{"num_predict":3}}"#,
        );
        assert_eq!(st, 200);
        for id in [at(&m, &["id"]).as_str().unwrap(), at(&r, &["id"]).as_str().unwrap(), "ollama-o-1"] {
            assert_eq!(how(id).as_deref(), Some("finished"), "{id}");
        }
        // (the response is stored, and vLLM's cancel of a stored one that did not run in the background says it cannot be: a running one is cancelled here)
        let (st, _, b) = ask(addr, "POST", &format!("/v1/responses/{}/cancel", at(&r, &["id"]).as_str().unwrap()), &[("Host", "x"), ("Content-Length", "0")]);
        assert!(st == 400 && b.contains("Cannot cancel a synchronous response."), "{st} {b}");
        // two that run, cancelled together
        let long = [
            ("/api/chat", r#"{"model":"fake","request_id":"o-2","messages":[{"role":"user","content":"hi"}],"options":{"num_predict":400}}"#),
            ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":400,"stream":true,"request_id":"job-9"}"#),
        ];
        let runs: Vec<_> = long.iter().map(|&(path, body)| std::thread::spawn(move || call(addr, path, body))).collect();
        for id in ["ollama-o-2", "chatcmpl-job-9"] {
            let running = (0..500).any(|_| {
                std::thread::sleep(std::time::Duration::from_millis(10));
                state(id).is_some_and(|s| at(&s, &["state"]).as_str() == Some("running"))
            });
            assert!(running, "{id}");
        }
        // (every request: held as /abort_request with no `rid` is, the account's secret for this port in X-Glyd-Auth)
        let mac = |path: &str, b: &str| crate::service::control_auth(crate::service::tests::SECRET, addr.port(), "POST", path, b, crate::service::now_secs());
        let (st, _, b) = ask(addr, "POST", "/v1/glyd/requests/cancel", &[("Host", "x"), ("Content-Length", "0")]);
        assert!(st == 403 && b.contains("secret"), "{st} {b}");
        assert_eq!(state("ollama-o-2").map(|s| at(&s, &["state"]).as_str().map(str::to_string)), Some(Some("running".to_string())));
        let auth = mac("/v1/glyd/requests/cancel", "");
        let (st, _, b) = ask(addr, "POST", "/v1/glyd/requests/cancel", &[("Host", "x"), ("Content-Length", "0"), ("X-Glyd-Auth", &auth)]);
        assert!(st == 200 && b.contains("ollama-o-2") && b.contains("chatcmpl-job-9"), "{st} {b}");
        for id in ["ollama-o-2", "chatcmpl-job-9"] {
            assert_eq!(how(id).as_deref(), Some("cancelled"), "{id}");
        }
        for run in runs {
            let (st, body) = run.join().unwrap();
            assert!(st == 200 && (body.contains("[DONE]") || body.contains("\"done\":true")), "{body}");
        }
        // SGLang's /abort_request ends them too: an Ollama request by its own `request_id`, and every request (a Messages stream) with no `rid`
        let abort = |body: &str, auth: Option<&str>| {
            let len = body.len().to_string();
            let mut h = vec![("Host", "x"), ("Content-Length", len.as_str())];
            if let Some(a) = auth {
                h.push(("X-Glyd-Auth", a));
            }
            let mut c = TcpStream::connect(addr).unwrap();
            let head: String = h.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
            c.write_all(format!("POST /abort_request HTTP/1.1\r\n{head}Connection: close\r\n\r\n{body}").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out.split_once("\r\n\r\n").unwrap().1.to_string()
        };
        let run = std::thread::spawn(move || {
            call(addr, "/api/chat", r#"{"model":"fake","request_id":"o-3","messages":[{"role":"user","content":"hi"}],"options":{"num_predict":400}}"#)
        });
        assert!((0..500).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            state("ollama-o-3").is_some()
        }));
        assert_eq!(abort(r#"{"rid":"o-3"}"#, None), "{\"aborted\":1}");
        assert_eq!(how("ollama-o-3").as_deref(), Some("cancelled"));
        assert_eq!(run.join().unwrap().0, 200);
        // (a Messages stream, its id read from its message_start)
        let body = r#"{"max_tokens":400,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(format!("POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut r = BufReader::new(c);
        let (mut line, mut mid) = (String::new(), None);
        while mid.is_none() && r.read_line(&mut line).unwrap() > 0 {
            mid = line.trim().strip_prefix("data: ").and_then(|d| json::parse(d).ok()).and_then(|v| v.get("message")?.get("id")?.as_str().map(str::to_string));
            line.clear();
        }
        let mid = mid.expect("a message_start");
        assert_eq!(state(&mid).map(|s| at(&s, &["state"]).as_str().map(str::to_string)), Some(Some("running".to_string())));
        let all = r#"{"abort_all":true}"#;
        assert_eq!(abort(all, Some(&mac("/abort_request", all))), "{\"aborted\":1}");
        assert_eq!(how(&mid).as_deref(), Some("cancelled"));
        let mut rest = String::new();
        r.read_to_string(&mut rest).unwrap();
        assert!(rest.contains("message_stop"), "{rest}");
    }

    /// SGLang's `/abort_request`: an id (as the reply has it, or as `request_id` gave it) ends that request, as a cancel does, and an id no request has is 200 with
    /// none asked; with no id, or `abort_all`, every request is asked to end, which is taken only with the account's secret for this port in X-Glyd-Auth.
    #[test]
    fn abort_request_ends_a_request_by_its_id_and_all_of_them_only_with_the_secret() {
        let mut f = Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(20);
        let addr = serve_fake(f, None, 4);
        let abort = |body: &str, auth: Option<&str>| {
            let mut h = vec![("Host", "x"), ("Content-Type", "application/json")];
            let len = body.len().to_string();
            h.push(("Content-Length", &len));
            if let Some(a) = auth {
                h.push(("X-Glyd-Auth", a));
            }
            let mut c = TcpStream::connect(addr).unwrap();
            let head: String = h.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
            c.write_all(format!("POST /abort_request HTTP/1.1\r\n{head}Connection: close\r\n\r\n{body}").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            let (head, b) = out.split_once("\r\n\r\n").unwrap();
            (head.split_whitespace().nth(1).unwrap().parse::<u16>().unwrap(), b.to_string())
        };
        let ended = |id: &str| {
            for _ in 0..500 {
                let (_, _, b) = ask(addr, "GET", &format!("/v1/glyd/requests/{id}"), &[("Host", "x")]);
                if at(&json::parse(&b).unwrap(), &["state"]).as_str() == Some("ended") {
                    return json::parse(&b).unwrap();
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("{id} did not end");
        };
        let body =
            |rid: &str| format!(r#"{{"messages":[{{"role":"user","content":"hello"}}],"max_tokens":400,"temperature":0,"stream":true,"request_id":"{rid}"}}"#);
        let (_r, id) = first_event(addr, &body("ab-1"));
        assert_eq!(abort(r#"{"rid":"nothing"}"#, None), (200, "{\"aborted\":0}".to_string()));
        assert_eq!(abort(r#"{"rid":"ab-1"}"#, None), (200, "{\"aborted\":1}".to_string()));
        assert_eq!(at(&ended(&id), &["how"]).as_str(), Some("cancelled"));
        assert_eq!(abort(r#"{"rid":7}"#, None).0, 400);
        // every request: the secret's MAC for this port and this body, as glyd stop sends it
        let (_r2, id2) = first_event(addr, &body("ab-2"));
        let all = r#"{"abort_all":true}"#;
        let mac =
            |b: &str, port: u16| crate::service::control_auth(crate::service::tests::SECRET, port, "POST", "/abort_request", b, crate::service::now_secs());
        for (b, auth) in
            [(all, None), ("{}", None), (all, Some(mac(all, addr.port() + 1))), (all, Some(mac("{}", addr.port()))), (all, Some("1.00".to_string()))]
        {
            let (st, said) = abort(b, auth.as_deref());
            assert!(st == 403 && said.contains("secret"), "{b} {auth:?}: {st} {said}");
        }
        assert_eq!(at(&json::parse(&ask(addr, "GET", &format!("/v1/glyd/requests/{id2}"), &[("Host", "x")]).2).unwrap(), &["state"]).as_str(), Some("running"));
        assert_eq!(abort(all, Some(&mac(all, addr.port()))), (200, "{\"aborted\":1}".to_string()));
        assert_eq!(at(&ended(&id2), &["how"]).as_str(), Some("cancelled"));
    }

    /// The routes of other servers' clients, in their shapes and behind the key: SageMaker's /ping (open, as /health) and /invocations (a chat or a completion by
    /// the body's keys; an embedding's goes to /v1/embeddings, which a model that writes text refuses), vLLM's /load and /tokenizer_info, SGLang's
    /// /health_generate, TGI's /chat_tokenize.
    #[test]
    fn the_other_servers_routes_answer_in_their_shapes() {
        let addr = serve_fake_with(Fake::new(64, 32), Some(&qwen3_template()), 4, false, Some("k"), &[]);
        let key = ("Authorization", "Bearer k");
        let post = |path: &str, body: &str, key: bool| {
            let len = body.len().to_string();
            let mut h = vec![("Host", "x"), ("Content-Length", len.as_str())];
            if key {
                h.push(("Authorization", "Bearer k"));
            }
            let mut c = TcpStream::connect(addr).unwrap();
            let head: String = h.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
            c.write_all(format!("POST {path} HTTP/1.1\r\n{head}Connection: close\r\n\r\n{body}").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            let (head, b) = out.split_once("\r\n\r\n").unwrap();
            (head.split_whitespace().nth(1).unwrap().parse::<u16>().unwrap(), b.to_string())
        };
        for m in ["GET", "POST"] {
            let (st, _, b) = ask(addr, m, "/ping", &[("Host", "x"), ("Content-Length", "0")]);
            assert_eq!((st, b.as_str()), (200, "{\"status\":\"ok\"}"), "{m} /ping");
        }
        for p in ["/load", "/health_generate", "/tokenizer_info"] {
            assert_eq!(ask(addr, "GET", p, &[("Host", "x")]).0, 401, "{p}");
        }
        // (the count is the process's life's, which the tests beside this one share: a number)
        let load = json::parse(&ask(addr, "GET", "/load", &[("Host", "x"), key]).2).unwrap();
        assert!(matches!(at(&load, &["server_load"]), Value::Number(_)), "{load:?}");
        let (st, _, b) = ask(addr, "GET", "/health_generate", &[("Host", "x"), key]);
        assert_eq!((st, b.as_str()), (200, "{\"status\":\"ok\"}"));
        let (st, _, b) = ask(addr, "GET", "/tokenizer_info", &[("Host", "x"), key]);
        let v = json::parse(&b).unwrap();
        assert!(st == 200 && f64_of(at(&v, &["model_max_length"])) > 0.0 && at(&v, &["chat_template"]).as_str().is_some(), "{b}");
        // /invocations: the body's keys say the route
        let chat = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0}"#;
        assert_eq!(post("/invocations", chat, false).0, 401);
        let (st, b) = post("/invocations", chat, true);
        assert!(st == 200 && at(&json::parse(&b).unwrap(), &["object"]).as_str() == Some("chat.completion"), "{st} {b}");
        let (st, b) = post("/invocations", r#"{"prompt":"hi","max_tokens":3}"#, true);
        assert!(st == 200 && at(&json::parse(&b).unwrap(), &["object"]).as_str() == Some("text_completion"), "{st} {b}");
        let (st, b) = post("/invocations", r#"{"input":"hi"}"#, true);
        assert!(st == 400 && b.contains("not an embedding model"), "{st} {b}");
        assert_eq!(post("/invocations", "{}", true).0, 400);
        assert_eq!(ask(addr, "GET", "/invocations", &[("Host", "x"), key]).0, 405);
        // another server's route that Glyd has not: 501 with what to use, behind the key as the API is
        for p in ["/generative_scoring", "/generate", "/v2/models/m/infer", "/release_memory", "/v1/audio/speech", "/cohere/v2/chat"] {
            assert_eq!(post(p, "{}", false).0, 401, "{p}");
            let (st, b) = post(p, "{}", true);
            assert!(st == 501 && at(&json::parse(&b).unwrap(), &["error", "message"]).as_str().is_some_and(|m| m.starts_with("Glyd")), "{p}: {st} {b}");
        }
        // (the reranking, scoring and classification routes: behind the key, and a model that writes text refuses them in words)
        for p in RANK_PATHS {
            assert_eq!(post(p, r#"{"query":"q","documents":["d"]}"#, false).0, 401, "{p}");
            let (st, b) = post(p, r#"{"query":"q","documents":["d"]}"#, true);
            assert!(st == 400 && b.contains("not a reranker or an embedding model"), "{p}: {st} {b}");
            assert_eq!(ask(addr, "GET", p, &[("Host", "x"), key]).0, 405, "{p}");
        }
        assert_eq!(ask(addr, "GET", "/v2/health/live", &[("Host", "x")]).0, 200, "KServe's health is not among them");
        // SGLang's readers of a text: behind the key, and a body with no text is 400
        for p in ["/parse_function_call", "/separate_reasoning"] {
            assert_eq!(post(p, r#"{"text":"hi"}"#, false).0, 401, "{p}");
            assert_eq!(post(p, "{}", true).0, 400, "{p}");
            assert_eq!(post(p, r#"{"text":"hi"}"#, true).0, 200, "{p}");
        }
        // /chat_tokenize: the chat as the template wrote it, and each token with the text it stands for
        assert_eq!(post("/chat_tokenize", r#"{"prompt":"hi"}"#, true).0, 400);
        let (st, b) = post("/chat_tokenize", chat, true);
        let v = json::parse(&b).unwrap();
        let text = at(&v, &["templated_text"]).as_str().unwrap().to_string();
        let toks = at(&v, &["tokenize_response"]).as_array().unwrap().to_vec();
        assert!(st == 200 && text.contains("<|im_start|>user") && !toks.is_empty(), "{st} {b}");
        for t in &toks {
            let (a, z) = (f64_of(at(t, &["start"])) as usize, f64_of(at(t, &["stop"])) as usize);
            assert_eq!(at(t, &["text"]).as_str(), Some(&text[a..z]), "{t:?}");
        }
    }

    /// The four streams' heads (the completions', the Messages', the Responses' and Ollama's lines) tell a proxy not to hold the events back, and carry the
    /// timings known as a stream begins: the prompt's tokens and the time to make it.
    #[test]
    fn every_stream_head_says_not_to_buffer_and_its_timings() {
        let addr = serve_fake_with(Fake::new(64, 32), Some(&qwen3_template()), 4, false, None, &[]);
        let msgs = r#""messages":[{"role":"user","content":"hi"}]"#;
        for (path, body) in [
            ("/v1/chat/completions", format!("{{{msgs},\"max_tokens\":2,\"stream\":true}}")),
            ("/v1/completions", r#"{"prompt":"hi","max_tokens":2,"stream":true}"#.to_string()),
            ("/v1/messages", format!("{{{msgs},\"max_tokens\":2,\"stream\":true}}")),
            ("/v1/responses", r#"{"input":"hi","max_output_tokens":2,"stream":true}"#.to_string()),
            ("/api/chat", format!("{{{msgs},\"options\":{{\"num_predict\":2}}}}")),
        ] {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            let head = raw.split_once("\r\n\r\n").unwrap().0.to_ascii_lowercase();
            assert!(head.starts_with("http/1.1 200") && head.contains("transfer-encoding: chunked"), "{path}: {head}");
            assert!(head.contains("\r\nx-accel-buffering: no\r\n") && head.contains("\r\nx-validation-time: "), "{path}: {head}");
            let n: usize = head.split("\r\nx-prompt-tokens: ").nth(1).and_then(|t| t.split("\r\n").next()).and_then(|t| t.parse().ok()).unwrap_or(0);
            assert!(n > 0, "{path}: {head}");
        }
    }

    /// Every answer says its request's id (`X-Request-Id`): the client's where it is a short id of plain characters, else the server's own number for the request,
    /// which a reply's id carries; the access log's line says the method, the path, the status, the time and the id, and nothing of the query, the body or a key.
    #[test]
    fn every_answer_says_its_request_id_and_the_access_log_says_no_prompt() {
        let addr = serve_fake_with(Fake::new(64, 32), Some(&qwen3_template()), 4, false, None, &[]);
        let rid = |h: &[(&str, &str)]| -> String {
            let head = ask(addr, "GET", "/health", &[&[("Host", "x")], h].concat()).1;
            head.split("\r\nx-request-id: ").nth(1).and_then(|t| t.split("\r\n").next()).unwrap_or("").to_string()
        };
        assert_eq!(rid(&[("X-Request-Id", "job-7.a:b_c")]), "job-7.a:b_c");
        let long = "x".repeat(129);
        for bad in ["a b", "a\"b", long.as_str()] {
            let own = rid(&[("X-Request-Id", bad)]);
            assert!(!own.is_empty() && own.bytes().all(|b| b.is_ascii_digit()), "{bad:?}: {own}");
        }
        // (with none, the server's number for the request)
        let mut c = TcpStream::connect(addr).unwrap();
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
        c.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, b) = raw.split_once("\r\n\r\n").unwrap();
        let n = head.split("\r\nX-Request-Id: ").nth(1).and_then(|t| t.split("\r\n").next()).unwrap();
        // (the reply's id is not the number: it is 128 random bits, which no caller can tell from its own)
        let reply = at(&json::parse(b).unwrap(), &["id"]).as_str().unwrap().to_string();
        assert!(n.bytes().all(|c| c.is_ascii_digit()) && reply.strip_prefix("chatcmpl-").is_some_and(|h| h.len() == 32 && h != n), "{n} {reply}");
        let line =
            access_line(Some("127.0.0.1".parse().unwrap()), "POST", "/v1/chat/completions", Some(200), Duration::from_millis(1500), "job-7", Some((12, 40)));
        assert_eq!(line, "glyd: access 127.0.0.1 \"POST /v1/chat/completions\" 200 1.500s id=job-7 tokens=12/40");
        assert!(access_line(None, "GET", "/x\ny z", None, Duration::ZERO, "1", None).ends_with("\"GET /x?y?z\" - 0.000s id=1 tokens=-"));
    }

    /// #237: two models' servers in one process keep their requests apart (each its context's tracks): a request's id is found and cancelled on the server that runs it,
    /// and not on the other, which may run a request of the same id at once.
    #[test]
    fn two_models_in_one_process_keep_their_requests_apart() {
        let a = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], crate::runtime::context::Context::new());
        let b = serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], crate::runtime::context::Context::new());
        let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":3,"temperature":0,"request_id":"same-1"}"#;
        let (st, _) = call(a, "/v1/chat/completions", body);
        assert_eq!(st, 200);
        let state = |addr| {
            let (st, _, b) = ask(addr, "GET", "/v1/glyd/requests/chatcmpl-same-1", &[("Host", "x")]);
            (st, if st == 200 { at(&json::parse(&b).unwrap(), &["state"]).as_str().map(str::to_string) } else { None })
        };
        assert_eq!((state(a), state(b)), ((200, Some("ended".to_string())), (404, None)));
        assert_eq!(ask(b, "POST", "/v1/glyd/requests/chatcmpl-same-1/cancel", &[("Host", "x"), ("Content-Length", "0")]).0, 404);
        // the same id on the other model's server is its own request
        let (st, _) = call(b, "/v1/chat/completions", body);
        assert_eq!((st, state(b).1.as_deref()), (200, Some("ended")));
    }

    /// Fields an engine might not do (an engine that ran one sequence at a time gave no log-probabilities and no least length), for the checks of a refusal.
    const ONE_AT_A_TIME: &[(&str, &str)] = &[("logprobs", "false"), ("min_tokens", "0")];

    /// What an engine does not do (ONE_AT_A_TIME here: log-probabilities, a least length) is refused in words where it is asked for, and not where its value means it is not; a length the context has no room
    /// for after the prompt is refused, not cut short (one that fits to the last token is served); and /v1/glyd/tokenize counts a prompt as its reply's usage does, a chat's or a plain completion's, and runs nothing.
    #[test]
    fn what_the_engine_does_not_do_is_refused_and_a_prompt_is_counted() {
        let f = Fake::new(64, 32);
        let (ran, window) = (f.prefilled.clone(), f.store.len() * crate::kv::PAGE);
        let addr = serve_fake_with(f, None, 4, false, None, ONE_AT_A_TIME);
        let chat = |extra: &str| {
            call(addr, "/v1/chat/completions", &format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hello there\"}}],\"temperature\":0{extra}}}"))
        };
        for (extra, want) in [
            (",\"logprobs\":true", "logprobs is not supported by the engine this model runs on yet"),
            (",\"min_tokens\":2", "min_tokens is not supported by the engine this model runs on yet"),
        ] {
            let (st, body) = chat(extra);
            assert!(st == 400 && body.contains(want), "{extra}: {st} {body}");
        }
        for ok in [",\"logprobs\":false", ",\"logprobs\":null", ",\"min_tokens\":0", ""] {
            let (st, body) = chat(&format!(",\"max_tokens\":4{ok}"));
            assert_eq!(st, 200, "{ok}: {body}");
        }
        let (st, body) = call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2,"logprobs":0}"#);
        assert!(st == 400 && body.contains("logprobs is not supported by the engine"), "{body}");
        let (_, body) = chat(",\"max_tokens\":4");
        let used = f64_of(at(&json::parse(&body).unwrap(), &["usage", "prompt_tokens"])) as usize;
        let before = ran.load(Relaxed);
        let (st, body) = call(addr, "/v1/glyd/tokenize", r#"{"messages":[{"role":"user","content":"hello there"}]}"#);
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        assert_eq!((f64_of(at(&d, &["prompt_tokens"])) as usize, f64_of(at(&d, &["max_model_len"])) as usize), (used, window));
        let (_, body) = call(addr, "/v1/glyd/tokenize", r#"{"prompt":["a b", "c d e"]}"#);
        assert_eq!(f64_of(at(&json::parse(&body).unwrap(), &["prompt_tokens"])), 5.0);
        assert_eq!(ran.load(Relaxed), before, "a count runs nothing");
        let (st, body) = call(addr, "/v1/glyd/tokenize", r#"{"messages":[{"role":"user","content":"x"}],"logprobs":true}"#);
        assert!(st == 400 && body.contains("logprobs is not supported"), "a count refuses what the request would be refused for: {body}");
        // a length the context has no room for: refused with the numbers, whichever field asks for it; one that fills the context to its last token is served
        for field in ["max_tokens", "max_completion_tokens"] {
            let (st, body) = chat(&format!(",\"{field}\":{}", window - used + 1));
            assert!(
                st == 400 && body.contains(&format!("This prompt has {used} tokens and asks for up to {} more, {} in all", window - used + 1, window + 1)),
                "{field}: {st} {body}"
            );
        }
        let (st, body) = chat(&format!(",\"max_tokens\":{}", window - used));
        assert_eq!(st, 200, "{body}");
        // with `fit_max_tokens` the reply has the room there is, where that is as much as it says, and its length ends it; with less room, and without the field (null is none), the same
        // request is refused in the same words
        let far = 10 * window;
        let ask = |fit: &str| {
            let (st, body) = chat(&format!(",\"max_tokens\":{far},\"ignore_eos\":true{fit}"));
            let v = json::parse(&body).unwrap();
            let end = v.get("choices").and_then(Value::as_array).and_then(|c| c[0].get("finish_reason")?.as_str().map(str::to_string));
            (
                st,
                v.get("usage").and_then(|u| u.get("completion_tokens")?.as_u64()),
                end,
                v.get("error").and_then(|e| e.get("message")?.as_str().map(str::to_string)),
            )
        };
        let refused = ask("");
        assert!(
            refused.0 == 400 && refused.3.as_ref().is_some_and(|m| m.contains(&format!("This prompt has {used} tokens and asks for up to {far} more"))),
            "{refused:?}"
        );
        for least in [1, window - used] {
            assert_eq!(ask(&format!(",\"fit_max_tokens\":{least}")), (200, Some((window - used) as u64), Some("length".into()), None), "{least}");
        }
        for none in [format!(",\"fit_max_tokens\":{}", window - used + 1), ",\"fit_max_tokens\":null".into()] {
            assert_eq!(ask(&none), refused, "{none}");
        }
        // (where the reply fits, the field changes nothing)
        let (plain, fits) = (chat(",\"max_tokens\":4,\"temperature\":0"), chat(",\"max_tokens\":4,\"temperature\":0,\"fit_max_tokens\":1"));
        let said = |b: &str| (at(&json::parse(b).unwrap(), &["usage"]).clone(), json::parse(b).unwrap().get("choices").cloned());
        assert_eq!((plain.0, said(&plain.1)), (fits.0, said(&fits.1)));
        // (the APIs that are made a chat's here give the room there is in any case, and with the field not less than it says)
        for (path, body) in [
            ("/v1/messages", format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":{far}")),
            ("/v1/responses", format!("{{\"input\":\"hi\",\"max_output_tokens\":{far}")),
        ] {
            for (field, want) in
                [("", 200), (",\"fit_max_tokens\":1", 200), (format!(",\"fit_max_tokens\":{window}").as_str(), 400), (",\"fit_max_tokens\":0", 400)]
            {
                let (st, b) = call(addr, path, &format!("{body}{field}}}"));
                assert!(st == want && b.contains("asks for up to") == field.ends_with(&window.to_string()), "{path}{field}: {st} {b}");
            }
        }
    }

    /// A server on the made-up step `step` with the tokenizer `tok` and the chat template `chat`, as the model of the context `rt`: what a client sees of a model whose
    /// tokens are real ones.
    pub(crate) fn serve_step<B: ModelStep + Send + 'static>(
        step: B,
        users: usize,
        tok: Tok,
        chat: Option<Chat>,
        key: Option<&str>,
        rt: Arc<crate::runtime::context::Context>,
    ) -> std::net::SocketAddr {
        serve_step_as(step, users, tok, chat, Operator::default(), key, rt)
    }

    /// `serve_step` with what the operator set (the default budget of a reply's thinking).
    pub(crate) fn serve_step_as<B: ModelStep + Send + 'static>(
        step: B,
        users: usize,
        tok: Tok,
        chat: Option<Chat>,
        operator: Operator,
        key: Option<&str>,
        rt: Arc<crate::runtime::context::Context>,
    ) -> std::net::SocketAddr {
        let window = step.window();
        let shared = Arc::new(Shared {
            vocab: tok.vocab_size().max(2048),
            tok,
            chat,
            name: "fake".to_string(),
            defaults: Params { temperature: 1.0, ..Params::default() },
            window,
            operator,
            refused: &[],
            rt: rt.clone(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let life = crate::ops::Life::global();
        let addr = listen_in("127.0.0.1:0", "fake", window, key.map(str::to_string), false, tx.clone(), Arc::new(AtomicBool::new(false)), life, rt).unwrap();
        std::thread::spawn(move || work_with(&mut Sched::new(step, users), shared, &rx, &tx));
        addr
    }

    fn u32s(v: &Value) -> Vec<u32> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
    }

    /// #561: /v1/glyd/tokenize with `return_tokens` (and /tokenize always) lists a prompt's ids beside its count, each token's string where asked for (vLLM's `return_token_strs`, llama.cpp's
    /// `with_pieces`), and a chat's rendered prompt; llama.cpp's `content` is a plain prompt; several prompts are a list each; /apply-template is a chat's alone.
    /// /v1/glyd/detokenize (and /detokenize) gives ids back as text and refuses what is not a list of the vocabulary's ids. All of them are behind the key, take POST
    /// alone, and answer errors in OpenAI's shape.
    #[test]
    fn a_prompts_tokens_are_listed_and_ids_are_read_back() {
        let words = ["user", "assistant", ":", "hello", "there", "<|end|>"];
        let addr = serve_step(Fake::new(64, 32), 2, crate::tok::tests::toy(&words), None, Some("k"), crate::runtime::context::Context::new());
        let post = |path: &str, body: &str| {
            let h = [("Host", "x"), ("Authorization", "Bearer k"), ("Content-Type", "application/json"), ("Content-Length", &body.len().to_string())];
            let mut c = TcpStream::connect(addr).unwrap();
            let head: String = h.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
            c.write_all(format!("POST {path} HTTP/1.1\r\n{head}Connection: close\r\n\r\n{body}").as_bytes()).unwrap();
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            let (head, body) = raw.split_once("\r\n\r\n").unwrap();
            (head.split_whitespace().nth(1).unwrap().parse::<u16>().unwrap(), json::parse(body).unwrap_or(Value::Null))
        };
        let chat = |extra: &str| format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hello there\"}}]{extra}}}");
        // the count alone where the ids are not asked for: the answer a client of the count reads, key for key
        let (st, d) = post("/v1/glyd/tokenize", &chat(""));
        assert_eq!((st, json::to_compact(&d)), (200, format!("{{\"prompt_tokens\":6,\"max_model_len\":{}}}", 64 * crate::kv::PAGE)));
        for (path, extra) in [("/v1/glyd/tokenize", ",\"return_tokens\":true"), ("/tokenize", ""), ("/apply-template", "")] {
            let (st, d) = post(path, &chat(extra));
            assert_eq!(st, 200, "{path}: {d:?}");
            // (no template: lines of `role: text`, the assistant's opened)
            assert_eq!(at(&d, &["prompt"]).as_str(), Some("user: hello there\nassistant:"), "{path}");
            assert_eq!(u32s(at(&d, &["tokens"])), [1, 3, 4, 5, 2, 3], "{path}");
            assert_eq!(
                (f64_of(at(&d, &["prompt_tokens"])), f64_of(at(&d, &["count"])), f64_of(at(&d, &["max_model_len"]))),
                (6.0, 6.0, (64 * crate::kv::PAGE) as f64)
            );
            assert_eq!(at(&d, &["token_strs"]), &Value::Null);
        }
        // each token's own string, as vLLM gives them and as llama.cpp does
        let (_, d) = post("/tokenize", r#"{"prompt":"hello there <|end|>","return_token_strs":true}"#);
        let strs: Vec<&str> = at(&d, &["token_strs"]).as_array().unwrap().iter().filter_map(Value::as_str).collect();
        assert_eq!((u32s(at(&d, &["tokens"])), strs, d.get("prompt")), (vec![4, 5, 6], vec!["hello", "there", "<|end|>"], None));
        let (_, d) = post("/tokenize", r#"{"content":"hello there","with_pieces":true}"#);
        assert_eq!((f64_of(at(&d, &["tokens", "1", "id"])), at(&d, &["tokens", "1", "piece"]).as_str(), f64_of(at(&d, &["count"]))), (5.0, Some("there"), 2.0));
        // several prompts: a list each, the count all of them
        let (_, d) = post("/v1/glyd/tokenize", r#"{"prompt":["hello there","user"],"return_token_strs":true}"#);
        assert_eq!(f64_of(at(&d, &["count"])), 3.0);
        assert_eq!((u32s(at(&d, &["tokens", "0"])), u32s(at(&d, &["tokens", "1"])), f64_of(at(&d, &["prompt_tokens"]))), (vec![4, 5], vec![1], 3.0));
        assert_eq!(at(&d, &["token_strs", "1", "0"]).as_str(), Some("user"));
        let (st, d) = post("/apply-template", r#"{"prompt":"hello"}"#);
        assert!(st == 400 && at(&d, &["error", "type"]).as_str() == Some("invalid_request_error"), "{d:?}");
        // ids back to text, under vLLM's name and llama.cpp's
        for path in ["/v1/glyd/detokenize", "/detokenize"] {
            let (st, d) = post(path, r#"{"tokens":[4,5,6]}"#);
            assert_eq!(
                (st, at(&d, &["prompt"]).as_str(), at(&d, &["content"]).as_str()),
                (200, Some("hellothere<|end|>"), Some("hellothere<|end|>")),
                "{path}"
            );
            let (_, d) = post(path, r#"{"tokens":[4,5,6],"skip_special_tokens":true}"#);
            assert_eq!(at(&d, &["prompt"]).as_str(), Some("hellothere"));
            assert_eq!(post(path, r#"{"tokens":[]}"#).1.get("prompt").and_then(Value::as_str), Some(""));
            for (bad, why) in [
                ("nope", "not JSON"),
                (r#"{"prompt":"hello"}"#, "`tokens` must be a list"),
                (r#"{"tokens":[4,"x"]}"#, "not a token of the vocabulary"),
                (r#"{"tokens":[4,-1]}"#, "not a token of the vocabulary"),
                (r#"{"tokens":[4,2048]}"#, "not a token of the vocabulary (size 2048)"),
            ] {
                let (st, d) = post(path, bad);
                let e = at(&d, &["error"]);
                assert!(
                    st == 400 && at(e, &["message"]).as_str().unwrap().contains(why) && at(e, &["type"]).as_str() == Some("invalid_request_error"),
                    "{bad}: {d:?}"
                );
            }
        }
        // behind the key, as /v1 is; POST alone
        for path in ["/v1/glyd/tokenize", "/tokenize", "/apply-template", "/v1/glyd/detokenize", "/detokenize"] {
            let (st, head, body) = ask(addr, "POST", path, &[("Host", "x"), ("Content-Length", "0")]);
            assert!(st == 401 && head.contains("www-authenticate: bearer") && body.contains("invalid_api_key"), "{path}: {st} {body}");
            assert_eq!(ask(addr, "GET", path, &[("Host", "x"), ("Authorization", "Bearer k")]).0, 405, "{path}");
        }
    }

    /// The directory of a servable random model's tokenizer (one token a character, the chat markers one each) with `template` as its chat template.
    #[cfg(feature = "dev")]
    pub(crate) fn serving_dir(tag: &str, template: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("glyd-tokens-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        crate::logits::write_serving_files(&dir, template).unwrap();
        dir
    }

    /// #561: on a tokenizer whose tokens are real ones (a character each, the chat markers one each), the text of a prompt's ids is the prompt, on a fixed set of
    /// texts: plain ones, ones with the markers in them, a chat's rendered prompt.
    #[cfg(feature = "dev")]
    #[test]
    fn detokenize_of_tokenize_is_the_text() {
        let dir = serving_dir("round", &qwen3_template());
        let (tok, chat) = (Tok::load(&dir).unwrap(), Chat::load(&dir).unwrap());
        let addr = serve_step(Fake::new(64, 32), 2, tok, chat, None, crate::runtime::context::Context::new());
        let back = |tokens: &Value| {
            let (st, body) = call(addr, "/v1/glyd/detokenize", &format!("{{\"tokens\":{}}}", json::to_compact(tokens)));
            assert_eq!(st, 200, "{body}");
            at(&json::parse(&body).unwrap(), &["prompt"]).as_str().unwrap().to_string()
        };
        for text in [
            "Hello, world!",
            "  two  spaces\tand a tab\nand a line  ",
            "{\"a\": [1, 2.5, true], \"b\": null}",
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "fn main() { println!(\"{}\", 1 + 2); } // ~`^|\\",
        ] {
            let (st, body) = call(addr, "/v1/glyd/tokenize", &format!("{{\"prompt\":{},\"add_special_tokens\":false,\"return_tokens\":true}}", jstr(text)));
            assert_eq!(st, 200, "{body}");
            let d = json::parse(&body).unwrap();
            assert!(!u32s(at(&d, &["tokens"])).contains(&0), "{text}: a character the tokenizer does not know");
            assert_eq!(back(at(&d, &["tokens"])), text);
        }
        let (_, body) = call(addr, "/tokenize", r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Name a color."}]}"#);
        let d = json::parse(&body).unwrap();
        let prompt = at(&d, &["prompt"]).as_str().unwrap();
        assert!(prompt.starts_with("<|im_start|>system\nBe brief.<|im_end|>") && prompt.ends_with("<|im_start|>assistant\n"), "{prompt}");
        assert_eq!(back(at(&d, &["tokens"])), prompt);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #561: the ids /v1/glyd/tokenize returns are the ids the engine runs for the same chat request, for each family's own chat template, with tools: the request's
    /// usage counts as many, the cache's events (`GET /v1/glyd/kv/events`) hold the prompt's full blocks with those tokens, and the blocks' names computed from the
    /// returned ids (`kv::block_names` from the scope's root) are the names the events give. A `cache_salt` changes the names and not the ids.
    #[cfg(feature = "dev")]
    #[test]
    fn the_ids_of_a_tokenize_are_the_ids_the_engine_runs() {
        use crate::sched::tests::SlotFake;
        let families: Vec<(&str, String)> = vec![
            ("qwen3", qwen3_template()),
            ("qwen35", qwen35_template().to_string()),
            ("qwen38", include_str!("../tests/fixtures/chat_qwen38_tools.jinja").to_string()),
            ("nemotron3", include_str!("../tests/fixtures/chat_nemotron3_tools.jinja").to_string()),
            ("glm53", include_str!("../tests/fixtures/chat_glm53_tools.jinja").to_string()),
            ("deepseek-v4", crate::chat::DSV4_CHAT.to_string()),
            ("gemma4", gemma_template().to_string()),
            ("muse", muse_template().to_string()),
        ];
        for (name, template) in families {
            let dir = serving_dir(name, &template);
            let (tok, chat) = (Tok::load(&dir).unwrap(), Chat::load(&dir).unwrap());
            let rt = crate::runtime::context::Context::with_kv_events();
            let mut f = SlotFake::new(2, 16384, 256);
            f.keeps = true;
            let addr = serve_step(f, 2, tok, chat, None, rt.clone());
            for salt in ["", ",\"cache_salt\":\"tenant-7\""] {
                let body = chat_body(&format!(",\"temperature\":0{salt}")).replace("\"max_tokens\":200", "\"max_tokens\":2");
                let (st, t) = call(addr, "/v1/glyd/tokenize", &body.replacen('{', "{\"return_tokens\":true,", 1));
                assert_eq!(st, 200, "{name}: {t}");
                let t = json::parse(&t).unwrap();
                let ids = u32s(at(&t, &["tokens"]));
                assert!(ids.len() > 4 * crate::kv::PAGE && at(&t, &["prompt"]).as_str().unwrap().contains("get_weather"), "{name}: {t:?}");
                let before = rt.kv_events.as_ref().unwrap().since(0, Duration::ZERO).2;
                let (st, reply) = call(addr, "/v1/chat/completions", &body);
                assert_eq!(st, 200, "{name}: {reply}");
                assert_eq!(f64_of(at(&json::parse(&reply).unwrap(), &["usage", "prompt_tokens"])) as usize, ids.len(), "{name}");
                // the events as a router reads them, over HTTP
                let full = ids.len() / crate::kv::PAGE;
                let (mut names, mut tokens): (Vec<String>, Vec<u32>) = (Vec::new(), Vec::new());
                for _ in 0..100 {
                    let ev = json::parse(&ask(addr, "GET", &format!("/v1/glyd/kv/events?after={before}"), &[("Host", "x")]).2).unwrap();
                    (names, tokens) = (Vec::new(), Vec::new());
                    for b in at(&ev, &["batches"]).as_array().unwrap() {
                        for e in at(b, &["events"]).as_array().unwrap().iter().filter(|e| at(e, &["type"]).as_str() == Some("stored")) {
                            names.extend(at(e, &["blocks"]).as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()));
                            tokens.extend(u32s(at(e, &["tokens"])));
                        }
                    }
                    if names.len() >= full {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                assert!(names.len() >= full, "{name}: {} blocks stored of the prompt's {full}", names.len());
                assert_eq!(&tokens[..full * crate::kv::PAGE], &ids[..full * crate::kv::PAGE], "{name}: the tokens the engine ran");
                let want: Vec<String> = crate::kv::block_names(crate::kv::block_root(salt_of(&json::parse(&body).unwrap())), &ids, &[])
                    .iter()
                    .map(|k| format!("{k:032x}"))
                    .collect();
                assert_eq!((want.len(), &names[..full]), (full, &want[..]), "{name}: the blocks' names");
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A made-up server's `Shared` over the words `user` and `hi`, with `template` and the default `temperature`, and a description that says `level`.
    fn described(template: Option<&str>, temperature: f32, window: usize, level: &str) -> (Shared, Info) {
        let sh = Shared {
            tok: crate::tok::tests::toy(&["user", "hi"]),
            chat: template.map(|t| Chat::from_template(t).unwrap()),
            name: "fake".to_string(),
            defaults: Params { temperature, ..Params::default() },
            window,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::new(),
        };
        let about = vec![
            ("model", tools::obj(vec![("id", Value::from("org/m:linnet")), ("revision", Value::from("073a2132"))])),
            ("level", tools::obj(vec![("requested", Value::from(level)), ("effective", Value::from(level)), ("lossless", Value::Bool(level == "penguin"))])),
            ("device", tools::obj(vec![("ordinal", Value::from(0u64)), ("name", Value::from("a GPU"))])),
        ];
        (sh, Info { about, gpu: None, held: None, concurrency: 2, window, refused: &[], started: 0.0 })
    }

    /// #575: the fingerprint is `glyd-VERSION-` and eight hexadecimal digits; the same for a server started again with the same build, model and settings (whatever
    /// name it is started under and whichever GPU it is given); another when the level, the model's revision, the chat template, a sampling default, the thinking
    /// default or the context changes.
    #[test]
    fn the_fingerprint_is_the_builds_the_models_and_the_settings() {
        const T: &str = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}";
        let of = |template: Option<&str>, temperature: f32, window: usize, level: &str| {
            let (sh, info) = described(template, temperature, window, level);
            fingerprint_of(&sh, Some(&info))
        };
        let base = of(Some(T), 1.0, 4096, "linnet");
        let (head, hash) = base.rsplit_once('-').unwrap();
        assert_eq!(head, format!("glyd-{}", env!("CARGO_PKG_VERSION")));
        assert!(hash.len() == 8 && hash.bytes().all(|b| b.is_ascii_hexdigit()), "{base}");
        assert_eq!(of(Some(T), 1.0, 4096, "linnet"), base, "a restart with the same build and settings");
        for (what, other) in [
            ("the level", of(Some(T), 1.0, 4096, "kestrel")),
            ("the template", of(Some(&T.replace(": ", " says ")), 1.0, 4096, "linnet")),
            ("no template", of(None, 1.0, 4096, "linnet")),
            ("a sampling default", of(Some(T), 0.7, 4096, "linnet")),
            ("the context", of(Some(T), 1.0, 8192, "linnet")),
        ] {
            assert_ne!(other, base, "{what}");
        }
        let (sh, mut info) = described(Some(T), 1.0, 4096, "linnet");
        info.about[2] = ("device", tools::obj(vec![("ordinal", Value::from(0u64)), ("name", Value::from("another GPU"))]));
        assert_ne!(fingerprint_of(&sh, Some(&info)), base, "the device");
        let (mut sh, mut info) = described(Some(T), 1.0, 4096, "linnet");
        sh.operator = Operator::no_think();
        assert_ne!(fingerprint_of(&sh, Some(&info)), base, "the thinking default");
        sh.operator = Operator::default();
        sh.defaults.top_p = 0.9;
        assert_ne!(fingerprint_of(&sh, Some(&info)), base, "top_p");
        sh.defaults.top_p = 1.0;
        // (exact replies are a setting that changes a reply's bits: another fingerprint with them, the same without)
        assert_ne!(fingerprint_with(&sh, Some(&info), true), base, "exact replies");
        assert_eq!(fingerprint_with(&sh, Some(&info), false), base);
        // what names a run and not what serves: the name typed, the level's tag as typed, the GPU's ordinal
        sh.name = "another name".to_string();
        info.about[0] = ("model", tools::obj(vec![("id", Value::from("/a/path")), ("revision", Value::from("073a2132"))]));
        info.about[1] = ("level", tools::obj(vec![("requested", Value::Null), ("effective", Value::from("linnet")), ("lossless", Value::Bool(false))]));
        info.about[2] = ("device", tools::obj(vec![("ordinal", Value::from(3u64)), ("name", Value::from("a GPU"))]));
        assert_eq!(fingerprint_of(&sh, Some(&info)), base);
        info.about[0] = ("model", tools::obj(vec![("id", Value::from("/a/path")), ("revision", Value::from("c2022362"))]));
        assert_ne!(fingerprint_of(&sh, Some(&info)), base, "the model's revision");
        // a server with no description: its name stands for the model
        assert_ne!(fingerprint_of(&sh, None), fingerprint_of(&Shared { name: "fake".to_string(), ..sh }, None));
    }

    /// #575: every chat, completion and Responses reply carries the server's `system_fingerprint`, whole and in each chunk of a stream (the usage chunk too), the
    /// same one, which /v1/glyd/info says as well; and `GET /version` answers the build's version with no key.
    #[test]
    fn every_reply_carries_the_fingerprint_and_the_version_is_open() {
        let rt = crate::runtime::context::Context::new();
        let (_, info) = described(None, 1.0, 64 * crate::kv::PAGE, "linnet");
        assert!(rt.info.set(info).is_ok());
        let addr = serve_fake_in(Fake::new(64, 32), None, 2, false, Some("k"), &[], rt.clone());
        let post = |path: &str, body: &str| -> String {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(
                format!(
                    "POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            assert!(raw.starts_with("HTTP/1.1 200"), "{path}: {raw}");
            raw
        };
        let whole = |path: &str, body: &str| json::parse(post(path, body).split_once("\r\n\r\n").unwrap().1).unwrap();
        // (a stream's events: each `data:` line that is JSON)
        let stream = |path: &str, body: &str| -> Vec<Value> {
            post(path, body).lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| json::parse(d).unwrap()).collect()
        };
        let info = whole_get(addr, "/v1/glyd/info");
        let fp = at(&info, &["system_fingerprint"]).as_str().unwrap().to_string();
        assert!(
            fp.starts_with(&format!("glyd-{}-", env!("CARGO_PKG_VERSION"))) && Some(fp.as_str()) == rt.fingerprint.get().and_then(|f| f.as_deref()),
            "{fp}"
        );
        let chat = |extra: &str| format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hello there\"}}],\"max_tokens\":3,\"temperature\":0{extra}}}");
        let plain = |extra: &str| format!("{{\"prompt\":\"hello there\",\"max_tokens\":3,\"temperature\":0{extra}}}");
        assert_eq!(at(&whole("/v1/chat/completions", &chat("")), &["system_fingerprint"]).as_str(), Some(fp.as_str()));
        assert_eq!(at(&whole("/v1/completions", &plain("")), &["system_fingerprint"]).as_str(), Some(fp.as_str()));
        let streamed = ",\"stream\":true,\"stream_options\":{\"include_usage\":true}";
        for (path, body) in [("/v1/chat/completions", chat(streamed)), ("/v1/completions", plain(streamed))] {
            let events = stream(path, &body);
            assert!(events.len() >= 3 && events.last().unwrap().get("usage").is_some_and(|u| *u != Value::Null), "{path}: {events:?}");
            for e in &events {
                assert_eq!(at(e, &["system_fingerprint"]).as_str(), Some(fp.as_str()), "{path}: {e:?}");
            }
        }
        let responses = |extra: &str| format!("{{\"input\":\"hello there\",\"max_output_tokens\":3,\"temperature\":0{extra}}}");
        assert_eq!(at(&whole("/v1/responses", &responses("")), &["system_fingerprint"]).as_str(), Some(fp.as_str()));
        let events = stream("/v1/responses", &responses(",\"stream\":true"));
        let carried: Vec<&Value> = events.iter().filter_map(|e| e.get("response")).collect();
        assert!(carried.len() >= 3, "created, in progress and the end: {events:?}");
        for r in carried {
            assert_eq!(at(r, &["system_fingerprint"]).as_str(), Some(fp.as_str()), "{r:?}");
        }
        // the version: open, as /health is; the build's
        let (st, _, body) = ask(addr, "GET", "/version", &[("Host", "x")]);
        let v = json::parse(&body).unwrap();
        assert_eq!((st, at(&v, &["version"]).as_str(), at(&v, &["api"]).as_str()), (200, Some(env!("CARGO_PKG_VERSION")), Some(API)));
        assert!(v.get("commit").is_some());
    }

    /// A GET with the test server's key `k`, its body as JSON.
    fn whole_get(addr: std::net::SocketAddr, path: &str) -> Value {
        let (st, _, body) = ask(addr, "GET", path, &[("Host", "x"), ("Authorization", "Bearer k")]);
        assert_eq!(st, 200, "{path}: {body}");
        json::parse(&body).unwrap()
    }

    /// A made-up server with the chat template `template` and the key `k`, described (so that /v1/glyd/info answers).
    fn serve_described(template: Option<&str>) -> std::net::SocketAddr {
        let rt = crate::runtime::context::Context::new();
        let (_, info) = described(None, 1.0, 64 * crate::kv::PAGE, "linnet");
        assert!(rt.info.set(info).is_ok());
        serve_fake_in(Fake::new(64, 32), template, 2, false, Some("k"), &[], rt)
    }

    fn strs(v: &Value) -> Vec<&str> {
        v.as_array().unwrap().iter().filter_map(Value::as_str).collect()
    }

    fn post_k(addr: std::net::SocketAddr, path: &str, body: &str) -> Value {
        let len = body.len().to_string();
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(
            format!("POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{body}")
                .as_bytes(),
        )
        .unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200"), "{path}: {raw}");
        json::parse(raw.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    /// /v1/glyd/info's fields to their second level (and their third in an object the table opens) are the table's (`info_fields::INFO_FIELDS`), each and no other: a field the answer gains is said there, which
    /// raises `info_version` by one, and a line of the table is a field the answer has. The fields the command gives the server (the model's, its level's, its
    /// precision's, its device's and the costs: `cli::about`) are a made-up server's in part, and the table's lines of them are not asked of it.
    #[test]
    fn the_answer_has_the_fields_of_its_table_and_no_other() {
        use info_fields::INFO_FIELDS;
        let template = qwen3_template();
        let d = whole_get(serve_described(Some(&template)), "/v1/glyd/info");
        let Value::Object(top) = &d else { panic!("{d:?}") };
        // (to the second level, and to the third in an object of the second whose fields the table lists: `memory.pressure`)
        let listed = |p: &str| INFO_FIELDS.iter().any(|(f, _)| f.starts_with(&format!("{p}.")));
        let mut paths = Vec::new();
        for (k, v) in top {
            let Value::Object(inner) = v else {
                paths.push(k.clone());
                continue;
            };
            for (k2, v2) in inner {
                let p = format!("{k}.{k2}");
                if let (Value::Object(third), true) = (v2, listed(&p)) {
                    paths.extend(third.iter().map(|(k3, _)| format!("{p}.{k3}")));
                }
                paths.push(p);
            }
        }
        let unsaid: Vec<&String> = paths.iter().filter(|p| !INFO_FIELDS.iter().any(|(f, _)| f == p)).collect();
        assert!(
            unsaid.is_empty(),
            "fields the answer has and INFO_FIELDS does not: {unsaid:?}. Give each its line (\"PATH\", Added) in INFO_FIELDS (src/server/info_fields.rs), at its \
             place in the order: that raises info_version, which is not set by hand"
        );
        const THE_COMMANDS: [&str; 5] = ["model", "level", "precision", "device", "costs"];
        let gone: Vec<&str> = INFO_FIELDS
            .iter()
            .map(|(f, _)| *f)
            .filter(|f| !THE_COMMANDS.contains(&f.split('.').next().unwrap_or("")) && !paths.iter().any(|p| p == f))
            .collect();
        assert!(gone.is_empty(), "INFO_FIELDS has fields the answer does not: {gone:?}");
    }

    /// #574: /v1/glyd/info says how the model is served: the chat template's text and whose it is, what the template can do, the modalities, the defaults, the
    /// context and the most a reply may be, the reader of the tool calls and the forms a reply can be held to, under a raised `info_version`. A client that renders a
    /// chat with the template from the info gets the text of the server's rendered prompt (/tokenize). `/props` says the same in the shape llama.cpp's clients read,
    /// behind the key, and `/api/show` in Ollama's, with the same list of capabilities.
    #[test]
    fn the_server_says_its_template_its_defaults_and_what_it_can_do() {
        let template = qwen3_template();
        let addr = serve_described(Some(&template));
        let d = whole_get(addr, "/v1/glyd/info");
        assert_eq!((at(&d, &["api"]).as_str(), f64_of(at(&d, &["info_version"]))), (Some(API), INFO_VERSION as f64));
        let t = at(&d, &["chat_template"]);
        assert_eq!((at(t, &["text"]).as_str(), at(t, &["source"]).as_str()), (Some(template.as_str()), Some("model")));
        assert_eq!((at(t, &["tools"]), at(t, &["thinking"]), at(t, &["system_role"])), (&Value::Bool(true), &Value::Bool(true), &Value::Bool(true)));
        assert_eq!(at(t, &["enable_thinking"]).as_str(), Some("on"));
        assert_eq!(strs(at(&d, &["capabilities"])), ["completion", "tools", "thinking"]);
        assert_eq!((strs(at(&d, &["modalities", "input"])), strs(at(&d, &["modalities", "output"]))), (vec!["text"], vec!["text"]));
        // (how a clip is read: null for a model that reads no audio)
        assert_eq!(at(&d, &["modalities", "audio"]), &Value::Null);
        let window = 64 * crate::kv::PAGE;
        assert_eq!((f64_of(at(&d, &["limits", "context_tokens"])), f64_of(at(&d, &["limits", "max_output_tokens"]))), (window as f64, (window - 1) as f64));
        assert_eq!(strs(at(&d, &["defaults", "samplers"])), crate::sampler::Stage::names(&crate::sampler::DEFAULT_ORDER));
        let defaults = at(&d, &["defaults"]);
        assert_eq!(
            (f64_of(at(defaults, &["temperature"])), f64_of(at(defaults, &["top_p"])), f64_of(at(defaults, &["top_k"])), at(defaults, &["max_tokens"])),
            (1.0, 1.0, 0.0, &Value::Null)
        );
        assert_eq!((at(defaults, &["thinking"]), f64_of(at(defaults, &["repetition_penalty"]))), (&Value::Null, 1.0));
        // (Qwen3's row is the one derived from its template, which is hermes's: `families::every_template_is_derived_or_its_difference_listed`)
        assert_eq!((at(&d, &["tool_calls", "reader"]).as_str(), at(&d, &["tool_calls", "forced"]).as_str()), (Some("derived"), Some("grammar")));
        assert_eq!((at(&d, &["tool_calls", "row"]).as_str(), at(&d, &["tool_calls", "refused"])), (Some("derived"), &Value::Null));
        assert_eq!(at(&d, &["tool_calls", "strict"]).as_str(), Some("forced"));
        // (version 17: what the template writes around a tool's answer and around a tool of the list, found by rendering it with and without one)
        let pair =
            |k: &str| (at(&d, &["tool_calls", k, "open"]).as_str().map(str::to_string), at(&d, &["tool_calls", k, "close"]).as_str().map(str::to_string));
        assert_eq!(pair("result_marks"), (Some("<tool_response>".to_string()), Some("</tool_response>".to_string())));
        assert_eq!(pair("list_marks"), (Some("<tools>".to_string()), Some("</tools>".to_string())));
        assert!(strs(at(&d, &["reply_forms"])).contains(&"json_schema") && strs(at(&d, &["reply_forms"])).contains(&"regex"));
        // (#577, version 7: how the weights were read and held; a made-up server loaded none, and says the mode with nothing locked by it)
        let load = at(&d, &["load"]);
        assert!(at(load, &["mode"]).as_str().is_some_and(|m| crate::load_mode::Mode::parse(m).is_some()), "{load:?}");
        for k in ["uncached", "lock", "locked_bytes", "lock_refused_bytes", "pinned_bytes", "host_weights_bytes", "lock_limit", "warnings", "parts"] {
            assert!(!matches!(at(load, &[k]), Value::Null), "load.{k}: {load:?}");
        }
        // a client's own render of the template the info gave is the server's rendered prompt
        let messages = [crate::chat::Message::new("system", "Be brief."), crate::chat::Message::new("user", "Name a color.")];
        let own = Chat::from_template(at(t, &["text"]).as_str().unwrap()).unwrap().render(&messages, true, None).unwrap();
        let body = r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Name a color."}]}"#;
        assert_eq!(at(&post_k(addr, "/tokenize", body), &["prompt"]).as_str(), Some(own.as_str()));
        // llama.cpp's shape
        assert_eq!(ask(addr, "GET", "/props", &[("Host", "x")]).0, 401);
        assert_eq!(ask(addr, "POST", "/props", &[("Host", "x"), ("Authorization", "Bearer k"), ("Content-Length", "0")]).0, 405);
        let p = whole_get(addr, "/props");
        assert_eq!(
            (f64_of(at(&p, &["default_generation_settings", "n_ctx"])), f64_of(at(&p, &["default_generation_settings", "params", "temperature"]))),
            (window as f64, 1.0)
        );
        assert_eq!(
            (at(&p, &["chat_template"]).as_str(), f64_of(at(&p, &["total_slots"])), at(&p, &["model_alias"]).as_str()),
            (Some(template.as_str()), 2.0, Some("fake"))
        );
        let caps = at(&p, &["chat_template_caps"]);
        assert_eq!(
            (at(caps, &["supports_tools"]), at(caps, &["supports_system_role"]), at(&p, &["modalities", "vision"])),
            (&Value::Bool(true), &Value::Bool(true), &Value::Bool(false))
        );
        assert!(at(&p, &["build_info"]).as_str().unwrap().contains(env!("CARGO_PKG_VERSION")));
        // Ollama's: the same capabilities, the defaults as its parameters, the template's text as a GGUF's metadata has it
        let show = post_k(addr, "/api/show", r#"{"model":"fake"}"#);
        assert_eq!(strs(at(&show, &["capabilities"])), strs(at(&d, &["capabilities"])));
        assert_eq!(at(&show, &["model_info", "tokenizer.chat_template"]).as_str(), Some(template.as_str()));
        let params = at(&show, &["parameters"]).as_str().unwrap();
        assert!(params.contains(&format!("{:<30} {window}", "num_ctx")) && params.contains(&format!("{:<30} 1", "temperature")), "{params}");
    }

    /// What a template does with `enable_thinking`, by the templates recorded from the families' releases.
    #[test]
    fn a_template_says_whether_it_thinks_unasked() {
        let of = |t: &str| thinking_switch(&Chat::from_template(t).unwrap());
        for (template, want) in [
            (include_str!("../tests/fixtures/chat_gemma4_tools.jinja"), Some("off")),
            (include_str!("../tests/fixtures/chat_qwen35_tools.jinja"), Some("off")),
            (include_str!("../tests/fixtures/chat_minicpm_v.jinja"), Some("off")),
            (include_str!("../tests/fixtures/chat_qwen38_tools.jinja"), Some("on")),
            (include_str!("../tests/fixtures/chat_lfm3_vl.jinja"), Some("on")),
            (include_str!("../tests/fixtures/chat_minicpm5.jinja"), Some("model")),
            (include_str!("../tests/fixtures/chat_mellum2.jinja"), None),
            ("{% for m in messages %}{{ m.content }}{% endfor %}", None),
        ] {
            assert_eq!(of(template), want, "{}", &template[..60.min(template.len())]);
        }
    }

    /// #574: a model with no thinking and no tools says so, in the info, in `/props` and in `/api/show` alike; so does one whose template refuses a system message,
    /// and one with no template at all.
    #[test]
    fn a_model_with_no_tools_or_no_thinking_says_so() {
        const PLAIN: &str = "{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system message') }}{% endif %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:";
        let addr = serve_described(Some(PLAIN));
        let d = whole_get(addr, "/v1/glyd/info");
        let t = at(&d, &["chat_template"]);
        assert_eq!((at(t, &["tools"]), at(t, &["thinking"]), at(t, &["system_role"])), (&Value::Bool(false), &Value::Bool(false), &Value::Bool(false)));
        assert_eq!(strs(at(&d, &["capabilities"])), ["completion"]);
        assert_eq!((at(&d, &["tool_calls", "reader"]), at(&d, &["tool_calls", "forced"])), (&Value::Null, &Value::Null));
        assert_eq!((at(&d, &["tool_calls", "result_marks"]), at(&d, &["tool_calls", "list_marks"])), (&Value::Null, &Value::Null));
        let show = post_k(addr, "/api/show", r#"{"model":"fake"}"#);
        assert_eq!(strs(at(&show, &["capabilities"])), ["completion"]);
        let caps = whole_get(addr, "/props");
        let caps = at(&caps, &["chat_template_caps"]);
        assert_eq!(
            (at(caps, &["supports_tools"]), at(caps, &["supports_tool_calls"]), at(caps, &["supports_system_role"])),
            (&Value::Bool(false), &Value::Bool(false), &Value::Bool(false))
        );
        // tools and no thinking, thinking and no tools: each says its own (the tools' template writes its calls as `<call>` and a JSON object, a markup it has no row for, so
        // its row is derived from it)
        for (template, want) in [
            (
                "{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}{{ m.content }}{% for c in m.tool_calls or [] %}<call>{{ c.function | tojson }}</call>{% endfor %}{% endfor %}",
                vec!["completion", "tools"],
            ),
            ("{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}", vec!["completion", "thinking"]),
        ] {
            let addr = serve_described(Some(template));
            let d = whole_get(addr, "/v1/glyd/info");
            assert_eq!(strs(at(&d, &["capabilities"])), want);
            assert_eq!(strs(at(&post_k(addr, "/api/show", r#"{"model":"fake"}"#), &["capabilities"])), want);
            let t = at(&d, &["chat_template"]);
            assert_eq!((at(t, &["tools"]), at(t, &["thinking"])), (&Value::Bool(want.contains(&"tools")), &Value::Bool(want.contains(&"thinking"))));
            if want.contains(&"tools") {
                assert_eq!((at(&d, &["tool_calls", "reader"]).as_str(), at(&d, &["tool_calls", "row"]).as_str()), (Some("derived"), Some("derived")));
            }
        }
        // a template that takes tools and writes no call: no tools, and why, and a request with tools refused with the reason
        let addr = serve_described(Some("{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"));
        let d = whole_get(addr, "/v1/glyd/info");
        assert_eq!(strs(at(&d, &["capabilities"])), ["completion"]);
        let why = at(&d, &["tool_calls", "refused"]).as_str().unwrap().to_string();
        assert!(why.contains("writes no tool call") && at(&d, &["tool_calls", "reader"]) == &Value::Null, "{why}");
        let (status, r) =
            ask_k(addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"f"}}]}"#);
        assert_eq!((status, at(&json::parse(&r).unwrap(), &["error", "message"]).as_str()), (400, Some(why.as_str())), "{r}");
        // no template: none to say, and no chat ability beyond the plain lines
        let addr = serve_described(None);
        let d = whole_get(addr, "/v1/glyd/info");
        assert_eq!((at(&d, &["chat_template"]), strs(at(&d, &["capabilities"]))), (&Value::Null, vec!["completion"]));
        let p = whole_get(addr, "/props");
        assert_eq!((at(&p, &["chat_template"]).as_str(), at(&p, &["bos_token"]).as_str()), (Some(""), Some("")));
        assert!(post_k(addr, "/api/show", r#"{"model":"fake"}"#).get("model_info").is_some_and(|m| m.get("tokenizer.chat_template").is_none()));
    }

    /// A template that writes what it is given: the turns' text, then `enable_thinking` (on, off or nothing where it is not given), `reasoning_effort`, `lang` and
    /// `thinking_budget` as they reach it.
    const SAYS: &str = "{% for m in messages %}{{ m.content }}{% endfor %}|think={% if enable_thinking is defined %}{{ 'on' if enable_thinking else 'off' }}{% endif %}|effort={{ reasoning_effort }}|lang={{ lang }}|budget={{ thinking_budget }}";

    /// What the operator of the #567 tests set: thinking off and `lang` by default, and a table that tells the template `high` for `xhigh`, gives `low` arguments
    /// of its own and leaves the other efforts as they are.
    fn operator_567() -> Operator {
        let kwargs = json::parse(r#"{"enable_thinking":false,"lang":"fr"}"#).unwrap();
        let map = json::parse(r#"{"xhigh":"high","low":{"enable_thinking":true,"thinking_budget":256}}"#).unwrap();
        Operator { template_kwargs: kwargs.as_object().unwrap().to_vec(), effort_map: map.as_object().unwrap().to_vec(), ..Operator::default() }
    }

    /// A made-up server (key `k`, described) with the chat template `chat` and what the operator set for it.
    fn serve_operator(chat: Option<Chat>, operator: Operator) -> std::net::SocketAddr {
        let rt = crate::runtime::context::Context::new();
        let (_, info) = described(None, 1.0, 64 * crate::kv::PAGE, "linnet");
        assert!(rt.info.set(info).is_ok());
        serve_fake_as(Fake::new(64, 32), chat, operator, 2, false, Some("k"), &[], rt)
    }

    /// #567: a default template argument applies to a request that does not set it, and a request that sets it wins, key by key; each `reasoning_effort` reaches the
    /// template as the operator's table says (another effort in its place, or arguments of its own; an effort the table does not list as it is); the request's own
    /// `chat_template_kwargs` go over the table's. Through the server: the prompt `/apply-template` answers is the one a chat with the same body runs.
    #[test]
    fn the_operators_defaults_and_effort_table_reach_the_template() {
        let addr = serve_operator(Some(Chat::from_template(SAYS).unwrap()), operator_567());
        let prompt = |extra: &str| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
            at(&post_k(addr, "/apply-template", &body), &["prompt"]).as_str().unwrap().to_string()
        };
        for (extra, want) in [
            // the defaults, for a request that sets nothing
            ("", "hi|think=off|effort=|lang=fr|budget="),
            // a request's own argument wins, and the other default still holds
            (r#","chat_template_kwargs":{"lang":"de"}"#, "hi|think=off|effort=|lang=de|budget="),
            (r#","chat_template_kwargs":{"enable_thinking":true}"#, "hi|think=on|effort=|lang=fr|budget="),
            // an effort the table rewrites, one it gives arguments, one it does not list, and none
            (r#","reasoning_effort":"xhigh""#, "hi|think=on|effort=high|lang=fr|budget="),
            (r#","reasoning_effort":"low""#, "hi|think=on|effort=|lang=fr|budget=256"),
            (r#","reasoning_effort":"medium""#, "hi|think=on|effort=medium|lang=fr|budget="),
            (r#","reasoning_effort":"none""#, "hi|think=off|effort=none|lang=fr|budget="),
            // the request's own arguments over the table's
            (r#","reasoning_effort":"low","chat_template_kwargs":{"thinking_budget":9,"enable_thinking":false}"#, "hi|think=off|effort=|lang=fr|budget=9"),
        ] {
            assert_eq!(prompt(extra), want, "{extra}");
        }
        // a chat runs with them (the usage counts the prompt the defaults made)
        let n = |extra: &str| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
            f64_of(at(&post_k(addr, "/tokenize", &body), &["count"]))
        };
        let reply = post_k(addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#);
        assert_eq!(f64_of(at(&reply, &["usage", "prompt_tokens"])), n(""));
        // a server whose operator set nothing gives the template nothing: the template's own defaults hold
        let plain = serve_operator(Some(Chat::from_template(SAYS).unwrap()), Operator::default());
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"xhigh"}"#;
        assert_eq!(at(&post_k(plain, "/apply-template", body), &["prompt"]).as_str(), Some("hi|think=on|effort=xhigh|lang=|budget="));
        assert_eq!(
            at(&post_k(plain, "/apply-template", r#"{"messages":[{"role":"user","content":"hi"}]}"#), &["prompt"]).as_str(),
            Some("hi|think=|effort=|lang=|budget=")
        );
    }

    /// #1005: Qwen4's template (its release's, recorded) takes the efforts xhigh, high and low and raises on any other. Each of OpenAI's efforts reaches it as the
    /// table made from the template says, with no flag: none and minimal as thinking off (the template's `off`), medium as high, max as xhigh, the others as they
    /// are; the operator's `--reasoning-effort-map` goes over the table effort by effort; /v1/glyd/info says the table requests are served with. A template that
    /// takes every effort (the made-up one of #567) has no table.
    #[test]
    fn qwen4s_template_is_given_the_nearest_effort_it_takes() {
        let qwen4 = || Chat::from_template(include_str!("../tests/fixtures/chat_qwen4.jinja")).unwrap();
        let table = |c: &Chat| json::to_compact(&Value::Object(c.effort_table().to_vec()));
        assert_eq!(table(&qwen4()), r#"{"none":{"enable_thinking":false},"minimal":{"enable_thinking":false},"medium":"high","max":"xhigh"}"#);
        assert_eq!(table(&Chat::from_template(SAYS).unwrap()), "{}");
        let said = |addr: std::net::SocketAddr, effort: &str| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"reasoning_effort":"{effort}"}}"#);
            let d = post_k(addr, "/apply-template", &body);
            let p = at(&d, &["prompt"]).as_str().unwrap_or_else(|| panic!("{effort}: {}", json::to_compact(&d))).to_string();
            let line = p.split('\n').nth(1).unwrap_or("").trim_end_matches("<|im_end|>").to_string();
            (line, !p.ends_with("<think></think>"))
        };
        let addr = serve_operator(Some(qwen4()), Operator::default());
        for (effort, want, thinks) in [
            ("none", "Reasoning effort is set to off.", false),
            ("minimal", "Reasoning effort is set to off.", false),
            ("low", "Reasoning effort is set to low.", true),
            ("medium", "Reasoning effort is set to high.", true),
            ("high", "Reasoning effort is set to high.", true),
            ("xhigh", "Reasoning effort is set to xhigh.", true),
            ("max", "Reasoning effort is set to xhigh.", true),
        ] {
            assert_eq!(said(addr, effort), (want.to_string(), thinks), "{effort}");
        }
        // a chat with each is answered (the release's template refused none, minimal, medium and max with a 400 before)
        for effort in EFFORTS {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":2,"reasoning_effort":"{effort}"}}"#);
            assert_eq!(at(&post_k(addr, "/v1/chat/completions", &body), &["object"]).as_str(), Some("chat.completion"), "{effort}");
        }
        let d = whole_get(addr, "/v1/glyd/info");
        assert_eq!(json::to_compact(at(&d, &["defaults", "reasoning_effort_map"])), table(&qwen4()));
        // the operator's table over the template's: medium as low; minimal is then still thinking off
        let op = Operator { effort_map: vec![("medium".to_string(), Value::from("low"))], ..Operator::default() };
        let addr = serve_operator(Some(qwen4()), op);
        assert_eq!(said(addr, "medium").0, "Reasoning effort is set to low.");
        assert_eq!(said(addr, "minimal").0, "Reasoning effort is set to off.");
        let d = whole_get(addr, "/v1/glyd/info");
        assert_eq!(
            json::to_compact(at(&d, &["defaults", "reasoning_effort_map"])),
            r#"{"medium":"low","none":{"enable_thinking":false},"minimal":{"enable_thinking":false},"max":"xhigh"}"#
        );
    }

    /// #567 and #574: a model with no chat template serves chat with the operator's file, and /v1/glyd/info says the template is the operator's and lists the
    /// operator's defaults; a server with the model's own template says `model` and empty defaults. The fingerprint is another when a default argument or the table
    /// changes, since they change replies.
    #[test]
    fn the_operators_template_and_defaults_are_said() {
        let dir = std::env::temp_dir().join(format!("glyd-operator-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("says.jinja");
        std::fs::write(&file, SAYS).unwrap();
        // (the model's directory has no template: none is loaded but the operator's)
        assert!(Chat::serving(&dir, None, None).unwrap().is_none());
        let chat = Chat::serving(&dir, None, Some(&file)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
        // without the file: the plain lines of a model with no template
        let none = serve_operator(None, Operator::default());
        assert_eq!(at(&post_k(none, "/apply-template", body), &["prompt"]).as_str(), Some("user: hi\nassistant:"));
        assert_eq!(at(&whole_get(none, "/v1/glyd/info"), &["chat_template"]), &Value::Null);
        // with it: the file's rendering, and a chat is answered
        let addr = serve_operator(chat, operator_567());
        assert_eq!(at(&post_k(addr, "/apply-template", body), &["prompt"]).as_str(), Some("hi|think=off|effort=|lang=fr|budget="));
        assert_eq!(at(&post_k(addr, "/v1/chat/completions", body), &["object"]).as_str(), Some("chat.completion"));
        let d = whole_get(addr, "/v1/glyd/info");
        assert!(f64_of(at(&d, &["info_version"])) >= 3.0, "the operator's defaults are said from version 3");
        assert_eq!((at(&d, &["chat_template", "source"]).as_str(), at(&d, &["chat_template", "text"]).as_str()), (Some("operator"), Some(SAYS)));
        assert_eq!(at(&d, &["defaults", "thinking"]), &Value::Bool(false));
        assert_eq!(json::to_compact(at(&d, &["defaults", "chat_template_kwargs"])), r#"{"enable_thinking":false,"lang":"fr"}"#);
        assert_eq!(json::to_compact(at(&d, &["defaults", "reasoning_effort_map"])), r#"{"xhigh":"high","low":{"enable_thinking":true,"thinking_budget":256}}"#);
        // the model's own template, nothing set: `model`, and the defaults empty
        let own = whole_get(serve_operator(Some(Chat::from_template(SAYS).unwrap()), Operator::default()), "/v1/glyd/info");
        assert_eq!((at(&own, &["chat_template", "source"]).as_str(), at(&own, &["defaults", "thinking"])), (Some("model"), &Value::Null));
        assert_eq!(
            (
                json::to_compact(at(&own, &["defaults", "chat_template_kwargs"])).as_str(),
                json::to_compact(at(&own, &["defaults", "reasoning_effort_map"])).as_str()
            ),
            ("{}", "{}")
        );
        // the fingerprint: another for another default argument, and for another table
        let (mut sh, info) = described(Some(SAYS), 1.0, 4096, "linnet");
        let base = fingerprint_of(&sh, Some(&info));
        sh.operator = Operator { template_kwargs: vec![("lang".to_string(), Value::from("fr"))], ..Operator::default() };
        let with_lang = fingerprint_of(&sh, Some(&info));
        sh.operator.template_kwargs[0].1 = Value::from("de");
        assert!(with_lang != base && fingerprint_of(&sh, Some(&info)) != with_lang, "a default argument");
        sh.operator = Operator { effort_map: vec![("xhigh".to_string(), Value::from("high"))], ..Operator::default() };
        assert_ne!(fingerprint_of(&sh, Some(&info)), base, "the effort table");
        sh.operator = Operator::default();
        assert_eq!(fingerprint_of(&sh, Some(&info)), base);
    }

    /// #566: the same settings given as flags, as environment variables or in the config file give the same /v1/glyd/info: each way is merged to the arguments
    /// `serve` reads (`config::resolve_with`), a server is made of them as `serve` makes it (the template file, the operator's defaults, the sampling defaults),
    /// and the three servers say the same template, defaults and fingerprint; a server with another setting says another.
    #[test]
    fn flags_the_environment_and_the_file_give_the_same_info() {
        use crate::args::Args;
        use crate::config::{resolve_with, File};
        let dir = std::env::temp_dir().join(format!("glyd-three-ways-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("says.jinja"), SAYS).unwrap();
        let template = dir.join("says.jinja").to_string_lossy().into_owned();
        let (kwargs, map) = (r#"{"lang":"fr"}"#, r#"{"xhigh":"high"}"#);
        let id = |n: &str| {
            let (rest, tag) = crate::levels::split_tag(n);
            (rest.to_string(), tag)
        };
        let none = |_: &str| None;
        let words = |w: &[&str]| Args::from(w.iter().map(|x| x.to_string()));
        let by_flag = words(&[
            "serve",
            "org/m:wren",
            "--chat-template",
            &template,
            "--chat-template-kwargs",
            kwargs,
            "--reasoning-effort-map",
            map,
            "--no-think",
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--top-k",
            "40",
            "--context",
            "4096",
            "--users",
            "2",
        ]);
        let vars: Vec<(&str, String)> = vec![
            ("GLYD_CHAT_TEMPLATE", template.clone()),
            ("GLYD_CHAT_TEMPLATE_KWARGS", kwargs.to_string()),
            ("GLYD_REASONING_EFFORT_MAP", map.to_string()),
            ("GLYD_NO_THINK", "1".to_string()),
            ("GLYD_TEMPERATURE", "0.7".to_string()),
            ("GLYD_TOP_P", "0.9".to_string()),
            ("GLYD_TOP_K", "40".to_string()),
            ("GLYD_CONTEXT", "4096".to_string()),
            ("GLYD_USERS", "2".to_string()),
        ];
        let env = move |k: &str| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone());
        let text = "[model.\"org/m\"]\nlevel = \"wren\"\nchat_template = \"says.jinja\"\nchat_template_kwargs = { lang = \"fr\" }\nreasoning_effort_map = { xhigh = \"high\" }\n\
                    no_think = true\ntemperature = 0.7\ntop_p = 0.9\ntop_k = 40\ncontext = 4096\nusers = 2\n";
        let file = File::parse(text, &dir.join("config.toml")).unwrap();
        let three = [
            resolve_with(&by_flag, File::default(), &none, &id),
            resolve_with(&words(&["serve", "org/m:wren"]), File::default(), &env, &id),
            resolve_with(&words(&["serve", "org/m"]), file, &none, &id),
        ]
        .map(|r| r.ok().unwrap().args);
        // a server of the arguments, as `serve` makes it once the model is loaded
        let info_of = |a: &Args| {
            let mut defaults = Params { temperature: 1.0, ..Params::default() };
            assert!(crate::cli::sampling_defaults(a, &mut defaults).is_ok());
            let rt = crate::runtime::context::Context::new();
            let window: usize = a.either("context", "ctx", 0).unwrap();
            let (_, info) = described(None, 1.0, window, "wren");
            assert!(rt.info.set(Info { concurrency: a.num("users", 4).unwrap(), ..info }).is_ok());
            let shared = Arc::new(Shared {
                tok: crate::tok::tests::toy(&["hi"]),
                chat: Chat::serving(&dir, None, crate::cli::template_file(a)).unwrap(),
                name: a.pos[1].clone(),
                defaults,
                window,
                vocab: 2048,
                operator: crate::cli::operator_of(a).ok().unwrap(),
                refused: &[],
                rt: rt.clone(),
            });
            describe(&shared);
            let (tx, rx) = std::sync::mpsc::channel();
            let addr = listen_in(
                "127.0.0.1:0",
                &shared.name,
                window,
                Some("k".to_string()),
                false,
                tx.clone(),
                Arc::new(AtomicBool::new(false)),
                crate::ops::Life::global(),
                rt,
            )
            .unwrap();
            std::thread::spawn(move || work_with(&mut Sched::new(Fake::new(8, 32), 2), shared, &rx, &tx));
            let d = whole_get(addr, "/v1/glyd/info");
            let said: Vec<String> =
                ["chat_template", "defaults", "limits", "capabilities", "system_fingerprint"].iter().map(|k| json::to_compact(at(&d, &[k]))).collect();
            (said, at(&whole_get(addr, "/v1/models"), &["data", "0", "id"]).as_str().unwrap().to_string())
        };
        let (flag, env, file) = (info_of(&three[0]), info_of(&three[1]), info_of(&three[2]));
        assert_eq!((&env, &file), (&flag, &flag));
        assert_eq!(flag.1, "org/m:wren");
        let d = json::parse(&flag.0[1]).unwrap();
        assert_eq!(
            (
                f64_of(at(&d, &["temperature"])),
                f64_of(at(&d, &["top_p"])),
                f64_of(at(&d, &["top_k"])),
                at(&d, &["thinking"]),
                json::to_compact(at(&d, &["chat_template_kwargs"])).as_str()
            ),
            (0.7, 0.9, 40.0, &Value::Bool(false), r#"{"lang":"fr","enable_thinking":false}"#)
        );
        assert!(
            flag.0[0].contains("\"source\":\"operator\"") && flag.0[2].contains("\"context_tokens\":4096") && flag.0[2].contains("\"concurrency\":2"),
            "{:?}",
            flag.0
        );
        // (and another setting, another answer)
        let other =
            resolve_with(&words(&["serve", "org/m:wren", "--top-k", "20"]), File::default(), &env_of(&[("GLYD_CONTEXT", "4096")]), &id).ok().unwrap().args;
        assert_ne!(info_of(&other).0, flag.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An environment of the variables given, for `config::resolve_with`.
    fn env_of(vars: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        let vars = vars.to_vec();
        move |k: &str| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    /// The thinking of the #570 tests' made-up model: thirty characters, a token each.
    #[cfg(feature = "dev")]
    const THOUGHT: &str = "abcdefghijklmnopqrstuvwxyz0123";

    /// A server on a made-up model with a character-level tokenizer (`<think>` and `</think>` tokens of their own) and `template`: it writes `reply` after any
    /// prompt, and once its thinking is closed it writes `Yes.` and ends, as a model that goes on to its answer does. With the key `k`; the operator's default
    /// budget is `budget`.
    #[cfg(feature = "dev")]
    fn serve_thinker(tag: &str, template: &str, reply: &str, budget: Option<usize>) -> std::net::SocketAddr {
        serve_family(tag, template, &[], reply, ("</think>", "Yes."), budget)
    }

    /// #573: a streamed reply that asks (`return_progress`, llama.cpp's field) says how far its long prompt is read before its first words: chunks of no choices
    /// with `prompt_progress` rising to the prompt's tokens, and on a second ask the tokens found in the cache counted at once. A stream that does not ask has none
    /// of them, and the same words. The Anthropic stream says it as an event of its own, Ollama's as a line with no words.
    #[cfg(feature = "dev")]
    #[test]
    fn a_stream_says_how_far_its_prompt_is_read() {
        let addr = serve_fake_in(Fake::new(64, 32), None, 2, false, Some("k"), &[], crate::runtime::context::Context::new());
        let long = |w: &str| format!(r#"[{{"role":"user","content":"{}"}}]"#, format!("{w} ").repeat(150));
        let body = |w: &str, extra: &str| format!(r#"{{"messages":{},"max_tokens":4,"temperature":0,"stream":true{extra}}}"#, long(w));
        let told = |stream: &str| -> Vec<(u64, u64, u64)> {
            stream
                .lines()
                .filter_map(|l| l.strip_prefix("data: ").or(Some(l)))
                .filter_map(|d| json::parse(d).ok())
                .filter_map(|v| {
                    let p = v.get("prompt_progress")?.clone();
                    Some((f64_of(at(&p, &["processed"])) as u64, f64_of(at(&p, &["total"])) as u64, f64_of(at(&p, &["cache"])) as u64))
                })
                .collect()
        };
        let (st, asked) = ask_k(addr, "/v1/chat/completions", &body("one", r#","return_progress":true"#));
        let first = told(&asked);
        assert!(st == 200 && first.len() >= 3, "{asked}");
        assert!(first.windows(2).all(|w| w[0].0 < w[1].0) && first.iter().all(|x| x.1 == first[0].1 && x.2 == 0), "{first:?}");
        assert_eq!(first.last().map(|x| x.0), Some(first[0].1), "{first:?}");
        assert!(asked.rfind("prompt_progress") < asked.find("\"content\":\" w"), "the progress before the first words: {asked}");
        let (_, plain) = ask_k(addr, "/v1/chat/completions", &body("one", ""));
        assert!(!plain.contains("prompt_progress") && put_together(&plain).1 == put_together(&asked).1, "{plain}");
        let again = told(&ask_k(addr, "/v1/chat/completions", &body("one", r#","return_progress":true"#)).1);
        assert!(again[0].0 == again[0].2 && again[0].2 > 0 && again.last().map(|x| x.0) == Some(first[0].1), "{again:?}");
        // the Anthropic stream's event, and Ollama's line
        let (_, msgs) =
            ask_k(addr, "/v1/messages", &format!(r#"{{"model":"fake","max_tokens":4,"stream":true,"return_progress":true,"messages":{}}}"#, long("two")));
        assert!(msgs.contains("event: prompt_progress") && told(&msgs).last().is_some_and(|x| x.0 == x.1), "{msgs}");
        let (_, lines) = ask_k(addr, "/api/chat", &format!(r#"{{"model":"fake","stream":true,"return_progress":true,"messages":{}}}"#, long("three")));
        assert!(told(&lines).last().is_some_and(|x| x.0 == x.1) && lines.contains("\"done\":false"), "{lines}");
        // (asked where nothing is streamed: nothing to say it in)
        let (st, whole) = ask_k(addr, "/v1/chat/completions", &body("one", r#","return_progress":true"#).replace("\"stream\":true", "\"stream\":false"));
        assert!(st == 200 && !whole.contains("prompt_progress"), "{whole}");
    }

    /// #572: llama.cpp's `grammar`, in GBNF, holds a reply: the made-up model would say something else, and the reply is what the grammar allows; vLLM's
    /// `guided_grammar` written in GBNF is read as GBNF; a GBNF that does not read is refused with its line.
    #[cfg(feature = "dev")]
    #[test]
    fn a_gbnf_grammar_holds_the_reply() {
        let addr = serve_thinker("gbnf", &qwen3_template(), "hello there", None);
        let body = |field: &str| {
            format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":40,"temperature":0,"chat_template_kwargs":{{"enable_thinking":false}},{field}}}"#
            )
        };
        for field in [r#""grammar":"root ::= (\"yes\" | \"no\") \"!\"""#, r#""guided_grammar":"root ::= (\"yes\" | \"no\") \"!\"""#] {
            let d = post_k(addr, "/v1/chat/completions", &body(field));
            let content = at(&d, &["choices", "0", "message", "content"]).as_str().unwrap_or("").to_string();
            assert!(content == "yes!" || content == "no!", "{field}: {content:?}");
        }
        let (st, said) = ask_k(addr, "/v1/chat/completions", &body(r#""grammar":"root ::= \"a\"\nnext ::= gone""#));
        assert!(st == 400 && said.contains("GBNF line 2: the rule gone is used but not written"), "{said}");
    }

    /// `serve_thinker` for a family's own markup: `marks` are tokens of their own beside `<think>` and `</think>`, and once the reply holds the last token of
    /// `close` the model writes `answer` and ends.
    #[cfg(feature = "dev")]
    fn serve_family(tag: &str, template: &str, marks: &[&str], reply: &str, (close, answer): (&str, &str), budget: Option<usize>) -> std::net::SocketAddr {
        let dir = std::env::temp_dir().join(format!("glyd-tokens-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        crate::logits::write_serving_files_with(&dir, template, marks).unwrap();
        let (tok, chat) = (Tok::load(&dir).unwrap(), Chat::load(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        let mut f = Fake::new(64, 32);
        f.script = Some(tok.encode_with(reply, false).unwrap());
        f.answer = Some((*tok.encode_with(close, false).unwrap().last().unwrap(), tok.encode_with(answer, false).unwrap()));
        let rt = crate::runtime::context::Context::new();
        let (_, info) = described(None, 1.0, f.window(), "linnet");
        assert!(rt.info.set(info).is_ok());
        serve_step_as(f, 2, tok, chat, Operator { reasoning_budget: budget, ..Operator::default() }, Some("k"), rt)
    }

    /// #570: for each family with reasoning, by its own chat template and its own marks, the thinking is never longer than the budget and the closing mark, and
    /// the answer follows the forced close and is well formed: the reply read back through the family's reader has the thinking cut where the budget says and the
    /// answer whole. The think-tag families (Qwen3, Qwen3.5, Qwen3.8, Nemotron 3, GLM-5.3, DeepSeek-V4), Kimi-K3's think channel, Gemma 4's thought channel and
    /// Muse's message to itself. Without a budget each reply is the model's own.
    #[cfg(feature = "dev")]
    #[test]
    fn every_family_with_reasoning_is_held_to_its_budget() {
        let tags = |template: String| {
            // (the prompt opens the thinking, or the model does: the made-up model writes the mark where the prompt has not)
            let chat = Chat::from_template(&template).unwrap();
            let opened = chat.render(&[crate::chat::Message::new("user", "hi")], true, Some(true)).unwrap().trim_end().ends_with("<think>");
            (
                template,
                vec![],
                format!("{}{THOUGHT}</think>never said", if opened { "" } else { "<think>" }),
                "</think>",
                "Yes.".to_string(),
                10,
                if opened { 0 } else { 1 },
            )
        };
        let families: Vec<(&str, (String, Vec<&str>, String, &str, String, usize, usize))> = vec![
            ("qwen3", tags(qwen3_template())),
            ("qwen35", tags(qwen35_template().to_string())),
            ("qwen38", tags(include_str!("../tests/fixtures/chat_qwen38_tools.jinja").to_string())),
            ("nemotron3", tags(include_str!("../tests/fixtures/chat_nemotron3_tools.jinja").to_string())),
            ("glm53", tags(include_str!("../tests/fixtures/chat_glm53_tools.jinja").to_string())),
            ("dsv4", tags(crate::chat::DSV4_CHAT.to_string())),
            // Kimi-K3: the prompt leaves the think channel open; the mark is three of its tags' tokens and a word between them
            (
                "kimi",
                (
                    crate::chat::KIMI_CHAT.to_string(),
                    vec!["<|open|>", "<|sep|>", "<|close|>", "<|end_of_msg|>"],
                    format!("{THOUGHT}<|close|>think<|sep|>never said"),
                    "<|close|>think<|sep|>",
                    "<|open|>response<|sep|>Yes.<|close|>response<|sep|><|close|>message<|sep|>".to_string(),
                    10,
                    0,
                ),
            ),
            // Gemma 4: the model opens the thought channel, whose name is the thinking's first tokens (eight of the budget's ten)
            (
                "gemma4",
                (
                    gemma_template().to_string(),
                    vec!["<|channel>", "<channel|>"],
                    format!("<|channel>thought\n{THOUGHT}<channel|>never said"),
                    "<channel|>",
                    "Yes.".to_string(),
                    2,
                    1,
                ),
            ),
            // Muse: a message to itself, ended as any message; the answer is a message to the user
            (
                "muse",
                (
                    muse_template().to_string(),
                    vec!["<|message|>", "<|eom|>", "<|eot|>", "<|start|>"],
                    format!(" to=self<|message|>{THOUGHT}<|eom|>never said"),
                    "<|eom|>",
                    "<|start|>assistant to=user<|message|>Yes.".to_string(),
                    10,
                    5,
                ),
            ),
        ];
        for (name, (template, marks, reply, close, answer, shown, open)) in families {
            let addr = serve_family(&format!("family-{name}"), &template, &marks, &reply, (close, &answer), None);
            let chat = |extra: &str| {
                // (the made-up tokenizer's marks are special tokens, which Kimi-K3's own tags are not: kept in the text for the family's reader, as its real ones are)
                let body = format!(
                    r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":200,"temperature":0,"skip_special_tokens":false,"chat_template_kwargs":{{"enable_thinking":true}}{extra}}}"#
                );
                let d = post_k(addr, "/v1/chat/completions", &body);
                let m = at(&d, &["choices", "0", "message"]);
                (
                    m.get("reasoning_content").and_then(Value::as_str).unwrap_or("").trim().to_string(),
                    m.get("content").and_then(Value::as_str).unwrap_or("").to_string(),
                    at(&d, &["choices", "0", "finish_reason"]).as_str().unwrap().to_string(),
                    f64_of(at(&d, &["usage", "completion_tokens_details", "reasoning_tokens"])) as usize,
                )
            };
            let own = chat("");
            assert_eq!((own.0.as_str(), own.1.as_str(), own.2.as_str()), (THOUGHT, "Yes.", "stop"), "{name}: the model's own reply");
            let (thinking, content, finish, counted) = chat(r#","thinking_token_budget":10"#);
            assert_eq!((thinking.as_str(), content.as_str(), finish.as_str()), (&THOUGHT[..shown], "Yes.", "stop"), "{name}: a budget of ten");
            // (the count is the thinking's with its marks: never more than the budget and the two marks)
            let closing = marks.iter().chain(&["</think>"]).fold(close.to_string(), |c, m| c.replace(m, "\u{1}")).chars().count();
            assert_eq!(counted, open + 10 + closing, "{name}: the opening mark where the model wrote it, ten tokens, the closing mark");
            assert_eq!(chat(r#","thinking_token_budget":4096"#), own, "{name}: a budget the thinking is within");
        }
    }

    /// #570: a budget bounds the thinking, through the server. On a model that thinks for thirty tokens: with `thinking_token_budget` 10 (vLLM's field, or either of
    /// llama.cpp's) the reply's thinking is its first ten tokens, the closing mark follows and the answer after it, well formed and ended by the model; the usage
    /// counts the thinking's tokens with its marks. Whole and streamed alike, where the model opens its thinking itself (Qwen3's template) and where the prompt
    /// opens it (Qwen3.8's). Without a budget, or with one the thinking is within, the reply is the model's own. The server's default (`--reasoning-budget`) holds
    /// for a request that names none, and -1 lifts it. The Anthropic API's `thinking.budget_tokens` and the Responses API set and count the same.
    #[cfg(feature = "dev")]
    #[test]
    fn a_budget_bounds_the_thinking_through_the_api() {
        let q38 = include_str!("../tests/fixtures/chat_qwen38_tools.jinja");
        // (the tokens of the thinking's marks in a reply: the opening one where the model writes it, and the closing one)
        for (name, template, reply, marks) in [
            ("q3", qwen3_template(), format!("<think>{THOUGHT}</think>never said"), 2.0),
            ("q38", q38.to_string(), format!("{THOUGHT}</think>never said"), 1.0),
        ] {
            let addr = serve_thinker(&format!("budget-{name}"), &template, &reply, None);
            let chat = |extra: &str| {
                post_k(addr, "/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":200,"temperature":0{extra}}}"#))
            };
            let said = |d: &Value| {
                let m = at(d, &["choices", "0", "message"]);
                (
                    m.get("reasoning_content").and_then(Value::as_str).unwrap_or("").to_string(),
                    m.get("content").and_then(Value::as_str).unwrap_or("").to_string(),
                    at(d, &["choices", "0", "finish_reason"]).as_str().unwrap().to_string(),
                    f64_of(at(d, &["usage", "completion_tokens"])),
                    f64_of(at(d, &["usage", "completion_tokens_details", "reasoning_tokens"])),
                )
            };
            // the model's own reply: thirty tokens of thinking, the answer, the end token
            let own = said(&chat(""));
            assert_eq!(own, (THOUGHT.to_string(), "Yes.".to_string(), "stop".to_string(), 30.0 + marks + 5.0, 30.0 + marks), "{name}");
            for within in
                [r#","thinking_token_budget":30"#, r#","thinking_token_budget":4096"#, r#","thinking_token_budget":-1"#, r#","thinking_token_budget":null"#]
            {
                assert_eq!(said(&chat(within)), own, "{name} {within}");
            }
            // a budget of ten: ten tokens of thinking, the mark, the answer
            let bounded = (THOUGHT[..10].to_string(), "Yes.".to_string(), "stop".to_string(), 10.0 + marks + 5.0, 10.0 + marks);
            for field in ["thinking_token_budget", "reasoning_budget_tokens", "thinking_budget_tokens"] {
                assert_eq!(said(&chat(&format!(",\"{field}\":10"))), bounded, "{name} {field}");
            }
            assert_eq!(said(&chat(r#","thinking_token_budget":1"#)).0, "a", "{name}");
            // streamed: the same thinking and answer, and the usage's count in its chunk
            let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":200,"temperature":0,"stream":true,"stream_options":{"include_usage":true},"thinking_token_budget":10}"#;
            let (st, stream) = ask_k(addr, "/v1/chat/completions", body);
            let (think, content, _, finishes, tokens) = put_together(&stream);
            assert_eq!(
                (st, think.as_str(), content.as_str(), finishes, tokens),
                (200, &THOUGHT[..10], "Yes.", vec!["stop".to_string()], Some(bounded.3)),
                "{name}: {stream}"
            );
            assert!(stream.contains(&format!("\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}", bounded.4)), "{name}: {stream}");
            // no thinking: the template is told so (the prompt closes it, or does not open it), unless the request's own arguments keep it on, and then it is
            // closed at once: no thinking in the reply, the answer alone
            let prompt = |extra: &str| {
                let d = post_k(addr, "/apply-template", &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#));
                at(&d, &["prompt"]).as_str().unwrap().to_string()
            };
            assert_eq!(prompt(r#","thinking_token_budget":0"#), prompt(r#","chat_template_kwargs":{"enable_thinking":false}"#), "{name}");
            let kept = r#","thinking_token_budget":0,"chat_template_kwargs":{"enable_thinking":true}"#;
            assert_eq!(prompt(kept), prompt(""), "{name}");
            let d = said(&chat(kept));
            assert_eq!((d.0.as_str(), d.1.as_str(), d.2.as_str(), d.3, d.4), ("", "Yes.", "stop", marks + 5.0, marks), "{name}");
            // the Anthropic API's budget, and the Responses API's count
            let m = post_k(
                addr,
                "/v1/messages",
                r#"{"max_tokens":200,"temperature":0,"thinking":{"type":"enabled","budget_tokens":10},"messages":[{"role":"user","content":"hi"}]}"#,
            );
            assert_eq!(
                (at(&m, &["content", "0", "thinking"]).as_str(), at(&m, &["content", "1", "text"]).as_str()),
                (Some(&THOUGHT[..10]), Some("Yes.")),
                "{name}: {m:?}"
            );
            let r = post_k(addr, "/v1/responses", r#"{"input":"hi","max_output_tokens":200,"temperature":0,"thinking_token_budget":10}"#);
            assert_eq!(f64_of(at(&r, &["usage", "output_tokens_details", "reasoning_tokens"])), bounded.4, "{name}: {r:?}");
            // what is not a budget is said
            for bad in ["-2", "1.5", "\"ten\"", "true"] {
                let (st, body) =
                    ask_k(addr, "/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"thinking_token_budget":{bad}}}"#));
                assert!(st == 400 && body.contains("`thinking_token_budget` must be a non-negative integer or -1 for unlimited."), "{name} {bad}: {body}");
            }
            // the server's default: for a request that names no budget; a request's own goes over it, and -1 lifts it
            let limited = serve_thinker(&format!("default-{name}"), &template, &reply, Some(10));
            let chat = |extra: &str| {
                post_k(
                    limited,
                    "/v1/chat/completions",
                    &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":200,"temperature":0{extra}}}"#),
                )
            };
            assert_eq!((said(&chat("")), said(&chat(r#","thinking_token_budget":-1"#))), (bounded.clone(), own.clone()), "{name}");
            assert_eq!(said(&chat(r#","thinking_token_budget":3"#)).0, &THOUGHT[..3], "{name}");
            let info = whole_get(limited, "/v1/glyd/info");
            assert_eq!(
                (f64_of(at(&info, &["defaults", "reasoning_budget"])), at(&whole_get(addr, "/v1/glyd/info"), &["defaults", "reasoning_budget"])),
                (10.0, &Value::Null)
            );
            assert!(
                strs(at(&info, &["fields", "read"])).contains(&"thinking_token_budget")
                    && !strs(at(&info, &["fields", "refused"])).contains(&"thinking_token_budget")
            );
            assert_ne!(
                at(&info, &["system_fingerprint"]),
                at(&whole_get(addr, "/v1/glyd/info"), &["system_fingerprint"]),
                "{name}: the default budget changes replies"
            );
        }
    }

    /// #568: the JSON schema of the grammar tests below, and the answer the made-up model writes once its thinking is closed, which the schema holds.
    #[cfg(feature = "dev")]
    const SCHEMA: &str = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#;
    #[cfg(feature = "dev")]
    const ANSWER: &str = r#"{"a":1}"#;

    /// #568: for each family with reasoning, a reply held to a JSON schema with thinking on. Where the family's answer follows its closing mark (the think-tag
    /// families: Qwen3, Qwen3.5, Qwen3.8, Nemotron 3, GLM-5.3, DeepSeek-V4) the prompt opens the thinking (Qwen3's template does not: the prompt opens it as the
    /// model would), the model thinks with no mask, and the grammar holds from the token after the mark: the reply has the thinking and an answer valid against the
    /// schema, whole and streamed; a budget bounds the wait, as it bounds any thinking. With thinking off the prompt is the one of before, the thinking closed in
    /// it. Kimi-K3, Gemma 4 and Muse, whose replies are turns of a markup of their own: `a_grammar_waits_for_the_thinking_of_a_family_with_turns_of_its_own`.
    #[cfg(feature = "dev")]
    #[test]
    fn a_grammar_waits_for_the_thinking_to_close() {
        let tags = |name: &'static str, template: String| (name, template, Vec::<&str>::new(), format!("{THOUGHT}</think>never said"), "</think>");
        for (name, template, marks, reply, close) in [
            tags("qwen3", qwen3_template()),
            tags("qwen35", qwen35_template().to_string()),
            tags("qwen38", include_str!("../tests/fixtures/chat_qwen38_tools.jinja").to_string()),
            tags("nemotron3", include_str!("../tests/fixtures/chat_nemotron3_tools.jinja").to_string()),
            tags("glm53", include_str!("../tests/fixtures/chat_glm53_tools.jinja").to_string()),
            tags("dsv4", crate::chat::DSV4_CHAT.to_string()),
        ] {
            let addr = serve_family_ending(&format!("gate-{name}"), &template, &marks, &reply, (close, ANSWER));
            let body = |extra: &str| {
                format!(
                    r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":200,"temperature":0,"response_format":{{"type":"json_schema","json_schema":{{"name":"r","schema":{SCHEMA}}}}}{extra}}}"#
                )
            };
            let on = r#","chat_template_kwargs":{"enable_thinking":true}"#;
            let said = |d: &Value| {
                let m = at(d, &["choices", "0", "message"]);
                (
                    m.get("reasoning_content").and_then(Value::as_str).unwrap_or("").trim().to_string(),
                    m.get("content").and_then(Value::as_str).unwrap_or("").to_string(),
                )
            };
            assert_eq!(said(&post_k(addr, "/v1/chat/completions", &body(on))), (THOUGHT.to_string(), ANSWER.to_string()), "{name}");
            let (st, stream) = ask_k(addr, "/v1/chat/completions", &body(&format!(r#"{on},"stream":true"#)));
            let (think, content, ..) = put_together(&stream);
            assert_eq!((st, think.trim(), content.as_str()), (200, THOUGHT, ANSWER), "{name}: {stream}");
            assert_eq!(
                said(&post_k(addr, "/v1/chat/completions", &body(&format!(r#"{on},"thinking_token_budget":10"#)))),
                (THOUGHT[..10].to_string(), ANSWER.to_string()),
                "{name}"
            );
            // thinking off: the thinking closed in the prompt, as before
            let prompt = |extra: &str| at(&post_k(addr, "/apply-template", &body(extra)), &["prompt"]).as_str().unwrap().to_string();
            let off = prompt(r#","chat_template_kwargs":{"enable_thinking":false}"#);
            assert!(prompt(on).trim_end().ends_with("<think>") && !off.trim_end().ends_with("<think>"), "{name}: {off}");
        }
    }

    /// #568 for the families whose replies are turns of a markup of their own: Kimi-K3 (its think channel, then a response channel the answer is in), Gemma 4 (its
    /// thought channel, which its template leaves to the model to open) and Muse (a message to itself, then a message to the user). A reply held to a JSON schema
    /// with thinking on thinks first, with no mask, and the grammar holds from the token after the family's closing mark and what the family writes between that mark
    /// and its answer (Kimi-K3's `<|open|>response<|sep|>`, Muse's `<|start|>assistant to=user<|message|>`), which the server puts there whether the model would
    /// have written it or not: the reply has the thinking and an answer valid against the schema, whole and streamed, and a budget bounds the wait. Gemma 4's and
    /// Muse's prompts open the thinking as the model would (Gemma 4's as its own template does after a tool's answer); Kimi-K3's template opens it. Kimi-K3 and
    /// Muse think unless told not to, Gemma 4 where it is asked to. With thinking off each prompt is the one it was before, the grammar from the first token.
    #[cfg(feature = "dev")]
    #[test]
    fn a_grammar_waits_for_the_thinking_of_a_family_with_turns_of_its_own() {
        use crate::reader::{GEMMA_THINK, MUSE_THINK};
        let families: [(&str, String, Vec<&str>, &str, &str, &str, &str, bool); 3] = [
            (
                "kimi",
                crate::chat::KIMI_CHAT.to_string(),
                vec!["<|open|>", "<|sep|>", "<|close|>", "<|end_of_msg|>"],
                "<|close|>think<|sep|>",
                "<|open|>response<|sep|>",
                crate::conv::XTML_THINK,
                "<|open|>response<|sep|>",
                true,
            ),
            ("gemma4", gemma_template().to_string(), vec!["<|channel>", "<channel|>"], "<channel|>", "", GEMMA_THINK, "<|channel>thought\n<channel|>", false),
            (
                "muse",
                muse_template().to_string(),
                vec!["<|message|>", "<|eom|>", "<|eot|>", "<|start|>"],
                "<|eom|>",
                "<|start|>assistant to=user<|message|>",
                MUSE_THINK,
                "<|start|>assistant to=user<|message|>",
                true,
            ),
        ];
        for (name, template, marks, close, lead, opened, closed, unasked) in families {
            // (thinking off: the grammar from the first token, and the answer the reply's text. Muse's prompt begins the message to the user, which the grammar
            // would not let the model begin: without it the reply had no text at all)
            let direct = serve_family_ending(&format!("gate-{name}-off"), &template, &marks, ANSWER, (close, ANSWER));
            let d = post_k(
                direct,
                "/v1/chat/completions",
                &format!(
                    r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":200,"temperature":0,"skip_special_tokens":false,"chat_template_kwargs":{{"enable_thinking":false}},"response_format":{{"type":"json_schema","json_schema":{{"name":"r","schema":{SCHEMA}}}}}}}"#
                ),
            );
            let m = at(&d, &["choices", "0", "message"]);
            assert_eq!((m.get("reasoning_content"), m.get("content").and_then(Value::as_str)), (None, Some(ANSWER)), "{name}: thinking off");
            let reply = format!("{THOUGHT}{close}never said");
            // (the model writes what its family writes between the thinking and the answer, or, the second one, something else in its place, a token for a token:
            // the server puts the family's own there)
            let lead_tokens = marks.iter().fold(lead.to_string(), |l, m| l.replace(m, "\u{1}")).chars().count();
            for (which, own) in [("own", lead.to_string()), ("other", "x".repeat(lead_tokens))] {
                let addr = serve_family_ending(&format!("gate-{name}-{which}"), &template, &marks, &reply, (close, &format!("{own}{ANSWER}")));
                let body = |extra: &str| {
                    format!(
                        r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":200,"temperature":0,"skip_special_tokens":false,"response_format":{{"type":"json_schema","json_schema":{{"name":"r","schema":{SCHEMA}}}}}{extra}}}"#
                    )
                };
                let (on, off) = (r#","chat_template_kwargs":{"enable_thinking":true}"#, r#","chat_template_kwargs":{"enable_thinking":false}"#);
                let said = |d: &Value| {
                    let m = at(d, &["choices", "0", "message"]);
                    (
                        m.get("reasoning_content").and_then(Value::as_str).unwrap_or("").trim().to_string(),
                        m.get("content").and_then(Value::as_str).unwrap_or("").to_string(),
                        at(d, &["choices", "0", "finish_reason"]).as_str().unwrap_or("").to_string(),
                    )
                };
                let whole = (THOUGHT.to_string(), ANSWER.to_string(), "stop".to_string());
                assert_eq!(said(&post_k(addr, "/v1/chat/completions", &body(on))), whole, "{name} {which}");
                let (st, stream) = ask_k(addr, "/v1/chat/completions", &body(&format!(r#"{on},"stream":true"#)));
                let (think, content, ..) = put_together(&stream);
                assert_eq!((st, think.trim(), content.as_str()), (200, THOUGHT, ANSWER), "{name} {which}: {stream}");
                // (a budget bounds the wait: the mark is put after ten tokens of thinking, the family's own words after it, and the answer follows)
                assert_eq!(
                    said(&post_k(addr, "/v1/chat/completions", &body(&format!(r#"{on},"thinking_token_budget":10"#)))),
                    (THOUGHT[..10].to_string(), ANSWER.to_string(), "stop".to_string()),
                    "{name} {which}"
                );
                // (the prompts: the thinking opened with it on, the prompt of before with it off; unsaid, as the family does of itself)
                let prompt = |extra: &str| at(&post_k(addr, "/apply-template", &body(extra)), &["prompt"]).as_str().unwrap().to_string();
                assert!(prompt(on).ends_with(opened), "{name}: {}", prompt(on));
                assert!(prompt(off).ends_with(closed) && !prompt(off).ends_with(opened), "{name}: {}", prompt(off));
                assert_eq!(prompt(""), prompt(if unasked { on } else { off }), "{name}");
                if unasked {
                    assert_eq!(said(&post_k(addr, "/v1/chat/completions", &body(""))), whole, "{name} {which}: thinking unsaid");
                }
                // (vLLM's `enable_in_reasoning`: the prompt as the template writes it, nothing opened by the server)
                let held = prompt(&format!(r#"{on},"structured_outputs":{{"enable_in_reasoning":true}}"#));
                assert!(name == "kimi" || !held.ends_with(opened), "{name}: {held}");
            }
        }
    }

    /// `serve_family` on a model that also ends at the tokenizer's end token (`<|im_end|>`, which a grammar that is whole lets alone be chosen).
    #[cfg(feature = "dev")]
    fn serve_family_ending(tag: &str, template: &str, marks: &[&str], reply: &str, (close, answer): (&str, &str)) -> std::net::SocketAddr {
        let dir = std::env::temp_dir().join(format!("glyd-tokens-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        crate::logits::write_serving_files_with(&dir, template, marks).unwrap();
        let (tok, chat) = (Tok::load(&dir).unwrap(), Chat::load(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        let mut f = Fake::new(64, 32);
        f.script = Some(tok.encode_with(reply, false).unwrap());
        f.answer = Some((*tok.encode_with(close, false).unwrap().last().unwrap(), tok.encode_with(answer, false).unwrap()));
        f.eos = vec![0, tok.encode_with("<|im_end|>", false).unwrap()[0] as i64];
        let rt = crate::runtime::context::Context::new();
        let (_, info) = described(None, 1.0, f.window(), "linnet");
        assert!(rt.info.set(info).is_ok());
        serve_step_as(f, 2, tok, chat, Operator::default(), Some("k"), rt)
    }

    /// A server at the strict level `level` on a made-up model with Gemma 4's own template and a character-level tokenizer that has Gemma 4's marks as special
    /// tokens (as its own tokenizer has them): it would write `reply` after any prompt, a token a place, and then end.
    #[cfg(feature = "dev")]
    fn serve_gemma(tag: &str, reply: &str, level: Strict) -> std::net::SocketAddr {
        let dir = std::env::temp_dir().join(format!("glyd-tokens-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        crate::logits::write_serving_files_with(&dir, gemma_template(), &["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|\"|>"]).unwrap();
        let (tok, chat) = (Tok::load(&dir).unwrap(), Chat::load(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        let mut f = Fake::new(64, 32);
        f.script = Some(tok.encode_with(reply, false).unwrap());
        f.eos = vec![0, tok.encode_with("<|im_end|>", false).unwrap()[0] as i64];
        let rt = crate::runtime::context::Context::new();
        let (_, info) = described(None, 1.0, f.window(), "linnet");
        assert!(rt.info.set(info).is_ok());
        serve_step_as(f, 2, tok, chat, Operator { tool_strict: level, ..Operator::default() }, Some("k"), rt)
    }

    /// #560, through the server, for Gemma 4 (its own template, its marks special tokens): a model that would write a call its tool's schema does not allow (a key
    /// the schema has not, for the one it requires) writes the schema's, in Gemma 4's own syntax, where the strict level holds the call, and the reply is the
    /// OpenAI tool call of it: a function asked for and a call required at the default level; a call the model makes itself at `all`, its text before the call as
    /// the model wrote it; at `function` the envelope alone, a function the request has not becoming one it has and the arguments the model's own. Where the level
    /// does not hold a call the model's own call is read as it is. A tool whose schema the syntax cannot hold is refused in words where it would be held, and
    /// served where it is not.
    #[cfg(feature = "dev")]
    #[test]
    fn gemma_4_calls_are_held_to_their_schemas_through_the_server() {
        let body = |tool: &str, extra: &str| {
            format!(r#"{{"messages":[{{"role":"user","content":"Weather in Paris?"}}],"max_tokens":200,"temperature":0,"tools":[{tool}]{extra}}}"#)
        };
        // (the reply's text, and its first call's function and arguments)
        let call_of = |addr, tool: &str, extra: &str| {
            let d = post_k(addr, "/v1/chat/completions", &body(tool, extra));
            let m = at(&d, &["choices", "0", "message"]);
            let f = at(m, &["tool_calls", "0", "function"]);
            (
                m.get("content").and_then(Value::as_str).unwrap_or("").to_string(),
                f.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                f.get("arguments").and_then(Value::as_str).map_or(Value::Null, |a| json::parse(a).unwrap()),
            )
        };
        let args = |text: &str| json::parse(text).unwrap();
        let (named, required) = (r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#, r#","tool_choice":"required""#);
        let wrong = "town:<|\"|>Paris<|\"|>}<tool_call|>";
        // a function asked for: the prompt opens the call to its arguments
        for (level, key) in [(Strict::Forced, "city"), (Strict::Function, "city"), (Strict::All, "city"), (Strict::Off, "town")] {
            let addr = serve_gemma(&format!("g4-named-{}", level.name()), wrong, level);
            assert_eq!(call_of(addr, WEATHER, named), (String::new(), "get_weather".to_string(), args(&format!(r#"{{"{key}":"Paris"}}"#))), "{}", level.name());
            // (streamed: the same call, its arguments in pieces)
            let (st, stream) = ask_k(addr, "/v1/chat/completions", &body(WEATHER, &format!(r#"{named},"stream":true"#)));
            let (_, _, calls, ..) = put_together(&stream);
            assert_eq!(
                (st, calls[0].1.as_str(), json::parse(&calls[0].2).unwrap()),
                (200, "get_weather", args(&format!(r#"{{"{key}":"Paris"}}"#))),
                "{stream}"
            );
        }
        // a call required: the prompt opens it to `call:`, and the function is one of the request's
        let addr = serve_gemma("g4-required", &format!("get_wizards{{{wrong}"), Strict::Forced);
        assert_eq!(call_of(addr, WEATHER, required), (String::new(), "get_weather".to_string(), args(r#"{"city":"Paris"}"#)));
        // a call the model makes itself: free at the default level (unless the tool says strict), held at `all`, its envelope at `function`
        let own = format!("Sure.<|tool_call>call:get_weather{{{wrong}");
        let strict = WEATHER.replace("\"required\":[\"city\"]}", "\"required\":[\"city\"]},\"strict\":true");
        for (tag, level, tool, key) in [
            ("forced", Strict::Forced, WEATHER, "town"),
            ("strict", Strict::Forced, strict.as_str(), "city"),
            ("all", Strict::All, WEATHER, "city"),
            ("function", Strict::Function, WEATHER, "town"),
            ("function-strict", Strict::Function, strict.as_str(), "city"),
        ] {
            let addr = serve_gemma(&format!("g4-own-{tag}"), &own, level);
            assert_eq!(call_of(addr, tool, ""), ("Sure.".to_string(), "get_weather".to_string(), args(&format!(r#"{{"{key}":"Paris"}}"#))), "{tag}");
        }
        // (the envelope: a function the request has not is one it has, letter by letter where the grammar leaves one choice; the arguments are the model's own)
        let addr = serve_gemma("g4-envelope", "<|tool_call>call:get_wizards{a:1,town:<|\"|>Paris<|\"|>}<tool_call|>", Strict::Function);
        assert_eq!(call_of(addr, WEATHER, ""), (String::new(), "get_weather".to_string(), args(r#"{"a":1,"town":"Paris"}"#)));
        // a schema the syntax cannot hold: refused in words where the call would be held to it, served where it is not
        let pattern = WEATHER.replace(r#"{"type":"string"}"#, r#"{"type":"string","pattern":"^[A-Z]"}"#);
        let addr = serve_gemma("g4-refused", wrong, Strict::Forced);
        let (st, said) = ask_k(addr, "/v1/chat/completions", &body(&pattern, named));
        assert!(
            st == 400 && said.contains("the tool get_weather cannot be held to its schema") && said.contains("`pattern`") && said.contains("--tool-strict off"),
            "{st} {said}"
        );
        assert_eq!(ask_k(addr, "/v1/chat/completions", &body(&pattern, "")).0, 200, "a call the model makes itself is not held at this level");
        let (st, said) = ask_k(serve_gemma("g4-refused-all", &own, Strict::All), "/v1/chat/completions", &body(&pattern, ""));
        assert!(st == 400 && said.contains("`pattern`"), "{st} {said}");
        let addr = serve_gemma("g4-refused-off", wrong, Strict::Off);
        assert_eq!(call_of(addr, &pattern, named).2, args(r#"{"town":"Paris"}"#), "nothing is held, nothing is refused");
    }

    /// #570: a family with no reasoning marks takes the field and ignores it: the reply is the one a request without it gets, and its usage says nothing of a
    /// thinking. So does a plain completion on a model that has them.
    #[cfg(feature = "dev")]
    #[test]
    fn a_model_with_no_reasoning_marks_ignores_the_budget() {
        const PLAIN: &str = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:";
        let addr = serve_thinker("budget-plain", PLAIN, "just an answer, at some length", None);
        let chat = |extra: &str| {
            post_k(addr, "/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":200,"temperature":0{extra}}}"#))
        };
        let (with, without) = (chat(r#","thinking_token_budget":3"#), chat(""));
        assert_eq!(at(&with, &["choices", "0", "message", "content"]).as_str(), Some("just an answer, at some length"));
        assert_eq!((at(&with, &["choices"]), at(&with, &["usage"])), (at(&without, &["choices"]), at(&without, &["usage"])));
        assert!(at(&with, &["usage"]).get("completion_tokens_details").is_none());
        // a plain completion of a model with marks: no chat, no thinking to follow
        let thinker = serve_thinker("budget-completion", &qwen3_template(), &format!("<think>{THOUGHT}</think>"), Some(3));
        let d = post_k(thinker, "/v1/completions", r#"{"prompt":"hi","max_tokens":12,"temperature":0}"#);
        assert_eq!(at(&d, &["choices", "0", "text"]).as_str(), Some(&format!("<think>{THOUGHT}")[..18]));
        assert!(at(&d, &["usage"]).get("completion_tokens_details").is_none());
    }

    /// A POST with the test server's key `k`: the status and the body (a chunked one put together).
    fn ask_k(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(
            format!("POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                .as_bytes(),
        )
        .unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            return (status, rest.to_string());
        }
        let (mut out, mut at) = (String::new(), rest);
        while let Some((size, tail)) = at.split_once("\r\n") {
            let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
            if n == 0 {
                break;
            }
            out.push_str(&tail[..n]);
            at = &tail[n + 2..];
        }
        (status, out)
    }

    /// #574: each family's own template says its reader and how a forced call is held (at the strict level, #560), and a template Glyd gives a release that ships none says it
    /// is Glyd's.
    #[test]
    fn each_familys_template_names_its_reader() {
        let sh = |c: Chat| Shared { chat: Some(c), ..described(None, 1.0, 4096, "linnet").0 };
        let field = |p: &[(&'static str, Value)], k: &str, f: &str| p.iter().find(|(n, _)| *n == k).map(|(_, v)| at(v, &[f]).clone()).unwrap();
        // (the families whose template the derivation reads have the row derived from it: `tools::Row::of`)
        for (template, reader, forced) in [
            (qwen3_template(), "derived", "grammar"),
            (qwen35_template().to_string(), "derived", "grammar"),
            (include_str!("../tests/fixtures/chat_glm53_tools.jinja").to_string(), "derived", "grammar"),
            (crate::chat::DSV4_CHAT.to_string(), "derived", "grammar"),
            // (Inkling's grammar is of its calls' markup derived from its template, as Gemma 4's)
            (include_str!("../tests/fixtures/chat_inkling2.jinja").to_string(), "inkling", "prompt"),
            // (Muse's calls' grammar lets go of the reply after the block: #560)
            (muse_template().to_string(), "atem", "grammar"),
            // (Kimi-K3's and Gemma 4's grammars are of their markup as the model writes it, its special tokens by their ids: a tokenizer that makes no grammar has
            // its forced calls opened by the prompt alone; `the_strict_level_says_which_calls_are_held` holds them where it can)
            (gemma_template().to_string(), "gemma", "prompt"),
            (crate::chat::KIMI_CHAT.to_string(), "xtml", "prompt"),
        ] {
            let p = properties_of(&sh(Chat::from_template(&template).unwrap()));
            assert_eq!((field(&p, "tool_calls", "reader").as_str(), field(&p, "tool_calls", "forced").as_str()), (Some(reader), Some(forced)));
            assert_eq!((field(&p, "chat_template", "tools"), field(&p, "chat_template", "source").as_str()), (Value::Bool(true), Some("model")));
            // (the strict level off: every forced call is the prompt's alone)
            let off = Shared { operator: Operator { tool_strict: Strict::Off, ..Operator::default() }, ..sh(Chat::from_template(&template).unwrap()) };
            let p = properties_of(&off);
            assert_eq!((field(&p, "tool_calls", "forced").as_str(), field(&p, "tool_calls", "strict").as_str()), (Some("prompt"), Some("off")));
        }
        // (a directory with no template of its own: the one given in its place is Glyd's)
        let dir = std::env::temp_dir().join(format!("glyd-no-template-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c = Chat::load_or(&dir, Some(crate::chat::DSV4_CHAT)).unwrap().unwrap();
        assert_eq!(field(&properties_of(&sh(c)), "chat_template", "source").as_str(), Some("builtin"));
        assert!(Chat::load_or(&dir, None).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `--kv-file-dir DIR` (#594) made absolute, its links resolved, where it is a directory: what the KV files' routes keep their files in, and nothing outside it.
pub fn kv_file_dir(d: &str) -> std::result::Result<std::path::PathBuf, String> {
    let p = std::fs::canonicalize(d).map_err(|e| e.to_string())?;
    if !p.is_dir() {
        return Err("not a directory".into());
    }
    Ok(p)
}

/// The translations of the other APIs' request bodies into the completions form, as the fuzz targets (fuzz/) call them: Anthropic's Messages, OpenAI's Responses, Ollama's chat and generate;
/// and the reader of a KV file.
#[doc(hidden)]
pub mod fuzzing {
    use glyd_gpu::json::Value;

    pub fn anthropic(v: &Value) -> Result<Value, String> {
        super::anthropic::openai_of_with(v, false)
    }

    pub fn responses(v: &Value) -> Result<Value, String> {
        super::responses::chat_of(v)
    }

    pub fn ollama_chat(v: &Value) -> Result<Value, String> {
        super::ollama::chat_of(v)
    }

    pub fn ollama_generate(v: &Value) -> Result<(Value, bool), String> {
        super::ollama::generate_of(v)
    }

    /// A KV file's bytes read as a restore reads them (#594): the token count and block count where they are one.
    pub fn kv_file(bytes: &[u8]) -> Result<(usize, usize), String> {
        super::kvfile::read(bytes).map(|f| (f.tokens.len(), f.blocks.len()))
    }

    /// A request's body in chunks, `by` bytes of it at a time: the body and what follows it, None where it is not at its end, or the status it is refused with.
    pub fn chunked(raw: &[u8], by: usize) -> Result<Option<(Vec<u8>, Vec<u8>)>, u16> {
        let (mut c, mut held, mut body, mut end) = (super::chunked::Chunked::new(), Vec::new(), Vec::new(), false);
        for piece in raw.chunks(by) {
            held.extend_from_slice(piece);
            if !end {
                end = c.take(&mut held, &mut body, 1 << 16).map_err(|e| e.0)?;
            }
        }
        Ok(end.then_some((body, held)))
    }

    /// A KV transfer's bytes read as a receiver reads them (#201, src/server/kvwire.rs), every header accepted and the answers dropped: the blocks placed.
    pub fn kv_wire(bytes: &[u8]) -> Result<u32, String> {
        struct Tape<'a>(std::io::Cursor<&'a [u8]>);
        impl std::io::Read for Tape<'_> {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                self.0.read(b)
            }
        }
        impl std::io::Write for Tape<'_> {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        // (a megabyte a block: the fuzzer's inputs are far shorter, and no length of theirs allocates more)
        let limits = super::kvwire::Limits { block_bytes: 1 << 20, total_bytes: 8 << 20 };
        super::kvwire::receive(&mut Tape(std::io::Cursor::new(bytes)), limits, |_, _| Ok(()), |_| Ok(())).map(|r| r.blocks)
    }

    /// `kv_file` of `body` with the SHA-256 that closes a file put on it: the header, the tokens and the blocks read past the checksum.
    pub fn kv_file_framed(body: &[u8]) -> Result<(usize, usize), String> {
        use sha2::{Digest, Sha256};
        let mut b = body.to_vec();
        b.extend_from_slice(&Sha256::digest(body));
        kv_file(&b)
    }
}
