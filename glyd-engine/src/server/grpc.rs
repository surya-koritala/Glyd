//! The server's gRPC listener (`--grpc-port`, #260): the services a router speaks to an engine it sends requests to, on the messages those engines publish, so that a
//! router made for them takes Glyd as one of them. `vllm.Inference` and `vllm.Control` are vLLM's gRPC server's (NVIDIA Dynamo's sidecar is a client of it), `VllmEngine` is
//! Shepherd Model Gateway's (SMG), and `grpc.health.v1.Health` is gRPC's own.
//!
//! No service runs a model by a way of its own. A request is made the JSON of the HTTP route that does the same (`Call::ask`) and answered by `dispatch`, so the key, the bounds of
//! the queue and of the bodies, the drain, the counts, the traces and every check of a value are the ones the HTTP API has; what is here is the wire: HTTP/2 (the `h2`
//! crate), gRPC's framing, and the messages (`pb`).
//!
//! What a client can hold is bounded as at the front end (`frontend`): a connection has a place among the process's and its address's share, a message is counted in the address's
//! share of bodies as it comes and has the time of a body, an answer's write waits for its reader no longer than a write's time, and a client that goes, resets its stream or passes its
//! own deadline (`grpc-timeout`) ends its request at the engine. A message that is compressed is refused (gRPC's own answer, UNIMPLEMENTED: the client sends it plain).

use super::*;
use crate::conn::Piped;
use ::bytes::{BufMut, Bytes as Buf, BytesMut};
use h2::server::SendResponse;
use h2::{Reason, RecvStream, SendStream};
use std::net::IpAddr;
use std::sync::atomic::AtomicUsize;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;
use tokio::time::{timeout, timeout_at, Instant};

pub(super) mod pb;
mod reply;
mod smg;
#[cfg(test)]
mod tests;
mod vllm;

/// The requests one connection may have open at once: a router sends all of its requests over one.
const STREAMS: u32 = 1024;
/// What a client may send before it is read: of one request, and of a connection's requests together.
const STREAM_WINDOW: u32 = 1 << 20;
const CONNECTION_WINDOW: u32 = 4 << 20;
/// The messages of an answer made and not yet written: past it what makes them waits.
const AHEAD: usize = 8;

/// gRPC's status codes, those the server answers with.
pub(super) mod code {
    pub const OK: u8 = 0;
    pub const CANCELLED: u8 = 1;
    pub const INVALID_ARGUMENT: u8 = 3;
    pub const DEADLINE_EXCEEDED: u8 = 4;
    pub const NOT_FOUND: u8 = 5;
    pub const PERMISSION_DENIED: u8 = 7;
    pub const RESOURCE_EXHAUSTED: u8 = 8;
    pub const UNIMPLEMENTED: u8 = 12;
    pub const INTERNAL: u8 = 13;
    pub const UNAVAILABLE: u8 = 14;
    pub const UNAUTHENTICATED: u8 = 16;
}

/// How a call ended, where it did not end well: gRPC's code and why, in words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Status {
    pub code: u8,
    pub why: String,
}

impl Status {
    pub fn new(code: u8, why: impl Into<String>) -> Status {
        Status { code, why: why.into() }
    }

    pub fn invalid(why: impl Into<String>) -> Status {
        Status::new(code::INVALID_ARGUMENT, why)
    }

    pub fn unimplemented(why: impl Into<String>) -> Status {
        Status::new(code::UNIMPLEMENTED, why)
    }

    fn gone() -> Status {
        Status::new(code::CANCELLED, "the client went")
    }

    /// The status of an HTTP answer that is not a 200, its words those of the answer's error.
    fn of_http(http: u16, body: &[u8]) -> Status {
        let said = std::str::from_utf8(body).ok().and_then(|t| json::parse(t).ok());
        let why = said.as_ref().and_then(|v| v.get("error")).and_then(|e| e.get("message").and_then(Value::as_str).or_else(|| e.as_str()));
        let code = match http {
            400 | 405 | 415 | 422 => code::INVALID_ARGUMENT,
            401 => code::UNAUTHENTICATED,
            403 | 421 => code::PERMISSION_DENIED,
            404 => code::NOT_FOUND,
            408 | 504 => code::DEADLINE_EXCEEDED,
            413 | 429 => code::RESOURCE_EXHAUSTED,
            499 => code::CANCELLED,
            501 => code::UNIMPLEMENTED,
            503 => code::UNAVAILABLE,
            _ => code::INTERNAL,
        };
        Status::new(code, why.map_or_else(|| format!("the request ended with the status {http}"), str::to_string))
    }

    /// The HTTP status the access log says a call by: the one the same end has over HTTP.
    fn http(code: u8) -> u16 {
        match code {
            code::OK => 200,
            code::CANCELLED => 499,
            code::INVALID_ARGUMENT => 400,
            code::DEADLINE_EXCEEDED => 504,
            code::NOT_FOUND => 404,
            code::PERMISSION_DENIED => 403,
            code::RESOURCE_EXHAUSTED => 429,
            code::UNIMPLEMENTED => 501,
            code::UNAVAILABLE => 503,
            code::UNAUTHENTICATED => 401,
            _ => 500,
        }
    }
}

type Done = std::result::Result<(), Status>;

/// Listens for gRPC on `addr` (host:port) for the model `name` of the process's runtime context, under the key and the checks of the HTTP listener. Returns the address it is
/// listening on.
pub fn listen(addr: &str, name: &str, window: usize, key: Option<String>, local_only: bool, tx: Sender<Job>) -> Result<std::net::SocketAddr> {
    let (life, rt) = (crate::ops::Life::global(), crate::runtime::context::Context::current());
    let loading = Arc::new(AtomicBool::new(false));
    let (name, key, tls, conns) = (Arc::new(name.to_string()), Arc::new(key.map(|k| key_digest(&k))), tls::current(), conns::process());
    serve(addr, move |port| Ctx { name, window, key, local_only, port, tx, loading, life, times: Times::default(), rt, tls, conns })
        .map_err(|e| Error(format!("{addr}: {e}")))
}

/// Starts the listener: binds, and runs a thread that owns its runtime for the rest of the process. `make` builds what a request is answered under from the port that was bound.
pub(crate) fn serve(addr: &str, make: impl FnOnce(u16) -> Ctx) -> std::io::Result<std::net::SocketAddr> {
    use std::net::ToSocketAddrs;
    let want = addr.to_socket_addrs()?.next().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no address"))?;
    let rt = frontend::runtime("glyd-grpc")?;
    let listener = rt.block_on(async {
        let sock = if want.is_ipv4() { tokio::net::TcpSocket::new_v4()? } else { tokio::net::TcpSocket::new_v6()? };
        #[cfg(unix)]
        sock.set_reuseaddr(true)?;
        sock.bind(want)?;
        sock.listen(1024)
    })?;
    let bound = listener.local_addr()?;
    let ctx = make(bound.port());
    trim::start();
    let ends = frontend::until_its_test_ends(&ctx.tx);
    let accept = move || {
        let work = async move {
            loop {
                let Ok((sock, from)) = listener.accept().await else {
                    // (out of file descriptors, or a connection reset before it was taken)
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    continue;
                };
                let peer = Some(from.ip());
                let local = sock.local_addr().ok().map(|a| a.ip());
                // (its place among the process's connections and its address's share; past them it is let go: no word of HTTP/2 can be said before the client's)
                let slot = match ctx.conns.admit_within(peer, conns::GIVE_WAY).await {
                    Ok(slot) => slot,
                    Err(why) => {
                        crate::ops::refused_for(503, why.reason());
                        continue;
                    }
                };
                let ctx = ctx.clone();
                tokio::spawn(async move {
                    let _ = sock.set_nodelay(true);
                    let tell = slot.tell();
                    let work = async {
                        match ctx.tls.clone() {
                            Some(tls) => match tls.accept_h2(sock, ctx.times.handshake).await {
                                Ok(s) => connection(s, peer, local, &ctx, &slot).await,
                                Err(e) => {
                                    if logs::of(&ctx.rt).access {
                                        let who = peer.map_or("?".to_string(), |p| p.to_string());
                                        logs::say(&ctx.rt, &format!("glyd: {who}: TLS handshake refused: {e}"));
                                    }
                                }
                            },
                            None => connection(sock, peer, local, &ctx, &slot).await,
                        }
                    };
                    // (told to give way it ends its connection when its requests have ended; it is only told while it has none: `Slot::idle`)
                    tokio::select! {
                        _ = work => {}
                        _ = tell.closed_after() => {}
                    }
                    drop(slot);
                });
            }
        };
        frontend::run(rt, work, ends)
    };
    std::thread::Builder::new().name("glyd-grpc-accept".into()).spawn(accept).map_err(frontend::no_threads)?;
    Ok(bound)
}

/// The health service's stream, which a probe keeps open whether or not it has anything to ask: no work of the server's, so a connection with nothing else open is a quiet one
/// (it gives way where the listener is full), and one has few of them, as it needs no key.
const WATCH: (&str, &str) = (HEALTH, "Watch");
const WATCHES: usize = 8;

/// The service and the method a path names, `/SERVICE/METHOD` (a path of any other form names neither): read here alone, so that what a call is counted as is what it is answered as.
fn asked_of(path: &str) -> (&str, &str) {
    path.strip_prefix('/').and_then(|p| p.split_once('/')).unwrap_or_default()
}

/// The calls a connection has open, its watches apart (`WATCH`), and the word when one ends.
#[derive(Default)]
struct Open {
    calls: AtomicUsize,
    watches: AtomicUsize,
    ended: tokio::sync::Notify,
}

/// A call among its connection's open ones, for as long as it is held.
struct OpenCall {
    of: Arc<Open>,
    watch: bool,
}

impl OpenCall {
    /// None: a watch past the few a connection has.
    fn new(of: &Arc<Open>, watch: bool) -> Option<OpenCall> {
        let one = OpenCall { of: of.clone(), watch };
        let before = one.count().fetch_add(1, Ordering::SeqCst);
        (!watch || before < WATCHES).then_some(one)
    }

    fn count(&self) -> &AtomicUsize {
        if self.watch {
            &self.of.watches
        } else {
            &self.of.calls
        }
    }
}

impl Drop for OpenCall {
    fn drop(&mut self) {
        self.count().fetch_sub(1, Ordering::SeqCst);
        self.of.ended.notify_one();
    }
}

/// A task that ends with what holds it.
struct Ends(tokio::task::JoinHandle<()>);

impl Drop for Ends {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// One connection: its requests, each a task of its own, for as long as its client keeps it. A router keeps one open whether or not it has something to ask, so a quiet one
/// is asked for a sign of life (HTTP/2's PING) and not closed for being quiet: it is let go where none comes, where the listener is full and it has waited longest, and at the drain.
async fn connection<S: AsyncRead + AsyncWrite + Unpin + Send + 'static>(sock: S, peer: Option<IpAddr>, local: Option<IpAddr>, ctx: &Ctx, slot: &conns::Slot) {
    let mut b = h2::server::Builder::new();
    b.max_concurrent_streams(STREAMS)
        .max_header_list_size(MAX_HEAD as u32)
        .initial_window_size(STREAM_WINDOW)
        .initial_connection_window_size(CONNECTION_WINDOW)
        .max_send_buffer_size(1 << 20);
    let Ok(Ok(mut conn)) = timeout(ctx.times.head, b.handshake::<S, Buf>(sock)).await else { return };
    let open = Arc::new(Open::default());
    let dead = Arc::new(tokio::sync::Notify::new());
    let _heart = conn.ping_pong().map(|mut pings| {
        let (dead, every, within) = (dead.clone(), ctx.times.idle, ctx.times.head);
        Ends(tokio::spawn(async move {
            loop {
                tokio::time::sleep(every).await;
                if !matches!(timeout(within, pings.ping(h2::Ping::opaque())).await, Ok(Ok(_))) {
                    return dead.notify_one();
                }
            }
        }))
    });
    // (told to end: no new request, and the connection closed once those it has have ended, and a moment after that where its client does not close it)
    let mut leaving = false;
    loop {
        let quiet = open.calls.load(Ordering::SeqCst) == 0;
        let idle = (quiet && !leaving).then(|| slot.idle());
        let told = async {
            match &idle {
                Some(i) => i.told().await,
                None => std::future::pending().await,
            }
        };
        let end = tokio::select! {
            next = conn.accept() => match next {
                Some(Ok((req, mut respond))) => {
                    if let Some(one) = OpenCall::new(&open, asked_of(req.uri().path()) == WATCH) {
                        let ctx = ctx.clone();
                        tokio::spawn(async move {
                            answer(req, respond, peer, local, ctx).await;
                            drop(one);
                        });
                    } else {
                        let why = format!("a connection watches the server's health at most {WATCHES} times at once");
                        let mut head = http::Response::builder().header("content-type", "application/grpc").body(()).unwrap_or_default();
                        head.headers_mut().extend(end_of(&Err(Status::new(code::RESOURCE_EXHAUSTED, why))));
                        let _ = respond.send_response(head, true);
                    }
                    false
                }
                // (the client closed it, or broke the protocol: h2 has said so to it)
                Some(Err(_)) | None => return,
            },
            _ = open.ended.notified() => false,
            _ = dead.notified() => return,
            _ = told => true,
            _ = ctx.life.drain_begun(), if !leaving => true,
            _ = tokio::time::sleep(conns::GIVE_WAY), if leaving && quiet => return,
        };
        if (idle.is_some_and(|i| i.leave()) || end) && !leaving {
            leaving = true;
            conn.graceful_shutdown();
        }
    }
}

/// What a call is answered under: the server's, and what its client said beside its message.
#[derive(Clone)]
pub(super) struct Call {
    pub ctx: Ctx,
    pub peer: Option<IpAddr>,
    local: Option<IpAddr>,
    host: String,
    origin: String,
    auth: Option<String>,
    /// The client's `x-request-id`, where it is one the server echoes.
    request_id: Option<String>,
    trace: Option<crate::otel::Parent>,
    tracestate: Option<String>,
    /// The rank a router that balances an engine's ranks itself sends a request to (`x-data-parallel-rank`): a Glyd server is one, 0.
    pub rank: Option<String>,
    /// The server's number for it.
    id: u64,
    out: mpsc::Sender<Buf>,
}

/// A message as it goes on the wire: its flag (not compressed), its length, itself.
fn framed(m: &impl ::prost::Message) -> Buf {
    let n = m.encoded_len();
    let mut b = BytesMut::with_capacity(n + 5);
    b.put_u8(0);
    b.put_u32(n as u32);
    // (a BytesMut grows: it always has room)
    let _ = m.encode(&mut b);
    b.freeze()
}

/// A message read, or the client told what is wrong with it.
pub(super) fn read<M: ::prost::Message + Default>(body: &[u8]) -> std::result::Result<M, Status> {
    M::decode(body).map_err(|e| Status::invalid(format!("the message is not one of this method's: {e}")))
}

impl Call {
    /// One message of the answer: waits where the client reads slowly, and fails once it has gone.
    pub async fn say(&self, m: &impl ::prost::Message) -> Done {
        self.out.send(framed(m)).await.map_err(|_| Status::gone())
    }

    /// Fails once the client has gone (what waits for something else than its answer asks it).
    pub fn there(&self) -> Done {
        if self.out.is_closed() {
            return Err(Status::gone());
        }
        Ok(())
    }

    /// The HTTP request `method path` with the JSON `body`, as this call's client would have sent it: answered by `dispatch`, under the call's key and address. `request_id`: the
    /// name the request goes by, the message's own where it has one.
    pub async fn ask(&self, method: &str, path: &str, body: String, request_id: Option<String>) -> std::result::Result<Asked, Status> {
        let h = Head {
            method: method.to_string(),
            path: path.to_string(),
            len: body.len(),
            chunked: false,
            expect: false,
            auth: self.auth.clone(),
            x_api_key: None,
            host: self.host.clone(),
            origin: self.origin.clone(),
            ask_method: None,
            ask_headers: None,
            ctype: "application/json".to_string(),
            coding: String::new(),
            control: None,
            trace: self.trace,
            tracestate: self.tracestate.clone(),
            request_id: request_id.or_else(|| self.request_id.clone()),
            caller: None,
            scope: None,
            range: None,
        };
        let (held, len) = (held(&self.ctx, self.peer, body.len())?, body.len());
        let l = logs::of(&self.ctx.rt);
        if l.requests {
            let rid = answer_id(h.request_id.as_deref(), self.id);
            logs::say(&self.ctx.rt, &logs::request_line(&rid, method, path, body.as_bytes(), "", l.max_len));
        }
        let mut req = req_held(h, body.into_bytes(), Some(held));
        // (what the operator bounds a body by, it was held to as a message; its JSON is longer than that)
        req.most = req.most.max(len);
        (req.peer, req.local) = (self.peer, self.local);
        let (piped, rx, gone) = Piped::new();
        let (ctx, id) = (self.ctx.clone(), self.id);
        tokio::task::spawn_blocking(move || dispatch(Box::new(piped), req, &ctx, id));
        let mut a = Asked { status: 0, rx, gone, raw: Vec::new(), body: Vec::new(), chunks: None, left: None, ended: false };
        a.head().await?;
        Ok(a)
    }

    /// The JSON a route answers with, where that is all it answers.
    pub async fn ask_json(&self, method: &str, path: &str, body: String, request_id: Option<String>) -> std::result::Result<Value, Status> {
        let whole = self.ask(method, path, body, request_id).await?.whole().await?;
        let text = String::from_utf8(whole).map_err(|_| Status::new(code::INTERNAL, "the answer is not text"))?;
        json::parse(&text).map_err(|e| Status::new(code::INTERNAL, format!("the answer is not JSON: {e}")))
    }
}

/// `n` bytes counted in the share of bodies of the client's address and in the server's whole.
fn held(ctx: &Ctx, peer: Option<IpAddr>, n: usize) -> std::result::Result<conns::Held, Status> {
    ctx.conns.hold_or(peer, n).map_err(|why| no_room(ctx, why))
}

fn no_room(ctx: &Ctx, why: conns::NoRoom) -> Status {
    ctx.rt.figures.refused_for(503, why.reason());
    Status::new(code::UNAVAILABLE, "as many request bodies are held as the server takes: try again")
}

/// The answer of a request made inside the server (`Call::ask`), read as its handler writes it. Dropped, its handler is told that nobody reads on, which ends its request at
/// the engine.
pub(super) struct Asked {
    pub status: u16,
    rx: mpsc::Receiver<Vec<u8>>,
    gone: Arc<AtomicBool>,
    raw: Vec<u8>,
    body: Vec<u8>,
    chunks: Option<chunked::Chunked>,
    left: Option<usize>,
    ended: bool,
}

impl Drop for Asked {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::Relaxed);
    }
}

impl Asked {
    /// The answer's head: its status, and how its body is framed.
    async fn head(&mut self) -> Done {
        let end = loop {
            if let Some(p) = self.raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break p + 4;
            }
            match self.rx.recv().await {
                Some(b) => self.raw.extend_from_slice(&b),
                None => return Err(Status::new(code::INTERNAL, "the request ended without an answer")),
            }
        };
        let head = String::from_utf8_lossy(&self.raw[..end]).to_ascii_lowercase();
        self.raw.drain(..end);
        self.status = head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(500);
        for l in head.lines().skip(1) {
            if let Some(n) = l.strip_prefix("content-length:") {
                self.left = n.trim().parse().ok();
            } else if l.starts_with("transfer-encoding:") && l.contains("chunked") {
                self.chunks = Some(chunked::Chunked::new());
            }
        }
        self.take()
    }

    /// What has come of the body, out of its framing into `body`.
    fn take(&mut self) -> Done {
        match (&mut self.chunks, &mut self.left) {
            (Some(c), _) => {
                self.ended = c.take(&mut self.raw, &mut self.body, usize::MAX).map_err(|(_, why)| Status::new(code::INTERNAL, why))?;
            }
            (None, Some(left)) => {
                let n = self.raw.len().min(*left);
                self.body.extend(self.raw.drain(..n));
                *left -= n;
                self.ended = *left == 0;
            }
            (None, None) => self.body.append(&mut self.raw),
        }
        Ok(())
    }

    /// More of the body: false where there is no more.
    async fn more(&mut self) -> std::result::Result<bool, Status> {
        if self.ended {
            return Ok(false);
        }
        match self.rx.recv().await {
            Some(b) => {
                self.raw.extend_from_slice(&b);
                self.take()?;
                Ok(true)
            }
            // (a body of a said length or in chunks that stops before its end: what made it failed)
            None if self.left.is_some() || self.chunks.is_some() => Err(Status::new(code::INTERNAL, "the answer ended before its end")),
            None => Ok(false),
        }
    }

    /// The whole body of an answer that is a 200; the status of another, in its words.
    pub async fn whole(mut self) -> std::result::Result<Vec<u8>, Status> {
        while self.more().await? {}
        if self.status != 200 {
            return Err(Status::of_http(self.status, &self.body));
        }
        Ok(std::mem::take(&mut self.body))
    }

    /// The next event of a stream, its data parsed; None at `[DONE]`. A stream that says an error ends with it.
    pub async fn event(&mut self) -> std::result::Result<Option<Value>, Status> {
        loop {
            if let Some(p) = self.body.windows(2).position(|w| w == b"\n\n") {
                let event: Vec<u8> = self.body.drain(..p + 2).collect();
                let text = String::from_utf8_lossy(&event);
                let Some(data) = text.lines().find_map(|l| l.strip_prefix("data: ")) else { continue };
                if data == "[DONE]" {
                    return Ok(None);
                }
                let v = json::parse(data).map_err(|e| Status::new(code::INTERNAL, format!("an event is not JSON: {e}")))?;
                if v.get("error").is_some() {
                    return Err(Status::of_http(500, data.as_bytes()));
                }
                return Ok(Some(v));
            }
            if !self.more().await? {
                return Err(Status::new(code::INTERNAL, "the answer ended before its end"));
            }
        }
    }
}

/// A client's `grpc-timeout`: at most eight digits and a unit.
fn deadline_of(v: &str) -> Option<Duration> {
    let v = v.trim();
    let (n, unit) = v.split_at_checked(v.len().checked_sub(1)?)?;
    if n.is_empty() || n.len() > 8 || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = n.parse().ok()?;
    Some(match unit {
        "H" => Duration::from_secs(n * 3600),
        "M" => Duration::from_secs(n * 60),
        "S" => Duration::from_secs(n),
        "m" => Duration::from_millis(n),
        "u" => Duration::from_micros(n),
        "n" => Duration::from_nanos(n),
        _ => return None,
    })
}

/// A message's words as `grpc-message` carries them: what is not printable ASCII, and `%`, percent-encoded; no more than a header takes.
fn message_of(why: &str) -> String {
    let mut out = String::new();
    for b in why.bytes().take(2048) {
        if (0x20..=0x7e).contains(&b) && b != b'%' {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The headers a call's end is said in.
fn end_of(end: &Done) -> http::HeaderMap {
    let mut h = http::HeaderMap::new();
    let (code, why) = end.as_ref().map_or_else(|s| (s.code, s.why.as_str()), |_| (code::OK, ""));
    h.insert("grpc-status", http::HeaderValue::from(u16::from(code)));
    if let Some(v) = http::HeaderValue::from_str(&message_of(why)).ok().filter(|_| !why.is_empty()) {
        h.insert("grpc-message", v);
    }
    h
}

/// The one message of a call, as it comes: its bytes counted in the client's share of bodies, within the operator's bound of a body and the time of one.
async fn message(body: &mut RecvStream, ctx: &Ctx, peer: Option<IpAddr>) -> std::result::Result<(Vec<u8>, conns::Held), Status> {
    let until = Instant::now() + ctx.times.body;
    let most = ctx.rt.admission().max_body;
    let (mut got, mut count) = (Vec::new(), held(ctx, peer, 0)?);
    loop {
        if got.len() >= 5 {
            let n = u32::from_be_bytes([got[1], got[2], got[3], got[4]]) as usize;
            if got[0] != 0 {
                return Err(Status::unimplemented("a compressed message is not read here: send it as it is (grpc-encoding: identity)"));
            }
            if n > most {
                ctx.rt.figures.refused(413);
                return Err(Status::new(code::RESOURCE_EXHAUSTED, format!("the request's message is over {}", body_bound(most))));
            }
            if got.len() > n + 5 {
                return Err(Status::invalid("more than one message was sent: this method takes one"));
            }
            if got.len() == n + 5 {
                got.drain(..5);
                return Ok((got, count));
            }
        }
        match timeout_at(until, body.data()).await {
            Err(_) => {
                ctx.rt.figures.refused(408);
                return Err(Status::new(code::DEADLINE_EXCEEDED, "the request was not sent in time"));
            }
            Ok(None) => return Err(Status::invalid("the request ended before its message did")),
            Ok(Some(Err(_))) => return Err(Status::gone()),
            Ok(Some(Ok(b))) => {
                count.grow(b.len()).map_err(|why| no_room(ctx, why))?;
                got.extend_from_slice(&b);
                let _ = body.flow_control().release_capacity(b.len());
            }
        }
    }
}

/// `b` written to the client, as it reads: false where it went, or took nothing for the time of a write.
async fn write(s: &mut SendStream<Buf>, mut b: Buf, within: Duration) -> bool {
    while !b.is_empty() {
        s.reserve_capacity(b.len());
        let room = timeout(within, std::future::poll_fn(|cx| s.poll_capacity(cx))).await;
        let Ok(Some(Ok(n))) = room else { return false };
        if n > 0 && s.send_data(b.split_to(n.min(b.len())), false).is_err() {
            return false;
        }
    }
    true
}

/// A call answered: what it is checked for before its message is read, its method run, its messages written as they are made, and its end said.
async fn answer(req: http::Request<RecvStream>, mut respond: SendResponse<Buf>, peer: Option<IpAddr>, local: Option<IpAddr>, ctx: Ctx) {
    let began = std::time::Instant::now();
    let (parts, mut body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let get = |k: &str| parts.headers.get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
    // (what is not gRPC is answered as gRPC says to: by HTTP's status alone)
    let plain = |code: u16| http::Response::builder().status(code).body(()).unwrap_or_default();
    let kind = get("content-type").unwrap_or_default();
    if parts.method != http::Method::POST
        || !(kind == "application/grpc" || kind.starts_with("application/grpc+proto") || kind.starts_with("application/grpc;"))
    {
        let _ = respond.send_response(plain(if parts.method == http::Method::POST { 415 } else { 405 }), true);
        return;
    }
    let id = frontend::next_id();
    let request_id = get("x-request-id").as_deref().and_then(request_id_of);
    let rid = answer_id(request_id.as_deref(), id);
    let within = get("grpc-timeout").as_deref().and_then(deadline_of);
    let (tx, mut rx) = mpsc::channel(AHEAD);
    let call = Call {
        peer,
        local,
        host: parts.uri.authority().map(|a| a.to_string()).or_else(|| get("host")).unwrap_or_default(),
        origin: get("origin").unwrap_or_default(),
        auth: get("authorization").or_else(|| get("x-api-key").map(|k| format!("Bearer {k}"))),
        request_id,
        trace: get("traceparent").as_deref().and_then(crate::otel::parse_traceparent),
        tracestate: get("tracestate"),
        rank: get("x-data-parallel-rank"),
        id,
        ctx: ctx.clone(),
        out: tx,
    };
    let ranked = asked_of(&path) == (ENGINE, "Generate");
    let work = run(call, &path, &mut body);
    tokio::pin!(work);
    let mut out: Option<SendStream<Buf>> = None;
    let mut end: Option<Done> = None;
    let late = async {
        match within {
            Some(d) => tokio::time::sleep(d).await,
            None => std::future::pending().await,
        }
    };
    tokio::pin!(late);
    // (None: the client went, and nothing more can be said to it)
    let end: Option<Done> = loop {
        tokio::select! {
            biased;
            _ = std::future::poll_fn(|cx| match &mut out { Some(s) => s.poll_reset(cx), None => respond.poll_reset(cx) }) => break None,
            _ = &mut late => break Some(Err(Status::new(code::DEADLINE_EXCEEDED, "the request's own deadline passed (grpc-timeout)"))),
            m = rx.recv() => {
                let Some(m) = m else { break Some(end.take().unwrap_or_else(|| Err(Status::new(code::INTERNAL, "the call ended without an end")))) };
                if out.is_none() {
                    let mut head = http::Response::builder().header("content-type", "application/grpc").header("x-request-id", rid.as_str());
                    if ranked {
                        head = head.header(smg::RANKED.0, smg::RANKED.1);
                    }
                    let head = head.body(()).unwrap_or_default();
                    match respond.send_response(head, false) {
                        Ok(s) => out = Some(s),
                        Err(_) => break None,
                    }
                }
                let Some(s) = out.as_mut() else { break None };
                if !write(s, m, ctx.times.write).await {
                    s.send_reset(Reason::CANCEL);
                    break None;
                }
            }
            r = &mut work, if end.is_none() => end = Some(r),
        }
    };
    let code = end.as_ref().map_or(code::CANCELLED, |e| e.as_ref().map_or_else(|s| s.code, |_| code::OK));
    if let Some(e) = &end {
        match out.as_mut() {
            Some(s) => {
                let _ = s.send_trailers(end_of(e));
            }
            // (nothing was said before the end: the end is the whole answer)
            None => {
                let mut head =
                    http::Response::builder().header("content-type", "application/grpc").header("x-request-id", rid.as_str()).body(()).unwrap_or_default();
                head.headers_mut().extend(end_of(e));
                let _ = respond.send_response(head, true);
            }
        }
    }
    if logs::of(&ctx.rt).access {
        logs::say(&ctx.rt, &access_line(peer, "GRPC", &path, Some(Status::http(code)), began.elapsed(), &rid, logs::take(id)));
    }
}

/// The services, by their names in a path.
const HEALTH: &str = "grpc.health.v1.Health";
const INFERENCE: &str = "vllm.Inference";
const CONTROL: &str = "vllm.Control";
const RENDER: &str = "vllm.Render";
const ENGINE: &str = "vllm.grpc.engine.VllmEngine";

/// A call's checks and its method. The Host, the Origin and the key are the HTTP API's rules (`before_the_body`): a health check needs no key, as `/health` needs none, every other
/// method the server's key where it has one.
async fn run(call: Call, path: &str, body: &mut RecvStream) -> Done {
    let (service, method) = asked_of(path);
    let open = service == HEALTH || (service == ENGINE && method == "HealthCheck");
    let h = Head {
        method: "POST".to_string(),
        path: if open { "/health" } else { "/v1/grpc" }.to_string(),
        len: 0,
        chunked: false,
        expect: false,
        auth: call.auth.clone(),
        x_api_key: None,
        host: call.host.clone(),
        origin: call.origin.clone(),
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
    if let Some((http, _, why)) = before_the_body(&h, &call.ctx) {
        call.ctx.rt.figures.refused(http);
        return Err(Status::of_http(http, why.as_bytes()));
    }
    let (body, count) = message(body, &call.ctx, call.peer).await?;
    match service {
        HEALTH => health(&call, method, read(&body)?).await,
        INFERENCE => vllm::inference(&call, method, (body, count)).await,
        CONTROL => vllm::control(&call, method, &body).await,
        RENDER => Err(Status::unimplemented("vllm.Render is not served here: POST /v1/chat/completions/render on the HTTP port writes a chat's prompt")),
        ENGINE => smg::engine(&call, method, (body, count)).await,
        _ => Err(Status::unimplemented(format!("no service {service} here: {INFERENCE}, {CONTROL}, {ENGINE} and {HEALTH}"))),
    }
}

/// No such method of a service the server has.
fn no_method(service: &str, method: &str) -> Status {
    Status::unimplemented(format!("{service} has no method {method} here"))
}

/// Why the model cannot take a request now; None: it can (`/ready`'s word).
pub(super) fn not_ready(ctx: &Ctx) -> Option<&'static str> {
    if ctx.loading.load(Ordering::Relaxed) {
        Some("loading")
    } else if ctx.life.leaving() {
        Some("draining")
    } else if ctx.rt.watch.fired() || ctx.rt.lost.load(Ordering::SeqCst) {
        Some("stuck")
    } else {
        None
    }
}

/// gRPC's health service: the server as a whole (`""`, `readiness`) and each of its services are SERVING where the model can take a request, and `liveness` for as long as the
/// process answers.
async fn health(call: &Call, method: &str, r: pb::health::Request) -> Done {
    use pb::health::{Response, NOT_SERVING, SERVICE_UNKNOWN, SERVING};
    let known = ["", "readiness", "liveness", INFERENCE, CONTROL, ENGINE, HEALTH].contains(&r.service.as_str());
    let now = || match (known, r.service.as_str()) {
        (false, _) => SERVICE_UNKNOWN,
        (true, "liveness") => SERVING,
        _ if not_ready(&call.ctx).is_some() => NOT_SERVING,
        _ => SERVING,
    };
    match method {
        "Check" if !known => Err(Status::new(code::NOT_FOUND, format!("no service {} here", r.service))),
        "Check" => call.say(&Response { status: now() }).await,
        "Watch" => {
            let mut said = None;
            loop {
                call.there()?;
                let status = now();
                if said != Some(status) {
                    call.say(&Response { status }).await?;
                    said = Some(status);
                }
                // (a watch outlives every request: it ends where the drain begins, so that the connection it is on can)
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                    _ = call.ctx.life.drain_begun() => {
                        if known && r.service != "liveness" && said != Some(NOT_SERVING) {
                            call.say(&Response { status: NOT_SERVING }).await?;
                        }
                        return Err(Status::new(code::UNAVAILABLE, "the server is shutting down"));
                    }
                }
            }
        }
        _ => Err(no_method(HEALTH, method)),
    }
}
