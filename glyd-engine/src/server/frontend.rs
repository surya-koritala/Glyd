//! The server's front end: the connections. One tokio runtime accepts them, reads each request (the head within its bounds and its time, then the body), hands it to `dispatch`, and writes
//! the answer to the client's socket as the handler's thread writes it, so a connection that waits (for a request, for a reply, for a slow client to read) costs a task and not a thread.
//!
//! What it keeps from the server it replaces: every bound and every time of the request's reading (`read_head`, MAX_HEAD, HEAD_TIMEOUT, BODY_TIMEOUT, WRITE_TIMEOUT), the order of the checks
//! of `dispatch` (Host and Origin, preflight, key, drain), and the handlers: each answers through a `Conn`, here a `Piped`. What it changes: the cap on connections is `MAX_OPEN`
//! (50,000, where the server it replaces held 64: far past what a load needs and under what a process's files allow), and a connection that sends nothing is closed by its time, not
//! refused for the sake of a count; a connection whose client asks for `Connection: keep-alive` and that is
//! answered with a `Content-Length` is kept for the next request (until it is idle for IDLE); a client that goes while its answer is being made ends the answer's writes (`Piped::gone`), which is what cancels its sequence; and a
//! client that reads slowly holds its handler at the pipe's depth, not in memory.
//!
//! Where the server serves TLS (`Ctx::tls`, src/server/tls.rs), a connection's handshake is made first, the whole of it within its time (`Times::handshake`) and at
//! most `tls::MAX_HANDSHAKES` at once, with the certificate in use as it comes; its requests are then read and answered through the TLS stream as they are through
//! a socket, each read within the time of the whole (a read's future, all the socket's reads under it, is what the time bounds).

use super::*;
use crate::conn::Piped;
use std::io::Cursor;
use std::sync::atomic::AtomicU64;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::time::timeout;

/// Requests answered by the process so far: a reply's id names one of them (/v1/glyd/requests/ID finds it).
static REQUESTS: AtomicU64 = AtomicU64::new(0);

/// What the server holds of requests' bodies at once (`conns::BODIES`): the bytes of a body that arrive take their share of it, held until the answer ends.
use super::conns::BODIES as BODY_BUDGET;

/// The time an answer of `len` bytes is written in whole from its head (#1443): a write's time (`Times::write`), or the time to read it at the
/// slowest rate the operator takes a reader for (`Times::read_rate`, bytes a second; `--min-read-rate`) where that is longer, and never past the
/// operator's ceiling (`Times::write_most`, `--write-deadline-max`; none where it is zero). A client that reads a byte a second holds the answer no
/// longer than this, not a write's time for each piece it takes; a slow link that reads at the least rate or faster is never cut by it. None: no
/// deadline for the whole (the rate is 0).
pub(crate) fn whole_write(times: &Times, len: usize) -> Option<Duration> {
    if times.read_rate == 0 {
        return None;
    }
    let whole = times.write.max(Duration::from_secs((len as u64).div_ceil(times.read_rate)));
    Some(if times.write_most.is_zero() { whole } else { whole.min(times.write_most.max(times.write)) })
}

/// How much a client may send while its answer is made (the beginning of its next request): past it the connection is let go.
const PIPELINE_CAP: usize = MAX_HEAD;

/// The listen queue's length asked for: connections that arrive together wait in it until they are accepted (the system holds it to its own limit: Linux's 4096, macOS's 128).
const BACKLOG: u32 = 4096;

/// How long a listener's runtime may take to start.
const STARTS_WITHIN: Duration = Duration::from_secs(10);

/// What is said where the system refuses a thread, for `_why`.
pub(super) fn no_threads<E>(_why: E) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::WouldBlock,
        "the system gives this process no more threads (its limit of processes: `ulimit -u`, or a container's pids limit)",
    )
}

/// A listener's runtime, its threads named `name`: two of them, and what answers requests beside.
pub(super) fn runtime(name: &'static str) -> std::io::Result<tokio::runtime::Runtime> {
    let build = move || tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_name(name).enable_io().enable_time().build();
    started(build, STARTS_WITHIN)
}

/// `build`'s runtime, built on a thread of its own and waited for `within` at most. Where the system refuses one of a runtime's threads, tokio's start panics, and with one thread started
/// already it then waits for that one for ever: a server that cannot have its threads says so and does not stand still. (No crash, here and in `on_a_thread`: none is recorded.)
fn started<T: Send + 'static>(build: impl FnOnce() -> std::io::Result<T> + Send + 'static, within: Duration) -> std::io::Result<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("glyd-start".into()).spawn(move || drop(tx.send(crate::crash::expected(build)))).map_err(no_threads)?;
    rx.recv_timeout(within).unwrap_or_else(|e| Err(no_threads(e)))
}

/// Runs a listener's `accept` until `ends`: for the rest of the process, or of the test that started it (`until_its_test_ends`).
pub(super) fn run(rt: tokio::runtime::Runtime, accept: impl std::future::Future<Output = ()>, ends: impl std::future::Future<Output = ()>) {
    rt.block_on(async {
        tokio::select! {
            _ = accept => {}
            _ = ends => {}
        }
    });
    rt.shutdown_background();
}

/// Never, in a server's own process.
#[cfg(not(test))]
pub(super) fn until_its_test_ends(_engine: &Sender<Job>) -> impl std::future::Future<Output = ()> {
    std::future::pending()
}

/// When the thread that called this (a test's) ends; the engine that reads `engine` is told to stop then. A run of thousands of tests otherwise holds every server it ever made, which is
/// more threads than some systems give a process.
#[cfg(test)]
pub(super) fn until_its_test_ends(engine: &Sender<Job>) -> impl std::future::Future<Output = ()> {
    use tokio::sync::oneshot;
    struct Servers(std::cell::RefCell<Vec<(Sender<Job>, oneshot::Sender<()>)>>);
    impl Drop for Servers {
        fn drop(&mut self) {
            for (engine, _listener) in self.0.take() {
                let _ = engine.send(Job::Stop);
            }
        }
    }
    thread_local!(static SERVERS: Servers = const { Servers(std::cell::RefCell::new(Vec::new())) });
    let (tx, rx) = oneshot::channel();
    SERVERS.with(|s| s.0.borrow_mut().push((engine.clone(), tx)));
    async move { drop(rx.await) }
}

/// Hands `take` (an answer's pipe, and its request) to `run` on a thread of the runtime's, or gives it back where the system has no thread for it and none is there that will be free: tokio
/// panics then, with the work left in its queue, so that what it would run is taken out of `cell` first.
fn on_a_thread<T: Send + 'static>(take: T, run: impl FnOnce(T) + Send + 'static) -> std::result::Result<(), Option<T>> {
    let cell = Arc::new(std::sync::Mutex::new(Some(take)));
    let mine = cell.clone();
    let work = move || {
        let taken = mine.lock().ok().and_then(|mut g| g.take());
        if let Some(t) = taken {
            run(t);
        }
    };
    let hand = || crate::crash::expected(|| drop(tokio::task::spawn_blocking(work)));
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(hand)) {
        Ok(()) => Ok(()),
        Err(_) => Err(cell.lock().ok().and_then(|mut g| g.take())),
    }
}

/// Starts the front end on `addr` (host:port): binds and listens (an address in use is an error here, said as it was), and runs a thread that owns the runtime for the rest of the process.
/// `make` builds what a request is answered under from the port that was bound (a port 0 is whichever the system gave).
pub(crate) fn serve(addr: &str, make: impl FnOnce(u16) -> Ctx) -> std::io::Result<std::net::SocketAddr> {
    use std::net::ToSocketAddrs;
    let want = addr.to_socket_addrs()?.next().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no address"))?;
    let rt = runtime("glyd-http")?;
    let listener = rt.block_on(async {
        let sock = if want.is_ipv4() { tokio::net::TcpSocket::new_v4()? } else { tokio::net::TcpSocket::new_v6()? };
        #[cfg(unix)]
        sock.set_reuseaddr(true)?;
        sock.bind(want)?;
        sock.listen(BACKLOG)
    })?;
    let bound = listener.local_addr()?;
    let ctx = make(bound.port());
    // (memory freed after requests given back once the server is idle: src/server/trim.rs)
    super::trim::start();
    let ends = until_its_test_ends(&ctx.tx);
    let accept = move || {
        let work = async move {
            loop {
                match listener.accept().await {
                    Ok((sock, from)) => {
                        // (a place among the listener's connections and its address's share: where the listener is full the kept connection that has
                        // waited longest is told to give way and this one waits for its place, a moment at most; past the share, or full with none
                        // giving way, 503 at once, written only as far as the socket takes it without a wait, and the connection let go)
                        let peer = Some(from.ip());
                        let local = sock.local_addr().ok().map(|a| a.ip());
                        let slot = match ctx.conns.admit_within(peer, super::conns::GIVE_WAY).await {
                            Ok(slot) => slot,
                            Err(why) => {
                                crate::ops::refused_for(503, why.reason());
                                let extra = format!("Retry-After: 1\r\nX-Request-Id: {}\r\n", next_id());
                                let out = response_bytes(503, "application/json", &extra, error_body(why.words(), 503).as_bytes());
                                let _ = sock.try_write(&out);
                                continue;
                            }
                        };
                        let ctx = ctx.clone();
                        tokio::spawn(async move {
                            let _ = sock.set_nodelay(true);
                            // (a connection told to give way that has not closed `GIVE_WAY` after is ended here, its socket with it; the place is given
                            // back only after the socket has closed, so that the sockets open never pass the bound)
                            let tell = slot.tell();
                            let mut slot = slot;
                            let place = &mut slot;
                            let work = async move {
                                match ctx.tls.clone() {
                                    // (TLS: the whole handshake within its time, in one of the process's places for handshakes, with the certificate in use
                                    // as the connection comes; a client the handshake refuses, one with no certificate where one is required among them, is
                                    // let go with TLS's alert)
                                    Some(tls) => match tls.accept(sock, ctx.times.handshake).await {
                                        Ok(s) => {
                                            let (rd, wr) = tokio::io::split(s);
                                            connection(rd, wr, peer, local, peer, ctx, place).await;
                                        }
                                        Err(e) => {
                                            if super::logs::of(&ctx.rt).access {
                                                let who = peer.map_or("?".to_string(), |p| p.to_string());
                                                super::logs::say(&ctx.rt, &format!("glyd: {who}: TLS handshake refused: {e}"));
                                            }
                                        }
                                    },
                                    None => {
                                        let (rd, wr) = sock.into_split();
                                        connection(rd, wr, peer, local, peer, ctx, place).await;
                                    }
                                }
                            };
                            tokio::select! {
                                _ = work => {}
                                _ = tell.closed_after() => {}
                            }
                            drop(slot);
                        });
                    }
                    // (out of file descriptors, or a connection reset before it was taken: the next one is tried after a moment)
                    Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
                }
            }
        };
        run(rt, work, ends)
    };
    std::thread::Builder::new().name("glyd-http-accept".into()).spawn(accept).map_err(no_threads)?;
    Ok(bound)
}

/// The one client every connection of the Unix socket is, for the shares of one client (`conns`): an address no peer of a TCP listener has (0.0.0.0), so that the
/// socket's connections hold the share of one client, as a client of one address does, and never another client's.
#[cfg(unix)]
pub(crate) const UNIX_CLIENT: std::net::IpAddr = std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED);

/// Starts the front end on a Unix socket (`listener`, made by `server::unix::bind`): the same connections, bounds, times and answers as `serve`'s, for a client with no address.
/// `make` builds what a request is answered under (no port, no TLS).
#[cfg(unix)]
pub(crate) fn serve_unix(listener: std::os::unix::net::UnixListener, make: impl FnOnce() -> Ctx) -> std::io::Result<()> {
    let rt = runtime("glyd-http")?;
    listener.set_nonblocking(true)?;
    let listener = rt.block_on(async { tokio::net::UnixListener::from_std(listener) })?;
    let ctx = make();
    super::trim::start();
    let ends = until_its_test_ends(&ctx.tx);
    let accept = move || {
        let work = async move {
            loop {
                match listener.accept().await {
                    Ok((sock, _)) => {
                        // (a connection of another account is let go whatever the file system made of the socket's mode; one whose account is not known is too)
                        if !sock.peer_cred().is_ok_and(|c| super::unix::same_account(c.uid())) {
                            continue;
                        }
                        // (a place among the process's connections and the socket's share, as a TCP address has: past it 503 at once, written only as far as the socket
                        // takes it without a wait, and the connection let go)
                        let slot = match ctx.conns.admit_within(Some(UNIX_CLIENT), super::conns::GIVE_WAY).await {
                            Ok(slot) => slot,
                            Err(why) => {
                                crate::ops::refused_for(503, why.reason());
                                let extra = format!("Retry-After: 1\r\nX-Request-Id: {}\r\n", next_id());
                                let out = response_bytes(503, "application/json", &extra, error_body(why.words(), 503).as_bytes());
                                let _ = sock.try_write(&out);
                                continue;
                            }
                        };
                        let ctx = ctx.clone();
                        tokio::spawn(async move {
                            let tell = slot.tell();
                            let mut slot = slot;
                            let place = &mut slot;
                            let work = async move {
                                let (rd, wr) = sock.into_split();
                                connection(rd, wr, None, None, Some(UNIX_CLIENT), ctx, place).await;
                            };
                            tokio::select! {
                                _ = work => {}
                                _ = tell.closed_after() => {}
                            }
                            drop(slot);
                        });
                    }
                    Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
                }
            }
        };
        run(rt, work, ends)
    };
    std::thread::Builder::new().name("glyd-http-accept".into()).spawn(accept).map_err(no_threads)?;
    Ok(())
}

/// The first `\r\n\r\n` in `b`: where the head of a request ends.
fn head_end(b: &[u8]) -> Option<usize> {
    b.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

/// More bytes of the request into `buf`, within `until`; None where the client closed before sending any (a clean end), an error where it was too slow or went mid-request.
async fn read_more<R: AsyncRead + Unpin>(rd: &mut R, buf: &mut Vec<u8>, until: tokio::time::Instant) -> std::result::Result<Option<usize>, Rejected> {
    let mut chunk = [0u8; 16 << 10];
    match tokio::time::timeout_at(until, rd.read(&mut chunk)).await {
        Err(_) => Err((408, "the request was not sent in time".to_string())),
        Ok(Err(e)) => Err((400, e.to_string())),
        Ok(Ok(0)) => Ok(None),
        Ok(Ok(n)) => {
            buf.extend_from_slice(&chunk[..n]);
            Ok(Some(n))
        }
    }
}

/// A number for a request of the process (`REQUESTS`), as the id its answer carries.
pub(super) fn next_id() -> u64 {
    REQUESTS.fetch_add(1, Ordering::SeqCst) + 1
}

/// What a request refused before it reached `dispatch` is said by: where it came from, its method and path where its head was read, and when its connection
/// began; and the id its answer carries (the client's where its head was read and gave one, else a number of the server's).
struct Refused<'a> {
    ctx: &'a Ctx,
    peer: Option<std::net::IpAddr>,
    began: std::time::Instant,
}

impl Refused<'_> {
    /// A refusal of a request whose head was read, its answer `body` with `extra` header lines, written whole with its id, and said in the access log.
    async fn answer<W: AsyncWrite + Unpin>(&self, wr: &mut W, code: u16, extra: &str, body: &str, head: &Head) {
        let rid = answer_id(head.request_id.as_deref(), next_id());
        let out = response_bytes(code, "application/json", &format!("{extra}X-Request-Id: {rid}\r\n"), body.as_bytes());
        let _ = timeout(WRITE_TIMEOUT, wr.write_all(&out)).await;
        if super::logs::of(&self.ctx.rt).access {
            let path = head.path.split('?').next().unwrap_or("");
            super::logs::say(&self.ctx.rt, &access_line(self.peer, &head.method, path, Some(code), self.began.elapsed(), &rid, None));
        }
    }

    /// The refusal written whole with its id, and said in the access log where it is on.
    async fn say<W: AsyncWrite + Unpin>(&self, wr: &mut W, code: u16, why: &str, head: Option<&Head>) {
        let rid = answer_id(head.and_then(|h| h.request_id.as_deref()), next_id());
        let out = response_bytes(code, "application/json", &format!("X-Request-Id: {rid}\r\n"), error_body(why, code).as_bytes());
        let _ = timeout(WRITE_TIMEOUT, wr.write_all(&out)).await;
        if super::logs::of(&self.ctx.rt).access {
            let (method, path) = head.map_or(("-", "-"), |h| (h.method.as_str(), h.path.split('?').next().unwrap_or("")));
            super::logs::say(&self.ctx.rt, &access_line(self.peer, method, path, Some(code), self.began.elapsed(), &rid, None));
        }
    }
}

/// After an answer that was sent before the request was read to its end: the end of what this side sends, and what the client still sends read for a few seconds, so that the answer is not lost
/// to a reset while the client is writing.
async fn drain<R: AsyncRead + Unpin, W: AsyncWrite + Unpin>(rd: &mut R, wr: &mut W) {
    let _ = wr.shutdown().await;
    let end = tokio::time::Instant::now() + Duration::from_secs(3);
    let mut sink = [0u8; 16 << 10];
    while let Ok(Ok(n)) = tokio::time::timeout_at(end, rd.read(&mut sink)).await {
        if n == 0 {
            break;
        }
    }
}

/// What the head of an answer says that decides whether the connection may carry another request.
struct Framing {
    /// The body's length where the answer says it (`Content-Length`), and it is not a chunked one.
    length: Option<usize>,
    /// The head, with its `Connection: close` made `keep-alive` where the connection is kept.
    head: Vec<u8>,
    /// The length the answer states, kept or not (its whole write's deadline is from it: `whole_write`).
    stated: Option<usize>,
}

/// The head of an answer (up to and including its blank line) read for how its body is framed; `keep` says the request wanted the connection kept.
fn framing(head: &[u8], keep: bool, head_request: bool) -> Framing {
    let text = String::from_utf8_lossy(head);
    let mut length = None;
    let mut chunked = false;
    for l in text.lines().skip(1) {
        let low = l.to_ascii_lowercase();
        if let Some(v) = low.strip_prefix("content-length:") {
            length = v.trim().parse().ok();
        } else if low.starts_with("transfer-encoding:") && low.contains("chunked") {
            chunked = true;
        }
    }
    let kept = keep && !chunked && length.is_some();
    // (an answer to HEAD says a length and sends none)
    let length = if head_request { Some(0) } else { length.filter(|_| !chunked) };
    let head = if kept { text.replacen("Connection: close", "Connection: keep-alive", 1).into_bytes() } else { head.to_vec() };
    Framing { length: length.filter(|_| kept), stated: length, head }
}

/// One connection, for as many requests as it keeps: its socket's halves (or its TLS stream's), the address it came from, and the client its requests are counted
/// as in the shares (`counted`: its address; for a connection that has none, the Unix socket's, the one client every connection of the socket is: `UNIX_CLIENT`).
async fn connection<R: AsyncRead + Unpin, W: AsyncWrite + Unpin>(
    mut rd: R,
    mut wr: W,
    peer: Option<std::net::IpAddr>,
    local: Option<std::net::IpAddr>,
    counted: Option<std::net::IpAddr>,
    ctx: Ctx,
    slot: &mut super::conns::Slot,
) {
    let mut buf: Vec<u8> = Vec::new();
    let mut first = true;
    loop {
        let refused = Refused { ctx: &ctx, peer, began: std::time::Instant::now() };
        // the head: a first request has HEAD_TIMEOUT from the connection's opening, and a later one waits for IDLE for its first byte and has HEAD_TIMEOUT from it (what the client sent while
        // the last answer was written is its beginning already)
        let mut started = !buf.is_empty() || first;
        let mut until = tokio::time::Instant::now() + if started { ctx.times.head } else { ctx.times.idle };
        let end = loop {
            if let Some(e) = head_end(&buf) {
                break e;
            }
            if buf.len() > MAX_HEAD {
                crate::ops::refused(431);
                refused.say(&mut wr, 431, &format!("the request's header block is over {} KiB", MAX_HEAD >> 10), None).await;
                return drain(&mut rd, &mut wr).await;
            }
            // (a kept connection that waits for its next request is closed when the drain begins, its client opening its next one to a ready replica,
            // and where the listener is full and it has waited longest it gives way to a new one)
            let more = if started {
                read_more(&mut rd, &mut buf, until).await
            } else {
                let idle = slot.idle();
                let r = tokio::select! {
                    r = read_more(&mut rd, &mut buf, until) => Some(r),
                    _ = ctx.life.drain_begun() => return,
                    _ = idle.told() => None,
                };
                // (told to give way, even in the moment its next request came: it closes, and its client sends that request on a new connection)
                if idle.leave() {
                    return;
                }
                match r {
                    Some(r) => r,
                    None => return,
                }
            };
            match more {
                Ok(Some(_)) if !started => {
                    started = true;
                    until = tokio::time::Instant::now() + ctx.times.head;
                }
                Ok(Some(_)) => {}
                Ok(None) => return,
                Err((code, why)) => {
                    // (an idle connection that is closed after its time is not answered: nothing was asked)
                    if started {
                        crate::ops::refused(code);
                        refused.say(&mut wr, code, &why, None).await;
                    }
                    return;
                }
            }
        };
        let head_bytes: Vec<u8> = buf.drain(..end).collect();
        let h = match read_head(&mut Cursor::new(&head_bytes[..])) {
            Ok(Some(h)) => h,
            Ok(None) => return,
            Err((code, why)) => {
                crate::ops::refused(code);
                refused.say(&mut wr, code, &why, None).await;
                return drain(&mut rd, &mut wr).await;
            }
        };
        // (the operator's bound of a body: `--max-body-bytes`)
        let most = ctx.rt.admission().max_body;
        if h.len > most {
            crate::ops::refused(413);
            refused.say(&mut wr, 413, &format!("the request's body is over {}", body_bound(most)), Some(&h)).await;
            return drain(&mut rd, &mut wr).await;
        }
        // (what refuses the request whatever its body says, before the body is read: its Host and Origin, and the key where its route needs one; a request
        // so refused holds none of the bodies' budget)
        if let Some((code, extra, body)) = before_the_body(&h, &ctx) {
            ctx.rt.figures.refused(code);
            refused.answer(&mut wr, code, &extra, &body, &h).await;
            return drain(&mut rd, &mut wr).await;
        }
        // (and where the model runs on a cluster, a token the cluster does not take: src/server/afar.rs)
        if let Some((code, extra, body)) = super::afar::before_the_body(&h, &ctx).await {
            ctx.rt.figures.refused(code);
            refused.answer(&mut wr, code, &extra, &body, &h).await;
            return drain(&mut rd, &mut wr).await;
        }
        // (the client the request is counted as: the caller `glyd service` verified for a request it passes on, from this computer's own address with this
        // account's secret (#1130), else the connection's own address; the connection's place and the body's bytes go to that client's share, past it 503)
        let auth = h.auth.clone().or_else(|| h.x_api_key.as_ref().map(|k| format!("Bearer {k}")));
        let client = crate::service::caller_check(peer, ctx.port, h.caller.as_deref(), h.request_id.as_deref(), auth.as_deref());
        // (the cache scope that Glyd Code's door, or the service after it, put the request into, by a line signed for this very request)
        let scope = crate::service::scope_check(ctx.port, &h.method, &h.path, (!h.chunked).then_some(h.len), h.scope.as_deref());
        if h.caller.is_some() {
            super::conns::CALLER_LINES[usize::from(client.is_none())].fetch_add(1, Ordering::Relaxed);
        }
        if let Err(why) = slot.rekey(client.or(counted)) {
            crate::ops::refused_for(503, why.reason());
            refused.answer(&mut wr, 503, "Retry-After: 1\r\n", &error_body(why.words(), 503), &h).await;
            return drain(&mut rd, &mut wr).await;
        }
        let lower = String::from_utf8_lossy(&head_bytes).to_ascii_lowercase();
        // (a connection is kept only for a client that asks for it, as the browsers, requests, httpx and the OpenAI SDKs do: a client that sends no word of it may read to the end of the connection
        // for its answer, as the server this replaces let every client do)
        let wants_close = lower.contains("\r\nconnection: close") || !lower.contains("\r\nconnection: keep-alive");
        if h.expect {
            let _ = timeout(WRITE_TIMEOUT, wr.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")).await;
        }
        // the body, within the time of the head's end; each byte that arrives is taken out of what the server holds of bodies (held until the answer ends), so that a client that says a length it
        // does not send holds nothing for it, and one that sends it holds what it sent
        let until = tokio::time::Instant::now() + ctx.times.body;
        let mut share: Option<tokio::sync::OwnedSemaphorePermit> = None;
        let mut held = 0usize;
        // (a body in chunks is put together as it comes: `buf` holds what is not read of it, and at its end the beginning of the next request)
        let (mut chunks, mut body) = (h.chunked.then(super::chunked::Chunked::new), Vec::new());
        loop {
            let whole = match chunks.as_mut().map(|c| c.take(&mut buf, &mut body, most)) {
                None => buf.len() >= h.len,
                Some(Ok(end)) => end,
                Some(Err((code, why))) => {
                    crate::ops::refused(code);
                    refused.say(&mut wr, code, &why, Some(&h)).await;
                    return drain(&mut rd, &mut wr).await;
                }
            };
            let have = if h.chunked { body.len() } else { buf.len().min(h.len) };
            // (the address's share of the bodies first: past it, 503 at once, the rest of the budget left to other clients)
            if have > held && !slot.hold_body(have - held) {
                crate::ops::refused_for(503, "address_bodies");
                let rid = answer_id(h.request_id.as_deref(), next_id());
                let out = response_bytes(
                    503,
                    "application/json",
                    &format!("Retry-After: 1\r\nX-Request-Id: {rid}\r\n"),
                    error_body("this address holds as many request bodies as the server takes from one: try again", 503).as_bytes(),
                );
                let _ = timeout(WRITE_TIMEOUT, wr.write_all(&out)).await;
                return drain(&mut rd, &mut wr).await;
            }
            if have > held {
                match tokio::time::timeout_at(until, BODY_BUDGET.clone().acquire_many_owned((have - held) as u32)).await {
                    Ok(Ok(p)) => match share.as_mut() {
                        Some(s) => s.merge(p),
                        None => share = Some(p),
                    },
                    _ => {
                        crate::ops::refused_for(503, "bodies");
                        let rid = answer_id(h.request_id.as_deref(), next_id());
                        let out = response_bytes(
                            503,
                            "application/json",
                            &format!("Retry-After: 1\r\nX-Request-Id: {rid}\r\n"),
                            error_body("the server holds as many request bodies as it takes: try again", 503).as_bytes(),
                        );
                        let _ = timeout(WRITE_TIMEOUT, wr.write_all(&out)).await;
                        return;
                    }
                }
                held = have;
            }
            if whole {
                break;
            }
            match read_more(&mut rd, &mut buf, until).await {
                Ok(Some(_)) => {}
                Ok(None) => return,
                Err((code, why)) => {
                    crate::ops::refused(code);
                    refused.say(&mut wr, code, &why, Some(&h)).await;
                    return;
                }
            }
        }
        // (the body's count goes with the body to its request: a route that lets the body go gives the count back, #1443; else it is held until the answer ends)
        let held = slot.body_held(share);
        let body: Vec<u8> = if h.chunked { body } else { buf.drain(..h.len).collect() };
        let head_request = h.method == "HEAD";
        let mut req = super::req_held(h, body, held);
        req.scope = scope;
        req.most = most;
        req.peer = peer;
        req.local = local;
        // (a connection with no address is counted as its listener's one client everywhere the client is read: the shares of media, platform bytes and stored
        // responses; `peer`, which the requests that manage the server read, stays none)
        req.client = client.or(counted.filter(|_| peer.is_none()));
        let id = next_id();
        // (the id its answer carries: the client's X-Request-Id where it is one to echo, else the server's own number for it, which a reply's id has; its
        // spans and its log lines say it too)
        let rid = answer_id(req.request_id.as_deref(), id);
        let logs = super::logs::of(&ctx.rt).for_one(client.is_some());
        let (method, path, received) = (req.method.clone(), req.path.split('?').next().unwrap_or("").to_string(), req.received);
        // (the request's body, where the operator turned that on: it holds the users' text; no header is said)
        if logs.requests {
            super::logs::say(&ctx.rt, &super::logs::request_line(&rid, &method, &path, &req.body.get(), &req.coding, logs.max_len));
        }
        // (the answer's body as it is written, kept as far as the log says it, where the operator turned that on)
        let keep_out = if logs.outputs { logs.max_len.saturating_mul(4).saturating_add(256) } else { 0 };
        let (mut out_body, mut out_chunked) = (Vec::new(), false);
        let mut status: Option<u16> = None;
        let (piped, mut rx, gone) = Piped::new();
        let ctx2 = ctx.clone();
        // (what answers runs on a thread: it writes with a blocking send, and the handlers of an answer that is generated wait for its pieces)
        if let Err(back) = on_a_thread((piped, req), move |(piped, req)| dispatch(Box::new(piped), req, &ctx2, id)) {
            crate::ops::refused_for(503, "threads");
            if let Some((piped, _)) = back {
                let body = error_body("the server cannot start another thread for this request: try again", 503);
                piped.say_now(response_bytes(503, "application/json", "Retry-After: 1\r\n", body.as_bytes()));
            }
        }
        // the answer, as it is written, while the client is watched for going (what it sends meanwhile is the next request's beginning)
        let mut state = Answer::Waiting(Vec::new());
        let mut body_left: Option<usize> = None;
        let mut tmp = [0u8; 4096];
        let mut keep = false;
        let mut client_ok = true;
        // (an answer of a stated length is written whole by a deadline from its head, `whole_write`: a client that reads a byte at a time does not hold it,
        // its thread and its counted bytes past that; an answer that streams is held to each write's time, as it is paced by what makes it)
        let mut until: Option<tokio::time::Instant> = None;
        loop {
            tokio::select! {
                chunk = rx.recv() => {
                    let Some(chunk) = chunk else { break };
                    let out: Vec<u8> = match &mut state {
                        Answer::Waiting(pending) => {
                            pending.extend_from_slice(&chunk);
                            let Some(e) = head_end(pending) else { continue };
                            let all = std::mem::take(pending);
                            // (while the server leaves, no connection is kept: each answer says Connection: close)
                            let f = framing(&all[..e], !wants_close && !ctx.life.leaving(), head_request);
                            keep = f.length.is_some();
                            body_left = f.length.map(|l| l.saturating_sub(all.len() - e));
                            until = f.stated.and_then(|l| whole_write(&ctx.times, l)).map(|d| tokio::time::Instant::now() + d);
                            status = std::str::from_utf8(&all[..e]).ok().and_then(|h| h.split(' ').nth(1)).and_then(|c| c.parse().ok());
                            if keep_out > 0 {
                                out_chunked = String::from_utf8_lossy(&all[..e]).to_ascii_lowercase().contains("\r\ntransfer-encoding: chunked");
                                out_body.extend_from_slice(&all[e..all.len().min(e + keep_out)]);
                            }
                            let mut o = f.head;
                            // (the answer says the request's id, before its head's blank line)
                            o.truncate(o.len().saturating_sub(2));
                            o.extend_from_slice(format!("X-Request-Id: {rid}\r\n\r\n").as_bytes());
                            if !head_request {
                                o.extend_from_slice(&all[e..]);
                            }
                            state = Answer::Sent;
                            o
                        }
                        Answer::Sent => {
                            if let Some(l) = body_left.as_mut() {
                                *l = l.saturating_sub(chunk.len());
                            }
                            let room = keep_out.saturating_sub(out_body.len());
                            out_body.extend_from_slice(&chunk[..chunk.len().min(room)]);
                            chunk
                        }
                    };
                    // (past the whole write's deadline, nothing more is written: a write that the socket takes at once would not time out)
                    if until.is_some_and(|u| tokio::time::Instant::now() >= u) {
                        client_ok = false;
                        break;
                    }
                    let each = tokio::time::Instant::now() + ctx.times.write;
                    let by = until.map_or(each, |u| u.min(each));
                    if tokio::time::timeout_at(by, wr.write_all(&out)).await.map_or(true, |r| r.is_err()) {
                        client_ok = false;
                        break;
                    }
                    if body_left == Some(0) {
                        break;
                    }
                }
                n = rd.read(&mut tmp) => match n {
                    Ok(0) | Err(_) => {
                        // the client closed its end: nothing more is written to it, and what answers it is told (its writes end, and its sequence is cancelled)
                        client_ok = false;
                        break;
                    }
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if buf.len() > PIPELINE_CAP {
                            // (more than the beginning of a next request, sent while an answer is made: the connection is let go, and what answers it is told)
                            client_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        // (the access line, with the tokens the request's sequences counted; and the answer's body where the operator turned that on)
        if logs.access {
            let tokens = super::logs::take(id);
            super::logs::say(&ctx.rt, &access_line(client.or(peer), &method, &path, status, received.elapsed(), &rid, tokens));
        }
        if logs.outputs {
            let text = if out_chunked { super::logs::dechunk(&out_body) } else { out_body };
            super::logs::say(&ctx.rt, &super::logs::output_line(&rid, status, &text, logs.max_len));
        }
        if !client_ok {
            gone.store(true, Ordering::Relaxed);
            return;
        }
        drop(rx);
        if !(keep && body_left == Some(0)) {
            let _ = wr.shutdown().await;
            return;
        }
        // (the request's answer has ended: what its body held of its address's share is given back)
        slot.release_body();
        first = false;
    }
}

enum Answer {
    /// The answer's bytes so far, before its head is whole.
    Waiting(Vec<u8>),
    Sent,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A listener's runtime that panics as it starts, or never comes back, is an error in words, in time; one that starts, or fails with its own error, is as it was.
    #[test]
    fn a_runtime_that_cannot_start_is_said_and_never_waited_for() {
        let refused = |r: std::io::Result<u8>| r.unwrap_err().to_string().contains("no more threads");
        assert!(refused(started(|| panic!("OS can't spawn worker thread"), Duration::from_secs(60))));
        let t = std::time::Instant::now();
        let (hold, held) = std::sync::mpsc::channel::<()>();
        assert!(refused(started(move || Ok(held.recv().map_or(1, |_| 2)), Duration::from_millis(50))));
        assert!(t.elapsed() < Duration::from_secs(30));
        drop(hold);
        // (a panic of the start is caught on purpose: `crash` writes none of it down)
        assert!(started(|| Ok(crate::crash::is_expected()), Duration::from_secs(60)).unwrap());
        let own = started::<u8>(|| Err(std::io::ErrorKind::AddrInUse.into()), Duration::from_secs(60));
        assert_eq!(own.unwrap_err().kind(), std::io::ErrorKind::AddrInUse);
    }

    /// A request the runtime has no thread for comes back whole, to be answered, and is not run later (here there is no runtime at all, which tokio refuses the same way: with a panic).
    #[test]
    fn a_request_there_is_no_thread_for_is_given_back() {
        let ran = Arc::new(AtomicBool::new(false));
        let r = ran.clone();
        let (piped, mut rx, _) = Piped::new();
        let back = on_a_thread((piped, 7), move |_| r.store(true, Ordering::Relaxed)).unwrap_err();
        let (piped, n) = back.unwrap();
        piped.say_now(b"HTTP/1.1 503 ".to_vec());
        assert_eq!((n, rx.blocking_recv(), rx.blocking_recv()), (7, Some(b"HTTP/1.1 503 ".to_vec()), None));
        assert!(!ran.load(Ordering::Relaxed));
        // and with a runtime it is run
        let rt = runtime("glyd-test").unwrap();
        let (tx, got) = std::sync::mpsc::channel();
        rt.block_on(async { on_a_thread(8, move |n| tx.send(n).unwrap()).unwrap() });
        assert_eq!(got.recv_timeout(Duration::from_secs(30)), Ok(8));
    }

    /// A test's server answers while the test runs and is gone after it, its engine's thread with it.
    #[test]
    fn a_tests_server_ends_with_the_test() {
        let addr = std::thread::spawn(|| {
            let addr = super::super::tests::serve_fake(super::super::tests::Fake::new(64, 32), None, 1);
            std::net::TcpStream::connect(addr).unwrap();
            addr
        });
        let addr = addr.join().unwrap();
        let t = std::time::Instant::now();
        while std::net::TcpStream::connect(addr).is_ok() {
            assert!(t.elapsed() < Duration::from_secs(30), "the server outlives its test");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
