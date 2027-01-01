//! What the server says of each request on the standard error (#587). The access log (`--access-log`): where the request came from, its method and path, its
//! status, its time, its id and its tokens (no query, no header, no body). And, off unless the operator turns them on, the requests' bodies
//! (`--enable-log-requests`) and the answers' bodies (`--enable-log-outputs`), each cut at `--max-log-len` characters: these hold the users' text. No header
//! is ever said: not an API key, not an Authorization, not a cookie. vLLM's flags have these names (`--enable-log-requests`, `--enable-log-outputs`,
//! `--max-log-len`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

/// What is said of each request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Logs {
    /// The access line (`--access-log`).
    pub access: bool,
    /// The request's body (`--enable-log-requests`).
    pub requests: bool,
    /// The answer's body (`--enable-log-outputs`).
    pub outputs: bool,
    /// The most characters of a body said (`--max-log-len`).
    pub max_len: usize,
    /// Only of the requests that a service passes on: this is a model's server that one started, and what the service asks for itself (whether it is up, what it has) is nobody's.
    pub passed: bool,
}

impl Logs {
    /// What is said of one request; `caller`: a service passed it on, with who asked.
    pub fn for_one(self, caller: bool) -> Logs {
        if self.passed && !caller {
            Logs { max_len: self.max_len, ..Logs::default() }
        } else {
            self
        }
    }
}

/// The characters of a body said where `--max-log-len` is not given.
pub const MAX_LEN: usize = 2048;

impl Default for Logs {
    fn default() -> Logs {
        Logs { access: false, requests: false, outputs: false, max_len: MAX_LEN, passed: false }
    }
}

static ACCESS: AtomicBool = AtomicBool::new(false);
static REQUESTS: AtomicBool = AtomicBool::new(false);
static OUTPUTS: AtomicBool = AtomicBool::new(false);
static PASSED: AtomicBool = AtomicBool::new(false);
static LEN: AtomicUsize = AtomicUsize::new(MAX_LEN);

/// What this process says of its requests (`glyd serve` sets it once, before it listens).
pub fn set(l: Logs) {
    ACCESS.store(l.access, Relaxed);
    REQUESTS.store(l.requests, Relaxed);
    OUTPUTS.store(l.outputs, Relaxed);
    PASSED.store(l.passed, Relaxed);
    LEN.store(l.max_len, Relaxed);
}

/// The tests' servers' own settings, by their runtime context (a test's server says what it is told, not what another test set).
#[cfg(test)]
static HERE: Mutex<Vec<(usize, Logs)>> = Mutex::new(Vec::new());

fn key(rt: &crate::runtime::context::Context) -> usize {
    rt as *const _ as usize
}

/// What the server of the model of `rt` says of its requests.
pub fn of(rt: &crate::runtime::context::Context) -> Logs {
    #[cfg(test)]
    if let Some((_, l)) = HERE.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == key(rt)) {
        return *l;
    }
    let _ = key(rt);
    Logs {
        access: ACCESS.load(Relaxed),
        requests: REQUESTS.load(Relaxed),
        outputs: OUTPUTS.load(Relaxed),
        max_len: LEN.load(Relaxed),
        passed: PASSED.load(Relaxed),
    }
}

/// A test's server's settings.
#[cfg(test)]
pub(crate) fn set_for(rt: &crate::runtime::context::Context, l: Logs) {
    let mut h = HERE.lock().unwrap_or_else(|e| e.into_inner());
    h.retain(|(k, _)| *k != key(rt));
    h.push((key(rt), l));
}

/// Whether a request's tokens are counted for its access line (`tally`): where the access log is on.
pub fn counting() -> bool {
    #[cfg(test)]
    if HERE.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(_, l)| l.access) {
        return true;
    }
    ACCESS.load(Relaxed)
}

/// The tokens of the requests that run, by the server's number for each (`otel::Caller::n`): (prompt, generated), its sequences' together. At most `TALLIES`,
/// the oldest let go past it (a request whose answer never ended).
static TALLY: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
const TALLIES: usize = 4096;

/// A sequence of request `n` ended: its prompt's and its generated tokens are the request's (`otel::record`).
pub fn tally(n: u64, prompt: u64, generated: u64) {
    if !counting() {
        return;
    }
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    match t.iter_mut().find(|x| x.0 == n) {
        Some(x) => {
            x.1 += prompt;
            x.2 += generated;
        }
        None => {
            if t.len() >= TALLIES {
                t.remove(0);
            }
            t.push((n, prompt, generated));
        }
    }
}

/// Request `n`'s tokens (prompt, generated), taken: None where no sequence of it ended (a request answered without the model).
pub fn take(n: u64) -> Option<(u64, u64)> {
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let i = t.iter().position(|x| x.0 == n)?;
    let (_, p, g) = t.remove(i);
    Some((p, g))
}

/// The lines said by the tests' servers, with their runtime context's key.
#[cfg(test)]
static SAID: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// A line said of a request of the server of `rt`, on the standard error.
pub fn say(rt: &crate::runtime::context::Context, line: &str) {
    eprintln!("{line}");
    #[cfg(test)]
    SAID.lock().unwrap_or_else(|e| e.into_inner()).push((key(rt), line.to_string()));
    let _ = key(rt);
}

/// What a test's server has said of its requests.
#[cfg(test)]
pub(crate) fn said(rt: &crate::runtime::context::Context) -> Vec<String> {
    SAID.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(k, _)| *k == key(rt)).map(|(_, l)| l.clone()).collect()
}

/// A body as the log says it: its text (UTF-8, a byte that is not read as `?`), its first `most` characters, between quotes, with every character that could
/// break the line or forge another written as an escape (`\n`, `\"`, `\u{1b}`), and how much was left out.
pub fn quoted(body: &[u8], most: usize) -> String {
    let text = String::from_utf8_lossy(body);
    let total = text.chars().count();
    let mut o = String::with_capacity(most.min(total) + 16);
    o.push('"');
    for c in text.chars().take(most) {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') => o.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    if total > most {
        o.push_str(&format!(" (its first {most} of {total} characters)"));
    }
    o
}

/// A chunked body's data (RFC 9112's chunked coding taken off), as far as `b` holds it whole.
pub fn dechunk(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(eol) = b[at..].windows(2).position(|w| w == b"\r\n") {
        let size = std::str::from_utf8(&b[at..at + eol]).ok().and_then(|l| usize::from_str_radix(l.split(';').next().unwrap_or("").trim(), 16).ok());
        let Some(size) = size.filter(|n| *n > 0) else { break };
        let from = at + eol + 2;
        let to = (from + size).min(b.len());
        out.extend_from_slice(&b[from..to]);
        if to < from + size {
            break;
        }
        at = to + 2;
        if at > b.len() {
            break;
        }
    }
    out
}

/// The line of a request's body (`--enable-log-requests`): its id, method and path, and its body as `quoted` says it; a body that came compressed is said by its
/// coding and size alone.
pub fn request_line(id: &str, method: &str, path: &str, body: &[u8], coding: &str, most: usize) -> String {
    let clean = |t: &str| t.chars().map(|c| if c.is_ascii_graphic() { c } else { '?' }).collect::<String>();
    let what = if coding.is_empty() || coding.eq_ignore_ascii_case("identity") {
        quoted(body, most)
    } else {
        format!("({} bytes, {} coded: not said)", body.len(), clean(coding))
    };
    format!("glyd: request id={id} \"{} {}\" body: {what}", clean(method), clean(path))
}

/// The line of an answer's body (`--enable-log-outputs`): its id, its status and its body (the chunked coding taken off) as `quoted` says it.
pub fn output_line(id: &str, status: Option<u16>, body: &[u8], most: usize) -> String {
    format!("glyd: output id={id} {} body: {}", status.map_or("-".to_string(), |s| s.to_string()), quoted(body, most))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model's server that a service started writes down what somebody asked, and not what the service asks for itself.
    #[test]
    fn what_a_service_asks_for_itself_is_not_written_down() {
        let all = Logs { access: true, requests: true, outputs: true, max_len: 7, passed: false };
        let theirs = Logs { passed: true, ..all };
        assert_eq!([all.for_one(false), all.for_one(true), theirs.for_one(true)], [all, all, theirs]);
        assert_eq!(theirs.for_one(false), Logs { max_len: 7, ..Logs::default() });
    }

    #[test]
    fn a_body_is_said_cut_and_with_nothing_that_breaks_the_line() {
        assert_eq!(quoted(b"hello", 10), "\"hello\"");
        assert_eq!(quoted("a\"b\\c\nd\r\te\u{1b}[31m\u{2028}".as_bytes(), 100), "\"a\\\"b\\\\c\\nd\\r\\te\\u{1b}[31m\\u{2028}\"");
        assert_eq!(quoted("héllo wörld".as_bytes(), 5), "\"héllo\" (its first 5 of 11 characters)");
        assert_eq!(quoted(&[0xff, b'a'], 5), "\"\u{fffd}a\"");
        assert_eq!(
            request_line("job-1", "POST", "/v1/chat/completions", br#"{"messages":[{"role":"user","content":"hi"}]}"#, "", 30),
            "glyd: request id=job-1 \"POST /v1/chat/completions\" body: \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"c\" (its first 30 of 45 characters)"
        );
        assert_eq!(request_line("7", "POST", "/v1/x", &[1, 2, 3], "gzip", 30), "glyd: request id=7 \"POST /v1/x\" body: (3 bytes, gzip coded: not said)");
        assert_eq!(output_line("7", Some(200), b"{}", 30), "glyd: output id=7 200 body: \"{}\"");
    }

    #[test]
    fn a_chunked_body_is_read_back_as_far_as_it_is_whole() {
        assert_eq!(dechunk(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"), b"hello world");
        assert_eq!(dechunk(b"5;ext=1\r\nhello\r\n"), b"hello");
        assert_eq!(dechunk(b"5\r\nhel"), b"hel");
        assert_eq!(dechunk(b"zz\r\nhello\r\n"), b"");
        assert_eq!(dechunk(b""), b"");
    }

    /// A request to `addr` with `headers` and its whole answer: (the status, the answer's head, its body).
    fn send(addr: std::net::SocketAddr, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String, String) {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let mut req = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n", body.len());
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        c.write_all(format!("{req}\r\n{body}").as_bytes()).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        let (head, body) = out.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), head.to_string(), body.to_string())
    }

    /// A made-up model's server with its own context, its key `KEY`, its logs as `logs` say.
    fn served(logs: Logs) -> (std::net::SocketAddr, std::sync::Arc<crate::runtime::context::Context>) {
        let rt = crate::runtime::context::Context::new();
        set_for(&rt, logs);
        let addr = crate::server::tests::serve_fake_in(crate::server::tests::Fake::new(64, 32), None, 2, false, Some(KEY), &[], rt.clone());
        (addr, rt)
    }

    const KEY: &str = "sekrit-key-0123456789";

    /// With the default settings and the access log on, no log line holds a prompt's text, a reply's text or the key: the line says the method, the path, the
    /// status, the time, the id its answer carried and the tokens (prompt/generated), and nothing else of the request.
    #[test]
    fn by_default_no_log_holds_a_prompt_a_reply_or_a_key() {
        let (addr, rt) = served(Logs { access: true, ..Logs::default() });
        let auth = format!("Bearer {KEY}");
        let (code, head, body) =
            send(addr, "/v1/completions?api_key=q", &[("Authorization", &auth), ("X-Request-Id", "job-1")], r#"{"prompt":" w7 w8 w9","max_tokens":3}"#);
        assert!(code == 200 && head.contains("X-Request-Id: job-1"), "{head}");
        let reply = crate::server::tests::at(&glyd_gpu::json::parse(&body).unwrap(), &["choices", "0", "text"]).as_str().unwrap().to_string();
        assert!(!reply.trim().is_empty());
        let lines = said(&rt);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert!(line.starts_with("glyd: access 127.0.0.1 \"POST /v1/completions\" 200 ") && line.contains(" id=job-1 tokens="), "{line}");
        let tokens = line.split(" tokens=").nth(1).unwrap();
        let (p, g) = tokens.split_once('/').unwrap();
        assert!(p.parse::<u64>().unwrap() >= 3 && g == "3", "{line}");
        for secret in ["w7", reply.trim(), KEY, "api_key", "Bearer"] {
            assert!(!line.contains(secret), "{secret:?} in {line}");
        }
        // (a request refused before it reached a handler, its body over the bound: its answer and its line carry an id too)
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: job-big\r\nContent-Length: 999999999999\r\n\r\n").unwrap();
        let mut out = String::new();
        let _ = c.read_to_string(&mut out);
        assert!(out.starts_with("HTTP/1.1 413") && out.contains("X-Request-Id: job-big\r\n"), "{out}");
        assert!(said(&rt).iter().any(|l| l.contains("\"POST /v1/completions\" 413 ") && l.contains(" id=job-big tokens=-")), "{:?}", said(&rt));
    }

    /// With the switches on, the request's body and the answer's are said, each cut at `max_len` characters, under the same id as the access line; the key
    /// (a header) is still in no line.
    #[test]
    fn the_switches_say_the_bodies_cut_and_never_a_header() {
        let (addr, rt) = served(Logs { access: true, requests: true, outputs: true, max_len: 40, passed: false });
        let auth = format!("Bearer {KEY}");
        let (code, _, body) = send(addr, "/v1/completions", &[("Authorization", &auth), ("X-Request-Id", "job-2")], r#"{"prompt":" w7 w8 w9","max_tokens":3}"#);
        assert_eq!(code, 200);
        let lines = said(&rt);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[0], "glyd: request id=job-2 \"POST /v1/completions\" body: \"{\\\"prompt\\\":\\\" w7 w8 w9\\\",\\\"max_tokens\\\":3}\"");
        assert!(lines[1].starts_with("glyd: access 127.0.0.1 \"POST /v1/completions\" 200 ") && lines[1].contains(" id=job-2 tokens="), "{lines:?}");
        let cut: String = body.chars().take(40).collect();
        assert!(
            lines[2].starts_with("glyd: output id=job-2 200 body: \"")
                && lines[2].ends_with(&format!(" (its first 40 of {} characters)", body.chars().count())),
            "{}",
            lines[2]
        );
        assert!(lines[2].contains(&quoted(cut.as_bytes(), 40)[1..30]), "{} / {cut}", lines[2]);
        assert!(lines.iter().all(|l| !l.contains(KEY) && !l.contains("Bearer")), "{lines:?}");
        // (a streamed answer's chunked coding is taken off)
        let (code, _, _) = send(addr, "/v1/completions", &[("Authorization", &auth)], r#"{"prompt":" w7","max_tokens":2,"stream":true}"#);
        assert_eq!(code, 200);
        let last = said(&rt).pop().unwrap();
        assert!(last.contains(" body: \"data: {"), "{last}");
    }

    /// A request with a caller's `traceparent`, `tracestate` and `X-Request-Id` shows in a collector as a child of the caller's span, in its trace, with its
    /// trace state and the request's id; the access line says the same id.
    #[test]
    fn a_callers_trace_continues_and_the_id_is_in_the_span_and_the_log() {
        let col = crate::otel::testing::installed();
        let (addr, rt) = served(Logs { access: true, ..Logs::default() });
        let auth = format!("Bearer {KEY}");
        let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let headers = [
            ("Authorization", auth.as_str()),
            ("X-Request-Id", "job-trace-1"),
            ("traceparent", tp),
            ("tracestate", "congo=t61rcWkgMzE, rojo=00f067aa0ba902b7"),
        ];
        assert_eq!(send(addr, "/v1/completions", &headers, r#"{"prompt":" w7","max_tokens":2}"#).0, 200);
        crate::otel::flush(std::time::Duration::from_secs(5));
        let spans: Vec<serde_json::Value> = col
            .bodies
            .lock()
            .unwrap()
            .iter()
            .flat_map(|(b, _)| serde_json::from_str::<serde_json::Value>(b).unwrap()["resourceSpans"][0]["scopeSpans"][0]["spans"].as_array().unwrap().clone())
            .collect();
        let id_of = |sp: &serde_json::Value| {
            sp["attributes"].as_array().and_then(|a| a.iter().find(|x| x["key"] == "gen_ai.request.id").map(|x| x["value"]["stringValue"].clone()))
        };
        let root = spans.iter().find(|sp| sp["name"] == "glyd.request" && id_of(sp) == Some("job-trace-1".into())).expect("the request's span");
        assert_eq!(
            (root["traceId"].as_str(), root["parentSpanId"].as_str(), root["traceState"].as_str()),
            (Some("4bf92f3577b34da6a3ce929d0e0e4736"), Some("00f067aa0ba902b7"), Some("congo=t61rcWkgMzE,rojo=00f067aa0ba902b7"))
        );
        let kids = spans.iter().filter(|sp| sp["parentSpanId"] == root["spanId"]).count();
        assert_eq!(kids, 3, "queue, prefill and decode beneath it");
        assert!(said(&rt).iter().any(|l| l.contains(" id=job-trace-1 tokens=")), "{:?}", said(&rt));
    }

    #[test]
    fn a_requests_tokens_are_counted_and_taken_once() {
        let rt = crate::runtime::context::Context::new();
        set_for(&rt, Logs { access: true, ..Logs::default() });
        let n = u64::MAX - 7;
        tally(n, 5, 3);
        tally(n, 5, 4);
        assert_eq!((take(n), take(n)), (Some((10, 7)), None));
    }
}
