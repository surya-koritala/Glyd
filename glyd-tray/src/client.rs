//! The service's HTTP API as the icon uses it, on this computer's own 127.0.0.1 alone. What answers the port must first prove that it is the service of this
//! account (docs/service.md: its `/health` answers a challenge with a MAC of the account's secret), and the request goes on the connection that proved it, so
//! nothing that took the port is sent a key or asked to do anything. A request that changes something carries the account's MAC in `X-Glyd-Auth`, as `glyd stop` does.

use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long a connection, the proof on it and a small answer may take.
const SHORT: Duration = Duration::from_secs(5);
/// How long the events may be silent: the service sends a line every 15 seconds.
const SILENCE: Duration = Duration::from_secs(40);
/// The most bytes read of one answer or one line.
const MOST: u64 = 16 << 20;

/// Why a request was not answered as asked.
#[derive(Debug, Clone, PartialEq)]
pub enum Failed {
    /// Nothing listens on the port.
    Down,
    /// Something else, or another account's service, has the port.
    Other,
    /// The service's answer: its status and what it says.
    Said(u16, String),
    /// The connection broke.
    Broke(String),
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failed::Down => write!(f, "the service is not running"),
            Failed::Other => write!(f, "another program has the service's port"),
            Failed::Said(_, why) => write!(f, "{why}"),
            Failed::Broke(why) => write!(f, "the service did not answer: {why}"),
        }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// HMAC-SHA256 (RFC 2104); every key here is at most one block.
fn hmac(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let inner = Sha256::new().chain_update(k.map(|b| b ^ 0x36)).chain_update(msg).finalize();
    Sha256::new().chain_update(k.map(|b| b ^ 0x5c)).chain_update(inner).finalize().into()
}

/// The proof the service gives of `secret` for `challenge` on 127.0.0.1:`port` (glyd-engine/src/service.rs, `proof_of`).
fn proof(secret: &str, port: u16, challenge: &str) -> String {
    let derived = hmac(secret.as_bytes(), b"glyd-service-health-key");
    hex(&hmac(&derived, format!("glyd-service-health\0127.0.0.1\0{port}\0{challenge}").as_bytes()))
}

/// The `X-Glyd-Auth` of a request at the time `ts` (glyd-engine/src/service.rs, `control_auth`).
fn authorization(secret: &str, port: u16, method: &str, path: &str, body: &str, ts: u64) -> String {
    let msg = format!("glyd-control\0{port}\0{method}\0{path}\0{ts}\0{}", hex(&Sha256::digest(body.as_bytes())));
    format!("{ts}.{}", hex(&hmac(secret.as_bytes(), msg.as_bytes())))
}

/// The folder of the account's state (`~/.local/state/glyd`, `XDG_STATE_HOME`), where the service keeps the account's secret.
pub fn state_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("XDG_STATE_HOME").unwrap_or_else(|| home().join(".local").join("state")).join("glyd")
}

pub fn home() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("HOME").or_else(|| if cfg!(windows) { var("USERPROFILE") } else { None }).unwrap_or_default()
}

/// The service of this account on one port.
#[derive(Clone)]
pub struct Client {
    pub port: u16,
    secret: Option<String>,
    key: Option<String>,
}

/// An answer's head: its status, its length where it says one, and whether the connection is kept.
struct Head {
    code: u16,
    length: Option<u64>,
    kept: bool,
}

impl Client {
    /// The client of the service on `port`, with the secret this account's service wrote and the API key of the environment.
    pub fn new(port: u16) -> Client {
        let secret = std::fs::read_to_string(state_dir().join("service.secret")).ok().map(|s| s.trim().to_string()).filter(|s| s.len() >= 32);
        let key = ["GLYD_API_KEY", "VLLM_API_KEY"].iter().find_map(|k| std::env::var(k).ok()).filter(|k| !k.is_empty() && !k.contains(['\r', '\n']));
        Client { port, secret, key }
    }

    #[cfg(test)]
    pub fn with_secret(port: u16, secret: &str) -> Client {
        Client { port, secret: Some(secret.to_string()), key: None }
    }

    /// A connection on which the service of this account proved itself.
    fn proved(&self) -> Result<BufReader<TcpStream>, Failed> {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let s = TcpStream::connect_timeout(&addr, SHORT).map_err(|_| Failed::Down)?;
        s.set_read_timeout(Some(SHORT)).ok();
        s.set_write_timeout(Some(SHORT)).ok();
        s.set_nodelay(true).ok();
        // (no secret, no service of this account's: whoever has the port is another)
        let secret = self.secret.as_deref().ok_or(Failed::Other)?;
        let challenge = random();
        let mut r = BufReader::new(s);
        let ask = format!("GET /health?challenge={challenge}&port={} HTTP/1.1\r\nHost: {addr}\r\nConnection: keep-alive\r\n\r\n", self.port);
        r.get_mut().write_all(ask.as_bytes()).map_err(|_| Failed::Other)?;
        let head = head(&mut r).map_err(|_| Failed::Other)?;
        let body = body(&mut r, &head).map_err(|_| Failed::Other)?;
        let said = serde_json::from_str::<serde_json::Value>(&body).ok().and_then(|v| v["proof"].as_str().map(str::to_string)).unwrap_or_default();
        let want = proof(secret, self.port, &challenge);
        let same = said.len() == want.len() && said.bytes().zip(want.bytes()).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0;
        if head.code == 200 && head.kept && same {
            Ok(r)
        } else {
            Err(Failed::Other)
        }
    }

    fn send(&self, method: &str, path: &str, body: &str) -> Result<BufReader<TcpStream>, Failed> {
        let mut r = self.proved()?;
        let mut head = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n", self.port);
        if let Some(k) = &self.key {
            head += &format!("Authorization: Bearer {k}\r\n");
        }
        if method != "GET" {
            let ts = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let auth = authorization(self.secret.as_deref().unwrap_or_default(), self.port, method, path, body, ts);
            head += &format!("X-Glyd-Auth: {auth}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n", body.len());
        }
        r.get_mut().write_all(format!("{head}\r\n{body}").as_bytes()).map_err(|e| Failed::Broke(e.to_string()))?;
        Ok(r)
    }

    /// `GET path`, its answer as JSON.
    pub fn get(&self, path: &str) -> Result<serde_json::Value, Failed> {
        self.answer(self.send("GET", path, "")?, SHORT)
    }

    /// `POST path` with `body`, its answer as JSON; `within` is how long it may take (a model's load).
    pub fn post(&self, path: &str, body: &serde_json::Value, within: Duration) -> Result<serde_json::Value, Failed> {
        self.answer(self.send("POST", path, &body.to_string())?, within)
    }

    fn answer(&self, mut r: BufReader<TcpStream>, within: Duration) -> Result<serde_json::Value, Failed> {
        r.get_ref().set_read_timeout(Some(within)).ok();
        let h = head(&mut r).map_err(|e| Failed::Broke(e.to_string()))?;
        let text = body(&mut r, &h).map_err(|e| Failed::Broke(e.to_string()))?;
        said(h.code, &text)
    }

    /// The lines of a streamed answer (`GET /v1/glyd/events`, `POST /v1/glyd/pull`), each JSON object given to `each`, until the service ends it or `each`
    /// says to stop. A connection that is closed on a pull ends the pull.
    pub fn stream(&self, method: &str, path: &str, body_: &str, each: &mut dyn FnMut(Option<serde_json::Value>) -> bool) -> Result<(), Failed> {
        let mut r = self.send(method, path, body_)?;
        r.get_ref().set_read_timeout(Some(if method == "GET" { SILENCE } else { Duration::from_secs(1) })).ok();
        let broke = |e: std::io::Error| Failed::Broke(e.to_string());
        let quiet = |e: &std::io::Error| matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut);
        // (a pull's head comes once the model was looked up on the Hub; `each` is asked meanwhile whether to go on)
        while r.buffer().is_empty() {
            match r.fill_buf() {
                Ok([]) => return Err(Failed::Broke("the connection closed".into())),
                Ok(_) => break,
                Err(e) if quiet(&e) && method != "GET" => {
                    if !each(None) {
                        return Ok(());
                    }
                }
                Err(e) => return Err(broke(e)),
            }
        }
        let h = head(&mut r).map_err(broke)?;
        if h.code != 200 {
            let text = body(&mut r, &h).map_err(broke)?;
            return said(h.code, &text).map(|_| ());
        }
        let mut line = Vec::new();
        loop {
            match r.by_ref().take(MOST - line.len() as u64).read_until(b'\n', &mut line) {
                Ok(0) => return Ok(()),
                Ok(_) => {
                    if line.len() as u64 >= MOST {
                        return Err(Failed::Broke("a line without an end".into()));
                    }
                    let text = String::from_utf8_lossy(&line);
                    let text = text.trim();
                    let v = serde_json::from_str(text.strip_prefix("data:").unwrap_or(text)).ok();
                    if !each(v) {
                        return Ok(());
                    }
                    line.clear();
                }
                // (what came of a line so far is kept in `line`)
                Err(e) if quiet(&e) && method != "GET" => {
                    if !each(None) {
                        return Ok(());
                    }
                }
                Err(e) => return Err(broke(e)),
            }
        }
    }
}

/// An answer's JSON, or what the service says of why not.
fn said(code: u16, text: &str) -> Result<serde_json::Value, Failed> {
    let v: serde_json::Value = serde_json::from_str(text).unwrap_or_default();
    if (200..300).contains(&code) {
        return Ok(v);
    }
    let why = v["error"]["message"].as_str().or(v["error"].as_str()).map_or_else(|| format!("the service answered {code}"), str::to_string);
    Err(Failed::Said(code, why))
}

fn head(r: &mut BufReader<TcpStream>) -> std::io::Result<Head> {
    let bad = |why: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, why.to_string());
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        if r.by_ref().take(16 << 10).read_line(&mut line)? == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        let line = line.trim_end().to_string();
        if line.is_empty() {
            break;
        }
        lines.push(line);
        if lines.len() > 100 {
            return Err(bad("too long a head"));
        }
    }
    let code = lines
        .first()
        .and_then(|l| l.strip_prefix("HTTP/1.1 "))
        .and_then(|l| l.get(..3))
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| bad("not an HTTP answer"))?;
    let field = |name: &str| lines[1..].iter().filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.trim().to_string());
    let length = field("content-length").map(|v| v.parse::<u64>().ok().filter(|&n| n <= MOST).ok_or_else(|| bad("not a length"))).transpose()?;
    Ok(Head { code, length, kept: field("connection").is_some_and(|v| v.eq_ignore_ascii_case("keep-alive")) && length.is_some() })
}

fn body(r: &mut BufReader<TcpStream>, h: &Head) -> std::io::Result<String> {
    let mut b = Vec::new();
    r.take(h.length.unwrap_or(MOST)).read_to_end(&mut b)?;
    if h.length.is_some_and(|n| n != b.len() as u64) {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(String::from_utf8_lossy(&b).into_owned())
}

/// A challenge of 16 bytes: the keys of std's hasher, which the system seeds, over the time and a count.
fn random() -> String {
    use std::hash::{BuildHasher, Hasher};
    let half = |n: u64| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(n);
        h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
        h.finish()
    };
    format!("{:016x}{:016x}", half(1), half(2))
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::net::TcpListener;

    pub const SECRET: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    /// A service of `answers` requests on a port of its own: each connection gives the proof of `secret`, then what `answer` says for the request's line, its
    /// headers and its body.
    pub fn service(secret: &'static str, answers: usize, answer: impl Fn(&str, &str, &str) -> String + Send + 'static) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for _ in 0..answers {
                let (s, _) = l.accept().unwrap();
                let mut r = BufReader::new(s);
                let mut read = || {
                    let (mut head, mut line) = (String::new(), String::new());
                    while r.read_line(&mut line).unwrap_or(0) > 2 {
                        head += &line;
                        line.clear();
                    }
                    let n = head.lines().find_map(|l| l.strip_prefix("Content-Length: ")).map_or(0, |n| n.parse().unwrap());
                    let mut body = vec![0; n];
                    r.read_exact(&mut body).unwrap();
                    (head, String::from_utf8(body).unwrap(), r.get_ref().try_clone().unwrap())
                };
                let (h, _, mut w) = read();
                let c = h.split("challenge=").nth(1).unwrap().split('&').next().unwrap();
                let b = format!("{{\"proof\":\"{}\"}}", proof(secret, port, c));
                write!(w, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{b}", b.len()).unwrap();
                let (h, b, mut w) = read();
                if h.is_empty() {
                    continue;
                }
                let _ = w.write_all(answer(h.lines().next().unwrap(), &h, &b).as_bytes());
            }
        });
        port
    }

    pub fn json(code: u16, body: &str) -> String {
        format!("HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
    }

    /// The MACs are the service's own: these are `proof_of`'s and `control_auth`'s of glyd-engine/src/service.rs for the same words
    /// (`the_icons_macs_are_the_services` there has the same two).
    #[test]
    fn the_macs_are_the_services() {
        assert_eq!(proof(SECRET, 11434, "00ff"), "5cb3b80d8e38dad07e2f7792b0126b370cd7b46ec098b6fcb7c78c52152628da");
        assert_eq!(
            authorization(SECRET, 11434, "POST", "/v1/glyd/load", "{}", 1_800_000_000),
            "1800000000.e77eee6374a17932201f709cd5af18bc71039be68f31d2c5471dcc7548020bcf"
        );
    }

    #[test]
    fn a_request_goes_to_the_service_that_proved_the_secret_alone() {
        let port = service(SECRET, 3, |line, head, body| {
            if line.starts_with("GET /v1/models ") {
                assert!(!head.contains("X-Glyd-Auth"));
                return json(200, "{\"data\":[]}");
            }
            assert!(head.contains("X-Glyd-Auth: ") && body == "{\"model\":\"m\"}", "{head}{body}");
            json(409, "{\"error\":{\"message\":\"m is in use\"}}")
        });
        let c = Client::with_secret(port, SECRET);
        assert_eq!(c.get("/v1/models").unwrap()["data"], serde_json::json!([]));
        assert_eq!(c.post("/v1/glyd/unload", &serde_json::json!({"model": "m"}), SHORT), Err(Failed::Said(409, "m is in use".into())));
        // (a program with the port and not the secret is sent the challenge alone)
        let port = service("another secret of another account, long enough", 1, |line, _, _| panic!("it was sent {line}"));
        assert_eq!(Client::with_secret(port, SECRET).get("/v1/models"), Err(Failed::Other));
        let none = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        assert_eq!(Client::with_secret(none, SECRET).get("/v1/models"), Err(Failed::Down));
    }

    #[test]
    fn a_stream_is_read_line_by_line_until_it_ends_or_is_let_go() {
        let port = service(SECRET, 2, |_, _, _| {
            "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\ndata: {\"event\":\"status\"}\n\n: beat\n\ndata: {\"event\":\"ready\"}\n\n".into()
        });
        let c = Client::with_secret(port, SECRET);
        let mut got = Vec::new();
        c.stream("GET", "/v1/glyd/events", "", &mut |v| {
            got.extend(v.and_then(|v| v["event"].as_str().map(str::to_string)));
            true
        })
        .unwrap();
        assert_eq!(got, ["status", "ready"]);
        let mut n = 0;
        c.stream("GET", "/v1/glyd/events", "", &mut |_| {
            n += 1;
            false
        })
        .unwrap();
        assert_eq!(n, 1);
    }
}
