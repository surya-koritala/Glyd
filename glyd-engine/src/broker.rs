//! Which servers hold which pack (#450): `glyd broker`, a small server that keeps that and nothing else. A server that shares its model's files
//! (src/server/share.rs) says so here and says it again while it serves; a machine about to load the same pack asks who has it, and reads the weights from
//! those servers and not through here (src/stream.rs).
//!
//! - `POST /v1/glyd/holders` `{"pack": SHA256, "address": URL, "seconds": N}`: the server at URL holds the pack for N seconds from now (300 at most);
//! - `GET /v1/glyd/holders?pack=SHA256`: `{"holders": [URL, ...], "keyed": BOOL}`, the latest said first, and whether the broker asks for the key: where it
//!   does not, anyone could have named those servers, and a reader sends them no key;
//! - `DELETE /v1/glyd/holders` with the POST's body: it holds it no longer.
//!
//! A pack is known by the SHA-256 of its list of pieces (`glyd.chunks.json`, src/chunks.rs), the list a reader holds each piece to: a holder that lies gives
//! pieces that do not match, and is left. No page's script is answered. The broker, the servers that share and the machines that read have one key in common (`GLYD_WEIGHTS_KEY`), and
//! without one the broker answers this computer alone. What it keeps is in its memory: after a restart the servers say it again within a minute.

use crate::args::Args;
use crate::server::share::KEY;
use crate::ui::{Done, Refusal, Ui};
use glyd_gpu::json::{self, Value};
use std::collections::HashMap;
use std::io::{BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PATH: &str = "/v1/glyd/holders";
/// The port `glyd broker` listens on where none is given.
const PORT: u16 = 11435;
/// How long a server's word holds, how often it is said again, and the longest one may be taken for.
const HOLDS: u64 = 90;
const AGAIN: Duration = Duration::from_secs(30);
const MOST_SECONDS: u64 = 300;
/// The packs and servers kept at most, all together, and the most one answer names.
const MOST: usize = 10_000;
const NAMED: usize = 64;
/// A request's body at most, the connections answered at once, and how long one may take to say its request.
const BODY: usize = 4 << 10;
const AT_ONCE: usize = 64;
const PATIENCE: Duration = Duration::from_secs(10);

/// Who holds what: each pack's servers, and until when each is taken at its word.
#[derive(Default)]
struct Holders(HashMap<(String, String), Instant>);

impl Holders {
    fn answer(&mut self, method: &str, query: &str, body: &[u8], keyed: bool, now: Instant) -> (u16, String) {
        self.0.retain(|_, until| *until > now);
        let bad = |why: &str| (400, said("error", why));
        if method == "GET" {
            let Some(pack) = query.split('&').find_map(|q| q.strip_prefix("pack=")).filter(|p| is_pack(p)) else { return bad("give ?pack=SHA256") };
            let mut of: Vec<(&String, &Instant)> = self.0.iter().filter(|((p, _), _)| p == pack).map(|((_, a), until)| (a, until)).collect();
            of.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            let list = of.iter().take(NAMED).map(|(a, _)| Value::from(a.as_str())).collect();
            return (200, json::to_compact(&Value::Object(vec![("holders".into(), Value::Array(list)), ("keyed".into(), Value::Bool(keyed))])));
        }
        if !matches!(method, "POST" | "DELETE") {
            return (405, said("error", "GET, POST or DELETE"));
        }
        let Some(v) = std::str::from_utf8(body).ok().and_then(|t| json::parse(t).ok()) else { return bad("the body is not JSON") };
        let text = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("");
        let (pack, address) = (text("pack"), text("address").trim_end_matches('/'));
        if !is_pack(pack) {
            return bad("pack: the SHA-256 of a pack's glyd.chunks.json, in 64 hexadecimal digits");
        }
        if !is_address(address) {
            return bad("address: http://HOST:PORT or https://HOST:PORT, where the server is reached");
        }
        let key = (pack.to_string(), address.to_string());
        if method == "DELETE" {
            self.0.remove(&key);
            return (200, said("holds", "no"));
        }
        if self.0.len() >= MOST && !self.0.contains_key(&key) {
            return (503, said("error", "no more servers are kept"));
        }
        let seconds = v.get("seconds").and_then(Value::as_u64).unwrap_or(HOLDS).clamp(1, MOST_SECONDS);
        self.0.insert(key, now + Duration::from_secs(seconds));
        (200, said("holds", "yes"))
    }
}

fn said(key: &str, what: &str) -> String {
    json::to_compact(&Value::Object(vec![(key.into(), Value::from(what))]))
}

/// A pack's name: 64 lower-case hexadecimal digits.
pub fn is_pack(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// An address of a server and no more: its scheme, host and port, with no path, user, query or space in it.
pub fn is_address(s: &str) -> bool {
    let rest = s.strip_prefix("http://").or_else(|| s.strip_prefix("https://"));
    rest.is_some_and(|r| !r.is_empty() && r.len() <= 255 && r.bytes().all(|c| c.is_ascii_alphanumeric() || b".-:[]_".contains(&c)))
}

/// A connection read until a moment, however slowly its bytes come.
struct Until(TcpStream, Instant);

impl Read for Until {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        crate::server::read_until_deadline(&mut self.0, self.1, buf)
    }
}

/// One connection: a request read whole within `PATIENCE`, answered, closed. `local`: the broker is on this computer's own address alone.
fn serve_one(s: TcpStream, kept: &Mutex<Holders>, key: Option<&str>, local: bool) {
    s.set_write_timeout(Some(PATIENCE)).ok();
    let Ok(reads) = s.try_clone() else { return };
    let mut r = BufReader::new(Until(reads, Instant::now() + PATIENCE).take(80 << 10));
    let (code, body) = match crate::server::read_head(&mut r) {
        Ok(None) => return,
        Err((code, why)) => (code, said("error", &why)),
        Ok(Some(h)) => {
            let (path, query) = h.target();
            if let Some((code, why)) = h.refused(local) {
                (code, said("error", &why))
            } else if !h.has_key(key) {
                (401, said("error", "the key is needed as `Authorization: Bearer <key>`"))
            } else if path != PATH {
                (404, said("error", "not found"))
            } else if h.method() != "GET" && !h.is_json() {
                (415, said("error", "the body is Content-Type: application/json"))
            } else if h.chunked() {
                (411, said("error", "the request's body needs a Content-Length"))
            } else if h.length() > BODY {
                (413, said("error", "the request's body is too large"))
            } else {
                let mut body = vec![0u8; h.length()];
                match r.read_exact(&mut body) {
                    Err(_) => return,
                    Ok(()) => kept.lock().unwrap_or_else(|e| e.into_inner()).answer(h.method(), query, &body, key.is_some(), Instant::now()),
                }
            }
        }
    };
    let _ = (&s).write_all(&crate::server::response_bytes(code, "application/json", "", body.as_bytes()));
}

/// The broker's loop on `l`: each connection on a thread of its own, `AT_ONCE` of them at most.
fn listen(l: TcpListener, key: Option<String>) {
    let local = l.local_addr().is_ok_and(|a| a.ip().is_loopback());
    let (kept, now, key) = (Arc::new(Mutex::new(Holders::default())), Arc::new(AtomicUsize::new(0)), Arc::new(key));
    for s in l.incoming() {
        let Ok(s) = s else {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        };
        if now.fetch_add(1, Ordering::SeqCst) >= AT_ONCE {
            now.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let (kept, mine, key) = (kept.clone(), now.clone(), key.clone());
        let started = std::thread::Builder::new().name("glyd-broker".into()).spawn(move || {
            serve_one(s, &kept, key.as_deref(), local);
            mine.fetch_sub(1, Ordering::SeqCst);
        });
        if started.is_err() {
            now.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// `glyd broker [--host ADDRESS] [--port N]`.
pub fn cmd(a: &Args) -> i32 {
    let mut ui = Ui::new();
    let run = || -> Done<()> {
        let host = a.flag("host").unwrap_or("127.0.0.1");
        let port = match a.flag("port") {
            None => PORT,
            Some(p) => p.parse().map_err(|_| Refusal::new(format!("--port {p}: not a port"), "Give a number from 1 to 65535"))?,
        };
        let key = crate::server::share::key();
        let local = host == "localhost" || host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok_and(|i| i.is_loopback());
        if !local && key.is_none() {
            return Err(Refusal::new(
                format!("a broker on an address other computers reach needs a key in {KEY}: a reader sends that key to the servers it names"),
                format!("{KEY}=KEY glyd broker --host {host} (the servers that share and the machines that load are given the same)"),
            ));
        }
        let l = TcpListener::bind((host.trim_matches(['[', ']']), port))
            .map_err(|e| Refusal::new(format!("{host}:{port}: {e}"), "Give another --port or --host"))?;
        let at = l.local_addr().map_or(format!("{host}:{port}"), |a| a.to_string());
        println!("glyd broker: http://{at}{PATH} keeps which servers hold which pack, and no weights. Ctrl-C stops it.");
        listen(l, key);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(r) => {
            ui.refuse(&r);
            r.code
        }
    }
}

/// What goes to a broker, or comes from it: one request, with the key, its answer's body.
fn ask(broker: &str, key: Option<&str>, method: &str, query: &str, body: Option<&str>) -> Result<Value, String> {
    let url = format!("{}{PATH}{query}", broker.trim_end_matches('/'));
    if let Some(by) = crate::net::offline() {
        return Err(format!("offline ({by})"));
    }
    let via = crate::net::route(&url)?;
    let client = crate::net::Client::new(|b| {
        b.http_status_as_error(false).max_redirects(0).timeout_connect(Some(Duration::from_secs(5))).timeout_global(Some(Duration::from_secs(20)))
    });
    // (never in plain http through a proxy, which would read it)
    let auth = key.filter(|_| via.is_none() || url.starts_with("https://")).map(|k| format!("Bearer {k}"));
    let agent = client.agent(via.as_ref());
    let got = match body {
        None => {
            let r = agent.get(&url);
            auth.iter().fold(r, |r, a| r.header("Authorization", a)).call()
        }
        Some(b) => {
            let r = if method == "DELETE" { agent.delete(&url).force_send_body() } else { agent.post(&url) };
            auth.iter().fold(r, |r, a| r.header("Authorization", a)).header("Content-Type", "application/json").send(b)
        }
    };
    let mut r = got.map_err(|e| crate::net::why(&e, &url, via.as_ref()).to_string())?;
    let text = r.body_mut().with_config().limit(1 << 20).read_to_string().map_err(|e| e.to_string())?;
    match (r.status().as_u16(), json::parse(&text)) {
        (200, Ok(v)) => Ok(v),
        (code, v) => Err(format!(
            "the broker answered {code}{}",
            v.ok().and_then(|v| v.get("error").and_then(Value::as_str).map(|e| format!(": {e}"))).unwrap_or_default()
        )),
    }
}

/// The servers that hold `pack`, as the broker at `broker` has them, and whether it asked for the key: the key goes to none that a broker anyone can write to named.
pub fn holders(broker: &str, key: Option<&str>, pack: &str) -> Result<(Vec<String>, bool), String> {
    let v = ask(broker, key, "GET", &format!("?pack={pack}"), None)?;
    let all = v.get("holders").and_then(Value::as_array).ok_or("the broker's answer has no holders")?;
    let all = all.iter().filter_map(Value::as_str).filter(|a| is_address(a)).take(NAMED).map(str::to_string).collect();
    Ok((all, v.get("keyed").and_then(Value::as_bool).unwrap_or(false)))
}

fn word(pack: &str, address: &str) -> String {
    let v = vec![("pack".into(), Value::from(pack)), ("address".into(), Value::from(address)), ("seconds".into(), Value::from(HOLDS))];
    json::to_compact(&Value::Object(v))
}

/// This server at `address` holds `pack`: said to the broker now and every half a minute while the process runs. A broker that does not answer is asked again,
/// and said once.
pub fn register(broker: String, key: Option<String>, pack: String, address: String) {
    let body = word(&pack, &address);
    let run = move || {
        let mut told = false;
        loop {
            match ask(&broker, key.as_deref(), "POST", "", Some(&body)) {
                Ok(_) => {
                    if told {
                        eprintln!("glyd: the broker at {broker} answers again");
                    }
                    told = false;
                }
                Err(e) if !told => {
                    told = true;
                    eprintln!("glyd: the broker at {broker} was not told that this server shares its weights ({e}); asking again");
                }
                Err(_) => {}
            }
            std::thread::sleep(AGAIN);
        }
    };
    if std::thread::Builder::new().name("glyd-holds".into()).spawn(run).is_err() {
        eprintln!("glyd: no thread to tell the broker that this server shares its weights");
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A broker on a port of this computer, for the tests of what asks it.
    pub(crate) fn started(key: Option<&str>) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = format!("http://{}", l.local_addr().unwrap());
        let key = key.map(str::to_string);
        std::thread::spawn(move || listen(l, key));
        at
    }

    /// The broker is told that the server at `address` holds `pack`.
    pub(crate) fn tell(broker: &str, key: Option<&str>, pack: &str, address: &str) {
        ask(broker, key, "POST", "", Some(&word(pack, address))).unwrap();
    }

    /// What a server says holds for its time, is said again, and is taken back; one pack's servers are not another's.
    #[test]
    fn a_servers_word_is_kept_for_its_time() {
        let (mut h, t) = (Holders::default(), Instant::now());
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let at = |s: u64| t + Duration::from_secs(s);
        let mut ask = |m: &str, q: &str, body: &str, now: Instant| h.answer(m, q, body.as_bytes(), true, now);
        assert_eq!(ask("POST", "", &word(&a, "http://10.0.0.1:11434/"), t), (200, r#"{"holds":"yes"}"#.into()));
        assert_eq!(ask("POST", "", &word(&a, "http://10.0.0.2:11434"), at(1)).0, 200);
        assert_eq!(ask("POST", "", &word(&b, "http://10.0.0.3:11434"), at(1)).0, 200);
        let of = |p: &str| format!("pack={p}");
        assert_eq!(ask("GET", &of(&a), "", at(2)), (200, r#"{"holders":["http://10.0.0.2:11434","http://10.0.0.1:11434"],"keyed":true}"#.into()));
        assert_eq!(ask("GET", &of(&b), "", at(2)).1, r#"{"holders":["http://10.0.0.3:11434"],"keyed":true}"#);
        // (the first's time is over; the second is taken back)
        assert_eq!(ask("GET", &of(&a), "", at(90)).1, r#"{"holders":["http://10.0.0.2:11434"],"keyed":true}"#);
        assert_eq!(ask("DELETE", "", &word(&a, "http://10.0.0.2:11434"), at(90)).0, 200);
        assert_eq!(ask("GET", &of(&a), "", at(90)).1, r#"{"holders":[],"keyed":true}"#);
        for (m, q, body) in [("GET", "pack=x", ""), ("GET", "", ""), ("POST", "", "{"), ("POST", "", r#"{"pack":"x","address":"http://h"}"#)] {
            assert_eq!(ask(m, q, body, t).0, 400, "{m} {q} {body}");
        }
        assert_eq!(ask("PUT", "", "", t).0, 405);
    }

    #[test]
    fn an_address_is_a_servers_and_no_more() {
        for good in ["http://10.0.0.1:11434", "https://gpu-3.example.com", "http://[::1]:80"] {
            assert!(is_address(good), "{good}");
        }
        for bad in ["", "http://", "10.0.0.1:80", "ftp://h", "http://h/x", "http://u@h", "http://h?x", "http://h h", "file:///etc/passwd"] {
            assert!(!is_address(bad), "{bad}");
        }
    }

    /// Over HTTP: told, asked, and closed to a caller without the key; where it asks for none it says so, and it answers no page's script.
    #[test]
    fn a_broker_answers_who_has_its_key() {
        let (open, shut) = (started(None), started(Some("k")));
        let pack = "c".repeat(64);
        let nine = word(&pack, "http://10.0.0.9:1");
        for (at, key, keyed) in [(&open, None, false), (&shut, Some("k"), true)] {
            assert_eq!(holders(at, key, &pack), Ok((vec![], keyed)));
            ask(at, key, "POST", "", Some(&nine)).unwrap();
            assert_eq!(holders(at, key, &pack), Ok((vec!["http://10.0.0.9:1".to_string()], keyed)));
            ask(at, key, "DELETE", "", Some(&nine)).unwrap();
            assert_eq!(holders(at, key, &pack), Ok((vec![], keyed)));
        }
        assert!(holders(&shut, None, &pack).is_err_and(|e| e.contains("401")) && holders(&shut, Some("x"), &pack).is_err());

        // a page elsewhere (its Origin), one whose name was pointed at this computer (its Host), and a form's body, which a page sends unasked
        let host = open.strip_prefix("http://").unwrap();
        let send = |head: &str| {
            let mut s = TcpStream::connect(host).unwrap();
            s.write_all(format!("POST {PATH} HTTP/1.1\r\n{head}Content-Length: {}\r\n\r\n{nine}", nine.len()).as_bytes()).unwrap();
            let mut got = String::new();
            let _ = s.read_to_string(&mut got);
            got.split(' ').nth(1).unwrap_or("").to_string()
        };
        let json = "Content-Type: application/json\r\n";
        assert_eq!(send(&format!("Host: {host}\r\nOrigin: http://evil.test\r\n{json}")), "403");
        assert_eq!(send(&format!("Host: evil.test\r\n{json}")), "421");
        assert_eq!(send(&format!("Host: {host}\r\nContent-Type: text/plain\r\n")), "415");
        assert_eq!(holders(&open, None, &pack), Ok((vec![], false)));
        assert_eq!(send(&format!("Host: {host}\r\n{json}")), "200");
    }
}
