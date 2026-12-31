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
//! pieces that do not match, and is left. No page's script is answered. The broker, the servers that share and the machines that read have one key in common (`GLYD_WEIGHTS_KEY`), which
//! each proves to the other and none sends (src/weights_key.rs); without one the broker answers this computer alone. What it keeps is in its memory: after a restart the servers say it again within a minute.

use crate::args::Args;
use crate::server::share::KEY;
use crate::ui::{Done, Refusal, Ui};
use crate::weights_key::{self, Asked, Asker, Fault, Gate, Key, Once, Seen, Unproved};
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

/// What a broker goes by.
struct Broker {
    kept: Mutex<Holders>,
    key: Option<Key>,
    /// The addresses it was told are its own (`--weights-address`), and the requests that changed what it keeps.
    told: Vec<String>,
    once: Once,
    /// It is on this computer's own address alone.
    local: bool,
}

/// One connection: a request read whole within `PATIENCE`, answered, closed.
fn serve_one(s: TcpStream, b: &Broker) {
    let (kept, key) = (&b.kept, b.key.as_ref());
    s.set_write_timeout(Some(PATIENCE)).ok();
    let Ok(reads) = crate::os::another(&s) else { return };
    let mut r = BufReader::new(Until(reads, Instant::now() + PATIENCE).take(80 << 10));
    let (code, how, body) = match crate::server::read_head(&mut r) {
        Ok(None) => return,
        Err((code, why)) => (code, String::new(), said("error", &why)),
        Ok(Some(h)) => {
            let bad = |code: u16, why: &str| (code, String::new(), said("error", why));
            if let Some((code, why)) = h.refused(b.local) {
                bad(code, &why)
            } else if h.chunked() {
                bad(411, "the request's body needs a Content-Length")
            } else if h.length() > BODY {
                bad(413, "the request's body is too large")
            } else {
                // (read before the key is looked at: the proof of it is over the body)
                let mut body = vec![0u8; h.length()];
                if r.read_exact(&mut body).is_err() {
                    return;
                }
                let answer = || {
                    let (path, query) = h.target();
                    if path != PATH {
                        (404, said("error", "not found"))
                    } else if h.method() != "GET" && !h.is_json() {
                        (415, said("error", "the body is Content-Type: application/json"))
                    } else {
                        kept.lock().unwrap_or_else(|e| e.into_inner()).answer(h.method(), query, &body, key.is_some(), Instant::now())
                    }
                };
                match key.map(|k| h.gate(k, &body)) {
                    Some(Gate::Out(code, how, why)) => (code, how, said("error", &why)),
                    Some(Gate::In(pass)) => {
                        let at = s.local_addr().ok();
                        let (code, text) = match h.method() {
                            // (a question put to another address may have been passed on by what is there; and one that changes what is kept does so once)
                            _ if !weights_key::own(&pass.at, &b.told, at.map(|a| a.ip()), at.map_or(0, |a| a.port())) => (
                                weights_key::ELSEWHERE,
                                said("error", "this broker does not know the address it was asked at as its own (--weights-address says those it has)"),
                            ),
                            "GET" => answer(),
                            _ => match b.once.first(&pass, weights_key::now()) {
                                Some(true) => answer(),
                                Some(false) => (409, said("error", "this request was made before, and changes nothing a second time")),
                                None => (503, said("error", "too many requests in five minutes to tell this one from an earlier one")),
                            },
                        };
                        (code, pass.header(code, "", Some(&crate::chunks::hash(text.as_bytes()))), text)
                    }
                    old_or_open => {
                        if old_or_open.is_some() {
                            weights_key::old_asks(s.peer_addr().ok().map(|a| a.ip()), "asks this broker");
                        }
                        let (code, text) = answer();
                        (code, String::new(), text)
                    }
                }
            }
        }
    };
    let _ = (&s).write_all(&crate::server::response_bytes(code, "application/json", &how, body.as_bytes()));
}

/// The broker's loop on `l`: each connection on a thread of its own, `AT_ONCE` of them at most. `told`: `Broker`'s.
fn listen(l: TcpListener, key: Option<String>, told: Vec<String>) {
    let local = l.local_addr().is_ok_and(|a| a.ip().is_loopback());
    let broker = Arc::new(Broker { kept: Mutex::default(), key: key.map(|k| Key::of(&k)), told, once: Once::default(), local });
    let now = Arc::new(AtomicUsize::new(0));
    for s in l.incoming() {
        let Ok(s) = s else {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        };
        if now.fetch_add(1, Ordering::SeqCst) >= AT_ONCE {
            now.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let (broker, mine) = (broker.clone(), now.clone());
        let started = std::thread::Builder::new().name("glyd-broker".into()).spawn(move || {
            serve_one(s, &broker);
            mine.fetch_sub(1, Ordering::SeqCst);
        });
        if started.is_err() {
            now.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// `glyd broker [--host ADDRESS] [--port N] [--weights-address URL[,URL...]]`.
pub fn cmd(a: &Args) -> i32 {
    let mut ui = Ui::new();
    let run = || -> Done<()> {
        let host = a.flag("host").unwrap_or("127.0.0.1");
        let port = match a.flag("port") {
            None => PORT,
            Some(p) => p.parse().map_err(|_| Refusal::new(format!("--port {p}: not a port"), "Give a number from 1 to 65535"))?,
        };
        let (key, told) = (crate::server::share::key()?, crate::server::share::own_addresses(a)?);
        let local = host == "localhost" || host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok_and(|i| i.is_loopback());
        if !local && key.is_none() {
            return Err(Refusal::new(
                format!("a broker on an address other computers reach needs a key in {KEY}: a reader takes weights from the servers it names"),
                format!("{KEY}=KEY glyd broker --host {host} (the servers that share and the machines that load are given the same)"),
            ));
        }
        let l = TcpListener::bind((host.trim_matches(['[', ']']), port))
            .map_err(|e| Refusal::new(format!("{host}:{port}: {e}"), "Give another --port or --host"))?;
        let at = l.local_addr().map_or(format!("{host}:{port}"), |a| a.to_string());
        println!("glyd broker: http://{at}{PATH} keeps which servers hold which pack, and no weights. Ctrl-C stops it.");
        listen(l, key, told);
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

/// What goes to a broker, or comes from it: one request, its answer's body, and whether the two proved the key to each other: not to one that asks for none.
fn ask(broker: &str, key: Option<&Asker>, method: &str, query: &str, body: Option<&str>) -> Result<(Value, bool), String> {
    let url = format!("{}{PATH}{query}", broker.trim_end_matches('/'));
    if let Some(by) = crate::net::offline() {
        return Err(format!("offline ({by})"));
    }
    let via = crate::net::route(&url)?;
    let client = crate::net::Client::new(|b| {
        b.http_status_as_error(false).max_redirects(0).timeout_connect(Some(Duration::from_secs(5))).timeout_global(Some(Duration::from_secs(20)))
    });
    let agent = client.agent(via.as_ref());
    let send = |auth: Option<&str>| match body {
        None => {
            let r = agent.get(&url);
            auth.iter().fold(r, |r, a| r.header("Authorization", *a)).call()
        }
        Some(b) => {
            let r = if method == "DELETE" { agent.delete(&url).force_send_body() } else { agent.post(&url) };
            auth.iter().fold(r, |r, a| r.header("Authorization", *a)).header("Content-Type", "application/json").send(b)
        }
    };
    let failed = |e: ureq::Error| crate::net::why(&e, &url, via.as_ref()).to_string();
    let target = format!("{PATH}{query}");
    let asked = Asked { method, target: &target, range: "", body: body.unwrap_or("").as_bytes() };
    let (mut r, sent) = match key.map(|k| k.ask(&url, &asked, send, Seen::of)) {
        Some(Ok((r, sent))) => (r, Some(sent)),
        // (it asks for no key: what it says is what anyone may have told it)
        None | Some(Err(Fault::Key(Unproved::Open))) => (send(None).map_err(failed)?, None),
        Some(Err(Fault::Key(e))) => return Err(e.words(broker)),
        Some(Err(Fault::Sent(e))) => return Err(failed(e)),
    };
    let text = r.body_mut().with_config().limit(1 << 20).read_to_string().map_err(|e| e.to_string())?;
    if let Some(sent) = &sent {
        let held = sent.proved(&Seen::of(&r)).map_err(|e| e.words(broker))?;
        if held != Some(crate::chunks::hash(text.as_bytes())) {
            return Err(Unproved::Changed.words(broker));
        }
    }
    match (r.status().as_u16(), json::parse(&text)) {
        (200, Ok(v)) => Ok((v, sent.is_some())),
        (code, v) => Err(format!(
            "the broker answered {code}{}",
            v.ok().and_then(|v| v.get("error").and_then(Value::as_str).map(|e| format!(": {e}"))).unwrap_or_default()
        )),
    }
}

/// The servers that hold `pack`, as the broker at `broker` has them, and whether it proved the key: none that a broker anyone can write to named is asked with a proof of it.
pub fn holders(broker: &str, key: Option<&str>, pack: &str) -> Result<(Vec<String>, bool), String> {
    let (v, proved) = ask(broker, key.map(Asker::new).as_ref(), "GET", &format!("?pack={pack}"), None)?;
    let all = v.get("holders").and_then(Value::as_array).ok_or("the broker's answer has no holders")?;
    let all = all.iter().filter_map(Value::as_str).filter(|a| is_address(a)).take(NAMED).map(str::to_string).collect();
    Ok((all, proved && v.get("keyed").and_then(Value::as_bool).unwrap_or(false)))
}

fn word(pack: &str, address: &str) -> String {
    let v = vec![("pack".into(), Value::from(pack)), ("address".into(), Value::from(address)), ("seconds".into(), Value::from(HOLDS))];
    json::to_compact(&Value::Object(v))
}

/// This server at `address` holds `pack`: said to the broker now and every half a minute while the process runs. A broker that does not answer is asked again,
/// and said once.
pub fn register(broker: String, key: Option<String>, pack: String, address: String) {
    let body = word(&pack, &address);
    let key = key.map(|k| Asker::new(&k));
    let run = move || {
        let mut told = false;
        loop {
            match ask(&broker, key.as_ref(), "POST", "", Some(&body)) {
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
        told(key, &[])
    }

    /// The same, with `own` as the addresses it is told are its own.
    fn told(key: Option<&str>, own: &[&str]) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = format!("http://{}", l.local_addr().unwrap());
        let (key, own) = (key.map(str::to_string), own.iter().map(|a| a.to_string()).collect());
        std::thread::spawn(move || listen(l, key, own));
        at
    }

    /// The broker is told that the server at `address` holds `pack`.
    pub(crate) fn tell(broker: &str, key: Option<&str>, pack: &str, address: &str) {
        ask(broker, key.map(Asker::new).as_ref(), "POST", "", Some(&word(pack, address))).unwrap();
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
            let asker = key.map(Asker::new);
            ask(at, asker.as_ref(), "POST", "", Some(&nine)).unwrap();
            assert_eq!(holders(at, key, &pack), Ok((vec!["http://10.0.0.9:1".to_string()], keyed)));
            ask(at, asker.as_ref(), "DELETE", "", Some(&nine)).unwrap();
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

    const KEY: &str = "the key of the weights of the broker's tests";

    fn port_of(at: &str) -> u16 {
        at.rsplit_once(':').unwrap().1.parse().unwrap()
    }

    /// What stands between the two and names another server is not believed. One that names its own and asks for no key is, as anyone may be: none that it names is asked with a proof.
    #[test]
    fn a_list_that_was_changed_on_the_way_is_not_believed() {
        use crate::server::share::tests::between;
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let front = format!("http://{}", l.local_addr().unwrap());
        let (at, pack) = (told(Some(KEY), &[&front]), "d".repeat(64));
        tell(&at, Some(KEY), &pack, "http://10.0.0.9:1");
        let other = |_: &str, a: Vec<u8>| String::from_utf8_lossy(&a).replace("10.0.0.9", "10.0.0.8").into_bytes();
        between(l, vec![port_of(&at)], |q| q, other);
        assert_eq!(holders(&at, Some(KEY), &pack), Ok((vec!["http://10.0.0.9:1".to_string()], true)));
        assert!(holders(&front, Some(KEY), &pack).is_err_and(|e| e.contains("changed on the way") && e.contains(&front)));
        let open = started(None);
        tell(&open, None, &pack, "http://10.0.0.8:1");
        assert_eq!(holders(&open, Some(KEY), &pack), Ok((vec!["http://10.0.0.8:1".to_string()], false)));
        // (and one that says it asks for the key, and did not)
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let says = between(l, vec![port_of(&open)], |q| q, |_, a| String::from_utf8_lossy(&a).replace(r#""keyed":false"#, r#""keyed":true "#).into_bytes());
        assert_eq!(holders(&says, None, &pack), Ok((vec!["http://10.0.0.8:1".to_string()], false)));
        assert_eq!(holders(&says, Some(KEY), &pack), Ok((vec!["http://10.0.0.8:1".to_string()], false)));
    }

    /// A broker answers for its own addresses alone, as a server that shares does: the one its connection has, and those it was told.
    #[test]
    fn a_broker_answers_for_its_own_addresses_alone() {
        use crate::server::share::tests::between;
        let pack = "e".repeat(64);
        let front = || {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let at = format!("http://{}", l.local_addr().unwrap());
            (l, at)
        };
        let (l, passes) = front();
        let at = started(Some(KEY));
        between(l, vec![port_of(&at)], |q| q, |_, a| a);
        let e = holders(&passes, Some(KEY), &pack).unwrap_err();
        assert!(e.contains(&format!("--weights-address {passes},")), "{e}");
        let asker = Asker::new(KEY);
        assert!(ask(&passes, Some(&asker), "POST", "", Some(&word(&pack, "http://10.0.0.9:1"))).is_err());
        assert_eq!(holders(&at, Some(KEY), &pack), Ok((vec![], true)));
        let (l, own) = front();
        between(l, vec![port_of(&told(Some(KEY), &["http://broker.test:11435", &own]))], |q| q, |_, a| a);
        assert_eq!(holders(&own, Some(KEY), &pack), Ok((vec![], true)));
    }

    /// Who heard a request that changes what a broker keeps and makes it again changes nothing: a server that has gone is not named again, and one that is there is not taken away.
    #[test]
    fn a_request_that_is_made_again_changes_nothing() {
        use crate::server::share::tests::said;
        let (at, pack) = (started(Some(KEY)), "f".repeat(64));
        let (host, nine) = (at.strip_prefix("http://").unwrap(), word(&pack, "http://10.0.0.9:1"));
        let there = || holders(&at, Some(KEY), &pack).unwrap().0.len();
        let request = |method: &str, auth: &str| {
            let len = nine.len();
            format!(
                "{method} {PATH} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nAuthorization: {auth}\r\nContent-Length: {len}\r\n\r\n{nine}"
            )
        };
        let made = |method: &str| {
            let asks = said(port_of(&at), &request(method, "none"));
            let number = asks.split("number=\"").nth(1).unwrap().split('"').next().unwrap();
            request(method, &weights_key::tests::proof_for(KEY, host, number, method, PATH, nine.as_bytes()))
        };
        let answer = |text: &str| said(port_of(&at), text).split(' ').nth(1).unwrap().to_string();
        let (post, delete) = (made("POST"), made("DELETE"));
        assert_eq!((answer(&post).as_str(), there()), ("200", 1));
        assert_eq!((answer(&delete).as_str(), there()), ("200", 0));
        assert_eq!((answer(&post).as_str(), there()), ("409", 0), "it is not named again");
        tell(&at, Some(KEY), &pack, "http://10.0.0.9:1");
        assert_eq!((answer(&delete).as_str(), there()), ("409", 1), "it is not taken away");
    }
}
