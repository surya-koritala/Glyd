//! The key that a model's weights are shared under (`GLYD_WEIGHTS_KEY`), proved and never sent: by a machine that reads weights to the servers that share them
//! (src/server/share.rs) and to the broker (src/broker.rs), by a sharing server to the broker, and by both of those back. The form is src/proofs.rs's, under a key made of this one.
//!
//! ```text
//! asks      the request, with no key
//! answers   401, WWW-Authenticate: Glyd-Weights number="S", again="yes"
//! asks      the request, Authorization: Glyd-Weights HOST:PORT N S=PROOF ...
//! answers   what was asked for, X-Glyd-Sha256: SHA-256 of its bytes, X-Glyd-Proof: PROOF
//! ```
//!
//! S is the answering side's number, good for `HOLDS` seconds of its own process, which knows it again by a mark made with a secret that it drew when it began: a number is given to
//! anybody, and says nothing of the key. Nothing is kept of it, and no two computers' clocks are compared. Several servers behind one address do not know each other's numbers: the
//! asking side keeps the last ones it was given (`KNOWN`) and sends a proof for each, and is told to ask again (`again`) where none was this server's. N is the asking side's number,
//! for this request alone.
//!
//! The asking side's proof is over the address it dialled, the method, the path, the range and the body; the answer's over that proof, its status, its range and the SHA-256 of its
//! bytes, which are held to it before anything is made of them. (The large pieces of a model that has a list of them, src/chunks.rs, come without: the list, which is one of the files
//! that are held, has theirs.) The answering side proves itself only to one that has done so.
//!
//! A program at the address of a server that has gone is sent a proof for that address, which no other server takes: a server and a broker answer for their own addresses alone
//! (`own`). It may try keys against that proof as long as it likes, so a key that could be found so is taken nowhere (`LEAST`).
//!
//! A glyd older than `FIRST` sends the key itself. One that asks is served by this version (`Gate::Old`), as it has sent it by then, and is told of in the log: the next version refuses
//! it. One that is asked is sent nothing (`Unproved::Old`).

use crate::proofs::{nonce, same_mac, Proofs};
use crate::ui::{Done, Refusal};
use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, ToSocketAddrs};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The first version of Glyd that proves the key: an older one sends it.
pub(crate) const FIRST: &str = "0.50.0";
/// The scheme of the asking side's `Authorization`, and of the answering side's `WWW-Authenticate`.
pub(crate) const SCHEME: &str = "Glyd-Weights";
/// The headers of the answering side's proof, and of the SHA-256 of the answer's bytes that it is over.
pub(crate) const PROOF: &str = "X-Glyd-Proof";
pub(crate) const BYTES: &str = "X-Glyd-Sha256";
/// The status of a server that was asked at an address which is not its own.
pub(crate) const ELSEWHERE: u16 = 421;
/// How long an answering side's number is good for, in seconds.
const HOLDS: u64 = 300;
/// The numbers that an asking side keeps, each another server's behind the one address it asks, and sends a proof for.
const KNOWN: usize = 8;
/// The fewest characters of a key.
const LEAST: usize = 16;

/// The key `key`, where it is one that is not found by trying.
pub(crate) fn long_enough(key: String) -> Done<String> {
    let (name, n) = (crate::server::share::KEY, key.chars().count());
    if n >= LEAST {
        return Ok(key);
    }
    Err(Refusal::new(
        format!(
            "{name} has {n} character{}, and a key of fewer than {LEAST} could be found by trying: no weights are shared under it",
            if n == 1 { "" } else { "s" }
        ),
        "Make one and give it to the broker, the servers that share and the computers that read: openssl rand -hex 32",
    ))
}

/// The seconds of this process, which its numbers are counted in.
pub(crate) fn now() -> u64 {
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    BEGAN.get_or_init(Instant::now).elapsed().as_secs()
}

/// The host and port of the address `url`, as both sides write them.
pub(crate) fn authority(url: &str) -> Option<String> {
    let (_, host, port) = crate::net::parts(url)?;
    Some(if host.contains(':') { format!("[{host}]:{port}") } else { format!("{host}:{port}") })
}

/// The host and the port of `at` ("host:port", "[::1]:port").
fn host_port(at: &str) -> Option<(&str, u16)> {
    let (host, port) = at.rsplit_once(':')?;
    let port = port.parse().ok()?;
    Some((host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host), port)).filter(|(h, _)| !h.is_empty())
}

/// A request, as both sides know it. `target`: its path and what follows a `?`. `range`: the header's value, empty where there is none.
#[derive(Clone, Copy)]
pub(crate) struct Asked<'a> {
    pub method: &'a str,
    pub target: &'a str,
    pub range: &'a str,
    pub body: &'a [u8],
}

impl Asked<'_> {
    fn bytes(&self) -> Vec<u8> {
        format!("{}\0{}\0{}\0{}", self.method, self.target, self.range, crate::service::hex(&crate::chunks::hash(self.body))).into_bytes()
    }
}

/// The key as it is proved with, and by which one sent as it is is known; and the secret that this side knows its own numbers by.
#[derive(Clone)]
pub(crate) struct Key {
    proves: [u8; 32],
    digest: [u8; 32],
    marks: [u8; 32],
}

fn unhex(s: &str) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// What came of a request for the weights, or of one to the broker.
pub(crate) enum Gate {
    /// The key was proved: by this its answer is.
    In(Pass),
    /// An older glyd sent the key itself.
    Old,
    /// The status, the headers (each ending in CRLF) and why, in words.
    Out(u16, String, String),
}

/// A request whose sender has proved the key.
pub(crate) struct Pass {
    proofs: Proofs,
    asked: [u8; 32],
    /// The address it dialled.
    pub at: String,
    /// The asking side's number, which it uses once.
    pub once: [u8; 32],
}

/// What an answer's proof is over: its status and range, and the SHA-256 of its bytes.
fn answer_bytes(asked: &[u8; 32], code: u16, range: &str, bytes: Option<&[u8; 32]>) -> Vec<u8> {
    let bytes = bytes.map_or("-".to_string(), |b| crate::service::hex(b));
    [&asked[..], format!("{code}\0{range}\0{bytes}").as_bytes()].concat()
}

impl Pass {
    /// The header lines that prove the answer of the status `code` with the `Content-Range` `range` and bytes of this SHA-256; None: bytes that the model's list has the hashes of.
    pub(crate) fn header(&self, code: u16, range: &str, bytes: Option<&[u8; 32]>) -> String {
        let proof = crate::service::hex(&self.proofs.mac("answers", &answer_bytes(&self.asked, code, range, bytes)));
        let bytes = bytes.map_or(String::new(), |b| format!("{BYTES}: {}\r\n", crate::service::hex(b)));
        format!("{bytes}{PROOF}: {proof}\r\n")
    }
}

impl Key {
    pub(crate) fn of(key: &str) -> Key {
        let drawn = [crate::service::random_hex(32), crate::service::random_hex(32)].concat();
        Key {
            proves: crate::service::hmac_sha256(key.as_bytes(), b"glyd-weights-key"),
            digest: crate::server::key_digest(key),
            marks: crate::chunks::hash(drawn.as_bytes()),
        }
    }

    fn proofs(&self, at: &str, theirs: &str, mine: &[u8; 32]) -> Proofs {
        Proofs::new("glyd-weights", self.proves, at, theirs.as_bytes(), mine)
    }

    /// The mark of a number of this side's. (Nothing of the key is in it: anybody is given a number.)
    fn mark(&self, made: &str) -> [u8; 32] {
        crate::service::hmac_sha256(&self.marks, made.as_bytes())
    }

    /// A number of this side's, made at `now`.
    fn number(&self, now: u64) -> String {
        let made = format!("{now}-{}", crate::service::random_hex(8));
        format!("{made}-{}", crate::service::hex(&self.mark(&made)))
    }

    /// Whether `number` is one that this side made, no longer than `HOLDS` before `now`.
    fn holds(&self, number: &str, now: u64) -> bool {
        let Some((made, mark)) = number.rsplit_once('-') else { return false };
        let at = made.split('-').next().and_then(|t| t.parse::<u64>().ok());
        unhex(mark).is_some_and(|got| same_mac(&got, &self.mark(made))) && at.and_then(|t| now.checked_sub(t)).is_some_and(|s| s <= HOLDS)
    }

    /// Whether the request `asked` with the header `auth` proves the key at `now`.
    pub(crate) fn gate(&self, auth: Option<&str>, asked: &Asked, now: u64) -> Gate {
        let out = |again: bool, why: &str| {
            let how = format!("WWW-Authenticate: {SCHEME} number=\"{}\"{}\r\n", self.number(now), if again { ", again=\"yes\"" } else { "" });
            Gate::Out(401, how, format!("{why} of the key of the shared weights"))
        };
        if crate::server::key_matches(&self.digest, auth) {
            return Gate::Old;
        }
        let given = auth.and_then(|a| a.split_once(' ')).filter(|(s, _)| s.eq_ignore_ascii_case(SCHEME)).map(|(_, v)| v);
        let Some(given) = given else { return out(true, "this needs a proof") };
        let mut words = given.split_ascii_whitespace();
        let (at, once) = (words.next().unwrap_or("").to_ascii_lowercase(), words.next().and_then(|n| <[u8; 32]>::try_from(n.as_bytes()).ok()));
        let (Some(once), Some(_)) = (once, host_port(&at)) else { return out(true, "this cannot be read as a proof") };
        let own = words.take(KNOWN).filter_map(|w| w.split_once('=')).find(|(number, _)| self.holds(number, now));
        let Some((number, proof)) = own else { return out(true, "this has no number that this server gave in the last five minutes, for its proof") };
        let proofs = self.proofs(&at, number, &once);
        match unhex(proof).filter(|p| same_mac(p, &proofs.mac("asks", &asked.bytes()))) {
            Some(asked) => Gate::In(Pass { proofs, asked, at, once }),
            None => out(false, "this is no proof"),
        }
    }
}

/// The requests that changed something, by the number that each uses once, for as long as one could be sent a second time.
#[derive(Default)]
pub(crate) struct Once(Mutex<HashMap<[u8; 32], u64>>);

/// What `Once` keeps at most: past it a request that changes something is refused, as it could not be told from one that was made before.
const REMEMBERED: usize = 100_000;

impl Once {
    /// Whether the request `pass` is made for the first time, at `now`; None where that could not be told.
    pub(crate) fn first(&self, pass: &Pass, now: u64) -> Option<bool> {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|_, until| *until >= now);
        if all.contains_key(&pass.once) {
            return Some(false);
        }
        if all.len() >= REMEMBERED {
            return None;
        }
        // (its number was made at `now` at the latest)
        all.insert(pass.once, now + HOLDS);
        Some(true)
    }
}

/// Whether `at`, an address that was dialled, is this server's: one it was `told`, or the one its connection has (`local`, `port`), by its number or by a name that stands for it.
pub(crate) fn own(at: &str, told: &[String], local: Option<IpAddr>, port: u16) -> bool {
    if told.iter().any(|t| authority(t).is_some_and(|t| t == at)) {
        return true;
    }
    let (Some((host, p)), Some(ip)) = (host_port(at), local) else { return false };
    let is = |x: IpAddr| x.to_canonical() == ip.to_canonical();
    p == port
        && match host.parse::<IpAddr>() {
            Ok(x) => is(x),
            Err(_) if host == "localhost" => ip.to_canonical().is_loopback(),
            Err(_) => (host, p).to_socket_addrs().is_ok_and(|mut all| all.any(|x| is(x.ip()))),
        }
}

/// Said once of each computer that sends the key itself; whether it was said now.
pub(crate) fn old_asks(who: Option<IpAddr>, what: &str) -> bool {
    static SAID: Mutex<Option<HashSet<Option<IpAddr>>>> = Mutex::new(None);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let said = said.get_or_insert_with(HashSet::new);
    let now = said.len() < 1024 && said.insert(who.map(|w| w.to_canonical()));
    if now {
        let who = who.map_or("a program on this computer".to_string(), |w| w.to_canonical().to_string());
        eprintln!("glyd: {who} {what} with the key of the shared weights itself, as a glyd older than {FIRST} does. The next version of Glyd refuses this: update it before this one.");
    }
    now
}

/// Why nothing was taken from a program that was asked with a proof of the key, or why it was sent none.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Unproved {
    /// It asks for the key itself: nothing of it was sent.
    Old,
    /// It does not answer now, with this status.
    Down(u16),
    /// It answers without asking for the key.
    Open,
    /// It takes no proof of this key.
    Another,
    /// It did not prove the key.
    Stranger,
    /// It has the key, and does not know the address it was asked at as its own.
    Elsewhere,
    /// It proved the key, and these are not the bytes that it sent.
    Changed,
    /// It proved the key and not its bytes, and there is no list of the model's pieces to hold them to.
    Unheld,
}

impl Unproved {
    /// In words, of the program at `at`: its address as it is typed, `http://HOST:PORT`.
    pub(crate) fn words(&self, at: &str) -> String {
        let key = crate::server::share::KEY;
        match self {
            Unproved::Old => format!("{at} asks for the key itself, as a glyd older than {FIRST} does, and it was not sent: update glyd there"),
            Unproved::Down(code) => format!("{at} answered {code}"),
            Unproved::Open => format!("{at} does not ask for the key in {key}, and nothing is taken from it: give it the same key, or leave {key} out here"),
            Unproved::Another => format!("{at} takes no proof of the key in {key} here: it has another key, or is another program"),
            Unproved::Stranger => format!("{at} does not prove the key in {key}: nothing is taken from it"),
            Unproved::Elsewhere => format!(
                "the server that answers at {at} does not know this address as its own: start it with --weights-address {at}, after those it is given already"
            ),
            Unproved::Changed => format!("what came from {at} is not what the server there sent: it was changed on the way, and nothing is made of it"),
            Unproved::Unheld => {
                format!("{at} gives bytes that its proof is not over, and the model has no list of its pieces to hold them to: nothing is taken from it")
            }
        }
    }
}

/// Why a request came to nothing: it failed (`E`), or the key was not proved.
pub(crate) enum Fault<E> {
    Sent(E),
    Key(Unproved),
}

/// What of an answer is looked at.
pub(crate) struct Seen {
    pub code: u16,
    /// Its `WWW-Authenticate` headers, its `Content-Range` (empty where it has none), its proof and its bytes' SHA-256.
    pub how: Vec<String>,
    pub range: String,
    pub proof: Option<String>,
    pub bytes: Option<String>,
}

impl Seen {
    pub(crate) fn of<B>(r: &ureq::http::Response<B>) -> Seen {
        let text = |v: &ureq::http::HeaderValue| v.to_str().ok().map(str::to_string);
        let one = |name: &str| r.headers().get(name).and_then(text);
        Seen {
            code: r.status().as_u16(),
            how: r.headers().get_all("www-authenticate").iter().filter_map(text).collect(),
            range: one("content-range").unwrap_or_default(),
            proof: one(PROOF),
            bytes: one(BYTES),
        }
    }

    /// The number in its `WWW-Authenticate`, and whether to ask again with it.
    fn number(&self) -> Option<(String, bool)> {
        let v = self.how.iter().find_map(|h| h.trim().strip_prefix(SCHEME))?;
        let (n, rest) = v.trim().strip_prefix("number=\"")?.split_once('"')?;
        let sane = !n.is_empty() && n.len() <= 200 && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
        sane.then(|| (n.to_string(), rest.contains("again=\"yes\"")))
    }
}

/// A request that was sent with proofs, one for each number the asking side had: what its answer is held to.
pub(crate) struct Sent(Vec<(Proofs, [u8; 32])>);

impl Sent {
    /// The SHA-256 that the bytes of the answer `seen` are held to, where it comes from one that has the key and is at the address dialled. None: they are held to no such.
    pub(crate) fn proved(&self, seen: &Seen) -> Result<Option<[u8; 32]>, Unproved> {
        let bytes = seen.bytes.as_deref().map(|b| unhex(b).ok_or(Unproved::Stranger)).transpose()?;
        let got = seen.proof.as_deref().and_then(unhex);
        let by = |(p, asked): &(Proofs, [u8; 32])| {
            got.is_some_and(|got| same_mac(&got, &p.mac("answers", &answer_bytes(asked, seen.code, &seen.range, bytes.as_ref()))))
        };
        match self.0.iter().any(by) {
            true if seen.code == ELSEWHERE => Err(Unproved::Elsewhere),
            true => Ok(bytes),
            false if seen.code == 429 || seen.code >= 500 => Err(Unproved::Down(seen.code)),
            false => Err(Unproved::Stranger),
        }
    }
}

/// One side that asks with the key, and the numbers that it was given at the one address it asks, the last one first, with when.
pub(crate) struct Asker {
    key: Key,
    numbers: Mutex<Vec<(String, Instant)>>,
}

impl Asker {
    pub(crate) fn new(key: &str) -> Asker {
        Asker { key: Key::of(key), numbers: Mutex::default() }
    }

    /// The numbers that may still hold, `new` first where one was given.
    fn known(&self, new: Option<String>) -> Vec<String> {
        let mut all = self.numbers.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|(n, at)| at.elapsed().as_secs() < HOLDS && Some(n) != new.as_ref());
        if let Some(n) = new {
            all.insert(0, (n, Instant::now()));
        }
        all.truncate(KNOWN);
        all.iter().map(|(n, _)| n.clone()).collect()
    }

    /// `asked` sent to `url` by `send` (with the `Authorization` it is given): with no proof first where no number is known, and again with one more number as often as there may be
    /// servers behind the address. The answer is not looked at further here: it is `Sent::proved` before anything of it is taken.
    pub(crate) fn ask<R, E>(
        &self,
        url: &str,
        asked: &Asked,
        send: impl Fn(Option<&str>) -> Result<R, E>,
        seen: impl Fn(&R) -> Seen,
    ) -> Result<(R, Sent), Fault<E>> {
        let Some(at) = authority(url) else { return Err(Fault::Key(Unproved::Stranger)) };
        let mut known = self.known(None);
        for _ in 0..KNOWN + 2 {
            let mine = nonce();
            let made = |n: &String| {
                let p = self.key.proofs(&at, n, &mine);
                let proof = p.mac("asks", &asked.bytes());
                (p, proof)
            };
            let all: Vec<(Proofs, [u8; 32])> = known.iter().map(made).collect();
            let auth = (!all.is_empty()).then(|| {
                let each = known.iter().zip(&all).map(|(n, (_, proof))| format!(" {n}={}", crate::service::hex(proof)));
                format!("{SCHEME} {at} {}{}", String::from_utf8_lossy(&mine), each.collect::<String>())
            });
            let r = send(auth.as_deref()).map_err(Fault::Sent)?;
            let s = seen(&r);
            match (s.code, s.number()) {
                (401, Some((n, again))) if again || auth.is_none() => known = self.known(Some(n)),
                (401, Some(_)) => return Err(Fault::Key(Unproved::Another)),
                (401, None) => return Err(Fault::Key(Unproved::Old)),
                _ if auth.is_some() => return Ok((r, Sent(all))),
                (200..=299, _) => return Err(Fault::Key(Unproved::Open)),
                (code @ (429 | 500..), _) => return Err(Fault::Key(Unproved::Down(code))),
                _ => return Err(Fault::Key(Unproved::Stranger)),
            }
        }
        Err(Fault::Key(Unproved::Another))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const NOW: u64 = 1000;

    /// The `Authorization` of one that asks for `target` at `at` with `key`, for a test that writes its own requests.
    pub(crate) fn proof_for(key: &str, at: &str, number: &str, method: &str, target: &str, body: &[u8]) -> String {
        asks(&Key::of(key), at, &[number], &Asked { method, target, range: "", body }).0
    }

    /// The header of one that asks at `at` with `key` for `asked`, with these numbers of the other side's; and what its answer is held to.
    fn asks(key: &Key, at: &str, numbers: &[&str], asked: &Asked) -> (String, Sent) {
        let mine = nonce();
        let all: Vec<_> = numbers.iter().map(|n| key.proofs(at, n, &mine)).map(|p| (p.clone(), p.mac("asks", &asked.bytes()))).collect();
        let each: String = numbers.iter().zip(&all).map(|(n, (_, proof))| format!(" {n}={}", crate::service::hex(proof))).collect();
        (format!("{SCHEME} {at} {}{each}", String::from_utf8_lossy(&mine)), Sent(all))
    }

    /// `key`'s answer to `auth`: the proved request, or whether to ask again and why.
    fn at(key: &Key, auth: &str, asked: &Asked, now: u64) -> Result<Pass, (bool, String)> {
        match key.gate(Some(auth), asked, now) {
            Gate::In(p) => Ok(p),
            Gate::Old => panic!("the key itself was not sent"),
            Gate::Out(code, how, why) => {
                assert!(code == 401 && how.starts_with("WWW-Authenticate: Glyd-Weights number=\""), "{code} {how}");
                Err((how.contains("again=\"yes\""), why))
            }
        }
    }

    const GET: Asked = Asked { method: "GET", target: "/v1/glyd/weights/a?x", range: "bytes=0-9", body: b"" };

    /// A server's number is given to anybody. It is made with nothing of the key: another process with the same key, which is all that one who guessed it would have, does not know it.
    #[test]
    fn a_number_says_nothing_of_the_key() {
        let (one, same) = (Key::of("one key of the weights"), Key::of("one key of the weights"));
        let number = one.number(NOW);
        assert!(one.holds(&number, NOW) && one.clone().holds(&number, NOW) && !same.holds(&number, NOW));
        let (made, mark) = number.rsplit_once('-').unwrap();
        for by in [&same.proves, &same.digest] {
            assert_ne!(crate::service::hex(&crate::service::hmac_sha256(by, made.as_bytes())), mark);
        }
        assert_ne!(crate::service::hex(&same.proofs("", made, &[0; 32]).mac("number", &[])), mark);
        // (the rest of it is the seconds of the process, and what was drawn for it)
        assert!(made.split_once('-').is_some_and(|(s, r)| s == "1000" && r.len() == 16) && one.number(NOW) != number);
    }

    /// A proof is good for the request it was made for, at the address it was made for, while the number holds: nothing of it may be another's.
    #[test]
    fn a_proof_is_good_for_one_question() {
        let (key, other) = (Key::of("one key of the weights"), Key::of("another key of theirs"));
        let number = key.number(NOW);
        let (auth, sent) = asks(&key, "gpu-1:8000", &[&number], &GET);
        let Ok(pass) = at(&key, &auth, &GET, NOW + 300) else { panic!("the right one is refused") };
        assert_eq!(pass.at, "gpu-1:8000");
        for asked in [
            Asked { method: "POST", ..GET },
            Asked { target: "/v1/glyd/weights/b?x", ..GET },
            Asked { range: "bytes=0-99", ..GET },
            Asked { body: b"x", ..GET },
        ] {
            assert!(at(&key, &auth, &asked, NOW).is_err_and(|(again, why)| !again && why.contains("no proof")));
        }
        // (put to another address: the address is what the proof is over, and not what a `Host` says)
        assert!(at(&key, &auth.replace("gpu-1:8000", "gpu-2:8000"), &GET, NOW).is_err_and(|(again, _)| !again));
        // (a number that holds no longer, one of a time to come, one that this side did not make, one with another time in it: asked for again)
        assert!(at(&key, &auth, &GET, NOW + 301).is_err_and(|(again, why)| again && why.contains("no number")));
        let changed = number.replacen("1000", "1001", 1);
        for n in ["x", "", "1000-ab-cd", &changed, &other.number(NOW), &key.number(NOW + 1)] {
            assert!(at(&key, &asks(&key, "gpu-1:8000", &[n], &GET).0, &GET, NOW).is_err_and(|(again, _)| again), "{n}");
        }
        assert!(at(&key, &asks(&other, "gpu-1:8000", &[&number], &GET).0, &GET, NOW).is_err_and(|(again, _)| !again));
        for bad in ["", "Bearer", "Bearer x", "Glyd-Weights", "Glyd-Weights gpu-1:8000", "Glyd-Weights gpu-1 0 a=b", "Basic one key of the weights"] {
            assert!(at(&key, bad, &GET, NOW).is_err_and(|(again, _)| again), "{bad}");
        }

        // the answer: its proof is over its status, its range and its bytes' SHA-256, and good for this question alone
        let seen = |lines: &str, code: u16, range: &str| {
            let of = |name: &str| lines.lines().find_map(|l| l.strip_prefix(name)).map(|v| v.trim_start_matches(": ").to_string());
            Seen { code, how: vec![], range: range.into(), proof: of(PROOF), bytes: of(BYTES) }
        };
        let hash = crate::chunks::hash(b"ten bytes.");
        let lines = pass.header(206, "bytes 0-9/99", Some(&hash));
        assert_eq!(sent.proved(&seen(&lines, 206, "bytes 0-9/99")), Ok(Some(hash)));
        let bare = pass.header(206, "bytes 0-9/99", None);
        assert_eq!(sent.proved(&seen(&bare, 206, "bytes 0-9/99")), Ok(None));
        let (_, another) = asks(&key, "gpu-1:8000", &[&number], &GET);
        assert_eq!(another.proved(&seen(&lines, 206, "bytes 0-9/99")), Err(Unproved::Stranger));
        assert_eq!(sent.proved(&seen(&lines, 200, "bytes 0-9/99")), Err(Unproved::Stranger));
        assert_eq!(sent.proved(&seen(&lines, 206, "bytes 0-9/98")), Err(Unproved::Stranger));
        // (its bytes' SHA-256 changed, taken away or put in)
        let hex = crate::service::hex(&hash);
        for lines in [lines.replace(&hex, &"0".repeat(64)), lines.replace(&hex, "x"), lines.replace(BYTES, "X-Other"), format!("{BYTES}: {hex}\r\n{bare}")] {
            assert_eq!(sent.proved(&seen(&lines, 206, "bytes 0-9/99")), Err(Unproved::Stranger), "{lines}");
        }
        assert_eq!(sent.proved(&seen("", 503, "")), Err(Unproved::Down(503)));
        assert_eq!(sent.proved(&seen(&pass.header(421, "", Some(&hash)), 421, "")), Err(Unproved::Elsewhere));
    }

    /// Servers behind one address each know their own numbers alone: a request has a proof for each that was given, and each server finds its own.
    #[test]
    fn a_request_has_a_proof_for_each_server_behind_the_address() {
        let servers = [0; 3].map(|_| Key::of("one key of the weights"));
        let numbers: Vec<String> = servers.iter().map(|k| k.number(NOW)).collect();
        let numbers: Vec<&str> = numbers.iter().map(String::as_str).collect();
        let (auth, sent) = asks(&servers[0], "glyd:8000", &numbers, &GET);
        for k in &servers {
            let Ok(pass) = at(k, &auth, &GET, NOW) else { panic!("one does not find its own") };
            let line = pass.header(200, "", None);
            let seen =
                Seen { code: 200, how: vec![], range: String::new(), proof: line.trim().strip_prefix("X-Glyd-Proof: ").map(str::to_string), bytes: None };
            assert_eq!(sent.proved(&seen), Ok(None));
        }
        assert!(at(&servers[2], &asks(&servers[0], "glyd:8000", &numbers[..2], &GET).0, &GET, NOW).is_err_and(|(again, _)| again));
        // (the last ones are kept, each once)
        let asker = Asker::new("one key of the weights");
        (0..12).for_each(|i| drop(asker.known(Some(format!("n{i}")))));
        assert_eq!(asker.known(Some("n9".into())), ["n9", "n11", "n10", "n8", "n7", "n6", "n5", "n4"]);
        assert_eq!(asker.known(None).len(), KNOWN);
    }

    /// A request that changes something is made once, as long as its number holds; one that is let go of by then has a number that holds no longer.
    #[test]
    fn a_request_is_known_again_for_as_long_as_its_number_holds() {
        let key = Key::of("one key of the weights");
        let pass = |now: u64| at(&key, &asks(&key, "b:1", &[&key.number(now)], &GET).0, &GET, now).ok().unwrap();
        let (once, one) = (Once::default(), pass(NOW));
        assert_eq!([NOW, NOW, NOW + HOLDS].map(|now| once.first(&one, now)), [Some(true), Some(false), Some(false)]);
        assert_eq!((once.first(&pass(NOW), NOW), once.0.lock().unwrap().len()), (Some(true), 2));
        assert_eq!(once.first(&pass(NOW + 2 * HOLDS), NOW + 2 * HOLDS), Some(true));
        assert_eq!(once.0.lock().unwrap().len(), 1, "those whose numbers hold no longer are let go");
    }

    /// Each reason names the address as a person can type it, and the key by its name alone.
    #[test]
    fn why_nothing_was_taken_in_words() {
        use Unproved::*;
        let at = "http://gpu-1:8000";
        let all = [Old, Down(503), Open, Another, Stranger, Elsewhere, Changed, Unheld].map(|u| u.words(at));
        for w in &all {
            assert!(w.contains(at) && w.matches("://").count() == w.matches("http://gpu-1:8000").count(), "{w}");
        }
        assert!(
            all[0].contains(&format!("older than {FIRST}")) && all[1].ends_with("answered 503") && all[5].contains("--weights-address http://gpu-1:8000,"),
            "{all:?}"
        );
    }

    /// A server's own addresses: those it was told, and the one its connection has, by number or by a name that stands for it.
    #[test]
    fn a_server_knows_its_own_addresses() {
        let told = ["http://Glyd.models.svc:8000".to_string(), "https://weights.test".to_string()];
        let here = Some(IpAddr::from([127, 0, 0, 1]));
        for at in ["glyd.models.svc:8000", "weights.test:443", "127.0.0.1:9", "localhost:9", "[::ffff:127.0.0.1]:9"] {
            assert!(own(at, &told, here, 9), "{at}");
        }
        for at in ["glyd.models.svc:8001", "weights.test:80", "127.0.0.1:8", "127.0.0.2:9", "localhost:8", "no-such-name.invalid:9", "", ":9"] {
            assert!(!own(at, &told, here, 9), "{at}");
        }
        assert!(!own("127.0.0.1:9", &told, None, 9));
        assert_eq!(authority("http://[::1]:8000/x").as_deref(), Some("[::1]:8000"));
        assert_eq!(host_port("[::1]:8000"), Some(("::1", 8000)));
    }

    /// A key that could be found by trying is taken nowhere, and the words have the line that makes one, and not the key.
    #[test]
    fn a_short_key_is_refused() {
        for (key, n) in [("?", "1 character,"), ("fifteen letters", "15 characters")] {
            let r = long_enough(key.into()).unwrap_err();
            assert!(r.what.contains("GLYD_WEIGHTS_KEY") && r.what.contains(n) && !r.what.contains(key) && r.fix.contains("openssl rand -hex 32"), "{r}");
        }
        assert_eq!(long_enough("sixteen letters.".into()).unwrap(), "sixteen letters.");
    }
}
