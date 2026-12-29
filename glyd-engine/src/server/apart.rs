//! Prompts read by one engine process and answers written by another on the same computer (#202): `glyd serve --role prompts --handover 127.0.0.1:PORT` reads
//! them, `glyd serve --role answers --handover 127.0.0.1:PORT` has the clients and writes. Both load the same model.
//!
//! A request comes to the writing side. Where its prompt is one the reading side can read for it (`wanted`), the writing side keeps room in its host tier
//! first (`Sched::kv_reserve`), then asks (`Peer::ask`: an `Order`, the prompt's whole blocks as token ids, with the request's cache scope). The reading side
//! runs them as a sequence of its own and sends the blocks as they are read (`read_for`), over a `KvTransport` (src/server/kvwire.rs). They wait in the
//! writing side's thread, within the room kept, until the transfer is whole and its checksum right; then each is read against the engine's shape and all go
//! into the host tier (`Sched::kv_fill`), and the sequence is let in as one whose start the tier holds. It runs the prompt's tokens after the last whole block
//! itself, the last one always, and draws the first token with its own sampler: no sampling state crosses.
//!
//! Every failure has one end: the writing side reads the prompt itself. The room is the `Held`'s, which gives it back however the handover ends.
//!
//! `Peer` is how the reading side is reached and `KvSource` the receiving end of one transfer: another transport is another implementation of the two here,
//! and of `KvTransport` on the reading side; `hand` and `read_for` stay as they are. `Loopback` is the one there is: TCP on this computer's own addresses.
//!
//! ```text
//! answers  "GLYDPA\r\n", version u32 (1), a nonce (32 bytes)
//! prompts  a nonce (32), its proof (32)
//! answers  its proof (32); the order: header length u32 and header (JSON), token count u32 and tokens (u32 each), its MAC (32)
//! prompts  status u8 (0 taken, 1 refused), length u32 and its own `About` (JSON), or why not in words
//! prompts  the transfer (src/server/kvwire.rs), which `answers` ends with its word
//! ```
//!
//! A proof is an HMAC under a key made of the account's secret, over the side's name, the address dialled and both nonces: neither side sends anything of a
//! prompt, or takes one, before the other proved itself for that address.

use super::kvfile::{Block, Header, KvJob};
use super::kvwire::{self, KvTransport, Limits, Receipt};
use super::{Job, Shared};
use crate::kv::PAGE;
use crate::kv_host::{Form, HostBlock};
use crate::sched::{Ev, Reply, Space, Submit};
use glyd_gpu::json::{self, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAGIC: &[u8; 8] = b"GLYDPA\r\n";
const VERSION: u32 = 1;
/// The most bytes of an order's header, and of the reading side's answer to it.
const MAX_HEADER: usize = 64 << 10;
/// The fewest blocks a handover is made for: a prompt with fewer left to read is read where it is answered.
const LEAST: usize = 16;
/// The most handovers at once on one side: a prompt past them is read where it is answered, and a connection past them is closed.
const MOST: usize = 64;
/// The most blocks asked of the engine at once: what one of its rounds copies.
const BATCH: usize = 32;
/// The longest the two sides take to know each other, the longest a side waits for the other's next byte, and the longest a whole handover takes.
const GREET: Duration = Duration::from_secs(2);
const QUIET: Duration = Duration::from_secs(30);
const WHOLE: Duration = Duration::from_secs(600);
/// How long the reading side is not asked again once it was not there.
const REST: Duration = Duration::from_secs(5);
/// How often a wait looks at whether its request has ended.
const TICK: Duration = Duration::from_millis(100);
/// The reasons to read a prompt alone that are told before the cache is looked at (`Apart::stats_field`).
const OPEN: [&str; 5] = ["images", "adapter", "prompt_logprobs", "short", "busy"];

/// What this process does of the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prompts,
    Answers,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Side::Prompts => "prompts",
            Side::Answers => "answers",
        }
    }
}

/// `--role` and `--handover` of `a`: None for a server that does both, as one does where neither is given. A role with no address, an address that is not this
/// computer's own, and what does not go with a role are refused, before a model loads.
pub fn asked(a: &crate::args::Args) -> crate::ui::Done<Option<(Side, SocketAddr)>> {
    use crate::ui::Refusal;
    const HOW: &str =
        "Give both servers the same address of this computer: --role prompts --handover 127.0.0.1:8100, and --role answers --handover 127.0.0.1:8100";
    let side = match a.flag("role") {
        None | Some("both") => None,
        Some("prompts") => Some(Side::Prompts),
        Some("answers") => Some(Side::Answers),
        Some(other) => {
            return Err(Refusal::new(format!("--role {other}: not a role"), "Give prompts, answers or both (both is what a server does without it)"))
        }
    };
    let Some(side) = side else {
        return match a.flag("handover") {
            Some(_) => Err(Refusal::new("--handover: this server reads its prompts and writes its answers itself", HOW)),
            None => Ok(None),
        };
    };
    let role = side.name();
    let Some(at) = a.flag("handover") else { return Err(Refusal::new(format!("--role {role}: no --handover"), HOW)) };
    let addr: SocketAddr = at.trim().parse().map_err(|_| Refusal::new(format!("--handover {at}: not an address and a port"), HOW))?;
    if !addr.ip().to_canonical().is_loopback() || addr.port() == 0 {
        return Err(Refusal::new(format!("--handover {at}: prompts are handed over on this computer alone"), HOW));
    }
    let not = |flag: &str, why: &str| Err(Refusal::new(format!("--role {role}: {why}"), format!("Leave out --role, or {flag}")));
    if a.has("with") {
        return not("--with", "a server of two models reads and writes both");
    }
    if a.has("exact-replies") {
        return not("--exact-replies", "exact replies are held within one process");
    }
    if crate::kv_host::asked(a)? == Some(0) {
        return not("--kv-host-memory 0", "prompts are handed over by way of the host tier of KV pages, which --kv-host-memory 0 turns off");
    }
    Ok(Some((side, addr)))
}

// ---- who the two are ------------------------------------------------------------------------------------------------------------------------------------

/// What must be the same on both sides for a block's bytes to mean the same: the build, the model with its revision, level and files, and the engine's form of
/// its blocks (its description, layout, 12-bit tables and states).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct About {
    pub build: String,
    pub model: String,
    pub revision: String,
    pub level: String,
    pub pack: String,
    pub engine: String,
}

impl About {
    fn new(sh: &Shared, engine: String) -> About {
        let (model, revision, level) = super::kvfile::identity(sh);
        let build = format!(
            "{} {} {}{}",
            env!("CARGO_PKG_VERSION"),
            option_env!("GLYD_SOURCE_COMMIT").unwrap_or(""),
            crate::vendor::here().kernels,
            if cfg!(feature = "dev") { " development" } else { "" }
        );
        About { build, model, revision, level, pack: pack_of(sh), engine }
    }

    fn fields(&self) -> [(&'static str, &String); 6] {
        [("build", &self.build), ("model", &self.model), ("revision", &self.revision), ("level", &self.level), ("pack", &self.pack), ("engine", &self.engine)]
    }

    fn json(&self) -> Vec<(String, Value)> {
        self.fields().iter().map(|(k, v)| (k.to_string(), Value::String(v.to_string()))).collect()
    }

    fn of(v: &Value) -> Result<About, String> {
        let s = |k: &str| text_of(v, k);
        Ok(About { build: s("build")?, model: s("model")?, revision: s("revision")?, level: s("level")?, pack: s("pack")?, engine: s("engine")? })
    }

    /// Err, each difference by name, where `other` is not this.
    fn same(&self, other: &About) -> Result<(), String> {
        let differ: Vec<&str> = self.fields().iter().zip(other.fields()).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
        if differ.is_empty() {
            return Ok(());
        }
        Err(format!(
            "the two servers are not the same in: {} (one has {} {}, the other {} {})",
            differ.join(", "),
            self.model,
            self.level,
            other.model,
            other.level
        ))
    }
}

/// The SHA-256 of what /v1/glyd/info says of the model's files, with their digests, and of its level; nothing where the server has no description.
fn pack_of(sh: &Shared) -> String {
    use sha2::{Digest, Sha256};
    let Some(info) = sh.rt.info.get() else { return String::new() };
    let mut h = Sha256::new();
    for (part, but) in [("model", "id"), ("level", "requested")] {
        if let Some((_, Value::Object(m))) = info.about.iter().find(|x| x.0 == part) {
            let kept: Vec<(String, Value)> = m.iter().filter(|(k, _)| k != but).cloned().collect();
            h.update(json::to_compact(&Value::Object(kept)));
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn text_of(v: &Value, k: &str) -> Result<String, String> {
    v.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(|| format!("no {k}"))
}

// ---- the greeting and the order --------------------------------------------------------------------------------------------------------------------------

/// What both sides know once each has proved itself: the key and what every MAC of this connection is over.
struct Proofs {
    key: [u8; 32],
    over: Vec<u8>,
}

impl Proofs {
    fn new(key: [u8; 32], at: SocketAddr, answers: &[u8; 32], prompts: &[u8; 32]) -> Proofs {
        let mut over = format!("{}\0{}\0", at.ip().to_canonical(), at.port()).into_bytes();
        over.extend_from_slice(answers);
        over.extend_from_slice(prompts);
        Proofs { key, over }
    }

    fn mac(&self, what: &str, bytes: &[u8]) -> [u8; 32] {
        let mut m = format!("glyd-handover {what}\0").into_bytes();
        m.extend_from_slice(&self.over);
        m.extend_from_slice(bytes);
        crate::service::hmac_sha256(&self.key, &m)
    }
}

/// Compared whole, however early they part.
fn same_mac(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

fn nonce() -> [u8; 32] {
    crate::service::random_hex(16).into_bytes().try_into().expect("32 hex digits")
}

fn take<const N: usize>(s: &mut impl Read, what: &str) -> Result<[u8; N], String> {
    let mut b = [0u8; N];
    s.read_exact(&mut b).map_err(|e| format!("{what}: {e}"))?;
    Ok(b)
}

fn put(s: &mut impl Write, b: &[u8]) -> Result<(), String> {
    s.write_all(b).and_then(|()| s.flush()).map_err(|e| format!("the other side's connection: {e}"))
}

/// `n` bytes, the caller having bounded `n`.
fn take_n(s: &mut impl Read, n: usize, what: &str) -> Result<Vec<u8>, String> {
    let mut b = vec![0u8; n];
    s.read_exact(&mut b).map_err(|e| format!("{what}: {e}"))?;
    Ok(b)
}

/// The writing side's greeting to the reading side at `at`.
fn greet_prompts(s: &mut (impl Read + Write), key: [u8; 32], at: SocketAddr) -> Result<Proofs, String> {
    let mine = nonce();
    put(s, &[&MAGIC[..], &VERSION.to_le_bytes(), &mine].concat())?;
    let theirs = take::<32>(s, "the reading side's greeting")?;
    let proof = take::<32>(s, "the reading side's proof")?;
    let p = Proofs::new(key, at, &mine, &theirs);
    if !same_mac(&proof, &p.mac("prompts", &[])) {
        return Err(format!("{at} did not prove that it is this account's glyd serve"));
    }
    put(s, &p.mac("answers", &[]))?;
    Ok(p)
}

/// The reading side's greeting, to one that dialled `at`.
fn greet_answers(s: &mut (impl Read + Write), key: [u8; 32], at: SocketAddr) -> Result<Proofs, String> {
    if take::<8>(s, "the greeting")? != *MAGIC {
        return Err("not a handover (no GLYDPA mark)".into());
    }
    let version = u32::from_le_bytes(take(s, "the version")?);
    if version != VERSION {
        return Err(format!("a handover of version {version}; this server reads version {VERSION}"));
    }
    let theirs = take::<32>(s, "the greeting")?;
    let mine = nonce();
    let p = Proofs::new(key, at, &theirs, &mine);
    put(s, &[&mine[..], &p.mac("prompts", &[])].concat())?;
    if !same_mac(&take(s, "the writing side's proof")?, &p.mac("answers", &[])) {
        return Err("the writing side did not prove that it is this account's glyd serve".into());
    }
    Ok(p)
}

/// What the writing side asks for: the blocks of `tokens` (whole blocks, from the prompt's first on) after the first `from`, in the cache scope `scope`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Order {
    pub about: About,
    pub scope: u64,
    pub from: usize,
    pub priority: i32,
    pub tokens: Vec<u32>,
}

impl Order {
    fn bytes(&self, p: &Proofs) -> Vec<u8> {
        let mut head = self.about.json();
        head.push(("scope".into(), Value::from(format!("{:016x}", self.scope).as_str())));
        head.push(("from".into(), Value::from(self.from as u64)));
        head.push(("priority".into(), Value::from(self.priority.to_string().as_str())));
        let head = json::to_compact(&Value::Object(head));
        let mut o = Vec::with_capacity(8 + head.len() + 4 * self.tokens.len() + 32);
        o.extend_from_slice(&(head.len() as u32).to_le_bytes());
        o.extend_from_slice(head.as_bytes());
        o.extend_from_slice(&(self.tokens.len() as u32).to_le_bytes());
        for t in &self.tokens {
            o.extend_from_slice(&t.to_le_bytes());
        }
        let mac = p.mac("order", &o);
        o.extend_from_slice(&mac);
        o
    }

    /// An order of at most `most` tokens, every length checked before its bytes are taken.
    fn read(s: &mut impl Read, p: &Proofs, most: usize) -> Result<Order, String> {
        let n = take::<4>(s, "the order")?;
        let len = u32::from_le_bytes(n) as usize;
        if len > MAX_HEADER {
            return Err(format!("the order's header is {len} bytes, past {MAX_HEADER}"));
        }
        let head = take_n(s, len, "the order's header")?;
        let count = take::<4>(s, "the order")?;
        let tokens = u32::from_le_bytes(count) as usize;
        if tokens == 0 || tokens % PAGE != 0 || tokens > most {
            return Err(format!("{tokens} tokens: not whole blocks of {PAGE}, or past the {most} this server takes"));
        }
        let raw = take_n(s, 4 * tokens, "the order's tokens")?;
        let mac = take::<32>(s, "the order's end")?;
        if !same_mac(&mac, &p.mac("order", &[&n[..], &head, &count, &raw].concat())) {
            return Err("the order's bytes are not those that were sent".into());
        }
        let v = std::str::from_utf8(&head).ok().and_then(|t| json::parse(t).ok()).ok_or("the order's header is not JSON")?;
        let order = Order {
            about: About::of(&v)?,
            scope: u64::from_str_radix(&text_of(&v, "scope")?, 16).map_err(|_| "the order's scope is no number")?,
            from: v.get("from").and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok()).ok_or("no from")?,
            priority: text_of(&v, "priority")?.parse().map_err(|_| "the order's priority is no number")?,
            tokens: raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect(),
        };
        if order.from >= tokens / PAGE {
            return Err(format!("blocks from {} on, where the tokens make {}", order.from, tokens / PAGE));
        }
        Ok(order)
    }
}

/// The reading side's answer to an order: its own `About`, or why it does not take it.
fn answer(s: &mut impl Write, said: &Result<About, String>) -> Result<(), String> {
    let (status, text) = match said {
        Ok(about) => (0u8, json::to_compact(&Value::Object(about.json()))),
        Err(why) => (1, why.chars().take(1000).collect()),
    };
    put(s, &[&[status][..], &(text.len() as u32).to_le_bytes(), text.as_bytes()].concat())
}

fn answered(s: &mut impl Read) -> Result<About, Fault> {
    let lost = Fault::Lost;
    let [status] = take::<1>(s, "the reading side's answer").map_err(lost)?;
    let len = u32::from_le_bytes(take(s, "the reading side's answer").map_err(lost)?) as usize;
    if len > MAX_HEADER {
        return Err(lost(format!("the reading side's answer is {len} bytes, past {MAX_HEADER}")));
    }
    let text = String::from_utf8_lossy(&take_n(s, len, "the reading side's answer").map_err(lost)?).into_owned();
    match status {
        0 => json::parse(&text).map_err(|e| e.to_string()).and_then(|v| About::of(&v)).map_err(|e| lost(format!("the reading side's answer: {e}"))),
        _ => Err(Fault::Refused(format!("the reading side did not take the prompt: {text}"))),
    }
}

// ---- the ways between the two --------------------------------------------------------------------------------------------------------------------------------

/// Why the reading side did not read a prompt: it said so, or it is not there (and is not asked again for a while).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    Refused(String),
    Lost(String),
}

/// The receiving end of one transfer, whatever carries it: `kvwire::receive`'s terms.
pub trait KvSource {
    fn take(
        &mut self,
        limits: Limits,
        accept: &mut dyn FnMut(&Header, &[u32]) -> Result<(), String>,
        place: &mut dyn FnMut(Block) -> Result<(), String>,
    ) -> Result<Receipt, String>;
}

/// The reading side as the writing side reaches it. `stop`: the request has ended, and so does what it waits for.
pub trait Peer: Send + Sync {
    fn ask(&self, order: &Order, stop: &Arc<AtomicBool>) -> Result<Box<dyn KvSource>, Fault>;
}

/// The reading side at a loopback address, over TCP.
struct Loopback {
    at: SocketAddr,
    key: [u8; 32],
}

impl Peer for Loopback {
    fn ask(&self, order: &Order, stop: &Arc<AtomicBool>) -> Result<Box<dyn KvSource>, Fault> {
        let tcp = TcpStream::connect_timeout(&self.at, GREET).map_err(|e| Fault::Lost(format!("the reading side at {}: {e}", self.at)))?;
        let mut s = Timed::new(tcp, stop.clone());
        let p = greet_prompts(&mut s, self.key, self.at).map_err(Fault::Lost)?;
        s.known();
        put(&mut s, &order.bytes(&p)).map_err(Fault::Lost)?;
        let theirs = answered(&mut s)?;
        order.about.same(&theirs).map_err(Fault::Refused)?;
        Ok(Box::new(s))
    }
}

impl KvSource for Timed {
    fn take(
        &mut self,
        limits: Limits,
        accept: &mut dyn FnMut(&Header, &[u32]) -> Result<(), String>,
        place: &mut dyn FnMut(Block) -> Result<(), String>,
    ) -> Result<Receipt, String> {
        kvwire::receive(self, limits, |h, t| accept(h, t), |b| place(b))
    }
}

/// A connection whose reads and writes end: at the request's end, once the other side has been quiet for `quiet`, and at `until` whatever it sends.
struct Timed {
    tcp: TcpStream,
    stop: Arc<AtomicBool>,
    quiet: Duration,
    until: Instant,
}

impl Timed {
    /// A connection to one not known yet.
    fn new(tcp: TcpStream, stop: Arc<AtomicBool>) -> Timed {
        let _ = tcp.set_nodelay(true);
        Timed { tcp, stop, quiet: GREET, until: Instant::now() + GREET }
    }

    /// The other side proved itself: the times of a transfer from now on.
    fn known(&mut self) {
        (self.quiet, self.until) = (QUIET, Instant::now() + WHOLE);
    }

    fn within<T>(&mut self, mut f: impl FnMut(&mut TcpStream, Duration) -> std::io::Result<T>) -> std::io::Result<T> {
        use std::io::{Error, ErrorKind};
        let began = Instant::now();
        loop {
            let now = Instant::now();
            if self.stop.load(Relaxed) {
                return Err(Error::other("the request ended"));
            }
            if now >= self.until || now - began >= self.quiet {
                return Err(Error::new(ErrorKind::TimedOut, "the other side took too long"));
            }
            let wait = TICK.min(self.until - now).max(Duration::from_millis(1));
            match f(&mut self.tcp, wait) {
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
                r => return r,
            }
        }
    }
}

impl Read for Timed {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        self.within(|s, wait| s.set_read_timeout(Some(wait)).and_then(|()| s.read(b)))
    }
}

impl Write for Timed {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.within(|s, wait| s.set_write_timeout(Some(wait)).and_then(|()| s.write(b)))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.tcp.flush()
    }
}

/// Whether the writing side has closed its connection, or said something while it had only to wait: a transfer goes on for neither.
fn gone(tcp: &TcpStream) -> bool {
    let _ = tcp.set_read_timeout(Some(Duration::from_millis(1)));
    match tcp.peek(&mut [0u8; 1]) {
        Ok(_) => true,
        Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted),
    }
}

// ---- the server's part ---------------------------------------------------------------------------------------------------------------------------------

/// A server's part of the two (`Context::apart`).
pub struct Apart {
    side: Side,
    /// The reading side, for the one that writes.
    peer: Option<Box<dyn Peer>>,
    least: usize,
    now: AtomicUsize,
    /// Until when the reading side is not asked.
    rests: Mutex<Option<Instant>>,
    /// The prompts handed over (read here for the other side, or by it for this one), and their tokens.
    prompts: AtomicU64,
    tokens: AtomicU64,
    /// The prompts the writing side read itself, by why.
    alone: Mutex<std::collections::BTreeMap<&'static str, u64>>,
    /// The last handover that failed, and the words last printed of one.
    failed: Mutex<Option<(&'static str, String)>>,
    said: Mutex<Option<String>>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Apart {
    fn new(side: Side, peer: Option<Box<dyn Peer>>, least: usize) -> Apart {
        Apart {
            side,
            peer,
            least,
            now: Default::default(),
            rests: Default::default(),
            prompts: Default::default(),
            tokens: Default::default(),
            alone: Default::default(),
            failed: Default::default(),
            said: Default::default(),
        }
    }

    /// One more handover at once, where there is a place for it.
    fn enter(self: &Arc<Self>) -> Option<Place> {
        let place = Place(self.clone());
        (self.now.fetch_add(1, Relaxed) < MOST).then_some(place)
    }

    fn done(&self, tokens: usize) {
        self.prompts.fetch_add(1, Relaxed);
        self.tokens.fetch_add(tokens as u64, Relaxed);
        *lock(&self.said) = None;
    }

    fn read_alone(&self, why: &'static str) {
        *lock(&self.alone).entry(why).or_insert(0) += 1;
    }

    /// A handover failed (`why`: its word): kept for /stats, and printed where it is not what the last one printed.
    fn failed(&self, why: &'static str, words: &str, then: &str) {
        *lock(&self.failed) = Some((why, words.to_string()));
        let mut said = lock(&self.said);
        if said.as_deref() != Some(words) {
            eprintln!("glyd: a prompt was not handed over: {words}{then}");
            *said = Some(words.to_string());
        }
    }

    /// /stats' `handover` (with its leading comma). `tell`: as `kv_host::Gauges::stats_field` has it. Without it what depends on what the cache holds is null (the
    /// counts, the room), `alone` has the reasons a request itself gives (`OPEN`), and the last failure is its word.
    pub fn stats_field(&self, tell: bool, room: u64) -> String {
        let told = |n: u64| if tell { Value::from(n) } else { Value::Null };
        let alone = lock(&self.alone).iter().filter(|(k, _)| tell || OPEN.contains(k)).map(|(k, &n)| (k.to_string(), Value::from(n))).collect();
        let last = lock(&self.failed).as_ref().map_or(Value::Null, |(why, words)| Value::from(if tell { words.as_str() } else { why }));
        let v = Value::Object(vec![
            ("role".into(), Value::from(self.side.name())),
            ("prompts".into(), told(self.prompts.load(Relaxed))),
            ("tokens".into(), told(self.tokens.load(Relaxed))),
            ("alone".into(), Value::Object(alone)),
            ("room_bytes".into(), told(room)),
            ("last_failure".into(), last),
        ]);
        format!(",\"handover\":{}", json::to_compact(&v))
    }
}

/// One handover's place among those at once (`MOST`), given back as it is dropped.
struct Place(Arc<Apart>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.now.fetch_sub(1, Relaxed);
    }
}

// ---- the writing side ----------------------------------------------------------------------------------------------------------------------------------

/// Room kept in the host tier (`Sched::kv_reserve`): given back as this is dropped, however the handover ends, but for one its sequence was sent for.
pub struct Held {
    space: Space,
    tx: Option<Sender<Job>>,
}

impl Held {
    pub fn new(space: Space, tx: Sender<Job>) -> Held {
        Held { space, tx: Some(tx) }
    }

    /// The request the room was kept for, sent to the scheduler with it: the room closes once the sequence waits no more.
    fn handed(mut self, sub: Submit) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Job::Kv(KvJob::Handed { room: self.space.room, sub: Box::new(sub) }));
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Job::Kv(KvJob::Release { room: self.space.room }));
        }
    }
}

/// Why the writing side reads a prompt itself: a word for /stats, with what failed where something did.
type Alone = (&'static str, Option<String>);

/// This server writes the answers of prompts read at `at`, from now on.
pub fn answers(sh: &Shared, at: SocketAddr) -> Result<(), String> {
    let peer = Loopback { at, key: crate::service::handover_key()? };
    let a = Arc::new(Apart::new(Side::Answers, Some(Box::new(peer)), LEAST));
    sh.rt.apart.set(a).map_err(|_| "this server has a role already".to_string())
}

/// Whether the prompt of `sub` is one for the reading side: this is the writing side, and nothing it does not carry is asked for (counted by name where it is).
pub fn wanted(sh: &Shared, sub: &Submit) -> bool {
    let Some(a) = sh.rt.apart.get().filter(|a| a.side == Side::Answers) else { return false };
    let why = if !sub.images.is_empty() {
        "images"
    } else if sub.reply.adapter > 0 {
        "adapter"
    } else if sub.reply.params.prompt_logprobs.is_some() {
        "prompt_logprobs"
    } else if sub.prompt.len().saturating_sub(1) / PAGE < a.least {
        "short"
    } else if lock(&a.rests).is_some_and(|until| Instant::now() < until) {
        "peer"
    } else {
        return true;
    };
    a.read_alone(why);
    false
}

/// `sub` sent to the scheduler once the reading side has read its prompt, or could not: on a thread of its own, which nothing else waits for.
pub fn hand_over(sh: &Arc<Shared>, tx: &Sender<Job>, sub: Submit) {
    let Some(a) = sh.rt.apart.get().cloned() else { return drop(tx.send(Job::Direct(sub))) };
    let Some(place) = a.enter() else {
        a.read_alone("busy");
        return drop(tx.send(Job::Direct(sub)));
    };
    let cell = Arc::new(Mutex::new(Some(sub)));
    let (inner, sh, out) = (cell.clone(), sh.clone(), tx.clone());
    let spawned = std::thread::Builder::new().name("glyd-handover".into()).spawn(move || {
        let Some(sub) = lock(&inner).take() else { return };
        let _place = place;
        match hand(&sh, &out, &a, &sub) {
            Ok(held) => held.handed(sub),
            Err((why, words)) => {
                a.read_alone(why);
                if let Some(words) = words {
                    a.failed(why, &words, ": it is read here");
                }
                let _ = out.send(Job::Direct(sub));
            }
        }
    });
    if spawned.is_err() {
        if let Some(sub) = lock(&cell).take() {
            let _ = tx.send(Job::Direct(sub));
        }
    }
}

/// The engine's answer to a job, unless the request ends first.
fn told<T>(back: &Receiver<T>, stop: &AtomicBool) -> Result<T, Alone> {
    loop {
        match back.recv_timeout(TICK) {
            Ok(x) => return Ok(x),
            Err(RecvTimeoutError::Timeout) if !stop.load(Relaxed) => {}
            Err(RecvTimeoutError::Timeout) => return Err(("stopped", None)),
            Err(RecvTimeoutError::Disconnected) => return Err(("engine", None)),
        }
    }
}

/// The prompt of `sub` read by the reading side and its blocks in this side's host tier, in the room given.
fn hand(sh: &Shared, tx: &Sender<Job>, a: &Apart, sub: &Submit) -> Result<Held, Alone> {
    let ask = |j: KvJob| tx.send(Job::Kv(j)).map_err(|_| ("engine", None));
    let (out, back) = std::sync::mpsc::channel();
    ask(KvJob::Reserve { tokens: Arc::new(sub.prompt.clone()), scope: sub.scope, least: a.least, who: (sub.priority, sub.key), out })?;
    let held = match told(&back, &sub.abort)? {
        Ok(Some(held)) => held,
        Ok(None) => return Err(("held", None)),
        Err(why) => return Err(("no_room", Some(format!("no room for its blocks: {why}")))),
    };
    let room = &held.space;
    let order = Order {
        about: About::new(sh, room.form.clone()),
        scope: sub.scope,
        from: room.from,
        priority: sub.priority,
        tokens: sub.prompt[..room.upto * PAGE].to_vec(),
    };
    let lost = |words: String| {
        if sub.abort.load(Relaxed) {
            return ("stopped", None);
        }
        *lock(&a.rests) = Some(Instant::now() + REST);
        ("peer", Some(words))
    };
    let peer = a.peer.as_ref().ok_or(("peer", None))?;
    let mut source = peer.ask(&order, &sub.abort).map_err(|f| match f {
        Fault::Refused(words) => ("refused", Some(words)),
        Fault::Lost(words) => lost(words),
    })?;
    let blocks = gather(&mut *source, &order, room).map_err(lost)?;
    let (out, back) = std::sync::mpsc::channel();
    ask(KvJob::Fill { room: room.room, form: room.form.clone(), blocks, out })?;
    told(&back, &sub.abort)?.map_err(|why| ("refused", Some(why)))?;
    a.done((room.upto - room.from) * PAGE);
    Ok(held)
}

/// The blocks `order` asks for, taken from `source`: under a header that is this engine's, each under the name its tokens have in the order's scope, within
/// the bytes the room has. All of them, or none.
fn gather(source: &mut dyn KvSource, order: &Order, room: &Space) -> Result<Vec<(u128, HostBlock)>, String> {
    let root = crate::kv::block_root(order.scope);
    let names = &crate::kv::block_names(root, &order.tokens)[order.from..];
    let form = std::cell::Cell::new(Form::Bf16);
    let mut got: Vec<(u128, HostBlock)> = Vec::with_capacity(names.len());
    source.take(
        Limits { block_bytes: room.block_bytes, total_bytes: room.bytes },
        &mut |theirs, tokens| {
            form.set(form_of(&theirs.form).ok_or_else(|| format!("blocks of the form {}, which is none of this engine's", theirs.form))?);
            kvwire::same_blocks(&header(&order.about, form.get(), root), theirs)?;
            if theirs.scope != format!("{root:032x}") || tokens != &order.tokens[order.from * PAGE..] {
                return Err("blocks of another prompt".into());
            }
            Ok(())
        },
        &mut |b| {
            if names.get(got.len()) != Some(&b.key) {
                return Err(format!("block {} is not named by the prompt's tokens", got.len()));
            }
            got.push((b.key, HostBlock { form: form.get(), bytes: b.bytes, states: b.states }));
            Ok(())
        },
    )?;
    if got.len() != names.len() {
        return Err(format!("{} of the prompt's {} blocks came", got.len(), names.len()));
    }
    Ok(got)
}

fn form_of(name: &str) -> Option<Form> {
    match name {
        "bf16" => Some(Form::Bf16),
        "lossless12" => Some(Form::Lossless12),
        _ => None,
    }
}

fn header(about: &About, form: Form, root: u128) -> Header {
    Header {
        model: about.model.clone(),
        revision: about.revision.clone(),
        level: about.level.clone(),
        engine: about.engine.clone(),
        form: match form {
            Form::Bf16 => "bf16".into(),
            Form::Lossless12 => "lossless12".into(),
        },
        block_tokens: PAGE as u32,
        scope: format!("{root:032x}"),
        saved_at: crate::service::now_secs(),
    }
}

// ---- the reading side ----------------------------------------------------------------------------------------------------------------------------------

/// This server reads prompts for the writing side from now on, on `at`: a thread takes the connections, each served by one of its own. The address it listens on.
pub fn listen(sh: &Arc<Shared>, tx: &Sender<Job>, at: SocketAddr) -> Result<SocketAddr, String> {
    let key = crate::service::handover_key()?;
    let listener = TcpListener::bind(at).map_err(|e| format!("{at}: {e}"))?;
    let at = listener.local_addr().map_err(|e| format!("{at}: {e}"))?;
    let a = Arc::new(Apart::new(Side::Prompts, None, LEAST));
    sh.rt.apart.set(a.clone()).map_err(|_| "this server has a role already".to_string())?;
    let (sh, tx) = (sh.clone(), tx.clone());
    std::thread::Builder::new()
        .name("glyd-handover".into())
        .spawn(move || {
            for tcp in listener.incoming() {
                // (none taken, as where no more files can be opened: a moment, not a spin)
                let Ok(tcp) = tcp else {
                    std::thread::sleep(TICK);
                    continue;
                };
                // (past the most at once, or with no thread for it, it is closed: the writing side reads that prompt itself)
                let Some(place) = a.enter() else { continue };
                let (sh, tx) = (sh.clone(), tx.clone());
                let _ = std::thread::Builder::new().name("glyd-handover".into()).spawn(move || match serve(&sh, &tx, tcp, key, at) {
                    Ok(tokens) => place.0.done(tokens),
                    Err(words) => place.0.failed("handover", &words, ""),
                });
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(at)
}

/// One connection to the reading side: the greeting, the order, and the blocks it asks for. The tokens read for it.
fn serve(sh: &Shared, tx: &Sender<Job>, tcp: TcpStream, key: [u8; 32], at: SocketAddr) -> Result<usize, String> {
    let watch = tcp.try_clone().map_err(|e| e.to_string())?;
    let mut s = Timed::new(tcp, Default::default());
    let p = greet_answers(&mut s, key, at)?;
    let order = Order::read(&mut s, &p, sh.window.saturating_sub(1).min(super::kvfile::MAX_TOKENS))?;
    s.known();
    // (this engine's form of its blocks: none of them asked for yet)
    let form = read(tx, &Arc::default(), 0, 0, 0).map(|r| r.0);
    let mine = form.and_then(|form| {
        let mine = About::new(sh, form);
        mine.same(&order.about)?;
        match order.tokens.iter().find(|&&t| t as usize >= sh.vocab) {
            Some(t) => Err(format!("token {t} is not in the model's vocabulary of {}", sh.vocab)),
            None => Ok(mine),
        }
    });
    answer(&mut s, &mine)?;
    mine?;
    let tokens = order.tokens.len() - order.from * PAGE;
    read_for(tx, &mut kvwire::Wire::new(s), order, &|| gone(&watch))?;
    Ok(tokens)
}

/// At most `most` blocks of `tokens` from `from` on, as the engine holds them now, with its form of them.
fn read(tx: &Sender<Job>, tokens: &Arc<Vec<u32>>, scope: u64, from: usize, most: usize) -> Result<(String, Vec<(u128, HostBlock)>), String> {
    let (out, back) = std::sync::mpsc::channel();
    tx.send(Job::Kv(KvJob::Read { tokens: tokens.clone(), scope, from, most, out })).map_err(|_| "the engine is not running")?;
    back.recv().map_err(|_| "the engine is not running")?.map_err(|e| e.to_string())
}

/// The sequence's stop flag, set as this is dropped: a prompt nobody waits for any more is read no further.
struct Stops(Arc<AtomicBool>);

impl Drop for Stops {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

/// The order's tokens run as a sequence of this engine's, and its blocks sent on `t` as each chunk of them is read. `gone`: the writing side waits no more.
fn read_for(tx: &Sender<Job>, t: &mut dyn KvTransport, order: Order, gone: &dyn Fn() -> bool) -> Result<Receipt, String> {
    let n = order.tokens.len() / PAGE;
    let tokens = Arc::new(order.tokens);
    let root = crate::kv::block_root(order.scope);
    let (out, events) = std::sync::mpsc::channel();
    let stops = Stops(Arc::new(AtomicBool::new(false)));
    let sub = Submit {
        prompt: tokens.to_vec(),
        // (the one token a sequence makes at the least: the writing side draws its own)
        reply: Reply {
            params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            max_new: 1,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: true,
            adapter: 0,
        },
        out,
        abort: stops.0.clone(),
        resumed: Default::default(),
        cached: Default::default(),
        created: Default::default(),
        scope: order.scope,
        pin: 0,
        priority: order.priority,
        // (the writing side charges the request's own key)
        key: crate::sched::FOR_ANOTHER,
        images: Vec::new(),
    };
    tx.send(Job::Seq(sub)).map_err(|_| "the engine is not running")?;
    let (mut sent, mut done, mut ended, mut registered) = (order.from, 0, false, false);
    while sent < n {
        if gone() {
            return Err("the writing side waits for it no more".into());
        }
        // (the last block once the prompt has ended: a recurrent model's states are kept there then)
        let upto = if ended { n } else { (n - 1).min(done / PAGE) };
        if sent < upto {
            let (_, blocks) = read(tx, &tokens, order.scope, sent, BATCH.min(upto - sent))?;
            if blocks.is_empty() && ended {
                return Err("its blocks left this engine's cache before they were sent".into());
            }
            if let Some((_, first)) = blocks.first().filter(|_| !registered) {
                t.register(&header(&order.about, first.form, root), &tokens[order.from * PAGE..])?;
                registered = true;
            }
            let came = !blocks.is_empty();
            for (key, b) in blocks {
                sent += 1;
                // (a recurrent model's states are the ones the answer goes on from: the last block's)
                t.post(&Block { key, bytes: b.bytes, states: b.states.filter(|_| sent == n) })?;
            }
            if came {
                continue;
            }
        }
        match events.recv_timeout(TICK) {
            Ok(Ev::Progress(p)) => done = p.done,
            Ok(Ev::Token(_) | Ev::Lp(_)) | Err(RecvTimeoutError::Timeout) => {}
            Ok(Ev::End(Ok(_))) => ended = true,
            Ok(Ev::End(Err(e))) => return Err(format!("the prompt was not read: {e}")),
            Err(RecvTimeoutError::Disconnected) => return Err("the engine stopped".into()),
        }
    }
    t.complete()
}

#[cfg(test)]
mod tests;
