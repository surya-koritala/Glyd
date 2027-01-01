//! The cache's events (src/kv_events.rs) published as vLLM publishes its own (D2, #203): a ZeroMQ PUB socket, each batch a message of three frames,
//! the topic, the batch's number as eight bytes (big-endian) and the batch in MessagePack, so that a router or an indexer that reads vLLM's KV events
//! (llm-d's KV cache indexer, the Gateway API endpoint picker's prefix scorer) reads Glyd's with the same subscriber.
//!
//! The wire is written here, with no library: ZMTP 3.0 with the NULL mechanism (a greeting of 64 bytes each way, a READY command that names the socket's
//! type, then messages as frames), which is all a PUB socket needs. A subscriber's subscriptions (a message whose first byte is 1 and the rest a topic's
//! prefix; 0 takes one back) are read as they come, and a batch goes to the subscribers whose prefix its topic begins with.
//!
//! The batch is vLLM's `KVEventBatch` as msgspec writes it: an array `[ts, events, data_parallel_rank]` (0, a Glyd server being one rank: vLLM's publisher
//! always sets it, and Dynamo reads no batch without it); each event a map with its `type` first, `BlockStored` (`block_hashes`,
//! `parent_block_hash`, `token_ids`, `block_size`, `lora_id`, `medium`, `lora_name`), `BlockRemoved` (`block_hashes`, `medium`), `AllBlocksCleared`. A
//! block's hash is the low 64 bits of its name (`kv::block_hash`), an unsigned integer; `medium` is `GPU` or `CPU`. Not written: the fields vLLM leaves out
//! when they are unset, and `extra_keys`, where vLLM names what else than its tokens a block's hash is made of (the images in it, its request's `cache_salt`, its adapter): the
//! event of such a block is told from a plain request's by its hash alone.
//!
//! Beside it, on an endpoint of its own, vLLM's replay socket (`serve_replays`): a ROUTER that a subscriber asks, with a batch's number, for every batch from
//! that one on. It is sent the batches the log still has as messages of the same three frames (an empty frame first, as a ROUTER answers a DEALER or a REQ),
//! then one with no topic and no payload, numbered -1. Where the log has let some of them go, the first message is all the cache held by then in one batch,
//! numbered as the last one let go (`kv_events::Log::replay`), so a router that starts long after the server knows every block it holds; vLLM's own buffer
//! has nothing in that place.
//!
//! Bounds: `MAX_SUBSCRIBERS` subscribers, `MAX_FROM_ONE` of one address; a peer that subscribes to nothing the server publishes within ten seconds is
//! dropped; each subscriber has a queue of 1,000 messages
//! and 64 MiB and a writer of its own, so the publisher writes to no connection and a subscriber that reads too slowly is dropped without holding up another.
//!
//! As the events themselves, off unless the operator turns it on: an event carries prompts' tokens, and whoever subscribes reads every caller's prompts.
//! The socket has no authentication (ZeroMQ's NULL mechanism, as vLLM's): bind it to an address only the router reaches.

use crate::kv_events::{Batch, Event, Medium};
use crate::runtime::context::Context;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The tokens of a block (`sched::PAGE`).
pub const BLOCK_SIZE: u64 = 16;

/// The most subscribers at once, and the longest a write to one is waited for before it is let go (a subscriber that does not read is not waited for:
/// a PUB socket drops for it).
pub const MAX_SUBSCRIBERS: usize = 64;
const WRITE_WAIT: Duration = Duration::from_secs(5);
/// The most bytes of one write against a deadline (`Timed`).
const PIECE: usize = 16 << 10;

// ---- MessagePack, what a batch needs of it ------------------------------------------------------------------------------------------------------

fn mp_nil(o: &mut Vec<u8>) {
    o.push(0xc0);
}

fn mp_uint(o: &mut Vec<u8>, v: u64) {
    match v {
        0..=0x7f => o.push(v as u8),
        0x80..=0xff => o.extend([0xcc, v as u8]),
        0x100..=0xffff => {
            o.push(0xcd);
            o.extend((v as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            o.push(0xce);
            o.extend((v as u32).to_be_bytes());
        }
        _ => {
            o.push(0xcf);
            o.extend(v.to_be_bytes());
        }
    }
}

fn mp_str(o: &mut Vec<u8>, s: &str) {
    let n = s.len();
    match n {
        0..=31 => o.push(0xa0 | n as u8),
        32..=255 => o.extend([0xd9, n as u8]),
        _ => {
            o.push(0xda);
            o.extend((n.min(0xffff) as u16).to_be_bytes());
        }
    }
    o.extend(&s.as_bytes()[..n.min(0xffff)]);
}

fn mp_array(o: &mut Vec<u8>, n: usize) {
    match n {
        0..=15 => o.push(0x90 | n as u8),
        16..=0xffff => {
            o.push(0xdc);
            o.extend((n as u16).to_be_bytes());
        }
        _ => {
            o.push(0xdd);
            o.extend((n as u32).to_be_bytes());
        }
    }
}

fn mp_map(o: &mut Vec<u8>, n: u8) {
    o.push(0x80 | (n & 0x0f));
}

/// A block's name as the events carry it: its low 64 bits.
pub fn hash64(name: u128) -> u64 {
    name as u64
}

fn medium(m: Medium) -> &'static str {
    match m {
        Medium::Gpu => "GPU",
        Medium::Cpu => "CPU",
    }
}

/// A batch as vLLM's `KVEventBatch` in MessagePack (the module's words).
pub fn pack(b: &Batch) -> Vec<u8> {
    let mut o = Vec::with_capacity(64);
    mp_array(&mut o, 3);
    o.push(0xcb);
    o.extend(b.ts.to_be_bytes());
    mp_array(&mut o, b.events.len());
    for e in &b.events {
        match e {
            Event::Stored { blocks, parent, tokens, medium: m } => {
                mp_map(&mut o, 8);
                mp_str(&mut o, "type");
                mp_str(&mut o, "BlockStored");
                mp_str(&mut o, "block_hashes");
                mp_array(&mut o, blocks.len());
                blocks.iter().for_each(|k| mp_uint(&mut o, hash64(*k)));
                mp_str(&mut o, "parent_block_hash");
                match parent {
                    Some(p) => mp_uint(&mut o, hash64(*p)),
                    None => mp_nil(&mut o),
                }
                mp_str(&mut o, "token_ids");
                mp_array(&mut o, tokens.len());
                tokens.iter().for_each(|t| mp_uint(&mut o, *t as u64));
                mp_str(&mut o, "block_size");
                mp_uint(&mut o, BLOCK_SIZE);
                mp_str(&mut o, "lora_id");
                mp_nil(&mut o);
                mp_str(&mut o, "medium");
                mp_str(&mut o, medium(*m));
                mp_str(&mut o, "lora_name");
                mp_nil(&mut o);
            }
            Event::Removed { blocks, medium: m } => {
                mp_map(&mut o, 3);
                mp_str(&mut o, "type");
                mp_str(&mut o, "BlockRemoved");
                mp_str(&mut o, "block_hashes");
                mp_array(&mut o, blocks.len());
                blocks.iter().for_each(|k| mp_uint(&mut o, hash64(*k)));
                mp_str(&mut o, "medium");
                mp_str(&mut o, medium(*m));
            }
            Event::Cleared => {
                mp_map(&mut o, 1);
                mp_str(&mut o, "type");
                mp_str(&mut o, "AllBlocksCleared");
            }
        }
    }
    mp_uint(&mut o, 0);
    o
}

// ---- ZMTP 3.0, what a PUB socket needs of it ---------------------------------------------------------------------------------------------------

/// The greeting: the signature, version 3.0, the NULL mechanism, not a server of a security handshake.
pub fn greeting() -> [u8; 64] {
    let mut g = [0u8; 64];
    g[0] = 0xff;
    g[9] = 0x7f;
    g[10] = 3;
    g[11] = 0;
    g[12..16].copy_from_slice(b"NULL");
    g
}

/// A frame: its flags (1: more frames of the message follow; 4: a command), its size in one byte or eight, its body.
pub fn frame(body: &[u8], more: bool, command: bool) -> Vec<u8> {
    let long = body.len() > 255;
    let flags = (more as u8) | ((long as u8) << 1) | ((command as u8) << 2);
    let mut o = Vec::with_capacity(body.len() + 9);
    o.push(flags);
    match long {
        true => o.extend((body.len() as u64).to_be_bytes()),
        false => o.push(body.len() as u8),
    }
    o.extend(body);
    o
}

/// The READY command of a socket of type `kind`.
pub fn ready(kind: &str) -> Vec<u8> {
    let mut b = vec![5u8];
    b.extend(b"READY");
    b.push(11);
    b.extend(b"Socket-Type");
    b.extend((kind.len() as u32).to_be_bytes());
    b.extend(kind.as_bytes());
    frame(&b, false, true)
}

/// A batch as a message of three frames: the topic, its number, its MessagePack.
pub fn message(topic: &str, seq: u64, payload: &[u8]) -> Vec<u8> {
    let mut o = frame(topic.as_bytes(), true, false);
    o.extend(frame(&seq.to_be_bytes(), true, false));
    o.extend(frame(payload, false, false));
    o
}

/// One frame read from a peer: (flags, body). A body past `most` bytes is refused (a subscriber sends prefixes and its READY, nothing long).
fn read_frame(s: &mut impl Read, most: usize) -> std::io::Result<(u8, Vec<u8>)> {
    let mut head = [0u8; 2];
    s.read_exact(&mut head[..1])?;
    let flags = head[0];
    let size = if flags & 2 != 0 {
        let mut n = [0u8; 8];
        s.read_exact(&mut n)?;
        u64::from_be_bytes(n)
    } else {
        s.read_exact(&mut head[1..])?;
        head[1] as u64
    };
    if size as usize > most {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "a frame longer than a subscriber sends"));
    }
    let mut body = vec![0u8; size as usize];
    s.read_exact(&mut body)?;
    Ok((flags, body))
}

/// A subscriber: the queue its writer thread sends from, the prefixes it asked for, and whether it has gone.
struct Sub {
    /// The messages waiting to be written to it, `QUEUE` at most (a PUB socket's high-water mark): the publisher never writes to a connection itself,
    /// so one slow subscriber holds up no other and not the publisher.
    queue: std::sync::mpsc::SyncSender<Arc<Vec<u8>>>,
    /// The bytes of the messages on its queue, `QUEUE_BYTES` at most.
    queued: Arc<AtomicUsize>,
    /// The address it came from: `MAX_FROM_ONE` of the places are one address's at most.
    from: Option<std::net::IpAddr>,
    out: TcpStream,
    prefixes: Arc<Mutex<Vec<Vec<u8>>>>,
    /// Its connection has ended (its reader's or its writer's word), or it was dropped: it holds no place among the subscribers from then on.
    gone: Arc<AtomicBool>,
}

/// The messages that wait for one subscriber at most: one that reads slower than that is dropped.
const QUEUE: usize = 1000;

/// The subscribers of one address at most: one host does not take every place (a router's replicas on one host are a few).
pub const MAX_FROM_ONE: usize = 8;

/// The bytes that wait for one subscriber at most (a batch of a long prompt's blocks is large): past it the subscriber is dropped. The messages are
/// shared between the subscribers' queues, so what all the queues hold is at most this much once, not once a subscriber.
const QUEUE_BYTES: usize = 64 << 20;

/// How long a peer that has connected may take to subscribe to anything before it is dropped: its place is a subscriber's.
const SUBSCRIBE_WAIT: Duration = Duration::from_secs(10);

/// The handshakes under way at once at most, and the longest one may take in all: a peer that connects and says nothing holds a thread of its own for
/// that long and no one else's turn.
const MAX_HANDSHAKES: usize = 16;
const HANDSHAKE_WAIT: Duration = Duration::from_secs(5);

/// The handshake of a socket of type `kind` with a peer that has just connected: the greetings, the READYs. The peer's greeting must be ZMTP's (its
/// signature, version 3 or later).
fn handshake(s: &mut TcpStream, kind: &str) -> std::io::Result<()> {
    s.write_all(&greeting())?;
    // (the whole of it within `HANDSHAKE_WAIT`: every read is given what is left of that time, so a peer that sends a byte now and then is not
    // waited for byte by byte)
    let mut timed = Timed { s, until: std::time::Instant::now() + HANDSHAKE_WAIT };
    let mut theirs = [0u8; 64];
    timed.read_exact(&mut theirs)?;
    if theirs[0] != 0xff || theirs[9] != 0x7f || theirs[10] < 3 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a ZMTP 3 peer"));
    }
    timed.s.write_all(&ready(kind))?;
    let (flags, _) = read_frame(&mut timed, 512)?;
    match flags & 4 != 0 {
        true => Ok(()),
        false => Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "no READY from the peer")),
    }
}

/// A peer's bytes read and written against a deadline: each read or write waits for what is left until `until` and no longer (a write for `WRITE_WAIT` at
/// most), and fails once it has passed. One write takes `PIECE` bytes at most: a system's own limit is not one for a large write (macOS begins it again
/// each time some of the bytes go, so a slow reader held a write of 1 GiB for 107 s; Windows takes the whole of it at once, whatever is read).
struct Timed<'a> {
    s: &'a mut TcpStream,
    until: std::time::Instant,
}

impl Read for Timed<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "the handshake took too long"));
        }
        self.s.set_read_timeout(Some(left))?;
        self.s.read(buf)
    }
}

impl Write for Timed<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let left = self.until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "the peer reads too slowly"));
        }
        self.s.set_write_timeout(Some(left.min(WRITE_WAIT)))?;
        self.s.write(&buf[..buf.len().min(PIECE)])
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.s.flush()
    }
}

/// A subscriber's frames read until it leaves: a subscription (first byte 1) adds a prefix, a cancel (0) takes it back; ZMTP 3.1's SUBSCRIBE and
/// CANCEL commands do the same. Anything else is passed over.
fn read_subscriptions(mut s: TcpStream, prefixes: Arc<Mutex<Vec<Vec<u8>>>>, gone: Arc<AtomicBool>, topic: &[u8]) {
    // (a peer that subscribes to nothing this server publishes within `SUBSCRIBE_WAIT` is dropped: a prefix the topic does not begin with holds no
    // place; one that has subscribed to the topic says nothing for as long as it likes)
    s.set_read_timeout(Some(SUBSCRIBE_WAIT)).ok();
    let mut subscribed = false;
    while let Ok((flags, body)) = read_frame(&mut s, 4096) {
        if gone.load(Ordering::Acquire) {
            break;
        }
        let (add, prefix) = match (flags & 4 != 0, body.first()) {
            (false, Some(1)) => (true, body[1..].to_vec()),
            (false, Some(0)) => (false, body[1..].to_vec()),
            (true, Some(9)) if body[1..].starts_with(b"SUBSCRIBE") => (true, body[10..].to_vec()),
            (true, Some(6)) if body[1..].starts_with(b"CANCEL") => (false, body[7..].to_vec()),
            _ => continue,
        };
        let mut p = prefixes.lock().unwrap_or_else(|e| e.into_inner());
        match (add, p.iter().position(|x| *x == prefix)) {
            (true, None) if p.len() < 64 => {
                let matches = topic.starts_with(&prefix);
                p.push(prefix);
                if matches && !std::mem::replace(&mut subscribed, true) {
                    s.set_read_timeout(None).ok();
                }
            }
            (false, Some(i)) => {
                p.remove(i);
            }
            _ => {}
        }
    }
    // (gone: nothing is sent to it again, and its place is another's)
    gone.store(true, Ordering::Release);
    prefixes.lock().unwrap_or_else(|e| e.into_inner()).clear();
    let _ = s.shutdown(std::net::Shutdown::Both);
}

/// What `publish` says where the cache's events are off.
pub const NOT_ON: &str = "the cache's events are off: they carry prompts' tokens, so the operator turns them on (GLYD_ENGINE_KV_EVENTS=1)";

/// The address `endpoint` names (`tcp://*:5557`, `tcp://127.0.0.1:5557`, `tcp://[::1]:5557`): `*` is every address.
pub fn bind_address(endpoint: &str) -> Result<String, String> {
    let rest = endpoint.strip_prefix("tcp://").ok_or_else(|| format!("{endpoint}: a ZeroMQ TCP endpoint, tcp://HOST:PORT (tcp://*:5557 is vLLM's)"))?;
    let (host, port) = rest.rsplit_once(':').ok_or_else(|| format!("{endpoint}: no port (tcp://HOST:PORT)"))?;
    let port: u16 = port.parse().map_err(|_| format!("{endpoint}: {port} is not a port"))?;
    Ok(format!("{}:{port}", if host == "*" { "0.0.0.0" } else { host }))
}

/// The peers of a socket of type `kind` taken from `listener` by a thread from now on, each one's handshake and then `then` on a thread of its own, a
/// bounded number of handshakes at once: a peer that says nothing keeps no one else out.
fn accept(listener: TcpListener, kind: &'static str, then: impl Fn(TcpStream) + Send + Sync + 'static) -> Result<(), String> {
    let then = Arc::new(then);
    let take = move || {
        let shaking = Arc::new(AtomicUsize::new(0));
        for mut s in listener.incoming().flatten() {
            if shaking.fetch_add(1, Ordering::AcqRel) >= MAX_HANDSHAKES {
                shaking.fetch_sub(1, Ordering::AcqRel);
                continue;
            }
            let (shaking_here, then) = (shaking.clone(), then.clone());
            let spawned = std::thread::Builder::new().name("glyd-kv-zmq-peer".into()).spawn(move || {
                s.set_nodelay(true).ok();
                s.set_write_timeout(Some(WRITE_WAIT)).ok();
                let shaken = handshake(&mut s, kind);
                shaking_here.fetch_sub(1, Ordering::AcqRel);
                if shaken.is_ok() {
                    then(s);
                }
            });
            if spawned.is_err() {
                shaking.fetch_sub(1, Ordering::AcqRel);
            }
        }
    };
    std::thread::Builder::new().name("glyd-kv-zmq-accept".into()).spawn(take).map(drop).map_err(|e| e.to_string())
}

/// `endpoint` bound, and the address it is at.
fn bind(endpoint: &str) -> Result<(TcpListener, std::net::SocketAddr), String> {
    let listener = TcpListener::bind(bind_address(endpoint)?).map_err(|e| format!("{endpoint}: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    Ok((listener, addr))
}

/// The number of the message that ends a replay (vLLM's: -1 in eight bytes).
const REPLAY_END: [u8; 8] = [0xff; 8];

/// The peers a replay socket serves at once, `MAX_FROM_ONE` of one address; how long one that has connected may take to ask (and to ask again: a peer that
/// does not is let go), and the longest one replay may take to be read.
const MAX_REPLAYS: usize = 16;
const ASK_WAIT: Duration = Duration::from_secs(30);
const REPLAY_WAIT: Duration = Duration::from_secs(60);

/// One message read from a peer: its frames, `most` of them at most, each of at most 512 bytes (commands passed over).
fn read_message(s: &mut impl Read, most: usize) -> std::io::Result<Vec<Vec<u8>>> {
    let mut frames = Vec::new();
    loop {
        let (flags, body) = read_frame(s, 512)?;
        if flags & 4 != 0 {
            continue;
        }
        frames.push(body);
        if flags & 1 == 0 {
            return Ok(frames);
        }
        if frames.len() >= most {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "a message of more frames than a replay's request has"));
        }
    }
}

/// The cache's batches sent again to whoever asks on `endpoint` (the module's words; vLLM's replay socket): the address bound.
pub fn serve_replays(rt: Arc<Context>, endpoint: &str, topic: String) -> Result<std::net::SocketAddr, String> {
    if rt.kv_events.is_none() {
        return Err(NOT_ON.to_string());
    }
    let (listener, addr) = bind(endpoint)?;
    let peers: Arc<Mutex<Vec<Option<std::net::IpAddr>>>> = Arc::default();
    accept(listener, "ROUTER", move |mut s| {
        let Some(log) = rt.kv_events.as_ref() else { return };
        let from = s.peer_addr().ok().map(|a| a.ip());
        {
            let mut all = peers.lock().unwrap_or_else(|e| e.into_inner());
            if all.len() >= MAX_REPLAYS || all.iter().filter(|p| **p == from).count() >= MAX_FROM_ONE {
                return;
            }
            all.push(from);
        }
        // (each request answered in turn until the peer leaves, asks something else or stops reading)
        loop {
            let asked = read_message(&mut Timed { s: &mut s, until: std::time::Instant::now() + ASK_WAIT }, 4);
            // (an empty frame and the first batch's number: what a DEALER writes, and what a REQ socket makes of the number alone)
            let first = match asked.as_deref() {
                Ok([empty, n]) if empty.is_empty() && n.len() == 8 => u64::from_be_bytes(n[..].try_into().unwrap_or_default()),
                _ => break,
            };
            let (batches, _) = log.replay(first.saturating_sub(1));
            // (the whole answer within `REPLAY_WAIT`, whatever pace the peer reads at)
            let mut out = Timed { s: &mut s, until: std::time::Instant::now() + REPLAY_WAIT };
            let empty = frame(&[], true, false);
            let sent = batches.iter().all(|b| out.write_all(&[&empty[..], &message(&topic, b.seq, &pack(b))].concat()).is_ok());
            let end = [&empty[..], &empty, &frame(&REPLAY_END, true, false), &frame(&[], false, false)].concat();
            if !sent || out.write_all(&end).is_err() {
                break;
            }
        }
        let _ = s.shutdown(std::net::Shutdown::Both);
        let mut all = peers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = all.iter().position(|p| *p == from) {
            all.swap_remove(i);
        }
    })?;
    Ok(addr)
}

/// The cache's events published on `endpoint` under `topic` from now on: the address bound (its port where the endpoint's was 0). A thread takes the
/// subscribers, another sends each batch of `log` as it comes to those whose prefix the topic begins with; a subscriber that connects later gets the
/// batches from then on, as a PUB socket's does.
pub fn publish(rt: Arc<Context>, endpoint: &str, topic: String) -> Result<std::net::SocketAddr, String> {
    if rt.kv_events.is_none() {
        return Err(NOT_ON.to_string());
    }
    let (listener, addr) = bind(endpoint)?;
    let subs: Arc<Mutex<Vec<Sub>>> = Arc::default();
    let taken = subs.clone();
    let heard = topic.clone();
    accept(listener, "PUB", move |s| {
        let (Ok(out), Ok(mut wire), prefixes, gone) =
            (crate::os::another(&s), crate::os::another(&s), Arc::<Mutex<Vec<Vec<u8>>>>::default(), Arc::new(AtomicBool::new(false)))
        else {
            return;
        };
        let (queue, waiting) = std::sync::mpsc::sync_channel::<Arc<Vec<u8>>>(QUEUE);
        let queued = Arc::new(AtomicUsize::new(0));
        {
            let mut all = taken.lock().unwrap_or_else(|e| e.into_inner());
            // (the places are the live subscribers': one whose connection ended holds none)
            all.retain(|sub| !sub.gone.load(Ordering::Acquire));
            let from = s.peer_addr().ok().map(|a| a.ip());
            if all.len() >= MAX_SUBSCRIBERS || all.iter().filter(|sub| sub.from == from).count() >= MAX_FROM_ONE {
                return;
            }
            all.push(Sub { queue, queued: queued.clone(), from, out, prefixes: prefixes.clone(), gone: gone.clone() });
        }
        // (its writer: the messages of its queue, each write within `WRITE_WAIT`; a write that fails or stalls ends the subscriber)
        let written = gone.clone();
        let _ = std::thread::Builder::new().name("glyd-kv-zmq-write".into()).spawn(move || {
            for m in waiting {
                let ok = !written.load(Ordering::Acquire) && wire.write_all(&m).is_ok();
                queued.fetch_sub(m.len().min(queued.load(Ordering::Acquire)), Ordering::AcqRel);
                if !ok {
                    break;
                }
            }
            written.store(true, Ordering::Release);
            let _ = wire.shutdown(std::net::Shutdown::Both);
        });
        read_subscriptions(s, prefixes, gone, heard.as_bytes());
    })?;
    std::thread::Builder::new()
        .name("glyd-kv-zmq-publish".into())
        .spawn(move || {
            let Some(log) = rt.kv_events.as_ref() else { return };
            // (from the newest batch on: what came before a subscriber is not its to have)
            let mut after = log.since(0, Duration::ZERO).2;
            loop {
                let (batches, _, newest) = log.since(after, Duration::from_secs(1));
                for b in &batches {
                    let m = Arc::new(message(&topic, b.seq, &pack(b)));
                    // (nothing is written to a connection here: each subscriber's message goes on its queue, and one whose queue is full, or that
                    // has gone, is dropped and its connection closed, which ends its reader and its writer)
                    let mut all = subs.lock().unwrap_or_else(|e| e.into_inner());
                    all.retain(|sub| {
                        let wants = sub.prefixes.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|p| topic.as_bytes().starts_with(p));
                        // (within its queue's messages and bytes: counted before it is queued, taken off by its writer)
                        let fits = || {
                            let room = sub.queued.fetch_add(m.len(), Ordering::AcqRel) + m.len() <= QUEUE_BYTES;
                            room && sub.queue.try_send(m.clone()).is_ok()
                        };
                        let keep = !sub.gone.load(Ordering::Acquire) && (!wants || fits());
                        if !keep {
                            sub.gone.store(true, Ordering::Release);
                            let _ = sub.out.shutdown(std::net::Shutdown::Both);
                        }
                        keep
                    });
                }
                after = newest.max(after);
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch in MessagePack is vLLM's `KVEventBatch` as msgspec writes it: `[ts, events, data_parallel_rank]`, each event a map whose first key is its `type`, the
    /// fields in vLLM's order, a block's hash the low 64 bits of its name, the unset fields nil where vLLM writes them and left out where it does.
    #[test]
    fn a_batch_is_vllms_event_batch_in_messagepack() {
        let b = Batch {
            seq: 7,
            ts: 1.5,
            events: vec![
                Event::Stored { blocks: vec![(9u128 << 64) | 300, 5], parent: None, tokens: vec![1, 70000], medium: Medium::Gpu },
                Event::Removed { blocks: vec![u64::MAX as u128], medium: Medium::Cpu },
                Event::Cleared,
            ],
        };
        let got = pack(&b);
        let mut want: Vec<u8> = vec![0x93, 0xcb];
        want.extend(1.5f64.to_be_bytes());
        want.push(0x93);
        let s = |o: &mut Vec<u8>, t: &str| {
            o.push(0xa0 | t.len() as u8);
            o.extend(t.as_bytes());
        };
        // BlockStored
        want.push(0x88);
        s(&mut want, "type");
        s(&mut want, "BlockStored");
        s(&mut want, "block_hashes");
        want.extend([0x92, 0xcd, 0x01, 0x2c, 0x05]);
        s(&mut want, "parent_block_hash");
        want.push(0xc0);
        s(&mut want, "token_ids");
        want.extend([0x92, 0x01, 0xce, 0x00, 0x01, 0x11, 0x70]);
        s(&mut want, "block_size");
        want.push(16);
        s(&mut want, "lora_id");
        want.push(0xc0);
        s(&mut want, "medium");
        s(&mut want, "GPU");
        s(&mut want, "lora_name");
        want.push(0xc0);
        // BlockRemoved
        want.push(0x83);
        s(&mut want, "type");
        s(&mut want, "BlockRemoved");
        s(&mut want, "block_hashes");
        want.extend([0x91, 0xcf]);
        want.extend(u64::MAX.to_be_bytes());
        s(&mut want, "medium");
        s(&mut want, "CPU");
        // AllBlocksCleared
        want.push(0x81);
        s(&mut want, "type");
        s(&mut want, "AllBlocksCleared");
        // the rank
        want.push(0);
        assert_eq!(got, want);
    }

    /// The wire's pieces: the greeting (ZMTP 3.0, NULL), a short and a long frame, the READY of a PUB socket, a batch's three frames; and the
    /// endpoints read and refused.
    #[test]
    fn the_wire_is_zmtp_3() {
        let g = greeting();
        assert_eq!((g[0], g[9], g[10], g[11], &g[12..16], g[32]), (0xff, 0x7f, 3, 0, &b"NULL"[..], 0));
        assert_eq!(frame(b"ab", true, false), [1, 2, b'a', b'b']);
        let long = frame(&[7u8; 300], false, false);
        assert_eq!((&long[..9], long.len()), (&[2u8, 0, 0, 0, 0, 0, 0, 1, 44][..], 309));
        let r = ready("PUB");
        assert_eq!((r[0], r[1] as usize, &r[2..8]), (4, r.len() - 2, &b"\x05READY"[..]));
        assert!(r.ends_with(b"\x0bSocket-Type\x00\x00\x00\x03PUB"));
        let m = message("kv@pod@model", 258, b"xyz");
        assert_eq!(&m[..2], [1, 12]);
        assert_eq!(&m[14..24], [1, 8, 0, 0, 0, 0, 0, 0, 1, 2]);
        assert_eq!(&m[24..], [0, 3, b'x', b'y', b'z']);
        assert_eq!(bind_address("tcp://*:5557").unwrap(), "0.0.0.0:5557");
        assert_eq!(bind_address("tcp://127.0.0.1:0").unwrap(), "127.0.0.1:0");
        assert_eq!(bind_address("tcp://[::1]:5557").unwrap(), "[::1]:5557");
        assert!(
            bind_address("ipc:///tmp/x").unwrap_err().contains("tcp://HOST:PORT")
                && bind_address("tcp://host").is_err()
                && bind_address("tcp://h:port").is_err()
        );
    }

    /// A subscriber that speaks ZMTP (written here by hand, as libzmq's SUB socket does it) connects, subscribes to a prefix and reads the batches
    /// pushed after it: the topic, the batch's number, its MessagePack. A subscriber of another prefix gets nothing, and one that sends no ZMTP
    /// greeting is dropped.
    #[test]
    fn a_subscriber_reads_the_batches_of_its_topic() {
        let rt = Context::with_kv_events();
        let log = rt.kv_events.as_ref().unwrap();
        assert_eq!(publish(Context::new(), "tcp://127.0.0.1:0", "kv@x".into()).unwrap_err(), NOT_ON);
        let addr = publish(rt.clone(), "tcp://127.0.0.1:0", "kv@pod-1@model".into()).unwrap();
        let subscribe = |prefix: &[u8]| -> std::io::Result<TcpStream> {
            let mut s = TcpStream::connect(addr)?;
            s.set_read_timeout(Some(Duration::from_secs(5)))?;
            s.write_all(&greeting())?;
            let mut theirs = [0u8; 64];
            s.read_exact(&mut theirs)?;
            assert_eq!(theirs, greeting());
            s.write_all(&ready("SUB"))?;
            let (flags, body) = read_frame(&mut s, 512)?;
            assert!(flags & 4 != 0 && body.ends_with(b"PUB"));
            let mut sub = vec![1u8];
            sub.extend(prefix);
            s.write_all(&frame(&sub, false, false))?;
            Ok(s)
        };
        // (a peer past the most at once is dropped, and those that just left are still counted on a busy machine: it comes again, as libzmq's does)
        let connect = |prefix: &[u8]| {
            let until = std::time::Instant::now() + Duration::from_secs(20);
            loop {
                match subscribe(prefix) {
                    Ok(s) => return s,
                    Err(e) => assert!(std::time::Instant::now() < until, "no subscription in 20 s: {e}"),
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        let mut mine = connect(b"kv@");
        let mut other = connect(b"other");
        // (not ZMTP: dropped, and the publisher goes on)
        TcpStream::connect(addr).unwrap().write_all(&[0u8; 64]).unwrap();
        // (the subscriptions are read by threads of their own: pushed until the first batch comes through)
        let stored = Event::Stored { blocks: vec![3], parent: Some(2), tokens: (0..16).collect(), medium: Medium::Gpu };
        mine.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let mut first = None;
        for _ in 0..50 {
            log.push(vec![stored.clone()]);
            if let Ok(f) = read_frame(&mut mine, 1 << 20) {
                first = Some(f);
                break;
            }
        }
        let (flags, topic) = first.expect("a batch for the subscriber of kv@");
        assert_eq!((flags & 1, topic.as_slice()), (1, &b"kv@pod-1@model"[..]));
        mine.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let (f2, seq) = read_frame(&mut mine, 16).unwrap();
        let (f3, payload) = read_frame(&mut mine, 1 << 20).unwrap();
        let seq = u64::from_be_bytes(seq.try_into().unwrap());
        assert!(f2 & 1 == 1 && f3 & 1 == 0 && seq >= 2, "{seq}");
        let sent = log.since(seq - 1, Duration::ZERO).0;
        assert_eq!(payload, pack(&sent[0]));
        assert_eq!(sent[0].events, [stored]);
        // (subscribers that come and go hold no place: more of them than `MAX_SUBSCRIBERS` in turn; then, beside peers that connected and say
        // nothing, a new one still subscribes and reads)
        for _ in 0..MAX_SUBSCRIBERS + 8 {
            drop(connect(b"kv@"));
        }
        let silent: Vec<TcpStream> = (0..MAX_HANDSHAKES - 2).map(|_| TcpStream::connect(addr).unwrap()).collect();
        // (the ones that left are seen to have gone as their readers end)
        std::thread::sleep(Duration::from_millis(500));
        let mut late = connect(b"kv@");
        late.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let reads = (0..50).any(|_| {
            log.push(vec![Event::Cleared]);
            read_frame(&mut late, 1 << 20).is_ok()
        });
        assert!(reads, "a subscriber after many that left, and beside silent peers, reads");
        // (one address holds `MAX_FROM_ONE` places at most: of more subscribers than that at once, no more than that many are sent a batch)
        let mut many: Vec<TcpStream> = (0..MAX_FROM_ONE + 4).map(|_| connect(b"kv@")).collect();
        std::thread::sleep(Duration::from_millis(500));
        for _ in 0..3 {
            log.push(vec![Event::Cleared]);
        }
        std::thread::sleep(Duration::from_millis(500));
        let served = many
            .iter_mut()
            .filter_map(|c| {
                c.set_read_timeout(Some(Duration::from_millis(100))).ok()?;
                read_frame(c, 1 << 20).ok()
            })
            .count();
        assert!(served >= 1 && served <= MAX_FROM_ONE, "{served} of {} subscribers of one address were served", many.len());
        drop(silent);
        other.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
        assert!(read_frame(&mut other, 1 << 20).is_err(), "nothing for a subscriber of another prefix");
    }

    /// A router that asks the replay socket (written here by hand, as a DEALER does it) for the batches from a number on is sent each, behind an empty frame, in
    /// the published message's three frames, then the end's (no topic, -1, nothing); again on the same connection; and where the log has let the first go, all
    /// that the cache held by then comes first. A request that is not one ends the connection, and one address holds `MAX_FROM_ONE` of them at most.
    #[test]
    fn a_router_asks_for_the_batches_again() {
        let rt = Context::with_kv_events();
        let log = rt.kv_events.as_ref().unwrap();
        assert_eq!(serve_replays(Context::new(), "tcp://127.0.0.1:0", "kv@x".into()).unwrap_err(), NOT_ON);
        let addr = serve_replays(rt.clone(), "tcp://127.0.0.1:0", "kv@pod-1@model".into()).unwrap();
        let connect = || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.write_all(&greeting()).unwrap();
            s.read_exact(&mut [0u8; 64])?;
            s.write_all(&ready("DEALER")).unwrap();
            let (flags, body) = read_frame(&mut s, 512)?;
            assert!(flags & 4 != 0 && body.ends_with(b"ROUTER"));
            Ok::<_, std::io::Error>(s)
        };
        // (what a replay from `first` sends: each batch's number and MessagePack)
        let ask = |s: &mut TcpStream, first: u64| -> std::io::Result<Vec<(u64, Vec<u8>)>> {
            s.write_all(&[frame(&[], true, false), frame(&first.to_be_bytes(), false, false)].concat())?;
            let mut got = Vec::new();
            loop {
                let mut m = Vec::new();
                loop {
                    let (flags, body) = read_frame(s, 1 << 24)?;
                    m.push(body);
                    if flags & 1 == 0 {
                        break;
                    }
                }
                assert!(m.len() == 4 && m[0].is_empty(), "{} frames", m.len());
                if m[3].is_empty() {
                    assert_eq!((m[1].len(), &m[2][..]), (0, &REPLAY_END[..]));
                    return Ok(got);
                }
                assert_eq!(m[1], b"kv@pod-1@model");
                got.push((u64::from_be_bytes(m[2][..].try_into().unwrap()), m[3].clone()));
            }
        };
        let stored = |k: u128| Event::Stored { blocks: vec![k], parent: (k > 1).then(|| k - 1), tokens: vec![k as u32; 16], medium: Medium::Gpu };
        (1..=3).for_each(|k| log.push(vec![stored(k)]));
        let packed = |after: u64| log.replay(after).0.iter().map(|b| (b.seq, pack(b))).collect::<Vec<_>>();
        let mut s = connect().unwrap();
        assert_eq!(ask(&mut s, 0).unwrap(), packed(0));
        let from_3 = ask(&mut s, 3).unwrap();
        assert_eq!((from_3.iter().map(|b| b.0).collect::<Vec<_>>(), &from_3), (vec![3, 4], &packed(2)));
        assert_eq!(ask(&mut s, 9).unwrap(), [], "nothing yet from there on: the end alone");
        (4..=2000).for_each(|k| log.push(vec![stored(k)]));
        let got = ask(&mut s, 0).unwrap();
        assert!(got == packed(0) && got.windows(2).all(|w| w[1].0 == w[0].0 + 1) && got.last().unwrap().0 == 2001);
        let dump = Batch { seq: got[0].0, ts: log.replay(0).0[0].ts, events: log.replay(0).0[0].events.clone() };
        assert!(got[0].1 == pack(&dump) && matches!(&dump.events[..], [Event::Cleared, Event::Stored { blocks, .. }] if blocks.len() as u64 == got[0].0 - 1));
        // (not a request: the connection ends)
        s.write_all(&frame(b"what", false, false)).unwrap();
        assert!(read_frame(&mut s, 512).is_err());
        let held: Vec<TcpStream> = (0..MAX_FROM_ONE + 4)
            .filter_map(|_| {
                let mut c = connect().ok()?;
                ask(&mut c, 2001).ok().map(|_| c)
            })
            .collect();
        assert_eq!(held.len(), MAX_FROM_ONE);
        drop(held);
        // (their places are free again once their threads see them gone)
        assert!((0..50).any(|_| {
            std::thread::sleep(Duration::from_millis(50));
            connect().is_ok_and(|mut c| ask(&mut c, 2001).is_ok())
        }));
    }

    /// A peer that reads a little at a time, each write of the server's going through, still has only the time the whole answer is given.
    #[test]
    fn a_peer_that_reads_slowly_has_the_time_of_one_answer() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut s, _) = listener.accept().unwrap();
        let reads = std::thread::spawn(move || {
            let mut some = vec![0u8; 256 << 10];
            while peer.read(&mut some).is_ok_and(|n| n > 0) {
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        let began = std::time::Instant::now();
        let all = vec![0u8; 1 << 30];
        let sent = Timed { s: &mut s, until: began + Duration::from_millis(300) }.write_all(&all);
        assert!(sent.is_err() && began.elapsed() < WRITE_WAIT, "{:?} after {:?}", sent, began.elapsed());
        drop(s);
        reads.join().unwrap();
    }

    /// For a check against libzmq itself (not in the gate): publishes on GLYD_ZMQ_PORT for ten seconds, a batch every 100 ms, each a
    /// `Cleared` at its end.
    #[test]
    #[ignore]
    fn publish_for_a_real_subscriber() {
        let port = std::env::var("GLYD_ZMQ_PORT").expect("GLYD_ZMQ_PORT");
        let rt = Context::with_kv_events();
        publish(rt.clone(), &format!("tcp://127.0.0.1:{port}"), "kv@pod-1@model".into()).unwrap();
        // (and the replay socket on GLYD_ZMQ_REPLAY_PORT, after more batches than the log keeps)
        let log = rt.kv_events.as_ref().unwrap();
        if let Ok(replay) = std::env::var("GLYD_ZMQ_REPLAY_PORT") {
            for i in 0..1500u32 {
                log.push(vec![Event::Stored { blocks: vec![1 << 40 | i as u128], parent: None, tokens: (i..i + 16).collect(), medium: Medium::Gpu }]);
            }
            serve_replays(rt.clone(), &format!("tcp://127.0.0.1:{replay}"), "kv@pod-1@model".into()).unwrap();
        }
        for i in 0..100u32 {
            log.push(vec![
                Event::Stored {
                    blocks: vec![1000 + i as u128, 2000 + i as u128],
                    parent: (i > 0).then_some(999 + i as u128),
                    tokens: (i..i + 32).collect(),
                    medium: Medium::Gpu,
                },
                Event::Removed { blocks: vec![u64::MAX as u128], medium: Medium::Cpu },
                Event::Cleared,
            ]);
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}
