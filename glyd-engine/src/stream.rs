//! A model loaded from where its files are (#450, `--load-mode stream`): a repo of the Hugging Face Hub, a bucket of S3 or of a service that speaks it, or a
//! directory of a web server. Nothing of its weights is written to this computer's disk: each tensor is read by ranges of its file, several at a time, into the
//! memory it is packed or uploaded from.
//!
//! The model becomes a directory of the engine's cache that the loaders read as they read any (`resolve_args`, as a GGUF file becomes one: src/gguf.rs): its
//! small files whole (config, tokenizer, templates, license), and of each weight file its safetensors header alone, whose tensors this process reads through
//! `Streamed::read` (`glyd_gpu::safetensors::set_away`). No other process can take that directory for a model: a file of a header alone is refused.
//!
//! A file is read in pieces cut at its tensors (`cut`): a large tensor in pieces of `PIECE` bytes, small ones that follow each other together. A piece asked
//! for whole goes straight into the caller's memory; one asked for in part is kept a while (`KEPT` of them), as its other tensors are asked for next.
//!
//! A downloaded file is held to the SHA-256 the Hub lists, which takes the whole file in its order. A range is held to the pack's own list of its pieces'
//! hashes, where the model has one (src/chunks.rs); else to its length and its connection's certificate alone.
//!
//! With `--weights-broker URL` the servers that hold the same pack are asked first (#450, src/broker.rs): each piece from one of them in turn, out of its GPU's
//! memory (src/server/share.rs), and from the model's own place where none has it. Only for a model with a list of its pieces, which comes from that place: a
//! server whose piece does not match, or does not come, is not asked again.
//!
//! What a stream does not do: what runs from the files after the load needs the files. A table read by rows, experts kept on the disk and a quantized
//! checkpoint's decoded directory are refused (`refusal`).

use crate::bucket::Bucket;
use crate::chunks::{self, cut, tensors, Hash, HEADER};
use crate::hub::{self, Entry, Hub, HubError, Remote};
use crate::server::share;
use crate::ui::{fmt_time, gb, Done, Refusal, Ui};
use crate::weights::Layout;
use glyd_gpu::safetensors::{self, INDEX_NAMES, ONE_FILE};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The pieces read in part that are kept for the reads that follow: 256 MiB of them at most.
const KEPT: usize = 32;
/// Requests in flight at once, all the loaders' threads together (`GLYD_DOWNLOAD_THREADS` sets another number, as for a download).
const REQUESTS: usize = 32;
/// The first bytes asked of a weight file, which hold most headers whole.
const FIRST: u64 = 1 << 20;
/// A small file's most bytes (a tokenizer's is up to some 30 MB).
const SMALL: u64 = 256 << 20;

/// The small files a directory of a web server is asked for by name, as no listing of it can be had: what `hub::wanted` takes of a repo.
const NAMES: [&str; 23] = [
    "config.json",
    "generation_config.json",
    "glyd.json",
    chunks::FILE,
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "tiktoken.model",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
    "README.md",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
];

type Address = Arc<Mutex<(String, Instant)>>;

/// Where a model's files are.
enum Place {
    /// A repo at one commit, and the storage's address of each file read so far.
    Hub {
        hub: Hub,
        remote: Remote,
        at: Mutex<HashMap<String, Address>>,
    },
    /// A directory of a web server: its address without a last slash, and what followed a `?` in it (a signature every file is asked with).
    Web {
        hub: Hub,
        base: String,
        query: String,
    },
    Bucket(Bucket),
}

/// A file as its place lists it: its path in the model's directory, and its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Listed {
    path: String,
    size: u64,
}

impl Place {
    /// The place MODEL names: `s3://BUCKET/PREFIX`, or `https://HOST/DIR` (a file's address of the directory taken as the directory); None for any other name.
    fn of(model: &str) -> Done<Option<Place>> {
        if model.starts_with("s3://") {
            let b = Bucket::new(model).map_err(|e| Refusal::new(format!("{model}: {e}"), "Give s3://BUCKET/DIRECTORY"))?;
            return Ok(Some(Place::Bucket(b)));
        }
        if !(model.starts_with("https://") || model.starts_with("http://")) {
            return Ok(None);
        }
        let (base, query) = model.split_once('?').map_or((model, String::new()), |(b, q)| (b, format!("?{q}")));
        let base = base.strip_suffix("/config.json").unwrap_or(base).trim_end_matches('/').to_string();
        // (a server of Glyd's that shares its model's files: asked with a proof of the key they are shared under)
        if let Some(server) = base.strip_suffix(share::PATH).filter(|s| crate::broker::is_address(s)) {
            return Ok(Some(Place::shared(base.clone(), server, share::key()?)));
        }
        Ok(Some(Place::Web { hub: Hub::from_env(), base, query }))
    }

    /// The files a server at `address` shares, at `base`, asked for with a proof of `key`.
    fn shared(base: String, address: &str, key: Option<String>) -> Place {
        let hub = Hub::new(address, None, PathBuf::new(), chunks::PIECE, 1).with_weights_key(key.as_deref());
        Place::Web { hub, base, query: String::new() }
    }

    /// The model has a list of its pieces, and each that is read from here on is held to it.
    fn held_to_a_list(&self) {
        if let Place::Web { hub, .. } = self {
            hub.held_to_a_list();
        }
    }

    /// The model's files, those the engine reads: the small ones and the weight files.
    fn list(&self) -> Result<(Vec<Listed>, Vec<Listed>), HubError> {
        let listed = |files: Vec<Listed>| files.into_iter().partition(|f| !f.path.ends_with(".safetensors"));
        match self {
            Place::Hub { .. } => unreachable!("a repo is listed by the plan of its download"),
            Place::Bucket(b) => {
                let all = b.list().map_err(|e| HubError::Network(e.to_string()))?;
                // (a bucket's keys as a repo's files, so that one rule says which are read: `hub::wanted`)
                let files = all.into_iter().map(|(path, size)| Entry { path, size, blob: String::new(), sha256: None }).collect();
                let remote = Remote {
                    repo: String::new(),
                    revision: String::new(),
                    commit: String::new(),
                    files,
                    dtypes: Vec::new(),
                    license: Default::default(),
                    gated: None,
                };
                Ok(listed(hub::wanted(&remote).into_iter().map(|e| Listed { path: e.path, size: e.size }).collect()))
            }
            Place::Web { hub, .. } => {
                let mut small = Vec::new();
                for n in NAMES {
                    if let Some(size) = hub.size_at(&self.url(n))? {
                        small.push(Listed { path: n.to_string(), size });
                    }
                }
                let mut weights: Vec<String> = Vec::new();
                let index = INDEX_NAMES.iter().find(|n| small.iter().any(|f| f.path == **n));
                match index {
                    Some(n) => {
                        let text = String::from_utf8(self.whole(n, SMALL)?).map_err(|_| HubError::Other(format!("{n}: not text")))?;
                        weights.extend(hub::index_shards(&text)?.into_iter().map(|(s, _)| s));
                    }
                    None => weights.extend(ONE_FILE.iter().map(|n| n.to_string())),
                }
                let mut files = Vec::new();
                for w in weights {
                    match hub.size_at(&self.url(&w))? {
                        Some(size) => files.push(Listed { path: w, size }),
                        None if index.is_some() => return Err(HubError::Other(format!("the index names {w}, which the server does not have"))),
                        None => {}
                    }
                }
                // (of the names a model of one file has, the first alone)
                if index.is_none() {
                    files.truncate(1);
                }
                Ok((small, files))
            }
        }
    }

    /// The address of a file of a web server's directory.
    fn url(&self, path: &str) -> String {
        match self {
            Place::Web { base, query, .. } => format!("{base}/{}{query}", path.replace(' ', "%20")),
            _ => path.to_string(),
        }
    }

    /// The whole of the small file `path`.
    fn whole(&self, path: &str, size: u64) -> Result<Vec<u8>, HubError> {
        if let Place::Web { hub, .. } = self {
            return hub.whole(&self.url(path), size.max(1) + 1)?.ok_or_else(|| HubError::Other(format!("{path}: not there")));
        }
        let mut out = vec![0u8; size as usize];
        if size > 0 {
            self.range(path, size, 0, &mut out)?;
        }
        Ok(out)
    }

    /// Bytes `a .. a + out.len()` of the file `path` of `size` bytes.
    fn range(&self, path: &str, size: u64, a: u64, out: &mut [u8]) -> Result<(), HubError> {
        match self {
            Place::Hub { hub, remote, at } => {
                let e = remote.files.iter().find(|e| e.path == path).ok_or_else(|| HubError::Other(format!("{path}: not a file of {}", remote.repo)))?;
                let address = {
                    let mut all = at.lock().unwrap_or_else(|e| e.into_inner());
                    match all.get(path) {
                        Some(x) => x.clone(),
                        None => {
                            let x = Arc::new(Mutex::new((hub.location(remote, e)?, Instant::now())));
                            all.insert(path.to_string(), x.clone());
                            x
                        }
                    }
                };
                hub.range_into(remote, e, &address, a, out)
            }
            Place::Web { hub, .. } => hub.url_into(&self.url(path), size, a, out).map_err(|e| match e {
                // (the address may carry a signature: the file is said by its name)
                HubError::Denied(s) => HubError::Other(format!("{path}: the server answered {s}")),
                e => e,
            }),
            Place::Bucket(b) => {
                let r = b
                    .request_with("GET", path, &[], &[], &[("range", format!("bytes={a}-{}", a + out.len() as u64 - 1))])
                    .map_err(|e| HubError::Network(e.to_string()))?;
                if !(r.status == 206 || (r.status == 200 && a == 0)) || r.body.len() != out.len() {
                    return Err(HubError::Other(format!("{path}: the bucket answered {} {} ({} bytes of {})", r.status, r.code(), r.body.len(), out.len())));
                }
                out.copy_from_slice(&r.body);
                Ok(())
            }
        }
    }

    /// The repo the model is, where it is one.
    fn repo(&self) -> Option<&str> {
        match self {
            Place::Hub { remote, .. } => Some(&remote.repo),
            _ => None,
        }
    }

    /// The commit the repo is read at, where it is one.
    fn commit(&self) -> Option<String> {
        match self {
            Place::Hub { remote, .. } => Some(remote.commit.clone()).filter(|c| !c.is_empty()),
            _ => None,
        }
    }
}

/// A weight file: its path in the model's directory, its bytes, where its pieces start (`cut`), and their hashes where the model has a list of them
/// (src/chunks.rs).
struct Weights {
    path: String,
    size: u64,
    starts: Vec<u64>,
    hashes: Option<Vec<Hash>>,
}

/// A piece kept for the reads that follow: its file and its number there, and its bytes once they are here.
struct Kept {
    piece: (usize, usize),
    bytes: Mutex<Option<Arc<Vec<u8>>>>,
}

/// A server that holds the same pack: its address, how often it failed, and the bytes it gave.
struct Peer {
    address: String,
    place: Place,
    failed: AtomicUsize,
    gave: AtomicU64,
}

/// A server that failed this often is not asked again.
const FAILS: usize = 3;

impl Peer {
    /// The server at `address`, its files asked for with a proof of the key weights are shared under (src/weights_key.rs).
    fn at(address: &str, key: Option<String>) -> Peer {
        let base = format!("{}{}", address.trim_end_matches('/'), share::PATH);
        // (a server is asked only for a model with a list of its pieces, and each of them is held to it: `Streamed::whole`)
        let place = Place::shared(base, address, key);
        place.held_to_a_list();
        Peer { address: address.to_string(), place, failed: AtomicUsize::new(0), gave: AtomicU64::new(0) }
    }

    /// Bytes `a .. a + out.len()` of the file `path`, by one request: where it fails, the next place is asked and not this one again. Err: whether it is one to ask nothing more, as
    /// one that does not prove the key is, and why.
    fn read(&self, path: &str, a: u64, out: &mut [u8]) -> Result<(), (bool, String)> {
        let Place::Web { hub, .. } = &self.place else { return Err((true, "not a server".into())) };
        let got = hub.range_at(&self.place.url(path), a, a + out.len() as u64).map_err(|e| (matches!(e, HubError::Other(_)), e.to_string()))?;
        if got.len() != out.len() {
            return Err((false, format!("{} of {} bytes came", got.len(), out.len())));
        }
        out.copy_from_slice(&got);
        Ok(())
    }

    /// It failed, for `why`; `wrong`: it gave other bytes than the pack's, or did not prove the key, and is asked no more at all.
    fn fails(&self, wrong: bool, why: &str) {
        let before = self.failed.fetch_add(if wrong { FAILS } else { 1 }, Ordering::Relaxed);
        if before < FAILS && (wrong || before + 1 == FAILS) {
            eprintln!("glyd: {} is asked for no more weights: {why}", self.address);
        }
    }
}

/// A model read from where its files are.
pub struct Streamed {
    place: Place,
    /// The servers asked before it, and the turn of the next.
    peers: Vec<Peer>,
    turn: AtomicUsize,
    /// The model as it was given, and the bytes of its weight files.
    name: String,
    total: u64,
    files: Vec<Weights>,
    /// The requests that may still start, and who waits for one to end.
    free: (Mutex<usize>, Condvar),
    requests: usize,
    kept: Mutex<Vec<Arc<Kept>>>,
    asked: AtomicU64,
    read: AtomicU64,
    /// When the first byte was asked for, and when the last line about it was said.
    began: OnceLock<Instant>,
    said: Mutex<Instant>,
}

impl Streamed {
    /// Bytes `a .. a + out.len()` of the weight file `f`, the pieces they are in read side by side.
    fn read(&self, f: usize, a: u64, out: &mut [u8]) -> std::io::Result<()> {
        let w = &self.files[f];
        let b = a + out.len() as u64;
        if b > w.size {
            return Err(std::io::Error::other(format!("bytes {a}..{b} of a file of {}", w.size)));
        }
        let mut jobs = Vec::new();
        let (mut c, mut rest, mut at) = (w.starts.partition_point(|&s| s <= a) - 1, out, a);
        while at < b {
            let end = w.starts[c + 1].min(b);
            let (now, later) = rest.split_at_mut((end - at) as usize);
            jobs.push((c, at, now));
            (rest, at, c) = (later, end, c + 1);
        }
        let threads = jobs.len().min(self.requests);
        let jobs = Mutex::new(jobs.into_iter());
        let failed: Mutex<Option<HubError>> = Mutex::new(None);
        let work = || loop {
            let Some((c, at, out)) = jobs.lock().unwrap_or_else(|e| e.into_inner()).next() else { break };
            if failed.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                break;
            }
            if let Err(e) = self.piece(f, c, at, out) {
                failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
            }
        };
        if threads < 2 {
            work();
        } else {
            std::thread::scope(|s| (0..threads).for_each(|_| drop(s.spawn(&work))));
        }
        match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
            None => Ok(()),
            Some(e) => Err(std::io::Error::other(format!("{} ({e})", self.name))),
        }
    }

    /// The bytes from `at` of piece `c` of file `f` that `out` takes: the whole piece straight into it, or a part of the piece kept.
    fn piece(&self, f: usize, c: usize, at: u64, out: &mut [u8]) -> Result<(), HubError> {
        let (start, end) = (self.files[f].starts[c], self.files[f].starts[c + 1]);
        if at == start && out.len() as u64 == end - start {
            return self.whole(f, c, out);
        }
        let kept = {
            let mut all = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            let one = match all.iter().position(|k| k.piece == (f, c)) {
                Some(i) => all.remove(i),
                None => Arc::new(Kept { piece: (f, c), bytes: Mutex::new(None) }),
            };
            all.push(one.clone());
            if all.len() > KEPT {
                all.remove(0);
            }
            one
        };
        // (one thread asks for it while the others that want it wait here; one that failed is asked for again by the next)
        let mut bytes = kept.bytes.lock().unwrap_or_else(|e| e.into_inner());
        let held = match &*bytes {
            Some(x) => x.clone(),
            None => {
                let mut new = vec![0u8; (end - start) as usize];
                self.whole(f, c, &mut new)?;
                bytes.insert(Arc::new(new)).clone()
            }
        };
        drop(bytes);
        let from = (at - start) as usize;
        out.copy_from_slice(&held[from..from + out.len()]);
        Ok(())
    }

    /// Piece `c` of file `f`, held to its hash where the model has one: asked for once more where it is another's, then refused.
    fn whole(&self, f: usize, c: usize, out: &mut [u8]) -> Result<(), HubError> {
        let w = &self.files[f];
        if let (Some(peer), Some(h)) = (self.peer(), &w.hashes) {
            let got = self.ask(out.len(), || peer.read(&w.path, w.starts[c], out));
            match got {
                Ok(()) if h[c] == chunks::hash(out) => {
                    peer.gave.fetch_add(out.len() as u64, Ordering::Relaxed);
                    return Ok(());
                }
                Ok(()) => peer.fails(true, "the bytes it gave are not the pack's"),
                Err((wrong, why)) => peer.fails(wrong, &why),
            }
        }
        for _ in 0..2 {
            self.ask(out.len(), || self.place.range(&w.path, w.size, w.starts[c], out))?;
            if w.hashes.as_ref().is_none_or(|h| h[c] == chunks::hash(out)) {
                return Ok(());
            }
        }
        let (a, b) = (w.starts[c], w.starts[c + 1]);
        Err(HubError::Other(format!("{}: bytes {a} to {b} do not match the SHA-256 in {}: the file was changed or damaged", w.path, chunks::FILE)))
    }

    /// The server whose turn it is, of those still asked.
    fn peer(&self) -> Option<&Peer> {
        let still: Vec<&Peer> = self.peers.iter().filter(|p| p.failed.load(Ordering::Relaxed) < FAILS).collect();
        (!still.is_empty()).then(|| still[self.turn.fetch_add(1, Ordering::Relaxed) % still.len()])
    }

    /// One request, once fewer than `requests` are in flight: `of` reads `n` bytes.
    fn ask<E>(&self, n: usize, of: impl FnOnce() -> Result<(), E>) -> Result<(), E> {
        self.began.get_or_init(Instant::now);
        {
            let mut free = self.free.0.lock().unwrap_or_else(|e| e.into_inner());
            while *free == 0 {
                free = self.free.1.wait(free).unwrap_or_else(|e| e.into_inner());
            }
            *free -= 1;
        }
        let r = of();
        *self.free.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.free.1.notify_one();
        r?;
        self.asked.fetch_add(1, Ordering::Relaxed);
        let read = self.read.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
        if let Ok(mut said) = self.said.try_lock() {
            if said.elapsed() >= Duration::from_secs(10) {
                *said = Instant::now();
                eprintln!("glyd: {}: {} of {} read", self.name, gb(read), gb(self.total));
            }
        }
        Ok(())
    }
}

/// The models this process reads from where their files are, by their directories here.
static OPEN: Mutex<Vec<(PathBuf, Arc<Streamed>)>> = Mutex::new(Vec::new());

fn opened(dir: &Path) -> Option<Arc<Streamed>> {
    let all = OPEN.lock().unwrap_or_else(|e| e.into_inner());
    (!all.is_empty()).then(|| dir.canonicalize().ok()).flatten().and_then(|d| all.iter().find(|(p, _)| *p == d).map(|(_, s)| s.clone()))
}

/// Whether `dir` is the directory of a model whose weights this process reads from where they are.
pub fn is(dir: &Path) -> bool {
    opened(dir).is_some()
}

/// What tells the weights of the model streamed in `dir` from changed ones of the same sizes: the Hub's commit, or the list of its pieces (whose hashes are part of
/// the directory's name: `open_in`). None: it is not streamed; Some(None): nothing does.
pub fn version(dir: &Path) -> Option<Option<String>> {
    let s = opened(dir)?;
    let listed = s.files.iter().all(|f| f.hashes.is_some()).then(|| "by its list".to_string());
    Some(listed.or_else(|| s.place.commit()))
}

/// The model this process streams, as it is said; None where it streams none.
pub fn from() -> Option<String> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner()).last().map(|(_, s)| s.name.clone())
}

/// What has been read so far of the models streamed: the bytes and the requests (None where none is).
pub fn read_so_far() -> Option<(u64, u64)> {
    let all = OPEN.lock().unwrap_or_else(|e| e.into_inner());
    let sum = |f: &dyn Fn(&Streamed) -> &AtomicU64| all.iter().map(|(_, s)| f(s).load(Ordering::Relaxed)).sum::<u64>();
    (!all.is_empty()).then(|| (sum(&|s| &s.read), sum(&|s| &s.asked)))
}

/// The line a load ends with where its weights were streamed: how much was read, of what, from where.
pub fn read_line(dir: &Path) -> Option<String> {
    let s = opened(dir)?;
    let took = s.began.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
    let held = if s.files.iter().all(|f| f.hashes.is_some()) { ", every piece held to its SHA-256" } else { "" };
    let gave: Vec<u64> = s.peers.iter().map(|p| p.gave.load(Ordering::Relaxed)).filter(|&n| n > 0).collect();
    let peers = match gave.len() {
        0 => String::new(),
        n => format!(
            " ({} of it from {n} server{} that hold{} the same pack)",
            gb(gave.iter().sum()),
            if n == 1 { "" } else { "s" },
            if n == 1 { "s" } else { "" }
        ),
    };
    Some(format!(
        "Read {} of {} from {}{peers} in {}{held}; nothing of its weights is on this disk.",
        gb(s.read.load(Ordering::Relaxed)),
        gb(s.total),
        s.name,
        fmt_time(took)
    ))
}

/// Why the model streamed in this process cannot run at `plan`: what the plan reads from the model's files while it runs. None where nothing is streamed.
pub fn refusal(plan: &crate::plan::LoadPlan) -> Option<Refusal> {
    let name = from()?;
    let what = match (plan.tables, plan.disk_bytes()) {
        (0, 0) => return None,
        (0, n) => format!("{} of its experts from the disk as the router asks for them", gb(n)),
        (n, _) => format!("{} of its tables by rows from its files", gb(n)),
    };
    Some(Refusal::unsupported(
        format!("{name} at the {} level reads {what} while it runs, and --load-mode stream keeps no weights on this disk", plan.level),
        "Leave out --load-mode stream: the model is then downloaded",
    ))
}

/// Why a level of the model in `dir` that is made here first, on the disk (`what`), is not made of a model streamed; None where `dir` is not one.
pub fn unmade(dir: &str, what: &str) -> Option<Refusal> {
    let s = opened(Path::new(dir))?;
    Some(Refusal::unsupported(
        format!("{} at the {what} level is made on this disk by its first run, and --load-mode stream keeps no weights here", s.name),
        "Name another level (:penguin, :kestrel), or leave out --load-mode stream",
    ))
}

/// Finds the servers that hold a pack, by the text of its list of pieces and one weight file of it: none are looked for where there is no broker to ask.
type Others<'a> = Option<&'a dyn Fn(&[u8], &Listed) -> Vec<Peer>>;

/// The broker of `--weights-broker`, where one is given.
fn broker_of(a: &crate::args::Args) -> Option<&str> {
    a.flag("weights-broker").filter(|b| !b.is_empty())
}

/// The servers that hold the pack whose list of its pieces is `list`, as the broker names them, that answer with its file `one`: what the line about them says.
fn peers_of(broker: &str, key: Option<&str>, list: &[u8], one: &Listed) -> Vec<Peer> {
    let pack: String = chunks::hash(list).iter().map(|b| format!("{b:02x}")).collect();
    let (all, key) = match crate::broker::holders(broker, key, &pack) {
        // (a broker that asks for no key may have been told of any server: none it names is sent a proof of it)
        Ok((all, keyed)) => (all, key.filter(|_| keyed)),
        Err(e) => {
            eprintln!("glyd: the broker at {broker} names no servers ({e}); the weights are read from the model's own place");
            return Vec::new();
        }
    };
    let there = |address: &String| {
        let p = Peer::at(address, key.map(str::to_string));
        let found = match &p.place {
            Place::Web { hub, .. } => hub.size_at(&p.place.url(&one.path)),
            _ => Ok(None),
        };
        match found {
            Ok(Some(n)) if n == one.size => Some(p),
            Ok(_) => None,
            Err(e) => {
                eprintln!("glyd: {address} is said to hold this pack, and is not read from: {e}");
                None
            }
        }
    };
    let found: Vec<Peer> = std::thread::scope(|s| {
        let asked: Vec<_> = all.iter().map(|a| s.spawn(|| there(a))).collect();
        asked.into_iter().filter_map(|t| t.join().ok().flatten()).collect()
    });
    if found.is_empty() {
        eprintln!("glyd: no server holds this pack that can be read from: its weights are read from the model's own place");
        return found;
    }
    eprintln!(
        "glyd: {} server{} hold{} this pack: its weights are read from {} first",
        found.len(),
        if found.len() == 1 { "" } else { "s" },
        if found.len() == 1 { "s" } else { "" },
        if found.len() == 1 { "it" } else { "them" }
    );
    found
}

/// The files of a place made a directory of `root` (`streamed/KEY/STEM`, KEY of the bytes in it) whose weight files are read from there: the directory.
fn open_in(root: &Path, place: Place, name: &str, stem: &str, small: Vec<Listed>, weights: Vec<Listed>, others: Others) -> Done<PathBuf> {
    if weights.is_empty() {
        return Err(Refusal::unsupported(
            format!("{name} has no safetensors files, and --load-mode stream reads no other"),
            "Leave out --load-mode stream: a GGUF file is downloaded, then mapped",
        ));
    }
    if !small.iter().any(|f| f.path == "config.json") {
        return Err(Refusal::new(format!("{name} has no config.json"), "Give the directory that holds the model's config.json and its weights"));
    }
    if let Some(f) = small.iter().chain(&weights).find(|f| safetensors::shard_path(&f.path).is_none()) {
        return Err(Refusal::new(format!("{name}: {} is not a path under the model's directory", f.path), ""));
    }
    let whole = |f: &Listed| match f.size {
        n if n > SMALL => Err(HubError::Other(format!("{}: {}, past a small file's {}", f.path, gb(n), gb(SMALL)))),
        n => place.whole(&f.path, n),
    };
    let texts = side_by_side(&small, whole).map_err(|e| unread(name, e))?;
    if small.iter().any(|f| f.path == chunks::FILE) {
        place.held_to_a_list();
    }
    let heads = side_by_side(&weights, |f| header(&place, f)).map_err(|e| unread(name, e))?;
    // (a pack's list of its pieces: every weight file is in it, by its size and its header's hash, or the model is refused before anything is made of it)
    let list = match small.iter().position(|f| f.path == chunks::FILE) {
        None => None,
        Some(i) => {
            let wrong =
                |e: String| Refusal::new(format!("{name}: {}: {e}", chunks::FILE), "Its files are not those it was made of: copy the model there again");
            let text = std::str::from_utf8(&texts[i]).map_err(|_| wrong("not text".into()))?;
            let mut list = chunks::List::parse(text).map_err(wrong)?;
            let of = |(w, head): (&Listed, &Vec<u8>)| match list.0.remove(&w.path) {
                None => Err(wrong(format!("{} is not in it", w.path))),
                Some(p) if p.size() != w.size => Err(wrong(format!("{} has {} bytes in it, and {} there", w.path, p.size(), w.size))),
                Some(p) if p.starts[1] != head.len() as u64 || p.hashes[0] != chunks::hash(head) => {
                    Err(wrong(format!("the header of {} is another's", w.path)))
                }
                Some(p) => Ok(p),
            };
            Some(weights.iter().zip(&heads).map(of).collect::<Done<Vec<chunks::Pieces>>>()?)
        }
    };
    let files: Vec<(&str, &[u8])> =
        small.iter().zip(&texts).map(|(f, b)| (f.path.as_str(), &b[..])).chain(weights.iter().zip(&heads).map(|(f, b)| (f.path.as_str(), &b[..]))).collect();
    let mut h = Sha256::new();
    for (path, bytes) in &files {
        h.update((path.len() as u64).to_le_bytes());
        h.update(path.as_bytes());
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }
    weights.iter().for_each(|w| h.update(w.size.to_le_bytes()));
    let key: String = h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect();
    let (home, dir) = (root.join("streamed").join(&key), root.join("streamed").join(&key).join(stem));
    if !dir.is_dir() {
        let io = |e: std::io::Error| Refusal::new(format!("{}: {e}", home.display()), "");
        std::fs::create_dir_all(&home).map_err(io)?;
        let tmp = home.join(format!(".tmp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        for (path, bytes) in &files {
            let to = tmp.join(path);
            to.parent().map_or(Ok(()), std::fs::create_dir_all).map_err(io)?;
            std::fs::write(&to, bytes).map_err(io)?;
        }
        // (another process may have made it meanwhile, the same bytes)
        if std::fs::rename(&tmp, &dir).is_err() {
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }
    let mut listed = list.map(Vec::into_iter);
    let files = weights
        .iter()
        .zip(&heads)
        .map(|(w, head)| {
            let t = tensors(head, w.size).ok_or_else(|| Refusal::new(format!("{name}: {}: not a safetensors file", w.path), ""))?;
            let (starts, hashes) = match listed.as_mut().and_then(Iterator::next) {
                Some(p) => (p.starts, Some(p.hashes)),
                None => (cut(&t, head.len() as u64, w.size), None),
            };
            Ok(Weights { path: w.path.clone(), size: w.size, starts, hashes })
        })
        .collect::<Done<Vec<Weights>>>()?;
    let requests = crate::tune!("GLYD_DOWNLOAD_THREADS").and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(REQUESTS);
    // (each piece of theirs is held to the list, which came from the model's own place: with no list there is nothing to hold them to)
    let peers = match (others, small.iter().position(|f| f.path == chunks::FILE)) {
        (Some(find), Some(i)) => find(&texts[i], &weights[0]),
        (Some(_), None) => {
            eprintln!("glyd: {name} has no {}, the list a server's pieces are held to: no other server is asked for its weights", chunks::FILE);
            Vec::new()
        }
        (None, _) => Vec::new(),
    };
    let streamed = Arc::new(Streamed {
        place,
        peers,
        turn: AtomicUsize::new(0),
        name: name.to_string(),
        total: weights.iter().map(|w| w.size).sum(),
        files,
        free: (Mutex::new(requests), Condvar::new()),
        requests,
        kept: Mutex::new(Vec::new()),
        asked: AtomicU64::new(0),
        read: AtomicU64::new(0),
        began: OnceLock::new(),
        said: Mutex::new(Instant::now()),
    });
    let io = |e: std::io::Error| Refusal::new(e.to_string(), "");
    for (i, w) in weights.iter().enumerate() {
        let s = streamed.clone();
        safetensors::set_away(&dir.join(&w.path), safetensors::Away { size: w.size, read: Arc::new(move |a, out| s.read(i, a, out)) }).map_err(io)?;
    }
    let real = dir.canonicalize().map_err(io)?;
    let mut all = OPEN.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|(p, _)| *p != real);
    all.push((real, streamed));
    Ok(dir)
}

/// `one` of each of `files`, up to 16 at a time, in their order; or the first failure.
fn side_by_side(files: &[Listed], one: impl Fn(&Listed) -> Result<Vec<u8>, HubError> + Sync) -> Result<Vec<Vec<u8>>, HubError> {
    let next = AtomicUsize::new(0);
    let got: Vec<Mutex<Option<Result<Vec<u8>, HubError>>>> = files.iter().map(|_| Mutex::new(None)).collect();
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        let (Some(f), Some(to)) = (files.get(i), got.get(i)) else { break };
        let r = one(f);
        *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
    };
    std::thread::scope(|s| (0..files.len().min(16)).for_each(|_| drop(s.spawn(work))));
    got.into_iter().map(|g| g.into_inner().unwrap_or(None).unwrap_or_else(|| Err(HubError::Other("a file was not read".into())))).collect()
}

/// A weight file's first bytes up to its data: its header's length and its header.
fn header(place: &Place, f: &Listed) -> Result<Vec<u8>, HubError> {
    if f.size < 8 {
        return Err(HubError::Other(format!("{}: not a safetensors file", f.path)));
    }
    let mut out = vec![0u8; f.size.min(FIRST) as usize];
    place.range(&f.path, f.size, 0, &mut out)?;
    let n = u64::from_le_bytes(out[..8].try_into().unwrap_or_default());
    if n > HEADER || n > f.size - 8 {
        return Err(HubError::Other(format!("{}: not a safetensors file", f.path)));
    }
    let (have, want) = (out.len(), 8 + n as usize);
    out.resize(want, 0);
    if want > have {
        place.range(&f.path, f.size, have as u64, &mut out[have..])?;
    }
    Ok(out)
}

/// A place that could not be read, in words.
fn unread(name: &str, e: HubError) -> Refusal {
    Refusal::new(format!("cannot read {name} ({e})"), "Check the address, the network connection and the account it is read with, and run this again")
}

/// The Hub repo `repo` streamed, its files as `plan` listed them (`store::plan_on`): its directory.
fn open_repo(root: &Path, plan: (Hub, Remote, Vec<Entry>), name: &str, others: Others, ui: &RefCell<Ui>) -> Done<PathBuf> {
    let (hub, remote, wanted) = plan;
    let listed = |e: &Entry| Listed { path: e.path.clone(), size: e.size };
    let (weights, small): (Vec<_>, Vec<_>) = wanted.iter().map(listed).partition(|f| f.path.ends_with(".safetensors"));
    let license = crate::license::line(&remote.repo, &remote.license, hub.endpoint());
    let stem = crate::levels::short_name(&remote.repo);
    let dir = open_in(root, Place::Hub { hub, remote, at: Mutex::new(HashMap::new()) }, name, &stem, small, weights, others)?;
    ui.borrow_mut().line(&license);
    Ok(dir)
}

/// The pre-packed repo of the model streamed in `model` (its directory here) at `level`, streamed in its place: None where `model` is not streamed from a repo
/// of the Hub, or the Hub has no such repo.
pub fn packed(a: &crate::args::Args, model: &str, level: Layout, ui: &RefCell<Ui>) -> Done<Option<PathBuf>> {
    let Some(repo) = opened(Path::new(model)).and_then(|s| s.place.repo().map(str::to_string)) else { return Ok(None) };
    let level = crate::levels::name_of(level);
    let packed = crate::levels::packed_repo(&repo, level);
    if packed == repo {
        return Ok(None);
    }
    let Some(plan) = crate::store::hub_plan_packed(&packed, level, ui)? else { return Ok(None) };
    let broker = broker_of(a);
    let key = if broker.is_some() { share::key()? } else { None };
    let find = |list: &[u8], one: &Listed| peers_of(broker.unwrap_or(""), key.as_deref(), list, one);
    open_repo(&crate::store::cache_root(), plan, &packed, broker.is_some().then_some(&find), ui).map(Some)
}

/// MODEL as the directory it is streamed through, the name it is said by (an address without what follows its `?`, which may be a signature) and its level's
/// tag (`:kestrel`; empty where it has none); None where its files are on this computer, which are then read from here.
fn resolve(model: &str, others: Others, ui: &RefCell<Ui>) -> Done<Option<(String, String, String)>> {
    let root = crate::store::cache_root();
    let (path, tag) = match crate::levels::split_tag(model) {
        (p, Some(_)) if crate::levels::parse(model, false).is_ok() => (p, &model[p.len()..]),
        _ => (model, ""),
    };
    let (dir, name) = match Place::of(path)? {
        Some(place) => {
            if hub::offline() && !matches!(place, Place::Bucket(_)) {
                let (what, fix) = hub::offline_refusal(path);
                return Err(Refusal::new(what, fix));
            }
            let name = hub::plain(path).trim_end_matches('/').to_string();
            ui.borrow_mut().status("Reading the model's details...");
            let (small, weights) = place.list().map_err(|e| unread(&name, e))?;
            let stem: String = crate::levels::short_name(&name).chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect();
            (open_in(&root, place, &name, if stem.is_empty() { "model" } else { &stem }, small, weights, others)?, name)
        }
        None if Path::new(path).exists() || glyd_gpu::save::Source::find(path).is_ok() => return Ok(None),
        None => (open_repo(&root, crate::store::hub_plan_as(path, ui, true)?, path, others, ui)?, path.to_string()),
    };
    Ok(Some((dir.display().to_string(), name, tag.to_string())))
}

/// The refusal of a model named by a bucket's or a web server's address in another load mode than `stream`; None for any other name.
fn address_refusal(model: &str) -> Option<Refusal> {
    let (what, from) = match model.split_once("://")?.0 {
        "s3" => ("a bucket's address", "the bucket"),
        "http" | "https" => ("a web server's address", "there"),
        _ => return None,
    };
    let fix = format!(
        "Add --load-mode stream: its weights are read from {from} as the model loads, and nothing of them is written to the disk{}",
        if from == "there" { ". A model of the Hugging Face Hub goes by its name, ORG/NAME" } else { "" }
    );
    Some(Refusal::new(format!("{} is {what}", hub::plain(model)), fix))
}

/// `run MODEL --load-mode stream` (`serve`, `batch`): MODEL read from here on as the directory it is streamed through. A bucket's or a web
/// server's address with another load mode is refused: such a model is read in no other way. Some(the exit code) where it is refused.
pub fn resolve_args(a: &mut crate::args::Args) -> Option<i32> {
    if !matches!(a.pos.first().map(String::as_str), Some("run" | "serve" | "batch")) || a.has("help") {
        return None;
    }
    let model = a.pos.get(1)?.clone();
    let ui = RefCell::new(Ui::new());
    let broker = broker_of(a);
    let made = (|| match a.flag("load-mode").and_then(crate::load_mode::Mode::parse) == Some(crate::load_mode::Mode::Stream) {
        true => {
            let key = if broker.is_some() { share::key()? } else { None };
            let find = |list: &[u8], one: &Listed| peers_of(broker.unwrap_or(""), key.as_deref(), list, one);
            resolve(&model, broker.is_some().then_some(&find), &ui)
        }
        false => address_refusal(&model).map_or(Ok(None), Err),
    })();
    match made {
        Ok(Some((dir, given, tag))) => {
            crate::plan::note_folder(&dir, &given);
            crate::plan::note_folder(&format!("{dir}{tag}"), &format!("{given}{tag}"));
            a.pos[1] = format!("{dir}{tag}");
            None
        }
        Ok(None) => None,
        Err(r) => {
            ui.borrow_mut().refuse(&r);
            Some(r.code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::tests::{file, listed};
    use crate::chunks::PIECE;

    /// A repo streamed: its directory has the small files whole and the weight files' headers alone; every tensor read through it is the repo's, whole, by rows
    /// and from several threads; nothing but the headers and the small files is on the disk; and another process (one that was not told) reads no tensor there.
    #[test]
    fn a_repo_is_read_from_the_hub_and_not_kept() {
        let n = PIECE as usize;
        let one = file(&[("a", 1000), ("b", 2 * n + 77), ("c", 3000), ("d", 5)]);
        let two = file(&[("e", n), ("f", 12)]);
        let index = r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00001-of-00002.safetensors","d":"model-00001-of-00002.safetensors","e":"model-00002-of-00002.safetensors","f":"model-00002-of-00002.safetensors"}}"#;
        let files: Vec<(String, Vec<u8>)> = vec![
            ("config.json".into(), b"{\"a\": 1}".to_vec()),
            ("model.safetensors.index.json".into(), index.as_bytes().to_vec()),
            ("model-00001-of-00002.safetensors".into(), one.clone()),
            ("model-00002-of-00002.safetensors".into(), two.clone()),
        ];
        let (_mock, hub, root) = hub::tests::mock_with(files);
        let remote = hub.list("org/model", "main").unwrap();
        let wanted = hub::wanted(&remote);
        let ui = RefCell::new(Ui::new());
        let dir = open_repo(&root, (hub, remote, wanted), "org/model", None, &ui).unwrap();
        assert!(is(&dir) && !is(&root) && dir.ends_with("model"));

        let ck = safetensors::Checkpoint::open(&dir).unwrap();
        let want = |f: &[u8], name: &str| {
            let (_, t) = ck.get(name).unwrap();
            f[t.offset as usize..(t.offset + t.bytes) as usize].to_vec()
        };
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for (f, name) in [(&one, "d"), (&one, "a"), (&two, "f"), (&one, "b"), (&two, "e"), (&one, "c")] {
                        assert!(ck.read(name).unwrap() == want(f, name), "{name}");
                    }
                });
            }
        });
        // (a range inside a large tensor that starts and ends within pieces)
        let (f, t) = ck.get("b").unwrap();
        let part = safetensors::TensorInfo { offset: t.offset + 100, bytes: n as u64 + 9, ..t.clone() };
        assert!(f.read(&part).unwrap() == one[part.offset as usize..(part.offset + part.bytes) as usize]);

        let on_disk: u64 = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().metadata().unwrap().len()).sum();
        assert!(on_disk < 2000, "{on_disk} bytes");
        assert!(read_so_far().unwrap().0 > 3 * PIECE && read_line(&dir).unwrap().contains("org/model"));
        // (the same directory under another path, of which this process was told nothing: refused, and never read as zeros)
        let copy = root.join("copy");
        std::fs::create_dir_all(&copy).unwrap();
        std::fs::copy(dir.join("model-00002-of-00002.safetensors"), copy.join("model.safetensors")).unwrap();
        assert!(safetensors::Checkpoint::open(&copy).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The places a model's address names, and the addresses of a web server's files.
    #[test]
    fn a_place_is_a_bucket_a_web_directory_or_a_name() {
        assert!(matches!(Place::of("s3://bucket/dir/model").unwrap(), Some(Place::Bucket(_))));
        assert!(Place::of("s3://").is_err());
        assert!(Place::of("google/gemma-4-12B-it").unwrap().is_none() && Place::of("/models/x").unwrap().is_none());
        let web = Place::of("https://files.test/models/x/config.json?sig=a%2Fb").unwrap().unwrap();
        assert_eq!(web.url("model 1.safetensors"), "https://files.test/models/x/model%201.safetensors?sig=a%2Fb");
        // (what a message calls it has no password and no signature)
        assert_eq!(hub::plain("https://me:pw@files.test/x/config.json?sig=a%2Fb"), "https://files.test/x/config.json");
        assert_eq!(Place::of("https://files.test/x/").unwrap().unwrap().url("config.json"), "https://files.test/x/config.json");
        // (without --load-mode stream an address is refused, with what to add, and says no signature)
        let r = address_refusal("https://files.test/x?sig=S3CRET").unwrap();
        assert!(r.what == "https://files.test/x is a web server's address" && r.fix.contains("--load-mode stream") && r.fix.contains("ORG/NAME"), "{}", r.what);
        assert!(
            address_refusal("s3://bucket/x").unwrap().what.contains("a bucket's") && address_refusal("org/name").is_none() && address_refusal("/x").is_none()
        );
    }

    /// A model of two weight files, a config, an index and an empty file.
    fn model() -> Vec<(String, Vec<u8>)> {
        let n = PIECE as usize;
        let index = r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00002-of-00002.safetensors"}}"#;
        vec![
            ("config.json".into(), b"{\"a\": 1}".to_vec()),
            ("model.safetensors.index.json".into(), index.as_bytes().to_vec()),
            ("model-00001-of-00002.safetensors".into(), file(&[("a", 1000), ("b", n + 77)])),
            ("model-00002-of-00002.safetensors".into(), file(&[("c", n)])),
            ("merges.txt".into(), Vec::new()),
        ]
    }

    /// The model `files` opened from `place`: its tensors are the files', and the small files are there whole.
    fn is_read(place: Place, name: &str, files: &[(String, Vec<u8>)], root: &Path) {
        let (small, weights) = place.list().unwrap();
        assert_eq!((small.len(), weights.len()), (3, 2), "{small:?} {weights:?}");
        let dir = open_in(root, place, name, "one", small, weights, None).unwrap();
        let ck = safetensors::Checkpoint::open(&dir).unwrap();
        for (tensor, of) in [("a", 2), ("b", 2), ("c", 3)] {
            let (_, t) = ck.get(tensor).unwrap();
            assert!(ck.read(tensor).unwrap() == files[of].1[t.offset as usize..(t.offset + t.bytes) as usize], "{name}: {tensor}");
        }
        for of in [0, 1, 4] {
            assert!(std::fs::read(dir.join(&files[of].0)).unwrap() == files[of].1, "{name}: {}", files[of].0);
        }
        assert!(read_line(&dir).unwrap().contains(name));
    }

    /// A model with a list of its pieces: read as the files are, and said to be held to it; a list whose hash of a piece is another's refuses that piece's
    /// tensors and no others; and one that is of other files, or lacks one, refuses the model before anything is read.
    #[test]
    fn a_stream_is_held_to_the_models_list_of_its_pieces() {
        let open = |change: &dyn Fn(&mut chunks::List)| {
            let mut files = model();
            let mut list = listed(&files);
            change(&mut list);
            files.push((chunks::FILE.into(), list.text().into_bytes()));
            let (mock, _, root) = hub::tests::mock_with(files);
            let place = Place::of(&format!("http://localhost:{}/store", mock.port)).unwrap().unwrap();
            let (small, weights) = place.list().unwrap();
            open_in(&root, place, "it", "one", small, weights, None)
        };
        let two = "model-00002-of-00002.safetensors";
        let dir = open(&|_| {}).unwrap();
        let ck = safetensors::Checkpoint::open(&dir).unwrap();
        assert!(["a", "b", "c"].iter().all(|t| ck.read(t).is_ok()) && read_line(&dir).unwrap().contains("held to its SHA-256"));

        let ck = safetensors::Checkpoint::open(&open(&|l| l.0.get_mut(two).unwrap().hashes[1][0] ^= 1).unwrap()).unwrap();
        assert!(ck.read("a").is_ok() && ck.read("b").is_ok());
        let e = ck.read("c").unwrap_err().to_string();
        assert!(e.contains(two) && e.contains("do not match the SHA-256"), "{e}");

        let refused = |change: &dyn Fn(&mut chunks::List), why: &str| {
            let e = open(change).unwrap_err().what;
            assert!(e.contains(why), "{e}");
        };
        refused(&|l| l.0.get_mut(two).unwrap().hashes[0][0] ^= 1, "header");
        refused(&|l| *l.0.get_mut(two).unwrap().starts.last_mut().unwrap() -= 1, "bytes in it");
        refused(&|l| drop(l.0.remove(two)), "not in it");
    }

    /// A model in a directory of a web server: each file asked for by its name, with the signature the address has after its `?`, and never with the Hub's token;
    /// a server without ranges is refused in words that do not hold the signature.
    #[test]
    fn a_model_is_read_from_a_web_server() {
        let files = model();
        let (mock, _, root) = hub::tests::mock_with(files.clone());
        let base = format!("http://localhost:{}", mock.port);
        is_read(Place::of(&format!("{base}/store/?sig=SECRET")).unwrap().unwrap(), &format!("{base}/store"), &files, &root);
        let asked = mock.log.lock().unwrap().clone();
        assert!(asked.len() > 10 && asked.iter().all(|(path, _, auth)| path.ends_with("?sig=SECRET") && !auth), "{asked:?}");
        let e = Place::of(&format!("{base}/whole/?sig=SECRET")).unwrap().unwrap().list().unwrap_err().to_string();
        assert!(e.contains("does not do ranges"), "{e}");
        assert!(!e.contains("SECRET"), "{e}");
    }

    /// A model in a bucket: its listing of two pages, and each file by signed ranges.
    #[test]
    fn a_model_is_read_from_a_bucket() {
        let files = model();
        let (mock, _, root) = hub::tests::mock_with(files.clone());
        let creds = crate::bucket::Credentials { key: "K".into(), secret: "S".into(), token: None, expires: None };
        let bucket = Bucket::new("s3://bucket/models/one/").unwrap().at(&format!("http://localhost:{}", mock.port), creds);
        is_read(Place::Bucket(bucket), "s3://bucket/models/one", &files, &root);
        assert!(mock.log.lock().unwrap().iter().all(|(path, _, signed)| path.starts_with("/bucket/") && *signed));
    }

    const WEIGHTS_KEY: &str = "the key of the weights of these tests";

    /// What a load of `files` read of the servers `peers`, each an address and the key it is asked with, and what of the pack's own place: the ranges asked past the headers. Every
    /// piece is the files'.
    fn read_from(files: &[(String, Vec<u8>)], peers: &[(String, Option<String>)]) -> (Vec<u64>, usize) {
        let (origin, _, root) = hub::tests::mock_with(files.to_vec());
        let place = Place::of(&format!("http://localhost:{}/store", origin.port)).unwrap().unwrap();
        let (small, w) = place.list().unwrap();
        let find = |_: &[u8], _: &Listed| peers.iter().map(|(at, k)| Peer::at(at, k.clone())).collect();
        let s = opened(&open_in(&root, place, "it", "one", small, w, Some(&find)).unwrap()).unwrap();
        origin.log.lock().unwrap().clear();
        for (f, w) in s.files.iter().enumerate() {
            for c in 1..w.starts.len() - 1 {
                let mut out = vec![0; (w.starts[c + 1] - w.starts[c]) as usize];
                s.whole(f, c, &mut out).unwrap();
                assert!(out == files[f + 2].1[w.starts[c] as usize..w.starts[c + 1] as usize], "file {f}, piece {c}");
            }
        }
        let asked = origin.log.lock().unwrap().len();
        (s.peers.iter().map(|p| p.gave.load(Ordering::Relaxed)).collect(), asked)
    }

    /// A program that is no server of the pack's: `does` answers each connection, whose head it is given. Its port, and all that was sent to it.
    fn stranger(does: impl Fn(std::net::TcpStream, String) + Send + Sync + 'static) -> (u16, Arc<Mutex<String>>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (port, heard) = (l.local_addr().unwrap().port(), Arc::new(Mutex::new(String::new())));
        let (log, does) = (heard.clone(), Arc::new(does));
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let (log, does) = (log.clone(), does.clone());
                std::thread::spawn(move || {
                    let head = share::tests::head_of(&s);
                    log.lock().unwrap().push_str(&head);
                    does(s, head)
                });
            }
        });
        (port, heard)
    }

    /// A model with a list of its pieces, as a pack has it.
    fn pack_files() -> Vec<(String, Vec<u8>)> {
        let mut files = model();
        let list = listed(&files).text().into_bytes();
        files.push((chunks::FILE.into(), list));
        files
    }

    /// The address of a server that has gone is another program's by now. It never has the key, whatever it answers; what it says is not taken; a question that it passes on to a
    /// server that has the key is refused there, as it was put to another address; and the load goes on from the pack's own place.
    #[test]
    fn a_stranger_at_a_servers_address_has_nothing_of_the_key() {
        use std::io::Write;
        let files = pack_files();
        let real = share::tests::serving(&files, WEIGHTS_KEY, &[], 0);
        let bytes = files[2].1.clone();
        // (it gives the right bytes and proves nothing: asked without a key, and then with a proof after a number of its own)
        let gives = move |mut s: std::net::TcpStream, head: &str| {
            let range = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("range: bytes=").map(str::to_string)).unwrap();
            let (a, b) = range.split_once('-').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())).unwrap();
            let part = bytes.get(a..=b).unwrap_or(&[]);
            let _ = write!(
                s,
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {a}-{b}/{}\r\nContent-Length: {}\r\nX-Glyd-Proof: {}\r\nConnection: close\r\n\r\n",
                bytes.len(),
                part.len(),
                "ab".repeat(32)
            );
            let _ = s.write_all(part);
        };
        let gives2 = gives.clone();
        let port = real.port;
        let all = [
            ("answers at once", stranger(move |s, head| gives(s, &head))),
            (
                "asks for a proof, and answers",
                stranger(move |mut s, head| match head.contains("Authorization: ") || head.contains("authorization: ") {
                    true => gives2(s, &head),
                    false => {
                        let _ = s.write_all(
                            b"HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Glyd-Weights number=\"1-2-3\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }),
            ),
            (
                "asks for the key itself",
                stranger(|mut s, _| {
                    let _ = s.write_all(b"HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }),
            ),
            (
                "passes it on",
                stranger(move |mut s, head| {
                    let mut to = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
                    to.write_all(head.as_bytes()).unwrap();
                    let _ = std::io::copy(&mut to, &mut s);
                }),
            ),
            (
                "passes it on as put to the server itself",
                stranger(move |mut s, head| {
                    let mut to = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
                    let here = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("host: ").map(str::to_string)).unwrap();
                    to.write_all(head.replace(&here, &format!("127.0.0.1:{port}")).as_bytes()).unwrap();
                    let _ = std::io::copy(&mut to, &mut s);
                }),
            ),
        ];
        for (what, (at, heard)) in &all {
            let (gave, origin) = read_from(&files, &[(format!("http://127.0.0.1:{at}"), Some(WEIGHTS_KEY.into()))]);
            let heard = heard.lock().unwrap();
            assert!(gave == [0] && origin == 4, "{what}: {gave:?}, {origin}");
            // (left at the first piece)
            assert!(!heard.is_empty() && heard.matches("GET ").count() <= 3 && !heard.contains(WEIGHTS_KEY), "{what}: {heard}");
        }
        assert!(real.gave() == 0 && real.heard().contains("Glyd-Weights "), "it was asked, and gave nothing");
        // (given by its address, the one that passes questions on stops the load, in words that say what to type)
        let at = format!("http://127.0.0.1:{}", all[3].1 .0);
        let e = Place::shared(format!("{at}{}", share::PATH), &at, Some(WEIGHTS_KEY.into())).list().unwrap_err().to_string();
        assert!(e.contains(&format!("--weights-address {at},")) && real.gave() == 0, "{e}");
        // (the same server, asked at its own address, gives all)
        let (gave, origin) = read_from(&files, &[(format!("http://127.0.0.1:{port}"), Some(WEIGHTS_KEY.into()))]);
        assert!(gave[0] > 0 && origin == 0 && real.gave() == gave[0], "{gave:?}, {origin}");
    }

    /// A server as it was before the key was proved is sent nothing of it, and the load goes on; so is a broker, which then names nobody. One whose clock is an hour off is read from
    /// as any other, one that is told the address it is reached at too, and one with another key is not.
    #[test]
    fn servers_of_other_versions_clocks_and_keys() {
        use std::io::Write;
        let files = pack_files();
        let old = || {
            stranger(|mut s, head| {
                let ok = head.contains(&format!("Bearer {WEIGHTS_KEY}"));
                assert!(!ok, "the key was sent");
                let why = r#"{"error":"the key is needed as `Authorization: Bearer <key>`"}"#;
                let _ = write!(s, "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{why}", why.len());
            })
        };
        let key = || Some(WEIGHTS_KEY.to_string());
        let (server, heard) = old();
        let at = |port: u16| format!("http://127.0.0.1:{port}");
        let (gave, origin) = read_from(&files, &[(at(server), key())]);
        assert!(gave == [0] && origin == 4 && !heard.lock().unwrap().to_ascii_lowercase().contains("authorization"), "{gave:?}, {origin}");
        let older = format!("older than {}", crate::weights_key::FIRST);
        let (broker, heard) = old();
        let e = crate::broker::holders(&at(broker), Some(WEIGHTS_KEY), &"a".repeat(64)).unwrap_err();
        assert!(e.contains(&older) && e.contains(&at(broker)) && !heard.lock().unwrap().to_ascii_lowercase().contains("authorization"), "{e}");

        for ahead in [3600, -3600] {
            let off = share::tests::serving(&files, WEIGHTS_KEY, &[], ahead);
            let (gave, origin) = read_from(&files, &[(at(off.port), key())]);
            assert!(gave[0] > 0 && origin == 0, "{ahead}: {gave:?}, {origin}");
        }
        let (other, open) = (share::tests::serving(&files, "a key that is not theirs", &[], 0), old_open(&files));
        for port in [other.port, open] {
            let (gave, origin) = read_from(&files, &[(at(port), key())]);
            assert!(gave == [0] && origin == 4, "{gave:?}, {origin}");
        }
        // (as the model's own place: the load stops, and says why)
        for (port, why) in [(server, older.as_str()), (other.port, "takes no proof of the key"), (open, "does not ask for the key")] {
            let e = Place::shared(format!("{}{}", at(port), share::PATH), &at(port), key()).list().unwrap_err().to_string();
            assert!(e.contains(why) && e.contains(&at(port)) && !e.contains(WEIGHTS_KEY), "{e}");
        }
        // three servers behind one address, each connection the next one's, as a Service of Kubernetes may have them; and a proxy that puts another name in the request's Host
        let front = || {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let at = at(l.local_addr().unwrap().port());
            (l, at)
        };
        let (l, one) = front();
        let pods = [0; 3].map(|_| share::tests::serving(&files, WEIGHTS_KEY, &[&one], 0));
        share::tests::between(l, pods.iter().map(|p| p.port).collect(), |q| q, |_, a| a);
        let (gave, origin) = read_from(&files, &[(one, key())]);
        assert!(gave[0] > 0 && origin == 0 && pods.iter().all(|p| p.gave() > 0), "{gave:?}, {origin}");
        let (l, named) = front();
        let inner = share::tests::serving(&files, WEIGHTS_KEY, &[&named], 0);
        let host = named.strip_prefix("http://").unwrap().to_string();
        share::tests::between(l, vec![inner.port], move |q| q.replacen(&format!("ost: {host}"), "ost: inner.test", 1), |_, a| a);
        let (gave, origin) = read_from(&files, &[(named, key())]);
        assert!(gave[0] > 0 && origin == 0 && inner.heard().to_ascii_lowercase().contains("host: inner.test"), "{gave:?}, {origin}");
        let mapped = share::tests::serving(&files, WEIGHTS_KEY, &["http://weights.test:9000"], 0);
        let head = |host: &str| format!("GET {}/config.json HTTP/1.1\r\nHost: {host}\r\n", share::PATH);
        let ask = |host: &str| {
            let number = share::tests::said(mapped.port, &format!("{}\r\n", head(host)));
            let number = number.split("number=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
            let auth = crate::weights_key::tests::proof_for(WEIGHTS_KEY, host, &number, "GET", &format!("{}/config.json", share::PATH), b"");
            share::tests::said(mapped.port, &format!("{}Authorization: {auth}\r\n\r\n", head(host)))
        };
        assert!(ask("weights.test:9000").starts_with("HTTP/1.1 200"));
        let no = ask("weights.test:9001");
        assert!(no.starts_with("HTTP/1.1 421") && no.contains("--weights-address http://weights.test:9000,http://weights.test:9001"), "{no}");
    }

    /// The model at `at`, a sharing server that is the model's own place, loaded whole: every tensor read.
    fn loaded_from(at: &str) -> Result<(), String> {
        let place = Place::shared(format!("{at}{}", share::PATH), at, Some(WEIGHTS_KEY.into()));
        let root = std::env::temp_dir().join(format!("glyd-loaded-{}-{}", std::process::id(), at.rsplit(':').next().unwrap()));
        let (small, weights) = place.list().map_err(|e| e.to_string())?;
        let dir = open_in(&root, place, "it", "one", small, weights, None).map_err(|e| e.what)?;
        let ck = safetensors::Checkpoint::open(&dir).map_err(|e| e.to_string())?;
        let read = ["a", "b", "c"].iter().try_for_each(|t| ck.read(t).map(|_| ()).map_err(|e| e.to_string()));
        let _ = std::fs::remove_dir_all(&root);
        read
    }

    /// A model whose own place is a server that shares it: nothing else says what its files are, so what comes is held to the server's proof, byte for byte, before anything is made of
    /// it. That holds for its small files and the list of its pieces; for its pieces where it has no list; and where it has one, the list holds the large ones.
    #[test]
    fn what_was_changed_on_the_way_is_not_taken() {
        let weights = "model-00002-of-00002.safetensors";
        let load = |files: &[(String, Vec<u8>)], name: &'static str, change: fn(Vec<u8>) -> Vec<u8>| {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let front = format!("http://{}", l.local_addr().unwrap());
            let real = share::tests::serving(files, WEIGHTS_KEY, &[&front], 0);
            // (what says how large a file is comes as it is: a byte of it)
            share::tests::between(l, vec![real.port], |q| q, move |q, a| if q.contains(name) && !q.contains("bytes=0-0") { change(a) } else { a });
            (loaded_from(&front), front)
        };
        let last = |mut a: Vec<u8>| {
            *a.last_mut().unwrap() ^= 1;
            a
        };
        let bare = |a: Vec<u8>| {
            let head = a.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
            let text = String::from_utf8_lossy(&a[..head]).replace("X-Glyd-Sha256", "X-Other");
            [text.as_bytes(), &a[head..]].concat()
        };
        let (listed, plain) = (pack_files(), model());
        for (files, name) in [(&listed, "no such file"), (&plain, "no such file")] {
            assert_eq!(load(files, name, last).0, Ok(()));
        }
        for (files, name) in [(&listed, "config.json"), (&listed, chunks::FILE), (&plain, "config.json"), (&plain, weights)] {
            let (got, front) = load(files, name, last);
            assert!(got.as_ref().is_err_and(|e| e.contains("changed on the way") && e.contains(&front)), "{name}: {got:?}");
            // (and the SHA-256 that it is held to cannot be left out)
            let (got, _) = load(files, name, bare);
            assert!(got.as_ref().is_err_and(|e| e.contains("does not prove the key")), "{name}: {got:?}");
        }
        let (got, _) = load(&listed, weights, last);
        assert!(got.as_ref().is_err_and(|e| e.contains("changed on the way") || e.contains("do not match the SHA-256")), "{got:?}");

        // a large piece of a model with a list comes without its SHA-256: it is taken by one that has the list alone
        let real = share::tests::serving(&listed, WEIGHTS_KEY, &[], 0);
        let at = format!("http://127.0.0.1:{}", real.port);
        let place = Place::shared(format!("{at}{}", share::PATH), &at, Some(WEIGHTS_KEY.into()));
        let mut out = vec![0u8; 2 << 20];
        let size = listed[3].1.len() as u64;
        let e = place.range(weights, size, 4096, &mut out).unwrap_err().to_string();
        assert!(e.contains("no list of its pieces") && out.iter().all(|&b| b == 0), "{e}");
        place.held_to_a_list();
        place.range(weights, size, 4096, &mut out).unwrap();
        assert!(out == listed[3].1[4096..4096 + out.len()]);
    }

    /// A web server that gives the files to anyone.
    fn old_open(files: &[(String, Vec<u8>)]) -> u16 {
        use std::io::Write;
        let all = files.to_vec();
        stranger(move |mut s, head| {
            let name = head.split(' ').nth(1).and_then(|p| p.rsplit('/').next()).unwrap_or("").to_string();
            let body = all.iter().find(|(n, _)| *n == name).map(|(_, b)| b.clone()).unwrap_or_default();
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(&body);
        })
        .0
    }

    /// Two servers that hold a pack, and a broker that names them: each gives pieces, under the key alone, and the pack's own place no piece of a tensor; one that
    /// gives other bytes, and one that is gone, are left, and the model is read whole; a model without a list of its pieces asks no server.
    #[test]
    fn a_pack_is_read_from_the_servers_that_hold_it() {
        let mut files = model();
        let bare = files.clone();
        let list = listed(&files).text().into_bytes();
        files.push((chunks::FILE.into(), list.clone()));
        let mut wrong = files.clone();
        let end = wrong[3].1.len() - 9;
        wrong[3].1[end] ^= 1;
        let weights = Listed { path: files[2].0.clone(), size: files[2].1.len() as u64 };
        let at = |port: u16| format!("http://127.0.0.1:{port}");
        let key = || Some(WEIGHTS_KEY.to_string());
        let one = share::tests::serving(&files, WEIGHTS_KEY, &[], 0);
        let two = share::tests::serving(&files, WEIGHTS_KEY, &[], 0);
        let bad = share::tests::serving(&wrong, WEIGHTS_KEY, &[], 0);
        let read = |peers: &[(u16, Option<String>)]| read_from(&files, &peers.iter().map(|(p, k)| (at(*p), k.clone())).collect::<Vec<_>>());
        let (gave, origin) = read(&[(one.port, key()), (two.port, key())]);
        assert!(gave.iter().all(|&n| n > 0) && origin == 0, "{gave:?}, {origin} from its own place");
        let heard = one.heard();
        let lines = |what: &str| heard.lines().filter(|l| l.to_ascii_lowercase().starts_with(what)).count();
        assert!(lines("get ") > 1 && lines("get ") == lines(&format!("get {}/", share::PATH)) && lines("range: ") == lines("get "), "{heard}");
        // (asked for its number once, then with a proof each time; the key is in none)
        assert!(
            lines("authorization: glyd-weights ") == lines("get ") - 1 && lines("authorization: ") == lines("get ") - 1 && !heard.contains(WEIGHTS_KEY),
            "{heard}"
        );
        // (one whose bytes are not the pack's, then one nobody answers at)
        let (gave, origin) = read(&[(bad.port, key())]);
        assert!(gave[0] > 0 && origin >= 1, "{gave:?}, {origin}");
        // (port 1: the system gives it to no server that asks for any port. One that was free a moment ago may be the next server's here, which then answers as the one that is gone)
        let gone = 1;
        let (gave, origin) = read(&[(gone, key()), (one.port, key())]);
        assert!(gave[0] == 0 && gave[1] > 0 && origin >= 1, "{gave:?}, {origin}");

        // the broker names those that hold this pack; one that has not the file, or does not answer, is not among them
        let broker = crate::broker::tests::started(Some(WEIGHTS_KEY));
        let pack: String = chunks::hash(&list).iter().map(|b| format!("{b:02x}")).collect();
        for port in [one.port, gone] {
            crate::broker::tests::tell(&broker, Some(WEIGHTS_KEY), &pack, &at(port));
        }
        let named = peers_of(&broker, Some(WEIGHTS_KEY), &list, &weights);
        assert_eq!(named.iter().map(|p| p.address.clone()).collect::<Vec<_>>(), [at(one.port)]);
        assert!(peers_of(&broker, Some(WEIGHTS_KEY), b"another's", &weights).is_empty() && peers_of(&at(gone), Some(WEIGHTS_KEY), &list, &weights).is_empty());
        let (origin, _, root) = hub::tests::mock_with(bare);
        let place = Place::of(&format!("http://localhost:{}/store", origin.port)).unwrap().unwrap();
        let (small, w) = place.list().unwrap();
        let dir = open_in(&root, place, "bare", "one", small, w, Some(&|list, one| peers_of(&broker, Some(WEIGHTS_KEY), list, one))).unwrap();
        assert!(opened(&dir).unwrap().peers.is_empty());
    }
}
