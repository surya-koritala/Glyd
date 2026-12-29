//! Weights that outlive the engine (#450, `glyd serve --keep-weights MINUTES`): a small process on the computer, the keeper, owns the GPU memory the model's
//! packed matrices are in, and an engine that is started again attaches to them (CUDA's memory shared between processes) in place of reading and packing the
//! model anew.
//!
//! One keeper a GPU and an account, started by the first server that asks for it and spoken to over a Unix socket of the account's own: a line of JSON each
//! way. It holds one model: the files' names, sizes and times, and the engine's own program, by which a changed model or another build starts over. An engine
//! says which matrices it will hold (`take`), copies each there and says so (`wrote`); once it has loaded (`keep`) what no one asked for is let go. A matrix an
//! engine left half written is never given to the next. With no engine for MINUTES the keeper ends, and the memory is free.
//!
//! What it cannot hold: a model in two of its forms at once, anything on Windows, macOS or an AMD GPU, and what is no packed matrix (small tensors, FP8 as
//! released, a hummingbird level): that is loaded as ever.

use crate::args::Args;
use crate::dev::{Buf, Gpu};
use crate::ffi::{Error, Result, Words};
use crate::ui::{Done, Refusal};
use crate::weights::{upload_packed, PackBuf, Packed};
use glyd_gpu::json::Value;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// `--keep-weights MINUTES`: how long the weights stay without an engine; None where it is not asked for.
pub fn asked(a: &Args) -> Done<Option<u64>> {
    let Some(m) = a.flag("keep-weights") else { return Ok(None) };
    let fix = "Give the minutes the weights stay on the GPU with no server that uses them, as --keep-weights 10";
    let n = m.parse::<u64>().ok().filter(|n| (1..=1440).contains(n)).ok_or_else(|| Refusal::new(format!("--keep-weights {m}: not 1 to 1440 minutes"), fix))?;
    if !crate::vendor::here().shares {
        return Err(Refusal::unsupported("--keep-weights needs Linux and an NVIDIA GPU: its driver shares GPU memory between processes there", ""));
    }
    if a.has("with") {
        return Err(Refusal::new("--keep-weights holds one model's weights, and --with serves two", "Leave out one of the two"));
    }
    Ok(Some(n))
}

#[cfg(not(target_os = "linux"))]
mod here {
    use super::*;

    pub fn room(_: &Args, _: &mut Gpu, _: &mut [Gpu]) -> Done<()> {
        Ok(())
    }
    pub fn open(_: &Args, _: &Path, _: &[i32]) -> Done<()> {
        Ok(())
    }
    pub fn done() -> Vec<String> {
        Vec::new()
    }
    pub fn has(_: &str) -> bool {
        false
    }
    pub(super) fn attach(_: &str) -> Result<Option<(Vec<Buf>, Value)>> {
        Ok(None)
    }
    pub(super) fn take(_: &str, _: &[usize], _: Value) -> Result<Option<Vec<Buf>>> {
        Ok(None)
    }
    pub(super) fn wrote(_: &str, _: u64) {}
    pub fn run(_: &Args) -> i32 {
        eprintln!("glyd: kept weights need Linux and an NVIDIA GPU");
        2
    }
    pub fn cmd(a: &Args) -> i32 {
        run(a)
    }
}

pub use here::{cmd, done, has, open, room, run};

/// The model whose weights are kept, by its directory: another one the process loads (a draft model) has tensors of the same names.
static MODEL: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The name `what` of the model in `dir` is kept by; empty, which nothing is, where that model's weights are not kept.
pub(crate) fn name(dir: &Path, what: impl FnOnce() -> String) -> String {
    let model = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if model.is_none() || dir.canonicalize().ok() != *model {
        return String::new();
    }
    let mut what = what();
    // (a matrix held at its GGUF file's own size is another pack than the decoded one)
    if !what.is_empty() && crate::gguf_held::of(dir).is_some() {
        what.push_str(" gguf");
    }
    // (a matrix held at its release's own size, FP4, is another pack than the decoded one)
    if !what.is_empty() && crate::fp4_held::of(dir).is_some() {
        what.push_str(" fp4");
    }
    // (a stack of experts by all its tensors' names is long)
    match what.len() {
        0..=200 => what,
        _ => crate::chunks::hash(what.as_bytes()).iter().map(|b| format!("{b:02x}")).collect(),
    }
}

/// The buffers and the words an engine kept `name` with, where the keeper has it.
pub(crate) fn get(name: &str) -> Result<Option<(Vec<Buf>, Vec<u64>)>> {
    let Some((bufs, meta)) = here::attach(name)? else { return Ok(None) };
    let words = meta.as_u64s().ok_or_else(|| Error(format!("{name}: the keeper has it with no words")))?;
    Ok(Some((bufs, words)))
}

/// `parts` in the keeper's memory by `name`, with the words the next engine needs to use them; None where there is no keeper, or it has no room.
pub(crate) fn put(name: &str, parts: &[&[u8]], words: &[u64]) -> Result<Option<Vec<Buf>>> {
    let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
    let Some(bufs) = here::take(name, &lens, Value::Array(words.iter().map(|&w| w.into()).collect()))? else { return Ok(None) };
    for (b, p) in bufs.iter().zip(parts) {
        b.write(0, p)?;
    }
    here::wrote(name, lens.iter().map(|&n| n as u64).sum());
    Ok(Some(bufs))
}

/// The pack `name`: the keeper's where it has it, else `make`'s, uploaded (into the keeper's memory where there is one, for the next engine).
pub(crate) fn pack(name: &str, make: impl FnOnce() -> Result<Packed>) -> Result<PackBuf> {
    match kept_pack(name)? {
        Some(p) => Ok(p),
        None => put_pack(name, make()?),
    }
}

/// The pack `name` as the keeper has it.
pub(crate) fn kept_pack(name: &str) -> Result<Option<PackBuf>> {
    let Some((bufs, w)) = get(name)? else { return Ok(None) };
    let other = || Error(format!("{name}: the keeper has another thing by that name"));
    let bufs: [Buf; 3] = bufs.try_into().map_err(|_| other())?;
    let w32: Vec<u32> = w.iter().skip(2).map(|&x| x as u32).collect();
    let words = match w32[..] {
        [a, b, c] => Words::Tiered { blocks: 0, block_base: 0, tiers: [a, b, c] },
        [a, b, c, d] => Words::Twelve { exc: 0, exc_base: 0, sym: [a, b, c, d] },
        _ => return Err(other()),
    };
    Ok(Some(PackBuf::of(bufs, words, w[0] as usize, w[1] as usize)))
}

/// `p` uploaded into the keeper's memory by its name, or into this process's own where there is no keeper.
pub(crate) fn put_pack(name: &str, p: Packed) -> Result<PackBuf> {
    let more: &[u32] = match &p.words {
        Words::Tiered { tiers, .. } => tiers,
        Words::Twelve { sym, .. } => sym,
    };
    let words: Vec<u64> = [p.rows as u64, p.cols as u64].into_iter().chain(more.iter().map(|&x| x as u64)).collect();
    let Some(bufs) = put(name, &[&p.data, &p.b1, &p.b2], &words)? else { return upload_packed(p) };
    bufs.iter().zip(&p.from).for_each(|(b, from)| crate::held::note(b, from));
    let bufs: [Buf; 3] = bufs.try_into().map_err(|_| Error(format!("{name}: the keeper gave other buffers")))?;
    Ok(PackBuf::of(bufs, p.words, p.rows, p.cols))
}

/// The keeper's own side: what it holds, by the names engines gave it. Its GPU is behind `Memory`, so that its rules are tested without one.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod store {
    use glyd_gpu::json::{self, Value};
    use std::collections::{HashMap, HashSet};
    use std::time::Instant;

    /// A chunk of GPU memory made and shared (its handle, in hexadecimal), and freed.
    pub trait Memory: Send {
        /// None: the GPU has no room for it.
        fn make(&mut self, bytes: u64) -> Option<(u64, String)>;
        fn free(&mut self, at: u64);
    }

    /// What a buffer's start is a multiple of.
    const ALIGN: u64 = 4096;
    /// A chunk is whole pages of what the driver allocates by: a buffer's own, with small ones in what it leaves.
    pub const PAGE: u64 = 2 << 20;

    struct Chunk {
        at: u64,
        bytes: u64,
        used: u64,
        handle: String,
    }

    struct Item {
        /// Each buffer: its chunk, where in it, how long.
        at: Vec<[u64; 3]>,
        meta: Value,
        /// The session that writes it; None once it is whole.
        by: Option<u64>,
    }

    pub struct Store {
        memory: Box<dyn Memory>,
        model: String,
        chunks: HashMap<u64, Chunk>,
        items: HashMap<String, Item>,
        next: u64,
        /// The engines that use the model now, and when the last one left.
        open: HashSet<u64>,
        pub left: Instant,
        pub ended: bool,
    }

    fn pair(k: &str, v: impl Into<Value>) -> (String, Value) {
        (k.to_string(), v.into())
    }

    fn no(why: &str) -> Value {
        Value::Object(vec![pair("error", why)])
    }

    impl Store {
        pub fn new(memory: Box<dyn Memory>) -> Store {
            Store {
                memory,
                model: String::new(),
                chunks: HashMap::new(),
                items: HashMap::new(),
                next: 0,
                open: HashSet::new(),
                left: Instant::now(),
                ended: false,
            }
        }

        /// Whether it has been without an engine for `wait`, or was asked to end.
        pub fn over_after(&self, wait: std::time::Duration) -> bool {
            self.ended || (self.open.is_empty() && self.left.elapsed() > wait)
        }

        /// Items gone, and the chunks nothing is in any more.
        fn trim(&mut self, stays: impl Fn(&str, &Item) -> bool) {
            self.items.retain(|n, i| stays(n, i));
            let used: HashSet<u64> = self.items.values().flat_map(|i| i.at.iter().map(|a| a[0])).collect();
            let gone: Vec<u64> = self.chunks.keys().copied().filter(|c| !used.contains(c)).collect();
            for c in gone.iter().filter_map(|c| self.chunks.remove(c)) {
                self.memory.free(c.at);
            }
        }

        fn chunk(&self, id: u64) -> Value {
            let c = &self.chunks[&id];
            Value::Array(vec![id.into(), c.handle.as_str().into(), c.bytes.into()])
        }

        /// Room for a buffer of `len` bytes: its chunk and its place there.
        fn place(&mut self, len: u64) -> Option<[u64; 3]> {
            let need = len.max(1).next_multiple_of(ALIGN);
            let id = match self.chunks.iter().find(|(_, c)| c.bytes - c.used >= need) {
                Some((id, _)) => *id,
                None => {
                    let bytes = need.next_multiple_of(PAGE);
                    let (at, handle) = self.memory.make(bytes)?;
                    self.next += 1;
                    self.chunks.insert(self.next, Chunk { at, bytes, used: 0, handle });
                    self.next
                }
            };
            let c = self.chunks.get_mut(&id)?;
            c.used += need;
            Some([id, c.used - need, len])
        }

        /// The answer to one line of session `who`.
        pub fn answer(&mut self, who: u64, line: &str) -> Value {
            let Ok(v) = json::parse(line) else { return no("not JSON") };
            let text = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
            let op = text("op");
            // (asked to end: not while an engine uses what it holds)
            if op == "stop" {
                self.ended = self.open.is_empty();
                return Value::Object(vec![("ended".to_string(), Value::Bool(self.ended))]);
            }
            if op == "held" {
                let bytes: u64 = self.chunks.values().map(|c| c.bytes).sum();
                return Value::Object(vec![pair("bytes", bytes), pair("engines", self.open.len() as u64)]);
            }
            if op == "open" {
                let model = text("model");
                if model != self.model && !self.open.is_empty() {
                    return no("another model's weights are in use");
                }
                let same = model == self.model;
                if self.open.is_empty() {
                    self.trim(|_, i| same && i.by.is_none());
                }
                self.model = model;
                self.open.insert(who);
                let items = self.items.iter().filter(|(_, i)| i.by.is_none()).map(|(n, i)| {
                    let at = i.at.iter().map(|a| Value::Array(a.iter().map(|&x| x.into()).collect())).collect();
                    Value::Array(vec![n.as_str().into(), Value::Array(at), i.meta.clone()])
                });
                let items = items.collect();
                let chunks = self.chunks.keys().map(|&c| self.chunk(c)).collect();
                return Value::Object(vec![pair("items", Value::Array(items)), pair("chunks", Value::Array(chunks))]);
            }
            if !self.open.contains(&who) {
                return no("no model is open");
            }
            let name = text("name");
            match op.as_str() {
                "take" => {
                    if self.items.contains_key(&name) {
                        return no("it is held");
                    }
                    let lens: Vec<u64> = v.get("bytes").and_then(Value::as_array).unwrap_or(&[]).iter().filter_map(Value::as_u64).collect();
                    let mut at = Vec::new();
                    for len in lens {
                        match self.place(len) {
                            Some(p) => at.push(p),
                            // (what was placed of it stays unused in its chunk until that goes)
                            None => return no("the GPU has no room for it"),
                        }
                    }
                    let mut of: Vec<u64> = at.iter().map(|a| a[0]).collect();
                    of.dedup();
                    let chunks = of.into_iter().map(|c| self.chunk(c)).collect();
                    let places = at.iter().map(|a| Value::Array(a.iter().map(|&x| x.into()).collect())).collect();
                    self.items.insert(name, Item { at, meta: v.get("meta").cloned().unwrap_or(Value::Null), by: Some(who) });
                    Value::Object(vec![pair("at", Value::Array(places)), pair("chunks", Value::Array(chunks))])
                }
                "wrote" => match self.items.get_mut(&name).filter(|i| i.by == Some(who)) {
                    Some(i) => {
                        i.by = None;
                        Value::Object(vec![("held".to_string(), Value::Bool(true))])
                    }
                    None => no("it was not being written"),
                },
                // (what this engine does not use is let go, where no other is there that may)
                "keep" => {
                    if self.open.len() == 1 {
                        let names: HashSet<String> =
                            v.get("names").and_then(Value::as_array).unwrap_or(&[]).iter().filter_map(|n| n.as_str().map(str::to_string)).collect();
                        self.trim(|n, _| names.contains(n));
                    }
                    Value::Object(vec![pair("held", self.items.len() as u64)])
                }
                _ => no("not an operation"),
            }
        }

        /// Session `who` is over: what it had not finished writing is no one's.
        pub fn over(&mut self, who: u64) {
            if self.open.remove(&who) {
                self.trim(|_, i| i.by != Some(who));
                self.left = Instant::now();
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod here {
    use super::store::{Memory, Store};
    use super::*;
    use crate::device::{CudaDevice as D, Device};
    use crate::ui::gb;
    use glyd_gpu::json;
    use sha2::{Digest, Sha256};
    use std::collections::{HashMap, HashSet};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::{Arc, MutexGuard, RwLock};
    use std::time::Duration;

    /// What a keeper's own context takes of its GPU.
    const CONTEXT: u64 = 256 << 20;
    /// The longest line either side reads: the items of a model, a few hundred bytes each.
    const LINE: u64 = 64 << 20;

    fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn say(s: &mut impl Write, v: &Value) -> std::io::Result<()> {
        let mut t = json::to_compact(v);
        t.push('\n');
        s.write_all(t.as_bytes())
    }

    /// A line of `r`: None at its end.
    fn line(r: &mut impl BufRead) -> Option<String> {
        let mut t = String::new();
        match r.take(LINE).read_line(&mut t) {
            Ok(n) if n > 0 && t.ends_with('\n') => Some(t),
            _ => None,
        }
    }

    /// The folder of the keepers' sockets, the account's own.
    fn folder() -> Result<PathBuf> {
        use std::os::unix::fs::DirBuilderExt;
        let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).filter(|d| d.is_dir()).map_or_else(crate::store::cache_root, |d| d.join("glyd"));
        let dir = dir.join("kept");
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
        Ok(dir)
    }

    /// The socket of the keeper of GPU `ordinal`: by the GPU's place on the bus, which no CUDA_VISIBLE_DEVICES changes.
    fn socket_of(ordinal: i32) -> Result<PathBuf> {
        let bus = crate::dev::pci_address(ordinal).ok_or_else(|| Error(format!("GPU {ordinal} says no address")))?;
        Ok(folder()?.join(format!("{}.sock", bus.replace(':', "-"))))
    }

    /// An item as the keeper lists it: its buffers' places and what the engine that made it wrote of it.
    struct Item {
        at: Vec<[u64; 3]>,
        meta: Value,
    }

    /// An engine's line to the keeper of one GPU.
    struct Session {
        line: Mutex<BufReader<UnixStream>>,
        pid: u64,
        minutes: u64,
        items: Mutex<HashMap<String, Item>>,
        /// The chunks by number: the handle, the bytes, and the address in each context of this process that has opened it.
        chunks: Mutex<HashMap<u64, (String, HashMap<usize, u64>)>>,
        used: Mutex<HashSet<String>>,
        /// Bytes that were there already, and bytes put there.
        had: Mutex<(u64, u64)>,
    }

    /// The sessions of this process, by GPU.
    static SESSIONS: RwLock<Vec<(i32, Arc<Session>)>> = RwLock::new(Vec::new());

    /// The session of the GPU whose context is current on this thread.
    fn session() -> Option<Arc<Session>> {
        let all = SESSIONS.read().unwrap_or_else(|e| e.into_inner());
        if all.is_empty() {
            return None;
        }
        let here = D::current_device().ok()?;
        all.iter().find(|(g, _)| D::device(*g).ok() == Some(here)).map(|(_, s)| s.clone())
    }

    /// `session` for a thing by `name`: what has none is not kept (`super::name`).
    fn named(name: &str) -> Option<Arc<Session>> {
        (!name.is_empty()).then(session).flatten()
    }

    fn numbers(v: &Value) -> Vec<u64> {
        v.as_array().unwrap_or(&[]).iter().filter_map(Value::as_u64).collect()
    }

    fn places(v: Option<&Value>) -> Vec<[u64; 3]> {
        v.and_then(Value::as_array).unwrap_or(&[]).iter().filter_map(|a| numbers(a).try_into().ok()).collect()
    }

    impl Session {
        /// A line to the keeper and its answer; its own refusal, or a line that is gone, as an error.
        fn ask(&self, v: Vec<(&str, Value)>) -> Result<Value> {
            one_line(&mut locked(&self.line), &Value::Object(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect()))
        }

        fn learn(&self, v: &Value) {
            let mut all = locked(&self.chunks);
            for c in v.get("chunks").and_then(Value::as_array).unwrap_or(&[]) {
                if let Some([id, handle, _]) = c.as_array().and_then(|c| <&[Value; 3]>::try_from(c).ok()) {
                    if let (Some(id), Some(h)) = (id.as_u64(), handle.as_str()) {
                        all.entry(id).or_insert_with(|| (h.to_string(), HashMap::new()));
                    }
                }
            }
        }

        /// The buffers at `at`, in the context current on this thread.
        fn buffers(&self, at: &[[u64; 3]]) -> Result<Vec<Buf>> {
            let ctx = D::current()? as usize;
            let mut all = locked(&self.chunks);
            let mut out = Vec::new();
            for &[id, off, len] in at {
                let (handle, open) = all.get_mut(&id).ok_or_else(|| Error("the keeper named a chunk it did not give".into()))?;
                let base = match open.get(&ctx) {
                    Some(p) => *p,
                    None => {
                        let p = (crate::vendor::here().ipc_open)(handle).map_err(|e| {
                            e.context("the driver does not give this server the GPU memory of the process that keeps the weights (in containers both need one): start it without --keep-weights")
                        })?;
                        open.insert(ctx, p);
                        p
                    }
                };
                // SAFETY: a range of a chunk of the keeper's, opened in this context for the process's life.
                out.push(unsafe { Buf::lent(base + off, len as usize)? });
            }
            Ok(out)
        }
    }

    /// A keeper as it answers: the line to it, its process, the bytes it holds, the engines that use them, and the minutes it waits for one.
    struct Found {
        line: BufReader<UnixStream>,
        pid: u64,
        bytes: u64,
        engines: u64,
        minutes: u64,
    }

    /// The keeper that listens at `at`; None: nobody does.
    fn found(at: &Path) -> Result<Option<Found>> {
        let Ok(s) = UnixStream::connect(at) else { return Ok(None) };
        s.set_read_timeout(Some(Duration::from_secs(60))).map_err(|e| Error(e.to_string()))?;
        let mut line_to = BufReader::new(s);
        let v = one_line(&mut line_to, &Value::Object(vec![("op".into(), "held".into())]))?;
        let n = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
        Ok(Some(Found { pid: n("pid"), bytes: n("bytes"), engines: n("engines"), minutes: n("minutes"), line: line_to }))
    }

    /// `v` said to a keeper, and its answer; its own refusal, or a line that is gone, as an error.
    fn one_line(l: &mut BufReader<UnixStream>, v: &Value) -> Result<Value> {
        say(l.get_mut(), v).map_err(|e| Error(format!("the keeper of the weights: {e}")))?;
        let t = line(l).ok_or_else(|| Error("the keeper of the weights is gone".into()))?;
        let v = json::parse(&t).map_err(|e| Error(format!("the keeper of the weights: {e}")))?;
        match v.get("error").and_then(Value::as_str) {
            Some(e) => Err(Error(e.to_string())),
            None => Ok(v),
        }
    }

    /// The keeper of GPU `ordinal`, started where there is none.
    fn keeper(ordinal: i32, minutes: u64) -> Result<Found> {
        let at = socket_of(ordinal)?;
        if let Some(f) = found(&at)? {
            return Ok(f);
        }
        let why = start(ordinal, minutes, &at)?;
        found(&at)?.ok_or_else(|| Error(format!("the keeper of the weights did not start: {why}")))
    }

    /// A keeper started for GPU `ordinal`, as a process of its own that no Ctrl-C of this terminal reaches: what it says once it listens, or why it does not.
    fn start(ordinal: i32, minutes: u64, at: &Path) -> Result<String> {
        use std::os::unix::process::CommandExt;
        use std::process::{Command, Stdio};
        let exe = std::env::current_exe().map_err(|e| Error(e.to_string()))?;
        let mut c = Command::new(exe);
        c.args(["weightkeeper", &ordinal.to_string(), &minutes.to_string()]).arg(at).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        // (the folder it was started in is not held by it, and no key of the server's is in its environment: what finds the GPU and its driver is all it gets)
        let needs =
            |k: &std::ffi::OsStr| k.to_str().is_some_and(|k| ["CUDA_", "NVIDIA_", "LD_"].iter().any(|p| k.starts_with(p)) || k == "HOME" || k == "PATH");
        c.current_dir("/").process_group(0).env_clear().envs(std::env::vars_os().filter(|(k, _)| needs(k)));
        let mut child = c.spawn().map_err(|e| Error(format!("the keeper of the weights: {e}")))?;
        let mut said = String::new();
        if let Some(out) = child.stdout.take() {
            let _ = BufReader::new(out).take(4096).read_line(&mut said);
        }
        // (waited for, so that one that ends before this process leaves nothing of itself)
        let _ = std::thread::Builder::new().spawn(move || child.wait());
        Ok(said.trim().to_string())
    }

    /// `--keep-weights`, before the plan: what a keeper holds on a GPU that no engine uses counts as free (it is this model's, which is not loaded again, or it is
    /// let go before this one is loaded), and where there is none, what the keeper itself will take does not.
    pub fn room(a: &Args, gpu: &mut Gpu, all: &mut [Gpu]) -> Done<()> {
        if asked(a)?.is_none() {
            return Ok(());
        }
        for g in all.iter_mut() {
            let there = socket_of(g.ordinal).and_then(|at| found(&at)).map_err(|e| not_kept(g.ordinal, &e))?;
            g.free = there.map_or(g.free.saturating_sub(CONTEXT), |f| g.free + if f.engines == 0 { f.bytes } else { 0 });
        }
        if let Some(g) = all.iter().find(|g| g.ordinal == gpu.ordinal) {
            gpu.free = g.free;
        }
        Ok(())
    }

    fn not_kept(g: i32, e: &Error) -> Refusal {
        Refusal::unsupported(
            format!("--keep-weights: GPU {g}: {}", e.msg),
            "Start it without --keep-weights: the weights are then this server's own and go with it. `glyd keeper` shows what is kept, `glyd keeper stop` lets it go",
        )
    }

    /// What names a model's matrices as this program makes them: its files by name, size and time, and the program's own.
    fn identity(dir: &Path) -> Result<String> {
        use std::os::unix::fs::MetadataExt;
        let io = |e: std::io::Error| Error(format!("{}: {e}", dir.display()));
        let mut h = Sha256::new();
        let dir = dir.canonicalize().map_err(io)?;
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).map_err(io)?.flatten().map(|e| e.path()).collect();
        files.sort();
        files.push(std::env::current_exe().map_err(io)?);
        h.update(dir.as_os_str().as_encoded_bytes());
        // (weights that are read from elsewhere are no files here: what their place says of them)
        if let Some(from) = crate::stream::version(&dir) {
            h.update(from.ok_or_else(|| {
                Error(format!("its weights are read from a place with no {}, so changed ones could not be told from those kept", crate::chunks::FILE))
            })?);
        }
        for f in files {
            let Ok(m) = f.metadata() else { continue };
            h.update(format!("\n{}\t{}\t{}.{}", f.display(), m.len(), m.mtime(), m.mtime_nsec()));
        }
        Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }

    /// The model in `dir` is about to load on the GPUs `on`: the keeper of each is there from here on, and says what it has of the model.
    pub fn open(a: &Args, dir: &Path, on: &[i32]) -> Done<()> {
        let Some(minutes) = asked(a)? else { return Ok(()) };
        let one = |g: i32| -> Result<Session> {
            let f = keeper(g, minutes)?;
            let s = Session {
                line: Mutex::new(f.line),
                pid: f.pid,
                minutes,
                items: Mutex::default(),
                chunks: Mutex::default(),
                used: Mutex::default(),
                had: Mutex::default(),
            };
            let v = s.ask(vec![("op", "open".into()), ("model", identity(dir)?.as_str().into()), ("minutes", minutes.into())])?;
            s.learn(&v);
            let mut items = locked(&s.items);
            for i in v.get("items").and_then(Value::as_array).unwrap_or(&[]) {
                if let Some([name, at, meta]) = i.as_array().and_then(|i| <&[Value; 3]>::try_from(i).ok()) {
                    items.insert(name.as_str().unwrap_or("").to_string(), Item { at: places(Some(at)), meta: meta.clone() });
                }
            }
            drop(items);
            Ok(s)
        };
        let mut all = Vec::new();
        for &g in on {
            all.push((g, Arc::new(one(g).map_err(|e| not_kept(g, &e))?)));
        }
        *SESSIONS.write().unwrap_or_else(|e| e.into_inner()) = all;
        *locked(&MODEL) = dir.canonicalize().ok();
        Ok(())
    }

    /// Whether the keeper of this thread's GPU has `name`.
    pub fn has(name: &str) -> bool {
        named(name).is_some_and(|s| locked(&s.items).contains_key(name))
    }

    pub(super) fn attach(name: &str) -> Result<Option<(Vec<Buf>, Value)>> {
        let Some(s) = named(name) else { return Ok(None) };
        let items = locked(&s.items);
        let Some(i) = items.get(name) else { return Ok(None) };
        let bufs = s.buffers(&i.at)?;
        if locked(&s.used).insert(name.to_string()) {
            locked(&s.had).0 += i.at.iter().map(|a| a[2]).sum::<u64>();
        }
        Ok(Some((bufs, i.meta.clone())))
    }

    /// Buffers of `lens` bytes in the keeper's memory for `name`; None where this process's own are to be used (no keeper, or it has no room, or has it being written).
    pub(super) fn take(name: &str, lens: &[usize], meta: Value) -> Result<Option<Vec<Buf>>> {
        let Some(s) = named(name) else { return Ok(None) };
        let lens: Vec<Value> = lens.iter().map(|&n| (n as u64).into()).collect();
        let Ok(v) = s.ask(vec![("op", "take".into()), ("name", name.into()), ("bytes", Value::Array(lens)), ("meta", meta)]) else { return Ok(None) };
        s.learn(&v);
        s.buffers(&places(v.get("at"))).map(Some)
    }

    /// What `take` gave for `name`, `bytes` of it, is written.
    pub(super) fn wrote(name: &str, bytes: u64) {
        let Some(s) = named(name) else { return };
        // (written means on the GPU: the copies are waited for, `Buf::write`)
        if s.ask(vec![("op", "wrote".into()), ("name", name.into())]).is_ok() {
            locked(&s.used).insert(name.to_string());
            locked(&s.had).1 += bytes;
        }
    }

    /// The model is loaded: the keepers let go what it did not use. The lines that say what is kept.
    pub fn done() -> Vec<String> {
        let all = SESSIONS.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for (g, s) in all.iter() {
            let names: Vec<Value> = locked(&s.used).iter().map(|n| n.as_str().into()).collect();
            let (had, put) = *locked(&s.had);
            if let Err(e) = s.ask(vec![("op", "keep".into()), ("names", Value::Array(names))]) {
                out.push(format!("The weights on GPU {g} are not kept for the next start: {}.", e.msg));
                continue;
            }
            out.push(format!(
                "Its packed weights on GPU {g} are kept by process {}: {} of {} were there already; they stay {} minutes after this server ends.",
                s.pid,
                gb(had),
                gb(had + put),
                s.minutes
            ));
        }
        out
    }

    /// The keeper's GPU memory: chunks of its own, each shared by a handle.
    struct Chunks;

    impl Memory for Chunks {
        fn make(&mut self, bytes: u64) -> Option<(u64, String)> {
            let at = D::alloc(bytes as usize).ok()?;
            match (crate::vendor::here().ipc_handle)(at) {
                Ok(h) => Some((at, h)),
                Err(_) => {
                    self.free(at);
                    None
                }
            }
        }

        fn free(&mut self, at: u64) {
            // SAFETY: a chunk this process allocated (`make`), let go once; no engine has the model open (`Store::trim`'s callers).
            let _ = unsafe { D::free(at) };
        }
    }

    /// One engine's connection, `who`, on a thread of its own: its lines answered until it ends.
    fn session_of(s: UnixStream, who: u64, store: &Mutex<Store>, minutes: &Mutex<u64>) {
        let mut r = BufReader::new(s);
        while let Some(t) = line(&mut r) {
            if let Some(m) = json::parse(&t).ok().and_then(|t| t.get("minutes").and_then(Value::as_u64)) {
                *locked(minutes) = m;
            }
            let mut v = locked(store).answer(who, &t);
            if let Value::Object(o) = &mut v {
                o.push(("pid".into(), (std::process::id() as u64).into()));
                o.push(("minutes".into(), (*locked(minutes)).into()));
            }
            if say(r.get_mut(), &v).is_err() {
                break;
            }
        }
        locked(store).over(who);
    }

    /// What the server that started this process had open, closed here: a file, a lock or a terminal of it, or of what started it in its turn, would stay held
    /// for as long as the weights do.
    fn close_what_was_handed_down() {
        let names = std::fs::read_dir("/proc/self/fd").into_iter().flatten().flatten().map(|e| e.file_name());
        let open: Vec<i32> = names.filter_map(|n| n.to_str()?.parse().ok()).filter(|&n| n > 2).collect();
        for n in open {
            // SAFETY: this process has opened nothing of its own yet (`run`'s first call), and the listing above is closed with its iterator.
            unsafe { libc::close(n) };
        }
    }

    /// `glyd weightkeeper ORDINAL MINUTES SOCKET`: the keeper, as `start` runs it. It says one line, `ready` or why not, and nothing after.
    pub fn run(a: &Args) -> i32 {
        close_what_was_handed_down();
        let run = || -> std::result::Result<(), String> {
            let word = |k: usize| a.pos.get(k).ok_or("glyd serve --keep-weights starts it".to_string());
            let ordinal: i32 = word(1)?.parse().map_err(|_| "no GPU's number")?;
            let minutes = Mutex::new(word(2)?.parse::<u64>().map_err(|_| "no minutes")?);
            let (l, at) = crate::server::unix::bind(Path::new(word(3)?))?;
            crate::server::unix::remove_at_exit(&at);
            let ctx = D::device(ordinal).and_then(D::primary_ctx).map_err(|e| e.msg)? as usize;
            // SAFETY: the context just retained, for the process's life.
            let current = || unsafe { D::set_current(ctx as *mut std::ffi::c_void) };
            current().map_err(|e| e.msg)?;
            // (a driver that shares no memory is said now, and not at the first matrix)
            Chunks.make(super::store::PAGE).map(|(at, _)| Chunks.free(at)).ok_or("this driver shares no GPU memory between processes")?;
            l.set_nonblocking(true).map_err(|e| e.to_string())?;
            println!("ready");
            let store = Mutex::new(Store::new(Box::new(Chunks)));
            std::thread::scope(|all| {
                let mut who = 0u64;
                loop {
                    match l.accept() {
                        Ok((s, _)) => {
                            who += 1;
                            let (store, minutes) = (&store, &minutes);
                            let _ = s.set_nonblocking(false);
                            all.spawn(move || {
                                let _ = current();
                                session_of(s, who, store, minutes);
                            });
                        }
                        Err(_) => std::thread::sleep(Duration::from_millis(100)),
                    }
                    if locked(&store).over_after(Duration::from_secs(60 * *locked(&minutes))) {
                        crate::server::unix::remove_ours();
                        // (with the process its GPU memory goes: a line somebody holds open is not waited for)
                        std::process::exit(0);
                    }
                }
            })
        };
        match run() {
            Ok(()) => 0,
            Err(e) => {
                println!("{e}");
                1
            }
        }
    }

    /// `glyd keeper [stop]`: what is kept on each GPU, or let go.
    pub fn cmd(a: &Args) -> i32 {
        let stop = match a.pos.get(1).map(String::as_str) {
            None => false,
            Some("stop") => true,
            Some(w) => {
                eprintln!("glyd keeper {w}: not a command of it (glyd keeper, glyd keeper stop)");
                return 2;
            }
        };
        let list = || -> Result<bool> {
            let mut all: Vec<PathBuf> = std::fs::read_dir(folder()?).into_iter().flatten().flatten().map(|e| e.path()).collect();
            all.retain(|p| p.extension().is_some_and(|x| x == "sock"));
            all.sort();
            let (mut none, mut good) = (true, true);
            for at in all {
                let Some(mut f) = found(&at)? else { continue };
                none = false;
                let gpu = at.file_stem().unwrap_or_default().to_string_lossy().to_string();
                let use_of = match f.engines {
                    0 => format!("no server uses them, and they go after {} minutes without one", f.minutes),
                    1 => "one server uses them".to_string(),
                    n => format!("{n} servers use them"),
                };
                println!("GPU {gpu}: {} of weights kept by process {}; {use_of}.", gb(f.bytes), f.pid);
                if stop {
                    let ended = one_line(&mut f.line, &Value::Object(vec![("op".into(), "stop".into())]))?.get("ended").and_then(Value::as_bool);
                    good &= ended == Some(true);
                    println!("{}", if ended == Some(true) { "  Let go." } else { "  Not let go: stop the server first." });
                }
            }
            if none {
                println!("No weights are kept (glyd serve MODEL --keep-weights MINUTES keeps them).");
            }
            Ok(good)
        };
        match list() {
            Ok(true) => 0,
            Ok(false) => 1,
            Err(e) => {
                eprintln!("glyd keeper: {}", e.msg);
                1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::store::{Memory, Store, PAGE};
    use glyd_gpu::json::Value;
    use std::sync::{Arc, Mutex};

    /// A GPU of so many bytes: what is made on it and not freed.
    struct Made(u64, Arc<Mutex<Vec<(u64, u64)>>>, u64);

    impl Memory for Made {
        fn make(&mut self, bytes: u64) -> Option<(u64, String)> {
            let mut all = self.1.lock().unwrap();
            if all.iter().map(|x| x.1).sum::<u64>() + bytes > self.0 {
                return None;
            }
            self.2 += 1;
            all.push((self.2, bytes));
            Some((self.2, format!("h{}", self.2)))
        }
        fn free(&mut self, at: u64) {
            let mut all = self.1.lock().unwrap();
            let before = all.len();
            all.retain(|x| x.0 != at);
            assert_eq!(all.len() + 1, before, "chunk {at} freed twice, or never made");
        }
    }

    fn names(v: &Value) -> Vec<String> {
        let mut n: Vec<String> = v.get("items").and_then(Value::as_array).unwrap().iter().map(|i| i.as_array().unwrap()[0].as_str().unwrap().into()).collect();
        n.sort();
        n
    }

    /// An engine's matrices are the next one's, whole ones alone; another model, or a load that used fewer, lets the rest go; and nothing is freed under an engine.
    #[test]
    fn a_keeper_gives_the_next_engine_what_the_last_one_finished() {
        let made = Arc::new(Mutex::new(Vec::new()));
        let mut s = Store::new(Box::new(Made(8 * PAGE, made.clone(), 0)));
        let held = || made.lock().unwrap().iter().map(|x: &(u64, u64)| x.1).sum::<u64>() / PAGE;
        let take = |n: &str, b: u64| format!(r#"{{"op":"take","name":"{n}","bytes":[{b},8,0],"meta":[7,8]}}"#);
        let wrote = |n: &str| format!(r#"{{"op":"wrote","name":"{n}"}}"#);
        let open = |m: &str| format!(r#"{{"op":"open","model":"{m}"}}"#);
        let refused = |v: Value| v.get("error").is_some();
        let long = std::time::Duration::from_secs(3600);
        assert!(refused(s.answer(1, &take("a", 10))), "no model is open");
        assert!(names(&s.answer(1, &open("m"))).is_empty());
        // (small buffers go where a large one left room: 1 page, then 3 for the second, with the third's in what they leave)
        for (n, b, pages) in [("a", 1000, 1), ("b", 2 * PAGE + 1, 4), ("c", 5000, 4)] {
            let v = s.answer(1, &take(n, b));
            assert_eq!((v.get("at").and_then(Value::as_array).unwrap().len(), held()), (3, pages), "{n}");
        }
        assert!(refused(s.answer(1, &take("a", 10))), "it is held");
        assert!(refused(s.answer(1, &take("big", 9 * PAGE))), "no room");
        s.answer(1, &wrote("a"));
        s.answer(1, &wrote("b"));
        assert!(refused(s.answer(2, &wrote("c"))));
        // (another model's engine is told no while this one runs, and so is one that would end the keeper)
        assert!(refused(s.answer(2, &open("other"))));
        s.answer(2, r#"{"op":"stop"}"#);
        assert!(!s.over_after(std::time::Duration::ZERO));
        s.over(1);

        let v = s.answer(3, &open("m"));
        assert_eq!(names(&v), ["a", "b"], "c was never finished");
        let items = v.get("items").and_then(Value::as_array).unwrap();
        assert_eq!(items[0].as_array().unwrap()[2].as_u64s(), Some(vec![7, 8]));
        // two buffers of one chunk do not meet
        let mut at: Vec<(u64, u64, u64)> =
            items.iter().flat_map(|i| i.as_array().unwrap()[1].as_array().unwrap()).map(|a| a.as_u64s().unwrap()).map(|a| (a[0], a[1], a[1] + a[2])).collect();
        at.sort_unstable();
        assert!(at.windows(2).all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1), "{at:?}");

        // (an engine that shares it: nothing goes until it is alone)
        s.answer(4, &open("m"));
        s.answer(3, r#"{"op":"keep","names":["a"]}"#);
        assert_eq!(held(), 4);
        s.over(4);
        s.answer(3, r#"{"op":"keep","names":["a"]}"#);
        assert_eq!(held(), 1);
        s.over(3);
        assert!(!s.over_after(long));
        assert!(names(&s.answer(5, &open("other"))).is_empty());
        assert_eq!(held(), 0);
        assert!(refused(s.answer(5, "x")) && refused(s.answer(5, r#"{"op":"what"}"#)));
        s.over(5);
        s.answer(6, r#"{"op":"stop"}"#);
        assert!(s.over_after(long));
    }
}
