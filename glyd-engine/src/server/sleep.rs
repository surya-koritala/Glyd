//! A server's sleep (#451): its GPU memory given back while nobody asks, and the model there again for the next request, the server listening all the while.
//!
//! Two levels. `CACHE`: the KV cache's pools go (`sched::Sched::rest`), the weights stay on the GPU; it wakes in the time the pools take to be made.
//! `WEIGHTS`: the engine goes whole, weights and all, and its weight files are held in the computer's memory (`os::HeldFile`, compressed as they are on
//! the disk), so that it loads again from there. At both, the blocks of the conversations kept go to the host tier of KV pages first, where it is on: a
//! conversation that comes back after a wake goes on from them as it would have before.
//!
//! It sleeps when it is asked (`POST /v1/glyd/sleep`; vLLM's `/sleep`, SGLang's `/release_memory_occupation`) or once it has been idle for
//! `--sleep-idle-seconds` (llama.cpp's flag), never while a sequence runs or waits: what runs ends first (or is cancelled, `mode=abort`). It wakes when it
//! is asked (`/v1/glyd/wake`, `/wake_up`, `/resume_memory_occupation`) or at the next request that needs the engine; the requests that ask how the server
//! stands (`/health`, `/ready`, `/metrics`, `/v1/models`, `/props`, `/v1/glyd/info`) neither wake it nor count as use. A wake that finds the GPU's memory
//! taken by another program leaves it asleep, and the request that asked is answered 503 with `Retry-After`.
//!
//! The routes that put it to sleep or wake it are the account's own, as the KV files' are: this computer's own address and the account's secret in
//! X-Glyd-Auth (`dispatch` checks it).

use super::{error_body, json_body, respond_with, retry_headers, Conn, Job, Req, Shared};
use crate::ffi::{Error, Kind};
use glyd_gpu::json::Value;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The levels: the KV cache given back, or the weights with it.
pub const CACHE: u8 = 1;
pub const WEIGHTS: u8 = 2;

/// The paths that put the server to sleep, and those that wake it: Glyd's own, vLLM's and SGLang's.
pub(super) const SLEEP_PATHS: [&str; 4] = ["/v1/glyd/sleep", "/sleep", "/release_memory_occupation", "/release_kv_cache_memory"];
pub(super) const WAKE_PATHS: [&str; 3] = ["/v1/glyd/wake", "/wake_up", "/resume_memory_occupation"];
/// Whether it sleeps, as vLLM's clients ask.
pub(super) const ASLEEP_PATH: &str = "/is_sleeping";

/// How a served model's sleep stands (`Context::rest`): the engine's thread writes it, the status routes read it.
#[derive(Default)]
pub struct Rest {
    now: Mutex<Now>,
    /// After how long with nothing to run it sleeps by itself, and at which level (`--sleep-idle-seconds`, `--sleep-level`); unset: when it is asked.
    pub idle: OnceLock<(Duration, u8)>,
    /// Why this server does not take its weights off the GPU, where it does not (`WEIGHTS` is refused with it, 409). Unset: it does.
    pub weights_stay: OnceLock<String>,
    /// The directory the model's weight files were loaded from, which a server asleep at `WEIGHTS` holds in memory.
    pub dir: Dir,
    sleeps: AtomicU64,
    wakes: AtomicU64,
}

/// The directory a served model was loaded from: another once its weights were replaced (`super::weights`).
#[derive(Default)]
pub struct Dir(Mutex<Option<std::path::PathBuf>>);

impl Dir {
    pub fn set(&self, dir: std::path::PathBuf) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir);
    }

    pub fn get(&self) -> Option<std::path::PathBuf> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// A server's sleep as it is now.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Now {
    /// 0: awake.
    pub level: u8,
    /// When it fell asleep (`monitor::clock`).
    pub since: f64,
    /// The bytes of GPU memory it gave back, and of the computer's memory that hold its weight files.
    pub given: u64,
    pub held: u64,
    /// How long its last wake took, in seconds, and why the last one asked did not end awake.
    pub woke_in: Option<f64>,
    pub failed: Option<String>,
}

impl Rest {
    fn lock(&self) -> std::sync::MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn now(&self) -> Now {
        self.lock().clone()
    }

    /// (the times it fell asleep, the times it woke)
    pub fn counts(&self) -> (u64, u64) {
        (self.sleeps.load(Relaxed), self.wakes.load(Relaxed))
    }

    /// It fell asleep at `level` (or deeper than it was), `given` bytes of GPU memory given back beside what it gave before.
    pub fn asleep(&self, level: u8, given: u64, held: u64) {
        let mut n = self.lock();
        if n.level == 0 {
            self.sleeps.fetch_add(1, Relaxed);
            (n.since, n.given) = (crate::monitor::clock(), 0);
        }
        (n.level, n.given, n.held, n.failed) = (level, n.given + given, held, None);
    }

    /// It is awake again, after `took`.
    pub fn awake(&self, took: Duration) {
        self.wakes.fetch_add(1, Relaxed);
        *self.lock() = Now { woke_in: Some(took.as_secs_f64()), ..Now::default() };
    }

    /// A wake did not end awake: `why`.
    pub fn failed(&self, why: &str) {
        self.lock().failed = Some(why.to_string());
    }

    /// As `/v1/glyd/info`, and the answers of the sleep routes, say it.
    pub fn json(&self) -> Value {
        let (n, (sleeps, wakes)) = (self.now(), self.counts());
        let num = |on: bool, v: u64| if on { Value::from(v) } else { Value::Null };
        super::tools::obj(vec![
            ("is_sleeping", Value::Bool(n.level > 0)),
            ("level", Value::from(u64::from(n.level))),
            ("seconds", if n.level > 0 { super::float((crate::monitor::clock() - n.since).max(0.0) as f32) } else { Value::Null }),
            ("gpu_bytes_given_back", num(n.level > 0, n.given)),
            ("host_bytes_held", num(n.level > 0, n.held)),
            ("sleeps", Value::from(sleeps)),
            ("wakes", Value::from(wakes)),
            ("last_wake_seconds", n.woke_in.map_or(Value::Null, |s| super::float(s as f32))),
            ("last_wake_failed", n.failed.map_or(Value::Null, |w| Value::from(w.as_str()))),
            (
                "after_idle",
                self.idle
                    .get()
                    .map_or(Value::Null, |(t, l)| super::tools::obj(vec![("seconds", Value::from(t.as_secs())), ("level", Value::from(u64::from(*l)))])),
            ),
        ])
    }
}

/// The answer to one who asked for a sleep or a wake: once it is so, or why it is not.
pub type Answer = Sender<Result<(), (u16, String)>>;

/// What the engine's thread is asked.
pub enum SleepJob {
    Sleep { level: u8, out: Answer },
    Wake { out: Answer },
}

/// How the engine's thread left its work (`server::work_until`).
pub enum Left {
    /// The server stops (or its device was lost): nothing more is served.
    Stopped,
    /// It sleeps at `WEIGHTS`: the caller lets the engine go. `kept`: the blocks of the conversations kept (`Sched::hand_over`); `jobs`: what came meanwhile
    /// and needs an engine, for the next one; `out`: who asked.
    Asleep { kept: Option<crate::kv_host::HostPages>, jobs: Vec<Job>, out: Option<Answer> },
    /// Other weights are to be loaded in place of the served ones (`super::weights`): the caller lets the engine go, and nothing it held is kept.
    Replaced { load: super::weights::Load, jobs: Vec<Job> },
}

/// `job`, which needs an engine there is none for, answered so: 503 with `why` (a request's `Retry-After` is `retry_headers`').
pub fn refuse(job: Job, why: &str) {
    let busy = || Error::of(Kind::Busy, why);
    match job {
        Job::Seq(sub) | Job::Direct(sub) | Job::Afar(sub, _) => drop(sub.out.send(crate::sched::Ev::End(Err(busy())))),
        Job::Embed(e) => drop(e.out.send(Err(busy()))),
        Job::Look { out, .. } => drop(out.send(Err(busy()))),
        Job::Kv(super::kvfile::KvJob::Save { out, .. }) => drop(out.send(Err(busy()))),
        Job::Kv(super::kvfile::KvJob::Restore { out, .. }) => drop(out.send(Err((503, why.to_string())))),
        Job::Kv(super::kvfile::KvJob::Read { out, .. }) => drop(out.send(Err(busy()))),
        Job::Kv(super::kvfile::KvJob::Reserve { out, .. }) => drop(out.send(Err(why.to_string()))),
        Job::Kv(super::kvfile::KvJob::Fill { out, .. }) => drop(out.send(Err(why.to_string()))),
        Job::Kv(super::kvfile::KvJob::Handed { sub, .. }) => drop(sub.out.send(crate::sched::Ev::End(Err(busy())))),
        Job::Kv(super::kvfile::KvJob::Release { .. }) => {}
        Job::Lora(super::adapters::LoraJob::Load { out, .. }) => drop(out.send(Err(why.to_string()))),
        Job::Lora(super::adapters::LoraJob::Users { out, .. }) => drop(out.send(0)),
        Job::Lora(super::adapters::LoraJob::LetGo { out, .. }) => drop(out.send(Vec::new())),
        Job::Sleep(SleepJob::Sleep { out, .. } | SleepJob::Wake { out }) => drop(out.send(Err((503, why.to_string())))),
        Job::Weights(j) => j.refuse(503, why),
        // (the connections' own jobs are their threads', and the rest ask for nothing)
        Job::Http { .. } | Job::Messages { .. } | Job::Api { .. } | Job::Term { .. } | Job::Leave | Job::Stop => {}
    }
}

/// While the engine is gone: the queue read until something needs one. The requests' threads start as they do while it runs (they read, tokenize and refuse
/// without it), so what wakes it is a sequence, an embedding or another job of the engine's, kept in `jobs` for the next engine, or a word to wake, whose
/// sender is given. None: the server stops.
pub fn until_wanted(shared: &Arc<Shared>, rx: &Receiver<Job>, tx: &Sender<Job>, jobs: &mut Vec<Job>) -> Option<Option<Answer>> {
    if !jobs.is_empty() {
        return Some(None);
    }
    loop {
        match rx.recv() {
            Err(_) | Ok(Job::Stop) => return None,
            Ok(Job::Leave) => {}
            Ok(job @ (Job::Http { .. } | Job::Messages { .. } | Job::Api { .. } | Job::Term { .. })) => super::detach(job, shared, tx),
            Ok(Job::Sleep(SleepJob::Sleep { out, .. })) => drop(out.send(Ok(()))),
            Ok(Job::Sleep(SleepJob::Wake { out })) => return Some(Some(out)),
            Ok(job) => {
                jobs.push(job);
                return Some(None);
            }
        }
    }
}

/// The weight files in `dir` (those of 1 MiB or more, links followed) held in the computer's memory, where it has the room for them and `KEEP_FREE` besides:
/// the files and their bytes. None are held where it has not, or where one cannot be: the model is then read from the disk when it wakes.
pub fn hold(dir: &std::path::Path) -> (Vec<crate::os::HeldFile>, u64) {
    let files = crate::service::weights_in(dir);
    let bytes: u64 = files.iter().map(|f| f.1).sum();
    if !fits(bytes, crate::offload::host_memory()) {
        return (Vec::new(), 0);
    }
    let held: Vec<_> = files.iter().map_while(|(p, _)| crate::os::hold_file(p).ok()).collect();
    if held.len() == files.len() {
        (held, bytes)
    } else {
        (Vec::new(), 0)
    }
}

/// The computer's memory left free beside a sleeping server's weight files.
const KEEP_FREE: u64 = 2 << 30;

/// Whether `bytes` of weight files are held in memory with `free` bytes of it free (None: the system does not say, and they are not).
fn fits(bytes: u64, free: Option<u64>) -> bool {
    bytes > 0 && free.is_some_and(|f| f >= bytes.saturating_add(KEEP_FREE))
}

/// The level and the way a sleep is asked for. The level: `level` of the query or the body, 1 or 2 (2 where none is said). vLLM's `/sleep` and SGLang's
/// `/release_memory_occupation` mean the weights too at every level they have: either is `WEIGHTS`, and nothing is lost by it (vLLM's level 2 forgets the
/// weights, which here are the model's files); SGLang's `tags` that name the KV cache alone, and vLLM's `/release_kv_cache_memory`, are `CACHE`. The way,
/// `mode` (vLLM's): `wait`, what runs ends first; `abort`, it is cancelled. Err: what is not taken, in words.
fn asked(path: &str, query: &str, body: Option<&Value>) -> Result<(u8, bool), String> {
    let of_query = |k: &str| query.split('&').find_map(|p| p.strip_prefix(k)?.strip_prefix('=')).map(str::to_string);
    let of_body = |k: &str| body.and_then(|b| b.get(k)).filter(|v| !matches!(v, Value::Null));
    let word = |k: &str| match of_body(k) {
        Some(v) => v.as_str().map(str::to_string).or_else(|| v.as_u64().map(|n| n.to_string())).ok_or_else(|| format!("{k}: a number or a word")),
        None => Ok(of_query(k).unwrap_or_default()),
    };
    let level = match (path, word("level")?.as_str()) {
        ("/release_kv_cache_memory", _) => CACHE,
        ("/sleep", "0") => return Err("level 0 pauses vLLM's engine and frees nothing: Glyd has levels 1 and 2 (docs/serve-api.md, Sleep)".into()),
        ("/sleep", "" | "1" | "2") => WEIGHTS,
        ("/release_memory_occupation", _) => match of_body("tags").and_then(Value::as_array) {
            Some(t) if !t.is_empty() && t.iter().all(|x| x.as_str() == Some("kv_cache")) => CACHE,
            _ => WEIGHTS,
        },
        (_, "" | "2") => WEIGHTS,
        (_, "1") => CACHE,
        (_, l) => return Err(format!("level {l}: 1 (the KV cache leaves the GPU) or 2 (the weights with it)")),
    };
    match word("mode")?.as_str() {
        "" | "wait" => Ok((level, false)),
        "abort" => Ok((level, true)),
        m => Err(format!("mode {m}: wait (what runs ends first) or abort (it is cancelled)")),
    }
}

/// A request of `SLEEP_PATHS` or `WAKE_PATHS`, on its own thread; `dispatch` made the management check. It is answered once the server sleeps, or is awake.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let fail = |s: &mut dyn Conn, code: u16, why: &str| {
        respond_with(s, code, "application/json", &retry_headers(cors, code, why), error_body(why, code).as_bytes());
    };
    let (path, query) = req.path.split_once('?').unwrap_or((&req.path, ""));
    let (out, back) = channel();
    let job = if WAKE_PATHS.contains(&path) {
        SleepJob::Wake { out }
    } else {
        // (no body is no fields: vLLM's clients send none)
        let body = match json_body(req) {
            Ok(b) if b.iter().all(u8::is_ascii_whitespace) => None,
            Ok(b) => match super::read_json(req, b) {
                Some(v @ Value::Object(_)) => Some(v),
                _ => return fail(s, 400, "the body is not a JSON object"),
            },
            Err((code, why)) => return fail(s, code, &why),
        };
        // (the service's requests name the model; one of another model is not this server's)
        if let Some(m) = body.as_ref().and_then(|b| b.get("model")).and_then(Value::as_str).filter(|m| *m != sh.name) {
            return fail(s, 404, &format!("this server's model is {}, not {m}", sh.name));
        }
        let (level, abort) = match asked(path, query, body.as_ref()) {
            Ok(x) => x,
            Err(why) => return fail(s, 400, &why),
        };
        if let (WEIGHTS, Some(why)) = (level, sh.rt.rest.weights_stay.get()) {
            return fail(s, 409, &format!("this server keeps its weights on the GPU ({why}): level 1 gives its KV cache back"));
        }
        if abort {
            super::track_cancel_all(&sh.rt, "sleep");
        }
        SleepJob::Sleep { level, out }
    };
    if tx.send(Job::Sleep(job)).is_err() {
        return fail(s, 503, "the engine is not running");
    }
    match back.recv() {
        Ok(Ok(())) => respond_with(s, 200, "application/json", cors, glyd_gpu::json::to_compact(&sh.rt.rest.json()).as_bytes()),
        Ok(Err((code, why))) => fail(s, code, &why),
        Err(_) => fail(s, 503, "the engine stopped"),
    }
}

/// One who asked, told that it is so.
pub fn tell(out: Option<Answer>, r: Result<(), (u16, String)>) {
    if let Some(o) = out {
        let _ = o.send(r);
    }
}

/// How long nothing has run, for `--sleep-idle-seconds`: from the last round that had something to run.
pub struct Quiet(Instant);

impl Quiet {
    pub fn new() -> Quiet {
        Quiet(Instant::now())
    }
    pub fn stirred(&mut self) {
        self.0 = Instant::now();
    }
    /// The level to sleep at now, where the operator set a time and it has passed.
    pub fn due(&self, rest: &Rest) -> Option<u8> {
        rest.idle.get().filter(|(after, _)| self.0.elapsed() >= *after).map(|x| x.1)
    }
}

impl Default for Quiet {
    fn default() -> Self {
        Quiet::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched::{tests::SlotFake, Sched};
    use std::net::SocketAddr;

    #[test]
    fn a_sleep_is_asked_for_in_each_servers_words() {
        let body = |t: &str| glyd_gpu::json::parse(t).ok();
        let ask = |p: &str, q: &str, b: &str| asked(p, q, body(b).as_ref());
        for (path, query, b, is) in [
            ("/v1/glyd/sleep", "", "", (WEIGHTS, false)),
            ("/v1/glyd/sleep", "level=1", "", (CACHE, false)),
            ("/v1/glyd/sleep", "", r#"{"level":1,"mode":"abort"}"#, (CACHE, true)),
            ("/v1/glyd/sleep", "level=1", r#"{"level":2}"#, (WEIGHTS, false)),
            // (vLLM's levels both take the weights off the GPU)
            ("/sleep", "level=1&mode=wait", "", (WEIGHTS, false)),
            ("/sleep", "level=2&mode=abort", "", (WEIGHTS, true)),
            ("/release_kv_cache_memory", "", "", (CACHE, false)),
            ("/release_memory_occupation", "", "{}", (WEIGHTS, false)),
            ("/release_memory_occupation", "", r#"{"tags":["kv_cache"]}"#, (CACHE, false)),
            ("/release_memory_occupation", "", r#"{"tags":["weights","kv_cache"]}"#, (WEIGHTS, false)),
        ] {
            assert_eq!(ask(path, query, b), Ok(is), "{path}?{query} {b}");
        }
        for (path, query, b, says) in [
            ("/sleep", "level=0", "", "frees nothing"),
            ("/v1/glyd/sleep", "level=3", "", "level 3: 1 "),
            ("/v1/glyd/sleep", "mode=keep", "", "mode keep: wait"),
            ("/v1/glyd/sleep", "", r#"{"level":[1]}"#, "a number or a word"),
        ] {
            assert!(ask(path, query, b).unwrap_err().contains(says), "{path}?{query} {b}");
        }
    }

    /// The files of a sleeping server are held only where the computer has room for them and 2 GiB more, and says so.
    #[test]
    fn weight_files_are_held_where_there_is_room() {
        assert!(fits(1 << 30, Some(3 << 30)));
        assert!(!fits((1 << 30) + 1, Some(3 << 30)));
        assert!(!fits(1 << 30, None) && !fits(0, Some(u64::MAX)));
    }

    /// A server of a slot step that sleeps as `glyd serve` does: at `WEIGHTS` its engine goes, and another is made where one is wanted, unless `broken` says the
    /// GPU's memory is another program's. Its address, its context, and the engines made so far.
    fn serve(idle: Option<(Duration, u8)>, broken: Arc<std::sync::atomic::AtomicBool>) -> (SocketAddr, Arc<crate::runtime::context::Context>, Arc<AtomicU64>) {
        let rt = crate::runtime::context::Context::new();
        if let Some(i) = idle {
            let _ = rt.rest.idle.set(i);
        }
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let shared = Arc::new(Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: None,
            name: "fake".to_string(),
            defaults: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            window: 512,
            vocab: 2048,
            operator: Default::default(),
            refused: &[],
            rt: rt.clone(),
        });
        let (tx, rx) = channel();
        let loading = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let addr = super::super::listen_in("127.0.0.1:0", "fake", 512, None, false, tx.clone(), loading, crate::ops::Life::global(), rt.clone()).unwrap();
        let (rt2, made) = (rt.clone(), Arc::new(AtomicU64::new(0)));
        let count = made.clone();
        std::thread::spawn(move || {
            let (mut kept, mut first) = (None, Vec::new());
            loop {
                count.fetch_add(1, Relaxed);
                let mut f = SlotFake::new(2, 512, 16);
                (f.keeps, f.name_cap, f.cache_full, f.budget) = (true, Some(64), Some(1024), Some(1024));
                let mut s = Sched::new(f, 2).in_context(rt2.clone()).host_tier(1 << 20);
                if let Some(k) = kept.take() {
                    s.take_in(k);
                }
                let left = super::super::work_until(&mut s, shared.clone(), &rx, &tx, std::mem::take(&mut first));
                let Left::Asleep { kept: k, jobs, out } = left else { return };
                (kept, first) = (k, jobs);
                rt2.rest.asleep(WEIGHTS, 7 << 20, 0);
                tell(out, Ok(()));
                loop {
                    let Some(who) = until_wanted(&shared, &rx, &tx, &mut first) else { return };
                    if !broken.load(Relaxed) {
                        rt2.rest.awake(Duration::from_millis(5));
                        tell(who, Ok(()));
                        break;
                    }
                    rt2.rest.failed("no memory");
                    tell(who, Err((503, "no memory".into())));
                    first.drain(..).for_each(|j| refuse(j, "no memory"));
                }
            }
        });
        (addr, rt, made)
    }

    /// A request: its status, its headers and its body. A POST has the account's secret where `auth`.
    fn ask(addr: SocketAddr, method: &str, path: &str, body: &str, auth: bool) -> (u16, String, String) {
        let mac = || crate::service::control_auth(crate::service::tests::SECRET, addr.port(), method, path, body, crate::service::now_secs());
        ask_with(addr, method, path, body, &if auth { format!("X-Glyd-Auth: {}\r\n", mac()) } else { String::new() })
    }

    /// `ask` with `auth`, a header's line or nothing.
    fn ask_with(addr: SocketAddr, method: &str, path: &str, body: &str, auth: &str) -> (u16, String, String) {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let len = if method == "POST" { format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()) } else { String::new() };
        c.write_all(format!("{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}{len}Connection: close\r\n\r\n{body}").as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), head.to_string(), rest.to_string())
    }

    fn text(addr: SocketAddr) -> String {
        let (st, _, b) = ask(addr, "POST", "/v1/completions", r#"{"prompt":" w5 w6 w7","max_tokens":24,"temperature":0}"#, false);
        assert_eq!(st, 200, "{b}");
        glyd_gpu::json::parse(&b).unwrap().get("choices").unwrap().as_array().unwrap()[0].get("text").unwrap().as_str().unwrap().to_string()
    }

    fn is_asleep(addr: SocketAddr) -> bool {
        let (st, _, b) = ask(addr, "GET", ASLEEP_PATH, "", false);
        assert_eq!(st, 200);
        b.contains("true")
    }

    /// Over HTTP, at both levels and by each server's names: asleep once the answer says so, the status routes answered without a wake, the next request
    /// waking it and answered as before the sleep, a word to wake; no request without the account's secret puts it to sleep.
    #[test]
    fn a_server_sleeps_and_the_next_request_wakes_it() {
        let (addr, rt, made) = serve(None, Default::default());
        let before = text(addr);
        let mut engines = 1;
        for (sleep, body, level) in [
            ("/v1/glyd/sleep", r#"{"level":1}"#, CACHE),
            ("/v1/glyd/sleep", "", WEIGHTS),
            ("/sleep?level=1", "", WEIGHTS),
            ("/release_kv_cache_memory", "", CACHE),
        ] {
            assert_eq!(ask(addr, "POST", sleep, body, false).0, 403, "{sleep} without the secret");
            assert!(!is_asleep(addr));
            let (st, _, b) = ask(addr, "POST", sleep, body, true);
            let said = glyd_gpu::json::parse(&b).unwrap();
            assert_eq!((st, said.get("level").and_then(Value::as_u64)), (200, Some(level.into())), "{sleep}: {b}");
            for quiet in ["/health", "/ready", "/metrics", "/v1/models", "/props", "/v1/glyd/status"] {
                assert_eq!(ask(addr, "GET", quiet, "", false).0, 200, "{quiet}");
            }
            assert!(is_asleep(addr), "{sleep}: the status routes do not wake it");
            assert!(ask(addr, "GET", "/metrics", "", false).2.contains(&format!("glyd_sleep_level {level}\n")));
            assert!(ask(addr, "GET", "/props", "", false).2.contains("\"is_sleeping\":true"));
            assert_eq!(text(addr), before, "{sleep}: the same reply after the wake");
            assert!(!is_asleep(addr));
            engines += u64::from(level == WEIGHTS);
            assert_eq!(made.load(Relaxed), engines, "{sleep}: a new engine only where the last was let go");
        }
        // from the first level to the second, a word to wake from each name, and a word where it is awake already
        for (level, wake) in [("1", "/wake_up"), ("2", "/v1/glyd/wake"), ("1", "/resume_memory_occupation")] {
            assert_eq!(ask(addr, "POST", "/v1/glyd/sleep?level=1", "", true).0, 200);
            assert_eq!(ask(addr, "POST", &format!("/v1/glyd/sleep?level={level}"), "", true).0, 200);
            assert_eq!(rt.rest.now().level.to_string(), level);
            assert_eq!(ask(addr, "POST", wake, "", true).0, 200);
            assert_eq!((rt.rest.now().level, ask(addr, "POST", wake, "", true).0), (0, 200));
        }
        assert_eq!(rt.rest.counts(), (7, 7));
        assert_eq!(text(addr), before);
        assert_eq!(ask(addr, "GET", "/sleep", "", false).0, 405);
        // the secret's proof is of the whole path: one made for a wait is not good for an abort, nor one for a level for the other
        let mac = |path: &str| crate::service::control_auth(crate::service::tests::SECRET, addr.port(), "POST", path, "", crate::service::now_secs());
        for (signed, sent) in [("/sleep", "/sleep?mode=abort"), ("/v1/glyd/sleep?level=1", "/v1/glyd/sleep?level=2")] {
            let (st, _, b) = ask_with(addr, "POST", sent, "", &format!("X-Glyd-Auth: {}\r\n", mac(signed)));
            assert!(st == 403 && !is_asleep(addr), "{sent} with the proof of {signed}: {st} {b}");
        }
    }

    /// A wake that finds the GPU's memory taken: the request is answered 503 with `Retry-After`, the server sleeps on, and the next request wakes it once
    /// the memory is there. And a server that keeps its weights says so (409) and takes the first level.
    #[test]
    fn a_wake_without_memory_leaves_the_server_asleep_and_a_later_request_wakes_it() {
        let broken = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let (addr, rt, _) = serve(None, broken.clone());
        assert_eq!(ask(addr, "POST", "/v1/glyd/sleep", "", true).0, 200);
        let (st, head, b) = ask(addr, "POST", "/v1/completions", r#"{"prompt":" w5","max_tokens":4}"#, false);
        assert!(st == 503 && head.to_ascii_lowercase().contains("retry-after:") && b.contains("no memory"), "{head} {b}");
        assert_eq!(ask(addr, "POST", "/wake_up", "", true).0, 503);
        assert!(is_asleep(addr) && rt.rest.now().failed.as_deref() == Some("no memory"));
        broken.store(false, Relaxed);
        assert!(!text(addr).is_empty() && !is_asleep(addr));
        let _ = rt.rest.weights_stay.set("a test's".into());
        let (st, _, b) = ask(addr, "POST", "/sleep?level=1", "", true);
        assert!(st == 409 && b.contains("a test's"), "{b}");
        assert_eq!((ask(addr, "POST", "/v1/glyd/sleep?level=1", "", true).0, rt.rest.now().level), (200, CACHE));
    }

    /// `--sleep-idle-seconds`: it sleeps by itself once nothing has run for that long, the status routes not counting, and the next request wakes it.
    #[test]
    fn an_idle_server_sleeps_by_itself() {
        let (addr, rt, _) = serve(Some((Duration::from_millis(300), WEIGHTS)), Default::default());
        let before = text(addr);
        for turn in 1..=2 {
            let until = Instant::now() + Duration::from_secs(20);
            while !is_asleep(addr) {
                assert!(Instant::now() < until, "it does not sleep");
                std::thread::sleep(Duration::from_millis(20));
            }
            assert_eq!(text(addr), before);
            assert_eq!(rt.rest.counts().1, turn);
        }
    }
}
