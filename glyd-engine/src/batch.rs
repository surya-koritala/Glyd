//! `glyd batch MODEL[:LEVEL] IN OUT`: a file of requests in OpenAI's batch format run through a model loaded here, with no server to start and no client
//! to write (vLLM's `run-batch`).
//!
//! IN holds one JSON object a line: `custom_id` (a string, each line its own), `method` (POST), `url` (a route of the API that answers with one body:
//! `URLS`) and `body`, the request as the API takes it. MODEL is loaded as `glyd serve` loads it, on a port of 127.0.0.1 guarded by a key only this run
//! has, and each line is sent to that server's own handler, so that its answer is the HTTP API's for the same request (the handler, its chat template, its
//! sampling and its scheduler, which runs as many of the lines at once as its plan holds). `--against URL` sends the lines to a server that is running
//! instead, any OpenAI-compatible one.
//!
//! OUT gets one line for each request answered with a 2xx status, in the batch output format: `{"id", "custom_id", "response": {"status_code",
//! "request_id", "body"}, "error": null}`, in the order the answers come. A request answered with another status is written so to the errors file, and a
//! line that is not sent (a route the runner does not take, `stream: true`) is written there with `"response": null` and `"error": {"code", "message"}`;
//! the run goes on. A run that is stopped (Ctrl-C, a kill, a server that went away) and started again with the same files sends only the lines that
//! neither file has an answer for: a line the stop cut off is taken off the end of its file first, so no `custom_id` is ever written twice.
//!
//! Exit status: 0, every line of IN has its answer in OUT; 2, every line has a line, some of them in the errors file; 1, the run did not finish (or did not
//! start), and running the same command again goes on from where it stopped.

use crate::args::Args;
use glyd_gpu::json::{self, Value};
use std::collections::{HashMap, HashSet};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The routes a line may name: those of the API that answer a request with one JSON body.
pub const URLS: &[&str] = &["/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/embeddings", "/v1/rerank", "/v1/score"];

/// The flags that are the runner's own: what is left is the model's, given to `serve` as they are.
const OWN: &[&str] = &["against", "api-key-env", "by-prefix", "errors", "hf-token", "in-flight", "send-key-over-http"];

/// Set where SIGTERM stops a run whose model is loaded here: no line is sent after it.
static STOPPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The times a request answered 429 or 503 (a server that is busy, or draining) is sent again before its answer is written as it is.
const RETRIES: u32 = 5;

const USAGE: &str = "glyd batch MODEL[:LEVEL] IN OUT [--errors FILE], or glyd batch --against URL IN OUT: IN a file of requests in OpenAI's batch format \
                     (glyd help batch)";

/// One request of IN.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Its line in IN, 1 the first.
    pub n: usize,
    pub custom_id: String,
    pub url: String,
    /// The request's body as JSON text, its keys in the order the line has them (a tool's schema is rendered into the prompt in that order).
    pub body: String,
    /// Why it is not sent, where it is not: its answer is a line of the errors file that says so.
    pub refused: Option<String>,
}

/// The requests of a file in OpenAI's batch format. Err, before anything is loaded or sent: lines that are no request at all (not a JSON object, no
/// `custom_id`, a `custom_id` another line has), each named by its number. A line that is a request the runner does not send (a method or a route it does
/// not take, a body that is no object, `stream: true`) is a `Line` with the reason in `refused`. Empty lines are passed over.
pub fn read_lines(text: &str) -> Result<Vec<Line>, String> {
    let (mut lines, mut faults, mut seen) = (Vec::new(), Vec::new(), HashMap::new());
    for (i, raw) in text.lines().enumerate() {
        let n = i + 1;
        let raw = raw.trim();
        if raw.is_empty() {
            continue;
        }
        let v = match json::parse(raw) {
            Ok(v @ Value::Object(_)) => v,
            Ok(_) => {
                faults.push(format!("line {n} is not a JSON object"));
                continue;
            }
            Err(e) => {
                faults.push(format!("line {n} is not JSON ({e})"));
                continue;
            }
        };
        let Some(custom_id) = v.get("custom_id").and_then(Value::as_str).filter(|c| !c.is_empty()) else {
            faults.push(format!("line {n} has no custom_id (a string, each line its own)"));
            continue;
        };
        if let Some(first) = seen.insert(custom_id.to_string(), n) {
            faults.push(format!("line {n}'s custom_id {custom_id:?} is line {first}'s too"));
            continue;
        }
        let method = v.get("method").and_then(Value::as_str).unwrap_or("");
        let url = v.get("url").and_then(Value::as_str).unwrap_or("").to_string();
        let body = v.get("body");
        let refused = if !method.eq_ignore_ascii_case("POST") {
            Some(format!("method {method:?}: a line's method is POST"))
        } else if !URLS.contains(&url.as_str()) {
            Some(format!("url {url:?}: a line's url is one of {}", URLS.join(", ")))
        } else if !matches!(body, Some(Value::Object(_))) {
            Some("body: a line's body is a JSON object, the request as the API takes it".to_string())
        } else if body.and_then(|b| b.get("stream")).and_then(Value::as_bool) == Some(true) {
            Some("stream: a line's answer is one body, so a line does not stream; leave stream out".to_string())
        } else {
            None
        };
        lines.push(Line { n, custom_id: custom_id.to_string(), url, body: body.map(json::to_compact).unwrap_or_default(), refused });
    }
    if faults.is_empty() {
        return Ok(lines);
    }
    let more = faults.len().saturating_sub(8);
    faults.truncate(8);
    if more > 0 {
        faults.push(format!("and {more} more"));
    }
    Err(format!("these lines are not requests in OpenAI's batch format, and nothing was run: {}", faults.join("; ")))
}

/// A file of results (OUT or the errors file), opened once and only once: every check, the read, the cut of a line a stop left half written and every line
/// added go through that one handle, never through the path again, so a name swapped for a link after the open changes nothing this run writes.
///
/// The open does not follow a link at the name (O_NOFOLLOW on Unix: another user of a shared directory could put one there, to have the lines written into
/// a file of this user's; on Windows FILE_FLAG_OPEN_REPARSE_POINT, so that a link or any other reparse point is opened as itself, and refused through the
/// handle by its attributes). Through the handle it must be a regular file and, on Unix, this user's own. One that is not there is made by an exclusive
/// create, owner-only on Unix (0600; on Windows it takes its directory's permissions). It is opened for reading and writing, not for appending: Windows
/// opens an appending handle without the right to write the file's data, and cutting a half-written line (`set_len`) then is refused ("Access is denied").
/// Each line is written at the end, a seek and one write of the whole line under the runner's lock. It is written in place, not made aside and renamed at
/// the end: a run that is stopped must leave every answer it had where the next run finds it.
pub struct Results {
    file: std::fs::File,
    path: PathBuf,
    /// The `custom_id`s its whole lines answer.
    pub ids: HashSet<String>,
    /// Where its last whole line ends, and where the file ends: a part of a line after it is one a stop cut off.
    whole: u64,
    len: u64,
}

impl Results {
    /// The file at `path` (made, empty, where there is none), read: refused where it is a link, not a regular file, another user's, or not this runner's
    /// results (then nothing in it is changed).
    pub fn open(path: &Path) -> Result<Results, String> {
        use std::io::Read;
        let said = |e: std::io::Error| format!("{}: {e}", path.display());
        let link = || format!("{}: a symbolic link; give the file itself, or a new name", path.display());
        let options = |new: bool| {
            let mut o = std::fs::OpenOptions::new();
            o.read(true).write(true);
            if new {
                o.create_new(true);
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.custom_flags(libc::O_NOFOLLOW).mode(0o600);
            }
            #[cfg(windows)]
            {
                // (FILE_FLAG_OPEN_REPARSE_POINT: a link is opened as itself, not followed, and its handle's metadata says it is one)
                use std::os::windows::fs::OpenOptionsExt;
                o.custom_flags(0x0020_0000);
            }
            o
        };
        let mut file = match options(false).open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => options(true).open(path).map_err(said)?,
            // (O_NOFOLLOW at a link: ELOOP)
            #[cfg(unix)]
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(link()),
            Err(e) => return Err(said(e)),
        };
        let meta = file.metadata().map_err(said)?;
        if meta.file_type().is_symlink() {
            return Err(link());
        }
        // (any reparse point, a link, a junction or another, as the handle's attributes say: FILE_ATTRIBUTE_REPARSE_POINT)
        #[cfg(windows)]
        if std::os::windows::fs::MetadataExt::file_attributes(&meta) & 0x400 != 0 {
            return Err(format!("{}: a symbolic link or another reparse point; give the file itself, or a new name", path.display()));
        }
        if !meta.is_file() {
            return Err(format!("{}: not a regular file", path.display()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            // SAFETY: geteuid takes nothing and cannot fail.
            let me = unsafe { libc::geteuid() };
            if meta.uid() != me {
                return Err(format!("{}: another user's file (uid {}); give a file of your own", path.display(), meta.uid()));
            }
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(said)?;
        let whole = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        let mut ids = HashSet::new();
        let not_results = || format!("{} is not a file of this runner's results: give OUT and --errors files of their own", path.display());
        for (i, l) in bytes[..whole].split(|&b| b == b'\n').enumerate() {
            let l = std::str::from_utf8(l).map_err(|_| not_results())?.trim();
            if l.is_empty() {
                continue;
            }
            let v = json::parse(l).map_err(|_| format!("{} (its line {} is not JSON)", not_results(), i + 1))?;
            match (v.get("custom_id").and_then(Value::as_str), v.get("response").is_some() || v.get("error").is_some()) {
                (Some(id), true) => ids.insert(id.to_string()),
                _ => return Err(format!("{} (its line {} is no result line)", not_results(), i + 1)),
            };
        }
        // (what this runner writes begins so, and a stop may have cut it anywhere: anything else after the last whole line is not ours to cut)
        const BEGINS: &[u8] = b"{\"id\":\"batch_req_";
        let tail = &bytes[whole..];
        if !tail.is_empty() && !tail.starts_with(BEGINS) && !BEGINS.starts_with(tail) {
            return Err(format!("{} (it ends in a part of a line that is no result line)", not_results()));
        }
        Ok(Results { file, path: path.to_path_buf(), ids, whole: whole as u64, len: bytes.len() as u64 })
    }

    /// The part of a line a stop left after the last whole one taken off, through the handle, so that the next line written begins a line of its own: true
    /// where there was one.
    pub fn trim(&mut self) -> Result<bool, String> {
        if self.len == self.whole {
            return Ok(false);
        }
        self.file.set_len(self.whole).map_err(|e| format!("{}: {e}", self.path.display()))?;
        self.len = self.whole;
        eprintln!("glyd batch: {}: the line the last run was writing when it stopped is taken off; its request is sent again", self.path.display());
        Ok(true)
    }

    /// A whole line added at the end, in one write, through the handle (the caller holds the runner's lock: one line at a time).
    fn add(&self, line: &str) -> std::io::Result<()> {
        use std::io::Seek;
        let mut f = &self.file;
        f.seek(std::io::SeekFrom::End(0))?;
        f.write_all(format!("{line}\n").as_bytes())?;
        f.flush()
    }
}

/// What a request had back.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// The server's answer: its status, its request id (the `X-Request-Id` it answered with, else the one sent), its body as it came, and its Retry-After
    /// in seconds where it gave one.
    Http { status: u16, request_id: String, body: String, retry_after: Option<u64> },
    /// None: the server could not be reached, or the connection broke. The run stops and the line is not written: the next run sends it again.
    Lost(String),
}

/// A string as JSON text.
fn js(s: &str) -> String {
    json::to_compact(&Value::String(s.to_string()))
}

/// The line of OUT (or of the errors file) for a request answered: the body as it came where it is JSON (its line ends taken out, which JSON's strings
/// cannot hold), else as a string.
pub fn result_line(id: &str, custom_id: &str, status: u16, request_id: &str, body: &str) -> String {
    let body = if json::parse(body).is_ok() { body.trim().replace(['\n', '\r'], "") } else { js(body) };
    format!(
        "{{\"id\":{},\"custom_id\":{},\"response\":{{\"status_code\":{status},\"request_id\":{},\"body\":{body}}},\"error\":null}}",
        js(id),
        js(custom_id),
        js(request_id)
    )
}

/// The line of the errors file for a request that was not sent.
pub fn unsent_line(id: &str, custom_id: &str, code: &str, message: &str) -> String {
    format!("{{\"id\":{},\"custom_id\":{},\"response\":null,\"error\":{{\"code\":{},\"message\":{}}}}}", js(id), js(custom_id), js(code), js(message))
}

/// Hex digits that no one can guess: SipHash under the keys the standard library draws from the system for each `RandomState`, of a count.
fn random_hex(n: usize) -> String {
    use std::hash::{BuildHasher, Hasher};
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let mut s = String::new();
    while s.len() < n {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_usize(COUNT.fetch_add(1, Ordering::Relaxed));
        s.push_str(&format!("{:016x}", h.finish()));
    }
    s.truncate(n);
    s
}

/// The text a line's prompt begins with, for `--by-prefix`: each message's role and text, else the prompt, the input or the instructions, else the body.
pub fn prefix_key(l: &Line) -> String {
    let Ok(b) = json::parse(&l.body) else { return l.body.clone() };
    let text = |v: &Value| match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().map(|p| p.get("text").and_then(Value::as_str).map_or_else(|| json::to_compact(p), str::to_string)).collect(),
        other => json::to_compact(other),
    };
    let mut key = String::new();
    if let Some(i) = b.get("instructions") {
        key.push_str(&text(i));
        key.push('\n');
    }
    match (b.get("messages").and_then(Value::as_array), b.get("prompt").or_else(|| b.get("input"))) {
        (Some(ms), _) => {
            for m in ms {
                key.push_str(m.get("role").and_then(Value::as_str).unwrap_or(""));
                key.push(':');
                key.push_str(&m.get("content").map(text).unwrap_or_default());
                key.push('\n');
            }
        }
        (None, Some(p)) => key.push_str(&text(p)),
        (None, None) => key.push_str(&l.body),
    }
    key
}

/// The lines a run sends, in order: those of IN that neither file answers, in IN's order, or with `by_prefix` in the order of their prompts' text (a
/// stable sort: lines that begin alike run one after another, and find what the cache kept of the ones before).
pub fn to_run<'a>(lines: &'a [Line], done: &HashSet<String>, by_prefix: bool) -> Vec<&'a Line> {
    let mut todo: Vec<&Line> = lines.iter().filter(|l| !done.contains(&l.custom_id)).collect();
    if by_prefix {
        let keys: HashMap<&str, String> = todo.iter().map(|l| (l.custom_id.as_str(), prefix_key(l))).collect();
        todo.sort_by(|a, b| keys[a.custom_id.as_str()].cmp(&keys[b.custom_id.as_str()]));
    }
    todo
}

/// The line on the standard error that says how far a run is: on a terminal, written over itself; elsewhere, a line every `every`.
pub struct Progress {
    total: usize,
    before: usize,
    failed_before: usize,
    began: Instant,
    shown: Mutex<Instant>,
    done: AtomicUsize,
    failed: AtomicUsize,
    every: Duration,
    tty: bool,
    quiet: bool,
}

impl Progress {
    /// `total` lines in IN, of which `before` were answered (`failed_before` of them in the errors file) before this run.
    pub fn new(total: usize, before: usize, failed_before: usize, quiet: bool) -> Progress {
        let tty = std::io::stderr().is_terminal();
        let now = Instant::now();
        Progress {
            total,
            before,
            failed_before,
            began: now,
            shown: Mutex::new(now),
            done: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            every: Duration::from_secs(if tty { 1 } else { 30 }),
            tty,
            quiet,
        }
    }

    fn tick(&self, ok: bool) {
        self.done.fetch_add(1, Ordering::Relaxed);
        if !ok {
            self.failed.fetch_add(1, Ordering::Relaxed);
        }
        let mut shown = self.shown.lock().unwrap_or_else(|e| e.into_inner());
        if shown.elapsed() >= self.every {
            *shown = Instant::now();
            self.say(false);
        }
    }

    /// The lines written by this run, and how many of them went to the errors file.
    pub fn counts(&self) -> (usize, usize) {
        (self.done.load(Ordering::Relaxed), self.failed.load(Ordering::Relaxed))
    }

    fn text(&self) -> String {
        let (done, failed) = self.counts();
        let have = self.before + done;
        let secs = self.began.elapsed().as_secs_f64();
        let rate = if secs > 0.0 { done as f64 / secs } else { 0.0 };
        let left = self.total.saturating_sub(have);
        let eta = if rate > 0.0 && left > 0 { format!(", about {} left", span(left as f64 / rate)) } else { String::new() };
        format!(
            "glyd batch: {have} of {} lines answered ({}%), {} failed, {rate:.1} a second{eta}",
            self.total,
            if self.total == 0 { 100 } else { have * 100 / self.total },
            self.failed_before + failed
        )
    }

    fn say(&self, last: bool) {
        if self.quiet {
            return;
        }
        if self.tty {
            eprint!("\r{}\x1b[K{}", self.text(), if last { "\n" } else { "" });
        } else {
            eprintln!("{}", self.text());
        }
    }
}

/// Seconds as a person reads them: 42s, 3m 20s, 2h 5m.
fn span(s: f64) -> String {
    let s = s.round() as u64;
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m {}s", s / 60, s % 60),
        _ => format!("{}h {}m", s / 3600, (s % 3600) / 60),
    }
}

/// How a run ended.
#[derive(Debug, PartialEq)]
pub struct Ended {
    /// Lines written to OUT and to the errors file by this run.
    pub answered: usize,
    pub failed: usize,
    /// Why it stopped before every line was written, where it did.
    pub stopped: Option<String>,
}

/// The wait before a request answered 429 or 503 is sent again: its Retry-After (at most a minute), else 1, 2, 4, 8 and 16 seconds.
pub fn backoff(attempt: u32, retry_after: Option<u64>) -> Duration {
    Duration::from_secs(retry_after.map_or(1 << attempt.saturating_sub(1).min(4), |s| s.min(60)))
}

/// Sends `todo`, `in_flight` at once, by `ask` (a line and the request id to send it with), and writes each answer as it comes: a 2xx to `out`, the rest to
/// `errors` (each opened once, `Results`), a line written whole before the next. A line answered 429 or 503 is sent again up to `RETRIES` times, after `pause(backoff(...))`. A request that
/// had no answer stops the run (the lines in flight are written as their answers come); so does a file that cannot be written.
pub fn run(
    todo: &[&Line],
    in_flight: usize,
    ask: &(dyn Fn(&Line, &str) -> Answer + Sync),
    pause: &(dyn Fn(Duration) + Sync),
    out: &Results,
    errors: &Results,
    progress: &Progress,
) -> Result<Ended, String> {
    // (one line at a time into either file)
    let writing = Mutex::new(());
    let (next, stop) = (AtomicUsize::new(0), Mutex::new(None::<String>));
    let stopped = || STOPPING.load(Ordering::SeqCst) || stop.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let halt = |why: String| {
        stop.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(why);
    };
    let one = |line: &Line| {
        let id = format!("batch_req_{}", random_hex(24));
        let written = match &line.refused {
            Some(why) => Some((false, unsent_line(&id, &line.custom_id, "invalid_request", why))),
            None => {
                let mut tries = 0;
                loop {
                    match ask(line, &id) {
                        // (the run is ending, and a server loaded here drains with it: not this line's result, but one the next run sends)
                        Answer::Http { status: 429 | 503, .. } if stopped() => break None,
                        Answer::Http { status: 429 | 503, retry_after, .. } if tries < RETRIES => {
                            tries += 1;
                            pause(backoff(tries, retry_after));
                        }
                        Answer::Http { status, request_id, body, .. } => {
                            break Some(((200..300).contains(&status), result_line(&id, &line.custom_id, status, &request_id, &body)))
                        }
                        Answer::Lost(why) => {
                            halt(format!("line {} ({}) had no answer: {why}", line.n, line.custom_id));
                            break None;
                        }
                    }
                }
            }
        };
        if let Some((ok, text)) = written {
            let _one = writing.lock().unwrap_or_else(|e| e.into_inner());
            let file = if ok { out } else { errors };
            match file.add(&text) {
                Ok(()) => progress.tick(ok),
                Err(e) => halt(format!("{}: {e}", file.path.display())),
            }
        }
    };
    let workers = in_flight.clamp(1, todo.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                if stopped() {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(line) = todo.get(i) else { break };
                one(line);
            });
        }
    });
    progress.say(true);
    let (answered, failed) = progress.counts();
    Ok(Ended { answered, failed, stopped: stop.into_inner().unwrap_or_else(|e| e.into_inner()) })
}

/// The client every line is sent with: no status is an error (a 4xx is an answer to write), no bound on a reply's time (a long one is the model's), 30
/// seconds to connect.
fn client() -> crate::net::Client {
    crate::net::Client::new(|b| b.http_status_as_error(false).timeout_global(None).timeout_connect(Some(Duration::from_secs(30))))
}

/// `ask` for a server at `base` (http://HOST:PORT): the line's body POSTed to its url, with the key where there is one and the request id as `X-Request-Id`
/// (a Glyd server answers with it, and its access log names it).
pub fn ask_server(client: &crate::net::Client, base: &str, key: Option<&str>, line: &Line, id: &str) -> Answer {
    let url = format!("{base}{}", line.url);
    let req = match client.post(&url) {
        Ok(r) => r.header("Content-Type", "application/json").header("X-Request-Id", id),
        Err(e) => return Answer::Lost(e.to_string()),
    };
    let req = match key {
        Some(k) => req.header("Authorization", &format!("Bearer {k}")),
        None => req,
    };
    match req.send(line.body.as_bytes()) {
        Ok(mut r) => {
            let header = |h: &str| r.headers().get(h).and_then(|v| v.to_str().ok()).map(str::to_string);
            let (request_id, retry_after) =
                (header("x-request-id").unwrap_or_else(|| id.to_string()), header("retry-after").and_then(|s| s.trim().parse().ok()));
            let status = r.status().as_u16();
            match r.body_mut().with_config().limit(1 << 30).read_to_string() {
                Ok(body) => Answer::Http { status, request_id, body, retry_after },
                Err(e) => Answer::Lost(format!("its answer broke off: {e}")),
            }
        }
        Err(e) => Answer::Lost(e.to_string()),
    }
}

/// The variables a key is often kept in, which `--against` reads for no server but as `key_for` says.
const KEY_VARIABLES: [&str; 3] = ["GLYD_API_KEY", "VLLM_API_KEY", "OPENAI_API_KEY"];

/// The key `--against URL` sends, where it sends one: the variable `--api-key-env NAME` names, the user's choice of a key for that server; else
/// `OPENAI_API_KEY` where the URL is OpenAI's own API over https (`https://api.openai.com`, the server the OpenAI SDKs pair that variable with); else
/// none. A key kept in the environment for one server is never sent to another unasked. It goes over https, or over http to this computer
/// (`localhost`, 127.0.0.0/8, `::1`); over plain http to another computer, where anyone on the way can read it, only with `--send-key-over-http`.
/// Refused in words that never hold the key. `env`: the environment's variables (`std::env::var`'s; a test's own).
pub(crate) fn key_for(url: &str, a: &Args, env: &dyn Fn(&str) -> Option<String>) -> Result<Option<String>, String> {
    let host = host_of(url);
    let key = match a.flag("api-key-env") {
        Some(name) => Some(env(name).filter(|v| !v.is_empty()).ok_or_else(|| format!("--api-key-env {name}: {name} is not set, or is empty"))?),
        None if url.starts_with("https://") && host.eq_ignore_ascii_case("api.openai.com") => env("OPENAI_API_KEY").filter(|v| !v.is_empty()),
        None => None,
    };
    if key.is_some() && url.starts_with("http://") && !loopback(host) && !a.has("send-key-over-http") {
        return Err(format!(
            "--against {}: the key would cross the network in plain http, where anyone on the way can read it: give the server's https:// address, \
             or --send-key-over-http to send it so anyway",
            crate::net::shown(url)
        ));
    }
    Ok(key)
}

/// The host of an http(s) URL: no user, no port, an IPv6 address without its brackets.
fn host_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let hostport = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = hostport.rsplit_once('@').map_or(hostport, |(_, h)| h);
    match hostport.strip_prefix('[') {
        Some(h) => h.split(']').next().unwrap_or(""),
        None => hostport.rsplit_once(':').map_or(hostport, |(h, _)| h),
    }
}

/// Whether a host is this computer: `localhost`, or a loopback address (an IPv4-mapped one too).
fn loopback(host: &str) -> bool {
    use std::net::IpAddr;
    host.trim_end_matches('.').eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| match ip {
            IpAddr::V6(v) => v.is_loopback() || v.to_ipv4_mapped().is_some_and(|x| x.is_loopback()),
            v4 => v4.is_loopback(),
        })
}

/// The errors file where none is named: OUT's name with `.errors.jsonl` in place of its `.jsonl` (out.jsonl: out.errors.jsonl), beside it.
pub fn errors_beside(out: &Path) -> PathBuf {
    let name = out.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    out.with_file_name(format!("{}.errors.jsonl", name.strip_suffix(".jsonl").unwrap_or(&name)))
}

/// The arguments of the server a run starts in this process: MODEL as `glyd serve` takes it, with the run's flags but the runner's own, on 127.0.0.1 (this
/// computer alone) and port 0. The server binds that port once, the system's choice, and this process learns it from the server itself
/// (`cli::listening`): no port is bound here and let go of for the server to bind again, a moment in which another program could take it and be sent the key.
pub fn embedded_args(a: &Args, model: &str) -> Args {
    let mut b = a.clone();
    b.pos = vec!["serve".to_string(), model.to_string()];
    b.flags.retain(|(k, _)| !OWN.contains(&k.as_str()) && !matches!(k.as_str(), "host" | "port" | "api-key") && !k.starts_with("tls-"));
    b.flags.push(("host".into(), Some("127.0.0.1".into())));
    b.flags.push(("port".into(), Some("0".into())));
    // (plain HTTP on this computer's own address, whatever TLS the config file or GLYD_TLS_* set for `glyd serve`: a flag given empty is none, and goes
    // over them; the runner asks it over http://)
    for f in ["tls-cert", "tls-key", "tls-client-ca", "tls-client-auth"] {
        b.flags.push((f.into(), Some(String::new())));
    }
    b
}

/// The key of the server a run starts here: 128 bits from the system's random source, made for the run and never the environment's own key.
pub fn run_key() -> String {
    crate::service::random_hex(16)
}

/// The address of this process's own server, once it says it listens (`listening`), while `alive`: it must be this computer's own; then the server is asked,
/// with `key`, whether it answers. Nothing is sent anywhere, the key least of all, before the server itself has said where it listens.
pub fn wait_up(listening: &dyn Fn() -> Option<std::net::SocketAddr>, alive: &dyn Fn() -> bool, key: &str) -> Result<String, String> {
    let addr = loop {
        if let Some(addr) = listening() {
            break addr;
        }
        if !alive() {
            return Err("the model's server ended before it listened".to_string());
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    if !addr.ip().is_loopback() {
        return Err(format!("the model's server listens on {addr}, which is not this computer's own address: no line is sent there"));
    }
    let base = format!("http://{addr}");
    let c = client();
    loop {
        let up = c.get(&format!("{base}/v1/models")).ok().and_then(|r| r.header("Authorization", &format!("Bearer {key}")).call().ok());
        if up.is_some_and(|r| r.status().is_success()) {
            return Ok(base);
        }
        if !alive() {
            return Err("the model's server ended before it answered".to_string());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// `MODEL` served by `glyd serve` in this process (`embedded_args`): its address once it answers, and the run's key (`run_key`), put in this process's
/// environment as GLYD_API_KEY, where `serve` reads it before any other (a key on its arguments would read as a key on a command line). A load that fails is
/// said by `serve`, which ends the process.
fn serve_here(a: &Args, model: &str) -> Result<(String, Option<String>), String> {
    let key = run_key();
    // (before the server's thread starts: no other thread of this run reads the environment now)
    std::env::set_var("GLYD_API_KEY", &key);
    let b = embedded_args(a, model);
    eprintln!("glyd batch: {model} is loaded as glyd serve loads it, on a port of 127.0.0.1 that the system gives it, under a key made for this run");
    // SIGTERM ends the run as it ends a server (the first of the process's drains is the one that counts): the requests in flight are answered and their
    // lines written, no line is sent after it, and the run says that it stopped, with status 1
    crate::ops::drain_on_sigterm(crate::ops::Life::global(), Duration::ZERO, Duration::from_secs(crate::ops::DRAIN_SECONDS), |_| {
        STOPPING.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(500));
        eprintln!("glyd batch: stopped by SIGTERM: the lines answered so far are written; run the same command again to go on from there");
        std::process::exit(1);
    });
    let server = std::thread::Builder::new()
        .name("glyd-batch-serve".into())
        .spawn(move || {
            // (serve ends the process itself where its model does not load; it returns only where its words were not a command)
            if let Err(e) = crate::entry::run("glyd", b, None) {
                eprintln!("glyd batch: {e}");
                std::process::exit(1);
            }
        })
        .map_err(|e| format!("a thread for the model: {e}"))?;
    let base = wait_up(&crate::cli::listening, &|| !server.is_finished(), &key).map_err(|e| format!("{model}: {e}"))?;
    Ok((base, Some(key)))
}

/// The sequences a server runs at once, where it says (a Glyd server's /v1/glyd/info `limits.concurrency`, which its plan gave it).
fn concurrency_of(c: &crate::net::Client, base: &str, key: Option<&str>) -> Option<usize> {
    let mut r = c.get(&format!("{base}/v1/glyd/info")).ok()?;
    if let Some(k) = key {
        r = r.header("Authorization", &format!("Bearer {k}"));
    }
    let mut resp = r.call().ok().filter(|r| r.status().is_success())?;
    let v = json::parse(&resp.body_mut().read_to_string().ok()?).ok()?;
    v.get("limits").and_then(|l| l.get("concurrency")).and_then(Value::as_u64).map(|n| n as usize).filter(|&n| n > 0)
}

/// `glyd batch`: see the top of this file. The exit status.
pub fn cmd(a: &Args) -> i32 {
    match go_with(a, &|k| std::env::var(k).ok()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("glyd batch: {e}");
            1
        }
    }
}

#[cfg(test)]
fn go(a: &Args) -> Result<i32, String> {
    go_with(a, &|_| None)
}

/// `cmd`'s run, `env` the environment's variables (`key_for`).
fn go_with(a: &Args, env: &dyn Fn(&str) -> Option<String>) -> Result<i32, String> {
    let against = a.flag("against").map(|u| u.trim_end_matches('/').to_string());
    let (model, input, output) = match (&against, a.pos.as_slice()) {
        (Some(_), [_, i, o]) => (None, i, o),
        (None, [_, m, i, o]) => (Some(m.as_str()), i, o),
        _ => return Err(USAGE.to_string()),
    };
    let mut against_key = None;
    if let Some(u) = &against {
        if !u.starts_with("http://") && !u.starts_with("https://") {
            return Err(format!("--against {}: a server's address, as http://127.0.0.1:8000", crate::net::shown(u)));
        }
        // (the key it sends, and where it may: `key_for`, before anything is read or written)
        against_key = key_for(u, a, env)?;
        // (the model's flags are the server's own there: one given here would do nothing)
        if let Some((f, _)) = a.flags.iter().find(|(k, _)| !OWN.contains(&k.as_str())) {
            return Err(format!("--{f} is a flag of the model loaded here, and --against's server has its own settings: leave it out"));
        }
    }
    if against.is_none() {
        if let Some(f) = ["api-key-env", "send-key-over-http"].into_iter().find(|f| a.flag(f).is_some() || a.has(f)) {
            return Err(format!("--{f} goes with --against: a model loaded here is sent its lines under a key only the run has"));
        }
    }
    let (input, output) = (Path::new(input), Path::new(output));
    let errors = a.flag("errors").filter(|e| !e.is_empty()).map_or_else(|| errors_beside(output), PathBuf::from);
    if input == output || input == errors || output == errors {
        return Err(format!("IN, OUT and the errors file are three files: {}, {}, {}", input.display(), output.display(), errors.display()));
    }
    let in_flight: Option<usize> = match a.flag("in-flight") {
        None => None,
        Some(v) => Some(v.parse().ok().filter(|&n| (1..=1024).contains(&n)).ok_or_else(|| format!("--in-flight {v}: a number of requests, 1 to 1024"))?),
    };
    let text = std::fs::read_to_string(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let lines = read_lines(&text)?;
    if lines.is_empty() {
        return Err(format!("{}: no request in it", input.display()));
    }
    // what an earlier run wrote: its lines are not sent again; a file of another IN's results is refused, not mixed with these
    let (mut good, mut bad) = (Results::open(output)?, Results::open(&errors)?);
    // (three names of one file are refused as three equal names are: by what the handles and IN are, not by their names)
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let at = |m: std::fs::Metadata| (m.dev(), m.ino());
        let (o, e) = (good.file.metadata().map(at).ok(), bad.file.metadata().map(at).ok());
        if (o.is_some() && o == e) || std::fs::metadata(input).map(at).ok().is_some_and(|i| Some(i) == o || Some(i) == e) {
            return Err(format!("IN, OUT and the errors file are three files: {}, {}, {}", input.display(), output.display(), errors.display()));
        }
    }
    let ids: HashSet<&str> = lines.iter().map(|l| l.custom_id.as_str()).collect();
    let foreign: Vec<&str> = good.ids.iter().chain(&bad.ids).map(String::as_str).filter(|id| !ids.contains(id)).take(3).collect();
    if !foreign.is_empty() {
        return Err(format!(
            "{} or {} has answers to requests {} does not have ({}): they are another file's results; give an OUT of its own",
            output.display(),
            errors.display(),
            input.display(),
            foreign.join(", ")
        ));
    }
    good.trim()?;
    bad.trim()?;
    let done: HashSet<String> = good.ids.union(&bad.ids).cloned().collect();
    let failed_before = bad.ids.difference(&good.ids).count();
    let todo = to_run(&lines, &done, a.has("by-prefix"));
    if !done.is_empty() {
        eprintln!("glyd batch: {} of {} lines were answered by an earlier run; the other {} are sent now", done.len(), lines.len(), todo.len());
    }
    let status = |failed: usize| if failed > 0 { 2 } else { 0 };
    if todo.is_empty() {
        eprintln!(
            "glyd batch: every line of {} has its answer: {} in {}, {failed_before} in {}",
            input.display(),
            good.ids.len(),
            output.display(),
            errors.display()
        );
        return Ok(status(failed_before));
    }
    let (base, key) = match (&against, model) {
        (Some(u), _) => {
            let key = against_key;
            if key.is_none() && KEY_VARIABLES.iter().any(|k| env(k).is_some_and(|v| !v.is_empty())) {
                eprintln!(
                    "glyd batch: no key is sent to {} ({} are sent to no server unasked): --api-key-env NAME sends the key NAME holds",
                    crate::net::shown(u),
                    KEY_VARIABLES.join(", ")
                );
            }
            (u.clone(), key)
        }
        (None, Some(m)) => serve_here(a, m)?,
        (None, None) => return Err(USAGE.to_string()),
    };
    let c = client();
    // as many at once as the server runs, and as many again waiting in its queue, so that a place that comes free is taken at once
    let at_once = concurrency_of(&c, &base, key.as_deref());
    let in_flight = in_flight.unwrap_or_else(|| at_once.map_or(16, |n| 2 * n));
    // (an address is said without a user and password before its host)
    let shown = crate::net::shown(&base);
    eprintln!(
        "glyd batch: {} lines to {shown}, {in_flight} at once{}; answers to {}, failures to {}",
        todo.len(),
        at_once.map_or(String::new(), |n| format!(" (the server runs {n} at once)")),
        output.display(),
        errors.display()
    );
    let progress = Progress::new(lines.len(), done.len(), failed_before, false);
    let ask = |l: &Line, id: &str| ask_server(&c, &base, key.as_deref(), l, id);
    let ended = run(&todo, in_flight, &ask, &|d| std::thread::sleep(d), &good, &bad, &progress)?;
    if let Some(why) = ended.stopped {
        return Err(format!(
            "the run stopped: {}. {} of {} lines have their answer; run the same command again to go on from there",
            why.replace(&base, &shown),
            done.len() + ended.answered,
            lines.len()
        ));
    }
    let failed = failed_before + ended.failed;
    eprintln!(
        "glyd batch: done: {} lines answered in {}{}",
        lines.len() - failed,
        output.display(),
        if failed > 0 { format!(", {failed} failed (in {})", errors.display()) } else { String::new() }
    );
    Ok(status(failed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-batch-{}-{}", std::process::id(), random_hex(12)));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn chat(id: &str, text: &str) -> String {
        format!(
            r#"{{"custom_id":"{id}","method":"POST","url":"/v1/chat/completions","body":{{"model":"m","messages":[{{"role":"user","content":"{text}"}}],"max_tokens":4}}}}"#
        )
    }

    fn lines_of(p: &Path) -> Vec<Value> {
        std::fs::read_to_string(p).unwrap_or_default().lines().map(|l| json::parse(l).unwrap()).collect()
    }

    fn ids_of(p: &Path) -> Vec<String> {
        lines_of(p).iter().map(|v| v.get("custom_id").unwrap().as_str().unwrap().to_string()).collect()
    }

    /// A made-up server: each line answered 200 with a body that names it, but those whose custom_id begins `bad` (400).
    fn made_up(l: &Line, id: &str) -> Answer {
        let status = if l.custom_id.starts_with("bad") { 400 } else { 200 };
        Answer::Http { status, request_id: id.to_string(), body: format!("{{\"answer\":{}}}", js(&l.custom_id)), retry_after: None }
    }

    fn quiet(total: usize) -> Progress {
        Progress::new(total, 0, 0, true)
    }

    /// OUT and the errors file opened as a run opens them, a part of a line a stop left taken off.
    fn files(out: &Path, errors: &Path) -> (Results, Results) {
        let (mut o, mut e) = (Results::open(out).unwrap(), Results::open(errors).unwrap());
        o.trim().unwrap();
        e.trim().unwrap();
        (o, e)
    }

    fn answered_by(out: &Path, errors: &Path) -> HashSet<String> {
        let (o, e) = files(out, errors);
        o.ids.union(&e.ids).cloned().collect()
    }

    /// A file is read line by line: blank lines passed over, each request with its custom_id, its body's keys in the order written; a line the runner does
    /// not send has its reason; lines that are no request at all refuse the whole file, each named by its number.
    #[test]
    fn a_file_of_requests_is_read_and_its_faults_named() {
        let text = [
            chat("a", "hi"),
            String::new(),
            r#"{"custom_id":"b","method":"POST","url":"/v1/completions","body":{"zeta":1,"prompt":"x","alpha":2}}"#.into(),
            r#"{"custom_id":"c","method":"GET","url":"/v1/completions","body":{}}"#.into(),
            r#"{"custom_id":"d","method":"POST","url":"/v1/images","body":{}}"#.into(),
            r#"{"custom_id":"e","method":"POST","url":"/v1/completions","body":"text"}"#.into(),
            r#"{"custom_id":"f","method":"POST","url":"/v1/chat/completions","body":{"stream":true,"messages":[]}}"#.into(),
        ]
        .join("\n");
        let lines = read_lines(&text).unwrap();
        assert_eq!(lines.iter().map(|l| (l.n, l.custom_id.as_str())).collect::<Vec<_>>(), vec![(1, "a"), (3, "b"), (4, "c"), (5, "d"), (6, "e"), (7, "f")]);
        assert_eq!(lines[1].body, r#"{"zeta":1,"prompt":"x","alpha":2}"#);
        assert!(lines[..2].iter().all(|l| l.refused.is_none()));
        for (l, said) in lines[2..].iter().zip(["method \"GET\"", "url \"/v1/images\"", "body: a line's body is a JSON object", "stream:"]) {
            assert!(l.refused.as_deref().is_some_and(|r| r.starts_with(said)), "{l:?}");
        }
        let e = read_lines(&[chat("a", "x"), "not json".into(), "[1]".into(), r#"{"method":"POST"}"#.into(), chat("a", "y")].join("\n")).unwrap_err();
        for said in ["line 2 is not JSON", "line 3 is not a JSON object", "line 4 has no custom_id", "line 5's custom_id \"a\" is line 1's too"] {
            assert!(e.contains(said), "{said}: {e}");
        }
        let many = (0..20).map(|_| "x").collect::<Vec<_>>().join("\n");
        assert!(read_lines(&many).unwrap_err().ends_with("and 12 more"));
    }

    /// Every line is answered once, by its custom_id: a 2xx in OUT, another status in the errors file with the server's body, a line not sent in the errors
    /// file with its reason; the format is the batch output's.
    #[test]
    fn each_line_is_answered_once_by_its_custom_id_and_failures_go_to_the_errors_file() {
        let d = dir();
        let (out, errors) = (d.join("out.jsonl"), d.join("out.errors.jsonl"));
        assert_eq!(errors_beside(&out), errors);
        let mut text: Vec<String> = (0..40).map(|i| chat(&format!("r{i}"), "hi")).collect();
        text.push(chat("bad1", "x"));
        text.push(r#"{"custom_id":"nope","method":"POST","url":"/v1/images","body":{}}"#.into());
        let lines = read_lines(&text.join("\n")).unwrap();
        let todo = to_run(&lines, &HashSet::new(), false);
        let progress = quiet(lines.len());
        let (o, e) = files(&out, &errors);
        let ended = run(&todo, 8, &made_up, &|_| {}, &o, &e, &progress).unwrap();
        assert_eq!(ended, Ended { answered: 42, failed: 2, stopped: None });
        let mut good = ids_of(&out);
        good.sort();
        let mut want: Vec<String> = (0..40).map(|i| format!("r{i}")).collect();
        want.sort();
        assert_eq!(good, want);
        for v in lines_of(&out) {
            let id = v.get("id").unwrap().as_str().unwrap();
            assert!(id.starts_with("batch_req_") && id.len() == 34, "{id}");
            let r = v.get("response").unwrap();
            assert_eq!(r.get("status_code").unwrap().as_u64(), Some(200));
            assert_eq!(r.get("request_id").unwrap().as_str(), Some(id));
            assert_eq!(r.get("body").unwrap().get("answer").unwrap().as_str(), v.get("custom_id").unwrap().as_str());
            assert_eq!(v.get("error"), Some(&Value::Null));
        }
        let bad = lines_of(&errors);
        assert_eq!(bad.len(), 2);
        let by = |id: &str| bad.iter().find(|v| v.get("custom_id").unwrap().as_str() == Some(id)).unwrap().clone();
        assert_eq!(by("bad1").get("response").unwrap().get("status_code").unwrap().as_u64(), Some(400));
        let nope = by("nope");
        assert_eq!(nope.get("response"), Some(&Value::Null));
        assert_eq!(nope.get("error").unwrap().get("code").unwrap().as_str(), Some("invalid_request"));
        assert!(nope.get("error").unwrap().get("message").unwrap().as_str().unwrap().starts_with("url \"/v1/images\""));
        // (a body that is not JSON is kept as a string; one written over lines is one line)
        let l = result_line("batch_req_1", "x", 502, "r", "<html>bad gateway</html>");
        assert_eq!(json::parse(&l).unwrap().get("response").unwrap().get("body").unwrap().as_str(), Some("<html>bad gateway</html>"));
        let l = result_line("batch_req_1", "x", 200, "r", "{\n  \"a\": \"b\\nc\"\n}\n");
        assert!(!l.contains('\n') && json::parse(&l).unwrap().get("response").unwrap().get("body").unwrap().get("a").unwrap().as_str() == Some("b\nc"));
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A run that stops part way (the server went away; the process was killed in the middle of a line) and is started again sends only the lines neither
    /// file answers, writes no custom_id twice and leaves none out.
    #[test]
    fn a_stopped_run_goes_on_and_writes_no_line_twice() {
        let d = dir();
        let (out, errors) = (d.join("out.jsonl"), d.join("out.errors.jsonl"));
        let text: Vec<String> = (0..100).map(|i| if i % 10 == 3 { chat(&format!("bad{i}"), "x") } else { chat(&format!("r{i}"), "x") }).collect();
        let lines = read_lines(&text.join("\n")).unwrap();
        // the server goes away after 30 answers
        let count = AtomicUsize::new(0);
        let going = |l: &Line, id: &str| if count.fetch_add(1, Ordering::SeqCst) < 30 { made_up(l, id) } else { Answer::Lost("connection refused".into()) };
        let (o, e) = files(&out, &errors);
        let ended = run(&to_run(&lines, &HashSet::new(), false), 4, &going, &|_| {}, &o, &e, &quiet(100)).unwrap();
        drop((o, e));
        assert!(ended.stopped.as_deref().is_some_and(|s| s.contains("connection refused")), "{ended:?}");
        assert_eq!(ended.answered, 30);
        // and the kill came in the middle of the next line
        let mut f = std::fs::OpenOptions::new().append(true).open(&out).unwrap();
        f.write_all(br#"{"id":"batch_req_0123","custom_id":"r9"#).unwrap();
        drop(f);
        let done = answered_by(&out, &errors);
        assert_eq!(done.len(), 30);
        assert!(std::fs::read(&out).unwrap().ends_with(b"\n"), "the part of a line is taken off");
        let asked = Mutex::new(Vec::new());
        let again = |l: &Line, id: &str| {
            asked.lock().unwrap().push(l.custom_id.clone());
            made_up(l, id)
        };
        let (o, e) = files(&out, &errors);
        let ended = run(&to_run(&lines, &done, false), 4, &again, &|_| {}, &o, &e, &quiet(100)).unwrap();
        drop((o, e));
        assert_eq!((ended.answered, ended.stopped), (70, None));
        assert!(asked.lock().unwrap().iter().all(|id| !done.contains(id)), "a line answered before was sent again");
        let mut all = ids_of(&out);
        all.extend(ids_of(&errors));
        let unique: HashSet<&String> = all.iter().collect();
        assert_eq!((all.len(), unique.len()), (100, 100));
        assert_eq!(ids_of(&errors).len(), 10);
        // (a third run has nothing to send)
        assert!(to_run(&lines, &answered_by(&out, &errors), false).is_empty());
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A file that is not this runner's results is refused and left as it was, and so is one that ends in a part of a line that is not one of ours.
    #[test]
    fn a_file_that_is_not_results_is_not_cut() {
        let d = dir();
        let p = d.join("notes.txt");
        std::fs::write(&p, "my notes\nmore").unwrap();
        assert!(Results::open(&p).err().unwrap().contains("is not a file of this runner's results"));
        std::fs::write(&p, "{\"custom_id\":\"a\",\"error\":null}\nmore").unwrap();
        assert!(Results::open(&p).err().unwrap().contains("ends in a part of a line"));
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "{\"custom_id\":\"a\",\"error\":null}\nmore");
        assert!(Results::open(&d.join("none.jsonl")).unwrap().ids.is_empty());
        // (a line of ours cut off anywhere, its first bytes too, is taken off)
        std::fs::write(&p, "{\"custom_id\":\"a\",\"error\":null}\n{\"id\":\"bat").unwrap();
        let mut r = Results::open(&p).unwrap();
        assert_eq!((r.ids.clone(), r.trim().unwrap()), (HashSet::from(["a".to_string()]), true));
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "{\"custom_id\":\"a\",\"error\":null}\n");
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A server that answers 429 or 503 (busy, draining) is asked again after its Retry-After, and after five times its answer is written as it is.
    #[test]
    fn a_busy_server_is_asked_again() {
        let d = dir();
        let (out, errors) = (d.join("o.jsonl"), d.join("e.jsonl"));
        let lines = read_lines(&[chat("a", "x"), chat("busy", "y")].join("\n")).unwrap();
        let tries = Mutex::new(HashMap::<String, usize>::new());
        let waited = Mutex::new(Vec::new());
        let busy = |l: &Line, id: &str| {
            let n = {
                let mut t = tries.lock().unwrap();
                let n = t.entry(l.custom_id.clone()).or_default();
                *n += 1;
                *n
            };
            if l.custom_id == "busy" || n <= 2 {
                Answer::Http { status: 503, request_id: id.into(), body: "{\"error\":{}}".into(), retry_after: Some(3) }
            } else {
                made_up(l, id)
            }
        };
        let (o, e) = files(&out, &errors);
        let ended = run(&to_run(&lines, &HashSet::new(), false), 1, &busy, &|w| waited.lock().unwrap().push(w), &o, &e, &quiet(2)).unwrap();
        assert_eq!(ended, Ended { answered: 2, failed: 1, stopped: None });
        assert_eq!(tries.lock().unwrap()["a"], 3);
        assert_eq!(tries.lock().unwrap()["busy"], 1 + RETRIES as usize);
        assert!(waited.lock().unwrap().iter().all(|w| *w == Duration::from_secs(3)));
        assert_eq!((ids_of(&out), ids_of(&errors)), (vec!["a".to_string()], vec!["busy".to_string()]));
        assert_eq!(
            (backoff(1, None), backoff(3, None), backoff(9, None), backoff(1, Some(600))),
            (Duration::from_secs(1), Duration::from_secs(4), Duration::from_secs(16), Duration::from_secs(60))
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A line that a busy or draining server does not take while the run is ending has no result: it is in neither file, and the next run sends it. (A run
    /// stopped by SIGTERM drains its own server, which answers 503 to a line sent in that moment.)
    #[test]
    fn a_line_refused_as_the_run_ends_is_the_next_runs() {
        let d = dir();
        let (out, errors) = (d.join("o.jsonl"), d.join("e.jsonl"));
        let lines = read_lines(&[chat("gone", "x"), chat("late", "y")].join("\n")).unwrap();
        let both = std::sync::Barrier::new(2);
        let first = AtomicUsize::new(0);
        let ending = |l: &Line, id: &str| {
            if l.custom_id == "gone" {
                both.wait();
                return Answer::Lost("the server went away".into());
            }
            if first.fetch_add(1, Ordering::SeqCst) == 0 {
                both.wait();
            }
            Answer::Http { status: 503, request_id: id.into(), body: "{\"error\":{}}".into(), retry_after: None }
        };
        let (o, e) = files(&out, &errors);
        let wait = |_| std::thread::sleep(Duration::from_millis(100));
        let ended = run(&to_run(&lines, &HashSet::new(), false), 2, &ending, &wait, &o, &e, &quiet(2)).unwrap();
        assert!(ended.stopped.is_some_and(|w| w.contains("the server went away")));
        assert_eq!((ended.answered, ended.failed), (0, 0));
        assert_eq!(to_run(&lines, &answered_by(&out, &errors), false).len(), 2, "both are sent by the next run");
        std::fs::remove_dir_all(d).unwrap();
    }

    /// `--by-prefix` runs the lines whose prompts begin alike one after another (messages, prompts and inputs alike), the others in IN's order.
    #[test]
    fn by_prefix_puts_the_lines_that_begin_alike_together() {
        let text = [
            chat("1", "Long shared document. Question one"),
            chat("2", "Other text"),
            r#"{"custom_id":"3","method":"POST","url":"/v1/completions","body":{"prompt":"zz"}}"#.to_string(),
            chat("4", "Long shared document. Question two"),
            chat("5", "Other text again"),
        ]
        .join("\n");
        let lines = read_lines(&text).unwrap();
        let order = |p: bool| to_run(&lines, &HashSet::new(), p).iter().map(|l| l.custom_id.clone()).collect::<Vec<_>>();
        assert_eq!(order(false), ["1", "2", "3", "4", "5"]);
        assert_eq!(order(true), ["1", "4", "2", "5", "3"]);
    }

    /// The server a run starts here binds its port once itself (127.0.0.1, port 0: the system's choice) and is asked for its address in this process; the
    /// key is made for the run (never the environment's) and goes to that address alone, once the server has said it listens there. A squatter that took the
    /// port the runner used to pick and let go of (bound here and released, as it did) is sent nothing; the control at the end is what it was sent before.
    #[test]
    fn the_runs_own_server_is_found_in_this_process_and_a_squatter_gets_nothing() {
        use std::io::Read;
        let a = Args::from(["batch", "org/model", "in", "out", "--context", "4096", "--errors", "e", "--by-prefix", "--in-flight", "4"].map(String::from));
        let b = embedded_args(&a, "org/model");
        assert_eq!(b.pos, ["serve", "org/model"]);
        assert_eq!((b.flag("host"), b.flag("port")), (Some("127.0.0.1"), Some("0")), "this computer alone, and a port the server binds itself");
        assert_eq!(b.flag("context"), Some("4096"));
        assert!(["tls-cert", "tls-key", "tls-client-ca", "tls-client-auth"].iter().all(|f| b.flag(f) == Some("")), "plain HTTP, whatever the config file says");
        assert_eq!(crate::server::tls::Files::of(&|k| b.flag(k).map(str::to_string)).map(|f| f.is_none()), Ok(true));
        assert!(!b.has("api-key") && OWN.iter().all(|f| !b.has(f)), "{:?}", b.flags);
        let key = run_key();
        assert!(key.len() == 32 && key.chars().all(|c| c.is_ascii_hexdigit()) && key != run_key(), "{key}");
        // a squatter on the port the runner used to pick (a number it let go of, taken by another program before the server bound it): held here from
        // its own bind of port 0, never a number let go and bound again, which another test or program could take first
        let squatter = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let released = squatter.local_addr().unwrap().port();
        squatter.set_nonblocking(true).unwrap();
        // the run's server (the real handler over a made-up model, under the run's key), which says where it listens after a while
        let addr = crate::server::tests::serve_fake_with(crate::sched::tests::Fake::new(64, 32), None, 2, true, Some(&key), &[]);
        let asked = AtomicUsize::new(0);
        let listening = || (asked.fetch_add(1, Ordering::SeqCst) >= 3).then_some(addr);
        let base = wait_up(&listening, &|| true, &key).unwrap();
        assert_eq!(base, format!("http://{addr}"));
        assert!(asked.load(Ordering::SeqCst) >= 4, "nothing was sent before the server said where it listens");
        let line = read_lines(&chat("x", "hi")).unwrap().remove(0);
        assert!(matches!(ask_server(&client(), &base, Some(&key), &line, "batch_req_1"), Answer::Http { status: 200, .. }));
        assert!(matches!(squatter.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock), "the squatter was sent a connection");
        // (a server that ended before it listened, and an address that is not this computer's own, are refused, with nothing sent)
        assert!(wait_up(&|| None, &|| false, &key).unwrap_err().contains("ended before it listened"));
        assert!(wait_up(&|| Some("192.0.2.1:80".parse().unwrap()), &|| true, &key).unwrap_err().contains("not this computer's own"));
        // the control: what the runner did before, its first request to the port it let go of, was the squatter's, key and all
        let old = std::thread::spawn(move || {
            let _ = client().get(&format!("http://127.0.0.1:{released}/v1/models")).ok().map(|r| r.header("Authorization", "Bearer old-key").call());
        });
        squatter.set_nonblocking(false).unwrap();
        let (mut c, _) = squatter.accept().unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut got = vec![0u8; 4096];
        let n = c.read(&mut got).unwrap();
        assert!(String::from_utf8_lossy(&got[..n]).contains("Bearer old-key"));
        drop(c);
        old.join().unwrap();
    }

    /// A results file is never written through a symbolic link (another user of a shared directory could put one at its name, to a file of this user's):
    /// OUT that is a link is refused and its target left as it was; a file the run makes is this user's alone; and a name swapped for a link after the open
    /// changes nothing: the cut of a half-written line and the lines added go through the handle, to the file that was opened.
    #[cfg(unix)]
    #[test]
    fn a_results_file_is_never_written_through_a_link() {
        use std::os::unix::fs::PermissionsExt;
        let d = dir();
        let (victim, out) = (d.join("victim"), d.join("out.jsonl"));
        std::fs::write(&victim, "mine\n").unwrap();
        std::os::unix::fs::symlink(&victim, &out).unwrap();
        assert!(Results::open(&out).err().unwrap().contains("a symbolic link"));
        let input = d.join("in.jsonl");
        std::fs::write(&input, chat("a", "x") + "\n").unwrap();
        let a = Args::from(["batch", "--against", "http://127.0.0.1:9", input.to_str().unwrap(), out.to_str().unwrap()].map(String::from))
            .with(&["errors"], d.join("e.jsonl").to_string_lossy().into());
        assert!(go(&a).unwrap_err().contains("a symbolic link"));
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "mine\n");
        // a file the run makes: this user's alone
        let fresh = d.join("new.jsonl");
        drop(Results::open(&fresh).unwrap());
        assert_eq!(std::fs::metadata(&fresh).unwrap().permissions().mode() & 0o777, 0o600);
        // the name swapped for a link after the open: the cut and the next line go to the file that was opened, not to the link's target
        let (kept, half) = (d.join("kept.jsonl"), d.join("half.jsonl"));
        let whole = result_line("batch_req_1", "a", 200, "r", "{}");
        std::fs::write(&half, format!("{whole}\n{{\"id\":\"batch_req_2\",\"cus")).unwrap();
        let mut r = Results::open(&half).unwrap();
        std::fs::rename(&half, &kept).unwrap();
        std::os::unix::fs::symlink(&victim, &half).unwrap();
        assert!(r.trim().unwrap());
        r.add(&result_line("batch_req_3", "b", 200, "r", "{}")).unwrap();
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "mine\n", "nothing reached the link's target");
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), format!("{whole}\n{}\n", result_line("batch_req_3", "b", 200, "r", "{}")));
        // (and another user's file, or a directory, is not one to write: a directory here)
        assert!(Results::open(&d).err().unwrap().contains(&d.display().to_string()));
        std::fs::remove_dir_all(d).unwrap();
    }

    /// The key `--against` sends: only the variable `--api-key-env` names, or OPENAI_API_KEY to OpenAI's own API over https; never one kept for
    /// another server unasked; over https or to this computer, over plain http to another computer only with `--send-key-over-http`; refused in
    /// words that do not hold it.
    #[test]
    fn the_key_goes_where_it_is_asked_to_and_not_in_clear_text() {
        let env = |k: &str| match k {
            "OPENAI_API_KEY" => Some("sk-openai-secret".to_string()),
            "GLYD_API_KEY" => Some("glyd-secret".to_string()),
            "MINE" => Some("mine-secret".to_string()),
            "EMPTY" => Some(String::new()),
            _ => None,
        };
        let key = |url: &str, extra: &[&str]| {
            let mut w = vec!["batch", "--against", url];
            w.extend_from_slice(extra);
            w.extend_from_slice(&["in", "out"]);
            key_for(url, &Args::from(w.iter().map(|s| s.to_string())), &env)
        };
        // the environment's keys go nowhere unasked: OPENAI_API_KEY to OpenAI's API over https alone
        for url in ["http://10.0.0.5:8000", "https://example.com", "http://127.0.0.1:8000", "http://api.openai.com"] {
            assert_eq!(key(url, &[]), Ok(None), "{url}");
        }
        assert_eq!(key("https://api.openai.com/v1", &[]).unwrap().as_deref(), Some("sk-openai-secret"));
        assert_eq!(key("https://API.OpenAI.com", &[]).unwrap().as_deref(), Some("sk-openai-secret"));
        // the one named: over https anywhere, over http to this computer
        for url in ["https://example.com", "https://10.0.0.5:8443", "http://127.0.0.1:8000", "http://localhost:9", "http://[::1]:9", "http://127.9.9.9"] {
            assert_eq!(key(url, &["--api-key-env", "MINE"]).unwrap().as_deref(), Some("mine-secret"), "{url}");
        }
        // over plain http to another computer: refused, in words that do not hold the key, unless asked for in words
        for url in ["http://10.0.0.5:8000", "http://example.com", "http://[2001:db8::1]:80", "http://user:pw@example.com", "http://localhost.example.com"] {
            let e = key(url, &["--api-key-env", "MINE"]).unwrap_err();
            assert!(e.contains("plain http") && e.contains("--send-key-over-http") && !e.contains("mine-secret") && !e.contains("pw@"), "{url}: {e}");
            assert_eq!(key(url, &["--api-key-env", "MINE", "--send-key-over-http"]).unwrap().as_deref(), Some("mine-secret"), "{url}");
        }
        // a name that holds nothing
        for name in ["NOPE", "EMPTY"] {
            let e = key("https://example.com", &["--api-key-env", name]).unwrap_err();
            assert!(e.contains(&format!("--api-key-env {name}: {name} is not set")), "{e}");
        }
        // the key's flags with no --against
        let refused = |w: &[&str]| go(&Args::from(w.iter().map(|s| s.to_string()))).unwrap_err();
        assert!(refused(&["batch", "--api-key-env", "MINE", "m", "in", "out"]).contains("--api-key-env goes with --against"));
        assert!(refused(&["batch", "--send-key-over-http", "m", "in", "out"]).contains("--send-key-over-http goes with --against"));
    }

    /// Against a server with a key: with only OPENAI_API_KEY (the server's key) in the environment no key is sent (each line is refused 401 into the
    /// errors file); with `--api-key-env` naming it every line is answered. The key is in neither file, nor in a refusal.
    #[test]
    fn a_key_kept_for_another_server_is_not_sent_and_is_never_written() {
        let secret = "k-batch-secret-7f3a";
        let addr = crate::server::tests::serve_fake_with(crate::sched::tests::Fake::new(64, 32), None, 2, false, Some(secret), &[]);
        let base = format!("http://{addr}");
        let d = dir();
        let (input, out, errs) = (d.join("in.jsonl"), d.join("out.jsonl"), d.join("out.errors.jsonl"));
        let text: Vec<String> = (0..4)
            .map(|i| format!(r#"{{"custom_id":"q{i}","method":"POST","url":"/v1/completions","body":{{"prompt":"a b {i}","max_tokens":3,"temperature":0}}}}"#))
            .collect();
        std::fs::write(&input, text.join("\n") + "\n").unwrap();
        let args = |extra: &[&str]| {
            let mut w = vec!["batch", "--against", &base];
            w.extend_from_slice(extra);
            w.extend_from_slice(&[input.to_str().unwrap(), out.to_str().unwrap()]);
            Args::from(w.iter().map(|s| s.to_string()))
        };
        let env = |k: &str| (k == "OPENAI_API_KEY" || k == "MY_SERVER_KEY").then(|| secret.to_string());
        assert_eq!(go_with(&args(&[]), &env), Ok(2));
        assert_eq!((lines_of(&out).len(), lines_of(&errs).len()), (0, 4));
        assert!(lines_of(&errs).iter().all(|l| l.get("response").and_then(|r| r.get("status_code")).and_then(Value::as_u64) == Some(401)));
        std::fs::remove_file(&errs).unwrap();
        std::fs::remove_file(&out).unwrap();
        assert_eq!(go_with(&args(&["--api-key-env", "MY_SERVER_KEY"]), &env), Ok(0));
        assert_eq!(lines_of(&out).len(), 4);
        for f in [&out, &errs] {
            assert!(!std::fs::read_to_string(f).unwrap_or_default().contains(secret), "{}", f.display());
        }
        // a refusal says the address and the flag, not the key
        let far = Args::from(["batch", "--against", "http://192.0.2.1:8000", "--api-key-env", "MY_SERVER_KEY", "in", "out"].map(String::from));
        let e = go_with(&far, &env).unwrap_err();
        assert!(e.contains("plain http") && !e.contains(secret), "{e}");
        std::fs::remove_dir_all(d).unwrap();
    }

    /// On every system, a name swapped for another file after the open changes nothing this run writes: the cut of the half-written line and the next line
    /// go through the handle, to the file that was opened, and the file now at the name is left as it was. (On Windows the cut is what failed with an
    /// appending handle, "Access is denied".)
    #[test]
    fn a_name_swapped_after_the_open_changes_nothing() {
        let d = dir();
        let (half, kept, decoy) = (d.join("half.jsonl"), d.join("kept.jsonl"), d.join("decoy"));
        let whole = result_line("batch_req_1", "a", 200, "r", "{}");
        std::fs::write(&half, format!("{whole}\n{{\"id\":\"batch_req_2\",\"cus")).unwrap();
        std::fs::write(&decoy, "mine\n").unwrap();
        let mut r = Results::open(&half).unwrap();
        assert_eq!(r.ids, HashSet::from(["a".to_string()]));
        std::fs::rename(&half, &kept).unwrap();
        std::fs::rename(&decoy, &half).unwrap();
        assert!(r.trim().unwrap());
        r.add(&result_line("batch_req_3", "b", 200, "r", "{}")).unwrap();
        r.add(&result_line("batch_req_4", "c", 200, "r", "{}")).unwrap();
        assert_eq!(std::fs::read_to_string(&half).unwrap(), "mine\n", "the file now at the name is left as it was");
        let lines = [whole, result_line("batch_req_3", "b", 200, "r", "{}"), result_line("batch_req_4", "c", 200, "r", "{}")];
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), lines.join("\n") + "\n");
        drop(r);
        std::fs::remove_dir_all(d).unwrap();
    }

    /// On Windows, a link at a results file's name is refused through the open handle (opened as itself, FILE_FLAG_OPEN_REPARSE_POINT, and its attributes
    /// say it is a reparse point), its target left as it was. A file symbolic link where this account may make one (Developer Mode, or the privilege);
    /// else a directory junction, which any account may make (`mklink /J`): the name is refused either way. Which ran is said on the console.
    #[cfg(windows)]
    #[test]
    fn a_link_at_a_results_name_is_refused_on_windows() {
        use std::io::Write;
        let d = dir();
        let (victim, out) = (d.join("victim"), d.join("out.jsonl"));
        std::fs::write(&victim, "mine\n").unwrap();
        let said = match std::os::windows::fs::symlink_file(&victim, &out) {
            Ok(()) => {
                let e = Results::open(&out).err().unwrap();
                assert!(e.contains("a symbolic link"), "{e}");
                let input = d.join("in.jsonl");
                std::fs::write(&input, chat("a", "x") + "\n").unwrap();
                let a = Args::from(["batch", "--against", "http://127.0.0.1:9", input.to_str().unwrap(), out.to_str().unwrap()].map(String::from))
                    .with(&["errors"], d.join("e.jsonl").to_string_lossy().into());
                assert!(go(&a).unwrap_err().contains("a symbolic link"));
                "a file symbolic link"
            }
            Err(_) => {
                let (target, junction) = (d.join("target"), d.join("out-junction.jsonl"));
                std::fs::create_dir(&target).unwrap();
                let made = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(&junction).arg(&target).output().unwrap();
                assert!(made.status.success(), "mklink /J: {}", String::from_utf8_lossy(&made.stderr));
                assert!(Results::open(&junction).is_err(), "a junction at the name is refused");
                assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0, "nothing was written through the junction");
                std::fs::remove_dir(&junction).unwrap();
                "a directory junction (this account may not make a file symbolic link)"
            }
        };
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "mine\n");
        let _ = writeln!(std::io::stderr(), "\nbatch::tests::a_link_at_a_results_name_is_refused_on_windows: {said} refused");
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Through a server (the real handler and scheduler over a made-up model, as `--against` sends them and as the model loaded here is sent them), each
    /// line's body in OUT is the HTTP API's own answer to the same request at temperature 0, and the request id the server answered with is the line's.
    #[test]
    fn through_a_server_the_answers_are_the_http_apis() {
        let addr = crate::server::tests::serve_fake(crate::sched::tests::Fake::new(64, 32), None, 4);
        let base = format!("http://{addr}");
        let d = dir();
        let (input, out) = (d.join("in.jsonl"), d.join("out.jsonl"));
        let bodies: Vec<(&str, String)> = (0..12)
            .map(|i| {
                if i % 2 == 0 {
                    ("/v1/completions", format!(r#"{{"prompt":"a b c {i}","max_tokens":5,"temperature":0}}"#))
                } else {
                    ("/v1/chat/completions", format!(r#"{{"messages":[{{"role":"user","content":"hi {i}"}}],"max_tokens":5,"temperature":0}}"#))
                }
            })
            .collect();
        let text: Vec<String> =
            bodies.iter().enumerate().map(|(i, (url, b))| format!(r#"{{"custom_id":"q{i}","method":"POST","url":"{url}","body":{b}}}"#)).collect();
        std::fs::write(&input, text.join("\n") + "\n").unwrap();
        let a = Args::from(["batch", "--against", &base, input.to_str().unwrap(), out.to_str().unwrap()].map(String::from));
        assert_eq!(go(&a), Ok(0));
        let answers = lines_of(&out);
        assert_eq!(answers.len(), 12);
        let content = |v: &Value| {
            let c = v.get("choices").unwrap().as_array().unwrap()[0].clone();
            c.get("text").or_else(|| c.get("message").and_then(|m| m.get("content"))).unwrap().clone()
        };
        for (i, (url, b)) in bodies.iter().enumerate() {
            let line = answers.iter().find(|v| v.get("custom_id").unwrap().as_str() == Some(&format!("q{i}"))).unwrap();
            let (status, direct) = crate::server::tests::call(addr, url, b);
            assert_eq!(status, 200);
            let direct = json::parse(&direct).unwrap();
            let body = line.get("response").unwrap().get("body").unwrap();
            assert_eq!(content(body), content(&direct), "q{i}");
            assert_eq!(body.get("usage"), direct.get("usage"), "q{i}");
            assert_eq!(body.get("object"), direct.get("object"));
            let rid = line.get("response").unwrap().get("request_id").unwrap().as_str().unwrap();
            assert_eq!(rid, line.get("id").unwrap().as_str().unwrap(), "the server answered with the id it was sent");
        }
        // a second run with the same files has nothing to send, and says so with the same status
        assert_eq!(go(&a), Ok(0));
        assert_eq!(lines_of(&out).len(), 12);
        // the command's own refusals: its words, a flag of the model with --against, three files of one name
        let refused = |w: &[&str]| go(&Args::from(w.iter().map(|s| s.to_string()))).unwrap_err();
        assert!(refused(&["batch", "in.jsonl", "out.jsonl"]).starts_with("glyd batch MODEL"));
        assert!(refused(&["batch", "--against", &base, "--context", "4096", "in", "out"]).contains("--context is a flag of the model loaded here"));
        assert!(refused(&["batch", "--against", &base, "same", "same"]).contains("three files"));
        assert!(refused(&["batch", "--against", "localhost:8000", "in", "out"]).contains("a server's address"));
        std::fs::remove_dir_all(d).unwrap();
    }
}
