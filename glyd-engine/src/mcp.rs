//! The Model Context Protocol as a client: the tool servers an operator lists in the config file (`[mcp]`, docs/config.md), started or connected to and kept so
//! (`Set`), their tools, and a call of one (`Server::call`). A server is a program that speaks JSON-RPC a line at a time on its standard input and output, or
//! an address that takes each message as an HTTP POST and answers in JSON or as server-sent events (the protocol's "streamable HTTP"). What a request's loop
//! does with the tools is src/server/toolrun.rs.
//!
//! Nothing here reads a request: a program, its arguments, an address, a header come from the config file alone. A program is started as it is written there,
//! through no shell, with a short environment (`KEPT`, and what the file names); an address is asked at that address, a redirect is not followed; a tool that the
//! file does not allow by name (or by `"*"`) is not offered and cannot be called. An answer is held to `ANSWER_MOST` bytes while it is read.
//!
//! The threads of a program's pipes, the bound of a line and the wait before a program is started again are after llama.cpp's server-mcp.cpp (MIT).

use crate::tools::obj;
use glyd_gpu::json::{self, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

/// The other side: Glyd as a tool server (`glyd mcp`).
pub mod serve;

/// The protocol's version this client asks for, and those it speaks.
const VERSION: &str = "2025-06-18";
const VERSIONS: [&str; 3] = [VERSION, "2025-03-26", "2024-11-05"];

/// The most bytes of one message of a server.
const ANSWER_MOST: usize = 8 << 20;

/// How long a server may take to be ready and list its tools (a program may fetch itself the first time).
const READY_MOST: Duration = Duration::from_secs(60);

/// How long until a server that ended, or could not be reached, is tried again: the first wait, doubled to the most.
const AGAIN_FIRST: Duration = Duration::from_secs(5);
const AGAIN_MOST: Duration = Duration::from_secs(60);

/// How often a wait for an answer looks at whether it is still wanted.
const TICK: Duration = Duration::from_millis(100);

/// The most tools of a server, and the most pages its list may come in.
const TOOLS_MOST: usize = 1024;
const PAGES_MOST: usize = 64;

/// The variables of Glyd's own environment that a program is started with: where programs and the account's files are, the language, the system's folders.
const KEPT: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TMPDIR",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "USERNAME",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
];

/// The variable by which `glyd service` tells a model's server, which it starts with no config file, the file its tool servers are in.
pub const FROM_FILE: &str = "GLYD_ENGINE_TOOLS_CONFIG";

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Text of a server's on one line of the log: no control characters, and not long.
pub fn shown(t: &str) -> String {
    t.chars().map(|c| if c.is_control() { ' ' } else { c }).take(200).collect()
}

// ---- the config file's [mcp] ----------------------------------------------------------------------------------------------------------------------------

/// A value of the file that is not said again (a header's, a variable's).
#[derive(Clone, PartialEq)]
pub struct Secret(String);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("(set)")
    }
}

/// How a server is reached.
#[derive(Clone, Debug, PartialEq)]
pub enum Way {
    Program { command: String, args: Vec<String>, env: Vec<(String, Secret)>, pass_env: Vec<String>, cwd: Option<PathBuf> },
    Address { url: String, headers: Vec<(String, Secret)>, token_env: Option<String> },
}

/// `[mcp.servers.NAME]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ServerCfg {
    pub name: String,
    pub way: Way,
    /// The tools the model may call, by the server's names for them; `*` is every one.
    pub tools: Vec<String>,
    /// How long one call may take.
    pub timeout: Duration,
}

/// `[mcp]`: the bounds of one request's calls, and the servers.
#[derive(Clone, Debug, PartialEq)]
pub struct Cfg {
    pub max_calls: usize,
    pub max_seconds: u64,
    pub max_bytes: usize,
    pub servers: Vec<ServerCfg>,
}

fn whole(v: &toml::Value, from: i64, to: i64) -> Result<i64, String> {
    v.as_integer().filter(|n| (from..=to).contains(n)).ok_or_else(|| format!("a whole number from {from} to {to}"))
}

fn text(v: &toml::Value) -> Result<String, String> {
    v.as_str().filter(|s| !s.is_empty() && !s.contains('\0')).map(str::to_string).ok_or_else(|| "a string that is not empty".to_string())
}

fn texts(v: &toml::Value) -> Result<Vec<String>, String> {
    let list = v.as_array().map(|a| a.iter().map(|x| x.as_str().filter(|s| !s.contains('\0')).map(str::to_string)).collect::<Option<Vec<_>>>());
    list.flatten().ok_or_else(|| "a list of strings".to_string())
}

fn pairs(v: &toml::Value) -> Result<Vec<(String, Secret)>, String> {
    let t = v.as_table().ok_or("a table of strings")?;
    t.iter().map(|(k, x)| Ok((k.clone(), Secret(x.as_str().filter(|s| !s.contains('\0')).ok_or("a table of strings")?.to_string())))).collect()
}

/// The name of an environment variable that a server may be given: not one of Glyd's own, whose keys no tool server is told.
fn variable(name: &str) -> Result<(), String> {
    let up = name.to_ascii_uppercase();
    if up.starts_with("GLYD_") || up == "VLLM_API_KEY" {
        return Err(format!("the names of variables that are not Glyd's own ({name} is)"));
    }
    if name.is_empty() || name.contains(['=', '\0']) {
        return Err("the names of environment variables".to_string());
    }
    Ok(())
}

/// A header of a request: a name of the characters one may have and not one the protocol sets, and a value of visible characters.
fn header(name: &str, value: &str) -> Result<(), String> {
    let own = ["accept", "content-type", "content-length", "transfer-encoding", "host", "connection", "mcp-session-id", "mcp-protocol-version"];
    if name.is_empty()
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
        || own.contains(&name.to_ascii_lowercase().as_str())
    {
        return Err(format!("headers that the protocol does not set itself ({} is not one)", shown(name)));
    }
    if !value.bytes().all(|b| (0x20..0x7f).contains(&b)) {
        return Err(format!("values of visible characters ({name}'s is not)"));
    }
    Ok(())
}

/// A path of the file as it is used: from the file's own directory where it is written as one that is not absolute. A bare name is looked for in PATH.
fn placed(p: String, dir: &Path) -> String {
    if Path::new(&p).is_absolute() || !p.contains(['/', '\\']) {
        return p;
    }
    dir.join(p).to_string_lossy().into_owned()
}

impl Cfg {
    /// `[mcp]` read (`at`: the file, for the errors; `dir`: its directory).
    pub fn parse(t: &toml::Table, at: &str, dir: &Path) -> Result<Cfg, String> {
        let mut c = Cfg { max_calls: 16, max_seconds: 300, max_bytes: 256 << 10, servers: Vec::new() };
        for (k, v) in t {
            let wrong = |holds: String| format!("{at}: [mcp] {k}: it holds {holds}");
            match k.as_str() {
                "max_calls" => c.max_calls = whole(v, 1, 1000).map_err(wrong)? as usize,
                "max_seconds" => c.max_seconds = whole(v, 1, 86_400).map_err(wrong)? as u64,
                "max_bytes" => c.max_bytes = whole(v, 1024, 64 << 20).map_err(wrong)? as usize,
                "servers" => {
                    let all = v.as_table().ok_or_else(|| wrong("a section for each server, as [mcp.servers.NAME]".to_string()))?;
                    for (name, s) in all {
                        c.servers.push(ServerCfg::parse(name, s, at, dir)?);
                    }
                }
                _ => return Err(format!("{at}: [mcp] {k}: not a key of the config file. glyd config schema lists the keys")),
            }
        }
        Ok(c)
    }

    /// What the environment must have for the servers: the variables of `token_env` that are not set.
    pub fn check(&self, env: &dyn Fn(&str) -> Option<String>) -> Result<(), String> {
        for s in &self.servers {
            if let Way::Address { token_env: Some(k), .. } = &s.way {
                let v = env(k).filter(|v| !v.is_empty()).ok_or_else(|| format!("[mcp.servers.{}] token_env: {k} is not set", s.name))?;
                header("authorization", &v).map_err(|_| format!("[mcp.servers.{}] token_env: {k} holds no token", s.name))?;
            }
        }
        Ok(())
    }

    /// Why a server that listens on `host` does not start with these tool servers: others can reach it and it has no API key.
    pub fn refusal(&self, host: &str, has_key: bool) -> Option<String> {
        if self.servers.is_empty() || has_key || crate::server::is_loopback_addr(host) {
            return None;
        }
        Some(format!("the config file has tool servers ([mcp.servers]), and {host} is not this computer's own address: that needs an API key (GLYD_API_KEY=KEY in the environment), with --insecure-no-auth too"))
    }
}

impl ServerCfg {
    fn parse(name: &str, v: &toml::Value, at: &str, dir: &Path) -> Result<ServerCfg, String> {
        let label = format!("{at}: [mcp.servers.{name}]");
        let fine = name.len() <= 32 && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b)) && !name.contains("__");
        if !fine || name.is_empty() || name.starts_with('_') || name.ends_with('_') {
            return Err(format!("{label}: a server's name is up to 32 letters, digits, - and single _ between them"));
        }
        let t = v.as_table().ok_or_else(|| format!("{label}: a server's section is a table of its keys"))?;
        let (mut command, mut args, mut env, mut pass_env, mut cwd) = (None, Vec::new(), Vec::new(), Vec::new(), None);
        let (mut url, mut headers, mut token_env) = (None, Vec::new(), None);
        let (mut tools, mut timeout) = (Vec::new(), Duration::from_secs(30));
        for (k, v) in t {
            let wrong = |holds: String| format!("{label} {k}: it holds {holds}");
            match k.as_str() {
                "command" => command = Some(placed(text(v).map_err(wrong)?, dir)),
                "args" => args = texts(v).map_err(wrong)?,
                "env" => {
                    env = pairs(v).map_err(wrong)?;
                    env.iter().try_for_each(|(k, _)| variable(k)).map_err(wrong)?;
                }
                "pass_env" => {
                    pass_env = texts(v).map_err(wrong)?;
                    pass_env.iter().try_for_each(|k| variable(k)).map_err(wrong)?;
                }
                "cwd" => cwd = Some(dir.join(text(v).map_err(wrong)?)),
                "url" => {
                    let u = text(v).map_err(wrong)?;
                    let host = u.strip_prefix("https://").or_else(|| u.strip_prefix("http://")).filter(|h| !h.is_empty() && !h.starts_with('/'));
                    if host.is_none() || u.chars().any(|c| c.is_whitespace() || c.is_control()) {
                        return Err(wrong("an http:// or https:// address".to_string()));
                    }
                    url = Some(u);
                }
                "headers" => {
                    headers = pairs(v).map_err(wrong)?;
                    headers.iter().try_for_each(|(k, x)| header(k, &x.0)).map_err(wrong)?;
                }
                "token_env" => {
                    let k = text(v).map_err(wrong)?;
                    variable(&k).map_err(wrong)?;
                    token_env = Some(k);
                }
                "tools" => tools = texts(v).map_err(wrong)?,
                "timeout" => timeout = Duration::from_secs(whole(v, 1, 3600).map_err(wrong)? as u64),
                _ => return Err(format!("{label} {k}: not a key of the config file. glyd config schema lists the keys")),
            }
        }
        let way = match (command, url) {
            (Some(command), None) if headers.is_empty() && token_env.is_none() => Way::Program { command, args, env, pass_env, cwd },
            (None, Some(url)) if args.is_empty() && env.is_empty() && pass_env.is_empty() && cwd.is_none() => Way::Address { url, headers, token_env },
            (Some(_), Some(_)) | (None, None) => return Err(format!("{label}: it has a `command` (a program) or a `url` (an address), one of the two")),
            (Some(_), None) => return Err(format!("{label}: `headers` and `token_env` go with a `url`")),
            (None, Some(_)) => return Err(format!("{label}: `args`, `env`, `pass_env` and `cwd` go with a `command`")),
        };
        Ok(ServerCfg { name: name.to_string(), way, tools, timeout })
    }

    fn allows(&self, tool: &str) -> bool {
        self.tools.iter().any(|t| t == "*" || t == tool)
    }
}

// ---- a message and its answer ---------------------------------------------------------------------------------------------------------------------------

/// Why a message has no result.
#[derive(Clone, Debug, PartialEq)]
pub enum Fault {
    /// The server cannot be talked to (why, for the log): it ended, it does not answer the connection.
    Down(String),
    /// No answer in the time there was.
    Late,
    /// The answer is no longer wanted.
    Stopped,
    /// The server answered with an error, in its words.
    Said(String),
    /// The server no longer knows the session (HTTP's 404).
    Session,
}

type Answer = Result<Value, Fault>;

fn message(id: Option<u64>, method: &str, params: Value) -> String {
    let mut m = vec![("jsonrpc", Value::from("2.0"))];
    m.extend(id.map(|i| ("id", Value::from(i))));
    m.push(("method", Value::from(method)));
    m.push(("params", params));
    json::to_compact(&obj(m))
}

/// The answer to the request `id` (None: one whose id could not be read): its result, or the code and the words of an error, and what goes with them.
fn reply(id: Option<&Value>, r: Result<Value, (i32, String, Option<Value>)>) -> String {
    let mut m = vec![("jsonrpc", Value::from("2.0"))];
    m.extend(id.map(|i| ("id", i.clone())));
    m.push(match r {
        Ok(v) => ("result", v),
        Err((code, words, data)) => {
            let mut e = vec![("code", Value::Number(code.to_string())), ("message", Value::from(words.as_str()))];
            e.extend(data.map(|d| ("data", d)));
            ("error", obj(e))
        }
    });
    json::to_compact(&obj(m))
}

/// What a message of a server says of the request it answers: its result, or its error.
fn answer_of(v: &Value) -> Answer {
    match (v.get("result"), v.get("error")) {
        (Some(r), _) => Ok(r.clone()),
        (None, Some(e)) => Err(Fault::Said(e.get("message").and_then(Value::as_str).unwrap_or("an error with no message").to_string())),
        (None, None) => Err(Fault::Said("an answer with neither a result nor an error".to_string())),
    }
}

/// The answer that comes on `rx`, waited for until `until`, `tick` asked meanwhile whether it is still wanted.
fn wait(rx: &Receiver<Answer>, until: Instant, tick: &mut dyn FnMut() -> bool) -> Answer {
    loop {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Fault::Late);
        }
        match rx.recv_timeout(left.min(TICK)) {
            Ok(a) => return a,
            Err(RecvTimeoutError::Timeout) if !tick() => return Err(Fault::Stopped),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(Fault::Down("it ended".to_string())),
        }
    }
}

// ---- a program ------------------------------------------------------------------------------------------------------------------------------------------

/// The requests that wait for an answer, by their ids; None once the program has closed its output.
type Waiting = Arc<Mutex<Option<HashMap<u64, Sender<Answer>>>>>;

/// A program that runs, and its pipes.
struct Program {
    child: Mutex<std::process::Child>,
    to: SyncSender<String>,
    /// Since when the message being written waits for the program to read it; none between two messages.
    writes: Arc<Mutex<Option<Instant>>>,
    waiting: Waiting,
    /// The end of what it wrote on its standard error, for the log where it ends.
    said: Arc<Mutex<Vec<u8>>>,
}

/// Each line of `r` given to `each` (None: a line past `ANSWER_MOST` bytes, which is not kept), to its end.
fn lines(r: impl Read, mut each: impl FnMut(Option<&[u8]>)) {
    let mut r = BufReader::new(r);
    let (mut line, mut over) = (Vec::new(), false);
    loop {
        let (used, ended) = match r.fill_buf() {
            Ok([]) => return,
            Ok(b) => {
                let end = b.iter().position(|&c| c == b'\n');
                if !over {
                    line.extend_from_slice(&b[..end.unwrap_or(b.len())]);
                }
                (end.map_or(b.len(), |i| i + 1), end.is_some())
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        r.consume(used);
        if line.len() > ANSWER_MOST {
            (line, over) = (Vec::new(), true);
        }
        if ended {
            each((!over).then_some(&line));
            line.clear();
            over = false;
        }
    }
}

impl Program {
    fn start(way: &Way) -> Result<Program, String> {
        let Way::Program { command, args, env, pass_env, cwd } = way else { return Err("not a program".to_string()) };
        let mut c = std::process::Command::new(command);
        c.args(args).env_clear();
        for k in KEPT.iter().copied().chain(pass_env.iter().map(String::as_str)) {
            if let Some(v) = std::env::var_os(k) {
                c.env(k, v);
            }
        }
        c.envs(env.iter().map(|(k, v)| (k, &v.0)));
        if let Some(d) = cwd {
            c.current_dir(d);
        }
        // (a process group of its own, so that what it starts ends with it)
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut c, 0);
        // (CREATE_NO_WINDOW)
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
        let piped = std::process::Stdio::piped;
        let mut child = c.stdin(piped()).stdout(piped()).stderr(piped()).spawn().map_err(|e| format!("{command}: {e}"))?;
        let (Some(mut input), Some(output), Some(errors)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else {
            return Err(format!("{command}: no pipes"));
        };
        let (to, lines_out) = std::sync::mpsc::sync_channel::<String>(64);
        let waiting: Waiting = Arc::new(Mutex::new(Some(HashMap::new())));
        let said = Arc::new(Mutex::new(Vec::new()));
        let writes: Arc<Mutex<Option<Instant>>> = Arc::default();
        let since = writes.clone();
        std::thread::spawn(move || {
            for l in lines_out {
                *held(&since) = Some(Instant::now());
                if input.write_all(l.as_bytes()).and_then(|_| input.write_all(b"\n")).and_then(|_| input.flush()).is_err() {
                    return;
                }
                *held(&since) = None;
            }
        });
        let (w, back) = (waiting.clone(), to.clone());
        std::thread::spawn(move || {
            lines(output, |l| Program::read(l, &w, &back));
            // (its output is closed: whoever waits is told so, and nobody waits from here on)
            *held(&w) = None;
        });
        let tail = said.clone();
        std::thread::spawn(move || {
            lines(errors, |l| {
                let mut t = held(&tail);
                t.extend_from_slice(l.unwrap_or_default());
                t.push(b' ');
                let over = t.len().saturating_sub(4096);
                t.drain(..over);
            })
        });
        Ok(Program { child: Mutex::new(child), to, writes, waiting, said })
    }

    /// A line of the program's output: an answer goes to who waits for it; a request of the program's is answered (`ping`, and nothing else is done here); a
    /// line that is no message is passed over.
    fn read(line: Option<&[u8]>, waiting: &Waiting, back: &SyncSender<String>) {
        let Some(line) = line else {
            // (whose answer it was cannot be told: all that wait are told)
            let all: Vec<_> = held(waiting).as_mut().map(|w| w.drain().collect()).unwrap_or_default();
            for (_, tx) in all {
                let _ = tx.send(Err(Fault::Said(format!("an answer of more than {ANSWER_MOST} bytes"))));
            }
            return;
        };
        let Some(v) = std::str::from_utf8(line).ok().and_then(|l| json::parse(l.trim()).ok()) else { return };
        let id = v.get("id").filter(|i| **i != Value::Null);
        match (v.get("method").and_then(Value::as_str), id) {
            (Some(m), Some(id)) => {
                let r = match m {
                    "ping" => Ok(Value::Object(Vec::new())),
                    _ => Err((-32601, "this client does not do that".to_string(), None)),
                };
                let _ = back.try_send(reply(Some(id), r));
            }
            (None, Some(id)) => {
                let who = id.as_u64().and_then(|i| held(waiting).as_mut()?.remove(&i));
                if let Some(tx) = who {
                    let _ = tx.send(answer_of(&v));
                }
            }
            (_, None) => {}
        }
    }

    fn ask(&self, id: u64, method: &str, params: Value, until: Instant, tick: &mut dyn FnMut() -> bool) -> Answer {
        let (tx, rx) = std::sync::mpsc::channel();
        match held(&self.waiting).as_mut() {
            Some(w) => w.insert(id, tx),
            None => return Err(Fault::Down("it ended".to_string())),
        };
        if self.to.try_send(message(Some(id), method, params)).is_err() {
            // (a full input fails this call alone; a program that has not read one message for READY_MOST counts as ended, so that `keep` starts it anew)
            let stuck = held(&self.writes).is_some_and(|t| t.elapsed() > READY_MOST);
            let mut w = held(&self.waiting);
            if stuck {
                *w = None;
                return Err(Fault::Down("it does not read its input".to_string()));
            }
            w.as_mut().map(|w| w.remove(&id));
            return Err(Fault::Said("it has too many calls waiting: try again".to_string()));
        }
        let r = wait(&rx, until, tick);
        if matches!(r, Err(Fault::Late | Fault::Stopped)) {
            held(&self.waiting).as_mut().map(|w| w.remove(&id));
        }
        r
    }

    /// The end of what it wrote on its standard error, on one line.
    fn last_words(&self) -> String {
        shown(String::from_utf8_lossy(&held(&self.said)).trim())
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let mut c = held(&self.child);
        #[cfg(unix)]
        {
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            // SAFETY: kill sends a signal to the group the program was started as the first of; the program has not been waited for, so its id is still its own.
            unsafe { kill(-(c.id() as i32), 9) };
        }
        let _ = c.kill();
        let _ = c.wait();
    }
}

// ---- an address -----------------------------------------------------------------------------------------------------------------------------------------

/// An address that is asked, and the session it gave.
struct Address {
    url: String,
    headers: Vec<(String, String)>,
    client: crate::net::Client,
    session: Mutex<(Option<String>, Option<&'static str>)>,
    down: AtomicBool,
}

impl Address {
    fn of(way: &Way) -> Result<Address, String> {
        let Way::Address { url, headers, token_env } = way else { return Err("not an address".to_string()) };
        let mut headers: Vec<(String, String)> = headers.iter().map(|(k, v)| (k.clone(), v.0.clone())).collect();
        if let Some(k) = token_env {
            headers.push(("Authorization".to_string(), format!("Bearer {}", std::env::var(k).map_err(|_| format!("{k} is not set"))?)));
        }
        // (no redirect is followed: the address is the operator's)
        let client = crate::net::Client::new(|b| b.http_status_as_error(false).max_redirects(0));
        Ok(Address { url: url.clone(), headers, client, session: Mutex::new((None, None)), down: AtomicBool::new(false) })
    }

    /// One message posted, and the answer to `id` read (None: a notification, which has none).
    fn post(&self, id: Option<u64>, body: &str, left: Duration) -> Answer {
        let down = |e: String| {
            self.down.store(true, Ordering::Relaxed);
            Fault::Down(e)
        };
        let mut req = self.client.post(&self.url).map_err(|e| down(e.to_string()))?.config().timeout_global(Some(left)).build();
        for (k, v) in &self.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let (session, version) = held(&self.session).clone();
        if let Some(s) = &session {
            req = req.header("Mcp-Session-Id", s.as_str());
        }
        if let Some(v) = version {
            req = req.header("MCP-Protocol-Version", v);
        }
        let sent = req.header("Content-Type", "application/json").header("Accept", "application/json, text/event-stream").send(body);
        let mut r = match sent {
            Ok(r) => r,
            Err(ureq::Error::Timeout(_)) => return Err(Fault::Late),
            Err(e) => return Err(down(e.to_string())),
        };
        match r.status().as_u16() {
            200..=299 => {}
            300..=399 => return Err(Fault::Said("it answered with a redirect, which is not followed".to_string())),
            404 if session.is_some() => return Err(Fault::Session),
            code => return Err(Fault::Said(format!("it answered {code}"))),
        }
        let Some(id) = id else { return Ok(Value::Null) };
        let given = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
        if let (None, Some(s)) = (&session, given("mcp-session-id")) {
            held(&self.session).0 = Some(s);
        }
        let events = given("content-type").is_some_and(|t| t.trim_start().to_ascii_lowercase().starts_with("text/event-stream"));
        let mut body = r.body_mut().as_reader().take(ANSWER_MOST as u64 + 1);
        let ours = |text: &str| -> Option<Answer> {
            let v = json::parse(text.trim()).ok()?;
            let one = |v: &Value| (v.get("method").is_none() && v.get("id").and_then(Value::as_u64) == Some(id)).then(|| answer_of(v));
            v.as_array().map_or_else(|| one(&v), |l| l.iter().find_map(one))
        };
        let short = |e: std::io::Error| if e.kind() == std::io::ErrorKind::TimedOut { Fault::Late } else { Fault::Said(format!("its answer broke off: {e}")) };
        if !events {
            let mut t = Vec::new();
            body.read_to_end(&mut t).map_err(short)?;
            if t.len() > ANSWER_MOST {
                return Err(Fault::Said(format!("an answer of more than {ANSWER_MOST} bytes")));
            }
            return ours(&String::from_utf8_lossy(&t)).unwrap_or_else(|| Err(Fault::Said("an answer that is not the protocol's".to_string())));
        }
        // (events until the one that answers: each one's data lines joined)
        let (mut r, mut data, mut line) = (BufReader::new(body), String::new(), Vec::new());
        loop {
            line.clear();
            if r.read_until(b'\n', &mut line).map_err(short)? == 0 {
                return ours(&data).unwrap_or_else(|| Err(Fault::Said("its answer ended without the result".to_string())));
            }
            let l = String::from_utf8_lossy(&line);
            let l = l.trim_end_matches(['\n', '\r']);
            if let Some(d) = l.strip_prefix("data:") {
                data.push_str(d.strip_prefix(' ').unwrap_or(d));
                data.push('\n');
            } else if l.is_empty() {
                if let Some(a) = ours(&data) {
                    return a;
                }
                data.clear();
            }
        }
    }

    /// `post` on a thread of its own, so that who waits can stop waiting.
    fn ask(self: &Arc<Self>, id: u64, method: &str, params: Value, until: Instant, tick: &mut dyn FnMut() -> bool) -> Answer {
        let (tx, rx) = std::sync::mpsc::channel();
        let (me, body, left) = (self.clone(), message(Some(id), method, params), until.saturating_duration_since(Instant::now()));
        if left.is_zero() {
            return Err(Fault::Late);
        }
        std::thread::Builder::new()
            .name("glyd-tool".into())
            .spawn(move || tx.send(me.post(Some(id), &body, left)))
            .map_err(|e| Fault::Said(format!("no thread to ask it from: {e}")))?;
        wait(&rx, until, tick)
    }
}

// ---- a server -------------------------------------------------------------------------------------------------------------------------------------------

enum Link {
    Program(Program),
    Address(Arc<Address>),
}

/// One tool of a server's list: its name there, the name the model is told, what it does, and its arguments' schema.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub told: String,
    pub description: String,
    pub schema: Value,
}

/// The name a model is told a server's tool by: both names with two underscores between, of the characters and the length a function's name may have.
pub fn told(server: &str, tool: &str) -> String {
    format!("{server}__{tool}").chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(64).collect()
}

/// What a tool gave: its text, and whether it says that it failed.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub text: String,
    pub failed: bool,
}

/// The text of a call's result: its text parts and its resources' text, a line between; a part that is not text is named; a result of structured content alone
/// is that, as JSON.
fn output_of(r: &Value) -> Output {
    let mut parts: Vec<String> = Vec::new();
    for p in r.get("content").and_then(Value::as_array).unwrap_or(&[]) {
        let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        parts.push(match p.get("type").and_then(Value::as_str) {
            Some("text") => s(p, "text").unwrap_or_default(),
            Some("resource") => p.get("resource").and_then(|x| s(x, "text").or_else(|| Some(format!("[resource: {}]", s(x, "uri")?)))).unwrap_or_default(),
            Some("resource_link") => format!("[resource: {}]", s(p, "uri").unwrap_or_default()),
            Some(kind) => format!("[{kind}: {}]", s(p, "mimeType").unwrap_or_default()),
            None => continue,
        });
    }
    if let (true, Some(v)) = (parts.is_empty(), r.get("structuredContent")) {
        parts.push(json::to_compact(v));
    }
    Output { text: parts.join("\n"), failed: r.get("isError").and_then(Value::as_bool) == Some(true) }
}

/// A server of the config file: its connection while it has one, and the allowed ones of its tools.
pub struct Server {
    pub cfg: ServerCfg,
    link: Mutex<Option<Arc<Link>>>,
    tools: Mutex<Vec<Arc<Tool>>>,
    ids: AtomicU64,
}

impl Server {
    fn ask(&self, link: &Link, method: &str, params: Value, until: Instant, tick: &mut dyn FnMut() -> bool) -> Answer {
        let id = self.ids.fetch_add(1, Ordering::Relaxed);
        let r = match link {
            Link::Program(p) => p.ask(id, method, params, until, tick),
            Link::Address(a) => a.ask(id, method, params, until, tick),
        };
        if matches!(r, Err(Fault::Late | Fault::Stopped)) && method != "initialize" {
            let why = if r == Err(Fault::Late) { "timeout" } else { "cancelled" };
            self.tell(link, "notifications/cancelled", obj(vec![("requestId", Value::from(id)), ("reason", Value::from(why))]));
        }
        r
    }

    /// A message that has no answer; one that cannot be sent is let go.
    fn tell(&self, link: &Link, method: &str, params: Value) {
        let body = message(None, method, params);
        match link {
            Link::Program(p) => {
                let _ = p.to.try_send(body);
            }
            // (the first one is waited for: the server is told that it may begin before it is asked)
            Link::Address(a) if method == "notifications/initialized" => {
                let _ = a.post(None, &body, Duration::from_secs(10));
            }
            Link::Address(a) => {
                let a = a.clone();
                let _ = std::thread::Builder::new().spawn(move || a.post(None, &body, Duration::from_secs(10)));
            }
        }
    }

    /// The protocol's first messages.
    fn begin(&self, link: &Link, until: Instant, tick: &mut dyn FnMut() -> bool) -> Result<(), Fault> {
        if let Link::Address(a) = link {
            *held(&a.session) = (None, None);
        }
        let who = obj(vec![("name", Value::from("glyd")), ("version", Value::from(env!("CARGO_PKG_VERSION")))]);
        let params = obj(vec![("protocolVersion", Value::from(VERSION)), ("capabilities", Value::Object(Vec::new())), ("clientInfo", who)]);
        let r = self.ask(link, "initialize", params, until, tick)?;
        let says = r.get("protocolVersion").and_then(Value::as_str).unwrap_or("");
        let speaks = VERSIONS
            .iter()
            .find(|v| **v == says)
            .ok_or_else(|| Fault::Said(format!("it speaks the protocol's version {says:?}, which this client does not")))?;
        if let Link::Address(a) = link {
            held(&a.session).1 = Some(speaks);
        }
        self.tell(link, "notifications/initialized", Value::Object(Vec::new()));
        Ok(())
    }

    /// The server started or connected to and its tools listed: the ones allowed are its tools from here on. What the log says of it.
    fn connect(&self) -> Result<String, String> {
        let link = Arc::new(match &self.cfg.way {
            w @ Way::Program { .. } => Link::Program(Program::start(w)?),
            w @ Way::Address { .. } => Link::Address(Arc::new(Address::of(w)?)),
        });
        let words = |f: Fault| match (f, &*link) {
            (Fault::Down(e), Link::Program(p)) => format!("{e}: {}", p.last_words()),
            (Fault::Down(e) | Fault::Said(e), _) => shown(&e),
            (Fault::Late, _) => format!("not ready within {} s", READY_MOST.as_secs()),
            (Fault::Stopped | Fault::Session, _) => "stopped".to_string(),
        };
        let (until, mut on) = (Instant::now() + READY_MOST, || true);
        self.begin(&link, until, &mut on).map_err(words)?;
        let (mut all, mut cursor): (Vec<Tool>, Option<Value>) = (Vec::new(), None);
        for _ in 0..PAGES_MOST {
            let r = self.ask(&link, "tools/list", obj(cursor.take().map(|c| ("cursor", c)).into_iter().collect()), until, &mut on).map_err(words)?;
            for t in r.get("tools").and_then(Value::as_array).unwrap_or(&[]) {
                let Some(name) = t.get("name").and_then(Value::as_str) else { continue };
                all.push(Tool {
                    name: name.to_string(),
                    told: told(&self.cfg.name, name),
                    description: t.get("description").and_then(Value::as_str).unwrap_or("").to_string(),
                    schema: t.get("inputSchema").filter(|s| matches!(s, Value::Object(_))).cloned().unwrap_or(Value::Object(Vec::new())),
                });
            }
            cursor = r.get("nextCursor").filter(|c| c.as_str().is_some_and(|c| !c.is_empty())).cloned();
            if cursor.is_none() || all.len() >= TOOLS_MOST {
                break;
            }
        }
        all.truncate(TOOLS_MOST);
        let names = |l: &[String]| shown(&l.join(", "));
        let has: Vec<String> = all.iter().map(|t| t.name.clone()).collect();
        let mut tools: Vec<Arc<Tool>> = Vec::new();
        for t in all.into_iter().filter(|t| self.cfg.allows(&t.name)) {
            // (two names that the model would be told as one: the first is it)
            if !tools.iter().any(|x| x.told == t.told) {
                tools.push(Arc::new(t));
            }
        }
        let mut said = match tools.len() {
            0 => format!("none of its tools is allowed (it has {}): name those the model may call in `tools`", names(&has)),
            n => format!("{n} of its {} tools are offered to the model ({})", has.len(), names(&tools.iter().map(|t| t.name.clone()).collect::<Vec<_>>())),
        };
        let missing: Vec<String> = self.cfg.tools.iter().filter(|t| *t != "*" && !has.contains(t)).cloned().collect();
        if !missing.is_empty() {
            said.push_str(&format!("; it has no {}", names(&missing)));
        }
        *held(&self.tools) = tools;
        *held(&self.link) = Some(link);
        Ok(said)
    }

    /// Whether the connection still stands; one that does not is let go of, its tools with it.
    fn up(&self) -> bool {
        let up = match held(&self.link).as_deref() {
            Some(Link::Program(p)) => held(&p.waiting).is_some(),
            Some(Link::Address(a)) => !a.down.load(Ordering::Relaxed),
            None => false,
        };
        if !up {
            held(&self.tools).clear();
            *held(&self.link) = None;
        }
        up
    }

    /// `tool` called with `args`, its answer waited for until `until` or for the server's own `timeout`, `tick` asked meanwhile whether it is still wanted. A call
    /// is sent once: only a server that says it does not know the session, and so did not run it, is asked again. One that the config does not allow is not sent.
    pub fn call(&self, tool: &str, args: &Value, until: Instant, tick: &mut dyn FnMut() -> bool) -> Result<Output, Fault> {
        if !self.cfg.allows(tool) {
            return Err(Fault::Said("this tool is not allowed".to_string()));
        }
        let link = held(&self.link).clone().ok_or_else(|| Fault::Down("it is not running".to_string()))?;
        let until = until.min(Instant::now() + self.cfg.timeout);
        let params = || obj(vec![("name", Value::from(tool)), ("arguments", args.clone())]);
        let mut r = self.ask(&link, "tools/call", params(), until, tick);
        if r == Err(Fault::Session) {
            self.begin(&link, until, tick)?;
            r = self.ask(&link, "tools/call", params(), until, tick);
        }
        r.map(|r| output_of(&r))
    }
}

/// `server` connected, and again whenever its connection ends, for as long as its `Set` is there.
fn keep(server: Weak<Server>) {
    let mut again = AGAIN_FIRST;
    loop {
        let Some(s) = server.upgrade() else { return };
        let name = s.cfg.name.clone();
        match s.connect() {
            Ok(said) => {
                eprintln!("glyd: tool server {name}: {said}");
                again = AGAIN_FIRST;
                drop(s);
                loop {
                    std::thread::sleep(Duration::from_millis(200));
                    match server.upgrade() {
                        None => return,
                        Some(s) if !s.up() => break,
                        Some(_) => {}
                    }
                }
                eprintln!("glyd: tool server {name}: its connection ended; tried again in {} s", again.as_secs());
            }
            Err(e) => {
                eprintln!("glyd: tool server {name}: {e}; tried again in {} s", again.as_secs());
                drop(s);
            }
        }
        std::thread::sleep(again);
        again = (again * 2).min(AGAIN_MOST);
    }
}

/// The tool servers of the config file, connected and kept so by a thread each, and the bounds of a request's calls.
pub struct Set {
    pub max_calls: usize,
    pub max_time: Duration,
    pub max_bytes: usize,
    pub servers: Vec<Arc<Server>>,
}

/// A tool the model may be told of, and the server it is asked at.
#[derive(Clone)]
pub struct Offered {
    pub tool: Arc<Tool>,
    pub server: Arc<Server>,
}

impl Set {
    /// None where the config has no server.
    pub fn start(cfg: Cfg) -> Result<Option<Arc<Set>>, String> {
        cfg.check(&|k| std::env::var(k).ok())?;
        if cfg.servers.is_empty() {
            return Ok(None);
        }
        let one = |cfg: ServerCfg| Arc::new(Server { cfg, link: Mutex::new(None), tools: Mutex::new(Vec::new()), ids: AtomicU64::new(1) });
        let set = Set {
            max_calls: cfg.max_calls,
            max_time: Duration::from_secs(cfg.max_seconds),
            max_bytes: cfg.max_bytes,
            servers: cfg.servers.into_iter().map(one).collect(),
        };
        for s in &set.servers {
            let w = Arc::downgrade(s);
            std::thread::Builder::new().name("glyd-tools".into()).spawn(move || keep(w)).map_err(|e| format!("no thread for the tool servers: {e}"))?;
        }
        Ok(Some(Arc::new(set)))
    }

    /// The tools of the servers that are connected now.
    pub fn offered(&self) -> Vec<Offered> {
        self.servers.iter().flat_map(|s| held(&s.tools).iter().map(|t| Offered { tool: t.clone(), server: s.clone() }).collect::<Vec<_>>()).collect()
    }
}

/// The tool servers of this process: the config file's, or for a model's server that `glyd service` started, those of the file the service names.
pub fn configured() -> Result<Option<Cfg>, String> {
    if let Some(c) = crate::config::current().and_then(|r| r.file.mcp.clone()) {
        return Ok(Some(c));
    }
    let Some(p) = std::env::var_os(FROM_FILE).filter(|p| !p.is_empty()).map(PathBuf::from) else { return Ok(None) };
    let text = std::fs::read_to_string(&p).map_err(|e| format!("the config file {}: {e}", p.display()))?;
    Ok(crate::config::File::parse(&text, &p)?.mcp)
}

/// `configured`'s servers, started once for the process: every model it serves is offered the same.
pub fn started() -> Result<Option<Arc<Set>>, String> {
    static SET: Mutex<Option<Arc<Set>>> = Mutex::new(None);
    let mut set = held(&SET);
    if set.is_none() {
        *set = match configured()? {
            Some(c) => Set::start(c)?,
            None => None,
        };
    }
    Ok(set.clone())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What the small tool servers of the tests answer to a message; None for one that has no answer. Its tools: `add` (two numbers), `env` (the names of its
    /// variables), `big` (as many letters as asked), `slow` (which takes ten seconds), and `secret`.
    fn answer(v: &Value) -> Option<String> {
        let id = v.get("id")?.clone();
        let text = |t: String, bad: bool| {
            let part = obj(vec![("type", Value::from("text")), ("text", Value::from(t.as_str()))]);
            obj(vec![("content", Value::Array(vec![part])), ("isError", Value::Bool(bad))])
        };
        let result = match v.get("method")?.as_str()? {
            "initialize" => json::parse(r#"{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"small","version":"1"}}"#).unwrap(),
            // (two pages)
            "tools/list" if v.get("params").and_then(|p| p.get("cursor")).is_none() => {
                json::parse(r#"{"tools":[{"name":"add","description":"Adds two numbers","inputSchema":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}}],"nextCursor":"2"}"#).unwrap()
            }
            "tools/list" => json::parse(r#"{"tools":[{"name":"env"},{"name":"big"},{"name":"slow"},{"name":"secret"}]}"#).unwrap(),
            "tools/call" => {
                let p = v.get("params")?;
                let n = |k: &str| p.get("arguments").and_then(|a| a.get(k)).and_then(Value::as_i64);
                match p.get("name")?.as_str()? {
                    "add" => match (n("a"), n("b")) {
                        (Some(a), Some(b)) => text(format!("{}", a + b), false),
                        _ => text("a and b are numbers".to_string(), true),
                    },
                    "env" => text(std::env::vars_os().map(|(k, _)| k.to_string_lossy().into_owned()).collect::<Vec<_>>().join(" "), false),
                    "big" => text("x".repeat(n("n").unwrap_or(0) as usize), false),
                    "slow" => {
                        std::thread::sleep(Duration::from_secs(10));
                        text("late".to_string(), false)
                    }
                    other => text(format!("ran {other}"), false),
                }
            }
            _ => return Some(json::to_compact(&obj(vec![("jsonrpc", Value::from("2.0")), ("id", id), ("error", obj(vec![("message", Value::from("no such method"))]))]))),
        };
        Some(json::to_compact(&obj(vec![("jsonrpc", Value::from("2.0")), ("id", id), ("result", result)])))
    }

    /// The small tool server as a program: this test, run alone by `program` with SMALL_TOOL_SERVER set. In a run of the tests it does nothing.
    #[test]
    fn the_small_tool_server() {
        if std::env::var_os("SMALL_TOOL_SERVER").is_none() {
            return;
        }
        // (the test's own line comes before: the messages begin on the next)
        println!();
        for l in std::io::stdin().lock().lines() {
            if let Some(a) = l.ok().and_then(|l| json::parse(&l).ok()).and_then(|v| answer(&v)) {
                println!("{a}");
            }
        }
        std::process::exit(0);
    }

    /// `[mcp]` with the small tool server as a program named `small`, `tools` allowed (as TOML), and more keys of `[mcp]`.
    pub(crate) fn program(tools: &str, more: &str) -> Cfg {
        let exe = std::env::current_exe().unwrap();
        let t = format!(
            "{more}\n[servers.small]\ncommand = '{}'\nargs = [\"mcp::tests::the_small_tool_server\", \"--exact\", \"--nocapture\", \"--test-threads=1\"]\nenv = {{ SMALL_TOOL_SERVER = \"1\" }}\npass_env = [\"LD_LIBRARY_PATH\"]\ntools = {tools}\ntimeout = 20\n",
            exe.display()
        );
        Cfg::parse(&t.parse().unwrap(), "test", Path::new("/c")).unwrap()
    }

    /// `cfg` started, every server of it connected.
    pub(crate) fn ready(cfg: Cfg) -> Arc<Set> {
        let set = Set::start(cfg).unwrap().unwrap();
        let until = Instant::now() + Duration::from_secs(30);
        while set.servers.iter().any(|s| held(&s.link).is_none()) {
            assert!(Instant::now() < until, "the small tool server did not connect");
            std::thread::sleep(Duration::from_millis(10));
        }
        set
    }

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(20)
    }

    fn args(t: &str) -> Value {
        json::parse(t).unwrap()
    }

    /// A program of the config: its tools listed over two pages, the allowed ones offered and no other callable, a call's result and a result that says it
    /// failed, a program's environment without Glyd's keys or anything the file does not name, a call that takes too long given up and the program still there.
    #[test]
    fn a_program_is_started_listed_and_called() {
        let set = ready(program(r#"["add", "env", "slow"]"#, ""));
        let names: Vec<String> = set.offered().iter().map(|o| o.tool.told.clone()).collect();
        assert_eq!(names, ["small__add", "small__env", "small__slow"]);
        let s = &set.servers[0];
        let sum = s.call("add", &args(r#"{"a":2,"b":3}"#), soon(), &mut || true).unwrap();
        assert_eq!(sum, Output { text: "5".to_string(), failed: false });
        assert!(s.call("add", &args("{}"), soon(), &mut || true).unwrap().failed);
        assert_eq!(s.call("secret", &args("{}"), soon(), &mut || true), Err(Fault::Said("this tool is not allowed".to_string())));
        let env = s.call("env", &args("{}"), soon(), &mut || true).unwrap().text;
        for k in env.split_whitespace() {
            // (macOS puts __CF_USER_TEXT_ENCODING into every program)
            let named = KEPT.iter().any(|x| x.eq_ignore_ascii_case(k)) || ["SMALL_TOOL_SERVER", "LD_LIBRARY_PATH", "__CF_USER_TEXT_ENCODING"].contains(&k);
            assert!(named, "the program was given {k}");
        }
        assert_eq!(s.call("slow", &args("{}"), Instant::now() + Duration::from_millis(300), &mut || true), Err(Fault::Late));
        assert_eq!(s.call("slow", &args("{}"), soon(), &mut || false), Err(Fault::Stopped));
        assert!(s.up());
    }

    /// The small tool server at an address: it answers one kind of message in JSON and the other as events, and a path of it redirects.
    fn address() -> std::net::SocketAddr {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                std::thread::spawn(move || {
                    let mut r = BufReader::new(crate::os::another(&s).unwrap());
                    let (mut head, mut n) = (String::new(), 0);
                    loop {
                        let mut l = String::new();
                        if r.read_line(&mut l).unwrap_or(0) <= 2 {
                            break;
                        }
                        let low = l.to_ascii_lowercase();
                        n = low.strip_prefix("content-length:").map_or(n, |x| x.trim().parse().unwrap());
                        head.push_str(&low);
                    }
                    let mut body = vec![0; n];
                    r.read_exact(&mut body).unwrap();
                    let v = json::parse(&String::from_utf8(body).unwrap()).unwrap();
                    let begins = v.get("method").and_then(Value::as_str) == Some("initialize");
                    let (status, kind, out) = if head.starts_with("post /moved") {
                        ("307 Temporary Redirect\r\nLocation: /mcp", "text/plain", String::new())
                    } else if !begins && !head.contains("mcp-session-id: s1") {
                        ("400 Bad Request", "text/plain", "no session".to_string())
                    } else {
                        match answer(&v) {
                            None => ("202 Accepted", "text/plain", String::new()),
                            Some(a) if begins => ("200 OK\r\nMcp-Session-Id: s1", "application/json", a),
                            Some(a) => ("200 OK", "text/event-stream", format!(": hello\n\nevent: message\ndata: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}}\n\nevent: message\ndata: {a}\n\n")),
                        }
                    };
                    let _ = s.write_all(
                        format!("HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len()).as_bytes(),
                    );
                });
            }
        });
        addr
    }

    /// An address of the config: the session it gives is sent back, an answer comes in JSON or as events, and a redirect is not followed.
    #[test]
    fn an_address_is_asked_and_a_redirect_is_not_followed() {
        let addr = address();
        let cfg = |path: &str| {
            Cfg::parse(&format!("[servers.web]\nurl = \"http://{addr}/{path}\"\ntools = [\"*\"]\n").parse().unwrap(), "test", Path::new("/c")).unwrap()
        };
        let set = ready(cfg("mcp"));
        assert_eq!(set.offered().len(), 5);
        assert_eq!(set.servers[0].call("add", &args(r#"{"a":20,"b":3}"#), soon(), &mut || true).unwrap().text, "23");
        let moved = Server { cfg: cfg("moved").servers.remove(0), link: Mutex::new(None), tools: Mutex::new(Vec::new()), ids: AtomicU64::new(1) };
        assert!(moved.connect().unwrap_err().contains("redirect, which is not followed"));
    }

    /// `[mcp]` read: its bounds, a program's and an address's section, and what is refused; a file without it has none; values of the file are not shown.
    #[test]
    fn the_config_file_names_the_servers() {
        let read = |t: &str| crate::config::File::parse(t, Path::new("/etc/glyd/config.toml"));
        assert_eq!(read("[global]\nport = 1\n").unwrap().mcp, None);
        let c = read("[mcp]\nmax_calls = 3\n[mcp.servers.files]\ncommand = \"bin/files\"\nargs = [\"/srv\"]\nenv = { KEY = \"hidden\" }\n[mcp.servers.web]\nurl = \"https://tools.example/mcp\"\ntoken_env = \"WEB_TOKEN\"\ntools = [\"search\"]\n")
            .unwrap()
            .mcp
            .unwrap();
        assert_eq!((c.max_calls, c.max_seconds, c.max_bytes, c.servers.len()), (3, 300, 256 << 10, 2));
        assert!(!format!("{c:?}").contains("hidden"));
        let Way::Program { command, .. } = &c.servers[0].way else { panic!("a program") };
        assert!(Path::new(command).ends_with("bin/files") && command.contains("glyd"), "{command}");
        assert!(!c.servers[0].allows("read") && c.servers[1].allows("search") && !c.servers[1].allows("other"));
        assert!(c.check(&|_| None).unwrap_err().contains("WEB_TOKEN is not set") && c.check(&|_| Some("t".to_string())).is_ok());
        // (on an address others can reach it needs the server's key)
        assert!(c.refusal("0.0.0.0", false).is_some() && c.refusal("0.0.0.0", true).is_none() && c.refusal("127.0.0.1", false).is_none());
        for (text, says) in [
            ("[mcp]\nmax_steps = 1\n", "[mcp] max_steps: not a key"),
            ("[mcp]\nmax_calls = 0\n", "[mcp] max_calls: it holds a whole number from 1 to 1000"),
            ("[mcp.servers.a__b]\ncommand = \"x\"\n", "a server's name is"),
            ("[mcp.servers.a]\n", "one of the two"),
            ("[mcp.servers.a]\ncommand = \"x\"\nurl = \"http://y\"\n", "one of the two"),
            ("[mcp.servers.a]\ncommand = \"x\"\ntoken_env = \"T\"\n", "go with a `url`"),
            ("[mcp.servers.a]\ncommand = \"x\"\npass_env = [\"GLYD_API_KEY\"]\n", "not Glyd's own"),
            ("[mcp.servers.a]\nurl = \"file:///etc\"\n", "an http:// or https:// address"),
            ("[mcp.servers.a]\nurl = \"http://y\"\nheaders = { Host = \"z\" }\n", "headers that the protocol does not set"),
            ("[mcp.servers.a]\ncommand = \"x\"\nshell = true\n", "shell: not a key"),
        ] {
            let e = read(text).unwrap_err();
            assert!(e.contains(says), "{text:?}: {e}");
        }
    }

    /// A result as text: its text parts, what stands for a part that is not text, a resource's text, and structured content where there is no other.
    #[test]
    fn a_result_as_text() {
        let of = |t: &str| output_of(&json::parse(t).unwrap());
        let parts = r#"{"content":[{"type":"text","text":"a"},{"type":"image","data":"AAAA","mimeType":"image/png"},{"type":"resource","resource":{"uri":"file:///x","text":"b"}}]}"#;
        assert_eq!(of(parts), Output { text: "a\n[image: image/png]\nb".to_string(), failed: false });
        assert_eq!(of(r#"{"content":[],"structuredContent":{"n":1},"isError":true}"#), Output { text: r#"{"n":1}"#.to_string(), failed: true });
        assert_eq!(told("files", "read file/now"), "files__read_file_now");
    }
}
