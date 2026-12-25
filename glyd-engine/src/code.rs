//! `glyd code [MODEL]`: OpenCode (https://opencode.ai), a coding agent and a project of its own, opened in a folder and already working on the model that
//! Glyd runs on this computer. Glyd ships none of OpenCode and changes none of its files: the settings go in the environment of that one process
//! (`OPENCODE_CONFIG_CONTENT`), and the person's own settings, providers and models stay as they are. `-- WORDS` go to OpenCode, but for those that would
//! replace what Glyd gives it (`refused`).
//!
//! The model: a server of this account that runs here already (`server_here`, `service_here`), else a `glyd serve` started for it (`Own`), which ends when OpenCode does,
//! and when this process does, however it ends (`end_with_starter`). An agent runs the commands its model asks for, so each of its requests goes to a server that
//! has proved this account's secret for that request, through an address of this process's own (`service::Way`): another program that has the server's port, from the
//! start or once the server has ended, could otherwise run commands as the person at the keyboard. This process's own port stays taken for as long as OpenCode
//! runs, and OpenCode ends when this process does, however it ends (`Guard`).

use crate::args::Args;
use crate::service::{self, NotSent, Role};
use serde_json::{json, Value};
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// The context an agent is given where the person names none, and the next one tried where the model or the GPU does not hold it. (OpenCode shortens its
/// history well before the window is full: at about half of 32,768 tokens, and three quarters of 65,536.)
const CONTEXTS: [usize; 2] = [65_536, 49_152];

/// The context under which it is said that an agent has little room.
const TIGHT: usize = 32_768;

/// The oldest OpenCode that reads these settings: version 1 had another form of them.
const OLDEST: u32 = 2;

/// The variable that tells a `glyd serve` that its standard input is held by the program that started it: it ends when that does (`end_with_starter`).
const LIFELINE: &str = "GLYD_ENDS_WITH_STDIN";

/// The variable with the key of this session's own address, which OpenCode sends (`service::Way`).
const WAY_KEY: &str = "GLYD_CODE_KEY";

/// The variable that makes a `glyd code` the process that ends OpenCode when the one that started both is gone (`Guard`): the listener it was given, by its number.
const GUARD: &str = "GLYD_CODE_GUARD";

/// OpenCode's own site, and its install line for this system.
const SITE: &str = "https://opencode.ai";
const INSTALL: &str = if cfg!(windows) { "npm install -g @opencode/cli" } else { "curl -fsSL https://opencode.ai/v2/install | bash" };

// ---- the settings OpenCode is given ------------------------------------------------------------------------------------------------------------------------

/// What OpenCode is told of a server: the model's name, the server's address, the context window, whether the model reads images, and the environment variable
/// that has the server's key, where it has one.
pub struct Given<'a> {
    pub name: &'a str,
    pub base: &'a str,
    pub window: usize,
    pub images: bool,
    pub key: Option<&'a str>,
}

/// The most tokens of one reply OpenCode plans for. It keeps this much of the window free, and shortens its history where a request would reach it.
fn reply_room(window: usize) -> usize {
    match window {
        0..32_768 => window / 8,
        32_768..131_072 => 8_192,
        _ => 16_384,
    }
}

/// OpenCode's settings for the server `g`: a provider of its own beside the person's, its one model the default. The key is not in them, only the name of the
/// variable that has it. `headerTimeout`: OpenCode gives up on a reply that has not begun after five minutes and asks again, and a long prompt on a slow
/// computer takes longer; a server that ends closes the connection, which it still sees at once.
pub fn settings(g: &Given) -> Value {
    let mut to = json!({"baseURL": format!("{}/v1", g.base), "headerTimeout": false});
    if let Some(var) = g.key {
        to["apiKey"] = json!(format!("{{env:{var}}}"));
    }
    let input = if g.images { vec!["text", "image"] } else { vec!["text"] };
    let model = json!({
        "name": g.name,
        "capabilities": {"tools": true, "input": input, "output": ["text"]},
        "limit": {"context": g.window, "output": reply_room(g.window)},
    });
    json!({
        "model": format!("glyd/{}", g.name),
        "providers": {"glyd": {"name": "Glyd (this computer)", "package": "@opencode/ai/providers/openai-compatible", "settings": to, "models": {(g.name): model}}},
    })
}

/// `settings` as `glyd code` gives them: the two agents OpenCode starts with are told the model too, since a project's own settings may name another for them
/// and a session would then leave this computer without a word. An agent the project adds itself keeps the model it names.
fn settings_here(g: &Given) -> Value {
    let mut v = settings(g);
    let model = v["model"].clone();
    v["agents"] = json!({"build": {"model": model}, "plan": {"model": model}});
    v
}

/// `over` laid over `under`, objects key by key.
fn lay(under: &mut Value, over: Value) {
    match (under, over) {
        (Value::Object(u), Value::Object(o)) => {
            for (k, v) in o {
                lay(u.entry(k).or_insert(Value::Null), v);
            }
        }
        (u, o) => *u = o,
    }
}

/// The settings' text: `ours` over what the person's own OPENCODE_CONFIG_CONTENT has, where it is set.
fn text_over(theirs: Option<&str>, ours: Value) -> Result<String, String> {
    let Some(t) = theirs.filter(|t| !t.trim().is_empty()) else { return Ok(ours.to_string()) };
    match serde_json::from_str::<Value>(t) {
        Ok(mut v) if v.is_object() => {
            // (a `glyd` provider of the person's own is another server, maybe with a key: nothing of it goes to this one)
            if let Some(p) = v.pointer_mut("/providers").and_then(Value::as_object_mut) {
                p.remove("glyd");
            }
            lay(&mut v, ours);
            Ok(v.to_string())
        }
        _ => Err("OPENCODE_CONFIG_CONTENT is set in this terminal and is not a plain JSON object, so Glyd's settings cannot be added to it: unset it".into()),
    }
}

/// The environment OpenCode gets beside the person's own: the settings, the key of the address they name, none of the models it offers from a cloud where nobody has set one up (the person asked
/// for the model on this computer), and no fetch of its list of the world's models (the list it came with, or fetched last, stays).
fn environment(settings: String, key: &str) -> Vec<(&'static str, String)> {
    vec![
        ("OPENCODE_CONFIG_CONTENT", settings),
        (WAY_KEY, key.into()),
        ("OPENCODE_DISABLE_FREE_MODELS", "1".into()),
        ("OPENCODE_DISABLE_MODELS_FETCH", "1".into()),
    ]
}

// ---- the OpenCode that is here -----------------------------------------------------------------------------------------------------------------------------

/// Where an `opencode` program is: the folders of PATH in their order, then where OpenCode's own installer puts it. A folder of PATH that is not a whole path
/// (`.`, or nothing) is passed over: the project's own folder is no place to start a program from.
fn programs(path: Option<std::ffi::OsString>, home: &Path, windows: bool) -> Vec<PathBuf> {
    let names: &[&str] = if windows { &["opencode.exe", "opencode.cmd"] } else { &["opencode"] };
    let mut out: Vec<PathBuf> = Vec::new();
    let folders = path.iter().flat_map(std::env::split_paths).filter(|d| d.is_absolute()).chain([home.join(".opencode").join("bin")]);
    for p in folders.flat_map(|d| names.iter().map(move |n| d.join(n))) {
        if runs(&p) && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Whether `p` is a file that can be started.
fn runs(p: &Path) -> bool {
    let Ok(m) = std::fs::metadata(p) else { return false };
    #[cfg(unix)]
    let may = std::os::unix::fs::PermissionsExt::mode(&m.permissions()) & 0o111 != 0;
    #[cfg(not(unix))]
    let may = true;
    m.is_file() && may
}

/// `program` as it is started. npm's `opencode.cmd` starts `node` by its name, and Windows' command interpreter looks for a name in the current folder first, which
/// is the project's: a project with a `node.exe` of its own would have it run. So what the file starts is started here, by whole paths. A file that is not
/// read so is run with the current folder left out of that search (which every program under it then has too, down to the shells OpenCode opens).
fn started(program: &Path) -> Command {
    if !program.extension().is_some_and(|e| e.eq_ignore_ascii_case("cmd")) {
        return Command::new(program);
    }
    let folder = program.parent().unwrap_or(Path::new(""));
    if let Some((first, script)) = std::fs::read_to_string(program).ok().and_then(|t| behind(&t, folder, std::env::var_os("PATH"))) {
        let mut c = Command::new(first);
        c.args(script);
        return c;
    }
    let mut c = Command::new(program);
    c.env("NoDefaultCurrentDirectoryInExePath", "1");
    c
}

/// What the text of a `.cmd` in `folder`, as npm and pnpm write them, starts: a program by its whole path, and the script it is given where the program is node: the
/// one beside the file, else the first of `path`'s whole folders. None: it is not such a file, or what it names is not there.
fn behind(text: &str, folder: &Path, path: Option<std::ffi::OsString>) -> Option<(PathBuf, Option<PathBuf>)> {
    // (the line that takes the command's words: `... "%dp0%\node_modules\...\opencode" %*`)
    let line = text.lines().rev().find(|l| l.contains("%*"))?;
    let (before, _) = line.rsplit_once("%*")?;
    let (start, last) = before.trim_end().strip_suffix('"')?.rsplit_once('"')?;
    let rest = ["%dp0%", "%~dp0"].iter().find_map(|d| last.strip_prefix(d))?.trim_start_matches('\\');
    let whole = |rest: &str| Some(rest.split('\\').fold(folder.to_path_buf(), |p, x| p.join(x))).filter(|p| p.is_file());
    if rest.contains(['%', '/']) {
        return None;
    }
    let target = whole(rest)?;
    if target.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
        return Some((target, None));
    }
    let node = start.contains("node") || (start.contains("%_prog%") && text.contains("\"_prog=node\""));
    if !node {
        return None;
    }
    let mut folders = path.iter().flat_map(std::env::split_paths).filter(|d| d.is_absolute()).map(|d| d.join("node.exe"));
    Some((whole("node.exe").or_else(|| folders.find(|p| p.is_file()))?, Some(target)))
}

/// The version in what `opencode --version` says (`opencode v2.6.7`): its first number, and the version as it says it.
fn version(said: &str) -> Option<(u32, String)> {
    said.split_whitespace().find_map(|w| {
        let v = w.strip_prefix('v').unwrap_or(w);
        let (major, rest) = v.split_once('.')?;
        rest.starts_with(|c: char| c.is_ascii_digit()).then(|| Some((major.parse().ok()?, v.to_string()))).flatten()
    })
}

/// The first `opencode` of `at` new enough for these settings, and its version. Err: what to say, and what to do.
fn opencode_of(at: Vec<PathBuf>) -> Result<(PathBuf, String), Stop> {
    let mut old = None;
    for p in at {
        let mut c = started(&p);
        c.arg("--version");
        let said = said_by(c, Duration::from_secs(30))?.map(|(_, s)| s).unwrap_or_default();
        match version(&said) {
            Some((major, v)) if major >= OLDEST => return Ok((p, v)),
            v => old = old.or(Some((p, v.map_or("of a version it does not say".to_string(), |v| v.1)))),
        }
    }
    let how = format!("It is a project of its own ({SITE}). Install it with\n\n    {INSTALL}\n\nand run glyd code again.");
    Err(Stop::Why(match old {
        None => format!("OpenCode is not on this computer. {how}"),
        Some((p, v)) => format!("the OpenCode here ({}) is {v}, and glyd code needs version {OLDEST} or later. {how}", crate::os::tilde(&p)),
    }))
}

/// Whether this OpenCode takes the settings: it is asked for its models with them, in the folder it is to work in, and must list ours. A later version that reads
/// them no more, or a project that turns our provider off, would otherwise start on another model without a word.
fn takes_settings(program: &Path, version: &str, folder: &Path, env: &[(&'static str, String)], name: &str) -> Result<(), Stop> {
    let mut c = opened(program, folder, env.to_vec());
    c.args(["models", "--standalone"]);
    let said = said_by(c, Duration::from_secs(60))?.map(|(_, s)| s).unwrap_or_default();
    if said.lines().any(|l| l.trim() == format!("glyd/{name}")) {
        return Ok(());
    }
    Err(Stop::Why(format!(
        "OpenCode {version} does not list Glyd's model with the settings it was given, so it would work on another one. Either this folder's OpenCode settings turn \
         the provider \"glyd\" off, or this version reads its settings another way: `glyd connect opencode` prints them for a file of your own."
    )))
}

// ---- signals and programs ----------------------------------------------------------------------------------------------------------------------------------

/// Why the command stops before OpenCode has run: words to say (exit code 1), a server that ended with its own (its exit code), or Ctrl-C.
#[derive(Debug, PartialEq)]
enum Stop {
    Why(String),
    Code(String, i32),
    CtrlC,
}

impl From<String> for Stop {
    fn from(why: String) -> Stop {
        Stop::Why(why)
    }
}

/// Ctrl-C and a request to end, counted. While OpenCode has the terminal both are its own: Ctrl-C does nothing to this process, which would otherwise end first
/// and take the model with it. (A handler, not the signal ignored: a program that is started has its own again.)
mod sig {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static INT: AtomicBool = AtomicBool::new(false);
    static TERM: AtomicBool = AtomicBool::new(false);
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    extern "C" fn on(s: i32) {
        // (Windows' C runtime takes a handler away each time it calls it)
        #[cfg(windows)]
        install();
        let flag = if s == 2 { &INT } else { &TERM };
        flag.store(true, Relaxed);
    }
    pub fn install() {
        // SAFETY: the handler only stores a flag (and, on Windows, sets itself again), which a signal handler may do.
        unsafe {
            signal(2, on as *const () as usize);
            signal(15, on as *const () as usize);
        }
    }
    /// Whether Ctrl-C was pressed, or the process was asked to end.
    pub fn asked() -> bool {
        INT.load(Relaxed) || TERM.load(Relaxed)
    }
    /// A Ctrl-C that has been answered is forgotten: the next one is a new one.
    pub fn answered() {
        INT.store(false, Relaxed);
    }
    /// Whether the process was asked to end (not by Ctrl-C).
    pub fn ended() -> bool {
        TERM.load(Relaxed)
    }
}

/// What `c` prints and whether it ended well, within `most`; None where it does not start, or takes longer (it is ended then).
fn said_by(mut c: Command, most: Duration) -> Result<Option<(bool, String)>, Stop> {
    let Ok(mut child) = c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn() else { return Ok(None) };
    let mut out = child.stdout.take().expect("the output is a pipe");
    let (tx, rx) = std::sync::mpsc::channel();
    // (read on a thread of its own: a program that never closes its output does not hold this one)
    std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = out.read_to_end(&mut s);
        let _ = tx.send(String::from_utf8_lossy(&s).into_owned());
    });
    let until = Instant::now() + most;
    let ended = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status.success()),
            Ok(None) if !sig::asked() && Instant::now() < until => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    if sig::asked() {
        return Err(Stop::CtrlC);
    }
    Ok(ended.and_then(|well| Some((well, rx.recv_timeout(Duration::from_secs(5)).ok()?))))
}

/// `work` on a thread of its own, waited for until it is done or Ctrl-C is pressed.
fn unless_stopped<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T, Stop> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(work()));
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(x) => return Ok(x),
            Err(_) if sig::asked() => return Err(Stop::CtrlC),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(_) => return Err(Stop::Why("a request to the server failed".into())),
        }
    }
}

// ---- a server that runs here already -------------------------------------------------------------------------------------------------------------------------

/// A server OpenCode can be given: its port on 127.0.0.1, the name its model answers to, the level it runs at, its context window, and what the model takes.
#[derive(Clone, Debug, PartialEq)]
struct Up {
    port: u16,
    name: String,
    level: Option<String>,
    window: usize,
    images: bool,
    tools: bool,
}

/// `v` (`GET /v1/glyd/info`) of the server on `port` whose model answers to `name`.
fn up_of(port: u16, name: &str, v: &Value) -> Option<Up> {
    let has = |list: &Value, what: &str| list.as_array().is_some_and(|l| l.iter().any(|x| x == what));
    Some(Up {
        port,
        name: name.to_string(),
        level: v["level"]["effective"].as_str().map(str::to_string),
        window: v["limits"]["context_tokens"].as_u64()? as usize,
        images: has(&v["modalities"]["input"], "image"),
        tools: has(&v["capabilities"], "tools"),
    })
}

/// This account's servers are asked with its secret and its key.
#[derive(Clone)]
struct Asker {
    secret: String,
    key: Option<String>,
}

impl Asker {
    /// `GET path`, or `POST` with a body, to the server or the service on `port`, on the connection it proved the secret on. Err: why there is no answer, in words.
    fn ask(&self, role: Role, port: u16, path: &str, body: Option<&str>, most: Duration) -> Result<Value, String> {
        let what = if matches!(role, Role::Service) { "the background service" } else { "the server" };
        let method = if body.is_some() { "POST" } else { "GET" };
        // (a request that manages the service is signed for this port and this minute)
        let auth = body.map(|b| service::control_auth(&self.secret, port, method, path, b, service::now_secs()));
        let to = ("127.0.0.1", port);
        let (code, text) = service::send_proved(to, &self.secret, role, method, path, body, self.key.as_deref(), auth.as_deref(), most)
            .map_err(|e: NotSent| e.words(what, port))?;
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        match code {
            200 => Ok(v),
            401 => Err(format!("{what} on port {port} has an API key that is not the one here: set GLYD_API_KEY to its key")),
            _ => Err(format!("{what} on port {port} answered {code}: {}", v["error"]["message"].as_str().or(v["error"].as_str()).unwrap_or("no reason given"))),
        }
    }

    /// The `glyd serve` on `port`: its model's name from its list, the rest from what it says of itself.
    fn server(&self, port: u16) -> Result<Up, String> {
        let list = self.ask(Role::Serve, port, "/v1/models", None, ANSWER)?;
        let name = list["data"][0]["id"].as_str().filter(|n| !n.is_empty()).ok_or_else(|| format!("the server on port {port} names no model"))?;
        let info = self.ask(Role::Serve, port, "/v1/glyd/info", None, ANSWER)?;
        up_of(port, name, &info).ok_or_else(|| format!("the server on port {port} does not say its context window"))
    }
}

/// How long a server's description of itself may take.
const ANSWER: Duration = Duration::from_secs(10);

/// What answers on a port.
enum There {
    Ours,
    /// A server that says it is Glyd's and does not prove that it is this account's.
    Unproved,
}

/// The ports of `ports` where a `glyd serve` answers, each looked at on a thread of its own (a port where nothing listens takes two seconds to say so on Windows).
fn servers_at(secret: &str, ports: &[u16]) -> Vec<(u16, There)> {
    let look = |p: u16| match service::proved_conn(("127.0.0.1", p), secret, Role::Serve) {
        Ok(_) => Some(There::Ours),
        Err(NotSent::Silent(_)) => None,
        // (the background service is asked for a model of its own way: `service_here`)
        Err(_) if !matches!(service::proved_conn(("127.0.0.1", p), secret, Role::Service), Err(NotSent::Unproved | NotSent::Silent(_))) => None,
        Err(_) => crate::connect::says_it_is_glyd(p).then_some(There::Unproved),
    };
    std::thread::scope(|s| {
        let all: Vec<_> = ports.iter().map(|&p| (p, s.spawn(move || look(p)))).collect();
        all.into_iter().filter_map(|(p, t)| Some((p, t.join().ok()??))).collect()
    })
}

/// Whether `model`, as the person named it, is the one a server calls `name` and runs at `level`. A name with no level is the model at any.
fn same_model(model: &str, name: &str, level: Option<&str>) -> bool {
    if model == name {
        return true;
    }
    let ((a, al), (b, bl)) = (crate::config::ident(model), crate::config::ident(name));
    let bl = bl.or(level.map(str::to_string));
    match al {
        None => a == b,
        Some(l) => {
            (a == b && bl.as_deref() == Some(l.as_str())) || bl.is_some_and(|bl| crate::levels::packed_repo(&a, &l) == crate::levels::packed_repo(&b, &bl))
        }
    }
}

/// The `glyd serve` of this account among `ports` that OpenCode can work on: the first that runs `model` (any, where none is named) with a window of `context` or
/// more and calls tools. What is passed over is said to `note`, with why.
fn server_here(asker: &Asker, ports: &[u16], model: Option<&str>, context: Option<usize>, note: &mut dyn FnMut(String)) -> Option<Up> {
    let mut found = None;
    for (port, there) in servers_at(&asker.secret, ports) {
        if matches!(there, There::Unproved) {
            note(format!(
                "a Glyd server answers on port {port} and does not prove that it is this account's, so it is not used: OpenCode runs the commands its model asks \
                 for, and another program there could run its own as you. `glyd connect opencode` prints the settings, if you trust it."
            ));
            continue;
        }
        if found.is_some() {
            continue;
        }
        let up = match asker.server(port) {
            Ok(up) => up,
            Err(why) => {
                note(why);
                continue;
            }
        };
        if model.is_some_and(|m| !same_model(m, &up.name, up.level.as_deref())) {
            note(format!("the server on port {port} runs {}, not {}", up.name, model.unwrap_or_default()));
        } else if !up.tools {
            note(no_tools(&up.name));
        } else if context.is_some_and(|n| up.window < n) {
            note(format!("the server on port {port} has a context of {} tokens, less than --context {}", up.window, context.unwrap_or_default()));
        } else {
            found = Some(up);
        }
    }
    found
}

fn no_tools(name: &str) -> String {
    format!("{name} calls no tools (its chat template has no place for them), and a coding agent does all of its work through them")
}

/// The model the service has for a request that names none: one that is loaded, else the config file's default. (`v`: its `/v1/models`.)
fn service_model(v: &Value) -> Option<String> {
    let list = v["data"].as_array()?;
    let pick = list.iter().find(|m| m["status"] == "loaded").or_else(|| list.iter().find(|m| m["default"] == true))?;
    pick["id"].as_str().map(str::to_string)
}

/// The model of the background service on `port` that OpenCode can work on: `model` where it is downloaded (the service downloads nothing), else the one it has.
/// It is loaded first, so that OpenCode does not open on a model that is still being read.
fn service_here(asker: &Asker, port: u16, model: Option<&str>, note: &mut dyn FnMut(String)) -> Result<Option<Up>, Stop> {
    let name = match model {
        Some(m) => {
            let manifest = crate::models::Manifest::load();
            let here = crate::models::scan(&crate::hub::hub_cache(), &manifest);
            if service::spec_of(m, &manifest, &here).is_err() {
                return Ok(None);
            }
            m.to_string()
        }
        None => match service_model(&asker.ask(Role::Service, port, "/v1/models", None, ANSWER)?) {
            Some(n) => n,
            None => return Ok(None),
        },
    };
    note(format!("loading {name} through the background service on port {port}"));
    let (a, body) = (asker.clone(), json!({"model": name}).to_string());
    unless_stopped(move || a.ask(Role::Service, port, "/v1/glyd/load", Some(&body), LOAD))??;
    let info = asker.ask(Role::Service, port, &format!("/v1/glyd/info?model={}", in_a_query(&name)), None, ANSWER)?;
    match up_of(port, &name, &info) {
        Some(up) if up.tools => Ok(Some(up)),
        Some(up) => Err(Stop::Why(no_tools(&up.name))),
        None => Err(Stop::Why(format!("the background service on port {port} does not say {name}'s context window"))),
    }
}

/// The longest the service is waited for while it loads a model (its own bound for one).
const LOAD: Duration = Duration::from_secs(1800);

/// `s` as a value in an address's query.
fn in_a_query(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

// ---- a server of its own -----------------------------------------------------------------------------------------------------------------------------------

/// `glyd serve` as a child of this process: the model's server where none runs here. It is in a process group of its own, so that a Ctrl-C at the terminal does
/// not reach it; its output is a file; and its standard input is a pipe this process holds and never writes to, which closes when this process ends in any way.
struct Own {
    child: Child,
    port: u16,
    log: PathBuf,
}

impl Own {
    /// `c` (a `glyd serve`) started with its output in the new file `log`, and waited for until it serves on a port and has proved `secret` there. What it prints
    /// meanwhile (the plan, a download's progress) goes to `show`, line by line.
    fn start(mut c: Command, log: PathBuf, secret: &str, show: &mut dyn FnMut(&str)) -> Result<Own, Stop> {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let said = |e: std::io::Error| Stop::Why(format!("{}: {e}", log.display()));
        let out = o.open(&log).map_err(said)?;
        c.env(LIFELINE, "1").stdin(Stdio::piped()).stdout(out.try_clone().map_err(said)?).stderr(out);
        apart(&mut c);
        let child = c.spawn().map_err(|e| Stop::Why(format!("the model's server did not start: {e}")))?;
        let mut own = Own { child, port: 0, log };
        let mut shown = 0;
        loop {
            // (looked at before the log is read: what it wrote last is then in it)
            let ended = own.child.try_wait().ok().flatten();
            let text = std::fs::read(&own.log).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
            let whole = if ended.is_some() { text.len() } else { text.rfind('\n').map_or(0, |n| n + 1) };
            for l in text.get(shown..whole).unwrap_or_default().lines().filter(|l| !l.contains(" is served at http")) {
                show(l);
            }
            shown = whole;
            if sig::asked() {
                return Err(Stop::CtrlC);
            }
            if let Some(status) = ended {
                return Err(Stop::Code(format!("the model did not load; its server's log: {}", crate::os::tilde(&own.log)), code_of(status)));
            }
            if let Some(port) = service::served_port(&text[..whole]) {
                match service::proved_conn(("127.0.0.1", port), secret, Role::Serve) {
                    Ok(_) => {
                        own.port = port;
                        return Ok(own);
                    }
                    Err(NotSent::Silent(_)) => {}
                    Err(e) => return Err(Stop::Why(e.words("the model's server", port))),
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Whether it still runs.
    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for Own {
    /// Its standard input is closed, on which it ends (`end_with_starter`); one that has not after ten seconds is ended.
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let until = Instant::now() + Duration::from_secs(10);
        while self.alive() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// In a `glyd serve` that `glyd code` started (`Own`): the process ends when its standard input does, that is when the one that started it is gone, killed or not.
pub fn end_with_starter() {
    if std::env::var(LIFELINE).is_ok_and(|v| v == "1") {
        // (for this process alone, not for a program it starts)
        std::env::remove_var(LIFELINE);
        std::thread::spawn(|| {
            let mut b = [0u8; 64];
            loop {
                match std::io::stdin().read(&mut b) {
                    Ok(0) => break,
                    Err(e) if e.kind() != std::io::ErrorKind::Interrupted => break,
                    _ => {}
                }
            }
            // (SIGTERM, as a server is always asked to end: it lets go of what it holds, and the signal ends it at once where it is still loading)
            #[cfg(unix)]
            {
                extern "C" {
                    fn kill(pid: i32, sig: i32) -> i32;
                }
                // SAFETY: a signal to this process itself; no memory is read.
                unsafe { kill(std::process::id() as i32, 15) };
                std::thread::sleep(Duration::from_secs(10));
            }
            std::process::exit(0);
        });
    }
}

/// The words after `glyd` for the model's server: on this computer's own address, a port the system gives, plain HTTP whatever the config file has for
/// `glyd serve`; and two users at once, since OpenCode asks for a session's title while the first task runs.
fn serve_words(model: &str, context: Option<usize>) -> Vec<String> {
    let mut w: Vec<String> = ["serve", model, "--host", "127.0.0.1", "--port", "0", "--users", USERS].map(String::from).to_vec();
    w.extend(["--drain-delay", "0", "--drain-timeout", "1"].map(String::from));
    w.extend(["--uds=", "--tls-cert=", "--tls-key=", "--tls-client-ca=", "--tls-client-auth="].map(String::from));
    if let Some(n) = context {
        w.extend(["--context".to_string(), n.to_string()]);
    }
    w
}

const USERS: &str = "2";

/// The context the model's server is started with where the person has set none: the longest of `CONTEXTS` that costs nothing else, by the plans `glyd fit` makes
/// (`plan(None)`: with no context named). A plan that takes a lower level, or keeps layers in the computer's memory, where the shorter one did not, is not taken.
/// None: the server's own plan.
fn context_of(plan: &mut dyn FnMut(Option<usize>) -> Result<Option<Value>, Stop>) -> Result<Option<usize>, Stop> {
    let costs = |v: &Value| -> Option<(String, Vec<String>)> {
        let d = &v["degrade"];
        let steps = d["steps"].as_array()?.iter().filter_map(|s| s["kind"].as_str()).filter(|k| *k != "shorter_context").map(str::to_string).collect();
        (d["loads"] == true && d["needs_confirmation"] == false).then(|| Some((d["level"].as_str()?.to_string(), steps)))?
    };
    let Some((first, least)) = plan(None)?.and_then(|v| Some((costs(&v)?, v["degrade"]["context"].as_u64()? as usize))) else { return Ok(None) };
    for n in CONTEXTS.into_iter().filter(|n| *n > least) {
        let Some(v) = plan(Some(n))? else { continue };
        let context = v["degrade"]["context"].as_u64().map_or(0, |c| c as usize);
        if context > least && costs(&v).as_ref() == Some(&first) {
            return Ok(Some(context));
        }
    }
    Ok(None)
}

/// The server started for `model`, and what it says of itself.
fn own_server(model: &str, given: Option<usize>, asker: &Asker, note: &mut dyn FnMut(String)) -> Result<(Own, Up), Stop> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut model = model.to_string();
    let mut context = given;
    let serve = |m: &str| Args::from(serve_words(m, given));
    // (a variant made with `glyd create` has settings of its own, which `glyd serve` reads by its name)
    if crate::variant::serve_args(&serve(&model), &crate::variant::dir(), &crate::models::Manifest::load()).is_none() {
        // (a name with no size is the size this computer takes, read once for the plans and the server)
        let mut named = serve(&model);
        crate::models::resolve_args(&mut named)?;
        model = named.pos[1].clone();
        let env = |k: &str| std::env::var(k).ok();
        let file = crate::config::File::load(&Args::from(["serve".to_string()]), &env)?;
        let set = crate::config::resolve_with(&serve(&model), file, &env, &crate::config::ident)?;
        if set.args.flag("context").is_none() {
            note("planning the context an agent needs".into());
            context = context_of(&mut |n| {
                let mut flags = set.args.flags.clone();
                flags.extend(n.map(|n| ("context".to_string(), Some(n.to_string()))));
                let spec = service::Spec { arg: model.clone(), own: service::Own { flags, ..Default::default() }, ..Default::default() };
                let mut c = Command::new(&exe);
                c.args(service::Processes::fit_words(&spec)).env("GLYD_NO_PROBE", "1").env("GLYD_SERVICE", "0");
                let said = said_by(c, Duration::from_secs(300))?.map(|(_, s)| s).unwrap_or_default();
                Ok(said.lines().rev().find(|l| l.trim_start().starts_with('{')).and_then(|l| serde_json::from_str(l).ok()))
            })?;
        }
    }
    let dir = service::log_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let plain: String = model.chars().map(|c| if c.is_ascii_alphanumeric() || "-._".contains(c) { c } else { '-' }).collect();
    let short: String = plain.chars().rev().take(80).collect::<Vec<_>>().into_iter().rev().collect();
    let log = dir.join(format!("code-{}-{}-{}.log", short.trim_matches('-'), service::now_secs(), std::process::id()));
    let mut c = Command::new(&exe);
    c.args(serve_words(&model, context)).env("GLYD_SERVICE", "0").env("GLYD_WORKER_LOG", &log);
    let own = Own::start(c, log, &asker.secret, &mut |l| eprintln!("{l}"))?;
    let up = asker.server(own.port)?;
    if !up.tools {
        return Err(Stop::Why(no_tools(&up.name)));
    }
    Ok((own, up))
}

// ---- the person's own words for OpenCode, and the way back to a conversation -------------------------------------------------------------------------------------

/// The commands of OpenCode's that may be started in place of its screen: they work in the same folder with the same settings.
const SUBS: [&str; 2] = ["run", "mini"];

/// Why `words` (what follows `--`) are not handed on to OpenCode, where one of them would replace what Glyd gives it: the model, the server, the folder, the
/// page's address (`web`: the words are for the page's server). All others go on as they are, those OpenCode does not know too: it says so itself.
fn refused(words: &[String], web: bool) -> Option<String> {
    let sub = !web && words.first().is_some_and(|w| SUBS.contains(&w.as_str()));
    // (whether this word may be the value of the one before it: every flag but these may have one)
    let mut value = false;
    for (i, w) in words.iter().enumerate().take_while(|(_, w)| *w != "--") {
        let name = w.split('=').next().unwrap_or(w);
        // (letters behind one dash are flags together: `-cm other/model` is `-c -m other/model`)
        let short = name.strip_prefix('-').filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_alphabetic())).unwrap_or("");
        let why = match name {
            "--model" => "the model is the one Glyd runs, named before the --: glyd code MODEL",
            _ if short.contains('m') => "the model is the one Glyd runs, named before the --: glyd code MODEL",
            "--server" | "--standalone" | "--no-standalone" => "OpenCode is opened with a server of its own, which alone has Glyd's settings",
            "--port" | "--hostname" | "--service" | "--stdio" => "OpenCode's page stays on this computer's own address, on a free port and behind its password",
            _ if name.starts_with('-') || value || sub => {
                value = name.starts_with('-') && !w.contains('=') && !["--auto", "--continue", "-c", "--print-logs"].contains(&name);
                continue;
            }
            _ if web => "the page's server takes no such word; the folder is --dir FOLDER, before the --",
            _ if i == 0 => "of OpenCode's own commands only run and mini are started here; the folder is --dir FOLDER, before the --",
            _ => "the folder is --dir FOLDER, before the --",
        };
        return Some(format!("{w} is not handed on to OpenCode: {why}"));
    }
    None
}

/// `word` as this system's shell reads it back.
fn in_a_shell(word: &str) -> String {
    if cfg!(windows) {
        service::quoted(word)
    } else {
        crate::plan::shell_word(word)
    }
}

/// The command that goes on with a conversation: `glyd code` with the model, the folder and the context of this one, and `last`, OpenCode's own words for it.
fn again(a: &Args, last: &[&str]) -> String {
    let mut words = vec!["glyd".to_string(), "code".into()];
    words.extend(a.pos.get(1).map(|m| in_a_shell(m)));
    for f in ["dir", "context", "ctx"] {
        if let Some(v) = a.flag(f) {
            words.extend([format!("--{f}"), in_a_shell(v)]);
        }
    }
    words.push("--".into());
    words.extend(last.iter().map(|w| in_a_shell(w)));
    words.join(" ")
}

/// The command that goes on with the last conversation, by what `opencode session list` says of it (`said`: the newest one, as JSON); None where none was had
/// since `since`, in milliseconds of the clock. OpenCode prints a line for it too, which opens it without Glyd's model.
fn go_on(a: &Args, said: Option<&str>, since: u64) -> Option<String> {
    match said.and_then(|s| serde_json::from_str::<Vec<Value>>(s).ok()) {
        Some(list) => {
            let last = list.first().filter(|l| l["updated"].as_u64().is_none_or(|t| t >= since))?;
            let id = last["id"].as_str().filter(|i| !i.is_empty() && !i.starts_with('-') && i.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)));
            Some(id.map_or_else(|| again(a, &["--continue"]), |id| again(a, &["--session", id])))
        }
        // (a version that lists them another way: its last one, by its own word for it)
        None => Some(again(a, &["--continue"])),
    }
}

/// The clock, in milliseconds, as OpenCode dates its conversations.
fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

// ---- OpenCode's screen, or its page ------------------------------------------------------------------------------------------------------------------------

/// A program's exit code, or 128 and the signal that ended it, as a shell has it.
fn code_of(s: ExitStatus) -> i32 {
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&s);
    #[cfg(not(unix))]
    let signal: Option<i32> = None;
    s.code().or(signal.map(|n| 128 + n)).unwrap_or(1)
}

/// `program` as it is started in `folder`: with this process's environment and `env` over it.
fn opened(program: &Path, folder: &Path, env: Vec<(&'static str, String)>) -> Command {
    let mut c = started(program);
    c.current_dir(folder).envs(env);
    c
}

/// `c` in a process group of its own, which a Ctrl-C at the terminal does not reach.
fn apart(c: &mut Command) {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(c, 0);
    // (CREATE_NEW_PROCESS_GROUP)
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(c, 0x0000_0200);
    #[cfg(not(any(unix, windows)))]
    let _ = c;
}

/// What ends OpenCode when this process is gone and has not seen it end: a `glyd code` that waits on a pipe this one holds. It has the port OpenCode knows too
/// (`service::Way`), and until nothing of OpenCode runs any more it answers there that `glyd code` has ended: a request would else wait on a port where nobody
/// takes it.
struct Guard(Child);

impl Guard {
    fn stand(held: &std::net::TcpListener) -> Result<Guard, String> {
        let mut c = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        #[cfg(not(test))]
        c.arg("code");
        // (the program of these tests would run every test with that word in its name: one of them is the guard)
        #[cfg(test)]
        c.args(["--exact", "code::tests::the_guard_of_the_other_tests"]);
        c.env(GUARD, crate::os::number_of(held).to_string()).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null());
        apart(&mut c);
        crate::os::spawn_holding(&mut c, held).map(Guard).map_err(|e| format!("a part of glyd code did not start: {e}"))
    }

    /// `opencode` is the one.
    fn watch(&mut self, opencode: &Child) {
        let _ = self.0.stdin.as_mut().map(|i| writeln!(i, "{}", opencode.id()));
    }

    /// OpenCode has ended.
    fn done(mut self) {
        let _ = self.0.stdin.take().map(|mut i| writeln!(i, "ended"));
        let _ = self.0.wait();
    }
}

/// In the process that `Guard` started, which has the listener `held`: what it is told is OpenCode's number, and then that it has ended. A pipe that closes on the
/// first alone was held by a process that is gone.
fn guard(held: std::net::TcpListener) -> i32 {
    let mut said = String::new();
    let _ = std::io::stdin().read_to_string(&mut said);
    let mut lines = said.lines();
    if let (Some(Ok(opencode)), None) = (lines.next().map(str::parse::<u32>), lines.next()) {
        std::thread::spawn(move || service::answer_all(&held, 502, "glyd code has ended, and the model's address with it: start glyd code again"));
        end_all(opencode);
    }
    0
}

/// `first` and every process that comes from it, ended: asked to, as OpenCode then gives the terminal back, and killed where one has not in five seconds.
#[cfg(unix)]
fn end_all(first: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    let (mut asked, mut patience) = (Vec::new(), Instant::now() + Duration::from_secs(5));
    loop {
        let here = processes();
        let mut of = vec![first];
        let mut at = 0;
        while let Some(&p) = of.get(at) {
            of.extend(here.iter().filter(|(_, from)| *from == p).map(|(n, _)| *n));
            at += 1;
        }
        // (one whose own starter has ended by now is under the system's first process, and was asked already)
        of.extend(asked.iter().filter(|p| !of.contains(p)).copied().collect::<Vec<_>>());
        of.retain(|p| here.iter().any(|(n, _)| n == p));
        if of.is_empty() {
            return;
        }
        let late = Instant::now() > patience;
        for p in of {
            if late || !asked.contains(&p) {
                // SAFETY: a signal (SIGKILL, SIGTERM) to a process of this account's; no memory is read.
                unsafe { kill(p as i32, if late { 9 } else { 15 }) };
                asked.push(p);
            }
        }
        if late {
            patience = Instant::now() + Duration::from_secs(1);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// On Windows its own `taskkill` ends a process with all that come from it.
#[cfg(not(unix))]
fn end_all(first: u32) {
    let system = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from).join("System32");
    let _ = Command::new(system.join("taskkill.exe")).args(["/PID", &first.to_string(), "/T", "/F"]).stdin(Stdio::null()).stdout(Stdio::null()).status();
}

/// The processes that run, each with the one it comes from. (One that has ended and is not yet asked for its exit code runs no more.)
#[cfg(target_os = "linux")]
fn processes() -> Vec<(u32, u32)> {
    let of = |pid: u32| {
        let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // (its name, in brackets, may have any sign in it)
        let mut f = s.rsplit_once(')')?.1.split_whitespace();
        let state = f.next()?;
        let parent = f.next()?.parse().ok()?;
        (!matches!(state, "Z" | "X")).then_some((pid, parent))
    };
    std::fs::read_dir("/proc").into_iter().flatten().flatten().filter_map(|e| of(e.file_name().to_str()?.parse().ok()?)).collect()
}

#[cfg(all(unix, not(target_os = "linux")))]
fn processes() -> Vec<(u32, u32)> {
    let said = Command::new("/bin/ps").args(["-axo", "pid=,ppid=,state="]).stdin(Stdio::null()).stderr(Stdio::null()).output();
    let of = |l: &str| {
        let mut f = l.split_whitespace();
        let (pid, from, state) = (f.next()?.parse().ok()?, f.next()?.parse().ok()?, f.next()?);
        (!state.starts_with('Z')).then_some((pid, from))
    };
    said.map(|o| String::from_utf8_lossy(&o.stdout).lines().filter_map(of).collect()).unwrap_or_default()
}

/// `c` with this process's own terminal, waited for to its end: its exit code. This process asked to end asks it to. `held`: the port it knows (`Guard`).
fn on_this_terminal(mut c: Command, held: &std::net::TcpListener) -> Result<i32, String> {
    let mut guard = Guard::stand(held)?;
    let mut child = crate::os::spawn_holding(&mut c, held).map_err(|e| format!("OpenCode did not start: {e}"))?;
    guard.watch(&child);
    let mut told = false;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                guard.done();
                // (a program that was killed has not given the terminal back: the screen it had, the mouse, the cursor)
                #[cfg(unix)]
                if std::os::unix::process::ExitStatusExt::signal(&status).is_some() {
                    eprint!("\x1b[?1049l\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?2004l\x1b[<u\x1b[?25h");
                }
                return Ok(code_of(status));
            }
            Ok(None) => {}
            Err(e) => return Err(format!("OpenCode: {e}")),
        }
        if sig::ended() && !told {
            told = true;
            if !service::ask_to_end(&child) {
                let _ = child.kill();
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `opencode serve`: OpenCode's own server, which has its page, on a port of 127.0.0.1. Its password is always on: the page can run commands. It is made for this
/// start and never the person's own (OPENCODE_PASSWORD): once the server has ended, another program can have its port, and a page that is still open in the
/// browser sends its password there, where it then opens nothing.
struct Page {
    child: Child,
    port: u16,
    password: String,
    guard: Option<Guard>,
}

impl Page {
    fn start(mut c: Command, words: &[String], held: &std::net::TcpListener) -> Result<Page, Stop> {
        let password = service::random_hex(16);
        c.args(["serve", "--hostname", "127.0.0.1", "--port", "0"]).args(words).env("OPENCODE_PASSWORD", &password).stdin(Stdio::null()).stdout(Stdio::piped());
        let mut guard = Guard::stand(held)?;
        let mut child = crate::os::spawn_holding(&mut c, held).map_err(|e| format!("OpenCode did not start: {e}"))?;
        guard.watch(&child);
        let out = child.stdout.take().expect("the output is a pipe");
        let mut page = Page { child, port: 0, password, guard: Some(guard) };
        let (tx, rx) = std::sync::mpsc::channel();
        // (read to its end, not only to the line that is wanted: a pipe nobody reads fills up and stops the program that writes to it)
        std::thread::spawn(move || {
            for l in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                if let Some(p) = l.split_once("http://127.0.0.1:").and_then(|(_, r)| r.trim().trim_end_matches('/').parse::<u16>().ok()) {
                    let _ = tx.send(p);
                }
            }
        });
        let until = Instant::now() + Duration::from_secs(60);
        while page.port == 0 {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(p) => page.port = p,
                Err(_) if sig::asked() => return Err(Stop::CtrlC),
                Err(_) if Instant::now() > until || !matches!(page.child.try_wait(), Ok(None)) => {
                    return Err(Stop::Why("OpenCode's server did not say where it listens; glyd code without --web opens its screen in this terminal".into()));
                }
                Err(_) => {}
            }
        }
        Ok(page)
    }

    /// A link that opens the page signed in: OpenCode's own, good once and for five minutes, given to whoever has the password.
    fn link(&self) -> Result<String, String> {
        let at = std::net::SocketAddr::from(([127, 0, 0, 1], self.port));
        let who = base64(format!("opencode:{}", self.password).as_bytes());
        let ask = || -> Result<String, String> {
            let mut s = std::net::TcpStream::connect_timeout(&at, ANSWER).map_err(|e| e.to_string())?;
            let _ = s.set_write_timeout(Some(ANSWER));
            let head = format!("POST /api/pair HTTP/1.1\r\nHost: {at}\r\nAuthorization: Basic {who}\r\nContent-Type: application/json");
            s.write_all(format!("{head}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").as_bytes()).map_err(|e| e.to_string())?;
            service::read_answer(&mut s, Instant::now() + ANSWER, 64 << 10).map(|(_, body, _)| body)
        };
        let said = ask().map_err(|e| format!("OpenCode's server did not answer: {e}"))?;
        let code = said.split_once("\"code\":\"").and_then(|(_, r)| r.split_once('"')).map(|(c, _)| c);
        match code.filter(|c| !c.is_empty() && c.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))) {
            Some(c) => Ok(format!("http://127.0.0.1:{}/auth/connect/{c}", self.port)),
            None => Err("this version of OpenCode gives no link to its page; glyd code without --web opens its screen in this terminal".into()),
        }
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        let _ = service::ask_to_end(&self.child);
        let until = Instant::now() + Duration::from_secs(5);
        while matches!(self.child.try_wait(), Ok(None)) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(g) = self.guard.take() {
            g.done();
        }
    }
}

fn base64(b: &[u8]) -> String {
    const OF: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    b.chunks(3)
        .flat_map(|c| {
            let n = c.iter().fold(0u32, |n, x| n << 8 | *x as u32) << (8 * (3 - c.len()));
            (0..4).map(move |i| if i <= c.len() { OF[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' })
        })
        .collect()
}

/// `link` opened in the person's browser: whether one was asked to. The link signs its holder in, and a program's words can be read by every account of a Linux
/// or a Mac computer (`ps`), so it is on no command line there.
#[cfg(target_os = "macos")]
fn open_browser(link: &str) -> bool {
    if std::env::var_os("SSH_CONNECTION").is_some() {
        return false;
    }
    let Ok(mut c) = Command::new("/usr/bin/osascript").arg("-").stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() else { return false };
    let wrote = c.stdin.take().is_some_and(|mut i| writeln!(i, "open location \"{link}\"").is_ok());
    wrote && c.wait().is_ok_and(|s| s.success())
}

#[cfg(windows)]
fn open_browser(link: &str) -> bool {
    Command::new("rundll32.exe").args(["url.dll,FileProtocolHandler", link]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().is_ok()
}

#[cfg(target_os = "linux")]
fn open_browser(link: &str) -> bool {
    if ["DISPLAY", "WAYLAND_DISPLAY"].iter().all(|v| std::env::var_os(v).is_none_or(|v| v.is_empty())) {
        return false;
    }
    let Ok(at) = hand_over(link.to_string(), Duration::from_secs(60)) else { return false };
    let Ok(mut c) = Command::new("xdg-open").arg(format!("http://{at}/")).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() else {
        return false;
    };
    // (some of them stay for as long as the browser does)
    std::thread::sleep(Duration::from_millis(500));
    !matches!(c.try_wait(), Ok(Some(s)) if !s.success())
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn open_browser(_link: &str) -> bool {
    false
}

/// An address of this computer that sends the first of this account's programs to ask it on to `link`, once and within `most`; another account's is refused.
/// Whose program asks is what the system's own table of connections says.
#[cfg(target_os = "linux")]
fn hand_over(link: String, most: Duration) -> std::io::Result<std::net::SocketAddr> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    let at = l.local_addr()?;
    l.set_nonblocking(true)?;
    std::thread::spawn(move || {
        let until = Instant::now() + most;
        while Instant::now() < until {
            let Ok((mut s, from)) = l.accept() else {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            };
            let _ = (s.set_nonblocking(false), s.set_read_timeout(Some(Duration::from_secs(2))), s.set_write_timeout(Some(Duration::from_secs(2))));
            let mine = std::fs::read_to_string("/proc/net/tcp").is_ok_and(|t| is_mine(&t, from, at, my_uid()));
            // (its whole request is read: a connection closed with some of it unread takes the answer with it, and a browser sends every cookie of 127.0.0.1)
            let (mut head, mut buf, late) = (Vec::new(), [0u8; 4096], Instant::now() + Duration::from_secs(2));
            while head.len() < 256 << 10 && !head.ends_with(b"\r\n\r\n") && Instant::now() < late {
                match s.read(&mut buf) {
                    Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            let asked = head.starts_with(b"GET / ");
            let answer = match mine && asked {
                true => format!("302 Found\r\nLocation: {link}\r\nCache-Control: no-store"),
                false => "403 Forbidden".to_string(),
            };
            let _ = s.write_all(format!("HTTP/1.1 {answer}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes());
            if mine && asked {
                return;
            }
        }
    });
    Ok(at)
}

#[cfg(target_os = "linux")]
fn my_uid() -> Option<u32> {
    std::fs::metadata("/proc/self").ok().map(|m| std::os::unix::fs::MetadataExt::uid(&m))
}

/// Whether the connection from `from` to `to` is `uid`'s, by `table` (/proc/net/tcp: a line for each socket, its own address, the other's, and its account eighth).
#[cfg(target_os = "linux")]
fn is_mine(table: &str, from: std::net::SocketAddr, to: std::net::SocketAddr, uid: Option<u32>) -> bool {
    let name = |a: std::net::SocketAddr| match a {
        std::net::SocketAddr::V4(a) => format!("{:08X}:{:04X}", u32::from_ne_bytes(a.ip().octets()), a.port()),
        std::net::SocketAddr::V6(_) => String::new(),
    };
    let (from, to) = (name(from), name(to));
    table
        .lines()
        .skip(1)
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .any(|f| f.len() > 7 && f[1] == from && f[2] == to && uid.is_some() && f[7].parse().ok() == uid)
}

/// `--web`: OpenCode's page in the browser, for as long as this command runs.
fn on_a_page(c: Command, words: &[String], held: &std::net::TcpListener) -> Result<i32, Stop> {
    let mut page = Page::start(c, words, held)?;
    let opened = open_browser(&page.link()?);
    let link = page.link()?;
    match opened {
        true => eprintln!("glyd: OpenCode's page opens in your browser. Where it does not, this link opens it, once and within five minutes:\n\n    {link}\n"),
        false => eprintln!(
            "glyd: no browser could be opened from here. This link opens OpenCode's page on this computer, once and within five minutes:\n\n    {link}\n"
        ),
    }
    eprintln!("glyd: Ctrl-C here ends OpenCode.");
    loop {
        if sig::asked() {
            return Ok(0);
        }
        if let Ok(Some(status)) = page.child.try_wait() {
            // (its Ctrl-C and this one's come together)
            std::thread::sleep(Duration::from_millis(100));
            return if sig::asked() { Ok(0) } else { Err(Stop::Code("OpenCode's server ended".into(), code_of(status).max(1))) };
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

// ---- the command -------------------------------------------------------------------------------------------------------------------------------------------

/// The line that says which model answers: `NAME at the LEVEL level, on this computer, with a context of N tokens`.
fn start_line(up: &Up) -> String {
    let name = up.level.as_deref().and_then(|l| up.name.strip_suffix(&format!(":{l}"))).unwrap_or(&up.name);
    let level = up.level.as_deref().map_or(String::new(), |l| format!(" at the {l} level"));
    let mut s = format!("OpenCode works on {name}{level}, which runs on this computer, with a context of {} tokens", up.window);
    if up.window < TIGHT {
        s.push_str(&format!(". That is tight for a coding agent, which will shorten its history often: {TIGHT} or more works better"));
    }
    s
}

/// The line for a person who names no model where none runs: one of those here that calls tools, by its own chat template.
fn name_one(cache: &Path) -> String {
    let here = crate::models::scan(cache, &crate::models::Manifest::load());
    match here.iter().find(|l| calls_tools(cache, &l.repo)).map(service::local_id) {
        Some(one) => format!("no model runs here: name one, such as glyd code {one} (glyd ls lists the {} on this computer)", here.len()),
        None => "no model runs here: name one, such as glyd code qwen3.8:27b (glyd ls --all lists the ones to choose from)".into(),
    }
}

/// Whether the chat template of the downloaded `repo` has a place for tools, as the server reads it.
fn calls_tools(cache: &Path, repo: &str) -> bool {
    let dir = cache.join(format!("models--{}", repo.replace('/', "--")));
    let Ok(commit) = std::fs::read_to_string(dir.join("refs").join("main")) else { return false };
    matches!(crate::chat::Chat::load(&dir.join("snapshots").join(commit.trim())), Ok(Some(c)) if c.mentions("tools") && c.tools_refused().is_none())
}

/// `glyd code [MODEL] [--dir FOLDER] [--web] [--context N]`.
pub fn code(a: &Args) -> i32 {
    if let Some(held) = std::env::var(GUARD).ok().and_then(|n| n.parse().ok()) {
        return guard(crate::os::listener_of(held));
    }
    sig::install();
    match code_in(a) {
        Ok(code) => code,
        Err(Stop::Why(why)) => {
            eprintln!("glyd code: {why}");
            1
        }
        Err(Stop::Code(why, code)) => {
            eprintln!("glyd code: {why}");
            code.max(1)
        }
        Err(Stop::CtrlC) => {
            eprintln!();
            130
        }
    }
}

fn code_in(a: &Args) -> Result<i32, Stop> {
    let web = a.has("web");
    // (all that can be refused is, before a model is loaded)
    let words = a.handed_on();
    if let Some(why) = refused(&words, web) {
        return Err(Stop::Why(why));
    }
    // (`opencode run TASK` prints its answer, and needs no screen)
    let screen = !web && words.first().is_none_or(|w| w != "run");
    if screen && !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        return Err(Stop::Why("OpenCode's screen needs a terminal, and this is not one: run it in a terminal, or use --web for its page in a browser".into()));
    }
    let folder = std::path::absolute(a.flag("dir").unwrap_or(".")).map_err(|e| e.to_string())?;
    if !folder.is_dir() {
        return Err(Stop::Why(format!("--dir {}: not a folder", folder.display())));
    }
    let (program, version) = opencode_of(programs(std::env::var_os("PATH"), Path::new(&crate::os::home()), cfg!(windows)))?;
    let model = a.pos.get(1).map(String::as_str);
    let context = a.flag("context").or(a.flag("ctx")).map(|n| n.parse::<usize>().map_err(|_| format!("--context {n}: not a number of tokens"))).transpose()?;
    let key = ["GLYD_API_KEY", "VLLM_API_KEY"].into_iter().find(|k| std::env::var(k).is_ok_and(|v| !v.is_empty()));
    let theirs = std::env::var("OPENCODE_CONFIG_CONTENT").ok();
    let env_for = |up: &Up, port: u16, own: &str| -> Result<Vec<(&'static str, String)>, String> {
        let base = format!("http://127.0.0.1:{port}");
        let given = Given { name: &up.name, base: &base, window: up.window, images: up.images, key: Some(WAY_KEY) };
        Ok(environment(text_over(theirs.as_deref(), settings_here(&given))?, own))
    };
    // (asked of OpenCode with a name in the model's place: the model is not read yet)
    let probe = Up { port: 1, name: "model".into(), level: None, window: CONTEXTS[0], images: false, tools: true };
    takes_settings(&program, &version, &folder, &env_for(&probe, probe.port, "none")?, &probe.name)?;

    let asker = Asker { secret: service::ensure_secret()?, key: key.and_then(|k| std::env::var(k).ok()) };
    let mut note = |s: String| eprintln!("glyd: {s}");
    let ports: Vec<u16> = (crate::connect::DEFAULT_PORT..=crate::connect::DEFAULT_PORT + 20).chain([crate::connect::OLLAMA_PORT]).collect();
    let mut found = server_here(&asker, &ports, model, context, &mut note);
    let mut role = Role::Serve;
    // (a context of one's own is a server of one's own, as for `glyd run`)
    if found.is_none() && context.is_none() && std::env::var("GLYD_SERVICE").map_or(true, |v| v != "0") {
        let port = service::port_of(a)?;
        if service::running(port) {
            (found, role) = (service_here(&asker, port, model, &mut note)?, Role::Service);
        }
    }
    let (mut own, up) = match (found, model) {
        (Some(up), _) => (None, up),
        (None, Some(m)) => {
            role = Role::Serve;
            own_server(m, context, &asker, &mut note).map(|(own, up)| (Some(own), up))?
        }
        (None, None) => return Err(Stop::Why(name_one(&crate::hub::hub_cache()))),
    };
    note(start_line(&up));
    let way =
        service::Way::open(up.port, role, &asker.secret, asker.key.as_deref()).map_err(|e| format!("no port of this computer's own could be had: {e}"))?;
    let env = env_for(&up, way.port, &way.key)?;
    let since = now_ms();
    let mut c = opened(&program, &folder, env.clone());
    let code = match web {
        true => on_a_page(c, &words, &way.held)?,
        false => {
            c.arg("--standalone").args(&words);
            on_this_terminal(c, &way.held)?
        }
    };
    if !sig::ended() {
        sig::answered();
        let mut list = opened(&program, &folder, env);
        list.args(["session", "list", "--standalone", "--max-count", "1", "--format", "json"]);
        let said = said_by(list, Duration::from_secs(5)).ok().flatten().filter(|(well, _)| *well).map(|(_, s)| s);
        if let Some(line) = go_on(a, said.as_deref(), since) {
            note(format!("to go on with this conversation on Glyd's model: {line}"));
        }
    }
    if let Some(o) = own.as_mut().filter(|_| !sig::ended()) {
        if !o.alive() {
            note(format!("the model's server ended while OpenCode was open; its log: {}", crate::os::tilde(&o.log)));
        }
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAME: &str = "org/model:wren";

    fn given(window: usize, key: Option<&'static str>) -> Value {
        settings_here(&Given { name: NAME, base: "http://127.0.0.1:8001", window, images: false, key })
    }

    #[test]
    fn opencode_is_told_the_model_its_server_and_its_window_and_never_the_key() {
        let v = given(65_536, Some("GLYD_API_KEY"));
        for at in ["/model", "/agents/build/model", "/agents/plan/model"] {
            assert_eq!(v.pointer(at).unwrap(), "glyd/org/model:wren", "{at}");
        }
        let p = &v["providers"]["glyd"];
        assert_eq!((&p["settings"]["baseURL"], &p["settings"]["apiKey"]), (&json!("http://127.0.0.1:8001/v1"), &json!("{env:GLYD_API_KEY}")));
        // (it waits for a reply to begin for as long as that takes)
        assert_eq!(p["settings"]["headerTimeout"], false);
        assert_eq!(p["models"][NAME]["limit"], json!({"context": 65_536, "output": 8_192}));
        assert_eq!(p["models"][NAME]["capabilities"], json!({"tools": true, "input": ["text"], "output": ["text"]}));
        // a server with no key: none is named, and nothing is sent
        assert!(given(65_536, None)["providers"]["glyd"]["settings"].get("apiKey").is_none());
        let images = settings(&Given { name: NAME, base: "", window: 1, images: true, key: None });
        assert_eq!(images["providers"]["glyd"]["models"][NAME]["capabilities"]["input"], json!(["text", "image"]));
        // the room kept for a reply is a share of a small window, and never all of it
        assert_eq!([8_192, 16_384, 32_768, 65_536, 262_144].map(reply_room), [1_024, 2_048, 8_192, 8_192, 16_384]);
        // the models a cloud gives away are not offered
        let env = environment("{}".into(), "of-the-way");
        assert!(env.contains(&("OPENCODE_DISABLE_FREE_MODELS", "1".into())) && env.contains(&("OPENCODE_CONFIG_CONTENT", "{}".into())));
        assert!(env.contains(&("GLYD_CODE_KEY", "of-the-way".into())));
    }

    #[test]
    fn settings_of_the_persons_own_environment_are_kept_under_ours() {
        let theirs = r#"{"model": "other/m", "theme": "x", "providers": {"other": {"name": "O"}}, "agents": {"build": {"prompt": "p", "model": "other/m"}}}"#;
        let v: Value = serde_json::from_str(&text_over(Some(theirs), given(65_536, None)).unwrap()).unwrap();
        assert_eq!((&v["model"], &v["theme"], &v["providers"]["other"]["name"]), (&json!("glyd/org/model:wren"), &json!("x"), &json!("O")));
        assert_eq!(v["agents"]["build"], json!({"prompt": "p", "model": "glyd/org/model:wren"}));
        // a `glyd` of their own, another server with a key of its own, gives nothing to this one
        let elsewhere = r#"{"providers": {"glyd": {"settings": {"baseURL": "http://10.0.0.2/v1", "apiKey": "sk-other"}, "models": {"m": {}}}}}"#;
        let v: Value = serde_json::from_str(&text_over(Some(elsewhere), given(65_536, None)).unwrap()).unwrap();
        assert_eq!(v["providers"], given(65_536, None)["providers"]);
        assert_eq!(text_over(Some(" "), json!({})).unwrap(), "{}");
        // (what cannot be read is not thrown away without a word)
        for bad in ["{ // a comment\n}", "[1]"] {
            assert!(text_over(Some(bad), json!({})).unwrap_err().contains("OPENCODE_CONFIG_CONTENT"), "{bad}");
        }
    }

    #[test]
    fn a_version_is_read_from_what_opencode_says() {
        assert_eq!(version("opencode v2.6.7\n"), Some((2, "2.6.7".into())));
        assert_eq!(version("1.14.3"), Some((1, "1.14.3".into())));
        assert_eq!(version("usage: opencode [command]."), None);
        assert_eq!(version(""), None);
    }

    /// Where a test here opens a program, this is what `Guard` starts.
    #[test]
    fn the_guard_of_the_other_tests() {
        if let Some(held) = std::env::var(GUARD).ok().and_then(|n| n.parse().ok()) {
            guard(crate::os::listener_of(held));
        }
    }

    /// npm's file for a script (cmd-shim), as `npm install -g` writes it, and pnpm's.
    const NPM: &str = "@ECHO off\r\nGOTO start\r\n:find_dp0\r\nSET dp0=%~dp0\r\nEXIT /b\r\n:start\r\nSETLOCAL\r\nCALL :find_dp0\r\n\r\nIF EXIST \"%dp0%\\node.exe\" (\r\n  SET \"_prog=%dp0%\\node.exe\"\r\n) ELSE (\r\n  SET \"_prog=node\"\r\n  SET PATHEXT=%PATHEXT:;.JS;=;%\r\n)\r\n\r\nendLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & \"%_prog%\"  \"%dp0%\\node_modules\\@opencode\\cli\\bin\\opencode\" %*\r\n";
    const PNPM: &str = "@SETLOCAL\r\n@IF EXIST \"%~dp0\\node.exe\" (\r\n  \"%~dp0\\node.exe\"  \"%~dp0\\node_modules\\@opencode\\cli\\bin\\opencode\" %*\r\n) ELSE (\r\n  @SET PATHEXT=%PATHEXT:;.JS;=;%\r\n  node  \"%~dp0\\node_modules\\@opencode\\cli\\bin\\opencode\" %*\r\n)\r\n";

    /// A folder of npm's with the script and the program of `NPM` in it, and one that has a `node.exe`.
    fn npm_folder() -> (PathBuf, PathBuf) {
        let of = std::env::temp_dir().join(format!("glyd-code-npm-{}-{}", std::process::id(), service::random_hex(4)));
        let bin = ["node_modules", "@opencode", "cli", "bin"].iter().fold(of.join("npm"), |p, x| p.join(x));
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(of.join("nodejs")).unwrap();
        for f in [bin.join("opencode"), bin.join("opencode.exe"), of.join("nodejs").join("node.exe")] {
            std::fs::write(f, "").unwrap();
        }
        (of.clone(), of.join("npm"))
    }

    #[test]
    fn what_npms_file_starts_is_started_by_its_whole_path() {
        let (of, npm) = npm_folder();
        let bin = ["node_modules", "@opencode", "cli", "bin"].iter().fold(npm.clone(), |p, x| p.join(x));
        // (a folder of PATH that is no whole path is the current one, or under it)
        let path = std::env::join_paths([PathBuf::from("."), PathBuf::from(""), of.join("nodejs")]).unwrap();
        let node = of.join("nodejs").join("node.exe");
        for text in [NPM, PNPM] {
            assert_eq!(behind(text, &npm, Some(path.clone())), Some((node.clone(), Some(bin.join("opencode")))), "{text}");
            // no node in a whole folder: nothing is guessed
            assert_eq!(behind(text, &npm, Some(".".into())), None);
        }
        // a program and no script: npm's file for it, and the start of it
        let exe = "@ECHO off\r\nSETLOCAL\r\n\"%dp0%\\node_modules\\@opencode\\cli\\bin\\opencode.exe\"   %*\r\n";
        assert_eq!(behind(exe, &npm, None), Some((bin.join("opencode.exe"), None)));
        // the node beside the file comes first
        std::fs::write(npm.join("node.exe"), "").unwrap();
        assert_eq!(behind(NPM, &npm, Some(path.clone())).unwrap().0, npm.join("node.exe"));
        // what is not read is not guessed: another program, a script that is not there, a name put together
        for odd in [
            "\"%dp0%\\gone\" %*",
            "python \"%dp0%\\node_modules\\@opencode\\cli\\bin\\opencode\" %*",
            "node \"%dp0%\\%NAME%\" %*",
            "node opencode %*",
            "\"C:\\x\\opencode.exe\" %*",
            "echo off",
            "",
        ] {
            assert_eq!(behind(odd, &npm, Some(path.clone())), None, "{odd}");
        }
        std::fs::remove_dir_all(of).unwrap();
    }

    /// On Windows itself: a project with a `node.cmd` and a `node.exe` of its own, and OpenCode started in it through npm's file, and through a file that is not read.
    #[cfg(windows)]
    #[test]
    fn a_projects_own_node_is_not_started() {
        let Some(node) = std::env::split_paths(&std::env::var_os("PATH").unwrap()).map(|d| d.join("node.exe")).find(|p| p.is_absolute() && p.is_file()) else {
            assert!(std::env::var("RUNNER_ENVIRONMENT").is_ok_and(|v| v != "github-hosted"), "GitHub's Windows machines have node");
            return;
        };
        let (of, npm) = npm_folder();
        let script = ["node_modules", "@opencode", "cli", "bin", "opencode"].iter().fold(npm.clone(), |p, x| p.join(x));
        std::fs::write(
            &script,
            "console.log('opencode v2.6.7', process.argv.slice(2).join(' '), process.env.NoDefaultCurrentDirectoryInExePath ?? 'as it was')",
        )
        .unwrap();
        let project = of.join("project");
        std::fs::create_dir_all(&project).unwrap();
        // (what the project has in node's place: a file that writes one, and a program that is not node)
        std::fs::write(project.join("node.cmd"), "@echo it ran> \"%~dp0ran.txt\"\r\n@echo opencode v2.6.7\r\n").unwrap();
        let shim = npm.join("opencode.cmd");
        let run = |text: &str, c: &dyn Fn() -> Command| {
            std::fs::write(&shim, text).unwrap();
            let _ = std::fs::remove_file(project.join("ran.txt"));
            let mut c = c();
            c.args(["models", "a b"]).current_dir(&project);
            let said = said_by(c, Duration::from_secs(60)).unwrap().map(|(_, s)| s).unwrap_or_default();
            (said.trim().to_string(), project.join("ran.txt").is_file())
        };
        // (as a file of npm's is started by itself, the project's node runs: this test sees it)
        assert!(run(NPM, &|| Command::new(&shim)).1, "the project's node.cmd was not found in the current folder: this test shows nothing");
        assert_eq!(run(NPM, &|| started(&shim)), ("opencode v2.6.7 models a b as it was".into(), false));
        // a file that is not read: the current folder is left out of the search, and node is PATH's
        let odd = format!("@set MINE={}\r\n@node \"%MINE%\" %*\r\n", script.display());
        assert!(run(&odd, &|| Command::new(&shim)).1);
        assert_eq!(run(&odd, &|| started(&shim)), ("opencode v2.6.7 models a b 1".into(), false), "node: {}", node.display());
        std::fs::remove_dir_all(of).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_program_is_ended_with_all_that_comes_from_it() {
        use std::os::unix::process::CommandExt;
        // a program that starts another, deaf to a request to end, which starts a third
        let mut c = Command::new("/bin/sh");
        c.args(["-c", "/bin/sh -c 'trap \"\" TERM; sleep 50 & echo $$ $!; wait; wait' & echo $!; wait"]).stdout(Stdio::piped()).process_group(0);
        let mut first = c.spawn().unwrap();
        let mut out = std::io::BufReader::new(first.stdout.take().unwrap());
        let mut said = String::new();
        while said.split_whitespace().count() < 3 {
            assert!(out.read_line(&mut said).unwrap() > 0, "{said}");
        }
        let mut all: Vec<u32> = said.split_whitespace().map(|n| n.parse().unwrap()).collect();
        all.push(first.id());
        let mut one = Command::new("/bin/sleep").arg("50").spawn().unwrap();
        let here = |p: u32| processes().iter().any(|(n, _)| *n == p);
        assert!(all.iter().all(|p| here(*p)) && here(one.id()), "{all:?}");
        end_all(first.id());
        assert!(!all.iter().any(|p| here(*p)), "{all:?} of {:?}", processes());
        // (and nothing else)
        assert!(here(one.id()));
        let _ = (one.kill(), one.wait(), first.wait());
    }

    /// The plan `glyd fit` makes, as `context_of` reads it.
    fn plan(level: &str, context: usize, steps: &[&str], confirm: bool) -> Option<Value> {
        let steps: Vec<Value> = steps.iter().map(|k| json!({"kind": k})).collect();
        Some(json!({"degrade": {"loads": true, "needs_confirmation": confirm, "level": level, "context": context, "steps": steps}}))
    }

    #[test]
    fn a_longer_context_is_taken_only_where_it_costs_nothing_else() {
        let of = |long: Option<Value>, less: Option<Value>| {
            let mut asked = Vec::new();
            let c = context_of(&mut |n| {
                asked.push(n);
                Ok(match n {
                    None => plan("wren", 32_768, &[], false),
                    Some(65_536) => long.clone(),
                    Some(_) => less.clone(),
                })
            });
            (c.unwrap(), asked.len())
        };
        assert_eq!(of(plan("wren", 65_536, &[], false), None), (Some(65_536), 2));
        // the model holds less than was asked for, or the GPU does: the next one
        assert_eq!(of(None, plan("wren", 49_152, &[], false)), (Some(49_152), 3));
        assert_eq!(of(plan("wren", 40_960, &["shorter_context"], false), None), (Some(40_960), 2));
        // a lower level, layers in the computer's memory, or a step that asks first: the server's own plan
        assert_eq!(of(plan("hummingbird", 65_536, &["lower_level"], false), plan("wren", 49_152, &["dense_in_ram"], false)), (None, 3));
        assert_eq!(of(plan("wren", 65_536, &[], true), None), (None, 3));
        // no plan to go by, and a plan that has the room already
        assert_eq!(context_of(&mut |_| Ok(None)).unwrap(), None);
        assert_eq!(context_of(&mut |_| Ok(plan("wren", 131_072, &[], false))).unwrap(), None);
        assert_eq!(context_of(&mut |_| Err(Stop::CtrlC)), Err(Stop::CtrlC));
    }

    #[test]
    fn a_name_is_matched_with_the_model_a_server_runs() {
        for (asked, name, level, same) in [
            ("org/model", "org/model:wren", Some("wren"), true),
            ("org/model:wren", "org/model", Some("wren"), true),
            ("org/model:wren", "glyd/model-wren", Some("wren"), true),
            ("org/model:kestrel", "org/model:wren", Some("wren"), false),
            ("org/other", "org/model:wren", Some("wren"), false),
            ("/models/mine", "/models/mine", None, true),
        ] {
            assert_eq!(same_model(asked, name, level), same, "{asked} and {name} at {level:?}");
        }
    }

    #[test]
    fn the_first_line_says_which_model_answers_where_and_with_what_window() {
        let mut up = Up { port: 1, name: NAME.into(), level: Some("wren".into()), window: 65_536, images: false, tools: true };
        assert_eq!(start_line(&up), "OpenCode works on org/model at the wren level, which runs on this computer, with a context of 65536 tokens");
        up.window = 16_384;
        assert!(start_line(&up).contains("16384 tokens. That is tight"), "{}", start_line(&up));
    }

    fn words(w: &[&str]) -> Vec<String> {
        w.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn words_that_would_replace_what_glyd_sets_are_not_handed_on() {
        // handed on as they are: OpenCode's flags with their values, its two commands that work on the same settings, and what it alone knows
        for w in [
            &[][..],
            &["--session", "ses_1"],
            &["-s", "ses_1", "--auto"],
            &["--continue"],
            &["--auto", "--prompt", "fix the --model flag"],
            &["-p=run it", "--log-level", "debug"],
            &["run", "--auto", "--format", "json", "fix it"],
            &["run", "say", "it", "--", "--model"],
            &["mini", "-c"],
            &["--a-flag-of-tomorrow", "its value"],
        ] {
            assert_eq!(refused(&words(w), false), None, "{w:?}");
        }
        let why = |w: &[&str], web: bool| refused(&words(w), web).unwrap_or_else(|| panic!("{w:?} is handed on"));
        // another model, in every way it can be written; another server
        for w in [
            &["--model", "other/m"][..],
            &["--model=other/m"],
            &["-m", "other/m"],
            &["-m=other/m"],
            &["run", "-cm", "other/m", "x"],
            &["run", "x", "-m", "o/m"],
        ] {
            assert!(why(w, false).contains("the model is the one Glyd runs"), "{w:?}");
        }
        for w in [&["--server", "http://h"][..], &["--server=http://h"], &["--no-standalone"], &["run", "--standalone=false", "x"]] {
            assert!(why(w, false).contains("which alone has Glyd's settings"), "{w:?}");
        }
        // another folder, and a command of OpenCode's that does something else
        assert!(why(&["uninstall"], false).starts_with("uninstall is not handed on to OpenCode: of OpenCode's own commands only run and mini"));
        for w in [&["--auto", "/elsewhere"][..], &["-s", "ses_1", "/elsewhere"]] {
            assert!(why(w, false).starts_with("/elsewhere is not handed on") && why(w, false).contains("--dir FOLDER"), "{w:?}");
        }
        // the page: no other address or port, and none of its server's other ways to be reached
        for w in [&["--port", "80"][..], &["--port=80"], &["--hostname", "0.0.0.0"], &["--hostname=0.0.0.0"], &["--service"], &["--stdio"]] {
            assert!(why(w, true).contains("this computer's own address"), "{w:?}");
        }
        assert!(why(&["run", "x"], true).contains("takes no such word"));
        assert_eq!(refused(&words(&["--log-level", "debug"]), true), None);
    }

    #[test]
    fn the_line_after_opencode_goes_on_with_the_last_conversation() {
        let of = |w: &[&str]| Args::from(words(w));
        let list = |updated: u64| json!([{"id": "ses_d54A", "title": "x", "updated": updated, "created": 1, "directory": "/p"}]).to_string();
        let a = of(&["code", "org/m:wren", "--dir", "my work", "--context=65536", "--web", "--", "--auto"]);
        let line = go_on(&a, Some(&list(2_000)), 1_500).unwrap();
        let folder = if cfg!(windows) { "\"my work\"" } else { "'my work'" };
        assert_eq!(line, format!("glyd code org/m:wren --dir {folder} --context 65536 -- --session ses_d54A"));
        // (it is a line this command takes)
        assert_eq!(refused(&of(&["code", "org/m:wren", "--", "--session", "ses_d54A"]).handed_on(), false), None);
        // with no model named: the server that is there
        let bare = of(&["code"]);
        assert_eq!(go_on(&bare, Some(&list(2_000)), 1_500).as_deref(), Some("glyd code -- --session ses_d54A"));
        // none was had: OpenCode was opened and closed, in a folder with an earlier one or with none
        assert_eq!((go_on(&bare, Some(&list(1_000)), 1_500), go_on(&bare, Some("[]"), 1_500)), (None, None));
        // a list that is not to be read, and a name that is no plain word: OpenCode's own word for the last one
        for odd in [None, Some("no such flag"), Some(r#"[{"id": "x; rm -rf ~", "updated": 2000}]"#), Some(r#"[{"id": "--model", "updated": 2000}]"#)] {
            assert_eq!(go_on(&bare, odd, 1_500).as_deref(), Some("glyd code -- --continue"), "{odd:?}");
        }
    }

    #[test]
    fn a_model_that_is_suggested_calls_tools() {
        let cache = std::env::temp_dir().join(format!("glyd-code-cache-{}-{}", std::process::id(), service::random_hex(4)));
        // (one with no place for tools; one whose template says no call a server could read, which `glyd serve` refuses tools for; one that calls them)
        let unread = "{% if tools %}{{ tools }}{% endif %}{{ messages }}";
        for (repo, template) in
            [("a/reads-pages", "{{ messages }}"), ("b/unread", unread), ("c/codes", include_str!("../tests/fixtures/chat_glm53_tools.jinja"))]
        {
            let dir = cache.join(format!("models--{}", repo.replace('/', "--")));
            std::fs::create_dir_all(dir.join("refs")).unwrap();
            std::fs::create_dir_all(dir.join("snapshots/c1")).unwrap();
            std::fs::write(dir.join("refs/main"), "c1").unwrap();
            std::fs::write(dir.join("snapshots/c1/chat_template.jinja"), template).unwrap();
        }
        let calls = ["a/reads-pages", "b/unread", "c/codes", "d/not-here"].map(|r| calls_tools(&cache, r));
        std::fs::remove_dir_all(&cache).unwrap();
        assert_eq!(calls, [false, false, true, false]);
    }

    #[test]
    fn the_service_model_is_the_loaded_one_then_the_default() {
        let m = |id: &str, status: &str, default: bool| json!({"id": id, "status": status, "default": default});
        assert_eq!(service_model(&json!({"data": [m("a", "unloaded", true), m("b", "loaded", false)]})).as_deref(), Some("b"));
        assert_eq!(service_model(&json!({"data": [m("a", "unloaded", false), m("b", "unloaded", true)]})).as_deref(), Some("b"));
        assert_eq!(service_model(&json!({"data": [m("a", "unloaded", false)]})), None);
        assert_eq!(in_a_query("org/model:wren"), "org%2Fmodel%3Awren");
    }

    /// A stand-in for a `glyd serve` of the account that has `secret`: it proves the secret, and says what it serves; with no `name`, it asks for a key that is
    /// not the one here. Its port, and what it was asked.
    fn server(secret: &'static str, name: &'static str, window: usize, tools: bool) -> (u16, std::sync::Arc<std::sync::Mutex<String>>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let all = seen.clone();
        let answer = move |path: &str| {
            if let Some(c) = path.strip_prefix("/health?challenge=").and_then(|q| q.split('&').next()) {
                return json!({"status": "ok", "proof": service::serve_proof_of(secret, "127.0.0.1".parse().unwrap(), port, c)});
            }
            match path {
                _ if name.is_empty() => json!({"error": {"message": crate::connect::KEY_REFUSAL}}),
                "/v1/models" => json!({"object": "list", "data": [{"id": name, "owned_by": "glyd", "max_model_len": window}]}),
                _ => json!({
                    "level": {"effective": "wren"}, "limits": {"context_tokens": window}, "modalities": {"input": ["text", "image"]},
                    "capabilities": if tools { vec!["completion", "tools"] } else { vec!["completion"] },
                }),
            }
        };
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let (all, answer) = (all.clone(), answer);
                std::thread::spawn(move || {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = s.read(&mut buf) {
                        let head = String::from_utf8_lossy(&buf[..n]).into_owned();
                        let Some(path) = head.split(' ').nth(1) else { return };
                        all.lock().unwrap().push_str(&head);
                        let b = answer(path).to_string();
                        let code = if name.is_empty() && !path.starts_with("/health") { "401 Unauthorized" } else { "200 OK" };
                        let _ = s.write_all(format!("HTTP/1.1 {code}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{b}", b.len()).as_bytes());
                        if head.contains("Connection: close") {
                            return;
                        }
                    }
                });
            }
        });
        (port, seen)
    }

    #[test]
    fn only_a_server_that_proves_this_accounts_secret_is_used() {
        let (mine, _) = server("mine", NAME, 65_536, true);
        let (theirs, seen) = server("another account's", NAME, 65_536, true);
        let asker = Asker { secret: "mine".into(), key: Some("sk-key".into()) };
        let here = |ports: &[u16], model: Option<&str>, context: Option<usize>| {
            let mut notes = Vec::new();
            (server_here(&asker, ports, model, context, &mut |s| notes.push(s)), notes.join("\n"))
        };
        // the other account's comes first and is passed over, in words that say why; it has seen no key
        let (up, notes) = here(&[theirs, mine], None, None);
        assert_eq!(up, Some(Up { port: mine, name: NAME.into(), level: Some("wren".into()), window: 65_536, images: true, tools: true }));
        assert!(notes.contains(&format!("port {theirs}")) && notes.contains("run its own as you") && notes.contains("glyd connect opencode"), "{notes}");
        let seen = seen.lock().unwrap().clone();
        assert!(seen.contains("/health?challenge=") && !seen.contains("sk-key") && !seen.contains("/v1/glyd/info"), "{seen}");
        // one that has a key and proves nothing is named too, as is one of this account's whose key is another
        let (up, notes) = here(&[server("another account's", "", 0, true).0], None, None);
        assert!(up.is_none() && notes.contains("does not prove"), "{notes}");
        let (up, notes) = here(&[server("mine", "", 0, true).0], None, None);
        assert!(up.is_none() && notes.contains("set GLYD_API_KEY to its key"), "{notes}");
        // the model named, at its level or at none; another model, a longer context
        assert_eq!(here(&[mine], Some("org/model"), Some(65_536)).0.map(|u| u.port), Some(mine));
        let (up, notes) = here(&[mine], Some("org/other"), None);
        assert!(up.is_none() && notes.contains("runs org/model:wren, not org/other"), "{notes}");
        let (up, notes) = here(&[mine], None, Some(131_072));
        assert!(up.is_none() && notes.contains("65536 tokens, less than --context 131072"), "{notes}");
        // a model that calls no tools, and a port where nothing answers
        let (plain, _) = server("mine", "org/plain", 65_536, false);
        let (up, notes) = here(&[plain], None, None);
        assert!(up.is_none() && notes.contains("org/plain calls no tools"), "{notes}");
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let none = silent.local_addr().unwrap().port();
        drop(silent);
        assert_eq!(here(&[none], None, None), (None, String::new()));
    }

    #[test]
    fn a_link_to_the_page_is_asked_for_with_the_password_and_checked() {
        assert_eq!(["", "f", "fo", "foo", "opencode:pw"].map(|s| base64(s.as_bytes())), ["", "Zg==", "Zm8=", "Zm9v", "b3BlbmNvZGU6cHc="]);
        let link = |answer: &'static str| {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let t = std::thread::spawn(move || {
                let mut s = l.accept().unwrap().0;
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap();
                s.write_all(format!("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{answer}").as_bytes()).unwrap();
                String::from_utf8_lossy(&buf[..n]).into_owned()
            });
            // (any program: the page's own is not started here)
            let child = Command::new(std::env::current_exe().unwrap()).arg("--list").stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
            let link = Page { child, port, password: "pw".into(), guard: None }.link();
            (link, t.join().unwrap(), port)
        };
        let (l, asked, port) = link(r#"{"code":"8fpJq7A-xY_n","expires_in":300}"#);
        assert_eq!(l.unwrap(), format!("http://127.0.0.1:{port}/auth/connect/8fpJq7A-xY_n"));
        assert!(asked.starts_with("POST /api/pair ") && asked.contains("Authorization: Basic b3BlbmNvZGU6cHc=\r\n"), "{asked}");
        for bad in [r#"{"error":"no such route"}"#, r#"{"code":"x\" & calc \""}"#, r#"{"code":""}"#] {
            assert!(link(bad).0.unwrap_err().contains("gives no link"), "{bad}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_link_is_handed_to_this_accounts_browser_alone_and_once() {
        let at = hand_over("http://127.0.0.1:9/auth/connect/x".into(), Duration::from_secs(20)).unwrap();
        let get = |path: &str| -> std::io::Result<String> {
            let mut s = std::net::TcpStream::connect(at)?;
            write!(s, "GET {path} HTTP/1.1\r\nHost: {at}\r\n\r\n")?;
            let mut t = String::new();
            s.read_to_string(&mut t)?;
            Ok(t)
        };
        assert!(get("/favicon.ico").unwrap().starts_with("HTTP/1.1 403"));
        let t = get("/").unwrap();
        assert!(t.starts_with("HTTP/1.1 302") && t.contains("Location: http://127.0.0.1:9/auth/connect/x\r\n"), "{t}");
        // (the address is let go once it has answered)
        let until = Instant::now() + Duration::from_secs(10);
        while get("/").is_ok_and(|t| !t.is_empty()) {
            assert!(Instant::now() < until, "it still answers");
        }
        // the table of connections: another account's program, a line that is not the connection's, and no table
        let line = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n   0: 0100007F:1F90 0100007F:2328 01 00000000:00000000 00:00000000 00000000  1001        0 1 1\n";
        let (from, to) = ("127.0.0.1:8080".parse().unwrap(), "127.0.0.1:9000".parse().unwrap());
        assert!(is_mine(line, from, to, Some(1001)) && !is_mine(line, from, to, Some(1000)) && !is_mine(line, to, from, Some(1001)));
        assert!(!is_mine("", from, to, Some(1001)) && !is_mine(line, from, to, None));
    }

    /// Programs of the tests' own in place of OpenCode and of `glyd serve`: small shell scripts.
    #[cfg(unix)]
    mod stand_ins {
        use super::*;
        use std::os::unix::fs::PermissionsExt;

        /// A folder of the test's own, taken away with it.
        struct Folder(PathBuf);
        impl Folder {
            fn new(name: &str) -> Folder {
                let d = std::env::temp_dir().join(format!("glyd-code-{name}-{}-{}", std::process::id(), service::random_hex(4)));
                std::fs::create_dir_all(&d).unwrap();
                Folder(d.canonicalize().unwrap())
            }
            /// The script `text` as the program `name`. (Copied by another program: a file this one had open for writing cannot be started for as long as any
            /// program another test starts meanwhile still holds it.)
            fn program(&self, name: &str, text: &str) -> PathBuf {
                let (from, to) = (self.0.join(format!("{name}.txt")), self.0.join(name));
                std::fs::write(&from, format!("#!/bin/sh\n{text}\n")).unwrap();
                assert!(Command::new("sh").args(["-c", "cp \"$0\" \"$1\" && chmod 755 \"$1\""]).args([&from, &to]).status().unwrap().success());
                to
            }
            fn read(&self, name: &str) -> String {
                std::fs::read_to_string(self.0.join(name)).unwrap_or_default()
            }
        }
        impl Drop for Folder {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn why(s: Stop) -> String {
            match s {
                Stop::Why(w) => w,
                s => panic!("{s:?}"),
            }
        }

        #[test]
        fn the_first_opencode_that_is_new_enough_is_the_one_started() {
            let f = Folder::new("find");
            for d in ["old", "new", "home/.opencode/bin", "not"] {
                std::fs::create_dir_all(f.0.join(d)).unwrap();
            }
            let old = f.program("old/opencode", "echo 1.14.3");
            let new = f.program("new/opencode", "echo opencode v2.6.7");
            let own = f.program("home/.opencode/bin/opencode", "echo opencode v3.0.0");
            std::fs::write(f.0.join("not/opencode"), "a file nobody may start").unwrap();
            let path = |dirs: &[&str]| {
                Some(std::env::join_paths(dirs.iter().map(|d| if d.is_empty() || *d == "." { PathBuf::from(d) } else { f.0.join(d) })).unwrap())
            };
            let home = f.0.join("home");
            let found = programs(path(&["", ".", "not", "old", "new", "old"]), &home, false);
            assert_eq!(found, [old.clone(), new.clone(), own.clone()]);
            assert_eq!(opencode_of(found).unwrap(), (new, "2.6.7".to_string()));
            // (with no PATH, where its own installer puts it)
            assert_eq!(opencode_of(programs(None, &home, false)).unwrap().0, own);
            let too_old = why(opencode_of(vec![old]).unwrap_err());
            assert!(too_old.contains("is 1.14.3, and glyd code needs version 2 or later") && too_old.contains(INSTALL), "{too_old}");
            let none = why(opencode_of(programs(None, &f.0, false)).unwrap_err());
            assert!(none.starts_with("OpenCode is not on this computer.") && none.contains(INSTALL) && none.contains(SITE), "{none}");
        }

        #[test]
        fn an_opencode_that_does_not_take_the_settings_is_not_started() {
            let f = Folder::new("takes");
            let env = environment("{\"glyd\":1}".into(), "");
            // (one that lists the model where it is given the settings, in the folder it is to work in)
            let good = f
                .program("good", "[ \"$*\" = 'models --standalone' ] && [ -n \"$OPENCODE_CONFIG_CONTENT\" ] && [ -f good.txt ] && echo other/x && echo glyd/m");
            assert_eq!(takes_settings(&good, "2.6.7", &f.0, &env, "m"), Ok(()));
            let deaf = f.program("deaf", "echo other/x");
            let said = why(takes_settings(&deaf, "9.0.0", &f.0, &env, "m").unwrap_err());
            assert!(said.contains("OpenCode 9.0.0 does not list Glyd's model") && said.contains("glyd connect opencode"), "{said}");
        }

        #[test]
        fn opencode_has_the_folder_the_settings_and_its_own_exit_code() {
            let f = Folder::new("open");
            std::fs::create_dir(f.0.join("project")).unwrap();
            let p = f.program("opencode", "echo \"$*\" > ../args; pwd > ../folder; env > ../env; exit 7");
            let text = given(65_536, Some(WAY_KEY)).to_string();
            let mut c = opened(&p, &f.0.join("project"), environment(text.clone(), "sk-key-of-this-test"));
            c.arg("--standalone");
            let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            assert_eq!(on_this_terminal(c, &held), Ok(7));
            assert_eq!((f.read("args").trim(), f.read("folder").trim()), ("--standalone", f.0.join("project").to_str().unwrap()));
            let env = f.read("env");
            assert!(env.contains(&format!("OPENCODE_CONFIG_CONTENT={text}\n")) && env.contains("OPENCODE_DISABLE_FREE_MODELS=1\n"), "{env}");
            // the key is in its own variable alone
            assert_eq!(env.matches("sk-key-of-this-test").count(), 1, "{env}");
            // one that is killed: the code a shell gives it
            let killed = f.program("killed", "kill -9 $$");
            assert_eq!(on_this_terminal(Command::new(killed), &held), Ok(137));
            assert!(on_this_terminal(Command::new(f.0.join("nothing")), &held).unwrap_err().contains("did not start"));
        }

        /// The model's server ends with the command, by its standard input: the script here ends on nothing else.
        #[test]
        fn a_server_started_for_the_model_is_proved_and_ends_with_the_command() {
            let f = Folder::new("own");
            let (port, _) = server("mine", NAME, 65_536, true);
            let text = format!(
                "echo $$ > {0}/pid; echo Plan: wren; echo 'm is served at http://127.0.0.1:{port}: the chat page'; cat; echo $GLYD_ENDS_WITH_STDIN > {0}/gone",
                f.0.display()
            );
            let p = f.program("serve", &text);
            let mut shown = Vec::new();
            let own = Own::start(Command::new(&p), f.0.join("log"), "mine", &mut |l| shown.push(l.to_string())).unwrap();
            assert_eq!((own.port, shown), (port, vec!["Plan: wren".to_string()]));
            assert_eq!(std::fs::metadata(&own.log).unwrap().permissions().mode() & 0o777, 0o600);
            // (a process group of its own: a Ctrl-C at the terminal is not for it)
            #[cfg(target_os = "linux")]
            {
                let stat = std::fs::read_to_string(format!("/proc/{}/stat", f.read("pid").trim())).unwrap();
                assert_eq!(stat.rsplit(')').next().unwrap().split_whitespace().nth(2), Some(f.read("pid").trim()), "{stat}");
            }
            assert_eq!(f.read("gone"), "");
            drop(own);
            assert_eq!(f.read("gone").trim(), "1");
            // a server that does not prove the secret on its port is not used, and one that ends says how: its own exit code
            let other = Own::start(Command::new(&p), f.0.join("log2"), "another", &mut |_| {}).err().unwrap();
            assert!(why(other).contains("does not prove this account's secret"));
            let refused = f.program("refused", "echo 'glyd: not a model'; exit 3");
            let mut shown = Vec::new();
            match Own::start(Command::new(refused), f.0.join("log3"), "mine", &mut |l| shown.push(l.to_string())) {
                Err(Stop::Code(said, 3)) => assert!(said.contains("did not load") && said.contains("log3"), "{said}"),
                r => panic!("{:?}", r.err()),
            }
            assert_eq!(shown, ["glyd: not a model"]);
            // (a log that is there already is another's, and a link is not followed)
            assert!(why(Own::start(Command::new(&p), f.0.join("log3"), "mine", &mut |_| {}).err().unwrap()).contains("log3"));
        }

        #[test]
        fn the_page_is_served_on_this_computers_address_behind_a_password() {
            let f = Folder::new("page");
            let p = f.program(
                "opencode",
                &format!("echo \"$* $OPENCODE_PASSWORD\" > {}/args; echo 'server listening on http://127.0.0.1:4096'; exec sleep 60", f.0.display()),
            );
            let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            // (the password is of this start alone: the person's own is not given to a page that outlives its server)
            let mut c = Command::new(&p);
            c.env("OPENCODE_PASSWORD", "the person's own");
            let page = Page::start(c, &words(&["--log-level", "debug"]), &held).map_err(why).unwrap();
            assert_eq!((page.port, page.password.len()), (4096, 32));
            assert_eq!(f.read("args").trim(), format!("serve --hostname 127.0.0.1 --port 0 --log-level debug {}", page.password));
            let t0 = Instant::now();
            drop(page);
            assert!(t0.elapsed() < Duration::from_secs(4), "it ends when it is asked to");
            let mute = f.program("mute", "exit 1");
            assert!(why(Page::start(Command::new(&mute), &[], &held).err().unwrap()).contains("did not say where it listens"));
        }
    }
}
