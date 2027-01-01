//! `glyd code [MODEL]`: a coding agent opened in a folder and already working on the model that Glyd runs on this computer. The agent is Glyd Code, Glyd's own
//! build of OpenCode (https://opencode.ai, MIT; the folder `code/`), or an OpenCode that is installed here: a project of its own, of which nothing is changed.
//! The settings go in the environment of that one process (`OPENCODE_CONFIG_CONTENT`), and the person's own settings, providers and models stay as they are.
//! `-- WORDS` go to the agent, but for those that would replace what Glyd gives it (`refused`).
//!
//! The model: a server of this account that runs here already (`server_here`, `service_here`), else one started for it (`Own`), which ends when the agent does,
//! and when this process does, however it ends (`when_starter_ends`): a service of its own for Glyd Code, whose list has every model of this computer
//! (`own_service`), a `glyd serve` for an OpenCode (`own_server`). An agent runs the commands its model asks for, so each of its requests goes to a server that
//! has proved this account's secret for that request, through an address of this process's own (`service::Way`): another program that has the server's port, from
//! the start or once the server has ended, could otherwise run commands as the person at the keyboard. This process's own port stays taken for as long as the
//! agent runs, and the agent ends when this process does, however it ends (`Guard`).

use crate::args::Args;
use crate::service::{self, NotSent, Role};
use crate::ui::Moving;
use serde_json::{json, Value};
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

pub(crate) mod instructions;
mod kin;
mod more;
mod named;
pub(crate) mod tool_servers;
mod which;

use named::Model;
pub(crate) use which::{first_of, runs_here, Asked};
use which::{Wanted, Whose};

/// The context an agent is given where the person names none, and the next one tried where the model or the GPU does not hold it. (OpenCode shortens its
/// history well before the window is full: at about half of 32,768 tokens, and three quarters of 65,536.)
const CONTEXTS: [usize; 3] = [65_536, 49_152, TIGHT];

/// The context under which it is said that an agent has little room.
const TIGHT: usize = 32_768;

/// The oldest OpenCode that reads these settings: version 1 had another form of them.
const OLDEST: u32 = 2;

/// The variable that tells a `glyd serve` or a `glyd service` that its standard input is held by the program that started it: it ends when that does
/// (`when_starter_ends`).
pub(crate) const LIFELINE: &str = "GLYD_ENDS_WITH_STDIN";

/// The variable with the key of this session's own address, which OpenCode sends (`service::Way`).
pub(crate) const WAY_KEY: &str = crate::cmdtable::AGENTS_SHELL;

/// The variable with the address where Glyd Code gets the key of its screen, once (`service::SCREEN`); set where it has a screen. Glyd Code takes it out of its own
/// environment as it starts.
const SCREEN_AT: &str = "GLYD_CODE_SCREEN";

/// The variable with what of Glyd's own the agent's tools ask about each time (`kept_apart`).
const APART: &str = "GLYD_CODE_ASKS";

/// The variable that makes a `glyd code` the process that ends OpenCode when the one that started both is gone (`Guard`): the listener it was given, by its number.
const GUARD: &str = "GLYD_CODE_GUARD";

/// OpenCode's own site, and its install line for this system.
const SITE: &str = "https://opencode.ai";
const INSTALL: &str = if cfg!(windows) { "npm install -g @opencode/cli" } else { "curl -fsSL https://opencode.ai/v2/install | bash" };

// ---- the settings OpenCode is given ------------------------------------------------------------------------------------------------------------------------

/// What OpenCode is told of a server: the model's name, the server's address, the context window, whether the model reads images, how it thinks (None: not
/// known, and OpenCode then offers what it offers of any model), and the environment variable that has the server's key, where it has one.
pub struct Given<'a> {
    pub name: &'a str,
    pub base: &'a str,
    pub window: usize,
    pub images: bool,
    pub thinks: Option<Thinks>,
    pub key: Option<&'a str>,
    /// The room for a reply that the person chose (`room_of`).
    pub room: Option<usize>,
}

/// What a person can choose of a model's thinking, by its chat template and its server's settings (`thinks_of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinks {
    /// Nothing: it does not think, or always does.
    Fixed,
    /// How much, by OpenCode's own three words; `off`: and not at all.
    Effort { off: bool },
    /// Whether it does.
    Switch,
}

/// OpenCode's names for a model that does not think and for one that does. It has its short jobs (a conversation's title) done by the first.
const NO_THINKING: &str = "none";
const THINKING: &str = "thinking";

impl Thinks {
    /// The choices as OpenCode lists them (`/variants`), each with what it adds to a request.
    fn choices(self) -> Value {
        let switch = |id: &str, on: bool| json!({"id": id, "body": {"chat_template_kwargs": {"enable_thinking": on}}});
        match self {
            Thinks::Fixed => json!([]),
            Thinks::Effort { off } => {
                let mut all = if off { vec![switch(NO_THINKING, false)] } else { Vec::new() };
                all.extend(["low", "medium", "high"].map(|e| json!({"id": e, "settings": {"reasoningEffort": e}})));
                json!(all)
            }
            Thinks::Switch => json!([switch(NO_THINKING, false), switch(THINKING, true)]),
        }
    }
}

/// The most tokens of one reply that OpenCode asks for, its thinking with them: a quarter of the window, up to the 32,000 that it gives a model that says nothing. It
/// asks for less where the conversation leaves less, but it counts new text by its letters, and dense text (code, JSON, the tools' own descriptions) has more tokens
/// than that; a prompt and a reply that do not fit the window together are refused by the server. With half of a window of 32,768 for the reply, instructions of
/// 17,000 tokens were refused at every message, also after the conversation was shortened.
pub(crate) fn reply_room(window: usize) -> usize {
    match window {
        0..32_768 => window / 8,
        _ => (window / 4).min(32_000),
    }
}

/// The most tokens of one reply that a person may choose for a window: a quarter of it, for the same reason.
pub(crate) fn most_room(window: usize) -> usize {
    window / 4
}

/// The most tokens of one reply: what the person chose (`--reply-room`), as far as the window has it, else `reply_room`. (`replyRoom` in the provider's own glyd.ts is the same.)
pub(crate) fn room_of(window: usize, chosen: Option<usize>) -> usize {
    chosen.map_or_else(|| reply_room(window), |n| n.min(most_room(window)).max(1))
}

/// The most tokens of one reply in the settings of the other tools. Some ask for all of it whatever the conversation has taken, and are refused where both do not fit.
pub(crate) fn reply_share(window: usize) -> usize {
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
    let mut model = json!({
        "name": g.name,
        "capabilities": {"tools": true, "input": input, "output": ["text"]},
        "limit": {"context": g.window, "output": room_of(g.window, g.room)},
    });
    if let Some(t) = g.thinks {
        model["variants"] = t.choices();
    }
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

/// `v` (`settings_here`) with the other models of the same server in its list. No window is given for them: each has the one it is loaded with, which Glyd Code
/// asks Glyd for.
fn with_others(mut v: Value, others: &[String]) -> Value {
    for name in others {
        v["providers"]["glyd"]["models"][name] = json!({"name": name, "capabilities": {"tools": true, "input": ["text"], "output": ["text"]}});
    }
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
/// Glyd Code needs neither word: it has none of those models and fetches no list. It is told how it is opened again (`again`), for the line it ends with.
fn environment(settings: String, key: &str, ours: Option<String>) -> Vec<(&'static str, String)> {
    let mut env = vec![("OPENCODE_CONFIG_CONTENT", settings), (WAY_KEY, key.into())];
    match ours {
        Some(again) => env.push(("GLYD_CODE_AGAIN", again)),
        None => env.extend([("OPENCODE_DISABLE_FREE_MODELS", "1".into()), ("OPENCODE_DISABLE_MODELS_FETCH", "1".into())]),
    }
    env
}

/// What the agent's tools ask the person about every time, whatever was allowed before and with `--auto` too, each as `TOOL:WHAT` with `*` for any text: a change of
/// one of Glyd's settings files `files`, or of what is in its folder, by the tools that edit files, and a shell command that names either. For an agent that works in
/// `folder`. (`glyd config set` is told by the program itself, from the words of the command: code/files/packages/core/src/glyd-apart.ts. A command is judged by its
/// words: a script that it starts, and that reaches the file, is not told from another, as docs/guide/src/tools.md says.)
fn kept_apart(files: &[PathBuf], secret: &Path, folder: &Path) -> Vec<String> {
    let text = |p: &Path| p.display().to_string().replace('\\', "/");
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let inside = format!("{}/", text(folder));
    // the account's secret, by which its programs know each other's requests, by its bare name from wherever it is named, to read it too; and the state folder that has
    // it and the note of the settings file (src/own_settings.rs), by its last two parts
    let state = secret.parent().unwrap_or(Path::new("/"));
    let last = format!("{}/{}", state.parent().map(name).unwrap_or_default(), name(state));
    let mut of: Vec<String> = ["read", "edit", "shell"].map(|tool| format!("{tool}:*{}*", name(secret))).to_vec();
    of.extend([format!("edit:{}", text(secret)), format!("edit:{}/*", text(state)), format!("edit:*{last}/*"), format!("shell:*{last}*")]);
    // (a link to the file, and the file)
    for f in files.iter().flat_map(|f| std::iter::once(f.clone()).chain(std::fs::canonicalize(f).ok().filter(|c| c != f))) {
        let dir = f.parent().unwrap_or(Path::new("/"));
        // (a folder of Glyd's own is kept whole; a file that the person put elsewhere, alone)
        let own = name(dir) == "glyd";
        for p in std::iter::once(text(&f)).chain(own.then(|| format!("{}/*", text(dir)))) {
            // (inside the folder that the agent works in, a file is named from there)
            of.extend(p.strip_prefix(&inside).map(|r| format!("edit:{r}")));
            of.push(format!("edit:{p}"));
        }
        if own {
            of.extend([format!("external_directory:{}", text(dir)), format!("external_directory:{}/*", text(dir))]);
            of.extend([format!("shell:*glyd/{}*", name(&f)), format!("shell:*{}/glyd*", dir.parent().map(name).unwrap_or_default())]);
        } else {
            of.push(format!("shell:*{}*", name(&f)));
        }
    }
    of
}

/// Glyd's settings files that the agent is kept apart from: the usual one, whether it is there or read or not, and the one that GLYD_CONFIG names (`named`).
fn settings_files(usual: PathBuf, named: Option<std::ffi::OsString>) -> Vec<PathBuf> {
    let named = named.filter(|n| !n.is_empty() && n != "none").map(PathBuf::from);
    let named = named.map(|n| std::path::absolute(&n).unwrap_or(n)).filter(|n| *n != usual);
    std::iter::once(usual).chain(named).collect()
}

// ---- Glyd Code, or the OpenCode that is here -------------------------------------------------------------------------------------------------------------

/// The agent that is opened.
#[derive(Clone, Debug, PartialEq)]
struct Agent {
    program: PathBuf,
    version: String,
    /// Glyd Code; else an OpenCode of the person's.
    ours: bool,
}

impl Agent {
    fn name(&self) -> &'static str {
        if self.ours {
            "Glyd Code"
        } else {
            "OpenCode"
        }
    }

    /// The agent as it is started in `folder`: with this process's environment and `env` over it. Glyd Code gets no variable that the person has set for an
    /// OpenCode, but the one that says where Git's shell is on Windows.
    fn opened(&self, folder: &Path, env: Vec<(&'static str, String)>) -> Command {
        let mut c = started(&self.program);
        c.current_dir(folder);
        if self.ours {
            for (k, _) in std::env::vars_os() {
                if k.to_string_lossy().starts_with("OPENCODE_") && k != "OPENCODE_GIT_BASH_PATH" {
                    c.env_remove(k);
                }
            }
        }
        c.envs(env);
        c
    }
}

const PROGRAM: &str = if cfg!(windows) { "glyd-code.exe" } else { "glyd-code" };
/// What the question says of the download (`code/build.sh` stops where an archive is far from it).
const SIZE: &str = "about 130 MB";
/// Whether Glyd's releases have Glyd Code's files, as the release's own job reads it.
const RELEASED: &str = include_str!("../../code/released.txt");

fn released(said: &str) -> bool {
    said.lines().find(|l| !l.starts_with('#')).and_then(|l| l.split_whitespace().next()) == Some("yes")
}

/// Whether there is a Glyd Code for this system (`update.rs`: `code_asset`).
const MADE: bool = cfg!(any(
    all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")),
    all(target_os = "macos", target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
));

/// Where Glyd Code's programs are kept, one folder for each version (`glyd update --glyd-code` puts them there), with the file that remembers a "no".
fn programs_kept() -> PathBuf {
    crate::store::cache_root().join("programs")
}

/// The Glyd Code programs in `kept`: this Glyd's own version, and the newest of another one.
fn kept_here(kept: &Path) -> (Option<Agent>, Option<Agent>) {
    let mut all: Vec<(Vec<u64>, Agent)> = std::fs::read_dir(kept)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let version = e.file_name().to_str()?.strip_prefix("glyd-code-")?.to_string();
            let program = e.path().join(PROGRAM);
            let order = version.split(|c: char| !c.is_ascii_digit()).map(|n| n.parse().unwrap_or(0)).collect();
            runs(&program).then_some((order, Agent { program, version, ours: true }))
        })
        .collect();
    all.sort_by(|a, b| a.0.cmp(&b.0));
    let own = all.iter().position(|(_, a)| a.version == env!("CARGO_PKG_VERSION")).map(|i| all.remove(i).1);
    (own, all.pop().map(|(_, a)| a))
}

/// What the person says to the question whether something is to be downloaded: anything that begins with n is a no, as is no answer at all; Enter is a yes.
fn says_yes(line: Option<&str>) -> bool {
    line.is_some_and(|l| !l.trim_start().starts_with(['n', 'N']))
}

/// The line the person types in answer to a question; None at the end of the input.
fn answered() -> Result<Option<String>, Stop> {
    unless_stopped(|| {
        let mut l = String::new();
        std::io::stdin().read_line(&mut l).ok().filter(|n| *n > 0).map(|_| l)
    })
}

/// The agent for this command: the one of GLYD_CODE_PROGRAM; the Glyd Code kept here, one of another version replaced by this Glyd's own first; else, once the
/// person has said yes, the one that is downloaded now. An OpenCode that is installed is opened where the person said no (which is remembered), where nobody is
/// there to ask, on a system that Glyd Code is not made for, and while no release has it (`released`).
fn agent_here(note: &mut dyn FnMut(String)) -> Result<Agent, Stop> {
    if let Some(p) = std::env::var_os("GLYD_CODE_PROGRAM").filter(|p| !p.is_empty()).map(PathBuf::from) {
        let mut c = Command::new(&p);
        c.arg("--version");
        let said = said_by(c, Duration::from_secs(30))?.map(|(_, s)| s).unwrap_or_default();
        return match said.lines().next().and_then(|l| l.strip_prefix("Glyd Code ")) {
            Some(v) => Ok(Agent { program: std::path::absolute(&p).unwrap_or(p), version: v.trim().to_string(), ours: true }),
            None => Err(Stop::Why(format!("GLYD_CODE_PROGRAM names {}, which does not say that it is Glyd Code (--version)", p.display()))),
        };
    }
    let at = programs(std::env::var_os("PATH"), Path::new(&crate::os::home()), cfg!(windows));
    // (an OpenCode is started, even for its version, only where it is what is opened: it writes into folders of its own as it does)
    let here = !at.is_empty();
    let theirs = || opencode_of(at.clone());
    let found = |x: Result<(PathBuf, String), Stop>| x.map(|(program, version)| Agent { program, version, ours: false });
    let kept = programs_kept();
    let (own, other) = kept_here(&kept);
    if let Some(own) = own {
        return Ok(own);
    }
    if !MADE || !released(RELEASED) {
        return found(theirs());
    }
    let (no, get) = (kept.join("glyd-code.no"), "glyd update --glyd-code");
    if other.is_none() {
        if here && no.is_file() {
            match found(theirs()) {
                Err(Stop::Why(_)) => {}
                x => return x,
            }
        }
        let how = format!("Glyd's own build of it, Glyd Code, is downloaded ({SIZE}) with\n\n    {get}");
        if !(std::io::stdin().is_terminal() && std::io::stderr().is_terminal()) {
            return found(theirs()).map_err(|e| match e {
                Stop::Why(why) => Stop::Why(format!("{why}\n\n{how}")),
                e => e,
            });
        }
        let said = format!(
            "glyd code opens Glyd Code, a coding agent: Glyd's own build of OpenCode ({SITE}, MIT), which is a project of its own and has no part in this one.\n\
             It is not on this computer yet: a download of {SIZE}, checked as Glyd's other files are, into {}. glyd code --remove takes it away again.",
            crate::os::tilde(&kept)
        );
        eprintln!("{}", crate::ui::wrapped(&said));
        let instead = if here { " (n opens the OpenCode that is installed here)" } else { "" };
        eprint!("{}", crate::ui::wrapped(&format!("Download it now?{instead} [Y/n] ")));
        if !says_yes(answered()?.as_deref()) {
            let theirs = found(theirs()).map_err(|e| match e {
                Stop::Why(why) => Stop::Why(format!("{why}\n\n{how}")),
                e => e,
            })?;
            let _ = std::fs::create_dir_all(&kept).and_then(|_| std::fs::write(&no, "glyd code opens the OpenCode that is installed here\n"));
            note(format!("the OpenCode here is opened, now and from now on; {get} gets Glyd Code later"));
            return Ok(theirs);
        }
    }
    // (`glyd-engine code` too: `update` is a command of the glyd beside it)
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let exe = Some(exe.with_file_name(format!("glyd{}", std::env::consts::EXE_SUFFIX))).filter(|p| p.is_file()).unwrap_or(exe);
    // (what it says goes with this command's own words: `glyd code MODEL -- run TASK` prints an answer that another program may read)
    let got =
        Command::new(exe).args(["update", "--glyd-code"]).env("GLYD_CACHE", crate::store::cache_root()).stdin(Stdio::null()).stdout(std::io::stderr()).status();
    if sig::asked() {
        return Err(Stop::CtrlC);
    }
    match (kept_here(&kept).0, other) {
        (Some(own), _) if got.is_ok_and(|s| s.success()) => {
            let _ = std::fs::remove_file(&no);
            Ok(own)
        }
        (_, Some(old)) => {
            note(format!("Glyd Code {} is opened, which is here", old.version));
            Ok(old)
        }
        _ => Err(Stop::Why("Glyd Code was not downloaded, for the reason above".into())),
    }
}

/// `glyd code --remove`: Glyd Code's programs taken away, and what a no was remembered with. What the person has made with it stays, and is named.
fn remove(kept: &Path) -> Result<String, String> {
    let mut gone = 0;
    for e in std::fs::read_dir(kept).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name == "glyd-code.no" {
            let _ = std::fs::remove_file(e.path());
        } else if name.starts_with("glyd-code-") || name == ".glyd-code.update" {
            std::fs::remove_dir_all(e.path()).map_err(|e2| format!("{}: {e2}", e.path().display()))?;
            gone += usize::from(name.starts_with("glyd-code-"));
        }
    }
    let _ = std::fs::remove_dir(kept);
    let first = if gone > 0 { "Glyd Code is taken away" } else { "Glyd Code is not on this computer" };
    let home = PathBuf::from(crate::os::home());
    let of =
        |var: &str, or: &[&str]| std::env::var_os(var).filter(|v| !v.is_empty()).map_or_else(|| or.iter().fold(home.clone(), |p, x| p.join(x)), PathBuf::from);
    let theirs: Vec<String> = [of("XDG_CONFIG_HOME", &[".config"]), of("XDG_DATA_HOME", &[".local", "share"])]
        .iter()
        .map(|d| d.join("glyd").join("code"))
        .filter(|d| d.is_dir())
        .map(|d| crate::os::tilde(&d))
        .collect();
    Ok(if theirs.is_empty() { first.to_string() } else { format!("{first}. Your settings and conversations stay in {}", theirs.join(" and ")) })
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

/// Whether this agent takes the settings: it is asked for its models with them, in the folder it is to work in, and must list ours. A later version that reads
/// them no more, or a project that turns our provider off, would otherwise start on another model without a word.
fn takes_settings(agent: &Agent, folder: &Path, env: &[(&'static str, String)], name: &str) -> Result<(), Stop> {
    let mut c = agent.opened(folder, env.to_vec());
    c.args(["models", "--standalone"]);
    let said = said_by(c, Duration::from_secs(60))?.map(|(_, s)| s).unwrap_or_default();
    if said.lines().any(|l| l.trim() == format!("glyd/{name}")) {
        return Ok(());
    }
    let (what, version) = (agent.name(), &agent.version);
    Err(Stop::Why(format!(
        "{what} {version} does not list Glyd's model with the settings it was given, so it would work on another one. Either this folder's OpenCode settings turn \
         the provider \"glyd\" off, or this version reads its settings another way: `glyd connect opencode` prints them for a file of your own."
    )))
}

/// A look at the agent, on a thread of its own (`takes_settings`, which starts the whole agent once: some seconds).
type Look = std::thread::JoinHandle<Result<(), Stop>>;

thread_local! {
    /// The one that goes on beside the choice and the load of a model, which this thread does.
    static LOOK: std::cell::RefCell<Option<Look>> = const { std::cell::RefCell::new(None) };
}

fn look_ended(look: Look) -> Result<(), Stop> {
    look.join().unwrap_or_else(|_| Err(Stop::Why("the coding agent could not be looked at".into())))
}

/// That look is over, and the agent takes what it is given. Asked before a download begins, and before an agent works. Err: it does not, and why.
fn agent_looked_at() -> Result<(), Stop> {
    let Some(look) = LOOK.take() else { return Ok(()) };
    let _moving = Moving::start("looking at the coding agent's settings");
    look_ended(look)
}

/// Why the agent does not take it, where the look is over by now: asked while Glyd Code's screen is open already, which takes no question before it has Glyd's model.
fn look_has_failed() -> Option<Stop> {
    let over = LOOK.with_borrow(|l| l.as_ref().is_some_and(|l| l.is_finished()));
    look_ended(over.then(|| LOOK.take()).flatten()?).err()
}

// ---- signals and programs ----------------------------------------------------------------------------------------------------------------------------------

/// Why the command stops before OpenCode has run: words to say (exit code 1), a server that ended with its own (its exit code), a model that found no room in the
/// memory (the same), or Ctrl-C.
#[derive(Debug, PartialEq)]
enum Stop {
    Why(String),
    Code(String, i32),
    Room(String, i32),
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
    /// Both signals end the process again, as the system has it.
    pub fn let_go() {
        // SAFETY: 0 is the system's own way with a signal (SIG_DFL), on Unix and on Windows.
        unsafe {
            signal(2, 0);
            signal(15, 0);
        }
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
    thinks: Option<Thinks>,
    /// The bytes of memory its engine holds.
    held: u64,
    /// The saved settings that it runs without, each in a line with why (`service::LeftOut`).
    left_out: Vec<String>,
}

/// What `v` (`GET /v1/glyd/info`) says of the model's thinking. None: a server that says nothing of it (an older Glyd's), or a model with no template.
fn thinks_of(v: &Value) -> Option<Thinks> {
    let template = &v["chat_template"];
    let switch = template.get("enable_thinking")?.as_str();
    Some(match switch {
        _ if template["text"].as_str().is_some_and(|t| t.contains("reasoning_effort")) => Thinks::Effort { off: switch.is_some() },
        None => Thinks::Fixed,
        Some(_) => Thinks::Switch,
    })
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
        thinks: thinks_of(v),
        held: v["memory"]["engine_bytes"].as_u64().unwrap_or(0),
        left_out: Vec::new(),
    })
}

/// This account's servers are asked with its secret and its key.
#[derive(Clone)]
pub(crate) struct Asker {
    pub(crate) secret: String,
    pub(crate) key: Option<String>,
    /// The chat length that the instructions of this window's project need (`instructions::needs`). 0: the usual one.
    pub(crate) least: usize,
}

impl Asker {
    /// `GET path`, or `POST` with a body, to the server or the service on `port`, on the connection it proved the secret on. Err: why there is no answer, in words.
    pub(crate) fn ask(&self, role: Role, port: u16, path: &str, body: Option<&str>, most: Duration) -> Result<Value, String> {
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
pub(crate) const ANSWER: Duration = Duration::from_secs(10);

/// What answers on a port.
pub(crate) enum There {
    Ours,
    /// A server that says it is Glyd's and does not prove that it is this account's.
    Unproved,
}

/// The ports of `ports` where a `glyd serve` answers, each looked at on a thread of its own (a port where nothing listens takes two seconds to say so on Windows).
pub(crate) fn servers_at(secret: &str, ports: &[u16]) -> Vec<(u16, There)> {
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

/// The model that `glyd code` worked on last on this computer, as it was named then.
pub(crate) fn worked_on_last() -> Option<String> {
    Whose::Agent.last()
}

/// Whether `model`, as the person named it, is the one a server calls `name` and runs at `level`. A name with no level is the model at any.
pub(crate) fn same_model(model: &str, name: &str, level: Option<&str>) -> bool {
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

/// The model the service has for a request that names none: one that is loaded, or being loaded, else the config file's default. (`v`: its `/v1/models`.)
fn service_model(v: &Value) -> Option<String> {
    let list = v["data"].as_array()?;
    let with = |status: &str| list.iter().find(|m| m["status"] == status);
    let pick = with("loaded").or_else(|| with("loading")).or_else(|| list.iter().find(|m| m["default"] == true))?;
    pick["id"].as_str().map(str::to_string)
}

/// The model of the service on `port` (`whose`, in words) that OpenCode can work on: `model` where it is downloaded (the service downloads nothing), else the one it
/// has. It is loaded first, so that OpenCode does not open on a model that is still being read.
fn service_here(asker: &Asker, port: u16, whose: &str, model: Option<&Model>, note: &mut dyn FnMut(String)) -> Result<Option<Up>, Stop> {
    let list = asker.ask(Role::Service, port, "/v1/models", None, ANSWER)?;
    let name = match model {
        // (a service has its models by their names)
        Some(Model::At(_)) => return Ok(None),
        Some(Model::Name(m)) => {
            let manifest = crate::models::Manifest::load();
            let here = crate::others::with_them(crate::models::scan(&crate::hub::hub_cache(), &manifest));
            match service::spec_of(m, &manifest, &here) {
                Ok(spec) => listed_as(&spec, &manifest, &here).unwrap_or_else(|| m.to_string()),
                Err(_) => return Ok(None),
            }
        }
        None => match service_model(&list) {
            Some(n) => n,
            None => return Ok(None),
        },
    };
    let is = |m: &&Value| m["status"] == "loaded";
    let loaded: Vec<&str> = list["data"].as_array().into_iter().flatten().filter(is).filter_map(|m| m["id"].as_str()).collect();
    if !loaded.contains(&name.as_str()) {
        note(format!("loading {name} through {whose}"));
        if !loaded.is_empty() {
            note(format!("{} is loaded there: where the memory does not hold both, each is loaded again when it is asked for", loaded.join(", ")));
        }
    }
    loaded_by(asker, port, &name, &format!("{whose} takes them once it is started with GLYD_DEGRADE=yes")).map(Some)
}

/// `service_here` for the first of `services` (each a port and whose it is, in words) that has the model.
fn through(asker: &Asker, services: &[(u16, String)], model: Option<&Model>, note: &mut dyn FnMut(String)) -> Result<Option<Up>, Stop> {
    for (port, whose) in services {
        if let Some(up) = service_here(asker, *port, whose, model, note)? {
            return Ok(Some(up));
        }
    }
    Ok(None)
}

/// The models of this account in memory now, each with whose server it is: of the servers on `ports`, and of the services on `services`.
fn in_memory(asker: &Asker, ports: &[u16], services: &[(u16, String)]) -> Vec<(Role, Up)> {
    let ours = servers_at(&asker.secret, ports).into_iter().filter(|(_, there)| matches!(there, There::Ours));
    let mut all: Vec<(Role, Up)> = ours.filter_map(|(port, _)| Some((Role::Serve, asker.server(port).ok()?))).collect();
    for (port, _) in services {
        let list = asker.ask(Role::Service, *port, "/v1/models", None, ANSWER).unwrap_or(Value::Null);
        for name in list["data"].as_array().into_iter().flatten().filter(|m| m["status"] == "loaded").filter_map(|m| m["id"].as_str()) {
            let info = asker.ask(Role::Service, *port, &format!("/v1/glyd/info?model={}", in_a_query(name)), None, ANSWER);
            all.extend(info.ok().and_then(|v| up_of(*port, name, &v)).map(|up| (Role::Service, up)));
        }
    }
    all
}

/// Where a load found no room in the memory (`why`, and the exit code `code`) and other models of this account's hold some (`held`): the one that holds most, which is
/// worked on instead where the person `says` so (None: nobody is there to ask). Err: it is not, and what makes room.
fn instead(why: &str, code: i32, held: Vec<(Role, Up)>, says: Option<&mut Says>) -> Result<(Role, Up), Stop> {
    let stop = |w: String| Err(Stop::Room(w, code));
    let Some((role, up)) = held.into_iter().filter(|(_, u)| u.held > 0).max_by_key(|(_, u)| u.held) else { return stop(why.to_string()) };
    let (whose, end) = match role {
        Role::Serve => (format!("the glyd serve on port {}", up.port), "end that server".to_string()),
        Role::Service => (format!("the service on port {}", up.port), format!("glyd stop {} --port {}", up.name, up.port)),
    };
    let holds = format!("{} holds {} of memory, in {whose}", up.name, crate::ui::gb(up.held));
    match says {
        Some(says) if up.tools => match says(&format!("{why}\n{holds}. Work on {} instead? [Y/n] ", up.name))? {
            true => Ok((role, up)),
            false => stop(format!("no model was loaded. What makes room: {end}")),
        },
        None if up.tools => stop(format!("{why}\n{holds}: glyd code {} works on it. What makes room: {end}", up.name)),
        _ => stop(format!("{why}\n{holds}. What makes room: {end}")),
    }
}

/// A question to the person, and whether the answer is yes.
type Says<'a> = dyn FnMut(&str) -> Result<bool, Stop> + 'a;

/// The name the service lists the model `spec` under (its `/v1/models`): a request may name one in more than one way.
pub(crate) fn listed_as(spec: &service::Spec, manifest: &crate::models::Manifest, here: &[crate::models::Local]) -> Option<String> {
    here.iter().map(service::local_id).find(|id| service::spec_of(id, manifest, here).is_ok_and(|s| s.arg == spec.arg))
}

/// Why a model did not load, in the words of its own server, where `why` is a service's that has them from its log: that a program ended, with which status and on which port, says
/// nothing to the person who asked for a model. The log's place stands under them.
fn in_its_own_words(why: &str) -> String {
    let of = || {
        let (log, said) = why.split_once(" before it was ready; its log, ")?.1.split_once(":\n")?;
        let own: Vec<&str> = said.lines().skip_while(|l| !l.starts_with("glyd: ")).collect();
        (!own.is_empty()).then(|| format!("{}\n  Its log: {log}", own.join("\n").trim_start_matches("glyd: ")))
    };
    of().unwrap_or_else(|| why.to_string())
}

/// The model `name` loaded by the service on `port`, and what it says of itself then. `way`: how it is given a yes to the steps of a load (`the_way`).
fn loaded_by(asker: &Asker, port: u16, name: &str, way: &str) -> Result<Up, Stop> {
    let moving = Moving::start_of(&format!("reading {name} into memory"), Some(load_there(asker, port, name)));
    let up = quietly_loaded(asker, port, name).map_err(|e| match e {
        Stop::Room(why, code) => Stop::Room(format!("{why}{}", the_way(&why, way)), code),
        e => e,
    });
    drop(moving);
    up
}

/// How far the service on `port` is with the load of `name`, asked beside the wait for it, for as long as the line of that wait stands.
fn load_there(asker: &Asker, port: u16, name: &str) -> crate::ui::SoFar {
    let is = std::sync::Arc::new(std::sync::Mutex::new(None));
    let (here, asker, name) = (std::sync::Arc::downgrade(&is), asker.clone(), name.to_string());
    std::thread::spawn(move || {
        while let Some(is) = here.upgrade() {
            let list = asker.ask(Role::Service, port, "/v1/models", None, ANSWER).unwrap_or(Value::Null);
            let load = list["data"].as_array().into_iter().flatten().find(|m| m["id"] == name.as_str()).map(|m| &m["load"]);
            *is.lock().unwrap_or_else(|e| e.into_inner()) = load.and_then(|l| Some((l["bytes"].as_u64()?, l["of"].as_u64()?)));
            drop(is);
            std::thread::sleep(Duration::from_millis(500));
        }
    });
    Box::new(move || *is.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `loaded_by` with nothing written on the terminal: a screen may be open there.
fn quietly_loaded(asker: &Asker, port: u16, name: &str) -> Result<Up, Stop> {
    let (a, body) = (asker.clone(), json!({"model": name, "window": true, "at_least": asker.least}).to_string());
    let got = unless_stopped(move || a.ask(Role::Service, port, "/v1/glyd/load", Some(&body), LOAD))?;
    let answer = got.map_err(|why| {
        let said = in_its_own_words(&why);
        if service::for_memory(&why) {
            Stop::Room(said, 1)
        } else {
            Stop::Why(said)
        }
    })?;
    let left_out = answer["left_out"].as_array().into_iter().flatten().filter_map(|l| Some(l.as_str()?.to_string())).collect();
    let info = asker.ask(Role::Service, port, &format!("/v1/glyd/info?model={}", in_a_query(name)), None, ANSWER)?;
    match up_of(port, name, &info) {
        Some(up) if up.tools => Ok(Up { left_out, ..up }),
        Some(up) => Err(Stop::Why(no_tools(&up.name))),
        None => Err(Stop::Why(format!("the background service on port {port} does not say {name}'s context window"))),
    }
}

/// The longest the service is waited for while it loads a model (its own bound for one).
const LOAD: Duration = Duration::from_secs(1800);

/// `s` as a value in an address's query.
pub(crate) fn in_a_query(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

// ---- a server of its own -----------------------------------------------------------------------------------------------------------------------------------

/// `glyd serve` or `glyd service` as a child of this process: the model's server where none runs here. It is in a process group of its own, so that a Ctrl-C at the terminal does
/// not reach it; its output is a file; and its standard input is a pipe this process holds and never writes to, which closes when this process ends in any way.
struct Own {
    child: Child,
    port: u16,
    log: PathBuf,
    /// A service that other windows of `glyd code` may have joined since (`Windows`), and how it is asked.
    shared: Option<Asker>,
}

/// The new file `at` for what a server says, this account's alone. Each line goes to its end, wherever another writer is: this process writes there too while an agent has the
/// terminal (`os::Aside`).
fn new_log(at: &Path) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.append(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(at)
}

impl Own {
    /// `c` (a `glyd serve`, or a `glyd service`: `role`) started with its output in the new file `log`, and waited for until it serves on a port and has proved
    /// `secret` there. What it prints meanwhile (the plan, a download's progress) goes to `show`, line by line.
    fn start(mut c: Command, role: Role, log: PathBuf, secret: &str, show: &mut dyn FnMut(&str)) -> Result<Own, Stop> {
        let said = |e: std::io::Error| Stop::Why(format!("{}: {e}", log.display()));
        let out = new_log(&log).map_err(said)?;
        c.env(LIFELINE, "1").stdin(Stdio::piped()).stdout(out.try_clone().map_err(said)?).stderr(out);
        apart(&mut c);
        // (a service may outlive this window, for the others that joined it: on Windows it has no part in this one's console, whose closing ends all that is on it;
        // CREATE_NEW_PROCESS_GROUP and CREATE_NO_WINDOW)
        #[cfg(windows)]
        if matches!(role, Role::Service) {
            std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0200);
        }
        let child = c.spawn().map_err(|e| Stop::Why(format!("the model's server did not start: {e}")))?;
        let mut own = Own { child, port: 0, log, shared: None };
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
                let why = format!("the model did not load; its server's log: {}", crate::os::tilde(&own.log));
                let last = text.lines().rev().filter(|l| !l.trim().is_empty()).take(3).any(service::for_memory);
                return Err(if last { Stop::Room(why, code_of(status)) } else { Stop::Code(why, code_of(status)) });
            }
            let port = if matches!(role, Role::Service) { listens_on(&text[..whole]) } else { service::served_port(&text[..whole]) };
            if let Some(port) = port {
                match service::proved_conn(("127.0.0.1", port), secret, role) {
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

    /// Whether other windows hold it open now that this one has let go of it.
    fn others_hold_it(&self) -> bool {
        let said = self.shared.as_ref().and_then(|a| a.ask(Role::Service, self.port, service::WINDOW, None, Duration::from_secs(2)).ok());
        said.is_some_and(|v| v["starter"] == false && v["joined"].as_u64() > Some(0))
    }
}

impl Drop for Own {
    /// Its standard input is closed, on which it ends (`end_with_starter`); one that has not after ten seconds is ended. A service that other windows have
    /// joined runs on for them, and ends with the last.
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let until = Instant::now() + Duration::from_secs(10);
        while self.alive() && Instant::now() < until {
            if self.others_hold_it() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The port in the line a `glyd service` says it listens with.
fn listens_on(log: &str) -> Option<u16> {
    let rest = log.lines().find_map(|l| l.split_once("glyd service: listening on http://127.0.0.1:").map(|(_, r)| r))?;
    rest.chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok().filter(|p| *p != 0)
}

/// Whether this process was started by one that holds its standard input (`LIFELINE`), asked once: the word is for this process alone, not for a program it
/// starts.
pub(crate) fn has_starter() -> bool {
    let has = std::env::var(LIFELINE).is_ok_and(|v| v == "1");
    if has {
        std::env::remove_var(LIFELINE);
    }
    has
}

/// `then`, when this process's standard input ends: the one that started it is gone, killed or not.
pub(crate) fn when_starter_ends(then: impl FnOnce() + Send + 'static) {
    std::thread::spawn(move || {
        let mut b = [0u8; 64];
        loop {
            match std::io::stdin().read(&mut b) {
                Ok(0) => break,
                Err(e) if e.kind() != std::io::ErrorKind::Interrupted => break,
                _ => {}
            }
        }
        then();
    });
}

/// The windows of `glyd code` that a service it started has: the one that started it, which holds its standard input, and those that joined it, each by a
/// connection it keeps open (`service::held_for_a_window`). The service ends with the last of them, in whatever way each ends.
pub(crate) struct Windows {
    /// Whether the starter is there, and how many joined.
    open: std::sync::Mutex<(bool, usize)>,
    ends: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Windows {
    pub(crate) fn new(ends: std::sync::Arc<std::sync::atomic::AtomicBool>) -> std::sync::Arc<Windows> {
        std::sync::Arc::new(Windows { open: std::sync::Mutex::new((true, 0)), ends })
    }

    fn change<T>(&self, f: impl FnOnce(&mut (bool, usize)) -> T) -> T {
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        let out = f(&mut open);
        if *open == (false, 0) {
            self.ends.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        out
    }

    /// One more; false where the last has gone, and the service is ending.
    pub(crate) fn joined(&self) -> bool {
        self.change(|o| {
            let runs = *o != (false, 0);
            o.1 += usize::from(runs);
            runs
        })
    }

    pub(crate) fn left(&self) {
        self.change(|o| o.1 = o.1.saturating_sub(1));
    }

    pub(crate) fn starter_left(&self) {
        self.change(|o| o.0 = false);
    }

    pub(crate) fn json(&self) -> Value {
        self.change(|o| json!({"starter": o.0, "joined": o.1}))
    }

    /// The windows besides one.
    pub(crate) fn others(&self) -> usize {
        self.change(|o| (usize::from(o.0) + o.1).saturating_sub(1))
    }
}

/// Where the port of the service that the windows of this account share is kept. (It is believed of no program that does not prove the account's secret there.)
fn shared_in() -> PathBuf {
    service::state_dir().join("code.port")
}

/// The service that another window of `glyd code` started, held open by this one from here on, with its port. None: there is none, or it is ending.
fn joined(asker: &Asker) -> Option<(std::net::TcpStream, u16)> {
    let port = std::fs::read_to_string(shared_in()).ok()?.trim().parse().ok()?;
    service::held_for_a_window(port, &asker.secret, asker.key.as_deref()).ok().map(|held| (held, port))
}

/// In a `glyd serve` that `glyd code` started, or its service: the process ends when its starter does.
pub fn end_with_starter() {
    if has_starter() {
        when_starter_ends(|| {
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
fn serve_words(model: &str, context: Option<usize>, users: &str) -> Vec<String> {
    let mut w: Vec<String> = ["serve", model, "--host", "127.0.0.1", "--port", "0", "--users", users].map(String::from).to_vec();
    w.extend(["--drain-delay", "0", "--drain-timeout", "1"].map(String::from));
    w.extend(["--uds=", "--tls-cert=", "--tls-key=", "--tls-client-ca=", "--tls-client-auth="].map(String::from));
    if let Some(n) = context {
        w.extend(["--context".to_string(), n.to_string()]);
    }
    w
}

/// The requests that a model of `glyd code` answers at once, where the person has not said how many.
pub(crate) const USERS: &str = "2";
/// The users of a server that answers one request at a time (`Start::alone`).
const ALONE: &str = "1";

/// The person's own word on the steps that a model takes to load (`GLYD_DEGRADE`), where they have set one.
fn own_word() -> Option<String> {
    std::env::var("GLYD_DEGRADE").ok().filter(|v| !v.trim().is_empty())
}

/// What the servers of this command are told of those steps, where the person's own `word` says nothing: to take what was said on the screen (`says_where`), as the
/// plan is when the model loads (`cli::Degrade::Experts`). A `no` of theirs stays one, and so does a `yes`.
fn told(start: Start, word: Option<&str>) -> Option<&'static str> {
    (start.experts.is_some() && word.is_none()).then_some(crate::cli::EXPERTS)
}

/// Whether the step `step` of the plan `v` (`glyd fit`) is taken with no question asked (`plan::taken_for_an_agent`): then it is said instead (`says_where`).
fn takes(v: &Value, step: &Value) -> bool {
    takes_by(own_word().as_deref(), v, step)
}

/// Whether the step `step` of the plan `v` is taken with no question by a service, `agent`: the one that `glyd code` starts.
pub(crate) fn takes_step(agent: bool, v: &Value, step: &Value) -> bool {
    if agent {
        return takes(v, step);
    }
    step["confirm"] != true || crate::cli::degrade_decision(false, own_word().as_deref(), false) == crate::cli::Degrade::Take
}

/// `takes`, where the person's own word is `word`: with a `no` of theirs none that is asked about is.
fn takes_by(word: Option<&str>, v: &Value, step: &Value) -> bool {
    let asked = step["confirm"] == true;
    let theirs = crate::cli::degrade_decision(false, word.or(Some(crate::cli::EXPERTS)), false);
    let kind = step["kind"].as_str().unwrap_or_default();
    (!asked || theirs != crate::cli::Degrade::Refuse)
        && crate::plan::taken_for_an_agent(kind, asked, step["cost_percent"].is_number(), v["tokens_per_second"].as_f64())
}

/// The line after a load that failed with the words `said`: `way`, where it was refused for want of a yes to its steps. Nothing after any other.
fn the_way(said: &str, way: &str) -> String {
    match said.contains(crate::cli::NEED_YOUR_WORD) {
        true => format!("\n{way}"),
        false => String::new(),
    }
}

/// The way to take the steps of the model `name` that were refused (`the_way`), in a server that this command starts.
fn by_a_yes(name: &str) -> String {
    match cfg!(windows) {
        true => format!("glyd code {name} takes them with GLYD_DEGRADE set to yes"),
        false => format!("GLYD_DEGRADE=yes glyd code {name} takes them"),
    }
}

/// What a model's server is started with where the person has set none of it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Start {
    /// The context. None: the server's own plan.
    context: Option<usize>,
    /// The speed planned for a model with part of its experts in the computer's memory, where `glyd serve` waits for a yes to that (`told`).
    experts: Option<f64>,
    /// Whether the plan says that this computer is slow with it (a Mac's).
    slow: bool,
    /// Whether it answers one request at a time, where the memory for two at once leaves too short a context (`given_here`).
    alone: bool,
}

impl Start {
    /// What the plan `v` needs, with `context`.
    fn of(context: Option<usize>, v: &Value) -> Start {
        let steps = || v["degrade"]["steps"].as_array().into_iter().flatten();
        let asked = steps().any(|s| s["confirm"] == true) && steps().all(|s| takes(v, s));
        Start { context, experts: v["tokens_per_second"].as_f64().filter(|_| asked), slow: v["placement"]["slow"] == true, alone: false }
    }
}

/// The line that says where `model` runs, in place of the question.
fn says_where(model: &str, pace: f64) -> String {
    format!("{model} runs on the graphics card with part of its experts in the computer's memory: about {pace:.0} tokens a second planned")
}

/// The contexts that an agent's model is tried with, the longest first: `CONTEXTS`, and before them what the instructions of a project need (`least`; 0: no more than those).
fn contexts(least: usize) -> Vec<usize> {
    (least > CONTEXTS[0]).then_some(least).into_iter().chain(CONTEXTS).collect()
}

/// The context the model's server is started with: the longest of `contexts` that costs nothing else, by the plans `glyd fit` makes (`plan(None)`: with no context
/// named). A plan that takes a lower level, or keeps layers in the computer's memory, where the shorter one did not, is not taken.
fn given_by(contexts: &[usize], plan: &mut dyn FnMut(Option<usize>) -> Result<Option<Value>, Stop>) -> Result<Start, Stop> {
    // (a plan in the computer's memory, a Mac's GPU's or the processor's, has no steps: its level, and its context)
    let costs = |v: &Value| -> Option<(String, Vec<String>)> {
        let d = &v["degrade"];
        if in_host(v) {
            return Some((v["level"].as_str()?.to_string(), Vec::new()));
        }
        let steps = d["steps"].as_array()?;
        let kinds = steps.iter().filter_map(|s| s["kind"].as_str()).filter(|k| *k != "shorter_context").map(str::to_string).collect();
        (d["loads"] == true && steps.iter().all(|s| takes(v, s))).then(|| Some((d["level"].as_str()?.to_string(), kinds)))?
    };
    let Some(short) = plan(None)? else { return Ok(Start::default()) };
    let Some((first, least)) = costs(&short).zip(planned_context(&short)) else { return Ok(Start::default()) };
    for n in contexts.iter().copied().filter(|n| *n > least) {
        let Some(v) = plan(Some(n))? else { continue };
        let context = planned_context(&v).unwrap_or(0);
        // (in the computer's memory a lower level is taken for the least that an agent works with: with less it cannot begin)
        let lower = in_host(&v) && n == TIGHT && context >= TIGHT;
        if context > least && (lower || costs(&v).as_ref() == Some(&first)) {
            return Ok(Start::of(Some(context), &v));
        }
    }
    Ok(Start::of(None, &short))
}

/// Whether `v`, what `glyd fit` says, is of a model in the computer's own memory (a Mac's GPU, or the processor): such a plan has no steps.
fn in_host(v: &Value) -> bool {
    v["degrade"].is_null()
}

/// The context of what `glyd fit` says. None: nothing loads.
fn planned_context(v: &Value) -> Option<usize> {
    let of = if in_host(v) { v } else { &v["degrade"] };
    of["context"].as_u64().map(|c| c as usize)
}

/// `given_by`, and in the computer's own memory a server that answers one request at a time where the memory for two at once does not leave the context that an
/// agent needs (`plan(N, true)`: for one).
fn given_here(contexts: &[usize], plan: &mut dyn FnMut(Option<usize>, bool) -> Result<Option<Value>, Stop>) -> Result<Start, Stop> {
    let mut short = None;
    let two = given_by(contexts, &mut |n| {
        let v = plan(n, false)?;
        if n.is_none() {
            short = v.clone();
        }
        Ok(v)
    })?;
    let Some(short) = short.filter(in_host) else { return Ok(two) };
    let has = planned_context(&short);
    if two.context.or(has).is_some_and(|n| n >= TIGHT) {
        return Ok(two);
    }
    let mut least = None;
    let one = given_by(contexts, &mut |n| {
        let v = plan(n, true)?;
        if n.is_none() {
            least = v.as_ref().and_then(planned_context);
        }
        Ok(v)
    })?;
    let better = one.context.or(least) > two.context.or(has);
    Ok(if better { Start { alone: true, ..one } } else { two })
}

/// What a plan asks of the network.
#[derive(Clone, Copy)]
enum Asks {
    /// Of a model that is here.
    Nothing,
    /// At a look at what runs here, before a model is chosen (src/hub/look.rs).
    OnceADay,
    Now,
}

/// What `glyd fit` says, as JSON, of a model with the flags of `spec`; `asks`: what is asked of the network for it; `room`: as `plan_for`'s.
fn fit_says(spec: &service::Spec, asks: Asks, room: Option<u64>) -> Result<Option<Value>, Stop> {
    let mut c = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    c.args(service::Processes::fit_words(spec)).env("GLYD_NO_PROBE", "1").env("GLYD_SERVICE", "0");
    c.envs(room.map(|r| (service::PLAN_ROOM, r.to_string())));
    match asks {
        Asks::Nothing => drop(c.env("HF_HUB_OFFLINE", "1")),
        Asks::OnceADay => drop(c.env(crate::hub::look::LOOKS, "1")),
        Asks::Now => {}
    }
    let said = said_by(c, Duration::from_secs(300))?.map(|(_, s)| s).unwrap_or_default();
    Ok(said.lines().rev().find(|l| l.trim_start().starts_with('{')).and_then(|l| serde_json::from_str(l).ok()))
}

/// The plan of `model` as it would be loaded for what is wanted, with `context` tokens and `room` bytes of the graphics card's memory (None: what is free).
fn plan_for(w: &Wanted, model: &str, context: Option<usize>, here: bool, room: Option<u64>) -> Result<Option<Value>, Stop> {
    let mut flags = vec![("users".to_string(), Some(w.whose.users().to_string()))];
    flags.extend(context.map(|n| ("context".to_string(), Some(n.to_string()))));
    flags.extend(w.flags.iter().filter(|(k, _)| !["users", "context", "ctx"].contains(&k.as_str())).cloned());
    fit_says(
        &service::Spec { arg: model.to_string(), own: service::Own { flags, ..Default::default() }, ..Default::default() },
        if here { Asks::Nothing } else { Asks::OnceADay },
        room,
    )
}

/// `glyd serve` of `model` as this command starts it: `word` is the person's own of `GLYD_DEGRADE`.
fn to_serve(exe: &Path, model: &str, start: Start, word: Option<&str>, log: &Path) -> Command {
    let mut c = Command::new(exe);
    c.args(serve_words(model, start.context, if start.alone { ALONE } else { USERS }))
        .env("GLYD_SERVICE", "0")
        .env("GLYD_WORKER_LOG", log)
        .env(service::BY_SETTINGS, "1");
    c.envs(told(start, word).map(|v| ("GLYD_DEGRADE", v)));
    c
}

/// The server started for `model`, and what it says of itself.
fn own_server(model: &Model, given: Option<usize>, asker: &Asker, note: &mut dyn FnMut(String)) -> Result<(Own, Up), Stop> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut model = model.word();
    let mut start = Start { context: given, ..Start::default() };
    let serve = |m: &str| Args::from(serve_words(m, given, USERS));
    // (a variant made with `glyd create` has settings of its own, which `glyd serve` reads by its name)
    if crate::variant::serve_args(&serve(&model), &crate::variant::dir(), &crate::models::Manifest::load()).is_none() {
        // (a name with no size is the size this computer takes, read once for the plans and the server)
        let mut named = serve(&model);
        crate::models::resolve_args(&mut named)?;
        model = named.pos[1].clone();
        let env = |k: &str| std::env::var(k).ok();
        let file = crate::config::File::load(&Args::from(["serve".to_string()]), &env)?;
        let set = crate::config::resolve_with(&serve(&model), file, &env, &crate::config::ident)?;
        let named = set.args.flag("context").is_some();
        note(if named { "planning how the model runs here" } else { "planning the context an agent needs" }.into());
        let mut plan = |n: Option<usize>, alone: bool| {
            let mut flags = set.args.flags.clone();
            if alone {
                flags.retain(|(f, _)| f != "users");
                flags.push(("users".to_string(), Some(ALONE.to_string())));
            }
            flags.extend(n.map(|n| ("context".to_string(), Some(n.to_string()))));
            fit_says(&service::Spec { arg: model.clone(), own: service::Own { flags, ..Default::default() }, ..Default::default() }, Asks::Now, None)
        };
        let moving = Moving::start("looking at what this computer has");
        start = if named { plan(None, false)?.map_or(start, |v| Start::of(given, &v)) } else { given_here(&contexts(asker.least), &mut plan)? };
        drop(moving);
        if let Some(pace) = start.experts {
            note(says_where(&model, pace));
        }
        if start.slow {
            note(crate::plan::slow_words(&model));
        }
    }
    let log = log_for(&model)?;
    let c = to_serve(&exe, &model, start, own_word().as_deref(), &log);
    let at = log.clone();
    let moving = Moving::start_of(&format!("reading {model} into memory"), Some(Box::new(move || crate::load_watch::of_the_server(&at))));
    let own = Own::start(c, Role::Serve, log.clone(), &asker.secret, &mut |l| moving.above(|| eprintln!("{l}")));
    drop(moving);
    crate::load_watch::is_over(&log);
    let own = own.map_err(|stop| match stop {
        Stop::Room(why, code) => Stop::Room(why + &the_way(&std::fs::read_to_string(&log).unwrap_or_default(), &by_a_yes(&model)), code),
        stop => stop,
    })?;
    let up = asker.server(own.port)?;
    if !up.tools {
        return Err(Stop::Why(no_tools(&up.name)));
    }
    Ok((own, up))
}

/// The words after `glyd` for a service of this command's own. (How long a model stays and how many requests it answers at once are the person's to set: what holds
/// where they set nothing is `service::Models::for_an_agent`'s and `ForAgent::with`'s.)
fn service_words(context: Option<usize>) -> Vec<String> {
    let mut w: Vec<String> = ["service", "--host", "127.0.0.1", "--port", "0"].map(String::from).to_vec();
    w.extend(["--drain-delay", "0", "--drain-timeout", "1"].map(String::from));
    w.extend(["--tls-cert=", "--tls-key=", "--tls-client-ca=", "--tls-client-auth="].map(String::from));
    if let Some(n) = context {
        w.extend(["--context".to_string(), n.to_string()]);
    }
    w
}

/// Why this process, where it runs in a shell of the agent's, does not change Glyd's settings: they are the person's. None: it is in no such shell.
pub(crate) fn not_for_the_agent() -> Option<String> {
    agents_shell(std::env::var_os(WAY_KEY))
}

/// `not_for_the_agent`, where `key` is what the environment has for the key of a way.
pub(crate) fn agents_shell(key: Option<std::ffi::OsString>) -> Option<String> {
    key.filter(|k| !k.is_empty())
        .map(|_| "this is a shell of Glyd Code's agent, and Glyd's settings are the person's to change: in Glyd Code under /settings, Glyd, or in a terminal of their own".into())
}

/// How the models of `glyd code`'s own service are started, and those that an agent works on in the background service: as every service starts them (`Processes`), each with the
/// context an agent is given where nothing else names one (`given_by`).
pub(crate) struct ForAgent {
    inner: service::Processes,
    /// What each model was given at its first plan, by its key and what was set for it: what it is started with then and again.
    chosen: std::sync::Mutex<std::collections::HashMap<Chosen, Start>>,
    /// The chat length that the instructions of the projects of its windows need (`instructions`): the longest of them. 0: the usual one.
    least: std::sync::atomic::AtomicUsize,
}

/// A model by its key and all that is set for it.
type Chosen = (String, Vec<(String, Option<String>)>);

impl ForAgent {
    pub(crate) fn new(stop: Duration) -> ForAgent {
        ForAgent { inner: service::Processes { stop, held: true, degrade: None }, chosen: Default::default(), least: Default::default() }
    }

    /// What `spec` is started with, planned for `room` bytes of the GPU (none: what is free), and what the plan of it takes. A context that `spec` names is kept.
    fn planned(&self, spec: &service::Spec, room: Option<u64>) -> (Start, Option<service::Need>) {
        let mut said = std::collections::HashMap::new();
        let contexts = contexts(service::Launcher::least(self));
        let mut plan = |n: Option<usize>, alone: bool| {
            let spec = self.with(spec, Start { context: n, alone, ..Start::default() });
            let line = service::Processes::run_fit(&spec, room).and_then(|s| s.lines().rev().find(|l| l.trim_start().starts_with('{')).map(str::to_string));
            let v = line.as_deref().and_then(|l| serde_json::from_str(l).ok());
            said.insert(n, line);
            Ok(v)
        };
        let given = match service::context_of(spec) {
            None => given_here(&contexts, &mut plan),
            Some(n) => plan(None, false).map(|v| v.map_or(Start::default(), |v| Start::of(Some(n), &v))),
        };
        let mut given = given.unwrap_or_default();
        // (how many at once is what the person said, where they did)
        given.alone &= !users_named(spec);
        // (a longer context than was asked for may have been taken: the plan of the one that gave it)
        let need = |n: &Option<usize>| service::need_of_fit(said.get(n)?.as_deref()?);
        let took = contexts.into_iter().map(Some).find(|n| given.context.is_some() && need(n).map(|x| x.context) == given.context).unwrap_or(None);
        (given, need(&took))
    }

    /// `spec` with what it is started with.
    fn with(&self, spec: &service::Spec, given: Start) -> service::Spec {
        let mut spec = given.context.map_or_else(|| spec.clone(), |n| service::with_context(spec, n));
        if !users_named(&spec) {
            spec.own.flags.push(("users".to_string(), Some(if given.alone { ALONE } else { USERS }.to_string())));
        }
        spec
    }

    /// What starts it: `word` is the person's own of `GLYD_DEGRADE`, which the service has from the `glyd code` that started it.
    fn by(&self, given: Start, word: Option<&str>) -> service::Processes {
        service::Processes { degrade: told(given, word), ..self.inner }
    }

    fn chosen(&self) -> std::sync::MutexGuard<'_, std::collections::HashMap<Chosen, Start>> {
        self.chosen.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Whether the person has said how many requests `spec`'s model answers at once.
fn users_named(spec: &service::Spec) -> bool {
    spec.own.flags.iter().any(|(f, _)| f == "users")
}

/// How a line of a service's log begins that its starter shows (`shown_of`).
const SHOWN: &str = "glyd code: ";

/// The lines of a service's log that are for the person.
fn shown_of(log: &str) -> Vec<String> {
    log.lines().filter_map(|l| l.strip_prefix(SHOWN)).map(str::to_string).collect()
}

/// A model's server that was started without one saved setting.
struct Without {
    inner: Box<dyn service::Handle>,
    left: service::LeftOut,
}

impl service::Handle for Without {
    fn port(&self) -> u16 {
        self.inner.port()
    }

    fn alive(&mut self) -> bool {
        self.inner.alive()
    }

    fn stop(&mut self) {
        self.inner.stop()
    }

    fn left_out(&self) -> Vec<service::LeftOut> {
        std::iter::once(self.left.clone()).chain(self.inner.left_out()).collect()
    }
}

impl service::Launcher for ForAgent {
    fn plan(&self, spec: &service::Spec, room: u64) -> Option<service::Need> {
        let (given, need) = self.planned(spec, Some(room));
        if need.is_some() {
            self.chosen().insert((spec.arg.clone(), spec.own.flags.clone()), given);
        }
        need
    }

    fn start(&self, spec: &service::Spec) -> Result<Box<dyn service::Handle>, String> {
        let known = self.chosen().get(&(spec.arg.clone(), spec.own.flags.clone())).copied();
        let given = known.unwrap_or_else(|| self.planned(spec, None).0);
        if let Some(pace) = given.experts {
            eprintln!("{SHOWN}{}", says_where(&spec.arg, pace));
        }
        // (a saved setting that its server refuses does not keep a person from their work: it is left out, and they are told. There is an end to it: each time there is one less)
        let why = match self.by(given, own_word().as_deref()).start(&self.with(spec, given)) {
            Ok(h) => return Ok(h),
            Err(why) => why,
        };
        let Some(saved) = service::refused_by(&why, &spec.own).cloned() else { return Err(why) };
        let left = service::LeftOut { why: in_its_own_words(&why), saved };
        eprintln!("glyd service: {}: {}", spec.arg, left.words());
        let mut less = spec.clone();
        less.own.flags.retain(|(f, _)| *f != left.saved.flag);
        Ok(Box::new(Without { inner: self.start(&less)?, left }))
    }

    fn says(&self, spec: &service::Spec, room: Option<u64>) -> Option<Value> {
        let given = self.planned(spec, room).0;
        service::Processes::run_fit(&self.with(spec, given), room).as_deref().and_then(service::said_plan)
    }

    fn needs(&self, tokens: usize) {
        if self.least.fetch_max(tokens, std::sync::atomic::Ordering::SeqCst) < tokens {
            self.chosen().clear();
        }
    }

    fn least(&self) -> usize {
        self.least.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn files(&self, spec: &service::Spec) -> Vec<(PathBuf, u64)> {
        self.inner.files(spec)
    }

    fn seen(&self, port: u16) -> Option<service::Seen> {
        self.inner.seen(port)
    }
}

/// A new file for a server's words in the log folder.
fn log_for(model: &str) -> Result<PathBuf, String> {
    let dir = service::log_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let plain: String = model.chars().map(|c| if c.is_ascii_alphanumeric() || "-._".contains(c) { c } else { '-' }).collect();
    let short: String = plain.chars().rev().take(80).collect::<Vec<_>>().into_iter().rev().collect();
    Ok(dir.join(format!("code-{}-{}-{}.log", short.trim_matches('-'), service::now_secs(), std::process::id())))
}

/// The name a service has for `model`, where the Hub's cache `cache` has all of it, or another program keeps it here.
fn listed_in(cache: &Path, model: &str, manifest: &crate::models::Manifest) -> Option<String> {
    let here = crate::others::with_them(crate::models::scan(cache, manifest));
    service::spec_of(model, manifest, &here).ok().map(|s| listed_as(&s, manifest, &here).unwrap_or_else(|| model.to_string()))
}

/// The person's settings for `model` (of the file, and the variables) that a plan of it takes; with an empty name those for every model.
fn settings_of(model: &str) -> Result<Vec<(String, Option<String>)>, Stop> {
    let env = |k: &str| std::env::var(k).ok();
    let words = Args::from(["serve", model].iter().filter(|w| !w.is_empty()).map(|w| w.to_string()).collect::<Vec<_>>());
    let file = crate::config::File::load(&Args::from(["serve".to_string()]), &env)?;
    Ok(crate::config::resolve_with(&words, file, &env, &crate::config::ident)?.args.flags)
}

/// Before `model` is downloaded: that it loads on this computer in some way, by the plan `glyd fit` makes of the files' heads. Err: it does not, and what helps, in the plan's words.
/// Where nothing can be said of it (the Hub does not answer, a family that is not known) the download says why.
fn loads_here(model: &str) -> Result<(), Stop> {
    let mut flags = settings_of(model)?;
    if !flags.iter().any(|(f, _)| f == "users") {
        // (the least that it is started with: `given_here`)
        flags.push(("users".to_string(), Some(ALONE.to_string())));
    }
    let spec = service::Spec { arg: model.to_string(), own: service::Own { flags, ..Default::default() }, ..Default::default() };
    let moving = Moving::start(&format!("looking whether {model} runs on this computer"));
    let says = fit_says(&spec, Asks::Now, None)?;
    if !says.as_ref().is_some_and(loads_nowhere) {
        return Ok(());
    }
    let mut c = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    c.args(service::Processes::fit_words(&spec).into_iter().filter(|w| w != "--json")).envs([
        ("GLYD_NO_PROBE", "1"),
        ("GLYD_SERVICE", "0"),
        (service::BY_SETTINGS, "1"),
    ]);
    let out = c.stdin(Stdio::null()).stdout(Stdio::null()).output().map_err(|e| e.to_string())?;
    drop(moving);
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    let own: Vec<&str> = said.lines().skip_while(|l| !l.starts_with("glyd: ") || !l.contains("fit")).collect();
    let why = match own.is_empty() {
        true => format!("{model} does not fit this computer (glyd fit {model} says what it needs)"),
        false => own.join("\n").trim_start_matches("glyd: ").to_string(),
    };
    Err(Stop::Room(format!("{why}\n  Nothing was downloaded."), 1))
}

/// Whether `glyd fit` says that nothing of the model loads here, at no level and with no context.
fn loads_nowhere(v: &Value) -> bool {
    v["degrade"]["loads"] == false || v.get("plan").is_some_and(Value::is_null)
}

/// The name a service has for the model that the person names `model`, which is downloaded first where it is not here. None: a service does not take it by its name
/// (a variant made with `glyd create`).
fn fetched(model: &str) -> Result<Option<String>, Stop> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let manifest = crate::models::Manifest::load();
    if crate::variant::load_in(&crate::variant::dir(), model, &manifest).is_some() {
        return Ok(None);
    }
    // (a name with no size is the size this computer takes)
    let mut named = Args::from(vec!["serve".to_string(), model.to_string()]);
    crate::models::resolve_args(&mut named)?;
    let model = named.pos[1].clone();
    let listed = || listed_in(&crate::hub::hub_cache(), &model, &manifest);
    // (a part of it, which a download that was stopped left, is not it: `glyd pull` goes on from there. And one under no revision's name is there and does not load: that one is
    // opened as it is where `glyd pull` cannot help)
    let here = listed();
    let unnamed = crate::hub::unnamed(&crate::hub::hub_cache(), crate::levels::split_tag(&model).0);
    if here.is_some() && !unnamed {
        return Ok(here);
    }
    if here.is_none() {
        loads_here(&model)?;
    }
    agent_looked_at()?;
    let got = Command::new(&exe).args(["pull", &model]).stdout(std::io::stderr()).status().map_err(|e| e.to_string())?;
    if sig::asked() {
        return Err(Stop::CtrlC);
    }
    if !got.success() && here.is_none() {
        return Err(Stop::Code(format!("{model} was not downloaded"), code_of(got)));
    }
    Ok(listed().or(here))
}

/// The service started for Glyd Code with `model` loaded, downloaded first where it is not here, and what it says of itself. None: a model that a service does
/// not take by its name (a folder, a file, a variant), which gets a server of its own.
fn own_service(model: &Model, context: Option<usize>, asker: &Asker, note: &mut dyn FnMut(String)) -> Result<Option<(Own, Up)>, Stop> {
    let Model::Name(model) = model else { return Ok(None) };
    let Some(name) = fetched(model)? else { return Ok(None) };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let log = log_for(&name)?;
    let mut c = Command::new(&exe);
    c.args(service_words(context)).env("GLYD_SERVICE", "0");
    let mut own = Own::start(c, Role::Service, log, &asker.secret, &mut |_| {})?;
    // (for the windows opened after this one; with a context of this one's own it is this one's alone)
    if context.is_none() {
        own.shared = Some(asker.clone());
        let _ = std::fs::write(shared_in(), own.port.to_string());
    }
    note(format!("loading {name}"));
    let up = loaded_by(asker, own.port, &name, &by_a_yes(&name))?;
    shown_of(&std::fs::read_to_string(&own.log).unwrap_or_default()).into_iter().for_each(&mut *note);
    Ok(Some((own, up)))
}

/// That a background service of the version `has` is this Glyd's too: another one may not know what a window asks of it. Err: that it is not, for the person.
fn this_version(has: &str) -> Result<(), String> {
    let own = env!("CARGO_PKG_VERSION");
    match has == own {
        true => Ok(()),
        false => Err(format!(
            "the background service is Glyd {has}, and this is Glyd {own}: this window has a service of its own until that one is started again (glyd service restart)"
        )),
    }
}

/// The background service on `port`, held by this window from here on: it keeps the models that the window works on. Err: why it is not used, for the person.
fn on_the_background(asker: &Asker, port: u16) -> Result<std::net::TcpStream, String> {
    let has = asker.ask(Role::Service, port, "/version", None, ANSWER)?;
    this_version(has["version"].as_str().unwrap_or("of another version"))?;
    service::held_for_a_window(port, &asker.secret, asker.key.as_deref()).map_err(|e| e.words("the background service", port))
}

/// The model of the window's own service on `port` (`own`) moved to the background service, which the person has turned on just now. That one is given a moment to be there; the own one lets go
/// of the model before the other loads it, for there may be room for one alone, and ends once the other has it. `moves` is told the model's name before that.
fn moved(asker: &Asker, port: u16, own: &std::sync::Mutex<Option<Own>>, moves: &dyn Fn(&str)) -> Result<(u16, std::net::TcpStream), String> {
    let to = service::port_of(&Args::from(vec!["service".to_string()]))?;
    let until = Instant::now() + Duration::from_secs(10);
    while !service::running(to) {
        if Instant::now() >= until {
            // (it starts at the next login: there is nothing to move to)
            return Err(String::new());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let held = on_the_background(asker, to)?;
    let windows = asker.ask(Role::Service, port, service::WINDOW, None, ANSWER)?;
    if windows["joined"].as_u64() > Some(0) {
        return Err("more than one of its windows is open. Once you've closed them all, it uses the background service too".into());
    }
    let list = asker.ask(Role::Service, port, "/v1/models", None, ANSWER)?;
    let loaded = list["data"].as_array().into_iter().flatten().find(|m| m["status"] == "loaded").and_then(|m| m["id"].as_str()).map(str::to_string);
    let said = |s: Stop| match s {
        Stop::Why(w) | Stop::Code(w, _) | Stop::Room(w, _) => w.lines().next().unwrap_or_default().to_string(),
        Stop::CtrlC => "it was stopped".into(),
    };
    if let Some(name) = loaded {
        let window = |port: u16| {
            let info = asker.ask(Role::Service, port, &format!("/v1/glyd/info?model={}", in_a_query(&name)), None, ANSWER).ok()?;
            info["limits"]["context_tokens"].as_u64()
        };
        let has = window(port);
        moves(&name);
        gone_from(asker, port)?;
        let gets = quietly_loaded(asker, to, &name).map_err(said).and_then(|up| match has.is_some_and(|has| (up.window as u64) < has) {
            true => Err(format!("there it would have a chat length of {} tokens only", crate::term::grouped(up.window))),
            false => Ok(()),
        });
        if let Err(why) = gets {
            // (whatever came of it there is let go of, and the own one has the model again before the next message asks for it)
            let _ = asker.ask(Role::Service, to, "/v1/glyd/unload", Some(&json!({"model": name}).to_string()), LOAD);
            let _ = quietly_loaded(asker, port, &name);
            return Err(why);
        }
    }
    drop(own.lock().unwrap_or_else(|e| e.into_inner()).take());
    Ok((to, held))
}

/// The service on `port` has let go of every model. A model that has just answered counts as in use for a moment longer, and one in use stays: it is asked until none is left.
fn gone_from(asker: &Asker, port: u16) -> Result<(), String> {
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        asker.ask(Role::Service, port, "/v1/glyd/unload", Some(&json!({"all": true}).to_string()), LOAD)?;
        let list = asker.ask(Role::Service, port, "/v1/models", None, ANSWER)?;
        if !list["data"].as_array().into_iter().flatten().any(|m| m["status"] == "loaded") {
            return Ok(());
        }
        if Instant::now() >= until {
            return Err("the model is busy".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A service of this window's own in place of one that has ended, where the next request waits for it: its models are loaded as they are asked for. It is kept in `at`, for as long as the
/// window is open.
fn in_its_place(asker: &Asker, at: &std::sync::Mutex<Option<Own>>) -> Result<u16, String> {
    let said = |s: Stop| match s {
        Stop::Why(w) | Stop::Code(w, _) | Stop::Room(w, _) => w,
        Stop::CtrlC => "it was stopped".into(),
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut c = Command::new(&exe);
    c.args(service_words(None)).env("GLYD_SERVICE", "0");
    let mut own = Own::start(c, Role::Service, log_for("again")?, &asker.secret, &mut |_| {}).map_err(said)?;
    own.shared = Some(asker.clone());
    let _ = std::fs::write(shared_in(), own.port.to_string());
    let port = own.port;
    *at.lock().unwrap_or_else(|e| e.into_inner()) = Some(own);
    Ok(port)
}

// ---- the person's own words for OpenCode, and the way back to a conversation -------------------------------------------------------------------------------------

/// The commands of OpenCode's that may be started in place of its screen: they work in the same folder with the same settings.
const SUBS: [&str; 2] = ["run", "mini"];

/// Glyd Code's own commands that need no model: its other settings, and what is kept of its conversations.
const PLAIN: [&str; 6] = ["mcp", "plugin", "auth", "session", "stats", "debug"];

/// Whether `words` are for one of those, or ask for its help or version: it is started with them as they are, and no model is loaded.
fn needs_no_model(words: &[String]) -> bool {
    words.first().is_some_and(|w| PLAIN.contains(&w.as_str())) || words.iter().take_while(|w| *w != "--").any(|w| w == "--help" || w == "--version")
}

/// Why `words` (what follows `--`) are not handed on to OpenCode, where one of them would replace what Glyd gives it: the model, the server, the folder, the
/// page's address (`web`: the words are for the page's server). All others go on as they are, those OpenCode does not know too: it says so itself. `ours`: they
/// are for Glyd Code, which has commands of its own that need no model.
fn refused(words: &[String], web: bool, ours: bool) -> Option<String> {
    if ours && !web && needs_no_model(words) {
        return None;
    }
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
            "--server" | "--standalone" | "--no-standalone" => "the agent is opened with a server of its own, which alone has Glyd's settings",
            "--port" | "--hostname" | "--service" | "--stdio" => {
                "the agent's page stays on this computer's own address, on a free port and behind its password"
            }
            _ if name.starts_with('-') || value || sub => {
                value = name.starts_with('-') && !w.contains('=') && !["--auto", "--continue", "-c", "--print-logs"].contains(&name);
                continue;
            }
            _ if web => "the page's server takes no such word; the folder is --dir FOLDER, before the --",
            _ if i == 0 && ours => {
                "Glyd Code's commands here are run, mini, mcp, plugin, auth, session, stats and debug; the folder is --dir FOLDER, before the --"
            }
            _ if i == 0 => "of OpenCode's own commands only run and mini are started here; the folder is --dir FOLDER, before the --",
            _ => "the folder is --dir FOLDER, before the --",
        };
        return Some(format!("{w} is not handed on to {}: {why}", if ours { "Glyd Code" } else { "OpenCode" }));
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

/// What ends OpenCode when this process is gone and has not seen it end: a `glyd code` that waits on a pipe this one holds. It alone is given the listener of the
/// address OpenCode knows (`service::Way`), so that the port is nobody else's while OpenCode runs, and until nothing of OpenCode runs any more it answers there
/// that `glyd code` has ended. OpenCode, and what it starts, are given none of this process's handles.
struct Guard {
    process: Child,
    kin: kin::Kin,
}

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
        let process = crate::os::spawn_holding(&mut c, held).map_err(|e| format!("a part of glyd code did not start: {e}"))?;
        Ok(Guard { process, kin: kin::Kin::new(held.local_addr().map_or(0, |a| a.port())) })
    }

    /// OpenCode, started by `c`: this is the one.
    fn open(&mut self, name: &str, c: &mut Command) -> Result<Child, String> {
        let opencode = self.kin.start(c).map_err(|e| format!("{name} did not start: {e}"))?;
        let kin = self.kin.tell(&self.process);
        let _ = self.process.stdin.as_mut().map(|i| writeln!(i, "{} {kin}", opencode.id()));
        Ok(opencode)
    }

    /// OpenCode has ended: by itself, or as this process `asked` it to. Then what is left of it is ended too: the guard is told nothing.
    fn done(mut self, asked: bool) {
        let mut pipe = self.process.stdin.take();
        if !asked {
            self.kin.let_go();
            let _ = pipe.as_mut().map(|i| writeln!(i, "ended"));
        }
        drop(pipe);
        // (it ends at once, or stays for as long as something of OpenCode's runs)
        let until = Instant::now() + Duration::from_millis(300);
        while matches!(self.process.try_wait(), Ok(None)) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// In the process that `Guard` started, which has the listener `held`: what it is told is OpenCode's number and what came from it is known by (`kin`), and then that it has ended. A pipe that
/// closes on the first alone was held by a process that is gone.
fn guard(held: std::net::TcpListener) -> i32 {
    let port = held.local_addr().map_or(0, |a| a.port());
    let mut said = String::new();
    let _ = std::io::stdin().read_to_string(&mut said);
    let mut lines = said.lines();
    let told = lines.next().and_then(|l| l.split_once(' ')).and_then(|(n, kin)| Some((n.parse::<u32>().ok()?, kin::Kin::told(kin.parse().ok()?, port))));
    let (Some((opencode, kin)), ended) = (told, lines.next().is_some()) else { return 0 };
    if ended && kin.left().is_empty() {
        return 0;
    }
    std::thread::spawn(move || service::answer_all(&held, 502, "glyd code has ended, and the model's address with it: start glyd code again"));
    if !ended {
        kin.end(opencode);
    }
    kin.wait();
    0
}

/// The processes `first` and every one that comes from them, ended: asked to, as OpenCode then gives the terminal back, and killed where one has not in five seconds.
#[cfg(unix)]
fn end_all(first: &[u32]) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    let (mut asked, mut patience) = (Vec::new(), Instant::now() + Duration::from_secs(5));
    loop {
        let here = processes();
        let mut of = first.to_vec();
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
fn end_all(first: &[u32]) {
    let system = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from).join("System32");
    let first = first.iter().flat_map(|n| ["/PID".to_string(), n.to_string()]);
    let _ = Command::new(system.join("taskkill.exe")).args(first).args(["/T", "/F"]).stdin(Stdio::null()).stdout(Stdio::null()).status();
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

/// `c` with this process's own terminal, waited for to its end: its exit code. This process asked to end asks it to. `held`: the listener of the address that it knows, for the `Guard` alone, where it has one.
/// `log`: `c` has the whole screen, and what this process or a program of its own says meanwhile goes to that file: a line of a download, of a look at the models or of a warning would
/// stand across the screen.
fn on_this_terminal(name: &str, mut c: Command, held: Option<&std::net::TcpListener>, log: Option<&Path>) -> Result<i32, Stop> {
    let mut guard = held.map(Guard::stand).transpose()?;
    let mut child = match &mut guard {
        Some(g) => g.open(name, &mut c)?,
        None => c.spawn().map_err(|e| format!("{name} did not start: {e}"))?,
    };
    // (after the start: the program itself has the terminal)
    let aside = log.and_then(|at| crate::os::Aside::to(at).ok());
    let (mut told, mut refused) = (false, None);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if let Some(g) = guard {
                    g.done(told);
                }
                drop(aside);
                // (a program that was killed has not given the terminal back: the screen it had, the mouse, the cursor)
                #[cfg(unix)]
                let killed = std::os::unix::process::ExitStatusExt::signal(&status).is_some();
                #[cfg(not(unix))]
                let killed = refused.is_some();
                if killed {
                    eprint!("\x1b[?1049l\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?2004l\x1b[<u\x1b[?25h");
                }
                return refused.map_or(Ok(code_of(status)), Err);
            }
            Ok(None) => {}
            Err(e) => return Err(format!("{name}: {e}").into()),
        }
        if refused.is_none() {
            refused = look_has_failed();
            if refused.is_some() {
                let _ = child.kill();
            }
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

/// `serve`: the agent's own server, which has its page, on a port of 127.0.0.1. Its password is always on: the page can run commands. It is made for this
/// start and never the person's own (OPENCODE_PASSWORD): once the server has ended, another program can have its port, and a page that is still open in the
/// browser sends its password there, where it then opens nothing.
struct Page {
    /// Glyd Code or OpenCode (`Agent::name`)
    name: &'static str,
    child: Child,
    port: u16,
    password: String,
    guard: Option<Guard>,
}

impl Page {
    fn start(name: &'static str, mut c: Command, words: &[String], held: &std::net::TcpListener) -> Result<Page, Stop> {
        let password = service::random_hex(16);
        c.args(["serve", "--hostname", "127.0.0.1", "--port", "0"]).args(words).env("OPENCODE_PASSWORD", &password).stdin(Stdio::null()).stdout(Stdio::piped());
        let mut guard = Guard::stand(held)?;
        let mut child = guard.open(name, &mut c)?;
        let out = child.stdout.take().expect("the output is a pipe");
        let mut page = Page { name, child, port: 0, password, guard: Some(guard) };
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
                    return Err(Stop::Why(format!("{name}'s server did not say where it listens; glyd code without --web opens its screen in this terminal")));
                }
                Err(_) => {}
            }
        }
        Ok(page)
    }

    /// A link that opens the page signed in: the agent's own, good once and for five minutes, given to whoever has the password.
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
        let said = ask().map_err(|e| format!("{}'s server did not answer: {e}", self.name))?;
        let code = said.split_once("\"code\":\"").and_then(|(_, r)| r.split_once('"')).map(|(c, _)| c);
        match code.filter(|c| !c.is_empty() && c.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))) {
            Some(c) => Ok(format!("http://127.0.0.1:{}/auth/connect/{c}", self.port)),
            None => Err(format!("this version of {} gives no link to its page; glyd code without --web opens its screen in this terminal", self.name)),
        }
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        let runs = matches!(self.child.try_wait(), Ok(None));
        let _ = service::ask_to_end(&self.child);
        let until = Instant::now() + Duration::from_secs(5);
        while matches!(self.child.try_wait(), Ok(None)) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(g) = self.guard.take() {
            g.done(runs);
        }
    }
}

pub(crate) fn base64(b: &[u8]) -> String {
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
    if std::env::var_os("SSH_CONNECTION").is_some() {
        return false;
    }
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

/// `--web`: the agent's page in the browser, for as long as this command runs.
fn on_a_page(name: &'static str, c: Command, words: &[String], held: &std::net::TcpListener) -> Result<i32, Stop> {
    let mut page = Page::start(name, c, words, held)?;
    let opened = open_browser(&page.link()?);
    let link = page.link()?;
    match opened {
        true => eprintln!("glyd: {name}'s page opens in your browser. Where it does not, this link opens it, once and within five minutes:\n\n    {link}\n"),
        false => eprintln!(
            "glyd: no browser could be opened from here. This link opens {name}'s page on this computer, once and within five minutes:\n\n    {link}\n"
        ),
    }
    eprintln!("glyd: Ctrl-C here ends {name}.");
    loop {
        if sig::asked() {
            return Ok(0);
        }
        if let Ok(Some(status)) = page.child.try_wait() {
            // (its Ctrl-C and this one's come together)
            std::thread::sleep(Duration::from_millis(100));
            return if sig::asked() { Ok(0) } else { Err(Stop::Code(format!("{name}'s server ended"), code_of(status).max(1))) };
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

// ---- the command -------------------------------------------------------------------------------------------------------------------------------------------

/// A model that answers: the server started for it where this command did, whether a service has it, and what it says of itself.
struct Ready {
    own: Option<Own>,
    role: Role,
    up: Up,
}

/// The model to work on, loaded by one of `services` that run or by a server of this command's own. `model`: the one the person named; where they named none, the one
/// that is chosen now, if no service has one in memory. `ours`: it is for Glyd Code.
fn ready(
    model: &mut Option<Model>,
    context: Option<usize>,
    ours: bool,
    asker: &Asker,
    services: &[(u16, String)],
    note: &mut dyn FnMut(String),
) -> Result<Ready, Stop> {
    let service = |up: Up| Ok(Ready { own: None, role: Role::Service, up });
    if let Some(up) = through(asker, services, model.as_ref(), note)? {
        return service(up);
    }
    if model.is_none() {
        // (one of this computer's, or one that the person says yes to)
        let m = model.insert(which::one(&Wanted { whose: Whose::Agent, context, flags: settings_of("")? }, &crate::hub::hub_cache(), note)?);
        if let Some(up) = through(asker, services, Some(m), note)? {
            return service(up);
        }
    }
    let m = model.as_ref().expect("one was named or chosen");
    // (a service that runs has a model once it is downloaded: another service beside it would find the memory taken)
    if let (false, Model::Name(name)) = (services.is_empty(), m) {
        if fetched(name)?.is_some() {
            if let Some(up) = through(asker, services, Some(m), note)? {
                return service(up);
            }
        }
    }
    if ours {
        if let Some((own, up)) = own_service(m, context, asker, note)? {
            return Ok(Ready { own: Some(own), role: Role::Service, up });
        }
    }
    let (own, up) = own_server(m, context, asker, note)?;
    Ok(Ready { own: Some(own), role: Role::Serve, up })
}

/// The line that says which model answers `agent`: `NAME at the LEVEL level, on this computer, with a context of N tokens`.
fn start_line(agent: &str, up: &Up) -> String {
    let name = up.level.as_deref().and_then(|l| up.name.strip_suffix(&format!(":{l}"))).unwrap_or(&up.name);
    let level = up.level.as_deref().map_or(String::new(), |l| format!(" at the {l} level"));
    let mut s = format!("{agent} works on {name}{level}, which runs on this computer, with a context of {} tokens", up.window);
    if up.window < TIGHT {
        s.push_str(&format!(". That is tight for a coding agent, which will shorten its history often: {TIGHT} or more works better"));
    } else if up.window < CONTEXTS[0] {
        s.push_str(". In a long conversation the early messages are shortened to a summary, and what is not in it is forgotten");
    }
    s
}

/// Whether the chat template of the model whose files are in `dir` has a place for tools, as the server reads it.
fn calls_tools_in(dir: &Path) -> bool {
    matches!(crate::chat::Chat::load(dir), Ok(Some(c)) if calls_tools(&c))
}

fn calls_tools(c: &crate::chat::Chat) -> bool {
    c.mentions("tools") && c.tools_refused().is_none()
}

/// `glyd code [MODEL] [--dir FOLDER] [--web] [--context N]`.
pub fn code(a: &Args) -> i32 {
    if let Some(held) = std::env::var(GUARD).ok().and_then(|n| n.parse().ok()) {
        return guard(crate::os::listener_of(held));
    }
    sig::install();
    code_in(a).unwrap_or_else(|stop| stopped(Whose::Agent, stop))
}

/// Why the command stopped, said, and its exit status.
fn stopped(whose: Whose, stop: Stop) -> i32 {
    let command = whose.command();
    match stop {
        Stop::Why(why) => {
            eprintln!("{}", crate::ui::wrapped(&format!("{command}: {why}")));
            1
        }
        Stop::Code(why, code) | Stop::Room(why, code) => {
            eprintln!("{}", crate::ui::wrapped(&format!("{command}: {why}")));
            code.max(1)
        }
        Stop::CtrlC => {
            eprintln!();
            130
        }
    }
}

/// The room for a reply that Glyd Code is told, where the person chose one. A background service says in its list of models what is set for each (`Models::reply_room`).
const ROOM: &str = "GLYD_CODE_REPLY_ROOM";

/// What Glyd Code tells the person once as it opens, a list of lines in JSON.
const SAYS: &str = "GLYD_CODE_SAYS";

/// The room for a reply that the person chose, by `--reply-room` (true) or in the settings file, for `model` or for all.
fn room_chosen(a: &Args, model: Option<&str>) -> Result<Option<(usize, bool)>, Stop> {
    let read = |n: &str| n.parse::<usize>().ok().filter(|n| *n > 0).ok_or_else(|| format!("--reply-room {n}: not a number of tokens"));
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    if let Some(n) = a.flag("reply-room").map(str::to_string).or_else(|| env("GLYD_REPLY_ROOM")) {
        return Ok(Some((read(&n)?, true)));
    }
    let file = crate::config::File::load(&Args::from(["code".to_string()]), &env)?;
    Ok(file.value_of("reply-room", model.unwrap_or(""), &crate::config::ident).map(|n| read(&n)).transpose()?.map(|n| (n, false)))
}

/// The context that the person names.
fn context_of(a: &Args) -> Result<Option<usize>, Stop> {
    Ok(a.flag("context").or(a.flag("ctx")).map(|n| n.parse::<usize>().map_err(|_| format!("--context {n}: not a number of tokens"))).transpose()?)
}

/// The person's settings file, as they last had it. None: Glyd is told to have none.
fn the_persons_settings(secret: &str) -> Result<Option<std::sync::Arc<crate::own_settings::Kept>>, Stop> {
    let Some(path) = crate::config::path_of(None) else { return Ok(None) };
    Ok(Some(std::sync::Arc::new(crate::own_settings::Kept::open(path, secret)?)))
}

/// What a person at a terminal says of a change of their settings file.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Theirs {
    Keep,
    Back,
    Quit,
}

/// Where the settings file has a change that the person has not answered for, they are asked, before anything here reads it: `ask`. With nobody at a terminal (none) it
/// is said in a line, and the file is read as it is and noted by nothing: that is meant so. A script that runs `glyd code -- run` has to go on working after its person
/// has edited their own file, or has a Glyd that did not know it before; the line tells them, and the question comes where they next sit.
fn settle(
    kept: &crate::own_settings::Kept,
    mut ask: Option<&mut dyn FnMut(&crate::own_settings::Change) -> Result<Theirs, Stop>>,
    say: &mut dyn FnMut(&str),
) -> Result<(), Stop> {
    while let Some(change) = kept.look() {
        let Some(ask) = ask.as_mut() else {
            say(change.told());
            return Ok(());
        };
        match ask(&change)? {
            Theirs::Keep => kept.keep(&change.sum)?,
            Theirs::Back => kept.put_back()?,
            Theirs::Quit => return Err(Stop::Why("nothing was changed".into())),
        }
    }
    Ok(())
}

/// The question of `settle` at the terminal, all of the change with it, until it is answered.
fn ask_at_the_terminal(kept: &crate::own_settings::Kept, change: &crate::own_settings::Change) -> Result<Theirs, Stop> {
    let (question, text) = change.words(&crate::os::tilde(kept.path()));
    to_the_person(&format!("glyd: {question}\n{text}\n  {}\n", change.lines.join("\n  ")));
    loop {
        match change.first {
            true => to_the_person("Keep it, or quit? [keep/quit] "),
            false => to_the_person("Keep it, or put it back? [keep/back] "),
        }
        match answered()?.as_deref().map(|l| l.trim().to_ascii_lowercase()).as_deref() {
            Some("k" | "keep") => return Ok(Theirs::Keep),
            Some("b" | "back") if !change.first => return Ok(Theirs::Back),
            None | Some("q" | "quit") => return Ok(Theirs::Quit),
            Some(_) => {}
        }
    }
}

/// Whether somebody is there to answer: their keyboard and their screen, whichever of the two outputs has it. (A pipe gives no answer.)
fn at_a_terminal() -> bool {
    attended(std::io::stdin().is_terminal(), std::io::stdout().is_terminal(), std::io::stderr().is_terminal())
}

fn attended(keys: bool, out: bool, err: bool) -> bool {
    keys && (out || err)
}

/// `text` where the person at the terminal reads it: the standard error, or the output where that goes elsewhere.
fn to_the_person(text: &str) {
    if std::io::stderr().is_terminal() {
        eprint!("{text}");
    } else {
        print!("{text}");
        let _ = std::io::stdout().flush();
    }
}

/// `glyd config keep`: the settings file's change is shown, and the person at the terminal says whether to keep it. The exit status.
pub(crate) fn keep_settings() -> i32 {
    if let Some(why) = not_for_the_agent() {
        eprintln!("glyd config: {why}");
        return 1;
    }
    if !at_a_terminal() {
        eprintln!("glyd config: keep shows what is new in the settings file and asks: it needs a terminal");
        return 1;
    }
    let settled = || -> Result<_, Stop> {
        let Some(kept) = the_persons_settings(&service::ensure_secret()?)? else { return Ok(None) };
        settle(&kept, Some(&mut |c| ask_at_the_terminal(&kept, c)), &mut |_| {})?;
        Ok(Some(kept))
    };
    match settled() {
        Ok(Some(kept)) => {
            println!("{}: as you want it", kept.path().display());
            0
        }
        Ok(None) => {
            eprintln!("glyd config: the config file is none (GLYD_CONFIG): there is none to keep");
            1
        }
        Err(Stop::Why(why) | Stop::Code(why, _) | Stop::Room(why, _)) => {
            eprintln!("glyd config: {why}");
            1
        }
        Err(Stop::CtrlC) => 130,
    }
}

fn code_in(a: &Args) -> Result<i32, Stop> {
    if a.has("remove") {
        println!("{}", remove(&programs_kept())?);
        return Ok(0);
    }
    let web = a.has("web");
    // (all that can be refused is, before a program is downloaded or a model is loaded)
    let words = a.handed_on();
    if let Some(why) = refused(&words, web, true) {
        return Err(Stop::Why(why));
    }
    // (`run TASK` prints its answer, and needs no screen)
    let plain = !web && needs_no_model(&words);
    let screen = !web && !plain && words.first().is_none_or(|w| w != "run");
    if screen && !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        return Err(Stop::Why(
            "a coding agent's screen needs a terminal, and this is not one: run it in a terminal, or give it a task: glyd code MODEL -- run TASK".into(),
        ));
    }
    let folder = std::path::absolute(a.flag("dir").unwrap_or(".")).map_err(|e| e.to_string())?;
    if !folder.is_dir() {
        return Err(Stop::Why(format!("--dir {}: not a folder", folder.display())));
    }
    let mut note = |s: String| eprintln!("{}", crate::ui::wrapped(&format!("glyd: {s}")));
    let from = std::env::current_dir().map_err(|e| format!("this folder: {e}"))?;
    let (model, beside) = a.pos.get(1).map(|m| Model::of(m, &from)).transpose()?.unzip();
    if let Some(line) = beside.flatten() {
        note(line);
    }
    if let Some(line) = named::leave_the_project()? {
        note(line);
    }
    let agent = agent_here(&mut note)?;
    if let Some(why) = refused(&words, web, agent.ours) {
        return Err(Stop::Why(why));
    }
    if plain && agent.ours {
        let mut c = agent.opened(&folder, Vec::new());
        c.args(&words);
        return Ok(on_this_terminal(agent.name(), c, None, None)?);
    }
    let context = context_of(a)?;
    let key = ["GLYD_API_KEY", "VLLM_API_KEY"].into_iter().find(|k| std::env::var(k).is_ok_and(|v| !v.is_empty()));
    let theirs = std::env::var("OPENCODE_CONFIG_CONTENT").ok().filter(|_| !agent.ours);
    let room = room_chosen(a, model.as_ref().map(Model::word).as_deref())?;
    let env_for = |a: &Args, up: &Up, others: &[String], port: u16, own: &str| -> Result<Vec<(&'static str, String)>, String> {
        let base = format!("http://127.0.0.1:{port}");
        let given = Given { name: &up.name, base: &base, window: up.window, images: up.images, thinks: up.thinks, key: Some(WAY_KEY), room: room.map(|r| r.0) };
        let settings = with_others(settings_here(&given), others);
        let mut env = environment(text_over(theirs.as_deref(), settings)?, own, agent.ours.then(|| again(a, &[])));
        if agent.ours {
            // (always: Glyd Code asks about every change where it is not told)
            let files = settings_files(crate::config::default_path(), std::env::var_os("GLYD_CONFIG"));
            let apart = kept_apart(&files, &service::secret_path(), &folder);
            env.push((APART, json!(apart).to_string()));
            // (`!`: by the flag, which goes over what is set while it runs)
            env.extend(room.map(|(n, flag)| (ROOM, format!("{n}{}", if flag { "!" } else { "" }))));
        }
        Ok(env)
    };
    // (asked of the agent with a name in the model's place: the model is not read yet)
    let probe = Up { port: 1, name: "model".into(), level: None, window: CONTEXTS[0], images: false, tools: true, thinks: None, held: 0, left_out: Vec::new() };
    let (agent_, folder_, env) = (agent.clone(), folder.clone(), env_for(a, &probe, &[], probe.port, "none")?);
    LOOK.set(Some(std::thread::spawn(move || takes_settings(&agent_, &folder_, &env, &probe.name))));

    // (a chat length that the person chose is theirs: nothing is added to it)
    let least = if agent.ours && context.is_none() { instructions::needs(&folder) } else { None };
    let asker = Asker { secret: service::ensure_secret()?, key: key.and_then(|k| std::env::var(k).ok()), least: least.unwrap_or(0) };
    let kept = if agent.ours { the_persons_settings(&asker.secret)? } else { None };
    if let Some(k) = &kept {
        let mut ask = |c: &crate::own_settings::Change| ask_at_the_terminal(k, c);
        settle(k, at_a_terminal().then_some(&mut ask), &mut |line| eprintln!("{line}"))?;
    }
    let ports: Vec<u16> = (crate::connect::DEFAULT_PORT..=crate::connect::DEFAULT_PORT + 20).chain([crate::connect::OLLAMA_PORT]).collect();
    // (a server has one model, a service every one of this computer)
    let one = server_here(&asker, &ports, model.as_ref().map(Model::word).as_deref(), context, &mut note);
    // (a context of one's own is a server of one's own, as for `glyd run`)
    let shares = one.is_none() && context.is_none();
    // (held from here on, so that it does not end while this window loads a model there)
    let window = if shares { joined(&asker) } else { None };
    let mut services: Vec<(u16, String)> = window.iter().map(|(_, port)| (*port, "the service of the glyd code that is open already".into())).collect();
    // (the background service, with the connection that holds it)
    let mut background = None;
    if shares && std::env::var("GLYD_SERVICE").map_or(true, |v| v != "0") {
        let port = service::port_of(a)?;
        if service::running(port) {
            match on_the_background(&asker, port) {
                Ok(held) => {
                    background = Some((held, port));
                    services.push((port, format!("the background service on port {port}")));
                }
                Err(why) => note(why),
            }
        }
    }
    let mut model = model;
    let got = match one {
        Some(up) => Ok(Ready { own: None, role: Role::Serve, up }),
        None => ready(&mut model, context, agent.ours, &asker, &services, &mut note),
    };
    let Ready { own, role, up } = match got {
        Err(Stop::Room(why, code)) => {
            let mut says = |q: &str| {
                eprint!("glyd: {q}");
                Ok(says_yes(answered()?.as_deref()))
            };
            let asks = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
            let (role, up) = instead(&why, code, in_memory(&asker, &ports, &services), if asks { Some(&mut says) } else { None })?;
            model = Some(Model::Name(up.name.clone()));
            Ready { own: None, role, up }
        }
        got => got?,
    };
    // (a model that was loaded for it is let go of where it does not open. Glyd Code's own screen opens beside the rest of the look: it takes no question before it has Glyd's model)
    if !(agent.ours && screen) {
        agent_looked_at()?;
    }
    let others = match (role, agent.ours) {
        (Role::Service, true) => Whose::Agent.all_here(&crate::hub::hub_cache()).into_iter().filter(|n| *n != up.name).collect(),
        _ => Vec::new(),
    };
    note(start_line(agent.name(), &up));
    // (what differs from what they know: said here, and again on Glyd Code's own screen, which covers these lines in a moment)
    let long = least.filter(|n| up.window >= *n).map(|_| instructions::words(up.window));
    let says: Vec<String> = up.left_out.iter().cloned().chain(long).collect();
    says.iter().for_each(|l| note(l.clone()));
    let keep = model.as_ref().unwrap_or(&Model::Name(up.name.clone())).to_keep(own.is_some(), &up.name);
    if let Some(m) = keep {
        Whose::Agent.remember(&m);
    }
    // (a service has a model once it is downloaded, a server of one model never has another)
    // (a service that is not this command's own may end while the window is open: this window then goes on with one of its own. One of its own makes room for the background service where
    // the person turns that on from here)
    let background = background.filter(|(_, port)| *port == up.port).map(|(held, _)| held);
    let had = own.is_some();
    let own = std::sync::Arc::new(std::sync::Mutex::new(own));
    let spare: std::sync::Arc<std::sync::Mutex<Option<Own>>> = Default::default();
    let again: service::Again = {
        let (asker, spare) = (asker.clone(), spare.clone());
        Box::new(move || in_its_place(&asker, &spare))
    };
    let behind = match (agent.ours && role == Role::Service, had) {
        (true, false) => service::Behind::or(up.port, background, again),
        (true, true) if shares => {
            let (asker, own, port) = (asker.clone(), own.clone(), up.port);
            service::Behind::own(up.port, Box::new(move |moves: &dyn Fn(&str)| moved(&asker, port, &own, moves)), again)
        }
        _ => service::Behind::at(up.port),
    };
    let more = (role == Role::Service && agent.ours).then(|| {
        std::sync::Arc::new(more::Downloads::new(asker.clone(), behind.clone(), crate::hub::hub_cache(), service::state_dir().join("more.kept")))
            as std::sync::Arc<dyn service::More>
    });
    let way = service::Way::to(behind, role, &asker.secret, asker.key.as_deref(), more, (agent.ours && (screen || web)).then_some(kept))
        .map_err(|e| format!("no port of this computer's own could be had: {e}"))?;
    // (a model that was chosen here is named in the way back to the conversation, as one that the person named; a path is a whole one there)
    let mut named = a.clone();
    named.pos.truncate(1);
    named.pos.extend(model.as_ref().map(Model::word));
    let a = &named;
    let mut env = env_for(a, &up, &others, way.port, &way.key)?;
    if agent.ours && !says.is_empty() {
        env.push((SAYS, json!(says).to_string()));
    }
    let since = now_ms();
    let mut c = agent.opened(&folder, env.clone());
    if agent.ours && (screen || web) {
        c.env(SCREEN_AT, format!("http://127.0.0.1:{}{}", way.port, service::SCREEN));
    }
    let code = match web {
        true => on_a_page(agent.name(), c, &words, &way.held)?,
        false => {
            c.arg("--standalone").args(&words);
            let its = own.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|o| o.log.clone());
            let log = if screen { its.or_else(|| log_for(&up.name).ok()) } else { None };
            let code = on_this_terminal(agent.name(), c, Some(&way.held), log.as_deref());
            // (nothing was said: no file of it stays)
            if let Some(at) = log.filter(|l| l.metadata().is_ok_and(|m| m.len() == 0)) {
                let _ = std::fs::remove_file(at);
            }
            code?
        }
    };
    // (Glyd Code's screen says itself how to go on, with these very words; its `run` does not)
    if !sig::ended() && (!agent.ours || words.first().is_some_and(|w| w == "run")) {
        sig::answered();
        let mut list = agent.opened(&folder, env);
        list.args(["session", "list", "--standalone", "--max-count", "1", "--format", "json"]);
        let said = said_by(list, Duration::from_secs(5)).ok().flatten().filter(|(well, _)| *well).map(|(_, s)| s);
        if let Some(line) = go_on(a, said.as_deref(), since) {
            note(format!("to go on with this conversation on Glyd's model: {line}"));
        }
    }
    // (the one in its place ends with this window)
    let spare = spare.lock().unwrap_or_else(|e| e.into_inner()).take();
    if !sig::ended() && spare.is_some() {
        note(format!("the service that {} used ended while it was open, and it went on with one of its own", agent.name()));
    } else if window.as_ref().is_some_and(|(held, port)| up.port == *port && service::closed(held)) && !sig::ended() {
        note(format!("the model's server ended while {} was open; glyd code starts another", agent.name()));
    }
    // (gone where the background service has its place)
    let mut own = own.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(o) = own.as_mut().filter(|_| !sig::ended()) {
        if !o.alive() {
            note(format!("the model's server ended while {} was open; its log: {}", agent.name(), crate::os::tilde(&o.log)));
        }
    }
    Ok(code)
}

// ---- glyd run with no model named --------------------------------------------------------------------------------------------------------------------------

/// The model of a `glyd run` that names none, put into `a`: the one of the last time, one of those here, or one whose download the person has said yes to, by the
/// rule and in the words of `glyd code` (`which`). Err: none, why is said, and the command's exit status.
pub(crate) fn for_a_chat(a: &mut Args) -> Result<(), i32> {
    sig::install();
    let mut note = |s: String| eprintln!("{}", crate::ui::wrapped(&format!("glyd: {s}")));
    let mut chosen = || -> Result<(), Stop> {
        let context = context_of(a)?;
        // (a name is a model's name then, whatever folders are beside the person)
        if let Some(line) = crate::own_folder::go(&mut a.flags)? {
            note(line);
        }
        let model = which::one(&Wanted { whose: Whose::Chat, context, flags: a.flags.clone() }, &crate::hub::hub_cache(), &mut note)?;
        a.pos.push(model.word());
        Ok(())
    };
    let done = chosen().map_err(|stop| stopped(Whose::Chat, stop));
    sig::let_go();
    done
}

/// The model that the person named by `word` in this folder, as a later `glyd run` in any folder finds it: a folder or a file by its whole path.
pub(crate) fn kept_word(word: &str) -> String {
    let at = Path::new(word);
    if !named::is_there(at) {
        return word.to_string();
    }
    std::path::absolute(at).map_or_else(|_| word.to_string(), |p| p.display().to_string())
}

/// A chat was opened on `model`: the next `glyd run` that names none opens on it.
pub(crate) fn remember_the_chats(model: &str) {
    Whose::Chat.remember(model);
}

/// The chat page at `link`, opened in the person's browser where this computer has a screen they sit at: never over SSH.
pub(crate) fn open_the_page(link: &str) {
    if std::env::var_os("SSH_CONNECTION").is_none() {
        open_browser(link);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAME: &str = "org/model:wren";

    fn given(window: usize, key: Option<&'static str>) -> Value {
        settings_here(&Given { name: NAME, base: "http://127.0.0.1:8001", window, images: false, thinks: None, key, room: None })
    }

    #[test]
    fn why_a_model_does_not_load_is_said_in_its_servers_words_and_known_before_the_download() {
        let log = "Plan: none\nglyd: Larger does not fit this computer's memory: it needs 6.5 GiB; 4.7 GiB are free.\n  What helps: a smaller model";
        let ended = |place: &str, log: &str| {
            format!("the background service on port 49655 answered 503: the worker for stand/Larger ended (exit status: 3) before it was ready; its log, {place}:\n{log}")
        };
        for place in ["/x/y.log", "C:\\Users\\me\\y.log"] {
            let said = in_its_own_words(&ended(place, log));
            assert_eq!(
                said,
                format!("Larger does not fit this computer's memory: it needs 6.5 GiB; 4.7 GiB are free.\n  What helps: a smaller model\n  Its log: {place}")
            );
            assert!(crate::service::for_memory(&said));
        }
        // (a server that said nothing of its own, and another refusal, stay as they are)
        for why in [ended("/x/y.log", "thread main panicked"), "the background service on port 1 answered 404: a/x is not downloaded".to_string()] {
            assert_eq!(in_its_own_words(&why), why);
        }
        let host = |plan: Value| json!({"schema": "glyd-plan/1", "plan": plan, "degrade": null});
        assert!(loads_nowhere(&host(Value::Null)) && loads_nowhere(&json!({"degrade": {"loads": false, "steps": []}})));
        assert!(
            !loads_nowhere(&json!({"level": "wren", "context": 4096, "degrade": null})) && !loads_nowhere(&json!({"degrade": {"loads": true, "steps": []}}))
        );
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
        assert_eq!(p["models"][NAME]["limit"], json!({"context": 65_536, "output": 16_384}));
        assert_eq!(p["models"][NAME]["capabilities"], json!({"tools": true, "input": ["text"], "output": ["text"]}));
        // a server with no key: none is named, and nothing is sent
        assert!(given(65_536, None)["providers"]["glyd"]["settings"].get("apiKey").is_none());
        let images = settings(&Given { name: NAME, base: "", window: 1, images: true, thinks: None, key: None, room: None });
        assert_eq!(images["providers"]["glyd"]["models"][NAME]["capabilities"]["input"], json!(["text", "image"]));
        // the room kept for a reply is a share of a small window, and never all of it
        assert_eq!([8_192, 16_384, 32_768, 49_152, 65_536, 131_072, 262_144].map(reply_room), [1_024, 2_048, 8_192, 12_288, 16_384, 32_000, 32_000]);
        // (a chosen one, as far as the window has it)
        assert_eq!([4_096, 60_000].map(|n| room_of(65_536, Some(n))), [4_096, 16_384]);
        assert_eq!((room_of(65_536, None), room_of(8_192, Some(8_192)), room_of(262_144, Some(60_000))), (16_384, 2_048, 60_000));
        assert_eq!([8_192, 16_384, 32_768, 65_536, 262_144].map(reply_share), [1_024, 2_048, 8_192, 8_192, 16_384]);
        // the models a cloud gives away are not offered
        let env = environment("{}".into(), "of-the-way", None);
        assert!(env.contains(&("OPENCODE_DISABLE_FREE_MODELS", "1".into())) && env.contains(&("OPENCODE_CONFIG_CONTENT", "{}".into())));
        assert!(env.contains(&("GLYD_CODE_KEY", "of-the-way".into())));
        // Glyd Code has none, and is told how it is opened again
        let env = environment("{}".into(), "k", Some("glyd code m --".into()));
        assert_eq!(env, [("OPENCODE_CONFIG_CONTENT", "{}".into()), ("GLYD_CODE_KEY", "k".into()), ("GLYD_CODE_AGAIN", "glyd code m --".into())]);
        // the other models of the same server are in its list, with no window said for them, and the one that was asked for stays the one it begins with
        let more = with_others(given(65_536, None), &["b:wren".into(), "c".into()]);
        let models = more["providers"]["glyd"]["models"].as_object().unwrap();
        assert_eq!((models.len(), models["b:wren"].get("limit"), &models["c"]["capabilities"]["tools"]), (3, None, &json!(true)));
        assert_eq!((&more["model"], &models[NAME]["limit"]["context"]), (&json!("glyd/org/model:wren"), &json!(65_536)));
    }

    #[test]
    fn the_glyd_code_of_this_version_is_taken_before_another_and_all_go_at_once() {
        let kept = std::env::temp_dir().join(format!("glyd-code-kept-{}-{}", std::process::id(), service::random_hex(4)));
        let put = |version: &str, whole: bool| {
            let d = kept.join(format!("glyd-code-{version}"));
            std::fs::create_dir_all(&d).unwrap();
            if whole {
                std::fs::write(d.join(PROGRAM), "x").unwrap();
                #[cfg(unix)]
                std::fs::set_permissions(d.join(PROGRAM), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            }
        };
        assert_eq!(kept_here(&kept), (None, None));
        put("0.9.0", true);
        put("0.10.0", true);
        put("99.0.0", false);
        let (own, other) = kept_here(&kept);
        assert_eq!((own, other.map(|a| (a.version, a.ours))), (None, Some(("0.10.0".into(), true))));
        put(env!("CARGO_PKG_VERSION"), true);
        assert_eq!(kept_here(&kept).0.map(|a| a.version).as_deref(), Some(env!("CARGO_PKG_VERSION")));
        // (whether a release has it at all: the first word past the file's comments)
        assert!(released("# yes?\nyes 2027-01-02 a name\n") && ["# yes\nno\n", "", "# yes\n", "yesterday\n"].iter().all(|s| !released(s)));
        let said = RELEASED.lines().find(|l| !l.starts_with('#')).unwrap();
        assert!(said == "no" || said.split_whitespace().count() > 2 && released(RELEASED), "{said:?}: no, or yes with a day and a name");
        // (another program that is kept there is not Glyd Code's to take away)
        std::fs::write(kept.join("glyd-code.no"), "").unwrap();
        std::fs::create_dir_all(kept.join("another")).unwrap();
        assert!(remove(&kept).unwrap().starts_with("Glyd Code is taken away"));
        assert_eq!(std::fs::read_dir(&kept).unwrap().flatten().map(|e| e.file_name()).collect::<Vec<_>>(), ["another"]);
        assert!(remove(&kept).unwrap().starts_with("Glyd Code is not on this computer"));
        std::fs::remove_dir_all(&kept).unwrap();
        assert!([Some("\n"), Some("y\n"), Some("Yes")].into_iter().all(says_yes) && ![Some("n\n"), Some(" No"), None].into_iter().any(says_yes));
    }

    #[test]
    fn glyd_code_gets_nothing_that_was_set_for_an_opencode() {
        std::env::set_var("OPENCODE_A_WORD_OF_THIS_TEST", "1");
        let of = |ours: bool| {
            let c = Agent { program: "p".into(), version: String::new(), ours }.opened(Path::new("/"), vec![("OPENCODE_CONFIG_CONTENT", "{}".into())]);
            c.get_envs().map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(|v| v.to_string_lossy().into_owned()))).collect::<Vec<_>>()
        };
        let (gone, set) = (("OPENCODE_A_WORD_OF_THIS_TEST".to_string(), None), ("OPENCODE_CONFIG_CONTENT".to_string(), Some("{}".to_string())));
        assert!(of(true).contains(&gone) && of(true).contains(&set));
        assert!(!of(false).contains(&gone) && of(false).contains(&set));
        std::env::remove_var("OPENCODE_A_WORD_OF_THIS_TEST");
    }

    #[test]
    fn the_port_of_a_service_is_read_from_its_first_line() {
        let line = "note\nglyd service: listening on http://127.0.0.1:41233 (models load on request, unload after never idle)\n";
        assert_eq!((listens_on(line), listens_on("glyd service: listening on http://0.0.0.0:8000"), listens_on("")), (Some(41233), None, None));
        let w = service_words(Some(65_536));
        assert!(w.windows(2).any(|x| x == ["--host", "127.0.0.1"]) && w.windows(2).any(|x| x == ["--context", "65536"]));
    }

    /// What a model's chat template can do of its thinking is what OpenCode's list offers. A session begins as the template has it.
    #[test]
    fn what_can_be_chosen_of_a_models_thinking_is_what_its_template_can_do() {
        let info = |switch: Value, text: &str| thinks_of(&json!({"chat_template": {"enable_thinking": switch, "text": text}}));
        let v = |t: Option<Thinks>| settings_here(&Given { name: NAME, base: "", window: 65_536, images: false, thinks: t, key: None, room: None });
        for (t, choices) in [
            (info(json!("off"), "enable_thinking"), vec!["none", "thinking"]),
            (info(json!("on"), "enable_thinking"), vec!["none", "thinking"]),
            (info(json!("model"), "enable_thinking"), vec!["none", "thinking"]),
            // (a template that takes how much)
            (info(json!("on"), "enable_thinking reasoning_effort"), vec!["none", "low", "medium", "high"]),
            (info(Value::Null, "reasoning_effort"), vec!["low", "medium", "high"]),
            // (no switch: nothing to choose)
            (info(Value::Null, ""), vec![]),
        ] {
            let v = v(Some(t.unwrap()));
            let ids: Vec<_> = v["providers"]["glyd"]["models"][NAME]["variants"].as_array().unwrap().iter().map(|c| c["id"].as_str().unwrap()).collect();
            assert_eq!(
                (ids, v["model"].as_str(), v["agents"]["build"]["model"].as_str()),
                (choices, Some("glyd/org/model:wren"), Some("glyd/org/model:wren")),
                "{t:?}"
            );
        }
        assert_eq!(
            v(Some(Thinks::Switch))["providers"]["glyd"]["models"][NAME]["variants"],
            json!([
                {"id": "none", "body": {"chat_template_kwargs": {"enable_thinking": false}}},
                {"id": "thinking", "body": {"chat_template_kwargs": {"enable_thinking": true}}},
            ])
        );
        // (an older Glyd's server says nothing of it, and `glyd connect opencode` does not ask: OpenCode's own offer stays)
        assert_eq!(thinks_of(&json!({"chat_template": {"text": "enable_thinking"}})), None);
        assert!(v(None)["providers"]["glyd"]["models"][NAME].get("variants").is_none());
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
        end_all(&[first.id()]);
        assert!(!all.iter().any(|p| here(*p)), "{all:?} of {:?}", processes());
        // (and nothing else)
        assert!(here(one.id()));
        let _ = (one.kill(), one.wait(), first.wait());
    }

    /// The plan `glyd fit` makes, as `given_by` reads it: its steps, of which it asks about those with a question mark.
    fn plan(level: &str, context: usize, steps: &[&str]) -> Option<Value> {
        let steps: Vec<Value> = steps.iter().map(|k| json!({"kind": k.trim_end_matches('?'), "cost_percent": 48.5, "confirm": k.ends_with('?')})).collect();
        Some(json!({"tokens_per_second": 64.6, "degrade": {"loads": true, "level": level, "context": context, "steps": steps}}))
    }

    #[test]
    fn a_longer_context_is_taken_only_where_it_costs_nothing_else() {
        let of = |long: Option<Value>, less: Option<Value>| {
            let mut asked = Vec::new();
            let c = given_by(&CONTEXTS, &mut |n| {
                asked.push(n);
                Ok(match n {
                    None => plan("wren", 32_768, &[]),
                    Some(65_536) => long.clone(),
                    Some(_) => less.clone(),
                })
            });
            (c.unwrap().context, asked.len())
        };
        assert_eq!(of(plan("wren", 65_536, &[]), None), (Some(65_536), 2));
        // the model holds less than was asked for, or the GPU does: the next one
        assert_eq!(of(None, plan("wren", 49_152, &[])), (Some(49_152), 3));
        assert_eq!(of(plan("wren", 40_960, &["shorter_context"]), None), (Some(40_960), 2));
        // a lower level, layers in the computer's memory, or a step that asks first: the server's own plan
        assert_eq!(of(plan("hummingbird", 65_536, &["lower_level"]), plan("wren", 49_152, &["dense_in_ram"])), (None, 3));
        assert_eq!(of(plan("wren", 65_536, &["dense_in_ram?"]), None), (None, 3));
        // no plan to go by, and a plan that has the room already
        assert_eq!(given_by(&CONTEXTS, &mut |_| Ok(None)).unwrap(), Start::default());
        assert_eq!(given_by(&CONTEXTS, &mut |_| Ok(plan("wren", 131_072, &[]))).unwrap(), Start::default());
        assert_eq!(given_by(&CONTEXTS, &mut |_| Err(Stop::CtrlC)), Err(Stop::CtrlC));
        // a plan that is content with less than an agent needs is asked for that much
        let short = |n: Option<usize>| if n == Some(TIGHT) { plan("kestrel", TIGHT, &[]) } else { plan("kestrel", 21_344, &[]).filter(|_| n.is_none()) };
        assert_eq!(given_by(&CONTEXTS, &mut |n| Ok(short(n))).unwrap().context, Some(TIGHT));
    }

    /// In a computer's own memory `glyd fit` gives no steps: the plan is the level and the context, and `null` where nothing fits.
    #[test]
    fn a_plan_in_the_computers_own_memory_has_the_context_that_an_agent_needs() {
        let own =
            |level: &str, context: usize| Some(json!({"level": level, "context": context, "placement": {"kind": "metal", "slow": false}, "degrade": null}));
        let none = || Some(json!({"plan": null, "degrade": null}));
        // (`two`, `one`: the longest context that the memory holds for two requests at once, for one alone; from `kept` tokens on at the lower level)
        let given_for = |least: usize, two: usize, one: usize, kept: usize| {
            given_here(&contexts(least), &mut |n, alone| {
                let (n, most) = (n.unwrap_or(8192), if alone { one } else { two });
                Ok(if n <= most { own(if n < kept { "kestrel" } else { "wren" }, n) } else { none() })
            })
            .unwrap()
        };
        let given = |two: usize, one: usize, kept: usize| given_for(0, two, one, kept);
        let start = |context, alone| Start { context, alone, ..Start::default() };
        // a project whose instructions are long gets what it needs where there is room, and where it costs no quality; else what every project has
        assert_eq!(given_for(131_072, 200_000, 200_000, 200_000), start(Some(131_072), false));
        assert_eq!(given_for(131_072, 100_000, 100_000, 200_000), start(Some(65_536), false));
        assert_eq!(given_for(131_072, 200_000, 200_000, 100_000), start(Some(65_536), false));
        assert_eq!((contexts(40_000), contexts(98_304)), (CONTEXTS.to_vec(), vec![98_304, 65_536, 49_152, TIGHT]));
        // (the longest that any of the windows needs holds for all, and what was planned for less is planned anew)
        let agent = ForAgent::new(Duration::ZERO);
        let key = || ("a/x".to_string(), Vec::new());
        for (tokens, least, cleared) in [(98_304, 98_304, true), (65_536, 98_304, false), (131_072, 131_072, true)] {
            agent.chosen().insert(key(), Start::default());
            service::Launcher::needs(&agent, tokens);
            assert_eq!((service::Launcher::least(&agent), agent.chosen().is_empty()), (least, cleared), "{tokens}");
        }
        assert_eq!(given(131_072, 131_072, 200_000), start(Some(65_536), false));
        assert_eq!(given(50_000, 100_000, 200_000), start(Some(49_152), false));
        // a lower level only for the least that an agent works with
        assert_eq!(given(131_072, 131_072, 32_768), start(Some(TIGHT), false));
        // no room for two at once: one at a time, where that leaves more
        assert_eq!(given(16_384, 40_000, 200_000), start(Some(TIGHT), true));
        assert_eq!(given(4096, 8192, 200_000), start(None, true));
        assert_eq!(given(8192, 8192, 200_000), start(None, false));
        assert_eq!(given(0, 0, 0), start(None, false));
        // and the service's model is started so
        let spec = service::Spec { arg: "org/m".into(), ..Default::default() };
        let agent = ForAgent::new(Duration::from_secs(1));
        assert_eq!(
            agent.with(&spec, start(Some(TIGHT), true)).own.flags,
            [("context".to_string(), Some("32768".to_string())), ("users".to_string(), Some("1".to_string()))]
        );
        assert_eq!(agent.with(&spec, start(None, false)).own.flags, [("users".to_string(), Some("2".to_string()))]);
        // (as many as the person said, where they did)
        let own = service::Own { flags: vec![("users".into(), Some("4".into()))], ..Default::default() };
        let said = service::Spec { own, ..spec };
        assert_eq!(agent.with(&said, start(None, false)).own.flags, said.own.flags);
    }

    #[test]
    fn experts_in_the_computers_memory_are_taken_unasked_at_an_agents_pace_and_said() {
        let paced = |steps: &[&str], pace: f64| {
            let mut v = plan("kestrel", 32_768, steps).unwrap();
            v["tokens_per_second"] = pace.into();
            v
        };
        let by = |v: Value| given_by(&CONTEXTS, &mut |n| Ok(n.is_none().then(|| v.clone()))).unwrap();
        let experts = paced(&["experts_in_ram?"], 64.6);
        assert_eq!(by(experts.clone()), Start { experts: Some(64.6), ..Start::default() });
        // with the context that the person named too
        assert_eq!(Start::of(Some(32_768), &experts), Start { context: Some(32_768), experts: Some(64.6), ..Start::default() });
        // a Mac's plan has no speed, and may say that it is slow
        let mut mac = plan("wren", 32_768, &[]).unwrap();
        mac["placement"] = json!({"kind": "metal", "slow": true});
        assert_eq!(by(mac), Start { slow: true, ..Start::default() });
        // what nothing asks about needs no yes; below the pace, at a cost that nobody knows, or with whole layers there, the yes is the person's
        let mut unknown = experts.clone();
        unknown["degrade"]["steps"][0]["cost_percent"] = Value::Null;
        for v in [paced(&["experts_in_ram"], 28.0), paced(&["experts_in_ram?"], 14.9), unknown, paced(&["experts_in_ram?", "dense_in_ram?"], 64.6)] {
            assert_eq!(by(v.clone()), Start::default(), "{v}");
        }
        // the person is told where the model runs
        let spec = service::Spec { arg: "org/moe:kestrel".into(), ..Default::default() };
        let log = format!("loading\n{SHOWN}{}\nserving", says_where(&spec.arg, 64.6));
        assert_eq!(
            shown_of(&log),
            ["org/moe:kestrel runs on the graphics card with part of its experts in the computer's memory: about 65 tokens a second planned"]
        );
    }

    #[test]
    fn a_model_s_server_is_told_to_take_what_was_said_and_never_more() {
        let said = Start { context: Some(32_768), experts: Some(64.6), slow: false, alone: false };
        let spec = service::Spec { arg: "org/moe:kestrel".into(), ..Default::default() };
        let agent = ForAgent::new(Duration::from_secs(1));
        // (the person's own word, a no or a yes, reaches the server as it is: it is in the environment that the server has from this process)
        for (start, word, told) in [(said, None, Some("experts")), (said, Some("no"), None), (said, Some("yes"), None), (Start::default(), None, None)] {
            let c = to_serve(Path::new("glyd"), &spec.arg, start, word, Path::new("log"));
            let env = c.get_envs().find(|(k, _)| *k == "GLYD_DEGRADE").and_then(|(_, v)| v?.to_str());
            assert_eq!(env, told, "{start:?} {word:?}");
            assert_eq!(agent.by(start, word).degrade, told, "{start:?} {word:?}");
            // a yes to every step is on no server's command line
            let words = service::Processes::words(&agent.with(&spec, start));
            assert!(!words.iter().any(|w| w == "--yes") && !c.get_args().any(|w| w == "--yes"), "{words:?} {c:?}");
        }
    }

    #[test]
    fn with_a_no_of_the_person_s_no_step_that_asks_is_taken() {
        let v = plan("kestrel", 32_768, &["experts_in_ram?", "shorter_context"]).unwrap();
        let by = |word: Option<&str>| v["degrade"]["steps"].as_array().unwrap().iter().map(|s| takes_by(word, &v, s)).collect::<Vec<_>>();
        assert_eq!(by(None), [true, true]);
        assert_eq!(by(Some("yes")), [true, true]);
        assert_eq!((by(Some("no")), by(Some("ask"))), (vec![false, true], vec![false, true]));
    }

    #[test]
    fn glyds_settings_are_named_to_the_agent_as_the_persons() {
        let of = |file: &str, folder: &str| kept_apart(&[file.into()], Path::new("/no/home/.local/state/glyd/service.secret"), Path::new(folder));
        let usual = of("/no/home/.config/glyd/config.toml", "/no/home/work");
        for one in [
            "edit:/no/home/.config/glyd/config.toml",
            "edit:/no/home/.config/glyd/*",
            "external_directory:/no/home/.config/glyd/*",
            "shell:*glyd/config.toml*",
            "shell:*.config/glyd*",
        ] {
            assert!(usual.iter().any(|u| u == one), "{one}: {usual:?}");
        }
        // a folder that has the file in it names it from there
        assert!(of("/no/home/.config/glyd/config.toml", "/no/home/.config").contains(&"edit:glyd/config.toml".to_string()));
        for one in [
            "read:*service.secret*",
            "edit:*service.secret*",
            "shell:*service.secret*",
            "edit:/no/home/.local/state/glyd/service.secret",
            "edit:/no/home/.local/state/glyd/*",
            "edit:*state/glyd/*",
            "shell:*state/glyd*",
        ] {
            assert!(usual.iter().any(|u| u == one), "{one}: {usual:?}");
        }
        // a file that the person put among others is kept alone
        let own = of("/no/home/mine.toml", "/no/home/work");
        assert!(
            own.contains(&"edit:/no/home/mine.toml".to_string()) && !own.iter().any(|u| u.starts_with("external_directory") || u.contains("/no/home/*")),
            "{own:?}"
        );
    }

    /// A session with nobody at a terminal says in a line that the settings file is new to Glyd, or has changed, goes on with it as it is and notes nothing: the person is
    /// asked where they sit, once.
    #[test]
    fn with_nobody_there_a_changed_settings_file_is_told_and_not_asked_about() {
        let d = std::env::temp_dir().join(format!("glyd-settle-{}-{}", std::process::id(), service::random_hex(6)));
        std::fs::create_dir_all(&d).unwrap();
        let (file, note) = (d.join("config.toml"), d.join("note"));
        let open = || crate::own_settings::Kept::noted_at(file.clone(), note.clone(), "a secret").unwrap();
        let alone = || {
            let mut said = Vec::new();
            assert!(settle(&open(), None, &mut |l| said.push(l.to_string())).is_ok());
            said
        };
        let asked = |answer: Theirs| {
            let (kept, mut times) = (open(), 0);
            let mut ask = |_: &crate::own_settings::Change| {
                times += 1;
                Ok(answer)
            };
            let done = settle(&kept, Some(&mut ask), &mut |l| panic!("{l}")).is_ok();
            (done, times)
        };
        // (a screen counts wherever the other output goes; no keyboard, no answer)
        assert_eq!(
            [attended(true, true, false), attended(true, false, true), attended(false, true, true), attended(true, false, false)],
            [true, true, false, false]
        );
        assert!(alone().is_empty(), "no file is nothing to tell");
        std::fs::remove_file(&note).unwrap();
        std::fs::write(&file, "[global]\nusers = 2\n").unwrap();
        for _ in 0..2 {
            assert_eq!(alone(), ["Glyd has not seen this settings file before: look at it with `glyd config keep`"]);
        }
        assert!(!note.exists());
        assert_eq!((asked(Theirs::Quit), asked(Theirs::Keep), asked(Theirs::Keep)), ((false, 1), (true, 1), (true, 0)));
        assert!(alone().is_empty());
        let noted = std::fs::read(&note).unwrap();
        std::fs::write(&file, "[global]\nusers = 9\n").unwrap();
        for _ in 0..2 {
            assert_eq!(alone(), ["Your settings file has changed since Glyd last had it from you: look at it with `glyd config keep`"]);
        }
        assert_eq!((std::fs::read(&note).unwrap(), std::fs::read_to_string(&file).unwrap().contains('9')), (noted, true));
        assert_eq!((asked(Theirs::Back), asked(Theirs::Back)), ((true, 1), (true, 0)));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "[global]\nusers = 2\n");
        let _ = std::fs::remove_dir_all(d);
    }

    /// The usual place is always among them: where the person named another, named none, or named one that cannot be read.
    #[test]
    fn the_usual_settings_file_is_always_kept_apart() {
        // (in the computer's own form: Windows puts its drive before a path that begins with a slash)
        let absolute = |p: &str| std::path::absolute(p).unwrap();
        let usual = || absolute("/no/home/.config/glyd/config.toml");
        for none in [None, Some(""), Some("none"), Some("/no/home/.config/glyd/config.toml")] {
            assert_eq!(settings_files(usual(), none.map(Into::into)), [usual()], "{none:?}");
        }
        assert_eq!(settings_files(usual(), Some("/no/such/mine.toml".into())), [usual(), absolute("/no/such/mine.toml")]);
        #[cfg(unix)]
        {
            let odd: std::ffi::OsString = std::os::unix::ffi::OsStringExt::from_vec(b"/no/\xff.toml".to_vec());
            assert_eq!(settings_files(usual(), Some(odd.clone())), [usual(), odd.into()]);
        }
        let all =
            kept_apart(&settings_files(usual(), Some("/no/such/mine.toml".into())), Path::new("/no/state/glyd/service.secret"), Path::new("/no/home/work"));
        assert!(all.contains(&"shell:*glyd/config.toml*".to_string()) && all.contains(&"shell:*mine.toml*".to_string()), "{all:?}");
    }

    #[test]
    fn a_load_refused_for_want_of_a_yes_says_how_glyd_code_gives_it() {
        let refused =
            crate::ui::Refusal::unsupported(format!("m loads at the wren level on this machine only with {}", crate::cli::NEED_YOUR_WORD), "Take them");
        let way = by_a_yes("m:wren");
        assert_eq!(the_way(&refused.to_string(), &way), format!("\n{way}"));
        assert!(way.contains("GLYD_DEGRADE") && way.contains("glyd code m:wren") && !way.contains("--yes"), "{way}");
        assert_eq!(the_way("glyd: m does not fit this GPU", &way), "");
    }

    /// The next `glyd run` that names none may be in another folder: a model that is a folder or a file is kept by its whole path, a name as it is.
    #[test]
    fn the_model_of_the_last_chat_is_found_from_any_folder() {
        let here = std::env::current_dir().unwrap();
        assert_eq!(kept_word("src"), here.join("src").display().to_string());
        assert_eq!(kept_word(&here.display().to_string()), here.display().to_string());
        for name in ["granite4.2:3b:wren", "org/model", "no-such-folder-here"] {
            assert_eq!(kept_word(name), name);
        }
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
        let mut up = Up {
            port: 1,
            name: NAME.into(),
            level: Some("wren".into()),
            window: 65_536,
            images: false,
            tools: true,
            thinks: None,
            held: 0,
            left_out: Vec::new(),
        };
        assert_eq!(start_line("OpenCode", &up), "OpenCode works on org/model at the wren level, which runs on this computer, with a context of 65536 tokens");
        up.window = 16_384;
        assert!(start_line("OpenCode", &up).contains("16384 tokens. That is tight"), "{}", start_line("OpenCode", &up));
        // (between the two a few files are more than it holds of a conversation: said, not found out)
        up.window = TIGHT;
        assert!(start_line("OpenCode", &up)
            .ends_with("32768 tokens. In a long conversation the early messages are shortened to a summary, and what is not in it is forgotten"));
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
            assert_eq!(refused(&words(w), false, false), None, "{w:?}");
        }
        let why = |w: &[&str], web: bool| refused(&words(w), web, false).unwrap_or_else(|| panic!("{w:?} is handed on"));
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
        assert!(refused(&words(&["mcp", "list"]), true, true)
            .is_some_and(|w| w.starts_with("mcp is not handed on to Glyd Code") && w.contains("takes no such word")));
        assert_eq!(refused(&words(&["--log-level", "debug"]), true, false), None);
        // Glyd Code has a few commands of its own beside, which need no model; the rest holds for it too
        for w in [&["mcp", "list"][..], &["session", "list"], &["--version"], &["run", "--help"]] {
            assert!(needs_no_model(&words(w)) && refused(&words(w), false, true).is_none(), "{w:?}");
        }
        assert!(!needs_no_model(&words(&["run", "say", "--", "--version"])));
        let ours = |w: &[&str]| refused(&words(w), false, true).unwrap_or_else(|| panic!("{w:?} is handed on"));
        assert!(ours(&["serve"]).starts_with("serve is not handed on to Glyd Code: Glyd Code's commands here are run, mini,"));
        assert!(ours(&["run", "-m", "o/m", "x"]).contains("the model is the one Glyd runs"));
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
        assert_eq!(refused(&of(&["code", "org/m:wren", "--", "--session", "ses_d54A"]).handed_on(), false, true), None);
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
        let calls = ["a/reads-pages", "b/unread", "c/codes", "d/not-here"].map(|r| which::files_of(&cache, r).is_some_and(|d| calls_tools_in(&d)));
        std::fs::remove_dir_all(&cache).unwrap();
        assert_eq!(calls, [false, false, true, false]);
    }

    /// A download that was stopped, at its start, in the middle or with one shard to go, leaves no model that Glyd Code opens or that a list has: the next `glyd code` downloads the
    /// rest. (Seen in 0.48.0: each start after a stopped download ended in an error of the model's server.)
    #[test]
    fn a_download_that_was_stopped_is_gone_on_with() {
        let cache = std::env::temp_dir().join(format!("glyd-code-part-{}-{}", std::process::id(), service::random_hex(4)));
        let manifest = crate::models::Manifest::load();
        let dir = cache.join("models--org--m");
        let put = |file: &str, text: &str| {
            std::fs::create_dir_all(dir.join(file).parent().unwrap()).unwrap();
            std::fs::write(dir.join(file), text).unwrap();
        };
        // (as `glyd code` goes on, as it and `glyd` look for a model with none named, and what `ls` and a service's lists go by)
        let is_here = || {
            let named = listed_in(&cache, "org/m", &manifest).is_some();
            let agent = which::Whose::Agent.here(&cache) == ["org/m"];
            let chat = which::Whose::Chat.here(&cache) == ["org/m"];
            let listed = crate::models::scan(&cache, &manifest).iter().any(|l| l.repo == "org/m" && l.part.is_none());
            assert!(named == agent && agent == chat && chat == listed, "{named} {agent} {chat} {listed}: one answer everywhere");
            listed
        };
        put("snapshots/c1/chat_template.jinja", include_str!("../tests/fixtures/chat_glm53_tools.jinja"));
        put("snapshots/c1/config.json", "{}");
        put("blobs/w.incomplete", "");
        put("blobs/w.ranges", "");
        assert!(!is_here(), "stopped at its start");
        put(
            "snapshots/c1/model.safetensors.index.json",
            r#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#,
        );
        put("snapshots/c1/model-00001-of-00002.safetensors", "x");
        assert!(!is_here(), "in the middle");
        // (another program writes the name of the revision first)
        put("refs/main", "c1");
        assert!(!is_here(), "one shard to go");
        let why = service::spec_of("org/m", &manifest, &crate::models::scan(&cache, &manifest)).unwrap_err();
        assert_eq!(why, (404, "org/m isn't fully downloaded. To download the rest: glyd pull org/m".to_string()));
        put("snapshots/c1/model-00002-of-00002.safetensors", "x");
        // (what the stopped download has left takes nothing away)
        assert!(is_here(), "all of it");
        std::fs::remove_dir_all(&cache).unwrap();
    }

    #[test]
    fn the_service_model_is_the_loaded_one_then_the_default() {
        let m = |id: &str, status: &str, default: bool| json!({"id": id, "status": status, "default": default});
        assert_eq!(service_model(&json!({"data": [m("a", "unloaded", true), m("b", "loaded", false)]})).as_deref(), Some("b"));
        assert_eq!(service_model(&json!({"data": [m("a", "unloaded", false), m("b", "unloaded", true)]})).as_deref(), Some("b"));
        assert_eq!(service_model(&json!({"data": [m("a", "loading", false), m("b", "unloaded", true)]})).as_deref(), Some("a"));
        assert_eq!(service_model(&json!({"data": [m("a", "unloaded", false)]})), None);
        assert_eq!(in_a_query("org/model:wren"), "org%2Fmodel%3Awren");
    }

    #[test]
    fn a_load_that_finds_no_room_says_who_holds_the_memory_and_offers_that_model() {
        let up = |name: &str, held: u64, tools: bool| Up {
            port: 8000,
            name: name.into(),
            level: Some("wren".into()),
            window: 65_536,
            images: false,
            tools,
            thinks: None,
            held,
            left_out: Vec::new(),
        };
        let why = "org/new does not fit this GPU: it needs about 14.2 GiB";
        let held = || vec![(Role::Service, up("org/small", 2_000_000_000, true)), (Role::Serve, up(NAME, 13_400_000_000, true))];
        let said = |s: Result<(Role, Up), Stop>| match s {
            Err(Stop::Room(w, 3)) => w,
            other => panic!("{other:?}"),
        };
        // the one that holds most is offered, with what it holds and whose it is; Enter is a yes
        let mut asked = String::new();
        let mut yes = |q: &str| {
            asked = q.to_string();
            Ok(true)
        };
        assert_eq!(instead(why, 3, held(), Some(&mut yes)).map(|(r, u)| (r, u.name)), Ok((Role::Serve, NAME.to_string())));
        assert_eq!(asked, format!("{why}\n{NAME} holds 13.4 GB of memory, in the glyd serve on port 8000. Work on {NAME} instead? [Y/n] "));
        assert_eq!(said(instead(why, 3, held(), Some(&mut |_| Ok(false)))), "no model was loaded. What makes room: end that server");
        assert_eq!(instead(why, 3, held(), Some(&mut |_| Err(Stop::CtrlC))), Err(Stop::CtrlC));
        // nobody to ask: the command that works, and what makes room
        let words = said(instead(why, 3, held()[..1].to_vec(), None));
        assert_eq!(
            words,
            format!(
                "{why}\norg/small holds 2.0 GB of memory, in the service on port 8000: glyd code org/small works on it. What makes room: \
                 glyd stop org/small --port 8000"
            )
        );
        // one that calls no tools is named and not offered; with none that holds any the reason stands alone
        let none = &mut |q: &str| panic!("asked: {q}");
        let words = said(instead(why, 3, vec![(Role::Serve, up("org/plain", 1, false))], Some(none)));
        assert!(words.contains("org/plain holds") && !words.contains("works on it") && words.ends_with("What makes room: end that server"), "{words}");
        for held in [vec![], vec![(Role::Serve, up(NAME, 0, true))]] {
            assert_eq!(said(instead(why, 3, held, Some(none))), why);
        }
        // what a server that runs says it holds
        let (port, _) = server("mine", NAME, 65_536, true);
        let asker = Asker { secret: "mine".into(), key: None, least: 0 };
        let all = in_memory(&asker, &[port], &[]);
        assert_eq!(all.iter().map(|(r, u)| (*r, u.name.as_str(), u.held)).collect::<Vec<_>>(), [(Role::Serve, NAME, 13_400_000_000)]);
    }

    #[test]
    fn a_background_service_of_another_version_is_not_used() {
        assert!(this_version(env!("CARGO_PKG_VERSION")).is_ok());
        for other in ["0.1.0", "", "of another version"] {
            let why = this_version(other).unwrap_err();
            assert!(why.contains(&format!("is Glyd {other},")) && why.contains("glyd service restart"), "{why}");
        }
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
                    "memory": {"engine_bytes": 13_400_000_000u64},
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
        let asker = Asker { secret: "mine".into(), key: Some("sk-key".into()), least: 0 };
        let here = |ports: &[u16], model: Option<&str>, context: Option<usize>| {
            let mut notes = Vec::new();
            (server_here(&asker, ports, model, context, &mut |s| notes.push(s)), notes.join("\n"))
        };
        // the other account's comes first and is passed over, in words that say why; it has seen no key
        let (up, notes) = here(&[theirs, mine], None, None);
        assert_eq!(
            up,
            Some(Up {
                port: mine,
                name: NAME.into(),
                level: Some("wren".into()),
                window: 65_536,
                images: true,
                tools: true,
                thinks: None,
                held: 13_400_000_000,
                left_out: Vec::new(),
            })
        );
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
            let link = Page { name: "OpenCode", child, port, password: "pw".into(), guard: None }.link();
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

        fn theirs(program: &Path, version: &str) -> Agent {
            Agent { program: program.to_path_buf(), version: version.to_string(), ours: false }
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
            let env = environment("{\"glyd\":1}".into(), "", None);
            // (one that lists the model where it is given the settings, in the folder it is to work in)
            let good = f
                .program("good", "[ \"$*\" = 'models --standalone' ] && [ -n \"$OPENCODE_CONFIG_CONTENT\" ] && [ -f good.txt ] && echo other/x && echo glyd/m");
            assert_eq!(takes_settings(&theirs(&good, "2.6.7"), &f.0, &env, "m"), Ok(()));
            let deaf = f.program("deaf", "echo other/x");
            let said = why(takes_settings(&theirs(&deaf, "9.0.0"), &f.0, &env, "m").unwrap_err());
            assert!(said.contains("OpenCode 9.0.0 does not list Glyd's model") && said.contains("glyd connect opencode"), "{said}");
        }

        #[test]
        fn opencode_has_the_folder_the_settings_and_its_own_exit_code() {
            let f = Folder::new("open");
            std::fs::create_dir(f.0.join("project")).unwrap();
            let p = f.program("opencode", "echo \"$*\" > ../args; pwd > ../folder; env > ../env; exit 7");
            let text = given(65_536, Some(WAY_KEY)).to_string();
            let mut c = theirs(&p, "2.6.7").opened(&f.0.join("project"), environment(text.clone(), "sk-key-of-this-test", None));
            c.arg("--standalone");
            let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            assert_eq!(on_this_terminal("OpenCode", c, Some(&held), None), Ok(7));
            assert_eq!((f.read("args").trim(), f.read("folder").trim()), ("--standalone", f.0.join("project").to_str().unwrap()));
            let env = f.read("env");
            assert!(env.contains(&format!("OPENCODE_CONFIG_CONTENT={text}\n")) && env.contains("OPENCODE_DISABLE_FREE_MODELS=1\n"), "{env}");
            // the key is in its own variable alone
            assert_eq!(env.matches("sk-key-of-this-test").count(), 1, "{env}");
            // one that is killed: the code a shell gives it
            let killed = f.program("killed", "kill -9 $$");
            assert_eq!(on_this_terminal("OpenCode", Command::new(killed), Some(&held), None), Ok(137));
            let none = on_this_terminal("OpenCode", Command::new(f.0.join("nothing")), Some(&held), None);
            assert!(matches!(&none, Err(Stop::Why(w)) if w.contains("OpenCode did not start")), "{none:?}");
        }

        /// Glyd Code's screen opens while the look at its settings still goes on, and ends again where that finds that it would not work on Glyd's model: the reason is what is said.
        #[test]
        fn a_look_that_fails_ends_the_screen_that_is_open_already() {
            let f = Folder::new("look");
            let agent = f.program("glyd-code", "echo there > open; exec sleep 60");
            let look = |to: PathBuf, said: Result<(), Stop>| {
                LOOK.set(Some(std::thread::spawn(move || {
                    while !to.exists() {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    said
                })));
            };
            let began = Instant::now();
            look(f.0.join("open"), Err(Stop::Why("its settings turn it off".into())));
            let mut c = Command::new(&agent);
            c.current_dir(&f.0);
            assert_eq!(on_this_terminal("Glyd Code", c, None, None), Err(Stop::Why("its settings turn it off".into())));
            assert!(began.elapsed() < Duration::from_secs(30));
            // (one that finds nothing wrong leaves it open, and is over)
            look(f.0.join("open"), Ok(()));
            assert_eq!(on_this_terminal("Glyd Code", Command::new(f.program("ends", "sleep 1; exit 3")), None, None), Ok(3));
            assert_eq!(agent_looked_at(), Ok(()));
        }

        /// While the agent has the screen, what this process and the programs that it starts say goes to the log: the agent's own words alone are on the terminal, and after its end
        /// this process has it again.
        #[test]
        fn nothing_is_written_across_the_agents_screen() {
            let f = Folder::new("across");
            let agent = f.program("opencode", &format!("echo the agent >&2; {}", crate::stand_in::until(&f.0.join("go"))));
            let (log, at) = (f.0.join("log"), f.0.clone());
            // (the model's server has the same file for its own words, before and after)
            let words = format!("echo the server, first; {}; echo the server, last", crate::stand_in::until(&f.0.join("after")));
            let mut server = Command::new("sh").args(["-c", &words]).stdout(new_log(&log).unwrap()).spawn().unwrap();
            // (what a look at the models does meanwhile: a line of this process, and one of a program of its own)
            let look = std::thread::spawn(move || {
                let there = || std::fs::read_to_string(at.join("log")).unwrap_or_default();
                // (until this process's words go there: what is said before is on the terminal)
                for _ in 0..500 {
                    let _ = std::io::stderr().write_all(b"\n");
                    if there().contains("first\n\n") {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                let mut e = std::io::stderr();
                e.write_all(b"looking at how m runs here\n").unwrap();
                assert!(Command::new("sh").args(["-c", "echo a program of its own >&2"]).status().unwrap().success());
                std::fs::write(at.join("after"), "").unwrap();
                server.wait().unwrap();
                let said = there();
                std::fs::write(at.join("go"), "").unwrap();
                said
            });
            assert_eq!(on_this_terminal("OpenCode", Command::new(agent), None, Some(&log)), Ok(0));
            let said = look.join().unwrap();
            let lines: Vec<&str> = said.lines().filter(|l| !l.is_empty()).collect();
            assert_eq!(
                lines,
                ["the server, first", "looking at how m runs here", "a program of its own", "the server, last"],
                "whole, in their order, and not the agent's"
            );
            std::io::stderr().write_all(b"on the terminal again\n").unwrap();
            assert!(!std::fs::read_to_string(&log).unwrap().contains("on the terminal again"));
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
            let own = Own::start(Command::new(&p), Role::Serve, f.0.join("log"), "mine", &mut |l| shown.push(l.to_string())).unwrap();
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
            let other = Own::start(Command::new(&p), Role::Serve, f.0.join("log2"), "another", &mut |_| {}).err().unwrap();
            assert!(why(other).contains("does not prove this account's secret"));
            let refused = f.program("refused", "echo 'glyd: not a model'; exit 3");
            let mut shown = Vec::new();
            match Own::start(Command::new(refused), Role::Serve, f.0.join("log3"), "mine", &mut |l| shown.push(l.to_string())) {
                Err(Stop::Code(said, 3)) => assert!(said.contains("did not load") && said.contains("log3"), "{said}"),
                r => panic!("{:?}", r.err()),
            }
            assert_eq!(shown, ["glyd: not a model"]);
            // (one that found no room in the memory says so by its last words: another model may hold it)
            let full = f.program("full", "echo 'glyd: m does not fit this GPU: it needs about 14.2 GiB'; exit 3");
            match Own::start(Command::new(full), Role::Serve, f.0.join("log4"), "mine", &mut |_| {}) {
                Err(Stop::Room(said, 3)) => assert!(said.contains("log4"), "{said}"),
                r => panic!("{:?}", r.err()),
            }
            // (a log that is there already is another's, and a link is not followed)
            assert!(why(Own::start(Command::new(&p), Role::Serve, f.0.join("log3"), "mine", &mut |_| {}).err().unwrap()).contains("log3"));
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
            let page = Page::start("OpenCode", c, &words(&["--log-level", "debug"]), &held).map_err(why).unwrap();
            assert_eq!((page.port, page.password.len()), (4096, 32));
            assert_eq!(f.read("args").trim(), format!("serve --hostname 127.0.0.1 --port 0 --log-level debug {}", page.password));
            let t0 = Instant::now();
            drop(page);
            assert!(t0.elapsed() < Duration::from_secs(4), "it ends when it is asked to");
            // (one that a script started, and that goes on where the script is asked to end, is ended too)
            let runs = format!("'{}' --exact code::kin::tests::one_that_runs > /dev/null", std::env::current_exe().unwrap().display());
            let p = f.program("script", &format!("echo 'server listening on http://127.0.0.1:4097'; {runs} & echo $! > {}/server; wait", f.0.display()));
            let mut c = Command::new(&p);
            c.env("GLYD_KIN_RUNS", format!("http://{}/v1", held.local_addr().unwrap()));
            let page = Page::start("OpenCode", c, &[], &held).map_err(why).unwrap();
            while !f.0.join("server").metadata().is_ok_and(|m| m.len() > 1) {
                std::thread::sleep(Duration::from_millis(5));
            }
            let server: u32 = f.read("server").trim().parse().unwrap();
            let here = || processes().iter().any(|(n, _)| *n == server);
            assert!(here());
            drop(page);
            let ended = Instant::now();
            while here() {
                assert!(ended.elapsed() < Duration::from_secs(20), "the server that the script started still runs");
                std::thread::sleep(Duration::from_millis(20));
            }
            let mute = f.program("mute", "exit 1");
            assert!(why(Page::start("Glyd Code", Command::new(&mute), &[], &held).err().unwrap()).contains("did not say where it listens"));
        }
    }
}
