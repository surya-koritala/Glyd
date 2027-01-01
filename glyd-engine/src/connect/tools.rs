//! The tools of `glyd connect` as data: what each is, whether it is on this computer, whether its file names a Glyd server that runs, and what connecting would change
//! in it. `glyd connect` prints it (`say`), `--json` gives it to a program, and a screen is made from it. Nothing is run and nothing is written to know it.

use super::files::{self, Entry};
use super::{at_port, check, ports, short_window, Found, TlsClient};
use crate::term::grouped;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// A program that Glyd knows how to connect.
#[derive(Debug, PartialEq)]
pub struct Tool {
    /// What `glyd connect` calls it.
    pub name: &'static str,
    pub title: &'static str,
    pub what: &'static str,
    /// Its commands: one of them on this computer is the tool.
    programs: &'static [&'static str],
    /// The folder under the home folder that it makes, for a tool that is here without a command too (an editor's extension).
    folder: Option<&'static str>,
}

const fn tool(name: &'static str, title: &'static str, what: &'static str, programs: &'static [&'static str], folder: Option<&'static str>) -> Tool {
    Tool { name, title, what, programs, folder }
}

pub const TOOLS: &[Tool] = &[
    tool("openai", "OpenAI SDKs", "LangChain's ChatOpenAI, and any program with an OpenAI base URL", &[], None),
    tool("anthropic", "Claude Code", "a coding agent; the Anthropic SDKs take the same lines", &["claude"], None),
    tool("ollama", "Programs for Ollama", "the ollama libraries, LangChain's ChatOllama", &[], None),
    tool("open-webui", "Open WebUI", "a chat page, in a container", &[], None),
    tool("continue", "Continue", "chat and autocomplete in VS Code and JetBrains", &["cn"], Some(".continue")),
    tool("opencode", "OpenCode", "a coding agent (glyd code opens it with nothing to set up)", &["opencode"], None),
    tool("codex", "Codex CLI", "a coding agent (the Responses API)", &["codex"], Some(".codex")),
    tool("qwen-code", "Qwen Code", "a coding agent", &["qwen"], None),
    tool("kilo", "Kilo Code", "a coding agent, its command line", &["kilo"], None),
    tool("cline", "Cline", "a coding agent, its command line", &["cline"], None),
    tool("goose", "Goose", "an agent", &["goose"], None),
    tool("pi", "Pi", "a coding agent", &["pi"], None),
    tool("hermes", "Hermes Agent", "an agent", &["hermes"], None),
    tool("aider", "aider", "a coding agent that edits the files you name", &["aider"], None),
    tool("curl", "curl", "a request by hand", &["curl"], None),
];

/// Where this account's programs and settings are (a test's stand in for them).
pub struct Around {
    pub home: PathBuf,
    /// The folders its commands are looked for in.
    pub dirs: Vec<PathBuf>,
}

impl Around {
    pub fn here() -> Around {
        let home = PathBuf::from(crate::os::home());
        let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
        // (a service that starts at login is given a short PATH, without the folders that a person's shell adds)
        dirs.extend(usual(&home));
        dirs.retain(|d| d.is_absolute());
        Around { home, dirs }
    }

    /// The path of the first of `programs` that is here.
    fn command(&self, programs: &[&str]) -> Option<PathBuf> {
        let ends: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat"] } else { &[""] };
        let all = self.dirs.iter().flat_map(|d| programs.iter().flat_map(move |p| ends.iter().map(move |e| d.join(format!("{p}{e}")))));
        all.into_iter().find(|p| runs(p))
    }

    /// Where `t` is. None: it is not found.
    fn place(&self, t: &Tool) -> Option<PathBuf> {
        let folder = || {
            let dir = self.home.join(t.folder?);
            // (a folder that has nothing but what `--write` made is no sign of the tool)
            let own = files::path_of(t.name, &self.home)?.file_name()?.to_string_lossy().into_owned();
            let more = std::fs::read_dir(&dir).ok()?.flatten().any(|e| !e.file_name().to_string_lossy().starts_with(&own));
            more.then_some(dir)
        };
        self.command(t.programs).or_else(folder)
    }
}

/// The folders that the installers of these tools put their commands in.
fn usual(home: &Path) -> Vec<PathBuf> {
    let mut all: Vec<PathBuf> = [
        ".local/bin",
        ".npm-global/bin",
        ".bun/bin",
        ".cargo/bin",
        ".volta/bin",
        ".yarn/bin",
        ".opencode/bin",
        ".claude/local",
        ".local/share/pnpm",
        "Library/pnpm",
        "AppData/Roaming/npm",
        "AppData/Local/pnpm",
        "scoop/shims",
    ]
    .iter()
    .map(|d| d.split('/').fold(home.to_path_buf(), |p, w| p.join(w)))
    .collect();
    if cfg!(unix) {
        all.extend(["/usr/local/bin", "/opt/homebrew/bin", "/usr/bin"].map(PathBuf::from));
    }
    // (nvm has a folder for each version of Node)
    let node = home.join(".nvm").join("versions").join("node");
    all.extend(std::fs::read_dir(node).into_iter().flatten().flatten().map(|e| e.path().join("bin")));
    all
}

/// Whether `p` is a file that this account can start.
fn runs(p: &Path) -> bool {
    let Ok(m) = std::fs::metadata(p) else { return false };
    #[cfg(unix)]
    let may = std::os::unix::fs::PermissionsExt::mode(&m.permissions()) & 0o111 != 0;
    #[cfg(not(unix))]
    let may = true;
    m.is_file() && may
}

/// A model that a server has, and its context where that is known: a model that the background service has not loaded has none yet.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub window: Option<usize>,
    pub loaded: bool,
}

/// A Glyd server that answers on this computer.
#[derive(Clone, Debug, PartialEq)]
pub struct There {
    /// Its address, and the model that a tool is given where nobody names one.
    pub found: Found,
    /// It asks for a key, and took the one that is set here.
    pub keyed: bool,
    /// The background service, which has several models, and not a `glyd serve`.
    pub service: bool,
    pub models: Vec<Model>,
}

impl There {
    /// The server with `name` as its model. None: it has no such model. (A model has several names: its short one, its repo's, that of a ready-made download of it. The server takes each, and
    /// `config::ident` says which of them are one.)
    pub fn with(&self, name: &str) -> Option<Found> {
        self.with_by(name, &crate::config::ident)
    }

    fn with_by(&self, name: &str, ident: crate::config::Ident) -> Option<Found> {
        let same = || self.models.iter().find(|m| ident(&m.name) == ident(name));
        let m = self.models.iter().find(|m| m.name == name).or_else(same)?;
        Some(Found { model: name.to_string(), window: m.window, ..self.found.clone() })
    }

    /// Asks the background service for the context of each model that is loaded: its list has none. (Of a model that is not loaded it is not asked: it would load it.)
    pub(super) fn ask_windows(&mut self, key: Option<&str>, tls: Option<(&str, &TlsClient)>) {
        let s = check::Server { f: &self.found, key: key.filter(|_| self.keyed), tls: tls.map(|t| t.1) };
        let known: Vec<Option<usize>> = self.models.iter().map(|m| if m.loaded && self.service { s.window(&m.name) } else { m.window }).collect();
        self.models.iter_mut().zip(known).for_each(|(m, w)| m.window = w);
        self.found.window = self.models.iter().find(|m| m.name == self.found.model).and_then(|m| m.window);
    }
}

/// The Glyd servers on `host`: the one at `port`, or those at the ports that `find` looks at, asked side by side (a port where nothing listens takes two seconds to say so on
/// Windows). In the order of the ports.
pub fn servers(host: &str, port: Option<u16>, key: Option<&str>, tls: Option<(&str, &TlsClient)>) -> Vec<There> {
    let one = |p: u16| {
        let mut t = at_port(host, p, key, tls, &mut Vec::new())?;
        t.ask_windows(key, tls);
        Some(t)
    };
    std::thread::scope(|s| {
        let all: Vec<_> = ports(port).into_iter().map(|p| s.spawn(move || one(p))).collect();
        all.into_iter().filter_map(|t| t.join().ok()?).collect()
    })
}

/// How a tool stands with the servers that run.
#[derive(Clone, Debug, PartialEq)]
pub enum Stands {
    Connected,
    /// Its file names a server, and not as that is now: why.
    Update(String),
    Not,
    /// It keeps no file that says it: a library, a container, a tool that reads the shell's variables.
    Untold,
}

/// How `tool` stands, whose file has `old`, and the server and the model that its file names, where they are there.
pub fn stands(tool: &str, old: &str, servers: &[There]) -> (Stands, Option<(There, Found)>) {
    let update = |why: String| Stands::Update(why);
    let Some(Entry { base, model, window }) = files::entry(tool, old) else {
        // (lines that the person put in by hand, under a name of their own)
        let by_hand = servers.iter().find_map(|s| {
            let named = s.models.iter().filter(|m| old.contains(m.name.as_str())).max_by_key(|m| m.name.len())?;
            old.contains(&s.found.base()).then(|| Some((s.clone(), s.with(&named.name)?)))?
        });
        return (if by_hand.is_some() { Stands::Connected } else { Stands::Not }, by_hand);
    };
    let Some(s) = servers.iter().find(|s| s.found.base() == base) else {
        return (update(format!("it's set up for {base}, and Glyd isn't running there")), None);
    };
    let Some(f) = s.with(&model) else { return (update(format!("it's set up for {model}, which this Glyd doesn't have")), None) };
    let at = Some((s.clone(), f.clone()));
    if let (Some(has), Some(is)) = (window, f.window) {
        if has != is {
            return (update(format!("it's set up for a chat length of {} tokens, and this model has {}", grouped(has), grouped(is))), at);
        }
    }
    let bare = |s: &str| s.split_whitespace().collect::<String>();
    // (where the server does not say the context, the one in the file stands)
    let as_known = Found { window: f.window.or(window), ..f };
    let now = match files::text_of(tool, old, &as_known, s.keyed) {
        Ok((text, _)) if bare(&text) != bare(old) => match (s.keyed, old.contains(files::KEY)) {
            (true, false) => update("Glyd asks for a key now, and it doesn't have one".into()),
            (false, true) => update("it's set up with a key, and Glyd doesn't ask for one anymore".into()),
            _ => update("its settings are from another version of Glyd".into()),
        },
        _ => Stands::Connected,
    };
    (now, at)
}

/// A tool as it is here.
#[derive(Debug)]
pub struct Look {
    pub tool: &'static Tool,
    /// Where it is on this computer. None: it was not found, or cannot be (`told`).
    pub at: Option<String>,
    /// Whether it can be told that it is not here: not of a library or a container.
    pub told: bool,
    pub stands: Stands,
    /// The address and the model it is connected to.
    pub to: Option<(String, String)>,
    /// Its file, where Glyd writes one for it.
    pub file: Option<String>,
    /// The lines that connecting changes in the file, each with `+` or `-` before it.
    pub change: String,
    /// What starts it on Glyd's model.
    pub start: Option<String>,
    /// The lines for the person to put where they belong, for a tool whose file Glyd does not write, and why that is so where it has one.
    pub lines: Option<String>,
    pub why: Option<String>,
    /// What else is to be known of the server and this tool.
    pub note: Option<String>,
}

impl Look {
    /// The place in the list: those that are here first, the connected ones on top; then what cannot be told, then what is not here.
    fn rank(&self) -> u8 {
        match (&self.at, self.told, &self.stands) {
            (Some(_), _, Stands::Connected) => 0,
            (Some(_), _, Stands::Update(_)) => 1,
            (Some(_), ..) => 2,
            (None, false, _) => 3,
            (None, true, _) => 4,
        }
    }

    pub fn json(&self) -> Value {
        let (stands, stale) = match &self.stands {
            Stands::Connected => ("connected", None),
            Stands::Update(why) => ("update", Some(why)),
            Stands::Not => ("not connected", None),
            Stands::Untold => ("unknown", None),
        };
        let here = if self.at.is_some() { Some(true) } else { self.told.then_some(false) };
        json!({
            "name": self.tool.name, "title": self.tool.title, "what": self.tool.what, "here": here, "at": self.at, "stands": stands, "stale": stale,
            "server": self.to.as_ref().map(|t| &t.0), "model": self.to.as_ref().map(|t| &t.1), "file": self.file, "change": self.change.lines().collect::<Vec<_>>(),
            "start": self.start, "lines": self.lines, "why": self.why, "note": self.note,
        })
    }
}

/// `t` as it is here, with the `servers` that run; `to`: the one that it would be connected to, with the model.
pub fn look(a: &Around, t: &'static Tool, servers: &[There], to: Option<(&There, &Found)>) -> Look {
    let at = a.place(t).map(|p| crate::os::tilde_in(&p, &a.home));
    let path = files::path_of(t.name, &a.home);
    let old = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let (stands, is) = if path.is_some() { stands(t.name, &old, servers) } else { (Stands::Untold, None) };
    // (one that needs an update stays with its server and its model, where these are there)
    let goal = is.clone().or_else(|| to.map(|(s, f)| (s.clone(), f.clone())));
    let mut l = Look {
        tool: t,
        at,
        told: !t.programs.is_empty(),
        to: is.map(|(s, f)| (s.found.base(), f.model)),
        stands,
        file: path.as_ref().map(|p| crate::os::tilde_in(p, &a.home)),
        change: String::new(),
        start: None,
        lines: None,
        why: None,
        note: None,
    };
    let Some((s, f)) = goal else { return l };
    l.note = short_window(t.name, &f);
    let by_hand = || super::settings(t.name, &f, s.keyed, cfg!(target_os = "linux"));
    match files::plan(t.name, &f, s.keyed, &a.home) {
        Ok(p) => {
            l.start = Some(p.start);
            if l.stands != Stands::Connected {
                l.change = files::change(&old, &p.text);
            }
        }
        Err(why) => (l.lines, l.why) = (by_hand(), path.map(|_| why)),
    }
    l
}

/// Every tool, in the order a person is shown them.
pub fn all(a: &Around, servers: &[There], to: Option<(&There, &Found)>) -> Vec<Look> {
    let mut all: Vec<Look> = TOOLS.iter().map(|t| look(a, t, servers, to)).collect();
    all.sort_by_key(Look::rank);
    all
}

/// The servers as `--json` and a screen have them.
pub fn servers_json(servers: &[There]) -> Value {
    let model = |m: &Model| json!({"name": m.name, "context": m.window, "loaded": m.loaded});
    let one = |s: &There| json!({"address": s.found.base(), "service": s.service, "key": s.keyed, "model": s.found.model, "models": s.models.iter().map(model).collect::<Vec<_>>()});
    servers.iter().map(one).collect()
}

/// `glyd connect` with no tool named: how each stands. As data: `only` the tool with that name, where one is given.
pub fn say(a: &Around, servers: &[There], only: Option<&str>, as_json: bool) -> i32 {
    let to = servers.first();
    let mut looks = all(a, servers, to.map(|s| (s, &s.found)));
    looks.retain(|l| only.is_none_or(|n| n == l.tool.name));
    if as_json {
        let tools: Vec<Value> = looks.iter().map(Look::json).collect();
        println!("{:#}", json!({"object": "glyd.connect", "servers": servers_json(servers), "tools": tools}));
        return 0;
    }
    print!("{}", text(&looks, servers));
    0
}

/// What `say` prints.
fn text(looks: &[Look], servers: &[There]) -> String {
    let mut out = String::new();
    for s in servers {
        let which = if s.service { "the background service" } else { "glyd serve" };
        out += &format!("{} ({which}): {}\n", s.found.base(), s.found.named());
    }
    if servers.is_empty() {
        out += "No Glyd server answers on this computer. Start one: glyd serve MODEL, or glyd service install for one that is always there.\n";
    }
    let line = |l: &Look| {
        let how = match (&l.stands, &l.to) {
            (Stands::Connected, Some((base, model))) => format!("connected to {model} at {base}"),
            (Stands::Connected, None) => "connected".into(),
            (Stands::Update(why), _) => format!("needs an update: {why}"),
            (Stands::Not, _) => "not connected".into(),
            (Stands::Untold, _) => "set up by hand".into(),
        };
        format!("  {:<11} {:<14} {how}\n", l.tool.name, l.tool.title)
    };
    let of = |ranks: std::ops::RangeInclusive<u8>| looks.iter().filter(move |l| ranks.contains(&l.rank()));
    if of(0..=2).next().is_some() {
        out += "\nOn this computer:\n";
        of(0..=2).for_each(|l| out += &line(l));
    }
    out += "\nWhere you use them:\n";
    of(3..=3).for_each(|l| out += &format!("  {:<11} {}: {}\n", l.tool.name, l.tool.title, l.tool.what));
    if of(4..=4).next().is_some() {
        out += "\nNot installed: ";
        out += &of(4..=4).map(|l| l.tool.name).collect::<Vec<_>>().join(", ");
        out += "\n";
    }
    out + "\nglyd connect TOOL prints the lines for one, --write puts them into its file, --check asks whether it will work.\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A home folder of this test's own with `commands` in its `bin`, gone with it.
    struct Home(Around);
    impl Home {
        fn new(commands: &[&str]) -> Home {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let home = std::env::temp_dir().join(format!("glyd-connect-tools-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
            let bin = home.join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            for c in commands {
                let p = bin.join(format!("{c}{}", std::env::consts::EXE_SUFFIX));
                std::fs::write(&p, "").unwrap();
                #[cfg(unix)]
                std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            }
            Home(Around { home, dirs: vec![bin] })
        }

        fn put(&self, tool: &str, f: &Found, key: bool) {
            files::write(&files::plan(tool, f, key, &self.0.home).unwrap(), tool, &self.0.home.join("state")).unwrap();
        }
    }
    impl Drop for Home {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.home);
        }
    }

    fn there(port: u16, models: &[(&str, Option<usize>)]) -> There {
        let models: Vec<Model> = models.iter().map(|(n, w)| Model { name: n.to_string(), window: *w, loaded: w.is_some() }).collect();
        let found = Found { host: "127.0.0.1".into(), port, tls_ca: None, model: models[0].name.clone(), window: models[0].window };
        There { found, keyed: false, service: true, models }
    }

    fn tool_of(name: &str) -> &'static Tool {
        TOOLS.iter().find(|t| t.name == name).unwrap()
    }

    /// The tools whose file is under the home folder whatever the environment of the test says.
    const PLAIN: &[&str] = &["qwen-code", "continue"];

    /// What `--write` puts into each tool's file is read back out of it: the address, the model and the context.
    #[test]
    fn what_is_written_is_read_back() {
        let s = there(8001, &[("org/m:wren", Some(65_536))]);
        for tool in files::WRITES {
            let (t, _) = files::text_of(tool, "", &s.found, false).unwrap();
            let e = files::entry(tool, &t).unwrap_or_else(|| panic!("{tool}: {t}"));
            assert_eq!((e.base.as_str(), e.model.as_str()), ("http://127.0.0.1:8001", "org/m:wren"), "{tool}");
            // (Continue's file has no place for the context)
            assert_eq!(e.window, (*tool != "continue").then_some(65_536), "{tool}");
            assert_eq!(stands(tool, &t, std::slice::from_ref(&s)).0, Stands::Connected, "{tool}");
        }
    }

    /// A file that names a server as it was: gone, with another model, another context, or a key that it asks for since. Each is said, and is no longer "connected".
    #[test]
    fn a_file_that_is_behind_says_why() {
        let s = there(8001, &[("org/m", Some(65_536)), ("org/other", None)]);
        let (t, _) = files::text_of("pi", "", &s.found, false).unwrap();
        let why = |servers: &[There]| match stands("pi", &t, servers).0 {
            Stands::Update(why) => why,
            other => panic!("{other:?}"),
        };
        assert!(why(&[]).contains("http://127.0.0.1:8001, and Glyd isn't running there"));
        assert!(why(&[there(8002, &[("org/m", Some(65_536))])]).contains("isn't running there"));
        assert!(why(&[there(8001, &[("org/other", Some(65_536))])]).contains("org/m, which this Glyd doesn't have"));
        for (now, said) in [(32_768, "32,768"), (131_072, "131,072")] {
            assert!(why(&[there(8001, &[("org/m", Some(now))])]).ends_with(&format!("65,536 tokens, and this model has {said}")));
        }
        assert!(why(&[There { keyed: true, ..s.clone() }]).contains("asks for a key now"));
        // a model that is not loaded has no context to be behind of, and the server may have several
        assert_eq!(stands("pi", &t, &[there(8001, &[("org/other", None), ("org/m", None)])]).0, Stands::Connected);
        assert_eq!(stands("pi", &t, &[there(8000, &[("a/b", Some(8192))]), s]).1.unwrap().1.port, 8001);
    }

    /// Lines that a person wrote under a name of their own count as theirs do: the server's address and a model of it are in the file.
    /// A model by another of its names is the same one, and stays under the name that the tool has; at another level it is another model.
    #[test]
    fn a_model_is_known_by_each_of_its_names() {
        let s = there(8001, &[("short:7b:wren", Some(65_536)), ("org/m", None)]);
        let ident = |name: &str| match name {
            "short:7b:wren" | "glyd/Long-7B-wren" | "org/Long-7B:wren" => ("org/Long-7B".to_string(), Some("wren".to_string())),
            "org/Long-7B:kestrel" => ("org/Long-7B".to_string(), Some("kestrel".to_string())),
            other => (other.to_string(), None),
        };
        let of = |name: &str| s.with_by(name, &ident).map(|f| (f.model, f.window));
        for name in ["short:7b:wren", "glyd/Long-7B-wren", "org/Long-7B:wren"] {
            assert_eq!(of(name), Some((name.to_string(), Some(65_536))));
        }
        assert_eq!((of("org/Long-7B:kestrel"), of("org/other"), of("org/m")), (None, None, Some(("org/m".to_string(), None))));
    }

    #[test]
    fn lines_put_in_by_hand_are_seen() {
        let s = there(8001, &[("org/m", Some(65_536))]);
        let own = "models:\n  - name: mine\n    provider: openai\n    model: org/m\n    apiBase: http://127.0.0.1:8001/v1\n";
        assert_eq!(stands("continue", own, std::slice::from_ref(&s)).0, Stands::Connected);
        assert_eq!(stands("continue", &own.replace("8001", "9001"), std::slice::from_ref(&s)).0, Stands::Not);
        assert_eq!(stands("pi", "{\"providers\": {\"glyd\": 3}}", &[s]).0, Stands::Not);
    }

    /// The tools that are here come first, the connected ones on top, and those that are not here last; a folder with nothing but Glyd's file in it is no tool.
    #[test]
    fn the_tools_that_are_here_come_first() {
        let h = Home::new(&["aider", "qwen", "claude", "cn"]);
        let s = there(8001, &[("org/m", Some(65_536))]);
        h.put("qwen-code", &s.found, false);
        h.put("continue", &Found { port: 9, ..s.found.clone() }, false);
        let servers = [s];
        let looks = all(&h.0, &servers, Some((&servers[0], &servers[0].found)));
        assert_eq!(looks.len(), TOOLS.len());
        let names: Vec<&str> = looks.iter().map(|l| l.tool.name).collect();
        assert_eq!(names[..4], ["qwen-code", "continue", "anthropic", "aider"], "{names:?}");
        assert_eq!(names[4..7], ["openai", "ollama", "open-webui"]);
        let of = |n: &str| looks.iter().find(|l| l.tool.name == n).unwrap().json();
        let q = of("qwen-code");
        assert_eq!((&q["here"], &q["stands"], &q["model"], &q["change"]), (&json!(true), &json!("connected"), &json!("org/m"), &json!([])));
        assert!(q["at"].as_str().unwrap().trim_end_matches(".exe").ends_with("qwen") && q["file"].as_str().unwrap().starts_with('~'), "{q}");
        let c = of("continue");
        assert_eq!(c["stands"], "update");
        assert_eq!(c["change"].as_array().unwrap().iter().filter(|l| l.as_str().unwrap().contains("apiBase")).count(), 4, "{c}");
        let a = of("anthropic");
        assert_eq!((&a["here"], &a["stands"], &a["file"]), (&json!(true), &json!("unknown"), &Value::Null));
        assert!(a["lines"].as_str().unwrap().contains("ANTHROPIC_BASE_URL=http://127.0.0.1:8001\n"));
        assert_eq!((&of("openai")["here"], &of("kilo")["here"]), (&Value::Null, &json!(false)));
        // the terminal says the same
        let t = text(&looks, &servers);
        let at = |w: &str| t.find(w).unwrap_or_else(|| panic!("{w}: {t}"));
        assert!(at("connected to org/m at http://127.0.0.1:8001") < at("needs an update: it's set up for http://127.0.0.1:9,"));
        assert!(
            at("set up by hand") < at("Where you use them") && at("Where you use them") < at("Not installed: ") && at("Not installed: ") < at("kilo"),
            "{t}"
        );
        // and with no server nothing is changed, and what was set up is behind
        let none = all(&h.0, &[], None);
        assert!(none.iter().all(|l| l.change.is_empty() && l.stands != Stands::Connected));
        assert!(text(&none, &[]).starts_with("No Glyd server answers"));
        // (the folder of Continue, which only `--write` made)
        let h = Home::new(&[]);
        h.put("continue", &servers[0].found, false);
        assert!(look(&h.0, tool_of("continue"), &servers, None).at.is_none());
        std::fs::write(h.0.home.join(".continue").join("index.db"), "").unwrap();
        assert!(look(&h.0, tool_of("continue"), &servers, None).at.is_some());
    }

    /// The change that is shown is the one that is made, a person's own lines are none of it, and once it is made there is nothing left to change.
    #[test]
    fn the_change_shown_is_the_change_made() {
        let s = there(8001, &[("org/m", Some(65_536))]);
        for tool in PLAIN.iter().filter(|t| **t != "continue") {
            let h = Home::new(&[]);
            let path = files::path_of(tool, &h.0.home).unwrap();
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let old = "// mine\n{\n  \"theme\": \"dark\", // kept\n}\n";
            std::fs::write(&path, old).unwrap();
            let l = look(&h.0, tool_of(tool), std::slice::from_ref(&s), Some((&s, &s.found)));
            assert!(l.stands == Stands::Not && l.change.lines().all(|l| l.starts_with("+ ")) && !l.change.contains("theme"), "{}", l.change);
            h.put(tool, &s.found, false);
            assert_eq!(files::change(old, &std::fs::read_to_string(&path).unwrap()), l.change);
            let l = look(&h.0, tool_of(tool), std::slice::from_ref(&s), Some((&s, &s.found)));
            assert_eq!((l.stands, l.change.as_str()), (Stands::Connected, ""));
        }
        // a YAML file of the person's own is theirs to change: the lines, and why
        let h = Home::new(&[]);
        std::fs::create_dir_all(h.0.home.join(".continue")).unwrap();
        std::fs::write(h.0.home.join(".continue").join("config.yaml"), "models: []\n").unwrap();
        let l = look(&h.0, tool_of("continue"), std::slice::from_ref(&s), Some((&s, &s.found)));
        assert!(l.change.is_empty() && l.lines.unwrap().contains("apiBase: http://127.0.0.1:8001/v1") && l.why.unwrap().contains("YAML"));
    }

    /// Every server that answers is found, each with its models.
    #[test]
    fn every_server_is_found() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = crate::server::listen("127.0.0.1:0", "org/m", 4096, None, true, tx).unwrap();
        let all = servers("127.0.0.1", Some(addr.port()), None, None);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].models, [Model { name: "org/m".into(), window: Some(4096), loaded: true }]);
        assert!(!all[0].service && !all[0].keyed && all[0].found.window == Some(4096));
        assert_eq!(servers_json(&all)[0]["models"][0], json!({"name": "org/m", "context": 4096, "loaded": true}));
    }
}
