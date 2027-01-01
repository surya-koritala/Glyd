//! The config file of `glyd serve` and `glyd service` (docs/config.md), and the one order a setting is read in: a flag, then the flag's environment variable, then
//! the file (a model's section, then `[global]`), then the default. The keys, the variables' names and what each holds come from the table of flags
//! (src/cmdtable.rs): a key is a flag's name with `_` for `-`, a variable `GLYD_` and the name in capitals. `resolve` gives the commands their arguments with what the
//! environment and the file set written in as flags, so that a setting is read by the same code wherever it came from, and keeps where each came from for
//! `glyd config show`.

use crate::args::Args;
use crate::cmdtable::{self, Flag, Kind, Scope};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// What the file gives a flag: its value as the flag takes it (a switch that is on: empty), or None for a switch the file turns off.
pub type Val = Option<String>;

/// A model's section: `[model."NAME"]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Section {
    pub name: String,
    pub set: Vec<(&'static str, Val)>,
    /// The level the model is served at where its name gives none.
    pub level: Option<String>,
    /// The service keeps the model loaded.
    pub pin: Option<bool>,
    /// The service loads the model when it starts (llama.cpp's preset key `load-on-startup`).
    pub load_on_startup: Option<bool>,
    /// The servers of the model the service runs (`replicas`; 1 to `service::MAX_REPLICAS`).
    pub replicas: Option<usize>,
    /// `[global]`'s `update_check`: whether `glyd run` and `glyd serve` look for a newer release when they start (src/update_check.rs).
    pub update_check: Option<bool>,
    /// `[global]`'s `default_model`: the model of a request to the service that names none.
    pub default_model: Option<String>,
    /// `[global]`'s `model_folders`: folders of the person's own that models are looked for in (src/others.rs).
    pub model_folders: Vec<PathBuf>,
}

/// The file, read: where it was, `[global]`'s flags and the models' sections in the order they are written.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct File {
    pub path: Option<PathBuf>,
    pub global: Vec<(&'static str, Val)>,
    /// `[global]`'s `update_check`, `default_model` and `model_folders` (keys that are no flag's).
    pub update_check: Option<bool>,
    pub default_model: Option<String>,
    pub model_folders: Vec<PathBuf>,
    pub models: Vec<Section>,
    /// `[mcp]`: the tool servers whose tools the server runs for the model (src/mcp.rs). None: the file has no such section.
    pub mcp: Option<crate::mcp::Cfg>,
}

/// A model's name as two names of one model compare: what it stands for (a short name's Hub id) and the level it names.
pub type Ident<'a> = &'a dyn Fn(&str) -> (String, Option<String>);

/// `Ident` by the model manifest: a short name is its Hub repo, any other name itself; the level is the name's tag. A ready-made download (`glyd/NAME-wren`) is its release at its
/// level, as the short name is that loads it. Whoever asks whose a model's own settings are asks this.
pub fn ident(name: &str) -> (String, Option<String>) {
    static MANIFEST: OnceLock<crate::models::Manifest> = OnceLock::new();
    ident_in(name, MANIFEST.get_or_init(crate::models::Manifest::load), &crate::hub::hub_cache())
}

/// `ident` by `manifest`, with the Hub's cache `cache`.
pub fn ident_in(name: &str, manifest: &crate::models::Manifest, cache: &Path) -> (String, Option<String>) {
    let (repo, level) = match crate::models::resolve(name, manifest) {
        Ok(Some(r)) => (r.repo, r.level),
        _ => {
            let (rest, tag) = crate::levels::split_tag(name);
            (rest.to_string(), tag)
        }
    };
    match crate::models::release_of(&repo, manifest, cache) {
        Some((release, own)) if level.as_ref().is_none_or(|l| *l == own) => (release, Some(own)),
        _ => (repo, level),
    }
}

/// Where the file is looked for where no `--config` names one: `glyd/config.toml` in XDG_CONFIG_HOME, else in ~/.config; on Windows, in %APPDATA%.
pub fn default_path() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base =
        var("XDG_CONFIG_HOME").or_else(|| if cfg!(windows) { var("APPDATA") } else { None }).unwrap_or_else(|| Path::new(&crate::os::home()).join(".config"));
    base.join("glyd").join("config.toml")
}

/// A TOML value as JSON text (a table's keys in their order).
fn to_json(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => serde_json::Value::from(s.as_str()).to_string(),
        toml::Value::Integer(i) => i.to_string(),
        toml::Value::Float(f) if f.is_finite() => f.to_string(),
        toml::Value::Float(_) => "null".to_string(),
        toml::Value::Boolean(b) => b.to_string(),
        toml::Value::Datetime(d) => serde_json::Value::from(d.to_string()).to_string(),
        toml::Value::Array(a) => format!("[{}]", a.iter().map(to_json).collect::<Vec<_>>().join(",")),
        toml::Value::Table(t) => {
            format!("{{{}}}", t.iter().map(|(k, x)| format!("{}:{}", serde_json::Value::from(k.as_str()), to_json(x))).collect::<Vec<_>>().join(","))
        }
    }
}

/// The value of a key of kind `kind` as its flag takes it; Err: what the key holds, in words.
fn value_of(kind: Kind, v: &toml::Value, dir: &Path) -> Result<Val, &'static str> {
    use toml::Value as V;
    Ok(match (kind, v) {
        (Kind::Switch, V::Boolean(b)) => b.then(String::new),
        (Kind::Switch, _) => return Err("true or false"),
        (Kind::Integer, V::Integer(i)) => Some(i.to_string()),
        (Kind::Integer, _) => return Err("an integer"),
        (Kind::Number, V::Integer(i)) => Some(i.to_string()),
        (Kind::Number, V::Float(f)) if f.is_finite() => Some(f.to_string()),
        (Kind::Number, _) => return Err("a number"),
        (Kind::Object, V::Table(_)) => Some(to_json(v)),
        (Kind::Object, V::String(s)) => Some(s.clone()),
        (Kind::Object, _) => return Err("a table, or its JSON as a string"),
        (Kind::List, V::String(s)) => Some(s.clone()),
        (Kind::List, V::Array(a)) => {
            let items: Option<Vec<String>> = a
                .iter()
                .map(|x| match x {
                    V::String(s) => Some(s.clone()),
                    V::Integer(i) => Some(i.to_string()),
                    _ => None,
                })
                .collect();
            Some(items.ok_or("a string, or a list of strings or integers")?.join(","))
        }
        (Kind::List, _) => return Err("a string, or a list of strings or integers"),
        (Kind::Time, V::String(s)) => Some(s.clone()),
        (Kind::Time, V::Integer(i)) if *i >= 0 => Some(format!("{i}s")),
        (Kind::Time, _) => return Err("a time as a string (\"5m\", \"never\"), or a number of seconds"),
        // (a path that is not absolute is from the file's own directory: the service does not start in the directory the file was written in)
        (Kind::File, V::String(s)) => Some(if Path::new(s).is_absolute() { s.clone() } else { dir.join(s).to_string_lossy().into_owned() }),
        (Kind::Text, V::String(s)) => Some(s.clone()),
        (Kind::File | Kind::Text, _) => return Err("a string"),
    })
}

/// The folders `v` names: a string with commas between them, or a list; `~` is the home folder, and a path that is not absolute is from the file's own directory.
fn folders_of(v: &toml::Value, dir: &Path) -> Option<Vec<PathBuf>> {
    let of: Vec<&str> = match v {
        toml::Value::String(s) => s.split(',').collect(),
        toml::Value::Array(a) => a.iter().map(|x| x.as_str()).collect::<Option<_>>()?,
        _ => return None,
    };
    let path = |s: &str| match s.strip_prefix('~').filter(|r| r.is_empty() || r.starts_with(['/', '\\'])) {
        Some(rest) => Path::new(&crate::os::home()).join(rest.trim_start_matches(['/', '\\'])),
        None => dir.join(s),
    };
    let of: Vec<PathBuf> = of.into_iter().map(str::trim).filter(|s| !s.is_empty()).map(path).collect();
    (!of.is_empty()).then_some(of)
}

impl File {
    /// The file's text read: Err names the file and what is wrong in it (TOML that does not parse, with its line; a section or a key the file does not have, by its
    /// name; a value of the wrong kind).
    pub fn parse(text: &str, path: &Path) -> Result<File, String> {
        let at = path.display();
        let doc: toml::Table = text.parse().map_err(|e: toml::de::Error| format!("{at}: {}", e.to_string().trim_end()))?;
        let dir = path.parent().unwrap_or(Path::new(""));
        let mut f = File { path: Some(path.to_path_buf()), ..File::default() };
        // one section's keys: the flags of its scope, and for a model's `level` and `pin`
        let read = |section: &str, model: bool, t: &toml::Table, out: &mut Section| -> Result<(), String> {
            for (k, v) in t {
                let wrong = |holds: &str| format!("{at}: {section} {k}: it holds {holds}");
                if let Some(flag) = cmdtable::file_flags(model).find(|x| x.key() == *k) {
                    out.set.push((flag.name, value_of(flag.kind(), v, dir).map_err(wrong)?));
                    continue;
                }
                match (model, k.as_str(), v) {
                    (true, "level", toml::Value::String(l)) if crate::levels::by_name(l).is_some() => out.level = Some(l.to_ascii_lowercase()),
                    (true, "level", _) => return Err(wrong(&format!("one of the levels: {}", crate::levels::names_now().join(", ")))),
                    (true, "pin", toml::Value::Boolean(b)) => out.pin = Some(*b),
                    (true, "pin", _) => return Err(wrong("true or false")),
                    (true, "load_on_startup", toml::Value::Boolean(b)) => out.load_on_startup = Some(*b),
                    (true, "load_on_startup", _) => return Err(wrong("true or false")),
                    (true, "replicas", toml::Value::Integer(n)) if (1..=crate::service::MAX_REPLICAS as i64).contains(n) => out.replicas = Some(*n as usize),
                    (true, "replicas", _) => return Err(wrong(&format!("a whole number from 1 to {}", crate::service::MAX_REPLICAS))),
                    (false, "update_check", toml::Value::Boolean(b)) => out.update_check = Some(*b),
                    (false, "update_check", _) => return Err(wrong("true or false")),
                    (false, "default_model", toml::Value::String(m)) if !m.is_empty() => out.default_model = Some(m.clone()),
                    (false, "default_model", _) => return Err(wrong("a model's name (glyd ls shows them)")),
                    (false, "model_folders", _) => out.model_folders = folders_of(v, dir).ok_or_else(|| wrong("a folder's path, or a list of them"))?,
                    _ => {
                        // (said in the words that help: the same key with a hyphen, or a key that is the server's own and not a model's)
                        let hint = if cmdtable::file_flags(false).any(|x| x.name == *k && x.key() != *k) {
                            format!(" (it is written {})", k.replace('-', "_"))
                        } else if model && (cmdtable::file_flags(false).any(|x| x.key() == *k) || cmdtable::GLOBAL_KEYS.iter().any(|g| g.name == *k)) {
                            " (it is a key of [global] alone)".to_string()
                        } else {
                            String::new()
                        };
                        return Err(format!("{at}: {section} {k}: not a key of the config file{hint}. glyd config schema lists the keys"));
                    }
                }
            }
            Ok(())
        };
        for (k, v) in &doc {
            match (k.as_str(), v) {
                ("global", toml::Value::Table(t)) => {
                    let mut g = Section::default();
                    read("[global]", false, t, &mut g)?;
                    f.global = g.set;
                    f.update_check = g.update_check;
                    f.default_model = g.default_model;
                    f.model_folders = g.model_folders;
                }
                ("model", toml::Value::Table(models)) => {
                    for (name, section) in models {
                        let label = format!("[model.{}]", serde_json::Value::from(name.as_str()));
                        let toml::Value::Table(t) = section else {
                            return Err(format!("{at}: {label}: a model's section is a table of its keys, as [model.\"NAME\"]"));
                        };
                        let mut s = Section { name: name.clone(), ..Section::default() };
                        read(&label, true, t, &mut s)?;
                        f.models.push(s);
                    }
                }
                ("mcp", toml::Value::Table(t)) => f.mcp = Some(crate::mcp::Cfg::parse(t, &at.to_string(), dir)?),
                ("global" | "model" | "mcp", _) => return Err(format!("{at}: {k}: a section, written [{k}]")),
                _ => return Err(format!("{at}: {k}: not a section of the config file, which has [global], [model.\"NAME\"] and [mcp]")),
            }
        }
        Ok(f)
    }

    /// The file `a` and the environment name (`--config FILE`, GLYD_CONFIG; `none`: no file), else the default one where it is there.
    pub fn load(a: &Args, env: &dyn Fn(&str) -> Option<String>) -> Result<File, String> {
        let named = a.flag("config").map(str::to_string).or_else(|| env("GLYD_CONFIG")).filter(|p| !p.is_empty());
        let path = match named.as_deref() {
            Some("none") => return Ok(File::default()),
            Some(p) => PathBuf::from(p),
            None => {
                let p = default_path();
                if !p.is_file() {
                    return Ok(File::default());
                }
                p
            }
        };
        let text = std::fs::read_to_string(&path).map_err(|e| format!("the config file {}: {e}", path.display()))?;
        File::parse(&text, &std::path::absolute(&path).unwrap_or(path))
    }

    /// What the file has for the flag `name`: the model's own section, over `[global]`.
    pub fn value_of(&self, name: &str, model: &str, ident: Ident) -> Option<String> {
        let in_ = |set: &[(&'static str, Val)]| set.iter().rev().find(|(n, _)| *n == name).and_then(|(_, v)| v.clone());
        self.sections_for(model, ident).into_iter().rev().find_map(|s| in_(&s.set)).or_else(|| in_(&self.global))
    }

    /// The sections that are `model`'s, the one that names its level last: a section is a model's where both names stand for the same model (`ident`) and the
    /// section names no level, or the model's. Of two that are at the same level, the later one of the file goes over the earlier. One under a ready-made download's own name, where the model is
    /// asked for by its name (or the other way round), goes under all others: it fills in what they leave out.
    pub fn sections_for(&self, model: &str, ident: Ident) -> Vec<&Section> {
        let (repo, level) = ident(model);
        let ready_made = |name: &str| crate::levels::repo_level(crate::levels::split_tag(name).0).is_some();
        let mut mine: Vec<(&Section, (bool, bool))> = self
            .models
            .iter()
            .filter_map(|s| {
                let (r, l) = ident(&s.name);
                (r == repo && (l.is_none() || l == level)).then_some((s, (ready_made(&s.name) == ready_made(model), l.is_some())))
            })
            .collect();
        mine.sort_by_key(|x| x.1);
        mine.into_iter().map(|x| x.0).collect()
    }

    /// `model` with the level its section gives it, where its name gives none.
    pub fn with_level(&self, model: &str, ident: Ident) -> String {
        if ident(model).1.is_some() {
            return model.to_string();
        }
        match self.sections_for(model, ident).iter().rev().find_map(|s| s.level.as_deref()) {
            Some(l) => format!("{model}:{l}"),
            None => model.to_string(),
        }
    }

    /// What the file gives flag `f` for `model` (its sections, the most particular first, then `[global]`), and the section that does.
    pub fn value(&self, f: &Flag, model: Option<&str>, ident: Ident) -> Option<(Val, String)> {
        if let (Some(m), Scope::Model) = (model, f.scope) {
            for s in self.sections_for(m, ident).into_iter().rev() {
                if let Some((_, v)) = s.set.iter().rev().find(|(n, _)| *n == f.name) {
                    return Some((v.clone(), format!("[model.{}]", serde_json::Value::from(s.name.as_str()))));
                }
            }
        }
        if f.scope == Scope::None {
            return None;
        }
        self.global.iter().rev().find(|(n, _)| *n == f.name).map(|(_, v)| (v.clone(), "[global]".to_string()))
    }

    /// Whether the service keeps `model` once it is loaded (`pin` in its section).
    pub fn pinned(&self, model: &str, ident: Ident) -> bool {
        self.sections_for(model, ident).iter().rev().find_map(|s| s.pin).unwrap_or(false)
    }

    /// The servers of `model` the service runs (`replicas` in its section; 1 where it says none).
    pub fn replicas(&self, model: &str, ident: Ident) -> usize {
        self.sections_for(model, ident).iter().rev().find_map(|s| s.replicas).unwrap_or(1)
    }

    /// The models the service loads when it starts (`load_on_startup` in their sections), by their sections' names, in the file's order.
    pub fn on_startup(&self) -> Vec<String> {
        self.models.iter().filter(|s| s.load_on_startup == Some(true)).map(|s| s.name.clone()).collect()
    }
}

/// Where a setting's value came from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Flag,
    /// The environment variable of this name.
    Env(String),
    /// The config file's section of this label (`[global]`, `[model."NAME"]`).
    File(String),
    Default,
}

/// One setting of a command, merged: its flag, its value (None: nothing sets it, or a switch is off) and where that came from.
#[derive(Clone)]
pub struct Setting {
    pub flag: &'static Flag,
    pub value: Val,
    pub source: Source,
}

/// A command's settings, merged: its arguments with what the environment and the file set written in as flags (and a model's level from its section in its
/// name), the file, and each setting with its source.
#[derive(Clone)]
pub struct Resolved {
    pub args: Args,
    pub file: File,
    pub settings: Vec<Setting>,
}

impl Resolved {
    /// Whether a flag or the environment set `flag` (what the service passes to every model's server over the file's sections).
    pub fn fixed(&self, flag: &str) -> Option<&Setting> {
        self.settings.iter().find(|s| s.flag.name == flag && matches!(s.source, Source::Flag | Source::Env(_)))
    }
}

/// A switch's environment value: on for 1, true, yes, on; off for 0, false, no, off (in any case).
fn switch_of(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// The flags whose environment variable the command reads itself, as it did before the file: shown by `glyd config show`, and not written into the arguments
/// (a key on the command line is what `--api-key` warns of).
const OWN_ENV: &[&str] = &["api-key"];

/// `a` (the words after the program's name: `serve MODEL ...`, `service ...`) merged with the environment `env` and `file`: for each flag the command takes
/// (the table's), the command line's value, else its environment variable's, else the file's (the model's section, then `[global]`), else none. Err: a
/// variable that holds what its flag does not take.
pub fn resolve_with(a: &Args, file: File, env: &dyn Fn(&str) -> Option<String>, ident: Ident) -> Result<Resolved, String> {
    let command = a.pos.first().map_or("", String::as_str);
    let Some(cmd) = cmdtable::cmd(command) else { return Ok(Resolved { args: a.clone(), file, settings: Vec::new() }) };
    let mut out = a.clone();
    // (a model's sections are `glyd serve MODEL`'s; the service reads them for each model it starts)
    let model = (command == "serve").then(|| a.pos.get(1).cloned()).flatten().map(|m| file.with_level(&m, ident));
    if let (Some(m), Some(p)) = (&model, out.pos.get_mut(1)) {
        *p = m.clone();
    }
    let mut settings = Vec::new();
    for f in cmd.shared().filter(|f| !matches!(f.name, "config" | "json")) {
        let switch = f.kind() == Kind::Switch;
        if let Some(name) = std::iter::once(f.name).chain(f.also.iter().copied()).find(|n| a.has(n)) {
            settings.push(Setting { flag: f, value: a.flag(name).map(str::to_string), source: Source::Flag });
            continue;
        }
        // (the service's port has had a variable of its own, which `glyd ps`, `stop` and `run` read too)
        let names = if command == "service" && f.name == "port" { vec![f.env(), "GLYD_SERVICE_PORT".to_string()] } else { vec![f.env()] };
        if let Some((name, v)) = names.into_iter().find_map(|n| env(&n).filter(|v| !v.is_empty()).map(|v| (n, v))) {
            let value = if switch {
                let on = switch_of(&v).ok_or_else(|| format!("{name}={v}: --{} is on for 1, true, yes or on, and off for 0, false, no or off", f.name))?;
                on.then(String::new)
            } else {
                Some(v)
            };
            if let (Some(v), false) = (&value, OWN_ENV.contains(&f.name)) {
                out.flags.push((f.name.to_string(), (!switch).then(|| v.clone())));
            }
            settings.push(Setting { flag: f, value, source: Source::Env(name) });
            continue;
        }
        match file.value(f, model.as_deref(), ident) {
            Some((value, section)) => {
                if let Some(v) = &value {
                    out.flags.push((f.name.to_string(), (!switch).then(|| v.clone())));
                }
                settings.push(Setting { flag: f, value, source: Source::File(section) });
            }
            None => settings.push(Setting { flag: f, value: None, source: Source::Default }),
        }
    }
    Ok(Resolved { args: out, file, settings })
}

static CURRENT: OnceLock<Resolved> = OnceLock::new();

/// The settings this process started with (`resolve`): None before it, and for a command that is neither `serve` nor `service`.
pub fn current() -> Option<&'static Resolved> {
    CURRENT.get()
}

/// Whether the command `a` reads its settings from the environment and the config file as well as its flags (`resolve`): `serve MODEL` and `service` with no
/// word after it. Every other command reads its flags alone: `run`, `fit` and `prepare` take `--host-margin` or `--exact-replies` as a flag, and neither
/// `GLYD_HOST_MARGIN`, `GLYD_EXACT_REPLIES` nor the file's keys reach them (a chat that `run` hands to the running service is served as the service was started).
pub fn read_by(a: &Args) -> bool {
    matches!((a.pos.first().map(String::as_str), a.pos.len()), (Some("serve"), _) | (Some("service"), 1)) && !a.has("help")
}

/// `resolve_with` from this process's environment and the config file `a` names (else the default one), kept for the rest of the process (`current`): the
/// arguments `serve` and `service` read from here on.
pub fn resolve(a: &Args) -> Result<Args, String> {
    let env = |k: &str| std::env::var(k).ok();
    let r = resolve_with(a, File::load(a, &env)?, &env, &ident)?;
    let args = r.args.clone();
    let _ = CURRENT.set(r);
    Ok(args)
}

/// `glyd config show`'s lines: the file read, the command as it would start, and each setting with its value and its source.
pub fn show_text(r: &Resolved) -> String {
    let mut s = match &r.file.path {
        Some(p) => format!("config file: {}\n", p.display()),
        None => format!("config file: none ({} is not there)\n", default_path().display()),
    };
    s.push_str(&format!("glyd {}\n", r.args.pos.join(" ")));
    for x in &r.settings {
        let switch = x.flag.kind() == Kind::Switch;
        let (value, source) = match (&x.source, &x.value) {
            (Source::Default, _) => (if x.flag.default.is_empty() { "(not set)" } else { x.flag.default }.to_string(), "default".to_string()),
            (src, v) => {
                let value = match v {
                    Some(_) if switch => "on".to_string(),
                    Some(v) if x.flag.name == "api-key" => "*".repeat(v.len().min(8)),
                    Some(v) => v.clone(),
                    None => "off".to_string(),
                };
                let source = match src {
                    Source::Flag => "flag".to_string(),
                    Source::Env(n) => format!("environment {n}"),
                    Source::File(sec) => format!("file {sec}"),
                    Source::Default => unreachable!("matched above"),
                };
                (value, source)
            }
        };
        s.push_str(&format!("  {:<22}{:<24}{}{source}\n", x.flag.name, value, if value.len() >= 24 { " " } else { "" }));
    }
    if !r.file.model_folders.is_empty() {
        let of: Vec<String> = r.file.model_folders.iter().map(|p| p.display().to_string()).collect();
        s.push_str(&format!("  {:<22}{} file [global]\n", "model-folders", of.join(", ")));
    }
    for t in r.file.mcp.iter().flat_map(|m| &m.servers) {
        let tools = if t.tools.is_empty() { "no tool allowed".to_string() } else { t.tools.join(", ") };
        s.push_str(&format!("  tool server {:<10}{tools:<24} file [mcp.servers.{}]\n", t.name, t.name));
    }
    s
}

/// `glyd config show --json`'s answer: the file, the command, the model where it has one, and the settings (`name`, `value`, `source`, and the variable or the
/// section that set it).
pub fn show_json(r: &Resolved) -> String {
    let settings: Vec<serde_json::Value> = r
        .settings
        .iter()
        .map(|x| {
            let switch = x.flag.kind() == Kind::Switch;
            let value = match (&x.source, &x.value) {
                (Source::Default, _) => serde_json::Value::Null,
                (_, v) if switch => serde_json::Value::Bool(v.is_some()),
                (_, Some(_)) if x.flag.name == "api-key" => serde_json::Value::from("(set)"),
                (_, v) => v.as_ref().map_or(serde_json::Value::Null, |v| serde_json::Value::from(v.as_str())),
            };
            let (source, from) = match &x.source {
                Source::Flag => ("flag", None),
                Source::Env(n) => ("environment", Some(n.clone())),
                Source::File(sec) => ("file", Some(sec.clone())),
                Source::Default => ("default", None),
            };
            serde_json::json!({"name": x.flag.name, "value": value, "source": source, "from": from, "default": x.flag.default})
        })
        .collect();
    serde_json::json!({
        "file": r.file.path.as_ref().map(|p| p.to_string_lossy()),
        "command": r.args.pos.first(),
        "model": if r.args.pos.first().is_some_and(|c| c == "serve") { r.args.pos.get(1) } else { None },
        "settings": settings,
        "update_check": r.file.update_check.unwrap_or(true),
        "default_model": r.file.default_model,
        "model_folders": r.file.model_folders,
    })
    .to_string()
}

/// The label of a section of the file: a model's own, or `[global]`.
pub fn label(model: Option<&str>) -> String {
    model.map_or("[global]".to_string(), |m| format!("[model.{}]", serde_json::Value::from(m)))
}

/// The table of `model`'s section in `t`, or `[global]`'s, where it is there and is one.
fn section_in<'t>(t: &'t mut toml::Table, model: Option<&str>) -> Option<&'t mut toml::Table> {
    match model {
        None => t.get_mut("global")?.as_table_mut(),
        Some(m) => t.get_mut("model")?.as_table_mut()?.get_mut(m)?.as_table_mut(),
    }
}

/// `text`, a config file's, with `key` of `[global]` (or of the section `[model."NAME"]` of `model`) set to `value` (as TOML: `"10m"`, `true`), or taken out
/// (None). Every other line stays as it is written, the comments with them. Err, in words, where the file as it is does not parse, where `key` or its value is none
/// of the section's, or where the key is written in a form a line's change does not reach (over several lines): the file is then changed by hand.
pub fn with_key(text: &str, model: Option<&str>, key: &str, value: Option<&str>, at: &Path) -> Result<String, String> {
    let section = label(model);
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err(format!("{key} is not a key of {section} (glyd config page lists them); a model's own is set with --model NAME"));
    }
    let parse = |t: &str| t.parse::<toml::Table>().map_err(|e| format!("{}: {}", at.display(), e.message()));
    let mut want = parse(text)?;
    match value {
        Some(v) => {
            let v = parse(&format!("v = {v}")).ok().and_then(|mut t| t.remove("v")).ok_or_else(|| format!("{key}: {v} is not a value"))?;
            let table = |t: &mut toml::Table, k: &str| {
                t.entry(k).or_insert_with(|| toml::Value::Table(toml::Table::new()));
            };
            match model {
                None => table(&mut want, "global"),
                Some(m) => {
                    table(&mut want, "model");
                    if let Some(all) = want.get_mut("model").and_then(toml::Value::as_table_mut) {
                        table(all, m);
                    }
                }
            }
            if let Some(t) = section_in(&mut want, model) {
                t.insert(key.to_string(), v);
            }
        }
        None => {
            if let Some(t) = section_in(&mut want, model) {
                t.remove(key);
            }
        }
    }
    let of_key = |l: &str| l.trim_start().strip_prefix(key).is_some_and(|r| r.trim_start().starts_with('='));
    // (the section's own line, however its name is quoted: alone it is that section with nothing in it)
    let begins = |l: &str| l.trim_start().starts_with('[') && parse(l).is_ok_and(|mut t| section_in(&mut t, model).is_some_and(|s| s.is_empty()));
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let head = lines.iter().position(|l| begins(l));
    let end = head.map(|h| lines[h + 1..].iter().position(|l| l.trim_start().starts_with('[')).map_or(lines.len(), |n| h + 1 + n));
    let there = head.zip(end).and_then(|(h, e)| (h + 1..e).find(|i| of_key(&lines[*i])));
    match (there, value) {
        (Some(i), Some(v)) => {
            // (a comment after the value stays: it begins at the first `#` the text before which is a whole setting)
            let old = &lines[i];
            let note = old.char_indices().filter(|(_, c)| *c == '#').map(|(n, _)| n).find(|n| parse(&old[..*n]).is_ok_and(|t| !t.is_empty()));
            let indent = &old[..old.len() - old.trim_start().len()];
            let new = format!("{indent}{key} = {v}{}", note.map_or(String::new(), |n| format!("  {}", &old[n..])));
            lines[i] = new;
        }
        (Some(i), None) => {
            lines.remove(i);
        }
        (None, None) => {}
        (None, Some(v)) => match head.zip(end) {
            // (after the section's last line that says something; a comment right above the next section is that one's)
            Some((h, e)) => {
                let own = match e < lines.len() {
                    true => (h + 1..e).rev().find(|i| !lines[*i].trim_start().starts_with('#')).unwrap_or(h) + 1,
                    false => e,
                };
                let last = (h..own).rev().find(|i| !lines[*i].trim().is_empty()).unwrap_or(h);
                lines.insert(last + 1, format!("{key} = {v}"));
            }
            None => {
                if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.extend([section.clone(), format!("{key} = {v}")]);
            }
        },
    }
    let new = lines.join("\n") + if lines.is_empty() { "" } else { "\n" };
    let same = |t: &toml::Table| {
        // (a [global] with nothing in it is none)
        let mut t = t.clone();
        if t.get("global").and_then(toml::Value::as_table).is_some_and(toml::Table::is_empty) {
            t.remove("global");
        }
        t
    };
    if !parse(&new).is_ok_and(|got| same(&got) == same(&want)) {
        return Err(format!("{}: {key} is written there in a form this does not change: edit the file", at.display()));
    }
    File::parse(&new, at)?;
    Ok(new)
}

/// `value` as `glyd config set` is given it, as TOML: what is a value there as it stands (`true`, `10`, `"5m"`, a list) or, where the key does not take it so, a
/// string of it; a switch takes on and off too.
fn toml_of(key: &str, value: &str) -> Vec<String> {
    let switch = cmdtable::file_flags(false).any(|f| f.key() == key && f.kind() == Kind::Switch)
        || cmdtable::GLOBAL_KEYS.iter().chain(cmdtable::MODEL_KEYS).any(|k| k.name == key && k.kind == Kind::Switch);
    if let (true, Some(on)) = (switch, switch_of(value)) {
        return vec![on.to_string()];
    }
    // (a JSON string is a TOML basic string)
    let quoted = serde_json::Value::from(value).to_string();
    match format!("v = {value}").parse::<toml::Table>() {
        Ok(_) => vec![value.to_string(), quoted],
        Err(_) => vec![quoted],
    }
}

/// Whose word a change of the config file is made on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    /// A person's, who was shown the change and said yes to it at a terminal: the file is known as theirs with it (src/own_settings.rs).
    Person,
    /// A command's: it is written as asked, and `glyd code` shows it to the person once.
    Asked,
}

/// The file at `path` with a key changed (`changed`), not written yet.
pub struct Changed {
    path: PathBuf,
    /// The file as it is, and as it is to be.
    old: String,
    new: String,
    /// The new text, read.
    pub file: File,
}

/// `key` of `[global]`, or of `model`'s own section, in the config file at `path` set to `value`, or taken out (None).
pub fn changed(path: &Path, model: Option<&str>, key: &str, value: Option<&str>) -> Result<Changed, String> {
    let old = match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        r => r.map_err(|e| format!("the config file {}: {e}", path.display()))?,
    };
    changed_from(path, old, model, &[(key, value)])
}

/// The file that is written for the one at `path`: a link to it stays a link.
fn written(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// The file at `path` with each of `all` changed in its text `old` (`changed`): one change of the file, whatever it has by now. What it names beside itself is read by the name that
/// the file was given by, as at a start: a link's own folder is another than that of the file it leads to, and Windows' whole form of a path is another text.
pub fn changed_from(path: &Path, old: String, model: Option<&str>, all: &[(&str, Option<&str>)]) -> Result<Changed, String> {
    let mut new = old.clone();
    for (key, value) in all {
        let key = key.replace('-', "_");
        new = match value {
            None => with_key(&new, model, &key, None, path)?,
            Some(v) => {
                let tried: Vec<_> = toml_of(&key, v).iter().map(|v| with_key(&new, model, &key, Some(v), path)).collect();
                tried.iter().find_map(|r| r.clone().ok()).map_or_else(|| tried[0].clone(), Ok)?
            }
        };
    }
    let file = File::parse(&new, path)?;
    Ok(Changed { path: written(path), old, new, file })
}

/// The file at `path` with the text `new` in the place of `old`.
pub(crate) fn replaced(path: &Path, old: String, new: String) -> Result<Changed, String> {
    let file = File::parse(&new, path)?;
    Ok(Changed { path: written(path), old, new, file })
}

impl Changed {
    /// The file's text as it was read, and as it is to be.
    pub(crate) fn texts(&self) -> (&str, &str) {
        (&self.old, &self.new)
    }

    /// Writes it: the file is made where there is none, and replaced whole, so that a reader sees the one or the other. Err, and nothing is written, in a shell of
    /// Glyd Code's agent: every writer of the file comes through here.
    pub fn write(&self, by: By) -> Result<(), String> {
        self.write_in(by, crate::code::not_for_the_agent())
    }

    /// `write`, where `agents` is why this process does not change the settings (`code::not_for_the_agent`).
    pub(crate) fn write_in(&self, by: By, agents: Option<String>) -> Result<(), String> {
        if let Some(why) = agents {
            return Err(why);
        }
        if self.new == self.old {
            return Ok(());
        }
        let wrong = |e: std::io::Error| format!("the config file {}: {e}", self.path.display());
        let dir = self.path.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir).map_err(wrong)?;
        let made = dir.join(format!(".config.toml.{}", std::process::id()));
        let done = std::fs::write(&made, &self.new)
            .and_then(|()| std::fs::metadata(&self.path).map_or(Ok(()), |m| std::fs::set_permissions(&made, m.permissions())))
            .and_then(|()| std::fs::rename(&made, &self.path));
        if done.is_err() {
            let _ = std::fs::remove_file(&made);
        }
        done.map_err(wrong)?;
        if by == By::Person {
            crate::own_settings::said_yes(&self.path, &self.old, &self.new);
        }
        Ok(())
    }
}

/// Sets `key` of `[global]`, or of `model`'s own section, in the config file at `path` to `value`, or takes it out (None).
pub fn set_in(path: &Path, model: Option<&str>, key: &str, value: Option<&str>, by: By) -> Result<(), String> {
    changed(path, model, key, value)?.write(by)
}

/// The config file that a command with `--config` as `named`, else GLYD_CONFIG, reads or would make. None: none (`none`).
pub fn path_of(named: Option<&str>) -> Option<PathBuf> {
    let named = named.map(str::to_string).or_else(|| std::env::var("GLYD_CONFIG").ok()).filter(|p| !p.is_empty());
    match named.as_deref() {
        Some("none") => None,
        Some(p) => Some(std::path::absolute(p).unwrap_or_else(|_| PathBuf::from(p))),
        None => Some(default_path()),
    }
}

/// `glyd config show [serve | service] [MODEL] [flags]`, `glyd config set KEY VALUE [--model NAME]`, `glyd config unset KEY [--model NAME]`, `glyd config path`, `glyd config schema`, `glyd config page`: the merged settings of a command with where
/// each came from, the place the file is looked for, the file's JSON schema and its page (both from the table of flags). The exit status.
pub fn cmd(a: &Args) -> i32 {
    match a.pos.get(1).map(String::as_str) {
        Some("path") => println!("{}", default_path().display()),
        Some(word @ ("set" | "unset")) => {
            let (key, value) = (a.pos.get(2), a.pos.get(3));
            let Some(key) = key.filter(|_| a.pos.len() == if word == "set" { 4 } else { 3 }) else {
                eprintln!(
                    "glyd config: glyd config set KEY VALUE, or glyd config unset KEY: a key of the file's [global], or of a model's own section with --model NAME (docs/config.md)"
                );
                return 1;
            };
            let Some(path) = path_of(a.flag("config")) else {
                eprintln!("glyd config: the config file is none (--config, GLYD_CONFIG): there is none to change");
                return 1;
            };
            let model = a.flag("model").filter(|m| !m.is_empty());
            if let Err(e) = set_in(&path, model, key, value.map(String::as_str), By::Asked) {
                eprintln!("glyd config: {e}");
                return 1;
            }
            let of = model.map_or(String::new(), |m| format!(" of {m}"));
            println!("{}: {}", path.display(), value.map_or_else(|| format!("{key}{of} taken out"), |v| format!("{key}{of} is {v}")));
            println!("The service reads it when it starts: glyd service restart");
        }
        Some("keep") => return crate::code::keep_settings(),
        Some("schema") => print!("{}", cmdtable::config_schema()),
        Some("page") => print!("{}", cmdtable::config_page()),
        Some("show") => {
            // (the words after `show` are the command's own: `serve MODEL`, `service`; a model alone is `serve MODEL`, nothing is the service)
            let mut words: Vec<String> = a.pos[2..].to_vec();
            match words.first().map(String::as_str) {
                Some("serve" | "service") => {}
                Some(_) => words.insert(0, "serve".to_string()),
                None => words.push("service".to_string()),
            }
            let as_command = Args { pos: words, flags: a.flags.iter().filter(|(k, _)| k != "json").cloned().collect() };
            let env = |k: &str| std::env::var(k).ok();
            let r = match File::load(a, &env).and_then(|f| resolve_with(&as_command, f, &env, &ident)) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("glyd config: {e}");
                    return 1;
                }
            };
            if a.has("json") {
                println!("{}", show_json(&r));
            } else {
                print!("{}", show_text(&r));
            }
        }
        _ => {
            eprintln!("glyd config: show [serve | service] [MODEL], set KEY VALUE, unset KEY, keep, path, schema or page (glyd help config)");
            return 1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file that the settings name beside themselves is the same one after a change as at the start, where the settings file is a link too, and the link stays.
    #[cfg(unix)]
    #[test]
    fn a_file_beside_the_settings_stays_the_same_one_when_they_change() {
        let dir = std::env::temp_dir().join(format!("glyd-config-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kept")).unwrap();
        let (real, link) = (dir.join("kept/config.toml"), dir.join("config.toml"));
        let text = "[global]\nchat_template = \"mine.jinja\"\n";
        std::fs::write(&real, text).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let template = |f: &File| f.value(cmdtable::flag("chat-template").unwrap(), None, &|n| (n.to_string(), None)).unwrap().0;
        let at_the_start = template(&File::parse(text, &link).unwrap());
        assert_eq!(at_the_start.as_deref(), dir.join("mine.jinja").to_str());
        let one = changed(&link, None, "top_p", Some("0.8")).unwrap();
        let all = replaced(&link, text.to_string(), format!("{text}top_p = 0.9\n")).unwrap();
        assert_eq!((template(&one.file), template(&all.file)), (at_the_start.clone(), at_the_start));
        assert_eq!((one.path.clone(), all.path), (std::fs::canonicalize(&real).unwrap(), std::fs::canonicalize(&real).unwrap()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Whose a model's settings are: a ready-made download is its release at its level, by the catalog or by what the pack says it was made from; any other name is itself.
    #[test]
    fn a_ready_made_download_is_its_release_at_its_level() {
        let cache = std::env::temp_dir().join(format!("glyd-ident-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let pack = |repo: &str, text: &str| {
            let at = cache.join(crate::models::dir_of_repo(repo));
            std::fs::create_dir_all(at.join("refs")).unwrap();
            std::fs::create_dir_all(at.join("snapshots/c1")).unwrap();
            std::fs::write(at.join("refs/main"), "c1").unwrap();
            std::fs::write(at.join("snapshots/c1/glyd.json"), text).unwrap();
        };
        let m = crate::models::Manifest::load();
        let of = |name: &str| ident_in(name, &m, &cache);
        let is = |repo: &str, level: Option<&str>| (repo.to_string(), level.map(str::to_string));
        // in the catalog, here or not: as its short name, with and without the level behind it
        let nemotron = is("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", Some("wren"));
        let name = "glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren";
        assert_eq!([of("nemotron3.5:30b-a3b:wren"), of(name), of(&format!("{name}:wren"))], [nemotron.clone(), nemotron.clone(), nemotron]);
        // not in it: what the pack says, once it is here
        assert_eq!(of("glyd/Own-7B-kestrel"), is("glyd/Own-7B-kestrel", None));
        pack("glyd/Own-7B-kestrel", r#"{"format": "glyd-v7", "source": {"repo": "somebody/Own-7B", "revision": "c2"}, "layout": "i6"}"#);
        assert_eq!(
            [of("glyd/Own-7B-kestrel"), of("somebody/Own-7B:kestrel")],
            [is("somebody/Own-7B", Some("kestrel")), is("somebody/Own-7B", Some("kestrel"))]
        );
        for (repo, text) in [
            ("glyd/A-wren", r#"{"source": {"repo": null, "revision": "org/x"}}"#),
            ("glyd/B-wren", "{}"),
            ("glyd/C-wren", r#"{"source": {"repo": "/a/folder"}}"#),
        ] {
            pack(repo, text);
            assert_eq!(of(repo), is(repo, None), "{text}");
        }
        // a catalog that no longer has it: the pack's own word, and no other model's settings
        pack(name, r#"{"source": {"repo": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"}}"#);
        let without = crate::models::Manifest { updated: "2099-01-01".into(), families: Vec::new() };
        assert_eq!(ident_in(name, &without, &cache), of("nemotron3.5:30b-a3b:wren"));
        // two sections under two names of one model: under the download's own name it fills in what the others leave out, or they do where the download's name is asked
        let text = format!("[model.\"{name}\"]\ncontext = 4096\nusers = 4\n\n[model.\"nemotron3.5:30b-a3b:wren\"]\ncontext = 8192\n\n[model.\"nemotron3.5:30b-a3b\"]\nusers = 9\ntop_k = 7\n");
        let file = File::parse(&text, Path::new("config.toml")).unwrap();
        let has = |model: &str| ["context", "users", "top-k"].map(|f| file.value_of(f, model, &of).unwrap_or_default());
        assert_eq!([has(name), has("nemotron3.5:30b-a3b:wren")], [["4096", "4", "7"], ["8192", "9", "7"]]);
        assert_eq!(has("nemotron3.5:30b-a3b"), ["", "9", "7"]);
        // (a release and its short name are one name, as ever: the later section of the file goes over the earlier)
        let both = "[model.\"nemotron3.5:30b-a3b\"]\ncontext = 1111\n[model.\"nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16\"]\ncontext = 2222\n";
        let file = File::parse(both, Path::new("config.toml")).unwrap();
        for asked in ["nemotron3.5:30b-a3b", "nemotron3.5:30b-a3b:wren", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", name] {
            assert_eq!(file.value_of("context", asked, &of).as_deref(), Some("2222"), "{asked}");
        }
        // every other name is itself: a release, a folder, a file, a model of another program's folder, one of the person's own
        assert_eq!(of("org/model:wren"), is("org/model", Some("wren")));
        for name in
            ["org/model-wren", "/home/sam/models/x-wren", "./x-wren", r"C:\models\x-wren", "/home/sam/x-Q4_K_M.gguf", "org/x-GGUF:Q4_K_M", "mine", "glyd/x"]
        {
            assert_eq!(of(name), is(name, None));
        }
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// A test's names: `short` stands for `org/model`, a tag of letters is a level.
    fn id(name: &str) -> (String, Option<String>) {
        let (rest, tag) = crate::levels::split_tag(name);
        (if rest == "short" { "org/model".to_string() } else { rest.to_string() }, tag)
    }

    const FILE: &str = r#"
[global]
host = "127.0.0.1"
port = 9000
keep_alive = "10m"
max_loaded = 3
context = 8192
no_think = true
allowed_origins = ["http://a.example", "http://b.example"]
temperature = 0.5

[model.short]
level = "wren"
context = 16384
users = 2
keep_alive = 3600
pin = true
no_think = false
top_p = 0.9
chat_template = "templates/t.jinja"
chat_template_kwargs = { lang = "fr", n = 3 }

[model.short.reasoning_effort_map]
xhigh = "high"
low = { enable_thinking = false }

[model."org/model:kestrel"]
context = 4096
"#;

    fn file() -> File {
        File::parse(FILE, Path::new("/etc/glyd/config.toml")).unwrap()
    }

    fn args(words: &[&str]) -> Args {
        Args::from(words.iter().map(|w| w.to_string()))
    }

    fn flags_of(r: &Resolved) -> Vec<(String, Option<String>)> {
        let mut f = r.args.flags.clone();
        f.sort();
        f
    }

    /// A key of `[global]` set, changed and taken out: the rest of the file stays as it was written, its comments too; what the file does not take is refused, and
    /// so is a form a line's change does not reach.
    #[test]
    fn one_setting_is_changed_and_the_rest_of_the_file_stays_as_it_is() {
        let at = Path::new("/etc/glyd/config.toml");
        let set = |t: &str, k: &str, v: &str| with_key(t, None, k, Some(v), at);
        let file = "# mine\n\n[global]\nhost = \"127.0.0.1\"  # this computer's\n  keep_alive = \"10m\" # a while, \"#\"\n\n[model.short]\nkeep_alive = 3600\n";
        assert_eq!(set(file, "keep_alive", "\"1h\"").unwrap(), file.replace("keep_alive = \"10m\" # a", "keep_alive = \"1h\"  # a"));
        assert_eq!(set(file, "max_loaded", "2").unwrap(), file.replace("\"#\"\n", "\"#\"\nmax_loaded = 2\n"));
        assert_eq!(
            with_key(file, None, "keep_alive", None, at).unwrap(),
            file.replace("  keep_alive = \"10m\" # a while, \"#\"\n", ""),
            "the model's own stays"
        );
        assert_eq!(with_key(file, None, "port", None, at).unwrap(), file);
        assert_eq!(set("", "keep_alive", "0").unwrap(), "[global]\nkeep_alive = 0\n");
        // a comment right above the next section stays with it, one of the section's own stays above the new line
        let next = "[global]\nport = 1\n# mine\n\n# the small one\n[model.short]\npin = true\n";
        assert_eq!(set(next, "max_loaded", "2").unwrap(), next.replace("# mine\n", "# mine\nmax_loaded = 2\n"));
        assert!(set("", "service.port", "9000").unwrap_err().starts_with("service.port is not a key of [global]"));
        assert_eq!(set("[model.short]\npin = true", "port", "9000").unwrap(), "[model.short]\npin = true\n\n[global]\nport = 9000\n");
        for (t, k, v) in [
            (file, "keep_alives", "1"),
            (file, "max_loaded", "\"two\""),
            (file, "keep_alive", "\"1h"),
            ("[global]\nallowed_origins = [\n\"http://a\",\n]\n", "allowed_origins", "[\"http://b\"]"),
            ("global = { port = 1 }\n", "port", "2"),
            ("[global\n", "port", "2"),
        ] {
            assert!(set(t, k, v).is_err(), "{t} {k} {v}");
        }
        // (as the command is given it: a time, a number where the key takes a string, a switch)
        let dir = std::env::temp_dir().join(format!("glyd-config-set-{}", std::process::id()));
        let path = dir.join("glyd").join("config.toml");
        for (k, v) in [("keep-alive", "1h"), ("fingerprint_value", "12"), ("allow_pull", "on"), ("max_loaded", "3"), ("update_check", "off")] {
            set_in(&path, None, k, Some(v), By::Asked).unwrap();
        }
        let want = "[global]\nkeep_alive = \"1h\"\nfingerprint_value = \"12\"\nallow_pull = true\nmax_loaded = 3\nupdate_check = false\n";
        assert_eq!(std::fs::read_to_string(&path).unwrap(), want);
        assert!(set_in(&path, None, "max_loaded", Some("many"), By::Asked).unwrap_err().contains("max_loaded"));
        set_in(&path, None, "update_check", None, By::Asked).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), want.replace("update_check = false\n", ""));
        // (in a shell of Glyd Code's agent nothing is written, whoever asks)
        let change = changed(&path, None, "max_loaded", Some("9")).unwrap();
        let agents = crate::code::agents_shell(Some("the key of a way".into()));
        for by in [By::Asked, By::Person] {
            assert!(change.write_in(by, agents.clone()).unwrap_err().contains("Glyd Code's agent"));
        }
        assert!(!std::fs::read_to_string(&path).unwrap().contains('9'));
        assert_eq!(crate::code::agents_shell(None).or(crate::code::agents_shell(Some("".into()))), None);
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1, "nothing is left beside it");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A key of a model's own section: set where the section is, however its name is quoted, in a section made for it where there is none, and taken out; the
    /// comments, the order and the other sections stay as they are written.
    #[test]
    fn a_key_of_a_models_own_section_is_set_and_taken_out() {
        let at = Path::new("/etc/glyd/config.toml");
        let name = "granite4.2:3b";
        let set = |t: &str, k: &str, v: Option<&str>| with_key(t, Some(name), k, v, at);
        for head in ["[model.\"granite4.2:3b\"]", "[ model . 'granite4.2:3b' ]  # the small one"] {
            let file = format!("# mine\n[global]\ncontext = 8192\n\n{head}\n# long talks\ncontext = 16384  # enough\n\n[model.\"granite4.2:3b\".reasoning_effort_map]\nxhigh = \"high\"\n");
            assert_eq!(set(&file, "context", Some("4096")).unwrap(), file.replace("16384", "4096"), "{head}");
            assert_eq!(set(&file, "users", Some("3")).unwrap(), file.replace("# enough\n", "# enough\nusers = 3\n"), "{head}");
            assert_eq!(set(&file, "context", None).unwrap(), file.replace("context = 16384  # enough\n", ""), "{head}");
            assert_eq!(set(&file, "pin", None).unwrap(), file, "{head}");
        }
        assert_eq!(set("[global]\nport = 1\n", "pin", Some("true")).unwrap(), "[global]\nport = 1\n\n[model.\"granite4.2:3b\"]\npin = true\n");
        assert_eq!(set("", "pin", None).unwrap(), "", "no section is made to take a key out of");
        // (the server's own keys are none of a model's, and a level is one that there is)
        assert!(set("", "host", Some("\"0.0.0.0\"")).unwrap_err().contains("it is a key of [global] alone"));
        assert!(set("", "level", Some("\"eagle\"")).is_err());
        assert_eq!(toml_of("pin", "on"), ["true"]);
    }

    /// #566: one TOML file with a global section and a section for each model: a model's keys go over `[global]`'s for that model (a switch turned off too), a
    /// section that names the level over one that does not, by either of the model's names; `level` gives a name with none its level; a table is its flag's JSON, a
    /// list its flag's commas, seconds a time, a path one from the file's directory.
    #[test]
    fn a_file_with_a_global_section_and_a_section_for_each_model() {
        let f = file();
        let none = |_: &str| None;
        let r = resolve_with(&args(&["serve", "short"]), f.clone(), &none, &id).unwrap();
        assert_eq!(r.args.pos, ["serve", "short:wren"], "the section's level");
        let get = |r: &Resolved, n: &str| r.args.flag(n).map(str::to_string);
        assert_eq!(
            (get(&r, "context"), get(&r, "users"), get(&r, "host"), get(&r, "port")),
            (Some("16384".into()), Some("2".into()), Some("127.0.0.1".into()), Some("9000".into()))
        );
        assert!(!r.args.has("no-think"), "the model's section turns the global switch off");
        assert_eq!((get(&r, "temperature"), get(&r, "top-p")), (Some("0.5".into()), Some("0.9".into())));
        // (compared as paths: Windows joins with its own separator)
        assert_eq!(get(&r, "chat-template").map(std::path::PathBuf::from), Some(std::path::PathBuf::from("/etc/glyd/templates/t.jinja")));
        assert_eq!(get(&r, "chat-template-kwargs").as_deref(), Some(r#"{"lang":"fr","n":3}"#));
        assert_eq!(get(&r, "reasoning-effort-map").as_deref(), Some(r#"{"xhigh":"high","low":{"enable_thinking":false}}"#));
        assert_eq!(get(&r, "allowed-origins").as_deref(), Some("http://a.example,http://b.example"));
        // (keep-alive and max-loaded are the service's: `serve` does not take them)
        assert!(!r.args.has("keep-alive") && !r.args.has("max-loaded"));
        // the Hub id finds the same section; a level the name gives is kept, and its own section goes over the model's
        let hub = resolve_with(&args(&["serve", "org/model"]), f.clone(), &none, &id).unwrap();
        assert_eq!((hub.args.pos[1].as_str(), get(&hub, "context")), ("org/model:wren", Some("16384".into())));
        let k = resolve_with(&args(&["serve", "short:kestrel"]), f.clone(), &none, &id).unwrap();
        assert_eq!((k.args.pos[1].as_str(), get(&k, "context"), get(&k, "users")), ("short:kestrel", Some("4096".into()), Some("2".into())));
        // another model: `[global]` alone
        let other = resolve_with(&args(&["serve", "org/other"]), f.clone(), &none, &id).unwrap();
        assert_eq!(
            (other.args.pos[1].as_str(), get(&other, "context"), other.args.has("no-think"), other.args.has("users")),
            ("org/other", Some("8192".into()), true, false)
        );
        // the service: `[global]` for itself; the models' sections are read when each is started
        let s = resolve_with(&args(&["service"]), f.clone(), &none, &id).unwrap();
        assert_eq!(
            (get(&s, "port"), get(&s, "keep-alive"), get(&s, "max-loaded"), get(&s, "context")),
            (Some("9000".into()), Some("10m".into()), Some("3".into()), Some("8192".into()))
        );
        assert_eq!(
            (f.value(cmdtable::flag("keep-alive").unwrap(), Some("short"), &id), f.pinned("short", &id), f.pinned("org/other", &id)),
            (Some((Some("3600s".into()), "[model.\"short\"]".into())), true, false)
        );
        // (a model's own GPUs: `devices` in its section goes over [global]'s for that model; the service gives a model's replicas their shares of it)
        let gpus = File::parse("[global]\ndevices = \"0\"\n[model.short]\ndevices = [2, 3]\n", Path::new("/c/config.toml")).unwrap();
        let devices = cmdtable::flag("devices").unwrap();
        assert_eq!(gpus.value(devices, Some("short"), &id).map(|v| v.0), Some(Some("2,3".to_string())));
        assert_eq!(gpus.value(devices, Some("another"), &id).map(|v| v.0), Some(Some("0".to_string())));
        // (#257) a model's replicas: a whole number in its section, 1 where it says none, and one out of range refused in words
        let with = File::parse("[model.short]\nreplicas = 4\n", Path::new("/c/config.toml")).unwrap();
        assert_eq!((with.replicas("short", &id), with.replicas("another", &id), f.replicas("short", &id)), (4, 1, 1));
        for bad in ["replicas = 0", "replicas = 17", "replicas = \"2\"", "replicas = 1.5"] {
            let e = File::parse(&format!("[model.short]\n{bad}\n"), Path::new("/c/config.toml")).unwrap_err();
            assert!(e.contains("a whole number from 1 to 16"), "{bad}: {e}");
        }
    }

    /// #566: one order of precedence, flag, then environment, then file, then default; and the same settings given as flags, as environment variables or in the
    /// file come to the same arguments (what the command then reads, and so the same /v1/glyd/info). Each setting says where it came from.
    #[test]
    fn a_flag_goes_over_the_environment_and_the_environment_over_the_file() {
        let env = |k: &str| match k {
            "GLYD_CONTEXT" => Some("2048".to_string()),
            "GLYD_USERS" => Some("7".to_string()),
            "GLYD_NO_THINK" => Some("0".to_string()),
            "GLYD_API_KEY" => Some("secret".to_string()),
            _ => None,
        };
        let r = resolve_with(&args(&["serve", "org/other", "--ctx", "1024", "--top-k", "40"]), file(), &env, &id).unwrap();
        let of = |n: &str| r.settings.iter().find(|s| s.flag.name == n).map(|s| (s.value.clone(), s.source.clone())).unwrap();
        assert_eq!(of("context"), (Some("1024".into()), Source::Flag), "--ctx is --context: the flag, over GLYD_CONTEXT and the file");
        assert_eq!((r.args.flag("context"), r.args.flag("ctx")), (None, Some("1024")));
        assert_eq!(of("users"), (Some("7".into()), Source::Env("GLYD_USERS".into())));
        assert_eq!(of("no-think"), (None, Source::Env("GLYD_NO_THINK".into())), "the environment turns the file's switch off");
        assert!(!r.args.has("no-think"));
        assert_eq!(of("host"), (Some("127.0.0.1".into()), Source::File("[global]".into())));
        assert_eq!(of("top-k"), (Some("40".into()), Source::Flag));
        assert_eq!(of("min-p"), (None, Source::Default));
        // (the key's variable is read by the server itself: shown, and not put on the command line)
        assert_eq!((of("api-key").1, r.args.has("api-key")), (Source::Env("GLYD_API_KEY".into()), false));
        assert!(r.fixed("users").is_some() && r.fixed("context").is_some() && r.fixed("host").is_none());
        // the three ways to say the same settings
        let none = |_: &str| None;
        let by_flag = resolve_with(
            &args(&[
                "serve",
                "m:wren",
                "--context",
                "4096",
                "--users",
                "2",
                "--no-think",
                "--temperature",
                "0.7",
                "--chat-template-kwargs",
                r#"{"lang":"fr"}"#,
                "--port",
                "8100",
            ]),
            File::default(),
            &none,
            &id,
        )
        .unwrap();
        let vars = |k: &str| {
            [
                ("GLYD_CONTEXT", "4096"),
                ("GLYD_USERS", "2"),
                ("GLYD_NO_THINK", "true"),
                ("GLYD_TEMPERATURE", "0.7"),
                ("GLYD_CHAT_TEMPLATE_KWARGS", r#"{"lang":"fr"}"#),
                ("GLYD_PORT", "8100"),
            ]
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
        };
        let by_env = resolve_with(&args(&["serve", "m:wren"]), File::default(), &vars, &id).unwrap();
        let text = "[global]\nport = 8100\n[model.m]\nlevel = \"wren\"\ncontext = 4096\nusers = 2\nno_think = true\ntemperature = 0.7\nchat_template_kwargs = { lang = \"fr\" }\n";
        let by_file = resolve_with(&args(&["serve", "m"]), File::parse(text, Path::new("/c.toml")).unwrap(), &none, &id).unwrap();
        assert_eq!(by_file.args.pos, by_flag.args.pos);
        assert_eq!((flags_of(&by_env), flags_of(&by_file)), (flags_of(&by_flag), flags_of(&by_flag)));
        // a variable that holds what its switch does not take
        let bad = |k: &str| (k == "GLYD_NO_THINK").then(|| "maybe".to_string());
        let e = resolve_with(&args(&["serve", "m"]), File::default(), &bad, &id).err().unwrap();
        assert!(e.contains("GLYD_NO_THINK=maybe") && e.contains("--no-think"), "{e}");
        // the service's port: its older variable still names it, under the rule's
        let old = |k: &str| (k == "GLYD_SERVICE_PORT").then(|| "7000".to_string());
        assert_eq!(resolve_with(&args(&["service"]), file(), &old, &id).unwrap().args.flag("port"), Some("7000"));
    }

    /// `--exact-replies` (issue 206) by each way a setting is given: `GLYD_EXACT_REPLIES` and the file's `exact_replies` each turn it on for `serve` and for
    /// `service`, a model's section goes over `[global]`, the variable over the file (off too), and the flag over both. `run` is not a command that reads the
    /// environment or the file (`read_by`): there the flag alone turns it on, as `--host-margin` is read there.
    #[test]
    fn exact_replies_are_set_by_the_flag_the_variable_and_the_file() {
        let none = |_: &str| None;
        let var = |v: &'static str| move |k: &str| (k == "GLYD_EXACT_REPLIES").then(|| v.to_string());
        let parsed = |text: &str| File::parse(text, Path::new("/c.toml")).unwrap();
        let global = "[global]\nexact_replies = true\n";
        let of = |r: &Resolved| r.settings.iter().find(|s| s.flag.name == "exact-replies").map(|s| (s.value.is_some(), s.source.clone())).unwrap();
        for command in [&["serve", "m"][..], &["service"]] {
            // nothing says it: off
            let r = resolve_with(&args(command), File::default(), &none, &id).unwrap();
            assert_eq!((r.args.has("exact-replies"), of(&r)), (false, (false, Source::Default)), "{command:?}");
            // the variable, in each spelling a switch takes
            for on in ["1", "true", "yes", "on"] {
                let r = resolve_with(&args(command), File::default(), &var(on), &id).unwrap();
                assert_eq!((r.args.has("exact-replies"), of(&r)), (true, (true, Source::Env("GLYD_EXACT_REPLIES".into()))), "{command:?} {on}");
                assert!(r.fixed("exact-replies").is_some());
            }
            // the file's [global]
            let r = resolve_with(&args(command), parsed(global), &none, &id).unwrap();
            assert_eq!((r.args.has("exact-replies"), of(&r)), (true, (true, Source::File("[global]".into()))), "{command:?}");
            // the variable over the file, off too
            let r = resolve_with(&args(command), parsed(global), &var("0"), &id).unwrap();
            assert_eq!((r.args.has("exact-replies"), of(&r)), (false, (false, Source::Env("GLYD_EXACT_REPLIES".into()))), "{command:?}");
            // the flag over the variable and the file
            let with: Vec<&str> = command.iter().copied().chain(["--exact-replies"]).collect();
            let r = resolve_with(&args(&with), parsed("[global]\nexact_replies = false\n"), &var("0"), &id).unwrap();
            assert_eq!((r.args.has("exact-replies"), of(&r)), (true, (true, Source::Flag)), "{command:?}");
            // a variable that holds what a switch does not take stops the start, named
            let e = resolve_with(&args(command), File::default(), &var("maybe"), &id).err().unwrap();
            assert!(e.contains("GLYD_EXACT_REPLIES=maybe") && e.contains("--exact-replies"), "{e}");
        }
        // a model's section over [global], on and off, for `serve MODEL`
        let sections = "[global]\nexact_replies = true\n[model.m]\nexact_replies = false\n[model.n]\ncontext = 4096\n";
        let r = resolve_with(&args(&["serve", "m"]), parsed(sections), &none, &id).unwrap();
        assert_eq!((r.args.has("exact-replies"), of(&r).1), (false, Source::File("[model.\"m\"]".into())));
        assert!(resolve_with(&args(&["serve", "n"]), parsed(sections), &none, &id).unwrap().args.has("exact-replies"));
        let only = "[model.m]\nexact_replies = true\n";
        assert!(resolve_with(&args(&["serve", "m"]), parsed(only), &none, &id).unwrap().args.has("exact-replies"));
        assert!(!resolve_with(&args(&["serve", "n"]), parsed(only), &none, &id).unwrap().args.has("exact-replies"));
        // which commands read the environment and the file at all: `serve` and `service`; `run` (and `fit`, `prepare`) its flags alone
        assert!(read_by(&args(&["serve", "m"])) && read_by(&args(&["service"])));
        for other in [&["run", "m"][..], &["run", "m", "--exact-replies"], &["fit", "m"], &["prepare", "m"], &["service", "status"], &["serve", "m", "--help"]]
        {
            assert!(!read_by(&args(other)), "{other:?}");
        }
        assert!(args(&["run", "m", "--exact-replies"]).has("exact-replies"), "the flag is a switch on run");
        assert_eq!(args(&["run", "m", "--exact-replies", "--prompt", "hi"]).flag("prompt"), Some("hi"), "and takes no word after it");
        // (the table lists it on the three commands, in a model's section and in [global])
        let f = cmdtable::flag("exact-replies").unwrap();
        assert_eq!(
            (f.kind(), f.scope, f.env(), f.key()),
            (Kind::Switch, cmdtable::Scope::Model, "GLYD_EXACT_REPLIES".to_string(), "exact_replies".to_string())
        );
        for c in ["serve", "run", "service"] {
            assert!(cmdtable::cmd(c).unwrap().shared().any(|f| f.name == "exact-replies"), "{c}");
        }
    }

    /// `default_model` is a key of `[global]` alone, a model's name.
    #[test]
    fn default_model_is_a_key_of_global_alone() {
        let p = Path::new("/etc/glyd/config.toml");
        assert_eq!(File::parse("[global]\ndefault_model = \"a/x:wren\"\n", p).unwrap().default_model.as_deref(), Some("a/x:wren"));
        for t in ["[global]\ndefault_model = \"\"\n", "[global]\ndefault_model = 3\n", "[model.m]\ndefault_model = \"a/x\"\n"] {
            assert!(File::parse(t, p).unwrap_err().contains("default_model"), "{t}");
        }
    }

    /// #250: `update_check` is a key of `[global]` that no flag sets: true or false, read into the file's `update_check`, and refused in a model's section and for any
    /// other kind of value, in words. Every key the table gives `[global]` besides the flags is read.
    #[test]
    fn update_check_is_a_key_of_global_alone() {
        let p = Path::new("/etc/glyd/config.toml");
        assert_eq!(File::parse("", p).unwrap().update_check, None, "not set: the check is on");
        assert_eq!(File::parse("[global]\nupdate_check = false\n", p).unwrap().update_check, Some(false));
        assert_eq!(File::parse("[global]\nupdate_check = true\ncontext = 4096\n", p).unwrap().update_check, Some(true));
        let e = File::parse("[global]\nupdate_check = \"no\"\n", p).unwrap_err();
        assert!(e.contains("[global] update_check: it holds true or false"), "{e}");
        let e = File::parse("[model.m]\nupdate_check = false\n", p).unwrap_err();
        assert!(e.contains("[model.\"m\"] update_check: not a key of the config file (it is a key of [global] alone)"), "{e}");
        for k in cmdtable::GLOBAL_KEYS {
            let v = if k.kind == Kind::Switch { "true" } else { "\"a/x\"" };
            assert!(File::parse(&format!("[global]\n{} = {v}\n", k.name), p).is_ok(), "{}", k.name);
        }
    }

    /// `model_folders` is a key of `[global]` alone: one folder, several with commas between, or a list.
    #[test]
    fn model_folders_are_paths() {
        let p = Path::new("/c/config.toml");
        let of = |v: &str| File::parse(&format!("[global]\nmodel_folders = {v}\n"), p).map(|f| f.model_folders);
        assert_eq!(of("\"/data/models\"").unwrap(), [PathBuf::from("/data/models")]);
        assert_eq!(of("\"/a, b\"").unwrap(), [PathBuf::from("/a"), "/c/b".into()]);
        assert_eq!(of("[\"/a,b\", \"~/m\"]").unwrap(), [PathBuf::from("/a,b"), Path::new(&crate::os::home()).join("m")]);
        for v in ["3", "\"\"", "[]", "[1]", "true"] {
            assert!(of(v).unwrap_err().contains("model_folders: it holds a folder's path"), "{v}");
        }
        assert!(File::parse("[model.m]\nmodel_folders = \"/a\"\n", p).unwrap_err().contains("a key of [global] alone"));
    }

    /// #566: an unknown key stops the start and is named, with its section and the file; so is a section the file does not have, a value of the wrong kind, a level
    /// that is none, and TOML that does not parse (with its line).
    #[test]
    fn an_unknown_key_is_named() {
        let p = Path::new("/etc/glyd/config.toml");
        for (text, says) in [
            ("[global]\ncolour = 1\n", "/etc/glyd/config.toml: [global] colour: not a key of the config file"),
            ("[global]\nkeep-alive = \"5m\"\n", "[global] keep-alive: not a key of the config file (it is written keep_alive)"),
            ("[model.\"a/b\"]\ncontext = 1\nport = 9\n", "[model.\"a/b\"] port: not a key of the config file (it is a key of [global] alone)"),
            ("[model.\"a/b\"]\nlevels = \"wren\"\n", "[model.\"a/b\"] levels: not a key"),
            ("[server]\nport = 1\n", "server: not a section of the config file"),
            ("[global]\ncontext = \"big\"\n", "[global] context: it holds an integer"),
            ("[global]\nno_think = 1\n", "[global] no_think: it holds true or false"),
            ("[global]\nchat_template_kwargs = 3\n", "[global] chat_template_kwargs: it holds a table"),
            ("[model.m]\nlevel = \"tiny\"\n", "[model.\"m\"] level: it holds one of the levels"),
            ("[model]\nm = 3\n", "[model.\"m\"]: a model's section is a table"),
            ("[global]\ncontext = \n", "/etc/glyd/config.toml: TOML parse error at line 2"),
        ] {
            let e = File::parse(text, p).unwrap_err();
            assert!(e.contains(says), "{text:?}: {e}");
        }
        // (every key the table gives the file is read: the schema's keys and the reader's are the same)
        for f in cmdtable::file_flags(false) {
            let v = match f.kind() {
                Kind::Switch => "true",
                Kind::Integer | Kind::Number => "1",
                Kind::Object => "{ a = 1 }",
                _ => "\"x\"",
            };
            let read = File::parse(&format!("[global]\n{} = {v}\n", f.key()), p).unwrap();
            assert_eq!(read.global.len(), 1, "{}", f.name);
            assert_eq!(File::parse(&format!("[model.m]\n{} = {v}\n", f.key()), p).is_ok(), f.scope == Scope::Model, "{}", f.name);
        }
    }

    /// #566: `glyd serve` and `glyd service` start from a file alone, found by `--config` or GLYD_CONFIG; a named file that is not there is an error, `none` and
    /// a default file that is not there are no file. `glyd config show` prints the merged settings and where each came from, as text and as JSON.
    #[test]
    fn the_file_is_found_and_the_merged_settings_are_shown() {
        let dir = std::env::temp_dir().join(format!("glyd-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(&path, FILE).unwrap();
        let p = path.to_str().unwrap().to_string();
        let none = |_: &str| None;
        let by_flag = File::load(&args(&["service", "--config", &p]), &none).unwrap();
        let named = p.clone();
        let by_env = File::load(&args(&["service"]), &move |k: &str| (k == "GLYD_CONFIG").then(|| named.clone())).unwrap();
        assert_eq!(by_flag, by_env);
        assert_eq!((by_flag.global.len(), by_flag.models.len()), (8, 2));
        assert_eq!(
            by_flag.value(cmdtable::flag("chat-template").unwrap(), Some("short"), &id).unwrap().0,
            Some(dir.join("templates/t.jinja").to_string_lossy().into_owned())
        );
        assert_eq!(File::load(&args(&["service", "--config", "none"]), &none).unwrap(), File::default());
        let missing = dir.join("nothere.toml");
        assert!(File::load(&args(&["service", "--config", missing.to_str().unwrap()]), &none).unwrap_err().contains("nothere.toml"));
        // the service, from the file alone: its own settings; and a model's server, from the file alone
        let s = resolve_with(&args(&["service"]), by_flag.clone(), &none, &id).unwrap();
        assert_eq!((s.args.flag("port"), s.args.flag("keep-alive"), s.args.flag("max-loaded")), (Some("9000"), Some("10m"), Some("3")));
        let env = |k: &str| (k == "GLYD_USERS").then(|| "5".to_string());
        let r = resolve_with(&args(&["serve", "short", "--port", "8100"]), by_flag, &env, &id).unwrap();
        let text = show_text(&r);
        assert!(text.starts_with(&format!("config file: {p}\nglyd serve short:wren\n")), "{text}");
        for line in [
            "  context               16384                   file [model.\"short\"]",
            "  users                 5                       environment GLYD_USERS",
            "  port                  8100                    flag",
            "  host                  127.0.0.1               file [global]",
            "  no-think              off                     file [model.\"short\"]",
        ] {
            assert!(text.contains(line), "{line}\n{text}");
        }
        assert!(text.lines().any(|l| l.starts_with("  min-p") && l.ends_with("default")), "{text}");
        let j: serde_json::Value = serde_json::from_str(&show_json(&r)).unwrap();
        assert_eq!((j["file"].as_str(), j["command"].as_str(), j["model"].as_str()), (Some(p.as_str()), Some("serve"), Some("short:wren")));
        let of = |n: &str| j["settings"].as_array().unwrap().iter().find(|s| s["name"] == n).unwrap().clone();
        assert_eq!(
            (of("users")["value"].as_str(), of("users")["source"].as_str(), of("users")["from"].as_str()),
            (Some("5"), Some("environment"), Some("GLYD_USERS"))
        );
        assert_eq!((of("no-think")["value"].as_bool(), of("no-think")["from"].as_str()), (Some(false), Some("[model.\"short\"]")));
        assert_eq!((of("min-p")["value"].is_null(), of("min-p")["source"].as_str()), (true, Some("default")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
