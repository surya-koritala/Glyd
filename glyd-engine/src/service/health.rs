//! Health on Glyd Code's screens: what `glyd doctor` finds here in plain words, what of it Glyd can mend itself, an update, start at login, and the last lines of the logs.
//! The words `health`, `mend` and `logs` of the settings' route (`settings::PATH`), so what holds for a change of a setting holds for them: the account's own address and
//! signature, and on the way of `glyd code` the key that its screen alone was given.
//!
//! A request names a mend of a fixed list, never a command. Each runs Glyd's own command as a program of its own, so what that command checks (a release's sums and its
//! signature, the kernels' sums) is checked there; downloads that were cut off are taken away here (src/unfinished.rs). One at a time, and each is asked for twice: the first
//! request is answered with what will happen (`words`) and what that is about (`shown`); the second carries it back as `yes`, and where it is not so any more the person is asked anew.

use super::settings::No;
use super::*;
use crate::doctor::Background;
use crate::ui::gb;
use crate::unfinished::Part;
use serde_json::{json, Value};
use std::process::{Child, Command, Stdio};

/// The lines of the logs that a screen is shown, and of how many files.
const LINES: usize = 200;
const FILES: usize = 3;
/// The most of one line.
const WIDE: usize = 400;

/// What a program writes, in a file with no name: a pipe would break where this service ends before it, and an update that says its next line into a broken pipe ends there and
/// then, in the middle of what it does.
struct Paper {
    file: Mutex<std::fs::File>,
    /// Where it has a name all the same (Windows).
    at: Option<PathBuf>,
}

impl Paper {
    /// One in the folder `dir`, for this account alone, and the end of it that the program is given.
    fn new(dir: &Path) -> std::io::Result<(Paper, std::fs::File)> {
        std::fs::create_dir_all(dir)?;
        let at = dir.join(format!("health-{}.txt", random_hex(8)));
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let to = o.open(&at)?;
        let file = Mutex::new(std::fs::File::open(&at)?);
        // (what is open goes on without its name)
        let at = if cfg!(unix) && std::fs::remove_file(&at).is_ok() { None } else { Some(at) };
        Ok((Paper { file, at }, to))
    }

    fn text(&self) -> String {
        use std::io::{Read, Seek};
        let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
        let mut b = Vec::new();
        let _ = f.rewind().and_then(|()| f.read_to_end(&mut b));
        String::from_utf8_lossy(&b).into_owned()
    }
}

impl Drop for Paper {
    fn drop(&mut self) {
        if let Some(at) = &self.at {
            let _ = std::fs::remove_file(at);
        }
    }
}

/// A program of Glyd's that runs for a screen.
struct Run {
    child: Child,
    told: Paper,
    said: Paper,
    /// It ends where nobody waits for it any more. (A mend does not: an update is not left half done.)
    idle: bool,
}

impl Drop for Run {
    fn drop(&mut self) {
        if self.idle {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Run {
    fn start(mut c: Command, dir: &Path, idle: bool) -> Result<Run, No> {
        let failed = |e: std::io::Error| No::new(500, &format!("glyd: {e}"));
        let ((said, out), (told, err)) = (Paper::new(dir).map_err(failed)?, Paper::new(dir).map_err(failed)?);
        // (a group of its own, as a download in the background has: what ends this service with a signal to its group does not cut it off)
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut c, 0);
        let child = c.stdin(Stdio::null()).stdout(out).stderr(err).spawn().map_err(failed)?;
        Ok(Run { child, told, said, idle })
    }

    /// Whether it has ended, and how: true where it did what it was started for.
    fn over(&mut self) -> Option<bool> {
        self.child.try_wait().map(|s| s.map(|s| s.success())).unwrap_or(Some(false))
    }

    /// Its last words, for a person: `glyd update`'s and `glyd pull`'s arrows and names of themselves are not theirs.
    fn words(&self) -> Vec<String> {
        let clean = |l: &str| {
            let l = crate::ui::clean(l.rsplit('\r').next().unwrap_or(l));
            l.trim().trim_start_matches("==> ").trim_start_matches("glyd: ").to_string()
        };
        let (said, told) = (self.said.text(), self.told.text());
        let lines: Vec<String> = said.lines().chain(told.lines()).map(clean).filter(|l| !l.is_empty()).collect();
        lines[lines.len().saturating_sub(4)..].to_vec()
    }
}

/// What this service finds outside of itself (a test's stands in for it).
pub(super) struct Around {
    /// What is run in place of this program, with the words after it; none: this program.
    program: Vec<PathBuf>,
    hub: PathBuf,
    logs: PathBuf,
    /// Where what they say is written while they run.
    papers: PathBuf,
    background: Box<dyn Fn() -> Background + Send>,
    staged: Box<dyn Fn() -> Option<String> + Send>,
    /// The words that name the model of a download to `glyd pull`, so that it goes on with that very file.
    named: Box<dyn Fn(&Part) -> Result<String, String> + Send>,
}

impl Default for Around {
    fn default() -> Around {
        Around {
            program: Vec::new(),
            hub: crate::hub::hub_cache(),
            logs: log_dir(),
            papers: state_dir(),
            background: Box::new(|| {
                let port = port_of(&Args::from(vec!["service".to_string()])).unwrap_or(DEFAULT_PORT);
                Background { port, running: verified(port), login: at_login() }
            }),
            staged: Box::new(crate::update_check::staged),
            named: Box::new(named),
        }
    }
}

/// `Around::named` by the Hub's list of the model's files: a file is kept by its content's name, so that name says which it is.
fn named(p: &Part) -> Result<String, String> {
    let blob = p.file.rsplit('/').next().and_then(|n| n.strip_suffix(".incomplete")).unwrap_or("");
    let listed = crate::hub::Hub::from_env().list(&p.model, "main").map_err(|e| format!("Couldn't check with Hugging Face what's left to download: {e}"))?;
    let gone = || format!("{} has changed on Hugging Face since then, so this file is no longer part of it.", p.model);
    let file = listed.files.iter().find(|e| e.blob == blob).ok_or_else(gone)?;
    // (one file of several is named by its quantization)
    let one = Some(&file.path).filter(|f| f.to_ascii_lowercase().ends_with(".gguf")).and_then(|f| crate::gguf::quant_of(f));
    Ok(one.map_or(p.model.clone(), |q| format!("{}:{}", p.model, q.to_uppercase())))
}

#[derive(Default)]
pub(super) struct Health {
    around: Around,
    /// `glyd doctor`, which looks now, and what it found last.
    look: Option<Run>,
    found: Option<Value>,
    /// The mend that runs or ran last.
    mending: Option<Mending>,
    /// What `glyd update --check` found last.
    newest: Option<Value>,
}

struct Mending {
    name: String,
    run: Run,
    during: String,
    after: String,
}

/// A mend as a person is asked about it.
struct Asked {
    words: String,
    label: &'static str,
    /// What it is about: the yes has to carry the same.
    shown: Value,
    does: Does,
    /// What is said while it is done, and once it is. (What Glyd's command says is for a terminal: a person reads it here only where it failed.)
    during: String,
    after: String,
}

enum Does {
    /// Words of Glyd's command line; `update` is the command of the `glyd` beside this program.
    Runs(Vec<String>),
    Frees(Vec<Part>),
}

fn runs(words: &[&str]) -> Does {
    Does::Runs(words.iter().map(|w| w.to_string()).collect())
}

/// What turning on the background service means for the model of the window that does it. `moves`: it can go over to that one. `others`: the windows that share its service. `secs`: how long
/// the model took to load the last time (0: it is not known).
fn own_copy(moves: bool, others: usize, secs: f64) -> String {
    match (moves, others) {
        (true, 0) => {}
        (false, 0) => return "This window keeps its own copy of the model until you close it.".into(),
        _ => return "More than one window of Glyd Code is open, so they keep the copy of the model that they share. Once you've closed them all, Glyd Code uses it too.".into(),
    }
    let about = match secs {
        s if s <= 0.0 => String::new(),
        s if s < 100.0 => format!(", which takes about {} seconds", ((s / 5.0).ceil() * 5.0).max(5.0)),
        s => format!(", which takes about {} minutes", (s / 60.0).ceil()),
    };
    format!("Glyd Code uses it too then, so there's only one copy of the model. The model loads once more for that{about}.")
}

/// How long ago, in words.
fn ago(secs: u64) -> String {
    let (n, unit) = match secs {
        0..3600 => (secs / 60, "minute"),
        3600..86_400 => (secs / 3600, "hour"),
        _ => (secs / 86_400, "day"),
    };
    format!("{n} {unit}{} ago", if n == 1 { "" } else { "s" })
}

fn no(code: u16, why: &str) -> No {
    No::new(code, why)
}

impl Health {
    /// The background service as a test of another part has it.
    #[cfg(test)]
    pub(super) fn pretend(&mut self, b: Background) {
        self.around.background = Box::new(move || b.clone());
    }

    fn command(&self, words: &[String], file: Option<&Path>) -> Result<Command, No> {
        let own = std::env::current_exe().map_err(|e| no(500, &format!("glyd: {e}")))?;
        let beside = own.with_file_name(format!("glyd{}", std::env::consts::EXE_SUFFIX));
        let own = if words[0] == "update" && beside.is_file() { beside } else { own };
        let program = &self.around.program;
        let mut c = Command::new(program.first().unwrap_or(&own));
        c.args(program.iter().skip(1)).args(words);
        if words[0] == "service" {
            c.args(super::trying::file_named(file));
        }
        // (the person asks for it on their screen: this is not the agent's shell, whose key the service may have in its environment. And this service's lifeline is not theirs)
        c.env_remove(crate::code::WAY_KEY).env_remove(crate::code::LIFELINE);
        Ok(c)
    }

    /// The downloads that are not whole, as a screen lists them.
    fn downloads(&self) -> Vec<Value> {
        let now = now_secs();
        let one = |p: Part| {
            let old = ago(now.saturating_sub(p.written));
            let words = match (p.busy, p.left) {
                (true, _) => format!("{}, last active {old}. It may still be downloading, so Glyd leaves it alone.", gb(p.bytes)),
                (_, Some(left)) => format!("{} on disk, {} to go. Last active {old}.", gb(p.bytes), gb(left)),
                _ => format!("{}, started by another app. Last active {old}.", gb(p.bytes)),
            };
            json!({"file": p.file, "model": p.model, "words": words, "free": !p.busy, "resume": !p.busy && p.left.is_some()})
        };
        crate::unfinished::scan(&self.around.hub, now).into_iter().map(one).collect()
    }

    /// The models of which only a part is here. (One that is whole can have another revision's download beside it.)
    pub(super) fn begun(&self) -> Vec<String> {
        let whole = |model: &str| self.around.hub.join(crate::models::dir_of_repo(model)).join("refs/main").exists();
        crate::unfinished::scan(&self.around.hub, now_secs()).into_iter().map(|p| p.model).filter(|m| !whole(m)).collect()
    }

    /// What is found here: the checks, the service, the update and the downloads. `begin`: looked for again, where nobody looks now.
    fn state(&mut self, begin: bool) -> Result<Value, No> {
        if begin && self.look.is_none() {
            let words = ["doctor", "--json", "--no-logs"].map(str::to_string);
            self.look = Some(Run::start(self.command(&words, None)?, &self.around.papers, true)?);
        }
        let mut why = None;
        if self.look.as_mut().is_some_and(|l| l.over().is_some()) {
            let run = self.look.take().expect("it is there");
            // (its exit code says whether something is wrong here, not whether it looked)
            match serde_json::from_str::<Value>(&run.said.text()).ok().filter(|v| v["checks"].is_array()) {
                // (the checks and the service alone: the rest of what it prints is for a report)
                Some(v) => self.found = Some(json!({"checks": v["checks"], "background": v["background"], "version": v["glyd_engine"]})),
                None => why = Some(run.words().pop().unwrap_or_else(|| "The check ended without saying why.".into())),
            }
        }
        let found = self.found.clone().unwrap_or_default();
        let checks = || found["checks"].as_array().into_iter().flatten();
        // (a release that waits is nothing wrong: it has a place of its own)
        let wrong: Vec<Value> = checks().filter(|c| c["asks"] == true && c["id"] != "update").map(shown_wrong).collect();
        let fine: Vec<&Value> = checks().filter(|c| is_fine(c)).map(|c| &c["title"]).collect();
        let title = match (self.found.is_some(), wrong.len()) {
            (false, _) if why.is_some() => "Glyd couldn't check this computer".to_string(),
            (false, _) => "Checking this computer".into(),
            (_, 0) => "Everything is fine".into(),
            (_, 1) => "1 thing needs your attention".into(),
            (_, n) => format!("{n} things need your attention"),
        };
        Ok(json!({
            "object": "glyd.health",
            "running": self.look.is_some(),
            "why": why,
            "title": title,
            "wrong": wrong,
            "fine": fine,
            "downloads": self.downloads(),
            "update": self.update(),
            "login": self.found.as_ref().map(|f| login_words(&f["background"])),
            // (one that goes on while its window was closed)
            "mending": Some(self.progress()).filter(|m| m["running"] == true).map(|m| json!({"mend": m["mend"], "words": m["words"][0]})),
        }))
    }

    /// The version of this Glyd, whether a newer one is known, and the mend that comes next with its button's words; none where another program updates it.
    fn update(&self) -> Value {
        let own = env!("CARGO_PKG_VERSION");
        if let Some(to) = (self.around.staged)() {
            return json!({"words": format!("Glyd {to} is ready to install. You have {own}."), "mend": "install", "label": "Install"});
        }
        let Some(u) = &self.newest else {
            return json!({"words": format!("You have Glyd {own}."), "mend": "look", "label": "Check for updates"});
        };
        if u["later"] != true {
            return json!({"words": update_words(u), "mend": "look", "label": "Check again"});
        }
        match self.moves() {
            Ok(_) => json!({"words": update_words(u), "mend": "download", "label": "Download"}),
            Err(how) => json!({"words": format!("{} {}", update_words(u), how.why()), "mend": null, "label": null}),
        }
    }

    /// What the last look for an update found, where `glyd update` moves this Glyd. Err: nobody looked, or another program updates it, and how.
    fn moves(&self) -> Result<&Value, No> {
        let u = self.newest.as_ref().ok_or_else(|| no(409, "Check for updates first."))?;
        match (u["moves"] == true, u["by"].as_str(), u["command"].as_str()) {
            (true, ..) => Ok(u),
            (_, Some(by), Some(c)) => Err(no(409, &format!("This Glyd was installed with {by}, which also updates it: {c}"))),
            _ => Err(no(409, "This Glyd wasn't installed with Glyd's installer, so it can't be updated from here.")),
        }
    }

    /// What the mend `name` would do now, for the person's yes.
    fn asked(&self, name: &str, v: &Value) -> Result<Asked, No> {
        let around = &self.around;
        let mended = |id: &str| {
            let checks = self.found.as_ref().and_then(|f| f["checks"].as_array());
            checks.into_iter().flatten().find(|c| c["mend"]["name"] == id).map(|c| c["mend"].clone())
        };
        Ok(match name {
            "start" => {
                let b = (around.background)();
                if b.running {
                    return Err(no(409, "The background service is already running."));
                }
                if b.login.is_none() {
                    return Err(no(409, "The background service isn't set up. Turn on \"Start when I log in\" to set it up."));
                }
                let words = format!("Start Glyd in the background, on port {}? Other apps on this computer can then use your models.", b.port);
                Asked {
                    words,
                    label: "Start",
                    shown: json!({"port": b.port}),
                    does: runs(&["service", "start"]),
                    during: "Starting Glyd in the background".into(),
                    after: "Glyd is running in the background.".into(),
                }
            }
            "login" => {
                let on = v["on"].as_bool().ok_or_else(|| no(400, "\"on\": true or false"))?;
                let b = (around.background)();
                let (words, label, does) = match (b.login, on) {
                    (Some(now), _) if now == on => {
                        return Err(no(409, if on { "It already starts when you log in." } else { "It doesn't start when you log in." }))
                    }
                    (None, false) => return Err(no(409, "It doesn't start when you log in.")),
                    (None, true) => (
                        format!(
                            "Set up Glyd to start when you log in? It starts now too, and other apps on this computer can use your models on port {}.",
                            b.port
                        ),
                        "Set up",
                        runs(&["service", "install"]),
                    ),
                    (_, true) => ("Start Glyd in the background each time you log in?".into(), "Turn on", runs(&["service", "login", "on"])),
                    (_, false) => {
                        ("Stop starting Glyd when you log in? If it's running now, it keeps running.".into(), "Turn off", runs(&["service", "login", "off"]))
                    }
                };
                let after = match (b.login, on) {
                    (None, _) => "Glyd is set up. It's running now, and starts each time you log in.",
                    (_, true) => "Glyd now starts each time you log in.",
                    _ => "Glyd no longer starts when you log in.",
                };
                let shown = json!({"on": on, "installed": b.login.is_some(), "port": b.port});
                Asked { words, label, shown, does, during: "One moment".into(), after: after.into() }
            }
            "kernels" => {
                let m = mended("kernels").ok_or_else(|| no(409, "Nothing is missing for this graphics card."))?;
                let (package, bytes) = (m["package"].as_str().unwrap_or(""), m["bytes"].as_u64().unwrap_or(0));
                let words =
                    format!("Download the files Glyd needs for this graphics card ({})? They come from Glyd's own release, and Glyd checks them.", gb(bytes));
                Asked {
                    words,
                    label: "Download",
                    shown: json!({"package": package, "bytes": bytes}),
                    does: runs(&["backend", "fetch", package]),
                    during: format!("Downloading {}", gb(bytes)),
                    after: "The files for this graphics card are ready.".into(),
                }
            }
            "downloads" => {
                let names: Vec<&str> = v["files"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                let here = crate::unfinished::scan(&around.hub, now_secs());
                let picked: Vec<Part> = here.into_iter().filter(|p| !p.busy && names.contains(&p.file.as_str())).collect();
                if names.is_empty() || picked.len() != names.len() {
                    return Err(no(409, "These downloads have changed since you saw them, or one of them is active again. Check again."));
                }
                let each: Vec<String> =
                    picked.iter().map(|p| format!("{}, {}, last active {}", p.model, gb(p.bytes), ago(now_secs().saturating_sub(p.written)))).collect();
                let words = format!(
                    "Remove {} and free up {}? {}. If you want it later, the download starts over.",
                    if picked.len() == 1 { "this unfinished download" } else { "these unfinished downloads" },
                    gb(picked.iter().map(|p| p.bytes).sum()),
                    each.join("; ")
                );
                Asked { words, label: "Remove", shown: json!({"files": picked}), does: Does::Frees(picked), during: String::new(), after: String::new() }
            }
            "resume" => {
                let here = crate::unfinished::scan(&around.hub, now_secs());
                let p = here.into_iter().find(|p| p.file == v["file"] && !p.busy).ok_or_else(|| no(409, "This download has changed since you saw it."))?;
                let left = p.left.ok_or_else(|| no(409, "Another app started this download. Continue it there."))?;
                let name = (around.named)(&p).map_err(|why| no(409, &why))?;
                let words = format!("Continue downloading {}? There's {} to go.", p.model, gb(left));
                let shown = json!({"file": p.file, "left": left, "model": name});
                Asked {
                    words,
                    label: "Resume",
                    shown,
                    does: runs(&["pull", &name]),
                    during: format!("Downloading {}", p.model),
                    after: format!("{} is downloaded.", p.model),
                }
            }
            "install" => {
                // (one that is downloaded is Glyd's own to put in place, whether or not anybody looked for a newer one since)
                let to = (around.staged)().ok_or_else(|| self.moves().err().unwrap_or_else(|| no(409, "Download it first.")))?;
                let own = env!("CARGO_PKG_VERSION");
                let service = (around.background)().running;
                let mut words = format!("Install Glyd {to} in place of {own}? Close Glyd Code and open it again afterward to use the new version.");
                if service {
                    words += " The background service restarts on its own once it isn't answering anyone.";
                }
                let restarts: &[&str] = if service { &["Glyd Code", "the background service"] } else { &["Glyd Code"] };
                Asked {
                    words,
                    label: "Install",
                    shown: json!({"version": to, "from": own, "restarts": restarts}),
                    does: runs(&["update", &to]),
                    during: format!("Installing Glyd {to}"),
                    after: format!("Glyd {to} is installed. Close Glyd Code and open it again to use it."),
                }
            }
            "download" => {
                let u = self.moves()?;
                let to = u["newest"].as_str().filter(|_| u["later"] == true).ok_or_else(|| no(409, "You have the latest Glyd."))?;
                if (around.staged)().as_deref() == Some(to) {
                    return Err(no(409, "It's already downloaded."));
                }
                let size = u["bytes"].as_u64().map_or("size unknown".into(), gb);
                let words = format!(
                    "Download Glyd {to} ({size}, plus the files for this graphics card)? Glyd checks it, and you keep using {} until you install the new version.",
                    env!("CARGO_PKG_VERSION")
                );
                Asked {
                    words,
                    label: "Download",
                    shown: json!({"version": to, "bytes": u["bytes"]}),
                    does: runs(&["update", "--download", to]),
                    during: format!("Downloading Glyd {to}"),
                    after: format!("Glyd {to} is downloaded and ready to install."),
                }
            }
            _ => return Err(no(400, "\"mend\": start, login, kernels, downloads, resume, look, download or install")),
        })
    }

    /// How far the mend is that runs or ran last.
    fn progress(&mut self) -> Value {
        let Some(m) = self.mending.as_mut() else { return json!({"object": "glyd.mend", "mend": null, "running": false}) };
        let over = m.run.over();
        let words = match over {
            // (a download says how far it is)
            None => vec![m.run.words().into_iter().rfind(|l| l.contains("% (") && l.ends_with(')')).unwrap_or_else(|| m.during.clone())],
            Some(true) => vec![m.after.clone()],
            Some(false) => m.run.words(),
        };
        let mut v = json!({"object": "glyd.mend", "mend": m.name, "running": over.is_none(), "done": over == Some(true), "words": words});
        if m.name == "look" && over.is_some() {
            // (what is known of the newest stays where a look comes back with nothing)
            match serde_json::from_str::<Value>(&m.run.said.text()) {
                Ok(u) => {
                    v["words"] = json!([update_words(&u)]);
                    v["update"] = u.clone();
                    self.newest = Some(u);
                }
                Err(_) => v["done"] = json!(false),
            }
        }
        v
    }

    fn mend(&mut self, v: &Value, file: Option<&Path>) -> Result<Value, No> {
        let now = self.progress();
        let Some(name) = v["mend"].as_str() else { return Ok(now) };
        if now["running"] == true {
            return Err(no(409, "Glyd is busy with something else here. Try again in a moment."));
        }
        // (a look changes nothing: it is not asked about)
        if name == "look" {
            let words = ["update", "--check", "--json"].map(str::to_string);
            let run = Run::start(self.command(&words, None)?, &self.around.papers, false)?;
            self.mending = Some(Mending { name: name.into(), run, during: "Checking for updates".into(), after: String::new() });
            return Ok(self.progress());
        }
        let a = self.asked(name, v)?;
        if v["yes"] != a.shown {
            return Ok(json!({
                "object": "glyd.mend", "mend": name, "running": false, "ask": true, "changed": !v["yes"].is_null(),
                "words": [a.words], "label": a.label, "shown": a.shown,
            }));
        }
        match a.does {
            Does::Frees(parts) => {
                let (n, bytes) = crate::unfinished::free(&self.around.hub, &parts, now_secs()).map_err(|why| no(409, &why))?;
                let left = match parts.len() - n {
                    0 => String::new(),
                    more => format!(" {more} couldn't be removed because something is using it."),
                };
                self.mending = None;
                Ok(json!({"object": "glyd.mend", "mend": name, "running": false, "done": n > 0, "words": [format!("Freed up {}.{left}", gb(bytes))]}))
            }
            Does::Runs(words) => {
                let run = Run::start(self.command(&words, file)?, &self.around.papers, false)?;
                self.mending = Some(Mending { name: name.into(), run, during: a.during, after: a.after });
                Ok(self.progress())
            }
        }
    }

    /// The last lines of the newest logs: Glyd's own, without what people wrote or were answered, and without a key, a token or a folder of theirs.
    fn logs(&self, secrets: &[String]) -> Value {
        let home = crate::os::home().to_string_lossy().into_owned();
        let mut room = LINES;
        let mut files = Vec::new();
        for (name, lines) in crate::doctor::recent_logs(&self.around.logs, FILES, 4 * LINES) {
            let shown: Vec<Option<String>> = lines.iter().map(|l| own_words(l)).collect();
            let out = shown.iter().filter(|l| l.is_none()).count();
            let mut lines: Vec<String> =
                shown.into_iter().flatten().map(|l| crate::doctor::no_home_paths(&crate::doctor::redact_with(&l, &home, secrets))).collect();
            let from = lines.len().saturating_sub(room);
            lines.drain(..from);
            room -= lines.len();
            files.push(json!({"name": name, "lines": lines, "left_out": out}));
        }
        json!({"object": "glyd.logs", "files": files})
    }
}

/// Whether a finding is good news that means something to a person. (Doctor has more lines that ask nothing: what is not here, and how Glyd works.)
fn is_fine(c: &Value) -> bool {
    const TOLD: [&str; 9] = ["gpu", "driver", "kernels", "ram", "commit", "plan", "cache", "models", "hub"];
    // (the line of a Mac's own graphics is a note, and all is well with it)
    c["asks"] != true && TOLD.iter().any(|id| c["id"] == *id) && (c["status"] == "ok" || c["id"] == "gpu")
}

/// A finding that asks something of a person, as a screen shows it: `words`, and its one button (`mend`, `label`) or what they can do themselves. `detail`: what doctor's line says,
/// for those who know.
fn shown_wrong(c: &Value) -> Value {
    let (mend, label) = match c["mend"]["name"].as_str() {
        Some("start") => (Some("start"), "Start"),
        Some("kernels") => (Some("kernels"), "Download"),
        Some("downloads") => (Some("downloads"), "Show"),
        _ => (None, ""),
    };
    let detail = [&c["found"], &c["fix"]].iter().filter_map(|t| t.as_str()).collect::<Vec<_>>().join(". ");
    json!({"id": c["id"], "title": c["title"], "words": c["wrong"], "todo": c["todo"], "detail": detail, "mend": mend, "label": mend.map(|_| label)})
}

/// Whether Glyd starts at login, from what doctor found of the service.
fn login_words(b: &Value) -> Value {
    let on = b["login"] == true;
    let words = match (on, b["running"] == true) {
        (true, _) => "Glyd starts in the background each time you log in, so other apps can use your models.",
        (_, true) => "Glyd is running in the background now, but doesn't start when you log in.",
        _ => "Keeps Glyd running in the background so other apps can use your models. Glyd Code works without it.",
    };
    json!({"on": on, "words": words})
}

/// What a look for an update found, in a sentence.
fn update_words(u: &Value) -> String {
    let (own, to) = (u["installed"].as_str().unwrap_or(""), u["newest"].as_str());
    match (to, u["later"] == true, u["staged"].as_str()) {
        (Some(to), true, Some(staged)) if staged == to => format!("Glyd {to} is available and already downloaded. You have {own}."),
        (Some(to), true, _) => format!("Glyd {to} is available. You have {own}."),
        (Some(_), false, _) => format!("You have the latest version, Glyd {own}."),
        _ => format!("You have Glyd {own}. Couldn't check for a newer one: {}", u["why"].as_str().unwrap_or("no reason was given")),
    }
}

/// The line `l` of a log as a person is shown it. None: it is not of a kind that is known here, or it holds what somebody wrote or was answered.
fn own_words(l: &str) -> Option<String> {
    let l = crate::ui::clean(l);
    let l = l.trim_end();
    // (a request's and an answer's body: --enable-log-requests, --enable-log-outputs)
    if l.starts_with("glyd: request id=") || l.starts_with("glyd: output id=") {
        return None;
    }
    let glyds = ["glyd: ", "glyd service: ", "Ready in ", "Plan: ", "Up to ", "Drafting ", "Guessed tokens ", "Conversations that leave "];
    if !glyds.iter().any(|g| l.starts_with(g)) && !l.contains(" is served at http") {
        return None;
    }
    // (lines whose end is another's: a request's error, the name of a field, what a tool or its server said)
    const OTHERS: [&str; 6] = [
        "a request failed: ",
        "has a field this server does not know, ",
        ": tool ",
        "glyd: tool server ",
        "was not handed over: ",
        "shared file was not read: ",
    ];
    let end = OTHERS.iter().filter_map(|o| l.find(o).map(|at| (at, at + o.len()))).min().map(|(_, end)| end);
    let cut: String = l[..end.unwrap_or(l.len())].chars().take(WIDE).collect();
    Some(if cut.len() < l.len() { format!("{} ...", cut.trim_end().trim_end_matches([':', ','])) } else { cut })
}

impl Server {
    pub(super) fn health(&self) -> std::sync::MutexGuard<'_, Health> {
        self.health.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `{"do": "health"}`: what was found, and whether it is looked for now; `"begin": true` looks again.
    pub(super) fn show_health(&self, v: &Value) -> Result<Value, No> {
        self.health().state(v["begin"] == true)
    }

    /// `{"do": "mend"}`: how far the last mend is; with `"mend"` what that one would do, and with that as `"yes"` it is done.
    pub(super) fn mend(&self, v: &Value) -> Result<Value, No> {
        let file = self.models().place.clone();
        let mut said = self.health().mend(v, file.as_deref())?;
        // (a window of Glyd Code goes over to the background service that it turns on: `Towards::goes_over`)
        let turns_on = v["mend"] == "start" || v["mend"] == "login" && v["on"] == true && said["shown"]["installed"] != true;
        if self.models().agent && said["ask"] == true && turns_on {
            let secs = self.pool.loaded_keys().iter().filter_map(|k| self.pool.last_load(k)).fold(0.0, f64::max);
            let others = self.windows.get().map_or(0, |w| w.others());
            if let Some(l) = said["words"].as_array_mut() {
                l.push(own_copy(v["moves"] == true, others, secs).into());
            }
        }
        Ok(said)
    }

    /// `{"do": "logs"}`.
    pub(super) fn last_logs(&self) -> Result<Value, No> {
        let mut secrets = crate::doctor::secrets();
        secrets.push(self.secret.clone());
        secrets.extend(self.key.clone());
        Ok(self.health().logs(&secrets))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{live_with, Fakes, SECRET};
    use super::*;

    #[test]
    fn a_window_is_told_that_its_model_loads_once_more() {
        let goes = |secs: f64| own_copy(true, 0, secs);
        assert!(goes(0.0).ends_with("loads once more for that."));
        assert!(goes(2.1).ends_with("about 5 seconds.") && goes(31.0).ends_with("about 35 seconds.") && goes(130.0).ends_with("about 3 minutes."));
        // (one that does not go over is promised nothing of the kind)
        assert!(own_copy(false, 0, 9.0).contains("keeps its own copy") && own_copy(true, 1, 9.0).contains("Once you've closed them all"));
        assert_eq!(own_copy(false, 1, 9.0), own_copy(true, 1, 9.0));
    }

    #[test]
    fn a_time_is_said_as_a_person_says_it() {
        assert_eq!([60, 7200, 90_000, 3 * 86_400].map(ago), ["1 minute ago", "2 hours ago", "1 day ago", "3 days ago"]);
    }

    /// Of a log only what Glyd says of itself is shown: no question and no answer, no line that is not known, and of a line that ends in another's words the beginning.
    #[test]
    fn a_line_of_a_log_holds_nothing_that_somebody_wrote() {
        let asked = crate::server::logs::request_line("7", "POST", "/v1/chat/completions", br#"{"messages":[{"content":"my diary"}]}"#, "", 2048);
        let said = crate::server::logs::output_line("7", Some(200), br#"{"content":"dear diary"}"#, 2048);
        for l in [&asked, &said, "my diary, second line", "thread 'main' panicked at x.rs:1: byte 3 of `my diary`", "", "{\"content\": \"diary\"}"] {
            assert_eq!(own_words(l), None, "{l}");
        }
        for (l, want) in [
            ("glyd: a request failed: the tool's answer was `my diary`", "glyd: a request failed ..."),
            (
                "glyd: a chat request has a field this server does not know, \"diary\": it has no effect",
                "glyd: a chat request has a field this server does not know ...",
            ),
            ("glyd: tool server notes: opened my diary", "glyd: tool server ..."),
            ("glyd: a chat: tool read of notes: ok in 3 ms, 9 bytes", "glyd: a chat: tool ..."),
            ("glyd: GPU memory taken by another process: 512 MiB", "glyd: GPU memory taken by another process: 512 MiB"),
            ("glyd service: a/x did not load for want of GPU memory", "glyd service: a/x did not load for want of GPU memory"),
            ("a/x is served at http://127.0.0.1:1: the chat page at /", "a/x is served at http://127.0.0.1:1: the chat page at /"),
            ("Ready in 3 s: \u{1b}[31mx", "Ready in 3 s: [31mx"),
        ] {
            assert_eq!(own_words(l).as_deref(), Some(want));
        }
        assert!(own_words(&format!("glyd: {}", "x".repeat(9000))).unwrap().len() < WIDE + 8);
    }

    /// A service with a stand-in for what is around it: Glyd's own program, whose words are written down, the Hub's folder, the logs and the service of the account.
    #[cfg(unix)]
    struct Place {
        dir: PathBuf,
        addr: SocketAddr,
        sv: Arc<Server>,
        now: Arc<Mutex<(Background, Option<String>)>>,
    }

    #[cfg(unix)]
    impl Drop for Place {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[cfg(unix)]
    impl Place {
        fn new() -> Place {
            let dir = std::env::temp_dir().join(format!("glyd-health-{}-{}", std::process::id(), random_hex(6)));
            for d in ["hub", "logs"] {
                std::fs::create_dir_all(dir.join(d)).unwrap();
            }
            let at = dir.display();
            let script = format!(
                r#"echo "$@" >> '{at}/ran'; [ -n "$GLYD_CODE_KEY$GLYD_ENDS_WITH_STDIN" ] && echo "an environment of another's" >> '{at}/ran'
case "$1 $2" in
  "doctor --json") cat '{at}/doctor' 2>/dev/null || {{ echo "glyd: no doctor here" >&2; exit 1; }}; exit 1;;
  "update --check") cat '{at}/look' 2>/dev/null || exit 1;;
  "update --download") echo "Downloading Glyd: 10% (10 MB of 105 MB)"; echo "Downloading Glyd: 40% (42 MB of 105 MB, 3s left)"; while [ ! -e '{at}/go' ]; do sleep 0.02; done; echo "==> glyd $3 is downloaded and checked";;
  "service login") echo "glyd: the system would not change it" >&2; exit 1;;
  *) echo "==> done: $*";;
esac
"#
            );
            std::fs::write(dir.join("glyd.sh"), script).unwrap();
            let (addr, sv) = live_with(&Fakes::new(), None, None, true, Models::default());
            let now = Arc::new(Mutex::new((Background { port: 11434, running: false, login: None }, None)));
            let (one, two) = (now.clone(), now.clone());
            sv.health().around = Around {
                program: vec!["sh".into(), dir.join("glyd.sh")],
                hub: dir.join("hub"),
                logs: dir.join("logs"),
                papers: dir.join("papers"),
                background: Box::new(move || one.lock().unwrap().0.clone()),
                staged: Box::new(move || two.lock().unwrap().1.clone()),
                named: Box::new(|p| Ok(format!("{}:Q4_K_M", p.model))),
            };
            Place { dir, addr, sv, now }
        }

        fn ask(&self, body: Value) -> (u16, Value) {
            let body = body.to_string();
            let auth = control_auth(SECRET, self.addr.port(), "POST", SETTINGS, &body, now_secs());
            let (code, text) = send_as(self.addr, "POST", SETTINGS, Some(&body), None, Some(&auth), Duration::from_secs(20)).unwrap();
            (code, serde_json::from_str(&text).unwrap())
        }

        fn why(&self, body: Value, code: u16) -> String {
            let (got, v) = self.ask(body.clone());
            assert_eq!(got, code, "{body}: {v}");
            v["error"]["message"].as_str().unwrap().to_string()
        }

        /// The answer to `body` once nothing runs any more.
        fn end(&self, body: Value) -> Value {
            for _ in 0..500 {
                let (code, v) = self.ask(body.clone());
                assert_eq!(code, 200, "{v}");
                if v["running"] == false {
                    return v;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            panic!("{body} runs on");
        }

        fn ran(&self) -> Vec<String> {
            std::fs::read_to_string(self.dir.join("ran")).unwrap_or_default().lines().map(str::to_string).collect()
        }

        fn put(&self, file: &str, text: &str) {
            let at = self.dir.join(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, text).unwrap();
        }

        fn background(&self, running: bool, login: Option<bool>) {
            self.now.lock().unwrap().0 = Background { port: 11434, running, login };
        }

        /// The mend `body` asked for: nothing is done yet. Then with the yes to what was shown, to its end.
        fn mended(&self, body: Value) -> (Value, Value) {
            let before = self.ran();
            let (code, asked) = self.ask(body.clone());
            assert_eq!((code, &asked["ask"], &asked["running"], &asked["changed"]), (200, &json!(true), &json!(false), &json!(false)), "{asked}");
            assert!(asked["words"][0].as_str().unwrap().ends_with(['.', '?']) && !asked["label"].as_str().unwrap().is_empty(), "{asked}");
            // (a yes to something else is no yes)
            let with = |yes: Value| {
                let mut b = body.clone();
                b["yes"] = yes;
                b
            };
            for other in [json!(true), json!({}), json!({"version": "0.0.1"})] {
                let (code, again) = self.ask(with(other));
                assert_eq!((code, &again["ask"], &again["changed"], &again["shown"]), (200, &json!(true), &json!(true), &asked["shown"]), "{again}");
            }
            assert_eq!(self.ran(), before, "nothing before the yes");
            let (code, v) = self.ask(with(asked["shown"].clone()));
            assert_eq!(code, 200, "{v}");
            (asked, if v["running"] == true { self.end(json!({"do": "mend"})) } else { v })
        }
    }

    #[cfg(unix)]
    const DOCTOR: &str = r#"{"glyd_engine": "0.0.0", "environment": [{"name": "HF_HOME", "value": "/secret"}], "background": {"port": 11434, "running": true, "login": true},
        "checks": [
            {"id": "hub", "title": "Hugging Face", "status": "ok", "asks": false, "wrong": null, "todo": null, "found": "x", "fix": null, "mend": null},
            {"id": "gpu", "title": "Graphics card", "status": "note", "asks": false, "wrong": null, "todo": null, "found": "Apple M4", "fix": "x", "mend": null},
            {"id": "cublas", "title": "cuBLAS", "status": "ok", "asks": false, "wrong": null, "todo": null, "found": "x", "fix": null, "mend": null},
            {"id": "ram", "title": "Memory", "status": "note", "asks": false, "wrong": null, "todo": null, "found": "little", "fix": "x", "mend": null},
            {"id": "kernels", "title": "x", "status": "fail", "asks": true, "wrong": "It is missing.", "todo": null, "found": "y", "fix": null,
             "mend": {"name": "kernels", "package": "cuda13-ada", "bytes": 21000000}},
            {"id": "cache", "title": "Disk", "status": "note", "asks": true, "wrong": "It is nearly full.", "todo": "Make room.", "found": "3 GB free", "fix": "Free space", "mend": null},
            {"id": "update", "title": "Version", "status": "note", "asks": true, "wrong": "It waits.", "todo": null, "found": "z", "fix": "w", "mend": {"name": "install", "version": "9"}}
        ]}"#;

    #[cfg(unix)]
    fn release(more: &str) -> String {
        format!(
            r#"{{"installed":"0.48.0","newest":"9.9.9","later":true,"staged":null,"bytes":105000000,"moves":true,"by":null,"command":null,"why":null{more}}}"#
        )
    }

    #[test]
    #[cfg(unix)]
    fn what_doctor_finds_is_shown_and_looked_for_again() {
        let p = Place::new();
        let (_, v) = p.ask(json!({"do": "health"}));
        assert_eq!((&v["object"], &v["running"], &v["wrong"], &v["login"]), (&json!("glyd.health"), &json!(false), &json!([]), &Value::Null), "{v}");
        assert_eq!((&v["title"], &v["update"]["mend"]), (&json!("Checking this computer"), &json!("look")));
        assert!(p.ran().is_empty(), "only where it is asked for");
        // a doctor that says nothing is said
        // (it may have ended by the first answer, which then says what came of it)
        let (_, begun) = p.ask(json!({"do": "health", "begin": true}));
        let v = if begun["running"] == true { p.end(json!({"do": "health"})) } else { begun };
        assert_eq!((&v["why"], &v["title"]), (&json!("no doctor here"), &json!("Glyd couldn't check this computer")));
        p.put("doctor", DOCTOR);
        p.ask(json!({"do": "health", "begin": true}));
        let v = p.end(json!({"do": "health"}));
        assert_eq!((&v["title"], &v["why"], &v["login"]["on"]), (&json!("2 things need your attention"), &Value::Null, &json!(true)), "{v}");
        // (what is not here, and what is short but asks nothing, is not called fine)
        assert_eq!(v["fine"], json!(["Hugging Face", "Graphics card"]));
        let one = &v["wrong"][0];
        assert_eq!((&one["words"], &one["mend"], &one["label"], &one["todo"]), (&json!("It is missing."), &json!("kernels"), &json!("Download"), &Value::Null));
        let two = &v["wrong"][1];
        assert_eq!(
            (&two["mend"], &two["label"], &two["todo"], &two["detail"]),
            (&Value::Null, &Value::Null, &json!("Make room."), &json!("3 GB free. Free space"))
        );
        assert!(!v.to_string().contains("secret"), "the checks alone: {v}");
        assert_eq!(p.ran(), ["doctor --json --no-logs", "doctor --json --no-logs"]);
    }

    #[test]
    #[cfg(unix)]
    fn a_mend_says_what_it_does_and_does_what_was_shown() {
        let p = Place::new();
        // the service: started where it is set up, set up where start at login is turned on
        p.background(false, Some(true));
        let (asked, v) = p.mended(json!({"do": "mend", "mend": "start"}));
        assert_eq!((&asked["shown"], &v["done"], &v["words"]), (&json!({"port": 11434}), &json!(true), &json!(["Glyd is running in the background."])));
        p.background(false, None);
        let (asked, _) = p.mended(json!({"do": "mend", "mend": "login", "on": true}));
        assert!(asked["words"][0].as_str().unwrap().contains("start when you log in"), "{asked}");
        // (what came of it is said, a failure too)
        p.background(true, Some(true));
        let (_, v) = p.mended(json!({"do": "mend", "mend": "login", "on": false}));
        assert_eq!((&v["done"], &v["words"]), (&json!(false), &json!(["the system would not change it"])));
        // the kernels that doctor misses
        p.put("doctor", DOCTOR);
        p.ask(json!({"do": "health", "begin": true}));
        p.end(json!({"do": "health"}));
        let (asked, _) = p.mended(json!({"do": "mend", "mend": "kernels"}));
        assert!(asked["words"][0].as_str().unwrap().contains("21 MB"), "{asked}");
        assert_eq!(p.ran(), ["service start", "service install", "service login off", "doctor --json --no-logs", "backend fetch cuda13-ada"]);
        // what has changed between the question and the yes is asked anew
        p.background(false, Some(true));
        let old = p.ask(json!({"do": "mend", "mend": "start"})).1["shown"].clone();
        p.now.lock().unwrap().0.port = 11500;
        let (_, again) = p.ask(json!({"do": "mend", "mend": "start", "yes": old}));
        assert_eq!((&again["ask"], &again["changed"], &again["shown"]), (&json!(true), &json!(true), &json!({"port": 11500})));
        assert_eq!(p.ran().len(), 5);
    }

    #[test]
    #[cfg(unix)]
    fn an_update_is_looked_for_downloaded_and_put_in_place() {
        let p = Place::new();
        assert!(p.why(json!({"do": "mend", "mend": "download"}), 409).contains("Check for updates first"));
        // a look that fails is said, and is no news
        p.ask(json!({"do": "mend", "mend": "look"}));
        assert_eq!(p.end(json!({"do": "mend"}))["done"], false);
        p.put("look", &release(""));
        p.ask(json!({"do": "mend", "mend": "look"}));
        let v = p.end(json!({"do": "mend"}));
        assert_eq!((&v["done"], &v["words"]), (&json!(true), &json!(["Glyd 9.9.9 is available. You have 0.48.0."])));
        let next = |p: &Place| p.ask(json!({"do": "health"})).1["update"].clone();
        assert_eq!(next(&p), json!({"words": "Glyd 9.9.9 is available. You have 0.48.0.", "mend": "download", "label": "Download"}));
        // the download, with its size; nothing else beside it
        let (_, asked) = p.ask(json!({"do": "mend", "mend": "download"}));
        assert_eq!(asked["shown"], json!({"version": "9.9.9", "bytes": 105_000_000}));
        assert!(asked["words"][0].as_str().unwrap().contains("105 MB"), "{asked}");
        let (_, v) = p.ask(json!({"do": "mend", "mend": "download", "yes": asked["shown"]}));
        assert!(v["running"] == true && v["words"][0].as_str().unwrap().starts_with("Downloading Glyd"), "{v}");
        p.background(false, Some(true));
        assert!(p.why(json!({"do": "mend", "mend": "start"}), 409).contains("busy with something else"));
        assert!(p.why(json!({"do": "mend", "mend": "look"}), 409).contains("busy with something else"));
        // (what it is, until it has said how far it is)
        let mut seen: Vec<Value> = Vec::new();
        while seen.last().is_none_or(|w| w == "Downloading Glyd 9.9.9" || w == "Downloading Glyd: 10% (10 MB of 105 MB)") && seen.len() < 500 {
            std::thread::sleep(Duration::from_millis(20));
            let mending = p.ask(json!({"do": "health"})).1["mending"].clone();
            assert_eq!(mending["mend"], "download");
            seen.push(mending["words"].clone());
        }
        assert_eq!(seen.last().unwrap(), "Downloading Glyd: 40% (42 MB of 105 MB, 3s left)");
        p.put("go", "");
        assert_eq!(p.end(json!({"do": "mend"}))["words"], json!(["Glyd 9.9.9 is downloaded and ready to install."]));
        // in place: what restarts is said and is part of the yes
        assert!(p.why(json!({"do": "mend", "mend": "install"}), 409).contains("Download it first"));
        p.now.lock().unwrap().1 = Some("9.9.9".into());
        assert!(p.why(json!({"do": "mend", "mend": "download"}), 409).contains("already downloaded"));
        assert_eq!((&next(&p)["mend"], &next(&p)["label"]), (&json!("install"), &json!("Install")));
        let old = p.ask(json!({"do": "mend", "mend": "install"})).1;
        assert_eq!(old["shown"]["restarts"], json!(["Glyd Code"]));
        p.background(true, Some(true));
        assert_eq!(p.ask(json!({"do": "mend", "mend": "install", "yes": old["shown"]})).1["changed"], true, "the service restarts now too");
        let (asked, v) = p.mended(json!({"do": "mend", "mend": "install"}));
        let words = asked["words"][0].as_str().unwrap();
        assert!(words.contains("Close Glyd Code and open it again") && words.contains("background service restarts"), "{words}");
        assert_eq!(asked["shown"]["restarts"], json!(["Glyd Code", "the background service"]));
        assert!(v["words"][0].as_str().unwrap().contains("Close Glyd Code and open it again"), "{v}");
        assert_eq!(p.ran(), ["update --check --json", "update --check --json", "update --download 9.9.9", "update 9.9.9"]);
        // (one that doctor finds downloaded needs no look first)
        let q = Place::new();
        q.now.lock().unwrap().1 = Some("9.9.9".into());
        assert_eq!(q.ask(json!({"do": "mend", "mend": "install"})).1["shown"]["version"], "9.9.9");
        // a Glyd that another program installed is that program's to update
        p.now.lock().unwrap().1 = None;
        p.put("look", &release("").replace(r#""moves":true,"by":null,"command":null"#, r#""moves":false,"by":"Homebrew","command":"brew upgrade glyd""#));
        p.ask(json!({"do": "mend", "mend": "look"}));
        p.end(json!({"do": "mend"}));
        let brew = next(&p);
        assert!(
            brew["mend"].is_null()
                && brew["words"].as_str().unwrap().ends_with("This Glyd was installed with Homebrew, which also updates it: brew upgrade glyd"),
            "{brew}"
        );
        for m in ["download", "install"] {
            assert!(p.why(json!({"do": "mend", "mend": m}), 409).contains("This Glyd was installed with Homebrew, which also updates it: brew upgrade glyd"));
        }
    }

    /// An update goes on to its end where this service ends in the middle of it, and says what it says meanwhile.
    #[test]
    #[cfg(unix)]
    fn a_mend_goes_on_without_the_service() {
        let dir = std::env::temp_dir().join(format!("glyd-health-{}-{}", std::process::id(), random_hex(6)));
        std::fs::create_dir_all(&dir).unwrap();
        let at = dir.display();
        let command = |more: &str| {
            let mut c = Command::new("sh");
            // (as a program ends that cannot write any more)
            c.args(["-c", &format!("set -e; echo one; while [ ! -e '{at}/go' ]; do sleep 0.02; done; echo two; echo three >&2; {more}")]);
            c
        };
        let mend = Run::start(command(&format!("touch '{at}/whole'")), &dir, false).unwrap();
        let mut look = Run::start(command(&format!("touch '{at}/looked'")), &dir, true).unwrap();
        assert_eq!(look.over(), None);
        assert!(std::fs::read_dir(&dir).unwrap().next().is_none(), "no file with a name");
        let id = look.child.id() as i32;
        drop((mend, look));
        assert_ne!(unsafe { libc::kill(id, 0) }, 0, "a look that nobody waits for ends");
        std::fs::write(dir.join("go"), "").unwrap();
        let since = Instant::now();
        while !dir.join("whole").exists() {
            assert!(since.elapsed() < Duration::from_secs(20), "it did not go on");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!dir.join("looked").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(unix)]
    fn downloads_that_were_cut_off_go_or_go_on() {
        let p = Place::new();
        let put = |file: &str, bytes: usize, days: u64| {
            p.put(&format!("hub/{file}"), &"x".repeat(bytes));
            let f = std::fs::OpenOptions::new().write(true).open(p.dir.join("hub").join(file)).unwrap();
            f.set_modified(std::time::SystemTime::now() - Duration::from_secs(days * 86_400 + 60)).unwrap();
        };
        let (ours, theirs, busy) = ("models--org--a/blobs/aa.incomplete", "models--org--b/blobs/bb.incomplete", "models--org--c/blobs/cc.incomplete");
        put(ours, 9000, 3);
        put("models--org--a/blobs/aa.ranges", 0, 3);
        put(theirs, 5000, 2);
        put(busy, 100, 0);
        put("models--org--a/blobs/whole", 10, 9);
        let v = p.ask(json!({"do": "health"})).1;
        // (whole models may have another revision's download beside them)
        p.put("hub/models--org--b/refs/main", "x");
        let mut begun = p.sv.health.lock().unwrap_or_else(|e| e.into_inner()).begun();
        begun.sort();
        assert_eq!(begun, ["org/a", "org/c"]);
        let of = |file: &str| v["downloads"].as_array().unwrap().iter().find(|d| d["file"] == file).unwrap().clone();
        assert_eq!(
            [&of(ours)["free"], &of(ours)["resume"], &of(theirs)["free"], &of(theirs)["resume"]],
            [&json!(true), &json!(true), &json!(true), &json!(false)]
        );
        assert_eq!([&of(busy)["free"], &of(busy)["resume"]], [&json!(false), &json!(false)]);
        assert!(of(ours)["words"].as_str().unwrap().contains("3 days ago") && of(busy)["words"].as_str().unwrap().contains("leaves it alone"), "{v}");
        // on with it: Glyd's own alone
        let (asked, _) = p.mended(json!({"do": "mend", "mend": "resume", "file": ours}));
        assert_eq!((&asked["shown"]["model"], p.ran()), (&json!("org/a:Q4_K_M"), vec!["pull org/a:Q4_K_M".to_string()]));
        assert!(p.why(json!({"do": "mend", "mend": "resume", "file": theirs}), 409).contains("Another app started"));
        // away: not what is written to, not what is no download, not a place elsewhere, and not one that is right beside one that is not
        for files in [json!([busy]), json!([]), json!(["models--org--a/blobs/whole"]), json!(["../doctor"]), json!([theirs, busy]), Value::Null] {
            p.why(json!({"do": "mend", "mend": "downloads", "files": files}), 409);
        }
        // one that was written to after it was shown is asked about anew
        let shown = p.ask(json!({"do": "mend", "mend": "downloads", "files": [theirs]})).1["shown"].clone();
        put(theirs, 6000, 4);
        let again = p.ask(json!({"do": "mend", "mend": "downloads", "files": [theirs], "yes": shown})).1;
        assert_eq!((&again["ask"], &again["changed"]), (&json!(true), &json!(true)));
        let (asked, v) = p.mended(json!({"do": "mend", "mend": "downloads", "files": [theirs]}));
        assert!(asked["words"][0].as_str().unwrap().contains("org/b"), "{asked}");
        assert_eq!(v["done"], true);
        let there = |f: &str| p.dir.join("hub").join(f).exists();
        assert_eq!([there(theirs), there(ours), there(busy), there("models--org--a/blobs/whole")], [false, true, true, true]);
        assert_eq!(p.ran().len(), 1, "no program is run for it");
    }

    /// Whoever is not the account's own program on this computer reads nothing here and mends nothing; and there is no mend but those of the list.
    #[test]
    #[cfg(unix)]
    fn nobody_else_reads_or_mends() {
        let p = Place::new();
        p.background(false, Some(true));
        let (addr, _sv) = live_with(&Fakes::new(), None, Some("sk"), true, Models::default());
        for body in [json!({"do": "health", "begin": true}), json!({"do": "mend", "mend": "start", "yes": {"port": 11434}}), json!({"do": "logs"})] {
            let body = body.to_string();
            let sent = |addr: SocketAddr, key: Option<&str>, auth: Option<&str>| {
                send_as(addr, "POST", SETTINGS, Some(&body), key, auth, Duration::from_secs(20)).unwrap().0
            };
            let sign = |addr: SocketAddr, secret: &str, path: &str| control_auth(secret, addr.port(), "POST", path, &body, now_secs());
            assert_eq!(sent(p.addr, None, None), 403);
            assert_eq!(sent(p.addr, None, Some(&sign(p.addr, "another account's", SETTINGS))), 403);
            assert_eq!(sent(p.addr, None, Some(&sign(p.addr, SECRET, "/v1/glyd/unload"))), 403);
            // (an API key opens the models to a program, not this)
            assert_eq!((sent(addr, Some("sk"), None), sent(addr, None, Some(&sign(addr, SECRET, SETTINGS)))), (403, 401));
        }
        for name in ["", "stop", "uninstall", "service start", "update", "shell", "../glyd"] {
            assert!(p.why(json!({"do": "mend", "mend": name, "yes": {}}), 400).contains("start, login, kernels"), "{name}");
        }
        p.why(json!({"do": "mend", "mend": "login"}), 400);
        assert!(p.ran().is_empty(), "{:?}", p.ran());
    }

    #[test]
    #[cfg(unix)]
    fn the_last_lines_of_the_logs_hold_no_key_and_no_text() {
        let p = Place::new();
        let home = crate::os::home().to_string_lossy().into_owned();
        let own = |i: usize| format!("glyd: line {i} of {home}/private/x with Authorization: Bearer sk-abcdefgh12345678 and {SECRET}");
        let mut text: Vec<String> = (0..300).map(own).collect();
        text.push(crate::server::logs::request_line("1", "POST", "/v1/x", b"my diary", "", 100));
        text.push("my diary".into());
        p.put("logs/service-a.log", &text.join("\n"));
        let v = p.ask(json!({"do": "logs"})).1;
        let f = &v["files"][0];
        assert_eq!((&f["name"], f["lines"].as_array().unwrap().len(), &f["left_out"]), (&json!("service-a.log"), LINES, &json!(2)));
        assert!(f["lines"][LINES - 1].as_str().unwrap().starts_with("glyd: line 299 of"), "{f}");
        for no in ["diary", "sk-abcdefgh", SECRET, "private", home.as_str()] {
            assert!(!v.to_string().contains(no), "{no}");
        }
    }
}
