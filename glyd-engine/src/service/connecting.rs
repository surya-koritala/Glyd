//! Other apps on Glyd Code's screens: which of the tools that `glyd connect` knows are on this computer, which are connected to a Glyd that stays there, and a button that connects
//! one or takes that back. The words `tools`, `connect`, `disconnect` and `works` of the settings' route (`settings::PATH`), so what holds for a change of a setting holds for them:
//! the account's own address and signature, and on the way of `glyd code` the key that its screen alone was given.
//!
//! A tool is connected to the background service or to a `glyd serve`, never to the service of a window of Glyd Code, which ends with it; and only to one that proves this account's
//! secret, for a coding agent runs the commands that its model asks for. The file is the person's: the first request is answered with the lines that would change (`change`) and what they are
//! of (`shown`); the second carries that back as `yes`, and where the file or the server is another by then, the person is asked anew.

use super::settings::No;
use super::*;
use crate::backend::sha256_of as sum;
use crate::connect::files;
use crate::connect::tools::{self, Look, Stands, There, Tool, TOOLS};
use crate::connect::{check, Found};
use serde_json::{json, Value};

/// What this service finds outside of itself. (A test's stands in for it.)
pub(super) struct Around {
    here: Box<dyn Fn() -> tools::Around + Send>,
    /// Where Glyd notes what it wrote (`files::write`).
    state: PathBuf,
    /// The Glyd servers that a tool can be connected to, with the background service first.
    servers: Box<dyn Fn(&Server) -> Vec<There> + Send>,
    /// The context that a service gives an agent with a model; with true, once an app was connected to it.
    window: Box<dyn Fn(&Server, &There, &str, bool) -> Option<usize> + Send>,
}

impl Default for Around {
    fn default() -> Around {
        Around { here: Box::new(tools::Around::here), state: state_dir(), servers: Box::new(lasting), window: Box::new(given_by) }
    }
}

/// The servers of this account that stay when a window of Glyd Code closes: the background service, then each `glyd serve`.
fn lasting(sv: &Server) -> Vec<There> {
    let mut all = tools::servers("127.0.0.1", None, api_key().as_deref(), None);
    let proves = |s: &There| {
        let role = if s.service { Role::Service } else { Role::Serve };
        proved_conn(("127.0.0.1", s.found.port), &sv.secret, role).is_ok()
    };
    // (this one is no other's where it ends with its window)
    all.retain(|s| !(sv.models().agent && s.found.port == sv.port) && proves(s));
    all.sort_by_key(|s| !s.service);
    all
}

/// The context that the service on `s` gives an agent with the model `name`, as it says itself (`Server::context_given`).
fn given_by(sv: &Server, s: &There, name: &str, connected: bool) -> Option<usize> {
    let a = crate::code::Asker { secret: sv.secret.clone(), key: sv.key.clone().or_else(api_key).filter(|_| s.keyed), least: 0 };
    let body = json!({"do": "context", "model": name, "connected": connected}).to_string();
    a.ask(Role::Service, s.found.port, SETTINGS, Some(&body), Duration::from_secs(60)).ok()?["context"].as_u64().map(|n| n as usize)
}

#[derive(Default)]
pub(super) struct Connecting {
    around: Around,
    /// The tool that is asked about last (`works`), and what came of it.
    asking: Option<(&'static Tool, Arc<Mutex<Option<Value>>>)>,
}

fn no(code: u16, why: String) -> No {
    No::new(code, &why)
}

fn tool_of(v: &Value) -> Result<&'static Tool, No> {
    TOOLS.iter().find(|t| v["tool"] == t.name).ok_or_else(|| no(404, "Glyd doesn't know this app.".into()))
}

/// The server that a tool would be connected to and the model it gets there: the one the person works with (`model`) where that server has it.
fn goal<'a>(servers: &'a [There], model: Option<&str>) -> Option<(&'a There, Found)> {
    let s = servers.iter().find(|s| !s.found.model.is_empty())?;
    Some((s, model.and_then(|m| s.with(m)).unwrap_or_else(|| s.found.clone())))
}

/// A tool as a screen shows it: how it stands in a line (`words`), and what its buttons ask for (`does`, each with its `label`). `model`: the one the person works with, which a tool
/// that has another of the same server can be given.
fn shown(l: &Look, servers: &[There], model: Option<&str>) -> Value {
    let (title, writes) = (l.tool.title, files::WRITES.contains(&l.tool.name));
    let does = |what: &str, label: &str| json!({"do": what, "label": label});
    let (words, buttons) = match &l.stands {
        Stands::Connected => {
            let to = l.to.as_ref().map_or("Glyd", |t| t.1.as_str());
            let here = l.to.as_ref().and_then(|(base, _)| servers.iter().find(|s| s.found.base() == *base));
            let another = |m: &&str| crate::config::ident(m) != crate::config::ident(to);
            let other = model.filter(another).filter(|m| here.is_some_and(|s| s.with(m).is_some())).filter(|_| l.lines.is_none());
            let mut all = vec![does("works", "Test")];
            all.extend(other.map(|_| does("switch", "Use this chat's model")));
            all.push(does("disconnect", "Disconnect"));
            (format!("Connected to {to}."), all)
        }
        Stands::Update(why) => (format!("Needs an update: {why}."), vec![does("connect", "Update"), does("disconnect", "Disconnect")]),
        // (a file that Glyd does not change: its lines are the person's to put in)
        Stands::Not if l.why.is_some() => {
            (format!("Not connected. Glyd can't change this file for you, so add the lines to {} yourself.", l.file.as_deref().unwrap_or("it")), Vec::new())
        }
        Stands::Not if writes => ("Not connected.".into(), vec![does("connect", "Connect")]),
        _ => (format!("Set up {title} yourself with these lines."), Vec::new()),
    };
    // (here, not to be told, not here)
    let group = match (l.at.is_some(), l.told) {
        (true, _) => "here",
        (_, false) => "other",
        _ => "missing",
    };
    json!({
        "name": l.tool.name, "title": title, "what": begun(l.tool.what), "group": group, "at": l.at, "connected": l.stands == Stands::Connected, "update": matches!(l.stands, Stands::Update(_)),
        "words": words, "does": buttons, "file": l.file, "lines": l.lines, "start": l.start.as_ref().filter(|_| l.stands == Stands::Connected),
    })
}

/// `s` as a line of its own begins.
fn begun(s: &str) -> String {
    let mut all = s.chars();
    all.next().into_iter().flat_map(char::to_uppercase).chain(all).collect()
}

/// An answer that asks: what will happen, the button, the lines of the file, and what the yes has to carry.
fn asks(what: &str, t: &Tool, words: Vec<String>, label: &str, change: &str, shown: Value, before: &Value) -> Value {
    json!({
        "object": "glyd.connect", "do": what, "tool": t.name, "ask": true, "changed": !before.is_null(), "words": words, "label": label,
        "change": change.lines().collect::<Vec<_>>(), "shown": shown,
    })
}

fn did(what: &str, t: &Tool, words: Vec<String>, start: Option<&str>) -> Value {
    json!({"object": "glyd.connect", "do": what, "tool": t.name, "ask": false, "done": true, "words": words, "start": start})
}

impl Connecting {
    fn list(&self, sv: &Server, v: &Value) -> Value {
        let (here, servers) = ((self.around.here)(), (self.around.servers)(sv));
        let to = goal(&servers, v["model"].as_str());
        // (a request by hand is a terminal's)
        let looks = tools::all(&here, &servers, to.as_ref().map(|(s, f)| (*s, f)));
        let looks = looks.iter().filter(|l| l.tool.name != "curl");
        let words = match &to {
            Some((s, _)) if s.service => format!("Apps you connect use your models through Glyd's background service, at {}.", s.found.base()),
            Some((s, _)) => format!("Apps you connect use the model you started with glyd serve, at {}. They stop working when you close it.", s.found.base()),
            None => "Glyd isn't running in the background, so other apps can't use your models yet. Connecting one turns it on.".into(),
        };
        json!({"object": "glyd.tools", "words": words, "background": to.is_some_and(|(s, _)| s.service), "tools": looks.map(|l| shown(l, &servers, v["model"].as_str())).collect::<Vec<_>>()})
    }

    fn connect(&self, sv: &Server, v: &Value) -> Result<Value, No> {
        let t = tool_of(v)?;
        if !files::WRITES.contains(&t.name) {
            return Err(no(409, format!("Glyd can't set up {} for you. Use the lines shown for it.", t.title)));
        }
        let (here, servers) = ((self.around.here)(), (self.around.servers)(sv));
        // (a tool that has a server and a model that are there stays with them, whatever else is old: another model is asked for with `switch`)
        let old = files::path_of(t.name, &here.home).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
        let has = tools::stands(t.name, &old, &servers).1;
        let to = match &has {
            Some((s, f)) => Some((s, v["model"].as_str().filter(|_| v["switch"] == true).and_then(|m| s.with(m)).unwrap_or_else(|| f.clone()))),
            None => goal(&servers, v["model"].as_str()),
        };
        let Some((s, f)) = to else { return self.first(sv, t, v) };
        // (a service gives an app more of a chat than a question gets, once the model is loaded for it; the memory may be another a moment later, and the yes is to the lines that were shown)
        let said = v["yes"]["context"].as_u64().map(|n| n as usize).filter(|_| s.service);
        let gives = said.or_else(|| s.service.then(|| (self.around.window)(sv, s, &f.model, false)).flatten());
        let f = Found { window: gives.or(f.window), ..f };
        let p = files::plan(t.name, &f, s.keyed, &here.home).map_err(|why| no(409, format!("{why}.")))?;
        let file = crate::os::tilde_in(&p.path, &here.home);
        let old = p.old.as_deref().unwrap_or("");
        let change = files::change(old, &p.text);
        if change.is_empty() {
            return Ok(did("connect", t, vec![format!("{} is already connected to {}.", t.title, f.model)], Some(&p.start)));
        }
        let shown = json!({"file": file, "was": p.old.as_ref().map(|o| sum(o.as_bytes())), "will": sum(p.text.as_bytes()), "server": f.base(), "model": f.model, "context": f.window});
        if v["yes"] != shown {
            let mut words = vec![match (&p.old, files::entry(t.name, old).is_some()) {
                (None, _) => format!("Connect {} to {}? Glyd creates {file} with these lines.", t.title, f.model),
                (_, true) => format!("Update {}? Glyd changes its own lines in {file}. Everything else in it stays as it is.", t.title),
                _ => format!(
                    "Connect {} to {}? Glyd adds these lines to {file}. Everything else in it stays as it is, and a copy of the file is kept next to it.",
                    t.title, f.model
                ),
            }];
            words.extend(notes(sv, t, s, &f));
            return Ok(asks("connect", t, words, if files::entry(t.name, old).is_some() { "Update" } else { "Connect" }, &change, shown, &v["yes"]));
        }
        files::write(&p, t.name, &self.around.state).map_err(|e| no(409, format!("{file} couldn't be written: {e}.")))?;
        if s.service {
            // (it loads the model for the app from now on)
            (self.around.window)(sv, s, &f.model, true);
        }
        let mut words = vec![format!("{} is connected to {}.", t.title, f.model)];
        if s.keyed {
            words.push(format!("Glyd asks for a key: set GLYD_API_KEY where you start {}.", t.title));
        }
        Ok(did("connect", t, words, Some(&p.start)))
    }

    /// Where no Glyd runs that a tool could be connected to: the background service is turned on first, by the mend of Health that does it (`mend`, as the screen sends it on), and
    /// the same request is then answered with the lines of the file.
    fn first(&self, sv: &Server, t: &Tool, v: &Value) -> Result<Value, No> {
        let way = |mend: Value| {
            let mut asked = mend.clone();
            asked["moves"] = v["moves"].clone();
            Some(sv.mend(&asked).ok().filter(|a| a["ask"] == true).map(|a| (mend, a))).flatten()
        };
        // (set up already, and not running: it is started)
        let found = way(json!({"do": "mend", "mend": "start"})).or_else(|| way(json!({"do": "mend", "mend": "login", "on": true})));
        let Some((mut mend, a)) = found else {
            return Err(no(409, format!("{} needs Glyd to run in the background, and it isn't answering. Look under Health.", t.title)));
        };
        mend["yes"] = a["shown"].clone();
        let mut words = vec![format!("To connect {}, Glyd needs to run in the background.", t.title)];
        words.extend(a["words"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string));
        Ok(json!({"object": "glyd.connect", "do": "connect", "tool": t.name, "ask": true, "first": mend, "words": words, "label": a["label"], "change": []}))
    }

    fn disconnect(&self, v: &Value) -> Result<Value, No> {
        let t = tool_of(v)?;
        let here = (self.around.here)();
        let b = files::back(t.name, &here.home, &self.around.state).map_err(|why| no(409, format!("{} can't be disconnected here: {why}.", t.title)))?;
        let file = crate::os::tilde_in(&b.path, &here.home);
        let shown = json!({"file": file, "was": sum(b.old.as_bytes()), "will": b.new.as_ref().map(|n| sum(n.as_bytes()))});
        if v["yes"] != shown {
            let words = match (b.whole, &b.new) {
                (true, Some(_)) => format!("Disconnect {}? {file} goes back to exactly what it was before Glyd changed it.", t.title),
                (true, None) => format!("Disconnect {}? Glyd removes {file}, which it created.", t.title),
                (false, Some(_)) => {
                    format!(
                        "Disconnect {}? You've changed {file} since, so Glyd removes only its own lines. A copy of the file as it is now is kept next to it.",
                        t.title
                    )
                }
                (false, None) => {
                    format!("Disconnect {}? Glyd removes {file}, which it created. You've changed it since, so a copy is kept next to it.", t.title)
                }
            };
            return Ok(asks("disconnect", t, vec![words], "Disconnect", &files::change(&b.old, b.new.as_deref().unwrap_or("")), shown, &v["yes"]));
        }
        files::take_back(&b, t.name, &self.around.state).map_err(|e| no(409, format!("{file} couldn't be written: {e}.")))?;
        Ok(did("disconnect", t, vec![format!("{} is disconnected.", t.title)], None))
    }

    /// Whether a tool works with the model it is connected to, asked as it asks (`check::one`): that has the model answer, so it is asked where a person presses the button
    /// (`begin`), and goes on where nobody looks.
    fn works(&mut self, sv: &Server, v: &Value) -> Result<Value, No> {
        let over = |a: &Arc<Mutex<Option<Value>>>| a.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if v["begin"] == true {
            let t = tool_of(v)?;
            if let Some((other, _)) = self.asking.as_ref().filter(|(_, a)| over(a).is_none()) {
                return Err(no(409, format!("Glyd is still testing {}. Try again in a moment.", other.title)));
            }
            let (here, servers) = ((self.around.here)(), (self.around.servers)(sv));
            let l = tools::look(&here, t, &servers, None);
            let at = l.to.as_ref().and_then(|(base, _)| servers.iter().find(|s| s.found.base() == *base)).filter(|_| l.stands == Stands::Connected);
            let port = at.map(|s| s.found.port).ok_or_else(|| no(409, format!("{} isn't connected to a Glyd that's running.", t.title)))?;
            let answer = Arc::new(Mutex::new(None));
            let (to, key) = (answer.clone(), api_key());
            let ask = move || {
                let v = check::one(t.name, "127.0.0.1", Some(port), key.as_deref(), None, &here.home);
                *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
            };
            std::thread::Builder::new().name("glyd-connect-check".into()).spawn(ask).map_err(|e| no(500, format!("glyd: {e}")))?;
            self.asking = Some((t, answer));
        }
        let Some((t, answer)) = &self.asking else { return Ok(json!({"object": "glyd.works", "tool": null, "running": false})) };
        let answer = over(answer);
        let words = match &answer {
            Some(a) => a["words"].clone(),
            None => json!(format!("Asking the model the way {} does. This can take a minute if the model has to load first.", t.title)),
        };
        Ok(json!({"object": "glyd.works", "tool": t.name, "running": answer.is_none(), "good": answer.map(|a| a["good"].clone()), "words": words}))
    }
}

/// What a person should know before they connect `t` to `f` on `s`.
fn notes(sv: &Server, t: &Tool, s: &There, f: &Found) -> Vec<String> {
    let mut all = Vec::new();
    if let Some(w) = f.window.filter(|w| *w < crate::connect::AGENT_WINDOW) {
        all.push(format!(
            "The chat length of this model is {} tokens, and {} needs {} or more to work well. You can raise it under Chat length.",
            crate::term::grouped(w),
            t.title,
            crate::term::grouped(crate::connect::AGENT_WINDOW)
        ));
    }
    if !s.service {
        all.push("This is the model you started with glyd serve. It stops when you close that terminal.".into());
    }
    // (a window's own service and the background service have each a copy)
    if sv.models().agent && s.service && !sv.pool.loaded().is_empty() {
        all.push(format!("This window has its own copy of the model in memory. If there isn't room for two, {} can use it once you close Glyd Code.", t.title));
    }
    all
}

impl Server {
    fn connecting(&self) -> std::sync::MutexGuard<'_, Connecting> {
        self.connecting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `{"do": "tools"}`: the tools as a screen lists them. `"model"`: the one the person works with.
    pub(super) fn show_tools(&self, v: &Value) -> Result<Value, No> {
        Ok(self.connecting().list(self, v))
    }

    /// `{"do": "context", "model": NAME}`: the context that an app has with the model, which `glyd connect` writes into its file. `"connected": true`: an app was connected just now, so the
    /// model is loaded for it from here on (`for_agents`).
    pub(super) fn context_given(&self, v: &Value) -> Result<Value, No> {
        let name = v["model"].as_str().unwrap_or("");
        let spec = self.spec_now(&self.models(), name)?;
        if v["connected"] == true && !self.models().agent {
            self.look_at_the_apps();
            self.longer_for_an_agent(&spec);
        }
        // (one that answers somebody now is not loaded again under them: what it has is what there is)
        let has = || self.info_of(&spec.arg).and_then(|i| i["limits"]["context_tokens"].as_u64()).map(|n| n as usize);
        let stays = self.pool.is_loaded(&spec.arg) && (!self.pool.loaded_plain(&spec.arg) || self.pool.in_flight(&spec.arg) > 0);
        let context = if stays { has() } else { self.context_for_an_agent(&spec) };
        Ok(json!({"object": "glyd.context", "model": name, "context": context}))
    }

    /// `{"do": "connect" | "disconnect", "tool": NAME}`: what would change, and with that as `"yes"` it is done.
    pub(super) fn connect_tool(&self, v: &Value) -> Result<Value, No> {
        self.connecting().connect(self, v)
    }

    pub(super) fn disconnect_tool(&self, v: &Value) -> Result<Value, No> {
        self.connecting().disconnect(v)
    }

    /// `{"do": "works"}`: how far the last test of a tool is; with `"tool"` and `"begin": true` it begins one.
    pub(super) fn tool_works(&self, v: &Value) -> Result<Value, No> {
        self.connecting().works(self, v)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{live_with, Fakes, SECRET};
    use super::*;
    use crate::connect::tools::Model;
    use crate::doctor::Background;

    /// A service with a stand-in for what is around it: a home folder with the commands of some tools, and the servers that run.
    struct Place {
        home: PathBuf,
        addr: SocketAddr,
        sv: Arc<Server>,
        servers: Arc<Mutex<Vec<There>>>,
    }

    impl Drop for Place {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.home);
        }
    }

    fn there(port: u16, service: bool, models: &[(&str, Option<usize>)]) -> There {
        let models: Vec<Model> = models.iter().map(|(n, w)| Model { name: n.to_string(), window: *w, loaded: w.is_some() }).collect();
        let found = Found { host: "127.0.0.1".into(), port, tls_ca: None, model: models[0].name.clone(), window: models[0].window };
        There { found, keyed: false, service, models }
    }

    impl Place {
        fn new(commands: &[&str], agent: bool) -> Place {
            let home = std::env::temp_dir().join(format!("glyd-connecting-{}-{}", std::process::id(), random_hex(6)));
            let bin = home.join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            for c in commands {
                let p = bin.join(format!("{c}{}", std::env::consts::EXE_SUFFIX));
                std::fs::write(&p, "").unwrap();
                #[cfg(unix)]
                std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            }
            let models = Models { agent, ..Models::default() };
            let (addr, sv) = live_with(&Fakes::new(), None, None, true, models);
            let servers = Arc::new(Mutex::new(vec![there(11434, true, &[("org/m", Some(65_536)), ("org/other", None)])]));
            let (h, s) = (home.clone(), servers.clone());
            sv.connecting().around = Around {
                here: Box::new(move || tools::Around { home: h.clone(), dirs: vec![h.join("bin")] }),
                state: home.join("state"),
                servers: Box::new(move |_| s.lock().unwrap().clone()),
                window: Box::new(|_, s, m, _| s.with(m).and_then(|f| f.window).or(Some(40_960))),
            };
            Place { home, addr, sv, servers }
        }

        fn ask(&self, body: Value) -> (u16, Value) {
            let body = body.to_string();
            let auth = control_auth(SECRET, self.addr.port(), "POST", SETTINGS, &body, now_secs());
            let (code, text) = send_as(self.addr, "POST", SETTINGS, Some(&body), None, Some(&auth), Duration::from_secs(20)).unwrap();
            (code, serde_json::from_str(&text).unwrap())
        }

        fn well(&self, body: Value) -> Value {
            let (code, v) = self.ask(body.clone());
            assert_eq!(code, 200, "{body}: {v}");
            v
        }

        fn why(&self, body: Value) -> (u16, String) {
            let (code, v) = self.ask(body);
            (code, v["error"]["message"].as_str().unwrap_or_default().to_string())
        }

        fn tool(&self, name: &str) -> Value {
            self.well(json!({"do": "tools"}))["tools"].as_array().unwrap().iter().find(|t| t["name"] == name).unwrap().clone()
        }

        /// Qwen Code's file, which is under the home folder whatever the environment of the test says.
        fn file(&self) -> PathBuf {
            self.home.join(".qwen").join("settings.json")
        }
    }

    const OLD: &str = "// mine\n{\n  \"theme\": \"dark\", // kept\n}\n";

    /// A tool is connected in two steps, with the lines that were shown and nothing else, and taken back in two steps to the file as it was, byte for byte.
    #[test]
    fn a_tool_is_connected_and_taken_back() {
        let p = Place::new(&["qwen", "claude"], false);
        std::fs::create_dir_all(p.file().parent().unwrap()).unwrap();
        std::fs::write(p.file(), OLD).unwrap();
        let q = p.tool("qwen-code");
        assert_eq!(q["what"], "A coding agent");
        assert_eq!((&q["group"], &q["words"], &q["does"]), (&json!("here"), &json!("Not connected."), &json!([{"do": "connect", "label": "Connect"}])));
        // asked: the lines, and not a byte is written
        let a = p.well(json!({"do": "connect", "tool": "qwen-code"}));
        assert!(a["ask"] == true && a["label"] == "Connect" && a["shown"]["model"] == "org/m" && a["shown"]["context"] == 65_536, "{a}");
        assert!(a["change"].as_array().unwrap().iter().all(|l| l.as_str().unwrap().starts_with("+ ")), "{a}");
        assert_eq!(std::fs::read_to_string(p.file()).unwrap(), OLD);
        // a yes to something else than was shown is none
        for yes in [json!(true), json!({}), json!({"file": a["shown"]["file"]})] {
            let again = p.well(json!({"do": "connect", "tool": "qwen-code", "yes": yes}));
            assert!(again["ask"] == true && again["changed"] == true, "{again}");
        }
        let d = p.well(json!({"do": "connect", "tool": "qwen-code", "yes": a["shown"]}));
        assert!(d["done"] == true && d["start"].as_str().unwrap().contains("qwen --auth-type openai"), "{d}");
        let new = std::fs::read_to_string(p.file()).unwrap();
        assert_eq!(
            files::change(OLD, &new).lines().collect::<Vec<_>>(),
            a["change"].as_array().unwrap().iter().map(|l| l.as_str().unwrap()).collect::<Vec<_>>()
        );
        let q = p.tool("qwen-code");
        assert!(q["connected"] == true && q["words"] == "Connected to org/m." && q["does"][1]["do"] == "disconnect", "{q}");
        // once more there is nothing to do
        assert_eq!(p.well(json!({"do": "connect", "tool": "qwen-code"}))["ask"], false);
        // another model of the same service: the person works with it, and the tool stays with its own until that is asked for
        assert_eq!(p.well(json!({"do": "connect", "tool": "qwen-code", "model": "org/other"}))["ask"], false);
        let q = p.well(json!({"do": "tools", "model": "org/other"}));
        assert!(q["tools"][0]["name"] == "qwen-code" && q["tools"][0]["does"][1]["do"] == "switch", "{q}");
        let a = p.well(json!({"do": "connect", "tool": "qwen-code", "model": "org/other", "switch": true}));
        assert!(a["label"] == "Update" && a["shown"]["model"] == "org/other" && a["shown"]["context"] == 40_960, "{a}");
        // back
        let b = p.well(json!({"do": "disconnect", "tool": "qwen-code"}));
        assert!(b["ask"] == true && b["words"][0].as_str().unwrap().contains("exactly what it was"), "{b}");
        assert_eq!(std::fs::read_to_string(p.file()).unwrap(), new);
        assert_eq!(p.well(json!({"do": "disconnect", "tool": "qwen-code", "yes": b["shown"]}))["done"], true);
        assert_eq!(std::fs::read_to_string(p.file()).unwrap(), OLD);
        assert_eq!(p.why(json!({"do": "disconnect", "tool": "qwen-code"})).0, 409);
    }

    /// The file is changed between the lines and the yes: the person is asked anew, and what was written meanwhile stays.
    #[test]
    fn a_file_that_changed_meanwhile_is_shown_anew() {
        let p = Place::new(&["qwen"], false);
        let a = p.well(json!({"do": "connect", "tool": "qwen-code"}));
        assert!(a["words"][0].as_str().unwrap().contains("creates ~"), "{a}");
        std::fs::create_dir_all(p.file().parent().unwrap()).unwrap();
        std::fs::write(p.file(), OLD).unwrap();
        let again = p.well(json!({"do": "connect", "tool": "qwen-code", "yes": a["shown"]}));
        assert!(again["ask"] == true && again["changed"] == true, "{again}");
        assert_eq!(std::fs::read_to_string(p.file()).unwrap(), OLD);
        p.well(json!({"do": "connect", "tool": "qwen-code", "yes": again["shown"]}));
        // and on the way back: the person's own line stays, and a copy is kept
        let b = p.well(json!({"do": "disconnect", "tool": "qwen-code"}));
        let since = std::fs::read_to_string(p.file()).unwrap().replace("\"dark\"", "\"light\"");
        std::fs::write(p.file(), &since).unwrap();
        let b = p.well(json!({"do": "disconnect", "tool": "qwen-code", "yes": b["shown"]}));
        assert!(b["ask"] == true && b["words"][0].as_str().unwrap().contains("only its own lines"), "{b}");
        assert_eq!(std::fs::read_to_string(p.file()).unwrap(), since);
        p.well(json!({"do": "disconnect", "tool": "qwen-code", "yes": b["shown"]}));
        let left = std::fs::read_to_string(p.file()).unwrap();
        assert!(left.contains("light") && !left.to_lowercase().contains("glyd"), "{left}");
    }

    /// The server that the yes was for is another by then.
    #[test]
    fn a_server_that_changed_meanwhile_is_shown_anew() {
        let p = Place::new(&["qwen"], false);
        let a = p.well(json!({"do": "connect", "tool": "qwen-code"}));
        *p.servers.lock().unwrap() = vec![there(11434, true, &[("org/new", Some(65_536))])];
        let again = p.well(json!({"do": "connect", "tool": "qwen-code", "yes": a["shown"]}));
        assert!(again["ask"] == true && again["shown"]["model"] == "org/new" && !p.file().exists(), "{again}");
        p.well(json!({"do": "connect", "tool": "qwen-code", "yes": again["shown"]}));
        *p.servers.lock().unwrap() = vec![there(11434, true, &[("org/new", Some(8192))])];
        let q = p.tool("qwen-code");
        assert!(
            q["update"] == true && q["words"].as_str().unwrap().contains("65,536 tokens, and this model has 8,192") && q["does"][0]["label"] == "Update",
            "{q}"
        );
        // (and it keeps its model and its server, also where the background service is another by now)
        p.servers.lock().unwrap().insert(0, there(11500, true, &[("org/m", Some(65_536)), ("org/new", Some(65_536))]));
        let a = p.well(json!({"do": "connect", "tool": "qwen-code", "model": "org/m"}));
        assert!(a["shown"]["server"] == "http://127.0.0.1:11434" && a["shown"]["model"] == "org/new", "{a}");
        assert!(a["words"][1].as_str().unwrap().contains("needs 32,768 or more"), "{a}");
    }

    /// Where no Glyd runs that stays, the background service is turned on first, by Health's own mend, and nothing is written for it.
    #[test]
    fn the_background_service_comes_first() {
        let p = Place::new(&["qwen"], true);
        p.servers.lock().unwrap().clear();
        for (login, name) in [(None, "login"), (Some(true), "start")] {
            p.sv.health().pretend(Background { port: 11434, running: false, login });
            let a = p.well(json!({"do": "connect", "tool": "qwen-code"}));
            assert!(a["ask"] == true && a["first"]["mend"] == name && a["words"][0].as_str().unwrap().contains("needs to run in the background"), "{a}");
            // (the yes that Health wants)
            assert_eq!(a["first"]["yes"]["port"], 11434, "{a}");
        }
        assert!(!p.file().exists());
        assert!(p.well(json!({"do": "tools"}))["words"].as_str().unwrap().contains("isn't running in the background"));
        // it runs, and is not found: there is nothing to turn on
        p.sv.health().pretend(Background { port: 11434, running: true, login: Some(true) });
        assert_eq!(p.why(json!({"do": "connect", "tool": "qwen-code"})).0, 409);
        // a glyd serve does too, and the person is told that it ends
        *p.servers.lock().unwrap() = vec![there(8000, false, &[("org/m", Some(65_536))])];
        let a = p.well(json!({"do": "connect", "tool": "qwen-code"}));
        assert!(a["words"][1].as_str().unwrap().contains("glyd serve") && a["shown"]["server"] == "http://127.0.0.1:8000", "{a}");
    }

    /// Tools with no file that Glyd changes have their lines and no button, and what Glyd does not know is refused.
    #[test]
    fn a_tool_without_a_file_has_its_lines() {
        let p = Place::new(&["claude", "cn"], false);
        let c = p.tool("anthropic");
        assert!(c["does"] == json!([]) && c["lines"].as_str().unwrap().contains("ANTHROPIC_BASE_URL=http://127.0.0.1:11434"), "{c}");
        assert_eq!((p.why(json!({"do": "connect", "tool": "anthropic"})).0, p.why(json!({"do": "connect", "tool": "vim"})).0), (409, 404));
        assert_eq!((&p.tool("openai")["group"], &p.tool("kilo")["group"]), (&json!("other"), &json!("missing")));
        // a YAML file of the person's own
        std::fs::create_dir_all(p.home.join(".continue")).unwrap();
        std::fs::write(p.home.join(".continue").join("config.yaml"), "models: []\n").unwrap();
        let c = p.tool("continue");
        assert!(c["does"] == json!([]) && c["words"].as_str().unwrap().contains("add the lines") && c["lines"].as_str().unwrap().contains("apiBase"), "{c}");
        assert!(p.why(json!({"do": "connect", "tool": "continue"})).1.contains("YAML"));
    }

    /// A test of a tool goes on in the background, and says in one line what came of it.
    #[test]
    fn a_tool_is_tested_where_the_person_asks() {
        let p = Place::new(&["qwen"], false);
        assert_eq!(p.well(json!({"do": "works"}))["running"], false);
        assert!(p.why(json!({"do": "works", "tool": "qwen-code", "begin": true})).1.contains("isn't connected"));
        // (a server that is gone once it is asked: port 1, which the system gives to no other test)
        *p.servers.lock().unwrap() = vec![there(1, false, &[("org/m", Some(65_536))])];
        let a = p.well(json!({"do": "connect", "tool": "qwen-code"}));
        p.well(json!({"do": "connect", "tool": "qwen-code", "yes": a["shown"]}));
        let mut v = p.well(json!({"do": "works", "tool": "qwen-code", "begin": true}));
        for _ in 0..500 {
            if v["running"] == false {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
            v = p.well(json!({"do": "works"}));
        }
        assert!(v["running"] == false && v["good"] == false && v["words"].as_str().unwrap().contains("Glyd isn't answering"), "{v}");
    }
}
