//! The icon's work: the service followed by its events, and what each click asks for done on a thread of its own, so that the menu never waits.

use crate::client::{Client, Failed};
use crate::menu::{self, Action};
use crate::state::{Mark, Service, State, PORT};
use crate::{autostart, glyd};
use serde_json::json;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How often a service that does not answer is looked for.
const LOOK: Duration = Duration::from_secs(2);
/// How often a service that holds a model is asked what it is doing (a request that begins or ends is no event).
const ASK: Duration = Duration::from_secs(15);
/// How often while none is: a model that `glyd pull` or `glyd rm` brought or took is no event of the service's.
const IDLE: Duration = Duration::from_secs(60);
/// How long a model's load may take.
const LOAD: Duration = Duration::from_secs(60 * 60);
const DAY: Duration = Duration::from_secs(24 * 60 * 60);

pub struct App {
    state: Mutex<State>,
    glyd: Option<PathBuf>,
    /// The downloads this program asked for, each with what stops it.
    pulls: Mutex<Vec<(String, Arc<AtomicBool>)>>,
    /// Set to look for the service at once.
    wake: (Mutex<bool>, Condvar),
    /// Told of every change of the state: the icon and the menu are drawn again.
    changed: Mutex<Option<Box<dyn Fn() + Send>>>,
}

impl App {
    pub fn new() -> Arc<App> {
        let app = App {
            state: Mutex::new(State { port: PORT, ..State::default() }),
            glyd: glyd::find(),
            pulls: Mutex::default(),
            wake: Default::default(),
            changed: Mutex::default(),
        };
        app.configure();
        Arc::new(app)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The state changed by `f`, and the icon told where it is another than before.
    fn change<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        let (out, new) = {
            let mut s = self.lock();
            let before = (menu::build(&s), s.mark());
            let out = f(&mut s);
            (out, (menu::build(&s), s.mark()) != before)
        };
        if new {
            if let Some(f) = &*self.changed.lock().unwrap_or_else(|e| e.into_inner()) {
                f();
            }
        }
        out
    }

    pub fn on_change(&self, f: impl Fn() + Send + 'static) {
        *self.changed.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(f));
    }

    /// What the icon shows now: its mark, its line and its menu.
    pub fn shown(&self) -> (Mark, String, Vec<menu::Item>) {
        let s = self.lock();
        (s.mark(), s.line(), menu::build(&s))
    }

    fn client(&self) -> Client {
        Client::new(self.lock().port)
    }

    fn run(&self, words: &[&str]) -> Result<String, String> {
        glyd::run(self.glyd.as_deref().ok_or("the glyd program is not installed")?, words)
    }

    /// The settings as `glyd` reads them, the port among them.
    fn configure(&self) {
        let Some(g) = &self.glyd else { return };
        let config = glyd::json(g, &["config", "show", "service", "--json"]);
        let icon = autostart::on();
        let port = std::env::var("GLYD_SERVICE_PORT").ok().and_then(|p| p.parse().ok());
        self.change(|s| {
            s.icon_at_login = icon;
            if let Some(v) = &config {
                s.configured(v, port);
            }
        });
    }

    /// The service asked for all of it once: its models, what it holds, their sizes.
    fn ask(&self) -> Result<(), Failed> {
        let c = self.client();
        let (models, service, tags) = (c.get("/v1/models")?, c.get("/v1/glyd/service")?, c.get("/api/tags")?);
        self.change(|s| s.answered(&models, &service, &tags));
        Ok(())
    }

    /// Whether the installed service starts at login; None where none is installed.
    fn at_login(&self) {
        let at_login = match self.run(&["service", "login"]).as_deref() {
            Ok("on") => Some(true),
            Ok("off") => Some(false),
            _ => None,
        };
        self.change(|s| s.at_login = at_login);
    }

    /// Why nothing answers: no glyd, a service that is not installed, or one that is stopped. What is known of the installed service is said at once, and
    /// then looked at afresh (the system may take seconds to say it).
    fn look(&self) {
        let say = || {
            self.change(|s| {
                let why = match (&self.glyd, s.at_login) {
                    (None, _) => Service::NoGlyd,
                    (_, None) => Service::NotInstalled,
                    (_, Some(_)) => Service::Stopped,
                };
                // (a start or a stop that is under way says itself when it is done)
                if !matches!(s.service, Service::Moving(_)) {
                    s.gone(why);
                }
            })
        };
        if self.lock().at_login.is_some() {
            say();
        }
        self.at_login();
        say();
    }

    fn lost(&self, e: &Failed) {
        let known = matches!(self.lock().service, Service::Stopped | Service::NotInstalled | Service::NoGlyd);
        match e {
            Failed::Other => self.change(|s| s.gone(Service::PortTaken)),
            Failed::Said(401 | 403, _) => self.change(|s| s.gone(Service::KeyWanted)),
            _ if known => {}
            _ => self.look(),
        }
    }

    /// The service looked at once, for `glyd-tray --print`.
    pub fn once(&self) {
        self.names();
        match self.ask() {
            Ok(()) => self.at_login(),
            Err(e) => self.lost(&e),
        }
    }

    fn names(&self) {
        if let Some(v) = self.glyd.as_deref().and_then(|g| glyd::json(g, &["names", "--json"])) {
            self.change(|s| s.named(&v));
        }
    }

    /// The threads that keep the state true.
    pub fn follow(self: &Arc<App>) {
        let app = self.clone();
        std::thread::spawn(move || app.names());
        let app = self.clone();
        std::thread::spawn(move || loop {
            app.events();
            app.rest(LOOK);
        });
        let app = self.clone();
        std::thread::spawn(move || {
            let mut looked: Option<Instant> = None;
            let mut asked = Instant::now();
            loop {
                if looked.is_none_or(|t| t.elapsed() >= DAY) {
                    looked = Some(Instant::now());
                    app.update(false);
                }
                std::thread::sleep(ASK);
                let (runs, holds) = {
                    let s = app.lock();
                    (s.service == Service::Running, s.models.iter().any(|m| m.loaded()))
                };
                if holds || (runs && asked.elapsed() >= IDLE) {
                    asked = Instant::now();
                    // (a service that does not answer is the events' to notice)
                    let _ = app.ask();
                }
            }
        });
    }

    /// The service's events, from the first look at it until it is gone.
    fn events(&self) {
        let mut met = false;
        let out = self.client().stream("GET", "/v1/glyd/events", "", &mut |v| {
            let Some(v) = v else { return true };
            if v["event"] == "status" {
                met = true;
                self.configure();
                self.at_login();
                return self.ask().is_ok();
            }
            if self.change(|s| s.event(&v)) {
                return self.ask().is_ok();
            }
            true
        });
        if met {
            // (it ran, and ended: what it is now is looked at afresh)
            self.change(|s| {
                if s.service == Service::Running {
                    s.service = Service::Unknown;
                }
            });
        }
        self.lost(&out.err().unwrap_or(Failed::Down));
    }

    /// A rest that `woken` ends.
    fn rest(&self, most: Duration) {
        let g = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
        let (mut g, _) = self.wake.1.wait_timeout_while(g, most, |w| !*w).unwrap_or_else(|e| e.into_inner());
        *g = false;
    }

    fn woken(&self) {
        *self.wake.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.wake.1.notify_all();
    }

    fn note(&self, said: impl Into<String>) {
        let said = said.into();
        self.change(|s| s.note = Some(said));
    }

    /// What a click asked for, on a thread of its own.
    pub fn act(self: &Arc<App>, a: Action) {
        let app = self.clone();
        std::thread::spawn(move || {
            if let Err(why) = app.done(a) {
                app.note(why);
            }
        });
    }

    fn done(&self, a: Action) -> Result<(), String> {
        let post = |path: &str, body: serde_json::Value, within: Duration| self.client().post(path, &body, within).map_err(|e| e.to_string());
        const SOON: Duration = Duration::from_secs(60);
        match a {
            Action::Start => {
                let word = if self.lock().at_login.is_none() { "install" } else { "start" };
                self.moved("starting", &["service", word])
            }
            Action::Stop => self.moved("stopping", &["service", "stop"]),
            Action::Restart => self.moved("restarting", &["service", "restart"]),
            Action::Chat(model) => {
                let port = self.lock().port;
                let which = model.map_or(String::new(), |m| format!("?model={}", glyd::percent(&m)));
                glyd::browse(&format!("http://127.0.0.1:{port}/chat{which}"))
            }
            Action::Load(m) => post("/v1/glyd/load", json!({ "model": m }), LOAD).map(|_| ()).map_err(|e| format!("{m} did not load: {e}")),
            Action::Unload(m) => post("/v1/glyd/unload", json!({ "model": m }), SOON).map(|_| ()),
            Action::Pin(m, on) => {
                post("/v1/glyd/pin", json!({"model": m, "pin": on}), SOON)?;
                // (a pin is no event of the service's; a model that is not loaded has its pin once it is)
                self.ask().map_err(|e| e.to_string())?;
                if on && !self.lock().models.iter().any(|x| x.name == m && x.loaded()) {
                    self.note(format!("{m} stays loaded once it is loaded"));
                }
                Ok(())
            }
            Action::Delete(m) => {
                let v = post("/v1/glyd/delete", json!({ "model": m }), SOON)?;
                self.note(format!("{m} is deleted: {} freed", crate::state::size(v["freed_bytes"].as_u64().unwrap_or(0))));
                Ok(())
            }
            Action::Pull(m) => self.pull(&m),
            Action::PullCopied => {
                let text = glyd::clipboard()?;
                let m = glyd::model_in(&text).ok_or("The clipboard holds no model's name (granite4.2:3b, or ORG/NAME from Hugging Face)")?;
                self.pull(&m)
            }
            Action::CancelPull(m) => {
                if let Some((_, stop)) = self.pulls.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(n, _)| *n == m) {
                    stop.store(true, Ordering::SeqCst);
                }
                Ok(())
            }
            Action::DefaultModel(Some(m)) => self.set(&["config", "set", "default_model", &m]),
            Action::DefaultModel(None) => self.set(&["config", "unset", "default_model"]),
            Action::KeepAlive(t) => self.set(&["config", "set", "keep_alive", t]),
            Action::AllowPull => self.set(&["config", "set", "allow_pull", "true"]),
            Action::ServiceAtLogin(on) => {
                self.run(&["service", "login", if on { "on" } else { "off" }])?;
                self.change(|s| s.at_login = Some(on));
                Ok(())
            }
            Action::IconAtLogin(on) => {
                autostart::set(on)?;
                self.change(|s| s.icon_at_login = autostart::on());
                Ok(())
            }
            Action::OpenConfig => {
                let path = PathBuf::from(self.run(&["config", "path"])?);
                if !path.exists() {
                    if let Some(d) = path.parent() {
                        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
                    }
                    let text = "# Glyd's settings: https://github.com/surya-koritala/Glyd/blob/main/docs/config.md\n[global]\n";
                    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
                }
                glyd::edit(&path)
            }
            Action::CheckUpdate => {
                self.update(true);
                Ok(())
            }
            Action::Update => {
                self.change(|s| s.update = Some(("Updating Glyd\u{2026}".into(), false)));
                let done = self.run(&["update"]);
                self.change(|s| s.update = None);
                let said = done?;
                let last = said.lines().last().unwrap_or("Glyd is updated").trim_start_matches("==> ").trim_end_matches('.');
                self.note(format!("{last}. This icon is the old one until it is quit and shown again (glyd tray)"));
                self.woken();
                Ok(())
            }
            Action::Dismiss => {
                self.change(|s| s.note = None);
                Ok(())
            }
            // (the window system's own code ends the program: ui/)
            Action::Quit => Ok(()),
        }
    }

    /// The service started, stopped or restarted by `glyd`, said while it is under way.
    fn moved(&self, how: &'static str, words: &[&str]) -> Result<(), String> {
        self.change(|s| s.service = Service::Moving(how));
        let out = self.run(words);
        self.change(|s| s.service = Service::Unknown);
        self.woken();
        // (the events' thread meets it: a stream that is still open is asked on)
        if self.ask().is_err() {
            self.look();
        }
        out.map(|_| ())
    }

    /// A setting written by `glyd config`, and the service started again to read it where that takes nothing from anyone: no model is loaded and nothing is
    /// being downloaded. Else the menu offers the restart.
    fn set(&self, words: &[&str]) -> Result<(), String> {
        self.run(words)?;
        self.configure();
        let (running, idle) = {
            let s = self.lock();
            // (a service that is not installed was started by hand, and is started again so)
            (
                s.service == Service::Running,
                s.at_login.is_some() && s.pulls.is_empty() && !s.models.iter().any(|m| matches!(m.status.as_str(), "loaded" | "loading" | "sleeping")),
            )
        };
        match (running, idle) {
            (true, true) => self.moved("restarting", &["service", "restart"]),
            (true, false) => {
                self.change(|s| s.restart = true);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// A model downloaded by the service, its progress followed by the service's events; it stops when its menu says so, or when this program ends.
    fn pull(&self, m: &str) -> Result<(), String> {
        let stop = Arc::new(AtomicBool::new(false));
        {
            let mut p = self.pulls.lock().unwrap_or_else(|e| e.into_inner());
            if p.iter().any(|(n, _)| n == m) {
                return Ok(());
            }
            p.push((m.to_string(), stop.clone()));
        }
        self.change(|s| s.pull(m).ours = true);
        let (mut why, mut whole) = (None, false);
        let out = self.client().stream("POST", "/v1/glyd/pull", &json!({"model": m, "stream": true}).to_string(), &mut |v| {
            if let Some(v) = v {
                why = v["error"].as_str().map(str::to_string).or(why.take());
                whole |= v["status"] == "success";
            }
            !stop.load(Ordering::SeqCst)
        });
        self.pulls.lock().unwrap_or_else(|e| e.into_inner()).retain(|(n, _)| n != m);
        self.change(|s| s.pulls.retain(|p| p.name != m));
        match (out, why) {
            _ if stop.load(Ordering::SeqCst) => Ok(()),
            (Err(e), _) => Err(format!("{m}: {e}")),
            (_, Some(why)) => Err(format!("{m}: {why}")),
            _ if !whole => Err(format!("{m}: the download stopped; ask for it again and it goes on from there")),
            _ => {
                let _ = self.ask();
                Ok(())
            }
        }
    }

    /// `glyd update --check`: said where there is a later release, and, where it was asked for, also where there is none or it failed.
    fn update(&self, asked: bool) {
        let off = self.glyd.as_deref().and_then(|g| glyd::json(g, &["config", "show", "service", "--json"])).is_some_and(|v| v["update_check"] == false);
        if !asked && (off || std::env::var("GLYD_NO_UPDATE_CHECK").is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "false" | "no" | "off"))) {
            return;
        }
        let said = match self.run(&["update", "--check"]) {
            Ok(t) => t.lines().last().unwrap_or_default().trim_start_matches("==> ").to_string(),
            Err(why) => why,
        };
        let later = said.contains("moves this install to");
        if later || asked {
            self.change(|s| s.update = Some((said, later)));
        }
    }
}
