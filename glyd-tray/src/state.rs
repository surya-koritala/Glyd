//! What the icon knows: the service's state, its models and what is being downloaded, as the service's answers and events say them. No thread, no window and no
//! file here: an answer or an event goes in, and the menu (menu.rs) is made of what comes out.

use serde_json::Value;

/// The service's port where nothing says another.
pub const PORT: u16 = 11434;

#[derive(Debug, Clone, Default, PartialEq)]
pub enum Service {
    /// Not looked at yet.
    #[default]
    Unknown,
    /// There is no `glyd` beside this program or on the PATH.
    NoGlyd,
    /// Nothing answers on the port, and the service is not one of this account's.
    NotInstalled,
    /// It is installed, and does not run.
    Stopped,
    /// It was asked to start, or to stop.
    Moving(&'static str),
    Running,
    /// Something else has its port.
    PortTaken,
    /// It wants an API key this program was not started with.
    KeyWanted,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Model {
    pub name: String,
    /// `unloaded`, `loading`, `loaded` or `sleeping`, as `/v1/models` says it.
    pub status: String,
    pub pinned: bool,
    /// Requests being answered now.
    pub in_flight: u64,
    pub gpu_bytes: Option<u64>,
    /// The minutes, a part of one counted whole, after which it is unloaded if no request comes; None while it answers one, or where nothing unloads it.
    pub unload_in: Option<u64>,
    /// What its files take.
    pub disk_bytes: Option<u64>,
    /// The one a request that names no model gets.
    pub default: bool,
}

impl Model {
    pub fn loaded(&self) -> bool {
        self.status == "loaded"
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pull {
    pub name: String,
    pub completed: u64,
    pub total: u64,
    /// This program asked for it, and can stop it.
    pub ours: bool,
}

/// The settings the menu shows, as the config file and the environment give them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Settings {
    pub keep_alive: String,
    pub allow_pull: bool,
}

/// A model that can be downloaded by a name of Glyd's own.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Name {
    pub family: String,
    pub size: String,
    pub default: bool,
}

impl Name {
    pub fn full(&self) -> String {
        format!("{}:{}", self.family, self.size)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    pub service: Service,
    pub version: Option<String>,
    pub port: u16,
    pub models: Vec<Model>,
    pub pulls: Vec<Pull>,
    pub settings: Settings,
    pub names: Vec<Name>,
    /// Whether the service starts at login (None: not installed, or not known).
    pub at_login: Option<bool>,
    pub icon_at_login: bool,
    /// What the last action or the service had to say, until it is dismissed.
    pub note: Option<String>,
    /// A setting was changed that the running service reads when it starts.
    pub restart: bool,
    /// What `glyd update --check` said last, and whether it is that there is a later release.
    pub update: Option<(String, bool)>,
}

impl State {
    /// `/v1/models`, `/v1/glyd/service` and `/api/tags`: the models there are, with what each one is doing.
    pub fn answered(&mut self, models: &Value, service: &Value, tags: &Value) {
        self.service = Service::Running;
        self.version = service["version"].as_str().map(str::to_string);
        let held = service["models"].as_array().cloned().unwrap_or_default();
        let sizes = tags["models"].as_array().cloned().unwrap_or_default();
        self.models = models["data"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| {
                let name = m["id"].as_str()?.to_string();
                let now = held.iter().find(|h| h["name"] == m["id"] || h["model"] == m["id"]);
                Some(Model {
                    status: m["status"].as_str().unwrap_or("unloaded").to_string(),
                    pinned: now.is_some_and(|h| h["pinned"] == true),
                    in_flight: now.and_then(|h| h["in_flight"].as_u64()).unwrap_or(0),
                    gpu_bytes: now.and_then(|h| h["gpu_bytes"].as_u64()).filter(|&b| b > 0),
                    unload_in: now.and_then(|h| h["unload_in_secs"].as_u64()).map(|s| s.div_ceil(60).max(1)),
                    disk_bytes: sizes.iter().find(|t| t["name"] == m["id"]).and_then(|t| t["size"].as_u64()).filter(|&b| b > 0),
                    default: m["default"] == true,
                    name,
                })
            })
            .collect();
    }

    /// The service does not answer: why, as far as is known.
    pub fn gone(&mut self, why: Service) {
        self.service = why;
        self.version = None;
        self.models.clear();
        self.pulls.clear();
        // (it reads its settings when it starts again)
        self.restart = false;
    }

    /// An event of `/v1/glyd/events`. Whether the models are to be asked for again: one was loaded, unloaded, downloaded or deleted.
    pub fn event(&mut self, v: &Value) -> bool {
        let (event, name) = (v["event"].as_str().unwrap_or_default(), v["name"].as_str().unwrap_or_default());
        match event {
            "pulling" => {
                let p = self.pull(name);
                p.completed = v["completed"].as_u64().unwrap_or(p.completed);
                p.total = v["total"].as_u64().unwrap_or(p.total);
                false
            }
            "pulled" | "pull_cancelled" | "pull_failed" => {
                let ours = self.pulls.iter().any(|p| p.name == name && p.ours);
                self.pulls.retain(|p| p.name != name);
                // (one this program asked for is said by its own answer too; another's failure is said by whoever asked for it)
                if event == "pulled" {
                    self.note = Some(format!("{name} is downloaded"));
                } else if event == "pull_failed" && ours {
                    self.note = Some(format!("{name}: {}", v["error"].as_str().unwrap_or("the download failed")));
                }
                event == "pulled"
            }
            "load_failed" => {
                self.note = Some(format!("{name} did not load: {}", v["error"].as_str().or(v["reason"].as_str()).unwrap_or("glyd doctor says more")));
                true
            }
            "loading" => {
                if let Some(m) = self.models.iter_mut().find(|m| m.name == name) {
                    m.status = "loading".into();
                }
                true
            }
            "" => false,
            _ => true,
        }
    }

    /// The download of `name`, made where there is none yet.
    pub fn pull(&mut self, name: &str) -> &mut Pull {
        let at = self.pulls.iter().position(|p| p.name == name).unwrap_or_else(|| {
            self.pulls.push(Pull { name: name.to_string(), ..Pull::default() });
            self.pulls.len() - 1
        });
        &mut self.pulls[at]
    }

    /// `glyd config show service --json`; `port` is the environment's (GLYD_SERVICE_PORT), which goes over the file's, as it does for `glyd ps`.
    pub fn configured(&mut self, v: &Value, port: Option<u16>) {
        let value = |name: &str| {
            let s = v["settings"].as_array()?.iter().find(|s| s["name"] == name)?;
            Some(if s["value"].is_null() { s["default"].clone() } else { s["value"].clone() })
        };
        // (with no port set the table's default is words, for more than one command)
        self.port = port.or_else(|| value("port")?.as_str()?.parse().ok()).unwrap_or(PORT);
        self.settings = Settings {
            keep_alive: value("keep-alive").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_else(|| "5m".into()),
            allow_pull: value("allow-pull").is_some_and(|v| v == true || v == "true"),
        };
    }

    /// `glyd names --json`: the names of the families that are not marked as older ones.
    pub fn named(&mut self, v: &Value) {
        self.names = v["families"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|f| f["legacy"] != true)
            .flat_map(|f| {
                let family = f["name"].as_str().unwrap_or_default().to_string();
                f["models"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(move |m| Some(Name { family: family.clone(), size: m["size"].as_str()?.to_string(), default: m["default"] == true }))
            })
            .collect();
    }

    /// The icon's own state: whether the service runs, whether it holds a model, and whether something is under way.
    pub fn mark(&self) -> Mark {
        let busy = !self.pulls.is_empty() || self.models.iter().any(|m| m.status == "loading") || matches!(self.service, Service::Moving(_));
        match self.service {
            _ if busy => Mark::Busy,
            Service::Running if self.models.iter().any(Model::loaded) => Mark::Loaded,
            Service::Running => Mark::Up,
            _ => Mark::Down,
        }
    }

    /// The state in one line, as the menu's head and the icon's tooltip say it.
    pub fn line(&self) -> String {
        let loaded = self.models.iter().filter(|m| m.loaded()).count();
        match &self.service {
            Service::Unknown => "Glyd".into(),
            Service::NoGlyd => "Glyd: the glyd program is not installed".into(),
            Service::NotInstalled => "Glyd: the service is not installed".into(),
            Service::Stopped => "Glyd: the service is stopped".into(),
            Service::Moving(how) => format!("Glyd: the service is {how}\u{2026}"),
            Service::PortTaken => format!("Glyd: another program has port {}", self.port),
            Service::KeyWanted => "Glyd: the service wants its API key".into(),
            Service::Running if loaded == 0 => "Glyd: running, no model loaded".into(),
            Service::Running if loaded == 1 => "Glyd: running, 1 model loaded".into(),
            Service::Running => format!("Glyd: running, {loaded} models loaded"),
        }
    }
}

/// How the icon looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mark {
    /// The service does not run: the mark is dim.
    Down,
    Up,
    /// A model is loaded: a dot beside the mark.
    Loaded,
    /// Something is being loaded, downloaded, started or stopped: a ring beside the mark.
    Busy,
}

/// Bytes as a person reads them: `2.9 GB`, `640 MB`.
pub fn size(b: u64) -> String {
    match b {
        0..=999_999 => format!("{} KB", b.div_ceil(1000)),
        1_000_000..=999_999_999 => format!("{} MB", b / 1_000_000),
        _ => format!("{:.1} GB", b as f64 / 1e9),
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::json;

    /// A service that runs with three models here, one loaded and one that sleeps.
    pub fn running() -> State {
        let mut s = State { port: 11434, ..State::default() };
        s.answered(
            &json!({"data": [
                {"id": "a:3b", "status": "loaded", "default": true}, {"id": "org/b", "status": "unloaded"}, {"id": "c:8b:linnet", "status": "sleeping"},
            ]}),
            &json!({"version": "0.41.0", "models": [{"name": "a:3b", "model": "org/a", "pinned": true, "in_flight": 2, "gpu_bytes": 3_200_000_000u64}]}),
            &json!({"models": [{"name": "a:3b", "size": 2_900_000_000u64}, {"name": "org/b", "size": 0}]}),
        );
        s
    }

    #[test]
    fn the_services_answers_are_put_together_by_the_models_name() {
        let s = running();
        assert_eq!(s.line(), "Glyd: running, 1 model loaded");
        assert_eq!(s.mark(), Mark::Loaded);
        let a = Model {
            name: "a:3b".into(),
            status: "loaded".into(),
            pinned: true,
            in_flight: 2,
            gpu_bytes: Some(3_200_000_000),
            unload_in: None,
            disk_bytes: Some(2_900_000_000),
            default: true,
        };
        assert_eq!(s.models[0], a);
        assert_eq!((s.models[1].status.as_str(), s.models[1].disk_bytes), ("unloaded", None));
    }

    #[test]
    fn events_move_the_state_and_say_when_to_ask_again() {
        let mut s = running();
        assert!(s.event(&json!({"event": "loading", "name": "org/b", "model": "org/b"})));
        assert_eq!((s.models[1].status.as_str(), s.mark()), ("loading", Mark::Busy));
        assert!(s.event(&json!({"event": "load_failed", "name": "org/b", "error": "no room"})));
        assert_eq!(s.note.as_deref(), Some("org/b did not load: no room"));
        // a download: its progress, and what is said when it ends
        s.pull("d:2b").ours = true;
        assert!(!s.event(&json!({"event": "pulling", "name": "d:2b", "completed": 5, "total": 10})));
        assert!(!s.event(&json!({"event": "pulling", "name": "d:2b", "file": "x", "completed": 7})));
        assert_eq!(s.pulls, [Pull { name: "d:2b".into(), completed: 7, total: 10, ours: true }]);
        assert!(!s.event(&json!({"event": "pull_failed", "name": "d:2b", "error": "the disk is full"})));
        assert_eq!((s.note.as_deref(), s.pulls.len()), (Some("d:2b: the disk is full"), 0));
        assert!(s.event(&json!({"event": "pulled", "name": "e"})));
        // the service gone: nothing of it is shown as if it were there
        s.restart = true;
        s.gone(Service::Stopped);
        assert_eq!((s.line().as_str(), s.models.len(), s.restart, s.mark()), ("Glyd: the service is stopped", 0, false, Mark::Down));
    }

    #[test]
    fn the_settings_and_the_names_are_read_from_glyds_own_json() {
        let mut s = State::default();
        s.configured(&json!({"settings": [{"name": "keep-alive", "value": null, "default": "5m"}, {"name": "allow-pull", "value": true}]}), None);
        assert_eq!((s.settings.clone(), s.port), (Settings { keep_alive: "5m".into(), allow_pull: true }, PORT));
        let v = json!({"settings": [
            {"name": "keep-alive", "value": "never", "default": "5m"}, {"name": "allow-pull", "value": null, "default": "off"},
            {"name": "port", "value": "9000", "default": "8000 for glyd serve"},
        ]});
        s.configured(&v, None);
        assert_eq!((s.settings.clone(), s.port), (Settings { keep_alive: "never".into(), allow_pull: false }, 9000));
        s.configured(&v, Some(9100));
        assert_eq!(s.port, 9100);
        s.named(&json!({"families": [
            {"name": "old", "legacy": true, "models": [{"size": "1b"}]}, {"name": "new", "legacy": false, "models": [{"size": "2b", "default": true}, {"size": "9b"}]},
        ]}));
        assert_eq!(s.names.iter().map(Name::full).collect::<Vec<_>>(), ["new:2b", "new:9b"]);
        assert_eq!([size(1), size(640_000_000), size(2_900_000_000)], ["1 KB", "640 MB", "2.9 GB"]);
    }
}
