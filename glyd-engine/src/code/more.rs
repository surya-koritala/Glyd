//! The models that are not on this computer and that a person can have from inside Glyd Code, at the end of its list of models: the catalog's recent ones that this
//! computer runs, each with the size of its download. They are looked for when the list is first opened, and each is in the list as soon as it is found; until then the
//! list has those of the last time, out of a file of this account's. One is downloaded only when it is asked for by its name.

use super::{in_a_query, which, Asker, Stop, ANSWER};
use crate::service::{Behind, Role};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Looked {
    begun: bool,
    /// Whether it is still looked for more.
    on: bool,
    found: Vec<which::Offer>,
    /// Those that the person looked for by their names, the last first: they stay when the list is looked for, as the download of one may be stopped and gone on with.
    named: Vec<which::Offer>,
    /// What the last look found, as it was said then: in the list until this one has ended.
    before: Vec<Value>,
    /// Why there may be more than was found.
    why: Option<String>,
    /// When a look ended that found less than there may be.
    ended: Option<Instant>,
}

/// How long it is until such a look is made again. (A page asks for the list every second while a download goes on.)
const AGAIN: Duration = Duration::from_secs(30);

pub(super) struct Downloads {
    asker: Asker,
    service: Arc<Behind>,
    cache: PathBuf,
    /// Where what was found is kept for the next time.
    kept: PathBuf,
    looked: Mutex<Looked>,
}

/// What the models of a list are bound with: only what this account's Glyd of this version found is shown again.
fn bound(secret: &str, data: &Value) -> String {
    crate::service::hex(&crate::service::hmac_sha256(secret.as_bytes(), format!("more\n{}\n{data}", env!("CARGO_PKG_VERSION")).as_bytes()))
}

fn keep(at: &Path, secret: &str, data: &Value) {
    // (a list that cannot be kept is looked for again the next time)
    let _ = crate::own_settings::write(at, &json!({"data": data, "mac": bound(secret, data)}).to_string());
}

fn kept(at: &Path, secret: &str) -> Vec<Value> {
    let v: Value = std::fs::read(at).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if v["mac"].as_str() != Some(&bound(secret, &v["data"])) {
        return Vec::new();
    }
    v["data"].as_array().cloned().unwrap_or_default()
}

impl Downloads {
    pub(super) fn new(asker: Asker, service: Arc<Behind>, cache: PathBuf, kept: PathBuf) -> Downloads {
        Downloads { asker, service, cache, kept, looked: Mutex::default() }
    }

    fn looked(&self) -> MutexGuard<'_, Looked> {
        self.looked.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The bytes of the graphics card's memory that a model has when the service has unloaded those it holds. None: it holds none there.
    fn room(&self) -> Option<u64> {
        let list = self.asker.ask(Role::Service, self.service.port(), "/v1/models", None, ANSWER).ok()?;
        let loaded = list["data"].as_array()?.iter().filter(|m| m["status"] == "loaded").filter_map(|m| m["id"].as_str());
        room_of(
            loaded.filter_map(|id| self.asker.ask(Role::Service, self.service.port(), &format!("/v1/glyd/info?model={}", in_a_query(id)), None, ANSWER).ok()),
        )
    }

    /// The models of the last look that are still not here and that the disk has room for.
    fn of_last_time(&self) -> Vec<Value> {
        let before = kept(&self.kept, &self.asker.secret);
        let list = self.asker.ask(Role::Service, self.service.port(), "/v1/models", None, ANSWER).unwrap_or_default();
        let here: Vec<&str> = list["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str()).collect();
        let disk = which::room_on_the_disk(&self.cache);
        let there = |m: &Value| m["bytes"].as_u64().is_some_and(|b| which::goes_on(disk, b)) && m["id"].as_str().is_some_and(|id| !here.contains(&id));
        before.into_iter().filter(there).collect()
    }

    /// One more that the look found: it is in the list, and in the one that is kept, as Glyd Code may be closed before the look has ended.
    fn found(&self, o: which::Offer) {
        let mut looked = self.looked();
        looked.add(o);
        keep(&self.kept, &self.asker.secret, &json!(looked.list()));
    }

    fn look(&self) -> Result<(), String> {
        if let Some(by) = crate::net::offline() {
            return Err(format!("Glyd is offline ({by}), so nothing can be downloaded"));
        }
        let before = self.of_last_time();
        self.looked().before = before;
        let manifest = crate::models::Manifest::load();
        let room = self.room();
        let wanted = which::Wanted { whose: which::Whose::Agent, context: None, flags: super::settings_of("").unwrap_or_default() };
        let why = Mutex::new(None);
        let seen = |fits: &which::Fits, e: &crate::models::Entry| {
            if fits.grade() == 0 {
                return;
            }
            let stop = match which::as_downloaded(&wanted, fits.clone(), e, room) {
                Ok(Some((fits, bytes))) if bytes > 0 && which::goes_on(which::room_on_the_disk(&self.cache), bytes + fits.grows) => {
                    return self.found(which::Offer::of(fits, e, bytes, &self.cache));
                }
                Ok(_) => return,
                Err(Stop::Why(w) | Stop::Code(w, _) | Stop::Room(w, _)) => w,
                Err(Stop::CtrlC) => "it was stopped".into(),
            };
            *why.lock().unwrap_or_else(|e| e.into_inner()) = Some(stop);
        };
        let ranked = which::ranked(&wanted, &manifest, room, &seen).map(|_| ());
        if let Some(s) = crate::hub::busy() {
            return Err(format!("the Hugging Face Hub {}", crate::hub::no_more(s)));
        }
        ranked.map_err(|_| "Glyd couldn't work out what this computer can run".to_string())?;
        let why = why.into_inner().unwrap_or_else(|e| e.into_inner());
        why.map_or(Ok(()), Err)
    }
}

impl Looked {
    /// A new look begins. What the person had looked for stays in the list, but for what is here whole by now (`here`: the repos that are).
    fn begin(&mut self, here: &[String]) {
        let mut named = std::mem::take(&mut self.named);
        named.retain(|o| !here.contains(&o.repo));
        *self = Looked { begun: true, on: true, named, ..Looked::default() };
    }

    /// One that the person looked for by its name.
    fn asked(&mut self, o: which::Offer) {
        self.named.retain(|x| x.fits.name != o.fits.name);
        self.named.insert(0, o);
    }

    /// One more that was found, at its place: the best first.
    fn add(&mut self, o: which::Offer) {
        self.found.retain(|x| x.fits.name != o.fits.name);
        let at = self.found.iter().position(|x| which::better(&o.fits, &x.fits).is_lt()).unwrap_or(self.found.len());
        self.found.insert(at, o);
    }

    /// What the list has: those of the last time keep their places while it is looked, each as it is now once it was found again, and the new ones follow them.
    fn list(&self) -> Vec<Value> {
        let mut found: Vec<Value> = self.found.iter().map(said).collect();
        let mut all: Vec<Value> = Vec::new();
        for old in &self.before {
            let now = found.iter().position(|m| m["id"] == old["id"]).map(|i| found.remove(i));
            all.push(now.unwrap_or_else(|| old.clone()));
        }
        all.extend(found);
        // (the person's own before them)
        let named: Vec<Value> = self.named.iter().map(said).collect();
        all.retain(|m| !named.iter().any(|n| n["id"] == m["id"]));
        named.into_iter().chain(all).collect()
    }
}

/// The free bytes of a card and all that these models (`GET /v1/glyd/info` of each) hold of it.
fn room_of(infos: impl Iterator<Item = Value>) -> Option<u64> {
    let mut room = None;
    for v in infos {
        let m = &v["memory"];
        if let (Some(free), Some(held)) = (m["device_free_bytes"].as_u64(), m["engine_bytes"].as_u64()) {
            room = Some(room.unwrap_or(free) + held);
        }
    }
    room
}

/// A model's name out of what a person types or pastes: a name, a Hub id, or the address of its page there.
fn named(typed: &str) -> String {
    let t = typed.trim().trim_end_matches('/');
    let t = t.strip_prefix("https://").or_else(|| t.strip_prefix("http://")).unwrap_or(t);
    let Some(rest) = ["huggingface.co/", "www.huggingface.co/", "hf.co/"].iter().find_map(|h| t.strip_prefix(h)) else {
        return t.split_whitespace().last().unwrap_or("").to_string();
    };
    // (the page of one of its files is the model's too)
    let id = rest.split(['?', '#']).next().unwrap_or(rest);
    id.splitn(3, '/').take(2).collect::<Vec<_>>().join("/")
}

impl Downloads {
    /// The model that a person named, looked at before anything of it is downloaded: how it runs here, what is to be downloaded, and why not where it does not.
    fn one(&self, typed: &str) -> Result<which::Offer, String> {
        let name = named(typed);
        if let Some(by) = crate::net::offline() {
            return Err(format!("Glyd is offline ({by}), so nothing can be downloaded"));
        }
        let manifest = crate::models::Manifest::load();
        let (repo, _) = crate::service::hub_model(&name, &manifest).map_err(|(_, why)| why)?;
        let known = manifest.families.iter().flat_map(|f| &f.models).find(|e| e.repo == repo).cloned();
        let entry = known.unwrap_or_else(|| crate::models::Entry {
            size: String::new(),
            repo,
            default: false,
            released: None,
            packs: None,
            ready: None,
            license: None,
            gated: false,
            bytes: None,
            parameters: None,
        });
        let words = |stop| match stop {
            Stop::Why(w) | Stop::Code(w, _) | Stop::Room(w, _) => w,
            Stop::CtrlC => "it was stopped".to_string(),
        };
        let room = self.room();
        let wanted = which::Wanted { whose: which::Whose::Agent, context: None, flags: super::settings_of("").unwrap_or_default() };
        let fits = match which::one_named(&wanted, &name, room).map_err(words)? {
            Ok(fits) => fits,
            Err(why) => return Err(format!("{name} doesn't run on this computer: {why}")),
        };
        let (fits, bytes) = which::as_downloaded(&wanted, fits, &entry, room)
            .map_err(words)?
            .ok_or_else(|| format!("{name} can't use tools, and a coding agent needs them for everything it does. To chat with it: glyd run {name}"))?;
        if bytes == 0 {
            return Err(format!("{} is already on this computer.", fits.name));
        }
        if !which::goes_on(which::room_on_the_disk(&self.cache), bytes + fits.grows) {
            return Err(format!("{} is a {} download, and there isn't enough room on the disk.", fits.name, crate::models::size(bytes)));
        }
        Ok(which::Offer::of(fits, &entry, bytes, &self.cache))
    }
}

/// An offer as the list has it.
fn said(o: &which::Offer) -> Value {
    json!({
        "id": o.fits.name, "repo": o.repo, "released": o.released, "license": o.license, "bytes": o.bytes, "into": o.into,
        "runs": o.fits.where_it_runs(), "takes": format!("{} at 100 Mbps", which::how_long(o.bytes, which::LINE)),
    })
}

impl crate::service::More for Downloads {
    fn list(self: Arc<Self>) -> Value {
        let mut looked = self.looked();
        if !looked.begun && looked.ended.is_none_or(|at| at.elapsed() >= AGAIN) {
            let here = crate::models::scan(&self.cache, &crate::models::Manifest::load());
            looked.begin(&here.into_iter().filter(|l| l.part.is_none()).map(|l| l.repo).collect::<Vec<_>>());
            let me = self.clone();
            let begun = std::thread::Builder::new().name("more".into()).spawn(move || {
                let why = me.look().err();
                let mut looked = me.looked();
                looked.before = Vec::new();
                if why.is_none() {
                    keep(&me.kept, &me.asker.secret, &json!(looked.list()));
                }
                // (what stood in the way may be gone when the list is opened again)
                (looked.on, looked.begun, looked.ended, looked.why) = (false, why.is_none(), why.is_some().then(Instant::now), why);
            });
            if begun.is_err() {
                *looked = Looked::default();
            }
        }
        json!({"object": "glyd.more", "looking": looked.on, "why": looked.why, "data": looked.list()})
    }

    fn bytes(&self, name: &str) -> Option<u64> {
        self.looked().list().iter().find(|m| m["id"] == name).and_then(|m| m["bytes"].as_u64())
    }

    fn wanted(&self, body: &[u8]) -> Result<String, String> {
        let v: Value = serde_json::from_slice(body).unwrap_or_default();
        let name = v["model"].as_str().unwrap_or("");
        match self.looked().list().iter().any(|m| m["id"] == name) {
            true => Ok(name.to_string()),
            false => Err(format!("{name} isn't one of the models offered here. glyd pull downloads any model.")),
        }
    }

    fn looked_at(&self, body: &[u8]) -> Option<Result<Value, String>> {
        let v: Value = serde_json::from_slice(body).unwrap_or_default();
        let typed = v["look"].as_str()?;
        Some(self.one(typed).map(|o| {
            let one = said(&o);
            self.looked().asked(o);
            one
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::More;

    #[test]
    fn only_a_model_that_was_offered_is_downloaded() {
        let manifest = crate::models::Manifest::load();
        let e = manifest.families.iter().flat_map(|f| &f.models).next().unwrap();
        let plan = json!({"level": "linnet", "context": 32_768, "parameters": 8e9, "placement": {"kind": "gpu"}, "degrade": {"loads": true, "steps": []}});
        let d = Downloads::new(Asker { secret: "mine".into(), key: None, least: 0 }, Behind::at(1), PathBuf::from("models"), PathBuf::from("more"));
        let fits = which::Fits::of(which::Whose::Agent, "fam:8b", &plan).unwrap();
        *d.looked() = Looked { begun: true, on: true, found: vec![which::Offer::of(fits, e, 4_500_000_000, &d.cache)], ..Looked::default() };
        let d = Arc::new(d);
        let v = d.clone().list();
        assert_eq!((v["looking"].as_bool(), v["data"].as_array().map(Vec::len)), (Some(true), Some(1)));
        let one = &v["data"][0];
        assert_eq!((one["id"].as_str(), one["bytes"].as_u64(), one["into"].as_str()), (Some("fam:8b:linnet"), Some(4_500_000_000), Some("models")));
        assert_eq!(one["repo"], e.repo);
        assert_eq!(
            (one["takes"].as_str(), one["runs"].as_str()),
            (Some("6 minutes at 100 Mbps"), Some("on the graphics card, with a chat length of 32,768 tokens"))
        );
        assert_eq!(d.wanted(br#"{"model":"fam:8b:linnet"}"#).as_deref(), Ok("fam:8b:linnet"));
        for other in [&br#"{"model":"fam:8b"}"#[..], b"{}", b"words"] {
            assert!(d.wanted(other).unwrap_err().contains("isn't one of the models offered"));
        }
    }

    /// What a person found by its name stays one of those offered when the list is first looked for, as a page does once its download has begun, and when it is looked for anew: a
    /// download that is stopped is gone on with by the same name. Once it is here whole it is no offer any more. (Seen on GitHub's machines: Resume, pressed right after Stop, was
    /// refused, until the look that follows a stop had put the model back into the list.)
    #[test]
    fn a_model_that_was_asked_for_by_name_stays_when_the_list_is_looked_for_anew() {
        let manifest = crate::models::Manifest::load();
        let e = manifest.families.iter().flat_map(|f| &f.models).next().unwrap();
        let plan = json!({"level": "linnet", "context": 32_768, "parameters": 8e9, "placement": {"kind": "gpu"}, "degrade": {"loads": true, "steps": []}});
        let offer = |name: &str| which::Offer::of(which::Fits::of(which::Whose::Agent, name, &plan).unwrap(), e, 5, Path::new("models"));
        let d = Downloads::new(Asker { secret: "mine".into(), key: None, least: 0 }, Behind::at(1), PathBuf::from("models"), PathBuf::from("more"));
        let can = |name: &str| d.wanted(json!({"model": format!("{name}:linnet")}).to_string().as_bytes()).is_ok();
        d.looked().add(offer("fam:8b"));
        d.looked().asked(offer("org/mine"));
        assert!(can("org/mine") && can("fam:8b"));
        d.looked().begin(&[]);
        assert!(can("org/mine") && !can("fam:8b"));
        // (the look finds it too: it is there once)
        d.looked().add(offer("org/mine"));
        assert_eq!(d.looked().list().len(), 1);
        d.looked().begin(std::slice::from_ref(&e.repo));
        assert!(!can("org/mine"));
        // (a look that ended with a reason is not made again at once)
        let d = Arc::new(d);
        *d.looked() = Looked { ended: Some(Instant::now()), why: Some("one did not answer".into()), ..Looked::default() };
        let v = d.clone().list();
        assert_eq!((v["looking"].as_bool(), v["why"].as_str()), (Some(false), Some("one did not answer")));
    }

    /// While it is looked, the models of the last time are there at once and keep their places; each that is found is in the list right away, the best first.
    #[test]
    fn the_list_has_each_model_as_soon_as_it_is_found() {
        let manifest = crate::models::Manifest::load();
        let e = manifest.families.iter().flat_map(|f| &f.models).next().unwrap();
        let offer = |name: &str, billions: f64, bytes: u64| {
            let plan = json!({"level": "linnet", "context": 32_768, "parameters": billions * 1e9, "placement": {"kind": "gpu"}, "degrade": {"loads": true, "steps": []}});
            which::Offer::of(which::Fits::of(which::Whose::Agent, name, &plan).unwrap(), e, bytes, Path::new("models"))
        };
        let ids = |l: &Looked| l.list().iter().map(|m| (m["id"].as_str().unwrap().to_string(), m["bytes"].as_u64().unwrap())).collect::<Vec<_>>();
        let of = |all: &[(&str, u64)]| all.iter().map(|(n, b)| (format!("{n}:linnet"), *b)).collect::<Vec<_>>();
        let mut l = Looked { begun: true, on: true, ..Looked::default() };
        for (name, billions) in [("fam:8b", 8.0), ("fam:30b", 30.0), ("fam:14b", 14.0)] {
            l.add(offer(name, billions, 5));
        }
        assert_eq!(ids(&l), of(&[("fam:30b", 5), ("fam:14b", 5), ("fam:8b", 5)]));
        // (kept for the next time, for this account alone)
        let at = std::env::temp_dir().join(format!("glyd-more-{}", crate::service::random_hex(8)));
        keep(&at, "mine", &json!(l.list()));
        assert_eq!(kept(&at, "mine"), l.list());
        assert!(kept(&at, "another's").is_empty());
        let mut next = Looked { before: kept(&at, "mine"), ..Looked::default() };
        std::fs::write(&at, std::fs::read_to_string(&at).unwrap().replace("fam:8b", "bad:8b")).unwrap();
        assert!(kept(&at, "mine").is_empty());
        std::fs::remove_file(&at).unwrap();
        next.add(offer("fam:8b", 8.0, 7));
        next.add(offer("new:70b", 70.0, 9));
        assert_eq!(ids(&next), of(&[("fam:30b", 5), ("fam:14b", 5), ("fam:8b", 7), ("new:70b", 9)]));
        next.before = Vec::new();
        assert_eq!(ids(&next), of(&[("new:70b", 9), ("fam:8b", 7)]));
        // (closed while it still looks: what was there and what was found by then are kept)
        let d = Downloads::new(Asker { secret: "mine".into(), key: None, least: 0 }, Behind::at(1), PathBuf::from("models"), at.clone());
        *d.looked() = Looked { begun: true, on: true, before: l.list(), ..Looked::default() };
        d.found(offer("new:70b", 70.0, 9));
        assert_eq!(kept(&at, "mine"), d.looked().list());
        assert_eq!(kept(&at, "mine").len(), 4);
        std::fs::remove_file(&at).unwrap();
    }

    #[test]
    fn a_model_is_named_as_a_person_pastes_it() {
        for (typed, name) in [
            (" qwen4:35b ", "qwen4:35b"),
            ("Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B"),
            ("https://huggingface.co/Qwen/Qwen4-35B-A3B/", "Qwen/Qwen4-35B-A3B"),
            ("https://huggingface.co/org/model-GGUF/blob/main/model-Q4_K_M.gguf?download=true", "org/model-GGUF"),
            ("hf.co/org/model#files", "org/model"),
            ("glyd pull qwen4:35b", "qwen4:35b"),
        ] {
            assert_eq!(named(typed), name);
        }
    }

    #[test]
    fn the_models_in_memory_make_room_for_the_next_one() {
        let info = |free: u64, held: u64| json!({"memory": {"device_free_bytes": free, "engine_bytes": held}});
        assert_eq!(room_of([info(2, 9), info(2, 4)].into_iter()), Some(15));
        assert_eq!(room_of([json!({"memory": {"device_free_bytes": null, "engine_bytes": 3}})].into_iter()), None);
        assert_eq!(room_of([].into_iter()), None);
    }
}
