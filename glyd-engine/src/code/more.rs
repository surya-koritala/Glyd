//! The models that are not on this computer and that a person can have from inside Glyd Code, at the end of its list of models: the catalog's recent ones that this
//! computer runs, each with the size of its download. They are looked for when the list is first opened; one is downloaded only when it is asked for by its name.

use super::{in_a_query, which, Asker, Stop, ANSWER};
use crate::service::Role;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Default)]
struct Looked {
    begun: bool,
    /// Whether it is still looked for more.
    on: bool,
    found: Vec<which::Offer>,
    /// Why there may be more than was found.
    why: Option<String>,
}

pub(super) struct Downloads {
    asker: Asker,
    /// The service's port.
    port: u16,
    cache: PathBuf,
    looked: Mutex<Looked>,
}

impl Downloads {
    pub(super) fn new(asker: Asker, port: u16, cache: PathBuf) -> Downloads {
        Downloads { asker, port, cache, looked: Mutex::default() }
    }

    fn looked(&self) -> MutexGuard<'_, Looked> {
        self.looked.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The bytes of the graphics card's memory that a model has when the service has unloaded those it holds. None: it holds none there.
    fn room(&self) -> Option<u64> {
        let list = self.asker.ask(Role::Service, self.port, "/v1/models", None, ANSWER).ok()?;
        let loaded = list["data"].as_array()?.iter().filter(|m| m["status"] == "loaded").filter_map(|m| m["id"].as_str());
        room_of(loaded.filter_map(|id| self.asker.ask(Role::Service, self.port, &format!("/v1/glyd/info?model={}", in_a_query(id)), None, ANSWER).ok()))
    }

    fn look(&self) -> Result<(), String> {
        if let Some(by) = crate::net::offline() {
            return Err(format!("nothing is downloaded offline ({by})"));
        }
        let manifest = crate::models::Manifest::load();
        let room = self.room();
        let wanted = which::Wanted { whose: which::Whose::Agent, context: None, flags: Vec::new() };
        let (ranked, _) = which::ranked(&wanted, &manifest, room).map_err(|_| "it could not be worked out what this computer runs".to_string())?;
        let mut why = Ok(());
        for (fits, e) in ranked.into_iter().filter(|(f, _)| f.grade() > 0) {
            match which::as_downloaded(&wanted, fits, e, room) {
                Ok(Some((fits, bytes))) if bytes > 0 && which::goes_on(which::room_on_the_disk(&self.cache), bytes + fits.grows) => {
                    self.looked().found.push(which::Offer::of(fits, e, bytes, &self.cache));
                }
                Ok(_) => {}
                Err(Stop::Why(w) | Stop::Code(w, _) | Stop::Room(w, _)) => why = Err(w),
                Err(Stop::CtrlC) => return Err("it was stopped".into()),
            }
        }
        why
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

impl crate::service::More for Downloads {
    fn list(self: Arc<Self>) -> Value {
        let mut looked = self.looked();
        if !looked.begun {
            *looked = Looked { begun: true, on: true, ..Looked::default() };
            let me = self.clone();
            let begun = std::thread::Builder::new().name("more".into()).spawn(move || {
                let why = me.look().err();
                let mut looked = me.looked();
                // (what stood in the way may be gone when the list is opened again)
                (looked.on, looked.begun, looked.why) = (false, why.is_none(), why);
            });
            if begun.is_err() {
                *looked = Looked::default();
            }
        }
        let of = |o: &which::Offer| {
            json!({
                "id": o.fits.name, "repo": o.repo, "released": o.released, "license": o.license, "bytes": o.bytes, "into": o.into,
                "runs": o.fits.where_it_runs(), "takes": format!("{} at 100 Mbit/s", which::how_long(o.bytes, which::LINE)),
            })
        };
        json!({"object": "glyd.more", "looking": looked.on, "why": looked.why, "data": looked.found.iter().map(of).collect::<Vec<_>>()})
    }

    fn wanted(&self, body: &[u8]) -> Result<String, String> {
        let v: Value = serde_json::from_slice(body).unwrap_or_default();
        let name = v["model"].as_str().unwrap_or("");
        match self.looked().found.iter().any(|o| o.fits.name == name) {
            true => Ok(name.to_string()),
            false => Err(format!("{name} is none of the models offered here for a download: glyd pull has any")),
        }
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
        let d = Downloads::new(Asker { secret: "mine".into(), key: None }, 1, PathBuf::from("models"));
        let fits = which::Fits::of(which::Whose::Agent, "fam:8b", &plan).unwrap();
        *d.looked() = Looked { begun: true, on: true, found: vec![which::Offer::of(fits, e, 4_500_000_000, &d.cache)], why: None };
        let d = Arc::new(d);
        let v = d.clone().list();
        assert_eq!((v["looking"].as_bool(), v["data"].as_array().map(Vec::len)), (Some(true), Some(1)));
        let one = &v["data"][0];
        assert_eq!((one["id"].as_str(), one["bytes"].as_u64(), one["into"].as_str()), (Some("fam:8b:linnet"), Some(4_500_000_000), Some("models")));
        assert_eq!(one["repo"], e.repo);
        assert_eq!(
            (one["takes"].as_str(), one["runs"].as_str()),
            (Some("6 minutes at 100 Mbit/s"), Some("on the graphics card, with a context of 32768 tokens"))
        );
        assert_eq!(d.wanted(br#"{"model":"fam:8b:linnet"}"#).as_deref(), Ok("fam:8b:linnet"));
        for other in [&br#"{"model":"fam:8b"}"#[..], b"{}", b"words"] {
            assert!(d.wanted(other).unwrap_err().contains("none of the models offered"));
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
