//! The models of this computer as a person looks after them in Glyd Code's settings: which there are and what each takes, one taken out of memory or off the disk, and a model of
//! one's own over another (`variant`), with words it is always told, its way of writing, or an adapter.

use super::*;
use crate::config::ident;
use serde_json::{json, Value};

/// What a model takes, as the list says it: of one whose download was stopped, what the download goes on from.
fn taken(l: &crate::models::Local) -> String {
    match &l.part {
        None => size(l.bytes),
        Some(p) => p.kept.map_or("not fully downloaded".to_string(), |k| format!("{} so far", size(k))),
    }
}

/// Bytes as a disk's are given.
fn size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", (bytes as f64 / 1e6).round())
    }
}

impl Server {
    /// Every model of this computer, a person's own among them.
    pub(super) fn holdings(&self) -> Value {
        let (models, local) = (self.models(), (self.local)());
        let state = |id: &str| {
            let spec = models.spec(id, &self.manifest, &local, &ident).ok();
            let key = spec.as_ref().map(|s| s.arg.as_str()).unwrap_or(id);
            let pin = spec.as_ref().is_some_and(|s| self.pool.pin_set(key).unwrap_or(s.own.pin));
            (self.pool.status(key).to_string(), pin)
        };
        let mut data: Vec<Value> = local
            .iter()
            .map(|l| {
                let id = local_id(l);
                let (status, pinned) = state(&id);
                json!({"id": id, "repo": l.repo, "level": l.level, "bytes": l.bytes, "size": taken(l), "part": l.part.is_some(), "kept_by": l.kept_by.as_ref().map(|b| b.program),
                       "status": status, "pinned": pinned})
            })
            .collect();
        data.extend(self.variants().iter().map(|v| {
            let (status, pinned) = state(&v.name);
            json!({"id": v.name, "own": true, "from": v.from, "system": v.system, "adapter": v.adapter, "bytes": 0, "size": "", "status": status, "pinned": pinned})
        }));
        json!({"object": "glyd.holdings", "data": data, "size": size(local.iter().filter(|l| l.kept_by.is_none()).map(|l| l.bytes).sum())})
    }

    /// The model that `v` names taken off this computer. Without `"yes": true` it says what that frees.
    pub(super) fn remove(&self, v: &Value) -> Result<Value, settings::No> {
        let name = v["model"].as_str().unwrap_or("");
        let here = self.holdings();
        let Some(one) = here["data"].as_array().into_iter().flatten().find(|m| m["id"] == name) else {
            return Err(settings::No::new(404, &format!("{name} isn't on this computer.")));
        };
        if let Some(why) = (self.local)().iter().find(|l| l.repo == name).and_then(not_ours) {
            return Err(settings::No::new(400, &format!("{why}.")));
        }
        if v["yes"] != true {
            let words = match one["own"] == true {
                true => {
                    format!("{name} is your own version of {}, which stays. Its instructions and settings are deleted.", one["from"].as_str().unwrap_or(""))
                }
                false => {
                    format!("Remove {name} and free up {}? To use it again later, you'll have to download it again.", size(one["bytes"].as_u64().unwrap_or(0)))
                }
            };
            return Ok(json!({"object": "glyd.removed", "words": words, "label": "Remove"}));
        }
        let gone = self.removed(name)?;
        let freed = gone["freed_bytes"].as_u64().unwrap_or(0);
        Ok(
            json!({"object": "glyd.removed", "done": true, "words": if freed > 0 { format!("{name} is removed. That freed up {}.", size(freed)) } else { format!("{name} is removed.") }}),
        )
    }

    /// The model that `v` names taken out of memory. One that is answering stays.
    pub(super) fn rest(&self, v: &Value) -> Result<Value, settings::No> {
        let name = v["model"].as_str().unwrap_or("");
        let spec = self.spec_now(&self.models(), name)?;
        if !self.pool.is_loaded(&spec.arg) {
            return Ok(json!({"object": "glyd.unloaded", "words": format!("{name} isn't loaded.")}));
        }
        match self.pool.unload(Some(&spec.arg)) {
            0 => Err(settings::No::new(409, &format!("{name} is answering right now. Try again when it's done."))),
            _ => Ok(json!({"object": "glyd.unloaded", "words": format!("{name} is unloaded. The next message to it loads it again.")})),
        }
    }

    /// A model of the person's own: `name`, over the model `from`, with `system` (words it is told each time), `temperature` and `adapter` where they are given. One of that name
    /// is replaced only with `"yes": true`.
    pub(super) fn own_model(&self, v: &Value) -> Result<Value, settings::No> {
        let dir = self.models().variants.clone().ok_or_else(|| "This Glyd can't save models of your own.".to_string())?;
        let text = |k: &str| v[k].as_str().map(str::trim).filter(|t| !t.is_empty()).map(str::to_string);
        let name = crate::variant::clean_name(&text("name").ok_or_else(|| "It needs a name.".to_string())?, &self.manifest)?;
        let from = text("from").ok_or_else(|| "Choose a model to base it on.".to_string())?;
        let mut x = crate::variant::Variant { name: name.clone(), from: from.clone(), system: text("system"), adapter: text("adapter"), ..Default::default() };
        if let Some(t) = text("temperature") {
            let t: f64 = t.parse().ok().filter(|t| (0.0..=2.0).contains(t)).ok_or_else(|| format!("{t} isn't a number from 0 to 2."))?;
            x.set("temperature", &json!(t))?;
        }
        if v["yes"] != true && crate::variant::load_in(&dir, &name, &self.manifest).is_some() {
            return Ok(json!({"object": "glyd.own", "words": format!("You already have a model of your own named {name}."), "label": "Replace"}));
        }
        // (over a model that is here: a message to it then loads it)
        Models { variants: None, ..(*self.models()).clone() }.spec(&from, &self.manifest, &(self.local)(), &ident)?;
        crate::variant::save_in(&dir, &x, &self.manifest)?;
        self.pool.unload(Some(&name));
        self.pool.events.emit("created", &name, &from, json!({}));
        Ok(json!({"object": "glyd.own", "done": true, "model": name, "words": format!("{name} is ready. You'll find it in the list of models.")}))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{live_with, Fakes};
    use super::*;

    /// A part of a model is on the list of what this computer has, as what has come of it, and on none of those that a model is chosen from.
    #[test]
    fn a_part_of_a_model_takes_its_room_and_is_not_chosen() {
        let model =
            |part| crate::models::Local { repo: "a/x".into(), bytes: 1_200_000_000, level: "penguin".into(), name: None, license: None, part, kept_by: None };
        let of = |kept| model(Some(crate::models::Part { kept, rest: None }));
        assert_eq!([of(Some(960_000_000)), of(None), model(None)].map(|l| taken(&l)), ["960 MB so far", "not fully downloaded", "1.2 GB"]);
        assert_eq!(listed(&[of(None)], &[], &|_| None), Vec::<String>::new());
        assert_eq!(listed(&[model(None)], &[], &|_| None), ["a/x"]);
    }

    #[test]
    fn a_model_is_removed_at_the_persons_yes_alone_and_one_of_their_own_is_made() {
        let dir = std::env::temp_dir().join(format!("glyd-own-{}-{}", std::process::id(), random_hex(6)));
        let (_, sv) = live_with(&Fakes::new(), None, None, true, Models { variants: Some(dir.clone()), usual_max: 2, ..Models::default() });
        let ids = || sv.holdings()["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        let before = ids();
        assert!(before.contains(&"a/x".to_string()), "{before:?}");
        let made = |v: Value| sv.own_model(&v);
        assert_eq!(made(json!({"name": "helper", "from": "a/x", "system": "Answer in one line.", "temperature": "0.2"})).unwrap()["done"], true);
        assert!(ids().contains(&"helper".to_string()));
        // (another of that name is asked about)
        let again = made(json!({"name": "helper", "from": "a/x"})).unwrap();
        assert!(again["done"].is_null() && again["label"] == "Replace", "{again}");
        for (bad, why) in
            [(json!({"from": "a/x"}), "name"), (json!({"name": "h"}), "base it on"), (json!({"name": "h", "from": "a/x", "temperature": "9"}), "0 to 2")]
        {
            assert!(format!("{:?}", made(bad).unwrap_err()).contains(why), "{why}");
        }
        let asked = sv.remove(&json!({"model": "helper"})).unwrap();
        assert!(asked["done"].is_null() && ids().contains(&"helper".to_string()), "{asked}");
        assert_eq!(sv.remove(&json!({"model": "helper", "yes": true})).unwrap()["done"], true);
        assert_eq!(ids(), before);
        assert!(sv.remove(&json!({"model": "no/such", "yes": true})).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
