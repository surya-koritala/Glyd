//! "Let other computers use it", for Glyd Code's settings: the one way there that opens Glyd to the network. It makes a key, shows it once, and says who can reach what. The key is in a
//! file of this account's beside its secret (`service::shared_key`), never in the settings file, which has the address alone.

use super::*;
use crate::config::ident;
use serde_json::{json, Value};

/// Every address of this computer.
const ALL: &str = "0.0.0.0";

pub(super) const TITLE: &str = "Let other computers use it";

/// This computer's address in its network, as another there would call it. (A datagram socket that is connected sends nothing.)
fn address() -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("192.0.2.1:9").ok()?;
    let ip = s.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then(|| ip.to_string())
}

impl Server {
    /// Whether the background service is reached from other computers, and the words for it.
    pub(super) fn shared(&self) -> Option<Value> {
        let models = self.models();
        models.place.as_ref()?;
        let host = models.file.value_of("host", "", &ident);
        let on = host.as_deref().is_some_and(|h| !crate::server::is_loopback_addr(h));
        let text = match on {
            false => {
                "Glyd answers this computer alone. Turned on, the computers of your network can use its models too, with a key that you give them.".to_string()
            }
            true => format!("On: {}", self.reached(host.as_deref().unwrap_or(ALL))),
        };
        Some(json!({"title": TITLE, "text": text, "on": on, "label": if on { "Turn it off" } else { "Turn it on" }}))
    }

    /// Who can reach the background service that listens on `host`, and where.
    fn reached(&self, host: &str) -> String {
        let models = self.models();
        let port = models.file.value_of("port", "", &ident).unwrap_or_else(|| DEFAULT_PORT.to_string());
        let scheme = if models.file.value_of("tls-cert", "", &ident).is_some() { "https" } else { "http" };
        let at = if host == ALL { address().unwrap_or_else(|| "this computer's address".into()) } else { host.to_string() };
        let open = models.file.value_of("insecure-no-auth", "", &ident).is_some_and(|v| v != "false") || {
            models.file.global.iter().any(|(k, v)| *k == "insecure-no-auth" && v.is_none())
        };
        let who = if open { "with no key" } else { "with the key" };
        format!("every computer that can reach this one may use its models at {scheme}://{at}:{port}, {who}, while Glyd's background service runs (glyd service start). Glyd Code's own window stays on this computer.")
    }

    /// `v`: `"on": true` makes a key and opens the address; `false` closes it and takes the key away. Without either, it says what that would do.
    pub(super) fn share(&self, v: &Value, keys: &Path) -> Result<Value, settings::No> {
        let _one = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        let models = self.models();
        let place = models.place.clone().ok_or_else(|| "Glyd was started without a settings file (--config none)".to_string())?;
        let Some(on) = v["on"].as_bool() else {
            let words = format!("Glyd makes a key and shows it once. From then on {}\n\nGive the key only to people you trust: whoever has it can ask your models, and your computer does the work.", self.reached(ALL));
            return Ok(json!({"object": "glyd.settings.share", "words": words, "label": "Make a key and turn it on"}));
        };
        let old = match std::fs::read_to_string(&place) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            r => r.map_err(|e| format!("{}: {e}", crate::os::tilde(&place)))?,
        };
        let held = settings::known(v, &models, &old)?;
        // (one that was opened with no key gets one: this way has no other)
        let all: &[(&str, Option<&str>)] = &[("host", on.then_some(ALL)), ("insecure_no_auth", None)];
        let file = crate::config::changed_from(&place, old, None, all)?;
        let mut new = models.with_file(file.file.clone());
        if new.agent {
            new.for_an_agent();
        }
        new.check(&ident)?;
        let key = on.then(|| format!("glyd-{}", random_hex(24)));
        match &key {
            Some(k) => keep_key(keys, k).map_err(|e| format!("the key could not be kept in {}: {e}", crate::os::tilde(keys)))?,
            None => {
                let _ = std::fs::remove_file(keys);
            }
        }
        file.write(crate::config::By::Asked)?;
        *self.models.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(new);
        self.pool.events.emit("settings", "host", "", json!({}));
        let words = match on {
            true => format!("This is the key, shown this once: write it down or copy it now. The next one is made by turning this off and on again.\n\nNow {}", self.reached(ALL)),
            false => "Glyd answers this computer alone again, from the next start of its background service on (glyd service stop, then glyd service start). The key is gone.".into(),
        };
        Ok(json!({"object": "glyd.settings.saved", "file": held.then(|| file.texts().1), "again": false, "key": key, "words": words}))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{live_with, Fakes};
    use super::*;

    #[test]
    fn it_opens_with_a_key_that_is_shown_once_and_closes_again() {
        let dir = std::env::temp_dir().join(format!("glyd-share-{}-{}", std::process::id(), random_hex(6)));
        std::fs::create_dir_all(&dir).unwrap();
        let (place, keys) = (dir.join("config.toml"), dir.join("network.key"));
        std::fs::write(&place, "[global]\ninsecure_no_auth = true\n").unwrap();
        let file = crate::config::File::parse(&std::fs::read_to_string(&place).unwrap(), &place).unwrap();
        let (_, sv) = live_with(&Fakes::new(), None, None, true, Models { file, place: Some(place.clone()), usual_max: 2, ..Models::default() });
        assert_eq!(sv.shared().unwrap()["on"], false);
        let said = sv.share(&json!({}), &keys).unwrap();
        assert!(said["words"].as_str().unwrap().contains("shows it once") && !keys.exists());
        let on = sv.share(&json!({"on": true}), &keys).unwrap();
        let key = on["key"].as_str().unwrap().to_string();
        assert!(key.len() > 40 && on["words"].as_str().unwrap().contains("with the key"), "{on}");
        assert_eq!(key_kept(&keys).as_deref(), Some(key.as_str()));
        // (the settings file has the address, and neither the key nor the word that no key is needed)
        let text = std::fs::read_to_string(&place).unwrap();
        assert!(text.contains("host = \"0.0.0.0\"") && !text.contains(&key) && !text.contains("insecure"), "{text}");
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&keys).unwrap().permissions()) & 0o077, 0);
        assert!(!sv.shared().unwrap().to_string().contains(&key) && sv.shared().unwrap()["on"] == true);
        // another key each time, and none once it is off
        assert_ne!(sv.share(&json!({"on": true}), &keys).unwrap()["key"], key.as_str());
        assert_eq!(sv.share(&json!({"on": false}), &keys).unwrap()["key"], Value::Null);
        assert!(!keys.exists() && !std::fs::read_to_string(&place).unwrap().contains("host"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
