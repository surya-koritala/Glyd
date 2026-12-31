//! "Let other computers use it", for Glyd Code's settings: the one way there that opens Glyd to the network. It makes a key, shows it once, and says who can reach what.
//!
//! The background service then listens at this computer's address in its network too, by a door of its own (`Door`), and whoever comes in there needs the key; its address for this
//! computer's own programs stays as it is. The door opens and closes while the service runs: closed, its address is gone, the connections that came in by it are ended, and so is the
//! key; another key ends the one before it in the same way. Whether it is open is said by one file of this account's beside its secret, which has the key (`shared_key_path`): it is
//! in no settings file. Another service of the account (Glyd Code's own, which never has a door) has the background one look at that file (`DOOR`), and waits for what came of it.

use super::*;
use serde_json::{json, Value};
use std::cell::Cell;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, Ordering};

/// Where a service of this account asks the background one about its door (`{"do": "look"}`: it goes by the file as it is now) and gets what stands open.
pub(super) const DOOR: &str = "/v1/glyd/door";

pub(super) const TITLE: &str = "Let other computers use it";

/// How a connection came in by the door: by which opening of it (another key is another one), and its number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Way {
    opening: u64,
    n: u64,
}

/// Lets go of a connection's place among the open ones as it ends: with a copy of its socket kept there, the caller would not see the end.
pub(super) struct Leaves(Arc<Server>, Way);

impl Drop for Leaves {
    fn drop(&mut self) {
        of(&self.0.door.st).open.remove(&self.1.n);
    }
}

pub(super) fn leaves(sv: &Arc<Server>, way: Option<Way>) -> Option<Leaves> {
    way.map(|w| Leaves(sv.clone(), w))
}

thread_local! {
    /// The way of the connection that this thread answers. None: this computer's own address.
    pub(super) static THROUGH: Cell<Option<Way>> = const { Cell::new(None) };
}

/// This computer's address in its home or office network, as another there would call it. Err: it has none, or one that the whole internet reaches. (A datagram socket that is
/// connected sends nothing.)
fn address() -> Result<IpAddr, String> {
    let own = || {
        let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
        s.connect("192.0.2.1:9").ok()?;
        Some(s.local_addr().ok()?.ip())
    };
    match own() {
        Some(IpAddr::V4(ip)) if ip.is_private() || ip.is_link_local() => Ok(ip.into()),
        Some(ip) if !ip.is_loopback() && !ip.is_unspecified() => {
            Err(format!("this computer's address, {ip}, is not one of a home network, and Glyd is not opened to the internet here"))
        }
        _ => Err("this computer is in no network now".into()),
    }
}

/// What other computers may ask for by the door: the chat and what programs ask a model. Nothing of the settings, of the models that are here, of who else is let in, or of how the
/// service does.
pub(super) fn for_others(method: &str, path: &str) -> bool {
    const PAGES: [&str; 8] = ["/chat", "/health", "/ping", "/ready", "/version", "/v1/models", "/api/tags", "/api/version"];
    const ASKED: [&str; 15] = [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/score",
        "/v1/classify",
        "/v1/audio/transcriptions",
        "/v1/audio/translations",
        "/api/chat",
        "/api/generate",
        "/api/embed",
        "/api/embeddings",
    ];
    match method {
        "GET" => PAGES.contains(&path) || crate::server::font(path).is_some(),
        // (Ollama's programs ask first whether there is a server at all)
        "HEAD" => PAGES.contains(&path) || path == "/",
        "POST" => ASKED.contains(&path),
        // (a browser's question before one of these: its answer is a head alone)
        "OPTIONS" => true,
        _ => false,
    }
}

/// The listener of an open door: its address, what ends it, and its thread.
struct Listens {
    at: SocketAddr,
    end: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

#[derive(Default)]
struct State {
    opening: u64,
    key: Option<String>,
    listens: Option<Listens>,
    /// The connections that came in by it and are open.
    open: HashMap<u64, TcpStream>,
    next: u64,
}

pub(super) struct Door {
    st: Mutex<State>,
    /// Held while it is opened or closed.
    turning: Mutex<()>,
    /// The file that has the key, and the address it opens at (a test's own).
    file: Mutex<PathBuf>,
    address: Mutex<fn() -> Result<IpAddr, String>>,
    /// The service whose door it is.
    pub(super) of: std::sync::OnceLock<std::sync::Weak<Server>>,
}

impl Default for Door {
    fn default() -> Door {
        Door {
            st: Mutex::default(),
            turning: Mutex::default(),
            file: Mutex::new(shared_key_path()),
            address: Mutex::new(address),
            of: std::sync::OnceLock::new(),
        }
    }
}

fn of<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Door {
    fn file(&self) -> PathBuf {
        of(&self.file).clone()
    }

    /// The key that a connection which came in by `way` needs now. None: that way is closed.
    pub(super) fn key(&self, way: Way) -> Option<String> {
        let st = of(&self.st);
        st.key.clone().filter(|_| st.opening == way.opening)
    }

    /// Where it stands open.
    fn at(&self) -> Option<SocketAddr> {
        of(&self.st).listens.as_ref().map(|l| l.at)
    }

    /// `s` counted among the connections of the `opening`. None: that one was closed meanwhile.
    fn came_in(&self, opening: u64, s: &TcpStream) -> Option<Way> {
        let s = s.try_clone().ok()?;
        let mut st = of(&self.st);
        if st.opening != opening || st.key.is_none() {
            return None;
        }
        st.next += 1;
        let n = st.next;
        st.open.insert(n, s);
        Some(Way { opening, n })
    }

    /// Closes it: when this returns, its address is gone, its key is none and what came in by it is ended.
    fn close(&self) {
        let (listens, open) = {
            let mut st = of(&self.st);
            st.opening += 1;
            st.key = None;
            (st.listens.take(), std::mem::take(&mut st.open))
        };
        for s in open.into_values() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
        if let Some(l) = listens {
            l.end.store(true, Ordering::SeqCst);
            // (its thread has the listener, and lets go of it as it ends)
            let _ = l.thread.join();
        }
    }
}

impl Server {
    /// The address that the person's own file has Glyd listen on, where that is one of the network: it was not opened here, and is not closed here.
    pub(super) fn by_hand(&self) -> Option<String> {
        self.models().file.value_of("host", "", &crate::config::ident).filter(|h| !crate::server::is_loopback_addr(h))
    }

    /// The door as the file with the key has it now: opened, closed, or opened anew with another key or at another address. Where it stands open. Err: why it does not, though it should.
    fn look_at_the_door(&self) -> Result<Option<SocketAddr>, String> {
        let door = &self.door;
        let _one = of(&door.turning);
        let key = match key_kept(&door.file()) {
            Ok(Some(k)) => k,
            // (a key that cannot be read lets nobody in)
            other => {
                door.close();
                return other.map(|_| None);
            }
        };
        let ip = (*of(&door.address))();
        {
            let st = of(&door.st);
            let there = st.listens.as_ref().filter(|l| Ok(l.at.ip()) == ip && !l.thread.is_finished()).map(|l| l.at);
            if there.is_some() && st.key.as_deref() == Some(key.as_str()) {
                return Ok(there);
            }
        }
        door.close();
        let sv = door.of.get().and_then(std::sync::Weak::upgrade).ok_or("the service ends")?;
        let ip = ip?;
        // (what would stop a service at its start on such an address stops the door: it has a key, always)
        let host = ip.to_string();
        let tools = self.models().file.mcp.as_ref().and_then(|m| m.refusal(&host, true));
        if let Some(why) = crate::server::bind_refusal(&host, true, false).or(tools) {
            return Err(why);
        }
        let l = TcpListener::bind((ip, self.port)).map_err(|e| format!("{ip}:{}: {e}", self.port))?;
        l.set_nonblocking(true).map_err(|e| e.to_string())?;
        let at = l.local_addr().map_err(|e| e.to_string())?;
        let end = Arc::new(AtomicBool::new(false));
        let mut st = of(&door.st);
        st.opening += 1;
        st.key = Some(key);
        let (opening, ends) = (st.opening, end.clone());
        let thread = std::thread::Builder::new()
            .name("door".into())
            .spawn(move || {
                while !ends.load(Ordering::SeqCst) && !sv.stop.load(Ordering::SeqCst) {
                    match l.accept() {
                        Ok((s, _)) => {
                            if let Some(way) = s.set_nonblocking(false).ok().and_then(|()| sv.door.came_in(opening, &s)) {
                                sv.take(s, &crate::server::tls::current(), Some(way));
                            }
                        }
                        Err(_) => std::thread::sleep(Duration::from_millis(20)),
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        st.listens = Some(Listens { at, end, thread });
        Ok(Some(at))
    }

    /// The background service's: it looks at the door now and then, so that one which is to be open is open once there is a network, and at the address the computer has there now.
    pub(super) fn keep_the_door(self: &Arc<Server>) {
        let sv = self.clone();
        let keeps = std::thread::Builder::new().name("door-keeper".into()).spawn(move || {
            let mut said = None;
            while !sv.stop.load(Ordering::SeqCst) {
                let now = sv.look_at_the_door();
                if said.as_ref() != Some(&now) && !(said.is_none() && now == Ok(None)) {
                    match &now {
                        Ok(Some(at)) => eprintln!("glyd service: other computers may use the models at {at}, with the key that Glyd Code's settings showed (Let other computers use it)"),
                        Ok(None) => eprintln!("glyd service: other computers are let in no more"),
                        Err(why) => eprintln!("glyd service: other computers are to be let in, and are not: {why}"),
                    }
                }
                said = Some(now);
                for _ in 0..30 {
                    if sv.stop.load(Ordering::SeqCst) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            sv.door.close();
        });
        if let Err(e) = keeps {
            eprintln!("glyd service: other computers are not let in: {e}");
        }
    }

    /// `POST DOOR`.
    pub(super) fn asked_of_the_door(&self, s: &mut Stream, _body: &[u8]) {
        respond(s, 200, "application/json", &self.door_here().to_string())
    }

    fn door_here(&self) -> Value {
        let (at, why) = match self.look_at_the_door() {
            Ok(at) => (at, None),
            Err(why) => (None, Some(why)),
        };
        json!({"object": "glyd.door", "at": at.map(|a| a.to_string()), "why": why, "tls": crate::server::tls::current().is_some(),
            // (the address of its own, where that is one of the network by the person's file or flags, and whether a key is asked there)
            "by_hand": (!self.local_only).then(|| json!({"at": self.by_hand().unwrap_or_else(|| "an address of the network".into()), "key": self.key.is_some()}))})
    }

    /// The background service's door, looked at anew: this service's own where it is that one. None: no such service runs. Err: one runs and does not say.
    fn door_now(&self) -> Result<Option<Value>, String> {
        if !self.models().agent {
            return Ok(Some(self.door_here()));
        }
        let port = port_of(&Args::from(["service".to_string()]))?;
        let auth = control_auth(&self.secret, port, "POST", DOOR, "{}", now_secs());
        let to = ("127.0.0.1", port);
        match send_proved(to, &self.secret, Role::Service, "POST", DOOR, Some("{}"), api_key().as_deref(), Some(&auth), Duration::from_secs(10)) {
            Ok((200, text)) => serde_json::from_str(&text).map(Some).map_err(|e| e.to_string()),
            Ok((code, text)) => Err(format!("it answered {code}: {}", text.trim())),
            // (another account's program, or none: no service of this account is open. One that is there and says nothing may be)
            Err(NotSent::Unproved) => Ok(None),
            Err(NotSent::Silent(_)) if TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(500)).is_err() => Ok(None),
            Err(e) => Err(e.words("Glyd's background service", port)),
        }
    }

    /// The address of the network that Glyd is open at by the person's own file or flags and not by the door, in words. `now`: what the background service says (`door_now`). None: none.
    fn open_by_hand(&self, now: &Result<Option<Value>, String>) -> Option<String> {
        let live = now.as_ref().ok().and_then(|n| n.as_ref()).map(|n| &n["by_hand"]).filter(|h| !h.is_null());
        let file = self.by_hand();
        let port = self.models().file.value_of("port", "", &crate::config::ident).unwrap_or_else(|| DEFAULT_PORT.to_string());
        let at = live.and_then(|h| h["at"].as_str().map(str::to_string)).or_else(|| file.clone())?;
        let loose = self.models().file.global.iter().rev().find(|(k, _)| *k == "insecure-no-auth").is_some_and(|(_, v)| v.as_deref() != Some("false"));
        let key = match live {
            Some(h) if h["key"] == true => "with the key that it was started with (GLYD_API_KEY)",
            Some(_) => "with no key",
            None if loose => "with no key unless it is started with one",
            None => "with the key that it is started with (GLYD_API_KEY)",
        };
        let when = if live.is_some() { "is open" } else { "opens at its next start" };
        let how = if file.is_some() {
            "Take host out of your settings file (glyd config unset host), then glyd service stop and glyd service start"
        } else {
            "glyd service stop, and a start without --host,"
        };
        Some(format!("Glyd {when} to other computers at {at}, port {port}, by your own settings and not by this one, {key}. {how} closes it."))
    }

    /// What the screen says of it: whether it is on, and who can reach what. `label` is null where there is nothing here to turn off or on.
    pub(super) fn shared(&self) -> Value {
        let (kept, now) = (key_kept(&self.door.file()), self.door_now());
        let wanted = !matches!(kept, Ok(None));
        let at = now.as_ref().ok().and_then(|n| n.as_ref()?["at"].as_str().map(str::to_string));
        let hand = self.open_by_hand(&now);
        let text = match (&now, &at) {
            (Err(why), _) if wanted => format!("Still shared, as far as can be told: Glyd's background service does not say ({why})."),
            (_, Some(at)) => {
                let scheme = if matches!(&now, Ok(Some(n)) if n["tls"] == true) { "https" } else { "http" };
                let open = match scheme {
                    "http" => " What is asked and answered is not encrypted on the way: use it in a network that you trust, or set a certificate below.",
                    _ => "",
                };
                let on = if wanted { "On" } else { "Still shared" };
                format!("{on}: every computer that can reach this one may use its models at {scheme}://{at}, with the key.{open}")
            }
            (Ok(Some(n)), None) if wanted => format!("On, and nobody is let in yet: {}.", n["why"].as_str().unwrap_or("it is being opened")),
            _ if wanted => "On, and nobody is let in now: Glyd's background service does not run (glyd service start).".to_string(),
            _ if hand.is_some() => String::new(),
            _ => {
                "Glyd answers this computer alone. Turned on, the computers of your network can use its models too, with a key that you give them.".to_string()
            }
        };
        let door = wanted || at.is_some();
        let label = match (door, &hand) {
            (true, _) => Some("Turn it off"),
            (false, Some(_)) => None,
            (false, None) => Some("Turn it on"),
        };
        let text = [text, hand.clone().unwrap_or_default()].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
        json!({"title": TITLE, "text": text, "on": door || hand.is_some(), "door": door, "label": label})
    }

    /// Closes it: the key is gone from the disk, then the door. Err: what of it is still open, and why.
    pub(super) fn unshare(&self) -> Result<(), String> {
        let file = self.door.file();
        match std::fs::remove_file(&file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(format!("Still shared: the key could not be taken away, {}: {e}. Nothing was changed.", crate::os::tilde(&file)));
            }
            _ => {}
        }
        match self.door_now() {
            Ok(Some(n)) if n["at"].is_null() => Ok(()),
            Ok(None) => Ok(()),
            Ok(Some(n)) => Err(format!("Still shared: {} is open. glyd service stop closes it.", n["at"].as_str().unwrap_or("the address"))),
            Err(why) => Err(format!("Still shared, as far as can be told: {why}. glyd service stop closes it.")),
        }
    }

    /// `v`: `"on": true` makes a key and opens the door, or another key and opens it anew; `false` closes it. Without either, it says what that would do.
    pub(super) fn share(&self, v: &Value) -> Result<Value, settings::No> {
        let _one = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        let Some(on) = v["on"].as_bool() else {
            let words = "Glyd makes a key and shows it once. From then on every computer that can reach this one may use its models with that key, while Glyd's background service runs. \
                         Glyd Code's own window stays on this computer.\n\nGive the key only to people you trust: whoever has it can ask your models, and your computer does the work. \
                         They reach the chat and the models' answers alone: not your settings, not Glyd Code, and they load and remove nothing by hand. \
                         Without a certificate (below, for HTTPS) what is asked and answered is not encrypted on your network.";
            return Ok(json!({"object": "glyd.settings.share", "words": words, "label": "Make a key and turn it on"}));
        };
        if !on {
            self.unshare().map_err(|why| settings::No::new(500, &why))?;
            let gone = "The key is gone, and whoever was connected with it is not any more.";
            let words = match self.open_by_hand(&self.door_now()) {
                Some(hand) => format!("{gone} {hand}"),
                None => format!("Glyd answers this computer alone again. {gone}"),
            };
            return Ok(json!({"object": "glyd.settings.saved", "again": false, "key": null, "words": words}));
        }
        let key = format!("glyd-{}", random_hex(24));
        let file = self.door.file();
        keep_key(&file, &key).map_err(|e| format!("the key could not be kept in {}: {e}. Nothing was changed.", crate::os::tilde(&file)))?;
        let now = self.door_now();
        // (a door that still goes by the key before is not left so)
        if let Err(why) = &now {
            return Err(settings::No::new(
                500,
                &format!(
                    "The new key is kept, and Glyd's background service does not take it: {why}. Start it anew: glyd service stop, then glyd service start."
                ),
            ));
        }
        let words = format!(
            "This is the key, shown this once: write it down or copy it now. Another one is made by turning this off and on again.\n\n{}",
            self.shared()["text"].as_str().unwrap_or("")
        );
        Ok(json!({"object": "glyd.settings.saved", "again": false, "key": key, "words": words}))
    }

    /// The door's file and address of a test.
    #[cfg(test)]
    pub(super) fn door_for_a_test(&self, file: PathBuf, address: fn() -> Result<IpAddr, String>) {
        *of(&self.door.file) = file;
        *of(&self.door.address) = address;
    }
}

#[cfg(all(test, not(target_os = "macos")))]
mod tests {
    use super::super::tests::{live_with, Fakes};
    use super::*;

    /// (another address of this computer, which a door is opened at: the way in from outside, for a test)
    const OUTSIDE: [u8; 4] = [127, 0, 0, 2];

    fn outside() -> Result<IpAddr, String> {
        Ok(IpAddr::from(OUTSIDE))
    }

    struct Dir(PathBuf);

    impl Dir {
        fn new() -> Dir {
            let d = std::env::temp_dir().join(format!("glyd-share-{}-{}", std::process::id(), random_hex(6)));
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn live(dir: &Dir, file: &str) -> (SocketAddr, Arc<Server>) {
        let place = dir.0.join("config.toml");
        std::fs::write(&place, file).unwrap();
        let file = crate::config::File::parse(file, &place).unwrap();
        let (addr, sv) = live_with(&Fakes::new(), None, None, true, Models { file, place: Some(place), usual_max: 2, ..Models::default() });
        sv.door_for_a_test(dir.0.join("network.key"), outside);
        (addr, sv)
    }

    /// The status of a request for the list of models at the outside address, with `key`. Err: nobody listens there.
    fn from_outside(port: u16, key: Option<&str>) -> Result<u16, String> {
        let to = SocketAddr::from((OUTSIDE, port));
        let mut s = TcpStream::connect_timeout(&to, Duration::from_secs(2)).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let key = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
        s.write_all(format!("GET /v1/models HTTP/1.1\r\nHost: {to}\r\n{key}Connection: close\r\n\r\n").as_bytes()).map_err(|e| e.to_string())?;
        let mut said = String::new();
        s.read_to_string(&mut said).map_err(|e| e.to_string())?;
        said.split(' ').nth(1).and_then(|c| c.parse().ok()).ok_or(said)
    }

    /// Whether the connection `s`, which was left open, has been ended by the other side.
    fn ended(mut s: &TcpStream) -> bool {
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let end = s.read(&mut [0u8; 8]);
        matches!(end, Ok(0)) || end.is_err_and(|e| !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut))
    }

    #[test]
    fn other_computers_get_in_with_the_key_of_now_alone_and_not_at_all_once_it_is_off() {
        let dir = Dir::new();
        let (addr, sv) = live(&dir, "[global]\nmax_loaded = 3\n");
        let port = addr.port();
        assert!(from_outside(port, None).is_err() && sv.shared()["on"] == false);
        let asked = sv.share(&json!({})).unwrap();
        assert!(asked["words"].as_str().unwrap().contains("shows it once") && !dir.0.join("network.key").exists());
        let on = sv.share(&json!({"on": true})).unwrap();
        let first = on["key"].as_str().unwrap().to_string();
        assert!(on["words"].as_str().unwrap().contains(&format!("http://127.0.0.2:{port}, with the key. What is asked and answered is not encrypted")), "{on}");
        assert_eq!([from_outside(port, None), from_outside(port, Some("a guess")), from_outside(port, Some(&first))], [Ok(401), Ok(401), Ok(200)]);
        // (this computer's own programs need none, and the settings are changed from there alone)
        assert_eq!(get(addr, "/v1/models", None, Duration::from_secs(5)).unwrap().0, 200);
        let auth = control_auth(super::super::tests::SECRET, port, "POST", SETTINGS, "{}", now_secs());
        let to = SocketAddr::from((OUTSIDE, port));
        assert_eq!(send_as(to, "POST", SETTINGS, Some("{}"), Some(&first), Some(&auth), Duration::from_secs(5)).unwrap().0, 403);
        // another key: the one before it is worth nothing at once, and who came in with it is out
        let stays = TcpStream::connect(to).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let second = sv.share(&json!({"on": true})).unwrap()["key"].as_str().unwrap().to_string();
        assert_eq!([from_outside(port, Some(&first)), from_outside(port, Some(&second))], [Ok(401), Ok(200)]);
        assert!(ended(&stays));
        // off: the address is gone, and so is whoever is still there
        let stays = TcpStream::connect(to).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(sv.share(&json!({"on": false})).unwrap()["key"], Value::Null);
        assert!(from_outside(port, Some(&second)).is_err() && ended(&stays));
        assert!(sv.shared()["on"] == false && !dir.0.join("network.key").exists());
        assert_eq!(get(addr, "/v1/models", None, Duration::from_secs(5)).unwrap().0, 200);
        // (the key was in no settings file)
        assert_eq!(std::fs::read_to_string(dir.0.join("config.toml")).unwrap(), "[global]\nmax_loaded = 3\n");
    }

    /// Every path that the service's own source names, asked for from outside with the right key and by every method: the chat and what programs ask a model are answered, and
    /// nothing else is.
    #[test]
    fn from_outside_there_are_the_chat_and_the_models_answers_alone() {
        let source = [include_str!("../service.rs"), include_str!("../server.rs")].map(|t| t.split("\n#[cfg(test)]\nmod ").next().unwrap());
        let mut paths: Vec<String> = [SETTINGS, DOOR, WINDOW, MORE, SCREEN].map(String::from).to_vec();
        for line in source.iter().flat_map(|t| t.lines()).filter(|l| !l.trim_start().starts_with("//")) {
            let named = line.split('"').skip(1).step_by(2).filter(|p| p.starts_with('/') && p.len() > 1);
            paths.extend(named.filter(|p| p.bytes().all(|b| b.is_ascii_alphanumeric() || b"/_-.".contains(&b))).map(String::from));
        }
        let more = ["/", "/v1/models/a/x", "/v1/responses/resp_1", "/metrics", "/v1/glyd/anything", "//v1/glyd/settings", "/V1/GLYD/SETTINGS"];
        paths.extend(more.map(String::from));
        paths.sort();
        paths.dedup();
        let has = |p: &str| paths.iter().any(|x| x == p);
        assert!(paths.len() > 80 && has("/v1/glyd/pull") && has("/api/delete") && has("/v1/glyd/unload"), "{}", paths.len());
        let answered = |method: &str, path: &str| match method {
            "GET" => ["/chat", "/health", "/ping", "/ready", "/version", "/v1/models", "/api/tags", "/api/version"].contains(&path),
            "POST" => {
                let v1 = ["chat/completions", "completions", "responses", "messages", "messages/count_tokens", "embeddings", "rerank", "score", "classify"];
                path.strip_prefix("/v1/").is_some_and(|p| v1.contains(&p) || ["audio/transcriptions", "audio/translations"].contains(&p))
                    || ["/api/chat", "/api/generate", "/api/embed", "/api/embeddings"].contains(&path)
            }
            _ => false,
        };
        let dir = Dir::new();
        // (what an operator allows others in the file is for an address that they opened themselves)
        let (addr, sv) = live(&dir, "[global]\nallow_remote_manage = true\nallow_pull = true\nmetrics_no_auth = true\n");
        let key = sv.share(&json!({"on": true})).unwrap()["key"].as_str().unwrap().to_string();
        let to = SocketAddr::from((OUTSIDE, addr.port()));
        for path in &paths {
            for method in ["GET", "POST", "PUT", "PATCH", "DELETE"] {
                // (signed as this account's own, which another computer cannot: it changes nothing)
                let auth = control_auth(super::super::tests::SECRET, addr.port(), method, path, "{}", now_secs());
                let (code, text) = send_as(to, method, path, Some("{}"), Some(&key), Some(&auth), Duration::from_secs(10)).unwrap();
                let font = method == "GET" && crate::server::font(path).is_some();
                assert_eq!(code != 403, font || answered(method, path), "{method} {path}: {code} {text}");
            }
        }
        // (a request that only ends a model's stay is one that manages it, by whatever route)
        let end = Some(r#"{"model":"a/x","keep_alive":0}"#);
        assert_eq!(send_as(to, "POST", "/api/generate", end, Some(&key), None, Duration::from_secs(10)).unwrap().0, 403);
        assert_eq!(sv.shared()["on"], true);
    }

    /// Whatever in the file loosens the key elsewhere, the door asks for its own.
    #[test]
    fn the_door_asks_for_its_key_whatever_the_file_says() {
        let tools = "[mcp.servers.files]\ncommand = \"true\"\n";
        for file in [
            "[global]\ninsecure_no_auth = true\n",
            "[global]\nmetrics_no_auth = true\n",
            "[global]\nallow_unsigned_local = true\nallow_pull = true\n",
            "[global]\nallow_remote_manage = true\n",
            "[global]\nhost = \"0.0.0.0\"\ninsecure_no_auth = true\n",
            "[global]\nallowed_origins = \"*\"\nallowed_hosts = \"a.example\"\n",
            tools,
            &format!("[global]\ninsecure_no_auth = true\n{tools}"),
        ] {
            let dir = Dir::new();
            let (addr, sv) = live(&dir, file);
            let key = sv.share(&json!({"on": true})).unwrap()["key"].as_str().unwrap().to_string();
            assert_eq!((from_outside(addr.port(), None), from_outside(addr.port(), Some(&key))), (Ok(401), Ok(200)), "{file}");
            let to = SocketAddr::from((OUTSIDE, addr.port()));
            for (path, body) in [
                (
                    "/v1/chat/completions",
                    r#"{"model":"a/x","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"files.read"}}]}"#,
                ),
                ("/v1/responses", r#"{"model":"a/x","input":"hi","tools":[{"type":"mcp","server_label":"files"}]}"#),
                ("/v1/messages", r#"{"model":"a/x","max_tokens":1,"messages":[]}"#),
                ("/api/chat", r#"{"model":"a/x","messages":[]}"#),
            ] {
                assert_eq!(send_as(to, "POST", path, Some(body), None, None, Duration::from_secs(10)).unwrap().0, 401, "{file}{path}");
            }
            for path in ["/v1/mcp", "/mcp", "/v1/glyd/tools", "/v1/tools"] {
                let code = send_as(to, "POST", path, Some("{}"), None, None, Duration::from_secs(10)).unwrap().0;
                assert!(matches!(code, 401 | 403), "{file}{path}: {code}");
            }
        }
    }

    /// An address that the person opened in the file by hand counts as open, and is said, whatever is done with the door.
    #[test]
    fn an_address_that_the_file_opens_is_never_said_to_be_closed() {
        let dir = Dir::new();
        let (_, sv) = live(&dir, "[global]\nhost = \"0.0.0.0\"\n");
        let hand = |v: &Value| {
            v.as_str().unwrap().contains("to other computers at 0.0.0.0, port 11434, by your own settings")
                && !v.as_str().unwrap().contains("this computer alone")
        };
        let now = sv.shared();
        assert!(now["on"] == true && now["door"] == false && now["label"].is_null() && hand(&now["text"]), "{now}");
        assert!(now["text"].as_str().unwrap().contains("with the key that it is started with"), "{now}");
        sv.share(&json!({"on": true})).unwrap();
        let both = sv.shared();
        assert!(both["label"] == "Turn it off" && both["text"].as_str().unwrap().starts_with("On: ") && hand(&both["text"]), "{both}");
        let off = sv.share(&json!({"on": false})).unwrap();
        assert!(hand(&off["words"]) && off["words"].as_str().unwrap().contains("closes it"), "{off}");
        // (and one that runs at such an address by a flag, with no key)
        let file = crate::config::File::default();
        let place = Some(dir.0.join("config.toml"));
        let (_, sv) = live_with(&Fakes::new(), None, None, false, Models { file, place, usual_max: 2, ..Models::default() });
        sv.door_for_a_test(dir.0.join("network.key"), outside);
        let now = sv.shared();
        assert!(now["on"] == true && now["text"].as_str().unwrap().contains("Glyd is open to other computers at an address of the network"), "{now}");
        assert!(now["text"].as_str().unwrap().contains("with no key"), "{now}");
    }

    #[test]
    fn it_opens_at_an_address_of_a_home_network_alone() {
        if let Ok(ip) = address() {
            assert!(matches!(ip, IpAddr::V4(ip) if ip.is_private() || ip.is_link_local()), "{ip}");
        }
        let dir = Dir::new();
        let (_, sv) = live(&dir, "");
        sv.door_for_a_test(dir.0.join("network.key"), || Err("this computer's address is not one of a home network".into()));
        let on = sv.share(&json!({"on": true})).unwrap();
        assert!(on["words"].as_str().unwrap().contains("nobody is let in yet: this computer's address is not one of a home network"), "{on}");
    }

    #[test]
    fn what_cannot_be_closed_is_said_to_be_open() {
        let dir = Dir::new();
        let (addr, sv) = live(&dir, "");
        let key = sv.share(&json!({"on": true})).unwrap()["key"].as_str().unwrap().to_string();
        // (a folder in the file's place: it is no file that can be taken away)
        let file = dir.0.join("network.key");
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir_all(file.join("in the way")).unwrap();
        let why = format!("{:?}", sv.share(&json!({"on": false})).unwrap_err());
        assert!(why.contains("Still shared") && why.contains("Nothing was changed"), "{why}");
        assert_eq!(from_outside(addr.port(), Some(&key)), Ok(200));
        assert_eq!(sv.shared()["on"], true);
        // (and a key that cannot be read lets nobody in)
        assert!(from_outside(addr.port(), Some(&key)).is_err());
    }

    #[test]
    fn everything_back_to_its_default_closes_first_and_changes_nothing_where_that_fails() {
        let dir = Dir::new();
        let (addr, sv) = live(&dir, "[global]\nmax_loaded = 3\nmax_connections_per_address = 9\n");
        let key = sv.share(&json!({"on": true})).unwrap()["key"].as_str().unwrap().to_string();
        let asked = sv.all_back(&json!({"model": ""})).map(|v| v["words"].to_string()).unwrap();
        assert!(asked.contains("First Glyd is closed to other computers") && from_outside(addr.port(), Some(&key)) == Ok(200), "{asked}");
        let text = || std::fs::read_to_string(dir.0.join("config.toml")).unwrap();
        let (file, before) = (dir.0.join("network.key"), text());
        std::fs::rename(&file, dir.0.join("away")).unwrap();
        std::fs::create_dir_all(file.join("in the way")).unwrap();
        assert!(format!("{:?}", sv.all_back(&json!({"model": "", "yes": true})).unwrap_err()).contains("Still shared"));
        assert_eq!(text(), before);
        std::fs::remove_dir_all(&file).unwrap();
        std::fs::rename(dir.0.join("away"), &file).unwrap();
        assert_eq!(sv.look_at_the_door().unwrap().map(|a| a.port()), Some(addr.port()));
        sv.all_back(&json!({"model": "", "yes": true})).unwrap();
        assert!(from_outside(addr.port(), Some(&key)).is_err() && !file.exists() && !text().contains("max_loaded"), "{}", text());
    }
}
