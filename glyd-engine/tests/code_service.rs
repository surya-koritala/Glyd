//! `glyd code` beside a background service, with real processes: the service, its model's server and `glyd code` are this build's own, the model is a small random one on the CPU, and a stand-in
//! for the agent (this very program) asks what it is told to ask. The model is shared and held, the service outlives the window; and where it is killed, in the middle of an answer too, the window
//! goes on with a service of its own behind the same address. A service that the person turns on from the window takes the window's model over, in the middle of an answer too, and there is never
//! a second copy.
#![cfg(all(target_os = "linux", feature = "dev"))]

mod ends;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A home with one model downloaded and an agent in it, and the model's name: each home has one of its own, for the tests run side by side and count the servers of theirs. Every program
/// at home there ends with it, the background service too.
struct Home(PathBuf, String, #[allow(dead_code)] ends::Ends);

/// A process of the test's, killed with it.
struct Runs(Child, PathBuf);

impl Drop for Runs {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Runs {
    /// It has ended by itself.
    fn ends(&mut self) {
        let end = Instant::now() + Duration::from_secs(60);
        while self.0.try_wait().unwrap().is_none() {
            assert!(Instant::now() < end, "it does not end: {}", self.said());
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn said(&self) -> String {
        std::fs::read_to_string(&self.1).unwrap_or_default()
    }
}

/// `look` until it finds something, for five minutes at most: a computer that builds beside it may be slow.
fn until<T>(what: &str, said: &dyn Fn() -> String, mut look: impl FnMut() -> Option<T>) -> T {
    let end = Instant::now() + Duration::from_secs(300);
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(Instant::now() < end, "{what}: {}", said());
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// What the file `at` says, once it is there whole.
fn whole(at: &Path) -> Option<String> {
    std::fs::read_to_string(at).ok().filter(|s| s.ends_with('\n')).map(|s| s.trim_end().to_string())
}

impl Home {
    fn new(name: &str) -> Home {
        let dir = std::env::temp_dir().join(format!("glyd-code-service-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ends = ends::Ends::with(&dir);
        let home = Home(dir, format!("org/{name}"), ends);
        let model = home.0.join(format!("hub/models--org--{name}"));
        let revision = "c".repeat(40);
        let snapshot = model.join("snapshots").join(&revision);
        for d in [snapshot.parent().unwrap(), &model.join("refs"), &home.0.join("bin"), &home.0.join("project")] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(model.join("refs/main"), revision).unwrap();
        let made = home.glyd(&["logitsmodel", "qwen35", snapshot.to_str().unwrap(), "--servable"]).stdin(Stdio::null()).output().unwrap();
        assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
        let agent = home.0.join("bin/agent");
        let script = "#!/bin/sh\ncase \"$1\" in --version) echo 'Glyd Code 9.9.9'; exit;; models) echo glyd/model; exit;; session) echo '[]'; exit;; esac\n\
                      AS_AGENT='HOME' 'ITSELF' as_the_agent --exact --nocapture\nexit 0\n";
        let itself = std::env::current_exe().unwrap();
        std::fs::write(&agent, script.replace("HOME", home.0.to_str().unwrap()).replace("ITSELF", itself.to_str().unwrap())).unwrap();
        std::fs::set_permissions(&agent, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        home
    }

    fn glyd(&self, words: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_glyd-engine"));
        c.args(words).current_dir(&self.0).env("HOME", &self.0).env("XDG_STATE_HOME", self.0.join("state")).env("XDG_CONFIG_HOME", self.0.join("config"));
        c.env("HF_HUB_CACHE", self.0.join("hub")).env("HF_HUB_OFFLINE", "1").env("GLYD_CACHE", self.0.join("cache")).env("GLYD_NO_UPDATE_CHECK", "1");
        c.env("GLYD_CODE_PROGRAM", self.0.join("bin/agent")).env("GLYD_HOST_MARGIN", "0");
        // (on the CPU, whatever card this computer has: a service has no word for the device, and what it starts is to see none)
        c.env("CUDA_VISIBLE_DEVICES", "").env("HIP_VISIBLE_DEVICES", "");
        for k in ["GLYD_API_KEY", "VLLM_API_KEY", "GLYD_CONFIG", "GLYD_SERVICE", "GLYD_SERVICE_PORT", "GLYD_DEGRADE", "GLYD_CONTEXT", "OPENCODE_CONFIG_CONTENT"]
        {
            c.env_remove(k);
        }
        c
    }

    fn starts(&self, mut c: Command, log: &str) -> Runs {
        let at = self.0.join(log);
        let out = std::fs::File::create(&at).unwrap();
        c.stdin(Stdio::null()).stdout(out.try_clone().unwrap()).stderr(out);
        Runs(c.spawn().unwrap(), at)
    }

    /// The background service on `port` (0: one that the system gives), and its port.
    fn service(&self, port: u16, log: &str) -> (Runs, u16) {
        let s = self.starts(self.glyd(&["service", "--port", &port.to_string(), "--keep-alive", "2s"]), log);
        let line = "listening on http://127.0.0.1:";
        let port = until("the service listens", &|| s.said(), || {
            let said = s.said();
            let rest = said.split_once(line)?.1;
            rest.split_once(' ').and_then(|(p, _)| p.parse().ok())
        });
        (s, port)
    }

    /// `glyd code` with the background service on `port`.
    fn code(&self, port: u16) -> Runs {
        let mut c = self.glyd(&["code", &self.1, "--", "run", "x"]);
        c.current_dir(self.0.join("project")).env("GLYD_SERVICE_PORT", port.to_string());
        self.starts(c, "code.log")
    }

    /// `glyd code` at a terminal of its own, where the person has a screen, with no background service there yet: the system's service manager is a stand-in that starts one on `port` as
    /// the unit would, with `set` in its environment.
    fn screen(&self, port: u16, set: &str) -> (Runs, std::fs::File) {
        use std::os::fd::FromRawFd;
        let at = self.0.join("bin/systemctl");
        let starts =
            format!("env {set} '{}' service --port {port} --keep-alive 2s > '{}' 2>&1", env!("CARGO_BIN_EXE_glyd-engine"), self.0.join("unit.log").display());
        std::fs::write(&at, format!("#!/bin/sh\ncase \"$2\" in restart|start) setsid sh -c \"exec {starts}\" < /dev/null & ;; esac\nexit 0\n")).unwrap();
        std::fs::set_permissions(&at, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let (mut keys, mut screen) = (-1, -1);
        let none = std::ptr::null_mut;
        // SAFETY: the two numbers are written, the rest is not asked for; both are then files that nothing else has.
        assert_eq!(unsafe { libc::openpty(&mut keys, &mut screen, none(), std::ptr::null(), std::ptr::null()) }, 0, "a terminal");
        let (keys, screen) = unsafe { (std::fs::File::from_raw_fd(keys), std::fs::File::from_raw_fd(screen)) };
        let mut c = self.glyd(&["code", &self.1]);
        c.current_dir(self.0.join("project")).env("GLYD_SERVICE_PORT", port.to_string()).env("PATH", format!("{}:/usr/bin:/bin", self.0.join("bin").display()));
        c.stdin(screen.try_clone().unwrap()).stdout(screen.try_clone().unwrap()).stderr(screen);
        let runs = Runs(c.spawn().unwrap(), self.0.join("code.log"));
        drop(c);
        // (what it says is read, or it would wait for a reader, and kept)
        let (mut from, mut to) = (keys.try_clone().unwrap(), std::fs::File::create(self.0.join("code.log")).unwrap());
        std::thread::spawn(move || std::io::copy(&mut from, &mut to));
        (runs, keys)
    }

    /// The agent is told to ask `n`: a chat with `most` tokens at most.
    fn tell(&self, n: usize, most: usize) {
        self.say(n, &most.to_string());
    }

    fn say(&self, n: usize, what: &str) {
        std::fs::write(self.0.join(format!("part{n}")), format!("{what}\n")).unwrap();
        std::fs::rename(self.0.join(format!("part{n}")), self.0.join(format!("ask{n}"))).unwrap();
    }

    /// What came of it: `ok` or how it ended, and the address it was asked at.
    fn answer(&self, n: usize, code: &Runs) -> String {
        until(&format!("answer {n}"), &|| code.said(), || whole(&self.0.join(format!("said{n}"))))
    }

    /// The model as the service on `port` has it: whether it is unloaded for being idle, and in how many seconds. None: it is not loaded.
    fn model(&self, port: u16) -> Option<serde_json::Value> {
        let out = self.glyd(&["ps", "--port", &port.to_string(), "--json"]).stdin(Stdio::null()).output().unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
        v.pointer("/service/models/0").or(v.pointer("/models/0")).cloned()
    }
}

/// The processes that serve the model of `home`. (Glyd starts them by the path the system has for it, which is another than the build's where target/ is a link to a folder elsewhere.)
fn servers(home: &Home) -> usize {
    let said = Command::new("/bin/ps").args(["-axww", "-o", "state=,args="]).stdin(Stdio::null()).output().unwrap();
    assert!(said.status.success(), "{}", String::from_utf8_lossy(&said.stderr));
    let built = Path::new(env!("CARGO_BIN_EXE_glyd-engine"));
    let serves = [built, &built.canonicalize().unwrap()].map(|p| format!("{} serve {} ", p.display(), home.1));
    String::from_utf8_lossy(&said.stdout).lines().filter(|l| !l.starts_with('Z') && serves.iter().any(|s| l.contains(s))).count()
}

/// The agent's stand-in, started by the script of `Home`: it asks the address it was given what the files `askN` say, one after another, and writes down how each ended.
#[test]
fn as_the_agent() {
    let Some(home) = std::env::var_os("AS_AGENT").map(PathBuf::from) else { return };
    let settings: serde_json::Value = serde_json::from_str(&std::env::var("OPENCODE_CONFIG_CONTENT").unwrap()).unwrap();
    let glyd = &settings["providers"]["glyd"];
    let address = glyd["settings"]["baseURL"].as_str().unwrap().strip_prefix("http://").unwrap().strip_suffix("/v1").unwrap().to_string();
    let name = glyd["models"].as_object().unwrap().keys().next().unwrap().clone();
    let key = std::env::var(glyd["settings"]["apiKey"].as_str().unwrap().strip_prefix("{env:").unwrap().strip_suffix('}').unwrap()).unwrap();
    // (the key of the screen is given to the first that asks for it, where there is a screen)
    let post = |url: &str, screen: &str, body: &str| -> String {
        let (at, path) = url.strip_prefix("http://").unwrap().split_once('/').unwrap();
        let mut s = TcpStream::connect(at).unwrap();
        let head =
            format!("POST /{path} HTTP/1.1\r\nHost: {at}\r\nAuthorization: Bearer {key}\r\nX-Glyd-Screen: {screen}\r\nContent-Type: application/json\r\n");
        s.write_all(format!("{head}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut said = String::new();
        s.read_to_string(&mut said).unwrap();
        said.split_once("\r\n\r\n").map_or(said.clone(), |(_, b)| b.trim().to_string())
    };
    let screen = std::env::var("GLYD_CODE_SCREEN").ok().map(|url| {
        let v: serde_json::Value = serde_json::from_str(&post(&url, "", "{}")).unwrap();
        v["key"].as_str().unwrap().to_string()
    });
    let ask = |n: usize, most: &str| -> std::io::Result<String> {
        if most.starts_with('{') {
            return Ok(post(&format!("http://{address}/v1/glyd/settings"), screen.as_deref().unwrap(), most));
        }
        let words = format!(r#"{{"model":"{name}","messages":[{{"role":"user","content":"hi"}}],"stream":true,"ignore_eos":true,"max_tokens":{most}}}"#);
        let mut s = TcpStream::connect(&address)?;
        s.set_read_timeout(Some(Duration::from_secs(280)))?;
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\n");
        s.write_all(format!("{head}Content-Length: {}\r\nConnection: close\r\n\r\n{words}", words.len()).as_bytes())?;
        let (mut said, mut buf) = (String::new(), [0u8; 4096]);
        while let Ok(k @ 1..) = s.read(&mut buf) {
            said.push_str(&String::from_utf8_lossy(&buf[..k]));
            if said.contains("data: ") {
                std::fs::write(home.join(format!("begun{n}")), "yes\n")?;
            }
        }
        Ok(match (said.starts_with("HTTP/1.1 200 "), said.contains("data: [DONE]")) {
            (true, true) => "ok".into(),
            (true, false) => "cut".into(),
            _ => said.replace("\r\n", " | "),
        })
    };
    // (each on a thread of its own: an agent asks for a title while it writes)
    std::thread::scope(|all| {
        for n in 1.. {
            let end = Instant::now() + Duration::from_secs(600);
            let most = loop {
                if let Some(most) = whole(&home.join(format!("ask{n}"))) {
                    break most;
                }
                if home.join("end").exists() || Instant::now() > end {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            let (ask, home, address) = (&ask, &home, &address);
            all.spawn(move || {
                let said = ask(n, &most).unwrap_or_else(|e| e.to_string());
                let said = if most.starts_with('{') { said } else { format!("{said} at {address}") };
                std::fs::write(home.join(format!("p{n}")), format!("{said}\n")).unwrap();
                std::fs::rename(home.join(format!("p{n}")), home.join(format!("said{n}"))).unwrap();
            });
        }
    });
}

/// One copy of the model, which stays while the window is open although its idle time is two seconds; when the window closes the service is still there, and the model goes at its own time.
#[test]
fn a_window_shares_the_background_services_model_and_leaves_it_running() {
    let home = Home::new("shares");
    let (service, port) = home.service(0, "service.log");
    let mut code = home.code(port);
    home.tell(1, 3);
    assert!(home.answer(1, &code).starts_with("ok at "), "{}", code.said());
    assert_eq!(servers(&home), 1, "{}\n{}", code.said(), service.said());
    std::thread::sleep(Duration::from_secs(5));
    let m = home.model(port).unwrap_or_else(|| panic!("it was unloaded under the window: {}", service.said()));
    assert!(m["unload_in_secs"].is_null() && m["pinned"] == false, "{m}");
    std::fs::write(home.0.join("end"), "\n").unwrap();
    code.ends();
    // (at its own time, and not with the window)
    assert!(home.model(port).is_some(), "{}", service.said());
    until("the idle model goes", &|| service.said(), || home.model(port).is_none().then_some(()));
    until("its server ends", &|| service.said(), || (servers(&home) == 0).then_some(()));
}

/// The service is killed in the middle of an answer: that answer is cut, its model's server does not stay behind, and the next message goes on at the same address with a service that the window
/// starts. That one ends with the window.
#[test]
fn a_window_goes_on_where_the_background_service_was_killed() {
    let home = Home::new("killed");
    let (mut service, port) = home.service(0, "service.log");
    let mut code = home.code(port);
    home.tell(1, 20_000);
    until("the answer begins", &|| code.said(), || whole(&home.0.join("begun1")));
    service.0.kill().unwrap();
    service.0.wait().unwrap();
    let one = home.answer(1, &code);
    let address = one.strip_prefix("cut at ").unwrap_or_else(|| panic!("{one}: {}", code.said())).to_string();
    until("the killed service's model goes with it", &String::new, || (servers(&home) == 0).then_some(()));
    home.tell(2, 3);
    assert_eq!(home.answer(2, &code), format!("ok at {address}"), "{}", code.said());
    assert_eq!(servers(&home), 1);
    home.tell(3, 3);
    assert_eq!(home.answer(3, &code), format!("ok at {address}"));
    std::fs::write(home.0.join("end"), "\n").unwrap();
    code.ends();
    assert!(code.said().contains("went on with one of its own"), "{}", code.said());
    until("its own service ends with it", &String::new, || (servers(&home) == 0).then_some(()));
}

/// The service is started again, as an update does it: the window goes on with it, and it holds the model for the window as before.
#[test]
fn a_window_goes_on_with_a_background_service_that_was_started_again() {
    let home = Home::new("again");
    let (mut service, port) = home.service(0, "service.log");
    let mut code = home.code(port);
    home.tell(1, 3);
    assert!(home.answer(1, &code).starts_with("ok at "));
    service.0.kill().unwrap();
    service.0.wait().unwrap();
    home.tell(2, 3);
    std::thread::sleep(Duration::from_secs(1));
    let (service, _) = home.service(port, "service2.log");
    assert!(home.answer(2, &code).starts_with("ok at "), "{}\n{}", code.said(), service.said());
    std::thread::sleep(Duration::from_secs(4));
    let m = home.model(port).unwrap_or_else(|| panic!("the window has no model there: {}", service.said()));
    assert!(m["unload_in_secs"].is_null() && servers(&home) == 1, "{m}");
    std::fs::write(home.0.join("end"), "\n").unwrap();
    code.ends();
    assert!(!code.said().contains("one of its own"), "{}", code.said());
}

/// Without a background service everything is as it was: the window has a service of its own, which ends with it.
#[test]
fn a_window_without_a_background_service_has_its_own() {
    let home = Home::new("own");
    let mut code = home.code(1);
    home.tell(1, 3);
    assert!(home.answer(1, &code).starts_with("ok at "), "{}", code.said());
    assert_eq!(servers(&home), 1);
    std::fs::write(home.0.join("end"), "\n").unwrap();
    code.ends();
    until("its service ends with it", &String::new, || (servers(&home) == 0).then_some(()));
}

/// The person turns the background service on from the window, as `n` and the asks after it: what they are asked, and what they read at the end. The numbers that were used are after `n`.
fn turned_on(home: &Home, code: &Runs, mut n: usize) -> (String, String, usize) {
    let mut say = |body: &str| {
        home.say(n, body);
        n += 1;
        let said = home.answer(n - 1, code);
        serde_json::from_str::<serde_json::Value>(&said).unwrap_or_else(|_| panic!("{said}"))
    };
    let asked = say(r#"{"do":"mend","mend":"login","on":true}"#);
    assert_eq!(asked["ask"], true, "{asked}");
    let mut v = say(&serde_json::json!({"do": "mend", "mend": "login", "on": true, "yes": asked["shown"]}).to_string());
    let end = Instant::now() + Duration::from_secs(300);
    while v["running"] == true {
        assert!(Instant::now() < end, "{v}: {}", code.said());
        std::thread::sleep(Duration::from_millis(100));
        v = say(r#"{"do":"mend"}"#);
    }
    assert_eq!(v["done"], true, "{v}");
    (asked["words"].to_string(), v["words"].to_string(), n)
}

/// The most servers of the model that there were at once, looked at again and again until `over`.
fn most_servers(home: &Home, over: &std::sync::atomic::AtomicBool) -> usize {
    let mut most = 0;
    while !over.load(std::sync::atomic::Ordering::SeqCst) {
        most = most.max(servers(home));
        std::thread::sleep(Duration::from_millis(30));
    }
    most
}

/// A free port: one that the system gave and got back. (The test's service takes it a moment later; nothing else here is given ports of that kind meanwhile but by the same draw.)
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// The background service is turned on in the middle of an answer. That answer ends whole, the next one waits and comes from the background service at the same address, another app that asks
/// there meanwhile is answered too, and at no moment are there two copies of the model. The window's own service is gone, and the background one stays when the window closes.
#[test]
fn the_model_moves_to_the_service_that_the_person_turns_on() {
    let (home, port) = (Home::new("moves"), free_port());
    let (mut code, _keys) = home.screen(port, "A=b");
    home.tell(1, 3);
    let first = home.answer(1, &code);
    let address = first.strip_prefix("ok at ").unwrap_or_else(|| panic!("{first}: {}", code.said())).to_string();
    let over = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        let most = s.spawn(|| most_servers(&home, &over));
        home.tell(2, 400);
        until("the answer begins", &|| code.said(), || whole(&home.0.join("begun2")));
        // (an app of the person's that asks the background service as soon as it is there)
        let app = s.spawn(|| {
            let body = format!(r#"{{"model":"{}","messages":[{{"role":"user","content":"hi"}}],"max_tokens":3}}"#, home.1);
            until("the app is answered", &|| code.said(), || {
                let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
                s.set_read_timeout(Some(Duration::from_secs(280))).unwrap();
                let head = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n");
                s.write_all(format!("{head}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).ok()?;
                let mut said = String::new();
                s.read_to_string(&mut said).ok()?;
                Some(said)
            })
        });
        let (asked, words, n) = turned_on(&home, &code, 3);
        assert!(asked.contains("only one copy of the model") && asked.contains("loads once more"), "{asked}");
        assert!(words.contains("Glyd Code uses it too now"), "{words}: {}", code.said());
        assert_eq!(home.answer(2, &code), format!("ok at {address}"), "the answer that was being written is whole");
        home.tell(n, 3);
        assert_eq!(home.answer(n, &code), format!("ok at {address}"));
        assert!(app.join().unwrap().starts_with("HTTP/1.1 200 "));
        over.store(true, std::sync::atomic::Ordering::SeqCst);
        // (the app may have had the background service load its own copy before the window's had ended: that is the app's asking, and not the move's)
        assert!(most.join().unwrap() <= 2);
    });
    until("one copy is left", &|| code.said(), || (servers(&home) == 1).then_some(()));
    let m = home.model(port).unwrap_or_else(|| panic!("the background service has no model"));
    assert!(m["unload_in_secs"].is_null(), "the window holds it there: {m}");
    std::fs::write(home.0.join("end"), "\n").unwrap();
    code.ends();
    assert!(home.model(port).is_some(), "the service and the model are there after the window");
    let _ = home.glyd(&["service", "stop", "--port", &port.to_string()]).stdin(Stdio::null()).output();
    until("the service ends", &String::new, || (servers(&home) == 0).then_some(()));
}

/// Where the background service cannot load the model, the window keeps its own, the person reads why, and the next answer comes as before. And without another app there is never a second copy.
#[test]
fn a_model_that_does_not_load_there_stays_with_the_window() {
    let (home, port) = (Home::new("stays"), free_port());
    let (mut code, _keys) = home.screen(port, "GLYD_SERVED_MODEL_NAME=");
    home.tell(1, 3);
    let first = home.answer(1, &code);
    let address = first.strip_prefix("ok at ").unwrap_or_else(|| panic!("{first}: {}", code.said())).to_string();
    // (its files are gone by the time that the other loads it; the window's own has them open)
    let snapshot = home.0.join("hub/models--org--stays/snapshots").join("c".repeat(40));
    let over = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        let most = s.spawn(|| most_servers(&home, &over));
        let weights = std::fs::read_dir(&snapshot).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|e| e == "safetensors")).unwrap();
        let away = weights.with_extension("away");
        std::fs::rename(&weights, &away).unwrap();
        let back = s.spawn({
            let (weights, away, log) = (weights.clone(), away.clone(), home.0.join("unit.log"));
            move || {
                // (they are back once the background service has tried)
                until("it is tried there", &String::new, || std::fs::read_to_string(&log).ok().filter(|t| t.contains("listening on")));
                std::thread::sleep(Duration::from_secs(4));
                std::fs::rename(&away, &weights).unwrap();
            }
        });
        let (_, words, n) = turned_on(&home, &code, 2);
        assert!(words.contains("keeps its own copy of the model for now"), "{words}");
        back.join().unwrap();
        home.tell(n, 3);
        assert_eq!(home.answer(n, &code), format!("ok at {address}"), "{}", code.said());
        over.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(most.join().unwrap() <= 1);
    });
    std::fs::write(home.0.join("end"), "\n").unwrap();
    code.ends();
    let _ = home.glyd(&["service", "stop", "--port", &port.to_string()]).stdin(Stdio::null()).output();
    until("its own service ends with it", &String::new, || (servers(&home) == 0).then_some(()));
}
