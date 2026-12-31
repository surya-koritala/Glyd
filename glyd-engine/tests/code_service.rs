//! `glyd code` beside a background service, with real processes: the service, its model's server and `glyd code` are this build's own, the model is a small random one on the CPU, and a stand-in
//! for the agent (this very program) asks what it is told to ask. The model is shared and held, the service outlives the window; and where it is killed, in the middle of an answer too, the window
//! goes on with a service of its own behind the same address.
#![cfg(all(target_os = "linux", feature = "dev"))]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A home with one model downloaded and an agent in it, and the model's name: each home has one of its own, for the tests run side by side and count the servers of theirs.
struct Home(PathBuf, String);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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
        let home = Home(std::env::temp_dir().join(format!("glyd-code-service-{name}-{}", std::process::id())), format!("org/{name}"));
        let _ = std::fs::remove_dir_all(&home.0);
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

    /// The agent is told to ask `n`: with `most` tokens at most.
    fn tell(&self, n: usize, most: usize) {
        std::fs::write(self.0.join(format!("part{n}")), format!("{most}\n")).unwrap();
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

/// The processes that serve the model of `home`.
fn servers(home: &Home) -> usize {
    let said = Command::new("/bin/ps").args(["-axww", "-o", "state=,args="]).stdin(Stdio::null()).output().unwrap();
    let serves = format!("{} serve {} ", env!("CARGO_BIN_EXE_glyd-engine"), home.1);
    String::from_utf8_lossy(&said.stdout).lines().filter(|l| !l.starts_with('Z') && l.contains(&serves)).count()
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
    let ask = |n: usize, most: &str| -> std::io::Result<String> {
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
        let said = ask(n, &most).unwrap_or_else(|e| e.to_string());
        std::fs::write(home.join(format!("p{n}")), format!("{said} at {address}\n")).unwrap();
        std::fs::rename(home.join(format!("p{n}")), home.join(format!("said{n}"))).unwrap();
    }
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
