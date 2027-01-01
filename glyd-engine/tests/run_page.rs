//! `glyd run` at a terminal: a page in the browser and the API beside the chat, from the one model that is loaded, for this computer alone and as long as the chat is open.
//! A small random model on the CPU, which a development build's `logitsmodel` makes, and a terminal made for the test.
#![cfg(all(unix, feature = "dev"))]

mod ends;

use std::fs::File;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::fd::FromRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A home with one model downloaded, and the programs of its desktop.
struct Home(PathBuf, #[allow(dead_code)] ends::Ends);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Home {
    fn with_a_model(name: &str) -> Home {
        let dir = std::env::temp_dir().join(format!("glyd-run-page-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ends = ends::Ends::with(&dir);
        let home = Home(dir, ends);
        let model = home.0.join("hf/hub/models--org--small");
        let revision = "c".repeat(40);
        let snapshot = model.join("snapshots").join(&revision);
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::create_dir_all(model.join("refs")).unwrap();
        std::fs::write(model.join("refs/main"), revision).unwrap();
        let made = home.glyd(&["logitsmodel", "qwen35", snapshot.to_str().unwrap(), "--servable"]).stdin(Stdio::null()).output().unwrap();
        assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
        // (the desktop's way to open an address: it writes down what it was asked for)
        std::fs::create_dir_all(home.0.join("bin")).unwrap();
        let opener = home.0.join("bin/xdg-open");
        std::fs::write(&opener, format!("#!/bin/sh\necho \"$1\" >> '{}'\n", home.opened().display())).unwrap();
        std::fs::set_permissions(&opener, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        home
    }

    fn opened(&self) -> PathBuf {
        self.0.join("opened")
    }

    fn glyd(&self, words: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_glyd-engine"));
        c.args(words).current_dir(&self.0).env("HOME", &self.0).env("XDG_STATE_HOME", self.0.join("state")).env("XDG_CONFIG_HOME", self.0.join("config"));
        c.env("HF_HOME", self.0.join("hf")).env("HF_HUB_OFFLINE", "1").env("GLYD_CACHE", self.0.join("cache")).env("GLYD_NO_UPDATE_CHECK", "1");
        c.env("PATH", format!("{}:/usr/bin:/bin", self.0.join("bin").display())).env("GLYD_SERVICE", "0");
        for k in ["GLYD_API_KEY", "VLLM_API_KEY", "GLYD_CONFIG", "HF_HUB_CACHE", "SSH_CONNECTION", "DISPLAY", "WAYLAND_DISPLAY", "GLYD_DEGRADE"] {
            c.env_remove(k);
        }
        c
    }

    /// `glyd run` with `words` on the CPU, at a terminal of its own.
    fn run(&self, words: &[&str], set: &dyn Fn(&mut Command)) -> Chat {
        let (mut keys, mut screen) = (-1, -1);
        let (none, plain) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: the two numbers are written, the rest is not asked for; both are then files that nothing else has.
        let made = unsafe { libc::openpty(&mut keys, &mut screen, none, plain, std::ptr::null_mut()) };
        assert_eq!(made, 0, "a terminal");
        let (keys, screen) = unsafe { (File::from_raw_fd(keys), File::from_raw_fd(screen)) };
        let mut c = self.glyd(&["run"]);
        c.args(words).args(["--device", "cpu", "--context", "256", "--host-margin", "0"]);
        set(&mut c);
        let child = c.stdin(screen.try_clone().unwrap()).stdout(screen.try_clone().unwrap()).stderr(screen).spawn().unwrap();
        // (the command holds a copy of the terminal's other end each)
        drop(c);
        let said = Arc::new(Mutex::new(String::new()));
        let (mut from, to) = (keys.try_clone().unwrap(), said.clone());
        std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            while let Ok(n @ 1..) = from.read(&mut buf) {
                to.lock().unwrap().push_str(&String::from_utf8_lossy(&buf[..n]));
            }
        });
        Chat { child, keys, said }
    }
}

struct Chat {
    child: Child,
    keys: File,
    said: Arc<Mutex<String>>,
}

impl Drop for Chat {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Chat {
    fn said(&self) -> String {
        self.said.lock().unwrap().clone()
    }

    /// The text of the terminal after `mark`, once it is there.
    fn after(&mut self, mark: &str) -> String {
        let until = Instant::now() + Duration::from_secs(120);
        loop {
            let said = self.said();
            if let Some((_, rest)) = said.split_once(mark) {
                return rest.to_string();
            }
            let ended = self.child.try_wait().unwrap();
            assert!(ended.is_none() && Instant::now() < until, "\"{mark}\" is not said, {ended:?}: {said}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// The port of the page that the chat's first line names.
    fn page(&mut self) -> u16 {
        self.after("/bye leaves");
        let line = self.after("Chat here, or in your browser at http://127.0.0.1:");
        line.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
    }

    fn types(&mut self, line: &str) {
        self.keys.write_all(format!("{line}\n").as_bytes()).unwrap();
    }

    /// The chat is left, and the command has ended well.
    fn leaves(mut self) -> String {
        self.types("/bye");
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(s) = self.child.try_wait().unwrap() {
                assert!(s.success(), "{s}: {}", self.said());
                return self.said();
            }
            assert!(Instant::now() < until, "the chat does not end: {}", self.said());
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// The status and the body of a request to `port` of this computer.
fn ask(port: u16, method: &str, path: &str, host: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    // (a model on the processor of a computer that builds beside it takes its time)
    s.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
    let head =
        format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", body.len());
    s.write_all((head + body).as_bytes()).unwrap();
    let mut got = Vec::new();
    s.read_to_end(&mut got).unwrap();
    let got = String::from_utf8_lossy(&got).into_owned();
    let (head, body) = got.split_once("\r\n\r\n").unwrap();
    (head.split_whitespace().nth(1).unwrap().parse().unwrap(), body.to_string())
}

#[test]
fn a_chat_at_the_terminal_has_its_page_and_the_api_until_it_is_left() {
    let home = Home::with_a_model("named");
    let mut chat = home.run(&["org/small"], &|c| {
        c.env("DISPLAY", ":7");
    });
    let port = chat.page();
    let own = format!("127.0.0.1:{port}");
    let (status, page) = ask(port, "GET", "/", &own, "");
    assert!(status == 200 && page.contains("</html>") && page.contains("/v1/chat/completions"), "{status}: {page}");
    let (status, models) = ask(port, "GET", "/v1/models", &own, "");
    assert!(status == 200 && models.contains("org/small"), "{status}: {models}");
    let question = r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":4}"#;
    let (status, reply) = ask(port, "POST", "/v1/chat/completions", &own, question);
    assert!(status == 200 && reply.contains(r#""completion_tokens":4"#), "{status}: {reply}");
    // (this computer's alone: a page of the web that gives itself its name is refused)
    assert_eq!(ask(port, "GET", "/v1/models", "example.com", "").0, 421);
    // the terminal is answered by the same model, and the page after it
    chat.types("hello");
    // (no speed under the first answer: it is shown from where `/speed` asks for it)
    chat.types("/speed");
    chat.after("The speed under each answer: shown.");
    assert!(!chat.said().contains("tokens/s"), "{}", chat.said());
    chat.types("again");
    chat.after("tokens/s");
    assert_eq!(ask(port, "POST", "/v1/chat/completions", &own, question).0, 200);
    let said = chat.leaves();
    // (the first message was asked for right under the chat's line, and nothing came between while the page was used)
    assert!(said.contains("connections: up to") && said.contains("/? for more.\r\n> hello\r\n"), "{said}");
    assert!(TcpStream::connect(("127.0.0.1", port)).is_err(), "the page is still there: {said}");
    // (a model was named: nobody's browser is opened)
    assert!(!home.opened().exists() && !said.contains("is served at"), "{said}");
}

/// No model named: the one that is here, its page opened in the browser. The second time it is the one of the last time, and `--no-open` leaves the browser alone.
#[test]
fn a_run_that_names_no_model_opens_the_one_that_is_here_and_its_page() {
    let home = Home::with_a_model("unnamed");
    // (Linux: its desktop's own way to open an address is the test's; a Mac's is the system's, so nothing is opened there)
    let desk = |c: &mut Command| {
        c.env(if cfg!(target_os = "linux") { "DISPLAY" } else { "SSH_CONNECTION" }, ":7");
    };
    let mut chat = home.run(&[], &desk);
    let port = chat.page();
    if cfg!(target_os = "linux") {
        let until = Instant::now() + Duration::from_secs(20);
        let link = loop {
            let link = std::fs::read_to_string(home.opened()).unwrap_or_default();
            if link.ends_with('\n') {
                break link;
            }
            assert!(Instant::now() < until, "no page is opened: {}", chat.said());
            std::thread::sleep(Duration::from_millis(50));
        };
        let at = link.trim().strip_prefix("http://").unwrap().trim_end_matches('/');
        let mut s = TcpStream::connect(at).unwrap();
        s.write_all(format!("GET / HTTP/1.1\r\nHost: {at}\r\n\r\n").as_bytes()).unwrap();
        let mut got = String::new();
        s.read_to_string(&mut got).unwrap();
        assert!(got.contains(&format!("Location: http://127.0.0.1:{port}\r\n")), "{got}");
    }
    let said = chat.leaves();
    assert!(said.contains("org/small is opened, the one on this computer") && said.contains("Ready in "), "{said}");
    // (what a person who named no model waits for, and none of the lines about the plan)
    assert!(!said.contains("connections: up to") && !said.contains("bits per weight") && !said.contains("Plan: "), "{said}");

    let _ = std::fs::remove_file(home.opened());
    let mut chat = home.run(&["--no-open"], &desk);
    chat.page();
    std::thread::sleep(Duration::from_secs(1));
    let said = chat.leaves();
    assert!(said.contains("org/small is opened, the model of the last time") && !home.opened().exists(), "{said}");
}

/// Nobody at a terminal: one prompt is answered, with no server beside it; and with no model here nothing is asked and nothing is downloaded.
#[test]
fn a_pipe_has_no_page() {
    let home = Home::with_a_model("piped");
    let words = ["run", "--device", "cpu", "--context", "256", "--host-margin", "0", "--max-tokens", "4"];
    let o = home.glyd(&words).args(["--prompt", "hello"]).stdin(Stdio::null()).output().unwrap();
    let said = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(said.contains("org/small is opened") && !said.contains("http://"), "{said}");
    std::fs::remove_dir_all(home.0.join("hf")).unwrap();
    let o = home.glyd(&words).stdin(Stdio::null()).output().unwrap();
    let said = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success() && said.contains("nothing is downloaded offline"), "{said}");
}

/// The first pages a person reads say of `glyd run` what the tests above hold: the chat in the terminal, and the same at an address of this computer.
#[test]
fn the_documents_say_where_the_page_of_a_chat_is() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    for (file, line) in [
        ("README.md", "# chat in the terminal and at http://localhost:8000"),
        ("docs/guide/src/first-run.md", "then a chat in the terminal and at http://localhost:8000"),
        ("docs/guide/src/introduction.md", "`run` gives a chat in the terminal and at `http://localhost:8000`"),
        ("docs/serve-api.md", "`glyd run` at a terminal has the same page"),
    ] {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        assert!(text.contains(line), "{file} does not say: {line}");
    }
}
