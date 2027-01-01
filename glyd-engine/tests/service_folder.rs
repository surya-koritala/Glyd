//! The background service has the same models by their names, whatever folder it was started in.

mod ends;
mod two_models;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Service(Child, PathBuf);

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

/// `glyd-engine service` in the folder `from` of `home`, and what it writes.
fn started(home: &Path, from: &str, set: &dyn Fn(&mut Command)) -> (Child, PathBuf) {
    let said = home.join("said");
    let log = std::fs::File::create(&said).unwrap();
    let mut c = Command::new(env!("CARGO_BIN_EXE_glyd-engine"));
    c.args(["service", "--port", "0"]).current_dir(home.join(from)).stdin(Stdio::null()).stdout(log.try_clone().unwrap()).stderr(log);
    c.env("XDG_CONFIG_HOME", home.join("config")).env("GLYD_CACHE", home.join("cache")).env("HF_HUB_OFFLINE", "1");
    for k in ["GLYD_API_KEY", "VLLM_API_KEY", "GLYD_CONFIG", "HF_HOME"] {
        c.env_remove(k);
    }
    set(&mut c);
    (c.spawn().unwrap(), said)
}

#[test]
fn a_model_is_the_downloaded_one_in_a_folder_that_has_its_name() {
    let home = std::env::temp_dir().join(format!("glyd-service-folder-{}", std::process::id()));
    std::fs::create_dir_all(home.join("project")).unwrap();
    let _ends = ends::Ends::with(&home);
    two_models::both(&home);
    // (the model's cache is said from the folder it is started in, and is the same one from its own)
    let (child, said) = started(&home, "project", &|c| {
        c.envs(["HOME", "USERPROFILE"].map(|k| (k, &home))).env("XDG_STATE_HOME", home.join("state")).env("HF_HUB_CACHE", "../hub");
    });
    let mut service = Service(child, home);
    let until = Instant::now() + Duration::from_secs(60);
    let port: u16 = loop {
        let text = std::fs::read_to_string(&said).unwrap();
        if let Some((_, rest)) = text.split_once("listening on http://127.0.0.1:") {
            break rest.chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap();
        }
        assert!(Instant::now() < until && service.0.try_wait().unwrap().is_none(), "the service does not listen: {text}");
        std::thread::sleep(Duration::from_millis(50));
    };
    let body = r#"{"model":"org/model","messages":[{"role":"user","content":"x"}]}"#;
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nConnection: close\r\n");
    s.write_all(format!("{head}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
    let mut answer = String::new();
    s.read_to_string(&mut answer).unwrap();
    assert!(answer.contains("of_the_hub") && !answer.contains("of_the_project"), "{answer}\n{}", std::fs::read_to_string(&said).unwrap());
}

#[test]
fn an_account_with_no_home_has_no_service() {
    let home = std::env::temp_dir().join(format!("glyd-service-no-home-{}", std::process::id()));
    let secret = home.join("project/.local/state/glyd/service.secret");
    std::fs::create_dir_all(secret.parent().unwrap()).unwrap();
    let _ends = ends::Ends::with(&home);
    std::fs::write(&secret, "5e".repeat(32)).unwrap();
    let (child, said) = started(&home, "project", &|c| {
        c.env("HF_HUB_CACHE", home.join("hub"));
        for k in ["HOME", "USERPROFILE", "XDG_STATE_HOME"] {
            c.env_remove(k);
        }
    });
    let mut service = Service(child, home.clone());
    let until = Instant::now() + Duration::from_secs(60);
    let (ended, text) = loop {
        let ended = service.0.try_wait().unwrap();
        let text = std::fs::read_to_string(&said).unwrap();
        if ended.is_some() || text.contains("listening on") || Instant::now() > until {
            break (ended.and_then(|s| s.code()), text);
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(ended, Some(1), "{text}");
    assert!(text.contains("this account has no home folder") && !text.contains("listening on"), "{text}");
    assert_eq!(std::fs::read_to_string(&secret).unwrap(), "5e".repeat(32));
}
