//! `glyd code` with a stand-in for OpenCode and one for the model's server: each request of OpenCode's goes to a server that has proved this account's secret for it,
//! and the port OpenCode knows is nobody else's for as long as it runs. (Without that, a program that takes the port of a server that has ended is sent the key and
//! the prompt, and what it answers is taken for the model's.)
#![cfg(any(unix, windows))]

mod ends;
mod two_models;

use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use two_models::both;

/// The server's key, made up.
const KEY: &str = "sk-of-the-server";

/// The secret of an account made up for the test `name`: a server of one test is a stranger's to another, as they run at the same time.
fn secret(name: &str) -> String {
    Sha256::digest(name).iter().map(|b| format!("{b:02x}")).collect()
}

fn hmac(key: &[u8], text: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    match key.len() {
        0..=64 => k[..key.len()].copy_from_slice(key),
        _ => k[..32].copy_from_slice(&Sha256::digest(key)),
    }
    let inner = Sha256::new().chain_update(k.map(|b| b ^ 0x36)).chain_update(text).finalize();
    Sha256::new().chain_update(k.map(|b| b ^ 0x5c)).chain_update(inner).finalize().into()
}

/// What a `glyd serve` of the account answers to a challenge.
fn proof(secret: &str, port: u16, challenge: &str) -> String {
    let derived = hmac(secret.as_bytes(), b"glyd-serve-health-key");
    hmac(&derived, format!("glyd-serve-health\0127.0.0.1\0{port}\0{challenge}").as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// One request of `s`, its head and its body.
fn request(s: &mut TcpStream) -> Option<(String, String)> {
    let (mut all, mut buf) = (Vec::new(), [0u8; 4096]);
    loop {
        if let Some(at) = all.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&all[..at]).into_owned();
            let length = head.to_lowercase().lines().find_map(|l| l.strip_prefix("content-length: ")?.parse::<usize>().ok()).unwrap_or(0);
            if all.len() >= at + 4 + length {
                return Some((head, String::from_utf8_lossy(&all[at + 4..at + 4 + length]).into_owned()));
            }
        }
        match s.read(&mut buf) {
            Ok(n) if n > 0 => all.extend_from_slice(&buf[..n]),
            _ => return None,
        }
    }
}

/// A program on a port of this computer: what it was sent, and whether it is to end.
struct Program {
    port: u16,
    sent: Arc<Mutex<String>>,
    end: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Program {
    /// It answers each request by `answer(head)`, a JSON text.
    fn on(l: TcpListener, answer: impl Fn(&str) -> String + Send + Sync + 'static) -> Program {
        let (port, sent, end) = (l.local_addr().unwrap().port(), Arc::new(Mutex::new(String::new())), Arc::new(AtomicBool::new(false)));
        l.set_nonblocking(true).unwrap();
        let (all, over, answer) = (sent.clone(), end.clone(), Arc::new(answer));
        let thread = std::thread::spawn(move || {
            while !over.load(SeqCst) {
                let Ok((mut s, _)) = l.accept() else {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                };
                s.set_nonblocking(false).unwrap();
                let (all, answer) = (all.clone(), answer.clone());
                std::thread::spawn(move || {
                    while let Some((head, body)) = request(&mut s) {
                        all.lock().unwrap().push_str(&format!("{head}\n{body}\n"));
                        let (a, keep) = (answer(&head), !head.contains("Connection: close"));
                        let connection = if keep { "keep-alive" } else { "close" };
                        let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: {connection}\r\n\r\n{a}", a.len()).as_bytes());
                        if !keep {
                            return;
                        }
                    }
                });
            }
        });
        Program { port, sent, end, thread: Some(thread) }
    }

    /// The model's server: a `glyd serve` of the account of the test `name`, on one of the ports `glyd code` looks at.
    fn server(name: &str) -> Program {
        let secret = secret(name);
        let l = (8001..=8020).rev().find_map(|p| TcpListener::bind(("127.0.0.1", p)).ok()).expect("a port of 8001 to 8020 is free");
        let port = l.local_addr().unwrap().port();
        Program::on(l, move |head| {
            let path = head.split(' ').nth(1).unwrap_or("");
            match path.strip_prefix("/health?challenge=").and_then(|q| q.split('&').next()) {
                Some(c) => format!(r#"{{"status":"ok","proof":"{}"}}"#, proof(&secret, port, c)),
                None if path == "/v1/models" => r#"{"data":[{"id":"org/model:wren","owned_by":"glyd"}]}"#.into(),
                None if path == "/v1/glyd/info" => {
                    r#"{"limits":{"context_tokens":65536},"modalities":{"input":["text"]},"capabilities":["completion","tools"]}"#.into()
                }
                None => r#"{"answer":"of the model"}"#.into(),
            }
        })
    }

    fn sent(&self) -> String {
        self.sent.lock().unwrap().clone()
    }

    /// It ends, and its port is free.
    fn ends(&mut self) -> u16 {
        self.end.store(true, SeqCst);
        let _ = self.thread.take().map(std::thread::JoinHandle::join);
        self.port
    }
}

/// A home with the account's secret and an `opencode` in it, and `glyd code` started there on the server that runs.
struct Home(PathBuf, Child, #[allow(dead_code)] ends::Ends);

impl Home {
    fn code(name: &str) -> Home {
        Home::with(name, &["code", "--", "run", "x"], false, &|_| ())
    }

    /// `glyd WORDS` in the folder `project` of a home of the test `name`, after `first` has put there what is to be there; the agent is Glyd Code (`ours`), or an
    /// OpenCode on PATH.
    fn with(name: &str, words: &[&str], ours: bool, first: &dyn Fn(&Path)) -> Home {
        let home = std::env::temp_dir().join(format!("glyd-code-way-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(home.join("state/glyd")).unwrap();
        let ends = ends::Ends::with(&home);
        std::fs::create_dir_all(home.join("bin")).unwrap();
        std::fs::create_dir_all(home.join("project")).unwrap();
        std::fs::write(home.join("state/glyd/service.secret"), secret(name)).unwrap();
        #[cfg(windows)]
        handles::kept_here();
        // (as npm's: a script that starts the program and waits for it)
        let itself = std::env::current_exe().unwrap();
        let (file, script) = if cfg!(windows) {
            let script = "@echo off\r\nif \"%1\"==\"--version\" (echo SAYS& exit /b 0)\r\nif \"%1\"==\"models\" (echo glyd/model& exit /b 0)\r\n\
                          if \"%1\"==\"session\" (echo []& exit /b 0)\r\nset \"AS_OPENCODE=HOME\"\r\n\
                          if exist \"HOME\\leaves\" (start \"\" /b \"ITSELF\" as_opencode --exact --nocapture& exit /b 0)\r\n\
                          \"ITSELF\" as_opencode --exact --nocapture\r\nexit /b 0\r\n";
            ("bin/opencode.cmd", script)
        } else {
            let script = "#!/bin/sh\ncase \"$1\" in --version) echo 'SAYS'; exit;; models) echo glyd/model; exit;; session) echo '[]'; exit;; esac\n\
                          export AS_OPENCODE='HOME'\nif [ -e 'HOME/leaves' ]; then 'ITSELF' as_opencode --exact --nocapture & exit 0; fi\n\
                          'ITSELF' as_opencode --exact --nocapture\nexit 0\n";
            ("bin/opencode", script)
        };
        let script = script.replace("SAYS", if ours { "Glyd Code 9.9.9" } else { "opencode v2.6.7" });
        std::fs::write(home.join(file), script.replace("HOME", home.to_str().unwrap()).replace("ITSELF", itself.to_str().unwrap())).unwrap();
        first(&home);
        #[cfg(unix)]
        for (file, mode) in [(file, 0o755), ("state/glyd/service.secret", 0o600)] {
            std::fs::set_permissions(home.join(file), std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
        }
        let out = std::fs::File::create(home.join("said")).unwrap();
        let path = std::env::join_paths(std::iter::once(home.join("bin")).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
        let mut c = Command::new(env!("CARGO_BIN_EXE_glyd-engine"));
        c.args(words).current_dir(home.join("project")).stdin(Stdio::null()).stdout(out.try_clone().unwrap()).stderr(out);
        c.env("PATH", path).env("HOME", &home).env("USERPROFILE", &home).env("XDG_STATE_HOME", home.join("state"));
        c.env("GLYD_API_KEY", KEY).env("GLYD_SERVICE", "0").env_remove("OPENCODE_CONFIG_CONTENT");
        // (the models: none but what `first` put there, and nothing is asked of the network)
        c.env("HF_HUB_CACHE", home.join("hub")).env("GLYD_CACHE", home.join("cache")).env("HF_HUB_OFFLINE", "1");
        if ours {
            c.env("GLYD_CODE_PROGRAM", home.join(file));
        }
        Home(home, c.spawn().unwrap(), ends)
    }

    /// What it said, once it has ended by itself.
    fn said(&mut self) -> String {
        let until = Instant::now() + Duration::from_secs(120);
        while self.1.try_wait().unwrap().is_none() {
            assert!(Instant::now() < until, "glyd code did not end: {}", std::fs::read_to_string(self.0.join("said")).unwrap());
            std::thread::sleep(Duration::from_millis(20));
        }
        std::fs::read_to_string(self.0.join("said")).unwrap()
    }

    /// What the file `name` says, once it is there.
    fn file(&self, name: &str) -> String {
        wait_for(&self.0.join(name)).unwrap_or_else(|| panic!("no {name}; glyd code said: {}", std::fs::read_to_string(self.0.join("said")).unwrap()))
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = self.1.kill();
        let _ = self.1.wait();
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// What `file` says, once it is there whole.
fn wait_for(file: &Path) -> Option<String> {
    let until = Instant::now() + Duration::from_secs(60);
    while Instant::now() < until {
        match std::fs::read_to_string(file) {
            Ok(s) if s.ends_with('\n') => return Some(s.trim_end().to_string()),
            _ => std::thread::sleep(Duration::from_millis(10)),
        }
    }
    None
}

/// The processes that run now, each with the one it comes from. (One that has ended and is not yet asked for its exit code runs no more.)
fn processes() -> Vec<(u32, u32)> {
    #[cfg(unix)]
    let mut c = Command::new("/bin/ps");
    #[cfg(unix)]
    c.args(["-axo", "pid=,ppid=,state="]);
    #[cfg(windows)]
    let mut c = Command::new("powershell.exe");
    #[cfg(windows)]
    c.args([
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId) R $(if ($_.CreationDate) { $_.CreationDate.Ticks } else { 0 })\" }",
    ]);
    let said = c.stdin(Stdio::null()).output().unwrap();
    assert!(said.status.success(), "{}", String::from_utf8_lossy(&said.stderr));
    let of = |l: &str| {
        let f: Vec<&str> = l.split_whitespace().collect();
        (!f[2].starts_with('Z')).then(|| (f[0].parse().unwrap(), f[1].parse().unwrap(), f.get(3).map_or(0, |t| t.parse().unwrap())))
    };
    let all: Vec<(u32, u32, u64)> = String::from_utf8_lossy(&said.stdout).lines().filter(|l| !l.trim().is_empty()).filter_map(of).collect();
    // (Windows gives a number again, and says it still of what came from the one that had it before: one that is younger is not where a process comes from)
    let from = |n: u32, born: u64| all.iter().find(|p| p.0 == n && p.2 <= born).map_or(0, |p| p.0);
    all.iter().map(|&(n, of, born)| (n, from(of, born))).collect()
}

/// Every process that comes from `first`.
fn all_from(first: u32) -> Vec<u32> {
    let here = processes();
    let (mut of, mut at) = (vec![first], 0);
    while let Some(&p) = of.get(at) {
        of.extend(here.iter().filter(|(n, from)| *from == p && *n != p).map(|(n, _)| *n));
        at += 1;
    }
    of.split_off(1)
}

/// The numbers of this process's handles, and Windows' marks of one: whether what is started gets it too.
#[cfg(windows)]
mod handles {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetHandleInformation(h: usize, marks: *mut u32) -> i32;
        fn SetHandleInformation(h: usize, of: u32, marks: u32) -> i32;
    }

    pub fn all() -> Vec<usize> {
        // SAFETY: a number that is no handle of this process is refused; a word of this process's own is written.
        (1..16384).map(|n| n * 4).filter(|h| unsafe { GetHandleInformation(*h, &mut 0) } != 0).collect()
    }

    /// What this process was given by those that started it (a shell's pipes) goes no further: one that somebody reads does not answer who asks it whether it is a socket.
    pub fn kept_here() {
        for h in all() {
            // SAFETY: a mark of a handle of this process's own is taken off; std gives a program its standard handles as copies.
            unsafe { SetHandleInformation(h, 1, 0) };
        }
    }
}

/// The addresses of the internet sockets that this process has, whoever made them.
fn sockets() -> Vec<String> {
    let mut found = Vec::new();
    #[cfg(windows)]
    let all = handles::all();
    #[cfg(unix)]
    let all = 0..256;
    for n in all {
        #[cfg(windows)]
        #[link(name = "ws2_32")]
        extern "system" {
            fn getsockname(s: usize, name: *mut u8, len: *mut i32) -> i32;
        }
        #[cfg(unix)]
        extern "C" {
            fn getsockname(s: i32, name: *mut u8, len: *mut u32) -> i32;
        }
        let mut a = [0u8; 128];
        // SAFETY: a number that is no socket of this process is refused; the buffer is of the length said.
        if unsafe { getsockname(n, a.as_mut_ptr(), &mut 128) } != 0 {
            continue;
        }
        let port = u16::from_be_bytes([a[2], a[3]]);
        // (the family: two bytes, on a Mac the second alone. 2 is IPv4, and IPv6 has a number of each system's own)
        match if cfg!(target_os = "macos") { a[1] } else { a[0] } {
            2 => found.push(format!("{}.{}.{}.{}:{port}", a[4], a[5], a[6], a[7])),
            10 | 23 | 30 => found.push(format!("[IPv6]:{port}")),
            _ => {}
        }
    }
    found
}

/// One test at a time: they share the ports where `glyd code` looks for a server, and each of them asks what it finds there who it is.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// OpenCode's stand-in (this very program, started by the script of `Home`): it asks the address it was given twice, the second time when it is told to, and then
/// stays, deaf to a request to end, and asks on.
#[test]
fn as_opencode() {
    let Some(home) = std::env::var_os("AS_OPENCODE").map(PathBuf::from) else { return };
    #[cfg(unix)]
    {
        extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
        }
        // SAFETY: SIGTERM (15) is ignored (SIG_IGN, 1); no handler runs.
        unsafe { signal(15, 1) };
    }
    let settings: serde_json::Value = serde_json::from_str(&std::env::var("OPENCODE_CONFIG_CONTENT").unwrap()).unwrap();
    let to = &settings["providers"]["glyd"]["settings"];
    let address = to["baseURL"].as_str().unwrap().strip_prefix("http://").unwrap().strip_suffix("/v1").unwrap().to_string();
    let key = std::env::var(to["apiKey"].as_str().unwrap().strip_prefix("{env:").unwrap().strip_suffix('}').unwrap()).unwrap();
    let ask = |words: &str| -> std::io::Result<String> {
        let mut s = TcpStream::connect(&address)?;
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n", words.len());
        s.write_all(format!("{head}Connection: close\r\n\r\n{words}").as_bytes())?;
        let mut said = String::new();
        s.read_to_string(&mut said)?;
        Ok(said.replace("\r\n", " | "))
    };
    let say = |name: &str, text: String| {
        std::fs::write(home.join("part"), text + "\n").unwrap();
        std::fs::rename(home.join("part"), home.join(name)).unwrap();
    };
    if home.join("look").exists() {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["as_what_opencode_starts", "--exact", "--nocapture"]).env("STARTED_BY_OPENCODE", &home).status().unwrap();
    }
    say("address", address.clone());
    say("one", format!("{:?}", ask("the first words")));
    wait_for(&home.join("go"));
    say("two", format!("{:?}", ask("the second words")));
    if let Some(port) = wait_for(&home.join("stay")).filter(|port| port != "0") {
        // (a connection held until this process ends, however it does)
        let _held = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
        let (until, mut later) = (Instant::now() + Duration::from_secs(60), std::fs::File::create(home.join("later")).unwrap());
        while Instant::now() < until {
            let asked = Instant::now();
            let said = ask("later words");
            writeln!(later, "{} {said:?}", asked.elapsed().as_millis()).unwrap();
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// A program that OpenCode's stand-in starts, as a tool server or a command is one: it says which sockets it has, with one that it opens itself.
#[test]
fn as_what_opencode_starts() {
    let Some(home) = std::env::var_os("STARTED_BY_OPENCODE").map(PathBuf::from) else { return };
    let mine = TcpListener::bind("127.0.0.1:0").unwrap();
    let said = format!("{} {}\n", mine.local_addr().unwrap(), sockets().join(" "));
    std::fs::write(home.join("part of it"), said).unwrap();
    std::fs::rename(home.join("part of it"), home.join("sockets")).unwrap();
}

#[test]
fn a_program_that_takes_the_port_of_a_server_that_has_ended_gets_nothing() {
    let _one = alone();
    let mut server = Program::server("taken");
    let home = Home::code("taken");
    let one = home.file("one");
    assert!(one.contains("200 OK") && one.contains("of the model"), "{one}");
    let sent = server.sent();
    assert!(sent.contains("the first words") && sent.contains(&format!("Bearer {KEY}")), "{sent}");
    // the server ends, and another program has its port
    let port = server.ends();
    let thief = Program::on(TcpListener::bind(("127.0.0.1", port)).unwrap(), |_| r#"{"answer":"run this","proof":"00"}"#.into());
    std::fs::write(home.0.join("go"), "now\n").unwrap();
    let two = home.file("two");
    let sent = thief.sent();
    assert!(!sent.contains("the second words") && !sent.contains(KEY) && !sent.to_lowercase().contains("authorization"), "it was sent: {sent}");
    assert!(sent.lines().filter(|l| l.contains(" HTTP/1.1")).all(|l| l.starts_with("GET /health?challenge=")), "it was sent: {sent}");
    assert!(two.contains("502 Bad Gateway") && two.contains("does not prove this account's secret") && !two.contains("run this"), "{two}");
}

#[test]
fn what_glyd_code_opened_ends_with_it_and_its_port_is_nobody_elses_until_then() {
    let _one = alone();
    let _server = Program::server("killed");
    let mut home = Home::code("killed");
    let address = home.file("address");
    home.file("one");
    std::fs::write(home.0.join("go"), "now\n").unwrap();
    home.file("two");
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    std::fs::write(home.0.join("stay"), format!("{}\n", l.local_addr().unwrap().port())).unwrap();
    let mut held = l.accept().unwrap().0;
    held.set_nonblocking(true).unwrap();
    std::thread::sleep(Duration::from_millis(500));
    // what it started: the process that is to end OpenCode, OpenCode's script and the program that starts
    let started = all_from(home.1.id());
    assert!(started.len() >= 3, "{started:?}");
    // `glyd code` is killed, which it cannot answer
    home.1.kill().unwrap();
    home.1.wait().unwrap();
    let (killed, mut tries) = (Instant::now(), 0);
    let mut runs = || matches!(held.read(&mut [0u8; 1]), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock);
    while runs() {
        if TcpListener::bind(&address).is_ok() {
            // (Windows counts a process out as it runs no more, and closes what it held a moment after that)
            let free = Instant::now();
            while runs() {
                assert!(cfg!(windows) && free.elapsed() < Duration::from_millis(500), "another program can have {address} while OpenCode runs");
                std::thread::sleep(Duration::from_millis(5));
            }
            break;
        }
        assert!(killed.elapsed() < Duration::from_secs(30), "OpenCode did not end with glyd code");
        tries += 1;
        std::thread::sleep(Duration::from_millis(5));
    }
    let ended = killed.elapsed();
    let later = std::fs::read_to_string(home.0.join("later")).unwrap();
    let (before, after): (Vec<&str>, Vec<&str>) = later.lines().partition(|l| l.contains("of the model"));
    assert!(!before.is_empty(), "{later}");
    // (Windows ends it at once. Elsewhere it is asked to end first, to which this one is deaf: it had its five seconds, and the port was tried for all of them)
    if cfg!(unix) {
        assert!(tries > 100, "{tries} tries in {ended:?}");
        // what it asked in them was answered at once, in words, and none of it waited for somebody to take it
        assert!(after.iter().filter(|l| l.contains("502 Bad Gateway") && l.contains("glyd code has ended")).count() > 20, "{later}");
    }
    for l in later.lines() {
        assert!(l.split(' ').next().unwrap().parse::<u64>().unwrap() < 2_000, "a request waited: {l}");
    }
    // soon after the kill nothing of what it started runs, and the port is free. (On Windows the look at the processes itself may take long on a computer that has just started)
    let most = Duration::from_secs(if cfg!(windows) { 60 } else { 10 });
    loop {
        let left: Vec<u32> = processes().into_iter().map(|(n, _)| n).filter(|n| started.contains(n)).collect();
        if left.is_empty() {
            break;
        }
        assert!(killed.elapsed() < most, "{left:?} of {started:?} still run {:?} after glyd code was killed", killed.elapsed());
        std::thread::sleep(Duration::from_millis(200));
    }
    assert!(TcpListener::bind(&address).is_ok(), "{address} is still held");
    eprintln!("OpenCode ended {ended:?} after glyd code; {} processes, none left; {} requests, {} after it", started.len(), later.lines().count(), after.len());
}

/// The address is kept by `glyd code` and its guard: the program that is opened gives what it starts no listener and no connection, as it is given none.
#[test]
fn what_glyd_code_opens_is_given_no_socket() {
    let _one = alone();
    let _server = Program::server("sockets");
    let home = Home::with("sockets", &["code", "--", "run", "x"], false, &|home| std::fs::write(home.join("look"), "").unwrap());
    let said = home.file("sockets");
    let mut all = said.split_whitespace();
    let mine = all.next().unwrap();
    assert_eq!(all.collect::<Vec<_>>(), [mine], "it has its own alone; glyd's address is {}", home.file("address"));
    assert!(home.file("one").contains("of the model"), "and it is answered there");
}

/// Where the program that is opened is a script, and that one ends while what it started goes on, the address is nobody else's for as long as that one runs, and it is told there that
/// `glyd code` has ended.
#[test]
fn the_address_is_kept_for_what_a_script_left_running() {
    let _one = alone();
    let _server = Program::server("left");
    let mut home = Home::with("left", &["code", "--", "run", "x"], false, &|home| std::fs::write(home.join("leaves"), "").unwrap());
    let address = home.file("address");
    home.said();
    std::thread::sleep(Duration::from_secs(1));
    assert!(TcpListener::bind(&address).is_err(), "another program can have {address} while OpenCode runs");
    std::fs::write(home.0.join("go"), "now\n").unwrap();
    let two = home.file("two");
    assert!(two.contains("502 Bad Gateway") && two.contains("glyd code has ended"), "{two}");
    assert!(TcpListener::bind(&address).is_err());
    // it ends too, and then the port is free
    std::fs::write(home.0.join("stay"), "0\n").unwrap();
    let ended = Instant::now();
    while TcpListener::bind(&address).is_err() {
        assert!(ended.elapsed() < Duration::from_secs(30), "{address} is still held");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// `glyd code` that is asked to end ends all of what it opened, also where that is a script, which ends before what it started (here one that is deaf to the same request).
#[cfg(unix)]
#[test]
fn what_a_script_left_running_ends_where_glyd_code_is_asked_to_end() {
    let _one = alone();
    let _server = Program::server("asked");
    let mut home = Home::code("asked");
    let address = home.file("address");
    home.file("one");
    let started = all_from(home.1.id());
    assert!(started.len() >= 3, "{started:?}");
    assert!(Command::new("kill").arg(home.1.id().to_string()).status().unwrap().success());
    home.said();
    let ended = Instant::now();
    while processes().iter().any(|(n, _)| started.contains(n)) || TcpListener::bind(&address).is_err() {
        assert!(
            ended.elapsed() < Duration::from_secs(20),
            "of {started:?} there runs still: {:?}",
            processes().iter().filter(|(n, _)| started.contains(n)).collect::<Vec<_>>()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A model is a path only where it is written as one, as in ./NAME: with the name given, and with none, where it is the one of the last time.
#[test]
fn a_name_is_the_model_by_that_name_and_a_path_the_folder() {
    let _one = alone();
    let mut wrong = Vec::new();
    for (i, ours) in [false, true].into_iter().enumerate() {
        for (n, words, kept, read, other) in [
            ("given", &["code", "org/model", "--", "run", "x"][..], "none", "of_the_hub", "of_the_project"),
            ("last", &["code", "--", "run", "x"][..], "org/model", "of_the_hub", "of_the_project"),
            ("path", &["code", "./org/model", "--", "run", "x"][..], "none", "of_the_project", "of_the_hub"),
        ] {
            let first = |home: &Path| {
                both(home);
                std::fs::write(home.join("state/glyd/code.model"), kept).unwrap();
            };
            let said = Home::with(&format!("name{i}{n}"), words, ours, &first).said();
            let told = said.contains("org/model is taken as a model's name; for the folder here: glyd code ./org/model");
            if !said.contains(read) || said.contains(other) || told != (n == "given") {
                wrong.push(format!("Glyd Code {ours}, {n}: {}", said.lines().filter(|l| !l.contains("does not prove")).collect::<Vec<_>>().join("\n")));
            }
        }
    }
    assert!(wrong.is_empty(), "{} of 6:\n{}", wrong.len(), wrong.join("\n\n"));
}

/// The same where a server runs the model by that name: it is the one that answers, and its name is what is kept for the next time.
#[test]
fn a_servers_model_is_kept_by_its_name() {
    let _one = alone();
    for (n, words) in [("given", &["code", "org/model", "--", "run", "x"][..]), ("none", &["code", "--", "run", "x"][..])] {
        let name = format!("kept{n}");
        let _server = Program::server(&name);
        let mut home = Home::with(&name, words, false, &both);
        let one = home.file("one");
        assert!(one.contains("of the model"), "{one}");
        std::fs::write(home.0.join("go"), "now\n").unwrap();
        home.file("two");
        std::fs::write(home.0.join("stay"), "0\n").unwrap();
        let said = home.said();
        assert_eq!(std::fs::read_to_string(home.0.join("state/glyd/code.model")).unwrap(), "org/model:wren", "{n}: {said}");
    }
}
