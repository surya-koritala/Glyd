//! The pages' commands run as a person's shell runs them, each in a home of its own: a small random model stands where the page says MODEL, a port the system
//! gives where it names one, and what a flag asks for is looked at in the answers. Nothing is downloaded, and no GPU is looked for (`CUDA_VISIBLE_DEVICES`).

use super::{page, Command, Elsewhere, PAGES};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

const MODEL: &str = "tiny/random";
const ORIGIN: &str = "https://app.example";
const KEY: &str = "a-key-of-the-test";
/// What a random model may end a prompt with, and status 1: it ran, and wrote no answer.
const NO_ANSWER: [&str; 2] = ["The model sent no answer", "The model was still thinking"];

type Files = Vec<(String, Vec<u8>)>;

/// A safetensors file of `tensors`: each a name, a type, a shape and its bytes.
fn safetensors(tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let (mut header, mut data) = (serde_json::Map::new(), Vec::<u8>::new());
    for (name, dtype, shape, bytes) in tensors {
        header.insert(name.clone(), json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}));
        data.extend(bytes);
    }
    let mut header = Value::Object(header).to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()
}

/// The small model in each form the pages name: a GGUF file, a release's folder, and a folder of MLX's (4-bit codes in groups of 64).
pub(super) struct Model {
    pub(super) gguf: Vec<u8>,
    pub(super) release: Files,
    mlx: Files,
}

fn model() -> &'static Model {
    static MADE: OnceLock<Model> = OnceLock::new();
    MADE.get_or_init(|| Model::of(glyd_engine::gguf::made::small_model()))
}

impl Model {
    pub(super) fn of(gguf: Vec<u8>) -> Model {
        let at = folder("model");
        let file = at.join("small-Q4_K_M.gguf");
        std::fs::write(&file, &gguf).unwrap();
        let dir = glyd_engine::gguf::materialize(&file, &at.join("cache"), &|_| {}).unwrap_or_else(|r| panic!("{}", r.what));
        let mut release = Files::new();
        for name in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"] {
            release.push((name.into(), std::fs::read(dir.join(name)).unwrap()));
        }
        let weights = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let mut names: Vec<String> = weights.names().map(|n| n.to_string()).collect();
        names.sort();
        // (a release's file has the weights themselves, which the folder made of a GGUF leaves in the GGUF)
        let (mut whole, mut tensors) = (Vec::new(), Vec::new());
        for n in names {
            let (t, bytes) = (weights.get(&n).unwrap().1.clone(), weights.read(&n).unwrap());
            let dtype = ["BF16", "F32"].into_iter().find(|d| *d == t.dtype).unwrap();
            whole.push((n.clone(), dtype, t.shape.clone(), bytes.clone()));
            if let (Some(name), [rows, cols]) = (n.strip_suffix("_proj.weight"), &t.shape[..]) {
                // (a code is 8 above its value, and a step 2^-7: bf16 0x3C00; the bias, -8 of them, 0xBD80)
                let (codes, groups) = ((rows * cols / 2) as usize, (rows * cols / 64) as usize);
                tensors.push((n.clone(), "U32", vec![*rows, cols / 8], (0..codes).map(|i| (i * 131 % 251) as u8).collect()));
                tensors.push((format!("{name}_proj.scales"), "BF16", vec![*rows, cols / 64], 0x3C00u16.to_le_bytes().repeat(groups)));
                tensors.push((format!("{name}_proj.biases"), "BF16", vec![*rows, cols / 64], 0xBD80u16.to_le_bytes().repeat(groups)));
            } else {
                tensors.push((n, dtype, t.shape.clone(), bytes));
            }
        }
        release.push(("model.safetensors".into(), safetensors(&whole)));
        let mut mlx = release.clone();
        let mut config: Value = serde_json::from_slice(&mlx[0].1).unwrap();
        config["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
        config["quantization_config"] = config["quantization"].clone();
        mlx[0].1 = config.to_string().into_bytes();
        mlx.last_mut().unwrap().1 = safetensors(&tensors);
        std::fs::remove_dir_all(&at).unwrap();
        Model { gguf, release, mlx }
    }
}

/// A folder of this test's own, new.
fn folder(name: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("glyd-moving-{}-{}-{name}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(super) fn put(at: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(at.parent().unwrap()).unwrap();
    std::fs::write(at, bytes).unwrap();
}

/// A person's computer: a home with the other programs' models in their folders and the small model in the Hub's cache, and a folder to work in. Taken out with
/// the service that runs in it.
pub(super) struct Place {
    pub(super) root: PathBuf,
    gpu: bool,
}

impl Drop for Place {
    fn drop(&mut self) {
        if let Some(pid) = std::fs::read_to_string(self.root.join("home/service.pid")).ok().and_then(|p| p.trim().parse().ok()) {
            end(pid, || !Path::new(&format!("/proc/{pid}/exe")).exists());
        }
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Asks the process `pid` to end, which has 20 seconds to; then ends it. One that is gone already is not asked.
pub(super) fn end(pid: i32, mut gone: impl FnMut() -> bool) {
    if gone() {
        return;
    }
    // SAFETY: a signal to a process that this test started and has not waited for.
    unsafe { libc::kill(pid, libc::SIGTERM) };
    let until = Instant::now() + Duration::from_secs(20);
    while !gone() {
        if Instant::now() > until {
            // SAFETY: as above.
            unsafe { libc::kill(pid, libc::SIGKILL) };
            return;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

/// systemd's user manager as `glyd service` asks it: the unit's program started and ended.
const SYSTEMCTL: &str = r#"#!/bin/sh
unit="$XDG_CONFIG_HOME/systemd/user/glyd.service" pid="$HOME/service.pid"
stop() {
  [ -f "$pid" ] || return 0
  p=$(cat "$pid"); kill "$p"; rm -f "$pid"
  while [ -n "$(ls "/proc/$p/fd" 2> /dev/null)" ]; do sleep 0.05; done
}
start() { sh -c "exec $(sed -n 's/^ExecStart=//p' "$unit")" > "$HOME/service.log" 2>&1 < /dev/null & echo $! > "$pid"; }
[ "$1" = --user ] || exit 1
case "$2" in
  daemon-reload | enable) ;;
  start) [ -f "$pid" ] || start ;;
  stop) stop ;;
  restart) stop; start ;;
  *) exit 1 ;;
esac
"#;

impl Place {
    pub(super) fn new() -> Place {
        let (p, m) = (Place { root: folder("place"), gpu: false }, model());
        let root = &p.root;
        // (the Hub's cache as its own client keeps it, with a repo of a release and one of GGUF files)
        let revision = "c".repeat(40);
        let repo = |name: &str, files: &[(String, Vec<u8>)]| {
            let at = root.join("hub").join(format!("models--{}", name.replace('/', "--")));
            put(&at.join("refs/main"), revision.as_bytes());
            files.iter().for_each(|(f, b)| put(&at.join("snapshots").join(&revision).join(f), b));
        };
        repo(MODEL, &m.release);
        repo("tiny/files-GGUF", &[("files-Q4_K_M.gguf".into(), m.gguf.clone())]);
        // (Ollama's store: a manifest that names a blob by its digest; and LM Studio's folder)
        use sha2::Digest;
        let hex: String = sha2::Sha256::digest(&m.gguf).iter().map(|b| format!("{b:02x}")).collect();
        let store = root.join("home/.ollama/models");
        put(&store.join(format!("blobs/sha256-{hex}")), &m.gguf);
        let layer = json!({"mediaType": "application/vnd.ollama.image.model", "digest": format!("sha256:{hex}"), "size": m.gguf.len()});
        put(&store.join("manifests/registry.ollama.ai/library/small/latest"), json!({"schemaVersion": 2, "layers": [layer]}).to_string().as_bytes());
        let lm = root.join("home/.lmstudio/models/maker");
        put(&lm.join("files/small-Q4_K_M.gguf"), &m.gguf);
        m.mlx.iter().for_each(|(f, b)| put(&lm.join("folder").join(f), b));
        // (what the person has in the folder they work in)
        put(&root.join("work/model.gguf"), &m.gguf);
        put(&root.join("work/Modelfile"), format!("FROM {MODEL}\nSYSTEM You answer in a word.\nPARAMETER temperature 0.5\n").as_bytes());
        put(&root.join("work/template.jinja"), b"{% for m in messages %}{{ m['content'] }}\n{% endfor %}");
        let line = |i: u32| {
            let body = json!({"model": MODEL, "messages": [{"role": "user", "content": "a question"}], "max_tokens": 4});
            json!({"custom_id": format!("q{i}"), "method": "POST", "url": "/v1/chat/completions", "body": body}).to_string()
        };
        put(&root.join("work/in.jsonl"), format!("{}\n{}\n", line(1), line(2)).as_bytes());
        put(&root.join("bin/systemctl"), SYSTEMCTL.as_bytes());
        mode(&root.join("bin/systemctl"), 0o755);
        p
    }

    /// The word a page has after `before`, as this place has it. A word in capitals that is not known here is a failure: it stands for something.
    fn word(&self, before: &str, word: &str) -> String {
        let work = |f: &str| self.root.join("work").join(f).display().to_string();
        let known = match (before, word) {
            ("--port", _) => "0",
            ("--context", "N") => "512",
            ("--sleep-idle-seconds", "N") => "600",
            ("--max-queued-tokens", "N") => "4096",
            ("--long-prefill-token-threshold", "N") => "64",
            (_, "N") => "2",
            (_, "GIB") => "1",
            (_, "ADDRESS") => "127.0.0.1",
            (_, "KEY") => KEY,
            ("--served-model-name" | "create", "NAME") | ("tiny/random", "B") => "mine",
            ("--allowed-origins", "LIST") => ORIGIN,
            ("--allowed-media-domains", "LIST") => "images.example",
            ("--limit-mm-per-prompt", "JSON") => r#"{"image": 4}"#,
            ("--chat-template-kwargs", "JSON") => r#"{"enable_thinking": false}"#,
            ("--chat-template", "FILE") => return work("template.jinja"),
            ("--tls-cert", "FILE") => return work("cert.pem"),
            ("--tls-key", "FILE") => return work("key.pem"),
            ("--uds", "PATH") => return work("sock"),
            ("--draft", "DIR") => return work("drafter"),
            (_, "NAME=DIR" | "NAME=PATH") => return format!("mine={}", work("adapter")),
            (_, "MODEL" | "A" | "ORG/NAME") => MODEL,
            (_, "MODEL:kestrel") => "tiny/random:kestrel",
            (_, "ollama:MODEL") => "ollama:small:latest",
            (_, "ORG/NAME-GGUF:Q4_K_M") => "tiny/files-GGUF:Q4_K_M",
            (_, "FILE.gguf") => "small-Q4_K_M.gguf",
            (_, "IN") => "in.jsonl",
            (_, "OUT") => "out.jsonl",
            (_, "/data/models") => return self.root.join("data").display().to_string(),
            (_, "~/.lmstudio/models/PUBLISHER/MODEL/FILE.gguf") => return self.lm_studio("files/small-Q4_K_M.gguf"),
            (_, "~/.lmstudio/models/PUBLISHER/MODEL") => return self.lm_studio("folder"),
            _ => {
                let stands = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_uppercase() || b == b'-');
                assert!(!word.split(['/', ':', '=', '.']).any(stands) && !word.starts_with('~'), "{before} {word}: what stands here on a computer?");
                word
            }
        };
        known.to_string()
    }

    fn lm_studio(&self, of: &str) -> String {
        self.root.join("home/.lmstudio/models/maker").join(of).display().to_string()
    }

    /// The command as it is run here.
    fn here(&self, c: &Command) -> Command {
        let mut before = String::new();
        let mut words = Vec::new();
        for w in &c.words {
            before = self.word(&before, w);
            words.push(before.clone());
        }
        Command { vars: c.vars.iter().map(|(k, v)| (k.clone(), self.word(k, v))).collect(), words }
    }

    /// The program with `words`, in this place alone: its own folders, no network, no GPU but where one is asked for.
    fn program(&self, words: &[&str], vars: &[(String, String)]) -> std::process::Command {
        self.command(Path::new(env!("CARGO_BIN_EXE_glyd-engine")), words, vars)
    }

    /// `program` for any program: what it starts has this place around it too.
    pub(super) fn command(&self, program: &Path, words: &[&str], vars: &[(String, String)]) -> std::process::Command {
        let at = |d: &str| self.root.join(d);
        let mut c = std::process::Command::new(program);
        c.args(words).current_dir(at("work")).stdin(Stdio::null());
        for (k, _) in std::env::vars().filter(|(k, _)| ["GLYD_", "HF_", "HUGGING_FACE_", "OLLAMA_", "LLAMA_", "VLLM_"].iter().any(|p| k.starts_with(p))) {
            c.env_remove(k);
        }
        c.env("HOME", at("home")).env("XDG_STATE_HOME", at("state")).env("XDG_CONFIG_HOME", at("config")).env("XDG_CACHE_HOME", at("cache"));
        c.env("HF_HUB_CACHE", at("hub")).env("HF_HUB_OFFLINE", "1").env("GLYD_NO_UPDATE_CHECK", "1").env("GLYD_HOST_MARGIN", "1");
        c.env("PATH", format!("{}:{}", at("bin").display(), std::env::var("PATH").unwrap_or_default()));
        if !self.gpu {
            c.env("CUDA_VISIBLE_DEVICES", "").env("HIP_VISIBLE_DEVICES", "-1");
        }
        c.envs(vars.iter().map(|(k, v)| (k, v)));
        c
    }

    /// A command that ends by itself: how it ended and what it said. `stdin` is what is typed.
    fn once(&self, words: &[&str], vars: &[(String, String)], stdin: &str) -> (Option<i32>, String) {
        let log = self.root.join("once.log");
        let out = std::fs::File::create(&log).unwrap();
        let mut child = self.program(words, vars).stdin(Stdio::piped()).stdout(out.try_clone().unwrap()).stderr(out).spawn().unwrap();
        // (a command that reads nothing may have ended)
        let _ = child.stdin.take().unwrap().write_all(stdin.as_bytes());
        let until = Instant::now() + Duration::from_secs(240);
        let code = loop {
            match child.try_wait().unwrap() {
                Some(s) => break s.code(),
                None if Instant::now() > until => {
                    end(child.id() as i32, || child.try_wait().unwrap().is_some());
                    let _ = child.wait();
                    break None;
                }
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        };
        (code, std::fs::read_to_string(&log).unwrap_or_default())
    }

    /// `once` for a command that has to end well.
    fn well(&self, words: &[&str], vars: &[(String, String)]) -> Result<String, String> {
        match self.once(words, vars, "") {
            (Some(0), said) => Ok(said),
            (code, said) => Err(format!("glyd {} ended with {code:?}:\n{said}", words.join(" "))),
        }
    }

    /// A server started here, once it answers `/ready`.
    fn up(&self, c: &Command) -> Result<Up<'_>, String> {
        let log = self.root.join("up.log");
        let out = std::fs::File::create(&log).unwrap();
        let words: Vec<&str> = c.words.iter().map(String::as_str).collect();
        let child = self.program(&words, &c.vars).stdout(out.try_clone().unwrap()).stderr(out).spawn().unwrap();
        let after = |f: &str| words.iter().position(|w| *w == f).map(|i| words[i + 1].to_string());
        let key = after("--api-key").or_else(|| c.vars.iter().find(|(k, _)| k == "GLYD_API_KEY").map(|(_, v)| v.clone()));
        let mut up = Up { place: self, child, port: 0, socket: after("--uds").map(PathBuf::from), tls: None, key };
        if after("--tls-cert").is_some() {
            up.tls = Some(std::fs::read(self.root.join("work/cert.der")).unwrap());
        }
        let until = Instant::now() + Duration::from_secs(180);
        loop {
            let said = std::fs::read_to_string(&log).unwrap_or_default();
            if up.child.try_wait().unwrap().is_some() || Instant::now() > until {
                return Err(format!("it does not serve:\n{said}"));
            }
            let line = ["is served at ", "listening on "].iter().find_map(|w| said.split_once(w)).and_then(|(_, r)| r.split_once("://127.0.0.1:"));
            if let Some((_, rest)) = line {
                up.port = rest.chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap_or(0);
            }
            if (up.port != 0 || up.socket.as_ref().is_some_and(|s| s.exists())) && up.ask("GET", "/ready", None).is_ok_and(|a| a.0 == 200) {
                return Ok(up);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

pub(super) fn mode(at: &Path, mode: u32) {
    std::fs::set_permissions(at, std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
}

/// A server or a service that runs; it is asked to end as it is let go.
struct Up<'a> {
    place: &'a Place,
    child: Child,
    port: u16,
    socket: Option<PathBuf>,
    /// The certificate it serves with, which the client trusts.
    tls: Option<Vec<u8>>,
    key: Option<String>,
}

impl Drop for Up<'_> {
    fn drop(&mut self) {
        end(self.child.id() as i32, || self.child.try_wait().unwrap().is_some());
        let _ = self.child.wait();
    }
}

trait Both: Read + Write {}
impl<T: Read + Write> Both for T {}

impl Up<'_> {
    /// A request, with the key where there is one: the answer's status and the whole of it, its head in it.
    fn ask(&self, method: &str, path: &str, body: Option<Value>) -> Result<(u16, String), String> {
        self.ask_with(method, path, body, &self.key.as_ref().map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n")))
    }

    fn ask_with(&self, method: &str, path: &str, body: Option<Value>, headers: &str) -> Result<(u16, String), String> {
        let wait = Some(Duration::from_secs(120));
        let mut to: Box<dyn Both> = match &self.socket {
            Some(s) => {
                let s = std::os::unix::net::UnixStream::connect(s).map_err(|e| e.to_string())?;
                s.set_read_timeout(wait).unwrap();
                Box::new(s)
            }
            None => {
                let s = TcpStream::connect(("127.0.0.1", self.port)).map_err(|e| e.to_string())?;
                s.set_read_timeout(wait).unwrap();
                match &self.tls {
                    Some(der) => Box::new(over_tls(der, s)),
                    None => Box::new(s),
                }
            }
        };
        let body = body.map_or(String::new(), |b| b.to_string());
        let host = if self.socket.is_some() { "localhost".to_string() } else { format!("127.0.0.1:{}", self.port) };
        let head = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\n", body.len());
        to.write_all(format!("{head}Connection: close\r\n\r\n{body}").as_bytes()).map_err(|e| e.to_string())?;
        // (a TLS connection that is closed with no word of it ends in an error after the answer's last byte)
        let mut answer = Vec::new();
        let read = to.read_to_end(&mut answer);
        let answer = String::from_utf8_lossy(&answer).into_owned();
        let status = answer.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| format!("{path}: {read:?}: {answer}"))?;
        Ok((status, answer))
    }

    /// `ask`, where the answer is 200.
    fn good(&self, method: &str, path: &str, body: Option<Value>) -> Result<String, String> {
        match self.ask(method, path, body)? {
            (200, answer) => Ok(answer),
            (_, answer) => Err(format!("{method} {path}: {answer}\n{}", std::fs::read_to_string(self.place.root.join("up.log")).unwrap_or_default())),
        }
    }

    fn chat(&self, model: &str) -> Result<String, String> {
        let said =
            self.good("POST", "/v1/chat/completions", Some(json!({"model": model, "messages": [{"role": "user", "content": "a question"}], "max_tokens": 4})))?;
        said.contains("\"choices\"").then_some(said.clone()).ok_or(said)
    }

    /// A page's route, or an address a program is set to, which goes on with the models' list: there is an answer.
    fn route(&self, route: &str) -> Result<(), String> {
        let path = route.strip_prefix("http://").map_or(route, |r| r.find('/').map_or("/", |at| &r[at..]));
        self.good("GET", &if path == "/v1" { "/v1/models".to_string() } else { path.to_string() }, None).map(|_| ())
    }

    /// What the flags of `c`, as it runs, ask for, in the answers.
    fn holds(&self, c: &Command) -> Result<(), String> {
        let has = |f: &str| c.words.iter().any(|w| w == f);
        if has("--served-model-name") || has("--lora") {
            let said = self.good("GET", "/v1/models", None)?;
            if !said.contains("\"mine\"") {
                return Err(format!("no model by the name given: {said}"));
            }
            self.chat("mine")?;
        }
        if self.key.is_some() {
            let (status, said) = self.ask_with("GET", "/v1/models", None, "")?;
            if status != 401 {
                return Err(format!("a request with no key: {said}"));
            }
            // (and glyd connect finds it by its key, on a computer where nothing of Glyd's ran before)
            if let (Some(key), None, None) = (&self.key, &self.tls, &self.socket) {
                let port = self.port.to_string();
                let said = self.place.well(&["connect", "openai", "--port", &port], &[("GLYD_API_KEY".into(), key.clone())])?;
                if !said.contains(&format!("the server at http://127.0.0.1:{port} serves")) {
                    return Err(format!("glyd connect does not find it: {said}"));
                }
            }
        }
        if has("--allowed-origins") {
            let said = self.ask_with("GET", "/v1/models", None, &format!("Origin: {ORIGIN}\r\n"))?.1.to_lowercase();
            if !said.contains(&format!("access-control-allow-origin: {ORIGIN}")) {
                return Err(format!("the page of {ORIGIN} is not let in: {said}"));
            }
        }
        Ok(())
    }
}

/// The certificate of a server at this computer's own address and its key, made here: `cert.pem`, `key.pem` and, for the client, `cert.der`.
pub(super) fn certificate(work: &Path) {
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string(), "localhost".to_string()]).unwrap().self_signed(&key).unwrap();
    let pem = |what: &str, der: &[u8]| {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut lines = format!("-----BEGIN {what}-----\n");
        for line in der.chunks(48) {
            for c in line.chunks(3) {
                let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
                (0..4).for_each(|i| lines.push(if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' }));
            }
            lines.push('\n');
        }
        lines + &format!("-----END {what}-----\n")
    };
    put(&work.join("cert.pem"), pem("CERTIFICATE", cert.der()).as_bytes());
    put(&work.join("cert.der"), cert.der());
    put(&work.join("key.pem"), pem("PRIVATE KEY", &key.serialize_der()).as_bytes());
    mode(&work.join("key.pem"), 0o600);
}

fn over_tls(der: &[u8], s: TcpStream) -> impl Both {
    let mut roots = rustls::RootCertStore::empty();
    roots.add(rustls::pki_types::CertificateDer::from(der.to_vec())).unwrap();
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let name = rustls::pki_types::ServerName::try_from("127.0.0.1").unwrap();
    rustls::StreamOwned::new(rustls::ClientConnection::new(Arc::new(config), name).unwrap(), s)
}

/// The command `c` of a page, run in `place`.
fn run(place: &Place, c: &Command) -> Result<(), String> {
    let mut here = place.here(c);
    let has = |f: &str| c.words.iter().any(|w| w == f);
    if has("--tls-cert") {
        certificate(&place.root.join("work"));
    }
    // (a folder that the page has the model in, and no other)
    if here.vars.iter().any(|(k, _)| k == "HF_HUB_CACHE") {
        std::fs::rename(place.root.join("hub"), place.root.join("data")).unwrap();
    }
    let words: Vec<String> = here.words.clone();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words[..] {
        ["serve", ..] => {
            // (named alone in a sentence: its model is the environment's)
            if words.len() == 1 {
                here.vars.push(("GLYD_MODEL".into(), MODEL.into()));
            }
            if !has("--port") && !has("--uds") {
                here.words.extend(["--port".into(), "0".into()]);
            }
            let up = place.up(&here)?;
            // (by the name the server says it has)
            let listed = up.good("GET", "/v1/models", None)?;
            let list: Value = listed.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str(b).ok()).ok_or(listed)?;
            up.chat(list["data"][0]["id"].as_str().unwrap_or_default())?;
            up.holds(&here)
        }
        ["service", ..] if words.get(1).is_none_or(|w| w.starts_with("--")) => {
            if !has("--port") {
                here.words.extend(["--port".into(), "0".into()]);
            }
            let up = place.up(&here)?;
            up.chat(MODEL)?;
            let body = json!({"model": MODEL, "messages": [{"role": "user", "content": "a question"}], "stream": false, "keep_alive": "10m", "options": {"num_predict": 4}});
            up.good("POST", "/api/chat", Some(body))?;
            up.holds(&here)
        }
        // (of the service that this account has installed)
        ["service", "install" | "restart"] => {
            let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
            let vars = [("GLYD_SERVICE_PORT".to_string(), port.to_string())];
            let mut said = place.well(&["service", "install"], &vars)?;
            if words[1] == "restart" {
                said = place.well(&words, &vars)?;
            }
            said.contains(&format!("http://127.0.0.1:{port}")).then_some(()).ok_or(said)
        }
        // (of the service that runs, with a model loaded)
        ["ps", ..] | ["stop", ..] | ["service", ..] => {
            let up = place.up(&Command { vars: vec![], words: ["service", "--port", "0"].map(String::from).to_vec() })?;
            up.chat(MODEL)?;
            let vars = [("GLYD_SERVICE_PORT".to_string(), up.port.to_string())];
            // (a model whose last reply has just gone out may be in use for a moment yet)
            let until = Instant::now() + Duration::from_secs(20);
            let said = loop {
                match place.well(&words, &vars) {
                    Err(_) if words[0] == "stop" && Instant::now() < until => std::thread::sleep(Duration::from_millis(200)),
                    said => break said?,
                }
            };
            let listed = place.well(&["ps"], &vars).is_ok_and(|s| s.contains(MODEL));
            match words[0] {
                "ps" if !said.contains(MODEL) => Err(format!("the model that is loaded is not listed: {said}")),
                "stop" if listed => Err(format!("the model is loaded still: {said}")),
                _ => Ok(()),
            }
        }
        ["run", ..] => ran(place, &here),
        ["bench", ..] => {
            place.well(&[&words[..], &["--loads", "short:1", "--runs", "1", "--warmup", "0", "--max-tokens", "4"]].concat(), &here.vars).map(|_| ())
        }
        ["rm", what] => {
            let kept = place.root.join("hub/models--tiny--random");
            // (the copy decoded from another program's file is what is taken out, and is made by a run)
            if what != MODEL {
                ran(place, &Command { vars: vec![], words: ["run", what, "-p", "a question"].map(String::from).to_vec() })?;
            }
            let said = place.well(&words, &here.vars)?;
            let file = if what == MODEL {
                None
            } else {
                Some(place.root.join(if what.starts_with("ollama:") { "home/.ollama/models/blobs" } else { "work/model.gguf" }))
            };
            match file {
                Some(f) if !f.exists() => Err(format!("{} is gone: {said}", f.display())),
                None if kept.exists() => Err(format!("{MODEL} is there still: {said}")),
                _ => Ok(()),
            }
        }
        _ => {
            let said = place.well(&words, &here.vars)?;
            let lists = |name: &str| said.contains(name).then_some(()).ok_or_else(|| format!("{name} is not listed:\n{said}"));
            match words[..] {
                ["ls"] => [MODEL, "ollama:small", "small-Q4_K_M.gguf"].into_iter().try_for_each(lists),
                ["cp", _, name] | ["create", name, ..] => place.well(&["show", name], &[]).map(|_| ()),
                ["batch", _, _, out] => {
                    let lines = std::fs::read_to_string(place.root.join("work").join(out)).unwrap_or_default();
                    (lines.lines().count() == 2).then_some(()).ok_or_else(|| format!("{lines}\n{said}"))
                }
                // (a folder of the person's own: its model is listed, and runs by its file's name)
                ["config", "set", "model_folders", folder] => {
                    put(&Path::new(folder).join("sub/own-Q4_K_M.gguf"), &model().gguf);
                    let listed = place.well(&["ls"], &[])?;
                    if !listed.contains("sub/own-Q4_K_M.gguf") {
                        return Err(format!("the folder's model is not listed: {listed}"));
                    }
                    ran(place, &Command { vars: vec![], words: ["run", "own-Q4_K_M", "-p", "a question"].map(String::from).to_vec() })
                }
                ["config", "set", key, value] => {
                    let shown = place.well(&["config", "show"], &[])?;
                    // (shown by the option's name, as `--keep-alive` is typed)
                    (shown.contains(&key.replace('_', "-")) && shown.contains(value)).then_some(()).ok_or(shown)
                }
                _ => Ok(()),
            }
        }
    }
}

/// `glyd run`: a prompt that is given or typed, and a reply. A random model may write no answer, which is said.
fn ran(place: &Place, here: &Command) -> Result<(), String> {
    let mut words: Vec<&str> = here.words.iter().map(String::as_str).collect();
    if !words.contains(&"--max-tokens") {
        words.extend(["--max-tokens", "16"]);
    }
    let given = words.iter().any(|w| ["-p", "--prompt"].contains(w));
    match place.once(&words, &here.vars, if given { "" } else { "a question\n" }) {
        (Some(0), _) => Ok(()),
        (Some(1), said) if NO_ANSWER.iter().any(|w| said.contains(w)) => Ok(()),
        (code, said) => Err(format!("ended with {code:?}:\n{said}")),
    }
}

/// Runs every command of a page that runs on the processor, and asks for its routes; what fails is said in full, each with its command.
fn all_of(name: &str) {
    let page = page(name);
    let mut wrong = Vec::new();
    for c in page.commands.iter().filter(|c| c.elsewhere().is_none()) {
        let t = Instant::now();
        let done = run(&Place::new(), c);
        println!("{name}: {}: {:.1} s{}", c.said(), t.elapsed().as_secs_f64(), if done.is_ok() { "" } else { ": WRONG" });
        wrong.extend(done.err().map(|why| format!("{}\n{why}", c.said())));
    }
    let place = Place::new();
    let served = place.up(&Command { vars: vec![], words: ["serve", MODEL, "--port", "0"].map(String::from).to_vec() }).unwrap();
    for r in page.routes.iter().map(String::as_str).chain(["/"]) {
        wrong.extend(served.route(r).err().map(|why| format!("{r}\n{why}")));
    }
    assert!(wrong.is_empty(), "{name}: {} wrong:\n\n{}", wrong.len(), wrong.join("\n\n"));
}

#[test]
fn what_the_page_for_ollama_says_runs() {
    all_of(PAGES[0].0);
}

#[test]
fn what_the_page_for_llama_cpp_says_runs() {
    all_of(PAGES[1].0);
}

#[test]
fn what_the_page_for_lm_studio_says_runs() {
    all_of(PAGES[2].0);
}

#[test]
fn what_the_page_for_vllm_says_runs() {
    all_of(PAGES[3].0);
}

/// The pages' commands that need a GPU (`Elsewhere::Gpu`), on this computer's: the GPU job runs it. The model is the logits checks' small dense one, with a small
/// block draft model and an adapter of its first layer.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn what_the_moving_pages_say_for_a_gpu() {
    let mut place = Place::new();
    place.gpu = true;
    let made = place.root.join("made");
    place.well(&["logitsmodel", "dense", &made.display().to_string(), "--servable", "--drafter"], &[]).unwrap();
    std::fs::rename(made.join("drafter"), place.root.join("work/drafter")).unwrap();
    let config: Value = serde_json::from_slice(&std::fs::read(made.join("config.json")).unwrap()).unwrap();
    let (hidden, rank) = (config["hidden_size"].as_u64().unwrap(), 4u64);
    let out = config["num_attention_heads"].as_u64().unwrap() * config["head_dim"].as_u64().unwrap();
    let small = |n: u64| (0..n).flat_map(|i| (((i * 37 % 19) as f32 - 9.0) * 1e-3).to_le_bytes()).collect::<Vec<u8>>();
    let at = |side: &str| format!("base_model.model.model.layers.0.self_attn.q_proj.lora_{side}.weight");
    let adapter = safetensors(&[(at("A"), "F32", vec![rank, hidden], small(rank * hidden)), (at("B"), "F32", vec![out, rank], small(out * rank))]);
    put(&place.root.join("work/adapter/adapter_model.safetensors"), &adapter);
    let said = json!({"peft_type": "LORA", "r": rank, "lora_alpha": 8, "target_modules": ["q_proj"], "bias": "none", "base_model_name_or_path": MODEL});
    put(&place.root.join("work/adapter/adapter_config.json"), said.to_string().as_bytes());
    let snapshot = place.root.join("hub/models--tiny--random/snapshots").join("c".repeat(40));
    std::fs::remove_dir_all(&snapshot).unwrap();
    std::fs::rename(&made, &snapshot).unwrap();
    let mut wrong = Vec::new();
    for (name, _) in PAGES {
        for c in page(name).commands.iter().filter(|c| c.elsewhere() == Some(Elsewhere::Gpu)) {
            println!("{name}: {}", c.said());
            wrong.extend(run(&place, c).err().map(|why| format!("{name}: {}\n{why}", c.said())));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}
