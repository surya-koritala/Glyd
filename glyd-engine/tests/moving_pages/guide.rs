//! The commands on all the other pages of the guide and in the README, run as they are written: each block of a page by a real bash, in a home of its own. What stands
//! in for the world is around them and not in them: `glyd` and `curl` are found first in the place's `bin` (a server started in a block goes on beside it, at a port the
//! system gives; the Hub is one on this computer with a small random model under every name the pages use). What is not run here is in `NOT_HERE`, with its reason and
//! the check that does run it, where one does. So a block or a command that is new on a page is tested from then on, and one that nobody has said anything of fails.

use super::run::{certificate, mode, put, Model, Place};
use super::{refusal, Command};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The repository's files that are pages of the guide's site, or its front door.
const BESIDE: [&str; 6] = ["README.md", "docs/serve-api.md", "docs/service.md", "docs/config.md", "docs/tray.md", "docs/backends.md"];

/// What runs a command that is not run here.
#[derive(Clone, Copy)]
enum By {
    /// A check of the repository's: a file, and words that it has.
    Check(&'static str, &'static str),
    /// Nothing: what it needs, no check of ours has.
    Nobody,
}

/// What is not run here: words of the block or the command, why, and what runs it.
const NOT_HERE: &[(&str, &str, By)] = &[
    ("getglyd.com/install.", "it installs a release into this account", By::Check(".github/workflows/release.yml", "scripts/person_installs.py")),
    ("scripts/install.sh | sh", "it installs a release into this account", By::Check(".github/workflows/release.yml", "scripts/person_installs.py")),
    ("glyd\\install.ps1", "Windows' PowerShell, and a stick with a release on it", By::Check("scripts/check_install_verify.sh", "GLYD_RELEASE_URL")),
    ("glyd/install.sh", "a stick with a release on it", By::Check("scripts/check_install_verify.sh", "GLYD_RELEASE_URL")),
    (".local/bin/glyd-engine", "it takes an installed release away", By::Check(".github/workflows/release.yml", "scripts/person_installs.py")),
    ("glyd update", "an installed release, and a later one", By::Check("code/walk.ts", "async update()")),
    ("glyd compress", "the program that is released, and not the engine alone", By::Check("tests/cli_codec.rs", "decompress")),
    ("glyd FILE -o", "the program that is released, and not the engine alone", By::Check("tests/cli_codec.rs", "\"-o\"")),
    ("glyd code", "a terminal or a browser, and Glyd Code", By::Check("code/walk.ts", "\"code\"")),
    ("glyd config keep", "a terminal: it asks", By::Check("glyd-engine/src/own_settings.rs", "#[test]")),
    ("docker ", "a container's image, which is made with a release", By::Check(".github/workflows/release.yml", "docker run --rm")),
    ("helm ", "a Kubernetes cluster", By::Check(".github/workflows/ci.yml", "helm lint")),
    ("kubectl ", "a Kubernetes cluster", By::Nobody),
    ("gcloud ", "an account with Google Cloud", By::Nobody),
    ("/v2/models/granite/infer", "a cluster with KServe", By::Nobody),
    ("evals/bin/", "Python's packages from the network, and a question set", By::Nobody),
    ("pip install", "Python's packages from the network", By::Nobody),
    ("litellm --config", "another program from the network", By::Nobody),
    ("claude mcp add", "Claude Code, which is not installed here", By::Nobody),
    ("git clone", "the network", By::Nobody),
    ("cargo ", "the repository's own build, which every check begins with", By::Check(".github/workflows/ci.yml", "cargo test")),
    ("addfamily", "the source tree that it writes into", By::Check("glyd-engine/src/addfamily.rs", "#[test]")),
    ("m1-gate.sh", "a graphics card, and an hour", By::Nobody),
    ("m2-gate.sh", "a graphics card, and an hour", By::Nobody),
    ("consumer_bench.sh", "a graphics card, and a folder of files", By::Nobody),
    ("--rate 1..32", "minutes of load, which a processor does not keep up with", By::Nobody),
    ("proxy.corp.example", "a company's proxy", By::Check("glyd-engine/tests/corporate_network.rs", "HTTPS_PROXY")),
    ("artifacts.corp.example", "a company's mirror", By::Check("glyd-engine/tests/corporate_network.rs", "HF_ENDPOINT")),
    (":hummingbird", "a graphics card, and a model with experts", By::Nobody),
    ("qwen3.8-flash-next", "a graphics card, and a download of many gigabytes", By::Nobody),
    ("image_url", "a model that reads pictures", By::Check("scripts/ci_serve_images.sh", "image")),
    ("audio/transcriptions", "a model that hears", By::Nobody),
    ("--calibrate", "a graphics card", By::Nobody),
    ("--exact-replies", "a graphics card", By::Nobody),
    ("--weights-dir", "a graphics card", By::Nobody),
    ("--machine rtx4060-laptop", "a build with the kernels for drivers of CUDA 12, as the released ones are", By::Nobody),
    ("connect codex --check", "a model that calls tools, which a random one does not", By::Nobody),
    ("connect TOOL --check", "a model that calls tools, which a random one does not", By::Nobody),
    ("--lora", "a graphics card", By::Check("glyd-engine/tests/moving_pages/run.rs", "adapter_model.safetensors")),
    ("glyd tune", "a graphics card", By::Nobody),
    ("glyd preflight", "a graphics card", By::Nobody),
    ("--load-mode stream", "a second computer with the weights", By::Nobody),
    ("glyd kv ", "a graphics card, and a server with a folder for the files", By::Nobody),
    ("glyd cluster", "two computers", By::Check("tests/clients/cluster_up.py", "cluster")),
    ("starlings ", "two computers", By::Check(".github/workflows/ci.yml", "starlings-cli")),
    ("127.0.0.1:9750", "a cluster that runs", By::Check("tests/clients/cluster_check.py", "chat/completions")),
    ("127.0.0.1:9749", "a cluster that runs", By::Check("tests/clients/cluster_check.py", "chat/completions")),
    ("--group-leader", "two computers with graphics cards", By::Nobody),
    ("CUDA_VISIBLE_DEVICES=0,1", "two graphics cards", By::Nobody),
    ("--devices GPUS", "two graphics cards", By::Nobody),
];

/// A command or a block of a page.
#[derive(Clone, Debug)]
struct Said {
    page: String,
    line: usize,
    /// The block's language; none for a command in a sentence or a table.
    lang: Option<String>,
    text: String,
}

/// The blocks that are typed into a shell, and the commands of Glyd's in the sentences.
fn said_on(page: &str, text: &str) -> Vec<Said> {
    let of = |line: usize, lang: Option<&str>, text: String| Said { page: page.into(), line, lang: lang.map(str::to_string), text };
    let (mut out, mut block): (Vec<Said>, Option<Said>) = (Vec::new(), None);
    for (i, line) in text.lines().enumerate() {
        if let Some(lang) = line.trim_start().strip_prefix("```") {
            match block.take() {
                Some(b) => out.extend(Some(b).filter(|b| ["bash", "sh", "powershell"].contains(&b.lang.as_deref().unwrap_or("")))),
                None => block = Some(of(i + 1, Some(lang.trim()), String::new())),
            }
            continue;
        }
        if let Some(b) = &mut block {
            b.text.push_str(line);
            b.text.push('\n');
            continue;
        }
        // (what Glyd says is no command: `glyd run: ...`, `glyd 0.38.0 is out`)
        let is_one = |p: &&str| Command::read(p).is_some_and(|c| c.words[0].starts_with(|a: char| a.is_ascii_alphabetic()) && !c.words[0].ends_with(':'));
        for piece in line.split('`').skip(1).step_by(2).filter(is_one) {
            if !out.iter().any(|s| s.lang.is_none() && s.text == *piece) {
                out.push(of(i + 1, None, piece.to_string()));
            }
        }
    }
    out
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

/// Every page but the four that `run.rs` runs command by command.
fn pages() -> Vec<(String, String)> {
    let guide = root().join("docs/guide/src");
    let mut all: Vec<(String, String)> = Vec::new();
    for e in std::fs::read_dir(&guide).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(".md") && name != "SUMMARY.md" && !super::PAGES.iter().any(|(p, _)| *p == name) {
            all.push((format!("docs/guide/src/{name}"), std::fs::read_to_string(e.path()).unwrap()));
        }
    }
    all.extend(BESIDE.iter().map(|p| (p.to_string(), std::fs::read_to_string(root().join(p)).unwrap())));
    all.sort();
    all
}

fn all_said() -> Vec<Said> {
    pages().iter().flat_map(|(name, text)| said_on(name, text)).collect()
}

/// Commands in sentences that are named by a part of them: the sentence says what comes after.
const NAMED_BY_A_PART: [&str; 6] = [
    "glyd service pin",
    "glyd config set",
    "glyd fit MODEL --fleet",
    "glyd fit --fleet --measured NAME=http://HOST:PORT",
    "glyd serve MODEL --host 0.0.0.0",
    "glyd serve MODEL --host ADDRESS",
];

/// Whether a person types `s` as it stands: a block, or a command in a sentence that has more than its name, no mark that stands for a choice or for more words (`[--json]`,
/// `...`), and its last flag's value.
fn is_typed(s: &Said) -> bool {
    let words: Vec<&str> = s.text.split_whitespace().collect();
    let flag = words.last().and_then(|w| w.strip_prefix("--")).and_then(|n| glyd_engine::cmdtable::FLAGS.iter().find(|f| f.is(n)));
    let whole = flag.is_none_or(|f| f.value.is_empty());
    s.lang.is_some() || words.len() > 2 && whole && !["...", "…", "[", " | "].iter().any(|m| s.text.contains(m)) && !NAMED_BY_A_PART.contains(&s.text.as_str())
}

fn not_here(s: &Said) -> Option<&'static (&'static str, &'static str, By)> {
    NOT_HERE.iter().find(|(words, ..)| s.text.contains(words))
}

/// What a page's words in capitals stand for, in this place: whole phrases first.
const STANDS: &[(&str, &str)] = &[
    ("config set KEY VALUE", "config set context 4096"),
    ("http://HOST:PORT", "http://127.0.0.1:8000"),
    ("--port N", "--port 8000"),
    ("--context N", "--context 4096"),
    ("--machine M", "--machine rtx4080s"),
    ("--machine FILE", "tiny/random --machine machine.json"),
    ("--tls-ca FILE", "openai --port 8000 --tls-ca ca.pem"),
    ("--host ADDRESS", "--host 127.0.0.1"),
    ("--kv-host-memory GIB", "--kv-host-memory 1"),
    ("--kv-file-dir DIR", "--kv-file-dir kept"),
    ("--weights-dir DIR", "--weights-dir kept"),
    ("connect TOOL", "connect codex"),
    ("create NAME", "create mine"),
    ("serve NAME", "serve tiny/random"),
    ("rm NAME", "rm tiny/random"),
    ("./NAME", "./model.gguf"),
    ("MODEL", "tiny/random"),
    ("ORG/NAME-GGUF", "tiny/files-GGUF"),
    ("ORG/NAME", "tiny/random"),
    ("REPO", "tiny/files-GGUF"),
    ("FILE.gguf", "model.gguf"),
    ("LEVEL", "wren"),
    ("KEY", "a-key-of-the-test"),
    ("ENGINES-KEY", "a-key-of-the-test"),
    ("OUT", "out"),
    ("N", "2"),
];

/// `text` with what stands for something in its place: a word of its own, not a part of one.
fn filled(text: &str) -> String {
    let part = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let mut out = text.to_string();
    for (word, is) in STANDS {
        let mut from = 0;
        while let Some(at) = out[from..].find(word).map(|i| i + from) {
            let end = at + word.len();
            let alone = !(word.starts_with(part) && out[..at].ends_with(part)) && !out[end..].starts_with(part) && !out[..at].ends_with(['$', '{']);
            if alone {
                out.replace_range(at..end, is);
            }
            from = if alone { at + is.len() } else { end };
        }
    }
    out
}

// ---- the world around a block ----------------------------------------------------------------------------------------------------------------------

/// `glyd` as it is typed. A server goes on beside the block once it answers; a chat is asked one question.
const GLYD: &str = r##"#!/bin/bash
args=("$@") server= asked= socket=
port() { [ -f "$ROOT/port.$1" ] && cat "$ROOT/port.$1" || echo "$1"; }
case "$1" in
  serve) server=8000 ;;
  render) server=8001 ;;
  service) case "${2:-}" in "" | -*) server=11434 ;; esac ;;
esac
for ((i = 0; i < $#; i++)); do
  case "${args[i]}" in
    --port) asked=${args[i + 1]}; args[i + 1]=$(port "$asked") ;;
    --uds) socket=${args[i + 1]} ;;
    10.0.0.5) args[i]=127.0.0.1 ;;
    http://10.0.0.5:8000 | http://127.0.0.1:8000) args[i]=http://127.0.0.1:$(port 8000) ;;
  esac
done
if [ -n "$server" ]; then
  [ -n "$asked$socket" ] || args+=(--port "$(port $server)")
  # (named in a sentence with no model: its model is the environment's)
  case "$1 ${2:---}" in "serve --"*) export GLYD_MODEL=tiny/random ;; esac
  to=(http://127.0.0.1:$(port "${asked:-$server}")/ready)
  case "$*" in *--tls-cert*) to=(-k "${to/http:/https:}") ;; esac
  [ -z "$socket" ] || to=(--unix-socket "$socket" http://localhost/ready)
  # (the one that this block started before is ended first, as with Ctrl-C)
  before="$ROOT/pid.${asked:-$server}"
  if [ -f "$before" ]; then kill "$(cat "$before")"; while kill -0 "$(cat "$before")" 2> /dev/null; do sleep 0.05; done; fi
  "$GLYD_HERE" "${args[@]}" > "$ROOT/up.log" 2>&1 < /dev/null &
  pid=$!
  echo $pid >> "$ROOT/pids"
  echo $pid > "$before"
  for ((i = 0; i < 1200; i++)); do
    "$CURL_HERE" -sf -o /dev/null -H "Authorization: Bearer ${GLYD_API_KEY:-}" "${to[@]}" && exit 0
    # (a server with a client's certificate asked for answers nobody without one)
    case "$*" in *--tls-client-ca*) grep -q 'served at\|listening on' "$ROOT/up.log" && exit 0 ;; esac
    kill -0 $pid 2> /dev/null || break
    sleep 0.05
  done
  echo "it does not serve:"; cat "$ROOT/up.log"; exit 1
fi
case "$1" in
  run)
    case "$*" in *--max-tokens*) ;; *) args+=(--max-tokens 8) ;; esac
    said=$(echo "a question" | "$GLYD_HERE" "${args[@]}" 2>&1); code=$?
    echo "$said"
    # (a random model may write no answer, which is said)
    case "$said" in *"The model sent no answer"* | *"The model was still thinking"*) exit 0 ;; esac
    exit $code ;;
  doctor)
    # (a computer with no graphics card has something to mend, and the status says so)
    "$GLYD_HERE" "${args[@]}"; [ $? -le 1 ]; exit ;;
  connect)
    # (the one that was started here, and none of another port)
    case "$*" in *--port*) ;; *) args+=(--port "$(port 11434)") ;; esac ;;
esac
exec "$GLYD_HERE" "${args[@]}"
"##;

/// `curl` as it is typed, to the ports that the servers here have. An answer that is a refusal is a fault.
const CURL: &str = r##"#!/bin/bash
args=()
for a; do
  for p in 8000 8001 8080 11434; do a=${a//127.0.0.1:$p/127.0.0.1:$(cat "$ROOT/port.$p")}; a=${a//localhost:$p/127.0.0.1:$(cat "$ROOT/port.$p")}; done
  args+=("${a//my-host:8000/localhost:$(cat "$ROOT/port.8000")}")
done
exec "$CURL_HERE" --fail-with-body --max-time 120 "${args[@]}"
"##;

/// A Hub on this computer, which has the small model under every name: as GGUF files where the name ends so, else as a release.
struct Hub {
    port: u16,
}

fn hub() -> Hub {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            std::thread::spawn(move || answer(s));
        }
    });
    Hub { port }
}

/// The model under every name: one that calls tools, and has as long a context as the pages ask for.
fn model() -> &'static Model {
    static MADE: OnceLock<Model> = OnceLock::new();
    MADE.get_or_init(|| Model::of(glyd_engine::gguf::made::long_model(include_str!("../fixtures/chat_qwen35_tools.jinja"))))
}

/// The files of the repo `name`.
fn files(name: &str) -> Vec<(String, Vec<u8>)> {
    let m = model();
    match name.ends_with("-GGUF") {
        true => vec![(format!("{}-Q4_K_M.gguf", name.rsplit('/').next().unwrap().trim_end_matches("-GGUF")), m.gguf.clone())],
        false => m.release.clone(),
    }
}

fn answer(mut s: TcpStream) {
    use sha2::Digest;
    let mut r = BufReader::new(glyd_engine::os::another(&s).unwrap());
    loop {
        let (mut first, mut range) = (String::new(), None);
        if r.read_line(&mut first).unwrap_or(0) == 0 {
            return;
        }
        loop {
            let mut line = String::new();
            if r.read_line(&mut line).unwrap_or(0) == 0 {
                return;
            }
            if let Some(at) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                let (a, b) = at.trim().split_once('-').unwrap();
                range = Some((a.parse::<usize>().unwrap(), b.parse::<usize>().ok()));
            }
            if line.trim().is_empty() {
                break;
            }
        }
        let path = first.split(' ').nth(1).unwrap_or("").split('?').next().unwrap().to_string();
        let commit = "c".repeat(40);
        let of = path.strip_prefix("/api/models/").map(|p| p.split("/revision/").next().unwrap().to_string());
        let body = match &of {
            Some(name) => {
                let list: Vec<serde_json::Value> = files(name)
                    .iter()
                    .map(|(f, b)| {
                        let sha: String = sha2::Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect();
                        let mut v = serde_json::json!({"rfilename": f, "size": b.len(), "blobId": &sha[..40]});
                        if f.ends_with(".safetensors") || f.ends_with(".gguf") {
                            v["lfs"] = serde_json::json!({"sha256": sha, "size": b.len()});
                        }
                        v
                    })
                    .collect();
                Some(serde_json::json!({"id": name, "sha": commit, "gated": false, "siblings": list}).to_string().into_bytes())
            }
            None => path.split_once("/resolve/").and_then(|(name, rest)| {
                let file = rest.split_once('/')?.1;
                files(name.trim_start_matches('/')).into_iter().find(|(f, _)| f == file).map(|(_, b)| b)
            }),
        };
        let Some(body) = body else {
            let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
            continue;
        };
        let (status, extra, piece) = match range {
            Some((a, b)) => {
                let b = b.unwrap_or(usize::MAX).min(body.len() - 1);
                ("206 Partial Content", format!("Content-Range: bytes {a}-{b}/{}\r\n", body.len()), &body[a..=b])
            }
            None => ("200 OK", String::new(), &body[..]),
        };
        let head = format!("HTTP/1.1 {status}\r\nX-Repo-Commit: {commit}\r\nContent-Length: {}\r\n{extra}\r\n", piece.len());
        if s.write_all(head.as_bytes()).is_err() || !first.starts_with("HEAD") && s.write_all(piece).is_err() {
            return;
        }
    }
}

/// A place for a block: `run.rs`'s, with the programs in front of it and what the pages have a person keep in the folder they work in.
struct World {
    place: Place,
    vars: BTreeMap<String, String>,
}

impl Drop for World {
    fn drop(&mut self) {
        let pids = std::fs::read_to_string(self.place.root.join("pids")).unwrap_or_default();
        for pid in pids.lines().filter_map(|p| p.trim().parse().ok()) {
            super::run::end(pid, || !Path::new(&format!("/proc/{pid}/exe")).exists());
        }
    }
}

impl World {
    fn new(hub: &Hub) -> World {
        let place = Place::new();
        let root = place.root.clone();
        for (name, text) in [("glyd", GLYD), ("curl", CURL)] {
            put(&root.join("bin").join(name), text.as_bytes());
            mode(&root.join("bin").join(name), 0o755);
        }
        // (`glyd` again, as its other name: the pages of the build have it)
        std::fs::copy(root.join("bin/glyd"), root.join("bin/glyd-engine")).unwrap();
        for asked in [8000, 8001, 8080, 11434] {
            let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
            put(&root.join(format!("port.{asked}")), port.to_string().as_bytes());
        }
        let work = root.join("work");
        std::fs::copy(work.join("in.jsonl"), work.join("requests.jsonl")).unwrap();
        // (what the pages have a person bring: a certificate, which is its own authority here; a folder; and a computer described in a file)
        certificate(&work);
        for (is, named) in [("cert.pem", "server.pem"), ("key.pem", "server-key.pem"), ("cert.pem", "ca.pem"), ("cert.pem", "clients-ca.pem")] {
            std::fs::copy(work.join(is), work.join(named)).unwrap();
        }
        std::fs::create_dir(work.join("kept")).unwrap();
        put(&work.join("machine.json"), MACHINE.as_bytes());
        // (the Hub's cache where it is when nothing says another place: the pages name it)
        std::fs::remove_dir_all(root.join("hub")).unwrap();
        for name in ["tiny/random", "tiny/files-GGUF"] {
            let at = root.join("home/.cache/huggingface/hub").join(format!("models--{}", name.replace('/', "--")));
            put(&at.join("refs/main"), "c".repeat(40).as_bytes());
            files(name).iter().for_each(|(f, b)| put(&at.join("snapshots").join("c".repeat(40)).join(f), b));
        }
        put(&work.join("model.gguf"), &model().gguf);
        let real = std::env::split_paths(&std::env::var_os("PATH").unwrap()).map(|d| d.join("curl")).find(|p| p.is_file()).expect("curl");
        let vars = [
            ("ROOT", root.display().to_string()),
            ("GLYD_HERE", env!("CARGO_BIN_EXE_glyd-engine").to_string()),
            ("CURL_HERE", real.display().to_string()),
            ("HF_ENDPOINT", format!("http://127.0.0.1:{}", hub.port)),
            ("GLYD_SERVICE_PORT", std::fs::read_to_string(root.join("port.11434")).unwrap()),
            ("GLYD_NO_START", "1".into()),
        ];
        World { vars: vars.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), place }
    }

    /// `text` in this place's shell, at its first fault's end: how it ended and what it said.
    fn types(&self, text: &str) -> (Option<i32>, String) {
        let root = &self.place.root;
        put(&root.join("block.sh"), format!("set -eo pipefail\n{text}\n").as_bytes());
        let log = std::fs::File::create(root.join("block.log")).unwrap();
        let mut c = self.place.command(Path::new("/bin/bash"), &[&root.join("block.sh").display().to_string()], &[]);
        c.env_remove("HF_HUB_OFFLINE")
            .env_remove("HF_HUB_CACHE")
            .env_remove("XDG_CACHE_HOME")
            .envs(&self.vars)
            .stdin(Stdio::null())
            .stdout(log.try_clone().unwrap())
            .stderr(log);
        let mut child = c.spawn().unwrap();
        let until = Instant::now() + Duration::from_secs(240);
        let code = loop {
            match child.try_wait().unwrap() {
                Some(s) => break s.code(),
                None if Instant::now() > until => {
                    super::run::end(child.id() as i32, || child.try_wait().unwrap().is_some());
                    let _ = child.wait();
                    break None;
                }
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        };
        (code, String::from_utf8_lossy(&std::fs::read(root.join("block.log")).unwrap()).into_owned())
    }
}

/// A computer as `glyd fit --machine FILE` reads one.
const MACHINE: &str = r#"{"name": "mine", "gpus": [{"name": "NVIDIA GeForce RTX 4080 SUPER", "cc": [8, 9], "total_gib": 16, "free_gib": 15, "driver": 13000}], "ram_free_gib": 32}"#;

/// What has to be there before `text`: a server it asks, which the page has started in an earlier block, and a service with a model in it.
fn before(text: &str) -> String {
    let mut out = String::new();
    let has = |all: &[&str]| all.iter().any(|w| text.contains(w));
    if has(&["127.0.0.1:8000", "localhost:8000", "--port 8000 --tls-ca"]) && !has(&["glyd serve"]) {
        let tls = if has(&["--tls-ca "]) { " --tls-cert server.pem --tls-key server-key.pem" } else { "" };
        out.push_str(&format!("glyd serve tiny/random{tls}\n"));
    }
    let of_a_service =
        ["localhost:11434", "127.0.0.1:11434", "glyd ps", "glyd stop", "glyd service pin", "glyd service unpin", "glyd service sleep", "glyd service wake"];
    if (has(&of_a_service) || has(&["glyd connect "]) && !has(&["--port 8000"])) && !has(&["glyd service\n"]) {
        out.push_str(if has(&["glyd service sleep", "glyd service wake"]) { "glyd service --sleep-memory 1\n" } else { "glyd service\n" });
    }
    // (with a model in it, by a question that goes through it)
    if has(&["glyd service sleep", "glyd service wake", "glyd stop"]) {
        out.push_str("glyd run tiny/random -p hello\n");
    }
    if has(&["glyd service start", "glyd service restart", "glyd service stop", "glyd service uninstall"]) {
        out.push_str("glyd service install\n");
    }
    if has(&["--disconnect", "connect codex --check"]) {
        out.push_str("glyd connect codex --write\n");
    }
    if let Some(name) = text.split("glyd rm ").nth(1).and_then(|r| r.split_whitespace().next()).filter(|_| !has(&["glyd pull"])) {
        out.push_str(&match name.ends_with(".gguf") {
            true => format!("glyd run {name} -p hello\n"),
            false => format!("glyd pull {name}\n"),
        });
    }
    if has(&["tar -xf granite"]) {
        out.push_str("glyd pull granite4.2:3b\n(cd ~/.cache/huggingface/hub; tar -cf ~/../work/granite-4.2-3b.tar models--ibm*; rm -r models--ibm*)\n");
    }
    out
}

/// Runs `s` in a world of its own. Err: what went wrong, with all that was said.
fn runs(s: &Said, hub: &Hub) -> Result<(), String> {
    let text = filled(&s.text);
    let world = World::new(hub);
    let (code, said) = world.types(&format!("{}{text}", before(&text)));
    (code == Some(0)).then_some(()).ok_or_else(|| {
        let tail: String = said.chars().rev().take(3000).collect::<Vec<_>>().into_iter().rev().collect();
        format!("{}:{}: ended with {code:?}\n{}\n----\n{tail}", s.page, s.line, text.trim_end())
    })
}

/// Every command of Glyd's on the pages is one this glyd takes, and every entry of `NOT_HERE` is of something that is there, run by a check that is there.
#[test]
fn the_commands_of_every_page_are_taken() {
    let all = all_said();
    assert!(all.len() > 150, "{} commands read", all.len());
    let mut wrong = Vec::new();
    for s in &all {
        // (the lines of a block, those that go on with a backslash as one)
        let whole = s.text.replace("\\\n", " ");
        for line in whole.lines() {
            let line = line.split(" #").next().unwrap().trim();
            let mut words = line.split_whitespace().filter(|w| !w.contains('='));
            // (the commands of the released program and of a cluster, which read their own words; and those whose words are another command's)
            let apart = ["cluster", "compress", "decompress", "help", "--version", "FILE", "config", "render"];
            let of_glyd = words.next() == Some("glyd") && !words.next().is_some_and(|w| apart.contains(&w));
            if let (true, Some(c)) = (of_glyd && !line.contains(['|', '<', '$', '…']) && !line.contains("..."), Command::read(line)) {
                wrong.extend(refusal(&c).map(|why| format!("{}:{}: {line}: {why}", s.page, s.line)));
            }
        }
    }
    for (words, why, by) in NOT_HERE {
        if !all.iter().any(|s| s.text.contains(words)) {
            wrong.push(format!("no page has {words} ({why})"));
        }
        if let By::Check(file, has) = by {
            let there = std::fs::read_to_string(root().join(file)).unwrap_or_default();
            if !there.contains(has) {
                wrong.push(format!("{words}: {file} has no {has:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// Everything on the pages that can be run on a processor is, a few blocks side by side. `GLYD_PAGE` names a part of a page's path, to run that one alone.
#[test]
fn what_every_page_says_runs() {
    let only = std::env::var("GLYD_PAGE").unwrap_or_default();
    let all: Vec<Said> = all_said().into_iter().filter(|s| s.page.contains(&only)).collect();
    let (typed, names): (Vec<&Said>, Vec<&Said>) = all.iter().partition(|s| is_typed(s));
    let (here, not): (Vec<&Said>, Vec<&Said>) = typed.into_iter().partition(|s| not_here(s).is_none());
    for s in &not {
        let (_, why, by) = not_here(s).unwrap();
        let by = match by {
            By::Check(file, _) => format!("run by {file}"),
            By::Nobody => "run by no check".into(),
        };
        println!("not run here: {}:{}: {} ({why}; {by})", s.page, s.line, s.text.lines().next().unwrap_or(""));
    }
    let (hub, next, wrong) = (hub(), AtomicUsize::new(0), Mutex::new(Vec::new()));
    let hub = Arc::new(hub);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some(s) = here.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let t = Instant::now();
                    let done = runs(s, &hub);
                    let first = s.text.lines().next().unwrap_or("");
                    println!("{}:{}: {first}: {:.1} s{}", s.page, s.line, t.elapsed().as_secs_f64(), if done.is_ok() { "" } else { ": WRONG" });
                    wrong.lock().unwrap().extend(done.err());
                }
            });
        }
    });
    let wrong = wrong.into_inner().unwrap();
    println!("{} run, {} not run here, {} names and forms of commands, which are read alone", here.len(), not.len(), names.len());
    assert!(wrong.is_empty(), "{} wrong:\n\n{}", wrong.len(), wrong.join("\n\n"));
}
