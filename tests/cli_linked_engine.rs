//! `glyd` with the engine linked (the `engine` feature: cargo test -p glyd --features engine --test cli_linked_engine): the model commands run inside this program,
//! with no `glyd-engine` on PATH, and a link named glyd-engine to it is the engine's old command line.
#![cfg(all(unix, feature = "engine", feature = "deflate"))]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Mutex;

/// Copying the program and starting a program must not happen at the same time in this process: a start's child holds every file the process has open until it
/// execs, so a copy still being written is in it, and the program a test has just copied then cannot be started ("Text file busy"), a race the tests of one file run side
/// by side meet. Each copy, and each start (not the wait for its end), holds this.
static COPY_OR_START: Mutex<()> = Mutex::new(());

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// The folder of an install, taken away when the test ends: it holds a copy of the program (tens of megabytes), and a run of the file leaves five.
struct Install(PathBuf);

impl std::ops::Deref for Install {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Install {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// This program copied into a folder of its own (an install's `~/.local/share/glyd/cli`), with nothing else beside it.
fn install(name: &str) -> Install {
    let d = std::env::temp_dir().join(format!("glyd-linked-test-{}-{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    let d = Install(d);
    let _held = COPY_OR_START.lock().unwrap_or_else(|e| e.into_inner());
    fs::copy(env!("CARGO_BIN_EXE_glyd"), d.join("glyd")).unwrap();
    d
}

fn run(exe: &Path, args: &[&str], home: &Path, env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(exe);
    c.args(args)
        .env_clear()
        .env("PATH", "/nonexistent")
        .env("HOME", home)
        .env("HF_HOME", home.join("hf"))
        .env("GLYD_CACHE", home.join("cache"))
        .env("GLYD_NO_UPDATE_CHECK", "1");
    for (k, v) in env {
        c.env(k, v);
    }
    // (what `output` does: nothing to read from, the two outputs taken)
    c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let child = {
        let _held = COPY_OR_START.lock().unwrap_or_else(|e| e.into_inner());
        c.spawn().unwrap()
    };
    child.wait_with_output().unwrap()
}

#[test]
fn the_engine_is_in_the_program_and_the_version_says_so() {
    let d = install("version");
    let o = run(&d.join("glyd"), &["--version"], &d, &[]);
    let out = text(&o.stdout);
    assert!(out.starts_with("glyd ") && out.contains("engine: linked"), "{out}");
}

#[test]
fn model_commands_run_with_no_engine_program_anywhere() {
    let d = install("commands");
    // `fit` with a machine that is not one: the engine's own refusal, said as glyd's (it was "Unknown option")
    let o = run(&d.join("glyd"), &["fit", "Qwen/Qwen3-8B", "--machine", "no-such-machine"], &d, &[]);
    let err = text(&o.stderr);
    assert!(err.contains("not a preset and not a file") && !err.contains("Unknown option") && !err.contains("the engine is not here"), "{err}");
    assert!(err.contains("rtx4080s"), "{err}"); // (the presets)
                                                // `doctor` answers from the engine, without a GPU
    let o = run(&d.join("glyd"), &["doctor"], &d, &[]);
    assert!(text(&o.stdout).starts_with("glyd engine "), "{}{}", text(&o.stdout), text(&o.stderr));
}

#[test]
fn a_link_named_glyd_engine_is_the_engines_old_command_line() {
    let d = install("alias");
    symlink("glyd", d.join("glyd-engine")).unwrap();
    let o = run(&d.join("glyd-engine"), &["--version"], &d, &[]);
    assert_eq!(text(&o.stdout).trim(), format!("glyd-engine {}", env!("CARGO_PKG_VERSION")), "{}", text(&o.stderr));
    // with no words at all it is the engine's usage, not the compression program's
    let o = run(&d.join("glyd-engine"), &[], &d, &[]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).contains("usage: glyd-engine run MODEL"), "{}", text(&o.stderr));
}

#[test]
fn the_help_the_man_page_and_the_flag_refusals_are_made_from_the_command_table() {
    let d = install("table");
    let g = d.join("glyd");
    // glyd help COMMAND, and the command's --help, say the table's page (then the engine's options)
    let o = run(&g, &["help", "fit"], &d, &[]);
    assert!(text(&o.stdout).starts_with("Usage: glyd fit MODEL[:LEVEL]") && text(&o.stdout).contains("--machine NAME|FILE"), "{}", text(&o.stdout));
    let o = run(&g, &["ps", "--help"], &d, &[]);
    assert!(text(&o.stdout).starts_with("Usage: glyd ps") && text(&o.stdout).contains("Every option of the engine:"), "{}", text(&o.stdout));
    // the manual page is the table's, and the one in docs/ is it
    let o = run(&g, &["man"], &d, &[]);
    assert_eq!(text(&o.stdout), fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/docs/glyd.1")).unwrap());
    // a flag a command does not take is refused, naming the commands that take it
    let o = run(&g, &["run", "granite4.2:3b", "--json"], &d, &[]);
    assert_eq!(o.status.code(), Some(1));
    assert!(
        text(&o.stderr).contains("--json is not a flag of this command") && text(&o.stderr).contains("ls, ps, service, config, fit, doctor"),
        "{}",
        text(&o.stderr)
    );
    let o = run(&g, &["ls", "--machine", "h100"], &d, &[]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).contains("fit, doctor, bench"), "{}", text(&o.stderr));
    // every flag of another command, as the command's own name says it once (it was `glyd: glyd run: ...`), before anything is downloaded or started
    for (words, says) in [
        (&["fit", "ibm-granite/granite-4.2-3b", "--port", "8000"][..], "glyd fit: --port is not a flag of this command ("),
        (&["run", "ibm-granite/granite-4.2-3b", "--users", "4", "--prompt", "hi"][..], "glyd run: --users is not a flag of this command ("),
        (&["pull", "ibm-granite/granite-4.2-3b", "--context", "4096"][..], "glyd pull: --context is not a flag of this command ("),
        (&["ls", "--lora", "a=b"][..], "glyd ls: --lora is not a flag of this command ("),
    ] {
        let o = run(&g, words, &d, &[("GLYD_OFFLINE", "1")]);
        assert_eq!(o.status.code(), Some(1), "{words:?}: {}", text(&o.stderr));
        assert!(text(&o.stderr).starts_with(says) && text(&o.stderr).contains("Those that take it: "), "{words:?}: {}", text(&o.stderr));
        assert!(text(&o.stdout).is_empty(), "{words:?}");
    }
    // a flag that nothing reads is refused by every command before anything starts, with the nearest flag: exit 1, as the guide's table of exit codes says
    for c in ["run", "serve", "service", "fit", "prepare", "pull", "ls", "doctor"] {
        let o = run(&g, &[c, "granite4.2:3b", "--exact-reply"], &d, &[]);
        assert_eq!(o.status.code(), Some(1), "{c}");
        let said = format!(
            "glyd {c}: --exact-reply is not a flag of this command, nor of any other, and nothing was started. Did you mean --exact-replies? glyd help {c} lists this command's flags\n"
        );
        assert_eq!((text(&o.stderr), text(&o.stdout)), (said, String::new()), "{c}");
    }
    // and `ls --json` is JSON
    let o = run(&g, &["ls", "--json"], &d, &[]);
    assert!(text(&o.stdout).starts_with("{\"models\":["), "{}", text(&o.stdout));
}

/// Exact replies are not held on the CPU backend: `serve` is refused before it listens, whichever way the setting is given (the flag, its variable, the config
/// file), and `run` with the flag; the words name the backend and what to leave out. A model whose weights are not there: without the setting the refusal is
/// another.
#[test]
fn exact_replies_on_the_cpu_are_refused_by_the_flag_the_variable_and_the_file() {
    let d = install("exact");
    let g = d.join("glyd");
    let m = d.join("model");
    fs::create_dir_all(&m).unwrap();
    fs::write(
        m.join("config.json"),
        r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "intermediate_size": 128, "vocab_size": 256, "rms_norm_eps": 1e-06, "rope_theta": 1000000, "max_position_embeddings": 2048,
        "tie_word_embeddings": false}"#,
    )
    .unwrap();
    let file = d.join("exact.toml");
    fs::write(&file, "[global]\nexact_replies = true\n").unwrap();
    let (m, file) = (m.to_str().unwrap(), file.to_str().unwrap());
    let refused = |words: &[&str], env: &[(&str, &str)]| {
        let o = run(&g, words, &d, &[&[("GLYD_OFFLINE", "1")][..], env].concat());
        let said = format!("{}{}", text(&o.stdout), text(&o.stderr));
        assert!(!o.status.success() && !said.contains("is served at"), "{words:?} {env:?}: {said}");
        said.contains("exact replies (--exact-replies) are not held on the CPU backend") && said.contains("Leave out --exact-replies")
    };
    assert!(refused(&["serve", m, "--device", "cpu", "--exact-replies"], &[]));
    assert!(refused(&["serve", m, "--device", "cpu"], &[("GLYD_EXACT_REPLIES", "1")]));
    assert!(refused(&["serve", m, "--device", "cpu", "--config", file], &[]));
    assert!(refused(&["run", m, "--device", "cpu", "--exact-replies", "--prompt", "hi"], &[]));
    assert!(!refused(&["serve", m, "--device", "cpu"], &[]));
}

#[test]
fn the_names_are_listed_and_an_update_that_cannot_be_fetched_says_why() {
    let d = install("names");
    let g = d.join("glyd");
    let o = run(&g, &["names"], &d, &[]);
    let out = text(&o.stdout);
    assert!(out.contains("granite4.2:3b *") && out.contains("google/gemma-4-12B-it") && out.contains("(older)") && out.contains("deepseek:v4-flash"), "{out}");
    // the recent names first, the older ones after, on whatever day this runs (the window moves with the date): none that is not marked older follows one that is
    let rows: Vec<&str> = out.lines().filter(|l| l.contains('/')).collect();
    let first_older = rows.iter().position(|l| l.contains("(older)")).unwrap();
    assert!(rows[first_older..].iter().all(|l| l.contains("(older)")), "the recent names first: {out}");
    let o = run(&g, &["names", "--json"], &d, &[]);
    assert!(text(&o.stdout).starts_with("{\"families\":[") || text(&o.stdout).contains("\"updated\":\"2026-"), "{}", text(&o.stdout));
    // offline (HF_HUB_OFFLINE): nothing is fetched, and a name that is none does not try
    let o = run(&g, &["names", "update"], &d, &[("HF_HUB_OFFLINE", "1")]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).contains("offline (HF_HUB_OFFLINE): nothing is fetched"), "{}", text(&o.stderr));
    let o = run(&g, &["pull", "nosuchmodel"], &d, &[("HF_HUB_OFFLINE", "1")]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).contains("no such model name"), "{}", text(&o.stderr));
}

/// `glyd cluster WORDS` in a state directory of the test's: the program's output and whether it succeeded.
fn cluster(exe: &Path, home: &Path, state: &Path, words: &[&str]) -> (bool, String) {
    let mut args = vec!["cluster", "--state-dir", state.to_str().unwrap()];
    args.extend_from_slice(words);
    let o = run(exe, &args, home, &[]);
    (o.status.success(), text(&o.stdout) + &text(&o.stderr))
}

/// A `glyd cluster daemon` of the test's, stopped when the test ends.
struct ClusterDaemon(std::process::Child);

impl Drop for ClusterDaemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `glyd cluster daemon` started on `state`, once its admin channel answers `status` (at most 20 seconds; the daemon takes eight admin requests a second).
fn cluster_daemon(exe: &Path, home: &Path, state: &Path) -> ClusterDaemon {
    let log_path = home.join(format!("{}.log", state.file_name().unwrap().to_string_lossy()));
    let log = fs::File::create(&log_path).unwrap();
    let mut c = Command::new(exe);
    c.args(["cluster", "--state-dir", state.to_str().unwrap(), "daemon"])
        .env_clear()
        .env("PATH", "/nonexistent")
        .env("HOME", home)
        .stdin(Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log);
    let child = {
        let _held = COPY_OR_START.lock().unwrap_or_else(|e| e.into_inner());
        c.spawn().unwrap()
    };
    let mut daemon = ClusterDaemon(child);
    let start = std::time::Instant::now();
    while !(state.join("admin.cap").exists() && cluster(exe, home, state, &["status"]).0) {
        let said = || fs::read_to_string(&log_path).unwrap_or_default();
        assert!(daemon.0.try_wait().unwrap().is_none(), "the daemon ended: {}", said());
        assert!(start.elapsed() < std::time::Duration::from_secs(20), "the daemon did not answer: {}", said());
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    daemon
}

/// The word after `field` in `text` (`node=ID`).
fn field(text: &str, field: &str) -> String {
    text.split_whitespace().find_map(|w| w.strip_prefix(field)).unwrap_or_else(|| panic!("no {field} in {text}")).trim_end_matches(';').to_owned()
}

#[test]
fn glyd_cluster_enrolls_a_machine_the_operator_approves_and_lists_it() {
    let d = install("cluster");
    let glyd = d.join("glyd");
    // the cluster tool's help, as glyd says it
    let o = run(&glyd, &["cluster", "--help"], &d, &[]);
    let help = text(&o.stdout);
    assert!(o.status.success() && help.contains("glyd cluster up --model") && !help.contains("starlings "), "{help}");
    // (the states' folder is private, as the tool requires of a state directory's parent, and short: a daemon's admin socket is
    // STATE/admin.sock, and a Unix socket's path is at most 104 bytes on macOS, 108 on Linux, which a runner's TMPDIR can use up)
    let root = Install(PathBuf::from(format!("/tmp/glyd-cl-{}", std::process::id())));
    let _ = fs::remove_dir_all(&*root);
    std::os::unix::fs::DirBuilderExt::mode(&mut fs::DirBuilder::new(), 0o700).create(&*root).unwrap();
    // a coordinator on loopback and its daemon
    let co = root.join("coordinator");
    let (ok, out) = cluster(&glyd, &d, &co, &["init", "--listen", "127.0.0.1:0"]);
    assert!(ok, "{out}");
    let _coordinator = cluster_daemon(&glyd, &d, &co);
    // an invitation for a worker; the worker makes its key and says its fingerprint; nothing is issued before the operator approves it
    let invite = co.join("worker-invite.json");
    let (ok, out) = cluster(&glyd, &d, &co, &["invite", "worker", invite.to_str().unwrap()]);
    assert!(ok, "{out}");
    let worker = root.join("worker");
    let (ok, prepared) = cluster(&glyd, &d, &worker, &["prepare", invite.to_str().unwrap()]);
    assert!(ok && prepared.contains("APPROVAL_REQUIRED"), "{prepared}");
    let (node, fingerprint) = (field(&prepared, "node="), field(&prepared, "fingerprint="));
    // a join before the approval is refused (the coordinator holds the request for a fingerprint it was given, and none was)
    let (ok, _) = cluster(&glyd, &d, &worker, &["join", invite.to_str().unwrap()]);
    assert!(!ok, "a join with no approval succeeded");
    assert!(!worker.join("identity.json").exists());
    // a wrong fingerprint is not this machine's: its join is refused too
    let wrong = format!("{}{}", if fingerprint.starts_with('0') { "1" } else { "0" }, &fingerprint[1..]);
    let (ok, out) = cluster(&glyd, &d, &co, &["approve", &node, &wrong]);
    if ok {
        let (joined, _) = cluster(&glyd, &d, &worker, &["join", invite.to_str().unwrap()]);
        assert!(!joined, "a join under another fingerprint succeeded: {out}");
    }
    // a fresh invitation, approved with the right fingerprint: the worker joins, and ls on the coordinator lists it
    let invite = co.join("worker-invite-2.json");
    let (ok, out) = cluster(&glyd, &d, &co, &["invite", "worker", invite.to_str().unwrap()]);
    assert!(ok, "{out}");
    let worker = root.join("worker-2");
    let (_, prepared) = cluster(&glyd, &d, &worker, &["prepare", invite.to_str().unwrap()]);
    let (node, fingerprint) = (field(&prepared, "node="), field(&prepared, "fingerprint="));
    let (ok, out) = cluster(&glyd, &d, &co, &["approve", &node, &fingerprint]);
    assert!(ok, "{out}");
    std::thread::sleep(std::time::Duration::from_millis(250));
    let (ok, out) = cluster(&glyd, &d, &worker, &["join", invite.to_str().unwrap()]);
    assert!(ok, "{out}");
    let (ok, nodes) = cluster(&glyd, &d, &co, &["ls"]);
    assert!(ok && nodes.contains(&node), "{nodes}");
    // the worker's daemon, then it leaves
    let _worker = cluster_daemon(&glyd, &d, &worker);
    let (ok, out) = cluster(&glyd, &d, &worker, &["leave"]);
    assert!(ok, "{out}");
}

/// The files a cluster counts as a model's own (`starlings_cli::model_files::is_own`) are those a download takes of a release (`glyd_engine::hub::wanted`), so a copy that
/// another tool made of the same release, with all else its page has, is the same model.
#[test]
fn a_cluster_counts_the_files_that_a_download_takes() {
    let weights = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
    let read = "config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json tokenizer.tiktoken tekken.json merges.txt vocab.json \
                tiktoken.model chat_template.jinja preprocessor_config.json tokenizer-compat/chat_template.jinja README.md LICENSE LICENSE-MODEL.pdf NOTICE USE_POLICY.md";
    let not = ".gitattributes .gitignore figure.png modeling_x.py encoding_x.py pytorch_model.bin model.gguf original/config.json original/consolidated.safetensors assets/a.json \
               SECURITY.md .license";
    let entry = |path: &str| glyd_engine::hub::Entry { path: path.into(), size: 9, blob: String::new(), sha256: None };
    let files = weights.into_iter().chain(read.split_whitespace()).chain(not.split_whitespace()).map(entry).collect();
    let remote = glyd_engine::hub::Remote {
        repo: "org/name".into(),
        revision: "main".into(),
        commit: "0".repeat(40),
        files,
        dtypes: vec![],
        license: Default::default(),
        gated: None,
    };
    let taken: Vec<String> = glyd_engine::hub::wanted(&remote).into_iter().map(|e| e.path).collect();
    let counted: Vec<String> = remote.files.iter().map(|e| e.path.clone()).filter(|p| starlings_cli::model_files::is_own(p)).collect();
    assert_eq!(counted, taken);
    assert_eq!(taken.len(), weights.len() + read.split_whitespace().count());
}
