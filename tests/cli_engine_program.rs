//! The routing of the model commands in the Rust `glyd` (src/bin/glyd.rs), as a program started: where the engine is a program of its own (this test's build has
//! the codec's `glyd` alone; the `engine` feature's build, where the engine is linked, is tests/cli_linked_engine.rs and the unit tests of the routing in the program).
//! `glyd run`, `glyd serve`, `glyd doctor` and `glyd login` are the engine's: a glyd-engine beside this program or on PATH runs them, and where there is none the
//! answer says how to get it, in place of the usage text of a file named run. Nothing else is started for them: an earlier release's Python tool on PATH is not.
#![cfg(all(unix, feature = "deflate"))]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Mutex, MutexGuard};

/// Writing a program and starting a process take turns across the tests (which run on threads of one process): a process
/// started while another test's program is open for writing holds it open until it execs, and that program then cannot be
/// run ("Text file busy").
static TURN: Mutex<()> = Mutex::new(());

fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

/// A program at `exe`: `text`, made executable.
fn program(exe: &Path, text: &str) {
    let _t = turn();
    fs::write(exe, text).unwrap();
    fs::set_permissions(exe, fs::Permissions::from_mode(0o755)).unwrap();
}

fn run(c: &mut Command) -> Output {
    let _t = turn();
    c.output().unwrap()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("glyd-cli-test-{}-{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A stand-in for the Python tool of the releases before v0.36.0: a console script, a `#!` line and the import of glyd.cli, as uv wrote it.
fn python_tool(dir: &Path, body: &str) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let exe = dir.join("glyd");
    program(&exe, &format!("#!/bin/sh\n# from glyd.cli import main\n{body}\n"));
    exe
}

/// This program copied into a folder of its own: an engine a build left beside it in target/ (glyd-engine's own tests build one) is not found before
/// the tests' stand-ins.
fn glyd_exe() -> &'static Path {
    static EXE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    EXE.get_or_init(|| {
        let d = tmp("exe");
        let _t = turn();
        fs::copy(env!("CARGO_BIN_EXE_glyd"), d.join("glyd")).unwrap();
        d.join("glyd")
    })
}

fn glyd(args: &[&str], path: &str, home: &Path, env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(glyd_exe());
    c.args(args).env_clear().env("PATH", path).env("HOME", home);
    for (k, v) in env {
        c.env(k, v);
    }
    run(&mut c)
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// A stand-in for glyd-engine in `dir`: any command prints its arguments.
fn engine(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let exe = dir.join("glyd-engine");
    program(&exe, "#!/bin/sh\necho \"engine: $*\"\n");
}

#[test]
fn with_no_engine_the_answer_says_how_to_get_it() {
    let t = tmp("noengine");
    // another file named glyd on PATH, and this program's own directory (no #! line), with an empty entry (the current directory)
    let own = glyd_exe().parent().unwrap().to_str().unwrap().to_string();
    let other = t.join("other");
    fs::create_dir_all(&other).unwrap();
    program(&other.join("glyd"), "#!/bin/sh\necho some other glyd\n");
    let path = format!("{}:{}:", other.display(), own);
    for cmd in ["run", "serve", "doctor", "login"] {
        let o = glyd(&[cmd, "Qwen/Qwen3-8B"], &path, &t, &[]);
        assert_eq!(o.status.code(), Some(127), "{cmd}");
        let err = text(&o.stderr);
        assert!(!text(&o.stdout).contains("some other glyd") && !err.contains("Usage:"), "{cmd}: {err}");
        // (Linux and a Mac: the release's installer, whose glyd has the engine linked; a Mac's runs models on the CPU backend)
        assert!(err.contains("not installed here") && err.contains("https://getglyd.com/install.sh"), "{err}");
        assert!(err.contains(&format!("./{cmd}")) && !err.contains("vLLM") && !err.contains("pip install"), "{err}");
        // (a file named run is still reached)
    }
}

/// The Python tool of an earlier release is not started for any command, whatever comes first on PATH, and GLYD_ENGINE, which chose between it and the engine, is
/// not read: the engine runs the command where there is one, and where there is none the answer is this program's.
#[test]
fn an_earlier_releases_python_tool_is_not_started() {
    let t = tmp("oldtool");
    let (py, en) = (t.join("pybin"), t.join("enbin"));
    python_tool(&py, r#"echo "python glyd: $*""#);
    python_tool(&t.join(".local").join("bin"), r#"echo "python glyd in ~/.local/bin: $*""#);
    engine(&en);
    let path = format!("{}:{}", py.display(), en.display());
    for cmd in ["run", "serve", "doctor", "login", "fetch", "supports"] {
        for env in [&[][..], &[("GLYD_ENGINE", "0")][..], &[("GLYD_ENGINE", "1")][..], &[("GLYD_FORWARDED", "1")][..]] {
            let o = glyd(&[cmd, "m"], &path, &t, env);
            assert_eq!((text(&o.stdout).trim(), text(&o.stderr)), (format!("engine: {cmd} m").as_str(), String::new()), "{cmd} {env:?}");
        }
    }
    // no engine: the tool is still not started
    let o = glyd(&["run", "m"], py.to_str().unwrap(), &t, &[]);
    assert_eq!(o.status.code(), Some(127), "{}", text(&o.stderr));
    assert!(!text(&o.stdout).contains("python glyd"), "{}", text(&o.stdout));
}

#[test]
fn a_file_named_run_is_compressed_as_dot_slash_run() {
    let t = tmp("file");
    let data: Vec<u8> = b"glyd test line, repeated\n".iter().cycle().take(20000).copied().collect();
    fs::write(t.join("run"), &data).unwrap();
    let o = run(Command::new(env!("CARGO_BIN_EXE_glyd")).current_dir(&t).args(["./run", "-o", "run.glyd"]));
    assert!(o.status.success(), "{}", text(&o.stderr));
    let o = run(Command::new(env!("CARGO_BIN_EXE_glyd")).current_dir(&t).args(["-d", "run.glyd", "-o", "run.out"]));
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert_eq!(fs::read(t.join("run.out")).unwrap(), data);
}

#[test]
fn an_engine_program_runs_the_command_as_it_was_given() {
    let t = tmp("engine");
    let en = t.join("enbin");
    engine(&en);
    let o = glyd(&["run", "m", "-p", "hi"], en.to_str().unwrap(), &t, &[]);
    assert_eq!((text(&o.stdout).trim(), text(&o.stderr)), ("engine: run m -p hi", String::new()));
    // the usage text and the flags after a lone -- are the engine's, whole
    let o = glyd(&["run", "--help"], en.to_str().unwrap(), &t, &[]);
    assert_eq!((text(&o.stdout).trim(), text(&o.stderr)), ("engine: run --help", String::new()));
    let o = glyd(&["serve", "m", "--", "--x", "2048"], en.to_str().unwrap(), &t, &[]);
    assert_eq!(text(&o.stdout).trim(), "engine: serve m -- --x 2048");
    // an engine beside this program is found too (a copy of this program in a folder of its own, with a stand-in beside it)
    let beside = t.join("beside");
    fs::create_dir_all(&beside).unwrap();
    {
        let _t = turn();
        fs::copy(env!("CARGO_BIN_EXE_glyd"), beside.join("glyd")).unwrap();
    }
    engine(&beside);
    let o = run(Command::new(beside.join("glyd")).args(["serve", "m"]).env_clear().env("PATH", "/nonexistent").env("HOME", &t));
    assert_eq!(text(&o.stdout).trim(), "engine: serve m", "{}", text(&o.stderr));
    // a command that is no model's is the engine's too
    let o = glyd(&["doctor"], en.to_str().unwrap(), &t, &[]);
    assert_eq!((text(&o.stdout).trim(), text(&o.stderr)), ("engine: doctor", String::new()));
}

/// A stand-in for glyd-engine that says what it was given: its arguments, and the key and the token of its environment.
fn engine_with_env(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let exe = dir.join("glyd-engine");
    program(&exe, "#!/bin/sh\necho \"engine: $* key=$GLYD_API_KEY token=$HF_TOKEN\"\n");
}

#[test]
fn a_key_and_a_token_reach_the_engine_in_its_environment_and_not_on_its_command_line() {
    // each of the two forms of a flag, among the flags it was given
    let t = tmp("secrets");
    let en = t.join("en");
    engine_with_env(&en);
    let path = format!("{}:/usr/bin:/bin", en.display());
    let o = glyd(&["serve", "Qwen/Qwen3-8B", "--port", "8001", "--api-key", "K1", "--hf-token=T1"], &path, &t, &[]);
    assert_eq!(text(&o.stdout).trim(), "engine: serve Qwen/Qwen3-8B --port 8001 key=K1 token=T1", "{}", text(&o.stderr));
    assert!(
        text(&o.stderr).contains("the API key goes to the engine in GLYD_API_KEY")
            && text(&o.stderr).contains("the Hugging Face token goes to the engine in HF_TOKEN"),
        "{}",
        text(&o.stderr)
    );
    assert!(!text(&o.stderr).contains("K1") && !text(&o.stderr).contains("T1"), "a line said the secret: {}", text(&o.stderr));
    // no flag: the environment as it was; a flag with no value (`--hf-token` alone: the saved login) and a prompt that looks like a flag stay as they were
    let o = glyd(&["run", "m", "--prompt", "--api-key", "--hf-token"], &path, &t, &[("GLYD_API_KEY", "FROMENV")]);
    assert_eq!(text(&o.stdout).trim(), "engine: run m --prompt --api-key --hf-token key=FROMENV token=", "{}", text(&o.stderr));
}

#[test]
fn a_rust_only_install_passes_a_models_commands_to_the_engine() {
    // (install.sh's layout on Linux with an NVIDIA GPU: this program and glyd-engine in one folder)
    let t = tmp("rust-only");
    let en = t.join("enbin");
    engine(&en);
    let path = en.display().to_string();
    for args in [
        &["fetch", "glyd/Qwen3.5-9B-linnet"][..],
        &["verify", "glyd/Qwen3.5-9B-linnet"][..],
        &["preflight", "Qwen/Qwen3.5-9B:linnet"][..],
        &["costs", "glyd/Qwen3.5-9B-linnet", "--predict"][..],
        &["supports", "m"][..],
        &["prepare", "m"][..],
    ] {
        let o = glyd(args, &path, &t, &[]);
        assert_eq!(text(&o.stdout).trim(), format!("engine: {}", args.join(" ")), "{args:?}: {}", text(&o.stderr));
    }
    // no engine: a file named fetch is still a file to compress, not a command
    let o = glyd(&["fetch"], "/nonexistent", &t, &[]);
    assert!(!text(&o.stdout).starts_with("engine:"), "{}", text(&o.stdout));
}

#[test]
fn fit_and_pull_are_the_engines_and_say_so_where_there_is_none() {
    let t = tmp("fit-pull");
    let en = t.join("enbin");
    engine(&en);
    for args in [&["fit", "Qwen/Qwen3-8B", "--context", "4096"][..], &["pull", "Qwen/Qwen3-0.6B"][..], &["rangeworker", "--layers", "0..4"][..]] {
        let o = glyd(args, &en.display().to_string(), &t, &[]);
        assert_eq!(text(&o.stdout).trim(), format!("engine: {}", args.join(" ")), "{args:?}: {}", text(&o.stderr));
    }
    // no engine: a name that is no file says what is missing (it was "Unknown option" or a read error), a file of that name is compressed
    let o = glyd(&["fit", "Qwen/Qwen3-8B"], "/nonexistent", &t, &[]);
    assert_eq!(o.status.code(), Some(127), "{}", text(&o.stderr));
    assert!(text(&o.stderr).contains("engine is not installed here") || text(&o.stderr).contains("needs Linux or Windows"), "{}", text(&o.stderr));
    assert!(!text(&o.stderr).contains("Unknown option"), "{}", text(&o.stderr));
    assert!(text(&o.stdout).is_empty());
}

#[test]
fn the_whole_help_explains_the_models_first_and_documents_its_exit_status() {
    let t = tmp("usage");
    let o = glyd(&["--help"], "/nonexistent", &t, &[]);
    let err = text(&o.stderr);
    let (models, files) = (err.find("glyd run MODEL").expect("run"), err.find("compress or decompress a file").expect("files"));
    assert!(models < files, "{err}");
    for cmd in ["glyd serve", "glyd pull", "glyd ls", "glyd fit", "glyd doctor", "Exit status: 0 done, 1 an error, 3 not supported"] {
        assert!(err.contains(cmd), "{cmd}: {err}");
    }
    assert!(!err.contains("vLLM") && !err.contains("GLYD_ENGINE=") && !err.contains("Python tool"), "{err}");
}

/// `glyd` alone names the commands that work here: the models' where an engine is beside it or on PATH, else those for files and how to get an engine.
#[test]
fn glyd_alone_names_the_models_commands_where_an_engine_is_here_and_the_files_where_none_is() {
    let t = tmp("first");
    engine(&t);
    let o = glyd(&[], t.to_str().unwrap(), &t, &[]);
    let models = text(&o.stderr);
    assert!(o.status.success() && text(&o.stdout).is_empty(), "{}", text(&o.stdout));
    assert!(models.contains("\n  glyd run MODEL ") && models.contains("\n  glyd doctor ") && !models.contains("glyd compress"), "{models}");
    let o = glyd(&[], "/nonexistent", &t, &[]);
    let files = text(&o.stderr);
    assert!(
        o.status.success() && files.contains("\n  glyd compress FILE -o FILE.glyd\n") && files.contains("`glyd run MODEL` says how to get one here"),
        "{files}"
    );
    assert!(!files.contains("\n  glyd run") && !files.contains("glyd serve"), "{files}");
}
