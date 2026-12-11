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
