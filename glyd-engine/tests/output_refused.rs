//! A command whose standard output cannot be written (a full disk: Linux's /dev/full refuses every write) says so in one line and ends with status 1: it does not
//! panic (status 101), and `run`, which keeps a record of a crash, keeps none, as this is no crash. Before, each of these panicked with "failed printing to stdout".

#![cfg(target_os = "linux")]

use std::fs::OpenOptions;
use std::path::Path;
use std::process::Command;

#[test]
fn a_command_whose_output_cannot_be_written_says_so_and_ends_with_status_1() {
    if !Path::new("/dev/full").exists() {
        return;
    }
    let home = std::env::temp_dir().join(format!("glyd-output-refused-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    for words in [&["ls", "--all"][..], &["help", "serve"], &["run", "--help"]] {
        let full = OpenOptions::new().write(true).open("/dev/full").unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_glyd-engine"))
            .args(words)
            .env("HOME", &home)
            .env("XDG_STATE_HOME", home.join("state"))
            .env("HF_HOME", home.join("hf"))
            .env("GLYD_CACHE", home.join("cache"))
            .env("GLYD_NO_UPDATE_CHECK", "1")
            .env_remove("GLYD_NO_CRASH_RECORD")
            .stdout(full)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{words:?}: {said}");
        assert!(said.contains("glyd-engine: the output could not be written: No space left on device"), "{words:?}: {said}");
        assert!(!said.contains("panicked") && !said.contains("crash is written down"), "{words:?}: {said}");
    }
    // (no crash record: the state folder's crashes/ has nothing)
    let crashes = home.join("state").join("glyd").join("crashes");
    let records = std::fs::read_dir(&crashes).map(|r| r.count()).unwrap_or(0);
    assert_eq!(records, 0, "a record in {}", crashes.display());
    std::fs::remove_dir_all(&home).unwrap();
}
