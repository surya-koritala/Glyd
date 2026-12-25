//! `glyd-engine rangeworker` as the build ships it, with no GPU and no weights (CI has no GPU): it starts on a model directory (Qwen3.8-27B's config.json and a
//! tiny tokenizer), answers describe, tokenize and detokenize, says that nothing is loaded before prepare, refuses another incarnation's handle and ends at exit.
//! The GPU's part, every logit against the whole model's, is `rangecheck --workers` (a development build's; docs/range-worker.md). RANGEWORKER_EXE: another
//! build of the program to run (a release build made apart).

// (on a Mac, a development build's alone: there the check below needs it)
#![cfg(any(not(target_os = "macos"), feature = "dev"))]

use glyd_engine::dynamic::range::{read_frame, write_frame, Frame, MAX_BODY};
use glyd_gpu::json::{self, Value};
use std::process::{Command, Stdio};

/// The most sessions a worker holds (range.rs `MAX_SESSIONS`): the most rows of one step too, which its describe says.
#[cfg(not(target_os = "macos"))]
const MAX_SESSIONS: usize = 16;

// (not on a Mac: there a worker takes only the models the Metal backend runs, which this one is not; the Mac's worker is checked below)
#[cfg(not(target_os = "macos"))]
#[test]
fn the_worker_answers_without_a_gpu() {
    let dir = std::env::temp_dir().join(format!("glyd-rangeworker-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(concat!(env!("CARGO_MANIFEST_DIR"), "/../research/lossy-2026/qwen38-config.json"), dir.join("config.json")).unwrap();
    // (tok.rs's tiny tiktoken model: a, b, c, space, ab, " a", abc)
    let ranks = ["YQ==", "Yg==", "Yw==", "IA==", "YWI=", "IGE=", "YWJj"];
    std::fs::write(dir.join("tiktoken.model"), ranks.iter().enumerate().map(|(i, t)| format!("{t} {i}\n")).collect::<String>()).unwrap();
    let exe = std::env::var("RANGEWORKER_EXE").unwrap_or_else(|_| env!("CARGO_BIN_EXE_glyd-engine").to_string());
    let mut child = Command::new(&exe)
        .arg("rangeworker")
        .arg("--model")
        .arg(&dir)
        .args(["--layers", "32..64"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut inp = child.stdin.take().unwrap();
    let mut out = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut call = |head: &str| -> Value {
        write_frame(&mut inp, &Frame { head: json::parse(head).unwrap(), body: Vec::new() }).unwrap();
        read_frame(&mut out, MAX_BODY).unwrap().expect("a reply").head
    };
    let s = |v: &Value, path: &[&str]| path.iter().fold(Some(v), |v, k| v.and_then(|v| v.get(k))).map(json::to_compact).unwrap_or_default();

    let d = call(r#"{"op":"describe","id":"d1"}"#);
    assert_eq!(s(&d, &["protocol"]), r#""glyd-range/1""#, "{}", json::to_compact(&d));
    assert_eq!(
        (s(&d, &["model", "layers"]), s(&d, &["model", "hidden"]), s(&d, &["stage", "last"]), s(&d, &["limits", "head_rows"])),
        ("64".into(), "5120".into(), "true".into(), "1".into())
    );
    assert!(s(&d, &["ops"]).contains(r#""tokenize","detokenize""#));
    // A config-only model is penguin, where verify chunks are not checked yet: none.
    assert_eq!((s(&d, &["limits", "verify_rows"]), s(&d, &["limits", "sessions"])), ("0".into(), "1".into()));
    let t = call(r#"{"op":"tokenize","id":"t1","text":"abc ab"}"#);
    assert_eq!(s(&t, &["ids"]), "[6,3,4]", "{}", json::to_compact(&t));
    let x = call(r#"{"op":"detokenize","id":"t2","ids":[6,3,4]}"#);
    assert_eq!(s(&x, &["text"]), r#""abc ab""#);
    let i = call(r#"{"op":"inspect","id":"i1"}"#);
    assert_eq!(s(&i, &["available"]), "false");
    let r = call(r#"{"op":"run_chunk","id":"r1","session":"s-0000000000000000-1","phase":"decode","position_start":0,"rows":1}"#);
    assert!(s(&r, &["ok"]) == "false" && s(&r, &["error"]).contains("incarnation"), "{}", json::to_compact(&r));
    assert_eq!(s(&call(r#"{"op":"exit","id":"e1"}"#), &["bye"]), "true");
    assert!(child.wait().unwrap().success());
    // --sessions: describe says how many the worker holds, up to the most; none, and one past the most, and the worker does not start
    let most = MAX_SESSIONS.to_string();
    for n in ["2", &most] {
        let mut some = Command::new(&exe)
            .arg("rangeworker")
            .arg("--model")
            .arg(&dir)
            .args(["--layers", "0..32", "--sessions", n])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut inp = some.stdin.take().unwrap();
        let mut out = std::io::BufReader::new(some.stdout.take().unwrap());
        write_frame(&mut inp, &Frame { head: json::parse(r#"{"op":"describe","id":"d2"}"#).unwrap(), body: Vec::new() }).unwrap();
        let d = read_frame(&mut out, MAX_BODY).unwrap().expect("a reply").head;
        assert_eq!((s(&d, &["limits", "sessions"]), s(&d, &["limits", "step_rows"])), (n.into(), most.clone()), "{}", json::to_compact(&d));
        drop(inp);
        assert!(some.wait().unwrap().success());
    }
    for n in [0, MAX_SESSIONS + 1] {
        let refused =
            Command::new(&exe).arg("rangeworker").arg("--model").arg(&dir).args(["--sessions", &n.to_string()]).stdin(Stdio::null()).output().unwrap();
        let said = String::from_utf8_lossy(&refused.stderr).into_owned();
        assert!(!refused.status.success() && said.contains(&format!("--sessions {n}: 1 to {MAX_SESSIONS}")), "{n} sessions: {said}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Mac's worker (a development build, which can shorten the Apple GPU's deadline): rows past the chunk (2^62, 2^64 - 1) and a boundary that holds an
/// infinity or a NaN are refused in words and the worker answers on; a pass that does not end is a lost GPU: the worker answers the chunk with the
/// error and ends with `LOST_EXIT`, so a cluster sees a lost worker, not a ready stage that refuses every chunk.
#[cfg(all(target_os = "macos", feature = "dev"))]
#[test]
fn a_macs_worker_refuses_what_is_no_boundary_and_ends_after_a_lost_pass() {
    use glyd_engine::dynamic::range::LOST_EXIT;
    let dir = std::env::temp_dir().join(format!("glyd-rangeworker-lost-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    glyd_engine::logits::granite_random(&dir).unwrap();
    let exe = std::env::var("RANGEWORKER_EXE").unwrap_or_else(|_| env!("CARGO_BIN_EXE_glyd-engine").to_string());
    let mut child = Command::new(&exe)
        .arg("rangeworker")
        .arg("--model")
        .arg(&dir)
        .args(["--layers", "2..4", "--ctx", "256", "--chunk", "16"])
        .env("GLYD_METAL_PASS_DEADLINE_US", "0")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut inp = child.stdin.take().unwrap();
    let mut out = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut call = |head: String, body: Vec<u8>| -> Value {
        write_frame(&mut inp, &Frame { head: json::parse(&head).unwrap(), body }).unwrap();
        read_frame(&mut out, MAX_BODY).unwrap().expect("a reply").head
    };
    let s = |v: &Value, k: &str| v.get(k).map(json::to_compact).unwrap_or_default();
    let p = call(r#"{"op":"prepare","id":"p"}"#.into(), Vec::new());
    let inst = p.get("instance").and_then(Value::as_str).unwrap_or_else(|| panic!("{}", json::to_compact(&p))).to_string();
    call(format!(r#"{{"op":"commit","id":"c","instance":"{inst}"}}"#), Vec::new());
    let b = call(format!(r#"{{"op":"begin_session","id":"b","instance":"{inst}"}}"#), Vec::new());
    let ses = b.get("session").and_then(Value::as_str).unwrap().to_string();
    let chunk = |id: &str, rows: &str| format!(r#"{{"op":"run_chunk","id":"{id}","session":"{ses}","phase":"prefill","position_start":0,"rows":{rows}}}"#);
    for (id, rows) in [("big", "4611686018427387904"), ("most", "18446744073709551615")] {
        let r = call(chunk(id, rows), Vec::new());
        assert!(s(&r, "ok") == "false" && s(&r, "error").contains("rows"), "{}", json::to_compact(&r));
    }
    // (bf16 words: a NaN, an infinity of each sign, in a row of 1.0)
    for (id, bad) in [("nan", 0x7FC0u16), ("inf", 0x7F80), ("ninf", 0xFF80)] {
        let mut w = vec![0x3F80u16; 512];
        w[17] = bad;
        let r = call(chunk(id, "1"), w.iter().flat_map(|x| x.to_le_bytes()).collect());
        assert!(s(&r, "ok") == "false" && s(&r, "error").contains("not a finite number"), "{}", json::to_compact(&r));
    }
    let r = call(chunk("lost", "1"), [0x80u8, 0x3F].repeat(512));
    assert!(s(&r, "ok") == "false" && s(&r, "error").contains("did not end"), "{}", json::to_compact(&r));
    let t0 = std::time::Instant::now();
    let code = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st.code();
        }
        if t0.elapsed() > std::time::Duration::from_secs(30) {
            let _ = child.kill();
            panic!("the worker did not end after a lost pass");
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(code, Some(LOST_EXIT));
}
