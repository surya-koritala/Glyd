//! LoRA adapters loaded and unloaded while the server runs (#179): `POST /v1/load_lora_adapter` and `POST /v1/unload_lora_adapter` (vLLM's routes and
//! field names, `lora_name` and `load_inplace`; SGLang's `/load_lora_adapter` and `/unload_lora_adapter` the same). They are the account's own, as the
//! KV files' routes are: this computer's own address and the account's secret in X-Glyd-Auth (`dispatch` checks it).
//!
//! An adapter is read only from the one directory the operator named (`--lora-dir DIR`), by its name: `DIR/NAME`, a PEFT adapter's directory. A path
//! is never taken from the request (`lora_path` is refused), the name is plain (letters, digits, '.', '_' and '-'), and a directory or a file that is a
//! link out of DIR is refused: the folder and each file are opened once by name from the folder above, never through a link, without waiting, and each file is
//! checked on that handle (a regular file, of at most `lora::MOST_CONFIG` or `lora::MOST_WEIGHTS` bytes) and read through it, within `lora::READ_TIME` (`lora::read_in`):
//! a link, a pipe or a device swapped in after a check is refused, not read or waited on. The adapters served at once and the
//! versions loaded are counted and bounded (`lora::MOST_SERVED`, `lora::MOST_LOADS`), and one load or unload runs at a time (another is 429).
//!
//! Versions: each load is a version of its own, a number the engine never gives again. A request runs with the version its `model` named when it was
//! read; a new version of a name (`load_inplace`) serves the requests that come after it, and the ones that began with the old version run on with
//! it; the old one is let go once no request waits or runs with it. An unload stops new requests at once (one that names the adapter is refused in
//! words, not answered by the base model), waits up to `UNLOAD_WAIT` for those that run with it, and is refused (409, the adapter served on) where
//! they have not ended by then.
//!
//! The adapters' stacks on the GPU are made at start, from the adapters the server starts with (`--lora`, and those in `--lora-dir` then): a version
//! loaded later lands only on the products those adapt, at a rank they hold; another is refused in words.

use super::{error_body, json_body, respond_with, Conn, Job, Req, Shared};
use glyd_gpu::json::{self, Value};
use std::sync::mpsc::{channel, Sender};
use std::time::{Duration, Instant};

/// How long an unload waits for the requests that run with the adapter.
pub const UNLOAD_WAIT: Duration = Duration::from_secs(30);

/// What the load and unload routes ask of the engine's thread, between the scheduler's rounds.
pub enum LoraJob {
    /// The adapter read, served as the engine's adapter `k` from now on (`Sched::adapter_add`).
    Load { adapter: Box<crate::lora::Adapter>, k: u32, out: Sender<Result<(), String>> },
    /// How many sequences wait or run with adapter version `k`.
    Users { k: u32, out: Sender<usize> },
    /// The versions of `ks` that no sequence waits or runs with let go; those let go.
    LetGo { ks: Vec<u32>, out: Sender<Vec<u32>> },
}

/// One load or unload at a time.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The engine's thread's answer to `job`, made with `out`'s other end. Err: the engine is not running.
fn ask<T>(tx: &Sender<Job>, job: impl FnOnce(Sender<T>) -> LoraJob) -> Result<T, String> {
    let (out, back) = channel();
    tx.send(Job::Lora(job(out))).map_err(|_| "the engine is not running".to_string())?;
    back.recv().map_err(|_| "the engine stopped".to_string())
}

/// The versions retired that no request waits or runs with, let go on the engine's thread.
fn let_go(sh: &Shared, tx: &Sender<Job>) {
    let ks = sh.rt.adapters.retired();
    if ks.is_empty() {
        return;
    }
    if let Ok(done) = ask(tx, |out| LoraJob::LetGo { ks, out }) {
        sh.rt.adapters.let_go(&done);
    }
}

/// The adapter directory `DIR/name` of `--lora-dir` (`dir`, absolute, links resolved at start), refused early where it is a link out of DIR or not there.
/// What is read is held again by `lora::read_in`, on the handles it reads through. Err: (status, why), never naming the server's paths.
fn place(dir: &std::path::Path, name: &str) -> Result<std::path::PathBuf, (u16, String)> {
    let missing = || {
        (
            404,
            format!(
                "no adapter {name} in the server's adapter directory (--lora-dir): it holds each adapter as NAME/{} and NAME/{}",
                crate::lora::CONFIG,
                crate::lora::WEIGHTS
            ),
        )
    };
    let at = std::fs::canonicalize(dir.join(name)).map_err(|_| missing())?;
    if !at.is_dir() || at.parent() != Some(dir) {
        return Err((400, format!("adapter {name}: not a directory of the server's adapter directory itself (a link out of it is not followed)")));
    }
    Ok(at)
}

/// A reading of an adapter's files that passed its deadline and has not ended yet: no other is begun while it runs (one stuck thread at most).
static READING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Adapter `name` of `dir` read by `lora::read_in` on a thread of its own, its answer waited for at most `within` (and a second): a file system that does not
/// answer is a 504 and the route goes on. Err: (status, why).
fn read_within(dir: &std::path::Path, name: &str, within: Duration) -> Result<crate::lora::Adapter, (u16, String)> {
    use std::sync::atomic::Ordering::SeqCst;
    if READING.swap(true, SeqCst) {
        return Err((429, "an earlier reading of an adapter's files has not ended (its file system does not answer): try again later".into()));
    }
    let (out, back) = channel();
    let (d, n, until) = (dir.to_path_buf(), name.to_string(), Instant::now() + within);
    let spawned = std::thread::Builder::new().name("glyd-adapter-read".into()).spawn(move || {
        let r = crate::lora::read_in(&d, &n, until);
        READING.store(false, SeqCst);
        let _ = out.send(r);
    });
    if let Err(e) = spawned {
        READING.store(false, SeqCst);
        return Err((503, format!("a thread to read it: {e}")));
    }
    match back.recv_timeout(within + Duration::from_secs(1)) {
        Ok(r) => r.map_err(|e| {
            let code = if e.contains(" bytes, past the ") || e.contains(" grew past the ") {
                413
            } else if e.contains(" not read within ") {
                504
            } else {
                400
            };
            (code, e)
        }),
        Err(_) => Err((504, format!("its files were not read within {} s (the file system is slow or does not answer)", within.as_secs()))),
    }
}

/// `POST /v1/load_lora_adapter` (`load`) and `POST /v1/unload_lora_adapter`, on the request's own thread; `dispatch` made the management check.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, load: bool) {
    let cors = req.cors.as_str();
    let answer = |s: &mut dyn Conn, code: u16, body: String| respond_with(s, code, "application/json", cors, body.as_bytes());
    let fail = |s: &mut dyn Conn, code: u16, why: &str| answer(s, code, error_body(why, code));
    let Some(dir) = sh.rt.lora_dir.get() else {
        return fail(s, 404, "adapters are loaded while the server runs from the directory --lora-dir DIR names, which this server was not started with");
    };
    let v = match json_body(req).map(|b| std::str::from_utf8(&b).ok().and_then(|t| json::parse(t).ok())) {
        Ok(Some(v @ Value::Object(_))) => v,
        Ok(_) => return fail(s, 400, "the body is not a JSON object"),
        Err((code, why)) => return fail(s, code, &why),
    };
    if v.get("lora_path").is_some_and(|p| !matches!(p, Value::Null)) {
        return fail(s, 400, "lora_path: this server reads an adapter by its name alone, from its own adapter directory (--lora-dir): give lora_name");
    }
    let name = v.get("lora_name").and_then(Value::as_str).unwrap_or("");
    if !super::kvfile::valid_name(name) {
        return fail(
            s,
            400,
            "lora_name: 1 to 64 letters, digits, '.', '_' and '-', beginning with a letter or a digit (the adapter's directory in --lora-dir)",
        );
    }
    if name == sh.name {
        return fail(s, 400, &format!("lora_name {name}: the model served has that name"));
    }
    let inplace = match v.get("load_inplace") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return fail(s, 400, "load_inplace: true or false"),
    };
    let Ok(_one) = ONE.try_lock() else {
        return answer(s, 429, error_body("another adapter is being loaded or unloaded: try again when it is done", 429));
    };
    if !load {
        return unload(sh, tx, s, cors, name);
    }
    let k = match sh.rt.adapters.next(name, inplace) {
        Ok(k) => k,
        Err((code, why)) => return fail(s, code, &why),
    };
    let at = match place(dir, name) {
        Ok(p) => p,
        Err((code, why)) => return fail(s, code, &why),
    };
    // (read on a thread of its own, within `lora::READ_TIME`: a file system that stops answering does not hold the route; the server's paths kept out of
    // what the client is told)
    let shown = at.display().to_string();
    let adapter = match read_within(dir, name, crate::lora::READ_TIME) {
        Ok(a) if a.seal.files.iter().all(|f| f.parent() == Some(at.as_path())) => a,
        Ok(_) => return fail(s, 400, &format!("adapter {name}: a file of it is a link out of its directory, which is not followed")),
        Err((code, e)) => {
            eprintln!("glyd: adapter {name}: {e}");
            return fail(s, code, &format!("adapter {name}: {}", e.replace(&shown, name)));
        }
    };
    let served = crate::lora::Served { k, ..crate::lora::Served::of(&adapter) };
    match ask(tx, |out| LoraJob::Load { adapter: Box::new(adapter), k, out }) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return fail(s, 400, &e.replace(&shown, name)),
        Err(e) => return fail(s, 503, &e),
    }
    let (version, old) = sh.rt.adapters.load(served);
    let_go(sh, tx);
    eprintln!("glyd: adapter {name} loaded (version {version}){}", if old.is_some() { ", in place of the one before" } else { "" });
    let body = format!("{{\"lora_name\":{},\"version\":{version},\"replaced\":{}}}", super::jstr(name), old.is_some());
    answer(s, 200, body)
}

/// `POST /v1/unload_lora_adapter` of adapter `name`: no new request runs with it from now on; the answer once no request waits or runs with it, within
/// `UNLOAD_WAIT`; else it is served again and the unload refused (409).
fn unload(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, cors: &str, name: &str) {
    let answer = |s: &mut dyn Conn, code: u16, body: String| respond_with(s, code, "application/json", cors, body.as_bytes());
    let Some(was) = sh.rt.adapters.served(name) else { return answer(s, 404, error_body(&format!("no adapter {name} is served"), 404)) };
    let k = match sh.rt.adapters.unload(name) {
        Ok(k) => k,
        Err((code, why)) => return answer(s, code, error_body(&why, code)),
    };
    let until = Instant::now() + UNLOAD_WAIT;
    let mut running = 0;
    while Instant::now() < until {
        running = match ask(tx, |out| LoraJob::Users { k, out }) {
            Ok(n) => n,
            Err(e) => {
                sh.rt.adapters.restore(was);
                return answer(s, 503, error_body(&e, 503));
            }
        };
        if running == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    if running > 0 {
        sh.rt.adapters.restore(was);
        let why =
            format!("{running} requests still run with adapter {name} after {} s: it stays loaded; unload it when they have ended", UNLOAD_WAIT.as_secs());
        return answer(s, 409, error_body(&why, 409));
    }
    let_go(sh, tx);
    eprintln!("glyd: adapter {name} unloaded");
    answer(s, 200, format!("{{\"lora_name\":{},\"unloaded\":true}}", super::jstr(name)))
}

#[cfg(test)]
mod tests {
    use crate::server::tests::{call, serve_fake_in, Fake};
    use std::io::{Read, Write};
    use std::path::Path;

    /// The route's tests one at a time: one load or unload runs at a time in a process (`ONE`, `READING`), so two tests' loads would refuse each other.
    static ROUTE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A small random PEFT adapter in `dir`: one q_proj pair at rank `r`, F32, its values from `seed`.
    fn adapter(dir: &Path, r: u64, seed: u64) {
        std::fs::create_dir_all(dir).unwrap();
        let mut x = seed | 1;
        let mut f32s = |n: usize| {
            (0..n)
                .flat_map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_le_bytes()
                })
                .collect::<Vec<u8>>()
        };
        std::fs::write(dir.join(crate::lora::CONFIG), format!(r#"{{"peft_type":"LORA","r":{r},"lora_alpha":{}}}"#, 2 * r)).unwrap();
        let (a, b) = (f32s(r as usize * 8), f32s(8 * r as usize));
        let t: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "F32", vec![r, 8], &a[..]),
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "F32", vec![8, r], &b[..]),
        ];
        crate::pack::write_safetensors(&dir.join(crate::lora::WEIGHTS), &[], &t).unwrap();
    }

    /// A management request to the load or unload route, signed with the tests' secret for the server's port where `signed`: (status, body).
    fn manage(addr: std::net::SocketAddr, path: &str, body: &str, signed: bool) -> (u16, String) {
        let mac = crate::service::control_auth(crate::service::tests::SECRET, addr.port(), "POST", path, body, crate::service::now_secs());
        let auth = if signed { format!("X-Glyd-Auth: {mac}\r\n") } else { String::new() };
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let head =
            format!("POST {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
        c.write_all(format!("{head}{body}").as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), rest.to_string())
    }

    /// The files of an adapter loaded while the server runs are opened once, never through a link, without waiting, and read through that handle (#1329): a
    /// weights file that is a link (to a file outside, or one beside it) is refused, a pipe in its place is refused at once (not waited on: the route answers
    /// and the next load runs), and neither answer names the server's paths.
    #[cfg(unix)]
    #[test]
    fn an_adapters_file_that_is_a_link_or_a_pipe_is_refused_at_once() {
        let _one = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!("glyd-lora-handle-{}", crate::service::random_hex(6)));
        let dir = root.join("adapters");
        adapter(&dir.join("ok"), 2, 1);
        adapter(&root.join("outside"), 2, 2);
        let dir = std::fs::canonicalize(&dir).unwrap();
        let shown = dir.display().to_string();
        // (the weights a link to a file outside; another whose weights link to the file beside it)
        std::fs::create_dir(dir.join("linked")).unwrap();
        std::fs::copy(root.join("outside").join(crate::lora::CONFIG), dir.join("linked").join(crate::lora::CONFIG)).unwrap();
        std::os::unix::fs::symlink(root.join("outside").join(crate::lora::WEIGHTS), dir.join("linked").join(crate::lora::WEIGHTS)).unwrap();
        std::fs::create_dir(dir.join("beside")).unwrap();
        std::fs::copy(dir.join("ok").join(crate::lora::CONFIG), dir.join("beside").join(crate::lora::CONFIG)).unwrap();
        std::fs::copy(dir.join("ok").join(crate::lora::WEIGHTS), dir.join("beside").join("w")).unwrap();
        std::os::unix::fs::symlink("w", dir.join("beside").join(crate::lora::WEIGHTS)).unwrap();
        // (a pipe in the weights' place, which nothing ever writes)
        std::fs::create_dir(dir.join("piped")).unwrap();
        std::fs::copy(dir.join("ok").join(crate::lora::CONFIG), dir.join("piped").join(crate::lora::CONFIG)).unwrap();
        let fifo = std::ffi::CString::new(dir.join("piped").join(crate::lora::WEIGHTS).to_str().unwrap()).unwrap();
        // SAFETY: a C string that lives through the call.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        let rt = crate::runtime::context::Context::new();
        let _ = rt.lora_dir.set(dir.clone());
        let start = crate::lora::read_dir("ok", "ok", &dir.join("ok")).unwrap();
        let _ = rt.adapters.set(crate::lora::Set { list: vec![crate::lora::Served::of(&start)], default: 0 });
        let mut f = Fake::new(64, 32);
        f.adapters = 1;
        let addr = serve_fake_in(f, None, 1, false, None, &[], rt.clone());
        let load = "/v1/load_lora_adapter";
        for (name, words) in [("linked", "a link"), ("beside", "a link"), ("piped", "not a regular file")] {
            let t = std::time::Instant::now();
            let (c, b) = manage(addr, load, &format!(r#"{{"lora_name":"{name}"}}"#), true);
            assert!(c == 400 && b.contains(words) && !b.contains(&shown), "{name}: {c} {b}");
            assert!(t.elapsed() < std::time::Duration::from_secs(10), "{name}: {:?}", t.elapsed());
        }
        // (the route is not held: the next load is read and served)
        std::fs::create_dir(dir.join("next")).unwrap();
        for f in [crate::lora::CONFIG, crate::lora::WEIGHTS] {
            std::fs::copy(dir.join("ok").join(f), dir.join("next").join(f)).unwrap();
        }
        let (c, b) = manage(addr, load, r#"{"lora_name":"next"}"#, true);
        assert!(c == 200 && b.contains(r#""version":1"#), "{c} {b}");
        let _ = std::fs::remove_dir_all(&root);
    }

    fn model_of(body: &str) -> String {
        serde_json::from_str::<serde_json::Value>(body).map(|v| v["model"].as_str().unwrap_or("").to_string()).unwrap_or_default()
    }

    /// Adapters loaded and unloaded while the server runs (#179), on the made-up engine: the account's own (no MAC, 403); a name only, from the one
    /// directory (a path, a name that is not plain, a name not there, a link out of it, a file past its bound: refused in words, never the server's
    /// paths); a load served at once; a second load of a name only in place (`load_inplace`), a version of its own; a request that began with the old
    /// version ends on it; an unload waits for the requests running with it, and a request that names it after is refused in words, not answered by
    /// the base model.
    #[test]
    fn adapters_load_and_unload_while_the_server_runs() {
        let _one = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!("glyd-lora-live-{}", crate::service::random_hex(6)));
        let dir = root.join("adapters");
        adapter(&dir.join("start"), 2, 1);
        adapter(&dir.join("sql"), 2, 2);
        let rt = crate::runtime::context::Context::new();
        let dir = std::fs::canonicalize(&dir).unwrap();
        let _ = rt.lora_dir.set(dir.clone());
        let start = crate::lora::read_dir("start", "start", &dir.join("start")).unwrap();
        let _ = rt.adapters.set(crate::lora::Set { list: vec![crate::lora::Served::of(&start)], default: 0 });
        let mut f = Fake::new(64, 32);
        f.adapters = 1;
        f.decode_delay = std::time::Duration::from_millis(40);
        let addr = serve_fake_in(f, None, 2, false, None, &[], rt.clone());
        let load = "/v1/load_lora_adapter";
        // (the account's own; a name alone, from the directory)
        assert_eq!(manage(addr, load, r#"{"lora_name":"sql"}"#, false).0, 403);
        let shown = dir.display().to_string();
        for (body, code, words) in [
            (r#"{"lora_name":"sql","lora_path":"/etc"}"#, 400, "lora_path"),
            (r#"{"lora_name":"../sql"}"#, 400, "lora_name"),
            (r#"{"lora_name":"none-such"}"#, 404, "no adapter none-such"),
            (r#"{"lora_name":"sql","load_inplace":"yes"}"#, 400, "load_inplace"),
            (r#"[1]"#, 400, "not a JSON object"),
        ] {
            let (c, b) = manage(addr, load, body, true);
            assert!(c == code && b.contains(words) && !b.contains(&shown), "{body}: {c} {b}");
        }
        // (a link out of the directory, and a file past its bound)
        let outside = root.join("outside");
        adapter(&outside, 2, 3);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, dir.join("link")).unwrap();
            let (c, b) = manage(addr, load, r#"{"lora_name":"link"}"#, true);
            assert!(c == 400 && b.contains("link out of") && !b.contains(&shown), "{c} {b}");
        }
        adapter(&dir.join("big"), 2, 4);
        std::fs::OpenOptions::new().write(true).open(dir.join("big").join(crate::lora::CONFIG)).unwrap().set_len(crate::lora::MOST_CONFIG + 1).unwrap();
        let (c, b) = manage(addr, load, r#"{"lora_name":"big"}"#, true);
        assert!(c == 413 && !b.contains(&shown), "{c} {b}");
        // (loaded: listed, a request that names it runs with it)
        let (c, b) = manage(addr, load, r#"{"lora_name":"sql"}"#, true);
        assert!(c == 200 && b.contains(r#""version":1"#) && b.contains(r#""replaced":false"#), "{c} {b}");
        assert_eq!(rt.adapters.select(Some("sql")), 2);
        let ask = |model: &str| call(addr, "/v1/completions", &format!(r#"{{"model":"{model}","prompt":" w1 w2","max_tokens":2,"temperature":0}}"#));
        let (c, b) = ask("sql");
        assert!(c == 200 && model_of(&b) == "sql", "{c} {b}");
        // (a second load of a name: only in place, a version of its own; a request that began with the old version ends on it, named so)
        let (c, b) = manage(addr, load, r#"{"lora_name":"sql"}"#, true);
        assert!(c == 400 && b.contains("load_inplace"), "{c} {b}");
        let long = std::thread::spawn(move || call(addr, "/v1/completions", r#"{"model":"sql","prompt":" w1 w2","max_tokens":12,"temperature":0}"#));
        std::thread::sleep(std::time::Duration::from_millis(100));
        let (c, b) = manage(addr, load, r#"{"lora_name":"sql","load_inplace":true}"#, true);
        assert!(c == 200 && b.contains(r#""version":2"#) && b.contains(r#""replaced":true"#), "{c} {b}");
        assert_eq!(rt.adapters.select(Some("sql")), 3, "the new version is a number of its own");
        let (c, b) = long.join().unwrap();
        assert!(c == 200 && model_of(&b) == "sql", "{c} {b}");
        // (an unload waits for the requests running with it; a request that names it after is refused in words)
        let long = std::thread::spawn(move || call(addr, "/v1/completions", r#"{"model":"sql","prompt":" w1 w2","max_tokens":12,"temperature":0}"#));
        std::thread::sleep(std::time::Duration::from_millis(100));
        let t = std::time::Instant::now();
        let (c, b) = manage(addr, "/v1/unload_lora_adapter", r#"{"lora_name":"sql"}"#, true);
        assert!(c == 200 && b.contains(r#""unloaded":true"#), "{c} {b}");
        let (c, b) = long.join().unwrap();
        assert!(c == 200 && model_of(&b) == "sql", "{c} {b}");
        assert!(t.elapsed() >= std::time::Duration::from_millis(100), "the unload answered before the request it waited for ended");
        let (c, b) = ask("sql");
        assert!(c == 404 && b.contains("unloaded"), "{c} {b}");
        assert_eq!(manage(addr, "/v1/unload_lora_adapter", r#"{"lora_name":"sql"}"#, true).0, 404);
        // (loaded again: served again, a new number)
        let (c, b) = manage(addr, "/load_lora_adapter", r#"{"lora_name":"sql"}"#, true);
        assert!(c == 200, "{c} {b}");
        assert_eq!(rt.adapters.select(Some("sql")), 4);
        let _ = std::fs::remove_dir_all(&root);
    }
}
