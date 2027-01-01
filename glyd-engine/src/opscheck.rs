//! The served model's checks the `gpu` CI job runs against a running server (.github/workflows/gpu-tests.yml): several users at once, the operational
//! endpoints and a graceful drain, and a scan of a process's listeners. A development build's commands (devcmd.rs):
//!
//!   glyd-engine concurrentcheck URL [--users 4] [--same] [--least 3] [--tokens 48]   several users at once against a served model (issue #138)
//!   glyd-engine opscheck MODEL [--port 8351] [--engine PATH]                       /health, /ready, /metrics, the traces and a graceful drain of a `serve` this starts
//!   glyd-engine listeners PID [PID...]                                              the TCP listeners a process and its children hold, each on loopback or not (Linux)
//!
//! These are scripts/ci_concurrent_check.py, tests/ops_check.py and scripts/listener_scan.py in Rust (the scripts through v0.35.1): the same requests,
//! the same checks in the same order, the same lines and exit codes.

use crate::args::Args;
use crate::ffi::{err, Error, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::time::{Duration, Instant};

/// A string as Python's repr() writes it (the scripts printed replies and prompts so): single quotes, or double when it holds a single quote and no double one.
fn repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => {
                o.push('\\');
                o.push(c)
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

/// The first `n` characters (Python's `s[:n]`).
fn head(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// A float as Python's repr() writes it: the shortest digits that read back, an exponent below 1e-4 and from 1e16.
fn pyf(f: f64) -> String {
    if !f.is_finite() {
        return if f.is_nan() {
            "nan".into()
        } else if f > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let sci = format!("{f:e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let (digits, exp): (String, i32) = (mantissa.replace('.', ""), exp.parse().unwrap_or(0));
    if !(-4..16).contains(&exp) {
        let frac = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        return format!("{sign}{}{frac}e{}{:02}", &digits[..1], if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    if exp < 0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize));
    }
    let point = exp as usize + 1;
    if digits.len() <= point {
        format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
    } else {
        format!("{sign}{}.{}", &digits[..point], &digits[point..])
    }
}

/// A JSON value as Python's repr() of what json.loads made of it (None, True, 'text', [1, 2], {'k': 1.5}).
fn pyv(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => {
            n.as_i64().map(|i| i.to_string()).or_else(|| n.as_u64().map(|u| u.to_string())).unwrap_or_else(|| pyf(n.as_f64().unwrap_or(f64::NAN)))
        }
        Value::String(s) => repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(pyv).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", repr(k), pyv(v))).collect::<Vec<_>>().join(", ")),
    }
}

/// An HTTP client that answers every status as the server sent it (urllib's HTTPError carried its code and body the same way).
fn client(timeout: Duration) -> crate::net::Client {
    crate::net::Client::new(move |b| b.http_status_as_error(false).timeout_global(Some(timeout)))
}

fn get_status(url: &str, timeout: Duration) -> Result<(u16, String)> {
    let mut r = client(timeout).get(url).and_then(|r| r.call()).map_err(|e| Error(format!("GET {url}: {e}")))?;
    let body = r.body_mut().read_to_string().map_err(|e| Error(format!("GET {url}: {e}")))?;
    Ok((r.status().as_u16(), body))
}

/// A GET's JSON, where the answer is 2xx (urlopen raised otherwise).
fn get_json(url: &str, timeout: Duration) -> Result<Value> {
    let (st, body) = get_status(url, timeout)?;
    if !(200..300).contains(&st) {
        return err(format!("GET {url}: HTTP Error {st}"));
    }
    serde_json::from_str(&body).map_err(|e| Error(format!("GET {url}: {e}")))
}

// ---- several users at once (scripts/ci_concurrent_check.py) ----------------------------------------------------------------------------------

const PROMPTS: [&str; 8] = [
    "What is 17 + 25? Answer with the number only.",
    "Name the three primary colors, separated by commas.",
    "Write one sentence about the moon.",
    "List the first five prime numbers.",
    "Translate 'good morning' into French and Spanish.",
    "What is the capital of Japan? One word.",
    "Count from one to ten in words.",
    "Give a synonym for 'quick'.",
];

/// A reply: its text, its tokens as the server counted them, its seconds, and its token ids (log-probabilities with `return_tokens_as_token_ids`).
#[derive(Debug)]
struct Asked {
    text: String,
    tokens: i64,
    secs: f64,
    ids: Vec<Value>,
}

impl Asked {
    /// As the script's repr() of its tuple printed a reply.
    fn repr(&self) -> String {
        format!("({}, {}, {}, [{}])", repr(&self.text), self.tokens, pyf(self.secs), self.ids.iter().map(pyv).collect::<Vec<_>>().join(", "))
    }
}

fn ask(url: &str, model: &str, prompt: &str, tokens: usize) -> Result<Asked> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens,
        "temperature": 0,
        "logprobs": true,
        "top_logprobs": 0,
        "return_tokens_as_token_ids": true,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let t = Instant::now();
    let to = format!("{url}/v1/chat/completions");
    let mut r = client(Duration::from_secs(600))
        .post(&to)
        .and_then(|r| r.header("Content-Type", "application/json").send(body.to_string().as_str()))
        .map_err(|e| Error(format!("POST {to}: {e}")))?;
    let st = r.status().as_u16();
    let text = r.body_mut().read_to_string().map_err(|e| Error(format!("POST {to}: {e}")))?;
    if !(200..300).contains(&st) {
        return err(format!("HTTP Error {st}: {}", head(&text, 200)));
    }
    let out: Value = serde_json::from_str(&text).map_err(|e| Error(format!("POST {to}: {e}")))?;
    let c = &out["choices"][0];
    let ids = c["logprobs"]["content"].as_array().map(|a| a.iter().map(|x| x["token"].clone()).collect()).unwrap_or_default();
    let tokens = out["usage"]["completion_tokens"].as_i64().ok_or_else(|| Error(format!("POST {to}: no usage.completion_tokens")))?;
    Ok(Asked { text: c["message"]["content"].as_str().unwrap_or("").to_string(), tokens, secs: t.elapsed().as_secs_f64(), ids })
}

/// Asks each prompt alone, one after another (greedy, the reference), then all of them at once, and compares their token ids: with --same every reply at once
/// must be the reply alone, token for token (GLYD_ENGINE_BATCH_PREFILL=0); otherwise at least --least of them must be, and none may fail or come back with no token
/// (prompts run together may take another product route, whose last bits can change a later greedy token). A reply's text is not what is compared: a random
/// model's tokens can all be ones its tokenizer spells as nothing, alone as at once. It also checks that the server says it runs that many at once
/// (/v1/glyd/info, limits.concurrency) and that its decode steps had several rows (/stats, steps_by_rows). The times are printed, not judged: a speed bar needs a
/// GPU of its own (glyd-engine/docs/bench.md). The exit code is the number of failures.
pub fn concurrent(a: &Args) -> Result<()> {
    let url = a.need(1, "the server's URL")?.trim_end_matches('/').to_string();
    let (users, least, tokens) = (a.num("users", 4i64)?, a.num("least", 3i64)?, a.num("tokens", 48usize)?);
    let mut fails = 0;
    let t60 = Duration::from_secs(60);
    let model = get_json(&format!("{url}/v1/models"), t60)?["data"][0]["id"].as_str().ok_or_else(|| Error("/v1/models: no data[0].id".into()))?.to_string();
    let info = get_json(&format!("{url}/v1/glyd/info"), t60)?;
    let runs = &info["limits"]["concurrency"];
    println!("{model}: the server runs {} at once", pyv(runs));
    if runs.as_i64().is_none_or(|n| n < users) {
        println!("FAIL concurrency {}, where {users} were asked for", pyv(runs));
        fails += 1;
    }
    let prompts: Vec<&str> = PROMPTS.iter().take(users.max(0) as usize).copied().collect();
    let alone: Vec<Asked> = prompts.iter().map(|p| ask(&url, &model, p, tokens)).collect::<Result<_>>()?;
    let before = get_json(&format!("{url}/stats"), t60)?;
    let go = std::sync::Arc::new(std::sync::Barrier::new(prompts.len()));
    let t0 = Instant::now();
    let together: Vec<Result<Asked>> = std::thread::scope(|s| {
        let handles: Vec<_> = prompts
            .iter()
            .map(|p| {
                let (go, url, model) = (go.clone(), &url, &model);
                s.spawn(move || {
                    go.wait();
                    ask(url, model, p, tokens)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| err("a user's thread panicked"))).collect()
    });
    let wall = t0.elapsed().as_secs_f64();
    let after = get_json(&format!("{url}/stats"), t60)?;
    let mut same = 0;
    for (i, ((p, a1), a2)) in prompts.iter().zip(&alone).zip(&together).enumerate() {
        let a2 = match a2 {
            Ok(r) if r.tokens != 0 && !r.ids.is_empty() => r,
            Ok(r) => {
                println!("FAIL {i}: {}: {}", repr(p), r.repr());
                fails += 1;
                continue;
            }
            Err(e) => {
                println!("FAIL {i}: {}: {}", repr(p), e.msg);
                fails += 1;
                continue;
            }
        };
        let eq = a1.ids == a2.ids;
        same += i64::from(eq);
        println!(
            "{} {i}: {} tokens alone in {:.2} s, {} at once in {:.2} s: {}",
            if eq { "same" } else { "DIFF" },
            a1.tokens,
            a1.secs,
            a2.tokens,
            a2.secs,
            repr(&head(&a2.text, 80))
        );
        if !eq {
            let k = a1.ids.iter().zip(&a2.ids).position(|(x, y)| x != y).unwrap_or(a1.ids.len().min(a2.ids.len()));
            println!("     first different token: {k}; alone: {}\n     once:  {}", repr(&head(&a1.text, 200)), repr(&head(&a2.text, 200)));
        }
    }
    let rows_of = |v: &Value| v["steps_by_rows"].as_array().cloned().unwrap_or_default();
    let rows: Vec<i64> = rows_of(&after).iter().zip(rows_of(&before).iter()).map(|(x, y)| x.as_i64().unwrap_or(0) - y.as_i64().unwrap_or(0)).collect();
    let several: i64 = rows.iter().skip(2).sum();
    let total: i64 = together.iter().filter_map(|x| x.as_ref().ok()).map(|x| x.tokens).sum();
    println!(
        "at once: {total} tokens in {wall:.2} s ({:.1} tokens/s); alone one after another: {:.2} s",
        total as f64 / wall,
        alone.iter().map(|x| x.secs).sum::<f64>()
    );
    println!("decode steps by rows during the burst: [{}]", rows.iter().map(i64::to_string).collect::<Vec<_>>().join(", "));
    if several == 0 {
        println!("FAIL no decode step had more than one row");
        fails += 1;
    }
    let n = prompts.len() as i64;
    let need = if a.has("same") { n } else { least.min(n) };
    if same < need {
        println!("FAIL {same} of {n} replies at once are the reply alone, {need} asked for");
        fails += 1;
    }
    if fails == 0 {
        println!("PASS");
        Ok(())
    } else {
        println!("{fails} failures");
        std::process::exit(fails.min(255));
    }
}

// ---- the listeners of a process (scripts/listener_scan.py) ----------------------------------------------------------------------------------

/// Whether an address is this computer's own: 127.0.0.0/8, ::1, or ::ffff:127.x.y.z.
fn loopback(ip: &std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(a) => a.is_loopback(),
        std::net::IpAddr::V6(a) => a.is_loopback() || a.to_ipv4_mapped().is_some_and(|m| m.is_loopback()),
    }
}

/// /proc/net/tcp's address: four bytes (or sixteen, in groups of four) each group in the host's order.
fn decode(hex: &str, v6: bool) -> Option<std::net::IpAddr> {
    let b: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect::<Option<_>>()?;
    let swapped: Vec<u8> = b.chunks(4).flat_map(|c| c.iter().rev().copied()).collect();
    if v6 {
        <[u8; 16]>::try_from(swapped).ok().map(|a| std::net::IpAddr::V6(a.into()))
    } else {
        <[u8; 4]>::try_from(swapped).ok().map(|a| std::net::IpAddr::V4(a.into()))
    }
}

/// {inode: (ip, port)} of every TCP socket in LISTEN state on this computer.
fn listening() -> BTreeMap<u64, (std::net::IpAddr, u16)> {
    let mut out = BTreeMap::new();
    for (name, v6) in [("tcp", false), ("tcp6", true)] {
        let Ok(text) = std::fs::read_to_string(format!("/proc/net/{name}")) else { continue };
        for l in text.lines().skip(1) {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.get(3) == Some(&"0A") {
                let (Some((addr, port)), Some(inode)) = (f[1].split_once(':'), f.get(9).and_then(|i| i.parse().ok())) else { continue };
                if let (Some(ip), Ok(port)) = (decode(addr, v6), u16::from_str_radix(port, 16)) {
                    out.insert(inode, (ip, port));
                }
            }
        }
    }
    out
}

fn children(pid: u32, seen: &mut BTreeSet<u32>) {
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else { return };
    for t in tasks.flatten() {
        let Ok(text) = std::fs::read_to_string(t.path().join("children")) else { continue };
        for c in text.split_whitespace().filter_map(|c| c.parse().ok()) {
            if seen.insert(c) {
                children(c, seen);
            }
        }
    }
}

fn inodes(pid: u32) -> BTreeSet<u64> {
    let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fd")) else { return BTreeSet::new() };
    fds.flatten()
        .filter_map(|fd| std::fs::read_link(fd.path()).ok())
        .filter_map(|l| l.to_str()?.strip_prefix("socket:[")?.strip_suffix(']')?.parse().ok())
        .collect()
}

/// [(pid, ip, port)] of the listeners the processes and their children hold.
pub fn listeners(pids: &[u32]) -> Vec<(u32, std::net::IpAddr, u16)> {
    let mut every: BTreeSet<u32> = pids.iter().copied().collect();
    for &p in pids {
        children(p, &mut every);
    }
    let table = listening();
    let mut found = Vec::new();
    for p in every {
        for i in inodes(p) {
            if let Some(&(ip, port)) = table.get(&i) {
                found.push((p, ip, port));
            }
        }
    }
    found
}

/// The scan's lines, and its exit code: 0 every listener on loopback, 1 one that is not, 2 none found.
fn scan(pids: &[u32]) -> (String, i32) {
    let found = listeners(pids);
    let mut out = String::new();
    for (p, ip, port) in &found {
        out += &format!("pid {p} listens on {ip}:{port}{}\n", if loopback(ip) { "" } else { "   <-- not this computer's own address" });
    }
    if found.is_empty() {
        out += "no listener found (is the process up?)\n";
        return (out, 2);
    }
    (out, i32::from(found.iter().any(|f| !loopback(&f.1))))
}

/// Every TCP socket in LISTEN state the processes, and the processes they started, hold: exit 0 if every one is on a loopback address (127.0.0.0/8, ::1);
/// exit 1 and the offenders where one is on 0.0.0.0, :: or a network address (Linux: /proc).
pub fn listeners_cmd(a: &Args) -> Result<()> {
    let pids: Vec<u32> = a.pos[1..].iter().map(|p| p.parse().map_err(|_| Error(format!("{p}: not a process id")))).collect::<Result<_>>()?;
    if pids.is_empty() {
        return err("usage: glyd-engine listeners PID [PID...]");
    }
    let (out, code) = scan(&pids);
    print!("{out}");
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

// ---- the operational endpoints and the drain (tests/ops_check.py) ---------------------------------------------------------------------------

/// Seconds the server is told to wait (--drain-timeout).
const DRAIN_BOUND: u64 = 60;
const LOG: &str = "/tmp/ops-serve.log";

/// {metric line name with labels: value} of a scrape, in its order, each line checked to be Prometheus's text format.
fn samples(text: &str) -> std::result::Result<Vec<(String, f64)>, String> {
    let mut out: Vec<(String, f64)> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // `([a-z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?) (\S+)`, the whole line
        let bad = || format!("not a sample line: {}", repr(line));
        let first = line.chars().next().ok_or_else(bad)?;
        if !(first.is_ascii_lowercase() || first == '_' || first == ':') {
            return Err(bad());
        }
        let n = line.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':')).unwrap_or(line.len());
        let mut end = n;
        if line[n..].starts_with('{') {
            end = n + line[n..].find('}').ok_or_else(bad)? + 1;
        }
        let value = line[end..].strip_prefix(' ').filter(|v| !v.is_empty() && !v.chars().any(char::is_whitespace)).ok_or_else(bad)?;
        let v = match value {
            "+Inf" | "Inf" | "inf" | "+inf" => f64::INFINITY,
            "-Inf" | "-inf" => f64::NEG_INFINITY,
            "NaN" | "nan" => f64::NAN,
            v => v.parse().map_err(|_| format!("could not convert string to float: {}", repr(v)))?,
        };
        let name = line[..end].to_string();
        match out.iter_mut().find(|(k, _)| *k == name) {
            Some(s) => s.1 = v,
            None => out.push((name, v)),
        }
    }
    Ok(out)
}

fn sample(s: &[(String, f64)], name: &str) -> std::result::Result<f64, String> {
    s.iter().find(|(k, _)| k == name).map(|(_, v)| *v).ok_or_else(|| format!("KeyError: {}", repr(name)))
}

/// (count, sum) of a histogram, after checking its buckets are cumulative and end at the count.
fn histogram(s: &[(String, f64)], name: &str) -> std::result::Result<(f64, f64), String> {
    let buckets: Vec<&(String, f64)> = s.iter().filter(|(k, _)| k.starts_with(&format!("{name}_bucket"))).collect();
    if buckets.is_empty() {
        return Err(format!("{name} has no buckets"));
    }
    let vals: Vec<f64> = buckets.iter().map(|b| b.1).collect();
    if vals.windows(2).any(|w| w[0] > w[1]) {
        return Err(format!("{name}'s buckets are not cumulative: [{}]", vals.iter().map(|v| pyf(*v)).collect::<Vec<_>>().join(", ")));
    }
    let count = sample(s, &format!("{name}_count"))?;
    let last = buckets[buckets.len() - 1];
    if last.1 != count || !last.0.contains("le=\"+Inf\"") {
        return Err(format!("{name}: +Inf is {}, count {}", pyf(last.1), pyf(count)));
    }
    Ok((count, sample(s, &format!("{name}_sum"))?))
}

/// The local OTLP collector: the server's traces come here (OpenTelemetry's own variable). Each POST's JSON body to /v1/traces is kept; every request is answered `{}`.
struct Collector {
    port: u16,
    traces: std::sync::Arc<std::sync::Mutex<Vec<Value>>>,
}

impl Collector {
    fn start() -> Result<Collector> {
        let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| Error(format!("the collector: {e}")))?;
        let port = l.local_addr().map_err(|e| Error(e.to_string()))?.port();
        let traces = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let kept = traces.clone();
        std::thread::spawn(move || {
            for c in l.incoming().flatten() {
                let kept = kept.clone();
                std::thread::spawn(move || {
                    let _ = Self::one(c, &kept);
                });
            }
        });
        Ok(Collector { port, traces })
    }

    /// One request (HTTP/1.0: answered, then the connection closed).
    fn one(c: std::net::TcpStream, kept: &std::sync::Mutex<Vec<Value>>) -> std::io::Result<()> {
        let mut r = BufReader::new(crate::os::another(&c)?);
        let mut first = String::new();
        r.read_line(&mut first)?;
        let mut len = 0usize;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body)?;
        let mut w = c;
        if first.starts_with("POST ") && first.split_whitespace().nth(1) == Some("/v1/traces") {
            if let Ok(v) = serde_json::from_slice(&body) {
                kept.lock().unwrap_or_else(|p| p.into_inner()).push(v);
            }
        }
        w.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}")?;
        w.flush()
    }
}

/// The served model being checked: its process, and what a failure prints.
struct Served {
    child: std::process::Child,
    base: String,
}

impl Served {
    /// "FAIL: msg", the server killed, the end of its log; exit 1.
    fn fail(&mut self, msg: impl std::fmt::Display) -> ! {
        println!("FAIL: {msg}");
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
        }
        if let Ok(text) = std::fs::read(LOG) {
            println!("{}", tail(&String::from_utf8_lossy(&text), 4000));
        }
        std::process::exit(1)
    }

    fn check(&mut self, ok: bool, msg: impl FnOnce() -> String) {
        if !ok {
            let m = msg();
            self.fail(m)
        }
    }

    fn get(&self, path: &str, secs: u64) -> Result<(u16, String)> {
        get_status(&format!("{}{path}", self.base), Duration::from_secs(secs))
    }

    fn got(&mut self, path: &str, secs: u64) -> (u16, String) {
        match self.get(path, secs) {
            Ok(r) => r,
            Err(e) => self.fail(e),
        }
    }
}

/// The last `n` characters of a text (Python's `text[-n:]`).
fn tail(text: &str, n: usize) -> String {
    let c: Vec<char> = text.chars().collect();
    c[c.len().saturating_sub(n)..].iter().collect()
}

fn chat_body(model: &str, max_tokens: usize, stream: bool, prompt: &str) -> String {
    json!({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": stream, "temperature": 0}).to_string()
}

const STORY: &str = "Write a long story about a lighthouse keeper and a ship.";

#[cfg(unix)]
fn sigterm(pid: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    // SAFETY: kill(2) on a process this one started, with SIGTERM (15).
    unsafe {
        kill(pid as i32, 15);
    }
}

#[cfg(not(unix))]
fn sigterm(_pid: u32) {}

/// What the long reply streamed while the server drained: (chunks, `data: [DONE]` seen, its finish reason, its error, whether it ended).
#[derive(Default, Debug, Clone)]
struct Long {
    started: bool,
    chunks: usize,
    done: bool,
    finish: Option<String>,
    error: Option<String>,
    ended: bool,
}

impl Long {
    /// As the script printed its dict of them (the counts are in it once the reply ended).
    fn repr(&self) -> String {
        let mut parts = Vec::new();
        if self.started {
            parts.push("'started': True".to_string());
        }
        if let Some(e) = &self.error {
            parts.push(format!("'error': {}", repr(e)));
        }
        if self.ended {
            parts.push(format!("'chunks': {}", self.chunks));
            parts.push(format!("'done': {}", if self.done { "True" } else { "False" }));
            parts.push(format!("'finish': {}", self.finish.as_deref().map_or("None".into(), repr)));
        }
        format!("{{{}}}", parts.join(", "))
    }
}

/// The operational endpoints of a served model, on a GPU: /health, /ready and /metrics (Prometheus's text format, the families an operator needs, filled by real
/// requests), its traces, and a graceful drain: SIGTERM while a request is streaming stops the server taking requests (/ready 503, a new request 503), lets that
/// request end whole, and the process exits 0 inside the bound. Exit 0: all of it held.
pub fn ops(a: &Args) -> Result<()> {
    let model = a.need(1, "the model to serve")?.to_string();
    let port: u16 = a.num("port", 8351u16)?;
    let engine = match a.flag("engine") {
        Some(e) => std::path::PathBuf::from(e),
        None => std::env::current_exe().map_err(|e| Error(format!("this program: {e}")))?,
    };
    let base = format!("http://127.0.0.1:{port}");
    let collector = Collector::start()?;
    let log = std::fs::File::create(LOG).map_err(|e| Error(format!("{LOG}: {e}")))?;
    let child = std::process::Command::new(&engine)
        .args(["serve", &model, "--port", &port.to_string(), "--ctx", "4096", "--users", "2", "--no-draft", "--ollama-port"])
        .arg((port + 1).to_string())
        .args(["--drain-timeout", &DRAIN_BOUND.to_string()])
        .env("OTEL_EXPORTER_OTLP_ENDPOINT", format!("http://127.0.0.1:{}", collector.port))
        .env("OTEL_SERVICE_NAME", "glyd-ci")
        .stdout(log.try_clone().map_err(|e| Error(e.to_string()))?)
        .stderr(log)
        .spawn()
        .map_err(|e| Error(format!("{}: {e}", engine.display())))?;
    let mut s = Served { child, base: base.clone() };

    // ---- alive, then ready once the model is loaded ----
    let t0 = Instant::now();
    loop {
        if matches!(s.get("/ready", 3), Ok((200, _))) {
            break;
        }
        if !matches!(s.child.try_wait(), Ok(None)) {
            s.fail("the server ended before it was ready");
        }
        if t0.elapsed() > Duration::from_secs(1800) {
            s.fail("the server was not ready in 30 minutes");
        }
        std::thread::sleep(Duration::from_secs(2));
    }
    println!("ready after {:.0} s", t0.elapsed().as_secs_f64());
    let h = s.got("/health", 10).0;
    s.check(h == 200, || "/health".into());
    let (st, body) = s.got("/ready", 10);
    let status = serde_json::from_str::<Value>(&body).ok().map(|v| v["status"].clone());
    s.check(st == 200 && status.as_ref().and_then(Value::as_str) == Some("ready"), || format!("({st}, {})", repr(&body)));

    // ---- a default `glyd serve` listens on this computer's own address and nowhere else (P11, #222) ----
    if cfg!(target_os = "linux") {
        let (scanned, code) = scan(&[s.child.id()]);
        println!("{}", scanned.trim());
        s.check(code == 0, || format!("a listener that is not on this computer's own address:\n{scanned}"));
        s.check(scanned.contains(&format!(":{port}")) && scanned.contains(&format!(":{}", port + 1)), || {
            "the scan did not see the server's port and Ollama's".into()
        });
    } else {
        println!("the listeners were not scanned: the scan reads /proc, which this system has not");
    }

    // ---- the metrics, after one request whole and one streamed ----
    let scrape = |s: &mut Served, secs: u64| -> Vec<(String, f64)> {
        let (_, text) = s.got("/metrics", secs);
        match samples(&text) {
            Ok(v) => v,
            Err(e) => s.fail(e),
        }
    };
    let before = scrape(&mut s, 10);
    let post = |body: String, secs: u64| {
        client(Duration::from_secs(secs))
            .post(&format!("{base}/v1/chat/completions"))
            .and_then(|r| r.header("Content-Type", "application/json").send(body.as_str()))
    };
    match post(chat_body(&model, 32, false, STORY), 300) {
        Ok(mut r) => {
            let st = r.status().as_u16();
            let whole = r.body_mut().read_to_string().ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
            s.check(st == 200 && whole.is_some(), || format!("the reply whole: HTTP {st}"));
        }
        Err(e) => s.fail(format!("the reply whole: {e}")),
    }
    let mut tokens = 0;
    match post(chat_body(&model, 64, true, STORY), 300) {
        Ok(r) => {
            let st = r.status().as_u16();
            s.check(st == 200, || format!("the streamed reply: HTTP {st}"));
            for line in BufReader::new(r.into_body().into_reader()).lines() {
                match line {
                    Ok(l) if l.trim().starts_with("data: {") => tokens += 1,
                    Ok(_) => {}
                    Err(e) => s.fail(format!("the streamed reply: {e}")),
                }
            }
        }
        Err(e) => s.fail(format!("the streamed reply: {e}")),
    }
    s.check(tokens > 5, || "the streamed reply had no tokens".into());
    let m = scrape(&mut s, 10);
    let v = |s: &mut Served, m: &[(String, f64)], k: &str| match sample(m, k) {
        Ok(x) => x,
        Err(e) => s.fail(e),
    };
    for name in
        ["glyd_build_info", "glyd_uptime_seconds", "glyd_ready", "glyd_draining", "glyd_requests_in_flight", "glyd_queue_depth", "glyd_sequences_running"]
    {
        s.check(m.iter().any(|(k, _)| k.starts_with(name)), || format!("{name} missing"));
    }
    let (ready, draining) = (v(&mut s, &m, "glyd_ready"), v(&mut s, &m, "glyd_draining"));
    s.check(ready == 1.0 && draining == 0.0, || "glyd_ready is not 1, or glyd_draining not 0".into());
    let req = "glyd_requests_total{api=\"chat_completions\"}";
    let counted = v(&mut s, &m, req) - v(&mut s, &before, req);
    s.check(counted >= 2.0, || "the two requests were not counted".into());
    let made = v(&mut s, &m, "glyd_generated_tokens_total") - v(&mut s, &before, "glyd_generated_tokens_total");
    s.check(made >= 20.0, || "tokens were not counted".into());
    let prompt = v(&mut s, &m, "glyd_prompt_tokens_total") > v(&mut s, &before, "glyd_prompt_tokens_total");
    s.check(prompt, || "prompt tokens were not counted".into());
    let hist = |s: &mut Served, name: &str| match histogram(&m, name) {
        Ok(h) => h,
        Err(e) => s.fail(e),
    };
    let (ttft, tpot) = (hist(&mut s, "glyd_time_to_first_token_seconds"), hist(&mut s, "glyd_time_per_output_token_seconds"));
    hist(&mut s, "glyd_request_duration_seconds");
    let pair = |h: (f64, f64)| format!("({}, {})", pyf(h.0), pyf(h.1));
    s.check(ttft.0 >= 2.0 && 0.0 < ttft.1 / ttft.0 && ttft.1 / ttft.0 < 120.0, || format!("first-token histogram {}", pair(ttft)));
    s.check(tpot.0 >= 20.0 && 0.0 < tpot.1 / tpot.0 && tpot.1 / tpot.0 < 5.0, || format!("per-token histogram {}", pair(tpot)));
    // (two users: the scheduler runs, which has the KV cache's pages and the queue; one user at a lossy level is the engine's own loop, which has none and says nothing of them)
    let kv = sample(&m, "glyd_kv_cache_pages").ok();
    let ratio = sample(&m, "glyd_kv_cache_usage_ratio").ok();
    s.check(kv.is_none_or(|k| k > 0.0 && ratio.is_some_and(|r| (0.0..=1.0).contains(&r))), || "the KV cache's pages".into());
    if kv.is_none() {
        println!("NOTE: no KV cache pages were told: the server ran its own loop, not the scheduler; the server's log:");
        println!("{}", tail(&String::from_utf8_lossy(&std::fs::read(LOG).unwrap_or_default()), 1500));
    }
    let gpu: Vec<f64> = m.iter().filter(|(k, _)| k.starts_with("glyd_gpu_memory_used_bytes")).map(|(_, v)| *v).collect();
    let most = gpu.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    s.check(!gpu.is_empty() && most > (1u64 << 28) as f64, || {
        format!("the GPU's memory in use: [{}]", gpu.iter().map(|g| pyf(*g)).collect::<Vec<_>>().join(", "))
    });
    let kv_told = match kv.filter(|k| *k != 0.0) {
        Some(k) => format!("{:.3} used of {} pages", ratio.unwrap_or(0.0), k.trunc() as i64),
        None => "not told".into(),
    };
    println!(
        "metrics ok: first token {:.0} ms mean, {:.1} ms a token, KV {kv_told}, GPU {:.1} GiB",
        1000.0 * ttft.1 / ttft.0,
        1000.0 * tpot.1 / tpot.0,
        most / (1u64 << 30) as f64
    );

    // ---- the traces: a request span for each request, with its prompt pass and decode beneath (the collector got them within a few seconds) ----
    let spans_now = || -> Vec<Value> {
        let t = collector.traces.lock().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::new();
        for body in t.iter() {
            for rs in body["resourceSpans"].as_array().into_iter().flatten() {
                for ss in rs["scopeSpans"].as_array().into_iter().flatten() {
                    out.extend(ss["spans"].as_array().into_iter().flatten().cloned());
                }
            }
        }
        out
    };
    let t = Instant::now();
    let (mut spans, mut roots);
    loop {
        spans = spans_now();
        roots = spans.iter().filter(|sp| sp["name"] == "glyd.request").cloned().collect::<Vec<_>>();
        if roots.len() >= 2 || t.elapsed() >= Duration::from_secs(15) {
            break;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    s.check(roots.len() >= 2, || {
        format!("the collector got {} spans: [{}]", spans.len(), spans.iter().map(|sp| pyv(&sp["name"])).collect::<Vec<_>>().join(", "))
    });
    let first = collector.traces.lock().unwrap_or_else(|p| p.into_inner()).first().cloned().unwrap_or(Value::Null);
    let mut service = serde_json::Map::new();
    for rs in first["resourceSpans"].as_array().into_iter().flatten() {
        for at in rs["resource"]["attributes"].as_array().into_iter().flatten() {
            if let Some(k) = at["key"].as_str() {
                service.insert(k.to_string(), at["value"].clone());
            }
        }
    }
    let service = Value::Object(service);
    s.check(service["service.name"]["stringValue"] == "glyd-ci", || pyv(&service));
    for root in roots.iter().take(2) {
        let kids: BTreeSet<String> = spans
            .iter()
            .filter(|sp| sp.get("parentSpanId") == Some(&root["spanId"]) && sp["traceId"] == root["traceId"])
            .filter_map(|sp| sp["name"].as_str().map(String::from))
            .collect();
        s.check(kids.contains("glyd.prefill") && kids.contains("glyd.decode"), || {
            let set = kids.iter().map(|k| repr(k)).collect::<Vec<_>>().join(", ");
            format!("the parts of a request: {}", if kids.is_empty() { "set()".to_string() } else { format!("{{{set}}}") })
        });
        let mut attrs = serde_json::Map::new();
        for at in root["attributes"].as_array().into_iter().flatten() {
            if let Some(k) = at["key"].as_str() {
                attrs.insert(k.to_string(), at["value"].clone());
            }
        }
        let made = attrs.get("glyd.generated_tokens").and_then(|v| v["intValue"].as_str().and_then(|n| n.parse::<i64>().ok()).or(v["intValue"].as_i64()));
        let why = attrs.get("glyd.finish_reason").and_then(|v| v["stringValue"].as_str());
        let attrs = Value::Object(attrs.clone());
        s.check(made.is_some_and(|n| n > 0) && matches!(why, Some("stop" | "length")), || pyv(&attrs));
    }
    let exported = s.got("/metrics", 10).1.contains("glyd_trace_spans_exported_total");
    s.check(exported, || "glyd_trace_spans_exported_total is not in /metrics".into());
    println!("traces ok: {} requests, {} spans in the collector", roots.len(), spans.len());

    // ---- the drain: SIGTERM while a reply is streaming ----
    let state = std::sync::Arc::new(std::sync::Mutex::new(Long::default()));
    let (tx, rx) = std::sync::mpsc::channel();
    {
        let (state, body, base) = (state.clone(), chat_body(&model, 400, true, "Count from 1 to 300, one number to a line, and nothing else."), base.clone());
        std::thread::spawn(move || {
            let set = |f: &dyn Fn(&mut Long)| f(&mut state.lock().unwrap_or_else(|p| p.into_inner()));
            let r = client(Duration::from_secs(300))
                .post(&format!("{base}/v1/chat/completions"))
                .and_then(|r| r.header("Content-Type", "application/json").send(body.as_str()));
            let run = || -> std::result::Result<(), String> {
                let r = r.map_err(|e| e.to_string())?;
                let st = r.status().as_u16();
                if st != 200 {
                    return Err(format!("HTTPError: HTTP Error {st}"));
                }
                for line in BufReader::new(r.into_body().into_reader()).lines() {
                    let line = line.map_err(|e| e.to_string())?;
                    let line = line.trim();
                    if line == "data: [DONE]" {
                        set(&|l| l.done = true);
                    } else if let Some(d) = line.strip_prefix("data: ").filter(|d| d.starts_with('{')) {
                        set(&|l| {
                            l.chunks += 1;
                            if l.chunks == 3 {
                                l.started = true;
                            }
                        });
                        let v: Value = serde_json::from_str(d).map_err(|e| e.to_string())?;
                        if let Some(f) = v["choices"].as_array().and_then(|c| c.first()).and_then(|c| c["finish_reason"].as_str()).filter(|f| !f.is_empty()) {
                            let f = f.to_string();
                            set(&|l| l.finish = Some(f.clone()));
                        }
                    }
                }
                Ok(())
            };
            if let Err(e) = run() {
                set(&|l| l.error = Some(e.clone()));
            }
            set(&|l| l.ended = true);
            let _ = tx.send(());
        });
    }
    let t = Instant::now();
    loop {
        let now = state.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if now.started {
            break;
        }
        if t.elapsed() > Duration::from_secs(120) || now.error.is_some() {
            s.fail(format!("the long reply did not start: {}", now.repr()));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    sigterm(s.child.id());
    let sigterm_at = Instant::now();
    // readiness turns 503 (draining) at once; the process is alive; a new request is refused; the metrics say so; the reply in flight is still coming
    let (mut st, mut body) = (0, String::new());
    for _ in 0..100 {
        (st, body) = s.got("/ready", 3);
        if st == 503 {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let status = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["status"].as_str().map(String::from));
    s.check(st == 503 && status.as_deref() == Some("draining"), || format!("/ready while draining: {st} {body}"));
    let h = s.got("/health", 3).0;
    s.check(h == 200, || "/health while draining".into());
    match post(chat_body(&model, 8, false, STORY), 10) {
        Ok(r) if (200..300).contains(&r.status().as_u16()) => s.fail("a request was taken while draining"),
        Ok(r) => {
            let code = r.status().as_u16();
            let retry = r.headers().get("retry-after").is_some_and(|v| !v.is_empty());
            let heads = r.headers().iter().map(|(k, v)| format!("{}: {}", repr(k.as_str()), repr(v.to_str().unwrap_or("")))).collect::<Vec<_>>().join(", ");
            s.check(code == 503 && retry, || format!("({code}, {{{heads}}})"));
        }
        Err(e) => s.fail(format!("a request while draining: {e}")),
    }
    let m = scrape(&mut s, 3);
    let (draining, ready) = (v(&mut s, &m, "glyd_draining"), v(&mut s, &m, "glyd_ready"));
    s.check(draining == 1.0 && ready == 0.0, || "the metrics did not say draining".into());
    let flight = v(&mut s, &m, "glyd_requests_in_flight");
    s.check(flight >= 1.0, || "the long reply was over before the drain was looked at: it proves nothing; lengthen it".into());
    println!("draining: /ready 503, new request 503, /health 200, in flight {}", flight.trunc() as i64);
    // the reply that was in flight ends whole, and the process exits 0 inside the bound
    let ended = rx.recv_timeout(Duration::from_secs(DRAIN_BOUND)).is_ok();
    s.check(ended, || "the reply in flight did not end".into());
    let long = state.lock().unwrap_or_else(|p| p.into_inner()).clone();
    s.check(long.error.is_none() && long.done && matches!(long.finish.as_deref(), Some("stop" | "length")), || {
        format!("the reply in flight was cut: {}", long.repr())
    });
    let t = Instant::now();
    let code = loop {
        match s.child.try_wait() {
            Ok(Some(c)) => break c,
            _ if t.elapsed() > Duration::from_secs(DRAIN_BOUND) => s.fail("the server did not exit within the bound after SIGTERM"),
            _ => std::thread::sleep(Duration::from_millis(100)),
        }
    };
    let text = String::from_utf8_lossy(&std::fs::read(LOG).unwrap_or_default()).into_owned();
    s.check(code.success(), || format!("exit status {}\n{}", code.code().map_or_else(|| code.to_string(), |c| c.to_string()), tail(&text, 2000)));
    s.check(text.contains("drained: every request ended"), || tail(&text, 2000));
    println!(
        "drained: the reply in flight ended whole ({} chunks, {}), exit 0 {:.1} s after SIGTERM",
        long.chunks,
        long.finish.as_deref().unwrap_or("None"),
        sigterm_at.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_scrape_as_the_script_did() {
        let text = "# HELP x\nglyd_ready 1\nglyd_requests_total{api=\"chat_completions\"} 3\nh_bucket{le=\"0.1\"} 1\nh_bucket{le=\"+Inf\"} 2\nh_count 2\nh_sum 0.5\n\n";
        let s = samples(text).unwrap();
        assert_eq!(s.len(), 6);
        assert_eq!(histogram(&s, "h").unwrap(), (2.0, 0.5));
        assert_eq!(sample(&s, "glyd_requests_total{api=\"chat_completions\"}").unwrap(), 3.0);
        // (the script's assertion texts)
        assert_eq!(samples("Bad 1").unwrap_err(), "not a sample line: 'Bad 1'");
        assert_eq!(samples("a  1").unwrap_err(), "not a sample line: 'a  1'");
        assert_eq!(samples("a{b=\"c\" 1").unwrap_err(), "not a sample line: 'a{b=\"c\" 1'");
        assert_eq!(
            histogram(&samples("h_bucket 2\nh_bucket{x} 1\nh_count 1\nh_sum 1").unwrap(), "h").unwrap_err(),
            "h's buckets are not cumulative: [2.0, 1.0]"
        );
        assert_eq!(histogram(&samples("h_bucket{le=\"+Inf\"} 2\nh_count 3\nh_sum 1").unwrap(), "h").unwrap_err(), "h: +Inf is 2.0, count 3.0");
        assert_eq!(histogram(&s, "g").unwrap_err(), "g has no buckets");
        assert_eq!(samples("a NaN\nb +Inf").unwrap()[1].1, f64::INFINITY);
    }

    #[test]
    fn writes_values_as_python() {
        assert_eq!([0.5, 2.0, 1e-7, 1e16, 123456789.125, 0.1].map(pyf), ["0.5", "2.0", "1e-07", "1e+16", "123456789.125", "0.1"]);
        assert_eq!(repr("it's"), "\"it's\"");
        assert_eq!(repr("a'b\"c\n"), "'a\\'b\"c\\n'");
        assert_eq!(pyv(&json!({"a": [1, 2.5, null, true, "x"]})), "{'a': [1, 2.5, None, True, 'x']}");
        assert_eq!(
            Long { started: true, chunks: 4, done: true, finish: Some("stop".into()), error: None, ended: true }.repr(),
            "{'started': True, 'chunks': 4, 'done': True, 'finish': 'stop'}"
        );
        assert_eq!(Long { error: Some("timed out".into()), ..Long::default() }.repr(), "{'error': 'timed out'}");
    }

    #[test]
    fn reads_proc_net_tcp_addresses() {
        assert_eq!(decode("0100007F", false).unwrap().to_string(), "127.0.0.1");
        assert_eq!(decode("00000000", false).unwrap().to_string(), "0.0.0.0");
        assert_eq!(decode("00000000000000000000000001000000", true).unwrap().to_string(), "::1");
        assert_eq!(decode("0000000000000000FFFF00000100007F", true).unwrap().to_string(), "::ffff:127.0.0.1");
        assert!(loopback(&decode("0000000000000000FFFF00000100007F", true).unwrap()) && !loopback(&decode("00000000", false).unwrap()));
    }

    /// A listener on loopback of this test's own process is found; on Linux alone (the scan reads /proc). The scan's verdict on the whole process is not held
    /// here: the suite's other tests listen in this same process while this one runs, some on every address.
    #[cfg(target_os = "linux")]
    #[test]
    fn finds_this_process_listener() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (out, _) = scan(&[std::process::id()]);
        assert!(out.contains(&format!("127.0.0.1:{port}")), "{out}");
    }
}
