//! The Helm chart that deploys the server on Kubernetes (deploy/helm/ at the repository's top: its dashboard, alerts and, where there are any, its
//! scaling rules) held to the server it deploys: each metric they name is one the server's `/metrics` answers, read from a server on the scheduler's made-up model
//! after a request (the real handler, scheduler and sockets: `server::tests::serve_fake_in`); the few a made-up model cannot show (the GPU's memory, which
//! nvidia-smi gives) must still be names that `/metrics` writes (ops.rs). A dashboard is JSON that parses, its panels' ids are its own, and each of its
//! queries says something. A metric renamed in ops.rs, or a name mistyped in a dashboard, fails here, not on an operator's empty panel.

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};

/// The metrics a made-up model's server does not show, and why: each must still be a name `/metrics` writes (in ops.rs's text).
const NOT_ON_A_MADE_UP_MODEL: &[(&str, &str)] = &[
    ("glyd_gpu_memory_used_bytes", "read from nvidia-smi: none where there is no GPU"),
    ("glyd_gpu_memory_total_bytes", "read from nvidia-smi: none where there is no GPU"),
];

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let p = e.unwrap().path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// Every `glyd_` word of a text: a metric's name (lower-case letters, digits and `_`, not ending in `_`), not the end of a longer word.
fn names(text: &str) -> BTreeSet<String> {
    let b = text.as_bytes();
    let word = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_';
    let mut out = BTreeSet::new();
    let mut i = 0;
    while let Some(at) = text[i..].find("glyd_") {
        let start = i + at;
        let mut end = start + 5;
        while end < b.len() && word(b[end]) {
            end += 1;
        }
        if (start == 0 || !(word(b[start - 1]) || b[start - 1].is_ascii_uppercase())) && end > start + 5 && b[end - 1] != b'_' {
            out.insert(text[start..end].to_string());
        }
        i = end;
    }
    out
}

/// A Grafana dashboard's panels (rows' too): ids its own, a grid place each, and a query in every target.
fn check_dashboard(at: &str, d: &Value) {
    let title = d["title"].as_str().unwrap_or_else(|| panic!("{at}: a dashboard has a title"));
    assert!(!title.is_empty() && d["uid"].as_str().is_some_and(|u| !u.is_empty()), "{at}: a title and a uid");
    let mut ids = BTreeSet::new();
    let mut queries = 0;
    let mut stack: Vec<&Value> = d["panels"].as_array().unwrap_or_else(|| panic!("{at}: panels")).iter().collect();
    while let Some(p) = stack.pop() {
        let id = p["id"].as_u64().unwrap_or_else(|| panic!("{at}: a panel with no id: {p}"));
        assert!(ids.insert(id), "{at}: panel id {id} twice");
        assert!(p["gridPos"]["w"].as_u64().is_some_and(|w| (1..=24).contains(&w)) && p["gridPos"]["h"].as_u64().is_some(), "{at}: panel {id}'s place");
        for t in p["targets"].as_array().into_iter().flatten() {
            let e = t["expr"].as_str().unwrap_or("");
            assert!(e.contains("glyd_"), "{at}: panel {id} has a query that reads no metric of the server: {t}");
            queries += 1;
        }
        stack.extend(p["panels"].as_array().into_iter().flatten());
    }
    assert!(queries > 0, "{at}: no query");
}

/// One request on its own connection: the status and the body.
fn http(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut c = TcpStream::connect(addr).unwrap();
    c.set_read_timeout(Some(std::time::Duration::from_secs(30))).unwrap();
    let head =
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    c.write_all(head.as_bytes()).unwrap();
    c.write_all(body.as_bytes()).unwrap();
    let mut out = String::new();
    c.read_to_string(&mut out).unwrap();
    let (head, rest) = out.split_once("\r\n\r\n").unwrap_or((&out, ""));
    (head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0), rest.to_string())
}

/// The chart runs the release it is in: its `appVersion` is this program's version, so that a release that forgets the chart fails its checks.
#[test]
fn the_chart_runs_the_release_it_is_in() {
    let chart = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../deploy/helm/glyd/Chart.yaml")).unwrap();
    assert!(chart.contains(&format!("\nappVersion: \"{}\"\n", env!("CARGO_PKG_VERSION"))), "{chart}");
}

#[test]
fn every_metric_the_deploy_files_name_is_one_the_server_answers() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("deploy").join("helm");
    let mut all = Vec::new();
    files(&root, &mut all);
    let mut named: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut dashboards = 0;
    for f in &all {
        let at = f.strip_prefix(&root).unwrap().display().to_string();
        let text = std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{at}: {e}"));
        if f.extension().is_some_and(|x| x == "json") {
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{at} is not JSON: {e}"));
            if v.get("panels").is_some() {
                check_dashboard(&at, &v);
                dashboards += 1;
            }
        }
        for n in names(&text) {
            named.entry(n).or_default().insert(at.clone());
        }
    }
    assert!(dashboards >= 1, "no dashboard under {}", root.display());
    assert!(named.len() >= 20, "deploy/helm names only {} metrics: {named:?}", named.len());

    // what a scrape answers, a request after the start (the histograms and the cache's pages are written once the scheduler has run)
    let rt = crate::runtime::context::Context::new();
    let addr = crate::server::tests::serve_fake_in(crate::sched::tests::Fake::new(64, 32), None, 2, false, None, &[], rt);
    let (st, body) = http(addr, "POST", "/v1/completions", r#"{"prompt":"w1 w2 w3 w4","max_tokens":6,"temperature":0}"#);
    assert_eq!(st, 200, "{body}");
    let (st, scrape) = http(addr, "GET", "/metrics", "");
    assert_eq!(st, 200, "{scrape}");
    let mut answered = BTreeSet::new();
    for l in scrape.lines() {
        if let Some((name, kind)) = l.strip_prefix("# TYPE ").and_then(|r| r.split_once(' ')) {
            if kind == "histogram" {
                answered.extend(["_bucket", "_sum", "_count"].map(|s| format!("{name}{s}")));
            }
            answered.insert(name.to_string());
        }
    }
    let ops = include_str!("ops.rs");
    let mut missing = Vec::new();
    for (n, at) in &named {
        if answered.contains(n) {
            continue;
        }
        match NOT_ON_A_MADE_UP_MODEL.iter().find(|(m, _)| m == n) {
            Some((_, why)) => assert!(ops.contains(&format!("\"{n}\"")), "{n} ({why}), named in {at:?}, is no longer a name ops.rs writes"),
            None => missing.push(format!("{n} (in {})", at.iter().cloned().collect::<Vec<_>>().join(", "))),
        }
    }
    assert!(missing.is_empty(), "named under deploy/helm and not answered by the server's /metrics: {missing:?}\nthe scrape:\n{scrape}");
}

#[test]
fn a_metrics_name_is_a_whole_word() {
    let n = names("rate(glyd_requests_total{a=\"b\"}[5m]) / x_glyd_not GLYD_API_KEY glyd_ glyd_gpu_memory_* glyd_time_to_first_token_seconds_bucket");
    assert_eq!(n.into_iter().collect::<Vec<_>>(), ["glyd_requests_total", "glyd_time_to_first_token_seconds_bucket"]);
}
