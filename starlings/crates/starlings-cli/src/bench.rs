//! `glyd cluster bench`: what `glyd bench` measures of a server, measured of this cluster, and two
//! such results side by side. The measuring is `glyd bench`'s own (its loads, its prompts, its
//! file), asked of the API on this machine; beside the figures it keeps what they were measured
//! on, as the machine that coordinates says it.
use crate::{
    api::{
        status::{asked, table},
        view::{Phase, View},
    },
    cluster::Result,
};
use serde_json::Value;
use starlings_security::{PrivateDir, tokens::CLUSTER_PATH};
use std::{ffi::OsString, fmt::Write as _, io::Read as _, path::Path, process::Command};

/// The variable `glyd bench` finds the cluster's key in: this process's child alone has it.
const KEY: &str = "GLYD_CLUSTER_BENCH_KEY";
const USAGE: &str = "bench takes the flags of `glyd bench` for its loads (--suite, --loads, --runs, \
                     --max-tokens, --out, ...), --key-file FILE on a machine that joined, or \
                     --compare A B for two results";
/// What the wrapper says itself, and what measures something else than this cluster.
const OURS: [&str; 9] = [
    "--against",
    "--api-key-env",
    "--bar",
    "--compare",
    "--draft-compare",
    "--engine",
    "--own-glyd",
    "--report",
    "--send-key-over-http",
];
const NO_QUALITY: &str = "a cluster gives no log-probabilities yet, and --quality is made of them: \
                          --eval gsm8k and --eval tools ask questions that have one right answer";
const MOST_RESULT: u64 = 16 << 20;

/// `bench ...` for the cluster whose `up` or `join` runs in `state`.
pub(crate) fn run(state: &Path, args: &[OsString]) -> Result<()> {
    if let [flag, rest @ ..] = args
        && flag == "--compare"
    {
        let [a, b] = rest else {
            return Err(USAGE.into());
        };
        let text = compared(&read(Path::new(a))?, &read(Path::new(b))?)?;
        print!("{text}");
        return Ok(());
    }
    let (mut key, mut loads) = (None, Vec::new());
    let mut words = args.iter();
    while let Some(word) = words.next() {
        let name = word.to_string_lossy();
        let name = name.split('=').next().unwrap_or("");
        if word == "--key-file" {
            key = Some(words.next().ok_or(USAGE)?);
        } else if name.starts_with("--quality") {
            return Err(NO_QUALITY.into());
        } else if OURS.contains(&name) || (loads.is_empty() && !name.starts_with('-')) {
            return Err(USAGE.into());
        } else {
            loads.push(word);
        }
    }
    let key = match key {
        Some(file) => read_key(Path::new(file))?,
        None => own_key(&state.join("coordinator"))?,
    };
    // (a cluster that loads, or has lost a machine, would be measured as a slow one)
    let view: View = serde_json::from_slice(&asked(state, CLUSTER_PATH, None)?)
        .map_err(|_| "the machine that coordinates runs another release of Glyd".to_owned())?;
    match view.models.first().map(|m| &m.phase) {
        Some(Phase::Ready) => {}
        _ => {
            return Err("the cluster runs no model now: `glyd cluster status` says why".into());
        }
    }
    let program = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut bench = Command::new(program);
    bench
        .args(["bench", "--engine", "glyd cluster", "--own-glyd"])
        .args(["--api-key-env", KEY, "--against"])
        .arg(format!("http://{}", crate::up::chat_address()))
        .args(loads)
        .env(KEY, key);
    let ended = bench.status().map_err(|e| e.to_string())?;
    match ended.success() {
        true => Ok(()),
        false => Err("the bench did not finish".into()),
    }
}

/// The key `up` wrote on the machine it runs on.
fn own_key(coordinator: &Path) -> Result<String> {
    let none = || {
        "the cluster's key is on the first machine alone (`up` names its file): copy it here and \
         give it with --key-file FILE"
            .to_owned()
    };
    if !coordinator.exists() {
        return Err(none());
    }
    let file = PrivateDir::open(coordinator)
        .and_then(|d| d.open_file("api-key"))
        .map_err(|_| none())?;
    key_of(file)
}
pub(crate) fn read_key(path: &Path) -> Result<String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    key_of(file).map_err(|e| format!("{}: {e}", path.display()))
}
fn key_of(file: impl std::io::Read) -> Result<String> {
    let mut text = String::new();
    file.take(4096)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    let key = text.trim();
    // (a line break in it would end the header it is sent in)
    match !key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic()) {
        true => Ok(key.into()),
        false => Err("not a key".into()),
    }
}

fn read(path: &Path) -> Result<Value> {
    let named = |e: String| format!("{}: {e}", path.display());
    let file = std::fs::File::open(path).map_err(|e| named(e.to_string()))?;
    let mut text = Vec::new();
    file.take(MOST_RESULT)
        .read_to_end(&mut text)
        .map_err(|e| named(e.to_string()))?;
    let result: Value = serde_json::from_slice(&text)
        .map_err(|_| named("not a result of `glyd cluster bench`".into()))?;
    match result["schema"] == "glyd-bench/1" && result["cluster"].is_object() {
        true => Ok(result),
        false => Err(named("not a result of `glyd cluster bench`".into())),
    }
}

/// The figures that are put side by side: their field of a load, their name, and whether more is
/// better.
const FIGURES: [(&str, &str, bool); 4] = [
    ("ttft_s", "first token, s", false),
    ("prefill_tps", "prompt, tokens/s", true),
    ("decode_tps_per_user", "reply, tokens/s a user", true),
    ("agg_tps", "all replies, tokens/s", true),
];

/// Result `b` beside `a`: what differs in the machines and the layers, and each load's figures.
/// Two that did not measure the same are refused, with what differs.
fn compared(a: &Value, b: &Value) -> Result<String> {
    let model = |v: &Value| v["cluster"]["models"][0].clone();
    let asked = |v: &Value| {
        let config = &v["config"];
        ["loads", "max_tokens"].map(|k| config[k].clone())
    };
    for (what, a, b) in [
        ("model", &model(a)["model"], &model(b)["model"]),
        ("level", &model(a)["level"], &model(b)["level"]),
        ("loads", &asked(a)[0], &asked(b)[0]),
        ("length of a reply", &asked(a)[1], &asked(b)[1]),
    ] {
        if a != b {
            return Err(format!(
                "the two results are not of the same {what} ({} and {}): their figures say nothing \
                 of each other",
                plain(a),
                plain(b)
            ));
        }
    }
    let mut out = format!("A: {}\nB: {}\n\n", placed(a), placed(b));
    let mut rows = vec![["LOAD", "FIGURE", "A", "B", "B AGAINST A"].map(String::from)];
    let cells = |v: &Value| v["cells"].as_array().cloned().unwrap_or_default();
    for (one, two) in cells(a).iter().zip(cells(b)) {
        let mut load = format!("{} x{}", plain(&one["prompt"]), one["conc"]);
        for (field, name, more) in FIGURES {
            let of = |v: &Value| Some((v[field]["median"].as_f64()?, v[field]["sd"].as_f64()));
            let (Some(x), Some(y)) = (of(one), of(&two)) else {
                continue;
            };
            rows.push([
                std::mem::take(&mut load),
                name.into(),
                number(x.0),
                number(y.0),
                against(x, y, more),
            ]);
        }
        let energy = |v: &Value| v["cluster"]["joules_per_token"].as_f64();
        if let (Some(x), Some(y)) = (energy(one), energy(&two)) {
            rows.push([
                std::mem::take(&mut load),
                "energy, J a token".into(),
                number(x),
                number(y),
                against((x, None), (y, None), false),
            ]);
        }
        let failed = [one, &two].map(|v| v["errors"].as_u64().unwrap_or(0));
        if failed != [0, 0] {
            let [x, y] = failed.map(|n| n.to_string());
            let name = "requests that failed".into();
            rows.push([std::mem::take(&mut load), name, x, y, String::new()]);
        }
    }
    for suite in ["gsm8k", "tools"] {
        let right = |v: &Value| {
            let run = &v["quality"][suite];
            Some((run["correct"].as_u64()?, run["problems"].as_u64()?))
        };
        if let (Some(x), Some(y)) = (right(a), right(b)) {
            let [x, y] = [x, y].map(|(right, of)| format!("{right} of {of}"));
            let name = "right answers".into();
            rows.push([suite.into(), name, x, y, String::new()]);
        }
    }
    let _ = write!(out, "{}", table(&rows));
    Ok(out)
}
/// How much better or worse `y` is than `x` (each a median and its spread); a difference within
/// both spreads is said to be none.
fn against(x: (f64, Option<f64>), y: (f64, Option<f64>), more: bool) -> String {
    if x.0 <= 0.0 || y.0 <= 0.0 {
        return String::new();
    }
    let spread = x.1.unwrap_or(0.0) + y.1.unwrap_or(0.0);
    if (y.0 - x.0).abs() <= spread {
        return "the same, within the spread".into();
    }
    let by = 100.0 * (y.0 / x.0 - 1.0);
    let word = if (by > 0.0) == more {
        "better"
    } else {
        "worse"
    };
    format!("{by:+.1}% ({word})")
}
fn number(x: f64) -> String {
    match x {
        ..10.0 => format!("{x:.3}"),
        ..1000.0 => format!("{x:.1}"),
        _ => format!("{x:.0}"),
    }
}
/// A result's own words, with nothing in them that writes to a terminal.
fn plain(v: &Value) -> String {
    let text = v.as_str().map_or_else(|| v.to_string(), str::to_owned);
    let shown = text.chars().filter(|c| !c.is_control());
    shown.take(80).collect()
}
/// The layers of a result, machine by machine.
fn placed(v: &Value) -> String {
    let cluster = &v["cluster"];
    let parts = cluster["models"][0]["parts"].as_array();
    let part = |p: &Value| {
        let machine = p["machine"].as_u64().and_then(|m| usize::try_from(m).ok());
        let machine = machine.map(|m| &cluster["machines"][m]);
        let name = machine.map(|m| plain(&m["name"])).filter(|n| n != "null");
        let layers = [0, 1].map(|k| p["layers"][k].as_u64().unwrap_or(0));
        let last = layers[1].saturating_sub(1);
        let gpu = machine.map(|m| plain(&m["gpus"][0]["name"]));
        let gpu = gpu.filter(|g| g != "null").map(|g| format!(" ({g})"));
        format!(
            "{}{} layers {} to {last}",
            name.unwrap_or_else(|| "a machine".into()),
            gpu.unwrap_or_default(),
            layers[0]
        )
    };
    let parts: Vec<String> = parts.map_or(Vec::new(), |p| p.iter().map(part).collect());
    parts.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn result(first: f64, speed: f64, cut: u32) -> Value {
        let of = |m: f64| json!({"median": m, "sd": m / 100.0});
        json!({"schema": "glyd-bench/1", "config": {"loads": ["short:1", "4k:8"], "max_tokens": 128},
            "cluster": {"machines": [{"name": "anna", "gpus": [{"name": "GPU A"}]}, {"name": "ber\u{1b}ta", "gpus": []}],
                "models": [{"model": "org/m", "level": "wren", "parts": [{"machine": 0, "layers": [0, cut]}, {"machine": 1, "layers": [cut, 24]}]}]},
            "cells": [
                {"prompt": "short", "conc": 1, "errors": 0, "ttft_s": of(first), "decode_tps_per_user": of(speed), "cluster": {"joules_per_token": 2.0}},
                {"prompt": "4k", "conc": 8, "errors": 1, "ttft_s": of(1.0), "prefill_tps": of(1500.0), "decode_tps_per_user": {"median": null}, "cluster": {"joules_per_token": null}}]})
    }

    #[test]
    fn two_results_stand_side_by_side() {
        let text = compared(&result(0.5, 40.0, 12), &result(0.25, 60.0, 16)).unwrap();
        assert_eq!(
            text,
            "A: anna (GPU A) layers 0 to 11, berta layers 12 to 23\n\
             B: anna (GPU A) layers 0 to 15, berta layers 16 to 23\n\
             \n\
             LOAD      FIGURE                  A      B      B AGAINST A\n\
             short x1  first token, s          0.500  0.250  -50.0% (better)\n\
             \x20         reply, tokens/s a user  40.0   60.0   +50.0% (better)\n\
             \x20         energy, J a token       2.000  2.000  the same, within the spread\n\
             4k x8     first token, s          1.000  1.000  the same, within the spread\n\
             \x20         prompt, tokens/s        1500   1500   the same, within the spread\n\
             \x20         requests that failed    1      1\n"
        );
    }

    #[test]
    fn right_answers_are_shown_where_both_were_asked() {
        let (mut a, mut b) = (result(0.5, 40.0, 12), result(0.5, 40.0, 16));
        a["quality"] = json!({"gsm8k": {"correct": 24, "problems": 30}});
        assert!(!compared(&a, &b).unwrap().contains("gsm8k"));
        b["quality"] = json!({"gsm8k": {"correct": 25, "problems": 30}});
        let text = compared(&a, &b).unwrap();
        assert!(
            text.contains("\ngsm8k     right answers           24 of 30  25 of 30"),
            "{text}"
        );
    }

    /// Figures of another model, level, load or length say nothing of each other.
    #[test]
    fn two_that_did_not_measure_the_same_are_refused() {
        let base = result(0.5, 40.0, 12);
        type Change = fn(&mut Value);
        let changes: [(&str, Change); 4] = [
            ("model", |v| {
                v["cluster"]["models"][0]["model"] = json!("org/n")
            }),
            ("level", |v| {
                v["cluster"]["models"][0]["level"] = json!("finch")
            }),
            ("loads", |v| v["config"]["loads"] = json!(["short:1"])),
            ("length", |v| v["config"]["max_tokens"] = json!(64)),
        ];
        for (what, change) in changes {
            let mut other = base.clone();
            change(&mut other);
            let why = compared(&base, &other).unwrap_err();
            assert!(why.contains(what), "{why}");
        }
    }

    #[test]
    fn a_key_with_a_line_break_in_it_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("key");
        for (text, key) in [
            ("abc\n", Some("abc")),
            ("a\nX: y", None),
            ("", None),
            ("a b", None),
        ] {
            std::fs::write(&file, text).unwrap();
            assert_eq!(read_key(&file).ok().as_deref(), key, "{text:?}");
        }
        assert!(own_key(dir.path()).unwrap_err().contains("--key-file"));
        for (text, good) in [
            ("{}", false),
            ("no", false),
            ("{\"schema\": \"glyd-bench/1\"}", false),
        ] {
            std::fs::write(&file, text).unwrap();
            assert_eq!(read(&file).is_ok(), good);
        }
        std::fs::write(&file, result(1.0, 1.0, 3).to_string()).unwrap();
        assert!(read(&file).is_ok());
    }

    /// What measures another server, or sends the key elsewhere, is not passed on.
    #[test]
    fn the_flags_that_are_ours_are_refused() {
        for word in [
            "--against",
            "--against=http://10.0.0.1",
            "--api-key-env",
            "--draft-compare",
            "MODEL",
            "--key-file",
        ] {
            assert_eq!(run(Path::new("/none"), &[word.into()]).unwrap_err(), USAGE);
        }
        let run = |words: &[&str]| {
            let words: Vec<OsString> = words.iter().map(Into::into).collect();
            run(Path::new("/none"), &words).unwrap_err()
        };
        assert_eq!(run(&["--runs", "1", "--compare", "A", "B"]), USAGE);
        assert_eq!(run(&["--quality"]), NO_QUALITY);
        assert_eq!(run(&["--loads", "short:1", "--quality-ref=A"]), NO_QUALITY);
    }
}
