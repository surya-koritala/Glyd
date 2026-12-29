use super::*;

const LOAD: Load = Load { rate: 10.0, prompt: 1000, output: 101, shared: 0.5, ttft: None, itl: None, headroom: 0.3 };

fn point(at_once: usize, step_ms: f64) -> Point {
    Point {
        at_once,
        users: at_once,
        context: 1101,
        level: "kestrel".into(),
        gpus: 1,
        step_ms,
        prompt_rate: 5000.0,
        first_ms: None,
        marks: Vec::new(),
        args: Ok(Vec::new()),
    }
}

/// Steps of 10 ms and 2 more a request.
fn points() -> Vec<Point> {
    AT_ONCE.iter().map(|&m| point(m, 10.0 + 2.0 * m as f64)).collect()
}

fn offer(name: &str, price: Option<f64>) -> Offer {
    Offer { name: name.into(), price }
}

fn looked(name: &str, price: Option<f64>, points: Vec<Point>) -> Looked {
    Looked { offer: offer(name, price), from: Times::Measured, source: "a test".into(), gpu: "G".into(), points, why: None }
}

fn args(v: &[&str]) -> Args {
    Args::from(v.iter().map(|s| s.to_string()))
}

fn near(got: f64, want: f64) {
    assert!((got / want - 1.0).abs() < 1e-9, "{got} is not {want}");
}

/// By hand: half of 1,000 prompt tokens at 5,000 a second take 100 ms; the 100 tokens after the first, at 20 ms a step, 2,000 ms.
#[test]
fn a_replicas_load_is_what_the_arithmetic_says_by_hand() {
    // (four requests: 2,000 ms of shared steps and 400 of prompts, so 4 in 2.4 s; each waits for the other three's 300 ms in its own 2,100)
    let c = carried(&LOAD, &point(4, 20.0));
    near(c.rate, 4.0 / 2.4);
    near(c.itl, 20.0 * 2400.0 / 2100.0);
    near(c.prompt_ms, 100.0);
    near(c.in_flight, 4.0 / 2.4 * (0.1 + 2.0 * 2400.0 / 2100.0));
    // (one request alone waits for nobody)
    let one = carried(&LOAD, &point(1, 20.0));
    near(one.itl, 20.0);
    near(one.rate, 1.0 / 2.1);
    near(one.in_flight, 1.0);
    // (10 requests a second over 4 / 2.4 less three tenths: 8.57 replicas; a count that divides exactly is not one more)
    assert_eq!(replicas(10.0, c.rate * 0.7), 9);
    assert_eq!((replicas(10.0, 2.5), replicas(0.01, 2.5), replicas(0.3, 0.1)), (4, 1, 3));
    // (a prompt all of it shared still runs its last token)
    assert_eq!(Load { shared: 1.0, ..LOAD }.run(), 1.0);
}

#[test]
fn the_replicas_grow_with_the_rate_and_with_tighter_targets() {
    let n = |l: &Load| choose(l, &points()).ok().map(|p| replicas(l.rate, carried(l, p).rate * (1.0 - l.headroom)));
    let by_rate: Vec<_> = [1.0, 5.0, 10.0, 50.0, 200.0].iter().map(|&rate| n(&Load { rate, itl: Some(40.0), ..LOAD }).unwrap()).collect();
    assert!(by_rate.windows(2).all(|w| w[0] <= w[1]) && by_rate[0] < by_rate[4], "{by_rate:?}");
    let by_itl: Vec<_> = [500.0, 100.0, 40.0, 20.0, 13.0].iter().map(|&t| n(&Load { itl: Some(t), ..LOAD }).unwrap()).collect();
    assert!(by_itl.windows(2).all(|w| w[0] <= w[1]) && by_itl[0] < by_itl[4], "{by_itl:?}");
    // (one request's step is 12 ms: nothing meets 11, and one request is the nearest)
    assert_eq!(n(&Load { itl: Some(11.0), ..LOAD }), None);
    assert_eq!(choose(&Load { itl: Some(11.0), ..LOAD }, &points()).unwrap_err().map(|p| p.at_once), Some(1));
    // (the prompt's own 100 ms is the least a first token takes)
    assert!(n(&Load { ttft: Some(100.0), ..LOAD }).is_some() && n(&Load { ttft: Some(99.0), ..LOAD }).is_none());
    // (a measured first token is held to the target itself)
    let measured = [Point { first_ms: Some(400.0), ..point(4, 20.0) }];
    assert!(choose(&Load { ttft: Some(399.0), ..LOAD }, &measured).is_err() && choose(&Load { ttft: Some(400.0), ..LOAD }, &measured).is_ok());
}

/// A point with a mark is taken only where none without one meets the targets, and is never the answer.
#[test]
fn a_marked_estimate_is_shown_and_never_answered() {
    let marked = |p: Point| Point { marks: vec!["no run of it".into()], ..p };
    let both = [point(2, 14.0), marked(point(8, 26.0))];
    assert_eq!(choose(&LOAD, &both).unwrap().at_once, 2);
    let f = Fleet::new("m", Load { itl: Some(40.0), ..LOAD }, vec![looked("h100", Some(1.0), vec![marked(point(8, 26.0))])]);
    let (r, v, t) = (f.refusal().unwrap(), f.json(), f.text());
    assert_eq!(r.code, crate::ui::CANNOT);
    assert!(r.what.contains("no fleet is answered"), "{}", r.what);
    assert!(
        v["answer"].is_null() && v["offers"][0]["basis"] == "measured, not known to hold here" && v["offers"][0]["not_covered"][0] == "no run of it",
        "{v}"
    );
    assert!(t.contains("Fleet: none") && t.contains("not answered") && t.contains("not covered: no run of it"), "{t}");
    assert!(f.values().is_err());
}

#[test]
fn the_cheapest_offer_wins_where_every_one_has_a_price_and_the_fewest_gpus_otherwise() {
    let l = Load { itl: Some(40.0), ..LOAD };
    let slow = || points().into_iter().map(|p| Point { step_ms: p.step_ms * 1.5, ..p }).collect::<Vec<_>>();
    let best = |a: Option<f64>, b: Option<f64>| {
        let f = Fleet::new("m", l, vec![looked("a", a, slow()), looked("b", b, points())]);
        (f.best().unwrap().0.of.offer.name.clone(), f.by_cost)
    };
    assert_eq!(best(Some(1.0), Some(10.0)), ("a".into(), true));
    assert_eq!(best(Some(1.0), Some(1.0)), ("b".into(), true));
    assert_eq!(best(Some(1.0), None), ("b".into(), false));
}

#[test]
fn a_target_nothing_meets_is_said_with_the_nearest_miss() {
    let f = Fleet::new("m", Load { itl: Some(5.0), ..LOAD }, vec![looked("a", None, vec![point(1, 30.0)]), looked("b", None, points())]);
    let r = f.refusal().unwrap();
    assert!(r.code == crate::ui::CANNOT && r.what.contains("the nearest is b at kestrel, 12 ms between tokens against 5"), "{}", r.what);
}

#[test]
fn the_words_of_the_command_are_checked() {
    let ok = ["fit", "m", "--fleet", "--rate", "5", "--prompt-tokens", "1000", "--output-tokens", "200", "--itl-ms", "40"];
    let l = load_of(&args(&ok)).unwrap();
    assert_eq!((l.rate, l.prompt, l.output, l.shared, l.itl, l.headroom), (5.0, 1000, 200, 0.0, Some(40.0), HEADROOM));
    for (flag, bad) in
        [("rate", "0"), ("rate", "nan"), ("prompt-tokens", "0"), ("output-tokens", "1"), ("shared-prefix", "1.5"), ("headroom", "1"), ("itl-ms", "-3")]
    {
        let r = load_of(&args(&ok).with(&[flag], bad.into())).unwrap_err();
        assert!(r.what.contains(&format!("--{flag} {bad}")), "{}", r.what);
    }
    assert!(load_of(&args(&ok[..9])).unwrap_err().what.contains("needs a target"));
    assert!(flags_check(&args(&["fit", "m", "--rate", "5"])).unwrap_err().what.contains("--rate"));
    assert!(flags_check(&args(&["fit", "m", "--fleet", "--users", "5"])).unwrap_err().what.contains("--users"));
    assert!(flags_check(&args(&["fit", "m", "--users", "5"])).is_ok() && flags_check(&args(&ok)).is_ok());
    assert_eq!(offers_of("h100=2.5, l4").unwrap(), [offer("h100", Some(2.5)), offer("l4", None)]);
    assert!(["h100=x", "h100=-1", "h100,h100", "", "h100,"].iter().all(|w| offers_of(w).is_err()));
    let on = [offer("h100", None), offer("l4", None)];
    assert_eq!(measured_of("l4=http://h:1/?a=b", &on).unwrap(), [("l4", "http://h:1/?a=b")]);
    assert!(["a100-80g=f", "l4", "l4=", "l4=a,l4=b"].iter().all(|w| measured_of(w, &on).is_err()));
}

fn status() -> (Value, Value) {
    let status = json!({"model": "org/m:kestrel", "ctx": 8192, "capacity": {"sequences_most": 8, "running": 0, "waiting": 0,
        "by_length": [{"tokens": 8192, "more_sequences": 3}, {"tokens": 2048, "more_sequences": 8}],
        "profile": {"decode_steps": 100, "decode_step_ms": {"base": 10.0, "per_row": 2.0, "per_1k_kv_tokens": 1.0},
            "prefill_steps": 20, "prefill_tokens_per_second": 5000.0}}});
    let info = json!({"device": {"name": "G", "compute_capability": "8.9"}, "level": {"effective": "kestrel"}, "limits": {"context_tokens": 8192},
        "memory": {"devices": [{"gpu": 0}]}});
    (status, info)
}

#[test]
fn a_servers_capacity_answer_gives_its_steps() {
    let (s, i) = status();
    let l = Load { prompt: 1000, output: 200, ..LOAD };
    let got = |s: &Value, i: &Value, asked: &str, l: &Load| by_server(asked, &offer("rtx4090", None), l, "http://h", s, i);
    let x = got(&s, &i, "org/m", &l);
    assert_eq!((x.why, x.points.len()), (None, 8));
    // (four rows of 1,100 tokens: 10 + 8 + 4.4 ms)
    near(x.points[3].step_ms, 22.4);
    assert!(x.points.iter().all(|p| p.marks.is_empty() && p.users == 8 && p.context == 8192));
    // (longer requests: the longest length's count, and past the context a refusal)
    assert_eq!(got(&s, &i, "org/m", &Load { prompt: 4000, ..l }).points.len(), 3);
    assert!(got(&s, &i, "org/m", &Load { prompt: 8100, ..l }).why.unwrap().contains("context"));
    // (another model is marked, another level or GPU refused)
    assert!(got(&s, &i, "org/other", &l).points.iter().all(|p| p.marks.len() == 1));
    assert!(got(&s, &i, "org/m:wren", &l).why.unwrap().contains("not wren"));
    assert!(by_server("org/m", &offer("h100", None), &l, "http://h", &s, &i).why.unwrap().contains("compute capability"));
    // (no profile yet; and steps that never held two rows say nothing of two)
    let mut none = s.clone();
    none["capacity"]["profile"] = Value::Null;
    assert!(got(&none, &i, "org/m", &l).why.unwrap().contains("capacity/benchmark"));
    let mut flat = s.clone();
    flat["capacity"]["profile"]["decode_step_ms"]["per_row"] = json!(0.0);
    let x = got(&flat, &i, "org/m", &l);
    assert!(x.points[0].marks.is_empty() && x.points[1..].iter().all(|p| p.marks.len() == 1));
}

#[test]
fn a_bench_result_gives_the_loads_that_are_this_one() {
    let med = |x: f64| json!({"median": x});
    let cell = |kind: &str, conc: u64, prompt: f64, errors: u64| json!({"prompt": kind, "conc": conc, "prompt_tokens": prompt, "errors": errors, "itl_ms": med(20.0), "prefill_tps": med(5000.0), "ttft_s": med(0.25)});
    let mut r = json!({"schema": "glyd-bench/1", "machine": {"gpu": "G", "compute_capability": "8.9"}, "model": {"id": "org/m:kestrel", "level": "kestrel"},
        "server": {"engine": "glyd", "users": 8}, "config": {"max_tokens": 128}, "contention": {"busy_before": false},
        "cells": [cell("1k", 1, 1010.0, 0), cell("1k", 8, 1010.0, 0), cell("1k", 16, 1010.0, 0), cell("1k", 4, 1010.0, 2), cell("4k", 1, 4096.0, 0), cell("same1k", 2, 1010.0, 0)]});
    let l = Load { prompt: 1000, output: 128, ..LOAD };
    let got = |r: &Value, l: &Load| by_bench("org/m", &offer("rtx4090", None), l, "f.json", r);
    let x = got(&r, &l);
    assert_eq!(x.points.iter().map(|p| (p.at_once, p.users, p.first_ms)).collect::<Vec<_>>(), [(1, 8, Some(250.0)), (8, 8, Some(250.0))], "{:?}", x.why);
    assert!(got(&r, &Load { prompt: 2000, ..l }).why.unwrap().contains("--loads 2000t:1,2000t:8"));
    r["contention"]["busy_before"] = json!(true);
    assert!(got(&r, &l).why.unwrap().contains("busy"));
}

/// What a server or a result file calls its GPU, its model and its level is printed in one line, with no escape sequence of its own.
#[test]
fn a_name_that_was_read_prints_no_control_character() {
    let bad = "A\u{1b}[2J\u{9b}31m\nFleet: 1 replica\r\u{7}B";
    let plain = "A[2J31mFleet: 1 replicaB";
    let l = Load { prompt: 1000, output: 128, itl: Some(40.0), ..LOAD };
    let (mut s, mut i) = status();
    (s["model"], i["device"]["name"], i["level"]["effective"]) = (json!(bad), json!(bad), json!(bad));
    let med = |x: f64| json!({"median": x});
    let r = json!({"schema": "glyd-bench/1", "machine": {"gpu": bad}, "model": {"id": bad, "level": bad}, "config": {"max_tokens": 128},
        "cells": [{"prompt": "1k", "conc": 1, "prompt_tokens": 1000.0, "errors": 0, "itl_ms": med(20.0), "prefill_tps": med(5000.0), "ttft_s": med(0.25)}]});
    let engine = json!({"schema": "glyd-bench/1", "server": {"engine": bad}});
    let o = offer("rtx4090", None);
    let looked = vec![by_server("org/m", &o, &l, "http://h", &s, &i), by_bench("org/m", &o, &l, "f.json", &r), by_bench("org/m", &o, &l, "f.json", &engine)];
    assert!(looked[..2].iter().all(|x| x.gpu == plain && x.points.iter().all(|p| p.level == plain && p.marks[0].contains(plain))));
    assert!(looked[2].why.as_ref().unwrap().contains(plain));
    let f = Fleet::new("org/m", l, looked);
    let text = f.text();
    assert!(text.chars().all(|c| c == '\n' || !c.is_control()) && !text.lines().any(|x| x.starts_with("Fleet: 1")), "{text:?}");
    assert!(f.json().to_string().chars().all(|c| !c.is_control()));
}

/// `v` against the part `s` of the chart's schema (the words it uses: types, properties, bounds, enums, references within it).
fn holds(root: &Value, s: &Value, v: &Value, at: &str) {
    if let Some(r) = s["$ref"].as_str() {
        return holds(root, root.pointer(r.trim_start_matches('#')).unwrap(), v, at);
    }
    let is = |t: &str| match t {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "integer" => v.is_u64() || v.is_i64(),
        "number" => v.is_number(),
        "boolean" => v.is_boolean(),
        _ => v.is_null(),
    };
    let types: Vec<&str> = s["type"].as_str().into_iter().chain(s["type"].as_array().into_iter().flatten().filter_map(Value::as_str)).collect();
    assert!(types.is_empty() || types.iter().any(|t| is(t)), "{at}: {v} is no {types:?}");
    assert!(s["enum"].as_array().is_none_or(|e| e.contains(v)), "{at}: {v}");
    if let Some(x) = v.as_f64() {
        assert!(s["minimum"].as_f64().is_none_or(|m| x >= m) && s["maximum"].as_f64().is_none_or(|m| x <= m), "{at}: {x}");
        assert!(s["exclusiveMinimum"].as_f64().is_none_or(|m| x > m), "{at}: {x}");
    }
    for (k, x) in v.as_object().into_iter().flatten() {
        let of = &s["properties"][k];
        assert!(!of.is_null() || s["additionalProperties"] != false, "{at}.{k}: the schema has no such value");
        holds(root, of, x, &format!("{at}.{k}"));
    }
    v.as_array().into_iter().flatten().for_each(|x| holds(root, &s["items"], x, at));
}

#[test]
fn the_values_written_are_the_charts() {
    let schema: Value = serde_json::from_str(include_str!("../../../../deploy/helm/glyd/values.schema.json")).unwrap();
    let l = Load { itl: Some(40.0), ttft: Some(500.0), ..LOAD };
    let split = vec!["--split".to_string(), "20".into(), "--devices".into(), "0,1".into()];
    let two: Vec<Point> = points().into_iter().map(|p| Point { gpus: 2, args: Ok(split.clone()), ..p }).collect();
    let f = Fleet::new("org/m", l, vec![looked("2x3090", None, two)]);
    let text = f.values().unwrap();
    let body: String = text.lines().filter(|x| !x.starts_with('#')).collect::<Vec<_>>().join("\n");
    let v: Value = serde_json::from_str(&body).unwrap();
    holds(&schema, &schema, &v, "values");
    let n = f.best().unwrap().3;
    assert_eq!((v["replicas"].as_u64(), v["autoscaling"]["maxReplicas"].as_u64(), v["autoscaling"]["minReplicas"].as_u64()), (Some(n), Some(n), Some(1)));
    assert_eq!((&v["model"]["name"], &v["gpu"]["count"], &v["server"]["extraArgs"][3]), (&json!("org/m:kestrel"), &json!(2), &json!("0,1")));
    assert_eq!(v["autoscaling"]["targets"]["ttftP90Seconds"], 0.5);
    assert!(v["autoscaling"].get("enabled").is_none() && text.contains("apiKey.secretName"));
}

/// A recorded release planned with nothing fetched: on a class of GPU whose runs cover the load the answer is the prediction's; on one with no run of its
/// own it is marked and not answered.
#[test]
fn a_release_is_answered_where_the_calibration_covers_it_and_marked_elsewhere() {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/granite-4.2-3b.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let table = crate::sizes::groups_of(&v).map(|g| crate::sizes::Table::expand(&g));
    let model = "ibm-granite/granite-4.2-3b";
    let _given = super::super::GivenFor::new(super::super::Given {
        model: model.into(),
        config: v["config"].as_str().unwrap().into(),
        table,
        machine: None,
        packs: None,
    });
    let l = Load { rate: 20.0, prompt: 940, output: 120, shared: 0.0, ttft: Some(2000.0), itl: Some(60.0), headroom: 0.3 };
    let a = args(&["fit", &format!("{model}:kestrel"), "--fleet"]);
    let looked: Vec<Looked> = ["a6000", "h100", "rx7900xtx"].iter().map(|n| by_plan(&a, &offer(n, None), &l).unwrap()).collect();
    let marks = |x: &Looked, m: usize| x.points.iter().find(|p| p.at_once == m).map(|p| p.marks.clone());
    assert_eq!((marks(&looked[0], 1), marks(&looked[0], 8)), (Some(vec![]), Some(vec![])), "{:?}", looked[0]);
    assert!(marks(&looked[0], 16).unwrap()[0].contains("at most 8 sequences at once"));
    assert!(looked[1].points.iter().all(|p| p.marks.len() == 1 && p.marks[0].contains("sm90")));
    assert!(looked[2].points.is_empty() && looked[2].why.is_some());
    let f = Fleet::new(&format!("{model}:kestrel"), l, looked);
    println!("{}", f.text());
    let (r, p, c, _) = f.best().unwrap();
    assert_eq!((r.of.offer.name.as_str(), p.gpus, p.level.as_str(), r.basis(p)), ("a6000", 1, "kestrel", "predicted"));
    assert!(p.at_once <= 8 && c.itl <= 60.0);
    assert!(f.not_known()[0].contains("first token") && f.json()["offers"][0]["first_token_ms"].is_null());
    assert!(f.refusal().is_none() && f.values().is_ok());
}
