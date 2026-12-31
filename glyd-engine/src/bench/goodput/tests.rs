use super::super::*;
use super::*;
use std::time::Duration;

const POISSON: f64 = 1.0;

fn gaps(moments: &[f64]) -> Vec<f64> {
    std::iter::once(moments[0]).chain(moments.windows(2).map(|w| w[1] - w[0])).collect()
}

/// The standard deviation of the gaps over their mean.
fn unevenness(moments: &[f64]) -> f64 {
    let g = gaps(moments);
    let mean = g.iter().sum::<f64>() / g.len() as f64;
    (g.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / g.len() as f64).sqrt() / mean
}

#[test]
fn a_schedule_is_its_seeds_own_and_asks_for_the_rate() {
    let at = |rate, burstiness, seed| schedule(2000, Arrivals { rate, burstiness }, seed);
    assert_eq!(at(4.0, POISSON, 7), at(4.0, POISSON, 7));
    assert_ne!(at(4.0, POISSON, 7), at(4.0, POISSON, 8));
    for burstiness in [0.05, 0.5, POISSON, 4.0, f64::INFINITY] {
        for seed in 0..5 {
            let m = at(4.0, burstiness, seed);
            assert!(m.len() == 2000 && m[0] >= 0.0 && m.windows(2).all(|w| w[0] <= w[1]), "burstiness {burstiness}, seed {seed}");
            assert!((m[1999] - 500.0).abs() < 1e-6, "2000 requests at 4 a second are 500 s: {}", m[1999]);
        }
    }
    assert!(schedule(0, Arrivals { rate: 1.0, burstiness: 1.0 }, 1).is_empty());
}

/// A gamma distribution's standard deviation over its mean is one over the root of its shape; a Poisson process's gaps are longer than their mean for 1 in e.
#[test]
fn the_burstiness_is_the_gaps_spread() {
    for (burstiness, want) in [(0.25, 2.0), (0.5, std::f64::consts::SQRT_2), (POISSON, 1.0), (4.0, 0.5), (100.0, 0.1)] {
        let m = schedule(40_000, Arrivals { rate: 10.0, burstiness }, 3);
        let got = unevenness(&m);
        assert!((got / want - 1.0).abs() < 0.05, "burstiness {burstiness}: {got}, not {want}");
    }
    assert!(unevenness(&schedule(100, Arrivals { rate: 10.0, burstiness: f64::INFINITY }, 3)) < 1e-9);
    let g = gaps(&schedule(40_000, Arrivals { rate: 10.0, burstiness: POISSON }, 3));
    let long = g.iter().filter(|x| **x > 0.1).count() as f64 / g.len() as f64;
    assert!((long - (-1f64).exp()).abs() < 0.02, "{long}");
}

#[test]
fn a_loads_rate_is_in_its_name() {
    let kind = |k| kind_parts(k).unwrap();
    assert_eq!(kind("4k+2rps").arrivals, Some(Arrivals { rate: 2.0, burstiness: 1.0 }));
    assert_eq!(
        kind("1k*4+0.5rps~0.25"),
        Kind { prompt: "1k", plain: false, gap: Duration::ZERO, turns: 4, arrivals: Some(Arrivals { rate: 0.5, burstiness: 0.25 }) }
    );
    for a in [Arrivals { rate: 2.0, burstiness: 1.0 }, Arrivals { rate: 4.24, burstiness: 0.5 }, Arrivals { rate: 1.0, burstiness: f64::INFINITY }] {
        let name = a.name("talk");
        assert_eq!(kind_parts(&name).unwrap().arrivals, Some(a), "{name}");
    }
    for bad in ["4k+rps", "4k+0rps", "4k+-1rps", "4k+infrps", "4k+NaNrps", "4k+2", "4k+2rps~0", "4k+2rps~x"] {
        assert!(kind_parts(bad).is_err(), "{bad}");
    }
}

fn answered(ttft_ms: f64, itl_ms: Option<f64>, tokens: u64) -> Answered {
    Answered { ttft_ms, itl_ms, tokens, prompt_tokens: Some(100) }
}

/// Six requests asked in 2 s and five answered: three within both targets (one of them of a single token), one late to its first token, one slow between them.
#[test]
fn goodput_is_the_requests_that_met_every_target_over_the_time() {
    let round = Tally {
        asked: 6,
        answered: vec![
            answered(100.0, Some(10.0), 50),
            answered(200.0, Some(20.0), 30),
            answered(150.0, None, 1),
            answered(201.0, Some(10.0), 500),
            answered(100.0, Some(20.1), 500),
        ],
        seconds: 2.0,
        late_ms: 0.5,
    };
    let score = |ttft_ms, itl_ms| Score::of(std::slice::from_ref(&round), Targets { ttft_ms, itl_ms });
    let mut cell = json!({});
    score(Some(200.0), Some(20.0)).put(&mut cell);
    let (g, r) = (&cell["goodput"], &cell["requests"]);
    assert_eq!(
        (g["good"].as_u64(), g["share"].as_f64(), g["per_s"]["median"].as_f64(), g["output_tps"]["median"].as_f64()),
        (Some(3), Some(0.5), Some(1.5), Some(40.5))
    );
    assert_eq!(
        (r["asked"].as_u64(), r["answered"].as_u64(), r["per_s"]["median"].as_f64(), r["output_tps"]["median"].as_f64()),
        (Some(6), Some(5), Some(2.5), Some(540.5))
    );
    assert_eq!((r["ttft_ms"]["p50"].as_f64(), r["ttft_ms"]["p99"].as_f64(), r["itl_ms"]["max"].as_f64()), (Some(150.0), Some(201.0), Some(20.1)));
    let text = score(Some(200.0), Some(20.0)).text();
    assert!(text.contains("5 of 6 requests answered") && text.contains("goodput 1.50 requests/s, 40.5 output tokens/s: 3 of 6 (50.0%)"), "{text}");
    // one target alone
    assert_eq!(score(Some(200.0), None).good, 4);
    assert_eq!(score(None, Some(20.0)).good, 4);
    // none: nothing is called good, and the result has no goodput
    let mut cell = json!({});
    score(None, None).put(&mut cell);
    assert!(score(None, None).share().is_none() && cell.get("goodput").is_none() && cell["requests"]["asked"] == 6);
    // two rounds: each has a rate, the share is of both
    let two = Score::of(
        &[round.clone(), Tally { asked: 2, answered: vec![answered(1.0, None, 1); 2], seconds: 1.0, late_ms: 0.0 }],
        Targets { ttft_ms: Some(200.0), itl_ms: Some(20.0) },
    );
    assert_eq!((two.share(), two.good_per_s.clone()), (Some(5.0 / 8.0), vec![1.5, 2.0]));
    // no request answered: none good, however wide the target
    let none = Score::of(&[Tally { asked: 4, seconds: 1.0, ..Tally::default() }], Targets { ttft_ms: Some(1e9), itl_ms: None });
    assert_eq!((none.share(), none.good_per_s.clone()), (Some(0.0), vec![0.0]));
}

fn open(words: &[&str], loads: &mut Vec<(String, usize)>) -> Result<Open> {
    Open::of(&Args::from(["bench", "m"].iter().chain(words).map(|w| w.to_string())), loads)
}

/// A server that keeps up to `most` requests a second, searched: the rates asked for and the answer.
fn searched(o: &Open, most: f64) -> (Vec<f64>, Option<f64>) {
    let mut points = Vec::new();
    while let Some(rate) = o.next(&points) {
        points.push(Point { rate, share: Some(if rate <= most { 0.95 } else { 0.2 }) });
        assert!(points.len() < 40, "the search does not end: {points:?}");
    }
    (points.iter().map(|p| p.rate).collect(), o.highest(&points))
}

#[test]
fn the_highest_rate_that_passes_is_found() {
    let mut loads = parse_loads("short:50").unwrap();
    let list = open(&["--rate", "8,1,2,4,2", "--ttft-ms", "500"], &mut loads).unwrap();
    assert_eq!(searched(&list, 5.0), (vec![1.0, 2.0, 4.0, 8.0], Some(4.0)));
    assert_eq!(searched(&list, 0.5).1, None);
    // a rate that passes above one that did not is not the answer
    let point = |rate, share| Point { rate, share: Some(share) };
    let points = [point(1.0, 1.0), point(2.0, 0.89), point(4.0, 0.9)];
    assert_eq!(list.highest(&points), Some(1.0));
    let sweep = list.sweep("short", 50, &points);
    assert!(sweep["highest_rate"] == 1.0 && sweep["past_it"] == true && sweep["points"].as_array().unwrap().len() == 3, "{sweep}");
    let search = open(&["--rate", "1..32", "--itl-ms", "40"], &mut loads).unwrap();
    for most in [1.0, 1.05, 3.3, 5.0, 17.0, 31.9] {
        let (rates, found) = searched(&search, most);
        let found = found.unwrap();
        assert!(found <= most && found * 1.12 >= most && rates.len() <= 10, "{most}: {found} by {rates:?}");
    }
    // the server passes the last rate: that is all that is known, and the sweep says so
    let (rates, found) = searched(&search, 100.0);
    assert_eq!((rates, found), (vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0], Some(32.0)));
    assert!(search.sweep("short", 50, &[point(1.0, 1.0)])["past_it"] == false && search.answer("short", &[point(1.0, 1.0)]).contains("may take more"));
    // it does not pass the first: nothing lower is asked for
    assert_eq!(searched(&search, 0.5), (vec![1.0], None));
}

#[test]
fn the_flags_of_a_rate_are_read_and_the_wrong_ones_refused() {
    let mut loads = suite("chat").unwrap();
    let o = open(&["--rate", "2", "--burstiness", "0.5"], &mut loads).unwrap();
    assert_eq!(loads, [("1k*4".to_string(), 100), ("4k*4".to_string(), 100), ("talk".to_string(), 100)], "a suite's kinds, each once");
    assert!(o.rated() && o.burstiness == 0.5 && !o.targets.any());
    let mut loads = suite("shared").unwrap();
    open(&["--rate", "2", "--requests", "30"], &mut loads).unwrap();
    assert_eq!(loads[0], ("same1k".to_string(), 30));
    let mut loads = parse_loads("talk:200").unwrap();
    open(&["--rate", "2", "--loads", "talk:200"], &mut loads).unwrap();
    assert_eq!(loads, [("talk".to_string(), 200)]);
    let mut loads = suite("gate").unwrap();
    assert!(!open(&["--ttft-ms", "200"], &mut loads).unwrap().rated() && loads == suite("gate").unwrap(), "targets alone change no load");
    for bad in [
        &["--rate", "0"][..],
        &["--rate", "x"],
        &["--rate", "4..1", "--ttft-ms", "9"],
        &["--rate", "1..4"],
        &["--burstiness", "1"],
        &["--requests", "9"],
        &["--rate", "1", "--requests", "0"],
        &["--rate", "1", "--burstiness", "0"],
        &["--rate", "1", "--good-share", "0.9"],
        &["--ttft-ms", "0"],
        &["--itl-ms", "x"],
        &["--ttft-ms", "9", "--good-share", "1.5"],
    ] {
        assert!(open(bad, &mut suite("gate").unwrap()).is_err(), "{bad:?}");
    }
    let mut loads = parse_loads("short+1rps:9").unwrap();
    assert!(open(&["--rate", "1", "--loads", "short+1rps:9"], &mut loads).is_err());
}

/// The loads whose requests have lengths of their own: made from the seed, of the mean they are meant to have, within their bounds.
#[test]
fn drawn_lengths_are_the_seeds_and_of_the_mean_asked_for() {
    let all = |kind, of: Of| (0..20_000).map(|s| drawn(kind, of, s, 0).unwrap() as f64).collect::<Vec<_>>();
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    for (kind, of, want, most) in
        [("talk", Of::Prompt, 161.0, 1024.0), ("talk", Of::Reply, 338.0, 1024.0), ("agent", Of::Reply, 120.0, 1024.0), ("agent", Of::Result, 300.0, 2048.0)]
    {
        let x = all(kind, of);
        assert!((mean(&x) / want - 1.0).abs() < 0.12 && x.iter().all(|&n| n >= 4.0 && n <= most), "{kind}: a mean of {}", mean(&x));
        assert!(median(&x).unwrap() < mean(&x), "{kind}: many short and a few long");
    }
    assert_eq!(drawn("talk", Of::Reply, 9, 0), drawn("talk", Of::Reply, 9, 0));
    assert!(drawn("4k", Of::Prompt, 9, 0).is_none() && drawn("talk", Of::Result, 9, 1).is_none());
    // the texts: about as long as was drawn, each its own, an agent's the same up to its task
    let long = (0..200).max_by_key(|&s| drawn("talk", Of::Prompt, s, 0)).unwrap();
    let words = prompt("talk", long).unwrap().split_whitespace().count() as f64;
    let tokens = drawn("talk", Of::Prompt, long, 0).unwrap() as f64;
    assert!((words * 1.09 / tokens - 1.0).abs() < 0.15, "{words} words for {tokens} tokens");
    assert_eq!(prompt("talk", 5).unwrap(), prompt("talk", 5).unwrap());
    let (a, b) = (prompt("agent", 1).unwrap(), prompt("agent", 2).unwrap());
    let alike = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    assert!(alike > 16_000 && a != b, "{alike} of {}", a.len());
    assert_ne!(next_turn("agent", 1, 1), next_turn("agent", 1, 2));
    assert!(next_turn("agent", 1, 1).starts_with("[1.1] The result of that step") && next_turn("1k", 1, 1).starts_with("[1.1] Say more"));
    assert!(suite("batch").unwrap().iter().all(|(k, _)| k == "talk") && suite("long").unwrap().len() == 4);
}

/// A made-up model behind the real server that writes a token every `ms`, `users` at a time.
fn server(ms: u64, users: usize) -> String {
    let mut f = crate::sched::tests::Fake::new(512, 64);
    f.decode_delay = Duration::from_millis(ms);
    format!("http://{}", crate::server::tests::serve_fake(f, None, users))
}

/// Requests of a schedule are sent at their moments while the first is still being answered (one at a time, 20 ms a token), none before its moment, and each is timed from it.
#[test]
fn requests_at_a_rate_wait_for_no_reply() {
    let url = server(20, 1);
    let mut seed = 0;
    let (reqs, began) = requests(&agent(), &url, "fake", "short+100rps", 6, &mut seed, 12);
    assert!(reqs.iter().all(|r| r.error.is_none()), "{:?}", reqs.iter().map(|r| r.error.clone()).collect::<Vec<_>>());
    let moments = schedule(6, Arrivals { rate: 100.0, burstiness: 1.0 }, 6);
    for (r, at) in reqs.iter().zip(&moments) {
        let from = r.first.unwrap().duration_since(began).as_secs_f64() - r.ttft.unwrap();
        assert!((from - at).abs() < 1e-3, "timed from {from}, and its moment is {at}");
    }
    // (the schedule is 60 ms long and one reply takes some 240: had each waited for the one before, the last would have been sent a second late)
    let late = reqs.last().unwrap().late;
    assert!(late < Duration::from_millis(600), "the last was sent {late:?} after its moment");
    assert!(reqs.iter().map(|r| r.ttft.unwrap()).fold(0.0, f64::max) > 0.5, "the wait in the server's queue is in the time to a first token");
}

#[test]
fn a_request_sent_late_is_timed_from_its_moment() {
    let url = server(1, 1);
    let moment = Instant::now() - Duration::from_millis(700);
    let talk = Talk { kind: "short", seed: 1, turns: 1, max_tokens: 4, content: "w1 w2".into(), from: Some(moment), plain: false };
    let r = converse(&agent(), &url, "fake", &talk).pop().unwrap();
    assert!(r.error.is_none() && r.ttft.unwrap() >= 0.7 && r.late >= Duration::from_millis(700), "{:?} {:?}", r.ttft, r.late);
}

/// A reply cut short is a request that failed: one whose stream says an error after its first token, and one whose stream just stops.
#[test]
fn a_reply_that_breaks_off_is_a_failed_request() {
    use std::io::{Read, Write};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let token = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
    let replies = [
        format!("{token}data: {{\"error\":{{\"message\":\"out of room\"}}}}\n\ndata: [DONE]\n\n"),
        token.to_string(),
        format!("{token}data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n"),
    ];
    let said = replies.clone();
    let serving = std::thread::spawn(move || {
        for body in said {
            let (mut s, _) = l.accept().unwrap();
            // (the whole request is read before the answer: a socket closed with some of it unread is reset on Windows)
            let (mut req, mut buf) = (Vec::new(), [0u8; 4096]);
            loop {
                let n = s.read(&mut buf).unwrap_or(0);
                req.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&req).to_ascii_lowercase();
                let whole = text.split_once("\r\n\r\n").is_some_and(|(head, _)| {
                    let length = head.lines().find_map(|l| l.strip_prefix("content-length:")?.trim().parse::<usize>().ok()).unwrap_or(0);
                    req.len() >= head.len() + 4 + length
                });
                if whole || n == 0 {
                    break;
                }
            }
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    let client = agent();
    let ask = || one(&client, &url, "m", "short", 1, 4);
    assert_eq!(ask().error.as_deref(), Some("out of room"));
    assert_eq!(ask().error.as_deref(), Some("the stream stopped before the reply had ended"));
    assert_eq!(ask().error, None);
    serving.join().unwrap();
}

/// `measure` against the made-up model's server: its result, by way of the file of --out.
fn measured(name: &str, url: &str, words: &[&str]) -> Value {
    let out = std::env::temp_dir().join(format!("glyd-bench-{name}-{}.json", std::process::id()));
    let base = ["bench", "--against", url, "--warmup", "0", "--out", &out.to_string_lossy()].map(String::from);
    measure(&Args::from(base.into_iter().chain(words.iter().map(|w| w.to_string())))).unwrap();
    let v = load(&out.to_string_lossy()).unwrap();
    std::fs::remove_file(&out).ok();
    v
}

/// The whole command against the real server over a made-up model: a sweep whose targets every request meets, one whose no request does, and a load the
/// server refuses (a prompt past its context), of which nothing is good.
#[test]
fn a_sweep_of_rates_is_measured_and_a_refused_request_is_never_good() {
    let url = server(1, 8);
    let v = measured(
        "sweep",
        &url,
        &["--loads", "short:10,agent*2:2", "--rate", "50,100", "--burstiness", "0.5", "--ttft-ms", "600000", "--itl-ms", "600000", "--max-tokens", "8"],
    );
    let names: Vec<&str> = v["cells"].as_array().unwrap().iter().map(|c| c["prompt"].as_str().unwrap()).collect();
    assert_eq!(names, ["short+50rps~0.5", "short+100rps~0.5", "agent*2+50rps~0.5", "agent*2+100rps~0.5"]);
    let (c, sweep) = (&v["cells"][0], &v["rate_sweep"][0]);
    assert_eq!(
        (c["errors"].as_u64(), c["conc"].as_u64(), c["arrivals"]["rate"].as_f64(), c["goodput"]["good"].as_u64()),
        (Some(0), Some(10), Some(50.0), Some(10)),
        "{c}"
    );
    assert!(c["goodput"]["share"] == 1.0 && c["goodput"]["per_s"]["median"].as_f64().unwrap() > 0.0 && c["requests"]["ttft_ms"]["p99"].is_number(), "{c}");
    assert!(c["prefill_tps"]["median"].is_null(), "prompts that come one by one have no prefill rate");
    assert!(sweep["prompt"] == "short" && sweep["highest_rate"] == 100.0 && sweep["past_it"] == false, "{sweep}");
    // (two conversations of two turns)
    assert_eq!(v["cells"][2]["requests"]["asked"], 4);
    let v = measured("missed", &url, &["--loads", "talk:4", "--rate", "50", "--itl-ms", "0.000001", "--max-tokens", "8"]);
    let c = &v["cells"][0];
    assert!(c["requests"]["answered"] == 4 && c["goodput"]["good"] == 0 && c["prompt_tokens"].is_null(), "{c}");
    assert!(v["rate_sweep"][0]["highest_rate"].is_null());
    let v = measured("refused", &url, &["--loads", "short:1,200000t+50rps:3", "--runs", "1", "--ttft-ms", "600000", "--max-tokens", "8"]);
    let c = &v["cells"][1];
    assert_eq!((c["errors"].as_u64(), c["requests"]["asked"].as_u64(), c["requests"]["answered"].as_u64()), (Some(3), Some(3), Some(0)), "{c}");
    assert!(c["goodput"]["good"] == 0 && c["goodput"]["share"] == 0.0 && c["goodput"]["per_s"]["median"] == 0.0, "{c}");
    assert!(v["cells"][0]["goodput"]["good"] == 1 && v.get("rate_sweep").is_none(), "the targets hold for a load of its own, without a rate");
}

/// A result made before there were targets and rates is read by the gate and the report as it was, and held beside one that has them.
#[test]
fn a_result_of_before_is_still_compared() {
    let old = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../benchmarks/gpu/rtx4080-shared-starts-2026-11-22/new/held-same1k-2.json");
    let v = load(&old.to_string_lossy()).unwrap();
    assert!(v["cells"][0].get("requests").is_none() && v["config"].get("open_loop").is_none());
    let mut new = v.clone();
    let round = Tally { asked: 1, answered: vec![answered(5.0, Some(5.0), 9)], seconds: 1.0, late_ms: 0.0 };
    Score::of(&[round], Targets { ttft_ms: Some(9.0), itl_ms: None }).put(&mut new["cells"][0]);
    let mut more = new["cells"][0].clone();
    more["prompt"] = json!("short+4rps");
    new["cells"].as_array_mut().unwrap().push(more);
    let dir = std::env::temp_dir().join(format!("glyd-bench-before-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("new.json");
    std::fs::write(&file, new.to_string()).unwrap();
    let (old, new) = (old.to_string_lossy().to_string(), file.to_string_lossy().to_string());
    let gate = |a: &str, b: &str| compare(&Args::from(["bench", "--compare", a, b].map(String::from))).unwrap();
    let codes = [gate(&old, &old), gate(&old, &new), gate(&new, &old)];
    let page = report(&dir, "t");
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(codes, [0; 3]);
    assert!(page.unwrap().contains("# t"));
}
