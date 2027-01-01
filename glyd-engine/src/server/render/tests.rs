use super::super::tests::{call, events, qwen3_template, serve_fake_tok};
use super::*;
use crate::constrain::Spec;
use crate::runtime::context::Context;
use crate::sched::tests::Fake;
use std::io::Read;
use std::net::{SocketAddr, TcpStream};

const ENGINES_KEY: &str = "the-engines-key";
const VOCAB: usize = 2048;

fn toy() -> Tok {
    // (the last is the end token a reply held to a form needs)
    let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).chain(["<|im_end|>".to_string()]).collect();
    crate::tok::tests::toy(&words.iter().map(String::as_str).collect::<Vec<_>>())
}

fn chat() -> Option<Chat> {
    Some(Chat::from_template(&qwen3_template()).unwrap())
}

/// A server of the made-up model with its scheduler, that answers a front (`engine_api`) or does not.
fn engine(f: Fake, on: bool, key: Option<&str>) -> SocketAddr {
    let rt = Context::new();
    rt.engine_api.store(on, Ordering::Relaxed);
    serve_fake_tok(f, toy(), chat(), Operator::default(), 4, false, key, &[], rt)
}

fn engines(at: &[SocketAddr]) -> Engines {
    let list = at.iter().map(|a| format!("http://{a}")).collect::<Vec<_>>().join(",");
    Engines::of(&list, Some(ENGINES_KEY.into())).unwrap_or_else(|r| panic!("{}", r.what))
}

/// The front of the engines at `at`, as `glyd render` starts it.
fn front(at: &[SocketAddr]) -> (SocketAddr, Arc<Context>) {
    front_of(at, crate::ops::Admission::default())
}

fn front_of(at: &[SocketAddr], bounds: crate::ops::Admission) -> (SocketAddr, Arc<Context>) {
    let found = engines(at);
    let (_, vocab) = found.meet().unwrap_or_else(|r| panic!("{}", r.what));
    let (tok, chat, rt) = (toy(), chat(), Context::new());
    let made = found.settle(vocab, tok.digest(vocab).unwrap(), tok.ends(chat.as_ref())).unwrap_or_else(|r| panic!("{}", r.what));
    let window = made.window();
    assert!(rt.admission.set(bounds).is_ok());
    assert!(rt.render.set(made).is_ok());
    let defaults = Params { temperature: 1.0, ..Params::default() };
    let shared = Arc::new(Shared { tok, chat, name: "fake".into(), defaults, window, vocab, operator: Operator::default(), refused: &[], rt: rt.clone() });
    let (tx, rx) = std::sync::mpsc::channel();
    let loading = Arc::new(AtomicBool::new(false));
    let here = listen_in("127.0.0.1:0", "fake", window, None, false, tx.clone(), loading, crate::ops::Life::global(), rt.clone()).unwrap();
    std::thread::spawn(move || work(shared, &rx, &tx));
    (here, rt)
}

/// What an answer says, less what is another at every request (its id and its time).
fn said(path: &str, body: &str) -> String {
    let of = |v: &Value| {
        let keys: &[&str] = match path {
            "/v1/messages" => &["type", "content", "content_block", "delta", "stop_reason", "usage"],
            "/v1/responses" => &["status", "usage"],
            _ => &["choices", "usage"],
        };
        keys.iter().filter_map(|k| v.get(k)).map(|x| format!("{x:?};")).collect::<String>()
    };
    if body.starts_with("data: ") {
        return events(body).iter().map(of).collect();
    }
    of(&json::parse(body).unwrap_or_else(|_| panic!("{path}: {body}")))
}

/// A request answered through a front is the answer of a server that has the model itself: the words, the ids, the log-probabilities, the usage and what
/// ended it, greedy and drawn, whole and streamed, on each API, with a reply held to a form and one that is asked for its prompt's log-probabilities.
#[test]
fn a_front_answers_as_a_server_that_has_the_model_does() {
    let own = engine(Fake::new(64, 32), false, None);
    let (front, _) = front(&[engine(Fake::new(64, 32), true, Some(ENGINES_KEY))]);
    let chat = r#""messages":[{"role":"user","content":"w1 w2 w3"}]"#;
    for (path, body) in [
        ("/v1/completions", r#"{"prompt":"w1 w2 w3","max_tokens":12,"temperature":0}"#.to_string()),
        ("/v1/completions", r#"{"prompt":"w1 w2 w3","max_tokens":12,"seed":7,"top_p":0.9,"frequency_penalty":0.5,"n":2,"logprobs":3}"#.into()),
        ("/v1/completions", r#"{"prompt":[1,2,3,4],"max_tokens":4,"temperature":0,"prompt_logprobs":2,"return_token_ids":true}"#.into()),
        ("/v1/completions", r#"{"prompt":"w5","max_tokens":4,"seed":1,"logit_bias":{"9":5},"stop_token_ids":[11],"bad_words":["w7"]}"#.into()),
        ("/v1/completions", r#"{"prompt":"w5 w6","max_tokens":6,"seed":3,"guided_choice":[" w1 w2"," w3"]}"#.into()),
        ("/v1/completions", r#"{"prompt":"w1 w2","max_tokens":8,"seed":5,"stream":true,"stream_options":{"include_usage":true}}"#.into()),
        ("/v1/chat/completions", format!(r#"{{{chat},"max_tokens":8,"seed":11,"logprobs":true,"top_logprobs":2}}"#)),
        ("/v1/chat/completions", format!(r#"{{{chat},"max_tokens":8,"seed":11,"stream":true}}"#)),
        ("/v1/messages", format!(r#"{{"model":"fake",{chat},"max_tokens":8,"temperature":0}}"#)),
        ("/v1/responses", r#"{"model":"fake","input":"w1 w2","max_output_tokens":16,"temperature":0}"#.into()),
    ] {
        let ((a, had), (b, got)) = (call(own, path, &body), call(front, path, &body));
        assert_eq!((a, b), (200, 200), "{path} {body}: {had} / {got}");
        assert_eq!(said(path, &got), said(path, &had), "{path} {body}");
    }
    // (what neither runs is refused by both; an image is refused in the front's own words where it is one)
    let (code, body) = call(front, "/v1/completions", r#"{"prompt":[4000],"max_tokens":2}"#);
    assert_eq!(code, 400, "{body}");
}

/// Every setting of a sequence is the same after the wire: what is asked again of what the engine made of it is what was asked.
#[test]
fn an_ask_keeps_every_setting_over_the_wire() {
    let sh = shared();
    let g = sh.tok.grammars(sh.vocab).unwrap();
    let spec = Spec::Choice(vec![" w1".into(), " w2".into()]);
    let mut calls = g.calls("start: \" w1\"", " w8", " w9", &[]).unwrap();
    (calls.started, calls.think, calls.first) = (true, Some((b" w3".to_vec(), b" w4".to_vec(), true)), Some(g.compile(&spec).unwrap()));
    let params = Params {
        temperature: 0.7,
        top_k: 5,
        top_p: 0.8,
        min_p: 0.1,
        repetition_penalty: 1.1,
        presence_penalty: 0.2,
        frequency_penalty: -0.3,
        logit_bias: vec![(3, 1.5)],
        allowed: vec![1, 2, 3],
        min_tokens: 2,
        constraint: Some(g.compile(&spec).unwrap()),
        calls: Some(Arc::new(calls)),
        thinking: Some(crate::sched::Thinking {
            open: vec![4],
            close: vec![5],
            inside: true,
            budget: Some(6),
            count: Arc::default(),
            message: vec![7],
            after: vec![8],
        }),
        seed: u64::MAX,
        any_seed: true,
        repeat_last_n: Some(9),
        dry: Some(crate::sampler::Dry { multiplier: 0.5, base: 1.75, allowed_length: 2, last_n: Some(8), breakers: Arc::new(vec![1, 4]) }),
        typical_p: 0.9,
        top_n_sigma: 2.0,
        xtc_probability: 0.25,
        xtc_threshold: 0.15,
        mirostat: 2,
        mirostat_tau: 4.0,
        mirostat_eta: 0.2,
        order: vec![crate::sampler::Stage::TopK, crate::sampler::Stage::Temperature, crate::sampler::Stage::AdaptiveP],
        dynatemp_range: 0.3,
        dynatemp_exponent: 1.2,
        adaptive_target: 0.4,
        adaptive_decay: 0.8,
        prompt_logprobs: Some(1),
        bad_words: vec![vec![1, 2]],
        end_token: Some(Arc::new(AtomicU32::new(u32::MAX))),
        counted: None,
        resume: vec![10, 11],
        logprob_ids: vec![12],
        question: true,
        no_draft: true,
    };
    let reply = Reply { params, max_new: 20, ignore_eos: true, logprobs: Some(3), stop_ids: vec![13], progress: true, adapter: 0 };
    let ask = Ask::of(&submit(vec![1, 2, 3], reply), &[], sh.vocab, sh.window).unwrap();
    let again: Ask = serde_json::from_slice(&serde_json::to_vec(&ask).unwrap()).unwrap();
    assert_eq!(again, ask);
    again.check(sh.vocab, sh.window).unwrap();
    let (prompt, reply) = again.reply(&sh).unwrap();
    assert_eq!(Ask::of(&submit(prompt, reply), &[], sh.vocab, sh.window).unwrap(), ask);

    // (a count past the whole context asks for the whole of it, and an engine takes it)
    let most = usize::MAX;
    let dry = crate::sampler::Dry { multiplier: 0.5, base: 1.75, allowed_length: most, last_n: Some(most), breakers: Arc::default() };
    let params = Params { top_k: most, min_tokens: most, repeat_last_n: Some(most), dry: Some(dry), ..Params::default() };
    Ask::of(&submit(vec![1], Reply { params, max_new: most, ..Reply::default() }), &[], sh.vocab, sh.window).unwrap().check(sh.vocab, sh.window).unwrap();
}

/// A scope a front says is one of its own here: never the scope said, nor one this server makes of a `cache_salt`, the same each time, and none stays none.
#[test]
fn a_scope_a_front_says_is_kept_apart_from_the_engines_own() {
    let salt = salt_of(&json::parse(r#"{"cache_salt":"tenant-a"}"#).unwrap());
    assert_eq!(tokens::scope_in(0), 0);
    assert_eq!(tokens::scope_in(salt), tokens::scope_in(salt));
    for said in [1, salt, u64::MAX] {
        let here = tokens::scope_in(said);
        assert!(here != 0 && here != said && here != salt, "{said}");
    }
}

/// A key's tokens a minute hold at a front: the prompt's and the reply's are charged to it, and past them the next request is refused 429.
#[test]
fn a_key_past_its_tokens_is_refused_by_a_front() {
    let keys = Some(crate::ops::KeyPolicy::parse(r#"{"*": {"tokens_per_minute": 7}}"#).unwrap());
    let (front, _) = front_of(&[engine(Fake::new(64, 32), true, Some(ENGINES_KEY))], crate::ops::Admission { keys, ..Default::default() });
    let ask = r#"{"prompt":[1,2,3],"max_tokens":2,"temperature":0,"ignore_eos":true}"#;
    // (5 tokens, under the 7; then 10, past them)
    for code in [200, 200, 429] {
        let (got, body) = call(front, "/v1/completions", ask);
        assert_eq!(got, code, "{body}");
    }
    assert_eq!(charged(front), 10);
}

/// An engine that says what `like` says of itself, takes every sequence, and says nothing more of it: `taken` hears of each.
fn silent(like: SocketAddr, taken: std::sync::mpsc::Sender<()>) -> SocketAddr {
    let head = format!("GET {} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {ENGINES_KEY}\r\nConnection: close\r\n\r\n", tokens::HELLO);
    let hello = exchange(like, head);
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = l.local_addr().unwrap();
    std::thread::spawn(move || {
        for mut c in l.incoming().flatten() {
            let (hello, taken) = (hello.clone(), taken.clone());
            std::thread::spawn(move || {
                let mut b = vec![0; 1 << 16];
                let n = c.read(&mut b).unwrap_or(0);
                if b[..n].starts_with(b"GET") {
                    return drop(c.write_all(hello.as_bytes()));
                }
                let _ = c.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
                let _ = taken.send(());
                while c.write_all(b"1\r\n\n\r\n").is_ok() {
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
        }
    });
    at
}

/// A client that goes away while its prompt is read is charged that prompt, once, as the scheduler charges it as the sequence is let in.
#[test]
fn a_client_that_leaves_before_the_first_token_is_charged_its_prompt() {
    let keys = Some(crate::ops::KeyPolicy::parse(r#"{"*": {"tokens_per_minute": 1000}}"#).unwrap());
    let (taken, took) = std::sync::mpsc::channel();
    let engine = silent(engine(Fake::new(64, 32), true, Some(ENGINES_KEY)), taken);
    let (front, _) = front_of(&[engine], crate::ops::Admission { keys, ..Default::default() });
    let mut c = TcpStream::connect(front).unwrap();
    let body = r#"{"prompt":[1,2,3],"max_tokens":4,"stream":true}"#;
    c.write_all(
        format!("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes(),
    )
    .unwrap();
    took.recv_timeout(Duration::from_secs(20)).unwrap();
    assert_eq!(charged(front), 0);
    drop(c);
    let until = Instant::now() + Duration::from_secs(20);
    while charged(front) == 0 {
        assert!(Instant::now() < until, "nothing was charged");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(charged(front), 3);
}

/// The tokens a front has charged to its clients' keys, by its metrics.
fn charged(front: SocketAddr) -> u64 {
    let metrics = get(front, "/metrics");
    metrics.lines().filter(|l| l.starts_with("glyd_key_tokens_total{")).filter_map(|l| l.rsplit(' ').next()?.parse::<u64>().ok()).sum()
}

/// What an engine does not take of a front: a token the model does not have, wherever it is named, a number past its bounds, a field it does not know, any
/// request without the key, and any at all where the operator has not turned the routes on.
#[test]
fn an_engine_checks_what_a_front_sends() {
    let ask = |change: &dyn Fn(&mut serde_json::Value)| {
        let mut v = serde_json::to_value(Ask::of(&submit(vec![1, 2, 3], Reply { max_new: 2, ..Reply::default() }), &[], VOCAB, 1024).unwrap()).unwrap();
        change(&mut v);
        v.to_string()
    };
    let on = engine(Fake::new(64, 32), true, Some(ENGINES_KEY));
    assert_eq!(post(on, Some(ENGINES_KEY), &ask(&|_| {})).0, 200);
    let past = serde_json::json!(VOCAB);
    let dry = |allowed: u64, last: u64| serde_json::json!({"multiplier": 0.5, "base": 1.75, "allowed_length": allowed, "last_n": last, "breakers": []});
    let cases: [(&str, &dyn Fn(&mut serde_json::Value)); 18] = [
        ("prompt", &|v| v["prompt"][1] = past.clone()),
        ("stop_ids", &|v| v["stop_ids"] = serde_json::json!([past])),
        ("allowed", &|v| v["sampling"]["allowed"] = serde_json::json!([past])),
        ("logit_bias", &|v| v["sampling"]["logit_bias"] = serde_json::json!([[past, 1.0]])),
        ("bad_words", &|v| v["sampling"]["bad_words"] = serde_json::json!([[past]])),
        ("logprob_ids", &|v| v["sampling"]["logprob_ids"] = serde_json::json!([past])),
        ("resume", &|v| v["sampling"]["resume"] = serde_json::json!([past])),
        ("prompt", &|v| v["prompt"] = serde_json::json!(vec![1; 64 * crate::kv::PAGE + 1])),
        ("temperature", &|v| v["sampling"]["temperature"] = serde_json::json!(9.0)),
        ("logprobs", &|v| v["logprobs"] = serde_json::json!(100_000)),
        ("max_new", &|v| v["max_new"] = serde_json::json!(u64::MAX)),
        ("min_tokens", &|v| v["sampling"]["min_tokens"] = serde_json::json!(u64::MAX)),
        ("top_k", &|v| v["sampling"]["top_k"] = serde_json::json!(u64::MAX)),
        ("repeat_last_n", &|v| v["sampling"]["repeat_last_n"] = serde_json::json!(u64::MAX)),
        ("dry.last_n", &|v| v["sampling"]["dry"] = dry(1, u64::MAX)),
        ("dry.allowed_length", &|v| v["sampling"]["dry"] = dry(u64::MAX, 1)),
        ("priority", &|v| v["priority"] = serde_json::json!(3)),
        ("unknown field", &|v| v["key"] = serde_json::json!(1)),
    ];
    for (name, change) in cases {
        let (code, body) = post(on, Some(ENGINES_KEY), &ask(change));
        assert!(code == 400 && body.contains(name), "{name}: {code} {body}");
    }
    assert_eq!(post(on, None, &ask(&|_| {})).0, 401);
    assert_eq!(post(on, Some("another"), &ask(&|_| {})).0, 401);
    let off = engine(Fake::new(64, 32), false, Some(ENGINES_KEY));
    let (code, body) = post(off, Some(ENGINES_KEY), &ask(&|_| {}));
    assert!(code == 404 && body.contains("--engine-api"), "{code} {body}");
}

/// Two releases do not pair, nor two contracts, a model that writes no text, another model's tokens or a shorter context; both versions are named.
#[test]
fn an_engine_of_another_release_is_refused() {
    let own = Hello {
        contract: tokens::CONTRACT.into(),
        version: env!("CARGO_PKG_VERSION").into(),
        model: "m".into(),
        repo: None,
        revision: None,
        context: 1024,
        vocab: VOCAB,
        tokens: "aa".into(),
        ends: vec![0],
        concurrency: 4,
        writes: true,
    };
    let refused = |h: Hello| pair(&serde_json::to_vec(&h).unwrap()).unwrap_err();
    assert_eq!(pair(&serde_json::to_vec(&own).unwrap()).unwrap(), own);
    let why = refused(Hello { version: "0.1.0".into(), ..own.clone() });
    assert!(why.contains("0.1.0") && why.contains(env!("CARGO_PKG_VERSION")), "{why}");
    assert!(refused(Hello { contract: "glyd-tokens/2".into(), ..own.clone() }).contains("glyd-tokens/2"));
    assert!(refused(Hello { writes: false, ..own.clone() }).contains("embedding"));
    // (a later release may say other things of itself: its version is read first)
    assert!(pair(br#"{"contract":"glyd-tokens/1","version":"99.0.0"}"#).unwrap_err().contains("99.0.0"));
    let want = Want { vocab: VOCAB, tokens: "aa".into(), window: 1024 };
    assert!(want.fits(&own).is_ok());
    assert!(want.fits(&Hello { tokens: "bb".into(), ..own.clone() }).unwrap_err().contains("tokens"));
    assert!(want.fits(&Hello { context: 512, ..own }).unwrap_err().contains("512"));

    // (one that does not answer fronts stops the start, with what to do)
    let off = engine(Fake::new(64, 32), false, Some(ENGINES_KEY));
    assert!(engines(&[off]).meet().unwrap_err().what.contains("--engine-api"));
    let other = engine(Fake::new(64, 32), true, Some("another-key"));
    assert!(engines(&[other]).meet().unwrap_err().what.contains(KEY));
}

/// A client that goes away from the front ends its sequence in the engine, long before the tokens it asked for.
#[test]
fn a_client_that_leaves_the_front_stops_the_engine() {
    let mut f = Fake::new(64, 32);
    f.decode_delay = Duration::from_millis(5);
    let decoded = f.decoded.clone();
    let (front, _) = front(&[engine(f, true, Some(ENGINES_KEY))]);
    let mut c = TcpStream::connect(front).unwrap();
    let body = r#"{"prompt":"w1 w2 w3","max_tokens":900,"temperature":0,"ignore_eos":true,"stream":true}"#;
    c.write_all(
        format!("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes(),
    )
    .unwrap();
    assert!(c.read(&mut [0; 1024]).unwrap() > 0);
    while decoded.load(Ordering::Relaxed) < 3 {
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(c);
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        let before = decoded.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(200));
        if decoded.load(Ordering::Relaxed) == before {
            assert!(before < 890, "the engine ran on to the end: {before} tokens");
            break;
        }
        assert!(Instant::now() < until, "the engine still runs the sequence");
    }
}

/// An engine that is not there is passed over while another is, and a front with none says so: not ready, and 503 with words that name no address.
#[test]
fn a_front_says_whether_an_engine_is_reached() {
    // (port 1: the system gives it to no server that asks for any port, as the engine and the front here do)
    let closed = SocketAddr::from(([127, 0, 0, 1], 1));
    let (here, rt) = front(&[closed, engine(Fake::new(64, 32), true, Some(ENGINES_KEY))]);
    let ask = r#"{"prompt":"w1","max_tokens":2,"temperature":0}"#;
    assert_eq!(call(here, "/v1/completions", ask).0, 200);
    assert!(get(here, "/ready").starts_with("HTTP/1.1 200"));
    let metrics = get(here, "/metrics");
    assert!(metrics.contains("glyd_render_engine_up{engine=\"1\"} 0") && metrics.contains("glyd_render_engine_up{engine=\"2\"} 1"), "{metrics}");

    // (the front may have asked the engine again between the two, and has it in use then: another try)
    let f = rt.render.get().unwrap();
    let refused = |asked: &dyn Fn() -> (u16, String)| {
        let mut tries = (0..5).map(|_| {
            f.engines.all[1].becomes(State::Refused("a test".into()));
            asked()
        });
        tries.find(|(code, _)| *code == 503).expect("a front with no engine says so")
    };
    let (_, body) = refused(&|| call(here, "/v1/completions", ask));
    assert!(body.contains("no engine is reached") && !body.contains("127.0.0.1"), "{body}");
    refused(&|| (if get(here, "/ready").starts_with("HTTP/1.1 503") { 503 } else { 200 }, String::new()));
}

/// What is not an engine's address is refused before anything is asked.
#[test]
fn the_engines_are_addresses_and_no_more() {
    for bad in ["", "10.0.0.5:8000", "http://u:p@h:1", "http://h:1/v1", "http://h:1,http://h:1"] {
        assert!(Engines::of(bad, None).is_err(), "{bad:?}");
    }
    let some = Engines::of("http://10.0.0.5:8000/, http://127.0.0.1:1", None).unwrap_or_else(|r| panic!("{}", r.what));
    assert_eq!(some.in_the_clear(), ["http://10.0.0.5:8000"]);
}

fn shared() -> Shared {
    Shared {
        tok: toy(),
        chat: None,
        name: "fake".into(),
        defaults: Params::default(),
        window: 1024,
        vocab: VOCAB,
        operator: Operator::default(),
        refused: &[],
        rt: Context::new(),
    }
}

fn submit(prompt: Vec<u32>, reply: Reply) -> Submit {
    Submit {
        prompt,
        reply,
        out: std::sync::mpsc::channel().0,
        abort: Default::default(),
        resumed: Default::default(),
        cached: Default::default(),
        created: Default::default(),
        scope: u64::MAX,
        pin: 5,
        priority: 0,
        key: 0,
        images: Vec::new(),
    }
}

fn exchange(to: SocketAddr, text: String) -> String {
    let mut c = TcpStream::connect(to).unwrap();
    c.write_all(text.as_bytes()).unwrap();
    let mut out = String::new();
    c.read_to_string(&mut out).unwrap();
    out
}

fn get(to: SocketAddr, path: &str) -> String {
    exchange(to, format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"))
}

fn post(to: SocketAddr, key: Option<&str>, body: &str) -> (u16, String) {
    let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
    let head =
        format!("POST {} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth}Connection: close", tokens::GENERATE, body.len());
    let out = exchange(to, format!("{head}\r\n\r\n{body}"));
    (out.split_whitespace().nth(1).unwrap().parse().unwrap(), out)
}
