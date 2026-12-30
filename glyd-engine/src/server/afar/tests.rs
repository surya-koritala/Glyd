use super::super::tests::{at, events, f64_of, put_together, qwen3_template, serving_dir};
use super::*;
use std::collections::VecDeque;
use std::io::Read;
use std::net::SocketAddr;
use std::sync::Mutex;

/// What the pretended cluster does with its next run in place of running it to its end.
enum Act {
    /// No machine takes it.
    Refuses(Fault),
    /// So many tokens are made, then this happens.
    Then(usize, Fault),
    /// It forgets this many of the reply's last tokens as the run begins: the fault the checks must see.
    Forgets(usize),
}

/// How it finds a reply's next token.
enum Next {
    /// A digest of the seed and of every token before it: one that is dropped, doubled or drawn at another place changes all that follow.
    Drawn { letters: Vec<u32>, end_at: usize },
    /// The reply is these tokens, and then its end.
    Script(Vec<u32>),
}

/// A cluster that is not there.
struct Pretend {
    next: Next,
    /// The most tokens of a run.
    run: usize,
    acts: Mutex<VecDeque<Act>>,
    /// The tokens each run came with, and how many more it was asked for.
    runs: Mutex<Vec<(usize, usize)>>,
    /// What each run's reply is called.
    ids: Mutex<Vec<String>>,
    /// The seed and the prompt of the last reply, as its first run came with them.
    began: Mutex<(u64, Vec<u32>)>,
    admits: Mutex<VecDeque<Fault>>,
    asked: Mutex<Vec<String>>,
    /// The scopes that asked before, whose prompts are held but for their last token.
    scopes: Mutex<std::collections::BTreeSet<u64>>,
    /// Each token takes so long.
    slow: Duration,
    left: AtomicU32,
}

const TOKEN: &str = "a-token-of-the-cluster";
/// What a machine of the cluster says where it reaches no coordinator.
const NOBODY: &str = "the machine that coordinates did not answer, see `glyd cluster status`";

impl Pretend {
    fn new(next: Next, run: usize, acts: Vec<Act>) -> Pretend {
        Pretend {
            next,
            run,
            acts: Mutex::new(acts.into()),
            runs: Default::default(),
            ids: Default::default(),
            began: Default::default(),
            admits: Default::default(),
            asked: Default::default(),
            scopes: Default::default(),
            slow: Duration::ZERO,
            left: AtomicU32::new(0),
        }
    }

    /// The first `n` letters of the last reply, as they are where no run was lost and no token dropped, doubled or drawn with another seed.
    fn whole(&self, n: usize) -> String {
        let Next::Drawn { letters, .. } = &self.next else { panic!("a script") };
        let ((seed, prompt), mut sofar) = (self.began.lock().unwrap().clone(), Vec::new());
        let one = |sofar: &mut Vec<u32>| {
            let l = draw(seed, &prompt, sofar) % letters.len();
            sofar.push(letters[l]);
            char::from(b'a' + l as u8)
        };
        (0..n).map(|_| one(&mut sofar)).collect()
    }
}

fn draw(seed: u64, prompt: &[u32], sofar: &[u32]) -> usize {
    let all = seed.to_le_bytes().into_iter().chain(prompt.iter().chain(sofar).flat_map(|t| t.to_le_bytes()));
    key_digest(&all.map(|b| format!("{b:02x}")).collect::<String>())[0].into()
}

impl Afar for Pretend {
    fn admits(&self, token: &str) -> std::result::Result<(), Fault> {
        self.asked.lock().unwrap().push(token.to_string());
        if let Some(f) = self.admits.lock().unwrap().pop_front() {
            return Err(f);
        }
        if token == TOKEN {
            Ok(())
        } else {
            Err(Fault::new(Why::Denied, "no token of this cluster"))
        }
    }

    fn ready(&self) -> std::result::Result<(), Fault> {
        self.acts.lock().unwrap().iter().find_map(|a| if let Act::Then(0, f) = a { Some(f.clone()) } else { None }).map_or(Ok(()), Err)
    }

    fn record(&self, path: &str, token: &str) -> std::result::Result<Option<Vec<u8>>, Fault> {
        assert_eq!(token, TOKEN);
        self.ready().map(|()| match path {
            "/v1/cluster" => Some(b"{\"machines\":[]}".to_vec()),
            "/v1/cluster/traces" => Some(b"[]".to_vec()),
            path => path.ends_with("/chatcmpl-1").then(|| b"{\"runs\":[]}".to_vec()),
        })
    }

    fn run(&self, ask: &Ask, each: &mut dyn FnMut(u32) -> bool) -> std::result::Result<Finish, Fault> {
        if ask.token != TOKEN {
            return Err(Fault::new(Why::Denied, "no token of this cluster"));
        }
        let act = self.acts.lock().unwrap().pop_front();
        if let Some(Act::Refuses(f)) = act {
            return Err(f);
        }
        self.runs.lock().unwrap().push((ask.made.len(), ask.most));
        self.ids.lock().unwrap().push(ask.id.to_string());
        if ask.made.is_empty() {
            *self.began.lock().unwrap() = (ask.seed, ask.prompt.to_vec());
        }
        // (a run that goes on holds the reply too: no count of a prompt's)
        let held = if ask.made.is_empty() { ask.prompt.len() - 1 } else { ask.prompt.len() + ask.made.len() };
        if !self.scopes.lock().unwrap().insert(ask.scope) {
            ask.kept.store(held as u32, Ordering::Relaxed);
        }
        let mut sofar = ask.made.to_vec();
        let (until, then) = match act {
            Some(Act::Then(n, f)) => (n, Some(f)),
            Some(Act::Forgets(n)) => {
                sofar.truncate(sofar.len().saturating_sub(n));
                (usize::MAX, None)
            }
            Some(Act::Refuses(_)) | None => (usize::MAX, None),
        };
        for n in 0..ask.most.min(self.run) {
            if n == until {
                break;
            }
            if ask.gone.load(Ordering::Relaxed) {
                self.left.fetch_add(1, Ordering::Relaxed);
                return Ok(Finish::Stopped);
            }
            std::thread::sleep(self.slow);
            let next = match &self.next {
                Next::Drawn { letters, end_at } if sofar.len() < *end_at || ask.ends.is_empty() => letters[draw(ask.seed, ask.prompt, &sofar) % letters.len()],
                Next::Script(s) if sofar.len() < s.len() => s[sofar.len()],
                _ => ask.ends[0],
            };
            sofar.push(next);
            if !each(next) {
                self.left.fetch_add(ask.gone.load(Ordering::Relaxed).into(), Ordering::Relaxed);
                return Ok(Finish::Stopped);
            }
            if ask.ends.contains(&next) {
                return Ok(Finish::Stop);
            }
        }
        then.map_or(Ok(Finish::Length), Err)
    }
}

/// A front end over `make`'s cluster, with a tokenizer whose tokens are characters.
struct Site {
    at: SocketAddr,
    cluster: Arc<Pretend>,
    rt: Arc<crate::runtime::context::Context>,
    _open: Opened,
}

fn site(tag: &str, make: impl FnOnce(&Tok) -> Pretend) -> Site {
    let times = Times { ready: Duration::from_millis(1500), hold: Duration::from_secs(3), every: Duration::from_millis(20) };
    site_with(tag, times, Operator::default(), make)
}

fn site_with(tag: &str, times: Times, operator: Operator, make: impl FnOnce(&Tok) -> Pretend) -> Site {
    let dir = serving_dir(&format!("afar-{tag}"), &qwen3_template());
    let (tok, chat) = (Tok::load(&dir).unwrap(), Chat::load(&dir).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    let cluster = Arc::new(make(&tok));
    let rt = crate::runtime::context::Context::new();
    let defaults = Params { temperature: 1.0, ..Params::default() };
    let vocab = tok.vocab_size();
    let shared = Shared { tok, chat, name: "tiny".into(), defaults, window: 4096, vocab, operator, refused: &[], rt: rt.clone() };
    let open = listens(shared, ([127, 0, 0, 1], 0).into(), Front::new(cluster.clone(), times)).unwrap();
    Site { at: open.at, cluster, rt, _open: open }
}

fn letters(tok: &Tok) -> Vec<u32> {
    ('a'..='z').map(|c| tok.encode_with(&c.to_string(), false).unwrap()[0]).collect()
}

/// A drawn reply of `n` tokens, made in runs of `run`.
fn drawn(n: usize, run: usize, acts: Vec<Act>) -> impl FnOnce(&Tok) -> Pretend {
    move |tok| Pretend::new(Next::Drawn { letters: letters(tok), end_at: n }, run, acts)
}

fn scripted(text: &str, run: usize, acts: Vec<Act>) -> impl FnOnce(&Tok) -> Pretend + '_ {
    move |tok| Pretend::new(Next::Script(tok.encode_with(text, false).unwrap()), run, acts)
}

/// A request and its whole answer: the status, the head in lower case, the body with its chunks put together.
fn say(site: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String, String) {
    let mut c = std::net::TcpStream::connect(site).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let h: String = headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
    let head = format!("{method} {path} HTTP/1.1\r\nHost: {site}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{h}\r\n", body.len());
    c.write_all([head.as_bytes(), body.as_bytes()].concat().as_slice()).unwrap();
    let mut raw = Vec::new();
    c.read_to_end(&mut raw).unwrap();
    let raw = String::from_utf8(raw).unwrap();
    let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
    let (status, head) = (head.split_whitespace().nth(1).unwrap().parse().unwrap(), head.to_lowercase());
    let body = if head.contains("transfer-encoding: chunked") { crate::server::logs::dechunk(rest.as_bytes()) } else { rest.into() };
    (status, head, String::from_utf8(body).unwrap())
}

fn post(s: &Site, path: &str, body: &str) -> (u16, String, String) {
    say(s.at, "POST", path, &[("Authorization", &format!("Bearer {TOKEN}"))], body)
}

/// Every API's way to ask for a reply: its path, and its body with the thinking off, streamed or not.
const SHAPES: [(&str, &str); 6] = [
    (
        "/v1/chat/completions",
        r#""messages":[{"role":"user","content":"Hi"}],"max_tokens":MOST,"seed":7,"chat_template_kwargs":{"enable_thinking":false},"stream_options":{"include_usage":true}"#,
    ),
    ("/v1/completions", r#""prompt":"Hi","max_tokens":MOST,"seed":7,"stream_options":{"include_usage":true}"#),
    ("/v1/responses", r#""input":"Hi","max_output_tokens":MOST,"seed":7"#),
    ("/v1/messages", r#""messages":[{"role":"user","content":"Hi"}],"max_tokens":MOST,"seed":7"#),
    ("/api/chat", r#""messages":[{"role":"user","content":"Hi"}],"think":false,"options":{"seed":7,"num_predict":MOST}"#),
    ("/api/generate", r#""prompt":"Hi","think":false,"options":{"seed":7,"num_predict":MOST}"#),
];

fn asked(fields: &str, most: usize, stream: bool) -> String {
    let options = if stream { fields.to_string() } else { fields.replace(r#","stream_options":{"include_usage":true}"#, "") };
    format!("{{\"model\":\"tiny\",\"stream\":{stream},{}}}", options.replace("MOST", &most.to_string()))
}

/// The text of a reply, thinking and all, its tokens as its usage counts them, and how it ended.
fn read(path: &str, stream: bool, body: &str) -> (String, usize, String) {
    let str_at = |v: &Value, p: &[&str]| {
        p.iter()
            .try_fold(v, |v, k| match k.parse::<usize>() {
                Ok(i) => v.as_array().and_then(|l| l.get(i)),
                Err(_) => v.get(k),
            })
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let count = |v: &Value, p: &[&str]| f64_of(at(v, p)) as usize;
    let whole = || json::parse(body).unwrap_or_else(|e| panic!("{path}: {e}: {body}"));
    match (path, stream) {
        ("/v1/chat/completions", true) => {
            let (think, text, _, finishes, usage) = put_together(body);
            (think + &text, usage.unwrap() as usize, finishes.join(","))
        }
        ("/v1/chat/completions", false) => {
            let v = whole();
            (
                str_at(&v, &["choices", "0", "message", "reasoning_content"]) + &str_at(&v, &["choices", "0", "message", "content"]),
                count(&v, &["usage", "completion_tokens"]),
                str_at(&v, &["choices", "0", "finish_reason"]),
            )
        }
        ("/v1/completions", true) => {
            let all = events(body);
            let text = all.iter().map(|e| str_at(e, &["choices", "0", "text"])).collect();
            let end = all.iter().map(|e| str_at(e, &["choices", "0", "finish_reason"])).collect::<String>();
            (text, count(&all[all.len() - 2], &["usage", "completion_tokens"]), end)
        }
        ("/v1/completions", false) => {
            let v = whole();
            (str_at(&v, &["choices", "0", "text"]), count(&v, &["usage", "completion_tokens"]), str_at(&v, &["choices", "0", "finish_reason"]))
        }
        ("/v1/responses" | "/v1/messages", true) => {
            // (each event has a line of its name and one of its data)
            let all: Vec<Value> = body.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| json::parse(d).ok()).collect();
            if path == "/v1/messages" {
                let text = all.iter().map(|e| str_at(e, &["delta", "thinking"]) + &str_at(e, &["delta", "text"])).collect();
                let last = all.iter().rev().find(|e| str_at(e, &["type"]) == "message_delta").unwrap();
                return (text, count(last, &["usage", "output_tokens"]), str_at(last, &["delta", "stop_reason"]));
            }
            let text = all.iter().filter(|e| str_at(e, &["type"]).ends_with("text.delta")).map(|e| str_at(e, &["delta"])).collect();
            let last = all.last().unwrap();
            (text, count(last, &["response", "usage", "output_tokens"]), str_at(last, &["response", "status"]))
        }
        ("/v1/responses", false) => {
            let v = whole();
            let texts = |o: &Value| o.get("content").and_then(Value::as_array).unwrap_or(&[]).iter().map(|c| str_at(c, &["text"])).collect::<String>();
            (at(&v, &["output"]).as_array().unwrap().iter().map(texts).collect(), count(&v, &["usage", "output_tokens"]), str_at(&v, &["status"]))
        }
        ("/v1/messages", false) => {
            let v = whole();
            let texts = |c: &Value| str_at(c, &["thinking"]) + &str_at(c, &["text"]);
            (at(&v, &["content"]).as_array().unwrap().iter().map(texts).collect(), count(&v, &["usage", "output_tokens"]), str_at(&v, &["stop_reason"]))
        }
        _ => {
            let all: Vec<Value> = body.lines().filter(|l| !l.is_empty()).map(|l| json::parse(l).unwrap_or_else(|e| panic!("{path}: {e}: {l}"))).collect();
            let text = all
                .iter()
                .map(|e| str_at(e, &["message", "thinking"]) + &str_at(e, &["message", "content"]) + &str_at(e, &["thinking"]) + &str_at(e, &["response"]))
                .collect();
            let last = all.last().unwrap();
            (text, count(last, &["eval_count"]), str_at(last, &["done_reason"]))
        }
    }
}

fn lost() -> Fault {
    Fault::new(Why::Lost, "the machine 10.0.0.2 does not answer")
}

/// In each API, streamed and whole: a reply made in many runs, two of them cut off by a lost machine and one of them before its first token, is the reply of a cluster
/// nothing happens to, each token in it once and counted once. (The Messages API has no seed: each of its replies has its own.)
#[test]
fn a_reply_goes_on_over_runs_and_lost_machines_in_every_api() {
    for (n, most, finish) in [(61, 200, "stop"), (500, 40, "length")] {
        let calm = site(&format!("calm-{n}"), drawn(n, usize::MAX, vec![]));
        for (path, fields) in SHAPES {
            for stream in [false, true] {
                let acts = vec![Act::Then(5, lost()), Act::Then(0, lost()), Act::Then(9, lost())];
                let torn = site(&format!("torn-{n}"), drawn(n, 7, acts));
                let body = asked(fields, most, stream);
                let (a, b) = (post(&calm, path, &body), post(&torn, path, &body));
                assert_eq!((a.0, b.0), (200, 200), "{path} {stream}: {} {}", a.2, b.2);
                let (a, b) = (read(path, stream, &a.2), read(path, stream, &b.2));
                assert_eq!((&a.0, &b.0), (&calm.cluster.whole(n.min(most)), &torn.cluster.whole(n.min(most))), "{path} {stream}");
                assert!((a.1, &a.2) == (b.1, &b.2) && (a.0 == b.0 || path == "/v1/messages"), "{path} {stream}: {a:?} {b:?}");
                assert_eq!(a.0.chars().count(), n.min(most), "{path} {stream}: a letter a token: {a:?}");
                assert!(a.1 == n.min(most) || a.1 == n.min(most) + 1, "{path} {stream}: the usage counts the tokens (and the one that ends the reply): {a:?}");
                assert!(!a.2.is_empty(), "{path} {stream} {finish}: no word of how it ended");
                let runs = torn.cluster.runs.lock().unwrap().clone();
                assert_eq!((runs[0].0, runs[1].0, runs[2].0), (0, 5, 5), "{path} {stream}: {runs:?}");
                assert!(runs.windows(2).all(|w| w[0].0 <= w[1].0) && runs.iter().all(|r| r.0 + r.1 == most), "{runs:?}");
            }
        }
    }
}

/// Every run of a reply has the id its client reads in it (a request's trace is found by that), and of several choices each has its own.
#[test]
fn a_reply_s_runs_have_the_id_its_client_reads() {
    for (path, fields) in SHAPES {
        let site = site("ids", drawn(30, 7, vec![]));
        let (status, _, body) = post(&site, path, &asked(fields, 20, false));
        assert_eq!(status, 200, "{path}: {body}");
        let ids = site.cluster.ids.lock().unwrap().clone();
        assert_eq!(ids.len(), 3, "{path}: {ids:?}");
        assert!(ids.iter().all(|id| *id == ids[0] && id.len() > 8), "{path}: {ids:?}");
        // (Ollama's replies have none of their own)
        let reply = json::parse(&body).unwrap();
        let said = reply.get("id").and_then(Value::as_str);
        assert!(said.is_none_or(|id| id == ids[0]) && said.is_none() == path.starts_with("/api/"), "{path}: {ids:?} {said:?}");
    }
    let site = site("ids-2", drawn(5, 100, vec![]));
    let body = r#"{"model":"tiny","messages":[{"role":"user","content":"Hi"}],"n":3,"max_tokens":9,"request_id":"mine"}"#;
    assert_eq!(post(&site, "/v1/chat/completions", body).0, 200);
    let mut ids = site.cluster.ids.lock().unwrap().clone();
    ids.sort();
    assert_eq!(ids, ["chatcmpl-mine", "chatcmpl-mine-2", "chatcmpl-mine-3"]);
}

/// A request's `cache_salt` goes to the cluster with each of its runs as a digest, another for each, and the usage says what the first run found, only to a request that
/// has one.
#[test]
fn a_cache_salt_is_the_runs_scope_and_its_usage_says_what_was_held() {
    let s = site("scope", drawn(61, 7, vec![]));
    let ask = |s: &Site, salt: &str| {
        let body = format!(r#"{{"prompt":"Hello there","max_tokens":20,"seed":7{salt}}}"#);
        let (status, _, got) = post(s, "/v1/completions", &body);
        assert_eq!(status, 200, "{got}");
        let usage = json::parse(&got).unwrap();
        let found = at(&usage, &["usage"]).get("prompt_tokens_details").and_then(|d| d.get("cached_tokens")).map(|v| f64_of(v) as usize);
        (found.filter(|n| *n > 0), f64_of(at(&usage, &["usage", "prompt_tokens"])) as usize)
    };
    let (a, b) = (r#","cache_salt":"tenant-a""#, r#","cache_salt":"tenant-b""#);
    let (_, prompt) = ask(&s, "");
    assert_eq!(ask(&s, "").0, None, "a request without a salt is told what was held");
    assert_eq!((ask(&s, a).0, ask(&s, b).0), (None, None), "a salt's first request finds something");
    assert_eq!((ask(&s, a).0, ask(&s, b).0), (Some(prompt - 1), Some(prompt - 1)));
    let scopes = s.cluster.scopes.lock().unwrap().clone();
    assert_eq!((scopes.len(), scopes.contains(&0)), (3, true), "{scopes:?}");
    // The first run finds nothing and is lost before its first token: what the next one finds is not the reply's. One that no machine took is not the first.
    let s = site("scope-lost", drawn(61, 7, vec![Act::Then(0, lost())]));
    assert_eq!(ask(&s, a).0, None, "the second run's count is told");
    s.cluster.acts.lock().unwrap().push_back(Act::Refuses(Fault::new(Why::NotReady, "a machine loads")));
    assert_eq!(ask(&s, a).0, Some(prompt - 1));
}

/// The reply above is read by a check that sees a token dropped at a join: the same with that fault planted is another reply.
#[test]
fn a_token_dropped_at_a_join_is_seen() {
    let calm = site("whole", drawn(61, usize::MAX, vec![]));
    let faulty = site("dropped", drawn(61, 30, vec![Act::Then(30, lost()), Act::Forgets(1)]));
    let (path, fields) = SHAPES[0];
    let body = asked(fields, 200, false);
    let (a, b) = (read(path, false, &post(&calm, path, &body).2), read(path, false, &post(&faulty, path, &body).2));
    assert_eq!(a.0[..30], b.0[..30]);
    assert_ne!(a.0, b.0);
}

/// A stop string whose letters are made by two runs is found, and nothing after it is sent; the run it ends is told so.
#[test]
fn a_stop_string_is_found_across_a_join() {
    let s = site("stop", scripted("one two three four", 6, vec![]));
    for stream in [false, true] {
        let body = format!(r#"{{"prompt":"Hi","max_tokens":100,"stop":["o thr"],"stream":{stream},"stream_options":{{"include_usage":true}}}}"#);
        let body = if stream { body } else { body.replace(r#","stream_options":{"include_usage":true}"#, "") };
        let (status, _, got) = post(&s, "/v1/completions", &body);
        let (text, _, end) = read("/v1/completions", stream, &got);
        assert_eq!((status, text.as_str(), end.as_str()), (200, "one tw", "stop"), "{got}");
    }
}

/// A budget of thinking: past it the mark that closes the thinking is put in the reply, and the answer is asked for after it; a thinking that closes in time is left.
#[test]
fn a_thinking_budget_holds() {
    let script = "<think>\nlong thoughts about it</think>\n\nThe answer.";
    let ask = |budget: usize| {
        let s = site("budget", scripted(script, 500, vec![]));
        let body = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"max_tokens":100,"thinking_token_budget":{budget}}}"#);
        let (status, _, got) = post(&s, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "{got}");
        let v = json::parse(&got).unwrap();
        let of = |k: &str| at(&v, &["choices", "0", "message"]).get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
        let runs = s.cluster.runs.lock().unwrap().clone();
        (of("reasoning_content"), of("content"), runs)
    };
    let (think, answer, _) = ask(80);
    assert_eq!((think.as_str(), answer.as_str()), ("long thoughts about it", "The answer."));
    let (think, _, runs) = ask(5);
    assert!(think.len() <= 6 && "long thoughts".starts_with(&think), "{think:?}");
    assert!(runs.len() >= 2 && runs[1].0 > runs[0].0, "a second run goes on after the mark: {runs:?}");
}

/// A model that is not ready: the request waits, and goes ahead once it is; past the wait it is told what the model does and when to come back, in each API's form. A
/// model that could not start, and a line that is full, are said at once.
#[test]
fn a_request_waits_for_a_model_that_loads_and_is_told_why_not() {
    let loading = || Fault::new(Why::NotReady, "loading (12 of 32 layers)");
    let (path, fields) = SHAPES[0];
    let soon = site("soon", drawn(9, 100, (0..10).map(|_| Act::Then(0, loading())).collect()));
    let (status, _, body) = post(&soon, path, &asked(fields, 50, false));
    assert_eq!((status, read(path, false, &body).0.len()), (200, 9), "{body}");
    for (path, fields) in SHAPES {
        for (stream, fault, code, after, waits) in [
            (false, loading(), "model_not_ready", 5, true),
            (false, Fault::new(Why::NotReady, "downloading (42%, about 40 s left)").after(40), "model_not_ready", 40, true),
            (false, Fault::new(Why::Failed, "out of memory on 10.0.0.2"), "model_not_ready", 10, false),
            (true, Fault::new(Why::Failed, "out of memory on 10.0.0.2"), "model_not_ready", 10, false),
            (false, Fault::new(Why::Busy, "8 answers run and 16 wait"), "busy", 1, false),
            (false, Fault::new(Why::Unreachable, NOBODY), "machine_unreachable", 5, true),
        ] {
            let s = site("never", drawn(9, 100, (0..2000).map(|_| Act::Then(0, fault.clone())).collect()));
            let t = Instant::now();
            let (status, head, body) = post(&s, path, &asked(fields, 50, stream));
            assert_eq!(status, 503, "{path}: {body}");
            assert!(head.contains(&format!("retry-after: {after}\r\n")) || head.ends_with(&format!("retry-after: {after}")), "{path} {code}: {head}");
            assert!(body.contains(&fault.words), "{path}: {body}");
            assert!(!path.starts_with("/v1/chat") || body.contains(&format!("\"code\":\"{code}\"")), "{path}: {body}");
            assert_eq!(t.elapsed() >= Duration::from_millis(1400), waits, "{path} {code}: {:?}", t.elapsed());
        }
    }
    let (status, _, body) = say(site("ready", drawn(9, 9, vec![Act::Then(0, loading())])).at, "GET", "/ready", &[], "");
    assert_eq!(status, 503);
    assert!(body.contains("12 of 32") && body.contains("model_not_ready"), "{body}");
    assert_eq!(say(soon.at, "GET", "/ready", &[], "").0, 200);
}

/// A reply that nothing goes on with ends with an error in its API's own form and never as if it were whole: a stream by its error event, a whole reply by a status.
/// One that is lost again and again with no token made between is asked for twice more, and then no longer; the operator's stop ends a reply at once.
#[test]
fn a_reply_that_cannot_go_on_ends_with_an_error() {
    let stopped = || Fault::new(Why::Stopped, "stopped from 10.0.0.1");
    for (path, fields) in SHAPES {
        for stream in [false, true] {
            for (acts, code, runs) in [
                (vec![Act::Then(4, lost()), Act::Then(0, lost()), Act::Then(0, lost()), Act::Then(0, lost())], "A machine of the cluster was lost", 3),
                (vec![Act::Then(4, stopped())], "The model was stopped", 1),
            ] {
                let s = site("ends", drawn(50, 100, acts));
                let (status, _, body) = post(&s, path, &asked(fields, 100, stream));
                assert!(body.contains(code), "{path} {stream}: {body}");
                assert_eq!(status, if stream { 200 } else { 500 }, "{path}: {body}");
                assert_eq!(s.cluster.runs.lock().unwrap().len(), runs, "{path} {stream}");
                let whole = ["\"finish_reason\":\"stop\"", "\"finish_reason\":\"length\"", "message_stop", "response.completed", "\"done_reason\":\"stop\""];
                assert!(!whole.iter().any(|w| body.contains(w)), "{path} {stream}: {body}");
            }
        }
    }
    let s = site("code", drawn(50, 100, vec![Act::Then(4, stopped())]));
    let (_, _, body) = post(&s, SHAPES[0].0, &asked(SHAPES[0].1, 100, true));
    assert!(body.contains("\"code\":\"model_stopped\"") && body.trim_end().ends_with("data: [DONE]"), "{body}");
}

/// The token: asked of the cluster before the body is read, in either API's header; a refusal in each API's form; none, or a wrong one, runs nothing; a yes is kept for a
/// moment and a no never; the health check needs none.
#[test]
fn a_token_is_asked_of_the_cluster_before_the_body() {
    let s = site("token", drawn(5, 100, vec![]));
    let (path, fields) = SHAPES[0];
    let body = asked(fields, 50, false);
    let wrong = "Bearer another-token";
    for (path, _) in SHAPES {
        for headers in [vec![], vec![("Authorization", wrong)], vec![("Authorization", "Basic abc")], vec![("x-api-key", "another-token")]] {
            let (status, head, said) = say(s.at, "POST", path, &headers, "this is not JSON");
            assert_eq!(status, 401, "{path}: {said}");
            assert!(head.contains("www-authenticate: bearer") && !said.contains("another-token"), "{path}: {head} {said}");
        }
    }
    // (none was kept, and one with no token at all was never asked about)
    assert_eq!(s.cluster.asked.lock().unwrap().iter().filter(|t| *t == "another-token").count(), 2 * SHAPES.len());
    assert!(s.cluster.runs.lock().unwrap().is_empty());
    for headers in [("Authorization", format!("Bearer {TOKEN}")), ("x-api-key", TOKEN.to_string())] {
        assert_eq!(say(s.at, "POST", path, &[(headers.0, &headers.1)], &body).0, 200);
    }
    assert_eq!(s.cluster.asked.lock().unwrap().iter().filter(|t| *t == TOKEN).count(), 1, "the second within the moment is not asked about");
    assert_eq!(say(s.at, "GET", "/health", &[], "").0, 200);
    assert_eq!(say(s.at, "GET", "/v1/models", &[], "").0, 401);
    // (a page of the browser's, with a token or without)
    assert_eq!(say(s.at, "GET", "/v1/models", &[("Origin", "https://example.com"), ("Authorization", &format!("Bearer {TOKEN}"))], "").0, 403);
    // (no coordinator for a moment: the request waits for the next one)
    let s = site("nobody", drawn(5, 100, vec![]));
    s.cluster.admits.lock().unwrap().extend((0..5).map(|_| Fault::new(Why::Unreachable, NOBODY)));
    assert_eq!(post(&s, path, &body).0, 200);
    let s = site("forbidden", drawn(5, 100, vec![]));
    s.cluster.admits.lock().unwrap().push_back(Fault::new(Why::Forbidden, "this token may not ask for replies"));
    let (status, _, said) = post(&s, path, &body);
    assert!(status == 403 && said.contains("may not ask"), "{status} {said}");
}

/// A kept yes ends after its moment, is found by a digest alone, and no more than a bounded number are kept.
#[test]
fn a_kept_yes_ends() {
    let (k, now) = (Kept::new(), Instant::now());
    k.keep("one", now);
    assert!(k.knows("one", now) && !k.knows("two", now) && !k.knows("one", now + KEPT_FOR));
    assert!(k.held.lock().unwrap().iter().all(|(d, _)| *d != key_digest("one")), "the digest is this process's own");
    (0..200).for_each(|i| k.keep(&i.to_string(), now));
    assert_eq!(k.held.lock().unwrap().len(), KEPT_MOST);
    assert!(k.knows("199", now) && !k.knows("one", now));
}

/// What a cluster does not do yet is refused in words, in each API that can ask for it, before anything runs; the same fields with the values that ask for nothing
/// are taken, and so is a tool the model may call.
#[test]
fn what_is_not_done_is_refused_in_words() {
    let s = site("refused", drawn(5, 100, vec![]));
    let tool = r#""tools":[{"type":"function","function":{"name":"look","parameters":{"type":"object","properties":{"at":{"type":"string"}}}}}]"#;
    let strict = tool.replace("\"name\":\"look\"", "\"name\":\"look\",\"strict\":true");
    let ask = |more: &str| {
        let more = more.to_string();
        post(&s, "/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"max_tokens":20,{more}}}"#))
    };
    for (field, word) in [
        (r#""presence_penalty":0.5"#.to_string(), "presence_penalty"),
        (r#""frequency_penalty":0.5"#.to_string(), "frequency_penalty"),
        (r#""repetition_penalty":1.2"#.to_string(), "repetition_penalty"),
        (r#""logit_bias":{"5":2}"#.to_string(), "logit_bias"),
        (r#""logprobs":true"#.to_string(), "logprobs"),
        (r#""min_tokens":4"#.to_string(), "min_tokens"),
        (r#""min_p":0.1,"mirostat":2"#.to_string(), "mirostat"),
        (r#""response_format":{"type":"json_object"}"#.to_string(), "response_format"),
        (format!(r#"{tool},"tool_choice":"required""#), "tool"),
        (format!(r#"{tool},"tool_choice":{{"type":"function","function":{{"name":"look"}}}}"#), "tool"),
        (strict, "strict"),
    ] {
        let (status, _, body) = ask(&field);
        assert!(status == 400 && body.contains(word) && body.contains("not supported by a cluster yet"), "{field}: {status} {body}");
    }
    assert!(s.cluster.runs.lock().unwrap().is_empty());
    let nothing = r#""presence_penalty":0,"frequency_penalty":0.0,"repetition_penalty":1.0,"logit_bias":{},"logprobs":false,"response_format":{"type":"text"},"min_p":0.05,"top_k":40"#;
    assert_eq!(ask(nothing).0, 200, "{}", ask(nothing).2);
    let (status, _, body) = ask(&format!("{tool},\"tool_choice\":\"auto\""));
    assert_eq!(status, 200, "{body}");
    let (status, _, body) = post(&s, "/v1/embeddings", r#"{"input":"Hi"}"#);
    assert!((400..600).contains(&status), "{status} {body}");
}

/// A tool the model calls by itself is read as `glyd serve` reads it, over the joins of its runs.
#[test]
fn a_call_the_model_makes_is_read_over_joins() {
    let s = site("calls", scripted("<tool_call>\n{\"name\": \"look\", \"arguments\": {\"at\": \"it\"}}\n</tool_call>", 5, vec![]));
    let body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":200,"chat_template_kwargs":{"enable_thinking":false},"tools":[{"type":"function","function":{"name":"look","parameters":{"type":"object"}}}]}"#;
    let (status, _, got) = post(&s, "/v1/chat/completions", body);
    assert_eq!(status, 200, "{got}");
    let v = json::parse(&got).unwrap();
    let call = at(&v, &["choices", "0", "message", "tool_calls", "0", "function"]);
    assert_eq!(
        (at(call, &["name"]).as_str(), at(call, &["arguments"]).as_str().map(|a| a.replace(' ', ""))),
        (Some("look"), Some("{\"at\":\"it\"}".into())),
        "{got}"
    );
}

/// A client that leaves, before the first token or after it, ends its run within the second, and a request cancelled by its id does too.
#[test]
fn a_client_that_leaves_ends_its_run() {
    let slow = |tag: &str| {
        site(tag, |tok| Pretend { slow: Duration::from_millis(20), ..Pretend::new(Next::Drawn { letters: letters(tok), end_at: 4000 }, 4000, vec![]) })
    };
    let (path, fields) = SHAPES[0];
    let gone = |s: &Site| {
        let t = Instant::now();
        while s.cluster.left.load(Ordering::Relaxed) == 0 {
            assert!(t.elapsed() < Duration::from_secs(20), "the run goes on for nobody");
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    for (stream, reads) in [(true, true), (true, false), (false, false)] {
        let s = slow("leaves");
        let body = asked(fields, 3000, stream);
        let mut c = std::net::TcpStream::connect(s.at).unwrap();
        c.write_all(
            format!("POST {path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: {}\r\n\r\n{body}", s.at, body.len()).as_bytes(),
        )
        .unwrap();
        let t = Instant::now();
        while s.cluster.runs.lock().unwrap().is_empty() {
            assert!(t.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(5));
        }
        if reads {
            c.read_exact(&mut [0; 200]).unwrap();
        }
        drop(c);
        gone(&s);
    }
    // (cancelled while its run makes tokens, and as soon as its id is known: a run that has not begun by then never does, and the reply ends all the same)
    for begun in [true, false] {
        let s = slow("cancelled");
        let body = asked(fields, 3000, false).replacen('{', "{\"request_id\":\"mine\",", 1);
        std::thread::scope(|sc| {
            let asked = sc.spawn(|| post(&s, path, &body));
            let t = Instant::now();
            while begun && s.cluster.runs.lock().unwrap().is_empty() {
                assert!(t.elapsed() < Duration::from_secs(20), "no run began");
                std::thread::sleep(Duration::from_millis(5));
            }
            while post(&s, "/v1/glyd/requests/chatcmpl-mine/cancel", "").0 != 200 {
                assert!(t.elapsed() < Duration::from_secs(20), "the request is not known by its id");
                std::thread::sleep(Duration::from_millis(5));
            }
            // (its 3,000 tokens take a minute: a reply that ends in a third of that was ended)
            while !asked.is_finished() {
                assert!(t.elapsed() < Duration::from_secs(20), "the reply goes on after it was cancelled");
                std::thread::sleep(Duration::from_millis(10));
            }
            asked.join().unwrap();
            if begun || !s.cluster.runs.lock().unwrap().is_empty() {
                gone(&s);
            }
        });
    }
}

/// More than a hundred streams at once are all answered, each its own.
#[test]
fn a_hundred_streams_at_once_are_answered() {
    let s = site("many", drawn(40, 9, vec![]));
    let (path, fields) = SHAPES[0];
    let texts: Vec<String> = std::thread::scope(|sc| {
        let all: Vec<_> = (0..120)
            .map(|i| {
                let s = &s;
                sc.spawn(move || {
                    let body = asked(fields, 100, true).replace("\"seed\":7", &format!("\"seed\":{i}"));
                    loop {
                        let (status, _, got) = post(s, path, &body);
                        // (one address holds a share of the connections: past it 503, and it comes back)
                        if status == 503 {
                            std::thread::sleep(Duration::from_millis(50));
                            continue;
                        }
                        assert_eq!(status, 200, "{got}");
                        return read(path, true, &got).0;
                    }
                })
            })
            .collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(texts.iter().all(|t| t.len() == 40));
    assert_eq!(texts.iter().collect::<std::collections::BTreeSet<_>>().len(), 120, "each has its own seed's reply");
    assert!(s.rt.figures.tokens_out() >= 120 * 40);
}

/// The front end over a model's directory: its names listed, its context, its sampling defaults less a penalty; an address that is not this computer's own refused.
#[test]
fn a_front_end_opens_on_a_models_directory() {
    let dir = serving_dir("afar-open", &qwen3_template());
    std::fs::write(dir.join("generation_config.json"), r#"{"do_sample":true,"temperature":0.6,"top_k":20,"repetition_penalty":1.1}"#).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","vocab_size":300}"#).unwrap();
    let made = |listen: SocketAddr| Made {
        dir: dir.clone(),
        names: vec!["org/tiny".into(), "f00d".into()],
        window: 512,
        responses: 1,
        listen,
        times: Times::default(),
    };
    let cluster = |tok: &Tok| Arc::new(drawn(5, 100, vec![])(tok));
    let tok = Tok::load(&dir).unwrap();
    assert!(open(made(([10, 0, 0, 1], 0).into()), cluster(&tok)).is_err());
    let rt = crate::runtime::context::Context::new();
    let (made, own, pretend) = (made(([127, 0, 0, 1], 0).into()), rt.clone(), cluster(&tok));
    let kept = pretend.clone();
    // (a test's listener ends with the thread that opened it)
    let asks = std::thread::spawn(move || {
        crate::runtime::context::Context::serve_here(own);
        let open = open(made, pretend).unwrap();
        let bearer = format!("Bearer {TOKEN}");
        let (status, _, body) = say(open.at, "GET", "/v1/models", &[("Authorization", &bearer)], "");
        assert!(status == 200 && body.contains("org/tiny") && body.contains("f00d") && body.contains("512"), "{body}");
        let (status, _, body) =
            say(open.at, "POST", "/v1/chat/completions", &[("Authorization", &bearer)], r#"{"model":"f00d","messages":[{"role":"user","content":"Hi"}]}"#);
        assert_eq!(status, 200, "{body}");
        // (as many replies kept for `previous_response_id` as were asked for: one, the newest)
        let stored = |input: &str| {
            let (status, _, body) = say(open.at, "POST", "/v1/responses", &[("Authorization", &bearer)], &format!(r#"{{"input":"{input}"}}"#));
            assert_eq!(status, 200, "{body}");
            format!("/v1/responses/{}", json::parse(&body).unwrap().get("id").and_then(Value::as_str).unwrap())
        };
        let (first, second) = (stored("One"), stored("Two"));
        let found = |path: &str| say(open.at, "GET", path, &[("Authorization", &bearer)], "").0;
        assert_eq!((found(&first), found(&second)), (404, 200));
    });
    asks.join().unwrap();
    assert_eq!(kept.runs.lock().unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The code and the wait of an error are read back from a fault's own words, and from no others.
#[test]
fn a_faults_words_say_its_code_and_its_wait() {
    for why in Why::ALL {
        let f = Fault::new(why, "for a reason").after(500);
        if why.opening().is_some() {
            assert_eq!((code_of(&f.said()), after_of(&f.said())), (Some(why.code()), Some(60)), "{f:?}");
        }
    }
    for other in ["the engine stopped; try again in 9 s", "The model is not ready: soon; try again in 900 s", "The cluster is busy: x; try again in x s"] {
        assert_eq!(after_of(other), None, "{other}");
    }
    assert_eq!(code_of("the server's maximum context length"), None);
}

/// The cluster itself, for a program: with a token of the cluster's alone, as the machine that coordinates says it, or why nothing says it now.
#[test]
fn the_cluster_is_shown_to_who_holds_a_token() {
    let s = site("shown", drawn(5, 100, vec![]));
    let bearer = format!("Bearer {TOKEN}");
    assert_eq!(say(s.at, "GET", "/v1/cluster", &[], "").0, 401);
    assert_eq!(say(s.at, "GET", "/v1/cluster", &[("Authorization", "Bearer another-token")], "").0, 401);
    let (status, head, body) = say(s.at, "GET", "/v1/cluster", &[("Authorization", &bearer)], "");
    assert_eq!((status, body.as_str()), (200, "{\"machines\":[]}"));
    assert!(head.contains("application/json"), "{head}");
    assert_ne!(say(s.at, "POST", "/v1/cluster", &[("Authorization", &bearer)], "{}").0, 200);
    // its last requests, and one of them; an id that none of them has, and what is no id
    for (path, status, body) in [
        ("/v1/cluster/traces", 200, "[]"),
        ("/v1/cluster/traces/chatcmpl-1", 200, "{\"runs\":[]}"),
        ("/v1/cluster/traces/chatcmpl-2", 404, "none of this key's last requests"),
        ("/v1/cluster/traces/", 404, "Invalid URL"),
        ("/v1/cluster/traces/a/b", 404, "Invalid URL"),
        ("/v1/clusters", 404, "Invalid URL"),
    ] {
        let said = say(s.at, "GET", path, &[("Authorization", &bearer)], "");
        assert!(said.0 == status && said.2.contains(body), "{path}: {said:?}");
        assert_eq!(say(s.at, "GET", path, &[], "").0, 401, "{path}");
    }
    // (its right has ended since: the yes kept for the body shows nothing)
    s.cluster.admits.lock().unwrap().push_back(Fault::new(Why::Denied, "this token has ended"));
    let (status, head, body) = say(s.at, "GET", "/v1/cluster", &[("Authorization", &bearer)], "");
    assert!(status == 401 && head.contains("www-authenticate: bearer") && !body.contains("machines"), "{status} {head} {body}");
    let s = site("unseen", drawn(5, 100, vec![Act::Then(0, Fault::new(Why::Unreachable, NOBODY))]));
    let (status, head, body) = say(s.at, "GET", "/v1/cluster", &[("Authorization", &bearer)], "");
    assert!(status == 503 && head.contains("retry-after: 5") && body.contains(NOBODY), "{status} {head} {body}");
}

/// Where no coordinator answers, a client is told that and where to look, with a key and, by `/ready`, without one; the server adds nothing of its own, an address least of all.
#[test]
fn a_client_is_told_where_to_look_and_no_address() {
    let nobody = || vec![Act::Then(0, Fault::new(Why::Unreachable, NOBODY))];
    let words = format!("No machine that coordinates the cluster is reached: {NOBODY}; try again in 5 s");
    let (status, _, body) = say(site("unready", drawn(5, 100, nobody())).at, "GET", "/ready", &[], "");
    assert_eq!((status, body), (503, format!("{{\"status\":\"machine_unreachable\",\"message\":\"{words}\"}}")));
    let bearer = format!("Bearer {TOKEN}");
    let (status, _, body) = say(site("unshown", drawn(5, 100, nobody())).at, "GET", "/v1/cluster", &[("Authorization", &bearer)], "");
    let v = json::parse(&body).unwrap();
    assert_eq!((status, at(&v, &["error", "message"]).as_str()), (503, Some(words.as_str())), "{body}");
    assert!(!body.contains("127.0.0.1"), "{body}");
}
