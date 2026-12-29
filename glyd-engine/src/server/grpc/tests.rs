//! The gRPC services through a client of their own (the `h2` crate's): each answer beside the HTTP API's of the same request, and what is refused.

use super::super::tests::{at, call as http_call, Fake};
use super::pb::{health, smg as s, vllm as v, TokenIds};
use super::*;
use std::net::SocketAddr;

/// A model served over HTTP and gRPC at once, from one queue: their addresses.
struct Served {
    http: SocketAddr,
    grpc: SocketAddr,
    rt: Arc<crate::runtime::context::Context>,
    life: Arc<crate::ops::Life>,
}

fn served(f: Fake, key: Option<&str>, local_only: bool, rt: Arc<crate::runtime::context::Context>) -> Served {
    let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let window = f.store.len() * crate::kv::PAGE;
    let shared = Arc::new(Shared {
        tok: crate::tok::tests::toy(&refs),
        chat: None,
        name: "fake".to_string(),
        defaults: Params { temperature: 1.0, ..Params::default() },
        window,
        vocab: 2048,
        operator: Operator::default(),
        refused: &[],
        rt: rt.clone(),
    });
    describe(&shared);
    let (tx, rx) = std::sync::mpsc::channel();
    let life: Arc<crate::ops::Life> = Arc::default();
    let ctx = {
        let (tx, rt, life, key) = (tx.clone(), rt.clone(), life.clone(), Arc::new(key.map(key_digest)));
        move |port| Ctx {
            name: Arc::new("fake".into()),
            window,
            key,
            local_only,
            port,
            tx,
            loading: Arc::new(AtomicBool::new(false)),
            life,
            times: Times { idle: Duration::from_millis(300), ..Times::default() },
            rt,
            tls: None,
            conns: conns::unshared(),
        }
    };
    let http = frontend::serve("127.0.0.1:0", ctx.clone()).unwrap();
    let grpc = serve("127.0.0.1:0", ctx).unwrap();
    std::thread::spawn(move || work_with(&mut Sched::new(f, 4), shared, &rx, &tx));
    Served { http, grpc, rt, life }
}

fn fake() -> Served {
    served(Fake::new(64, 32), None, false, crate::runtime::context::Context::new())
}

/// What a call came back with: its messages, its status, and its answer's first headers.
struct Got {
    msgs: Vec<Vec<u8>>,
    code: u8,
    why: String,
    head: http::HeaderMap,
}

impl Got {
    fn read<M: ::prost::Message + Default>(&self) -> Vec<M> {
        self.msgs.iter().map(|m| M::decode(m.as_slice()).unwrap()).collect()
    }

    fn one<M: ::prost::Message + Default>(&self) -> M {
        assert_eq!((self.code, self.msgs.len()), (0, 1), "{}", self.why);
        self.read().remove(0)
    }
}

type Sender2 = h2::client::SendRequest<Buf>;

async fn connect(to: SocketAddr) -> Sender2 {
    let sock = tokio::net::TcpStream::connect(to).await.unwrap();
    let (send, conn) = h2::client::handshake(sock).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });
    send
}

fn request(to: SocketAddr, path: &str, headers: &[(&str, &str)]) -> http::Request<()> {
    let mut r = http::Request::builder().method("POST").uri(format!("http://{to}/{path}")).header("te", "trailers");
    if !headers.iter().any(|h| h.0 == "content-type") {
        r = r.header("content-type", "application/grpc");
    }
    for (k, x) in headers {
        r = r.header(*k, *x);
    }
    r.body(()).unwrap()
}

/// One call on a connection, its bytes as they are given.
async fn raw(c: &mut Sender2, to: SocketAddr, path: &str, headers: &[(&str, &str)], body: Buf) -> Got {
    std::future::poll_fn(|cx| c.poll_ready(cx)).await.unwrap();
    let (answer, mut out) = c.send_request(request(to, path, headers), false).unwrap();
    // (a call refused before its message is read may be over before it is sent)
    let _ = out.send_data(body, true);
    let (head, mut body) = answer.await.unwrap().into_parts();
    let mut all = Vec::new();
    while let Some(b) = body.data().await {
        let b = b.unwrap();
        body.flow_control().release_capacity(b.len()).unwrap();
        all.extend_from_slice(&b);
    }
    let end = body.trailers().await.unwrap().unwrap_or_else(|| head.headers.clone());
    let say = |k: &str| end.get(k).map(|x| x.to_str().unwrap().to_string());
    let mut msgs = Vec::new();
    while all.len() >= 5 {
        let n = u32::from_be_bytes([all[1], all[2], all[3], all[4]]) as usize;
        msgs.push(all[5..5 + n].to_vec());
        all.drain(..5 + n);
    }
    assert!(all.is_empty(), "a message cut short");
    Got { msgs, code: say("grpc-status").and_then(|c| c.parse().ok()).unwrap_or(255), why: say("grpc-message").unwrap_or_default(), head: head.headers }
}

async fn ask(to: SocketAddr, path: &str, m: &impl ::prost::Message) -> Got {
    raw(&mut connect(to).await, to, path, &[], framed(m)).await
}

fn run_it<T>(f: impl std::future::Future<Output = T>) -> T {
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap().block_on(f)
}

fn prompt(ids: &[u32]) -> Option<v::Prompt> {
    Some(v::Prompt::TokenIds(TokenIds { ids: ids.to_vec() }))
}

fn u32s(x: &Value) -> Vec<u32> {
    x.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

/// The vLLM service's reply is the completion of the same ids over HTTP, token for token, whole and streamed: the prompt's own count and ids first, each message's lists as long as its
/// tokens, the reply's end with its last message, and the end's reason with what ended it.
#[test]
fn vllms_generate_answers_as_the_completion_of_the_same_ids_does() {
    let f = fake();
    let ids = [5, 6, 7, 8];
    let (code, b) = http_call(f.http, "/v1/completions", r#"{"prompt":[5,6,7,8],"max_tokens":6,"temperature":0,"return_token_ids":true,"logprobs":2}"#);
    assert_eq!(code, 200, "{b}");
    let c = json::parse(&b).unwrap();
    let (want, text) = (u32s(at(&c, &["choices", "0", "token_ids"])), at(&c, &["choices", "0", "text"]).as_str().unwrap().to_string());
    assert_eq!(want.len(), 6);
    let m = v::GenerateRequest {
        request_id: "r-1".into(),
        prompt: prompt(&ids),
        temperature: Some(0.0),
        stopping: Some(v::StoppingCriteria { max_new_tokens: 6, ..Default::default() }),
        response: Some(v::ResponseOptions {
            prompt_token_ids: true,
            output_token_ids: true,
            output_logprobs: true,
            output_candidates: Some(v::CandidateTokens { select: Some(v::Select::TopN(2)) }),
            ..Default::default()
        }),
        ..Default::default()
    };
    run_it(async {
        for path in ["vllm.Inference/Generate", "vllm.Inference/GenerateStream"] {
            let got = ask(f.grpc, path, &m).await;
            assert_eq!(got.code, 0, "{path}: {}", got.why);
            assert_eq!(got.head["content-type"], "application/grpc");
            let all: Vec<v::GenerateResponse> = got.read();
            assert_eq!(all.len() > 1, path.ends_with("Stream"), "{path}: {} messages", all.len());
            let p = all[0].prompt_info.as_ref().unwrap();
            assert_eq!((p.num_prompt_tokens, p.token_ids.as_slice()), (4, ids.as_slice()));
            assert!(all[1..].iter().all(|m| m.prompt_info.is_none()));
            let (mut out, mut said) = (Vec::new(), String::new());
            for (i, m) in all.iter().enumerate() {
                let o = m.outputs.as_ref().unwrap();
                let n = o.num_tokens as usize;
                assert_eq!((o.token_ids.len(), o.logprobs.len(), o.ranks.len(), o.candidate_tokens.len()), (n, n, n, n), "{path}: {o:?}");
                for (k, t) in o.token_ids.iter().enumerate() {
                    let l = &o.candidate_tokens[k].tokens;
                    // (the likeliest is drawn at temperature 0)
                    assert_eq!((l.len(), l[0].id, l[0].rank, l[1].rank, o.ranks[k]), (2, *t, 1, 2, 1), "{path}: {o:?}");
                    assert_eq!(l[0].logprob, o.logprobs[k]);
                }
                out.extend_from_slice(&o.token_ids);
                said.push_str(&o.text);
                assert_eq!(o.finish_info.is_some(), i + 1 == all.len(), "{path}: the end is with the last message alone");
            }
            assert_eq!((&out, &said), (&want, &text), "{path}");
            let end = all.last().unwrap().outputs.as_ref().unwrap().finish_info.clone().unwrap();
            assert_eq!((end.num_output_tokens, end.finish_reason, end.stop_reason), (6, v::LENGTH, None), "{path}");
        }
        // (nothing asked of the reply but its text: no ids and no scores are said, and the tokens are counted all the same)
        let got = ask(f.grpc, "vllm.Inference/Generate", &v::GenerateRequest { response: None, ..m.clone() }).await;
        let r: v::GenerateResponse = got.one();
        let o = r.outputs.unwrap();
        assert_eq!((o.num_tokens, o.token_ids.len(), o.logprobs.len(), o.text.as_str()), (6, 0, 0, text.as_str()));
        assert_eq!(r.prompt_info.unwrap(), v::PromptInfo { num_prompt_tokens: 4, ..Default::default() });
        // a stop token of the request's own ends the reply, and is said
        let stop = v::StoppingCriteria { max_new_tokens: 6, stop_token_ids: vec![want[2]], ..Default::default() };
        let got = ask(f.grpc, "vllm.Inference/GenerateStream", &v::GenerateRequest { stopping: Some(stop), ..m.clone() }).await;
        let end = got.read::<v::GenerateResponse>().last().unwrap().outputs.clone().unwrap().finish_info.unwrap();
        assert_eq!((end.finish_reason, end.stop_reason), (v::STOP, Some(v::StopReason::StopTokenId(want[2]))));
        // several sequences: each its own index and end, whole counts
        let sampling = Some(v::RandomSampling { num_sequences: 3, ..Default::default() });
        let several = v::GenerateRequest { sampling, temperature: Some(1.0), ..m.clone() };
        let all: Vec<v::GenerateResponse> = ask(f.grpc, "vllm.Inference/GenerateStream", &several).await.read();
        for i in 0..3 {
            let of: Vec<_> = all.iter().filter_map(|m| m.outputs.as_ref()).filter(|o| o.index == i).collect();
            assert_eq!(of.iter().map(|o| o.num_tokens).sum::<u32>(), 6, "sequence {i}");
            assert_eq!(of.iter().filter(|o| o.finish_info.is_some()).count(), 1, "sequence {i}");
        }
        let got = ask(f.grpc, "vllm.Inference/Generate", &several).await;
        assert!(got.code == code::INVALID_ARGUMENT && got.why.contains("GenerateStream"), "{} {}", got.code, got.why);
    });
}

/// A prompt's scores: a list for each of its tokens, the first with none, the token's own beside the likeliest, as the HTTP API lists them.
#[test]
fn a_prompts_scores_are_a_list_for_each_of_its_tokens() {
    let f = fake();
    let m = v::GenerateRequest {
        prompt: prompt(&[5, 6, 7, 8]),
        temperature: Some(0.0),
        stopping: Some(v::StoppingCriteria { max_new_tokens: 2, ..Default::default() }),
        response: Some(v::ResponseOptions {
            prompt_logprobs: true,
            prompt_candidates: Some(v::CandidateTokens { select: Some(v::Select::TopN(3)) }),
            output_token_ids: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (code, b) = http_call(f.http, "/v1/completions", r#"{"prompt":[5,6,7,8],"max_tokens":2,"temperature":0,"prompt_logprobs":3}"#);
    assert_eq!(code, 200, "{b}");
    let c = json::parse(&b).unwrap();
    run_it(async {
        let got = ask(f.grpc, "vllm.Inference/GenerateStream", &m).await;
        assert_eq!(got.code, 0, "{}", got.why);
        let p = got.read::<v::GenerateResponse>()[0].prompt_info.clone().unwrap();
        assert_eq!((p.num_prompt_tokens, p.logprobs.len(), p.ranks.len(), p.candidate_tokens.len()), (4, 4, 4, 4));
        assert_eq!((p.logprobs[0], p.ranks[0], p.candidate_tokens[0].tokens.len()), (0.0, 0, 0));
        for (i, id) in [(1usize, 6u32), (2, 7), (3, 8)] {
            let own = at(&c, &["choices", "0", "prompt_logprobs", &i.to_string()]).get(&id.to_string()).unwrap();
            let Value::Number(x) = at(own, &["logprob"]) else { panic!("{own:?}") };
            assert_eq!(p.logprobs[i], x.parse::<f32>().unwrap());
            assert_eq!(u64::from(p.ranks[i]), at(own, &["rank"]).as_u64().unwrap());
            let ranks: Vec<u32> = p.candidate_tokens[i].tokens.iter().map(|t| t.rank).collect();
            assert_eq!(ranks, [1, 2, 3], "place {i}");
        }
    });
}

/// What a request asks that is not served, or is no request, is refused in words with the code a client reads, and never passed over.
#[test]
fn what_is_not_served_is_refused_in_words() {
    let f = fake();
    let ok =
        v::GenerateRequest { prompt: prompt(&[5, 6]), stopping: Some(v::StoppingCriteria { max_new_tokens: 1, ..Default::default() }), ..Default::default() };
    let kv = |kv: v::KvCacheParameters| v::GenerateRequest { kv: Some(kv), ..ok.clone() };
    let one = crate::server::grpc::pb::Struct { fields: [("do_remote_decode".to_string(), pb::Seen {})].into() };
    let form = |f: v::Form| {
        let decoding = v::DecodingParameters { structured_output: Some(v::StructuredOutput { kind: Some(f) }), ..Default::default() };
        v::GenerateRequest { decoding: Some(decoding), ..ok.clone() }
    };
    let scored = |r: v::ResponseOptions| v::GenerateRequest { response: Some(r), ..ok.clone() };
    let named = Some(v::CandidateTokens { select: Some(v::Select::TokenIds(TokenIds { ids: vec![3] })) });
    let cases: Vec<(v::GenerateRequest, u8, &str)> = vec![
        (v::GenerateRequest { prompt: None, ..ok.clone() }, code::INVALID_ARGUMENT, "a prompt is needed"),
        (v::GenerateRequest { prompt: prompt(&[]), ..ok.clone() }, code::INVALID_ARGUMENT, "at least one token"),
        (v::GenerateRequest { prompt: prompt(&[1 << 30]), ..ok.clone() }, code::INVALID_ARGUMENT, "vocab"),
        (v::GenerateRequest { model: "another".into(), ..ok.clone() }, code::NOT_FOUND, "another"),
        (v::GenerateRequest { lora_name: "l".into(), ..ok.clone() }, code::NOT_FOUND, "adapter"),
        (v::GenerateRequest { media: vec![pb::Seen {}], ..ok.clone() }, code::UNIMPLEMENTED, "media"),
        (v::GenerateRequest { watermarking: Some(true), ..ok.clone() }, code::UNIMPLEMENTED, "watermark"),
        (v::GenerateRequest { temperature: Some(f32::NAN), ..ok.clone() }, code::INVALID_ARGUMENT, "temperature must be a finite number"),
        (v::GenerateRequest { temperature: Some(-1.0), ..ok.clone() }, code::INVALID_ARGUMENT, "temperature"),
        (v::GenerateRequest { request_id: "a b".into(), ..ok.clone() }, code::INVALID_ARGUMENT, "request_id"),
        (kv(v::KvCacheParameters { bypass_prefix_cache: true, ..Default::default() }), code::UNIMPLEMENTED, "bypass_prefix_cache"),
        (kv(v::KvCacheParameters { kv_transfer_params: Some(one), ..Default::default() }), code::UNIMPLEMENTED, "kv_transfer_params"),
        (form(v::Form::Json("{".into())), code::INVALID_ARGUMENT, "not JSON"),
        (scored(v::ResponseOptions { prompt_logprobs: true, prompt_candidates: named, ..Default::default() }), code::UNIMPLEMENTED, "prompt_candidates"),
    ];
    run_it(async {
        let mut c = connect(f.grpc).await;
        for (m, want, word) in cases {
            for path in ["vllm.Inference/Generate", "vllm.Inference/GenerateStream"] {
                let got = raw(&mut c, f.grpc, path, &[], framed(&m)).await;
                assert!(got.code == want && got.why.contains(word) && got.msgs.is_empty(), "{m:?}: {} {}", got.code, got.why);
            }
        }
        // (what changes nothing here is served: no transfer named, no watermark, the server's own rank)
        for m in [kv(v::KvCacheParameters { kv_transfer_params: Some(Default::default()), ..Default::default() }), form(v::Form::JsonObject(false))] {
            assert_eq!(raw(&mut c, f.grpc, "vllm.Inference/Generate", &[("x-data-parallel-rank", "0")], framed(&m)).await.code, 0, "{m:?}");
        }
        let got = raw(&mut c, f.grpc, "vllm.Inference/Generate", &[("x-data-parallel-rank", "1")], framed(&ok)).await;
        assert!(got.code == code::INVALID_ARGUMENT && got.why.contains("one rank"), "{}", got.why);
        // the wire: no such method or service, a compressed message, two messages, one cut short, one that is not the method's
        let two = [framed(&ok), framed(&ok)].concat();
        let mut squeezed = framed(&ok).to_vec();
        squeezed[0] = 1;
        for (path, body, want, word) in [
            ("vllm.Inference/Nothing", framed(&ok).to_vec(), code::UNIMPLEMENTED, "Nothing"),
            ("some.Service/Method", framed(&ok).to_vec(), code::UNIMPLEMENTED, "no service some.Service"),
            ("vllm.Render/RenderChat", framed(&ok).to_vec(), code::UNIMPLEMENTED, "/v1/chat/completions/render"),
            ("vllm.Inference/Generate", squeezed, code::UNIMPLEMENTED, "compressed"),
            ("vllm.Inference/Generate", two, code::INVALID_ARGUMENT, "more than one message"),
            ("vllm.Inference/Generate", vec![0, 0, 0, 0, 9, 1], code::INVALID_ARGUMENT, "ended before its message did"),
            ("vllm.Inference/Generate", vec![0, 0, 0, 0, 2, 0x18, 0x01], code::INVALID_ARGUMENT, "not one of this method's"),
        ] {
            let got = raw(&mut c, f.grpc, path, &[], Buf::from(body)).await;
            assert!(got.code == want && got.why.contains(word), "{path}: {} {}", got.code, got.why);
        }
        // (a browser's or a proxy's plain request is no gRPC: HTTP's own answer, and nothing run)
        let got = raw(&mut c, f.grpc, "vllm.Inference/Generate", &[("content-type", "application/json")], framed(&ok)).await;
        assert_eq!((got.code, got.msgs.len()), (255, 0));
    });
}

/// The server's key guards every method but the health checks, and a server of this computer alone takes no other host's name and no page's origin: the rules of the HTTP API.
#[test]
fn the_key_and_the_host_are_checked_as_over_http() {
    let f = served(Fake::new(64, 32), Some("k"), true, crate::runtime::context::Context::new());
    run_it(async {
        let mut c = connect(f.grpc).await;
        let none = framed(&pb::Seen {});
        let methods = [
            "vllm.Inference/Generate",
            "vllm.Inference/GenerateStream",
            "vllm.Control/GetServerInfo",
            "vllm.Control/GetModelInfo",
            "vllm.Control/Abort",
            "vllm.Control/GetKvEventSources",
            "vllm.Control/ListLoras",
            "vllm.grpc.engine.VllmEngine/Generate",
            "vllm.grpc.engine.VllmEngine/Embed",
            "vllm.grpc.engine.VllmEngine/Abort",
            "vllm.grpc.engine.VllmEngine/GetModelInfo",
            "vllm.grpc.engine.VllmEngine/GetServerInfo",
            "vllm.grpc.engine.VllmEngine/GetLoads",
            "vllm.grpc.engine.VllmEngine/GetTokenizer",
            "vllm.grpc.engine.VllmEngine/SubscribeKvEvents",
        ];
        for m in methods {
            for h in [&[][..], &[("authorization", "Bearer x")][..]] {
                let got = raw(&mut c, f.grpc, m, h, none.clone()).await;
                assert_eq!((got.code, got.msgs.len()), (code::UNAUTHENTICATED, 0), "{m} {h:?}: {}", got.why);
            }
        }
        assert_eq!(raw(&mut c, f.grpc, "vllm.Control/GetServerInfo", &[("authorization", "Bearer k")], none.clone()).await.code, 0);
        for m in ["grpc.health.v1.Health/Check", "vllm.grpc.engine.VllmEngine/HealthCheck"] {
            assert_eq!(raw(&mut c, f.grpc, m, &[], none.clone()).await.code, 0, "{m}");
        }
        for h in [&[("authorization", "Bearer k"), ("origin", "http://evil.example")][..]] {
            let got = raw(&mut c, f.grpc, "vllm.Control/GetServerInfo", h, none.clone()).await;
            assert_eq!(got.code, code::PERMISSION_DENIED, "{h:?}: {}", got.why);
        }
        // (a page whose name was pointed at this computer: its Host is not this computer's)
        std::future::poll_fn(|cx| c.poll_ready(cx)).await.unwrap();
        let r = http::Request::builder().method("POST").uri("http://evil.example/vllm.Control/GetServerInfo").header("content-type", "application/grpc");
        let (answer, mut out) = c.send_request(r.header("authorization", "Bearer k").body(()).unwrap(), false).unwrap();
        let _ = out.send_data(none, true);
        let head = answer.await.unwrap();
        assert_eq!(head.headers().get("grpc-status").unwrap(), "7", "{head:?}");
    });
}

/// gRPC's own health service, as a router's probe asks it: SERVING once the model is served, NOT_SERVING at the drain, which a watcher is told as it happens; `liveness` stays.
#[test]
fn the_health_service_says_the_drain() {
    let f = fake();
    run_it(async {
        let check = |s: &str| health::Request { service: s.to_string() };
        for s in ["", "vllm.Inference", "vllm.Control", "vllm.grpc.engine.VllmEngine", "liveness"] {
            assert_eq!(ask(f.grpc, "grpc.health.v1.Health/Check", &check(s)).await.one::<health::Response>().status, health::SERVING, "{s}");
        }
        let got = ask(f.grpc, "grpc.health.v1.Health/Check", &check("some.Other")).await;
        assert_eq!(got.code, code::NOT_FOUND, "{}", got.why);
        let to = f.grpc;
        let watch = tokio::spawn(async move { ask(to, "grpc.health.v1.Health/Watch", &health::Request::default()).await });
        tokio::time::sleep(Duration::from_millis(300)).await;
        f.life.begin_drain();
        let got = timeout(Duration::from_secs(10), watch).await.expect("the watch ends with the drain").unwrap();
        let said: Vec<i32> = got.read::<health::Response>().iter().map(|r| r.status).collect();
        assert_eq!(said, [health::SERVING, health::NOT_SERVING], "{} {}", got.code, got.why);
    });
}

/// Watches of the health need no key, so they hold nothing: a connection has a few, and one that has nothing else is closed where the listener needs its place.
#[test]
fn a_connection_that_only_watches_gives_way() {
    let f = served(Fake::new(64, 32), Some("k"), true, crate::runtime::context::Context::new());
    run_it(async {
        let mut c = connect(f.grpc).await;
        let mut open = Vec::new();
        for i in 0..WATCHES + 2 {
            std::future::poll_fn(|cx| c.poll_ready(cx)).await.unwrap();
            let (answer, mut out) = c.send_request(request(f.grpc, "grpc.health.v1.Health/Watch", &[]), false).unwrap();
            let _ = out.send_data(framed(&health::Request::default()), true);
            let head = answer.await.unwrap();
            let refused = head.headers().get("grpc-status").map(|s| s.to_str().unwrap().to_string());
            assert_eq!(refused.as_deref(), (i >= WATCHES).then_some("8"), "watch {i}");
            open.push((head, out));
        }
        assert_eq!(asked_of("/grpc.health.v1.Health/Watch"), WATCH);
        assert_eq!(
            asked_of("//grpc.health.v1.Health/Watch"),
            ("", "grpc.health.v1.Health/Watch"),
            "no other form of the path is a watch, nor is answered as one"
        );
        let of = Arc::new(Open::default());
        let watch = OpenCall::new(&of, true).unwrap();
        assert_eq!((of.calls.load(Ordering::SeqCst), of.watches.load(Ordering::SeqCst)), (0, 1), "a watch is no work");
        let work = OpenCall::new(&of, false).unwrap();
        assert_eq!(of.calls.load(Ordering::SeqCst), 1);
        drop((watch, work));
        assert_eq!((of.calls.load(Ordering::SeqCst), of.watches.load(Ordering::SeqCst)), (0, 0));
    });
}

/// What `Control` says of the server, and what it refuses to do to it.
#[test]
fn control_says_what_is_served_and_changes_nothing() {
    let rt = crate::runtime::context::Context::with_kv_events();
    let _ =
        rt.kv_published.set(crate::kv_events::Published { endpoint: "tcp://*:5557".into(), topic: "kv@p@fake".into(), replay: Some("tcp://*:5558".into()) });
    let f = served(Fake::new(64, 32), None, true, rt);
    run_it(async {
        let get = |m: &'static str| {
            let to = f.grpc;
            async move { ask(to, &format!("vllm.Control/{m}"), &pb::Seen {}).await }
        };
        let i: v::ServerInfo = get("GetServerInfo").await.one();
        assert_eq!((i.api_version.as_str(), i.max_model_len, i.kv_block_size, i.proto_version.as_str()), ("vllm", 1024, 16, PROTO_TOLD));
        assert!(i.engine_version.starts_with("glyd-") && !i.instance_id.is_empty(), "{i:?}");
        assert_eq!(i.parallelism.unwrap().data_parallel_size, 1);
        let m: v::ModelInfo = get("GetModelInfo").await.one();
        assert_eq!((m.model_id.as_str(), m.served_model_name.as_str(), m.supports_token_ids_input, m.supports_multimodal), ("fake", "fake", true, false));
        let k: v::KvEventSources = get("GetKvEventSources").await.one();
        assert_eq!((k.sources.len(), k.sources[0].endpoint.as_str(), k.sources[0].replay_endpoint.as_str()), (1, "tcp://*:5557", "tcp://*:5558"));
        assert!(!get("IsPaused").await.one::<v::Whether>().it_is && !get("IsSleeping").await.one::<v::Whether>().it_is);
        assert!(get("ListLoras").await.one::<v::Loras>().adapters.is_empty());
        for m in ["LoadLora", "UnloadLora", "Sleep", "WakeUp", "Shutdown", "PauseGeneration", "ResumeGeneration"] {
            let got = get(m).await;
            assert!(got.code == code::PERMISSION_DENIED && got.msgs.is_empty(), "{m}: {} {}", got.code, got.why);
        }
        for m in ["UpdateWeights", "Nothing"] {
            assert_eq!(get(m).await.code, code::UNIMPLEMENTED, "{m}");
        }
        assert_eq!(f.rt.rest.now().level, 0);
    });
}

const PROTO_TOLD: &str = "0.6.0";

/// A slow model's request, its tokens far enough apart that something else can happen between two.
fn slow() -> Served {
    let mut m = Fake::new(64, 32);
    m.decode_delay = Duration::from_millis(40);
    served(m, None, true, crate::runtime::context::Context::new())
}

fn long(id: &str) -> v::GenerateRequest {
    v::GenerateRequest {
        request_id: id.into(),
        prompt: prompt(&[5, 6, 7]),
        temperature: Some(0.0),
        stopping: Some(v::StoppingCriteria { max_new_tokens: 400, ignore_eos: true, ..Default::default() }),
        ..Default::default()
    }
}

async fn running(f: &Served, want: u64) -> bool {
    for _ in 0..200 {
        if f.rt.sched[5].load(Ordering::Relaxed) + f.rt.sched[6].load(Ordering::Relaxed) == want {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    false
}

/// A request ends at the engine when it is aborted by its name, when its client resets its stream, when its connection goes, and when its own deadline passes.
#[test]
fn a_request_ends_with_its_client_its_deadline_or_an_abort() {
    let f = slow();
    run_it(async {
        // aborted by name, from another connection
        let to = f.grpc;
        let one = tokio::spawn(async move { ask(to, "vllm.Inference/GenerateStream", &long("mine")).await });
        assert!(running(&f, 1).await, "the request runs");
        assert_eq!(ask(f.grpc, "vllm.Control/Abort", &v::AbortRequest { request_ids: vec!["another".into(), "mine".into()] }).await.code, 0);
        let got = timeout(Duration::from_secs(10), one).await.expect("the reply ends").unwrap();
        let end = got.read::<v::GenerateResponse>().last().unwrap().outputs.clone().unwrap().finish_info.unwrap();
        assert_eq!((got.code, end.finish_reason), (0, v::ABORTED), "{}", got.why);
        assert!(end.num_output_tokens < 400);
        assert!(running(&f, 0).await, "nothing runs on");
        // its stream reset, its connection still open
        let mut c = connect(f.grpc).await;
        let (answer, mut out) = c.send_request(request(f.grpc, "vllm.Inference/GenerateStream", &[]), false).unwrap();
        out.send_data(framed(&long("reset")), true).unwrap();
        let head = answer.await.unwrap();
        assert!(running(&f, 1).await);
        out.send_reset(Reason::CANCEL);
        drop(head);
        assert!(running(&f, 0).await, "a reset stream's request ends");
        assert_eq!(raw(&mut c, f.grpc, "grpc.health.v1.Health/Check", &[], framed(&health::Request::default())).await.code, 0, "the connection goes on");
        // its own deadline
        let got = raw(&mut c, f.grpc, "vllm.Inference/GenerateStream", &[("grpc-timeout", "300m")], framed(&long("late"))).await;
        assert_eq!(got.code, code::DEADLINE_EXCEEDED, "{}", got.why);
        assert!(running(&f, 0).await, "a late request ends");
    });
    // its connection gone with the runtime that held it
    run_it(async {
        let mut c = connect(f.grpc).await;
        let (answer, mut out) = c.send_request(request(f.grpc, "vllm.Inference/Generate", &[]), false).unwrap();
        out.send_data(framed(&long("gone")), true).unwrap();
        assert!(running(&f, 1).await);
        drop(answer);
    });
    run_it(async { assert!(running(&f, 0).await, "a gone client's request ends") });
}

/// A quiet connection is kept while its client answers (HTTP/2's PING), past the time an HTTP connection is kept; one whose client is gone without a word is let go.
#[test]
fn a_quiet_connection_is_kept_while_its_client_answers() {
    let f = fake();
    run_it(async {
        let mut c = connect(f.grpc).await;
        let ok = framed(&health::Request::default());
        assert_eq!(raw(&mut c, f.grpc, "grpc.health.v1.Health/Check", &[], ok.clone()).await.code, 0);
        // (the test's listeners keep a quiet HTTP connection 300 ms)
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(raw(&mut c, f.grpc, "grpc.health.v1.Health/Check", &[], ok).await.code, 0);
    });
}

fn tokenized(ids: &[u32]) -> Option<s::Input> {
    Some(s::Input::Tokenized(s::Tokenized { original_text: String::new(), input_ids: ids.to_vec() }))
}

/// SMG's service: the same reply as the completion's, a chunk a delta and a last message that ends the choice, or the whole in one; the likeliest of each place alone in its lists, as the
/// answer's head says.
#[test]
fn smgs_generate_answers_as_the_completion_of_the_same_ids_does() {
    let f = fake();
    let (_, b) = http_call(f.http, "/v1/completions", r#"{"prompt":[5,6,7,8],"max_tokens":6,"temperature":0,"return_token_ids":true}"#);
    let want = u32s(at(&json::parse(&b).unwrap(), &["choices", "0", "token_ids"]));
    let p = s::SamplingParams { temperature: Some(0.0), max_tokens: Some(6), logprobs: Some(2), skip_special_tokens: true, ..Default::default() };
    let m = s::GenerateRequest { request_id: "g1".into(), input: tokenized(&[5, 6, 7, 8]), sampling_params: Some(p.clone()), ..Default::default() };
    run_it(async {
        let path = "vllm.grpc.engine.VllmEngine/Generate";
        let got = ask(f.grpc, path, &m).await;
        assert_eq!(got.head["smg-vllm-ranked-logprobs"], "1");
        let Some(s::Response::Complete(c)) = got.one::<s::GenerateResponse>().response else { panic!("no complete") };
        assert_eq!((c.output_ids.clone(), c.finish_reason.as_str(), c.prompt_tokens, c.completion_tokens, c.index), (want.clone(), "length", 4, 6, 0));
        let l = c.output_logprobs.unwrap();
        assert_eq!((l.token_ids, l.token_logprobs.len(), l.top_logprobs.len()), (want.clone(), 6, 6));
        assert!(l.top_logprobs.iter().all(|t| t.token_ids.len() == 2 && t.values[0] >= t.values[1]));
        // streamed: the deltas are the reply, and the end repeats its last
        let all: Vec<s::GenerateResponse> = ask(f.grpc, path, &s::GenerateRequest { stream: true, ..m.clone() }).await.read();
        let (mut out, mut ends) = (Vec::new(), 0);
        for r in &all {
            match r.response.as_ref().unwrap() {
                s::Response::Chunk(c) => {
                    assert_eq!((c.completion_tokens as usize, c.prompt_tokens), (c.token_ids.len(), 4));
                    out.extend_from_slice(&c.token_ids);
                }
                s::Response::Complete(c) => {
                    ends += 1;
                    assert!(out.ends_with(&c.output_ids) && c.finish_reason == "length", "{c:?}");
                }
            }
        }
        assert_eq!((out, ends), (want.clone(), 1));
        // no bound of its tokens: to the context's end, not a completion's sixteen
        let open = s::SamplingParams { max_tokens: None, ignore_eos: true, ..p.clone() };
        let Some(s::Response::Complete(c)) =
            ask(f.grpc, path, &s::GenerateRequest { sampling_params: Some(open), ..m.clone() }).await.one::<s::GenerateResponse>().response
        else {
            panic!("no complete")
        };
        assert!(c.completion_tokens > 900 && c.finish_reason == "length", "{} {}", c.completion_tokens, c.finish_reason);
        // a stop token is said, a prompt's scores are a place each, and media are refused
        let stop = s::SamplingParams { stop_token_ids: vec![want[1]], prompt_logprobs: Some(2), ..p.clone() };
        let r = ask(f.grpc, path, &s::GenerateRequest { sampling_params: Some(stop), stream: true, ..m.clone() }).await;
        let last = r.read::<s::GenerateResponse>().pop().unwrap_or_else(|| panic!("{}", r.why));
        let Some(s::Response::Complete(c)) = last.response else { panic!("no complete") };
        assert_eq!((c.finish_reason.as_str(), c.matched_stop), ("stop", Some(s::Matched::TokenId(want[1]))));
        let i = c.input_logprobs.unwrap();
        assert_eq!((i.token_ids, i.token_logprobs.len(), i.token_logprobs[0].value, i.top_logprobs[1].token_ids.len()), (vec![5, 6, 7, 8], 4, None, 2));
        let got = ask(f.grpc, path, &s::GenerateRequest { mm_inputs: Some(pb::Seen {}), ..m.clone() }).await;
        assert!(got.code == code::UNIMPLEMENTED && got.why.contains("media"), "{}", got.why);
    });
}

/// What SMG asks a worker before it sends it anything: its health, its model, its load, and the tokenizer's files as an archive whose sum it checks.
#[test]
fn smg_is_told_the_model_the_load_and_the_tokenizer() {
    let dir = std::env::temp_dir().join(format!("glyd-grpc-tokenizer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = r#"{"model_type":"toy","architectures":["ToyForCausalLM"],"vocab_size":2048,"eos_token_id":[2,3],"bos_token_id":1}"#;
    let big: String = (0..40_000).map(|i| format!("{:x} ", i * 7919)).collect();
    for (n, text) in
        [("tokenizer.json", big.as_str()), ("config.json", config), ("chat_template.jinja", "{{ messages }}"), ("model.safetensors", "the weights")]
    {
        std::fs::write(dir.join(n), text).unwrap();
    }
    let rt = crate::runtime::context::Context::with_kv_events();
    rt.rest.dir.set(dir.clone());
    let about = vec![("model", tools::obj(vec![("id", Value::from("fake")), ("repo", Value::from("org/toy"))]))];
    let _ = rt.info.set(Info { about, gpu: None, held: None, concurrency: 4, window: 1024, refused: &[], started: crate::monitor::clock() });
    let f = served(Fake::new(64, 32), None, true, rt);
    run_it(async {
        let get = |m: &'static str| {
            let to = f.grpc;
            async move { ask(to, &format!("vllm.grpc.engine.VllmEngine/{m}"), &pb::Seen {}).await }
        };
        assert!(get("HealthCheck").await.one::<s::HealthResponse>().healthy);
        let m: s::ModelInfo = get("GetModelInfo").await.one();
        assert_eq!((m.served_model_name.as_str(), m.model_type.as_str(), m.max_context_length, m.vocab_size), ("fake", "toy", 1024, 2048));
        assert_eq!(m.model_path, "org/toy");
        assert_eq!((m.eos_token_ids.as_slice(), m.bos_token_id, m.is_generation, m.tokenizer_path.as_str()), (&[2, 3][..], 1, true, ""));
        assert!(json::parse(&m.default_sampling_params_json).unwrap().get("temperature").is_some(), "{}", m.default_sampling_params_json);
        let i: s::ServerInfo = get("GetServerInfo").await.one();
        assert_eq!((i.block_size, i.data_parallel_size, i.active_requests, i.is_paused), (16, 1, 0, false));
        let l: s::Loads = get("GetLoads").await.one();
        assert_eq!((l.dp_rank_count, l.loads.len(), l.loads[0].num_total_reqs), (1, 1, 0));
        let got = get("GetTokenizer").await;
        assert_eq!(got.code, 0, "{}", got.why);
        let parts: Vec<s::TokenizerChunk> = got.read();
        assert!(parts.len() > 1 && parts[..parts.len() - 1].iter().all(|p| p.sha256.is_empty()), "{} parts", parts.len());
        let zip: Vec<u8> = parts.iter().flat_map(|p| p.data.clone()).collect();
        assert_eq!(parts.last().unwrap().sha256, crate::hb_pack::hex(&<sha2::Sha256 as sha2::Digest>::digest(&zip)));
        let files = unzip(&zip);
        let names: Vec<&str> = files.iter().map(|f| f.0.as_str()).collect();
        assert_eq!(names, ["chat_template.jinja", "config.json", "tokenizer.json"], "the weights are not among them");
        assert!(files[2].1 == big.as_bytes() && files[1].1 == config.as_bytes());
        let of = ask(f.grpc, "vllm.Control/GetModelInfo", &pb::Seen {}).await.one::<v::ModelInfo>();
        assert_eq!((of.model_id.as_str(), of.served_model_name.as_str()), ("org/toy", "fake"), "its tokenizer is read from its repository");
        for m in ["FlushCache", "StartProfile", "Nothing"] {
            assert_eq!(get(m).await.code, code::UNIMPLEMENTED, "{m}");
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}

/// The files of an archive as its directory lists them, each against its sum.
fn unzip(z: &[u8]) -> Vec<(String, Vec<u8>)> {
    let u16_at = |i: usize| usize::from(u16::from_le_bytes([z[i], z[i + 1]]));
    let u32_at = |i: usize| u32::from_le_bytes([z[i], z[i + 1], z[i + 2], z[i + 3]]) as usize;
    let end = z.len() - 22;
    assert_eq!(&z[end..end + 4], b"PK\x05\x06");
    let (n, mut at) = (u16_at(end + 10), u32_at(end + 16));
    let mut out = Vec::new();
    for _ in 0..n {
        assert_eq!(&z[at..at + 4], b"PK\x01\x02");
        let (sum, packed, whole, name, file) = (u32_at(at + 16), u32_at(at + 20), u32_at(at + 24), u16_at(at + 28), u32_at(at + 42));
        assert_eq!(&z[file..file + 4], b"PK\x03\x04");
        assert_eq!((u32_at(file + 14), u32_at(file + 18), u32_at(file + 22), u16_at(file + 26)), (sum, packed, whole, name));
        let from = file + 30 + name;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut flate2::read::DeflateDecoder::new(&z[from..from + packed]), &mut bytes).unwrap();
        let mut crc = flate2::Crc::new();
        crc.update(&bytes);
        assert_eq!((crc.sum() as usize, bytes.len()), (sum, whole));
        out.push((String::from_utf8(z[at + 46..at + 46 + name].to_vec()).unwrap(), bytes));
        at += 46 + name;
    }
    assert_eq!(at, end);
    out
}

/// The cache's events as SMG subscribes to them: what the log holds from the start, each block with its tokens, then what comes; refused where they are off.
#[test]
fn smg_is_told_the_caches_events_as_they_come() {
    use crate::kv_events::{Event, Medium};
    let f = served(Fake::new(64, 32), None, true, crate::runtime::context::Context::with_kv_events());
    let log = f.rt.kv_events.as_ref().unwrap();
    let off = fake();
    log.push(vec![Event::Stored { blocks: vec![7, 8], parent: None, tokens: (0..32).collect(), medium: Medium::Gpu }]);
    run_it(async {
        let mut c = connect(f.grpc).await;
        let (answer, mut out) = c.send_request(request(f.grpc, "vllm.grpc.engine.VllmEngine/SubscribeKvEvents", &[]), false).unwrap();
        out.send_data(framed(&s::SubscribeRequest::default()), true).unwrap();
        let mut body = answer.await.unwrap().into_body();
        let mut all = Vec::new();
        let mut next = async |all: &mut Vec<u8>| loop {
            if all.len() >= 5 {
                let n = u32::from_be_bytes([all[1], all[2], all[3], all[4]]) as usize;
                if all.len() >= n + 5 {
                    let m = <s::EventBatch as ::prost::Message>::decode(&all[5..n + 5]).unwrap();
                    all.drain(..n + 5);
                    return m;
                }
            }
            let b = timeout(Duration::from_secs(10), body.data()).await.expect("a batch").unwrap().unwrap();
            body.flow_control().release_capacity(b.len()).unwrap();
            all.extend_from_slice(&b);
        };
        // (the scheduler says the cache is empty as it starts, before or after)
        let mut first = next(&mut all).await;
        let mut seen = first.sequence_number;
        while !matches!(first.events[0].data, Some(s::Data::Stored(_))) {
            assert!(matches!(first.events[0].data, Some(s::Data::Cleared(_))), "{first:?}");
            first = next(&mut all).await;
            assert_eq!(first.sequence_number, seen + 1);
            seen += 1;
        }
        let Some(s::Data::Stored(st)) = &first.events[0].data else { panic!("{first:?}") };
        assert_eq!(
            (st.blocks.len(), st.blocks[1].block_hash, st.blocks[1].token_ids.clone(), st.tier),
            (2, 8, (16..32).collect::<Vec<u32>>(), Some(s::DEVICE))
        );
        log.push(vec![Event::Removed { blocks: vec![7], medium: Medium::Gpu }]);
        let mut second = next(&mut all).await;
        if matches!(second.events[0].data, Some(s::Data::Cleared(_))) {
            second = next(&mut all).await;
        }
        assert!(second.sequence_number > first.sequence_number, "{second:?}");
        assert!(matches!(&second.events[0].data, Some(s::Data::Removed(r)) if r.block_hashes == [7]), "{second:?}");
        let got = ask(off.grpc, "vllm.grpc.engine.VllmEngine/SubscribeKvEvents", &s::SubscribeRequest::default()).await;
        assert!(got.code == code::UNIMPLEMENTED && got.why.contains("GLYD_ENGINE_KV_EVENTS"), "{}", got.why);
    });
}
