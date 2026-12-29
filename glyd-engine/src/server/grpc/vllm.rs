//! `vllm.Inference` and `vllm.Control`: the gRPC services of vLLM's server, as a router made for it (NVIDIA Dynamo's sidecar among them) asks them. Tokens in and tokens out: the router
//! has written the chat's prompt and reads the reply's thinking and calls itself.
//!
//! What a request asks and this server cannot do is refused in words, never passed over: a prompt's media, a hand-over of the KV cache between servers, a watermark. What changes the
//! server (its adapters, its sleep, its end) stays the account's own, over HTTP with the account's secret, as `docs/serve-api.md` says; the methods for it are refused here.

use super::pb::vllm::*;
use super::pb::vllm::{Form, Prompt};
use super::reply::{Body, Finish, Piece, PromptScored, Reply, Stop};
use super::*;

/// The most tokens of a reply whose request says none (the schema's own words for a 0).
const MOST_NEW: u32 = 20;

/// The schema this server reads: the one whose reasoning gate, thinking budget, token-id bad words and explicit zeros a client asks for the version to know of.
const PROTO: &str = "0.6.0";

/// What of a reply its request asked to be told.
struct Told {
    text: bool,
    ids: bool,
    scores: bool,
    /// The most candidates of each of the reply's tokens (the completion lists the token itself after them where it is not one of them).
    listed: usize,
    prompt_ids: bool,
    prompt_scores: bool,
    /// The most candidates of each of the prompt's tokens (-1: every one).
    most: i64,
}

/// How many candidates of each token are listed: the likeliest so many, or the ones the request names.
enum Listed {
    Top(i64),
    Named(Vec<u32>),
}

fn listed(c: Option<CandidateTokens>) -> std::result::Result<Listed, Status> {
    Ok(match c.and_then(|c| c.select) {
        None | Some(Select::All(false)) => Listed::Top(0),
        Some(Select::TopN(n)) => Listed::Top(i64::from(n)),
        Some(Select::All(true)) => Listed::Top(-1),
        Some(Select::TokenIds(l)) if l.ids.is_empty() => return Err(Status::invalid("candidates: token_ids names no token")),
        Some(Select::TokenIds(l)) => Listed::Named(l.ids),
    })
}

/// The name a request's `model` and `lora_name` run under: the adapter's where one is named, else the model's; another model's is not here.
fn model_of(ctx: &Ctx, model: &str, lora: &str) -> std::result::Result<String, Status> {
    let adapter = |n: &str| ctx.rt.adapters.get().is_some_and(|s| s.list.iter().any(|a| a.name == n));
    let ours = |n: &str| n == ctx.name.as_str() || ctx.rt.served_aliases.get().is_some_and(|l| l.iter().any(|a| a == n));
    if !model.is_empty() && !ours(model) && !adapter(model) {
        return Err(Status::new(code::NOT_FOUND, format!("The model `{model}` does not exist: this server serves `{}`", ctx.name)));
    }
    if !lora.is_empty() && !adapter(lora) {
        return Err(Status::new(code::NOT_FOUND, format!("The adapter `{lora}` is not loaded here")));
    }
    Ok(if !lora.is_empty() {
        lora
    } else if model.is_empty() {
        ctx.name.as_str()
    } else {
        model
    }
    .to_string())
}

/// The name a request goes by, where it is one the server takes (`request_id_of`): a client cancels its request by it, so another is refused and not replaced.
pub(super) fn named(id: &str) -> std::result::Result<Option<String>, Status> {
    if id.is_empty() {
        return Ok(None);
    }
    request_id_of(id).map(Some).ok_or_else(|| Status::invalid("request_id: 1 to 128 ASCII letters, digits and -_.:"))
}

/// The completion a request asks for: its body, its choices, and what of the reply it is told.
fn completion_of(ctx: &Ctx, r: GenerateRequest) -> std::result::Result<(Body, usize, Told), Status> {
    if !r.media.is_empty() {
        return Err(Status::unimplemented("media in a prompt is not read over gRPC: POST /v1/chat/completions takes images"));
    }
    if r.watermarking == Some(true) {
        return Err(Status::unimplemented("watermarking is not supported"));
    }
    let kv = r.kv.unwrap_or_default();
    if [&kv.kv_transfer_params, &kv.ec_transfer_params].into_iter().flatten().any(|s| !s.fields.is_empty()) {
        return Err(Status::unimplemented("this server neither takes nor gives a prompt's KV cache (kv_transfer_params, ec_transfer_params)"));
    }
    if kv.bypass_prefix_cache {
        return Err(Status::unimplemented(
            "bypass_prefix_cache is not supported: a cache_salt of its own keeps a request's prompt from being found in the cache",
        ));
    }
    let mut b = Body::default();
    b.text("model", &model_of(ctx, &r.model, &r.lora_name)?);
    match r.prompt {
        Some(Prompt::Text(t)) => b.text("prompt", &t),
        Some(Prompt::TokenIds(l)) if !l.ids.is_empty() => b.ids("prompt", &l.ids),
        _ => return Err(Status::invalid("a prompt is needed: text, or token_ids with at least one token")),
    }
    b.some_float("temperature", r.temperature)?;
    let s = r.sampling.unwrap_or_default();
    let n = (s.num_sequences as usize).max(1);
    b.count("n", s.num_sequences.max(1));
    if let Some(k) = s.top_k {
        b.count("top_k", k);
    }
    b.some_float("top_p", s.top_p)?;
    b.some_float("min_p", s.min_p)?;
    if let Some(seed) = s.seed {
        b.count("seed", seed);
    }
    let d = r.decoding.unwrap_or_default();
    // (0 is each penalty's none; a repetition penalty's own none is 1, which a message that does not set it cannot say)
    for (k, x) in [("presence_penalty", d.presence_penalty), ("frequency_penalty", d.frequency_penalty), ("repetition_penalty", d.repetition_penalty)] {
        if x != 0.0 {
            b.float(k, x)?;
        }
    }
    b.bias(d.logit_bias.iter().map(|(&t, &x)| (i64::from(t), x)))?;
    if !d.allowed_token_ids.is_empty() {
        b.ids("allowed_token_ids", &d.allowed_token_ids);
    }
    if !d.bad_words_token_ids.is_empty() {
        b.lists_of_ids("bad_words_token_ids", &d.bad_words_token_ids);
    }
    if let Some(f) = d.structured_output.and_then(|s| s.kind).or_else(|| d.legacy_structured_output.map(Form::from)) {
        b.form(f);
    }
    let t = r.stopping.unwrap_or_default();
    b.count("max_tokens", if t.max_new_tokens == 0 { MOST_NEW } else { t.max_new_tokens });
    if t.min_new_tokens > 0 {
        b.count("min_tokens", t.min_new_tokens);
    }
    if !t.stop_token_ids.is_empty() {
        b.ids("stop_token_ids", &t.stop_token_ids);
    }
    if !t.stop_strings.is_empty() {
        b.strings("stop", &t.stop_strings);
    }
    b.truth("include_stop_str_in_output", t.include_stop_strings);
    b.truth("ignore_eos", t.ignore_eos);
    if let Some(x) = t.thinking_token_budget {
        b.count("thinking_token_budget", x.max(-1));
    }
    // (whether the reply begins inside the model's thinking, which a form waits for the end of and a budget counts: the router's word, else what the prompt's own tokens say)
    match r.engine_reasoning_gate.and_then(|g| g.reasoning_ended) {
        Some(ended) => b.truth("reasoning_ended", ended),
        None if b.has("structured_outputs") || b.has("thinking_token_budget") => b.text("reasoning_ended", "prompt"),
        None => {}
    }
    let (o, mut most, mut of_reply) = (r.response.unwrap_or_default(), 0, usize::MAX);
    if let Some(x) = o.skip_special_tokens {
        b.truth("skip_special_tokens", x);
    }
    if o.output_logprobs {
        match listed(o.output_candidates)? {
            Listed::Top(k) => {
                b.count("logprobs", k);
                of_reply = usize::try_from(k).unwrap_or(usize::MAX);
            }
            Listed::Named(l) => {
                b.count("logprobs", 0);
                b.ids("logprob_token_ids", &l);
            }
        }
    }
    if o.prompt_logprobs {
        match listed(o.prompt_candidates)? {
            Listed::Top(k) => {
                b.count("prompt_logprobs", k);
                most = k;
            }
            Listed::Named(_) => return Err(Status::unimplemented("prompt_candidates: token_ids is not supported: top_n lists the likeliest")),
        }
    }
    if !kv.cache_salt.is_empty() {
        b.text("cache_salt", &kv.cache_salt);
    }
    if r.truncate_prompt_tokens > 0 {
        b.count("truncate_prompt_tokens", r.truncate_prompt_tokens);
    }
    if r.priority != 0 {
        b.count("priority", r.priority);
    }
    let told = Told {
        text: o.output_text.unwrap_or(true),
        ids: o.output_token_ids,
        scores: o.output_logprobs,
        listed: of_reply,
        prompt_ids: o.prompt_token_ids,
        prompt_scores: o.prompt_logprobs,
        most,
    };
    Ok((b, n, told))
}

/// The prompt as a reply's first message says it: how many tokens, and as asked their ids and their scores (its first token has none: zeros, and no candidates).
fn prompt_info(told: &Told, prompt: &[u32], scored: Option<Vec<Option<PromptScored>>>) -> PromptInfo {
    let mut p = PromptInfo { num_prompt_tokens: prompt.len() as u32, ..PromptInfo::default() };
    if told.prompt_ids {
        p.token_ids = prompt.to_vec();
    }
    for one in scored.into_iter().flatten().filter(|_| told.prompt_scores) {
        let (logprob, rank, top) = one.map_or((0.0, 0, Vec::new()), |s| (s.logprob, s.rank, s.top));
        p.logprobs.push(logprob);
        p.ranks.push(rank);
        // (the token itself is listed with the likeliest whether it is one of them or not: the candidates are the likeliest)
        let within = |r: u32| told.most < 0 || i64::from(r) <= told.most;
        let tokens = top.into_iter().filter(|t| within(t.2)).map(|(id, logprob, rank)| Candidate { id, logprob, rank }).collect();
        p.candidate_tokens.push(Candidates { tokens });
    }
    p
}

fn finish_info(f: Finish, made: u32, last: Option<u32>, cached: Option<u32>) -> FinishInfo {
    let reason = match f.reason.as_str() {
        "length" => LENGTH,
        "cancelled" => ABORTED,
        _ => STOP,
    };
    let stop_reason = match f.stop {
        Stop::Text(s) => Some(StopReason::StopString(s)),
        Stop::Token(t) => Some(StopReason::StopTokenId(t)),
        Stop::Own => last.filter(|_| reason == STOP).map(StopReason::EosTokenId),
    };
    FinishInfo { num_output_tokens: made, finish_reason: reason, stop_reason, num_cached_tokens: cached }
}

/// A piece of a choice as its message says it; `made`: the choice's tokens so far.
fn output(told: &Told, p: Piece, made: &mut u32, cached: Option<u32>) -> SequenceOutput {
    *made += p.ids.len() as u32;
    let mut o = SequenceOutput { index: p.index, num_tokens: p.ids.len() as u32, ..SequenceOutput::default() };
    if told.scores {
        for mut s in p.scored {
            s.top.truncate(told.listed);
            o.logprobs.push(s.logprob);
            o.ranks.push(s.rank);
            // (each candidate's place is its place in the list, which is the likeliest's first; a list the request named has the places its own scores give)
            let place = |x: f32| s.top.iter().filter(|t| t.1 > x).count() as u32 + 1;
            o.candidate_tokens.push(Candidates { tokens: s.top.iter().map(|&(id, logprob)| Candidate { id, logprob, rank: place(logprob) }).collect() });
        }
    }
    o.finish_info = p.finish.map(|f| finish_info(f, *made, p.ids.last().copied(), cached));
    if told.text {
        o.text = p.text;
    }
    if told.ids {
        o.token_ids = p.ids;
    }
    o
}

/// `vllm.Inference`: a reply, whole or as it is made.
pub(super) async fn inference(call: &Call, method: &str, (body, count): (Vec<u8>, conns::Held)) -> Done {
    let stream = match method {
        "Generate" => false,
        "GenerateStream" => true,
        _ => return Err(no_method(INFERENCE, method)),
    };
    if call.rank.as_deref().is_some_and(|r| r.trim() != "0") {
        return Err(Status::invalid("x-data-parallel-rank: this server is one rank, 0"));
    }
    let r: GenerateRequest = read(&body)?;
    drop(body);
    let id = named(&r.request_id)?;
    let (b, n, told) = completion_of(&call.ctx, r)?;
    if !stream && n > 1 {
        return Err(Status::invalid("num_sequences: Generate answers one sequence; GenerateStream answers several"));
    }
    // (a prompt's scores come with a whole answer alone: the reply is then one message a choice)
    let mut reply = Reply::ask(call, b, n, stream && !told.prompt_scores, id, count).await?;
    let mut made = vec![0u32; n];
    let mut said = false;
    while let Some(mut p) = reply.next().await? {
        let mut m = GenerateResponse::default();
        if !std::mem::replace(&mut said, true) {
            m.prompt_info = Some(prompt_info(&told, p.prompt.as_deref().unwrap_or(&[]), p.prompt_scored.take()));
        }
        let cached = reply.usage.and_then(|u| u.cached);
        let Some(made) = made.get_mut(p.index as usize) else { continue };
        m.outputs = Some(output(&told, p, made, cached));
        call.say(&m).await?;
    }
    Ok(())
}

/// What this server refuses over gRPC and answers over HTTP to this account alone.
fn own(what: &str, route: &str) -> Status {
    Status::new(
        code::PERMISSION_DENIED,
        format!("{what} is this account's own, not a gRPC client's: POST {route} on the HTTP port, from this computer, with the account's secret"),
    )
}

/// What the model was loaded from, which a router reads the tokenizer of: its repository where it came from one, else its directory on this computer.
pub(super) fn source_of(ctx: &Ctx) -> String {
    let model = ctx.rt.info.get().and_then(|i| i.about.iter().find(|(k, _)| *k == "model"));
    let repo = model.and_then(|(_, m)| m.get("repo")?.as_str());
    let dir = || ctx.rt.rest.dir.get().map(|d| d.display().to_string());
    repo.map(str::to_string).or_else(dir).unwrap_or_else(|| ctx.name.to_string())
}

/// `vllm.Control`: what the server is, and a request's end.
pub(super) async fn control(call: &Call, method: &str, body: &[u8]) -> Done {
    let ctx = &call.ctx;
    let adapters = || ctx.rt.adapters.get();
    match method {
        "GetServerInfo" => {
            let info = ctx.rt.info.get();
            call.say(&ServerInfo {
                // (Glyd's own name and version: a client that reads vLLM's version from it to know what vLLM can do is told that this is not vLLM)
                engine_version: format!("glyd-{}", env!("CARGO_PKG_VERSION")),
                api_version: "vllm".to_string(),
                instance_id: instance_id().to_string(),
                parallelism: Some(Parallelism {
                    tensor_parallel_size: 1,
                    pipeline_parallel_size: 1,
                    data_parallel_size: 1,
                    data_parallel_rank: 0,
                    decode_context_parallel_size: 1,
                    world_size: 1,
                    data_parallel_size_local: 1,
                }),
                max_model_len: ctx.window as u32,
                kv_block_size: crate::kv::PAGE as u32,
                total_kv_blocks: ctx.rt.figures.kv_blocks.load(Ordering::Relaxed),
                max_running_requests: info.map_or(0, |i| i.concurrency as u64),
                max_batched_tokens: 0,
                max_loras: adapters().map_or(0, |s| s.list.len() as u32),
                proto_version: PROTO.to_string(),
            })
            .await
        }
        "GetModelInfo" => {
            call.say(&ModelInfo {
                model_id: source_of(ctx),
                served_model_name: ctx.name.to_string(),
                served_model_aliases: ctx.rt.served_aliases.get().cloned().unwrap_or_default(),
                supports_text_input: true,
                supports_token_ids_input: true,
                supports_lora: adapters().is_some(),
                supports_multimodal: false,
                // (the replies here are tokens and their text as the model wrote them: no parser has read them)
                reasoning_parser: String::new(),
                tool_call_parser: String::new(),
            })
            .await
        }
        "Abort" => {
            let r: AbortRequest = read(body)?;
            abort(call, &r.request_ids);
            call.say(&pb::Seen {}).await
        }
        "ListLoras" => {
            let adapters = adapters().map_or_else(Vec::new, |s| {
                s.list
                    .iter()
                    .enumerate()
                    .map(|(i, a)| LoraAdapter { lora_id: i64::from(s.k_at(i)), lora_name: a.name.clone(), source_path: a.dir.clone() })
                    .collect()
            });
            call.say(&Loras { adapters }).await
        }
        "GetKvEventSources" => {
            let sources = ctx.rt.kv_published.get().map_or_else(Vec::new, |k| {
                vec![KvEventSource {
                    transport: "zmq".to_string(),
                    endpoint: k.endpoint.clone(),
                    topic: k.topic.clone(),
                    replay_endpoint: k.replay.clone().unwrap_or_default(),
                    data_parallel_rank: Some(0),
                    encoding: "msgpack".to_string(),
                    schema_version: 1,
                    buffer_steps: crate::kv_events::KEEP as u32,
                }]
            });
            call.say(&KvEventSources { sources }).await
        }
        "IsPaused" => call.say(&Whether { it_is: ctx.rt.weights.paused() }).await,
        "IsSleeping" => call.say(&Whether { it_is: ctx.rt.rest.now().level > 0 }).await,
        "LoadLora" => Err(own("loading an adapter", "/v1/load_lora_adapter")),
        "UnloadLora" => Err(own("unloading an adapter", "/v1/unload_lora_adapter")),
        "Sleep" => Err(own("putting the server to sleep", "/sleep")),
        "WakeUp" => Err(own("waking the server", "/wake_up")),
        "Shutdown" => Err(Status::new(code::PERMISSION_DENIED, "the server is stopped by what started it (SIGTERM), not by a gRPC client")),
        "PauseGeneration" => Err(own("pausing the server", super::super::weights::PAUSE)),
        "ResumeGeneration" => Err(own("resuming the server", super::super::weights::RESUME)),
        "InitWeightTransferEngine"
        | "StartWeightUpdate"
        | "StartDraftWeightUpdate"
        | "UpdateWeights"
        | "FinishWeightUpdate"
        | "UpdateWeightVersion"
        | "GetWeightVersion" => Err(Status::unimplemented("a served model's weights are replaced over HTTP, from a directory on the server's disk (POST /v1/glyd/update_weights, glyd serve MODEL --weights-dir DIR)")),
        _ => Err(no_method(CONTROL, method)),
    }
}

/// The requests of these names ended, those that came under the caller's own key: another's is as one that is not there.
pub(super) fn abort(call: &Call, ids: &[String]) {
    let scope = key_scope(call.auth.as_deref());
    for id in ids {
        track_cancel_named(&call.ctx.rt, id, &scope, "asked");
    }
}
