//! `vllm.grpc.engine.VllmEngine`: the service Shepherd Model Gateway (SMG) speaks to a vLLM worker. The gateway finds a worker by its health check, reads what it serves and
//! the files of its tokenizer, writes each chat's prompt itself, and sends tokens to the worker its policy picks (by load, or by the cache's events).

use super::pb::smg::*;
use super::reply::{Body, Piece, PromptScored, Reply, Scored, Stop};
use super::vllm::{abort, named, source_of};
use super::*;
use std::path::{Path, PathBuf};

/// The head of an answer that says its lists of likeliest tokens hold them alone, the likeliest first (never the token drawn where it is none of them): the gateway reads the
/// lists as they are where it is there.
pub(super) const RANKED: (&str, &str) = ("smg-vllm-ranked-logprobs", "1");

/// The bytes of a tokenizer's archive in one message, as the gateway's own servicers send it.
const PIECE: usize = 64 << 10;
/// The largest file of a tokenizer sent (the largest released are some tens of MiB).
const MOST_FILE: u64 = 256 << 20;

/// The files of a model's directory a tokenizer and its chat template are read from, by name and by the end of the name.
const FILES: [&str; 11] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tekken.json",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
];
const ENDS: [&str; 3] = [".tiktoken", ".jinja", ".model"];

/// The completion a request asks for: its body and its choices. A field its message always carries is read as the gateway's own servicer for vLLM reads it: the value there, with
/// the zeros of `top_p` and `repetition_penalty` their none, never the model's own defaults (the gateway has put those in: `GetModelInfo` tells it them).
fn completion_of(ctx: &Ctx, r: GenerateRequest) -> std::result::Result<(Body, usize), Status> {
    if r.mm_inputs.is_some() || r.media_refs.is_some() || !r.extra_mm_inputs.is_empty() {
        return Err(Status::unimplemented("media in a prompt is not read over gRPC: POST /v1/chat/completions takes images"));
    }
    if r.kv_transfer_params.is_some() || r.kv_transfer_params_json.is_some() || r.ec_transfer_params_json.is_some() {
        return Err(Status::unimplemented("this server neither takes nor gives a prompt's KV cache (kv_transfer_params, ec_transfer_params)"));
    }
    if r.data_parallel_rank.is_some_and(|k| k != 0) {
        return Err(Status::invalid("data_parallel_rank: this server is one rank, 0"));
    }
    let mut b = Body::default();
    b.text("model", &ctx.name);
    let prompt = match r.input {
        Some(Input::Tokenized(t)) if !t.input_ids.is_empty() => t.input_ids,
        Some(Input::Text(_)) => return Err(Status::unimplemented("a prompt's text is not read here: its tokens are (tokenized), as the gateway sends them")),
        _ => return Err(Status::invalid("a prompt is needed: tokenized input with at least one token")),
    };
    b.ids("prompt", &prompt);
    let p = r.sampling_params.unwrap_or_default();
    let or_one = |x: f32| if x == 0.0 { 1.0 } else { x };
    for (k, x) in [
        ("temperature", p.temperature.unwrap_or(1.0)),
        ("top_p", or_one(p.top_p)),
        ("min_p", p.min_p),
        ("frequency_penalty", p.frequency_penalty),
        ("presence_penalty", p.presence_penalty),
        ("repetition_penalty", or_one(p.repetition_penalty)),
    ] {
        b.float(k, x)?;
    }
    b.count("top_k", p.top_k);
    // (none: as many as the context has room for after the prompt as it is run; a prompt that leaves none is refused for its own length)
    let run = p.truncate_prompt_tokens.and_then(|n| usize::try_from(n).ok()).map_or(prompt.len(), |n| prompt.len().min(n));
    b.count("max_tokens", p.max_tokens.map_or(ctx.window.saturating_sub(run).max(1) as i64, i64::from));
    b.count("min_tokens", p.min_tokens);
    let n = (p.n as usize).max(1);
    b.count("n", p.n.max(1));
    if !p.stop.is_empty() {
        b.strings("stop", &p.stop);
    }
    if !p.stop_token_ids.is_empty() {
        b.ids("stop_token_ids", &p.stop_token_ids);
    }
    b.truth("skip_special_tokens", p.skip_special_tokens);
    b.truth("ignore_eos", p.ignore_eos);
    b.truth("include_stop_str_in_output", p.include_stop_str_in_output);
    b.bias(p.logit_bias.iter().map(|(&t, &x)| (i64::from(t), x)))?;
    for (k, x) in [("logprobs", p.logprobs), ("prompt_logprobs", p.prompt_logprobs), ("truncate_prompt_tokens", p.truncate_prompt_tokens)] {
        if let Some(x) = x {
            b.count(k, x);
        }
    }
    // (the seed's word without its sign, as its servicer gives it to vLLM: one number for one seed, and never the -1 that is none)
    if let Some(s) = p.seed {
        b.count("seed", s as u32);
    }
    if let Some(c) = p.constraint {
        use pb::vllm::Form;
        b.form(match c {
            Constraint::JsonSchema(s) => Form::Json(s),
            Constraint::Regex(s) => Form::Regex(s),
            Constraint::Grammar(s) => Form::Grammar(s),
            Constraint::StructuralTag(s) => Form::StructuralTag(s),
            Constraint::JsonObject(x) => Form::JsonObject(x),
            Constraint::Choice(l) => Form::Choice(l),
        });
        // (the form holds from the first token where the gateway says so; else from where the prompt's own thinking ends)
        if !p.grammar_from_first_token {
            b.text("reasoning_ended", "prompt");
        }
    }
    if let Some(s) = r.cache_salt.filter(|s| !s.is_empty()) {
        b.text("cache_salt", &s);
    }
    Ok((b, n))
}

fn top_of(l: impl Iterator<Item = (u32, f32)>) -> TopLogProbs {
    let (token_ids, values) = l.unzip();
    TopLogProbs { values, token_ids }
}

/// The reply's scores: a list of the likeliest a token, `listed` of them, where the request asked for any (the completion lists the token itself after them where it is
/// not one of them).
fn scores_of(ids: &[u32], scored: &[Scored], listed: usize) -> Option<OutputLogProbs> {
    (!scored.is_empty()).then(|| OutputLogProbs {
        token_logprobs: scored.iter().map(|s| s.logprob).collect(),
        token_ids: ids.to_vec(),
        top_logprobs: scored.iter().filter(|_| listed > 0).map(|s| top_of(s.top.iter().take(listed).copied())).collect(),
    })
}

/// The prompt's scores, its first token's none.
fn input_of(prompt: &[u32], scored: Option<Vec<Option<PromptScored>>>, most: i32) -> Option<InputLogProbs> {
    let scored = scored?;
    let within = |r: u32| most < 0 || i64::from(r) <= i64::from(most);
    let top = |s: &Option<PromptScored>| top_of(s.iter().flat_map(|s| s.top.iter().filter(|t| within(t.2)).map(|t| (t.0, t.1))));
    Some(InputLogProbs {
        token_logprobs: scored.iter().map(|s| InputLogProb { value: s.as_ref().map(|s| s.logprob) }).collect(),
        token_ids: prompt.to_vec(),
        top_logprobs: scored.iter().filter(|_| most != 0).map(top).collect(),
    })
}

/// `Generate`: a message a piece where the request is streamed, and each choice's end in one of its own, which carries the whole reply where it is not.
async fn generate(call: &Call, (body, count): (Vec<u8>, conns::Held)) -> Done {
    let r: GenerateRequest = read(&body)?;
    drop(body);
    let (id, stream) = (named(&r.request_id)?, r.stream);
    let params = r.sampling_params.clone().unwrap_or_default();
    let (listed, of_prompt) = (params.logprobs.map_or(0, |k| k.max(0) as usize), params.prompt_logprobs);
    let (b, n) = completion_of(&call.ctx, r)?;
    let mut reply = Reply::ask(call, b, n, stream && of_prompt.is_none(), id, count).await?;
    let mut prompt: Vec<u32> = Vec::new();
    while let Some(mut p) = reply.next().await? {
        if let Some(ids) = p.prompt.take() {
            prompt = ids;
        }
        let input_logprobs = input_of(&prompt, p.prompt_scored.take(), of_prompt.unwrap_or(0));
        let cached_tokens = reply.usage.and_then(|u| u.cached).unwrap_or(0);
        let Piece { index, ids, scored, finish, .. } = p;
        let output_logprobs = scores_of(&ids, &scored, listed);
        let (prompt_tokens, completion_tokens) = (prompt.len() as u32, ids.len() as u32);
        if stream && !ids.is_empty() {
            let chunk = Chunk {
                token_ids: ids.clone(),
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                output_logprobs: output_logprobs.clone(),
                input_logprobs: input_logprobs.clone(),
                index,
            };
            call.say(&GenerateResponse { response: Some(Response::Chunk(chunk)) }).await?;
        }
        let Some(f) = finish else { continue };
        let complete = Complete {
            output_ids: ids,
            finish_reason: if f.reason == "cancelled" { "abort".to_string() } else { f.reason },
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            output_logprobs,
            input_logprobs,
            index,
            matched_stop: match f.stop {
                Stop::Text(s) => Some(Matched::StopStr(s)),
                Stop::Token(t) => Some(Matched::TokenId(t)),
                Stop::Own => None,
            },
        };
        call.say(&GenerateResponse { response: Some(Response::Complete(complete)) }).await?;
    }
    Ok(())
}

/// `Embed`: the vector of one input, from an embedding model.
async fn embed(call: &Call, body: &[u8]) -> Done {
    let r: EmbedRequest = read(body)?;
    let id = named(&r.request_id)?;
    let input =
        r.tokenized.map(|t| t.input_ids).filter(|l| !l.is_empty()).ok_or_else(|| Status::invalid("tokenized input with at least one token is needed"))?;
    let n = input.len() as u32;
    let mut b = Body::default();
    b.text("model", &call.ctx.name);
    b.lists_of_ids("input", &[pb::TokenIds { ids: input }]);
    b.text("encoding_format", "float");
    let v = call.ask_json("POST", "/v1/embeddings", b.json(), id).await?;
    let embedding: Vec<f32> = v
        .get("data")
        .and_then(Value::as_array)
        .and_then(|d| d.first()?.get("embedding")?.as_array())
        .map(|l| l.iter().filter_map(|x| if let Value::Number(n) = x { n.parse().ok() } else { None }).collect())
        .ok_or_else(|| Status::new(code::INTERNAL, "the answer has no embedding"))?;
    call.say(&EmbedResponse { embedding_dim: embedding.len() as u32, embedding, prompt_tokens: n }).await
}

/// A JSON file of the model's directory; null where there is none, or it is not one.
fn config_of(dir: Option<&Path>, file: &str) -> Value {
    dir.and_then(|d| std::fs::read_to_string(d.join(file)).ok()).and_then(|t| json::parse(&t).ok()).unwrap_or(Value::Null)
}

/// `GetModelInfo`: what the gateway keeps of the model. The sampling its operator or its release sets as the defaults is told as such, for the gateway to give each request.
async fn model_info(call: &Call) -> Done {
    let ctx = &call.ctx;
    let dir = ctx.rt.rest.dir.get().cloned();
    let (config, generation) =
        tokio::task::spawn_blocking(move || (config_of(dir.as_deref(), "config.json"), config_of(dir.as_deref(), "generation_config.json")))
            .await
            .map_err(|e| Status::new(code::INTERNAL, e.to_string()))?;
    let told = call.ask_json("GET", "/v1/glyd/info", String::new(), None).await?;
    let at = |k: &str| config.get(k).or_else(|| config.get("text_config").and_then(|t| t.get(k)));
    let number = |v: Option<&Value>| v.and_then(Value::as_i64).and_then(|x| i32::try_from(x).ok());
    let eos = generation.get("eos_token_id").or_else(|| at("eos_token_id"));
    let defaults: Vec<(&str, Value)> = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty"]
        .into_iter()
        .filter_map(|k| Some((k, told.get("defaults")?.get(k).filter(|v| !matches!(v, Value::Null))?.clone())))
        .collect();
    call.say(&ModelInfo {
        model_path: source_of(ctx),
        is_generation: ctx.rt.embedding.get().is_none(),
        max_context_length: ctx.window as u32,
        vocab_size: number(at("vocab_size")).unwrap_or(0) as u32,
        supports_vision: false,
        served_model_name: ctx.name.to_string(),
        // (no path of this computer is said: the tokenizer's files come by `GetTokenizer`)
        tokenizer_path: String::new(),
        model_type: config.get("model_type").and_then(Value::as_str).unwrap_or("").to_string(),
        architectures: config
            .get("architectures")
            .and_then(Value::as_array)
            .map(|l| l.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default(),
        eos_token_ids: match eos {
            Some(Value::Array(l)) => l.iter().filter_map(|x| number(Some(x))).collect(),
            one => number(one).into_iter().collect(),
        },
        pad_token_id: number(generation.get("pad_token_id").or_else(|| at("pad_token_id"))).unwrap_or(0),
        bos_token_id: number(generation.get("bos_token_id").or_else(|| at("bos_token_id"))).unwrap_or(0),
        max_req_input_len: ctx.window as i32,
        default_sampling_params_json: json::to_compact(&tools::obj(defaults)),
    })
    .await
}

fn figure(ctx: &Ctx, i: usize) -> i32 {
    i32::try_from(ctx.rt.sched[i].load(Ordering::Relaxed)).unwrap_or(i32::MAX)
}

/// What the scheduler holds now, as `GetLoads` says it: one rank.
fn load_of(ctx: &Ctx) -> SchedulerLoad {
    let f = &ctx.rt.figures;
    let (pages, held) = (f.kv_pages.load(Ordering::Relaxed), f.kv_pages_held.load(Ordering::Relaxed));
    let share = if pages > 0 { held.min(pages) as f64 / pages as f64 } else { 0.0 };
    let tokens = f.kv_blocks.load(Ordering::Relaxed) * crate::kv::PAGE as u64;
    let (running, waiting) = (figure(ctx, 5), figure(ctx, 6));
    let most = ctx.rt.info.get().map_or(0, |i| i.concurrency as i32);
    SchedulerLoad {
        dp_rank: 0,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        num_total_reqs: running.saturating_add(waiting),
        num_used_tokens: i32::try_from((tokens as f64 * share) as u64).unwrap_or(i32::MAX),
        max_total_num_tokens: i32::try_from(tokens).unwrap_or(i32::MAX),
        token_usage: share,
        utilization: if most > 0 { f64::from(running) / f64::from(most) } else { 0.0 },
        max_running_requests: most,
    }
}

/// A ZIP archive of `files` (name, bytes), deflated: the archive's own words written here, as no crate of the tree writes them.
fn zip(files: &[(String, Vec<u8>)]) -> std::io::Result<Vec<u8>> {
    use std::io::Write;
    let (mut out, mut directory) = (Vec::new(), Vec::new());
    for (name, bytes) in files {
        let mut sum = flate2::Crc::new();
        sum.update(bytes);
        let mut z = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
        z.write_all(bytes)?;
        let packed = z.finish()?;
        let at = out.len() as u32;
        // (version 2.0, names in UTF-8, deflate, no time, 1 January 1980, the sum, both lengths, the name's length, no extra field)
        let mut head = Vec::new();
        for x in [20u16, 0x0800, 8, 0, 0x21] {
            head.extend_from_slice(&x.to_le_bytes());
        }
        for x in [sum.sum(), packed.len() as u32, bytes.len() as u32] {
            head.extend_from_slice(&x.to_le_bytes());
        }
        head.extend_from_slice(&(name.len() as u16).to_le_bytes());
        head.extend_from_slice(&[0, 0]);
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&head);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&packed);
        // (the same words again in the directory at the end, with what wrote it, no comment, no attributes, and where the file begins)
        directory.extend_from_slice(b"PK\x01\x02\x14\x00");
        directory.extend_from_slice(&head);
        directory.extend_from_slice(&[0; 10]);
        directory.extend_from_slice(&at.to_le_bytes());
        directory.extend_from_slice(name.as_bytes());
    }
    let (at, long, n) = (out.len() as u32, directory.len() as u32, (files.len() as u16).to_le_bytes());
    out.append(&mut directory);
    out.extend_from_slice(b"PK\x05\x06\0\0\0\0");
    out.extend_from_slice(&n);
    out.extend_from_slice(&n);
    out.extend_from_slice(&long.to_le_bytes());
    out.extend_from_slice(&at.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    Ok(out)
}

/// The tokenizer's files of the model's directory `dir` as an archive, and its SHA-256: made once for a directory, which does not change while the model is served.
fn archive(dir: &Path) -> std::result::Result<Arc<(Vec<u8>, String)>, String> {
    static MADE: std::sync::Mutex<Vec<(PathBuf, Arc<(Vec<u8>, String)>)>> = std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, a)) = made.iter().find(|(d, _)| d == dir) {
        return Ok(a.clone());
    }
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("the model's directory: {e}"))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| FILES.contains(&n.as_str()) || ENDS.iter().any(|x| n.ends_with(x)))
        .collect();
    names.sort();
    let mut files = Vec::new();
    for n in names {
        let p = dir.join(&n);
        if std::fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() <= MOST_FILE) {
            files.push((n.clone(), std::fs::read(&p).map_err(|e| format!("{n}: {e}"))?));
        }
    }
    if !files.iter().any(|(n, _)| n.starts_with("tokenizer.") || n == "tekken.json" || n.ends_with(".tiktoken") || n.ends_with(".model")) {
        return Err("the model's directory has no tokenizer's files".to_string());
    }
    let z = zip(&files).map_err(|e| e.to_string())?;
    let sum = crate::hb_pack::hex(&<sha2::Sha256 as sha2::Digest>::digest(&z));
    let a = Arc::new((z, sum));
    made.push((dir.to_path_buf(), a.clone()));
    Ok(a)
}

/// `GetTokenizer`: the archive in pieces, its SHA-256 with the last.
async fn tokenizer(call: &Call) -> Done {
    let dir =
        call.ctx.rt.rest.dir.get().cloned().ok_or_else(|| Status::new(code::NOT_FOUND, "this server has no model's directory to give the tokenizer of"))?;
    let made = tokio::task::spawn_blocking(move || archive(&dir)).await.map_err(|e| Status::new(code::INTERNAL, e.to_string()))?;
    let a = made.map_err(|why| Status::new(code::NOT_FOUND, why))?;
    let n = a.0.chunks(PIECE).len();
    for (i, piece) in a.0.chunks(PIECE).enumerate() {
        call.say(&TokenizerChunk { data: piece.to_vec(), sha256: if i + 1 == n { a.1.clone() } else { String::new() } }).await?;
    }
    Ok(())
}

/// A batch of the cache's events as the gateway reads it: a block's hash is the one the ZeroMQ events have (`kv_zmq::hash64`).
fn batch_of(b: &crate::kv_events::Batch) -> EventBatch {
    use crate::kv_events::{Event as Kept, Medium};
    let hash = |h: &u128| crate::kv_zmq::hash64(*h) as i64;
    let tier = |m: &Medium| Some(if *m == Medium::Gpu { DEVICE } else { HOST });
    let one = |(i, e): (usize, &Kept)| {
        let data = match e {
            Kept::Stored { blocks, parent, tokens, medium } => Data::Stored(Stored {
                blocks: blocks
                    .iter()
                    .zip(tokens.chunks(crate::kv::PAGE))
                    .map(|(h, t)| Block { block_hash: hash(h), token_ids: t.to_vec(), block_size: crate::kv::PAGE as i32 })
                    .collect(),
                parent_block_hash: parent.as_ref().map(hash),
                tier: tier(medium),
            }),
            Kept::Removed { blocks, medium } => Data::Removed(Removed { block_hashes: blocks.iter().map(hash).collect(), tier: tier(medium) }),
            Kept::Cleared => Data::Cleared(pb::Seen {}),
        };
        Event { event_id: i as u64, data: Some(data) }
    };
    EventBatch { sequence_number: b.seq, timestamp: b.ts, events: b.events.iter().enumerate().map(one).collect(), dp_rank: Some(0) }
}

/// `SubscribeKvEvents`: what the cache holds as it stands (from 0), or what came from a number on, then each batch as it is made, until the client goes or the drain begins.
async fn events(call: &Call, r: SubscribeRequest) -> Done {
    if r.loads_only {
        return Err(Status::unimplemented("loads_only: this server's load is asked for with GetLoads"));
    }
    let rt = call.ctx.rt.clone();
    if rt.kv_events.is_none() {
        return Err(Status::unimplemented("the cache's events are off: start the server with GLYD_ENGINE_KV_EVENTS=1"));
    }
    static READING: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(crate::kv_zmq::MAX_SUBSCRIBERS);
    let _place = READING.try_acquire().map_err(|_| {
        Status::new(code::RESOURCE_EXHAUSTED, format!("{} subscribers read the cache's events: as many as the server serves", crate::kv_zmq::MAX_SUBSCRIBERS))
    })?;
    let mut after = r.start_sequence_number.saturating_sub(1);
    loop {
        call.there()?;
        if call.ctx.life.draining() {
            return Err(Status::new(code::UNAVAILABLE, "the server is shutting down"));
        }
        let rt = rt.clone();
        // (a wait on a thread of its own, half a second at most: a client that has gone, and the drain, are seen between two)
        let next = move || {
            rt.kv_events.as_ref().map_or_else(Vec::new, |log| {
                log.since(after, Duration::from_millis(500));
                log.replay(after).0
            })
        };
        for b in tokio::task::spawn_blocking(next).await.map_err(|e| Status::new(code::INTERNAL, e.to_string()))? {
            after = b.seq;
            call.say(&batch_of(&b)).await?;
        }
    }
}

/// The service's methods.
pub(super) async fn engine(call: &Call, method: &str, (body, count): (Vec<u8>, conns::Held)) -> Done {
    let ctx = &call.ctx;
    match method {
        "Generate" => generate(call, (body, count)).await,
        "Embed" => embed(call, &body).await,
        "HealthCheck" => {
            let why = not_ready(ctx);
            call.say(&HealthResponse { healthy: why.is_none(), message: why.unwrap_or("OK").to_string() }).await
        }
        "Abort" => {
            let r: pb::vllm::AbortRequest = read(&body)?;
            abort(call, &r.request_ids);
            call.say(&pb::Seen {}).await
        }
        "GetModelInfo" => model_info(call).await,
        "GetServerInfo" => {
            call.say(&ServerInfo {
                active_requests: figure(ctx, 5).saturating_add(figure(ctx, 6)) as u32,
                is_paused: false,
                uptime_seconds: ctx.rt.info.get().map_or(0.0, |i| (crate::monitor::clock() - i.started).max(0.0)),
                server_type: "glyd-grpc".to_string(),
                data_parallel_size: 1,
                block_size: crate::kv::PAGE as i32,
                max_num_seqs: ctx.rt.info.get().map_or(0, |i| i.concurrency as i32),
            })
            .await
        }
        "GetLoads" => {
            call.say(&Loads {
                timestamp: rfc3339(now()),
                version: format!("glyd-{}", env!("CARGO_PKG_VERSION")),
                dp_rank_count: 1,
                loads: vec![load_of(ctx)],
                dp_rank_count_verified: true,
            })
            .await
        }
        "GetTokenizer" => tokenizer(call).await,
        "SubscribeKvEvents" => events(call, read(&body)?).await,
        "FlushCache" => Err(Status::unimplemented("the cache is not emptied over gRPC")),
        "StartProfile" | "StopProfile" => Err(Status::unimplemented("there is no profile to take over gRPC: /metrics has the server's figures")),
        _ => Err(no_method(ENGINE, method)),
    }
}
