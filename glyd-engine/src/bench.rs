//! `glyd bench`: one benchmark harness (R8). It puts fixed prompts at fixed concurrencies on an OpenAI-compatible server over HTTP and writes the speed as JSON, `glyd-bench/1` (docs/bench.md).
//!
//!   glyd-engine bench MODEL[:LEVEL] [--suite gate|bar|full|arrive|chat|shared|long|batch | --loads short:1,4k:8,4k+250ms:8,1k*4:8,same4k+250ms:8,talk+4rps:200,...] [--runs 5] [--warmup 1] [--max-tokens 128] [--ctx N] [--out FILE] [--label TEXT]
//!                     [--against URL] [--weights-gib G] [--bandwidth-gbs B] [--port P] [--draft DIR] [--no-draft | --draft-compare] [--eval gsm8k[:N]] [--quality [--quality-ref RESULT.json]]
//!                     [--ttft-ms X] [--itl-ms X] [--rate 4 | 1,2,4 | 1..32 [--requests 100] [--burstiness 1] [--good-share 0.9]] [--seed N]
//!       starts `serve MODEL` of this program (or measures the server at --against, whatever program it is: vLLM, llama.cpp, SGLang) and measures each load: per load, one warm-up round and `runs` rounds
//!       of N simultaneous requests, every prompt different from its first token on (no prefix to share). Time to first token, inter-token latency, decode tokens/s a user and in all, prefill tokens/s,
//!       each as the runs' mean, standard deviation, median and the runs themselves; the peak GPU memory; and the decode rate as a share of the ceiling (the weights' bytes a token over the memory's
//!       bandwidth: the engine's own weights from /v1/glyd/info, else --weights-gib). --draft-compare: the loads measured twice, on a server that drafts and on one with --no-draft, each
//!       load's decode tokens/s a user both ways and their ratio kept (`draft_speedup`, `without_draft`).
//!       Loads of speculative decoding: `--suite draft` (`short` and `edit`, one at a time: a reply that writes the prompt's text out again with a change).
//!       --ttft-ms, --itl-ms: the goodput of each load, its requests a second that met the targets (src/bench/goodput.rs). --rate: the loads' requests sent at a rate by a seeded schedule,
//!       none waiting for an earlier reply, each timed from its moment in the schedule; of several rates, the highest at which enough requests met the targets.
//!   glyd-engine bench --compare BASE.json CAND.json [--history DIR] [--z 3] [--floor 0.003] [--kl-max 0.005] [--synthetic F]
//!       the regression gate: each metric of each load of CAND against BASE's, a regression where it is worse by more than the noise band: z times the measured spread of the runs of both files
//!       (the standard error of two medians) and, where DIR holds earlier results on the same machine, of the medians from one session to another. Exit 0 within the band, 1 a regression, 2 not
//!       decided (a result taken while the GPU was busy). --synthetic F: CAND's speeds scaled by F first (the gate's own test: 0.9 is a 10% slowdown).
//!   glyd-engine bench --bar ENGINE.json[,MORE] OTHER.json[,MORE] [--gpu-name NAME --cc M.m] [--family NAME] [--released DATE] [--stale-ok] [--noise 0.03]
//!       the speed bar: at every load the first server's decode tokens/s (a user and in all) and its time to first token at least the second's (within the noise), its peak
//!       memory lower; a pass says so for the GPU and the family (`--family`, default the file's, else Qwen3). The model measured must have been released within 6 months (`--released`, or the file's):
//!       exit 2 for an older one, unless `--stale-ok`. Exit 0, 1 or 2 (docs/adding-a-gpu.md).

use crate::args::Args;
use crate::ffi::{err, Error, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

mod cluster;
mod goodput;
mod tools;
use goodput::{drawn, Answered, Arrivals, Of, Open, Point, Score, Tally};

pub const SCHEMA: &str = "glyd-bench/1";

// ---- the fixed workload

pub(crate) const WORDS: &str = "river stone market letter garden window engine paper silver winter harbor signal ladder copper meadow lantern bridge orchard compass thunder village canvas anchor forest \
ribbon quartz pepper violet cabin marble kettle falcon summit harvest tunnel mirror saddle velvet crystal ember plains lagoon pigeon ceiling puzzle bottle shadow carpet planet button candle valley hammer \
island jacket cotton rocket temple orange basket";

const TOPICS: [&str; 8] = [
    "how a heat pump works",
    "why the sky is blue",
    "how a compiler turns source into machine code",
    "what makes bread rise",
    "how vaccines train the immune system",
    "why tides have two highs a day",
    "how public-key encryption works",
    "how a bicycle stays upright",
];

pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The tokens a prompt kind is about (None: a short question, or `talk`, whose length is each request's own). `same4k` is the 4k prompt whose notes are the
/// same in every request (`prompt`), and `agent` begins with as many, its tools.
pub(crate) fn kind_tokens(kind: &str) -> Result<Option<usize>> {
    Ok(match kind.strip_prefix("same").filter(|k| !["short", "talk", "agent"].contains(k)).unwrap_or(kind) {
        "short" | "edit" | "talk" => None,
        "1k" => Some(1024),
        "2k" => Some(2048),
        "4k" | "agent" => Some(4096),
        "8k" => Some(8192),
        "16k" => Some(16384),
        "32k" => Some(32768),
        // (a prompt of N tokens, as `plancheck` fills the context a plan allows: 27852t)
        t if t.strip_suffix('t').and_then(|n| n.parse::<usize>().ok()).is_some_and(|n| n >= 64) => t.strip_suffix('t').and_then(|n| n.parse().ok()),
        _ => return err(format!("prompt {kind}: short, edit, talk, agent, 1k, 2k, 4k, 8k, 16k or 32k, same1k to same32k, or NNNt (NNN tokens, 64 or more)")),
    })
}

/// A load's kind: its prompt, the time between the starts of its requests, and the turns of a conversation. `4k+250ms` is 4k prompts, each request begun 250 ms after the one before, so
/// that the later prompts come in while the earlier replies are being written (what a server's round does with both is in the first-token times and the gaps' 99th percentile). `1k*4` is a
/// conversation of 4 turns that begins with the 1k prompt: each later turn sends the conversation so far (the prompts and the replies) and a short question more, as a chat does, so what a
/// server keeps of a prompt it has seen shows in the later turns' first token (`ttft_later_s`) and in the share of prompt tokens found in its cache (`prefix_hit_rate`, a glyd server's).
/// `1k*4+250ms` is both; `4k` alone is one request each, all of them at once. `4k+2rps` is 4k prompts that come at 2 a second by a seeded schedule (`Arrivals`), whatever the server has
/// answered by then; a conversation (`1k*4+2rps`) begins so, and its later turns follow its replies.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Kind<'a> {
    prompt: &'a str,
    /// Each request says that its reply is not guessed ahead (`plain/short`: `glyd tune`'s, which times a server both ways).
    plain: bool,
    gap: Duration,
    turns: usize,
    arrivals: Option<Arrivals>,
}

/// What stands before a kind whose requests are not to be guessed ahead (`Kind::plain`).
const PLAIN: &str = "plain/";

fn kind_parts(kind: &str) -> Result<Kind<'_>> {
    let bad = || {
        Error(format!("prompt {kind}: KIND, KIND+GAPms (as 4k+250ms), KIND+RATErps (as 4k+2rps, or 4k+2rps~0.5 for bursts), KIND*TURNS (as 1k*4), or KIND*TURNS with either"))
    };
    let (plain, kind) = kind.strip_prefix(PLAIN).map_or((false, kind), |k| (true, k));
    let (rest, gap, arrivals) = match kind.split_once('+') {
        None => (kind, Duration::ZERO, None),
        Some((k, at)) => match at.strip_suffix("ms") {
            Some(gap) => (k, Duration::from_millis(gap.parse::<u64>().ok().filter(|&g| g > 0).ok_or_else(bad)?), None),
            None => (k, Duration::ZERO, Some(Arrivals::parse(at).ok_or_else(bad)?)),
        },
    };
    let (prompt, turns) = match rest.split_once('*') {
        None => (rest, 1),
        Some((k, t)) => (k, t.parse::<usize>().ok().filter(|&t| (2..=64).contains(&t)).ok_or_else(bad)?),
    };
    Ok(Kind { prompt, plain, gap, turns, arrivals })
}

/// A prompt of the kind, different from every other seed's from the first token on. The long ones are random words (about 1.09 tokens a word) and a question that ignores them.
/// A `same` kind (`same4k`): the notes are the same in every request and the question, which is last, is the seed's own: requests that begin alike and end apart, as those
/// of an application with one long system prompt do (what a server shares of a start it has run shows in their first token).
/// `talk` is a question of its own length (`drawn`), as people's are; `agent` is a task that begins with the same tools in every request.
pub fn prompt(kind: &str, seed: u64) -> Result<String> {
    let same = kind.starts_with("same") || kind == "agent";
    Ok(match kind_tokens(kind)? {
        // (an edit: a short program to write out again with one change, most of the reply the prompt's own text, as an editor's requests are)
        None if kind == "edit" => {
            let mut r = Rng(0x2545_F491_4F6C_DD1D ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let words: Vec<&str> = WORDS.split_whitespace().collect();
            let mut w = || words[(r.next() % words.len() as u64) as usize];
            let lines: Vec<String> = (0..12).map(|i| format!("    let {}_{i} = {}(\"{}\", {});", w(), w(), w(), i * 7 + 3)).collect();
            format!(
                "[{seed}] Write this function out again in full, the same in every line but its name, which becomes `renamed`:\n\nfn original() {{\n{}\n}}",
                lines.join("\n")
            )
        }
        None if kind == "talk" => {
            // (what the question and the chat's own marks take is about 30 tokens)
            let of_words = drawn(kind, Of::Prompt, seed, 0).unwrap_or(0).saturating_sub(30);
            let topic = TOPICS[seed as usize % TOPICS.len()];
            match filler(seed, of_words) {
                words if words.is_empty() => format!("[{seed}] Explain {topic} in detail."),
                words => format!("[{seed}] {words}\n\nIgnoring the words above, explain {topic} in detail."),
            }
        }
        None => format!("[{seed}] Explain {}, in detail, in about 300 words.", TOPICS[seed as usize % TOPICS.len()]),
        Some(n) => {
            let body = filler(if same { n as u64 } else { seed }, n.saturating_sub(50));
            let topic = TOPICS[seed as usize % TOPICS.len()];
            if kind == "agent" {
                format!("You work step by step with these tools:\n{body}\n\n[{seed}] Task: find out {topic}. Say what you do first, and why.")
            } else if same {
                format!("Here are some notes:\n{body}\n\n[{seed}] Ignoring the notes, explain {topic}, in detail, in about 300 words.")
            } else {
                format!("[{seed}] Here are some notes:\n{body}\n\nIgnoring the notes, write a long, detailed essay about the history of bridges.")
            }
        }
    })
}

/// Random words of about `tokens` tokens (1.09 a word), the same for the same seed.
fn filler(seed: u64, tokens: usize) -> String {
    let words: Vec<&str> = WORDS.split_whitespace().collect();
    let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1);
    let body: Vec<&str> = (0..(tokens as f64 / 1.09) as usize).map(|_| words[(r.next() % words.len() as u64) as usize]).collect();
    body.join(" ")
}

/// What a conversation of the kind says in its turn `turn` (1: the second), its own for every seed and turn: a short question, or what an agent's tool gave back.
fn next_turn(kind: &str, seed: u64, turn: usize) -> String {
    match drawn(kind, Of::Result, seed, turn) {
        Some(n) => format!(
            "[{seed}.{turn}] The result of that step:\n{}\n\nSay what you do next, and why.",
            filler(seed.wrapping_mul(64).wrapping_add(turn as u64), n)
        ),
        None => format!("[{seed}.{turn}] Say more about the part of that which is least obvious, in about 100 words."),
    }
}

/// A suite's loads, (prompt kind, simultaneous requests).
pub fn suite(name: &str) -> Result<Vec<(String, usize)>> {
    let mk = |kinds: &[&str], concs: &[usize]| kinds.iter().flat_map(|k| concs.iter().map(move |&c| (k.to_string(), c))).collect::<Vec<_>>();
    Ok(match name {
        // what a pull request is held to: decode at 1 and 8 at once, prefill at 1K and 4K
        "gate" => [mk(&["short"], &[1, 8]), mk(&["1k", "4k"], &[1])].concat(),
        // the speed bar's matrix (docs/adding-a-gpu.md)
        "bar" => mk(&["short", "2k", "4k"], &[1, 4, 8]),
        // everything the issue lists: decode at 1, 8, 64 and 256 at once, prefill at 1K, 4K and 32K
        "full" => [mk(&["short"], &[1, 8, 64, 256]), mk(&["1k", "4k", "32k"], &[1])].concat(),
        // prompts that come in while other replies are being written: 8 requests, each begun a while after the one before
        "arrive" => mk(&["short+100ms", "1k+250ms", "4k+500ms"], &[8]),
        // conversations: 4 turns each, alone and 8 at once (a prompt cache's work: the later turns resend what the server has seen)
        // and single requests of the lengths people's have, each its own
        "chat" => mk(&["1k*4", "4k*4", "talk"], &[1, 8]),
        // requests that begin alike (one long start, each its own question), 8 of them 250 ms apart, and 8 conversations of 4 turns that begin so: what a server shares of
        // a start it has run, and whether it holds eight conversations that have 4k tokens in common where it does not hold eight of 4k apart
        // and 8 agents of 8 turns, whose tools are the same 4k and whose later turns bring what a tool gave back
        "shared" => mk(&["same1k+250ms", "same4k+250ms", "same4k*4", "agent*8"], &[8]),
        // long prompts, alone and 4 at once
        "long" => mk(&["16k", "32k"], &[1, 4]),
        // a batch: requests of all lengths handed over at once, more of them than run together (what counts is the tokens a second in all)
        "batch" => mk(&["talk"], &[64, 256]),
        // P20's occupancy check (a datacenter GPU's, 1x H100): one-token decode and batched decode, each load's decode as a share of the ceiling (`pct_of_ceiling`)
        "occupancy" => mk(&["short"], &[1, 8, 32, 64]),
        // speculative decoding's loads (with --draft-compare): a reply alone that writes its own text, and one that writes the prompt's out again with a change
        "draft" => mk(&["short", "edit"], &[1]),
        s => return err(format!("--suite {s}: gate, bar, full, arrive, chat, shared, long, batch, occupancy or draft")),
    })
}

fn parse_loads(s: &str) -> Result<Vec<(String, usize)>> {
    s.split(',')
        .map(|l| {
            let (k, c) = l
                .split_once(':')
                .ok_or_else(|| Error(format!("--loads {l}: PROMPT:CONCURRENCY, as short:8 (or 4k+250ms:8, each request 250 ms after the one before)")))?;
            kind_tokens(kind_parts(k)?.prompt)?;
            Ok((k.to_string(), c.parse::<usize>().ok().filter(|&c| c > 0).ok_or_else(|| Error(format!("--loads {l}: {c} is not a number of requests")))?))
        })
        .collect()
}

// ---- the client

#[derive(Default)]
struct Req {
    /// Its turn in its conversation (0: the first, or the only one).
    turn: usize,
    ttft: Option<f64>,
    tokens: u64,
    prompt_tokens: Option<u64>,
    first: Option<Instant>,
    last: Option<Instant>,
    gaps: Vec<f64>,
    error: Option<String>,
    /// How long after its moment in the schedule it was sent (zero where it has none), and when it ended, whole or failed.
    late: Duration,
    done: Option<Instant>,
}

/// The longest a request of the bench may take.
const LONGEST: Duration = Duration::from_secs(1800);

pub(crate) fn agent() -> crate::net::Client {
    crate::net::Client::new(|b| b.timeout_global(Some(LONGEST)))
}

/// One streamed chat completion of a prompt of the kind (`send`).
fn one(agent: &crate::net::Client, url: &str, model: &str, kind: &str, seed: u64, max_tokens: usize) -> Req {
    match prompt(kind, seed) {
        Ok(content) => converse(agent, url, model, &Talk { kind, seed, turns: 1, max_tokens, content, from: None, plain: false }).pop().unwrap_or_default(),
        Err(e) => Req { error: Some(e.msg), ..Req::default() },
    }
}

/// A conversation to have (`converse`), or one request: one of a single turn.
struct Talk<'a> {
    kind: &'a str,
    seed: u64,
    turns: usize,
    /// The most tokens of a reply; a kind whose replies have lengths of their own (`drawn`) has those, up to this.
    max_tokens: usize,
    /// The first turn's text (`prompt`).
    content: String,
    /// The first turn's moment in the schedule, which its times are taken from (None: from when it is sent).
    from: Option<Instant>,
    /// `Kind::plain`.
    plain: bool,
}

/// A conversation of `turns` turns that begins with a prompt of the kind: each turn sends the messages so far and gets a reply, and the next adds that reply and a text of its
/// own (`next_turn`, different for every seed and turn). The turns' requests in order; a turn that fails ends the conversation there.
fn converse(agent: &crate::net::Client, url: &str, model: &str, talk: &Talk) -> Vec<Req> {
    let mut messages = vec![json!({"role": "user", "content": talk.content})];
    let mut out = Vec::new();
    for turn in 0..talk.turns {
        let mut body = json!({"model": model, "messages": messages, "max_tokens": talk.max_tokens, "temperature": 0, "stream": true,
            "stream_options": {"include_usage": true}, "chat_template_kwargs": {"enable_thinking": false}});
        if let Some(n) = drawn(talk.kind, Of::Reply, talk.seed, turn) {
            // (the reply is as long as was drawn, where the server knows the field, as this one, vLLM and SGLang do)
            body["max_tokens"] = json!(n.min(talk.max_tokens));
            body["ignore_eos"] = json!(true);
        }
        if talk.plain {
            body["draft"] = json!(false);
        }
        let (mut r, reply) = send(agent, url, &body, talk.from.filter(|_| turn == 0));
        r.turn = turn;
        let failed = r.error.is_some();
        out.push(r);
        if failed {
            break;
        }
        messages.push(json!({"role": "assistant", "content": reply}));
        messages.push(json!({"role": "user", "content": next_turn(talk.kind, talk.seed, turn + 1)}));
    }
    out
}

/// One streamed chat completion, `body`: the time to the first content from `from` (None: from now), each gap between chunks, the tokens (the server's usage, else the chunks); and the
/// reply's text. A stream that says an error or stops before the reply is said to have ended is a request that failed, however much of it came.
fn send(agent: &crate::net::Client, url: &str, body: &Value, from: Option<Instant>) -> (Req, String) {
    let mut out = Req::default();
    let mut text = String::new();
    let sent = Instant::now();
    let t0 = from.unwrap_or(sent);
    out.late = sent.saturating_duration_since(t0);
    let mut resp = match agent.post(&format!("{url}/v1/chat/completions")).and_then(|r| r.header("Content-Type", "application/json").send(body.to_string())) {
        Ok(r) => r,
        Err(e) => {
            out.error = Some(e.to_string());
            out.done = Some(Instant::now());
            return (out, text);
        }
    };
    let (mut chunks, mut usage_tokens, mut ended) = (0u64, None, false);
    for line in BufReader::new(resp.body_mut().as_reader()).lines() {
        let Ok(line) = line else {
            out.error = Some("the stream broke".into());
            break;
        };
        let Some(data) = line.trim().strip_prefix("data:") else { continue };
        let data = data.trim();
        if data == "[DONE]" || data.is_empty() {
            ended |= !data.is_empty();
            continue;
        }
        let Ok(d) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(e) = d.get("error").filter(|e| !e.is_null()) {
            out.error = Some(e["message"].as_str().map_or_else(|| e.to_string(), str::to_string));
            break;
        }
        ended |= d["choices"][0]["finish_reason"].is_string();
        if let Some(u) = d.get("usage").filter(|u| !u.is_null()) {
            usage_tokens = u["completion_tokens"].as_u64();
            out.prompt_tokens = u["prompt_tokens"].as_u64();
        }
        let delta = &d["choices"][0]["delta"];
        text.push_str(delta["content"].as_str().unwrap_or(""));
        if ["content", "reasoning_content", "reasoning"].iter().any(|k| delta[*k].as_str().is_some_and(|s| !s.is_empty())) {
            let now = Instant::now();
            if let Some(l) = out.last {
                out.gaps.push(now.duration_since(l).as_secs_f64());
            }
            out.first.get_or_insert(now);
            out.last = Some(now);
            chunks += 1;
        }
    }
    out.tokens = usage_tokens.unwrap_or(chunks);
    out.ttft = out.first.map(|f| f.duration_since(t0).as_secs_f64());
    if out.first.is_none() && out.error.is_none() {
        out.error = Some("no content came".into());
    }
    if !ended && out.error.is_none() {
        out.error = Some("the stream stopped before the reply had ended".into());
    }
    out.done = Some(Instant::now());
    (out, text)
}

/// A figure of each round that has it.
fn col_of(rs: &[Round], f: &dyn Fn(&Round) -> Option<f64>) -> Vec<f64> {
    rs.iter().filter_map(f).collect()
}

fn median(xs: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 })
}

fn percentile(xs: &[f64], p: f64) -> Option<f64> {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[((v.len() - 1) as f64 * p).round() as usize])
}

/// The runs' figures as the file keeps them: mean, sample standard deviation, median, smallest, largest and the runs.
pub fn stats(runs: &[f64]) -> Value {
    let n = runs.len() as f64;
    let mean = runs.iter().sum::<f64>() / n.max(1.0);
    let sd = if runs.len() > 1 { (runs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() } else { 0.0 };
    let round = |x: f64| (x * 1e6).round() / 1e6;
    json!({"mean": round(mean), "sd": round(sd), "median": round(median(runs).unwrap_or(f64::NAN)),
        "min": round(runs.iter().cloned().fold(f64::INFINITY, f64::min)), "max": round(runs.iter().cloned().fold(f64::NEG_INFINITY, f64::max)),
        "runs": runs.iter().map(|&x| round(x)).collect::<Vec<_>>()})
}

/// One round of `n` requests (at once, or one after another: `kind_parts`): (time to first token, decode tokens/s, mean gap in ms, the gaps' 99th percentile in ms, all users' tokens after the first over the span, prompt tokens/s, requests that failed, prompt tokens).
struct Round {
    /// The first token of the requests that are a first turn (or the only one), and of the later turns of a conversation (None where the load has none).
    ttft: Option<f64>,
    ttft_later: Option<f64>,
    decode: Option<f64>,
    itl: Option<f64>,
    itl_p99: Option<f64>,
    agg: Option<f64>,
    prefill: Option<f64>,
    errors: usize,
    prompt_tokens: Option<f64>,
    tally: Tally,
    /// The tokens its replies have together.
    tokens: u64,
}

/// The `n` requests of a round, in the order they are begun: at once, each `gap` after the one before, or by the schedule of their rate (`kind_parts`); and when the round began. A request
/// is begun at its moment whatever the ones before it wait for. One of a schedule is timed from that moment, not from when this program got to send it; the others from when they are sent.
fn requests(agent: &crate::net::Client, url: &str, model: &str, kind: &str, n: usize, seed: &mut u64, max_tokens: usize) -> (Vec<Req>, Instant) {
    let failed = |e: String| vec![Req { error: Some(e), ..Req::default() }];
    let k = kind_parts(kind).unwrap_or(Kind { prompt: kind, plain: false, gap: Duration::ZERO, turns: 1, arrivals: None });
    // (the texts are made before the clock starts: a long one takes longer to make than a short gap)
    let texts: Vec<(u64, Result<String>)> = (0..n)
        .map(|_| {
            *seed += 1;
            (*seed, prompt(k.prompt, *seed))
        })
        .collect();
    let moments: Vec<Duration> = match k.arrivals {
        Some(a) => goodput::schedule(n, a, *seed).into_iter().map(Duration::from_secs_f64).collect(),
        None => (0..n as u32).map(|i| k.gap * i).collect(),
    };
    let began = Instant::now();
    let reqs = std::thread::scope(|s| {
        let hs: Vec<_> = texts
            .into_iter()
            .zip(moments)
            .map(|((seed, text), at)| {
                let at = began + at;
                std::thread::sleep(at.saturating_duration_since(Instant::now()));
                let from = k.arrivals.map(|_| at);
                std::thread::Builder::new().spawn_scoped(s, move || match text {
                    Ok(content) => converse(agent, url, model, &Talk { kind: k.prompt, seed, turns: k.turns, max_tokens, content, from, plain: k.plain }),
                    Err(e) => failed(e.msg),
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| match h {
                Ok(h) => h.join().unwrap_or_else(|_| failed("the client's thread failed".into())),
                Err(e) => failed(format!("the client could not start a thread for it: {e}")),
            })
            .collect()
    });
    (reqs, began)
}

fn round(agent: &crate::net::Client, url: &str, model: &str, kind: &str, n: usize, seed: &mut u64, max_tokens: usize) -> Round {
    let (reqs, began) = requests(agent, url, model, kind, n, seed, max_tokens);
    let parts = kind_parts(kind).ok();
    // (requests begun one after another: their prompts are not one pass, and prompt tokens over the slowest first token is no rate)
    let at_once = parts.is_some_and(|k| k.gap.is_zero() && k.turns == 1 && k.arrivals.is_none());
    let ok: Vec<&Req> = reqs.iter().filter(|r| r.error.is_none() && r.ttft.is_some()).collect();
    let tps = |r: &Req| match (r.first, r.last) {
        (Some(f), Some(l)) if l > f && r.tokens > 1 => Some((r.tokens - 1) as f64 / l.duration_since(f).as_secs_f64()),
        _ => None,
    };
    let decode: Vec<f64> = ok.iter().filter_map(|r| tps(r)).collect();
    let gaps: Vec<f64> = ok.iter().flat_map(|r| r.gaps.iter().copied()).collect();
    let span = match (ok.iter().filter_map(|r| r.first).min(), ok.iter().filter_map(|r| r.last).max()) {
        (Some(f), Some(l)) if l > f => Some(l.duration_since(f).as_secs_f64()),
        _ => None,
    };
    let after_first: u64 = ok.iter().map(|r| r.tokens.saturating_sub(1)).sum();
    let prompt_total: Option<u64> = ok.iter().map(|r| r.prompt_tokens).sum();
    let answered = ok.iter().map(|r| Answered {
        ttft_ms: r.ttft.unwrap_or(0.0) * 1000.0,
        itl_ms: r.first.zip(r.last).filter(|_| r.tokens > 1).map(|(f, l)| l.duration_since(f).as_secs_f64() * 1000.0 / (r.tokens - 1) as f64),
        tokens: r.tokens,
        prompt_tokens: r.prompt_tokens,
    });
    let tally = Tally {
        asked: n * parts.map_or(1, |k| k.turns),
        answered: answered.collect(),
        seconds: reqs.iter().filter_map(|r| r.done).max().map_or(0.0, |d| d.duration_since(began).as_secs_f64()),
        late_ms: reqs.iter().map(|r| r.late.as_secs_f64() * 1000.0).fold(0.0, f64::max),
    };
    let slowest_first = ok.iter().filter_map(|r| r.ttft).fold(f64::NEG_INFINITY, f64::max);
    Round {
        ttft: median(&ok.iter().filter(|r| r.turn == 0).filter_map(|r| r.ttft).collect::<Vec<_>>()),
        ttft_later: median(&ok.iter().filter(|r| r.turn > 0).filter_map(|r| r.ttft).collect::<Vec<_>>()),
        decode: median(&decode),
        itl: median(&decode).map(|t| 1000.0 / t),
        itl_p99: percentile(&gaps, 0.99).map(|g| g * 1000.0),
        agg: span.map(|s| after_first as f64 / s),
        prefill: prompt_total.filter(|_| at_once && slowest_first.is_finite() && slowest_first > 0.0).map(|p| p as f64 / slowest_first),
        errors: reqs.len() - ok.len(),
        prompt_tokens: median(&ok.iter().filter_map(|r| r.prompt_tokens.map(|p| p as f64)).collect::<Vec<_>>()),
        tally,
        tokens: ok.iter().map(|r| r.tokens).sum(),
    }
}

// ---- the machine

fn smi(query: &str) -> Option<String> {
    let o = Command::new("nvidia-smi").args([&format!("--query-gpu={query}"), "--format=csv,noheader,nounits"]).stderr(Stdio::null()).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").trim().to_string())
}

fn num_of(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok()
}

/// A GPU's memory read rate by its spec sheet, GB/s, by its name and memory (None where the table does not know it: --bandwidth-gbs).
pub fn spec_bandwidth(name: &str, memory_mib: f64) -> Option<f64> {
    let n = name.to_uppercase();
    let has = |w: &str| n.split(|c: char| !c.is_alphanumeric()).any(|x| x == w);
    let pair = |a: &str, b: &str| has(a) && has(b);
    Some(if pair("4080", "SUPER") {
        736.0
    } else if has("4090") {
        1008.0
    } else if has("4080") {
        716.8
    } else if has("5090") {
        1792.0
    } else if has("3090") {
        if has("TI") {
            1008.0
        } else {
            936.0
        }
    // (the consumer cards of P20's tiers, 8 to 32 GB: a name's more specific words first)
    } else if pair("4070", "TI") && has("SUPER") {
        672.0
    } else if has("4070") {
        504.2
    } else if has("4060") {
        if has("TI") {
            288.0
        } else {
            272.0
        }
    } else if has("5080") {
        960.0
    } else if has("5070") {
        if has("TI") {
            896.0
        } else {
            672.0
        }
    } else if pair("5060", "TI") || pair("3060", "TI") || has("3070") || has("A4000") {
        448.0
    } else if has("3060") {
        360.0
    } else if has("3080") {
        if memory_mib > 11_000.0 {
            912.0
        } else {
            760.0
        }
    // (the datacenter cards of the occupancy check: H100 SXM's HBM3, PCIe's HBM2e, NVL's 94 GB; H200's HBM3e)
    } else if has("H200") {
        4800.0
    } else if has("H100") {
        if has("PCIE") {
            2039.0
        } else if has("NVL") {
            3938.0
        } else {
            3352.0
        }
    } else if has("L40S") {
        864.0
    } else if has("L4") {
        300.0
    } else if has("A10") {
        600.0
    } else if has("A100") {
        if memory_mib > 50_000.0 {
            2039.0
        } else {
            1555.0
        }
    } else {
        return None;
    })
}

pub(crate) fn machine() -> Value {
    let q = smi("name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,power.limit,compute_cap").unwrap_or_default();
    let f: Vec<&str> = q.split(',').map(str::trim).collect();
    let get = |i: usize| f.get(i).copied().unwrap_or("");
    let cpu = crate::os::cpu_name();
    json!({"gpu": get(0), "driver": get(1), "memory_mib": num_of(get(2)), "max_sm_mhz": num_of(get(3)), "max_mem_mhz": num_of(get(4)), "power_limit_w": num_of(get(5)), "compute_capability": get(6),
        "cpu": cpu, "cpu_threads": std::thread::available_parallelism().map(|n| n.get()).ok(), "os": std::env::consts::OS, "arch": std::env::consts::ARCH})
}

/// The GPU as it is now: used memory (MiB), utilization (%), the SM and memory clocks (MHz), the computer's one-minute load.
fn gpu_now() -> Value {
    let q = smi("memory.used,utilization.gpu,clocks.sm,clocks.mem").unwrap_or_default();
    let f: Vec<Option<f64>> = q.split(',').map(num_of).collect();
    let g = |i: usize| f.get(i).copied().flatten();
    let load = std::fs::read_to_string("/proc/loadavg").ok().and_then(|t| t.split_whitespace().next().and_then(num_of));
    json!({"memory_used_mib": g(0), "utilization_pct": g(1), "sm_mhz": g(2), "mem_mhz": g(3), "load_1m": load})
}

/// Peak GPU memory (MiB) while it runs.
struct Peak {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    peak: std::sync::Arc<std::sync::atomic::AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Peak {
    fn start() -> Peak {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        let (stop, peak) = (std::sync::Arc::new(AtomicBool::new(false)), std::sync::Arc::new(AtomicU64::new(0)));
        let (s, p) = (stop.clone(), peak.clone());
        let handle = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                if let Some(m) = smi("memory.used").and_then(|x| num_of(&x)) {
                    p.fetch_max(m as u64, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        Peak { stop, peak, handle: Some(handle) }
    }

    fn finish(mut self) -> u64 {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            h.join().ok();
        }
        self.peak.load(std::sync::atomic::Ordering::Relaxed)
    }
}

// ---- the server

pub(crate) struct Server {
    child: Child,
    pub(crate) url: String,
    /// The key it was started with, made for this run: no other program of this computer is answered.
    key: String,
    /// The directory of this run's server log (private to this run, removed with the server).
    dir: std::path::PathBuf,
}

impl Server {
    /// A client that sends its key, whose requests take `most` at the longest.
    fn client(&self, most: Duration) -> crate::net::Client {
        crate::net::Client::new(move |b| b.timeout_global(Some(most))).with_key(Some(self.key.clone()))
    }

    /// `agent` for this server.
    pub(crate) fn agent(&self) -> crate::net::Client {
        self.client(LONGEST)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.child.kill().ok();
        #[cfg(unix)]
        tie::watch(0);
        self.child.wait().ok();
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// The server ends with the bench, however the bench ends: a return or an error drops it (`Drop`); SIGINT, SIGTERM or SIGHUP (Ctrl-C, `timeout`, a closed terminal) kill it before the
/// bench leaves; and on Linux the kernel kills it once the bench's thread that started it is gone, a SIGKILL of the bench too. (Benches ended by `timeout` left their servers running,
/// holding the GPU's memory.)
#[cfg(unix)]
mod tie {
    use std::sync::atomic::{AtomicI32, Ordering};
    static SERVER: AtomicI32 = AtomicI32::new(0);
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn kill(pid: i32, sig: i32) -> i32;
        fn _exit(code: i32) -> !;
    }
    extern "C" fn on_signal(sig: i32) {
        let pid = SERVER.load(Ordering::Relaxed);
        // SAFETY: async-signal-safe calls only (kill and _exit).
        unsafe {
            if pid > 0 {
                kill(pid, 9);
            }
            _exit(128 + sig)
        }
    }

    /// The child `cmd` starts is killed when the thread that starts it ends (Linux: its parent-death signal, SIGKILL, set before it runs the program).
    pub fn on_exit(cmd: &mut std::process::Command) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            extern "C" {
                fn prctl(option: i32, ...) -> i32;
                fn getppid() -> i32;
            }
            let parent = std::process::id() as i32;
            // SAFETY: between the fork and the exec only async-signal-safe calls: prctl, getppid, _exit.
            unsafe {
                cmd.pre_exec(move || {
                    // (PR_SET_PDEATHSIG; a parent gone before it took hold: the child ends now)
                    if prctl(1, 9u64, 0u64, 0u64, 0u64) != 0 || getppid() != parent {
                        _exit(1);
                    }
                    Ok(())
                });
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = cmd;
    }

    /// The server's process, killed on SIGINT, SIGTERM or SIGHUP of the bench (0: none now).
    pub fn watch(pid: u32) {
        SERVER.store(pid as i32, Ordering::Relaxed);
        if pid > 0 {
            for sig in [1, 2, 15] {
                // SAFETY: the handler makes async-signal-safe calls only.
                unsafe { signal(sig, on_signal as *const () as usize) };
            }
        }
    }
}

/// A directory of this run alone (the process and the time in its name, made new, 0700 where the system has modes): a name another user could have made first is an error, not a place to write.
fn private_dir() -> Result<std::path::PathBuf> {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("glyd-bench-{}-{nanos}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| Error(e.to_string()))?;
    }
    Ok(dir)
}

/// Whether another process was on the GPU before a run: its median utilization past 10%, or more memory in use than a desktop takes
/// (`used_mib` past 2,500). Where the server measured is one that was already running (`outside`: --against), the memory in use is that
/// server's own model and says nothing: only the utilization counts.
fn busy_before(utilization_pct: Option<f64>, used_mib: f64, outside: bool) -> bool {
    utilization_pct.is_some_and(|u| u > 10.0) || (!outside && used_mib > 2500.0)
}

/// `serve MODEL` of this program on a port of its own, up when /v1/models answers (the first start downloads and packs the model).
pub(crate) fn start_server(model: &str, a: &Args, users: usize) -> Result<Server> {
    // (with no --port the server binds a port of the system's choosing itself (`--port 0`) and says it in its log: no port is chosen here and let go, which
    // another program could take before the server, and be sent the prompts, #1295)
    let port = match a.flag("port") {
        Some(p) => p.parse::<u16>().map_err(|_| Error(format!("--port {p}: not a port")))?,
        None => 0,
    };
    let exe = std::env::current_exe().map_err(|e| Error(e.to_string()))?;
    let dir = private_dir()?;
    let log = dir.join("server.log");
    let out = std::fs::OpenOptions::new().write(true).create_new(true).open(&log).map_err(|e| Error(format!("{}: {e}", log.display())))?;
    let mut cmd = Command::new(exe);
    // (the bench is its server's one caller: the server may tell what its prompts found in the cache, for `prefix_hit_rate`)
    cmd.env("GLYD_ENGINE_CACHED_USAGE", "1");
    cmd.args(["serve", model, "--host", "127.0.0.1", "--port", &port.to_string()]);
    // (the flags of the bench that are its server's too: `serve` refuses one it does not take)
    for f in ["ctx", "context", "draft", "expert-cache", "host-memory"] {
        if let Some(v) = a.flag(f) {
            cmd.args([format!("--{f}"), v.to_string()]);
        }
    }
    // (the server's places for requests at once: its default of 4 would make 8 at once 4 and 4 waiting; the most the loads ask for, at most the 8 it takes)
    cmd.args(["--users".to_string(), a.flag("users").map_or(users.to_string(), str::to_string)]);
    if a.has("no-draft") {
        // (speculative decoding off, the draft model's and prompt lookup's: the decode rate is then the weights' bytes over the bandwidth, which the ceiling is)
        cmd.arg("--no-draft");
    }
    up(cmd, model, port, dir, out)
}

/// The server that `cmd` starts for `model`, its words going to `out` (the log in `dir`), once it answers. `port`: 0 where the system chooses it.
fn up(mut cmd: Command, model: &str, mut port: u16, dir: std::path::PathBuf, out: std::fs::File) -> Result<Server> {
    let log = dir.join("server.log");
    // (a key of this run's own, in the child's environment, where no other account and no list of processes shows it; the person's own is not for it)
    let key = crate::service::random_hex(16);
    cmd.env("GLYD_API_KEY", &key).env_remove("VLLM_API_KEY");
    #[cfg(unix)]
    tie::on_exit(&mut cmd);
    let child = cmd
        .stdout(Stdio::from(out.try_clone().map_err(|e| Error(e.to_string()))?))
        .stderr(Stdio::from(out))
        .spawn()
        .map_err(|e| Error(format!("serve: {e}")))?;
    #[cfg(unix)]
    tie::watch(child.id());
    let mut server = Server { child, url: format!("http://127.0.0.1:{port}"), key, dir };
    let probe = server.client(Duration::from_secs(10));
    let up = Instant::now();
    loop {
        if port == 0 {
            // (the port the server bound, once its log says it; until then there is nothing to ask)
            match crate::service::served_port(&std::fs::read_to_string(&log).unwrap_or_default()) {
                Some(p) => {
                    port = p;
                    server.url = format!("http://127.0.0.1:{p}");
                }
                None => {
                    if let Ok(Some(status)) = server.child.try_wait() {
                        let tail: String = std::fs::read_to_string(&log)
                            .unwrap_or_default()
                            .lines()
                            .rev()
                            .take(8)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .collect::<Vec<_>>()
                            .join("\n");
                        return err(format!("serve {model} stopped ({status}):\n{tail}"));
                    }
                    if up.elapsed() > Duration::from_secs(1800) {
                        return err(format!("serve {model}: not up after 30 minutes (log: {})", log.display()));
                    }
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }
            }
        }
        if let Ok(Some(status)) = server.child.try_wait() {
            let tail: String =
                std::fs::read_to_string(&log).unwrap_or_default().lines().rev().take(8).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
            return err(format!("serve {model} stopped ({status}):\n{tail}"));
        }
        if probe.get(&format!("{}/v1/models", server.url)).and_then(|r| r.call()).is_ok() {
            return Ok(server);
        }
        if up.elapsed() > Duration::from_secs(1800) {
            return err(format!("serve {model}: not up after 30 minutes (log: {})", log.display()));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// One setup of a model, served for `glyd tune`: started with the flags of `serve` it is given and nothing of the config file's or the environment's, which have been read into them.
pub(crate) struct Tried {
    server: Server,
    agent: crate::net::Client,
    model: String,
    seed: u64,
}

impl Tried {
    pub(crate) fn start(model: &str, flags: &[(String, Option<String>)]) -> Result<Tried> {
        let exe = std::env::current_exe().map_err(|e| Error(e.to_string()))?;
        let dir = private_dir()?;
        let log = dir.join("server.log");
        let out = std::fs::OpenOptions::new().write(true).create_new(true).open(&log).map_err(|e| Error(format!("{}: {e}", log.display())))?;
        let mut cmd = Command::new(exe);
        // (what the environment and the config file say of a server is in `flags`, where it is for this one: `tune::PASSED`)
        for f in crate::cmdtable::FLAGS {
            cmd.env_remove(f.env());
        }
        cmd.args(["serve", model, "--config", "none", "--host", "127.0.0.1", "--port", "0"]);
        for (name, value) in flags {
            cmd.arg(format!("--{name}"));
            cmd.args(value);
        }
        let server = up(cmd, model, 0, dir, out)?;
        let agent = server.agent();
        let named = get_json_by(&agent, &format!("{}/v1/models", server.url)).and_then(|v| v["data"][0]["id"].as_str().map(str::to_string));
        let model = named.ok_or_else(|| Error("the server lists no model".into()))?;
        let mut t = Tried { server, agent, model, seed: 1000 };
        // (kernels, graphs and the server's own caches, before anything is timed)
        t.speed("short", 1, 32, false, false);
        Ok(t)
    }

    /// What a round of `n` requests of the kind `kind` came to in tokens a second: of one reply from its first token on, or, `whole`, all the tokens over all the time, the prompts'
    /// reading in it. None: a request failed, or wrote too little to say.
    /// `plain`: the replies are not guessed ahead, whatever the server does by itself.
    pub(crate) fn speed(&mut self, kind: &str, n: usize, max_tokens: usize, whole: bool, plain: bool) -> Option<f64> {
        let kind = if plain { format!("{PLAIN}{kind}") } else { kind.to_string() };
        let r = round(&self.agent, &self.server.url, &self.model, &kind, n, &mut self.seed, max_tokens);
        if r.errors > 0 {
            return None;
        }
        if whole { Some(r.tokens as f64 / r.tally.seconds) } else { r.decode }.filter(|x| x.is_finite() && *x > 0.0)
    }

    /// Whether its replies are guessed ahead at all, by what it said as it loaded: a model may have nothing to guess by.
    pub(crate) fn drafts(&self) -> bool {
        let said = std::fs::read_to_string(self.server.dir.join("server.log")).unwrap_or_default();
        !said.lines().any(|l| l.starts_with("Not drafted:"))
    }

    /// The prompts of the round after this one are those of the first round again, so that every setup is asked the same.
    pub(crate) fn again(&mut self, seed: u64) {
        self.seed = seed;
    }
}

/// What other programs do on this computer now, in a second of looks at it: how busy the graphics card and the processor are, of 100, and the MiB of the card's memory in use.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Others {
    pub card: f64,
    pub cpu: f64,
    pub used_mib: f64,
}

pub(crate) fn others_now() -> Others {
    let from = cpu_times();
    let looks: Vec<Value> = (0..5)
        .map(|i| {
            std::thread::sleep(Duration::from_millis(if i == 0 { 0 } else { 300 }));
            gpu_now()
        })
        .collect();
    let of = |k: &str| median(&looks.iter().filter_map(|l| l[k].as_f64()).collect::<Vec<_>>()).unwrap_or(0.0);
    let cpu = from.zip(cpu_times()).map_or(0.0, |(a, b)| cpu_share(a, b));
    Others { card: of("utilization_pct"), cpu, used_mib: of("memory_used_mib") }
}

/// The processor's time since it started, busy and in all (Linux: the first line of /proc/stat, whose fourth and fifth numbers are its idle time).
fn cpu_times() -> Option<(u64, u64)> {
    cpu_line(std::fs::read_to_string("/proc/stat").ok()?.lines().next()?)
}

fn cpu_line(line: &str) -> Option<(u64, u64)> {
    let of: Vec<u64> = line.strip_prefix("cpu ")?.split_whitespace().filter_map(|x| x.parse().ok()).take(8).collect();
    let all: u64 = of.iter().sum();
    (of.len() >= 5).then(|| (all - of[3] - of[4], all))
}

fn cpu_share(from: (u64, u64), to: (u64, u64)) -> f64 {
    let all = to.1.saturating_sub(from.1);
    if all == 0 {
        return 0.0;
    }
    to.0.saturating_sub(from.0) as f64 * 100.0 / all as f64
}

/// The JSON at `url`, asked for with the key of `agent` where it has one.
pub(crate) fn get_json_by(agent: &crate::net::Client, url: &str) -> Option<Value> {
    let mut r = agent.get(url).and_then(|r| r.call()).ok()?;
    serde_json::from_str(&r.body_mut().read_to_string().ok()?).ok()
}

fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// What says how a running server is spoken to means nothing for one the bench starts: said, not passed over.
fn only_against(a: &Args) -> Result<()> {
    if a.has("against") {
        return Ok(());
    }
    let one = [("--api-key-env", a.has("api-key-env")), ("--own-glyd", a.has("own-glyd")), ("--send-key-over-http", a.has("send-key-over-http"))];
    match one.iter().find(|f| f.1) {
        Some((name, _)) => err(format!("{name} is for a server that is running: give its address with --against URL")),
        None => Ok(()),
    }
}

/// `--own-glyd`: the Glyd of this account at `url`, on this computer. The key is sent to a program that has proved itself on that connection.
fn own_glyd(url: &str) -> Result<std::sync::Arc<crate::service::OwnGlyd>> {
    let at: std::net::SocketAddr = url
        .strip_prefix("http://")
        .and_then(|a| a.parse().ok())
        .filter(|a: &std::net::SocketAddr| a.ip().is_loopback())
        .ok_or_else(|| Error("--own-glyd: --against is then http://127.0.0.1:PORT, a Glyd on this computer".into()))?;
    crate::service::OwnGlyd::at(at).map(std::sync::Arc::new).map_err(Error)
}

// ---- the measurement

pub(crate) fn git_sha() -> Option<String> {
    std::env::var("GITHUB_SHA").ok().map(|s| s.chars().take(10).collect()).or_else(|| {
        Command::new("git")
            .args(["rev-parse", "--short=10", "HEAD"])
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    })
}

/// The users the server this program starts is asked to take: `--users N`, else the most a load sends at once, up to the scheduler's own limit (`sched::MAX_USERS`,
/// which `serve` refuses past). What its plan holds of them is the server's to say (/v1/glyd/info `limits.concurrency`: `held_note`). (It was the most a load sends
/// up to 8, the old limit of a step's rows: 64 at once ran 8 and queued the rest.)
fn users_asked(a: &Args, loads: &[(String, usize)]) -> Result<usize> {
    let most = loads.iter().map(|l| l.1).max().unwrap_or(1).min(crate::sched::MAX_USERS);
    match a.flag("users") {
        Some(u) => u.parse::<usize>().ok().filter(|&u| u > 0).ok_or_else(|| Error(format!("--users {u}: a number of sequences at once"))),
        None => Ok(most),
    }
}

/// Where the server runs fewer at once than a load sends (`concurrency`, its /v1/glyd/info `limits.concurrency`): what to say, as the rest wait in its queue.
fn held_note(most: usize, concurrency: Option<usize>) -> Option<String> {
    concurrency.filter(|&c| c < most).map(|c| {
        format!("the server runs {c} requests at once (what its plan holds), and a load sends up to {most}: the others wait in its queue, and their first token with them")
    })
}

/// `bench MODEL ...`: see the top of this file. Prints the table, writes --out.
pub fn measure(a: &Args) -> Result<()> {
    // (--draft-compare: every load measured on a server that drafts, then on one started with --no-draft; the second's cells and each load's speedup kept in the first's result)
    let result = if a.has("draft-compare") {
        if a.has("against") || a.has("no-draft") {
            return err("--draft-compare starts this program's server twice, with speculative decoding and with --no-draft: not with --against or --no-draft");
        }
        if a.flag("rate").is_some_and(|r| r.contains("..")) {
            return err("--draft-compare measures the same loads twice, and a search (--rate LO..HI) finds its own: name the rates, as --rate 1,2,4");
        }
        let mut on = measure_one(a)?;
        let mut plain = a.clone();
        plain.flags.push(("no-draft".to_string(), None));
        let mut off = measure_one(&plain)?;
        let speedup = draft_speedup(&on["cells"], &off["cells"]);
        if !a.has("quiet") {
            eprintln!("{:<12} {:>18} {:>18} {:>8}", "load", "decode tok/s draft", "decode tok/s none", "speedup");
            for c in speedup.as_array().into_iter().flatten() {
                let n = |k: &str| c[k].as_f64().map_or("-".to_string(), |v| format!("{v:.2}"));
                eprintln!(
                    "{:<12} {:>18} {:>18} {:>8}",
                    format!("{} x{}", c["prompt"].as_str().unwrap_or(""), c["conc"]),
                    n("draft"),
                    n("no_draft"),
                    n("speedup")
                );
            }
        }
        on["without_draft"] = json!({"cells": off["cells"].take(), "peak_mib": off["peak_mib"].take(), "contention": off["contention"].take()});
        on["draft_speedup"] = speedup;
        on
    } else {
        measure_one(a)?
    };
    match a.flag("out") {
        Some(f) => std::fs::write(f, serde_json::to_string_pretty(&result).unwrap_or_default() + "\n").map_err(|e| Error(format!("{f}: {e}")))?,
        None => println!("{}", serde_json::to_string_pretty(&result).unwrap_or_default()),
    }
    Ok(())
}

/// Each load's median decode tokens/s a user with speculative decoding (`on`'s cells) and without (`off`'s), and their ratio: `draft_speedup` of a
/// `--draft-compare` result.
pub fn draft_speedup(on: &Value, off: &Value) -> Value {
    let med = |c: &Value| c["decode_tps_per_user"]["median"].as_f64();
    let rows: Vec<Value> = on
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| {
            let other = off.as_array().into_iter().flatten().find(|o| o["prompt"] == c["prompt"] && o["conc"] == c["conc"]);
            let (d, n) = (med(c), other.and_then(med));
            json!({"prompt": c["prompt"], "conc": c["conc"], "draft": d, "no_draft": n,
                "speedup": d.zip(n).filter(|(_, n)| *n > 0.0).map(|(d, n)| (d / n * 1000.0).round() / 1000.0)})
        })
        .collect();
    Value::Array(rows)
}

/// One measurement of the loads (`measure`'s): the result as JSON.
fn measure_one(a: &Args) -> Result<Value> {
    let against = a.flag("against").map(|u| u.trim_end_matches('/').to_string());
    let model_arg = a.pos.get(1).map(String::as_str);
    if against.is_none() && model_arg.is_none() {
        return err("bench MODEL[:LEVEL] (this program's `serve` is measured), or bench --against URL (any OpenAI-compatible server)");
    }
    only_against(a)?;
    let evals = evals(a.flag("eval"))?;
    let mut loads = match a.flag("loads") {
        Some(l) => parse_loads(l)?,
        None => suite(a.flag("suite").unwrap_or("gate"))?,
    };
    let open = Open::of(a, &mut loads)?;
    // (a round of requests at a rate is as long as the requests over the rate, and holds enough of them to say what they met: one)
    let (runs, warmup, max_tokens): (usize, usize, usize) = (a.num("runs", if open.rated() { 1 } else { 5 })?, a.num("warmup", 1)?, a.num("max-tokens", 128)?);
    let first_seed: u64 = a.num("seed", 1000)?;
    if runs == 0 {
        return err("--runs 0");
    }
    let machine = machine();
    // (the GPU as it is before the server starts, five looks 0.3 s apart: busy where its median utilization is past 10%, or more than a desktop's memory is used: another process on it.
    // With --against the server is already up and the memory in use is its own, so only the utilization can say the GPU is busy: `busy_before`)
    let mut looks: Vec<Value> = Vec::new();
    for i in 0..5 {
        if i > 0 {
            std::thread::sleep(Duration::from_millis(300));
        }
        looks.push(gpu_now());
    }
    let util = median(&looks.iter().filter_map(|l| l["utilization_pct"].as_f64()).collect::<Vec<_>>());
    let before = looks.last().cloned().unwrap_or(Value::Null);
    let idle = before["memory_used_mib"].as_f64().unwrap_or(0.0);
    let busy = busy_before(util, idle, against.is_some());
    let peak = Peak::start();
    let users = users_asked(a, &loads)?;
    let server = match &against {
        Some(_) => None,
        None => Some(start_server(model_arg.unwrap_or(""), a, users)?),
    };
    let url = against.clone().unwrap_or_else(|| server.as_ref().map(|s| s.url.clone()).unwrap_or_default());
    // (the key of a server that asks for one, by the rules `glyd batch --against` has)
    let key = match &server {
        Some(s) => Some(s.key.clone()),
        None => against.as_ref().map(|u| crate::batch::key_for(u, a, &|name| std::env::var(name).ok())).transpose().map_err(Error)?.flatten(),
    };
    let own = a.has("own-glyd").then(|| own_glyd(&url)).transpose()?;
    let client = |most: Duration| match &own {
        Some(own) => crate::net::Client::own(own.clone(), key.as_deref().unwrap_or(""), |b| b.timeout_global(Some(most))),
        None => crate::net::Client::new(move |b| b.timeout_global(Some(most))).with_key(key.clone()),
    };
    // (a connection it did not prove itself on ends the bench)
    let still_own = || own.as_ref().and_then(|o| o.refused()).map_or(Ok(()), |why| err(format!("the bench ends: {why}")));
    let agent = client(LONGEST);
    let get_json = |url: &str| get_json_by(&agent, url);
    let models = get_json(&format!("{url}/v1/models"));
    still_own()?;
    let models = models.ok_or_else(|| Error(format!("{url}/v1/models: no answer")))?;
    let model = a
        .flag("model")
        .map(str::to_string)
        .or_else(|| models["data"][0]["id"].as_str().map(str::to_string))
        .ok_or_else(|| Error("the server lists no model".into()))?;
    let info = get_json(&format!("{url}/v1/glyd/info"));
    let weights = a
        .flag("weights-gib")
        .map(|g| g.parse::<f64>().map(|g| g * (1u64 << 30) as f64))
        .transpose()
        .map_err(|_| Error("--weights-gib: not a number".into()))?
        .or_else(|| info.as_ref().and_then(|i| i["memory"]["weights_bytes"].as_f64()));
    let bandwidth = a
        .flag("bandwidth-gbs")
        .and_then(num_of)
        .or_else(|| spec_bandwidth(machine["gpu"].as_str().unwrap_or(""), machine["memory_mib"].as_f64().unwrap_or(0.0)));
    let ceiling = weights.zip(bandwidth).map(|(w, b)| b * 1e9 / w);
    let cluster = against.as_ref().and_then(|u| cluster::Watch::start(client(Duration::from_secs(5)), own.clone(), u));
    let quiet = a.has("quiet");
    // (what the server runs at once, as its plan holds it: fewer than a load sends, and the rest wait in its queue)
    let concurrency = info.as_ref().and_then(|i| i["limits"]["concurrency"].as_u64()).map(|c| c as usize);
    // (requests that come at a rate are not all there at once: whether they wait is what is measured)
    let at_a_rate = |kind: &str| open.rated() || kind_parts(kind).is_ok_and(|k| k.arrivals.is_some());
    if let Some(n) = held_note(loads.iter().filter(|l| !at_a_rate(&l.0)).map(|l| l.1).max().unwrap_or(1), concurrency) {
        eprintln!("bench: {n}");
    }
    let mut seed = first_seed;
    let wide = if loads.iter().any(|l| at_a_rate(&l.0)) { 24 } else { 12 };
    // (a warm-up that is not a load of the matrix: kernels, graphs and the server's own caches)
    let _ = one(&agent, &url, &model, "short", 0, 16);
    let _ = one(&agent, &url, &model, "1k", 1, 16);
    if !quiet {
        eprintln!(
            "{:<wide$} {:>5} {:>9} {:>14} {:>16} {:>12} {:>12} {:>10}",
            "load", "runs", "prompt", "first token s", "decode tok/s user", "total tok/s", "prefill tok/s", "of ceiling"
        );
    }
    let mut cells = Vec::new();
    // (one load, measured: its cell, and the share of its requests that met the targets)
    let mut measured = |kind: &str, n: usize, warmup: usize| {
        let parts = kind_parts(kind).ok();
        let arrivals = parts.and_then(|k| k.arrivals);
        // (lengths of each request's own, of its prompt or its reply; --max-tokens cuts them where it is given)
        let own_lengths = parts.is_some_and(|k| drawn(k.prompt, Of::Reply, 0, 0).is_some());
        let max_tokens = if own_lengths && !a.has("max-tokens") { usize::MAX } else { max_tokens };
        // (a load at a rate is warmed up by a few of its requests at once, not by waiting for them to come)
        let warm = if arrivals.is_some() { (kind.split('+').next().unwrap_or(kind), n.min(8)) } else { (kind, n) };
        for _ in 0..warmup {
            round(&agent, &url, &model, warm.0, warm.1, &mut seed, max_tokens);
        }
        // (a glyd server's count of prompt tokens run and of those found in its cache, around the measured rounds)
        let counts = || get_json(&format!("{url}/stats")).and_then(|v| Some((v["prompt_tokens"].as_f64()?, v["prefix_hit_tokens"].as_f64()?)));
        let before = counts();
        let from = unix_now();
        // (GLYD_PROF=1, a development build's: the server's GPU profile of the measured rounds alone, src/dynamic/prof.rs; its server's, which has the variable too)
        let prof = || crate::dynamic::prof::on().then(|| get_json(&format!("{url}/v1/glyd/prof?reset=1"))).flatten();
        prof();
        let rs: Vec<Round> = (0..runs).map(|_| round(&agent, &url, &model, kind, n, &mut seed, max_tokens)).collect();
        let measured = [from, unix_now()];
        let score = Score::of(&rs.iter().map(|r| r.tally.clone()).collect::<Vec<_>>(), open.targets);
        let profile = prof();
        let hit_rate = before.zip(counts()).filter(|(b, a)| a.0 > b.0).map(|(b, a)| (a.1 - b.1) / (a.0 - b.0));
        let later = col_of(&rs, &|r| r.ttft_later);
        let col = |f: &dyn Fn(&Round) -> Option<f64>| rs.iter().filter_map(f).collect::<Vec<f64>>();
        let (ttft, decode, itl, itl99, agg, prefill) =
            (col(&|r| r.ttft), col(&|r| r.decode), col(&|r| r.itl), col(&|r| r.itl_p99), col(&|r| r.agg), col(&|r| r.prefill));
        let errors: usize = rs.iter().map(|r| r.errors).sum();
        let pt = median(&col(&|r| r.prompt_tokens));
        let cell_ceiling = ceiling;
        let pct = |x: &[f64]| cell_ceiling.zip(median(x)).map(|(c, d)| d / c);
        if !quiet {
            let m = |x: &[f64]| median(x).map_or("-".to_string(), |v| if v < 10.0 { format!("{v:.3}") } else { format!("{v:.1}") });
            eprintln!(
                "{:<wide$} {:>5} {:>9} {:>14} {:>16} {:>12} {:>12} {:>10}{}",
                format!("{kind} x{n}"),
                runs,
                pt.map_or("-".into(), |p| format!("{p:.0}")),
                m(&ttft),
                m(&decode),
                m(&agg),
                m(&prefill),
                pct(&decode).map_or("-".into(), |p| format!("{:.0}%", p * 100.0)),
                if errors > 0 { format!("  ({errors} requests failed)") } else { String::new() }
            );
            if arrivals.is_some() || own_lengths || open.targets.any() {
                eprintln!("{}", score.text().lines().map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n"));
            }
        }
        // (no one figure for the prompts of a load whose requests have lengths of their own: `requests` has their spread)
        let mut cell = json!({"prompt": kind, "conc": n, "prompt_tokens": pt.filter(|_| !own_lengths), "errors": errors, "measured_unix": measured,
            "ttft_s": stats(&ttft), "decode_tps_per_user": stats(&decode), "itl_ms": stats(&itl), "itl_p99_ms": stats(&itl99), "agg_tps": stats(&agg), "prefill_tps": stats(&prefill)});
        score.put(&mut cell);
        if let Some(x) = arrivals {
            cell["arrivals"] = json!({"rate": x.rate, "burstiness": goodput::shape(x.burstiness)});
        }
        if !later.is_empty() {
            // (a conversation's later turns, and the share of the prompt tokens the server found in its cache: 0 where every turn is run from its first token)
            cell["ttft_later_s"] = stats(&later);
        }
        if !later.is_empty() || kind.starts_with("same") {
            cell["prefix_hit_rate"] = json!(hit_rate.map(|h| (h * 10000.0).round() / 10000.0));
            if !quiet {
                let found = hit_rate.map_or(String::new(), |h| format!("{:.0}% of the prompt tokens found in the cache", h * 100.0));
                match median(&later) {
                    Some(v) => eprintln!("{:<12} later turns: first token {v:.3} s{}{found}", "", if found.is_empty() { "" } else { "; " }),
                    None if !found.is_empty() => eprintln!("{:<12} {found}", ""),
                    None => {}
                }
            }
        }
        if let Some(w) = &cluster {
            cell["cluster"] = w.of(measured, rs.iter().map(|r| r.tokens).sum());
        }
        if let (Some(c), Some(p)) = (cell_ceiling, pct(&decode)) {
            cell["ceiling_tps_per_user"] = json!((c * 100.0).round() / 100.0);
            cell["pct_of_ceiling"] = json!((p * 10000.0).round() / 10000.0);
        }
        if let Some(p) = profile {
            if !quiet {
                eprintln!("{}", crate::dynamic::prof::text(&p).lines().map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n"));
            }
            cell["gpu_profile"] = p;
        }
        (cell, score.share())
    };
    let mut sweeps = Vec::new();
    for (kind, n) in &loads {
        if !open.rated() {
            cells.push(measured(kind, *n, warmup).0);
            still_own()?;
            continue;
        }
        let mut points: Vec<Point> = Vec::new();
        while let Some(rate) = open.next(&points) {
            let (cell, share) = measured(&Arrivals { rate, burstiness: open.burstiness }.name(kind), *n, if points.is_empty() { warmup } else { 0 });
            still_own()?;
            cells.push(cell);
            points.push(Point { rate, share });
        }
        if open.targets.any() {
            if !quiet {
                eprintln!("{}", open.answer(kind, &points));
            }
            sweeps.push(open.sweep(kind, *n, &points));
        }
    }
    let asked = evals.iter().map(|e| match e {
        Eval::Gsm8k(n) => {
            let r = gsm8k(&agent, &url, &model, *n);
            if !quiet {
                eprintln!("gsm8k: {} of {} correct", r["correct"], r["problems"]);
            }
            ("gsm8k".to_string(), r)
        }
        Eval::Tools => {
            let r = tools::run(&agent, &url, &model);
            if !quiet {
                eprintln!("{}", tools::text(&r));
            }
            ("tools".to_string(), r)
        }
    });
    let mut quality = (!evals.is_empty()).then(|| Value::Object(asked.collect()));
    still_own()?;
    if a.has("quality") {
        // (the next-token distribution after fixed prefixes of one text: what a reference server gave, and how far this one is from it)
        let rows = next_token_rows(&agent, &url, &model);
        still_own()?;
        let mut q = json!({"next_token": rows});
        if let Some(rf) = a.flag("quality-ref") {
            let reference = load(rf)?;
            q["kl_vs_ref"] = kl_vs_ref(&reference["quality"]["next_token"], &q["next_token"]);
            if !quiet {
                eprintln!(
                    "quality: KL against {rf}: mean {} max {} (best token the reference's at {} of {})",
                    q["kl_vs_ref"]["mean"], q["kl_vs_ref"]["max"], q["kl_vs_ref"]["top1_agree"], q["kl_vs_ref"]["prefixes"]
                );
            }
        }
        match quality.as_mut() {
            Some(o) => {
                o["next_token"] = q["next_token"].take();
                if !q["kl_vs_ref"].is_null() {
                    o["kl_vs_ref"] = q["kl_vs_ref"].take();
                }
            }
            None => quality = Some(q),
        }
    }
    let peak_mib = peak.finish();
    let after = gpu_now();
    let level = info.as_ref().and_then(|i| i["level"]["effective"].as_str());
    let mut result = json!({
        "schema": SCHEMA,
        "label": a.flag("label").unwrap_or(""),
        "recorded_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        "machine": machine,
        "model": {"id": model, "argument": model_arg, "level": level, "weights_bytes": weights,
            "weights_source": if a.flag("weights-gib").is_some() { "flag" } else if weights.is_some() { "/v1/glyd/info" } else { "unknown" },
            // (what a comparison of engines groups and orders by: the Hub repo whose weights the server runs, its bits a weight and its parameters, as the caller says or the level gives)
            "source": a.flag("source").map(str::to_string).or_else(|| model_arg.map(|m| crate::levels::split_tag(m).0.to_string())),
            "bits": a.flag("bits").and_then(num_of).or_else(|| level.and_then(crate::levels::layout_of).map(crate::plan::sizing::bits)),
            "params_b": a.flag("params").and_then(num_of)},
        "bandwidth": {"gbs": bandwidth, "source": if a.flag("bandwidth-gbs").is_some() { "flag" } else if bandwidth.is_some() { "spec sheet" } else { "unknown" }},
        "versions": {"glyd_engine": env!("CARGO_PKG_VERSION"), "git": git_sha(), "server": info.as_ref().and_then(|i| i["build"]["version"].as_str())},
        "server": {"against": against, "engine": a.flag("engine").unwrap_or(if server.is_some() { "glyd" } else { "" }), "started_by_bench": server.is_some(), "users": server.as_ref().map(|_| users),
            "concurrency": concurrency},
        "config": {"suite": a.flag("suite").unwrap_or(if a.flag("loads").is_some() { "loads" } else { "gate" }), "loads": loads.iter().map(|(k, n)| format!("{k}:{n}")).collect::<Vec<_>>(),
            "runs": runs, "warmup": warmup, "max_tokens": max_tokens, "seed": first_seed, "open_loop": open.config(a)},
        "contention": {"busy_before": busy, "utilization_median_pct": util, "before": before, "after": after},
        "idle_mib": idle,
        "peak_mib": peak_mib,
        "quality": quality,
        "cells": cells,
        "cluster": cluster.as_ref().map(|w| &w.setup),
    });
    if !sweeps.is_empty() {
        result["rate_sweep"] = Value::Array(sweeps);
    }
    drop(server);
    if busy {
        eprintln!(
            "bench: the GPU was busy before the run began ({idle} MiB used, {}% utilized): the result is marked contended and the gate will not decide on it",
            util.unwrap_or(0.0)
        );
    }
    Ok(result)
}

// ---- a small eval

/// The last number in a reply (commas out of it), as GSM8K's answers are compared.
pub fn last_number(text: &str) -> Option<String> {
    let mut best = None;
    let mut cur = String::new();
    let flush = |cur: &mut String, best: &mut Option<String>| {
        let t = cur.trim_end_matches('.').to_string();
        if t.chars().any(|c| c.is_ascii_digit()) {
            *best = Some(t);
        }
        cur.clear();
    };
    for c in text.chars() {
        if c.is_ascii_digit() || (c == '.' && !cur.is_empty()) || (c == '-' && cur.is_empty()) {
            cur.push(c);
        } else if c == ',' && !cur.is_empty() {
            // (a thousands separator)
        } else {
            flush(&mut cur, &mut best);
        }
    }
    flush(&mut cur, &mut best);
    best
}

pub(crate) fn same_number(a: &str, b: &str) -> bool {
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(x), Ok(y)) => (x - y).abs() < 1e-6,
        _ => a == b,
    }
}

/// `--eval gsm8k[:N]`: the first N (30) problems of GSM8K's test split (read from the Hub's datasets server, MIT license), each asked of the server at temperature 0 with eight at once; the share whose last number is the
/// answer after "####". Not a benchmark of the model's reasoning, a check that a change did not make it worse: the same problems every time.
fn gsm8k(agent: &crate::net::Client, url: &str, model: &str, n: usize) -> Value {
    let rows = crate::net::get(&format!("https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length={n}"))
        .and_then(|r| r.call())
        .ok()
        .and_then(|mut r| r.body_mut().read_to_string().ok())
        .and_then(|t| serde_json::from_str::<Value>(&t).ok());
    let Some(rows) = rows.as_ref().and_then(|r| r["rows"].as_array()) else {
        return json!({"error": "the problems could not be read from datasets-server.huggingface.co"});
    };
    let problems: Vec<(String, String)> = rows
        .iter()
        .filter_map(|r| Some((r["row"]["question"].as_str()?.to_string(), r["row"]["answer"].as_str()?.rsplit("####").next()?.trim().replace(',', ""))))
        .collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let correct = std::sync::atomic::AtomicUsize::new(0);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((q, want)) = problems.get(i) else { break };
                let reply =
                    ask(agent, url, model, &format!("{q}\nThink step by step, then end with the final answer as a number alone on the last line."), 768);
                done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if reply.and_then(|t| last_number(&t)).is_some_and(|got| same_number(&got, want)) {
                    correct.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let (c, d) = (correct.into_inner(), done.into_inner());
    json!({"source": "openai/gsm8k test, first problems", "problems": d, "correct": c, "accuracy": if d > 0 { c as f64 / d as f64 } else { f64::NAN }})
}

/// One chat completion at temperature 0, thinking off, not streamed: the reply's text (None where the request failed).
pub(crate) fn ask(agent: &crate::net::Client, url: &str, model: &str, content: &str, max_tokens: usize) -> Option<String> {
    let body = json!({"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0, "stream": false,
        "chat_template_kwargs": {"enable_thinking": false}});
    agent
        .post(&format!("{url}/v1/chat/completions"))
        .and_then(|r| r.header("Content-Type", "application/json").send(body.to_string()))
        .ok()
        .and_then(|mut r| r.body_mut().read_to_string().ok())
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v["choices"][0]["message"]["content"].as_str().map(str::to_string))
}

/// A suite of `--eval`: the first problems of GSM8K (30, or gsm8k:N), or the questions of `tools`.
#[derive(Debug, PartialEq)]
enum Eval {
    Gsm8k(usize),
    Tools,
}

/// The suites a `--eval` names, with commas between them: read before anything is measured.
fn evals(flag: Option<&str>) -> Result<Vec<Eval>> {
    let one = |e: &str| match (e, e.strip_prefix("gsm8k:").map(str::parse)) {
        ("gsm8k", _) => Ok(Eval::Gsm8k(30)),
        ("tools", _) => Ok(Eval::Tools),
        (_, Some(Ok(n))) if n > 0 => Ok(Eval::Gsm8k(n)),
        _ => err(format!("--eval {e}: the suites are gsm8k, gsm8k:N and tools (several with commas between them)")),
    };
    flag.map_or(Ok(Vec::new()), |f| f.split(',').map(one).collect())
}

// ---- quality: the next token after fixed prefixes of one text

/// A text of about 330 words; its prefixes are the contexts the next-token distributions are taken at.
pub(crate) const PASSAGE: &str = "The lighthouse keeper climbed the spiral stairs every evening at dusk, a lantern swinging from one hand and a notebook tucked under the other arm. \
From the gallery he could see the whole harbour: the fishing boats nosing back to their moorings, the ferry drawing a long white line across the grey water, \
and beyond the breakwater the open sea, which that night was calm enough to hold the first stars like coins in a dish. He wrote down the wind, the swell and the \
visibility in a small neat hand, then trimmed the wick, wound the clockwork and listened for the soft click that told him the great lens had begun to turn. \
Somewhere below a door closed, a kettle began to sing, and the beam swept out over the dark water, steady as a promise, reaching for ships that would never know his name. \
In the morning the harbour master would telephone for the report, and the keeper would read it out in the same even voice he used for the weather and the tides. \
Nobody asked how the night had been, and he did not offer; the work was the lamp, and the lamp had burned. Years earlier an engineer had arrived with a crate of \
instruments and a plan to automate the light, and for a week the two men had argued politely over tea about whether a machine could be trusted with something so quiet. \
The engineer left with his measurements and a jar of the keeper's plum jam, and the light stayed as it was, though the keeper sometimes thought about the plan on long nights. \
When the storms came in autumn the whole tower hummed like a struck bell, and he slept in the lamp room with a blanket over his knees, waking at every change in the sound. \
In spring the gulls returned to the rail of the gallery and argued with him about the cleaning, and he gave up each year a little sooner than the last.";

/// A prefix count, and the words the first prefix has: the prefixes grow by the same number of words to the whole text.
const PREFIXES: usize = 48;
const TOP: usize = 20;

/// Each prefix of PASSAGE as a raw completion of one token at temperature 0, its top 20 log-probabilities: rows of [token, logprob] pairs. A prefix that fails is an empty row.
fn next_token_rows(agent: &crate::net::Client, url: &str, model: &str) -> Value {
    next_token_rows_of(agent, url, model, PASSAGE, PREFIXES)
}

/// The `count` prefixes of `text` the next-token rows are taken after: the first 24 words, then growing by the same number of words to (about) the whole
/// text, each cut where a word ends, so that the text's own spaces and line breaks are kept (a program's lines stay lines). The first prefix's words and the step.
pub(crate) fn prefixes(text: &str, count: usize) -> (Vec<&str>, usize, usize) {
    let ends: Vec<usize> = text
        .char_indices()
        .filter(|&(i, c)| !c.is_whitespace() && text[i + c.len_utf8()..].chars().next().is_none_or(char::is_whitespace))
        .map(|(i, c)| i + c.len_utf8())
        .collect();
    let first = 24usize.min(ends.len());
    let step = (ends.len() - first) / count.saturating_sub(1).max(1);
    let cuts = (0..count).map(|i| (first + i * step).min(ends.len())).filter(|&n| n > 0).map(|n| &text[..ends[n - 1]]).collect();
    (cuts, first, step)
}

/// The likeliest tokens of a completion's first token, as [token, logprob] pairs, in either shape servers give them: the legacy completions API's object of text to log-probability (vLLM, SGLang,
/// this engine: `logprobs.top_logprobs[0]`), or the chat API's list (llama.cpp's `logprobs.content[0].top_logprobs`, `[{token, logprob}]`).
pub(crate) fn first_top(v: &Value) -> Option<Vec<Value>> {
    let lp = &v["choices"][0]["logprobs"];
    if let Some(o) = lp["top_logprobs"][0].as_object() {
        return Some(o.iter().map(|(k, x)| json!([k, x])).collect());
    }
    lp["content"][0]["top_logprobs"].as_array().map(|a| a.iter().filter_map(|e| Some(json!([e["token"].as_str()?, e["logprob"].as_f64()?]))).collect())
}

/// Each of `count` prefixes of `text` (`prefixes`) as a raw completion of one token at temperature 0, its top 20 log-probabilities: rows of [token, logprob] pairs. A prefix that fails is an empty row.
pub(crate) fn next_token_rows_of(agent: &crate::net::Client, url: &str, model: &str, text: &str, count: usize) -> Value {
    let (cuts, first, step) = prefixes(text, count);
    let mut rows = next_token_rows_after(agent, url, model, cuts.iter().map(|p| json!(p)));
    (rows["words_first"], rows["words_step"]) = (json!(first), json!(step));
    rows
}

/// The next token after each prompt (a text, or its token ids) as a plain completion at temperature 0, its top 20 log-probabilities: rows of [token, logprob] pairs. A prompt that fails is an empty row.
pub(crate) fn next_token_rows_after(agent: &crate::net::Client, url: &str, model: &str, prompts: impl Iterator<Item = Value>) -> Value {
    let rows: Vec<Value> = prompts
        .map(|p| {
            let body = json!({"model": model, "prompt": p, "max_tokens": 1, "temperature": 0, "logprobs": TOP});
            Value::Array(post_json(agent, &format!("{url}/v1/completions"), &body).and_then(|v| first_top(&v)).unwrap_or_default())
        })
        .collect();
    json!({"prefixes": rows.len(), "top": TOP, "rows": rows})
}

/// The JSON a server answers to a JSON body, None where it refuses or cannot be reached.
pub(crate) fn post_json(agent: &crate::net::Client, url: &str, body: &Value) -> Option<Value> {
    let r = agent.post(url).and_then(|r| r.header("Content-Type", "application/json").send(body.to_string()));
    r.ok().and_then(|mut r| r.body_mut().read_to_string().ok()).and_then(|t| serde_json::from_str(&t).ok())
}

/// KL(reference || candidate) over the reference's top tokens and the rest as one bin, for one prefix; the candidate's probability of a token it did not list is its smallest listed one.
fn kl_row(reference: &[(String, f64)], cand: &[(String, f64)]) -> Option<(f64, bool)> {
    if reference.is_empty() || cand.is_empty() {
        return None;
    }
    let floor = cand.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let (mut kl, mut p_sum, mut q_sum) = (0f64, 0f64, 0f64);
    for (tok, lp) in reference {
        let lq = cand.iter().find(|c| &c.0 == tok).map_or(floor - 1.0, |c| c.1);
        let p = lp.exp();
        kl += p * (lp - lq);
        p_sum += p;
        q_sum += lq.exp();
    }
    let (pt, qt) = ((1.0 - p_sum).max(0.0), (1.0 - q_sum).max(0.0));
    if pt > 1e-9 {
        kl += pt * (pt / qt.max(1e-300)).ln();
    }
    let best = |v: &[(String, f64)]| v.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0.clone());
    Some((kl.max(0.0), best(reference) == best(cand)))
}

/// A row's likeliest `TOP` tokens, the likeliest first. A server that lists a prompt's own next token beside the likeliest ones sends one entry more, often far less likely: it is not the list's end.
fn pairs_of(row: &Value) -> Vec<(String, f64)> {
    let mut v: Vec<(String, f64)> = row.as_array().into_iter().flatten().filter_map(|p| Some((p[0].as_str()?.to_string(), p[1].as_f64()?))).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(TOP);
    v
}

/// The candidate's next-token rows against the reference's: mean and largest KL, and at how many prefixes the best token is the reference's.
pub fn kl_vs_ref(reference: &Value, cand: &Value) -> Value {
    let (r, c) = (reference["rows"].as_array().cloned().unwrap_or_default(), cand["rows"].as_array().cloned().unwrap_or_default());
    let per: Vec<(f64, bool)> = r.iter().zip(&c).filter_map(|(a, b)| kl_row(&pairs_of(a), &pairs_of(b))).collect();
    if per.is_empty() {
        return json!({"error": "no prefix has a distribution in both", "prefixes": 0});
    }
    let mean = per.iter().map(|x| x.0).sum::<f64>() / per.len() as f64;
    let max = per.iter().map(|x| x.0).fold(0.0, f64::max);
    json!({"prefixes": per.len(), "mean": (mean * 1e6).round() / 1e6, "max": (max * 1e6).round() / 1e6, "top1_agree": per.iter().filter(|x| x.1).count()})
}

// ---- the gate

fn load(path: &str) -> Result<Value> {
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| Error(format!("{path}: {e}")))?).map_err(|e| Error(format!("{path}: {e}")))?;
    if v.get("summary_of_runs").is_some() {
        return Ok(from_summary(&v));
    }
    if v["schema"] != SCHEMA {
        return err(format!("{path}: schema {}, where {SCHEMA} is read", v["schema"]));
    }
    Ok(v)
}

/// The means and spreads of the summary file the earlier `load.py` and `gpu_bar.py --summarize` kept (benchmarks/gpu/rtx4080s-bar-2026-11-20): as a result, each figure the one run of its mean, with the spread it had.
fn from_summary(v: &Value) -> Value {
    let n = v["summary_of_runs"].as_u64().unwrap_or(1) as usize;
    let one = |c: &Value, key: &str| {
        let x = c[key].as_f64().unwrap_or(f64::NAN);
        let sd = c[format!("{key}_sd")].as_f64().unwrap_or(0.0) * x;
        // (n runs at the mean, the standard deviation kept in the object as the file had it)
        let mut st = stats(&vec![x; n.max(1)]);
        st["sd"] = json!(sd);
        st
    };
    let cells: Vec<Value> = v["cells"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| json!({"prompt": c["prompt"], "conc": c["conc"], "errors": c["errors"].as_u64().unwrap_or(0), "decode_tps_per_user": one(c, "decode_tps_per_user"), "agg_tps": one(c, "agg_tps"), "ttft_s": one(c, "ttft_s")}))
        .collect();
    // (the model it was measured on, when that model was released and its family, where the file says: `gpu_bar.py --summarize ... --model ID --released DATE --family NAME`)
    json!({"schema": SCHEMA, "peak_mib": v["peak_mib"], "config": {"runs": n}, "legacy_summary": true, "cells": cells, "machine": {}, "model": {"id": v["model"], "released": v["released"], "family": v["family"]}, "contention": {"busy_before": false}})
}

/// (metric, higher is better)
const METRICS: [(&str, bool); 4] = [("decode_tps_per_user", true), ("agg_tps", true), ("prefill_tps", true), ("ttft_s", false)];

fn cell<'a>(v: &'a Value, prompt: &str, conc: u64) -> Option<&'a Value> {
    v["cells"].as_array()?.iter().find(|c| c["prompt"] == prompt && c["conc"] == conc)
}

fn f(v: &Value, k: &str) -> Option<f64> {
    v[k].as_f64().filter(|x| x.is_finite())
}

/// One metric's change and the band it is held to. Returns (base median, candidate median, change that is worse as a fraction, band as a fraction, the band's source).
pub fn judge(base: &Value, cand: &Value, hist: &[f64], z: f64, floor: f64, higher: bool) -> Option<(f64, f64, f64, f64, &'static str)> {
    let (mb, mc) = (f(base, "median")?, f(cand, "median")?);
    // (the base is main's usual result: the median of its stored results where there are three or more, else its last. One odd run of main is not
    // what every change after it is held to: PR #539's first token at 8 users was held to a run of 0.067 s, where main's others and every run since
    // were 0.096 to 0.105)
    let mb = if hist.len() >= 3 {
        let mut h = hist.to_vec();
        h.sort_by(f64::total_cmp);
        let k = h.len() / 2;
        if h.len() % 2 == 1 {
            h[k]
        } else {
            (h[k - 1] + h[k]) / 2.0
        }
    } else {
        mb
    };
    let n = |v: &Value| v["runs"].as_array().map_or(1, |r| r.len().max(1)) as f64;
    let rel_sd = |v: &Value| match (f(v, "sd"), f(v, "mean")) {
        (Some(s), Some(m)) if m != 0.0 => s / m,
        _ => 0.0,
    };
    // the standard error of the difference of two medians of n runs: 1.25 sd / sqrt(n) each
    let within = z * 1.25 * ((rel_sd(base).powi(2) / n(base)) + (rel_sd(cand).powi(2) / n(cand))).sqrt();
    let mut band = within.max(floor);
    let mut source = if within >= floor { "the runs' spread" } else { "the floor" };
    if hist.len() >= 3 {
        let mean = hist.iter().sum::<f64>() / hist.len() as f64;
        let sd = (hist.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (hist.len() - 1) as f64).sqrt();
        let across = z * (sd / mean.abs().max(1e-12)) * (1.0 + 1.0 / hist.len() as f64).sqrt();
        if across > band {
            band = across;
            source = "the sessions' spread";
        }
    }
    let worse = if higher { (mb - mc) / mb } else { (mc - mb) / mb };
    Some((mb, mc, worse, band, source))
}

/// `bench --compare BASE CAND`: see the top of this file.
pub fn compare(a: &Args) -> Result<i32> {
    let (bp, cp) = (a.need(1, "BASE.json")?, a.need(2, "CAND.json")?);
    let (base, mut cand) = (load(bp)?, load(cp)?);
    let (z, floor): (f64, f64) = (a.num("z", 3.0)?, a.num("floor", 0.003)?);
    if let Some(syn) = a.flag("synthetic").map(|s| s.parse::<f64>().map_err(|_| Error("--synthetic: not a number".into()))).transpose()? {
        // (the candidate's speeds scaled, its times the other way: a slowdown of 1 - F)
        if let Some(cells) = cand["cells"].as_array_mut() {
            for c in cells {
                for (m, higher) in METRICS {
                    if let Some(o) = c[m].as_object_mut() {
                        for k in ["mean", "median", "min", "max"] {
                            if let Some(x) = o.get(k).and_then(Value::as_f64) {
                                o.insert(k.into(), json!(if higher { x * syn } else { x / syn }));
                            }
                        }
                    }
                }
            }
        }
    }
    let (gb, gc) = (base["machine"]["gpu"].as_str().unwrap_or(""), cand["machine"]["gpu"].as_str().unwrap_or(""));
    if gb != gc {
        return err(format!("the results are of different GPUs ({gb:?}, {gc:?}): a gate compares one GPU's with its own"));
    }
    if base["model"]["id"] != cand["model"]["id"] {
        return err(format!("the results are of different models ({}, {})", base["model"]["id"], cand["model"]["id"]));
    }
    let history: Vec<Value> = match a.flag("history") {
        Some(d) => {
            let mut files: Vec<_> = std::fs::read_dir(d)
                .map_err(|e| Error(format!("{d}: {e}")))?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "json"))
                .collect();
            files.sort();
            files
                .iter()
                .filter_map(|p| load(&p.to_string_lossy()).ok())
                .filter(|h| h["machine"]["gpu"] == base["machine"]["gpu"] && h["model"]["id"] == base["model"]["id"] && h["contention"]["busy_before"] != true)
                .collect()
        }
        None => Vec::new(),
    };
    let contended = cand["contention"]["busy_before"] == true;
    let mut regressions = Vec::new();
    println!("{:<12} {:<20} {:>10} {:>10} {:>9} {:>9}  {}", "load", "metric", "base", "candidate", "change", "band", "");
    for c in cand["cells"].as_array().into_iter().flatten() {
        let (kind, conc) = (c["prompt"].as_str().unwrap_or(""), c["conc"].as_u64().unwrap_or(0));
        let Some(b) = cell(&base, kind, conc) else {
            println!("{:<12} not in the base result", format!("{kind} x{conc}"));
            continue;
        };
        if c["errors"].as_u64().unwrap_or(0) > 0 {
            regressions.push(format!("{kind} x{conc}: {} requests failed", c["errors"]));
        }
        for (m, higher) in METRICS {
            let hist: Vec<f64> = history.iter().filter_map(|h| cell(h, kind, conc).and_then(|hc| f(&hc[m], "median"))).collect();
            let Some((mb, mc, worse, band, source)) = judge(&b[m], &c[m], &hist, z, floor, higher) else { continue };
            let verdict = if worse > band {
                regressions.push(format!(
                    "{kind} x{conc}: {m} {mc:.4} against {mb:.4}: {:.1}% worse, the band is {:.1}% ({source})",
                    worse * 100.0,
                    band * 100.0
                ));
                "REGRESSION"
            } else if -worse > band {
                "faster"
            } else {
                ""
            };
            println!("{:<12} {:<20} {:>10.3} {:>10.3} {:>+8.1}% {:>8.1}%  {verdict}", format!("{kind} x{conc}"), m, mb, mc, -worse * 100.0, band * 100.0);
        }
    }
    // quality: the candidate's next-token distributions against the base's (the same prefixes of the same text); a regression past --kl-max (0.005 mean) or a best token that changes at more than 5% of the prefixes
    let (bq, cq) = (&base["quality"]["next_token"], &cand["quality"]["next_token"]);
    if bq["rows"].is_array() && cq["rows"].is_array() {
        let k = kl_vs_ref(bq, cq);
        let (mean, n, agree) = (k["mean"].as_f64().unwrap_or(f64::NAN), k["prefixes"].as_u64().unwrap_or(0), k["top1_agree"].as_u64().unwrap_or(0));
        let kl_max: f64 = a.num("kl-max", 0.005)?;
        let bad = mean > kl_max || (n > 0 && (agree as f64) < 0.95 * n as f64);
        println!(
            "{:<12} {:<20} KL mean {mean:.2e} max {}, best token the base's at {agree} of {n}{}",
            "quality",
            "next token",
            k["max"],
            if bad { "  REGRESSION" } else { "" }
        );
        if bad {
            regressions.push(format!("quality: next-token KL {mean:.2e} (bound {kl_max:.0e}), best token kept at {agree} of {n} prefixes"));
        }
    }
    println!("{} earlier results of this GPU and model in the history", history.len());
    if !regressions.is_empty() {
        println!("\nREGRESSION:\n  {}", regressions.join("\n  "));
        if contended {
            println!("(the candidate was measured on a busy GPU: not decided)");
            return Ok(2);
        }
        return Ok(1);
    }
    if contended {
        println!("the candidate was measured on a busy GPU: within the band, but not decided");
        return Ok(2);
    }
    println!("\nwithin the noise band");
    Ok(0)
}

// ---- the speed bar

/// The words of the driver's name for the GPU that tell it from its neighbours (src/machine.rs matches them as whole words): "NVIDIA GeForce RTX 4080 SUPER" is "RTX 4080 SUPER", "NVIDIA L4" is "L4",
/// "NVIDIA A100-SXM4-80GB" is "A100".
pub fn gpu_word(name: &str) -> String {
    let n = name.trim();
    let n = n.strip_prefix("NVIDIA").map_or(n, str::trim_start);
    let n = n.strip_prefix("GeForce").map_or(n, str::trim_start);
    let words: Vec<&str> = n.split_whitespace().collect();
    if words.first() == Some(&"RTX") && words.get(1).is_some_and(|w| w.chars().next().is_some_and(|c| c.is_ascii_digit())) {
        return words.join(" ");
    }
    let first = n.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("");
    let letters = first.chars().take_while(|c| c.is_ascii_alphabetic()).count();
    if letters > 0 && first.chars().nth(letters).is_some_and(|c| c.is_ascii_digit()) {
        first.to_string()
    } else {
        n.to_string()
    }
}

/// Several result files of one server as one: each load's runs together.
fn merged(paths: &str) -> Result<Value> {
    let mut all: Vec<Value> = paths.split(',').map(load).collect::<Result<_>>()?;
    let mut first = all.remove(0);
    for other in &all {
        for oc in other["cells"].as_array().into_iter().flatten() {
            let (kind, conc) = (oc["prompt"].as_str().unwrap_or(""), oc["conc"].as_u64().unwrap_or(0));
            let Some(cells) = first["cells"].as_array_mut() else { continue };
            let Some(c) = cells.iter_mut().find(|c| c["prompt"] == kind && c["conc"] == conc) else { continue };
            for (m, _) in METRICS {
                let mut runs: Vec<f64> = c[m]["runs"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
                runs.extend(oc[m]["runs"].as_array().into_iter().flatten().filter_map(Value::as_f64));
                c[m] = stats(&runs);
            }
            c["errors"] = json!(c["errors"].as_u64().unwrap_or(0) + oc["errors"].as_u64().unwrap_or(0));
        }
        first["peak_mib"] = json!(first["peak_mib"].as_u64().unwrap_or(0).max(other["peak_mib"].as_u64().unwrap_or(0)));
    }
    Ok(first)
}

/// Days since 1970-01-01 of a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// The days between a release date ("2025-04-27", or the Hub's "2025-04-27T03:42:21.000Z") and `today` (days since the epoch); None where it does not parse.
pub fn age_days(released: &str, today: i64) -> Option<i64> {
    let mut p = released.get(..10)?.split('-').map(|x| x.parse::<i64>());
    let (y, m, d) = (p.next()?.ok()?, p.next()?.ok()?, p.next()?.ok()?);
    ((1..=12).contains(&m) && (1..=31).contains(&d)).then(|| today - days_from_civil(y, m, d))
}

/// The owner's rule: a measurement's model was released within the last 6 months.
pub const MAX_MODEL_AGE_DAYS: i64 = 183;

/// `bench --bar ENGINE OTHER`: see the top of this file.
pub fn bar(a: &Args) -> Result<i32> {
    let (e, v) = (merged(a.need(1, "ENGINE.json")?)?, merged(a.need(2, "OTHER.json")?)?);
    let noise: f64 = a.num("noise", 0.03)?;
    let name = a.flag("gpu-name").map(str::to_string).or_else(|| e["machine"]["gpu"].as_str().map(str::to_string)).unwrap_or_default();
    let cc =
        a.flag("cc").map(str::to_string).or_else(|| e["machine"]["compute_capability"].as_str().map(str::to_string)).ok_or_else(|| Error("--cc M.m".into()))?;
    let family = a.flag("family").map(str::to_string).or_else(|| e["model"]["family"].as_str().map(str::to_string)).unwrap_or_else(|| "Qwen3".to_string());
    let released = a.flag("released").map(str::to_string).or_else(|| e["model"]["released"].as_str().map(str::to_string));
    let model = e["model"]["id"].as_str().map(str::to_string);
    let today = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64 / 86_400);
    let old = match released.as_deref().and_then(|r| age_days(r, today)) {
        Some(age) => {
            println!("measured on {} (family {family}), released {} days ago", model.as_deref().unwrap_or("a model the file does not name"), age);
            age > MAX_MODEL_AGE_DAYS
        }
        None => {
            println!("NOTE: the file does not say when its model was released (--released DATE, or `--summarize ... --released DATE` / the Hub's createdAt)");
            !a.has("stale-ok")
        }
    };
    let n = |x: &Value| x["config"]["runs"].as_u64().unwrap_or(0);
    println!("{} runs of the first server, {} of the second: medians (the first's standard deviation as a percent of its mean in brackets)", n(&e), n(&v));
    println!("{:<14}{:>30}{:>30}{:>30}", "load", "decode/user", "decode total", "first token (s)");
    let mut fails = Vec::new();
    for ec in e["cells"].as_array().into_iter().flatten() {
        let (kind, conc) = (ec["prompt"].as_str().unwrap_or(""), ec["conc"].as_u64().unwrap_or(0));
        let Some(vc) = cell(&v, kind, conc) else { continue };
        let mut row = format!("{:<14}", format!("{kind} x{conc}"));
        for (m, higher) in [("decode_tps_per_user", true), ("agg_tps", true), ("ttft_s", false)] {
            let (x, y) = (f(&ec[m], "mean"), f(&vc[m], "mean"));
            let (Some(x), Some(y)) = (x, y) else {
                row += &format!("{:>30}", "n/a");
                fails.push(format!("{kind} x{conc}: {m} missing"));
                continue;
            };
            let ratio = if higher { x / y } else { y / x };
            let sd = f(&ec[m], "sd").map_or(0.0, |s| s / x * 100.0);
            row += &format!("{:>30}", format!("{x:.3} / {y:.3} {ratio:.2} ({sd:.1}%)"));
            if ratio < 1.0 - noise {
                fails.push(format!("{kind} x{conc}: {m} {x:.3} against {y:.3} ({:.0}% behind)", (1.0 - ratio) * 100.0));
            }
        }
        if ec["errors"].as_u64().unwrap_or(0) + vc["errors"].as_u64().unwrap_or(0) > 0 {
            fails.push(format!("{kind} x{conc}: requests failed (first {}, second {})", ec["errors"], vc["errors"]));
        }
        println!("{row}");
    }
    let (pe, pv) = (e["peak_mib"].as_u64(), v["peak_mib"].as_u64());
    println!("peak GPU memory: first {} MiB, second {} MiB", pe.unwrap_or(0), pv.unwrap_or(0));
    if pe.zip(pv).is_none_or(|(x, y)| x >= y) {
        fails.push(format!("memory: {} MiB is not less than {} MiB", pe.unwrap_or(0), pv.unwrap_or(0)));
    }
    if !fails.is_empty() {
        println!("\nFAILS the bar:\n  {}", fails.join("\n  "));
        return Ok(1);
    }
    if old && !a.has("stale-ok") {
        println!("\nPasses the bar, but its model is older than {MAX_MODEL_AGE_DAYS} days (6 months): not counted. --stale-ok counts it, for a family with no newer model.");
        return Ok(2);
    }
    if old {
        println!("\nNOTE: --stale-ok: the model is older than 6 months (or its date is not given); the family has no newer one.");
    }
    let (major, minor) = cc.split_once('.').unwrap_or((&cc, "0"));
    println!("\nPASSES the bar for {family} models on the {} (compute capability {major}.{minor}).", gpu_word(&name));
    Ok(0)
}

// ---- the comparison page (P20)

/// The decode rate a user, one at a time on a short prompt, that a model must reach on a tier to count as run there.
pub const TIER_FLOOR_TPS: f64 = 20.0;

/// The consumer tier of a GPU's memory: 8, 12, 16, 24 or 32 GB (a card's MiB are a little under its GB), 0 under 8 and the GB above 32.
pub fn tier(memory_mib: f64) -> u64 {
    let gb = memory_mib / 1024.0 + 0.5;
    if gb >= 40.0 {
        return gb as u64;
    }
    [8u64, 12, 16, 24, 32].into_iter().rev().find(|&t| gb >= t as f64).unwrap_or(0)
}

/// Every `glyd-bench/1` file under `dir` (folders whose names begin with '.' left out), with its path.
fn results_under(dir: &std::path::Path) -> Vec<(std::path::PathBuf, Value)> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if e.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        if p.is_dir() {
            out.extend(results_under(&p));
        } else if p.extension().is_some_and(|x| x == "json") {
            if let Some(v) = std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).filter(|v| v["schema"] == SCHEMA) {
                out.push((p, v));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// `bench --report DIR`: the comparison page of every result under DIR, as Markdown. By GPU (and its tier): for each engine the largest model whose decode one
/// user at a time on a short prompt reached `TIER_FLOOR_TPS`, then each model's runs side by side, engines and levels or quants, with the files that hold their
/// command lines (NAME.cmd) and logs (NAME.log), and the sides that could not run (NAME.skip, its reason). Only what the files measured is on the page.
pub fn report(dir: &std::path::Path, title: &str) -> Result<String> {
    let all = results_under(dir);
    if all.is_empty() {
        return err(format!("{}: no {SCHEMA} result under it", dir.display()));
    }
    // (a file under DIR by its parts joined with '/', on every system: the page's text is the same on Windows)
    let rel = |p: &std::path::Path| {
        p.strip_prefix(dir).map_or_else(|_| p.display().to_string(), |r| r.iter().map(|c| c.to_string_lossy()).collect::<Vec<_>>().join("/"))
    };
    let med = |v: &Value, prompt: &str, conc: u64, m: &str| cell(v, prompt, conc).and_then(|c| f(&c[m], "median"));
    let engine = |v: &Value| {
        v["server"]["engine"].as_str().filter(|e| !e.is_empty()).unwrap_or(if v["server"]["started_by_bench"] == true { "glyd" } else { "?" }).to_string()
    };
    let what = |v: &Value| {
        v["model"]["level"]
            .as_str()
            .map(str::to_string)
            .or_else(|| v["label"].as_str().map(|l| l.rsplit(' ').next().unwrap_or(l).to_string()))
            .unwrap_or_default()
    };
    let mut s = format!("# {title}\n\nEvery figure is the median of the runs of `glyd-engine bench` ([docs/bench.md](https://github.com/surya-koritala/Glyd/blob/main/docs/bench.md)) against each engine's server on the same GPU, greedy, thinking off, no draft model; the command lines, versions and server logs are in the files named beside each row. Nothing here is estimated.\n");
    let mut gpus: Vec<String> = all.iter().map(|(_, v)| v["machine"]["gpu"].as_str().unwrap_or("?").to_string()).collect();
    gpus.dedup();
    gpus.sort();
    gpus.dedup();
    for gpu in gpus {
        let rs: Vec<&(std::path::PathBuf, Value)> = all.iter().filter(|(_, v)| v["machine"]["gpu"] == gpu.as_str()).collect();
        let m = &rs[0].1;
        let t = tier(m["machine"]["memory_mib"].as_f64().unwrap_or(0.0));
        s += &format!(
            "\n## {gpu} ({t} GB tier)\n\nDriver {}, {} threads of {}; loads {}, {} runs each, at most {} tokens a reply.\n",
            m["machine"]["driver"].as_str().unwrap_or("?"),
            m["machine"]["cpu_threads"],
            m["machine"]["cpu"].as_str().unwrap_or("?"),
            m["config"]["loads"].as_array().map_or("?".into(), |l| l.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")),
            m["config"]["runs"],
            m["config"]["max_tokens"]
        );
        let mut engines: Vec<String> = rs.iter().map(|(_, v)| engine(v)).collect();
        engines.sort();
        engines.dedup();
        s += &format!("\n### The largest model at {TIER_FLOOR_TPS:.0} tokens/s or more (one user, short prompt)\n\n| engine | model | parameters | level or quant | decode tokens/s |\n| :-- | :-- | --: | :-- | --: |\n");
        for e in &engines {
            let best = rs
                .iter()
                .filter(|(_, v)| engine(v) == *e && v["cells"].as_array().into_iter().flatten().all(|c| c["errors"].as_u64().unwrap_or(0) == 0))
                .filter_map(|(_, v)| med(v, "short", 1, "decode_tps_per_user").filter(|&d| d >= TIER_FLOOR_TPS).map(|d| (v, d)))
                .max_by(|a, b| {
                    a.0["model"]["params_b"].as_f64().unwrap_or(0.0).total_cmp(&b.0["model"]["params_b"].as_f64().unwrap_or(0.0)).then(a.1.total_cmp(&b.1))
                });
            s += &match best {
                Some((v, d)) => format!(
                    "| {e} | {} | {} | {} | {d:.1} |\n",
                    v["model"]["source"].as_str().or(v["model"]["id"].as_str()).unwrap_or("?"),
                    v["model"]["params_b"].as_f64().map_or("?".into(), |p| format!("{p}B")),
                    what(v)
                ),
                None => format!("| {e} | none measured reached it | | | |\n"),
            };
        }
        let mut models: Vec<String> = rs.iter().map(|(_, v)| v["model"]["source"].as_str().or(v["model"]["id"].as_str()).unwrap_or("?").to_string()).collect();
        models.sort();
        models.dedup();
        for model in models {
            s += &format!("\n### {model}\n\n| engine | level or quant | bits a weight | decode tokens/s, one user | in all, most at once | first token, 4K prompt (s) | peak GPU memory (MiB) | failed requests | files |\n| :-- | :-- | --: | --: | --: | --: | --: | --: | :-- |\n");
            let mut rows: Vec<&&(std::path::PathBuf, Value)> =
                rs.iter().filter(|(_, v)| v["model"]["source"].as_str().or(v["model"]["id"].as_str()) == Some(model.as_str())).collect();
            rows.sort_by(|a, b| {
                b.1["model"]["bits"].as_f64().unwrap_or(0.0).total_cmp(&a.1["model"]["bits"].as_f64().unwrap_or(0.0)).then(engine(&a.1).cmp(&engine(&b.1)))
            });
            for (p, v) in rows {
                let most = v["cells"].as_array().into_iter().flatten().filter(|c| c["prompt"] == "short").filter_map(|c| c["conc"].as_u64()).max().unwrap_or(1);
                let fmt = |x: Option<f64>, d: usize| x.map_or("-".into(), |x| format!("{x:.d$}"));
                let errors: u64 = v["cells"].as_array().into_iter().flatten().map(|c| c["errors"].as_u64().unwrap_or(0)).sum();
                // (NAME.cmd and NAME.log beside NAME.json: a name has dots of its own, llama.cpp-...)
                let side: Vec<String> = ["cmd", "log"].iter().map(|x| p.with_extension(x)).filter(|q| q.exists()).map(|q| rel(&q)).collect();
                s += &format!(
                    "| {} | {} | {} | {} | {} (x{most}) | {} | {} | {errors} | {} |\n",
                    engine(v),
                    what(v),
                    fmt(v["model"]["bits"].as_f64(), 2),
                    fmt(med(v, "short", 1, "decode_tps_per_user"), 1),
                    fmt(med(v, "short", most, "agg_tps"), 1),
                    fmt(med(v, "4k", 1, "ttft_s"), 3),
                    v["peak_mib"].as_u64().map_or("-".into(), |m| m.to_string()),
                    [vec![rel(p)], side].concat().join(", ")
                );
            }
        }
    }
    let mut skips: Vec<std::path::PathBuf> = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() && !e.file_name().to_string_lossy().starts_with('.') {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "skip") {
                skips.push(p);
            }
        }
    }
    skips.sort();
    if !skips.is_empty() {
        s += "\n## Not run\n\n";
        for p in skips {
            s += &format!("- {}: {}\n", rel(&p.with_extension("")), std::fs::read_to_string(&p).unwrap_or_default().trim());
        }
    }
    Ok(s)
}

/// The command: `bench MODEL`, `bench --compare`, `bench --bar`.
pub fn cmd(a: &Args) -> i32 {
    let r = if a.has("compare") {
        compare(a)
    } else if a.has("bar") {
        bar(a)
    } else if let Some(dir) = a.flag("report") {
        report(std::path::Path::new(dir), a.flag("title").unwrap_or("Consumer benchmarks")).map(|t| {
            print!("{t}");
            0
        })
    } else {
        measure(a).map(|_| 0)
    };
    match r {
        Ok(code) => code,
        Err(e) => {
            eprintln!("glyd-engine bench: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(base: f64, rel_sd: f64, n: usize) -> Value {
        // (a spread of rel_sd around base, alternating: the sample sd is about rel_sd * base)
        let r: Vec<f64> = (0..n).map(|i| base * (1.0 + if i % 2 == 0 { rel_sd } else { -rel_sd })).collect();
        stats(&r)
    }

    #[test]
    fn the_processors_share_is_read_of_its_times() {
        let (a, b) = (cpu_line("cpu  100 0 100 700 100 0 0 0 0 0").unwrap(), cpu_line("cpu  350 0 150 1300 200 0 0 0 9 9").unwrap());
        assert_eq!((a, b, cpu_share(a, b), cpu_share(a, a)), ((200, 1000), (500, 2000), 30.0, 0.0));
        assert!(cpu_line("cpu0 1 2 3 4 5").is_none() && cpu_line("cpu  1 2").is_none());
    }

    /// The server a bench starts has a key of the run's own, in its environment and not in its words, and the bench's client sends it: a program that stands in for `serve`
    /// answers no one without it, and says what it was started with.
    #[cfg(unix)]
    #[test]
    fn the_benchs_server_has_a_key_of_its_own() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let dir = private_dir().unwrap();
        let (log, said) = (dir.join("server.log"), dir.join("said"));
        let out = std::fs::File::create(&log).unwrap();
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo \"$GLYD_API_KEY ${VLLM_API_KEY-none} $*\" > \"$0\"; sleep 60", &said.to_string_lossy(), "serve", "m"]);
        cmd.env("GLYD_API_KEY", "the-persons").env("VLLM_API_KEY", "the-persons");
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let keep = seen.clone();
        let file = said.clone();
        std::thread::spawn(move || {
            for mut c in l.incoming().flatten() {
                let mut buf = [0u8; 4096];
                let n = std::io::Read::read(&mut c, &mut buf).unwrap_or(0);
                let got = String::from_utf8_lossy(&buf[..n]).into_owned();
                let key = std::fs::read_to_string(&file).unwrap_or_default().split(' ').next().unwrap_or("").to_string();
                let right = !key.is_empty() && got.lines().any(|l| l.eq_ignore_ascii_case(&format!("authorization: Bearer {key}")));
                keep.lock().unwrap().push(got);
                let body = "{\"data\":[{\"id\":\"m\"}]}";
                let code = if right { "200 OK" } else { "401 Unauthorized" };
                let _ = std::io::Write::write_all(
                    &mut c,
                    format!("HTTP/1.1 {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes(),
                );
            }
        });
        let server = up(cmd, "m", port, dir, out).unwrap_or_else(|e| panic!("{}", e.msg));
        let told = std::fs::read_to_string(&said).unwrap();
        let mut words = told.trim().splitn(3, ' ');
        let (key, vllm, rest) = (words.next().unwrap(), words.next().unwrap(), words.next().unwrap());
        assert!(key.len() == 32 && key == server.key && vllm == "none" && rest == "serve m", "{told}");
        let url = format!("{}/v1/models", server.url);
        assert!(get_json_by(&server.agent(), &url).is_some() && get_json_by(&agent(), &url).is_none());
        assert!(!seen.lock().unwrap().concat().contains("the-persons"));
    }

    /// --draft-compare's speedup: each load's median decode tokens/s a user with drafting over the same load's without, a load measured only one way or
    /// at no speed without left with none.
    #[test]
    fn a_draft_comparison_is_each_loads_decode_with_over_without() {
        let cell = |p: &str, c: u64, d: f64| json!({"prompt": p, "conc": c, "decode_tps_per_user": {"median": d}});
        let on = json!([cell("short", 1, 60.0), cell("edit", 1, 150.0), cell("short", 8, 40.0)]);
        let off = json!([cell("short", 1, 50.0), cell("edit", 1, 60.0), cell("short", 8, 0.0)]);
        let s = draft_speedup(&on, &off);
        assert_eq!(s[0]["speedup"], json!(1.2));
        assert_eq!(s[1]["speedup"], json!(2.5));
        assert!(s[2]["speedup"].is_null());
        assert!(draft_speedup(&on, &json!([]))[0]["speedup"].is_null());
        // (the edit prompt: a program to write out again, its own for each seed)
        let (a, b) = (prompt("edit", 1).unwrap(), prompt("edit", 2).unwrap());
        assert!(a.contains("fn original()") && a != b && suite("draft").unwrap() == [("short".to_string(), 1), ("edit".to_string(), 1)]);
    }

    #[test]
    fn a_suite_that_is_none_is_refused_before_anything_runs() {
        assert_eq!(evals(None).unwrap(), []);
        assert_eq!(evals(Some("gsm8k")).unwrap(), [Eval::Gsm8k(30)]);
        assert_eq!(evals(Some("tools,gsm8k:5")).unwrap(), [Eval::Tools, Eval::Gsm8k(5)]);
        for bad in ["", "gsm8k:", "gsm8k:0", "gsm8k:x", "gsm8k5", "mmlu", "tools,"] {
            let why = evals(Some(bad)).unwrap_err().to_string();
            assert!(why.contains("gsm8k:N and tools"), "{bad}: {why}");
        }
    }

    /// The flags of a running server's key are refused where the bench starts its own, and `--own-glyd` where the address is not a port of this computer:
    /// before anything is measured or sent.
    #[test]
    fn a_key_goes_only_where_it_was_meant_to() {
        let args = |extra: &[&str]| Args::from(["bench"].iter().chain(extra).map(|s| s.to_string()));
        for flags in [&["--api-key-env", "KEY"][..], &["--own-glyd"], &["--send-key-over-http"]] {
            let why = only_against(&args(flags)).unwrap_err().to_string();
            assert!(why.contains(flags[0]) && why.contains("--against"), "{why}");
            assert!(only_against(&args(&[flags, &["--against", "http://127.0.0.1:1"][..]].concat())).is_ok());
        }
        assert!(only_against(&args(&[])).is_ok());
        for url in ["http://192.168.1.20:9750", "https://127.0.0.1:9750", "http://localhost:9750", "http://127.0.0.1:9750/v1", "http://0.0.0.0:9750"] {
            let why = own_glyd(url).unwrap_err().to_string();
            assert!(why.contains("--own-glyd"), "{url}: {why}");
        }
    }

    /// A server this program starts finds the GPU as others left it: memory in use past a desktop's is another process. A server that was
    /// already running (--against) holds its own model there (llama.cpp's 14,915 MiB marked its own result contended): only utilization counts.
    #[test]
    fn an_outside_servers_own_memory_is_not_another_process() {
        assert!(busy_before(Some(0.0), 14915.0, false));
        assert!(!busy_before(Some(0.0), 14915.0, true));
        assert!(!busy_before(Some(0.0), 305.0, false));
        assert!(busy_before(Some(35.0), 305.0, false));
        assert!(busy_before(Some(35.0), 14915.0, true));
        assert!(!busy_before(None, 305.0, true));
    }

    #[test]
    fn prompts_differ_from_the_first_token_and_are_the_same_every_time() {
        assert_ne!(prompt("short", 1).unwrap(), prompt("short", 2).unwrap());
        assert_eq!(prompt("4k", 7).unwrap(), prompt("4k", 7).unwrap());
        let (a, b) = (prompt("1k", 1).unwrap(), prompt("1k", 2).unwrap());
        assert!(a.len() > 4000 && a != b && a[..3] != b[..3]);
        assert!(prompt("9k", 1).is_err());
    }

    #[test]
    fn kl_of_next_token_rows_is_zero_for_the_same_server_and_grows_with_a_shifted_distribution() {
        let row = |lps: &[f64]| json!(lps.iter().enumerate().map(|(i, l)| json!([format!("t{i}"), l])).collect::<Vec<_>>());
        let lp = |ps: &[f64]| ps.iter().map(|p| p.ln()).collect::<Vec<f64>>();
        let a = json!({"rows": [row(&lp(&[0.5, 0.2, 0.1, 0.05])), row(&lp(&[0.4, 0.3, 0.1, 0.1]))]});
        let same = kl_vs_ref(&a, &a);
        assert!(same["mean"].as_f64().unwrap() < 1e-9 && same["top1_agree"] == 2, "{same}");
        // the best token swapped: the distribution moved
        let b = json!({"rows": [row(&lp(&[0.1, 0.5, 0.2, 0.05])), row(&lp(&[0.4, 0.3, 0.1, 0.1]))]});
        let moved = kl_vs_ref(&a, &b);
        assert!(moved["mean"].as_f64().unwrap() > 0.05 && moved["top1_agree"] == 1, "{moved}");
        // a failed prefix (an empty row) is left out, not counted as agreement
        let c = json!({"rows": [json!([]), row(&lp(&[0.4, 0.3, 0.1, 0.1]))]});
        assert_eq!(kl_vs_ref(&a, &c)["prefixes"], 1);
    }

    #[test]
    fn a_prompts_own_token_listed_past_the_likeliest_is_not_the_lists_end() {
        // (twenty tokens each, the last of the two lists another one; then the same lists with an unlikely 21st entry, in the middle of the one and at the end of the other)
        let twenty =
            |last: &str| (0..TOP).map(|i| json!([if i + 1 < TOP { format!("t{i}") } else { last.to_string() }, -1.0 - 0.2 * i as f64])).collect::<Vec<_>>();
        let (a, b) = (twenty("x"), twenty("y"));
        let (mut a21, mut b21) = (a.clone(), b.clone());
        a21.insert(7, json!(["own", -19.0]));
        b21.push(json!(["own", -23.0]));
        let kl = |a: &[Value], b: &[Value]| kl_vs_ref(&json!({"rows": [a]}), &json!({"rows": [b]}));
        assert!(kl(&a, &b)["mean"].as_f64().unwrap() > 0.0);
        assert_eq!(kl(&a21, &b21), kl(&a, &b));
    }

    #[test]
    fn the_next_token_rows_are_read_from_a_completions_answer() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for s in l.incoming().flatten().take(PREFIXES) {
                let mut s = s;
                // (the whole request, headers and body, is read before the answer: a socket closed with a request unread is reset on Windows, and the answer is lost with it)
                let (mut req, mut buf) = (Vec::new(), [0u8; 4096]);
                loop {
                    let n = s.read(&mut buf).unwrap_or(0);
                    req.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&req).to_string();
                    let Some(end) = text.find("\r\n\r\n") else {
                        if n == 0 {
                            break;
                        }
                        continue;
                    };
                    let len = text[..end]
                        .lines()
                        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").and_then(|v| v.trim().parse::<usize>().ok()))
                        .unwrap_or(0);
                    if req.len() >= end + 4 + len || n == 0 {
                        break;
                    }
                }
                let body = r#"{"choices":[{"logprobs":{"top_logprobs":[{" the":-0.5,"a":-1.5}]}}]}"#;
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        let rows = next_token_rows(&agent(), &format!("http://127.0.0.1:{port}"), "m");
        assert_eq!(rows["rows"].as_array().unwrap().len(), PREFIXES);
        assert_eq!(rows["rows"][0].as_array().unwrap().len(), 2);
        assert!(kl_vs_ref(&rows, &rows)["mean"].as_f64().unwrap() < 1e-9);
    }

    #[test]
    fn the_prompt_prefixes_grow_and_end_at_the_whole_text() {
        let words = PASSAGE.split_whitespace().count();
        assert!(words >= 300, "{words}");
        let first = 24usize;
        let step = (words - first) / (PREFIXES - 1);
        assert!(first + (PREFIXES - 1) * step <= words && first + (PREFIXES - 1) * step + PREFIXES > words);
    }

    #[test]
    fn the_last_number_of_a_reply_is_the_answer() {
        assert_eq!(last_number("So she has 1,234 apples.\n\n18").as_deref(), Some("18"));
        assert_eq!(last_number("The answer is $-5.50.").as_deref(), Some("-5.50"));
        assert_eq!(last_number("no digits"), None);
        assert!(same_number("18.0", "18") && !same_number("19", "18"));
    }

    /// A load whose requests begin one after another, against the real handler and scheduler over a made-up model: no request is begun before its turn (the i-th at
    /// least i times the time between them after the round began: when it was sent is its first token's instant less its time to the first token, which holds however
    /// loaded the machine is, where the gap between two first tokens does not), every reply is whole, and the round has no prefill rate (the prompts were not one pass).
    #[test]
    fn requests_one_after_another_begin_in_order() {
        let mut f = crate::sched::tests::Fake::new(512, 64);
        f.decode_delay = Duration::from_millis(2);
        let addr = crate::server::tests::serve_fake(f, None, 8);
        let url = format!("http://{addr}");
        let mut seed = 0;
        let began = Instant::now();
        let (reqs, _) = requests(&agent(), &url, "fake", "short+150ms", 3, &mut seed, 12);
        assert!(reqs.iter().all(|r| r.error.is_none() && r.tokens > 0), "{:?}", reqs.iter().map(|r| r.error.clone()).collect::<Vec<_>>());
        for (i, r) in reqs.iter().enumerate() {
            let sent = r.first.expect("a first token") - Duration::from_secs_f64(r.ttft.expect("a time to the first token"));
            // (a millisecond for the seconds' rounding)
            assert!(
                sent + Duration::from_millis(1) >= began + Duration::from_millis(150) * i as u32,
                "request {i} of a load begun 150 ms apart was sent {:?} after the round began",
                sent.duration_since(began)
            );
        }
        let r = round(&agent(), &url, "fake", "short+20ms", 3, &mut seed, 12);
        assert!(r.errors == 0 && r.ttft.is_some() && r.prefill.is_none());
        let r = round(&agent(), &url, "fake", "short", 3, &mut seed, 12);
        assert!(r.errors == 0 && r.ttft.is_some());
    }

    /// R11: 256 requests in flight at once through the server's front end (which has no cap on connections) to a scheduler of 8 sequences over the made-up model: every one of them is
    /// answered whole, the rest waiting their turn in the scheduler's queue, and none is refused. Each begins 2 ms after the one before and the model takes 4 ms a step, so the last has
    /// begun long before the first hundred are done. (All of them in the same instant is the `full` suite's `short:256`, which a Linux server takes; a Mac's accept queue is 128 connections,
    /// kern.ipc.somaxconn, and it resets the ones past it, so a test that must pass there cannot open them all at once.)
    #[test]
    fn two_hundred_and_fifty_six_requests_in_flight_are_all_answered() {
        assert!(suite("full").unwrap().contains(&("short".to_string(), 256)));
        crate::server::tests::raise_fd_limit(4096);
        let mut f = crate::sched::tests::Fake::new(1024, 64);
        (f.batch, f.decode_delay) = (8, Duration::from_millis(4));
        let addr = crate::server::tests::serve_fake(f, None, 8);
        let url = format!("http://{addr}");
        let mut seed = 1000;
        let (reqs, _) = requests(&agent(), &url, "fake", "short+2ms", 256, &mut seed, 6);
        let failed: Vec<_> = reqs.iter().filter_map(|r| r.error.clone()).collect();
        assert!(failed.is_empty(), "{} of 256 failed: {:?}", failed.len(), &failed[..failed.len().min(3)]);
        assert!(reqs.iter().all(|r| r.tokens > 0 && r.ttft.is_some()));
        // (they were in flight together: the last began before most had their last token)
        let last_begun = reqs.iter().filter_map(|r| r.first).max().unwrap();
        let done_before = reqs.iter().filter(|r| r.last.is_some_and(|l| l < last_begun)).count();
        assert!(done_before < 256, "{done_before} were done before the last had its first token");
    }

    /// A conversation (`short*3`) against the real handler and scheduler over the made-up model, whose cache keeps a prompt's full pages: each turn is answered, the later turns send what
    /// came before (their prompts are longer each time), and the server finds the earlier turns' pages in its cache. The round has the first turns' first token and the later turns' apart.
    #[test]
    fn a_conversations_later_turns_send_what_came_before_and_find_it_in_the_cache() {
        let mut f = crate::sched::tests::Fake::new(512, 64);
        f.decode_delay = Duration::from_millis(1);
        // (a server that tells what was found, as the one the bench starts is: one caller)
        let rt = crate::runtime::context::Context::new();
        rt.tell_cached.store(true, std::sync::atomic::Ordering::Relaxed);
        let addr = crate::server::tests::serve_fake_in(f, None, 4, false, None, &[], rt);
        let url = format!("http://{addr}");
        let stats = || {
            get_json_by(&agent(), &format!("{url}/stats")).map(|v| (v["prompt_tokens"].as_f64().unwrap(), v["prefix_hit_tokens"].as_f64().unwrap())).unwrap()
        };
        let talk = Talk { kind: "short", seed: 7, turns: 3, max_tokens: 24, content: prompt("short", 7).unwrap(), from: None, plain: false };
        let turns = converse(&agent(), &url, "fake", &talk);
        let errors = || turns.iter().map(|r| r.error.clone()).collect::<Vec<_>>();
        assert_eq!(turns.iter().map(|r| r.turn).collect::<Vec<_>>(), vec![0, 1, 2], "{:?}", errors());
        assert!(turns.iter().all(|r| r.error.is_none() && r.tokens > 0), "{:?}", errors());
        let (run, hit) = stats();
        assert!(hit >= 2.0 * crate::kv::PAGE as f64 && hit < run, "{hit} of {run} prompt tokens found in the cache");
        let mut seed = 100;
        let r = round(&agent(), &url, "fake", "short*3", 2, &mut seed, 24);
        assert!(r.errors == 0 && r.ttft.is_some() && r.ttft_later.is_some() && r.prefill.is_none());
        // (one request each: no later turns)
        assert!(round(&agent(), &url, "fake", "short", 2, &mut seed, 8).ttft_later.is_none());
    }

    #[test]
    fn the_report_puts_the_engines_side_by_side_by_tier_and_model() {
        let dir = std::env::temp_dir().join(format!("glyd-bench-report-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("4080s")).unwrap();
        let result = |engine: &str, source: &str, level: Option<&str>, bits: f64, params: f64, tps: f64| {
            let c = |prompt: &str, conc: u64, d: f64| json!({"prompt": prompt, "conc": conc, "errors": 0, "decode_tps_per_user": stats(&[d]), "agg_tps": stats(&[d * conc as f64 * 0.9]), "ttft_s": stats(&[0.5])});
            json!({"schema": SCHEMA, "label": format!("{engine} Q4_K_M"), "machine": {"gpu": "NVIDIA GeForce RTX 4080 SUPER", "memory_mib": 16376.0, "driver": "580.1", "cpu": "c", "cpu_threads": 32},
                "model": {"id": "x", "level": level, "source": source, "bits": bits, "params_b": params}, "server": {"engine": engine, "started_by_bench": engine == "glyd"},
                "config": {"loads": ["short:1", "short:4", "4k:1"], "runs": 3, "max_tokens": 256}, "peak_mib": 9000, "cells": [c("short", 1, tps), c("short", 4, tps), c("4k", 1, tps)]})
        };
        let put = |name: &str, v: Value| std::fs::write(dir.join("4080s").join(name), v.to_string()).unwrap();
        put("glyd-gemma-wren.json", result("glyd", "google/gemma-4-12B-it", Some("wren"), 4.53, 12.0, 80.0));
        put("llama.cpp-gemma-Q4_0.json", result("llama.cpp", "google/gemma-4-12B-it", None, 4.61, 12.0, 70.0));
        put("glyd-q38-wren.json", result("glyd", "Qwen/Qwen3.8-27B", Some("wren"), 4.53, 27.0, 31.0));
        put("llama.cpp-q38-Q4_K_M.json", result("llama.cpp", "Qwen/Qwen3.8-27B", None, 4.9, 27.0, 12.0));
        std::fs::write(dir.join("4080s/llama.cpp-gemma-Q4_0.cmd"), "server: llama-server -m x.gguf").unwrap();
        std::fs::write(dir.join("4080s/ollama-gemma-Q4_0.skip"), "no ollama here").unwrap();
        let t = report(&dir, "Consumer benchmarks").unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert!(t.contains("## NVIDIA GeForce RTX 4080 SUPER (16 GB tier)"), "{t}");
        // the largest model at 20 tokens/s or more: Glyd's 27B, llama.cpp's 12B (its 27B ran at 12)
        assert!(
            t.contains("| glyd | Qwen/Qwen3.8-27B | 27B | wren | 31.0 |") && t.contains("| llama.cpp | google/gemma-4-12B-it | 12B | Q4_K_M | 70.0 |"),
            "{t}"
        );
        // a model's rows, the most bits first, with the files beside them
        let (a, b) = (
            t.find("| llama.cpp | Q4_K_M | 4.61 | 70.0 |").unwrap(),
            t.find("| glyd | wren | 4.53 | 80.0 | 288.0 (x4) | 0.500 | 9000 | 0 | 4080s/glyd-gemma-wren.json |").unwrap(),
        );
        assert!(a < b && t.contains("4080s/llama.cpp-gemma-Q4_0.json, 4080s/llama.cpp-gemma-Q4_0.cmd"), "{t}");
        assert!(t.contains("## Not run\n\n- 4080s/ollama-gemma-Q4_0: no ollama here"), "{t}");
        assert_eq!((tier(8188.0), tier(12282.0), tier(16376.0), tier(24564.0), tier(32607.0), tier(81559.0), tier(6144.0)), (8, 12, 16, 24, 32, 80, 0));
        assert!(report(std::path::Path::new("/nonexistent-glyd"), "x").is_err());
    }

    /// A result says what a comparison groups and orders it by: the engine, the Hub repo whose weights the server runs, its bits a weight and parameters, as given (the
    /// made-up model's server, measured with --against as another engine's would be).
    #[test]
    fn a_result_keeps_the_engine_the_source_the_bits_and_the_parameters() {
        let mut f = crate::sched::tests::Fake::new(512, 64);
        f.decode_delay = Duration::from_millis(1);
        let addr = crate::server::tests::serve_fake(f, None, 4);
        let out = std::env::temp_dir().join(format!("glyd-bench-fields-{}.json", std::process::id()));
        let words = [
            "bench",
            "--against",
            &format!("http://{addr}"),
            "--loads",
            "short:1",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--max-tokens",
            "8",
            "--quiet",
            "--engine",
            "llama.cpp",
            "--source",
            "google/gemma-4-12B-it",
            "--bits",
            "4.61",
            "--params",
            "12",
            "--out",
            &out.to_string_lossy(),
        ];
        measure(&Args::from(words.iter().map(|w| w.to_string()))).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        std::fs::remove_file(&out).ok();
        assert_eq!(v["server"]["engine"], "llama.cpp");
        assert_eq!(
            (v["model"]["source"].as_str(), v["model"]["bits"].as_f64(), v["model"]["params_b"].as_f64()),
            (Some("google/gemma-4-12B-it"), Some(4.61), Some(12.0)),
            "{}",
            v["model"]
        );
    }

    /// The server the bench starts is asked for as many users as the heaviest load sends, up to the scheduler's limit: not 8 (64 at once ran 8 and queued 56);
    /// `--users` says otherwise, and a server that holds fewer is said to.
    #[test]
    fn the_server_takes_as_many_users_as_the_loads_send() {
        let args = |extra: &[&str]| Args::from(["bench", "m"].iter().chain(extra).map(|s| s.to_string()));
        assert_eq!(users_asked(&args(&[]), &parse_loads("short:1,short:64").unwrap()).unwrap(), 64);
        assert_eq!(users_asked(&args(&[]), &suite("gate").unwrap()).unwrap(), 8);
        assert_eq!(users_asked(&args(&[]), &suite("occupancy").unwrap()).unwrap(), 64);
        // (the full suite's 256 at once: the most `serve` takes, the rest queued)
        assert_eq!(users_asked(&args(&[]), &suite("full").unwrap()).unwrap(), crate::sched::MAX_USERS);
        assert_eq!(users_asked(&args(&["--users", "12"]), &suite("occupancy").unwrap()).unwrap(), 12);
        assert!(users_asked(&args(&["--users", "0"]), &suite("gate").unwrap()).is_err());
        assert!(held_note(64, Some(24)).unwrap().contains("runs 24 requests at once") && held_note(64, Some(64)).is_none() && held_note(8, None).is_none());
    }

    #[test]
    fn suites_and_loads_are_read() {
        assert_eq!(suite("occupancy").unwrap(), vec![("short".to_string(), 1), ("short".to_string(), 8), ("short".to_string(), 32), ("short".to_string(), 64)]);
        assert_eq!(suite("gate").unwrap().len(), 4);
        assert!(suite("full").unwrap().contains(&("short".to_string(), 256)));
        assert_eq!(parse_loads("short:1,4k:8").unwrap(), vec![("short".to_string(), 1), ("4k".to_string(), 8)]);
        assert!(parse_loads("short").is_err() && parse_loads("short:0").is_err());
        // requests one after another: the kind carries the time between them, and is the load's name in the result
        assert_eq!(parse_loads("4k+250ms:8").unwrap(), vec![("4k+250ms".to_string(), 8)]);
        assert_eq!(kind_parts("4k+250ms").unwrap(), Kind { prompt: "4k", plain: false, gap: Duration::from_millis(250), turns: 1, arrivals: None });
        assert_eq!(kind_parts("short").unwrap(), Kind { prompt: "short", plain: false, gap: Duration::ZERO, turns: 1, arrivals: None });
        // a conversation: the turns, with or without a time between the conversations' starts
        assert!(kind_parts("plain/1k*4").is_ok_and(|k| k.plain && k.prompt == "1k" && k.turns == 4));
        assert_eq!(kind_parts("1k*4").unwrap(), Kind { prompt: "1k", plain: false, gap: Duration::ZERO, turns: 4, arrivals: None });
        assert_eq!(kind_parts("1k*4+250ms").unwrap(), Kind { prompt: "1k", plain: false, gap: Duration::from_millis(250), turns: 4, arrivals: None });
        assert_eq!(parse_loads("1k*4:8").unwrap(), vec![("1k*4".to_string(), 8)]);
        assert!(parse_loads("1k*1:8").is_err() && parse_loads("1k*x:8").is_err() && parse_loads("5k*4:8").is_err());
        assert!(suite("chat").unwrap().iter().all(|(k, _)| k == "talk" || kind_parts(k).unwrap().turns == 4));
        // requests that begin alike: the notes the same for every seed, the question the seed's own, and last
        let (a, b) = (prompt("same1k", 1).unwrap(), prompt("same1k", 2).unwrap());
        let alike = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
        assert!(alike > 4000 && alike < a.len() && a != b && !a.starts_with('['), "{alike} of {}", a.len());
        assert!(prompt("same4k", 1).unwrap().len() > 3 * a.len() && prompt("1k", 1).unwrap().starts_with("[1] "));
        assert_eq!(parse_loads("same4k+250ms:8").unwrap(), vec![("same4k+250ms".to_string(), 8)]);
        assert!(parse_loads("sameshort:1").is_err() && parse_loads("same5k:1").is_err());
        assert!(suite("shared").unwrap().iter().all(|(k, n)| *n == 8 && (k.starts_with("same") || k == "agent*8")));
        assert!(parse_loads("4k+250:8").is_err() && parse_loads("4k+0ms:8").is_err() && parse_loads("5k+250ms:8").is_err());
        assert!(suite("arrive").unwrap().iter().all(|(k, n)| *n == 8 && !kind_parts(k).unwrap().gap.is_zero()));
    }

    #[test]
    fn the_band_is_the_measured_spread_and_a_slowdown_past_it_is_a_regression() {
        let base = runs(60.0, 0.004, 5);
        // the same speed: within the band
        let (_, _, worse, band, _) = judge(&base, &runs(60.0, 0.004, 5), &[], 3.0, 0.003, true).unwrap();
        assert!(worse.abs() < band, "{worse} {band}");
        // a 2% slowdown on a spread of 0.4%: past the band (3 * 1.25 * 0.004 * sqrt(2/5) = 0.95%)
        let (_, _, worse, band, _) = judge(&base, &runs(58.8, 0.004, 5), &[], 3.0, 0.003, true).unwrap();
        assert!(worse > band, "{worse} {band}");
        // the same 2% where the runs spread 3%: within the band (a noisy machine is held to less)
        let (_, _, worse, band, _) = judge(&runs(60.0, 0.03, 5), &runs(58.8, 0.03, 5), &[], 3.0, 0.003, true).unwrap();
        assert!(worse < band, "{worse} {band}");
        // a time is worse where it is longer
        let (_, _, worse, _, _) = judge(&runs(0.1, 0.004, 5), &runs(0.11, 0.004, 5), &[], 3.0, 0.003, false).unwrap();
        assert!(worse > 0.09);
    }

    #[test]
    fn the_base_is_mains_usual_result_not_its_last_alone() {
        // main's last run a third faster than its others: a candidate at the others' is no regression
        let hist = [0.103, 0.104, 0.096, 0.067, 0.103];
        let (mb, _, worse, band, _) = judge(&runs(0.067, 0.004, 5), &runs(0.103, 0.004, 5), &hist, 3.0, 0.003, false).unwrap();
        assert!((mb - 0.103).abs() < 1e-12 && worse <= band, "{mb} {worse} {band}");
        // a slowdown past main's usual still is one
        let (_, _, worse, band, _) = judge(&runs(0.067, 0.004, 5), &runs(0.2, 0.004, 5), &hist, 3.0, 0.003, false).unwrap();
        assert!(worse > band, "{worse} {band}");
        // fewer than three stored results: main's last
        let (mb, ..) = judge(&runs(0.067, 0.004, 5), &runs(0.103, 0.004, 5), &[0.103, 0.104], 3.0, 0.003, false).unwrap();
        assert!((mb - 0.067).abs() < 0.001, "{mb}");
    }

    #[test]
    fn sessions_that_differ_widen_the_band() {
        let (b, c) = (runs(60.0, 0.002, 5), runs(59.0, 0.002, 5));
        let (_, _, worse, tight, _) = judge(&b, &c, &[], 3.0, 0.003, true).unwrap();
        assert!(worse > tight);
        let (_, _, _, wide, source) = judge(&b, &c, &[60.0, 58.5, 61.5, 59.0, 60.5], 3.0, 0.003, true).unwrap();
        assert!(wide > tight && source == "the sessions' spread", "{wide}");
    }

    /// The owner's rule: a measurement's model was released within the last 6 months; dates are read as the Hub's createdAt gives them.
    #[test]
    fn a_models_age_is_counted_in_days_from_its_release() {
        let today = days_from_civil(2026, 11, 20);
        assert_eq!(age_days("2026-11-20", today), Some(0));
        assert_eq!(age_days("2026-05-23T01:17:15.000Z", today), Some(181));
        assert_eq!(age_days("2025-04-27T03:42:21.000Z", today), Some(572));
        assert!(age_days("2026-05-23", today).unwrap() <= MAX_MODEL_AGE_DAYS && age_days("2026-05-19", today).unwrap() > MAX_MODEL_AGE_DAYS);
        assert_eq!(age_days("not a date", today), None);
        assert_eq!(age_days("2026-13-01", today), None);
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2000, 3, 1), 11_017);
    }

    #[test]
    fn gpu_words_are_the_names_that_tell_neighbours_apart() {
        assert_eq!(gpu_word("NVIDIA GeForce RTX 4080 SUPER"), "RTX 4080 SUPER");
        assert_eq!(gpu_word("NVIDIA L4"), "L4");
        assert_eq!(gpu_word("NVIDIA A100-SXM4-80GB"), "A100");
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 4080 SUPER", 16376.0), Some(736.0));
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 4080", 16376.0), Some(716.8));
        // the occupancy check's datacenter cards and the consumer tiers' (a name's longer form before its shorter)
        assert_eq!(spec_bandwidth("NVIDIA H100 80GB HBM3", 81559.0), Some(3352.0));
        assert_eq!(spec_bandwidth("NVIDIA H100 PCIe", 81559.0), Some(2039.0));
        assert_eq!(spec_bandwidth("NVIDIA H100 NVL", 95830.0), Some(3938.0));
        assert_eq!(spec_bandwidth("NVIDIA H200", 143771.0), Some(4800.0));
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 4070 Ti SUPER", 16376.0), Some(672.0));
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 4070 SUPER", 12282.0), Some(504.2));
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 4060 Ti", 8188.0), Some(288.0));
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 3060 Ti", 8192.0), Some(448.0));
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 3060", 12288.0), Some(360.0));
        assert_eq!(spec_bandwidth("NVIDIA GeForce RTX 5070 Ti", 16303.0), Some(896.0));
        assert_eq!(spec_bandwidth("NVIDIA RTX A4000", 16376.0), Some(448.0));
    }

    #[test]
    fn the_compare_command_fails_a_synthetic_slowdown_and_passes_the_same_result() {
        let cell = |scale: f64| {
            json!({"prompt": "short", "conc": 1, "errors": 0, "decode_tps_per_user": runs(60.0 * scale, 0.004, 5), "agg_tps": runs(60.0 * scale, 0.004, 5),
            "prefill_tps": runs(5000.0 * scale, 0.004, 5), "ttft_s": runs(0.02 / scale, 0.004, 5)})
        };
        let file = |n: &str, scale: f64| {
            let p = std::env::temp_dir().join(format!("glyd-bench-test-{}-{n}.json", std::process::id()));
            let v = json!({"schema": SCHEMA, "machine": {"gpu": "g"}, "model": {"id": "m"}, "contention": {"busy_before": false}, "cells": [cell(scale)]});
            std::fs::write(&p, v.to_string()).unwrap();
            p.to_string_lossy().to_string()
        };
        let (base, same) = (file("base", 1.0), file("same", 1.0));
        let args = |extra: &[&str]| Args::from(["bench", "--compare", &base, &same].iter().chain(extra).map(|s| s.to_string()));
        // (--compare takes no value: the two files are the positionals)
        assert_eq!(compare(&args(&[])).unwrap(), 0);
        assert_eq!(compare(&args(&["--synthetic", "0.95"])).unwrap(), 1);
        assert_eq!(compare(&args(&["--synthetic", "0.999"])).unwrap(), 0);
        for n in ["base", "same"] {
            std::fs::remove_file(std::env::temp_dir().join(format!("glyd-bench-test-{}-{n}.json", std::process::id()))).ok();
        }
    }

    /// The server ends with the bench (`tie`): this test run again as the bench, with a `sleep` tied to it as its server, is ended by SIGTERM (as `timeout` ends it), and on Linux by
    /// SIGKILL too; the server is gone within seconds, not the minute it sleeps. (Its standard output is the pipe this test reads: the pipe's end comes when the bench and the server
    /// have both ended.)
    #[cfg(unix)]
    #[test]
    fn a_bench_that_is_ended_ends_its_server() {
        const NAME: &str = "bench::tests::a_bench_that_is_ended_ends_its_server";
        if std::env::var_os("GLYD_TEST_TIE_BENCH").is_some() {
            let mut server = Command::new("sleep");
            server.arg("60").stdin(Stdio::null()).stderr(Stdio::null());
            tie::on_exit(&mut server);
            let mut child = server.spawn().expect("sleep");
            tie::watch(child.id());
            println!("ready");
            let _ = child.wait();
            return;
        }
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        let sigs: &[i32] = if cfg!(target_os = "linux") { &[15, 9] } else { &[15] };
        for &sig in sigs {
            let mut bench = Command::new(std::env::current_exe().expect("the test binary"))
                .args(["--exact", NAME, "--nocapture", "--test-threads", "1"])
                .env("GLYD_TEST_TIE_BENCH", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .expect("the test binary again");
            let mut out = BufReader::new(bench.stdout.take().expect("piped"));
            let mut line = String::new();
            // (the harness's own line before it: "test NAME ... ready")
            while !line.trim_end().ends_with("ready") {
                line.clear();
                assert!(out.read_line(&mut line).expect("the bench's output") > 0, "the bench ended before its server started");
            }
            // SAFETY: a signal to the child this test started.
            assert_eq!(unsafe { kill(bench.id() as i32, sig) }, 0);
            bench.wait().expect("the bench ends");
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let mut rest = String::new();
                let _ = std::io::Read::read_to_string(&mut out, &mut rest);
                let _ = tx.send(());
            });
            assert!(rx.recv_timeout(Duration::from_secs(10)).is_ok(), "signal {sig}: the server outlived the bench");
        }
    }
}
