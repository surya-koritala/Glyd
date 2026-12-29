//! The engine's side of `glyd render`, and the wire between the two: a front that holds the tokenizer, the chat template and the readers of the replies sends each
//! sequence here as this server's own handlers send theirs to the scheduler (`sched::Submit`), and has its events back as they come. Two routes, off unless
//! the operator turns them on (`--engine-api`) and guarded by the server's key as the API is:
//!
//! - `GET /v1/glyd/engine`: what this engine is (`Hello`). A front reads it before it sends anything, and pairs with an engine of its own release alone.
//! - `POST /v1/glyd/engine/generate`: one sequence (`Ask`), answered by its events, a JSON object a line (`Said`), an empty line where there is none for a while.
//!
//! Nothing of a front's word is taken: every token id is one the model has, every number within what this server's own requests may ask, the priority what
//! the front's key may use, and a grammar is compiled here from its text. What the sequence finds in the cache is told by the rule of the server's own
//! requests (`told`).

use super::*;
use crate::constrain::{Calls, Spec};
use crate::ffi::Kind;
use crate::sampler::{Dry, Stage};
use crate::sched::{Finish, Progress, Thinking};
use serde::{Deserialize, Serialize};
use std::sync::mpsc::RecvTimeoutError;

/// The contract of the two routes. A release pairs with its own contract and version alone.
pub const CONTRACT: &str = "glyd-tokens/1";
pub(crate) const HELLO: &str = "/v1/glyd/engine";
pub(crate) const GENERATE: &str = "/v1/glyd/engine/generate";
pub(crate) const OFF: &str = "this server does not answer glyd render: its operator turns that on with --engine-api";

/// How long a stream is silent before a line that says nothing, by which each side knows that the other is there.
pub(super) const BEAT: Duration = Duration::from_millis(500);
/// The events one write holds at most.
const MOST_EVENTS: usize = 256;
/// The stop tokens an ask may carry: a request's own (`MAX_STOP_IDS`) and the front's end tokens beside them.
const MOST_ENDS: usize = MAX_STOP_IDS + 64;
/// The tokens a mark of the thinking may be, and those put in around its close.
const MOST_MARK: usize = 256;
const MOST_PUT: usize = 1 << 16;
/// The samplers an order may name (one may come more than once).
const MOST_STAGES: usize = 64;

pub(crate) fn is_path(p: &str) -> bool {
    p == HELLO || p == GENERATE
}

/// What an engine says of itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Hello {
    pub contract: String,
    pub version: String,
    pub model: String,
    /// The model's name on the Hub and its commit, where the server knows them.
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub context: usize,
    /// The tokens the model has a logit for, and the digest of what each one stands for (`Tok::digest`).
    pub vocab: usize,
    pub tokens: String,
    /// The tokens a reply ends at.
    pub ends: Vec<u32>,
    pub concurrency: usize,
    /// Whether the model writes text (an embedding model does not).
    pub writes: bool,
}

/// The `repo` or the `revision` of the release that `model` (/v1/glyd/info's) is of: its own, or its `source`'s where it is served from a folder of the cache, as a
/// model packed when it was first loaded is.
fn release(model: Option<&Value>, key: &str) -> Option<String> {
    let of = |v: &Value| v.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
    model.and_then(|m| of(m).or_else(|| m.get("source").and_then(of)))
}

impl Hello {
    fn of(sh: &Shared) -> std::result::Result<Hello, String> {
        let info = sh.rt.info.get();
        let model = info.and_then(|i| i.about.iter().find(|(k, _)| *k == "model")).map(|(_, v)| v);
        let said = |k: &str| release(model, k);
        Ok(Hello {
            contract: CONTRACT.into(),
            version: env!("CARGO_PKG_VERSION").into(),
            model: sh.name.clone(),
            repo: said("repo"),
            revision: said("revision"),
            context: sh.window,
            vocab: sh.vocab,
            tokens: sh.tok.digest(sh.vocab)?,
            ends: sh.tok.ends(sh.chat.as_ref()),
            concurrency: info.map_or(0, |i| i.concurrency),
            writes: sh.rt.embedding.get().is_none(),
        })
    }
}

/// One sequence as it is asked of an engine: a `Submit` less what only the asking process has.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Ask {
    prompt: Vec<u32>,
    max_new: usize,
    ignore_eos: bool,
    logprobs: Option<usize>,
    stop_ids: Vec<u32>,
    progress: bool,
    scope: u64,
    pin: u32,
    /// None where the request names none.
    priority: Option<i32>,
    sampling: Sampling,
    thinking: Option<Think>,
    constraint: Option<Spec>,
    calls: Option<Held>,
}

/// `sampler::Params` as numbers and names.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sampling {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    logit_bias: Vec<(u32, f32)>,
    allowed: Vec<u32>,
    min_tokens: usize,
    seed: u64,
    any_seed: bool,
    repeat_last_n: Option<usize>,
    dry: Option<DryOf>,
    typical_p: f32,
    top_n_sigma: f32,
    xtc_probability: f32,
    xtc_threshold: f32,
    mirostat: u8,
    mirostat_tau: f32,
    mirostat_eta: f32,
    order: Vec<String>,
    dynatemp_range: f32,
    dynatemp_exponent: f32,
    adaptive_target: f32,
    adaptive_decay: f32,
    prompt_logprobs: Option<usize>,
    bad_words: Vec<Vec<u32>>,
    resume: Vec<u32>,
    logprob_ids: Vec<u32>,
    question: bool,
    no_draft: bool,
    end_token: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DryOf {
    multiplier: f32,
    base: f32,
    allowed_length: usize,
    last_n: Option<usize>,
    breakers: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Think {
    open: Vec<u32>,
    close: Vec<u32>,
    inside: bool,
    budget: Option<usize>,
    message: Vec<u32>,
    after: Vec<u32>,
}

/// `constrain::Calls`: its grammars as they were asked for, its marks as the bytes they are found by.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    grammar: Spec,
    first: Option<Spec>,
    open: Vec<u8>,
    close: Vec<u8>,
    think: Option<(Vec<u8>, Vec<u8>, bool)>,
    started: bool,
    ids: Vec<(String, u32)>,
}

impl Ask {
    /// The sequence `sub` as an engine is asked for it, `ends` its stop tokens beside its own; a count past the model's `vocab` or the context's `window`, which asks for
    /// no more than the whole of it, is sent as the whole (`check`). Err: what of it token ids do not carry, in words.
    pub(super) fn of(sub: &Submit, ends: &[u32], vocab: usize, window: usize) -> std::result::Result<Ask, String> {
        let (r, p) = (&sub.reply, &sub.reply.params);
        if !sub.images.is_empty() {
            return Err("glyd render sends its engines token ids alone: an image is not one".into());
        }
        if r.adapter != 0 {
            return Err("glyd render does not send a LoRA adapter's requests to its engines yet".into());
        }
        if p.counted.is_some() {
            return Err("glyd render does not serve a managed platform's routes yet".into());
        }
        let mut stop_ids = r.stop_ids.clone();
        if !r.ignore_eos {
            stop_ids.extend(ends);
            stop_ids.sort_unstable();
            stop_ids.dedup();
        }
        Ok(Ask {
            prompt: sub.prompt.clone(),
            max_new: r.max_new.min(window),
            ignore_eos: r.ignore_eos,
            logprobs: r.logprobs,
            stop_ids,
            progress: r.progress,
            scope: sub.scope,
            pin: sub.pin,
            priority: (sub.priority != 0).then_some(sub.priority),
            sampling: Sampling {
                temperature: p.temperature,
                top_k: p.top_k.min(vocab),
                top_p: p.top_p,
                min_p: p.min_p,
                repetition_penalty: p.repetition_penalty,
                presence_penalty: p.presence_penalty,
                frequency_penalty: p.frequency_penalty,
                logit_bias: p.logit_bias.clone(),
                allowed: p.allowed.clone(),
                min_tokens: p.min_tokens.min(window),
                seed: p.seed,
                any_seed: p.any_seed,
                repeat_last_n: p.repeat_last_n.map(|n| n.min(window)),
                dry: p.dry.as_ref().map(|d| DryOf {
                    multiplier: d.multiplier,
                    base: d.base,
                    allowed_length: d.allowed_length.min(window),
                    last_n: d.last_n.map(|n| n.min(window)),
                    breakers: d.breakers.to_vec(),
                }),
                typical_p: p.typical_p,
                top_n_sigma: p.top_n_sigma,
                xtc_probability: p.xtc_probability,
                xtc_threshold: p.xtc_threshold,
                mirostat: p.mirostat,
                mirostat_tau: p.mirostat_tau,
                mirostat_eta: p.mirostat_eta,
                order: Stage::names(&p.order).into_iter().map(str::to_string).collect(),
                dynatemp_range: p.dynatemp_range,
                dynatemp_exponent: p.dynatemp_exponent,
                adaptive_target: p.adaptive_target,
                adaptive_decay: p.adaptive_decay,
                prompt_logprobs: p.prompt_logprobs,
                bad_words: p.bad_words.clone(),
                resume: p.resume.clone(),
                logprob_ids: p.logprob_ids.clone(),
                question: p.question,
                no_draft: p.no_draft,
                end_token: p.end_token.is_some(),
            },
            thinking: p.thinking.as_ref().map(|t| Think {
                open: t.open.clone(),
                close: t.close.clone(),
                inside: t.inside,
                budget: t.budget.map(|n| n.min(window)),
                message: t.message.clone(),
                after: t.after.clone(),
            }),
            constraint: p.constraint.as_ref().map(|c| c.spec().clone()),
            calls: p.calls.as_ref().map(|c| Held {
                grammar: c.grammar.spec().clone(),
                first: c.first.as_ref().map(|f| f.spec().clone()),
                open: c.open.clone(),
                close: c.close.clone(),
                think: c.think.clone(),
                started: c.started,
                ids: c.ids().to_vec(),
            }),
        })
    }

    /// Whether every id and number of it is one this server's own requests may have. Err: the first that is not, in words.
    pub(super) fn check(&self, vocab: usize, window: usize) -> std::result::Result<(), String> {
        let s = &self.sampling;
        if self.prompt.is_empty() {
            return Err("an empty prompt".into());
        }
        let ids = |name: &str, l: &[u32], most: usize| {
            if l.len() > most {
                return Err(format!("{name}: {} token ids, where at most {most} are taken", l.len()));
            }
            match l.iter().find(|&&t| t as usize >= vocab) {
                Some(t) => Err(format!("{name}: the token id {t} is not one of the model's {vocab}")),
                None => Ok(()),
            }
        };
        ids("prompt", &self.prompt, window)?;
        ids("resume", &s.resume, RESUME_MOST)?;
        if self.prompt.len() + s.resume.len() + 1 > window {
            return Err(format!("{} tokens, where the context holds {window}", self.prompt.len() + s.resume.len()));
        }
        ids("stop_ids", &self.stop_ids, MOST_ENDS)?;
        ids("allowed", &s.allowed, vocab)?;
        ids("logprob_ids", &s.logprob_ids, MAX_LOGPROB_IDS)?;
        ids("logit_bias", &s.logit_bias.iter().map(|b| b.0).collect::<Vec<_>>(), vocab)?;
        if s.bad_words.len() > MAX_BAD_WORDS || s.bad_words.iter().any(Vec::is_empty) {
            return Err(format!("bad_words: at most {MAX_BAD_WORDS}, each of at least one token"));
        }
        ids("bad_words", &s.bad_words.concat(), MAX_BAD_WORD_TOKENS)?;
        if let Some(d) = &s.dry {
            ids("dry.breakers", &d.breakers, vocab)?;
            if !d.breakers.is_sorted() {
                return Err("dry.breakers: token ids in ascending order".into());
            }
        }
        if let Some(t) = &self.thinking {
            ids("thinking.open", &t.open, MOST_MARK)?;
            ids("thinking.close", &t.close, MOST_MARK)?;
            ids("thinking.message", &t.message, MOST_PUT)?;
            ids("thinking.after", &t.after, MOST_PUT)?;
        }
        if let Some(c) = &self.calls {
            ids("calls.ids", &c.ids.iter().map(|i| i.1).collect::<Vec<_>>(), MOST_MARK)?;
            let marks = [Some(&c.open), Some(&c.close), c.think.as_ref().map(|t| &t.0), c.think.as_ref().map(|t| &t.1)];
            if marks.into_iter().flatten().any(|m| m.len() > MOST_MARK * 16) || c.open.is_empty() {
                return Err("calls: a mark of no bytes, or of too many".into());
            }
        }
        if self.max_new == 0 {
            return Err("max_new must be at least 1".into());
        }
        let dry = s.dry.as_ref();
        for (name, n, most) in [
            ("max_new", Some(self.max_new), window),
            ("min_tokens", Some(s.min_tokens), window),
            ("repeat_last_n", s.repeat_last_n, window),
            ("dry.last_n", dry.and_then(|d| d.last_n), window),
            ("dry.allowed_length", dry.map(|d| d.allowed_length), window),
            ("thinking.budget", self.thinking.as_ref().and_then(|t| t.budget), window),
            ("top_k", Some(s.top_k), vocab),
        ] {
            if n.is_some_and(|n| n > most) {
                return Err(format!("{name}: more than {most}"));
            }
        }
        let most = max_logprobs().max(0) as usize;
        for (name, n) in [("logprobs", self.logprobs), ("prompt_logprobs", s.prompt_logprobs)] {
            if n.is_some_and(|n| n > most) {
                return Err(format!("{name}: more than the {most} this engine lists at a place (--max-logprobs)"));
            }
        }
        if self.pin > 3600 {
            return Err("pin: at most 3600 seconds".into());
        }
        if s.order.len() > MOST_STAGES {
            return Err(format!("order: at most {MOST_STAGES} samplers"));
        }
        let any = f32::MAX;
        for (name, x, lo, hi) in [
            ("temperature", s.temperature, 0.0, 2.0),
            ("top_p", s.top_p, f32::MIN_POSITIVE, 1.0),
            ("min_p", s.min_p, 0.0, 1.0),
            ("repetition_penalty", s.repetition_penalty, f32::MIN_POSITIVE, any),
            ("presence_penalty", s.presence_penalty, -2.0, 2.0),
            ("frequency_penalty", s.frequency_penalty, -2.0, 2.0),
            ("typical_p", s.typical_p, f32::MIN_POSITIVE, 1.0),
            ("top_n_sigma", s.top_n_sigma, -any, any),
            ("xtc_probability", s.xtc_probability, 0.0, 1.0),
            ("xtc_threshold", s.xtc_threshold, 0.0, 1.0),
            ("mirostat", f32::from(s.mirostat), 0.0, 2.0),
            ("mirostat_tau", s.mirostat_tau, 0.0, any),
            ("mirostat_eta", s.mirostat_eta, 0.0, any),
            ("dynatemp_range", s.dynatemp_range, 0.0, any),
            ("dynatemp_exponent", s.dynatemp_exponent, 0.0, any),
            ("adaptive_target", s.adaptive_target, -any, 1.0),
            ("adaptive_decay", s.adaptive_decay, 0.0, 0.99),
            ("dry.multiplier", dry.map_or(0.0, |d| d.multiplier), 0.0, any),
            ("dry.base", dry.map_or(1.0, |d| d.base), 1.0, any),
        ] {
            // (a number that is none is in no range)
            if !(lo..=hi).contains(&x) {
                return Err(format!("{name}: {x} is outside what a request may ask"));
            }
        }
        match s.logit_bias.iter().find(|b| !(-100.0..=100.0).contains(&b.1)) {
            Some(b) => Err(format!("logit_bias: {} is outside -100 to 100", b.1)),
            None => Ok(()),
        }
    }

    /// The prompt and the reply it asks for, its grammars compiled here. Once `check` has passed it.
    pub(super) fn reply(self, sh: &Shared) -> std::result::Result<(Vec<u32>, Reply), String> {
        let s = self.sampling;
        let compiled = |spec: &Spec| sh.tok.grammars(sh.vocab)?.compile(spec);
        let calls = match self.calls {
            None => None,
            Some(c) => {
                let grammar = compiled(&c.grammar)?;
                let mut made: Calls = sh.tok.grammars(sh.vocab)?.calls_with(grammar, c.open, c.close, c.ids);
                made.first = c.first.as_ref().map(compiled).transpose()?;
                (made.think, made.started) = (c.think, c.started);
                Some(Arc::new(made))
            }
        };
        let params = Params {
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            repetition_penalty: s.repetition_penalty,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            logit_bias: s.logit_bias,
            allowed: s.allowed,
            min_tokens: s.min_tokens,
            constraint: self.constraint.as_ref().map(compiled).transpose()?,
            calls,
            thinking: self.thinking.map(|t| Thinking {
                open: t.open,
                close: t.close,
                inside: t.inside,
                budget: t.budget,
                count: Arc::default(),
                message: t.message,
                after: t.after,
            }),
            seed: s.seed,
            any_seed: s.any_seed,
            repeat_last_n: s.repeat_last_n,
            dry: s.dry.map(|d| Dry {
                multiplier: d.multiplier,
                base: d.base,
                allowed_length: d.allowed_length,
                last_n: d.last_n,
                breakers: Arc::new(d.breakers),
            }),
            typical_p: s.typical_p,
            top_n_sigma: s.top_n_sigma,
            xtc_probability: s.xtc_probability,
            xtc_threshold: s.xtc_threshold,
            mirostat: s.mirostat,
            mirostat_tau: s.mirostat_tau,
            mirostat_eta: s.mirostat_eta,
            order: crate::sampler::order_of_names(&s.order.iter().map(String::as_str).collect::<Vec<_>>())?,
            dynatemp_range: s.dynatemp_range,
            dynatemp_exponent: s.dynatemp_exponent,
            adaptive_target: s.adaptive_target,
            adaptive_decay: s.adaptive_decay,
            prompt_logprobs: s.prompt_logprobs,
            bad_words: s.bad_words,
            end_token: s.end_token.then(|| Arc::new(AtomicU32::new(u32::MAX))),
            counted: None,
            resume: s.resume,
            logprob_ids: s.logprob_ids,
            question: s.question,
            no_draft: s.no_draft,
        };
        let max_new = self.max_new.min(sh.window.saturating_sub(self.prompt.len()));
        let reply =
            Reply { params, max_new, ignore_eos: self.ignore_eos, logprobs: self.logprobs, stop_ids: self.stop_ids, progress: self.progress, adapter: 0 };
        Ok((self.prompt, reply))
    }
}

/// One line of an engine's answer. A log-probability goes as the bits of its number, so that it is the same number on both sides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Said {
    /// What the sequence found of its prompt in the cache, and what it left there: before the events it was known with, and again where it changes.
    Use {
        cached: u32,
        created: u32,
    },
    Token(u32),
    Lp {
        token: u32,
        bits: u64,
        rank: u32,
        top: Vec<(u32, u64)>,
    },
    Progress {
        done: usize,
        total: usize,
        cached: usize,
    },
    End {
        how: How,
        /// The token that ended the reply, where the request asks for its token ids.
        end_token: Option<u32>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum How {
    Stop,
    Length,
    Stopped,
    /// The status the engine would have answered with, and why.
    Failed {
        status: u16,
        words: String,
    },
}

impl Said {
    fn of(ev: Ev, end_token: Option<&AtomicU32>) -> Said {
        match ev {
            Ev::Token(t) => Said::Token(t),
            Ev::Lp(l) => Said::Lp { token: l.token, bits: l.logprob.to_bits(), rank: l.rank, top: l.top.into_iter().map(|(t, x)| (t, x.to_bits())).collect() },
            Ev::Progress(p) => Said::Progress { done: p.done, total: p.total, cached: p.cached },
            Ev::End(r) => Said::End {
                how: match r {
                    Ok(Finish::Stop) => How::Stop,
                    Ok(Finish::Length) => How::Length,
                    Ok(Finish::Stopped) => How::Stopped,
                    Err(e) => How::Failed { status: failure_status(&e), words: e.msg },
                },
                end_token: end_token.map(|e| e.load(Ordering::Relaxed)).filter(|&t| t != u32::MAX),
            },
        }
    }

    /// The event it stands for (None: `Use`, which is none).
    pub(super) fn event(self) -> Option<Ev> {
        Some(match self {
            Said::Use { .. } => return None,
            Said::Token(t) => Ev::Token(t),
            Said::Lp { token, bits, rank, top } => {
                Ev::Lp(Lp { token, logprob: f64::from_bits(bits), top: top.into_iter().map(|(t, x)| (t, f64::from_bits(x))).collect(), rank })
            }
            Said::Progress { done, total, cached } => Ev::Progress(Progress { done, total, cached }),
            Said::End { how, .. } => Ev::End(match how {
                How::Stop => Ok(Finish::Stop),
                How::Length => Ok(Finish::Length),
                How::Stopped => Ok(Finish::Stopped),
                How::Failed { status, words } => Err(Error::of(Kind::Refused(status), words)),
            }),
        })
    }

    /// Whether every token it names is one of the model's.
    pub(super) fn within(&self, vocab: usize) -> bool {
        let one = |t: u32| (t as usize) < vocab;
        match self {
            Said::Token(t) => one(*t),
            Said::Lp { token, top, .. } => one(*token) && top.iter().all(|t| one(t.0)),
            Said::End { end_token, .. } => end_token.is_none_or(one),
            Said::Use { .. } | Said::Progress { .. } => true,
        }
    }
}

/// `--engine-api`: the two routes answered from here on. Refused where the model's requests are not token ids alone, and on an address other computers reach
/// with neither a key nor certificates the clients must show (`--insecure-no-auth` does not stand for one).
pub fn begin(a: &crate::args::Args) -> std::result::Result<(), crate::ui::Refusal> {
    use crate::ui::Refusal;
    let host = a.flag("host").unwrap_or("127.0.0.1");
    if a.has("with") {
        return Err(Refusal::new("--engine-api is of one model, and --with serves two", "Leave out one of the two"));
    }
    if crate::variant::served().is_some() {
        return Err(Refusal::new(
            "--engine-api: a variant's prompt and settings are put into requests, and token ids are none",
            "Serve the variant's base model with --engine-api, and give glyd render the settings",
        ));
    }
    let local = crate::cli::uds_of(a).is_some() || is_loopback_addr(host);
    if !local && crate::cli::api_key(a).is_none() && !certificates_needed() {
        return Err(Refusal::new(
            format!("--engine-api on {host}, an address other computers reach, needs the server's key or clients' certificates"),
            "GLYD_API_KEY=KEY glyd serve MODEL --engine-api --host ADDRESS (glyd render is given the same key in GLYD_ENGINE_KEY), or --tls-client-auth required",
        ));
    }
    crate::runtime::context::Context::current().engine_api.store(true, Ordering::Relaxed);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn certificates_needed() -> bool {
    tls::current().is_some_and(|t| t.files().client_auth == tls::ClientAuth::Required)
}

#[cfg(target_arch = "wasm32")]
fn certificates_needed() -> bool {
    false
}

/// The cache scope here of the scope `said` by a front: a digest of it in a domain of its own, so that it is none this server makes itself (`salt_of`,
/// `sched::image_scope`); 0, a request with no scope, stays 0, and any other is never 0.
pub(super) fn scope_in(said: u64) -> u64 {
    if said == 0 {
        return 0;
    }
    use sha2::{Digest, Sha256};
    let mut b = b"glyd-tokens/1 scope\0".to_vec();
    b.extend_from_slice(&said.to_le_bytes());
    let d: [u8; 32] = Sha256::digest(&b).into();
    u64::from_le_bytes(d[..8].try_into().expect("8 bytes")) | 1
}

/// The two routes, once `dispatch` has let the request in.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, path: &str) {
    if path == HELLO {
        return match Hello::of(sh).and_then(|h| serde_json::to_vec(&h).map_err(|e| e.to_string())) {
            Ok(b) => respond_with(s, 200, "application/json", &req.cors, &b),
            Err(why) => respond_with(s, 500, "application/json", &req.cors, error_body(&why, 500).as_bytes()),
        };
    }
    let refuse = |s: &mut dyn Conn, code: u16, why: &str| {
        respond_with(s, code, "application/json", &retry_headers(&req.cors, code, why), error_body(why, code).as_bytes())
    };
    let ask: Ask = match json_body(req) {
        Err((code, why)) => return refuse(s, code, &why),
        Ok(b) => match serde_json::from_slice(&b) {
            Ok(a) => a,
            Err(e) => return refuse(s, 400, &format!("not a request of {CONTRACT}: {e}")),
        },
    };
    req.body.done();
    let named = ask.priority.map_or(Value::Null, |p| Value::Number(p.to_string()));
    let (scope, pin) = (scope_in(ask.scope), ask.pin);
    let ready = ask
        .check(sh.vocab, sh.window)
        .and_then(|()| priority_in(sh, &tools::obj(vec![("priority", named)]), caller()))
        .and_then(|p| ask.reply(sh).map(|(prompt, reply)| (prompt, reply, p)));
    let (prompt, reply, priority) = match ready {
        Ok(r) => r,
        Err(why) => return refuse(s, 400, &why),
    };
    // (tracked as every request that runs is, so that the operator's cancel of all of them reaches it)
    let Some(tracked) = Tracked::begin(&sh.rt, &format!("render-{}", crate::service::random_hex(16))) else {
        return refuse(s, 503, "the engine cannot take the request: try again");
    };
    let h = match (Remote { tx: tx.clone(), window: sh.window }).start_in(&prompt, Vec::new(), &reply, (scope, pin, priority)) {
        Ok(h) => told(sh, scope, h),
        Err(e) => {
            tracked.failed(&e.msg);
            return refuse(s, 503, &e.msg);
        }
    };
    tracked.seq(&h.abort);
    if !stream(s, &h, &req.cors, &tracked) {
        h.abort.store(true, Ordering::Relaxed);
        tracked.gone();
    }
}

/// The events of `h` as they come, until its end. False: the front is gone.
fn stream(s: &mut dyn Conn, h: &Handle, cors: &str, tracked: &Tracked) -> bool {
    let stopped = || Ev::End(Err(Error::of(Kind::Refused(503), "the engine stopped")));
    let wait = || match h.events.recv_timeout(BEAT) {
        Ok(ev) => Some(ev),
        Err(RecvTimeoutError::Timeout) => None,
        Err(RecvTimeoutError::Disconnected) => Some(stopped()),
    };
    // (a sequence that is refused at once is answered with its own status, by which the front knows whether another engine may take it)
    let mut next = match wait() {
        Some(Ev::End(Err(e))) => {
            tracked.failed(&e.msg);
            let code = failure_status(&e);
            respond_with(s, code, "application/json", &retry_headers(cors, code, &e.msg), error_body(&e.msg, code).as_bytes());
            return true;
        }
        ev => ev,
    };
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\n{cors}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    if s.write_all(head.as_bytes()).is_err() {
        return false;
    }
    let mut known = (0, 0);
    loop {
        let events: Vec<Ev> = next.into_iter().chain(h.events.try_iter().take(MOST_EVENTS)).collect();
        // (set before the events they are read with)
        let use_ = (h.cached.load(Ordering::Relaxed), h.created.load(Ordering::Relaxed));
        let mut said = Vec::with_capacity(events.len() + 1);
        if use_ != known {
            known = use_;
            said.push(Said::Use { cached: use_.0, created: use_.1 });
        }
        said.extend(events.into_iter().map(|ev| Said::of(ev, h.end_token.as_deref())));
        let over = match said.last() {
            Some(Said::End { how, .. }) => {
                if let How::Failed { words, .. } = how {
                    tracked.failed(words);
                }
                true
            }
            _ => false,
        };
        let mut lines: Vec<u8> = Vec::new();
        for x in &said {
            if serde_json::to_writer(&mut lines, x).is_err() {
                return false;
            }
            lines.push(b'\n');
        }
        if lines.is_empty() {
            lines.push(b'\n');
        }
        let mut chunk = format!("{:x}\r\n", lines.len()).into_bytes();
        chunk.append(&mut lines);
        chunk.extend_from_slice(if over { b"\r\n0\r\n\r\n" } else { b"\r\n" });
        let sent = s.write_all(&chunk).and_then(|()| s.flush()).is_ok();
        if over {
            return true;
        }
        if !sent || s.gone() {
            return false;
        }
        next = wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_release_is_told_of_a_model_in_the_cache_too() {
        let of = |t: &str| {
            let v = json::parse(t).unwrap();
            (release(Some(&v), "repo"), release(Some(&v), "revision"))
        };
        let both = (Some("a/b".to_string()), Some("c".to_string()));
        assert_eq!(of(r#"{"repo":"a/b","revision":"c","source":null}"#), both);
        assert_eq!(of(r#"{"repo":null,"revision":null,"source":{"repo":"a/b","revision":"c"}}"#), both);
        assert_eq!(of(r#"{"repo":null,"revision":null,"source":null}"#), (None, None));
        assert_eq!(release(None, "repo"), None);
    }
}
