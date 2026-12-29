//! What an operator needs of a running server: Prometheus metrics (`GET /metrics`), what the server is doing for a load balancer (`/health` alive, `/ready` able to serve) and a graceful drain on SIGTERM (stop taking
//! requests, let the ones in flight finish, exit within a bound). The figures are atomics the server's threads add to as they go (no lock on a request's path), written out in the text format of Prometheus
//! (version 0.0.4) when a scrape comes. Every server path (`glyd serve`, the lossy levels', the dev servers, `glyd service`) answers the endpoints; where an engine has no scheduler (a lossy level's) the figures of the scheduler
//! are left out, not made up.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

// ---- histograms -----------------------------------------------------------------------------------------------------------------------------------

/// Buckets (seconds) of the time to a request's first token, between two tokens of a reply, and a whole request: what a chat user waits, what a reader sees as speed, what a gateway's timeout is set against.
const FIRST_TOKEN: &[f64] = &[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];
const BETWEEN_TOKENS: &[f64] = &[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0];
const WHOLE: &[f64] = &[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0];
/// Buckets (seconds) of one scheduler step, a model pass of rows that decode and prompt chunks (#589): from a small model's decode step to a long prompt's pass.
const STEP: &[f64] = &[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0];
/// Buckets of a step's tokens, its prompt tokens and its rows that decode (vLLM's `iteration_tokens_total`'s).
const STEP_TOKENS: &[f64] = &[1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0];

/// A histogram of seconds (or, `counts`, of a number of things): the count of observations in each bucket (not cumulative; `render` adds them up), their number
/// and their sum (in nanoseconds, or in the things).
pub struct Histogram {
    bounds: &'static [f64],
    /// One count for each bound and one past the last.
    counts: [AtomicU64; 16],
    sum_ns: AtomicU64,
    /// What the sum keeps of an observation: 1e9 of a second, 1 of a thing.
    scale: f64,
}

impl Histogram {
    pub const fn new(bounds: &'static [f64]) -> Histogram {
        Histogram { bounds, counts: [const { AtomicU64::new(0) }; 16], sum_ns: AtomicU64::new(0), scale: 1e9 }
    }

    /// A histogram of a number of things (a step's tokens), not of seconds.
    pub const fn counts(bounds: &'static [f64]) -> Histogram {
        Histogram { bounds, counts: [const { AtomicU64::new(0) }; 16], sum_ns: AtomicU64::new(0), scale: 1.0 }
    }

    pub fn observe(&self, secs: f64) {
        let i = self.bounds.iter().position(|&b| secs <= b).unwrap_or(self.bounds.len());
        self.counts[i].fetch_add(1, Relaxed);
        self.sum_ns.fetch_add((secs.max(0.0) * self.scale) as u64, Relaxed);
    }

    /// The observations' sum (seconds, or things).
    pub fn sum(&self) -> f64 {
        self.sum_ns.load(Relaxed) as f64 / self.scale
    }

    pub fn count(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Relaxed)).sum()
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut cum = 0;
        for (i, b) in self.bounds.iter().enumerate() {
            cum += self.counts[i].load(Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{b}\"}} {cum}");
        }
        cum += self.counts[self.bounds.len()].load(Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {cum}\n{name}_sum {}\n{name}_count {cum}", self.sum());
    }
}

// ---- the scheduler's steps (#589) ------------------------------------------------------------------------------------------------------------------

/// What each step of the scheduler did (#589): a step is one model pass, its rows that decode (a token of a sequence each; a drafting round is one row) and
/// its prompt chunks. What a fleet planner reads to fit a model of a step's time to its load (Dynamo's planner: a step's wall time, its prompt tokens and
/// the KV tokens its rows that decode read), and what adds up, over a run, to the requests' own figures: the steps' prompt tokens to the prompt tokens run
/// (`glyd_prompt_tokens_total` less those the cache held), their rows to the tokens written less each sequence's first. Atomics added to as a step lands:
/// no lock on a step.
pub struct Steps {
    /// Each step's time, from its launch to its results read (glyd_step_duration_seconds; its count is the steps), and its tokens (vLLM's iteration_tokens_total).
    pub time: Histogram,
    pub tokens: Histogram,
    prefill_tokens: AtomicU64,
    decode_rows: AtomicU64,
    decode_kv_tokens: AtomicU64,
    /// The last step's: its time (ns), its prompt tokens, its rows that decode, their tokens in the KV cache, and the sequences waiting and their prompt
    /// tokens the cache does not hold as it ended.
    last: [AtomicU64; 6],
    /// The sums the capacity profile is fitted from (`Steps::profile`).
    fit: Fit,
}

/// The sums the capacity profile's fit reads (#589), each step's weight decaying by `DECAY` a step so that the fit follows the recent steps (about the
/// last 4,096): over the steps that only decode, their count, rows, KV tokens and time (ms) and the products a least-squares fit of the time to the rows
/// and the KV tokens needs (Dynamo's planner fits a forward pass's time to its load); over the steps with prompt tokens, their count, prompt tokens, time,
/// rows and KV tokens. Written by the scheduler's thread alone as a step lands, with no lock: a version word, odd while the sums are being written,
/// that a reader reads before and after and reads again where it moved.
struct Fit {
    version: AtomicU64,
    /// n, Σr, Σk, Σt, Σrr, Σrk, Σkk, Σrt, Σkt (f64 bits; k in thousands of tokens, t in ms)
    decode: [AtomicU64; 9],
    /// n, Σprompt tokens, Σt (ms), Σr, Σk (thousands)
    prompt: [AtomicU64; 5],
}

/// The weight a step keeps a step later in the capacity profile's sums.
const DECAY: f64 = 1.0 - 1.0 / 4096.0;
/// The steps (by weight) of each kind before the profile says anything of it.
const PROFILE_LEAST: f64 = 8.0;

impl Fit {
    const fn new() -> Fit {
        Fit { version: AtomicU64::new(0), decode: [const { AtomicU64::new(0) }; 9], prompt: [const { AtomicU64::new(0) }; 5] }
    }

    fn add(&self, s: &Step) {
        let (r, k, t) = (s.decode_rows as f64, s.decode_kv_tokens as f64 / 1000.0, s.ns as f64 / 1e6);
        let bump = |sums: &[AtomicU64], add: &[f64]| {
            for (a, x) in sums.iter().zip(add) {
                a.store((f64::from_bits(a.load(Relaxed)) * DECAY + x).to_bits(), Relaxed);
            }
        };
        self.version.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        if s.prefill_tokens == 0 && s.decode_rows > 0 {
            bump(&self.decode, &[1.0, r, k, t, r * r, r * k, k * k, r * t, k * t]);
        } else if s.prefill_tokens > 0 {
            bump(&self.prompt, &[1.0, s.prefill_tokens as f64, t, r, k]);
        }
        self.version.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// The sums as one step left them (read again while the scheduler was writing them).
    fn read(&self) -> ([f64; 9], [f64; 5]) {
        loop {
            let v = self.version.load(std::sync::atomic::Ordering::Acquire);
            let d = std::array::from_fn(|i| f64::from_bits(self.decode[i].load(Relaxed)));
            let p = std::array::from_fn(|i| f64::from_bits(self.prompt[i].load(Relaxed)));
            if v % 2 == 0 && self.version.load(std::sync::atomic::Ordering::Acquire) == v {
                return (d, p);
            }
            std::hint::spin_loop();
        }
    }
}

/// What a step of this server and model costs, fitted from its own steps (#589's capacity answer): a step that only decodes takes about
/// `base_ms + per_row_ms × rows + per_1k_kv_tokens_ms × (its rows' tokens in the KV cache, in thousands)`, and a prompt's tokens run at
/// `prefill_tokens_per_second` (their steps' time less what the decode rows in them took). None of a kind before `PROFILE_LEAST` of its steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    pub decode_steps: f64,
    pub base_ms: f64,
    pub per_row_ms: f64,
    pub per_1k_kv_tokens_ms: f64,
    pub prefill_steps: f64,
    pub prefill_tokens_per_second: Option<f64>,
}

impl Profile {
    /// A step's time (ms) that decodes `rows` sequences of `context` tokens each.
    pub fn step_ms(&self, rows: u64, context: u64) -> f64 {
        self.base_ms + self.per_row_ms * rows as f64 + self.per_1k_kv_tokens_ms * (rows * context) as f64 / 1000.0
    }
}

/// One step's figures (`Steps::step`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub ns: u64,
    pub prefill_tokens: u64,
    pub decode_rows: u64,
    pub decode_kv_tokens: u64,
    pub queued: u64,
    pub queued_uncached: u64,
}

impl Steps {
    pub const fn new() -> Steps {
        Steps {
            time: Histogram::new(STEP),
            tokens: Histogram::counts(STEP_TOKENS),
            prefill_tokens: AtomicU64::new(0),
            decode_rows: AtomicU64::new(0),
            decode_kv_tokens: AtomicU64::new(0),
            last: [const { AtomicU64::new(0) }; 6],
            fit: Fit::new(),
        }
    }

    /// A step landed.
    pub fn step(&self, s: Step) {
        self.time.observe(s.ns as f64 / 1e9);
        self.tokens.observe((s.prefill_tokens + s.decode_rows) as f64);
        self.prefill_tokens.fetch_add(s.prefill_tokens, Relaxed);
        self.decode_rows.fetch_add(s.decode_rows, Relaxed);
        self.decode_kv_tokens.fetch_add(s.decode_kv_tokens, Relaxed);
        for (a, v) in self.last.iter().zip([s.ns, s.prefill_tokens, s.decode_rows, s.decode_kv_tokens, s.queued, s.queued_uncached]) {
            a.store(v, Relaxed);
        }
        self.fit.add(&s);
    }

    /// The capacity profile fitted from the steps so far (`Profile`), None before `PROFILE_LEAST` steps that only decode. The fit is least squares on the
    /// rows and the KV tokens; where one of them has not varied (one user: one row a step) its cost is folded into the other's and the base, and a cost
    /// fitted below zero (noise) is taken as zero.
    pub fn profile(&self) -> Option<Profile> {
        let ([n, sr, sk, st, srr, srk, skk, srt, skt], [pn, pt, ptt, pr, pk]) = self.fit.read();
        if n < PROFILE_LEAST {
            return None;
        }
        let (mr, mk, mt) = (sr / n, sk / n, st / n);
        // (the centred sums: the rows' and the KV tokens' spread, and each against the time)
        let (vrr, vrk, vkk, vrt, vkt) = (srr / n - mr * mr, srk / n - mr * mk, skk / n - mk * mk, srt / n - mr * mt, skt / n - mk * mt);
        let tiny = |v: f64, m: f64| v <= 1e-9 * (1.0 + m * m);
        let det = vrr * vkk - vrk * vrk;
        let (mut b, mut c) = if !tiny(vrr, mr) && !tiny(vkk, mk) && det > 1e-6 * vrr * vkk {
            ((vrt * vkk - vkt * vrk) / det, (vkt * vrr - vrt * vrk) / det)
        } else if !tiny(vkk, mk) {
            (0.0, vkt / vkk)
        } else if !tiny(vrr, mr) {
            (vrt / vrr, 0.0)
        } else {
            (0.0, 0.0)
        };
        // (a cost below zero is noise: that term is dropped and the other fitted alone)
        if b < 0.0 {
            (b, c) = (0.0, if tiny(vkk, mk) { 0.0 } else { (vkt / vkk).max(0.0) });
        }
        if c < 0.0 {
            (b, c) = (if tiny(vrr, mr) { 0.0 } else { (vrt / vrr).max(0.0) }, 0.0);
        }
        let a = (mt - b * mr - c * mk).max(0.0);
        let prefill = (pn >= PROFILE_LEAST).then(|| {
            let ms = ptt - (b * pr + c * pk);
            (ms > 0.0).then(|| pt / ms * 1000.0)
        });
        Some(Profile { decode_steps: n, base_ms: a, per_row_ms: b, per_1k_kv_tokens_ms: c, prefill_steps: pn, prefill_tokens_per_second: prefill.flatten() })
    }

    /// The steps so far, their time (s), prompt tokens, rows that decode and those rows' KV tokens.
    pub fn totals(&self) -> (u64, f64, u64, u64, u64) {
        (self.time.count(), self.time.sum(), self.prefill_tokens.load(Relaxed), self.decode_rows.load(Relaxed), self.decode_kv_tokens.load(Relaxed))
    }

    /// The last step's figures.
    pub fn last(&self) -> Step {
        let v: Vec<u64> = self.last.iter().map(|a| a.load(Relaxed)).collect();
        Step { ns: v[0], prefill_tokens: v[1], decode_rows: v[2], decode_kv_tokens: v[3], queued: v[4], queued_uncached: v[5] }
    }
}

impl Default for Steps {
    fn default() -> Steps {
        Steps::new()
    }
}

/// Why a sequence was sent back to wait (`glyd_sequences_sent_back_total{reason}`): for room in the KV cache, for a request of a higher priority, for the GPU's
/// memory (another program took it, or the cache was made smaller for it), and its step's blocks of 12-bit pages not stored exactly.
pub const SENT_BACK: [&str; 4] = ["room", "priority", "memory", "taken_back"];

/// The answer a planner reads of how many more sequences fit now (#589): for a few lengths of a sequence (its prompt and reply, up to the longest one holds),
/// the more sequences of that length the KV cache and the scheduler's free places hold beside those running, as the scheduler's last round left them.
/// Waiting sequences take that room first. Set each round.
pub struct Capacity {
    /// (tokens, sequences) for up to `CAPACITY_LENGTHS` lengths, longest first; a length of 0 is no entry.
    pub by_length: [[AtomicU64; 2]; CAPACITY_LENGTHS],
    /// The sequences the scheduler runs at most, and the KV cache's bytes now and as its plan made it (a cache made smaller while another program wants the
    /// memory holds fewer); the expert cache's GPU places' bytes now and as loaded (0: none).
    pub users: AtomicU64,
    pub kv_bytes: AtomicU64,
    pub kv_planned_bytes: AtomicU64,
    pub expert_bytes: AtomicU64,
    pub expert_planned_bytes: AtomicU64,
}

/// How many lengths of a sequence the capacity answer is given for (`Capacity::by_length`).
pub const CAPACITY_LENGTHS: usize = 4;

impl Capacity {
    pub const fn new() -> Capacity {
        Capacity {
            by_length: [const { [AtomicU64::new(0), AtomicU64::new(0)] }; CAPACITY_LENGTHS],
            users: AtomicU64::new(0),
            kv_bytes: AtomicU64::new(0),
            kv_planned_bytes: AtomicU64::new(0),
            expert_bytes: AtomicU64::new(0),
            expert_planned_bytes: AtomicU64::new(0),
        }
    }

    /// (tokens, sequences) of each length given, longest first.
    pub fn lengths(&self) -> Vec<(u64, u64)> {
        self.by_length.iter().map(|[t, n]| (t.load(Relaxed), n.load(Relaxed))).filter(|&(t, _)| t > 0).collect()
    }

    /// The lengths' answers set (`(tokens, sequences)`, longest first; the rest cleared).
    pub fn set_lengths(&self, of: &[(u64, u64)]) {
        for (i, [t, n]) in self.by_length.iter().enumerate() {
            let (a, b) = of.get(i).copied().unwrap_or((0, 0));
            t.store(a, Relaxed);
            n.store(b, Relaxed);
        }
    }
}

impl Default for Capacity {
    fn default() -> Capacity {
        Capacity::new()
    }
}

// ---- counters and gauges --------------------------------------------------------------------------------------------------------------------------

const ENDS: [&str; 4] = ["stop", "length", "stopped", "error"];
const ROUTES: [&str; 6] = ["chat_completions", "completions", "messages", "responses", "ollama", "other"];

/// What is counted of one served model's requests and sequences (a runtime context's: `runtime::context::Context::figures`).
pub struct Figures {
    pub ttft: Histogram,
    pub token_gap: Histogram,
    pub request_time: Histogram,
    /// A sequence's time by phase, as vLLM splits it (#589): waiting to be let in, from then to its first token, from its first token to its end, and from
    /// being let in to its end. Observed as it ends, where it reached the phase.
    pub queue_time: Histogram,
    pub prefill_time: Histogram,
    pub decode_time: Histogram,
    pub inference_time: Histogram,
    /// The scheduler's steps (#589), and how many more sequences fit now.
    pub steps: Steps,
    pub capacity: Capacity,
    /// Sequences sent back to wait, by why (`SENT_BACK`): set by the scheduler each round.
    pub sent_back: [AtomicU64; 4],
    /// Speculative decoding: the rounds of drafts (a sequence's, in a step), the tokens they drafted, and those kept. Set by the scheduler each round.
    pub drafts: [AtomicU64; 3],
    /// Tokens written to replies, sequences ended by how they ended (stop, length, stopped by the client or a cancel, error).
    tokens_out: AtomicU64,
    ended: [AtomicU64; 4],
    /// Requests taken, by the API they are for, and requests refused before any work, by status and why.
    requests: [AtomicU64; 6],
    refused: Mutex<BTreeMap<(u16, &'static str), u64>>,
    /// The cache's pages: all, and those a running sequence holds (set by the scheduler each round; 0 where the engine has no paged cache).
    pub kv_pages: AtomicU64,
    pub kv_pages_held: AtomicU64,
    /// The blocks of `kv::PAGE` tokens the whole cache holds: its pages, or its rooms' together where a sequence has a room of its own.
    pub kv_blocks: AtomicU64,
    /// The host tier of KV pages (src/kv_host.rs): its limit, what it holds and what it has done, set by the scheduler each round; why it is off where it was asked for.
    pub kv_host: crate::kv_host::Gauges,
    /// The prompt tokens of the requests an engine with no scheduler ran (the scheduler counts its own, the context's `sched`).
    prompt_tokens: AtomicU64,
    /// The served model's name, which its sequences' spans carry (`otel::record`): set where its server starts.
    pub model: std::sync::OnceLock<String>,
    /// By a request's class (its priority's label and its key's, `Admission::label_of`; a bounded number of each): the sequences let in to run, and those
    /// waiting at the scheduler's last round. Set by the scheduler.
    classes: Mutex<BTreeMap<(String, String), [u64; 2]>>,
    /// By a key's label: the tokens its sequences cost in the scheduler's fairness among keys (their prompt tokens not found in the cache, and their tokens
    /// made: `Admission::keys`).
    key_tokens: Mutex<BTreeMap<String, u64>>,
}

impl Default for Figures {
    fn default() -> Figures {
        Figures::new()
    }
}

impl Figures {
    pub const fn new() -> Figures {
        Figures {
            ttft: Histogram::new(FIRST_TOKEN),
            token_gap: Histogram::new(BETWEEN_TOKENS),
            request_time: Histogram::new(WHOLE),
            queue_time: Histogram::new(FIRST_TOKEN),
            prefill_time: Histogram::new(FIRST_TOKEN),
            decode_time: Histogram::new(WHOLE),
            inference_time: Histogram::new(WHOLE),
            steps: Steps::new(),
            capacity: Capacity::new(),
            sent_back: [const { AtomicU64::new(0) }; 4],
            drafts: [const { AtomicU64::new(0) }; 3],
            tokens_out: AtomicU64::new(0),
            ended: [const { AtomicU64::new(0) }; 4],
            requests: [const { AtomicU64::new(0) }; 6],
            refused: Mutex::new(BTreeMap::new()),
            kv_pages: AtomicU64::new(0),
            kv_blocks: AtomicU64::new(0),
            kv_pages_held: AtomicU64::new(0),
            kv_host: crate::kv_host::Gauges::new(),
            prompt_tokens: AtomicU64::new(0),
            model: std::sync::OnceLock::new(),
            classes: Mutex::new(BTreeMap::new()),
            key_tokens: Mutex::new(BTreeMap::new()),
        }
    }

    /// A sequence of the class (`priority`, `key`: their labels) let in to run for the first time.
    pub fn admitted(&self, priority: &str, key: &str) {
        let mut c = self.classes.lock().unwrap_or_else(|e| e.into_inner());
        c.entry((priority.to_string(), key.to_string())).or_insert([0; 2])[0] += 1;
    }

    /// The sequences waiting now, by class (their labels): every class's count set, those not given 0.
    pub fn waiting_by(&self, now: &BTreeMap<(String, String), u64>) {
        let mut c = self.classes.lock().unwrap_or_else(|e| e.into_inner());
        for v in c.values_mut() {
            v[1] = 0;
        }
        for (k, &n) in now {
            c.entry(k.clone()).or_insert([0; 2])[1] = n;
        }
    }

    /// Tokens charged to the key of label `key` by the fairness among keys.
    pub fn charged(&self, key: &str, tokens: u64) {
        *self.key_tokens.lock().unwrap_or_else(|e| e.into_inner()).entry(key.to_string()).or_insert(0) += tokens;
    }

    /// A request for one of the APIs is taken (`path`: its path); the label of its API.
    pub fn request(&self, path: &str) {
        let i = match path {
            "/v1/chat/completions" => 0,
            "/v1/completions" => 1,
            p if p.starts_with("/v1/messages") => 2,
            "/v1/responses" => 3,
            p if p.starts_with("/api/") => 4,
            _ => 5,
        };
        self.requests[i].fetch_add(1, Relaxed);
    }

    /// A request is refused before any work is done for it (the key, the Host, the Origin, a limit, a drain): by its status, and why as its status says it
    /// (`reason_of`; a 503's is `unavailable` unless `refused_for` says which limit).
    pub fn refused(&self, code: u16) {
        self.refused_for(code, reason_of(code))
    }

    /// `refused` with why (`reason`: one word of `REASONS`, the label the scrape gives it).
    pub fn refused_for(&self, code: u16, reason: &'static str) {
        *self.refused.lock().unwrap_or_else(|e| e.into_inner()).entry((code, reason)).or_insert(0) += 1;
    }

    /// A token of a reply written at `now`: the first of a sequence (its `last` is None) is the time since `began`, a later one the time since the last.
    pub fn token(&self, began: Instant, last: &mut Option<Instant>) {
        let now = Instant::now();
        match last {
            None => self.ttft.observe(now.duration_since(began).as_secs_f64()),
            Some(t) => self.token_gap.observe(now.duration_since(*t).as_secs_f64()),
        }
        *last = Some(now);
        self.tokens_out.fetch_add(1, Relaxed);
    }

    /// The tokens written to replies since the server started (`glyd_generated_tokens_total`): the chat page's live writing speed is their count a second.
    pub fn tokens_out(&self) -> u64 {
        self.tokens_out.load(Relaxed)
    }

    /// A sequence ended (`how`: stop, length, stopped or error) `began` ago.
    pub fn ended(&self, how: &str, began: Instant) {
        if let Some(i) = ENDS.iter().position(|e| *e == how) {
            self.ended[i].fetch_add(1, Relaxed);
        }
        self.request_time.observe(began.elapsed().as_secs_f64());
    }

    /// A sequence ended: counted (`ended`), its phases' times observed (`queue_time` ...), and, where traces are on, its spans sent (`otel::record`).
    pub fn finished(&self, how: &str, began: Instant, clock: &crate::otel::Clock, generated: usize) {
        self.ended(how, began);
        let (_, admitted, first) = clock.marks();
        let now = Instant::now();
        if let Some(a) = admitted {
            self.queue_time.observe(a.duration_since(began).as_secs_f64());
            self.inference_time.observe(now.duration_since(a).as_secs_f64());
            if let Some(f) = first {
                self.prefill_time.observe(f.saturating_duration_since(a).as_secs_f64());
                self.decode_time.observe(now.duration_since(f).as_secs_f64());
            }
        }
        crate::otel::record(clock, how, generated, self.model.get().map_or("", String::as_str));
    }
}

/// The process's own figures (`Context::process`): what the functions below count in, for the callers that name no context.
pub fn figures() -> &'static Figures {
    &crate::runtime::context::Context::process().figures
}

pub(crate) fn start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// Remembers when the process began (the first call is the start of `glyd_uptime_seconds`).
pub fn init() {
    let _ = start();
    crate::otel::init_from_env();
}

/// `Figures::request` of the process's.
pub fn request(path: &str) {
    figures().request(path)
}

/// Why a request is refused, by the status it is refused with where that says it: the key (401), the Origin (403), the Host (421), the time to send it (408),
/// its size (413, 431), a request that is not one (400); a 503's limit is the caller's to say (`Figures::refused_for`).
pub fn reason_of(code: u16) -> &'static str {
    match code {
        400 => "malformed",
        401 => "key",
        403 => "origin",
        408 => "timeout",
        413 => "body_size",
        421 => "host",
        431 => "header_size",
        _ => "unavailable",
    }
}

/// `Figures::refused` of the process's.
pub fn refused(code: u16) {
    figures().refused(code)
}

/// `Figures::refused_for` of the process's.
pub fn refused_for(code: u16, reason: &'static str) {
    figures().refused_for(code, reason)
}

/// `Figures::token` of the process's.
pub fn token(began: Instant, last: &mut Option<Instant>) {
    figures().token(began, last)
}

/// `Figures::ended` of the process's.
pub fn ended(how: &str, began: Instant) {
    figures().ended(how, began)
}

/// `Figures::finished` of the process's.
pub fn finished(how: &str, began: Instant, clock: &crate::otel::Clock, generated: usize) {
    figures().finished(how, began, clock, generated)
}

/// One request of an engine that has no scheduler (a lossy level's): its tokens, first and gaps, and its end, as the scheduler's sequences have them.
pub struct Timer {
    began: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    clock: crate::otel::Clock,
    made: usize,
    prompt: usize,
}

impl Timer {
    /// A request of `prompt` tokens begins.
    pub fn start(prompt: usize) -> Timer {
        figures().prompt_tokens.fetch_add(prompt as u64, Relaxed);
        Timer { began: Instant::now(), first: None, last: None, clock: crate::otel::Clock::new(prompt), made: 0, prompt }
    }
    pub fn token(&mut self) {
        token(self.began, &mut self.last);
        self.first.get_or_insert_with(Instant::now);
        self.clock.token();
        self.made += 1;
    }
    /// The request ended: its figures, and its speed kept with the plan that loaded (src/plan.rs `observe`; a request run alone, the only kind a `Timer` times).
    pub fn end(self, how: &str) {
        finished(how, self.began, &self.clock, self.made);
        if let (Some(first), Some(last)) = (self.first, self.last) {
            crate::plan::observe(self.prompt, (first - self.began).as_secs_f64(), self.made, (last - first).as_secs_f64());
        }
    }
}

// ---- the GPU's memory ----------------------------------------------------------------------------------------------------------------------------

/// A program started beside this one, its output read or in a file. On Windows it gets no window where this process has no console of its own (the service that
/// the scheduled task starts lets its go): a console program started by such a process opens a terminal window on the desktop, and ends when that is closed.
pub(crate) fn beside(program: impl AsRef<std::ffi::OsStr>) -> std::process::Command {
    #[allow(unused_mut)]
    let mut c = std::process::Command::new(program);
    #[cfg(windows)]
    {
        extern "system" {
            fn GetConsoleWindow() -> *mut std::ffi::c_void;
        }
        // SAFETY: GetConsoleWindow takes no argument and only says which window this process's console has.
        if unsafe { GetConsoleWindow() }.is_null() {
            // (CREATE_NO_WINDOW)
            std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
        }
    }
    c
}

/// The GPUs' memory, (index, used, total) in bytes, as `nvidia-smi` says it: asked at most every 5 seconds, where there is one (empty where there is not, or it does not answer).
fn gpu_memory() -> Vec<(u32, u64, u64)> {
    static CACHE: Mutex<Option<(Instant, Vec<(u32, u64, u64)>)>> = Mutex::new(None);
    let mut g = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((t, v)) = g.as_ref() {
        if t.elapsed() < Duration::from_secs(5) {
            return v.clone();
        }
    }
    let v = beside("nvidia-smi")
        .args(["--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| parse_smi(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default();
    *g = Some((Instant::now(), v.clone()));
    v
}

/// `index, used MiB, total MiB` lines as (index, used bytes, total bytes).
pub fn parse_smi(text: &str) -> Vec<(u32, u64, u64)> {
    text.lines()
        .filter_map(|l| {
            let mut f = l.split(',').map(str::trim);
            let (i, u, t) = (f.next()?.parse().ok()?, f.next()?.parse::<u64>().ok()?, f.next()?.parse::<u64>().ok()?);
            Some((i, u << 20, t << 20))
        })
        .collect()
}

// ---- readiness and drain -------------------------------------------------------------------------------------------------------------------------

/// What a listener knows of its own life: whether it is leaving (`/ready` answers 503 so that load balancers send no more: the drain delay, then the drain),
/// whether it is draining (it takes no new request), how many requests are in flight (taken, not yet answered to their end), and the wake-up of the kept
/// connections that wait for a next request when the drain begins (they are closed: a client opens its next connection to a ready replica).
#[derive(Default)]
pub struct Life {
    leaving: AtomicBool,
    draining: AtomicBool,
    inflight: AtomicUsize,
    drained: tokio::sync::Notify,
}

/// One request in flight: it counts for as long as this is held (it goes with the request to the thread that answers it).
pub struct Inflight(Arc<Life>);

/// One user's request counted in `Context::users` for as long as this is held (it goes with the request, as `Inflight` does).
pub struct Present(Arc<std::sync::atomic::AtomicUsize>);

impl Present {
    pub fn enter(users: &Arc<std::sync::atomic::AtomicUsize>) -> Present {
        users.fetch_add(1, Relaxed);
        Present(users.clone())
    }
}

impl Drop for Present {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

impl Drop for Inflight {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Relaxed);
    }
}

impl Inflight {
    /// The requests in flight now, this one among them, and whether the server drains (what a request of several, run one after another, reads before each).
    pub fn now(&self) -> (usize, bool) {
        (self.0.inflight(), self.0.draining())
    }
}

impl Life {
    /// The process's own: what SIGTERM drains.
    pub fn global() -> Arc<Life> {
        static G: OnceLock<Arc<Life>> = OnceLock::new();
        G.get_or_init(Arc::default).clone()
    }

    /// A request is taken: its place in the count, or None where the server is draining (it takes no new one).
    pub fn enter(self: &Arc<Life>) -> Option<Inflight> {
        self.inflight.fetch_add(1, Relaxed);
        if self.draining.load(Relaxed) {
            self.inflight.fetch_sub(1, Relaxed);
            return None;
        }
        Some(Inflight(self.clone()))
    }

    pub fn draining(&self) -> bool {
        self.draining.load(Relaxed)
    }

    /// Whether `/ready` answers 503: the server is leaving (`--drain-delay`) or draining. Requests are still taken while it is leaving and not draining.
    pub fn leaving(&self) -> bool {
        self.leaving.load(Relaxed) || self.draining()
    }

    /// `/ready` answers 503 from now on; requests are still taken (the drain delay, before the drain).
    pub fn announce(&self) {
        self.leaving.store(true, Relaxed);
    }

    /// Waits until the drain begins (at once where it has): a kept connection waiting for its next request ends there.
    pub async fn drain_begun(&self) {
        let woken = self.drained.notified();
        tokio::pin!(woken);
        // (registered before the look, so that a drain that begins between the two wakes it)
        woken.as_mut().enable();
        if self.draining() {
            return;
        }
        woken.await
    }

    pub fn inflight(&self) -> usize {
        self.inflight.load(Relaxed)
    }

    /// Stops taking requests: `/ready` says 503 and every new request for an API is answered 503.
    pub fn begin_drain(&self) {
        self.leaving.store(true, Relaxed);
        self.draining.store(true, Relaxed);
        self.drained.notify_waiters();
    }

    /// Waits for the requests in flight to end, up to `bound`: how many are left (0: all ended).
    pub fn wait_idle(&self, bound: Duration) -> usize {
        let end = Instant::now() + bound;
        while self.inflight() > 0 && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        self.inflight()
    }

    /// `begin_drain`, then `wait_idle`: the number of requests that did not end within `bound`.
    pub fn drain(&self, bound: Duration) -> usize {
        self.begin_drain();
        self.wait_idle(bound)
    }
}

/// The time a drain waits for the requests in flight by default (`--drain-timeout SECS` says another); a request that is still running then is ended with the process.
pub const DRAIN_SECONDS: u64 = 30;

/// The requests for the engine that may be in flight at once where the operator says no other number (`--max-in-flight`): each holds a thread while its reply is made.
pub const MAX_IN_FLIGHT: usize = 8192;

/// The most bytes a request's body may be where the operator says no other number (`--max-body-bytes`), as it came and once inflated.
pub const MAX_BODY: usize = 16 << 20;

/// The order a priority's waiting requests are let in to run in (`--admission-order`, `Admission::order`), within a window at the head of the queue: by arrival
/// (`fcfs`, the default), the most prompt tokens found in the cache first (SGLang's `lpm`, longest prefix match), or the fewest prompt tokens not found in the
/// cache first (SGLang's `shortest-prefill-first`, TensorRT-LLM's `shortest_uncached_first`). Ties go by arrival.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Order {
    #[default]
    Fcfs,
    Lpm,
    ShortestPrefill,
}

impl Order {
    /// The order a flag's value names, SGLang's and TensorRT-LLM's words; None: none of them.
    pub fn of(word: &str) -> Option<Order> {
        match word {
            "fcfs" => Some(Order::Fcfs),
            "lpm" | "cached-first" => Some(Order::Lpm),
            "shortest-prefill-first" | "spf" | "shortest_uncached_first" => Some(Order::ShortestPrefill),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Order::Fcfs => "fcfs",
            Order::Lpm => "lpm",
            Order::ShortestPrefill => "shortest-prefill-first",
        }
    }
}

/// The requests a reordering looks at, from the head of a priority's waiting queue (`Order`): SGLang's bounded window of its longest-prefix order.
pub const ORDER_WINDOW: usize = 64;

/// The longest a request waits behind others an order (`Order`) put ahead of it where the operator says no other time (`--admission-aging`): past it, it is let
/// in before them, in arrival order.
pub const ORDER_AGING: Duration = Duration::from_secs(10);

/// What the operator says of an API key (`--key-policy`, `KeyPolicy`): the label the metrics give its requests, its weight in the fairness among keys, and the
/// priorities its requests may name (None: any).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyRule {
    pub label: String,
    pub weight: u32,
    pub priorities: Option<(i32, i32)>,
    /// The most requests for a reply the key begins in a minute, and the most tokens (prompt tokens not found in the cache, and tokens made) it is
    /// served in one (`KeyLimits`); None: no bound.
    pub requests_per_minute: Option<u64>,
    pub tokens_per_minute: Option<u64>,
}

impl KeyRule {
    /// A rule of weight 1 that bounds nothing.
    pub fn new(label: &str) -> KeyRule {
        KeyRule { label: label.into(), weight: 1, priorities: None, requests_per_minute: None, tokens_per_minute: None }
    }
}

/// The minute a key's limits are counted over (`KeyLimits`).
pub const LIMIT_WINDOW: Duration = Duration::from_secs(60);

/// The most keys whose minutes are kept apart (`KeyLimits`): past it, a key not yet counted shares one count with the requests that carry no key.
const LIMIT_KEYS: usize = 4096;

#[derive(Clone, Copy)]
struct Minute {
    began: Instant,
    requests: u64,
    tokens: u64,
}

/// What each API key used of its minute (`KeyRule::requests_per_minute`, `tokens_per_minute`): a minute begins at a key's first request and ends 60 seconds
/// later, when the next begins at its next request. A request is counted where it comes (`enter`); tokens are counted as the scheduler charges them
/// (`spend`: the prompt tokens not found in the cache when a request is let in, then each token made), so a key that is past its tokens has its next
/// request refused until its minute ends, and the request that took it past them is served whole.
#[derive(Default)]
pub struct KeyLimits {
    minutes: Mutex<std::collections::HashMap<u64, Minute>>,
    /// Whether any key is counted: `spend` takes no lock until one is.
    counted: std::sync::atomic::AtomicBool,
}

impl KeyLimits {
    /// A request for a reply of the key `key` (`key_id`; 0: none), whose rule is `rule`, comes at `now`: counted, or refused with the seconds until its
    /// minute ends and the limit it is past (`requests_per_minute` or `tokens_per_minute`).
    pub fn enter(&self, rule: &KeyRule, key: u64, now: Instant) -> std::result::Result<(), (u64, &'static str)> {
        if rule.requests_per_minute.is_none() && rule.tokens_per_minute.is_none() {
            return Ok(());
        }
        let mut m = self.minutes.lock().unwrap_or_else(|e| e.into_inner());
        self.counted.store(true, Relaxed);
        let mut key = key;
        if !m.contains_key(&key) && m.len() >= LIMIT_KEYS {
            m.retain(|_, w| now.saturating_duration_since(w.began) < LIMIT_WINDOW);
            if m.len() >= LIMIT_KEYS {
                key = 0;
            }
        }
        let w = m.entry(key).or_insert(Minute { began: now, requests: 0, tokens: 0 });
        if now.saturating_duration_since(w.began) >= LIMIT_WINDOW {
            *w = Minute { began: now, requests: 0, tokens: 0 };
        }
        let left = LIMIT_WINDOW.saturating_sub(now.saturating_duration_since(w.began));
        let secs = (left.as_secs() + u64::from(left.subsec_nanos() > 0)).max(1);
        if rule.tokens_per_minute.is_some_and(|t| w.tokens >= t) {
            return Err((secs, "tokens_per_minute"));
        }
        if rule.requests_per_minute.is_some_and(|r| w.requests >= r) {
            return Err((secs, "requests_per_minute"));
        }
        w.requests += 1;
        Ok(())
    }

    /// `tokens` served to the key `key` at `now`, in the minute its last request began (none where the key is not counted, or its minute is over).
    pub fn spend(&self, key: u64, tokens: u64, now: Instant) {
        if !self.counted.load(Relaxed) {
            return;
        }
        let mut m = self.minutes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = m.get_mut(&key).filter(|w| now.saturating_duration_since(w.began) < LIMIT_WINDOW) {
            w.tokens = w.tokens.saturating_add(tokens);
        }
    }
}

/// The operator's rules of the API keys (`--key-policy JSON`): a key is named by the first 16 hex digits (or more) of its SHA-256, as
/// `printf %s KEY | sha256sum` prints it, so that the file and the command line hold no key; `*` is every other key and a request with none. Given, the scheduler
/// shares each priority's turns among the keys by deficit round robin, a request costing its prompt tokens not found in the cache and its tokens made (Dynamo's
/// cost, `FAIR_QUANTUM` a round times the key's weight).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyPolicy {
    /// (the key: `key_id` of its digest's first 8 bytes, its rule)
    pub keys: Vec<(u64, KeyRule)>,
    pub other: KeyRule,
}

impl KeyPolicy {
    /// The policy a flag's JSON says, or what is wrong with it: `{"sha256:HEX": {"weight": 2, "priority": [-10, 10]}, "*": {...}}` (`sha256:` may be left out;
    /// each field of a rule may be).
    pub fn parse(text: &str) -> std::result::Result<KeyPolicy, String> {
        let v = glyd_gpu::json::parse(text).map_err(|e| format!("not JSON ({e})"))?;
        let o = v.as_object().ok_or("not a JSON object of keys")?;
        let mut keys = Vec::new();
        let mut other = KeyRule::new("other");
        for (name, rule) in o {
            let r = rule.as_object().ok_or(format!("{name}: not an object (\"weight\", \"priority\")"))?;
            let mut k = KeyRule::new("");
            for (f, x) in r {
                match f.as_str() {
                    "weight" => {
                        k.weight =
                            x.as_u64().filter(|&w| (1..=1000).contains(&w)).ok_or(format!("{name}: weight must be a whole number from 1 to 1000"))? as u32
                    }
                    "priority" => {
                        let pair = x.as_array().filter(|a| a.len() == 2).ok_or(format!("{name}: priority must be [lowest, highest]"))?;
                        let n = |v: &glyd_gpu::json::Value| v.as_i64().and_then(|n| i32::try_from(n).ok());
                        match (n(&pair[0]), n(&pair[1])) {
                            (Some(a), Some(b)) if a <= b => k.priorities = Some((a, b)),
                            _ => return Err(format!("{name}: priority must be [lowest, highest], two integers, the first no more than the second")),
                        }
                    }
                    "requests_per_minute" | "tokens_per_minute" => {
                        let n =
                            x.as_u64().filter(|&n| (1..=1_000_000_000_000).contains(&n)).ok_or(format!("{name}: {f} must be a whole number of 1 or more"))?;
                        if f == "requests_per_minute" {
                            k.requests_per_minute = Some(n);
                        } else {
                            k.tokens_per_minute = Some(n);
                        }
                    }
                    other => return Err(format!("{name}: {other} is not a field of a key's rule (weight, priority, requests_per_minute, tokens_per_minute)")),
                }
            }
            if name == "*" {
                k.label = "other".into();
                other = k;
                continue;
            }
            let hex = name.strip_prefix("sha256:").unwrap_or(name).to_ascii_lowercase();
            if hex.len() < 16 || hex.len() > 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("{name}: a key is named by 16 to 64 hex digits of its SHA-256 (printf %s KEY | sha256sum), or * for the rest"));
            }
            let id = u64::from_str_radix(&hex[..16], 16).map_err(|e| e.to_string())?.max(1);
            k.label = format!("sha256:{}", &hex[..16]);
            if keys.iter().any(|(x, _)| *x == id) {
                return Err(format!("{name}: named twice"));
            }
            keys.push((id, k));
        }
        Ok(KeyPolicy { keys, other })
    }

    /// The rule of the key `id` (`key_id`; 0: no key): its own, else the rest's.
    pub fn rule(&self, id: u64) -> &KeyRule {
        self.keys.iter().find(|(k, _)| *k == id && id != 0).map_or(&self.other, |(_, r)| r)
    }
}

/// A request's key as the scheduler tells keys apart (`sched::Submit::key`): the first 8 bytes of the SHA-256 of the key it carried, as a number (0: it carried none).
pub fn key_id(key: &str) -> u64 {
    use sha2::{Digest, Sha256};
    let d = Sha256::digest(key.as_bytes());
    u64::from_be_bytes(d[..8].try_into().expect("8 bytes")).max(1)
}

/// The tokens a round of the fairness among keys gives a key of weight 1 (`KeyPolicy`).
pub const FAIR_QUANTUM: i64 = 512;

/// What a queue holds as a bound reads it (`Admission::over_queue`): the sequences waiting, the prompt tokens still to run before their first tokens, and the
/// cache's pages, all of them and those that can be had now (free, or cached and held by no one).
#[derive(Clone, Copy, Debug, Default)]
pub struct Queue {
    pub waiting: u64,
    pub prompt_tokens: u64,
    pub pages: u64,
    pub free_pages: u64,
}

/// What the operator bounds a model's requests by (src/cli.rs `admission_of`; a runtime context's, `Context::admission`): the server refuses a request for a reply past
/// the first four before any work, and the scheduler ends a sequence past the two times. None: no bound (the default of each but `max_in_flight`).
#[derive(Clone, Debug, PartialEq)]
pub struct Admission {
    /// Requests for the engine in flight (`--max-in-flight`): past it 503 with `Retry-After`, `in_flight`.
    pub max_in_flight: usize,
    /// Requests for a reply in flight (TGI's `--max-concurrent-requests`): past it 429 at once, `concurrency`.
    pub max_concurrent: Option<usize>,
    /// Sequences waiting for room in the scheduler (SGLang's `--max-queued-requests`): at it 503, `queue_full`.
    pub max_queued: Option<usize>,
    /// Prompt tokens still to run before their first tokens (vLLM's `--max-num-queued-tokens`, `glyd_queue_prompt_tokens`): at it 503, `queued_tokens`.
    pub max_queued_tokens: Option<u64>,
    /// A sequence that has waited this long and not run is ended 503 (SGLang's `SGLANG_REQ_WAITING_TIMEOUT`), `waiting_timeout`.
    pub waiting_timeout: Option<Duration>,
    /// A sequence that has run this long since it was first let in is ended 503 (SGLang's `SGLANG_REQ_RUNNING_TIMEOUT`), `running_timeout`.
    pub running_timeout: Option<Duration>,
    /// The most bytes of a request's body, as it came and once inflated (`--max-body-bytes`, TGI's `--payload-limit`): past it 413, `body_size`.
    pub max_body: usize,
    /// The order the requests are served in (vLLM's `--scheduling-policy`): false, `fcfs`, in arrival order, the newest running sequence sent back first for room
    /// and a request's `priority` other than 0 refused; true, `priority`, by each request's `priority` (the lower first), then arrival, the least preferred running
    /// sequence sent back first, and under `max_queued` the least preferred waiting one ending for a more preferred one that comes (SGLang's).
    pub priority: bool,
    /// A time to the first token the queue's prompt tokens are bounded by (`--first-token-target SECS`, vLLM's advice for its token bound made a setting):
    /// the bound is this time at the rate this model's prompts run at on this machine (`Context::prefill_rate`), with `max_queued_tokens` the lower of the two.
    pub first_token_target: Option<Duration>,
    /// The share of the cache's pages (0 to 1) below which, while requests wait, a new request for a reply is refused (`--kv-free-floor`), 503 `kv_floor`.
    pub kv_free_floor: Option<f64>,
    /// TensorRT-LLM's `waiting_queue_max_wait_s` (`--wait-cap SECS`): a request that has waited this long is let in next, before every other that has not,
    /// whatever its priority, its key or the order.
    pub wait_cap: Option<Duration>,
    /// SGLang's `priority_scheduling_preemption_threshold` (`--priority-scheduling-preemption-threshold N`, served by priority): a request that waits for a
    /// place has a running one sent back for it (to run again, its stream going on whole) where its priority is lower than that one's by more than this.
    /// None: a request is not sent back for another that comes, only for room.
    pub preempt_over: Option<i64>,
    /// The order within a priority (`--admission-order`), and the longest a request waits behind the ones it put ahead of it (`--admission-aging SECS`).
    pub order: Order,
    pub aging: Duration,
    /// The operator's rules of the API keys (`--key-policy`): their labels, weights and priorities; given, each priority's turns are shared among the keys.
    pub keys: Option<KeyPolicy>,
    /// The most inputs one request may ask an embedding, rerank, score or classify pass of (`--max-client-batch-size`, TGI's flag), and the most tokens of
    /// them together (`--max-client-batch-tokens`): past either, 413.
    pub max_inputs: usize,
    pub max_input_tokens: usize,
    /// The most bytes one embedding, rerank, score or classify answer may come to (`--max-client-answer-bytes`), estimated before it runs at its widest:
    /// past it 413. What it holds is counted in its address's share of bodies (`--max-body-bytes-per-address`) until it is written or its client is gone.
    pub max_answer_bytes: usize,
    /// The longest an embedding input waits for others to fill a pass with it (`--embed-batch-wait MS`; `sched::EMBED_WAIT` where it is not set; 0: a
    /// pass of what waits at once).
    pub embed_wait: Duration,
}

/// The bytes one such answer may come to where the operator says no other: 2,048 vectors of 2,048 dimensions as JSON numbers at their longest, and room.
pub const MAX_ANSWER_BYTES: usize = 128 << 20;

/// The inputs one request may ask a pooling pass of (embeddings, rerank, score, classify) where the operator says no other: OpenAI's embeddings API's bound.
pub const MAX_INPUTS: usize = 2048;

/// The tokens of those inputs together where the operator says no other: OpenAI's embeddings API's bound of a request.
pub const MAX_INPUT_TOKENS: usize = 300_000;

impl Default for Admission {
    fn default() -> Admission {
        Admission {
            max_in_flight: MAX_IN_FLIGHT,
            max_concurrent: None,
            max_queued: None,
            max_queued_tokens: None,
            waiting_timeout: None,
            running_timeout: None,
            max_body: MAX_BODY,
            priority: false,
            first_token_target: None,
            kv_free_floor: None,
            wait_cap: None,
            preempt_over: None,
            order: Order::Fcfs,
            aging: ORDER_AGING,
            keys: None,
            max_inputs: MAX_INPUTS,
            max_input_tokens: MAX_INPUT_TOKENS,
            max_answer_bytes: MAX_ANSWER_BYTES,
            embed_wait: crate::sched::EMBED_WAIT,
        }
    }
}

impl Admission {
    /// The most prompt tokens the queue may hold (`max_queued_tokens`, and `first_token_target` at the prompts' rate `rate` in tokens a second where there is
    /// one: the lower of the two). None: no bound.
    pub fn queued_token_limit(&self, rate: Option<f64>) -> Option<u64> {
        let by_target = self.first_token_target.zip(rate).map(|(t, r)| ((t.as_secs_f64() * r) as u64).max(1));
        match (self.max_queued_tokens, by_target) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The bound of the queue a request for a reply of `prompt` tokens is past, where it is (#578): (its reason, its words), each answered 503 with
    /// `Retry-After`. At the door (`prompt` 0: before the prompt is made) a bound that is reached refuses; once the prompt is counted, one it would pass does (a
    /// prompt alone longer than the token bound is let in where nothing waits: it would never run). Served by priority the queue's count is the scheduler's own
    /// rule (a more preferred request takes the least preferred one's place), so the count is not read here then.
    pub fn over_queue(&self, q: &Queue, prompt: u64, rate: Option<f64>) -> Option<(&'static str, &'static str)> {
        if !self.priority && self.max_queued.is_some_and(|n| q.waiting >= n as u64) {
            return Some(("queue_full", QUEUE_FULL));
        }
        if let Some(n) = self.queued_token_limit(rate) {
            let over = if prompt == 0 { q.prompt_tokens >= n } else { q.prompt_tokens > 0 && q.prompt_tokens + prompt > n };
            if over {
                return Some(("queued_tokens", QUEUED_TOKENS));
            }
        }
        if let Some(f) = self.kv_free_floor {
            if q.waiting > 0 && q.pages > 0 && (q.free_pages as f64) < f * q.pages as f64 {
                return Some(("kv_floor", KV_FLOOR));
            }
        }
        None
    }

    /// The labels of a request's class in the metrics (`Figures::admitted`): its priority (served by priority; else `0`) and its key's (`KeyPolicy`: its rule's
    /// label, `other` for a key it does not name, `none` for a request with none). Bounded by the policy's keys; a priority's by `seen` (the scheduler keeps the
    /// first 16 it sees, the rest are `other`).
    pub fn label_of(&self, priority: i32, key: u64, seen: &mut Vec<i32>) -> (String, String) {
        let p = if !self.priority {
            "0".to_string()
        } else if seen.contains(&priority) {
            priority.to_string()
        } else if seen.len() < 16 {
            seen.push(priority);
            priority.to_string()
        } else {
            "other".to_string()
        };
        let k = match (&self.keys, key) {
            (_, 0) => "none".to_string(),
            (Some(p), _) => p.rule(key).label.clone(),
            (None, _) => "other".to_string(),
        };
        (p, k)
    }
}

/// vLLM's words for a request past the bound of the queue's prompt tokens (`Admission::max_queued_tokens`, `first_token_target`), answered 503.
pub const QUEUED_TOKENS: &str = "The engine has reached its prefill token backlog limit. Please try again later or on a different instance.";

/// The words of a request refused while the cache's free pages are below the operator's floor and requests wait (`Admission::kv_free_floor`), answered 503.
pub const KV_FLOOR: &str = "The KV cache is nearly full and requests are waiting for room. Please try again later or on a different instance.";

/// The words SGLang ends a sequence with at its waiting and running bounds (`Admission::waiting_timeout`, `running_timeout`), answered 503.
pub const WAITING_TIMEOUT: &str = "Request waiting timeout reached.";
pub const RUNNING_TIMEOUT: &str = "Request running timeout reached.";

/// SGLang's words for a request refused at the bound of the queue (`Admission::max_queued`), and for a waiting one that gives way there to a more preferred one
/// (served by priority), each answered 503.
pub const QUEUE_FULL: &str = "The request queue is full.";
pub const GAVE_WAY: &str = "The request is aborted by a higher priority request.";

static SIGNALS: AtomicUsize = AtomicUsize::new(0);

mod sig {
    use super::SIGNALS;
    use std::sync::atomic::Ordering::Relaxed;
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn _exit(code: i32) -> !;
    }
    extern "C" fn on_term(_: i32) {
        // the first SIGTERM starts the drain (the watcher thread is woken); a second leaves at once
        if SIGNALS.fetch_add(1, Relaxed) == 0 {
            #[cfg(unix)]
            super::bell::ring(super::bell::END.load(Relaxed));
        } else {
            // (the Unix socket a server listens on is taken away first: `lstat` and `unlink`, which are async-signal-safe)
            #[cfg(unix)]
            crate::server::unix::remove_ours();
            // SAFETY: _exit is async-signal-safe.
            unsafe { _exit(143) }
        }
    }
    pub fn install() {
        // SAFETY: SIGTERM's handler does nothing but an atomic add, a write to a pipe (`bell`) and _exit.
        unsafe {
            signal(15, on_term as *const () as usize);
        }
    }
}

/// What wakes the thread that waits for SIGTERM: a pipe of the process's own, which the handler writes the process's number to. A thread that looked at the
/// count every 50 ms woke the processor twenty times a second for as long as an idle server ran.
#[cfg(unix)]
mod bell {
    use std::io::Read;
    use std::os::fd::IntoRawFd;
    use std::sync::atomic::AtomicI32;

    /// The end the handler writes to, open as long as the process runs; -1 before there is one, and where the process has no file left for a pipe.
    pub static END: AtomicI32 = AtomicI32::new(-1);

    extern "C" {
        fn write(fd: i32, bytes: *const u8, n: usize) -> isize;
        fn getpid() -> i32;
    }

    /// A pipe: the end to wait on, and the end to ring at, which is never closed.
    pub fn make() -> std::io::Result<(std::io::PipeReader, i32)> {
        let (reads, writes) = std::io::pipe()?;
        Ok((reads, writes.into_raw_fd()))
    }

    /// Called in the signal's handler, once: four bytes into an empty pipe, which has room for them, so nothing waits and errno stays as it was.
    pub fn ring(end: i32) {
        if end >= 0 {
            // SAFETY: getpid(2) and write(2) are async-signal-safe; four bytes of this call's own, to a file that is never closed.
            unsafe {
                let me = getpid().to_ne_bytes();
                let _ = write(end, me.as_ptr(), me.len());
            }
        }
    }

    /// Returns true at the ring, however long that takes; false where the pipe cannot be read. (A child between its fork and its exec has the handler and the
    /// pipe still: what a signal to it writes is its own number, and not this process's end.)
    pub fn wait(mut on: std::io::PipeReader) -> bool {
        let mut who = [0u8; 4];
        while on.read_exact(&mut who).is_ok() {
            if u32::from_ne_bytes(who) == std::process::id() {
                return true;
            }
        }
        false
    }
}

/// What a SIGTERM starts, step by step: `/ready` answers 503 while requests are still served, until `delay` returns (the drain delay: a load balancer that
/// polls `/ready` stops sending meanwhile); then the drain (no new request, the kept connections closed) and the wait of up to `bound` for the requests in
/// flight. Returns how many were still running at the bound.
pub fn leave(life: &Life, delay: impl FnOnce(), bound: Duration) -> usize {
    life.announce();
    delay();
    life.begin_drain();
    life.wait_idle(bound)
}

/// SIGTERM drains the process: a thread waits for it, answers `/ready` 503 for `delay` (`--drain-delay`) while it still serves, then stops the listeners
/// taking requests (`life`), waits up to `bound` for the requests in flight, says what it did and ends the process with `then` (0 where every request ended,
/// 1 where some were still running at the bound). `then` is where the caller closes what it holds first (a service stops its models) before the process ends.
/// A second SIGTERM ends the process at once, the delay too.
pub fn drain_on_sigterm(life: Arc<Life>, delay: Duration, bound: Duration, then: impl Fn(usize) + Send + 'static) {
    // (once for the process: the first listener's is the one that counts)
    static ONCE: std::sync::Once = std::sync::Once::new();
    let mut first = false;
    ONCE.call_once(|| first = true);
    if !first {
        return;
    }
    #[cfg(unix)]
    let bell = bell::make().ok().map(|(on, end)| {
        bell::END.store(end, Relaxed);
        on
    });
    sig::install();
    std::thread::spawn(move || {
        #[cfg(unix)]
        let rung = bell.is_some_and(bell::wait);
        #[cfg(not(unix))]
        let rung = false;
        // (no pipe to wait on, or a system without one: the count is looked at)
        while !rung && SIGNALS.load(Relaxed) == 0 {
            std::thread::sleep(Duration::from_millis(50));
        }
        if !delay.is_zero() {
            eprintln!("glyd: SIGTERM: /ready answers 503 for {}s (--drain-delay) while requests are still served, then the drain", delay.as_secs());
        }
        let left = leave(
            &life,
            || {
                std::thread::sleep(delay);
                eprintln!("glyd: SIGTERM: not taking requests; {} in flight, waited for up to {}s", life.inflight(), bound.as_secs());
            },
            bound,
        );
        if left == 0 {
            eprintln!("glyd: drained: every request ended");
        } else {
            eprintln!("glyd: drain bound reached: {left} request(s) still running are ended with the process");
        }
        then(left);
        crate::otel::flush(Duration::from_secs(5));
        if left == 0 {
            // (the last request's answer is written; the connection closes on its own before the process does)
            std::thread::sleep(Duration::from_millis(200));
        }
        std::process::exit(if left == 0 { 0 } else { 1 });
    });
}

// ---- the text of a scrape ------------------------------------------------------------------------------------------------------------------------

/// What a server's own state adds to a scrape: its model's name, and whether it is ready and draining.
pub struct State<'a> {
    pub model: &'a str,
    pub ready: bool,
    pub life: &'a Life,
    /// Whether this process runs a model (an engine's server) and so has tokens, latencies, a queue and a cache to tell of; the service that supervises them has not.
    pub engine: bool,
}

fn family(out: &mut String, name: &str, kind: &str, help: &str, lines: &[(String, String)]) {
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    for (labels, v) in lines {
        let _ = writeln!(out, "{name}{labels} {v}");
    }
}

fn one(v: impl std::fmt::Display) -> Vec<(String, String)> {
    vec![(String::new(), v.to_string())]
}

/// `render_of` the process's context.
pub fn render(s: &State) -> String {
    render_of(crate::runtime::context::Context::process(), s)
}

/// The metrics of the model of `rt` in Prometheus's text format (0.0.4): requests, tokens, the histograms of the first token and of the time between tokens, the scheduler's queue and what runs, the cache's
/// pages, the GPUs' memory.
pub fn render_of(rt: &crate::runtime::context::Context, s: &State) -> String {
    let f = &rt.figures;
    let mut o = String::with_capacity(4096);
    family(
        &mut o,
        "glyd_build_info",
        "gauge",
        "The version of this program and the model it serves.",
        &[(format!("{{version=\"{}\",model=\"{}\"}}", env!("CARGO_PKG_VERSION"), s.model.replace('\\', "\\\\").replace('"', "\\\"")), "1".into())],
    );
    family(&mut o, "glyd_uptime_seconds", "gauge", "Seconds since the server started.", &one(start().elapsed().as_secs_f64()));
    family(
        &mut o,
        "glyd_ready",
        "gauge",
        "1 where the model is loaded and the server takes requests (what /ready says), else 0.",
        &one(u8::from(s.ready && !s.life.leaving())),
    );
    family(
        &mut o,
        "glyd_draining",
        "gauge",
        "1 while the server drains (SIGTERM): it takes no new request and lets those in flight end.",
        &one(u8::from(s.life.draining())),
    );
    if let Some(front) = rt.render.get() {
        let lines: Vec<_> = front.up().iter().enumerate().map(|(i, up)| (format!("{{engine=\"{}\"}}", i + 1), u8::from(*up).to_string())).collect();
        family(&mut o, "glyd_render_engine_up", "gauge", "1 while the engine of glyd render (its place in --engine) is reached and in use, else 0.", &lines);
    }
    if s.engine {
        // (#451: `server::sleep`)
        let (now, (sleeps, wakes)) = (rt.rest.now(), rt.rest.counts());
        family(
            &mut o,
            "glyd_sleep_level",
            "gauge",
            "0 while the server is awake, 1 while its KV cache is off the GPU, 2 while its weights are too.",
            &one(now.level),
        );
        family(&mut o, "glyd_sleeps_total", "counter", "Times the server fell asleep.", &one(sleeps));
        family(&mut o, "glyd_wakes_total", "counter", "Times the server woke.", &one(wakes));
        if let Some(t) = now.woke_in {
            family(&mut o, "glyd_last_wake_seconds", "gauge", "Seconds the server's last wake took.", &one(t));
        }
    }
    family(&mut o, "glyd_requests_in_flight", "gauge", "Requests taken and not yet answered to their end.", &one(s.life.inflight()));
    let reqs: Vec<_> = ROUTES.iter().zip(&f.requests).map(|(r, c)| (format!("{{api=\"{r}\"}}"), c.load(Relaxed).to_string())).collect();
    family(&mut o, "glyd_requests_total", "counter", "Requests taken for an API (chat_completions, completions, messages, responses, ollama).", &reqs);
    let refused: Vec<_> =
        f.refused.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|((c, r), n)| (format!("{{code=\"{c}\",reason=\"{r}\"}}"), n.to_string())).collect();
    family(
        &mut o,
        "glyd_requests_refused_total",
        "counter",
        "Requests refused before any work, by status and why: key, origin, host, secret, timeout, body_size, header_size, malformed, draining, in_flight, connections, bodies, threads, unavailable, concurrency, queue_full, queued_tokens, kv_floor; and sequences an operator's bound ended: waiting_timeout, running_timeout.",
        &refused,
    );
    let lines = &crate::server::conns::CALLER_LINES;
    let lines: Vec<_> = ["read", "not_read"].iter().zip(lines).map(|(r, c)| (format!("{{outcome=\"{r}\"}}"), c.load(Relaxed).to_string())).collect();
    family(
        &mut o,
        "glyd_caller_lines_total",
        "counter",
        "glyd service's signed caller lines (X-Glyd-Caller) this server was sent: read (the request counted as that caller's) or not_read (counted as its own address's).",
        &lines,
    );
    family(
        &mut o,
        "glyd_client_addresses",
        "gauge",
        "Client addresses that hold a connection now, each with its own share (a caller glyd service verified is its own).",
        &one(crate::server::conns::process_addresses()),
    );
    let ends: Vec<_> = ENDS.iter().zip(&f.ended).map(|(r, c)| (format!("{{reason=\"{r}\"}}"), c.load(Relaxed).to_string())).collect();
    family(
        &mut o,
        "glyd_sequences_finished_total",
        "counter",
        "Sequences ended, by how: stop, length, stopped (the client left or cancelled) or error.",
        &ends,
    );
    if !s.engine {
        return o;
    }
    // (the step watchdog: how long the round in flight has run, against the bound past which the server ends: src/server/watchdog.rs)
    let running = rt.watch.running(crate::server::watchdog::now()).unwrap_or_default();
    family(
        &mut o,
        "glyd_step_seconds",
        "gauge",
        "Seconds the scheduler's round in flight has run (0: none runs); past glyd_watchdog_bound_seconds the server ends, for its supervisor to start it again.",
        &one(running.as_secs_f64()),
    );
    family(&mut o, "glyd_watchdog_bound_seconds", "gauge", "The step watchdog's bound (--watchdog-timeout; 0: off).", &one(rt.watch.bound().as_secs_f64()));
    // (a model split over several GPUs: each stage's step, which the watchdog watches against the same bound)
    let now = crate::server::watchdog::now();
    let stages: Vec<(String, String)> = rt
        .watch
        .stages()
        .iter()
        .map(|t| {
            let labels = format!("{{stage=\"{}\",device=\"{}\",layers=\"{}..{}\"}}", t.stage, t.device, t.layers.0, t.layers.1);
            (labels, t.running(now).unwrap_or_default().as_secs_f64().to_string())
        })
        .collect();
    if !stages.is_empty() {
        family(
            &mut o,
            "glyd_stage_step_seconds",
            "gauge",
            "Seconds each stage of a model split over several GPUs has run its step in flight (0: none runs); past glyd_watchdog_bound_seconds the server ends.",
            &stages,
        );
    }
    let v: Vec<u64> = rt.sched.iter().map(|a| a.load(Relaxed)).collect();
    family(&mut o, "glyd_prompt_tokens_total", "counter", "Prompt tokens run or found in the prefix cache.", &one(v[0] + f.prompt_tokens.load(Relaxed)));
    // (told only where the server tells its requests what they found: `Context::tell_cached`, as /stats)
    if rt.tell_cached.load(Relaxed) {
        family(&mut o, "glyd_prefix_cache_hit_tokens_total", "counter", "Prompt tokens found in the prefix cache.", &one(v[1]));
        family(
            &mut o,
            "glyd_prefix_cache_window_lost_total",
            "counter",
            "Sequences let in that found less of their start than the full-attention layers held, a sliding-window layer no longer having the window there.",
            &one(v[35]),
        );
        family(
            &mut o,
            "glyd_prefix_cache_window_lost_tokens_total",
            "counter",
            "Prompt tokens those sequences ran again that the full-attention layers held.",
            &one(v[36]),
        );
    }
    family(&mut o, "glyd_generated_tokens_total", "counter", "Tokens written to replies.", &one(f.tokens_out.load(Relaxed)));
    f.ttft.render(
        &mut o,
        "glyd_time_to_first_token_seconds",
        "Seconds from a sequence being sent to the scheduler to its first token (the queue, the prompt and the first step).",
    );
    f.token_gap.render(&mut o, "glyd_time_per_output_token_seconds", "Seconds between two tokens of one reply.");
    f.request_time.render(&mut o, "glyd_request_duration_seconds", "Seconds from a sequence being sent to the scheduler to its end.");
    // (a sequence's time by phase, as vLLM names them; and each step of the scheduler, what a fleet planner fits its model of a step's time to: #589)
    f.queue_time.render(&mut o, "glyd_request_queue_time_seconds", "Seconds a sequence waited for room in the scheduler before it was first let in to run.");
    f.prefill_time.render(&mut o, "glyd_request_prefill_time_seconds", "Seconds from a sequence being first let in to run to its first token.");
    f.decode_time.render(&mut o, "glyd_request_decode_time_seconds", "Seconds from a sequence's first token to its end.");
    f.inference_time.render(&mut o, "glyd_request_inference_time_seconds", "Seconds from a sequence being first let in to run to its end.");
    f.steps.time.render(
        &mut o,
        "glyd_step_duration_seconds",
        "Seconds of each scheduler step (a model pass of rows that decode and prompt chunks), from its launch to its results read; its count is the steps.",
    );
    f.steps.tokens.render(&mut o, "glyd_iteration_tokens_total", "Tokens of each scheduler step: its prompt tokens and its rows that decode.");
    let (_, _, prefill, rows, kv) = f.steps.totals();
    family(
        &mut o,
        "glyd_step_prefill_tokens_total",
        "counter",
        "Prompt tokens the scheduler's steps ran (a sequence run again from its tokens runs them again).",
        &one(prefill),
    );
    family(
        &mut o,
        "glyd_step_decode_rows_total",
        "counter",
        "Rows that decode in the scheduler's steps: a token of a sequence each (a drafting round is one).",
        &one(rows),
    );
    family(
        &mut o,
        "glyd_step_decode_kv_tokens_total",
        "counter",
        "Tokens in the KV cache that the scheduler's rows that decode read: each row's sequence's length at its step, summed.",
        &one(kv),
    );
    family(&mut o, "glyd_queue_depth", "gauge", "Sequences waiting for room in the scheduler.", &one(v[6]));
    family(&mut o, "glyd_sequences_running", "gauge", "Sequences the scheduler is running.", &one(v[5]));
    // (what a router compares engines by: the prompt work still waiting, and the time it would take at the rate prompts have run at)
    family(
        &mut o,
        "glyd_queue_prompt_tokens",
        "gauge",
        "Prompt tokens still to run before their first tokens: of the sequences waiting and of those whose prompt is being read (a start the prefix cache holds is counted until it is found).",
        &one(v[30]),
    );
    if v[32] > 0 {
        family(
            &mut o,
            "glyd_queue_prefill_seconds",
            "gauge",
            "An estimate of the seconds to run the queue's prompt tokens: glyd_queue_prompt_tokens at the rate the server's prompt passes have run at.",
            &one(v[30] as f64 * v[33] as f64 / v[32] as f64 / 1e9),
        );
    }
    family(&mut o, "glyd_batch_tokens", "gauge", "Tokens the running sequences hold in the KV cache now: their prompts and replies so far.", &one(v[31]));
    family(
        &mut o,
        "glyd_sequences_preempted_total",
        "counter",
        "Sequences sent back to wait for room (their tokens run again, or their cache swapped to the host).",
        &one(v[2]),
    );
    family(
        &mut o,
        "glyd_sequences_swapped_total",
        "counter",
        "Of the sequences sent back for room, those whose cache was swapped to the host and copied back.",
        &one(v[29]),
    );
    family(
        &mut o,
        "glyd_sequences_swap_no_room_total",
        "counter",
        "Of the sequences sent back for room, those whose swap would have been quicker than running their tokens again, and for which the computer's memory for swaps had no room.",
        &one(v[37]),
    );
    let why: Vec<_> = SENT_BACK.iter().zip(&f.sent_back).map(|(r, c)| (format!("{{reason=\"{r}\"}}"), c.load(Relaxed).to_string())).collect();
    family(
        &mut o,
        "glyd_sequences_sent_back_total",
        "counter",
        "Sequences sent back to wait, by why: room (the KV cache), priority (a request of a higher one), memory (another program took the GPU's, or the cache was made smaller for it), taken_back (12-bit pages not stored exactly).",
        &why,
    );
    for ((name, help), c) in [
        ("glyd_draft_rounds_total", "Rounds of drafted tokens checked by the model: a sequence's in a step."),
        ("glyd_draft_tokens_total", "Tokens drafted and checked by the model."),
        ("glyd_draft_tokens_kept_total", "Of the tokens drafted, those kept: each a token the model would have written itself."),
    ]
    .iter()
    .zip(&f.drafts)
    {
        family(&mut o, name, "counter", help, &one(c.load(Relaxed)));
    }
    // (by a request's class, where the scheduler has let one in: its priority and its key's label, each a bounded set; and the tokens the fairness among keys
    // charged each key)
    let classes = f.classes.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if !classes.is_empty() {
        let label = |(p, k): &(String, String)| format!("{{priority=\"{p}\",key=\"{k}\"}}");
        let admitted: Vec<_> = classes.iter().map(|(c, v)| (label(c), v[0].to_string())).collect();
        family(&mut o, "glyd_sequences_admitted_total", "counter", "Sequences let in to run, by their request's priority and key (bounded labels).", &admitted);
        let waiting: Vec<_> = classes.iter().map(|(c, v)| (label(c), v[1].to_string())).collect();
        family(&mut o, "glyd_queue_depth_by_class", "gauge", "Sequences waiting for room in the scheduler, by their request's priority and key.", &waiting);
    }
    let charged = f.key_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if !charged.is_empty() {
        let by: Vec<_> = charged.iter().map(|(k, n)| (format!("{{key=\"{k}\"}}"), n.to_string())).collect();
        family(
            &mut o,
            "glyd_key_tokens_total",
            "counter",
            "Tokens each key's sequences cost in the scheduler's fairness among keys: prompt tokens not found in the cache, and tokens made.",
            &by,
        );
    }
    family(
        &mut o,
        "glyd_queue_uncached_prompt_tokens",
        "gauge",
        "Prompt tokens still to run before their first tokens, less those the prefix cache holds as the scheduler last looked (the waiting ones' as they came, or as a cache-aware order last read them).",
        &one(v[34]),
    );
    let pages = f.kv_pages.load(Relaxed);
    if pages > 0 {
        let held = f.kv_pages_held.load(Relaxed);
        family(&mut o, "glyd_kv_cache_pages", "gauge", "Pages of the KV cache.", &one(pages));
        family(&mut o, "glyd_kv_cache_pages_used", "gauge", "Pages of the KV cache that running sequences hold.", &one(held));
        family(&mut o, "glyd_kv_cache_usage_ratio", "gauge", "Used pages of the KV cache over all of them (0 to 1).", &one(held as f64 / pages as f64));
        // (#203: what an endpoint picker sizes its prefix index by, in the shape of vLLM's vllm:cache_config_info: a block's tokens and the blocks, as labels)
        family(
            &mut o,
            "glyd_cache_config_info",
            "gauge",
            "The KV cache's shape for a router's prefix index: block_size, a block's tokens; num_gpu_blocks, the blocks the whole cache holds.",
            &[(format!("{{block_size=\"{}\",num_gpu_blocks=\"{}\"}}", crate::kv::PAGE, f.kv_blocks.load(Relaxed)), "1".to_string())],
        );
    }
    // (the caches' sizes, where the step says them, and how many more sequences fit now: #589)
    let c = &f.capacity;
    let (kv_bytes, kv_planned) = (c.kv_bytes.load(Relaxed), c.kv_planned_bytes.load(Relaxed));
    if kv_planned > 0 {
        family(&mut o, "glyd_kv_cache_bytes", "gauge", "Bytes of the KV cache's pools now.", &one(kv_bytes));
        family(
            &mut o,
            "glyd_kv_cache_planned_bytes",
            "gauge",
            "Bytes of the KV cache's pools as the plan made them (more than now while another program wants the GPU's memory).",
            &one(kv_planned),
        );
    }
    let (ex_bytes, ex_planned) = (c.expert_bytes.load(Relaxed), c.expert_planned_bytes.load(Relaxed));
    if ex_planned > 0 {
        family(&mut o, "glyd_expert_cache_bytes", "gauge", "Bytes of the expert cache's places on the GPU now.", &one(ex_bytes));
        family(&mut o, "glyd_expert_cache_planned_bytes", "gauge", "Bytes of the expert cache's places on the GPU as loaded.", &one(ex_planned));
    }
    let lengths = c.lengths();
    if !lengths.is_empty() {
        family(&mut o, "glyd_sequences_most", "gauge", "Sequences the scheduler runs at once at most.", &one(c.users.load(Relaxed)));
        let by: Vec<_> = lengths.iter().map(|(t, n)| (format!("{{tokens=\"{t}\"}}"), n.to_string())).collect();
        family(
            &mut o,
            "glyd_capacity_sequences",
            "gauge",
            "More sequences of this many tokens (prompt and reply) that the KV cache and the scheduler's free places hold now beside the running ones; waiting sequences take that room first.",
            &by,
        );
    }
    // (the host tier of KV pages, where it is on: src/kv_host.rs)
    let h = &f.kv_host;
    let limit = h.limit.load(Relaxed);
    if limit > 0 {
        family(&mut o, "glyd_kv_host_limit_bytes", "gauge", "The most bytes the host tier of KV pages holds.", &one(limit));
        family(&mut o, "glyd_kv_host_bytes", "gauge", "Bytes of KV blocks the host tier holds now.", &one(h.held.load(Relaxed)));
        family(&mut o, "glyd_kv_host_blocks", "gauge", "KV blocks the host tier holds now.", &one(h.blocks.load(Relaxed)));
        // (#203: the host tier's room in tokens, as vLLM's vllm:kv_offload_config_info says its own: the limit over a block's bytes as the tier holds
        // them now, a block being a page's tokens; said once the tier holds a block to size it by)
        let (held, blocks) = (h.held.load(Relaxed), h.blocks.load(Relaxed));
        if held > 0 && blocks > 0 {
            let tokens = limit / (held / blocks).max(1) * crate::kv::PAGE as u64;
            family(
                &mut o,
                "glyd_kv_offload_config_info",
                "gauge",
                "The host tier's room for a router: cpu_kv_cache_size_tokens, the tokens of KV blocks it holds at its limit.",
                &[(format!("{{cpu_kv_cache_size_tokens=\"{tokens}\"}}"), "1".to_string())],
            );
        }
        family(&mut o, "glyd_kv_host_blocks_stored_total", "counter", "KV blocks that left the GPU and were kept on the host.", &one(h.stored.load(Relaxed)));
        family(
            &mut o,
            "glyd_kv_host_blocks_returned_total",
            "counter",
            "KV blocks copied back from the host for a prompt that begins with them.",
            &one(h.returned.load(Relaxed)),
        );
        family(&mut o, "glyd_kv_host_evictions_total", "counter", "KV blocks the host tier let go for room.", &one(h.evicted.load(Relaxed)));
        family(&mut o, "glyd_kv_host_stored_bytes_total", "counter", "Bytes of the KV blocks copied to the host tier.", &one(h.stored_bytes.load(Relaxed)));
        family(
            &mut o,
            "glyd_kv_host_blocks_unread_total",
            "counter",
            "KV blocks the host tier let go for room that no prompt had back.",
            &one(h.unread.load(Relaxed)),
        );
    }
    // (the Responses API's store of responses, where it keeps any: src/server/stored.rs)
    if rt.responses.on() {
        let r = rt.responses.figures();
        family(&mut o, "glyd_responses_stored", "gauge", "Responses the Responses API's store keeps.", &one(r.kept));
        family(
            &mut o,
            "glyd_responses_stored_bytes",
            "gauge",
            "Bytes the store holds: the responses it keeps and those running in the background.",
            &one(r.bytes),
        );
        family(&mut o, "glyd_responses_background", "gauge", "Responses running in the background.", &one(r.running));
        let why = vec![("{why=\"idle\"}".to_string(), r.idle.to_string()), ("{why=\"room\"}".to_string(), r.room.to_string())];
        family(&mut o, "glyd_responses_evicted_total", "counter", "Stored responses let go by a bound: not used for the idle time, or for room.", &why);
    }
    if let Some((sent, dropped)) = crate::otel::counts() {
        family(&mut o, "glyd_trace_spans_exported_total", "counter", "Spans sent to the OTLP collector.", &one(sent));
        family(&mut o, "glyd_trace_spans_dropped_total", "counter", "Spans not sent: the collector did not take them, or the queue was full.", &one(dropped));
    }
    let (compiled, failed, found) = crate::constrain::counts();
    if compiled + found > 0 {
        let by = vec![("{outcome=\"compiled\"}".to_string(), (compiled - failed).to_string()), ("{outcome=\"failed\"}".to_string(), failed.to_string())];
        family(
            &mut o,
            "glyd_grammar_compiles_total",
            "counter",
            "Grammars of replies (a JSON schema, a regular expression ...) compiled, by whether they compiled.",
            &by,
        );
        family(&mut o, "glyd_grammar_cache_hits_total", "counter", "Grammars found in the cache, compiled or failed, and not compiled again.", &one(found));
    }
    let gpus = gpu_memory();
    if !gpus.is_empty() {
        let used: Vec<_> = gpus.iter().map(|(i, u, _)| (format!("{{gpu=\"{i}\"}}"), u.to_string())).collect();
        let total: Vec<_> = gpus.iter().map(|(i, _, t)| (format!("{{gpu=\"{i}\"}}"), t.to_string())).collect();
        family(&mut o, "glyd_gpu_memory_used_bytes", "gauge", "GPU memory in use on the computer (nvidia-smi), by GPU.", &used);
        family(&mut o, "glyd_gpu_memory_total_bytes", "gauge", "GPU memory, by GPU.", &total);
    }
    o
}

/// The Content-Type of a scrape.
pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

#[cfg(test)]
mod tests {
    use super::*;

    /// #257: a key's requests and tokens of a minute. A request past either is refused with the seconds left of the key's minute; the minute begins again
    /// after 60 seconds; each key has its own; and a key the policy does not bound is not counted.
    #[test]
    fn a_key_is_held_to_its_requests_and_tokens_of_a_minute() {
        let p =
            KeyPolicy::parse(r#"{"sha256:00000000000000aa": {"requests_per_minute": 2}, "*": {"tokens_per_minute": 100, "requests_per_minute": 50}}"#).unwrap();
        assert_eq!((p.rule(0xaa).requests_per_minute, p.rule(0xaa).tokens_per_minute), (Some(2), None));
        assert_eq!((p.rule(7).requests_per_minute, p.rule(7).tokens_per_minute), (Some(50), Some(100)));
        for bad in [
            r#"{"*": {"requests_per_minute": 0}}"#,
            r#"{"*": {"tokens_per_minute": -1}}"#,
            r#"{"*": {"tokens_per_minute": "9"}}"#,
            r#"{"*": {"per_minute": 1}}"#,
        ] {
            assert!(KeyPolicy::parse(bad).is_err(), "{bad}");
        }
        let (l, t0) = (KeyLimits::default(), Instant::now());
        let at = |s: u64| t0 + Duration::from_secs(s);
        // two requests a minute: the third is refused with what is left of the minute, and served in the next
        assert_eq!(l.enter(p.rule(0xaa), 0xaa, at(0)), Ok(()));
        assert_eq!(l.enter(p.rule(0xaa), 0xaa, at(10)), Ok(()));
        assert_eq!(l.enter(p.rule(0xaa), 0xaa, at(15)), Err((45, "requests_per_minute")));
        assert_eq!(l.enter(p.rule(0xaa), 0xaa, at(59)), Err((1, "requests_per_minute")));
        assert_eq!(l.enter(p.rule(0xaa), 0xaa, at(60)), Ok(()));
        // another key has its own minute; its tokens are counted as they are served, and the request after they are used up is refused
        assert_eq!(l.enter(p.rule(7), 7, at(0)), Ok(()));
        l.spend(7, 99, at(1));
        assert_eq!(l.enter(p.rule(7), 7, at(2)), Ok(()));
        l.spend(7, 40, at(3));
        assert_eq!(l.enter(p.rule(7), 7, at(4)), Err((56, "tokens_per_minute")));
        assert_eq!(l.enter(p.rule(8), 8, at(4)), Ok(()), "another key of the rest is not held to this one's tokens");
        assert_eq!(l.enter(p.rule(7), 7, at(61)), Ok(()));
        // tokens served after a minute is over are not the next minute's
        l.spend(8, 1000, at(70));
        assert_eq!(l.enter(p.rule(8), 8, at(71)), Ok(()));
        // a rule that bounds nothing counts nothing
        let free = KeyLimits::default();
        for _ in 0..1000 {
            assert_eq!(free.enter(&KeyRule::new("x"), 9, at(0)), Ok(()));
        }
        assert!(free.minutes.lock().unwrap().is_empty());
        // past the keys kept apart, a new key shares the count of the requests with no key
        let many = KeyLimits::default();
        let one = KeyRule { requests_per_minute: Some(1), ..KeyRule::new("other") };
        for k in 1..=LIMIT_KEYS as u64 {
            assert_eq!(many.enter(&one, k, at(0)), Ok(()));
        }
        assert_eq!(many.enter(&one, 1 << 40, at(1)), Ok(()));
        assert_eq!(many.enter(&one, 1 << 41, at(1)), Err((60, "requests_per_minute")));
        assert_eq!(many.minutes.lock().unwrap().len(), LIMIT_KEYS + 1);
    }

    /// The capacity profile (#589) is the least-squares fit of the steps' time: steps made from a known cost give that cost back; one user's steps (a row
    /// each) put the rows' cost in the base and fit the KV tokens'; the prompt tokens' rate is their steps' time less the decode rows in them; nothing is
    /// said before eight steps of a kind.
    #[test]
    fn the_capacity_profile_is_the_fit_of_the_steps() {
        let cost = |rows: u64, kv: u64| 2.0 + 0.5 * rows as f64 + 0.25 * kv as f64 / 1000.0;
        let step = |prefill: u64, rows: u64, kv: u64, ms: f64| Step {
            ns: (ms * 1e6) as u64,
            prefill_tokens: prefill,
            decode_rows: rows,
            decode_kv_tokens: kv,
            queued: 0,
            queued_uncached: 0,
        };
        let s = Steps::new();
        for i in 0..7u64 {
            s.step(step(0, 1 + i % 4, 1000 * (1 + i), cost(1 + i % 4, 1000 * (1 + i))));
        }
        assert_eq!(s.profile(), None, "seven steps say nothing");
        for i in 0..200u64 {
            let (rows, kv) = (1 + i % 8, 500 * (1 + i % 13) * (1 + i % 8));
            s.step(step(0, rows, kv, cost(rows, kv)));
        }
        // (prompt steps: 512 tokens at 10,000 a second, beside 2 rows of 4,000 KV tokens)
        for _ in 0..10 {
            s.step(step(512, 2, 4000, 51.2 + 0.5 * 2.0 + 0.25 * 4.0));
        }
        let p = s.profile().unwrap();
        let near = |a: f64, b: f64| (a - b).abs() < 1e-6 * (1.0 + b.abs());
        assert!(near(p.base_ms, 2.0) && near(p.per_row_ms, 0.5) && near(p.per_1k_kv_tokens_ms, 0.25), "{p:?}");
        assert!(near(p.step_ms(4, 8192), cost(4, 4 * 8192)));
        let rate = p.prefill_tokens_per_second.unwrap();
        assert!((rate - 10_000.0).abs() < 0.5, "{rate}");
        // one user: a row a step; the rows' cost is in the base, the KV tokens' still fitted
        let one = Steps::new();
        for i in 0..50u64 {
            one.step(step(0, 1, 1000 + 100 * i, cost(1, 1000 + 100 * i)));
        }
        let q = one.profile().unwrap();
        assert!(near(q.per_row_ms, 0.0) && near(q.per_1k_kv_tokens_ms, 0.25) && near(q.base_ms, 2.5), "{q:?}");
        assert_eq!(q.prefill_tokens_per_second, None, "no prompt steps");
        // a cost fitted below zero is noise: none is said below zero
        let noisy = Steps::new();
        for i in 0..50u64 {
            noisy.step(step(0, 1 + i % 3, 2000, 3.0 - 0.01 * (i % 3) as f64));
        }
        let r = noisy.profile().unwrap();
        assert!(r.per_row_ms >= 0.0 && r.per_1k_kv_tokens_ms >= 0.0 && r.base_ms > 0.0, "{r:?}");
    }

    #[test]
    fn a_histogram_is_cumulative_and_has_its_sum_and_count() {
        static H: Histogram = Histogram::new(&[0.1, 1.0]);
        for s in [0.05, 0.1, 0.5, 2.0, 30.0] {
            H.observe(s);
        }
        let mut o = String::new();
        H.render(&mut o, "x_seconds", "help");
        assert!(o.starts_with("# HELP x_seconds help\n# TYPE x_seconds histogram\n"), "{o}");
        for want in ["x_seconds_bucket{le=\"0.1\"} 2", "x_seconds_bucket{le=\"1\"} 3", "x_seconds_bucket{le=\"+Inf\"} 5", "x_seconds_count 5"] {
            assert!(o.contains(want), "{want} in {o}");
        }
        let sum: f64 = o.lines().find_map(|l| l.strip_prefix("x_seconds_sum ")).unwrap().parse().unwrap();
        assert!((sum - 32.65).abs() < 1e-6, "{sum}");
        assert_eq!(H.count(), 5);
    }

    /// What `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits` prints (MiB).
    #[test]
    fn nvidia_smi_lines_are_read_as_bytes() {
        assert_eq!(parse_smi("0, 1024, 16376\n1, 0, 24564\n"), [(0, 1024 << 20, 16376 << 20), (1, 0, 24564 << 20)]);
        assert!(parse_smi("No devices were found\n").is_empty());
        assert!(parse_smi("").is_empty());
    }

    /// The thread that waits for SIGTERM sleeps until the handler rings, and a ring with another process's number (a child's, before its exec) is not its own.
    #[cfg(unix)]
    #[test]
    fn the_wait_for_sigterm_ends_at_the_ring_and_not_before() {
        let (on, end) = super::bell::make().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let waits = std::thread::spawn(move || tx.send(super::bell::wait(on)).unwrap());
        let still = || rx.recv_timeout(Duration::from_millis(150)).is_err();
        assert!(still(), "nothing rang");
        // SAFETY: the pipe's own end, open for the length of the test; `ManuallyDrop` leaves it to `ring`.
        let mut other = std::mem::ManuallyDrop::new(unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(end) });
        std::io::Write::write_all(&mut *other, &(std::process::id() + 1).to_ne_bytes()).unwrap();
        assert!(still(), "another process's ring");
        super::bell::ring(end);
        assert!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), "the ring");
        waits.join().unwrap();
        super::bell::ring(-1);
        std::mem::ManuallyDrop::into_inner(other);
    }

    /// A drain takes no new request, lets the ones in flight end, and says how many did not within its bound.
    #[test]
    fn a_drain_refuses_new_requests_and_waits_for_the_ones_in_flight() {
        let life = Arc::new(Life::default());
        let a = life.enter().expect("a request is taken");
        let b = life.enter().expect("another");
        assert_eq!((life.inflight(), life.draining()), (2, false));
        life.begin_drain();
        assert!(life.enter().is_none(), "a request was taken while draining");
        assert_eq!(life.inflight(), 2, "a refused request is not counted");
        // the bound: two are still in flight
        assert_eq!(life.wait_idle(Duration::from_millis(100)), 2);
        drop(a);
        let l2 = life.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            drop(b);
            l2.inflight()
        });
        let t0 = Instant::now();
        assert_eq!(life.wait_idle(Duration::from_secs(10)), 0);
        assert!(t0.elapsed() < Duration::from_secs(5), "waited for the bound and not for the request");
        assert_eq!(t.join().unwrap(), 0);
        assert_eq!(life.drain(Duration::from_millis(10)), 0);
    }

    /// The scrape has every family the operator is promised, each with its HELP and TYPE, and its lines read as Prometheus's text format. The figures are a model's of its own: the
    /// process's are written by every other test's scheduler as they run beside this one.
    #[test]
    fn a_scrape_has_the_promised_families_in_the_text_format() {
        let life = Life::default();
        let rt = crate::runtime::context::Context::new();
        let f = &rt.figures;
        f.request("/v1/chat/completions");
        f.refused(401);
        f.ttft.observe(0.2);
        f.token_gap.observe(0.01);
        f.kv_pages.store(100, Relaxed);
        f.kv_blocks.store(2048, Relaxed);
        f.kv_pages_held.store(25, Relaxed);
        let text = render_of(&rt, &State { model: "Qwen/Qwen3-8B", ready: true, life: &life, engine: true });
        for name in [
            "glyd_build_info",
            "glyd_ready",
            "glyd_draining",
            "glyd_requests_in_flight",
            "glyd_requests_total",
            "glyd_requests_refused_total",
            "glyd_sequences_finished_total",
            "glyd_prompt_tokens_total",
            "glyd_generated_tokens_total",
            "glyd_time_to_first_token_seconds",
            "glyd_time_per_output_token_seconds",
            "glyd_request_duration_seconds",
            "glyd_queue_depth",
            "glyd_sequences_running",
            "glyd_queue_prompt_tokens",
            "glyd_batch_tokens",
            "glyd_sequences_preempted_total",
            "glyd_sequences_swapped_total",
            "glyd_sequences_swap_no_room_total",
            "glyd_kv_cache_pages_used",
            "glyd_kv_cache_usage_ratio",
            "glyd_request_queue_time_seconds",
            "glyd_request_prefill_time_seconds",
            "glyd_request_decode_time_seconds",
            "glyd_request_inference_time_seconds",
            "glyd_step_duration_seconds",
            "glyd_iteration_tokens_total",
            "glyd_step_prefill_tokens_total",
            "glyd_step_decode_rows_total",
            "glyd_step_decode_kv_tokens_total",
            "glyd_sequences_sent_back_total",
            "glyd_draft_rounds_total",
            "glyd_draft_tokens_total",
            "glyd_draft_tokens_kept_total",
        ] {
            assert!(text.contains(&format!("# TYPE {name} ")) && text.contains(&format!("# HELP {name} ")), "{name} in {text}");
        }
        assert!(
            text.contains("glyd_requests_total{api=\"chat_completions\"} ") && text.contains("glyd_requests_refused_total{code=\"401\",reason=\"key\"} "),
            "{text}"
        );
        // (a 503's reason is its limit's, where the caller says it)
        f.refused_for(503, "draining");
        assert!(render_of(&rt, &State { model: "m", ready: true, life: &life, engine: true })
            .contains("glyd_requests_refused_total{code=\"503\",reason=\"draining\"} "));
        // (#203: the cache's shape for a router's prefix index, and the host tier's room in tokens once it holds a block to size it by)
        assert!(text.contains("glyd_cache_config_info{block_size=\"16\",num_gpu_blocks=\"2048\"} 1\n"), "{text}");
        let h = &f.kv_host;
        (h.limit.store(1 << 30, Relaxed), h.held.store(8 << 20, Relaxed), h.blocks.store(4, Relaxed));
        let with_tier = render_of(&rt, &State { model: "m", ready: true, life: &life, engine: true });
        // (a block of 2 MiB: 512 of them in 1 GiB, 16 tokens each)
        assert!(with_tier.contains("glyd_kv_offload_config_info{cpu_kv_cache_size_tokens=\"8192\"} 1\n"), "{with_tier}");
        assert!(text.contains("glyd_build_info{version=\"") && text.contains("model=\"Qwen/Qwen3-8B\""), "{text}");
        assert!(text.contains("glyd_ready 1\n") && text.contains("glyd_draining 0\n"), "{text}");
        life.begin_drain();
        let text = render_of(&rt, &State { model: "m", ready: true, life: &life, engine: true });
        assert!(text.contains("glyd_ready 0\n") && text.contains("glyd_draining 1\n"), "{text}");
        // every line is a comment or `name{labels} number`
        for l in text.lines().filter(|l| !l.starts_with('#')) {
            let (name, v) = l.rsplit_once(' ').unwrap_or_else(|| panic!("{l}"));
            assert!(v.parse::<f64>().is_ok(), "{l}");
            assert!(name.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && !name.contains(' ') || name.contains('{'), "{l}");
        }
    }

    #[test]
    fn a_timer_counts_the_first_token_the_gaps_and_the_end() {
        let f = figures();
        let (t0, g0, r0) = (f.ttft.count(), f.token_gap.count(), f.request_time.count());
        let mut t = Timer::start(3);
        t.token();
        t.token();
        t.token();
        t.end("stop");
        // (the counts are the process's: other tests add to them, so at least ours)
        assert!(f.ttft.count() > t0 && f.token_gap.count() >= g0 + 2 && f.request_time.count() > r0);
    }
}
