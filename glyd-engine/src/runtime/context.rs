//! The runtime context (ROADMAP R16; docs/design/runtime.md section 4): what one served model owns of the state that was the process's, so that a process can serve more than one. A
//! scheduler writes its figures here, its sequences' tokens and ends are counted here, the first failure of its engine is kept here, and what `/v1/glyd/info` says of it is here; the listener
//! that answers for the model reads them from the same context (`server::listen_in`, `sched::Sched::in_context`).
//!
//! A program that serves one model names none: everything uses the process's own (`Context::process`), as it did when these were statics. What is one a process by its nature stays so: the
//! driver, the kernels' code, the CPU's kernels and cores, the settings read from the environment, the signals.

use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, OnceLock};

pub struct Context {
    /// The scheduler's figures as its last round left them (`sched::Sched::gauges`' order; `sched::stats_json_of`).
    pub sched: [AtomicU64; crate::sched::FIGURES],
    /// The requests, tokens and ends counted for `/metrics` (src/ops.rs).
    pub figures: crate::ops::Figures,
    /// The engine's first failure (when, and what): nothing is sure of the GPU after one, so `/v1/glyd/info` says the server has failed from then on.
    pub failed: Mutex<Option<(f64, String)>>,
    /// The engine's device was lost (a sticky device error, `ffi::Error::sticky`): the server ends itself in a moment, and a request that comes meanwhile is
    /// refused at once (503, `failed`'s words), never sent to the engine.
    pub lost: std::sync::atomic::AtomicBool,
    /// What `/v1/glyd/info` says that does not change while the server runs (`serve` sets it once the model is loaded).
    pub info: OnceLock<crate::server::Info>,
    /// The `system_fingerprint` of every reply (`server::fingerprint`), made once: by default the fingerprint of what serves the model (the build, the model and its
    /// level, the settings that can change a reply), else what the operator's `--fingerprint-mode` says (a value of their own, or None: no fingerprint).
    pub fingerprint: OnceLock<Option<String>>,
    /// What the server says of how it serves the model (`server::properties`: the chat template, what it can do, the modalities, the defaults), made once: the fields
    /// `/v1/glyd/info` has of them.
    pub properties: OnceLock<Vec<(&'static str, glyd_gpu::json::Value)>>,
    /// The tokens of the marks that open and close the model's thinking (`server::thinking_marks`), made once; None inside: the model has none the scheduler can follow.
    pub thinking_marks: OnceLock<Option<(Vec<u32>, Vec<u32>)>>,
    /// Whether a request with no cache scope of its own (`cache_salt`) is told, in its usage, how many of its prompt's tokens were found in the cache. Off unless the server's
    /// operator says so (GLYD_ENGINE_CACHED_USAGE=1: every caller is one user): the cache is one for all such requests, and a count would let one caller learn how another's
    /// prompt begins. Not decided by the listener's address: a server on a loopback address may answer callers from anywhere, behind `glyd service` or another proxy.
    pub tell_cached: AtomicBool,
    /// The cache's events (blocks stored and removed by name, with their tokens: src/kv_events.rs), for `/v1/glyd/kv/events`. Off unless the server's operator turns them on
    /// (GLYD_ENGINE_KV_EVENTS=1): they carry every caller's prompts.
    pub kv_events: Option<crate::kv_events::Log>,
    /// Where they are published over ZeroMQ, where they are (`--kv-events-zmq`): a router asks the gRPC service for it. Set before the server listens.
    pub kv_published: OnceLock<crate::kv_events::Published>,
    /// The requests that run on the model, and the last that ended, by id (`/v1/glyd/requests/ID`): each model's, so that one model's server neither finds nor
    /// cancels another's.
    pub(crate) tracks: Mutex<std::collections::VecDeque<crate::server::Track>>,
    /// What the operator bounds the model's requests by (`--max-in-flight`, `--max-queued-requests`, the waiting and running times ...: `ops::Admission`), set once
    /// where its server starts; the defaults where it is not (`admission`).
    pub admission: OnceLock<crate::ops::Admission>,
    /// The managed platforms' routes the operator or the platform's environment turned on (`--platform-routes`, `AIP_PREDICT_ROUTE`; #593,
    /// `server::platforms`): none, the routes as before.
    pub platforms: std::sync::OnceLock<crate::server::platforms::Platforms>,
    /// Whether `/metrics` answers with no key where the server has one (`--metrics-no-auth`): a router or a scraper that sends none.
    pub metrics_open: AtomicBool,
    /// The bytes of answers the managed platforms' requests hold now, in all and by client (`server::platforms::Spend`).
    pub platform_held: crate::server::platforms::Held,
    /// The Responses API's finished responses, kept for `previous_response_id` and `GET /v1/responses/ID` (`server::stored`): each model's own, bounded
    /// by what the operator set where its server starts (`--responses-store` ...), the defaults where it is not.
    pub responses: crate::server::stored::Responses,
    /// The directory a conversation's KV blocks are saved to and restored from (`--kv-file-dir`, made absolute where its server starts; #594,
    /// `server::kvfile`): none, the routes are off.
    pub kv_files: std::sync::OnceLock<std::path::PathBuf>,
    /// The server's part where one engine process reads the prompts and another writes the answers (`--role`, `server::apart`): unset, it does both.
    pub apart: OnceLock<Arc<crate::server::apart::Apart>>,
    /// What each API key used of its minute, where the operator bounds a key's requests or tokens a minute (`--key-policy`, `ops::KeyLimits`; #257).
    pub key_limits: crate::ops::KeyLimits,
    /// The model's other names (`--served-model-name A,B,C`: B and C; #257), which the model list shows beside the one it is served by.
    pub served_aliases: std::sync::OnceLock<Vec<String>>,
    /// GPU memory other programs took while the model is served, and what the scheduler did when a step found none (#247): the scheduler's thread writes it,
    /// `/v1/glyd/info` and `/v1/glyd/status` read it.
    pub pressure: Mutex<Pressure>,
    /// Whether the server sleeps, its GPU memory given back, and what the operator set of it (#451: `server::sleep`).
    pub rest: crate::server::sleep::Rest,
    /// The served weights: their version, and whether they are being replaced while the server runs (`--weights-dir`, src/server/weights.rs).
    pub weights: crate::server::weights::Weights,
    /// Where its last load's time went (src/start.rs).
    pub start: crate::start::Clock,
    /// The rate this model's prompts ran at on this GPU in tokens a second, as its plan's kept runs measured it (#150: `plan::recorded_prefill`), set where
    /// its server starts: what a first-token target (`ops::Admission::first_token_target`) is read at until the server's own passes have run enough.
    pub recorded_prefill: OnceLock<f64>,
    /// The LoRA adapters the model is served with (src/lora.rs: `serve --lora`, a variant's `ADAPTER`), set where its server starts and changed by the
    /// load and unload routes while it runs (`--lora-dir`, src/server/adapters.rs): what a request's `model` selects (`lora::Registry::select`), what
    /// `/v1/models` lists beside the model and `/v1/glyd/info` names. Unset: none.
    pub adapters: crate::lora::Registry,
    /// The one directory adapters are loaded from while the server runs, each by its name (`--lora-dir`, made absolute where its server starts): none,
    /// the load and unload routes are off.
    pub lora_dir: OnceLock<std::path::PathBuf>,
    /// What the model is as an embedding model (src/embed.rs: its pooling, as its release says), set where it loads; unset: a model that writes text. An
    /// embedding model answers `/v1/embeddings` and Ollama's `/api/embed` and refuses a request for text; a model that writes text the reverse.
    pub embedding: OnceLock<crate::embed::Spec>,
    /// How a request's thread has a page's route picked on the engine's thread before its prompt is made (`server::work_until` sets it; `server::Job::Look`).
    pub look: OnceLock<Look>,
    /// The step watchdog's timer on the scheduler's rounds, and the deep probe's kept answer (src/server/watchdog.rs).
    pub watch: crate::server::watchdog::Watch,
    /// The users' requests this server has accepted and not yet answered (a request that generates: `server::dispatch`'s `generating`), from the
    /// moment it is accepted, before its first step: what the self-benchmark yields to (#1287).
    pub users: Arc<std::sync::atomic::AtomicUsize>,
    /// Where the replies' tokens are made, for a server whose model runs on a cluster (src/server/afar.rs); unset: the scheduler's.
    pub afar: OnceLock<crate::server::afar::Front>,
    /// The tool servers whose tools this server offers the model and runs itself (the config file's `[mcp]`, src/mcp.rs); unset: none.
    pub tools: OnceLock<Arc<crate::mcp::Set>>,
    /// The engines the replies' tokens come from, for `glyd render` (src/server/render.rs); unset: the scheduler's.
    pub render: OnceLock<crate::server::render::Front>,
    /// Whether this server answers `glyd render` (`--engine-api`: src/server/tokens.rs); off unless the operator turns it on.
    pub engine_api: std::sync::atomic::AtomicBool,
}

/// A page's route picked by the model's router (`sched::ModelStep::look`), asked from a request's thread: done when it returns.
pub type Look = Box<dyn Fn(&Arc<crate::vision::Image>) -> crate::ffi::Result<()> + Send + Sync>;

/// The prompt tokens the server's own passes must have read before their rate is the one a first-token target is read at (`Context::prefill_rate`).
pub const RATE_FROM: u64 = 2048;

/// Less than this beyond what other programs held of the GPU when the model began serving is not said to be taken (the driver's and the libraries' own growth).
pub const PRESSURE_FLOOR: u64 = 256 << 20;

/// GPU memory other programs took while the model is served (`Context::pressure`). Every serving-time buffer is made at the load, so memory taken later slows
/// nothing; where a step still finds none, its sequences are sent back to wait and run again (`sched::Sched::squeeze`), and these say so.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pressure {
    /// The least other programs (and the driver's own context) have held of the GPU since the model began serving, in bytes: what is taken is measured from it.
    pub base: Option<u64>,
    /// What they hold beyond it at the last reading, and when that was (seconds since 1970).
    pub taken: u64,
    pub measured_at: Option<f64>,
    /// Since when they have held at least `PRESSURE_FLOOR` beyond it (None: they do not now), the most they took then, and the last reading that found it taken.
    pub since: Option<f64>,
    pub most: u64,
    pub last_seen: Option<f64>,
    /// The steps that found no memory, the last one's time and words, the sequences sent back to wait for it and those ended after waiting too long
    /// (`sched::MEMORY_TAKEN`), and whether new sequences are held back now.
    pub shorts: u64,
    pub short_at: Option<f64>,
    pub short_error: Option<String>,
    pub sent_back: u64,
    pub ended: u64,
    pub holding: bool,
    /// The pools of keys and values as the scheduler made them for memory other programs took (`sched::Sched::resize_cache`): the bytes they hold now and as
    /// the plan made them (0: an engine whose cache is not made another size), the times they were made another size, since when they hold less than the plan's (None: all of it),
    /// the least they held then, and when they were last made whole again.
    pub cache_bytes: u64,
    pub cache_full: u64,
    pub resizes: u64,
    pub smaller_since: Option<f64>,
    pub least: u64,
    pub whole_at: Option<f64>,
    /// The expert cache's places on the GPU as the scheduler made them for memory other programs took (#247: `sched::Sched::resize_places`): the bytes they
    /// hold now and as they were loaded (0: an engine with no places made another number), since when they hold fewer (None: as many as loaded), the least
    /// they held then, and when they were last made as many as loaded again.
    pub expert_bytes: u64,
    pub expert_full: u64,
    pub expert_smaller_since: Option<f64>,
    pub expert_least: u64,
    pub expert_whole_at: Option<f64>,
}

impl Pressure {
    /// The scheduler made the pools of keys and values another size at `now`: they hold `bytes` of the `full` the plan gave them.
    pub fn resized(&mut self, bytes: u64, full: u64, now: f64) {
        (self.cache_bytes, self.cache_full) = (bytes, full);
        self.resizes += 1;
        if bytes < full {
            if self.smaller_since.is_none() {
                (self.smaller_since, self.least) = (Some(now), bytes);
            }
            self.least = self.least.min(bytes);
        } else {
            self.smaller_since = None;
            self.whole_at = Some(now);
        }
    }

    /// The scheduler made the expert cache's places another number at `now`: they hold `bytes` of the `full` they were loaded with.
    pub fn places_resized(&mut self, bytes: u64, full: u64, now: f64) {
        (self.expert_bytes, self.expert_full) = (bytes, full);
        if bytes < full {
            if self.expert_smaller_since.is_none() {
                (self.expert_smaller_since, self.expert_least) = (Some(now), bytes);
            }
            self.expert_least = self.expert_least.min(bytes);
        } else if self.expert_smaller_since.take().is_some() {
            self.expert_whole_at = Some(now);
        }
    }

    /// A reading at `now`: other programs hold `others` bytes of the GPU.
    pub fn read(&mut self, others: u64, now: f64) {
        let base = self.base.map_or(others, |b| b.min(others));
        self.base = Some(base);
        self.taken = others - base;
        self.measured_at = Some(now);
        if self.taken >= PRESSURE_FLOOR {
            if self.since.is_none() {
                (self.since, self.most) = (Some(now), 0);
            }
            self.most = self.most.max(self.taken);
            self.last_seen = Some(now);
        } else {
            self.since = None;
        }
    }

    /// As `/v1/glyd/info` (`memory.pressure`), `/v1/glyd/status` (`gpu_pressure`) and the service's `glyd ps` say it: the bytes, the times (seconds since 1970), the
    /// counts and the words.
    pub fn json(&self) -> String {
        let t = |t: Option<f64>| t.map_or("null".to_string(), |t| format!("{t:.3}"));
        let words = |w: Option<String>| w.map_or("null".to_string(), |w| crate::server::jstr(&w));
        format!(
            "{{\"taken_bytes\":{},\"base_bytes\":{},\"measured_at\":{},\"since\":{},\"most_bytes\":{},\"last_seen\":{},\"short_steps\":{},\"short_at\":{},\"short_error\":{},\"sent_back\":{},\"ended\":{},\"holding\":{},\"cache_bytes\":{},\"cache_planned_bytes\":{},\"cache_given_back_bytes\":{},\"cache_resizes\":{},\"cache_smaller_since\":{},\"expert_cache_bytes\":{},\"expert_cache_planned_bytes\":{},\"words\":{}}}",
            self.taken,
            self.base.map_or("null".to_string(), |b| b.to_string()),
            t(self.measured_at),
            t(self.since),
            self.most,
            t(self.last_seen),
            self.shorts,
            t(self.short_at),
            words(self.short_error.clone()),
            self.sent_back,
            self.ended,
            self.holding,
            self.cache_bytes,
            self.cache_full,
            self.cache_full.saturating_sub(self.cache_bytes),
            self.resizes,
            t(self.smaller_since),
            self.expert_bytes,
            self.expert_full,
            words(self.words())
        )
    }

    /// What the status says of it in words: None where nothing was ever taken and no step went short.
    pub fn words(&self) -> Option<String> {
        let mib = |b: u64| b >> 20;
        let at = |t: f64| crate::server::rfc3339(t as u64);
        let mut out = match (self.since, self.last_seen) {
            (Some(since), _) => format!("GPU memory taken by another process: {} MiB since {}", mib(self.taken), at(since)),
            (None, Some(last)) => format!("GPU memory was taken by another process (up to {} MiB), given back by {}", mib(self.most), at(last)),
            (None, None) if self.shorts == 0 && self.resizes == 0 && self.expert_smaller_since.is_none() && self.expert_whole_at.is_none() => return None,
            (None, None) => String::new(),
        };
        if let Some(t) = self.short_at {
            let sep = if out.is_empty() { "" } else { "; " };
            out += &format!(
                "{sep}{} steps found no GPU memory, the last at {}: {} requests sent back to wait, {} ended{}",
                self.shorts,
                at(t),
                self.sent_back,
                self.ended,
                if self.holding { " (new requests are held back for now)" } else { "" }
            );
        }
        let sep = if out.is_empty() { "" } else { "; " };
        match (self.smaller_since, self.whole_at) {
            (Some(t), _) => {
                out += &format!(
                    "{sep}the KV cache gave {} MiB of its {} MiB back to the GPU since {}",
                    mib(self.cache_full.saturating_sub(self.cache_bytes)),
                    mib(self.cache_full),
                    at(t)
                )
            }
            (None, Some(t)) => {
                out += &format!(
                    "{sep}the KV cache was made smaller (down to {} MiB) and holds its {} MiB again since {}",
                    mib(self.least),
                    mib(self.cache_full),
                    at(t)
                )
            }
            (None, None) => {}
        }
        // (the expert cache's places, given back before the KV cache: their own times)
        let sep = if out.is_empty() { "" } else { "; " };
        match (self.expert_smaller_since, self.expert_whole_at) {
            (Some(t), _) => {
                out += &format!(
                    "{sep}the expert cache holds {} MiB of its {} MiB on the GPU since {} (the other experts are copied in from the computer's memory as they are asked for)",
                    mib(self.expert_bytes),
                    mib(self.expert_full),
                    at(t)
                )
            }
            (None, Some(t)) => {
                out += &format!(
                    "{sep}the expert cache was made smaller (down to {} MiB) and holds its {} MiB on the GPU again since {}",
                    mib(self.expert_least),
                    mib(self.expert_full),
                    at(t)
                )
            }
            (None, None) => {}
        }
        Some(out)
    }
}

thread_local! {
    /// The context `Context::serve_here` gave this thread.
    static HERE: std::cell::RefCell<Option<Arc<Context>>> = const { std::cell::RefCell::new(None) };
}

impl Context {
    /// A context of its own: a second model of the process, or a test's server.
    pub fn new() -> Arc<Context> {
        Arc::new(Context {
            sched: [const { AtomicU64::new(0) }; crate::sched::FIGURES],
            figures: crate::ops::Figures::new(),
            failed: Mutex::new(None),
            lost: std::sync::atomic::AtomicBool::new(false),
            info: OnceLock::new(),
            fingerprint: OnceLock::new(),
            properties: OnceLock::new(),
            thinking_marks: OnceLock::new(),
            tell_cached: AtomicBool::new(std::env::var_os("GLYD_ENGINE_CACHED_USAGE").is_some_and(|v| v == "1")),
            kv_published: OnceLock::new(),
            kv_events: std::env::var_os("GLYD_ENGINE_KV_EVENTS").is_some_and(|v| v == "1").then(crate::kv_events::Log::new),
            tracks: Mutex::new(std::collections::VecDeque::new()),
            admission: OnceLock::new(),
            platforms: Default::default(),
            metrics_open: AtomicBool::new(false),
            platform_held: Default::default(),
            responses: Default::default(),
            kv_files: Default::default(),
            apart: OnceLock::new(),
            key_limits: Default::default(),
            served_aliases: Default::default(),
            pressure: Mutex::new(Pressure::default()),
            rest: Default::default(),
            weights: Default::default(),
            start: Default::default(),
            recorded_prefill: OnceLock::new(),
            adapters: Default::default(),
            lora_dir: OnceLock::new(),
            embedding: OnceLock::new(),
            look: OnceLock::new(),
            watch: Default::default(),
            users: Default::default(),
            afar: OnceLock::new(),
            tools: OnceLock::new(),
            render: OnceLock::new(),
            engine_api: Default::default(),
        })
    }

    /// A context whose server tells its callers what was found in the cache (`tell_cached`), for the checks and tests that read those counts.
    #[cfg(any(test, feature = "dev"))]
    pub fn telling() -> Arc<Context> {
        let rt = Context::new();
        rt.tell_cached.store(true, std::sync::atomic::Ordering::Relaxed);
        rt
    }

    /// The rate the model's prompts run at here, in tokens a second: the server's own prompt passes' once they have read `RATE_FROM` tokens (the scheduler's
    /// figures: the tokens of its passes over their time), else the rate its plan's kept runs measured on this GPU (`recorded_prefill`); None: neither yet.
    pub fn prefill_rate(&self) -> Option<f64> {
        use std::sync::atomic::Ordering::Relaxed;
        let (tokens, ns) = (self.sched[32].load(Relaxed), self.sched[33].load(Relaxed));
        if tokens >= RATE_FROM && ns > 0 {
            return Some(tokens as f64 * 1e9 / ns as f64);
        }
        self.recorded_prefill.get().copied()
    }

    /// Whether this is `glyd render` with none of its engines reached: it is not ready.
    pub fn engineless(&self) -> bool {
        self.render.get().is_some_and(|f| !f.ready())
    }

    /// The bounds of the model's requests (`admission`): the operator's, else the defaults.
    pub fn admission(&self) -> &crate::ops::Admission {
        static DEFAULT: OnceLock<crate::ops::Admission> = OnceLock::new();
        self.admission.get().unwrap_or_else(|| DEFAULT.get_or_init(crate::ops::Admission::default))
    }

    /// A context of its own whose cache's events are kept (`kv_events`), whatever the environment says: a test's, or a program that reads them itself.
    pub fn with_kv_events() -> Arc<Context> {
        let mut c = Context::new();
        Arc::get_mut(&mut c).expect("a new context").kv_events = Some(crate::kv_events::Log::new());
        c
    }

    /// The process's own: what a program that serves one model uses, and every caller that names no other.
    pub fn process() -> &'static Arc<Context> {
        static P: OnceLock<Arc<Context>> = OnceLock::new();
        P.get_or_init(Context::new)
    }

    /// The context of the model this thread serves: the one `serve_here` gave it (the second model of `serve --with`), else the process's.
    pub fn current() -> Arc<Context> {
        HERE.with(|h| h.borrow().clone()).unwrap_or_else(|| Context::process().clone())
    }

    /// This thread serves the model of `c` from now on: its server, scheduler and figures are `c`'s (`current`).
    pub fn serve_here(c: Arc<Context>) {
        HERE.with(|h| *h.borrow_mut() = Some(c));
    }

    /// The memory other programs took and what the scheduler did for it (`pressure`), as it is now.
    pub fn pressure(&self) -> Pressure {
        self.pressure.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// `pressure` changed by `f`.
    pub fn press(&self, f: impl FnOnce(&mut Pressure)) {
        f(&mut self.pressure.lock().unwrap_or_else(|e| e.into_inner()));
    }

    /// The engine failed (`what`): kept if it is the first.
    pub fn fail(&self, what: &str) {
        let mut f = self.failed.lock().unwrap_or_else(|e| e.into_inner());
        if f.is_none() {
            *f = Some((crate::monitor::clock(), what.to_string()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread that serves a model of its own (`serve_here`) reads that model's context as its current one; another thread reads the process's.
    #[test]
    fn the_current_context_is_the_threads_own_or_the_processs() {
        let own = Context::new();
        let mine = own.clone();
        let seen = std::thread::spawn(move || {
            Context::serve_here(mine.clone());
            Arc::ptr_eq(&Context::current(), &mine)
        })
        .join()
        .unwrap();
        assert!(seen, "a thread given a context serves in it");
        let other = std::thread::spawn(|| Arc::ptr_eq(&Context::current(), Context::process())).join().unwrap();
        assert!(other, "a thread given none serves in the process's");
        assert!(!Arc::ptr_eq(&own, Context::process()));
    }

    /// #247: the KV cache made smaller for memory another program wants, then whole again: what it gave back and since when, the least it held, said in the
    /// status's words and fields.
    #[test]
    fn the_cache_made_smaller_and_whole_again_is_said() {
        let mut p = Pressure::default();
        p.resized(3 << 30, 6 << 30, 100.0);
        p.resized(3 << 29, 6 << 30, 105.0);
        assert_eq!((p.resizes, p.smaller_since, p.least), (2, Some(100.0), 3 << 29));
        assert!(p.words().unwrap().starts_with("the KV cache gave 4608 MiB of its 6144 MiB back to the GPU since "), "{:?}", p.words());
        assert!(p.json().contains("\"cache_bytes\":1610612736,\"cache_planned_bytes\":6442450944,\"cache_given_back_bytes\":4831838208,\"cache_resizes\":2,\"cache_smaller_since\":100.000"), "{}", p.json());
        p.resized(6 << 30, 6 << 30, 130.0);
        assert_eq!((p.smaller_since, p.whole_at), (None, Some(130.0)));
        assert!(p.words().unwrap().starts_with("the KV cache was made smaller (down to 1536 MiB) and holds its 6144 MiB again since "), "{:?}", p.words());
    }

    /// #247: the expert cache's places made fewer, then as many as loaded again: what they hold now and as loaded said after the KV cache's words (its own
    /// times), and in the fields; an engine whose KV cache was not made another size says the places alone.
    #[test]
    fn the_expert_cache_made_smaller_and_whole_again_is_said() {
        let mut p = Pressure::default();
        p.places_resized(2 << 30, 4 << 30, 100.0);
        p.places_resized(1 << 30, 4 << 30, 105.0);
        assert_eq!((p.expert_smaller_since, p.expert_least), (Some(100.0), 1 << 30));
        let w = p.words().unwrap();
        assert!(w.starts_with("the expert cache holds 1024 MiB of its 4096 MiB on the GPU since "), "{w}");
        assert!(w.ends_with(" (the other experts are copied in from the computer's memory as they are asked for)"), "{w}");
        assert!(p.json().contains("\"expert_cache_bytes\":1073741824,\"expert_cache_planned_bytes\":4294967296,"), "{}", p.json());
        // (the KV cache made smaller after the places: both said, the KV cache first)
        p.resized(3 << 30, 6 << 30, 110.0);
        let w = p.words().unwrap();
        assert!(w.starts_with("the KV cache gave 3072 MiB of its 6144 MiB back to the GPU since ") && w.contains("; the expert cache holds 1024 MiB"), "{w}");
        p.places_resized(4 << 30, 4 << 30, 130.0);
        assert_eq!((p.expert_smaller_since, p.expert_whole_at), (None, Some(130.0)));
        assert!(
            p.words().unwrap().contains("; the expert cache was made smaller (down to 1024 MiB) and holds its 4096 MiB on the GPU again since "),
            "{:?}",
            p.words()
        );
        // (places as many as loaded and never fewer: nothing to say of them)
        let mut whole = Pressure::default();
        whole.places_resized(4 << 30, 4 << 30, 100.0);
        assert_eq!((whole.words(), whole.expert_whole_at), (None, None));
    }

    /// What other programs took is measured from the least they held since serving began, said once it passes the floor, and said as given back after.
    #[test]
    fn memory_taken_by_others_is_measured_from_the_least_they_held() {
        let mut p = Pressure::default();
        assert_eq!(p.words(), None);
        p.read(900 << 20, 10.0);
        p.read(800 << 20, 11.0);
        assert_eq!((p.base, p.taken, p.since), (Some(800 << 20), 0, None));
        p.read((800 << 20) + (100 << 20), 12.0);
        assert_eq!((p.taken, p.since), (100 << 20, None), "under the floor");
        p.read((800 << 20) + (3 << 30), 13.0);
        assert_eq!((p.taken, p.since, p.most), (3 << 30, Some(13.0), 3 << 30));
        assert!(p.words().unwrap().starts_with("GPU memory taken by another process: 3072 MiB since "), "{:?}", p.words());
        p.read(800 << 20, 20.0);
        assert_eq!((p.taken, p.since, p.last_seen), (0, None, Some(13.0)));
        assert!(p.words().unwrap().contains("given back"), "{:?}", p.words());
        (p.shorts, p.short_at, p.sent_back, p.ended) = (2, Some(14.0), 5, 1);
        assert!(
            p.words().unwrap().contains("2 steps found no GPU memory") && p.words().unwrap().contains("5 requests sent back to wait, 1 ended"),
            "{:?}",
            p.words()
        );
    }
}
