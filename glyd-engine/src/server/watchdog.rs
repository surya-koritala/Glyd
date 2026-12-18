//! The step watchdog (#588): a timer on the scheduler's rounds. A round (a step of the model, or an embedding run between rounds) that runs past the bound
//! means the engine is stuck: a kernel that does not return, a GPU that hangs, a lock never let go. `/health` still answers (the process is up), and nothing
//! else will again. So the watchdog says so (`/health_generate` 503 with how long the round has run, `/ready` 503 `stuck`, `/metrics`' `glyd_step_seconds`
//! against `glyd_watchdog_bound_seconds`), writes the crash record (`crash::fatal`, which `glyd doctor --report` includes), and ends the process with
//! `ui::STEP_HUNG` for its supervisor (`glyd service`, systemd, Kubernetes) to start it again. SGLang's watchdog (`--watchdog-timeout`, 300 s) ends a server
//! whose forward pass passes its bound; TensorRT-LLM has a hang detector on its step.
//!
//! The bound is `--watchdog-timeout SECS` (0: off), else the longer of 300 seconds and twenty times the predicted time of the longest pass one round may hold:
//! the context's tokens (a scheduler's round reads at most a prompt chunk, an embedding's round one input, and neither is longer than the context) at the
//! rate this model's prompts run here (`Context::prefill_rate`: the server's own passes once they have read 2,048 tokens, else the plan's kept runs on this
//! GPU, else an assumed 20 tokens a second). It is sized again at each look, as the server measures its rate (`bound_of`). So no request a healthy server
//! takes can make a round pass it: every round is bounded by a pass of the context, and the bound is twenty such passes. The timer runs only around the
//! scheduler's rounds, which begin after the load and the graphs its start captures: neither is timed. What the timer decides is a function of the times it
//! is given (`Watch::over`), so that the tests hold it to a made-up clock; the watcher thread gives it the process's.
//!
//! A model split over several GPUs in one process (`serve --split`, `dynamic::split`) runs each stage on a thread of its own: each stage's step is timed there
//! too (`Watch::stage`, a `StageTimer` a stage), against the same bound, so that the watchdog fires on whichever stage's step passes it and says which stage it
//! is (its GPU and its layers), and `/metrics` has each stage's step (`glyd_stage_step_seconds`). A stage's step is a part of a round, so a stage never passes
//! the bound before its round would; what the stage timers add is the stage named, in the words, the crash record and the figures. A stage's load is not timed
//! (its thread times only the commands it runs after it).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

/// The bound where neither the operator nor the plan says a longer one (SGLang's `watchdog_timeout`).
pub const FLOOR: Duration = Duration::from_secs(300);

/// How many times the predicted longest pass the bound is at least.
pub const TIMES: u32 = 20;

/// The prompt rate, tokens a second, the bound assumes where neither the server's own passes nor the plan's runs say one: a slow computer's, so that the bound
/// is long until the server knows better.
pub const ASSUMED_RATE: f64 = 20.0;

/// How long the deep probe's answer is kept (`Watch::kept`): probes that come within it are given it, not a token of their own.
pub const KEEP: Duration = Duration::from_secs(5);

/// The time since the process's first look at the clock, which the watchdog's times are.
pub fn now() -> Duration {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed()
}

/// A model's step timer, and the deep probe's last answer.
pub struct Watch {
    /// When the round in flight began, in milliseconds of `now` plus one; 0: none is in flight.
    began: AtomicU64,
    /// The bound in milliseconds; 0: off.
    bound: AtomicU64,
    /// The operator's bound in milliseconds (`--watchdog-timeout`; 0: off), or `u64::MAX` where none is given and the bound is sized (`resize`).
    fixed: AtomicU64,
    /// The tokens of the longest pass one round may hold (the context).
    pass: AtomicU64,
    /// The round passed the bound, and the watchdog fired (once).
    fired: AtomicBool,
    /// The longest round so far, in milliseconds.
    longest: AtomicU64,
    /// The deep probe's last answer and when it was made; the lock is held while a probe runs, so that probes that come meanwhile wait for its answer.
    probe: Mutex<Option<(Duration, Result<(), String>)>>,
    /// The stages of a model split over several GPUs, each one's step timer (`stage`); a stage that is let go drops out.
    stages: Mutex<Vec<Weak<StageTimer>>>,
}

/// One stage's step timer (`Watch::stage`): the stage's own thread begins and ends it around each command it runs.
pub struct StageTimer {
    /// The stage in words: `stage K of N (GPU D, layers A..B)`.
    pub label: String,
    /// Its number, its GPU and its layers, for `/metrics`.
    pub stage: usize,
    pub device: i32,
    pub layers: (usize, usize),
    /// When its step in flight began, in milliseconds of `now` plus one; 0: none is in flight.
    began: AtomicU64,
}

impl StageTimer {
    /// A step of the stage begins at `now`.
    pub fn begin(&self, now: Duration) {
        self.began.store(ms(now) + 1, Relaxed);
    }

    /// The step in flight ends.
    pub fn end(&self) {
        self.began.store(0, Relaxed);
    }

    /// How long the step in flight has run at `now`; None: none is in flight.
    pub fn running(&self, now: Duration) -> Option<Duration> {
        match self.began.load(Relaxed) {
            0 => None,
            b => Some(now.saturating_sub(Duration::from_millis(b - 1))),
        }
    }

    /// A step timed from now to the guard's end.
    pub fn step(&self) -> StageStep<'_> {
        self.begin(now());
        StageStep(self)
    }
}

/// A stage's step, timed until the guard goes.
pub struct StageStep<'a>(&'a StageTimer);

impl Drop for StageStep<'_> {
    fn drop(&mut self) {
        self.0.end();
    }
}

impl Default for Watch {
    fn default() -> Watch {
        Watch {
            began: AtomicU64::new(0),
            bound: AtomicU64::new(ms(FLOOR)),
            fixed: AtomicU64::new(u64::MAX),
            pass: AtomicU64::new(0),
            fired: AtomicBool::new(false),
            longest: AtomicU64::new(0),
            probe: Mutex::new(None),
            stages: Mutex::new(Vec::new()),
        }
    }
}

fn ms(d: Duration) -> u64 {
    d.as_millis().min(u64::MAX as u128 / 2) as u64
}

impl Watch {
    /// A bound of its own, whatever is sized (a test's).
    pub fn set_bound(&self, bound: Duration) {
        self.set_operator(Some(bound));
    }

    /// The operator's bound (`--watchdog-timeout`; zero: off), or None: the bound is sized (`resize`).
    pub fn set_operator(&self, bound: Option<Duration>) {
        self.fixed.store(bound.map_or(u64::MAX, ms), Relaxed);
        if let Some(b) = bound {
            self.bound.store(ms(b), Relaxed);
        }
    }

    /// The tokens of the longest pass one round may hold: the context.
    pub fn set_longest_pass(&self, tokens: usize) {
        self.pass.store(tokens as u64, Relaxed);
    }

    /// The bound sized again at the prompt rate `rate` (tokens a second; None: none known), where the operator gave none.
    pub fn resize(&self, rate: Option<f64>) {
        if self.fixed.load(Relaxed) == u64::MAX {
            self.bound.store(ms(bound_of(None, self.pass.load(Relaxed) as usize, rate)), Relaxed);
        }
    }

    /// The bound (zero: off).
    pub fn bound(&self) -> Duration {
        Duration::from_millis(self.bound.load(Relaxed))
    }

    /// A round begins at `now`.
    pub fn begin(&self, now: Duration) {
        self.began.store(ms(now) + 1, Relaxed);
    }

    /// The round in flight ends at `now`.
    pub fn end(&self, now: Duration) {
        if let Some(ran) = self.running(now) {
            self.longest.fetch_max(ms(ran), Relaxed);
        }
        self.began.store(0, Relaxed);
    }

    /// How long the round in flight has run at `now`; None: none is in flight.
    pub fn running(&self, now: Duration) -> Option<Duration> {
        match self.began.load(Relaxed) {
            0 => None,
            b => Some(now.saturating_sub(Duration::from_millis(b - 1))),
        }
    }

    /// How long the round in flight, or the step of a stage (`stage`), has run at `now`, the longest of them, where that is the bound or more (a bound of
    /// zero is off).
    pub fn over(&self, now: Duration) -> Option<Duration> {
        let bound = self.bound();
        let stage = self.stuck_stage(now).map(|(_, ran)| ran);
        self.running(now).max(stage).filter(|ran| !bound.is_zero() && *ran >= bound)
    }

    /// A stage's step timer, for stage `stage` of `of` on GPU `device` holding `layers` (`dynamic::split`): watched as long as the stage holds it.
    pub fn stage(&self, stage: usize, of: usize, device: i32, layers: (usize, usize)) -> Arc<StageTimer> {
        let label = format!("stage {} of {of} (GPU {device}, layers {}..{})", stage + 1, layers.0, layers.1);
        let t = Arc::new(StageTimer { label, stage, device, layers, began: AtomicU64::new(0) });
        let mut all = self.stages.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|w| w.strong_count() > 0);
        all.push(Arc::downgrade(&t));
        t
    }

    /// The stages watched now (those still held), in the order they were made.
    pub fn stages(&self) -> Vec<Arc<StageTimer>> {
        self.stages.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect()
    }

    /// The stage whose step in flight has run longest at `now`, and how long; None: no stage's step is in flight.
    pub fn stuck_stage(&self, now: Duration) -> Option<(String, Duration)> {
        self.stages().iter().filter_map(|t| Some((t.label.clone(), t.running(now)?))).max_by_key(|(_, ran)| *ran)
    }

    /// `over`, the first time only: the watchdog fires once.
    pub fn poll(&self, now: Duration) -> Option<Duration> {
        self.over(now).filter(|_| !self.fired.swap(true, Relaxed))
    }

    /// Whether the watchdog has fired: the server is ending, and is not ready.
    pub fn fired(&self) -> bool {
        self.fired.load(Relaxed)
    }

    /// The longest round so far.
    pub fn longest(&self) -> Duration {
        Duration::from_millis(self.longest.load(Relaxed))
    }

    /// A round timed from now to the guard's end.
    pub fn round(&self) -> Round<'_> {
        self.begin(now());
        Round(self)
    }

    /// The deep probe, run by `probe` unless an answer younger than `KEEP` is kept: then that answer. One probe runs at a time, and those that come while it
    /// runs are given its answer.
    pub fn probe_with(&self, now: &dyn Fn() -> Duration, probe: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        let mut kept = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, answer)) = kept.as_ref() {
            if now().saturating_sub(*at) < KEEP {
                return answer.clone();
            }
        }
        let answer = probe();
        *kept = Some((now(), answer.clone()));
        answer
    }
}

/// A round of the scheduler, timed until the guard goes.
pub struct Round<'a>(&'a Watch);

impl Drop for Round<'_> {
    fn drop(&mut self) {
        self.0.end(now());
    }
}

/// The bound: the operator's (`--watchdog-timeout`; zero, off), else the longer of `FLOOR` and `TIMES` the predicted time of the longest pass a round may
/// hold, `tokens` at `rate` tokens a second (None, or no rate that is one: `ASSUMED_RATE`).
pub fn bound_of(operator: Option<Duration>, tokens: usize, rate: Option<f64>) -> Duration {
    if let Some(d) = operator {
        return d;
    }
    let rate = rate.filter(|r| r.is_finite() && *r > 0.0).unwrap_or(ASSUMED_RATE);
    FLOOR.max(Duration::from_secs_f64(tokens.max(1) as f64 / rate) * TIMES)
}

/// How often the watcher looks at the round in flight: a quarter of the bound, between 10 ms and a second.
pub fn tick(bound: Duration) -> Duration {
    (bound / 4).clamp(Duration::from_millis(10), Duration::from_secs(1))
}

/// The tests' child process: the watchdog ends it as it ends a server (else a test's watchdog says what it did in `FIRED`).
#[cfg(test)]
pub(crate) const CHILD: &str = "GLYD_WATCHDOG_CHILD";

/// What the watchdogs of the tests' servers did in place of ending the process.
#[cfg(test)]
pub(crate) static FIRED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A thread that watches the rounds of the model of `rt` for as long as `alive` is set, and fires where one runs past the bound.
pub fn watch(rt: Arc<crate::runtime::context::Context>, alive: Arc<AtomicBool>) {
    let _ = std::thread::Builder::new().name("glyd-watchdog".into()).spawn(move || {
        while alive.load(Relaxed) {
            std::thread::sleep(tick(rt.watch.bound()));
            // (sized again as the server measures the rate its prompts run at)
            rt.watch.resize(rt.prefill_rate());
            if let Some(ran) = rt.watch.poll(now()) {
                fire(&rt, ran);
            }
        }
    });
}

/// Seconds as words: whole above 10, else to a tenth.
fn secs(d: Duration) -> String {
    if d >= Duration::from_secs(10) {
        format!("{:.0} s", d.as_secs_f64())
    } else {
        format!("{:.1} s", d.as_secs_f64())
    }
}

/// The words a round that has run `ran` is said in, against the bound.
pub fn stuck_words(ran: Duration, bound: Duration) -> String {
    if bound.is_zero() {
        format!("a step of the scheduler has run {} (the step watchdog is off: --watchdog-timeout 0): the engine may be stuck", secs(ran))
    } else if ran >= bound {
        format!("a step of the scheduler has run {}, past the step watchdog's bound of {} (--watchdog-timeout): the engine is stuck", secs(ran), secs(bound))
    } else {
        format!(
            "a step of the scheduler has run {}, toward the step watchdog's bound of {} (--watchdog-timeout): the engine may be stuck",
            secs(ran),
            secs(bound)
        )
    }
}

/// The watchdog's words with the stage whose step has run longest named, where the model is split over several GPUs (`Watch::stuck_stage`).
pub fn with_stage(words: String, stage: Option<(String, Duration)>) -> String {
    match stage {
        Some((label, ran)) => format!("{words}; {label} has run its step {} and has not ended it", secs(ran)),
        None => words,
    }
}

/// A round has run past the bound: the server says so, writes the crash record, and ends with `ui::STEP_HUNG` for its supervisor to start it again (`/ready`
/// says `stuck` from the moment the watchdog fired; the answers in flight get half a second).
fn fire(rt: &crate::runtime::context::Context, ran: Duration) {
    let what = with_stage(stuck_words(ran, rt.watch.bound()), rt.watch.stuck_stage(now()));
    eprintln!("glyd: {what}; the server ends (exit {}) for its supervisor to start it again", crate::ui::STEP_HUNG);
    rt.fail(&what);
    // (the crash record, where the command started one: src/crash.rs; `glyd doctor --report` includes it)
    crate::crash::fatal(&what);
    #[cfg(test)]
    if std::env::var_os(CHILD).is_none() {
        FIRED.lock().unwrap_or_else(|e| e.into_inner()).push(what);
        return;
    }
    std::thread::sleep(Duration::from_millis(500));
    std::process::exit(crate::ui::STEP_HUNG);
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: fn(u64) -> Duration = Duration::from_secs;

    /// The timer, on a made-up clock: a round that runs to the bound is over it, one that ends before is not, the next round's time is its own, the watchdog
    /// fires once, and a bound of zero is off.
    #[test]
    fn a_round_past_the_bound_fires_once_and_one_that_ends_does_not() {
        let w = Watch::default();
        assert_eq!(w.bound(), FLOOR);
        w.set_bound(S(10));
        assert_eq!((w.running(S(5)), w.poll(S(5))), (None, None), "no round in flight");
        w.begin(S(100));
        assert_eq!(w.running(S(103)), Some(S(3)));
        assert_eq!(w.poll(S(109)), None);
        w.end(S(109));
        assert_eq!((w.longest(), w.poll(S(200))), (S(9), None), "a round that ended is not timed");
        w.begin(S(200));
        assert_eq!(w.over(S(209)), None);
        assert_eq!(w.poll(S(210)), Some(S(10)), "at the bound");
        assert!(w.fired());
        assert_eq!(w.poll(S(260)), None, "once");
        assert_eq!(w.over(S(260)), Some(S(60)));
        w.end(S(261));
        assert_eq!(w.longest(), S(61));
        let off = Watch::default();
        off.set_bound(Duration::ZERO);
        off.begin(S(0));
        assert_eq!((off.over(S(100_000)), off.poll(S(100_000)), off.fired()), (None, None, false));
        // (a round begun at the clock's first millisecond is in flight)
        let w = Watch::default();
        w.begin(Duration::ZERO);
        assert_eq!(w.running(Duration::from_millis(7)), Some(Duration::from_millis(7)));
    }

    /// The bound: the operator's where given (zero off), else 300 s, or twenty times the predicted longest pass (the context at the prompt rate) where that
    /// is longer; where no rate is known, an assumed slow one. The watch sizes it again as the rate is learnt, and keeps the operator's.
    #[test]
    fn the_bound_is_the_operators_or_sized_from_the_longest_pass() {
        assert_eq!(bound_of(Some(S(30)), 2048, Some(100.0)), S(30));
        assert_eq!(bound_of(Some(Duration::ZERO), 2048, Some(100.0)), Duration::ZERO);
        // (2,048 tokens at 4,000 a second: half a second a pass, the floor the longer)
        assert_eq!(bound_of(None, 2048, Some(4000.0)), FLOOR);
        // (a context of 131,072 tokens at 4,000 a second: 33 s a pass, 655 s)
        assert_eq!(bound_of(None, 131_072, Some(4000.0)).as_secs(), 655);
        // (no rate known: 20 a second assumed; 2,048 tokens, 102 s a pass, 2,048 s)
        assert_eq!(bound_of(None, 2048, None).as_secs(), 2048);
        assert_eq!(bound_of(None, 2048, Some(0.0)), bound_of(None, 2048, None));
        assert_eq!(bound_of(None, 2048, Some(f64::NAN)), bound_of(None, 2048, None));
        let w = Watch::default();
        w.set_longest_pass(8192);
        w.resize(None);
        assert_eq!(w.bound().as_secs(), 8192);
        w.resize(Some(8192.0));
        assert_eq!(w.bound(), FLOOR, "sized again as the rate is learnt");
        w.set_operator(Some(S(45)));
        w.resize(Some(1.0));
        assert_eq!(w.bound(), S(45), "the operator's is kept");
        w.set_operator(None);
        w.resize(Some(1.0));
        assert_eq!(w.bound().as_secs(), 8192 * 20);
        assert_eq!((tick(FLOOR), tick(Duration::from_millis(200)), tick(Duration::ZERO)), (S(1), Duration::from_millis(50), Duration::from_millis(10)));
        assert!(stuck_words(S(312), FLOOR).starts_with("a step of the scheduler has run 312 s, past the step watchdog's bound of 300 s"));
        assert!(stuck_words(Duration::from_millis(250), Duration::from_millis(200)).contains("run 0.2 s, past the step watchdog's bound of 0.2 s"));
        assert!(stuck_words(S(25), FLOOR).contains("toward the step watchdog's bound of 300 s"));
    }

    /// A request and its answer, read to its end: (the status, the body).
    fn ask(addr: std::net::SocketAddr, path: &str) -> (u16, String) {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(S(30))).unwrap();
        c.write_all(format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        let (head, body) = out.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), body.to_string())
    }

    /// A step made to hang on the made-up model (a decode step of 3 s against a bound of 0.2 s): the watchdog fires within the bound and a tick, long before
    /// the step ends, and the server says so (`/ready` 503 `stuck`, `/health_generate` 503 with how long the step ran, `/metrics`' figures) while `/health`
    /// still answers. (In a test's server the watchdog says what it did in `FIRED`; a server's process ends: the next test.)
    #[test]
    fn a_hung_step_fires_the_watchdog_and_the_server_says_so() {
        use crate::server::tests::{call, serve_fake_in, Fake};
        let rt = crate::runtime::context::Context::new();
        rt.watch.set_bound(Duration::from_millis(200));
        let mut f = Fake::new(64, 32);
        f.decode_delay = S(3);
        let addr = serve_fake_in(f, None, 1, false, None, &[], rt.clone());
        assert_eq!(ask(addr, "/ready").0, 200);
        let began = Instant::now();
        std::thread::spawn(move || call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2}"#));
        // (fired, and done with what it does: the record and the failure said, where a server's process then ends)
        let done = || FIRED.lock().unwrap().iter().any(|w| w.contains("past the step watchdog's bound of 0.2 s"));
        while !(rt.watch.fired() && done()) {
            assert!(began.elapsed() < S(20), "the watchdog did not fire");
            std::thread::sleep(Duration::from_millis(5));
        }
        let after = began.elapsed();
        assert!(after < S(3), "fired within the bound and a tick, before the step's end: {after:?}");
        assert_eq!(ask(addr, "/ready"), (503, "{\"status\":\"stuck\"}".to_string()));
        assert_eq!(ask(addr, "/health").0, 200, "the process is up");
        let (code, why) = ask(addr, "/health_generate");
        assert!(code == 503 && why.contains("the engine has failed: a step of the scheduler has run"), "{code} {why}");
        let metrics = ask(addr, "/metrics").1;
        assert!(metrics.contains("glyd_watchdog_bound_seconds 0.2\n"), "{metrics}");
        let step: f64 = metrics.lines().find_map(|l| l.strip_prefix("glyd_step_seconds ")).unwrap().parse().unwrap();
        assert!(step >= 0.2, "the round in flight has run past the bound: {step}");
    }

    /// Several GPUs (#588): each stage's step is watched, on a made-up clock. A stage whose step runs to the bound fires the watchdog though no round is
    /// timed, the stage that has run longest is the one named, a stage's step that ends is not timed, and a stage let go drops out.
    #[test]
    fn each_stages_step_is_watched_and_the_stuck_one_named() {
        let w = Watch::default();
        w.set_bound(S(10));
        let (a, b) = (w.stage(0, 2, 0, (0, 12)), w.stage(1, 2, 1, (12, 24)));
        assert_eq!(b.label, "stage 2 of 2 (GPU 1, layers 12..24)");
        assert_eq!((w.over(S(50)), w.stuck_stage(S(50))), (None, None), "no step in flight");
        a.begin(S(100));
        a.end();
        b.begin(S(101));
        assert_eq!(w.over(S(110)), None);
        assert_eq!(w.stuck_stage(S(110)), Some((b.label.clone(), S(9))));
        assert_eq!(w.poll(S(111)), Some(S(10)), "the stage's step at the bound fires, with no round in flight");
        assert!(w.fired());
        // (with a round in flight too: the longest is the one that counts, and the stage that has run longest is named)
        let w = Watch::default();
        w.set_bound(S(10));
        let (a, b) = (w.stage(0, 2, 0, (0, 12)), w.stage(1, 2, 1, (12, 24)));
        w.begin(S(200));
        a.begin(S(201));
        b.begin(S(203));
        assert_eq!(w.over(S(210)), Some(S(10)));
        let named = with_stage(stuck_words(S(10), w.bound()), w.stuck_stage(S(210)));
        assert!(named.ends_with("; stage 1 of 2 (GPU 0, layers 0..12) has run its step 9.0 s and has not ended it"), "{named}");
        assert_eq!(w.stages().len(), 2);
        drop(a);
        assert_eq!(w.stages().len(), 1, "a stage let go is not watched");
        assert_eq!(w.stuck_stage(S(210)).map(|x| x.0), Some(b.label.clone()));
        // (a step timed by its guard)
        b.end();
        {
            let _step = b.step();
            assert!(b.running(now()).is_some());
        }
        assert_eq!(b.running(now()), None);
    }

    /// Several GPUs on the made-up model (#588): a model of two stages, the second's part of a decode step made to hang (3 s against a bound of 0.2 s). The
    /// watchdog fires within the bound and a tick, and its words name the second stage, its GPU and its layers; `/metrics` has each stage's step in flight.
    #[test]
    fn a_hung_stage_fires_the_watchdog_and_is_named() {
        use crate::server::tests::{call, serve_fake_in, Fake};
        let rt = crate::runtime::context::Context::new();
        rt.watch.set_bound(Duration::from_millis(200));
        let mut f = Fake::new(64, 32);
        // (held here too: the made-up engine that holds them may be let go once the watchdog has failed it, and a stage let go is no longer watched)
        let held = [rt.watch.stage(0, 2, 0, (0, 12)), rt.watch.stage(1, 2, 1, (12, 24))];
        f.stages = vec![(held[0].clone(), Duration::from_millis(1)), (held[1].clone(), S(3))];
        let addr = serve_fake_in(f, None, 1, false, None, &[], rt.clone());
        let began = Instant::now();
        std::thread::spawn(move || call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2}"#));
        let named = || FIRED.lock().unwrap().iter().any(|w| w.contains("; stage 2 of 2 (GPU 1, layers 12..24) has run its step"));
        while !(rt.watch.fired() && named()) {
            assert!(began.elapsed() < S(20), "the watchdog did not fire, or did not name the stage: {:?}", FIRED.lock().unwrap());
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(began.elapsed() < S(3), "fired before the stage's step ended: {:?}", began.elapsed());
        let metrics = ask(addr, "/metrics").1;
        let stage = |k: &str| -> f64 {
            let at = format!("glyd_stage_step_seconds{{stage=\"{k}\"");
            metrics.lines().find(|l| l.starts_with(&at)).and_then(|l| l.rsplit(' ').next()).unwrap_or_else(|| panic!("{metrics}")).parse().unwrap()
        };
        assert!(metrics.contains(r#"glyd_stage_step_seconds{stage="1",device="1",layers="12..24"}"#), "{metrics}");
        // (the second stage's step in flight, the first's ended; the round, begun before the second stage's step, is what reached the bound first)
        assert!(stage("1") > 0.0 && stage("0") == 0.0, "{metrics}");
    }

    /// The process ends: a child (this test binary again) serves the made-up model with a step made to hang (30 s) against a bound of 0.3 s. The watchdog ends
    /// it with its own exit status within seconds, not at the step's end, and leaves the crash record (`glyd doctor --report`'s) that says why.
    #[test]
    fn a_hung_step_ends_the_process_with_its_own_status_and_a_record() {
        // (a directory of the test's own: a random name, made new and this account's alone)
        let root = std::env::temp_dir().join(format!("glyd-watchdog-child-{}", crate::service::random_hex(16)));
        std::fs::create_dir(&root).unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&root, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        std::fs::create_dir(root.join("u")).unwrap();
        let began = Instant::now();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "server::watchdog::tests::child_with_a_hung_step", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .env("GLYD_CRASH_TEST", "1")
            .env("HOME", root.join("u"))
            .env("USERPROFILE", root.join("u"))
            .env("XDG_STATE_HOME", root.join("state"))
            .env_remove("GLYD_NO_CRASH_RECORD")
            .output()
            .unwrap();
        let took = began.elapsed();
        let said = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(crate::ui::STEP_HUNG), "{said}");
        assert!(took < S(20), "ended by the watchdog, not at the step's end: {took:?}");
        assert!(said.contains("past the step watchdog's bound of 0.3 s"), "{said}");
        let (_, record) = crate::crash::latest_in(&root.join("state").join("glyd").join("crashes")).unwrap_or_else(|| panic!("no record: {said}"));
        assert!(record.contains("step watchdog") && record.contains("  command       serve\n"), "{record}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The child of the test above (nothing where it is not that child).
    #[test]
    fn child_with_a_hung_step() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        crate::crash::install(&crate::args::Args::from(["serve", "made-up-model"].map(String::from)));
        let rt = crate::runtime::context::Context::new();
        rt.watch.set_bound(Duration::from_millis(300));
        let mut f = crate::server::tests::Fake::new(64, 32);
        f.decode_delay = S(30);
        let addr = crate::server::tests::serve_fake_in(f, None, 1, false, None, &[], rt);
        // (the request's decode step hangs: the watchdog ends the process while this waits)
        let _ = crate::server::tests::call(addr, "/v1/completions", r#"{"prompt":"hi","max_tokens":2}"#);
        panic!("the watchdog did not end the process");
    }

    /// The deep probe's answer is kept for `KEEP`: a probe within it is given the answer, one after it runs again; a failure is kept the same way.
    #[test]
    fn the_deep_probes_answer_is_kept_for_a_few_seconds() {
        let w = Watch::default();
        let clock = std::cell::Cell::new(S(100));
        let runs = std::cell::Cell::new(0);
        let probe = |answer: Result<(), String>| {
            runs.set(runs.get() + 1);
            answer
        };
        let now = || clock.get();
        assert_eq!(w.probe_with(&now, || probe(Ok(()))), Ok(()));
        clock.set(S(104));
        assert_eq!(w.probe_with(&now, || probe(Err("no".into()))), Ok(()), "kept");
        assert_eq!(runs.get(), 1);
        clock.set(S(105));
        assert_eq!(w.probe_with(&now, || probe(Err("no step".into()))), Err("no step".into()), "run again after KEEP");
        clock.set(S(106));
        assert_eq!(w.probe_with(&now, || probe(Ok(()))), Err("no step".into()), "a failure is kept too");
        assert_eq!(runs.get(), 2);
    }
}
