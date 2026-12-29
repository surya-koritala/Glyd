//! `glyd render`: this server with its engines in other processes. The routes, the bounds, the chat template, the tokenizer and the readers of the replies are the
//! ones `glyd serve` runs, in this process, which loads no model and no GPU library; what differs is where a sequence goes. `work` stands in the scheduler's
//! place, takes the same jobs, runs the same handlers, and sends each `Submit` to an engine (`tokens::Ask`), whose events it hands to the request as the
//! scheduler would.
//!
//! An engine is a `glyd serve --engine-api` of the same release with the same tokens: any other is refused by name, never tried. Its key is the front's own
//! (`GLYD_ENGINE_KEY`); no key a client sent leaves this process. A request an engine did not begin (it is not reached, or full) goes to the next; one whose
//! engine is lost after its first token ends with an error that says to try again.

use super::tokens::{self, Ask, Hello, How, Said};
use super::*;
use crate::ffi::Kind;
use crate::sched::Finish;
use crate::ui::Refusal;
use std::io::{BufRead, BufReader};
use std::sync::atomic::AtomicUsize;
use std::sync::Mutex;
use std::time::Instant;

/// The environment's name of the key the engines are asked with.
pub const KEY: &str = "GLYD_ENGINE_KEY";
/// The engines a front may have.
const MOST_ENGINES: usize = 64;
/// The sequences that run or wait at once; one more is refused as busy.
const MOST: usize = 1024;
/// The bytes one line of an engine's answer may be, and an answer that is no stream.
const MOST_LINE: u64 = 1 << 20;
const MOST_SAID: u64 = 64 << 10;
/// How often each engine is asked what it is.
const EVERY: Duration = Duration::from_secs(2);
/// How long a connection may take, and how long an engine that streams may say nothing (it says a line every `tokens::BEAT`).
const CONNECT: Duration = Duration::from_secs(5);
const SILENT: Duration = Duration::from_secs(20);

/// What an engine is to this front now.
#[derive(Clone, Debug)]
enum State {
    Up(Hello),
    /// Not reached, or not ready: asked again.
    Away(String),
    /// Reached, and not one this front may use.
    Refused(String),
}

impl State {
    fn why(&self) -> Option<&str> {
        match self {
            State::Up(_) => None,
            State::Away(w) | State::Refused(w) => Some(w),
        }
    }
}

struct Engine {
    url: String,
    agent: ureq::Agent,
    state: Mutex<State>,
    /// The sequences it runs for this front.
    running: AtomicUsize,
}

/// What an engine must be for this front: its tokens this front's, its context no shorter than what this front takes.
#[derive(Clone, Debug)]
struct Want {
    vocab: usize,
    tokens: String,
    window: usize,
}

/// The engines of `glyd render`, as they are found at the start (`Engines::of`, `meet`, `settle`).
pub struct Engines {
    all: Vec<Engine>,
    key: Option<String>,
}

/// The engines a front that serves sends its sequences to, as the model's context holds it (`Context::render`).
pub struct Front {
    engines: Engines,
    want: Want,
    /// The tokens a reply ends at by this front's reading of the model's files.
    ends: Vec<u32>,
    /// The priorities the metrics have named (`ops::Admission::label_of`).
    labels: Mutex<Vec<i32>>,
}

/// An engine's description as this release reads it. Err: why the two do not pair, both versions named.
fn pair(said: &[u8]) -> std::result::Result<Hello, String> {
    let v: serde_json::Value = serde_json::from_slice(said).map_err(|_| "it does not say what it is as an engine of glyd render does".to_string())?;
    let field = |k: &str| v.get(k).and_then(serde_json::Value::as_str).unwrap_or("none").chars().take(64).collect::<String>();
    let (contract, version, own) = (field("contract"), field("version"), env!("CARGO_PKG_VERSION"));
    if contract != tokens::CONTRACT || version != own {
        return Err(format!(
            "it is glyd {version} ({contract}) and this is glyd {own} ({}): glyd render and its engines must be one release",
            tokens::CONTRACT
        ));
    }
    let h: Hello = serde_json::from_value(v).map_err(|e| format!("what it says of itself does not read: {e}"))?;
    match h.writes {
        true => Ok(h),
        false => Err("its model is an embedding model, which writes no text".into()),
    }
}

impl Want {
    fn fits(&self, h: &Hello) -> std::result::Result<(), String> {
        if h.vocab != self.vocab || h.tokens != self.tokens {
            return Err("its model's tokens are not those of the tokenizer here: both must be of one model".into());
        }
        if h.context < self.window {
            return Err(format!("its context holds {} tokens, where this front takes {}", h.context, self.window));
        }
        Ok(())
    }
}

/// An engine's place in the count of what it runs, given back however the sequence ends.
struct Place<'a>(&'a AtomicUsize);

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Engine {
    fn new(url: &str) -> std::result::Result<Engine, String> {
        // (no connection is kept for a next request: each sequence has one, closed to end it)
        let tune = |b: crate::net::Builder| {
            b.http_status_as_error(false)
                .max_redirects(0)
                .max_idle_connections(0)
                .timeout_connect(Some(CONNECT))
                .timeout_per_read(Some(SILENT))
                .timeout_per_write(Some(SILENT))
        };
        let agent = if url.starts_with("https://") {
            let client = crate::net::Client::new(tune);
            let via = client.route(url)?;
            client.agent(via.as_ref())
        } else {
            crate::net::agent(tune(crate::net::direct()))
        };
        Ok(Engine { url: url.to_string(), agent, state: Mutex::new(State::Away("not asked yet".into())), running: AtomicUsize::new(0) })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Asks the engine what it is.
    fn ask(&self, key: Option<&str>) -> State {
        let url = format!("{}{}", self.url, tokens::HELLO);
        let mut get = self.agent.get(&url).config().timeout_global(Some(CONNECT)).build();
        if let Some(k) = key {
            get = get.header("Authorization", format!("Bearer {k}"));
        }
        let mut r = match get.call() {
            Ok(r) => r,
            Err(e) => return State::Away(format!("not reached: {}", crate::net::why(&e, &url, None))),
        };
        let status = r.status().as_u16();
        let body = match r.body_mut().with_config().limit(MOST_LINE).read_to_vec() {
            Ok(b) => b,
            Err(e) => return State::Away(format!("not reached: {e}")),
        };
        match status {
            200 => pair(&body).map_or_else(State::Refused, State::Up),
            401 => State::Refused(format!("it refuses this front's key: give its own in {KEY}")),
            404 => State::Refused("it does not answer glyd render: start it with glyd serve MODEL --engine-api".into()),
            s => State::Away(format!("not ready: {s} {}", words_of(&body))),
        }
    }

    /// What the engine is now, kept, and said where it changed.
    fn look(&self, key: Option<&str>, want: Option<&Want>) {
        let now = match (self.ask(key), want) {
            (State::Up(h), Some(w)) => match w.fits(&h) {
                Ok(()) => State::Up(h),
                Err(why) => State::Refused(why),
            },
            (s, _) => s,
        };
        self.becomes(now);
    }

    fn becomes(&self, now: State) {
        let mut held = self.state();
        let changed = held.why() != now.why();
        if changed {
            match now.why() {
                None => eprintln!("glyd render: engine {}: in use", self.url),
                Some(w) => eprintln!("glyd render: engine {}: {w}", self.url),
            }
        }
        *held = now;
    }
}

/// The sentence of an error's body, else its first characters.
fn words_of(body: &[u8]) -> String {
    let said = serde_json::from_slice::<serde_json::Value>(body).ok().and_then(|v| Some(v.get("error")?.get("message")?.as_str()?.to_string()));
    said.unwrap_or_else(|| String::from_utf8_lossy(body).into_owned()).chars().take(2000).collect()
}

/// Whether the address of an engine is of this computer.
fn at_home(url: &str) -> bool {
    crate::net::parts(url).is_some_and(|(_, host, _)| is_loopback_addr(&host))
}

impl Engines {
    /// The engines of `--engine`'s `list`, asked with `key`. Nothing is asked yet.
    pub fn of(list: &str, key: Option<String>) -> std::result::Result<Engines, Refusal> {
        let fix = "Give each engine's address: --engine http://HOST:PORT,http://HOST:PORT (a glyd serve started with --engine-api)";
        let mut all: Vec<Engine> = Vec::new();
        for url in list.split(',').map(|u| u.trim().trim_end_matches('/')).filter(|u| !u.is_empty()) {
            if !crate::broker::is_address(url) {
                return Err(Refusal::new(format!("--engine {}: not the address of a server", crate::net::shown(url)), fix));
            }
            if all.iter().any(|e| e.url == url) {
                return Err(Refusal::new(format!("--engine names {url} twice"), fix));
            }
            all.push(Engine::new(url).map_err(|why| Refusal::new(format!("--engine {url}: {why}"), fix))?);
        }
        if all.is_empty() || all.len() > MOST_ENGINES {
            return Err(Refusal::new(format!("--engine names {} engines, where 1 to {MOST_ENGINES} are taken", all.len()), fix));
        }
        if key.as_ref().is_some_and(|k| !k.bytes().all(|b| b.is_ascii_graphic())) {
            return Err(Refusal::new(format!("{KEY} holds a character no key has (a space, a line's end)"), format!("{KEY}=KEY glyd render --engine URL")));
        }
        Ok(Engines { all, key })
    }

    /// The engines on other computers that are asked in plain HTTP.
    pub fn in_the_clear(&self) -> Vec<&str> {
        self.all.iter().map(|e| e.url.as_str()).filter(|u| u.starts_with("http://") && !at_home(u)).collect()
    }

    /// The first engine that answers and may be paired with, waited for: its model's repo and commit where it knows them, and the width of its tokens. Err:
    /// one that answered and may not be.
    pub fn meet(&self) -> std::result::Result<(Option<(String, Option<String>)>, usize), Refusal> {
        loop {
            std::thread::scope(|s| self.all.iter().for_each(|e| drop(s.spawn(|| e.look(self.key.as_deref(), None)))));
            self.refused()?;
            for e in &self.all {
                if let State::Up(h) = &*e.state() {
                    return Ok((h.repo.clone().map(|r| (r, h.revision.clone())), h.vocab));
                }
            }
            std::thread::sleep(EVERY);
        }
    }

    fn refused(&self) -> std::result::Result<(), Refusal> {
        for e in &self.all {
            if let State::Refused(why) = &*e.state() {
                return Err(Refusal::new(format!("engine {}: {why}", e.url), "Start the engine as glyd render needs it, or leave it out of --engine"));
            }
        }
        Ok(())
    }

    /// The front of these engines for the tokenizer whose digest over `vocab` tokens is `tokens`: its context is the shortest of the engines reached now
    /// (one that comes later must hold as much). Err: an engine reached that does not fit.
    pub fn settle(self, vocab: usize, tokens: String, ends: Vec<u32>) -> std::result::Result<Front, Refusal> {
        let mut want = Want { vocab, tokens, window: 0 };
        for e in &self.all {
            let now = match &*e.state() {
                State::Up(h) => match want.fits(h) {
                    Ok(()) => {
                        want.window = if want.window == 0 { h.context } else { want.window.min(h.context) };
                        continue;
                    }
                    Err(why) => State::Refused(why),
                },
                _ => continue,
            };
            e.becomes(now);
        }
        self.refused()?;
        Ok(Front { engines: self, want, ends, labels: Mutex::default() })
    }
}

/// Why an engine did not run a sequence to its end.
enum Fault {
    /// It ran nothing that was heard of: another engine may.
    Next(u16, String),
    /// What the request is told.
    Last(u16, String),
}

impl Front {
    /// The context a request has here.
    pub fn window(&self) -> usize {
        self.want.window
    }

    /// The engines, and the sequences those reached run at once.
    pub fn engines(&self) -> (usize, usize) {
        let at_once = self.engines.all.iter().map(|e| if let State::Up(h) = &*e.state() { h.concurrency } else { 0 }).sum();
        (self.engines.all.len(), at_once)
    }

    /// Whether any engine is reached: what `/ready` answers.
    pub(crate) fn ready(&self) -> bool {
        self.up().contains(&true)
    }

    /// Each engine in the order of `--engine`: whether it is reached and in use.
    pub(crate) fn up(&self) -> Vec<bool> {
        self.engines.all.iter().map(|e| matches!(*e.state(), State::Up(_))).collect()
    }

    /// The engine in use that runs the fewest of this front's sequences, those of `tried` left out, and the sequence's place there.
    fn pick(&self, tried: &[usize]) -> Option<(usize, Place<'_>)> {
        let all = &self.engines.all;
        let up = (0..all.len()).filter(|i| !tried.contains(i) && matches!(*all[*i].state(), State::Up(_)));
        let i = up.min_by_key(|&i| all[i].running.load(Ordering::Relaxed))?;
        all[i].running.fetch_add(1, Ordering::Relaxed);
        Some((i, Place(&all[i].running)))
    }

    /// Asks each engine what it is every few seconds, on a thread of its own, while `alive`.
    fn watch(rt: &Arc<crate::runtime::context::Context>, alive: &Arc<AtomicBool>) {
        for i in 0..rt.render.get().map_or(0, |f| f.engines.all.len()) {
            let (rt, alive) = (rt.clone(), alive.clone());
            let look = move || {
                while alive.load(Ordering::Relaxed) {
                    if let Some(f) = rt.render.get() {
                        f.engines.all[i].look(f.engines.key.as_deref(), Some(&f.want));
                    }
                    std::thread::sleep(EVERY);
                }
            };
            if let Err(e) = std::thread::Builder::new().name("glyd-engine-watch".into()).spawn(look) {
                eprintln!("glyd render: the thread that watches engine {}: {e}", i + 1);
            }
        }
    }
}

const NOT_HERE: &str = "glyd render does not do this: ask the engine itself";

/// The loop in the scheduler's place: until `Job::Stop`, or every sender is gone. `Context::render` is set before it. Each sequence has a thread of its own.
pub fn work(shared: Arc<Shared>, rx: &Receiver<Job>, tx: &Sender<Job>) {
    describe(&shared);
    shared.tok.set_most(max_tokenize(&shared));
    struct Alive(Arc<AtomicBool>);
    impl Drop for Alive {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Relaxed);
        }
    }
    let alive = Alive(Arc::new(AtomicBool::new(true)));
    Front::watch(&shared.rt, &alive.0);
    let running = Arc::new(AtomicUsize::new(0));
    while let Ok(job) = rx.recv() {
        match job {
            Job::Http { .. } | Job::Messages { .. } | Job::Api { .. } | Job::Term { .. } => detach(job, &shared, tx),
            Job::Seq(sub) => begin(&shared, sub, &running),
            Job::Stop => return,
            job => afar::refuse(job, NOT_HERE),
        }
    }
}

/// One sequence more, on a thread of its own, or refused.
fn begin(sh: &Arc<Shared>, sub: Submit, running: &Arc<AtomicUsize>) {
    let out = sub.out.clone();
    let busy = |why: &str| {
        sh.rt.figures.refused_for(503, "queued");
        let _ = out.send(Ev::End(Err(Error::of(Kind::Refused(503), why))));
    };
    if running.fetch_add(1, Ordering::Relaxed) >= MOST {
        running.fetch_sub(1, Ordering::Relaxed);
        return busy("the server runs as many replies as it takes: try again");
    }
    let (shared, held) = (sh.clone(), running.clone());
    let run = move || {
        let _place = Place(&held);
        if let Some(front) = shared.rt.render.get() {
            Reading::new(&shared.rt, sub).reply(front);
        }
    };
    if std::thread::Builder::new().name("glyd-render".into()).spawn(run).is_err() {
        // (the closure, and the place in it, was dropped unrun)
        running.fetch_sub(1, Ordering::Relaxed);
        busy("the server cannot start another thread for this request: try again");
    }
}

/// What a sequence costs its key, as the scheduler charges one of its own (`sched::Sched::let_in`): its prompt's tokens not found in the cache as it is let in, and each
/// token made. Dropped, it settles: a sequence an engine took that ended before it was said what the cache held of it is charged its whole prompt. Once,
/// however many engines were tried.
struct Bill<'a> {
    rt: &'a crate::runtime::context::Context,
    front: &'a Front,
    priority: i32,
    key: u64,
    prompt: usize,
    /// An engine answered that it took the sequence, and has not said that it refused it after.
    taken: bool,
    settled: bool,
}

impl<'a> Bill<'a> {
    fn of(rt: &'a crate::runtime::context::Context, front: &'a Front, sub: &Submit) -> Bill<'a> {
        Bill { rt, front, priority: sub.priority, key: sub.key, prompt: sub.prompt.len(), taken: false, settled: false }
    }

    /// The sequence runs at an engine, `cached` of its prompt's tokens found in the cache there: counted by its class and its prompt charged, the first time.
    fn let_in(&mut self, cached: usize) {
        if !std::mem::replace(&mut self.settled, true) {
            let (p, k) = self.labels();
            self.rt.figures.admitted(&p, &k);
            self.charge(&k, self.prompt.saturating_sub(cached) as u64);
        }
    }

    /// A token was made (an engine that has not said what it found: the whole prompt first).
    fn token(&mut self) {
        self.let_in(0);
        self.charge(&self.labels().1, 1);
    }

    fn labels(&self) -> (String, String) {
        self.rt.admission().label_of(self.priority, self.key, &mut self.front.labels.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// `tokens` served to the request's key, of label `label`: its minute's (`ops::KeyRule::tokens_per_minute`) and the metrics'.
    fn charge(&self, label: &str, tokens: u64) {
        if self.rt.admission().keys.is_some() {
            self.rt.figures.charged(label, tokens);
            self.rt.key_limits.spend(self.key, tokens, Instant::now());
        }
    }
}

impl Drop for Bill<'_> {
    fn drop(&mut self) {
        if self.taken {
            self.let_in(0);
        }
    }
}

/// One sequence as an engine runs it.
struct Reading<'a> {
    rt: &'a crate::runtime::context::Context,
    sub: Submit,
    /// The request's tokens of thinking are counted here, as the scheduler counts them for a reply of its own.
    think: Option<crate::sched::Think>,
    began: Instant,
    last: Option<Instant>,
    clock: crate::otel::Clock,
    made: usize,
    /// An event of it was given to the request.
    heard: bool,
}

impl<'a> Reading<'a> {
    fn new(rt: &'a crate::runtime::context::Context, sub: Submit) -> Reading<'a> {
        let p = &sub.reply.params;
        let mut think = p.thinking.as_ref().filter(|t| !t.open.is_empty() && !t.close.is_empty()).map(crate::sched::Think::new);
        if let Some(t) = think.as_mut() {
            p.resume.iter().for_each(|&m| t.saw(m));
        }
        let clock = crate::otel::Clock::new(sub.prompt.len()).under(crate::otel::adopted(&sub.abort));
        Reading { rt, think, began: Instant::now(), last: None, clock, made: 0, heard: false, sub }
    }

    fn gone(&self) -> bool {
        self.sub.abort.load(Ordering::Relaxed)
    }

    /// The sequence from its first engine to its end, which the request is told.
    fn reply(mut self, front: &Front) {
        let end = self.runs(front);
        let how = match &end {
            Ok(Finish::Stop) => "stop",
            Ok(Finish::Length) => "length",
            Ok(Finish::Stopped) => "stopped",
            Err(_) => "error",
        };
        self.rt.figures.finished(how, self.began, &self.clock, self.made);
        let _ = self.sub.out.send(Ev::End(end.map_err(|(code, why)| Error::of(Kind::Refused(code), why))));
    }

    fn runs(&mut self, front: &Front) -> std::result::Result<Finish, (u16, String)> {
        let ask = Ask::of(&self.sub, &front.ends, front.want.vocab, front.want.window).map_err(|why| (400, why))?;
        let body = serde_json::to_vec(&ask).map_err(|e| (500, e.to_string()))?;
        drop(ask);
        // (dropped, and so settled, before the request is told its end)
        let mut bill = Bill::of(self.rt, front, &self.sub);
        let mut tried = Vec::new();
        let mut last = (503, "no engine is reached: try again".to_string());
        while let Some((i, _place)) = front.pick(&tried) {
            if self.gone() {
                return Ok(Finish::Stopped);
            }
            tried.push(i);
            (self.sub.cached.store(0, Ordering::Relaxed), self.sub.created.store(0, Ordering::Relaxed));
            match self.on(front, &front.engines.all[i], &body, &mut bill) {
                Ok(f) => return Ok(f),
                Err(Fault::Last(code, why)) => return Err((code, why)),
                Err(Fault::Next(code, why)) => last = (code, why),
            }
        }
        Err(last)
    }

    /// The sequence on engine `e`.
    fn on(&mut self, front: &Front, e: &Engine, body: &[u8], bill: &mut Bill) -> std::result::Result<Finish, Fault> {
        let url = format!("{}{}", e.url, tokens::GENERATE);
        let mut post = e.agent.post(&url).header("Content-Type", "application/json");
        if let Some(k) = &front.engines.key {
            post = post.header("Authorization", format!("Bearer {k}"));
        }
        let mut r = match post.send(body) {
            Ok(r) => r,
            Err(err) => {
                e.becomes(State::Away(format!("not reached: {}", crate::net::why(&err, &url, None))));
                return Err(Fault::Next(503, "no engine is reached: try again".into()));
            }
        };
        let status = r.status().as_u16();
        if status != 200 {
            let said = r.body_mut().with_config().limit(MOST_SAID).read_to_vec().map(|b| words_of(&b)).unwrap_or_default();
            return Err(match status {
                400 | 413 => Fault::Last(status, said),
                429 | 503 => Fault::Next(503, "the engines take no more requests now: try again".into()),
                500 => Fault::Next(500, said),
                _ => {
                    eprintln!("glyd render: engine {}: a request was answered {status}: {said}", e.url);
                    Fault::Next(502, "the engine did not take the request".into())
                }
            });
        }
        bill.taken = true;
        let mut lines = BufReader::new(r.into_body().into_reader());
        let mut line = Vec::new();
        loop {
            // (the connection is dropped with the reader: the engine ends the sequence)
            if self.gone() {
                return Ok(Finish::Stopped);
            }
            line.clear();
            match lines.by_ref().take(MOST_LINE).read_until(b'\n', &mut line) {
                Ok(_) if line.last() == Some(&b'\n') => {}
                Ok(_) => return Err(self.lost(e, "its answer ended before the reply did")),
                Err(err) => return Err(self.lost(e, &err.to_string())),
            }
            if line.trim_ascii().is_empty() {
                continue;
            }
            let said = match serde_json::from_slice::<Said>(&line) {
                Ok(s) if s.within(front.want.vocab) => s,
                Ok(_) => return Err(self.lost(e, "it wrote a token the model does not have")),
                Err(err) => return Err(self.lost(e, &format!("a line of its answer does not read: {err}"))),
            };
            match said {
                Said::Use { cached, created } => {
                    (self.sub.cached.store(cached, Ordering::Relaxed), self.sub.created.store(created, Ordering::Relaxed));
                    bill.let_in(cached as usize);
                }
                Said::End { how, end_token } => {
                    if let (Some(to), Some(t)) = (&self.sub.reply.params.end_token, end_token) {
                        to.store(t, Ordering::Relaxed);
                    }
                    if let How::Failed { status, words } = &how {
                        // (refused while it waited: the engine ran nothing of it)
                        bill.taken = !matches!(status, 400..=499 | 503) || words.as_str() == crate::ops::RUNNING_TIMEOUT;
                    }
                    return match how {
                        How::Stop => Ok(Finish::Stop),
                        How::Length => Ok(Finish::Length),
                        How::Stopped if self.gone() => Ok(Finish::Stopped),
                        // (the engine's operator, or its end, stopped it: not this request)
                        How::Stopped => Err(Fault::Last(503, "the engine stopped the reply: try again".into())),
                        How::Failed { status: 429 | 503, words } if !self.heard && words != crate::ops::RUNNING_TIMEOUT => {
                            Err(Fault::Next(503, "the engines take no more requests now: try again".into()))
                        }
                        How::Failed { status, words } => {
                            Err(Fault::Last(if (400..=599).contains(&status) { status } else { 500 }, words.chars().take(2000).collect()))
                        }
                    };
                }
                said => self.took(bill, said),
            }
        }
    }

    /// The engine was lost while it ran the sequence.
    fn lost(&self, e: &Engine, why: &str) -> Fault {
        eprintln!("glyd render: engine {}: a reply was lost: {why}", e.url);
        match self.heard {
            false => Fault::Next(503, "the engine was lost before the reply began: try again".into()),
            true => Fault::Last(503, "the engine was lost while it wrote the reply: try again".into()),
        }
    }

    /// An event of the reply, given to the request.
    fn took(&mut self, bill: &mut Bill, said: Said) {
        if let Said::Token(t) = said {
            bill.token();
            if let Some(think) = self.think.as_mut() {
                think.saw(t);
            }
            if self.last.is_none() {
                self.clock.admit();
            }
            self.made += 1;
            self.rt.figures.token(self.began, &mut self.last);
            self.clock.token();
        }
        if let Some(ev) = said.event() {
            self.heard = true;
            // (a request that has gone: `gone` ends the sequence)
            let _ = self.sub.out.send(ev);
        }
    }
}

#[cfg(test)]
mod tests;
