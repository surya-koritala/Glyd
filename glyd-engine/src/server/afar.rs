//! The server's front end for a model that runs somewhere else: a machine of a cluster answers the whole API with this server's own routes, bounds, templates and
//! readers, and each reply's tokens are made by the cluster (`Afar`). The scheduler's loop (`super::work_until`) has no part in it: `work` stands in its place, takes the
//! same jobs, runs the same handlers, and gives each sequence to `Afar::run`, which hands its tokens back.
//!
//! What a reply is made of stays here whatever becomes of the machines: every token it has is kept until it ends, so a run that is lost, or that ends before the
//! reply does, is followed by another that goes on after those tokens. The text, the stop strings and the usage are read of one row of tokens, and see no join.
use super::*;
use crate::ffi::Kind;
pub use crate::sched::Finish;
use std::time::Instant;

/// Where the replies' tokens are made.
pub trait Afar: Send + Sync {
    /// Whether the holder of `token` (the request's bearer token) may ask here. Asked before the request's body is read; `run` asks again.
    fn admits(&self, token: &str) -> std::result::Result<(), Fault>;
    /// Whether a request sent now would run: what `/ready` answers.
    fn ready(&self) -> std::result::Result<(), Fault>;
    /// What the machine that coordinates answers at `path` (`is_record`) to the holder of `token`, as JSON: the cluster, its last requests, or one of them. None: none
    /// of the last requests has that id.
    fn record(&self, path: &str, token: &str) -> std::result::Result<Option<Vec<u8>>, Fault>;
    /// Runs `ask`, each token given to `each` once and in order, until the run ends, it fails, `each` says no (`Finish::Stopped`), or `ask.gone` is set (the same).
    fn run(&self, ask: &Ask, each: &mut dyn FnMut(u32) -> bool) -> std::result::Result<Finish, Fault>;
}

/// One run of a reply: the tokens after `prompt` and `made`, at most `most` of them, none after one of `ends`.
pub struct Ask<'a> {
    /// The request's bearer token.
    pub token: &'a str,
    /// The reply's id as its client has it, with the choice's number after it from the second on: all runs of one reply have the same.
    pub id: &'a str,
    pub prompt: &'a [u32],
    pub made: &'a [u32],
    pub most: usize,
    pub ends: &'a [u32],
    pub temperature: f32,
    /// 0: all.
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    /// The draw of a token is the seed's at its place in the reply: a run that goes on after `made` goes on with the same draws.
    pub seed: u64,
    /// The request's cache scope (`Submit::scope`: its `cache_salt`'s digest; 0: none). What a run leaves on the machines is for requests of its token and scope alone.
    pub scope: u64,
    /// Set to how many of the prompt's tokens the machines held already, where the request has a scope.
    pub kept: &'a AtomicU32,
    /// The request wants no more of it.
    pub gone: &'a AtomicBool,
}

/// Why a run did not end as it should have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    pub why: Why,
    /// One sentence for the client.
    pub words: String,
    /// The seconds after which a client may try again, where trying again can help.
    pub after: Option<u32>,
}

/// What a fault is: its code to a client, its status, and whether the reply may still go on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// The token is not one this cluster gave out, or has ended.
    Denied,
    /// The token does not allow this.
    Forbidden,
    /// The request's own doing.
    Invalid,
    /// No such model here.
    NoModel,
    /// Every place and the line are taken.
    Busy,
    /// The model loads, downloads or starts, or waits for a machine.
    NotReady,
    /// The model could not start: waiting does not help.
    Failed,
    /// No machine that coordinates the cluster is reached. Nothing took the run.
    Unreachable,
    /// The run was taken and its machine was lost, before or after its first token.
    Lost,
    /// The operator stopped the model.
    Stopped,
    /// The machines run two releases, or hold two revisions of the model.
    Differs,
}

impl Why {
    const ALL: [Why; 11] = [
        Why::Denied,
        Why::Forbidden,
        Why::Invalid,
        Why::NoModel,
        Why::Busy,
        Why::NotReady,
        Why::Failed,
        Why::Unreachable,
        Why::Lost,
        Why::Stopped,
        Why::Differs,
    ];

    pub fn status(self) -> u16 {
        match self {
            Why::Denied => 401,
            Why::Forbidden => 403,
            Why::Invalid => 400,
            Why::NoModel => 404,
            Why::Busy | Why::NotReady | Why::Failed | Why::Unreachable | Why::Differs => 503,
            Why::Lost | Why::Stopped => 500,
        }
    }

    /// The error's code, which does not change between releases.
    pub fn code(self) -> &'static str {
        match self {
            Why::Denied => "invalid_api_key",
            Why::Forbidden => "forbidden",
            Why::Invalid => "invalid_request",
            Why::NoModel => "model_not_found",
            Why::Busy => "busy",
            Why::NotReady | Why::Failed => "model_not_ready",
            Why::Unreachable => "machine_unreachable",
            Why::Lost => "machine_lost",
            Why::Stopped => "model_stopped",
            Why::Differs => "cluster_differs",
        }
    }

    /// The words an error of this kind begins with. The code of an error is read back from them (`code_of`), as the server reads its other codes from its words.
    fn opening(self) -> Option<&'static str> {
        match self {
            Why::Denied | Why::Forbidden | Why::Invalid => None,
            Why::NoModel => Some("The cluster has no such model: "),
            Why::Busy => Some("The cluster is busy: "),
            Why::NotReady => Some("The model is not ready: "),
            Why::Failed => Some("The model could not start: "),
            Why::Unreachable => Some("No machine that coordinates the cluster is reached: "),
            Why::Lost => Some("A machine of the cluster was lost: "),
            Why::Stopped => Some("The model was stopped: "),
            Why::Differs => Some("The cluster's machines differ: "),
        }
    }
}

/// The most seconds a client is told to wait: the clients' libraries do not heed more.
const MOST_AFTER: u32 = 60;

impl Fault {
    pub fn new(why: Why, words: impl Into<String>) -> Fault {
        let after = match why {
            Why::Busy => Some(1),
            Why::NotReady | Why::Unreachable => Some(5),
            Why::Failed => Some(10),
            _ => None,
        };
        Fault { why, words: words.into(), after }
    }

    /// The fault with the seconds after which to try again (1 to 60).
    pub fn after(mut self, seconds: u32) -> Fault {
        self.after = Some(seconds.clamp(1, MOST_AFTER));
        self
    }

    /// The sentence a client reads: the kind's opening, the words, and the seconds to wait, from which the `Retry-After` header is made (`after_of`).
    pub fn said(&self) -> String {
        let wait = self.after.map_or(String::new(), |n| format!("{AGAIN_IN}{n} s"));
        format!("{}{}{wait}", self.why.opening().unwrap_or_default(), self.words)
    }

    fn error(&self) -> Error {
        Error::of(Kind::Refused(self.why.status()), self.said())
    }
}

const AGAIN_IN: &str = "; try again in ";

/// Where the cluster itself is shown to a program.
pub(crate) const CLUSTER_PATH: &str = "/v1/cluster";

/// Whether `path` is the cluster's own, that of its last requests, or that of one of them.
pub(crate) fn is_record(path: &str) -> bool {
    let traces = |rest: &str| {
        rest == "/traces"
            || rest.strip_prefix("/traces/").is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')))
    };
    path.strip_prefix(CLUSTER_PATH).is_some_and(|rest| rest.is_empty() || traces(rest))
}

/// The seconds an error's words tell a client to wait (`Fault::said`), None where they tell none.
pub(crate) fn after_of(msg: &str) -> Option<u32> {
    let ours = Why::ALL.iter().filter_map(|w| w.opening()).any(|o| msg.starts_with(o));
    let n = msg.rsplit_once(AGAIN_IN)?.1.strip_suffix(" s")?.parse().ok()?;
    (ours && (1..=MOST_AFTER).contains(&n)).then_some(n)
}

/// The code of an error whose words are a fault's, None for any other.
pub(crate) fn code_of(msg: &str) -> Option<&'static str> {
    Why::ALL.iter().find(|w| w.opening().is_some_and(|o| msg.starts_with(o))).map(|w| w.code())
}

/// How the front end asks, and how long it waits.
#[derive(Clone, Copy, Debug)]
pub struct Times {
    /// How long a request waits for a model that is not ready, or a coordinator that is not reached, before anything of its reply was made.
    pub ready: Duration,
    /// How long one waits that has some of its reply, or was taken by a machine that was lost.
    pub hold: Duration,
    /// How often it asks meanwhile.
    pub every: Duration,
}

impl Default for Times {
    fn default() -> Times {
        Times { ready: Duration::from_secs(30), hold: Duration::from_secs(300), every: Duration::from_millis(500) }
    }
}

/// How often a reply is asked for again after a machine that took it was lost. No more: one that itself stops a machine would stop it each time.
const LOSSES: u32 = 2;
/// The replies that run or wait at once; one more is refused as busy.
const MOST: usize = 256;
/// The ends one run may have, as a stage of the cluster takes them.
pub const MOST_ENDS: usize = 64;

/// The front end's part of the cluster, as the model's context holds it (`Context::afar`).
pub struct Front {
    pub afar: Arc<dyn Afar>,
    pub times: Times,
    kept: Kept,
    asking: tokio::sync::Semaphore,
}

/// The tokens that were let in a moment ago, so that a client's next request does not ask the cluster before its body is read. A digest of each is kept, with random
/// bytes of this process before it, and never the token; a refusal is not kept. Whether a token may run a request is asked of the cluster for every run.
struct Kept {
    salt: String,
    held: std::sync::Mutex<Vec<([u8; 32], Instant)>>,
}

const KEPT_FOR: Duration = Duration::from_secs(5);
const KEPT_MOST: usize = 64;

impl Kept {
    fn new() -> Kept {
        Kept { salt: crate::service::random_hex(32), held: Default::default() }
    }
    fn digest(&self, token: &str) -> [u8; 32] {
        key_digest(&[&self.salt, token].concat())
    }
    fn knows(&self, token: &str, now: Instant) -> bool {
        let d = self.digest(token);
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.iter().any(|(k, at)| *k == d && now.saturating_duration_since(*at) < KEPT_FOR)
    }
    fn keep(&self, token: &str, now: Instant) {
        let d = self.digest(token);
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|(k, at)| *k != d && now.saturating_duration_since(*at) < KEPT_FOR);
        if held.len() >= KEPT_MOST {
            held.remove(0);
        }
        held.push((d, now));
    }
}

/// The questions about tokens that are asked of the cluster at once.
const ASKING: usize = 8;

impl Front {
    pub fn new(afar: Arc<dyn Afar>, times: Times) -> Front {
        Front { afar, times, kept: Kept::new(), asking: tokio::sync::Semaphore::new(ASKING) }
    }

    /// Whether the request with the `Authorization` header `auth` may go on to its body. A coordinator that is not reached is asked again for as long as a request waits
    /// for a model (`Times::ready`), so that a request sent while another machine takes over is answered.
    #[cfg(not(target_arch = "wasm32"))]
    async fn admits(&self, auth: Option<&str>) -> std::result::Result<(), Fault> {
        let denied = || Fault::new(Why::Denied, "a token of this cluster is needed");
        let token = bearer_of(auth).ok_or_else(denied)?;
        let began = Instant::now();
        loop {
            if self.kept.knows(token, Instant::now()) {
                return Ok(());
            }
            let answer = {
                let Ok(_one) = self.asking.acquire().await else { return Err(denied()) };
                let (afar, own) = (self.afar.clone(), token.to_string());
                tokio::task::spawn_blocking(move || afar.admits(&own)).await
            };
            match answer {
                Ok(Ok(())) => {
                    self.kept.keep(token, Instant::now());
                    return Ok(());
                }
                Ok(Err(f)) if f.why == Why::Unreachable && began.elapsed() < self.times.ready => tokio::time::sleep(self.times.every).await,
                Ok(Err(f)) => return Err(f),
                Err(_) => return Err(Fault::new(Why::Unreachable, "the question about the token ended without an answer")),
            }
        }
    }
}

/// The bearer token of an `Authorization` header.
fn bearer_of(auth: Option<&str>) -> Option<&str> {
    let (scheme, token) = auth?.split_once(' ')?;
    (scheme.eq_ignore_ascii_case("bearer") && !token.is_empty()).then_some(token)
}

/// What refuses a request for the cluster before its body is read (as `before_the_body` does for this server's own key): (status, header lines, body).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn before_the_body(h: &Head, ctx: &Ctx) -> Option<(u16, String, String)> {
    let front = ctx.rt.afar.get()?;
    let path = h.path.split('?').next().unwrap_or("");
    if h.method == "OPTIONS" || !guarded(path) {
        return None;
    }
    let auth = h.auth.clone().or_else(|| h.x_api_key.as_ref().map(|k| format!("Bearer {k}")));
    let fault = front.admits(auth.as_deref()).await.err()?;
    let cors = cors_headers(ctx.local_only, ctx.port, &h.origin, ctx.tls.is_some());
    Some(match fault.why {
        Why::Denied => (401, format!("{cors}WWW-Authenticate: Bearer\r\n"), unauthorized_body(path)),
        why => (why.status(), retry_headers(&cors, why.status(), &fault.said()), refusal_body(path, why.status(), &fault.said())),
    })
}

/// `/ready`'s answer where the model runs on a cluster: 200, or 503 with why not.
pub(crate) fn ready(front: &Front, s: &mut dyn Conn, cors: &str) {
    match front.afar.ready() {
        Ok(()) => respond_with(s, 200, "application/json", cors, b"{\"status\":\"ready\"}"),
        Err(f) => {
            let body = format!("{{\"status\":{},\"message\":{}}}", jstr(f.why.code()), jstr(&f.said()));
            respond_with(s, 503, "application/json", &retry_headers(cors, 503, &f.said()), body.as_bytes())
        }
    }
}

/// `GET /v1/cluster` (the machines, links, model and downloads, as the machine that coordinates sees them), and `/v1/cluster/traces` with each request under it. Nothing after this asks about the request's token, as a run
/// does: it is asked about here again, so that a yes that was kept for the body shows nothing to who has lost the right since.
pub(crate) fn cluster(front: &Front, s: &mut dyn Conn, cors: &str, auth: Option<&str>, path: &str) {
    let none = || Fault::new(Why::Denied, "a token of this cluster is needed");
    let record = |token| front.afar.admits(token).and_then(|()| front.afar.record(path, token));
    match bearer_of(auth).ok_or_else(none).and_then(record) {
        Ok(Some(record)) => respond_with(s, 200, "application/json", cors, &record),
        Ok(None) => respond_with(s, 404, "application/json", cors, refusal_body(path, 404, "none of this key's last requests has this id").as_bytes()),
        Err(f) if f.why == Why::Denied => {
            respond_with(s, 401, "application/json", &format!("{cors}WWW-Authenticate: Bearer\r\n"), unauthorized_body(path).as_bytes())
        }
        Err(f) => {
            let (code, said) = (f.why.status(), f.said());
            respond_with(s, code, "application/json", &retry_headers(cors, code, &said), refusal_body(path, code, &said).as_bytes())
        }
    }
}

/// The first thing a streamed reply's thread says, waited for a moment where the model runs on a cluster: a refusal that comes at once is then answered with its own
/// status, which the clients' libraries try again after, and not as the error event of a stream that began with 200. The same where the engines are other
/// processes (`glyd render`).
pub(super) fn at_first(rt: &crate::runtime::context::Context, out: &Receiver<Out>) -> Option<Out> {
    if rt.afar.get().is_none() && rt.render.get().is_none() {
        return None;
    }
    out.recv_timeout(WAIT_TICK).ok()
}

thread_local! {
    /// The bearer token of the request this thread answers, where the model runs on a cluster: each sequence it sends goes with it (`Remote::start_in`).
    static BEARER: std::cell::RefCell<Option<Arc<str>>> = const { std::cell::RefCell::new(None) };
    /// The id of the reply this thread answers with (`named`), and how many sequences it has sent for it.
    static REPLY: std::cell::RefCell<(String, usize)> = const { std::cell::RefCell::new((String::new(), 0)) };
}

/// The reply this thread answers with is called `id` from here on: its sequences on a cluster are found by it.
pub(super) fn named(id: &str) {
    REPLY.with(|r| *r.borrow_mut() = (id.to_string(), 0));
}

/// Who asks for a sequence that runs on a cluster: the request's token, and the sequence's id (`Ask::id`).
pub struct Asker {
    token: Arc<str>,
    id: String,
}

/// `f` run as `as_caller` runs it, its sequences sent with the request's token where the model runs on a cluster.
pub(super) fn as_client<T>(sh: &Shared, req: &Req, f: impl FnOnce() -> T) -> T {
    let own = sh.rt.afar.get().and_then(|_| bearer_of(req.auth.as_deref())).map(Arc::from);
    let before = BEARER.with(|b| b.replace(own));
    named("reply");
    let r = super::put_into(req.scope, || as_caller(req.auth.as_deref(), f));
    BEARER.with(|b| b.replace(before));
    r
}

/// The job of a sequence sent by this thread.
pub(super) fn job(sub: Submit) -> Job {
    match BEARER.with(|b| b.borrow().clone()) {
        Some(token) => {
            let id = REPLY.with(|r| {
                let (id, sent) = &mut *r.borrow_mut();
                *sent += 1;
                if *sent == 1 {
                    id.clone()
                } else {
                    format!("{id}-{sent}")
                }
            });
            Job::Afar(sub, Asker { token, id })
        }
        None => Job::Seq(sub),
    }
}

/// The request's fields a cluster does not do yet, for `/v1/glyd/info`; a request that asks for one is refused in words (`not_done`).
pub const REFUSED: &[(&str, &str)] = &[
    ("response_format", "{\"type\":\"text\"}"),
    ("structured_outputs", "null"),
    ("grammar", "null"),
    ("logprobs", "null"),
    ("prompt_logprobs", "null"),
    ("presence_penalty", "0"),
    ("frequency_penalty", "0"),
    ("repetition_penalty", "1"),
    ("logit_bias", "null"),
    ("min_tokens", "0"),
];

/// What a sequence asks for that a cluster does not do yet, by the name a client knows it: refused, never left out without a word.
fn not_done(sub: &Submit) -> Option<&'static str> {
    let (r, p) = (&sub.reply, &sub.reply.params);
    let asked: [(bool, &str); 21] = [
        (!sub.images.is_empty(), "an image"),
        (r.adapter != 0, "a LoRA adapter"),
        (p.constraint.is_some(), "a reply held to a form (response_format, structured_outputs, grammar, or a tool the request forces)"),
        (p.calls.is_some(), "a tool call held to its schema (tool_choice required or a function, or a tool's strict: true)"),
        (r.logprobs.is_some() || !p.logprob_ids.is_empty(), "logprobs"),
        (p.prompt_logprobs.is_some(), "prompt_logprobs"),
        (p.repetition_penalty != 1.0, "repetition_penalty"),
        (p.presence_penalty != 0.0, "presence_penalty"),
        (p.frequency_penalty != 0.0, "frequency_penalty"),
        (!p.logit_bias.is_empty(), "logit_bias"),
        (!p.allowed.is_empty(), "allowed_token_ids"),
        (p.min_tokens > 0, "min_tokens"),
        (!p.bad_words.is_empty(), "bad_words"),
        (p.dry.is_some(), "dry_multiplier"),
        (p.typical_p < 1.0, "typical_p"),
        (p.top_n_sigma > 0.0, "top_n_sigma"),
        (p.xtc_probability > 0.0, "xtc_probability"),
        (p.mirostat != 0, "mirostat"),
        (p.dynatemp_range > 0.0, "dynatemp_range"),
        (p.adaptive_target >= 0.0, "adaptive_target"),
        (!p.greedy() && p.order != crate::sampler::DEFAULT_ORDER, "samplers in another order"),
    ];
    asked.iter().find(|(yes, _)| *yes).map(|(_, what)| *what)
}

/// The loop in the scheduler's place: until `Job::Stop`, or every sender is gone. Each reply runs on a thread of its own.
pub fn work(shared: Arc<Shared>, rx: &Receiver<Job>, tx: &Sender<Job>) {
    describe(&shared);
    shared.tok.set_most(max_tokenize(&shared));
    let ends: Arc<[u32]> = shared.tok.ends(shared.chat.as_ref()).into();
    let running = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    while let Ok(job) = rx.recv() {
        match job {
            Job::Http { .. } | Job::Messages { .. } | Job::Api { .. } | Job::Term { .. } => detach(job, &shared, tx),
            Job::Afar(sub, asker) => begin(&shared, sub, asker, ends.clone(), &running),
            Job::Stop => return,
            // (a sequence of no client among them: the deep probe's; there is no token to run it with)
            job => refuse(job, NOT_HERE),
        }
    }
}

const NOT_HERE: &str = "Glyd does not do this on a cluster yet: it is of a server that holds its whole model";

/// A job that only a server with its engine in this process does, refused in `words`.
pub(super) fn refuse(job: Job, words: &str) {
    let no = || Error::of(Kind::Refused(501), words);
    match job {
        Job::Seq(sub) | Job::Direct(sub) | Job::Afar(sub, _) => drop(sub.out.send(Ev::End(Err(no())))),
        Job::Embed(e) => drop(e.out.send(Err(no()))),
        Job::Look { out, .. } => drop(out.send(Err(no()))),
        Job::Sleep(sleep::SleepJob::Sleep { out, .. } | sleep::SleepJob::Wake { out }) => sleep::tell(Some(out), Err((501, words.to_string()))),
        Job::Weights(j) => j.refuse(501, words),
        // (their answers' senders are dropped: the request is told that the engine does not do it)
        _ => {}
    }
}

/// One reply more, on a thread of its own, or refused.
fn begin(sh: &Arc<Shared>, sub: Submit, asker: Asker, ends: Arc<[u32]>, running: &Arc<std::sync::atomic::AtomicUsize>) {
    /// The place of a reply among those that run, given back however its thread ends.
    struct Place(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for Place {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let out = sub.out.clone();
    let refuse = |f: Fault| drop(out.send(Ev::End(Err(f.error()))));
    if let Some(what) = not_done(&sub) {
        return refuse(Fault::new(Why::Invalid, format!("{what} is not supported by a cluster yet")));
    }
    let n = running.fetch_add(1, Ordering::Relaxed);
    let place = Place(running.clone());
    if n >= MOST {
        sh.rt.figures.refused_for(503, "queued");
        return refuse(Fault::new(Why::Busy, format!("{MOST} replies run or wait on this machine")));
    }
    let shared = sh.clone();
    let run = move || {
        let _place = place;
        let Some(front) = shared.rt.afar.get() else { return };
        Reading::new(&shared.rt, sub, &ends).reply(front, &asker);
    };
    if std::thread::Builder::new().name("glyd-afar".into()).spawn(run).is_err() {
        refuse(Fault::new(Why::Busy, "this machine cannot start another thread for the request"));
    }
}

/// One reply as its runs make it.
struct Reading<'a> {
    rt: &'a crate::runtime::context::Context,
    sub: Submit,
    ends: Vec<u32>,
    made: Vec<u32>,
    think: Option<crate::sched::Think>,
    began: Instant,
    last: Option<Instant>,
    clock: crate::otel::Clock,
}

impl<'a> Reading<'a> {
    fn new(rt: &'a crate::runtime::context::Context, mut sub: Submit, own: &[u32]) -> Reading<'a> {
        let mut ends = sub.reply.stop_ids.clone();
        if !sub.reply.ignore_eos {
            ends.extend_from_slice(own);
        }
        ends.sort_unstable();
        ends.dedup();
        let made = std::mem::take(&mut sub.reply.params.resume);
        let mut think = sub.reply.params.thinking.as_ref().filter(|t| !t.open.is_empty() && !t.close.is_empty()).map(crate::sched::Think::new);
        if let Some(t) = think.as_mut() {
            made.iter().for_each(|&m| t.saw(m));
        }
        let clock = crate::otel::Clock::new(sub.prompt.len()).under(crate::otel::adopted(&sub.abort));
        Reading { rt, sub, ends, made, think, began: Instant::now(), last: None, clock }
    }

    /// The reply from its first run to its end, which the request is told.
    fn reply(mut self, front: &Front, asker: &Asker) {
        let end = self.runs(front, asker);
        let how = match &end {
            Ok(Finish::Stop) => "stop",
            Ok(Finish::Length) => "length",
            Ok(Finish::Stopped) => "stopped",
            Err(_) => "error",
        };
        self.rt.figures.finished(how, self.began, &self.clock, self.made.len());
        let _ = self.sub.out.send(Ev::End(end.map_err(|f| f.error())));
    }

    fn gone(&self) -> bool {
        self.sub.abort.load(Ordering::Relaxed)
    }

    /// A token the reply now holds, sent to the request.
    fn took(&mut self, t: u32) {
        self.made.push(t);
        if let Some(think) = self.think.as_mut() {
            think.saw(t);
        }
        if self.last.is_none() {
            self.clock.admit();
        }
        self.rt.figures.token(self.began, &mut self.last);
        self.clock.token();
        // (a request that has gone: `gone` ends the run)
        let _ = self.sub.out.send(Ev::Token(t));
    }

    fn runs(&mut self, front: &Front, asker: &Asker) -> std::result::Result<Finish, Fault> {
        if self.ends.len() > MOST_ENDS {
            return Err(Fault::new(Why::Invalid, format!("{} tokens that end the reply, where a cluster takes {MOST_ENDS}", self.ends.len())));
        }
        // (since when the reply waits, and whether a machine had taken it)
        let (mut waits, mut losses): (Option<Instant>, u32) = (None, 0);
        // (whether no machine has taken a run of it yet)
        let mut first = true;
        loop {
            // (the budget of the thinking is spent: the mark that closes it is put in the reply here, and the next run goes on after it)
            while let Some(t) = self.think.as_mut().and_then(|t| t.force()) {
                if self.made.len() < self.sub.reply.max_new {
                    self.took(t);
                }
            }
            let left = self.sub.reply.max_new.saturating_sub(self.made.len());
            if self.gone() {
                return Ok(Finish::Stopped);
            }
            if left == 0 {
                return Ok(Finish::Length);
            }
            let most = self.think.as_ref().and_then(|t| t.left()).map_or(left, |b| left.min(b.max(1)));
            let before = self.made.len();
            let r = self.run(front, asker, most, first);
            first &= self.made.len() == before && r.as_ref().is_err_and(|f| f.why != Why::Lost);
            if self.made.len() > before {
                (waits, losses) = (None, 0);
            }
            match r {
                Ok(Finish::Stopped) if self.gone() => return Ok(Finish::Stopped),
                // (a run ended here for the thinking's budget)
                Ok(Finish::Stopped) if self.think.as_ref().is_some_and(|t| t.spent()) => {}
                Ok(Finish::Stop) => return Ok(Finish::Stop),
                // (the end of a run and not of the reply: another goes on)
                Ok(Finish::Length) if self.made.len() > before => {}
                Ok(_) => return Err(Fault::new(Why::Lost, "a run ended with no token made and no reason")),
                Err(f) => {
                    if f.why == Why::Lost {
                        losses += 1;
                    }
                    // (what waiting can mend; a refusal for the token, the request or the machines themselves is said at once, and so is a model that failed to start)
                    let mends = matches!(f.why, Why::Busy | Why::NotReady | Why::Unreachable) || f.why == Why::Lost && losses <= LOSSES;
                    let taken = losses > 0 || !self.made.is_empty();
                    // (a line that is full is the client's to come back to, unless its reply has begun)
                    let bound = match (taken, f.why) {
                        (true, _) => front.times.hold,
                        (false, Why::Busy) => Duration::ZERO,
                        (false, _) => front.times.ready,
                    };
                    let since = *waits.get_or_insert_with(Instant::now);
                    if !mends || since.elapsed() >= bound {
                        return Err(f);
                    }
                    std::thread::sleep(front.times.every);
                }
            }
        }
    }

    /// One run: what it makes is added to the reply as it comes. The reply's usage says what the `first` found of the prompt.
    fn run(&mut self, front: &Front, asker: &Asker, most: usize, first: bool) -> std::result::Result<Finish, Fault> {
        let (prompt, had) = (std::mem::take(&mut self.sub.prompt), self.made.clone());
        let (gone, ends) = (self.sub.abort.clone(), std::mem::take(&mut self.ends));
        let p = &self.sub.reply.params;
        let kept = if first { self.sub.cached.clone() } else { Default::default() };
        let ask = Ask {
            token: &asker.token,
            id: &asker.id,
            prompt: &prompt,
            made: &had,
            most,
            ends: &ends,
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
            seed: p.seed,
            scope: self.sub.scope,
            kept: &kept,
            gone: &gone,
        };
        let (mut ended, mut over) = (None, false);
        let r = front.afar.run(&ask, &mut |t| {
            // (the token that ends the reply is none of its text: `Ev`'s rule, as the scheduler's)
            if ended.is_some() || ends.binary_search(&t).is_ok() {
                ended.get_or_insert(t);
                return true;
            }
            if self.made.len() - had.len() >= most {
                over = true;
                return false;
            }
            self.took(t);
            !self.gone() && !self.think.as_ref().is_some_and(|t| t.spent())
        });
        (self.sub.prompt, self.ends) = (prompt, ends);
        if over {
            return Err(Fault::new(Why::Lost, format!("a run made more than the {most} tokens it was asked for")));
        }
        if let Some(t) = ended {
            // (it is the reply's end whatever became of the machine after it)
            if let Some(e) = &self.sub.reply.params.end_token {
                e.store(t, Ordering::Relaxed);
            }
            return Ok(Finish::Stop);
        }
        r
    }
}

/// What the front end is made of (`open`).
pub struct Made {
    /// The model's files: its tokenizer, chat template and generation settings are read of them, no weights.
    pub dir: std::path::PathBuf,
    /// The names the model is asked for by; the first is the one replies say.
    pub names: Vec<String>,
    /// The context the cluster runs the model with.
    pub window: usize,
    /// The replies kept in memory for the Responses API's `previous_response_id` (`--responses-store`): none where 0.
    pub responses: usize,
    /// Where it listens: this computer's own address.
    pub listen: std::net::SocketAddr,
    pub times: Times,
}

/// A front end that listens.
pub struct Opened {
    pub at: std::net::SocketAddr,
    jobs: Sender<Job>,
}

impl Drop for Opened {
    /// No new request is answered; those that run go on to their ends.
    fn drop(&mut self) {
        let _ = self.jobs.send(Job::Stop);
    }
}

/// Answers the whole API at `made.listen` for a model that `afar` runs. It proves the account's secret to who asks for it, as `glyd serve` does (`service::serve_proof`), and
/// makes the secret where the account has none: `glyd cluster bench` gives its key to nothing else on this port. The tokens a reply ends at are the model's own (its config's, its tokenizer's, its template's end
/// of a turn), read here: the cluster is told them with each run.
pub fn open(made: Made, afar: Arc<dyn Afar>) -> Result<Opened> {
    if !made.listen.ip().is_loopback() {
        return err(format!("{}: the cluster's API listens on this computer's own address alone", made.listen));
    }
    let name = made.names.first().cloned().ok_or_else(|| Error("the model has no name".into()))?;
    let (tok, chat) = (Tok::load(&made.dir)?, Chat::load(&made.dir)?);
    let vocab = crate::runtime::config::ModelConfig::load(&made.dir)?.num("vocab_size").unwrap_or_else(|| tok.vocab_size());
    let mut defaults = crate::sampler::generation_defaults(&made.dir);
    // (no penalty is applied by a stage: a model's own default of one is left out, which the guide says)
    defaults.repetition_penalty = 1.0;
    // (a test's server has a secret of its own, and leaves the account of who runs it alone)
    #[cfg(not(test))]
    if let Err(e) = crate::service::ensure_secret() {
        eprintln!("the cluster's API cannot prove whose it is, so `glyd cluster bench` will not ask it: {e}");
    }
    let rt = crate::runtime::context::Context::current();
    rt.responses.set_bounds(super::stored::Bounds { count: made.responses, ..Default::default() });
    if made.names.len() > 1 {
        let _ = rt.served_aliases.set(made.names[1..].to_vec());
    }
    let shared = Shared { tok, chat, name, defaults, window: made.window, vocab, operator: Operator::default(), refused: &[], rt };
    listens(shared, made.listen, Front::new(afar, made.times))
}

/// `open` with what is read of the model's files.
fn listens(shared: Shared, listen: std::net::SocketAddr, front: Front) -> Result<Opened> {
    let (rt, name, window) = (shared.rt.clone(), shared.name.clone(), shared.window);
    if rt.afar.set(front).is_err() {
        return err("this process answers for a cluster already");
    }
    let _ = rt.info.set(Info {
        about: vec![
            ("model", tools::obj(vec![("id", Value::from(name.as_str()))])),
            ("device", tools::obj(vec![("kind", Value::from("cluster")), ("name", Value::from("the machines of a cluster"))])),
        ],
        gpu: None,
        held: None,
        concurrency: MOST,
        window,
        refused: REFUSED,
        started: crate::monitor::clock(),
    });
    let shared = Arc::new(shared);
    describe(&shared);
    let (jobs, rx) = std::sync::mpsc::channel();
    let loading = Arc::new(AtomicBool::new(false));
    let at = listen_in(&listen.to_string(), &name, window, None, true, jobs.clone(), loading, crate::ops::Life::global(), rt)?;
    let own = jobs.clone();
    let run = move || work(shared, &rx, &own);
    std::thread::Builder::new().name("glyd-cluster-api".into()).spawn(run).map_err(|e| Error(format!("the thread of the cluster's API: {e}")))?;
    Ok(Opened { at, jobs })
}

#[cfg(all(test, feature = "dev"))]
mod tests;
