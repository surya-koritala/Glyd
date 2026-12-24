//! The engine as a library (#249): a program opens a model by its directory or its name, with a callback that hears the load and may stop it; generates
//! from a text, from token ids or from a conversation, with a callback that hears the prompt read and each token and may stop the reply; turns text into
//! token ids and back; and closes it (drops the `Model`). The C library over it is glyd-engine-c, its header include/glyd_engine.h, its functions `c`'s;
//! docs/library.md says how to build and link both. `glyd-engine/examples/library.rs` is a whole program.
//!
//! A model is loaded as `glyd serve MODEL --users 1` loads it (its level named or chosen for the machine, downloaded and packed where it must be,
//! planned for the GPU as a server of one sequence), and its replies are made by the scheduler `glyd serve` runs, one at a time, on a thread of the
//! model's own: a reply is a request of the request-level interface (`engine_api`), and its events are the scheduler's.
//!
//! # Threads
//!
//! `Model` is `Send` and `Sync`: its methods may be called from any thread, and from several at once (replies asked for together wait their turn: the
//! model makes one at a time). Every callback runs on the thread that called the method it was given to, before that method returns. A callback that
//! returns false stops what it hears: an open stops (what the load had allocated is freed, and `open` says `ErrorKind::Cancelled`); a reply stops at the
//! model's next step (`generate` returns with `Finish::Cancelled` once the model has let the reply go).
//!
//! # Example
//!
//! ```ignore
//! use glyd_engine::library::{Event, GenerateOptions, Model, OpenOptions, Prompt};
//! let model = Model::open("ORG/NAME", &OpenOptions::default(), |p| {
//!     eprintln!("{} ({} of {}): {} of {} bytes", p.stage.name(), p.stage.index(), LoadStage::COUNT, p.bytes_done, p.bytes_total);
//!     true
//! })?;
//! let options = GenerateOptions { max_tokens: 16, ..GenerateOptions::default() };
//! let reply = model.generate(Prompt::Text("The sky is"), &options, |e| {
//!     if let Event::Token { text, .. } = e {
//!         print!("{text}");
//!     }
//!     true
//! })?;
//! ```

use crate::chat::Chat;
use crate::engine_api::{Engine, Request};
use crate::load_watch::{self, Step};
use crate::runtime::context::Context;
use crate::sampler::Params;
use crate::sched::{Ev, ModelStep, Reply, Sched};
use crate::server::{Job, Remote};
use crate::tok::Tok;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(test)]
pub mod c;

/// The number of the C library's interface (include/glyd_engine.h's GLYD_ENGINE_ABI_VERSION): it changes with any change a program built against an
/// earlier header could not use (a function, a struct, a constant changed or taken away).
pub const ABI_VERSION: u32 = 1;

/// The engine's version ("0.37.0").
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// The GPU memory the engine's buffers hold now, in bytes: every model of the process together (the CUDA context and the kernels' code are not in it).
pub fn gpu_bytes() -> u64 {
    crate::dev::held_now().0
}

/// What a model is opened with. The default is what `glyd serve MODEL --users 1` does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpenOptions {
    /// The level to load at (`penguin`, `wren`, ...: `glyd levels` lists them); None: the level `glyd serve` chooses for this machine.
    pub level: Option<String>,
    /// The tokens of context; None: the plan's.
    pub context: Option<usize>,
    /// The GPU to load on, by the driver's number for it; None: the one `glyd serve` chooses (the most free memory).
    pub device: Option<i32>,
}

/// Where a load is: its three stages, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStage {
    /// The model's files found, downloaded or packed where they must be (bytes: a download's or a packing's).
    Files,
    /// The weights, the cache and the working memory on the GPU (bytes: what is allocated, of what the plan holds).
    Weights,
    /// Loaded (bytes: what the load took on the GPU).
    Ready,
}

impl LoadStage {
    /// How many stages a load has.
    pub const COUNT: u32 = 3;

    /// The stage's place, 1 to `COUNT`.
    pub fn index(self) -> u32 {
        match self {
            LoadStage::Files => 1,
            LoadStage::Weights => 2,
            LoadStage::Ready => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            LoadStage::Files => "files",
            LoadStage::Weights => "weights",
            LoadStage::Ready => "ready",
        }
    }
}

/// What a load's callback hears: its stage and the bytes done of it, of `bytes_total` (0: not known). Said as a stage begins and at each hundredth of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadProgress {
    pub stage: LoadStage,
    pub bytes_done: u64,
    pub bytes_total: u64,
}

/// What a reply is asked to be. The default: 2,048 tokens at most, sampled as the model's generation_config.json says.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerateOptions {
    /// The most tokens the reply may be (1 or more; never more than the context has room for after the prompt).
    pub max_tokens: usize,
    /// Sampling: None is the model's own default. A temperature of 0 is greedy.
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// 0: every token.
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    /// The sampler's seed; None: a fresh one each reply.
    pub seed: Option<u64>,
    /// A conversation's thinking where its chat template has one (`enable_thinking`): None as the template does by default.
    pub thinking: Option<bool>,
}

impl Default for GenerateOptions {
    fn default() -> GenerateOptions {
        GenerateOptions { max_tokens: 2048, temperature: None, top_p: None, top_k: None, min_p: None, seed: None, thinking: None }
    }
}

/// A turn of a conversation: its role (`system`, `user`, `assistant`) and its text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatMessage<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// What a reply follows.
#[derive(Clone, Copy, Debug)]
pub enum Prompt<'a> {
    /// A text continued as it is (no chat template), the tokenizer's special tokens added as it adds them (a beginning-of-sequence token).
    Text(&'a str),
    /// Token ids continued as they are.
    Tokens(&'a [u32]),
    /// A conversation through the model's chat template (a model with none: `role: text` lines), the assistant's turn to follow.
    Chat(&'a [ChatMessage<'a>]),
}

/// What a reply's callback hears: how far the prompt has been read (as it is read, before the first token), then each token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event<'a> {
    /// `done` of the prompt's `total` tokens are read (tokens the model's cache held already count as read at once).
    Prompt { done: usize, total: usize },
    /// A token of the reply and the text it completes: empty where it ends inside a character (the character comes with the token that ends it) or is a
    /// special token. The reply's text is these texts in order; the bytes of a character the reply leaves unfinished at its end are not given.
    Token { id: u32, text: &'a str },
}

/// How a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model ended it (its end-of-sequence token, or the chat template's end of turn).
    Stop,
    /// `max_tokens` was reached, or the context.
    Length,
    /// The callback stopped it.
    Cancelled,
}

/// A reply as it ended: why, and its tokens (the prompt's, and the reply's the callback heard).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generation {
    pub finish: Finish,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// What an error is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// A callback stopped the open.
    Cancelled,
    /// What was asked is not something the call takes (an empty prompt, a temperature below 0, a token id past the vocabulary ...).
    InvalidArgument,
    /// The engine could not do it: the words say why (a model it does not run, no GPU, the GPU's memory ...).
    Failed,
}

/// An error, in words, and its kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Error {
    fn of(kind: ErrorKind, message: impl Into<String>) -> Error {
        Error { kind, message: message.into() }
    }

    fn invalid(message: impl Into<String>) -> Error {
        Error::of(ErrorKind::InvalidArgument, message)
    }

    fn failed(message: impl Into<String>) -> Error {
        Error::of(ErrorKind::Failed, message)
    }

    fn cancelled() -> Error {
        Error::of(ErrorKind::Cancelled, load_watch::STOPPED)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<crate::ffi::Error> for Error {
    fn from(e: crate::ffi::Error) -> Error {
        Error::failed(e.msg)
    }
}

/// A refusal of the command line's load in a library's words: what, then what to do, where it says.
fn refusal_words(r: &crate::ui::Refusal) -> String {
    let what = r.what.trim_end_matches('.');
    match r.fix.trim() {
        "" => what.to_string(),
        fix => format!("{what}. {fix}"),
    }
}

/// What the model's thread tells the thread that opens it.
enum Heard {
    Progress(LoadProgress),
    Ready(Box<Loaded>),
    Failed(String),
}

/// A model loaded, as its thread hands it over: where its jobs go and what a caller reads of it.
struct Loaded {
    tx: Sender<Job>,
    window: usize,
    tok: Tok,
    chat: Option<Chat>,
    defaults: Params,
    vocab: usize,
    bytes: u64,
}

/// A model open: its scheduler on a thread of its own, its tokenizer and chat template here. Dropping it closes it: its thread ends (a reply that runs
/// ends with it) and the GPU memory it held is freed before the drop returns.
pub struct Model {
    remote: Remote,
    tok: Tok,
    chat: Option<Chat>,
    defaults: Params,
    vocab: usize,
    engine: Option<std::thread::JoinHandle<()>>,
}

impl Model {
    /// MODEL (a directory in the Hugging Face layout, a Hub name `ORG/NAME`, a short name `glyd names` lists, a GGUF file; a level after a colon, or in
    /// `options`) loaded, `on_progress` told each stage and its bytes as it goes (false: stop the load). Blocks until the model is loaded, or the load fails
    /// or is stopped.
    pub fn open(model: &str, options: &OpenOptions, mut on_progress: impl FnMut(&LoadProgress) -> bool) -> Result<Model, Error> {
        let args = open_args(model, options)?;
        let cancel = Arc::new(AtomicBool::new(false));
        let (tell, heard) = channel();
        let (c, device) = (cancel.clone(), options.device);
        let thread = std::thread::Builder::new()
            .name("glyd-model".into())
            .spawn(move || load_and_serve(args, device, c, tell))
            .map_err(|e| Error::failed(format!("a thread for the model: {e}")))?;
        let mut stopped = false;
        loop {
            match heard.recv() {
                Ok(Heard::Progress(p)) => {
                    if !stopped && !on_progress(&p) {
                        stopped = true;
                        cancel.store(true, Relaxed);
                    }
                }
                Ok(Heard::Ready(l)) => {
                    let bytes = l.bytes;
                    let model = Model::of(*l, thread);
                    if stopped || !on_progress(&LoadProgress { stage: LoadStage::Ready, bytes_done: bytes, bytes_total: bytes }) {
                        drop(model);
                        return Err(Error::cancelled());
                    }
                    return Ok(model);
                }
                Ok(Heard::Failed(why)) => {
                    let _ = thread.join();
                    return Err(if stopped { Error::cancelled() } else { Error::failed(why) });
                }
                Err(_) => {
                    let why = thread.join().err().map_or_else(|| "the model's thread ended".to_string(), |p| panic_words(&*p));
                    return Err(Error::failed(format!("the load failed: {why}")));
                }
            }
        }
    }

    fn of(l: Loaded, thread: std::thread::JoinHandle<()>) -> Model {
        Model { remote: Remote { tx: l.tx, window: l.window }, tok: l.tok, chat: l.chat, defaults: l.defaults, vocab: l.vocab, engine: Some(thread) }
    }

    /// The tokens a prompt and its reply may take together.
    pub fn context(&self) -> usize {
        self.remote.window
    }

    /// `text` as the model's token ids, with the tokenizer's special tokens added where `add_special` (a beginning-of-sequence token, where it adds one).
    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, Error> {
        Ok(self.tok.encode_with(text, add_special)?)
    }

    /// Token ids as text, the special tokens left out where `skip_special`.
    pub fn detokenize(&self, ids: &[u32], skip_special: bool) -> Result<String, Error> {
        self.ids_in_vocabulary(ids)?;
        Ok(self.tok.decode_with(ids, skip_special)?)
    }

    fn ids_in_vocabulary(&self, ids: &[u32]) -> Result<(), Error> {
        match ids.iter().find(|&&i| i as usize >= self.vocab) {
            Some(i) => Err(Error::invalid(format!("token {i} is past the model's vocabulary of {}", self.vocab))),
            None => Ok(()),
        }
    }

    /// A reply to `prompt`, `on_event` told the prompt read and each token as it is made (false: stop the reply). Blocks until the reply ends.
    pub fn generate(&self, prompt: Prompt<'_>, options: &GenerateOptions, mut on_event: impl FnMut(Event<'_>) -> bool) -> Result<Generation, Error> {
        let params = self.params(options)?;
        let ids = self.prompt_ids(prompt, options)?;
        let window = self.remote.window;
        if ids.is_empty() {
            return Err(Error::invalid("the prompt has no tokens"));
        }
        if ids.len() + 1 > window {
            return Err(Error::invalid(format!("the prompt has {} tokens, where the model's context holds {window}", ids.len())));
        }
        // (the base model: a library's model loads no LoRA adapters)
        let reply = Reply {
            params,
            max_new: options.max_tokens.min(window - ids.len()),
            ignore_eos: false,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: true,
            adapter: 0,
        };
        let prompt_tokens = ids.len();
        let stream = self.remote.submit(Request::new(ids, reply)).map_err(|r| Error::failed(r.0))?;
        let mut text = crate::conv::Stream::skipping();
        let (mut made, mut stopped): (usize, Option<Instant>) = (0, None);
        let stop = |stopped: &mut Option<Instant>| {
            *stopped = Some(Instant::now());
            stream.cancel();
        };
        loop {
            // (a reply stopped ends at the model's next step; a model that does not let it go in half a minute is not waited for)
            if stopped.is_some_and(|t| t.elapsed() > Duration::from_secs(30)) {
                return Ok(Generation { finish: Finish::Cancelled, prompt_tokens, completion_tokens: made });
            }
            match stream.next(Duration::from_millis(250)) {
                Ok(None) | Ok(Some(Ev::Lp(_))) => {}
                Ok(Some(Ev::Progress(p))) => {
                    if stopped.is_none() && !on_event(Event::Prompt { done: p.done, total: p.total }) {
                        stop(&mut stopped);
                    }
                }
                Ok(Some(Ev::Token(t))) => {
                    if stopped.is_some() {
                        continue;
                    }
                    made += 1;
                    let piece = text.push(&self.tok, t)?;
                    if !on_event(Event::Token { id: t, text: &piece }) {
                        stop(&mut stopped);
                    }
                }
                Ok(Some(Ev::End(Ok(f)))) => {
                    let finish = match f {
                        _ if stopped.is_some() => Finish::Cancelled,
                        crate::sched::Finish::Stop => Finish::Stop,
                        crate::sched::Finish::Length => Finish::Length,
                        crate::sched::Finish::Stopped => Finish::Cancelled,
                    };
                    return Ok(Generation { finish, prompt_tokens, completion_tokens: made });
                }
                Ok(Some(Ev::End(Err(e)))) => return Err(Error::failed(e.msg)),
                Err(r) => return Err(Error::failed(r.0)),
            }
        }
    }

    /// The model's sampling defaults with what `options` sets over them.
    fn params(&self, o: &GenerateOptions) -> Result<Params, Error> {
        if o.max_tokens == 0 {
            return Err(Error::invalid("max_tokens is 0: a reply of no tokens"));
        }
        let mut p = self.defaults.clone();
        if let Some(t) = o.temperature {
            if !(t.is_finite() && t >= 0.0) {
                return Err(Error::invalid(format!("temperature {t}: 0 or more")));
            }
            p.temperature = t;
        }
        if let Some(v) = o.top_p {
            if !(v > 0.0 && v <= 1.0) {
                return Err(Error::invalid(format!("top_p {v}: above 0, at most 1")));
            }
            p.top_p = v;
        }
        if let Some(m) = o.min_p {
            if !(0.0..=1.0).contains(&m) {
                return Err(Error::invalid(format!("min_p {m}: 0 to 1")));
            }
            p.min_p = m;
        }
        if let Some(k) = o.top_k {
            p.top_k = k;
        }
        p.seed = o.seed.unwrap_or_else(crate::sampler::fresh_seed);
        Ok(p)
    }

    fn prompt_ids(&self, prompt: Prompt<'_>, o: &GenerateOptions) -> Result<Vec<u32>, Error> {
        match prompt {
            Prompt::Text(t) => Ok(self.tok.encode(t)?),
            Prompt::Tokens(ids) => {
                self.ids_in_vocabulary(ids)?;
                Ok(ids.to_vec())
            }
            Prompt::Chat(messages) => {
                if messages.is_empty() {
                    return Err(Error::invalid("the conversation has no messages"));
                }
                let messages: Vec<crate::chat::Message> = messages.iter().map(|m| crate::chat::Message::new(m.role, m.content)).collect();
                let r = crate::conv::Request { thinking: o.thinking, ..Default::default() };
                Ok(crate::conv::chat_prompt(self.chat.as_ref(), &self.tok, &messages, &r)?.0)
            }
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        let _ = self.remote.tx.send(Job::Stop);
        if let Some(t) = self.engine.take() {
            let _ = t.join();
        }
    }
}

/// A panic's words.
pub(crate) fn panic_words(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "a panic".to_string())
}

/// The command line `serve --users 1` would be given for MODEL and `options` (its level as its tag, `--context`), checked before a thread is started.
fn open_args(model: &str, o: &OpenOptions) -> Result<crate::args::Args, Error> {
    let mut name = model.trim().to_string();
    if name.is_empty() {
        return Err(Error::invalid("no model is named"));
    }
    if let Some(level) = o.level.as_deref() {
        if level.is_empty() || !level.bytes().all(|b| b.is_ascii_alphabetic()) {
            return Err(Error::invalid(format!("level {level:?}: a level's name, as `glyd levels` lists them")));
        }
        if let (_, Some(tag)) = crate::levels::split_tag(&name) {
            return Err(Error::invalid(format!("{name} names its level already (:{tag}), and options name {level}: give it once")));
        }
        name = format!("{name}:{level}");
    }
    // (a server's plan, of one sequence: its keys and values in the scheduler's pools, as `serve --users 1` plans them; `run`'s plan is of an engine that
    // answers by itself)
    let mut a = crate::args::Args { pos: vec!["serve".to_string(), name], flags: vec![("users".to_string(), Some("1".to_string()))] };
    match o.context {
        Some(0) => return Err(Error::invalid("a context of 0 tokens")),
        Some(n) => a.flags.push(("context".to_string(), Some(n.to_string()))),
        None => {}
    }
    if let Some(d) = o.device.filter(|d| *d < 0) {
        return Err(Error::invalid(format!("device {d}: a GPU's number, 0 or more")));
    }
    Ok(a)
}

/// The model's thread: MODEL's name made a directory (a short name, a GGUF file, a quantized checkpoint, as the command line makes it), loaded as `serve`
/// loads it, then its scheduler until the model is closed. The load is watched (src/load_watch.rs): its stages and bytes are told to the opening thread,
/// and it stops where that thread says (`cancel`).
fn load_and_serve(mut args: crate::args::Args, device: Option<i32>, cancel: Arc<AtomicBool>, tell: Sender<Heard>) {
    Context::serve_here(Context::new());
    let _ = tell.send(Heard::Progress(LoadProgress { stage: LoadStage::Files, bytes_done: 0, bytes_total: 0 }));
    let (loading, taken) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicU64::new(0)));
    let watcher = {
        let (t, c, l, k) = (tell.clone(), cancel.clone(), loading.clone(), taken.clone());
        let mut last: Option<(LoadStage, u64)> = None;
        Box::new(move |step: Step, done: u64, total: u64| {
            if !l.load(Relaxed) {
                return true;
            }
            let stage = match step {
                Step::Files => LoadStage::Files,
                Step::Gpu => LoadStage::Weights,
            };
            if stage == LoadStage::Weights {
                k.store(done, Relaxed);
            }
            // (at each hundredth of the stage's bytes; where the total is not known, each 64 MiB)
            let mark = if total > 0 { done.saturating_mul(100) / total } else { done >> 26 };
            if last != Some((stage, mark)) {
                last = Some((stage, mark));
                if t.send(Heard::Progress(LoadProgress { stage, bytes_done: done, bytes_total: total })).is_err() {
                    return false;
                }
            }
            !c.load(Relaxed)
        })
    };
    let fail = |why: String| {
        let _ = tell.send(Heard::Failed(why));
    };
    load_watch::watching(device, watcher, || {
        let ui = std::cell::RefCell::new(crate::ui::Ui::silent());
        if let Err(e) = crate::models::resolve_args(&mut args) {
            return fail(e);
        }
        for quantized in [false, true] {
            let made = match quantized {
                false => crate::gguf::resolve(&args.pos[1], &|_| {}, false),
                true => crate::quantized::resolve_for(&args, &args.pos[1], &|_| {}, false),
            };
            match made {
                Ok(Some(dir)) => args.pos[1] = dir,
                Ok(None) => {}
                Err(r) => return fail(refusal_words(&r)),
            }
        }
        let (mut e, tok, chat, defaults, vocab) = match crate::cli::load_for_library(&args, &ui) {
            Ok(x) => x,
            Err(r) => return fail(refusal_words(&r)),
        };
        let capacity = e.capacity();
        let (users, step) = match e.as_step(1) {
            Ok(Some(s)) => s,
            Ok(None) => return fail("this model is not a scheduler's step: the library runs it as `glyd serve` does, and it does not".to_string()),
            Err(err) => return fail(err.msg),
        };
        // (stopped after its last allocation: let go here, before it is handed over)
        if cancel.load(Relaxed) || load_watch::stopped() {
            return fail(load_watch::STOPPED.to_string());
        }
        loading.store(false, Relaxed);
        let window = step.window().min(capacity);
        let vocab = if vocab > 0 { vocab } else { tok.vocab_size() };
        serve(step, users, Loaded { tx: channel().0, window, tok, chat, defaults, vocab, bytes: taken.load(Relaxed) }, &tell);
    });
}

/// The scheduler of `step` for up to `users` sequences on this thread (the model's), its caller told it is ready with `l` (its jobs' sender made here), then
/// the jobs until the model is closed.
fn serve<B: ModelStep>(step: B, users: usize, mut l: Loaded, tell: &Sender<Heard>) {
    let rt = Context::current();
    let mut sched = Sched::new(step, users);
    sched.set_context(rt.clone());
    // (a reply ends at the tokenizer's end token and at the chat template's end of turn too, as a served one does)
    sched.end_also(&l.tok.turn_ends(l.chat.as_ref()));
    let (tx, rx) = channel();
    l.tx = tx;
    if tell.send(Heard::Ready(Box::new(l))).is_err() {
        return;
    }
    jobs(&mut sched, &rx, &rt);
}

/// The scheduler's rounds and, between them, the jobs that come (a sequence, the model's close), until `Job::Stop` or every sender is gone. An error of a
/// step ends the sequences it ran with it; the GPU's memory taken by another program makes them wait and run again; an error after which the GPU's context
/// is not to be used ends the thread (a later reply is refused: the engine is not running).
fn jobs<B: ModelStep>(sched: &mut Sched<B>, rx: &Receiver<Job>, rt: &Context) {
    loop {
        let mut next = if sched.idle() {
            match rx.recv() {
                Ok(j) => Some(j),
                Err(_) => return,
            }
        } else {
            sched.next_job(rx)
        };
        while let Some(job) = next.take() {
            match job {
                Job::Seq(s) => sched.submit(s),
                Job::Stop => {
                    sched.fail(&crate::ffi::Error("the model was closed".to_string()));
                    return;
                }
                _ => {}
            }
            next = rx.try_recv().ok();
        }
        if sched.spare().is_some() {
            continue;
        }
        if let Err(err) = sched.tick() {
            if err.out_of_memory() && !err.sticky() {
                sched.squeeze(&err);
                continue;
            }
            rt.fail(&err.to_string());
            sched.fail(&err);
            if err.sticky() {
                return;
            }
        }
    }
}

#[cfg(test)]
impl Model {
    /// A model of `step` (a test's CPU model), as `open` makes one of a loaded engine: its scheduler on a thread of its own.
    pub(crate) fn over_step<B: ModelStep + Send + 'static>(step: B, tok: Tok, chat: Option<Chat>, defaults: Params, vocab: usize) -> Model {
        let (tell, heard) = channel();
        let thread = std::thread::spawn(move || {
            Context::serve_here(Context::new());
            let window = step.window();
            serve(step, 1, Loaded { tx: channel().0, window, tok, chat, defaults, vocab, bytes: 0 }, &tell);
        });
        match heard.recv() {
            Ok(Heard::Ready(l)) => Model::of(*l, thread),
            _ => panic!("the model's thread did not start"),
        }
    }
}

#[cfg(test)]
mod tests;
