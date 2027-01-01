//! A model split across several GPUs in one machine (GLY-300 part 1): each GPU runs a stage of the layers (`Stage`) on a thread of its own, which
//! holds that stage's engine (`Dyn::new_stage`: its layers' matrices, caches and states, the embedding on the first, the head on the last). A pass
//! goes stage by stage; the rows' slots (the residual and what the next layer reads) are handed over through host memory, not copied between the
//! GPUs (some machines' direct copies are not to be trusted). A draft head of the model drafts on the last stage (src/dynamic/head.rs): a round's
//! drafts there, its verify pass through every stage (`Dyn::verify_rows`), every stage gone back to the drafts kept (`Dyn::rewind`), the head again
//! on the kept rows there; the tokens are the steps' one at a time, as on one GPU.
//!
//! A pass's work goes through the stages as a queue (`Split::pass`, #197): a prompt's chunk, or a sequence's decode row, is a job; each stage takes its
//! jobs in order, and hands each one's rows to the next stage as soon as it is done with it, then starts its next job at once, so the stages work at the
//! same time on different jobs. At most a job a stage and one more are in the queue at once (`QUEUED`): a slow stage holds the ones before it back, and
//! the rows in flight stay bounded. A decode step of one sequence is one job, one round trip through the stages.
//!
//! The stages hold several sequences where the scheduler asks for them (#614, `ModelStep::slots`): each stage's engine holds each sequence's keys, values
//! and states (`Dyn::add_seqs`), a job names its sequence (`Dyn::select`), and a decode step of several sequences is a job a sequence, queued through the
//! stages one after another, the last stage keeping each row's head output in its place among the step's rows, as one GPU's step of rows one at a time
//! does (`Dyn::decode_rows`): each sequence's reply is its reply alone. Two or more stages on one GPU are what a machine with one GPU checks this on
//! (`splitcheck`: every stage on GPU 0, each its own thread and stream, the hand-over through host memory as on several).

use super::{Dyn, HeadOut, ModelDesc, Opts, Stage};
use crate::ffi::{err, Error, Result};
use crate::runtime::config::ModelConfig;
use crate::sched::Sample;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender};

enum Cmd {
    /// Sequence `slot` empty again (its tokens none, its states zeroed).
    Reset(usize),
    /// Rows of sequence `slot` through the stage; `chunk`: a prompt's chunk (the stage that drafts runs its head on its rows too). The last stage, where `head`,
    /// reads the row's sample after its pass and, where `keep` says, moves the head's row to that row of the head's (a step of several sequences' rows).
    Rows {
        slot: usize,
        tokens: Vec<u32>,
        at: usize,
        io: Vec<u16>,
        head: bool,
        chunk: bool,
        keep: Option<usize>,
    },
    /// Room for `n` sequences: the head's rows for `n` on the last stage (`Dyn::set_head_rows`), the keys, values and states of `n - 1` more (`Dyn::add_seqs`).
    Seqs(usize),
    /// The last stage's head rows are a step's `n` rows (their candidates and sums made afresh when asked).
    Fresh(usize),
    /// A round's verify pass through the stage (the head on every row on the last).
    Verify {
        tokens: Vec<u32>,
        at: usize,
        io: Vec<u16>,
    },
    /// The drafting stage's drafts after a token (or the ones given, after its head's own first pass).
    Drafts {
        last: u32,
        given: Option<Vec<u32>>,
    },
    /// The last pass's head on its last rows (each row's greedy token and logit; its logits where asked).
    HeadOut {
        rows: usize,
        whole: bool,
    },
    Rewind(usize),
    /// The drafting stage's head again on a round's kept rows.
    HeadAgain {
        at: usize,
        kept: usize,
        next: Vec<u32>,
    },
    Drafting,
    Sample,
    Logits,
    Logprob(f32),
    /// A question of the last pass's head rows, answered on the last stage's GPU as one GPU's step answers it (`RowAsk`).
    Row(RowAsk),
    /// Exact replies: whether this stage's layers are held the batched way (`Dyn::exact_part`), and the way every stage takes (`Dyn::take_exact_part`).
    ExactPart,
    TakeExact(bool),
    Describe,
    /// Sequence `slot`'s prompt and its images (`Dyn::set_images`): the first stage runs the tower over them, each stage turns its rows by their positions.
    Images(usize, Vec<u32>, Vec<std::sync::Arc<crate::vision::Image>>),
    /// Where a prompt's images lie.
    Places,
}

enum Out {
    Done(Result<()>),
    Rows(Result<Vec<u16>>),
    /// A job's rows for the next stage, and on the last stage the row's sample where it ran the head.
    Passed(Result<(Vec<u16>, Option<Sample>)>),
    Tokens(Result<Vec<u32>>),
    Head(Result<HeadOut>),
    Flag(bool),
    Sample(Result<Sample>),
    Logits(Result<Vec<f32>>),
    Logprob(Result<f32>),
    Row(RowGot),
    Text(String),
    Places(Option<crate::vision::Places>),
}

struct Worker {
    tx: Option<Sender<Cmd>>,
    rx: Receiver<Out>,
    h: Option<std::thread::JoinHandle<()>>,
}

/// Builds a stage's engine on the GPU of the options it is given.
pub type MakeStage = std::sync::Arc<dyn Fn(Stage, &Opts) -> Result<Dyn> + Send + Sync>;

pub struct Split {
    w: Vec<Worker>,
    /// Tokens in the cache (sequence 0's: a reply alone's, `prefill` and `step`).
    pub n: usize,
    /// The tokens of each other sequence the stages hold (`Cmd::Seqs`): sequence k's at k - 1.
    more: Vec<usize>,
    /// The sequences the plan holds (`Gen::take_plan`): the scheduler's step holds no more (none: a check's, as many as it asks).
    planned: Option<usize>,
    ctx: usize,
    chunk: usize,
    eos: Vec<i64>,
    /// The last stage drafts with a head of the model (`spec_round`).
    drafting: bool,
    /// Its drafting rounds, the tokens they drafted and those kept.
    rounds_n: [u64; 3],
    /// The images of the next reply's prompt (`Gen::see`).
    next: Vec<std::sync::Arc<crate::vision::Image>>,
    /// Where a prompt's images lie, as the first stage says; None: the model reads none.
    places: Option<crate::vision::Places>,
}

fn gone() -> Error {
    Error("a GPU stage's thread ended".into())
}

/// A job of a pass through the stages (`Split::pass`): sequence `slot`'s `tokens` from position `at`, a prompt's chunk where `chunk`; the head on its last row
/// where `head`, the row then kept at row `keep` of the head's where given.
struct Job {
    slot: usize,
    tokens: Vec<u32>,
    at: usize,
    head: bool,
    chunk: bool,
    keep: Option<usize>,
}

/// The most jobs a pass has had in flight at once since the process began (`Split::pass`): a check reads that its stages worked at the same time.
pub static IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The jobs in flight at once (`Split::pass`): one a stage and one more queued; a development build's GLYD_SPLIT_QUEUE=0 holds every job to the stages one
/// after another (a job through every stage before the next begins), to compare.
fn queued(stages: usize) -> usize {
    match crate::tune!("GLYD_SPLIT_QUEUE").as_deref() {
        Some("0") => 1,
        _ => stages + 1,
    }
}

/// A stage's job (`Cmd::Rows`) on its engine: the sequence's rows through it, and where it is the last and runs the head, the row's sample and its place.
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_job(
    e: &mut Dyn,
    slot: usize,
    tokens: &[u32],
    at: usize,
    io: &mut Vec<u16>,
    head: bool,
    chunk: bool,
    keep: Option<usize>,
) -> Result<Option<Sample>> {
    e.select(slot)?;
    if chunk {
        e.stage_chunk(tokens, at, io, head as usize)?;
    } else {
        e.stage_rows(tokens, at, io, head as usize)?;
    }
    if !(head && e.stage.last) {
        return Ok(None);
    }
    let s = e.read_sample()?;
    if let Some(row) = keep.filter(|&r| r > 0) {
        e.move_head_rows(row, 1)?;
    }
    Ok(Some(s))
}

impl Split {
    /// The model of `dir` described by `d`, its layers cut before each of `cuts` (ascending, inside 1..layers), stage k on GPU `devices[k]`
    /// (one more device than cuts; a device may repeat: two stages on one GPU check the hand-over on a machine with one).
    pub fn new(dir: &Path, d: ModelDesc, cuts: &[usize], devices: &[i32], o: &Opts) -> Result<Split> {
        let (nl, eos, dir, m) = (d.layers.len(), d.eos.clone(), dir.to_path_buf(), std::sync::Arc::new(ModelConfig::load(dir)?));
        Split::with(nl, eos, cuts, devices, o, std::sync::Arc::new(move |st: Stage, o: &Opts| Dyn::new_stage(&dir, &m, d.clone(), None, st, o)))
    }

    /// A model of `nl` layers whose stage `make` builds on the GPU of the options it is given (a loader of the dynamic route's: `StageLoad`).
    pub fn with(nl: usize, eos: Vec<i64>, cuts: &[usize], devices: &[i32], o: &Opts, make: MakeStage) -> Result<Split> {
        if devices.len() != cuts.len() + 1 || cuts.windows(2).any(|w| w[0] >= w[1]) || cuts.iter().any(|&c| c == 0 || c >= nl) {
            return err(format!("cuts {cuts:?} over {nl} layers on GPUs {devices:?}: ascending cuts inside the layers, one GPU more than cuts"));
        }
        let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(nl)).collect();
        let mut w = Vec::new();
        // (each stage's step watched by the step watchdog of the model this thread serves: server/watchdog.rs)
        let rt = crate::runtime::context::Context::current();
        for (k, &device) in devices.iter().enumerate() {
            let st = Stage { layers: (bounds[k], bounds[k + 1]), first: k == 0, last: k + 1 == devices.len() };
            let timer = rt.watch.stage(k, devices.len(), device, st.layers);
            let (tx, crx) = channel::<Cmd>();
            let (otx, rx) = channel::<Out>();
            let (make, mut o) = (make.clone(), o.clone());
            o.device = device;
            let h = std::thread::Builder::new()
                .name(format!("glyd-stage-{k}"))
                .spawn(move || {
                    // (the stage's engine lives and dies on this thread: its GPU context is this thread's)
                    let mut e = match make(st, &o) {
                        Ok(e) => e,
                        Err(x) => {
                            let _ = otx.send(Out::Done(Err(x)));
                            return;
                        }
                    };
                    let _ = otx.send(Out::Done(Ok(())));
                    while let Ok(c) = crx.recv() {
                        // (the stage's step, timed while it runs: the watchdog names this stage where it passes the bound)
                        let step = timer.step();
                        let out = match c {
                            Cmd::Reset(slot) => Out::Done(e.select(slot).and_then(|_| e.reset())),
                            Cmd::Rows { slot, tokens, at, mut io, head, chunk, keep } => {
                                Out::Passed(stage_job(&mut e, slot, &tokens, at, &mut io, head, chunk, keep).map(|s| (io, s)))
                            }
                            Cmd::Seqs(n) => Out::Done((|| {
                                if e.stage.last {
                                    e.set_head_rows(n)?;
                                }
                                e.add_seqs(n.saturating_sub(e.seqs().0))
                            })()),
                            Cmd::Fresh(n) => {
                                e.cands.fresh(n);
                                Out::Done(Ok(()))
                            }
                            Cmd::Verify { tokens, at, mut io } => Out::Rows(e.verify_rows(&tokens, at, &mut io, tokens.len()).map(|_| io)),
                            Cmd::Drafts { last, given } => Out::Tokens(e.stage_drafts(last, given.as_deref())),
                            Cmd::HeadOut { rows, whole } => Out::Head(e.head_out(rows, whole)),
                            Cmd::Rewind(keep) => Out::Done(e.rewind(keep)),
                            Cmd::HeadAgain { at, kept, next } => Out::Done(e.stage_head_again(at, kept, &next)),
                            Cmd::Drafting => Out::Flag(e.drafts_with_head()),
                            Cmd::Sample => Out::Sample(e.sample()),
                            Cmd::Logits => Out::Logits(e.logits()),
                            Cmd::Logprob(l) => Out::Logprob(e.logprob(l)),
                            Cmd::Row(a) => Out::Row(row_ask(&mut e, a)),
                            Cmd::ExactPart => match e.exact_part() {
                                Ok(b) => Out::Flag(b),
                                Err(x) => Out::Done(Err(x)),
                            },
                            Cmd::TakeExact(b) => {
                                e.take_exact_part(b);
                                Out::Done(Ok(()))
                            }
                            Cmd::Describe => Out::Text(e.describe()),
                            Cmd::Places => Out::Places(e.vis.as_ref().map(|v| v.places())),
                            Cmd::Images(slot, prompt, images) => Out::Done(e.select(slot).and_then(|_| e.set_images(&prompt, &images))),
                        };
                        drop(step);
                        if otx.send(out).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|x| Error(format!("a GPU stage's thread: {x}")))?;
            w.push(Worker { tx: Some(tx), rx, h: Some(h) });
        }
        // (the stages load at once, a thread each)
        for wk in &w {
            match wk.rx.recv() {
                Ok(Out::Done(r)) => r?,
                _ => return Err(gone()),
            }
        }
        let mut s = Split {
            w,
            n: 0,
            more: Vec::new(),
            planned: None,
            ctx: o.ctx.div_ceil(16) * 16,
            chunk: o.chunk.max(1),
            eos,
            drafting: false,
            rounds_n: [0; 3],
            next: Vec::new(),
            places: None,
        };
        let last = s.w.len() - 1;
        s.drafting = matches!(s.ask(last, Cmd::Drafting)?, Out::Flag(true));
        if let Out::Places(p) = s.ask(0, Cmd::Places)? {
            s.places = p;
        }
        Ok(s)
    }

    fn ask(&self, k: usize, c: Cmd) -> Result<Out> {
        self.w[k].tx.as_ref().ok_or_else(gone)?.send(c).map_err(|_| gone())?;
        self.w[k].rx.recv().map_err(|_| gone())
    }

    /// Exact replies (`rows::exact`): refused in words where a stage does not hold them, else the way every stage takes, the one the model takes whole on a GPU:
    /// the batched way where every stage's layers are held so (`Dyn::exact_part`).
    fn take_exact(&self) -> Result<()> {
        if !super::rows::exact() {
            return Ok(());
        }
        let mut batched = true;
        for k in 0..self.w.len() {
            match self.ask(k, Cmd::ExactPart)? {
                Out::Flag(b) => batched &= b,
                Out::Done(Err(x)) => return Err(x),
                _ => return Err(gone()),
            }
        }
        self.each(&|| Cmd::TakeExact(batched))
    }

    /// A command every stage runs in turn that returns nothing.
    fn each(&self, c: &dyn Fn() -> Cmd) -> Result<()> {
        for k in 0..self.w.len() {
            match self.ask(k, c())? {
                Out::Done(r) => r?,
                _ => return Err(gone()),
            }
        }
        Ok(())
    }

    /// The jobs through the stages as a queue (see the module's words): each stage takes its jobs in order and hands each one's rows to the next as soon as it
    /// is done, at most `queued` jobs in flight; each job's sample, where the last stage ran its head. A stage that fails a job fails the pass, after every job
    /// in flight has come back (no answer is left for a later question).
    fn pass(&self, jobs: Vec<Job>) -> Result<Vec<Option<Sample>>> {
        let (k, n) = (self.w.len(), jobs.len());
        let most = queued(k);
        let send = |s: usize, j: &Job, io: Vec<u16>| -> Result<()> {
            let c = Cmd::Rows { slot: j.slot, tokens: j.tokens.clone(), at: j.at, io, head: j.head, chunk: j.chunk, keep: j.keep };
            self.w[s].tx.as_ref().ok_or_else(gone)?.send(c).map_err(|_| gone())
        };
        let mut out = vec![None; n];
        // (the jobs sent and not answered, oldest first: a stage answers its own in the order they were sent, so the oldest is the next answer of its stage)
        let mut fifo = std::collections::VecDeque::new();
        let (mut next, mut ended, mut failed) = (0, 0, None);
        loop {
            while failed.is_none() && next < n && next - ended < most {
                match send(0, &jobs[next], Vec::new()) {
                    Ok(()) => fifo.push_back((0, next)),
                    Err(e) => failed = Some(e),
                }
                next += 1;
            }
            IN_FLIGHT.fetch_max(fifo.len(), std::sync::atomic::Ordering::Relaxed);
            let Some((s, j)) = fifo.pop_front() else { break };
            let got = match self.w[s].rx.recv() {
                Ok(Out::Passed(r)) => r,
                _ => Err(gone()),
            };
            match got {
                Ok((io, sample)) if failed.is_none() => {
                    if s + 1 == k {
                        out[j] = sample;
                        ended += 1;
                    } else if let Err(e) = send(s + 1, &jobs[j], io) {
                        failed = Some(e);
                    } else {
                        fifo.push_back((s + 1, j));
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    failed.get_or_insert(e);
                }
            }
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }

    /// A prompt of sequence `slot` after its `at` tokens, in chunks queued through the stages; the head on its last row where `head` (its sample).
    fn chunks(&self, slot: usize, tokens: &[u32], at: usize, head: bool) -> Result<Option<Sample>> {
        let pieces: Vec<&[u32]> = tokens.chunks(self.chunk).collect();
        let last = pieces.len().saturating_sub(1);
        let jobs = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| Job { slot, tokens: p.to_vec(), at: at + i * self.chunk, head: head && i == last, chunk: true, keep: None })
            .collect();
        Ok(self.pass(jobs)?.pop().flatten())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.each(&|| Cmd::Reset(0))?;
        self.n = 0;
        Ok(())
    }

    /// The sequences the stages hold (`Cmd::Seqs`).
    pub fn seqs(&self) -> usize {
        1 + self.more.len()
    }

    /// Room for `n` sequences on every stage (more than one: not where the last stage drafts with a head of the model, whose rounds are one sequence's).
    fn hold(&mut self, n: usize) -> Result<()> {
        if n <= self.seqs() || self.drafting {
            return Ok(());
        }
        self.each(&|| Cmd::Seqs(n))?;
        self.more.resize(n - 1, 0);
        Ok(())
    }

    /// Sequence `slot`'s tokens in the cache.
    fn held_of(&self, slot: usize) -> usize {
        if slot == 0 {
            self.n
        } else {
            self.more.get(slot - 1).copied().unwrap_or(0)
        }
    }

    fn set_held(&mut self, slot: usize, n: usize) {
        if slot == 0 {
            self.n = n;
        } else if let Some(x) = self.more.get_mut(slot - 1) {
            *x = n;
        }
    }

    /// The sequence begins with `prompt`, whose images are `images` in order (none: a text): every stage told before its first chunk, the first running the
    /// tower as the chunks reach their rows (src/dynamic/images.rs). A model with no vision tower refuses images in words.
    pub fn set_images(&self, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        self.set_images_of(0, prompt, images)
    }

    /// `set_images` of sequence `slot`.
    fn set_images_of(&self, slot: usize, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        self.each(&|| Cmd::Images(slot, prompt.to_vec(), images.to_vec()))
    }

    /// Whether the last stage drafts with a head of the model (`spec_round`).
    pub fn drafting(&self) -> bool {
        self.drafting
    }

    /// One drafting round, as `Dyn::spec_round` runs it on one GPU: from `last` (the token after the cache's, not in it yet) the last stage's head drafts
    /// (or `given` stand for its drafts), every stage runs `last` and them as one verify pass (each row a step's), the drafts are kept up to the model's first
    /// disagreement and its own token there (greedy) or each by `sampler`, every stage goes back to the rows kept and the head runs again on them. The tokens
    /// returned (1 to k + 1) are what steps would give one by one; the cache then holds `last` and the kept drafts.
    pub fn spec_round_with(&mut self, last: u32, given: Option<&[u32]>, sampler: Option<&mut crate::sampler::Sampler>) -> Result<Vec<u32>> {
        let (n0, end) = (self.n, self.w.len() - 1);
        let drafts = match self.ask(end, Cmd::Drafts { last, given: given.map(<[u32]>::to_vec) })? {
            Out::Tokens(r) => r?,
            _ => return Err(gone()),
        };
        let seq: Vec<u32> = std::iter::once(last).chain(drafts).collect();
        let mut io = Vec::new();
        for k in 0..self.w.len() {
            match self.ask(k, Cmd::Verify { tokens: seq.clone(), at: n0, io })? {
                Out::Rows(r) => io = r?,
                _ => return Err(gone()),
            }
        }
        let (rows, _) = self.head_out(seq.len(), false)?;
        let big: Vec<u32> = rows.iter().map(|r| r.0).collect();
        // (each draft's check made of its row on the last stage's GPU, as one GPU's)
        let (out, kept) = super::accept(&seq, &big, &mut Last(&*self), sampler)?;
        self.each(&|| Cmd::Rewind(kept + 1))?;
        let next: Vec<u32> = seq[1..=kept].iter().copied().chain(out.last().copied()).collect();
        match self.ask(end, Cmd::HeadAgain { at: n0, kept, next })? {
            Out::Done(r) => r?,
            _ => return Err(gone()),
        }
        self.n = n0 + kept + 1;
        for (c, v) in self.rounds_n.iter_mut().zip([1, seq.len() - 1, kept]) {
            *c += v as u64;
        }
        Ok(out)
    }

    /// `spec_round_with` of the head's own drafts.
    pub fn spec_round(&mut self, last: u32, sampler: Option<&mut crate::sampler::Sampler>) -> Result<Vec<u32>> {
        self.spec_round_with(last, None, sampler)
    }

    /// The last pass's head on its last `rows` rows (the last stage's `Dyn::head_out`): each row's greedy token and logit, and where `words` the rows' logits.
    pub fn head_out(&self, rows: usize, whole: bool) -> Result<HeadOut> {
        match self.ask(self.w.len() - 1, Cmd::HeadOut { rows, whole })? {
            Out::Head(r) => r,
            _ => Err(gone()),
        }
    }

    /// The prompt after the tokens already in the cache, in chunks; the token that follows it.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Sample> {
        if tokens.is_empty() {
            return err("an empty prompt");
        }
        if self.n + tokens.len() + 1 > self.ctx {
            return err(format!("{} tokens and {} more, where the cache holds {}", self.n, tokens.len(), self.ctx));
        }
        self.chunks(0, tokens, self.n, true)?;
        self.n += tokens.len();
        self.sample()
    }

    /// One token through the model; the token after it.
    pub fn step(&mut self, token: u32) -> Result<Sample> {
        if self.n + 1 > self.ctx {
            return err("the cache is full");
        }
        self.pass(vec![Job { slot: 0, tokens: vec![token], at: self.n, head: true, chunk: false, keep: None }])?;
        self.n += 1;
        self.sample()
    }

    fn sample(&self) -> Result<Sample> {
        match self.ask(self.w.len() - 1, Cmd::Sample)? {
            Out::Sample(r) => r,
            _ => Err(gone()),
        }
    }

    /// The last pass's logits (the last stage's).
    pub fn logits(&self) -> Result<Vec<f32>> {
        match self.ask(self.w.len() - 1, Cmd::Logits)? {
            Out::Logits(r) => r,
            _ => Err(gone()),
        }
    }

    /// A question of the last pass's head rows, put to the last stage (`row_ask`); None where its thread is gone.
    fn ask_row(&self, a: RowAsk) -> Option<RowGot> {
        match self.ask(self.w.len() - 1, Cmd::Row(a)) {
            Ok(Out::Row(g)) => Some(g),
            _ => None,
        }
    }

    /// The log-probability of the last pass's `logit` (the last stage's, on its GPU).
    pub fn logprob(&self, logit: f32) -> Result<f32> {
        match self.ask(self.w.len() - 1, Cmd::Logprob(logit))? {
            Out::Logprob(r) => r,
            _ => Err(gone()),
        }
    }

    pub fn describe(&self) -> String {
        (0..self.w.len())
            .map(|k| match self.ask(k, Cmd::Describe) {
                Ok(Out::Text(t)) => format!("stage {k}: {t}"),
                _ => format!("stage {k}: gone"),
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    pub fn capacity(&self) -> usize {
        self.ctx
    }

    pub fn eos(&self) -> &[i64] {
        &self.eos
    }
}

impl Drop for Split {
    fn drop(&mut self) {
        // (closing a stage's channel ends its loop; its engine is freed on its own thread)
        for wk in &mut self.w {
            wk.tx = None;
        }
        for wk in &mut self.w {
            if let Some(h) = wk.h.take() {
                let _ = h.join();
            }
        }
    }
}

/// A model on one GPU, or split across several: what a check or a caller runs either way.
pub enum Run {
    One(Dyn),
    Split(Split),
    /// Every layer across the GPUs (src/dynamic/tp.rs).
    Tp(super::tp::Tp),
}

impl Run {
    /// Whether its replies are guessed ahead by a draft model or a head of the model.
    pub fn drafts(&self) -> bool {
        match self {
            Run::One(e) => e.drafting(),
            Run::Split(e) => e.drafting(),
            Run::Tp(_) => false,
        }
    }

    /// One GPU where `cuts` is empty, else `Split::with`'s stages (`devices`: one more than cuts; a device may repeat), each made by `make`.
    pub fn new(nl: usize, eos: Vec<i64>, cuts: &[usize], devices: &[i32], o: &Opts, make: MakeStage) -> Result<Run> {
        if cuts.is_empty() {
            let mut o = o.clone();
            o.device = devices.first().copied().unwrap_or(o.device);
            return Ok(Run::One(make(Stage::whole(nl), &o)?));
        }
        Ok(Run::Split(Split::with(nl, eos, cuts, devices, o, make)?))
    }
    pub fn describe(&self) -> String {
        match self {
            Run::One(e) => e.describe(),
            Run::Split(e) => e.describe(),
            Run::Tp(e) => e.describe(),
        }
    }
    pub fn prefill(&mut self, t: &[u32]) -> Result<Sample> {
        match self {
            Run::One(e) => e.prefill(t),
            Run::Split(e) => e.prefill(t),
            Run::Tp(e) => e.prefill(t),
        }
    }
    pub fn step(&mut self, t: u32) -> Result<Sample> {
        match self {
            Run::One(e) => e.step(t),
            Run::Split(e) => e.step(t),
            Run::Tp(e) => e.step(t),
        }
    }
    pub fn logits(&self) -> Result<Vec<f32>> {
        match self {
            Run::One(e) => e.logits(),
            Run::Split(e) => e.logits(),
            Run::Tp(e) => e.logits(),
        }
    }
    pub fn reset(&mut self) -> Result<()> {
        match self {
            Run::One(e) => e.reset(),
            Run::Split(e) => e.reset(),
            Run::Tp(e) => e.reset(),
        }
    }
    /// The next prompt's images, after `reset` (`Dyn::set_images`; a split's every stage, `Split::set_images`); every layer across GPUs reads none yet.
    pub fn set_images(&mut self, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        match self {
            Run::One(e) => e.set_images(prompt, images),
            Run::Split(e) => e.set_images(prompt, images),
            Run::Tp(_) if images.is_empty() => Ok(()),
            Run::Tp(_) => err("a model with every layer across GPUs reads no images yet"),
        }
    }
}

/// `--tp GPU,..` of a command line: every layer across those GPUs (a GPU may repeat: places on one GPU check the gathers), or none.
pub fn tp_args(a: &crate::args::Args) -> Result<Option<Vec<i32>>> {
    a.flag("tp").map(|v| v.split(',').map(|x| x.trim().parse::<i32>().map_err(|_| Error(format!("--tp {v}: GPU numbers")))).collect()).transpose()
}

/// `--split CUT,..` and `--devices GPU,..` of a command line: the cuts (none: one GPU) and the devices (one more than the cuts; GPU 0 for each where not given).
pub fn split_args(a: &crate::args::Args) -> Result<(Vec<usize>, Vec<i32>)> {
    let num = |v: &str, what: &str| -> Result<Vec<i64>> {
        v.split(',').map(|x| x.trim().parse::<i64>().map_err(|_| Error(format!("--{what} {v}: numbers")))).collect()
    };
    let cuts: Vec<usize> = match a.flag("split") {
        Some(v) => num(v, "split")?.into_iter().map(|x| x as usize).collect(),
        None => Vec::new(),
    };
    let devices: Vec<i32> = match a.flag("devices") {
        Some(v) => num(v, "devices")?.into_iter().map(|x| x as i32).collect(),
        None => vec![0; cuts.len() + 1],
    };
    Ok((cuts, devices))
}

impl Split {
    /// A reply as `Dyn::reply` gives one (drafted a round at a time where the last stage drafts); a sampled token from the last stage's logits row on the host.
    pub(super) fn reply(&mut self, prompt: &[u32], o: &crate::sched::Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, crate::sched::Finish)> {
        use crate::sched::Finish;
        if prompt.is_empty() || prompt.len() + 1 > self.ctx {
            return err(format!("{} prompt tokens, where the context holds {}", prompt.len(), self.ctx));
        }
        self.reset()?;
        // (the prompt's images, where `see` gave them for this reply: none for a reply it did not)
        let images = std::mem::take(&mut self.next);
        self.set_images(prompt, &images)?;
        let greedy = o.params.greedy();
        let mut sampler = crate::sampler::Sampler::new(o.params.clone(), prompt);
        // (a drawn token: from what the last stage's GPU makes of the pass's head row, the request's changes put on it first, as one GPU's: `sched::draw_row`)
        let draw = |e: &Split, sampler: &mut crate::sampler::Sampler| crate::sched::draw_row(&mut Last(e), 0, sampler).map(|x| x.0);
        self.ask_row(RowAsk::Procs(vec![sampler.proc()]));
        let mut s = self.prefill(prompt)?;
        let mut out = Vec::new();
        if self.drafting {
            // drafted: the model's tokens a round at a time (the last of a round is not in the cache yet: the next round starts from it)
            let first = if greedy { s.token } else { draw(self, &mut sampler)? };
            let mut pending = std::collections::VecDeque::from([first]);
            while let Some(tok) = pending.pop_front() {
                if !o.ignore_eos && (self.eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok)) {
                    return Ok((out, Finish::Stop));
                }
                out.push(tok);
                if !each(tok) {
                    return Ok((out, Finish::Stopped));
                }
                if out.len() >= o.max_new || self.n + 1 > self.ctx {
                    return Ok((out, Finish::Length));
                }
                if pending.is_empty() {
                    pending.extend(self.spec_round(tok, if greedy { None } else { Some(&mut sampler) })?);
                }
            }
        }
        loop {
            let tok = if greedy { s.token } else { draw(self, &mut sampler)? };
            if !o.ignore_eos && (self.eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok)) {
                return Ok((out, Finish::Stop));
            }
            out.push(tok);
            if !each(tok) {
                return Ok((out, Finish::Stopped));
            }
            if out.len() >= o.max_new || self.n + 1 > self.ctx {
                return Ok((out, Finish::Length));
            }
            self.ask_row(RowAsk::Procs(vec![sampler.proc()]));
            s = self.step(tok)?;
        }
    }
}

/// A question of a pass's head rows that a stage's engine answers on its GPU (a split's last stage, a group's first GPU: `row_ask`), each as one GPU's scheduler step asks it
/// (`ModelStep`'s methods of these names): its candidates (the row the draw sees, the model's), the model's sum of exponentials, whether the candidates are of the row the draw
/// sees, the request's changes for the next pass's rows (`Procs`) or made again on a row (`Remake`), a draw's total, bins and tokens of a query, a token's logit, the row, the
/// logits of some tokens.
pub(super) enum RowAsk {
    Top(usize),
    TopRaw(usize),
    Mass(usize, f32),
    Processed(usize),
    Procs(Vec<Option<crate::sampler::Proc>>),
    Remake(usize, Option<crate::sampler::Proc>),
    Total(usize, f32, f32),
    Bins(usize, crate::sampler::Query),
    Tokens(usize, crate::sampler::Query, usize),
    Logits(usize),
    Gather(usize, Vec<u32>),
}

pub(super) enum RowGot {
    Cands(Option<Vec<(u32, f32)>>),
    Sum(Option<f64>),
    Flag(bool),
    Total(Option<u64>),
    Bins(Option<crate::sampler::Bins>),
    Row(Result<Vec<f32>>),
    Gathered(Result<Vec<(u32, f32)>>),
}

/// `a` answered by a stage's engine (its thread's), as its scheduler's step answers it.
pub(super) fn row_ask(e: &mut Dyn, a: RowAsk) -> RowGot {
    use crate::sched::ModelStep as M;
    match a {
        RowAsk::Top(r) => RowGot::Cands(M::top(e, r)),
        RowAsk::TopRaw(r) => RowGot::Cands(M::top_raw(e, r)),
        RowAsk::Mass(r, t) => RowGot::Sum(M::mass(e, r, t)),
        RowAsk::Processed(r) => RowGot::Flag(M::processed(e, r)),
        RowAsk::Procs(p) => {
            M::procs(e, p);
            RowGot::Flag(true)
        }
        RowAsk::Remake(r, p) => RowGot::Flag(M::remake(e, r, p)),
        RowAsk::Total(r, m, t) => RowGot::Total(M::total(e, r, m, t)),
        RowAsk::Bins(r, q) => RowGot::Bins(M::bins(e, r, &q)),
        RowAsk::Tokens(r, q, cap) => RowGot::Cands(M::tokens(e, r, &q, cap)),
        RowAsk::Logits(r) => RowGot::Row(M::logits(e, r)),
        RowAsk::Gather(r, t) => RowGot::Gathered(M::gather(e, r, &t)),
    }
}

/// What answers a question of a pass's head rows on another thread's engine (a split's last stage, a group's first GPU).
pub(super) trait AsksRows {
    fn ask_rows(&self, a: RowAsk) -> Option<RowGot>;
}

impl AsksRows for Split {
    fn ask_rows(&self, a: RowAsk) -> Option<RowGot> {
        self.ask_row(a)
    }
}

/// The head rows of a split's last stage or a group's first GPU as the rows a draw reads (`sched::Rows`), each question answered on that engine's GPU.
pub(super) struct Last<'a, T: AsksRows>(pub(super) &'a T);

impl<T: AsksRows> Last<'_, T> {
    fn cands(&self, a: RowAsk) -> Option<Vec<(u32, f32)>> {
        match self.0.ask_rows(a) {
            Some(RowGot::Cands(c)) => c,
            _ => None,
        }
    }
    fn flag(&self, a: RowAsk) -> bool {
        matches!(self.0.ask_rows(a), Some(RowGot::Flag(true)))
    }
    pub(super) fn top_raw(&self, row: usize) -> Option<Vec<(u32, f32)>> {
        self.cands(RowAsk::TopRaw(row))
    }
    pub(super) fn mass(&self, row: usize, temperature: f32) -> Option<f64> {
        match self.0.ask_rows(RowAsk::Mass(row, temperature)) {
            Some(RowGot::Sum(m)) => m,
            _ => None,
        }
    }
    pub(super) fn procs(&self, procs: Vec<Option<crate::sampler::Proc>>) {
        self.0.ask_rows(RowAsk::Procs(procs));
    }
    pub(super) fn gather(&self, row: usize, tokens: &[u32]) -> Result<Vec<(u32, f32)>> {
        match self.0.ask_rows(RowAsk::Gather(row, tokens.to_vec())) {
            Some(RowGot::Gathered(r)) => r,
            _ => Err(gone()),
        }
    }
}

impl<T: AsksRows> crate::sched::Rows for Last<'_, T> {
    fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        self.cands(RowAsk::Top(row))
    }
    fn processed(&mut self, row: usize) -> bool {
        self.flag(RowAsk::Processed(row))
    }
    fn remake(&mut self, row: usize, proc: Option<crate::sampler::Proc>) -> bool {
        self.flag(RowAsk::Remake(row, proc))
    }
    fn total(&mut self, row: usize, max: f32, temperature: f32) -> Option<u64> {
        match self.0.ask_rows(RowAsk::Total(row, max, temperature)) {
            Some(RowGot::Total(t)) => t,
            _ => None,
        }
    }
    fn bins(&mut self, row: usize, q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        match self.0.ask_rows(RowAsk::Bins(row, *q)) {
            Some(RowGot::Bins(b)) => b,
            _ => None,
        }
    }
    fn tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>> {
        self.cands(RowAsk::Tokens(row, *q, cap))
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        match self.0.ask_rows(RowAsk::Logits(row)) {
            Some(RowGot::Row(r)) => r,
            _ => Err(gone()),
        }
    }
}

impl crate::conv::Gen for Run {
    fn capacity(&self) -> usize {
        match self {
            Run::One(e) => crate::conv::Gen::capacity(e),
            Run::Split(e) => e.capacity(),
            Run::Tp(e) => e.capacity(),
        }
    }
    fn reply(&mut self, prompt: &[u32], o: &crate::sched::Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, crate::sched::Finish)> {
        match self {
            Run::One(e) => crate::conv::Gen::reply(e, prompt, o, each),
            Run::Split(e) => {
                e.take_exact()?;
                e.reply(prompt, o, each)
            }
            Run::Tp(e) => {
                e.take_exact()?;
                e.reply(prompt, o, each)
            }
        }
    }
    fn held(&self) -> Option<crate::dev::Held> {
        match self {
            Run::One(e) => crate::conv::Gen::held(e),
            Run::Split(_) | Run::Tp(_) => None,
        }
    }
    /// What guesses ahead of the replies, on one GPU; the models of the others say theirs as they load.
    fn drafting(&self) -> Option<String> {
        match self {
            Run::One(e) => crate::conv::Gen::drafting(e),
            Run::Split(_) | Run::Tp(_) => None,
        }
    }
    /// One GPU: the engine's pools are the plan's (`Dyn::take_plan`); stages and layers across GPUs hold the plan's sequences at most (`as_step`), each its
    /// rings and states made when the scheduler asks for them.
    fn take_plan(&mut self, users: usize, kv: u64) {
        match self {
            Run::One(e) => e.take_plan(users, kv),
            Run::Split(e) => e.planned = Some(users.max(1)),
            Run::Tp(e) => e.planned = Some(users.max(1)),
        }
    }
    /// One GPU: the engine's adapters (src/dynamic/adapters.rs); stages and layers across GPUs serve none.
    fn adapt(&mut self, dir: &std::path::Path, m: &crate::runtime::config::ModelConfig, set: &[crate::lora::Adapter], pool: crate::lora::Pool) -> Result<()> {
        match self {
            Run::One(e) => e.adapt(dir, m, set, pool),
            Run::Split(_) | Run::Tp(_) if set.is_empty() => Ok(()),
            Run::Split(_) | Run::Tp(_) => {
                err("--lora: adapters are served on a model whole on one GPU, not one whose layers are cut over GPUs or split across a group of them")
            }
        }
    }
    /// The engine's own, on one GPU (a page's rows are read where the model is whole on one: src/dynamic/images.rs).
    fn look(&mut self, img: &crate::vision::Image) -> Result<()> {
        match self {
            Run::One(e) => e.look(img),
            Run::Split(_) | Run::Tp(_) => Ok(()),
        }
    }
    /// The engine's own images (src/dynamic/images.rs), on one GPU or cut into stages (the next reply's: `Split::reply` tells every stage); every layer across
    /// GPUs reads none yet.
    fn see(&mut self, images: Vec<std::sync::Arc<crate::vision::Image>>) -> Result<()> {
        match self {
            Run::One(e) => crate::conv::Gen::see(e, images),
            Run::Split(e) => {
                e.next = images;
                Ok(())
            }
            Run::Tp(_) if images.is_empty() => Ok(()),
            Run::Tp(_) => err("a model with every layer across GPUs reads no images yet"),
        }
    }
    /// One GPU: the engine's own step (src/dynamic/rows.rs); stages and layers across GPUs: a step of as many sequences as `users` asks, the plan's at most
    /// (`take_plan`; one where the model drafts with a head of its own, or keeps a sequence's data outside its rings and states); their slots empty (what a
    /// reply before this left in the cache is not a scheduler's sequence, which begins at its first token: `serve_rows` empties the executor's the same way).
    fn as_step(&mut self, users: usize) -> Result<Option<(usize, &mut dyn crate::sched::ModelStep)>> {
        match self {
            Run::One(e) => crate::conv::Gen::as_step(e, users),
            Run::Split(e) => {
                e.take_exact()?;
                e.hold(e.planned.map_or(users, |p| p.min(users)).max(1))?;
                for slot in 0..e.seqs() {
                    e.each(&|| Cmd::Reset(slot))?;
                    e.set_held(slot, 0);
                }
                let k = e.seqs();
                Ok(Some((k, self as &mut dyn crate::sched::ModelStep)))
            }
            Run::Tp(e) => {
                e.take_exact()?;
                e.hold(e.planned.map_or(users, |p| p.min(users)).max(1))?;
                for slot in 0..e.seqs() {
                    e.reset_slot(slot)?;
                }
                let k = e.seqs();
                Ok(Some((k, self as &mut dyn crate::sched::ModelStep)))
            }
        }
    }
}

impl Run {
    /// Exact replies (`rows::exact`; nothing without them): the way they are held taken, or a refusal in words, before the first pass of a run that no reply or
    /// scheduler's step makes ready (`Gen::reply`, `Gen::as_step`).
    #[cfg(feature = "dev")]
    pub(super) fn take_exact(&mut self) -> Result<()> {
        match self {
            Run::One(e) => e.take_exact_way(),
            Run::Split(e) => e.take_exact(),
            Run::Tp(e) => e.take_exact(),
        }
    }

    /// `f` of the rows a draw reads (a split's last stage, a group's first GPU); None on one GPU (its own step is the scheduler's).
    fn rows_of<R>(&mut self, f: impl FnOnce(&mut dyn crate::sched::Rows) -> R) -> Option<R> {
        match self {
            Run::Split(e) => Some(f(&mut Last(&*e))),
            Run::Tp(e) => Some(f(&mut Last(&*e))),
            Run::One(_) => None,
        }
    }

    /// The shape of a step that is one pass for all its sequences' rows, across the GPUs of a group that runs such steps (`Tp::together`); None: stages, one GPU
    /// (its own step is the scheduler's) and a group that keeps a pass a sequence.
    fn together(&self) -> Option<super::tp::Shape> {
        match self {
            Run::Tp(e) => e.together(),
            _ => None,
        }
    }

    /// Tokens in the cache of sequence `slot` (stages and layers across GPUs hold several; one GPU, as a step of this kind, one).
    fn held(&self, slot: usize) -> usize {
        match self {
            Run::One(e) => e.n,
            Run::Split(e) => e.held_of(slot),
            Run::Tp(e) => e.held_of(slot),
        }
    }
}

/// Stages or layers across GPUs as a scheduler's step (R4a #138: every model is served by `Sched`, none by a loop of its own): both hold as many sequences as
/// `as_step` made them room for (#614); a slot emptied at its sequence's end; a prompt in one call (the stages run it a chunk at a time, queued through them),
/// a token a sequence a decode step (the stages' jobs, one a sequence, queued), a draw read from the last stage's (the group's first GPU's) logits rows.
///
/// Across GPUs a step is one GPU's (`Tp::round`): the rows that decode and the prompts' chunks beside them in one pass of every GPU, as many as its shape says
/// (`Tp::together`). Where the group keeps a pass a sequence, a prompt is one call and a decode step a pass a sequence, as the stages'.
impl crate::sched::ModelStep for Run {
    fn window(&self) -> usize {
        crate::conv::Gen::capacity(self)
    }
    fn chunk(&self) -> usize {
        self.together().map_or_else(|| crate::conv::Gen::capacity(self), |s| s.chunk)
    }
    fn prefill_rows(&self) -> usize {
        self.together().map_or(1, |s| s.prompts)
    }
    fn prefill_together(&self) -> usize {
        self.together().map_or(usize::MAX, |s| s.short)
    }
    fn prefill_shared(&self) -> usize {
        self.together().map_or(0, |s| s.shared)
    }
    fn one_step(&self) -> bool {
        self.together().is_some_and(|s| s.one_step)
    }
    fn prompt_budget(&self, rows: usize) -> usize {
        self.together().map_or_else(|| self.chunk().saturating_sub(rows), |s| super::rows::prompt_budget(s.chunk, rows))
    }
    /// The rows that decode and the prompts' chunks in one pass of every GPU of the group, as one GPU's (`Dyn`'s).
    fn round(&mut self, rows: &[crate::sched::Row], jobs: &[crate::sched::PrefillJob]) -> Result<crate::sched::Samples> {
        match self {
            Run::Tp(e) if e.together().is_some() => e.round(rows, jobs),
            _ => err("a round of these stages or GPUs is a prompt pass and a decode step, not one step"),
        }
    }
    fn prefill_many(&mut self, jobs: &[crate::sched::PrefillJob]) -> Result<Vec<Option<Sample>>> {
        match self {
            Run::Tp(e) if e.together().is_some() => Ok(e.round(&[], jobs)?.1),
            _ => jobs.iter().map(|j| crate::sched::ModelStep::prefill(self, j.pages, j.start, j.tokens, j.last)).collect(),
        }
    }
    fn pages(&self) -> usize {
        0
    }
    fn slots(&self) -> Option<usize> {
        Some(match self {
            Run::Split(e) => e.seqs(),
            Run::Tp(e) => e.seqs(),
            Run::One(_) => 1,
        })
    }
    /// One GPU: its engine's context (it runs on this thread); stages and every layer across GPUs run on threads of their own, each its GPU's.
    fn make_current(&mut self) -> Result<()> {
        match self {
            Run::One(e) => e.dev.make_current(),
            _ => Ok(()),
        }
    }
    fn eos(&self) -> Vec<i64> {
        match self {
            Run::One(e) => e.desc().eos.clone(),
            Run::Split(e) => e.eos().to_vec(),
            Run::Tp(e) => e.eos().to_vec(),
        }
    }
    /// As one GPU's step (`Dyn`'s): a sequence sent back and run again reads what it wrote a step each where every reply is to be the reply alone.
    fn replays(&self) -> bool {
        super::rows::exact() || !super::rows::batch_prefill()
    }
    /// The sequence's images: every stage of a split told (`Split::set_images`); every layer across GPUs refuses them.
    fn prompt_len(&mut self, slot: i32, n: usize) -> Result<()> {
        match self {
            Run::One(e) => crate::sched::ModelStep::prompt_len(e, slot, n),
            // (stages and a group of GPUs load no model that reads it: `Dyn::build` refuses one)
            Run::Split(_) | Run::Tp(_) => Ok(()),
        }
    }
    fn replied(&mut self, slot: i32, at: usize, tokens: &[u32]) -> Result<()> {
        match self {
            Run::One(e) => crate::sched::ModelStep::replied(e, slot, at, tokens),
            // (nor one whose images are pages: its attention's window keeps the prompt)
            Run::Split(_) | Run::Tp(_) => Ok(()),
        }
    }
    fn images(&mut self, slot: i32, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        match self {
            Run::One(e) => crate::sched::ModelStep::images(e, slot, prompt, images),
            Run::Split(e) => e.set_images_of(slot.max(0) as usize, prompt, images),
            Run::Tp(_) if images.is_empty() => Ok(()),
            Run::Tp(_) => err("a model with every layer across GPUs reads no images yet"),
        }
    }
    fn shown(&mut self, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<Vec<crate::kv::Shown>> {
        match self {
            Run::One(e) => crate::sched::ModelStep::shown(e, prompt, images),
            Run::Split(e) => e.places.as_ref().map_or(Ok(Vec::new()), |p| p.shown(prompt, images)),
            Run::Tp(_) => Ok(Vec::new()),
        }
    }
    fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
        let slot = pages.first().map_or(0, |&p| p.max(0) as usize);
        if start != self.held(slot) {
            return err(format!("a chunk at {start} of a sequence that holds {}", self.held(slot)));
        }
        if let Run::Split(e) = self {
            // (sequence `slot`'s prompt queued through the stages a chunk at a time; its sample where it is the prompt's last)
            if tokens.is_empty() || start + tokens.len() + 1 > e.ctx {
                return err(format!("{} prompt tokens after {start}, where the cache holds {}", tokens.len(), e.ctx));
            }
            let s = e.chunks(slot, tokens, start, last)?;
            e.set_held(slot, start + tokens.len());
            return Ok(s.filter(|_| last));
        }
        if let Run::Tp(e) = self {
            if e.together().is_some() {
                return Ok(e.round(&[], &[crate::sched::PrefillJob { pages, start, tokens, last }])?.1.pop().flatten());
            }
            // (every GPU the sequence's prompt a chunk at a time, together: their gathers meet)
            return e.prompt(slot, start, tokens, last);
        }
        let s = Run::prefill(self, tokens)?;
        Ok(last.then_some(s))
    }
    fn decode(&mut self, rows: &[crate::sched::Row]) -> Result<Vec<Sample>> {
        if let Run::Split(e) = self {
            // (a row of each sequence, a job each, queued through the stages the last row first; the last stage keeps each row's head output at its place among the
            // step's rows, as one GPU's step of rows one at a time does)
            let slot = |r: &crate::sched::Row| r.pages.first().map_or(0, |&p| p.max(0) as usize);
            if let Some(r) = rows.iter().find(|r| r.pos != e.held_of(slot(r)) || r.pos + 1 > e.ctx) {
                return err(format!("a token at {} of sequence {}, which holds {}", r.pos, slot(r), e.held_of(slot(r))));
            }
            let jobs: Vec<Job> = (0..rows.len())
                .rev()
                .map(|j| Job { slot: slot(&rows[j]), tokens: vec![rows[j].token], at: rows[j].pos, head: true, chunk: false, keep: Some(j) })
                .collect();
            let got = e.pass(jobs)?;
            let last = e.w.len() - 1;
            match e.ask(last, Cmd::Fresh(rows.len()))? {
                Out::Done(r) => r?,
                _ => return Err(gone()),
            }
            let mut out = vec![None; rows.len()];
            for (i, s) in got.into_iter().enumerate() {
                out[rows.len() - 1 - i] = s;
            }
            for r in rows {
                e.set_held(slot(r), r.pos + 1);
            }
            return out.into_iter().map(|s| s.ok_or_else(|| Error("a decode row with no sample from the last stage".into()))).collect();
        }
        if let Run::Tp(e) = self {
            if e.together().is_some() {
                return Ok(e.round(rows, &[])?.0);
            }
            let slot = |r: &crate::sched::Row| r.pages.first().map_or(0, |&p| p.max(0) as usize);
            return e.decode(&rows.iter().map(|r| (slot(r), r.token, r.pos)).collect::<Vec<_>>());
        }
        match rows {
            [r] if r.pos == self.held(0) => Ok(vec![Run::step(self, r.token)?]),
            [r] => err(format!("a token at {} of a sequence that holds {}", r.pos, self.held(0))),
            _ => err(format!("a step of {} rows on a model that runs one sequence at a time", rows.len())),
        }
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        match self.rows_of(|r| crate::sched::Rows::logits(r, row)) {
            Some(r) => r,
            None => Run::logits(self),
        }
    }
    /// Stages, and every layer across GPUs: the last stage's (the group's first GPU's) candidates, sums, totals, bins and tokens of its head row, made on its GPU by the
    /// kernels and launches of one GPU's step, so a draw and the log-probabilities are one GPU's bits (the row read here would be drawn and summed on the host).
    fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        self.rows_of(|r| crate::sched::Rows::top(r, row)).flatten()
    }
    fn top_raw(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        match self {
            Run::Split(e) => Last(&*e).top_raw(row),
            Run::Tp(e) => Last(&*e).top_raw(row),
            Run::One(_) => None,
        }
    }
    fn mass(&mut self, row: usize, temperature: f32) -> Option<f64> {
        match self {
            Run::Split(e) => Last(&*e).mass(row, temperature),
            Run::Tp(e) => Last(&*e).mass(row, temperature),
            Run::One(_) => None,
        }
    }
    fn procs(&mut self, procs: Vec<Option<crate::sampler::Proc>>) {
        match self {
            Run::Split(e) => Last(&*e).procs(procs),
            Run::Tp(e) => Last(&*e).procs(procs),
            Run::One(_) => {}
        }
    }
    fn processed(&mut self, row: usize) -> bool {
        self.rows_of(|r| crate::sched::Rows::processed(r, row)).unwrap_or(false)
    }
    fn remake(&mut self, row: usize, proc: Option<crate::sampler::Proc>) -> bool {
        self.rows_of(|r| crate::sched::Rows::remake(r, row, proc)).unwrap_or(false)
    }
    fn total(&mut self, row: usize, max: f32, temperature: f32) -> Option<u64> {
        self.rows_of(|r| crate::sched::Rows::total(r, row, max, temperature)).flatten()
    }
    fn bins(&mut self, row: usize, q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        self.rows_of(|r| crate::sched::Rows::bins(r, row, q)).flatten()
    }
    fn tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>> {
        self.rows_of(|r| crate::sched::Rows::tokens(r, row, q, cap)).flatten()
    }
    fn gather(&mut self, row: usize, tokens: &[u32]) -> Result<Vec<(u32, f32)>> {
        match self {
            Run::Split(e) => Last(&*e).gather(row, tokens),
            Run::Tp(e) => Last(&*e).gather(row, tokens),
            Run::One(_) => err("a gather of a model on one GPU through stages' steps"),
        }
    }
    fn release(&mut self, pages: &[i32]) -> Result<()> {
        match self {
            Run::Split(e) => {
                let slot = pages.first().map_or(0, |&p| p.max(0) as usize);
                e.each(&|| Cmd::Reset(slot))?;
                e.set_held(slot, 0);
                Ok(())
            }
            Run::Tp(e) => e.reset_slot(pages.first().map_or(0, |&p| p.max(0) as usize)),
            Run::One(_) => self.reset(),
        }
    }
    fn drafted(&self) -> [u64; 3] {
        match self {
            Run::One(e) => crate::sched::ModelStep::drafted(e),
            Run::Split(e) => e.rounds_n,
            Run::Tp(_) => [0; 3],
        }
    }
    /// Stages whose last drafts with a head of the model: the sequence's decode a drafting round (`Split::spec_round`), as a reply alone runs it.
    fn draft(&mut self, row: &crate::sched::Row, _ctx: &[u32], sampler: Option<&mut crate::sampler::Sampler>) -> Result<Option<Vec<u32>>> {
        match self {
            Run::Split(e) if e.drafting() => {
                if row.pos != e.n {
                    return err(format!("a token at {} of a sequence that holds {}", row.pos, e.n));
                }
                e.spec_round(row.token, sampler).map(Some)
            }
            _ => Ok(None),
        }
    }
}

/// A greedy reply of `tokens` tokens to `prompt` from the model alone (`Gen::reply`), and the same through the scheduler with the model as its step (`as_step`: across GPUs, a
/// step of one slot): both, for a check that they are the same (`tpcheck`).
#[cfg(feature = "dev")]
pub fn sched_reply(e: &mut Run, prompt: &[u32], tokens: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    use crate::conv::Gen;
    let reply = crate::sched::Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let (alone, _) = e.reply(prompt, &reply, &mut |_| true)?;
    Ok((alone, served(e, prompt, tokens, None)?.0))
}

/// A greedy reply of `tokens` tokens to `prompt` through the scheduler with the model as its step (`as_step`: across GPUs, a step of one slot), and where `k` is
/// given each token's log-probability and its `k` likeliest tokens' as a server sends them (`splitcheck`: a split's are one GPU's bits).
#[cfg(feature = "dev")]
pub fn served(e: &mut Run, prompt: &[u32], tokens: usize, k: Option<usize>) -> Result<(Vec<u32>, Vec<crate::sampler::Lp>)> {
    use crate::conv::Gen;
    use crate::sched::{Ev, Reply, Sched, Submit};
    let reply = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: k,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let Some((n, step)) = e.as_step(1)? else { return err("no scheduler's step") };
    let mut s = Sched::new(step, n);
    let (tx, rx) = channel();
    s.submit(Submit {
        prompt: prompt.to_vec(),
        reply,
        out: tx,
        abort: Default::default(),
        resumed: Default::default(),
        cached: Default::default(),
        created: Default::default(),
        scope: 0,
        pin: 0,
        priority: 0,
        key: 0,
        images: Vec::new(),
    });
    while !s.idle() {
        s.tick()?;
    }
    let (mut via, mut lps) = (Vec::new(), Vec::new());
    loop {
        match rx.recv().map_err(|_| Error("the scheduler dropped the sequence".into()))? {
            Ev::Token(t) => via.push(t),
            Ev::Lp(l) => lps.push(l),
            Ev::Progress(_) => {}
            Ev::End(r) => {
                r?;
                return Ok((via, lps));
            }
        }
    }
}

/// Greedy replies of `tokens` tokens to each of `prompts`, all submitted at once to the scheduler with the model as its step of `users` sequences (`as_step`: stages
/// hold that many), the replies in the prompts' order (`splitcheck --users`: each the reply alone).
#[cfg(feature = "dev")]
pub fn served_many(e: &mut Run, prompts: &[Vec<u32>], tokens: usize, users: usize) -> Result<(usize, Vec<Vec<u32>>)> {
    use crate::conv::Gen;
    use crate::sched::{Ev, Reply, Sched, Submit};
    let reply = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let Some((n, step)) = e.as_step(users)? else { return err("no scheduler's step") };
    let mut s = Sched::new(step, n);
    let rxs: Vec<_> = prompts
        .iter()
        .map(|p| {
            let (tx, rx) = channel();
            s.submit(Submit {
                prompt: p.clone(),
                reply: reply.clone(),
                out: tx,
                abort: Default::default(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            rx
        })
        .collect();
    while !s.idle() {
        s.tick()?;
    }
    let mut out = Vec::new();
    for rx in rxs {
        let mut got = Vec::new();
        loop {
            match rx.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                Ev::Token(t) => got.push(t),
                Ev::End(r) => {
                    r?;
                    break;
                }
                _ => {}
            }
        }
        out.push(got);
    }
    Ok((n, out))
}

/// The name of the support row of the model whose config.json is `text`, where the row's layers split over GPUs on the dynamic route (`Support::split_levels`)
/// or the row is sized as the dynamic route's on one GPU (`Sizing::Dynamic`): the families this module opens from their release's directory; None for another
/// path's model.
pub fn family(text: &str) -> Option<&'static str> {
    dynamic_row(crate::runtime::config::family_of(text)?)
}

/// `family` of a config.json parsed once.
pub fn family_in(c: &crate::runtime::config::ModelConfig) -> Option<&'static str> {
    dynamic_row(c.family()?)
}

fn dynamic_row(f: crate::support::Family) -> Option<&'static str> {
    let row = crate::support::row(f);
    // (a row whose penguin stays the one-GPU route's is opened by its own loader, its stages by `open_plan` from its plan)
    ((!row.split_levels.is_empty() && !row.route.penguin_one_gpu) || row.route.sizing == crate::support::Sizing::Dynamic).then_some(row.name)
}

/// The model of `dir` as `plan` says it loads (src/plan.rs `size_dynamic`, a lossy level's stages `sizing::lossy_stages`): its layers cut over the plan's GPUs
/// (`Spread::cuts`, `devices`) or across them (`across`), its context, prompt chunk and layout (the plan's: penguin's 12-bit one where `twelve`, a lossy level's
/// block layout), and where its experts are in the computer's memory each stage's places of them, the memory the plan gives them and the last layers' dense
/// matrices there (`dense`), with the expert cache's copy-or-compute policy `offload`; on one GPU its sequences' keys, values and states in the plan's bytes
/// (`Dyn::take_plan`). Nothing is sized here. `m`: the directory's config.json, parsed once (the plan's): every stage's loader reads the model from it.
pub fn open_plan(dir: &Path, m: &ModelConfig, plan: &crate::plan::LoadPlan, offload: crate::offload::Offload) -> Result<Run> {
    let sp = plan.spread.as_ref().ok_or_else(|| Error("a plan of the dynamic route spreads the model (Spread)".into()))?;
    let o = plan_opts(plan)?;
    let ram = plan.experts.filter(|c| c.ram < c.host_bytes()).map(|c| crate::offload::HostMemory { bytes: c.ram, total: c.host_bytes() });
    let (cuts, devices) = (&sp.cuts, &sp.devices);
    let mut run = if let Some(h) = plan.head.held() {
        // (the model's own draft head beside the whole model on one GPU: the loader that the other levels take it by)
        let one = one_gpu(&crate::runtime::describe::describe_dir_of(dir, m)?.0)?;
        if !one.heads || devices.len() != 1 || !cuts.is_empty() || sp.host_bytes > 0 || sp.dense > 0 {
            return err("a plan with the model's draft head holds the whole model on one GPU, by a loader that takes one");
        }
        let load =
            OneGpuLoad { o, level: plan.layout, draft: None, head: Some(h.guesses), experts: None, saved: None, embed: false, layered: false, rest: plan.rest };
        let mut e = (one.load)(dir, m, &load)?;
        e.take_guesses(h.places, plan.notes > 0);
        e.say_drafter("with the model's own draft head".to_string(), h.guesses);
        Run::One(e)
    } else if sp.host_bytes == 0 && sp.dense > 0 {
        // (a dense model larger than its GPU's memory: no experts, its last layers' matrices in the computer's memory, src/dense_ram.rs)
        let dense = crate::hbg_store::HbCaching { places: 0, ram: None, offload, dense: sp.dense };
        open_cached_of(dir, m, &o, cuts, devices, vec![dense])?
    } else if sp.host_bytes == 0 {
        if sp.across {
            open_tp_of(dir, m, &o, devices)?
        } else {
            open_of(dir, m, &o, cuts, devices)?
        }
    } else {
        // (each stage's experts in the expert cache: a hummingbird directory's, or the release's in places of their own; the release's experts of the latent block
        // across the GPUs where the plan says so, their cache's host tier and plans shared: src/dynamic/tp_cache.rs)
        let cachings: Vec<crate::hbg_store::HbCaching> =
            sp.places.iter().map(|&places| crate::hbg_store::HbCaching { places, ram, offload, dense: sp.dense }).collect();
        if sp.across && plan.level != "hummingbird" && latent_experts(dir, m)? {
            let c = cachings.into_iter().next().ok_or_else(|| Error("a plan across GPUs with no places for its experts".into()))?;
            open_tp_cached_of(dir, m, &o, devices, c)?
        } else {
            open_cached_of(dir, m, &o, cuts, devices, cachings)?
        }
    };
    // (its sequences' keys, values and states the plan's: on one GPU their pools take its bytes, no more)
    crate::conv::Gen::take_plan(&mut run, plan.users, plan.kv);
    Ok(run)
}

/// The options a plan that spreads the model (`Spread`) loads it with: its context, prompt chunk and layout, on the GPU of its first stage (the plan's GPU where
/// it is whole; each stage on its own, `Run::new`). The GPU is the plan's whichever it is: nothing here or after takes GPU 0 for it.
pub fn plan_opts(plan: &crate::plan::LoadPlan) -> Result<Opts> {
    let device =
        plan.spread.as_ref().and_then(|sp| sp.devices.first().copied()).ok_or_else(|| Error("a plan of the dynamic route names its GPUs (Spread)".into()))?;
    Ok(Opts { ctx: plan.context, chunk: plan.pass.max(plan.chunk), part: plan.chunk, graph: true, device, layout: Some(plan.layout) })
}

/// Whether the model of `dir` has experts of the Moe kind's latent block (`experts::latent_block`: a latent of their own projections whose sum is normed),
/// whose expert cache runs across a group of GPUs (src/dynamic/tp_cache.rs), by its description (`m`: its config.json, parsed once).
fn latent_experts(dir: &Path, m: &ModelConfig) -> Result<bool> {
    Ok(latent_experts_of(&crate::runtime::describe::describe_dir_of(dir, m)?.0))
}

/// `latent_experts` of a description.
fn latent_experts_of(d: &crate::runtime::describe::Described) -> bool {
    use crate::runtime::kinds::{Body, Ffn};
    d.desc
        .blocks
        .iter()
        .any(|b| matches!(&b.body, Body::Ffn(Ffn::Moe(m)) if m.latent.as_ref().is_some_and(|l| l.norm_out.is_some() && l.expert_norm.is_none())))
}

/// The model of `dir` on the dynamic engine, by its description's loader (`loader`): on one GPU where `cuts` is empty, else in stages (`devices`: one more than
/// `cuts`). The experts at `o.layout`'s level where the loader takes a level (penguin's lossless where none is given), else as the release has them, exact.
pub fn open(dir: &Path, o: &Opts, cuts: &[usize], devices: &[i32]) -> Result<Run> {
    open_of(dir, &ModelConfig::load(dir)?, o, cuts, devices)
}

/// `open` of a config.json parsed once (`m`: `dir`'s).
pub fn open_of(dir: &Path, m: &ModelConfig, o: &Opts, cuts: &[usize], devices: &[i32]) -> Result<Run> {
    let (nl, eos, make) = maker(dir, m)?;
    Run::new(nl, eos, cuts, devices, o, make)
}

/// The model of `dir` with every layer across `devices` (src/dynamic/tp.rs).
pub fn open_tp(dir: &Path, o: &Opts, devices: &[i32]) -> Result<Run> {
    open_tp_of(dir, &ModelConfig::load(dir)?, o, devices)
}

/// `open_tp` of a config.json parsed once.
pub fn open_tp_of(dir: &Path, m: &ModelConfig, o: &Opts, devices: &[i32]) -> Result<Run> {
    let (nl, eos, make) = maker(dir, m)?;
    Ok(Run::Tp(super::tp::Tp::with(nl, eos, devices, o, make)?))
}

/// The model of `dir` a plan puts across the GPUs of several machines (src/dynamic/span/), as the leader opens it: on this machine's `devices` and, by a message to each,
/// on the others' (`machines`). A refused plan never comes here: every expert is on the GPUs (`cli::load_group`). `wide`: how the GPUs hold whole experts, where they do.
pub fn open_group(
    dir: &Path,
    m: &ModelConfig,
    plan: &crate::plan::LoadPlan,
    machines: super::span::Machines,
    devices: &[i32],
    wide: Option<super::wide::Ask>,
) -> Result<Run> {
    let sp = plan.spread.as_ref().ok_or_else(|| Error("a plan of the dynamic route spreads the model (Spread)".into()))?;
    let o = plan_opts(plan)?;
    let nccl = crate::nccl::lib()?;
    let load = super::span::msg::Load {
        ids: [nccl.id()?, nccl.id()?],
        counts: machines.counts(),
        ctx: o.ctx,
        chunk: o.chunk,
        part: o.part,
        graph: o.graph,
        twelve: plan.layout == crate::weights::Layout::Twelve,
        coded: sp.coded,
        exact: super::exact(),
        wide,
    };
    let (nl, eos, make) = maker(dir, m)?;
    let mut run = Run::Tp(super::tp::Tp::over_machines(nl, eos, devices, &o, make, machines, &load)?);
    crate::conv::Gen::take_plan(&mut run, plan.users, plan.kv);
    Ok(run)
}

/// The same on another machine (`machine`) of the group: the leader's load of the model of `dir` on this one's `devices`, then its steps, until it ends the group.
/// `begun`: told once the leader's load is here.
pub fn follow_group(dir: &Path, m: &ModelConfig, mut joined: super::span::Joined, machine: usize, devices: &[i32], begun: &dyn Fn()) -> Result<()> {
    use crate::gpu_ops::GpuOps;
    use crate::weights::Layout;
    let load = joined.load()?;
    begun();
    super::set_exact(load.exact);
    if load.coded {
        crate::ffi::Lib::find()?.f8h_plain(Some(false))?;
    }
    let layout = Some(if load.twelve { Layout::Twelve } else { Layout::Tiered });
    let o = Opts { ctx: load.ctx, chunk: load.chunk, part: load.part, graph: load.graph, device: devices.first().copied().unwrap_or(0), layout };
    let (nl, _, make) = maker(dir, m)?;
    let vocab = m.num("vocab_size").ok_or_else(|| Error("config.json: no vocab_size".into()))?;
    super::tp::follow(nl, vocab, devices, machine, &o, make, joined, &load)
}

/// What a stage of the model of `dir` in a process of its own (src/dynamic/range.rs, `glyd-engine rangeworker`) is loaded with, the same for every description
/// `open` cuts into stages: its layers, end tokens and stage loader (`maker`: every expert on the stage's GPU, as its level holds it), and its description
/// lowered from the config as that loader lowers it (`lowered_described`: the boundary's slots and widths, the vocabulary), before a weight is read. A
/// description no loader cuts into stages is refused in words, by the loader's reason.
/// `caching`: the stage's experts in its computer's memory, that many places of a layer's on its GPU; None: every one on the GPU.
pub fn ranged(dir: &Path, m: &ModelConfig, max_pos: usize, caching: Option<crate::hbg_store::HbCaching>) -> Result<(usize, Vec<i64>, MakeStage, ModelDesc)> {
    let (nl, eos, load) = cached_stage(dir, m)?;
    let make: MakeStage = std::sync::Arc::new(move |st, o: &Opts| load(st, o, caching.as_ref()));
    let (d, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
    let low = lowered_described(&d, nl, max_pos).map_err(|e| e.context(&label))?;
    Ok((nl, eos, make, low))
}

/// The layers, end tokens and loader of a stage of the model of `dir` (its description's loader's, every expert as the stage's level holds it).
fn maker(dir: &Path, m: &ModelConfig) -> Result<(usize, Vec<i64>, MakeStage)> {
    let (nl, eos, load) = cached_stage(dir, m)?;
    Ok((nl, eos, std::sync::Arc::new(move |st, o: &Opts| load(st, o, None))))
}

/// What loads a stage of a model on the dynamic route, the same for every description: the stage's layers on the options' GPU, the experts at the options'
/// level where the loader takes one (penguin's lossless where none is given), in the expert cache as the caching says where one is given. A loader whose
/// experts the expert cache does not take refuses a caching, in words.
pub type StageLoad = fn(&Path, &ModelConfig, &Opts, Stage, Option<&crate::hbg_store::HbCaching>) -> Result<Dyn>;

/// A loader of the dynamic route: the model's layers and end tokens, from its directory and its config.json parsed once (`ends`), and a stage of it (`stage`).
#[derive(Clone, Copy)]
pub struct Loader {
    pub ends: fn(&Path, &ModelConfig) -> Result<(usize, Vec<i64>)>,
    pub stage: StageLoad,
}

/// The refusal of a description one of whose roles is a matrix the checkpoint stores transposed (`Source::Transposed`), or a vector it stores as scalars
/// apart (`Source::Rows` of a residual's `hc_scale`): the CPU reference loads them, the executor's loaders read a role's tensor as it is stored.
pub const STORED_FORM_NOT_RUN: &str = "its checkpoint stores a matrix transposed or a vector as scalars apart, which the executor does not run yet";

/// The first part of the description `d` that the CPU reference computes and the executor has no operation for, as its refusal; None where every part is one
/// a lowering may take. Asked before the layer kinds choose a lowering (`lowering`), so that such a model is refused by the part's name.
pub fn not_run(d: &crate::runtime::describe::Described) -> Option<&'static str> {
    not_run_except(d, &[])
}

/// The parts one lowering runs and no other does (`ernie::lower`, ERNIE 5.5's layout): the stored forms, the logits' correction, the attentions' output gate
/// from their query latent and their heads' mix, a latent attention's window beside its indexer's picks and its indexer's rotary in halves
/// (`MlaOp::with_parts`). `not_run` refuses them for every other lowering.
pub const ERNIE_RUNS: &[&str] = &[
    STORED_FORM_NOT_RUN,
    crate::runtime::kinds::Head::CORRECTION_NOT_RUN,
    crate::runtime::kinds::GateFrom::LATENT_NOT_RUN,
    crate::runtime::kinds::HEAD_MIX_NOT_RUN,
    crate::runtime::kinds::Mla::WINDOW_NOT_RUN,
    crate::runtime::kinds::Indexer::ROPE_STYLE_NOT_RUN,
];

/// The parts the lowering of the latent attention on streams that do not mix runs alone (`lower::latent_streams`): a gated indexer of a key a token
/// whose rotary turns the trailing channels of its queries and keys (`MlaRot::tail`, Hy4's first release's).
pub const STREAMS_RUNS: &[&str] = &[crate::runtime::kinds::Indexer::ROPE_TAIL_NOT_RUN];

/// The parts the lowering of the latent attention on plain residuals runs beside ERNIE's (`lower::latent_moe`): a block's gated RMS norm (`Op::NormGate`,
/// A.X-K2's), a latent attention's indexer's rotary in halves (`MlaOp::of_halves`, DeepSeek-V3.2's indexer as A.X-K2 has it), LongCat-Flash's
/// experts that are the identity (`moe::Router::zero`), experts on an earlier block's normed input (`lower::SHORTCUT`) and latents scaled after their norms
/// (`SmallForm::Scaled`), LongCat-Flash-Lite's hashed n-gram embedding averaged with the word embedding (`NgramRows::mean`, the first layer's first
/// operations), dots3.note's shared key part normed before its rotary (`MlaOp::k_rope_norm`), and looped depth (`kinds::Looped`: the run's
/// layers again over the same weights, a ring a pass, the same experts). `not_run` refuses them for the other lowerings (looped depth but the dense
/// lowering's and the normalized layers').
pub const PLAIN_RUNS: &[&str] = &[
    crate::runtime::kinds::NgramMean::NOT_RUN,
    crate::runtime::kinds::NormKind::GATED_NOT_RUN,
    crate::runtime::kinds::Indexer::ROPE_STYLE_NOT_RUN,
    crate::runtime::kinds::Moe::ZERO_NOT_RUN,
    crate::runtime::kinds::Moe::INPUT_OF_NOT_RUN,
    crate::runtime::kinds::Mla::LORA_SCALES_NOT_RUN,
    crate::runtime::kinds::Mla::K_ROPE_NORM_NOT_RUN,
    crate::runtime::kinds::Looped::NOT_RUN,
];

/// The parts the lowering of the gated delta rule with plain residuals runs and no other does (`lower::qwen35`, the Qwen3.5 layout's): a router and experts
/// several layers read (a bank, Intern-S2-Mobius's: a reader's `MoeOp::bank`). `not_run` refuses them for the other lowerings.
pub const GATED_DELTA_RUNS: &[&str] = &[crate::runtime::kinds::Moe::BANK_NOT_RUN];

/// `not_run` for a lowering that runs the parts `own` names (`ERNIE_RUNS`): the first other part of `d` no lowering runs. A part of a kind the lowering takes
/// in a form it does not (a latent attention's gate from its query latent, where the lowering gates the compressed attention's) is its own refusal there.
pub fn not_run_except(d: &crate::runtime::describe::Described, own: &[&str]) -> Option<&'static str> {
    use crate::runtime::describe::Source;
    let open = |part: &'static str| (!own.contains(&part)).then_some(part);
    // (a gated indexer whose rotary turns the trailing channels, Hy4's first release's: the lowering's of the latent attention on streams that do not
    // mix, `STREAMS_RUNS`)
    let tail = |b: &crate::runtime::kinds::Block| {
        use crate::runtime::kinds::{Body, Mixer};
        matches!(&b.body, Body::Mixer(Mixer::Mla(x)) if x.indexer.as_ref().is_some_and(|ix| ix.rope_tail))
    };
    if d.desc.blocks.iter().any(tail) {
        if let Some(p) = open(crate::runtime::kinds::Indexer::ROPE_TAIL_NOT_RUN) {
            return Some(p);
        }
    }
    // (hashed n-gram tables averaged with the word embedding, LongCat-Flash-Lite's: the plain residuals' latent lowering's (`PLAIN_RUNS`); asked before
    // the other parts, so that the refusal names it)
    if d.desc.embed.ngram.is_some() {
        if let Some(p) = open(crate::runtime::kinds::NgramMean::NOT_RUN) {
            return Some(p);
        }
    }
    let heads = d.mtp.iter().flat_map(|(blocks, own)| blocks.iter().chain(std::iter::once(own)));
    let mut roles = d.blocks.iter().chain(std::iter::once(&d.extra)).chain(heads).flatten();
    if roles.any(|(r, s)| matches!(s, Source::Transposed(_)) || (r == "hc_scale" && matches!(s, Source::Rows(_)))) {
        if let Some(p) = open(STORED_FORM_NOT_RUN) {
            return Some(p);
        }
    }
    use crate::runtime::kinds::{Body, Residual, StreamsP};
    let blocks = || d.desc.blocks.iter().chain(d.desc.mtp.iter().flat_map(|h| h.blocks.iter()));
    // (streams that do not mix run around a latent attention, `lower::latent_streams`; beside another mixer no lowering takes them)
    use crate::runtime::kinds::Mixer;
    let apart = blocks().any(|b| matches!(b.residual, Residual::Streams(StreamsP { apart: Some(_), .. })));
    if apart && blocks().any(|b| matches!(&b.body, Body::Mixer(m) if !matches!(m, Mixer::Mla(_)))) {
        return Some(StreamsP::APART_NOT_RUN);
    }
    if d.desc.head.correction {
        if let Some(p) = open(crate::runtime::kinds::Head::CORRECTION_NOT_RUN) {
            return Some(p);
        }
    }
    // (a parallel block is the dense lowering's alone, `lower::dense`)
    if blocks().any(|b| b.residual == Residual::Parallel) {
        if let Some(p) = open(Residual::PARALLEL_NOT_RUN) {
            return Some(p);
        }
    }
    use crate::runtime::kinds::{GateFrom, OutGate};
    let mixer = |f: &dyn Fn(&Mixer) -> bool| blocks().any(|b| matches!(&b.body, Body::Mixer(m) if f(m)));
    let latent = |g: &Option<OutGate>| g.is_some_and(|g| g.from == GateFrom::Latent);
    if mixer(&|m| match m {
        Mixer::Attention(a) => latent(&a.gate),
        Mixer::Mla(x) => latent(&x.gate),
        Mixer::Compressed(c) => c.gate.is_some(),
        _ => false,
    }) {
        if let Some(p) = open(GateFrom::LATENT_NOT_RUN) {
            return Some(p);
        }
    }
    if mixer(&|m| matches!(m, Mixer::Mla(x) if x.head_mix != 0) || matches!(m, Mixer::Compressed(c) if c.head_mix != 0)) {
        if let Some(p) = open(crate::runtime::kinds::HEAD_MIX_NOT_RUN) {
            return Some(p);
        }
    }
    use crate::runtime::kinds::{Indexer, Mla};
    // (a window alone is the latent attention's own, `MlaOp::window`; beside an indexer's picks, ERNIE's lowering's: `MlaParts::window`)
    if mixer(&|m| matches!(m, Mixer::Mla(x) if x.window.is_some() && x.indexer.is_some())) {
        if let Some(p) = open(Mla::WINDOW_NOT_RUN) {
            return Some(p);
        }
    }
    let own = |ix: &Option<Indexer>| ix.as_ref().is_some_and(|ix| ix.rope_style.is_some());
    if mixer(&|m| match m {
        Mixer::Attention(a) => own(&a.indexer),
        Mixer::Mla(x) => own(&x.indexer),
        Mixer::Compressed(c) => own(&c.indexer),
        _ => false,
    }) {
        if let Some(p) = open(Indexer::ROPE_STYLE_NOT_RUN) {
            return Some(p);
        }
    }
    // (the indexer of groups is a latent attention's own, `MlaIndexer::groups`; beside another attention, or lent to a layer that shares it, it is not run)
    let grouped = |ix: &Option<Indexer>| ix.as_ref().is_some_and(|ix| matches!(ix.form, crate::runtime::kinds::IndexForm::Grouped { .. }));
    if mixer(&|m| match m {
        Mixer::Attention(a) => grouped(&a.indexer),
        Mixer::Mla(x) => grouped(&x.indexer) && x.indexer.as_ref().is_some_and(|ix| ix.shared),
        Mixer::Compressed(c) => grouped(&c.indexer),
        _ => false,
    }) {
        return Some(Indexer::GROUPED_NOT_RUN);
    }
    // (DASH's router and its attention over biased blocks: their operations are the dense lowering's, `lower::dense`)
    if mixer(&|m| matches!(m, Mixer::Attention(a) if a.indexer.as_ref().is_some_and(|ix| matches!(ix.form, crate::runtime::kinds::IndexForm::Dash(_))))) {
        if let Some(p) = open(crate::runtime::kinds::Dash::NOT_RUN) {
            return Some(p);
        }
    }
    // (the indexer over closed regions, Step5's: its products, its rings and its pick have no operation; the dense lowering runs its layer as the
    // attention over every key within the positions where it keeps every one, and holds the model to them, `lower::dense`)
    if mixer(&|m| matches!(m, Mixer::Attention(a) if a.indexer.as_ref().is_some_and(|ix| matches!(ix.form, crate::runtime::kinds::IndexForm::Regions { .. }))))
    {
        if let Some(p) = open(Indexer::REGIONS_NOT_RUN) {
            return Some(p);
        }
    }
    // (the normalized residual and its parts are the normalized layers' lowering's alone, `dynamic::ngpt`)
    use crate::runtime::kinds::{Attn, Head, Mlp};
    if blocks().any(|b| matches!(b.residual, Residual::Lerp { .. })) {
        if let Some(p) = open(Residual::LERP_NOT_RUN) {
            return Some(p);
        }
    }
    if mixer(&|m| matches!(m, Mixer::Attention(a) if a.q_chan.is_some() || a.gate_scale.is_some() || a.o_norm.is_some())) {
        if let Some(p) = open(Attn::NORMED_NOT_RUN) {
            return Some(p);
        }
    }
    let normed_mlp = |m: &Mlp| m.scales.is_some() || m.norm.is_some();
    if blocks().any(|b| match &b.body {
        Body::Ffn(crate::runtime::kinds::Ffn::Mlp(m)) => normed_mlp(m),
        Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) => normed_mlp(&m.expert) || m.shared.as_ref().is_some_and(normed_mlp),
        _ => false,
    }) {
        if let Some(p) = open(Mlp::NORMED_NOT_RUN) {
            return Some(p);
        }
    }
    if d.desc.head.vocab_scale.is_some() {
        if let Some(p) = open(Head::VOCAB_SCALE_NOT_RUN) {
            return Some(p);
        }
    }
    // (looped depth is the dense lowering's (`lower::dense`), the normalized layers' (`ngpt::RUNS`) and the latent attention's on plain residuals
    // (`PLAIN_RUNS`, `lower::latent_moe`))
    // (passes that start again from the run's entry and read messages of the pass before are Inkling 2's lowering's alone, `inkling2::RUNS`)
    if let Some(lp) = &d.looped {
        use crate::runtime::kinds::{Between, Looped};
        let part = if matches!(lp.between, Between::Messages { .. }) { Looped::MESSAGES_NOT_RUN } else { Looped::NOT_RUN };
        if let Some(p) = open(part) {
            return Some(p);
        }
    }
    // (entries the head never writes: the dense lowering and Inkling 2's mask them, `ModelDesc::masked`; asked after looped depth, so that a looped
    // model another lowering is given is refused by its loop, the part that is its own)
    if d.desc.head.masked.is_some() {
        if let Some(p) = open(Head::MASK_NOT_RUN) {
            return Some(p);
        }
    }
    // (a value residual is the dense lowering's alone, `lower::dense`)
    if mixer(&|m| matches!(m, Mixer::Attention(a) if a.v_res)) {
        if let Some(p) = open(crate::runtime::kinds::Attn::V_RES_NOT_RUN) {
            return Some(p);
        }
    }
    // (a window that keeps the prompt is the dense lowering's alone, `lower::dense`: the attention's own operation over the masks of each row's prompt
    // and window, `AttnOp::prompt_kept`)
    if mixer(&|m| matches!(m, Mixer::Attention(a) if a.prompt_kept)) {
        if let Some(p) = open(crate::runtime::kinds::Attn::PROMPT_KEPT_NOT_RUN) {
            return Some(p);
        }
    }
    // (an attention over whole blocks, and experts a block of tokens chooses together, are the dense lowering's alone: a text diffusion model's, whose
    // passes are of whole blocks, `ModelDesc::blocks`)
    if mixer(&|m| matches!(m, Mixer::Attention(a) if a.block.is_some())) {
        if let Some(p) = open(crate::runtime::kinds::Attn::BLOCK_NOT_RUN) {
            return Some(p);
        }
    }
    if blocks().any(|b| matches!(&b.body, Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if m.router.capacity.is_some())) {
        if let Some(p) = open(crate::runtime::kinds::Router::CAPACITY_NOT_RUN) {
            return Some(p);
        }
    }
    // (a block's norm times a low-rank gate of its normed value, A.X-K2's: the lowering of the latent attention on plain residuals runs it before a
    // block (`PLAIN_RUNS`, `Op::NormGate`); after a block, no lowering does)
    let gated = |n: &crate::runtime::kinds::Norm| n.kind == crate::runtime::kinds::NormKind::GatedRms;
    if blocks().any(|b| b.norm_out.as_ref().is_some_and(gated)) {
        return Some(crate::runtime::kinds::NormKind::GATED_NOT_RUN);
    }
    // (a router and experts several layers read, Intern-S2-Mobius's banks: the Qwen3.5 layout's lowering runs them (`GATED_DELTA_RUNS`), every other's blocks
    // of experts hold their own, with their shared expert)
    if blocks().any(|b| matches!(&b.body, Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if m.experts_from.is_some())) {
        if let Some(p) = open(crate::runtime::kinds::Moe::BANK_NOT_RUN) {
            return Some(p);
        }
    }
    // (LongCat-Flash's: experts that are the identity, experts that read an earlier block's normed input, and latents scaled after their norms: the
    // lowering of the latent attention on plain residuals runs them (`PLAIN_RUNS`), no other)
    let moe = |f: &dyn Fn(&crate::runtime::kinds::Moe) -> bool| blocks().any(|b| matches!(&b.body, Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if f(m)));
    if moe(&|m| m.zero_experts > 0) {
        if let Some(p) = open(crate::runtime::kinds::Moe::ZERO_NOT_RUN) {
            return Some(p);
        }
    }
    // (each expert's output normed by a weight of its own, Ergo's: the dense lowering runs it (`DENSE_RUNS`, `MoeOp::out_norm`), no other)
    if moe(&|m| m.out_norm.is_some()) {
        if let Some(p) = open(crate::runtime::kinds::Moe::OUT_NORM_NOT_RUN) {
            return Some(p);
        }
    }
    if moe(&|m| m.input_of.is_some()) {
        if let Some(p) = open(crate::runtime::kinds::Moe::INPUT_OF_NOT_RUN) {
            return Some(p);
        }
    }
    if mixer(&|m| matches!(m, Mixer::Mla(x) if x.lora_scales.is_some())) {
        if let Some(p) = open(crate::runtime::kinds::Mla::LORA_SCALES_NOT_RUN) {
            return Some(p);
        }
    }
    if mixer(&|m| matches!(m, Mixer::Mla(x) if x.k_rope_norm.is_some())) {
        if let Some(p) = open(crate::runtime::kinds::Mla::K_ROPE_NORM_NOT_RUN) {
            return Some(p);
        }
    }
    // (a part's output times one plus a scale a channel before its add, the same family's `layer_scale`: a block's norm after it that is no norm)
    let scale = |n: &crate::runtime::kinds::Norm| n.kind == crate::runtime::kinds::NormKind::Identity && n.weight != crate::runtime::kinds::NormWeight::None;
    if blocks().any(|b| b.norm_out.as_ref().is_some_and(scale)) {
        return Some(crate::runtime::kinds::Norm::SCALE_OUT_NOT_RUN);
    }
    if blocks().any(|b| gated(&b.norm_in)) {
        if let Some(p) = open(crate::runtime::kinds::NormKind::GATED_NOT_RUN) {
            return Some(p);
        }
    }
    // (Inkling 2's parts: residuals mixed by attention over groups of layers, queries and keys clipped to an L2 length, dynamic convolutions on the keys and
    // values, a sink a token, three inputs of an attention; asked before Inkling's, which it shares,
    // so that the refusal names a part of its own)
    for (on, part) in inkling2_parts(d) {
        if on {
            if let Some(p) = open(part) {
                return Some(p);
            }
        }
    }
    // (Inkling's parts: relative-position logits, a log-scaled temperature, short convolutions with their residual on an attention's keys, values and output
    // and on a feed-forward's output, an MLP's learned scalar, experts every token takes, a router's learned scalar, and gate and up rows interleaved)
    for (on, part) in inkling_parts(d) {
        if on {
            if let Some(p) = open(part) {
                return Some(p);
            }
        }
    }
    // (a drafter whose targets are read after their layers, ERNIE's, is the drafting's to refuse (`lower::draft_head`, `head::tap`): the model runs without
    // it, as it is read)
    None
}

/// Each of Inkling 2's parts and whether `d` has it: the normed depth mix (its block attention residuals), queries, keys and relative states clipped to an
/// L2 length, dynamic convolutions on the keys and values, a sink a token, keys and values of inputs of their own.
pub fn inkling2_parts(d: &crate::runtime::describe::Described) -> [(bool, &'static str); 5] {
    use crate::runtime::kinds::{Attn, Body, DepthMixP, Mixer, Residual};
    let blocks = || d.desc.blocks.iter().chain(d.desc.mtp.iter().flat_map(|h| h.blocks.iter()));
    let attn = |f: &dyn Fn(&Attn) -> bool| blocks().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if f(a)));
    [
        (blocks().any(|b| matches!(b.residual, Residual::DepthMix(DepthMixP { normed: true, .. }))), DepthMixP::NORMED_NOT_RUN),
        (attn(&|a| a.clip.is_some()), Attn::CLIP_NOT_RUN),
        (attn(&|a| a.kv_dyn), Attn::KV_DYN_NOT_RUN),
        (attn(&|a| a.token_sinks), Attn::TOKEN_SINKS_NOT_RUN),
        (attn(&|a| a.kv_in), Attn::KV_IN_NOT_RUN),
    ]
}

/// The parts the dense lowering runs and no other does (`lower::dense`): a parallel block, a value residual, looped depth, Inkling's (relative logits,
/// the log-scaled temperature, short convolutions with their residual, an MLP's and a router's learned scalars, experts every token takes, a gate and up
/// of rows interleaved), Ergo's (matrices stored turned, which its loader turns as it reads them; each expert's output normed by its own weight), and
/// Unlimited OCR's (an attention's window that keeps the prompt). `not_run` refuses them for the other lowerings.
pub const DENSE_RUNS: &[&str] = &[
    crate::runtime::kinds::Indexer::REGIONS_NOT_RUN,
    crate::runtime::kinds::Dash::NOT_RUN,
    STORED_FORM_NOT_RUN,
    crate::runtime::kinds::Moe::OUT_NORM_NOT_RUN,
    crate::runtime::kinds::Residual::PARALLEL_NOT_RUN,
    crate::runtime::kinds::Attn::V_RES_NOT_RUN,
    crate::runtime::kinds::Looped::NOT_RUN,
    crate::runtime::kinds::Attn::REL_NOT_RUN,
    crate::runtime::kinds::Attn::LOG_SCALE_NOT_RUN,
    crate::runtime::kinds::ConvRes::NOT_RUN,
    crate::runtime::kinds::Mlp::OUT_SCALE_NOT_RUN,
    crate::runtime::kinds::Moe::SINK_NOT_RUN,
    crate::runtime::kinds::Router::LEARNED_SCALE_NOT_RUN,
    DEINTERLEAVED_NOT_RUN,
    crate::runtime::kinds::Attn::PROMPT_KEPT_NOT_RUN,
    crate::runtime::kinds::Head::MASK_NOT_RUN,
    crate::runtime::kinds::Attn::BLOCK_NOT_RUN,
    crate::runtime::kinds::Router::CAPACITY_NOT_RUN,
];

/// The refusal of a matrix whose rows the checkpoint stores as two halves interleaved (`describe::Source::Deinterleaved`, Inkling's gate and up) by a
/// lowering whose loader does not read one so.
pub const DEINTERLEAVED_NOT_RUN: &str = "a gate and up matrix whose rows are stored interleaved, which the executor's loaders do not read yet";

/// Each of Inkling's parts and whether `d` has it: relative-position logits, a log-scaled temperature, a short convolution with its residual, an MLP's learned
/// scalar, experts every token takes, a router's learned scalar, a matrix of rows interleaved.
fn inkling_parts(d: &crate::runtime::describe::Described) -> [(bool, &'static str); 7] {
    use crate::runtime::describe::Source;
    use crate::runtime::kinds::{Attn, Body, ConvRes, Ffn, Mixer, Mlp, Moe, Router};
    let blocks = || d.desc.blocks.iter().chain(d.desc.mtp.iter().flat_map(|h| h.blocks.iter()));
    let attn = |f: &dyn Fn(&Attn) -> bool| blocks().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if f(a)));
    let mlp = |f: &dyn Fn(&Mlp) -> bool| blocks().any(|b| matches!(&b.body, Body::Ffn(Ffn::Mlp(m)) if f(m)));
    let moe = |f: &dyn Fn(&Moe) -> bool| blocks().any(|b| matches!(&b.body, Body::Ffn(Ffn::Moe(m)) if f(m)));
    let heads = d.mtp.iter().flat_map(|(blocks, own)| blocks.iter().chain(std::iter::once(own)));
    let interleaved = d.blocks.iter().chain(std::iter::once(&d.extra)).chain(heads).flatten().any(|(_, s)| matches!(s, Source::Deinterleaved(_)));
    [
        (attn(&|a| a.rel.is_some()), Attn::REL_NOT_RUN),
        (attn(&|a| a.log_scale.is_some()), Attn::LOG_SCALE_NOT_RUN),
        (attn(&|a| a.conv.is_some()) || mlp(&|m| m.conv.is_some()) || moe(&|m| m.conv.is_some()), ConvRes::NOT_RUN),
        (mlp(&|m| m.out_scale) || moe(&|m| m.shared.is_some_and(|s| s.out_scale) || m.expert.out_scale), Mlp::OUT_SCALE_NOT_RUN),
        (moe(&|m| m.sink > 0), Moe::SINK_NOT_RUN),
        (moe(&|m| m.router.learned_scale), Router::LEARNED_SCALE_NOT_RUN),
        (interleaved, DEINTERLEAVED_NOT_RUN),
    ]
}

/// `not_run` as a lowering asks it: the refusal of the first part of `d` the executor has no operation for, by its name.
pub fn runs(d: &crate::runtime::describe::Described) -> Result<()> {
    not_run(d).map_or(Ok(()), err)
}

/// `not_run_except` as a lowering that runs the parts `own` names asks it.
pub fn runs_with(d: &crate::runtime::describe::Described, own: &[&str]) -> Result<()> {
    not_run_except(d, own).map_or(Ok(()), err)
}

/// The layer kinds a loader of the dynamic route lowers, as a description tells them apart (`lowering`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lowering {
    /// A compressed attention (src/dynamic/lower_comp.rs; DeepSeek-V4's).
    Compressed,
    /// The compressed attention and the latent attention on residual streams, the feed-forwards dense or experts in a latent, with the parts no other
    /// lowering runs (`ERNIE_RUNS`; src/dynamic/ernie.rs, ERNIE 5.5's layout).
    CompLatent,
    /// Mamba-2, attention without a positional encoding and experts, a block a layer, plain residuals (`lower::nemotron`; Nemotron-H's).
    Mamba2,
    /// The Kimi delta attention and the latent attention with residual streams (`lower::glm`; GLM-5.3-Flash's).
    DeltaStreams,
    /// The Kimi delta attention and the latent attention with the blocks' depth mix (`lower::kimi`; Kimi-K3's).
    DeltaDepth,
    /// The Kimi delta attention and a gated full attention with the blocks' depth mix, every feed-forward experts (`lower::depth_gated`; AliceAI's).
    DeltaDepthGated,
    /// Inkling 2's attention and experts on the normed depth mix, its block attention residuals (`inkling2::lower`).
    Inkling2,
    /// Gated residuals (`lower::muse`; Muse Spark's).
    GatedResidual,
    /// The gated residuals' streams (`lower::qwen4x`; Qwen3.8-Flash-Next's).
    GatedStreams,
    /// The gated delta rule with plain residuals, the feed-forwards dense or experts (`lower::qwen35`; the Qwen3.5 layout's).
    GatedDelta,
    /// The latent attention with plain residuals, the feed-forwards dense or experts (`lower::latent_moe`; GLM-5.3's), and the Kimi delta attention in its
    /// place on layers of the same residual (Ling's groups of layers).
    LatentPlain,
    /// The latent attention on residual streams that do not mix, the feed-forwards dense or experts (`lower::latent_streams`; Hunyuan's).
    LatentStreams,
}

/// The lowering of the description `d`, by the layer kinds it holds, in this order: a compressed attention; Mamba-2 with plain residuals; the Kimi delta attention
/// with residual streams, or with the blocks' depth mix (beside a gated full attention and no latent one, that layout's own); gated residuals; the gated residuals' streams; the gated delta rule with plain residuals; the latent
/// attention, or the Kimi delta attention, with plain residuals; the latent attention on streams that do not mix. A description of other kinds is refused in
/// words: no loader of the dynamic route lowers them.
fn lowering(d: &crate::runtime::describe::Described) -> Result<Lowering> {
    use crate::runtime::kinds::{Body, LinearKind, Mixer, Residual};
    let blocks = &d.desc.blocks;
    let mixer = |f: &dyn Fn(&Mixer) -> bool| blocks.iter().any(|b| matches!(&b.body, Body::Mixer(m) if f(m)));
    let residual = |f: &dyn Fn(&Residual) -> bool| blocks.iter().any(|b| f(&b.residual));
    let linear = |k: LinearKind| mixer(&|m| matches!(m, Mixer::Linear(l) if l.kind == k));
    let plain = blocks.iter().all(|b| matches!(b.residual, Residual::Add));
    // (the compressed attention beside the latent attention, or with a part only their lowering runs: that lowering, which refuses the others by name)
    let comp_latent = mixer(&|m| matches!(m, Mixer::Compressed(_)))
        && (mixer(&|m| matches!(m, Mixer::Mla(_))) || not_run(d).is_some_and(|p| ERNIE_RUNS.contains(&p)))
        && blocks.iter().all(|b| matches!(b.residual, Residual::Streams(_)));
    if comp_latent {
        runs_with(d, ERNIE_RUNS)?;
        return Ok(Lowering::CompLatent);
    }
    // (a part the reference has and the executor no operation for: refused by its name before the kinds choose a lowering; the parts the latent attention
    // on plain residuals alone runs, `PLAIN_RUNS`, where the kinds are that lowering's)
    let latent_plain = plain
        && (mixer(&|m| matches!(m, Mixer::Mla(_))) || linear(LinearKind::KimiDelta))
        && !mixer(&|m| matches!(m, Mixer::Compressed(_) | Mixer::Mamba2(_)))
        && !linear(LinearKind::GatedDeltaNet);
    // (the normed depth mix, Inkling 2's block attention residuals: its lowering's parts, which it alone runs, `inkling2::RUNS`)
    let inkling2 = residual(&|r| matches!(r, Residual::DepthMix(crate::runtime::kinds::DepthMixP { normed: true, .. })));
    // (the gated delta rule with plain residuals and no other mixer than attention, the Qwen3.5 layout's: its lowering's parts, `GATED_DELTA_RUNS`)
    let gated_delta = plain
        && linear(LinearKind::GatedDeltaNet)
        && !linear(LinearKind::KimiDelta)
        && !mixer(&|m| matches!(m, Mixer::Compressed(_) | Mixer::Mamba2(_) | Mixer::Mla(_)));
    // (the latent attention on streams that do not mix, an n-gram memory beside them or none: its lowering's parts, `STREAMS_RUNS`)
    let latent_streams = mixer(&|m| matches!(m, Mixer::Mla(_)))
        && !mixer(&|m| matches!(m, Mixer::Compressed(_) | Mixer::Mamba2(_)))
        && !linear(LinearKind::KimiDelta)
        && !linear(LinearKind::GatedDeltaNet)
        && blocks.iter().filter(|b| !matches!(b.body, Body::Ngram(_))).all(|b| matches!(&b.residual, Residual::Streams(s) if s.apart.is_some()));
    let own: &[&str] = if latent_plain {
        PLAIN_RUNS
    } else if latent_streams {
        STREAMS_RUNS
    } else if inkling2 {
        super::inkling2::RUNS
    } else if gated_delta {
        GATED_DELTA_RUNS
    } else {
        &[]
    };
    if let Some(part) = not_run_except(d, own) {
        return err(part);
    }
    let low = if inkling2 {
        Lowering::Inkling2
    } else if mixer(&|m| matches!(m, Mixer::Compressed(_))) {
        Lowering::Compressed
    } else if mixer(&|m| matches!(m, Mixer::Mamba2(_))) && plain {
        Lowering::Mamba2
    } else if linear(LinearKind::KimiDelta) && residual(&|r| matches!(r, Residual::Streams(_))) {
        Lowering::DeltaStreams
    } else if residual(&|r| matches!(r, Residual::DepthMix(_))) && mixer(&|m| matches!(m, Mixer::Attention(_))) && !mixer(&|m| matches!(m, Mixer::Mla(_))) {
        // (the depth mix around a gated full attention, with the Kimi delta attention on its other layers and no latent attention)
        Lowering::DeltaDepthGated
    } else if linear(LinearKind::KimiDelta) && residual(&|r| matches!(r, Residual::DepthMix(_))) {
        Lowering::DeltaDepth
    } else if residual(&|r| matches!(r, Residual::Gated(_))) {
        Lowering::GatedResidual
    } else if residual(&|r| matches!(r, Residual::GatedStreams(_))) {
        Lowering::GatedStreams
    } else if linear(LinearKind::GatedDeltaNet) && plain {
        Lowering::GatedDelta
    } else if (mixer(&|m| matches!(m, Mixer::Mla(_))) || linear(LinearKind::KimiDelta)) && plain {
        Lowering::LatentPlain
    } else if mixer(&|m| matches!(m, Mixer::Mla(_)))
        && blocks.iter().filter(|b| !matches!(b.body, Body::Ngram(_))).all(|b| matches!(&b.residual, Residual::Streams(s) if s.apart.is_some()))
    {
        // (an n-gram memory adds to the streams beside them: Hunyuan's)
        Lowering::LatentStreams
    } else {
        return err(
            "no loader of the dynamic route lowers its layer kinds (a compressed attention; Mamba-2 with plain residuals; the Kimi delta attention with residual \
             streams or the blocks' depth mix; gated residuals; the gated residuals' streams; the gated delta rule with plain residuals; the latent attention \
             or the Kimi delta attention with plain residuals; the latent attention on residual streams that do not mix)",
        );
    };
    // (Mistral Large's forms of a latent attention are the plain residuals' lowering's: another lowering names none of their tensors)
    if let Some(why) = blocks.iter().filter(|_| low != Lowering::LatentPlain).find_map(|b| match &b.body {
        Body::Mixer(Mixer::Mla(m)) => m.plain_only(),
        _ => None,
    }) {
        return err(format!("its layers hold {why}"));
    }
    Ok(low)
}

/// The loader of the model whose description is `d`: the one that lowers the layer kinds it holds (`lowering`), its config's layers and end tokens as that
/// lowering's reader takes them.
pub fn loader(d: &crate::runtime::describe::Described) -> Result<Loader> {
    Ok(match lowering(d)? {
        // (its layers and end tokens by the description: DeepSeek-V4's flat config and V4.1's nested one alike)
        Lowering::Compressed => Loader { ends: |dir, m| super::deepseek_v4::ends_of(dir, m).map(|(l, e, _)| (l, e)), stage: super::deepseek_v4::load_stage_hb },
        Lowering::CompLatent => Loader { ends: super::ernie::ends, stage: super::ernie::stage },
        Lowering::Mamba2 => {
            Loader { ends: |dir, m| m.read_with(dir, crate::nemotron::ConfigNemotronH::of).map(|c| (c.layers, c.eos)), stage: super::nemotron::stage }
        }
        Lowering::DeltaStreams => Loader { ends: |dir, m| m.read_with(dir, crate::glm::ConfigGlm::of).map(|c| (c.layers, c.eos)), stage: super::glm::stage },
        Lowering::DeltaDepth => Loader { ends: |dir, m| m.read_with(dir, crate::kimi::ConfigKimi::of).map(|c| (c.layers, c.eos)), stage: super::kimi::stage },
        Lowering::DeltaDepthGated => Loader { ends: super::alice::ends, stage: super::alice::stage },
        Lowering::Inkling2 => Loader { ends: super::inkling2::ends, stage: super::inkling2::stage },
        Lowering::GatedResidual => {
            Loader { ends: |dir, m| m.read_with(dir, crate::muse::ConfigMuse::of).map(|c| (c.layers, c.eos)), stage: super::muse::load_stage_hb }
        }
        Lowering::GatedStreams => {
            Loader { ends: |dir, m| m.read_with(dir, crate::qwen4x::ConfigQx::of).map(|c| (c.layers, c.eos)), stage: super::qwen4x::stage }
        }
        Lowering::GatedDelta => Loader { ends: super::qwen35::ends, stage: super::qwen35::stage },
        Lowering::LatentPlain => Loader { ends: super::glm::plain_ends, stage: super::glm::stage_plain },
        Lowering::LatentStreams => Loader { ends: super::hunyuan::ends, stage: super::hunyuan::stage },
    })
}

/// Whether the model of config `c` is of the dense lowering's layers (`one_gpu_own`: the plain dense kind's and the described layers'), whose loader loads them
/// in stages too (`dense::load_part`), though their rows do not cut them over GPUs (`splitcheck` holds the stages to one GPU's run).
pub fn dense_layers(c: &ModelConfig) -> bool {
    crate::runtime::describe::describe_config(c).ok().is_some_and(|d| one_gpu_own(&d) == Some(OneGpuOwn::Dense))
}

/// The layer kinds whose loader is the one-GPU route's alone, as a description tells them apart (`one_gpu_own`), beside the dynamic route's (`Lowering`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OneGpuOwn {
    /// Attention whose layers each end in a scalar after their residual's add (`Residual::AddThenScale`: `lower::gemma4`; Gemma 4's).
    ScaledAdd,
    /// Layers of plain attention, or of the gated short convolution in its place, with a plain or a scaled add, a mixed or a parallel one, a
    /// learned rate or a gate with no floor (`lower::dense`; the plain dense kind's and the described layers', `support::Family::Layers`).
    Dense,
}

/// The one-GPU route's own kinds the description `d` holds (`OneGpuOwn`), in this order: attention whose layers end in a scalar after their add; the
/// dense lowering's layers. None: kinds the dynamic route's lowerings tell apart (`lowering`).
/// Whether a stage of the model `d` describes is loaded by a lowering of its own (`one_gpu_own`: the dense kind's, the described layers', Gemma 4's), which
/// reads tensors of every layer (each layer's input norm) whatever the stage's layers: such a stage reads every weight file (#1316).
pub(super) fn stage_reads_every_layer(d: &crate::runtime::describe::Described) -> bool {
    one_gpu_own(d).is_some()
}

fn one_gpu_own(d: &crate::runtime::describe::Described) -> Option<OneGpuOwn> {
    use crate::runtime::kinds::{Body, Mixer, Residual};
    if d.desc.blocks.iter().any(|b| matches!(b.residual, Residual::AddThenScale)) {
        return Some(OneGpuOwn::ScaledAdd);
    }
    let plain_attention =
        |b: &crate::runtime::kinds::Block| !matches!(b.body, Body::Mixer(_)) || matches!(b.body, Body::Mixer(Mixer::Attention(_) | Mixer::ShortConv(_)));
    // (and Ergo's residual gate, which has no floor: `GateP::unfloored`)
    d.desc
        .blocks
        .iter()
        .all(|b| {
            plain_attention(b)
                && matches!(
                    b.residual,
                    Residual::Add
                        | Residual::AddScaled(_)
                        | Residual::Mixed { .. }
                        | Residual::Parallel
                        | Residual::Lerp { .. }
                        | Residual::Gated(crate::runtime::kinds::GateP { unfloored: true, .. })
                )
        })
        .then_some(OneGpuOwn::Dense)
}

/// How a loader of the one-GPU route keeps the experts its GPU does not hold whole (the plan's places of them: `LoadPlan::experts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptIn {
    /// It keeps none apart: every expert is on the GPU, whatever the plan says of them.
    Gpu,
    /// The expert cache a caching describes (src/hbg_store.rs: places on the GPU, the computer's memory, copy or compute), as the dynamic route's.
    Cache,
    /// The lossy route's store of every expert (src/offload.rs `ExpertStore`: places on the GPU, the computer's memory and the disk, copy or compute).
    Store,
}

/// The experts a one-GPU loader is given to keep apart, in its form (`KeptIn`).
pub enum Kept<'a> {
    Cache(crate::hbg_store::HbCaching),
    /// The places a layer on the GPU, and the store every expert is in.
    Store(usize, &'a std::rc::Rc<crate::offload::ExpertStore>),
}

/// What a loader of the one-GPU route takes besides the model's directory and its config.json parsed once: the plan's options (its context, prompt chunk, GPU
/// and layout) and its level, a draft model and its tokens a round where its loader takes one and one is found, and the experts it keeps apart (`Kept`).
pub struct OneGpuLoad<'a> {
    pub o: Opts,
    pub level: crate::weights::Layout,
    pub draft: Option<(&'a Path, usize)>,
    /// The guesses a sequence of the model's own draft head, where the plan loads it (`LoadPlan::head`) and the loader takes one (`OneGpu::heads`).
    pub head: Option<usize>,
    pub experts: Option<Kept<'a>>,
    /// The routed experts at the level saved once from the release (`experts::SavedExperts`), where its loader reads them (Qwen4's): None, packed as it loads.
    pub saved: Option<&'a super::experts::SavedExperts>,
    /// The token embedding on the GPU, which the model's description reads by rows on the host (`LoadPlan::embed`): where the loader takes it (`OneGpu::embeds`).
    pub embed: bool,
    /// The per-layer inputs' table by token on the GPU (`LoadPlan::layered`): where the loader takes it (`OneGpu::layered`).
    pub layered: bool,
    /// The layout of what the family's table names no level for, where the plan has it at another (`LoadPlan::rest`): where the loader takes it.
    pub rest: Option<crate::parts::Parts>,
}

impl OneGpuLoad<'_> {
    /// What drafts beside the model: a block draft model where one is given, else the model's own draft head where the plan loads it.
    fn drafts(&self) -> Option<super::block::Drafts<'_>> {
        use super::block::Drafts;
        self.draft.map(|(dir, k)| Drafts::Block(dir, k)).or(self.head.map(Drafts::Own))
    }

    fn caching(&self) -> Option<&crate::hbg_store::HbCaching> {
        match &self.experts {
            Some(Kept::Cache(c)) => Some(c),
            _ => None,
        }
    }

    fn store(&self) -> Option<(usize, &std::rc::Rc<crate::offload::ExpertStore>)> {
        match self.experts {
            Some(Kept::Store(places, store)) => Some((places, store)),
            _ => None,
        }
    }
}

/// A loader of the one-GPU route's lossy levels (src/cli.rs `open_lossy`): the whole model on the plan's GPU at its level (`load`), and what it takes of the
/// plan besides: a draft model of its own (`drafts`), a block draft model of any release (`blocks`: src/dynamic/block.rs), the model's own draft head, which follows every sequence of the scheduler's (`heads`: src/dynamic/follow.rs), the form it keeps the experts the GPU does not hold in (`kept`), and whether a load that fails is said
/// with what the plan needs of the GPU and what its driver runs (`need_words`: src/cli.rs `engine_refusal`), else as the GPU's memory alone.
#[derive(Clone, Copy)]
pub struct OneGpu {
    pub load: fn(&Path, &ModelConfig, &OneGpuLoad) -> Result<Dyn>,
    pub drafts: bool,
    pub blocks: bool,
    pub heads: bool,
    pub kept: KeptIn,
    pub need_words: bool,
    /// Whether it can hold on the GPU the token embedding that its models' descriptions read by rows on the host (`OneGpuLoad::embed`).
    pub embeds: bool,
    /// Whether it can so hold their per-layer inputs' table by token (`OneGpuLoad::layered`).
    pub layered: bool,
}

/// The loader of the one-GPU route's lossy levels of the model whose description is `d`, by the layer kinds it holds, as the dynamic route's is (`loader`) and
/// in the order its plan's lowering takes them (`lowered_described`): attention whose layers end in a scalar after their add (`gemma4::load_of`, its draft
/// model beside it); the dense lowering's layers (`dense::load_cached`); Mamba-2 with plain residuals (`nemotron::load_whole_of`, its experts in the lossy
/// route's store); the gated residuals' streams (`qwen4x::stage_held`, the whole model, Qwen4's); the gated delta rule with plain residuals
/// (`qwen35::stage`, the whole model). A description of other kinds is refused in words: its loader is the dynamic route's alone.
pub fn one_gpu(d: &crate::runtime::describe::Described) -> Result<OneGpu> {
    Ok(match one_gpu_own(d) {
        Some(OneGpuOwn::ScaledAdd) => OneGpu {
            load: |dir, m, l| super::gemma4::load_placed(dir, m, l.draft, &l.o, l.layered, l.rest),
            drafts: true,
            blocks: true,
            heads: false,
            kept: KeptIn::Gpu,
            need_words: false,
            embeds: false,
            layered: true,
        },
        Some(OneGpuOwn::Dense) => OneGpu {
            load: |dir, m, l| match (l.draft, l.caching()) {
                (Some((drafter, k)), None) => super::dense::load_drafting(dir, m, &l.o, drafter, k),
                (Some(_), Some(_)) => err("a block draft model beside a model part of which the computer's memory holds"),
                (None, caching) => super::dense::load_cached(dir, m, &l.o, caching),
            },
            drafts: false,
            blocks: true,
            heads: false,
            kept: KeptIn::Cache,
            need_words: true,
            embeds: false,
            layered: false,
        },
        None => {
            match lowering(d)? {
                Lowering::Mamba2 => OneGpu {
                    load: |dir, m, l| match (l.drafts(), l.store()) {
                        (Some(by), None) => super::nemotron::load_drafted_of(dir, m, &l.o, l.level, by),
                        (Some(_), Some(_)) => err("a draft model beside a model part of which the computer's memory holds"),
                        (None, store) => super::nemotron::load_whole_of(dir, m, &l.o, l.level, store),
                    },
                    drafts: false,
                    blocks: true,
                    heads: true,
                    kept: KeptIn::Store,
                    need_words: false,
                    embeds: false,
                    layered: false,
                },
                // (the gated residuals' streams, Qwen4's: the whole model, its experts in the expert cache the plan gives where its GPU does not hold them)
                Lowering::GatedStreams => OneGpu {
                    load: |dir, m, l| super::qwen4x::stage_held(dir, m, &l.o, l.caching(), l.saved, l.drafts(), l.embed, l.rest),
                    drafts: false,
                    blocks: true,
                    heads: true,
                    kept: KeptIn::Cache,
                    need_words: false,
                    embeds: true,
                    layered: false,
                },
                Lowering::GatedDelta => OneGpu {
                    load: |dir, m, l| match (l.drafts(), l.caching()) {
                        (Some(by), None) => super::qwen35::load_drafted_of(dir, m, &l.o, by),
                        (Some(_), Some(_)) => err("a draft model beside a model part of which the computer's memory holds"),
                        (None, caching) => super::qwen35::stage(dir, m, &l.o, Stage::whole(super::qwen35::ends(dir, m)?.0), caching),
                    },
                    drafts: false,
                    blocks: true,
                    heads: true,
                    kept: KeptIn::Cache,
                    need_words: false,
                    embeds: false,
                    layered: false,
                },
                _ => return err(
                    "no loader of the one-GPU route's lossy levels lowers its layer kinds (attention whose layers end in a scalar after their add; the dense \
                     lowering's layers; Mamba-2 with plain residuals; the gated residuals' streams; the gated delta rule with plain residuals): the dynamic \
                     route's loader alone does",
                ),
            }
        }
    })
}

/// The description of the model whose config is `c` lowered as its loader lowers it (`loader`), the whole model for sequences of up to `max_pos` positions, from the
/// config alone: the rings and states its sequences take on the executor, which a plan counts before a file is here (src/plan.rs `sizing::size_dynamic_row`).
/// The end tokens and the checkpoint's dtypes are not read (none of them changes a ring or a state).
pub fn lowered_of(c: &crate::runtime::config::ModelConfig, max_pos: usize) -> Result<ModelDesc> {
    lowered_described(&*crate::runtime::describe::described(c)?, c.layers().unwrap_or(0), max_pos)
}

/// `lowered_of` of the description `d` of a model of `nl` layers, and of the kinds whose loader is the one-GPU route's alone (`one_gpu_own`): attention whose
/// layers each end in a scalar after their residual's add (`lower::gemma4`), and the dense lowering's layers (`lower::dense`). What a lossy level's plan counts
/// (src/plan.rs `sizing::level_of`), as its loader lowers it (`one_gpu`).
pub fn lowered_described(d: &crate::runtime::describe::Described, nl: usize, max_pos: usize) -> Result<ModelDesc> {
    use super::lower;
    match one_gpu_own(d) {
        Some(OneGpuOwn::ScaledAdd) => return lower::gemma4(d, &|n: &str| d.shapes.get(n).cloned(), Vec::new(), max_pos),
        Some(OneGpuOwn::Dense) => return lower::dense(d, Vec::new(), max_pos),
        None => {}
    }
    let st = Stage::whole(nl);
    match lowering(d)? {
        Lowering::Compressed => lower::deepseek_v4(d, Vec::new(), max_pos, &st, &super::deepseek_v4::V4Opts::of(crate::weights::Layout::Tiered, max_pos)),
        Lowering::CompLatent => super::ernie::lower(d, Vec::new(), max_pos, &st),
        Lowering::Mamba2 => lower::nemotron(d, Vec::new(), max_pos, &st),
        Lowering::DeltaStreams => lower::glm(d, Vec::new(), max_pos, &st),
        Lowering::DeltaDepth => lower::kimi(d, Vec::new(), max_pos, &st, &vec![(true, true); nl], false),
        Lowering::DeltaDepthGated => lower::depth_gated(d, Vec::new(), max_pos, &st),
        Lowering::Inkling2 => super::inkling2::lower(d, Vec::new(), max_pos, &st),
        Lowering::GatedResidual => lower::muse(d, Vec::new(), max_pos, &st),
        Lowering::GatedStreams => lower::qwen4x(d, Vec::new(), max_pos),
        Lowering::GatedDelta => lower::qwen35(d, Vec::new(), max_pos, &st),
        // (its layers the description's: a mixer and a feed-forward each, or LongCat-Flash's five blocks, whose config counts them under a name of its own)
        Lowering::LatentPlain => {
            let (per, _) = lower::latent_layer(d)?;
            lower::latent_moe(d, Vec::new(), max_pos, &Stage::whole(d.desc.blocks.len() / per))
        }
        Lowering::LatentStreams => lower::latent_streams(d, Vec::new(), max_pos, &st),
    }
}

/// The draft model in `dir` as it runs beside the model described as `d` (config `m`), neither of them loaded: what a plan counts of it. None where that model's loader takes no draft model of its own
/// kind (`OneGpu::drafts`), an error where the directory's config describes none for this model.
pub fn described_draft(d: &crate::runtime::describe::Described, dir: &Path, m: &ModelConfig) -> Option<Result<ModelDesc>> {
    one_gpu(d).is_ok_and(|x| x.drafts).then(|| super::gemma4::draft_of(dir, m))
}

/// The draft head of the model `d` describes, lowered beside it as its one-GPU loader lowers it (`OneGpu::heads`), for sequences of up to `max_pos` positions: its rings are what a plan that loads it
/// counts of a token. None where the description names no head of its own, or its loader takes none.
pub fn lowered_head(d: &crate::runtime::describe::Described, max_pos: usize) -> Result<Option<ModelDesc>> {
    use super::lower;
    if !d.own_head() || one_gpu_own(d).is_some() {
        return Ok(None);
    }
    let blocks = |d: &crate::runtime::describe::Described| d.desc.blocks.len();
    Ok(match lowering(d)? {
        Lowering::GatedStreams => Some(lower::draft_head(d, Vec::new(), max_pos, lower::qwen4x)?),
        Lowering::Mamba2 => Some(lower::draft_head(d, Vec::new(), max_pos, |d, eos, p| lower::nemotron(d, eos, p, &Stage::whole(blocks(d))))?),
        Lowering::GatedDelta => Some(lower::draft_head(d, Vec::new(), max_pos, |d, eos, p| lower::qwen35(d, eos, p, &Stage::whole(blocks(d) / 2)))?),
        _ => None,
    })
}

/// A number of the config (its `text_config`'s for a model that nests one).
pub fn config_num(text: &str, key: &str) -> Option<usize> {
    crate::runtime::config::ModelConfig::parse(text).ok()?.num(key)
}

/// Where the dynamic route's layers go and how many of their experts each GPU holds: the planner's (src/plan.rs `sizing`).
pub use crate::plan::sizing::{
    fit, fit_table, fit_table_with, hb_layer_bytes, layer_bytes, layer_bytes_table, layer_bytes_where, layer_bytes_with, places_plan, places_plan_at,
    places_plan_dense, plan_cuts, ram_bytes, ram_bytes_table, CODED_PCT, PLAIN_PCT, TIERED_PCT, TWELVE_PCT,
};

/// A model of the dynamic route in stages (`open`'s), stage k's layers with their experts in the expert cache as `cachings[k]` says: a hummingbird directory's (src/hbg_store.rs: places on its GPU, the computer's memory, the disk),
/// or the release's where its experts are each the same bytes (src/tiering.rs, R12: DeepSeek-V4's FP4). A loader whose experts the cache does not take refuses it.
pub fn open_cached(dir: &Path, o: &Opts, cuts: &[usize], devices: &[i32], cachings: Vec<crate::hbg_store::HbCaching>) -> Result<Run> {
    open_cached_of(dir, &ModelConfig::load(dir)?, o, cuts, devices, cachings)
}

/// `open_cached` of a config.json parsed once.
pub fn open_cached_of(dir: &Path, m: &ModelConfig, o: &Opts, cuts: &[usize], devices: &[i32], cachings: Vec<crate::hbg_store::HbCaching>) -> Result<Run> {
    let (nl, eos, load) = cached_stage(dir, m)?;
    let firsts: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).collect();
    let make: MakeStage = std::sync::Arc::new(move |st, o: &Opts| {
        let k = firsts.iter().position(|&f| f == st.layers.0).unwrap_or(0);
        load(st, o, cachings.get(k).or(cachings.last()))
    });
    Run::new(nl, eos, cuts, devices, o, make)
}

/// The model of `dir` with every layer across `devices` (src/dynamic/tp.rs), its experts in the expert cache as `caching` says: `places` of a layer's in each
/// GPU's slices of its places, the rest in the cache's host tier, shared by the group (src/dynamic/tp_cache.rs).
pub fn open_tp_cached(dir: &Path, o: &Opts, devices: &[i32], caching: crate::hbg_store::HbCaching) -> Result<Run> {
    open_tp_cached_of(dir, &ModelConfig::load(dir)?, o, devices, caching)
}

/// `open_tp_cached` of a config.json parsed once.
pub fn open_tp_cached_of(dir: &Path, m: &ModelConfig, o: &Opts, devices: &[i32], caching: crate::hbg_store::HbCaching) -> Result<Run> {
    let (nl, eos, load) = cached_stage(dir, m)?;
    Ok(Run::Tp(super::tp::Tp::with(nl, eos, devices, o, std::sync::Arc::new(move |st, o: &Opts| load(st, o, Some(&caching))))?))
}

/// A stage of a model with its experts as a caching says (none: as the stage's level holds them).
type CachedStage = std::sync::Arc<dyn Fn(Stage, &Opts, Option<&crate::hbg_store::HbCaching>) -> Result<Dyn> + Send + Sync>;

/// The layers, end tokens and stage loader (`CachedStage`) of the model of `dir` (`m`: its config.json, parsed once, which each stage's loader reads from), by its
/// description's loader (`loader`). The dense lowering's layers, whose loader is the one-GPU route's (`one_gpu_own`: `dense::load_part`), load on one GPU,
/// in stages over several (#614), or whole with every layer across a group of GPUs (src/dynamic/tp.rs), their last layers' matrices in the computer's memory
/// where a caching says so (a dense model larger than its GPU, src/dense_ram.rs); a stage of them across a group is refused in words.
fn cached_stage(dir: &Path, m: &ModelConfig) -> Result<(usize, Vec<i64>, CachedStage)> {
    let (d, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
    if one_gpu_own(&d) == Some(OneGpuOwn::Dense) {
        let low = super::dense::lowered_of(dir, m)?;
        let (owned, m) = (dir.to_path_buf(), std::sync::Arc::new(m.clone()));
        let stage: CachedStage = std::sync::Arc::new(move |st: Stage, o: &Opts, c: Option<&crate::hbg_store::HbCaching>| {
            if super::tp::slicer().is_some() && !(st.first && st.last) {
                return err(format!("{label}: the dense lowering's layers load on one GPU, in stages, or whole across GPUs, not a stage across GPUs"));
            }
            super::dense::load_part(&owned, &m, o, c, Some(st))
        });
        return Ok((low.layers.len(), low.eos, stage));
    }
    let l = loader(&d).map_err(|e| e.context(&label))?;
    let (nl, eos) = (l.ends)(dir, m)?;
    let (owned, m) = (dir.to_path_buf(), std::sync::Arc::new(m.clone()));
    Ok((nl, eos, std::sync::Arc::new(move |st, o: &Opts, c| (l.stage)(&owned, &m, o, st, c))))
}

#[cfg(test)]
mod tests {
    use super::{fit, layer_bytes, plan_cuts, TWELVE_PCT};
    use crate::sizes::layer_of;

    #[test]
    fn cuts_follow_the_room() {
        let per = vec![10u64; 8];
        assert_eq!(plan_cuts(&per, 4, &[(0, 50), (1, 100)]), Some((vec![], vec![1]))); // (the freest holds it all)
        assert_eq!(plan_cuts(&per, 4, &[(0, 50), (1, 50)]), Some((vec![4], vec![0, 1]))); // (even: 2 + 40 and 40 + 2)
        assert_eq!(plan_cuts(&per, 4, &[(0, 30), (1, 30)]), None); // (84 bytes, 60 of room)
        assert_eq!(plan_cuts(&per, 4, &[(0, 5), (1, 45), (2, 45)]), Some((vec![4], vec![1, 2]))); // (no layer fits beside the embedding on GPU 0)
        assert_eq!(layer_of("model.layers.12.mlp.experts.3.w1.weight"), Some(12));
        assert_eq!(layer_of("lm_head.weight"), None);
    }

    /// The matrices a layer in the computer's memory keeps there (src/dense_ram.rs) are the ones the executor's loader puts there: every matrix of the layer's
    /// own products, Muse Spark's attention and latent projections, Kimi-K3's delta and latent attention's and its dense MLP's (not a latent attention's kv_b
    /// or indexer, small tensors, nor a block of experts' own matrices); none of DeepSeek-V4's, nor of the Qwen3.5 layout's, dense or with experts (its row keeps
    /// no layer there: every expert is on its GPU).
    #[test]
    fn the_matrices_a_layer_keeps_in_memory_are_its_loaders() {
        let m = |n: &str| crate::plan::sizing::in_ram("Muse Spark", n);
        assert!(m("model.language_model.layers.3.self_attn.q_proj.weight") && m("model.language_model.layers.3.self_attn.o_proj.weight"));
        assert!(m("model.language_model.layers.0.mlp.pre_expert_proj.weight") && m("model.language_model.layers.0.mlp.post_expert_proj.weight"));
        assert!(!m("model.language_model.layers.0.self_attn.q_norm.weight") && !m("model.language_model.layers.0.mlp.experts.gate_up_proj"));
        assert!(!m("model.language_model.layers.0.mlp.gate.weight") && !m("model.language_model.embed_tokens.weight"));
        let k = |n: &str| crate::plan::sizing::in_ram("Kimi-K3", n);
        let l = |x: &str| format!("language_model.model.layers.{x}");
        assert!(k(&l("2.self_attn.f_a_proj.weight")) && k(&l("0.self_attn.o_proj.weight")) && k(&l("0.mlp.gate_proj.weight")));
        assert!(k(&l("3.self_attn.q_a_proj.weight")) && k(&l("3.self_attn.kv_a_proj_with_mqa.weight")) && k(&l("3.self_attn.o_proj.weight")));
        assert!(!k(&l("3.self_attn.kv_b_proj.weight")) && !k(&l("3.self_attn.indexer.wq_b.weight")) && !k(&l("3.self_attn.indexer.weights_proj.weight")));
        assert!(!k(&l("1.self_attn.q_conv1d.weight")) && !k(&l("1.block_sparse_moe.shared_experts.up_proj.weight")));
        assert!(!k(&l("1.block_sparse_moe.routed_expert_down_proj.weight")) && !k(&l("1.block_sparse_moe.experts.0.w1.weight_packed")));
        assert!(!crate::plan::sizing::in_ram("DeepSeek-V4", "model.layers.0.self_attn.wo.weight"));
        let q = |n: &str| crate::plan::sizing::in_ram("Qwen3.5", n);
        assert!(
            !q("model.layers.3.self_attn.q_proj.weight")
                && !q("model.layers.0.linear_attn.in_proj_qkv.weight")
                && !q("model.layers.0.mlp.experts.gate_up_proj")
        );
        assert!(!q("model.layers.0.mlp.shared_expert.up_proj.weight") && !q("model.layers.0.mlp.gate.weight"));
    }

    /// DeepSeek-V4-Flash's released description, which the executor lowers: what a part of another family's is put into, one at a time.
    fn v4_described() -> crate::runtime::describe::Described {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/DeepSeek-V4-Flash-0731.json");
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap()
    }

    /// The parts the CPU reference computes and the executor has no operation for (ERNIE's) are each refused by name where a loader is chosen and where a
    /// description is lowered for a plan, never lowered as the part they extend and never a panic; the description without them has its loader. A part
    /// only ERNIE's lowering runs (`ERNIE_RUNS`) chooses that lowering, which refuses in words what of DeepSeek-V4's it does not take (its hash routing,
    /// its indexers), and every other lowering refuses it by name.
    #[test]
    fn the_parts_the_executor_does_not_run_are_refused_by_name() {
        use crate::runtime::describe::{Described, Source};
        let refused = |d: &Described, part: &str| {
            assert!(part.ends_with("which the executor does not run yet"), "{part}");
            assert_eq!(super::not_run(d), Some(part));
            if super::ERNIE_RUNS.contains(&part) {
                assert_eq!(super::not_run_except(d, super::ERNIE_RUNS), None, "{part}");
                assert!(super::loader(d).is_ok(), "{part}");
                let Err(e) = super::lowered_described(d, 43, 4096) else { panic!("lowered: {part}") };
                assert!(e.msg.starts_with(crate::dynamic::ernie::WHAT) && !e.msg.contains("which the executor does not run yet"), "{}", e.msg);
                return;
            }
            let Err(e) = super::loader(d).map(|_| ()) else { panic!("a loader for: {part}") };
            assert_eq!(e.msg, part);
            let Err(e) = super::lowered_described(d, 43, 4096) else { panic!("lowered: {part}") };
            assert_eq!(e.msg, part);
        };
        let base = v4_described();
        assert_eq!(super::not_run(&base), None);
        assert!(super::loader(&base).is_ok());
        // (a matrix stored transposed; a residual's three scalars stored apart)
        let role = |d: &mut Described, b: usize, r: &str, s: Source| d.blocks[b].iter_mut().find(|(n, _)| n == r).unwrap_or_else(|| panic!("no {r}")).1 = s;
        let mut d = base.clone();
        role(&mut d, 0, "hc_fn", Source::Transposed("model.layers.0.self_attention_hyper_connection.mapping_proj.weight".into()));
        refused(&d, super::STORED_FORM_NOT_RUN);
        let mut d = base.clone();
        role(&mut d, 1, "hc_scale", Source::Rows(["alpha_pre", "alpha_post", "alpha_res"].map(String::from).to_vec()));
        refused(&d, super::STORED_FORM_NOT_RUN);
        let mut d = base.clone();
        d.extra.push(("out_hc_fn".into(), Source::Transposed("model.mhc_contract.hc_head_fn".into())));
        refused(&d, super::STORED_FORM_NOT_RUN);
        // (a block's norm times a low-rank gate of its normed value, A.X-K2's)
        let mut d = base.clone();
        d.desc.blocks[3].norm_in.kind = crate::runtime::kinds::NormKind::GatedRms;
        refused(&d, crate::runtime::kinds::NormKind::GATED_NOT_RUN);
        // (the streams' norm with its epsilon outside the root runs: the block's mix of them says so, and the others' do not)
        use crate::runtime::kinds::{Residual, StreamsP};
        let mut d = base.clone();
        let Residual::Streams(s) = &mut d.desc.blocks[5].residual else { panic!("no streams") };
        s.eps_outside = true;
        assert_eq!(super::not_run(&d), None);
        assert!(super::loader(&d).is_ok());
        let lowered = super::lowered_described(&d, 43, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let mixes = |l: usize| -> Vec<crate::dynamic::StreamsMix> {
            lowered.layers[l].iter().filter_map(|op| if let crate::dynamic::Op::StreamsPre { mix, .. } = op { Some(*mix) } else { None }).collect()
        };
        assert!(matches!(mixes(2)[..], [crate::dynamic::StreamsMix::Hc { .. }, crate::dynamic::StreamsMix::HcOutside { .. }]), "{:?}", mixes(2));
        assert!(mixes(1).iter().all(|m| matches!(m, crate::dynamic::StreamsMix::Hc { .. })));
        // (and every block's, the hyper-head's too, where the model's streams are so; lagged streams' norm is the other form's alone, refused by its name)
        let mut d = base.clone();
        for b in d.desc.blocks.iter_mut() {
            if let Residual::Streams(s) = &mut b.residual {
                s.eps_outside = true;
            }
        }
        let lowered = super::lowered_described(&d, 43, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(matches!(lowered.layers[42].last(), Some(crate::dynamic::Op::StreamsHead { mix: crate::dynamic::HeadMix::WeightedOutside(_), .. })));
        let mut d = base.clone();
        let Residual::Streams(s) = &mut d.desc.blocks[5].residual else { panic!("no streams") };
        (s.eps_outside, s.lagged) = (true, true);
        let e = super::lowered_described(&d, 43, 4096).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(StreamsP::EPS_OUTSIDE_NOT_RUN), "{e}");
        // (streams that do not mix with each other: one block's is enough, and the compressed layers' lowering asks each block's)
        let mut d = base.clone();
        let Residual::Streams(s) = &mut d.desc.blocks[5].residual else { panic!("no streams") };
        (s.apart, s.sinkhorn_iters) = (Some(2.0), 0);
        refused(&d, StreamsP::APART_NOT_RUN);
        // (the n-gram memory's normed form, Hunyuan's: on DeepSeek-V4.1's released description, whose Engram blocks the compressed attention's lowering
        // takes, it is that lowering's to refuse by name: the latent attention's on streams that do not mix runs it)
        let v41 = {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/DeepSeek-V4.1-Flash-1017.json");
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap()
        };
        assert_eq!(super::not_run(&v41), None);
        let mut d = v41.clone();
        let memory = d.desc.blocks.iter_mut().find_map(|b| if let crate::runtime::kinds::Body::Ngram(n) = &mut b.body { Some(n) } else { None });
        memory.expect("an Engram block").form = crate::runtime::kinds::NgramForm::EngramNormed;
        assert_eq!(super::not_run(&d), None);
        let layers = d.desc.blocks.iter().filter(|b| matches!(b.body, crate::runtime::kinds::Body::Ffn(_))).count();
        let Err(e) = super::lowered_described(&d, layers, 4096) else { panic!("lowered") };
        assert!(e.msg.ends_with(crate::runtime::kinds::Ngram::NORMED_ELSEWHERE), "{}", e.msg);
        // (two routers whose scores add; a learned scale an expert: on a layer's experts, and where the experts' kind is made the executor's)
        use crate::runtime::kinds::{Body, Ffn, Router};
        let moe = |d: &mut Described, b: usize, f: &dyn Fn(&mut Router)| {
            let Body::Ffn(Ffn::Moe(m)) = &mut d.desc.blocks[b].body else { panic!("block {b} is no experts'") };
            f(&mut m.router);
            m.clone()
        };
        // (the resident experts take them: two routers of sigmoid scores, and the scale; the compressed attention's experts do not, refused by name where
        // it is lowered)
        let lowered = |d: &Described| super::lowered_described(d, 43, 4096).map(|_| ()).unwrap_err().msg;
        let mut d = base.clone();
        let m = moe(&mut d, 9, &|r| r.routers = 2);
        assert_eq!(super::not_run(&d), None);
        assert!(lowered(&d).contains(Router::ROUTERS_NOT_RUN), "{}", lowered(&d));
        assert!(crate::dynamic::experts::cfg(&m, 4096, 2048).unwrap_err().msg.contains("2 routers whose scores add"), "sqrt-softplus scores");
        let sigmoid =
            crate::runtime::kinds::Moe { router: Router { score: crate::runtime::kinds::RouterScore::Sigmoid, hash: false, ..m.router.clone() }, ..m };
        let c = crate::dynamic::experts::cfg(&sigmoid, 4096, 2048).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((c.router.routers, c.router.scoring), (2, crate::moe::Scoring::Sigmoid));
        let mut d = base.clone();
        let m = moe(&mut d, 9, &|r| r.expert_scale = true);
        assert_eq!(super::not_run(&d), None);
        assert!(lowered(&d).contains(Router::EXPERT_SCALE_NOT_RUN), "{}", lowered(&d));
        assert!(crate::dynamic::experts::cfg(&m, 4096, 2048).is_ok());
        // (the logits' four-part correction)
        let mut d = base.clone();
        d.desc.head.correction = true;
        refused(&d, crate::runtime::kinds::Head::CORRECTION_NOT_RUN);
        // (an output gate from the query latent: on a compressed attention, and on a latent one where its kind is made the executor's)
        use crate::runtime::kinds::{Act, GateFrom, Mixer, OutGate};
        let gate = Some(OutGate { act: Act::Sigmoid, from: GateFrom::Latent, norm: None });
        let mut d = base.clone();
        let Body::Mixer(Mixer::Compressed(c)) = &mut d.desc.blocks[4].body else { panic!("block 4 is no attention") };
        c.gate = gate;
        refused(&d, GateFrom::LATENT_NOT_RUN);
        // (the low-rank mix of the heads' outputs)
        let mut d = base.clone();
        let Body::Mixer(Mixer::Compressed(c)) = &mut d.desc.blocks[4].body else { panic!("block 4 is no attention") };
        c.head_mix = 16;
        refused(&d, crate::runtime::kinds::HEAD_MIX_NOT_RUN);
        // (a latent attention's window beside the picks, its indexer's own pairing and groups, its heads' mix and its gate from the latent: on GLM-5.3's
        // released description, whose latent attention the executor lowers, and where the latent attention's kind is made the executor's)
        let glm = {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/GLM-5.3.json");
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap()
        };
        assert_eq!(super::not_run(&glm), None);
        use crate::runtime::kinds::{Indexer, Mla, RopeStyle};
        let at = glm.desc.blocks.iter().position(|b| matches!(&b.body, Body::Mixer(Mixer::Mla(x)) if x.indexer.as_ref().is_some_and(|i| !i.shared))).unwrap();
        let with = |f: &dyn Fn(&mut Mla)| {
            let mut d = glm.clone();
            let Body::Mixer(Mixer::Mla(x)) = &mut d.desc.blocks[at].body else { panic!("block {at}") };
            f(x);
            let kind = x.clone();
            (d, kind)
        };
        let of =
            |x: &Mla| crate::dynamic::mla::MlaOp::of(x, crate::dynamic::mla::MlaIn::Fused { w: 0 }, 1, 2, 3, 4, false, Some(5)).map(|_| ()).unwrap_err().msg;
        // (sinks, a window with no indexer, and an indexer of groups its own, are the operation's: not refused, and where the kernels read them)
        for (edit, sinks, window) in [
            (&(|x: &mut Mla| x.sinks = true) as &dyn Fn(&mut Mla), true, None),
            (&|x: &mut Mla| (x.indexer, x.window, x.sinks) = (None, Some(512), true), true, Some(512)),
        ] {
            let (d, kind) = with(edit);
            assert_eq!(super::not_run(&d), None);
            let op = crate::dynamic::mla::MlaOp::of(&kind, crate::dynamic::mla::MlaIn::Fused { w: 0 }, 1, 2, 3, 4, false, Some(5)).unwrap();
            assert_eq!((op.sinks.is_some(), op.window), (sinks, window));
        }
        let (d, kind) = with(&|x: &mut Mla| {
            let n = crate::runtime::kinds::Norm::rms(1e-5);
            x.indexer.as_mut().unwrap().form = crate::runtime::kinds::IndexForm::Grouped { key: n, pool: n };
        });
        assert_eq!(super::not_run(&d), None);
        let op = crate::dynamic::mla::MlaOp::of(&kind, crate::dynamic::mla::MlaIn::Fused { w: 0 }, 1, 2, 3, 4, false, Some(5));
        // (GLM-5.3's indexer keys a token: groups of one, which no group's key pools, are refused by the kernels' words)
        let blocks = kind.indexer.as_ref().unwrap().block;
        match op {
            Ok(op) => assert!(blocks > 1 && op.indexer.is_some_and(|x| x.groups.is_some() && x.pick.own)),
            Err(e) => assert!(blocks == 1 && e.msg.contains("groups of more than one token"), "{}", e.msg),
        }
        for (edit, part) in [
            (&(|x: &mut Mla| x.window = Some(128)) as &dyn Fn(&mut Mla), Mla::WINDOW_NOT_RUN),
            (
                &|x: &mut Mla| {
                    let n = crate::runtime::kinds::Norm::rms(1e-5);
                    let ix = x.indexer.as_mut().unwrap();
                    (ix.form, ix.shared) = (crate::runtime::kinds::IndexForm::Grouped { key: n, pool: n }, true);
                },
                Indexer::GROUPED_NOT_RUN,
            ),
            (&|x: &mut Mla| x.head_mix = 16, crate::runtime::kinds::HEAD_MIX_NOT_RUN),
            (&|x: &mut Mla| x.gate = gate, GateFrom::LATENT_NOT_RUN),
        ] {
            let (d, kind) = with(edit);
            assert_eq!(super::not_run(&d), Some(part));
            assert_eq!(super::loader(&d).map(|_| ()).unwrap_err().msg, part);
            assert!(of(&kind).contains(part), "{part}: {}", of(&kind));
        }
        // (an indexer's rotary in halves, DeepSeek-V3.2's indexer as A.X-K2 has it: the plain residuals' lowering takes it (`PLAIN_RUNS`,
        // `MlaOp::of_halves`), the operation turning the indexer's channels in halves; the operation as the other lowerings make it refuses it by name)
        let halves = &|x: &mut Mla| x.indexer.as_mut().unwrap().rope_style = Some(RopeStyle::Half);
        let (d, kind) = with(halves);
        assert_eq!((super::not_run(&d), super::not_run_except(&d, super::PLAIN_RUNS)), (Some(Indexer::ROPE_STYLE_NOT_RUN), None));
        assert!(super::loader(&d).is_ok() && of(&kind).contains(Indexer::ROPE_STYLE_NOT_RUN));
        let low = super::lowered_described(&d, d.desc.blocks.len() / 2, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let turned: Vec<bool> =
            low.layers.iter().flatten().filter_map(|o| if let crate::dynamic::Op::Mla(a) = o { Some(a.parts.index_half) } else { None }).collect();
        assert_eq!(turned.iter().filter(|x| **x).count(), 1, "the one layer whose indexer was edited");
        // (Mistral Large's forms of a latent attention are the plain residuals' lowering's: under residual streams they are refused by their name, by the
        // choice of a loader and by the lowering itself; on GLM-5.3's plain residuals the choice takes them)
        let flash = {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm5_next_config.json");
            crate::runtime::describe::describe(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap()
        };
        let fat = flash.desc.blocks.iter().position(|b| matches!(&b.body, Body::Mixer(Mixer::Mla(_)))).unwrap();
        for edit in [
            &(|x: &mut Mla| x.pos_scale = true) as &dyn Fn(&mut Mla),
            &|x: &mut Mla| x.kv_from = Some(0),
            &|x: &mut Mla| x.rope_learned = true,
            &|x: &mut Mla| x.indexer.as_mut().unwrap().pos_scale = true,
        ] {
            let mut d = flash.clone();
            let Body::Mixer(Mixer::Mla(x)) = &mut d.desc.blocks[fat].body else { panic!("block {fat}") };
            edit(x);
            assert_eq!(super::loader(&d).map(|_| ()).unwrap_err().msg, format!("its layers hold {}", Mla::PLAIN_ONLY));
            let e = crate::dynamic::lower::glm(&d, vec![2], 4096, &super::Stage::whole(d.desc.blocks.len() / 2)).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(Mla::PLAIN_ONLY), "{e}");
            let (plain, _) = with(edit);
            assert!(super::loader(&plain).is_ok());
        }
        // (A.X-K2's forms: a block's gated norm before it, the queries' product of the normed and the raw latent, the gate's rows in it. On GLM-5.3's
        // plain residuals the choice takes them, and the lowering makes the gate's operation after the norm's and the product's shape; under residual
        // streams each is refused by its name; a gated norm after a block by its name everywhere)
        use crate::runtime::kinds::NormKind;
        let mut d = glm.clone();
        let l = at / 2;
        d.desc.blocks[at].norm_in.kind = NormKind::GatedRms;
        let h = d.desc.hidden;
        for (role, shape) in [("norm_in_gate_down", vec![16, h]), ("norm_in_gate_up", vec![h, 16])] {
            let name = format!("model.layers.{l}.input_layernorm.{role}");
            d.blocks[at].push((role.to_string(), Source::Tensor(name.clone())));
            d.shapes.insert(name, shape);
        }
        assert_eq!((super::not_run(&d), super::not_run_except(&d, super::PLAIN_RUNS)), (Some(NormKind::GATED_NOT_RUN), None));
        assert!(super::loader(&d).is_ok());
        let low = super::lowered_described(&d, d.desc.blocks.len() / 2, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let gates = |ops: &[crate::dynamic::Op]| -> Vec<(usize, usize)> {
            ops.iter().enumerate().filter_map(|(i, o)| if let crate::dynamic::Op::NormGate { rank, .. } = o { Some((i, *rank)) } else { None }).collect()
        };
        for (j, ops) in low.layers.iter().enumerate() {
            // (after the layer's first norm: the model's first layer's is then the layer's own first operation, not the description's)
            let want = if j == l { vec![(if l == 0 { 1 } else { 2 }, 16)] } else { Vec::new() };
            assert_eq!(gates(ops), want, "layer {j}");
        }
        let crate::dynamic::Op::NormGate { x, down, up, .. } = low.layers[l][gates(&low.layers[l])[0].0] else { panic!() };
        assert_eq!((x, low.width(crate::dynamic::Slot::Mid), low.width(crate::dynamic::Slot::Hq)), (crate::dynamic::Slot::H, 16, h));
        assert!(low.small[down].ends_with("norm_in_gate_down") && low.small[up].ends_with("norm_in_gate_up"));
        let mut after = glm.clone();
        after.desc.blocks[at].norm_out = Some(d.desc.blocks[at].norm_in);
        assert_eq!(super::not_run_except(&after, super::PLAIN_RUNS), Some(NormKind::GATED_NOT_RUN));
        let (fused, kind) = with(&|x: &mut Mla| (x.q_raw, x.gate) = (true, Some(OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None })));
        assert_eq!((kind.plain_only(), super::not_run(&fused)), (Some(Mla::FUSED_PLAIN_ONLY), None));
        assert!(super::loader(&fused).is_ok());
        let low = super::lowered_described(&fused, fused.desc.blocks.len() / 2, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let op = low.layers[l].iter().find_map(|o| if let crate::dynamic::Op::Mla(a) = o { Some(a) } else { None }).unwrap();
        let q_b = &low.mats[op.q_b];
        assert_eq!((op.q_raw, op.q_gate, q_b.rows, q_b.cols), (true, true, kind.heads * (kind.nope + kind.rope_dim + kind.v_dim), 2 * kind.q_lora.unwrap()));
        for edit in [&(|x: &mut Mla| x.q_raw = true) as &dyn Fn(&mut Mla), &|x: &mut Mla| {
            x.gate = Some(OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None })
        }] {
            let mut d = flash.clone();
            let Body::Mixer(Mixer::Mla(x)) = &mut d.desc.blocks[fat].body else { panic!("block {fat}") };
            edit(x);
            assert_eq!(super::loader(&d).map(|_| ()).unwrap_err().msg, format!("its layers hold {}", Mla::FUSED_PLAIN_ONLY));
            let e = crate::dynamic::lower::glm(&d, vec![2], 4096, &super::Stage::whole(d.desc.blocks.len() / 2)).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(Mla::FUSED_PLAIN_ONLY), "{e}");
        }
        let mut d = flash.clone();
        d.desc.blocks[fat].norm_in.kind = NormKind::GatedRms;
        assert_eq!(super::loader(&d).map(|_| ()).unwrap_err().msg, NormKind::GATED_NOT_RUN);
        let mut d = flash.clone();
        let Body::Mixer(Mixer::Mla(x)) = &mut d.desc.blocks[fat].body else { panic!("block {fat}") };
        halves(x);
        assert_eq!(super::loader(&d).map(|_| ()).unwrap_err().msg, Indexer::ROPE_STYLE_NOT_RUN);
        // (a drafter beside logits of the four-part correction: refused by name where its head is lowered)
        let mut d = base.clone();
        d.desc.head.correction = true;
        let vo = crate::dynamic::deepseek_v4::V4Opts::of(crate::weights::Layout::Tiered, 4096);
        let e =
            crate::dynamic::lower::draft_head(&d, vec![1], 4096, |d, e, mp| crate::dynamic::lower_comp::Lowered::of(d, e, mp, &vo)).map(|_| ()).unwrap_err();
        assert!(e.msg.ends_with(crate::runtime::kinds::DSpark::CORRECTED_NOT_RUN), "{}", e.msg);
        // (and by each lowering itself, whatever chose it: the dense one's, of a plain decoder with the correction)
        let plain = serde_json::json!({"architectures": ["X"], "model_type": "llama", "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "max_position_embeddings": 4096, "hidden_act": "silu", "tie_word_embeddings": false});
        let mut d = crate::runtime::describe::describe(&plain).unwrap();
        assert!(crate::dynamic::lower::dense(&d, vec![2], 4096).is_ok());
        d.desc.head.correction = true;
        let Err(e) = crate::dynamic::lower::dense(&d, vec![2], 4096) else { panic!("lowered") };
        assert_eq!(e.msg, crate::runtime::kinds::Head::CORRECTION_NOT_RUN);
    }

    /// A plan of experts in the computer's memory across GPUs opens the latent block's cache across them (src/dynamic/tp_cache.rs) by the description's
    /// kind, not the family's name: Kimi-K3's released config has such experts; GLM-5.3-Flash's (experts on the layer's input) and DeepSeek-V4's do not.
    #[test]
    fn the_cache_across_gpus_is_the_latent_blocks() {
        let describe = |text: &str| crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
        let fixture = |f: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
        let config = |f: &str| {
            let h: serde_json::Value = serde_json::from_str(&fixture(f)).unwrap();
            h["config"].as_str().unwrap().to_string()
        };
        assert!(super::latent_experts_of(&describe(&config("headers/Kimi-K3.json"))));
        assert!(!super::latent_experts_of(&describe(&fixture("glm5_next_config.json"))));
        assert!(!super::latent_experts_of(&describe(&config("headers/DeepSeek-V4-Flash-0731.json"))));
    }

    /// The dynamic route's loader is chosen by the layer kinds a description holds, not by a family's name: each released config (the random models' where none
    /// is here) is lowered by the loader of its kinds, and a description of kinds no loader of the route lowers (Gemma 4's, the plain dense kind's) is refused
    /// in words. The family a support row names is its row's (its layers split on the route).
    #[test]
    fn the_loader_is_chosen_by_the_descriptions_kinds() {
        use super::Lowering::*;
        let fixture = |f: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
        let header = |f: &str| {
            let h: serde_json::Value = serde_json::from_str(&fixture(f)).unwrap();
            h["config"].as_str().unwrap().to_string()
        };
        let lowering = |text: &str| super::lowering(&crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap());
        let q35: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
        let q38 = q35["Qwen/Qwen3.8-27B"].to_string();
        for (text, want) in [
            (header("headers/DeepSeek-V4-Flash-0731.json"), Compressed),
            (fixture("nemotron_h_config.json"), Mamba2),
            (fixture("nemotron_h_moetoy_config.json"), Mamba2),
            (fixture("glm5_next_config.json"), DeltaStreams),
            (fixture("glm5_next_tiny_config.json"), DeltaStreams),
            (header("headers/Kimi-K3.json"), DeltaDepth),
            (q38.clone(), GatedDelta),
            (fixture("qwen35moe_tiny_config.json"), GatedDelta),
            (fixture("qwen4x_config.json"), GatedStreams),
        ] {
            assert_eq!(lowering(&text).unwrap(), want, "{}", &text[..text.len().min(120)]);
        }
        #[cfg(feature = "dev")]
        assert_eq!(lowering(crate::muse_ref::RANDOM_CONFIG).unwrap(), GatedResidual);
        let (gemma, dense) = (header("headers/gemma-4-12B-it.json"), header("dense_tiny_manifest.json"));
        for text in [&gemma, &dense] {
            assert!(lowering(text).unwrap_err().msg.contains("no loader of the dynamic route lowers its layer kinds"));
        }
        assert_eq!((super::family(&q38), super::family(&fixture("nemotron_h_config.json"))), (Some("Qwen3.5"), Some("Nemotron-H")));
        assert_eq!((super::family(&gemma), super::family(&dense)), (None, None));
    }

    /// The one-GPU route's lossy levels load a model by the loader of its description's layer kinds (`one_gpu`), as the dynamic route's is chosen, not by
    /// its family's name: every fixture config of a row whose plans that route loads (a row with lossy levels on one GPU, `Support::lossy`, and the plain
    /// dense kind's) is loaded by the loader of the engine its row's plans name (`Lossy::kind`), as the command line chose it before: attention whose layers
    /// end in a scalar after their add by Gemma 4's loader, with its draft model and every expert on the GPU; the dense lowering's layers by the dense loader,
    /// its experts in the expert cache and its failures said with the plan's need; Mamba-2 by the Nemotron-H layout's loader, its experts in the lossy route's
    /// store; the gated delta rule by the Qwen3.5 layout's, its experts in the expert cache. A description the dynamic route's loaders alone lower is refused
    /// in words.
    #[test]
    fn the_one_gpu_loader_is_chosen_by_the_descriptions_kinds() {
        use super::{KeptIn, Lowering, OneGpuOwn};
        use crate::plan::Kind;
        let mut seen = std::collections::BTreeMap::<String, usize>::new();
        for (name, cfg) in crate::addfamily::fixture_configs(&crate::addfamily::tree()).unwrap() {
            let Ok(m) = crate::runtime::config::ModelConfig::parse(&cfg.to_string()) else { continue };
            let Some(row) = m.family().map(crate::support::row) else { continue };
            let kind = match (row.lossy, row.route.sizing) {
                (Some(l), _) => l.kind,
                (None, crate::support::Sizing::Dense) => Kind::Qwen3,
                _ => continue,
            };
            let Ok(d) = crate::runtime::describe::describe_config(&m) else { continue };
            let one = super::one_gpu(&d).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            let own = super::one_gpu_own(&d);
            let arm = (own, own.is_none().then(|| super::lowering(&d).unwrap()));
            let want = match kind {
                Kind::Gemma4 => ((Some(OneGpuOwn::ScaledAdd), None), (true, KeptIn::Gpu, false)),
                Kind::Qwen3 => ((Some(OneGpuOwn::Dense), None), (false, KeptIn::Cache, true)),
                Kind::NemotronH => ((None, Some(Lowering::Mamba2)), (false, KeptIn::Store, false)),
                // (Qwen4's row: the gated residuals' streams, whose plans its own loader loads on the one-GPU route as the Qwen3.5 layout's does)
                Kind::Qwen35 if row.family == crate::support::Family::Qwen4 => ((None, Some(Lowering::GatedStreams)), (false, KeptIn::Cache, false)),
                Kind::Qwen35 => ((None, Some(Lowering::GatedDelta)), (false, KeptIn::Cache, false)),
                Kind::Dynamic => panic!("{name}: a row of the one-GPU route whose plans the dynamic route loads"),
            };
            assert_eq!((arm, (one.drafts, one.kept, one.need_words)), want, "{name}: {kind:?}");
            // (a block draft model beside every family)
            assert!(one.blocks, "{name}: {kind:?}");
            *seen.entry(format!("{kind:?}")).or_default() += 1;
        }
        assert_eq!(seen.keys().map(String::as_str).collect::<Vec<_>>(), ["Gemma4", "NemotronH", "Qwen3", "Qwen35"], "{seen:?}");
        // (the dynamic route's kinds alone: Kimi-K3's)
        let h: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/Kimi-K3.json")).unwrap(),
        )
        .unwrap();
        let kimi = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
        let Err(e) = super::one_gpu(&kimi) else { panic!("Kimi-K3 on the one-GPU route") };
        assert!(e.msg.starts_with("no loader of the one-GPU route's lossy levels lowers its layer kinds"), "{}", e.msg);
    }

    /// The expert cache's plan: the dense bytes cut over every GPU (even where one would hold them), each stage's room after them as places for its experts.
    #[test]
    fn places_follow_the_room_left() {
        use super::{places_plan, places_plan_dense};
        // (8 layers of 10 dense bytes, the first with no experts, 4 bytes besides; 2 GPUs of 100: 42 and 42 dense, 58 left each for 3 and 4 expert layers of 2-byte experts)
        let (dense, moe) = (vec![10u64; 8], (0..8).map(|l| l > 0).collect::<Vec<_>>());
        assert_eq!(places_plan(&dense, 4, &moe, &[(0, 100), (1, 100)], 2, 64, 4), Some((vec![4], vec![0, 1], vec![9, 7])));
        // (at most the experts a layer has; fewer than `least` places: none)
        assert_eq!(places_plan(&dense, 4, &moe, &[(0, 100), (1, 100)], 2, 5, 4).map(|p| p.2), Some(vec![5, 5]));
        assert_eq!(places_plan(&dense, 4, &moe, &[(0, 50), (1, 50)], 2, 64, 4), None);
        // (the same places for every layer first: 3 GPUs of 100 for 8 layers of 10, 7 of them with experts; 11 places a layer (32 bytes) fit them as 3, 3 and 2
        // layers, 12 do not; then each GPU's room left over: 68 for 2 expert layers, 70 for 3, 78 for 2)
        assert_eq!(places_plan(&dense, 4, &moe, &[(0, 100), (1, 100), (2, 100)], 2, 64, 4), Some((vec![3, 6], vec![0, 1, 2], vec![17, 11, 19])));
        // (one GPU too small for a token's experts besides the layers' weights: the last layers' dense matrices in the computer's memory, as few as fit, and one slot of the largest on the GPU)
        let ram = vec![3u64; dense.len()];
        assert_eq!(
            places_plan_dense(&dense, 4, &moe, &[(0, 100)], 2, 64, 4, &ram, &[]).map(|p| p.3),
            places_plan(&dense, 4, &moe, &[(0, 100)], 2, 64, 4).map(|_| 0)
        );
        let tight = dense.iter().sum::<u64>() + 4 + moe.iter().filter(|&&m| m).count() as u64 * 4 * 2 - 7;
        let got = places_plan_dense(&dense, 4, &moe, &[(0, tight)], 2, 64, 4, &ram, &[]).expect("fits with dense layers in the computer's memory");
        assert!(places_plan(&dense, 4, &moe, &[(0, tight)], 2, 64, 4).is_none());
        assert!(got.3 >= 1 && got.4 == 3 * got.3 as u64 - 3, "{got:?}");
        assert_eq!(places_plan_dense(&dense, 4, &moe, &[(0, 10)], 2, 64, 4, &ram, &[]), None);
    }

    /// An FP8 release on HBM GPUs: plain where that fits, coded where only that does, no cut where neither; coded alone on other GPUs.
    #[test]
    fn fp8_is_plain_where_it_fits_and_coded_where_only_that_does() {
        let dir = std::env::temp_dir().join(format!("glyd-fit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // (two layers of one FP8 matrix each, 256 x 1,024 bytes, and a bf16 head of 256 x 256)
        let header = r#"{"model.layers.0.mlp.w.weight":{"dtype":"F8_E4M3","shape":[256,1024],"data_offsets":[0,262144]},"model.layers.1.mlp.w.weight":{"dtype":"F8_E4M3","shape":[256,1024],"data_offsets":[262144,524288]},"lm_head.weight":{"dtype":"BF16","shape":[256,256],"data_offsets":[524288,655360]}}"#;
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend(header.as_bytes());
        f.resize(f.len() + 655360, 0);
        std::fs::write(dir.join("model.safetensors"), f).unwrap();
        let (raw, base) = layer_bytes(&dir, 2, 100).unwrap();
        assert_eq!((raw, base), (vec![262144, 262144], 131072 * 72 / 100));
        let (plain, coded) = (2 * (262144 * 113 / 100) + base, 2 * (262144 * 90 / 100) + base);
        let one = |room: u64, hbm: bool| {
            fit(&dir, 2, &[(0, room)], hbm, false).map(|(b, c, switched, _)| (b.0.iter().sum::<u64>() + b.1, c.is_some(), switched)).unwrap()
        };
        assert_eq!(one(plain, true), (plain, true, false));
        assert_eq!(one(plain - 1, true), (coded, true, true));
        assert_eq!(one(coded - 1, true), (coded, false, false));
        assert_eq!(one(coded, false), (coded, true, false));
        // (a loader that takes the 12-bit layout: the bf16 head in it where it fits, else tiered, plain FP8 first)
        let base12 = 131072 * TWELVE_PCT / 100;
        let (plain12, coded12) = (plain - base + base12, coded - base + base12);
        let one12 = |room: u64| {
            fit(&dir, 2, &[(0, room)], true, true).map(|(b, c, switched, twelve)| (b.0.iter().sum::<u64>() + b.1, c.is_some(), switched, twelve)).unwrap()
        };
        assert_eq!(one12(plain12), (plain12, true, false, true));
        assert_eq!(one12(plain12 - 1), (plain, true, false, false));
        assert_eq!(one12(plain - 1), (coded12, true, true, true));
        assert_eq!(one12(coded12 - 1), (coded, true, true, false));
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// Every lowering packs the ends of a vocabulary whose rows the library does not pack (`lower::pack_ends`), on every fixture config that lowers and on
    /// Muse Spark's random model: with its vocabulary 30 past a multiple of 64, the embedding and the head it names are their tensors and zero rows to the
    /// next 64, neither is held as saved (an embedding held so has no operation that reads it: "the embedding is not packed"), the logits are that wide,
    /// the entries past the vocabulary are masked (after the description's own, where it masks some up to its last), and the layers are those of the same
    /// config with the padded vocabulary, which lowers as it did, unpadded. A config whose head masks entries that end before its vocabulary's last
    /// (Alpamayo 2 Super's) is refused in words. Tied and with a head of its own, as the fixtures are: both among the dense lowering's and the Qwen3.5
    /// layout's, with experts and without; a head of its own on every other.
    #[cfg(feature = "dev")]
    #[test]
    fn every_lowering_packs_the_ends_of_a_vocabulary_that_does_not_pack() {
        use std::collections::BTreeMap;
        fn set(v: &mut serde_json::Value, from: usize, to: usize) {
            match v {
                serde_json::Value::Object(o) => o.iter_mut().for_each(|(k, x)| {
                    if k == "vocab_size" && x.as_u64() == Some(from as u64) {
                        *x = to.into();
                    } else {
                        set(x, from, to);
                    }
                }),
                serde_json::Value::Array(a) => a.iter_mut().for_each(|x| set(x, from, to)),
                _ => {}
            }
        }
        let dir = std::env::temp_dir().join(format!("glyd-odd-vocab-{}", std::process::id()));
        crate::muse_ref::random(&dir).unwrap();
        let muse: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut configs = crate::addfamily::fixture_configs(&crate::addfamily::tree()).unwrap();
        configs.push(("Muse Spark's random model".into(), muse));
        // (each family's configs lowered: tied, with a head of its own, with experts)
        let mut seen: BTreeMap<&'static str, [usize; 3]> = BTreeMap::new();
        let mut two_ranges = Vec::new();
        for (name, cfg) in configs {
            let Ok(d0) = crate::runtime::describe::describe(&cfg) else { continue };
            let v0 = d0.desc.vocab;
            let (odd, to) = (v0.next_multiple_of(64) + 30, v0.next_multiple_of(64) + 64);
            let lowered = |vocab: usize| {
                let mut c = cfg.clone();
                set(&mut c, v0, vocab);
                let d = crate::runtime::describe::describe(&c).ok().filter(|d| d.desc.vocab == vocab)?;
                let nl = crate::runtime::config::ModelConfig::from_value(&c).ok()?.layers().unwrap_or(0);
                Some((super::lowered_described(&d, nl, 1024), d))
            };
            // (a config whose vocabulary is no one number of it, or that no lowering takes: a tiny model of heads the kernels do not run)
            let (Some((Ok(even), _)), Some((low, d))) = (lowered(to), lowered(odd)) else { continue };
            let low = match low {
                Ok(low) => low,
                Err(e) => {
                    assert!(e.msg.contains("two ranges of entries never written") && even.masked.is_some_and(|m| (m.1 as usize) < to), "{name}: {}", e.msg);
                    two_ranges.push(name);
                    continue;
                }
            };
            let from = even.masked.map_or(odd as u32, |m| m.0);
            assert_eq!((low.vocab, low.masked, even.vocab), (to, Some((from, to as u32)), to), "{name}");
            assert!(even.masked.is_none_or(|m| m == (from, to as u32)), "{name}: {:?}", even.masked);
            assert_eq!((low.embed, low.lm, low.mats.len()), (even.embed, even.lm, even.mats.len()), "{name}");
            // (the layers are the padded vocabulary's, but where an operation reads the vocabulary as a number: an averaged n-gram embedding's radix
            // (LongCat-Flash-Lite's) is the model's vocabulary, not the logits' width)
            let (a, b) = (format!("{:?}", low.layers), format!("{:?}", even.layers));
            let counts = |d: &crate::dynamic::ModelDesc| d.layers.iter().map(Vec::len).collect::<Vec<_>>();
            assert!(a == b || (a.contains(&format!("radix: {odd},")) && b.contains(&format!("radix: {to},")) && counts(&low) == counts(&even)), "{name}");
            let rows_of = |n: &str| d.shapes.get(n).map(|s| s[0]);
            let ends = if low.lm == low.embed { vec![low.embed] } else { vec![low.embed, low.lm] };
            // (the compressed attention's lowering names its tensors in a plan: its loader pads the two, `deepseek_v4::ends_rows`)
            for k in ends.into_iter().filter(|_| !low.mats.is_empty()) {
                let (o, e) = (&low.mats[k], &even.mats[k]);
                assert_eq!((o.rows, o.cols, &o.members[..]), (to, e.cols, &[e.members[0].clone(), crate::weights::ZERO_ROWS.to_string()][..]), "{name}");
                // (the tensor's rows are the vocabulary's, where the description says its shape: Muse Spark's config alone says none)
                assert_eq!((e.rows, e.members.len(), rows_of(&o.members[0]).unwrap_or(odd)), (to, 1, odd), "{name}");
                assert!(!crate::dynamic::held_as_saved(&low, k, &rows_of) && !crate::dynamic::held_as_saved(&even, k, &|_| Some(to)), "{name}: matrix {k}");
            }
            // (a scale a vocabulary entry, Dory's: one of each entry the padded head has, zeros past the vocabulary's)
            if let Some(c) = low.logit_chan {
                let form = low.forms.iter().find(|x| x.0 == c).map(|x| x.1);
                assert!(matches!(form, Some(crate::dynamic::SmallForm::ChanTo { n, to: t, .. }) if (n, t) == (odd, to)), "{name}: {form:?}");
            }
            let experts = low.layers.iter().flatten().any(|op| matches!(op, crate::dynamic::Op::Moe(_)));
            let n = seen.entry(low.family).or_default();
            (n[0], n[1], n[2]) = (n[0] + (d.head.is_none()) as usize, n[1] + d.head.is_some() as usize, n[2] + experts as usize);
        }
        assert_eq!(two_ranges, ["headers/Alpamayo2-Super.json"]);
        let families: Vec<&str> = seen.keys().copied().collect();
        let want = [
            "DeepSeek-V4",
            "ERNIE 5.5",
            "GLM-5.3",
            "GLM-5.3-Flash",
            "Gemma 4",
            "Hunyuan",
            "Kimi-K3",
            "Muse Spark",
            "Nemotron-H",
            "Qwen3.5",
            "Qwen3.8-Flash-Next",
            "Qwen4",
            "a delta and gated attention model on the depth mix",
            "a delta and latent attention model",
            "a latent attention model",
            "an Inkling 2 model",
            "encoder layers",
            "normalized layers",
            "plain dense",
        ];
        assert_eq!(families, want, "every lowering's family: {seen:?}");
        // (tied and with a head of its own, with experts and without, where a layout has releases of each)
        for family in ["plain dense", "Qwen3.5"] {
            let [tied, own, experts] = seen[family];
            assert!(tied >= 3 && own >= 3 && experts >= 2 && experts < tied + own, "{family}: {:?}", seen[family]);
        }
        assert!(seen.values().map(|n| n[0] + n[1]).sum::<usize>() >= 80, "{seen:?}");
    }
    /// The families whose loader holds its lowering to a description of its own of the same config (`lower::agree`: Nemotron-H's, GLM-5.3-Flash's and
    /// Kimi-K3's) agree on a vocabulary whose rows do not pack: both readings are the padded width with the entries past the vocabulary masked, so the
    /// loader's lowering of the directory is the one `lowered_described` gives, and the model is not refused as two readings that differ.
    #[cfg(feature = "dev")]
    #[test]
    fn a_family_held_to_its_own_description_agrees_on_a_vocabulary_that_does_not_pack() {
        use crate::dynamic::Stage;
        let dir = std::env::temp_dir().join(format!("glyd-odd-vocab-agree-{}", std::process::id()));
        // (the directory's config.json with its vocabulary 30 past the next 64: the vocabulary it then has)
        let odd = |dir: &std::path::Path| -> usize {
            let p = dir.join("config.json");
            let text = std::fs::read_to_string(&p).unwrap();
            let was = super::config_num(&text, "vocab_size").unwrap();
            let now = was.next_multiple_of(64) + 30;
            let edited = text
                .replace(&format!("\"vocab_size\":{was}"), &format!("\"vocab_size\":{now}"))
                .replace(&format!("\"vocab_size\": {was}"), &format!("\"vocab_size\": {now}"));
            assert_ne!(edited, text, "{}", p.display());
            std::fs::write(&p, edited).unwrap();
            now
        };
        let held = |what: &str, low: crate::ffi::Result<crate::dynamic::ModelDesc>, vocab: usize| {
            let low = low.unwrap_or_else(|e| panic!("{what}: {}", e.msg));
            let to = vocab.next_multiple_of(64);
            assert_eq!((low.vocab, low.masked), (to, Some((vocab as u32, to as u32))), "{what}");
            for k in [low.embed, low.lm] {
                assert_eq!((low.mats[k].rows, low.mats[k].members.last().map(String::as_str)), (to, Some(crate::weights::ZERO_ROWS)), "{what}: matrix {k}");
            }
        };
        let _ = std::fs::remove_dir_all(&dir);
        crate::kcheck_nh::random(&dir, 0, 16).unwrap();
        let v = odd(&dir);
        let c = crate::nemotron::ConfigNemotronH::load(&dir).unwrap();
        held("Nemotron-H", crate::dynamic::nemotron::lowered(&dir, &c, &Stage::whole(c.layers)), v);
        let _ = std::fs::remove_dir_all(&dir);
        crate::glm::random(&dir, false, None).unwrap();
        let v = odd(&dir);
        let c = crate::glm::ConfigGlm::load(&dir).unwrap();
        held("GLM-5.3-Flash", crate::dynamic::glm::lowered(&dir, &c, &Stage::whole(c.layers)), v);
        let _ = std::fs::remove_dir_all(&dir);
        crate::kimi_ref::random(&dir, 1, true, 8).unwrap();
        let v = odd(&dir);
        let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
        let w32 = crate::dynamic::kimi::dtypes(&glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap(), &c).unwrap();
        held("Kimi-K3", crate::dynamic::kimi::lowered(&dir, &c, &Stage::whole(c.layers), &w32, false), v);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
