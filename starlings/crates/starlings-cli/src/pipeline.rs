//! GLY-188: one chat request through two warm `glyd-engine rangeworker` stages held by enrolled
//! worker daemons. The coordinator owns the client, the per-request plan, leases and grants;
//! the first stage tokenizes, embeds and returns text; the last stage samples. Boundaries and
//! tokens cross enrolled TLS directly between the stages under their delegated grants.
use crate::{
    api::coordinator::{Admitted, Asked},
    routes::{PipelineRoute, StageRoute},
    trace::{End, live::Live},
};
use serde::{Deserialize, Serialize};
use starlings_adapters::partial::{
    self, BoundaryContract, RunChunk, StepIdentity,
    glyd::{self, Event, Output, StepRow},
};
use starlings_protocol::{
    BoundedU32, ChatMessageRole, ControlRequest, DATA_PAYLOAD_LIMIT, DataControl, DataScope,
    Decimal, Digest, FixtureMode, GenerationId, Lease, LeaseId, MAX_DECODE_ROWS, NodeId, Operation,
    PlacementPlan, ProfileWorkload, RequestId, Sampling, Session, SessionId, SessionState,
    TensorHeader, TensorHeaderDtype, TensorHeaderPhase, TensorHeaderTensorRole, TokenIds, Version,
};
use starlings_security::{
    AuthorityEpoch, ClientAdmission, ClientResponse, ClientWatch, DataAdmission, DataStream,
    EnrollmentReader, Error, FlowReceiver, GenerationBinding, GenerationStream, Identity,
    IncomingClient, Invitation, PeerListener, PeerStream, ReceiveBudget, ReceivedTensors,
    RegistryFence, StageBackend, StageChunk, StageGrant, StageIssuer, StageWorker, network,
    step_invocation,
    tokens::{Ended, Fault, RunEvent, Served, Why},
};
use std::{
    net::{SocketAddr, TcpStream},
    process::{ChildStdin, ChildStdout},
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

mod draft;
mod turns;

type Result<T> = std::result::Result<T, Error>;
/// A stage answers a poll within this; the coordinator's record wait is two seconds.
const POLL_WAIT: Duration = Duration::from_millis(150);
/// Grants last two seconds from the request that renewed them.
const RENEW: Duration = Duration::from_millis(900);
/// The longest a stage waits for its next step's data: a lease's time. The stage before it may
/// have other requests' passes to run first. One that closes ends the wait at once. One that
/// falls silent does not answer the coordinator's next poll either: that one gives up on it after
/// a record's two seconds, ends the request on every stage, and the wait ends with its grant, at
/// most two seconds later.
const DATA_WAIT: Duration = Duration::from_secs(60);
/// The longest a stage waits for the stage before it to connect: that one may have to wait for a
/// pass of the engine first.
const CONNECT_WAIT: Duration = Duration::from_secs(20);
/// #200: a request that has a lease's time and is not done pauses this long before its lease
/// ends (a quarter of a shorter lease's time), at a token, and goes on in another run after the
/// tokens it has.
const PAUSE_BEFORE: Duration = Duration::from_secs(5);
fn pause_before(lifetime: Duration) -> Duration {
    PAUSE_BEFORE.min(lifetime / 4)
}
/// How long the coordinator waits for the first stage to count a prompt (it says it is at it).
const COUNT_WAIT: Duration = Duration::from_secs(60);
/// How long a stage waits for the request that had a slot before to unwind there: a call of the
/// engine that is running is let end. The coordinator hears that it waits.
const CLAIM_WAIT: Duration = Duration::from_secs(30);
/// The longest a stage that is claimed waits for the first command of the request: the other
/// stages are claimed and the prompt is counted meanwhile, and the coordinator says so all along
/// (`Command::Wait`).
const SETUP_WAIT: Duration = Duration::from_secs(100);
/// Stages in one pipeline: the route grants number stages 0 to 7.
pub const MAX_STAGES: usize = 8;
const PAYLOAD: u64 = 128 << 20;
/// The most text, and tokens, a reply gathers from the steps since the last.
const TEXT: usize = 8 * 1024;
const TEXT_TOKENS: usize = 1024;
/// Load bound for the engine; past it, or on stop, the watchdog kills the engine.
// ponytail: a fixed bound; a 27B load from a cold disk may need a route field.
const LOAD_LIMIT: Duration = Duration::from_secs(600);
/// One run of a request ends inside its lease (at most 60 s); this bounds each engine call in it.
const REQUEST_LIMIT: Duration = Duration::from_secs(75);
/// The coordinator gives up on a run this long after its stages' leases end.
const GRACE: Duration = Duration::from_secs(3);
/// A request that goes on after a stage was lost waits this long first: the others unwind it, and
/// the registry learns of the loss.
const TEARDOWN: Duration = Duration::from_secs(5);

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    /// GLY-190: the session slot (its data listener) this request uses on this stage, before
    /// anything else of it: `Claimed` once the request that had it before has unwound there.
    Claim {
        slot: u32,
        /// The machine the coordinator verified as the client, and the scope the request is of:
        /// its credential and its `cache_salt` under one name that says neither
        /// (`starlings_security::ScopeKey`). A stage goes on from what a run left for a request
        /// of the same two, and for no other.
        client: NodeId,
        scope: Digest,
    },
    /// In place of a request: what the runs of these scopes left here ends. The credential was
    /// withdrawn or has run out, or a request was lost before it could end it.
    Forget {
        scopes: Vec<Digest>,
    },
    Count {
        request: Asked,
        /// Return the prompt's token IDs too: only for a drafted request (GLY-360).
        ids: bool,
        /// #200: the answer's tokens so far, of a request that goes on after a stage was lost:
        /// they follow the chat's own, and the answer goes on after them.
        made: TokenIds,
    },
    /// To a stage that is claimed: the coordinator is at the others still. It says so as often as
    /// it hears that from them, so a stage gives up on a silent coordinator in a record's time.
    Wait,
    /// To every stage, once the prompt is counted: the slot the request goes on with (another
    /// than it claimed where its conversation is kept in that one), and the session kept there
    /// that it goes on from, if any.
    Go {
        slot: u32,
        found: Option<Found>,
    },
    /// To every stage, once each has said where it goes on: the request's records follow.
    Records,
    Apply {
        request: Box<ControlRequest>,
    },
    Start {
        leases: Vec<LeaseId>,
        data: Vec<SocketAddr>,
        chunk: u32,
        stop: Vec<u32>,
        /// GLY-360: drafts a greedy decode step may carry, and the prompt's token IDs, which
        /// both stages draft from.
        drafts: u32,
        prompt: TokenIds,
        /// #200: how many of the prompt's tokens, at its end, are the answer's so far.
        made: u32,
        /// How many of the prompt's first tokens every stage's kept session holds: the run
        /// begins after them (0: with the prompt's first).
        start: u32,
        /// After how many of the prompt's tokens every stage copies the session's recurrent
        /// states aside (`copy_after`; 0: nowhere).
        mark: u32,
    },
    Poll,
}
/// A session a run left in its slot, that a prompt goes on from after `tokens` of its tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Found {
    slot: u32,
    session: SessionId,
    tokens: u32,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Reply {
    Claimed,
    Forgotten,
    Counted {
        request: Digest,
        tokens: u32,
        /// The prompt's token IDs, for the last stage's drafts (GLY-360).
        ids: TokenIds,
        /// Where the client's conversation so far is kept, if it is.
        found: Option<Found>,
        /// A model with recurrent states: the tokens the copy of them in the session found is
        /// after (0: it has none, or none is found). None: the model has no such states.
        marked: Option<u32>,
    },
    /// How many of the prompt's tokens the session the request goes on from holds on this stage
    /// (0: none is kept here, or the model cannot go back there).
    Goes {
        tokens: u32,
    },
    Rejected,
    Applied {
        request: RequestId,
    },
    Pending,
    /// The stage renews both route grants now: two challenges follow.
    Renew,
    /// The answer's next text, and the tokens it is of: a request whose later stage is lost
    /// goes on after them (#200). One asked for in tokens has them alone.
    Text {
        text: String,
        ids: Vec<u32>,
    },
    Finished {
        report: Box<Report>,
    },
}

/// A slot a request holds on a stage, given back when dropped.
struct Slotted<'a>(&'a AtomicBool);
impl Drop for Slotted<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
/// `work`, which may wait for a pass of the engine to end: the coordinator hears meanwhile that
/// it is waited for.
fn saying<T: Send>(
    channel: &mut GenerationStream,
    work: impl FnOnce() -> Result<T> + Send,
) -> Result<T> {
    thread::scope(|threads| {
        let work = threads.spawn(work);
        let mut said = Instant::now();
        while !work.is_finished() {
            if said.elapsed() >= RENEW {
                channel.send_record(&Reply::Pending)?;
                said = Instant::now();
            }
            thread::sleep(Duration::from_millis(1));
        }
        work.join().map_err(|_| Error::Transport)?
    })
}
/// The slot `held`, once the request that had it before has unwound on this stage.
fn claim<'a>(channel: &mut GenerationStream, held: &'a AtomicBool) -> Result<Slotted<'a>> {
    let (from, mut said) = (Instant::now(), Instant::now());
    while held.swap(true, Ordering::AcqRel) {
        if from.elapsed() >= CLAIM_WAIT {
            return Err(Error::Busy);
        }
        if said.elapsed() >= RENEW {
            channel.send_record(&Reply::Pending)?;
            said = Instant::now();
        }
        thread::sleep(Duration::from_millis(1));
    }
    Ok(Slotted(held))
}

/// A claimed stage's next command, for which the coordinator may be at the other stages first.
fn next_command(channel: &mut GenerationStream) -> Result<Command> {
    let from = Instant::now();
    loop {
        match channel.receive_record()? {
            Command::Wait if from.elapsed() < SETUP_WAIT => {}
            Command::Wait => return Err(Error::Expired),
            next => return Ok(next),
        }
    }
}

/// What one stage executed for one request, and the engine's own account of the session it
/// ended. Token IDs stay on the stages; only their counts and digests are reported.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub layers: [u32; 2],
    pub first: bool,
    pub last: bool,
    pub prefill_steps: u32,
    pub decode_steps: u32,
    pub rows: u32,
    pub prompt_tokens: u32,
    pub prompt_sha256: Option<Digest>,
    pub tokens: u32,
    pub tokens_sha256: Digest,
    pub stopped: bool,
    pub engine_ms: f64,
    /// How many of the prompt's tokens the session held as the run began (`Go`).
    pub start: u32,
    /// The positions the session held as the run ended.
    pub ended_tokens: u64,
    /// A `status` after the run: the engine does nothing for its session, which stays in its
    /// slot for what follows (the conversation's next turn, the run that goes on).
    pub session_idle: bool,
    /// Data connections dropped while waiting for the adjacent stage.
    pub refused_connections: u32,
    /// GLY-360: drafts sent with decode steps, and how many of them held.
    pub drafted: u32,
    pub accepted: u32,
    /// #200: the passes this stage ran for the requests that decode while this one was in
    /// flight, and the rows they had: `pass_rows / passes` requests shared a pass.
    pub passes: u64,
    pub pass_rows: u64,
    /// When each step's input came, its pass ran and its output went, since the last of the
    /// request's records was taken (`trace::steps`).
    pub steps: TokenIds,
}

/// The step plan every stage derives from the session: the prompt in chunks, then one token
/// at a time. Step k has sequence k and the derived invocation ID on every stage. A step's
/// input goes to stage `to`: token IDs to stage 0 (from the last stage), the boundary to every
/// other stage (from the one before it).
struct Steps {
    plan: Digest,
    epoch: Decimal,
    session: SessionId,
    generation: GenerationId,
    boundary_profile: String,
    /// One a stage, in plan order.
    leases: Vec<LeaseId>,
    /// The boundary's bf16 words a row: its tensors' widths together (the engine's
    /// `boundary.bytes_per_row` / 2; Qwen3.5's residual and MLP output, 2 x hidden).
    width: u32,
    prompt: u32,
    /// The prompt's tokens that every stage's session holds as the run begins (`Go`): the first
    /// chunk begins after them. The run's records and headers count from there, so that they say
    /// no more than what it reads itself, and its first step begins at 0 as any run's.
    start: u32,
    chunk: u32,
    /// A chunk of the prompt ends after this many of its tokens, where every stage copies the
    /// session's recurrent states aside (`copy_after`; 0: nowhere).
    mark: u32,
    /// The plan's context: no step reaches past it.
    context: u32,
}
impl Steps {
    /// Where a step's rows begin in the session, what was held before the run with it.
    fn position(&self, header: &TensorHeader) -> u32 {
        self.start + header.position_start.get()
    }
    fn prefill(&self) -> u64 {
        let mark = self.mark.max(self.start);
        self.to_mark() + u64::from((self.prompt - mark).div_ceil(self.chunk))
    }
    /// The chunks before the mark.
    fn to_mark(&self) -> u64 {
        (self.mark.saturating_sub(self.start))
            .div_ceil(self.chunk)
            .into()
    }
    /// The most steps an undrafted answer of `output` tokens has: its prompt's chunks, then a
    /// decode step for each token after the first.
    fn most(&self, output: u32) -> u64 {
        self.prefill() + u64::from(output.saturating_sub(1))
    }
    /// Step k's input to stage `to` where no step drafts (every pipeline with a middle stage):
    /// a prompt chunk, else one row at the next position. The only header a middle stage
    /// admits for step k.
    fn undrafted(&self, k: u64, to: u32) -> Result<TensorHeader> {
        let prefill = self.prefill();
        if k < prefill {
            return self.header(k, to);
        }
        let position = u32::try_from(k - prefill)
            .ok()
            .and_then(|d| self.prompt.checked_add(d))
            .ok_or(Error::Invalid)?;
        self.header_at(k, TensorHeaderPhase::Decode, position, 1, to)
    }
    /// Prompt chunk k's input to stage `to` (k < prefill()).
    fn header(&self, k: u64, to: u32) -> Result<TensorHeader> {
        // (`nth`: its place among the chunks up to the mark, or among those after it)
        let (from, end, nth) = match k.checked_sub(self.to_mark()) {
            None => (self.start, self.mark, k),
            Some(nth) => (self.mark.max(self.start), self.prompt, nth),
        };
        let position = u32::try_from(nth)
            .ok()
            .and_then(|nth| nth.checked_mul(self.chunk)?.checked_add(from))
            .filter(|&p| p < end)
            .ok_or(Error::Invalid)?;
        let rows = self.chunk.min(end - position);
        self.header_at(k, TensorHeaderPhase::Prefill, position, rows, to)
    }
    /// Step k's input: token IDs into the first stage (a prompt chunk, or the last stage's
    /// tokens for the step before), the boundary into every other stage, as one bf16
    /// [rows, width] tensor: the engine's boundary tensors one after the other, each
    /// [rows, its width], in the order the approved descriptor lists them.
    fn header_at(
        &self,
        k: u64,
        phase: TensorHeaderPhase,
        position: u32,
        rows: u32,
        to: u32,
    ) -> Result<TensorHeader> {
        let stages = u32::try_from(self.leases.len()).map_err(|_| Error::Invalid)?;
        if stages < 2
            || to >= stages
            || rows == 0
            || position
                .checked_add(rows)
                .is_none_or(|end| end > self.context)
        {
            return Err(Error::Invalid);
        }
        let tokens = to == 0;
        let from = if tokens { stages - 1 } else { to - 1 };
        let bounded = |n: u32| BoundedU32::new(n).map_err(|_| Error::Invalid);
        let (role, dtype, shape) = if tokens {
            (
                TensorHeaderTensorRole::TokenIds,
                TensorHeaderDtype::U32,
                vec![bounded(rows)?],
            )
        } else {
            (
                TensorHeaderTensorRole::Hidden,
                TensorHeaderDtype::Bf16,
                vec![bounded(rows)?, bounded(self.width)?],
            )
        };
        let total = if tokens {
            4 * u64::from(rows)
        } else {
            2 * u64::from(rows) * u64::from(self.width)
        };
        let chunk = total.min(DATA_PAYLOAD_LIMIT as u64);
        let header = TensorHeader {
            kind: "TensorChunk".into(),
            protocol_version: Version,
            lease_id: self.leases[to as usize],
            plan_digest: self.plan.clone(),
            authority_epoch: self.epoch,
            session_id: self.session,
            generation_id: self.generation,
            invocation_id: step_invocation(self.generation, k)?,
            sequence: Decimal(k),
            source_stage: BoundedU32::new(from).map_err(|_| Error::Invalid)?,
            destination_stage: BoundedU32::new(to).map_err(|_| Error::Invalid)?,
            phase,
            position_start: position
                .checked_sub(self.start)
                .and_then(|p| BoundedU32::new(p).ok())
                .ok_or(Error::Invalid)?,
            token_count: bounded(rows)?,
            boundary_profile: self.boundary_profile.clone(),
            tensor_index: BoundedU32::new(0).map_err(|_| Error::Invalid)?,
            tensor_count: BoundedU32::new(1).map_err(|_| Error::Invalid)?,
            tensor_role: role,
            dtype,
            shape,
            total_tensor_bytes: Decimal(total),
            chunk_offset_bytes: Decimal(0),
            chunk_bytes: Decimal(chunk),
            end_of_tensor: chunk == total,
        };
        starlings_protocol::encode(&header, FixtureMode::Reject)?;
        Ok(header)
    }
}

/// Name the failed step on stderr; errors carry no request data.
fn at<T>(step: &'static str, result: Result<T>) -> Result<T> {
    result.inspect_err(|error| eprintln!("PIPELINE_STEP_FAILED step={step} reason={error:?}"))
}
/// A stage engine's reply while it loads; where the engine refused the request, its own words go
/// to the daemon's log (`STAGE_ENGINE_REFUSED`), so a stage that does not load says why.
fn refused<R: std::io::Read, W: std::io::Write>(
    reply: std::result::Result<Event, partial::Error>,
    worker: &glyd::Worker<R, W>,
    step: &str,
) -> Result<Event> {
    reply.map_err(|error| {
        if let Some(words) = worker.last_error() {
            eprintln!("STAGE_ENGINE_REFUSED step={step} error=\"{words}\"");
        }
        engine_error(error)
    })
}
fn engine_error(error: partial::Error) -> Error {
    match error {
        partial::Error::Invalid => Error::Invalid,
        partial::Error::Capacity => Error::Capacity,
        _ => Error::Transport,
    }
}
fn bounded<const MIN: u32, const MAX: u32>(n: u32) -> Result<BoundedU32<MIN, MAX>> {
    BoundedU32::new(n).map_err(|_| Error::Invalid)
}
fn id<T: FromStr>() -> Result<T> {
    uuid::Uuid::new_v4()
        .to_string()
        .parse()
        .map_err(|_| Error::Invalid)
}
/// Run `work` while a watchdog kills the engine's process group if `deadline` passes or `stop`
/// is set: the engine's pipes close, so a call blocked on them fails and `work` returns.
/// The second value says whether the engine was killed.
/// When a request's current engine call began (GLY-190). The engine is shared, so a watchdog
/// stops it only for a call of this request's that runs too long, never for its wait on another
/// request's call.
struct Calls {
    base: Instant,
    /// ms since `base` + 1 when the call began; 0 between calls.
    since: std::sync::atomic::AtomicU64,
}
struct Call<'a>(&'a Calls);
impl Drop for Call<'_> {
    fn drop(&mut self) {
        self.0.since.store(0, Ordering::Release);
    }
}
impl Calls {
    fn new() -> Self {
        Self {
            base: Instant::now(),
            since: Default::default(),
        }
    }
    /// Held while this request's call (and its reply) is on the engine.
    fn begin(&self) -> Call<'_> {
        let now = self.base.elapsed().as_millis() as u64;
        self.since.store(now + 1, Ordering::Release);
        Call(self)
    }
    /// How long this request's current call has run, if one is running.
    fn running_for(&self) -> Option<Duration> {
        let since = self.since.load(Ordering::Acquire).checked_sub(1)?;
        Some(
            self.base
                .elapsed()
                .saturating_sub(Duration::from_millis(since)),
        )
    }
}
/// Run `work`; once it has run for `limit` (with `calls`: once a call of this request's has, the
/// engine being other requests' too), or on a stop, stop the engine.
fn watched<T>(
    process: &glyd::RangeProcess,
    limit: Duration,
    stop: &AtomicBool,
    calls: Option<&Calls>,
    work: impl FnOnce() -> T,
) -> (T, bool) {
    let done = AtomicBool::new(false);
    thread::scope(|threads| {
        let (began, done) = (Instant::now(), &done);
        let watchdog = threads.spawn(move || {
            while !done.load(Ordering::Acquire) {
                let ran = calls.map_or_else(|| Some(began.elapsed()), Calls::running_for);
                if ran.is_some_and(|ran| ran >= limit) || stop.load(Ordering::Relaxed) {
                    process.stop();
                    return true;
                }
                thread::sleep(Duration::from_millis(10));
            }
            false
        });
        let out = work();
        done.store(true, Ordering::Release);
        (out, watchdog.join().unwrap_or(true))
    })
}
/// The weight files a stage's engine says its layers are in (its `describe`'s `files`, #1316):
/// None where it names every file (`all`), or says nothing of them (then every file is read).
/// Bounded: at most 65,536 names of at most 4,096 bytes each.
fn stage_files(d: &serde_json::Value) -> Result<Option<std::collections::BTreeSet<String>>> {
    let files = &d["files"];
    if files.is_null() || files["all"] == true {
        return Ok(None);
    }
    let read = files["read"].as_array().ok_or(Error::Invalid)?;
    if files["all"] != false || read.len() > 1 << 16 {
        return Err(Error::Invalid);
    }
    read.iter()
        .map(|f| match f["name"].as_str() {
            Some(n) if !n.is_empty() && n.len() <= 4096 => Ok(n.to_owned()),
            _ => Err(Error::Invalid),
        })
        .collect::<Result<_>>()
        .map(Some)
}
fn digest_ids(ids: &[u32]) -> Digest {
    starlings_protocol::byte_digest(&ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>())
}

/// What a stage's request needs from its daemon.
pub struct Stage<'a> {
    pub route: &'a StageRoute,
    pub identity: &'a Identity,
    pub pin: &'a Invitation,
    pub fence: &'a RegistryFence,
    /// The stage's one runtime for this epoch, shared by its requests (GLY-190).
    pub runtime: &'a starlings_security::StageRuntime,
    /// One data listener per session slot (GLY-190), with its address and whether a request
    /// holds it: a request uses the slot whose address the coordinator gave it.
    pub data: &'a [(SocketAddr, PeerListener, AtomicBool)],
    /// The daemon is stopping: end the request and kill the engine.
    pub stop: &'a AtomicBool,
}
type EngineWorker = glyd::Worker<ChildStdout, ChildStdin>;
/// The stage's one engine, and whose turn it is on it.
type Turns = turns::Turns<EngineWorker, Row, Result<StepRan>>;
type Turn<'a> = turns::Turn<'a, EngineWorker, Row, Result<StepRan>>;
fn turn(taken: std::result::Result<Turn<'_>, turns::NoTurn>) -> Result<Turn<'_>> {
    taken.map_err(no_turn)
}
fn no_turn(why: turns::NoTurn) -> Error {
    match why {
        turns::NoTurn::TornDown => Error::Expired,
        turns::NoTurn::Lost => Error::Invalid,
    }
}

/// A loaded, committed stage kept across requests; each request opens and ends one session.
/// Any ambiguous engine reply ends this owner: nothing is retried or reattached.
pub struct Warm {
    turns: Turns,
    /// The requests served so far: each one's number among those that wait for the engine.
    requests: AtomicU64,
    process: glyd::RangeProcess,
    contract: BoundaryContract,
    first: bool,
    last: bool,
    /// The boundary's bf16 words a row (`Steps::width`).
    width: u32,
    vocabulary: u32,
    manifest: Digest,
    /// The engine's device report at prepare: name, free and total bytes.
    pub device: Option<(String, u64, u64)>,
    pub family: String,
    /// Whether the model has recurrent states, which a session goes back to only where they were
    /// copied (the engine's `state.marks`, alike on every stage).
    states: bool,
    broken: AtomicBool,
    /// What the runs before left in their slots.
    kept: std::sync::Mutex<Keeping>,
}
/// The session a run that ended well leaves in its slot: open on the engine where the run ended,
/// for the conversation's next turn or the run that goes on. No memory is its own: a slot's keys
/// and values are the stage's for as long as it serves.
struct Kept {
    client: NodeId,
    scope: Digest,
    /// The authority's epoch its run was of: a later one names no scope the same.
    epoch: u64,
    session: SessionId,
    /// The engine's handle.
    handle: String,
    /// The tokens it holds.
    held: u32,
    /// The tokens themselves, on the first stage alone, and how many were the last prompt's.
    ids: Vec<u32>,
    prompt: u32,
    /// The first tokens after which the copy of its recurrent states is (0: it has none).
    /// - A run that ended well leaves its own where it made one, else the one the session had as
    ///   the run began, as long as that is of tokens it still held then (`go_back`).
    /// - A cancelled or failed run leaves no session, and so no copy.
    /// - With a machine or an engine that is lost its sessions are gone; the other stages' end
    ///   with the next request that finds them (`Goes` 0, and the run begins anew everywhere).
    mark: u32,
}
/// The kept sessions, each by its slot.
type Slots = std::collections::BTreeMap<u32, Kept>;
#[derive(Default)]
struct Keeping {
    slots: Slots,
    /// The scopes that were ended here, and when: a run that was under way then leaves nothing.
    ended: Vec<(Instant, Digest)>,
}
/// How long a scope that ended is remembered: longer than any run lasts.
const ENDED_FOR: Duration = Duration::from_secs(600);
/// How far before a prompt's end its recurrent states are copied, at the least. The next prompt
/// may leave the answer or its thoughts out, or have another in its place: it then parts from
/// this one where the template began the answer. Measured on the releases' templates (thinking on
/// and off, with and without tools and a system prompt), that is at most so many tokens before
/// this prompt's end: Qwen 4: 1, Nemotron 3.5 Lightning: 1, Muse Glimmer: 0. The rest is room for
/// others; what it costs is that many tokens read again.
const MARK_BEFORE_END: u32 = 16;
/// The place is on a block of the engine's keys and values, of 16 tokens.
const MARK_EVERY: u32 = 16;
/// After how many tokens of a prompt of `prompt` tokens (without what it has of the answer) the
/// stages copy the session's recurrent states aside, for a run that begins after `start` of them;
/// 0: nowhere, and the copy the session has, after `marked` tokens (0: none), stays the one it
/// goes back to. The chunk that ends there is a pass more, so a new copy is made only a whole
/// chunk or more past the one before (past the prompt's first token where there is none: a shorter
/// prompt is read again in one pass).
pub fn copy_after(prompt: u32, start: u32, marked: u32, chunk: u32) -> u32 {
    let place = prompt.saturating_sub(MARK_BEFORE_END) / MARK_EVERY * MARK_EVERY;
    match place > start && place - marked.min(place) >= chunk {
        true => place,
        false => 0,
    }
}
/// Where `client`'s conversation so far is kept, for a request that has `slot` and this prompt:
/// the session with the longest beginning in common, its tokens but the prompt's last (whose
/// pass gives the answer's first). The request's own slot is its to use up; another only where
/// the prompt has at least as much of that conversation as would be lost with it (what its last
/// prompt had past the common beginning): two conversations that share no more than a system
/// prompt keep a slot each.
/// A scope's own requests alone find it (`Command::Claim`).
/// A model with recurrent states (`states`) goes back to two places of a session alone, its end
/// and its mark: the later of the two that the prompt has all the tokens of. The first stage says
/// which, for a stage whose own layers have no such states would go back to any.
fn find(
    kept: &Slots,
    (client, scope): (NodeId, &Digest),
    slot: u32,
    prompt: &[u32],
    states: bool,
) -> Option<Found> {
    let kept = (kept.iter()).filter(|(_, k)| k.client == client && k.scope == *scope);
    kept.filter_map(|(&at, k)| {
        let same = k.ids.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let tokens = same.min(prompt.len().saturating_sub(1)) as u32;
        let tokens = match states && (tokens as usize) < k.ids.len() {
            true if k.mark <= tokens => k.mark,
            true => 0,
            false => tokens,
        };
        let worth = at == slot || tokens >= k.prompt.saturating_sub(tokens);
        (tokens > 0 && worth).then_some(Found {
            slot: at,
            session: k.session,
            tokens,
        })
    })
    .max_by_key(|f| (f.tokens, f.slot == slot))
}
/// A kept session while a request sets up: ended on every way out but the one that goes on with
/// it (`give`, as the last thing before the run that owns it from then).
struct Taking<'a> {
    warm: &'a Warm,
    calls: &'a Calls,
    kept: Option<Kept>,
}
impl Taking<'_> {
    /// The engine's handle of the session, the run's from here on.
    fn give(&mut self) -> Option<String> {
        self.kept.take().map(|kept| kept.handle)
    }
    /// The session ends here, before what follows; an engine that does not end it is stopped.
    fn end(&mut self) {
        if let Some(handle) = self.give()
            && self.warm.end(&handle, self.calls).is_err()
        {
            // (it may still be open there: as after a run whose session did not end)
            self.warm.stop_unknown();
        }
    }
}
impl Drop for Taking<'_> {
    fn drop(&mut self) {
        self.end();
    }
}
impl Warm {
    /// An engine that may hold a session no request will end is stopped, and starts again.
    fn stop_unknown(&self) {
        self.broken.store(true, Ordering::Release);
        self.process.stop();
    }
    /// Launch the approved engine, compare its `describe` with the approved digest, verify the
    /// model files its layers are in, then load and commit the stage. A load past LOAD_LIMIT, or
    /// a stop, kills the engine.
    /// `private` is a daemon-owned directory for the engine's checked copies; `sealed`, the
    /// daemon's state directory, holds the model files' stamps (`model_files::SEAL_FILE`, #1316).
    /// What is verified, when (#1316):
    /// - Before the engine loads a weight (after its `describe`, which reads the config and the
    ///   index alone): every file of the model but the weight files the Hub's cache names by
    ///   their SHA-256 (`model_files::Read`), and of those the ones the engine's `files` says its
    ///   layers are in (`stage_files`). The engine opens no other weight file (it refuses to:
    ///   glyd-engine's `files_of`). The digests together must be the approved digest: a weight
    ///   file not read counts by its blob's name, which is its SHA-256, and the machine whose
    ///   layers are in it reads it. A file is read only where its stamp is not the one kept
    ///   (written by `up` or `join`, or by this stage's last start).
    /// - Once it has loaded: the same, by the stamps of the same open files
    ///   (`model_files::recheck`), each other weight file still the same blob.
    ///
    /// With `--verify-files` every check hashes every file.
    pub fn launch(
        route: &StageRoute,
        private: &std::path::Path,
        sealed: &std::path::Path,
        stop: &AtomicBool,
    ) -> Result<Self> {
        let (known, verify_files) =
            crate::model_files::read_seal(sealed, &route.model, Some(&route.model_files_sha256));
        let mut checked = None;
        let verify = |d: &serde_json::Value| -> Result<()> {
            let files = if verify_files { None } else { stage_files(d)? };
            let read = files
                .as_ref()
                .map_or(crate::model_files::Read::All, crate::model_files::Read::Own);
            let found = crate::model_files::verify_sealed(
                &route.model,
                &route.model_files_sha256,
                known.as_ref(),
                read,
            )
            .map_err(|e| {
                eprintln!("STAGE_MODEL_FILES: {}", crate::cluster_plan::shown(&e, 300));
                Error::Denied
            })?;
            checked = Some((files, found));
            Ok(())
        };
        let (process, stdout, stdin) = glyd::RangeProcess::spawn(
            &route.executable,
            &route.executable_sha256,
            &route.arguments(),
            &route.environment,
            route.gpu_library_sha256.as_ref(),
            private,
        )
        .map_err(engine_error)?;
        let (loaded, killed) = watched(&process, LOAD_LIMIT, stop, None, || {
            Self::load(route, process.clone(), stdout, stdin, verify)
        });
        // (an engine that died, or took too long, said why where it writes, if anywhere)
        if (killed || loaded.is_err()) && !stop.load(Ordering::Relaxed) {
            for line in process.last_words() {
                eprintln!("STAGE_ENGINE_SAID {line}");
            }
        }
        if killed {
            return Err(Error::Expired);
        }
        let loaded = loaded?;
        let (own, found) = checked.ok_or(Error::Invalid)?;
        // (the files as loaded are the files approved: the same open files' stamps compared
        // before and after the engine read them; any difference, or --verify-files, is a full
        // hash of the same files, and a refusal where it differs from the approved digest)
        let read = own
            .as_ref()
            .map_or(crate::model_files::Read::All, crate::model_files::Read::Own);
        let found = if verify_files {
            crate::model_files::verify_sealed(&route.model, &route.model_files_sha256, None, read)
        } else {
            crate::model_files::recheck(&route.model, &route.model_files_sha256, found, read)
        }
        .map_err(|_| Error::Denied)?;
        let _ = crate::model_files::write_seal(
            sealed,
            &route.model,
            &route.model_files_sha256,
            &found.seal,
            verify_files,
        );
        Ok(loaded)
    }
    fn load(
        route: &StageRoute,
        process: glyd::RangeProcess,
        mut stdout: ChildStdout,
        mut stdin: ChildStdin,
        verify: impl FnOnce(&serde_json::Value) -> Result<()>,
    ) -> Result<Self> {
        let d = glyd::describe(&mut stdout, &mut stdin).map_err(engine_error)?;
        let observed = glyd::descriptor_digest(&d).map_err(engine_error)?;
        if observed != route.descriptor {
            eprintln!("STAGE_DESCRIPTOR_UNAPPROVED observed={observed}");
            return Err(Error::Denied);
        }
        if d["stage"]["layers"] != serde_json::json!(route.layers) {
            return Err(Error::Denied);
        }
        // (#1316: the files of this stage's layers, as its approved description names them,
        // verified before it loads a weight)
        verify(&d)?;
        let workload = ProfileWorkload {
            context_tokens: bounded(route.context_tokens)?,
            prompt_tokens: bounded(route.max_prompt_tokens)?,
            output_tokens: bounded(route.max_output_tokens)?,
            prefill_chunk_tokens: bounded(route.chunk_tokens)?,
            sessions: bounded(route.sessions)?,
        };
        // A layout whose boundary the pipeline does not carry is refused by name here, before the
        // stage loads a weight: one whose layers after the first read the token ids, or one of
        // more tensors than a data message takes.
        let (mut contract, first, last, vocabulary) = glyd::range_boundary(
            &d,
            &route.executable_sha256,
            &route.execution_profile,
            &route.boundary_profile,
            workload,
        )
        .inspect_err(|_| {
            eprintln!(
                "STAGE_LAYOUT_UNSUPPORTED family={:?} tensors={} tokens_after_the_first_stage={}",
                d["model"]["family"].as_str().unwrap_or(""),
                d["boundary"]["tensors"].as_array().map_or(0, Vec::len),
                d["boundary"]["tokens"]
            )
        })
        .map_err(engine_error)?;
        contract.key.manifest_digest = route.model_files_sha256.clone();
        let width = d["boundary"]["bytes_per_row"]
            .as_u64()
            .map(|n| n / 2)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(Error::Invalid)?;
        let family = d["model"]["family"].as_str().unwrap_or("").to_owned();
        let mut worker = glyd::Worker::new(
            stdout,
            stdin,
            glyd::Approval {
                descriptor: route.descriptor.clone(),
                boundary: contract.clone(),
                engine_bytes_limit: route.engine_bytes_limit.0,
                payload_bytes_limit: PAYLOAD,
                first,
                last,
                vocabulary,
            },
            FixtureMode::Reject,
        )
        .map_err(engine_error)?;
        worker.describe().map_err(engine_error)?;
        let Event::Described = refused(worker.receive(), &worker, "describe")? else {
            return Err(Error::Invalid);
        };
        worker.prepare().map_err(engine_error)?;
        let Event::Prepared(allocation) = refused(worker.receive(), &worker, "prepare")? else {
            return Err(Error::Invalid);
        };
        worker.commit().map_err(engine_error)?;
        let Event::Committed = refused(worker.receive(), &worker, "commit")? else {
            return Err(Error::Invalid);
        };
        if first {
            // The first tokenize loads the tokenizer; keep that out of a request's Count.
            worker.tokenize("").map_err(engine_error)?;
            let Event::Tokens(_) = refused(worker.receive(), &worker, "tokenize")? else {
                return Err(Error::Invalid);
            };
        }
        Ok(Self {
            manifest: contract.key.manifest_digest.clone(),
            turns: Turns::new(worker),
            requests: AtomicU64::new(0),
            process,
            contract,
            first,
            last,
            width,
            vocabulary,
            device: allocation.device,
            family,
            states: d["state"]["marks"] == true,
            broken: AtomicBool::new(false),
            kept: Default::default(),
        })
    }
    /// The model the stage serves is bound to its verified checkpoint contents.
    pub fn binding(&self, route: &StageRoute, epoch: AuthorityEpoch) -> GenerationBinding {
        GenerationBinding {
            version: Version,
            epoch,
            model: self.manifest.clone(),
            profile: route.execution_profile.clone(),
        }
    }
    /// Stop this engine and wait (at most 10 s) for its process to end, so that its GPU memory is
    /// free before another engine loads.
    pub fn stop_engine(&self) {
        self.process.stop();
        let until = Instant::now() + Duration::from_secs(10);
        while self.process.alive() && Instant::now() < until {
            thread::sleep(Duration::from_millis(20));
        }
    }
    pub fn usable(&self) -> bool {
        !self.broken.load(Ordering::Acquire) && self.process.alive()
    }
    /// One request on one coordinator connection, every engine call in it bounded by
    /// REQUEST_LIMIT and the daemon's stop. An engine reply that leaves its state unknown, or a
    /// killed engine, makes this engine unusable: the stage starts it again (`stage.rs`).
    /// None where the coordinator came with no request, but to have sessions ended.
    pub fn serve(
        &self,
        stage: &Stage<'_>,
        mut channel: GenerationStream,
    ) -> Result<Option<Report>> {
        let process = self.process.clone();
        let calls = Calls::new();
        let (result, killed) = watched(&process, REQUEST_LIMIT, stage.stop, Some(&calls), || {
            self.request(stage, &mut channel, &calls)
        });
        if result.is_err() {
            channel.watch().cancel();
        }
        // A poisoned engine lock is as unknown as an ambiguous reply.
        if killed {
            eprintln!("PIPELINE_STEP_FAILED step=engine_killed reason=Expired");
        }
        if killed || self.unknown() {
            self.broken.store(true, Ordering::Release);
            self.process.stop();
        }
        result
    }
    fn count(
        &self,
        route: &StageRoute,
        asked: &Asked,
        made: &[u32],
        model: &Digest,
        calls: &Calls,
    ) -> Result<Vec<u32>> {
        let Some(chat) = asked.chat() else {
            let ask = asked.tokens().ok_or(Error::Invalid)?;
            let ids = [&ask.prompt[..], made].concat();
            if ask.model != *model
                || ask.prompt.is_empty()
                || ids.iter().any(|&t| t >= self.vocabulary)
            {
                return Err(Error::Invalid);
            }
            if ids.len() >= route.context_tokens as usize {
                return Err(Error::Capacity);
            }
            return Ok(ids);
        };
        starlings_protocol::encode(chat, FixtureMode::Reject)?;
        // The chat's system, user and assistant turns, the last the user's, through the model's
        // template (GLY-361).
        if chat.model != model.as_str()
            || !(1..=256).contains(&chat.messages.len())
            || chat.messages.last().map(|m| m.role) != Some(ChatMessageRole::User)
            || chat.max_tokens.get() > route.max_output_tokens
            || made.len() >= chat.max_tokens.get() as usize
            || made.iter().any(|&t| t >= self.vocabulary)
        {
            return Err(Error::Invalid);
        }
        let turns: Vec<(&str, &str)> = chat
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    ChatMessageRole::System => "system",
                    ChatMessageRole::User => "user",
                    ChatMessageRole::Assistant => "assistant",
                };
                (role, m.content.as_str())
            })
            .collect();
        let mut worker = turn(self.turns.call())?;
        let _call = calls.begin();
        worker.tokenize_chat(&turns).map_err(engine_error)?;
        let Event::Tokens(mut ids) = worker.receive().map_err(engine_error)? else {
            return Err(Error::Invalid);
        };
        drop(worker);
        if ids.len() > route.max_prompt_tokens as usize
            || ids.len() as u64 + u64::from(chat.max_tokens.get()) > u64::from(route.context_tokens)
        {
            return Err(Error::Capacity);
        }
        ids.extend(made);
        Ok(ids)
    }
    fn request(
        &self,
        stage: &Stage<'_>,
        channel: &mut GenerationStream,
        calls: &Calls,
    ) -> Result<Option<Report>> {
        let route = stage.route;
        let binding = channel.binding().clone();
        if binding.model != self.manifest || binding.profile != route.execution_profile {
            return Err(Error::Denied);
        }
        // This request's slot: its data listener, held until everything else of the request has
        // ended here (it is dropped last), so that the next one's reservation and connections
        // come after it.
        let (slot, client, scope) = match channel.receive_record()? {
            Command::Claim {
                slot,
                client,
                scope,
            } => (slot, client, scope),
            Command::Forget { scopes } => {
                saying(channel, || {
                    self.forget(&scopes, calls);
                    Ok(())
                })?;
                channel.send_record(&Reply::Forgotten)?;
                return Ok(None);
            }
            _ => return Err(Error::Invalid),
        };
        let begun = Instant::now();
        let place = |slot: u32| stage.data.get(slot as usize).ok_or(Error::Invalid);
        let mut release = claim(channel, &place(slot)?.2)?;
        channel.send_record(&Reply::Claimed)?;
        // Count is read-only: the first stage tokenizes with the model's chat template.
        let (prompt, raw) = if self.first {
            let Command::Count {
                request,
                ids: send,
                made,
            } = at("setup", next_command(channel))?
            else {
                return Err(Error::Invalid);
            };
            let count = || self.count(route, &request, &made, &binding.model, calls);
            match saying(channel, count) {
                Ok(ids) => {
                    let (found, marked) = {
                        let keeping = self.kept();
                        let slots = &keeping.slots;
                        let found = find(slots, (client, &scope), slot, &ids, self.states);
                        let marked = found.and_then(|f| slots.get(&f.slot)).map(|k| k.mark);
                        (found, marked.unwrap_or(0))
                    };
                    channel.send_record(&Reply::Counted {
                        request: starlings_protocol::content_hash(&request)?,
                        tokens: ids.len() as u32,
                        ids: if send { ids.clone() } else { Vec::new() }.into(),
                        found,
                        marked: self.states.then_some(marked),
                    })?;
                    (ids, request.tokens().is_some())
                }
                Err(error) => {
                    let _ = channel.send_record(&Reply::Rejected);
                    return Err(error);
                }
            }
        } else {
            (Vec::new(), false)
        };
        let Command::Go { slot: last, found } = at("setup", next_command(channel))? else {
            return Err(Error::Invalid);
        };
        if last != slot {
            release = claim(channel, &place(last)?.2)?;
        }
        let (slot, listener) = (last, &place(last)?.1);
        // What the run before left in the slot: the conversation this one goes on from, else it
        // ends here, before this one's begins.
        let mut taking = Taking {
            warm: self,
            calls,
            kept: self.kept().slots.remove(&slot),
        };
        let goes = saying(channel, || {
            self.go_back(&mut taking, (client, &scope), found)
        })?;
        channel.send_record(&Reply::Goes { tokens: goes })?;
        let Command::Records = at("setup", next_command(channel))? else {
            return Err(Error::Invalid);
        };
        let node = stage.identity.node();
        // The stage's runtime is for one authority epoch; the request's must be it.
        if stage.runtime.epoch()? != binding.epoch.number.0 {
            return Err(Error::Expired);
        }
        let owner = at("assign", StageWorker::assign(stage.runtime, channel))?;
        let plan = owner.plan().clone();
        // This stage's place in the plan: its layers. The first stage holds layer 0, the last the
        // final norm and head; any other is a middle stage (three or more stages).
        let index = plan
            .stages
            .iter()
            .position(|s| [s.layer_start.get(), s.layer_end_exclusive.get()] == route.layers)
            .ok_or(Error::Denied)?;
        let stages = plan.stages.len();
        let local = plan.stages.get(index).ok_or(Error::Denied)?;
        if !(2..=MAX_STAGES).contains(&stages)
            || self.first != (index == 0)
            || self.last != (index + 1 == stages)
            || local.node_id != node
            || [local.layer_start.get(), local.layer_end_exclusive.get()] != route.layers
            || local.backend_build_digest != route.executable_sha256
            || local.backend_id != route.backend_id
            || local.device_id != route.device_id
            || local.memory_pool_id != route.device_id
            || plan.boundary_profile != route.boundary_profile
            || plan.context_limit.get() > route.context_tokens
        {
            return Err(Error::Denied);
        }
        let (mut lease, mut session, mut ends) = (None, None, None);
        let hold = Hold::default();
        // (the moment the coordinator lays in the middle of its last record and the answer)
        let mut taken = Instant::now();
        for phase in 0..3 {
            let Command::Apply { request } = channel.receive_record()? else {
                return Err(Error::Invalid);
            };
            taken = Instant::now();
            // (every stage has the slot by now: the request before has unwound everywhere, and
            // none connects here for this one before its `Start`. What that one left here goes)
            if phase == 0 {
                listener.turn_away()?;
            }
            match (phase, &request.operation) {
                (0, Operation::Prepare { lease: l, .. }) => {
                    lease = Some(l.lease_id);
                    let lifetime = Duration::from_millis(l.lifetime_ms.get().into());
                    let end = Instant::now() + lifetime;
                    ends = Some((end, end - pause_before(lifetime)));
                }
                (1, Operation::Commit { lease_id }) if Some(*lease_id) == lease => {}
                (2, Operation::Begin { session: s }) => {
                    let (p, o) = (s.prompt_token_count.get(), s.max_output_tokens.get());
                    // (the tokens this run reads: `Start` says how many are held before them, and
                    // the whole prompt is checked there. #200: it may end in the answer's tokens
                    // so far)
                    if o > route.max_output_tokens
                        || p + o > route.context_tokens
                        || s.client_id.to_string() != client.to_string()
                    {
                        return Err(Error::Denied);
                    }
                    session = Some(s.as_ref().clone());
                }
                _ => return Err(Error::Invalid),
            }
            if at("stage_apply", owner.apply(channel, &request))? {
                return Err(Error::Replay);
            }
            if phase == 0 {
                // Retain the stage reservation before any engine work for this lease.
                let lease = lease.ok_or(Error::Invalid)?;
                let held = at("hold_backend", owner.hold_backend(channel, lease))?;
                hold.backend.set(held).map_err(|_| Error::Invalid)?;
            }
            channel.send_record(&Reply::Applied {
                request: request.request_id,
            })?;
        }
        let (lease, backend, session, (lease_end, pause)) = (
            lease.ok_or(Error::Invalid)?,
            hold.backend.get().ok_or(Error::Invalid)?,
            session.ok_or(Error::Invalid)?,
            ends.ok_or(Error::Invalid)?,
        );
        let Command::Start {
            leases,
            data,
            chunk,
            stop,
            drafts,
            prompt: ids,
            made,
            start,
            mark,
        } = channel.receive_record()?
        else {
            return Err(Error::Invalid);
        };
        // The whole prompt: what is held, and what this run reads.
        let (p, o) = (
            session.prompt_token_count.get() + start.min(goes),
            session.max_output_tokens.get(),
        );
        // A drafted request (greedy only: the engine draws only a chunk's last row) brings the
        // prompt the first stage counted, which the last drafts from and the first checks;
        // any other brings none. Only a pipeline of two stages drafts: a middle stage predicts
        // each next step from the plan alone (one row a decode step).
        if drafts >= MAX_DECODE_ROWS
            || drafts > 0 && stages != 2
            || if drafts > 0 {
                session.sampling.temperature != 0.0
                    || ids.len() != p as usize
                    || self.first && ids[..] != prompt[..]
                    || ids.iter().any(|&t| t >= self.vocabulary)
            } else {
                !ids.is_empty()
            }
        {
            return Err(Error::Invalid);
        }
        // (the answer's tokens so far may be more than one run makes: `Begin` holds this run to
        // the most of one, and here the two together are held to the context)
        if leases.len() != stages
            || data.len() != stages
            || self.first && p as usize != prompt.len()
            || p + o > route.context_tokens
            || made >= p
            || start > 0 && start != goes
            || mark > 0 && (!self.states || mark <= start || mark >= p - made)
        {
            return Err(Error::Invalid);
        }
        if leases[index] != lease || chunk == 0 || chunk > route.chunk_tokens || stop.len() > 64 {
            return Err(Error::Invalid);
        }
        let renewed = Instant::now();
        // This stage's two routes: in from the stage before it (the last stage's tokens, for
        // the first), out to the next (the first stage, for the last).
        let (here, before, after) = (
            u32::try_from(index).map_err(|_| Error::Invalid)?,
            u32::try_from((index + stages - 1) % stages).map_err(|_| Error::Invalid)?,
            u32::try_from((index + 1) % stages).map_err(|_| Error::Invalid)?,
        );
        let links = [(before, here), (here, after)];
        let grants = [
            owner.refresh_grant(channel, lease, bounded(before)?, bounded(here)?)?,
            owner.refresh_grant(channel, lease, bounded(here)?, bounded(after)?)?,
        ];
        let steps = Steps {
            plan: plan.plan_digest.clone(),
            epoch: plan.authority_epoch,
            session: session.session_id,
            generation: session.generation_id,
            boundary_profile: plan.boundary_profile.clone(),
            leases,
            width: self.width,
            prompt: p,
            start,
            chunk,
            mark,
            context: plan.context_limit.get(),
        };
        let output = session.max_output_tokens.get();
        let (from, to) = (data[before as usize], data[after as usize]);
        // (where another stage has nothing to go on from, the run begins anew on all of them)
        if start == 0 {
            taking.end();
        }
        let marked = taking.kept.as_ref().map_or(0, |k| k.mark);
        // From here an engine session may be open, and `generate` gives it back whatever happens:
        // nothing returns between the two.
        hold.live.set(true);
        let passes = self.turns.passes();
        let (ran, engine_session) = self.generate(
            stage,
            listener,
            channel,
            Grants {
                owner: &owner,
                backend,
                routes: grants,
                links,
                lease,
                lease_end,
                renewed,
            },
            Plan {
                steps: &steps,
                output,
                stop: &stop,
                prompt: if self.first { &prompt[..] } else { &ids[..] },
                index: here,
                from,
                to,
                sampling: self.last.then(|| session.sampling.clone()),
                scratch: local.scratch_budget_bytes.0,
                drafts,
                made,
                raw,
                pause,
                taken,
                lease_end,
                handle: taking.give(),
            },
            calls,
        );
        // A run that ended well leaves its session in its slot; the session of any other ends.
        let ended = match engine_session.as_deref() {
            Some(session) if ran.is_ok() => self.rest(session, calls),
            Some(session) => self.end(session, calls).map(|_| 0),
            None => Err(Error::Invalid),
        };
        // A session that may still be open on the engine stays held (an ambiguous engine may
        // hold one it never confirmed): such an engine is stopped rather than kept with a
        // reservation no request will release. Otherwise the hold is released.
        let open = engine_session.is_some() && ended.is_err() || self.unknown();
        hold.live.set(open);
        if open {
            self.stop_unknown();
        }
        let (ran, held) = (ran?, ended?);
        // (the answer's last token has gone through no stage; drafts that failed may have)
        let mut ids = [prompt.as_slice(), &ran.tokens].concat();
        ids.truncate((held as usize).min(ids.len().saturating_sub(1)));
        let kept = Kept {
            client,
            scope,
            epoch: binding.epoch.number.0,
            session: session.session_id,
            handle: engine_session.ok_or(Error::Invalid)?,
            held,
            ids: if self.first { ids } else { Vec::new() },
            prompt: steps.prompt,
            // (a run that paused before its mark made none)
            mark: if (1..=held).contains(&mark) {
                mark
            } else {
                marked
            },
        };
        self.keep(slot, kept, begun, calls);
        let now = self.turns.passes();
        let report = Report {
            layers: route.layers,
            first: self.first,
            last: self.last,
            prefill_steps: ran.prefill,
            decode_steps: ran.decode,
            rows: ran.rows,
            prompt_tokens: steps.prompt,
            prompt_sha256: self.first.then(|| digest_ids(&prompt)),
            tokens: ran.tokens.len() as u32,
            tokens_sha256: digest_ids(&ran.tokens),
            stopped: ran.stopped,
            engine_ms: ran.engine_ms,
            start: steps.start,
            ended_tokens: held.into(),
            session_idle: true,
            refused_connections: ran.refused,
            drafted: ran.drafted,
            accepted: ran.accepted,
            passes: now.0 - passes.0,
            pass_rows: now.1 - passes.1,
            steps: ran.steps,
        };
        channel.send_record(&Reply::Finished {
            report: Box::new(report.clone()),
        })?;
        drop(release);
        Ok(Some(report))
    }
    /// The kept session `taking` back at `found`'s tokens, where it is the one found: how many
    /// it then holds. Any other ends here, and the answer is 0.
    fn go_back(
        &self,
        taking: &mut Taking<'_>,
        (client, scope): (NodeId, &Digest),
        found: Option<Found>,
    ) -> Result<u32> {
        let this = taking.kept.as_mut().zip(found).filter(|(kept, found)| {
            kept.client == client
                && kept.scope == *scope
                && kept.session == found.session
                && (1..=kept.held).contains(&found.tokens)
        });
        let mut tokens = 0;
        if let Some((kept, found)) = this {
            let mut worker = turn(self.turns.call())?;
            let _call = taking.calls.begin();
            worker
                .go_back(&kept.handle, found.tokens)
                .map_err(engine_error)?;
            let back = refused(worker.receive(), &worker, "go_back")?;
            let Event::Back { session, tokens: t } = back else {
                return Err(Error::Invalid);
            };
            (kept.handle, kept.held, tokens) = (session, t, t);
            if kept.mark > t {
                kept.mark = 0;
            }
        }
        if tokens == 0 {
            taking.end();
        }
        Ok(tokens)
    }
    /// The slots' kept sessions. (Nothing that holds this fails half-way, so what a thread that
    /// was lost left in it is whole.)
    fn kept(&self) -> std::sync::MutexGuard<'_, Keeping> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// What a run that began at `begun` leaves in its slot, but where its scope was ended since.
    fn keep(&self, slot: u32, left: Kept, begun: Instant, calls: &Calls) {
        let mut keeping = self.kept();
        let ended = (keeping.ended.iter()).any(|(at, scope)| *scope == left.scope && *at >= begun);
        // (a slot's session was taken as its request began: there is none to replace)
        let over = match ended {
            true => Some(left),
            false => keeping.slots.insert(slot, left),
        };
        drop(keeping);
        self.end_all(over, calls);
    }
    fn end_all(&self, kept: impl IntoIterator<Item = Kept>, calls: &Calls) {
        let mut sessions = 0;
        for kept in kept {
            sessions += 1;
            drop(Taking {
                warm: self,
                calls,
                kept: Some(kept),
            });
        }
        if sessions > 0 {
            eprintln!("STAGE_KEPT_ENDED sessions={sessions}");
        }
    }
    /// What the runs of `scopes` left ends, and what one under way would leave.
    fn forget(&self, scopes: &[Digest], calls: &Calls) {
        let mut keeping = self.kept();
        let now = Instant::now();
        keeping.ended.retain(|(at, _)| at.elapsed() < ENDED_FOR);
        keeping
            .ended
            .extend(scopes.iter().map(|scope| (now, scope.clone())));
        let kept = std::mem::take(&mut keeping.slots);
        let (over, on) = (kept.into_iter()).partition(|(_, k)| scopes.contains(&k.scope));
        keeping.slots = on;
        drop(keeping);
        self.end_all(Slots::into_values(over), calls);
    }
    /// Whether something is kept of a run of another epoch than `epoch`.
    pub fn keeps_another(&self, epoch: u64) -> bool {
        self.kept().slots.values().any(|k| k.epoch != epoch)
    }
    /// What the runs of another epoch left ends: that authority is gone, and with it what it knew
    /// of the credentials.
    pub fn leave_others(&self, epoch: u64, stop: &AtomicBool) {
        let calls = Calls::new();
        let ((), killed) = watched(&self.process, REQUEST_LIMIT, stop, Some(&calls), || {
            let mut keeping = self.kept();
            let kept = std::mem::take(&mut keeping.slots);
            let (over, on) = (kept.into_iter()).partition(|(_, k)| k.epoch != epoch);
            keeping.slots = on;
            drop(keeping);
            self.end_all(Slots::into_values(over), &calls);
        });
        if killed || self.unknown() {
            self.stop_unknown();
        }
    }
    /// Whether the engine's state is unknown (a call that ended in the middle, or a thread that
    /// was lost with it).
    fn unknown(&self) -> bool {
        self.turns.call().map_or(true, |w| w.is_ambiguous())
    }
    /// The engine session stays open, for what follows: how many tokens it holds. The engine
    /// does nothing for it, and lists it with the others (the adapter checks its report).
    fn rest(&self, session: &str, calls: &Calls) -> Result<u32> {
        let mut worker = turn(self.turns.call())?;
        let _call = calls.begin();
        worker.status(Some(session)).map_err(engine_error)?;
        let Event::Status { cancelling: false } = worker.receive().map_err(engine_error)? else {
            return Err(Error::Invalid);
        };
        worker.held(session).map_err(engine_error)
    }
    /// End the engine session; a following `status` must no longer list it (the adapter
    /// checks the engine's report against the sessions still open).
    fn end(&self, session: &str, calls: &Calls) -> Result<u64> {
        let mut worker = turn(self.turns.call())?;
        let _call = calls.begin();
        worker.end_session(session).map_err(engine_error)?;
        let Event::Ended { tokens } = worker.receive().map_err(engine_error)? else {
            return Err(Error::Invalid);
        };
        worker.status(None).map_err(engine_error)?;
        let Event::Status { .. } = worker.receive().map_err(engine_error)? else {
            return Err(Error::Invalid);
        };
        Ok(tokens)
    }
    /// The steps' outcome, and the engine session they opened (to end it whatever happened).
    fn generate(
        &self,
        stage: &Stage<'_>,
        listener: &PeerListener,
        channel: &mut GenerationStream,
        grants: Grants<'_>,
        plan: Plan<'_>,
        calls: &Calls,
    ) -> (Result<Ran>, Option<String>) {
        let (text, texts) = mpsc::sync_channel::<(String, Vec<u32>)>(1024);
        let abort = Arc::new(AtomicBool::new(false));
        let mut engine = Engine {
            turns: &self.turns,
            request: self.requests.fetch_add(1, Ordering::Relaxed),
            session: plan.handle.clone(),
            start: plan.steps.start,
            contract: &self.contract,
            first: self.first,
            ms: 0.0,
            rows: 0,
            noted: Noted::new(plan.taken),
            abort: abort.clone(),
            calls,
        };
        let (first, last) = (self.first, self.last);
        let Grants {
            owner,
            backend,
            routes,
            links,
            lease,
            lease_end,
            mut renewed,
        } = grants;
        thread::scope(|threads| {
            let routes = &routes;
            let steps = threads.spawn(move || {
                let data = Data {
                    stage,
                    listener,
                    owner,
                    backend,
                    routes,
                    refused: Default::default(),
                };
                // The sender lives until the steps end: its disconnection is their end.
                let ran = at(
                    "steps",
                    engine.begin(&plan).and_then(|()| {
                        if first {
                            data.first(&mut engine, &plan, &text)
                        } else if last {
                            data.last(&mut engine, &plan)
                        } else {
                            data.middle(&mut engine, &plan)
                        }
                    }),
                )
                .map(|mut ran| {
                    ran.engine_ms = engine.ms;
                    ran.rows = engine.rows;
                    ran.steps = engine.noted.steps.packed();
                    ran.refused = data.refused.get();
                    ran
                });
                drop(text);
                (ran, engine.session.take())
            });
            let control = (|| -> Result<()> {
                let links = links.map(|(a, b)| Ok::<_, Error>((bounded(a)?, bounded(b)?)));
                let [(a, b), (c, d)] = [links[0]?, links[1]?];
                loop {
                    // The request ends with its lease, or when the daemon stops.
                    if Instant::now() >= lease_end || stage.stop.load(Ordering::Relaxed) {
                        return Err(Error::Expired);
                    }
                    let Command::Poll = at("stage_poll", channel.receive_record())? else {
                        return Err(Error::Invalid);
                    };
                    if renewed.elapsed() >= RENEW {
                        at("renew", channel.send_record(&Reply::Renew))?;
                        let started = Instant::now();
                        at("refresh", owner.refresh_grant(channel, lease, a, b))?;
                        at("refresh", owner.refresh_grant(channel, lease, c, d))?;
                        renewed = started;
                        continue;
                    }
                    let reply = match texts.recv_timeout(POLL_WAIT) {
                        Ok((mut text, mut ids)) => {
                            while text.len() < TEXT
                                && ids.len() < TEXT_TOKENS
                                && let Ok((more, of)) = texts.try_recv()
                            {
                                text.push_str(&more);
                                ids.extend(of);
                            }
                            Reply::Text { text, ids }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => Reply::Pending,
                        // The steps ended; their report answers this poll.
                        Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                    };
                    at("stage_reply", channel.send_record(&reply))?;
                }
            })();
            drop(texts);
            if control.is_err() {
                // The request is torn down (its client left, its lease ended, the daemon
                // stops): data waits end with the grants, a call not yet made is not made, and a
                // running chunk is cancelled through the engine's protocol: the engine finishes
                // it (a chunk is bounded) and withdraws it. The engine is never killed for a
                // request that ends; only one silent past REQUEST_LIMIT is (`serve`'s
                // watchdog), and then the stage starts it again (#1316).
                channel.watch().cancel();
                abort.store(true, Ordering::Release);
                self.turns.torn_down();
            }
            match steps.join() {
                Ok((ran, session)) => (control.and(ran), session),
                // (a thread that was lost, and its session's handle with it)
                Err(_) => {
                    self.stop_unknown();
                    (Err(Error::Transport), None)
                }
            }
        })
    }
}

struct Grants<'a> {
    owner: &'a StageWorker,
    backend: &'a StageBackend,
    /// The route into this stage and the route out of it, renewed by the control loop.
    routes: [StageGrant; 2],
    /// Their (source, destination) stages.
    links: [(u32, u32); 2],
    lease: LeaseId,
    lease_end: Instant,
    renewed: Instant,
}
struct Plan<'a> {
    steps: &'a Steps,
    output: u32,
    stop: &'a [u32],
    prompt: &'a [u32],
    /// This stage's place, and the data addresses of the stages before and after it.
    index: u32,
    from: SocketAddr,
    to: SocketAddr,
    sampling: Option<Sampling>,
    /// This stage's scratch budget: the received inputs it holds at once must fit in it.
    scratch: u64,
    /// Drafts a decode step may carry (GLY-360; 0 for sampled requests).
    drafts: u32,
    /// How many of the prompt's tokens, at its end, are the answer's so far (#200).
    made: u32,
    /// The first stage sends the tokens alone, which its asker reads itself.
    raw: bool,
    /// When the run ends at its next token, or its prompt's next chunk, the answer done or not
    /// (`pause_before`).
    pause: Instant,
    /// When this stage took the request's last record: what it notes of its steps counts from it.
    taken: Instant,
    /// The lease's end, by which every stage has to be done with what it was sent.
    lease_end: Instant,
    /// The engine's handle of the session that holds the prompt's first tokens (`Steps::start`).
    handle: Option<String>,
}
#[derive(Default)]
struct Ran {
    prefill: u32,
    decode: u32,
    rows: u32,
    tokens: Vec<u32>,
    stopped: bool,
    engine_ms: f64,
    refused: u32,
    drafted: u32,
    accepted: u32,
    steps: TokenIds,
}
/// What a stage notes of the step it is at, for the request's trace.
struct Noted {
    steps: crate::trace::steps::Steps,
    /// The output of the step before went: from here this one's input is waited for.
    from: Instant,
    there: Instant,
    ran: [Instant; 2],
}
impl Noted {
    fn new(taken: Instant) -> Self {
        Self {
            steps: crate::trace::steps::Steps::new(taken),
            from: taken,
            there: taken,
            ran: [taken; 2],
        }
    }
    /// The step's input is here.
    fn there(&mut self) {
        self.there = Instant::now();
    }
    /// The step's pass, which took `took`, has ended.
    fn ran(&mut self, took: Duration) {
        let now = Instant::now();
        self.ran = [now.checked_sub(took).unwrap_or(now), now];
    }
    /// The step's output went, or it has none.
    fn went(&mut self) {
        let now = Instant::now();
        self.steps.note(self.from, self.there, self.ran, now);
        self.from = now;
    }
}
/// One request's use of the stage's engine.
struct Engine<'a> {
    turns: &'a Turns,
    /// The request's number among those that wait for the engine.
    request: u64,
    /// The engine's handle for this request's session, once begun.
    session: Option<String>,
    /// The tokens it held as the run began: the steps' positions count from there.
    start: u32,
    contract: &'a BoundaryContract,
    first: bool,
    ms: f64,
    rows: u32,
    noted: Noted,
    /// Set when the request is torn down: a running chunk is cancelled, not waited out.
    abort: Arc<AtomicBool>,
    /// This request's engine call in progress, for the watchdogs.
    calls: &'a Calls,
}
/// What a step came in (a queued step): its bytes, and whether its grant stands.
trait Came {
    fn bytes(&self) -> &[u8];
    fn stands(&self) -> Result<()>;
}
impl Came for Queued {
    fn bytes(&self) -> &[u8] {
        &self.input().tensors()[0]
    }
    fn stands(&self) -> Result<()> {
        self.check_dispatch()
    }
}
/// A request's step on its way to the engine: what a thread of another request needs to run it.
struct Row<C = Queued> {
    session: String,
    call: RunChunk,
    chunk: C,
    first: bool,
    /// The step's rows give tokens (the last stage's head).
    head: bool,
    abort: Arc<AtomicBool>,
}
/// What a step gave: its queued step, for what is sent on, its output and its pass's time.
struct StepRan<C = Queued> {
    chunk: C,
    output: Option<Output>,
    took: Duration,
}
impl<C: Came> Row<C> {
    /// The step's inputs: the token ids, or the boundary's tensors one after the other, each as
    /// long as its layout says.
    fn inputs(&self) -> Result<Vec<&[u8]>> {
        let bytes = self.chunk.bytes();
        if self.first {
            return Ok(vec![bytes]);
        }
        let mut rest = bytes;
        let mut views = Vec::with_capacity(self.call.inputs.len());
        for layout in &self.call.inputs {
            let n = usize::try_from(layout.bytes.0).map_err(|_| Error::Invalid)?;
            if n > rest.len() {
                return Err(Error::Invalid);
            }
            let (view, after) = rest.split_at(n);
            views.push(view);
            rest = after;
        }
        if !rest.is_empty() {
            return Err(Error::Invalid);
        }
        Ok(views)
    }
    /// Whether the step may still start, looked at once the engine is this thread's: its request
    /// is not torn down, and its grant stands.
    fn may_start(&self) -> Result<()> {
        if self.abort.load(Ordering::Acquire) {
            return Err(Error::Expired);
        }
        self.chunk.stands()
    }
    /// The step in a pass of its own.
    fn alone(self, worker: &mut EngineWorker) -> Result<StepRan<C>> {
        self.may_start()?;
        let started = Instant::now();
        let (session, call) = (&self.session, &self.call);
        worker
            .run_chunk(session, call, &call.step, &self.inputs()?, self.head, false)
            .map_err(engine_error)?;
        let output = match Self::reply(worker, session, &self.abort)? {
            Event::Chunk { output, .. } => output,
            Event::Withdrawn(_) => return Err(Error::Expired),
            _ => return Err(Error::Invalid),
        };
        Ok(StepRan {
            chunk: self.chunk,
            output,
            took: started.elapsed(),
        })
    }
    /// The chunk's reply. If the request is torn down meanwhile, cancel the session: the engine
    /// finishes the chunk and withdraws it, and the warm stage stays usable. Both replies are
    /// read, so nothing is left pending.
    // ponytail: on Windows the pipe cannot be polled; a chunk runs to its end or the kill.
    #[cfg_attr(not(unix), allow(unused_variables))]
    fn reply(worker: &mut EngineWorker, session: &str, abort: &AtomicBool) -> Result<Event> {
        #[cfg_attr(not(unix), allow(unused_mut))]
        let (mut outcome, mut cancelled, mut answered) = (None, false, false);
        loop {
            if let Some(event) = outcome.take_if(|_| !cancelled || answered) {
                return Ok(event);
            }
            #[cfg(unix)]
            {
                if !cancelled && outcome.is_none() && abort.load(Ordering::Acquire) {
                    worker.cancel(session).map_err(engine_error)?;
                    cancelled = true;
                }
                if !worker
                    .reply_ready(Duration::from_millis(20))
                    .map_err(engine_error)?
                {
                    continue;
                }
            }
            match worker.receive().map_err(engine_error)? {
                Event::Cancelled => answered = true,
                event => outcome = Some(event),
            }
        }
    }
    /// #200: the next rows of several requests, in one pass of the engine: what each gave, or
    /// why it did not run (the others did). A request torn down before the pass is not in it; one
    /// torn down during it has its row's result dropped by its own thread, so a pass is never
    /// cancelled for one of its requests. Nor is one in it whose bytes are not what its step says:
    /// that request ends, by itself. A row that cannot go with the others (it goes back over
    /// drafts that failed) has a pass of its own after theirs, as does one that is by itself.
    fn together(
        worker: &mut EngineWorker,
        rows: Vec<(u64, Self)>,
    ) -> Vec<(u64, Result<StepRan<C>>)> {
        let mut out = Vec::with_capacity(rows.len());
        let mut ready = Vec::with_capacity(rows.len());
        for (request, row) in rows {
            match row.may_start().and_then(|()| row.inputs().map(drop)) {
                Ok(()) => ready.push((request, row)),
                Err(error) => out.push((request, Err(error))),
            }
        }
        let mut went = vec![false; ready.len()];
        if ready.len() > 1 {
            let started = Instant::now();
            let step = Self::step(worker, &ready);
            let took = started.elapsed();
            let mut results = match step {
                Ok((sent, results)) => {
                    went = sent;
                    results.into_iter()
                }
                Err(error) => {
                    let lost = ready.into_iter().map(|(request, _)| (request, Err(error)));
                    out.extend(lost);
                    return out;
                }
            };
            let mut left = Vec::new();
            for ((request, row), went) in ready.into_iter().zip(&went) {
                if !went {
                    left.push((request, row));
                    continue;
                }
                let ran = results.next().unwrap_or(Err(Error::Invalid));
                let ran = ran.map(|output| StepRan {
                    chunk: row.chunk,
                    output: Some(output),
                    took,
                });
                out.push((request, ran));
            }
            ready = left;
        }
        for (request, row) in ready {
            out.push((request, row.alone(worker)));
        }
        out
    }
    /// The pass of `together`: whether each row went, and the results of those that did.
    #[allow(clippy::type_complexity)]
    fn step(
        worker: &mut EngineWorker,
        rows: &[(u64, Self)],
    ) -> Result<(Vec<bool>, Vec<Result<Output>>)> {
        let entries = rows
            .iter()
            .map(|(_, row)| {
                Ok(StepRow {
                    session: &row.session,
                    call: &row.call,
                    inputs: row.inputs()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let went = worker.run_step(&entries).map_err(engine_error)?;
        if !went.contains(&true) {
            return Ok((went, Vec::new()));
        }
        let Event::Step(results) = refused(worker.receive(), worker, "run_step")? else {
            return Err(Error::Invalid);
        };
        let results = results
            .into_iter()
            .map(|result| match result {
                Ok((_, output)) => Ok(output),
                Err(words) => {
                    eprintln!("STAGE_ENGINE_REFUSED step=run_step error=\"{words}\"");
                    Err(Error::Invalid)
                }
            })
            .collect();
        Ok((went, results))
    }
}
impl Drop for Engine<'_> {
    fn drop(&mut self) {
        self.turns.leave(self.request);
    }
}
impl Engine<'_> {
    /// Open this request's engine session; on the steps thread, so polls and renewals go on.
    fn begin(&mut self, plan: &Plan<'_>) -> Result<()> {
        let mut worker = turn(self.turns.call())?;
        if self.abort.load(Ordering::Acquire) {
            return Err(Error::Expired);
        }
        let _call = self.calls.begin();
        let scope = DataScope::from(&plan.steps.header(0, plan.index)?);
        let (prompt, output, made) = (plan.steps.prompt, plan.output, plan.made);
        let sampling = plan.sampling.clone();
        let mark = plan.steps.mark;
        if let Some(handle) = &plan.handle {
            return worker
                .adopt(handle, scope, prompt, output, sampling, made)
                .and_then(|()| worker.mark(handle, mark))
                .map_err(engine_error);
        }
        worker
            .begin_session_after(scope, prompt, output, sampling, made)
            .map_err(engine_error)?;
        let Event::Begun(session) = worker.receive().map_err(engine_error)? else {
            return Err(Error::Invalid);
        };
        let marked = worker.mark(&session, mark).map_err(engine_error);
        self.session = Some(session);
        marked
    }
    fn detokenize(&self, tokens: &[u32]) -> Result<String> {
        let mut worker = turn(self.turns.call())?;
        let _call = self.calls.begin();
        worker.detokenize(tokens).map_err(engine_error)?;
        let Event::Text(all) = worker.receive().map_err(engine_error)? else {
            return Err(Error::Invalid);
        };
        Ok(all)
    }
    /// Run a queued step: a decode step's one row in a pass with the other requests' that wait
    /// (`Turns::row`), anything else in a pass of its own.
    fn run(&mut self, chunk: Queued, head: bool) -> Result<(Queued, Option<Output>)> {
        let h = &chunk.input().headers()[0];
        let (rows, decode) = (h.token_count.get(), h.phase == TensorHeaderPhase::Decode);
        let call = RunChunk {
            version: Version,
            inputs: self
                .contract
                .layouts(rows, PAYLOAD)
                .map_err(engine_error)?
                .0,
            step: StepIdentity {
                scope: DataScope::from(h),
                phase: h.phase,
                position_start: BoundedU32::new(self.start + h.position_start.get())
                    .map_err(|_| Error::Invalid)?,
                token_count: h.token_count,
            },
        };
        let row = Row {
            session: self.session.clone().ok_or(Error::Invalid)?,
            call,
            chunk,
            first: self.first,
            head,
            abort: self.abort.clone(),
        };
        let ran = if decode && rows == 1 {
            let pass = |worker: &mut EngineWorker, rows| {
                let _call = self.calls.begin();
                Row::together(worker, rows)
            };
            let ran = self.turns.row(self.request, row, &self.abort, pass);
            ran.map_err(no_turn)??
        } else {
            let mut worker = turn(self.turns.chunk(self.request, &self.abort))?;
            let _call = self.calls.begin();
            row.alone(&mut worker)?
        };
        self.ms += ran.took.as_secs_f64() * 1e3;
        self.noted.ran(ran.took);
        self.rows += rows;
        Ok((ran.chunk, ran.output))
    }
}
/// A request's backend hold on the stage's shared runtime (GLY-190). Unless an engine session
/// may still be open (`live`), it is released when the request ends, success or failure: no
/// native work is left for it, and the runtime keeps nothing of the request.
#[derive(Default)]
struct Hold {
    backend: std::cell::OnceCell<StageBackend>,
    live: std::cell::Cell<bool>,
}
impl Drop for Hold {
    fn drop(&mut self) {
        if let Some(backend) = self.backend.get()
            && !self.live.get()
        {
            let _ = at("unloaded", backend.qualified_unloaded());
        }
    }
}
/// A queued step until it drains. Any early return drains it as failed, so the stage's
/// shared runtime (GLY-190) keeps nothing of a failed request: by then the engine has answered
/// for the step (a cancel included) or was killed, or never ran it.
struct Queued(Option<StageChunk>);
impl Queued {
    fn take(queued: &mpsc::Receiver<StageChunk>) -> Result<Self> {
        Ok(Self(Some(queued.try_recv().map_err(|_| Error::Invalid)?)))
    }
    fn drained(mut self) -> Result<()> {
        self.0
            .take()
            .ok_or(Error::Invalid)?
            .qualified_drained(false)
    }
}
impl std::ops::Deref for Queued {
    type Target = StageChunk;
    fn deref(&self) -> &StageChunk {
        self.0.as_ref().expect("a queued step until it drains")
    }
}
impl Drop for Queued {
    fn drop(&mut self) {
        if let Some(chunk) = self.0.take() {
            let _ = chunk.qualified_drained(true);
        }
    }
}
struct Data<'a> {
    stage: &'a Stage<'a>,
    /// This request's slot's data listener.
    listener: &'a PeerListener,
    owner: &'a StageWorker,
    backend: &'a StageBackend,
    routes: &'a [StageGrant; 2],
    /// Data connections dropped while waiting for the adjacent stage.
    refused: std::cell::Cell<u32>,
}
impl<'a> Data<'a> {
    /// The adjacent stage's connection: from its data address, through the stage handshake
    /// for this grant. Anything else is dropped and counted while the wait goes on.
    fn incoming(&self, peer: SocketAddr, grant: &StageGrant) -> Result<PeerStream> {
        let (stream, refused) = self.listener.accept_stage(
            self.stage.identity,
            self.stage.pin,
            grant,
            peer.ip(),
            Instant::now() + CONNECT_WAIT,
        )?;
        self.refused.set(self.refused.get() + refused);
        Ok(stream)
    }
    fn outgoing(&self, address: SocketAddr, grant: &StageGrant) -> Result<PeerStream> {
        // (from the address the plan has this machine at, which is where the next stage takes it
        // from: on a machine with several the system may choose another)
        let own = SocketAddr::new(self.listener.local_addr()?.ip(), 0);
        PeerStream::connect_stage(
            network::connect(address, Some(own), Duration::from_secs(2))?,
            self.stage.identity,
            self.stage.pin,
            grant.clone(),
        )
    }
    /// This stage's data connections, [in, out]. The pipeline connects in route order: the
    /// first stage connects to the second, each middle stage takes its connection from the
    /// stage before it and then connects to the next, and the last stage takes its connection
    /// and then connects back to the first, which takes it.
    fn connect(&self, steps: &Steps, plan: &Plan<'_>) -> Result<[DataStream; 2]> {
        let [input, output] = self.routes;
        let stages = steps.leases.len() as u32;
        let next = (plan.index + 1) % stages;
        // the first step's headers on each route: they name the route's scope
        let into = if plan.index == 0 {
            steps.header_at(
                steps.prefill(),
                TensorHeaderPhase::Decode,
                steps.prompt,
                1,
                0,
            )?
        } else {
            steps.header(0, plan.index)?
        };
        let onto = if next == 0 {
            steps.header_at(
                steps.prefill(),
                TensorHeaderPhase::Decode,
                steps.prompt,
                1,
                0,
            )?
        } else {
            steps.header(0, next)?
        };
        let take = |grant: &StageGrant, header: TensorHeader| -> Result<DataStream> {
            let peer = self.incoming(plan.from, grant)?;
            let admission = self.owner.data_admission(&peer, grant, header)?;
            DataStream::accept(peer, &admission)
        };
        let make = |grant: &StageGrant, header: TensorHeader| -> Result<DataStream> {
            let peer = self.outgoing(plan.to, grant)?;
            let admission = self.owner.data_admission(&peer, grant, header)?;
            DataStream::connect(peer, &admission)
        };
        if plan.index == 0 {
            let out = make(output, onto)?;
            let inp = take(input, into)?;
            Ok([inp, out])
        } else {
            let inp = take(input, into)?;
            let out = make(output, onto)?;
            Ok([inp, out])
        }
    }
    /// Open the next receive on `input`: admit it and grant its whole credit, so the peer can
    /// send as soon as it has the data.
    fn open<'s>(
        &'s self,
        input: &'s mut DataStream,
        slot: &'s mut Option<DataAdmission<'a>>,
        (grant, header, budget): (&StageGrant, TensorHeader, &ReceiveBudget),
    ) -> Result<FlowReceiver<'s, 'a>> {
        let total = header.total_tensor_bytes.0;
        let admission: &'s DataAdmission<'a> = slot.insert(at(
            "data_admission",
            self.owner.data_admission(input.peer(), grant, header),
        )?);
        let mut flow = at(
            "begin_receive",
            input.begin_receive(
                std::slice::from_ref(admission),
                budget,
                Instant::now() + DATA_WAIT,
            ),
        )?;
        at("grant_credit", flow.grant_credit(total))?;
        Ok(flow)
    }
    fn drain(mut flow: FlowReceiver<'_, '_>, total: u64) -> Result<ReceivedTensors> {
        for _ in 0..total.div_ceil(DATA_PAYLOAD_LIMIT as u64) {
            at("receive_chunk", flow.receive_chunk())?;
        }
        at("finish_receive", flow.finish())
    }
    /// Send one output. With `next`, the stage's next receive is opened once the bytes are
    /// on the wire, before their receipt comes back: its credit travels with them, so the
    /// peer's answer never waits a round trip for it.
    #[allow(clippy::too_many_arguments)]
    fn send<'s>(
        &'s self,
        out: &mut DataStream,
        grant: &StageGrant,
        header: TensorHeader,
        chunk: &StageChunk,
        bytes: &[u8],
        next: Option<(&'s mut DataStream, &'s mut Option<DataAdmission<'a>>)>,
        receive: (&StageGrant, TensorHeader, &ReceiveBudget),
    ) -> Result<Option<FlowReceiver<'s, 'a>>> {
        let admission = at(
            "output_admission",
            self.owner
                .output_admission(out.peer(), grant, header, chunk),
        )?;
        let mut flow = at(
            "begin_send",
            out.begin_send(std::slice::from_ref(&admission), Instant::now() + DATA_WAIT),
        )?;
        let DataControl::Credit { .. } = at("credit", flow.receive_control())? else {
            return Err(Error::Invalid);
        };
        let pieces = bytes.chunks(DATA_PAYLOAD_LIMIT);
        let count = pieces.len();
        for piece in pieces {
            at("send_chunk", flow.send_chunk(piece))?;
        }
        let opened = match next {
            Some((input, slot)) => Some(self.open(input, slot, receive)?),
            None => None,
        };
        for _ in 0..count {
            let DataControl::ReceiptAck { .. } = at("receipt", flow.receive_control())? else {
                return Err(Error::Invalid);
            };
        }
        at("finish_send", flow.finish())?;
        Ok(opened)
    }
    /// Run the queued step and send its boundary to the last stage; with `next`, open
    /// `receive` (the tokens that come back) as it goes out.
    #[allow(clippy::too_many_arguments)]
    fn forward<'s>(
        &'s self,
        engine: &mut Engine<'_>,
        out: &mut DataStream,
        queued: &mpsc::Receiver<StageChunk>,
        boundary: TensorHeader,
        receive: TensorHeader,
        budget: &ReceiveBudget,
        next: Option<(&'s mut DataStream, &'s mut Option<DataAdmission<'a>>)>,
    ) -> Result<Option<FlowReceiver<'s, 'a>>> {
        let chunk = Queued::take(queued)?;
        engine.noted.there();
        let (chunk, Some(Output::Boundary { bytes, .. })) = at("run", engine.run(chunk, false))?
        else {
            return Err(Error::Invalid);
        };
        let receive = (&self.routes[0], receive, budget);
        let opened = self.send(
            out,
            &self.routes[1],
            boundary,
            &chunk,
            &bytes,
            next,
            receive,
        )?;
        engine.noted.went();
        chunk.drained()?;
        Ok(opened)
    }
    /// First stage: prompt chunks start locally; the last one and every decode step open the
    /// receive for the tokens coming back as their boundary goes out. Each decode step is the
    /// last accepted token and its drafts (`Decoder`). Text is detokenized for the client after
    /// the next step has gone out.
    fn first(
        &self,
        engine: &mut Engine<'_>,
        plan: &Plan<'_>,
        text: &mpsc::SyncSender<(String, Vec<u32>)>,
    ) -> Result<Ran> {
        let steps = plan.steps;
        let [mut input, mut out] = at("connect", self.connect(steps, plan))?;
        let (queue, queued) = mpsc::sync_channel(1);
        // The tokens in hand and the next ones.
        let most = 8 * u64::from(MAX_DECODE_ROWS);
        let budget = ReceiveBudget::new(most, most, most)?;
        let mut ran = Ran::default();
        let mut slot = None;
        let mut prompt = |k: u64| -> Result<()> {
            let header = steps.header(k, 0)?;
            let start = steps.position(&header) as usize;
            let ids = plan
                .prompt
                .get(start..start + header.token_count.get() as usize)
                .ok_or(Error::Invalid)?;
            let bytes = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
            ran.prefill += 1;
            self.owner
                .enqueue_prompt(&self.routes[0], self.backend, header, bytes, &queue)
        };
        let (prefill, decode) = (steps.prefill(), TensorHeaderPhase::Decode);
        // The longest a chunk has taken here. Once the stages after this one are filled that is
        // the slowest stage's time: the next chunk goes out when the stage after has room for it.
        let mut longest = Duration::ZERO;
        let mut began = Instant::now();
        for k in 0..prefill {
            // (a prompt longer than its lease: the run pauses between two of its chunks, as it
            // does at a token below, and the next goes on from there. A chunk still has every
            // stage before it, and waits at most for the one ahead of it: they are done with it
            // before the lease ends)
            if k > 0 {
                longest = longest.max(began.elapsed());
                began = Instant::now();
                let through = longest * (steps.leases.len() as u32 + 1);
                if began >= plan.pause || began + through >= plan.lease_end {
                    return Ok(ran);
                }
            }
            if k == prefill - 1 {
                break;
            }
            prompt(k)?;
            let boundary = steps.header(k, 1)?;
            let unused = steps.header(k, 0)?;
            self.forward(engine, &mut out, &queued, boundary, unused, &budget, None)?;
        }
        prompt(prefill - 1)?;
        // The last stage's token for the prompt: one row at its end.
        let mut message = steps.header_at(prefill, decode, steps.prompt, 1, 0)?;
        let next = Some((&mut input, &mut slot));
        let boundary = steps.header(prefill - 1, 1)?;
        let mut flow = self
            .forward(
                engine,
                &mut out,
                &queued,
                boundary,
                message.clone(),
                &budget,
                next,
            )?
            .ok_or(Error::Invalid)?;
        // (#200: the answer's tokens before this run, whose text the client has)
        let made = plan
            .prompt
            .get(plan.prompt.len() - plan.made as usize..)
            .ok_or(Error::Invalid)?;
        let mut shown = if made.is_empty() || plan.raw {
            String::new()
        } else {
            engine.detokenize(made)?
        };
        let mut told = 0;
        let mut show = |engine: &mut Engine<'_>, tokens: &[u32]| -> Result<()> {
            if plan.raw {
                if tokens.len() > told {
                    text.try_send((String::new(), tokens[told..].to_vec()))
                        .map_err(|_| Error::Transport)?;
                    told = tokens.len();
                }
                return Ok(());
            }
            // ponytail: the whole answer is detokenized for each step; O(n^2) in its length.
            let all = if made.is_empty() {
                engine.detokenize(tokens)?
            } else {
                engine.detokenize(&[made, tokens].concat())?
            };
            // Hold back a partial UTF-8 character; never resend text already shown.
            if let Some(new) = all.strip_prefix(shown.as_str())
                && !new.is_empty()
                && !new.ends_with('\u{fffd}')
            {
                text.try_send((new.to_owned(), tokens[told..].to_vec()))
                    .map_err(|_| Error::Transport)?;
                shown = all;
                told = tokens.len();
            }
            Ok(())
        };
        let mut decoder = Decoder::new(plan, plan.prompt);
        loop {
            let rows = message.token_count.get();
            let received = Self::drain(flow, 4 * u64::from(rows))?;
            let tokens: Vec<u32> = received.tensors()[0]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let kept = at("accept", decoder.accept(&tokens))?;
            // (#200: a run whose lease is near its end pauses here: the later stages see their
            // connection close at a step's start, as at an answer's end)
            if decoder.done() || Instant::now() >= plan.pause {
                show(engine, &decoder.tokens)?;
                break;
            }
            // The next step: the last accepted token and its drafts, after the kept rows.
            let k = message.sequence.0;
            let start = steps.position(&message) + kept;
            let drafts = decoder.next();
            at(
                "enqueue_decode",
                self.owner.enqueue_decode(
                    &self.routes[0],
                    self.backend,
                    &received,
                    kept,
                    &drafts,
                    &queue,
                ),
            )?;
            drop(received);
            let rows = 1 + drafts.len() as u32;
            let boundary = steps.header_at(k, decode, start, rows, 1)?;
            message = steps.header_at(k + 1, decode, start + 1, rows, 0)?;
            let next = Some((&mut input, &mut slot));
            flow = self
                .forward(
                    engine,
                    &mut out,
                    &queued,
                    boundary,
                    message.clone(),
                    &budget,
                    next,
                )?
                .ok_or(Error::Invalid)?;
            ran.decode += 1;
            show(engine, &decoder.tokens)?;
        }
        decoder.finish(&mut ran);
        Ok(ran)
    }
    /// Last stage: run each boundary; a head step's tokens (one per decode row, checking the
    /// drafts) go back to the first stage. The next boundary's receive opens as the tokens go
    /// out (when both inputs fit in scratch), or after a prompt chunk has run and drained.
    fn last(&self, engine: &mut Engine<'_>, plan: &Plan<'_>) -> Result<Ran> {
        let steps = plan.steps;
        let [mut input, mut out] = at("connect", self.connect(steps, plan))?;
        let (queue, queued) = mpsc::sync_channel(1);
        // The largest boundary is the first prompt chunk or a drafted step (at most a chunk and
        // MAX_DECODE_ROWS rows); two can be held at once.
        let rows = steps
            .prompt
            .min(steps.chunk)
            .max(MAX_DECODE_ROWS.min(steps.chunk));
        let largest = 2 * 2 * u64::from(rows) * u64::from(steps.width);
        let budget = ReceiveBudget::new(largest, largest, largest)?;
        let mut ran = Ran::default();
        let mut slot = None;
        let mut decoder = Decoder::new(plan, plan.prompt);
        let decode = TensorHeaderPhase::Decode;
        let mut header = steps.header(0, plan.index)?;
        let mut flow = self.open(
            &mut input,
            &mut slot,
            (&self.routes[0], header.clone(), &budget),
        )?;
        loop {
            let k = header.sequence.0;
            let (start, rows) = (steps.position(&header), header.token_count.get());
            let head = header.phase == decode || start + rows == steps.prompt;
            // (a step after the first that never begins because the stage before closed: the
            // first stage paused the run, #200)
            let ended = k > 0;
            let received = match Self::drain_or_end(flow, header.total_tensor_bytes.0)? {
                Some(received) => received,
                None if ended => break,
                None => return at("receive_chunk", Err(Error::Transport)),
            };
            engine.noted.there();
            self.owner
                .enqueue_chunk(&self.routes[0], self.backend, received, &queue)?;
            let chunk = Queued::take(&queued)?;
            if !head {
                // The next prompt chunk opens once this one has run and drained: its receive
                // deadline then leaves out this chunk's compute, and two prompt chunks never
                // share the scratch budget.
                let (chunk, _) = engine.run(chunk, false)?;
                engine.noted.went();
                ran.prefill += 1;
                chunk.drained()?;
                header = steps.header(k + 1, plan.index)?;
                let opened = self.open(
                    &mut input,
                    &mut slot,
                    (&self.routes[0], header.clone(), &budget),
                );
                flow = match opened {
                    Ok(flow) => flow,
                    // (the run paused: see above)
                    Err(Error::Transport) => break,
                    Err(error) => return Err(error),
                };
                continue;
            }
            let (chunk, Some(Output::Token { tokens, .. })) = engine.run(chunk, true)? else {
                return Err(Error::Invalid);
            };
            if header.phase == decode {
                ran.decode += 1;
            } else {
                ran.prefill += 1;
            }
            let kept = decoder.accept(&tokens)?;
            let done = decoder.done();
            // The tokens are for positions end - len + 1 ..= end.
            let message_start = start + rows + 1 - tokens.len() as u32;
            let back = steps.header_at(k + 1, decode, message_start, tokens.len() as u32, 0)?;
            let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
            let next = if done {
                None
            } else {
                let start = message_start + kept;
                let rows = 1 + decoder.next().len() as u32;
                Some(steps.header_at(k + 1, decode, start, rows, plan.index)?)
            };
            // Early only while this step's input and the next one fit in scratch together.
            let early = next
                .as_ref()
                .filter(|n| header.total_tensor_bytes.0 + n.total_tensor_bytes.0 <= plan.scratch);
            if let Some(next) = early {
                let receive = (&self.routes[0], next.clone(), &budget);
                let into = Some((&mut input, &mut slot));
                flow = self
                    .send(
                        &mut out,
                        &self.routes[1],
                        back,
                        &chunk,
                        &bytes,
                        into,
                        receive,
                    )?
                    .ok_or(Error::Invalid)?;
                engine.noted.went();
                chunk.drained()?;
                header = next.clone();
                continue;
            }
            let unused = (&self.routes[0], header.clone(), &budget);
            self.send(
                &mut out,
                &self.routes[1],
                back,
                &chunk,
                &bytes,
                None,
                unused,
            )?;
            engine.noted.went();
            chunk.drained()?;
            let Some(next) = next else {
                break;
            };
            header = next;
            let opened = self.open(
                &mut input,
                &mut slot,
                (&self.routes[0], header.clone(), &budget),
            );
            flow = match opened {
                Ok(flow) => flow,
                // (the run paused: see above)
                Err(Error::Transport) => break,
                Err(error) => return Err(error),
            };
        }
        decoder.finish(&mut ran);
        Ok(ran)
    }
    /// A middle stage (three or more stages): each step's boundary from the stage before,
    /// through this stage's layers, to the next. It sees no tokens, so it predicts every step
    /// from the plan alone: the prompt's chunks, then one row a decode step (a pipeline with a
    /// middle stage does not draft). Each receive is admitted for exactly that step's header,
    /// so the stage before can send nothing else: no other rows, positions, width or type. The
    /// run's end is the stage before closing its connection at the start of a step after the
    /// first; there are at most `prefill + output - 1` steps, and each waits at most DATA_WAIT.
    /// Anything else fails the request.
    fn middle(&self, engine: &mut Engine<'_>, plan: &Plan<'_>) -> Result<Ran> {
        let steps = plan.steps;
        let [mut input, mut out] = at("connect", self.connect(steps, plan))?;
        let (queue, queued) = mpsc::sync_channel(1);
        let rows = steps.prompt.min(steps.chunk).max(1);
        let largest = 2 * 2 * u64::from(rows) * u64::from(steps.width);
        let budget = ReceiveBudget::new(largest, largest, largest)?;
        let prefill = steps.prefill();
        let most = steps.most(plan.output);
        let step = |k: u64, to: u32| steps.undrafted(k, to);
        let mut ran = Ran::default();
        let mut slot = None;
        for k in 0..most {
            let header = step(k, plan.index)?;
            let total = header.total_tensor_bytes.0;
            let waited = Instant::now();
            let opened = self.open(
                &mut input,
                &mut slot,
                (&self.routes[0], header.clone(), &budget),
            );
            // (a step after the first that never begins because the stage before closed: the
            // run's end; a wait that ran out is not an end)
            let ended = |error: &Error| {
                k > 0 && matches!(error, Error::Transport) && waited.elapsed() < DATA_WAIT
            };
            let flow = match opened {
                Ok(flow) => flow,
                Err(error) if ended(&error) => break,
                Err(error) => return Err(error),
            };
            let received = match Self::drain_or_end(flow, total) {
                Ok(Some(received)) => received,
                Ok(None) if ended(&Error::Transport) => break,
                Ok(None) => return at("receive_chunk", Err(Error::Transport)),
                Err(error) => return Err(error),
            };
            engine.noted.there();
            self.owner
                .enqueue_chunk(&self.routes[0], self.backend, received, &queue)?;
            let chunk = Queued::take(&queued)?;
            let (chunk, Some(Output::Boundary { bytes, .. })) =
                at("run", engine.run(chunk, false))?
            else {
                return Err(Error::Invalid);
            };
            if k < prefill {
                ran.prefill += 1;
            } else {
                ran.decode += 1;
            }
            let onward = step(k, plan.index + 1)?;
            let unused = (&self.routes[0], header, &budget);
            self.send(
                &mut out,
                &self.routes[1],
                onward,
                &chunk,
                &bytes,
                None,
                unused,
            )?;
            engine.noted.went();
            chunk.drained()?;
        }
        Ok(ran)
    }
    /// `drain`, or None where the stage before closed its connection before the step's first
    /// piece (its answer is over).
    fn drain_or_end(mut flow: FlowReceiver<'_, '_>, total: u64) -> Result<Option<ReceivedTensors>> {
        for piece in 0..total.div_ceil(DATA_PAYLOAD_LIMIT as u64) {
            match flow.receive_chunk() {
                Err(Error::Transport) if piece == 0 => return Ok(None),
                result => at("receive_chunk", result)?,
            }
        }
        at("finish_receive", flow.finish()).map(Some)
    }
}

/// GLY-360: what both stages derive alike for decode steps, so each predicts the other's next
/// header exactly: the drafts after each step's first token (an n-gram lookup over the prompt
/// and the accepted tokens), the tokens accepted from the last stage's per-row tokens, and
/// where the answer stops.
struct Decoder<'p> {
    plan: &'p Plan<'p>,
    /// The prompt, then the accepted tokens.
    history: Vec<u32>,
    tokens: Vec<u32>,
    stopped: bool,
    /// The drafts of the step in flight (after its first token).
    drafts: Vec<u32>,
    drafted: u32,
    accepted: u32,
}
impl<'p> Decoder<'p> {
    fn new(plan: &'p Plan<'p>, prompt: &[u32]) -> Self {
        Self {
            plan,
            history: prompt.to_vec(),
            tokens: Vec::new(),
            stopped: false,
            drafts: Vec::new(),
            drafted: 0,
            accepted: 0,
        }
    }
    /// Take the last stage's tokens for the step in flight, one per row: the drafts they
    /// confirm, then the one after. Returns how many drafts held.
    fn accept(&mut self, rows: &[u32]) -> Result<u32> {
        if rows.len() != self.drafts.len() + 1 {
            return Err(Error::Invalid);
        }
        let kept = rows
            .iter()
            .zip(&self.drafts)
            .take_while(|(row, draft)| row == draft)
            .count();
        self.accepted += kept as u32;
        for &token in &rows[..=kept] {
            self.tokens.push(token);
            self.history.push(token);
            self.stopped = self.plan.stop.contains(&token);
            if self.done() {
                break;
            }
        }
        Ok(kept as u32)
    }
    fn done(&self) -> bool {
        self.stopped || self.tokens.len() as u32 >= self.plan.output
    }
    /// The next step's drafts: at most `drafts` of them, only as many as the answer still has
    /// room for after the step's own token, and a step is at most one chunk.
    fn next(&mut self) -> Vec<u32> {
        let room = self.plan.output as usize - self.tokens.len() - 1;
        let rows = MAX_DECODE_ROWS.min(self.plan.steps.chunk) as usize;
        let most = (self.plan.drafts as usize).min(room).min(rows - 1);
        self.drafts = draft::draft(&self.history, most);
        self.drafted += self.drafts.len() as u32;
        self.drafts.clone()
    }
    fn finish(self, ran: &mut Ran) {
        ran.tokens = self.tokens;
        ran.stopped = self.stopped;
        ran.drafted = self.drafted;
        ran.accepted = self.accepted;
    }
}

/// #1308: the most requests that wait for a session at once, and of one verified client.
pub const MAX_WAITING: usize = 16;
pub const MAX_WAITING_PER_CLIENT: usize = 8;
/// The longest a request waits for a session.
pub const WAIT_LIMIT: Duration = Duration::from_secs(60);
/// What a request refused for want of a session is told to wait before it is sent again.
pub const RETRY_AFTER_SECONDS: u32 = 1;
/// How often a waiting request looks whether its client is still there.
const WAIT_LOOK: Duration = Duration::from_millis(100);
/// How long a request that a stage dropped before any engine started waits for that stage's
/// next sample to say whether it still serves (#1316: a stage whose engine was killed hears it
/// only at its next engine call, as the run's first request after a kill found).
const STOP_HEARD: Duration = Duration::from_secs(2);

/// The most sessions a pipeline holds: as many rows as one pass of a stage takes together
/// (`glyd::MAX_SESSIONS`).
pub const MAX_SESSIONS: usize = glyd::MAX_SESSIONS as usize;
/// The connections the chat API takes of one address: on loopback every local caller is one.
pub const CALLERS: usize = MAX_WAITING + MAX_SESSIONS;
/// #1308: the pipeline's sessions, the count the plan gave (the same on every stage). A request
/// takes one for its whole life and gives it back on every end, whatever ended it (done, failed,
/// its client gone, a stage lost: `Taken`'s drop); the stages say when they have unwound the
/// request that had it (`Command::Claim`). With all taken, a request waits its turn,
/// first come first served, while its client is there, at most `MAX_WAITING` requests
/// (`MAX_WAITING_PER_CLIENT` of one client, as its token verified it) and at most the wait
/// given; past either it is refused, and answered 503 with Retry-After.
pub struct Sessions {
    queue: std::sync::Mutex<Queue>,
    turn: std::sync::Condvar,
    /// What the scopes of the requests are named with (`Command::Claim`).
    names: starlings_security::ScopeKey,
}
/// Whose the session is that a request leaves in its place on the stages.
#[derive(Clone, PartialEq)]
struct Left {
    credential: starlings_security::Credential,
    scope: Digest,
}
struct Queue {
    slots: Vec<Slot>,
    /// The scopes whose sessions the stages are still to end (`forget`).
    over: Vec<Digest>,
    /// How many of them the plan has: a later plan may have fewer or more (`set`).
    count: usize,
    /// Each waiting request's ticket and client, in order of arrival.
    waiting: std::collections::VecDeque<(u64, starlings_protocol::NodeId)>,
    next: u64,
}
#[derive(Clone, Default)]
struct Slot {
    taken: bool,
    /// When it was given back.
    back: Option<Instant>,
    /// What the last request in it left on the stages, or may have.
    left: Option<Left>,
}
impl Queue {
    /// The one given back the longest ago (its stages have had the most time to unwind it).
    fn free(&self) -> Option<usize> {
        let slots = self.slots.iter().take(self.count).enumerate();
        let (slot, _) = slots
            .filter(|(_, s)| !s.taken)
            .min_by_key(|(_, s)| s.back)?;
        Some(slot)
    }
}
/// One session of `Sessions`, given back when dropped.
pub struct Taken<'a> {
    sessions: &'a Sessions,
    slot: usize,
    /// The scope of what was left in it before, until every stage has taken that up.
    before: Option<Digest>,
}
impl Drop for Taken<'_> {
    fn drop(&mut self) {
        let mut queue = self.sessions.lock();
        queue.over.extend(self.before.take());
        let slot = &mut queue.slots[self.slot];
        (slot.taken, slot.back) = (false, Some(Instant::now()));
        drop(queue);
        self.sessions.turn.notify_all();
    }
}
/// How long a request waits for the session its conversation is kept in where another still has
/// it: the one before it, whose answer the client has and whose stages are closing.
const EXCHANGE_WAIT: Duration = Duration::from_millis(250);
impl Taken<'_> {
    /// From here on the stages may hold what this request leaves in the session. What was left
    /// there before is over once each has said where it goes on (`taken_up`); where one may not
    /// have come to that, it is told so afterwards.
    fn leaves(&mut self, left: Left) {
        let mut queue = self.sessions.lock();
        let before = queue.slots[self.slot].left.replace(left);
        queue.over.extend(self.before.take());
        self.before = before.map(|b| b.scope);
    }
    fn taken_up(&mut self) {
        self.before = None;
    }
    /// Session `slot` in place of the one held, which goes back as it was before it was taken
    /// (nothing of it was used): whether it was free, or came free within EXCHANGE_WAIT.
    fn exchange(&mut self, slot: usize) -> bool {
        let until = Instant::now() + EXCHANGE_WAIT;
        let mut queue = self.sessions.lock();
        loop {
            if slot >= queue.count {
                return false;
            }
            if !queue.slots[slot].taken {
                break;
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            queue = self
                .sessions
                .turn
                .wait_timeout(queue, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        queue.slots[slot].taken = true;
        queue.slots[self.slot].taken = false;
        self.slot = slot;
        drop(queue);
        self.sessions.turn.notify_all();
        true
    }
}
/// Why a request got no session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoSession {
    /// `MAX_WAITING` wait already, or `MAX_WAITING_PER_CLIENT` of this client.
    Full,
    /// None came free within the wait.
    TimedOut,
    /// The client left while it waited.
    Gone,
}
impl Sessions {
    pub fn new(count: usize) -> Result<Self> {
        Ok(Self {
            names: starlings_security::ScopeKey::new()?,
            queue: std::sync::Mutex::new(Queue {
                slots: vec![Slot::default(); count],
                over: Vec::new(),
                count,
                waiting: Default::default(),
                next: 0,
            }),
            turn: std::sync::Condvar::new(),
        })
    }
    /// Whether the stages may hold something of a request that has ended.
    pub fn keeps(&self) -> bool {
        let queue = self.lock();
        !queue.over.is_empty() || queue.slots.iter().any(|s| s.left.is_some())
    }
    /// The scopes that are over: those of credentials that do not `hold` any more, and what a
    /// request that was lost may have left behind it.
    fn over(&self, holds: impl Fn(&starlings_security::Credential) -> bool) -> Vec<Digest> {
        let left: Vec<Left> = (self.lock().slots.iter())
            .filter_map(|s| s.left.clone())
            .collect();
        // (asked with the queue free: the authority's answer may wait for its lock)
        let gone: Vec<Left> = (left.into_iter())
            .filter(|l| !holds(&l.credential))
            .collect();
        let mut queue = self.lock();
        let queue = &mut *queue;
        for slot in &mut queue.slots {
            if slot.left.as_ref().is_some_and(|l| gone.contains(l)) {
                queue.over.extend(slot.left.take().map(|l| l.scope));
            }
        }
        queue
            .over
            .sort_unstable_by(|a, b| a.as_str().cmp(b.as_str()));
        queue.over.dedup();
        queue.over.clone()
    }
    /// Every stage has ended what it held of `scopes`.
    fn ended(&self, scopes: &[Digest]) {
        self.lock().over.retain(|s| !scopes.contains(s));
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// #200: another plan's sessions, from the next one given on. A request that holds one past
    /// them keeps it as long as its run lasts, and takes another to go on.
    pub fn set(&self, count: usize) {
        let mut queue = self.lock();
        let most = queue.slots.len().max(count);
        queue.slots.resize_with(most, Slot::default);
        queue.count = count;
        drop(queue);
        self.turn.notify_all();
    }
    /// The sessions of the plan now.
    pub fn count(&self) -> usize {
        self.lock().count
    }
    /// The sessions taken and the requests waiting, now.
    pub fn usage(&self) -> (usize, usize) {
        let queue = self.lock();
        (
            queue.slots.iter().filter(|s| s.taken).count(),
            queue.waiting.len(),
        )
    }
    /// A session for a request of `client`: at once where one is free and none waits, else in
    /// its turn within `wait`, while `gone` says its client is still there.
    pub fn take(
        &self,
        client: starlings_protocol::NodeId,
        wait: Duration,
        gone: impl Fn() -> bool,
    ) -> std::result::Result<Taken<'_>, NoSession> {
        let mut queue = self.lock();
        if queue.waiting.is_empty()
            && let Some(slot) = queue.free()
        {
            queue.slots[slot].taken = true;
            return Ok(Taken {
                sessions: self,
                slot,
                before: None,
            });
        }
        if queue.waiting.len() >= MAX_WAITING
            || queue.waiting.iter().filter(|(_, c)| *c == client).count() >= MAX_WAITING_PER_CLIENT
        {
            return Err(NoSession::Full);
        }
        let ticket = queue.next;
        queue.next += 1;
        queue.waiting.push_back((ticket, client));
        let until = Instant::now() + wait;
        let outcome = loop {
            if queue.waiting.front().is_some_and(|(t, _)| *t == ticket)
                && let Some(slot) = queue.free()
            {
                queue.slots[slot].taken = true;
                break Ok(slot);
            }
            let now = Instant::now();
            if now >= until {
                break Err(NoSession::TimedOut);
            }
            if gone() {
                break Err(NoSession::Gone);
            }
            queue = self
                .turn
                .wait_timeout(queue, (until - now).min(WAIT_LOOK))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        };
        queue.waiting.retain(|(t, _)| *t != ticket);
        drop(queue);
        // (the next in line may go: this one took a session, or left the line)
        self.turn.notify_all();
        outcome.map(|slot| Taken {
            sessions: self,
            slot,
            before: None,
        })
    }
}
/// The answer to a request that got no session: 503, to be sent again (with Retry-After).
fn no_session(request_id: RequestId, why: NoSession) -> starlings_protocol::WireError {
    let message = match why {
        NoSession::TimedOut => format!(
            "Busy: every session of the cluster was taken for {} s; send the request again",
            WAIT_LIMIT.as_secs()
        ),
        _ => format!(
            "Busy: every session of the cluster is taken and {MAX_WAITING} requests wait (at \
             most {MAX_WAITING_PER_CLIENT} of one client); send the request again"
        ),
    };
    starlings_protocol::WireError {
        error: starlings_protocol::ErrorDetail {
            code: starlings_protocol::ErrorDetailCode::CapacityUnavailable,
            message,
            request_id,
            retryable: true,
        },
    }
}

/// The pipeline as its coordinator serves it now. A plan made again (#200) takes its place: for
/// the requests after it, and for one whose stage was lost.
pub struct Serving {
    pub route: PipelineRoute,
    /// Each stage's control request sequence: increasing across requests and restarts (it starts
    /// at the clock's microseconds), one request applied at a time.
    sequences: Vec<std::sync::Mutex<u64>>,
    /// Its model was stopped: nothing waits for its stages to serve again.
    ended: std::sync::atomic::AtomicBool,
}
impl Serving {
    pub fn new(route: PipelineRoute) -> std::sync::Arc<Self> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_micros() as u64);
        std::sync::Arc::new(Self {
            sequences: route
                .stages
                .iter()
                .map(|_| std::sync::Mutex::new(now))
                .collect(),
            route,
            ended: false.into(),
        })
    }
}
/// The model that `current` serves was stopped: a request whose stage goes ends, and is not held
/// for the plan after this one, since there is none.
pub fn end(current: &Current) {
    serving(current)
        .ended
        .store(true, std::sync::atomic::Ordering::Relaxed);
}
fn ended(current: &Current) -> bool {
    serving(current)
        .ended
        .load(std::sync::atomic::Ordering::Relaxed)
}
pub type Current = std::sync::RwLock<std::sync::Arc<Serving>>;
pub(crate) fn serving(current: &Current) -> std::sync::Arc<Serving> {
    current
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// #200: how often a request goes on after a stage of its run was lost. No more: a request that
/// itself stops an engine would stop it each time.
pub const RESUMES: u32 = 2;
/// The most seconds such a request waits, in all, until every stage serves a plan
/// (`PipelineRoute::resume_seconds`): the lost machine's time to be given up, the new plan, and
/// the load of its layers.
pub const RESUME_MOST: u32 = 300;
/// A stream that waits says so this often, so that nothing between takes it for a dead one.
const RESUME_SAID: Duration = Duration::from_secs(10);

/// One request's answer so far. The stages make it in one run, or in another after it where a
/// stage was lost (#200): that one begins after the tokens made.
struct Answer {
    asked: Asked,
    /// The most tokens of all its runs.
    output: u32,
    request_id: RequestId,
    /// Its name to the client: the first run's plan.
    id: Option<String>,
    created: i64,
    begun: Instant,
    /// The client's end: `response` until a stream's head is sent, then `sse`.
    response: Option<ClientResponse>,
    // #1316: a stream's head is sent with its first text, so that a request a stage drops before
    // any text (its engine had stopped) is still answered with a status of its own.
    sse: Option<starlings_security::ClientStream>,
    prompt: u32,
    /// How many of the prompt's tokens the stages held already as the first run began.
    cached: Option<u32>,
    content: String,
    /// The tokens `content` is of.
    made: Vec<u32>,
    first_text: Option<f64>,
    resumed: u32,
    /// Whether a machine of the cluster passes the answer on: it is told the tokens of each
    /// piece, and goes on with them at the next coordinator where this one is lost (#582).
    passed: bool,
    /// What is noted of it, for `trace`.
    trace: Live,
    /// Asked for in tokens, and for more of them than one run may make: its asker goes on.
    part: bool,
}
impl Drop for Answer {
    fn drop(&mut self) {
        self.keep(End::Failed);
    }
}
impl Answer {
    /// Its trace is kept with the last ones, once: before its client is told of its end, so that
    /// one who asks for the trace then finds it.
    fn keep(&mut self, end: End) {
        // (`prompt` is counted by the time a run begins)
        let tokens = (self.prompt, self.made.len() as u32);
        let id = self.id.as_deref().unwrap_or_default();
        self.trace.keep(id, end, tokens, self.first_text);
    }
    /// Whether its client has left.
    fn left(&self) -> bool {
        self.client()
            .is_ok_and(|c| c.watch().and_then(|w| w.check()).is_err())
    }
    fn client(&self) -> Result<&starlings_security::ClientStream> {
        self.sse
            .as_ref()
            .or(self.response.as_ref().map(AsRef::as_ref))
            .ok_or(Error::Transport)
    }
    /// How many of the prompt's tokens the machines had kept, where some were. Told only to a
    /// request that named its scope, as `glyd serve` does.
    fn told(&self) -> Option<u32> {
        self.asked.salt()?;
        let cached = self.cached?.min(self.prompt);
        (cached > 0).then_some(cached)
    }
    fn streams(&self) -> bool {
        self.asked
            .chat()
            .is_none_or(|chat| chat.stream == Some(true))
    }
    fn chunk(&self, delta: serde_json::Value, finish: Option<&str>) -> serde_json::Value {
        serde_json::json!({
            "id": self.id, "object": "chat.completion.chunk",
            "created": self.created, "model": self.asked.model(),
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    }
    /// The stream to the client, its head sent.
    fn stream(&mut self) -> Result<&mut starlings_security::ClientStream> {
        if self.sse.is_none() {
            self.sse = Some(self.response.take().ok_or(Error::Invalid)?.stream()?);
        }
        self.sse.as_mut().ok_or(Error::Invalid)
    }
    /// The stream of a request given in tokens: it begins with how many of them the stages held,
    /// where that is told.
    fn tokens(&mut self) -> Result<&mut starlings_security::ClientStream> {
        let told = self.sse.is_none().then(|| self.told()).flatten();
        let sse = self.stream()?;
        if let Some(tokens) = told {
            sse.event(&serde_json::to_vec(&RunEvent::Kept { tokens })?)?;
        }
        Ok(sse)
    }
    /// The answer's next text and the tokens it is of.
    fn text(&mut self, text: &str, ids: &[u32]) -> Result<()> {
        self.first_text
            .get_or_insert_with(|| self.begun.elapsed().as_secs_f64() * 1e3);
        if self.asked.tokens().is_some() {
            let (at, ids) = (self.made.len() as u32, ids.into());
            self.tokens()?
                .event(&serde_json::to_vec(&RunEvent::Made { at, ids })?)?;
        } else if self.streams() {
            let first = self.content.is_empty() && self.made.is_empty();
            let role = first.then_some("assistant");
            let event = self.chunk(serde_json::json!({"role": role, "content": text}), None);
            let (event, prompt, passed) = (serde_json::to_vec(&event)?, self.prompt, self.passed);
            let sse = self.stream()?;
            if passed {
                sse.event_of(&event, prompt, ids)?;
            } else {
                sse.event(&event)?;
            }
        }
        self.content.push_str(text);
        self.made.extend(ids);
        if self.content.len() > starlings_protocol::MAX_JSON_BYTES / 2
            || self.made.len() > self.output as usize
        {
            return Err(Error::Capacity);
        }
        Ok(())
    }
    /// The answer's end: its reason and its tokens.
    fn finish(&mut self, finish: &str, tokens: u32) -> Result<()> {
        self.keep(match finish {
            "stop" => End::Stop,
            _ if self.part => End::GoesOn,
            _ => End::Length,
        });
        if self.asked.tokens().is_some() {
            let how = if finish == "stop" {
                Ended::Stop
            } else {
                Ended::Length
            };
            let sse = self.tokens()?;
            sse.event(&serde_json::to_vec(&RunEvent::Ended { how })?)?;
            return sse.finish();
        }
        let mut usage = serde_json::json!({"prompt_tokens": self.prompt,
            "completion_tokens": tokens, "total_tokens": self.prompt + tokens});
        if let Some(cached) = self.told() {
            usage["prompt_tokens_details"] = serde_json::json!({"cached_tokens": cached});
        }
        if self.streams() {
            let mut last = self.chunk(serde_json::json!({}), Some(finish));
            last["usage"] = usage;
            let sse = self.stream()?;
            sse.event(&serde_json::to_vec(&last)?)?;
            return sse.finish();
        }
        let whole = serde_json::json!({
            "id": self.id, "object": "chat.completion", "created": self.created,
            "model": self.asked.model(), "usage": usage,
            "choices": [{"index": 0, "finish_reason": finish,
                "message": {"role": "assistant", "content": self.content}}],
        });
        let response = self.response.take().ok_or(Error::Invalid)?;
        response.json(&serde_json::to_vec(&whole)?)
    }
    fn fail(&mut self, error: Error) {
        self.keep(if self.left() { End::Left } else { End::Failed });
        if self.asked.tokens().is_some() {
            let words = "one of the machines that run the model stopped answering";
            self.refuse(&Fault::new(Why::Lost, words));
            return;
        }
        self.fails(crate::inference::failure(error, self.request_id));
    }
    /// Its model was stopped while the request ran or waited.
    fn stopped(&mut self) {
        self.keep(End::Failed);
        if self.asked.tokens().is_some() {
            self.refuse(&Fault::new(Why::Stopped, "the model was stopped"));
            return;
        }
        self.fails(stopped(self.request_id));
    }
    fn fails(&mut self, failure: starlings_protocol::WireError) {
        if let Some(sse) = &mut self.sse {
            let _ = sse.fail(&failure);
        } else if let Some(response) = self.response.take() {
            let _ = response.fail(&failure);
        }
    }
    /// Why a request for tokens ends, before its stream or in it.
    fn refuse(&mut self, fault: &Fault) {
        if let Some(sse) = &mut self.sse {
            let _ = sse.refuse(fault);
        } else if let Some(response) = self.response.take() {
            let _ = response.refuse(fault);
        }
    }
    /// Refused for want of a session, to be sent again.
    fn no_session(&mut self, why: NoSession) {
        if self.asked.tokens().is_some() {
            let words = match why {
                NoSession::TimedOut => "every place of the cluster was taken for a minute",
                _ => "every place of the cluster is taken, and so is the line for one",
            };
            self.refuse(&Fault::new(Why::Busy, words).after(RETRY_AFTER_SECONDS));
        } else if let Some(response) = self.response.take() {
            let refused = no_session(self.request_id, why);
            let _ = response.fail_retry(&refused, RETRY_AFTER_SECONDS);
        }
    }
    /// Refused as a cluster that is not ready refuses, to be sent again.
    fn not_ready(&mut self) -> Error {
        if self.asked.tokens().is_some() {
            self.refuse(&loads("one of the machines loads its layers again"));
            return Error::Capacity;
        }
        if let Some(response) = self.response.take() {
            let _ = response.fail_retry(&not_ready(self.request_id), RETRY_AFTER_SECONDS);
        }
        Error::Capacity
    }
    /// #200: whether the run that ended with `error` is one another can follow: tokens were
    /// made, a stage was lost (its connection, or its standing with the registry) within the
    /// run's own time, and the client is there. A run that no stage started (`started` false: one
    /// was lost again, or a restarted one began another epoch meanwhile) does not count.
    fn goes_on(&self, error: Error, ran: Duration, started: bool, route: &PipelineRoute) -> bool {
        route.resume_seconds > 0
            && !self.made.is_empty()
            && (self.resumed < RESUMES || !started)
            && matches!(error, Error::Transport | Error::Expired | Error::Denied)
            && ran < Duration::from_millis(route.lifetime_ms.into())
            && self.client().and_then(|c| c.watch()?.check()).is_ok()
    }
    /// The answer's end where a lost run had made all of it: its reason.
    fn whole(&self, route: &PipelineRoute) -> Option<&'static str> {
        if self
            .made
            .last()
            .is_some_and(|t| self.asked.ends(route).contains(t))
        {
            return Some("stop");
        }
        (self.made.len() >= self.output as usize).then_some("length")
    }
    /// Until every stage serves the pipeline's plan, the same one or another, or None at `until`
    /// or once the client is gone.
    fn cluster(
        &mut self,
        reader: &EnrollmentReader,
        current: &Current,
        until: Instant,
    ) -> Option<(std::sync::Arc<Serving>, AuthorityEpoch)> {
        let watch = self.client().and_then(|c| c.watch()).ok()?;
        let mut said: Option<Instant> = None;
        while Instant::now() < until {
            watch.check().ok()?;
            if ended(current) {
                return None;
            }
            let serving = serving(current);
            if let Ok(epoch) = reader.registry_epoch()
                && all_serve(reader, &serving.route, epoch.number)
            {
                return Some((serving, epoch));
            }
            if said.is_none_or(|at| at.elapsed() >= RESUME_SAID) {
                said = Some(Instant::now());
                if let Some(sse) = &mut self.sse {
                    sse.waiting().ok()?;
                }
            }
            thread::sleep(Duration::from_millis(100));
        }
        None
    }
}

/// Coordinator side: admit the client, take one of the pipeline's sessions (waiting its turn
/// while all are taken), count on the first stage, give each stage its lease, session and
/// grants, then relay the first stage's text as SSE (or one JSON answer). Where a stage is lost
/// after the answer began, the request waits until every stage serves a plan again, and goes on
/// after the tokens made (#200).
pub fn dispatch(
    incoming: IncomingClient,
    admission: &ClientAdmission,
    reader: &EnrollmentReader,
    current: &Current,
    sessions: &Sessions,
    board: &crate::api::view::Board,
) -> Result<()> {
    let mut serving = serving(current);
    let mut epoch = reader.registry_epoch()?;
    let route = &serving.route;
    let (came, response) =
        crate::api::coordinator::admit(incoming, admission, &binding(route, epoch), route)?;
    let request_id: RequestId = id()?;
    let (asked, passed, made) = match came {
        Admitted::Front => {
            return match serves(reader, &serving) {
                Some(served) => response.json(&serde_json::to_vec(&served)?),
                None => response.refuse(&Fault::new(
                    Why::Failed,
                    "its coordinator was started without the model's files",
                )),
            };
        }
        Admitted::Record(path) => {
            let key = response.credential();
            return match crate::api::record(board, &path, Some(&key)) {
                Some(record) => response.json(&record),
                None => response.refuse(&loads("its coordinator starts")),
            };
        }
        Admitted::Tokens(ask) => {
            let (asked, made) = crate::api::coordinator::apart(ask);
            (asked, None, made)
        }
        Admitted::Chat(chat, passed) => {
            let temperature = chat.temperature.unwrap_or(0.0);
            let top_p = chat.top_p.unwrap_or(1.0);
            if chat.max_tokens.get() > route.max_output_tokens
                || !(0.0..=2.0).contains(&temperature)
                || !(top_p > 0.0 && top_p <= 1.0)
            {
                let _ = response.fail(&crate::inference::failure(Error::Invalid, request_id));
                return Err(Error::Invalid);
            }
            let chat = Box::new(chat);
            (Asked::Chat { chat }, passed, Vec::new())
        }
    };
    let mut answer = Answer {
        trace: Live::new(
            response.credential(),
            (route.front.as_ref()).map_or_else(String::new, |f| f.name.clone()),
        ),
        part: asked
            .tokens()
            .is_some_and(|ask| ask.most > crate::api::coordinator::most(ask, route)),
        output: match &asked {
            Asked::Chat { chat } => chat.max_tokens.get(),
            Asked::Tokens { ask } => made.len() as u32 + crate::api::coordinator::most(ask, route),
        },
        id: asked.tokens().map(|ask| ask.id.clone()),
        asked,
        request_id,
        created: time::OffsetDateTime::now_utc().unix_timestamp(),
        begun: Instant::now(),
        response: Some(response),
        sse: None,
        prompt: 0,
        cached: None,
        content: String::new(),
        made,
        first_text: None,
        resumed: 0,
        passed: passed.is_some(),
    };
    // A session on every stage (GLY-190, #1308): its data listeners carry this request. Held
    // until this function returns, on every path.
    let (client, watch) = (answer.client()?.client(), answer.client()?.watch()?);
    let left = || watch.check().is_err() || ended(current);
    let mut taken = match sessions.take(client, WAIT_LIMIT, left) {
        Ok(taken) => taken,
        Err(NoSession::Gone) if ended(current) => {
            answer.stopped();
            return Err(Error::Capacity);
        }
        // (no one to answer)
        Err(NoSession::Gone) => return Err(Error::Transport),
        Err(why) => {
            answer.no_session(why);
            return Err(Error::Busy);
        }
    };
    drop(watch);
    // #1297: no stage is reached, and no token made, until every stage's current sample says the
    // plan this route was approved with (a stage that loads, or restarts, with another plan is
    // not scheduled). The usual answer of a cluster that is not ready.
    if !serves_plan(reader, route, epoch.number) {
        if ended(current) {
            answer.stopped();
        } else if answer.asked.tokens().is_some() {
            answer.refuse(&waits(reader, route, epoch.number));
        } else if let Some(response) = answer.response.take() {
            let _ = response.fail(&not_ready(request_id));
        }
        return Err(Error::Capacity);
    }
    // (#582: one that another coordinator began goes on after what its client has)
    if let Some(begun) = passed.flatten() {
        log_line(&format!("PIPELINE_TAKES_OVER tokens={}", begun.made.len()));
        (answer.id, answer.created) = (Some(begun.id), begun.created);
        (answer.prompt, answer.made) = (begun.prompt, begun.made);
        if let Some(finish) = answer.whole(route) {
            return answer.finish(finish, answer.made.len() as u32);
        }
    }
    let mut until = None;
    // (the most tokens a run that ended inside the prompt had read)
    let mut furthest = 0;
    loop {
        let (mut started, begun, had) = (false, Instant::now(), answer.made.len());
        // (a step's drafts are a pass of their own on every stage: only for a request by itself)
        let alone = sessions.usage().0 == 1;
        let result = relay_pipeline(
            reader,
            &serving,
            (&mut taken, alone),
            (epoch, board),
            &mut answer,
            &mut started,
        );
        let error = match result {
            Ok(Run::Done) => return Ok(()),
            // (#200: its lease ended before its answer: another run goes on after its tokens, for
            // as long as each run makes some, or reads the prompt further than any before)
            Ok(Run::Paused { held }) if answer.made.len() > had || held > furthest => {
                log_line(&format!(
                    "PIPELINE_GOES_ON tokens={} held={held}",
                    answer.made.len()
                ));
                furthest = held;
                continue;
            }
            Ok(Run::Paused { .. }) => Error::Expired,
            Err(error) => error,
        };
        let (made, left) = ((answer.made.len() - had) as u32, answer.left());
        answer
            .trace
            .ends(had as u32, made, !left && !ended(current), Vec::new());
        if ended(current) {
            answer.stopped();
            return Err(error);
        }
        let goes_on = answer.goes_on(error, begun.elapsed(), started, &serving.route);
        if !goes_on {
            answer.fail(error);
        }
        if !goes_on {
            return Err(error);
        }
        if started {
            thread::sleep(TEARDOWN);
            answer.resumed += 1;
            log_line(&format!(
                "PIPELINE_WAITS reason={error:?} tokens={}",
                answer.made.len()
            ));
        } else {
            // (a stage just lost still has its standing for some seconds)
            thread::sleep(Duration::from_secs(1));
        }
        if let Some(finish) = answer.whole(&serving.route) {
            return answer.finish(finish, answer.made.len() as u32);
        }
        let until = *until.get_or_insert_with(|| {
            Instant::now() + Duration::from_secs(serving.route.resume_seconds.into())
        });
        let Some(next) = answer.cluster(reader, current, until) else {
            answer.fail(error);
            return Err(error);
        };
        (serving, epoch) = next;
        // (a plan of fewer sessions, made where a machine was lost: this one's is not among them)
        if taken.slot >= sessions.count() {
            drop(taken);
            let gone = || answer.client().and_then(|c| c.watch()?.check()).is_err();
            taken = match sessions.take(client, WAIT_LIMIT, gone) {
                Ok(taken) => taken,
                Err(_) => {
                    answer.fail(error);
                    return Err(error);
                }
            };
        }
    }
}
/// What this coordinator serves now, and why nothing where it does not; None: it was started
/// without what a machine that answers the cluster's API is held to.
pub(crate) fn serves(reader: &EnrollmentReader, serving: &Serving) -> Option<Served> {
    let route = &serving.route;
    let ready = reader.registry_epoch().ok().is_some_and(|epoch| {
        serves_plan(reader, route, epoch.number) && all_serve(reader, route, epoch.number)
    });
    let waits = (!ready).then(|| match reader.registry_epoch() {
        Ok(epoch) => waits(reader, route, epoch.number),
        Err(_) => loads("its coordinator starts"),
    });
    crate::api::coordinator::served(route, waits)
}
/// As `serves`, of the plan served now.
pub(crate) fn serves_now(reader: &EnrollmentReader, current: &Current) -> Option<Served> {
    serves(reader, &serving(current))
}
/// Why a cluster whose stages do not all serve its plan is not ready.
fn waits(reader: &EnrollmentReader, route: &PipelineRoute, epoch: Decimal) -> Fault {
    let stages = route.plan.stages.len();
    let ready = (0..stages).filter(|&i| stage_serves(reader, route, i, epoch));
    loads(&format!(
        "{} of the {stages} parts of the model are loaded",
        ready.count()
    ))
}
fn loads(words: &str) -> Fault {
    Fault::new(Why::NotReady, words).after(5)
}
/// How a run of a request over the stages ended.
enum Run {
    /// The whole answer is with the client.
    Done,
    /// Its lease's time ended first: the answer goes on in another run (`pause_before`), from
    /// the `held` tokens every stage's session holds.
    Paused { held: u64 },
}
fn binding(route: &PipelineRoute, epoch: AuthorityEpoch) -> GenerationBinding {
    GenerationBinding {
        version: Version,
        epoch,
        model: route.plan.manifest_digest.clone(),
        profile: route.plan.execution_profile.clone(),
    }
}

/// Whether the registry would schedule every stage of `route` now, each with a current sample
/// that says the words the route expects of it (`PipelineRoute::stage_profiles`, #1297). Those
/// words are each stage's own: an honest stage launched with another plan, or an older one that
/// sends none, is held out; a stage that says what it does not run is not.
fn serves_plan(reader: &EnrollmentReader, route: &PipelineRoute, epoch: Decimal) -> bool {
    route.stage_profiles.is_empty()
        || route
            .plan
            .stages
            .iter()
            .zip(&route.stage_profiles)
            .all(|(stage, words)| {
                reader
                    .stage_says(stage.node_id, epoch, words)
                    .unwrap_or(false)
            })
}
/// Whether the registry would schedule every stage of `route` now, each saying the words the
/// route expects of it, or that it is ready at all where the route expects none.
fn all_serve(reader: &EnrollmentReader, route: &PipelineRoute, epoch: Decimal) -> bool {
    (0..route.plan.stages.len()).all(|i| stage_serves(reader, route, i, epoch))
}
pub(crate) fn stage_serves(
    reader: &EnrollmentReader,
    route: &PipelineRoute,
    i: usize,
    epoch: Decimal,
) -> bool {
    let words = route.stage_profiles.get(i).map_or(&[][..], Vec::as_slice);
    reader
        .stage_says(route.plan.stages[i].node_id, epoch, words)
        .unwrap_or(false)
}
/// Whether a stage of `route` stops being scheduled within `wait`: the registry no longer holds
/// a current sample of it that says the words the route expects of it (`serves_plan`), or that
/// says it is ready at all where the route expects none. Looked at every 20 ms.
fn stops_serving(
    reader: &EnrollmentReader,
    route: &PipelineRoute,
    epoch: Decimal,
    wait: Duration,
) -> bool {
    let until = Instant::now() + wait;
    loop {
        if !all_serve(reader, route, epoch) {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        thread::sleep(Duration::from_millis(20));
    }
}
/// A request whose model was stopped while it ran or waited.
fn stopped(request_id: RequestId) -> starlings_protocol::WireError {
    starlings_protocol::WireError {
        error: starlings_protocol::ErrorDetail {
            code: starlings_protocol::ErrorDetailCode::CapacityUnavailable,
            message: "The model was stopped on this cluster".into(),
            request_id,
            retryable: false,
        },
    }
}
/// A request that came before every stage serves the cluster's plan: refused, nothing run.
fn not_ready(request_id: RequestId) -> starlings_protocol::WireError {
    starlings_protocol::WireError {
        error: starlings_protocol::ErrorDetail {
            code: starlings_protocol::ErrorDetailCode::CapacityUnavailable,
            message: "Not ready: a stage of the cluster does not serve its plan yet".into(),
            request_id,
            retryable: true,
        },
    }
}

/// Cancels every stage connection when the request ends, on every path.
struct Watches(Vec<starlings_security::GenerationWatch>);
impl Watches {
    fn cancel(&self) {
        for watch in &self.0 {
            watch.cancel();
        }
    }
}
impl Drop for Watches {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Stage `of`'s reply that it may take up to `wait` for, saying `Pending` meanwhile, for as long as
/// the client is there. The other stages, which wait for their next command, hear it each time.
fn awaited(
    streams: &mut [GenerationStream],
    of: usize,
    client: &starlings_security::ClientStream,
    wait: Duration,
) -> Result<Reply> {
    let (asked, watch) = (Instant::now(), client.watch()?);
    loop {
        match streams[of].receive_record()? {
            Reply::Pending if asked.elapsed() < wait => watch.check()?,
            Reply::Pending => return Err(Error::Expired),
            reply => return Ok(reply),
        }
        for (i, other) in streams.iter_mut().enumerate() {
            if i != of {
                other.send_record(&Command::Wait)?;
            }
        }
    }
}

/// The stages end what they hold of the scopes that are over (`Sessions::over`). Asked every
/// second: one that cannot be reached now is told the next time.
pub fn forget(reader: &EnrollmentReader, current: &Current, sessions: &Sessions) {
    let over = sessions.over(|credential| reader.holds(credential).unwrap_or(true));
    let (serving, Ok(epoch)) = (serving(current), reader.registry_epoch()) else {
        return;
    };
    if over.is_empty() {
        return;
    }
    let route = &serving.route;
    let tell = |i: usize| -> Result<()> {
        let socket = TcpStream::connect_timeout(&route.stages[i].endpoint, Duration::from_secs(2))?;
        let node = route.plan.stages[i].node_id;
        let mut stream = reader.connect_generation(socket, node, binding(route, epoch))?;
        stream.send_record(&Command::Forget {
            scopes: over.clone(),
        })?;
        let asked = Instant::now();
        loop {
            match stream.receive_record()? {
                Reply::Pending if asked.elapsed() < CLAIM_WAIT => {}
                Reply::Forgotten => return Ok(()),
                _ => return Err(Error::Invalid),
            }
        }
    };
    let told = (0..route.stages.len()).filter(|&i| tell(i).is_ok()).count();
    if told == route.stages.len() {
        sessions.ended(&over);
        log_line(&format!("PIPELINE_FORGOT scopes={}", over.len()));
    }
}

/// The daemon tests' barrier: whether the coordinator is lost to the stages right after it said
/// `Start` for a run that goes on from kept sessions, before any grant of that run. As often as
/// the file that STARLINGS_TEST_LOST_AT_THE_GRANTS names says.
#[cfg(feature = "test-backend")]
fn lost_at_the_grants() -> bool {
    let Some(file) = std::env::var_os("STARLINGS_TEST_LOST_AT_THE_GRANTS") else {
        return false;
    };
    let left = std::fs::read_to_string(&file).ok();
    let left: u32 = left.and_then(|n| n.trim().parse().ok()).unwrap_or(0);
    left > 0 && std::fs::write(&file, (left - 1).to_string()).is_ok()
}

/// One run of a request over the stages: its whole answer, or what is left of it after the tokens
/// made before a stage was lost (#200). A first run that ends before any text has answered the
/// client; any other error is the caller's to answer.
fn relay_pipeline(
    reader: &EnrollmentReader,
    serving: &Serving,
    (taken, alone): (&mut Taken<'_>, bool),
    (epoch, board): (AuthorityEpoch, &crate::api::view::Board),
    answer: &mut Answer,
    started: &mut bool,
) -> Result<Run> {
    let route = &serving.route;
    let names = &taken.sessions.names;
    let binding = binding(route, epoch);
    let before = answer.made.len() as u32;
    let left = answer.output - before;
    let begun = Instant::now();
    let mut watches = Watches(Vec::new());
    // (#1316: whether every stage took its connection, and whether the registry held a stage
    // out when its grants were to be made)
    let (mut connected, mut held_out) = (false, false);
    let setup = (|| -> Result<_> {
        let (asked, client) = (&answer.asked, answer.client()?);
        let credential = client.credential();
        let scope = names.scope(&credential, asked.salt());
        let mut connect = |i: usize| -> Result<GenerationStream> {
            let socket = at(
                "connect",
                TcpStream::connect_timeout(&route.stages[i].endpoint, Duration::from_secs(2))
                    .map_err(Error::from),
            )?;
            let stream = at(
                "generation",
                reader.connect_generation(socket, route.plan.stages[i].node_id, binding.clone()),
            )?;
            watches.0.push(stream.watch());
            Ok(stream)
        };
        // Every stage first: one that has not unwound the request that had this slot before says
        // when it has.
        let mut streams: Vec<GenerationStream> = Vec::new();
        for i in 0..route.stages.len() {
            let mut stream = connect(i)?;
            stream.send_record(&Command::Claim {
                slot: taken.slot as u32,
                client: client.client(),
                scope: scope.clone(),
            })?;
            for claimed in &mut streams {
                claimed.send_record(&Command::Wait)?;
            }
            streams.push(stream);
        }
        connected = true;
        for of in 0..streams.len() {
            let claimed = awaited(&mut streams, of, client, CLAIM_WAIT + GRACE)?;
            if !matches!(claimed, Reply::Claimed) {
                return Err(Error::Invalid);
            }
        }
        // Drafts are for greedy requests; only they send the prompt's IDs on (GLY-360).
        let drafting = route.draft_tokens > 0 && asked.temperature() == 0.0 && alone;
        // (the salt is the scope's, which the stage has: nothing there reads it)
        let counts = asked.without_salt();
        let named = starlings_protocol::content_hash(&counts)?;
        streams[0].send_record(&Command::Count {
            request: counts,
            ids: drafting,
            made: answer.made.clone().into(),
        })?;
        let counted = awaited(&mut streams, 0, client, COUNT_WAIT)?;
        let (prompt, ids, found, marked) = match counted {
            Reply::Counted {
                request,
                tokens,
                ids,
                found,
                marked,
            } if request == named
                && tokens > before
                && ids.len() == if drafting { tokens as usize } else { 0 }
                && found.is_none_or(|f| (1..tokens).contains(&f.tokens)) =>
            {
                (tokens, ids, found, marked)
            }
            Reply::Rejected => return Err(Error::Capacity),
            _ => return Err(Error::Invalid),
        };
        // The conversation's own slot in place of the one taken, where it is free.
        let found =
            found.filter(|f| f.slot as usize == taken.slot || taken.exchange(f.slot as usize));
        let slot = taken.slot;
        taken.leaves(Left { credential, scope });
        for stream in &mut streams {
            stream.send_record(&Command::Go {
                slot: slot as u32,
                found,
            })?;
        }
        // It begins where every stage can go on from, all at one token, or anew.
        let mut goes = Vec::new();
        for of in 0..streams.len() {
            let wait = CLAIM_WAIT + COUNT_WAIT;
            let Reply::Goes { tokens } = awaited(&mut streams, of, client, wait)? else {
                return Err(Error::Invalid);
            };
            goes.push(tokens);
        }
        taken.taken_up();
        for stream in &mut streams {
            stream.send_record(&Command::Records)?;
        }
        let start = goes[0];
        let start = if goes.iter().all(|&t| t == start) {
            start
        } else {
            0
        };
        if start > found.map_or(0, |f| f.tokens) {
            return Err(Error::Invalid);
        }
        let counts = (prompt - start, left);
        let (plan, leases, sessions) = records(route, epoch, client, asked, counts)?;
        // (when each stage took the last of its records: between the question and its answer)
        let (mut issuers, mut takes) = (Vec::new(), Vec::new());
        for (((stream, lease), session), counter) in streams
            .iter_mut()
            .zip(&leases)
            .zip(sessions)
            .zip(&serving.sequences)
        {
            let issuer = at(
                "issuer",
                reader.stage_issuer_for(client, plan.clone(), lease.clone()),
            )
            .inspect_err(|e| held_out = *e == Error::Expired)?;
            at("assign", issuer.assign(stream))?;
            let mut take = [begun; 2];
            for operation in [
                Operation::Prepare {
                    plan: Box::new(plan.clone()),
                    lease: Box::new(lease.clone()),
                },
                Operation::Commit {
                    lease_id: lease.lease_id,
                },
                Operation::Begin {
                    session: Box::new(session),
                },
            ] {
                // The stage's runtime takes control requests in increasing sequence, from every
                // request in flight (GLY-190): number and apply them one at a time per stage.
                let mut sequence = counter.lock().map_err(|_| Error::Invalid)?;
                *sequence += 1;
                let request = ControlRequest::new(id()?, epoch.number.0, *sequence, operation)?;
                let expected = request.request_id;
                take[0] = Instant::now();
                at(
                    "apply",
                    stream.send_record(&Command::Apply {
                        request: Box::new(request),
                    }),
                )?;
                if !matches!(at("applied", stream.receive_record())?, Reply::Applied { request } if request == expected)
                {
                    return Err(Error::Invalid);
                }
                take[1] = Instant::now();
                drop(sequence);
            }
            issuers.push(issuer);
            takes.push(take);
        }
        // (#1297: and again before any stage starts: a stage may have restarted since)
        if !serves_plan(reader, route, epoch.number) {
            return Err(Error::Capacity);
        }
        let begin = Command::Start {
            leases: leases.iter().map(|l| l.lease_id).collect(),
            data: route
                .stages
                .iter()
                .map(|s| {
                    std::iter::once(&s.data)
                        .chain(&s.more_data)
                        .nth(slot)
                        .copied()
                })
                .collect::<Option<_>>()
                .ok_or(Error::Invalid)?,
            chunk: route.chunk_tokens,
            stop: asked.ends(route).to_vec(),
            drafts: if drafting { route.draft_tokens } else { 0 },
            prompt: ids,
            made: before,
            start,
            // (where a stage had nothing to go on from, the session is new, with no copy in it)
            mark: marked.map_or(0, |marked| {
                let marked = if start > 0 { marked } else { 0 };
                copy_after(prompt - before, start, marked, route.chunk_tokens)
            }),
        };
        *started = true;
        for stream in &mut streams {
            stream.send_record(&begin)?;
        }
        #[cfg(feature = "test-backend")]
        if start > 0 && lost_at_the_grants() {
            return Err(Error::Transport);
        }
        // Each stage renews both route grants right away.
        for (stream, issuer) in streams.iter_mut().zip(&issuers) {
            issuer.respond(stream)?;
            issuer.respond(stream)?;
        }
        Ok((streams, issuers, (prompt, start), plan, takes))
    })();
    let slot = taken.slot;
    let (mut streams, issuers, (prompt, start), plan, takes) = match setup {
        Ok(setup) => setup,
        Err(error) if before > 0 => return Err(error),
        // #1316: a stage that did not take the connection (one loading its engine again closes
        // it at once): nothing was asked of any engine but the count, no lease was given, and
        // the answer is the cluster's usual "not ready", which the client may try again.
        // The same where the registry held a stage out as its grants were made (its sample
        // says it does not serve: it loads its engine again).
        Err(Error::Transport | Error::Expired) if !connected || held_out => {
            return Err(answer.not_ready());
        }
        // #1316: a stage that took the connection and then dropped it before any stage started
        // (its engine had stopped, as one killed while the stage was idle: the stage learns it
        // only at the request's first engine call, and on a GPU the killed process lingers for
        // seconds after its pipes close). Nothing was generated; where that stage's next sample
        // says it no longer serves (it loads its engine again), the answer is the same "not
        // ready" as for the requests after it.
        Err(Error::Transport | Error::Expired)
            if !*started && stops_serving(reader, route, epoch.number, STOP_HEARD) =>
        {
            return Err(answer.not_ready());
        }
        Err(error) => return Err(error),
    };
    // The stages end the request with their leases; this side gives up a little later.
    let deadline = Instant::now() + Duration::from_millis(route.lifetime_ms.into()) + GRACE;
    let setup_ms = begun.elapsed().as_secs_f64() * 1e3;
    answer.trace.begins(begun);
    let watch = answer.client()?.watch()?;
    let mut tail_watches = Vec::new();
    for _ in 1..streams.len() {
        tail_watches.push(answer.client()?.watch()?);
    }
    answer.prompt = prompt - before;
    answer.cached.get_or_insert(start);
    answer
        .id
        .get_or_insert_with(|| format!("chatcmpl-{}", plan.plan_id));
    let started = Instant::now();
    // stage 0 here; every later stage polled on a thread of its own
    let (first, rest) = streams.split_first_mut().ok_or(Error::Invalid)?;
    let (first_issuer, rest_issuers) = issuers.split_first().ok_or(Error::Invalid)?;
    let relayed = thread::scope(|threads| {
        let watches = &watches;
        let tails: Vec<_> = rest
            .iter_mut()
            .zip(rest_issuers)
            .zip(&tail_watches)
            .map(|((stream, issuer), watch)| {
                threads.spawn(move || {
                    let report = poll(stream, issuer, watch, deadline, |_, _| Err(Error::Invalid));
                    if report.is_err() {
                        watches.cancel();
                    }
                    report
                })
            })
            .collect();
        let head = poll(first, first_issuer, &watch, deadline, |text, ids| {
            answer.text(&text, &ids)
        });
        if head.is_err() {
            watches.cancel();
        }
        let mut reports = Vec::new();
        for tail in tails {
            reports.push(tail.join().map_err(|_| Error::Transport)?);
        }
        // (#1316: where stage 0 gave up waiting because a later stage's connection was lost,
        // the loss is the request's error: the stage that stopped is the one to look at)
        if head.is_err() && reports.iter().any(|r| matches!(r, Err(Error::Transport))) {
            return Err(Error::Transport);
        }
        let head = head?;
        let mut middles = Vec::new();
        for report in reports {
            middles.push(report?);
        }
        let tail = middles.pop().ok_or(Error::Invalid)?;
        // Usage and the finish reason come from stage 0; the last stage must agree with it, and
        // a middle stage saw the prompt and no tokens.
        // (a run that paused inside its prompt has no token, and as much of the prompt on every
        // stage)
        let paused = head.tokens == 0
            && (u64::from(start) + 1..u64::from(prompt)).contains(&head.ended_tokens)
            && (middles.iter().chain([&tail])).all(|s| s.ended_tokens == head.ended_tokens);
        if !head.first
            || !tail.last
            || middles
                .iter()
                .chain([&head, &tail])
                .any(|s| s.start != start)
            || middles.iter().any(|m| {
                m.first || m.last || m.prompt_tokens != prompt || m.tokens != 0 || m.drafted != 0
            })
            || head.tokens != tail.tokens
            || head.stopped != tail.stopped
            || head.tokens_sha256 != tail.tokens_sha256
            || head.tokens == 0 && !paused
            || head.tokens > left
            || head.prompt_tokens != prompt
            || tail.prompt_tokens != prompt
        {
            return Err(Error::Invalid);
        }
        Ok((head, middles, tail))
    });
    let (head, middles, tail) = match relayed {
        Ok(reports) => reports,
        // #1316: no text was sent, and a stage dropped the request because its engine had
        // stopped (one killed while the stage was idle, which the stage learns only at its
        // first engine call): where that stage's next sample says it no longer serves (it loads
        // its engine again), the answer is the same "not ready", to be sent again, as for the
        // requests after it.
        Err(Error::Transport)
            if answer.made.is_empty() && stops_serving(reader, route, epoch.number, STOP_HEARD) =>
        {
            return Err(answer.not_ready());
        }
        Err(error) => return Err(error),
    };
    let paused = !head.stopped && head.tokens < left;
    let finish = match (paused, head.stopped) {
        (true, _) => "paused",
        (_, true) => "stop",
        _ => "length",
    };
    let reports = std::iter::once(&head)
        .chain(&middles)
        .chain(std::iter::once(&tail))
        .collect::<Vec<_>>();
    let nodes: Vec<_> = plan.stages.iter().map(|s| s.node_id).collect();
    let machines = crate::trace::live::machines(board, &nodes);
    let traced = reports
        .iter()
        .zip(nodes.into_iter().zip(machines))
        .zip(takes)
        .map(|((report, (node, machine)), [asked, told])| {
            let off = (told - asked) / 2;
            crate::trace::Stage {
                node,
                machine,
                layers: report.layers,
                from_ms: answer.trace.at(asked + off),
                off_ms: off.as_secs_f64() * 1e3,
                prompt_steps: report.prefill_steps,
                steps: report.steps.clone(),
            }
        })
        .collect();
    answer.trace.ends(before, head.tokens, false, traced);
    let mut stages = serde_json::json!(reports);
    for stage in stages.as_array_mut().into_iter().flatten() {
        if let Some(stage) = stage.as_object_mut() {
            // (the trace has them)
            stage.remove("steps");
            // Token digests would confirm a guessed prompt or answer: only test builds log them.
            if !cfg!(feature = "test-backend") {
                stage.remove("prompt_sha256");
                stage.remove("tokens_sha256");
            }
        }
    }
    // Kept before the answer's last chunk goes out, so the web UI finds it with that chunk.
    let report = serde_json::json!({"id": answer.id,
        "at": (time::OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000) as i64,
        "plan": plan.plan_digest, "ms": started.elapsed().as_secs_f64() * 1e3,
        "setup_ms": setup_ms, "first_text_ms": answer.first_text, "prompt_tokens": prompt,
        "resumed": answer.resumed, "tokens_before": before, "finish": finish, "session": slot,
        "kept_tokens": start,
        "stages": stages});
    remember(report.clone());
    if !paused {
        answer.finish(finish, before + head.tokens)?;
    }
    log_line(&format!("PIPELINE_REPORT {report}"));
    // Both stages close their connections once their sessions have ended and their owners
    // are gone; hold the slot until then.
    for stream in &mut streams {
        let _ = stream.receive_record::<Reply>();
    }
    log_line(&format!(
        "PIPELINE_CLOSED {}",
        serde_json::json!({"plan": plan.plan_digest, "ms": begun.elapsed().as_secs_f64() * 1e3})
    ));
    Ok(match paused {
        true => Run::Paused {
            held: head.ended_tokens,
        },
        false => Run::Done,
    })
}

/// One line of the log (this process's standard output), whole, in one write: `writeln!` of a
/// formatted line writes its pieces one by one, and one longer than the output's buffer (a
/// report is, at about 1 KB and more) reached the file in parts, so a reader saw half a line
/// (#1371).
fn log_line(line: &str) {
    use std::io::Write;
    let mut whole = String::with_capacity(line.len() + 1);
    whole.push_str(line);
    whole.push('\n');
    let _ = std::io::stdout().lock().write_all(whole.as_bytes());
}

/// The last REPORTS_KEPT request reports, oldest first, for the web UI (one pipeline per
/// coordinator process).
pub static REPORTS: std::sync::Mutex<std::collections::VecDeque<serde_json::Value>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const REPORTS_KEPT: usize = 50;
fn remember(report: serde_json::Value) {
    if let Ok(mut reports) = REPORTS.lock() {
        if reports.len() == REPORTS_KEPT {
            reports.pop_front();
        }
        reports.push_back(report);
    }
}

fn poll(
    stream: &mut GenerationStream,
    issuer: &StageIssuer,
    client: &ClientWatch,
    deadline: Instant,
    mut text: impl FnMut(String, Vec<u32>) -> Result<()>,
) -> Result<Report> {
    loop {
        if Instant::now() >= deadline {
            return at("deadline", Err(Error::Expired));
        }
        at("client", client.check())?;
        at("poll", stream.send_record(&Command::Poll))?;
        match at("reply", stream.receive_record())? {
            Reply::Pending => {}
            Reply::Renew => {
                at("respond", issuer.respond(stream))?;
                at("respond", issuer.respond(stream))?;
            }
            Reply::Text { text: t, ids }
                if !(t.is_empty() && ids.is_empty()) && t.len() <= 64 * 1024 =>
            {
                text(t, ids)?
            }
            Reply::Finished { report } => return Ok(*report),
            _ => return Err(Error::Invalid),
        }
    }
}

/// One request's plan, leases and sessions. The plan keeps the approved stages and gets this
/// coordinator's epoch, a new ID and the lease lifetime.
fn records(
    route: &PipelineRoute,
    epoch: AuthorityEpoch,
    client: &starlings_security::ClientStream,
    asked: &Asked,
    (prompt, output): (u32, u32),
) -> Result<(PlacementPlan, Vec<Lease>, Vec<Session>)> {
    let format = time::format_description::well_known::Rfc3339;
    let now = time::OffsetDateTime::now_utc();
    let mut plan = route.plan.clone();
    plan.authority_epoch = epoch.number;
    plan.plan_id = id()?;
    plan.created_at = now.format(&format).map_err(|_| Error::Invalid)?;
    plan.expires_at = (now + time::Duration::milliseconds(route.lifetime_ms.into()))
        .format(&format)
        .map_err(|_| Error::Invalid)?;
    plan.plan_digest =
        starlings_protocol::canonical_digest(&serde_json::to_value(&plan)?, "plan_digest")?;
    // (a run ends with its lease, 60 s: an answer that takes longer goes on in another, #200)
    let (session_id, generation_id) = (id()?, id()?);
    let mut leases = Vec::new();
    let mut sessions = Vec::new();
    for stage in &plan.stages {
        let lease = Lease {
            kind: "Lease".into(),
            protocol_version: Version,
            lease_id: id()?,
            cluster_id: plan.cluster_id,
            plan_digest: plan.plan_digest.clone(),
            authority_epoch: plan.authority_epoch,
            owner_node_id: stage.node_id,
            issued_at: plan.created_at.clone(),
            lifetime_ms: bounded(route.lifetime_ms)?,
            max_sessions: plan.max_sessions,
            // #1308: what is this request's own on the stage, its scratch: the stage holds the
            // rest once, for every session (`Worker::place`)
            reserved_bytes: stage.scratch_budget_bytes,
        };
        sessions.push(Session {
            kind: "Session".into(),
            protocol_version: Version,
            session_id,
            generation_id,
            client_id: client
                .client()
                .to_string()
                .parse()
                .map_err(|_| Error::Invalid)?,
            lease_id: lease.lease_id,
            plan_digest: plan.plan_digest.clone(),
            authority_epoch: plan.authority_epoch,
            prompt_token_count: bounded(prompt)?,
            max_output_tokens: bounded(output)?,
            context_limit: plan.context_limit,
            sampling: asked.sampling()?,
            state: SessionState::Queued,
        });
        leases.push(lease);
    }
    Ok((plan, leases, sessions))
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A step's bytes, for a pass without a daemon.
    #[cfg(unix)]
    struct Bytes(Vec<u8>);
    #[cfg(unix)]
    impl Came for Bytes {
        fn bytes(&self) -> &[u8] {
            &self.0
        }
        fn stands(&self) -> Result<()> {
            Ok(())
        }
    }
    /// Three requests' rows in one pass, the middle one's a byte short: the other two have their
    /// tokens, and only that one ends. (An engine whose replies are written beforehand: a last
    /// stage of three sessions, each past its prompt.)
    #[cfg(unix)]
    #[test]
    fn a_row_whose_bytes_do_not_fit_ends_its_own_request_alone() {
        use serde_json::{Value, json};
        use starlings_adapters::partial::{Dimension, OutputTokens, TensorPattern, glyd::Approval};
        use std::{io::Write as _, os::fd::OwnedFd};
        let mut boundary = BoundaryContract::decode(
            include_bytes!("../../../examples/partial-boundary.json"),
            FixtureMode::Simulation,
        )
        .unwrap();
        for patterns in [&mut boundary.inputs, &mut boundary.outputs] {
            patterns[0].role = TensorHeaderTensorRole::Residual;
            patterns[1].role = TensorHeaderTensorRole::Hidden;
            for p in patterns {
                p.shape = vec![Dimension::Tokens, Dimension::Fixed(bounded(2).unwrap())];
            }
        }
        boundary.outputs = vec![TensorPattern {
            role: TensorHeaderTensorRole::TokenIds,
            dtype: TensorHeaderDtype::U32,
            shape: vec![Dimension::Tokens],
        }];
        boundary.output_tokens = OutputTokens::SampledOne;
        let workload = &mut boundary.key.workload;
        workload.sessions = bounded(3).unwrap();
        let context = workload.context_tokens.get();
        let about = json!({"protocol": "glyd-range/1", "incarnation": "6649fc7bbb44e0f9",
            "pid": 123, "build": {"version": "synthetic"}, "model": {"vocab": 16, "hidden": 2},
            "stage": {"first": false, "last": true}, "boundary": {"dtype": "bf16",
            "bytes_per_row": 8, "tensors": [{"name": "residual", "shape": ["rows", 2]},
            {"name": "mlp_out", "shape": ["rows", 2]}], "tokens": false},
            "state": {"reset": "synthetic"}, "ops": ["describe", "prepare", "commit",
            "begin_session", "run_chunk", "status", "cancel", "end_session", "unload"],
            "device": 0, "limits": {"sessions": 3, "context_tokens": context,
            "chunk_tokens": workload.prefill_chunk_tokens.get(), "max_head_bytes": 1 << 20,
            "max_body_bytes": 1 << 26}});
        let mut replies = vec![
            about.clone(),
            json!({"instance": "i", "weights_bytes": 100, "kv_bytes": 21, "state_bytes": 30,
                "scratch_bytes": 40, "engine_bytes": 191, "peak_bytes": 200}),
            json!({"committed": true, "ready": true}),
        ];
        replies.extend((0..3).map(|i| {
            json!({"session": format!("s{i}"), "context_tokens": context, "tokens": 0,
                "kv_bytes": 7, "state_bytes": 10})
        }));
        let prompt = json!({"rows": 2, "position_end": 2, "token": 5, "logit": 0.5});
        replies.extend(std::iter::repeat_n(prompt, 3));
        let token = |t: u32| json!({"ok": true, "position_end": 3, "token": t, "logit": 0.5});
        replies.push(json!({"rows": [token(6), token(7)], "passes": 1}));
        let ((from, mut engine), (_requests, to)) =
            (std::io::pipe().unwrap(), std::io::pipe().unwrap());
        for (i, mut reply) in replies.into_iter().enumerate() {
            (reply["id"], reply["ok"]) = (format!("c{}", i + 1).into(), true.into());
            let head = serde_json::to_vec(&reply).unwrap();
            engine
                .write_all(&(head.len() as u32).to_le_bytes())
                .unwrap();
            engine.write_all(&[0; 4]).unwrap();
            engine.write_all(&head).unwrap();
        }
        let mut worker: EngineWorker = glyd::Worker::new(
            OwnedFd::from(from).into(),
            OwnedFd::from(to).into(),
            Approval {
                descriptor: glyd::descriptor_digest(&about).unwrap(),
                engine_bytes_limit: 1000,
                payload_bytes_limit: 1024,
                first: false,
                last: true,
                vocabulary: 16,
                boundary: boundary.clone(),
            },
            FixtureMode::Simulation,
        )
        .unwrap();
        worker.describe().unwrap();
        worker.receive().unwrap();
        worker.prepare().unwrap();
        worker.receive().unwrap();
        worker.commit().unwrap();
        worker.receive().unwrap();
        let header: Value =
            serde_json::from_slice(include_bytes!("../../../examples/tensor-header.json")).unwrap();
        let call = |i: u32, decode: bool| {
            let id = |n: u32| json!(format!("00000000-0000-4000-9000-{n:012x}"));
            let mut header = header.clone();
            (header["session_id"], header["generation_id"]) = (id(i), id(i));
            header["invocation_id"] = id(10 * (i + 1) + u32::from(decode));
            let header: TensorHeader = serde_json::from_value(header).unwrap();
            let mut scope = DataScope::from(&header);
            scope.sequence = Decimal(decode.into());
            let (start, rows) = if decode { (2, 1) } else { (0, 2) };
            RunChunk {
                version: Version,
                inputs: boundary.layouts(rows, 1024).unwrap().0,
                step: StepIdentity {
                    scope,
                    phase: match decode {
                        true => TensorHeaderPhase::Decode,
                        false => TensorHeaderPhase::Prefill,
                    },
                    position_start: bounded(start).unwrap(),
                    token_count: bounded(rows).unwrap(),
                },
            }
        };
        for i in 0..3 {
            let owner = call(i, false).step.scope;
            worker.begin_session(owner, 2, 2, None).unwrap();
            worker.receive().unwrap();
        }
        for i in 0..3 {
            let c = call(i, false);
            worker
                .run_chunk(
                    &format!("s{i}"),
                    &c,
                    &c.step,
                    &[[0; 8], [0; 8]],
                    true,
                    false,
                )
                .unwrap();
            worker.receive().unwrap();
        }
        let rows = (0..3).map(|i| {
            let row = Row {
                session: format!("s{i}"),
                call: call(i, true),
                chunk: Bytes(vec![0; if i == 1 { 7 } else { 8 }]),
                first: false,
                head: true,
                abort: Default::default(),
            };
            (u64::from(i), row)
        });
        let mut ran = Row::together(&mut worker, rows.collect());
        ran.sort_by_key(|(request, _)| *request);
        let ran: Vec<_> = (ran.into_iter())
            .map(|(_, ran)| match ran?.output {
                Some(Output::Token { token, .. }) => Ok(token),
                _ => panic!("a last stage gives tokens"),
            })
            .collect();
        assert_eq!(ran, [Ok(6), Err(Error::Invalid), Ok(7)]);
        assert!(!worker.is_ambiguous());
    }
    fn client(n: u64) -> starlings_protocol::NodeId {
        format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap()
    }
    /// #200: a later plan of fewer sessions: a request that holds one past them keeps it, no other
    /// is given it, and one of more sessions gives the new ones at once; the session given is the
    /// one that has been free the longest.
    #[test]
    fn a_later_plan_has_its_own_number_of_sessions() {
        let sessions = Sessions::new(3).unwrap();
        let take = || sessions.take(client(1), Duration::ZERO, || false);
        let (a, b, c) = (take().unwrap(), take().unwrap(), take().unwrap());
        assert_eq!((a.slot, b.slot, c.slot), (0, 1, 2));
        sessions.set(1);
        assert_eq!((sessions.count(), sessions.usage()), (1, (3, 0)));
        drop(c);
        drop(b);
        assert_eq!(take().err(), Some(NoSession::TimedOut));
        drop(a);
        let a = take().unwrap();
        assert_eq!(a.slot, 0);
        assert_eq!(take().err(), Some(NoSession::TimedOut));
        sessions.set(4);
        // (never used, then in the order they were given back)
        let slots: Vec<usize> = [take(), take(), take()]
            .iter()
            .map(|t| t.as_ref().unwrap().slot)
            .collect();
        assert_eq!(slots, [3, 2, 1]);
    }
    /// A request takes the session its conversation is kept in for the one it was given, which goes
    /// back as if it had not been taken; not one that another request keeps, nor one past the
    /// plan's; one that is on its way back is waited for.
    #[test]
    fn a_request_takes_its_conversations_session_for_the_one_it_was_given() {
        let sessions = Sessions::new(3).unwrap();
        let take = || sessions.take(client(1), Duration::ZERO, || false).unwrap();
        let (a, b, c) = (take(), take(), take());
        drop((b, c, a));
        // (free the longest: 1, then 2, then 0)
        let mut mine = take();
        assert_eq!(mine.slot, 1);
        assert!(mine.exchange(0));
        assert_eq!((mine.slot, sessions.usage()), (0, (1, 0)));
        let first = take();
        assert_eq!(first.slot, 1, "it went back to where it was in the line");
        let mut other = take();
        assert_eq!(other.slot, 2);
        assert!(!other.exchange(0), "another request has it");
        assert!(!other.exchange(3), "the plan has no such session");
        assert_eq!(other.slot, 2);
        thread::scope(|threads| {
            threads.spawn(|| {
                thread::sleep(Duration::from_millis(20));
                drop(mine);
            });
            assert!(other.exchange(0), "it came back while it was waited for");
        });
        drop((first, other));
        assert_eq!(sessions.usage(), (0, 0));
    }
    /// The kept session a prompt goes on from: the client's own and of the request's scope alone, the longest beginning in
    /// common, its last token always run again; another slot's conversation is not used up for a
    /// system prompt the two share.
    #[test]
    fn a_prompt_goes_on_from_the_longest_beginning_of_its_own_client() {
        let scope = |n: u64| starlings_protocol::byte_digest(&n.to_le_bytes());
        let kept = |n: u64, ids: &[u32], prompt: u32| Kept {
            client: client(n),
            scope: scope(n),
            epoch: 1,
            session: client(100 + n).to_string().parse().unwrap(),
            handle: String::new(),
            held: ids.len() as u32,
            ids: ids.to_vec(),
            prompt,
            mark: 0,
        };
        let slots: std::collections::BTreeMap<u32, Kept> = [
            (0, kept(1, &[1, 2, 3, 4, 5, 6, 7, 8], 6)),
            (1, kept(2, &[1, 2, 3, 4, 5, 6, 7, 8, 9], 6)),
            (2, kept(1, &[1, 2, 30, 31, 32, 33, 34, 35], 6)),
        ]
        .into();
        let found = |n: u64, slot: u32, prompt: &[u32]| {
            find(&slots, (client(n), &scope(n)), slot, prompt, false).map(|f| (f.slot, f.tokens))
        };
        let whole = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert_eq!(found(1, 2, &whole), Some((0, 8)));
        assert_eq!(found(2, 2, &whole), Some((1, 9)));
        assert_eq!(found(3, 0, &whole), None, "no other client's");
        // (another token of the same machine, or another salt: another scope, in any slot)
        for slot in 0..3 {
            let found = find(&slots, (client(1), &scope(2)), slot, &whole, false);
            assert_eq!(found, None);
        }
        // (all of it kept: the last token is run again)
        assert_eq!(found(1, 2, &whole[..8]), Some((0, 7)));
        // (an answer that the next turn does not repeat as it was)
        assert_eq!(found(1, 2, &[1, 2, 3, 4, 5, 6, 50]), Some((0, 6)));
        // (two tokens of six in common: only where the slot is the request's to use up)
        let other = [1, 2, 60, 61, 62, 63, 64];
        assert_eq!(found(1, 5, &other), None);
        assert_eq!(found(1, 2, &other), Some((2, 2)));
        assert_eq!(found(1, 0, &[9, 9]), None);
        assert_eq!(found(1, 0, &[1]), None);
    }
    /// A model with recurrent states goes on from a session's end, else from its mark, where the
    /// prompt has all the tokens up to there, and from nowhere between them.
    #[test]
    fn a_prompt_goes_on_from_the_end_or_the_mark_of_a_session_with_states() {
        let scope = starlings_protocol::byte_digest(b"scope");
        let found = |mark: u32, prompt: &[u32]| {
            let kept = Kept {
                client: client(1),
                scope: scope.clone(),
                epoch: 1,
                session: client(101).to_string().parse().unwrap(),
                handle: String::new(),
                // (a token more than the conversation's: a draft that failed went through)
                held: 9,
                ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
                prompt: 6,
                mark,
            };
            let slots = [(0, kept)].into();
            find(&slots, (client(1), &scope), 0, prompt, true).map(|f| f.tokens)
        };
        let end = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert_eq!((found(4, &end), found(0, &end)), (Some(8), Some(8)));
        // (a token short of the end, whether the prompt parts there or ends there)
        for inside in [&[1, 2, 3, 4, 5, 6, 7, 50, 51][..], &end[..8]] {
            assert_eq!((found(4, inside), found(0, inside)), (Some(4), None));
        }
        assert_eq!(found(4, &[1, 2, 3, 4, 50]), Some(4));
        assert_eq!(found(4, &[1, 2, 3, 50, 51]), None, "parts before the mark");
        assert_eq!(found(4, &end[..4]), None, "the prompt's last token is run");
    }
    /// The place of the copy: on a block, far enough before the prompt's end, and a chunk or more
    /// past the one there is; else none, and the one there is stays.
    #[test]
    fn the_states_are_copied_near_the_prompts_end_and_a_chunk_past_the_last_copy() {
        for (prompt, start, marked, place) in [
            (1000, 0, 0, 976),
            (1008, 0, 0, 992),
            (1009, 0, 0, 992),
            // (shorter than a chunk up to the place, and than the distance)
            (527, 0, 0, 0),
            (528, 0, 0, 512),
            (15, 0, 0, 0),
            // (gone on from the end of an answer, or back at the mark)
            (1500, 1100, 976, 0),
            (1504, 1100, 976, 1488),
            (1504, 976, 976, 1488),
            (1400, 976, 976, 0),
            // (it holds the place already: an answer that goes on, its prompt no longer)
            (1504, 1500, 976, 0),
            (1504, 1488, 976, 0),
        ] {
            let case = (prompt, start, marked);
            assert_eq!(copy_after(prompt, start, marked, 512), place, "{case:?}");
        }
    }
    /// A chunk ends at the mark on every stage, and every token of the prompt is still in one.
    #[test]
    fn a_chunk_of_the_prompt_ends_at_the_mark() {
        let chunks = |prompt: u32, start: u32, mark: u32| -> Vec<(u32, u32)> {
            let steps = Steps {
                prompt,
                start,
                mark,
                chunk: 32,
                context: 2048,
                ..three_stages()
            };
            assert!(steps.header(steps.prefill(), 1).is_err());
            let next = steps.undrafted(steps.prefill(), 1).unwrap();
            assert_eq!(steps.position(&next), prompt);
            (0..steps.prefill())
                .map(|k| {
                    let h = steps.undrafted(k, 1).unwrap();
                    // (a step's number goes on past the mark)
                    assert_eq!(h.sequence.0, k);
                    (steps.position(&h), h.token_count.get())
                })
                .collect()
        };
        assert_eq!(chunks(100, 0, 0), [(0, 32), (32, 32), (64, 32), (96, 4)]);
        let marked = [(0, 32), (32, 32), (64, 16), (80, 20)];
        assert_eq!(chunks(100, 0, 80), marked);
        assert_eq!(chunks(100, 50, 80), [(50, 30), (80, 20)]);
        assert_eq!(chunks(130, 60, 96), [(60, 32), (92, 4), (96, 32), (128, 2)]);
        assert_eq!(
            chunks(100, 0, 96),
            chunks(100, 0, 0),
            "a chunk's end already"
        );
    }
    /// What the stages are still to end: the scope of a credential that does not hold any more,
    /// and what was left in a session whose next request was lost before every stage had taken it
    /// up. Asked again until they have ended it; a credential that holds is left alone.
    #[test]
    fn the_scopes_that_are_over_are_told_until_every_stage_has_ended_them() {
        use starlings_security::{Credential, ScopeKey};
        let model = starlings_protocol::byte_digest(b"model");
        let credential = |n: u64| Credential::of(&n.to_string(), client(1), model.clone());
        let sessions = Sessions::new(2).unwrap();
        let left = |n: u64, salt| Left {
            credential: credential(n),
            scope: sessions.names.scope(&credential(n), salt),
        };
        // (a name for each credential and salt, another in another process)
        let names: std::collections::BTreeSet<String> = [None, Some("a"), Some("b")]
            .iter()
            .flat_map(|salt| [left(1, *salt), left(2, *salt)])
            .map(|l| l.scope.to_string())
            .collect();
        assert_eq!(names.len(), 6);
        assert_eq!(left(1, None).scope, left(1, None).scope);
        let other = ScopeKey::new().unwrap();
        assert_ne!(
            other.scope(&credential(1), None),
            sessions.names.scope(&credential(1), None)
        );
        let take = || sessions.take(client(1), Duration::ZERO, || false).unwrap();
        assert!(!sessions.keeps());
        let (mut a, mut b) = (take(), take());
        a.leaves(left(1, None));
        a.taken_up();
        b.leaves(left(2, None));
        b.taken_up();
        drop((a, b));
        assert!(sessions.keeps());
        assert!(sessions.over(|_| true).is_empty());
        let withdrawn = |c: &Credential| *c != credential(1);
        assert_eq!(sessions.over(withdrawn), [left(1, None).scope]);
        // (a stage was away: told again, and once all have ended it, no more)
        assert_eq!(sessions.over(|_| true), [left(1, None).scope]);
        sessions.ended(&[left(1, None).scope]);
        assert!(sessions.over(withdrawn).is_empty());
        // The next request in the second's session is lost before the stages have taken it up.
        let (free, mut next) = (take(), take());
        assert_eq!((free.slot, next.slot), (0, 1));
        next.leaves(left(1, Some("salt")));
        assert!(sessions.over(|_| true).is_empty(), "it may still get there");
        drop((free, next));
        assert_eq!(sessions.over(|_| true), [left(2, None).scope]);
        sessions.ended(&[left(2, None).scope]);
        assert!(sessions.keeps(), "the lost one's own may be there");
        let _ = sessions.over(|_| false);
        sessions.ended(&[left(1, Some("salt")).scope]);
        assert!(!sessions.keeps());
    }
    /// #1308: N+1 requests with N sessions: the last waits its turn and takes the first session
    /// given back; the waiting are served in order of arrival; one that leaves gives its place.
    #[test]
    fn a_request_past_the_sessions_waits_its_turn_in_order() {
        let sessions = Sessions::new(2).unwrap();
        let a = sessions.take(client(1), WAIT_LIMIT, || false).unwrap();
        let b = sessions.take(client(1), WAIT_LIMIT, || false).unwrap();
        assert_ne!(a.slot, b.slot);
        assert_eq!(sessions.usage(), (2, 0));
        let order = std::sync::Mutex::new(Vec::new());
        let leave = AtomicBool::new(false);
        thread::scope(|threads| {
            let (sessions, order, leave) = (&sessions, &order, &leave);
            let wait = |n: u64| {
                threads.spawn(move || {
                    let taken = sessions.take(client(n), WAIT_LIMIT, || false);
                    order.lock().unwrap().push(n);
                    taken.map(|t| t.slot)
                })
            };
            let c = wait(3);
            while sessions.usage().1 < 1 {
                thread::sleep(Duration::from_millis(5));
            }
            // (one that leaves the line before its turn)
            let d = threads.spawn(move || {
                sessions
                    .take(client(4), WAIT_LIMIT, || leave.load(Ordering::Acquire))
                    .map(|t| t.slot)
            });
            while sessions.usage().1 < 2 {
                thread::sleep(Duration::from_millis(5));
            }
            let e = wait(5);
            while sessions.usage().1 < 3 {
                thread::sleep(Duration::from_millis(5));
            }
            thread::sleep(Duration::from_millis(50));
            assert!(
                order.lock().unwrap().is_empty(),
                "none goes while all are taken"
            );
            leave.store(true, Ordering::Release);
            assert_eq!(d.join().unwrap(), Err(NoSession::Gone));
            let slot = b.slot;
            drop(b);
            assert_eq!(c.join().unwrap(), Ok(slot));
            drop(a);
            assert!(e.join().unwrap().is_ok());
            assert_eq!(*order.lock().unwrap(), [3, 5]);
        });
        // every session given back, nobody waiting
        assert_eq!(sessions.usage(), (0, 0));
    }
    /// #1308: the line is bounded, and so is one client's share of it and the wait; past each
    /// the request is refused at once (answered 503 with Retry-After).
    #[test]
    fn the_line_for_a_session_is_bounded() {
        let sessions = Sessions::new(1).unwrap();
        let held = sessions.take(client(1), WAIT_LIMIT, || false).unwrap();
        assert_eq!(
            sessions
                .take(client(1), Duration::from_millis(50), || false)
                .err(),
            Some(NoSession::TimedOut)
        );
        let go = AtomicBool::new(false);
        thread::scope(|threads| {
            let (sessions, go) = (&sessions, &go);
            let waiters: Vec<_> = (0..MAX_WAITING)
                .map(|i| {
                    // half from one client (its whole share), half from others
                    let who = if i < MAX_WAITING_PER_CLIENT {
                        2
                    } else {
                        10 + i as u64
                    };
                    let waiter = threads.spawn(move || {
                        sessions
                            .take(client(who), WAIT_LIMIT, || go.load(Ordering::Acquire))
                            .err()
                    });
                    while sessions.usage().1 <= i {
                        thread::sleep(Duration::from_millis(2));
                    }
                    waiter
                })
                .collect();
            assert_eq!(sessions.usage(), (1, MAX_WAITING));
            // the line is full: for anyone, at once
            assert_eq!(
                sessions.take(client(99), WAIT_LIMIT, || false).err(),
                Some(NoSession::Full)
            );
            go.store(true, Ordering::Release);
            for waiter in waiters {
                assert_eq!(waiter.join().unwrap(), Some(NoSession::Gone));
            }
        });
        // one client's share full while the line is not
        thread::scope(|threads| {
            let (sessions, go) = (&sessions, &go);
            go.store(false, Ordering::Release);
            let waiters: Vec<_> = (0..MAX_WAITING_PER_CLIENT)
                .map(|i| {
                    let waiter = threads.spawn(move || {
                        sessions
                            .take(client(2), WAIT_LIMIT, || go.load(Ordering::Acquire))
                            .err()
                    });
                    while sessions.usage().1 <= i {
                        thread::sleep(Duration::from_millis(2));
                    }
                    waiter
                })
                .collect();
            assert_eq!(
                sessions.take(client(2), WAIT_LIMIT, || false).err(),
                Some(NoSession::Full)
            );
            go.store(true, Ordering::Release);
            for waiter in waiters {
                assert_eq!(waiter.join().unwrap(), Some(NoSession::Gone));
            }
        });
        drop(held);
        assert_eq!(sessions.usage(), (0, 0));
        assert!(sessions.take(client(2), WAIT_LIMIT, || false).is_ok());
    }
    /// GLY-190: a request waiting for the shared engine is not in a call, so its watchdogs
    /// leave the other request's call alone.
    #[test]
    fn only_a_call_on_the_engine_counts_as_running() {
        let calls = Calls::new();
        assert!(calls.running_for().is_none());
        let call = calls.begin();
        thread::sleep(Duration::from_millis(20));
        assert!(calls.running_for().unwrap() >= Duration::from_millis(20));
        drop(call);
        assert!(calls.running_for().is_none());
    }
    #[test]
    fn both_stages_derive_the_same_steps_and_headers() {
        let steps = Steps {
            plan: starlings_protocol::byte_digest(b"plan"),
            epoch: Decimal(3),
            session: id().unwrap(),
            generation: id().unwrap(),
            boundary_profile: "qwen35-residual-mlp-bf16".into(),
            leases: vec![id().unwrap(), id().unwrap()],
            width: 2 * 4096,
            prompt: 70,
            start: 0,
            chunk: 32,
            mark: 0,
            context: 2048,
        };
        assert_eq!(steps.prefill(), 3);
        let at = |k| {
            let h = steps.header(k, 0).unwrap();
            (h.phase, h.position_start.get(), h.token_count.get())
        };
        assert_eq!(at(0), (TensorHeaderPhase::Prefill, 0, 32));
        assert_eq!(at(2), (TensorHeaderPhase::Prefill, 64, 6));
        assert!(steps.header(3, 0).is_err(), "decode steps are explicit");
        let boundary = steps.header(2, 1).unwrap();
        assert_eq!(boundary.lease_id, steps.leases[1]);
        assert_eq!(boundary.total_tensor_bytes.0, 4 * 6 * 4096);
        assert_eq!(
            (
                boundary.source_stage.get(),
                boundary.destination_stage.get()
            ),
            (0, 1)
        );
        // The token after the prompt is one row at its end, step 3's first-stage input.
        let token = steps
            .header_at(3, TensorHeaderPhase::Decode, 70, 1, 0)
            .unwrap();
        assert_eq!(token.lease_id, steps.leases[0]);
        assert_eq!(
            (token.source_stage.get(), token.destination_stage.get()),
            (1, 0)
        );
        assert_eq!(token.position_start.get(), 64 + 6);
        assert_eq!(token.sequence.0, 3);
        assert_eq!(
            token.invocation_id,
            step_invocation(steps.generation, 3).unwrap()
        );
        assert_eq!(token.total_tensor_bytes.0, 4);
        // A boundary larger than one wire frame is sent in 8 MiB pieces.
        let mut big = steps;
        big.prompt = 1024;
        big.chunk = 1024;
        let h = big.header(0, 1).unwrap();
        assert_eq!(h.total_tensor_bytes.0, 16 << 20);
        assert!(!h.end_of_tensor && h.chunk_bytes.0 == DATA_PAYLOAD_LIMIT as u64);
    }
    /// A middle stage admits, for each step, the one header the plan fixes; these are the bounds
    /// on what the stage before can make it do.
    /// A run that goes on after tokens the stages hold: its first chunk begins after them, its
    /// headers count from there, and in the session the steps come where they always do.
    #[test]
    fn a_run_that_goes_on_begins_after_the_tokens_held() {
        let whole = three_stages();
        let on = Steps {
            start: whole.prompt - 3,
            chunk: 2,
            ..three_stages()
        };
        assert_eq!(on.prefill(), 2);
        let at = |k: u64| {
            let h = on.header(k, 1).unwrap();
            let said = (h.sequence.0, h.position_start.get(), h.token_count.get());
            (said, on.position(&h))
        };
        assert_eq!(at(0), ((0, 0, 2), whole.prompt - 3));
        assert_eq!(at(1), ((1, 2, 1), whole.prompt - 1));
        assert!(on.header(2, 1).is_err());
        let next = on.undrafted(2, 1).unwrap();
        assert_eq!(
            (next.phase, next.position_start.get(), on.position(&next)),
            (TensorHeaderPhase::Decode, 3, whole.prompt)
        );
    }
    fn three_stages() -> Steps {
        Steps {
            plan: starlings_protocol::byte_digest(b"plan"),
            epoch: Decimal(3),
            session: id().unwrap(),
            generation: id().unwrap(),
            boundary_profile: "qwen35-residual-mlp-bf16".into(),
            leases: vec![id().unwrap(), id().unwrap(), id().unwrap()],
            width: 2 * 64,
            prompt: 10,
            start: 0,
            chunk: 4,
            mark: 0,
            context: 32,
        }
    }
    #[test]
    fn a_middle_stage_admits_one_row_a_decode_step_and_whole_prompt_chunks() {
        let steps = three_stages();
        assert_eq!(steps.prefill(), 3);
        let rows: Vec<u32> = (0..6)
            .map(|k| steps.undrafted(k, 1).unwrap().token_count.get())
            .collect();
        // the prompt's chunks (4, 4, 2 rows), then one row a step: never more
        assert_eq!(rows, [4, 4, 2, 1, 1, 1]);
    }
    #[test]
    fn a_middle_stage_admits_positions_that_only_go_forward() {
        let steps = three_stages();
        let mut end = 0;
        for k in 0..steps.most(20) {
            let h = steps.undrafted(k, 1).unwrap();
            assert_eq!(
                h.position_start.get(),
                end,
                "step {k} starts where the last ended"
            );
            assert_eq!(h.sequence.0, k);
            end += h.token_count.get();
        }
        assert_eq!(end, 10 + 19);
    }
    #[test]
    fn a_middle_stage_admits_no_step_past_the_context() {
        let steps = three_stages();
        // positions 10.. are decode steps: position 31 is the context's last, 32 is past it
        assert!(steps.undrafted(3 + 21, 1).is_ok());
        assert!(steps.undrafted(3 + 22, 1).is_err());
    }
    #[test]
    fn a_middle_stage_admits_the_plans_width_and_type_only() {
        let steps = three_stages();
        for to in [1, 2] {
            for k in 0..5 {
                let h = steps.undrafted(k, to).unwrap();
                let rows = u64::from(h.token_count.get());
                assert_eq!(h.dtype, starlings_protocol::TensorHeaderDtype::Bf16);
                assert_eq!(
                    h.shape.iter().map(|d| d.get()).collect::<Vec<_>>(),
                    [h.token_count.get(), 2 * 64]
                );
                assert_eq!(h.total_tensor_bytes.0, 4 * rows * 64);
                assert_eq!(
                    (h.source_stage.get(), h.destination_stage.get(), h.lease_id),
                    (to - 1, to, steps.leases[to as usize])
                );
            }
        }
        // stage 0 takes token IDs, and only from the last stage
        let t = steps.undrafted(3, 0).unwrap();
        assert_eq!(t.dtype, starlings_protocol::TensorHeaderDtype::U32);
        assert_eq!((t.source_stage.get(), t.destination_stage.get()), (2, 0));
        assert!(
            steps.undrafted(3, 3).is_err(),
            "no stage 3 in a pipeline of three"
        );
    }
    #[test]
    fn a_middle_stage_takes_at_most_the_answers_steps() {
        let steps = three_stages();
        // an answer of 5 tokens: 3 prompt chunks, then 4 decode steps (the first token is the
        // prompt's)
        assert_eq!(steps.most(5), 7);
        assert_eq!(steps.most(1), 3);
        assert_eq!(steps.most(0), 3);
    }
    #[test]
    fn both_stages_accept_the_same_drafts_and_stop_at_the_same_token() {
        let steps = Steps {
            plan: starlings_protocol::byte_digest(b"plan"),
            epoch: Decimal(3),
            session: id().unwrap(),
            generation: id().unwrap(),
            boundary_profile: "qwen35-residual-mlp-bf16".into(),
            leases: vec![id().unwrap(), id().unwrap()],
            width: 2 * 4,
            prompt: 6,
            start: 0,
            chunk: 6,
            mark: 0,
            context: 64,
        };
        let plan = |output, drafts| Plan {
            steps: &steps,
            output,
            stop: &[99],
            prompt: &[],
            index: 0,
            from: "127.0.0.1:1".parse().unwrap(),
            to: "127.0.0.1:1".parse().unwrap(),
            sampling: None,
            scratch: 0,
            drafts,
            made: 0,
            raw: false,
            pause: Instant::now() + DATA_WAIT,
            taken: Instant::now(),
            lease_end: Instant::now() + DATA_WAIT,
            handle: None,
        };
        let plan_10 = plan(10, 4);
        let mut d = Decoder::new(&plan_10, &[1, 2, 3, 4, 1, 2]);
        // The prompt's token: no drafts on it yet.
        assert_eq!(d.accept(&[3]).unwrap(), 0);
        // [3] after "1 2" again: the n-gram guess is what followed before.
        assert_eq!(d.next(), [4, 1, 2, 3]);
        // Two drafts held, the third missed: the new tokens are 4 1 and the row's own 7.
        assert!(d.accept(&[4, 9]).is_err(), "one token per row");
        assert_eq!(d.accept(&[4, 1, 7, 8, 8]).unwrap(), 2);
        assert_eq!(d.tokens, [3, 4, 1, 7]);
        assert!(!d.done());
        // Room for 6 more tokens: the step's own and at most 5 drafts (here what history has).
        assert!(d.next().len() <= 4);
        // A stop token among the accepted ends the answer there.
        let drafts = d.drafts.clone();
        let mut rows = drafts.clone();
        rows.push(0);
        if let Some(first) = rows.first_mut() {
            *first = 99;
        }
        d.accept(&rows).unwrap();
        assert!(d.stopped && d.done());
        assert_eq!(d.tokens.last(), Some(&99));
        // The output bound cuts accepted drafts and leaves no room for drafts at the end.
        let plan_3 = plan(3, 4);
        let mut d = Decoder::new(&plan_3, &[5, 5, 5]);
        d.accept(&[5]).unwrap();
        assert_eq!(d.next(), [5]);
        d.accept(&[5, 5]).unwrap();
        assert_eq!(d.tokens, [5, 5, 5]);
        assert!(d.done() && !d.stopped);
        let plan_2 = plan(2, 4);
        let mut d = Decoder::new(&plan_2, &[5, 5, 5]);
        d.accept(&[5]).unwrap();
        assert!(d.next().is_empty(), "one token left: the step's own");
    }
}
