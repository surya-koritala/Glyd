//! Owned glyd-range/1 pipes. Receipts do not grant authority, native eligibility or device drain.
use super::*;
use serde_json::{Value, json};
use starlings_protocol::{Digest, InvocationId, content_hash};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Read, Write},
};

const HEAD_LIMIT: usize = 1024 * 1024;
const BODY_LIMIT: usize = 64 * 1024 * 1024;

/// The owner approves the actual descriptor separately from immutable package/asset identities.
/// Hash the descriptor without its request `id`, `ok`, process `pid` and `incarnation`, and
/// without its computer's `topology`: a card's PCIe link runs slower while it is idle, and a
/// network card's rate goes with its cable, so neither is what was approved (#194).
pub fn descriptor_digest(value: &Value) -> Result<Digest> {
    let mut value = value.as_object().ok_or(Error::Invalid)?.clone();
    for field in ["id", "ok", "pid", "incarnation", "topology"] {
        value.remove(field);
    }
    content_hash(&value).map_err(|_| Error::Invalid)
}

/// One approved `glyd-engine rangeworker` child: exactly the approved bytes, no shell or PATH
/// search, an explicit environment, its own process group (job on Windows) and private stdio
/// pipes. Clones share the child, so a watchdog can stop it while a call is blocked on its
/// pipes. Stopping kills the whole group; that is not proof of device drain.
#[derive(Clone)]
pub struct RangeProcess(
    std::sync::Arc<std::sync::Mutex<Owned>>,
    std::sync::Arc<Said>,
);
/// The last lines an engine wrote on its standard error, for a start that fails: one that died, or
/// could not run at all, has no reply to say it in. Everything it writes is read (a full pipe would
/// hold it up); `SAID_LINES` lines of `SAID_CHARS` characters are kept, printable.
#[derive(Default)]
struct Said {
    /// The lines, and whether the engine's end of the pipe is closed.
    kept: std::sync::Mutex<(std::collections::VecDeque<String>, bool)>,
    closed: std::sync::Condvar,
}
const SAID_LINES: usize = 4;
const SAID_CHARS: usize = 300;
impl Said {
    fn of(errors: impl Read + Send + 'static) -> std::sync::Arc<Self> {
        let said = std::sync::Arc::new(Self::default());
        let kept = said.clone();
        std::thread::spawn(move || {
            let mut line = Vec::new();
            for byte in std::io::BufReader::new(errors)
                .bytes()
                .map_while(std::result::Result::ok)
            {
                match byte {
                    b'\n' => kept.keep(&std::mem::take(&mut line)),
                    // (four bytes a character at most)
                    _ if line.len() < 4 * SAID_CHARS => line.push(byte),
                    _ => {}
                }
            }
            kept.keep(&line);
            if let Ok(mut kept) = kept.kept.lock() {
                kept.1 = true;
            }
            kept.closed.notify_all();
        });
        said
    }
    fn keep(&self, line: &[u8]) {
        let line = String::from_utf8_lossy(line);
        let line: String = line
            .trim()
            .chars()
            .take(SAID_CHARS)
            .flat_map(|c| {
                let escaped = c.is_control().then(|| c.escape_debug());
                let plain = escaped.is_none().then_some(c);
                escaped.into_iter().flatten().chain(plain)
            })
            .collect();
        if let (false, Ok(mut kept)) = (line.is_empty(), self.kept.lock()) {
            if kept.0.len() == SAID_LINES {
                kept.0.pop_front();
            }
            kept.0.push_back(line);
        }
    }
}
struct Owned {
    child: Box<dyn process_wrap::std::ChildWrapper>,
    _pin: Pin,
}
impl Drop for Owned {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}
/// Keeps what the child runs and opens fixed from hash to use: on Linux the engine is a sealed
/// memfd, elsewhere a private copy; `GLYD_GPU_LIB` is always a private copy. Copies live in a
/// fresh 0700 directory removed after the child.
// ponytail: a crashed daemon leaves its copies in the private directory.
#[derive(Default)]
struct Pin {
    directory: Option<std::path::PathBuf>,
    #[cfg(target_os = "linux")]
    _memfd: Option<std::fs::File>,
}
impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(directory) = &self.directory {
            let _ = std::fs::remove_dir_all(directory);
        }
    }
}
impl Pin {
    /// Copy `source` into this child's private directory; the copy's bytes are checked.
    fn copy(
        &mut self,
        private: &std::path::Path,
        source: &std::path::Path,
        name: &str,
        approved: &Digest,
    ) -> Result<std::path::PathBuf> {
        let directory = match &self.directory {
            Some(directory) => directory.clone(),
            None => {
                let directory = private.join(uuid::Uuid::new_v4().simple().to_string());
                let mut builder = std::fs::DirBuilder::new();
                builder.recursive(true);
                #[cfg(unix)]
                std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
                builder.create(&directory).map_err(|_| Error::State)?;
                self.directory = Some(directory.clone());
                directory
            }
        };
        let target = directory.join(name);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o700);
        let mut copy = options.open(&target).map_err(|_| Error::State)?;
        let mut file = std::fs::File::open(source).map_err(|_| Error::Invalid)?;
        std::io::copy(&mut file, &mut copy).map_err(|_| Error::State)?;
        drop(copy);
        let mut copy = std::fs::File::open(&target).map_err(|_| Error::State)?;
        if crate::service::file_digest(&mut copy).map_err(|_| Error::Invalid)? != *approved {
            return Err(Error::Invalid);
        }
        Ok(target)
    }
    /// The engine sealed in memory (no write, grow, shrink or further seals), its sealed
    /// bytes checked, then run as /proc/self/fd/N.
    #[cfg(target_os = "linux")]
    fn sealed(
        &mut self,
        source: &std::path::Path,
        approved: &Digest,
    ) -> Result<std::path::PathBuf> {
        use rustix::fs::{MemfdFlags, SealFlags};
        use std::{io::Seek, os::fd::AsRawFd};
        let flags = MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING;
        // Kernels before 6.3 refuse MFD_EXEC; on them a memfd is executable by default.
        let memfd = rustix::fs::memfd_create("starlings-engine", flags | MemfdFlags::EXEC)
            .or_else(|_| rustix::fs::memfd_create("starlings-engine", flags))
            .map_err(|_| Error::State)?;
        let mut memfd = std::fs::File::from(memfd);
        let mut file = std::fs::File::open(source).map_err(|_| Error::Invalid)?;
        std::io::copy(&mut file, &mut memfd).map_err(|_| Error::State)?;
        rustix::fs::fcntl_add_seals(
            &memfd,
            SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
        )
        .map_err(|_| Error::State)?;
        memfd.rewind().map_err(|_| Error::State)?;
        if crate::service::file_digest(&mut memfd).map_err(|_| Error::Invalid)? != *approved {
            return Err(Error::Invalid);
        }
        let path = format!("/proc/self/fd/{}", memfd.as_raw_fd()).into();
        self._memfd = Some(memfd);
        Ok(path)
    }
}
impl RangeProcess {
    /// `private` is a directory only this user can write; a `GLYD_GPU_LIB` in `environment`
    /// needs `gpu_library`, its approved digest, and the child gets a checked copy.
    pub fn spawn(
        executable: &std::path::Path,
        approved: &Digest,
        arguments: &[String],
        environment: &BTreeMap<String, String>,
        gpu_library: Option<&Digest>,
        private: &std::path::Path,
    ) -> Result<(Self, std::process::ChildStdout, std::process::ChildStdin)> {
        use std::process::Stdio;
        if !executable.is_absolute() || !private.is_absolute() {
            return Err(Error::Invalid);
        }
        let mut pin = Pin::default();
        #[cfg(target_os = "linux")]
        let program = pin.sealed(executable, approved)?;
        #[cfg(not(target_os = "linux"))]
        let program = pin.copy(private, executable, "engine", approved)?;
        let mut environment = environment.clone();
        match (environment.get_mut("GLYD_GPU_LIB"), gpu_library) {
            (Some(library), Some(approved)) => {
                let copy = pin.copy(
                    private,
                    std::path::Path::new(library),
                    "gpu-library",
                    approved,
                )?;
                *library = copy.to_str().ok_or(Error::Invalid)?.to_owned();
            }
            (None, None) => {}
            _ => return Err(Error::Invalid),
        }
        let mut command = std::process::Command::new(program);
        command
            .args(arguments)
            .env_clear()
            .envs(&environment)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut command = process_wrap::std::CommandWrap::from(command);
        #[cfg(unix)]
        command.wrap(process_wrap::std::ProcessGroup::leader());
        #[cfg(windows)]
        command.wrap(process_wrap::std::JobObject);
        let mut child = command.spawn().map_err(|_| Error::State)?;
        let (Some(stdout), Some(stdin)) = (child.stdout().take(), child.stdin().take()) else {
            let _ = child.kill();
            return Err(Error::State);
        };
        let said = child.stderr().take().map(Said::of).unwrap_or_default();
        let owned = Owned { child, _pin: pin };
        Ok((
            Self(std::sync::Arc::new(std::sync::Mutex::new(owned)), said),
            stdout,
            stdin,
        ))
    }
    pub fn alive(&self) -> bool {
        self.0
            .lock()
            .is_ok_and(|mut owned| matches!(owned.child.try_wait(), Ok(None)))
    }
    /// The last lines the engine wrote on its standard error, the latest last. One that has just
    /// died may still have some on the way: they are waited for, half a second at most.
    pub fn last_words(&self) -> Vec<String> {
        let Ok(kept) = self.1.kept.lock() else {
            return Vec::new();
        };
        let most = std::time::Duration::from_millis(500);
        self.1
            .closed
            .wait_timeout_while(kept, most, |kept| !kept.1)
            .map(|(kept, _)| kept.0.iter().cloned().collect())
            .unwrap_or_default()
    }
    /// Signal the whole group without waiting; a call blocked on its pipes then fails.
    /// The last clone's drop kills and reaps it.
    pub fn stop(&self) {
        if let Ok(mut owned) = self.0.lock() {
            let _ = owned.child.start_kill();
        }
    }
}

/// One `describe` on fresh pipes, before an approval exists. The caller compares its
/// `descriptor_digest` with the operator's approved digest before using anything in it.
pub fn describe(reader: &mut impl Read, writer: &mut impl Write) -> Result<Value> {
    let head = br#"{"op":"describe","id":"approve"}"#;
    writer
        .write_all(&(head.len() as u32).to_le_bytes())
        .and_then(|_| writer.write_all(&[0; 4]))
        .and_then(|_| writer.write_all(head))
        .and_then(|_| writer.flush())
        .map_err(|_| Error::State)?;
    let mut prefix = [0; 8];
    reader.read_exact(&mut prefix).map_err(|_| Error::State)?;
    let length = u32::from_le_bytes(prefix[..4].try_into().unwrap()) as usize;
    if prefix[4..] != [0; 4] || length == 0 || length > HEAD_LIMIT {
        return Err(Error::Invalid);
    }
    let mut bytes = vec![0; length];
    reader.read_exact(&mut bytes).map_err(|_| Error::State)?;
    let value = starlings_protocol::parse_json(&bytes).map_err(|_| Error::Invalid)?;
    if value["id"] != "approve" || value["ok"] != true {
        return Err(Error::Invalid);
    }
    Ok(value)
}

/// The most tensors a boundary between stages holds (the engine's slots; a data message takes
/// eight).
pub const BOUNDARY_TENSORS: usize = 7;

/// The boundary between stages that an engine's descriptor names (`boundary.tensors`, in
/// order): each tensor's width, every one bf16 [rows, width], the first the residual. Refused
/// unless the widths add up to the descriptor's `bytes_per_row`, there are 1 to
/// BOUNDARY_TENSORS of them, and no stage after the first reads the chunk's token ids
/// (`boundary.tokens`): the pipeline carries the boundary alone between stages.
pub fn boundary_widths(descriptor: &Value) -> Result<Vec<BoundedU32<1, 1048576>>> {
    let b = &descriptor["boundary"];
    let tensors = b["tensors"].as_array().ok_or(Error::Invalid)?;
    if b["dtype"] != "bf16" || tensors.is_empty() || tensors.len() > BOUNDARY_TENSORS {
        return Err(Error::Unsupported);
    }
    if b["tokens"] != false {
        return Err(Error::Unsupported);
    }
    let widths = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let shape = t["shape"].as_array().ok_or(Error::Invalid)?;
            if shape.len() != 2 || shape[0] != "rows" || (i == 0) != (t["name"] == "residual") {
                return Err(Error::Invalid);
            }
            let w = shape[1].as_u64().and_then(|n| u32::try_from(n).ok());
            BoundedU32::new(w.ok_or(Error::Invalid)?).map_err(|_| Error::Invalid)
        })
        .collect::<Result<Vec<_>>>()?;
    let words: u64 = widths.iter().map(|w| u64::from(w.get())).sum();
    if number(b, "bytes_per_row")? != 2 * words {
        return Err(Error::Invalid);
    }
    // The pipeline carries the boundary as one tensor [rows, words]: its width is a header's
    // dimension, at most 2^20, refused here at start rather than in every request.
    if words > MAX_BOUNDARY_WIDTH {
        return Err(Error::Unsupported);
    }
    Ok(widths)
}

/// A header dimension's limit (`BoundedU32<1, 1048576>`): the most the boundary's total width is.
pub const MAX_BOUNDARY_WIDTH: u64 = 1 << 20;

/// The boundary tensors' patterns: the residual, then the rest, each bf16 [rows, width].
fn boundary_patterns(widths: &[BoundedU32<1, 1048576>]) -> Vec<TensorPattern> {
    widths
        .iter()
        .enumerate()
        .map(|(i, &w)| TensorPattern {
            role: if i == 0 {
                TensorHeaderTensorRole::Residual
            } else {
                TensorHeaderTensorRole::Hidden
            },
            dtype: TensorHeaderDtype::Bf16,
            shape: vec![Dimension::Tokens, Dimension::Fixed(w)],
        })
        .collect()
}

/// The boundary of an approved descriptor: token ids into the first stage, the engine's boundary
/// tensors (`boundary_widths`: the residual and the rest, bf16) between stages, one sampled token
/// out of the last. `workload` carries this stage's maxima; each session states its own counts.
pub fn range_boundary(
    descriptor: &Value,
    build: &Digest,
    execution_profile: &str,
    boundary_profile: &str,
    workload: starlings_protocol::ProfileWorkload,
) -> Result<(BoundaryContract, bool, bool, u32)> {
    let (first, last) = (
        descriptor["stage"]["first"]
            .as_bool()
            .ok_or(Error::Invalid)?,
        descriptor["stage"]["last"]
            .as_bool()
            .ok_or(Error::Invalid)?,
    );
    let widths = boundary_widths(descriptor)?;
    // A prefill chunk's boundary is one tensor of a data message: at most DATA_TENSOR_LIMIT
    // (64 MiB), in checked arithmetic, refused at start rather than in every request.
    let words: u64 = widths.iter().map(|w| u64::from(w.get())).sum();
    if u64::from(workload.prefill_chunk_tokens.get())
        .checked_mul(2 * words)
        .is_none_or(|b| b > starlings_protocol::DATA_TENSOR_LIMIT)
    {
        return Err(Error::Unsupported);
    }
    let vocabulary =
        u32::try_from(number(&descriptor["model"], "vocab")?).map_err(|_| Error::Invalid)?;
    let pair = || boundary_patterns(&widths);
    let tokens = || {
        vec![TensorPattern {
            role: TensorHeaderTensorRole::TokenIds,
            dtype: TensorHeaderDtype::U32,
            shape: vec![Dimension::Tokens],
        }]
    };
    let part = |key: &str| content_hash(&descriptor[key]).map_err(|_| Error::Invalid);
    let contract = BoundaryContract {
        version: Version,
        fixture: false,
        key: starlings_protocol::ProfileKey {
            manifest_digest: part("model")?,
            execution_profile: execution_profile.into(),
            boundary_profile: boundary_profile.into(),
            backend_build_digest: build.clone(),
            runtime_config_digest: part("limits")?,
            device_digest: part("device")?,
            pool_inventory_digest: part("state")?,
            workload,
        },
        inputs: if first { tokens() } else { pair() },
        outputs: if last { tokens() } else { pair() },
        output_tokens: if last {
            OutputTokens::SampledOne
        } else {
            OutputTokens::SameChunk
        },
    };
    contract.validate(FixtureMode::Reject)?;
    Ok((contract, first, last, vocabulary))
}

pub struct Approval {
    pub descriptor: Digest,
    pub boundary: BoundaryContract,
    /// Engine-owned bytes only. This is not a full GPU pool/memory qualification.
    pub engine_bytes_limit: u64,
    pub payload_bytes_limit: u64,
    pub first: bool,
    pub last: bool,
    pub vocabulary: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
    pub engine_bytes: u64,
    pub peak_bytes: u64,
    /// The provider's device report at prepare (name, free bytes, total bytes), if it gave one.
    pub device: Option<(String, u64, u64)>,
}

#[derive(Debug)]
pub enum Output {
    Boundary {
        layouts: Vec<TensorLayout>,
        bytes: Vec<u8>,
    },
    Token {
        token: u32,
        /// One greedy token per row of a multi-row decode chunk (GLY-360); else `[token]`.
        tokens: Vec<u32>,
        logits: Option<Vec<u8>>,
    },
}

#[derive(Debug)]
pub enum Event {
    Described,
    Prepared(Allocation),
    Committed,
    /// The engine's handle for the new session; later calls name it.
    Begun(String),
    /// `go_back`'s: the session's new handle, and how many tokens it holds.
    Back {
        session: String,
        tokens: u32,
    },
    Chunk {
        step: StepIdentity,
        output: Option<Output>,
    },
    Withdrawn(StepIdentity),
    /// What each row of a `run_step` gave, in the rows' order: its chunk, or why the engine
    /// refused that row alone (the others ran).
    Step(Vec<std::result::Result<(StepIdentity, Output), String>>),
    Status {
        cancelling: bool,
    },
    Cancelled,
    /// The provider's count of positions the ended session held.
    Ended {
        tokens: u64,
    },
    /// A provider allocation receipt, never proof of full device/context cleanup.
    Unloaded {
        retained_bytes: u64,
    },
    Tokens(Vec<u32>),
    Text(String),
}

enum Pending {
    Describe,
    Prepare,
    Commit,
    Begin(
        DataScope,
        u32,
        u32,
        Option<starlings_protocol::Sampling>,
        u32,
    ),
    /// The session that goes back, and to how many tokens at most.
    Back(String, u32),
    Tokenize,
    Detokenize,
    Run {
        session: String,
        step: StepIdentity,
        head: bool,
        logits: bool,
    },
    Step(Vec<(String, StepIdentity)>),
    Status(Option<String>),
    Cancel(String),
    End(String),
    Unload,
}
struct Session {
    handle: String,
    owner: DataScope,
    /// This session's own bounds, within the approved workload maxima.
    prompt: u32,
    output: u32,
    /// The last stage draws with the provider's sampler; None is greedy.
    sampling: Option<starlings_protocol::Sampling>,
    /// The answer's tokens at the prompt's end (`begin_session_after`).
    made: u32,
    position: u32,
    /// GLY-360: after a multi-row decode chunk from `start`, the next chunk may start from
    /// start + 1 up to `position`; the engine keeps that many of its rows (`keep_previous`).
    rewind: Option<u32>,
    /// The prompt's chunk that ends here has the engine copy the recurrent states aside
    /// (`Worker::mark`); 0: none has.
    mark: u32,
    sequence: u64,
    invocations: BTreeSet<InvocationId>,
    last_request: Option<String>,
    cancelled: bool,
}

/// One session's row of a step of several (`Worker::run_step`): a decode step of one token.
pub struct StepRow<'a> {
    pub session: &'a str,
    pub call: &'a RunChunk,
    pub inputs: Vec<&'a [u8]>,
}

/// Takes exclusive ownership of the process's protocol pipe halves, not a borrowed shared stream.
/// The process supervisor must supply bounded I/O and retain its group/job/pin/quarantine owner.
/// Hold the existing live StageGrant/lease fence around every begin, dispatch and publication;
/// DataScope and provider handles alone cannot authorize any of them. Raw methods cannot be
/// used as a daemon/native activation path. The authoritative worker owns retired generations.
pub struct Worker<R, W> {
    reader: R,
    writer: W,
    approval: Approval,
    mode: FixtureMode,
    incarnation: Option<String>,
    instance: Option<String>,
    allocation: Option<Allocation>,
    committed: bool,
    /// The open sessions, in the order begun: at most the approved workload's `sessions`
    /// (GLY-190), each a request on the engine's own state.
    sessions: Vec<Session>,
    pending: BTreeMap<String, Pending>,
    next_id: u64,
    head_limit: usize,
    body_limit: usize,
    broken: bool,
    /// The engine's own words for the last request it refused (`ok: false`), escaped and cut
    /// short: a stage that does not load says why (an allocation the GPU did not have, say).
    last_error: Option<String>,
}

/// The most sessions an engine holds at once, and the most rows of one step (`run_step`): as
/// many as one pass takes with every row's bits those of its own pass (docs/range-worker.md).
pub const MAX_SESSIONS: u32 = 16;
/// At most this many characters of an engine's error are kept.
pub const ENGINE_ERROR_CHARS: usize = 300;

/// An engine's error text as it may be printed: control characters escaped, cut short.
fn engine_words(text: &str) -> String {
    let printable = || {
        text.chars().flat_map(|c| {
            if c.is_control() {
                c.escape_debug().collect::<Vec<_>>()
            } else {
                vec![c]
            }
        })
    };
    let mut out: String = printable().take(ENGINE_ERROR_CHARS).collect();
    if printable().nth(ENGINE_ERROR_CHARS).is_some() {
        out.push_str("...");
    }
    out
}

impl<R: Read, W: Write> Worker<R, W> {
    pub fn new(reader: R, writer: W, approval: Approval, mode: FixtureMode) -> Result<Self> {
        approval.boundary.validate(mode)?;
        if approval.engine_bytes_limit == 0
            || approval.payload_bytes_limit == 0
            || approval.payload_bytes_limit > 2 * BODY_LIMIT as u64
            || approval.vocabulary == 0
            || !(1..=MAX_SESSIONS).contains(&approval.boundary.key.workload.sessions.get())
        {
            return Err(Error::Invalid);
        }
        // The engine's boundary: the residual, then its other tensors (the generic hidden role),
        // each bf16 [rows, width].
        let pair = |patterns: &[TensorPattern]| {
            (1..=BOUNDARY_TENSORS).contains(&patterns.len())
                && patterns.iter().enumerate().all(|(i, p)| {
                    p.role
                        == if i == 0 {
                            TensorHeaderTensorRole::Residual
                        } else {
                            TensorHeaderTensorRole::Hidden
                        }
                        && p.dtype == TensorHeaderDtype::Bf16
                        && matches!(p.shape[..], [Dimension::Tokens, Dimension::Fixed(_)])
                })
        };
        let tokens = |patterns: &[TensorPattern]| {
            patterns.len() == 1 && patterns[0].role == TensorHeaderTensorRole::TokenIds
        };
        if !(if approval.first {
            tokens(&approval.boundary.inputs)
        } else {
            pair(&approval.boundary.inputs)
        }) || !(if approval.last {
            tokens(&approval.boundary.outputs)
        } else {
            pair(&approval.boundary.outputs)
        }) || (approval.boundary.output_tokens == OutputTokens::SampledOne) != approval.last
        {
            return Err(Error::Unsupported);
        }
        approval.boundary.layouts(
            approval.boundary.key.workload.prefill_chunk_tokens.get(),
            approval.payload_bytes_limit,
        )?;
        Ok(Self {
            reader,
            writer,
            approval,
            mode,
            incarnation: None,
            instance: None,
            allocation: None,
            committed: false,
            sessions: Vec::new(),
            pending: BTreeMap::new(),
            next_id: 0,
            head_limit: HEAD_LIMIT,
            body_limit: BODY_LIMIT,
            broken: false,
            last_error: None,
        })
    }

    /// The engine's words for the last request it refused, if any (printable, at most
    /// `ENGINE_ERROR_CHARS` characters).
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// An I/O/protocol failure permanently closes this mapping. Never retransmit an ambiguous step.
    /// Asked between calls, a reply that nobody read is one too: the call it answers ended in the
    /// middle, and the next one must not take it for its own.
    pub fn is_ambiguous(&self) -> bool {
        self.broken || !self.pending.is_empty()
    }

    fn idle(&self) -> Result<()> {
        if self.broken || !self.pending.is_empty() {
            Err(Error::State)
        } else {
            Ok(())
        }
    }
    fn session(&self, handle: &str) -> Result<&Session> {
        self.sessions
            .iter()
            .find(|s| s.handle == handle)
            .ok_or(Error::State)
    }
    fn session_mut(&mut self, handle: &str) -> Result<&mut Session> {
        self.sessions
            .iter_mut()
            .find(|s| s.handle == handle)
            .ok_or(Error::State)
    }
    fn send(&mut self, mut value: Value, body: &[&[u8]], pending: Pending) -> Result<String> {
        let body_len = body
            .iter()
            .try_fold(0usize, |sum, b| sum.checked_add(b.len()))
            .ok_or(Error::Capacity)?;
        if self.broken || self.pending.len() >= 3 || body_len > self.body_limit {
            return Err(Error::State);
        }
        let next = self.next_id.checked_add(1).ok_or(Error::Capacity)?;
        let id = format!("c{next}");
        value["id"] = id.clone().into();
        let bytes = serde_json::to_vec(&value).map_err(|_| Error::Invalid)?;
        if bytes.is_empty() || bytes.len() > self.head_limit {
            return Err(Error::Capacity);
        }
        self.next_id = next;
        self.pending.insert(id.clone(), pending);
        let written = self
            .writer
            .write_all(&(bytes.len() as u32).to_le_bytes())
            .and_then(|_| self.writer.write_all(&(body_len as u32).to_le_bytes()))
            .and_then(|_| self.writer.write_all(&bytes))
            .and_then(|_| body.iter().try_for_each(|part| self.writer.write_all(part)))
            .and_then(|_| self.writer.flush());
        if written.is_err() {
            self.broken = true;
            return Err(Error::State);
        }
        Ok(id)
    }
    pub fn describe(&mut self) -> Result<String> {
        self.idle()?;
        if self.incarnation.is_some() {
            return Err(Error::State);
        }
        self.send(json!({"op":"describe"}), &[], Pending::Describe)
    }
    pub fn prepare(&mut self) -> Result<String> {
        self.idle()?;
        if self.incarnation.is_none() || self.instance.is_some() {
            return Err(Error::State);
        }
        self.send(json!({"op":"prepare"}), &[], Pending::Prepare)
    }
    pub fn commit(&mut self) -> Result<String> {
        self.idle()?;
        if self.committed {
            return Err(Error::State);
        }
        let instance = self.instance.as_ref().ok_or(Error::State)?;
        self.send(
            json!({"op":"commit","instance":instance}),
            &[],
            Pending::Commit,
        )
    }
    /// The live authoritative worker must approve this generation and reject retired ones first.
    /// `prompt` and `output` are this request's exact counts; the approved workload is their maximum.
    /// A nonzero temperature on the last stage draws each token from (seed, step, logits).
    pub fn begin_session(
        &mut self,
        owner: DataScope,
        prompt: u32,
        output: u32,
        sampling: Option<starlings_protocol::Sampling>,
    ) -> Result<String> {
        self.begin_session_after(owner, prompt, output, sampling, 0)
    }
    /// `begin_session` of a request that goes on after a stage was lost (#200): the last `made` of
    /// its `prompt` tokens are its answer's so far. The approved context bounds the two together,
    /// the approved output this run of it, and each draw is the one an unbroken session makes at
    /// that token.
    pub fn begin_session_after(
        &mut self,
        owner: DataScope,
        prompt: u32,
        output: u32,
        sampling: Option<starlings_protocol::Sampling>,
        made: u32,
    ) -> Result<String> {
        self.idle()?;
        if self.sessions.len() >= self.approval.boundary.key.workload.sessions.get() as usize {
            return Err(Error::State);
        }
        let sampling = self.admits(&owner, prompt, output, sampling, made)?;
        let instance = self.instance.as_ref().ok_or(Error::State)?;
        self.send(
            json!({"op":"begin_session","instance":instance}),
            &[],
            Pending::Begin(owner, prompt, output, sampling, made),
        )
    }
    /// Once the open session `session` holds its first `at` tokens, fewer than its prompt has,
    /// the engine copies its recurrent states aside, over the copy it had: `go_back` finds that
    /// place from any after it. The prompt is then read with a chunk that ends there. 0: none.
    pub fn mark(&mut self, session: &str, at: u32) -> Result<()> {
        let open = self.session_mut(session)?;
        if at > 0 && !(open.position + 1..open.prompt).contains(&at) {
            return Err(Error::Invalid);
        }
        open.mark = at;
        Ok(())
    }
    /// An open session goes back to its first `keep` tokens at most, to go on from there: a
    /// conversation's next turn, or the rest of a run that paused. Its keys and values stay as
    /// they are. The engine gives it a new handle and says how many tokens it holds then
    /// (`Event::Back`): `keep`, or fewer where the model cannot go back there, 0 as one begun
    /// anew. It takes the next request's chunks once `adopt` has given it that one's bounds.
    pub fn go_back(&mut self, session: &str, keep: u32) -> Result<String> {
        self.idle()?;
        let open = self.session(session)?;
        if open.cancelled || keep == 0 || keep > open.position {
            return Err(Error::State);
        }
        let handle = open.handle.clone();
        let instance = self.instance.as_ref().ok_or(Error::State)?;
        self.send(
            json!({"op":"begin_session","instance":instance,
                "from":{"session":handle,"keep":keep}}),
            &[],
            Pending::Back(handle, keep),
        )
    }
    /// The open session `session` becomes another request's, at the tokens it holds: the
    /// request's own first ones, and not all of its prompt (its last gives the first token).
    /// Bounds as `begin_session_after`'s; nothing is asked of the engine.
    #[allow(clippy::too_many_arguments)]
    pub fn adopt(
        &mut self,
        session: &str,
        owner: DataScope,
        prompt: u32,
        output: u32,
        sampling: Option<starlings_protocol::Sampling>,
        made: u32,
    ) -> Result<()> {
        self.idle()?;
        let sampling = self.admits(&owner, prompt, output, sampling, made)?;
        let open = self.session_mut(session)?;
        if open.cancelled || open.position == 0 || open.position >= prompt {
            return Err(Error::State);
        }
        *open = Session {
            handle: open.handle.clone(),
            owner,
            prompt,
            output,
            sampling,
            made,
            position: open.position,
            rewind: None,
            mark: 0,
            sequence: 0,
            invocations: BTreeSet::new(),
            last_request: None,
            cancelled: false,
        };
        Ok(())
    }
    /// The tokens an open session holds.
    pub fn held(&self, session: &str) -> Result<u32> {
        self.session(session).map(|s| s.position)
    }
    /// Whether a request of these bounds may have a session here: its sampling, None where it is
    /// greedy.
    fn admits(
        &self,
        owner: &DataScope,
        prompt: u32,
        output: u32,
        sampling: Option<starlings_protocol::Sampling>,
        made: u32,
    ) -> Result<Option<starlings_protocol::Sampling>> {
        let sampling = sampling.filter(|s| s.temperature != 0.0);
        if sampling.as_ref().is_some_and(|s| {
            !self.approval.last
                || !(0.0..=2.0).contains(&s.temperature)
                || !(s.top_p > 0.0 && s.top_p <= 1.0)
                || s.min_p.is_some_and(|p| !(0.0..=1.0).contains(&p))
        }) {
            return Err(Error::Invalid);
        }
        let workload = &self.approval.boundary.key.workload;
        if prompt <= made
            || output == 0
            || output > workload.output_tokens.get()
            || prompt
                .checked_add(output)
                .is_none_or(|n| n > workload.context_tokens.get())
        {
            return Err(Error::Capacity);
        }
        if !self.committed
            || self
                .sessions
                .iter()
                .any(|s| s.owner.generation_id == owner.generation_id)
            || owner.sequence.0 != 0
            || owner.authority_epoch.0 == 0
            || owner.source_stage == owner.destination_stage
        {
            return Err(Error::State);
        }
        starlings_protocol::encode(
            &starlings_protocol::DataControl::Cancel {
                protocol_version: Version,
                scope: owner.clone(),
                code: starlings_protocol::DataFailure::Cancelled,
            },
            self.mode,
        )
        .map_err(|_| Error::Invalid)?;
        Ok(sampling)
    }
    /// One user message through the model's chat template, with its generation prompt.
    /// Answered by the provider's control thread; it loads no weights and binds no session.
    pub fn tokenize(&mut self, text: &str) -> Result<String> {
        self.idle()?;
        if self.incarnation.is_none() {
            return Err(Error::State);
        }
        self.send(
            json!({"op":"tokenize","text":text,"chat":true}),
            &[],
            Pending::Tokenize,
        )
    }
    /// A chat (system, user and assistant turns, the last the user's) through the model's chat
    /// template with its generation prompt, as glyd serve renders the same messages (GLY-361).
    pub fn tokenize_chat(&mut self, messages: &[(&str, &str)]) -> Result<String> {
        self.idle()?;
        if self.incarnation.is_none() || messages.is_empty() || messages.len() > 256 {
            return Err(Error::State);
        }
        let messages: Vec<Value> = messages
            .iter()
            .map(|(role, content)| json!({"role": role, "content": content}))
            .collect();
        self.send(
            json!({"op":"tokenize","messages":messages}),
            &[],
            Pending::Tokenize,
        )
    }
    /// The whole text of `ids`, special tokens skipped. Streaming callers send the running ids.
    pub fn detokenize(&mut self, ids: &[u32]) -> Result<String> {
        self.idle()?;
        if self.incarnation.is_none()
            || ids.len() > self.approval.boundary.key.workload.context_tokens.get() as usize
            || ids.iter().any(|&t| t >= self.approval.vocabulary)
        {
            return Err(Error::Invalid);
        }
        self.send(
            json!({"op":"detokenize","ids":ids}),
            &[],
            Pending::Detokenize,
        )
    }
    /// Borrow complete ordered buffers without raw boundary copies; first-stage token JSON
    /// is unchanged. The local owner retains inputs through qualified completion, with a live grant.
    pub fn run_chunk(
        &mut self,
        session: &str,
        call: &RunChunk,
        expected: &StepIdentity,
        inputs: &[impl AsRef<[u8]>],
        head: bool,
        logits: bool,
    ) -> Result<String> {
        self.idle()?;
        let handle = session;
        // Metadata validation bounds this to eight views; resolve each view once before lengths/I/O.
        let inputs: Vec<&[u8]> = inputs.iter().take(9).map(AsRef::as_ref).collect();
        let (keep, tokens) = self.checked(handle, call, expected, &inputs, (head, logits))?;
        let session = self.session(handle)?;
        let (start, rows) = (expected.position_start.get(), expected.token_count.get());
        let decode = expected.phase == TensorHeaderPhase::Decode;
        let mut request = json!({"op":"run_chunk", "session":session.handle,
            "phase": if decode {"decode"} else {"prefill"}, "position_start":start,
            "head":head, "logits":logits});
        if let Some(keep) = keep {
            request["keep_previous"] = keep.into();
        }
        if !decode && start + rows == session.mark {
            request["mark"] = true.into();
        }
        // A multi-row decode chunk checks drafts: every stage runs it as `verify` (each row as
        // the plain step at its position, rewindable); the last returns each row's token.
        if decode && rows > 1 {
            request["verify"] = true.into();
            if head {
                request["head_rows"] = rows.into();
            }
        }
        if let Some(sampling) = Self::sampling(session, start + rows).filter(|_| head) {
            request["sampling"] = sampling;
        }
        if self.approval.first {
            request["tokens"] = json!(tokens);
        } else {
            request["rows"] = expected.token_count.get().into();
        }
        let id = self.send(
            request,
            if self.approval.first { &[] } else { &inputs },
            Pending::Run {
                session: handle.to_owned(),
                step: expected.clone(),
                head,
                logits,
            },
        )?;
        self.ran(handle, call, &id)?;
        Ok(id)
    }
    /// The next token of each of several sessions in one step: every row a decode step of one
    /// token of a session of its own, checked as `run_chunk` checks it, before anything is sent.
    /// Whether each row went: one that does not pass, or that goes back over a checked draft's
    /// rows, is left out, for `run_chunk`. Where one went, the reply (`Event::Step`) has each
    /// such row's result, or the engine's refusal of that row.
    pub fn run_step(&mut self, rows: &[StepRow<'_>]) -> Result<Vec<bool>> {
        self.idle()?;
        if rows.len() > self.approval.boundary.key.workload.sessions.get() as usize
            || (rows.iter().enumerate())
                .any(|(i, r)| rows[..i].iter().any(|o| o.session == r.session))
        {
            return Err(Error::Invalid);
        }
        let mut went = vec![false; rows.len()];
        let (mut entries, mut body, mut steps) = (Vec::new(), Vec::new(), Vec::new());
        for (row, went) in rows.iter().zip(&mut went) {
            let (expected, last) = (&row.call.step, self.approval.last);
            if expected.phase != TensorHeaderPhase::Decode || expected.token_count.get() != 1 {
                continue;
            }
            let Ok((None, tokens)) =
                self.checked(row.session, row.call, expected, &row.inputs, (last, false))
            else {
                continue;
            };
            let start = expected.position_start.get();
            let mut entry = json!({"session": row.session, "position_start": start});
            if self.approval.first {
                entry["token"] = json!(tokens.first());
            } else {
                body.extend_from_slice(&row.inputs);
            }
            let session = self.session(row.session)?;
            if let Some(sampling) = Self::sampling(session, start + 1).filter(|_| last) {
                entry["sampling"] = sampling;
            }
            entries.push(entry);
            steps.push((row.session.to_owned(), expected.clone()));
            *went = true;
        }
        if entries.is_empty() {
            return Ok(went);
        }
        let id = self.send(
            json!({"op":"run_step", "rows":entries}),
            &body,
            Pending::Step(steps),
        )?;
        for (row, _) in rows.iter().zip(&went).filter(|(_, went)| **went) {
            self.ran(row.session, row.call, &id)?;
        }
        Ok(went)
    }
    /// A chunk checked against its session and the approved boundary before anything is sent:
    /// how many rows of the last chunk it keeps, and the first stage's token ids.
    fn checked(
        &self,
        handle: &str,
        call: &RunChunk,
        expected: &StepIdentity,
        inputs: &[&[u8]],
        (head, logits): (bool, bool),
    ) -> Result<(Option<u32>, Vec<u32>)> {
        let session = self.session(handle)?;
        if session.cancelled
            || session.invocations.contains(&call.step.scope.invocation_id)
            || head && !self.approval.last
            || logits && !head
        {
            return Err(Error::State);
        }
        let mut owner = session.owner.clone();
        owner.invocation_id = call.step.scope.invocation_id;
        owner.sequence = Decimal(session.sequence);
        let (start, rows) = (expected.position_start.get(), expected.token_count.get());
        // The rows of the last chunk this one keeps, when it starts before that chunk's end.
        let keep = match session.rewind {
            Some(from) if (from + 1..session.position).contains(&start) => Some(start - from),
            _ if start == session.position => None,
            _ => return Err(Error::Conflict),
        };
        if expected.scope != owner {
            return Err(Error::Conflict);
        }
        let decode = start >= session.prompt;
        if (expected.phase == TensorHeaderPhase::Decode) != decode
            || !decode && rows > session.prompt - start
            || decode && (rows > starlings_protocol::MAX_DECODE_ROWS || start + rows - session.prompt >= session.output)
            || self.approval.last && head != (decode || start + rows == session.prompt)
            // The engine draws only a chunk's last row; drafts are checked greedily.
            || head && rows > 1 && decode && session.sampling.is_some()
        {
            return Err(Error::Conflict);
        }
        call.validate(
            &self.approval.boundary,
            expected,
            self.approval.payload_bytes_limit,
            self.mode,
        )?;
        if inputs.len() != call.inputs.len()
            || inputs
                .iter()
                .zip(&call.inputs)
                .any(|(b, l)| b.len() as u64 != l.bytes.0)
        {
            return Err(Error::Invalid);
        }
        let (_, outputs) = self.approval.boundary.layouts(
            expected.token_count.get(),
            self.approval.payload_bytes_limit,
        )?;
        let output_bytes = if self.approval.last {
            if logits {
                u64::from(self.approval.vocabulary) * 2
            } else {
                0
            }
        } else {
            outputs.iter().map(|l| l.bytes.0).sum()
        };
        let input_bytes: u64 = inputs.iter().map(|b| b.len() as u64).sum();
        if input_bytes > self.body_limit as u64
            || output_bytes > self.body_limit as u64
            || input_bytes
                .checked_add(output_bytes)
                .is_none_or(|n| n > self.approval.payload_bytes_limit)
        {
            return Err(Error::Capacity);
        }
        let tokens: Vec<u32> = match (self.approval.first, inputs.first()) {
            (true, Some(ids)) => ids
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                .collect(),
            _ => Vec::new(),
        };
        if tokens.iter().any(|&t| t >= self.approval.vocabulary) {
            return Err(Error::Invalid);
        }
        Ok((keep, tokens))
    }
    /// The `sampling` of the reply that gives the token at position `end` (none: greedy).
    /// `step` is the answer's tokens before this one: 0 right after the prompt.
    fn sampling(session: &Session, end: u32) -> Option<Value> {
        let s = session.sampling.as_ref()?;
        let mut sampling = json!({"temperature": s.temperature, "top_p": s.top_p,
            "seed": s.seed.get(), "step": session.made + end - session.prompt});
        // (a field not sent is the model's own: its generation_config.json's)
        if let Some(k) = s.top_k {
            sampling["top_k"] = k.get().into();
        }
        if let Some(p) = s.min_p {
            sampling["min_p"] = p.into();
        }
        Some(sampling)
    }
    /// A chunk of the session was sent, as request `id`.
    fn ran(&mut self, handle: &str, call: &RunChunk, id: &str) -> Result<()> {
        let session = self.session_mut(handle)?;
        session.invocations.insert(call.step.scope.invocation_id);
        session.last_request = Some(id.to_owned());
        Ok(())
    }
    /// The engine's state, or one open session's (`session`); with no session named the
    /// engine reports its earliest open one.
    pub fn status(&mut self, session: Option<&str>) -> Result<String> {
        if self.incarnation.is_none()
            || self
                .pending
                .values()
                .any(|p| !matches!(p, Pending::Run { .. } | Pending::Cancel(_)))
        {
            return Err(Error::State);
        }
        let mut request = json!({"op":"status"});
        if let Some(handle) = session {
            self.session(handle)?;
            request["session"] = handle.into();
        }
        self.send(request, &[], Pending::Status(session.map(str::to_owned)))
    }
    pub fn cancel(&mut self, session: &str) -> Result<String> {
        if self
            .pending
            .values()
            .any(|p| !matches!(p, Pending::Run { .. } | Pending::Status(_)))
        {
            return Err(Error::State);
        }
        let session = self.session_mut(session)?;
        if session.cancelled {
            return Err(Error::State);
        }
        session.cancelled = true; // Withdraw output before the first possibly partial write.
        let handle = session.handle.clone();
        self.send(
            json!({"op":"cancel","session":handle}),
            &[],
            Pending::Cancel(handle),
        )
    }
    pub fn end_session(&mut self, session: &str) -> Result<String> {
        self.idle()?;
        let handle = self.session(session)?.handle.clone();
        self.send(
            json!({"op":"end_session","session":handle}),
            &[],
            Pending::End(handle),
        )
    }
    pub fn unload(&mut self) -> Result<String> {
        self.idle()?;
        if !self.sessions.is_empty() {
            return Err(Error::State);
        }
        let instance = self.instance.as_ref().ok_or(Error::State)?;
        self.send(
            json!({"op":"unload","instance":instance}),
            &[],
            Pending::Unload,
        )
    }

    /// Reads one correlated reply; status/cancel may precede an outstanding run reply.
    /// Publication of Chunk still requires the live local StageGrant/output fence.
    pub fn receive(&mut self) -> Result<Event> {
        if self.broken || self.pending.is_empty() {
            return Err(Error::State);
        }
        let result = self.receive_frame();
        if result.is_err() {
            self.broken = true;
        }
        result
    }
    fn receive_frame(&mut self) -> Result<Event> {
        let mut prefix = [0; 8];
        self.reader
            .read_exact(&mut prefix)
            .map_err(|_| Error::State)?;
        let head_len = u32::from_le_bytes(prefix[..4].try_into().unwrap()) as usize;
        let body_len = u32::from_le_bytes(prefix[4..].try_into().unwrap()) as usize;
        if head_len == 0 || head_len > self.head_limit || body_len > self.body_limit {
            return Err(Error::Capacity);
        }
        let mut bytes = vec![0; head_len];
        self.reader
            .read_exact(&mut bytes)
            .map_err(|_| Error::State)?;
        let value = starlings_protocol::parse_json(&bytes).map_err(|_| Error::Invalid)?;
        let id = value["id"].as_str().ok_or(Error::Invalid)?;
        let pending = self.pending.get(id).ok_or(Error::Conflict)?;
        let ok = value["ok"].as_bool().ok_or(Error::Invalid)?;
        let expected_body = match pending {
            Pending::Run {
                step, head, logits, ..
            } if ok => {
                if !self.approval.last {
                    let (_, layouts) = self
                        .approval
                        .boundary
                        .layouts(step.token_count.get(), self.approval.payload_bytes_limit)?;
                    layouts.iter().map(|l| l.bytes.0 as usize).sum()
                } else if *head && *logits {
                    self.approval.vocabulary as usize * 2
                } else {
                    0
                }
            }
            // (a row the engine refused hands nothing on)
            Pending::Step(steps) if ok && !self.approval.last => {
                let ran = value["rows"].as_array().ok_or(Error::Invalid)?;
                let ran = ran.iter().filter(|r| r["ok"] == true).count();
                if ran > steps.len() {
                    return Err(Error::Conflict);
                }
                ran * self.row_bytes()?
            }
            _ => 0,
        };
        if body_len != expected_body {
            return Err(Error::Invalid);
        }
        // Correlate/validate claimed body size before allocating it.
        let mut body = vec![0; body_len];
        self.reader
            .read_exact(&mut body)
            .map_err(|_| Error::State)?;
        let pending = self.pending.remove(id).ok_or(Error::Conflict)?;
        if !ok {
            self.last_error = value["error"].as_str().map(engine_words);
            if let Pending::Run { session, step, .. } = pending
                && self.session(&session).is_ok_and(|s| s.cancelled)
                && value["error"].as_str().is_some()
            {
                return Ok(Event::Withdrawn(step));
            }
            return Err(Error::State);
        }
        self.apply(pending, &value, body)
    }
    /// The bytes of one row this stage hands on.
    fn row_bytes(&self) -> Result<usize> {
        let (_, layouts) = self
            .approval
            .boundary
            .layouts(1, self.approval.payload_bytes_limit)?;
        Ok(layouts.iter().map(|l| l.bytes.0 as usize).sum())
    }
    fn descriptor(&self, value: &Value) -> Result<String> {
        for field in [
            "build", "model", "stage", "boundary", "state", "limits", "ops", "device",
        ] {
            if value.get(field).is_none_or(Value::is_null) {
                return Err(Error::Invalid);
            }
        }
        // The engine's incarnation is an opaque token (hex), like its handles.
        let incarnation = handle(value, "incarnation")?;
        if value["protocol"] != "glyd-range/1"
            || descriptor_digest(value)? != self.approval.descriptor
            || self.incarnation.as_ref().is_some_and(|n| *n != incarnation)
            || value["stage"]["first"].as_bool() != Some(self.approval.first)
            || value["stage"]["last"].as_bool() != Some(self.approval.last)
            || value["model"]["vocab"].as_u64() != Some(self.approval.vocabulary.into())
            || value["limits"]["sessions"].as_u64()
                != Some(self.approval.boundary.key.workload.sessions.get().into())
            || value["limits"]["context_tokens"].as_u64()
                != Some(
                    self.approval
                        .boundary
                        .key
                        .workload
                        .context_tokens
                        .get()
                        .into(),
                )
            || value["limits"]["chunk_tokens"].as_u64().is_none_or(|n| {
                n < self
                    .approval
                    .boundary
                    .key
                    .workload
                    .prefill_chunk_tokens
                    .get()
                    .into()
            })
        {
            return Err(Error::Conflict);
        }
        // The approved boundary is the one this engine describes, tensor for tensor.
        let boundary = boundary_patterns(&boundary_widths(value)?);
        for (patterns, tokens) in [
            (&self.approval.boundary.inputs, self.approval.first),
            (&self.approval.boundary.outputs, self.approval.last),
        ] {
            let same = if tokens {
                patterns.iter().all(|p| p.shape == [Dimension::Tokens])
            } else {
                *patterns == boundary
            };
            if !same {
                return Err(Error::Conflict);
            }
        }
        Ok(incarnation)
    }
    fn apply(&mut self, pending: Pending, value: &Value, body: Vec<u8>) -> Result<Event> {
        match pending {
            Pending::Describe => {
                let incarnation = self.descriptor(value)?;
                let limits = &value["limits"];
                let head = usize::try_from(number(limits, "max_head_bytes")?)
                    .map_err(|_| Error::Capacity)?;
                let body = usize::try_from(number(limits, "max_body_bytes")?)
                    .map_err(|_| Error::Capacity)?;
                if head == 0 || head > HEAD_LIMIT || body == 0 || body > BODY_LIMIT {
                    return Err(Error::Capacity);
                }
                self.incarnation = Some(incarnation);
                self.head_limit = head;
                self.body_limit = body;
                Ok(Event::Described)
            }
            // The engine's `describe` here is a one-line summary for people; the descriptor was
            // approved at `describe` on these same exclusive pipes.
            Pending::Prepare => {
                let a = Allocation {
                    weights_bytes: number(value, "weights_bytes")?,
                    kv_bytes: number(value, "kv_bytes")?,
                    state_bytes: number(value, "state_bytes")?,
                    scratch_bytes: number(value, "scratch_bytes")?,
                    engine_bytes: number(value, "engine_bytes")?,
                    peak_bytes: number(value, "peak_bytes")?,
                    device: value["device"]["name"].as_str().and_then(|name| {
                        let free = value["device"]["free_bytes"].as_u64()?;
                        let total = value["device"]["total_bytes"].as_u64()?;
                        (free <= total && name.len() <= 128).then(|| (name.to_owned(), free, total))
                    }),
                };
                if [a.weights_bytes, a.kv_bytes, a.state_bytes, a.scratch_bytes]
                    .into_iter()
                    .try_fold(0u64, |sum, n| sum.checked_add(n))
                    != Some(a.engine_bytes)
                    || a.engine_bytes > self.approval.engine_bytes_limit
                    || a.peak_bytes < a.engine_bytes
                    || a.peak_bytes > self.approval.engine_bytes_limit
                {
                    return Err(Error::Capacity);
                }
                self.instance = Some(handle(value, "instance")?);
                self.allocation = Some(a.clone());
                Ok(Event::Prepared(a))
            }
            Pending::Commit => {
                if value["committed"] != true || value["ready"] != true {
                    return Err(Error::State);
                }
                self.committed = true;
                Ok(Event::Committed)
            }
            Pending::Detokenize => Ok(Event::Text(
                value["text"].as_str().ok_or(Error::Invalid)?.to_owned(),
            )),
            Pending::Tokenize => {
                let ids = value["ids"].as_array().ok_or(Error::Invalid)?;
                if ids.is_empty()
                    || ids.len() > self.approval.boundary.key.workload.context_tokens.get() as usize
                {
                    return Err(Error::Capacity);
                }
                ids.iter()
                    .map(|id| {
                        id.as_u64()
                            .and_then(|n| u32::try_from(n).ok())
                            .filter(|&n| n < self.approval.vocabulary)
                            .ok_or(Error::Invalid)
                    })
                    .collect::<Result<_>>()
                    .map(Event::Tokens)
            }
            Pending::Begin(owner, prompt, output, sampling, made) => {
                let allocation = self.allocation.as_ref().ok_or(Error::State)?;
                // Prepare's bytes cover every session the engine was started for.
                let sessions = u64::from(self.approval.boundary.key.workload.sessions.get());
                let handle = handle(value, "session")?;
                if number(value, "tokens")? != 0
                    || number(value, "context_tokens")?
                        != u64::from(self.approval.boundary.key.workload.context_tokens.get())
                    || number(value, "kv_bytes")?.checked_mul(sessions) != Some(allocation.kv_bytes)
                    || number(value, "state_bytes")?.checked_mul(sessions)
                        != Some(allocation.state_bytes)
                    || self.sessions.iter().any(|s| s.handle == handle)
                {
                    return Err(Error::Conflict);
                }
                self.sessions.push(Session {
                    handle: handle.clone(),
                    owner,
                    prompt,
                    output,
                    sampling,
                    made,
                    position: 0,
                    rewind: None,
                    mark: 0,
                    sequence: 0,
                    invocations: BTreeSet::new(),
                    last_request: None,
                    cancelled: false,
                });
                Ok(Event::Begun(handle))
            }
            Pending::Back(session, keep) => {
                let context = self.approval.boundary.key.workload.context_tokens.get();
                let handle = handle(value, "session")?;
                let tokens = u32::try_from(number(value, "tokens")?).map_err(|_| Error::Invalid)?;
                if tokens > keep
                    || number(value, "context_tokens")? != u64::from(context)
                    || self.sessions.iter().any(|s| s.handle == handle)
                {
                    return Err(Error::Conflict);
                }
                let open = self.session_mut(&session)?;
                open.handle = handle.clone();
                (open.position, open.rewind, open.last_request) = (tokens, None, None);
                Ok(Event::Back {
                    session: handle,
                    tokens,
                })
            }
            Pending::Run {
                session,
                step,
                head,
                logits,
            } => {
                let end = step
                    .position_start
                    .get()
                    .checked_add(step.token_count.get())
                    .ok_or(Error::Capacity)?;
                if number(value, "rows")? != u64::from(step.token_count.get())
                    || number(value, "position_end")? != u64::from(end)
                {
                    return Err(Error::Conflict);
                }
                let session = self.session_mut(&session)?;
                let (start, rows) = (step.position_start.get(), step.token_count.get());
                let decode = step.phase == TensorHeaderPhase::Decode;
                session.position = end;
                session.rewind = (decode && rows > 1).then_some(start);
                session.sequence = session.sequence.checked_add(1).ok_or(Error::Capacity)?;
                if session.cancelled {
                    return Ok(Event::Withdrawn(step));
                }
                let output = if !self.approval.last {
                    if number(&value["body"], "rows")? != u64::from(step.token_count.get())
                        || number(&value["body"], "bytes")? != body.len() as u64
                    {
                        return Err(Error::Invalid);
                    }
                    let (_, layouts) = self
                        .approval
                        .boundary
                        .layouts(step.token_count.get(), self.approval.payload_bytes_limit)?;
                    Some(Output::Boundary {
                        layouts,
                        bytes: body,
                    })
                } else if head {
                    let token =
                        u32::try_from(number(value, "token")?).map_err(|_| Error::Invalid)?;
                    if token >= self.approval.vocabulary || value["logit"].as_f64().is_none() {
                        return Err(Error::Invalid);
                    }
                    // A multi-row decode chunk checks drafts: each row's greedy token, the last
                    // one the chunk's own token.
                    let tokens = if decode && rows > 1 {
                        let tokens: Vec<u32> = value["tokens"]
                            .as_array()
                            .ok_or(Error::Invalid)?
                            .iter()
                            .map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()))
                            .collect::<Option<_>>()
                            .ok_or(Error::Invalid)?;
                        if tokens.len() != rows as usize
                            || tokens.last() != Some(&token)
                            || tokens.iter().any(|&t| t >= self.approval.vocabulary)
                        {
                            return Err(Error::Invalid);
                        }
                        tokens
                    } else {
                        vec![token]
                    };
                    Some(Output::Token {
                        token,
                        tokens,
                        logits: logits.then_some(body),
                    })
                } else {
                    None
                };
                Ok(Event::Chunk { step, output })
            }
            Pending::Step(steps) => {
                let rows = value["rows"].as_array().ok_or(Error::Invalid)?;
                if rows.len() != steps.len() {
                    return Err(Error::Conflict);
                }
                let each = if self.approval.last {
                    0
                } else {
                    self.row_bytes()?
                };
                let mut handed = 0;
                let mut out = Vec::with_capacity(rows.len());
                for (row, (session, step)) in rows.iter().zip(steps) {
                    let (last, vocabulary) = (self.approval.last, self.approval.vocabulary);
                    let session = self.session_mut(&session)?;
                    if row["ok"].as_bool().ok_or(Error::Invalid)? {
                        let end = step.position_start.get() + 1;
                        if number(row, "position_end")? != u64::from(end) {
                            return Err(Error::Conflict);
                        }
                        session.position = end;
                        session.rewind = None;
                        session.sequence =
                            session.sequence.checked_add(1).ok_or(Error::Capacity)?;
                        let output = if last {
                            let token =
                                u32::try_from(number(row, "token")?).map_err(|_| Error::Invalid)?;
                            if token >= vocabulary || row["logit"].as_f64().is_none() {
                                return Err(Error::Invalid);
                            }
                            Output::Token {
                                token,
                                tokens: vec![token],
                                logits: None,
                            }
                        } else {
                            let (_, layouts) = self
                                .approval
                                .boundary
                                .layouts(1, self.approval.payload_bytes_limit)?;
                            let bytes = body
                                .get(handed..handed + each)
                                .ok_or(Error::Invalid)?
                                .to_vec();
                            handed += each;
                            Output::Boundary { layouts, bytes }
                        };
                        out.push(Ok((step, output)));
                    } else {
                        // The engine's word on whether the session takes more chunks: a row
                        // refused before the pass left it as it was.
                        session.cancelled |= row["cancelled"].as_bool().ok_or(Error::Invalid)?;
                        out.push(Err(engine_words(
                            row["error"].as_str().ok_or(Error::Invalid)?,
                        )));
                    }
                }
                Ok(Event::Step(out))
            }
            Pending::Status(_) | Pending::Cancel(_) => {
                // The reply is about the named session, or the earliest open one.
                let named = match &pending {
                    Pending::Status(Some(h)) | Pending::Cancel(h) => Some(h.as_str()),
                    _ => self.sessions.first().map(|s| s.handle.as_str()),
                };
                if handle(value, "incarnation")?
                    != *self.incarnation.as_ref().ok_or(Error::State)?
                    || optional_handle(value, "instance")? != self.instance.as_deref()
                    || optional_handle(value, "session")? != named
                {
                    return Err(Error::Conflict);
                }
                let named = named.map(str::to_owned);
                // The engine's open sessions are exactly ours: after an end, the ended one is
                // gone whichever was earliest (GLY-190). An engine of one session may not list.
                if let Some(open) = value.get("sessions") {
                    let mut theirs = open
                        .as_array()
                        .ok_or(Error::Invalid)?
                        .iter()
                        .map(|s| s["session"].as_str().ok_or(Error::Invalid))
                        .collect::<Result<Vec<_>>>()?;
                    let mut ours: Vec<_> =
                        self.sessions.iter().map(|s| s.handle.as_str()).collect();
                    theirs.sort_unstable();
                    ours.sort_unstable();
                    if theirs != ours {
                        return Err(Error::Conflict);
                    }
                }
                let state = value["state"].as_str().ok_or(Error::Invalid)?;
                if !matches!(
                    state,
                    "empty" | "idle" | "running" | "cancelling" | "cancelled"
                ) {
                    return Err(Error::Invalid);
                }
                let cancelled = value["session_cancelled"].as_bool().ok_or(Error::Invalid)?;
                if matches!(state, "cancelling" | "cancelled") && !cancelled {
                    return Err(Error::Invalid);
                }
                if let Some(named) = &named {
                    if number(value, "tokens")?
                        > u64::from(self.approval.boundary.key.workload.context_tokens.get())
                    {
                        return Err(Error::Invalid);
                    }
                    self.session_mut(named)?.cancelled |= cancelled;
                    // A running request is one of our sessions' last; the engine names its
                    // session (an engine of one session may not).
                    let running = value.get("running").ok_or(Error::Invalid)?;
                    if !running.is_null() {
                        let owner = match running.get("session") {
                            Some(_) => optional_handle(running, "session")?.unwrap_or(named),
                            None => named,
                        };
                        if !matches!(running["op"].as_str(), Some("run_chunk" | "run_step"))
                            || running["id"].as_str()
                                != self.session(owner)?.last_request.as_deref()
                        {
                            return Err(Error::Conflict);
                        }
                    }
                }
                if matches!(pending, Pending::Cancel(_)) {
                    if !matches!(state, "cancelling" | "cancelled") || !cancelled {
                        return Err(Error::State);
                    }
                    Ok(Event::Cancelled)
                } else {
                    Ok(Event::Status {
                        cancelling: matches!(state, "cancelling" | "cancelled"),
                    })
                }
            }
            Pending::End(handle) => {
                let session = self.session(&handle)?;
                let tokens = number(value, "tokens")?;
                if value["ended"] != true
                    || value["cancelled"].as_bool() != Some(session.cancelled)
                    || tokens > u64::from(self.approval.boundary.key.workload.context_tokens.get())
                    || !session.cancelled && tokens != u64::from(session.position)
                {
                    return Err(Error::Conflict);
                }
                self.sessions.retain(|s| s.handle != handle);
                Ok(Event::Ended { tokens })
            }
            Pending::Unload => {
                if value["unloaded"] != true {
                    return Err(Error::State);
                }
                let retained_bytes = number(value, "retained_bytes")?;
                if retained_bytes != 0 {
                    return Err(Error::State);
                }
                self.instance = None;
                self.allocation = None;
                self.committed = false;
                Ok(Event::Unloaded { retained_bytes })
            }
        }
    }
}
#[cfg(unix)]
impl<R: Read + std::os::fd::AsFd, W: Write> Worker<R, W> {
    /// Whether a reply is waiting, within `timeout`; it reads nothing. The owner can then cancel
    /// a chunk that is still running instead of blocking in `receive`. A closed pipe counts as
    /// ready, so the next `receive` fails.
    pub fn reply_ready(&self, timeout: std::time::Duration) -> Result<bool> {
        use rustix::event::{PollFd, PollFlags, Timespec, poll};
        let mut fds = [PollFd::new(&self.reader, PollFlags::IN)];
        let timeout = Timespec {
            tv_sec: timeout.as_secs().try_into().map_err(|_| Error::Invalid)?,
            tv_nsec: timeout.subsec_nanos().into(),
        };
        match poll(&mut fds, Some(&timeout)) {
            Ok(ready) => Ok(ready > 0),
            Err(rustix::io::Errno::INTR) => Ok(false),
            Err(_) => Err(Error::State),
        }
    }
}
fn number(value: &Value, key: &str) -> Result<u64> {
    value[key].as_u64().ok_or(Error::Invalid)
}
fn handle(value: &Value, key: &str) -> Result<String> {
    let s = value[key].as_str().ok_or(Error::Invalid)?;
    if s.is_empty() || s.len() > 256 || !s.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(Error::Invalid);
    }
    Ok(s.to_owned())
}
fn optional_handle<'a>(value: &'a Value, key: &str) -> Result<Option<&'a str>> {
    let field = value.get(key).ok_or(Error::Invalid)?;
    if field.is_null() {
        Ok(None)
    } else {
        field.as_str().map(Some).ok_or(Error::Invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, ErrorKind};

    fn boundary() -> BoundaryContract {
        let mut b = BoundaryContract::decode(
            include_bytes!("../../../../examples/partial-boundary.json"),
            FixtureMode::Simulation,
        )
        .unwrap();
        for patterns in [&mut b.inputs, &mut b.outputs] {
            patterns[0].role = TensorHeaderTensorRole::Residual;
            patterns[1].role = TensorHeaderTensorRole::Hidden;
            for p in patterns {
                p.shape = vec![
                    Dimension::Tokens,
                    Dimension::Fixed(BoundedU32::new(2).unwrap()),
                ];
            }
        }
        b
    }
    fn describe(b: &BoundaryContract) -> Value {
        json!({"protocol":"glyd-range/1","incarnation":"6649fc7bbb44e0f9","pid":123,
            "build":{"version":"synthetic"}, "model":{"vocab":16,"hidden":2},
            "stage":{"first":b.inputs[0].role == TensorHeaderTensorRole::TokenIds,"last":b.output_tokens == OutputTokens::SampledOne},"boundary":{"dtype":"bf16","bytes_per_row":8,
                "tensors":[{"name":"residual","shape":["rows",2]},{"name":"mlp_out","shape":["rows",2]}],"tokens":false},
            "state":{"reset":"synthetic"},"ops":["describe","prepare","commit","begin_session","run_chunk","status","cancel","end_session","unload"],"device":0,
            "limits":{"sessions":b.key.workload.sessions.get(),"context_tokens":b.key.workload.context_tokens.get(),
                "chunk_tokens":b.key.workload.prefill_chunk_tokens.get(),"max_head_bytes":HEAD_LIMIT,"max_body_bytes":BODY_LIMIT}})
    }
    fn reply(id: &str, mut value: Value, body: Vec<u8>) -> (Value, Vec<u8>) {
        value["id"] = id.into();
        value["ok"] = true.into();
        (value, body)
    }
    fn frame(value: &Value, body: &[u8]) -> Vec<u8> {
        let head = serde_json::to_vec(value).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(head.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend(head);
        bytes.extend(body);
        bytes
    }
    /// The messages in `bytes`, without their payloads. Tests compare what they say, not their
    /// text: the order of a message's keys goes by the build (another crate of the workspace
    /// turns on serde_json's `preserve_order`), and no reader depends on it.
    fn messages(mut bytes: &[u8]) -> Vec<Value> {
        let mut found = vec![];
        while !bytes.is_empty() {
            let size = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let (head, end) = (8 + size(0) as usize, 8 + (size(0) + size(4)) as usize);
            found.push(serde_json::from_slice(&bytes[8..head]).unwrap());
            bytes = &bytes[end..];
        }
        found
    }
    fn initial(b: &BoundaryContract) -> Vec<u8> {
        let d = describe(b);
        let frames = [
            reply("c1", d.clone(), vec![]),
            reply(
                "c2",
                json!({"instance":"opaque-instance","describe":"RTX 4080 SUPER (sm_89): 0..16 of 32 layers",
            "weights_bytes":100,"kv_bytes":20,"state_bytes":30,"scratch_bytes":40,"engine_bytes":190,"peak_bytes":200}),
                vec![],
            ),
            reply("c3", json!({"committed":true,"ready":true}), vec![]),
            reply(
                "c4",
                json!({"session":"opaque-session","context_tokens":b.key.workload.context_tokens.get(),"tokens":0,"kv_bytes":20,"state_bytes":30}),
                vec![],
            ),
        ];
        frames
            .into_iter()
            .flat_map(|(h, b)| frame(&h, &b))
            .collect()
    }
    fn worker(b: BoundaryContract, tail: Vec<u8>) -> Worker<Cursor<Vec<u8>>, Vec<u8>> {
        let mut bytes = initial(&b);
        bytes.extend(tail);
        Worker::new(
            Cursor::new(bytes),
            vec![],
            Approval {
                descriptor: descriptor_digest(&describe(&b)).unwrap(),
                engine_bytes_limit: 1000,
                payload_bytes_limit: 1024,
                first: b.inputs[0].role == TensorHeaderTensorRole::TokenIds,
                last: b.output_tokens == OutputTokens::SampledOne,
                vocabulary: 16,
                boundary: b,
            },
            FixtureMode::Simulation,
        )
        .unwrap()
    }
    fn call(b: &BoundaryContract, n: u32, tokens: u32) -> RunChunk {
        let h: starlings_protocol::TensorHeader = starlings_protocol::decode(
            include_bytes!("../../../../examples/tensor-header.json"),
            FixtureMode::Simulation,
        )
        .unwrap();
        let mut scope: DataScope = (&h).into();
        scope.invocation_id =
            serde_json::from_value(json!(format!("00000000-0000-4000-8000-{n:012x}"))).unwrap();
        scope.sequence = Decimal(n.into());
        RunChunk {
            version: Version,
            step: StepIdentity {
                scope,
                phase: if n < b.key.workload.prompt_tokens.get() {
                    TensorHeaderPhase::Prefill
                } else {
                    TensorHeaderPhase::Decode
                },
                position_start: BoundedU32::new(n).unwrap(),
                token_count: BoundedU32::new(tokens).unwrap(),
            },
            inputs: b.layouts(tokens, 1024).unwrap().0,
        }
    }
    fn open(w: &mut Worker<Cursor<Vec<u8>>, Vec<u8>>, owner: DataScope) {
        w.describe().unwrap();
        assert!(matches!(w.receive(), Ok(Event::Described)));
        w.prepare().unwrap();
        assert!(matches!(w.receive(), Ok(Event::Prepared(_))));
        w.commit().unwrap();
        assert!(matches!(w.receive(), Ok(Event::Committed)));
        let workload = w.approval.boundary.key.workload.clone();
        let (prompt, output) = (workload.prompt_tokens.get(), workload.output_tokens.get());
        for (p, o) in [
            (0, output),
            (prompt, 0),
            (workload.context_tokens.get(), output),
            (prompt, output + 1),
        ] {
            assert_eq!(
                w.begin_session(owner.clone(), p, o, None),
                Err(Error::Capacity),
                "{p}+{o}"
            );
        }
        w.begin_session(owner, prompt, output, None).unwrap();
        assert!(matches!(w.receive(), Ok(Event::Begun(_))));
    }
    fn run_reply(id: &str, rows: u32, end: u32) -> Vec<u8> {
        let body = vec![0; rows as usize * 8];
        let (h, b) = reply(
            id,
            json!({"rows":rows,"position_end":end,"body":{"what":"boundary","rows":rows,"bytes":body.len()}}),
            body,
        );
        frame(&h, &b)
    }

    /// The boundary an engine describes is the one the stages carry (#200): the residual first,
    /// then the layout's other tensors, each bf16 [rows, width]; a layout the pipeline does not
    /// carry is refused before a stage loads: later stages that read the token ids, more tensors
    /// than a message takes, widths that do not add up, a first tensor that is not the residual.
    /// What moves on its own is not what an owner approves: an idle card's PCIe link at another
    /// generation, a network card's cable out. The layers a stage describes are.
    #[test]
    fn a_computers_links_are_not_part_of_what_is_approved() {
        let with = |generation: u8, mbps: Value, layers: Value| {
            descriptor_digest(
                &json!({"protocol": "glyd-range/1", "stage": {"layers": layers},
                "topology": {"gpus": [{"link": {"generation": generation, "width": 16}}],
                    "nics": [{"name": "eth0", "mbps": mbps}]}}),
            )
            .unwrap()
        };
        let approved = with(1, json!(25000), json!([0, 16]));
        assert_eq!(approved, with(4, Value::Null, json!([0, 16])));
        assert_ne!(approved, with(1, json!(25000), json!([0, 17])));
    }
    #[test]
    fn the_boundary_is_the_engines_tensors_and_others_are_refused() {
        let d = |tensors: Value, bytes: u64, tokens: bool| json!({"boundary":{"dtype":"bf16","bytes_per_row":bytes,"tensors":tensors,"tokens":tokens}});
        let t = |name: &str, w: u64| json!({"name":name,"shape":["rows",w]});
        let three = json!([t("residual", 256), t("h", 256), t("s", 1024)]);
        let widths = boundary_widths(&d(three.clone(), 3072, false)).unwrap();
        assert_eq!(
            widths.iter().map(|w| w.get()).collect::<Vec<_>>(),
            [256, 256, 1024]
        );
        let patterns = boundary_patterns(&widths);
        assert_eq!(patterns[0].role, TensorHeaderTensorRole::Residual);
        assert!(
            patterns[1..]
                .iter()
                .all(|p| p.role == TensorHeaderTensorRole::Hidden
                    && p.dtype == TensorHeaderDtype::Bf16
                    && matches!(p.shape[..], [Dimension::Tokens, Dimension::Fixed(_)]))
        );
        // (later stages read the token ids: Hunyuan's n-gram memory, Qwen3.8-Flash-Next's)
        assert_eq!(
            boundary_widths(&d(three.clone(), 3072, true)),
            Err(Error::Unsupported)
        );
        assert_eq!(boundary_widths(&d(three, 3070, false)), Err(Error::Invalid));
        let eight: Vec<Value> = std::iter::once(t("residual", 4))
            .chain((1..8).map(|i| t(&format!("t{i}"), 4)))
            .collect();
        assert_eq!(
            boundary_widths(&d(json!(eight), 64, false)),
            Err(Error::Unsupported)
        );
        assert_eq!(
            boundary_widths(&d(json!([t("h", 4), t("residual", 4)]), 16, false)),
            Err(Error::Invalid)
        );
        assert_eq!(
            boundary_widths(&d(
                json!([{"name":"residual","shape":[2,"rows",4]}]),
                16,
                false
            )),
            Err(Error::Invalid)
        );
        // (a descriptor of before #200, which names no tensors)
        assert_eq!(
            boundary_widths(&json!({"boundary":{"dtype":"bf16","bytes_per_row":16}})),
            Err(Error::Invalid)
        );
        // A total width past a header's dimension (2^20) is refused at start, though each
        // tensor is within it; 2^20 itself is taken.
        let wide = json!([t("residual", 1 << 19), t("h", (1 << 19) + 1)]);
        assert_eq!(
            boundary_widths(&d(wide, 2 * ((1 << 20) + 1), false)),
            Err(Error::Unsupported)
        );
        let widest = json!([t("residual", 1 << 19), t("h", 1 << 19)]);
        assert!(boundary_widths(&d(widest, 2 << 20, false)).is_ok());
        // A prefill chunk whose boundary passes a data message's tensor (64 MiB) is refused at
        // start: 32 rows of 2^20 words are exactly 64 MiB, 33 are past it.
        let full = |chunk: u32| {
            let mut v = d(json!([t("residual", 1 << 20)]), 2 << 20, false);
            v["stage"] = json!({"first": false, "last": false});
            v["model"] = json!({"vocab": 32});
            let workload = starlings_protocol::ProfileWorkload {
                context_tokens: starlings_protocol::BoundedU32::new(4096).unwrap(),
                prompt_tokens: starlings_protocol::BoundedU32::new(2048).unwrap(),
                output_tokens: starlings_protocol::BoundedU32::new(64).unwrap(),
                prefill_chunk_tokens: starlings_protocol::BoundedU32::new(chunk).unwrap(),
                sessions: starlings_protocol::BoundedU32::new(1).unwrap(),
            };
            range_boundary(
                &v,
                &Digest::try_from("0".repeat(64)).unwrap(),
                "p",
                "b",
                workload,
            )
            .map(|_| ())
        };
        assert_ne!(full(32), Err(Error::Unsupported));
        assert_eq!(full(33), Err(Error::Unsupported));
    }
    #[test]
    fn an_engine_that_refuses_to_load_says_why_in_its_own_words() {
        // (what an L4 stage of a real 8B model at kestrel, 128k context, answered on prepare)
        let words =
            "cuMemAlloc of 5376 MiB (2528 MiB of the GPU's 22614 MiB free): out of memory (2)";
        let b = boundary();
        for (error, kept) in [
            (words.to_string(), words.to_string()),
            // control characters are escaped, and a long text is cut short
            (
                format!("{words}\u{1b}[2J{}", "x".repeat(400)),
                String::new(),
            ),
        ] {
            let mut bytes = frame(&reply("c1", describe(&b), vec![]).0, &[]);
            bytes.extend(frame(
                &json!({"id": "c2", "ok": false, "error": error}),
                &[],
            ));
            let mut w = Worker::new(
                Cursor::new(bytes),
                vec![],
                Approval {
                    descriptor: descriptor_digest(&describe(&b)).unwrap(),
                    engine_bytes_limit: 1000,
                    payload_bytes_limit: 1024,
                    first: b.inputs[0].role == TensorHeaderTensorRole::TokenIds,
                    last: b.output_tokens == OutputTokens::SampledOne,
                    vocabulary: 16,
                    boundary: b.clone(),
                },
                FixtureMode::Simulation,
            )
            .unwrap();
            assert_eq!(w.last_error(), None);
            w.describe().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Described)));
            w.prepare().unwrap();
            assert_eq!(w.receive().err(), Some(Error::State));
            let said = w.last_error().unwrap();
            if kept.is_empty() {
                assert!(said.starts_with(words) && said.ends_with("..."), "{said}");
                assert!(
                    !said.contains('\u{1b}') && said.contains("\\u{1b}"),
                    "{said}"
                );
                assert_eq!(said.chars().count(), ENGINE_ERROR_CHARS + 3);
            } else {
                assert_eq!(said, kept);
            }
        }
    }

    // (Unix only, as `Worker::reply_ready` is: it polls the engine's pipe)
    #[cfg(unix)]
    #[test]
    fn reply_ready_waits_for_a_frame_without_reading_it() {
        let b = boundary();
        let (reader, mut writer) = std::io::pipe().unwrap();
        let w = Worker::new(
            reader,
            vec![],
            Approval {
                descriptor: descriptor_digest(&describe(&b)).unwrap(),
                engine_bytes_limit: 1000,
                payload_bytes_limit: 1024,
                first: false,
                last: false,
                vocabulary: 16,
                boundary: b,
            },
            FixtureMode::Simulation,
        )
        .unwrap();
        let wait = std::time::Duration::from_millis(20);
        assert_eq!(w.reply_ready(wait), Ok(false));
        writer.write_all(b"x").unwrap();
        assert_eq!(w.reply_ready(wait), Ok(true));
        assert_eq!(w.reply_ready(wait), Ok(true), "nothing was read");
        drop(writer);
    }

    /// An engine's last lines are kept, few and short, whatever it writes: all of it is read.
    #[test]
    fn an_engines_last_words_are_few_short_and_printable() {
        let mut wrote = Vec::new();
        for n in 0..5000 {
            wrote.extend(format!("line {n} {}\n", "x".repeat(400)).into_bytes());
        }
        wrote.extend(b"\n  \nlibcuda.so.1: \x1b[2J\xff no such file");
        let said = Said::of(std::io::Cursor::new(wrote));
        let kept = said.kept.lock().unwrap();
        let kept = said.closed.wait_while(kept, |kept| !kept.1).unwrap();
        assert_eq!(kept.0.len(), SAID_LINES);
        assert_eq!(
            kept.0.back().unwrap(),
            "libcuda.so.1: \\u{1b}[2J\u{fffd} no such file"
        );
        assert!(kept.0[2].starts_with("line 4999 xxx"));
        assert!(kept.0.iter().all(|l| l.chars().count() <= SAID_CHARS));
    }

    #[test]
    fn range_process_runs_only_the_approved_bytes() {
        // This test binary stands in for the engine (a copied system binary will not run on
        // macOS). File A is approved, then rewritten: the bytes that would run are checked.
        let temp = std::env::temp_dir().join(format!("pin-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&temp).unwrap();
        let (engine, library, private) = (temp.join("a"), temp.join("lib"), temp.join("private"));
        std::fs::copy(std::env::current_exe().unwrap(), &engine).unwrap();
        std::fs::write(&library, b"library bytes").unwrap();
        let approved = crate::service::executable_digest(&engine).unwrap();
        let library_digest = starlings_protocol::byte_digest(b"library bytes");
        let list = ["--list".to_owned()];
        let env: BTreeMap<_, _> = [(
            "GLYD_GPU_LIB".to_owned(),
            library.to_str().unwrap().to_owned(),
        )]
        .into();
        let launch = |library_digest: Option<&Digest>| {
            RangeProcess::spawn(&engine, &approved, &list, &env, library_digest, &private)
        };
        assert!(launch(None).is_err(), "a library needs its digest");
        assert!(
            RangeProcess::spawn(
                &engine,
                &starlings_protocol::byte_digest(b"other bytes"),
                &list,
                &BTreeMap::new(),
                None,
                &private
            )
            .is_err()
        );
        let (process, mut output, input) = launch(Some(&library_digest)).unwrap();
        drop(input);
        let mut listed = String::new();
        output.read_to_string(&mut listed).unwrap();
        assert!(
            listed.contains("range_process_runs_only_the_approved_bytes"),
            "{listed}"
        );
        // The child got a private copy of the library, not its path.
        let copies: Vec<_> = std::fs::read_dir(&private).unwrap().collect();
        assert_eq!(copies.len(), 1);
        let copy = copies[0].as_ref().unwrap().path().join("gpu-library");
        assert_eq!(std::fs::read(&copy).unwrap(), b"library bytes");
        let clone = process.clone();
        drop(process);
        clone.stop();
        drop(clone);
        assert_eq!(
            std::fs::read_dir(&private).unwrap().count(),
            0,
            "copies removed"
        );
        // After approval, file A and the library change: neither launch may run them.
        std::fs::write(&library, b"swapped library").unwrap();
        assert!(launch(Some(&library_digest)).is_err());
        std::fs::write(&library, b"library bytes").unwrap();
        std::fs::write(&engine, b"#!/bin/sh\nexit 0\n").unwrap();
        assert!(launch(Some(&library_digest)).is_err());
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn each_session_is_bounded_by_its_own_counts_and_text_ops_map_ids() {
        let mut whole = boundary();
        let tokens = TensorPattern {
            role: TensorHeaderTensorRole::TokenIds,
            dtype: TensorHeaderDtype::U32,
            shape: vec![Dimension::Tokens],
        };
        whole.inputs = vec![tokens.clone()];
        whole.outputs = vec![tokens];
        whole.output_tokens = OutputTokens::SampledOne;
        // (once as a new request; once as one that goes on after its answer's first token)
        for made in [0u32, 1] {
            let mut tail = vec![];
            for (id, value) in [
                ("c5", json!({"ids":[1,2]})),
                ("c6", json!({"text":"hi"})),
                (
                    "c7",
                    json!({"rows":2,"position_end":2,"token":5,"logit":0.5}),
                ),
                (
                    "c8",
                    json!({"rows":1,"position_end":3,"token":6,"logit":0.5}),
                ),
                ("c9", json!({"ids":[16]})),
            ] {
                let (h, p) = reply(id, value, vec![]);
                tail.extend(frame(&h, &p));
            }
            let mut w = worker(whole.clone(), tail);
            let first = call(&whole, 0, 2);
            w.describe().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Described)));
            w.prepare().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Prepared(_))));
            w.commit().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Committed)));
            // The approved maxima are 4 + 4; this session asks for 2 + 2.
            let sampling = starlings_protocol::Sampling {
                profile: "sample-v1".into(),
                temperature: 0.5,
                top_p: 0.9,
                seed: BoundedU32::new(7).unwrap(),
                top_k: Some(BoundedU32::new(3).unwrap()),
                min_p: None,
            };
            let mut hot = sampling.clone();
            hot.temperature = 2.5;
            assert_eq!(
                w.begin_session(first.step.scope.clone(), 2, 2, Some(hot)),
                Err(Error::Invalid)
            );
            // An answer longer than one run (3 + 4 with 1 made) is several, each within the
            // approved output: the context alone bounds what the prompt has of it.
            for (prompt, output, made) in [(2, 2, 2), (3, 5, 1), (6, 3, 1)] {
                let owner = first.step.scope.clone();
                assert_eq!(
                    w.begin_session_after(owner, prompt, output, None, made),
                    Err(Error::Capacity),
                    "{prompt} {output} {made}"
                );
            }
            w.begin_session_after(first.step.scope.clone(), 2, 2, Some(sampling), made)
                .unwrap();
            assert!(matches!(w.receive(), Ok(Event::Begun(_))));
            w.tokenize("hello").unwrap();
            assert!(matches!(w.receive(), Ok(Event::Tokens(ids)) if ids == [1, 2]));
            assert!(w.detokenize(&[16]).is_err(), "id outside vocabulary");
            w.detokenize(&[1, 2]).unwrap();
            assert!(matches!(w.receive(), Ok(Event::Text(t)) if t == "hi"));
            let input = vec![[1u32.to_le_bytes(), 2u32.to_le_bytes()].concat()];
            assert!(
                w.run_chunk("opaque-session", &first, &first.step, &input, false, false)
                    .is_err(),
                "the session's last prompt chunk samples"
            );
            w.run_chunk("opaque-session", &first, &first.step, &input, true, false)
                .unwrap();
            assert!(matches!(
                w.receive(),
                Ok(Event::Chunk {
                    output: Some(Output::Token { token: 5, .. }),
                    ..
                })
            ));
            let mut decode = call(&whole, 2, 1);
            decode.step.phase = TensorHeaderPhase::Decode;
            decode.step.scope.sequence = Decimal(1);
            w.run_chunk(
                "opaque-session",
                &decode,
                &decode.step,
                &[5u32.to_le_bytes().to_vec()],
                true,
                false,
            )
            .unwrap();
            assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
            let sent = messages(&w.writer);
            for step in [made, made + 1] {
                let drawn = |m: &Value| {
                    let s = &m["sampling"];
                    s["seed"] == 7
                        && s["step"] == step
                        && s["temperature"] == 0.5
                        && s["top_k"] == 3
                };
                assert!(sent.iter().any(drawn), "step {step}: {sent:?}");
            }
            let mut excess = call(&whole, 3, 1);
            excess.step.phase = TensorHeaderPhase::Decode;
            excess.step.scope.sequence = Decimal(2);
            assert!(
                w.run_chunk(
                    "opaque-session",
                    &excess,
                    &excess.step,
                    &[6u32.to_le_bytes().to_vec()],
                    true,
                    false
                )
                .is_err(),
                "two output tokens end this session below the approved four"
            );
            assert!(!w.is_ambiguous());
            w.tokenize("x").unwrap();
            assert!(w.receive().is_err(), "a returned id outside the vocabulary");
            assert!(w.is_ambiguous());
        }
    }

    /// #200: the rows of several sessions in one step: every row goes out as its session's next
    /// token with the row's own sampling, its reply is its session's own, and a row the engine
    /// refuses leaves the others theirs. A row that does not continue its session is left out.
    #[test]
    fn a_step_runs_a_row_of_each_session_and_a_refused_row_is_its_own() {
        for last in [false, true] {
            let mut b = boundary();
            b.key.workload.sessions = BoundedU32::new(3).unwrap();
            if last {
                b.outputs = vec![TensorPattern {
                    role: TensorHeaderTensorRole::TokenIds,
                    dtype: TensorHeaderDtype::U32,
                    shape: vec![Dimension::Tokens],
                }];
                b.output_tokens = OutputTokens::SampledOne;
            }
            let mut tail = vec![];
            let mut said = |id: &str, value: Value, body: Vec<u8>| {
                let (h, p) = reply(id, value, body);
                tail.extend(frame(&h, &p));
            };
            said("c1", describe(&b), vec![]);
            said(
                "c2",
                json!({"instance":"i","weights_bytes":100,"kv_bytes":21,"state_bytes":30,
                    "scratch_bytes":40,"engine_bytes":191,"peak_bytes":200}),
                vec![],
            );
            said("c3", json!({"committed":true,"ready":true}), vec![]);
            let context = b.key.workload.context_tokens.get();
            for (i, id) in ["c4", "c5", "c6"].into_iter().enumerate() {
                said(
                    id,
                    json!({"session":format!("s{i}"),"context_tokens":context,"tokens":0,
                        "kv_bytes":7,"state_bytes":10}),
                    vec![],
                );
            }
            // each session's prompt, 2 tokens
            for id in ["c7", "c8", "c9"] {
                let (value, body) = if last {
                    (
                        json!({"rows":2,"position_end":2,"token":5,"logit":0.5}),
                        vec![],
                    )
                } else {
                    let body = json!({"what":"boundary","rows":2,"bytes":16});
                    (json!({"rows":2,"position_end":2,"body":body}), vec![0; 16])
                };
                said(id, value, body);
            }
            // the step: sessions 0 and 2 ran, 1 was refused as it was and may go on
            let refused = json!({"ok":false,"error":"not now","cancelled":false});
            let ran = |token: u32| match last {
                true => json!({"ok":true,"position_end":3,"token":token,"logit":0.5}),
                false => json!({"ok":true,"position_end":3}),
            };
            let mut step = json!({"rows":[ran(6), refused, ran(7)],"passes":1});
            if !last {
                step["body"] = json!({"what":"boundary","rows":2,"bytes":16});
            }
            let body = if last {
                vec![]
            } else {
                [[1; 8], [2; 8]].concat()
            };
            said("c10", step, body);
            let mut w = Worker::new(
                Cursor::new(tail),
                vec![],
                Approval {
                    descriptor: descriptor_digest(&describe(&b)).unwrap(),
                    engine_bytes_limit: 1000,
                    payload_bytes_limit: 1024,
                    first: false,
                    last,
                    vocabulary: 16,
                    boundary: b.clone(),
                },
                FixtureMode::Simulation,
            )
            .unwrap();
            w.describe().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Described)));
            w.prepare().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Prepared(_))));
            w.commit().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Committed)));
            let of = |i: u32, n: u32, tokens: u32| {
                let mut c = call(&b, n, tokens);
                let name = json!(format!("00000000-0000-4000-9000-{i:012x}"));
                c.step.scope.session_id = serde_json::from_value(name.clone()).unwrap();
                c.step.scope.generation_id = serde_json::from_value(name).unwrap();
                if n > 0 {
                    c.step.phase = TensorHeaderPhase::Decode;
                    c.step.scope.sequence = Decimal(1);
                }
                c
            };
            for i in 0..3 {
                let owner = of(i, 0, 2).step.scope;
                w.begin_session(owner, 2, 2, None).unwrap();
                assert!(matches!(w.receive(), Ok(Event::Begun(_))));
            }
            for i in 0..3 {
                let c = of(i, 0, 2);
                w.run_chunk(
                    &format!("s{i}"),
                    &c,
                    &c.step,
                    &[[0; 8], [0; 8]],
                    last,
                    false,
                )
                .unwrap();
                assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
            }
            let calls = [of(0, 2, 1), of(1, 2, 1), of(2, 2, 1)];
            let inputs = [[3u8; 4], [4; 4]];
            let row = |session, call| StepRow {
                session,
                call,
                inputs: inputs.iter().map(|b| &b[..]).collect(),
            };
            // (one session twice is no step, and nothing is sent)
            let twice = [row("s0", &calls[0]), row("s0", &calls[0])];
            assert_eq!(w.run_step(&twice), Err(Error::Invalid));
            // (a row past its session's next position is left out)
            let ahead = of(1, 3, 1);
            assert_eq!(w.run_step(&[row("s1", &ahead)]), Ok(vec![false]));
            let rows = [
                row("s0", &calls[0]),
                row("s1", &calls[1]),
                row("s2", &calls[2]),
            ];
            assert!(!w.is_ambiguous());
            assert_eq!(w.run_step(&rows), Ok(vec![true; 3]));
            assert!(w.is_ambiguous(), "its reply is still to be read");
            let sent = String::from_utf8_lossy(&w.writer).into_owned();
            assert_eq!(sent.matches(r#""op":"run_step""#).count(), 1, "{sent}");
            let Ok(Event::Step(out)) = w.receive() else {
                panic!("a step's reply")
            };
            assert_eq!(out[1].as_ref().err().map(String::as_str), Some("not now"));
            for (i, (token, byte)) in [(0, (6, 1)), (2, (7, 2))] {
                let (step, output) = out[i].as_ref().unwrap();
                assert_eq!(*step, calls[i].step);
                match output {
                    Output::Token { token: t, .. } => assert_eq!((last, *t), (true, token)),
                    Output::Boundary { bytes, .. } => {
                        assert_eq!((last, bytes), (false, &vec![byte; 8]));
                    }
                }
            }
            let at = |w: &Worker<_, _>, s: &str| w.session(s).unwrap().position;
            assert_eq!([at(&w, "s0"), at(&w, "s1"), at(&w, "s2")], [3, 2, 3]);
            assert!(!w.is_ambiguous());
        }
    }

    /// A session that is kept goes back to the tokens another request begins with and becomes
    /// that one's: its chunks go on from there, under the engine's new handle. One never goes on
    /// past what it holds, for a request that is all in it, or under the old handle.
    #[test]
    fn a_kept_session_goes_on_as_another_requests() {
        let b = boundary();
        let mut tail = vec![];
        let session = |handle: &str, tokens: u32| {
            json!({"session":handle,"context_tokens":8,"kv_bytes":20,"state_bytes":30,
                "tokens":tokens})
        };
        tail.extend(run_reply("c5", 2, 2));
        let (h, p) = reply("c6", session("s2", 1), vec![]);
        tail.extend(frame(&h, &p));
        tail.extend(run_reply("c7", 1, 2));
        let mut w = worker(b.clone(), tail);
        let first = call(&b, 0, 2);
        open(&mut w, first.step.scope.clone());
        let inputs = |tokens: usize| vec![vec![0u8; 4 * tokens]; b.inputs.len()];
        // (its states are copied where a chunk of its prompt ends, not at the prompt's end)
        let prompt = b.key.workload.prompt_tokens.get();
        assert_eq!(w.mark("opaque-session", prompt), Err(Error::Invalid));
        w.mark("opaque-session", 2).unwrap();
        w.run_chunk(
            "opaque-session",
            &first,
            &first.step,
            &inputs(2),
            false,
            false,
        )
        .unwrap();
        assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
        assert_eq!(w.go_back("opaque-session", 3), Err(Error::State));
        assert_eq!(w.go_back("opaque-session", 0), Err(Error::State));
        w.go_back("opaque-session", 1).unwrap();
        let back = w.receive();
        assert!(
            matches!(&back, Ok(Event::Back { session, tokens: 1 }) if session == "s2"),
            "{:?}",
            back.err()
        );
        assert_eq!(
            (w.held("s2"), w.held("opaque-session").is_err()),
            (Ok(1), true)
        );
        // (the next request's: another generation, its first step)
        let mut next = call(&b, 1, 1);
        next.step.scope.sequence = Decimal(0);
        next.step.scope.generation_id =
            serde_json::from_value(json!("00000000-0000-4000-8000-0000000000aa")).unwrap();
        let scope = next.step.scope.clone();
        let adopt = |w: &mut Worker<_, _>, prompt| w.adopt("s2", scope.clone(), prompt, 1, None, 0);
        assert_eq!(adopt(&mut w, 1), Err(Error::State));
        assert_eq!(adopt(&mut w, 2), Ok(()));
        w.run_chunk("s2", &next, &next.step, &inputs(1), false, false)
            .unwrap();
        assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
        assert_eq!(w.held("s2"), Ok(2));
        assert!(!w.is_ambiguous());
        // (asked with the chunk that ends there alone: the next request has asked for none)
        let marked = |id: &str| {
            let sent = messages(&w.writer);
            sent.iter().find(|m| m["id"] == id).unwrap()["mark"] == true
        };
        assert_eq!([marked("c5"), marked("c7")], [true, false]);
    }

    /// GLY-360: a multi-row decode chunk goes out as `verify` (and `head_rows` on the last
    /// stage); the next chunk may start only inside the verify chunk's rows, keeping the rows
    /// before it (`keep_previous`); a one-row chunk cannot be rewound; the last stage's reply
    /// must carry one token per row, ending with its own.
    #[cfg(unix)]
    #[test]
    fn drafted_chunks_verify_rewind_inside_their_rows_and_check_row_tokens() {
        let mut whole = boundary();
        let tokens = TensorPattern {
            role: TensorHeaderTensorRole::TokenIds,
            dtype: TensorHeaderDtype::U32,
            shape: vec![Dimension::Tokens],
        };
        whole.inputs = vec![tokens.clone()];
        whole.outputs = vec![tokens];
        whole.output_tokens = OutputTokens::SampledOne;
        let script = |replies: &[Value]| {
            let mut tail = vec![];
            for (i, value) in replies.iter().enumerate() {
                let (h, p) = reply(&format!("c{}", i + 5), value.clone(), vec![]);
                tail.extend(frame(&h, &p));
            }
            let mut w = worker(whole.clone(), tail);
            w.describe().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Described)));
            w.prepare().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Prepared(_))));
            w.commit().unwrap();
            assert!(matches!(w.receive(), Ok(Event::Committed)));
            w.begin_session(call(&whole, 0, 1).step.scope, 1, 4, None)
                .unwrap();
            assert!(matches!(w.receive(), Ok(Event::Begun(_))));
            w
        };
        // Step `sequence` from `start` with these token rows.
        let step = |sequence: u64, start: u32, rows: &[u32]| {
            let mut c = call(&whole, 0, rows.len() as u32);
            c.step.scope.invocation_id = serde_json::from_value(json!(format!(
                "00000000-0000-4000-8000-{:012x}",
                100 + sequence
            )))
            .unwrap();
            c.step.scope.sequence = Decimal(sequence);
            c.step.position_start = BoundedU32::new(start).unwrap();
            if start >= 1 {
                c.step.phase = TensorHeaderPhase::Decode;
            }
            let bytes: Vec<u8> = rows.iter().flat_map(|t| t.to_le_bytes()).collect();
            (c, vec![bytes])
        };
        let mut w = script(&[
            json!({"rows":1,"position_end":1,"token":5,"logit":0.5}),
            json!({"rows":2,"position_end":3,"token":9,"logit":0.5,"tokens":[7,9]}),
            json!({"rows":2,"position_end":4,"token":3,"logit":0.5,"tokens":[8,3]}),
            json!({"rows":1,"position_end":4,"token":4,"logit":0.5}),
        ]);
        let run = |w: &mut Worker<_, _>, (c, input): (RunChunk, Vec<Vec<u8>>)| {
            w.run_chunk("opaque-session", &c, &c.step, &input, true, false)
        };
        run(&mut w, step(0, 0, &[1])).unwrap();
        assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
        // [5, 7] at 1: a verify chunk; the last stage returns each row's token.
        run(&mut w, step(1, 1, &[5, 7])).unwrap();
        assert!(matches!(
            w.receive(),
            Ok(Event::Chunk { output: Some(Output::Token { token: 9, tokens, .. }), .. })
                if tokens == [7, 9]
        ));
        // The next chunk starts after the verify chunk's first row and up to its end.
        for start in [1, 4] {
            assert_eq!(
                run(&mut w, step(2, start, &[7, 8])),
                Err(Error::Conflict),
                "{start}"
            );
        }
        // 7 held, 9 did not: keep 1 row and run [7, 8] at 2.
        run(&mut w, step(2, 2, &[7, 8])).unwrap();
        assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
        // Keep 1 of [7, 8]: a one-row step at 3.
        run(&mut w, step(3, 3, &[8])).unwrap();
        assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
        // A one-row chunk cannot be rewound.
        assert_eq!(run(&mut w, step(4, 3, &[8])), Err(Error::Conflict));
        let sent = messages(&w.writer);
        for (id, key, expected) in [
            ("c6", "head_rows", 2),
            ("c7", "keep_previous", 1),
            ("c8", "keep_previous", 1),
        ] {
            let said = sent.iter().find(|m| m["id"] == id).unwrap();
            assert_eq!(said[key], expected, "{said}");
        }
        let verified = sent.iter().filter(|m| m["verify"] == true).count();
        assert_eq!(verified, 2, "{sent:?}");
        // A verify reply must carry one token per row, ending with its own.
        for wrong in [json!([9]), json!([7, 8]), json!([7, 16])] {
            let mut w = script(&[
                json!({"rows":1,"position_end":1,"token":5,"logit":0.5}),
                json!({"rows":2,"position_end":3,"token":9,"logit":0.5,"tokens":wrong}),
            ]);
            run(&mut w, step(0, 0, &[1])).unwrap();
            w.receive().unwrap();
            run(&mut w, step(1, 1, &[5, 7])).unwrap();
            assert!(w.receive().is_err(), "{wrong}");
            assert!(w.is_ambiguous());
        }
    }

    #[test]
    fn borrowed_range_inputs_preserve_boxed_payloads_and_refuse_lengths_before_writes() {
        let b = boundary();
        let c = call(&b, 0, 2);
        let mut w = worker(b.clone(), run_reply("c5", 2, 2));
        open(&mut w, c.step.scope.clone());
        let inputs: [Box<[u8]>; 2] = [
            vec![0, 0, 0, 128, 128, 127, 193, 127].into_boxed_slice(),
            vec![255, 255, 1, 0, 0, 128, 85, 170].into_boxed_slice(),
        ];
        let before = w.writer.len();
        for bad in [
            vec![inputs[0].as_ref()],
            vec![inputs[0].as_ref(), &inputs[1][..7]],
            vec![inputs[0].as_ref(), b"ninebytes"],
        ] {
            assert_eq!(
                w.run_chunk("opaque-session", &c, &c.step, &bad, false, false),
                Err(Error::Invalid)
            );
            assert_eq!(w.writer.len(), before);
            assert!(!w.is_ambiguous());
        }
        w.run_chunk("opaque-session", &c, &c.step, &inputs, false, false)
            .unwrap();
        let body: Vec<u8> = inputs.iter().flat_map(|b| b.iter().copied()).collect();
        assert_eq!(
            &w.writer[before..],
            frame(
                &json!({"op":"run_chunk", "session":"opaque-session", "phase":"prefill",
                    "position_start":0, "head":false, "logits":false, "rows":2, "id":"c5"}),
                &body,
            )
        );
        match w.receive().unwrap() {
            Event::Chunk {
                step,
                output: Some(Output::Boundary { layouts, bytes }),
            } => {
                assert_eq!(step, c.step);
                assert_eq!(layouts, b.layouts(2, 1024).unwrap().1);
                assert_eq!(bytes, vec![0; 16]);
            }
            _ => panic!("missing complete ordered boundary"),
        }
    }

    #[test]
    fn owned_range_wire_maps_interleaving_cancellation_fences_and_bounded_failures() {
        let b = boundary();
        let c = call(&b, 0, 2);
        let mut w = worker(b.clone(), run_reply("c5", 2, 2));
        open(&mut w, c.step.scope.clone());
        let input = vec![vec![0; 8], vec![0; 8]];
        for field in [
            "epoch",
            "lease",
            "session",
            "generation",
            "plan",
            "sequence",
            "position",
            "invocation",
        ] {
            let mut bad = c.clone();
            match field {
                "epoch" => bad.step.scope.authority_epoch = Decimal(2),
                "lease" => {
                    bad.step.scope.lease_id =
                        serde_json::from_value(json!("00000000-0000-4000-8000-000000000999"))
                            .unwrap()
                }
                "session" => {
                    bad.step.scope.session_id =
                        serde_json::from_value(json!("00000000-0000-4000-8000-000000000999"))
                            .unwrap()
                }
                "generation" => {
                    bad.step.scope.generation_id =
                        serde_json::from_value(json!("00000000-0000-4000-8000-000000000999"))
                            .unwrap()
                }
                "plan" => {
                    bad.step.scope.plan_digest = starlings_protocol::byte_digest(b"another-plan")
                }
                "sequence" => bad.step.scope.sequence = Decimal(1),
                "position" => bad.step.position_start = BoundedU32::new(1).unwrap(),
                "invocation" => {
                    bad.step.scope.invocation_id =
                        serde_json::from_value(json!("00000000-0000-4000-8000-000000000999"))
                            .unwrap()
                }
                _ => unreachable!(),
            }
            assert!(
                w.run_chunk("opaque-session", &bad, &c.step, &input, false, false)
                    .is_err(),
                "{field}"
            );
            assert!(!w.is_ambiguous());
        }
        w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
            .unwrap();
        match w.receive().unwrap() {
            Event::Chunk {
                step,
                output: Some(Output::Boundary { layouts, bytes }),
            } => {
                assert_eq!(step, c.step);
                assert_eq!(layouts, b.layouts(2, 1024).unwrap().1);
                assert_eq!(bytes, vec![0; 16]);
            }
            _ => panic!("missing complete ordered boundary"),
        }
        assert!(
            w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
                .is_err()
        );

        // Status/cancel replies arrive before the executing chunk, without transferring drain authority.
        for succeeds in [false, true] {
            let mut tail = vec![];
            let status = |state: &str, cancelled: bool| {
                json!({"state":state,"incarnation":"6649fc7bbb44e0f9","instance":"opaque-instance", "session":"opaque-session",
                "session_cancelled":cancelled,"tokens":0,"running":{"id":"c5","op":"run_chunk","ms":1}})
            };
            let (h, p) = reply("c6", status("running", false), vec![]);
            tail.extend(frame(&h, &p));
            let (h, p) = reply("c7", status("cancelling", true), vec![]);
            tail.extend(frame(&h, &p));
            if succeeds {
                tail.extend(run_reply("c5", 2, 2));
            } else {
                tail.extend(frame(
                    &json!({"id":"c5","ok":false,"error":"cancelled during chunk"}),
                    &[],
                ));
            }
            let (h, p) = reply(
                "c8",
                json!({"ended":true,"tokens":2,"cancelled":true}),
                vec![],
            );
            tail.extend(frame(&h, &p));
            let (h, p) = reply("c9", json!({"unloaded":true,"retained_bytes":0}), vec![]);
            tail.extend(frame(&h, &p));
            let mut w = worker(b.clone(), tail);
            open(&mut w, c.step.scope.clone());
            w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
                .unwrap();
            w.status(None).unwrap();
            w.cancel("opaque-session").unwrap();
            assert!(matches!(
                w.receive(),
                Ok(Event::Status { cancelling: false })
            ));
            assert!(matches!(w.receive(), Ok(Event::Cancelled)));
            assert!(matches!(w.receive(), Ok(Event::Withdrawn(_))));
            assert!(
                w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
                    .is_err()
            );
            w.end_session("opaque-session").unwrap();
            assert!(matches!(w.receive(), Ok(Event::Ended { tokens: 2 })));
            w.unload().unwrap();
            assert!(matches!(
                w.receive(),
                Ok(Event::Unloaded { retained_bytes: 0 })
            ));
        }

        for kind in [
            "oversized",
            "wrong-id",
            "wrong-body",
            "duplicate-json",
            "truncated",
            "reincarnated",
        ] {
            let tail = match kind {
                "oversized" => [1u32.to_le_bytes(), (BODY_LIMIT as u32 + 1).to_le_bytes()].concat(),
                "wrong-id" => run_reply("foreign", 2, 2),
                "wrong-body" => frame(&json!({"id":"c5","ok":true}), &[0]),
                "duplicate-json" => {
                    let head = br#"{"id":"c5","ok":true,"ok":true}"#;
                    let mut out = [(head.len() as u32).to_le_bytes(), 16u32.to_le_bytes()].concat();
                    out.extend(head);
                    out
                }
                "truncated" => {
                    let mut bytes = run_reply("c5", 2, 2);
                    bytes.pop();
                    bytes
                }
                "reincarnated" => {
                    let (h, p) = reply(
                        "c5",
                        json!({"state":"idle","incarnation":"6649fc7bbb44e0fa","instance":"opaque-instance", "session":"opaque-session",
                        "session_cancelled":false,"tokens":0,"running":null}),
                        vec![],
                    );
                    frame(&h, &p)
                }
                _ => unreachable!(),
            };
            let mut w = worker(b.clone(), tail);
            open(&mut w, c.step.scope.clone());
            if kind == "reincarnated" {
                w.status(None).unwrap();
            } else {
                w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
                    .unwrap();
            }
            assert!(w.receive().is_err(), "{kind}");
            assert!(w.is_ambiguous());
            assert!(
                w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
                    .is_err()
            );
            if kind == "oversized" {
                assert_eq!(w.reader.position(), initial(&b).len() as u64 + 8);
            }
        }

        struct FailedWrite;
        impl Write for FailedWrite {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut w = Worker::new(
            Cursor::new(vec![]),
            FailedWrite,
            Approval {
                descriptor: descriptor_digest(&describe(&b)).unwrap(),
                boundary: b.clone(),
                engine_bytes_limit: 1000,
                payload_bytes_limit: 1024,
                first: false,
                last: false,
                vocabulary: 16,
            },
            FixtureMode::Simulation,
        )
        .unwrap();
        assert!(w.describe().is_err());
        assert!(w.is_ambiguous());
        assert!(w.describe().is_err());

        // The final prompt chunk already samples the first output token.
        for output_tokens in [1, 3] {
            let mut whole = b.clone();
            whole.key.workload.output_tokens = BoundedU32::new(output_tokens).unwrap();
            let tokens = TensorPattern {
                role: TensorHeaderTensorRole::TokenIds,
                dtype: TensorHeaderDtype::U32,
                shape: vec![Dimension::Tokens],
            };
            whole.inputs = vec![tokens.clone()];
            whole.outputs = vec![tokens];
            whole.output_tokens = OutputTokens::SampledOne;
            let mut tail = vec![];
            let (h, p) = reply("c5", json!({"rows":2,"position_end":2}), vec![]);
            tail.extend(frame(&h, &p));
            let (h, p) = reply(
                "c6",
                json!({"rows":2,"position_end":4,"token":5,"logit":0.25}),
                vec![0; 32],
            );
            tail.extend(frame(&h, &p));
            for n in 0..output_tokens - 1 {
                let (h, p) = reply(
                    &format!("c{}", n + 7),
                    json!({"rows":1,"position_end":n+5,"token":6,"logit":0.5}),
                    vec![],
                );
                tail.extend(frame(&h, &p));
            }
            let mut w = worker(whole.clone(), tail);
            open(&mut w, call(&whole, 0, 2).step.scope);
            let input = vec![[1u32.to_le_bytes(), 2u32.to_le_bytes()].concat()];
            let c = call(&whole, 0, 2);
            assert!(
                w.run_chunk("opaque-session", &c, &c.step, &input, true, false)
                    .is_err(),
                "early prompt sampling"
            );
            w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
                .unwrap();
            assert!(matches!(w.receive(), Ok(Event::Chunk { output: None, .. })));
            let mut c = call(&whole, 2, 2);
            c.step.scope.sequence = Decimal(1);
            assert!(
                w.run_chunk("opaque-session", &c, &c.step, &input, false, false)
                    .is_err(),
                "missing final prompt sampling"
            );
            w.run_chunk("opaque-session", &c, &c.step, &input, true, true)
                .unwrap();
            assert!(matches!(
                w.receive(),
                Ok(Event::Chunk {
                    output: Some(Output::Token {
                        token: 5,
                        logits: Some(_),
                        ..
                    }),
                    ..
                })
            ));
            for n in 0..output_tokens - 1 {
                let mut c = call(&whole, n + 4, 1);
                c.step.scope.sequence = Decimal(u64::from(n + 2));
                assert!(
                    w.run_chunk(
                        "opaque-session",
                        &c,
                        &c.step,
                        &[16u32.to_le_bytes().to_vec()],
                        true,
                        false
                    )
                    .is_err(),
                    "token outside vocabulary"
                );
                w.run_chunk(
                    "opaque-session",
                    &c,
                    &c.step,
                    &[5u32.to_le_bytes().to_vec()],
                    true,
                    false,
                )
                .unwrap();
                assert!(matches!(
                    w.receive(),
                    Ok(Event::Chunk {
                        output: Some(Output::Token {
                            token: 6,
                            logits: None,
                            ..
                        }),
                        ..
                    })
                ));
            }
            let mut c = call(&whole, output_tokens + 3, 1);
            c.step.scope.sequence = Decimal(u64::from(output_tokens + 1));
            assert!(
                w.run_chunk(
                    "opaque-session",
                    &c,
                    &c.step,
                    &[5u32.to_le_bytes().to_vec()],
                    true,
                    false
                )
                .is_err(),
                "excess output after final prompt token"
            );
            assert!(!w.is_ambiguous());
            assert!(String::from_utf8_lossy(&w.writer).contains("\"tokens\":[1,2]"));
        }

        // Provider's bounded reply history must not become a 256-token/session ceiling in Compute.
        let mut b = b;
        b.key.workload.context_tokens = BoundedU32::new(302).unwrap();
        b.key.workload.prompt_tokens = BoundedU32::new(1).unwrap();
        b.key.workload.output_tokens = BoundedU32::new(301).unwrap();
        b.key.workload.prefill_chunk_tokens = BoundedU32::new(1).unwrap();
        let tail = (0..301)
            .flat_map(|n| run_reply(&format!("c{}", n + 5), 1, n + 1))
            .collect();
        let mut w = worker(b.clone(), tail);
        open(&mut w, call(&b, 0, 1).step.scope);
        for n in 0..301 {
            let c = call(&b, n, 1);
            w.run_chunk(
                "opaque-session",
                &c,
                &c.step,
                &[vec![0; 4], vec![0; 4]],
                false,
                false,
            )
            .unwrap();
            assert!(matches!(w.receive(), Ok(Event::Chunk { .. })));
        }
        let c = call(&b, 301, 1);
        assert!(
            w.run_chunk(
                "opaque-session",
                &c,
                &c.step,
                &[vec![0; 4], vec![0; 4]],
                false,
                false
            )
            .is_err()
        );
    }
}
