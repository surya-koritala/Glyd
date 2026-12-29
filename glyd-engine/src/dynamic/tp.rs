//! A model's layers across the GPUs of one machine, every layer on all of them (tensor-parallel): each GPU holds a slice of the rows of every big matrix (a
//! `PackBuf` or an `ExpertStack` whose `tp_rows` is the whole matrix's rows), runs its slice's product and gathers the others' slices over the GPUs' links
//! (kernels/tp.cu), so that every GPU has the whole output; every other operation (norms, the router, the small matrices) every GPU runs itself, on the same
//! data. An attention whose key-value heads share out among the GPUs each runs for its own heads, their keys and values alone in its cache
//! (src/dynamic/heads.rs); any other every GPU runs whole. Each row of a product is the same sum as on one GPU, so a model gives one GPU's digits (the products' kernels as one GPU's choose them).
//! A split by layers (`split::Split`) has one GPU work at a time; here all of them read their weights at once.
//!
//! Each GPU has a thread of its own (`Tp`), its engine and its `Comm`, which the thread holds (`comm`): the products find it there, so no call between needs to
//! carry it.
//!
//! GPUs that do not reach each other directly (many GeForce cards: no peer access, #198) gather through the computer's memory: each GPU's staging and flags
//! are then pinned host memory every GPU maps (`Room::Host`), and the same kernels write and read it there over PCIe, a parity of a sender's room being
//! written while the receiver reads the other (double-buffered). A development build's GLYD_TP_HOST=1 asks for it where the GPUs do reach each other, or
//! are one GPU: what a check on a machine with one GPU runs (`tpcheck`).
//!
//! `--collectives nccl` gathers with NCCL in place of these kernels (src/nccl.rs): a communicator a channel, its id made by the first GPU's thread and given to
//! the others through the group.
//!
//! A step of several sequences is one pass for all their rows, on every GPU at once (`Cmd::Round`): each GPU's thread runs the step one GPU's scheduler runs
//! (src/dynamic/rows.rs), so a product, and the gather after it, is made once for the step's rows and not once a row, and one command a GPU carries the step.
//! What cannot run so (`Dyn::apart_across`) keeps a pass a sequence, decided for the whole group before its first request (`Tp::hold`).
//!
//! A group may span processes on several machines (src/dynamic/span/): each has the threads of its own GPUs, their places counted over all the machines', and gathers
//! with NCCL. The leader's process has a thread for each other machine too (`remote`), which a command goes to as to a GPU's, and which hands it over as a message;
//! the other machine's process gives it to its own GPUs' threads (`follow`). Its answers come back with no samples: every GPU has the logits whole, and the first
//! one's are read.

use super::span::{msg, Joined, Machine, Machines, Ties};
use super::wide::{Ask, Wide};
use super::{Opts, Stage};
use crate::dev::{Buf, Dev};
use crate::ffi::NcclId;
use crate::ffi::{err, Error, Kind, Result, Stream};
use crate::launch;
use crate::nccl::Communicator;
use crate::sched::{PrefillJob, Row, Sample, Samples};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// kernels/tp.cu's blocks a gather.
const BLOCKS: usize = 16;
/// A sender's room in a GPU's staging, a parity: a gather of more rows goes in pieces of as many rows as fit; a block's share of it.
const CAP: usize = 4 << 20;
const SUB: usize = CAP / BLOCKS;
/// kernels/tp.cu's tp_gather_ll: a block's words of a sender's room, a parity (4 of them a 16-byte vector), and the most a sender's slice of a gather of that
/// kind has (8 KB a block): a decode step's gathers take it, a prompt chunk's the regular one.
const LL_SUB: usize = 2048;
const LL_MAX: usize = BLOCKS * LL_SUB * 4;
/// Streams a GPU gathers on (each its own sequence of gathers): the engine's and the shared expert's beside it.
const CHANNELS: usize = 2;
/// The bytes a matrix has at least for its rows to be sliced (a smaller one every GPU holds whole: its product is shorter than a gather). A development build's
/// GLYD_TP_MIN_MB sets it.
const MIN_BYTES: usize = 16 << 20;
/// How long a GPU waits for another's slice (kernels/tp.cu's 10 s).
const WAIT: Duration = Duration::from_secs(10);
/// Of a group over machines: how long its GPUs have to come together at the start, and how long its threads have to end.
const MEET: Duration = Duration::from_secs(300);
const LEAVE: Duration = Duration::from_secs(15);

/// What the GPUs' threads share while they set up: the GPUs, and each one's staging and flags to tell the others.
pub struct Group {
    /// This process's GPUs, the place of the first among the group's, and how many the group has.
    devices: Vec<i32>,
    first: usize,
    n: usize,
    /// The machines the group is over, where it is over several.
    span: Option<Span>,
    /// This process's GPUs that joined the group and gathered right (`Comm::join`).
    met: std::sync::atomic::AtomicUsize,
    /// The staging and flags in the computer's memory (`Room::Host`): the GPUs do not all reach each other directly, or GLYD_TP_HOST=1 asks for it.
    host: bool,
    posted: Mutex<Vec<Option<[[u64; 3]; CHANNELS]>>>,
    barrier: Meet,
    /// Two places of the group on one GPU (a check on a machine with one): each gather waits for every place's thread to come to it first, as a place's
    /// allocation on that GPU waits for the other place's gather already spinning there.
    shared: bool,
    /// The ids of the group's NCCL communicators, a channel each, where it gathers with NCCL (`--collectives nccl`): the first GPU's thread makes them.
    nccl: Option<Mutex<Option<[NcclId; CHANNELS]>>>,
    /// Every GPU's place in them, which a failed one's thread stops (`fail`).
    joined: Mutex<Vec<Arc<crate::nccl::Handle>>>,
    /// When a GPU's thread first answered the command being run with an error, and the error's words.
    failed: Mutex<Option<(Instant, String)>>,
    /// What the GPUs' engines share beyond the gathers, made by the first that asks (`Comm::shared`): the expert cache's host tier and plans.
    extra: Mutex<Option<Arc<dyn std::any::Any + Send + Sync>>>,
    /// Each GPU holds whole experts (`--wide-experts`), and not a slice of the rows of every one.
    wide: Option<Arc<Wide>>,
}

/// A group over several machines, as one of their processes holds it: what ties them together, and each machine's GPUs, the leader's first.
struct Span {
    ties: Arc<Ties>,
    counts: Vec<usize>,
}

impl Group {
    pub fn new(devices: &[i32]) -> Arc<Group> {
        Group::over(devices, None, None)
    }

    /// The group whose GPUs on this computer are `devices`; `span`: this machine's place among the machines it is over, and the ids of its NCCL communicators.
    /// `wide`: how the GPUs hold whole experts, where they do.
    fn over(devices: &[i32], span: Option<(Span, usize, [NcclId; CHANNELS])>, wide: Option<Ask>) -> Arc<Group> {
        let (span, first, n, nccl) = match span {
            Some((s, machine, ids)) => {
                let (first, n) = (s.counts[..machine].iter().sum(), s.counts.iter().sum());
                (Some(s), first, n, Some(Mutex::new(Some(ids))))
            }
            None => (None, 0, devices.len(), crate::nccl::asked().then(|| Mutex::new(None))),
        };
        let shared = devices.iter().enumerate().any(|(i, d)| devices[..i].contains(d));
        let host = !reach(devices) || crate::tune!("GLYD_TP_HOST").is_some_and(|v| v == "1");
        Arc::new(Group {
            devices: devices.to_vec(),
            first,
            n,
            span,
            met: Default::default(),
            host,
            posted: Mutex::new(vec![None; devices.len()]),
            barrier: Meet::new(devices.len()),
            shared,
            nccl,
            joined: Mutex::new(Vec::new()),
            failed: Mutex::new(None),
            extra: Mutex::new(None),
            wide: wide.map(Wide::new),
        })
    }

    /// How the GPUs gather, in words.
    pub fn gathers(&self) -> String {
        match (&self.nccl, crate::nccl::lib()) {
            (Some(_), Ok(l)) => format!("by NCCL {}", l.version),
            _ if self.host => "through the computer's memory".into(),
            _ => "over their direct links".into(),
        }
    }

    /// The GPU at place `k` of the group, in words.
    fn name(&self, k: usize) -> String {
        let Some(s) = &self.span else { return format!("GPU {}", self.devices.get(k).copied().unwrap_or(-1)) };
        let mut at = k;
        for (m, &n) in s.counts.iter().enumerate() {
            if at < n {
                return format!("GPU {at} of machine {m}");
            }
            at -= n;
        }
        format!("GPU {k}")
    }

    /// An error where the group is over machines and has ended: one after which this process serves nothing more.
    fn lost(&self) -> Result<()> {
        match self.span.as_ref().and_then(|s| s.ties.lost()) {
            Some(why) => {
                let experts = self.wide.as_ref().map_or(String::new(), |w| w.lost_words());
                Err(Error::of(Kind::Device { status: 719, sticky: true }, format!("the group of machines ended: {why}{experts} (719)")))
            }
            None => Ok(()),
        }
    }

    /// This process's GPU `rank`'s place in each of the group's communicators (`Comm::join`, every GPU's thread at once).
    fn communicators(&self, rank: usize) -> Result<Vec<Communicator>> {
        let Some(ids) = &self.nccl else { return Ok(Vec::new()) };
        if self.shared {
            return err("NCCL takes a GPU once in a group, and one is named twice");
        }
        let poisoned = || Error("the GPUs' group is poisoned".into());
        // (a group over machines was given them)
        if rank == 0 && self.span.is_none() {
            let lib = crate::nccl::lib()?;
            *ids.lock().map_err(|_| poisoned())? = Some([lib.id()?, lib.id()?]);
        }
        // (every thread is here before any joins: NCCL waits for all of a communicator's GPUs, and one that failed before would have it wait for ever)
        self.barrier.wait()?;
        let ids = ids.lock().map_err(|_| poisoned())?.ok_or_else(|| Error("the group's NCCL ids were not made".into()))?;
        let mut out = Vec::new();
        for id in ids {
            let c = Communicator::join(id, self.n, self.first + rank)?;
            self.joined.lock().map_err(|_| poisoned())?.push(c.handle());
            out.push(c);
        }
        Ok(out)
    }

    /// An answer that is an error is remembered, the first of a command's.
    fn note(&self, out: &Out) {
        if let (Some(e), Ok(mut f)) = (out.failure(), self.failed.lock()) {
            f.get_or_insert_with(|| (Instant::now(), e.msg.clone()));
        }
    }

    /// A GPU's thread of the group has failed: every wait of the others' (now or later) fails too, instead of waiting for it.
    pub fn fail(&self) {
        self.barrier.fail();
        self.stop();
    }

    /// NCCL's own waits have no end: a GPU that waits for a failed one's slice goes on from here, and every later gather of the group is an error.
    fn stop(&self) {
        let joined = self.joined.lock().map(|j| j.clone()).unwrap_or_default();
        // (over machines the others may be past stopping theirs: nothing here waits for it)
        if self.span.is_some() {
            joined.into_iter().for_each(|h| drop(std::thread::Builder::new().spawn(move || h.stop())));
            return;
        }
        // (each in a thread of its own: stopping one waits until the group's others are being stopped too)
        std::thread::scope(|s| joined.iter().for_each(|h| drop(s.spawn(|| h.stop()))));
    }
}

/// Where a GPU's staging and flags are: its own memory, which the others write over their direct links (peer access), or pinned host memory every GPU of
/// the group maps, which they write over PCIe (the GPUs do not reach each other directly).
enum Room {
    Dev(Buf),
    Host(crate::dev::Pinned),
}

impl Room {
    /// `bytes` zeroed, where the group's staging is (`Group::host`).
    fn new(host: bool, bytes: usize) -> Result<Room> {
        Ok(if host { Room::Host(crate::dev::Pinned::shared(bytes)?) } else { Room::Dev(Buf::zeroed(bytes)?) })
    }

    /// The address every GPU of the group writes it at (the host memory's: unified addressing gives it one for every GPU).
    fn ptr(&self) -> u64 {
        match self {
            Room::Dev(b) => b.ptr,
            Room::Host(p) => p.ptr as u64,
        }
    }
}

/// A barrier that one failed thread breaks for all: (the threads come so far, the round, broken) and its condition.
struct Meet {
    n: usize,
    state: Mutex<(usize, u64, bool)>,
    cv: Condvar,
}

impl Meet {
    fn new(n: usize) -> Meet {
        Meet { n, state: Mutex::new((0, 0, false)), cv: Condvar::new() }
    }

    fn wait(&self) -> Result<()> {
        let broken = || Error("another GPU's thread of the group failed".into());
        let mut g = self.state.lock().map_err(|_| broken())?;
        if g.2 {
            return Err(broken());
        }
        let round = g.1;
        g.0 += 1;
        if g.0 == self.n {
            (g.0, g.1) = (0, round + 1);
            self.cv.notify_all();
            return Ok(());
        }
        while g.1 == round && !g.2 {
            g = self.cv.wait(g).map_err(|_| broken())?;
        }
        if g.1 == round {
            Err(broken())
        } else {
            Ok(())
        }
    }

    fn fail(&self) {
        if let Ok(mut g) = self.state.lock() {
            g.2 = true;
        }
        self.cv.notify_all();
    }
}

/// A stream's gathers: the staging and flags the other GPUs write, the sequence of this GPU's, the table of every GPU's staging and flags, the room for this
/// GPU's slice of a product.
struct Chan {
    _stage: Room,
    flags: Room,
    _ll: Room,
    ctr: Buf,
    tab: Buf,
    temp: RefCell<(Buf, Vec<Buf>)>,
    /// Room for every GPU's slices as NCCL gives them (`Comm::by_nccl`), kept as `temp`'s.
    all: RefCell<(Buf, Vec<Buf>)>,
}

/// The first `bytes` of a buffer that grows where it is too small; one outgrown is kept, as a captured graph may name it.
fn grown(b: &RefCell<(Buf, Vec<Buf>)>, bytes: usize) -> Result<u64> {
    let mut t = b.borrow_mut();
    if t.0.bytes < bytes {
        let old = std::mem::replace(&mut t.0, Buf::new(bytes.next_multiple_of(1 << 20))?);
        t.1.push(old);
    }
    Ok(t.0.ptr)
}

/// This GPU's place among the GPUs of a group, and what it gathers with.
pub struct Comm {
    pub rank: usize,
    pub n: usize,
    group: Arc<Group>,
    gather: crate::kt::tp_gather,
    gather_ll: Option<crate::kt::tp_gather_ll>,
    spread: crate::kt::tp_spread,
    rows: crate::kt::tp_rows,
    /// This GPU in the group's NCCL communicators, a channel each (none: the group gathers with its own kernels).
    nccl: Vec<Communicator>,
    ch: Vec<Chan>,
    streams: RefCell<Vec<Stream>>,
    min_bytes: usize,
    /// One GPU loaded as the first of `n` would be, its gathers left out (`emulated`, a development build's GLYD_TP_EMULATE): the y buffers seen.
    emulated: bool,
    seen: RefCell<std::collections::HashSet<u64>>,
}

thread_local! {
    static CURRENT: RefCell<Option<Rc<Comm>>> = const { RefCell::new(None) };
}

/// The first GPU's gathers so far (every GPU of a group makes the same): `bench` counts a step's, the formula of src/ceiling.rs is checked by them.
pub static GATHERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The passes of the model so far, eager or replayed, on one GPU or a group's first: `check` and `bench` count a step's.
pub static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A pass begun on this thread's GPU (`Dyn::embed`), counted (`PASSES`).
pub(super) fn pass_begun() {
    if comm().is_none_or(|c| c.rank == 0) {
        PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether every GPU of `devices` can write to every other directly (peer access), as the layers across GPUs need.
pub fn reach(devices: &[i32]) -> bool {
    devices.iter().all(|&a| devices.iter().filter(|&&b| b != a).all(|&b| crate::dev::can_reach(a, b)))
}

/// The group this thread's GPU is in (None: a GPU on its own).
pub fn comm() -> Option<Rc<Comm>> {
    CURRENT.with(|c| c.borrow().clone())
}

impl Comm {
    /// This thread's GPU (`dev`, current) joins the group as `rank` of this process's GPUs: it can reach every other GPU of the group (peer access; two places on one GPU share its
    /// memory), makes its staging and flags, and waits for the others' to make its table of them. Every GPU of the group calls it at once.
    pub fn join(g: &Arc<Group>, rank: usize, dev: &Dev) -> Result<Rc<Comm>> {
        let n = g.n;
        // (GPUs that reach each other write each other's staging directly; others gather through the computer's memory, which needs no peer access)
        if !g.host && g.nccl.is_none() {
            for &peer in g.devices.iter().filter(|&&p| p != dev.ordinal) {
                dev.reach_peer(peer).map_err(|e| Error(format!("{}: the layers across GPUs need it", e.msg)))?;
            }
        }
        dev.make_current()?;
        let nccl = g.communicators(rank)?;
        let mut ch = Vec::new();
        for _ in 0..CHANNELS {
            // (NCCL has rooms of its own)
            let room = |bytes: usize| if g.nccl.is_some() { Room::new(false, 16) } else { Room::new(g.host, bytes) };
            ch.push(Chan {
                _stage: room(2 * n * CAP)?,
                flags: room(n * BLOCKS * 4)?,
                _ll: room(2 * n * BLOCKS * LL_SUB * 8)?,
                ctr: Buf::zeroed(BLOCKS * 4)?,
                tab: Buf::new(3 * n * 8)?,
                temp: RefCell::new((Buf::new(16)?, Vec::new())),
                all: RefCell::new((Buf::new(16)?, Vec::new())),
            });
        }
        let mine: [[u64; 3]; CHANNELS] = std::array::from_fn(|c| [ch[c]._stage.ptr(), ch[c].flags.ptr(), ch[c]._ll.ptr()]);
        g.posted.lock().map_err(|_| Error("the GPUs' group is poisoned".into()))?[rank] = Some(mine);
        g.barrier.wait()?;
        let all = g.posted.lock().map_err(|_| Error("the GPUs' group is poisoned".into()))?.clone();
        for (c, chan) in ch.iter().enumerate() {
            let mut tab = vec![0u64; 3 * n];
            for (q, p) in all.iter().enumerate() {
                let p = p.ok_or_else(|| Error(format!("GPU {q} of the group did not set up")))?;
                (tab[q], tab[n + q], tab[2 * n + q]) = (p[c][0], p[c][1], p[c][2]);
            }
            chan.tab.write(0, &tab)?;
        }
        let min_bytes = crate::tune!("GLYD_TP_MIN_MB").and_then(|v| v.parse::<usize>().ok()).map_or(MIN_BYTES, |m| m << 20);
        // (GLYD_TP_LL=0 in a development build: every gather the regular kind, to compare)
        let ll = crate::tune!("GLYD_TP_LL").is_none_or(|v| v != "0");
        let gather_ll = if ll { Some(dev.typed::<crate::kt::tp_gather_ll>()?) } else { None };
        let c = Rc::new(Comm {
            rank: g.first + rank,
            n,
            group: g.clone(),
            gather: dev.typed()?,
            gather_ll,
            spread: dev.typed()?,
            rows: dev.typed()?,
            nccl,
            ch,
            streams: RefCell::new(Vec::new()),
            min_bytes,
            emulated: false,
            seen: RefCell::new(Default::default()),
        });
        c.check(dev)?;
        g.met.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(c)
    }

    /// This GPU (`dev`) as the first of `n` GPUs would load and run a model, alone: each sliced product its slice's alone, its gathers left out, the
    /// outputs not the model's. What a GPU of a group runs, timed on one (tpbench --one with GLYD_TP_EMULATE=N; docs/ceiling.md).
    pub fn emulated(n: usize, dev: &Dev) -> Result<Rc<Comm>> {
        let g = Group::new(&[dev.ordinal]);
        let mut c = Comm::join(&g, 0, dev)?;
        let m = Rc::get_mut(&mut c).ok_or_else(|| Error("an emulated group shared".into()))?;
        (m.n, m.emulated) = (n, true);
        Ok(c)
    }

    /// Two gathers of known values once at the start, one of each kind: some machines' GPU-to-GPU writes arrive wrong (docs: a cloud's multi-GPU machines),
    /// and every product after would be wrong with them.
    fn check(&self, dev: &Dev) -> Result<()> {
        let word = |q: usize, i: usize| ((q * 7919 + i * 31 + 1) & 0xffff) as u16;
        for sl in [64, LL_MAX / 2 + 64] {
            let x = Buf::new(sl * 2)?;
            x.write(0, &(0..sl).map(|i| word(self.rank, i)).collect::<Vec<u16>>())?;
            let y = Buf::zeroed(self.n * sl * 2)?;
            // SAFETY: both buffers live on this GPU, of these sizes; every GPU of the group makes the same two gathers.
            unsafe { self.gather(dev.stream, x.ptr, 1, sl, y.ptr, self.n * sl)? };
            dev.sync()?;
            let mut got = vec![0u16; self.n * sl];
            y.read(0, &mut got)?;
            if let Some(q) = (0..self.n).find(|&q| (0..sl).any(|i| got[q * sl + i] != word(q, i))) {
                return err(format!(
                    "{} reads what {} wrote to it wrong: the GPUs' writes to each other ({}) do not arrive intact {}",
                    self.group.name(self.rank),
                    self.group.name(q),
                    self.group.gathers(),
                    if self.group.span.is_some() { "between these machines" } else { "on this machine" }
                ));
            }
        }
        // (the engine's streams take the channels from the first again: every GPU made these gathers on the first, in the same turn)
        self.streams.borrow_mut().clear();
        Ok(())
    }

    /// The one `T` of the group: made by the first GPU's thread that asks, the same for every other.
    pub fn shared<T: std::any::Any + Send + Sync>(&self, make: impl FnOnce() -> T) -> Result<Arc<T>> {
        let mut x = self.group.extra.lock().map_err(|_| Error("the GPUs' group is poisoned".into()))?;
        let any = x.get_or_insert_with(|| Arc::new(make()) as Arc<dyn std::any::Any + Send + Sync>).clone();
        any.downcast::<T>().map_err(|_| Error("the GPUs' group shares something else".into()))
    }

    /// A command's answer, or what went wrong in the gathers of it that no call said (NCCL's own); a failure's time is kept for `Tp::all`.
    fn told(&self, out: Out) -> Out {
        let out = match (out.failure(), self.nccl.iter().try_for_each(Communicator::failed)) {
            (None, Err(e)) => Out::Done(Err(e)),
            _ => out,
        };
        self.group.note(&out);
        out
    }

    /// Every GPU's thread of the group comes here before any goes on: the engines are made before the first pass (whose gathers would otherwise spin on a
    /// GPU for as long as the slowest load takes, past kernels/tp.cu's 10 s).
    pub fn barrier(&self) -> Result<()> {
        self.group.barrier.wait()
    }

    /// Whether a matrix [rows, cols] (bf16) is held as slices of its rows: big enough, and rows in whole blocks of 64 for each GPU.
    pub fn slices(&self, rows: usize, cols: usize) -> bool {
        self.slicer().slices(rows, cols)
    }

    /// This GPU's rows of a matrix of `rows`: the first and how many.
    pub fn rows(&self, rows: usize) -> (usize, usize) {
        self.slicer().rows(rows)
    }

    /// Whether an expert cache runs across the group (`shared`: its host tier and plans are all the GPUs' engines share).
    pub(super) fn caches(&self) -> bool {
        self.group.extra.lock().is_ok_and(|x| x.is_some())
    }

    /// The group's places on this GPU: one, or as many as a check names it.
    pub(super) fn places_here(&self) -> u64 {
        let here = self.group.devices.get(self.rank - self.group.first);
        self.group.devices.iter().filter(|&d| Some(d) == here).count().max(1) as u64
    }

    /// How the group's GPUs hold whole experts, where they do.
    pub(super) fn wide(&self) -> Option<Arc<Wide>> {
        self.group.wide.clone()
    }

    /// The machine each of the group's GPUs is in.
    pub(super) fn machines(&self) -> Vec<usize> {
        match &self.group.span {
            Some(s) => s.counts.iter().enumerate().flat_map(|(m, &n)| std::iter::repeat_n(m, n)).collect(),
            None => vec![0; self.n],
        }
    }

    /// `rows` rows of `bytes` bytes copied on this GPU on stream `s`: from a buffer and a list of its rows to a buffer and a list of its rows (int32 on the device; 0: in order).
    ///
    /// # Safety
    /// The buffers are live device buffers on this GPU that hold the rows the lists name, 16-byte aligned, and do not overlap.
    pub(super) unsafe fn copy_rows(&self, s: Stream, src: (u64, u64), dst: (u64, u64), rows: usize, bytes: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let blocks = (rows * bytes / 16).div_ceil(256).clamp(1, 4096) as u32;
        launch!(self.rows, [blocks, 1, 1], [256, 1, 1], s; src.0, src.1, dst.0, dst.1, rows as i32, (bytes / 16) as i32)
    }

    /// The same answers as plain data, for a loader's other threads.
    pub fn slicer(&self) -> Slicer {
        Slicer { rank: self.rank, n: self.n, min_bytes: self.min_bytes }
    }

    /// The channel of stream `s`: the streams take the channels in the order they first gather, the same on every GPU.
    fn chan(&self, s: Stream) -> Result<&Chan> {
        let mut st = self.streams.borrow_mut();
        let i = match st.iter().position(|x| x.0 == s.0) {
            Some(i) => i,
            None => {
                st.push(s);
                st.len() - 1
            }
        };
        self.ch.get(i).ok_or_else(|| Error(format!("gathers on {} streams: {CHANNELS} are set up", i + 1)))
    }

    /// Room for `bytes` of this GPU's slice of a product on stream `s` (grown where too small; a buffer outgrown is kept, as a captured graph may name it).
    pub fn temp(&self, s: Stream, bytes: usize) -> Result<u64> {
        grown(&self.chan(s)?.temp, bytes)
    }

    /// `gather` by NCCL's communicator `nc` of channel `c`: one row goes where it belongs at once, the GPUs' slices of it being side by side there; more rows come
    /// a GPU's after another's, and are put into y's rows from there (kernels/tp.cu tp_spread).
    ///
    /// # Safety
    /// As `gather`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn by_nccl(&self, nc: &Communicator, c: &Chan, s: Stream, x: u64, m: usize, sl: usize, y: u64, ld: usize) -> Result<()> {
        let bytes = m * sl * 2;
        if m == 1 {
            // SAFETY: the caller's buffers.
            return unsafe { nc.all_gather(s, x, y, bytes) };
        }
        let all = grown(&c.all, self.n * bytes)?;
        // SAFETY: the caller's x; `all` has room for every GPU's.
        unsafe { nc.all_gather(s, x, all, bytes)? };
        let blocks = (self.n * bytes / 16).div_ceil(256).clamp(1, 4096) as u32;
        launch!(self.spread, [blocks, 1, 1], [256, 1, 1], s; all, m as i32, (sl / 8) as i32, y, (ld / 8) as i64, self.n as i32)
    }

    /// y [m, n sl] (rows `ld` values apart) of every GPU's slice x [m, sl] (this one's here), on stream `s`: this GPU's columns rank sl on.
    ///
    /// # Safety
    /// x and y are live device buffers of those sizes, 16-byte aligned, on this GPU; every GPU of the group gathers the same shape on its stream in turn.
    pub unsafe fn gather(&self, s: Stream, x: u64, m: usize, sl: usize, y: u64, ld: usize) -> Result<()> {
        // (one GPU as the first of n: no gather; an output buffer zeroed the first time it comes, so the next operations read finite values)
        if self.emulated {
            if self.seen.borrow_mut().insert(y) {
                crate::dev::memset_async(y, 0, m * ld * 2, s)?;
            }
            return Ok(());
        }
        if !sl.is_multiple_of(8) || !ld.is_multiple_of(8) || !x.is_multiple_of(16) || !y.is_multiple_of(16) || ld < self.n * sl {
            return err(format!("a gather of slices of {sl} into rows of {ld} at {x:#x} and {y:#x}: widths of 8s, 16-byte aligned"));
        }
        let c = self.chan(s)?;
        if self.group.shared {
            self.barrier()?;
        }
        if self.rank == 0 {
            GATHERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(i) = self.streams.borrow().iter().position(|x| x.0 == s.0).filter(|&i| i < self.nccl.len()) {
            // SAFETY: the caller's buffers, of the sizes checked above.
            return unsafe { self.by_nccl(&self.nccl[i], c, s, x, m, sl, y, ld) };
        }
        // (a piece of rows a call, the blocks as many as its vectors take of a block's region: SUB bytes each)
        let piece = (CAP / (sl * 2)).max(1);
        let mut r0 = 0;
        while r0 < m {
            let rn = piece.min(m - r0);
            let (xs, ys) = (x + (r0 * sl * 2) as u64, y + (r0 * ld * 2) as u64);
            let bytes = rn * sl * 2;
            match &self.gather_ll {
                Some(k) if bytes <= LL_MAX => {
                    let blocks = bytes.div_ceil(LL_SUB * 4).clamp(1, BLOCKS) as u32;
                    launch!(k, [blocks, 1, 1], [256, 1, 1], s; xs, rn as i32, (sl / 8) as i32, ys, (ld / 8) as i64, self.rank as i32, self.n as i32, c.tab.ptr, c.ctr.ptr, LL_SUB as i64)?;
                }
                _ => {
                    let blocks = bytes.div_ceil(SUB).clamp(1, BLOCKS) as u32;
                    launch!(self.gather, [blocks, 1, 1], [256, 1, 1], s; xs, rn as i32, (sl / 8) as i32, ys, (ld / 8) as i64, self.rank as i32, self.n as i32, c.tab.ptr, c.flags.ptr(), c.ctr.ptr, (SUB / 16) as i64)?;
                }
            }
            r0 += rn;
        }
        Ok(())
    }
}

/// What slices a GPU of a group holds (`Comm::slices`, `Comm::rows`), as plain data.
#[derive(Clone, Copy, Debug)]
pub struct Slicer {
    pub rank: usize,
    pub n: usize,
    pub(super) min_bytes: usize,
}

impl Slicer {
    /// The slicing of `n` GPUs as a model's load makes it (the formula of src/ceiling.rs asks).
    pub fn of(n: usize) -> Slicer {
        let min_bytes = crate::tune!("GLYD_TP_MIN_MB").and_then(|v| v.parse::<usize>().ok()).map_or(MIN_BYTES, |m| m << 20);
        Slicer { rank: 0, n, min_bytes }
    }

    pub fn slices(&self, rows: usize, cols: usize) -> bool {
        self.n > 1 && rows.is_multiple_of(64 * self.n) && rows * cols * 2 >= self.min_bytes
    }

    pub fn rows(&self, rows: usize) -> (usize, usize) {
        let k = rows / self.n;
        (self.rank * k, k)
    }
}

/// The slicer of this thread's group, if it is one's.
pub fn slicer() -> Option<Slicer> {
    comm().map(|c| c.slicer())
}

/// What the scheduler asks of a step that is one pass for all its sequences' rows, as each GPU's engine answers it (`ModelStep`) once its room is made
/// (`Cmd::Together`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    /// The sequences a GPU holds, and the rows of a pass.
    pub seqs: usize,
    pub chunk: usize,
    /// `ModelStep::prefill_rows`, `prefill_together`, `prefill_shared` and `one_step`.
    pub prompts: usize,
    pub short: usize,
    pub shared: usize,
    pub one_step: bool,
    /// The most rows a step of rows that decode replays a graph of (0: such steps run eager), the same on every GPU: a graph pads its rows, and the GPUs' gathers
    /// are to be of as many (`Tp::hold`).
    pub graphs: usize,
}

/// A step as the GPUs' threads are told it: a token of each sequence that decodes (its slot, the token, its place), and prompts' chunks beside them (the slot, the
/// first token's place, the tokens, whether the token after them is wanted). One, shared by every GPU's command.
pub(super) struct Batch {
    pub rows: Vec<(i32, u32, usize)>,
    pub chunks: Vec<(i32, usize, Vec<u32>, bool)>,
}

impl Batch {
    fn of(rows: &[Row], jobs: &[PrefillJob]) -> Batch {
        Batch {
            rows: rows.iter().map(|r| (slot_of(r.pages) as i32, r.token, r.pos)).collect(),
            chunks: jobs.iter().map(|j| (slot_of(j.pages) as i32, j.start, j.tokens.to_vec(), j.last)).collect(),
        }
    }

    /// Each sequence of the step: its slot, the tokens it holds before the step and after it.
    fn spans(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let rows = self.rows.iter().map(|r| (r.0 as usize, r.2, r.2 + 1));
        rows.chain(self.chunks.iter().map(|c| (c.0 as usize, c.1, c.1 + c.2.len())))
    }

    /// The step on this GPU's engine, as one GPU's scheduler has it run: room for its tokens (the pools hold every sequence whole, `Dyn::serve_across`, so no GPU
    /// is short of it where another is not), then the engine's own step.
    fn run(&self, e: &mut super::Dyn) -> Result<Samples> {
        use crate::sched::ModelStep;
        for (slot, _, upto) in self.spans() {
            if !e.grow(slot as i32, upto)? {
                return err(format!("the pools of keys and values hold no block for token {upto} of sequence {slot}"));
            }
        }
        let rows: Vec<Row> = self.rows.iter().map(|(slot, token, pos)| Row::new(*token, *pos, std::slice::from_ref(slot))).collect();
        let jobs: Vec<PrefillJob> = self
            .chunks
            .iter()
            .map(|(slot, start, tokens, last)| PrefillJob { pages: std::slice::from_ref(slot), start: *start, tokens, last: *last })
            .collect();
        let l = e.launch(&rows, &jobs)?;
        e.finish(l)
    }
}

/// A slot step's sequence: its slot, the one page it names.
fn slot_of(pages: &[i32]) -> usize {
    pages.first().map_or(0, |&p| p.max(0) as usize)
}

pub(super) enum Cmd {
    Reset,
    /// Sequence `slot` empty again (its tokens none, its states zeroed).
    ResetSlot(usize),
    /// Room for the head's rows of a step of `n` sequences, then why the step is to be a pass a sequence on this GPU, if it is (`Dyn::apart_across`).
    Apart(usize),
    /// Room for `n` sequences whose steps are one pass, as one GPU's engine makes it (`Dyn::serve_across`).
    Together(usize),
    /// Steps of several rows run eager from here on (`Dyn::rows_eager_only`): a GPU of the group could not capture their graphs.
    Eager,
    /// A step in one pass: its rows that decode and the prompts' chunks beside them.
    Round(Arc<Batch>),
    /// Room for `n` sequences whose steps are a pass each (`Dyn::set_head_rows`, `Dyn::add_seqs`), as a split's stages make it (`split::Cmd::Seqs`).
    Seqs(usize),
    /// Rows of sequence `slot` through the model (`split::stage_job`), where a step is a pass a sequence: a prompt's chunk where `chunk`, the head on its last
    /// row where `head`, that row kept at row `keep` of the head's (a step of several sequences' rows).
    Rows {
        slot: usize,
        tokens: Vec<u32>,
        at: usize,
        head: bool,
        chunk: bool,
        keep: Option<usize>,
    },
    /// The head rows are a step's `n` rows (their candidates and sums made afresh when asked).
    Fresh(usize),
    /// Whether the engine can hold more sequences than one (no draft of its own, no operation that keeps a sequence's data outside its rings and states).
    Many,
    Prefill(Vec<u32>),
    Step(u32),
    Logits,
    Logprob(f32),
    Describe,
    /// A question of the last pass's head rows, answered on the first GPU's engine as one GPU's step answers it (`split::RowAsk`).
    Row(super::split::RowAsk),
    /// Exact replies: whether this GPU's part is held the batched way (`Dyn::exact_part`), and the way every GPU takes (`Dyn::take_exact_part`).
    ExactPart,
    TakeExact(bool),
}

pub(super) enum Out {
    Done(Result<()>),
    Sample(Result<Sample>),
    Passed(Result<Option<Sample>>),
    Stepped(Result<Samples>),
    Apart(Result<Option<String>>),
    Shape(Result<Shape>),
    Flag(bool),
    Logits(Result<Vec<f32>>),
    Logprob(Result<f32>),
    Text(String),
    Row(super::split::RowGot),
}

impl Out {
    pub fn failure(&self) -> Option<&Error> {
        match self {
            Out::Done(Err(e)) | Out::Sample(Err(e)) | Out::Logits(Err(e)) | Out::Logprob(Err(e)) | Out::Passed(Err(e)) => Some(e),
            Out::Stepped(Err(e)) | Out::Apart(Err(e)) | Out::Shape(Err(e)) => Some(e),
            _ => None,
        }
    }
}

/// A GPU's thread, or another machine's (`remote`): each command it takes is answered once a GPU, `gpus` times.
struct Worker {
    tx: Option<Sender<Cmd>>,
    rx: Receiver<Out>,
    h: Option<std::thread::JoinHandle<()>>,
    gpus: usize,
}

/// A model with every layer on each of `devices`, a thread each: every command goes to all of them, and the first one's answer is the model's.
///
/// It holds several sequences where the scheduler asks for them (#614, `ModelStep::slots`): each GPU's engine holds each sequence's keys and values (of its own
/// heads where they share out among the GPUs, src/dynamic/heads.rs, else whole) and its states. A step of them is one pass (`Cmd::Round`), which every GPU runs as
/// one GPU runs it alone, the decision of it the same on all: the same rows in the same order, so their gathers meet, each once for all the rows. A reply is then
/// what one GPU's scheduler gives beside the same requests.
///
/// Where a GPU says why that cannot be (`Dyn::apart_across`), the whole group keeps a pass a sequence, as a split's stages do: a pass names its sequence
/// (`Dyn::select`), the last row's first, the head's row of each kept at its place among the step's rows, and each sequence's reply is its reply alone.
pub struct Tp {
    w: Vec<Worker>,
    /// Tokens in the cache of sequence 0 (a reply alone's, `prefill` and `step`).
    n: usize,
    /// The tokens of each other sequence the GPUs hold (`Cmd::Seqs`): sequence k's at k - 1.
    more: Vec<usize>,
    /// The sequences the plan holds (`Gen::take_plan`): the scheduler's step holds no more (none: a check's, as many as it asks).
    pub planned: Option<usize>,
    /// The engines can hold more sequences than one (`Cmd::Many`).
    many: bool,
    /// A step of several sequences is one pass, of this shape (`hold`); None: a pass a sequence, and where the group holds several, why.
    together: Option<Shape>,
    apart: Option<String>,
    chunk: usize,
    ctx: usize,
    eos: Vec<i64>,
    group: Arc<Group>,
}

fn gone() -> Error {
    Error("a GPU's thread of the group ended".into())
}

/// `gone`, and a group over machines over with it.
fn dead(g: &Group) -> Error {
    if let Some(s) = &g.span {
        s.ties.lose("a GPU's thread of it ended");
    }
    g.lost().err().unwrap_or_else(gone)
}

/// Every GPU's load answered (each thread's first answer); the first error that is not another's failure is the one told, once every thread has ended: those
/// whose own load went well free their engines first, where a caller that goes on (a refused model's process ends at once) would take the GPU from under them.
fn loaded(w: &mut [Worker]) -> Result<()> {
    let mut errs = Vec::new();
    for wk in w.iter() {
        match wk.rx.recv() {
            Ok(Out::Done(Ok(()))) => {}
            Ok(Out::Done(Err(e))) => errs.push(e),
            _ => errs.push(gone()),
        }
    }
    if errs.is_empty() {
        return Ok(());
    }
    end(w);
    let pick = errs.iter().position(|e| !e.msg.contains("another GPU's thread")).unwrap_or(0);
    Err(errs.swap_remove(pick))
}

/// The threads told to end, all at once, then waited for: each frees its engine.
fn end(w: &mut [Worker]) {
    for wk in w.iter_mut() {
        wk.tx = None;
    }
    for wk in w.iter_mut() {
        if let Some(h) = wk.h.take() {
            let _ = h.join();
        }
    }
}

/// A thread for each of `devices`, this process's GPUs of the group `g`, that makes its engine (`make`), says how that went, and runs the commands it is told.
fn threads(nl: usize, devices: &[i32], o: &Opts, make: &super::split::MakeStage, g: &Arc<Group>) -> Result<Vec<Worker>> {
    let mut w = Vec::new();
    for (rank, &device) in devices.iter().enumerate() {
        let (tx, crx) = channel::<Cmd>();
        let (otx, rx) = channel::<Out>();
        let (make, mut o, g) = (make.clone(), o.clone(), g.clone());
        o.device = device;
        let h = std::thread::Builder::new()
            .name(format!("glyd-gpu-{rank}"))
            .spawn(move || {
                let made = Dev::new(device).and_then(|dev| Comm::join(&g, rank, &dev)).and_then(|c| {
                    CURRENT.with(|x| *x.borrow_mut() = Some(c));
                    make(Stage::whole(nl), &o)
                });
                let mut e = match made {
                    Ok(e) => e,
                    Err(x) => {
                        // (the others' waits for this one fail rather than wait)
                        g.fail();
                        // (its place in the group is freed here, its context current: not as the thread's own storage ends)
                        CURRENT.with(|x| *x.borrow_mut() = None);
                        let _ = otx.send(Out::Done(Err(x)));
                        return;
                    }
                };
                let _ = otx.send(Out::Done(Ok(())));
                let group = comm();
                while let Ok(c) = crx.recv() {
                    let out = match c {
                        Cmd::Reset => Out::Done(e.select(0).and_then(|_| e.reset())),
                        // (a sequence in the pools gives its blocks back, as one GPU's scheduler has it do)
                        Cmd::ResetSlot(slot) if e.paged.is_some() => Out::Done(crate::sched::ModelStep::release(&mut e, &[slot as i32])),
                        Cmd::ResetSlot(slot) => Out::Done(e.select(slot).and_then(|_| e.reset())),
                        Cmd::Apart(n) => Out::Apart(e.set_head_rows(n).and_then(|_| e.apart_across(n))),
                        Cmd::Together(n) => Out::Shape(e.serve_across(n)),
                        Cmd::Eager => Out::Done(e.rows_eager_only()),
                        Cmd::Round(b) => Out::Stepped(b.run(&mut e)),
                        Cmd::Seqs(n) => Out::Done(e.set_head_rows(n).and_then(|_| e.add_seqs(n.saturating_sub(e.seqs().0)))),
                        Cmd::Rows { slot, tokens, at, head, chunk, keep } => {
                            Out::Passed(super::split::stage_job(&mut e, slot, &tokens, at, &mut Vec::new(), head, chunk, keep))
                        }
                        Cmd::Fresh(n) => {
                            e.cands.fresh(n);
                            Out::Done(Ok(()))
                        }
                        Cmd::Many => Out::Flag(e.draft.is_none() && super::rows::one_sequence_op(&e.big.d).is_none()),
                        Cmd::Prefill(t) => Out::Sample(e.select(0).and_then(|_| e.prefill(&t))),
                        Cmd::Step(t) => Out::Sample(e.select(0).and_then(|_| e.step(t))),
                        Cmd::Logits => Out::Logits(e.logits()),
                        Cmd::Logprob(l) => Out::Logprob(e.logprob(l)),
                        Cmd::Describe => Out::Text(e.describe()),
                        Cmd::Row(a) => Out::Row(super::split::row_ask(&mut e, a)),
                        Cmd::ExactPart => match e.exact_part() {
                            Ok(b) => Out::Flag(b),
                            Err(x) => Out::Done(Err(x)),
                        },
                        Cmd::TakeExact(b) => {
                            e.take_exact_part(b);
                            Out::Done(Ok(()))
                        }
                    };
                    let out = match &group {
                        Some(g) => g.told(out),
                        None => out,
                    };
                    if otx.send(out).is_err() {
                        break;
                    }
                }
                // (the engine is freed on its own thread, its context current)
                drop(e);
                CURRENT.with(|x| *x.borrow_mut() = None);
            })
            .map_err(|x| Error(format!("a GPU's thread: {x}")))?;
        w.push(Worker { tx: Some(tx), rx, h: Some(h), gpus: 1 });
    }
    Ok(w)
}

/// The most time a command has on a group over machines: past it the group has ended. Making room for sequences makes graphs and pools; a prompt whole goes
/// by its length.
fn most(c: &Cmd) -> Duration {
    Duration::from_secs(match c {
        Cmd::Apart(_) | Cmd::Together(_) | Cmd::Seqs(_) | Cmd::ExactPart | Cmd::TakeExact(_) => 600,
        Cmd::Prefill(t) => 120 + t.len() as u64 / 100,
        _ => 120,
    })
}

/// A command (`c` makes it, one a thread) to every thread of `w` at once: their gathers wait for each other. Each GPU's answer, errors as they are.
fn ask(w: &[Worker], g: &Group, c: &dyn Fn() -> Result<Cmd>) -> Result<Vec<Out>> {
    g.lost()?;
    g.failed.lock().map(|mut f| *f = None).unwrap_or(());
    let (t0, mut within) = (Instant::now(), WAIT);
    for wk in w {
        let c = c()?;
        within = most(&c);
        wk.tx.as_ref().ok_or_else(gone)?.send(c).map_err(|_| dead(g))?;
    }
    let mut got = Vec::new();
    for wk in w {
        for _ in 0..wk.gpus {
            got.push(answer(w, g, wk, t0, within)?);
        }
    }
    Ok(got)
}

/// A GPU's answer to the command being run. One that waits in a gather of NCCL's for a GPU that has failed has `WAIT` to answer, as a gather of the engine's
/// own kernels gives it: then the group is stopped. A group over machines ends there, and where the command, begun at `t0`, takes longer than `within`.
fn answer(w: &[Worker], g: &Group, wk: &Worker, t0: Instant, within: Duration) -> Result<Out> {
    loop {
        match wk.rx.recv_timeout(Duration::from_secs(1)) {
            Ok(o) => return Ok(o),
            Err(RecvTimeoutError::Disconnected) => return Err(dead(g)),
            Err(RecvTimeoutError::Timeout) => {
                let ended = w.iter().any(|w| w.h.as_ref().is_some_and(|h| h.is_finished()));
                let failed = g.failed.lock().ok().and_then(|f| f.clone()).filter(|f| f.0.elapsed() > WAIT);
                let Some(s) = &g.span else {
                    if ended || failed.is_some() {
                        g.stop();
                    }
                    continue;
                };
                if let Some((_, why)) = failed {
                    s.ties.lose(&why);
                } else if ended {
                    s.ties.lose("a GPU's thread of it ended");
                } else if t0.elapsed() > within {
                    s.ties.lose(&format!("a step was not answered within {} s", within.as_secs()));
                }
                if let Err(e) = g.lost() {
                    g.stop();
                    return Err(e);
                }
            }
        }
    }
}

/// `loaded` of a group over machines: each GPU's load as it answered it. The group ends where one failed and others wait for it, or its GPUs do not come together.
fn loads(w: &[Worker], g: &Group, ties: &Ties) -> Result<Vec<Out>> {
    let (t0, mut failed, mut got) = (Instant::now(), None, Vec::new());
    for wk in w.iter().flat_map(|wk| std::iter::repeat_n(wk, wk.gpus)) {
        let o = loop {
            match wk.rx.recv_timeout(Duration::from_secs(1)) {
                Ok(o) => break o,
                Err(RecvTimeoutError::Disconnected) => return Err(dead(g)),
                Err(RecvTimeoutError::Timeout) => {}
            }
            if failed.is_none() {
                failed = g.failed.lock().ok().and_then(|f| f.clone());
            }
            if let Some((_, why)) = failed.as_ref().filter(|f| f.0.elapsed() > WAIT) {
                ties.lose(why);
            } else if t0.elapsed() > MEET && g.met.load(std::sync::atomic::Ordering::Acquire) < g.devices.len() {
                ties.lose(&format!("its GPUs did not come together over NCCL within {} s", MEET.as_secs()));
            }
            if let Err(e) = g.lost() {
                g.stop();
                return Err(e);
            }
        };
        if let Some(e) = o.failure() {
            failed.get_or_insert_with(|| (Instant::now(), e.msg.clone()));
        }
        got.push(o);
    }
    Ok(got)
}

/// The threads of a group over machines told to end, and waited for no longer than `LEAVE`: one may wait in the driver or in NCCL for a machine that is gone.
fn leave(w: &mut [Worker]) {
    w.iter_mut().for_each(|wk| wk.tx = None);
    let t0 = Instant::now();
    for h in w.iter_mut().filter_map(|wk| wk.h.take()) {
        while !h.is_finished() && t0.elapsed() < LEAVE {
            std::thread::sleep(Duration::from_millis(20));
        }
        if h.is_finished() {
            let _ = h.join();
        }
    }
}

/// The leader's thread of another machine: `load`, then every command, as a message to it, and its GPUs' answers.
fn remote(m: Machine, g: &Arc<Group>, ties: &Arc<Ties>, load: Vec<u8>) -> Result<Worker> {
    let (tx, crx) = channel::<Cmd>();
    let (otx, rx) = channel::<Out>();
    let Machine { mut conn, machine, gpus } = m;
    let (g, ties) = (g.clone(), ties.clone());
    let h = std::thread::Builder::new()
        .name(format!("glyd-machine-{machine}"))
        .spawn(move || {
            let mut say = |kind: u8, body: &[u8]| -> Result<Vec<Out>> {
                conn.send(kind, body)?;
                match conn.recv()? {
                    (msg::ANSWER, b) => msg::read_answers(&b, gpus, machine),
                    (k, _) => err(format!("it answered with a message of kind {k}")),
                }
            };
            let mut r = say(msg::LOAD, &load);
            loop {
                match r {
                    Ok(outs) => {
                        for o in outs {
                            g.note(&o);
                            if otx.send(o).is_err() {
                                break;
                            }
                        }
                    }
                    Err(e) => return ties.lose(&format!("machine {machine}: {}", e.msg)),
                }
                let Ok(c) = crx.recv() else { break };
                r = msg::step(&c).and_then(|b| say(msg::STEP, &b));
            }
            if ties.lost().is_none() {
                let why = g.failed.lock().ok().and_then(|f| f.clone()).map_or(String::new(), |f| f.1);
                let _ = conn.send(msg::END, &msg::text(if ties.unserved() { &why } else { "" }));
            }
        })
        .map_err(|x| Error(format!("a machine's thread: {x}")))?;
    Ok(Worker { tx: Some(tx), rx, h: Some(h), gpus })
}

/// Another machine's part of a group that its leader leads (`joined`): the model `make` builds on each of `devices`, sliced as the leader's `load` says, and then
/// the leader's steps, until it ends the group. `vocab`: the tokens a step may name. An error is why the group ended.
pub(super) fn follow(
    nl: usize,
    vocab: usize,
    devices: &[i32],
    machine: usize,
    o: &Opts,
    make: super::split::MakeStage,
    joined: Joined,
    load: &msg::Load,
) -> Result<()> {
    let Joined { conn, ties } = joined;
    if load.counts.get(machine) != Some(&devices.len()) {
        return err(format!("the leader counts {:?} GPUs a machine, and machine {machine} has {}", load.counts, devices.len()));
    }
    let g = Group::over(devices, Some((Span { ties: ties.clone(), counts: load.counts.clone() }, machine, load.ids)), load.wide.clone());
    let mut w = threads(nl, devices, o, &make, &g)?;
    let bounds = msg::Bounds { ctx: o.ctx.div_ceil(16) * 16, vocab, seqs: 1 };
    let r = steps(&w, &g, conn, &ties, bounds);
    if r.is_err() {
        g.fail();
    }
    leave(&mut w);
    r
}

/// The leader's steps on this machine's threads `w`, each answered when all of them have, until it ends the group.
fn steps(w: &[Worker], g: &Group, mut conn: super::span::Link, ties: &Ties, mut b: msg::Bounds) -> Result<()> {
    let mut run = || -> Result<String> {
        let mut outs = loads(w, g, ties)?;
        loop {
            conn.send(msg::ANSWER, &msg::answers(&outs)?)?;
            let body = match conn.recv()? {
                (msg::STEP, body) => body,
                (msg::END, why) => return msg::read_text(&why),
                (k, _) => return err(format!("the leader sent a message of kind {k} where a step comes")),
            };
            // (read once before any GPU is told: a step that does not hold is no GPU's)
            let c = msg::read_step(&body, &b)?;
            outs = ask(w, g, &|| msg::read_step(&body, &b))?;
            if let Cmd::Seqs(n) = c {
                b.seqs = b.seqs.max(n);
            }
            if let Some(Out::Shape(Ok(s))) = outs.first() {
                b.seqs = s.seqs.min(msg::SEQS);
            }
        }
    };
    match run() {
        Ok(why) => {
            ties.finish();
            if why.is_empty() {
                Ok(())
            } else {
                err(why)
            }
        }
        Err(e) => {
            ties.lose(&e.msg);
            Err(g.lost().err().unwrap_or(e))
        }
    }
}

impl Tp {
    /// The model `make` builds (`Stage::whole`) on each of `devices` (two places on one GPU check the gathers on a machine with one), its rows sliced
    /// across them.
    pub fn with(nl: usize, eos: Vec<i64>, devices: &[i32], o: &Opts, make: super::split::MakeStage) -> Result<Tp> {
        if devices.len() < 2 {
            return err("the layers across GPUs need two GPUs at least");
        }
        // (a development build's GLYD_TP_WIDE=N: whole experts, N beside each GPU's share: what `tpcheck` holds to one GPU's logits, on one card or on two)
        let wide = crate::tune!("GLYD_TP_WIDE").and_then(|v| v.parse().ok()).map(|copies| Ask { copies, ..Ask::default() });
        let g = Group::over(devices, None, wide);
        let mut w = threads(nl, devices, o, &make, &g)?;
        loaded(&mut w)?;
        let mut tp = Tp::of(w, o.chunk.max(1), o.ctx.div_ceil(16) * 16, eos, g);
        tp.many = matches!(tp.one(Cmd::Many)?, Out::Flag(true));
        Ok(tp)
    }

    /// The model `make` builds on each of this machine's `devices` and on every GPU of the other machines (`machines`), which are told `load`: every layer across
    /// all of them, the first of `devices` the group's first GPU.
    pub(super) fn over_machines(
        nl: usize,
        eos: Vec<i64>,
        devices: &[i32],
        o: &Opts,
        make: super::split::MakeStage,
        mut machines: Machines,
        load: &msg::Load,
    ) -> Result<Tp> {
        let (bytes, ties) = (load.bytes()?, machines.ties.clone());
        let g = Group::over(devices, Some((Span { ties: ties.clone(), counts: load.counts.clone() }, 0, load.ids)), load.wide.clone());
        let mut far = Vec::new();
        for m in std::mem::take(&mut machines.all) {
            far.push(remote(m, &g, &ties, bytes.clone())?);
        }
        let mut w = threads(nl, devices, o, &make, &g)?;
        w.extend(far);
        // (let go where a load failed, as `drop` does: the others told why, the threads not waited for past their time)
        let mut tp = Tp::of(w, o.chunk.max(1), o.ctx.div_ceil(16) * 16, eos, g);
        let answers = loads(&tp.w, &tp.group, &ties)?;
        let mut errs: Vec<Error> = answers.iter().filter_map(|o| o.failure()).map(|e| Error(e.msg.clone())).collect();
        if !errs.is_empty() {
            let pick = errs.iter().position(|e| !e.msg.contains("another GPU's thread")).unwrap_or(0);
            let e = errs.swap_remove(pick);
            tp.group.failed.lock().map(|mut f| *f = Some((Instant::now(), e.msg.clone()))).unwrap_or(());
            return Err(e);
        }
        ties.serve();
        tp.many = matches!(tp.one(Cmd::Many)?, Out::Flag(true));
        Ok(tp)
    }

    /// The group whose GPUs' threads are `w`, each holding one sequence.
    fn of(w: Vec<Worker>, chunk: usize, ctx: usize, eos: Vec<i64>, group: Arc<Group>) -> Tp {
        Tp { w, n: 0, more: Vec::new(), planned: None, many: false, together: None, apart: None, chunk, ctx, eos, group }
    }

    /// `c` to every GPU's thread, the first one's answer, or the first error any gave.
    fn all(&self, c: impl Fn() -> Cmd) -> Result<Out> {
        self.every(c)?.into_iter().next().ok_or_else(gone)
    }

    /// `c` to every GPU's thread (at once: their gathers wait for each other), each one's answer, or the first error any gave.
    fn every(&self, c: impl Fn() -> Cmd) -> Result<Vec<Out>> {
        let got = ask(&self.w, &self.group, &|| Ok(c()))?;
        // (a GPU whose context is gone: over machines the group is over with it)
        if let (Some(s), Some(e)) = (&self.group.span, got.iter().filter_map(Out::failure).find(|e| e.sticky())) {
            s.ties.lose(&e.msg);
            self.group.lost()?;
        }
        match got.iter().find_map(Out::failure) {
            Some(e) => Err(Error(e.msg.clone())),
            None => Ok(got),
        }
    }

    fn one(&self, c: Cmd) -> Result<Out> {
        self.group.lost()?;
        let within = most(&c);
        self.w[0].tx.as_ref().ok_or_else(gone)?.send(c).map_err(|_| gone())?;
        if self.group.span.is_some() {
            return answer(&self.w, &self.group, &self.w[0], Instant::now(), within);
        }
        self.w[0].rx.recv().map_err(|_| gone())
    }

    /// Exact replies (`rows::exact`): refused in words where a GPU's part does not hold them, else the way every GPU takes, the same on all (every GPU holds
    /// every layer, so the first one's answer is each one's).
    pub(super) fn take_exact(&self) -> Result<()> {
        // (once the steps' shape is made, the way it was made for stands)
        if !super::rows::exact() || self.together.is_some() {
            return Ok(());
        }
        let batched = match self.all(|| Cmd::ExactPart)? {
            Out::Flag(b) => b,
            _ => return Err(gone()),
        };
        self.all(|| Cmd::TakeExact(batched)).map(|_| ())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.all(|| Cmd::Reset)?;
        self.n = 0;
        Ok(())
    }

    /// The sequences the GPUs hold (`Cmd::Seqs`).
    pub fn seqs(&self) -> usize {
        1 + self.more.len()
    }

    /// Room for `n` sequences on every GPU (none more where an engine holds one alone: a draft of its own, an operation that keeps a sequence's data
    /// outside its rings and states), and with it, once, whether a step of them is one pass or a pass a sequence (`apart_for`). At most 64 and a chunk's rows, the
    /// most a step's head takes (`Dyn::set_head_rows`).
    pub fn hold(&mut self, n: usize) -> Result<()> {
        let n = n.min(self.chunk).min(64);
        if n <= self.seqs() || !self.many || self.together.is_some() {
            return Ok(());
        }
        self.apart = self.apart_for(n)?;
        if let Some(why) = &self.apart {
            eprintln!("glyd: a step of several users across the {} GPUs is a pass a user, not one for all: {why}", self.group.n);
            match self.all(|| Cmd::Seqs(n))? {
                Out::Done(r) => r?,
                _ => return Err(gone()),
            }
            self.more.resize(n - 1, 0);
            return Ok(());
        }
        let mut shapes = Vec::new();
        for o in self.every(|| Cmd::Together(n))? {
            match o {
                Out::Shape(r) => shapes.push(r?),
                _ => return Err(gone()),
            }
        }
        let mut shape = *shapes.first().ok_or_else(gone)?;
        // (a graph of a step pads its rows, so a GPU that could not capture one has every GPU run such steps eager)
        if shapes.iter().any(|s| s.graphs != shape.graphs) {
            self.all(|| Cmd::Eager)?;
            shapes.iter_mut().for_each(|s| s.graphs = 0);
            shape.graphs = 0;
        }
        if shapes.iter().any(|s| *s != shape) {
            return err(format!("the GPUs of a group are to run the same steps, and their engines are ready for other ones: {shapes:?}"));
        }
        self.more.resize(shape.seqs - 1, 0);
        self.together = Some(shape);
        Ok(())
    }

    /// Why a step of `n` sequences is to be a pass a sequence on this group, in words; None where one pass takes all their rows. Every GPU is asked: one that could
    /// not would leave the others waiting in their gathers. A development build's GLYD_TP_ROWS=0 asks for a pass a sequence, to compare.
    fn apart_for(&self, n: usize) -> Result<Option<String>> {
        if crate::tune!("GLYD_TP_ROWS").is_some_and(|v| v == "0") {
            return Ok(Some("GLYD_TP_ROWS=0 asks for it".into()));
        }
        for (k, o) in self.every(|| Cmd::Apart(n))?.into_iter().enumerate() {
            match o {
                Out::Apart(Ok(None)) => {}
                Out::Apart(Ok(Some(why))) => return Ok(Some(format!("{why} ({})", self.group.name(k)))),
                _ => return Err(gone()),
            }
        }
        Ok(None)
    }

    /// The shape of a step that is one pass for all its sequences' rows (None: a step is a pass a sequence).
    pub(super) fn together(&self) -> Option<Shape> {
        self.together
    }

    /// A step in one pass of every GPU (`Cmd::Round`): `rows`, a token of each sequence that decodes, and `jobs`, prompts' chunks beside them; the first GPU's
    /// samples, every GPU having the logits whole: the rows' in their order, then the chunks'.
    pub(super) fn round(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Samples> {
        let b = Arc::new(Batch::of(rows, jobs));
        if let Some((slot, at, _)) = b.spans().find(|&(slot, at, upto)| at != self.held_of(slot) || slot >= self.seqs() || upto > self.ctx) {
            return err(format!("tokens at {at} of sequence {slot}, which holds {} of the {} its cache has room for", self.held_of(slot), self.ctx));
        }
        let got = match self.all(|| Cmd::Round(b.clone()))? {
            Out::Stepped(r) => r?,
            _ => return Err(gone()),
        };
        if (got.0.len(), got.1.len()) != (rows.len(), jobs.len()) {
            return err(format!("{} and {} samples of a step of {} rows and {} chunks", got.0.len(), got.1.len(), rows.len(), jobs.len()));
        }
        for (slot, _, upto) in b.spans() {
            self.set_held(slot, upto);
        }
        Ok(got)
    }

    /// Sequence `slot`'s tokens in the cache.
    pub fn held_of(&self, slot: usize) -> usize {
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

    /// Sequence `slot` empty again on every GPU.
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        match self.all(|| Cmd::ResetSlot(slot))? {
            Out::Done(r) => r?,
            _ => return Err(gone()),
        }
        self.set_held(slot, 0);
        Ok(())
    }

    /// Sequence `slot`'s rows through every GPU's model at once (`Cmd::Rows`); the sample of the head's row where `head` (the first GPU's: every GPU has the
    /// logits whole).
    fn rows(&self, slot: usize, tokens: &[u32], at: usize, head: bool, chunk: bool, keep: Option<usize>) -> Result<Option<Sample>> {
        match self.all(|| Cmd::Rows { slot, tokens: tokens.to_vec(), at, head, chunk, keep })? {
            Out::Passed(r) => r,
            _ => Err(gone()),
        }
    }

    /// Sequence `slot`'s prompt `tokens` after its `start` tokens, in chunks; the sample of its last row where `last` (where a step is a pass a sequence).
    pub fn prompt(&mut self, slot: usize, start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
        if start != self.held_of(slot) {
            return err(format!("a chunk at {start} of a sequence that holds {}", self.held_of(slot)));
        }
        if tokens.is_empty() || start + tokens.len() + 1 > self.ctx {
            return err(format!("{} prompt tokens after {start}, where the cache holds {}", tokens.len(), self.ctx));
        }
        let pieces: Vec<&[u32]> = tokens.chunks(self.chunk).collect();
        let mut s = None;
        for (i, p) in pieces.iter().enumerate() {
            let head = last && i + 1 == pieces.len();
            s = self.rows(slot, p, start + i * self.chunk, head, true, None)?;
            self.set_held(slot, start + i * self.chunk + p.len());
        }
        Ok(s.filter(|_| last))
    }

    /// A decode step of several sequences where a step is a pass a sequence: `rows` (each its sequence's slot, token and position), a pass a row, the last row
    /// first, each row's head output kept at its place among the step's rows (the row's of `Dyn::move_head_rows`), as a split's last stage keeps them; the step's
    /// samples in its order.
    pub fn decode(&mut self, rows: &[(usize, u32, usize)]) -> Result<Vec<Sample>> {
        if let Some(&(slot, _, pos)) = rows.iter().find(|&&(slot, _, pos)| pos != self.held_of(slot) || pos + 1 > self.ctx) {
            return err(format!("a token at {pos} of sequence {slot}, which holds {}", self.held_of(slot)));
        }
        let mut out = vec![None; rows.len()];
        for j in (0..rows.len()).rev() {
            let (slot, token, pos) = rows[j];
            out[j] = self.rows(slot, &[token], pos, true, false, Some(j))?;
            self.set_held(slot, pos + 1);
        }
        match self.all(|| Cmd::Fresh(rows.len()))? {
            Out::Done(r) => r?,
            _ => return Err(gone()),
        }
        out.into_iter().map(|s| s.ok_or_else(|| Error("a decode row with no sample from the group's first GPU".into()))).collect()
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Sample> {
        match self.all(|| Cmd::Prefill(tokens.to_vec()))? {
            Out::Sample(s) => {
                self.n += tokens.len();
                s
            }
            _ => Err(gone()),
        }
    }

    pub fn step(&mut self, token: u32) -> Result<Sample> {
        match self.all(|| Cmd::Step(token))? {
            Out::Sample(s) => {
                self.n += 1;
                s
            }
            _ => Err(gone()),
        }
    }

    /// The last pass's logits (the first GPU's: every GPU has them whole).
    pub fn logits(&self) -> Result<Vec<f32>> {
        match self.one(Cmd::Logits)? {
            Out::Logits(r) => r,
            _ => Err(gone()),
        }
    }

    pub fn logprob(&self, logit: f32) -> Result<f32> {
        match self.one(Cmd::Logprob(logit))? {
            Out::Logprob(r) => r,
            _ => Err(gone()),
        }
    }

    pub fn describe(&self) -> String {
        let first = match self.one(Cmd::Describe) {
            Ok(Out::Text(t)) => t,
            _ => "gone".into(),
        };
        let steps = match (&self.together, &self.apart) {
            (Some(s), _) if s.graphs > 1 => format!(", a step of up to {} sequences one pass (a graph of up to {} rows)", s.seqs, s.graphs),
            (Some(s), _) => format!(", a step of up to {} sequences one pass", s.seqs),
            (None, Some(why)) => format!(", a step of {} sequences a pass each: {why}", self.seqs()),
            _ => String::new(),
        };
        let of = self.group.span.as_ref().map_or(String::new(), |s| format!(" of {} machines", s.counts.len()));
        let experts = if self.group.wide.is_some() { ", each its own whole experts" } else { "" };
        format!("{} GPUs{of}, every layer sliced across them{experts}, gathered {}{steps}; GPU 0: {first}", self.group.n, self.group.gathers())
    }

    pub fn capacity(&self) -> usize {
        self.ctx
    }

    /// Tokens in the cache.
    pub fn held(&self) -> usize {
        self.n
    }

    pub fn eos(&self) -> &[i64] {
        &self.eos
    }

    /// A reply as `Split::reply` gives one.
    pub fn reply(&mut self, prompt: &[u32], o: &crate::sched::Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, crate::sched::Finish)> {
        use crate::sched::Finish;
        if prompt.is_empty() || prompt.len() + 1 > self.ctx {
            return err(format!("{} prompt tokens, where the context holds {}", prompt.len(), self.ctx));
        }
        self.reset()?;
        let greedy = o.params.greedy();
        let mut sampler = crate::sampler::Sampler::new(o.params.clone(), prompt);
        use super::split::{AsksRows, Last, RowAsk};
        // (a drawn token: from what the first GPU makes of the pass's head row, the request's changes put on it first, as one GPU's: `sched::draw_row`)
        self.ask_rows(RowAsk::Procs(vec![sampler.proc()]));
        let mut s = self.prefill(prompt)?;
        let mut out = Vec::new();
        loop {
            let tok = if greedy { s.token } else { crate::sched::draw_row(&mut Last(&*self), 0, &mut sampler)?.0 };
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
            self.ask_rows(RowAsk::Procs(vec![sampler.proc()]));
            s = self.step(tok)?;
        }
    }
}

/// The first GPU's engine answers a question of the last pass's head rows: every GPU has the logits whole.
impl super::split::AsksRows for Tp {
    fn ask_rows(&self, a: super::split::RowAsk) -> Option<super::split::RowGot> {
        match self.one(Cmd::Row(a)) {
            Ok(Out::Row(g)) => Some(g),
            _ => None,
        }
    }
}

impl Drop for Tp {
    fn drop(&mut self) {
        match &self.group.span {
            None => end(&mut self.w),
            Some(s) => {
                s.ties.finish();
                leave(&mut self.w);
            }
        }
        if let Some(said) = self.group.wide.as_ref().and_then(|w| w.save()) {
            eprintln!("glyd: {said}");
        }
    }
}

/// `tpcheck DIR [--tp 0,0] [--collectives nccl] [--split CUT] [--tokens 24] [--chunk 64] [--ctx 1024] [--users N] [--exact]` (development): the model of `dir` on the first GPU of `--tp` alone and then with every
/// layer across the GPUs of `--tp` (with `--split`: its layers cut at CUT into two stages on the first two GPUs of `--tp`, the slots a cut hands over between them),
/// the same tokens through both (a decode step a token, then the whole list as a prompt in chunks): their logits compared value for value. Across the GPUs, a run
/// that gathered nothing fails (no matrix of the model was sliced: a small model's are where GLYD_TP_MIN_MB=0); GLYD_TP_HOST=1 gathers through the computer's
/// memory, as GPUs with no peer access do. `--keep-weights MINUTES`: the matrices stay on the GPUs for the next run. `--users N`: N prompts at once through the scheduler across the GPUs, each reply one GPU's beside the same prompts;
/// its reply alone where a step is a pass a sequence or every reply is to be that (GLYD_ENGINE_BATCH_PREFILL=0), and how many are the one-GPU reply; then the passes and the gathers of
/// a decode step of N (a replayed graph's gathers are not counted: `--no-graph`).
/// `--exact`: with exact replies (`rows::exact`), whose products are cut by the matrices' shapes alone: every reply is then to be the one-GPU reply.
#[cfg(feature = "dev")]
pub fn check(a: &crate::args::Args) -> Result<()> {
    use super::split::{config_num, open, open_tp, tp_args, Run};
    let dir = std::path::Path::new(a.need(1, "DIR")?);
    let gpus = tp_args(a)?.unwrap_or_else(|| vec![0, 0]);
    crate::nccl::ask(a).map_err(|r| Error(r.what))?;
    // (--keep-weights MINUTES: the matrices stay on the GPUs for the next run of this check, whose logits, by their digest, must be this one's: src/kept.rs)
    crate::kept::open(a, dir, &gpus.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>()).map_err(|r| Error(r.what))?;
    let exact = a.has("exact");
    super::set_exact(exact);
    let users: usize = a.num("users", 1usize)?;
    if users > 1 {
        // (one GPU keeps finished prompts for the next turn and cuts a prompt where it keeps a state; a group keeps none. Off, both run the same passes)
        std::env::set_var("GLYD_ENGINE_KEEP", "0");
    }
    let n: usize = a.num("tokens", 24)?;
    let o = Opts { ctx: a.num("ctx", 1024)?, chunk: a.num("chunk", 64)?, part: 0, graph: !a.has("no-graph"), device: gpus[0], layout: a.layout()? };
    let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let vocab = config_num(&text, "vocab_size").unwrap_or(1000).max(2) as u32;
    let toks: Vec<u32> = (0..n).map(|i| (i as u32 * 37 + 11) % vocab).collect();
    let run = |e: &mut Run| -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            if i == 0 {
                e.prefill(&[t])?;
            } else {
                e.step(t)?;
            }
            out.push(e.logits()?);
        }
        e.reset()?;
        e.prefill(&toks)?;
        out.push(e.logits()?);
        Ok(out)
    };
    let want = {
        let mut one = open(dir, &o, &[], &[gpus[0]])?;
        one.take_exact()?;
        println!("one GPU: {}", one.describe());
        run(&mut one)?
    };
    let split = a.flag("split").is_some();
    let mut tp = match a.flag("split") {
        Some(c) => open(dir, &o, &[c.parse().map_err(|_| Error(format!("--split {c}: a layer")))?], &[gpus[0], *gpus.get(1).unwrap_or(&gpus[0])])?,
        None => open_tp(dir, &o, &gpus)?,
    };
    tp.take_exact()?;
    println!("{}", tp.describe());
    crate::kept::done().iter().for_each(|l| println!("{l}"));
    let g0 = GATHERS.load(std::sync::atomic::Ordering::Relaxed);
    let got = run(&mut tp)?;
    let gathers = GATHERS.load(std::sync::atomic::Ordering::Relaxed) - g0;
    if !split {
        println!("{gathers} gathers in the passes not replayed as graphs");
        if gathers == 0 {
            return err("no matrix of the model was sliced across the GPUs, so nothing was gathered (GLYD_TP_MIN_MB=0 slices a small model's)");
        }
    }
    let mut same = 0;
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        let diff = w.iter().zip(g).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let worst = w.iter().zip(g).fold(0f32, |m, (x, y)| if (x - y).is_nan() { f32::INFINITY } else { m.max((x - y).abs()) });
        same += (diff == 0) as usize;
        if diff > 0 || i < 3 || i + 1 == want.len() {
            println!("{} {i:3}: {diff} of {} logits differ, the largest by {worst:.5}", if i + 1 == want.len() { "prompt" } else { "step  " }, w.len());
        }
    }
    println!("{same} of {} passes the same to the bit", want.len());
    let digest = |all: &[Vec<f32>]| {
        crate::chunks::hash(&all.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())[..6]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    println!("the logits: {} on one GPU, {} across", digest(&want), digest(&got));
    // (#138: the model across the GPUs served by the scheduler as a step of one slot: a greedy reply through it against the reply alone)
    let (alone, via) = super::split::sched_reply(&mut tp, &toks[..toks.len().min(8)], 16)?;
    println!("{} the layers across the GPUs through the scheduler: {via:?}, alone {alone:?}", if alone == via { "PASS" } else { "FAIL" });
    if same < want.len() {
        return err(format!("{} of {} passes differ from the model on one GPU", want.len() - same, want.len()));
    }
    if alone != via {
        return err("the reply through the scheduler is not the reply alone");
    }
    // (--users N: N prompts at once through the scheduler with the layers across the GPUs as its step of N sequences (#614). Where a step is one pass for all of
    // them, each reply is one GPU's beside the same prompts, token for token: the same rows in the same passes. Its reply alone across the GPUs it is as one
    // GPU's is: where every reply is to be that (exact replies, GLYD_ENGINE_BATCH_PREFILL=0), and where a step is a pass a sequence. Each against the one-GPU
    // reply alone is the slices' own matter (the passes above hold their logits to the bit))
    if users > 1 {
        let prompts: Vec<Vec<u32>> = (0..users)
            .map(|k| (0..5 + 29 * (k % 8)).map(|i| 3 + ((i * 7919 + k * 104_729) % (vocab as usize).max(4).saturating_sub(3)) as u32).collect())
            .collect();
        let (one, beside, rounds): (Vec<Vec<u32>>, Vec<Vec<u32>>, _) = {
            use crate::conv::Gen;
            let mut one = open(dir, &o, &[], &[gpus[0]])?;
            let alone = prompts.iter().map(|p| super::split::served(&mut one, p, 16, None).map(|x| x.0)).collect::<Result<_>>()?;
            let beside = super::split::served_many(&mut one, &prompts, 16, users)?.1;
            // (one GPU's own step, where it is one pass too: its rounds are what the group's are held to)
            let same_step = one.as_step(users)?.is_some_and(|(_, s)| s.one_step());
            (alone, beside, if same_step { Some(fixed_rounds(&mut one, users, vocab)?) } else { None })
        };
        let alone: Vec<Vec<u32>> = prompts.iter().map(|p| super::split::served(&mut tp, p, 16, None).map(|x| x.0)).collect::<Result<_>>()?;
        let (held, together) = super::split::served_many(&mut tp, &prompts, 16, users)?;
        let of = |a: &[Vec<u32>], b: &[Vec<u32>]| a.iter().zip(b).filter(|(x, y)| x == y).count();
        let (same, lone, as_one) = (of(&alone, &together), of(&one, &alone), of(&beside, &together));
        // (the replies each is to be: its own alone, or one GPU's beside the same prompts)
        let is_alone = split || exact || !super::rows::batch_prefill() || matches!(&tp, Run::Tp(t) if t.together().is_none());
        let (good, wanted) = if is_alone { (same, &alone) } else { (as_one, &beside) };
        println!("{}", tp.describe());
        println!(
            "{} {users} prompts at once through the scheduler with the layers across the GPUs ({held} sequences held at once): {same} of {users} replies each \
             prompt's reply alone across the GPUs, token for token; {lone} of {users} of those the one-GPU reply; {as_one} of {users} one GPU's beside the same prompts",
            if good == users && held == users && (!exact || lone == users) { "PASS" } else { "FAIL" }
        );
        let across = matches!(&tp, Run::Tp(t) if t.together().is_some_and(|s| s.one_step));
        if let Some(want) = rounds.filter(|_| across) {
            let got = fixed_rounds(&mut tp, users, vocab)?;
            for ((what, a), (_, b)) in want.iter().zip(&got) {
                let same = a.iter().zip(b).filter(|(x, y)| x.iter().zip(*y).all(|(x, y)| x.to_bits() == y.to_bits())).count();
                let far = a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(x, y)| (x - y).abs())).fold(0f32, f32::max);
                println!("the same round, {what}: {same} of {} rows' logits one GPU's to the bit, the largest difference {far:e}", a.len());
            }
        }
        let (passes, gathers) = step_counts(&mut tp, users)?;
        println!("a decode step of {users} sequences: {passes} passes, {gathers} gathers launched one by one");
        if held != users {
            return err(format!("the GPUs held {held} sequences, where {users} were asked for"));
        }
        if exact && lone < users {
            let i = (0..users).find(|&i| one[i] != alone[i]).unwrap_or(0);
            // (the same prompt outside the scheduler, on one GPU: which of the two the odd one is)
            let mut e = open(dir, &o, &[], &[gpus[0]])?;
            e.take_exact()?;
            let mut t = e.prefill(&prompts[i])?.token;
            let mut direct = vec![t];
            while direct.len() < one[i].len() {
                t = e.step(t)?.token;
                direct.push(t);
            }
            return err(format!(
                "exact replies: {} of {users} replies across the GPUs are not the one-GPU reply; prompt {i} of {} tokens: one GPU {:?}, across the GPUs {:?}, one GPU outside the scheduler {direct:?}",
                users - lone,
                prompts[i].len(),
                one[i],
                alone[i]
            ));
        }
        if good < users {
            let first = (0..users).find(|&i| wanted[i] != together[i]).unwrap_or(0);
            return err(format!("{} of {users} replies differ; prompt {first}: to be {:?}, at once {:?}", users - good, wanted[first], together[first]));
        }
    }
    Ok(())
}

/// The logits of every row of the same rounds, whatever `e` is, each token given and none sampled, so that two engines run the same passes and a bit that differs
/// is the pass's own: `users - 1` short prompts together, steps of their rows, those rows beside the last sequence's prompt, then steps of them all. The rounds
/// one after another, each one's name and its rows'.
#[cfg(feature = "dev")]
fn fixed_rounds(e: &mut super::split::Run, users: usize, vocab: u32) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
    use crate::conv::Gen;
    let Some((k, step)) = e.as_step(users)? else { return err("no scheduler's step") };
    if k < users {
        return err(format!("{k} sequences, where {users} are asked for"));
    }
    let tok = |i: usize, seed: usize| 3 + ((i * 7919 + seed * 104_729) % (vocab as usize).max(4).saturating_sub(3)) as u32;
    let slots: Vec<[i32; 1]> = (0..users as i32).map(|s| [s]).collect();
    let prompts: Vec<Vec<u32>> = (0..users).map(|u| (0..if u + 1 == users { 20 } else { 3 + u }).map(|i| tok(i, u)).collect()).collect();
    let mut at: Vec<usize> = vec![0; users];
    for slot in &slots {
        step.release(slot)?;
    }
    let mut out = Vec::new();
    let mut go = |step: &mut dyn crate::sched::ModelStep, what: String, rows: std::ops::Range<usize>, new: std::ops::Range<usize>| -> Result<()> {
        for u in rows.clone() {
            step.grow(slots[u][0], at[u] + 1)?;
        }
        for u in new.clone() {
            step.grow(slots[u][0], prompts[u].len())?;
        }
        let r: Vec<Row> = rows.clone().map(|u| Row::new(tok(at[u], u + users), at[u], &slots[u])).collect();
        let jobs: Vec<PrefillJob> = new.clone().map(|u| PrefillJob { pages: &slots[u], start: 0, tokens: &prompts[u], last: true }).collect();
        match (r.is_empty(), jobs.is_empty()) {
            (true, _) => drop(step.prefill_many(&jobs)?),
            (_, true) => drop(step.decode(&r)?),
            _ => drop(step.round(&r, &jobs)?),
        }
        rows.clone().for_each(|u| at[u] += 1);
        new.clone().for_each(|u| at[u] = prompts[u].len());
        out.push((what, (0..rows.len() + new.len()).map(|i| step.logits(i)).collect::<Result<_>>()?));
        Ok(())
    };
    let first = users - 1;
    go(step, format!("{first} prompts together"), 0..0, 0..first)?;
    for i in 0..4 {
        go(step, format!("step {i} of {first} rows"), 0..first, 0..0)?;
    }
    go(step, format!("{first} rows beside a prompt"), 0..first, first..users)?;
    for i in 0..4 {
        go(step, format!("step {i} of {users} rows"), 0..users, 0..0)?;
    }
    for slot in &slots {
        step.release(slot)?;
    }
    Ok(out)
}

/// The first GPU's passes and gathers of one decode step of `users` sequences on `e`, each after a short prompt of its own: a gather in a graph replayed is not
/// launched by itself and not counted.
#[cfg(feature = "dev")]
fn step_counts(e: &mut super::split::Run, users: usize) -> Result<(u64, u64)> {
    use crate::conv::Gen;
    use std::sync::atomic::Ordering::Relaxed;
    let Some((k, step)) = e.as_step(users)? else { return err("no scheduler's step") };
    let slots: Vec<[i32; 1]> = (0..k as i32).map(|s| [s]).collect();
    let mut rows = Vec::new();
    for (i, slot) in slots.iter().enumerate() {
        let p: Vec<u32> = (0..4 + i as u32 % 5).map(|t| 3 + t).collect();
        let s = step.prefill(slot, 0, &p, true)?.ok_or_else(|| Error("a prompt with no sample".into()))?;
        rows.push(Row::new(s.token, p.len(), slot));
    }
    let (p, g) = (PASSES.load(Relaxed), GATHERS.load(Relaxed));
    step.decode(&rows)?;
    Ok((PASSES.load(Relaxed) - p, GATHERS.load(Relaxed) - g))
}

/// `bench`'s decode steps of several users at once (`--users 1,4,8`): for each number, that many sequences prefilled with `prompt` tokens each, then `steps` steps
/// of a row a sequence, timed on the host, each step's samples read and given to the next. A line a number: the time a step, the tokens a second of all users,
/// the first GPU's passes and gathers a step (a replayed graph's gathers are not counted), and a digest of the tokens, by which two runs are compared.
#[cfg(feature = "dev")]
fn bench_users(what: &str, e: &mut super::split::Run, users: &[usize], prompt: usize, steps: usize) -> Result<()> {
    use crate::conv::Gen;
    use std::sync::atomic::Ordering::Relaxed;
    // (the steps before the timed ones: the first of a kind makes its rooms)
    const WARM: usize = 8;
    let most = users.iter().copied().max().unwrap_or(1).max(1);
    let Some((k, _)) = e.as_step(most)? else { return err("no scheduler's step") };
    println!("{what}: {}", e.describe());
    let Some((_, step)) = e.as_step(most)? else { return err("no scheduler's step") };
    let slots: Vec<[i32; 1]> = (0..k as i32).map(|s| [s]).collect();
    for &n in users {
        if n == 0 || n > k {
            println!("{what}: {n} users: not run, the GPUs hold {k} sequences at once");
            continue;
        }
        let (mut last, mut told) = (Vec::new(), Vec::new());
        for (i, slot) in slots[..n].iter().enumerate() {
            let p: Vec<u32> = (0..prompt.max(1)).map(|t| 3 + ((t * 7919 + i * 104_729) % 997) as u32).collect();
            let mut s = None;
            for (at, c) in p.chunks(step.chunk().max(1)).enumerate() {
                let start = at * step.chunk();
                step.grow(slot[0], start + c.len())?;
                s = step.prefill(slot, start, c, start + c.len() == p.len())?;
            }
            last.push(s.ok_or_else(|| Error("a prompt with no sample".into()))?.token);
        }
        let (mut t0, mut p0, mut g0) = (Instant::now(), 0, 0);
        for i in 0..WARM + steps {
            if i == WARM {
                (t0, p0, g0) = (Instant::now(), PASSES.load(Relaxed), GATHERS.load(Relaxed));
            }
            let pos = prompt.max(1) + i;
            for slot in &slots[..n] {
                step.grow(slot[0], pos + 1)?;
            }
            let rows: Vec<Row> = last.iter().zip(&slots).map(|(&t, slot)| Row::new(t, pos, slot)).collect();
            last = step.decode(&rows)?.into_iter().map(|s| s.token).collect();
            told.extend(last.iter().flat_map(|t| t.to_le_bytes()));
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps.max(1) as f64;
        let each = |now: u64, before: u64| (now - before) as f64 / steps.max(1) as f64;
        println!(
            "{what}: {n} users: {ms:.3} ms a step, {:.1} tokens/s, {:.2} passes and {:.2} gathers launched a step, tokens {}",
            n as f64 * 1e3 / ms,
            each(PASSES.load(Relaxed), p0),
            each(GATHERS.load(Relaxed), g0),
            crate::chunks::hash(&told)[..6].iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        for slot in &slots[..n] {
            step.release(slot)?;
        }
    }
    Ok(())
}

/// `tpbench DIR [--tp 0,1] [--split CUT --devices 0,1] [--steps 128] [--ctx 4096]` (development): decode steps' time, a token after another (each step's sample read),
/// with every layer across the GPUs of `--tp` and, where `--split` is given, split by layers over `--devices` as well; the tokens of each, the same where they agree.
/// `--users 1,4,8 [--prompt-tokens 64]`: decode steps of that many sequences at once instead (`bench_users`), across the GPUs of `--tp`, or on one with `--one`.
#[cfg(feature = "dev")]
pub fn bench(a: &crate::args::Args) -> Result<()> {
    use super::split::{open, open_tp, split_args, tp_args, Run};
    crate::nccl::ask(a).map_err(|r| Error(r.what))?;
    let dir = std::path::Path::new(a.need(1, "DIR")?);
    let steps: usize = a.num("steps", 128)?;
    let o = Opts { ctx: a.num("ctx", 4096)?, chunk: a.num("chunk", 256)?, part: 0, graph: !a.has("no-graph"), device: 0, layout: a.layout()? };
    let run = |what: &str, e: &mut Run| -> Result<Vec<u32>> {
        // (a pass's gathers counted in the prompt's: decode steps replay a graph, whose gathers no call counts)
        let g0 = GATHERS.load(std::sync::atomic::Ordering::Relaxed);
        let mut s = e.prefill(&[1, 2, 3, 4])?;
        let g = GATHERS.load(std::sync::atomic::Ordering::Relaxed) - g0;
        let mut toks = vec![s.token];
        for _ in 0..8 {
            s = e.step(s.token)?;
        }
        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            s = e.step(s.token)?;
            toks.push(s.token);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        println!("{what}: {ms:.2} ms a step ({:.1} tokens/s) over {steps} steps, {g} gathers a pass", 1e3 / ms);
        Ok(toks)
    };
    if let Some(v) = a.flag("users") {
        let users = v.split(',').map(|x| x.trim().parse::<usize>().map_err(|_| Error(format!("--users {v}: numbers of users")))).collect::<Result<Vec<_>>>()?;
        let gpus = tp_args(a)?.unwrap_or_else(|| vec![0, 1]);
        let (what, mut e) = match a.has("one") {
            true => (format!("GPU {}", gpus[0]), open(dir, &Opts { device: gpus[0], ..o.clone() }, &[], &[gpus[0]])?),
            false => (format!("across GPUs {gpus:?}"), open_tp(dir, &o, &gpus)?),
        };
        return bench_users(&what, &mut e, &users, a.num("prompt-tokens", 64)?, steps);
    }
    // (--one: the model on one GPU alone, the step the formula of src/ceiling.rs is checked against)
    // (GLYD_TP_EMULATE=N in a development build: the one GPU loads and runs as the first of N would, gathers left out: Comm::emulated)
    if let Some(n) = crate::tune!("GLYD_TP_EMULATE").and_then(|v| v.parse::<usize>().ok()).filter(|_| a.has("one")) {
        let dev = Dev::new(o.device)?;
        let c = Comm::emulated(n, &dev)?;
        CURRENT.with(|x| *x.borrow_mut() = Some(c));
    }
    if a.has("one") {
        // (--prof: graphs off, each stage of a step timed on the GPU, ms a step: what the formula's terms are checked against, a term at a time)
        // (GLYD_PROF_GRAPH=1: the stages timed inside the step graph, each replay read)
        let (prof, in_graph) = (a.has("prof"), crate::tune!("GLYD_PROF_GRAPH").as_deref() == Some("1"));
        let mut e = open(dir, &Opts { graph: (!prof || in_graph) && o.graph, ..o.clone() }, &[], &[o.device])?;
        println!("{}", e.describe());
        if !prof {
            run("one GPU", &mut e)?;
            return Ok(());
        }
        let Run::One(d) = &mut e else { return err("--prof: the model on one GPU") };
        if in_graph {
            d.prof_in_graph()?;
        } else {
            d.prof = Some(std::cell::RefCell::new(Vec::new()));
        }
        let mut s = e.prefill(&[1, 2, 3, 4])?;
        for _ in 0..8 {
            s = e.step(s.token)?;
        }
        let Run::One(d) = &e else { unreachable!() };
        d.prof_take()?;
        let mut stages: Vec<(&'static str, f64)> = Vec::new();
        let t0 = std::time::Instant::now();
        for k in 0..steps {
            s = e.step(s.token)?;
            if in_graph || k + 1 == steps {
                let Run::One(d) = &e else { unreachable!() };
                for (name, v) in d.prof_take()? {
                    match stages.iter_mut().find(|x| x.0 == name) {
                        Some(x) => x.1 += v,
                        None => stages.push((name, v)),
                    }
                }
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let total: f64 = stages.iter().map(|x| x.1).sum::<f64>() / steps as f64;
        println!(
            "one GPU, {}: {ms:.3} ms a step, {total:.3} ms of it in the stages below (GPU time, {steps} steps)",
            if in_graph { "in the step graph" } else { "graphs off" }
        );
        for (k, v) in &stages {
            println!("{:>44} {:8.3} ms {:5.1}%", k, v / steps as f64, 100.0 * v / steps as f64 / total);
        }
        return Ok(());
    }
    let gpus = tp_args(a)?.unwrap_or_else(|| vec![0, 1]);
    let tp = {
        let mut e = open_tp(dir, &o, &gpus)?;
        println!("{}", e.describe());
        run(&format!("across GPUs {gpus:?}"), &mut e)?
    };
    if a.flag("split").is_some() {
        let (cuts, devices) = split_args(a)?;
        let mut e = open(dir, &o, &cuts, &devices)?;
        let sp = run(&format!("split at {cuts:?} over GPUs {devices:?}"), &mut e)?;
        let same = tp.iter().zip(&sp).take_while(|(x, y)| x == y).count();
        println!("the tokens agree for the first {same} of {}", tp.len());
    }
    Ok(())
}

/// `tpgather --lost`: the group's last GPU does not come to a gather and its thread fails 2 s later: every other GPU's thread ends, with an error, in place of
/// waiting for it for as long as the gather would.
#[cfg(feature = "dev")]
fn gather_lost(g: &Arc<Group>) -> Result<()> {
    let n = g.devices.len();
    let hs: Vec<_> = (0..n)
        .map(|rank| {
            let g = g.clone();
            std::thread::spawn(move || -> Result<(f64, Result<()>)> {
                let dev = Dev::new(g.devices[rank])?;
                let c = Comm::join(&g, rank, &dev)?;
                let (x, y) = (Buf::zeroed(4608 * 2)?, Buf::zeroed(4608 * n * 2)?);
                c.barrier()?;
                let t0 = Instant::now();
                if rank + 1 == n {
                    std::thread::sleep(Duration::from_secs(2));
                    g.fail();
                    return Ok((0.0, err("lost")));
                }
                // SAFETY: live buffers of those sizes on this GPU.
                let r = unsafe { c.gather(dev.stream, x.ptr, 1, 4608, y.ptr, 4608 * n) }
                    .and_then(|_| dev.sync())
                    .and_then(|_| c.nccl.iter().try_for_each(Communicator::failed));
                Ok((t0.elapsed().as_secs_f64(), r))
            })
        })
        .collect();
    for (rank, h) in hs.into_iter().enumerate() {
        let (s, r) = h.join().map_err(|_| Error("a GPU's thread panicked".into()))??;
        println!("GPU {rank}: {}", r.as_ref().map_or_else(|e| format!("an error after {s:.1} s: {}", e.msg), |_| format!("no error after {s:.1} s")));
        if r.is_ok() {
            return err("a gather one GPU never came to gave no error");
        }
    }
    println!("PASS every other GPU ended");
    Ok(())
}

/// `tpgather [--tp 0,1] [--collectives nccl] [--reps 2000] [--lost]` (development): the gather's own time on the GPUs of `--tp`, each a thread, for slices a decode step and a prompt
/// chunk gather (rows x a GPU's columns): launched one after another, and as a graph of 100 replayed.
#[cfg(feature = "dev")]
pub fn gather_bench(a: &crate::args::Args) -> Result<()> {
    let gpus = super::split::tp_args(a)?.unwrap_or_else(|| vec![0, 1]);
    crate::nccl::ask(a).map_err(|r| Error(r.what))?;
    let reps: usize = a.num("reps", 2000)?;
    let g = Group::new(&gpus);
    if a.has("lost") {
        return gather_lost(&g);
    }
    let shapes: [(usize, usize); 5] = [(1, 896), (1, 4608), (16, 768), (64, 4608), (1024, 4608)];
    let hs: Vec<_> = gpus
        .iter()
        .enumerate()
        .map(|(rank, &d)| {
            let g = g.clone();
            std::thread::spawn(move || -> Result<Vec<(f64, f64)>> {
                let dev = Dev::new(d)?;
                let c = Comm::join(&g, rank, &dev)?;
                let s = dev.stream;
                let mut out = Vec::new();
                for &(m, sl) in &shapes {
                    let n = c.n;
                    let (x, y) = (Buf::zeroed(m * sl * 2)?, Buf::zeroed(m * sl * n * 2)?);
                    let k = if m >= 1024 { reps / 20 } else { reps };
                    // SAFETY: live buffers of those sizes on this GPU; every GPU gathers the same shapes in turn.
                    unsafe {
                        for _ in 0..20 {
                            c.gather(s, x.ptr, m, sl, y.ptr, sl * n)?;
                        }
                        dev.sync()?;
                        c.barrier()?;
                        let t0 = std::time::Instant::now();
                        for _ in 0..k {
                            c.gather(s, x.ptr, m, sl, y.ptr, sl * n)?;
                        }
                        dev.sync()?;
                        let plain = t0.elapsed().as_secs_f64() * 1e6 / k as f64;
                        c.barrier()?;
                        let graph = dev.capture(|| {
                            for _ in 0..100 {
                                c.gather(s, x.ptr, m, sl, y.ptr, sl * n)?;
                            }
                            Ok(())
                        })?;
                        c.barrier()?;
                        let t1 = std::time::Instant::now();
                        for _ in 0..(k / 100).max(1) {
                            graph.launch(s)?;
                        }
                        dev.sync()?;
                        let gr = t1.elapsed().as_secs_f64() * 1e6 / ((k / 100).max(1) * 100) as f64;
                        c.barrier()?;
                        out.push((plain, gr));
                    }
                }
                Ok(out)
            })
        })
        .collect();
    let mut all = Vec::new();
    for h in hs {
        all.push(h.join().map_err(|_| Error("a GPU's thread panicked".into()))??);
    }
    println!("{} GPUs {gpus:?}: a gather's time, launched one after another / in a graph (GPU 0's)", gpus.len());
    for (i, &(m, sl)) in shapes.iter().enumerate() {
        let (p, gr) = all[0][i];
        println!("{m:5} rows x {sl:5} a GPU ({:8.1} KB a GPU): {p:7.1} us / {gr:7.1} us", (m * sl * 2) as f64 / 1e3);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A group of `gpus` threads that answer as GPUs would, no model in them: what each was told of a step is sent to the receiver beside it, and a row's
    /// sample is its token and 100 more, the first GPU's alone right.
    fn group(gpus: usize) -> (Tp, Vec<Receiver<String>>) {
        let (mut w, mut told) = (Vec::new(), Vec::new());
        for rank in 0..gpus {
            let (tx, crx) = channel::<Cmd>();
            let (otx, rx) = channel::<Out>();
            let (say, heard) = channel();
            let h = std::thread::spawn(move || {
                let sample = |t: u32| Sample { token: t + 100 * (rank == 0) as u32, logit: rank as f32, logprob: None };
                while let Ok(c) = crx.recv() {
                    let (what, out) = match c {
                        Cmd::Round(b) => {
                            let rows = b.rows.iter().map(|r| sample(r.1)).collect();
                            let ends = b.chunks.iter().map(|c| c.3.then(|| sample(c.2[c.2.len() - 1]))).collect();
                            (format!("round of {} rows and {} chunks", b.rows.len(), b.chunks.len()), Out::Stepped(Ok((rows, ends))))
                        }
                        Cmd::Rows { slot, tokens, .. } => (format!("rows of {slot}"), Out::Passed(Ok(Some(sample(tokens[0]))))),
                        Cmd::Fresh(_) => ("fresh".into(), Out::Done(Ok(()))),
                        _ => ("another".into(), Out::Done(Ok(()))),
                    };
                    if say.send(what).is_err() || otx.send(out).is_err() {
                        break;
                    }
                }
            });
            w.push(Worker { tx: Some(tx), rx, h: Some(h), gpus: 1 });
            told.push(heard);
        }
        // (a place's GPU is asked nothing: one GPU reaches itself)
        let mut tp = Tp::of(w, 256, 1024, Vec::new(), Group::new(&vec![0; gpus]));
        tp.more = vec![0; 7];
        (tp, told)
    }

    /// A decode step of several users is one command to each GPU, not one a user, and its samples are the first GPU's in the step's order, whatever the slots'.
    #[test]
    fn a_step_of_many_rows_is_one_command_a_gpu() {
        for gpus in [2, 4] {
            let (mut tp, told) = group(gpus);
            // (each slot's prompt: its sample asked for of all but the last, which goes on)
            let slots: Vec<[i32; 1]> = [5, 0, 7, 2, 1].map(|s| [s]).to_vec();
            let prompts: Vec<Vec<u32>> = (0..5).map(|i| (0..3 + i).collect()).collect();
            let jobs: Vec<PrefillJob> =
                slots.iter().zip(&prompts).enumerate().map(|(i, (pages, t))| PrefillJob { pages, start: 0, tokens: t, last: i < 4 }).collect();
            let (none, ends) = tp.round(&[], &jobs).unwrap();
            assert!(none.is_empty());
            assert_eq!(ends.iter().map(|s| s.map(|s| s.token)).collect::<Vec<_>>(), [Some(102), Some(103), Some(104), Some(105), None]);
            // (four rows that decode beside the rest of the fifth's prompt)
            let rows: Vec<Row> = (0..4).map(|i| Row::new(40 - i as u32, prompts[i].len(), &slots[i])).collect();
            let rest = [PrefillJob { pages: &slots[4], start: prompts[4].len(), tokens: &[9, 8], last: true }];
            let (got, end) = tp.round(&rows, &rest).unwrap();
            assert_eq!(got.iter().map(|s| (s.token, s.logit)).collect::<Vec<_>>(), [(140, 0.0), (139, 0.0), (138, 0.0), (137, 0.0)]);
            assert_eq!(end[0].map(|s| s.token), Some(108));
            for heard in &told {
                assert_eq!(heard.try_iter().collect::<Vec<_>>(), ["round of 0 rows and 5 chunks", "round of 4 rows and 1 chunks"]);
            }
            // (what each sequence holds after: its prompt and a token a step; a row at another place is refused before any GPU is told)
            assert_eq!([5, 0, 7, 2, 1, 3].map(|s| tp.held_of(s)), [4, 5, 6, 7, 9, 0]);
            assert!(tp.round(&[Row::new(1, 3, &[5])], &[]).is_err());
            assert!(told.iter().all(|heard| heard.try_iter().count() == 0));
        }
    }

    /// Where the group keeps a pass a sequence, the same step is a command a row and one more to every GPU, the samples in the step's order as well.
    #[test]
    fn a_step_kept_a_pass_a_row_gives_its_samples_in_order() {
        let (mut tp, told) = group(2);
        let got = tp.decode(&[(3, 7, 0), (0, 6, 0), (6, 5, 0)]).unwrap();
        assert_eq!(got.iter().map(|s| s.token).collect::<Vec<_>>(), [107, 106, 105]);
        for heard in &told {
            assert_eq!(heard.try_iter().collect::<Vec<_>>(), ["rows of 6", "rows of 0", "rows of 3", "fresh"]);
        }
    }

    /// A worker whose load answers `r`, and which, told to end, takes as long as an engine's freeing before it has (`ended`).
    fn worker(r: Result<()>, ended: &Arc<AtomicBool>) -> Worker {
        let (tx, crx) = channel::<Cmd>();
        let (otx, rx) = channel::<Out>();
        let ended = ended.clone();
        let h = std::thread::spawn(move || {
            let _ = otx.send(Out::Done(r));
            while crx.recv().is_ok() {}
            std::thread::sleep(Duration::from_millis(200));
            ended.store(true, Ordering::SeqCst);
        });
        Worker { tx: Some(tx), rx, h: Some(h), gpus: 1 }
    }

    /// A model one GPU of the group refuses: its error, and not another's that it broke, is the one told, and only once every thread has ended. Left to
    /// themselves the others freed their engines while the process ended, and some runs panicked there (issue 1690).
    #[test]
    fn a_refused_model_ends_its_threads_first() {
        let ended: Vec<Arc<AtomicBool>> = (0..4).map(|_| Arc::new(AtomicBool::new(false))).collect();
        let answers = [Ok(()), err("another GPU's thread of the group failed"), err("layer 1: not sliced across 4 GPUs"), Ok(())];
        let mut w: Vec<Worker> = answers.into_iter().zip(&ended).map(|(r, e)| worker(r, e)).collect();
        let e = loaded(&mut w).unwrap_err();
        assert_eq!(e.msg, "layer 1: not sliced across 4 GPUs");
        assert!(ended.iter().all(|x| x.load(Ordering::SeqCst)), "{ended:?}");
        // (and one every GPU loaded goes on, its threads with it)
        let ended: Vec<Arc<AtomicBool>> = (0..2).map(|_| Arc::new(AtomicBool::new(false))).collect();
        let mut w: Vec<Worker> = ended.iter().map(|e| worker(Ok(()), e)).collect();
        loaded(&mut w).unwrap();
        assert!(ended.iter().all(|x| !x.load(Ordering::SeqCst)) && w.iter().all(|x| x.tx.is_some()));
        end(&mut w);
        assert!(ended.iter().all(|x| x.load(Ordering::SeqCst)));
    }

    /// A thread that answers as a GPU of a group over machines would, its load first, no model in it: what it was told goes to the receiver beside it.
    fn stand_in() -> (Worker, Receiver<String>) {
        let ((tx, crx), (otx, rx), (say, heard)) = (channel::<Cmd>(), channel::<Out>(), channel());
        let h = std::thread::spawn(move || {
            let _ = otx.send(Out::Done(Ok(())));
            while let Ok(c) = crx.recv() {
                let sample = |t: u32| Sample { token: t + 100, logit: 0.0, logprob: None };
                let (what, out) = match c {
                    Cmd::Round(b) => {
                        let rows = b.rows.iter().map(|r| sample(r.1)).collect();
                        let ends = b.chunks.iter().map(|c| c.3.then(|| sample(c.2[c.2.len() - 1]))).collect();
                        (format!("{:?} {:?}", b.rows, b.chunks), Out::Stepped(Ok((rows, ends))))
                    }
                    _ => ("another".into(), Out::Done(Ok(()))),
                };
                if say.send(what).is_err() || otx.send(out).is_err() {
                    break;
                }
            }
        });
        (Worker { tx: Some(tx), rx, h: Some(h), gpus: 1 }, heard)
    }

    const LOAD: msg::Load = msg::Load {
        ids: [NcclId([1; 128]), NcclId([2; 128])],
        counts: Vec::new(),
        ctx: 1024,
        chunk: 256,
        part: 0,
        graph: true,
        twelve: false,
        coded: false,
        exact: false,
        wide: None,
    };

    fn part(ties: &Arc<Ties>, machine: usize) -> Arc<Group> {
        Group::over(&[0], Some((Span { ties: ties.clone(), counts: vec![1, 1] }, machine, LOAD.ids)), None)
    }

    /// The leader's group of a stand-in here and the machine of `m`, loaded.
    fn led(mut m: Machines) -> (Tp, Receiver<String>) {
        let ties = m.ties.clone();
        let g = part(&ties, 0);
        let (here, heard) = stand_in();
        let load = msg::Load { counts: vec![1, 1], ..LOAD }.bytes().unwrap();
        let w = vec![here, remote(m.all.pop().unwrap(), &g, &ties, load).unwrap()];
        assert_eq!(loads(&w, &g, &ties).unwrap().len(), 2);
        ties.serve();
        let mut tp = Tp::of(w, 256, 1024, Vec::new(), g);
        tp.more = vec![0; 7];
        (tp, heard)
    }

    /// A machine that joined, its one GPU a stand-in, following until the leader ends the group.
    fn following(mut joined: Joined) -> (std::thread::JoinHandle<Result<()>>, Receiver<String>) {
        let (w, heard) = stand_in();
        let h = std::thread::spawn(move || {
            assert_eq!(joined.load()?.counts, [1, 1]);
            let g = part(&joined.ties, 1);
            steps(&[w], &g, joined.conn, &joined.ties, msg::Bounds { ctx: 1024, vocab: 1000, seqs: 8 })
        });
        (h, heard)
    }

    /// A step reaches the other machine's GPU as this one's, its samples are the first GPU's, and the group ended in good order ends the other machine so.
    #[test]
    fn a_step_crosses_to_another_machine() {
        let (m, joined) = super::super::span::tests::pair();
        let (other, there) = following(joined);
        let (mut tp, here) = led(m);
        let slots = [[2], [0]];
        let jobs = [PrefillJob { pages: &slots[0], start: 0, tokens: &[5, 6, 7], last: true }];
        assert_eq!(tp.round(&[], &jobs).unwrap().1[0].map(|s| s.token), Some(107));
        assert_eq!(tp.round(&[Row::new(9, 3, &slots[0])], &[]).unwrap().0[0].token, 109);
        let told: Vec<String> = here.try_iter().collect();
        assert_eq!((told.len(), told), (2, there.try_iter().collect::<Vec<_>>()));
        drop(tp);
        other.join().unwrap().unwrap();
    }

    /// A leader that is gone ends the machine that follows it, and with an error.
    #[test]
    fn a_lost_leader_ends_the_machines_that_follow() {
        let (m, joined) = super::super::span::tests::pair();
        let (other, _there) = following(joined);
        let (tp, _here) = led(m);
        let t0 = Instant::now();
        tp.group.span.as_ref().unwrap().ties.lose("a test's word");
        assert!(other.join().unwrap().unwrap_err().sticky());
        assert!(t0.elapsed() < Duration::from_secs(10));
    }

    /// A machine that falls silent in a step, its connections open: the step ends with an error that ends the server, soon, and every step after at once.
    #[test]
    fn a_silent_machine_ends_the_group() {
        let (m, [mut work, _beat]) = super::super::span::tests::mute();
        let there = std::thread::spawn(move || {
            assert_eq!(work.recv().unwrap().0, msg::LOAD);
            work.send(msg::ANSWER, &msg::answers(&[Out::Done(Ok(()))]).unwrap()).unwrap();
            work
        });
        let (mut tp, _here) = led(m);
        let _work = there.join().unwrap();
        let t0 = Instant::now();
        let slot = [0];
        let step = |tp: &mut Tp| tp.round(&[Row::new(9, 0, &slot)], &[]).map(|_| ()).unwrap_err();
        let e = step(&mut tp);
        assert!(e.sticky() && e.msg.contains("machine 1"), "{e:?}");
        assert!(t0.elapsed() < Duration::from_secs(10));
        let t0 = Instant::now();
        assert!(step(&mut tp).sticky() && t0.elapsed() < Duration::from_millis(500));
        drop(tp);
        assert!(t0.elapsed() < LEAVE);
    }
}
