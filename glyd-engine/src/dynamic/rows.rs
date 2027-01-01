//! The description executor as a scheduler's step (`sched::ModelStep`, docs/design/runtime.md section 2): several sequences, each with its own room of the context (`add_seqs`), run by the one
//! scheduler (`src/sched.rs`). A step of one sequence is that sequence's pass as a reply alone runs it (its prompt chunk, or its graph's one-token step). A step of several runs their rows
//! in one pass: the operations that act row by row (the products, norms, activations) on all the rows at once, so each weight is read once for the step, and the operations on a sequence's cache or
//! states (the attention's cache write and read, the recurrent layers) on each sequence's rows by themselves with the kernels and row counts its own pass has; the pass's rows that decode, a token
//! of a sequence each, take an attention layer in one launch of each kernel (one call of the library's decode), each row through its own block table (`RowTabs`), which is each row's own pass's
//! arithmetic; so do the other operations on a sequence's caches and states (`takes_lead`: the recurrent layers' convolutions and recurrences, the latent and the compressed attention,
//! the mean-pooled indexer, the n-gram embedding), each row through its own tables and states (`RowTabs::states`). A step of nothing but such rows replays a CUDA graph of its rows
//! padded to a ladder of sizes (`rows_bucket`), every operation of the description being capturable (`capturable`): its padding rows read and write no key and no state. What a row computes never turns
//! on what the other sequences hold. It can turn on how many rows the step has, because a product's kernel is picked by them: in a step of 16 rows or fewer every row's logits are, bit for bit,
//! those of its own pass; in a larger one (17 to 64 rows another kernel, whose bits are one row's own at any of those counts where all of them decode, `Dyn::same_rows_most`; past 64 `decoded_way`'s) they differ by the rounding of the engine's bf16 values, as the engine differs from an f32
//! reference. Measured by `glyd-engine roundcheck` (src/logits.rs) on every family and on gemma-4-12B at wren with a text's tokens: a KL of 0.002 to 0.005 from the row alone on average, the
//! largest logit another token's in 1 or 2 steps of 32 (where the two largest are tied or nearly); benchmarks/gpu/rtx4080-one-step-round-2026-11-22 has the figures. GLYD_ENGINE_BATCH_PREFILL=0 runs prompts one
//! a pass, the round as two passes and the rows that decode in passes of at most 16 (a mixture of experts' one by one): every reply is then the reply alone, bit for bit.
//!
//! A finished sequence stays in its slot (`ModelStep::keeps`), and a request that begins with its tokens goes on from them (`resume`): a conversation's next turn, which sends the turns
//! before it again. The whole of what a slot holds can always be gone on with. Before its end: anywhere, where the description has no recurrent state and no latent cache (Gemma 4, Muse
//! Spark: the keys and values past the place are written over); from the prompt's end, where the states were copied aside (`mark`), where it has recurrent states (the Qwen3.5 layout,
//! and Kimi-K3 and GLM-5.3-Flash, whose latent caches are rings like any keys). `glyd-engine keepcheck` compares each against a sequence that never ended, bit for bit.
//!
//! A request that begins as another sequence does, kept or running, shares that start (`share`): it names the other's full blocks (each then held by both, and written by
//! neither: `Pages::share`) and runs only the rest. A model with recurrent states shares at the other's mark, with the states copied.
//!
//! What a step of several sequences supports is decided per description (`Dyn::batchable`): every operation must be one that acts row by row, or one of the cache operations below that knows where a
//! sequence's rows begin. A description with another runs its sequences one pass each, concurrently but not batched.

use super::pages::{Pages, BLOCK};
use super::snaps;
use super::{Dyn, Mat, Op};
use crate::dense_hopper::Steps;
use crate::dev::{copy_d2d_async, Buf};
use crate::ffi::{err, Result};
use crate::sched::{ModelStep, PrefillJob, Row, Sample, FUSED_ROWS, PROMPTS_TOGETHER};

pub(super) mod stage;

/// Paged keys and values: the blocks every sequence holds, each ring's layer group, and each sequence's block tables on the GPU (a buffer a group: every slot's row of `tlen`
/// entries, int32 a BLOCK of tokens, slot after slot), and the tables of a pass's decode rows (`RowTabs`; None where an attention layer's calls cannot take them).
pub(super) struct Paged {
    pub(super) pages: Pages,
    pub(super) group: Vec<usize>,
    tabs: Vec<Buf>,
    tlen: usize,
    pub(super) rows: Option<RowTabs>,
    /// Whether a step launched ahead or a copy of tables was queued since `Dyn::upload_tables` last waited, for the check of the order of the two (`Dyn::swaps_beside`).
    #[cfg(feature = "dev")]
    pub(super) queued: bool,
}

/// The block tables of a pass's rows that decode, one token of a sequence each (as SGLang's decode backend takes a batch's every sequence in one
/// call through its own block table): row r of group g's `tab` holds `dup[g]` copies of row r's sequence's table, made on the GPU at the pass's start (`Dyn::row_tables`, from the
/// slots the host writes to `slot`, -1 a padding row) so that one launch of the preparation and one call of the decode take a layer's every such row; a call of the library's
/// decode whose rows' query heads are `sp` sequences finds row r's j-th at stride `dup / sp` tables (every `sp` of the group's divides `dup`). `win`: each group's window (0: none).
/// `meta`: the step's metadata, which the host writes for a pass in one copy and which a graph's replay reads where it was captured (no capture again for other rows): the
/// pass's positions (`pcap` entries, a chunk's), the slots of its rows that decode (`rows` entries, -1 a padding row), and the addresses of each such row's recurrent states
/// (`state_table`: 2 `nst` entries a row, where its states are read and where they are written, as vLLM's state indices pick a request's slot of the state pools; 0 for a
/// padding row), read by the recurrent layers' kernels of such rows (`Dyn::state_lead`).
/// `graphs`: whether a step of such rows alone may replay a CUDA graph of its padded rows (`Dyn::rows_bucket`): every operation of the description is capturable (`capturable`:
/// it acts row by row, or takes such rows at once through their tables and states, `takes_lead`) and no latent attention's ring is in 12-bit pages.
pub(super) struct RowTabs {
    pub(super) tab: Vec<Buf>,
    pub(super) dup: Vec<usize>,
    pub(super) win: Vec<usize>,
    pub(super) meta: Buf,
    pub(super) pcap: usize,
    pub(super) nst: usize,
    /// Whether the sequences hold rows beside their states (src/dynamic/held_rows.rs): the table then says so of each row (`state_table`).
    pub(super) held: bool,
    pub(super) rows: usize,
    pub(super) graphs: bool,
    /// Where the slots are that the tables were made from last, on the GPU, and of how many rows (`Dyn::row_tables_of`): the pass's own list (`slot_at`), or that of rows a draft head's pass moved to
    /// its first or of its blocks. A kernel that reads keys by a row's slot takes them from there (`Dyn::row_slots`).
    pub(super) made: std::cell::Cell<(u64, usize)>,
}

impl RowTabs {
    /// Where the pass's positions are (`meta`).
    pub(super) fn pos_at(&self) -> u64 {
        self.meta.ptr
    }

    /// Where the slots of the pass's rows that decode are.
    pub(super) fn slot_at(&self) -> u64 {
        self.meta.ptr + (4 * self.pcap) as u64
    }

    /// Where the rows' state table is.
    pub(super) fn states_at(&self) -> u64 {
        self.meta.ptr + meta_states(self.pcap, self.rows) as u64
    }

    /// The pass's positions, its decode rows' slots and their state table (`state_table`), in one copy (the GPU waited for).
    pub(super) fn write(&self, pos: &[i32], slots: &[i32], states: &[u64]) -> Result<()> {
        self.meta.write(0, &meta_bytes(self.pcap, self.rows, pos, slots, states))
    }

    /// The entries of a row in the rows' state table (`state_table`).
    pub(super) fn per(&self) -> usize {
        2 * self.nst + self.held as usize
    }

    /// The bytes `meta` holds, and so a lane's room for them.
    fn meta_room(&self) -> usize {
        meta_states(self.pcap, self.rows) + 8 * self.rows * self.per()
    }

    /// `write`, queued on `s` from the pinned `room` (`meta_room` bytes of it): after the steps launched before, which read what is there.
    ///
    /// # Safety
    /// Nothing queued reads `room`, and it is not written again until the copy has run.
    unsafe fn write_queued(&self, room: &crate::dev::Pinned, pos: &[i32], slots: &[i32], states: &[u64], s: crate::ffi::Stream) -> Result<()> {
        let b = meta_bytes(self.pcap, self.rows, pos, slots, states);
        if b.len() > room.bytes || b.len() > self.meta.bytes {
            return err(format!("a step's metadata of {} bytes, where the lane holds {} and the GPU {}", b.len(), room.bytes, self.meta.bytes));
        }
        std::ptr::copy_nonoverlapping(b.as_ptr(), room.ptr as *mut u8, b.len());
        crate::dev::copy_h2d_async(self.meta.ptr, room.ptr as *const _, b.len(), s)
    }
}

/// The byte where `RowTabs::meta`'s state table begins: after `pcap` positions and `rows` slots, at 8 bytes.
fn meta_states(pcap: usize, rows: usize) -> usize {
    (4 * (pcap + rows)).next_multiple_of(8)
}

/// `RowTabs::meta`'s bytes for a pass: positions from 0, slots from 4 pcap, the state table from `meta_states`; only as far as what is written reaches.
pub(super) fn meta_bytes(pcap: usize, rows: usize, pos: &[i32], slots: &[i32], states: &[u64]) -> Vec<u8> {
    assert!(pos.len() <= pcap && slots.len() <= rows, "a pass within the metadata's room");
    let end = if !states.is_empty() {
        meta_states(pcap, rows) + 8 * states.len()
    } else if !slots.is_empty() {
        4 * (pcap + slots.len())
    } else {
        4 * pos.len()
    };
    let mut b = vec![0u8; end];
    for (i, p) in pos.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&p.to_le_bytes());
    }
    for (i, s) in slots.iter().enumerate() {
        b[4 * (pcap + i)..4 * (pcap + i) + 4].copy_from_slice(&s.to_le_bytes());
    }
    let at = meta_states(pcap, rows);
    for (i, a) in states.iter().enumerate() {
        b[at + 8 * i..at + 8 * i + 8].copy_from_slice(&a.to_le_bytes());
    }
    b
}

/// Whether an operation on a sequence's recurrent state has a kernel that takes a step's rows that decode, a token of a sequence each, each through its own state
/// (`Dyn::state_lead`): the gated delta rule's, Kimi delta attention's and Mamba-2's convolution and recurrence, and the gated short convolution.
pub(super) fn rows_state(op: &Op) -> bool {
    matches!(
        op,
        Op::GdnConv { .. }
            | Op::GdnDelta { .. }
            | Op::KdaConv { .. }
            | Op::KdaDelta { .. }
            | Op::MambaConv { .. }
            | Op::MambaScan { .. }
            | Op::ShortConv { .. }
            | Op::ConvRes { .. }
            | Op::ConvDyn { .. }
    )
}

/// Whether an operation on a sequence's caches or states takes a pass's first rows that decode, a token of a sequence each, all at once, each through its own block tables
/// and states (`RowTabs`; `Dyn::op_lead`): the attention layer kind (picked or not), the recurrent layers' operations (`rows_state`), the compressed attention's (its window,
/// compressors, indexer and attention: `Dyn::comp_lead`), the mean-pooled indexer's (`Dyn::idx_mean_lead`, `Dyn::pick_pools_lead`) and the n-gram embedding's. Each row's
/// kernels and sums are its own sequence's pass's on its one token. (The latent attention kind acts on every row of a pass itself and takes such rows there: `Dyn::mla`.)
pub(super) fn takes_lead(op: &Op) -> bool {
    rows_state(op)
        || matches!(
            op,
            Op::Attn(_)
                | Op::CompKv { .. }
                | Op::Compress { .. }
                | Op::IdxKeys { .. }
                | Op::IdxPick(_)
                | Op::CompAttn { .. }
                | Op::IdxMean { .. }
                | Op::IdxRegions(_)
                | Op::IdxDash(_)
                | Op::NgramRows(_)
                | Op::NgramAdd(_)
        )
}

/// Whether an operation can be in a decode step's whole CUDA graph of its padded rows (`RowTabs::graphs`; the layer kind's word that docs/design/runtime.md calls
/// `capturable`): it acts row by row, or takes a step's rows that decode at once (`takes_lead`), each row's tables and states read from the step's metadata on the GPU,
/// which one copy writes before every replay (`RowTabs::meta`), and a padding row (position -1, no slot, no state) reading and writing none of them. Not a draft model's
/// input (a model alone's: no step of several sequences).
pub(super) fn capturable(op: &Op) -> bool {
    row_wise(op) || takes_lead(op)
}

/// Row r's block table of a group's tables of a pass's rows that decode (`RowTabs`): `ts` entries from one row's to the next's (none where `tab` is 0).
pub(super) fn tab_at(tab: u64, ts: usize, r: usize) -> u64 {
    if tab == 0 {
        0
    } else {
        tab + (4 * r * ts) as u64
    }
}

/// The entries of the rows' state table (`RowTabs::states`) for a pass whose first rows decode, `lead` (`Part::states`, `Part::to`), the rest of `rows` padding (0): the
/// address row r's state i is read at, entry 2 r nst + i, and the one it is written to, nst entries on. Where the sequences hold rows (`held`: src/dynamic/held_rows.rs), `Part::to` is where their
/// rings are, and a row has one entry more, its word (`Part::word`).
pub(super) fn state_table(lead: &[Part], rows: usize, nst: usize, held: bool) -> Vec<u64> {
    let per = 2 * nst + held as usize;
    let mut t = vec![0u64; rows * per];
    for (p, e) in lead.iter().zip(t.chunks_mut(per.max(1))) {
        e[..nst].copy_from_slice(&p.states);
        e[nst..2 * nst].copy_from_slice(p.to.as_ref().unwrap_or(&p.states));
        if held {
            e[2 * nst] = p.word;
        }
    }
    t
}

/// The least common multiple of a and b (both at least 1).
fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

/// Each group's copies of a row's table (`RowTabs::dup`): the least common multiple of the sequences a row's query heads are in the decode's calls on the group's rings (`sp`:
/// each attention layer's ring and its calls' sequences a row), 0 for a group no attention layer reads.
pub(super) fn row_dups(groups: usize, sp: impl Iterator<Item = (usize, usize)>) -> Vec<usize> {
    let mut dup = vec![0usize; groups];
    for (g, sp) in sp {
        dup[g] = lcm(dup[g].max(1), sp.max(1));
    }
    dup
}

/// The rows a CUDA graph of a step of `n` rows that decode is captured for (`Dyn::rows_bucket`): the least power of two at or above n, or 24 or 48 (the few-row products' own
/// sizes: src/skinny.rs, `Tiles`) or 192 (the products of many rows take them in groups of 64), or those of `draft::BETWEEN` up to `between` rows (`Dyn::steps_between`), below `most`, else `most` (the head's rows, which a step never passes); None for one row (the sequence's own graph) or more than `most`.
pub(super) fn bucket(n: usize, most: usize, between: usize) -> Option<usize> {
    if n < 2 || n > most {
        return None;
    }
    let size = match n {
        17..=24 => 24,
        33..=48 => 48,
        65..=112 | 129..=176 if n.next_multiple_of(16) <= between => n.next_multiple_of(16),
        129..=192 => 192,
        _ => n.next_power_of_two(),
    };
    Some(size.min(most))
}

/// The sampler's candidates of a step's rows (`ModelStep::top`): the `kern::TOPK` largest logits of each head row of the last step, made by one launch for all
/// of them at the first ask after the step and copied to the host, where the scheduler would read the whole row (Qwen3.5's 248,320 logits, Gemma 4's 262,144) to
/// copy, widen and draw from on the host. `rows`: the last step's head rows; `made`: whether its
/// candidates are; `bufs`: the GPU's and the host's room (tokens, logits; for `cap` rows), made at the first ask.
#[derive(Default)]
pub(super) struct Cands {
    bufs: Option<(Buf, Buf, crate::dev::Pinned, usize)>,
    rows: usize,
    made: bool,
    /// Each head row's sum made with the step (a launched one's, `ModelStep::draws`): what it is, and its bits (a draw's total, u64; the model's row's sum of exponentials, f64).
    sums: Vec<Option<(crate::sched::Sum, u64)>>,
    /// Where a request's changes made a row's candidates (`ProcGpu`: of the row its draw sees), the rows' own largest logits before them (the log-probabilities' top: the model's
    /// row's), in the host's pinned room (tokens, then logits, `cap` rows of each), and the rows they were made for.
    raw: Option<crate::dev::Pinned>,
    raw_rows: usize,
    /// The head rows whose candidates (and totals, bins and tokens) are of the row the draw sees.
    procd: Vec<bool>,
}

impl Cands {
    /// A step that wrote `rows` head rows ran: its candidates are not made yet.
    pub(super) fn fresh(&mut self, rows: usize) {
        (self.rows, self.made, self.raw_rows) = (rows, false, 0);
        self.sums.clear();
        self.procd.clear();
    }

    /// Whether head row `row`'s candidates are of the row its draw sees.
    fn procd(&self, row: usize) -> bool {
        self.procd.get(row).copied().unwrap_or(false)
    }
}

/// The steps launched ahead after which a model with an expert cache has one land before the next is launched, for the store's end of a step (`ModelStep::quiet`).
const QUIET_EVERY: usize = 16;

/// How many steps' rooms `Lanes` keeps: one running, the next queued behind it, and the one before them, whose GPU times `Gaps` still reads.
const LANES: usize = 3;

/// The bytes of a draw a step makes itself (kernels/engine.cu `RowDraw`).
const DRAW_BYTES: usize = std::mem::size_of::<crate::sampler::Draw>();
const _: () = assert!(DRAW_BYTES == 32);

/// What a step that `overlaps` is launched with (`ModelStep::launch`, docs/design/runtime.md section 5, "Launch and finish"): the GPU's token ids for the embedding's lookup
/// (`Lib::rows`, which reads them on the GPU: a row's token may be the one the step before chose, `Row::after`) and their sources, and a lane for each of LANES steps in turn:
/// the host's pinned room for the step's inputs (positions, the ids' sources, the block tables it changed) and for its samples, and an event after its last work, which
/// `finish` waits for (not the whole stream). A lane is written again three launches later, when its step and the one after it have been finished: its copies have run.
pub(super) struct Lanes {
    ids: Buf,
    src: Buf,
    /// The draws the step makes itself (`sampler::Draw`), a head's rows at most.
    draws: Buf,
    lane: Vec<Lane>,
    next: usize,
    /// Steps launched and not finished.
    out: usize,
    /// Whether a step's head rows are the logits' rows the scheduler may read (`top`, `logits`, `gather`): not once a later step is launched over them.
    pub(super) stale: bool,
    /// Each lane's step's number in `Gaps` (None: not timed).
    gap: [Option<usize>; LANES],
}

struct Lane {
    /// Positions (int32 a row), then the ids' sources (int32 a row: a token, or -1 - the head row of the step before), a chunk's rows of each.
    ins: crate::dev::Pinned,
    /// The step's positions, slots and state table where its rows are read through the tables (`RowTabs::meta`).
    meta: crate::dev::Pinned,
    /// The graph of rows the step replayed (`Dyn::rgraphs`), where it did.
    rgraph: Option<usize>,
    /// The head rows' tokens (int32) and largest logits (f32).
    outs: crate::dev::Pinned,
    /// The draws the step makes itself, from which `Lanes::draws` is written, and how many of them it was launched with: those of rows chosen later (`Dyn::choose_behind`) are behind them.
    draws: crate::dev::Pinned,
    drew: usize,
    /// The block tables as this step's inputs have them ([slot][group][entry], int32), from which the entries a step changed are copied.
    tabs: crate::dev::Pinned,
    done: crate::dev::Ev,
    /// The step: its decode rows, whether each prompt chunk ends its prompt, its prompt tokens, whether it was the step graph's replay, the host's time to queue it (ms),
    /// and GLYD_PROF's events of its operations (an eager pass's; a replay's first alone), with the graphs it replayed and the kernels it launched before its graph.
    rows: usize,
    lasts: Vec<bool>,
    prompt: usize,
    graph: bool,
    queue_ms: f64,
    evs: Vec<super::prof::Mark>,
    replays: crate::launches::Replays,
    loose: u32,
    /// Whether the step's candidates were queued with it (`ModelStep::draws`), and which of them are of the rows the draws see (`Cands::procd`, with the rows whose own were
    /// kept, `Cands::raw_rows`).
    drawn: bool,
    procd: Vec<bool>,
    raw_rows: usize,
    /// The 12-bit pages' status words of each group after the step (its void pages' ring, `kv12_lost`), copied with its samples.
    status: crate::dev::Pinned,
    /// The head rows' sums the step was asked for (8 bytes a row), and the asks.
    sums: crate::dev::Pinned,
    asks: Vec<Option<crate::sched::Sum>>,
}

impl Lanes {
    /// Room for steps of up to `chunk` rows and `head` sampled rows, with tables of `tab_words` entries in all, `meta` bytes of the rows' metadata (`RowTabs::meta_room`) and
    /// `status_words` of the 12-bit pages' status.
    fn new(chunk: usize, head: usize, tab_words: usize, meta: usize, status_words: usize) -> Result<Lanes> {
        let lane = (0..LANES)
            .map(|_| {
                Ok(Lane {
                    ins: crate::dev::Pinned::new(8 * chunk)?,
                    meta: crate::dev::Pinned::new(meta)?,
                    rgraph: None,
                    outs: crate::dev::Pinned::new(8 * head)?,
                    draws: crate::dev::Pinned::new(DRAW_BYTES * head)?,
                    drew: 0,
                    tabs: crate::dev::Pinned::new(4 * tab_words)?,
                    done: crate::dev::Ev::untimed()?,
                    rows: 0,
                    lasts: Vec::new(),
                    prompt: 0,
                    graph: false,
                    queue_ms: 0.0,
                    evs: Vec::new(),
                    replays: Default::default(),
                    loose: 0,
                    drawn: false,
                    procd: Vec::new(),
                    raw_rows: 0,
                    status: crate::dev::Pinned::new(4 * status_words)?,
                    sums: crate::dev::Pinned::new(8 * head)?,
                    asks: Vec::new(),
                })
            })
            .collect::<Result<_>>()?;
        let (ids, src, draws) = (Buf::zeroed(8 * chunk)?, Buf::zeroed(4 * chunk)?, Buf::zeroed(DRAW_BYTES * head)?);
        Ok(Lanes { ids, src, draws, lane, next: 0, out: 0, stale: false, gap: [None; LANES] })
    }
}

/// An event as `Gaps` takes one: recorded on a stream, and read against an earlier one (`crate::dev::Ev`; the tests' is a clock of their own).
pub(super) trait Stamp {
    fn stamp(&self, s: crate::ffi::Stream) -> Result<()>;
    /// Milliseconds from `earlier` to this event, both recorded.
    fn ms_after(&self, earlier: &Self) -> Result<f64>;
}

impl Stamp for crate::dev::Ev {
    fn stamp(&self, s: crate::ffi::Stream) -> Result<()> {
        self.record(s)
    }
    fn ms_after(&self, earlier: &Self) -> Result<f64> {
        earlier.ms_to(self)
    }
}

/// The GPU's own time of each step and its idle time before it (GLYD_ENGINE_STEP_PROF=1 and GLYD_PROF=1): an event at a step's first work and one after its last, in a ring
/// of LANES; a step's idle time is from the end of the step before to its start, both read once the step is done. With a step that waits for its tokens, the GPU is idle for
/// the host's work between steps (the sampler's, the scheduler's, the server's) and for the host's time to queue the step's first work; with the next step launched before
/// a step is read, for less.
///
/// Steps are numbered as they begin, and each slot of the ring says which step its events are of: a step's time is read only from the two events recorded for its own
/// number, and its idle time only against the step numbered before it. A step whose last pass marked no end, or whose slot a later step has taken, is unmeasured.
pub(super) struct Gaps<E = crate::dev::Ev> {
    start: Vec<E>,
    end: Vec<E>,
    /// The number of the step begun last (the first is 1), and each slot's step (step n in slot n % LANES).
    last: std::cell::Cell<usize>,
    steps: std::cell::Cell<[Timed; LANES]>,
    /// Whether the passes that begin are all of the step begun last (`Gaps::open`).
    open: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The steps read so far: those with a time, and those unmeasured (`usercheck` holds the second to none).
    read: std::cell::Cell<[u64; 2]>,
}

/// A slot's step in `Gaps`: its number, when its first pass began on the host (None: none has), and whether its last pass so far has marked its end.
#[derive(Clone, Copy, Default)]
struct Timed {
    no: usize,
    began: Option<std::time::Instant>,
    ended: bool,
}

/// The passes begun while this lives are one step's (`Gaps::open`).
pub(super) struct OneStep(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Drop for OneStep {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Gaps {
    pub(super) fn new() -> Result<Gaps> {
        Gaps::of(crate::dev::Ev::new)
    }
}

impl<E: Stamp> Gaps<E> {
    fn of(ev: impl Fn() -> Result<E>) -> Result<Gaps<E>> {
        let evs = || (0..LANES).map(|_| ev()).collect::<Result<Vec<_>>>();
        Ok(Gaps { start: evs()?, end: evs()?, last: Default::default(), steps: Default::default(), open: Default::default(), read: Default::default() })
    }

    /// The step of slot `no` % LANES changed by `f`.
    fn with(&self, no: usize, f: impl FnOnce(&mut Timed)) {
        let mut steps = self.steps.get();
        f(&mut steps[no % LANES]);
        self.steps.set(steps);
    }

    /// The next step's number, nothing of it begun (the last one's again where nothing of that step ever was: a round of drafts that found none).
    fn next(&self) -> usize {
        let last = self.last.get();
        let no = if last > 0 && self.steps.get()[last % LANES].began.is_none() { last } else { last + 1 };
        self.last.set(no);
        self.with(no, |t| *t = Timed { no, ..Default::default() });
        no
    }

    /// A step of the scheduler's that may take several passes (rows one after another, a round of drafts): its time is from the first one's start to the last one's end,
    /// for as long as what is returned lives.
    pub(super) fn open(&self) -> OneStep {
        self.next();
        self.open.store(true, std::sync::atomic::Ordering::Relaxed);
        OneStep(self.open.clone())
    }

    /// A pass begins: its step's number, the step's start recorded on `s` where this is its first pass (before its first work).
    pub(super) fn begin(&self, s: crate::ffi::Stream) -> Result<usize> {
        let no = if self.open.load(std::sync::atomic::Ordering::Relaxed) { self.last.get() } else { self.next() };
        let first = self.steps.get()[no % LANES].began.is_none();
        self.with(no, |t| (t.began, t.ended) = (t.began.or_else(|| Some(std::time::Instant::now())), false));
        if first {
            self.start[no % LANES].stamp(s)?;
        }
        Ok(no)
    }

    /// The last pass of step `no` has queued its last work: the step's end recorded on `s` (again where it is recorded more than once: the last counts).
    pub(super) fn end(&self, no: usize, s: crate::ffi::Stream) -> Result<()> {
        if self.steps.get()[no % LANES].no == no {
            self.end[no % LANES].stamp(s)?;
            self.with(no, |t| t.ended = true);
        }
        Ok(())
    }

    /// The number of the step begun last.
    pub(super) fn last(&self) -> usize {
        self.last.get()
    }

    /// Step `no`, done: its GPU time and the GPU's idle time before it (ms), each None where it was not measured: the time, where the step's end was not marked or the time
    /// is not above zero and at most the host's since the step began (events that are not of one step); the idle time, where the step before did not mark its end (the
    /// first step has none before it); either, where the driver cannot read an event.
    pub(super) fn read(&self, no: usize) -> (Option<f64>, Option<f64>) {
        let of = |no: usize| Some(self.steps.get()[no % LANES]).filter(|t| t.no == no && no > 0);
        let gpu = match of(no) {
            Some(Timed { began: Some(began), ended: true, .. }) => {
                let ms = self.end[no % LANES].ms_after(&self.start[no % LANES]).ok();
                ms.filter(|&ms| ms > 0.0 && ms <= began.elapsed().as_secs_f64() * 1e3)
            }
            _ => None,
        };
        let idle = match (of(no), of(no.wrapping_sub(1))) {
            (Some(Timed { began: Some(_), .. }), Some(before)) if before.ended => {
                self.start[no % LANES].ms_after(&self.end[before.no % LANES]).ok().filter(|&ms| ms >= 0.0)
            }
            _ => None,
        };
        let mut read = self.read.get();
        read[gpu.is_none() as usize] += 1;
        self.read.set(read);
        (gpu, idle)
    }
}

/// One sequence's rows in a pass over several: the first row, how many, where its tokens begin in the sequence, and its caches and recurrent states.
pub(super) struct Part {
    /// The sequence (its index in `Dyn::seqs`, its latent attention caches' too).
    pub slot: usize,
    pub row0: usize,
    pub rows: usize,
    pub start: usize,
    pub kc: u64,
    pub vc: u64,
    pub states: Vec<u64>,
    /// Where its states are written, for a row whose are not where they were read: a guessed token's (src/dynamic/places.rs); or where its rings of held rows are, and the word that says
    /// what the step does with them (src/dynamic/held_rows.rs).
    pub to: Option<Vec<u64>>,
    pub word: u64,
}

/// The sequences of a pass behind its first `lead` rows, the rows that decode: the prompts. A graph's step counts its padding rows in the lead (`Dyn::lead`), which are no sequence's and have no part, so that its lead may be
/// more than the pass has parts (a step of three rows in the graph of four; the graphs' own first passes, of padding alone, before a server's first request): such a pass holds no prompt.
pub(super) fn behind_lead<T>(parts: &[T], lead: usize) -> &[T] {
    parts.get(lead..).unwrap_or_default()
}

/// Whether every operation of `ops` is capturable (`capturable`).
pub(super) fn graphable_all<'a>(mut ops: impl Iterator<Item = &'a Op>) -> bool {
    ops.all(capturable)
}

/// Whether an operation acts on each row alone (no cache, no state, no other row): it runs on the rows of every sequence of a pass at once.
pub(super) fn row_wise(op: &Op) -> bool {
    matches!(
        op,
        Op::EmbedNorm { .. }
            | Op::Linear { .. }
            | Op::F8Lin { .. }
            | Op::AddNorm { .. }
            | Op::GeluMul { .. }
            | Op::Norm { .. }
            | Op::RmsNorm { .. }
            | Op::LayerNorm { .. }
            | Op::NormAdd { .. }
            | Op::GatedNorm { .. }
            | Op::GateUpSilu { .. }
            | Op::GatedResidual { .. }
            | Op::KdaOut { .. }
            | Op::LinearAt { .. }
            | Op::Parts { .. }
            | Op::DepthMix(_)
            // (Inkling 2's: another mix of the rows' sources, a head's clip, columns copied within a row)
            | Op::DepthMixInto { .. }
            // (Inkling 2 Mini's: a later pass's mixes with no norm, its messages and their gates)
            | Op::DepthMixRaw { .. }
            | Op::MsgMix { .. }
            | Op::MsgGate { .. }
            | Op::PassEnd { .. }
            | Op::HeadClip { .. }
            | Op::Cols { .. }
            | Op::Add { .. }
            | Op::MoeEarly { .. }
            | Op::GatedAct { .. }
            | Op::Xielu { .. }
            | Op::Moe(_)
            | Op::Streams
            | Op::StreamsPre { .. }
            | Op::StreamsPost { .. }
            | Op::StreamsHead { .. }
            // (the latent attention runs its products over every row and its caches' parts by sequence itself: `Dyn::seq_parts`)
            | Op::Mla(_)
            | Op::MambaNorm { .. }
            // (DeepSeek-V4's: by row, or over the rows as the pass lays them out; its attention's output is laid out by group over the pass's rows, which its low rank reads)
            | Op::Fp8 { .. }
            // (a block draft head's tap of the model's streams)
            | Op::Tap { .. }
            | Op::CompQ { .. }
            | Op::IdxQ { .. }
            | Op::OGroupLora { .. }
            | Op::OGroupLoraStack { .. }
            // (an attention's heads' mix over the pass's rows as its output lays them out, and its gate of its own product)
            | Op::HeadMix { .. }
            | Op::SigmoidGate { .. }
            // (a value residual's: the source kept, a product's rows laid beside another's, the blend)
            | Op::EmbedKeep { .. }
            // (a layer's input of each row's own two parts)
            | Op::LayerInput { .. }
            | Op::Rows { .. }
            | Op::Blend { .. }
            // (a gated norm's gate of each row's own normed values)
            | Op::NormGate { .. }
            // (an image's rows added at its tokens: each row by its own mark)
            | Op::Deep { .. }
            // (the pass's rows of every GPU's heads' outputs)
            | Op::GatherHeads { .. }
            | Op::Nop
    )
}

/// Whether a description's keys and values can be paged: it has a ring, and every operation that touches one reads it through a block table (the attention layer
/// kind's (a sparse one's too: its keys and values, its indexer's raw keys and pools), the latent attention kind's, the compressed attention kind's: its window, its
/// compressed entries and its indexer's).
pub(super) fn pages_all(d: &super::ModelDesc) -> bool {
    std::iter::once(&d.first).chain(d.layers.iter().flatten()).all(|op| {
        op.rings().is_empty()
            || matches!(
                op,
                Op::Attn(_)
                    | Op::Mla(_)
                    | Op::CompKv { .. }
                    | Op::Compress { .. }
                    | Op::IdxKeys { .. }
                    | Op::IdxPick(_)
                    | Op::CompAttn { .. }
                    | Op::IdxMean { .. }
                    | Op::IdxRegions(_)
                    | Op::IdxDash(_)
            )
    }) && d.layers.iter().flatten().any(|op| !op.rings().is_empty())
}

/// The blocks of a layer group one sequence holds at most (`Dyn::page` caps a group's pool at this many for each user): its window and a chunk (`keep`), or the
/// whole context (None), up to the context, in blocks of `covers` tokens, and one more (the block a window straddles). The planner sizes a sliding layer's ring
/// by it (`plan::sizing`, Gemma 4's `kv_bytes`).
pub(crate) fn seq_blocks(keep: Option<usize>, ctx: usize, covers: usize) -> usize {
    keep.map_or(ctx, |k| k.min(ctx)).div_ceil(covers) + 1
}

/// The blocks of each layer group's pool, from `budget` bytes: one sequence's blocks in every group first (`least[g]`, where the budget holds them all: a sequence alone
/// always fits, as long as the plan's context, which is sized for one where the users share the pools), then every group as many tokens' blocks again (a block of group g
/// is `covers[g]` tokens of each of its rings, `per[g]` bytes a token), none more than `most[g]`; what the groups capped there leave goes to the full groups (`keep[g]`
/// None), as many tokens' again. (As many tokens' blocks alone gave a sliding group, whose bytes a token are most of a model's, as many tokens as the full group
/// where the budget was short of every user's: one sequence then held less than the context the plan gave it.) Where the budget is a block short of that, a full group begins with the blocks
/// of the context alone: the one more in `least` is the block a window straddles (`seq_blocks`), and a plan counts a full group by its context. The bytes are counted in 64 bits: the planner
/// runs in a browser's 32 too.
pub(crate) fn pool_blocks(budget: u64, per: &[usize], covers: &[usize], keep: &[Option<usize>], most: &[usize], least: &[usize]) -> Vec<usize> {
    let bytes = |b: &[usize]| (0..per.len()).map(|g| b[g] as u64 * (covers[g] * per[g]) as u64).sum::<u64>();
    let one: Vec<usize> = (0..per.len()).map(|g| least[g].min(most[g])).collect();
    let context: Vec<usize> = (0..per.len()).map(|g| one[g].saturating_sub(keep[g].is_none() as usize)).collect();
    let base = [one, context].into_iter().find(|b| bytes(b) <= budget).unwrap_or_else(|| vec![0; per.len()]);
    let even = ((budget - bytes(&base)) / per.iter().sum::<usize>().max(1) as u64) as usize;
    let mut blocks: Vec<usize> = (0..per.len()).map(|g| (base[g] + even / covers[g]).min(most[g])).collect();
    let left = budget - bytes(&blocks);
    let full: usize = (0..per.len()).filter(|&g| keep[g].is_none()).map(|g| per[g]).sum();
    if full > 0 {
        let more = (left / full as u64) as usize;
        for g in (0..per.len()).filter(|&g| keep[g].is_none()) {
            blocks[g] = (blocks[g] + more / covers[g]).min(most[g]);
        }
    }
    blocks
}

/// An engine's rings (a draft head's with them), the pools' layer groups of them (`ring_groups`: each ring's, and each group's window and ratio), a token's bytes of each ring in 12-bit pages, and of each group the tokens a block covers, a token's
/// bytes and the window a sequence keeps (`pool_blocks`); `once`: what 12-bit pages spend whatever the sequences.
struct PoolGroups {
    rings: Vec<super::Ring>,
    group: Vec<usize>,
    windows: Vec<(usize, usize)>,
    twelve: Vec<Option<f64>>,
    covers: Vec<usize>,
    per: Vec<usize>,
    keep: Vec<Option<usize>>,
    once: usize,
}

/// The bytes of one sequence's whole context of `ctx` tokens in pools of blocks (`per`, `covers` and `keep` as `pool_blocks`'): a sliding group's window, a full group's every token, as the engine's own
/// refusal counts them (`Dyn::page`).
fn context_bytes(ctx: usize, per: &[usize], covers: &[usize], keep: &[Option<usize>]) -> u64 {
    let blocks = |g: usize| if keep[g].is_some() { seq_blocks(keep[g], ctx, covers[g]) } else { ctx.div_ceil(covers[g]) };
    (0..per.len()).map(|g| (blocks(g) * covers[g] * per[g]) as u64).sum()
}

/// The pools' layer groups of `rings`, of which the engine holds those `held` says (`Dyn::page`): a group is the rings of one window and one ratio (a ring it does not
/// hold, a group of its own). Each ring's group, and each group's window (0: the whole context; usize::MAX: rings not held) and ratio.
pub(crate) fn ring_groups(rings: &[super::Ring], held: &[bool]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut windows: Vec<(usize, usize)> = Vec::new();
    let mut group = Vec::with_capacity(rings.len());
    for (r, ring) in rings.iter().enumerate() {
        let w = (if held[r] { ring.window } else { usize::MAX }, ring.ratio.max(1));
        if !windows.contains(&w) {
            windows.push(w);
        }
        group.push(windows.iter().position(|&x| x == w).expect("just added"));
    }
    (group, windows)
}

/// How a description's sequences hold their keys and values on the executor (`Dyn::serve_rows`): one sequence alone (an operation keeps a sequence's data outside
/// its rings and states: `one_sequence_op`), in pools of blocks they share (`pages_all`), or each in rings of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hold {
    One,
    Pooled,
    Own,
}

/// What a description's sequences take on the executor beside its weights, the whole model on one GPU with no draft model (`Dyn::serve_rows`; keys and values in
/// bf16), at a context and a prompt chunk: the one rule a plan's keys, values and states are sized by (src/plan.rs `sizing`) and the loader takes a plan's bytes by
/// (`Dyn::take_plan`): a plan never promises more than the pools hold, and the pools never take more than the plan gives them.
#[derive(Clone, Debug)]
pub(crate) struct SeqRoom {
    pub hold: Hold,
    /// A sequence's recurrent states (every state of the description, each at least the 4 bytes a buffer takes), and whether the engine keeps a copy of each
    /// sequence's at its mark and a pool of them at block boundaries (`ModelStep::keeps`, `snaps::count`).
    pub state: u64,
    pub marks: bool,
    /// One sequence's rings as the engine loads them (each ring's rows at the context: `Ring::rows`).
    pub rings: u64,
    /// The pools' groups (`ring_groups`): each one's bytes a token (bf16), the tokens a block covers, the blocks one sequence holds of it at most (`seq_blocks` of
    /// its window and a chunk, else the whole context), and a block's bytes of its rings (block 0 of each group, which no sequence holds, is one).
    pub per: Vec<usize>,
    pub covers: Vec<usize>,
    pub least: Vec<usize>,
    pub block: Vec<u64>,
    /// A sliding group's window and a chunk (None: a full group), and the context.
    pub keep: Vec<Option<usize>>,
    ctx: usize,
    /// What the pools spend once whatever the sequences where their keys and values are in 12-bit pages (`kv12::once_bytes` of the rings the pages take:
    /// `SeqRoom::pages`); none in bf16.
    pub once: u64,
}

/// Whether the engine keeps a model's states at each sequence's mark and at block boundaries, where it has states and no draft model (`ModelStep::keeps`): unless
/// GLYD_ENGINE_KEEP=0 or GLYD_ENGINE_BATCH_PREFILL=0 (`batch_prefill`) says not. The plan counts the marks by this too (`SeqRoom::of`, `sizing::pools_of`), so
/// `fit`, `run` and `serve` plan alike with either switch.
pub(crate) fn marks_kept() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GLYD_ENGINE_KEEP").is_none_or(|v| v != "0")) && batch_prefill()
}

/// Whether the prompts of sequences that arrive together run in one pass (a step of their rows: by default), or each prompt in a pass of its own, the rows
/// that decode in passes of at most `EXACT_ROWS`, and no finished sequence kept (`marks_kept`), so that every reply is the reply alone, bit for bit: the
/// product's GLYD_ENGINE_BATCH_PREFILL=0 (docs/serve-api.md). The one reader of it: the engine's steps (through `Dyn::prompts_together`, which exact replies
/// held one a pass turn off on their engine too: `ExactWay::OneAPass`), the plan's sequences and the checks that hold replies to the bit.
pub(crate) fn batch_prefill() -> bool {
    #[cfg(test)]
    if let Some(on) = BATCH_PREFILL_ASKED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GLYD_ENGINE_BATCH_PREFILL").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's word in place of GLYD_ENGINE_BATCH_PREFILL on its thread (`batch_prefill`): the switch at 0 and at 1 in one process.
    pub(crate) static BATCH_PREFILL_ASKED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether this process serves exact replies (`--exact-replies`, `set_exact`): a request's reply is the same bits whether it runs alone, beside other requests, goes on
/// from what the cache kept, or is sent back and run again (for room, or for the KV cache made another size). A model takes it one of two ways (`ExactWay`, said at
/// its start by `Dyn::exact_way`); a model neither way holds is refused at the start, in words (`Dyn::exact_refusal`).
///
/// Batched (`ExactWay::Batched`), with batching and the kept prompts left on. What holds it, each read from here through `Dyn::exact_rows`:
///   - a row's products are computed by what the row is, never by the pass's rows (`Dyn::lin`): a row that decodes in launches of at most `EXACT_ROWS` rows of the step
///     product, a prompt's row in tiles of the prompt kernel (`fold::TILE` rows a launch, whose plan no row count changes);
///   - a prompt's rows take the attention's prompt kernel whatever the chunk's length, a row that decodes the decode kernel (`Dyn::attn_read`);
///   - a pass runs eager or as a graph of its rows that decode, never in pieces captured for another pass's split of rows;
///   - the scheduler keeps, names and shares a sequence's prompt alone, never the keys and values of a token it wrote in a decode step (`Sched::exact`).
///
/// One a pass (`ExactWay::OneAPass`), as GLYD_ENGINE_BATCH_PREFILL=0 runs every model (`Dyn::prompts_together`): each prompt in a pass of its own, chunked as it is
/// alone; rows that decode in passes of at most `EXACT_ROWS`, a model with experts not held to the bit there one sequence a step (`rows_exact`); nothing kept, so nothing is gone on from.
/// In both, a sequence run again from its tokens reads its prompt as a prompt and what it wrote a step each (`ModelStep::replays`).
pub(crate) fn exact() -> bool {
    EXACT.load(std::sync::atomic::Ordering::Relaxed)
}

static EXACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--exact-replies` for this process, said before a model is loaded (`exact`).
pub fn set_exact(on: bool) {
    EXACT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Why this process's model reads no images or clips although its config says it could (`set_media_off`), in the words a refusal of one adds.
static MEDIA_OFF: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// This process's model is served for text alone, for the reason `why`: a request with an image or a clip is refused with it after the text-only words
/// (`media_off_note`). The first reason said stands.
pub(crate) fn set_media_off(why: String) {
    let _ = MEDIA_OFF.set(why);
}

/// What a refusal of an image or a clip adds where the model was left to read text alone (`set_media_off`): why. Empty elsewhere.
pub fn media_off_note() -> &'static str {
    MEDIA_OFF.get().map_or("", String::as_str)
}

/// The two ways exact replies (`exact`) are held on a model (`Dyn::exact_way`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactWay {
    /// Requests batched and kept prompts gone on from, every row computed by what it is (`Dyn::batched_refusal` says None).
    Batched,
    /// Prompts one a pass and nothing kept, as GLYD_ENGINE_BATCH_PREFILL=0 runs: the way of a model the batched way does not hold.
    OneAPass,
}

/// The way the last model this process made ready with exact replies holds them (`ExactWay`; None: none has been), for what a server says of itself at its start.
pub fn exact_way_taken() -> Option<ExactWay> {
    match EXACT_WAY.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(ExactWay::Batched),
        2 => Some(ExactWay::OneAPass),
        _ => None,
    }
}

static EXACT_WAY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The way the model made ready now holds them (`exact_way_taken`): said by an engine of another kind than `Dyn`, a Mac's.
#[cfg(target_os = "macos")]
pub(crate) fn exact_way_is(way: ExactWay) {
    let n = match way {
        ExactWay::Batched => 1,
        ExactWay::OneAPass => 2,
    };
    EXACT_WAY.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// Whether this process's model holds exact replies: they were asked for (`exact`) and the engine took a way of holding them (`exact_way_taken`). What a
/// server says of itself.
pub(crate) fn exact_held() -> bool {
    exact() && exact_way_taken().is_some()
}

/// What `--exact-replies` is refused with: the model's name is the caller's to say, `why` what of it the mode does not hold.
pub(crate) fn exact_refused(why: &str) -> String {
    format!("exact replies (--exact-replies) are not held for this model: {why}. Without the flag it is served as before, a reply then able to differ in its last bits by what runs beside it (docs/serve-api.md, Exact replies)")
}

impl Dyn {
    /// Why exact replies (`exact`) are held for this model by neither way (`ExactWay`), in words; None where one way holds them. Refused: a draft model (its rounds
    /// verify several tokens in one pass, and a sequence sent back runs again a step each), an expert
    /// cache that has the computer compute some pairs (the host sums a pair in another order than the GPU, and which pairs it takes turns on the copies' timing:
    /// `logits::host_experts`), and layers in the computer's memory.
    ///
    /// Held, whichever way the layers take:
    ///   - images and clips: a tower reads one at a time, cut by its shape alone, and its rows are copied to their tokens' places in the pass
    ///     (`Dyn::stage_images`); from there they are a prompt's rows as any other, each turned by its own position (`Dyn::rope3`);
    ///   - 12-bit pages: whatever form a page took by what the pools held, each reader makes the bf16 values of it before it adds, and a step whose page found no
    ///     room is discarded and its sequence run again as it first ran (`Sched::replays`). A prompt's rows read the pages unpacked (`Dyn::attn_read`).
    pub(crate) fn exact_refusal(&self) -> Option<String> {
        if self.draft.is_some() {
            return Some("it runs with a draft model, whose rounds verify several tokens in one pass (--no-draft serves it without)".into());
        }
        if self.stores().iter().any(|s| s.wants_cpu()) {
            return Some(
                "its expert cache has the computer compute some experts' products, in another order than the GPU's, and which ones it computes turns on when copies land"
                    .into(),
            );
        }
        if self.big.ram.is_some() {
            return Some("some of its layers are kept in the computer's memory".into());
        }
        if self.big.d.blocks.is_some() {
            return Some("it is a text diffusion model, which writes a block of tokens at a time".into());
        }
        None
    }

    /// The way exact replies are held for this model (`ExactWay`): batched where `batched_refusal` says None, else one a pass; refused in words (`exact_refusal`)
    /// where neither holds.
    pub(crate) fn exact_way(&self) -> std::result::Result<ExactWay, String> {
        if let Some(why) = self.exact_refusal() {
            return Err(why);
        }
        Ok(if self.batched_refusal().is_none() { ExactWay::Batched } else { ExactWay::OneAPass })
    }

    /// With exact replies on (`exact`), this model's way said and taken before its first pass (`serve_rows`, `Gen::reply`): refused in words where no way holds.
    pub(super) fn take_exact_way(&mut self) -> Result<()> {
        if !exact() {
            return Ok(());
        }
        // (on a GPU of a group the way is the group's, told to every GPU before this: `take_exact_part`)
        if super::tp::comm().is_none() {
            let way = match self.exact_way() {
                Ok(w) => w,
                Err(why) => return err(exact_refused(&why)),
            };
            self.exact_one = way == ExactWay::OneAPass;
        }
        EXACT_WAY.store(if self.exact_one { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// On a GPU of several that hold the model together (a stage of its layers, or a slice of every layer): whether its part's rows are held to the bit as the
    /// batched way holds them (`batched_refusal`), or a refusal in words where neither way holds. Stages pass one sequence at a time, and either keeps no finished
    /// prompt, so there a reply is the reply alone either way; the way picks the kernels, which are to be those one GPU picks, and every layer across the GPUs a
    /// step in one pass where it is the batched way's (`rows_apart`): every GPU's word is asked, then told to all (`take_exact_part`).
    ///
    /// Refused where a slice's product is cut otherwise than the whole matrix's: the FP8 format's, whose grid is of the rows it is given.
    pub(super) fn exact_part(&self) -> Result<bool> {
        let part = |m: &crate::f8::F8Mat| m.whole_n() != m.n;
        let sliced = self.big.mats.iter().any(|m| matches!(m, super::Mat::F8(f) if part(f)))
            || self.big.f8.iter().any(part)
            || self
                .big
                .moe
                .iter()
                .filter_map(|b| b.resident())
                .any(|(l, _)| l.f8.as_ref().is_some_and(|f| part(&f.up) || part(&f.down)) || l.shared8.as_ref().is_some_and(|(u, d)| part(u) || part(d)));
        if sliced {
            return err(exact_refused(
                "its FP8 matrices are held as released and sliced across the GPUs, where a slice's sums are not added up as the whole matrix's are (its layers cut \
                 over the GPUs, --split, hold every matrix whole)",
            ));
        }
        match self.exact_refusal() {
            Some(why) => err(exact_refused(&why)),
            None => Ok(self.batched_refusal().is_none()),
        }
    }

    /// The way every GPU of the model takes (`exact_part`): the batched way's kernels, or one a pass's.
    pub(super) fn take_exact_part(&mut self, batched: bool) {
        self.exact_one = !batched;
        // (what a server says of itself: a sequence a pass, nothing kept; every layer across the GPUs says its own where its steps are one pass, `serve_rows`)
        EXACT_WAY.store(2, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether this engine's passes take the batched way's kernels (`exact`, `ExactWay::Batched`): a row's products, attention and pieces by what the row is.
    pub(crate) fn exact_rows(&self) -> bool {
        (exact() && !self.exact_one) || self.exact_pass.get()
    }

    /// Whether prompts that arrive together run in one pass and finished sequences are kept (`batch_prefill`): not with GLYD_ENGINE_BATCH_PREFILL=0, nor where
    /// exact replies are held one a pass on this engine (`ExactWay::OneAPass`).
    pub(crate) fn prompts_together(&self) -> bool {
        batch_prefill() && !self.exact_one
    }

    /// Why this model's replies cannot be held exact the batched way (`ExactWay::Batched`), in words; None where they can. Held: a model (a stage of one: its own
    /// layers; a matrix sliced across GPUs as a whole one is) with no
    /// draft model, whose layers are products of packed matrices, norms, activations and sums that act on each row alone and dense attention that reads every key
    /// (no window, no picked or masked keys), its keys and values in bf16 or 12-bit pages. Everything else takes the one-a-pass way (or is refused, `exact_refusal`) until it
    /// is shown to hold batched: experts (a product over the experts groups the pass's rows by expert), recurrent layers, latent and compressed attention, sliding
    /// windows, matrices held as released in FP8 or dense.
    pub(crate) fn batched_refusal(&self) -> Option<String> {
        let d = &self.big.d;
        if let Some(why) = self.exact_refusal() {
            return Some(why);
        }
        if !self.big.moe.is_empty() || d.layers.iter().flatten().any(|op| matches!(op, Op::Moe(_) | Op::MoeEarly { .. })) {
            return Some("it has experts, whose products group a pass's rows by expert".into());
        }
        if !self.states.is_empty() {
            return Some("it has recurrent layers".into());
        }
        let packed = |w: usize| matches!(self.big.mats.get(w), Some(super::Mat::Packed(_)));
        for op in std::iter::once(&d.first).chain(d.layers[self.stage.layers.0..self.stage.layers.1].iter().flatten()) {
            let ok = match op {
                Op::Linear { w, .. } => packed(*w),
                Op::Attn(a) => !a.picked && a.kept.is_none() && a.prompt_kept.is_none() && a.dash.is_none() && a.window == 0 && !a.warp_only(),
                Op::EmbedNorm { .. }
                | Op::AddNorm { .. }
                | Op::GeluMul { .. }
                | Op::Norm { .. }
                | Op::RmsNorm { .. }
                | Op::LayerNorm { .. }
                | Op::NormAdd { .. }
                | Op::GateUpSilu { .. }
                | Op::GatedAct { .. }
                | Op::Add { .. }
                | Op::GatherHeads { .. }
                | Op::Nop => true,
                _ => false,
            };
            if !ok {
                return Some(format!("one of its layers' operations is not among those held to the bit ({})", op_name(op)));
            }
        }
        if self.stage.last && (!packed(d.lm) || d.post.is_some_and(|w| !packed(w))) {
            return Some("its head's matrix is not a packed one".into());
        }
        if d.rings.iter().any(|r| r.window != 0 && r.window != usize::MAX || !r.values || r.ratio > 1) {
            return Some("one of its attention layers keeps a window, keys alone or compressed entries".into());
        }
        None
    }

    /// Exact replies, at the start of a server and once: this GPU's kernels held to what the mode rests on, on this model, with `k` sequences made ready
    /// (`serve_rows`). The mode's kernels were measured on one GPU class (benchmarks/gpu/rtx4080s-exact-replies-2026-12-06); on any GPU a kernel that gave a row
    /// other bits by the rows launched with it would break the promise unseen, so a few passes are compared here, bit for bit, and a difference refuses the mode in
    /// words. A prompt of 40 tokens whole, in chunks of 17 and 23, and its last token again from the kept prompt; the step after it alone, with another
    /// sequence's row (16 more where the step holds 17), and with another sequence's prompt chunk of up to 200 rows in the pass; and longer prompts cut at 32, 48 and 1,040. About two dozen passes; every slot is
    /// left empty. Held one a pass (`ExactWay::OneAPass`), where a prompt runs as it does alone and nothing is kept, the step alone and beside other rows only.
    pub(super) fn exact_self_check(&mut self, k: usize) -> Result<()> {
        let (vocab, chunk, window) = (self.big.d.vocab as u32, self.one, ModelStep::window(self));
        if window < 64 || chunk < 2 {
            return Ok(());
        }
        let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| (3 + i * 7919 + seed * 104_729) % vocab).collect() };
        let (p, next) = (toks(40, 1), toks(1, 2)[0]);
        let room = |e: &mut Dyn, slot: i32, upto: usize| -> Result<()> {
            match ModelStep::grow(e, slot, upto)? {
                true => Ok(()),
                false => err(format!("exact replies: no room for the start's check of {upto} tokens in sequence {slot}")),
            }
        };
        // (the prompt in slot 0 in chunks of `by`, its logits after its last token)
        let fill = |e: &mut Dyn, slot: i32, from: usize, t: &[u32], by: usize| -> Result<Vec<f32>> {
            let n = t.len().div_ceil(by);
            for (i, part) in t.chunks(by).enumerate() {
                room(e, slot, from + i * by + part.len() + 1)?;
                ModelStep::prefill(e, &[slot], from + i * by, part, i + 1 == n)?;
            }
            ModelStep::logits(e, 0)
        };
        let step = |e: &mut Dyn, others: &[(i32, usize, u32)], chunk_of: Option<(i32, &[u32])>| -> Result<Vec<f32>> {
            room(e, 0, p.len() + 2)?;
            let slots: Vec<[i32; 1]> = others.iter().map(|o| [o.0]).collect();
            let mut rows = vec![Row::new(next, p.len(), &[0])];
            for (o, sl) in others.iter().zip(&slots) {
                room(e, o.0, o.1 + 2)?;
                rows.push(Row::new(o.2, o.1, sl));
            }
            match chunk_of {
                Some((slot, t)) => {
                    room(e, slot, t.len() + 1)?;
                    ModelStep::round(e, &rows, &[PrefillJob { pages: &[slot], start: 0, tokens: t, last: false }])?;
                }
                None => {
                    ModelStep::decode(e, &rows)?;
                }
            }
            ModelStep::logits(e, 0)
        };
        let same = |what: &str, a: &[f32], b: &[f32]| -> Result<()> {
            let d = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len());
            match d {
                0 => Ok(()),
                d => err(exact_refused(&format!(
                    "on this GPU its kernels did not give the same bits at the start's check ({what}: {d} of {} logits differ), so the mode's promise would not hold here",
                    a.len()
                ))),
            }
        };
        let whole = fill(self, 0, 0, &p, chunk.min(p.len()))?;
        let alone = step(self, &[], None)?;
        ModelStep::release(self, &[0])?;
        if chunk >= 23 && !self.exact_one {
            same("a prompt in chunks of 17 and 23 tokens against the prompt whole", &whole, &fill(self, 0, 0, &p, 17.min(chunk))?)?;
            ModelStep::release(self, &[0])?;
        }
        fill(self, 0, 0, &p, chunk.min(p.len()))?;
        if !self.exact_one && ModelStep::resume(self, 0, p.len() - 1)? == p.len() - 1 {
            same("a prompt's last token run again from the kept prompt", &whole, &fill(self, 0, p.len() - 1, &p[p.len() - 1..], 1)?)?;
        }
        ModelStep::release(self, &[0])?;
        // (a prompt cut where the scheduler cuts one beside replies, and gone on with from a kept start: at 32 and 48, and at 1,040, past a chunk, where a sequence and the cache
        // hold one so long. The last row's logits rest on every row before it)
        for cut in [32usize, 48, 1_040].into_iter().filter(|&c| !self.exact_one && c + 24 <= window).collect::<Vec<_>>() {
            let long = toks(cut + 23, 4);
            if !ModelStep::grow(self, 0, long.len() + 1)? {
                ModelStep::release(self, &[0])?;
                break;
            }
            let whole = fill(self, 0, 0, &long, chunk.min(long.len()))?;
            ModelStep::release(self, &[0])?;
            // (up to the cut without a last row, then on from it)
            let mut from = 0;
            while from < cut {
                let to = cut.min(from + chunk);
                room(self, 0, to + 1)?;
                ModelStep::prefill(self, &[0], from, &long[from..to], false)?;
                from = to;
            }
            same(
                &format!("a prompt of {} tokens cut at {cut} against the prompt whole", long.len()),
                &whole,
                &fill(self, 0, cut, &long[cut..], chunk.min(23))?,
            )?;
            ModelStep::release(self, &[0])?;
        }
        // (the step beside other sequences' rows: one, and 16 where the step holds them)
        for n in [1usize, 16].into_iter().filter(|&n| n < k) {
            fill(self, 0, 0, &p, chunk.min(p.len()))?;
            let mut others = Vec::new();
            for j in 1..=n {
                let q = toks(5 + j % 3, 10 + j as u32);
                room(self, j as i32, q.len() + 1)?;
                ModelStep::prefill(self, &[j as i32], 0, &q, false)?;
                others.push((j as i32, q.len(), toks(1, 40 + j as u32)[0]));
            }
            same(&format!("a row that decodes beside {n} other sequences' rows against the row alone"), &alone, &step(self, &others, None)?)?;
            ModelStep::release(self, &(0..=n as i32).collect::<Vec<_>>())?;
        }
        // (the step in a pass with another sequence's prompt chunk)
        let beside = 200.min(chunk.saturating_sub(1)).min(window.saturating_sub(2));
        let one_step = ModelStep::one_step(self);
        if k >= 2 && beside >= 1 && one_step {
            fill(self, 0, 0, &p, chunk.min(p.len()))?;
            same(
                &format!("a row that decodes in a pass with a prompt's chunk of {beside} against the row alone"),
                &alone,
                &step(self, &[], Some((1, &toks(beside, 3))))?,
            )?;
            ModelStep::release(self, &[0, 1])?;
        }
        Ok(())
    }

    /// Exact replies: the packed matrices of the layers and the head whose prompt rows take the prompt kernel's tile, and those whose prompt rows take the step
    /// product as its rows that decode do (`Dyn::lin_exact`: a matrix's own matter, `fold::tile_takes`).
    #[cfg(feature = "dev")]
    pub(crate) fn exact_forms(&self) -> (usize, usize) {
        let d = &self.big.d;
        let packs = (0..self.big.mats.len()).filter(|&k| k != d.embed).filter_map(|k| self.big.mats[k].packed_opt());
        packs.fold((0, 0), |(t, s), p| if crate::fold::tile_takes(&p.pack) { (t + 1, s) } else { (t, s + 1) })
    }
}

/// Whether this process's engines that no plan sized take their pools (and an expert cache its places: src/dynamic/qwen4x.rs) from the GPU's free memory: a
/// development check's, which says so (`size_by_free_memory`). Every product path (`run`, `serve`, `fit`, Ibis's `qwenserve`) loads by its plan
/// (`Dyn::take_plan`, `split::open_plan`); an engine no plan sized is refused in words where none says so.
static FREE_SIZED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Said by a development check (`glyd-engine`'s development commands): its engines that no plan sized size their pools and an
/// expert cache's places from the GPU's free memory (`free_sized`).
pub fn size_by_free_memory() {
    FREE_SIZED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether an engine no plan sized may take the GPU's free memory (`size_by_free_memory`; a unit test is a development check).
pub(crate) fn free_sized() -> bool {
    cfg!(test) || FREE_SIZED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The refusal of an engine no plan sized, in a process that did not say it sizes engines from the GPU's free memory (`free_sized`): what to do is the plan's.
pub(crate) fn unplanned<T>(what: &str) -> Result<T> {
    err(format!("no plan sized {what}: every product path loads by its plan (a development check sizes it from the GPU's free memory and says so)"))
}

/// Whether the engine pages a description's keys and values where it can (`pages_all`): unless a development build's GLYD_ENGINE_PAGED=0 says not.
pub(super) fn paging_asked() -> bool {
    crate::tune!("GLYD_ENGINE_PAGED").is_none_or(|v| v != "0")
}

impl SeqRoom {
    /// The rule for the description `d` at `ctx` tokens of context and prompt chunks of `chunk`, rounded as the engine rounds them (`Dyn::build`).
    pub(crate) fn of(d: &super::ModelDesc, ctx: usize, chunk: usize) -> SeqRoom {
        SeqRoom::beside(d, &[], ctx, chunk)
    }

    /// `of` with the rings `head` beside the model's own: a draft head's, which follows every sequence of the model and has its keys and values in the same pools
    /// (`Dyn::head_follows`).
    pub(crate) fn beside(d: &super::ModelDesc, head: &[super::Ring], ctx: usize, chunk: usize) -> SeqRoom {
        let every: Vec<super::Ring> = d.rings.iter().chain(head).cloned().collect();
        let (ctx, chunk) = (ctx.div_ceil(16) * 16, chunk.max(1));
        let hold = match (one_sequence_op(d).is_some(), pages_all(d) && paging_asked()) {
            (true, _) => Hold::One,
            (false, true) => Hold::Pooled,
            (false, false) => Hold::Own,
        };
        let state = d.states.iter().map(|&b| b.max(4) as u64).sum::<u64>();
        let room = |r: &super::Ring, rows: usize| (rows * r.nk * r.d * 2 * (1 + r.values as usize)) as u64;
        let rings = every.iter().map(|r| room(r, r.rows(ctx, chunk))).sum();
        let (group, windows) = ring_groups(&every, &vec![true; every.len()]);
        let (mut per, mut block) = (vec![0usize; windows.len()], vec![0u64; windows.len()]);
        for (r, ring) in every.iter().enumerate() {
            per[group[r]] += ring.token_bytes();
            block[group[r]] += room(ring, BLOCK);
        }
        let covers: Vec<usize> = windows.iter().map(|w| BLOCK * w.1).collect();
        let keep: Vec<Option<usize>> = windows.iter().map(|&(w, _)| (w > 0 && w != usize::MAX).then_some(w + chunk)).collect();
        let least = keep.iter().zip(&covers).map(|(&k, &c)| seq_blocks(k, ctx, c)).collect();
        SeqRoom { hold, state, marks: !d.states.is_empty() && marks_kept(), rings, per, covers, least, block, keep, ctx, once: 0 }
    }

    /// The rule for `d` with its keys and values in the executor's 12-bit lossless pages, as `Dyn::page` makes the pools of a loader that set the model's tables
    /// (`set_kv12`): each ring the pages take (`twelve_bit_rings`) at their bytes a token (`kv12::token_bytes`; `Lossless::token_bytes` asks the library the same
    /// sizes), the others bf16, and what their pools spend once (`kv12::once_bytes`); block 0 of each group counted at bf16's, as the pools' budget takes it
    /// (`pool_budget`). None where no ring is held in 12-bit pages.
    pub(crate) fn pages(d: &super::ModelDesc, ctx: usize, chunk: usize) -> Option<SeqRoom> {
        let taken = twelve_bit_rings(d);
        if taken.iter().all(Option::is_none) {
            return None;
        }
        let mut s = SeqRoom::of(d, ctx, chunk);
        let (group, _) = ring_groups(&d.rings, &vec![true; d.rings.len()]);
        s.per.iter_mut().for_each(|p| *p = 0);
        for (r, ring) in d.rings.iter().enumerate() {
            s.per[group[r]] += taken[r].map_or(ring.token_bytes(), |k| super::kv12::token_bytes(k.heads, k.channels, k.one) as usize);
        }
        s.once = super::kv12::once_bytes(&taken.into_iter().flatten().collect::<Vec<_>>(), ctx.div_ceil(16) * 16, chunk.max(1));
        Some(s)
    }

    /// The bytes of `users` sequences where every one holds the whole context: the most a plan gives them (`plan`'s bound), what a plan's keys and values reserve for
    /// its users in the worst case (both formats are lossless: a plan takes the 12-bit pages only where they reserve no more than bf16, src/plan.rs `size_dynamic_at`).
    pub(crate) fn most_bytes(&self, users: usize) -> u64 {
        match self.hold {
            Hold::Pooled => self.fixed(users) + self.budget_of(users),
            Hold::Own => self.fixed(users),
            Hold::One => self.fixed(1),
        }
    }

    /// The pools' budget (`pool_blocks`'s) of `k` sequences' blocks in every group, each one's at most (`least`): what one sequence's context takes, and every user's.
    pub(crate) fn budget_of(&self, k: usize) -> u64 {
        (0..self.per.len()).map(|g| k as u64 * self.least[g] as u64 * self.covers[g] as u64 * self.per[g] as u64).sum()
    }

    /// What `users` sequences take whatever their keys and values: pooled, their states, where the engine keeps them, a copy of each at its mark and the pool of
    /// copies at block boundaries, each group's block 0 and what 12-bit pages spend once (`once`); each in its own rings, every one's rings and states and its
    /// mark's copy; one alone, its rings and states.
    fn fixed(&self, users: usize) -> u64 {
        self.fixed_with(users, self.copies_most())
    }

    /// `fixed` with `copies` states in the pool of copies at block boundaries.
    fn fixed_with(&self, users: usize, copies: usize) -> u64 {
        let (u, m) = (users as u64, self.marks as u64);
        match self.hold {
            Hold::One => self.rings + self.state,
            Hold::Own => u * (self.rings + self.state * (1 + m)),
            Hold::Pooled => u * self.state * (1 + m) + copies as u64 * self.state + self.block.iter().sum::<u64>() + self.once,
        }
    }

    /// The copies of a sequence's states that the pool at block boundaries has where there is room for all of them.
    fn copies_most(&self) -> usize {
        if self.marks && self.hold == Hold::Pooled {
            snaps::count(self.state as usize)
        } else {
            0
        }
    }

    /// The copies that the pool has in a plan of `kv` bytes for `users` sequences: all of them where one sequence's whole context fits beside them, else as many as leave it that. They save
    /// reading a prompt's beginning again and are no part of a reply, so a context comes before them; each sequence's copy at its prompt's end stays. The engine makes its pool by this too (`Dyn::snap_room`).
    pub(crate) fn copies(&self, users: usize, kv: u64) -> usize {
        self.copies_beside(users, kv, context_bytes(self.ctx, &self.per, &self.covers, &self.keep))
    }

    /// `copies` where one sequence's whole context takes `context` bytes (the engine's own count of it, by the pages it holds).
    fn copies_beside(&self, users: usize, kv: u64, context: u64) -> usize {
        let left = kv.saturating_sub(self.fixed_with(users, 0) + context);
        snaps::fewer(self.copies_most(), left / self.state.max(1))
    }

    /// The bytes of `users` sequences where they share one sequence's context: the least a plan gives them (each holding the whole context, the most: `plan` with
    /// no bound).
    pub(crate) fn least_bytes(&self, users: usize) -> u64 {
        match self.hold {
            Hold::Pooled => self.fixed(users) + self.budget_of(1),
            Hold::Own => self.fixed(1),
            Hold::One => self.fixed(1),
        }
    }

    /// The bytes of one sequence with its whole context and none of the pool's copies (`copies`): under them a plan holds no sequence.
    pub(crate) fn bare_bytes(&self) -> u64 {
        match self.hold {
            Hold::Pooled => self.fixed_with(1, 0) + self.budget_of(1),
            Hold::Own | Hold::One => self.fixed(1),
        }
    }

    /// The sequences a plan for `users` holds, and their bytes, where `left` bytes of the GPU are theirs: in pools, every user's states and the pools what is left,
    /// at most every user's context and at least one sequence's (as many users as leave room for that beside their states: they share the pools; where not one does, one with as many of the pool's copies
    /// as fit, `copies`); each in its own rings, as many as fit; one alone. None where not one fits.
    pub(crate) fn plan(&self, users: usize, left: u64) -> Option<(usize, u64)> {
        let users = users.max(1);
        match self.hold {
            Hold::One => (self.fixed(1) <= left).then_some((1, self.fixed(1))),
            Hold::Own => {
                let k = ((left / self.fixed(1).max(1)) as usize).min(users);
                (k >= 1).then(|| (k, self.fixed(k)))
            }
            Hold::Pooled => {
                let Some(k) = (1..=users).rev().find(|&k| self.least_bytes(k) <= left) else {
                    return (self.bare_bytes() <= left).then_some((1, left));
                };
                let pool = (left - self.fixed(k)).clamp(self.budget_of(1), self.budget_of(k));
                Some((k, self.fixed(k) + pool))
            }
        }
    }

    /// The pools' budget (`pool_blocks`') a plan gives `users` sequences in `kv` bytes, of which `once` the 12-bit pages spend once (`kv12::once_bytes`): what their
    /// states, marks, the pool's copies (`copies`) and each group's block 0 leave. (The bf16 rule's, `of`: the loader's own `once`, which `pages` counts in `fixed`.)
    pub(crate) fn pool_budget(&self, users: usize, kv: u64, once: u64) -> u64 {
        self.pool_budget_with(users, kv, once, self.copies(users, kv.saturating_sub(once)))
    }

    /// `pool_budget` beside `copies` states in the pool of copies.
    pub(crate) fn pool_budget_with(&self, users: usize, kv: u64, once: u64, copies: usize) -> u64 {
        kv.saturating_sub(self.fixed_with(users, copies) + once)
    }

    /// Whether `users` sequences keep `notes` bytes of notes beside their recurrent states in a plan's `kv` bytes, by the engine's own rule (`Dyn::page`): there is room for them
    /// (`held_rows::has_room`), and the pools of what is left hold one sequence's whole context in every group.
    pub(crate) fn holds_notes(&self, users: usize, kv: u64, notes: u64) -> bool {
        let budget = self.pool_budget(users, kv, 0);
        let need = |g: usize| if self.keep[g].is_some() { self.least[g] } else { self.ctx.div_ceil(self.covers[g]) };
        let most: Vec<usize> = self.least.iter().map(|l| users * l).collect();
        matches!(self.hold, Hold::Pooled)
            && super::held_rows::has_room(notes, budget, self.budget_of(users))
            && pool_blocks(budget.saturating_sub(notes), &self.per, &self.covers, &self.keep, &most, &self.least).iter().enumerate().all(|(g, &b)| b >= need(g))
    }

    /// What a plan of `kv` bytes for `users` sequences takes more of the GPU for their `notes`, of the `spare` bytes it leaves there: as much as the conversations' own room does not already have beside
    /// every sequence's whole context. None: the notes have no room (`holds_notes`), and the plan takes nothing for them.
    pub(crate) fn noted(&self, users: usize, kv: u64, notes: u64, spare: u64) -> Option<u64> {
        let beside = self.pool_budget(users, kv, 0).saturating_sub(self.budget_of(users));
        let more = notes.saturating_sub(beside).min(spare);
        self.holds_notes(users, kv + more, notes).then_some(more)
    }

    /// What a plan of `kv` bytes for one sequence takes more of the GPU, of the `spare` bytes it leaves there, for places of the states after its guessed rows (src/dynamic/places.rs), and what they
    /// all take: as many as the engine makes of such a room (`places::count`), or as `spare` holds. Several sequences' are of the room they share; one's is its whole context and no more.
    /// None too where the pools would not hold them beside that context (`holds_notes`, the engine's own rule): a plan with fewer of the copies of the states than there could be (`copies`) has more of
    /// those in more bytes, and they come before a guess.
    pub(crate) fn placed(&self, kv: u64, spare: u64) -> Option<(u64, u64)> {
        let budget = self.pool_budget(1, kv, 0);
        let beside = budget.saturating_sub(self.budget_of(1));
        let n = super::places::count(self.state as usize, budget as usize, super::places::MOST, None) as u64;
        let all = n.min((beside + spare) / self.state.max(1)) * self.state;
        let more = all.saturating_sub(beside);
        (all > 0 && self.holds_notes(1, kv + more, all)).then_some((all, more))
    }

    /// The sequences a plan of `kv` bytes holds where each has rings of its own: as many as it has the bytes of, at most `users`, at least one.
    pub(crate) fn own_seqs(&self, users: usize, kv: u64) -> usize {
        ((kv / self.fixed(1).max(1)) as usize).clamp(1, users.max(1))
    }
}

/// The buffers of a step's rows on the executor, and those of a prompt's chunk, beside a model's weights and its sequences' cache, by its description: what `Dyn::set_head_rows` makes for the rows,
/// and what a plan counts (`plan::work_with`), so that the engine and its plan have one count. Not the experts' own scratch.
#[derive(Clone, Debug)]
pub(crate) struct StepRoom {
    vocab: usize,
    /// The most query heads of a layer and the widest head.
    heads: (usize, usize),
    /// The library's decode calls (`attn::calls_of`) and the most kv heads of a layer that makes them, which its splits are counted by.
    calls: Vec<super::attn::Call>,
    kv_heads: usize,
    /// A chunk's activations and the largest matrix as a long prompt's product decodes it.
    chunk: u64,
    /// The parts kernel's partial sums of a round of one sequence's guesses. What it keeps to go back in, for a model with recurrent states, a plan counts apart (`super::guess_room`).
    round: u64,
    /// The room for a prompt's log-probabilities (src/dynamic/score.rs). Counted on each GPU of several too, where a model cut over them makes none: a plan is given each GPU's
    /// room before it knows how many it takes.
    score: u64,
    /// The memory a server's blocks are gathered in on their way to the computer's (`kvhost::GATHER`, the most it takes); 0 of an engine alone, which has no such tier.
    tier: u64,
    /// The states before a prompt's chunks that a Mamba-2 scan keeps between its launches where it scans the chunks beside one another (`kern::ScanParts`), of a chunk's rows, and whether the GPU does so
    /// (`on_gpus`).
    scan: (u64, bool),
    /// The gated mixes' matrices in plain bf16 beside their packs (`mix_parts::plain`), and whether the GPU's engine makes them.
    mixes: (u64, bool),
    /// Of them each layer's, which a part of a model cut over GPUs makes of its own layers alone.
    layer_mixes: Vec<u64>,
    guesses: Guesses,
}

/// How the tokens guessed for a server's replies by prompt lookup ride: in a step of several sequences (`super::rides`), whose rows keep their bits up to `most` of them, `beside` of them guessed at most
/// (a model with recurrent states has so many places for the states after them, src/dynamic/places.rs); or a sequence at a time (`lookup_round`). Or those of the model's own draft head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Guesses {
    InSteps {
        most: usize,
        beside: usize,
    },
    Alone,
    /// By the model's own draft head, which follows all of a step's sequences (`Dyn::head_follows`): `beside` rows in a step of up to `most`.
    ByHead {
        most: usize,
        beside: usize,
    },
}

impl Guesses {
    /// For the description `d`, whose products give a row its own bits in a step of up to `most`.
    fn of(d: &super::ModelDesc, most: usize) -> Guesses {
        match super::rides(d) {
            true => Guesses::InSteps { most, beside: if d.states.is_empty() { usize::MAX } else { super::places::MOST } },
            false => Guesses::Alone,
        }
    }
}

/// What an engine makes whatever its model: the products' workspace, whose parts of a prompt take 40 MiB, the few-row products', the tables, the lists.
const STEP_SMALL: u64 = 128 << 20;

/// The most blocks of the decode's attention a GPU runs at once: two on each of 192 processors. A plan counts by it, as it is made for GPUs that are not here.
const MOST_AT_ONCE: i64 = 2 * 192;

impl StepRoom {
    pub(crate) fn of(d: &super::ModelDesc, chunk: usize) -> StepRoom {
        let attns = || d.layers.iter().flatten().filter_map(|op| if let super::Op::Attn(a) = op { Some(a) } else { None });
        let scans = d.layers.iter().flatten().filter_map(|op| if let super::Op::MambaScan { nh, .. } = *op { Some(nh) } else { None }).max();
        let widest = d.mats.iter().enumerate().filter(|&(i, _)| d.decoded && i != d.lm && i != d.embed).map(|(_, m)| m.rows * m.cols * 2).max().unwrap_or(0);
        StepRoom {
            vocab: d.vocab,
            heads: d.heads(),
            calls: super::attn::calls_of(attns()),
            kv_heads: attns().filter(|a| a.lib_decode()).map(super::AttnOp::kv_heads).max().unwrap_or(1),
            // (and each row's last key, of a model that writes in blocks: `Dyn::pass_blocks`)
            chunk: (d.widths.iter().sum::<usize>() * chunk * 2 + widest + if d.blocks.is_some() { 4 * chunk } else { 0 }) as u64,
            round: StepRoom::parts(d.heads(), super::VERIFY_ROWS) as u64,
            score: super::score::most_bytes(d.vocab, d.hidden, chunk) as u64,
            tier: 0,
            scan: (scans.map_or(0, |heads| super::ScanParts::room(heads, chunk).iter().sum::<usize>()) as u64, false),
            mixes: (StepRoom::mixes(d), false),
            layer_mixes: StepRoom::layer_mixes(d),
            guesses: Guesses::of(d, if may_hold_more(d) { crate::skinny::MOST_ROWS } else { EXACT_ROWS }),
        }
    }

    /// Of a dense model by its config.json's sizes (one attention kind, prompt lookup's drafts in the steps), `chunk` bytes of a prompt chunk's activations.
    pub(crate) fn dense(c: &crate::weights::Config, chunk: u64) -> StepRoom {
        StepRoom {
            vocab: c.vocab,
            heads: (c.heads, c.head_dim),
            calls: super::attn::decode_call(c.heads, c.kv_heads, c.kv_heads, c.head_dim).into_iter().collect(),
            kv_heads: c.kv_heads,
            chunk,
            round: StepRoom::parts((c.heads, c.head_dim), super::VERIFY_ROWS) as u64,
            score: super::score::most_bytes(c.vocab, c.hidden, crate::plan::LOSSY_CHUNK) as u64,
            tier: 0,
            scan: (0, false),
            mixes: (0, false),
            layer_mixes: Vec::new(),
            guesses: Guesses::InSteps { most: crate::skinny::MOST_ROWS, beside: usize::MAX },
        }
    }

    /// The same of a server's engine (`served`), whose blocks go to the computer's memory through some of the GPU's. Also counted where the server is told to keep none there.
    pub(crate) fn of_server(self, served: bool) -> StepRoom {
        StepRoom { tier: if served { super::kvhost::GATHER as u64 } else { 0 }, ..self }
    }

    /// The same on GPUs of the compute capabilities `ccs`, one of which may scan a long prompt's chunks beside one another (`mamba2::beside_on`; `exact`: not where replies are exact). A plan has a GPU's compute
    /// capability and not its processors: a slice of such a GPU keeps room that it does not use.
    pub(crate) fn on_gpus(self, ccs: impl Iterator<Item = (i32, i32)>, exact: bool) -> StepRoom {
        let (mut scan, mut mixes) = (false, false);
        for cc in ccs.filter(|_| !exact) {
            scan |= crate::kern::mamba2::beside_on(cc, i32::MAX);
            mixes |= crate::mix_parts::plain::wanted() && crate::mix_parts::plain::plain_on(crate::fold::gpu_code(cc, ""), i64::MAX);
        }
        StepRoom { scan: (self.scan.0, scan), mixes: (self.mixes.0, mixes), ..self }
    }

    /// The bytes of the mixes of `d` in plain bf16, and of as many as a block of its own draft head has: one before each half of the block and the last (a model without such a head has them counted too).
    pub(crate) fn mixes(d: &super::ModelDesc) -> u64 {
        let each = || d.layers.iter().flatten().filter_map(|op| StepRoom::mix_bytes(d, op));
        each().sum::<u64>() + 3 * each().max().unwrap_or(0)
    }

    /// The bytes of the mixes of each layer of `d` in plain bf16.
    fn layer_mixes(d: &super::ModelDesc) -> Vec<u64> {
        d.layers.iter().map(|ops| ops.iter().filter_map(|op| StepRoom::mix_bytes(d, op)).sum()).collect()
    }

    /// The bytes of `op` of `d` in plain bf16, where it is such a mix.
    fn mix_bytes(d: &super::ModelDesc, op: &super::Op) -> Option<u64> {
        let (down, _, inject) = op.gated_mix()?;
        let rank = d.mats[down].rows;
        crate::mix_parts::plain::takes(d.hidden, d.streams(), rank).then(|| crate::mix_parts::plain::bytes(d.hidden, rank, inject.is_some()) as u64)
    }

    /// Of what is kept (`kept_bytes`), the bytes of each of `layers` layers that only the GPU with that layer has; zeros where it has none.
    pub(crate) fn kept_by_layer(&self, layers: usize) -> Vec<u64> {
        match self.mixes.1 && self.layer_mixes.len() == layers {
            true => self.layer_mixes.clone(),
            false => vec![0; layers],
        }
    }

    /// What such a scan keeps between its launches, and the mixes in plain bf16; 0 on another GPU, or of a model without either. None of the figures a plan holds at the least has any of it (`plan::work_with`):
    /// the engines they were measured on had no such buffers.
    pub(crate) fn kept_bytes(&self) -> u64 {
        [self.scan, self.mixes].iter().filter(|x| x.1).map(|x| x.0).sum()
    }

    /// The logits of `rows` rows, floats.
    pub(crate) fn logits(vocab: usize, rows: usize) -> usize {
        super::LogitRows::bytes_of(vocab, rows)
    }

    /// The partial sums of `rows` rows of (heads, head width), each of whose keys are read in parts.
    pub(crate) fn parts(heads: (usize, usize), rows: usize) -> usize {
        crate::kern::step_attn::places_of(rows) * heads.0.max(1) * (heads.1 + 2) * 4
    }

    /// All of it for a server of `users` sequences of `ctx` tokens, whose replies' tokens are guessed by prompt lookup or not (`lookup`), the keys and values in 12-bit pages, which have a
    /// workspace of their own, or in bf16 (`pages`).
    pub(crate) fn bytes(&self, users: usize, lookup: bool, ctx: usize, pages: bool) -> u64 {
        // (12-bit pages are not drafted on, `lookup_refusal`)
        let lookup = lookup && !pages;
        let rows = step_rows(users, lookup.then_some(self.guesses));
        STEP_SMALL + self.chunk + self.score + self.tier + if lookup { self.round } else { 0 } + self.rows_bytes(rows, self.splits(ctx), pages)
    }

    /// The parts a head's keys of a context of `ctx` tokens are cut into in the decode's attention, on a GPU of the most processors.
    fn splits(&self, ctx: usize) -> i64 {
        crate::fold::decode_splits_on(1, self.kv_heads as i64, ctx.div_ceil(16).max(1) as i64, MOST_AT_ONCE, super::kvpages::DECODE_FLOOR)
    }

    /// The part of it that grows with the rows, for `rows` of them, a head's keys cut into at most `splits` parts.
    fn rows_bytes(&self, rows: usize, splits: i64, pages: bool) -> u64 {
        let decode = self.decode_bytes(rows, splits) * (1 + pages as usize);
        (StepRoom::logits(self.vocab, rows) + StepRoom::parts(self.heads, rows) + decode) as u64 + crate::plan::draw_rows_bytes(self.vocab, rows)
    }

    /// The workspace of the decode's attention for `rows` rows.
    fn decode_bytes(&self, rows: usize, splits: i64) -> usize {
        super::attn::calls_room(&self.calls, rows, splits, crate::fold::kv_decode_workspace).unwrap_or(0)
    }
}

/// What a model's own draft head that follows a server's sequences takes beside its weights, its keys and values and the places (`Dyn::follow_room`), by its description and the model's: its activations
/// of a prompt chunk up to its last attention's keys and of a step's rows from there on (`follow::Brief`), the states of a chunk that it reads after the step or later, its logits; and what the
/// model's own buffers take more for the rows its guesses fill than `StepRoom` counts.
#[derive(Clone, Debug)]
pub(crate) struct HeadRoom {
    chunk: u64,
    /// The width of its activations that a step's rows alone have.
    few: usize,
    vocab: usize,
    steps: StepRoom,
    /// The query heads and their width that the parts kernel's sums are made for: the head's where they are more than the model's, whose rows' attention takes the same room (`heads_beside`).
    parts: (usize, usize),
    /// The rows of a block of a block draft model, whose passes are of whole blocks (`block::pass_rows`); 0 for a head of another form.
    block: usize,
    /// The most rows of a step with guesses (`guess_rows`), and of one whose logits are read.
    most: usize,
    heads: usize,
    /// The bytes of a guessing row besides those, and the most guesses for a sequence that places are planned for.
    row: usize,
    each: usize,
    /// The most tokens copied from its own text for a server's only sequence (`copies_alone`).
    alone: usize,
    /// The guesses a sequence has lists for: all that the head was loaded to make, also where those are more than places are planned for. And the bytes of `row` that each of them takes.
    deep: usize,
    guess: usize,
    /// Those of `row` that are in the lists the passes are queued with, which a pass of a whole block has though the step has fewer rows.
    queued: usize,
    /// The tokens of a pass, which a step with guesses has no more rows than.
    tokens: usize,
}

/// What a row of a pass takes of the experts' scratch (`moe::Sizes`), by a block's sizes: its experts and how many of them a token takes, their width inside and the one they read, whether they are
/// gated, and the widest matrix of the expert every token takes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ExpertRow {
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub width: usize,
    pub gated: bool,
    pub shared: usize,
}

impl ExpertRow {
    fn bytes(&self) -> usize {
        let first = self.inter * (1 + self.gated as usize);
        // (a choice: its number twice, its weight, its places in the plan and the board, its rows of the two products and of the activation, and the second product's partial sums)
        let choice = 56 + 2 * first.max(self.width) + 2 * self.inter + 4 * self.width;
        8 * self.experts + self.top_k * choice + self.width / 16 + 8 * self.shared + 8
    }
}

/// The GPU memory that passes of `pass` rows take more than those of `chunk` rows, for a model of the description `d` and the blocks of experts `moe`, beside what grows with a step's rows that decode
/// (`StepRoom`). None: an operation of it takes a room for each row that grows with the context (an indexer's masks, a window that keeps the prompt) or is not counted (weighted picks, DeepSeek-V4's
/// compressed attention), so that a long pass would cost its conversations their room.
pub(crate) fn longer_pass(d: &super::ModelDesc, moe: &[ExpertRow], chunk: usize, pass: usize) -> Option<u64> {
    if d.v4.is_some() || super::keeps_prompt(d) || d.blocks.is_some() {
        return None;
    }
    // (the positions, the ids, the lists of the rows, a picture's rows beside; and the larger partial sums of the library's prompt products (`Dyn`'s workspace), which grow with the rows for every matrix that
    // the product of many rows does not read: an expert's, a shared expert's, a lossless one. Nothing else counts those)
    let mut row = 4096 + 8 * d.hidden;
    let (mut mla, mut delta, mut pick) = (0, 0, 0);
    for op in d.layers.iter().flatten() {
        match op {
            super::Op::IdxPick(x) => pick = pick.max(super::picked::PickRun::row_bytes(x)?),
            super::Op::Mla(a) => mla = mla.max(super::mla::MlaRun::row_bytes(a)?),
            // (`GdnWs`)
            super::Op::GdnDelta { nk, nv, .. } => delta = delta.max(392 * nv + 512 * nk),
            _ => {}
        }
    }
    row += mla + delta + pick + moe.iter().map(ExpertRow::bytes).max().unwrap_or(0);
    let steps = |rows: usize| StepRoom::of(d, rows).chunk + super::score::most_bytes(d.vocab, d.hidden, rows) as u64;
    Some(steps(pass).saturating_sub(steps(chunk)) + (pass.saturating_sub(chunk) * row) as u64)
}

/// Whether prompts share a pass by what it costs (`ModelStep::pass_fixed`) on a GPU of this code (`fold::gpu_code`) and so many processors: a whole Hopper GPU. A server of 1 to 16 users on a large
/// GeForce card of the Ada generation gained nothing by it. The other classes were not measured, and their recorded replies are of passes shared by `prefill_shared`.
pub(super) fn shares_by_cost(code: i64, sms: i32) -> bool {
    crate::fold::whole_hopper(code, sms.into())
}

/// A development build's GLYD_ENGINE_BY_COST: prompts share a pass by its cost on any GPU (1) or on none (0), for the times and the replies of a class before and after. None: as its class does.
pub(crate) fn by_cost_asked() -> Option<bool> {
    crate::tune!("GLYD_ENGINE_BY_COST").map(|v| v != "0")
}

impl HeadRoom {
    /// What passes of `pass` rows take more of it than those of `chunk`, which it is counted for.
    pub(crate) fn longer(&self, chunk: usize, pass: usize) -> u64 {
        self.chunk / chunk.max(1) as u64 * pass.saturating_sub(chunk) as u64
    }

    pub(crate) fn of(head: &super::ModelDesc, model: &super::ModelDesc, chunk: usize) -> HeadRoom {
        let every = match super::follow::last_keys(head) {
            // (a draft model that reads the model's rings has a row a sequence, or those of the step it is queued behind, and nothing of a chunk but the states)
            _ if super::head::reads_rings(head) => [false; super::SLOTS],
            Some(at) => super::follow::every_rows_slots(head, at),
            None => [true; super::SLOTS],
        };
        let width = |all: bool| head.widths.iter().zip(every).filter(|x| x.1 == all).map(|x| (*x.0).max(1)).sum::<usize>();
        let blocks = super::block::front(head).is_some();
        // (the states of a chunk twice: those the pass moves, which a head of the model's streams needs no copy of, and those read later. Of a block draft model, those the model leaves for it and those read later)
        let states = head.width(super::Slot::Hid) * (1 + (blocks || super::head::state(head) == super::Slot::H) as usize);
        let each = if blocks { super::block::guesses_beside(model, head) } else { crate::plan::head_guesses() };
        // (its places in the lists of `follow::Follows`, a block drafter's choice among pairs, and what a guess for a reply that draws is drawn with)
        let row = |each: usize| super::follow::row_bytes(head, each) + super::block::row_bytes(head) + super::drawn::row_bytes(head, each);
        HeadRoom {
            chunk: ((width(true) + states) * chunk * 2) as u64,
            few: width(false),
            vocab: head.vocab,
            steps: StepRoom::of(model, chunk),
            parts: super::heads_beside(model, Some(head)),
            block: super::block::pass_rows(head, 0),
            most: guess_rows(model, blocks).min(chunk),
            heads: head_rows(blocks),
            row: row(each),
            each,
            alone: super::copies_alone(model),
            deep: each,
            guess: row(each + 1) - row(each),
            queued: super::behind::row_bytes(each),
            tokens: chunk,
        }
    }

    /// The same on a GPU that takes `every` guess of a head (`takes_every_guess`), or on another.
    pub(crate) fn on(self, every: bool) -> HeadRoom {
        if every {
            HeadRoom { most: BLOCK_ROWS.min(self.tokens), heads: BLOCK_ROWS, ..self }
        } else {
            self
        }
    }

    /// The same, for a head that is loaded to make up to `most` guesses a sequence: places for no more than those, and lists for all of them. A block draft model makes no more than its block has, whatever is asked.
    pub(crate) fn of_guesses(self, most: usize) -> HeadRoom {
        let deep = if self.block > 0 { most.min(self.each) } else { most };
        HeadRoom { each: most.min(self.each), row: self.row + self.guess * deep.saturating_sub(self.deep), deep, ..self }
    }

    /// The most guesses for a sequence that places are planned for.
    pub(crate) fn each(&self) -> usize {
        self.each
    }

    /// The same, for steps of at most `rows` rows.
    #[cfg(test)]
    pub(crate) fn of_rows(&self, rows: usize) -> HeadRoom {
        HeadRoom { most: rows, ..self.clone() }
    }

    /// The most guesses that ride in a step of a server of `users` sequences.
    pub(crate) fn places(&self, users: usize) -> usize {
        crate::plan::guess_places(users, self.most, self.each, self.alone)
    }

    /// The rows of a pass of whole blocks behind a step of `rows`; 0 for a head of another form.
    fn pass(&self, rows: usize) -> usize {
        if self.block > 0 {
            (rows / self.block).max(1) * self.block
        } else {
            0
        }
    }

    /// The lists of its guesses, for steps of up to `rows` rows of `users` sequences (of a pass of whole blocks each row's slot, position and last key too).
    pub(super) fn lists(&self, rows: usize, users: usize) -> usize {
        let pass = self.pass(rows);
        self.row * rows + 12 * pass + self.queued * pass.saturating_sub(rows) + super::drawn::list_bytes(rows, self.deep, users)
    }

    /// For a server of `users` sequences of `ctx` tokens whose steps take up to `beside` guesses.
    pub(crate) fn bytes(&self, users: usize, ctx: usize, beside: usize) -> u64 {
        let guesses = Guesses::ByHead { most: usize::MAX, beside };
        let (rows, counted) = (step_rows(users, Some(guesses)).min(self.heads.max(users)), step_rows(users, Some(self.steps.guesses)));
        let of = |rows: usize| self.steps.rows_bytes(rows, self.steps.splits(ctx), false);
        let pass = self.pass(rows);
        let wider = StepRoom::parts(self.parts, rows.max(pass)).saturating_sub(StepRoom::parts(self.steps.heads, rows));
        self.chunk
            + (self.few * 2 * rows + wider + self.lists(rows, users)) as u64
            + StepRoom::logits(self.vocab, rows) as u64
            + of(rows).saturating_sub(of(counted))
    }
}

/// The rows a server's step can have, which its head has room for: its `users` sequences', and those of the tokens guessed for them where prompt lookup guesses (`guesses`).
pub(crate) fn step_rows(users: usize, guesses: Option<Guesses>) -> usize {
    match guesses {
        // (no more than its sequences' own rows and drafts fill)
        Some(Guesses::InSteps { most, beside }) => {
            let filled = (users * super::VERIFY_ROWS).max(EXACT_ROWS).min(users.saturating_add(beside));
            users.max(drafted_rows(most).min(filled))
        }
        Some(Guesses::Alone) => users.max(super::VERIFY_ROWS),
        Some(Guesses::ByHead { most, beside }) => users.max((users + beside).min(drafted_rows(most))),
        None => users,
    }
}

/// The rings of `d` a server's engine holds in 12-bit pages where its loader sets the model's tables (`Dyn::page`): each ring the pages take
/// (`kv12::pages_shape`: heads of 128, 256 or 512 channels the decode takes, or a latent attention's one stream) where the sequences are held in pools of blocks
/// (`Hold::Pooled`), whose pages they are; none where one sequence is held alone or each in rings of its own. A ring's shape, or None where it stays bf16.
pub(crate) fn twelve_bit_rings(d: &super::ModelDesc) -> Vec<Option<super::kv12::KvShape>> {
    let pooled = one_sequence_op(d).is_none() && pages_all(d) && paging_asked();
    (0..d.rings.len()).map(|r| super::kv12::pages_shape(d, r).filter(|_| pooled)).collect()
}

/// The rings and the states the layers of stage `st` of `d` read or write (what a stage's engine holds of a sequence: `Dyn::build`).
pub(crate) fn stage_holds(d: &super::ModelDesc, st: &super::Stage) -> (std::collections::BTreeSet<usize>, std::collections::BTreeSet<usize>) {
    let ops = || d.layers[st.layers.0..st.layers.1.min(d.layers.len())].iter().flatten();
    (ops().flat_map(Op::rings).collect(), ops().flat_map(Op::states).collect())
}

/// One sequence's rings and states on the executor at `ctx` tokens and prompt chunks of `chunk` (`SeqRoom::rings`, `state`), each counted with the first layer of
/// `d` whose operations read or write it (one no layer names, with the first): what the layers of a stage hold of a sequence (`Dyn::build`).
pub(crate) fn layer_rooms(d: &super::ModelDesc, ctx: usize, chunk: usize) -> Vec<u64> {
    let (ctx, chunk) = (ctx.div_ceil(16) * 16, chunk.max(1));
    let ring = |r: usize| {
        let x = &d.rings[r];
        (x.rows(ctx, chunk) * x.nk * x.d * 2 * (1 + x.values as usize)) as u64
    };
    let state = |s: usize| d.states[s].max(4) as u64;
    let mut out = vec![0u64; d.layers.len().max(1)];
    let (mut ring_seen, mut state_seen) = (vec![false; d.rings.len()], vec![false; d.states.len()]);
    for (l, ops) in d.layers.iter().enumerate() {
        for op in ops {
            for r in op.rings() {
                if r < d.rings.len() && !std::mem::replace(&mut ring_seen[r], true) {
                    out[l] += ring(r);
                }
            }
            for s in op.states() {
                if s < d.states.len() && !std::mem::replace(&mut state_seen[s], true) {
                    out[l] += state(s);
                }
            }
        }
    }
    out[0] += (0..d.rings.len()).filter(|&r| !ring_seen[r]).map(ring).sum::<u64>() + (0..d.states.len()).filter(|&s| !state_seen[s]).map(state).sum::<u64>();
    out
}

/// Whether an operation on a sequence's cache or states takes its rows at an offset in a pass over several sequences (`Dyn::rows_before`, `Dyn::cache`, `Dyn::state`): the attention
/// layer kind, the gated delta rule, Kimi delta attention, Mamba-2, DeepSeek-V4's compressed attention.
fn by_sequence(op: &Op) -> bool {
    matches!(
        op,
        Op::Attn(_)
            | Op::GdnConv { .. }
            | Op::GdnDelta { .. }
            | Op::KdaConv { .. }
            | Op::KdaDelta { .. }
            | Op::MambaConv { .. }
            | Op::MambaScan { .. }
            | Op::ShortConv { .. }
            | Op::ConvRes { .. }
            | Op::ConvDyn { .. }
            | Op::CompKv { .. }
            | Op::Compress { .. }
            | Op::IdxKeys { .. }
            | Op::IdxPick(_)
            | Op::CompAttn { .. }
            | Op::IdxMean { .. }
            | Op::IdxRegions(_)
            | Op::IdxDash(_)
            | Op::NgramRows(_)
            | Op::NgramAdd(_)
    )
}

/// The first operation of a description that keeps something of a sequence outside the rings and states each sequence holds (`Dyn::add_seqs`, `Dyn::select`
/// swaps those): neither one that acts row by row (it keeps nothing) nor one that takes a sequence's cache or states. None: an engine of the description
/// holds as many sequences as it has room for. A draft model's input (`Op::DraftIn`, the big model's last hidden state) is the one such today.
pub(crate) fn one_sequence_op(d: &super::ModelDesc) -> Option<&Op> {
    std::iter::once(&d.first).chain(d.layers.iter().flatten()).find(|op| !row_wise(op) && !by_sequence(op))
}

/// An operation's kind as its error messages name it (`GdnConv`, `Attn`): its variant's name.
pub(super) fn op_name(op: &Op) -> String {
    format!("{op:?}").split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default().to_string()
}

impl Paged {
    /// Sequence `slot`'s blocks in group `g`, as the host holds them.
    pub(super) fn group_table(&self, slot: usize, g: usize) -> &[u32] {
        self.pages.table(slot, g)
    }

    /// Sequence `slot`'s table in ring `ring`'s group as the GPU holds it (what the kernels read; the host's may have moved on since the last step).
    pub(super) fn gpu_table(&self, slot: usize, ring: usize) -> Result<Vec<u32>> {
        let mut t = vec![0i32; self.tlen];
        self.tabs[self.group[ring]].read(slot * self.tlen * 4, &mut t)?;
        Ok(t.into_iter().map(|x| x as u32).collect())
    }
}

impl Dyn {
    /// Bytes before the rows of the sequence an operation runs on now, in a slot of `width` values a row (`row0`).
    pub(super) fn rows_before(&self, width: usize) -> u64 {
        (self.row0() * width * 2) as u64
    }

    /// Ring `ring` of the engine as part `p`'s description holds it: the model's rings, then a draft head's after them (`head::shift_rings`).
    pub(super) fn ring_of<'a>(&self, p: &'a super::Part, ring: usize) -> &'a super::Ring {
        let first = if std::ptr::eq(p, &self.big) { 0 } else { self.big.d.rings.len() };
        &p.d.rings[ring - first]
    }

    /// Every ring of the engine as it numbers them: the model's, then a draft head's of its own (`head::shift_rings`).
    pub(super) fn every_ring(&self) -> impl Iterator<Item = &super::Ring> {
        let head = self.draft.as_ref().filter(|x| x.head.is_some()).map_or(&[][..], |x| &x.p.d.rings);
        self.big.d.rings.iter().chain(head)
    }

    /// Ring `ring`'s keys and values: the sequence's an operation runs on now in a pass over several, else the selected sequence's.
    pub(super) fn cache(&self, ring: usize) -> (u64, u64) {
        let (ko, vo) = self.ring_off[ring];
        match self.at.get() {
            Some(k) => (self.parts[k].kc + ko, self.parts[k].vc + vo),
            None => (self.kc.ptr + ko, self.vc.ptr + vo),
        }
    }

    /// Ring `ring`'s block table for the sequence an operation runs on now (0: the ring is a room of its own, addressed position modulo its capacity).
    pub(super) fn table(&self, ring: usize) -> u64 {
        self.table_of(self.at.get().map_or(self.seq, |k| self.parts[k].slot), ring)
    }

    /// Ring `ring`'s block table for the sequence in `slot` (0: none).
    pub(super) fn table_of(&self, slot: usize, ring: usize) -> u64 {
        let Some(pg) = &self.paged else { return 0 };
        pg.tabs[pg.group[ring]].ptr + (slot * pg.tlen * 4) as u64
    }

    /// The first `n` blocks of ring `ring`'s table for the sequence in `slot`, read back.
    #[cfg(feature = "dev")]
    pub(super) fn block_table(&self, slot: usize, ring: usize, n: usize) -> Result<Vec<i32>> {
        let Some(pg) = &self.paged else { return err("a block table of keys and values in no pools") };
        let mut out = vec![0i32; n];
        pg.tabs[pg.group[ring]].read(slot * pg.tlen * 4, &mut out)?;
        Ok(out)
    }

    /// Ring `ring`'s group's tables of the pass's rows that decode (`RowTabs`): the first row's, the entries a row's, and the copies of a row's table (`RowTabs::dup`).
    pub(super) fn row_tab(&self, ring: usize) -> (u64, usize, usize) {
        let pg = self.paged.as_ref().expect("a pass's decode rows are paged");
        let rt = pg.rows.as_ref().expect("a pass's decode rows have their tables");
        let g = pg.group[ring];
        (rt.tab[g].ptr, pg.tlen, rt.dup[g])
    }

    /// The sequences of the pass's first `n` rows, for a kernel that reads ring `ring`'s keys by a row's slot: each row's slot, from the list the rows' tables were made from (`RowTabs::made`), and the
    /// slots' own block tables. None where the tables are of fewer rows. (A graph holds the launch that makes the tables beside those that read the list, all with the address they were captured with.)
    pub(super) fn row_slots(&self, ring: usize, n: usize) -> Option<crate::kern::step_attn::Slots> {
        let pg = self.paged.as_ref()?;
        let rt = pg.rows.as_ref()?;
        let (slots, rows) = rt.made.get();
        #[cfg(feature = "dev")]
        let slots = if self.beside.borrow().as_ref().is_some_and(|b| b.first_slots) { rt.slot_at() } else { slots };
        // (a draft head that follows the steps' sequences has guesses beside each one's token)
        let several = self.follows.is_some();
        let apart = self.kblock.as_ref().map_or(1, |b| b.apart());
        (n <= rows).then(|| crate::kern::step_attn::Slots { slots, tab: pg.tabs[pg.group[ring]].ptr, stride: pg.tlen, several, apart })
    }

    /// The tables of the pass's first `self.lead` rows, each its sequence's (`RowTabs`), from the slots written to `RowTabs::slot` and the rows' positions `pos`: a launch a
    /// group, on the GPU (a graph's replay makes them for the rows it is replayed with).
    pub(super) unsafe fn row_tables(&self, pos: u64) -> Result<()> {
        let slots = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).expect("a pass's decode rows have their tables").slot_at();
        self.row_tables_of(slots, pos, self.lead.get(), 0)
    }

    /// `row_tables` of `n` rows whose slots are at `slots` and whose positions are at `pos`, on the GPU. `more`: the entries of so many positions before each row's window too (`pos` is then the last
    /// key each reads, and the first is as many before the window of that).
    pub(super) unsafe fn row_tables_of(&self, slots: u64, pos: u64, n: usize, more: usize) -> Result<()> {
        let pg = self.paged.as_ref().expect("a pass's decode rows are paged");
        let rt = pg.rows.as_ref().expect("a pass's decode rows have their tables");
        for (g, tab) in rt.tab.iter().enumerate().filter(|(g, _)| rt.dup[*g] > 0) {
            let window = if rt.win[g] > 0 { rt.win[g] + more } else { 0 };
            self.kern.row_tables(self.dev.stream, pg.tabs[g].ptr, pg.tlen, slots, pos, n, window, rt.dup[g], tab.ptr)?;
        }
        rt.made.set((slots, n));
        Ok(())
    }

    /// A recurrent layer's operation (`rows_state`) on the pass's first `rows` rows (of its `n`), a token of a sequence each: one launch, each row through its own state
    /// (`RowTabs::states`), which is each row's own pass's arithmetic (the kernels are the one-sequence ones' on a token).
    pub(super) unsafe fn state_lead(&self, p: &super::Part, op: &Op, (rows, n): (usize, usize)) -> Result<()> {
        use super::Slot;
        let rt = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).expect("a pass's decode rows have their tables");
        let (s, ss, ru) = (self.dev.stream, 2 * rt.nst as i32, rows as u32);
        let sts = |i: usize| rt.states_at() + 8 * i as u64;
        match *op {
            Op::GdnConv { w, state, cd, row } => {
                let (x, row, w, y, cd) = (p.slot(Slot::Mix), row as i32, p.small[w].ptr, p.slot(Slot::Xc), cd as i32);
                match self.held_table(state) {
                    Some(tab) => self.k35.conv_held(s, x, row, w, tab, y, ru, cd)?,
                    None => self.k35.conv_rows(s, x, row, w, sts(state), ss, y, ru, cd)?,
                }
                self.mark("linear attention: convolution")
            }
            Op::GdnDelta { a_log, dt_bias, state, cd, nk, nv } if rt.held => {
                let (xc, ba, core) = (p.slot(Slot::Xc), p.slot(Slot::Ba), p.slot(Slot::Core));
                let (al, dtb, tab) = (p.small[a_log].ptr, p.small[dt_bias].ptr, (rt.states_at(), state as i32, rt.nst as i32));
                self.k35.delta_held(s, (xc, cd as i32), (ba, 2 * nv as i32), al, dtb, tab, core, ru, nk as i32, nv as i32)?;
                self.mark("linear attention: delta rule")
            }
            Op::GdnDelta { a_log, dt_bias, state, cd, nk, nv } => {
                let (xc, ba, core) = (p.slot(Slot::Xc), p.slot(Slot::Ba), p.slot(Slot::Core));
                self.k35.delta_rows(
                    s,
                    xc,
                    cd as i32,
                    ba,
                    2 * nv as i32,
                    p.small[a_log].ptr,
                    p.small[dt_bias].ptr,
                    sts(state),
                    ss,
                    core,
                    ru,
                    nk as i32,
                    nv as i32,
                )?;
                self.mark("linear attention: delta rule")
            }
            Op::MambaConv { w, bias, state, cd, row, x_off } => {
                let x = p.slot(Slot::Mix) + (x_off * 2) as u64;
                let (row, w, y, cd) = (row as i32, (p.small[w].ptr, p.small[bias].ptr), p.slot(Slot::Xc), cd as i32);
                match self.held_table(state) {
                    Some(tab) => self.kmamba.conv_held(s, x, row, w, tab, y, ru, cd)?,
                    None => self.kmamba.conv_rows(s, x, row, w.0, w.1, sts(state), ss, y, ru, cd)?,
                }
                self.mark("Mamba-2: convolution")
            }
            Op::MambaScan { dt_bias, a_log, d, state, cd, row, dt_off, nh, ng } => {
                let (xc, dtr, core) = (p.slot(Slot::Xc), p.slot(Slot::Mix) + (dt_off * 2) as u64, p.slot(Slot::Core));
                let (dtb, al, dd) = (p.small[dt_bias].ptr, p.small[a_log].ptr, p.small[d].ptr);
                let (cd, row, nh, ng) = (cd as i32, row as i32, nh as i32, ng as i32);
                match self.held_table(state) {
                    Some(tab) => self.kmamba.ssm_held(s, (xc, cd), (dtr, row), (dtb, al, dd), tab, core, ru, (nh, ng), 0.0)?,
                    None => self.kmamba.ssm_rows(s, xc, cd, dtr, row, dtb, al, dd, sts(state), ss, core, ru, nh, ng, 0.0)?,
                }
                self.mark("Mamba-2: scan")
            }
            Op::ShortConv { w, state, d, taps, row } => {
                self.kconv.conv_rows(s, p.slot(Slot::Proj), row as i32, p.small[w].ptr, sts(state), ss, p.slot(Slot::Xc), ru, d as i32, taps as i32)?;
                self.mark("short convolution")
            }
            Op::ConvRes { x, row, at, d, w, state, taps, div } => {
                let xs = p.slot(x) + (2 * at) as u64;
                self.kconv.res_rows(s, xs, row as i32, p.small[w].ptr, sts(state), ss, ru, d as i32, taps as i32, div)?;
                self.mark("short convolution with its residual")
            }
            Op::ConvDyn { x, row, at, d, heads, w, dy, dy_row, dy_at, state, taps, div } => {
                let (xs, ys) = (p.slot(x) + (2 * at) as u64, p.slot(dy) + (2 * dy_at) as u64);
                let shape = (d as i32, heads as i32);
                self.kconv.dyn_conv_rows(s, xs, row as i32, p.small[w].ptr, (ys, dy_row as i32), (sts(state), ss), ru, shape, taps as i32, div)?;
                self.mark("dynamic short convolution with its residual")
            }
            Op::KdaConv { w, state, c, row, w32 } => {
                self.kglm.conv_rows(s, p.slot(Slot::Mix), row as i32, p.small[w].ptr, w32, (sts(state), 2 * rt.nst), p.slot(Slot::Xc), ru, c as i32)?;
                self.mark("linear attention: convolution")
            }
            Op::KdaDelta { a_log, dt_bias, state, heads, bound, ba } => {
                // (the input gate's rows: the copied slot's where the pass has several rows (Op::Parts ran on all of them), Mix's row in place for one)
                let bb = p.view(ba, n);
                let (xc, fg, core) = (p.slot(Slot::Xc), p.slot(Slot::Qo), p.slot(Slot::Core));
                self.kglm.delta_rows(s, xc, fg, p.small[dt_bias].ptr, p.small[a_log].ptr, bb, (sts(state), 2 * rt.nst), core, ru, heads as i32, bound)?;
                self.mark("linear attention: delta rule")
            }
            _ => err(format!("{op:?}: no kernel takes a step's rows that decode, each through its own state")),
        }
    }

    /// Whether this description's keys and values can be paged (`pages_all`), with no draft model (a draft head that follows several sequences has its keys in the same
    /// pools: `Dyn::head_follows`), the whole model on one GPU.
    fn pageable(&self) -> bool {
        (self.draft.is_none() || self.head_follows()) && self.stage.first && self.stage.last && pages_all(&self.big.d) && paging_asked()
    }

    /// The plan the loader took (`take_plan`): the sequences it holds and the bytes it gives their keys, values and states (`LoadPlan::users`, `kv`), which
    /// `serve_rows` holds them in and takes no more than; None: an engine no plan sized, whose pools are what the GPU's free memory leaves where a development
    /// check says so (`free_sized`), else refused.
    pub fn take_plan(&mut self, users: usize, kv: u64) {
        self.planned = Some((users.max(1), kv));
    }

    /// The most guesses of a draft head in a step, and whether the plan's bytes hold their rows beside the sequences' states or places for the states after each (`LoadPlan::head`), beside
    /// `take_plan`'s: the pools are what is left of the plan's bytes after them, which is what the plan gave the tokens.
    pub fn take_guesses(&mut self, most: usize, held: bool) {
        self.planned_guesses = Some((most, held));
    }

    /// The groups that the pools of this engine's keys and values have, and their bytes: `page`'s, and what the pool of the states' copies is sized beside (`snap_room`).
    fn pool_groups(&self) -> PoolGroups {
        let rings: Vec<super::Ring> = self.every_ring().cloned().collect();
        let own = self.big.d.rings.len();
        let held: Vec<bool> = self.ring_cap.iter().map(|&c| c > 0).collect();
        let (group, windows) = ring_groups(&rings, &held);
        let covers: Vec<usize> = windows.iter().map(|w| BLOCK * w.1).collect();
        // a token's bytes in each group (its keys and values, every ring of the group: bf16, or 12-bit pages where the model has tables a ring takes)
        let twelve: Vec<Option<f64>> = (0..rings.len())
            .map(|r| {
                self.kv12.as_ref().filter(|_| self.ring_cap[r] > 0 && r < own).and_then(|t| super::kvpages::Lossless::token_bytes(&self.lib, &self.big.d, t, r))
            })
            .collect();
        let mut per = vec![0usize; windows.len()];
        for (r, ring) in rings.iter().enumerate() {
            if self.ring_cap[r] > 0 {
                per[group[r]] += twelve[r].map_or(ring.token_bytes(), |b| b.ceil() as usize);
            }
        }
        let keep: Vec<Option<usize>> = windows.iter().map(|&(w, _)| (w > 0 && w != usize::MAX).then_some(w + self.one)).collect();
        // (12-bit pages: what their pools spend once whatever the sequences, the planner's `kv12::once_bytes`: the raw slabs one sequence alone may take, every page of it raw
        // (`Lossless::alone_slabs`, which the raw pools hold at the least), a prompt chunk's pages unpacked to bf16 (keys and values; a latent's alone, its row in heads
        // of 128), the escape pool's least)
        let once = match self.kv12.as_ref().filter(|_| twelve.iter().any(Option::is_some)) {
            Some(t) => super::kv12::once_bytes(&super::kvpages::Lossless::taken(&self.lib, &self.big.d, t, &self.ring_cap), self.ctx, self.one) as usize,
            None => 0,
        };
        PoolGroups { rings, group, windows, twelve, covers, per, keep, once }
    }

    /// The rings' keys and values moved to pools of blocks shared by `users` sequences: as large as the plan says (`take_plan`: its bytes less what the sequences'
    /// states, marks and block 0 take, `SeqRoom::pool_budget`), else, a development check's (`free_sized`), as the GPU's free memory leaves (`keep` of it kept); a sliding group no more than every user's window
    /// and a chunk, the full groups the rest. Each ring's room in kc and vc is then its group's blocks; the sequences' tables name every entry block 0 until they grow. A group
    /// is the rings of one window and one ratio: compressed entries' (`Ring::ratio`) are blocks of BLOCK entries, which cover BLOCK `ratio` tokens.
    /// `resize`: the pools made again while the engine serves (`resize_cache_of`), at that share of the plan's bytes, as much of it as the GPU's free memory
    /// leaves and never less than one sequence's whole context in every group: never refused, the plan having been held at the start.
    fn page(&mut self, users: usize, resize: Option<f64>) -> Result<()> {
        let PoolGroups { rings, group, windows, twelve, covers, per, keep, once } = self.pool_groups();
        let own = self.big.d.rings.len();
        let state: usize = self.states.iter().map(|b| b.bytes).sum();
        let most: Vec<usize> = keep.iter().zip(&covers).map(|(&k, &c)| users * seq_blocks(k, self.ctx, c)).collect();
        // the old rooms given back first
        self.dev.sync()?;
        self.regraph |= self.graph.take().is_some();
        (self.kc, self.vc) = (Buf::zeroed(4)?, Buf::zeroed(4)?);
        // (the places of guessed rows and the rings of held rows too, where they are made anew below. A server makes its engine ready twice, and one of a single sequence comes here both times: with the old
        // ones still counted, a plan of one whole context had no room for new ones, and the draft head guessed nothing)
        if resize.is_none() {
            (self.places, self.held) = Default::default();
        }
        let tab_bytes = users * windows.len() * self.ctx.div_ceil(BLOCK) * 4;
        let (free, _) = self.dev.mem_info()?;
        // (and what the vision tower takes for an image of the most pixels, where the model reads images: src/dynamic/images.rs)
        let tower = self.vis.as_ref().map_or(0, |v| v.reserve);
        let room = (free.saturating_sub(KEEP + tab_bytes + once + tower) as f64 * self.share) as usize;
        let budget = match self.planned {
            // (the plan's: its bytes less the sequences' states, their marks and the boundaries' pool (made before the pools) and each group's block 0; the later
            // sequences' states (`add_seqs`) are made after the pools, of what the GPU then has. A GPU that has less free than that refuses the plan, which promised
            // more than this engine holds; `serve --with`'s first model takes its share of it at most)
            Some((_, kv)) => {
                let kv = resize.map_or(kv, |share| (kv as f64 * share) as u64);
                let sr = SeqRoom::beside(&self.big.d, &rings[own..], self.ctx, self.one);
                // (made again while it serves: the guessed rows' places and the rings of held rows are of the plan's bytes and stay as they are)
                let copies = self.pool_copies.unwrap_or_else(|| sr.copies(users, kv.saturating_sub(once as u64)));
                let b = (sr.pool_budget_with(users, kv, once as u64, copies) as usize).saturating_sub(self.places.len() * state + self.held.room());
                // (made again while it serves: the later sequences' states are made already, and what is free now holds them out)
                let later = if resize.is_some() { 0 } else { (users - 1) * self.states.iter().map(|s| s.bytes).sum::<usize>() };
                let zero: usize = sr.block.iter().sum::<u64>() as usize;
                if resize.is_none() && self.share >= 1.0 && b + zero + later > room {
                    return err(format!(
                        "the plan gives the pools of {users} sequences {:.1} MiB, and the GPU has {:.1} MiB free for them beside their states: the plan holds more than the GPU",
                        (b + zero) as f64 / (1u64 << 20) as f64,
                        room.saturating_sub(later) as f64 / (1u64 << 20) as f64
                    ));
                }
                b.min(room.saturating_sub(later + zero))
            }
            // (a development check's engine, sized from the free memory: made again at that share of it)
            None if free_sized() => resize.map_or(room, |share| (room as f64 * share) as usize),
            None => return unplanned(&format!("the pools of {users} sequences' keys and values")),
        };
        // as many tokens' blocks in every group (a block of a group is its `covers` tokens of every layer in it), the sliding groups capped and what they leave to the full ones
        let least: Vec<usize> = keep.iter().zip(&covers).map(|(&k, &c)| seq_blocks(k, self.ctx, c)).collect();
        let blocks_of = |budget: usize| pool_blocks(budget as u64, &per, &covers, &keep, &most, &least);
        // (a plan's pools hold one sequence's context in every group: a sliding group's window and a chunk and the block it straddles, a full group's every token. A
        // plan that gives less promised more than its pools hold)
        let need = |g: usize| if keep[g].is_some() { least[g] } else { self.ctx.div_ceil(covers[g]) };
        let fits = |bytes: usize| blocks_of(budget.saturating_sub(bytes)).iter().enumerate().all(|(g, &b)| b >= need(g));
        // (a model with states: the rings of the rows its sequences hold beside them: what the plan counted, else of what every sequence's whole context leaves of the same bytes and with the same
        // limits as the plan's (`SeqRoom::noted`), as leave one sequence's whole context. A step has a sequence's own row, and up to seven of tokens guessed to follow it where guesses ride in the
        // steps. Where the rings do not fit, the states are written at every step)
        let guesses = self.guesses_states(users);
        let a_step = super::held_rows::a_step(guesses.is_some(), users);
        // (a server's only sequence whose own text guesses: as its plan has it, `held_rows::of_one`. A draft head's has what `with_head` counted)
        let in_steps_alone = !self.head_follows() && super::guessed_in_steps_alone(&self.big.d);
        let held = self.holds_rows(users).and_then(|n| {
            let bytes = super::held_rows::Held::bytes(&n, super::held_rows::Held::ring(a_step)) * users;
            let whole: usize = (0..per.len()).map(|g| most[g] * covers[g] * per[g]).sum();
            match (self.planned_guesses.is_some_and(|p| p.1) || super::held_rows::has_room(bytes as u64, budget as u64, whole as u64)) && fits(bytes) {
                _ if users < 2 && !(guesses.is_some() && (super::held_alone(&self.big.d) || in_steps_alone)) => {
                    Err("its steps are of one sequence".to_string())
                }
                true => Ok((bytes, n)),
                false => Err(format!("the notes of {users} sequences take {bytes} bytes, more than the pools of {budget} leave them")),
            }
        });
        let held = held.map_err(|why| self.held.why = why).ok().filter(|_| resize.is_none());
        // (or places for the states after each guessed row, as many as fit the same way)
        let places = guesses.filter(|_| resize.is_none() && held.is_none() && !super::held_alone(&self.big.d));
        let places = places.map_or(0, |most| super::places::count(state, budget, most, self.planned_guesses.map(|p| p.0)));
        let places = (0..=places).rev().find(|&n| n == 0 || fits(n * state)).unwrap_or(0);
        let mut blocks = blocks_of(budget.saturating_sub(places * state + held.as_ref().map_or(0, |h| h.0)));
        if let Some((_, notes)) = held {
            self.held = super::held_rows::Held::new(&notes, a_step, guesses.unwrap_or(0), users)?;
        }
        if state > 0 && super::prof::on() {
            super::prof::states(self.held.say());
        }
        if resize.is_none() {
            self.places = super::places::Places::new(places, users, &self.states.iter().map(|b| b.bytes).collect::<Vec<_>>())?;
        }
        if resize.is_some() {
            // (made smaller while it serves: one sequence's whole context at the least, as the plan held at the start)
            blocks.iter_mut().enumerate().for_each(|(g, b)| *b = (*b).max(need(g)));
        } else if let Some((_, kv)) = self.planned {
            if let Some(g) = (0..blocks.len()).find(|&g| blocks[g] < need(g)) {
                return err(format!(
                    "the plan gives the keys, values and states of {users} sequences {:.1} MiB, where their pools hold {} blocks of {} tokens of a group whose one sequence takes {}",
                    kv as f64 / (1u64 << 20) as f64,
                    blocks[g],
                    covers[g],
                    need(g)
                ));
            }
        }
        // (a development build's GLYD_ENGINE_PAGES: at most that many blocks a group, to run the memory out on purpose)
        if let Some(cap) = crate::tune!("GLYD_ENGINE_PAGES").and_then(|v| v.parse::<usize>().ok()) {
            blocks.iter_mut().for_each(|b| *b = (*b).min(cap));
        }
        if blocks.iter().any(|&b| b < 2) {
            return err(format!("paged keys and values: {:.1} GiB of GPU memory free leave too few blocks ({blocks:?})", free as f64 / (1u64 << 30) as f64));
        }
        // each ring's room: its group's blocks (one more: block 0, which every entry no sequence holds names), in bf16 or in 12-bit pages
        self.lossless = None;
        let (mut off, mut off_v, mut ring_off) = (0u64, 0u64, Vec::with_capacity(rings.len()));
        for (r, ring) in rings.iter().enumerate() {
            ring_off.push((off, off_v));
            if self.ring_cap[r] > 0 && twelve[r].is_none() {
                let room = ((blocks[group[r]] + 1) * BLOCK * ring.nk * ring.d * 2) as u64;
                off += room;
                off_v += if ring.values { room } else { 0 };
            }
        }
        (self.kc, self.vc) = (Buf::zeroed(off.max(4) as usize)?, Buf::zeroed(off_v.max(4) as usize)?);
        self.ring_off = ring_off;
        if let Some(t) = self.kv12.as_ref().filter(|_| twelve.iter().any(Option::is_some)) {
            let rows = self.chunk.max(self.split_rows).max(users);
            self.lossless = Some(super::kvpages::Lossless::new(
                &self.lib,
                &self.big.d,
                t,
                &group,
                &blocks,
                &self.ring_cap,
                rows,
                self.split_rows.max(users),
                self.ctx,
                self.one,
                self.ldec.as_ref().map(|d| d.splits),
            )?);
        }
        let tlen = self.ctx.div_ceil(BLOCK);
        let tabs = (0..windows.len()).map(|_| Buf::zeroed(users * tlen * 4)).collect::<Result<Vec<_>>>()?;
        // (a row a sample of the head: with drafts, more than a sequence each)
        // (and for a pass of a block draft model's whole blocks)
        let head = self.head_room().min(BLOCK_ROWS);
        let whole = self.draft.as_ref().map_or(0, |x| super::block::pass_rows(&x.p.d, head));
        let rows = self.row_tabs_for(&group, windows.len(), users.max(head).max(whole), tlen)?;
        let counts: Vec<u32> = blocks.iter().map(|&b| (b + 1) as u32).collect();
        self.paged = Some(Paged {
            pages: Pages::covering(&counts, &keep, &covers, users, self.ctx),
            group,
            tabs,
            tlen,
            rows,
            #[cfg(feature = "dev")]
            queued: false,
        });
        self.rgraphs.clear();
        self.pieces.clear();
        // (sequence 0's graph again, on the pools and its tables: owed until it is captured, where the GPU had no memory for the pools the first time)
        if self.regraph {
            self.capture_graph()?;
            self.regraph = false;
        }
        Ok(())
    }

    /// The most guessed rows a step of `users` sequences can have where this engine takes guessed tokens as rows of its steps through recurrent states (`Dyn::drafts_several`,
    /// `Dyn::head_follows`): held beside them until it is known which are kept (src/dynamic/held_rows.rs), or with places for the states after each (src/dynamic/places.rs); None where it
    /// takes none. Not in a group of GPUs, whose steps are planned for all of them.
    fn guesses_states(&self, users: usize) -> Option<usize> {
        if self.states.is_empty() || !super::rides(&self.big.d) || !ModelStep::one_step(self) || super::tp::comm().is_some() {
            return None;
        }
        if self.head_follows() {
            return Some(self.head_beside(users));
        }
        self.lookup.as_ref().filter(|l| l.looks_up().is_some()).map(|_| super::places::MOST)
    }

    /// The guessed rows a step can have beside its sequences' own, of a model with recurrent states: as many as are held beside those, or as there are places for the states after them.
    pub(super) fn guessed_most(&self) -> usize {
        self.held.guesses().max(self.places.len())
    }

    /// The bytes of a row's notes for each state, where this engine's sequences hold rows beside their states (src/dynamic/held_rows.rs): every operation on them takes notes, the steps are one
    /// pass of a whole model on one GPU, and the plan did not count places for the states after guessed rows instead; or why they do not. A development build's GLYD_ENGINE_HELD=0: none do.
    fn holds_rows(&self, users: usize) -> std::result::Result<Vec<usize>, String> {
        let notes = super::held_rows::notes(&self.big.d)?;
        if super::tp::comm().is_some() {
            return Err("its layers are across several GPUs".into());
        }
        if let Some(why) = self.rows_apart() {
            return Err(format!("a step is a pass a sequence: {why}"));
        }
        if self.guesses_states(users).is_some() && self.planned_guesses.is_some_and(|p| !p.1) {
            return Err("the plan has places for the states after each guessed token".into());
        }
        if crate::tune!("GLYD_ENGINE_HELD").is_some_and(|v| v == "0") {
            return Err("GLYD_ENGINE_HELD=0".into());
        }
        Ok(notes)
    }

    /// The bytes of the rings of the rows its sequences hold (`LoadPlan::notes`).
    #[cfg(feature = "dev")]
    pub(crate) fn notes_held(&self) -> u64 {
        self.held.room() as u64
    }

    /// What a plan of `users` sequences' whole contexts gives them beside the weights, and what their notes take (`sizing::with_notes`), where they are `guessed` ahead or not.
    #[cfg(feature = "dev")]
    pub(crate) fn whole_contexts(&self, users: usize, guessed: bool) -> (u64, u64) {
        (SeqRoom::of(&self.big.d, self.ctx, self.one).most_bytes(users), super::held_rows::planned(&self.big.d, users, guessed).unwrap_or(0))
    }

    /// The bytes of the places for the states after guessed rows (`LoadPlan::places`), and how many there are.
    #[cfg(feature = "dev")]
    pub(crate) fn places_held(&self) -> (u64, usize) {
        let n = self.places.len();
        (n as u64 * self.states.iter().map(|b| b.bytes as u64).sum::<u64>(), n)
    }

    /// Whether this engine's sequences hold rows beside their states, and that in words, with why not.
    #[cfg(feature = "dev")]
    pub(crate) fn holds(&self) -> (bool, String) {
        (self.held.on(), self.held.say())
    }

    /// What the sequences' held rows did so far.
    #[cfg(feature = "dev")]
    pub(crate) fn held_done(&self) -> super::HeldDone {
        self.held.done()
    }

    /// `part`'s rings and word, where the sequences hold rows: its sequence's first of `rows` rows in the step, which has `sure` tokens whatever becomes of the step; 0 `rows`: a row that follows
    /// another of its sequence's, or a prompt's piece, whose kernels go on from the states themselves, which are written first.
    fn held_part(&mut self, part: &mut Part, rows: usize, sure: usize) -> Result<()> {
        if !self.held.on() {
            return Ok(());
        }
        if part.rows > 1 || rows == 0 && part.start == self.seq_n(part.slot) {
            return self.states_home(part.slot);
        }
        // (a row that follows another stands past what has landed)
        if let Some(to) = self.held.behind(part.slot, part.start).filter(|_| rows > 0) {
            let own = self.states_in(part.slot, None)?;
            self.states_to(part.slot, to, &own)?;
            self.held.written(part.slot, to);
        }
        part.to = Some(self.held.rings_of(part.slot));
        part.word = if rows > 0 { self.held.step(part.slot, part.start, rows, sure)? } else { 0 };
        Ok(())
    }

    /// What the engine made for a step's rows (`StepRoom`), and all it holds beside its weights, keys, values and states; with what a plan counts for each, for `users` sequences whose tokens
    /// prompt lookup guesses: the checks hold the one to the other. (Not of a model with recurrent states, whose copies are among them: they are of the sequences' bytes.)
    #[cfg(feature = "dev")]
    pub(crate) fn step_room(&self, users: usize) -> [(u64, u64); 2] {
        let (d, pages) = (StepRoom::of(&self.big.d, self.chunk), self.lossless.is_some());
        let decode = self.ldec.as_ref().map_or(0, |l| l.bytes()) + self.lossless.as_ref().map_or(0, |l| l.decode_bytes());
        let rows = self.big.logits.bytes() + self.part.bytes + decode + self.procg.as_ref().map_or(0, crate::kern::ProcGpu::bytes);
        let held = crate::conv::Gen::held(self).map_or(0, |h| h.weights + h.kv + h.state);
        let splits = self.ldec.as_ref().map_or(1, |l| l.splits);
        let live = crate::dev::held_now().0.saturating_sub(held);
        // (the decode's workspace is made for a round of one sequence's guesses at least, as a plan of them counts it, also under a head of fewer rows: one user's with a draft head)
        let head = self.head_room();
        let least = d.decode_bytes(head.max(super::VERIFY_ROWS), splits) - d.decode_bytes(head, splits);
        // (the partial sums hold a draft head's rows too: `HeadRoom` counts what those take more)
        let heads = super::heads_beside(&self.big.d, self.draft.as_ref().map(|x| &x.p.d));
        let blocks = self.draft.as_ref().map_or(0, |x| super::block::pass_rows(&x.p.d, head));
        let wider = StepRoom::parts(heads, head.max(blocks)).saturating_sub(StepRoom::parts(d.heads, head));
        [(rows as u64, d.rows_bytes(head, splits, pages) + (least + wider) as u64), (live, d.bytes(users, true, self.ctx, pages))]
    }

    /// What the draft head that follows `users` sequences made beside its weights, its keys and values and the places, and what a plan counts for it (`HeadRoom`): both with the model's own buffers of
    /// a step's rows, which the head's guesses fill.
    #[cfg(feature = "dev")]
    pub(crate) fn head_made(&self, users: usize) -> Option<(u64, u64)> {
        let (dr, f) = (self.draft.as_ref()?, self.follows.as_ref()?);
        let steps = StepRoom::of(&self.big.d, self.chunk);
        let [(rows, _), _] = self.step_room(users);
        // (what the model leaves for a block draft model's context, and that one's choice among pairs)
        let blocks = if self.head_in_blocks() { self.chunk * self.big.d.width(super::Slot::Blk) * 2 } else { 0 };
        let chosen = self.kblock.as_ref().map_or(0, |k| k.bytes()) + self.drawn.as_ref().map_or(0, |x| x.bytes());
        let made = dr.p.slots.iter().map(|b| b.bytes).sum::<usize>() + dr.p.logits.bytes() + f.held() + blocks + chosen;
        let counted = steps.rows_bytes(step_rows(users, Some(steps.guesses)), steps.splits(self.ctx), false);
        Some((
            made as u64 + rows,
            HeadRoom::of(&dr.p.d, &self.big.d, self.chunk).of_guesses(dr.k).on(self.every_guess_here()).bytes(users, self.ctx, self.head_beside(users))
                + counted,
        ))
    }

    /// The bytes the pools of keys and values hold now: bf16 pools and 12-bit pages with what they spend once.
    fn cache_bytes(&self) -> u64 {
        (self.kc.bytes + self.vc.bytes + self.lossless.as_ref().map_or(0, |lx| lx.bytes)) as u64
    }

    /// The expert cache's places on the GPU that are made another number (`MoeBlock::cache_places`, #247): the bytes the layers' places hold now and as
    /// they were loaded. None where no layer has such places (every expert on the GPU, or places that are kept: FP8 experts as released, hummingbird
    /// directories' and codes packs' layers, Kimi-K3's and DeepSeek-V4's blocks, layers planned on the GPU or across GPUs).
    pub(crate) fn expert_cache_bytes(&self) -> Option<(u64, u64)> {
        let places: Vec<crate::moe::Places> = self.big.moe.iter().filter_map(|b| b.cache_places()).collect();
        (!places.is_empty()).then(|| places.iter().fold((0, 0), |(n, f), p| (n + p.now as u64 * p.bytes, f + p.loaded as u64 * p.bytes)))
    }

    /// `ModelStep::resize_experts` (#247): every layer's places in the expert cache made again at `share` of those it was loaded with, rounded up, and at
    /// least a token's experts (the least the planner gives a layer on a smaller GPU: `Places::least`), so that memory another program wants is the GPU's
    /// again; all of them at 1. Between steps: the engine's stream and the stores' copies are waited for; no captured graph reads the places (a step with a
    /// layer of the cache planned on the host is not captured, and a layer planned on the GPU keeps its places), and no sequence's cache is touched. The
    /// experts the places no longer hold are copied in from the computer's memory as the calls ask for them (`MoeLayer::resize_places`), the products the
    /// same. A layer's new places are made before its old ones go, so a GPU without the memory for them leaves it, and the layers after it, as they were;
    /// the layers that have their number already are left as they are, so a later call goes on where this one stopped. The bytes the places then hold.
    pub(crate) fn resize_experts_of(&mut self, share: f64) -> Result<u64> {
        if self.expert_cache_bytes().is_none() {
            return err("this engine has no expert cache's places that are made another number");
        }
        self.dev.make_current()?;
        self.dev.sync()?;
        self.stores().iter().try_for_each(|s| s.drain())?;
        let share = share.clamp(0.0, 1.0);
        for b in self.big.moe.iter_mut() {
            let Some(p) = b.cache_places() else { continue };
            let want = ((p.loaded as f64 * share).ceil() as usize).clamp(p.least.min(p.loaded), p.loaded);
            if want != p.now {
                b.resize_places(want)?;
            }
        }
        Ok(self.expert_cache_bytes().map_or(0, |b| b.0))
    }

    /// `ModelStep::resize_cache` (#247): the pools of keys and values made again at `share` of what the plan gives them, as much of it as the GPU's free memory
    /// leaves and never less than one sequence's whole context in every group (`page`), so that memory another program took is given back to the GPU while it
    /// holds it, and taken again once it is free. Asked only while no sequence holds a block (the scheduler sent them back to wait, and emptied the slots):
    /// what the copies to the host still owe of the old pools is copied first and the swap's copies are waited for; the blocks the old pools held by name
    /// are let go (told as removed to the cache's events), not copied to the host tier; the decode steps' graphs and pieces are captured again over the new
    /// pools. The bytes the pools then hold. Where the GPU has no memory for the new pools (another program took what the old gave back first) the engine is
    /// left with none, and nothing may run on it until a later call makes them (`Sched::remake`).
    pub(crate) fn resize_cache_of(&mut self, share: f64) -> Result<u64> {
        if self.cache_full.is_none() {
            return err("this engine's keys and values are not in pools made for serving: they are not made another size");
        }
        self.dev.make_current()?;
        self.dev.sync()?;
        self.swap_sync()?;
        // (no pools where the last making of them found no memory: made now, nothing of the old to copy or tell)
        if self.paged.is_some() {
            self.host_out()?;
        }
        let mut gone = self.names_held_of();
        // (#451: made again after `let_go_cache_of`: the room dense products decode into first, which the graphs read; an allocation the GPU has no memory for
        // leaves the step asleep)
        if let Some(a) = &self.asleep {
            if self.scratch_w.bytes < a.decoded {
                self.scratch_w = Buf::new(a.decoded)?;
            }
            gone.extend(&a.gone);
        }
        let hosted = self.host_kv.is_some();
        // (the old pools given back before the new are made, so that what they held counts as free: the 12-bit pages and the tables here, the bf16 pools in `page`)
        (self.lossless, self.paged) = (None, None);
        let users = self.seqs.len().max(1);
        self.page(users, Some(share.clamp(0.0, 1.0)))?;
        let pg = self.paged.as_mut().expect("made by page");
        pg.pages.host_keep(hosted);
        pg.pages.gone_too(gone);
        // (each other sequence's own graph of the one-row step read the old pools: captured again over the new, as `add_seqs` captured it; the selected
        // one's `page` captured again)
        let back = self.seq;
        for i in 0..self.seqs.len() {
            if let Some(s) = self.seqs[i].as_mut().filter(|s| i != back && s.graph.is_some()) {
                s.graph = None;
                self.select(i)?;
                self.capture_graph()?;
                self.select(back)?;
            }
        }
        self.capture_rows()?;
        self.capture_pieces()?;
        self.asleep = None;
        Ok(self.cache_bytes())
    }

    /// `ModelStep::let_go_cache` (#451): the pools of keys and values, their tables and the graphs over them given back, and the room dense products decode
    /// into; `resize_cache_of` makes them all again. The names the pools held are told as gone with the pools made next.
    pub(crate) fn let_go_cache_of(&mut self) -> Result<u64> {
        if self.cache_full.is_none() {
            return err("this engine's keys and values are not in pools made for serving: they are not given back");
        }
        self.dev.make_current()?;
        self.dev.sync()?;
        self.swap_sync()?;
        let given = self.cache_bytes() + self.scratch_w.bytes as u64;
        if self.paged.is_some() {
            self.host_out()?;
        }
        self.asleep = Some(super::Asleep { gone: self.names_held_of(), decoded: self.scratch_w.bytes });
        (self.lossless, self.paged) = (None, None);
        self.rgraphs.clear();
        self.pieces.clear();
        (self.kc, self.vc, self.scratch_w) = (Buf::zeroed(4)?, Buf::zeroed(4)?, Buf::new(16)?);
        Ok(given)
    }

    /// The names the pools hold (`ModelStep::names_held`).
    pub(crate) fn names_held_of(&self) -> Vec<u128> {
        self.paged.as_ref().map_or_else(Vec::new, |pg| pg.pages.names_held())
    }

    /// The tables of a pass's decode rows (`RowTabs`) for `users` sequences, the `groups` groups `group` makes of the rings, tables of `tlen` entries: None where no
    /// operation reads a ring.
    fn row_tabs_for(&self, group: &[usize], groups: usize, most: usize, tlen: usize) -> Result<Option<RowTabs>> {
        let d = &self.big.d;
        let ops = || std::iter::once(&d.first).chain(d.layers.iter().flatten());
        let rings: Vec<&super::Ring> = self.every_ring().collect();
        // (the operations of a draft head, or of a draft model that follows the sequences, beside the model's, whose rows read the same tables: `Dyn::follow_rows`)
        let head = self.draft.as_ref().filter(|x| x.head.is_some() || self.head_follows()).map(|x| &x.p.d);
        let head = || head.into_iter().flat_map(|h| std::iter::once(&h.first).chain(h.layers.iter().flatten()));
        // (every ring an operation reads or writes for a pass's rows that decode, its group, the sequences a row its calls take and the window it reads: an attention
        // layer's calls of the library's decode take its query heads in dparts() sequences a row, over a bf16 cache and 12-bit pages alike; every other reader one table a row)
        let sp = |op: &Op| match op {
            Op::Attn(a) if !a.picked && self.ldec.is_some() && a.lib_decode() => a.dparts(),
            _ => 1,
        };
        let window = |op: &Op, r: usize| match op {
            Op::Attn(a) => a.window,
            _ => Some(rings[r].window).filter(|&w| w != usize::MAX).unwrap_or(0),
        };
        let readers = ops().flat_map(|op| op.rings().into_iter().map(move |r| (group[r], sp(op), window(op, r))));
        // (the head's attention is the parts kernel's: a table a row)
        let readers: Vec<(usize, usize, usize)> =
            readers.chain(head().flat_map(|op| op.rings().into_iter().map(move |r| (group[r], 1, window(op, r))))).collect();
        if readers.is_empty() {
            return Ok(None);
        }
        let pages12 = self.lossless.iter().flat_map(|lx| lx.rings.iter().enumerate()).filter_map(|(r, rp)| rp.as_ref().map(|rp| (group[r], rp.parts)));
        let dup = row_dups(groups, readers.iter().map(|&(g, sp, _)| (g, sp)).chain(pages12));
        // (a group's tables are copied from the first block its widest reader reads: none sliding, from the first)
        let mut win: Vec<Option<usize>> = vec![None; groups];
        let readers12 = self.lossless.iter().flat_map(|lx| lx.rings.iter().enumerate()).filter_map(|(r, rp)| rp.as_ref().map(|rp| (group[r], rp.shape.window)));
        for (g, w) in readers.iter().map(|&(g, _, w)| (g, w)).chain(readers12) {
            win[g] = Some(match (win[g], w) {
                (Some(0), _) | (_, 0) => 0,
                (Some(v), w) => v.max(w),
                (None, w) => w,
            });
        }
        let win: Vec<usize> = win.into_iter().map(|w| w.unwrap_or(0)).collect();
        let tab = dup.iter().map(|&k| Buf::zeroed((most * k * tlen * 4).max(4))).collect::<Result<Vec<_>>>()?;
        // (a step of such rows alone in a graph: every operation capturable (`capturable`), each row's recurrent states through the table of their addresses; not where a
        // latent attention's ring is in 12-bit pages, whose rows read their sequence's pages unpacked into the one staging ring one sequence after another, up to the
        // sequence's length eager and to the context in a graph, which a step of many rows cannot afford: such steps run in pieces)
        let latent12 = ops().any(|op| matches!(op, Op::Mla(a) if self.lossless.as_ref().is_some_and(|lx| lx.rings.get(a.ring).is_some_and(Option::is_some))));
        let graphs = self.rgraph_on && graphable_all(ops()) && !latent12;
        let (nst, pcap) = (self.states.len(), self.chunk);
        let meta = Buf::zeroed(meta_states(pcap, most) + 8 * most * (2 * nst.max(1) + 1))?;
        Ok(Some(RowTabs { tab, dup, win, meta, pcap, nst, held: self.held.on(), rows: most, graphs, made: Default::default() }))
    }

    /// Ring `ring`'s room in the pools, and the tables of the pass's rows that decode in its group (`RowTabs`): the first row's, and the entries from one row's to the
    /// next's (a reader that takes one table a row reads each row's first copy).
    pub(super) fn lead_ring(&self, ring: usize) -> (u64, u64, usize) {
        let (tab, t, dup) = self.row_tab(ring);
        (self.kc.ptr + self.ring_off[ring].0, tab, dup * t)
    }

    /// State `i` of the pass's rows that decode, in the rows' state table (`RowTabs::states_at`): the address of row 0's entry, and the entries from one row's to the next's
    /// (the entry half as many on is where the row's state is written: `state_table`).
    pub(super) fn lead_states(&self, i: usize) -> (u64, usize) {
        let rt = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).expect("a pass's decode rows have their tables");
        (rt.states_at() + 8 * i as u64, 2 * rt.nst)
    }

    /// State `i` of the pass's rows that decode where their sequences hold rows beside their states: the rows' table, which state and of how many (`held::notes`: every operation with a state
    /// takes its rows so, or none does).
    pub(super) fn held_table(&self, i: usize) -> Option<(u64, i32, i32)> {
        let rt = self.paged.as_ref().and_then(|pg| pg.rows.as_ref())?;
        rt.held.then(|| (rt.states_at(), i as i32, rt.nst as i32))
    }

    /// The entries of sequence `slot`'s tables changed since they were last copied, copied to the GPU past the engine's stream; the next step after the copies out that still
    /// read the blocks taken (`fence_wait`). The stream is waited for first, whoever calls and whatever a step that failed left on it: a copy of the same entries queued before
    /// (a finished sequence's, emptied) would otherwise land after this one, and the step would run on a table without the sequence's blocks. `upload_tables_queued` keeps that
    /// order with no wait.
    pub(super) fn upload_tables(&mut self, slot: usize) -> Result<()> {
        self.dev.sync()?;
        self.fence_wait()?;
        let Some(pg) = &mut self.paged else { return Ok(()) };
        #[cfg(feature = "dev")]
        {
            pg.queued = false;
        }
        for g in 0..pg.pages.groups() {
            if let Some((lo, hi)) = pg.pages.take_dirty(slot, g) {
                let v: Vec<i32> = pg.pages.table(slot, g)[lo..hi].iter().map(|&b| b as i32).collect();
                pg.tabs[g].write((slot * pg.tlen + lo) * 4, &v)?;
            }
        }
        Ok(())
    }

    /// Recurrent state `i`: the sequence's an operation runs on now in a pass over several, else the selected sequence's.
    pub(super) fn state(&self, i: usize) -> u64 {
        match self.at.get() {
            Some(k) => self.parts[k].states[i],
            None => self.states[i].ptr,
        }
    }

    /// Whether the rows of several sequences run in one pass (else each sequence's pass by itself): a whole model with no draft model (a head that follows several sequences is none:
    /// `Dyn::head_follows`), every operation row-wise or one that takes a sequence's rows at an offset.
    pub fn batchable(&self) -> bool {
        (self.draft.is_none() || self.head_follows()) && self.stage.first && self.stage.last && one_sequence_op(&self.big.d).is_none()
    }

    /// Whether the description has blocks of experts.
    pub(crate) fn has_experts(&self) -> bool {
        self.big.d.layers.iter().flatten().any(|op| matches!(op, Op::Moe(_)))
    }

    /// Whether a step of up to `EXACT_ROWS` rows gives each row the sums a one-row step does (`glyd-engine roundcheck`), but for the one change past a row alone that `alone_apart` says. A product over the experts groups a step's rows by expert, and adds a row's sum in an
    /// order the row's own choices give, whatever the rows beside it (`moecheck` holds that on every layout). Held so where the experts are all on this GPU as the core's layer. Not said of experts in the
    /// expert cache, cut across GPUs, in the hummingbird level's block or in the latent block (`experts::LatentMoe`), which no check of whole replies holds to the bit: with GLYD_ENGINE_BATCH_PREFILL=0 their decode steps run one sequence each, so
    /// every reply is the reply alone.
    pub(crate) fn rows_exact(&self) -> bool {
        !self.has_experts() || super::tp::comm().is_none() && self.big.moe.iter().all(|b| b.resident().is_some_and(|(l, _)| l.store().is_none()))
    }

    /// Whether a row alone in its pass has other last bits than a row beside others in a pass of up to `EXACT_ROWS` rows that decode, which have one set at any of those counts: where a layer's experts take one launch of a round's rows from
    /// 2 rows on and a row alone has the step products (`experts_tile::rows_of`). Not where every reply is to be the reply alone (`experts_beside`). In a pass that ends for the rows that are read (src/dynamic/read_rows.rs) the experts behind that
    /// place run on those rows alone, so there it is their number that counts: one for a prompt alone, and for a row beside a chunk that is not its prompt's last.
    #[cfg(feature = "dev")]
    pub(crate) fn alone_apart(&self) -> Result<bool> {
        if self.even_sums() || !self.prompts_together() {
            return Ok(false);
        }
        self.big.moe.iter().filter_map(|b| b.resident()).try_fold(false, |apart, (l, _)| Ok(apart || l.tiled(2)? && !l.tiled(1)?))
    }

    /// Whether passes of 17 to `TILE_ROWS` rows that all decode have their products made by the tile that all of the GPU's processors share, where it takes the matrix (`Dyn::tile_takes`). A row's bits are
    /// then the same at any of those counts, and others than in a pass of 16 rows or fewer. So not where every reply is to be the reply alone, whose rows keep the few-row products at every count.
    pub(super) fn tiles(&self) -> bool {
        (self.skinny.tile_on() || self.hopper_steps()) && !exact() && self.prompts_together()
    }

    /// Which kernels make the products of a step's 17 rows and more on a whole Hopper GPU, where the matrix has them (`dense_hopper::Steps`); the library's on every other.
    pub(super) fn step_way(&self) -> Steps {
        self.many.as_ref().map_or(Steps::Library, crate::dense_hopper::DenseHopper::step_way)
    }

    /// Whether those are the engine's own on Hopper: in all else than the kernel as the tile's are (`tiles`).
    pub(super) fn hopper_steps(&self) -> bool {
        self.step_way() != Steps::Library
    }

    /// The most rows of a pass, all of them rows that decode, whose products give every row the bits of its own pass: `few_rows_most`, but for the tile's passes (`tiles`), which end that at `EXACT_ROWS`.
    pub(crate) fn exact_rows_most(&self) -> usize {
        self.few_rows().own_bits()
    }

    /// The most rows of a pass, all of them rows that decode, in which a row's bits do not turn on how many there are, but for the one change past `EXACT_ROWS` that `tiles` says.
    pub(crate) fn same_rows_most(&self) -> usize {
        self.few_rows().same_bits()
    }

    fn few_rows(&self) -> FewRows {
        FewRows { most: self.few_rows_most(), tiles: self.tiles() }
    }

    /// The most rows of a pass, all of them rows that decode, that the engine takes as few rows, and so the most of a step with its guesses: `EXACT_ROWS`; or as many as the engine's few-row products take on
    /// a GPU class they were measured on, or Hopper's own of a step's rows, where they are the faster ones for nearly all of the model's matrices (`holds_more_rows`). A matter of the model's shapes and the GPU, never of a pass. A model with
    /// experts keeps `EXACT_ROWS` (`may_hold_more`).
    pub(crate) fn few_rows_most(&self) -> usize {
        *self.exact_most.get_or_init(|| {
            let (mut ours, mut theirs) = (0, 0);
            let hopper = self.hopper_steps() && self.tiles();
            let most = if hopper { crate::skinny::MOST_ROWS } else { self.skinny.most() };
            for p in self.big.mats.iter().filter_map(Mat::packed_opt) {
                let area = p.whole_rows() * p.pack.cols as usize;
                let gains = match self.step_way() {
                    Steps::Own | Steps::Tiles if hopper => self.many.as_ref().is_some_and(|k| k.takes_step(&p.pack, most)),
                    Steps::Shared | Steps::Anew if hopper => self.skinny.tiled(&p.pack, p.whole_rows(), most) && self.first_takes(p, 1),
                    Steps::First if hopper => self.first_takes(p, 1),
                    _ => self.skinny_takes(p, 1) && !self.skinny.lags_by(&p.pack, p.whole_rows(), most),
                };
                *(if gains { &mut ours } else { &mut theirs }) += area;
            }
            if may_hold_more(&self.big.d) && holds_more_rows(ours, theirs) {
                most.max(EXACT_ROWS)
            } else {
                EXACT_ROWS
            }
        })
    }

    /// Passes of as many rows as the engine's few-row products take hold each row's bits from now on, whichever products are the faster ones (`exact_rows_most`): a check's, whose small models have steps of
    /// `EXACT_ROWS` rows. The shared tile, whose rows have other bits, makes none of them. Before the engine is asked for a scheduler's step (`ModelStep::serve_rows`), which makes the room for them; the
    /// rows it holds then.
    #[cfg(feature = "dev")]
    pub(crate) fn hold_rows(&mut self) -> usize {
        // (the load has asked for the model's own number already)
        self.exact_most = self.skinny.most().max(EXACT_ROWS).into();
        self.skinny.no_tile();
        self.exact_rows_most()
    }

    /// The passes from now on have the products of packed matrices made in another order of their sums, or in their own again (None): by the shared tile where it takes the matrix, else by the kernel of a
    /// prompt's rows, all of them in order 0. In any other each product is so or the other way, at random by the order's number and its place in the pass: by a prompt's kernel where the tile would take
    /// it, by its own where the tile would not. A check's, to see what such a change of the last bits does by itself.
    #[cfg(feature = "dev")]
    pub(crate) fn round_otherwise(&self, order: Option<u32>) {
        self.skinny.all_tile(order.is_some());
        self.other_order.set(order.map(|n| (n, 0)));
    }

    /// Every pass from now on gives each row the bits it has alone, of however many rows that decode it is (`Dyn::lin_exact`), or as before again: a check's.
    #[cfg(feature = "dev")]
    pub(crate) fn rows_as_alone(&self, on: bool) {
        self.exact_pass.set(on);
    }

    /// The most rows of a step with guesses of the draft head (`guess_rows`): of a dense model as many as this GPU takes as few, with a block draft model a block for each sequence, and on a GPU that
    /// takes every guess all of them.
    pub(crate) fn guess_rows_most(&self) -> usize {
        self.few_rows().guessed(self.has_experts(), self.wide_steps()).min(self.chunk)
    }

    /// Whether this engine's GPU takes every guess of a draft head (`takes_every_guess`).
    fn every_guess_here(&self) -> bool {
        takes_every_guess(self.gpu_code, self.dev.sms)
    }

    /// Whether a step may have `BLOCK_ROWS` rows whose logits are read (`head_rows`).
    pub(crate) fn wide_steps(&self) -> bool {
        self.head_in_blocks() || self.every_guess_here()
    }

    /// Why a decode step of several sequences is a pass a sequence on this engine, in words; None where one pass takes all their rows (`decode_rows`; a group of
    /// GPUs asks every one's before its first step: `apart_across`).
    pub(super) fn rows_apart(&self) -> Option<&'static str> {
        if !self.batchable() {
            Some("it drafts with a model or a head of its own, runs in stages, or has an operation that keeps a sequence's data outside its keys, values and states")
        } else if !self.prompts_together() && !self.rows_exact() {
            Some("every reply is to be the reply alone to the last bit, which is not held when rows share a pass for experts in the expert cache, across GPUs, at the hummingbird level or in a latent space with a norm of its own")
        } else {
            None
        }
    }

    /// `rows_apart` on a GPU of a group that holds every layer across them (src/dynamic/tp.rs), for `users` sequences: beside this engine's own reasons, an expert
    /// cache across the group, and a GPU whose free memory does not hold the pools (`page`, which gives the rings back before it asks). Asked after the
    /// head's rows are made (`set_head_rows`) and before any other room of the sequences is.
    pub(super) fn apart_across(&self, users: usize) -> Result<Option<String>> {
        if let Some(why) = self.rows_apart() {
            return Ok(Some(why.into()));
        }
        let Some(c) = super::tp::comm() else { return Ok(None) };
        if c.caches() {
            return Ok(Some("its experts are in a cache across the GPUs, whose places are planned for one sequence's calls".into()));
        }
        let r = SeqRoom::of(&self.big.d, self.ctx, self.one);
        let (more, now) = (users.saturating_sub(1) as u64, (self.kc.bytes + self.vc.bytes) as u64);
        // (what the GPU is to have beside what it holds: the pools of every user's whole context and their tables in place of the one sequence's rings, or a
        // ring more for each; and each later sequence's states)
        let (need, back) = if self.pageable() {
            let tables = (users * r.per.len() * self.ctx.div_ceil(BLOCK) * 4) as u64;
            (r.budget_of(users) + r.block.iter().sum::<u64>() + tables + more * r.state, now)
        } else {
            (more * (now + r.state), 0)
        };
        // (two places of the group on one GPU, a check's, each take it)
        let (free, places) = (self.dev.mem_info()?.0 as u64, c.places_here());
        if places * need + KEEP as u64 > free + places * back {
            let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
            return Ok(Some(format!(
                "the keys, values and states of {users} sequences in one pass take {:.0} MiB and {:.0} MiB kept free, and the GPU has {:.0} MiB",
                mib(places * need),
                mib(KEEP as u64),
                mib(free + places * back)
            )));
        }
        Ok(None)
    }

    /// Room for `users` sequences on a GPU of a group that holds every layer across them, made as one GPU's (`serve_rows`), and what the scheduler asks of a step
    /// on it. The group's plan counts every user's whole context on every GPU (src/plan.rs `across_users`), so the pools are made to hold it: no step then finds
    /// them short on one GPU and not on another.
    pub(super) fn serve_across(&mut self, users: usize) -> Result<super::tp::Shape> {
        self.take_plan(users, SeqRoom::of(&self.big.d, self.ctx, self.one).most_bytes(users));
        let seqs = self.serve_rows(users)?.ok_or_else(|| crate::ffi::Error("an engine of a group of GPUs that holds no scheduler's step".into()))?;
        Ok(super::tp::Shape {
            seqs,
            chunk: ModelStep::chunk(self),
            prompts: ModelStep::prefill_rows(self),
            short: ModelStep::prefill_together(self),
            shared: ModelStep::prefill_shared(self),
            one_step: ModelStep::one_step(self),
            graphs: self.rows_top().unwrap_or(0),
        })
    }

    /// Steps of several rows that decode run eager from here on: in a group of GPUs where one could not capture them, whose padded rows the others' gathers
    /// would wait for (src/dynamic/tp.rs).
    pub(super) fn rows_eager_only(&mut self) -> Result<()> {
        self.dev.sync()?;
        self.rgraphs.clear();
        if let Some(rt) = self.paged.as_mut().and_then(|pg| pg.rows.as_mut()) {
            rt.graphs = false;
        }
        Ok(())
    }

    /// The least window of the layers whose attention slides (none: every layer reads the whole sequence).
    #[cfg(feature = "dev")]
    pub(crate) fn least_window(&self) -> Option<usize> {
        self.big.d.rings.iter().map(|r| r.window).filter(|&w| w > 0 && w != usize::MAX).min()
    }

    /// The tokens a start found by name is a whole number of: the blocks of every group whole (BLOCK, or a compressed group's BLOCK `ratio`).
    #[cfg(feature = "dev")]
    pub(crate) fn whole_start(&self) -> usize {
        let gcd = |mut a: usize, mut b: usize| {
            while b > 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        self.big.d.rings.iter().map(|r| BLOCK * r.ratio.max(1)).fold(BLOCK, |a, b| a / gcd(a, b) * b)
    }

    /// Whether a kept sequence can be cut back before its end (`ModelStep::resume`): no recurrent state, which is what it is after its last token. (A latent cache is
    /// a ring as any keys are.)
    pub(crate) fn cuts(&self) -> bool {
        self.states.is_empty()
    }

    /// Sequence `slot`'s tokens in its cache.
    pub(super) fn seq_n(&self, slot: usize) -> usize {
        if slot == self.seq {
            self.n
        } else {
            self.seqs[slot].as_ref().map_or(0, |s| s.n)
        }
    }

    /// Sequence `slot` holds `n` tokens now. Every path that leaves it fewer than it had comes through here, so its mark goes here where it is past them: the states there are of tokens the
    /// sequence no longer has, whatever it runs next. (What else names a place of a sequence: the rows it holds beside its states reach no further back than their own count,
    /// `held_rows::Held::reaches`; the states kept at boundaries, on the GPU and in the computer's memory, are found by their block's name, which carries the text, and `Pages::shrink` takes the name
    /// off the block the end is in; keys and values, the drafting head's and 12-bit pages' too, are written again from the end on before a row reads them.)
    /// How far its rings were written stays as it was, with the rows past its end that a verify pass or a step launched ahead may have written (`pages::Written`).
    pub(super) fn set_seq_n(&mut self, slot: usize, n: usize) {
        let had = if slot == self.seq { self.n } else { self.seqs.get(slot).and_then(Option::as_ref).map_or(0, |s| s.n) };
        self.written.holds(slot, had + self.checked, n);
        if let Some(m) = self.snap_n.get_mut(slot).filter(|m| **m > n) {
            *m = 0;
        }
        if slot == self.seq {
            self.n = n;
        } else if let Some(s) = self.seqs.get_mut(slot).and_then(Option::as_mut) {
            s.n = n;
        }
    }

    /// Sequence `slot`'s caches and states (none of them copied).
    pub(super) fn part_of(&self, slot: usize, row0: usize, rows: usize, start: usize) -> Result<Part> {
        let (kc, vc) = match self.paged {
            // (paged: every sequence's blocks are in the pools; its tables say which)
            Some(_) => (self.kc.ptr, self.vc.ptr),
            None if slot == self.seq => (self.kc.ptr, self.vc.ptr),
            None => self.other(slot).map(|s| (s.kc.ptr, s.vc.ptr))?,
        };
        Ok(Part { slot, row0, rows, start, kc, vc, states: self.states_in(slot, self.places.at(slot))?, to: None, word: 0 })
    }

    /// A sequence that is not the selected one.
    fn other(&self, slot: usize) -> Result<&super::Seq> {
        let s = self.seqs.get(slot).and_then(Option::as_ref);
        s.ok_or_else(|| crate::ffi::Error(format!("sequence {slot}: this engine holds {}", self.seqs.len())))
    }

    /// The addresses of the states of the sequence in `slot` in `place` (its own buffers: None).
    pub(super) fn states_in(&self, slot: usize, place: super::places::Place) -> Result<Vec<u64>> {
        let bufs = match place {
            Some(p) => &self.places.bufs[p],
            None if slot == self.seq => &self.states,
            None => &self.other(slot)?.states,
        };
        Ok(bufs.iter().map(|b| b.ptr).collect())
    }

    /// Sequence `slot` empty again: no tokens, its states zeroed (its cache is overwritten as it runs). A slot swapped out: after the copy that reads its states.
    pub(super) fn empty(&mut self, slot: usize) -> Result<()> {
        self.unsettled_wait(slot)?;
        self.prompt_is(slot, None);
        self.places.home(slot);
        self.held.whole(slot);
        self.set_seq_n(slot, 0);
        if slot == self.seq {
            self.pending = None;
            for b in &self.states {
                b.fill_async(0, self.dev.stream)?;
            }
        } else if let Some(s) = self.seqs.get_mut(slot).and_then(Option::as_mut) {
            s.pending = None;
            for b in &s.states {
                b.fill_async(0, self.dev.stream)?;
            }
        }
        Ok(())
    }

    /// Whether this executor gives hidden states (`ModelStep::hidden`): its model whole on this GPU, no draft model beside it; and where `both_ways`, every
    /// layer's mixing of the tokens an attention over every position of the input (no window, no pick, no recurrent or convolution state), which reads both
    /// ways where its rows' last keys are the input's last (`Dyn::both`).
    pub(super) fn hidden_fits(&self, both_ways: bool) -> Result<()> {
        if !self.stage.first || !self.stage.last {
            return err("an embedding model in stages across GPUs: its hidden states are read on one GPU that holds every layer");
        }
        if self.drafting() {
            return err("an embedding model with a draft model: it writes no tokens to draft");
        }
        if self.big.d.blocks.is_some() {
            return err(format!("{}: embeddings of a text diffusion model, whose passes are of whole blocks", self.big.d.family));
        }
        if !both_ways {
            return Ok(());
        }
        let d = &self.big.d;
        if !d.states.is_empty() {
            return err(format!("{}: layers with a recurrent or convolution state read the tokens before a token alone, not both ways", d.family));
        }
        // (the operations that mix a token's row with others' other than the attention: each reads the tokens before it alone)
        const ONE_WAY: [&str; 23] = [
            "GdnConv",
            "GdnDelta",
            "MambaConv",
            "MambaScan",
            "ShortConv",
            "ConvRes",
            "ConvDyn",
            "KdaConv",
            "KdaDelta",
            "KdaOut",
            "CompQ",
            "CompKv",
            "Compress",
            "CompAttn",
            "IdxKeys",
            "IdxQ",
            "IdxPick",
            "IdxRegions",
            "IdxDash",
            "IdxMean",
            "Mla",
            "LinearAt",
            "MsgMix",
        ];
        for (l, ops) in d.layers.iter().enumerate() {
            for op in ops {
                match op {
                    // (a two-sided window, EmbeddingGemma 2's sliding layers: each row's keys centred on its own position, `AttnOp::two_sided`)
                    Op::Attn(a)
                        if (a.window > 0 && !a.two_sided) || a.picked || a.kept.is_some() || a.prompt_kept.is_some() || a.dash.is_some() || a.rel.is_some() =>
                    {
                        return err(format!(
                            "{}: layer {l}'s attention is over a window, a pick or relative positions, which the rows' last keys alone do not make both ways",
                            d.family
                        ))
                    }
                    _ => {
                        let name = format!("{op:?}");
                        let kind = name.split([' ', '(', '{']).next().unwrap_or("");
                        if ONE_WAY.contains(&kind) {
                            return err(format!("{}: layer {l}'s {kind} reads the tokens before a token alone, not both ways", d.family));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// `ModelStep::hidden` on this executor: the input run as a sequence alone in slot 0 (an embedding model's engine runs no other: `Sched::embed`), in
    /// chunks where it reads its tokens in order and in one pass where it reads both ways (every row's last key the input's last, `Dyn::both`), eager and
    /// with no head; after each pass its rows' final normed hidden states read back (`final_rows`); the slot emptied after, whatever the passes did.
    pub(super) fn hidden_of(&mut self, tokens: &[u32], both_ways: bool) -> Result<Vec<f32>> {
        self.hidden_fits(both_ways)?;
        let (total, slot) = (tokens.len(), 0usize);
        input_fits(total, both_ways && self.long_both_not().is_some(), self.chunk, self.ctx)?;
        self.settle_slot(slot)?;
        if self.seq_n(slot) != 0 {
            return err("the engine holds a sequence in slot 0: an embedding pass runs on an engine that runs none");
        }
        if !ModelStep::grow(self, slot as i32, total)? {
            return err(format!("the cache has no room for an input of {total} tokens"));
        }
        let rows = match both_ways && total > self.chunk {
            true => self.hidden_long(slot, tokens),
            false => self.hidden_passes(slot, tokens, both_ways),
        };
        let emptied = ModelStep::release(self, &[slot as i32]);
        let rows = rows?;
        emptied?;
        Ok(rows)
    }

    /// The most inputs, and their tokens together, one pass of `hidden_batch` takes: a sequence's slot each, a pass's rows in all.
    pub(super) fn hidden_room(&self) -> (usize, usize) {
        (self.seqs.len().max(1), self.chunk)
    }

    /// `ModelStep::hidden_batch` on this executor (`batch_fits` first: each input as `hidden_of` takes it, and the pass's room): several inputs in one pass (`hidden_room`: a slot each, from slot 0, a pass's rows in all), each a
    /// sequence of its own in the pass's parts, its rows reading their own sequence's keys alone (each part's attention its own, as a pass of prompts runs
    /// them), every key of its input where it reads both ways (each row's last key its input's last); the final normed rows read back and cut by input; the
    /// slots emptied after, whatever the pass did. One input is `hidden_of`'s.
    pub(super) fn hidden_batch_of(&mut self, inputs: &[Vec<u32>], both_ways: bool) -> Result<Vec<Vec<f32>>> {
        if inputs.len() == 1 {
            return Ok(vec![self.hidden_of(&inputs[0], both_ways)?]);
        }
        self.hidden_fits(both_ways)?;
        let lens: Vec<usize> = inputs.iter().map(Vec::len).collect();
        batch_fits(&lens, both_ways, self.hidden_room(), self.ctx)?;
        let n: usize = lens.iter().sum();
        for slot in 0..inputs.len() {
            self.settle_slot(slot)?;
            if self.seq_n(slot) != 0 {
                return err(format!("the engine holds a sequence in slot {slot}: an embedding pass runs on an engine that runs none"));
            }
        }
        let mut grown = Vec::with_capacity(inputs.len());
        let mut r = Ok(());
        for (slot, t) in inputs.iter().enumerate() {
            match ModelStep::grow(self, slot as i32, t.len()) {
                Ok(true) => grown.push(slot as i32),
                Ok(false) => r = err(format!("the cache has no room for {} inputs of {n} tokens", inputs.len())),
                Err(e) => r = Err(e),
            }
            if r.is_err() {
                break;
            }
        }
        let rows = r.and_then(|_| self.hidden_one_pass(inputs, both_ways));
        let emptied = ModelStep::release(self, &grown);
        let rows = rows?;
        emptied?;
        Ok(rows)
    }

    /// `hidden_batch_of`'s pass over its inputs, input i in slot i.
    fn hidden_one_pass(&mut self, inputs: &[Vec<u32>], both_ways: bool) -> Result<Vec<Vec<f32>>> {
        let n: usize = inputs.iter().map(Vec::len).sum();
        let writes: Vec<(usize, usize, usize)> = inputs.iter().enumerate().map(|(s, t)| (s, 0, t.len())).collect();
        self.host_before(&writes)?;
        self.host_aside();
        let (mut parts, mut pos, mut last, mut ropes, mut tokens) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (slot, t) in inputs.iter().enumerate() {
            parts.push(self.part_of(slot, tokens.len(), t.len(), 0)?);
            ropes.extend((0..t.len()).map(|i| (slot, i as i64)));
            pos.extend(0..t.len() as i32);
            // (both ways: each row's last key its own input's last; in order, its own position)
            last.extend((0..t.len() as i32).map(|i| if both_ways { t.len() as i32 - 1 } else { i }));
            tokens.extend_from_slice(t);
        }
        self.dev.sync()?;
        self.rope_write(&ropes)?;
        let pp = match self.paged.as_ref().and_then(|pg| pg.rows.as_ref()) {
            Some(rt) => {
                rt.write(&pos, &[], &[])?;
                rt.pos_at()
            }
            None => {
                self.pos.write(0, &pos)?;
                self.pos.ptr
            }
        };
        let lb = Buf::new(4 * n)?;
        lb.write(0, &last)?;
        (self.parts, self.head_rows) = (parts, Vec::new());
        self.lead.set(0);
        self.dec.set(0);
        self.both.set(both_ways);
        self.exact_pass.set(true);
        // SAFETY: live buffers of the engine and of each sequence, the pass's rows within a chunk's; `lb` holds a last key for each row.
        let r = unsafe { self.embed(&tokens) }.and_then(|_| unsafe { self.forward(&self.big, n, (pp, lb.ptr), 0) });
        self.both.set(false);
        self.exact_pass.set(false);
        self.dec.set(usize::MAX);
        self.parts.clear();
        r?;
        for (slot, t) in inputs.iter().enumerate() {
            self.set_seq_n(slot, t.len());
        }
        let rows = self.final_rows(n)?;
        self.host_window()?;
        self.kv12_stepped();
        self.end_expert_step()?;
        let h = self.big.d.hidden;
        let mut out = Vec::with_capacity(inputs.len());
        let mut at = 0;
        for t in inputs {
            out.push(rows[at * h..(at + t.len()) * h].to_vec());
            at += t.len();
        }
        Ok(out)
    }

    /// Why an input read both ways may not be longer than a pass on this engine (`hidden_long`), or None: it may, up to the context. Each layer is one
    /// attention that writes its keys, after operations that read no other layer's keys (the products of the block's input), and each attention's ring
    /// holds every position (a window's too: EmbeddingGemma 2's two-sided rings, `lower::gemma4`), so that every chunk's keys of a layer are there before
    /// any of its rows reads them; its keys and values in bf16 (12-bit pages unpack a pass's rows alone); images' rows at their places in the sequence, one GPU.
    pub(super) fn long_both_not(&self) -> Option<String> {
        let d = &self.big.d;
        if self.lossless.is_some() {
            return Some("its keys and values in 12-bit pages".into());
        }
        // (images whose rows are written over their tokens' at their places are staged a chunk at a time; positions and rows added at later layers are not)
        if self.vis.as_ref().is_some_and(|v| !v.in_place()) {
            return Some("an image tower whose rows turn by positions of their own or go in after the first layer".into());
        }
        for (l, ops) in d.layers.iter().enumerate() {
            let attns: Vec<&super::attn::AttnOp> = ops.iter().filter_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).collect();
            match attns[..] {
                [a] if a.writes && d.rings.get(a.ring).is_some_and(|r| r.window == 0 && r.ratio == 1) => {}
                _ => return Some(format!("layer {l} is not one attention that writes its keys into a ring of every position")),
            }
        }
        None
    }

    /// An input read both ways longer than a pass (`long_both_not`: None), layer by layer over its chunks: the embedding and the first operation of each
    /// chunk, then for each layer every chunk's operations up to its attention and the attention's preparation (its keys and values into the ring, every
    /// chunk's before any row reads them), then every chunk's whole layer, its rows reading every key of the input (`Dyn::both`, each row's last key the
    /// input's last). What a chunk hands the next layer (`boundary`: the residual and the slots a layer reads first) is kept between, a buffer of the
    /// input's rows a slot; the final normed rows read back a chunk at a time (`final_rows`). Each layer's products of a chunk's rows up to its attention run
    /// twice (once for the keys, once in the layer), the cost of one pass's rows of activations.
    fn hidden_long(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        self.select(slot)?;
        let (total, ch) = (tokens.len(), self.chunk.max(1));
        self.host_before(&[(slot, 0, total)])?;
        self.host_aside();
        let bound = self.boundary();
        let keep: Vec<(super::Slot, usize, Buf)> = bound.iter().map(|&(s, w)| Ok((s, w, Buf::new(total * w * 2)?))).collect::<Result<_>>()?;
        let pos = Buf::new(4 * total)?;
        pos.write(0, &(0..total as i32).collect::<Vec<i32>>())?;
        let last = Buf::new(4 * total)?;
        last.write(0, &vec![(total - 1) as i32; total])?;
        let chunks: Vec<(usize, usize)> = (0..total).step_by(ch).map(|a| (a, ch.min(total - a))).collect();
        let at = |a: usize| (pos.ptr + 4 * a as u64, last.ptr + 4 * a as u64);
        self.both.set(true);
        self.exact_pass.set(true);
        self.dec.set(0);
        // (each chunk's embedding rows, an image's written over its tokens', and the first operation)
        let mut first = Ok(());
        for &(a, n) in &chunks {
            first = self.long_first(slot, &tokens[a..a + n], a, at(a)).and_then(|_| self.long_rows(&keep, a, n, false));
            if first.is_err() {
                break;
            }
        }
        let p = &self.big;
        let save = |a: usize, n: usize| self.long_rows(&keep, a, n, false);
        let put = |a: usize, n: usize| self.long_rows(&keep, a, n, true);
        let run = first.and_then(|_| {
            for (l, ops) in p.d.layers.iter().enumerate() {
                let ai = ops.iter().position(|o| matches!(o, Op::Attn(_))).ok_or_else(|| crate::ffi::Error(format!("layer {l}: no attention")))?;
                let Op::Attn(attn) = &ops[ai] else { unreachable!() };
                for &(a, n) in &chunks {
                    self.start.set(a);
                    put(a, n)?;
                    // SAFETY: live buffers of the engine, a chunk's rows; `at` holds a position and a last key for each of the input's rows.
                    unsafe {
                        self.pass_prepare(p, n, at(a))?;
                        for (i, op) in ops[..ai].iter().enumerate() {
                            self.op(p, l, i, op, n, at(a))?;
                        }
                        self.attn_prep(p, attn, n, at(a))?;
                    }
                }
                for &(a, n) in &chunks {
                    self.start.set(a);
                    put(a, n)?;
                    // SAFETY: as above.
                    unsafe {
                        self.pass_prepare(p, n, at(a))?;
                        for (i, op) in ops.iter().enumerate() {
                            self.op(p, l, i, op, n, at(a))?;
                        }
                    }
                    save(a, n)?;
                }
            }
            let mut out = Vec::with_capacity(total * p.d.hidden);
            for &(a, n) in &chunks {
                put(a, n)?;
                out.extend(self.final_rows(n)?);
            }
            Ok(out)
        });
        self.both.set(false);
        self.exact_pass.set(false);
        self.dec.set(usize::MAX);
        let out = run?;
        self.n = total;
        self.host_window()?;
        self.kv12_stepped();
        self.end_expert_step()?;
        Ok(out)
    }

    /// `hidden_long`'s first part of the chunk `tokens` at `a` of the input in slot `slot`: its embedding rows, its images' staged over them, and the
    /// operation before the first layer; `at` a position and a last key for each of its rows.
    fn long_first(&mut self, slot: usize, tokens: &[u32], a: usize, at: (u64, u64)) -> Result<()> {
        let n = tokens.len();
        self.start.set(a);
        self.dev.sync()?;
        // SAFETY: live buffers of the engine, sized for a chunk.
        unsafe { self.embed(tokens)? };
        self.stage_images(&[(slot, 0, a, n)])?;
        let p = &self.big;
        // SAFETY: as above; `at` holds a position and a last key for each of the chunk's rows.
        unsafe {
            self.pass_prepare(p, n, at)?;
            self.op(p, 0, 0, &p.d.first, n, at)
        }
    }

    /// The slots a layer hands the next (`hidden_long`'s `keep`: a slot, its width, a buffer of the input's rows) of the chunk of `n` rows at `a`: kept, or
    /// put `back` for the operations that read them.
    fn long_rows(&self, keep: &[(super::Slot, usize, Buf)], a: usize, n: usize, back: bool) -> Result<()> {
        for (sl, w, b) in keep {
            let (slot, kept) = (self.big.slot(*sl), b.ptr + (a * w * 2) as u64);
            let (to, from) = if back { (slot, kept) } else { (kept, slot) };
            // SAFETY: the slot holds a pass's rows, n of them here; the buffer the input's.
            unsafe { copy_d2d_async(to, from, n * w * 2, self.dev.stream)? };
        }
        Ok(())
    }

    /// `hidden_of`'s passes over the input in slot `slot`.
    fn hidden_passes(&mut self, slot: usize, tokens: &[u32], both_ways: bool) -> Result<Vec<f32>> {
        self.select(slot)?;
        let total = tokens.len();
        let mut out = Vec::with_capacity(total * self.big.d.hidden);
        // (both ways: every row's last key the input's last, which the attention's warp kernels read as the bound of its keys)
        let last = match both_ways {
            true => {
                let b = Buf::new(4 * total)?;
                b.write(0, &vec![(total - 1) as i32; total])?;
                Some(b)
            }
            false => None,
        };
        let mut at = 0;
        while at < total {
            let n = self.one.min(total - at);
            let chunk = &tokens[at..at + n];
            // (this pass's room: a sliding window's blocks are the window behind the newest token, so the room asked for the whole input is the first passes' alone, and the
            // passes after it need theirs as the window moves on)
            if !ModelStep::grow(self, slot as i32, self.n + n)? {
                return err(format!("the cache has no room for an input of {total} tokens"));
            }
            self.host_before(&[(slot, self.n, n)])?;
            self.host_aside();
            let pos: Vec<i32> = (0..n).map(|i| (self.n + i) as i32).collect();
            self.dev.sync()?;
            self.pos.write(0, &pos)?;
            self.rope_write(&pos.iter().map(|&p| (slot, p as i64)).collect::<Vec<_>>())?;
            let pp = self.pos.ptr;
            self.start.set(self.n);
            // SAFETY: live buffers of the engine, sized for a chunk; `last` holds a position for each of the pass's rows.
            unsafe { self.embed(chunk)? };
            self.stage_images(&[(slot, 0, self.n, n)])?;
            self.dec.set(0);
            self.both.set(both_ways);
            self.exact_pass.set(true);
            // SAFETY: as above.
            let r = unsafe { self.forward(&self.big, n, (pp, last.as_ref().map_or(pp, |b| b.ptr)), 0) };
            self.both.set(false);
            self.exact_pass.set(false);
            self.dec.set(usize::MAX);
            r?;
            self.n += n;
            out.extend(self.final_rows(n)?);
            self.host_window()?;
            self.kv12_stepped();
            self.end_expert_step()?;
            at += n;
        }
        Ok(out)
    }

    /// The final normed hidden state of the last pass's `n` rows, widened from bf16: H, where the last layer's norm wrote it, else the final norm the head
    /// makes on its rows (`ModelDesc::final_norm`: the residual plus a slot, normed) made here on every row into a buffer of its own.
    fn final_rows(&self, n: usize) -> Result<Vec<f32>> {
        let (p, s) = (&self.big, self.dev.stream);
        let hid = p.d.hidden;
        let mut words = vec![0u16; n * hid];
        match p.d.final_norm {
            Some((w, y, plus1)) => {
                let out = Buf::new(n * hid * 2)?;
                let (x, y, w) = (p.slot(super::Slot::X), p.slot(y), p.small[w].ptr);
                // SAFETY: the pass's n rows of X and of the slot added, the norm's weight, and room for n rows.
                unsafe {
                    if plus1 {
                        self.k35.rmsnorm_add(s, x, y, w, out.ptr, n as u32, hid as i32, p.d.eps)?;
                    } else {
                        self.kern.rmsnorm_add(s, x, y, w, out.ptr, n as u32, hid as i32, p.d.eps)?;
                    }
                }
                self.dev.sync()?;
                out.read(0, &mut words)?;
            }
            None => {
                self.dev.sync()?;
                p.slots[super::Slot::H as usize].read(0, &mut words)?;
            }
        }
        Ok(words.into_iter().map(|w| f32::from_bits((w as u32) << 16)).collect())
    }

    /// Sequence `slot`'s prompt chunk `tokens` (at its place in the sequence), as `prefill` runs one chunk: the head on its last row where `last`.
    fn chunk_alone(&mut self, slot: usize, tokens: &[u32], last: bool, score: Option<&mut super::score::Ask>) -> Result<Option<Sample>> {
        self.settle_slot(slot)?;
        self.select(slot)?;
        let n = tokens.len();
        if n == 0 || n > self.one || self.n + n + 1 > self.ctx {
            return err(format!("a chunk of {n} tokens after {}, where a chunk holds {} and the cache {}", self.n, self.one, self.ctx));
        }
        let pos: Vec<i32> = (0..n).map(|i| (self.n + i) as i32).collect();
        self.dev.sync()?;
        self.pos.write(0, &pos)?;
        self.pages_told(slot, self.n, tokens)?;
        self.rope_write(&pos.iter().map(|&p| (slot, p as i64)).collect::<Vec<_>>())?;
        let pp = self.pos.ptr;
        self.start.set(self.n);
        // SAFETY: live buffers of the engine, sized for a chunk.
        unsafe { self.embed_ahead(tokens)? };
        self.stage_images(&[(slot, 0, self.n, n)])?;
        // SAFETY: as above.
        self.dec.set(0);
        self.ask_few(score.is_none());
        let r = unsafe {
            // (a draft's part of the chunk, as `prefill` hands it: a draft model's first input, a draft head's rows)
            // (a pass read for log-probabilities has its head after them, `score_rows`)
            self.pieces_pass(n, (pp, pp), (last && score.is_none()) as usize).and_then(|_| score.map_or(Ok(()), |ask| self.score_rows(n, last, ask))).and_then(
                |_| match self.follows {
                    Some(_) => Ok(()),
                    None => self.draft_after_chunk(self.n, tokens, last),
                },
            )
        };
        self.dec.set(usize::MAX);
        self.ask_few(false);
        r?;
        let read: Vec<usize> = last.then_some(n - 1).into_iter().collect();
        self.pass_ran(self.rows_left(&[(slot, 0, self.n, n)], &read), false)?;
        self.n += n;
        self.prof_pass(0, n)?;
        if last {
            self.read_sample().map(Some)
        } else {
            Ok(None)
        }
    }

    /// `ModelStep::prefill`: `tokens` at `start` of sequence `slot`, a chunk alone; `score`: its rows' log-probabilities asked for (`ModelStep::score`).
    pub(super) fn prefill_asked(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        last: bool,
        score: Option<&mut super::score::Ask>,
    ) -> Result<Option<Sample>> {
        if self.seq_n(slot) != start {
            return err(format!("a chunk at {start} of sequence {slot}, which holds {}", self.seq_n(slot)));
        }
        let timed = super::prof::begin();
        self.host_before(&[(slot, start, tokens.len())])?;
        if score.is_some() {
            self.host_aside();
        }
        let r = self.chunk_alone(slot, tokens, last, score)?;
        self.host_window()?;
        self.kv12_stepped();
        self.cands.fresh(last as usize);
        self.end_expert_step()?;
        super::prof::end(timed, 0, tokens.len());
        Ok(r)
    }

    /// Places for the states after each guessed row of a pass of `jobs` (a sequence's jobs after its first: `sched::Row::drafts`), where the model has states: each such
    /// sequence with the place of its states now and one a guess. The sequences whose places these take have theirs copied home first.
    fn guessed(&mut self, jobs: &[(usize, &[u32], bool)]) -> Result<Vec<(usize, Vec<super::places::Place>)>> {
        self.places.moved_on();
        if self.states.is_empty() {
            return Ok(Vec::new());
        }
        let mut asks: Vec<(usize, usize, usize)> = Vec::new();
        for run in jobs.chunk_by(|a, b| a.0 == b.0).filter(|r| r.len() > 1) {
            if run.iter().any(|j| j.1.len() != 1) || asks.iter().any(|a| a.0 == run[0].0) {
                return err("a sequence's guessed tokens: one row each, after its own");
            }
            asks.push((run[0].0, self.seq_n(run[0].0), run.len() - 1));
        }
        // (rows held beside the states need no place: `held_part`)
        if asks.is_empty() || self.held.on() {
            return Ok(Vec::new());
        }
        let own: Vec<super::places::Place> = asks.iter().map(|a| self.places.at(a.0)).collect();
        let Some((home, to)) = self.places.step(&asks) else {
            return err(format!(
                "{} guessed rows in a step, where this engine has places for the states after {}",
                asks.iter().map(|a| a.2).sum::<usize>(),
                self.places.len()
            ));
        };
        for (slot, p) in home {
            self.copy_home(slot, p)?;
        }
        Ok(asks.iter().zip(own).zip(to).map(|((a, own), to)| (a.0, std::iter::once(own).chain(to).collect())).collect())
    }

    /// One pass over the rows of several sequences: each `(slot, tokens, last)` at the sequence's place; a sample after the last row of each that is `last`, in order.
    ///
    /// `decoding`: the leading jobs that are rows that decode (a token each, sampled; a sequence's drafts after its own row: `sched::Row::drafts`), the rest prompts' chunks. Exact replies take each row by it (`Dyn::dec`): a
    /// prompt's chunk of one token is a prompt's row, not a step's.
    fn pass(&mut self, jobs: &[(usize, &[u32], bool)], decoding: usize) -> Result<Vec<Option<Sample>>> {
        let n: usize = jobs.iter().map(|j| j.1.len()).sum();
        let asked = jobs.iter().filter(|j| j.2).count();
        if n > self.chunk || asked > self.head_room() {
            return err(format!("a pass of {n} rows and {asked} samples, where a pass holds {} and the head {}", self.chunk, self.head_room()));
        }
        // (a sliding window's ring has room for so many of one sequence's rows beside its window)
        if let Some(j) = jobs.iter().find(|j| j.1.len() > self.one) {
            return err(format!("{} rows of sequence {} in a pass, where one sequence has {} at most", j.1.len(), j.0, self.one));
        }
        let (mut parts, mut pos, mut tokens, mut head_rows) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut spans, mut ropes) = (Vec::new(), Vec::new());
        let guessed = self.guessed(jobs)?;
        // (the leading rows that decode, a token of a sequence each: `lead` below)
        let room = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).map_or(0, |rt| rt.rows);
        let exact = self.exact_rows();
        let lead = if exact { decoding.min(room) } else { jobs.iter().take_while(|j| j.1.len() == 1).count().min(room) };
        if asked == n {
            // (the keys of the guesses the draft head makes behind this step)
            let mut rows: Vec<(usize, usize)> = Vec::new();
            for j in jobs {
                match rows.last_mut() {
                    Some(r) if r.0 == j.0 => r.1 += 1,
                    _ => rows.push((j.0, 1)),
                }
            }
            self.behind_room(&rows)?;
        }
        // (the sequence of the job before and where it ended: a row's drafts are jobs of a token each after it, at the positions that follow)
        let mut before: Option<(usize, usize)> = None;
        for (i, &(slot, t, last)) in jobs.iter().enumerate() {
            let (first, start) = match before {
                Some((s, end)) if s == slot => (false, end),
                _ => {
                    self.settle_slot(slot)?;
                    (true, self.seq_n(slot))
                }
            };
            before = Some((slot, start + t.len()));
            // (a prompt leaves a place for its first token; a row that decodes may stand in the last one, as in a step of such rows alone)
            let after = (parts.len() >= decoding) as usize;
            if t.is_empty() || start + t.len() + after > self.ctx {
                return err(format!("{} tokens after {start}, where the cache holds {}", t.len(), self.ctx));
            }
            self.pages_told(slot, start, t)?;
            let mut part = self.part_of(slot, tokens.len(), t.len(), start)?;
            if self.held.on() {
                // (the sequence's rows, its own token's the one that is sure: the step runs to its end)
                let rows = jobs[i..lead.max(i)].iter().take_while(|j| j.0 == slot).count();
                self.held_part(&mut part, if first { rows } else { 0 }, start + 1)?;
            }
            if let Some((_, at)) = guessed.iter().find(|g| g.0 == slot) {
                // (its own row's states stay where they are; a guessed row goes on from those after the row before it, and leaves its own in its place)
                let row = start - self.seq_n(slot);
                part.states = self.states_in(slot, at[row.saturating_sub(1)])?;
                part.to = (row > 0).then(|| self.states_in(slot, at[row])).transpose()?;
            }
            parts.push(part);
            spans.push((slot, tokens.len(), start, t.len()));
            ropes.extend((0..t.len()).map(|i| (slot, (start + i) as i64)));
            pos.extend((0..t.len()).map(|i| (start + i) as i32));
            tokens.extend_from_slice(t);
            if last {
                head_rows.push(tokens.len() - 1);
            }
        }
        // (the leading rows that decode, a token of a sequence each: their attention one launch, or one call of the library's decode, a layer, each row through its own table
        // (`RowTabs`); a step of nothing else, padded to a graph's rows, that graph's replay (`rows_bucket`): its padding rows at position -1, which write and read no key)
        let decode = if exact { decoding == jobs.len() && lead == decoding } else { lead == jobs.len() && asked == lead };
        if parts[lead..].iter().any(|p| p.to.is_some()) {
            return err(format!("a guessed token past the {lead} rows of a step whose states its table names"));
        }
        let graph = if decode { self.rows_bucket(n) } else { None };
        // (a step of rows that decode alone, several, that runs eager: counted, for the checks that hold such steps to their graphs)
        if decode && n > 1 && graph.is_none() {
            self.rows_eager.set(self.rows_eager.get() + 1);
        }
        let rows = graph.unwrap_or(n);
        #[cfg(feature = "dev")]
        if decode {
            crate::stepsizes::step(n, rows);
        }
        if let Some(k) = graph {
            pos.resize(k, -1);
            ropes.resize(k, (0, -1));
            tokens.resize(k, tokens[0]);
            head_rows = (0..k).collect();
        }
        self.dev.sync()?;
        self.rope_write(&ropes)?;
        // (the step's metadata in one copy where the rows' tables are (`RowTabs::meta`): the positions; the slots of the rows that decode, a graph's padding rows -1, the rows
        // past the lead, a prompt's, with no entry; each such row's recurrent states' addresses, a padding row's 0)
        let pp = match self.paged.as_ref().and_then(|pg| pg.rows.as_ref()) {
            Some(rt) => {
                let height = if graph.is_some() { rows } else { lead };
                let mut slots: Vec<i32> = jobs[..lead].iter().map(|j| j.0 as i32).collect();
                slots.resize(height, -1);
                let states = if rt.nst > 0 && height > 0 { state_table(&parts[..lead], height, rt.nst, rt.held) } else { Vec::new() };
                rt.write(&pos, &slots, &states)?;
                rt.pos_at()
            }
            None => {
                self.pos.write(0, &pos)?;
                self.pos.ptr
            }
        };
        (self.parts, self.head_rows) = (parts, head_rows);
        self.lead.set(if graph.is_some() { rows } else { lead });
        // (a pass that is no whole graph's in pieces (src/dynamic/pieces.rs): one that holds a prompt's tokens, or rows that decode of a description that takes no whole graph of
        // them; such rows of one that does run eager where its graph is not taken (GLYD_ENGINE_ROWS_GRAPH=0))
        let whole = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).is_some_and(|rt| rt.graphs);
        let pieces = !whole || jobs.iter().any(|j| j.1.len() > 1 || !j.2);
        // (a step of rows that decode and nothing else: the expert cache's plan on the GPU takes its calls of up to `devplan::DEV_STEP_ROWS` rows, eager as in its graph)
        self.step_rows(decode);
        self.dec.set(if graph.is_some() { usize::MAX } else { decoding });
        self.ask_few(true);
        // SAFETY: live buffers of the engine and of each sequence, the pass's rows within a chunk's (a graph's padded rows within the head's).
        if let Some(f) = &self.follows {
            f.waited(1);
        }
        // (a graph copies the rows of tables on the host up by a node of its own: they are gathered before it is launched)
        let embedded = unsafe {
            if graph.is_some() {
                self.embed(&tokens)
            } else {
                self.embed_ahead(&tokens)
            }
        };
        let r = embedded.and_then(|_| self.stage_images(&spans)).and_then(|_| unsafe {
            match graph {
                Some(k) => self.rows_replay(k, false),
                None if pieces => self.pieces_pass(n, (pp, pp), asked),
                None => self.forward(&self.big, n, (pp, pp), asked),
            }
        });
        self.step_rows(false);
        self.dec.set(usize::MAX);
        self.ask_few(false);
        self.parts.clear();
        // (a graph's rows are the head's own, in order, and so are those of a pass that ended for them alone)
        let moved = graph.is_none() && !self.few.ended.get() && super::moves(&self.head_rows, n);
        let left = self.rows_left(&spans, &self.head_rows);
        self.head_rows.clear();
        self.lead.set(0);
        r?;
        // (the draws of this pass's rows, where it is the whole step: a step of several passes, or of a prompt alone, has them after its last, `launch`)
        if self.row_draws.len() == asked {
            self.queue_draws(asked)?;
        }
        // (the head's first pass behind the step, or all of them: the engine has room for the one or the other, `Dyn::follow_room`)
        let first = asked == n && self.first_behind(&spans)?;
        self.pass_ran(left, moved)?;
        let behind = asked == n && self.follow_behind(&spans, &tokens[..n])?;
        for &(slot, t, _) in jobs {
            let to = self.seq_n(slot) + t.len();
            self.set_seq_n(slot, to);
        }
        // (the step's tokens as soon as it has run, not after the head's passes behind it)
        let heads = if behind { self.step_landed(asked)? } else { self.head_out(asked, false)?.0 };
        if !behind {
            self.behind_read(first, heads.iter().map(|h| h.0), asked)?;
        }
        // (GLYD_PROF=1: the rows that decode, a token each with its sample, and the prompts' tokens)
        let rows = jobs.iter().filter(|j| j.1.len() == 1 && j.2).count();
        self.prof_pass(rows, n - rows)?;
        let mut heads = heads.into_iter();
        Ok(jobs.iter().map(|j| j.2.then(|| heads.next().map(|(token, logit)| Sample { token, logit, logprob: None })).flatten()).collect())
    }

    /// The rows of the CUDA graph a step of `n` rows that decode (and nothing else) replays (vLLM's full graphs of uniform decode batches at a ladder of
    /// padded sizes): `bucket`'s ladder up to `rows_top`, or n itself where a block of experts is in the expert cache (`rows_exact_sizes`); None: the step runs eager.
    fn rows_bucket(&self, n: usize) -> Option<usize> {
        let top = self.rows_top()?;
        if self.rows_exact_sizes() {
            return (2..=top).contains(&n).then_some(n);
        }
        bucket(n, top, self.steps_between())
    }

    /// The rows up to which steps have graphs of the sizes of `draft::BETWEEN` here, and are not padded to 128 or 192; 0: none. On a GPU whose tiles for a step's rows have one of 96 beside that of 128 (`dense_hopper::FED_TILES`), which
    /// take just the rows there are; the same GPU has tiles of 160 and 176 rows for a larger pass, where 177 rows and more take one of 256. A row has the bits in 80, 96 and 112 rows that it has in 128; in more than 128 it has those of
    /// another tile, and may have others in 160 rows than in 192, as in 192 than in 128. The products of other GPUs take such rows in groups of 64, and those of the lossless and the FP8 layouts go by other tiles, whose bits of a row
    /// are not promised to be the same up to 128. Those past 128 rows only where a development build asks for them (`dense_hopper::past_128`: GLYD_ENGINE_ROWS_BETWEEN=176); its GLYD_ENGINE_ROWS_BETWEEN=0: none, to compare; 1: all on any GPU, to run `roundcheck`'s steps of them where no such tile is.
    pub(crate) fn steps_between(&self) -> usize {
        let tiled = |m: &Mat| !matches!(m, Mat::F8(_)) && !m.packed_opt().is_some_and(|p| p.pack.is_twelve());
        let word = crate::tune!("GLYD_ENGINE_ROWS_BETWEEN");
        let all = crate::draft::BETWEEN[crate::draft::BETWEEN.len() - 1];
        match word.as_deref() {
            _ if !self.big.mats.iter().all(tiled) => 0,
            Some("0") => 0,
            Some("1") => all,
            _ if !self.many.as_ref().is_some_and(|k| k.has_step_tile(96)) => 0,
            _ if crate::dense_hopper::past_128() => all,
            _ => 128,
        }
    }

    /// Whether the graphs of steps of rows that decode are of every row count, not padded: where a block of experts is in the expert cache, whose plan a padding row's
    /// choices would join (taking places, sending the host pairs), so that the cache's calls, and the host's sums, would not be the eager step's.
    fn rows_exact_sizes(&self) -> bool {
        self.big.moe.iter().any(|b| b.store().is_some())
    }

    /// The most rows a step of rows that decode replays a graph of (`rows_bucket`'s ladder's top), where the description takes such a graph (`RowTabs::graphs`) and the engine
    /// captures graphs at all: the head's rows, the rows' tables' and a chunk's; and where a block of experts is in the expert cache (planned on the GPU: a block that reads
    /// the router's choices on the host takes no graph at all), the most rows a decode step's call planned there has (`devplan::DEV_STEP_ROWS`). A call of more rows is the store's plan on
    /// the host, which reads the router's choices there (its waves copy every miss where the misses outnumber the places, which the plan on the GPU does not do), so a
    /// step of more rows runs eager. None: every such step runs eager. GLYD_ENGINE_ROWS_GRAPH=0 (a development build's) runs every such step eager, to compare.
    fn rows_top(&self) -> Option<usize> {
        let rt = self.paged.as_ref()?.rows.as_ref().filter(|rt| rt.graphs)?;
        // (a traced pass runs eager: no graph holds a layer's end)
        if self.graphs_off.get() || crate::hb_usage::recording() || self.tracing() || crate::tune!("GLYD_ENGINE_ROWS_GRAPH").is_some_and(|v| v == "0") {
            return None;
        }
        let most = self.head_room().min(rt.rows).min(self.chunk);
        Some(if self.rows_exact_sizes() { most.min(crate::devplan::DEV_STEP_ROWS) } else { most })
    }

    /// Whether steps of several rows that decode replay CUDA graphs (`rows_bucket`).
    #[cfg(feature = "dev")]
    pub(crate) fn rows_graphs(&self) -> bool {
        self.rows_bucket(2).is_some()
    }

    /// The most rows a step of rows that decode replays a graph of (`rows_top`; 0: none).
    #[cfg(feature = "dev")]
    pub(crate) fn rows_graph_top(&self) -> usize {
        self.rows_top().unwrap_or(0)
    }

    /// The expert caches told whether the calls to come are a decode step's of rows (`ExpertStore::set_step_rows`).
    fn step_rows(&self, on: bool) {
        self.big.moe.iter().filter_map(|b| b.store()).for_each(|s| s.set_step_rows(on));
    }

    /// Each served step from here on timed (`Gaps`), whatever the environment asks (`steps_read`).
    #[cfg(feature = "dev")]
    pub(crate) fn time_steps(&mut self) -> Result<()> {
        self.gaps = Some(Gaps::new()?);
        Ok(())
    }

    /// The served steps read since they were timed: those with a time on the GPU, and those unmeasured.
    #[cfg(feature = "dev")]
    pub(crate) fn steps_read(&self) -> [u64; 2] {
        self.gaps.as_ref().map_or([0; 2], |g| g.read.get())
    }

    /// The graphs of steps of rows that decode captured, by their rows, and how many times each was replayed.
    #[cfg(feature = "dev")]
    pub(crate) fn rows_replays_by_size(&self) -> Vec<(usize, u64)> {
        let mut v: Vec<(usize, u64)> = self.rgraphs.iter().map(|g| (g.rows, g.played.get())).collect();
        v.sort_unstable();
        v
    }

    /// The graphs of steps of rows that decode, every size of `rows_bucket`'s ladder, captured before the first request (as vLLM captures its at start), so that no
    /// step waits on a capture: each after a warm-up pass of padding rows alone (position -1: no key read or written, no sequence's state touched).
    pub(super) fn capture_rows(&mut self) -> Result<()> {
        let Some(most) = self.rows_top() else { return Ok(()) };
        let mut sizes: Vec<usize> = (2..=most).filter_map(|n| self.rows_bucket(n)).collect();
        sizes.dedup();
        for k in sizes {
            if self.rgraphs.iter().any(|g| g.rows == k) {
                continue;
            }
            self.dev.sync()?;
            // (positions and slots -1, no row's state: no key read or written, the recurrent layers' kernels skip every row)
            let rt = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).expect("room for the rows' tables");
            rt.write(&vec![-1i32; k], &vec![-1i32; k], &vec![0u64; k * rt.per()])?;
            self.rope_write(&vec![(0, -1); k])?;
            // (a part of no row of its own: the pass is one over several sequences, its rows all the lead's)
            (self.parts, self.head_rows) = (vec![self.part_of(self.seq, 0, 1, 0)?], (0..k).collect());
            self.lead.set(k);
            self.step_rows(true);
            // SAFETY: the engine's buffers, sized for the head's rows (k at most); the padding rows write no cache.
            let r = unsafe { self.embed(&vec![0u32; k]).and_then(|_| self.rows_replay(k, true)) };
            self.step_rows(false);
            self.parts.clear();
            self.head_rows.clear();
            self.lead.set(0);
            r?;
        }
        // (--prof: the warm-ups' events are no request's)
        self.prof_take()?;
        self.dev.sync()
    }

    /// A step of `k` rows that decode (padded: `pass`), its embedding queued: the graph of k rows replayed; where there is none yet, the step run eager and then captured
    /// (its first run is the warm-up a capture needs: every buffer and kernel it takes made). The pass's rows' positions, slots and tokens are in the buffers the graph reads.
    /// `start`: the capture is `capture_rows`' (else one in a request's step, counted: `rows_late`).
    unsafe fn rows_replay(&mut self, k: usize, start: bool) -> Result<()> {
        if let Some(i) = self.rgraphs.iter().position(|g| g.rows == k) {
            self.replay(&self.rgraphs[i].graph)?;
            // (the step's last work: the graph holds the head too; `forward` marks an eager pass's)
            self.gap_end()?;
            self.rgraphs[i].played.set(self.rgraphs[i].played.get() + 1);
            self.rplayed.set(Some(i));
            self.dcalls.set(self.rgraphs[i].calls);
            self.rows_replays.set(self.rows_replays.get() + 1);
            return Ok(());
        }
        if !start {
            self.rows_late.set(self.rows_late.get() + 1);
        }
        // (the positions in the step's metadata, which every replay reads: `RowTabs::meta`)
        let pp = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).map_or(self.pos.ptr, |rt| rt.pos_at());
        self.forward(&self.big, k, (pp, pp), k)?;
        // (--prof: the eager pass's events kept for its profile, the capture's kept with the graph)
        let eager = self.prof.as_ref().map(|p| std::mem::take(&mut *p.borrow_mut()));
        let queued = self.queued.get();
        self.capturing.set(true);
        let g = self.dev.capture(|| {
            // SAFETY: as the eager pass above, on the same buffers.
            unsafe { self.forward(&self.big, k, (pp, pp), k) }
        });
        self.capturing.set(false);
        self.queued.set(queued);
        let marks = match (&self.prof, eager) {
            (Some(p), Some(e)) => std::mem::replace(&mut *p.borrow_mut(), e),
            _ => Vec::new(),
        };
        match g {
            Ok(graph) => self.rgraphs.push(super::RowsGraph { rows: k, graph, marks, calls: self.dcalls.get(), played: std::cell::Cell::new(0) }),
            Err(e) => {
                // (the step ran; a capture that fails leaves such steps eager from here, as they were)
                eprintln!("glyd: a decode step of {k} rows could not be captured as a CUDA graph ({e}): such steps run eager");
                self.rows_lost.set(self.rows_lost.get() + 1);
                if let Some(rt) = self.paged.as_mut().and_then(|pg| pg.rows.as_mut()) {
                    rt.graphs = false;
                }
            }
        }
        Ok(())
    }

    /// Ready to be a scheduler's step for up to `users` sequences: the head's room for a row each, and as many more sequences as the GPU's free memory holds (the first is this one's). None where this
    /// engine runs one sequence only (a draft model, a stage of a split model, a description `add_seqs` refuses).
    pub fn serve_rows(&mut self, users: usize) -> Result<Option<usize>> {
        // (exact replies: a model they are not held for is refused here, before it takes a request, and the way they are held taken: `ExactWay`)
        self.take_exact_way()?;
        // (the pools are made on this engine's GPU, whatever looked at another one on this thread since the load)
        self.dev.make_current()?;
        // (once several sequences are there, they stay)
        self.drafts_beside |= self.planned.map_or(users, |p| users.min(p.0)) > 1;
        let follows = self.head_follows();
        if self.draft.is_some() && !follows && self.stage.first && self.stage.last {
            // (a drafted model: its one sequence, each decode step a drafting round, `ModelStep::draft`; more of them where its drafter follows them, `Dyn::head_follows`)
            self.reset()?;
            self.make_lanes()?;
            self.reserve_draw_rooms()?;
            return Ok(Some(1));
        }
        // (a stage of a model across GPUs: the run of the stages is the step, src/dynamic/split.rs)
        if self.draft.is_some() && !follows || !self.stage.first || !self.stage.last {
            return Ok(None);
        }
        if one_sequence_op(&self.big.d).is_some() {
            // (an operation that keeps a sequence's data outside the rings and states each sequence holds: one sequence, the scheduler's step of one slot)
            self.reset()?;
            self.make_lanes()?;
            self.reserve_draw_rooms()?;
            return Ok(Some(1));
        }
        if self.seqs.len() > 1 {
            // (made ready already)
            return Ok(Some(self.seqs.len()));
        }
        // (a step's sequences begin empty: what a reply before this left in the one sequence is not a scheduler's, which would find its first slot holding tokens)
        self.reset()?;
        // (no more than the plan's sequences, where a plan sized this engine: `take_plan`)
        let users = self.planned.map_or(users, |p| users.min(p.0)).clamp(1, self.chunk.min(BLOCK_ROWS));
        // (prompt lookup's verify pass reads a head row for each of its rows: room for VERIFY_ROWS, `lookup_round`; where the drafts of several sequences ride in a
        // step, the rows a step gives the bits of their own passes, `ModelStep::draft_rows`)
        let guesses = match &self.lookup {
            // (where such a step's rows are those of a pass of few, or no step's are)
            _ if follows => Some(Guesses::ByHead { beside: self.head_beside(users), most: self.guess_rows_most() }),
            d => d.as_ref().map(|d| if d.looks_up().is_some() { Guesses::of(&self.big.d, self.few_rows_most()) } else { Guesses::Alone }),
        };
        let head = step_rows(users, guesses).min(self.chunk.min(head_rows(follows && self.wide_steps() || users > HEAD_ROWS)));
        if head > 1 {
            self.set_head_rows(head)?;
        }
        if follows {
            self.follow_room(users)?;
        }
        // (a model with recurrent states and no latent cache keeps each sequence's states at its prompt's end too: a second copy of them a sequence)
        let marks = ModelStep::keeps(self) && self.can_mark();
        let states: usize = self.states.iter().map(|b| b.bytes).sum();
        if self.pageable() {
            // (keys and values in pools of blocks: a user takes the blocks its tokens fill, so the users asked for all have a sequence, and the memory decides how many tokens they hold together;
            // the marks' copies first, so the pools are sized by what is left)
            if marks {
                self.mark_room(users)?;
                self.snap_room(users)?;
            }
            self.page(users, None)?;
            self.cache_full = Some(self.cache_bytes());
            self.add_seqs(users - 1)?;
            if super::tp::comm().is_none() {
                // (the room in the host store for the images of the sequences sent back for room: as the plan sizes it, from what the computer has free now that the
                // experts' host tier is in it. Not on a GPU of a group, whose pools hold every sequence whole: none is sent back)
                self.swap_room(crate::plan::swap_area(self.swap_backs() as u64, crate::offload::host_memory()) as usize)?;
                self.make_lanes()?;
            }
            self.reserve_draw_rooms()?;
            self.capture_rows()?;
            self.capture_pieces()?;
            if let Some(note) = self.guess_note().filter(|_| !self.guesses_said) {
                eprintln!("Guessed tokens in the steps' rows: {note}");
                self.guesses_said = true;
            }
            return Ok(Some(users));
        }
        let per = (self.kc.bytes + self.vc.bytes + states * (1 + marks as usize)).max(1);
        let (free, _) = self.dev.mem_info()?;
        let fit = ((free.saturating_sub(KEEP + states * marks as usize) as f64 * self.share) as usize / per).min(users - 1);
        // (the plan's sequences, each its own rings (`SeqRoom::own_seqs`): a GPU that holds fewer refuses the plan, which promised more than this engine holds)
        let more = match self.planned {
            Some((_, kv)) => {
                let want = SeqRoom::of(&self.big.d, self.ctx, self.one).own_seqs(users, kv) - 1;
                if want > fit && self.share >= 1.0 {
                    return err(format!("the plan gives {} sequences rings of their own, and the GPU's free memory holds {}", want + 1, fit + 1));
                }
                want.min(fit)
            }
            None if free_sized() || users == 1 => fit,
            None => return unplanned(&format!("the rings of {users} sequences")),
        };
        if marks {
            self.mark_room(more + 1)?;
        }
        self.add_seqs(more)?;
        if super::tp::comm().is_none() {
            self.make_lanes()?;
        }
        self.reserve_draw_rooms()?;
        self.capture_pieces()?;
        Ok(Some(more + 1))
    }

    /// Room for `slots` sequences' states at their marks.
    fn mark_room(&mut self, slots: usize) -> Result<()> {
        self.snaps = snaps::copies(slots, &self.states.iter().map(|b| b.bytes).collect::<Vec<_>>())?;
        self.snap_n = vec![0; slots];
        Ok(())
    }

    /// The pool of states kept at block boundaries (src/dynamic/snaps.rs) of an engine for `users` sequences: `snaps::count` copies, or as many as the plan's bytes have room for beside one whole context
    /// (`SeqRoom::copies`); boundaries every `snaps::every` tokens (or as `ask_state_every` asked).
    fn snap_room(&mut self, users: usize) -> Result<()> {
        let bytes: Vec<usize> = self.states.iter().map(|b| b.bytes).collect();
        let most = snaps::count(bytes.iter().sum());
        let n = self.planned.map_or(most, |(_, kv)| {
            let g = self.pool_groups();
            let sr = SeqRoom::beside(&self.big.d, &g.rings[self.big.d.rings.len()..], self.ctx, self.one);
            sr.copies_beside(users, kv.saturating_sub(g.once as u64), context_bytes(self.ctx, &g.per, &g.covers, &g.keep)).min(most)
        });
        if n < most && self.pool_copies != Some(n) {
            eprintln!(
                "glyd: the GPU has room for {n} of the {most} copies of a conversation's states that save reading the beginning of a prompt again: more prompts are read from their start. A shorter \
                 --context leaves room for them"
            );
        }
        self.pool_copies = Some(n);
        let every = if self.named.every > 0 { self.named.every } else { snaps::every(self.one, BLOCK) };
        self.named = if n > 0 { snaps::Snaps::new(n, &bytes, every)? } else { snaps::Snaps::none() };
        Ok(())
    }

    /// Prompts of up to `tokens` tokens in all read by one pass (as `as_step` makes the step), however long each is: a check that wants every row to decode beside rows alone.
    #[cfg(feature = "dev")]
    pub(crate) fn ask_prompts_together(&mut self, tokens: usize) {
        self.together = tokens;
    }

    /// States kept at boundaries every `every` tokens (a multiple of a block), where the pool is made (`as_step`): a check's short prompts reach boundaries a chunk apart
    /// would not.
    #[cfg(feature = "dev")]
    pub(crate) fn ask_state_every(&mut self, every: usize) {
        self.named = snaps::Snaps { every: (every / BLOCK).max(1) * BLOCK, ..snaps::Snaps::none() };
    }

    /// The states kept at each boundary `every` tokens apart of a sequence whose blocks are named `keys`: their bytes, None where no copy is held.
    #[cfg(feature = "dev")]
    pub(crate) fn kept_states(&self, keys: &[u128], every: usize) -> Result<Vec<Option<Vec<u8>>>> {
        self.dev.make_current()?;
        self.dev.sync()?;
        let read = |i: usize| -> Result<Vec<u8>> {
            let mut all = Vec::new();
            for b in &self.named.bufs[i] {
                let at = all.len();
                all.resize(at + b.bytes, 0u8);
                b.read(0, &mut all[at..])?;
            }
            Ok(all)
        };
        (1..=keys.len() * BLOCK / every).map(|j| self.kept_copy(keys, j * every / BLOCK).map(read).transpose()).collect()
    }

    /// Where the states after the first `n` tokens of the sequence in `slot` are: now, where those are all it has, or after a row of the step that landed last (a guessed
    /// one kept is not its last). None: held nowhere.
    fn states_after(&self, slot: usize, n: usize) -> Option<super::places::Place> {
        if self.held.on() {
            return self.held.reaches(slot, self.seq_n(slot), n).then_some(None);
        }
        if n == self.seq_n(slot) {
            return Some(self.places.at(slot));
        }
        self.places.after(slot, n)
    }

    /// The states of the sequence in `t`, in `place` (`states_after`), kept under `key`, the name of its block `b`, which ends at the token they are after (a boundary):
    /// where that block is the one the name finds and no copy of this run's is kept yet.
    fn keep_states_at(&mut self, t: usize, b: usize, key: u128, place: super::places::Place, kind: super::snaps::Kind) -> Result<()> {
        let pg = self.paged.as_ref().expect("paged");
        let blk = pg.pages.table(t, 0)[b];
        if blk == 0 || pg.pages.named(0, key) != Some(blk) {
            return Ok(());
        }
        let from = self.states_in(t, place)?;
        match self.named.lru.find(key, blk) {
            Some(i) if kind == super::snaps::Kind::End => self.named.lru.ends(i),
            Some(_) => {}
            None => self.host_states_leave(key, kind)?,
        }
        let Some(i) = self.named.lru.place(key, blk, kind) else { return Ok(()) };
        self.fill_copy(i, |e, i| {
            if e.held.on() {
                let to: Vec<u64> = e.named.bufs[i].iter().map(|b| b.ptr).collect();
                return e.states_to(t, (b + 1) * BLOCK, &to);
            }
            for (j, &src) in from.iter().enumerate() {
                // SAFETY: the sequence's state and its kept copy's buffer, of the state's bytes.
                unsafe { copy_d2d_async(e.named.bufs[i][j].ptr, src, e.states[j].bytes, e.dev.stream)? };
            }
            Ok(())
        })
    }

    /// Copy `i` of the pool of states, just given to a name (`Lru::place`, `renew`), filled by `fill`. One that `fill` did not fill to its end is no one's again:
    /// the name would find the states of whoever had the copy before.
    pub(super) fn fill_copy(&mut self, i: usize, fill: impl FnOnce(&Dyn, usize) -> Result<()>) -> Result<()> {
        fill(self, i).inspect_err(|_| self.named.lru.let_go(i))
    }

    /// Whether the pool of states kept at boundaries is made (boundaries asked for, and copies to keep them in).
    pub(super) fn pooled(&self) -> bool {
        self.named.every > 0 && !self.named.bufs.is_empty()
    }

    /// The copy of the pool that holds the states after the first `j` blocks named `keys`: kept for the block their name finds now.
    pub(super) fn kept_copy(&self, keys: &[u128], j: usize) -> Option<usize> {
        let pg = self.paged.as_ref()?;
        let key = *keys.get(j.checked_sub(1)?)?;
        self.named.lru.find(key, pg.pages.named(0, key)?)
    }

    /// Whether a served model's sequences have their states copied aside at a mark (`ModelStep::mark`), for a kept sequence to go on from: recurrent states (a latent cache
    /// is a ring, whose blocks a mark keeps as any keys'; so are DeepSeek-V4's compressed entries, whose states are its compressors' open windows alone).
    pub(crate) fn can_mark(&self) -> bool {
        !self.states.is_empty()
    }

    /// A round is one step of the rows that decode and the prompts' chunks (`ModelStep::round`, docs/design/runtime.md section 5), each weight read once for both: a reply does not stop
    /// while a prompt that came in is run. GLYD_ENGINE_ONE_STEP=0: the round of two passes, a prompt pass and then a decode step. The record that set it:
    /// benchmarks/gpu/rtx4080-one-step-round-2026-11-22 (gemma-4-12B, 8 requests coming in: the gap between a reply's tokens, 99th percentile, 282 to 144 ms with 1k prompts and 465 to
    /// 168 ms with 4k, the prompts' first token and the total tokens/s the same or better). What it costs: a row that rides in a prompt's step is computed by the kernel of a step of that
    /// many rows, not its own pass's (the module's note), so a reply under load is not the reply alone to the last bit, as it already is not when more than 16 sequences decode together.
    pub(super) fn one_step_asked() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("GLYD_ENGINE_ONE_STEP").is_none_or(|v| v != "0"))
    }

    /// The rows of a step that holds both rows that decode and a prompt's chunk, where GLYD_ENGINE_STEP_TOKENS says: by default a step holds what a pass holds (a chunk: 512 rows for
    /// Gemma 4), which the record above found level with the round of two passes for the prompt's first token and the total. Fewer rows make the gaps between a reply's tokens shorter and
    /// the prompts slower: at 256 the gaps were 82 and 97 ms and the prompts' first token 8% to 10% later, at 64 the first token was 2 to 3 times later and the total a fifth to a third less.
    fn step_tokens() -> Option<usize> {
        static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *N.get_or_init(|| std::env::var("GLYD_ENGINE_STEP_TOKENS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0))
    }
}

/// The prompt tokens a step takes beside any number of rows, so that a prompt moves while many sequences decode.
const STEP_LEAST: usize = 16;

/// The GPU memory left free beside the sequences' pools or rings, for the products' workspaces and the driver (`Dyn::page`, `Dyn::serve_rows`).
const KEEP: usize = 512 << 20;

/// The most prompt tokens a step takes beside rows that decode. Their next tokens come with the whole pass, so a reply waits as long as all of its prompts take: a pass that holds more of them (`plan::PASSES`) is for
/// prompts alone. Two whole parts of a prompt (`plan::PARTS`), so that two users' prompts still share a pass beside replies.
const BESIDE_REPLIES: usize = 2 * crate::plan::PARTS[0];

/// `ModelStep::prompt_budget` of an engine whose passes hold `chunk` rows, `rows` of them rows that decode: at most `BESIDE_REPLIES`, or what GLYD_ENGINE_STEP_TOKENS leaves of a step beside those rows.
pub(super) fn prompt_budget(chunk: usize, rows: usize) -> usize {
    let asked = Dyn::step_tokens().map(|n| n.saturating_sub(rows));
    asked.unwrap_or(if rows == 0 { chunk } else { BESIDE_REPLIES }).max(STEP_LEAST).min(chunk.saturating_sub(rows))
}

/// The most rows of a pass whose products give every row the bits of its own pass on every GPU and family (the library's kernels change past it: `glyd-engine roundcheck` measures it on every
/// family). A pass of rows that all decode is one of few rows up to more of them where the engine's own few-row products are measured: `Dyn::few_rows_most`.
pub(crate) const EXACT_ROWS: usize = 16;

/// The most rows of a step whose logits are read (`Dyn::set_head_rows`) for up to as many sequences; those of more sequences, or with a block draft model that follows the steps, are `BLOCK_ROWS`.
pub(crate) const HEAD_ROWS: usize = 64;

/// The most rows of any step, twice the most sequences of a server (`sched::MAX_USERS`); and those of a step in which a block draft model's guesses ride: a whole block of 16 for each of 16 sequences. The guesses of a block are there whether a step checks them or not, so that one
/// more costs its row in the step alone, and how many of them pay is chosen by the steps' times (`draft::ahead`). Past the rows a pass takes as few a row has the bits of a larger pass, as it has beside
/// as many other sequences.
pub(crate) const BLOCK_ROWS: usize = 256;

/// The fewest sequences of a step that have every guess on such a GPU (`takes_every_guess`). Up to eight had room for all of them before, and as many run as pay by the times: one request alone loses
/// nothing for a rule that is about many.
const EVERY_FROM: usize = 9;

/// Whether a GPU of the code `code` (`fold::gpu_code`) and `sms` processors runs every guess of a draft head for every sequence of a step (`ModelStep::every_guess`), in steps of up to `BLOCK_ROWS` rows: 64 for 16
/// sequences of three guesses each, 128 for 32. The running requests have their token and all their guesses first, and the prompts what is left. That holds for a whole Hopper GPU (measured on an H100 PCIe of
/// 114 processors; a server of 1 to 16 users on a large GeForce card of the Ada generation gained nothing by it), and the guesses are fewer where the steps' own times say that fewer make clearly more tokens
/// (`draft::each_all`). Other GPUs have 64 rows and the number that pays by the times (`draft::ahead`).
/// A development build's GLYD_ENGINE_EVERY_GUESS=0 turns it off, to compare, and =1 has it on any GPU, for the times and the replies of a class before and after.
pub(crate) fn takes_every_guess(code: i64, sms: i32) -> bool {
    match crate::tune!("GLYD_ENGINE_EVERY_GUESS").as_deref() {
        Some(way) => way != "0",
        None => crate::fold::whole_hopper(code, sms.into()),
    }
}

/// The most rows of a step whose logits are read, `wide`: a block draft model follows the steps, or the GPU takes every guess of a draft head (`takes_every_guess`).
pub(crate) fn head_rows(wide: bool) -> usize {
    if wide {
        BLOCK_ROWS
    } else {
        HEAD_ROWS
    }
}

/// What a pass gives rows that all decode, by the most of them the engine takes as few (`Dyn::few_rows_most`) and by whether the shared tile makes the products of more than `EXACT_ROWS` (`Dyn::tiles`).
#[derive(Clone, Copy)]
struct FewRows {
    most: usize,
    tiles: bool,
}

impl FewRows {
    /// The most rows that each have the bits of their own pass (`Dyn::exact_rows_most`).
    fn own_bits(self) -> usize {
        if self.tiles {
            EXACT_ROWS
        } else {
            self.most
        }
    }

    /// The most rows whose bits do not turn on how many there are, but for the tile's one change past `EXACT_ROWS` (`Dyn::same_rows_most`).
    fn same_bits(self) -> usize {
        if self.tiles && self.most > EXACT_ROWS {
            crate::skinny::TILE_ROWS
        } else {
            self.most
        }
    }

    /// The most rows of a step with guesses of the draft head: how many pay is a matter of time, so all that are taken as few, whether each keeps its own pass's bits or not; beside experts, or where steps
    /// are `wide` (`head_rows`), as many as have their logits read.
    fn guessed(self, experts: bool, wide: bool) -> usize {
        if experts || wide {
            head_rows(wide)
        } else {
            self.most
        }
    }
}

/// The most rows of a step of a model `d` that has guesses of its draft head in it, for its plan: a model with experts takes them in steps of any size, a dense one in passes of few rows, on the GPUs that
/// take the most rows as few (`Dyn::guess_rows_most` is the engine's own). `blocks`: they are a block draft model's.
pub(crate) fn guess_rows(d: &super::ModelDesc, blocks: bool) -> usize {
    if blocks {
        BLOCK_ROWS
    } else if may_hold_more(d) {
        crate::skinny::MOST_ROWS
    } else {
        HEAD_ROWS
    }
}

/// Whether a pass of a description's is one of few rows past `EXACT_ROWS` of them too (`Dyn::few_rows_most`, and the rows a plan makes room for, `StepRoom`): the one place that
/// says which kinds of model do. Not one with experts: no check has held a row's bits in steps of 17 rows and more of such a
/// model, and one whose experts are in the cache or across GPUs is not held to them at two (`Dyn::rows_exact`).
fn may_hold_more(d: &super::ModelDesc) -> bool {
    !d.layers.iter().flatten().any(|op| matches!(op, super::Op::Moe(_)))
}

/// Whether a model holds passes of 17 rows and more to each row's own bits: `ours` the entries of its always-on matrices whose products the engine's few-row ones (src/skinny.rs) make faster there, `theirs` of those that would be
/// slower for it: the library's, whose products then run in launches of 16, and the engine's own that lag (`SkinnyKern::lags`). At most a sixth may be: launches of 16 cost such a matrix more than one product of all the rows, and
/// with more of them than that the step would lose more than the other matrices win (by the products' times on an L4, an RTX 4080 SUPER and an L40S).
fn holds_more_rows(ours: usize, theirs: usize) -> bool {
    ours > 0 && 6 * theirs <= ours + theirs
}

/// The most rows a step has with its sequences' drafts: `most`, those a pass takes as few rows (`Dyn::few_rows_most`). A reply is the same with drafts as without where the steps are of 16 rows or fewer; past
/// them a step's rows may have the bits of a larger one (`Dyn::exact_rows_most`), as they have beside so many other sequences. Each row takes memory too (`StepRoom`). A development build takes
/// GLYD_ENGINE_DRAFT_ROWS (to 64) to measure what larger steps would give.
fn drafted_rows(most: usize) -> usize {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    N.get_or_init(|| crate::tune!("GLYD_ENGINE_DRAFT_ROWS").and_then(|v| v.parse().ok())).unwrap_or(most)
}

/// The most rows of a step in which guesses ride, by who guesses (`followed`: the model's own draft head, or a draft model in its place) and whether the description has experts or the guesses are a
/// block's (`wide`): `few`, those of a pass of few rows (`Dyn::few_rows_most`); all there is room for with a head beside experts or a block draft model, whether such a model's steps of `few` rows keep
/// their bits or not. The rows a server makes room for and those a step takes go by this both. (Where every reply is held to the bits of the reply alone no head follows the steps: `Dyn::head_follows`.)
fn guessed_rows(followed: bool, wide: bool, few: usize) -> usize {
    if followed && wide {
        usize::MAX
    } else {
        few
    }
}

/// The most rows a step of `rows` sequences that decode has with their guesses, where the head has room for `head`; `prompt`: it reads a prompt's chunk too. `followed`: the model's own draft head makes the
/// guesses, or a draft model in its place; `wide`, `rewinds`: the description has experts or its followed steps are of up to `BLOCK_ROWS` rows (`Dyn::wide_steps`), or it has states that a round of
/// `draft` goes back in; `few`: `Dyn::few_rows_most`.
/// One sequence alone drafts by itself where it can (`draft`), but no head that follows the steps does: its guesses have only the step's rows to run in, one sequence's too. And beside experts such a
/// head, and a block draft model beside any, has all the room there is: past `few` rows a reply may part from the one with no guesses where two tokens are nearly as likely, as it may beside as many other
/// requests.
fn rows_with_guesses((rows, prompt): (usize, bool), head: usize, followed: bool, wide: bool, rewinds: bool, few: usize) -> usize {
    match (prompt, rows) {
        (false, 1) if !followed && (wide || rewinds) => 0,
        (false, n) if n <= few => head.min(drafted_rows(guessed_rows(followed, wide, few))),
        _ => head,
    }
}

/// `GLYD_ENGINE_STEP_PROF=1` (a development build's): where a step's time goes, every 256 steps on stderr. The host's time in the step's call (`decode`, `round`; a launched
/// step's `launch` and `finish`) and between one step's call and the next one's (the scheduler, the sampler, the server); the GPU's from the step's first work to its last, and
/// its idle time before the step (from the step before's last work: `Gaps`). With a step that waits for its tokens, the GPU is idle for the host's work between steps. A
/// launched step's work runs on between its two calls, so its GPU time may be above the calls' and is at most the host's time from the first to the end of the second.
struct StepProf {
    at: std::time::Instant,
}

#[derive(Default)]
struct StepSums {
    n: usize,
    rows: usize,
    prompt: usize,
    call: f64,
    host: f64,
    hosts: usize,
    gpu: f64,
    gpus: usize,
    idle: f64,
    idles: usize,
    idle_each: Vec<f32>,
    last: Option<std::time::Instant>,
}

impl StepSums {
    /// A step's times of `Gaps::read`: each counted where it was measured.
    fn gpu_took(&mut self, (gpu, idle): (Option<f64>, Option<f64>)) {
        if let Some(ms) = gpu {
            (self.gpu, self.gpus) = (self.gpu + ms, self.gpus + 1);
        }
        if let Some(ms) = idle {
            (self.idle, self.idles) = (self.idle + ms, self.idles + 1);
            self.idle_each.push(ms as f32);
        }
    }

    /// The steps' line: the GPU's figures are the means of the steps they were measured on, which it says where those are not all; "unmeasured" where there is none.
    fn line(&self) -> String {
        let n = self.n as f64;
        let of = |k: usize| if k == self.n { String::new() } else { format!(" on {k} of them") };
        let gpu = match self.gpus {
            0 => "unmeasured".into(),
            k => format!("{:.3} ms{}", self.gpu / k as f64, of(k)),
        };
        let idle = match self.idles {
            0 => "unmeasured".into(),
            k => format!("{:.3} ms (the median{}; {:.3} the mean)", super::prof::median(&self.idle_each), of(k), self.idle / k as f64),
        };
        format!(
            "step profile, {} steps of {:.1} rows and {:.0} prompt tokens on average: the call {:.3} ms (the GPU from its first work to its last {gpu}), the host between steps {:.3} ms, the GPU idle before a step {idle}",
            self.n,
            self.rows as f64 / n,
            self.prompt as f64 / n,
            self.call / n,
            self.host / self.hosts.max(1) as f64,
        )
    }
}

thread_local!(static STEP_SUMS: std::cell::RefCell<StepSums> = std::cell::RefCell::new(StepSums::default()));

impl StepProf {
    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::tune!("GLYD_ENGINE_STEP_PROF").is_some_and(|v| v == "1"))
    }

    fn begin() -> Option<StepProf> {
        Self::on().then(|| StepProf { at: std::time::Instant::now() })
    }

    /// The step `p` began has its samples: `call` ms of the host's time in its calls (None: since `begin`), the GPU's times where `Gaps` took them.
    fn end(p: Option<StepProf>, rows: usize, prompt: usize, call: Option<f64>, times: (Option<f64>, Option<f64>)) {
        let Some(p) = p else { return };
        let now = std::time::Instant::now();
        let call = call.unwrap_or_else(|| now.duration_since(p.at).as_secs_f64() * 1e3);
        STEP_SUMS.with(|c| {
            let mut c = c.borrow_mut();
            if let Some(last) = c.last.filter(|&l| l <= p.at) {
                (c.host, c.hosts) = (c.host + p.at.duration_since(last).as_secs_f64() * 1e3, c.hosts + 1);
            }
            c.last = Some(now);
            (c.n, c.rows, c.prompt, c.call) = (c.n + 1, c.rows + rows, c.prompt + prompt, c.call + call);
            c.gpu_took(times);
            if c.n == 256 {
                eprintln!("{}", c.line());
                *c = StepSums { last: c.last, ..Default::default() };
            }
        });
    }
}

impl Dyn {
    /// Err where a later step has been launched over the last step's head rows (their logits are that step's now): a step's rows are read before the next is launched.
    fn rows_readable(&self) -> Result<()> {
        if self.lanes.as_ref().is_some_and(|l| l.stale) {
            return err("a step's logits read after a later step was launched over them");
        }
        Ok(())
    }

    /// A served step's figures: the host's (`StepProf`, its call `call` ms where given) and the GPU's (`Gaps`: step `k`, or the last begun, done by now; GLYD_PROF=1's too).
    fn step_times(&self, p: Option<StepProf>, rows: usize, prompt: usize, call: Option<f64>) {
        self.step_times_of(p, rows, prompt, call, None)
    }

    fn step_times_of(&self, p: Option<StepProf>, rows: usize, prompt: usize, call: Option<f64>, k: Option<usize>) {
        let times = self.gaps.as_ref().map_or((None, None), |g| g.read(k.unwrap_or_else(|| g.last())));
        if let Some(busy) = times.0.filter(|_| super::prof::on()) {
            super::prof::gpu_times(rows, prompt, busy, times.1);
        }
        StepProf::end(p, rows, prompt, call, times);
    }

    /// The passes from here on are one step's in `Gaps`, for as long as what is returned lives (`Gaps::open`).
    fn gap_step(&self) -> Option<OneStep> {
        self.gaps.as_ref().map(Gaps::open)
    }

    /// A pass begins its first work on the GPU (`Gaps`; not inside a graph's capture): its step's number there.
    pub(super) fn gap_begin(&self) -> Result<Option<usize>> {
        match &self.gaps {
            Some(g) if !self.capturing.get() => g.begin(self.dev.stream).map(Some),
            _ => Ok(None),
        }
    }

    /// The pass begun last has queued its last work (recorded again where it queues more).
    pub(super) fn gap_end(&self) -> Result<()> {
        match &self.gaps {
            Some(g) if !self.capturing.get() => g.end(g.last(), self.dev.stream),
            _ => Ok(()),
        }
    }

    /// `Lanes` for a served model whose steps can be launched before the step before them is read (`ModelStep::overlaps`: the conditions are there), where the library
    /// looks up its embedding's rows by tokens on the GPU (asked once here, of the embedding's layout); and `Gaps` where a step profile is asked for. Its blocks of experts
    /// are the ones a decode graph captures (src/dynamic/mod.rs): none reads the router's choices on the host, so an expert cache's are its layers planned on the GPU.
    fn make_lanes(&mut self) -> Result<()> {
        if StepProf::on() || super::prof::on() {
            self.gaps = Some(Gaps::new()?);
        }
        let Some(e) = self.big.mats[self.big.d.embed].packed_opt().map(|p| p.pack) else { return Ok(()) };
        // (not a model whose attention's window keeps the prompt: its masks are made of what the host holds of each row's sequence when a step is launched,
        // one step after another)
        // (nor a model served with adapters: a pass's rows' adapters are written as it begins, `lora_rows`, which a launched step's own lookup does not do)
        // (nor, unless asked for outright, beside a profile of each operation: a graph's replay writes the times of the replay before it over; nor a model with a draft model,
        // each of whose steps is a round of its own. One whose draft head follows the steps launches those ahead that the head does not wait for: `sched::Following`)
        if !crate::sched::overlap_asked()
            || (!crate::sched::overlap_forced() && (super::prof::on() || self.draft.is_some() && self.follows.is_none()))
            || self.lora.is_some()
            || exact()
            || super::keeps_prompt(&self.big.d)
            || self.big.d.blocks.is_some()
            // (nor images that are pages: a row's positions follow from its token, which the host reads before it launches the row)
            || self.vis.as_ref().is_some_and(|v| v.reads_pages())
            || !ModelStep::one_step(self)
            || !self.big.moe.iter().all(|b| !b.reads_host() && (b.resident().is_some() || b.graphable()))
            || self.big.ram.is_some()
            || self.reads_host_tables()
            || !self.kern.has_step_ids()
            || self.tok.as_ref().is_some_and(|b| b.bytes < 4 * self.chunk)
        {
            return Ok(());
        }
        let tab_words = self.paged.as_ref().map_or(0, |pg| self.seqs.len() * pg.pages.groups() * self.ctx.div_ceil(BLOCK));
        let status_words = self.lossless.as_ref().map_or(0, |lx| lx.status.len() * super::kvpages::VOID_WORDS);
        let meta = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).map_or(0, RowTabs::meta_room);
        let lanes = Lanes::new(self.chunk, self.head_room(), tab_words, meta, status_words)?;
        lanes.ids.write(0, &[0i64])?;
        // SAFETY: the embedding's pack; ids holds one id (0, a row of it), the scratch room a chunk's rows of the hidden width.
        let ok = unsafe { self.lib.rows(&e, lanes.ids.ptr, 1, self.big.slot(super::Slot::X), self.dev.stream) }.is_ok() && self.dev.sync().is_ok();
        if ok {
            self.lanes = Some(lanes);
        }
        Ok(())
    }

    /// The entries of sequence `slot`'s tables changed since they were last copied, copied to the GPU on the stream from the room of the lane the next step takes (`Lanes`): after
    /// the steps queued before it, which read the tables as they were, and before the next step's work; no wait. Without lanes: `upload_tables` (the steps before waited for).
    /// A slot's entries may be written in the lane's room twice or more before that step is launched (emptied, then filled again), with the first copy still queued. That copy may
    /// then read the later entries, or some of them, which is harmless: the later copy is queued after it and writes all of those again, and the entries only the first one has
    /// are left as it wrote them. No step reads the tables between the two: a launch moves on to the next lane, and a pass run to its end waits for the stream before it begins.
    pub(super) fn upload_tables_queued(&mut self, slot: usize) -> Result<()> {
        // (the copies out that still read the blocks taken: before the step that writes them)
        self.fence_wait()?;
        let s = self.dev.stream;
        let len = self.ctx.div_ceil(BLOCK);
        let (Some(pg), Some(lanes)) = (&mut self.paged, &mut self.lanes) else {
            return self.upload_tables(slot);
        };
        #[cfg(feature = "dev")]
        {
            pg.queued = true;
        }
        let groups = pg.pages.groups();
        let lane = &mut lanes.lane[lanes.next];
        for g in 0..groups {
            if let Some((lo, hi)) = pg.pages.take_dirty(slot, g) {
                let at = (slot * groups + g) * len;
                let host = lane.tabs.as_slice_mut::<i32>();
                for (i, &b) in pg.pages.table(slot, g)[lo..hi].iter().enumerate() {
                    host[at + lo + i] = b as i32;
                }
                // SAFETY: the table's entries lo..hi of its device buffer (len entries), from the lane's pinned room at the same entries: the steps that took it
                // before have run, and what is written there again before the next is launched is copied again (above).
                unsafe {
                    crate::dev::copy_h2d_async(
                        pg.tabs[g].ptr + ((slot * pg.tlen + lo) * 4) as u64,
                        (lane.tabs.ptr as *const i32).add(at + lo) as *const _,
                        (hi - lo) * 4,
                        s,
                    )?
                };
            }
        }
        Ok(())
    }

    /// `ModelStep::launch` on `Lanes`: the step's work queued on the stream with no wait, its inputs copied from the next lane's pinned room (positions, and the tokens' sources,
    /// which `step_ids` makes the embedding's ids of, a row's token the step before chose read from that step's head), its samples copied back into the lane, and the lane's
    /// event recorded after them. One decode row alone is its sequence's graph's step where it has one (the decode step a reply alone takes); else one pass of every row and
    /// chunk, as `pass` makes it. The sequences' places move on now, as `pass` moves them.
    /// `asks`, `draws` and `laid`: what its sampled rows ask of it (`ModelStep::draws`), the draws it makes itself (`ModelStep::draw_rows`) and what it puts on their rows before (`ModelStep::lay`).
    fn queue_step(
        &mut self,
        rows: &[Row],
        jobs: &[PrefillJob],
        asks: Vec<Option<crate::sched::Sum>>,
        draws: Vec<Option<crate::sampler::Draw>>,
        laid: Vec<Option<crate::sampler::Proc>>,
    ) -> Result<crate::sched::Launched> {
        let called = std::time::Instant::now();
        for (slot, at) in rows.iter().map(|r| (r.pages[0] as usize, r.pos)).chain(jobs.iter().map(|j| (j.pages[0] as usize, j.start))) {
            if self.seq_n(slot) != at {
                return err(format!("tokens at {at} of sequence {slot}, which holds {}", self.seq_n(slot)));
            }
        }
        let n = rows.len() + jobs.iter().map(|j| j.tokens.len()).sum::<usize>();
        let asked = rows.len() + jobs.iter().filter(|j| j.last).count();
        if n == 0 || n > self.chunk || asked > self.head_room() || jobs.iter().any(|j| j.tokens.is_empty()) {
            return err(format!("a step of {n} rows and {asked} samples, where a pass holds {} and the head {}", self.chunk, self.head_room()));
        }
        if let Some(j) = jobs.iter().find(|j| j.tokens.len() > self.one) {
            return err(format!("{} prompt rows of sequence {} in a step, where one sequence has {} at most", j.tokens.len(), j.pages[0], self.one));
        }
        let (mut pos, mut src) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut ropes: Vec<(usize, i64)> = rows.iter().map(|r| (r.pages[0] as usize, r.pos as i64)).collect();
        let mut spans = Vec::with_capacity(jobs.len());
        for j in jobs {
            spans.push((j.pages[0] as usize, ropes.len(), j.start, j.tokens.len()));
            ropes.extend((0..j.tokens.len()).map(|i| (j.pages[0] as usize, (j.start + i) as i64)));
        }
        for r in rows {
            pos.push(r.pos as i32);
            src.push(match r.after {
                Some(h) if h < self.head_room() => -1 - h as i32,
                Some(h) => return err(format!("a row after head row {h} of a head of {}", self.head_room())),
                None => r.token as i32,
            });
        }
        for j in jobs {
            pos.extend((0..j.tokens.len()).map(|i| (j.start + i) as i32));
            src.extend(j.tokens.iter().map(|&t| t as i32));
        }
        if let Some(&t) = src.iter().find(|&&t| t >= 0 && t as usize >= self.big.d.vocab) {
            return err(format!("token {t}: the vocabulary has {}", self.big.d.vocab));
        }
        if pos.iter().any(|&p| p as usize + 1 > self.ctx) {
            return err(format!("a step past the cache's {} tokens", self.ctx));
        }
        let one = rows.len() == 1 && jobs.is_empty();
        if one {
            // (its graph and its own buffers selected: no wait where it is selected already, the sequences' steps before it waited for where not)
            self.select(rows[0].pages[0] as usize)?;
        }
        let graph = one && self.one_graph().is_some() && !self.verifying.get();
        // (the pass's rows as `pass` has them: the leading rows of one token a sequence, which take one launch a layer through the rows' tables, and a step of nothing else
        // the graph of its padded rows)
        let room = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).map_or(0, |rt| rt.rows);
        let lead = if graph { 0 } else { (rows.len() + jobs.iter().take_while(|j| j.tokens.len() == 1).count()).min(room) };
        let decode = !graph && lead == rows.len() + jobs.len() && asked == lead;
        let bucket = if decode { self.rows_bucket(n) } else { None };
        if decode && n > 1 && bucket.is_none() {
            self.rows_eager.set(self.rows_eager.get() + 1);
        }
        // (a graph's padding rows: position -1, no key read or written, any token)
        let wide = bucket.unwrap_or(n);
        #[cfg(feature = "dev")]
        if decode {
            crate::stepsizes::step(n, wide);
        }
        pos.resize(wide, -1);
        src.resize(wide, 0);
        ropes.resize(wide, (0, -1));
        let (s, chunk) = (self.dev.stream, self.chunk);
        let lanes = self.lanes.as_mut().expect("lanes");
        if lanes.out >= LANES - 1 {
            return err("a step launched while two are not finished");
        }
        let k = lanes.next;
        let (ids, src_dev, ins) = (lanes.ids.ptr, lanes.src.ptr, lanes.lane[k].ins.ptr as *mut i32);
        if wide > chunk {
            return err(format!("a step of {n} rows padded to {wide}, where a pass holds {chunk}"));
        }
        // SAFETY: the lane's pinned room holds a chunk's positions, then a chunk's sources (wide <= chunk); it was last read by copies three steps ago, finished since.
        unsafe {
            std::ptr::copy_nonoverlapping(pos.as_ptr(), ins, wide);
            std::ptr::copy_nonoverlapping(src.as_ptr(), ins.add(chunk), wide);
        }
        #[cfg(feature = "dev")]
        if let Some(pg) = &mut self.paged {
            pg.queued = true;
        }
        let gap = self.gap_begin()?;
        let e = self.big.mats[self.big.d.embed].packed_opt().map(|p| p.pack).ok_or_else(|| crate::ffi::Error("the embedding is not packed".into()))?;
        let tabs = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).filter(|_| !graph).map(RowTabs::pos_at);
        let pp = tabs.unwrap_or(if graph { self.st.ptr } else { self.pos.ptr });
        // SAFETY: the engine's live buffers: pos (or st) and the ids' room hold a chunk's rows, the head's tok its rows (each source below the head's rows, checked
        // above); the copies are ordered on the stream before the work that reads them and after the steps before (whose head this step's ids read).
        unsafe {
            if tabs.is_none() {
                crate::dev::copy_h2d_async(pp, ins as *const _, 4 * wide, s)?;
            }
            crate::dev::copy_h2d_async(src_dev, ins.add(chunk) as *const _, 4 * wide, s)?;
            Dyn::mark(self, "start")?;
            self.kern.step_ids(s, src_dev, self.big.tok.ptr, ids, self.tok.as_ref().map_or(0, |b| b.ptr), wide)?;
            self.rows_by_ids(&e, ids, wide)?;
        }
        self.rope_write(&ropes)?;
        self.stage_images(&spans)?;
        let mut lasts = Vec::with_capacity(jobs.len());
        if graph {
            // SAFETY: the graph was captured on these buffers (the selected sequence's).
            unsafe { self.replay(self.graph.as_ref().expect("a graph"))? };
            self.one_replays.set(self.one_replays.get() + 1);
            let slot = rows[0].pages[0] as usize;
            self.set_seq_n(slot, rows[0].pos + 1);
        } else {
            self.places.moved_on();
            let (mut parts, mut head_rows, mut row0) = (Vec::new(), Vec::new(), 0);
            for r in rows {
                let mut part = self.part_of(r.pages[0] as usize, row0, 1, r.pos)?;
                // (what is sure of the sequence is what has landed: not this row, nor the one of the step in flight, which this one's token comes from)
                self.held_part(&mut part, (row0 < lead) as usize, r.pos - r.after.is_some() as usize)?;
                parts.push(part);
                head_rows.push(row0);
                row0 += 1;
            }
            for j in jobs {
                let mut part = self.part_of(j.pages[0] as usize, row0, j.tokens.len(), j.start)?;
                // (a prompt's tokens are its own whatever becomes of the step)
                self.held_part(&mut part, (parts.len() < lead) as usize, j.start + 1)?;
                parts.push(part);
                row0 += j.tokens.len();
                if j.last {
                    head_rows.push(row0 - 1);
                }
                lasts.push(j.last);
            }
            if let Some(rt) = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()) {
                let height = if bucket.is_some() { wide } else { lead };
                let mut slots: Vec<i32> = rows.iter().map(|r| r.pages[0]).chain(jobs.iter().map(|j| j.pages[0])).take(lead).collect();
                slots.resize(height, -1);
                let states = if rt.nst > 0 && height > 0 { state_table(&parts[..lead], height, rt.nst, rt.held) } else { Vec::new() };
                let lane = &self.lanes.as_ref().expect("lanes").lane[k];
                // SAFETY: the lane's room, last read by the copy of three steps ago; the copy is after the steps before on the stream, and before this one's work.
                unsafe { rt.write_queued(&lane.meta, &pos, &slots, &states, s)? };
            }
            if bucket.is_some() {
                head_rows = (0..wide).collect();
            }
            // (as `pass`: a pass that is no whole graph's in pieces)
            let whole = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).is_some_and(|rt| rt.graphs);
            let pieces = !whole || !decode;
            (self.parts, self.head_rows) = (parts, head_rows);
            self.lead.set(if bucket.is_some() { wide } else { lead });
            self.step_rows(decode);
            self.dec.set(if bucket.is_some() { usize::MAX } else { rows.len() });
            self.ask_few(true);
            // SAFETY: live buffers of the engine and of each sequence, the pass's rows within a chunk's (checked above), a graph's padded rows within the head's.
            let r = unsafe {
                match bucket {
                    Some(b) => self.rows_replay(b, false),
                    None if pieces => self.pieces_pass(n, (pp, pp), asked),
                    None => self.forward(&self.big, n, (pp, pp), asked),
                }
            };
            self.step_rows(false);
            self.dec.set(usize::MAX);
            self.ask_few(false);
            self.lead.set(0);
            self.parts.clear();
            self.head_rows.clear();
            r?;
            for r in rows {
                self.set_seq_n(r.pages[0] as usize, r.pos + 1);
            }
            for j in jobs {
                self.set_seq_n(j.pages[0] as usize, j.start + j.tokens.len());
            }
        }
        if jobs.is_empty() {
            // SAFETY: the step's work is queued, its rows from row 0 on, none of them moved (each is sampled, in order); the next step's is not.
            unsafe { self.keep_for_later(rows.iter().enumerate().map(|(row, r)| (r.pages[0] as usize, row, r.pos, 1)), false)? };
        }
        if graph {
            lasts.clear();
        }
        // (what the step's growths promised of the 12-bit pools: in their counts once the stream is waited for, as `kv12_room` does before it reads them)
        self.kv12_stepped();
        let head = self.head_room();
        let evs = self.prof.as_ref().map(|p| std::mem::take(&mut *p.borrow_mut())).unwrap_or_default();
        let (replays, loose) = (crate::launches::replays(), self.loose.replace(0));
        let rgraph = self.rplayed.replace(None);
        // (what the step puts on its rows itself, before it chooses their tokens)
        let laid: Vec<_> = laid.into_iter().take(asked).enumerate().filter_map(|(r, p)| Some((r, p?))).collect();
        // SAFETY: the step's head is queued and holds `asked` rows; the scheduler has rows laid in a step with none out before it, or behind the landing of that one (`choose_behind`).
        unsafe { self.lay_on(&laid, asked)? };
        // (the draws the step makes itself: each drawn row's token in the place of its largest logit's, where the next step's rows and this one's samples read it)
        let draws: Vec<crate::sampler::Draw> =
            draws.into_iter().take(asked).enumerate().filter_map(|(r, d)| d.map(|d| crate::sampler::Draw { row: r as i32, ..d })).collect();
        let lanes = self.lanes.as_mut().expect("lanes");
        let lane = &mut lanes.lane[k];
        lane.drew = draws.len();
        if !draws.is_empty() {
            lane.draws.as_slice_mut::<crate::sampler::Draw>()[..draws.len()].copy_from_slice(&draws);
            // SAFETY: the lane's pinned room, last read by a copy three steps ago, and the lanes' own, a head's draws each (`asked` rows at most, one draw a row); the
            // head's logits, val and tok hold the step's `asked` rows of the vocabulary, written by the work queued before.
            unsafe {
                crate::dev::copy_h2d_async(lanes.draws.ptr, lane.draws.ptr as *const _, DRAW_BYTES * draws.len(), s)?;
                self.kern.draw_rows(
                    s,
                    self.big.logits.at(0, asked)?,
                    self.big.d.vocab,
                    lanes.draws.ptr,
                    draws.len(),
                    (self.big.val.ptr, self.big.tok.ptr),
                    0,
                )?;
            }
        }
        // SAFETY: the head's tok and val hold `asked` rows (written by this step's head); the lane's pinned room holds `head` of each, read after its event.
        unsafe {
            crate::dev::copy_d2h_async(lane.outs.ptr, self.big.tok.ptr, 4 * asked, s)?;
            crate::dev::copy_d2h_async((lane.outs.ptr as *mut u8).add(4 * head) as *mut _, self.big.val.ptr, 4 * asked, s)?;
        }
        // (a step whose rows draw from their candidates: those queued with its work, and the sums its rows ask for (a draw's total, of the row it sees; the model's row's sum of
        // exponentials), read once its event is waited for; the top-k kernel takes the vocabulary)
        let v = self.big.d.vocab;
        let summed = |a: &Option<crate::sched::Sum>| matches!(a, Some(crate::sched::Sum::Total(_) | crate::sched::Sum::Lse));
        let drawn = asks.iter().any(Option::is_some) && !self.host_sampling && v.is_multiple_of(8) && v >= crate::kern::TOPK;
        if drawn {
            self.queue_cands(asked)?;
            if asks.iter().any(summed) && self.sums.as_ref().is_none_or(|b| b.bytes < 8 * head) {
                self.sums = Some(Buf::zeroed(8 * head)?);
            }
            let out = self.sums.as_ref().map_or(0, |b| b.ptr);
            for (r, a) in asks.iter().enumerate().take(asked) {
                self.queue_sum(r, *a, out + (8 * r) as u64)?;
            }
        }
        let lanes = self.lanes.as_mut().expect("lanes");
        let lane = &mut lanes.lane[k];
        if drawn && asks.iter().any(summed) {
            if let Some(b) = &self.sums {
                // SAFETY: the sums' room holds `asked` f64 (the head's rows); the lane's pinned room `head` of them, read after its event.
                unsafe { crate::dev::copy_d2h_async(lane.sums.ptr, b.ptr, 8 * asked, s)? };
            }
        }
        lane.asks = if drawn { asks } else { Vec::new() };
        if let Some(lx) = &self.lossless {
            // (the 12-bit pages' status after the step: its void ring, read when it lands, not as the next step writes it)
            for (g, b) in lx.status.iter().enumerate() {
                let w = super::kvpages::VOID_WORDS;
                // SAFETY: the group's status holds at least VOID_WORDS words; the lane's pinned room VOID_WORDS a group, read after its event.
                unsafe { crate::dev::copy_d2h_async((lane.status.ptr as *mut u32).add(g * w) as *mut _, b.ptr, 4 * w, s)? };
            }
        }
        if let (Some(g), Some(k)) = (&self.gaps, gap) {
            g.end(k, s)?;
        }
        lane.done.record(s)?;
        lane.drawn = drawn;
        (lane.procd, lane.raw_rows) = if drawn { (self.cands.procd.clone(), self.cands.raw_rows) } else { (Vec::new(), 0) };
        (lane.rows, lane.lasts, lane.prompt, lane.graph, lane.evs) = (rows.len(), lasts, n - rows.len(), graph, evs);
        lane.rgraph = rgraph;
        (lane.replays, lane.loose) = (replays, loose);
        lane.queue_ms = called.elapsed().as_secs_f64() * 1e3;
        lanes.gap[k] = gap;
        lanes.next = (k + 1) % LANES;
        lanes.out += 1;
        lanes.stale = true;
        Ok(crate::sched::Launched { done: None, tag: k })
    }

    /// What is put on head rows of the last pass itself (`procs`: a head row, and what), queued after its head: the rows' largest logits and their tokens are then those of the changed rows. A grammar's
    /// mask is waited for, which a worker makes beside the step.
    ///
    /// # Safety
    /// The pass's head is queued on the engine's stream and holds `rows` rows; the stream has run what this queued last.
    pub(super) unsafe fn lay_on(&mut self, procs: &[(usize, crate::sampler::Proc)], rows: usize) -> Result<()> {
        if procs.is_empty() {
            return Ok(());
        }
        let v = self.big.d.vocab;
        let resolved: Vec<(usize, crate::sampler::Resolved)> = procs.iter().map(|(r, p)| (*r, p.resolve(v))).collect();
        let of: Vec<(usize, &crate::sampler::Resolved)> = resolved.iter().map(|(r, x)| (*r, x)).collect();
        let (logits, best) = (self.big.logits.at(0, rows)?, (self.big.val.ptr, self.big.tok.ptr));
        self.laid.get_or_insert_with(|| crate::kern::LaidRows::new(v)).queue(&self.kern, &self.dev, &of, logits, best)
    }

    /// `ModelStep::choose`: the tokens of `rows` of the step in lane `k`, the last one launched, chosen behind its work. The step after it is not launched yet, so its head's rows are still this one's; what
    /// it copied to the host is copied again with those tokens, and its event is behind that.
    fn choose_behind(&mut self, k: usize, rows: Vec<crate::sched::Choice>) -> Result<()> {
        let (s, v, head) = (self.dev.stream, self.big.d.vocab, self.head_room());
        let last = |l: &Lanes| l.out > 0 && k < LANES && (k + 1) % LANES == l.next;
        let Some(lane) = self.lanes.as_ref().filter(|l| last(l)).map(|l| &l.lane[k]) else {
            return err("tokens to choose in a step that is not the last one launched");
        };
        let (asked, drew) = (lane.rows + lane.lasts.iter().filter(|&&l| l).count(), lane.drew);
        if drew + rows.len() > head || rows.iter().any(|c| c.row >= asked) {
            return err(format!("{} more tokens to choose in a step of {asked} samples, {drew} of them drawn", rows.len()));
        }
        let (mut laid, mut draws) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        for c in rows {
            laid.extend(c.proc.map(|p| (c.row, p)));
            draws.extend(c.draw.map(|d| crate::sampler::Draw { row: c.row as i32, ..d }));
        }
        // SAFETY: the step's work is queued, its head's `asked` rows, val and tok its own until the next step is; the step before it was waited for, and with it what that one laid. The lane's draws hold a
        // head's rows, those from `drew` on read by no copy of this step's yet, and so do the lanes' own; the lane's other room is written by copies in the stream's order and read behind its event.
        unsafe {
            self.lay_on(&laid, asked)?;
            let logits = self.big.logits.at(0, asked)?;
            let lanes = self.lanes.as_mut().expect("lanes");
            let lane = &mut lanes.lane[k];
            if !draws.is_empty() {
                lane.draws.as_slice_mut::<crate::sampler::Draw>()[drew..drew + draws.len()].copy_from_slice(&draws);
                let (host, at) = ((lane.draws.ptr as *const u8).add(DRAW_BYTES * drew), lanes.draws.ptr + (DRAW_BYTES * drew) as u64);
                crate::dev::copy_h2d_async(at, host as *const _, DRAW_BYTES * draws.len(), s)?;
                self.kern.draw_rows(s, logits, v, at, draws.len(), (self.big.val.ptr, self.big.tok.ptr), 0)?;
            }
            lane.drew = drew + draws.len();
            crate::dev::copy_d2h_async(lane.outs.ptr, self.big.tok.ptr, 4 * asked, s)?;
            crate::dev::copy_d2h_async((lane.outs.ptr as *mut u8).add(4 * head) as *mut _, self.big.val.ptr, 4 * asked, s)?;
            lane.done.record(s)
        }
    }

    /// `ModelStep::finish` of a step `queue_step` launched in lane `k`: its event waited for (the step's own work, not what was queued after it), its samples read from the
    /// lane: the decode rows', then each chunk's that ends its prompt. Its head rows' logits are the scheduler's to read (`top`, `logits`) only where no later step is out.
    fn land_step(&mut self, k: usize) -> Result<crate::sched::Samples> {
        let called = std::time::Instant::now();
        let head = self.head_room();
        let lanes = self.lanes.as_mut().ok_or_else(|| crate::ffi::Error("a launched step's samples on an engine with no lanes".into()))?;
        lanes.lane[k].done.wait_host()?;
        lanes.out = lanes.out.saturating_sub(1);
        lanes.stale = lanes.out > 0;
        let later = lanes.out > 0;
        let gap = lanes.gap[k];
        let lane = &mut lanes.lane[k];
        let asked = lane.rows + lane.lasts.iter().filter(|&&l| l).count();
        // SAFETY: the lane's pinned room, which the step's copies (done: its event) wrote `asked` tokens and logits of.
        let (tok, val) = unsafe {
            (
                std::slice::from_raw_parts(lane.outs.ptr as *const i32, asked).to_vec(),
                std::slice::from_raw_parts((lane.outs.ptr as *const u8).add(4 * head) as *const f32, asked).to_vec(),
            )
        };
        let mut it = tok.into_iter().zip(val).map(|(t, v)| Sample { token: t as u32, logit: v, logprob: None });
        let decoded: Vec<Sample> = it.by_ref().take(lane.rows).collect();
        let prompted: Vec<Option<Sample>> = lane.lasts.iter().map(|&l| if l { it.next() } else { None }).collect();
        let (rows, prompt, graph, queue_ms) = (lane.rows, lane.prompt, lane.graph, lane.queue_ms);
        let evs = std::mem::take(&mut lane.evs);
        let (replays, loose, rgraph) = (lane.replays, lane.loose, lane.rgraph.take());
        if graph && !later {
            self.replayed.set(false);
        }
        let drawn = lane.drawn;
        // SAFETY: the lane's pinned sums, written by the step's copies (its event waited for) for the rows that asked.
        let sums: Vec<Option<(crate::sched::Sum, u64)>> = lane
            .asks
            .iter()
            .enumerate()
            .map(|(r, a)| a.filter(|a| *a != crate::sched::Sum::None).map(|a| (a, unsafe { *(lane.sums.ptr as *const u64).add(r) })))
            .collect();
        // (the step's own status for the lost blocks the scheduler asks for next, `kv12_lost`)
        self.status_from = Some(lane.status.ptr as *const u32);
        self.cands.fresh(asked);
        // (made with the step where it draws: its event covers their copy, and the rows' own candidates kept where the draws' rows made theirs)
        self.cands.made = drawn;
        self.cands.sums = sums;
        (self.cands.procd, self.cands.raw_rows) = (std::mem::take(&mut lane.procd), lane.raw_rows);
        // (the expert cache's end of a step reads the GPU's counters and writes the plan's next settings: never while a later step is queued, whose calls read them; owed until
        // a step lands with none after it, which `quiet` asks for every QUIET_EVERY steps)
        if later {
            self.owed += 1;
        } else {
            self.end_expert_step()?;
            self.owed = 0;
        }
        // (GLYD_PROF=1: the pass's operations, by its own events; a graph's replay only where no later replay has recorded its events again)
        if super::prof::on() && self.prof.is_some() {
            let marks: &[super::prof::Mark] = match (graph, rgraph) {
                (true, _) if !later => &self.gmarks,
                (false, Some(i)) if !later => &self.rgraphs[i].marks,
                (false, None) => &evs,
                _ => &[],
            };
            let graph = graph || rgraph.is_some();
            let mut stages = super::prof::Stages::of(&marks.iter().collect::<Vec<_>>(), replays, crate::dev::Ev::ms_to)?;
            let gpu = stages.gpu();
            if !stages.spans.is_empty() {
                if graph {
                    stages = stages.of_graph(evs.first().map_or(0, |m| m.launches), loose);
                }
                super::prof::pass(rows, prompt, &stages, graph, (!graph).then_some(queue_ms), self.dcalls.get(), 0);
            }
            super::prof::launched(rows, prompt, queue_ms + called.elapsed().as_secs_f64() * 1e3, gpu);
        }
        self.spare.borrow_mut().extend(evs.into_iter().map(|m| m.ev));
        let at = called - std::time::Duration::from_secs_f64(queue_ms / 1e3);
        let p = StepProf::on().then_some(StepProf { at });
        self.step_times_of(p, rows, prompt, Some(queue_ms + called.elapsed().as_secs_f64() * 1e3), gap);
        Ok((decoded, prompted))
    }

    /// Head row `row`'s candidates of the last step (`Cands`): None where the step wrote no such row, the vocabulary is not one the top-k kernel takes, or
    /// GLYD_ENGINE_HOST_SAMPLING=1 asks for the row on the host.
    fn row_top(&mut self, row: usize) -> Result<Option<Vec<(u32, f32)>>> {
        use crate::kern::TOPK;
        let v = self.big.d.vocab;
        if self.host_sampling || row >= self.cands.rows || !v.is_multiple_of(8) || v < TOPK {
            return Ok(None);
        }
        if !self.cands.made {
            self.queue_cands(self.cands.rows)?;
            self.dev.sync()?;
            self.cands.made = true;
        }
        let (_, _, host, cap) = self.cands.bufs.as_ref().expect("made with the candidates");
        // SAFETY: the pinned bytes were copied (the stream synchronized since, or the step's event waited for), TOPK for each row below `rows`.
        Ok(Some(unsafe { crate::kern::read_candidates(host.ptr as *const u8, 0, 4 * TOPK * cap, row) }))
    }

    /// The candidates of the last pass's first `n` head rows (`Cands`) queued on the stream: one top-k launch for all of them and their copy to the host's pinned room, read
    /// once the stream has run them (a sync, or the event of a launched step recorded after them).
    fn queue_cands(&mut self, n: usize) -> Result<()> {
        use crate::kern::TOPK;
        let v = self.big.d.vocab;
        self.cands_room(self.head_room().max(n))?;
        let (tok, val, host, cap) = self.cands.bufs.as_ref().map(|b| (b.0.ptr, b.1.ptr, b.2.ptr as *mut u8, b.3)).expect("made above");
        let s = self.dev.stream;
        // (what the step's sampled rows' draws put on their rows, given before it: the rows they see made on the GPU, each its grammar's mask waited for (made beside the step),
        // and their candidates made of those over the model's rows')
        let procs = std::mem::take(&mut self.row_procs);
        let resolved: Vec<(usize, crate::sampler::Resolved)> =
            procs.into_iter().take(n).enumerate().filter_map(|(r, p)| p.map(|p| (r, p.resolve(v)))).collect();
        self.cands.procd = vec![false; n];
        if !resolved.is_empty() && self.cands.raw.as_ref().is_none_or(|r| r.bytes < 8 * TOPK * cap) {
            self.cands.raw = Some(crate::dev::Pinned::new(8 * TOPK * cap)?);
        }
        // SAFETY: the pass's head rows of v logits each (n of them, within the head's room); TOPK of each to the buffers made for `cap` rows; the pinned rooms hold the
        // tokens, then from 4 TOPK cap on the logits, read after the stream has run the copies; the rows' staging was read by a copy the stream has run, and the rows it made
        // read by work it has run (a step's candidates are made once its step before landed).
        unsafe {
            self.kern.topk_rows(s, self.big.logits.at(0, n)?, v as i32, n as u32, tok, val)?;
            if !resolved.is_empty() {
                // (the rows' own candidates copied first, then those of the rows the draws see made over them; where the room for those cannot be had, the rows' own stay, and
                // the draws read the rows)
                let raw = self.cands.raw.as_ref().expect("made above").ptr as *mut u8;
                crate::dev::copy_d2h_async(raw as *mut _, tok, 4 * TOPK * n, s)?;
                crate::dev::copy_d2h_async(raw.add(4 * TOPK * cap) as *mut _, val, 4 * TOPK * n, s)?;
                self.cands.raw_rows = n;
                let g = self.procg.get_or_insert_with(|| crate::kern::ProcGpu::new(v));
                let rows: Vec<(usize, &crate::sampler::Resolved)> = resolved.iter().map(|(r, x)| (*r, x)).collect();
                match g.queue(&self.kern, &self.dev, &rows, self.big.logits.at(0, n)?, tok, val) {
                    Ok(()) => resolved.iter().for_each(|(r, _)| self.cands.procd[*r] = true),
                    Err(e) => {
                        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!("glyd: the rows the draws see could not be made on the GPU ({e}): those draws read the rows");
                        }
                    }
                }
            }
            crate::dev::copy_d2h_async(host as *mut _, tok, 4 * TOPK * n, s)?;
            crate::dev::copy_d2h_async(host.add(4 * TOPK * cap) as *mut _, val, 4 * TOPK * n, s)?;
        }
        Ok(())
    }

    /// The device address of head row `row`'s row for its draw's totals, bins and tokens, of that row's largest (f32), that row being the one the draw sees where
    /// the step's candidates were made of it (`ProcGpu`; its largest its first candidate), else the model's (the head's own largest). None where the row the draw sees is gone.
    fn sum_row(&self, row: usize) -> Option<(u64, u64)> {
        if self.cands.procd(row) {
            let w = self.procg.as_ref()?.row_of(row)?;
            let val = self.cands.bufs.as_ref()?.1.ptr;
            return Some((w, val + (4 * crate::kern::TOPK * row) as u64));
        }
        Some((self.big.logits.at(row, 1).ok()?, self.big.val.ptr + (4 * row) as u64))
    }

    /// Head row `row`'s sum `a` queued at `out` (8 bytes): a draw's total of the row it sees (`Kern::draw_total`), or the model's row's sum of exponentials at temperature 1 (f64).
    fn queue_sum(&self, row: usize, a: Option<crate::sched::Sum>, out: u64) -> Result<()> {
        use crate::sched::Sum;
        let (v, s) = (self.big.d.vocab, self.dev.stream);
        match a {
            Some(Sum::Total(t)) => {
                let Some((w, maxv)) = self.sum_row(row) else { return Ok(()) };
                // SAFETY: head row `row`'s row (its v floats) and its largest (f32); one u64 at `out`.
                unsafe { self.kern.draw_total(s, w, v, 1, maxv, t, out) }
            }
            // SAFETY: the model's head row `row` (v logits) and its largest (the head's); one f64 at `out`.
            Some(Sum::Lse) => unsafe { self.kern.exp_sum_rows(s, self.big.logits.at(row, 1)?, v as i32, 1, self.big.val.ptr + (4 * row) as u64, 1.0, out) },
            _ => Ok(()),
        }
    }

    /// Whether head row `row` of the last step may be queried on the GPU (`row_total`, `row_bins`, `row_tokens`): a row the step wrote, its candidates made, no later step over it.
    fn row_queryable(&mut self, row: usize) -> bool {
        !self.lanes.as_ref().is_some_and(|l| l.stale) && ModelStep::top(self, row).is_some()
    }

    /// The candidates' room for `cap` rows (their tokens and logits on the GPU, and the host's pinned room they are copied to), made where it holds fewer.
    fn cands_room(&mut self, cap: usize) -> Result<()> {
        use crate::kern::TOPK;
        if self.cands.bufs.as_ref().is_none_or(|b| b.3 < cap) {
            self.cands.bufs = Some((Buf::new(4 * TOPK * cap)?, Buf::new(4 * TOPK * cap)?, crate::dev::Pinned::new(8 * TOPK * cap)?, cap));
        }
        Ok(())
    }

    /// The rooms a step's draws, sums and queries take, made as the step is made ready to serve and not at the first request that asks for them: GPU memory another
    /// program takes after the load cannot fail them then (#247).
    fn reserve_draw_rooms(&mut self) -> Result<()> {
        let (v, head) = (self.big.d.vocab, self.head_room());
        if !self.host_sampling && v.is_multiple_of(8) && v >= crate::kern::TOPK {
            self.cands_room(head)?;
            if self.sums.as_ref().is_none_or(|b| b.bytes < 8 * head) {
                self.sums = Some(Buf::zeroed(8 * head)?);
            }
            // (a row a sequence, and beside a draft head the rows of the guesses, which a grammar's masks are put on too)
            let users = self.seqs.len().min(head);
            let rows = if self.follows.is_some() { ModelStep::draft_rows(self, users, false).clamp(users, head) } else { users };
            self.laid.get_or_insert_with(|| crate::kern::LaidRows::new(v)).reserve(rows)?;
        }
        self.query_room()?;
        self.score_room()
    }

    /// A small device room for a query's answer (`DRAW_BINS_BYTES`, or a count and SELECT_CAP + 1 tokens and logits), made once.
    fn query_room(&mut self) -> Result<u64> {
        let need = crate::kern::DRAW_BINS_BYTES.max(4 + 8 * (crate::sampler::SELECT_CAP + 1));
        if self.qroom.as_ref().is_none_or(|b| b.bytes < need) {
            self.qroom = Some(Buf::new(need)?);
        }
        Ok(self.qroom.as_ref().expect("made above").ptr)
    }

    /// `ModelStep::total`: the step's (`draws`) where it made this one, else made now (`Kern::draw_total`) and read back (8 bytes).
    fn row_total(&mut self, row: usize, temperature: f32) -> Result<Option<u64>> {
        if !self.row_queryable(row) {
            return Ok(None);
        }
        if let Some(&Some((crate::sched::Sum::Total(t), w))) = self.cands.sums.get(row) {
            if t == temperature {
                return Ok(Some(w));
            }
        }
        let Some((w, maxv)) = self.sum_row(row) else { return Ok(None) };
        let out = self.query_room()?;
        // SAFETY: as `queue_sum`; one u64 at `out`, read after the synchronize.
        unsafe { self.kern.draw_total(self.dev.stream, w, self.big.d.vocab, 1, maxv, temperature, out)? };
        self.dev.sync()?;
        let mut t = [0u64; 1];
        // SAFETY: device memory this engine made and the stream wrote (synchronized above), of the size read.
        unsafe { crate::dev::read_dev(out, &mut t)? };
        Ok(Some(t[0]))
    }

    /// `ModelStep::bins`: a query of head row `row`'s row its draw sees, on the GPU (`Kern::draw_bins`), read back (7 KB, not the row).
    fn row_bins(&mut self, row: usize, q: &crate::sampler::Query) -> Result<Option<crate::sampler::Bins>> {
        if !self.row_queryable(row) {
            return Ok(None);
        }
        let Some((w, _)) = self.sum_row(row) else { return Ok(None) };
        let out = self.query_room()?;
        // SAFETY: the row (its v floats); DRAW_BINS_BYTES at `out`, read after the synchronize.
        unsafe { self.kern.draw_bins(self.dev.stream, w, self.big.d.vocab, q, out)? };
        self.dev.sync()?;
        let mut words = vec![0u32; crate::kern::DRAW_BINS_BYTES / 4];
        // SAFETY: device memory this engine made and the stream wrote (synchronized above), of the size read.
        unsafe { crate::dev::read_dev(out, &mut words)? };
        Ok(Some(crate::kern::bins_of_words(&words)))
    }

    /// `ModelStep::tokens`: a query's tokens of head row `row`'s row its draw sees (`Kern::draw_tokens`), where they are `cap` or fewer (and SELECT_CAP + 1 or fewer).
    fn row_tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Result<Option<Vec<(u32, f32)>>> {
        let cap = cap.min(crate::sampler::SELECT_CAP + 1);
        if !self.row_queryable(row) {
            return Ok(None);
        }
        let Some((w, _)) = self.sum_row(row) else { return Ok(None) };
        let out = self.query_room()?;
        let (n, tok, val) = (out, out + 4, out + 4 + 4 * cap as u64);
        // SAFETY: the row; a count, `cap` tokens and logits at `out` (its room holds them), read after the synchronize.
        unsafe { self.kern.draw_tokens(self.dev.stream, w, self.big.d.vocab, q, cap, n, tok, val)? };
        self.dev.sync()?;
        let mut k = [0u32; 1];
        // SAFETY: device memory this engine made and the stream wrote (synchronized above), of the size read.
        unsafe { crate::dev::read_dev(n, &mut k)? };
        let k = k[0] as usize;
        if k > cap {
            return Ok(None);
        }
        let (mut t, mut x) = (vec![0i32; k], vec![0f32; k]);
        // SAFETY: device memory this engine made and the stream wrote (synchronized above), of the size read.
        unsafe { crate::dev::read_dev(tok, &mut t)? };
        // SAFETY: device memory this engine made and the stream wrote (synchronized above), of the size read.
        unsafe { crate::dev::read_dev(val, &mut x)? };
        Ok(Some(t.into_iter().map(|t| t as u32).zip(x).collect()))
    }

    /// `ModelStep::remake`: head row `row`'s candidates made again, of the model's row or of the row with `res` put on it (`ProcGpu`), as a step's are (a drafted row's, checked
    /// after the rows before it); the model's own kept for its log-probabilities. False where they cannot be made.
    fn remake_row(&mut self, row: usize, res: Option<&crate::sampler::Resolved>) -> Result<bool> {
        use crate::kern::TOPK;
        let v = self.big.d.vocab;
        if !self.row_queryable(row) {
            return Ok(false);
        }
        let (tok, val, host, cap) = self.cands.bufs.as_ref().map(|b| (b.0.ptr, b.1.ptr, b.2.ptr as *mut u8, b.3)).expect("made with the candidates");
        if self.cands.raw.as_ref().is_none_or(|r| r.bytes < 8 * TOPK * cap) {
            self.cands.raw = Some(crate::dev::Pinned::new(8 * TOPK * cap)?);
        }
        let raw = self.cands.raw.as_ref().expect("made above").ptr as *mut u8;
        let (s, at) = (self.dev.stream, 4 * TOPK * row);
        // SAFETY: head row `row` (v logits) and its TOPK candidates' room; the pinned rooms' row `row`, read after the synchronize; no work queued reads W.
        unsafe {
            self.kern.topk_rows(s, self.big.logits.at(row, 1)?, v as i32, 1, tok + at as u64, val + at as u64)?;
            crate::dev::copy_d2h_async(raw.add(at) as *mut _, tok + at as u64, 4 * TOPK, s)?;
            crate::dev::copy_d2h_async(raw.add(4 * TOPK * cap + at) as *mut _, val + at as u64, 4 * TOPK, s)?;
            let procd = match res {
                Some(r) => self
                    .procg
                    .get_or_insert_with(|| crate::kern::ProcGpu::new(v))
                    .queue(&self.kern, &self.dev, &[(row, r)], self.big.logits.at(0, row + 1)?, tok, val)
                    .is_ok(),
                None => false,
            };
            crate::dev::copy_d2h_async(host.add(at) as *mut _, tok + at as u64, 4 * TOPK, s)?;
            crate::dev::copy_d2h_async(host.add(4 * TOPK * cap + at) as *mut _, val + at as u64, 4 * TOPK, s)?;
            self.dev.sync()?;
            // (W holds this row alone now: no other row's candidates are of a row the draw sees)
            self.cands.procd = vec![false; self.cands.rows];
            self.cands.procd[row] = procd;
            self.cands.raw_rows = self.cands.raw_rows.max(row + 1);
            if let Some(x) = self.cands.sums.get_mut(row) {
                *x = None;
            }
            Ok(procd || res.is_none())
        }
    }

    /// `ModelStep::mass`: the model's head row `row`'s sum of exp((logit - largest) / temperature) on the GPU, about its largest (the head's), read back (8 bytes, not the row).
    fn row_mass(&mut self, row: usize, temperature: f32) -> Result<Option<f64>> {
        let v = self.big.d.vocab;
        if self.host_sampling || row >= self.cands.rows || !v.is_multiple_of(8) || self.lanes.as_ref().is_some_and(|l| l.stale) {
            return Ok(None);
        }
        let out = self.query_room()?;
        let (w, maxv) = (self.big.logits.at(row, 1)?, self.big.val.ptr + (4 * row) as u64);
        // SAFETY: the step's head row `row` (v logits) and its largest (f32); one f64 out; read after the synchronize.
        unsafe { self.kern.exp_sum_rows(self.dev.stream, w, v as i32, 1, maxv, temperature, out)? };
        self.dev.sync()?;
        let mut m = [0f64; 1];
        // SAFETY: device memory this engine made and the stream wrote (synchronized above), of the size read.
        unsafe { crate::dev::read_dev(out, &mut m)? };
        Ok(Some(m[0]))
    }

    /// `ModelStep::round` with prompt chunks beside the rows.
    fn round_rows(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<(Vec<Sample>, Vec<Option<Sample>>)> {
        if rows.is_empty() {
            return Ok((Vec::new(), ModelStep::prefill_many(self, jobs)?));
        }
        for (slot, at) in rows.iter().map(|r| (r.pages[0] as usize, r.pos)).chain(jobs.iter().map(|j| (j.pages[0] as usize, j.start))) {
            if self.seq_n(slot) != at {
                return err(format!("tokens at {at} of sequence {slot}, which holds {}", self.seq_n(slot)));
            }
        }
        let ones = heads_of(rows);
        let parts: Vec<(usize, &[u32], bool)> =
            ones.iter().map(|(s, t)| (*s, &t[..], true)).chain(jobs.iter().map(|j| (j.pages[0] as usize, j.tokens, j.last))).collect();
        let mut out = self.pass(&parts, ones.len())?.into_iter();
        let decoded: Vec<Sample> = out.by_ref().take(ones.len()).map(|s| s.expect("every row samples")).collect();
        Ok((decoded, out.collect()))
    }
    /// The head's first `n` rows (each one's logits, token and largest logit: `logits_pass`'s) moved to rows `at` .. `at` + n, `at` at least n (a pass of fewer rows run before
    /// the rows below it: `decode_rows`). Every sum, candidate and log-probability of a row is then of its own (a row's largest left behind gave rows past the first another
    /// row's largest: their served log-probabilities were not their own).
    pub(super) fn move_head_rows(&self, at: usize, n: usize) -> Result<()> {
        let (from, to) = (self.big.logits.at(0, n)?, self.big.logits.at(at, n)?);
        // SAFETY: the head's logits, tokens and largest hold head_room rows, at + n of them at most (the step's rows); the rows moved do not reach their place.
        unsafe {
            copy_d2d_async(to, from, StepRoom::logits(self.big.d.vocab, n), self.dev.stream)?;
            copy_d2d_async(self.big.tok.ptr + (4 * at) as u64, self.big.tok.ptr, 4 * n, self.dev.stream)?;
            copy_d2d_async(self.big.val.ptr + (4 * at) as u64, self.big.val.ptr, 4 * n, self.dev.stream)?;
        }
        Ok(())
    }

    /// `ModelStep::decode`.
    fn decode_rows(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
        for r in rows {
            let slot = r.pages[0] as usize;
            if self.seq_n(slot) != r.pos {
                return err(format!("a token at {} of sequence {slot}, which holds {}", r.pos, self.seq_n(slot)));
            }
        }
        let jobs = heads_of(rows);
        let n = jobs.len();
        if n > self.head_room() {
            return err(format!("a step of {n} rows, where the head holds {}", self.head_room()));
        }
        if n > rows.len() && ModelStep::rides(self).is_none() && self.follows.is_none() {
            return err("rows with drafts, on a step whose rows carry none");
        }
        if self.held.on() && n - rows.len() > self.held.guesses() {
            return err(format!("a step with {} guessed tokens, on sequences that hold the rows of {}", n - rows.len(), self.held.guesses()));
        }
        if n == 1 || self.rows_apart().is_some() {
            // (one sequence's step as a reply alone takes it, its graph where it has one, on the blocks the scheduler's growth took; several one after another, the last
            // first, each one's head row (logits, token, largest) moved to its place in the head's rows before the next step writes its own over the first)
            let mut out = vec![None; rows.len()];
            for (j, r) in rows.iter().enumerate().rev() {
                self.select(r.pages[0] as usize)?;
                if let Some(f) = &self.follows {
                    f.waited(1);
                }
                out[j] = Some(self.step_with(r.token, false)?);
                if n == 1 && !self.row_draws.is_empty() && self.queue_draws(1)? {
                    out[j] = Some(self.read_sample()?);
                }
                self.behind_read(false, std::iter::empty(), 0)?;
                self.pass_ran(vec![(r.pages[0] as usize, 0, r.pos, 1)], false)?;
                if j > 0 {
                    self.move_head_rows(j, 1)?;
                }
            }
            return Ok(out.into_iter().map(|s| s.expect("every row stepped")).collect());
        }
        let jobs: Vec<(usize, &[u32], bool)> = jobs.iter().map(|(s, t)| (*s, &t[..], true)).collect();
        let most = self.exact_rows_most();
        if !self.prompts_together() && rows.len() > most {
            if n > rows.len() && self.held.on() {
                return err("rows with drafts, in passes that part a sequence's rows, on sequences that hold rows beside their states");
            }
            // (GLYD_ENGINE_BATCH_PREFILL=0, where every reply is to be the reply alone bit for bit: passes of at most `exact_rows_most` rows, the last first, each one's logits rows moved to
            // their place in the head's rows before the next writes its own over the first)
            let mut out = vec![None; rows.len()];
            for (g, part) in jobs.chunks(most).enumerate().collect::<Vec<_>>().into_iter().rev() {
                let at = g * most;
                for (j, s) in self.pass(part, part.len())?.into_iter().enumerate() {
                    out[at + j] = s;
                }
                if at > 0 {
                    self.move_head_rows(at, part.len())?;
                }
            }
            return Ok(out.into_iter().map(|s| s.expect("every row samples")).collect());
        }
        Ok(self.pass(&jobs, jobs.len())?.into_iter().map(|s| s.expect("every row samples")).collect())
    }
}

/// The rows of a step's head that `rows` take, each its sequence's slot and its token: a row's drafts after its own.
fn heads_of(rows: &[Row]) -> Vec<(usize, [u32; 1])> {
    rows.iter().flat_map(|r| r.tokens().map(|t| (r.pages[0] as usize, [t]))).collect()
}

impl ModelStep for Dyn {
    /// The batched way of exact replies (`ExactWay::Batched`): the scheduler keeps and names prompts alone. Held one a pass, nothing is kept (`keeps`).
    fn exact(&self) -> bool {
        self.exact_rows()
    }
    /// With exact replies (either way), and with prompts one a pass (GLYD_ENGINE_BATCH_PREFILL=0, `batch_prefill`), where every reply is the reply alone too: a sequence
    /// sent back and run again reads what it wrote a step each, its keys and values (and a recurrent layer's states) as its decode steps first made them.
    /// Read in its prompt pass they are summed by the prompt's kernels, whose last bits differ, every token after differs in its last bits, and the reply
    /// parts from the reply alone where two tokens are near level (#1075: random models of the Qwen3.5 layout with experts, Kimi-K3, GLM-5.3-Flash and Muse
    /// Spark parted at the first token after the send-back or some tokens later).
    fn replays(&self) -> bool {
        exact() || !batch_prefill()
    }
    /// The context, or where the pools hold less for one sequence alone, that: a reply that reaches it ends there (its length), and a sequence alone always fits, so one sent back for room
    /// always runs again (an admitted request never fails for the memory).
    fn window(&self) -> usize {
        match self.paged.as_ref().and_then(|p| p.pages.capacity()) {
            Some(c) => self.ctx.min(c),
            None => self.ctx,
        }
    }
    fn chunk(&self) -> usize {
        // (where prompts do not share a pass by its cost, a pass is one sequence's chunk, whatever room it has)
        if self.pass_fixed() > 0 {
            self.chunk
        } else {
            self.one
        }
    }
    fn part(&self) -> usize {
        self.one
    }
    fn pages(&self) -> usize {
        0
    }
    fn slots(&self) -> Option<usize> {
        Some(self.seqs.len())
    }
    fn eos(&self) -> Vec<i64> {
        self.big.d.eos.clone()
    }
    fn blocks(&self) -> Option<crate::runtime::kinds::BlockSteps> {
        self.blocks_of()
    }
    fn block_pass(&mut self, slot: i32, start: usize, tokens: &[u32], read: crate::denoise::Read) -> Result<crate::denoise::Rows> {
        self.pass_blocks(slot as usize, start, tokens, read)
    }
    fn block_keep(&mut self, slot: i32, start: usize, n: usize) -> Result<()> {
        self.keep_blocks(slot as usize, start, n)
    }
    fn prompt_len(&mut self, slot: i32, n: usize) -> Result<()> {
        // (what an attention whose window keeps the prompt masks a row's keys by, `Dyn::prompt_is`: a sequence run again from its tokens, or copied back
        // from the host, is told again, its prompt's length and not what it wrote)
        match usize::try_from(slot) {
            Ok(slot) => {
                self.prompt_is(slot, Some(n));
                // (and the window a next turn goes on from is kept: the one behind the prompt's end, `Pages::prompt_ends`)
                let (every, chunk) = (self.snap_every().max(BLOCK), self.one);
                if let Some(pg) = self.paged.as_mut() {
                    pg.pages.prompt_ends(slot, n, every, chunk);
                }
            }
            Err(_) if super::keeps_prompt(&self.big.d) => {
                return err(format!(
                    "{}: a sequence in no slot, whose prompt's length its passes are not told",
                    crate::runtime::kinds::Attn::PROMPT_KEPT_NOT_RUN
                ))
            }
            Err(_) => {}
        }
        Ok(())
    }
    fn images(&mut self, slot: i32, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        match self.vis.as_mut() {
            Some(v) => v.set(slot as usize, prompt, images),
            None if images.is_empty() => Ok(()),
            None => err("this model reads no images (its description has no vision tower)"),
        }
    }
    fn shown(&mut self, prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<Vec<crate::kv::Shown>> {
        self.vis.as_ref().map_or(Ok(Vec::new()), |v| v.places().shown(prompt, images))
    }
    /// The part of its reply the sequence holds, read by the images that are pages (`Images::told`).
    fn replied(&mut self, slot: i32, at: usize, tokens: &[u32]) -> Result<()> {
        usize::try_from(slot).map_or(Ok(()), |slot| self.pages_told(slot, at, tokens))
    }
    /// The slot's rows run with adapter `k` from now on (src/dynamic/adapters.rs: every pass writes its rows' adapters as it begins).
    fn adapter(&mut self, slot: i32, k: u32) -> Result<()> {
        let dev = &self.dev;
        match (self.lora.as_mut(), usize::try_from(slot)) {
            // (an adapter in no GPU slot is copied into one: the GPU idle first, a pass before may read that slot)
            (Some(lo), Ok(t)) => lo.set_slot(t, k, &|| dev.sync()),
            (_, _) if k == 0 => Ok(()),
            (Some(_), Err(_)) => err("an adapter for a sequence in no slot"),
            (None, _) => Err(crate::ffi::Error::of(
                crate::ffi::Kind::Request,
                "this model serves no LoRA adapters (glyd serve MODEL --lora NAME=PATH serves one)".to_string(),
            )),
        }
    }
    /// The adapters' slots on the GPU (`lora::Pool`): a pass runs rows of at most that many adapters.
    fn adapter_slots(&self) -> Option<usize> {
        self.lora.as_ref().map(|lo| lo.gpu_slots())
    }
    fn adapter_ready(&self, k: u32) -> bool {
        self.lora.as_ref().is_none_or(|lo| lo.ready(k))
    }
    fn adapter_poll(&mut self) {
        if let Some(lo) = self.lora.as_mut() {
            lo.poll();
        }
    }
    fn adapter_resident(&self, k: u32) -> bool {
        self.lora.as_ref().is_none_or(|lo| lo.resident(k))
    }
    fn adapter_add(&mut self, a: &crate::lora::Adapter, k: u32) -> Result<()> {
        match self.lora.as_mut() {
            Some(lo) => lo.add(&self.big.d, a, k).map_err(|e| crate::ffi::Error::of(crate::ffi::Kind::Request, format!("adapter {}: {e}", a.name))),
            None => Err(crate::ffi::Error::of(
                crate::ffi::Kind::Request,
                "this model serves no LoRA adapters: adapters are loaded while it runs beside those it started with (glyd serve MODEL --lora-dir DIR)"
                    .to_string(),
            )),
        }
    }
    fn adapter_drop(&mut self, k: u32) {
        if let Some(lo) = self.lora.as_mut() {
            lo.drop_version(k);
        }
    }
    fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
        self.prefill_asked(pages[0] as usize, start, tokens, last, None)
    }
    fn scores(&self) -> std::result::Result<(), &'static str> {
        self.score_refusal().map_or(Ok(()), Err)
    }
    fn score(&mut self, job: &PrefillJob, next: &[u32], k: usize, words: bool) -> Result<crate::sched::Scored> {
        let mut ask = super::score::Ask { next, k, words, lps: Vec::with_capacity(next.len()), rows: Vec::new(), head: Default::default() };
        let sample = self.score_chunk(job.pages[0] as usize, job.start, job.tokens, job.last, &mut ask)?;
        Ok(crate::sched::Scored { sample, lps: ask.lps, rows: ask.rows, head: ask.head })
    }
    fn prefill_rows(&self) -> usize {
        if self.batchable() && self.prompts_together() {
            self.seqs.len().min(self.head_room())
        } else {
            1
        }
    }
    fn prefill_together(&self) -> usize {
        FUSED_ROWS
    }
    /// `PROMPTS_TOGETHER`; a development build's GLYD_ENGINE_PROMPTS_TOGETHER=N in its place (0: a chunk of more than `FUSED_ROWS` tokens alone, as it was), or what a check asked for.
    fn prefill_shared(&self) -> usize {
        if self.together > 0 {
            return self.together;
        }
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| crate::tune!("GLYD_ENGINE_PROMPTS_TOGETHER").and_then(|v| v.parse().ok()).unwrap_or(PROMPTS_TOGETHER))
    }
    fn prefill_many(&mut self, jobs: &[PrefillJob]) -> Result<Vec<Option<Sample>>> {
        if jobs.len() == 1 {
            let j = &jobs[0];
            return Ok(vec![ModelStep::prefill(self, j.pages, j.start, j.tokens, j.last)?]);
        }
        for j in jobs {
            if self.seq_n(j.pages[0] as usize) != j.start {
                return err(format!("a chunk at {} of sequence {}, which holds {}", j.start, j.pages[0], self.seq_n(j.pages[0] as usize)));
            }
        }
        self.host_before(&jobs.iter().map(|j| (j.pages[0] as usize, j.start, j.tokens.len())).collect::<Vec<_>>())?;
        let jobs: Vec<(usize, &[u32], bool)> = jobs.iter().map(|j| (j.pages[0] as usize, j.tokens, j.last)).collect();
        let timed = super::prof::begin();
        let r = self.pass(&jobs, 0)?;
        self.host_window()?;
        self.kv12_stepped();
        self.cands.fresh(jobs.iter().filter(|j| j.2).count());
        self.end_expert_step()?;
        super::prof::end(timed, 0, jobs.iter().map(|j| j.1.len()).sum());
        Ok(r)
    }
    fn one_step(&self) -> bool {
        Self::one_step_asked() && self.batchable() && self.prompts_together()
    }
    fn prompt_budget(&self, rows: usize) -> usize {
        prompt_budget(ModelStep::chunk(self), rows)
    }
    fn pass_fixed(&self) -> usize {
        // (where every reply is to be the reply alone, and for a check that says itself how many tokens share a pass, prompts share by `prefill_shared` alone, as on every other GPU)
        let bound = self.together > 0 || crate::tune!("GLYD_ENGINE_PROMPTS_TOGETHER").is_some();
        if self.one >= self.chunk
            || !self.batchable()
            || !self.prompts_together()
            || bound
            || exact()
            || !by_cost_asked().unwrap_or_else(|| shares_by_cost(self.gpu_code, self.dev.sms))
        {
            return 0;
        }
        crate::plan::PASS_FIXED
    }
    /// The rows that decode and the prompts' chunks in one pass (`pass`: a row is a chunk of one token whose sample is asked for): the rows' samples, then the samples of the chunks that are
    /// `last`, the head's rows in that order. Rows alone are the decode step as it is (one row: its graph), chunks alone the prompt pass.
    fn round(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<(Vec<Sample>, Vec<Option<Sample>>)> {
        if jobs.is_empty() {
            return Ok((ModelStep::decode(self, rows)?, Vec::new()));
        }
        let _step = self.gap_step();
        let (p, timed) = (StepProf::begin(), super::prof::begin());
        let n: usize = rows.iter().map(Row::heads).sum();
        let writes = rows.iter().map(|r| (r.pages[0] as usize, r.pos, r.heads())).chain(jobs.iter().map(|j| (j.pages[0] as usize, j.start, j.tokens.len())));
        self.host_before(&writes.collect::<Vec<_>>())?;
        let r = self.round_rows(rows, jobs);
        self.host_window()?;
        self.kv12_stepped();
        let prompt = jobs.iter().map(|j| j.tokens.len()).sum();
        self.step_times(p, n, prompt, None);
        self.cands.fresh(n + jobs.iter().filter(|j| j.last).count());
        self.end_expert_step()?;
        super::prof::end(timed, n, prompt);
        r
    }
    fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
        let _step = self.gap_step();
        let (p, timed) = (StepProf::begin(), super::prof::begin());
        let n: usize = rows.iter().map(Row::heads).sum();
        self.host_before(&rows.iter().map(|r| (r.pages[0] as usize, r.pos, r.heads())).collect::<Vec<_>>())?;
        let r = self.decode_rows(rows);
        self.host_window()?;
        self.kv12_stepped();
        self.step_times(p, n, 0, None);
        self.cands.fresh(n);
        self.end_expert_step()?;
        super::prof::end(timed, n, 0);
        r
    }
    /// Prompt lookup's drafts (`Dyn::drafts_several`), each row through its own sequence's tables (`RowTabs`).
    fn rides(&self) -> Option<crate::draft::PromptLookup> {
        let tables = self.paged.as_ref().is_some_and(|pg| pg.rows.is_some());
        self.lookup.as_ref()?.looks_up().filter(|_| tables && self.drafts_several())
    }
    /// The conversation's own text beside a draft head's guesses: off with GLYD_ENGINE_HEAD_COPIES=0.
    fn rides_beside(&self) -> Option<crate::draft::PromptLookup> {
        self.follows.as_ref().filter(|_| crate::tune!("GLYD_ENGINE_HEAD_COPIES").as_deref() != Some("0")).map(|_| crate::draft::PromptLookup::default())
    }
    /// A step that would be of `Dyn::few_rows_most` rows or fewer is kept to them: up to there a row more costs little beside the weights' one read. Its replies are those with no drafts, bit for bit, where it
    /// has no more rows than give each the bits of its own pass (`Dyn::exact_rows_most`; the module's note). A step of more, or one with a prompt's chunk beside, has the head's rows: its rows are not
    /// their own passes' to the last bit with drafts or without. One row alone of a description with experts carries none: `draft` runs its drafts a row
    /// at a time; nor one of a description with states that `draft` can go back in (`rewind`), which guesses
    /// more there than there are places. A model with states: as many guessed rows as they are held for (`guessed_most`).
    fn draft_rows(&self, rows: usize, prompt: bool) -> usize {
        let states = !self.states.is_empty();
        let head = self.head_room().min(self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).map_or(0, |rt| rt.rows));
        let head = if states { head.min(rows + self.guessed_most()) } else { head };
        let rewinds = states && super::unverifiable_op(&self.big.d).is_none();
        let followed = self.follows.is_some();
        rows_with_guesses((rows, prompt), head, followed, self.has_experts() || followed && self.wide_steps(), rewinds, self.few_rows_most())
    }
    /// The rows past the first `n` tokens are written over by the sequence's next before any row reads them: every attention's keys end at its row's position. The states
    /// are those after the last row kept, in its place (`Places::keep`), or those its rows are held beside, fewer of them now (src/dynamic/held_rows.rs).
    fn keep_first(&mut self, pages: &[i32], n: usize) -> Result<()> {
        let slot = pages[0] as usize;
        if n == 0 || n > self.seq_n(slot) {
            return err(format!("sequence {slot} cut back to {n} tokens, where it holds {}", self.seq_n(slot)));
        }
        let holds = self.states.is_empty() || if self.held.on() { self.held.keep(slot, self.seq_n(slot), n) } else { self.places.keep(slot, n) };
        if !holds {
            return err(format!("sequence {slot} cut back to {n} tokens, whose states are not held"));
        }
        if let Some((from, to, bytes)) = self.held.misplaced(slot, self.seq_n(slot), n) {
            // SAFETY: two rows of a state's ring of this sequence, which lives with the engine; the steps that read them are launched on the same stream after this.
            unsafe { crate::dev::copy_d2d_async(to, from, bytes, self.dev.stream)? };
        }
        self.set_seq_n(slot, n);
        Ok(())
    }
    fn drafted(&self) -> [u64; 3] {
        self.rounds_n
    }
    fn steps_between(&self) -> usize {
        Dyn::steps_between(self)
    }
    fn graph_of(&self, rows: usize) -> Option<usize> {
        if rows == 1 {
            return self.one_graph().map(|_| 1);
        }
        self.rows_bucket(rows)
    }
    /// A draft head that follows every sequence of the step (`Dyn::head_follows`).
    fn head_most(&self) -> usize {
        self.follows.as_ref().map_or(0, |_| self.head_guesses_most())
    }
    fn follow(&mut self, seqs: &[crate::sched::Followed]) -> Result<Vec<Vec<u32>>> {
        self.follow_rows(seqs)
    }
    fn follow_sure(&mut self) -> Vec<Vec<f32>> {
        self.follows.as_mut().map_or(Vec::new(), |f| std::mem::take(&mut f.sure))
    }
    fn head_in_one_pass(&self) -> bool {
        self.head_in_blocks()
    }
    fn head_pass_fixed(&self) -> bool {
        self.head_in_blocks() && !self.head_blocks_cut()
    }
    fn head_lengths(&self) -> Vec<usize> {
        self.block_lengths()
    }
    fn head_length(&mut self, guesses: usize) {
        self.set_block_length(guesses)
    }
    fn head_ran(&self) -> usize {
        self.block_ran()
    }
    /// (a block's guesses are made whether a step checks them or not, sixteen of them: how many of those pay goes by the times on every GPU)
    fn every_guess(&self, rows: usize) -> bool {
        rows >= EVERY_FROM && self.follows.is_some() && !self.head_in_blocks() && self.every_guess_here()
    }
    fn follow_lost(&mut self) -> u64 {
        self.rows_lost()
    }
    fn head_halts(&self) -> bool {
        let on = crate::tune!("GLYD_ENGINE_HEAD_HALT").as_deref() == Some("1");
        on && !self.follows_behind() && self.follows.as_ref().is_some_and(|f| f.says()) && !self.head_in_blocks()
    }
    fn follow_until(&mut self, halt: Option<crate::draft::Halt>) {
        if let Some(f) = &mut self.follows {
            f.until = halt;
        }
    }
    fn follow_deep(&self) -> Option<usize> {
        self.behind_deep()
    }
    fn following(&mut self, how: crate::sched::Following) {
        self.set_following(how)
    }
    /// A served model whose description runs the round as one step on one GPU, bf16 pages, no expert cache and no layer in the computer's memory (their host work is in the
    /// pass): `Lanes`, made by `serve_rows`. A recurrent model's states are copied at a mark or a boundary as the next step is launched (the scheduler asks then: `launch`),
    /// and the operations that read the tokens (an n-gram embedding, routing by token) read the ids `step_ids` makes. Off with GLYD_ENGINE_OVERLAP=0 (`make_lanes`).
    fn overlaps(&self) -> bool {
        self.lanes.is_some()
    }
    /// The step queued (`queue_step`), its rows' tokens read on the GPU by the embedding's lookup: a row's token the step before chose (`Row::after`) is read where that
    /// step's head left it. A step that does not overlap runs `round` to its end.
    fn launch(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<crate::sched::Launched> {
        // (this step's own, taken before anything can fail: a step that finds no memory is followed by others, which must not read what was meant for its rows)
        let (asks, draws, laid) = (std::mem::take(&mut self.draws), std::mem::take(&mut self.row_draws), std::mem::take(&mut self.row_laid));
        // (rows that carry drafts are run to their end: the scheduler has no step in flight then, and plans the next when it knows which were kept)
        // (so is a step whose rows a draft head reads as it lands)
        if self.lanes.is_none() || self.follows_landed() || rows.iter().any(|r| !r.drafts.is_empty()) {
            if rows.iter().any(|r| r.after.is_some()) {
                return err("a row whose token the step before chose, on a step that is not launched before it is read");
            }
            // (the draws are the pass's own to make, `queue_draws`; none is left for a later step where it fails)
            (self.row_draws, self.row_laid) = (draws, laid);
            let done = ModelStep::round(self, rows, jobs);
            let left = !self.row_draws.is_empty();
            let mut done = match done {
                Ok(d) if left => {
                    // (a prompt alone, or rows run in several passes: every row's logits are in its place of the head now, and its draw takes the place of its likeliest token)
                    // (with the draws of rows run in several passes no guess is checked by what it was drawn from: the head's passes behind the first ones may have written over that)
                    self.drawn.as_mut().into_iter().for_each(|x| x.drop_checks());
                    let asked = d.0.len() + d.1.iter().flatten().count();
                    self.queue_draws(asked).and_then(|drawn| Ok(if drawn { (d, self.head_out(asked, false)?.0) } else { (d, Vec::new()) }))
                }
                done => done.map(|d| (d, Vec::new())),
            };
            self.row_draws.clear();
            self.row_laid.clear();
            if let Ok((d, drawn)) = &mut done {
                d.0.iter_mut().chain(d.1.iter_mut().flatten()).zip(drawn.iter()).for_each(|(s, h)| s.token = h.0);
            }
            return Ok(crate::sched::Launched { done: Some(done?.0), tag: 0 });
        }
        let writes = rows.iter().map(|r| (r.pages[0] as usize, r.pos, 1)).chain(jobs.iter().map(|j| (j.pages[0] as usize, j.start, j.tokens.len())));
        self.host_before(&writes.collect::<Vec<_>>())?;
        self.host_beside()?;
        let l = self.queue_step(rows, jobs, asks, draws, laid)?;
        self.host_window()?;
        Ok(l)
    }
    fn finish(&mut self, l: crate::sched::Launched) -> Result<crate::sched::Samples> {
        match l.done {
            Some(d) => Ok(d),
            None => self.land_step(l.tag),
        }
    }
    /// (its own event where it has one: a step that ran to its end at its launch has none)
    fn landed(&self, l: &crate::sched::Launched) -> bool {
        l.done.is_some() || self.lanes.as_ref().is_none_or(|lanes| lanes.lane[l.tag].done.done().unwrap_or(true))
    }
    /// The steps out waited for (where the stream still runs; an error is the scheduler's already) and their lanes free.
    fn abandon(&mut self) {
        let _ = self.dev.sync();
        if let Some(l) = &mut self.lanes {
            (l.out, l.stale) = (0, false);
        }
    }
    fn draws(&mut self, asks: &[Option<crate::sched::Sum>]) {
        self.draws = asks.to_vec();
    }
    /// Where its steps are launched ahead (`Lanes`), or a draft head follows their rows (`Dyn::follows_any`): a draw is a kernel after the head, which takes the vocabulary by eights.
    fn draws_rows(&self) -> bool {
        (self.lanes.is_some() || self.follows_any()) && !self.host_sampling && self.big.d.vocab.is_multiple_of(8)
    }
    fn draw_rows(&mut self, draws: Vec<Option<crate::sampler::Draw>>) {
        self.row_draws = draws;
    }
    /// Wherever it draws them.
    fn lays_rows(&self) -> bool {
        self.draws_rows()
    }
    fn lay(&mut self, laid: Vec<Option<crate::sampler::Proc>>) {
        self.row_laid = laid;
    }
    fn choose(&mut self, l: &crate::sched::Launched, rows: Vec<crate::sched::Choice>) -> Result<()> {
        self.choose_behind(l.tag, rows)
    }
    fn guess_draws(&mut self, of: Vec<(i32, crate::sampler::GuessDraws)>) {
        self.tell_draws(of)
    }
    fn check_guesses(&mut self, of: Vec<Option<crate::sampler::Checked>>) {
        self.tell_checks(of)
    }
    /// An expert cache's end of a step owed for QUIET_EVERY steps launched ahead (`land_step`): the next step is launched after this one lands.
    fn quiet(&self) -> bool {
        self.owed >= QUIET_EVERY && !self.stores().is_empty()
    }
    fn cold(&mut self) -> Result<()> {
        self.owed = 0;
        self.stores().iter().try_for_each(|st| st.cold(&self.dev))
    }
    fn make_current(&mut self) -> Result<()> {
        self.dev.make_current()
    }
    fn cache_size(&self) -> Option<(u64, u64)> {
        self.cache_full.filter(|_| self.paged.is_some()).map(|full| (self.cache_bytes(), full))
    }
    fn resize_cache(&mut self, share: f64) -> Result<u64> {
        self.resize_cache_of(share)
    }
    fn names_held(&self) -> Vec<u128> {
        self.names_held_of()
    }
    fn let_go_cache(&mut self) -> Result<u64> {
        self.let_go_cache_of()
    }
    fn expert_cache_size(&self) -> Option<(u64, u64)> {
        self.expert_cache_bytes()
    }
    /// The pools' room for more sequences of `tokens` tokens (`Pages::room_for`, grown a chunk a pass), the blocks the slots `giving` alone hold counted as had;
    /// None where the cache is not paged (a slot holds a whole sequence). Where keys and values are in 12-bit pages the blocks are counted, not the slabs that
    /// hold them compressed.
    fn room_for(&self, tokens: usize, giving: &[i32]) -> Option<usize> {
        let giving: Vec<usize> = giving.iter().filter_map(|&s| usize::try_from(s).ok()).collect();
        self.paged.as_ref().and_then(|p| p.pages.room_for(tokens.min(self.ctx), self.one, &giving))
    }
    fn resize_experts(&mut self, share: f64) -> Result<u64> {
        self.resize_experts_of(share)
    }
    fn gpu_free(&self) -> Option<u64> {
        self.dev.mem_info().ok().map(|(free, _)| free as u64)
    }
    fn others_hold(&self) -> Option<u64> {
        // (the engine's buffers on this GPU's context: a model across GPUs is not a step of this kind)
        let (free, total) = self.dev.mem_info().ok()?;
        let ours = crate::dev::held_by_context().into_iter().filter(|h| h.gpu == self.dev.ordinal).map(|h| h.live).sum::<u64>();
        Some((total as u64).saturating_sub(free as u64).saturating_sub(ours))
    }
    fn trace_choices(&mut self, on: bool) {
        self.trace_row_routes(on);
    }
    fn row_choices(&self, slot: i32, pos: usize) -> Option<Vec<super::RowRoute>> {
        self.row_route(slot as usize, pos)
    }
    fn procs(&mut self, procs: Vec<Option<crate::sampler::Proc>>) {
        self.row_procs = procs;
    }
    /// Whether row `row`'s candidates (made now where they were not) are of the row its draw sees.
    fn processed(&mut self, row: usize) -> bool {
        ModelStep::top(self, row).is_some() && self.cands.procd(row)
    }
    fn total(&mut self, row: usize, _max: f32, temperature: f32) -> Option<u64> {
        self.row_total(row, temperature).unwrap_or(None)
    }
    /// A query of row `row`'s row its draw sees on the GPU (`Kern::draw_bins`), read back (7 KB, not the row).
    fn bins(&mut self, row: usize, q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        self.row_bins(row, q).unwrap_or(None)
    }
    fn tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>> {
        self.row_tokens(row, q, cap).unwrap_or(None)
    }
    fn remake(&mut self, row: usize, proc: Option<crate::sampler::Proc>) -> bool {
        let res = proc.map(|p| p.resolve(self.big.d.vocab));
        self.remake_row(row, res.as_ref()).unwrap_or(false)
    }
    /// The row's own candidates where a request's changes made `top`'s (copied before those were made): those of `top` otherwise.
    fn top_raw(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        let top = ModelStep::top(self, row)?;
        if row >= self.cands.raw_rows || !self.cands.procd(row) {
            return Some(top);
        }
        let (raw, cap) = (self.cands.raw.as_ref()?, self.cands.bufs.as_ref()?.3);
        // SAFETY: the pinned room the unmasked candidates were copied into with the masked ones (the stream run since: `top` read those), TOPK a row below `raw_rows`.
        Some(unsafe { crate::kern::read_candidates(raw.ptr as *const u8, 0, 4 * crate::kern::TOPK * cap, row) })
    }
    /// The model's row's sum of exponentials: the step's where it made that one (the log-probabilities', at temperature 1), else made now.
    fn mass(&mut self, row: usize, temperature: f32) -> Option<f64> {
        if let Some(&Some((crate::sched::Sum::Lse, m))) = self.cands.sums.get(row).filter(|_| self.lanes.as_ref().is_none_or(|l| !l.stale)) {
            if temperature == 1.0 {
                return Some(f64::from_bits(m));
            }
        }
        self.row_mass(row, temperature).unwrap_or(None)
    }
    /// The candidates the GPU makes of the step's head rows (`Cands`); where it cannot (an error), the row is read as without them.
    fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        if self.lanes.as_ref().is_some_and(|l| l.stale) {
            return None;
        }
        self.row_top(row).unwrap_or(None)
    }
    fn expert_stats(&self) -> Vec<crate::offload::LayerStats> {
        Dyn::expert_stats(self)
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        self.rows_readable()?;
        self.dev.sync()?;
        let v = self.big.d.vocab;
        let mut out = vec![0f32; v];
        self.big.logits.read(row, &mut out)?;
        Ok(out)
    }
    fn gather(&mut self, row: usize, tokens: &[u32]) -> Result<Vec<(u32, f32)>> {
        self.rows_readable()?;
        let v = self.big.d.vocab;
        let toks: Vec<u32> = tokens.iter().copied().filter(|&t| (t as usize) < v).collect();
        if toks.is_empty() {
            return Ok(Vec::new());
        }
        let idx: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        let (ib, ob) = (Buf::new(idx.len() * 4)?, Buf::new(idx.len() * 4)?);
        ib.write(0, &idx)?;
        // SAFETY: the step's logits rows of v floats each (row is one of them, as `logits` reads it); idx holds n tokens below v, out room for n f32; the
        // stream is synchronized before out is read.
        unsafe { self.kern.gather_row(self.dev.stream, self.big.logits.at(row, 1)?, ib.ptr, idx.len(), ob.ptr)? };
        self.dev.sync()?;
        let mut vals = vec![0f32; idx.len()];
        ob.read(0, &mut vals)?;
        Ok(toks.into_iter().zip(vals).collect())
    }
    fn embeds(&self, both_ways: bool) -> Result<()> {
        self.hidden_fits(both_ways)
    }
    fn hidden(&mut self, tokens: &[u32], both_ways: bool) -> Result<Vec<f32>> {
        self.hidden_of(tokens, both_ways)
    }
    /// The input's images set on slot 0, which `hidden_of` runs it in, and forgotten after it, whatever its passes did.
    fn hidden_seen(&mut self, tokens: &[u32], images: &[std::sync::Arc<crate::vision::Image>], both_ways: bool) -> Result<Vec<f32>> {
        ModelStep::images(self, 0, tokens, images)?;
        let rows = self.hidden_of(tokens, both_ways);
        if let Some(v) = self.vis.as_mut() {
            v.forget(0);
        }
        rows
    }
    fn hidden_batch(&mut self, inputs: &[Vec<u32>], both_ways: bool) -> Result<Vec<Vec<f32>>> {
        self.hidden_batch_of(inputs, both_ways)
    }
    fn hidden_room(&self) -> (usize, usize) {
        Dyn::hidden_room(self)
    }
    fn look(&mut self, img: &crate::vision::Image) -> Result<()> {
        Dyn::look(self, img)
    }
    /// An input read both ways: up to the context where its layers take one longer than a pass (`hidden_long`), else a pass's.
    fn both_most(&self) -> usize {
        match self.long_both_not() {
            None => self.ctx.saturating_sub(1),
            Some(_) => self.chunk,
        }
    }
    fn lost(&mut self) -> crate::kv::Lost {
        // (a status that cannot be read: every running sequence's step taken back)
        self.kv12_lost().unwrap_or(crate::kv::Lost { overflow: true, ..Default::default() })
    }
    fn release(&mut self, pages: &[i32]) -> Result<()> {
        self.head_let_go()?;
        for &p in pages {
            #[cfg(feature = "dev")]
            self.given_on()?;
            // (a slot being copied back from the host: the copy done first)
            self.swap_settle(p as usize)?;
            self.empty(p as usize)?;
            // (a check's trace of rows' choices: the sequence's rows forgotten with it; its images)
            self.trace_forget(p as usize);
            if let Some(v) = self.vis.as_mut() {
                v.forget(p as usize);
            }
            // (what this step's growths promised it of the 12-bit pools goes with it; its adapter, the base's until it is taken again)
            self.kv12_unpromise(p as usize);
            if let Some(lo) = self.lora.as_mut() {
                lo.set_slot(p as usize, 0, &|| Ok(()))?;
            }
            if let Some(pg) = &mut self.paged {
                // (its 12-bit pages that no one reads again cleared: their chunks and slabs back to the pools, for the sequences that go on)
                let freed = if self.lossless.is_some() { pg.pages.sole_unnamed(p as usize) } else { Vec::new() };
                pg.pages.release(p as usize);
                if freed.iter().any(|f| !f.is_empty()) {
                    // (12-bit pages cleared: their chunks and slabs go back to pools a step in flight may write, so that step lands first)
                    self.dev.sync()?;
                    self.upload_tables(p as usize)?;
                    for (g, f) in freed.iter().enumerate() {
                        self.kv12_release_blocks(g, &f.iter().map(|x| x.1).collect::<Vec<u32>>())?;
                    }
                } else {
                    // (a step in flight may still read the tables as they were: the copy is queued after it, and a block given back is written only by the steps after)
                    self.upload_tables_queued(p as usize)?;
                }
            }
        }
        Ok(())
    }
    /// A finished sequence stays in its slot for the conversation's next turn. Not with GLYD_ENGINE_KEEP=0 (its slot is emptied at once, as before), nor with
    /// GLYD_ENGINE_BATCH_PREFILL=0 or exact replies held one a pass (`ExactWay::OneAPass`), where every reply is to be the reply alone bit for bit: a turn that goes on
    /// in a kept slot runs the rest of its prompt in a pass of fewer rows than the whole prompt's, which is another kernel's (the module's note).
    /// Nor a model that writes in blocks: a prompt goes on from whole blocks alone. Nor one whose attention's window keeps the prompt (`kinds::Attn::PROMPT_KEPT_NOT_KEPT`): the keys and values of a token it wrote are not those of
    /// the same token in a later request's prompt. Nor a GPU of a group that holds every layer across them, whose step keeps none (`split::Run`).
    fn keeps(&self) -> bool {
        marks_kept()
            && !self.exact_one
            && (self.draft.is_none() || self.head_follows())
            && !super::keeps_prompt(&self.big.d)
            && self.big.d.blocks.is_none()
            && super::tp::comm().is_none()
    }
    /// A drafted model's decode of its one sequence: a drafting round (`spec_round`), as a reply alone runs it; else, where prompt lookup is on (`set_lookup`), a
    /// round of its drafts where it finds any (`lookup_round`).
    fn draft(&mut self, row: &Row, ctx: &[u32], sampler: Option<&mut crate::sampler::Sampler>) -> Result<Option<Vec<u32>>> {
        // (a description whose guesses are only taken in a step's rows (`rides`) is not drafted a round at a time)
        // (nor one whose draft head follows every sequence of a step: `follow`)
        if self.follows.is_some() || self.draft.is_none() && !self.drafts_alone() {
            return Ok(None);
        }
        self.select(row.pages[0] as usize)?;
        if self.n != row.pos {
            return err(format!("a token at {} of a sequence that holds {}", row.pos, self.n));
        }
        let _step = self.gap_step();
        let (p, timed) = (StepProf::begin(), super::prof::begin());
        let toks = if self.draft.is_some() {
            // (a round of drafts writes the blocks it grows into itself: what the host tier is owed is copied first, #569)
            self.host_out()?;
            self.spec_round(row.token, sampler)?
        } else {
            match self.lookup_round(row.pages[0] as usize, row.token, ctx, sampler)? {
                Some(t) => t,
                None => return Ok(None),
            }
        };
        self.step_times(p, 1, 0, None);
        self.cands.fresh(0);
        self.end_expert_step()?;
        super::prof::end(timed, 1, 0);
        Ok(Some(toks))
    }
    /// By the lookup's own look at the tokens (`draft::Lookup`): the token in flight is most likely the first one it guesses, so a guess of more than it.
    fn would_draft(&mut self, ctx: &[u32]) -> bool {
        if self.follows.is_some() {
            return false;
        }
        match &mut self.lookup {
            Some(l) if l.looks_up().is_some() => l.propose(ctx, 2).is_ok_and(|t| t.len() > 1),
            Some(_) => true,
            None => false,
        }
    }
    /// Full blocks are found by name where the keys and values are paged (`Pages::name`, `Pages::adopt`): where nothing of a sequence is a state, a start of any whole
    /// number of blocks; a model with recurrent states and the pool of them (`named`), a start that ends at a boundary whose states are kept.
    /// Not a model whose attention's window keeps the prompt (`kinds::Attn::PROMPT_KEPT_NOT_KEPT`): a block's keys and values turn on where the prompt of the
    /// sequence that wrote them ended.
    fn shares_starts(&self) -> bool {
        self.paged.is_some() && (self.cuts() || self.pooled()) && !super::keeps_prompt(&self.big.d) && self.big.d.blocks.is_none()
    }
    fn snap_every(&self) -> usize {
        if self.paged.is_some() && !self.cuts() && self.pooled() {
            self.named.every
        } else {
            0
        }
    }
    fn name(&mut self, slot: i32, first: usize, keys: &[u128]) -> Result<()> {
        if !self.shares_starts() {
            return Ok(());
        }
        let t = slot as usize;
        let pg = self.paged.as_mut().expect("paged");
        for (i, &k) in keys.iter().enumerate() {
            pg.pages.name(t, first + i, k);
        }
        // (a model with recurrent states: the states where the last block named ends, on a boundary, while they are held)
        let end = (first + keys.len()) * BLOCK;
        if let Some(&key) = keys.last().filter(|_| !self.cuts() && self.pooled() && end % self.named.every == 0) {
            if let Some(place) = self.states_after(t, end) {
                self.keep_states_at(t, end / BLOCK - 1, key, place, super::snaps::Kind::of(end, self.named.every))?;
            }
        }
        Ok(())
    }
    fn keep_question(&mut self, slot: i32, upto: usize, key: u128) -> Result<()> {
        if self.shares_starts() && !self.cuts() {
            if let Some(place) = self.states_after(slot as usize, upto) {
                self.keep_states_at(slot as usize, upto / BLOCK - 1, key, place, super::snaps::Kind::End)?;
            }
        }
        Ok(())
    }
    fn take_removed(&mut self) -> Vec<u128> {
        self.paged.as_mut().map_or_else(Vec::new, |pg| pg.pages.take_gone())
    }
    #[cfg(feature = "dev")]
    fn block_named(&self, key: u128) -> Option<u32> {
        self.paged.as_ref().and_then(|pg| pg.pages.named(0, key))
    }
    #[cfg(feature = "dev")]
    fn block_next(&self, n: usize) -> Option<u32> {
        self.paged.as_ref().and_then(|pg| pg.pages.next(0, n))
    }

    fn held_by_name(&self, keys: &[u128]) -> usize {
        match &self.paged {
            Some(pg) if self.cuts() => pg.pages.fit(keys, self.one) * BLOCK,
            Some(pg) if self.pooled() => {
                snaps::hit(keys, self.named.every, BLOCK, |j| self.kept_copy(keys, j).is_some(), |j| pg.pages.fit(&keys[..j], self.one))
            }
            _ => 0,
        }
    }
    /// What the full groups hold by name of the start past what the slot found (`Pages::whole`; a model with recurrent states: to a boundary whose states are kept),
    /// and the window there kept as the sequence reads up to it again.
    fn window_lost(&mut self, slot: i32, keys: &[u128], held: usize) -> usize {
        let Some(pg) = self.paged.as_ref().filter(|pg| pg.pages.loses_windows() && self.shares_starts()) else { return 0 };
        let whole = if self.cuts() {
            pg.pages.whole(keys, self.one) * BLOCK
        } else {
            snaps::hit(keys, self.named.every, BLOCK, |j| self.kept_copy(keys, j).is_some(), |j| pg.pages.whole(&keys[..j], self.one))
        };
        if whole > held {
            self.paged.as_mut().expect("above").pages.runs_again(slot as usize, whole);
        }
        whole.saturating_sub(held)
    }
    /// The blocks are the pools' as they are (their bytes are on the GPU whether a sequence holds them or they wait by name): the slot's tables name them, and the
    /// sequence is as long as they are.
    fn adopt(&mut self, slot: i32, keys: &[u128]) -> Result<usize> {
        let t = slot as usize;
        if !self.shares_starts() || self.seq_n(t) != 0 {
            return Ok(0);
        }
        self.settle_slot(t)?;
        let chunk = self.one;
        if self.cuts() {
            let n = self.paged.as_mut().expect("paged").pages.adopt(t, keys, chunk);
            if n > 0 {
                self.set_seq_n(t, n);
                self.dev.sync()?;
                self.upload_tables(t)?;
            }
            return Ok(n);
        }
        // (recurrent states: the blocks to the newest boundary whose states are kept, and those states)
        let n = self.held_by_name(keys);
        let Some(i) = self.kept_copy(keys, n / BLOCK).filter(|_| n > 0) else { return Ok(0) };
        let pg = self.paged.as_mut().expect("paged");
        if pg.pages.adopt(t, &keys[..n / BLOCK], chunk) != n {
            pg.pages.release(t);
            return Ok(0);
        }
        let to = self.part_of(t, 0, 0, 0)?.states;
        for (j, &dst) in to.iter().enumerate() {
            // SAFETY: a kept copy's buffer and the sequence's state, of the state's bytes.
            unsafe { copy_d2d_async(dst, self.named.bufs[i][j].ptr, self.states[j].bytes, self.dev.stream)? };
        }
        self.named.lru.touch(i);
        self.set_seq_n(t, n);
        self.dev.sync()?;
        self.upload_tables(t)?;
        Ok(n)
    }
    /// A start shared with an empty sequence (`Pages::share`; paged keys and values only). With no recurrent state: the full blocks of the first `upto`
    /// tokens. With recurrent states kept at a mark: `from`'s mark, where it is within `upto`: the full blocks before it shared, the block the mark is in copied to one of
    /// `to`'s own (its tokens before the mark are `from`'s; what `to` writes from the mark on is its own), and the states as they were at the mark copied to `to`'s, and to
    /// its mark.
    fn share(&mut self, from: i32, to: i32, upto: usize) -> Result<usize> {
        let (f, t) = (from as usize, to as usize);
        if self.paged.is_none() || f == t || self.seq_n(t) != 0 || upto > self.seq_n(f) {
            return Ok(0);
        }
        self.settle_slot(t)?;
        let chunk = self.one;
        let to_n = if self.cuts() {
            self.paged.as_mut().expect("paged").pages.share(f, t, upto, chunk)
        } else {
            let m = match self.snap_n.get(f).copied() {
                Some(m) if m > 0 && m <= upto && self.can_mark() && !self.snaps.is_empty() => m,
                _ => return Ok(0),
            };
            // (the rings held in 12-bit pages: their pages are the lossless pools', with no bf16 rows in the rings' buffers to copy a block into)
            let twelve: Vec<bool> =
                (0..self.ring_cap.len()).map(|r| self.lossless.as_ref().is_some_and(|lx| lx.rings.get(r).is_some_and(Option::is_some))).collect();
            let pg = self.paged.as_mut().expect("paged");
            if !pg.pages.holds(f, m, chunk) {
                return Ok(0);
            }
            // the block the mark is in, in each group where it is not a whole block (a group of larger blocks, compressed entries', may have one where the others do not): one of `to`'s
            // own, with `from`'s bytes in every ring of the group. A ring in 12-bit pages has no such copy: the start is not shared, and the prompt runs whole (its blocks to a
            // boundary whose states are kept are found by name, above)
            let parts: Vec<Option<usize>> = (0..pg.pages.groups()).map(|g| pg.pages.partial(g, m)).collect();
            if (0..pg.group.len()).any(|r| twelve[r] && parts[pg.group[r]].is_some()) {
                return Ok(0);
            }
            pg.pages.share(f, t, m, chunk);
            if parts.iter().any(Option::is_some) {
                if !pg.pages.grow(t, m) {
                    pg.pages.release(t);
                    return Ok(0);
                }
                let blocks: Vec<(usize, u32, u32)> = (0..pg.group.len())
                    .filter_map(|r| parts[pg.group[r]].map(|b| (r, pg.pages.table(f, pg.group[r])[b], pg.pages.table(t, pg.group[r])[b])))
                    .collect();
                // (named blocks the growth took: to the host tier, where it is on, before they are written, #569)
                self.host_out()?;
                let rings: Vec<super::Ring> = self.every_ring().cloned().collect();
                for (r, src, dst) in blocks {
                    let ring = &rings[r];
                    let bytes = BLOCK * ring.nk * ring.d * 2;
                    if self.ring_cap[r] == 0 || src == 0 || dst == 0 {
                        continue;
                    }
                    let (ko, vo) = self.ring_off[r];
                    for at in std::iter::once(self.kc.ptr + ko).chain(ring.values.then_some(self.vc.ptr + vo)) {
                        // SAFETY: two blocks of the ring's pool, a block's bytes each.
                        unsafe { copy_d2d_async(at + (dst as usize * bytes) as u64, at + (src as usize * bytes) as u64, bytes, self.dev.stream)? };
                    }
                }
            }
            // the states as they were at the mark: `to`'s now, and at its own mark
            let states = self.part_of(t, 0, 0, 0)?.states;
            for (i, &dst) in states.iter().enumerate() {
                let (src, bytes) = (self.snaps[f][i].ptr, self.states[i].bytes);
                // SAFETY: a state's copy, the other sequence's state and its copy's buffer, of the state's bytes.
                unsafe {
                    copy_d2d_async(dst, src, bytes, self.dev.stream)?;
                    copy_d2d_async(self.snaps[t][i].ptr, src, bytes, self.dev.stream)?;
                }
            }
            self.snap_n[t] = m;
            m
        };
        if to_n > 0 {
            self.set_seq_n(t, to_n);
            self.dev.sync()?;
            self.upload_tables(t)?;
            // (a check's trace of rows' choices: the start's rows are `from`'s)
            self.trace_share(f, t, to_n);
        }
        Ok(to_n)
    }
    /// The states of the sequence in `slot`, which now holds `n` tokens, copied aside (a model that keeps marks: `serve_rows`): a kept sequence can go on from here.
    fn mark(&mut self, slot: i32, n: usize) -> Result<()> {
        let s = slot as usize;
        if self.snaps.is_empty() || n == 0 || n != self.seq_n(s) {
            return Ok(());
        }
        let to: Vec<u64> = self.snaps[s].iter().map(|b| b.ptr).collect();
        self.states_to(s, n, &to)?;
        self.snap_n[s] = n;
        Ok(())
    }
    /// The whole of what the slot holds goes on as it is. Before its end: at `upto` where the description has no recurrent state and no latent cache (those are what they are after
    /// the sequence's last token); else at the sequence's mark, where its states were copied aside, if that is within `upto`. Either way the keys and values a step there reads must
    /// still be held: paged, the blocks (`Pages::cut_len`; a cut into a block another sequence holds too is to that block's start, which a state at a mark cannot follow);
    /// a ring of its own, one that has not gone round. Where it cannot go on from any place nothing changes and the answer is 0.
    fn resume(&mut self, slot: i32, upto: usize) -> Result<usize> {
        let s = slot as usize;
        let n = self.seq_n(s);
        if upto > 0 && upto == n {
            if let Some(pg) = &mut self.paged {
                pg.pages.goes_on(s);
            }
            return Ok(n);
        }
        let marked = self.snap_n.get(s).copied().filter(|&m| m > 0 && m <= upto);
        // (or where its states and the rows it holds beside them reach: a reply that ended while a step past its end was on its way)
        let whole = |to: usize| self.paged.as_ref().is_some_and(|pg| pg.pages.cut_len(s, to, self.one) == to);
        let within = self.held.on() && self.held.reaches(s, n, upto) && whole(upto);
        let to = match (upto > 0 && upto < n, self.cuts() || within, marked) {
            (true, true, _) => upto,
            (true, false, Some(m)) => m,
            _ => 0,
        };
        let chunk = self.one;
        // (not paged: every ring still holds the window behind the place, whatever was written into it past the sequence's end; a ring of the whole context holds all)
        let end = self.written.end(s, n + self.checked).min(self.ctx);
        let rings = |to: usize| {
            self.every_ring().zip(&self.ring_cap).all(|(r, &cap)| {
                let slides = r.window > 0 && !r.by_position;
                cap == 0 || if slides { super::pages::ring_holds(cap, r.window, end, to) } else { n <= cap }
            })
        };
        let kept = match (&self.paged, to) {
            (_, 0) => 0,
            (Some(pg), _) => pg.pages.cut_len(s, to, chunk),
            (None, _) if rings(to) => to,
            (None, _) => 0,
        };
        if kept == 0 || (kept != to && !self.cuts()) {
            return Ok(0);
        }
        if let Some(pg) = &mut self.paged {
            pg.pages.shrink(s, kept, chunk);
            #[cfg(feature = "dev")]
            super::pages::CUT_BACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            pg.pages.goes_on(s);
        }
        if within {
            self.held.set_back(s, kept);
        }
        if !self.cuts() && !within {
            self.held.whole(s);
            let states = self.part_of(s, 0, 0, 0)?.states;
            for (i, &dst) in states.iter().enumerate() {
                // SAFETY: the sequence's state and its copy's buffer, of the state's bytes.
                unsafe { copy_d2d_async(dst, self.snaps[s][i].ptr, self.states[i].bytes, self.dev.stream)? };
            }
        }
        self.set_seq_n(s, kept);
        self.dev.sync()?;
        self.upload_tables(s)?;
        Ok(kept)
    }
    /// From the tokens the slot holds: the room for a whole prompt, which the scheduler takes as it lets the prompt in, holds a sliding group's blocks from where its next pass reads
    /// (`Pages::grow_from`).
    fn grow(&mut self, slot: i32, upto: usize) -> Result<bool> {
        self.settle_slot(slot as usize)?;
        let (n, chunk) = (self.seq_n(slot as usize), self.one);
        // (12-bit pages: a slab for every page its next pass writes, else the newest sequence is paused: `kv12_room`)
        if !self.kv12_room(slot as usize, n, upto)? {
            return Ok(false);
        }
        let Some(pg) = &mut self.paged else { return Ok(true) };
        if !pg.pages.grow_from(slot as usize, n, upto, chunk) {
            self.kv12_unpromise(slot as usize);
            return Ok(false);
        }
        // (nothing to copy where no entry changed: most steps; else the entries copied on the stream, or after the steps before where the steps are not launched ahead)
        if pg.pages.dirty(slot as usize) {
            self.upload_tables_queued(slot as usize)?;
        }
        Ok(true)
    }
    /// Paged sequences are swapped to the host store and back (src/dynamic/swap.rs, src/kv_host.rs), every family's the same way: their blocks in every group and
    /// their states, as an image the store holds in memory this engine makes it (pinned, mapped into the device's addresses).
    fn swap_memory(&self) -> Option<(u64, crate::kv_host::Maker)> {
        self.swap_memory_of()
    }
    fn swap_cost(&self, slot: i32) -> Option<(usize, f64)> {
        self.swap_cost_of(slot as usize)
    }
    fn swap_out(&mut self, slot: i32, host: &mut crate::kv_host::HostPages) -> Result<Option<u64>> {
        self.swap_out_of(slot as usize, host)
    }
    fn swap_in(&mut self, slot: i32, ticket: u64, upto: usize, host: &mut crate::kv_host::HostPages) -> Result<Option<usize>> {
        self.swap_in_of(slot as usize, ticket, upto, host)
    }
    fn swap_ready(&mut self, slot: i32, wait: bool, host: &mut crate::kv_host::HostPages) -> Result<bool> {
        self.swap_ready_of(slot as usize, wait, host)
    }
    fn swap_drop(&mut self, ticket: u64, host: &mut crate::kv_host::HostPages) {
        self.swap_drop_of(ticket, host)
    }
    /// The host tier of KV pages (#569, src/dynamic/kvhost.rs): where the keys and values are paged, a named block the pools let go is copied to the host first, every
    /// group's rings of it as they hold it (bf16 pages as their bytes, 12-bit pages as their images) and a recurrent model's states where the pool keeps them at
    /// its end; and copied back for a start that finds it there.
    fn host_block_bytes(&self) -> Option<usize> {
        self.host_bytes()
    }
    fn host_room(&self, blocks: usize) -> Option<(usize, u64)> {
        self.host_room_of(blocks)
    }
    fn host_spill(&mut self, limit: u64) {
        self.host_on(limit);
    }
    fn host_spilled(&mut self) -> Vec<(u128, crate::kv_host::HostBlock)> {
        self.host_made()
    }
    fn slides(&self) -> bool {
        self.paged.as_ref().is_some_and(|p| p.pages.slides())
    }
    fn host_settle(&mut self, keys: &[u128]) -> Result<()> {
        self.host_settle_of(keys)
    }
    fn host_owes(&self, key: u128) -> bool {
        self.host_owed(key)
    }
    fn host_dropped(&mut self, keys: &[u128]) {
        self.host_dropped_of(keys)
    }
    fn host_ahead(&mut self, slots: &[i32]) {
        self.host_ahead_of(slots)
    }
    fn host_spare(&mut self, slot: i32, on: bool) {
        if let (Ok(slot), Some(pg)) = (usize::try_from(slot), self.paged.as_mut()) {
            pg.pages.spare(slot, on);
        }
    }
    fn host_price(&self, keys: &[u128], tokens: usize) -> Option<(usize, usize)> {
        self.host_price_of(keys, tokens)
    }
    fn host_copies(&self) -> Option<crate::kv_host::Copies> {
        self.host_figures()
    }
    fn host_measure(&mut self) -> Result<Option<(f64, f64)>> {
        self.host_measure_again()
    }
    fn host_save(&mut self, keys: &[u128]) -> Result<()> {
        self.host_save_of(keys)
    }
    fn host_form(&self) -> Option<String> {
        self.host_form_of()
    }
    fn host_check(&self, key: u128, block: &crate::kv_host::HostBlock) -> std::result::Result<(), String> {
        self.host_check_of(key, block)
    }
    fn host_reach<'a>(&self, keys: &[u128], host: &dyn Fn(u128) -> Option<&'a crate::kv_host::HostBlock>) -> (usize, Vec<usize>) {
        self.host_reach_of(keys, host)
    }
    fn adopt_host(&mut self, slot: i32, keys: &[u128], blocks: &[(u128, std::sync::Arc<crate::kv_host::HostBlock>)]) -> Result<Option<usize>> {
        self.adopt_host_of(slot as usize, keys, blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step of rows that decode replays the graph of the least power of two of rows that holds it, the head's rows at most (a ladder of padded sizes, as vLLM's
    /// decode graphs); one row is its sequence's own graph, and more rows than the head holds none.
    #[test]
    fn a_step_takes_the_least_graph_that_holds_its_rows() {
        let by = |between: usize| move |n: usize, most: usize| super::bucket(n, most, between);
        let bucket = by(176);
        let got: Vec<Option<usize>> = (0..=10).map(|n| bucket(n, 8)).collect();
        assert_eq!(got, [None, None, Some(2), Some(4), Some(4), Some(8), Some(8), Some(8), Some(8), None, None]);
        // (a head of rows that is no power of two: the ladder ends at it)
        assert_eq!((bucket(5, 6), bucket(6, 6), bucket(3, 6)), (Some(6), Some(6), Some(4)));
        assert_eq!([16, 17, 24, 25, 32, 33, 48, 49, 64].map(|n| bucket(n, 64)), [16, 24, 24, 32, 32, 48, 48, 64, 64].map(Some));
        assert_eq!((bucket(17, 20), bucket(33, 40)), (Some(20), Some(40)));
        assert_eq!([64, 65, 80, 81, 96, 97, 112, 113, 128, 129].map(|n| bucket(n, 256)), [64, 80, 80, 96, 96, 112, 112, 128, 128, 144].map(Some));
        assert_eq!([144, 145, 160, 161, 176, 177, 192, 193, 256].map(|n| bucket(n, 256)), [144, 160, 160, 176, 176, 192, 192, 256, 256].map(Some));
        assert_eq!([64, 65, 80, 96, 112, 128, 129, 160].map(|n| by(0)(n, 256)), [64, 128, 128, 128, 128, 128, 192, 192].map(Some));
        assert_eq!([65, 112, 128, 129, 160, 176].map(|n| by(128)(n, 256)), [80, 112, 128, 192, 192, 192].map(Some));
        assert_eq!((bucket(70, 72), by(0)(70, 72), bucket(130, 140)), (Some(72), Some(72), Some(140)));
        // (a step's time is kept by the rows it is run in: the sizes `draft::Pace` keeps apart are these)
        let sizes: std::collections::BTreeSet<usize> = (2..=BLOCK_ROWS).filter_map(|n| bucket(n, BLOCK_ROWS)).chain([1]).collect();
        assert!(sizes.iter().eq(crate::draft::LADDER.iter()), "{sizes:?}");
        let padded: std::collections::BTreeSet<usize> = (2..=BLOCK_ROWS).filter_map(|n| by(0)(n, BLOCK_ROWS)).chain([1]).collect();
        assert!(sizes.difference(&padded).eq(crate::draft::BETWEEN.iter()), "{padded:?}");
    }

    /// A model's passes of 17 rows and more are held to each row's bits where at most a sixth of its matrices' entries would be slower for it: Gemma 4 12B's are but for the layers' query, key and value matrix (8,192 rows) where that is
    /// the library's, and not where its matrices of 3,840 rows lag too (the L4: 60 blocks on 58 processors); nor are Granite 4.2 3B's where its matrix of 2,560 rows and 8,192 columns lags (an RTX 4080 SUPER); a hybrid's whose widest matrix is the library's are not.
    #[test]
    fn a_model_of_the_engines_own_products_holds_more_rows() {
        let area = |shapes: &[(usize, usize)]| shapes.iter().map(|(r, c)| r * c).sum::<usize>();
        assert!(holds_more_rows(area(&[(3840, 4096), (30720, 3840), (3840, 15360)]), area(&[(8192, 3840)])));
        assert!(!holds_more_rows(area(&[(30720, 3840)]), area(&[(3840, 4096), (3840, 15360), (8192, 3840)])));
        assert!(!holds_more_rows(area(&[(16384, 2560), (2560, 2560), (3584, 2560)]), area(&[(2560, 8192)])));
        assert!(holds_more_rows(area(&[(3840, 4096)]), 0) && holds_more_rows(5, 1));
        assert!(!holds_more_rows(area(&[(2688, 4096), (4608, 2688)]), area(&[(10304, 2688)])));
        assert!(!holds_more_rows(4, 1) && !holds_more_rows(0, 0) && !holds_more_rows(0, 7));
    }

    /// The prompts of a pass are the sequences behind its rows that decode, and a graph's step has none, however many of its rows are padding: the first pass of every graph, before a server's first request, is of padding
    /// rows alone and has one part.
    #[test]
    fn a_graphs_padding_rows_have_no_part() {
        // (two rows that decode, then two prompts; a prompt alone)
        assert_eq!((behind_lead(&['a', 'b', 'c', 'd'], 2), behind_lead(&['a'], 0)), (&['c', 'd'][..], &['a'][..]));
        let without: [(&[char], usize); 5] = [(&['a', 'b', 'c'], 3), (&['a', 'b', 'c'], 4), (&['a'], 2), (&['a'], 64), (&[], 0)];
        for (parts, lead) in without {
            assert!(behind_lead(parts, lead).is_empty(), "{parts:?} {lead}");
        }
    }

    /// A step of rows that decode alone is one graph where every operation is capturable: it acts row by row, or takes the step's rows at once, each through its own
    /// tables and states (the attention kind's; the gated delta rule's, Kimi delta attention's and Mamba-2's; the compressed attention's; the mean-pooled indexer's; the
    /// latent attention kind acts on every row itself). A draft model's input, which holds the big model's last state, is no step of several sequences'.
    #[test]
    fn steps_of_every_kind_take_graphs() {
        use super::super::{Slot, View};
        let lin = Op::Linear { w: 0, x: Slot::H, y: Slot::O, name: "product" };
        let gdn =
            [lin.clone(), Op::GdnConv { w: 0, state: 0, cd: 8, row: 8 }, Op::GdnDelta { a_log: 0, dt_bias: 0, state: 1, cd: 8, nk: 1, nv: 1 }, lin.clone()];
        assert!(graphable_all(gdn.iter()));
        let mamba = [
            Op::MambaConv { w: 0, bias: 0, state: 0, cd: 8, row: 8, x_off: 0 },
            Op::MambaScan { dt_bias: 0, a_log: 0, d: 0, state: 1, cd: 8, row: 8, dt_off: 0, nh: 1, ng: 1 },
            Op::MambaNorm { w: 0, row: 8, di: 8, ng: 1 },
        ];
        assert!(graphable_all(mamba.iter()));
        assert!(gdn.iter().chain(&mamba).filter(|op| rows_state(op)).count() == 4);
        // (the gated short convolution: its input product, the convolution over each row's own state, its output product)
        let conv = [lin.clone(), Op::ShortConv { w: 0, state: 0, d: 8, taps: 7, row: 24 }, lin.clone()];
        assert!(graphable_all(conv.iter()) && rows_state(&conv[1]) && takes_lead(&conv[1]) && !row_wise(&conv[1]));
        let kda = [
            Op::KdaConv { w: 0, state: 0, c: 8, row: 8, w32: true },
            Op::KdaDelta { a_log: 0, dt_bias: 0, state: 1, heads: 1, bound: -5.0, ba: View::slot(Slot::Ba) },
            Op::KdaOut { w: 0, heads: 1, w32: true, iq: View::slot(Slot::Iq) },
        ];
        assert!(kda[..2].iter().all(rows_state) && graphable_all(kda.iter()));
        let comp = [
            Op::CompKv { norm: 0, rope: 0, ring: 0 },
            Op::IdxKeys { w: 0, norm: 0, rope: 0, ratio: 4, raw: 1, keys: 2 },
            Op::CompAttn { ring: 0, cache: Some(1), ratio: 4, picked: true, sink: 0, rope: 0, heads: 8, hpg: 4 },
            Op::IdxMean { heads: 1, dim: 32, block: 4, q_norm: 0, k_norm: 0, rope: 0, keys: 0, pools: 1 },
        ];
        assert!(comp.iter().all(takes_lead) && graphable_all(comp.iter().chain([lin.clone()].iter())));
        assert!(!capturable(&Op::DraftIn { scale: 1.0 }));
        assert_eq!((tab_at(0, 64, 3), tab_at(1000, 64, 3)), (0, 1000 + 4 * 3 * 64));
    }

    /// The step's metadata in one copy: positions from 0, slots after the chunk's positions, the state table after them at 8 bytes; only as far as what is written.
    #[test]
    fn a_steps_metadata_is_one_copy() {
        let b = meta_bytes(4, 3, &[7, 8], &[2, -1], &[0xAA, 0, 0xBB, 0]);
        assert_eq!(b.len(), meta_states(4, 3) + 32);
        assert_eq!(meta_states(4, 3), 32, "28 bytes of positions and slots, then 8-byte entries");
        let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        assert_eq!((i32_at(0), i32_at(4), i32_at(16), i32_at(20)), (7, 8, 2, -1));
        assert_eq!((u64_at(32), u64_at(40), u64_at(48)), (0xAA, 0, 0xBB));
        assert_eq!(meta_bytes(4, 3, &[1, 2, 3], &[], &[]).len(), 12);
        assert_eq!(meta_bytes(4, 3, &[1], &[5], &[]).len(), 20);
    }

    /// The rows' state table: where row r's states are read, then where they are written: the same place, or, a guessed token's row, its own; the row after it goes on from
    /// there. Padding rows 0 (their kernels then write zeros and touch no state).
    #[test]
    fn each_rows_states_are_read_and_written_at_its_entries_and_padding_rows_have_none() {
        let row = |states: [u64; 2], to: Option<[u64; 2]>| Part {
            slot: 0,
            row0: 0,
            rows: 1,
            start: 0,
            kc: 0,
            vc: 0,
            states: states.to_vec(),
            to: to.map(|t| t.to_vec()),
            word: 7,
        };
        let rows = [row([10, 11], None), row([20, 21], None), row([20, 21], Some([30, 31])), row([30, 31], Some([40, 41]))];
        assert_eq!(state_table(&rows[..1], 1, 2, false), [10, 11, 10, 11]);
        assert_eq!(state_table(&rows[..2], 3, 2, false), [10, 11, 10, 11, 20, 21, 20, 21, 0, 0, 0, 0]);
        assert_eq!(state_table(&rows, 4, 2, false)[8..], [20, 21, 30, 31, 30, 31, 40, 41]);
        // (the sequences hold rows: each row's word after its two addresses a state, a padding row's 0)
        assert_eq!(state_table(&rows[2..3], 2, 2, true), [20, 21, 30, 31, 7, 0, 0, 0, 0, 0]);
    }

    /// A row's table is copied as many times as the decode's calls on the group make sequences of a row, every count of them dividing it (Gemma 4's global layers:
    /// 16 query heads over one kv head, two sequences a row; its sliding ones one). A call then finds row r's j-th sequence's table at the stride `dup / sp` tables,
    /// in row r's copies: the decode's launch passes that stride, and `kvshapes` holds what it reads on a GPU.
    #[test]
    fn a_rows_tables_are_copied_for_every_calls_sequences() {
        let dup = row_dups(3, [(0, 1), (1, 2), (1, 1), (0, 1)].into_iter());
        assert_eq!(dup, [1, 2, 0]);
        assert_eq!(row_dups(1, [(0, 2), (0, 3)].into_iter()), [6]);
    }

    /// The pools' blocks from a budget: groups of BLOCK tokens get as many blocks each (the sliding ones capped, what they leave to the full ones, as before groups of larger
    /// blocks), and a group whose blocks cover more tokens (compressed entries') as many tokens' worth: a fourth of the blocks where a block covers four times the tokens.
    #[test]
    fn every_group_holds_as_many_tokens() {
        // (bytes a token: a full group 2,048, a sliding one 1,024; 60 MiB)
        let budget = 60u64 << 20;
        let (per, keep) = ([2048, 1024], [None, Some(1024 + 256)]);
        let b = pool_blocks(budget, &per, &[BLOCK, BLOCK], &keep, &[usize::MAX, 4 * 81], &[0, 0]);
        // (as many blocks a group: 60 MiB / (3,072 B x 16) = 1,280, the sliding group capped at 324 and its rest to the full group)
        assert_eq!(b, vec![1280 + (1280 - 324) * 1024 / 2048, 324]);
        assert!((b[0] * BLOCK * 2048 + b[1] * BLOCK * 1024) as u64 <= budget);
        // (a pool of 12 GiB, more bytes than 32 bits count: a planner in a browser has no wider `usize`)
        let most = [1 << 20; 2];
        assert_eq!(pool_blocks(12 << 30, &per, &[BLOCK, BLOCK], &[None, None], &most, &[0, 0]), vec![(12usize << 30 >> 4) / 3072; 2]);
        // a compressed group of 4 tokens an entry (256 bytes a token) beside them: its blocks hold 64 tokens, so a fourth as many hold as many tokens
        let b =
            pool_blocks(budget, &[2048, 1024, 256], &[BLOCK, BLOCK, 4 * BLOCK], &[None, Some(1024 + 256), None], &[usize::MAX, 4 * 81, usize::MAX], &[0, 0, 0]);
        // (18,904 tokens each: 1,181 blocks, 324, 295; the 6,108 tokens' bytes the sliding group leaves to the two full ones: 381 blocks and 95)
        assert_eq!(b, vec![1181 + 381, 324, 295 + 95]);
        assert!(b[0] * BLOCK - b[2] * 4 * BLOCK < 4 * BLOCK, "the full groups hold as many tokens, to a block");
        assert!((b[0] * BLOCK * 2048 + b[1] * BLOCK * 1024 + b[2] * 4 * BLOCK * 256) as u64 <= budget);
        // one sequence's blocks first: a sliding group of 64 times the full group's bytes a token, eight users, a budget short of every user's window: as many tokens'
        // blocks alone gave the full group 147 (2,352 tokens), less than one sequence's context of 4,096; with the sequence's 257 and 97 first, it holds the context
        let (per, keep, most, one) = ([2048, 64 * 2048], [None, Some(1024 + 512)], [8 * 257, 8 * 97], [257, 97]);
        let budget = 300u64 << 20;
        let b = pool_blocks(budget, &per, &[BLOCK, BLOCK], &keep, &most, &[0, 0]);
        assert!(b[0] * BLOCK < 4096, "{b:?}");
        let b = pool_blocks(budget, &per, &[BLOCK, BLOCK], &keep, &most, &one);
        assert!(b[0] >= 257 && b[1] >= 97 && (b[0] * BLOCK * per[0] + b[1] * BLOCK * per[1]) as u64 <= budget, "{b:?}");
        // (a budget that holds no sequence: as many tokens' blocks, as before)
        assert_eq!(pool_blocks(1 << 20, &per, &[BLOCK, BLOCK], &keep, &most, &one), pool_blocks(1 << 20, &per, &[BLOCK, BLOCK], &keep, &most, &[0, 0]));
        // (a context of 1,024 tokens inside the window, for one user: a sliding group's 65 blocks and a full group's 64, which is what a plan counts, are held by exactly their bytes)
        let (per, keep, one) = ([2048, 1024], [None, Some(4096)], [seq_blocks(None, 1024, BLOCK), seq_blocks(Some(4096), 1024, BLOCK)]);
        assert_eq!(one, [65, 65]);
        let budget = (BLOCK * (64 * per[0] + 65 * per[1])) as u64;
        assert_eq!(pool_blocks(budget, &per, &[BLOCK, BLOCK], &keep, &one, &one), [64, 65]);
        assert_eq!(pool_blocks(budget + (BLOCK * per[0]) as u64, &per, &[BLOCK, BLOCK], &keep, &one, &one), [65, 65]);
    }
}

/// Whether an input of `len` tokens runs as an embedding pass on an engine of `chunk` rows a pass and `ctx` positions (`Dyn::hidden_of`, and each input of
/// `Dyn::hidden_batch_of`): some tokens, within the context, and within one pass where it reads both ways; else refused in these words.
pub(super) fn input_fits(len: usize, both_ways: bool, chunk: usize, ctx: usize) -> Result<()> {
    if len == 0 {
        return err("an input of no tokens");
    }
    if both_ways && len > chunk {
        return err(format!("an input of {len} tokens: a model that reads both ways takes its input in one pass, of at most {chunk} tokens"));
    }
    if len + 1 > ctx {
        return err(format!("an input of {len} tokens, where the context holds {ctx}"));
    }
    Ok(())
}

/// Whether inputs of `lens` tokens run in one pass of `Dyn::hidden_batch_of` (`room`: the most inputs and tokens a pass takes): some inputs, each one
/// `input_fits` takes, and the pass's room for them all.
pub(super) fn batch_fits(lens: &[usize], both_ways: bool, room: (usize, usize), ctx: usize) -> Result<()> {
    if lens.is_empty() {
        return err("a pass of no inputs");
    }
    for &l in lens {
        input_fits(l, both_ways, room.1, ctx)?;
    }
    let n: usize = lens.iter().sum();
    if lens.len() > room.0 || n > room.1 {
        return err(format!("a pass of {} inputs of {n} tokens, where a pass takes {} inputs of {} tokens", lens.len(), room.0, room.1));
    }
    Ok(())
}

#[cfg(test)]
mod gaps_tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    /// An event of a stream whose time the test sets: an event not recorded yet has none, as the driver's.
    struct Fake {
        clock: Rc<Cell<f64>>,
        at: Cell<Option<f64>>,
    }

    impl Stamp for Fake {
        fn stamp(&self, _: crate::ffi::Stream) -> Result<()> {
            self.at.set(Some(self.clock.get()));
            Ok(())
        }
        fn ms_after(&self, earlier: &Fake) -> Result<f64> {
            match (earlier.at.get(), self.at.get()) {
                (Some(a), Some(b)) => Ok(b - a),
                _ => err("an event not recorded"),
            }
        }
    }

    const S: crate::ffi::Stream = crate::ffi::Stream(std::ptr::null_mut());

    /// The steps' times and the GPU's clock (ms), which a test moves on by a few thousandths, less than the host takes to sleep a millisecond.
    fn gaps() -> (Gaps<Fake>, Rc<Cell<f64>>) {
        let clock = Rc::new(Cell::new(0.0));
        (Gaps::of(|| Ok(Fake { clock: clock.clone(), at: Cell::new(None) })).unwrap(), clock)
    }

    fn work(clock: &Cell<f64>, ms: f64) {
        std::thread::sleep(std::time::Duration::from_millis(1));
        clock.set(clock.get() + ms);
    }

    fn near(got: Option<f64>, want: f64) -> bool {
        got.is_some_and(|g| (g - want).abs() < 1e-9)
    }

    /// A step that marks no end is unmeasured, and so is the idle time after it, however many steps before it left an end in its slot (a decode step's graph replayed
    /// gave the time from its start to the end of a step long done: seconds below zero); the steps after it are measured again.
    #[test]
    fn a_step_is_timed_by_its_own_events_alone() {
        let (g, clock) = gaps();
        for i in 0..2 * LANES {
            let no = g.begin(S).unwrap();
            work(&clock, 0.5);
            g.end(no, S).unwrap();
            let (gpu, idle) = g.read(no);
            assert!(near(gpu, 0.5) && if i == 0 { idle.is_none() } else { near(idle, 0.25) }, "step {i}: {gpu:?} {idle:?}");
            work(&clock, 0.25);
        }
        let lost = g.begin(S).unwrap();
        work(&clock, 0.5);
        let (gpu, idle) = g.read(lost);
        assert!(gpu.is_none() && near(idle, 0.25), "{gpu:?} {idle:?}");
        let next = g.begin(S).unwrap();
        work(&clock, 0.5);
        g.end(next, S).unwrap();
        let (gpu, idle) = g.read(next);
        assert!(near(gpu, 0.5) && idle.is_none(), "{gpu:?} {idle:?}");
        // (a figure no step can have: more time on the GPU than has passed since the step began)
        let long = g.begin(S).unwrap();
        clock.set(clock.get() + 1e9);
        g.end(long, S).unwrap();
        assert_eq!(g.read(long).0, None);
    }

    /// A step of several passes (a round of drafts, rows one after another) is timed from its first pass's start to its last pass's end, and is unmeasured where the last
    /// marked none; a round that began none takes no number, so the step after it still follows the one before.
    #[test]
    fn the_passes_of_one_step_are_timed_as_one() {
        let (g, clock) = gaps();
        let before = g.begin(S).unwrap();
        work(&clock, 0.5);
        g.end(before, S).unwrap();
        drop(g.open());
        work(&clock, 0.125);
        {
            let _step = g.open();
            for _ in 0..LANES + 2 {
                assert_eq!(g.begin(S).unwrap(), before + 1);
                work(&clock, 0.25);
                g.end(g.last(), S).unwrap();
            }
            let (gpu, idle) = g.read(g.last());
            assert!(near(gpu, 0.25 * (LANES + 2) as f64) && near(idle, 0.125), "{gpu:?} {idle:?}");
            g.begin(S).unwrap();
            assert_eq!(g.read(g.last()).0, None);
        }
        assert_eq!(g.begin(S).unwrap(), before + 2);
    }

    /// Steps launched before the one before is read: each is read by its own number, and one whose slot a later step has taken is unmeasured.
    #[test]
    fn steps_launched_ahead_are_read_by_their_number() {
        let (g, clock) = gaps();
        let launch = |ms: f64| {
            let no = g.begin(S).unwrap();
            work(&clock, ms);
            g.end(no, S).unwrap();
            no
        };
        let (a, b) = (launch(0.5), launch(0.25));
        assert!(near(g.read(a).0, 0.5));
        let c = launch(0.125);
        assert!(matches!(g.read(b), (gpu, idle) if near(gpu, 0.25) && near(idle, 0.0)));
        assert!(near(g.read(c).0, 0.125));
        launch(0.5);
        assert_eq!(g.read(a), (None, None));
        // (the step after it still has its own events, and no step before it to be idle after)
        assert!(matches!(g.read(b), (gpu, None) if near(gpu, 0.25)));
    }

    /// The profile's line has the mean of the steps measured, and says on how many; with none, that the GPU's times are unmeasured, not zero.
    #[test]
    fn the_profile_says_what_was_not_measured() {
        let mut c = StepSums { n: 4, rows: 8, ..Default::default() };
        let line = c.line();
        assert!(line.contains("to its last unmeasured)") && line.ends_with("idle before a step unmeasured"), "{line}");
        c.gpu_took((Some(2.0), None));
        c.gpu_took((Some(4.0), Some(1.0)));
        let line = c.line();
        assert!(line.contains("3.000 ms on 2 of them") && line.contains("1.000 ms (the median on 1 of them; 1.000 the mean)"), "{line}");
        c.gpu_took((Some(3.0), None));
        c.gpu_took((Some(3.0), None));
        assert!(c.line().contains("to its last 3.000 ms),"), "{}", c.line());
    }
}

#[cfg(test)]
mod step_room_tests {
    use super::*;
    use crate::dynamic::attn::{calls_room, decode_call, Call};
    use crate::fold::kv_decode_workspace;

    /// The decode's workspace holds a call of every kind of layer and is one kind's own: Gemma 4's layers of 8 key-value heads of 256 and of one of 512 shared a workspace of 8 heads of 512, for
    /// twice the calls, eight times what either takes.
    #[test]
    fn the_decodes_workspace_is_the_largest_calls() {
        let calls: Vec<Call> = [(16, 8, 256), (16, 1, 512)].iter().filter_map(|&(nq, nk, d)| decode_call(nq, nk, nk, d)).collect();
        assert_eq!(calls, [(1, 8, 2, 256), (2, 1, 8, 512)]);
        for (rows, splits) in [(1usize, 1i64), (16, 32), (48, 32), (48, 213)] {
            let of = |&(p, h, g, d): &Call| kv_decode_workspace((rows * p) as i64, h as i64, g as i64, d as i64, splits).unwrap();
            let room = calls_room(&calls, rows, splits, kv_decode_workspace).unwrap();
            assert_eq!(room, calls.iter().map(of).max().unwrap(), "{rows} rows, {splits} parts");
        }
        let most = kv_decode_workspace(96, 8, 8, 512, 32).unwrap();
        assert!(calls_room(&calls, 48, 32, kv_decode_workspace).unwrap() * 7 < most);
        assert_eq!(calls_room(&[], 48, 32, kv_decode_workspace).unwrap(), 0);
    }

    /// What a step may have of guessed rows, by who guesses and what the model is: a draft head that follows the steps guesses in a step of one row too, whatever the model, for its guesses run nowhere
    /// else, and beside experts has all the rows there is room for; prompt lookup leaves one sequence alone to the rounds of `draft` where there are such, and keeps to the rows whose bits are held.
    #[test]
    fn a_followed_step_has_rows_for_guesses_where_one_alone_drafts_by_itself() {
        let most = |rows, followed, experts, rewinds| rows_with_guesses((rows, false), 40, followed, experts, rewinds, EXACT_ROWS);
        // (one row: none for a lookup's guesses beside experts, or where states can be gone back in)
        assert_eq!([(false, false), (true, false), (false, true), (true, true)].map(|(e, r)| most(1, false, e, r)), [16, 0, 0, 0]);
        assert_eq!([(false, false), (true, false), (false, true), (true, true)].map(|(e, r)| most(1, true, e, r)), [16, 40, 16, 40]);
        // (eight rows: past the rows that keep their bits only for a head beside experts)
        assert_eq!([(false, false), (true, false), (false, true), (true, true)].map(|(e, r)| most(8, false, e, r)), [16; 4]);
        assert_eq!([(false, false), (true, false), (false, true), (true, true)].map(|(e, r)| most(8, true, e, r)), [16, 40, 16, 40]);
        // (a step of more rows than keep theirs, and one that reads a prompt)
        for followed in [false, true] {
            assert_eq!([most(17, followed, false, false), most(17, followed, true, true)], [40, 40]);
            assert_eq!([(1, true), (8, false)].map(|(n, e)| rows_with_guesses((n, true), 40, followed, e, false, EXACT_ROWS)), [40, 40]);
        }
    }

    /// A step has its sequences' rows, and rows for the tokens guessed for them: eight a sequence and sixteen at least, forty-eight at most, fewer where a model's products keep a row's bits in
    /// fewer, and no more guessed ones than a model with states has places for; a round of one sequence's guesses where they do not ride together; none where nothing is guessed.
    #[test]
    fn a_steps_rows_are_its_users_and_their_guesses() {
        let most = |users, most| step_rows(users, Some(Guesses::InSteps { most, beside: usize::MAX }));
        assert_eq!([1, 2, 4, 6, 16, 48, 64].map(|u| most(u, 48)), [16, 16, 32, 48, 48, 48, 64]);
        assert_eq!([1, 4, 16, 32].map(|u| most(u, 16)), [16, 16, 16, 32]);
        let states = Guesses::InSteps { most: 48, beside: crate::dynamic::places::MOST };
        assert_eq!([1, 2, 4, 16, 40].map(|u| step_rows(u, Some(states))), [16, 16, 19, 31, 48]);
        assert_eq!([1, 8, 32].map(|u| step_rows(u, Some(Guesses::Alone))), [8, 8, 32]);
        assert_eq!([1, 8, 32].map(|u| step_rows(u, None)), [1, 8, 32]);
        // (a draft head's guesses: a row for each, whatever the step's rows are to the last bit, or within those that keep it)
        let head = |users: usize, most| step_rows(users, Some(Guesses::ByHead { most, beside: crate::plan::head_places(users, most, 3) }));
        assert_eq!([1, 4, 8, 16, 32].map(|u| head(u, HEAD_ROWS)), [4, 16, 32, 64, 64]);
        assert_eq!([1, 4, 8, 16, 32].map(|u| head(u, 48)), [4, 16, 32, 48, 48]);
        assert_eq!([1, 8, 32].map(|u| head(u, 16)), [4, 16, 32]);
        // (as a server makes them, and what a step of all its users has of them for guesses: beside experts a row for every place the plan keeps, or all that its users' own leave)
        let guesses = |users: usize, experts| {
            rows_with_guesses((users, false), head(users, guessed_rows(true, experts, EXACT_ROWS)).min(HEAD_ROWS), true, experts, true, EXACT_ROWS) - users
        };
        let places = |users: usize| crate::plan::head_places(users, HEAD_ROWS, 3).min(HEAD_ROWS - users);
        assert_eq!([1, 4, 8, 16, 32].map(|u| guesses(u, true)), [1, 4, 8, 16, 32].map(places));
        assert_eq!([1, 4, 8, 16].map(|u| guesses(u, false)), [3, 12, 8, 0]);
        // (a GPU that takes every guess: three for each of 1 to 64 sequences, beside experts or none, a prompt in the same step or not, however few rows its products take as few)
        for (experts, few, prompt) in [(true, EXACT_ROWS, false), (false, EXACT_ROWS, false), (false, crate::skinny::MOST_ROWS, true)] {
            let most = FewRows { most: few, tiles: true }.guessed(experts, true);
            let guesses = |users: usize| rows_with_guesses((users, prompt), head(users, most).min(head_rows(true)), true, true, true, few) - users;
            assert_eq!([1, 4, 8, 16, 32, 64].map(guesses), [3, 12, 24, 48, 96, 192]);
        }
    }

    /// A whole GPU of the generation where every guess was measured to pay takes them all; a slice of one, and every other class, chooses by the times.
    #[test]
    fn a_whole_hopper_gpu_takes_every_guess() {
        use crate::fold::{ADA, GEFORCE, HOPPER, L4, L40S};
        assert!([114, 132].map(|sms| takes_every_guess(HOPPER, sms)) == [true; 2] && !takes_every_guess(HOPPER, 60));
        assert!([80, 86, ADA, L4 + ADA, L40S + ADA, GEFORCE + ADA, 100, 120, GEFORCE + 86, GEFORCE + 120].iter().all(|&code| !takes_every_guess(code, 144)));
    }

    /// A model without experts guesses in steps of as many rows as its products take as few: 48 on a GPU where these were measured. Not in steps of the rows that keep their own pass's bits, which are 16
    /// where the shared tile makes the products of more: every reply would still be right, and most of the guesses of 8 users would never be made.
    #[test]
    fn a_step_with_guesses_holds_the_rows_that_are_taken_as_few_not_those_that_keep_their_own_bits() {
        let rows = |most, tiles| FewRows { most, tiles };
        let shared = rows(crate::skinny::MOST_ROWS, true);
        assert_eq!((shared.guessed(false, false), shared.own_bits(), shared.same_bits()), (48, 16, 64));
        assert_eq!([4, 8, 16].map(|users| crate::plan::head_places(users, shared.guessed(false, false), 3)), [12, 24, 36]);
        // (where every reply is to be the reply alone the tile makes no product, and as many rows keep their own bits)
        let alone = rows(crate::skinny::MOST_ROWS, false);
        assert_eq!((alone.guessed(false, false), alone.own_bits(), alone.same_bits()), (48, 48, 48));
        // (a GPU, or a model's shapes, whose products take no more than 16 rows as few)
        for tiles in [false, true] {
            let r = rows(EXACT_ROWS, tiles);
            assert_eq!((r.guessed(false, false), r.own_bits(), r.same_bits()), (16, 16, 16));
            assert_eq!([r, shared].map(|r| r.guessed(true, false)), [HEAD_ROWS; 2]);
            // (a block draft model's guesses are made whether a step checks them or not: a block for every sequence, beside experts or none)
            assert_eq!([false, true].map(|experts| r.guessed(experts, true)), [BLOCK_ROWS; 2]);
        }
    }
}

#[cfg(test)]
mod embed_pass_tests {
    use super::{batch_fits, input_fits};

    /// A pass of several inputs holds each to what one input alone is held to, in the same words: the third one token past the context is refused, one
    /// at it is taken (a context of 33 holds 32 tokens and the next position); both ways, past a pass's rows; an empty batch, and an empty input, refused.
    #[test]
    fn a_batch_holds_each_input_as_one_alone() {
        let (room, ctx) = ((8, 512), 33);
        let alone = input_fits(33, false, 512, ctx).unwrap_err().msg;
        let batch = batch_fits(&[3, 4, 33], false, room, ctx).unwrap_err().msg;
        assert_eq!(batch, alone);
        assert!(batch.contains("an input of 33 tokens, where the context holds 33"), "{batch}");
        assert!(batch_fits(&[3, 4, 32], false, room, ctx).is_ok() && input_fits(32, false, 512, ctx).is_ok());
        let both = batch_fits(&[3, 4, 20], true, (8, 16), 4096).unwrap_err().msg;
        assert_eq!(both, input_fits(20, true, 16, 4096).unwrap_err().msg);
        assert!(batch_fits(&[3, 4, 16], true, (8, 32), 4096).is_ok());
        assert!(batch_fits(&[], false, room, ctx).unwrap_err().msg.contains("no inputs"));
        assert_eq!(batch_fits(&[3, 0], false, room, ctx).unwrap_err().msg, "an input of no tokens");
        assert!(batch_fits(&[10, 10], true, (8, 16), 4096).unwrap_err().msg.contains("a pass takes 8 inputs of 16 tokens"));
        assert!(batch_fits(&[1; 9], false, room, ctx).unwrap_err().msg.contains("9 inputs"));
    }
}
