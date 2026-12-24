//! The description executor's blocks in the host tier of KV pages (#569; src/kv_host.rs, docs/serve-api.md "The host tier of KV pages"). A named block that the
//! pools take for another use or drop for room is told as leaving (`Pages::take_leaving`), where its conversation was asked for more than once (`Pages::on`), and
//! copied to the host before the step that writes it:
//! in every layer group that holds its name, each ring's bytes of it as the pools hold them, the copy a swap makes of a sequence (src/dynamic/swap.rs): a ring in
//! bf16 pages as its bytes (a ring of keys alone, a latent cache's or compressed entries', its keys), a ring in 12-bit pages as `Lib::kv_save` images its page
//! (the page, the escape chunks its directory names, its raw slab where it is raw), with the places of chunks and of a slab it does not hold left out. A model
//! with recurrent states (the delta rule's, Mamba-2's, Kimi delta attention's, the short convolutions', DeepSeek-V4's compressors' open windows) has the states
//! the pool of them keeps at the block's end go with it, where the block ends a boundary and the pool still keeps them (src/dynamic/snaps.rs); a block that ends
//! no kept boundary goes without, and is found again only as part of a start that reaches a block that has them.
//!
//! When the copy is made. A block taken is owed to the host (`Dyn::host_note`) and its bytes stay the name's until a step writes it, so the copy need not come
//! before the request that took it goes on, only before that write. Each step copies first the owed blocks it is about to write (`Dyn::host_before`), and the
//! rest are copied while a step's work runs on the GPU (`Dyn::host_window`, `host_spare`: the copies read on the context's own stream, beside the engine's), so
//! that a prompt whose room took a finished conversation's blocks does not wait for their copy before its first token. The measurement that asked for it: with
//! every copy made as the block was taken, a prompt of 4,000 tokens had its first token 0.34 s later than with the tier off, and one of 1,000 0.08 s
//! (benchmarks/gpu/rtx4080s-kv-host-tier-2026-12-02). A copy is begun beside a step only where it is expected to end before the step does, by what the copies
//! and the steps have taken on this GPU (the copies' rate, measured on a block as the tier is turned on and on every copy since: `Dyn::host_calibrate`; each
//! step's own time, from two events of the stream), and none is made beside the step that gives a prompt's first token. The first pass after the engine was idle has nothing to run beside, so the blocks the pools would give out next, and the ends of the sequences that
//! give theirs up next, are copied ahead, a few beside each decode step and each pass that ends no prompt (`Pages::clean_next`): the first pass
//! then takes blocks the host has already. Every other way a block is written (a shared start's copy, a swap's copy back, a copy back from this tier, the
//! 12-bit pools' clearing, a round of drafts, a sequence run outside the scheduler) copies first what is owed: all of it (`Dyn::host_out`), or what is owed of
//! the blocks it writes;
//! 12-bit pages are copied as they are taken, as before.
//!
//! How a copy is made. One block: a ring's keys and values at a time, into the vector that keeps it. Several (a prompt's pass that takes the blocks its own
//! pass before wrote out of a sliding-window group's pool, a pass's worth): together, each ring's blocks that are next to one another in its pool in one copy
//! (`plan_blocks`), into page-locked memory on a stream of the tier's own (`Stage`), the blocks no step that may still run writes first and without a wait for
//! such a step; each block's bytes then go to a vector of its own (`Dyn::host_finish`), for the blocks a step waited for after that step is queued, beside
//! its work. The bytes on the host are the same either way. The measurement that asked for it: a ring's 8 KiB of a block a copy, 6,900 copies before a
//! 2,048-token pass, was 37 to 57 ms of GPU idle before every pass after the first of a long prompt, 0.1 of the 0.41 s to a 6,000-token prompt's first
//! token on Granite Swash 3B (benchmarks/gpu/rtx4080s-long-prompts-2026-12-06).
//!
//! A prompt whose start the host holds past what the pools hold by name has those blocks copied back (`Dyn::adopt_host_of`): the sequence takes what the pools
//! hold by name and blocks of its own for the rest (`Pages::hold_named`, `take_blank`), the bytes are copied in before anything reads them, a recurrent model's
//! states into the pool of them and the sequence, and it goes on from there: the bytes are what they were, bit for bit. The blocks have their names again once
//! the bytes are there and not before (`Pages::landed`): a copy that fails leaves nothing another prompt could find.
//!
//! A host block is this engine's bytes (`encode`): a mark, the engine's fingerprint (its description, its rings' groups and forms, its 12-bit tables and its
//! states' sizes: `Shape`), the block's name, then each group's section, its rings in order. Before any is used it is read whole against this engine's shape
//! (`decode`): a length, a layout, a name or a fingerprint that is not this engine's is refused in words, and nothing past the block's bytes is read.

use super::pages::{Lack, Leaving, BLOCK};
use super::Dyn;
use crate::dev::{copy_d2d_async, Buf, Ev};
use crate::ffi::{Error, Result};
use crate::kv_host::{Copies, Form, HostBlock, Rates};
use crate::sched::ModelStep;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

/// The mark a host block of this executor begins with (its format's first version), and the bytes before its sections: the mark, the fingerprint, the name
/// and the count of sections.
const MAGIC: &[u8; 8] = b"glydkvh1";
const HEAD: usize = 8 + 16 + 16 + 4;
/// A 12-bit page's image past the page: the places of its 16 escape chunks of 64 entries of 4 bytes (glyd_gpu.h `glyd_gpu_kv_image_bytes`), then its raw slab's.
const CHUNKS: usize = 16 * 64 * 4;
/// A 12-bit page's used word's flags: the page is raw (its values in a slab of the raw pool), or void (what it holds is not what was written).
const RAW: u32 = 1 << 31;
const VOID: u32 = 1 << 30;

/// How a ring holds a block, on the GPU as on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RingForm {
    /// bf16 pages: `per` bytes of keys a block, and as many of values where it has them.
    Bf16 { per: usize, values: bool },
    /// 12-bit pages: a page of `page` bytes of `heads` head-pages (heads of 128 channels), whose image (`Lib::kv_save`) is `image` bytes.
    Twelve { page: usize, image: usize, heads: usize },
}

impl RingForm {
    /// The bytes it takes of a host block: bf16 a block's keys and values, 12-bit a page and its chunks' places (and their length's word; a raw page's slab more).
    fn bytes(&self) -> usize {
        match *self {
            RingForm::Bf16 { per, values } => per * (1 + values as usize),
            RingForm::Twelve { page, .. } => 4 + page + CHUNKS,
        }
    }
}

/// What this engine's host blocks hold: its fingerprint, each layer group's blocks (in blocks of BLOCK tokens: a compressed group's are its ratio of them) and its
/// rings in use, in order, with their forms; and the sizes of a sequence's recurrent states (none: the model has none).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub fingerprint: [u8; 16],
    pub groups: Vec<(usize, Vec<(usize, RingForm)>)>,
    pub states: Vec<usize>,
}

impl Shape {
    /// A block's bytes on the host as a copy back is priced: each group's rings (a group of larger blocks' share of one), its head and section words.
    pub fn block_bytes(&self) -> usize {
        let rings: usize = self.groups.iter().map(|(r, rs)| (4usize + rs.iter().map(|x| x.1.bytes()).sum::<usize>()).div_ceil((*r).max(1))).sum();
        HEAD + rings
    }

    fn form(&self) -> Form {
        if self.groups.iter().flat_map(|g| &g.1).any(|r| matches!(r.1, RingForm::Twelve { .. })) {
            Form::Lossless12
        } else {
            Form::Bf16
        }
    }
}

/// The first 16 bytes of the SHA-256 of `parts`, each after its length: an engine's fingerprint, of what its blocks' bytes mean.
pub(crate) fn fingerprint(parts: &[&[u8]]) -> [u8; 16] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    let d: [u8; 32] = h.finalize().into();
    d[..16].try_into().expect("16 bytes")
}

/// A host block read against an engine's shape: each group's section that it has (the group, each of its rings' bytes in order), and its states (each one's
/// bytes) where it has them.
#[derive(Debug)]
pub(crate) struct Decoded<'a> {
    pub sections: Vec<(usize, Vec<&'a [u8]>)>,
    pub states: Option<Vec<&'a [u8]>>,
}

impl Decoded<'_> {
    /// The groups whose sections it has, a bit each.
    pub fn groups(&self) -> u64 {
        self.sections.iter().fold(0, |m, s| m | 1 << s.0)
    }

    /// Group `g`'s section: its rings' bytes.
    pub fn section(&self, g: usize) -> Option<&[&[u8]]> {
        self.sections.iter().find(|s| s.0 == g).map(|s| &s.1[..])
    }
}

/// A host block of `shape`'s engine: the block named `key`, the sections it has (each group's rings' bytes, in order: a bf16 ring's keys then values, a 12-bit
/// ring's page `compact`ed), in the order of their groups, and the states at its end where it has them (each state's bytes, one after another).
pub(crate) fn encode(shape: &Shape, key: u128, sections: &[(usize, Vec<Vec<u8>>)], states: Option<Vec<u8>>) -> HostBlock {
    let size: usize = sections.iter().map(|(_, rs)| 4 + rs.iter().map(|r| 4 + r.len()).sum::<usize>()).sum();
    let mut b = Vec::with_capacity(HEAD + size);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&shape.fingerprint);
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    for (g, rings) in sections {
        b.extend_from_slice(&(*g as u32).to_le_bytes());
        for (bytes, (_, form)) in rings.iter().zip(&shape.groups[*g].1) {
            if matches!(form, RingForm::Twelve { .. }) {
                b.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            }
            b.extend_from_slice(bytes);
        }
    }
    HostBlock { form: shape.form(), bytes: b, states }
}

/// The bytes of a block, read in order: each read is checked against what is left, never past it.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &str) -> std::result::Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| format!("{what}: {n} bytes at {}, where the block has {}", self.at, self.b.len()))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn word(&mut self, what: &str) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().expect("4 bytes")))
    }
}

/// Host block `b`, kept under the name `key`, read whole as a block of `shape`'s engine: its sections and states. Err, in words, where it is not one: another
/// mark, fingerprint or name; a group the engine does not have, or one twice or out of order; a ring's bytes not its form's (a 12-bit page's length not its page
/// and chunks' places, or its image's where it is raw; a void page); states not the engine's; bytes left over.
pub(crate) fn decode<'a>(shape: &Shape, key: u128, b: &'a HostBlock) -> std::result::Result<Decoded<'a>, String> {
    let mut r = Reader { b: &b.bytes, at: 0 };
    if r.take(8, "the mark")? != MAGIC {
        return Err("not a host block of the description executor (its mark)".into());
    }
    if r.take(16, "the fingerprint")? != shape.fingerprint {
        return Err("a block of another engine: its fingerprint is not this model's (its description, its rings or its 12-bit tables differ)".into());
    }
    let named = u128::from_le_bytes(r.take(16, "the name")?.try_into().expect("16 bytes"));
    if named != key {
        return Err(format!("a block of the name {named:032x}, kept under {key:032x}"));
    }
    if b.form != shape.form() {
        return Err(format!("a block in the form {:?}, where this engine's are {:?}", b.form, shape.form()));
    }
    let count = r.word("the count of sections")? as usize;
    if count > shape.groups.len() {
        return Err(format!("{count} sections, where this engine has {} layer groups", shape.groups.len()));
    }
    let mut sections = Vec::with_capacity(count);
    let mut last: Option<usize> = None;
    for _ in 0..count {
        let g = r.word("a section's group")? as usize;
        if g >= shape.groups.len() || last.is_some_and(|l| g <= l) {
            return Err(format!("a section of group {g}: the engine has {} groups, and a block's sections are each once, in order", shape.groups.len()));
        }
        last = Some(g);
        let mut rings = Vec::with_capacity(shape.groups[g].1.len());
        for &(ring, form) in &shape.groups[g].1 {
            let what = format!("ring {ring} of group {g}");
            let bytes = match form {
                RingForm::Bf16 { per, values } => r.take(per * (1 + values as usize), &what)?,
                RingForm::Twelve { page, image, heads } => {
                    let n = r.word(&what)? as usize;
                    let bytes = r.take(n, &what)?;
                    let (used, _) = page_words(bytes, page, heads).ok_or_else(|| format!("{what}: {n} bytes, short of its page's {page}"))?;
                    if used & VOID != 0 {
                        return Err(format!("{what}: a void page"));
                    }
                    let want = if used & RAW != 0 { image } else { page + CHUNKS };
                    if n != want {
                        return Err(format!("{what}: {n} bytes, where its page {} takes {want}", if used & RAW != 0 { "raw" } else { "with its chunks" }));
                    }
                    bytes
                }
            };
            rings.push(bytes);
        }
        sections.push((g, rings));
    }
    if r.at != b.bytes.len() {
        return Err(format!("{} bytes left over past the block's sections", b.bytes.len() - r.at));
    }
    let states = match &b.states {
        None => None,
        Some(s) => {
            let want: usize = shape.states.iter().sum();
            if shape.states.is_empty() || s.len() != want {
                return Err(format!("states of {} bytes, where this engine's are {want}", s.len()));
            }
            let mut at = 0;
            Some(
                shape
                    .states
                    .iter()
                    .map(|&n| {
                        at += n;
                        &s[at - n..at]
                    })
                    .collect(),
            )
        }
    };
    Ok(Decoded { sections, states })
}

/// A 12-bit page's used word (its flags) and its directory (each escape chunk it holds, a chunk's number + 1; 0: none), past its `heads` head-pages' headers of
/// 16 bytes: None where the bytes are shorter than its page of `page` bytes, or than those words.
fn page_words(bytes: &[u8], page: usize, heads: usize) -> Option<(u32, [u32; 16])> {
    let at = 16 * heads;
    if bytes.len() < page || at + 68 > page {
        return None;
    }
    let w = |i: usize| u32::from_le_bytes(bytes[at + 4 * i..at + 4 * i + 4].try_into().expect("4 bytes"));
    Some((w(0), std::array::from_fn(|i| w(1 + i))))
}

/// A 12-bit page's image (`Lib::kv_save`'s: the page, its chunks' places, its slab's) as the host keeps it: the page and its chunks' places, its slab's too where
/// it is raw. None where it is void (its block is not kept), or shorter than its image.
pub(crate) fn compact(image: &[u8], form: RingForm) -> Option<Vec<u8>> {
    let RingForm::Twelve { page, image: whole, heads } = form else { return None };
    if image.len() != whole || whole < page + CHUNKS {
        return None;
    }
    let (used, _) = page_words(image, page, heads)?;
    if used & VOID != 0 {
        return None;
    }
    Some(image[..if used & RAW != 0 { whole } else { page + CHUNKS }].to_vec())
}

/// A page `compact` kept, as an image again (the slab's places of a page that is not raw are zeros, which the load does not read).
pub(crate) fn expand(kept: &[u8], image: usize) -> Vec<u8> {
    let mut v = kept.to_vec();
    v.resize(image.max(kept.len()), 0);
    v
}

/// What a 12-bit page `compact` kept takes of the pools as it is loaded: a slab where it is raw, else a chunk for each its directory names.
pub(crate) fn takes(kept: &[u8], form: RingForm) -> (bool, usize) {
    let RingForm::Twelve { page, heads, .. } = form else { return (false, 0) };
    match page_words(kept, page, heads) {
        Some((used, _)) if used & RAW != 0 => (true, 0),
        Some((_, dir)) => (false, dir.iter().filter(|&&d| d != 0).count()),
        None => (false, 0),
    }
}

/// A named block whose bytes the host tier is owed: its name, its block in each group that goes (group, block: `Leaving`), its states where it has them
/// (read as it was noted), and the bytes its copy moves. The blocks' bytes are the name's until a step writes one of them, and are copied before that.
struct Owed {
    key: u128,
    blocks: Vec<(usize, u32)>,
    states: Option<Vec<u8>>,
    bytes: usize,
}

/// Which of the owed blocks a copy takes.
enum Which<'a> {
    /// Every one.
    All,
    /// The first `n` that none of the steps that may still run writes (`Queue::cool`), in the order they were noted: what is copied beside a step's work.
    Cool(usize),
    /// Those with a block among these (group, block), sorted: what a step is about to write.
    Blocks(&'a [(usize, u32)]),
    /// Those named so.
    Keys(&'a [u128]),
}

/// The times a block is copied to the host and back as the tier is turned on, to measure the rates (`Dyn::host_calibrate`).
const CALIBRATE: usize = 4;
/// What a copy is expected to take over its bytes at the rate the copies have gone at (`Queue::takes`): a block of few bytes is many small reads.
const COPY_SLACK: f64 = 1.25;
/// The most blocks copied beside one decode step, and the share of a step's time (as such steps have taken: `Queue::step_secs`, `tok_secs`) within which
/// a copy beside it must be expected to end to be begun: a decode step's, which a reply's every token waits for, and a prompt pass's.
const DECODE_MOST: usize = 16;
const DECODE_FIT: f64 = 0.7;
const PASS_FIT: f64 = 0.9;
/// The sequences whose last blocks are copied ahead (`ModelStep::host_ahead`'s first).
const AHEAD_SLOTS: usize = 2;

/// The copies of the executor's side of the tier: the blocks copied and not taken by the scheduler yet (`ModelStep::host_spilled`), those owed, the blocks the
/// last two steps write (a step may still run when the next is launched: a block one of them writes is read only once they are done), the step being run
/// (`armed` until its window is used; the names it may copy beside its work; `timed`: its events are recorded and not read yet, with its prompt tokens,
/// 0 a decode step's; `until`: the seconds from its start within which a copy beside it is to end, 0 where no such step was timed yet; `began`: when its
/// work was queued), the sequences whose ends are copied ahead, the blocks a step waited for the copy of, the rates, and what the copies and the steps
/// have taken on this GPU: a decode step's seconds, and a prompt's token's in a pass (the GPU's own times of the steps, from their events).
#[derive(Default)]
struct Queue {
    out: Vec<(u128, HostBlock)>,
    owed: VecDeque<Owed>,
    written: [Vec<(usize, u32)>; 2],
    armed: bool,
    window: usize,
    timed: Option<usize>,
    until: f64,
    began: Option<std::time::Instant>,
    ahead: Vec<usize>,
    waited: u64,
    rates: Rates,
    step_secs: f64,
    tok_secs: f64,
}

impl Queue {
    /// The seconds a copy of `bytes` to the host is expected to take, at the rate the copies have gone at: None before any.
    fn takes(&self, bytes: usize) -> Option<f64> {
        self.rates.out_rate().map(|r| COPY_SLACK * bytes as f64 / r.max(1.0))
    }

    /// Whether no step that may still run writes a block of `o`: its bytes are the name's now, whatever is queued, and a copy of it waits for no step.
    fn cool(&self, o: &Owed) -> bool {
        !o.blocks.iter().any(|b| self.written[0].contains(b) || self.written[1].contains(b))
    }

    /// The owed blocks `which` names, taken off the queue in the order they were noted.
    fn take(&mut self, which: Which) -> VecDeque<Owed> {
        match which {
            Which::All => std::mem::take(&mut self.owed),
            Which::Cool(n) => {
                let (mut take, mut keep) = (VecDeque::new(), VecDeque::new());
                for o in std::mem::take(&mut self.owed) {
                    if take.len() < n && self.cool(&o) {
                        take.push_back(o);
                    } else {
                        keep.push_back(o);
                    }
                }
                self.owed = keep;
                take
            }
            Which::Blocks(w) => {
                let (take, keep) = std::mem::take(&mut self.owed).into_iter().partition(|o| o.blocks.iter().any(|b| w.binary_search(b).is_ok()));
                self.owed = keep;
                take
            }
            Which::Keys(k) => {
                let (take, keep) = std::mem::take(&mut self.owed).into_iter().partition(|o| k.contains(&o.key));
                self.owed = keep;
                take
            }
        }
    }
}

/// The most owed blocks one copy beside a step takes (`Dyn::host_spare`), and the seconds such a copy is expected to take at most (one block where a
/// block alone takes longer): the step is looked at between two copies, so a step that ends sooner than such steps have has at most this copied past
/// its end, with the GPU idle. Gemma 4 12B's blocks are 5.5 MB, 2.7 ms a copy: sixteen at a time were 34 ms a copy, and a pass that ended 9 ms
/// before its copies did made a 4,000-token prompt's first token 0.8% later (measured, benchmarks/gpu/rtx4080s-long-prompts-2026-12-06); Granite
/// Swash 3B's are 0.46 MB, and fifteen of them are one copy.
const SPARE_BLOCKS: usize = 16;
const SPARE_SECS: f64 = 0.004;

/// How many of the first owed blocks a copy beside a step takes: `takes` their copies' expected seconds in order, `left` the seconds left of the step's
/// share (None: the step is not timed, and what is left bounds nothing). The blocks before the first whose copy would end past the share, and no
/// more than are together expected to take `SPARE_SECS` (one, where the first alone takes longer).
fn spare_fit(takes: impl Iterator<Item = f64>, left: Option<f64>) -> usize {
    let mut secs = 0.0;
    takes
        .enumerate()
        .take_while(|&(i, t)| {
            secs += t;
            (i == 0 || secs <= SPARE_SECS) && left.is_none_or(|l| secs <= l)
        })
        .count()
}

/// The staging memory's bytes (`Stage`): the blocks one copy reads together at most, a pass's of a model whose block is under half a megabyte (Granite
/// Swash 3B's 128 blocks of a 2,048-token pass are 55 MB); more blocks are read in parts. What the tier holds page-locked once it has copied several
/// blocks at once.
const STAGE_BYTES: usize = 64 << 20;

/// Where a ring's bytes of a block go (`plan_blocks`): the block in the ring's pool, and the piece `at` of the call's block `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    blk: u32,
    out: usize,
    at: usize,
}

/// `places` of one ring's pool as the runs one copy each reads: by block, the blocks of a run one after another in the pool, `most` of them at most. A
/// block named twice begins a run of its own.
fn runs(mut places: Vec<Place>, most: usize) -> Vec<Vec<Place>> {
    places.sort_by_key(|p| p.blk);
    let mut out: Vec<Vec<Place>> = Vec::new();
    for p in places {
        match out.last_mut() {
            Some(run) if run.len() < most.max(1) && run.last().is_some_and(|l| l.blk.checked_add(1) == Some(p.blk)) => run.push(p),
            _ => out.push(vec![p]),
        }
    }
    out
}

/// Leaving blocks in the order a prompt's passes write the blocks it took for them (`Leaving::at`; those of one token as they were told): what is copied
/// beside a pass is then what the next one writes.
fn write_order(mut leaving: Vec<Leaving>) -> Vec<Leaving> {
    leaving.sort_by_key(|l| l.at);
    leaving
}

/// The blocks a step writes, (group, block) sorted: for each of `writes` (a sequence's slot, the first token written and how many) the blocks its table holds
/// for those tokens in every group, and for the token after them (a block that a step's end opens is its to write).
fn step_blocks(pages: &super::pages::Pages, writes: &[(usize, usize, usize)]) -> Vec<(usize, u32)> {
    let mut w: Vec<(usize, u32)> = Vec::new();
    for &(slot, start, len) in writes {
        for g in 0..pages.groups() {
            let (c, t) = (pages.covers(g), pages.table(slot, g));
            w.extend((start / c..=(start + len) / c).filter_map(|e| t.get(e).filter(|&&b| b != 0).map(|&b| (g, b))));
        }
    }
    w.sort_unstable();
    w.dedup();
    w
}

/// The executor's side of the host tier: the shape of its blocks there, its copies (`Queue`), two events of the engine's stream, recorded before the
/// last step's work and after it (the stream is busy with that step until the second is done, and the two give the GPU's time of the step), and the
/// memory blocks are read into together (`Stage`) with the blocks read and not yet in vectors of their own (`Staged`).
pub(crate) struct HostKv {
    pub shape: Shape,
    q: RefCell<Queue>,
    events: Option<(Ev, Ev)>,
    stage: RefCell<Stage>,
    staged: RefCell<Option<Staged>>,
}

/// The memory the blocks of one copy are read into together before each one's bytes go to a vector of its own (`Dyn::host_stage`): STAGE_BYTES page-locked
/// by the driver with a stream of its own, made at the first copy of several blocks, or the computer's own where the driver gives neither. A copy from
/// the GPU queued on a second stream into page-locked memory runs beside a step's kernels at the link's speed; the driver's own copy of more than a few
/// tens of kilobytes, which the legacy stream runs, waited for them (16 blocks' 56 copies of 131 KB beside a pass took the pass's 65 ms, where 8 KB a
/// copy took 10 microseconds: measured, benchmarks/gpu/rtx4080s-long-prompts-2026-12-06).
#[derive(Default)]
enum Stage {
    #[default]
    Unmade,
    Locked(crate::dev::Pinned, crate::dev::Side),
    Own(Vec<u8>),
}

impl Stage {
    fn make(&mut self) {
        if matches!(self, Stage::Unmade) {
            *self = match crate::dev::Pinned::new(STAGE_BYTES).and_then(|p| Ok((p, crate::dev::Side::new()?))) {
                Ok((p, side)) => Stage::Locked(p, side),
                Err(_) => Stage::Own(vec![0; STAGE_BYTES]),
            };
        }
    }

    /// `n` of `buf`'s bytes at `from` to its bytes at `to`: queued (page-locked memory) or read now; complete after `done`.
    fn read(&mut self, buf: &Buf, from: usize, to: usize, n: usize) -> Result<()> {
        if from.checked_add(n).is_none_or(|end| end > buf.bytes) || to.checked_add(n).is_none_or(|end| end > STAGE_BYTES) {
            return Err(Error(format!("a read of {n} bytes at {from} of a buffer's {} to {to} of the staging memory's {STAGE_BYTES}", buf.bytes)));
        }
        self.make();
        match self {
            // SAFETY: n of the buffer's bytes to n of the page-locked STAGE_BYTES (both checked above), which nothing reads before `done` has waited
            // for the stream.
            Stage::Locked(p, side) => unsafe { crate::dev::copy_d2h_async((p.ptr as *mut u8).add(to) as *mut _, buf.ptr + from as u64, n, side.stream) },
            Stage::Own(v) => buf.read(from, &mut v[to..to + n]),
            Stage::Unmade => unreachable!("made above"),
        }
    }

    /// The reads queued are complete.
    fn done(&self) -> Result<()> {
        match self {
            Stage::Locked(_, side) => side.sync(),
            _ => Ok(()),
        }
    }

    /// Its bytes (none before the first read).
    fn bytes(&mut self) -> &[u8] {
        match self {
            Stage::Locked(p, _) => p.as_slice_mut::<u8>(),
            Stage::Own(v) => v,
            Stage::Unmade => &[],
        }
    }
}

/// Where a development build's check makes a copy back from the host fail (`fail_copy_back`; `glyd-engine keepcheck CASE --kv-host`): the blocks taken and nothing
/// copied into them, or the copy made and its end not waited for; or lets it end with a recurrent model's states made zeros, which the check's comparison must see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    BeforeCopy = 1,
    AfterCopy = 2,
    SpoiledStates = 3,
}

/// The place the next copy back fails at (0: none).
#[cfg(feature = "dev")]
static FAULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The next copy back from the host fails at `at`, once.
#[cfg(feature = "dev")]
pub(crate) fn fail_copy_back(at: Fault) {
    FAULT.store(at as u8, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a check asked for `at` at the next copy back that comes to it, which is this one.
#[cfg(feature = "dev")]
fn asked(at: Fault) -> bool {
    FAULT.compare_exchange(at as u8, 0, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst).is_ok()
}

#[cfg(not(feature = "dev"))]
fn asked(_at: Fault) -> bool {
    false
}

/// Err where a check asked that the copy back fail here.
fn fault(at: Fault) -> Result<()> {
    if asked(at) {
        return Err(Error(format!("a check's failure of a copy back from the host ({at:?})")));
    }
    Ok(())
}

/// What a block's bytes on the host are made of after its head, in order (`plan_blocks`): a group's word, or bytes of the staging memory (from, length).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    Word(u32),
    Bytes(usize, usize),
}

/// A block read into the staging memory: its name, its states, the groups' sections it has, and its pieces.
struct StagedBlock {
    key: u128,
    states: Option<Vec<u8>>,
    sections: u32,
    pieces: Vec<Piece>,
}

/// Blocks read into the staging memory and not in vectors of their own yet (`Dyn::host_finish` makes those), and the seconds their reads took.
struct Staged {
    blocks: Vec<StagedBlock>,
    secs: f64,
}

/// One copy from a ring's pool into the staging memory (`plan_blocks`): the ring, its values or its keys, the first block, the blocks, a block's bytes,
/// and where in the staging memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Read {
    ring: usize,
    values: bool,
    blk: u32,
    blocks: usize,
    per: usize,
    to: usize,
}

/// The copies that read `take`'s blocks of `shape` into the staging memory and what each block's bytes are made of there: each ring's blocks that are next
/// to one another in its pool one copy (`runs`), the copies one after another in the memory; and the memory's bytes they take. A ring in 12-bit pages
/// is refused (its blocks are copied as they are taken).
fn plan_blocks(shape: &Shape, take: &[(u128, &[(usize, u32)])]) -> Result<(Vec<Read>, Vec<(u32, Vec<Piece>)>, usize)> {
    let mut blocks: Vec<(u32, Vec<Piece>)> = Vec::with_capacity(take.len());
    let mut places: std::collections::BTreeMap<(usize, bool), (usize, Vec<Place>)> = std::collections::BTreeMap::new();
    for (i, (_, held)) in take.iter().enumerate() {
        let mut pieces = Vec::new();
        for &(g, blk) in held.iter() {
            pieces.push(Piece::Word(g as u32));
            for &(r, form) in &shape.groups[g].1 {
                let RingForm::Bf16 { per, values } = form else {
                    return Err(Error(format!("ring {r} of group {g} is in 12-bit pages, whose blocks are copied as they are taken")));
                };
                for v in [false, true].into_iter().take(1 + values as usize) {
                    places.entry((r, v)).or_insert_with(|| (per, Vec::new())).1.push(Place { blk, out: i, at: pieces.len() });
                    pieces.push(Piece::Bytes(0, per));
                }
            }
        }
        blocks.push((held.len() as u32, pieces));
    }
    let (mut reads, mut to) = (Vec::new(), 0);
    for ((ring, values), (per, at)) in places {
        for run in runs(at, usize::MAX) {
            reads.push(Read { ring, values, blk: run[0].blk, blocks: run.len(), per, to });
            for p in &run {
                blocks[p.out].1[p.at] = Piece::Bytes(to, per);
                to += per;
            }
        }
    }
    Ok((reads, blocks, to))
}

/// A block's bytes on the host (`encode`'s layout for bf16 rings): its head, then its pieces, the staging memory's bytes where they are of it.
fn assemble(shape: &Shape, key: u128, sections: u32, pieces: &[Piece], stage: &[u8]) -> Vec<u8> {
    let size: usize = pieces.iter().map(|p| if let Piece::Bytes(_, n) = p { *n } else { 4 }).sum();
    let mut b = Vec::with_capacity(HEAD + size);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&shape.fingerprint);
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&sections.to_le_bytes());
    for p in pieces {
        match *p {
            Piece::Word(w) => b.extend_from_slice(&w.to_le_bytes()),
            Piece::Bytes(from, n) => b.extend_from_slice(&stage[from..from + n]),
        }
    }
    b
}

impl Dyn {
    /// Each layer group's blocks (in blocks of BLOCK tokens) and its rings in use with their forms (`Shape::groups`): None where the keys and values are not paged.
    fn host_groups(&self) -> Option<Vec<(usize, Vec<(usize, RingForm)>)>> {
        let pg = self.paged.as_ref()?;
        let mut groups: Vec<(usize, Vec<(usize, RingForm)>)> = (0..pg.pages.groups()).map(|g| (pg.pages.covers(g) / BLOCK, Vec::new())).collect();
        for (r, ring) in self.big.d.rings.iter().enumerate() {
            if self.ring_cap[r] == 0 {
                continue;
            }
            let form = match self.lossless.as_ref().and_then(|x| x.rings[r].as_ref()) {
                Some(rp) => {
                    let page = crate::fold::kv_page_bytes(rp.geom.heads, rp.geom.dim, rp.geom.arena).ok()? as usize;
                    RingForm::Twelve { page, image: rp.image, heads: rp.shape.heads * rp.shape.channels / 128 }
                }
                None => RingForm::Bf16 { per: BLOCK * ring.nk * ring.d * 2, values: ring.values },
            };
            groups[pg.group[r]].1.push((r, form));
        }
        Some(groups)
    }

    /// The shape of this engine's host blocks, with its fingerprint: of its description, its rings' groups and forms, its 12-bit tables and its states' sizes and
    /// boundaries. None where its keys and values are not paged, or it finds no block by name.
    fn host_shape(&self) -> Option<Shape> {
        if !ModelStep::shares_starts(self) || self.paged.as_ref()?.pages.groups() > 64 {
            return None;
        }
        let groups = self.host_groups()?;
        let desc = format!("{:?}", self.big.d);
        let forms = format!("{groups:?} every {}", self.named.every);
        let states: Vec<usize> = self.states.iter().map(|b| b.bytes).collect();
        let sizes: Vec<u8> = states.iter().flat_map(|&n| (n as u64).to_le_bytes()).collect();
        let mut parts: Vec<&[u8]> = vec![b"glyd-kv-host-1", desc.as_bytes(), forms.as_bytes(), &sizes];
        if self.lossless.is_some() {
            for t in self.kv12.iter().flat_map(|t| t.layers.iter().flatten()) {
                parts.extend([&t.k[..], &t.v[..]]);
            }
        }
        Some(Shape { fingerprint: fingerprint(&parts), groups, states })
    }

    /// `ModelStep::host_block_bytes`: a block's bytes on the host where the keys and values are paged.
    pub(super) fn host_bytes(&self) -> Option<usize> {
        let groups = self.host_groups()?;
        Some(Shape { fingerprint: [0; 16], groups, states: self.states.iter().map(|b| b.bytes).collect() }.block_bytes())
    }

    /// `ModelStep::host_spill`: the named blocks the pools let go copied to the host from now on (`on`), or no longer; off where the engine finds no block by name.
    /// (Turned off, what was owed is let go with the blocks.)
    pub(super) fn host_on(&mut self, on: bool) {
        let shape = if on { self.host_shape() } else { None };
        if let Some(pg) = self.paged.as_mut() {
            pg.pages.host_keep(shape.is_some());
        }
        self.host_kv = shape.map(|shape| HostKv {
            shape,
            q: RefCell::default(),
            events: Ev::new().and_then(|a| Ok((a, Ev::new()?))).ok(),
            stage: RefCell::default(),
            staged: RefCell::default(),
        });
        // (the rates a copy back is first priced at; a GPU that refuses the copies leaves them unmeasured, and the first copies of the run measure them)
        let _ = self.host_calibrate();
    }

    /// The rates of this GPU's copies measured as the tier is turned on, before any request: a block's bytes of every group read from the pools to the host
    /// as a leaving block's are (`host_read_one`), and written back as a copy back writes them (`host_load`), CALIBRATE times. The block is block 0 of every
    /// pool, which no sequence is ever given; it is written with the bytes just read from it, so it holds what it held. An engine with a ring in 12-bit
    /// pages is not measured here (its copies go through the library's save and load).
    fn host_calibrate(&mut self) -> Result<()> {
        let Some(hx) = &self.host_kv else { return Ok(()) };
        if hx.shape.form() != Form::Bf16 {
            return Ok(());
        }
        self.dev.sync()?;
        let blocks: Vec<(usize, u32)> = (0..hx.shape.groups.len()).map(|g| (g, 0)).collect();
        let mut rates = Rates::default();
        for _ in 0..CALIBRATE {
            let t = std::time::Instant::now();
            let (_, b) = self.host_read_one(&hx.shape, Owed { key: 0, blocks: blocks.clone(), states: None, bytes: 0 })?;
            rates.out(b.bytes.len(), t.elapsed().as_secs_f64());
            let d = decode(&hx.shape, 0, &b).map_err(Error)?;
            let (t, mut bytes) = (std::time::Instant::now(), 0);
            for (g, rings) in &d.sections {
                for (bytes_of, &(r, form)) in rings.iter().zip(&hx.shape.groups[*g].1) {
                    let RingForm::Bf16 { per, values } = form else { continue };
                    let (ko, vo) = self.ring_off[r];
                    self.kc.write_later(ko as usize, &bytes_of[..per])?;
                    if values {
                        self.vc.write_later(vo as usize, &bytes_of[per..])?;
                    }
                    bytes += bytes_of.len();
                }
            }
            self.kc.writes_done()?;
            rates.back(bytes, t.elapsed().as_secs_f64());
        }
        hx.q.borrow_mut().rates = rates;
        Ok(())
    }

    /// `ModelStep::host_save` (#594: a conversation's blocks saved to a file): the blocks named among `keys` that the pools hold by name copied to the host now,
    /// as a block that leaves is (each group's block that holds the name, a recurrent model's states where the pool keeps them at its end), and left in the
    /// pools, named: `host_made` gives them. The steps queued are waited for first (a block the last of them wrote is read as it wrote it).
    pub(super) fn host_save_of(&mut self, keys: &[u128]) -> Result<()> {
        if self.host_kv.is_none() {
            return Ok(());
        }
        self.host_note()?;
        let held: Vec<Leaving> = {
            let (Some(pg), Some(hx)) = (&self.paged, &self.host_kv) else { return Ok(()) };
            let owed: Vec<u128> = hx.q.borrow().owed.iter().map(|o| o.key).collect();
            keys.iter()
                .filter(|k| !owed.contains(k))
                .filter_map(|&key| {
                    let blocks: Vec<(usize, u32)> = (0..pg.pages.groups()).filter_map(|g| pg.pages.named(g, key).map(|b| (g, b))).collect();
                    (!blocks.is_empty()).then_some(Leaving { key, blocks, at: 0 })
                })
                .collect()
        };
        self.dev.sync()?;
        if !held.is_empty() {
            if self.host_twelve() {
                self.host_twelve_out(&held)?;
            } else {
                self.host_owe(held)?;
            }
        }
        self.host_copy(Which::Keys(keys)).map(|_| ())
    }

    /// `ModelStep::host_check`: `block` read whole against this engine's shape (`decode`), where the tier is on.
    pub(super) fn host_check_of(&self, key: u128, block: &HostBlock) -> std::result::Result<(), String> {
        let Some(hx) = &self.host_kv else { return Err("the host tier of KV pages is off".into()) };
        decode(&hx.shape, key, block).map(|_| ())
    }

    /// `ModelStep::host_form`: the fingerprint this engine's host blocks begin with (`Shape::fingerprint`), 32 hex digits, where the tier is on.
    pub(super) fn host_form_of(&self) -> Option<String> {
        self.host_kv.as_ref().map(|h| h.shape.fingerprint.iter().map(|b| format!("{b:02x}")).collect())
    }

    /// `ModelStep::host_spilled`: the blocks copied to the host since the last call.
    pub(super) fn host_made(&mut self) -> Vec<(u128, HostBlock)> {
        self.host_finish();
        self.host_kv.as_mut().map_or_else(Vec::new, |h| std::mem::take(&mut h.q.get_mut().out))
    }

    /// `ModelStep::host_owes`: whether the block named `key` is owed to the host and not copied yet.
    pub(super) fn host_owed(&self, key: u128) -> bool {
        self.host_kv.as_ref().is_some_and(|h| h.q.borrow().owed.iter().any(|o| o.key == key))
    }

    /// `ModelStep::host_copies`: the blocks owed, those a step waited for, and the rates the copies have gone at.
    pub(super) fn host_figures(&self) -> Option<Copies> {
        self.host_kv.as_ref().map(|h| {
            let q = h.q.borrow();
            Copies { owed: q.owed.len(), waited: q.waited, rates: q.rates }
        })
    }

    /// Whether a ring's 12-bit pages go to the host (their copy is made as they are taken, by the library's save: `host_note`).
    fn host_twelve(&self) -> bool {
        self.host_kv.as_ref().is_some_and(|h| h.shape.form() == Form::Lossless12)
    }

    /// The named blocks the pools let go since the last call (`Pages::take_leaving`) noted as owed to the host: each one's blocks, whose bytes are the name's
    /// until a step writes one, and a recurrent model's states at its end, read now, where the pool keeps them (the copy made while group 0's block held the
    /// name); a block one of the steps that may still run writes is read only once they are done. An engine with a ring in 12-bit pages copies them here, as
    /// they are taken (`host_twelve_out`).
    pub(super) fn host_note(&mut self) -> Result<()> {
        if self.host_kv.is_none() {
            return Ok(());
        }
        let leaving = match self.paged.as_mut() {
            Some(pg) => pg.pages.take_leaving(),
            None => return Ok(()),
        };
        if leaving.is_empty() {
            return Ok(());
        }
        if self.host_twelve() {
            return self.host_twelve_out(&leaving);
        }
        self.host_owe(write_order(leaving))
    }

    /// `leaving` (`Pages::take_leaving`'s, or `clean_next`'s: blocks not taken yet) owed to the host, each with its states read now where it has them.
    fn host_owe(&mut self, leaving: Vec<Leaving>) -> Result<()> {
        let states = !self.cuts() && self.pooled();
        let hx = self.host_kv.as_ref().expect("on");
        let ring = |g: usize| 4 + hx.shape.groups[g].1.iter().map(|r| r.1.bytes()).sum::<usize>();
        let mut owed = Vec::with_capacity(leaving.len());
        for l in leaving {
            let mut all = None;
            if states {
                let blk0 = l.blocks.iter().find(|x| x.0 == 0).map(|x| x.1);
                if let Some(i) = blk0.and_then(|b| self.named.lru.find(l.key, b)) {
                    self.host_settled(&l.blocks)?;
                    let mut v = Vec::with_capacity(hx.shape.states.iter().sum());
                    for (j, &n) in hx.shape.states.iter().enumerate() {
                        self.named.bufs[i][j].read_onto(0, n, &mut v)?;
                    }
                    all = Some(v);
                }
            }
            let bytes = HEAD + l.blocks.iter().map(|x| ring(x.0)).sum::<usize>();
            owed.push(Owed { key: l.key, blocks: l.blocks, states: all, bytes });
        }
        hx.q.borrow_mut().owed.extend(owed);
        Ok(())
    }

    /// Before `blocks` are read: the steps that may still run waited for where one of them writes one of the blocks (a named block is never written again, so
    /// one no such step writes holds its bytes now, whatever is queued).
    fn host_settled(&self, blocks: &[(usize, u32)]) -> Result<()> {
        let Some(hx) = &self.host_kv else { return Ok(()) };
        let hot = {
            let q = hx.q.borrow();
            blocks.iter().any(|b| q.written[0].contains(b) || q.written[1].contains(b))
        };
        if hot {
            self.dev.sync()?;
            let mut q = hx.q.borrow_mut();
            q.written[0].clear();
            q.written[1].clear();
        }
        Ok(())
    }

    /// The owed blocks `which` names copied to the host, for the scheduler to keep (`ModelStep::host_spilled`): how many. The copies are the context's
    /// own, not the engine's stream's: they run beside the step it runs, and are complete when this returns.
    fn host_copy(&self, which: Which) -> Result<usize> {
        self.host_copy_of(which, false)
    }

    /// `host_copy`; with `later`, the last blocks read stay in the staging memory until `host_finish` (the caller's step is queued first: `host_window`).
    /// A block a step that may still run writes is copied once that step is done, after the blocks that wait for none: those copies run beside the
    /// step before where it is still on the GPU, as a prompt's pass is when the next one is set up.
    fn host_copy_of(&self, which: Which, later: bool) -> Result<usize> {
        let Some(hx) = &self.host_kv else { return Ok(0) };
        let take = hx.q.borrow_mut().take(which);
        if take.is_empty() {
            return Ok(0);
        }
        let n = take.len();
        let (cool, hot): (Vec<Owed>, Vec<Owed>) = {
            let q = hx.q.borrow();
            take.into_iter().partition(|o| q.cool(o))
        };
        self.host_read(hx, cool, later && hot.is_empty())?;
        if !hot.is_empty() {
            for o in &hot {
                self.host_settled(&o.blocks)?;
            }
            self.host_read(hx, hot, later)?;
        }
        Ok(n)
    }

    /// Owed blocks read from the pools, for `Queue::out` as the host keeps them (`encode`'s bytes). One block: each ring's keys and values read into its
    /// vector, a copy a ring. Several: read together into the staging memory (`host_stage`), as many at a time as it holds, and each then given a
    /// vector of its own (`host_finish`); with `later` the last of them are left there for the caller to finish once its step is queued, so that a
    /// step that waited for its blocks' copy waits for the copy from the GPU alone and not for the computer's memory. The time counted for the rate
    /// is the copies' own (a wait for a step is not what a copy is priced at, or fitted beside a step by).
    fn host_read(&self, hx: &HostKv, mut take: Vec<Owed>, later: bool) -> Result<()> {
        self.host_finish();
        if take.len() < 2 {
            let Some(o) = take.pop() else { return Ok(()) };
            let t = std::time::Instant::now();
            let b = self.host_read_one(&hx.shape, o)?;
            let mut q = hx.q.borrow_mut();
            q.rates.out(b.1.size() as usize, t.elapsed().as_secs_f64());
            q.out.push(b);
            return Ok(());
        }
        let ring_bytes = |o: &Owed| o.blocks.iter().map(|&(g, _)| hx.shape.groups[g].1.iter().map(|r| r.1.bytes()).sum::<usize>()).sum::<usize>();
        let mut rest = take.into_iter().peekable();
        while rest.peek().is_some() {
            let (mut part, mut bytes) = (Vec::new(), 0);
            while let Some(o) = rest.next_if(|o| part.is_empty() || bytes + ring_bytes(o) <= STAGE_BYTES) {
                bytes += ring_bytes(&o);
                part.push(o);
            }
            self.host_stage(hx, part)?;
            if rest.peek().is_some() || !later {
                self.host_finish();
            }
        }
        Ok(())
    }

    /// `take`'s blocks read into the staging memory, complete when this returns: the blocks next to one another in a ring's pool in one copy (`plan_blocks`).
    /// A copy from the GPU costs microseconds whatever it moves, and a block is 16 tokens of each ring: a prompt pass of 2,048 tokens that waited for its
    /// 128 blocks made 7,168 copies of 8 KiB over 28 rings, 37 to 57 ms of every pass after the first of a 6,000-token prompt (measured,
    /// benchmarks/gpu/rtx4080s-long-prompts-2026-12-06). The bytes are the ones a copy a block and a ring gives (`host_read_one`).
    fn host_stage(&self, hx: &HostKv, take: Vec<Owed>) -> Result<()> {
        let t = std::time::Instant::now();
        let held: Vec<(u128, &[(usize, u32)])> = take.iter().map(|o| (o.key, &o.blocks[..])).collect();
        let (reads, blocks, _) = plan_blocks(&hx.shape, &held)?;
        let mut stage = hx.stage.borrow_mut();
        for r in &reads {
            let (buf, off) = if r.values { (&self.vc, self.ring_off[r.ring].1) } else { (&self.kc, self.ring_off[r.ring].0) };
            stage.read(buf, off as usize + r.blk as usize * r.per, r.to, r.blocks * r.per)?;
        }
        stage.done()?;
        let blocks = take.into_iter().zip(blocks).map(|(o, (sections, pieces))| StagedBlock { key: o.key, states: o.states, sections, pieces }).collect();
        *hx.staged.borrow_mut() = Some(Staged { blocks, secs: t.elapsed().as_secs_f64() });
        Ok(())
    }

    /// The blocks read into the staging memory and not taken out of it yet (`host_stage`), each given its own vector, for the scheduler to keep
    /// (`Queue::out`), and their time and bytes counted in the copies' rate. Before the staging memory is read into again, before the scheduler takes
    /// the blocks copied, and beside the step whose set-up left them there (`host_window`).
    pub(super) fn host_finish(&self) {
        let Some(hx) = &self.host_kv else { return };
        let Some(st) = hx.staged.borrow_mut().take() else { return };
        let t = std::time::Instant::now();
        let mut stage = hx.stage.borrow_mut();
        let from = stage.bytes();
        let form = hx.shape.form();
        let made: Vec<(u128, HostBlock)> = st
            .blocks
            .into_iter()
            .map(|b| (b.key, HostBlock { form, bytes: assemble(&hx.shape, b.key, b.sections, &b.pieces, from), states: b.states }))
            .collect();
        let bytes: usize = made.iter().map(|b| b.1.size() as usize).sum();
        let mut q = hx.q.borrow_mut();
        q.out.extend(made);
        q.rates.out(bytes, st.secs + t.elapsed().as_secs_f64());
    }

    /// An owed block as the host keeps it (`encode`'s bytes): each of its groups' section, each bf16 ring's keys and values read from the pools into their place.
    fn host_read_one(&self, shape: &Shape, o: Owed) -> Result<(u128, HostBlock)> {
        let size: usize = o.blocks.iter().map(|&(g, _)| 4 + shape.groups[g].1.iter().map(|r| r.1.bytes()).sum::<usize>()).sum();
        let mut b = Vec::with_capacity(HEAD + size);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&shape.fingerprint);
        b.extend_from_slice(&o.key.to_le_bytes());
        b.extend_from_slice(&(o.blocks.len() as u32).to_le_bytes());
        for &(g, blk) in &o.blocks {
            b.extend_from_slice(&(g as u32).to_le_bytes());
            for &(r, form) in &shape.groups[g].1 {
                let RingForm::Bf16 { per, values } = form else {
                    return Err(Error(format!("ring {r} of group {g} is in 12-bit pages, whose blocks are copied as they are taken")));
                };
                let (ko, vo) = self.ring_off[r];
                self.kc.read_onto(ko as usize + blk as usize * per, per, &mut b)?;
                if values {
                    self.vc.read_onto(vo as usize + blk as usize * per, per, &mut b)?;
                }
            }
        }
        Ok((o.key, HostBlock { form: shape.form(), bytes: b, states: o.states }))
    }

    /// Everything owed copied to the host now, with the named blocks the pools let go since the last call: before a write that is no step's (a shared start's
    /// block copied, a swap's copy back, the 12-bit pools' pages cleared), which may write any block taken.
    pub(super) fn host_out(&mut self) -> Result<()> {
        self.host_note()?;
        self.host_copy(Which::All).map(|_| ())
    }

    /// `ModelStep::host_settle`: the owed blocks named among `keys` that the pools no longer hold by name copied to the host now (a prompt that begins with
    /// them is being let in, and finds on the host only what is there). One the pools still hold by its name, owed because it is copied ahead, is found
    /// there, and the prompt does not wait for its copy.
    pub(super) fn host_settle_of(&mut self, keys: &[u128]) -> Result<()> {
        self.host_note()?;
        let (Some(hx), Some(pg)) = (&self.host_kv, &self.paged) else { return Ok(()) };
        let left: Vec<u128> = {
            let q = hx.q.borrow();
            let gone = |o: &&Owed| keys.contains(&o.key) && o.blocks.iter().any(|&(g, b)| pg.pages.named(g, o.key) != Some(b));
            q.owed.iter().filter(gone).map(|o| o.key).collect()
        };
        self.host_copy(Which::Keys(&left)).map(|_| ())
    }

    /// Before a step that writes `writes` (each a sequence's slot, its first token written and how many: a decode row one, a prompt's chunk its tokens;
    /// `last`: one of the chunks ends its prompt, whose first token the step gives): the owed blocks it writes copied to the host first, the blocks it writes
    /// remembered for as long as it may run, and the copies it may make beside its work set (`host_window`): each begun only where it is expected to end
    /// (its bytes at the rate the copies have gone at) within the step's share of what such steps have taken on this GPU, DECODE_FIT of a decode step and
    /// PASS_FIT of a pass of prompts; one copy beside a step of a kind not timed yet; and none beside a step that gives a prompt's first token: what a
    /// copy beside it could add to that token's time is the whole of what the tier may cost.
    ///
    /// Where the step has time to spare past what is owed, it is given blocks to copy ahead (`host_ahead_owed`), so that the next prompt's first pass, which
    /// has no step to run beside, takes blocks the host has already.
    pub(super) fn host_before(&mut self, writes: &[(usize, usize, usize)], last: bool) -> Result<()> {
        if self.host_kv.is_none() {
            return Ok(());
        }
        self.host_note()?;
        self.host_timed()?;
        let Some(pg) = self.paged.as_ref() else { return Ok(()) };
        let w = step_blocks(&pg.pages, writes);
        // (the blocks this step waits for: out of the GPU's memory before it is queued, and into vectors of their own beside its work, `host_window`)
        let waited = self.host_copy_of(Which::Blocks(&w), true)?;
        let tokens: usize = writes.iter().map(|x| x.2).sum();
        let decode = writes.iter().all(|x| x.2 == 1);
        let (most, spare) = {
            let q = self.host_kv.as_mut().expect("on").q.get_mut();
            q.waited += waited as u64;
            q.until = if decode { DECODE_FIT * q.step_secs } else { PASS_FIT * q.tok_secs * tokens as f64 };
            let most = match (decode, last) {
                (false, true) => 0,
                _ if q.until > 0.0 && q.rates.out_rate().is_some() => {
                    if decode {
                        DECODE_MOST
                    } else {
                        2 * tokens.div_ceil(BLOCK)
                    }
                }
                _ => 1,
            };
            // (the time left beside the step after what is owed already: None where nothing is timed yet, and one block is copied ahead)
            let owed: f64 = q.owed.iter().filter_map(|o| q.takes(o.bytes)).sum();
            (most, if most == 0 || q.owed.len() >= most { Some(0.0) } else { (q.until > 0.0).then_some(q.until - owed) })
        };
        if !self.host_twelve() && spare.is_none_or(|s| s > 0.0) {
            self.host_ahead_owed(most, spare)?;
        }
        let (s, hx) = (self.dev.stream, self.host_kv.as_mut().expect("on"));
        let q = hx.q.get_mut();
        q.written.swap(0, 1);
        q.written[0] = w;
        (q.armed, q.window) = (true, most);
        if let Some((began, _)) = &hx.events {
            began.record(s)?;
            q.timed = Some(if decode { 0 } else { tokens });
        }
        Ok(())
    }

    /// Blocks no step is about to write noted as owed to the host ahead of their going, for the step being set up to copy beside its work: until `most`
    /// are owed, and no more than are expected to be copied in `spare` seconds (None, nothing being timed yet: one). They are the blocks the next prompt's
    /// first pass would take, a pass's of each group and one more (`Pages::clean_next`): past a group's free blocks, its oldest named ones no one holds,
    /// then the ends of the sequences that give theirs up next (`ModelStep::host_ahead`); the group whose blocks are the most bytes first, then the next
    /// (a first pass that takes a block not copied waits for its bytes: Gemma 4's sliding layers' blocks are five times its full layers').
    fn host_ahead_owed(&mut self, most: usize, spare: Option<f64>) -> Result<()> {
        let need = self.chunk / BLOCK + 1;
        let (slots, want) = {
            let hx = self.host_kv.as_ref().expect("on");
            let q = hx.q.borrow();
            let left = most.saturating_sub(q.owed.len());
            let want = match (spare, q.takes(hx.shape.block_bytes())) {
                (None, _) => left.min(1),
                (Some(r), Some(one)) if r > 0.0 => left.min((r / one).ceil() as usize),
                _ => 0,
            };
            (q.ahead.clone(), want)
        };
        if want == 0 {
            return Ok(());
        }
        let first = {
            let groups = &self.host_kv.as_ref().expect("on").shape.groups;
            let mut order: Vec<usize> = (0..groups.len()).collect();
            order.sort_by_key(|&g| std::cmp::Reverse(groups[g].1.iter().map(|r| r.1.bytes()).sum::<usize>()));
            order
        };
        let told = self.paged.as_mut().expect("paged").pages.clean_next(&slots, want, need, &first);
        if told.is_empty() {
            return Ok(());
        }
        self.host_owe(told)
    }

    /// The GPU's time of the last step, where its events are recorded and done: a decode step's, or a prompt's token's in a pass, each the mean of the
    /// last few (what a copy beside the next such step is weighed against: `host_spare`).
    fn host_timed(&mut self) -> Result<()> {
        let Some(hx) = self.host_kv.as_mut() else { return Ok(()) };
        let (q, Some((began, ended))) = (hx.q.get_mut(), &hx.events) else { return Ok(()) };
        let Some(tokens) = q.timed.take().filter(|_| !q.armed) else { return Ok(()) };
        if !ended.done()? {
            return Ok(());
        }
        let secs = ended.since(began)? as f64 * 1e-3;
        if secs > 0.0 {
            let mean = |was: f64, now: f64| if was > 0.0 { 0.75 * was + 0.25 * now } else { now };
            match tokens {
                0 => q.step_secs = mean(q.step_secs, secs),
                n => q.tok_secs = mean(q.tok_secs, secs / n as f64),
            }
        }
        Ok(())
    }

    /// A step's work is queued and the host is about to wait for it, or to go on beside it: its end marked on the stream, and the copies the step may make
    /// beside its work (`host_before`) made now, while the engine's stream runs it (`host_spare`). Once a step.
    pub(super) fn host_window(&self) -> Result<()> {
        let Some(hx) = &self.host_kv else { return Ok(()) };
        let most = {
            let mut q = hx.q.borrow_mut();
            if !std::mem::take(&mut q.armed) {
                drop(q);
                self.host_finish();
                return Ok(());
            }
            q.began = Some(std::time::Instant::now());
            std::mem::take(&mut q.window)
        };
        if let Some((_, ended)) = &hx.events {
            ended.record(self.dev.stream)?;
        }
        // (the blocks the step's set-up read out of the GPU's memory and left in the staging memory: into their vectors now, beside the step's work)
        self.host_finish();
        if hx.events.is_none() {
            return Ok(());
        }
        self.host_spare(most)
    }

    /// Up to `most` owed blocks copied to the host, the first noted first, up to SPARE_BLOCKS at a time for as long as the engine's stream is still running the last step
    /// queued (its event) and the copy is expected to end before the step does (its bytes at the rate the copies have gone at, within the step's share of
    /// what such steps have taken: `Queue::until`; a step of a kind not timed yet is run beside until it is done): a copy made then costs the request
    /// nothing, and one made after the step is done would be the GPU idle.
    pub(super) fn host_spare(&self, most: usize) -> Result<()> {
        let Some(hx) = &self.host_kv else { return Ok(()) };
        let Some((_, ended)) = &hx.events else { return Ok(()) };
        let mut left = most;
        while left > 0 {
            // (the first owed blocks that are together expected to end in time, SPARE_BLOCKS at most: one copy of each ring's runs of them. A block the
            // step itself writes, or opens at its end, is not among them: its copy would wait for the step, and with it every copy behind it; the step
            // that writes it next copies it first, when this one is done)
            let n = {
                let q = hx.q.borrow();
                let spent = q.began.map(|t| t.elapsed().as_secs_f64());
                spare_fit(
                    q.owed.iter().filter(|o| q.cool(o)).take(left.min(SPARE_BLOCKS)).map(|o| q.takes(o.bytes).unwrap_or(0.0)),
                    spent.filter(|_| q.until > 0.0).map(|s| q.until - s),
                )
            };
            if n == 0 || ended.done()? {
                break;
            }
            self.host_copy(Which::Cool(n))?;
            left -= n;
        }
        Ok(())
    }

    /// `ModelStep::host_ahead`: the sequences in `slots` give their blocks up next, the first first (finished ones kept in their slots, then those writing
    /// their replies): the ends of the first of them are copied ahead beside the steps (`host_ahead_owed`, `Pages::clean_next`).
    pub(super) fn host_ahead_of(&mut self, slots: &[i32]) {
        if let Some(hx) = self.host_kv.as_mut() {
            hx.q.get_mut().ahead = slots.iter().take(AHEAD_SLOTS).map(|&s| s as usize).collect();
        }
    }

    /// `ModelStep::host_dropped`: the host tier let the blocks named `keys` go: the pools' blocks of those names are copied again when they leave.
    pub(super) fn host_dropped_of(&mut self, keys: &[u128]) {
        if let (Some(_), Some(pg)) = (&self.host_kv, self.paged.as_mut()) {
            pg.pages.host_dropped(keys);
        }
    }

    /// `ModelStep::host_price`: what copying back the start of `tokens` tokens named `keys` moves (`host_reach` gave `tokens`): the bytes copied back, each
    /// entry the pools lack its group's rings', and the bytes copied to the host first, the blocks the copies would take the place of (`Pages::displaced`:
    /// each such name's rings in every group that would go with it).
    pub(super) fn host_price_of(&self, keys: &[u128], tokens: usize) -> Option<(usize, usize)> {
        let (hx, pg) = (self.host_kv.as_ref()?, self.paged.as_ref()?);
        let ring = |g: usize| hx.shape.groups[g].1.iter().map(|r| r.1.bytes()).sum::<usize>();
        let lacks = pg.pages.lacks(keys, (tokens / BLOCK).min(keys.len()), self.chunk);
        let mut takes = vec![0usize; pg.pages.groups()];
        lacks.iter().for_each(|l| takes[l.group] += 1);
        let back = lacks.iter().map(|l| ring(l.group)).sum();
        let (names, short) = pg.pages.displaced(&takes, &hx.q.borrow().ahead);
        let out: usize = names.iter().map(|&(_, m)| HEAD + (0..takes.len()).filter(|g| m & (1 << g) != 0).map(|g| 4 + ring(g)).sum::<usize>()).sum();
        // (and the blocks a group is short of even with those of the sequences known to give theirs up next: priced as going to the host)
        let kept: usize = short.iter().enumerate().map(|(g, &n)| n * (4 + ring(g))).sum();
        Some((back, out + kept))
    }

    /// `host_note` of an engine with a ring in 12-bit pages: the leaving blocks copied to the host now, before the step that writes a block taken, which is
    /// the step after this (every growth's tables are copied before its step: `fence_wait`). A group whose 12-bit page of the block is void goes without it.
    fn host_twelve_out(&mut self, leaving: &[Leaving]) -> Result<()> {
        // (the steps queued are done: none of them writes these blocks, a named block being never written and a taken one only by a step after this; what
        // they wrote is read)
        self.dev.sync()?;
        let t = std::time::Instant::now();
        let images = self.host_images(leaving)?;
        let shape = &self.host_kv.as_ref().expect("on").shape;
        let mut made = Vec::with_capacity(leaving.len());
        for l in leaving {
            let mut sections = Vec::new();
            'group: for &(g, blk) in &l.blocks {
                let mut rings = Vec::with_capacity(shape.groups[g].1.len());
                for &(r, form) in &shape.groups[g].1 {
                    match form {
                        RingForm::Bf16 { per, values } => {
                            let (ko, vo) = self.ring_off[r];
                            let mut v = vec![0u8; per * (1 + values as usize)];
                            self.kc.read(ko as usize + blk as usize * per, &mut v[..per])?;
                            if values {
                                self.vc.read(vo as usize + blk as usize * per, &mut v[per..])?;
                            }
                            rings.push(v);
                        }
                        RingForm::Twelve { .. } => match images.iter().find(|x| x.0 == r && x.1 == blk).and_then(|x| compact(&x.2, form)) {
                            Some(c) => rings.push(c),
                            None => continue 'group,
                        },
                    }
                }
                sections.push((g, rings));
            }
            // (a recurrent model's states at the block's end, where the pool keeps them: the copy made while group 0's block held the name)
            let mut states = None;
            if !self.cuts() && self.pooled() {
                let blk0 = l.blocks.iter().find(|x| x.0 == 0).map(|x| x.1);
                if let Some(i) = blk0.and_then(|b| self.named.lru.find(l.key, b)) {
                    let mut all = Vec::with_capacity(shape.states.iter().sum());
                    for (j, &n) in shape.states.iter().enumerate() {
                        let mut v = vec![0u8; n];
                        self.named.bufs[i][j].read(0, &mut v)?;
                        all.extend(v);
                    }
                    states = Some(all);
                }
            }
            if !sections.is_empty() {
                made.push((l.key, encode(shape, l.key, &sections, states)));
            }
        }
        let q = self.host_kv.as_mut().expect("on").q.get_mut();
        q.rates.out(made.iter().map(|b| b.1.size() as usize).sum(), t.elapsed().as_secs_f64());
        q.out.extend(made);
        Ok(())
    }

    /// The 12-bit pages of the leaving blocks, every ring that has them, as `Lib::kv_save` images them: (ring, block, image). The steps before are waited for.
    fn host_images(&self, leaving: &[Leaving]) -> Result<Vec<(usize, u32, Vec<u8>)>> {
        let mut out = Vec::new();
        let Some(lx) = &self.lossless else { return Ok(out) };
        for (r, rp) in lx.rings.iter().enumerate() {
            let Some(rp) = rp else { continue };
            let mut list: Vec<i32> = leaving.iter().flat_map(|l| &l.blocks).filter(|x| x.0 == rp.group).map(|x| x.1 as i32).collect();
            list.sort_unstable();
            list.dedup();
            if list.is_empty() {
                continue;
            }
            let n = list.len();
            if list.iter().any(|&b| b <= 0 || b as usize >= rp.blocks) {
                return Err(Error(format!("a leaving block of ring {r} outside its pool of {} blocks: {list:?}", rp.blocks)));
            }
            let (pages, img, moved) = (Buf::new(4 * n)?, Buf::zeroed(n * rp.image)?, Buf::zeroed(4 * n)?);
            pages.write(0, &list)?;
            // SAFETY: the ring's pool and its escape and raw pools (its geometry's), its pages read, not changed; `pages` holds n int32 block numbers within the pool
            // (checked above), `img` n images' room (kv_image_bytes each: a multiple of 16, on the allocation's 256-byte line), `moved` n uint32; all three live until
            // the stream is waited for below, before they are read and dropped.
            unsafe { self.lib.kv_save(&rp.geom, rp.pool.ptr, rp.blocks as i64, pages.ptr, n as i64, rp.layer, img.ptr, moved.ptr, self.dev.stream)? };
            self.dev.sync()?;
            let mut all = vec![0u8; n * rp.image];
            img.read(0, &mut all)?;
            for (j, &b) in list.iter().enumerate() {
                out.push((r, b as u32, all[j * rp.image..(j + 1) * rp.image].to_vec()));
            }
        }
        Ok(out)
    }

    /// `ModelStep::host_reach`: the tokens of the start named `keys` the pools hold by name with the blocks `host` holds copied back (a recurrent model's to the
    /// newest boundary whose states are kept on the GPU or with the host's block that ends there), and the indices of the names whose blocks are to be copied back
    /// (those a group lacks by name, and the boundary's where its states come from the host). A block of the host that does not read as this engine's is none.
    pub(super) fn host_reach_of<'a>(&self, keys: &[u128], host: &dyn Fn(u128) -> Option<&'a HostBlock>) -> (usize, Vec<usize>) {
        let (Some(hx), Some(pg)) = (&self.host_kv, &self.paged) else { return (0, Vec::new()) };
        if keys.is_empty() || !ModelStep::shares_starts(self) {
            return (0, Vec::new());
        }
        let held: Vec<(u64, bool)> =
            keys.iter().map(|&k| host(k).and_then(|b| decode(&hx.shape, k, b).ok()).map_or((0, false), |d| (d.groups(), d.states.is_some()))).collect();
        let has = |g: usize, i: usize| held[i].0 & (1 << g) != 0 || pg.pages.named(g, keys[i]).is_some();
        let n = if self.cuts() {
            pg.pages.fit_by(keys, self.chunk, has)
        } else {
            let kept = |j: usize| self.kept_copy(keys, j).is_some() || held[j - 1].1;
            super::snaps::hit(keys, self.named.every, BLOCK, kept, |j| pg.pages.fit_by(&keys[..j], self.chunk, has)) / BLOCK
        };
        if n == 0 {
            return (0, Vec::new());
        }
        let mut want: Vec<usize> = pg.pages.lacks(keys, n, self.chunk).into_iter().map(|l| l.key).collect();
        if !self.cuts() && self.kept_copy(keys, n).is_none() {
            want.push(n - 1);
        }
        want.sort_unstable();
        want.dedup();
        (n * BLOCK, want)
    }

    /// `ModelStep::adopt_host`: the empty slot `t` given the start named `keys` that the pools hold by name with `blocks` (the host tier's, `host_reach`'s) copied
    /// back: the tokens it holds. Every block given is read whole as this engine's first (one that is not is refused in words, before anything changes). The
    /// blocks the copies take are written here: what is owed of them goes to the host first; the blocks copied back are the host's still, and are not copied
    /// out again when they leave (`Pages::sent`). Where
    /// the copies reach no further than the pools hold, the start the pools hold is taken as `adopt` takes it. None, the slot empty as it was: the pools have no
    /// room for the copies now (a block for each a group lacks, free or named and held by no one; a 12-bit page's slab and chunks): what a kept sequence holds is
    /// not to take until its slot is emptied, which is the scheduler's to do before it asks again.
    pub(super) fn adopt_host_of(&mut self, t: usize, keys: &[u128], blocks: &[(u128, Arc<HostBlock>)]) -> Result<Option<usize>> {
        let alone = |e: &mut Dyn| ModelStep::adopt(e, t as i32, keys).map(Some);
        let Some(hx) = &self.host_kv else { return alone(self) };
        if !ModelStep::shares_starts(self) || self.seq_n(t) != 0 {
            return alone(self);
        }
        let shape = hx.shape.clone();
        let mut read = Vec::with_capacity(blocks.len());
        for (k, b) in blocks {
            read.push((*k, decode(&shape, *k, b).map_err(|e| Error(format!("the host tier's block {k:032x}: {e}")))?));
        }
        let find = |k: u128| blocks.iter().find(|x| x.0 == k).map(|x| &*x.1);
        let (to, want) = self.host_reach_of(keys, &find);
        if to <= ModelStep::held_by_name(self, keys) || want.iter().any(|&i| find(keys[i]).is_none()) {
            return alone(self);
        }
        self.settle_slot(t)?;
        let (n, chunk) = (to / BLOCK, self.chunk);
        let pg = self.paged.as_mut().expect("paged");
        let lacks = pg.pages.lacks(keys, n, chunk);
        if !pg.pages.hold_named(t, keys, n, chunk) {
            return alone(self);
        }
        // (from here the slot holds blocks: whatever fails, it is emptied before the error is said, and no block has a name it does not hold the bytes of)
        let room = match self.host_fits(&shape, t, keys, &lacks, &read) {
            Ok(fits) => fits,
            Err(e) => return Err(self.host_undo(t, e)),
        };
        let pg = self.paged.as_mut().expect("paged");
        if !room || !pg.pages.can_take(&lacks) {
            pg.pages.release(t);
            self.upload_tables(t)?;
            return Ok(None);
        }
        let Some(fresh) = pg.pages.take_blank(t, keys, &lacks) else {
            pg.pages.release(t);
            self.upload_tables(t)?;
            return alone(self);
        };
        match self.host_fill(&shape, t, keys, n, &fresh, &read) {
            Ok(()) => Ok(Some(n * BLOCK)),
            Err(e) => {
                // (nor are the states that came with them anyone's: a copy that landed in part has the name of a block that holds no one's bytes)
                let own = fresh.iter().find(|x| x.0 == 0 && x.2 == n - 1).and_then(|x| self.named.lru.find(keys[n - 1], x.1));
                own.into_iter().for_each(|i| self.named.lru.let_go(i));
                Err(self.host_undo(t, e))
            }
        }
    }

    /// Whether the 12-bit pages have a slab for each raw page of `lacks` and a chunk for each a page holds, beside what the step's growths have promised, as a
    /// swap's copy back is let in (`pages::Ledger`); true where no ring is in 12-bit pages.
    fn host_fits(&mut self, shape: &Shape, t: usize, keys: &[u128], lacks: &[Lack], read: &[(u128, Decoded)]) -> Result<bool> {
        let need = self.host_need(shape, keys, lacks, read);
        let (Some((slabs, chunks)), Some(lx)) = (need, self.lossless.as_mut()) else { return Ok(true) };
        let mut ledger = std::mem::take(&mut lx.ledger);
        let fits = ledger.copy_back(&mut super::kvpages::Gpu(self, None), t, &slabs, chunks);
        self.lossless.as_mut().expect("12-bit pages").ledger = ledger;
        fits
    }

    /// `adopt_host_of`'s blocks `fresh` filled (`host_load`) once what they held has gone to the host, slot `t` made as long as the start's `n` blocks, and, all of it
    /// complete on the GPU, the blocks given their names. Err: some of it failed, no block has a name, and the slot is to be emptied (`host_undo`).
    fn host_fill(&mut self, shape: &Shape, t: usize, keys: &[u128], n: usize, fresh: &[(usize, u32, usize)], read: &[(u128, Decoded)]) -> Result<()> {
        // (the blocks taken from names no one held go to the host before they are written: those owed among the blocks the copies take)
        let mut taken: Vec<(usize, u32)> = fresh.iter().map(|x| (x.0, x.1)).collect();
        taken.sort_unstable();
        self.host_note()?;
        self.host_copy(Which::Blocks(&taken))?;
        fault(Fault::BeforeCopy)?;
        let began = std::time::Instant::now();
        let loaded = self.host_load(shape, t, keys, n, fresh, read)?;
        self.set_seq_n(t, n * BLOCK);
        fault(Fault::AfterCopy)?;
        self.dev.sync()?;
        let secs = began.elapsed().as_secs_f64();
        self.paged.as_mut().expect("paged").pages.landed(keys, fresh);
        if let Some(hx) = self.host_kv.as_mut() {
            hx.q.get_mut().rates.back(loaded, secs);
        }
        self.upload_tables(t)
    }

    /// Slot `t`, whose copy back from the host failed with `e`, emptied: the blocks it took are free again, without a name, once whatever of the copy was begun is
    /// done with them. What fails here too is left to the scheduler, which empties every slot after a step's error.
    fn host_undo(&mut self, t: usize, e: Error) -> Error {
        let _ = self.kc.writes_done();
        let _ = self.dev.sync();
        let _ = ModelStep::release(self, &[t as i32]);
        e
    }

    /// The slabs (of each raw pool) and the escape chunks the 12-bit pages of `lacks` take as they load, from their blocks' bytes: None where no ring is in 12-bit pages.
    fn host_need(&self, shape: &Shape, keys: &[u128], lacks: &[Lack], read: &[(u128, Decoded)]) -> Option<(Vec<i64>, i64)> {
        let lx = self.lossless.as_ref()?;
        let (mut slabs, mut chunks) = (vec![0i64; lx.raw_pools.len()], 0i64);
        for l in lacks {
            let Some(sec) = read.iter().find(|x| x.0 == keys[l.key]).and_then(|x| x.1.section(l.group)) else { continue };
            for (j, &(r, form)) in shape.groups[l.group].1.iter().enumerate() {
                let (raw, c) = takes(sec[j], form);
                match (raw, lx.ring_raw.get(r).copied().flatten()) {
                    (true, Some(p)) => slabs[p] += 1,
                    _ => chunks += c as i64,
                }
            }
        }
        Some((slabs, chunks))
    }

    /// The host's bytes of the blocks `fresh` ((group, block, index of its name)) copied into them, which slot `t` holds by those names: each bf16 ring's keys and
    /// values, each 12-bit ring's pages loaded with chunks and slabs lent anew (`Lib::kv_load`); and a recurrent model's states at the start's end of `n` blocks,
    /// from the pool where it keeps them, else from the host's block into the pool, then into the slot. The bytes copied.
    fn host_load(&mut self, shape: &Shape, t: usize, keys: &[u128], n: usize, fresh: &[(usize, u32, usize)], read: &[(u128, Decoded)]) -> Result<usize> {
        // (the steps queued and the swap's copies are done: the blocks taken are no one's, and a copy out that read one has read it)
        self.dev.sync()?;
        self.swap_sync()?;
        let section = |g: usize, i: usize| -> Result<&[&[u8]]> {
            read.iter()
                .find(|x| x.0 == keys[i])
                .and_then(|x| x.1.section(g))
                .ok_or_else(|| Error(format!("the host tier's block {:032x} has no section of group {g}", keys[i])))
        };
        let mut twelve: Vec<(usize, Vec<i32>, Vec<u8>)> = Vec::new();
        let mut bytes = 0;
        for &(g, blk, i) in fresh {
            let sec = section(g, i)?;
            for (j, &(r, form)) in shape.groups[g].1.iter().enumerate() {
                match form {
                    RingForm::Bf16 { per, values } => {
                        // (a ring's part of a block is a small copy of pageable memory, which the driver may return from before it is on the device: all of
                        // them are waited for once, below)
                        let (ko, vo) = self.ring_off[r];
                        self.kc.write_later(ko as usize + blk as usize * per, &sec[j][..per])?;
                        if values {
                            self.vc.write_later(vo as usize + blk as usize * per, &sec[j][per..])?;
                        }
                        bytes += sec[j].len();
                    }
                    RingForm::Twelve { image, .. } => {
                        bytes += sec[j].len();
                        let at = match twelve.iter().position(|x| x.0 == r) {
                            Some(at) => at,
                            None => {
                                twelve.push((r, Vec::new(), Vec::new()));
                                twelve.len() - 1
                            }
                        };
                        twelve[at].1.push(blk as i32);
                        twelve[at].2.extend(expand(sec[j], image));
                    }
                }
            }
        }
        self.kc.writes_done()?;
        if let Some(lx) = &self.lossless {
            for (r, dst, images) in &twelve {
                let rp = lx.rings[*r].as_ref().ok_or_else(|| Error(format!("ring {r} has no 12-bit pages")))?;
                if images.len() != dst.len() * rp.image || dst.iter().any(|&b| b <= 0 || b as usize >= rp.blocks) {
                    return Err(Error(format!("ring {r}: {} bytes of images for {} blocks of {:?}", images.len(), dst.len(), dst)));
                }
                let (img, list) = (Buf::new(images.len())?, Buf::new(4 * dst.len())?);
                img.write(0, images)?;
                list.write(0, dst)?;
                // SAFETY: the ring's pool and its escape and raw pools (its geometry's), and its group's status; `img` holds dst.len() images of the ring's form
                // (checked above: kv_image_bytes each, a multiple of 16, on the allocation's 256-byte line), `list` as many int32 blocks within the pool (checked
                // above), each taken for this slot (`take_blank`), which no step reads or writes until the slot's tables are copied after this; both live until the
                // stream is waited for below.
                unsafe {
                    self.lib.kv_load(
                        &rp.geom,
                        img.ptr,
                        list.ptr,
                        dst.len() as i64,
                        rp.pool.ptr,
                        rp.blocks as i64,
                        rp.layer,
                        lx.status[rp.group].ptr,
                        super::kvpages::RING,
                        self.dev.stream,
                    )?
                };
                self.dev.sync()?;
            }
        } else if !twelve.is_empty() {
            return Err(Error("a 12-bit page copied back to an engine with no 12-bit pages".into()));
        }
        if !self.cuts() {
            let key = keys[n - 1];
            let i = match self.kept_copy(keys, n) {
                Some(i) => i,
                None => {
                    let what = |w: &str| Error(format!("the host tier's block {key:032x}: {w}"));
                    let states = read.iter().find(|x| x.0 == key).and_then(|x| x.1.states.as_ref()).ok_or_else(|| what("no states at its end"))?;
                    // (the block of group 0 that ends there: one just copied back, which has its name once all of this has landed, or one the pools hold by name)
                    let own = fresh.iter().find(|x| x.0 == 0 && x.2 == n - 1).map(|x| x.1);
                    let blk0 = own.or_else(|| self.paged.as_ref().and_then(|pg| pg.pages.named(0, key))).ok_or_else(|| what("no block of group 0 is its"))?;
                    let i = self.named.lru.renew(key, blk0).ok_or_else(|| what("no copy of the pool of states takes it"))?;
                    let spoiled = asked(Fault::SpoiledStates);
                    self.fill_copy(i, |e, i| {
                        states.iter().enumerate().try_for_each(|(j, s)| if spoiled { e.named.bufs[i][j].zero() } else { e.named.bufs[i][j].write(0, s) })
                    })?;
                    i
                }
            };
            let to = self.part_of(t, 0, 0, 0)?.states;
            for (j, &dst) in to.iter().enumerate() {
                // SAFETY: a kept copy's buffer and the sequence's state, of the state's bytes.
                unsafe { copy_d2d_async(dst, self.named.bufs[i][j].ptr, self.states[j].bytes, self.dev.stream)? };
            }
            self.named.lru.touch(i);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::super::pages::{Pages, BLOCK};
    use super::*;
    use crate::kv_host::{HostPages, Part};
    use std::collections::HashMap;

    /// The blocks of one copy to the host are read a run at a time: the blocks next to one another in the pool together, in the pool's order whatever
    /// the order they were owed in, each still going to its own place; a run is `most` blocks at most, a gap or a block named twice begins another.
    #[test]
    fn blocks_next_to_one_another_are_one_run() {
        let at = |blk: u32, out: usize| Place { blk, out, at: 44 + 8 * out };
        let blks = |r: &[Vec<Place>]| -> Vec<Vec<u32>> { r.iter().map(|x| x.iter().map(|p| p.blk).collect()).collect() };
        // (owed out of order, a gap after 5, and 9 alone)
        let r = runs(vec![at(5, 0), at(3, 1), at(4, 2), at(9, 3), at(7, 4), at(8, 5)], 64);
        assert_eq!(blks(&r), vec![vec![3, 4, 5], vec![7, 8, 9]]);
        assert_eq!(r[0].iter().map(|p| (p.out, p.at)).collect::<Vec<_>>(), vec![(1, 52), (2, 60), (0, 44)]);
        // (128 blocks in a row, the 2,048 tokens of a pass: one run; in runs of 50 at most, three)
        let row: Vec<Place> = (0..128).map(|b| at(100 + b, b as usize)).collect();
        assert_eq!(runs(row.clone(), 4096).len(), 1);
        assert_eq!(runs(row.clone(), 50).iter().map(Vec::len).collect::<Vec<_>>(), vec![50, 50, 28]);
        // (every place is in exactly one run, whatever the bound; a bound of 0 is one block a run)
        for most in [0, 1, 7, 128] {
            let mut seen: Vec<Place> = runs(row.clone(), most).into_iter().flatten().collect();
            seen.sort_by_key(|p| p.blk);
            assert_eq!(seen, row, "most {most}");
        }
        assert_eq!(runs(row, 0).len(), 128);
        // (a block named twice is two runs, and nothing: no run)
        assert_eq!(blks(&runs(vec![at(6, 0), at(6, 1), at(7, 2)], 64)), vec![vec![6], vec![6, 7]]);
        assert!(runs(Vec::new(), 64).is_empty());
        // (the last block of the pool: no block after it)
        assert_eq!(blks(&runs(vec![at(u32::MAX, 0), at(u32::MAX - 1, 1)], 64)), vec![vec![u32::MAX - 1, u32::MAX]]);
    }

    /// A KV file's bytes a token against the plan's KV bytes a token (#594), for a plain-attention model in bf16 pages: the file holds each block as the host
    /// tier does (`encode`), so the plan's bytes and the file's differ only by the file's and the blocks' heads, the token ids and the names: under 5% from
    /// one block on, and under 0.1% at a thousand tokens. (Not held here: 12-bit pages, whose page bytes are what the GPU's compression made, and a save
    /// from a real model's GPU pages.)
    #[test]
    fn a_kv_file_holds_the_plans_kv_bytes_a_token() {
        use crate::server::kvfile::{write_bytes, Block, Header, KvFile};
        // (an 8B-class plain-attention model: 32 layers of 8 KV heads of 128 channels)
        let cfg = crate::weights::Config {
            hidden: 4096,
            layers: 32,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 14336,
            vocab: 128256,
            eps: 1e-5,
            rope_theta: 5e5,
            max_pos: 131072,
            tie: false,
            eos: vec![2],
        };
        let plan = crate::plan::sizing::kv_per_token(&cfg, false) as f64;
        let per = cfg.kv_heads * cfg.head_dim * 2 * BLOCK;
        let shape = Shape {
            fingerprint: fingerprint(&[b"plain attention"]),
            groups: vec![(1, (0..cfg.layers).map(|r| (r, RingForm::Bf16 { per, values: true })).collect())],
            states: Vec::new(),
        };
        let header = Header {
            model: "org/plain-attention-8b".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            level: "penguin".into(),
            engine: "0".repeat(32),
            form: "bf16".into(),
            block_tokens: BLOCK as u32,
            scope: "0".repeat(32),
            saved_at: 1_765_000_000,
        };
        for n in [1usize, 4, 64] {
            let blocks: Vec<Block> = (0..n as u128)
                .map(|key| {
                    let b = encode(&shape, key, &[(0, (0..cfg.layers).map(|_| vec![7u8; 2 * per]).collect())], None);
                    assert_eq!(b.bytes.len(), shape.block_bytes(), "a block as the tier prices it");
                    Block { key, bytes: b.bytes, states: None }
                })
                .collect();
            let file = KvFile { header: header.clone(), tokens: vec![1; n * BLOCK], blocks };
            let per_token = write_bytes(&file).len() as f64 / (n * BLOCK) as f64;
            let off = (per_token - plan).abs() / plan;
            assert!(off < 0.05, "{n} blocks: {per_token:.0} bytes a token against the plan's {plan}");
            if n == 64 {
                assert!(off < 0.001, "{n} blocks: {per_token:.1} against {plan}");
            }
        }
    }

    /// Several blocks are read together and each is then the bytes a copy of it alone gives (`encode`'s, a bf16 ring's keys then its values): the blocks
    /// next to one another in a ring's pool one copy, the copies one after another in the staging memory, a block that holds one group alone among
    /// blocks that hold both.
    #[test]
    fn blocks_read_together_are_the_bytes_of_each_read_alone() {
        let s = Shape {
            fingerprint: fingerprint(&[b"together"]),
            groups: vec![
                (1, vec![(0, RingForm::Bf16 { per: 8, values: true }), (1, RingForm::Bf16 { per: 6, values: false })]),
                (1, vec![(2, RingForm::Bf16 { per: 4, values: true })]),
            ],
            states: Vec::new(),
        };
        // (the made-up GPU: a ring's keys and its values, each byte its ring's, its side's, its block's and its place's)
        let pool = |ring: usize, values: bool, blk: u32, per: usize| -> Vec<u8> {
            (0..per).map(|i| (ring * 97 + values as usize * 53 + blk as usize * 13 + i * 7) as u8).collect()
        };
        let take: Vec<(u128, Vec<(usize, u32)>)> =
            vec![(11, vec![(0, 5), (1, 9)]), (12, vec![(0, 6), (1, 3)]), (13, vec![(1, 4)]), (14, vec![(0, 8)]), (15, vec![(0, 7), (1, 10)])];
        let held: Vec<(u128, &[(usize, u32)])> = take.iter().map(|(k, b)| (*k, &b[..])).collect();
        let (reads, blocks, bytes) = plan_blocks(&s, &held).unwrap();
        // (ring 0, keys then values: blocks 5 to 8 in a row; ring 1's the same; ring 2's: 3 and 4, then 9 and 10)
        let of = |ring: usize, values: bool| -> Vec<(u32, usize)> {
            reads.iter().filter(|r| r.ring == ring && r.values == values).map(|r| (r.blk, r.blocks)).collect()
        };
        assert_eq!((of(0, false), of(0, true), of(1, false)), (vec![(5, 4)], vec![(5, 4)], vec![(5, 4)]));
        assert_eq!((of(2, false), of(2, true), reads.len()), (vec![(3, 2), (9, 2)], vec![(3, 2), (9, 2)], 7));
        assert_eq!(bytes, 4 * (8 + 8 + 6) + 4 * (4 + 4));
        // (the copies fill the memory once, none over another)
        let mut ends: Vec<(usize, usize)> = reads.iter().map(|r| (r.to, r.to + r.blocks * r.per)).collect();
        ends.sort_unstable();
        assert!(ends[0].0 == 0 && ends.windows(2).all(|w| w[0].1 == w[1].0) && ends.last().unwrap().1 == bytes, "{ends:?}");
        let mut stage = vec![0xeeu8; bytes];
        for r in &reads {
            for j in 0..r.blocks {
                stage[r.to + j * r.per..r.to + (j + 1) * r.per].copy_from_slice(&pool(r.ring, r.values, r.blk + j as u32, r.per));
            }
        }
        for ((key, held), (sections, pieces)) in take.iter().zip(&blocks) {
            let alone: Vec<(usize, Vec<Vec<u8>>)> = held
                .iter()
                .map(|&(g, blk)| {
                    let rings = s.groups[g].1.iter().map(|&(r, form)| {
                        let RingForm::Bf16 { per, values } = form else { unreachable!() };
                        let mut b = pool(r, false, blk, per);
                        if values {
                            b.extend(pool(r, true, blk, per));
                        }
                        b
                    });
                    (g, rings.collect())
                })
                .collect();
            let want = encode(&s, *key, &alone, None);
            let got = assemble(&s, *key, *sections, pieces, &stage);
            assert_eq!(got, want.bytes, "block {key}");
            assert_eq!(decode(&s, *key, &HostBlock { form: Form::Bf16, bytes: got, states: None }).unwrap().groups(), held.iter().fold(0, |m, x| m | 1 << x.0));
        }
        // (a ring in 12-bit pages is not read so)
        assert!(plan_blocks(&shape(), &[(1, &[(0, 1)])]).unwrap_err().to_string().contains("12-bit pages"));
    }

    /// The copy beside a step takes the first owed blocks whose copies are together expected to end within what is left of the step's share, and to
    /// take no more than SPARE_SECS together: none where the first would end past the share, one where a block alone takes longer than SPARE_SECS.
    #[test]
    fn a_copy_beside_a_step_takes_the_blocks_that_fit_what_is_left() {
        let ms = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| x * 1e-3).collect() };
        let takes = ms(&[0.5, 0.5, 0.5, 1.0]);
        let fit = |t: &[f64], left: Option<f64>| spare_fit(t.iter().copied(), left.map(|l| l * 1e-3));
        assert_eq!(fit(&takes, Some(2.0)), 3);
        assert_eq!(fit(&takes, Some(2.5)), 4);
        assert_eq!(fit(&takes, Some(1.5)), 3);
        assert_eq!(fit(&takes, Some(0.4)), 0);
        assert_eq!(fit(&takes, Some(-1.0)), 0);
        assert_eq!(fit(&takes, None), 4);
        assert_eq!(fit(&[], Some(1.0)), 0);
        // (copies not timed yet are priced at nothing: all of them)
        assert_eq!(fit(&[0.0; 16], Some(0.0)), 16);
        // (blocks of 2.7 ms a copy, a pass's 100 ms left: one at a time, as a block alone was copied; blocks of 0.26 ms: fifteen)
        assert_eq!(fit(&ms(&[2.7; 16]), Some(100.0)), 1);
        assert_eq!(fit(&ms(&[2.7; 16]), None), 1);
        assert_eq!(fit(&ms(&[0.26; 16]), Some(100.0)), 15);
        assert_eq!(fit(&ms(&[6.0, 0.1, 0.1]), Some(100.0)), 1);
        assert_eq!(fit(&ms(&[6.0, 0.1, 0.1]), Some(5.0)), 0);
    }

    /// A made-up engine's shape: group 0 full, a bf16 ring of keys and values and a 12-bit ring; group 1 sliding, a bf16 ring of keys alone; and two states.
    fn shape() -> Shape {
        let twelve = RingForm::Twelve { page: 512, image: 512 + CHUNKS + 2 * 2048, heads: 2 };
        Shape {
            fingerprint: fingerprint(&[b"made up"]),
            groups: vec![(1, vec![(0, RingForm::Bf16 { per: 64, values: true }), (1, twelve)]), (1, vec![(2, RingForm::Bf16 { per: 32, values: false })])],
            states: vec![24, 40],
        }
    }

    /// A 12-bit page's image as `kv_save` makes one: the page's bytes from `seed`, its used word's flags and directory, its chunks' places and its slab's.
    fn image(seed: u8, flags: u32, chunks: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..512 + CHUNKS + 2 * 2048).map(|i| seed.wrapping_add(i as u8)).collect();
        v[32..36].copy_from_slice(&flags.to_le_bytes());
        for d in 0..16u32 {
            let w = if (d as usize) < chunks { 100 + d } else { 0 };
            v[36 + 4 * d as usize..40 + 4 * d as usize].copy_from_slice(&w.to_le_bytes());
        }
        v
    }

    /// A host block is read back as it was written: its sections by group and its states, a raw 12-bit page with its slab and one that is not without it. A block of
    /// another engine, another name, one cut short or with bytes over, a 12-bit page's length not its form's, a void page, states not the engine's, sections out of
    /// order: each refused in words, nothing read past its bytes.
    #[test]
    fn a_host_block_is_read_back_as_written_and_refused_where_it_is_not_this_engines() {
        let s = shape();
        let (bf, kv) = (|n: usize, x: u8| (0..n).map(|i| x ^ i as u8).collect::<Vec<u8>>(), s.groups[0].1[1].1);
        let raw = image(7, RAW, 0);
        let plain = image(9, 0, 3);
        assert_eq!(takes(&compact(&raw, kv).unwrap(), kv), (true, 0));
        assert_eq!((compact(&plain, kv).unwrap().len(), takes(&compact(&plain, kv).unwrap(), kv)), (512 + CHUNKS, (false, 3)));
        assert_eq!(compact(&image(1, VOID, 0), kv), None, "a void page is not kept");
        let sections = vec![(0, vec![bf(128, 1), compact(&plain, kv).unwrap()]), (1, vec![bf(32, 2)])];
        let states: Vec<u8> = (0..64).collect();
        let b = encode(&s, 77, &sections, Some(states.clone()));
        assert_eq!(b.form, Form::Lossless12);
        let d = decode(&s, 77, &b).unwrap();
        assert_eq!((d.groups(), d.section(0).unwrap()[0], d.section(1).unwrap()[0]), (3, &bf(128, 1)[..], &bf(32, 2)[..]));
        assert_eq!(expand(d.section(0).unwrap()[1], 512 + CHUNKS + 4096)[..512 + CHUNKS], plain[..512 + CHUNKS]);
        assert_eq!(d.states.unwrap(), vec![&states[..24], &states[24..]]);
        // a raw page keeps its slab; a block of group 1 alone, no states
        let b2 = encode(&s, 78, &[(0, vec![bf(128, 3), compact(&raw, kv).unwrap()])], None);
        assert_eq!(expand(decode(&s, 78, &b2).unwrap().section(0).unwrap()[1], raw.len()), raw);
        let refused = |b: &HostBlock, key: u128| decode(&s, key, b).unwrap_err();
        assert!(refused(&b, 78).contains("kept under"));
        let other = Shape { fingerprint: fingerprint(&[b"another"]), ..s.clone() };
        assert!(decode(&other, 77, &b).unwrap_err().contains("fingerprint"));
        let mut short = b.clone();
        short.bytes.truncate(b.bytes.len() - 1);
        assert!(refused(&short, 77).contains("bytes at"));
        let mut over = b.clone();
        over.bytes.push(0);
        assert!(refused(&over, 77).contains("left over"));
        let mut cut = b.clone();
        cut.states = Some(vec![0; 63]);
        assert!(refused(&cut, 77).contains("states of 63 bytes"));
        // a 12-bit page given the length of a raw one, though its page says it is not raw
        let long = encode(&s, 79, &[(0, vec![bf(128, 1), plain.clone()])], None);
        assert!(refused(&long, 79).contains("with its chunks"));
        let mut void = compact(&plain, kv).unwrap();
        void[32..36].copy_from_slice(&VOID.to_le_bytes());
        assert!(refused(&encode(&s, 80, &[(0, vec![bf(128, 1), void])], None), 80).contains("void"));
        let twice = encode(&s, 81, &[(1, vec![bf(32, 2)]), (1, vec![bf(32, 2)])], None);
        assert!(refused(&twice, 81).contains("each once, in order"));
        let mut odd = b.clone();
        odd.bytes[..8].copy_from_slice(b"notakvh1");
        assert!(refused(&odd, 77).contains("mark"));
        let bf_only = Shape { groups: vec![(1, vec![(0, RingForm::Bf16 { per: 64, values: true })])], ..s.clone() };
        assert!(decode(&bf_only, 77, &b).unwrap_err().contains("form"));
    }

    /// The executor's side of #569 with the kernels absent: a made-up GPU's pools (`Pages`, a full group and a sliding one, as `Dyn::page` makes them) and their
    /// blocks' bytes, a block's bytes the tokens it holds. A conversation's blocks are named as it runs; other sequences then take the pools' blocks, and each named
    /// block taken is said to be leaving with its blocks in every group (`take_leaving`), whose bytes go to the host tier as `host_out` sends them (`encode`), and the
    /// store keeps them. The conversation's next turn finds on the GPU only what is left by name, and with the host's blocks copied back the whole of its start
    /// (`fit_by`): it holds what the pools hold, takes blocks of its own for the rest (`hold_named`, `take_blank`), their bytes copied in from the host (`decode`), and
    /// every entry a step at its end reads holds the tokens of a sequence that ran them and never lost a block. Its blocks are found by name afterwards as any are.
    #[test]
    fn a_conversations_blocks_that_left_the_pools_come_back_from_the_host() {
        // (the whole of its start, ten blocks; and a request that shares its first six alone, whose window is of blocks the sliding group passed in the middle of the
        // conversation: those on the host are its to read, by the same names, and hold the same tokens)
        for start in [10, 6] {
            come_back(start);
        }
    }

    /// `a_conversations_blocks_that_left_the_pools_come_back_from_the_host` for a next request that shares the conversation's first `start` blocks.
    fn come_back(start: usize) {
        let (slots, ctx, slack, window) = (3, 1024, 32, 48);
        let mut p = Pages::new(&[24, 24], &[None, Some(window + slack)], slots, ctx);
        p.host_keep(true);
        let s = Shape {
            fingerprint: fingerprint(&[b"pages"]),
            groups: vec![(1, vec![(0, RingForm::Bf16 { per: 4 * BLOCK, values: false })]), (1, vec![(1, RingForm::Bf16 { per: 4 * BLOCK, values: false })])],
            states: Vec::new(),
        };
        // the made-up GPU: each group's blocks' bytes (a token's 4 bytes at its place), written as a step writes them
        let mut gpu: [HashMap<u32, Vec<u8>>; 2] = Default::default();
        let write = |gpu: &mut [HashMap<u32, Vec<u8>>; 2], p: &Pages, slot: usize, from: usize, toks: &[u32]| {
            for (g, mem) in gpu.iter_mut().enumerate() {
                for (i, &t) in toks.iter().enumerate().skip(from) {
                    let blk = p.table(slot, g)[i / BLOCK];
                    if blk != 0 {
                        mem.entry(blk).or_insert_with(|| vec![0; 4 * BLOCK])[4 * (i % BLOCK)..4 * (i % BLOCK) + 4].copy_from_slice(&t.to_le_bytes());
                    }
                }
            }
        };
        let mut store = HostPages::new(1 << 20);
        // the copy out, before the step that writes a block taken: each leaving block's every group's bytes, kept by its name
        let out = |gpu: &[HashMap<u32, Vec<u8>>; 2], p: &mut Pages, store: &mut HostPages| -> usize {
            let leaving = p.take_leaving();
            for l in &leaving {
                let sections: Vec<(usize, Vec<Vec<u8>>)> = l.blocks.iter().map(|&(g, b)| (g, vec![gpu[g][&b].clone()])).collect();
                store.put(l.key, None, Part::Prompt, encode(&s, l.key, &sections, None)).unwrap();
            }
            leaving.len()
        };
        let toks = |seed: u32, n: usize| -> Vec<u32> { (0..n as u32).map(|i| 1 + (seed * 7919 + i * 104_729) % 4000).collect() };
        let root = crate::kv::block_root(0);
        // the conversation: 160 tokens in passes of 32, its full blocks named after each pass (as the scheduler does)
        let conv = toks(1, 160);
        let keys = crate::kv::block_names(root, &conv);
        for to in (32..=160).step_by(32) {
            assert!(p.grow(0, to));
            assert_eq!(out(&gpu, &mut p, &mut store), 0, "nothing leaves while there is room");
            write(&mut gpu, &p, 0, to - 32, &conv[..to]);
            for b in (to - 32) / BLOCK..to / BLOCK {
                p.name(0, b, keys[b]);
            }
        }
        p.release(0);
        // (a second request has begun with it: its blocks go to the host from here on)
        assert_eq!(p.adopt(1, &keys, slack), 160);
        p.release(1);
        // two other sequences take every block: the conversation's named blocks leave, each with its blocks in both groups where the group still held them
        let mut left = 0;
        for (slot, seed) in [(1, 2), (2, 3)] {
            let other = toks(seed, 176);
            for to in (32..=176).step_by(32) {
                if !p.grow(slot, to) {
                    break;
                }
                left += out(&gpu, &mut p, &mut store);
                write(&mut gpu, &p, slot, to - 32, &other[..to]);
            }
        }
        // (a chain loses its end first: the blocks kept on the host are its last ones, its start still the pools')
        let kept = keys.iter().filter(|&&k| store.contains(k)).count();
        assert!(left > 0 && kept == left && store.contains(keys[9]) && !store.contains(keys[0]), "{left} blocks left, {kept} kept");
        p.release(1);
        p.release(2);
        let keys = &keys[..start];
        let gpu_only = p.fit(keys, slack);
        // the next turn: the start found with the host's blocks, all of them
        let reach = |p: &Pages, store: &HostPages| {
            p.fit_by(keys, slack, |g, i| {
                p.named(g, keys[i]).is_some() || store.peek(keys[i]).is_some_and(|b| decode(&s, keys[i], b).is_ok_and(|d| d.section(g).is_some()))
            })
        };
        let n = reach(&p, &store);
        assert!(gpu_only < n && n == start, "{gpu_only} blocks on the GPU, {n} with the host's");
        let lacks = p.lacks(keys, n, slack);
        assert!(p.hold_named(0, keys, n, slack) && p.can_take(&lacks));
        let fresh = p.take_blank(0, keys, &lacks).unwrap();
        assert_eq!(p.fit(keys, slack), gpu_only, "nothing finds a block before its bytes are there");
        // (the blocks taken for them were free or named and no one's: those named leave, and go to the host before the copies are written)
        out(&gpu, &mut p, &mut store);
        for &(g, blk, i) in &fresh {
            let b = store.take(&[keys[i]]).pop().unwrap();
            let d = decode(&s, keys[i], &b).unwrap();
            gpu[g].insert(blk, d.section(g).unwrap()[0].to_vec());
        }
        p.landed(keys, &fresh);
        // every entry a step at its end reads holds the tokens a sequence that never lost a block holds there
        for g in 0..2 {
            let from = if g == 0 { 0 } else { (n * BLOCK).saturating_sub(window) / BLOCK };
            for e in from..n {
                let blk = p.table(0, g)[e];
                let want: Vec<u8> = conv[e * BLOCK..(e + 1) * BLOCK].iter().flat_map(|t| t.to_le_bytes()).collect();
                assert!(blk != 0 && gpu[g][&blk] == want, "entry {e} of group {g}");
            }
        }
        // and the start is found by name on the GPU again, by another sequence after this one ends
        p.release(0);
        assert_eq!(p.adopt(1, keys, slack), n * BLOCK);
        // a copy that did not land: the slot gives its blocks up, and nothing finds them
        let mut q = Pages::new(&[24, 24], &[None, Some(window + slack)], slots, ctx);
        assert!(q.hold_named(0, keys, 2, slack));
        let lacks = q.lacks(keys, 2, slack);
        let got = q.take_blank(0, keys, &lacks).unwrap();
        assert_eq!((got.len(), q.fit(keys, slack)), (4, 0));
        q.release(0);
        assert_eq!((q.fit(keys, slack), q.take_gone(), q.free(0).0), (0, Vec::new(), 23));
    }
    /// The executor's order of copies with the kernels absent (#569: a block taken is owed to the host and copied before the step that writes it, not as it is
    /// taken): a made-up GPU's pools and bytes as above, and the executor's own queue and choice of what a step writes (`Queue::take`, `step_blocks`). A
    /// conversation's blocks are named and given up; some of those the pools would give out next are copied ahead (`Pages::clean_next`). A prompt is then
    /// given its whole room at once, as the scheduler lets one in: every block it takes is owed, none is copied. Each pass copies first the owed blocks it is
    /// about to write, and a few of the rest after it is queued. Held: before the first pass nothing was copied for the blocks copied ahead; after it, blocks
    /// are still owed (the request did not wait for them); every block the host is given holds the conversation's tokens, though all of them have been written
    /// over on the GPU by the end; and the conversation's next turn finds its whole start on the host.
    #[test]
    fn a_block_taken_is_copied_to_the_host_before_the_step_that_writes_it() {
        let (slots, ctx, slack) = (3, 1024, 32);
        let mut p = Pages::new(&[24, 24], &[None, None], slots, ctx);
        p.host_keep(true);
        let s = Shape {
            fingerprint: fingerprint(&[b"order"]),
            groups: vec![(1, vec![(0, RingForm::Bf16 { per: 4 * BLOCK, values: false })]), (1, vec![(1, RingForm::Bf16 { per: 4 * BLOCK, values: false })])],
            states: Vec::new(),
        };
        let mut gpu: [HashMap<u32, Vec<u8>>; 2] = Default::default();
        let write = |gpu: &mut [HashMap<u32, Vec<u8>>; 2], p: &Pages, slot: usize, from: usize, toks: &[u32]| {
            for (g, mem) in gpu.iter_mut().enumerate() {
                for (i, &t) in toks.iter().enumerate().skip(from) {
                    let blk = p.table(slot, g)[i / BLOCK];
                    mem.entry(blk).or_insert_with(|| vec![0; 4 * BLOCK])[4 * (i % BLOCK)..4 * (i % BLOCK) + 4].copy_from_slice(&t.to_le_bytes());
                }
            }
        };
        let toks = |seed: u32, n: usize| -> Vec<u32> { (0..n as u32).map(|i| 1 + (seed * 7919 + i * 104_729) % 4000).collect() };
        let (mut store, mut q) = (HostPages::new(1 << 20), Queue::default());
        let owe =
            |q: &mut Queue, leaving: Vec<Leaving>| q.owed.extend(leaving.into_iter().map(|l| Owed { key: l.key, blocks: l.blocks, states: None, bytes: 0 }));
        // (a copy: the block's bytes on the made-up GPU now, as `host_read_one` reads them)
        let copy = |gpu: &[HashMap<u32, Vec<u8>>; 2], store: &mut HostPages, taken: VecDeque<Owed>| -> usize {
            let n = taken.len();
            for o in taken {
                let sections: Vec<(usize, Vec<Vec<u8>>)> = o.blocks.iter().map(|&(g, b)| (g, vec![gpu[g][&b].clone()])).collect();
                store.put(o.key, None, Part::Prompt, encode(&s, o.key, &sections, None)).unwrap();
            }
            n
        };
        // the conversation: 320 tokens, its 20 blocks named, then given up (they wait by name: 20 of each group's 23 blocks)
        let conv = toks(1, 320);
        let keys = crate::kv::block_names(crate::kv::block_root(0), &conv);
        assert!(p.grow(0, 320));
        write(&mut gpu, &p, 0, 0, &conv);
        (0..20).for_each(|b| p.name(0, b, keys[b]));
        p.release(0);
        // (a second request has begun with it: its blocks go to the host from here on)
        assert_eq!(p.adopt(1, &keys, slack), 320);
        p.release(1);
        // copied ahead: of the 5 blocks a growth takes first, 3 are free, so the 2 oldest named ones (the chain's end), each in both groups; told once
        let ahead = p.clean_next(&[], 8, 5, &[0, 1]);
        assert_eq!(ahead.iter().map(|l| (l.key, l.blocks.len())).collect::<Vec<_>>(), vec![(keys[19], 2), (keys[18], 2)]);
        assert!(p.clean_next(&[], 8, 5, &[0, 1]).is_empty());
        owe(&mut q, ahead);
        assert_eq!(copy(&gpu, &mut store, q.take(Which::Cool(8))), 2);
        // another prompt of 352 tokens is let in: its whole room at once takes every block the conversation left but one in each group; those not copied
        // ahead are owed, and none of them is copied for being taken
        let other = toks(2, 352);
        assert!(p.grow(1, 352));
        owe(&mut q, write_order(p.take_leaving()));
        assert_eq!((q.owed.len(), store.blocks()), (17, 2));
        // (owed in the order its passes write them: the blocks are given out the oldest first, the conversation's end first, so its names run backwards)
        assert_eq!(q.owed.iter().map(|o| o.key).collect::<Vec<_>>(), keys[1..18].iter().rev().copied().collect::<Vec<_>>());
        // its passes of 32 tokens: each copies first what it writes of the owed, then one more beside its work, which is never a block the pass itself
        // writes or opens at its end (that one's copy would wait for the pass: the next pass, which writes it, copies it first)
        let (mut waited, mut beside) = (Vec::new(), 0);
        for from in (0..352).step_by(32) {
            let w = step_blocks(&p, &[(1, from, 32)]);
            waited.push(copy(&gpu, &mut store, q.take(Which::Blocks(&w))));
            write(&mut gpu, &p, 1, from, &other[..from + 32]);
            q.written = [w.clone(), Vec::new()];
            let taken = q.take(Which::Cool(1));
            assert!(taken.iter().all(|o| o.blocks.iter().all(|b| !w.contains(b))), "a block the pass at {from} writes was copied beside it");
            beside += copy(&gpu, &mut store, taken);
        }
        // (the first pass wrote the three free blocks and blocks copied ahead: it waited for no copy; some later pass did, and some blocks went beside)
        assert!(waited[0] == 0 && waited.iter().sum::<usize>() > 0 && beside > 0, "{waited:?} waited for, {beside} beside");
        assert_eq!((waited.iter().sum::<usize>() + beside, q.owed.len()), (17, 0));
        // every block the host was given holds the conversation's tokens of its name, though the GPU's blocks of them now hold the other prompt's
        for (i, k) in keys.iter().enumerate().skip(1) {
            let b = store.peek(*k).unwrap_or_else(|| panic!("block {i} is not on the host"));
            let d = decode(&s, *k, b).unwrap();
            let want: Vec<u8> = conv[i * BLOCK..(i + 1) * BLOCK].iter().flat_map(|t| t.to_le_bytes()).collect();
            assert!(d.section(0).unwrap()[0] == want && d.section(1).unwrap()[0] == want, "block {i} was written over before it was copied");
        }
        assert!(
            gpu[0].values().filter(|v| (1..20).any(|i| v[..4] == conv[i * BLOCK].to_le_bytes())).count() == 0,
            "a block of the conversation was never written over"
        );
        // the conversation's next turn: its first block still on the GPU by name, the rest on the host: the whole start found
        p.release(1);
        let n = p.fit_by(&keys, slack, |g, i| {
            p.named(g, keys[i]).is_some() || store.peek(keys[i]).is_some_and(|b| decode(&s, keys[i], b).is_ok_and(|d| d.section(g).is_some()))
        });
        assert_eq!((p.fit(&keys, slack), n), (1, 20));
        // what a copy back of them takes the place of: the other prompt's blocks have no names, so nothing goes to the host first; with the tier's names
        // let go (`host_dropped`) a block copied ahead is told again when it leaves
        let lacks = p.lacks(&keys, n, slack);
        assert_eq!(p.displaced(&[lacks.iter().filter(|l| l.group == 0).count(), lacks.iter().filter(|l| l.group == 1).count()], &[]).0, Vec::new());
    }
}
