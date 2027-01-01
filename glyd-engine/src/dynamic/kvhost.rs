//! The description executor's blocks in the host tier of KV pages (#569; src/kv_host.rs, docs/serve-api.md "The host tier of KV pages"). A named block that the
//! pools will take for another use, or drop for room, is copied to the host before the step that writes it (`Pages::clean_next`, `take_leaving`):
//! in every layer group that holds its name (a sliding group's only where a request may go on from there: not a block that a window has passed and that lies in no
//! window worth keeping, `Pool::passed`), each ring's bytes of it as the pools hold them, the copy a swap makes of a sequence (src/dynamic/swap.rs): a ring in
//! bf16 pages as its bytes (a ring of keys alone, a latent cache's or compressed entries', its keys), a ring in 12-bit pages as `Lib::kv_save` images its page
//! (the page, the escape chunks its directory names, its raw slab where it is raw), with the places of chunks and of a slab it does not hold left out. A model
//! with recurrent states (the delta rule's, Mamba-2's, Kimi delta attention's, the short convolutions', DeepSeek-V4's compressors' open windows) has the states
//! the pool of them keeps at the block's end go with it, where the block ends a boundary and the pool still keeps them (src/dynamic/snaps.rs); a block that ends
//! no kept boundary goes without, and is found again only as part of a start that reaches a block that has them.
//!
//! When the copy is made. Ahead (`Dyn::host_send_ahead`): the blocks the pools would give out next, an eighth of the tier's bytes of them (`LEAD_SHARE`), are
//! kept copied, for as long as gathering them takes under a hundredth of the steps' time on this GPU (`SHARE`). So a prompt whose room takes other
//! conversations' blocks finds them copied, and they are written at once. Not as soon as a block has its name: copied then it would be in both memories for
//! as long as it stays on the GPU, and a tier no larger than the pools would hold what the pools hold and nothing that has left them. A recurrent model's states
//! are: the pool of them keeps a few, and writes one over at every prompt's end. A block that is taken before it was copied (more prompts at once than the lead
//! has blocks for) is owed (`Dyn::host_note`): its bytes are the name's until a step writes it, and it is sent before that step (`Dyn::host_before`) where
//! the GPU has room to gather it. Where it has none, a step waits only for a conversation that came back before (`Leaving::back`); any other block goes
//! without a copy, and its conversation, if it does come back, runs those tokens again. Every other way a block is written (a shared start's copy, a swap's copy
//! back, a copy back from this tier, the 12-bit pools' clearing, a round of drafts, a sequence run outside the scheduler) sends first what is owed the same
//! way: all of it (`Dyn::host_out`), or what is owed of the blocks it writes.
//!
//! How a copy is made (`Dyn::host_send`). On the engine's own stream, before the step's work, the GPU gathers the blocks into memory of its own: every ring's keys
//! and values and every state by one launch, a 12-bit ring's pages by one save. In the stream's order nothing waits for anything: a step queued before has
//! written its blocks by then, and one queued after may write over them. The copy engine then brings them over the link in one transfer, beside the steps,
//! into page-locked memory (`Stage`), and while a later step runs each block is given memory of its own there (`Dyn::host_land`), for the scheduler to keep.
//! What it replaced: a copy by the driver for each ring's keys and each ring's values of each run of blocks, from the pools themselves, which had to be over
//! before a step wrote them. Pages in 12 bits come back through the same memory, every ring's by one load and one wait for all (`host_pages_load`).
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
const CHUNKS: usize = 16 * CHUNK;
const CHUNK: usize = 64 * 4;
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

    /// The bytes it takes of the staging memory on the way out (`Dyn::host_send`): a bf16 block's as above, a 12-bit page's image.
    fn staged(&self) -> usize {
        match *self {
            RingForm::Bf16 { .. } => self.bytes(),
            RingForm::Twelve { image, .. } => image,
        }
    }

    /// The bytes of the words that say which of its bytes are copied where: a copy's of its keys and one of its values, or a page's block.
    fn words(&self) -> usize {
        match *self {
            RingForm::Bf16 { values, .. } => ITEM * (1 + values as usize),
            RingForm::Twelve { .. } => 4,
        }
    }
}

/// The bytes that say one copy of `swap_copy`: from where, to where and how many bytes.
const ITEM: usize = 24;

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

    /// The most bytes `blocks` blocks one after another take on the host, the last with its states: one of them, and all. A 12-bit page is counted as its whole
    /// image, and a group of larger blocks a whole one for each it has ended or begun there.
    pub fn room(&self, blocks: usize) -> (usize, u64) {
        let most = |f: &RingForm| match f {
            RingForm::Bf16 { .. } => f.bytes(),
            RingForm::Twelve { image, .. } => 4 + (*image).max(f.bytes()),
        };
        let of = |rs: &[(usize, RingForm)]| 4 + rs.iter().map(|r| most(&r.1)).sum::<usize>();
        let states: usize = self.states.iter().sum();
        let one = HEAD + self.groups.iter().map(|g| of(&g.1)).sum::<usize>();
        let all: u64 = self.groups.iter().map(|(r, rs)| (blocks.div_ceil((*r).max(1)) * of(rs)) as u64).sum();
        (one.max(states), all + (blocks * HEAD + states) as u64)
    }

    /// What a block of group `g` takes of a part of the staging memory, with the words that say what is copied; and what a block's states do.
    fn staged(&self, g: usize) -> usize {
        self.groups[g].1.iter().map(|r| r.1.staged() + r.1.words()).sum()
    }

    fn staged_states(&self) -> usize {
        self.states.iter().map(|n| n.next_multiple_of(16) + ITEM).sum()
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
#[cfg(test)]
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
/// it is raw. The save writes no place of a chunk the page does not hold: zeros there, whatever the memory held before (a file this one is
/// saved to would carry it). None where it is void (its block is not kept), or shorter than its image.
pub(crate) fn compact(image: &[u8], form: RingForm) -> Option<Vec<u8>> {
    let RingForm::Twelve { page, image: whole, heads } = form else { return None };
    if image.len() != whole || whole < page + CHUNKS {
        return None;
    }
    let (used, dir) = page_words(image, page, heads)?;
    if used & VOID != 0 {
        return None;
    }
    let mut kept = image[..if used & RAW != 0 { whole } else { page + CHUNKS }].to_vec();
    for (place, _) in kept[page..page + CHUNKS].chunks_exact_mut(CHUNK).zip(dir).filter(|x| used & RAW != 0 || x.1 == 0) {
        place.fill(0);
    }
    Some(kept)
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

/// A named block whose bytes the host tier is owed: its name, its block in each group that goes (group, block: `Leaving`), and whether its conversation came
/// back before (`Leaving::back`). The blocks' bytes are the name's until a step writes one of them, and are sent before that or not at all.
#[derive(Clone, Debug)]
struct Owed {
    key: u128,
    blocks: Vec<(usize, u32)>,
    back: bool,
}

impl From<Leaving> for Owed {
    fn from(l: Leaving) -> Owed {
        Owed { key: l.key, blocks: l.blocks, back: l.back }
    }
}

/// Which of the owed blocks a copy takes.
enum Which<'a> {
    /// Every one.
    All,
    /// Those with a block among these (group, block), sorted: what a step is about to write.
    Blocks(&'a [(usize, u32)]),
    /// Those named so.
    Keys(&'a [u128]),
}

/// The times blocks are copied to the host as the tier is turned on, and back, to measure the rates (`Dyn::host_measured`), and the most blocks at once.
const CALIBRATE: usize = 4;
const CALIBRATE_BLOCKS: usize = 16;
/// The waits before a reading that is not believed (`Rates::believed`) is asked again as the tier is turned on: chosen, each long enough for another program's burst to pass, a sixth of a second
/// in all.
const ASKED_AGAIN: [u64; 4] = [10, 20, 40, 80];
/// The share of the steps' time on the GPU that gathering blocks ahead of their going may take (`Queue::credit`): chosen, the most the tier may cost a server
/// whose conversations never come back. The time is this GPU's own, of its steps and of its copies.
const SHARE: f64 = 0.01;
/// The share of a step's time within which the blocks given memory of their own beside it are to be done (`Dyn::host_window`): a step that ends sooner than such
/// steps have then finds the thread free still.
const FIT: f64 = 0.7;
/// How far ahead of their going blocks are copied: those of this many of the longest passes, or as many as this share of the tier holds where that is more
/// (`HostKv::lead`). Chosen: prompts come in waves, each taking its whole room at once, and what is copied before the wave costs it nothing; but a block copied and
/// not gone yet is in both memories.
const LEAD: usize = 2;
const LEAD_SHARE: u64 = 8;
/// The sequences whose last blocks are copied ahead (`ModelStep::host_ahead`'s first).
const AHEAD_SLOTS: usize = 2;
/// The steps whose times are taken at once: those on the GPU together (one is launched while the one before it runs) and one more, whose times are being read.
const TIMED: usize = 3;

/// The copies of the executor's side of the tier: the blocks copied and not taken by the scheduler yet (`ModelStep::host_spilled`), those owed; the step being
/// run (`armed` until its window is used, with its rows; `expect`: the seconds it
/// is expected to take on the GPU, 0 where no such step was timed yet); the sequences whose ends are copied ahead, the names of the blocks to go next that are
/// not copied yet (`Dyn::host_look_ahead`), the bytes that may be gathered ahead now (`SHARE`), and whether that is behind (`LEAD`); the blocks a step waited for
/// the copy of, and those that left without one; the rates (`gather`: of the GPU's copies of blocks into the memory they leave it from, counted as copies out);
/// and the GPU's own times of the steps, from their events (`Paces`).
#[derive(Default)]
struct Queue {
    out: Vec<(u128, HostBlock)>,
    owed: VecDeque<Owed>,
    armed: Option<Step>,
    /// The step is counted, and the copies beside it and the event it begins with are still to be queued (`Dyn::host_beside`).
    due: bool,
    expect: f64,
    ahead: Vec<usize>,
    next: Vec<u128>,
    credit: f64,
    behind: bool,
    waited: u64,
    uncopied: u64,
    rates: Rates,
    gather: Rates,
    paces: Paces,
}

/// How long the steps have taken on the GPU, for the step to come to be weighed against: the rows and the seconds of the steps seen, one of each size (1, 2 to 3, 4 to 7 rows
/// and so on).
#[derive(Default)]
struct Paces([(usize, f64); 20]);

impl Paces {
    /// A step of `rows` rows (its rows that decode, the drafts' among them, and its prompts' tokens) took the GPU `secs`: a longer time than those before it counts for a quarter.
    fn took(&mut self, rows: usize, secs: f64) {
        let i = (rows.max(1).ilog2() as usize).min(self.0.len() - 1);
        let was = Self::least(self.0[i], rows);
        self.0[i] = (rows.max(1), if was > 0.0 && secs > was { 0.75 * was + 0.25 * secs } else { secs });
    }

    /// The least a step of `rows` rows takes, by one of `seen.0` rows that took `seen.1`: as long where it is no smaller, and its share of the rows of it where it is.
    fn least(seen: (usize, f64), rows: usize) -> f64 {
        seen.1 * (rows as f64 / seen.0.max(1) as f64).min(1.0)
    }

    /// The seconds a step of `rows` rows is known to take: the most that any size seen says it takes at the least (0: none was seen). Never a small step's time a row times the
    /// rows of a large one: a step's time does not follow its rows. A few rows take as long as one, and a prompt's pass far less than that for each of its rows.
    fn expect(&self, rows: usize) -> f64 {
        self.0.iter().map(|&s| Self::least(s, rows)).fold(0.0, f64::max)
    }
}

/// The step under way (`Dyn::host_before`): its rows, and whether its time tells how long a step of as many takes (`Paces`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    rows: usize,
    tells: bool,
}

impl Queue {
    /// The step under way does more with its rows than a step does: its time is not taken for one's.
    fn aside(&mut self) {
        if let Some(s) = &mut self.armed {
            s.tells = false;
        }
    }

    /// The owed blocks `which` names, taken off the queue in the order they were noted.
    fn take(&mut self, which: Which) -> VecDeque<Owed> {
        let named = |o: &Owed| match which {
            Which::All => true,
            Which::Blocks(w) => o.blocks.iter().any(|b| w.binary_search(b).is_ok()),
            Which::Keys(k) => k.contains(&o.key),
        };
        let (take, keep) = std::mem::take(&mut self.owed).into_iter().partition(named);
        self.owed = keep;
        take
    }
}

/// A step's time on the GPU: the events recorded on the engine's stream before its work and after it, and, once both are, its rows, until they are read
/// (`Dyn::host_timed`).
struct Timed {
    began: Ev,
    ended: Ev,
    rows: std::cell::Cell<Option<usize>>,
}

/// Leaving blocks in the order a prompt's passes write the blocks it took for them (`Leaving::at`; those of one token as they were told): what is sent beside a
/// pass is then what the next one writes.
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

/// The executor's side of the host tier: the shape of its blocks there, how many of the blocks to go next are kept copied (`LEAD`), its copies (`Queue`), the
/// times of the steps on the GPU (`Timed`; none where the driver gives no events), and the memory blocks go through on their way (`Stage`).
pub(crate) struct HostKv {
    pub shape: Shape,
    lead: usize,
    q: RefCell<Queue>,
    steps: Vec<Timed>,
    stage: RefCell<Stage>,
}

/// The least bytes of a part of the staging memory, and of all its parts in the computer's memory, two at the least: chosen, 32 MiB being a few blocks of a
/// large model, which the link takes well within a step, and eight such parts the blocks of a prompt's longest pass.
const PART: usize = 32 << 20;
const PARTS: usize = 256 << 20;
/// The most memory of the GPU's blocks are gathered in: as many parts as it holds, four at the most, and one of a model whose recurrent states are large (151 MB a
/// sequence's of Qwen 3.8 27B). The plan has it: beside the most the executor's work was measured to hold (`DYNAMIC_WORK`).
pub(super) const GATHER: usize = 176 << 20;
const _: () = assert!(1_423_060_216 + GATHER as u64 <= crate::plan::DYNAMIC_WORK);

/// The memory blocks go through on their way to the host (`Dyn::host_send`): memory of the GPU's that a step's blocks are gathered in (`gpu`, each as large as a
/// part), and page-locked memory of the computer's in parts, taken in turn (`next`), which the copy engine brings them to on a stream of the tier's own, where
/// they stay until each block has been given memory of its own. One launch and one transfer for a part's blocks, whatever the rings: with a copy a ring and a block,
/// hundreds a step on a model of many rings, the copying was in the steps' way and took from every user, though no step waited for a block, and none of that was
/// the link's. With no memory of the GPU's (it has none, or a block's states are more than GATHER), blocks are written over the link by the engine's stream
/// itself, which only a conversation that came back before is worth.
struct Stage {
    gpu: Vec<Buf>,
    host: crate::dev::Pinned,
    side: crate::dev::Side,
    part: usize,
    parts: Vec<Part>,
    next: usize,
}

/// A part of the staging memory: when the GPU began to gather its blocks, had gathered them, and had them in the computer's memory; and the blocks (None: it is
/// free).
struct Part {
    began: Ev,
    gathered: Ev,
    landed: Ev,
    load: Option<Load>,
}

/// The blocks sent through a part and not given memory of their own yet: where each ring's bytes begin in it (`Dyn::host_send`), the bytes in all, what the first
/// of them has been given so far, and the seconds that has taken.
struct Load {
    blocks: VecDeque<Sent>,
    at: Vec<usize>,
    bytes: usize,
    got: Option<Got>,
    secs: f64,
}

/// A block sent: its name, each group's section it has with its place among the group's blocks there, and the byte its states begin at where it has them.
struct Sent {
    key: u128,
    nth: Vec<(usize, usize)>,
    states: Option<usize>,
}

/// A block's own memory: its bytes, and its states, the first `n` of them there and the next at byte `from`.
struct Got {
    bytes: Vec<u8>,
    states: Option<(Vec<u8>, usize, usize)>,
}

/// How much of what is on its way is given memory of its own (`Dyn::host_land`).
enum Land {
    /// As much as is expected to be done within so many seconds, of what has landed.
    Within(f64),
    /// The part sent first, waited for.
    First,
    /// Every part, waited for.
    All,
}

impl Stage {
    /// The staging memory for blocks of `shape`: Err where the driver gives no page-locked memory.
    fn new(shape: &Shape) -> Result<Stage> {
        let block: usize = (0..shape.groups.len()).map(|g| shape.staged(g)).sum();
        let part = (block + shape.staged_states()).max(PART).next_multiple_of(4096);
        // (powers of two: a part goes through the GPU's memory of its turn, `Stage::before`)
        let gpus = [4, 2, 1].into_iter().find(|n| n * part <= GATHER).unwrap_or(0);
        let n = [8, 4].into_iter().find(|n| n * part <= PARTS).unwrap_or(2);
        let one = |_| Ok::<Part, Error>(Part { began: Ev::new()?, gathered: Ev::new()?, landed: Ev::new()?, load: None });
        Ok(Stage {
            host: crate::dev::Pinned::mapped(n * part)?,
            side: crate::dev::Side::new()?,
            parts: (0..n).map(one).collect::<Result<_>>()?,
            gpu: Buf::zeroed_each(gpus, part),
            part,
            next: 0,
        })
    }

    /// Whether blocks are copied ahead of their going, and those of conversations asked for once at all.
    fn ahead(&self) -> bool {
        !self.gpu.is_empty()
    }

    /// The part before the next one through the GPU's memory that the next one goes through.
    fn before(&self) -> &Part {
        let n = self.parts.len();
        &self.parts[(self.next + n - self.gpu.len().max(1)) % n]
    }

    /// Whether the next part is free.
    fn open(&self) -> bool {
        self.parts[self.next].load.is_none()
    }

    /// Whether blocks can be sent now with nothing waiting for anything: a part is free, and so is the memory of the GPU's it goes through.
    fn quiet(&self) -> Result<bool> {
        // (a development build's GLYD_ENGINE_KV_HOST_BUSY=1: never. Nothing is copied ahead then and nothing goes beside the steps, so a check finds every time what a busy link leaves behind once
        // in many runs)
        Ok(self.ahead()
            && self.open()
            && (self.before().load.is_none() || self.before().landed.done()?)
            && crate::tune!("GLYD_ENGINE_KV_HOST_BUSY").is_none_or(|v| v == "0"))
    }

    /// The parts sent, the first first.
    fn order(&self) -> impl Iterator<Item = usize> {
        let (n, next) = (self.parts.len(), self.next);
        (0..n).map(move |i| (next + i) % n)
    }

    /// The blocks sent are out of the pools' memory: whatever writes there now writes after them.
    fn gathered(&self) -> Result<()> {
        self.parts.iter().filter(|p| p.load.is_some()).try_for_each(|p| p.gathered.wait_host())
    }

    fn sent(&self) -> impl Iterator<Item = &Sent> {
        self.parts.iter().filter_map(|p| p.load.as_ref()).flat_map(|l| &l.blocks)
    }
}

impl Drop for Stage {
    /// (what is on its way lands in memory that is there still)
    fn drop(&mut self) {
        self.parts.iter().filter(|p| p.load.is_some()).for_each(|p| drop(p.landed.wait_host()));
    }
}

/// Where a development build's check makes a copy back from the host fail (`fail_copy_back`; `glyd-engine keepcheck CASE --kv-host`): the blocks taken and nothing
/// copied into them, or the copy made and its end not waited for; or lets it end with a recurrent model's states made zeros, or with those of a boundary before, which the check's comparison
/// must see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    BeforeCopy = 1,
    AfterCopy = 2,
    SpoiledStates = 3,
    EarlierStates = 4,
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

/// `FAULT` of a wrong value in layer group 0's bytes (`spoil_copy_back`); the next groups' follow it.
#[cfg(feature = "dev")]
const WRONG: u8 = 8;

/// The next copy back from the host of blocks of layer group `group` ends with a wrong value among the last block's keys (`with_a_wrong_value`), once: what a check's comparison
/// must see of each group, for a group whose blocks never left the GPU is one the check says nothing of.
#[cfg(feature = "dev")]
pub(crate) fn spoil_copy_back(group: usize) {
    FAULT.store(WRONG + group as u8, std::sync::atomic::Ordering::SeqCst);
}

/// Whether what was asked for (`spoil_copy_back`, `fail_copy_back`) came to pass; not asked for from here on.
#[cfg(feature = "dev")]
pub(crate) fn copy_back_spoiled() -> bool {
    FAULT.swap(0, std::sync::atomic::Ordering::SeqCst) == 0
}

#[cfg(feature = "dev")]
fn spoiled(group: usize) -> bool {
    FAULT.compare_exchange(WRONG + group as u8, 0, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst).is_ok()
}

#[cfg(not(feature = "dev"))]
fn spoiled(_group: usize) -> bool {
    false
}

/// Err where a check asked that the copy back fail here.
fn fault(at: Fault) -> Result<()> {
    if asked(at) {
        return Err(Error(format!("a check's failure of a copy back from the host ({at:?})")));
    }
    Ok(())
}

/// A ring's bytes of a host block with a value among its keys made another: 1,000 near the end of a bf16 block's; of a 12-bit page, a head's keys (3,072
/// bytes) with half their bits turned over, past its headers, or of its slab where it is raw. Its lengths and flags are what they were: it is read and loaded as a right one is.
fn with_a_wrong_value(bytes: &[u8], form: RingForm) -> Vec<u8> {
    let mut w = bytes.to_vec();
    match form {
        // (among the block's last tokens', which a window of a few tokens still reads)
        RingForm::Bf16 { per, .. } => w[per / 64 * 62..][..2].copy_from_slice(&0x447au16.to_le_bytes()),
        RingForm::Twelve { page, heads, .. } => {
            let raw = page_words(bytes, page, heads).is_some_and(|x| x.0 & RAW != 0);
            // (a page's headers are 16 bytes a head, its used word and its directory)
            let (at, end) = if raw { (page + CHUNKS, w.len()) } else { (16 * heads + 68, page) };
            w[at.next_multiple_of(256)..end].iter_mut().take(3072).for_each(|b| *b ^= 0x55);
        }
    }
    w
}

/// Where the blocks of `take` go in the staging memory: each ring's one after another in the order they are sent, the rings one after another (a save writes a
/// ring's images so: `Lib::kv_save`). Where each ring's begin (by the ring's number, for every ring the shape names, a draft head's among them), each block's place
/// among its group's, each group's blocks, and the bytes in all.
#[allow(clippy::type_complexity)]
fn layout(shape: &Shape, take: &[Owed]) -> (Vec<usize>, Vec<Vec<(usize, usize)>>, Vec<Vec<u32>>, usize) {
    let mut groups: Vec<Vec<u32>> = vec![Vec::new(); shape.groups.len()];
    let mut place = |&(g, b): &(usize, u32)| {
        groups[g].push(b);
        (g, groups[g].len() - 1)
    };
    let nth = take.iter().map(|o| o.blocks.iter().map(&mut place).collect()).collect();
    let rings = shape.groups.iter().flat_map(|g| &g.1).map(|r| r.0 + 1).max().unwrap_or(0);
    let (mut at, mut to) = (vec![0; rings], 0);
    for ((_, rs), blocks) in shape.groups.iter().zip(&groups) {
        for &(r, form) in rs {
            at[r] = to;
            to += blocks.len() * form.staged();
        }
    }
    (at, nth, groups, to)
}

/// A block sent as the host keeps it (`encode`'s bytes): its head, then each group's section of `nth` out of the staging memory's bytes `mem` (`layout`), its
/// rings in order. A group whose 12-bit page of the block is void goes without it; None where no group is left.
fn assemble(shape: &Shape, key: u128, nth: &[(usize, usize)], at: &[usize], mem: &[u8]) -> Option<Vec<u8>> {
    let size: usize = nth.iter().map(|&(g, _)| 4 + shape.groups[g].1.iter().map(|r| r.1.bytes()).sum::<usize>()).sum();
    let mut b = Vec::with_capacity(HEAD + size);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&shape.fingerprint);
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&[0; 4]);
    let mut sections = 0u32;
    for &(g, j) in nth {
        let from = b.len();
        b.extend_from_slice(&(g as u32).to_le_bytes());
        let mut ring = |&(r, form): &(usize, RingForm)| {
            let bytes = &mem[at[r] + j * form.staged()..][..form.staged()];
            match form {
                RingForm::Bf16 { .. } => b.extend_from_slice(bytes),
                RingForm::Twelve { .. } => {
                    let Some(kept) = compact(bytes, form) else { return false };
                    b.extend_from_slice(&(kept.len() as u32).to_le_bytes());
                    b.extend_from_slice(&kept);
                }
            }
            true
        };
        if shape.groups[g].1.iter().all(&mut ring) {
            sections += 1;
        } else {
            b.truncate(from);
        }
    }
    b[HEAD - 4..HEAD].copy_from_slice(&sections.to_le_bytes());
    (sections > 0).then_some(b)
}

impl Dyn {
    /// The layer groups a host block of this engine has a section of, before its pools are made (`Dyn::page` groups the rings so).
    #[cfg(feature = "dev")]
    pub(crate) fn host_sections(&self) -> usize {
        let (rings, held): (Vec<super::Ring>, Vec<bool>) = self.every_ring().cloned().zip(self.ring_cap.iter().map(|&c| c > 0)).unzip();
        super::rows::ring_groups(&rings, &held).1.len()
    }

    /// Each layer group's blocks (in blocks of BLOCK tokens) and its rings in use with their forms (`Shape::groups`), a draft head's among them: None where the keys and values are not paged.
    fn host_groups(&self) -> Option<Vec<(usize, Vec<(usize, RingForm)>)>> {
        let pg = self.paged.as_ref()?;
        let mut groups: Vec<(usize, Vec<(usize, RingForm)>)> = (0..pg.pages.groups()).map(|g| (pg.pages.covers(g) / BLOCK, Vec::new())).collect();
        for (r, ring) in self.every_ring().enumerate() {
            if self.ring_cap[r] == 0 {
                continue;
            }
            let form = match self.lossless.as_ref().and_then(|x| x.rings.get(r)?.as_ref()) {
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

    /// The shape of this engine's host blocks, with its fingerprint: of its description and its draft head's, its rings' groups and forms, its 12-bit
    /// tables and its states' sizes and boundaries. None where its keys and values are not paged, or it finds no block by name.
    fn host_shape(&self) -> Option<Shape> {
        if !ModelStep::shares_starts(self) || self.paged.as_ref()?.pages.groups() > 64 {
            return None;
        }
        let groups = self.host_groups()?;
        let desc = format!("{:?}", self.big.d);
        let forms = format!("{groups:?} every {}", self.named.every);
        let states: Vec<usize> = self.states.iter().map(|b| b.bytes).collect();
        let sizes: Vec<u8> = states.iter().flat_map(|&n| (n as u64).to_le_bytes()).collect();
        // (whose keys the rings after the model's hold)
        let head = self.draft.as_ref().filter(|x| x.head.is_some()).map(|x| format!("{:?}", x.p.d));
        let mut parts: Vec<&[u8]> = vec![b"glyd-kv-host-1", desc.as_bytes(), forms.as_bytes(), &sizes];
        parts.extend(head.as_ref().map(|h| h.as_bytes()));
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

    /// `ModelStep::host_room`: the most the blocks another engine sends may take, where the tier is on.
    pub(super) fn host_room_of(&self, blocks: usize) -> Option<(usize, u64)> {
        self.host_kv.as_ref().map(|h| h.shape.room(blocks))
    }

    /// `ModelStep::host_spill`: the named blocks the pools let go copied to a tier of `limit` bytes from now on, or no longer (0); off where the engine finds
    /// no block by name, or the driver gives no page-locked memory. (Turned off, what was owed is let go with the blocks.)
    pub(super) fn host_on(&mut self, limit: u64) {
        self.host_kv = None;
        let made = if limit > 0 { self.host_shape() } else { None }.and_then(|shape| Stage::new(&shape).ok().map(|stage| (shape, stage)));
        if let Some(pg) = self.paged.as_mut() {
            pg.pages.host_keep(made.is_some());
        }
        let block = |s: &Shape| (0..s.groups.len()).map(|g| s.staged(g)).sum::<usize>();
        self.host_kv = made.map(|(shape, stage)| HostKv {
            lead: (LEAD * (self.chunk / BLOCK + 1)).max((limit / LEAD_SHARE) as usize / block(&shape)),
            shape,
            q: RefCell::default(),
            steps: (0..TIMED).map_while(|_| Some(Timed { began: Ev::new().ok()?, ended: Ev::new().ok()?, rows: Default::default() })).collect(),
            stage: RefCell::new(stage),
        });
        // (the rates a copy back is first priced at; a GPU that refuses the copies leaves them unmeasured, and the first copies of the run measure them)
        let _ = self.host_calibrate();
    }

    /// The rates of this GPU's copies measured as the tier is turned on, before any request. A reading far under what the card's bus carries is asked again, a little later each time, and the
    /// fastest is taken: another program may hold the GPU or the bus just now.
    fn host_calibrate(&mut self) -> Result<()> {
        let mut rates = self.host_measured(CALIBRATE)?;
        if rates == Rates::default() {
            return Ok(());
        }
        let bus = crate::dev::pci_address(self.dev.ordinal).and_then(|gpu| crate::topology::bus_rate(&gpu));
        for wait in ASKED_AGAIN {
            if rates.believed(bus) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(wait));
            rates = rates.faster(self.host_measured(CALIBRATE)?);
        }
        // (a development build's: a first reading of so many bytes a second both ways, as one beside other work gives)
        if let Some(poor) = crate::tune!("GLYD_ENGINE_KV_HOST_FIRST_RATE").and_then(|v| v.parse::<f64>().ok()) {
            rates = Rates { out: (poor, 1.0), back: (poor, 1.0) };
        }
        if let Some(hx) = &self.host_kv {
            hx.q.borrow_mut().rates = rates;
        }
        Ok(())
    }

    /// `ModelStep::host_measure`: the rates measured again beside the server's own work, what is under way let go to its end first, and taken in the place of those before: bytes a second back, as
    /// a copy was priced until now and is from now on. Where a block cannot be measured (`host_measured`) the rate back is forgotten, so that the next copy back is priced at the rate of the
    /// copies out, which are measured all along, and is measured itself.
    pub(super) fn host_measure_again(&mut self) -> Result<Option<(f64, f64)>> {
        let Some(hx) = &self.host_kv else { return Ok(None) };
        let was = hx.q.borrow().rates;
        self.host_land(Land::All)?;
        let mut rates = self.host_measured(1)?;
        if rates == Rates::default() {
            rates = Rates { back: (0.0, 0.0), ..was };
        }
        if let Some(hx) = &self.host_kv {
            hx.q.borrow_mut().rates = rates;
        }
        Ok(Some((was.back_rate().unwrap_or(0.0), rates.back_rate().unwrap_or(0.0))))
    }

    /// The rates of this GPU's copies now: a block of every group sent to the host as a leaving block is (`host_send`), CALIBRATE_BLOCKS times together where a part of the staging memory holds as
    /// many, and as many written back as a copy back writes them (`host_load`), `times` times, the fastest of each way (`Rates::faster`). The block is block 0 of every pool, which no sequence is
    /// ever given; it is written with the bytes just read from it, so it holds what it held. An engine with a ring in 12-bit pages is not measured here, and its rates are none (its copies go
    /// through the library's save and load, which take a page some step wrote).
    fn host_measured(&self, times: usize) -> Result<Rates> {
        let Some(hx) = &self.host_kv else { return Ok(Rates::default()) };
        if hx.shape.form() != Form::Bf16 {
            return Ok(Rates::default());
        }
        self.dev.sync()?;
        let block = Owed { key: 0, blocks: (0..hx.shape.groups.len()).map(|g| (g, 0)).collect(), back: true };
        let n = (hx.stage.borrow().part / self.host_cost(hx, &block)).clamp(1, CALIBRATE_BLOCKS);
        // (the blocks that came to the host before these, which the scheduler has not taken yet, and the rates so far stay as they are)
        let (before, kept) = {
            let mut q = hx.q.borrow_mut();
            (std::mem::take(&mut q.out), std::mem::take(&mut q.rates))
        };
        let mut best = Rates::default();
        let mut measured = || -> Result<()> {
            for _ in 0..times {
                self.host_send(hx, vec![block.clone(); n])?;
                self.host_land(Land::All)?;
                let (made, mut one) = {
                    let mut q = hx.q.borrow_mut();
                    (std::mem::take(&mut q.out), std::mem::take(&mut q.rates))
                };
                let Some((_, first)) = made.first() else { return Err(Error("no block came of those sent".into())) };
                let d = decode(&hx.shape, 0, first).map_err(Error)?;
                let (t, mut bytes) = (std::time::Instant::now(), 0);
                for (g, rings) in (0..n).flat_map(|_| &d.sections) {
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
                one.back(bytes, t.elapsed().as_secs_f64());
                best = best.faster(one);
            }
            Ok(())
        };
        let ran = measured();
        let mut q = hx.q.borrow_mut();
        (q.out, q.rates) = (before, kept);
        ran.map(|()| best)
    }

    /// `ModelStep::host_save` (#594: a conversation's blocks saved to a file): the blocks named among `keys` that the pools hold by name copied to the host now,
    /// as a block that leaves is (each group's block that holds the name, a recurrent model's states where the pool keeps them at its end), and left in the
    /// pools, named: `host_made` gives them.
    pub(super) fn host_save_of(&mut self, keys: &[u128]) -> Result<()> {
        self.host_note()?;
        let (Some(pg), Some(hx)) = (&self.paged, &self.host_kv) else { return Ok(()) };
        {
            let mut q = hx.q.borrow_mut();
            let owed: Vec<u128> = q.owed.iter().map(|o| o.key).collect();
            for &key in keys.iter().filter(|k| !owed.contains(k)) {
                let blocks: Vec<(usize, u32)> = (0..pg.pages.groups()).filter_map(|g| pg.pages.named(g, key).map(|b| (g, b))).collect();
                if !blocks.is_empty() {
                    q.owed.push_back(Owed { key, blocks, back: true });
                }
            }
        }
        self.host_copy(Which::Keys(keys), true)?;
        self.host_land(Land::All)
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
        self.host_kv.as_mut().map_or_else(Vec::new, |h| std::mem::take(&mut h.q.get_mut().out))
    }

    /// `ModelStep::host_owes`: whether the block named `key` is owed to the host, or on its way.
    pub(super) fn host_owed(&self, key: u128) -> bool {
        self.host_kv.as_ref().is_some_and(|h| h.q.borrow().owed.iter().any(|o| o.key == key) || h.stage.borrow().sent().any(|b| b.key == key))
    }

    /// `ModelStep::host_copies`: the blocks owed and on their way, those a step waited for, those that left without a copy, and the rates the copies have gone at.
    pub(super) fn host_figures(&self) -> Option<Copies> {
        self.host_kv.as_ref().map(|h| {
            let q = h.q.borrow();
            Copies { owed: q.owed.len() + h.stage.borrow().sent().count(), waited: q.waited, uncopied: q.uncopied, rates: q.rates }
        })
    }

    /// The named blocks the pools let go since the last call (`Pages::take_leaving`) noted as owed to the host: each one's blocks, whose bytes are the name's
    /// until a step writes one. (Where nothing is copied beside the steps, `Stage::ahead`, only those of conversations that came back before.)
    pub(super) fn host_note(&mut self) -> Result<()> {
        let (Some(hx), Some(pg)) = (self.host_kv.as_mut(), self.paged.as_mut()) else { return Ok(()) };
        let (ahead, leaving) = (hx.stage.get_mut().ahead(), write_order(pg.pages.take_leaving()));
        let q = hx.q.get_mut();
        let (owed, let_go): (Vec<_>, Vec<_>) = leaving.into_iter().partition(|l| ahead || l.back);
        q.owed.extend(owed.into_iter().map(Owed::from));
        q.uncopied += let_go.len() as u64;
        pg.pages.uncopied(&let_go.iter().map(|l| l.key).collect::<Vec<_>>());
        Ok(())
    }

    /// The copy the pool of states keeps of a recurrent model's states at `o`'s end, made while group 0's block held the name: None where it keeps none.
    fn host_states(&self, o: &Owed) -> Option<usize> {
        if self.cuts() || !self.pooled() {
            return None;
        }
        o.blocks.iter().find(|x| x.0 == 0).and_then(|x| self.named.lru.find(o.key, x.1))
    }

    /// The bytes of a part of the staging memory `o` takes, with the words that say what is copied.
    fn host_cost(&self, hx: &HostKv, o: &Owed) -> usize {
        let states = if self.host_states(o).is_some() { hx.shape.staged_states() } else { 0 };
        states + o.blocks.iter().map(|x| hx.shape.staged(x.0)).sum::<usize>()
    }

    /// The first of `take` that together take no more than `room` bytes of the staging memory, taken off it, and the bytes they take.
    fn host_part(&self, hx: &HostKv, take: &mut VecDeque<Owed>, room: usize) -> (Vec<Owed>, usize) {
        let (mut part, mut bytes) = (Vec::new(), 0);
        while let Some(o) = take.front() {
            let n = self.host_cost(hx, o);
            if bytes + n > room {
                break;
            }
            bytes += n;
            part.extend(take.pop_front());
        }
        (part, bytes)
    }

    /// The owed blocks `which` names sent to the host now (`host_send`): their blocks are about to be written, and may be once this returns by whatever runs on
    /// the engine's stream. Where the GPU's memory for them is in use still, those of conversations that came back before are gathered once it is not, the
    /// step after them (every one, with `all`), and the others go without a copy: nothing says anyone will ask for them again. The thread waits only where
    /// every part of the computer's memory for them is full.
    fn host_copy(&mut self, which: Which, all: bool) -> Result<()> {
        let let_go = self.host_copied(which, all)?;
        if let Some(pg) = self.paged.as_mut() {
            pg.pages.uncopied(&let_go);
        }
        Ok(())
    }

    /// `host_copy`'s work: the names of the blocks that went without a copy.
    fn host_copied(&self, which: Which, all: bool) -> Result<Vec<u128>> {
        let Some(hx) = &self.host_kv else { return Ok(Vec::new()) };
        let mut take = hx.q.borrow_mut().take(which);
        // (one told ahead of its going may have waited here since, and its conversation come back in the meantime)
        take.iter_mut().for_each(|o| o.back |= self.paged.as_ref().is_some_and(|pg| pg.pages.came_back(o.key)));
        take.make_contiguous().sort_by_key(|o| !o.back);
        while let Some(first) = take.front() {
            let (open, quiet, room) = {
                let stage = hx.stage.borrow();
                (stage.open(), stage.quiet()?, stage.part)
            };
            if !(quiet || all || first.back) {
                hx.q.borrow_mut().uncopied += take.len() as u64;
                return Ok(take.iter().map(|o| o.key).collect());
            }
            if !open {
                self.host_land(Land::First)?;
            }
            let (part, bytes) = self.host_part(hx, &mut take, room);
            if part.is_empty() {
                return Err(Error(format!("a block of more than the {room} bytes of a part of the staging memory")));
            }
            let mut q = hx.q.borrow_mut();
            q.credit = (q.credit - bytes as f64).max(-(room as f64));
            q.waited += if quiet { 0 } else { part.len() as u64 };
            drop(q);
            self.host_send(hx, part)?;
        }
        Ok(Vec::new())
    }

    /// The copy of the pool of states that one for `key` is about to be written over (`Lru::place`, `renew`) sent to the host first, with the block it ends, where
    /// the host has none of it: the pool keeps no more than a few large ones, and a conversation whose states are nowhere runs its tokens again however many of its
    /// blocks are held.
    pub(super) fn host_states_leave(&mut self, key: u128, kind: super::snaps::Kind) -> Result<()> {
        let (Some(hx), Some(pg), Some(k)) = (&self.host_kv, &self.paged, self.named.lru.leaves(key, kind)) else { return Ok(()) };
        // (as with any block: where that would wait, for a conversation that came back alone)
        if !(pg.pages.came_back(k) || hx.stage.borrow().quiet()?) {
            return Ok(());
        }
        let passing = self.host_passing();
        self.host_tell(k, &passing);
        self.host_copy(Which::Keys(&[k]), false)
    }

    /// The blocks that the sequences whose blocks go next (`Queue::ahead`) will give up as passed (`Pages::passing`).
    fn host_passing(&self) -> Vec<(usize, u32)> {
        self.host_kv.as_ref().zip(self.paged.as_ref()).map_or_else(Vec::new, |(hx, pg)| pg.pages.passing(&hx.q.borrow().ahead))
    }

    /// The block named `key` owed to the host with every group's block that holds the name, where it is not already: its states are to go, or it goes next itself. Not those of `passing`
    /// (`Pages::passing`), which no request goes on from.
    fn host_tell(&mut self, key: u128, passing: &[(usize, u32)]) {
        let (Some(hx), Some(pg)) = (self.host_kv.as_mut(), self.paged.as_mut()) else { return };
        let q = hx.q.get_mut();
        if !q.owed.iter().any(|o| o.key == key) {
            q.owed.extend(pg.pages.tell(key, passing).map(Owed::from));
        }
    }

    /// `take` sent to the host, after everything the engine's stream was given and before anything it is given next: a step that writes one of these blocks may
    /// be queued at once, and nothing waits for the link. The GPU gathers the blocks into memory of its own, every bf16 ring's keys and values and every state
    /// by one launch of `swap_copy`, a 12-bit ring's pages by one `Lib::kv_save`; the copy engine then brings them to the next part of the staging memory in
    /// one transfer, beside the steps; and `host_land` gives each block memory of its own there. The caller saw that the part is free (`Stage::open`) and has
    /// room for them (`host_part`).
    fn host_send(&self, hx: &HostKv, take: Vec<Owed>) -> Result<()> {
        let (shape, s, bytes) = (&hx.shape, self.dev.stream, take.iter().map(|o| self.host_cost(hx, o)).sum::<usize>());
        let (at, nth, groups, mut to) = layout(shape, &take);
        let (mut items, mut saves): (Vec<[u64; 3]>, Vec<(usize, usize, &[u32])>) = (Vec::new(), Vec::new());
        for ((_, rings), blocks) in shape.groups.iter().zip(&groups) {
            for &(r, form) in rings.iter().filter(|_| !blocks.is_empty()) {
                let RingForm::Bf16 { per, values } = form else {
                    saves.push((r, at[r], blocks));
                    continue;
                };
                for v in [false, true].into_iter().take(1 + values as usize) {
                    let (buf, off) = if v { (&self.vc, self.ring_off[r].1) } else { (&self.kc, self.ring_off[r].0) };
                    let most = blocks.iter().max().map_or(0, |&b| off as usize + (b as usize + 1) * per);
                    if most > buf.bytes {
                        return Err(Error(format!("a leaving block of ring {r} outside its pool: {blocks:?}")));
                    }
                    let to = |j: usize| (at[r] + j * form.staged() + v as usize * per) as u64;
                    items.extend(blocks.iter().enumerate().map(|(j, &b)| [buf.ptr + off as u64 + b as u64 * per as u64, to(j), per as u64]));
                }
            }
        }
        let mut sent = VecDeque::with_capacity(take.len());
        for (o, nth) in take.iter().zip(nth) {
            let states = self.host_states(o).map(|i| {
                let from = to;
                for (j, &n) in shape.states.iter().enumerate() {
                    // (whole words of 16 bytes: a state's buffer is as long, `Buf::zeroed_parts`)
                    items.push([self.named.bufs[i][j].ptr, to as u64, n.next_multiple_of(16) as u64]);
                    to += n.next_multiple_of(16);
                }
                self.named.lru.sent(i);
                from
            });
            sent.push_back(Sent { key: o.key, nth, states });
        }
        let mut stage = hx.stage.borrow_mut();
        if bytes > stage.part || !stage.open() {
            return Err(Error(format!("{bytes} bytes of blocks to a part of the staging memory of {}", stage.part)));
        }
        // (the blocks that went through the GPU's memory before these are out of it first: at once where the caller saw that they were, `Stage::quiet`)
        if stage.ahead() {
            stage.before().landed.wait(s)?;
        }
        let Stage { gpu, host, side, part, parts, next } = &mut *stage;
        let host_at = host.ptr as u64 + (*next * *part) as u64;
        let gpu = (!gpu.is_empty()).then(|| &gpu[*next % gpu.len()]);
        let base = gpu.map_or(host_at, |b| b.ptr);
        // (what is copied where, after the blocks' own bytes: the GPU reads it over the link)
        let words = to;
        let mem = &mut host.as_slice_mut::<u8>()[*next * *part..][..*part];
        let h = &mut parts[*next];
        let mut put = |v: &[u8]| {
            mem[to..to + v.len()].copy_from_slice(v);
            to += v.len();
        };
        items.iter().for_each(|&[from, at, n]| [from, base + at, n].iter().for_each(|w| put(&w.to_ne_bytes())));
        saves.iter().for_each(|x| x.2.iter().for_each(|b| put(&b.to_ne_bytes())));
        h.began.record(s)?;
        // SAFETY: the items list blocks of the pools (within them: checked above) and the pool of states' buffers, whole words of 16 bytes at multiples of 16, and as
        // many bytes of this part each to itself (`layout`, within `part`: checked above). A save reads the pages of named blocks of its ring's pool with
        // the chunks and slabs they hold (checked below to be in it), and writes an image of kv_image_bytes, a multiple of 16, for each. What the GPU
        // writes and the words it reads are this part's until `landed` has run, and the GPU's memory is no one else's until then (the wait above).
        unsafe {
            if !items.is_empty() {
                self.kern.swap_copy(s, host_at + words as u64, items.len(), (items.len() as u32).min(4 * self.dev.sms.max(1) as u32))?;
            }
            let mut list = host_at + (words + ITEM * items.len()) as u64;
            for (r, to, blocks) in saves {
                let rp = self.lossless.as_ref().and_then(|x| x.rings[r].as_ref()).ok_or_else(|| Error(format!("ring {r} has no 12-bit pages")))?;
                if blocks.iter().any(|&b| b == 0 || b as usize >= rp.blocks) {
                    return Err(Error(format!("a leaving block of ring {r} outside its pool of {} blocks: {blocks:?}", rp.blocks)));
                }
                self.lib.kv_save(&rp.geom, rp.pool.ptr, rp.blocks as i64, list, blocks.len() as i64, rp.layer, base + to as u64, 0, s)?;
                list += 4 * blocks.len() as u64;
            }
            h.gathered.record(s)?;
            match gpu {
                Some(b) => {
                    h.gathered.wait(side.stream)?;
                    crate::dev::copy_d2h_async(host_at as *mut _, b.ptr, words, side.stream)?;
                    h.landed.record(side.stream)?;
                }
                None => h.landed.record(s)?,
            }
        }
        h.load = Some(Load { blocks: sent, at, bytes: words, got: None, secs: 0.0 });
        *next = (*next + 1) % parts.len();
        Ok(())
    }

    /// The blocks sent given memory of their own, for the scheduler to keep (`Queue::out`), the first sent first, as much of them as `land` says (`Land`): a block's
    /// bytes at a time, and then each of its states. A part that is empty again gives its copies' times.
    fn host_land(&self, land: Land) -> Result<()> {
        let Some(hx) = &self.host_kv else { return Ok(()) };
        let (now, mut longest) = (std::time::Instant::now(), 0f64);
        let (mut stage, mut q) = (hx.stage.borrow_mut(), hx.q.borrow_mut());
        let (order, shape) = (stage.order(), &hx.shape);
        let Stage { host, part, parts, .. } = &mut *stage;
        for i in order {
            let (h, mem) = (&mut parts[i], &host.as_slice_mut::<u8>()[i * *part..][..*part]);
            let Some(load) = h.load.as_mut() else { continue };
            match land {
                Land::Within(_) if !h.landed.done()? => return Ok(()),
                Land::Within(_) => {}
                Land::First | Land::All => h.landed.wait_host()?,
            }
            while let Some(b) = load.blocks.front() {
                let began = now.elapsed().as_secs_f64();
                if matches!(land, Land::Within(secs) if began + longest > secs) {
                    return Ok(());
                }
                match load.got.take() {
                    None => match assemble(shape, b.key, &b.nth, &load.at, mem) {
                        Some(bytes) => load.got = Some(Got { bytes, states: b.states.map(|from| (Vec::with_capacity(shape.states.iter().sum()), 0, from)) }),
                        None => drop(load.blocks.pop_front()),
                    },
                    Some(Got { bytes, states: Some((mut all, n, from)) }) if n < shape.states.len() => {
                        all.extend_from_slice(&mem[from..from + shape.states[n]]);
                        load.got = Some(Got { bytes, states: Some((all, n + 1, from + shape.states[n].next_multiple_of(16))) });
                    }
                    Some(Got { bytes, states }) => {
                        q.out.push((b.key, HostBlock { form: shape.form(), bytes, states: states.map(|s| s.0) }));
                        load.blocks.pop_front();
                    }
                }
                let took = now.elapsed().as_secs_f64() - began;
                (longest, load.secs) = (longest.max(took), load.secs + took);
            }
            let load = h.load.take().expect("held above");
            q.gather.out(load.bytes, h.gathered.since(&h.began)? as f64 * 1e-3);
            q.rates.out(load.bytes, h.landed.since(&h.began)? as f64 * 1e-3 + load.secs);
            if matches!(land, Land::First) {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Everything owed sent to the host now, with the named blocks the pools let go since the last call, and out of the pools' memory: before a write that is no
    /// step's (a shared start's block copied, a swap's copy back, the 12-bit pools' pages cleared), which may write any block taken.
    pub(super) fn host_out(&mut self) -> Result<()> {
        self.host_note()?;
        self.host_copy(Which::All, false)?;
        self.host_kv.as_ref().map_or(Ok(()), |hx| hx.stage.borrow().gathered())
    }

    /// `ModelStep::host_settle`: the blocks named among `keys` that the pools no longer hold by name and the host is owed, or that are on their way, copied to the
    /// host now (a prompt that begins with them is being let in, and finds on the host only what is there). One the pools still hold by its name, owed
    /// because it is copied ahead, is found there, and the prompt does not wait for its copy.
    pub(super) fn host_settle_of(&mut self, keys: &[u128]) -> Result<()> {
        self.host_note()?;
        let (Some(hx), Some(pg)) = (&self.host_kv, &self.paged) else { return Ok(()) };
        let gone = |key: u128, g: usize| pg.pages.named(g, key).is_none();
        let owed: Vec<u128> = hx.q.borrow().owed.iter().filter(|o| keys.contains(&o.key) && o.blocks.iter().any(|b| gone(o.key, b.0))).map(|o| o.key).collect();
        if !owed.is_empty() {
            self.host_copy(Which::Keys(&owed), true)?;
        }
        let (Some(hx), Some(pg)) = (&self.host_kv, &self.paged) else { return Ok(()) };
        let gone = |key: u128, g: usize| pg.pages.named(g, key).is_none();
        let wanted = |b: &Sent| owed.contains(&b.key) || keys.contains(&b.key) && b.nth.iter().any(|x| gone(b.key, x.0));
        while hx.stage.borrow().sent().any(wanted) {
            self.host_land(Land::First)?;
        }
        Ok(())
    }

    /// Before a step that writes `writes` (each a sequence's slot, its first token written and how many: a decode row one, a prompt's chunk its
    /// tokens): the owed blocks it writes sent to the host first, then the blocks to be sent ahead named, which `host_beside` sends.
    pub(super) fn host_before(&mut self, writes: &[(usize, usize, usize)]) -> Result<()> {
        #[cfg(feature = "dev")]
        if let Some(pg) = &self.paged {
            for (bad, read) in writes.iter().map(|&(slot, at, _)| pg.pages.unwritten(slot, at, self.one)) {
                super::pages::UNWRITTEN.fetch_add(bad as u64, std::sync::atomic::Ordering::Relaxed);
                super::pages::WINDOW_READ.fetch_add(read as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if self.host_kv.is_none() {
            return Ok(());
        }
        self.host_note()?;
        self.host_timed()?;
        let Some(written) = self.paged.as_ref().map(|pg| step_blocks(&pg.pages, writes)) else { return Ok(()) };
        self.host_copy(Which::Blocks(&written), false)?;
        let rows: usize = writes.iter().map(|x| x.2).sum();
        let q = self.host_kv.as_mut().expect("on").q.get_mut();
        q.expect = q.paces.expect(rows);
        (q.armed, q.due) = (Some(Step { rows, tells: true }), true);
        let hx = self.host_kv.as_mut().expect("on");
        if hx.stage.get_mut().ahead() {
            let next = std::mem::take(&mut hx.q.get_mut().next);
            let passing = self.host_passing();
            self.named.lru.unsent().into_iter().chain(next).for_each(|k| self.host_tell(k, &passing));
        }
        Ok(())
    }

    /// The copies beside the step `host_before` counted (`host_send_ahead`) and the event it begins with, queued on the stream once: by a step launched ahead as it is
    /// launched, which waits for nothing; by any other as its tokens are embedded (`Dyn::embed`), behind the last wait of its host's work for the stream and before its first
    /// launch. Queued before that wait, the host waited for the copies to end, the GPU idle after them until the pass's rows were gathered and launched.
    pub(super) fn host_beside(&self) -> Result<()> {
        let Some(hx) = &self.host_kv else { return Ok(()) };
        if !std::mem::take(&mut hx.q.borrow_mut().due) {
            return Ok(());
        }
        self.host_send_ahead(hx)?;
        hx.steps.iter().find(|t| t.rows.get().is_none()).map_or(Ok(()), |t| t.began.record(self.dev.stream))
    }

    /// Blocks sent to the host before a step writes them, so that the prompt that takes their places finds them copied: first those owed, those whose states the
    /// pool of them keeps among them (it writes one over at every prompt's end), then the blocks the pools would give out next (`host_look_ahead`). As many
    /// bytes as SHARE of the steps' time so far has room for at the rate this GPU gathers them (one block, where no such step was timed yet), and none while the
    /// GPU's memory for them is in use.
    fn host_send_ahead(&self, hx: &HostKv) -> Result<()> {
        if !hx.stage.borrow().ahead() {
            return Ok(());
        }
        let (at_once, part) = (hx.stage.borrow().gpu.len(), hx.stage.borrow().part);
        let (mut room, mut owed) = {
            let q = &mut *hx.q.borrow_mut();
            let rate = q.gather.out_rate().filter(|_| q.expect > 0.0);
            q.credit = (q.credit + SHARE * q.expect * rate.unwrap_or(0.0)).min((at_once * part) as f64);
            (if rate.is_some() { q.credit.max(0.0) as usize } else { part }, std::mem::take(&mut q.owed))
        };
        for _ in 0..at_once {
            if !hx.stage.borrow().quiet()? {
                break;
            }
            let (take, bytes) = self.host_part(hx, &mut owed, room.min(part));
            if take.is_empty() {
                break;
            }
            room -= bytes;
            hx.q.borrow_mut().credit -= bytes as f64;
            self.host_send(hx, take)?;
        }
        hx.q.borrow_mut().owed = owed;
        Ok(())
    }

    /// The names of the blocks to go next that are not copied yet, for the next step to send (`Queue::next`): of the blocks the pools would give out next
    /// (`Pages::clean_next`: past a group's free blocks, its oldest named ones no one holds, then the ends of the sequences that give theirs up next,
    /// `ModelStep::host_ahead`; the group whose blocks are the most bytes first), as many as a step can send at once. Once one of the first half of the lead
    /// (`HostKv::lead`) is found not to be copied, the whole of it is, and then none until that half is reached again: a step has a launch of many blocks, or none.
    fn host_look_ahead(&self) {
        let (Some(hx), Some(pg)) = (&self.host_kv, &self.paged) else { return };
        let (q, stage, shape) = (&mut *hx.q.borrow_mut(), hx.stage.borrow(), &hx.shape);
        let bytes = |g: usize| shape.staged(g);
        let most = (stage.gpu.len() * stage.part / (0..shape.groups.len()).map(bytes).sum::<usize>()).saturating_sub(q.owed.len());
        if !stage.ahead() || most == 0 {
            return;
        }
        let mut first: Vec<usize> = (0..shape.groups.len()).collect();
        first.sort_by_key(|&g| std::cmp::Reverse(bytes(g)));
        q.next = pg.pages.clean_next(&q.ahead, most, if q.behind { hx.lead } else { hx.lead / 2 }, &first);
        q.behind = q.next.len() == most || !q.behind && !q.next.is_empty();
    }

    /// The GPU's times of the steps that have ended since the last call, by their rows (`Paces`): what the copies beside the next step are weighed against.
    fn host_timed(&mut self) -> Result<()> {
        let Some(hx) = self.host_kv.as_mut() else { return Ok(()) };
        let q = hx.q.get_mut();
        for t in &hx.steps {
            let Some(rows) = t.rows.get() else { continue };
            if !t.ended.done()? {
                continue;
            }
            t.rows.set(None);
            let secs = t.ended.since(&t.began)? as f64 * 1e-3;
            if secs > 0.0 {
                q.paces.took(rows, secs);
            }
        }
        Ok(())
    }

    /// The step `host_before` began keeps or reads back every one of its rows, where a prompt's pass reads its last: what is sent beside it is weighed as beside any
    /// step, but its own time is not taken for the pace of a prompt's passes, which it would make too long (`Paces`).
    pub(super) fn host_aside(&self) {
        if let Some(hx) = &self.host_kv {
            hx.q.borrow_mut().aside();
        }
    }

    /// A step's work is queued and the host is about to wait for it, or to go on beside it: its end marked on the stream, and while the GPU runs it, the blocks to be
    /// sent before the next one found (`host_look_ahead`), and those that have landed given memory of their own, within FIT of the time such steps have taken
    /// (`host_land`). Once a step.
    pub(super) fn host_window(&self) -> Result<()> {
        let Some(hx) = &self.host_kv else { return Ok(()) };
        let (Some(step), due) = ({
            let q = &mut *hx.q.borrow_mut();
            (q.armed.take(), std::mem::take(&mut q.due))
        }) else {
            return Ok(());
        };
        // (the pair `host_beside` began: the first that waits to be read by no one; none where the step failed before it embedded its tokens. One whose
        // time tells nothing is left to the next step, which begins it again)
        if let Some(t) = hx.steps.iter().find(|t| !due && step.tells && t.rows.get().is_none()) {
            t.ended.record(self.dev.stream)?;
            t.rows.set(Some(step.rows));
        }
        let secs = FIT * hx.q.borrow().expect;
        self.host_look_ahead();
        self.host_land(Land::Within(secs))
    }

    /// `ModelStep::host_ahead`: the sequences in `slots` give their blocks up next, the first first (finished ones kept in their slots, then those writing
    /// their replies): the ends of the first of them are copied ahead beside the steps (`host_send_ahead`).
    pub(super) fn host_ahead_of(&mut self, slots: &[i32]) {
        if let Some(hx) = self.host_kv.as_mut() {
            hx.q.get_mut().ahead = slots.iter().take(AHEAD_SLOTS).map(|&s| s as usize).collect();
        }
    }

    /// `ModelStep::host_dropped`: the host tier let the blocks named `keys` go: the pools' blocks of those names are copied again once a request has asked for them since.
    pub(super) fn host_dropped_of(&mut self, keys: &[u128]) {
        if let (Some(_), Some(pg)) = (&self.host_kv, self.paged.as_mut()) {
            pg.pages.host_dropped(keys);
        }
    }

    /// `ModelStep::host_price`: what copying back the start of `tokens` tokens named `keys` moves (`host_reach` gave `tokens`): the bytes copied back, each
    /// entry the pools lack its group's rings', and a recurrent model's states where they come from the host; and the bytes copied to the host first, the
    /// blocks the copies would take the place of (`Pages::displaced`: each such name's rings in every group that would go with it).
    pub(super) fn host_price_of(&self, keys: &[u128], tokens: usize) -> Option<(usize, usize)> {
        let (hx, pg) = (self.host_kv.as_ref()?, self.paged.as_ref()?);
        let ring = |g: usize| hx.shape.groups[g].1.iter().map(|r| r.1.bytes()).sum::<usize>();
        let n = (tokens / BLOCK).min(keys.len());
        let lacks = pg.pages.lacks(keys, n, self.one);
        let mut takes = vec![0usize; pg.pages.groups()];
        lacks.iter().for_each(|l| takes[l.group] += 1);
        // (a recurrent model's states at the start's end, where the GPU keeps none of them: they alone may be what comes back)
        let states: usize = if n > 0 && !self.cuts() && self.kept_copy(keys, n).is_none() { hx.shape.states.iter().sum() } else { 0 };
        let back = states + lacks.iter().map(|l| ring(l.group)).sum::<usize>();
        let (names, short) = pg.pages.displaced(&takes, &hx.q.borrow().ahead);
        let out: usize = names.iter().map(|&(_, m)| HEAD + (0..takes.len()).filter(|g| m & (1 << g) != 0).map(|g| 4 + ring(g)).sum::<usize>()).sum();
        // (and the blocks a group is short of even with those of the sequences known to give theirs up next: priced as going to the host)
        let kept: usize = short.iter().enumerate().map(|(g, &n)| n * (4 + ring(g))).sum();
        Some((back, out + kept))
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
            pg.pages.fit_by(keys, self.one, has)
        } else {
            let kept = |j: usize| self.kept_copy(keys, j).is_some() || held[j - 1].1;
            super::snaps::hit(keys, self.named.every, BLOCK, kept, |j| pg.pages.fit_by(&keys[..j], self.one, has)) / BLOCK
        };
        if n == 0 {
            return (0, Vec::new());
        }
        let mut want: Vec<usize> = pg.pages.lacks(keys, n, self.one).into_iter().map(|l| l.key).collect();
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
        let (n, chunk) = (to / BLOCK, self.one);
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
        self.host_copy(Which::Blocks(&taken), false)?;
        if !self.cuts() && self.kept_copy(keys, n).is_none() {
            self.host_states_leave(keys[n - 1], super::snaps::Kind::Boundary)?;
        }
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

    /// Each 12-bit ring's pages of `twelve` ((block, its bytes on the host)) loaded into the ring's pool with chunks and slabs lent anew (`Lib::kv_load`): the
    /// images laid one after another in the staging memory, which the loads read, each ring's by one load, and a wait where the memory is full and at the end.
    fn host_pages_load(&self, twelve: &std::collections::BTreeMap<usize, Vec<(u32, &[u8])>>) -> Result<()> {
        if twelve.is_empty() {
            return Ok(());
        }
        let (Some(lx), Some(hx)) = (&self.lossless, &self.host_kv) else {
            return Err(Error("a 12-bit page copied back to an engine with no 12-bit pages".into()));
        };
        // (the staging memory whole: what is on its way out through it lands first)
        self.host_land(Land::All)?;
        let mut stage = hx.stage.borrow_mut();
        let (base, most) = (stage.host.ptr as u64, stage.parts.len() * stage.part);
        let mem = stage.host.as_slice_mut::<u8>();
        let mut to = 0;
        for (&r, pages) in twelve {
            let rp = lx.rings[r].as_ref().ok_or_else(|| Error(format!("ring {r} has no 12-bit pages")))?;
            if pages.iter().any(|&(b, kept)| b == 0 || b as usize >= rp.blocks || kept.len() > rp.image) {
                return Err(Error(format!("ring {r}: a block outside its pool of {} blocks, or more bytes than an image's {}", rp.blocks, rp.image)));
            }
            let mut rest = &pages[..];
            while !rest.is_empty() {
                let n = rest.len().min((most - to) / (rp.image + 4));
                if n == 0 {
                    if to == 0 {
                        return Err(Error(format!("ring {r}: an image of {} bytes past the staging memory's {most}", rp.image)));
                    }
                    self.dev.sync()?;
                    to = 0;
                    continue;
                }
                let list = to + n * rp.image;
                for (j, (b, kept)) in rest[..n].iter().enumerate() {
                    // (the slab's places of a page that is not raw are left as they are: the load does not read them)
                    mem[to + j * rp.image..][..kept.len()].copy_from_slice(kept);
                    mem[list + 4 * j..][..4].copy_from_slice(&b.to_ne_bytes());
                }
                // SAFETY: the ring's pool and its escape and raw pools (its geometry's), and its group's status; n images of the ring's form (kv_image_bytes each,
                // a multiple of 16, from a multiple of 16) and after them as many int32 blocks within the pool (checked above), each taken for this slot
                // (`take_blank`), which no step reads or writes until the slot's tables are copied after this; both within the staging memory and
                // written again only after the stream was waited for.
                unsafe {
                    self.lib.kv_load(
                        &rp.geom,
                        base + to as u64,
                        base + list as u64,
                        n as i64,
                        rp.pool.ptr,
                        rp.blocks as i64,
                        rp.layer,
                        lx.status[rp.group].ptr,
                        super::kvpages::RING,
                        self.dev.stream,
                    )?
                };
                to = (list + 4 * n).next_multiple_of(16).min(most);
                rest = &rest[n..];
            }
        }
        self.dev.sync()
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
        // (a check's: the last block of a group, wrong in its first ring)
        let wrong = match (0..shape.groups.len()).find(|&g| fresh.iter().any(|x| x.0 == g) && spoiled(g)) {
            Some(g) => {
                let i = fresh.iter().filter(|x| x.0 == g).map(|x| x.2).max().unwrap_or(0);
                Some((g, i, with_a_wrong_value(section(g, i)?[0], shape.groups[g].1[0].1)))
            }
            None => None,
        };
        let mut twelve: std::collections::BTreeMap<usize, Vec<(u32, &[u8])>> = std::collections::BTreeMap::new();
        let mut bytes = 0;
        for &(g, blk, i) in fresh {
            let sec = section(g, i)?;
            for (j, &(r, form)) in shape.groups[g].1.iter().enumerate() {
                let part: &[u8] = match &wrong {
                    Some((of, at, w)) if (*of, *at, 0) == (g, i, j) => w,
                    _ => sec[j],
                };
                match form {
                    RingForm::Bf16 { per, values } => {
                        // (a ring's part of a block is a small copy of pageable memory, which the driver may return from before it is on the device: all of
                        // them are waited for once, below)
                        let (ko, vo) = self.ring_off[r];
                        self.kc.write_later(ko as usize + blk as usize * per, &part[..per])?;
                        if values {
                            self.vc.write_later(vo as usize + blk as usize * per, &part[per..])?;
                        }
                        bytes += part.len();
                    }
                    RingForm::Twelve { .. } => {
                        bytes += part.len();
                        twelve.entry(r).or_default().push((blk, part));
                    }
                }
            }
        }
        self.kc.writes_done()?;
        self.host_pages_load(&twelve)?;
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
                    // (the host has them)
                    self.named.lru.sent(i);
                    let spoiled = asked(Fault::SpoiledStates);
                    // (those of a boundary before: of the sequence's start, which are zeros, where the copy brings none)
                    let before =
                        asked(Fault::EarlierStates).then(|| keys[..n - 1].iter().rev().find_map(|k| read.iter().find(|x| x.0 == *k)?.1.states.as_ref()));
                    let (states, spoiled) = (before.flatten().unwrap_or(states), spoiled || before == Some(None));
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
            held: None,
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

    /// Blocks sent together are each the bytes a copy of it alone gives (`encode`'s, a bf16 ring's keys then its values, a 12-bit page's image `compact`ed): each
    /// ring's one after another in the staging memory, none over another, a block that holds one group alone among blocks that hold both; a group whose page
    /// of the block is void goes without it, and a block left with no group is none.
    #[test]
    fn blocks_sent_together_are_the_bytes_of_each_sent_alone() {
        // (and where the numbers of a group's rings are not the next ones: a draft head's come after the model's, and those a head has none of are left out)
        let mut apart = shape();
        apart.groups[1].1.iter_mut().for_each(|r| r.0 += 3);
        [shape(), apart].iter().for_each(sent_together);
    }

    fn sent_together(s: &Shape) {
        let take: Vec<Owed> = [(11, vec![(0, 5), (1, 9)]), (12, vec![(0, 6), (1, 3)]), (13, vec![(1, 4)]), (14, vec![(0, 8)]), (15, vec![(0, 7), (1, 10)])]
            .into_iter()
            .map(|(key, blocks)| Owed { key, blocks, back: false })
            .collect();
        // (the made-up GPU: a ring's bytes of a block; the 12-bit ring's of block 6 raw, of 7 and 8 void)
        let pool = |ring: usize, form: RingForm, blk: u32| -> Vec<u8> {
            match form {
                RingForm::Bf16 { .. } => (0..form.bytes()).map(|i| (ring * 97 + blk as usize * 13 + i * 7) as u8).collect(),
                RingForm::Twelve { .. } => image(blk as u8, [0, RAW, VOID, VOID][blk as usize - 5], if blk == 5 { 3 } else { 0 }),
            }
        };
        let (at, nth, groups, end) = layout(s, &take);
        assert_eq!(groups, vec![vec![5, 6, 8, 7], vec![9, 3, 4, 10]]);
        assert_eq!(
            end,
            (0..5).map(|i| take[i].blocks.iter().map(|x| s.groups[x.0].1.iter().map(|r| r.1.staged()).sum::<usize>()).sum::<usize>()).sum::<usize>()
        );
        let (mut mem, mut written) = (vec![0xeeu8; end], vec![0; end]);
        for ((_, rings), blocks) in s.groups.iter().zip(&groups) {
            for &(r, form) in rings {
                for (j, &b) in blocks.iter().enumerate() {
                    let to = at[r] + j * form.staged()..at[r] + (j + 1) * form.staged();
                    written[to.clone()].iter_mut().for_each(|w| *w += 1);
                    mem[to].copy_from_slice(&pool(r, form, b));
                }
            }
        }
        assert!(written.iter().all(|&w| w == 1), "a byte of the staging memory is written once");
        for (o, nth) in take.iter().zip(&nth) {
            let ring = |g: usize, b: u32| -> Option<Vec<Vec<u8>>> {
                let one = |&(r, form): &(usize, RingForm)| match form {
                    RingForm::Bf16 { .. } => Some(pool(r, form, b)),
                    RingForm::Twelve { .. } => compact(&pool(r, form, b), form),
                };
                s.groups[g].1.iter().map(one).collect()
            };
            let alone: Vec<(usize, Vec<Vec<u8>>)> = o.blocks.iter().filter_map(|&(g, b)| ring(g, b).map(|r| (g, r))).collect();
            let got = assemble(s, o.key, nth, &at, &mem);
            assert_eq!(got, (!alone.is_empty()).then(|| encode(s, o.key, &alone, None).bytes), "block {}", o.key);
        }
        assert_eq!(assemble(s, 14, &nth[3], &at, &mem), None, "its one page is void");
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

    /// The time a step is expected to take is never more than the steps seen say it must: a few rows tell nothing of a large pass but that it takes as long as they do, a large
    /// pass tells its share of a small one, and drafts beside a reply's own row do not make its step a prompt's.
    #[test]
    fn a_short_step_does_not_say_that_a_long_one_takes_its_time_a_row() {
        let (mut p, near) = (Paces::default(), |a: f64, b: f64| (a - b).abs() < 1e-9);
        assert_eq!(p.expect(512), 0.0);
        p.took(1, 0.025);
        p.took(8, 0.027);
        assert!(near(p.expect(512), 0.027) && near(p.expect(8), 0.027) && near(p.expect(4), 0.025));
        p.took(512, 0.080);
        assert!(near(p.expect(512), 0.080) && near(p.expect(256), 0.040) && near(p.expect(1024), 0.080) && near(p.expect(1), 0.025));
        // (more steps of a few rows change nothing of it; a longer pass counts for a quarter, a shorter one at once)
        (0..100).for_each(|_| p.took(8, 0.027));
        assert!(near(p.expect(512), 0.080));
        p.took(512, 0.120);
        assert!(near(p.expect(512), 0.090));
        p.took(600, 0.060);
        assert!(near(p.expect(600), 0.060) && near(p.expect(512), 0.0512));
        // (the largest size takes every larger one)
        p.took(usize::MAX / 2, 1.0);
        assert!(near(p.expect(usize::MAX / 2), 1.0));
    }

    /// A pass that reads every row back (`Dyn::host_aside`) is no measure of a step of as many rows, and the step after it is one again.
    #[test]
    fn a_pass_that_reads_every_row_back_tells_no_pace() {
        let mut q = Queue::default();
        q.aside();
        assert_eq!(q.armed, None);
        q.armed = Some(Step { rows: 512, tells: true });
        q.aside();
        assert_eq!(q.armed.take(), Some(Step { rows: 512, tells: false }));
        q.armed = Some(Step { rows: 8, tells: true });
        assert_eq!(q.armed.take(), Some(Step { rows: 8, tells: true }));
    }

    /// What a check puts wrong in a block on its way back (`with_a_wrong_value`): other bytes of the same length, in a block that is read as a right one is, in bf16, in
    /// 12-bit pages and in a raw one.
    #[test]
    fn a_block_with_a_wrong_value_is_read_as_a_right_one_and_is_not_it() {
        let s = shape();
        let (bf, kv) = (s.groups[0].1[0].1, s.groups[0].1[1].1);
        for page in [image(7, RAW, 0), image(9, 0, 3)] {
            let rings = [vec![1u8; 128], compact(&page, kv).unwrap()];
            for wrong in 0..2 {
                let mut with = rings.clone();
                with[wrong] = with_a_wrong_value(&rings[wrong], [bf, kv][wrong]);
                assert_ne!(with[wrong], rings[wrong]);
                let b = encode(&s, 7, &[(0, with.to_vec())], None);
                let read = decode(&s, 7, &b).expect("lengths and flags are what they were");
                assert_eq!(read.section(0).unwrap(), &with.iter().map(|r| &r[..]).collect::<Vec<_>>()[..]);
            }
        }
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
        // (its page and its three chunks as they were, zeros in the places of the thirteen it does not hold, whatever the image's memory held there)
        let page = d.section(0).unwrap()[1];
        assert_eq!(page[..512 + 3 * CHUNK], plain[..512 + 3 * CHUNK]);
        assert!(plain[512 + 3 * CHUNK..512 + CHUNKS].iter().any(|&b| b != 0) && page[512 + 3 * CHUNK..].iter().all(|&b| b == 0));
        assert_eq!(d.states.unwrap(), vec![&states[..24], &states[24..]]);
        // a raw page keeps its slab; a block of group 1 alone, no states
        let b2 = encode(&s, 78, &[(0, vec![bf(128, 3), compact(&raw, kv).unwrap()])], None);
        let kept = decode(&s, 78, &b2).unwrap().section(0).unwrap()[1].to_vec();
        assert_eq!((&kept[..512], &kept[512 + CHUNKS..], kept.len()), (&raw[..512], &raw[512 + CHUNKS..], raw.len()));
        assert!(kept[512..512 + CHUNKS].iter().all(|&b| b == 0));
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
        // (the whole of its start, ten blocks; and the first six, where its prompt ended: their window is of blocks the sliding group passed as the reply was written, which are kept for the next
        // turn (`Pages::prompt_ends`), and come back by the same names with the same tokens)
        for start in [10, 6] {
            come_back(start, 6);
        }
    }

    /// `a_conversations_blocks_that_left_the_pools_come_back_from_the_host` for a next request that shares the conversation's first `start` blocks, whose prompt was `prompt` blocks.
    fn come_back(start: usize, prompt: usize) {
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
        let keys = crate::kv::block_names(root, &conv, &[]);
        p.prompt_ends(0, prompt * BLOCK, BLOCK, slack);
        for to in (32..=160).step_by(32) {
            assert!(p.grow(0, to));
            assert_eq!(out(&gpu, &mut p, &mut store), 0, "nothing leaves while there is room");
            write(&mut gpu, &p, 0, to - 32, &conv[..to]);
            for b in (to - 32) / BLOCK..to / BLOCK {
                p.name(0, b, keys[b]);
            }
        }
        p.release(0);
        // (a second request has begun with it)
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
    /// The executor's order of copies with the kernels absent (#569: a block is copied ahead of its going, or before the step that writes it, or not at all): a
    /// made-up GPU's pools and bytes as above, and the executor's own queue and choice of what a step writes (`Queue::take`, `step_blocks`). A conversation's
    /// blocks are named and given up; some of those the pools would give out next are copied ahead (`Pages::clean_next`). A prompt is then given its whole
    /// room at once, as the scheduler lets one in: every block it takes is owed, none is copied. Each pass sends first the owed blocks it is about to write,
    /// and one of the rest beside it. Held: nothing is sent for the blocks copied ahead; every block the host is given holds the conversation's tokens,
    /// though all of them have been written over on the GPU by the end; and the conversation's next turn finds its whole start on the host.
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
        let owe = |q: &mut Queue, leaving: Vec<Leaving>| q.owed.extend(leaving.into_iter().map(Owed::from));
        // (a copy: the block's bytes on the made-up GPU now, as `host_send` gathers them)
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
        let keys = crate::kv::block_names(crate::kv::block_root(0), &conv, &[]);
        assert!(p.grow(0, 320));
        write(&mut gpu, &p, 0, 0, &conv);
        (0..20).for_each(|b| p.name(0, b, keys[b]));
        p.release(0);
        // (a second request has begun with it)
        assert_eq!(p.adopt(1, &keys, slack), 320);
        p.release(1);
        // copied ahead: of the 5 blocks a growth takes first, 3 are free, so the 2 oldest named ones (the chain's end), each in both groups; told once
        let ahead: Vec<Leaving> = p.clean_next(&[], 8, 5, &[0, 1]).into_iter().filter_map(|k| p.tell(k, &[])).collect();
        assert_eq!(ahead.iter().map(|l| (l.key, l.blocks.len())).collect::<Vec<_>>(), vec![(keys[19], 2), (keys[18], 2)]);
        assert!(p.clean_next(&[], 8, 5, &[0, 1]).is_empty());
        owe(&mut q, ahead);
        assert!(q.owed.iter().all(|o| o.back) && copy(&gpu, &mut store, q.take(Which::All)) == 2);
        // another prompt of 352 tokens is let in: its whole room at once takes every block the conversation left but one in each group; those not copied
        // ahead are owed, and none of them is copied for being taken
        let other = toks(2, 352);
        assert!(p.grow(1, 352));
        owe(&mut q, write_order(p.take_leaving()));
        assert_eq!((q.owed.len(), store.blocks()), (17, 2));
        // (owed in the order its passes write them: the blocks are given out the oldest first, the conversation's end first, so its names run backwards)
        assert_eq!(q.owed.iter().map(|o| o.key).collect::<Vec<_>>(), keys[1..18].iter().rev().copied().collect::<Vec<_>>());
        // its passes of 32 tokens: each sends first what it writes of the owed, then one more beside its work
        let (mut first, mut beside) = (Vec::new(), 0);
        for from in (0..352).step_by(32) {
            let w = step_blocks(&p, &[(1, from, 32)]);
            first.push(copy(&gpu, &mut store, q.take(Which::Blocks(&w))));
            assert!(q.owed.iter().all(|o| o.blocks.iter().all(|b| !w.contains(b))), "a block the pass at {from} writes is owed still");
            let next: Vec<u128> = q.owed.iter().take(1).map(|o| o.key).collect();
            beside += copy(&gpu, &mut store, q.take(Which::Keys(&next)));
            write(&mut gpu, &p, 1, from, &other[..from + 32]);
        }
        // (the first pass wrote the three free blocks and blocks copied ahead; some later pass wrote owed ones, and some blocks went beside)
        assert!(first[0] == 0 && first.iter().sum::<usize>() > 0 && beside > 0, "{first:?} before the passes that wrote them, {beside} beside");
        assert_eq!((first.iter().sum::<usize>() + beside, q.owed.len()), (17, 0));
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
