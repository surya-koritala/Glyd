//! Paged keys and values for the description executor (R4b, #141; docs/design/runtime.md "Paged blocks for every attention kind"): a sequence's cache is the blocks it holds, not a room of
//! the whole context. A block is BLOCK tokens. Layers of one kind (a layer group: the sliding layers of a window, or the full ones) share one pool of blocks and one block table a sequence:
//! the table's entry b is the pool's block that holds the sequence's tokens b BLOCK .. b BLOCK + BLOCK - 1, in every layer of the group (each ring has its own bytes of the block). A
//! sliding group keeps only the blocks a step can still read, the window and a chunk behind the newest token; older ones go back to the pool.
//!
//! A block may be held by more than one sequence (`share`: a prompt that begins as another sequence does names that sequence's full blocks and runs only the rest). A block
//! counts its holders and goes back to its pool when the last gives it up. A shared block is never written: a sequence writes from its own length on, a shared block is full
//! and below the lengths of all who hold it, and a sequence cut back (`shrink`) into a block that others hold is cut to that block's start instead.
//!
//! A full block has a name (R4c: `kv::block_hash`, of its tokens and all before them, which the scheduler tells with `name`), and a pool finds its blocks by name. A named
//! block that no sequence holds is not free yet: it stays, with its bytes, until its pool needs a block, the oldest such going first (a sequence gives its blocks up last
//! block first, so a chain loses its end before its start). So a prompt finds the blocks of its start whether or not a sequence still holds them (`adopt`): a conversation's
//! system prompt after that conversation has grown past it (a sliding group gave those blocks up long ago) or has ended. A named block is never written: a cut back into
//! one that the sequence alone holds takes its name away first.
//!
//! In a model with sliding groups a start is found only where every sliding group still holds the window behind its end (`fit_by`), however much of it the full groups
//! hold: a conversation whose last window went is read again whole. So the blocks a sequence's window has passed are the first a pool takes for another use, before every
//! other named block no one holds, and a long prompt is read into the blocks it leaves behind before it takes other conversations' last windows. Except the windows a later
//! request is likely to go on from, which wait as the blocks of an ended sequence do (`kept`): the one behind the end of a prompt (`prompt_ends`: a chat template drops the
//! reply's thinking, so the next turn often parts from this one there), the one behind the end of a start found by name (requests part there), and the one behind the end of
//! a start that the full groups hold and a sliding group had lost (`runs_again`: a shared start, seen a second time).
//!
//! A pool's block may cover more tokens than BLOCK (`covers`): DeepSeek-V4's compressed entries, one for every `ratio` tokens, are BLOCK entries a block, so a block of theirs covers
//! BLOCK `ratio` tokens (R4b, #141). Every question below is asked in tokens and each group answers it in its own blocks: a sequence of n tokens holds a compressed group's
//! blocks 0 .. n / covers (rounded up), the block that holds its tokens past the last full one too. Such a block is named for the block of BLOCK tokens that ends it (its entries
//! are of every token before), so a start is found by name in whole blocks of every group (`fit`), and a start shared at a place within one of them leaves that block to the
//! caller (`share`: rows.rs copies it).
//!
//! Block 0 of every pool is never given out: every entry a sequence does not hold names it, so a write the engine makes there (a graph's capture runs a step at position 0 of a sequence
//! that holds nothing) lands where no one reads. The kernels read a position through the table (`at_place` in kernels/attn.cu); this file is the host's side: which blocks a sequence
//! holds, and which entries changed since the tables were last copied to the GPU.
//!
//! With the host tier of KV pages on (#569, src/kv_host.rs; `hosted`), a named block that is taken for another use, or dropped for room, is said to be leaving
//! (`take_leaving`): its name and its blocks in every group that holds the name then, whose bytes are still the name's until the step that writes the taken
//! one, for the executor to copy to the host before that step (src/dynamic/kvhost.rs), and those that would go next are told ahead (`clean_next`). A block
//! copied so while its group keeps it (`Sent`) is not copied again when it goes; where the tier let the copy go for room meanwhile, it is copied again as it goes and
//! not ahead of that. A sliding group's block that a window has passed, and that lies in no window worth keeping, goes without a copy (`Pool::passed`): no request goes on
//! from there but one that parts in the middle of a text, and in a model whose sliding layers hold most of a block's bytes such blocks were most of what the tier held.
//! How often each was asked for is kept (`Asked`), and the names of the blocks
//! that left, so that a conversation whose blocks went without a copy is known when it comes back: a step waits for the copy of such a one's blocks only. A
//! start is then found by name on the GPU or on the host (`fit_by`): a sequence takes what the pools hold by name (`hold_named`) and is given blocks of its own
//! for what the host holds (`take_blank`), which the executor copies back into; they have their names once the copies have landed (`landed`).

use crate::ffi::Result;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Tokens a block.
pub const BLOCK: usize = 16;

/// R4b's deterministic capacity: the pages a pass that writes tokens `n` to `upto` of a sequence writes in a ring (each may be made raw by values that do not
/// compress, and take a slab of its raw pool: `Dyn::kv12_room`).
pub fn pages_written(n: usize, upto: usize) -> usize {
    if upto > n {
        (upto - 1) / BLOCK - n / BLOCK + 1
    } else {
        0
    }
}

/// The pages a growth of a sequence adds to what the step has promised it: its pass writes tokens `n` to `upto`, and `had` is the pages (first, end) the step's growths
/// before promised it (a prompt is asked for as it is let in and again before its pass; a sequence's tokens do not change within a step, so both begin at one page). The
/// pages to promise more, and the sequence's promised pages after.
pub fn pages_more(had: Option<(usize, usize)>, n: usize, upto: usize) -> (usize, (usize, usize)) {
    let new = (n / BLOCK, n / BLOCK + pages_written(n, upto));
    match had {
        Some((a, b)) => {
            let all = (a.min(new.0), b.max(new.1));
            ((all.1 - all.0) - (b - a), all)
        }
        None => (new.1 - new.0, new),
    }
}

/// Whether a pass whose pages need `need` slabs of each raw pool may begin: every pool has them free (`spare`) beside what is promised already (`taken`).
pub fn room(need: &[i64], spare: &[i64], taken: &[i64]) -> bool {
    need.iter().zip(spare).zip(taken).all(|((n, s), t)| *n <= s - t)
}

/// The 12-bit pools a growth or a copy back reads (src/dynamic/kvpages.rs `Gpu`, the engine's; a test's made-up ones).
pub trait Pools {
    /// The swap's stream waited for: its copies out have given their pages' slabs and chunks back, its copies back have taken theirs.
    fn land(&mut self) -> Result<()>;
    /// The named blocks no sequence holds dropped, their pages cleared (their slabs and chunks back).
    fn drop_idle(&mut self) -> Result<()>;
    /// Each raw pool's slabs and the escape chunks free as the pools count them, once the engine's stream has run what it was given.
    fn free(&mut self) -> Result<(Vec<i64>, i64)>;
}

/// R4b's deterministic capacity as the host keeps it (`Dyn::kv12_room`): each raw pool's rings (a page of each may be made raw, a slab of the pool), and what this
/// step's growths promised each pool and the pages (first, end) each slot was promised (a slot asked twice in a step is promised its pages once, and one that gives its
/// blocks up before the step runs takes its promise with it). Every page is counted once, where it is: the pools are read with nothing in flight on the swap's stream
/// (`counted`), so a copy back's pages move into the pools' counts at one point, the reading after it is issued, wherever its copy has got to. (Counted as promised
/// until the scheduler saw its sequence copied back, a copy that had landed was counted twice, by the pools and by that promise: on an A10 Gemma 4's KV-sharing case
/// was refused a decode step its plan had room for, 1 slab of the 3 a page takes left of a pool of 64, and the engine ended with an error.)
#[derive(Default)]
pub struct Ledger {
    rings: Vec<i64>,
    promised: Vec<i64>,
    asked: Vec<(usize, usize, usize)>,
}

impl Ledger {
    pub fn new(rings: Vec<i64>) -> Ledger {
        Ledger { promised: vec![0; rings.len()], rings, ..Default::default() }
    }

    /// The slabs `pages` pages of a sequence may take of each raw pool: a slab for every page of every 12-bit ring that draws on it.
    pub fn need(&self, pages: usize) -> Vec<i64> {
        self.rings.iter().map(|&r| r * pages as i64).collect()
    }

    /// Each raw pool's slabs and the escape chunks free beside what is promised, read with every copy on the swap's stream landed: the pools' counts are then what
    /// the pages hold, each counted once (a copy back's pages loaded, a copy out's given back).
    pub fn counted(&self, p: &mut impl Pools) -> Result<(Vec<i64>, i64)> {
        p.land()?;
        let (slabs, chunks) = p.free()?;
        Ok(((0..slabs.len()).map(|c| slabs[c] - self.promised[c]).collect(), chunks))
    }

    /// Whether `slabs` of each raw pool and `chunks` escape chunks are free beside what is promised (`counted`); where not, the named blocks no one holds dropped
    /// (their pages cleared) and counted again. A refusal is so from counts with nothing in flight.
    fn fits(&self, p: &mut impl Pools, slabs: &[i64], chunks: i64) -> Result<bool> {
        for attempt in 0..2 {
            if attempt == 1 {
                p.drop_idle()?;
            }
            let (free, cfree) = self.counted(p)?;
            if room(slabs, &free, &vec![0; slabs.len()]) && chunks <= cfree {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// A pass of sequence `slot`'s tokens `n` to `upto` (a chunk at most) may begin only where every raw pool has a slab for every page it writes beside what is promised
    /// (`fits`); its pages promised where it may.
    pub fn grow(&mut self, p: &mut impl Pools, slot: usize, n: usize, upto: usize) -> Result<bool> {
        let had = self.asked.iter().find(|a| a.0 == slot).map(|a| (a.1, a.2));
        let (more, pages) = pages_more(had, n, upto);
        let need = self.need(more);
        if need.iter().all(|&x| x == 0) {
            return Ok(true);
        }
        if !self.fits(p, &need, 0)? {
            return Ok(false);
        }
        self.promised.iter_mut().zip(&need).for_each(|(p, x)| *p += x);
        self.asked.retain(|a| a.0 != slot);
        self.asked.push((slot, pages.0, pages.1));
        Ok(true)
    }

    /// A copy back into the empty slot `slot` whose pages take `slabs` of each raw pool and `chunks` escape chunks as they load: whether they are free beside what is
    /// promised (`fits`). Once issued its pages are in the pools' counts from the next reading on.
    pub fn copy_back(&mut self, p: &mut impl Pools, slot: usize, slabs: &[i64], chunks: i64) -> Result<bool> {
        debug_assert!(self.asked.iter().all(|a| a.0 != slot), "a copy back into slot {slot}, which this step's growths promised pages");
        self.fits(p, slabs, chunks)
    }

    /// A step has run: what its growths promised is in the pools' counts now.
    pub fn stepped(&mut self) {
        self.promised.iter_mut().for_each(|p| *p = 0);
        self.asked.clear();
    }

    /// Slot `slot` gives its blocks up (released, or copied out to the host) before the step it was promised pages for has run: the promise goes with it.
    pub fn unpromise(&mut self, slot: usize) {
        if let Some(i) = self.asked.iter().position(|a| a.0 == slot) {
            let (_, first, end) = self.asked.swap_remove(i);
            let back = self.need(end - first);
            self.promised.iter_mut().zip(&back).for_each(|(p, x)| *p -= x);
        }
    }
}

/// What `glyd-engine usercheck CASE --cut-back` counts: the sequences cut back to go on within the tokens they hold (`Dyn::resume`), the entries of sliding groups the steps read, those of
/// them that held a token no step had written (`Pages::unwritten`), and the blocks given up for guessed tokens that were not kept, which a growth would have taken again, empty
/// (`Pages::span_from`).
#[cfg(feature = "dev")]
pub(crate) static CUT_BACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "dev")]
pub(crate) static WINDOW_READ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "dev")]
pub(crate) static LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "dev")]
pub(crate) static UNWRITTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One layer group's pool.
struct Pool {
    /// Tokens behind the newest a step may read (the window and a chunk); None: every token (full attention).
    keep: Option<usize>,
    /// Tokens a block covers: BLOCK, or BLOCK compressed entries' (DeepSeek-V4's: BLOCK `ratio`).
    covers: usize,
    /// Blocks not held, the lowest last (so the first given out are the lowest; with `pages_down` the highest last).
    free: Vec<u32>,
    blocks: u32,
    /// The sequences that hold each block (their table entries that name it).
    refs: Vec<u32>,
    /// Each block's name (0: none), and the named blocks by name.
    name: Vec<u128>,
    index: HashMap<u128, u32>,
    /// The named blocks no sequence holds, in the order they are taken for another use (`age`): those a sliding window has passed first (false), then the others (true), each
    /// by the time it was given up (`tick`), the oldest first.
    idle: BTreeMap<(bool, u64), u32>,
    age: Vec<(bool, u64)>,
    tick: u64,
    /// The blocks that lie in a window worth keeping, until they are taken for another use: they wait with the others though a window passes them. A block's and not its
    /// holder's, so that it does not turn on which of the sequences that hold it passes it last.
    kept: Vec<bool>,
    /// Names taken off blocks since `Pages::take_gone` (src/kv_events.rs).
    gone: Vec<u128>,
    /// R4d: each block's fence (0: none), the copy that may still read it (a swap's part: `Pages::release_fenced`), and the free blocks that have one, taken after the
    /// others (the first given up last, so taken first: a swap's first entries); the most recent fence of a block taken since `Pages::take_fence`.
    fence: Vec<u64>,
    cooling: Vec<u32>,
    hit: u64,
    /// #569: whether the named blocks this pool takes for another use or drops are told as leaving (the host tier is on), the blocks so told since
    /// `Pages::take_leaving` (block, name, the token its taker holds it for: `at`, which a growth sets as it takes each block, and whether its conversation
    /// came back: `comes_back`), and whether each block's bytes were copied to the host with its name while this pool kept it (`Sent`).
    hosted: bool,
    leaving: Vec<(u32, u128, usize, bool)>,
    /// The tokens its sequence held already when each block was taken for it (0 where a copy filled it): those of them that are the block's no step writes there (`unwritten`).
    held: Vec<usize>,
    at: usize,
    sent: Vec<Sent>,
    /// How often each block was asked for, and the names that left the pool: which blocks a step waits for the copy of (`comes_back`). And of the names that left,
    /// those whose conversation came back: what waits for its copy, or for its states', when the pool has its name no more.
    asked: Vec<Asked>,
    left: Left,
    left_back: Left,
}

/// #569: whether a named block's bytes were copied to the host with its name while its pool kept it: a block copied so is not copied again as it goes. `LetGo`: the host tier let that copy
/// go for room (`Pages::host_dropped`), and no request has asked for the block since. It is copied again as it goes, where its conversation came back (`Pool::goes_now`), and ahead of that once a request has asked for it
/// (`Pool::again`). `Spare`: the tier has no place for its conversation (`Pages::spare`), and it is not copied until a request has asked for it.
#[derive(Clone, Copy, PartialEq)]
enum Sent {
    No,
    Yes,
    LetGo,
    Spare,
}

/// How often a named block was asked for: by the request that ran its tokens alone; by a second one that began with them; or by a conversation that had been gone on
/// with already as it ran them (`Pages::on`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Asked {
    #[default]
    Once,
    Again,
    GoneOn,
}

/// The names of blocks that left a pool, the last LEFT to twice that many (about 9 MB at the most, and a pool has two of these): a request that runs the tokens of one
/// again is the second to begin with them.
#[derive(Default)]
struct Left {
    now: HashSet<u128>,
    before: HashSet<u128>,
}

/// The names `Left` holds at the least: chosen, not measured. 2 million tokens of conversations, more than 8 GiB of the computer's memory hold the keys and values of.
const LEFT: usize = 1 << 17;

impl Left {
    fn add(&mut self, key: u128) {
        if self.now.len() == LEFT {
            self.before = std::mem::take(&mut self.now);
        }
        self.now.insert(key);
    }
    fn has(&self, key: u128) -> bool {
        self.now.contains(&key) || self.before.contains(&key)
    }
}

/// Whether the pools give out their highest free block first (a development build's GLYD_ENGINE_PAGES_DOWN=1), where they give the lowest: a sequence's
/// blocks then run down the pool, so that every page edge it crosses is a jump from one block to the one before it in memory, never to the next. A check
/// that a kernel reads a position through the table, and a relative distance by the positions and not by the rows they are in (`usercheck --ref` of
/// Inkling's relative logits, gpu-tests.yml).
fn pages_down() -> bool {
    crate::tune!("GLYD_ENGINE_PAGES_DOWN").is_some_and(|v| v != "0")
}

impl Pool {
    /// A pool of `blocks` (block 0 never given out), the first given out the lowest, or with `down` the highest.
    fn new(blocks: u32, keep: Option<usize>, covers: usize, down: bool) -> Pool {
        let n = blocks.max(1);
        Pool {
            keep,
            covers,
            free: if down { (1..n).collect() } else { (1..n).rev().collect() },
            blocks: n,
            refs: vec![0; n as usize],
            name: vec![0; n as usize],
            index: HashMap::new(),
            idle: BTreeMap::new(),
            age: vec![(true, 0); n as usize],
            tick: 0,
            kept: vec![false; n as usize],
            gone: Vec::new(),
            fence: vec![0; n as usize],
            cooling: Vec::new(),
            hit: 0,
            hosted: false,
            leaving: Vec::new(),
            held: vec![0; n as usize],
            at: 0,
            sent: vec![Sent::No; n as usize],
            asked: vec![Asked::Once; n as usize],
            left: Left::default(),
            left_back: Left::default(),
        }
    }
    /// Whether block `b` is to be copied to the host before it goes: the tier is on, its bytes were not copied already, and a request may go on from it (`passed`).
    fn goes(&self, b: u32) -> bool {
        self.hosted && self.name[b as usize] != 0 && self.sent[b as usize] == Sent::No && !self.passed(b)
    }
    /// Whether block `b`'s bytes go to the host where it is taken now: where they are to be copied before that (`goes`), and where its conversation came back and the tier, which had
    /// them, let them go for room: copied ahead of its going again, they would push out the next (`Sent::LetGo`).
    fn goes_now(&self, b: u32) -> bool {
        self.goes(b) || self.hosted && self.sent[b as usize] == Sent::LetGo && self.comes_back(b) && !self.passed(b)
    }
    /// Whether named block `b` is one that a sliding window has moved past and that lies in no window worth keeping: no sequence holds it, and it waits with those that are taken first
    /// (`give`). A full group's never is. Where a later request parts from its text there, the window before that place is run again once and kept from then on (`Pages::runs_again`).
    fn passed(&self, b: u32) -> bool {
        self.refs[b as usize] == 0 && !self.age[b as usize].0
    }
    /// Whether block `b` was asked for more than once: a step that needs its place waits for its copy. A conversation that is never gone on with is most of what
    /// leaves a busy server's pools, and waiting for its copy took time from the replies that ran and saved none: it is copied beside the steps, or not at all.
    fn comes_back(&self, b: u32) -> bool {
        self.asked[b as usize] != Asked::Once
    }
    /// A request begins with block `b`: whether it goes on with a conversation (the block was asked for once until now, or its conversation was gone on with before), and
    /// not with a start that many share. Where the host tier let the block's copy go, it is to be copied again from now on.
    fn again(&mut self, b: u32) -> bool {
        if matches!(self.sent[b as usize], Sent::LetGo | Sent::Spare) {
            self.sent[b as usize] = Sent::No;
        }
        let a = &mut self.asked[b as usize];
        let on = *a != Asked::Again;
        if *a == Asked::Once {
            *a = Asked::Again;
        }
        on
    }
    /// Named block `b`, which no one holds, about to lose its name for another use: told as leaving where it is copied to the host now (`goes_now`), its name kept (`left`).
    fn leave(&mut self, b: u32) {
        if self.goes_now(b) {
            self.leaving.push((b, self.name[b as usize], self.at, self.comes_back(b)));
        }
        if self.hosted && self.name[b as usize] != 0 {
            self.left.add(self.name[b as usize]);
            if self.comes_back(b) {
                self.left_back.add(self.name[b as usize]);
            }
        }
    }
    /// Blocks that can be had now: the free, and the named ones no sequence holds.
    fn available(&self) -> usize {
        self.free.len() + self.cooling.len() + self.idle.len()
    }
    /// A block for one holder, with no name: a free one (one no copy reads first), else the first of the named ones that no sequence holds (`idle`). Its fence, where it has
    /// one, is the caller's to wait for (`hit`).
    fn take(&mut self) -> Option<u32> {
        let b = match self.free.pop().or_else(|| self.cooling.pop()) {
            Some(b) => b,
            None => {
                let (&age, &b) = self.idle.iter().next()?;
                self.idle.remove(&age);
                self.leave(b);
                self.unname(b);
                b
            }
        };
        self.refs[b as usize] = 1;
        self.kept[b as usize] = false;
        self.held[b as usize] = 0;
        self.hit = self.hit.max(std::mem::take(&mut self.fence[b as usize]));
        Some(b)
    }
    /// One holder gives block `b` up. When it was the last: free again, or, named, there until the pool needs it: with `passed` (the holder's window has moved past it), before
    /// every block given up otherwise, unless it lies in a window worth keeping.
    fn give(&mut self, b: u32, passed: bool) {
        let r = &mut self.refs[b as usize];
        debug_assert!(*r > 0, "block {b} given up twice");
        *r = r.saturating_sub(1);
        if *r > 0 {
            return;
        }
        if self.name[b as usize] == 0 {
            if self.fence[b as usize] > 0 {
                self.cooling.push(b);
            } else {
                self.free.push(b);
            }
        } else {
            self.tick += 1;
            self.age[b as usize] = (!passed || self.kept[b as usize], self.tick);
            self.idle.insert(self.age[b as usize], b);
        }
    }
    /// One holder more of block `b`, which is held or waits by its name: found by it, for a request that goes on from there, as others may (`again`'s answer).
    fn hold(&mut self, b: u32) -> bool {
        if self.refs[b as usize] == 0 {
            self.idle.remove(&self.age[b as usize]);
        }
        self.refs[b as usize] += 1;
        self.kept[b as usize] = true;
        self.again(b)
    }
    /// Block `b` has no name any more (it is about to be written, or used for something else).
    fn unname(&mut self, b: u32) {
        let n = std::mem::take(&mut self.name[b as usize]);
        (self.sent[b as usize], self.kept[b as usize], self.asked[b as usize]) = (Sent::No, false, Asked::Once);
        if n != 0 {
            self.index.remove(&n);
            self.gone.push(n);
        }
    }
}

/// #569: a named block leaving the pools (`Pages::take_leaving`): its name, and its block in every group that holds the name now (group, block), each of whose
/// bytes is the name's until the step that writes the one taken; and the first token of its taker's that a block of it was taken for (0 where it was not
/// taken for a sequence's growth): the order in which a prompt's passes write the blocks it took. `back`: its conversation was asked for more than once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Leaving {
    pub key: u128,
    pub blocks: Vec<(usize, u32)>,
    pub at: usize,
    pub back: bool,
}

/// #569: an entry a sequence taking a start lacks in the pools (`Pages::lacks`): its group, its table entry, and the index among the start's names of the name
/// that ends it (the block of BLOCK tokens: a compressed group's block is named for the last such block it covers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lack {
    pub group: usize,
    pub entry: usize,
    pub key: usize,
}

/// What is known of a sequence's entries in a group: those before `none` and those from `end` on hold no block, and those from `from` up to `to` each hold one. `Pages::mark`, which
/// every change of an entry goes through, keeps it true.
#[derive(Clone, Copy, Debug, Default)]
struct Known {
    none: usize,
    end: usize,
    from: usize,
    to: usize,
}

impl Known {
    /// Whether it is true of the entries `tab`.
    fn holds(&self, tab: &[u32]) -> bool {
        tab[..self.none].iter().chain(&tab[self.end..]).all(|&b| b == 0) && tab[self.from..self.to].iter().all(|&b| b != 0)
    }

    /// Entry `b` holds a block from now on, or none.
    fn change(&mut self, b: usize, holds: bool) {
        if holds {
            (self.none, self.end) = (self.none.min(b), self.end.max(b + 1));
        } else if b == self.from {
            // (a window that moves on gives its first entry back)
            self.from = (b + 1).min(self.to);
        } else if (self.from..self.to).contains(&b) {
            self.to = b;
        }
    }

    /// The first of the entries from `from` up to `hi` that may hold no block.
    fn past(&self, from: usize, hi: usize) -> usize {
        if (self.from..=self.to).contains(&from) {
            self.to.clamp(from, hi.max(from))
        } else {
            from
        }
    }

    /// The entries from `from` up to `hi` each hold a block, and those before `lo` none.
    fn grown(&mut self, lo: usize, from: usize, hi: usize) {
        self.none = self.none.max(lo);
        match (self.from..=self.to).contains(&from) {
            true => self.to = self.to.max(hi),
            false => (self.from, self.to) = (from, hi),
        }
    }
}

/// The blocks every sequence holds in every group.
pub struct Pages {
    pools: Vec<Pool>,
    /// [slot][group]: the block of each of the sequence's table entries (0: none).
    tabs: Vec<Vec<Vec<u32>>>,
    /// [slot][group]: the entries changed since `take_dirty`, as a range.
    dirty: Vec<Vec<Option<(usize, usize)>>>,
    /// [slot][group]: what is known of the sequence's entries without a look at them (`Known`), so that growing by a token does not walk its whole text.
    known: Vec<Vec<Known>>,
    /// [slot][group]: the first entry the sequence ever held. 0 for one that began at its first token; a sequence that shared a start holds a sliding group's blocks from
    /// the window before that start on, and the entries before were never its own: `grow` gives it no block there (an empty block is not the tokens' keys and values, and a
    /// later cut back to before the start's end would read it as if it were).
    floor: Vec<Vec<usize>>,
    /// [slot]: the places a later request is likely to go on from in the sequence, whose windows are kept as it passes them, each as the first and the last such place, in
    /// tokens (0, 0: none): its prompt's end (`prompt_ends`), and the end of a start it runs again for a window that was lost (`runs_again`).
    ends: Vec<[(usize, usize); 2]>,
    /// [slot]: how far apart the places are that a start is gone on from, and the most tokens of a pass, as `prompt_ends` said them (None: nothing said, and `release` keeps all it gives up).
    places: Vec<Option<(usize, usize)>>,
    /// [slot]: whether the sequence goes on with a conversation, by the last block of its start (`Pool::again`), a block of it that had left the pools, or the slot
    /// that was kept for it (`goes_on`): the blocks it adds are of a conversation that comes back, and go to the host as they leave.
    on: Vec<bool>,
    /// [slot]: whether the host tier has no place for the blocks the sequence adds (`spare`).
    spare: Vec<bool>,
    /// The most tokens a sequence holds, in blocks of BLOCK.
    most: usize,
}

/// The first token a step at `upto` reads through a window of `window` tokens. A sequence goes on from a place before its end where every layer still holds what is read
/// from here on, and nowhere else, however its keys and values are held: in blocks (`Pages::cut_len`) or in a ring of its own (`ring_holds`).
pub(crate) fn reads_from(upto: usize, window: usize) -> usize {
    upto.saturating_sub(window)
}

/// Whether a ring of `cap` rows still holds what a step at `upto` reads through its window, where the furthest token ever written into it is the one before `end` (`Written`):
/// token p is at row p modulo `cap`, so a row further on than a turn of the ring is gone, also where the sequence was cut back since to before what took its place.
pub(crate) fn ring_holds(cap: usize, window: usize, end: usize, upto: usize) -> bool {
    end <= reads_from(upto, window) + cap
}

/// How far each slot's rings were ever written while its sequence was not begun anew: the tokens it held before a cut, and the rows a pass wrote past its end (guesses that
/// were let go, a pass that failed), stay in a ring after the sequence holds fewer.
#[derive(Default)]
pub(crate) struct Written(Vec<usize>);

impl Written {
    /// Slot `slot`'s rings are written up to token `end`.
    pub fn to(&mut self, slot: usize, end: usize) {
        if self.0.len() <= slot {
            self.0.resize(slot + 1, 0);
        }
        self.0[slot] = self.0[slot].max(end);
    }

    /// The sequence of `slot`, whose rings were written up to token `end`, holds `n` tokens now. With none it begins anew: every row it reads from then on it has written since.
    pub fn holds(&mut self, slot: usize, end: usize, n: usize) {
        self.to(slot, end);
        if n == 0 {
            self.0[slot] = 0;
        }
    }

    /// The end of what was written into the rings of `slot`, whose sequence has written up to token `end` as it is.
    pub fn end(&self, slot: usize, end: usize) -> usize {
        self.0.get(slot).map_or(end, |&far| far.max(end))
    }
}

impl Pages {
    /// Pools of `blocks[g]` blocks (block 0 among them) for the groups, each keeping `keep[g]` tokens behind (None: all), for `slots` sequences of at most `ctx` tokens.
    pub fn new(blocks: &[u32], keep: &[Option<usize>], slots: usize, ctx: usize) -> Pages {
        Pages::covering(blocks, keep, &vec![BLOCK; blocks.len()], slots, ctx)
    }

    /// `new` with group g's blocks covering `covers[g]` tokens each (a multiple of BLOCK; more than BLOCK only for a full group: compressed entries').
    pub fn covering(blocks: &[u32], keep: &[Option<usize>], covers: &[usize], slots: usize, ctx: usize) -> Pages {
        Pages::ordered(blocks, keep, covers, slots, ctx, pages_down())
    }

    /// `covering`, each pool giving out its highest free block first where `down` (`pages_down`).
    fn ordered(blocks: &[u32], keep: &[Option<usize>], covers: &[usize], slots: usize, ctx: usize, down: bool) -> Pages {
        debug_assert!(covers.iter().zip(keep).all(|(&c, k)| c % BLOCK == 0 && c > 0 && (c == BLOCK || k.is_none())));
        let pools = blocks.iter().zip(keep).zip(covers).map(|((&b, &k), &c)| Pool::new(b, k, c, down)).collect::<Vec<_>>();
        let tabs = (0..slots).map(|_| pools.iter().map(|p| vec![0u32; ctx.div_ceil(p.covers)]).collect()).collect();
        let dirty = (0..slots).map(|_| vec![None; pools.len()]).collect();
        let floor = vec![vec![0; pools.len()]; slots];
        let known = vec![vec![Known::default(); pools.len()]; slots];
        Pages {
            pools,
            tabs,
            dirty,
            known,
            floor,
            ends: vec![Default::default(); slots],
            places: vec![None; slots],
            on: vec![false; slots],
            spare: vec![false; slots],
            most: ctx.div_ceil(BLOCK),
        }
    }

    /// Tokens a block of group `g` covers.
    pub fn covers(&self, g: usize) -> usize {
        self.pools[g].covers
    }

    /// Group `g`'s table entry that holds the tokens from `at` on where it is not a whole block (a block of `covers` tokens a sequence of `at` tokens holds part of).
    pub fn partial(&self, g: usize, at: usize) -> Option<usize> {
        let c = self.pools[g].covers;
        (!at.is_multiple_of(c)).then_some(at / c)
    }

    pub fn groups(&self) -> usize {
        self.pools.len()
    }

    /// Blocks that can be had in group `g` (free, or named and held by no sequence), and all of its blocks but block 0.
    pub fn free(&self, g: usize) -> (usize, usize) {
        (self.pools[g].available(), self.pools[g].blocks as usize - 1)
    }

    /// How many more sequences of `tokens` tokens, grown in passes of at most `slack` tokens, the pools hold now (#589): in each group the blocks that can be had
    /// (`free`), and those the sequences in the slots `giving` hold and no other does (finished sequences kept for a next turn, which give their blocks up
    /// when room is wanted), over the entries one such sequence holds at most (a full group's for every token; a sliding group's for its window and a pass,
    /// and the blocks they straddle), the fewest of the groups'. None where no group has blocks.
    pub fn room_for(&self, tokens: usize, slack: usize, giving: &[usize]) -> Option<usize> {
        self.pools
            .iter()
            .enumerate()
            .map(|(g, p)| {
                let all = tokens.div_ceil(p.covers).max(1);
                let need = match p.keep {
                    None => all,
                    Some(k) => all.min((k + slack).div_ceil(BLOCK) + 1),
                };
                let mut held: HashMap<u32, u32> = HashMap::new();
                for &s in giving.iter().filter(|&&s| s < self.tabs.len()) {
                    for &b in self.tabs[s][g].iter().filter(|&&b| b != 0) {
                        *held.entry(b).or_insert(0) += 1;
                    }
                }
                let given = held.iter().filter(|&(&b, &n)| p.refs[b as usize] == n).count();
                (p.available() + given) / need
            })
            .min()
    }

    /// The most tokens one sequence can hold with nothing else holding blocks: a full group's blocks (but block 0) a BLOCK each; a sliding group no limit where it holds a window and a chunk
    /// (and the blocks they straddle), else what its blocks hold less one. None: no group limits it.
    pub fn capacity(&self) -> Option<usize> {
        self.pools
            .iter()
            .filter_map(|p| {
                let usable = p.blocks as usize - 1;
                match p.keep {
                    None => Some(usable * p.covers),
                    Some(k) if usable >= k.div_ceil(BLOCK) + 1 => None,
                    Some(_) => Some(usable.saturating_sub(1) * BLOCK),
                }
            })
            .min()
    }

    /// The table entries sequence `slot` needs to hold its first `upto` tokens in group `g`: from the first a step may still read to the last.
    fn span(&self, g: usize, upto: usize) -> (usize, usize) {
        let c = self.pools[g].covers;
        let hi = upto.div_ceil(c);
        let lo = match self.pools[g].keep {
            Some(k) => upto.saturating_sub(k) / c,
            None => 0,
        };
        (lo.min(hi), hi)
    }

    /// The entries sequence `slot`, which holds its first `n` tokens, holds in group `g` to grow to `upto` in passes of at most `slack` tokens: where one pass gets there, `span`; where it
    /// takes several, in a sliding group as many entries as `span` has, from the first its next pass reads on (the passes after take theirs as the window moves, giving back what it
    /// leaves). And within them the first entry the sequence is given a block for: none before the first it ever held (`floor`), and none that its next pass, from token `n`, reads no
    /// more: guessed tokens' room moved the window on, and with those that are not kept taken back the block it gave up is not asked for again.
    fn span_from(&self, slot: usize, g: usize, n: usize, upto: usize, slack: usize) -> (usize, usize, usize) {
        let (lo, hi) = self.span(g, upto);
        let (near, _) = self.span(g, upto.min(n + slack));
        let hi = hi.min(near + (hi - lo));
        let read = self.pools[g].keep.map_or(0, |k| n.saturating_sub(k.saturating_sub(slack)) / self.pools[g].covers);
        (near, near.max(self.floor[slot][g]).max(read).min(hi), hi)
    }

    /// Sequence `slot` given the blocks for its first `upto` tokens in every group, and its sliding groups' blocks a step can no longer read given back; false where some group has too
    /// few free (then nothing changes).
    pub fn grow(&mut self, slot: usize, upto: usize) -> bool {
        self.grow_from(slot, upto, upto, 0)
    }

    /// `grow` for a sequence that holds its first `n` tokens and goes on to `upto` in passes of at most `slack` tokens (a prompt's room, taken at once as the scheduler lets it in):
    /// a full group's blocks to `upto`; a sliding group's, where that is more than a pass, from what its next pass reads on, no more of them than `upto`'s window and a chunk.
    /// (The blocks of `upto`'s own window instead left a pool of one sequence's window and a chunk none for the first pass, whose growth then failed each time the sequence was
    /// let in again: one-user serve of Gemma 4 never answered a prompt longer than its window and a chunk. And they gave back the window before `n`, which the next pass reads.)
    pub fn grow_from(&mut self, slot: usize, n: usize, upto: usize, slack: usize) -> bool {
        if upto.div_ceil(BLOCK) > self.most {
            return false;
        }
        for g in 0..self.pools.len() {
            let (lo, from, hi) = self.span_from(slot, g, n, upto, slack);
            let known = self.known[slot][g];
            debug_assert!(known.holds(&self.tabs[slot][g]), "{known:?}");
            let need = (known.past(from, hi)..hi).filter(|&b| self.tabs[slot][g][b] == 0).count();
            // (blocks this call gives back come first: those it alone holds)
            let back = (known.none.min(lo)..lo).filter(|&b| self.tabs[slot][g][b] != 0 && self.pools[g].refs[self.tabs[slot][g][b] as usize] == 1).count();
            if need > self.pools[g].available() + back {
                return false;
            }
        }
        for g in 0..self.pools.len() {
            let (lo, from, hi) = self.span_from(slot, g, n, upto, slack);
            for b in self.known[slot][g].none.min(lo)..lo {
                let blk = std::mem::take(&mut self.tabs[slot][g][b]);
                if blk != 0 {
                    self.pools[g].kept[blk as usize] |= self.goes_on_from(slot, g, b, slack);
                    self.pools[g].give(blk, true);
                    self.mark(slot, g, b);
                }
            }
            #[cfg(feature = "dev")]
            LEFT_OUT
                .fetch_add((lo.max(self.floor[slot][g])..from).filter(|&b| self.tabs[slot][g][b] == 0).count() as u64, std::sync::atomic::Ordering::Relaxed);
            for b in self.known[slot][g].past(from, hi)..hi {
                if self.tabs[slot][g][b] == 0 {
                    // (the token the block is taken for: the passes write a prompt's blocks in that order, and the host tier's copies go in it)
                    self.pools[g].at = b * self.pools[g].covers;
                    let blk = self.pools[g].take().expect("counted above");
                    self.pools[g].held[blk as usize] = n;
                    self.tabs[slot][g][b] = blk;
                    self.mark(slot, g, b);
                }
            }
            self.pools[g].at = 0;
            self.known[slot][g].grown(lo, from, hi);
        }
        true
    }

    /// How many of the entries a step of sequence `slot` from its token `n` on reads in its sliding groups (`slack` as `shrink`'s) hold a token no step has written, and how many it
    /// reads: entries with no block, and those whose block the sequence was given when it was past that token (`held`). Every one is a fault (`glyd-engine usercheck CASE --cut-back`
    /// counts them).
    pub fn unwritten(&self, slot: usize, n: usize, slack: usize) -> (usize, usize) {
        let of = |p: &Pool, tab: &[u32]| {
            let first = p.keep.map_or(0, |k| (n + 1).saturating_sub(k.saturating_sub(slack)));
            let bad = |b: usize| tab[b] == 0 || p.held[tab[b] as usize] > first.max(b * p.covers);
            let read = first / p.covers..n.div_ceil(p.covers);
            (read.clone().filter(|&b| bad(b)).count(), read.len())
        };
        let sliding = self.pools.iter().zip(&self.tabs[slot]).filter(|(p, _)| p.keep.is_some() && p.covers == BLOCK);
        sliding.map(|(p, tab)| of(p, tab)).fold((0, 0), |a, x| (a.0 + x.0, a.1 + x.1))
    }

    /// The table entries sequence `slot` holds in each group among the blocks of its first `upto` tokens, and its floor in each (R4d: what a swap copies, and what `restore`
    /// takes again).
    pub fn held_entries(&self, slot: usize, upto: usize) -> (Vec<Vec<usize>>, Vec<usize>) {
        let entries = (0..self.pools.len())
            .map(|g| (0..upto.div_ceil(self.pools[g].covers).min(self.tabs[slot][g].len())).filter(|&b| self.tabs[slot][g][b] != 0).collect())
            .collect();
        (entries, self.floor[slot].clone())
    }

    /// Empty sequence `slot` given a block of its own for each table entry `entries[g]` in every group, and the floors `floor` (what `held_entries` said of a sequence swapped to the host,
    /// whose blocks are copied back into these); false where some group has too few (nothing changes).
    pub fn restore(&mut self, slot: usize, entries: &[Vec<usize>], floor: &[usize]) -> bool {
        if self.tabs[slot].iter().any(|t| t.iter().any(|&b| b != 0)) || entries.len() != self.pools.len() {
            return false;
        }
        if entries.iter().enumerate().any(|(g, e)| e.len() > self.pools[g].available() || e.iter().any(|&b| b >= self.tabs[slot][g].len())) {
            return false;
        }
        for (g, e) in entries.iter().enumerate() {
            self.floor[slot][g] = floor.get(g).copied().unwrap_or(0);
            for &b in e {
                self.tabs[slot][g][b] = self.pools[g].take().expect("counted above");
                self.mark(slot, g, b);
            }
        }
        true
    }

    /// Every block of sequence `slot` back in its pool, the last first (of the named ones, which stay until the pool needs them, the sequence's end is then the first to go
    /// and its start the last).
    pub fn release(&mut self, slot: usize) {
        self.release_fenced(slot, |_, _| 0);
    }

    /// `release` of a sequence whose blocks a copy still reads (R4d: a swap out, on a stream of its own): each block keeps the fence `fence(g, entry)` (a number, 0: none,
    /// later copies' larger) until it is taken again, whoever else holds it now. A block with a fence is taken after the free ones that have none (`take_fence` then says
    /// the largest fence taken, which the step that writes them waits for); of a sequence's, its first entries first.
    pub fn release_fenced(&mut self, slot: usize, fence: impl Fn(usize, usize) -> u64) {
        let from: Vec<usize> = (0..self.pools.len()).map(|g| self.goes_on_after(slot, g)).collect();
        for g in 0..self.pools.len() {
            self.floor[slot][g] = 0;
            for b in (0..self.tabs[slot][g].len()).rev() {
                let blk = std::mem::take(&mut self.tabs[slot][g][b]);
                if blk != 0 {
                    let f = &mut self.pools[g].fence[blk as usize];
                    *f = (*f).max(fence(g, b));
                    let passed = self.ends_passed(slot, g, b, from[g]);
                    self.pools[g].give(blk, passed);
                    self.mark(slot, g, b);
                }
            }
        }
        (self.ends[slot], self.places[slot], self.on[slot], self.spare[slot]) = (Default::default(), None, false, false);
    }

    /// Whether sequence `slot`, ended now, gives its entry `b` of group `g` up as one its window has passed: it is before `from`, the first that a request which goes on from the end of the
    /// text reads (`goes_on_after`), and in no window behind another place requests go on from (`goes_on_from`).
    fn ends_passed(&self, slot: usize, g: usize, b: usize, from: usize) -> bool {
        b < from && !self.places[slot].is_some_and(|(_, slack)| self.goes_on_from(slot, g, b, slack))
    }

    /// #569: the blocks, with their groups, that the sequences `slots` alone hold and would give up as passed if they ended now (`ends_passed`): none of them is to be copied to the host,
    /// though a sequence still holds it. A finished sequence keeps its slot until another needs it, and most of its blocks are copied while it does (`clean_next`, `tell`).
    pub fn passing(&self, slots: &[usize]) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        for (g, p) in self.pools.iter().enumerate().filter(|(_, p)| p.keep.is_some()) {
            for &s in slots {
                let (tab, from) = (&self.tabs[s][g], self.goes_on_after(s, g));
                let gives = |&b: &usize| tab[b] != 0 && p.refs[tab[b] as usize] == 1 && !p.kept[tab[b] as usize] && self.ends_passed(s, g, b, from);
                out.extend((0..from.min(tab.len())).filter(gives).map(|b| (g, tab[b])));
            }
        }
        out
    }

    /// The first entry of group `g` that a request which goes on from the end of sequence `slot`'s text reads: from the last place in it, or the one a block or more before its end
    /// (`prompt_ends`). A sliding group's sequence holds a pass more than its window, and those entries no such request reads.
    fn goes_on_after(&self, slot: usize, g: usize) -> usize {
        let Some((every, slack)) = self.places[slot] else { return 0 };
        let named = |(t, p): (&Vec<u32>, &Pool)| t.iter().rposition(|&b| b != 0 && p.name[b as usize] != 0).map_or(0, |b| (b + 1) * p.covers);
        let text = self.tabs[slot].iter().zip(&self.pools).map(named).max().unwrap_or(0);
        self.reach(g, text.saturating_sub(BLOCK) / every * every, slack)
    }

    /// The blocks sequence `slot` alone holds in each group that have no name (`release` gives them back free, their content read by no one again), with their entries.
    pub fn sole_unnamed(&self, slot: usize) -> Vec<Vec<(usize, u32)>> {
        (0..self.pools.len())
            .map(|g| {
                let p = &self.pools[g];
                self.tabs[slot][g]
                    .iter()
                    .enumerate()
                    .filter(|&(_, &b)| b != 0 && p.refs[b as usize] == 1 && p.name[b as usize] == 0)
                    .map(|(e, &b)| (e, b))
                    .collect()
            })
            .collect()
    }

    /// Every named block of group `g` that no sequence holds given its name up and freed (the start it held is not found again): the blocks, whose content no one reads.
    pub fn drop_idle(&mut self, g: usize) -> Vec<u32> {
        let p = &mut self.pools[g];
        let blocks: Vec<u32> = std::mem::take(&mut p.idle).into_values().collect();
        for &b in &blocks {
            p.leave(b);
            p.unname(b);
            if p.fence[b as usize] > 0 {
                p.cooling.push(b);
            } else {
                p.free.push(b);
            }
        }
        blocks
    }

    /// The largest fence of the blocks taken since the last call (0: none): the copy a step that writes them waits for first.
    pub fn take_fence(&mut self) -> u64 {
        self.pools.iter_mut().map(|p| std::mem::take(&mut p.hit)).max().unwrap_or(0)
    }

    /// The first tokens of a sequence a step at `upto` reads in group `g`, as a table entry: a sliding group's window behind `upto` (what `keep` holds less `slack`, a chunk),
    /// a full group's first.
    fn reach(&self, g: usize, upto: usize, slack: usize) -> usize {
        match self.pools[g].keep {
            Some(k) => reads_from(upto, k.saturating_sub(slack)) / self.pools[g].covers,
            None => 0,
        }
    }

    /// The prompt of sequence `slot` ends at its token `n`, and a start is gone on from at multiples of `every` tokens (a block, or the boundaries where a model's recurrent
    /// states are kept): the windows behind the last such places are kept as the sequence passes them, from the last one a block or more before the prompt's end (the same
    /// prompt asked again is looked for without its last token, and a next turn may part from this one within the few tokens that open the reply) to the last in it. The text's
    /// own end is such a place too, once the sequence is released (`slack` as `shrink`'s).
    pub fn prompt_ends(&mut self, slot: usize, n: usize, every: usize, slack: usize) {
        self.ends[slot][0] = (n.saturating_sub(BLOCK) / every * every, n / every * every);
        self.places[slot] = Some((every, slack));
    }

    /// Sequence `slot` runs again tokens of its start that the full groups hold to `upto`, a sliding group having lost the window there (`whole`): a start requests share,
    /// whose window is kept this time.
    pub fn runs_again(&mut self, slot: usize, upto: usize) {
        self.ends[slot][1] = (upto, upto);
    }

    /// Whether a request that goes on from one of the places `ends` of sequence `slot` reads entry `b` of the sliding group `g` (`slack` as `shrink`'s).
    fn goes_on_from(&self, slot: usize, g: usize, b: usize, slack: usize) -> bool {
        self.ends[slot].iter().any(|&(first, last)| self.reach(g, first, slack) <= b && b < last / self.pools[g].covers)
    }

    /// Whether sequence `slot` holds, in every group, the blocks a step at `upto` reads (a sliding group's from its window on; `slack` as `shrink`'s).
    fn reads_held(&self, slot: usize, upto: usize, slack: usize) -> bool {
        // (a development build's planted mistake: every window is said to be held, `rangecheck --steps --plant window`)
        if crate::tune!("GLYD_ENGINE_STEP_FAULT").is_some_and(|v| v == "window") {
            return true;
        }
        (0..self.pools.len()).all(|g| {
            let hi = upto.div_ceil(self.pools[g].covers);
            (self.known[slot][g].past(self.reach(g, upto, slack).min(hi), hi)..hi).all(|b| self.tabs[slot][g][b] != 0)
        })
    }

    /// What sequence `slot` would hold cut back to go on within its first `upto` tokens (`shrink`, which makes the cut): `upto`, or the start of the block `upto` is in
    /// where others hold that block too (it would be written from `upto` on). 0 where a group no longer holds what a step there reads: a sliding group gives up the
    /// blocks behind its window and `slack` tokens (a chunk: what `keep` holds beyond the window) as the sequence grows, so one that grew more than `slack` past the place
    /// cannot be cut there.
    pub fn cut_len(&self, slot: usize, upto: usize, slack: usize) -> usize {
        // (each group's block the place is in, where others hold it too: to its start; a group of larger blocks may move the place to before another's)
        let mut upto = upto;
        while let Some(at) = (0..self.pools.len())
            .filter_map(|g| self.partial(g, upto).filter(|&b| self.pools[g].refs[self.tabs[slot][g][b] as usize] > 1).map(|b| b * self.pools[g].covers))
            .min()
        {
            upto = at;
        }
        if !self.reads_held(slot, upto, slack) {
            return 0;
        }
        upto
    }

    /// Sequence `slot` cut back to go on within its first `upto` tokens, as one that had grown no further: the tokens it then holds (`cut_len`), and the blocks past
    /// them given up. 0, and nothing changes, where it cannot be cut there.
    pub fn shrink(&mut self, slot: usize, upto: usize, slack: usize) -> usize {
        let upto = self.cut_len(slot, upto, slack);
        if upto == 0 {
            return 0;
        }
        // (the block the cut is in is written from there on: it is no longer the tokens its name says, and a copy that read it, where it was another sequence's swapped out
        // and this one found it by name, is waited for as a block taken is)
        for g in 0..self.pools.len() {
            if let Some(b) = self.partial(g, upto) {
                let blk = self.tabs[slot][g][b];
                if blk != 0 {
                    let p = &mut self.pools[g];
                    p.unname(blk);
                    p.hit = p.hit.max(std::mem::take(&mut p.fence[blk as usize]));
                }
            }
        }
        // (the last first, as `release` gives them: of the named ones the end of what was cut off is the first to go)
        for g in 0..self.pools.len() {
            let hi = upto.div_ceil(self.pools[g].covers);
            for b in (hi..self.known[slot][g].end).rev() {
                let blk = std::mem::take(&mut self.tabs[slot][g][b]);
                if blk != 0 {
                    self.pools[g].give(blk, false);
                    self.mark(slot, g, b);
                }
            }
            self.known[slot][g].end = self.known[slot][g].end.min(hi);
        }
        upto
    }

    /// A request goes on in the slot kept for its conversation, with the blocks the sequence holds.
    pub fn goes_on(&mut self, slot: usize) {
        self.on[slot] = true;
        for (p, tab) in self.pools.iter_mut().zip(&self.tabs[slot]) {
            for &b in tab.iter().filter(|&&b| b != 0) {
                p.again(b);
            }
        }
    }

    /// Whether sequence `slot` holds every block a step at `upto` reads of its first `upto` tokens (a sliding group's from its window on; `slack` as `shrink`'s).
    pub fn holds(&self, slot: usize, upto: usize, slack: usize) -> bool {
        self.reads_held(slot, upto, slack)
    }

    /// The full blocks of the first `upto` tokens of sequence `from` named by sequence `to` as well, which must hold nothing: the tokens `to` then holds (a whole number of
    /// blocks), each of those blocks with one holder more. 0, and nothing changes, where `upto` is less than a block or `from` no longer holds what a step there reads (a
    /// sliding group's blocks behind its window; `slack` as `shrink`'s). Neither writes what the other reads: `to` goes on from the end of those blocks, `from` from its own
    /// length, which is past them. A group of larger blocks (`covers`) shares the whole ones; its block that holds the tokens past them (`partial`) is not shared, and `to`
    /// lacks it until it is given one with those tokens' entries (rows.rs copies them).
    pub fn share(&mut self, from: usize, to: usize, upto: usize, slack: usize) -> usize {
        let n = upto / BLOCK * BLOCK;
        if n == 0 || from == to || self.tabs[to].iter().any(|t| t.iter().any(|&b| b != 0)) {
            return 0;
        }
        let whole = |p: &Pages, g: usize| (p.reach(g, n, slack).min(n / p.pools[g].covers), n / p.pools[g].covers);
        for g in 0..self.pools.len() {
            let (lo, nb) = whole(self, g);
            if (lo..nb).any(|b| self.tabs[from][g][b] == 0) {
                return 0;
            }
        }
        for g in 0..self.pools.len() {
            let (lo, nb) = whole(self, g);
            self.floor[to][g] = lo;
            for b in lo..nb {
                let blk = self.tabs[from][g][b];
                self.pools[g].refs[blk as usize] += 1;
                self.on[to] = self.pools[g].again(blk);
                self.tabs[to][g][b] = blk;
                self.mark(to, g, b);
            }
        }
        n
    }

    /// #569: whether the host tier has no place for the blocks that sequence `slot` names from now on (`kv_host::HostPages::let_in`): they are not copied there, neither ahead of their going nor as
    /// they go, until a later request begins with them.
    pub fn spare(&mut self, slot: usize, on: bool) {
        self.spare[slot] = on;
    }

    /// Sequence `slot`'s block `b` is full, and `key` is its name (`kv::block_hash`): in every group that holds it, the block is found by that name from now on, unless
    /// another block of the group has the name already (two sequences that ran the same tokens side by side: the first stays the one that is found).
    pub fn name(&mut self, slot: usize, b: usize, key: u128) {
        if key == 0 || b >= self.most {
            return;
        }
        for g in 0..self.pools.len() {
            // (a group of larger blocks: its block that this one ends)
            let Some(e) = self.entry_ending(g, b) else { continue };
            let blk = self.tabs[slot][g][e] as usize;
            let p = &mut self.pools[g];
            debug_assert!(blk == 0 || p.name[blk] == 0 || p.name[blk] == key, "block {blk} named twice");
            if blk != 0 && p.name[blk] == 0 {
                match p.index.get(&key) {
                    // (two requests that begin alike, side by side)
                    Some(&b) => {
                        p.again(b);
                    }
                    None => {
                        p.name[blk] = key;
                        p.index.insert(key, blk as u32);
                        // (a block that left before: its tokens were run again for this sequence, which goes on with the conversation they are of)
                        let left = p.left.has(key);
                        p.asked[blk] = match self.on[slot] {
                            _ if left => Asked::Again,
                            true => Asked::GoneOn,
                            false => Asked::Once,
                        };
                        self.on[slot] |= left;
                        p.sent[blk] = if self.spare[slot] { Sent::Spare } else { Sent::No };
                    }
                }
            }
        }
        // (a name no group holds a block by, the sequence holding none of the block's: told gone at once, as one taken, so that what was told of it is undone)
        if self.pools.iter().all(|p| !p.index.contains_key(&key)) {
            self.pools[0].gone.push(key);
        }
    }

    /// #247: the names of every block the pools hold by name now (the pools are about to be made again: `Dyn::resize_cache_of`).
    pub fn names_held(&self) -> Vec<u128> {
        let mut out: Vec<u128> = self.pools.iter().flat_map(|p| p.index.keys().copied()).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// #247: names the pools before these held, told as gone with the next `take_gone` (the cache's events say they were removed).
    pub fn gone_too(&mut self, keys: Vec<u128>) {
        if let Some(p) = self.pools.first_mut() {
            p.gone.extend(keys);
        }
    }

    /// #569: the host tier is on (`on`): the named blocks the pools take for another use or drop are told as leaving from now on (`take_leaving`); off, not.
    /// Either way it starts with nothing: no block is told and not copied, none is marked as the host's.
    pub fn host_keep(&mut self, on: bool) {
        for p in &mut self.pools {
            p.hosted = on;
            // (a tier turned on is a new one, and one turned off is gone: nothing told is still to copy, and no block's bytes are the host's)
            p.leaving.clear();
            p.sent.fill(Sent::No);
            (p.left, p.left_back) = Default::default();
        }
    }

    /// #569: the named blocks told as leaving since the last call, by name in the order they went, each with its blocks in every group that holds the name now
    /// (those not copied already, which are marked so: their group keeps them, and they are not copied again when they go). Their bytes are the name's until the
    /// executor's next step writes a block taken: it copies them to the host before that.
    pub fn take_leaving(&mut self) -> Vec<Leaving> {
        let mut out: Vec<Leaving> = Vec::new();
        for g in 0..self.pools.len() {
            for (b, key, at, back) in std::mem::take(&mut self.pools[g].leaving) {
                // (a group's block of the name once: the first told)
                match out.iter_mut().find(|l| l.key == key) {
                    Some(l) if l.blocks.iter().any(|x| x.0 == g) => {}
                    Some(l) => {
                        l.blocks.push((g, b));
                        l.at = l.at.min(at);
                        l.back |= back;
                    }
                    None => out.push(Leaving { key, blocks: vec![(g, b)], at, back }),
                }
            }
        }
        for l in &mut out {
            for g in 0..self.pools.len() {
                if l.blocks.iter().any(|x| x.0 == g) {
                    continue;
                }
                let p = &mut self.pools[g];
                if let Some(&b) = p.index.get(&l.key).filter(|&&b| p.goes_now(b)) {
                    p.sent[b as usize] = Sent::Yes;
                    l.blocks.push((g, b));
                }
            }
            l.blocks.sort_unstable();
        }
        out
    }

    /// #569: the blocks told by the names `keys` were let go without a copy: what the pools still hold by one of them is no longer marked as sent. A sliding group's
    /// block goes long before the full group's of its name, which is told with it, and its conversation may come back in between: it is told again as it goes.
    pub fn uncopied(&mut self, keys: &[u128]) {
        for p in &mut self.pools {
            for b in keys.iter().filter_map(|k| p.index.get(k)) {
                p.sent[*b as usize] = Sent::No;
            }
        }
    }

    /// #569: group `g`'s blocks in the order it would give them out past its free ones: the named blocks no one holds, the oldest first, then those the
    /// sequences `slots` alone hold, the first of `slots` first: of each those it gives up as passed (`passing`), then the others, its last first (`release`).
    fn next_out<'a>(&'a self, g: usize, slots: &'a [usize], passing: &'a [(usize, u32)]) -> impl Iterator<Item = u32> + 'a {
        let p = &self.pools[g];
        let ends = slots.iter().flat_map(move |&s| {
            let sole = move |&b: &u32| b != 0 && p.refs[b as usize] == 1;
            let of = move |passed: bool| self.tabs[s][g].iter().rev().copied().filter(sole).filter(move |&b| passing.contains(&(g, b)) == passed);
            of(true).chain(of(false))
        });
        p.idle.values().copied().chain(ends)
    }

    /// #569: the names of the blocks the pools would give out next that the host has no copy of, `most` at most: in each group, of the `need` blocks a growth takes
    /// first (the free ones, then `next_out`'s: the named ones no one holds, then the ends of the sequences `slots`, which give theirs up next), the
    /// ones to copy (`Pool::goes`); the groups in the order `first` gives them (the caller's: the group whose blocks are the most bytes first), each group's first to
    /// go first. The executor copies them to the host beside the steps it runs (`tell`; src/dynamic/kvhost.rs), so that the next prompt's passes take blocks
    /// whose bytes are on the host already and wait for no copy. None where the tier is off.
    pub fn clean_next(&self, slots: &[usize], most: usize, need: usize, first: &[usize]) -> Vec<u128> {
        let (mut out, passing): (Vec<u128>, _) = (Vec::new(), self.passing(slots));
        for &g in first.iter().filter(|&&g| g < self.pools.len()) {
            let p = &self.pools[g];
            let n = if p.hosted { need.saturating_sub(p.free.len() + p.cooling.len()) } else { 0 };
            for b in self.next_out(g, slots, &passing).take(n).filter(|&b| p.goes(b) && !passing.contains(&(g, b))) {
                if out.len() == most {
                    return out;
                }
                if !out.contains(&p.name[b as usize]) {
                    out.push(p.name[b as usize]);
                }
            }
        }
        out
    }

    /// #569: the block named `key` told as `take_leaving` tells those taken, before it is, with its block in every group that holds the name: None where none does.
    /// It is marked as sent: it stays named and found, and when it is taken it is not told again (a named block is never written again, whoever holds it). `passing`: the blocks that will be
    /// given up as passed (`passing`), which are not told with it.
    pub fn tell(&mut self, key: u128, passing: &[(usize, u32)]) -> Option<Leaving> {
        let mut l = Leaving { key, blocks: Vec::new(), at: 0, back: false };
        for (g, p) in self.pools.iter_mut().enumerate() {
            if let Some(&b) = p.index.get(&key).filter(|&&b| p.sent[b as usize] != Sent::Spare && !p.passed(b) && !passing.contains(&(g, b))) {
                p.sent[b as usize] = Sent::Yes;
                l.back |= p.comes_back(b);
                l.blocks.push((g, b));
            }
        }
        (!l.blocks.is_empty()).then_some(l)
    }

    /// Whether the conversation of the block named `key` came back (`Pool::comes_back`), in any group that holds the name, or had come back when the block left.
    pub fn came_back(&self, key: u128) -> bool {
        self.pools.iter().any(|p| p.index.get(&key).map_or_else(|| p.left_back.has(key), |&b| p.comes_back(b)))
    }

    /// #569: the host tier no longer holds the blocks named `keys` (it let them go for room): a block the pools hold by one of them is copied to it again as the pools give it
    /// out, where its conversation came back (`Pool::goes_now`), and ahead of that only once a request has asked for it since (`Pool::again`). The tier lets its oldest go, and the pools
    /// give theirs out oldest first, so a block copied again at once would be the next to go, push out the one after it, and so on: a tier smaller than what waits by name would copy on
    /// every step, also with no request, and hold no more for it.
    pub fn host_dropped(&mut self, keys: &[u128]) {
        for p in &mut self.pools {
            for b in keys.iter().filter_map(|k| p.index.get(k)) {
                if p.sent[*b as usize] == Sent::Yes {
                    p.sent[*b as usize] = Sent::LetGo;
                }
            }
        }
    }

    /// #569: the names whose blocks' copies would be waited for if group `g` gave out `takes[g]` blocks now (`next_out`'s order, the sequences `slots` giving
    /// theirs up as the blocks no one holds run out), each with the groups whose block of it would go to the host with it (a bit a group): what a copy back
    /// of that many blocks has copied to the host first. A name two groups would give up is said once. And the blocks each group is short of even so.
    pub fn displaced(&self, takes: &[usize], slots: &[usize]) -> (Vec<(u128, u64)>, Vec<usize>) {
        let (mut out, mut short): (Vec<(u128, u64)>, Vec<usize>) = (Vec::new(), vec![0; self.pools.len()]);
        let passing = self.passing(slots);
        for (g, p) in self.pools.iter().enumerate() {
            if !p.hosted {
                continue;
            }
            let n = takes.get(g).copied().unwrap_or(0).saturating_sub(p.free.len() + p.cooling.len());
            short[g] = n.saturating_sub(self.next_out(g, slots, &passing).count());
            for b in self.next_out(g, slots, &passing).take(n).filter(|&b| p.goes_now(b) && p.comes_back(b) && !passing.contains(&(g, b))) {
                let key = p.name[b as usize];
                if out.iter().any(|x| x.0 == key) {
                    continue;
                }
                let also = (0..self.pools.len())
                    .filter(|&h| h != g && self.pools[h].index.get(&key).is_some_and(|&c| self.pools[h].goes_now(c) && !passing.contains(&(h, c))))
                    .fold(1u64 << g, |m, h| m | 1 << h);
                out.push((key, also));
            }
        }
        (out, short)
    }

    /// The names no block is found by any more since the last call (a block named so was taken for another use), each once: the cache's removed blocks
    /// (src/kv_events.rs).
    pub fn take_gone(&mut self) -> Vec<u128> {
        let mut out: Vec<u128> = self.pools.iter_mut().flat_map(|p| std::mem::take(&mut p.gone)).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Group `g`'s table entry whose block ends where block `b` of BLOCK tokens does (None: none ends there).
    fn entry_ending(&self, g: usize, b: usize) -> Option<usize> {
        let r = self.pools[g].covers / BLOCK;
        (b + 1).is_multiple_of(r).then(|| (b + 1) / r - 1)
    }

    /// The block of group `g` that `key` names now, if any.
    pub fn named(&self, g: usize, key: u128) -> Option<u32> {
        self.pools.get(g).and_then(|p| p.index.get(&key).copied())
    }

    /// The block group `g` gives after `n` others, in the order `Pool::take` takes them.
    #[cfg(any(test, feature = "dev"))]
    pub fn next(&self, g: usize, n: usize) -> Option<u32> {
        let p = self.pools.get(g)?;
        p.free.iter().rev().chain(p.cooling.iter().rev()).chain(p.idle.values()).nth(n).copied()
    }

    /// The longest start of a sequence whose full blocks are named `keys` (in order) that the pools hold by name and a step can go on from, taken by sequence `to`, which
    /// must hold nothing: the tokens `to` then holds (a whole number of blocks), each block with one holder more. A step at n blocks reads every block before in a full group
    /// and the window behind in a sliding one (`slack` as `shrink`'s), so that is what must be there: the most n such that it is. 0, and nothing changes: none.
    pub fn adopt(&mut self, to: usize, keys: &[u128], slack: usize) -> usize {
        if self.tabs[to].iter().any(|t| t.iter().any(|&b| b != 0)) {
            return 0;
        }
        let n = self.fit(keys, slack);
        for g in 0..self.pools.len() {
            let r = self.pools[g].covers / BLOCK;
            let lo = self.reach(g, n * BLOCK, slack).min(n / r);
            self.floor[to][g] = lo;
            for b in lo..n / r {
                let blk = self.pools[g].index[&keys[(b + 1) * r - 1]];
                self.on[to] = self.pools[g].hold(blk);
                self.tabs[to][g][b] = blk;
                self.mark(to, g, b);
            }
        }
        n * BLOCK
    }

    /// The blocks `adopt` would give a sequence whose full blocks are named `keys`: the most n such that every block a step at n blocks reads is held by name. (A group of
    /// larger blocks holds by name only its whole ones: n is a whole number of them.)
    pub fn fit(&self, keys: &[u128], slack: usize) -> usize {
        self.fit_by(keys, slack, |g, i| self.pools[g].index.contains_key(&keys[i]))
    }

    /// Whether a start the full groups hold may be lost for a window: there are full groups and sliding ones.
    pub fn loses_windows(&self) -> bool {
        self.pools.iter().any(|p| p.keep.is_none()) && self.pools.iter().any(|p| p.keep.is_some())
    }

    /// Whether a group slides: what a request goes on from there is the window behind its place alone, whole or not at all.
    pub fn slides(&self) -> bool {
        self.pools.iter().any(|p| p.keep.is_some())
    }

    /// The blocks `fit` would find were no window lost (`loses_windows`): those of a start whose full blocks are named `keys` that every full group holds by name,
    /// whatever the sliding ones have.
    pub fn whole(&self, keys: &[u128], slack: usize) -> usize {
        self.fit_by(keys, slack, |g, i| self.pools[g].keep.is_some() || self.pools[g].index.contains_key(&keys[i]))
    }

    /// `fit` where group `g` has the block named `keys[i]` wherever `has(g, i)` says so (#569: the pools' by name, or the host tier's copy of it).
    pub fn fit_by(&self, keys: &[u128], slack: usize, has: impl Fn(usize, usize) -> bool) -> usize {
        let mut n = keys.len().min(self.most);
        loop {
            let was = n;
            for (g, p) in self.pools.iter().enumerate().filter(|(_, p)| p.keep.is_none()) {
                // (its blocks named by the names of the blocks of BLOCK tokens that end them: its first block it lacks, or its last whole one, ends the start)
                let r = p.covers / BLOCK;
                let have = (0..n / r).position(|b| !has(g, (b + 1) * r - 1)).unwrap_or(n / r);
                n = if have < n / r || r > 1 { have * r } else { n };
            }
            // (a sliding group that lacks block b of the window behind n lacks it for every length from b + 1 to n: those windows hold b too)
            'fit: while n > 0 {
                for g in (0..self.pools.len()).filter(|&g| self.pools[g].keep.is_some()) {
                    let lo = self.reach(g, n * BLOCK, slack).min(n);
                    if let Some(b) = (lo..n).rev().find(|&b| !has(g, b)) {
                        n = b;
                        continue 'fit;
                    }
                }
                break;
            }
            if n == was {
                return n;
            }
        }
    }

    /// The entries every group has a sequence of `n` blocks (named `keys`, in order) read, from the first a step at its end reads: (group, entry, the index
    /// among `keys` of the name its block is found by). A group of larger blocks: its whole ones within the start.
    fn wanted(&self, n: usize, slack: usize) -> Vec<Lack> {
        let mut out = Vec::new();
        for g in 0..self.pools.len() {
            let r = self.pools[g].covers / BLOCK;
            let lo = self.reach(g, n * BLOCK, slack).min(n / r);
            out.extend((lo..n / r).map(|e| Lack { group: g, entry: e, key: (e + 1) * r - 1 }));
        }
        out
    }

    /// #569: the entries of a start of `n` blocks named `keys` (n no more than `fit_by` gives with the host tier's blocks) that the pools do not hold by name: those
    /// the host tier's copies are to fill.
    pub fn lacks(&self, keys: &[u128], n: usize, slack: usize) -> Vec<Lack> {
        self.wanted(n, slack).into_iter().filter(|l| !self.pools[l.group].index.contains_key(&keys[l.key])).collect()
    }

    /// #569: the empty sequence `to` given the blocks the pools hold by name of a start of `n` blocks named `keys` (each with one holder more), and its floors, as
    /// `adopt` gives them; the entries it lacks (`lacks`) are left 0, for `take_blank`. False, and nothing changes, where `to` holds anything.
    pub fn hold_named(&mut self, to: usize, keys: &[u128], n: usize, slack: usize) -> bool {
        if self.tabs[to].iter().any(|t| t.iter().any(|&b| b != 0)) || n > keys.len() || n > self.most {
            return false;
        }
        for g in 0..self.pools.len() {
            let r = self.pools[g].covers / BLOCK;
            self.floor[to][g] = self.reach(g, n * BLOCK, slack).min(n / r);
        }
        for l in self.wanted(n, slack) {
            if let Some(&blk) = self.pools[l.group].index.get(&keys[l.key]) {
                self.on[to] = self.pools[l.group].hold(blk);
                self.tabs[to][l.group][l.entry] = blk;
                self.mark(to, l.group, l.entry);
            }
        }
        true
    }

    /// #569: whether every group has a block for each of `lacks` of its entries (free, or named and held by no one).
    pub fn can_take(&self, lacks: &[Lack]) -> bool {
        (0..self.pools.len()).all(|g| lacks.iter().filter(|l| l.group == g).count() <= self.pools[g].available())
    }

    /// #569: sequence `to` (which `hold_named` gave a start) given a block of its own for each of `lacks`, for its name among `keys` (`Lack::key`): the blocks,
    /// (group, block, name's index), into which the host tier's copies are copied. They have no name until the copies have landed (`landed`): what they hold until
    /// then is another conversation's, and a copy that fails leaves blocks no request finds, which go with the sequence's others (`release`). None, and nothing
    /// changes, where a group has too few (`can_take`) or an entry is held already.
    pub fn take_blank(&mut self, to: usize, keys: &[u128], lacks: &[Lack]) -> Option<Vec<(usize, u32, usize)>> {
        if !self.can_take(lacks) || lacks.iter().any(|l| self.tabs[to][l.group][l.entry] != 0 || l.key >= keys.len() || keys[l.key] == 0) {
            return None;
        }
        // (the host holds the blocks of conversations that were gone on with)
        self.on[to] |= !lacks.is_empty();
        let mut out = Vec::with_capacity(lacks.len());
        for l in lacks {
            let p = &mut self.pools[l.group];
            let blk = p.take().expect("counted above");
            debug_assert!(!p.index.contains_key(&keys[l.key]), "a block taken for a name the pool holds");
            self.tabs[to][l.group][l.entry] = blk;
            self.mark(to, l.group, l.entry);
            out.push((l.group, blk, l.key));
        }
        Some(out)
    }

    /// #569: the copies into `fresh` (`take_blank`'s, for the names `keys`) are complete: each block is its name's from now on, found by it, and the host has its
    /// bytes (`sent`).
    pub fn landed(&mut self, keys: &[u128], fresh: &[(usize, u32, usize)]) {
        for &(g, blk, i) in fresh {
            let p = &mut self.pools[g];
            if p.index.contains_key(&keys[i]) {
                continue;
            }
            p.name[blk as usize] = keys[i];
            p.index.insert(keys[i], blk);
            // (found by name as `hold`'s are, on the host)
            (p.kept[blk as usize], p.asked[blk as usize], p.sent[blk as usize]) = (true, Asked::Again, Sent::Yes);
        }
    }

    /// The names of the blocks a sequence holds that `lost` picks (group, block) taken off: what they hold is not what their tokens gave (a 12-bit page made void),
    /// so nothing is to find them. Whether any had one: a block is named after its step has landed, or, by a step launched ahead, before.
    pub fn unname_lost(&mut self, lost: impl Fn(usize, u32) -> bool) -> bool {
        let mut any = false;
        for (g, p) in self.pools.iter_mut().enumerate() {
            for b in 1..p.name.len() as u32 {
                if p.refs[b as usize] > 0 && p.name[b as usize] != 0 && lost(g, b) {
                    p.unname(b);
                    any = true;
                }
            }
        }
        any
    }

    fn mark(&mut self, slot: usize, g: usize, b: usize) {
        self.known[slot][g].change(b, self.tabs[slot][g][b] != 0);
        let d = &mut self.dirty[slot][g];
        *d = Some(d.map_or((b, b + 1), |(lo, hi)| (lo.min(b), hi.max(b + 1))));
    }

    /// Sequence `slot`'s table in group `g`: a block a BLOCK of its tokens (0: none).
    pub fn table(&self, slot: usize, g: usize) -> &[u32] {
        &self.tabs[slot][g]
    }

    /// The entries of sequence `slot`'s table in group `g` changed since the last call (to copy to the GPU), and none from now.
    pub fn take_dirty(&mut self, slot: usize, g: usize) -> Option<(usize, usize)> {
        self.dirty[slot][g].take()
    }

    /// Whether any of sequence `slot`'s tables has entries changed since they were last taken (`take_dirty`).
    pub fn dirty(&self, slot: usize) -> bool {
        self.dirty[slot].iter().any(Option::is_some)
    }

    /// Blocks held in group `g` (one held by several sequences once).
    #[cfg(test)]
    fn held(&self, g: usize) -> usize {
        self.pools[g].refs.iter().filter(|&&r| r > 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pool gives out its lowest free block first, and with `pages_down` its highest: two sequences that grow in turn then hold blocks that run down
    /// the pool, each block of a sequence before the one it held last in memory, so that every page edge crossed is a jump back past the other's.
    #[test]
    fn the_blocks_run_up_the_pool_or_down_it() {
        let grown = |down: bool| {
            let mut p = Pages::ordered(&[9], &[None], &[BLOCK], 2, 1024, down);
            for upto in [16, 32, 48] {
                assert!(p.grow(0, upto) && p.grow(1, upto));
            }
            (p.table(0, 0)[..3].to_vec(), p.table(1, 0)[..3].to_vec())
        };
        assert_eq!(grown(false), (vec![1, 3, 5], vec![2, 4, 6]));
        assert_eq!(grown(true), (vec![8, 6, 4], vec![7, 5, 3]));
    }

    /// The blocks to go next, told (`clean_next`, `tell`): as the executor sends them ahead.
    fn told_ahead(p: &mut Pages, slots: &[usize], most: usize, need: usize, first: &[usize]) -> Vec<Leaving> {
        let passing = p.passing(slots);
        p.clean_next(slots, most, need, first).into_iter().filter_map(|k| p.tell(k, &passing)).collect()
    }

    /// A second request, in the empty `slot`, that begins with the blocks `keys` and ends: their conversation came back.
    fn asked_again(p: &mut Pages, slot: usize, keys: &[u128]) {
        assert_eq!(p.adopt(slot, keys, 0), keys.len() * BLOCK);
        p.release(slot);
    }

    /// The host tier takes no part in which block the pools give out, nor in what a request finds in them: conversations that grow and come back in any order take the same blocks and find the
    /// same starts beside no tier and beside one far smaller than what waits by name, which lets blocks go at every step.
    #[test]
    fn what_a_request_finds_in_the_pools_does_not_go_by_the_tier() {
        use crate::kv_host::{Form, HostBlock, HostPages, Part};
        let pools = || Pages::new(&[65, 49], &[None, Some(2 * BLOCK)], 4, 1024);
        let (mut alone, mut beside, mut tier) = (pools(), pools(), HostPages::new(12 * 10));
        beside.host_keep(true);
        let (mut texts, mut seed) = (vec![2usize; 24], 7u64);
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let (mut found, mut let_go, mut held) = (0, 0, [None; 4]);
        for _ in 0..4000 {
            let slot = next(4);
            // (the sequence there ends)
            if held[slot].take().is_some() {
                alone.release(slot);
                beside.release(slot);
            }
            let t = next(texts.len());
            if !held.contains(&Some(t)) {
                texts[t] = if texts[t] == 12 { 2 } else { texts[t] + 1 };
                let keys: Vec<u128> = (0..texts[t]).map(|b| ((t + 1) * 1000 + b) as u128).collect();
                let at = alone.adopt(slot, &keys, 0);
                assert_eq!(beside.adopt(slot, &keys, 0), at);
                tier.tick();
                tier.used(&keys[..at / BLOCK], tier.clock());
                for p in [&mut alone, &mut beside] {
                    assert!(p.grow(slot, keys.len() * BLOCK));
                    (at / BLOCK..keys.len()).for_each(|b| p.name(slot, b, keys[b]));
                }
                (found, held[slot]) = (found + at / BLOCK, Some(t));
            }
            for g in 0..2 {
                assert_eq!(alone.table(slot, g), beside.table(slot, g));
            }
            // (the copies of a step, and what the tier let go for them)
            tier.tick();
            for l in beside.take_leaving().into_iter().chain(told_ahead(&mut beside, &[], 4, 16, &[0, 1])) {
                let _ = tier.put(l.key, None, Part::Prompt, HostBlock { form: Form::Bf16, bytes: vec![0; 10], states: None });
            }
            let gone = tier.take_removed();
            let_go += gone.len();
            beside.host_dropped(&gone);
        }
        assert!(found > 1000 && let_go > 1000, "{found} blocks found, {let_go} let go");
    }

    /// A block that leaves says whether its conversation came back (`Leaving::back`: a step waits for the copies of such alone). One that nobody goes on with never
    /// did, whether its blocks are told ahead or as they are taken, and no price is counted for them. Its second request, which finds nothing, runs its
    /// tokens again, and is known by their names: what that request and the later ones add came back too. Of a start that many conversations share its own
    /// blocks did, and not those of the conversations.
    #[test]
    fn a_block_that_leaves_says_whether_its_conversation_came_back() {
        let mut p = Pages::new(&[8, 8], &[None, None], 3, 1024);
        p.host_keep(true);
        // (sequence `slot` from the start it finds to `keys`, ended; or left in its slot)
        let run = |p: &mut Pages, slot: usize, keys: &[u128]| {
            let from = p.adopt(slot, keys, 0) / BLOCK;
            assert!(p.grow(slot, keys.len() * BLOCK));
            (from..keys.len()).for_each(|b| p.name(slot, b, keys[b]));
            from
        };
        let ended = |p: &mut Pages, slot: usize, keys: &[u128]| {
            let from = run(p, slot, keys);
            p.release(slot);
            from
        };
        let told = |p: &mut Pages| -> Vec<u128> {
            let mut l: Vec<u128> = p.take_leaving().iter().filter(|l| l.back).map(|l| l.key).collect();
            l.sort_unstable();
            l
        };
        let others = |n: u128| -> Vec<u128> { (n..n + 7).collect() };
        // the conversation's first request, and others that take its blocks
        ended(&mut p, 0, &[100, 101, 102]);
        assert_eq!(told_ahead(&mut p, &[], 8, 6, &[0, 1]).iter().map(|l| (l.key, l.back)).collect::<Vec<_>>(), vec![(102, false), (101, false)]);
        assert!(p.displaced(&[7, 7], &[]).0.is_empty());
        ended(&mut p, 1, &others(200));
        assert_eq!(p.take_leaving().iter().map(|l| (l.key, l.back)).collect::<Vec<_>>(), vec![(100, false)], "the others were told ahead");
        assert_eq!(p.fit(&[100, 101, 102], 0), 0);
        // its second request: nothing is found, its tokens run again with a block more, and all four go
        assert_eq!(ended(&mut p, 0, &[100, 101, 102, 103]), 0);
        assert!(p.came_back(103) && !p.came_back(200) && !p.came_back(5));
        assert_eq!(told(&mut p), Vec::<u128>::new(), "the others were asked for once");
        ended(&mut p, 1, &others(300));
        assert_eq!(told(&mut p), vec![100, 101, 102, 103]);
        // a conversation gone on with on the GPU, by its names and then in the slot kept for it: what it adds goes with it
        ended(&mut p, 0, &[400, 401]);
        assert_eq!(run(&mut p, 0, &[400, 401, 402]), 2);
        p.goes_on(0);
        assert!(p.grow(0, 4 * BLOCK));
        p.name(0, 3, 403);
        p.release(0);
        told(&mut p);
        ended(&mut p, 1, &others(500));
        assert_eq!(told(&mut p), vec![400, 401, 402, 403]);
        // three conversations that begin with one start: it goes, and what the second added (which might have been the first's next turn), not the others'
        for own in [601, 602, 603] {
            ended(&mut p, 0, &[600, own]);
        }
        told(&mut p);
        ended(&mut p, 1, &others(700));
        assert_eq!(told(&mut p), vec![600, 602]);
        // two requests that run the same tokens side by side, neither finding the other's
        assert!(p.grow(0, 32) && p.grow(1, 32));
        told(&mut p);
        (0..2).for_each(|s| p.name(s, 0, 800));
        p.name(0, 1, 801);
        p.release(0);
        p.release(1);
        ended(&mut p, 2, &others(900));
        assert_eq!(told(&mut p), vec![800]);
    }

    /// Eight conversations gone on with in turn, beside a host tier with room for four of them: in the order of use alone each pushes out the one that comes back next, and none is found at any
    /// turn. With `HostPages::let_in` asked and the pools told (`spare`), those the tier holds are found at every turn, and nothing is copied for the others, neither ahead of their going nor as
    /// they go; one of them that comes back sooner than the oldest of those held has its blocks copied again.
    #[test]
    fn a_full_tier_keeps_conversations_that_come_back_in_turn() {
        use crate::kv_host::{Form, HostBlock, HostPages, Part};
        let talks: Vec<Vec<u128>> = (1..9).map(|t| names(t, t, 0, 640)).collect();
        // (of the 320 blocks asked for at each of four turns those found, and the blocks copied; `asks`: whether the pools are told what the tier says)
        let run = |asks: bool| {
            let (mut p, mut tier) = (Pages::new(&[100], &[None], 2, 1024), HostPages::new(4 * 40));
            p.host_keep(true);
            let mut one = |t: usize| {
                let keys = &talks[t];
                let mut copied = 0;
                let mut out = |p: &mut Pages, tier: &mut HostPages, ends: &[usize]| {
                    for l in p.take_leaving().into_iter().chain(told_ahead(p, ends, 64, 64, &[0])) {
                        let parent = talks.iter().find_map(|t| t.iter().position(|k| *k == l.key).filter(|&b| b > 0).map(|b| t[b - 1]));
                        copied += tier.put(l.key, parent, Part::Prompt, HostBlock { form: Form::Bf16, bytes: vec![0], states: None }).unwrap() as usize;
                    }
                    p.host_dropped(&tier.take_removed());
                };
                tier.tick();
                let n = p.fit_by(keys, 32, |_, i| p.named(0, keys[i]).is_some() || tier.contains(keys[i]));
                let lacks = p.lacks(keys, n, 32);
                assert!(p.hold_named(0, keys, n, 32));
                let fresh = p.take_blank(0, keys, &lacks).unwrap();
                p.landed(keys, &fresh);
                tier.take(&keys[..n]);
                let place = tier.let_in(keys, n, 0);
                p.spare(0, asks && !place);
                for at in (n * BLOCK..640).step_by(32) {
                    read(&mut p, 0, keys, at, (at + 32).min(640), 32);
                    out(&mut p, &mut tier, &[]);
                }
                out(&mut p, &mut tier, &[0]);
                p.release(0);
                out(&mut p, &mut tier, &[]);
                (n, copied)
            };
            let turns: Vec<(usize, usize)> = (0..4).map(|_| (0..8).map(&mut one).fold((0, 0), |s, x| (s.0 + x.0, s.1 + x.1))).collect();
            // (the last one again at once, then the first)
            (turns, [one(7), one(0)])
        };
        let (turns, _) = run(false);
        assert!(turns.iter().all(|t| t.0 == 0), "{turns:?}");
        let (turns, back) = run(true);
        assert!(turns[1..].iter().all(|t| t.0 >= 150) && turns[3].1 == 0, "{turns:?}");
        assert!(back[1].1 > 0, "{back:?}");
    }

    /// A host tier smaller than what waits by name in the pools, whose conversations all came back, comes to rest: the blocks copied out are bounded by the blocks asked for, however many
    /// steps run. The tier lets its oldest block go, and the pools give theirs out in the same order, so the block let go is the next one that would be copied. Whether each text's
    /// second request follows its first (`turns`) or comes after every text's first. And a block that a request asked for since the tier let it go is on the host again before the pools
    /// give it up.
    #[test]
    fn a_full_tier_and_the_pools_come_to_rest() {
        use crate::kv_host::{Form, HostBlock, HostPages, Part};
        // four texts of four blocks, which fill the pool, each asked for twice, in a tier of eight blocks
        let texts: Vec<Vec<u128>> = (1..5).map(|t| (t * 100..t * 100 + 4).collect()).collect();
        for turns in [true, false] {
            let mut p = Pages::new(&[17], &[None], 2, 1024);
            p.host_keep(true);
            let mut tier = HostPages::new(8 * 10);
            let (mut asked, mut copied) = (0, Vec::new());
            // (a step: the blocks to go next copied beside it, and what the tier let go for them told to the pools)
            let mut step = |p: &mut Pages, tier: &mut HostPages| {
                for l in told_ahead(p, &[], 4, 16, &[0]) {
                    copied.push(l.key);
                    tier.put(l.key, None, Part::Prompt, HostBlock { form: Form::Bf16, bytes: vec![0; 10], states: None }).unwrap();
                }
                p.host_dropped(&tier.take_removed());
                copied.clone()
            };
            let order: Vec<(usize, bool)> = match turns {
                true => (0..4).flat_map(|t| [(t, false), (t, true)]).collect(),
                false => [false, true].into_iter().flat_map(|again| (0..4).map(move |t| (t, again))).collect(),
            };
            for (t, again) in order {
                tier.tick();
                if again {
                    asked_again(&mut p, 0, &texts[t]);
                    tier.tick();
                    tier.used(&texts[t], tier.clock());
                } else {
                    assert!(p.grow(0, 4 * BLOCK));
                    (0..4).for_each(|b| p.name(0, b, texts[t][b]));
                    p.release(0);
                }
                asked += 4;
                step(&mut p, &mut tier);
            }
            let at_rest = (0..200).map(|_| step(&mut p, &mut tier)).last().unwrap();
            assert!(at_rest.len() <= asked, "turns {turns}: {} blocks copied out for {asked} asked for", at_rest.len());
            assert_eq!(step(&mut p, &mut tier).len(), at_rest.len(), "turns {turns}: no request, no copy");
            // (the first text let go by the tier long ago, asked for once more: copied again, once)
            let before = at_rest.iter().filter(|k| texts[0].contains(k)).count();
            assert!(texts[0].iter().all(|k| !tier.contains(*k)), "turns {turns}");
            asked_again(&mut p, 0, &texts[0]);
            tier.tick();
            tier.used(&texts[0], tier.clock());
            let after = (0..200).map(|_| step(&mut p, &mut tier)).last().unwrap();
            assert_eq!(after.iter().filter(|k| texts[0].contains(k)).count(), before + 4, "turns {turns}");
            assert!(texts[0].iter().all(|k| tier.contains(*k)), "turns {turns}");
            // (a block of another text that the tier let go is copied again as the pools give it out, which is the last there is of it)
            assert!(p.take_leaving().is_empty() && p.grow(1, BLOCK));
            let gone = p.take_leaving();
            assert!(gone.len() == 1 && gone[0].back && !tier.contains(gone[0].key), "turns {turns}: {gone:?}");
        }
    }

    /// A block told ahead of its going, when it had been asked for once, is not told again as it goes. Where its copy still waits then, it is known by its name
    /// that its conversation has come back since: a step waits for it. One whose conversation never came back is not waited for.
    #[test]
    fn a_block_told_ahead_is_known_to_have_come_back_after_it_has_left() {
        let mut p = Pages::new(&[8], &[None], 2, 1024);
        p.host_keep(true);
        for (slot, first) in [(0, 100u128), (1, 200)] {
            assert!(p.grow(slot, 3 * BLOCK));
            (0..3).for_each(|b| p.name(slot, b, first + b as u128));
            assert_eq!(p.tell(first, &[]).map(|l| l.back), Some(false));
        }
        p.goes_on(0);
        p.release(0);
        p.release(1);
        assert!(p.grow(0, 7 * BLOCK));
        assert_eq!(p.take_leaving().iter().filter(|l| [100, 200].contains(&l.key)).count(), 0, "both were told ahead");
        assert!(p.named(0, 100).is_none() && p.named(0, 200).is_none());
        assert!(p.came_back(100) && !p.came_back(200));
    }

    /// A sliding group's block that lies in a window worth keeping goes and takes the full group's of its name with it to be copied, which stays. Both let go without a copy: the full
    /// group's is told again as it goes itself, its conversation having come back by then.
    #[test]
    fn a_block_let_go_without_a_copy_is_told_again_where_a_group_still_holds_it() {
        let mut p = Pages::new(&[12, 2], &[None, Some(BLOCK)], 2, 1024);
        p.host_keep(true);
        // (the window passes the first block, the one the prompt ends in, and the sliding group's next, of one block to give, takes its place)
        p.prompt_ends(0, BLOCK, BLOCK, 0);
        for b in 0..5 {
            assert!(p.grow(0, (b + 1) * BLOCK));
            p.name(0, b, 100 + b as u128);
        }
        let first = |p: &mut Pages| p.take_leaving().into_iter().find(|l| l.key == 100).map(|l| (l.blocks.iter().map(|b| b.0).collect::<Vec<_>>(), l.back));
        assert_eq!(first(&mut p), Some((vec![0, 1], false)));
        p.uncopied(&[100, 999]);
        p.goes_on(0);
        p.release(0);
        assert!(p.grow(1, 2 * BLOCK) && first(&mut p).is_none() && p.named(0, 100).is_some());
        p.drop_idle(0);
        assert_eq!(first(&mut p), Some((vec![0], true)));
    }

    /// The names of what left: the last LEFT at the least, and no more than twice as many.
    #[test]
    fn the_names_that_left_are_bounded() {
        let mut l = Left::default();
        let n = 5 * LEFT as u128 / 2;
        (1..=n).for_each(|k| l.add(k));
        assert!((n - LEFT as u128 + 1..=n).all(|k| l.has(k)) && !l.has(1));
        assert!(l.now.len() + l.before.len() <= 2 * LEFT);
    }

    /// #569: with the host tier on, a named block taken for another use or dropped for room is told as leaving once, with its block in every group that holds the
    /// name then (each group once); a group's block told so is not told again when it goes, and nothing is told while the tier is off. A name no group holds a
    /// block by (the sequence holds none of the block's) is told gone at once.
    #[test]
    fn a_leaving_block_is_told_once_with_every_groups_block() {
        let mut p = Pages::new(&[5, 5], &[None, None], 3, 1024);
        assert!(p.grow(0, 64));
        (0..4).for_each(|b| p.name(0, b, 100 + b as u128));
        p.release(0);
        asked_again(&mut p, 1, &[100, 101, 102, 103]);
        // (off: the oldest named block, the chain's end, taken silently)
        assert!(p.grow(1, 16) && p.take_leaving().is_empty());
        p.host_keep(true);
        // on: the next oldest leaves, in both groups at once
        assert!(p.grow(2, 16));
        let l = p.take_leaving();
        assert_eq!((l.len(), l[0].key, l[0].blocks.iter().map(|x| x.0).collect::<Vec<_>>()), (1, 102, vec![0, 1]));
        // group 0 drops what no one holds: each name leaves with group 1's block of it, which is then not told again as group 1 drops it
        let dropped = p.drop_idle(0);
        let l = p.take_leaving();
        assert_eq!((dropped.len(), l.len()), (2, 2));
        assert!(l.iter().all(|x| x.blocks.len() == 2 && x.blocks[0].0 == 0 && x.blocks[1].0 == 1 && (100..102).contains(&x.key)));
        assert_eq!((p.drop_idle(1).len(), p.take_leaving()), (2, Vec::new()));
        // a name no group holds a block by: gone at once
        p.take_gone();
        p.name(1, 7, 999);
        assert_eq!(p.take_gone(), vec![999]);
        // off again: a named block taken is not told
        p.name(1, 0, 555);
        p.release(1);
        p.host_keep(false);
        assert!(p.grow(0, 48) && p.take_gone().contains(&555) && p.take_leaving().is_empty());
    }

    /// #569: the blocks a growth takes next are told ahead of their going, once (`clean_next`): past the free ones, the oldest named blocks no one holds, then
    /// the end of a sequence that still holds its blocks and gives them up next, each with its block in every group; a block told so is not told again when
    /// it is taken. `displaced` says what a number of takes would send to the host, and how many blocks a group is short of. A block the host tier
    /// let go is told as it is taken, not ahead of that, and a block taken for a growth is told with the token it was taken for.
    #[test]
    fn the_blocks_given_out_next_are_told_ahead_once() {
        let key = |l: &Leaving| (l.key, l.blocks.iter().map(|x| x.0).collect::<Vec<_>>());
        let mut p = Pages::new(&[9, 9], &[None, None], 3, 1024);
        // (off: nothing is told ahead)
        assert!(p.grow(0, 96));
        (0..6).for_each(|b| p.name(0, b, 100 + b as u128));
        assert!(told_ahead(&mut p, &[0], 8, 8, &[0, 1]).is_empty());
        p.host_keep(true);
        asked_again(&mut p, 1, &[100, 101, 102, 103, 104, 105]);
        // the sequence holds its six blocks, and two are free: of the four a growth takes first, the two it gives up first, its last, in both groups; once
        let told = told_ahead(&mut p, &[0], 8, 4, &[0, 1]);
        assert_eq!(told.iter().map(key).collect::<Vec<_>>(), vec![(105, vec![0, 1]), (104, vec![0, 1])]);
        assert!(told_ahead(&mut p, &[0], 8, 4, &[0, 1]).is_empty() && told_ahead(&mut p, &[], 8, 8, &[0, 1]).is_empty());
        // (a block another sequence holds too is not this one's to give up: of all eight, the three not told yet that it alone holds)
        assert_eq!((p.adopt(1, &[100], 0), told_ahead(&mut p, &[0], 8, 8, &[1, 0]).iter().map(|l| l.key).collect::<Vec<_>>()), (16, vec![103, 102, 101]));
        p.release(1);
        p.release(0);
        // given up, the last first: of the seven blocks a growth takes first, two are free and five were told; the eighth, 100, is told with them, and once
        assert!(told_ahead(&mut p, &[], 8, 7, &[0, 1]).is_empty());
        // what takes of each group would send to the host: six, nothing (two free, four told); eight, 100 in both groups; ten of one, two short as well
        assert_eq!(p.displaced(&[6, 6], &[]), (Vec::new(), vec![0, 0]));
        assert_eq!(p.displaced(&[8, 8], &[]), (vec![(100, 3)], vec![0, 0]));
        assert_eq!(p.displaced(&[10, 0], &[]).1, vec![2, 0]);
        // a growth of six blocks takes them: none is told as leaving, their bytes being the host's already
        assert!(p.grow(2, 96) && p.take_leaving().is_empty());
        // (what the two blocks left and the sequence that holds six would give: of nine, 101 and 100, then the six of the sequence, none named; one short)
        assert_eq!(p.displaced(&[9, 0], &[2]), (vec![(100, 3)], vec![1, 0]));
        // the host tier let 101 go after it was told ahead: it is not told ahead again while no request has asked for it since; its bytes go there as it is taken, its conversation having
        // come back, with those of 100, which never were told
        p.host_dropped(&[101, 999]);
        assert!(!p.clean_next(&[], 8, 8, &[0, 1]).contains(&101));
        assert_eq!(p.displaced(&[9, 0], &[2]).0, vec![(101, 3), (100, 3)]);
        assert!(p.grow(1, 32));
        // (each with the token its taker holds it for: the growth's first block took 101, the older, its second 100)
        let mut left: Vec<(u128, usize)> = p.take_leaving().iter().map(|l| (l.key, l.at)).collect();
        left.sort_unstable();
        assert_eq!(left, vec![(100, BLOCK), (101, 0)]);
        // a block copied back from the host under its name is the host's still (`sent`): not told as it goes
        p.release(1);
        p.release(2);
        assert!(p.hold_named(0, &[700, 701], 2, 0));
        let lacks = p.lacks(&[700, 701], 2, 0);
        let fresh = p.take_blank(0, &[700, 701], &lacks).unwrap();
        p.take_leaving();
        p.landed(&[700, 701], &fresh);
        p.release(0);
        assert!(p.grow(1, 128) && p.take_leaving().is_empty() && p.take_gone().contains(&700));
    }

    /// A block whose bytes turn out not to be its tokens' after it was named loses its name, in the group it is in alone, and is free when its sequence ends; the
    /// blocks no sequence holds keep theirs.
    #[test]
    fn a_lost_block_is_found_by_no_one() {
        let mut p = Pages::new(&[8, 8], &[None, None], 2, 1024);
        assert!(p.grow(0, 48));
        (0..3).for_each(|b| p.name(0, b, 100 + b as u128));
        let bad = p.table(0, 1)[1];
        assert!(p.unname_lost(|g, b| (g, b) == (1, bad)) && !p.unname_lost(|g, b| (g, b) == (1, bad)));
        assert_eq!((p.named(1, 101), p.named(0, 101).is_some(), p.take_gone()), (None, true, vec![101]));
        p.release(0);
        assert_eq!(p.fit(&[100, 101, 102], 0), 1, "the start ends before the lost block");
        assert!(!p.unname_lost(|_, _| true) && p.fit(&[100], 0) == 1);
    }

    /// The names taken off blocks that were taken for another use are told once (src/kv_events.rs: the cache's removed blocks); a block given up keeps its name.
    #[test]
    fn names_taken_off_reused_blocks_are_told_once() {
        let mut p = Pages::new(&[4], &[None], 2, 1024);
        assert!(p.grow(0, 48));
        for b in 0..3 {
            p.name(0, b, 100 + b as u128);
        }
        p.release(0);
        assert!(p.take_gone().is_empty(), "blocks given up wait by their names");
        assert!(p.grow(1, 32));
        let gone = p.take_gone();
        assert_eq!(gone.len(), 2);
        assert!(gone.iter().all(|k| (100..103).contains(k)));
        assert!(p.take_gone().is_empty());
    }

    /// A full group holds every block up to the newest token; a sliding one only the window and a chunk behind it, the older blocks back in the pool; release gives everything back.
    #[test]
    fn a_sequence_holds_the_blocks_a_step_can_read() {
        let mut p = Pages::new(&[200, 200], &[None, Some(64 + 32)], 2, 1024);
        assert!(p.grow(0, 40));
        assert_eq!((p.held(0), p.held(1)), (3, 3));
        assert!(p.grow(0, 500));
        // full: 32 blocks; sliding: tokens 404 .. 499, blocks 25 .. 31
        assert_eq!((p.held(0), p.held(1)), (32, 7));
        assert!(p.table(0, 1)[..25].iter().all(|&b| b == 0) && p.table(0, 1)[25..32].iter().all(|&b| b != 0));
        // every held block is distinct and none is block 0
        let mut all: Vec<u32> = p.table(0, 0).iter().copied().filter(|&b| b != 0).collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 32);
        p.release(0);
        assert_eq!((p.held(0), p.held(1), p.free(0).0, p.free(1).0), (0, 0, 199, 199));
    }

    /// A ring and blocks of the same window say that a sequence goes back to a place only where the rows a step there reads are still the tokens it has: both are written
    /// token after token (each token a number of its own) and looked at, as the sequence grows, and again after it was cut back and grew by other tokens. A ring that was
    /// never cut says so wherever it is so, and blocks go back wherever a ring does.
    #[test]
    fn a_place_is_gone_back_to_where_the_window_behind_it_is_held() {
        struct Both {
            cap: usize,
            chunk: usize,
            next: usize,
            tokens: Vec<usize>,
            ring: Vec<usize>,
            blocks: Vec<usize>,
            pages: Pages,
        }
        impl Both {
            /// The sequence grows to `n` tokens in passes of a chunk, and `past` rows more are written that it does not keep.
            fn grow(&mut self, n: usize, past: usize) {
                while self.tokens.len() < n {
                    let (at, upto) = (self.tokens.len(), n.min(self.tokens.len() + self.chunk));
                    assert!(self.pages.grow_from(0, at, upto, self.chunk));
                    for t in at..upto {
                        self.next += 1;
                        self.tokens.push(self.next);
                        self.ring[t % self.cap] = self.next;
                        self.blocks[self.pages.table(0, 1)[t / BLOCK] as usize * BLOCK + t % BLOCK] = self.next;
                    }
                }
                (n..n + past).for_each(|t| self.ring[t % self.cap] = usize::MAX);
            }
            /// Whether the ring, and whether the blocks, hold the tokens `from` to `upto`.
            fn held(&self, from: usize, upto: usize) -> (bool, bool) {
                let tab = self.pages.table(0, 1);
                let block = |t: usize| tab[t / BLOCK] != 0 && self.blocks[tab[t / BLOCK] as usize * BLOCK + t % BLOCK] == self.tokens[t];
                ((from..upto).all(|t| self.ring[t % self.cap] == self.tokens[t]), (from..upto).all(block))
            }
        }
        let (mut yes, mut no, mut again) = (0, 0, 0);
        for (window, chunk) in [(8, 32), (8, 64), (64, 32), (5, 16), (40, 8)] {
            let cap = window + chunk;
            for (n, past) in (1..3 * cap).step_by(11).flat_map(|n| [(n, 0), (n, 8)]) {
                for (cut, more) in (1..n).step_by(7).flat_map(|cut| [0, 1, 4, chunk, cap + 3].map(|more| (cut, more))) {
                    let pages = Pages::new(&[200, 200], &[None, Some(cap)], 1, 1024);
                    let mut x = Both { cap, chunk, next: 0, tokens: vec![], ring: vec![0; cap], blocks: vec![0; 200 * BLOCK], pages };
                    let mut far = Written::default();
                    x.grow(n, past);
                    let says = |x: &Both, far: &Written, upto| {
                        (ring_holds(cap, window, far.end(0, x.tokens.len() + past), upto), x.pages.cut_len(0, upto, chunk) == upto)
                    };
                    if more == 0 {
                        for upto in 1..n {
                            let (held, blocks) = (x.held(reads_from(upto, window), upto), says(&x, &far, upto));
                            assert_eq!(blocks.0, held.0, "a ring: window {window}, chunk {chunk}, {n} tokens and {past}, back to {upto}");
                            assert!((held.1 || !blocks.1) && (blocks.1 || !blocks.0), "blocks: window {window}, chunk {chunk}, {n} tokens, back to {upto}");
                            (yes, no) = (yes + (held.0 && n > cap) as usize, no + !held.0 as usize);
                        }
                    }
                    if !says(&x, &far, cut).0 {
                        continue;
                    }
                    assert_eq!(x.pages.shrink(0, cut, chunk), cut);
                    far.holds(0, n + past, cut);
                    x.tokens.truncate(cut);
                    x.grow(cut + more, past);
                    for upto in 1..cut + more {
                        let (held, says) = (x.held(reads_from(upto, window), upto), says(&x, &far, upto));
                        let what = format!("window {window}, chunk {chunk}, {n} tokens and {past}, cut to {cut}, {more} more, back to {upto}");
                        assert!(held.0 || !says.0, "a ring: {what}");
                        assert!((held.1 || !says.1) && (says.1 || !says.0), "blocks: {what}");
                        again += (says.0 && n > cap) as usize;
                    }
                }
            }
        }
        assert!(yes > 0 && no > 0 && again > 0);
        // (a slot begun anew has nothing of the sequence before it)
        let mut far = Written::default();
        far.holds(1, 500, 300);
        assert_eq!((far.end(1, 310), far.end(0, 310), far.end(7, 3)), (500, 310, 3));
        far.holds(1, 310, 0);
        assert_eq!(far.end(1, 20), 20);
    }

    /// A sequence cut back holds what one that grew no further holds where a step can read, and gives the rest back; it cannot be cut to where a sliding group has given blocks back.
    #[test]
    fn a_sequence_is_cut_back_where_its_blocks_still_are() {
        // (a window of 64 and a chunk of 32 kept behind the newest token)
        let mut p = Pages::new(&[200, 200], &[None, Some(64 + 32)], 2, 1024);
        assert!(p.grow(0, 500));
        let free = (p.free(0).0, p.free(1).0);
        // cut by less than a chunk: tokens 404.. are held, a step at 480 reads from 416
        assert_eq!(p.shrink(0, 480, 32), 480);
        assert_eq!(p.held(0), 30, "the full group holds 480 tokens' blocks");
        assert!(p.table(0, 0)[30..].iter().all(|&b| b == 0) && p.table(0, 1)[30..].iter().all(|&b| b == 0));
        assert_eq!((p.free(0).0, p.free(1).0), (free.0 + 2, free.1 + 2));
        // it grows again as any sequence of 480 tokens does, and every block it holds is its own
        assert!(p.grow(0, 500));
        let mut all: Vec<u32> = p.table(0, 1).iter().copied().filter(|&b| b != 0).collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), p.held(1));
        // cut by more than a chunk: a step at 300 reads from 236, whose blocks went back at 500 tokens; nothing changes
        let before: Vec<u32> = p.table(0, 1).to_vec();
        assert_eq!(p.shrink(0, 300, 32), 0);
        assert_eq!(p.table(0, 1), &before[..]);
        // a sequence that never gave a block back is cut anywhere
        assert!(p.grow(1, 90) && p.shrink(1, 20, 32) == 20);
        assert_eq!((p.held(0) - 32, p.table(1, 1).iter().filter(|&&b| b != 0).count()), (2, 2));
    }

    /// A prompt swapped out between its passes and copied back (R4d) takes its room on to the prompt's end from what its next pass reads (`grow_from`), as it did when it was
    /// let in: the window before its tokens, which was copied out, keeps the blocks `restore` gave it. The blocks of the end's own window (`grow`) would give that window back.
    #[test]
    fn a_prompt_copied_back_keeps_the_window_its_next_pass_reads() {
        // (a window of 64 and a chunk of 32 kept behind the newest token; a prompt of 208 tokens, 126 of them run in passes of 32)
        let mut p = Pages::new(&[200, 200], &[None, Some(64 + 32)], 2, 1024);
        assert!(p.grow_from(0, 0, 209, 32));
        for n in [32, 64, 96, 126] {
            assert!(p.grow_from(0, n, 209, 32));
        }
        let (entries, floor) = p.held_entries(0, 126);
        // (the next pass, tokens 126 to 158, reads from token 62: entry 3 on)
        assert!(entries[1].contains(&3) && entries[1].contains(&7));
        p.release(0);
        assert!(p.restore(1, &entries, &floor));
        assert!(p.grow_from(1, 126, 209, 32));
        assert!(entries[1].iter().filter(|&&b| b >= 3).all(|&b| p.table(1, 1)[b] != 0), "an entry the next pass reads has no block");
        // (the end's own window, tokens 113 on: entry 7 on, so the entries before it would go)
        let mut q = Pages::new(&[200, 200], &[None, Some(64 + 32)], 2, 1024);
        assert!(q.restore(0, &entries, &floor) && q.grow(0, 209));
        assert!(q.table(0, 1)[3..7].iter().all(|&b| b == 0));
    }

    /// A sequence swapped out and back (R4d): `held_entries` lists the entries it holds of its tokens' blocks (a sliding group's window alone, a shared start's floor), and `restore`
    /// gives an empty slot a block of its own for each of them and the same floors, so a step there reads what it did; where a group has too few blocks nothing changes.
    #[test]
    fn a_swapped_sequence_is_restored_to_the_entries_it_held() {
        let mut p = Pages::new(&[40, 40], &[None, Some(64 + 32)], 3, 1024);
        assert!(p.grow(0, 170));
        // (sequence 1 shares sequence 0's first 160 tokens: its sliding group holds from the window before them on)
        assert_eq!(p.share(0, 1, 160, 32), 160);
        assert!(p.grow(1, 170));
        let (entries, floor) = p.held_entries(1, 170);
        assert_eq!(entries[0], (0..11).collect::<Vec<_>>());
        assert_eq!((entries[1].clone(), floor.clone()), ((6..11).collect::<Vec<_>>(), vec![0, 6]));
        // (only the blocks of the tokens it holds: entries grown ahead are not listed)
        assert_eq!(p.held_entries(0, 160).0[0].len(), 10);
        p.release(1);
        assert!(p.restore(2, &entries, &floor));
        assert_eq!(p.held_entries(2, 170), (entries.clone(), floor.clone()));
        // its blocks are its own, and it grows as the sequence it was would have (no block before its floor)
        assert!((0..11).all(|b| p.table(2, 0)[b] != p.table(0, 0)[b]));
        assert!(p.grow(2, 200) && p.table(2, 1)[..6].iter().all(|&b| b == 0));
        p.release(2);
        // a slot that holds blocks, or pools too small, take nothing
        assert!(!p.restore(0, &entries, &floor));
        let mut small = Pages::new(&[8, 8], &[None, Some(64 + 32)], 2, 1024);
        let before = small.free(0);
        assert!(!small.restore(1, &entries, &floor) && small.free(0) == before && small.held_entries(1, 1024).0.iter().all(Vec::is_empty));
    }

    /// A group whose blocks cover 64 tokens (compressed entries of 4 tokens each: BLOCK of them a block) beside a full and a sliding group of BLOCK tokens: a sequence holds its
    /// blocks to the one its last token is in; its blocks are named for the blocks of BLOCK tokens that end them, so a start is found by name in whole ones of them; a start
    /// shared within one leaves that block to the caller; a cut into one another sequence holds is to its start.
    #[test]
    fn a_group_of_larger_blocks_holds_and_shares_them_whole() {
        // (a window of 256 tokens and a chunk of 32)
        let mut p = Pages::covering(&[60, 60, 9], &[None, Some(256 + 32), None], &[BLOCK, BLOCK, 4 * BLOCK], 3, 1024);
        assert_eq!(p.capacity(), Some(8 * 4 * BLOCK), "the compressed group's 8 blocks of 64 tokens bound one sequence");
        assert!(p.grow(0, 65));
        assert_eq!((p.held(0), p.held(2)), (5, 2));
        assert_eq!(p.held_entries(0, 65).0[2], vec![0, 1]);
        let keys = names(1, 1, 0, 1024);
        // (its full blocks named after each pass, as the scheduler does)
        for to in (80..=200).step_by(20) {
            assert!(p.grow(0, to));
            for b in 0..to / BLOCK {
                p.name(0, b, keys[b]);
            }
        }
        // (12 blocks of BLOCK tokens named: the compressed group's first three, which they end, too)
        assert_eq!(p.pools[2].index.len(), 3);
        assert_eq!(p.fit(&keys[..12], 32), 12);
        assert_eq!(p.fit(&keys[..11], 32), 8, "a start in whole blocks of 64 tokens");
        assert_eq!(p.adopt(1, &keys[..12], 32), 192);
        assert_eq!(p.table(1, 2)[..4], [p.table(0, 2)[0], p.table(0, 2)[1], p.table(0, 2)[2], 0]);
        // a cut of the first into the compressed block both hold: to its start, though the blocks of BLOCK tokens there are its own
        assert_eq!(p.cut_len(0, 150, 32), 128);
        assert_eq!(p.shrink(0, 150, 32), 128);
        assert!(p.grow(0, 150) && p.table(0, 2)[2] != p.table(1, 2)[2]);
        p.release(1);
        // a start shared at 100 tokens: the compressed group's whole block; its block of tokens 64 to 99 is the caller's to give
        assert_eq!(p.share(0, 1, 100, 32), 96);
        assert_eq!((p.partial(2, 96), p.partial(0, 96)), (Some(1), None));
        assert!(p.table(1, 2)[0] == p.table(0, 2)[0] && p.table(1, 2)[1] == 0);
        assert!(p.grow(1, 96) && p.table(1, 2)[1] != 0 && p.table(1, 2)[1] != p.table(0, 2)[1]);
    }

    /// R4d: the blocks of a sequence swapped out are given back with fences (the parts of the copy that still reads them). A block with a fence is taken after every free one
    /// that has none, a swapped sequence's first entries first, and says its fence when taken, though it was held by another sequence when the swap gave it up.
    #[test]
    fn blocks_a_copy_reads_are_taken_last_and_say_so() {
        let mut p = Pages::new(&[12], &[None], 3, 1024);
        assert!(p.grow(0, 100));
        let own: Vec<u32> = p.table(0, 0)[..7].to_vec();
        assert_eq!(p.share(0, 1, 64, 32), 64);
        // (the copy's first part reads entries 0 and 1, the second the rest)
        p.release_fenced(0, |_, b| if b < 2 { 10 } else { 11 });
        assert_eq!((p.free(0).0, p.take_fence()), (7, 0));
        // the four free blocks no copy reads first, then the swapped sequence's first entry that no one holds (4), whose fence is the second part's
        assert!(p.grow(2, 64) && p.take_fence() == 0);
        assert!(p.grow(2, 80) && p.take_fence() == 11 && p.table(2, 0)[4] == own[4]);
        // the blocks it shared keep their fences: given up by the other sequence, they are taken first after it, its first entry first
        p.release(1);
        assert!(p.grow(2, 96) && p.take_fence() == 10 && p.table(2, 0)[5] == own[0]);
        assert_eq!(p.take_fence(), 0, "said once");
    }

    /// The names of the full blocks of `n` tokens of a stream: stream `a` to `fork`, stream `b` after.
    fn names(a: u32, b: u32, fork: usize, n: usize) -> Vec<u128> {
        let toks: Vec<u32> = (0..n).map(|i| (if i < fork { a } else { b }) * 100_003 + i as u32).collect();
        crate::kv::block_names(crate::kv::block_root(0), &toks, &[])
    }

    /// A sequence's full blocks are found by name after it has grown far past them, and after it has ended: every block of a full group, a sliding group's window behind
    /// the place. A prompt that parts from it midway finds what the two share. What a pool needs for something else it takes from the named blocks no one holds, the
    /// oldest first, and those are then not found.
    #[test]
    fn a_start_is_found_by_name_whoever_holds_it() {
        // (a window of 64 tokens and a chunk of 32)
        let mut p = Pages::new(&[60, 60], &[None, Some(64 + 32)], 3, 1024);
        let keys = names(1, 1, 0, 500);
        // (it grows by less than a chunk a time and its full blocks are named after each, as the scheduler does: what a sliding group gives back has its name by then)
        for to in (20..=500).step_by(20) {
            assert!(p.grow(0, to));
            for b in 0..to / BLOCK {
                p.name(0, b, keys[b]);
            }
        }
        // the sliding group gave the blocks before entry 25 back as it grew: named, they wait (nothing is free that was not before)
        assert_eq!((p.held(1), p.pools[1].idle.len(), p.pools[1].free.len()), (7, 25, 59 - 32));
        // the same tokens: all 31 full blocks, the sliding group's from the window before 496 on
        assert_eq!(p.adopt(1, &keys, 32), 496);
        assert_eq!(p.table(1, 0)[..31], p.table(0, 0)[..31]);
        assert!(p.table(1, 1)[..27].iter().all(|&b| b == 0) && p.table(1, 1)[27..31] == p.table(0, 1)[27..31]);
        p.release(1);
        // a prompt that parts from it at token 210: 13 blocks, and of the sliding group the window before 208 (blocks that no sequence held)
        let other = names(1, 2, 210, 400);
        assert_eq!(other[..13], keys[..13]);
        assert_eq!(p.adopt(1, &other, 32), 208);
        assert!(p.table(1, 1)[..9].iter().all(|&b| b == 0) && p.table(1, 1)[9..13].iter().all(|&b| b != 0));
        assert_eq!(p.pools[1].idle.len(), 25 - 4);
        // it goes on with its own tokens: entry 13 is a block of its own, and no block is given it before the window it found
        assert!(p.grow(1, 240));
        assert!(p.table(1, 0)[13] != p.table(0, 0)[13] && p.table(1, 1)[..9].iter().all(|&b| b == 0));
        p.release(1);
        // the first sequence ends: everything it held waits by name, and is found
        p.release(0);
        assert_eq!((p.held(0), p.held(1)), (0, 0));
        assert_eq!(p.adopt(2, &keys, 32), 496);
        p.release(2);
        // another sequence needs the pool: the full group's 59 blocks, 28 of them free and 31 waiting, of which it takes the oldest, the chain's end
        assert!(p.grow(1, 40 * BLOCK));
        assert_eq!((p.pools[0].free.len(), p.pools[0].idle.len()), (0, 19));
        assert_eq!(p.adopt(2, &keys, 32), 19 * BLOCK, "the start of the chain is what is left");
    }

    /// Sequence `s`, which holds its first `from` tokens, let in with room for its `to` tokens (named `keys`) and read to there in passes of a chunk, its full blocks named
    /// after each, as the scheduler does.
    fn read(p: &mut Pages, s: usize, keys: &[u128], from: usize, to: usize, chunk: usize) {
        assert!(p.grow_from(s, from, to + 1, chunk));
        for n in (from..to).step_by(chunk) {
            let end = (n + chunk).min(to);
            assert!(p.grow_from(s, n, end, chunk), "the pass at {n}");
            (n / BLOCK..end / BLOCK).for_each(|b| p.name(s, b, keys[b]));
        }
    }

    /// The pools of the tests below: a full group, and a sliding one of a window of 64 tokens and a chunk of 32, of which a sequence holds 7 blocks at most.
    fn sliding(blocks: u32) -> Pages {
        Pages::new(&[400, blocks + 1], &[None, Some(64 + 32)], 3, 1024)
    }

    /// A prompt of 900 tokens no other sequence has the start of, read by sequence 2 and ended: 57 blocks go through the sliding group.
    fn long_prompt(p: &mut Pages, stream: u32) {
        p.prompt_ends(2, 900, BLOCK, 32);
        read(p, 2, &names(stream, stream, 0, 900), 0, 900, 32);
        p.release(2);
    }

    /// A long prompt is read into the blocks its own window has passed: the conversations that ended before it are found whole after it, their last windows with them. (With
    /// the blocks a window has passed given back as an ended sequence's are, it took the oldest instead, the three conversations' last windows: none was found.)
    #[test]
    fn a_long_prompt_leaves_other_conversations_their_windows() {
        let mut p = sliding(36);
        let talks: Vec<Vec<u128>> = (1..4).map(|t| names(t, t, 0, 240)).collect();
        for keys in &talks {
            p.prompt_ends(0, 200, BLOCK, 32);
            read(&mut p, 0, keys, 0, 240, 32);
            p.release(0);
        }
        long_prompt(&mut p, 9);
        for (t, keys) in talks.iter().enumerate() {
            assert_eq!((p.whole(keys, 32) * BLOCK, p.adopt(0, keys, 32)), (240, 240), "conversation {t}");
            p.release(0);
        }
    }

    /// With the host tier on, a sliding group's blocks go there from the windows a request may go on from alone, the one behind the prompt's end and the last: those a window passed in between are
    /// not told, neither ahead nor as they go nor with the full group's block of their name, which goes by itself. A request that parts in between runs its start's window again, and that window is
    /// kept and told.
    #[test]
    fn a_block_a_window_has_passed_goes_without_a_copy() {
        let mut p = sliding(36);
        p.host_keep(true);
        let keys = names(1, 1, 0, 600);
        // (the blocks of each group told so far, of the text's first 37)
        let mut told = [vec![false; 37], vec![false; 37]];
        // (those of the sequence in slot 0 told ahead of its end, too, as the scheduler has a finished one's)
        let mut tell = |p: &mut Pages, ends: bool| {
            for l in p.take_leaving().into_iter().chain(told_ahead(p, if ends { &[0] } else { &[] }, 400, 400, &[1, 0])) {
                for (g, _) in l.blocks.iter().filter(|_| keys.contains(&l.key)) {
                    told[*g][keys.iter().position(|k| *k == l.key).unwrap()] = true;
                }
            }
            told.clone()
        };
        let picked = |t: &[bool]| (0..t.len()).filter(|&b| t[b]).collect::<Vec<_>>();
        p.prompt_ends(0, 200, BLOCK, 32);
        for n in (0..600).step_by(32) {
            read(&mut p, 0, &keys, n, (n + 32).min(600), 32);
            tell(&mut p, n + 32 >= 600);
        }
        p.release(0);
        long_prompt(&mut p, 9);
        let t = tell(&mut p, false);
        // (the prompt ends in block 12: the window of 64 tokens before the last place a block before it, to there; and the one behind a place a block before the end of the text, whose sequence held a pass more)
        assert_eq!(picked(&t[1]), (7..12).chain(32..37).collect::<Vec<_>>());
        assert!(t[0].iter().all(|&x| x), "the full group's all go: {:?}", picked(&t[0]));
        // a request that parts at token 400: its start is read again, the window before it kept as its own reply passes it
        let parted = names(1, 2, 400, 700);
        let (at, whole) = (p.adopt(0, &parted, 32), p.whole(&parted, 32) * BLOCK);
        assert_eq!((at, whole), (192, 400));
        p.runs_again(0, whole);
        read(&mut p, 0, &parted, at, 700, 32);
        p.release(0);
        long_prompt(&mut p, 8);
        assert_eq!(picked(&tell(&mut p, false)[1]), (7..12).chain(21..25).chain(32..37).collect::<Vec<_>>());
    }

    /// What a host tier holds of a model with sliding layers is what conversations go on from: sixteen that end one after another, their sliding blocks twenty times the bytes of the full group's,
    /// are each found whole at the next turn in a tier of the size of their windows and full blocks. (With the blocks their windows had passed in it too, it held five of them, and in that order
    /// the next turn of each found nothing.)
    #[test]
    fn a_tier_holds_the_windows_conversations_go_on_from() {
        use crate::kv_host::{Form, HostBlock, HostPages, Part};
        let size = |l: &Leaving| l.blocks.iter().map(|b| [1, 20][b.0]).sum::<usize>();
        let talks: Vec<Vec<u128>> = (1..17).map(|t| names(t, t, 0, 640)).collect();
        let mut p = Pages::new(&[400, 22], &[None, Some(64 + 32)], 3, 1024);
        p.host_keep(true);
        // (forty full blocks each; the windows behind the prompt's end and the text's, which are eight)
        let mut tier = HostPages::new(16 * (40 + 8 * 20));
        let out = |p: &mut Pages, tier: &mut HostPages, keys: &[u128], ends: &[usize]| {
            for l in p.take_leaving().into_iter().chain(told_ahead(p, ends, 64, 64, &[1, 0])) {
                let parent = keys.iter().position(|k| *k == l.key).filter(|&b| b > 0).map(|b| keys[b - 1]);
                tier.put(
                    l.key,
                    parent,
                    Part::Prompt,
                    HostBlock { form: Form::Bf16, bytes: vec![l.blocks.iter().map(|b| 1 << b.0).sum(); size(&l)], states: None },
                )
                .unwrap();
            }
            p.host_dropped(&tier.take_removed());
        };
        let mut found = [0, 0];
        for turn in 0..2 {
            for keys in &talks {
                tier.tick();
                let has = |g: usize, i: usize| p.named(g, keys[i]).is_some() || tier.peek(keys[i]).is_some_and(|b| b.bytes[0] & 1 << g != 0);
                let n = p.fit_by(keys, 32, has);
                let lacks = p.lacks(keys, n, 32);
                assert!(p.hold_named(0, keys, n, 32));
                let fresh = p.take_blank(0, keys, &lacks).unwrap();
                p.landed(keys, &fresh);
                found[turn] += n;
                p.prompt_ends(0, 600, BLOCK, 32);
                for at in (n * BLOCK..640).step_by(32) {
                    read(&mut p, 0, keys, at, at + 32, 32);
                    out(&mut p, &mut tier, keys, &[]);
                }
                // (a finished sequence's blocks are told while it still holds them, which is when most of them go)
                out(&mut p, &mut tier, keys, &[0]);
                p.release(0);
                out(&mut p, &mut tier, keys, &[]);
            }
        }
        assert_eq!(found, [0, 16 * 40]);
    }

    /// The window behind a prompt's end is kept as a long reply passes it: the next turn, whose template drops the reply's thinking, parts from this one there or a few
    /// tokens before, and is found to its last full block; a model whose recurrent states are kept every 128 tokens, to the last of those.
    #[test]
    fn the_window_at_a_prompts_end_waits_for_the_next_turn() {
        let keys = names(1, 1, 0, 600);
        let after = |every: usize| {
            let mut p = sliding(36);
            p.prompt_ends(0, 200, every, 32);
            read(&mut p, 0, &keys, 0, 600, 32);
            p.release(0);
            long_prompt(&mut p, 9);
            p
        };
        let mut p = after(BLOCK);
        assert_eq!(p.adopt(0, &names(1, 2, 197, 400), 32), 192);
        assert_eq!(p.fit(&names(1, 2, 190, 400), 32), 11, "parted within a block of the prompt's end");
        assert_eq!(after(128).fit(&keys[..8], 32), 8);
    }

    /// The window behind the end of a start found by name is kept as the sequence that took it goes on, whether the pools held it or the host tier gave it back, and
    /// whichever of the sequences that hold it passes it last.
    #[test]
    fn the_window_of_a_start_found_by_name_is_kept() {
        let ask = |b: u32| names(1, b, 160, 700);
        let found = |p: &Pages| p.fit(&ask(9), 32);
        // the pools' own: from a conversation that ended just past it
        let mut p = sliding(36);
        read(&mut p, 0, &ask(2), 0, 176, 32);
        p.release(0);
        assert_eq!(p.adopt(1, &ask(3), 32), 160);
        read(&mut p, 1, &ask(3), 160, 700, 32);
        p.release(1);
        long_prompt(&mut p, 8);
        assert_eq!(found(&p), 10);
        // from a sequence that still runs, and passes it after the one that found it has
        let mut p = sliding(36);
        read(&mut p, 0, &ask(2), 0, 176, 32);
        assert_eq!(p.adopt(1, &ask(3), 32), 160);
        read(&mut p, 1, &ask(3), 160, 700, 32);
        read(&mut p, 0, &ask(2), 176, 700, 32);
        long_prompt(&mut p, 8);
        assert_eq!(found(&p), 10);
        // the host tier's: its blocks copied back into blocks named as they were
        let mut p = sliding(36);
        assert!(p.hold_named(0, &ask(2), 10, 32));
        let lacks = p.lacks(&ask(2), 10, 32);
        let next: Vec<_> = (0..10).map(|n| p.next(0, n).unwrap()).collect();
        let fresh = p.take_blank(0, &ask(2), &lacks).unwrap();
        assert_eq!(fresh.iter().filter(|f| f.0 == 0).map(|f| f.1).collect::<Vec<_>>(), next, "the blocks said to be next are the ones given");
        p.landed(&ask(2), &fresh);
        read(&mut p, 0, &ask(2), 160, 700, 32);
        p.release(0);
        long_prompt(&mut p, 8);
        assert_eq!(found(&p), 10);
    }

    /// A start whose window was lost while the full groups still hold it is one requests share: the tokens run again for it are said (`whole` past `fit`), and its window
    /// is kept from then on.
    #[test]
    fn the_window_of_a_start_run_again_is_kept_this_time() {
        let ask = |b: u32| names(1, b, 160, 700);
        let mut p = sliding(36);
        // (the first conversation that begins so: nothing says yet that others will)
        read(&mut p, 0, &ask(2), 0, 700, 32);
        p.release(0);
        long_prompt(&mut p, 8);
        assert!(p.loses_windows());
        assert_eq!((p.fit(&ask(3), 32), p.whole(&ask(3), 32)), (0, 10));
        p.runs_again(0, 160);
        read(&mut p, 0, &ask(3), 0, 700, 32);
        p.release(0);
        long_prompt(&mut p, 9);
        assert_eq!((p.fit(&ask(4), 32), p.whole(&ask(4), 32)), (10, 10));
        // (a slot emptied forgets the places kept in it)
        assert_eq!(p.ends, [[(0, 0); 2]; 3]);
        // full groups alone, or sliding ones alone: no window lost is told
        assert!(!Pages::new(&[9], &[None], 1, 64).loses_windows() && !Pages::new(&[9], &[Some(32)], 1, 64).loses_windows());
    }

    /// Windows worth keeping are what is left over: sequences growing, ending and beginning at random in pools too small for them are given and refused the same growths as
    /// where no window is kept, and leave as many blocks to be had.
    #[test]
    fn a_kept_window_refuses_no_growth() {
        let (slots, ctx, slack) = (4, 640, 32);
        let pools = || Pages::new(&[120, 20], &[None, Some(48 + slack)], slots, ctx);
        let (mut p, mut q) = (pools(), pools());
        let (mut len, mut keys) = (vec![0usize; slots], vec![Vec::new(); slots]);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |m: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m as u64) as usize
        };
        let (mut refused, mut given_up) = (0, 0);
        let steps = if cfg!(miri) { 200 } else { 10000 };
        for stream in 0..steps {
            let s = rnd(slots);
            if rnd(20) == 0 {
                (p.release(s), q.release(s));
                len[s] = 0;
            }
            if len[s] == 0 {
                keys[s] = names(stream as u32, stream as u32, 0, ctx);
                p.prompt_ends(s, 1 + rnd(ctx), BLOCK, slack);
                p.runs_again(s, rnd(ctx) / BLOCK * BLOCK);
            }
            let to = (len[s] + 1 + rnd(slack)).min(ctx);
            let waits = |p: &Pages| p.pools[1].idle.keys().filter(|k| k.0).count();
            let before = waits(&p);
            let grown = p.grow_from(s, len[s], to, slack);
            assert_eq!(grown, q.grow_from(s, len[s], to, slack));
            assert!((0..2).all(|g| p.free(g) == q.free(g)));
            refused += !grown as usize;
            given_up += (waits(&p) < before) as usize;
            if grown {
                (len[s] / BLOCK..to / BLOCK).for_each(|b| (p.name(s, b, keys[s][b]), q.name(s, b, keys[s][b])).0);
                len[s] = to;
            }
        }
        assert!(refused * 100 > steps && given_up * 100 > steps, "{refused} growths refused and {given_up} that took a kept window's block in {steps} steps");
    }

    /// A named block is never written. A sequence cut back into a full block it alone holds takes the block's name away (it writes there next); cut into one that another
    /// holds it is cut to the block's start, and the block keeps its name.
    #[test]
    fn a_cut_into_a_named_block_takes_its_name_away() {
        let mut p = Pages::new(&[60, 60], &[None, Some(64 + 32)], 3, 1024);
        let keys = names(1, 1, 0, 96);
        assert!(p.grow(0, 96));
        (0..6).for_each(|b| p.name(0, b, keys[b]));
        assert_eq!(p.shrink(0, 70, 32), 70);
        // block 4 (tokens 64 to 79) has no name now: the same tokens are found to 64 (block 5, given back, waits by its name for a sequence that has all six)
        assert!((0..2).all(|g| p.pools[g].name[p.table(0, g)[4] as usize] == 0 && p.pools[g].index.len() == 5));
        assert_eq!(p.adopt(1, &keys, 32), 64);
        // the two hold block 3: a cut of the first into it is to its start, and it is still found
        assert_eq!(p.shrink(0, 60, 32), 48);
        p.release(1);
        assert_eq!(p.adopt(1, &keys, 32), 64);
        // the first goes on with other tokens from 48: block 3 is a new one of its own
        assert!(p.grow(0, 80) && p.table(0, 0)[3] != p.table(1, 0)[3]);
    }

    /// Sequences of a few token streams growing, being found by name, cut back and ending at random, with a record of what each block holds: a named block holds the tokens
    /// its name says and is never written; a block is free, or waits by its name, or is held, and never two of these; what is found by name is what was asked for. Group 2's
    /// blocks cover 64 tokens (compressed entries of 4 tokens each).
    #[test]
    fn named_blocks_hold_what_their_names_say() {
        let (slots, ctx, slack) = (6, 640, 32);
        let mut p = Pages::covering(&[70, 40, 30], &[None, Some(48 + slack), None], &[BLOCK, BLOCK, 4 * BLOCK], slots, ctx);
        let (groups, covers) = (3, [BLOCK, BLOCK, 4 * BLOCK]);
        // (a block's name: that of the block of BLOCK tokens that ends it)
        let last = |g: usize, b: usize| (b + 1) * covers[g] / BLOCK - 1;
        // each sequence: (stream to its fork, stream after, the fork), its length, and its blocks' names
        let mut id = vec![(0u32, 0u32, 0usize); slots];
        let mut len = vec![0usize; slots];
        let mut keys: Vec<Vec<u128>> = vec![Vec::new(); slots];
        // what each block holds: the name of the full block of tokens written there (None: not a full block's)
        let mut holds: Vec<Vec<Option<u128>>> = (0..groups).map(|g| vec![None; p.pools[g].blocks as usize]).collect();
        let (mut seed, mut next) = (0x9e37_79b9_7f4a_7c15u64, 10u32);
        let mut rnd = |m: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m as u64) as usize
        };
        let (mut found, mut cuts, mut taken) = (0, 0, 0);
        // (under Miri, which hashes each block's name in software a thousand times slower, the first 60 of the same steps)
        let steps = if cfg!(miri) { 60 } else { 30000 };
        for _ in 0..steps {
            let s = rnd(slots);
            match rnd(10) {
                0 => {
                    p.release(s);
                    len[s] = 0;
                }
                1..=3 if len[s] == 0 => {
                    // a new sequence: one of two streams to a fork, its own after
                    next += 1;
                    id[s] = (rnd(2) as u32, next, rnd(500));
                    keys[s] = names(id[s].0, id[s].1, id[s].2, ctx);
                    let got = p.adopt(s, &keys[s][..rnd(ctx / BLOCK)], slack);
                    assert!(got % BLOCK == 0);
                    for g in 0..groups {
                        for (b, &blk) in p.table(s, g).iter().enumerate() {
                            assert!(
                                blk == 0 || (b * covers[g] < got && holds[g][blk as usize] == Some(keys[s][last(g, b)])),
                                "entry {b} of group {g} is not the block asked for"
                            );
                        }
                    }
                    found += (got > 0) as usize;
                    len[s] = got;
                }
                4 if len[s] > 0 => {
                    let got = p.shrink(s, 1 + rnd(len[s]), slack);
                    if got > 0 {
                        // (from there on it is another sequence)
                        next += 1;
                        id[s] = (id[s].0, next, id[s].2.min(got));
                        if id[s].2 < got {
                            // its tokens before the cut are of two streams: the names stay those of what it holds
                            let old = keys[s].clone();
                            keys[s] = old[..got / BLOCK].iter().copied().chain(std::iter::repeat_n(0, ctx / BLOCK - got / BLOCK)).collect();
                        } else {
                            keys[s] = names(id[s].0, id[s].1, id[s].2, ctx);
                        }
                        len[s] = got;
                        cuts += 1;
                    }
                }
                _ if len[s] > 0 || rnd(3) == 0 => {
                    if len[s] == 0 {
                        next += 1;
                        id[s] = (rnd(2) as u32, next, rnd(500));
                        keys[s] = names(id[s].0, id[s].1, id[s].2, ctx);
                    }
                    let to = (len[s] + 1 + rnd(40)).min(ctx);
                    let idle: usize = p.pools.iter().map(|q| q.idle.len()).sum();
                    if p.grow(s, to) {
                        taken += (p.pools.iter().map(|q| q.idle.len()).sum::<usize>() < idle) as usize;
                        // the tokens from its length to `to` are written: no block with a name among them
                        for g in 0..groups {
                            let c = covers[g];
                            for b in len[s] / c..to.div_ceil(c) {
                                let blk = p.table(s, g)[b] as usize;
                                assert!(
                                    blk != 0 && p.pools[g].name[blk] == 0 && p.pools[g].refs[blk] == 1,
                                    "a block written that has a name or another holder"
                                );
                                holds[g][blk] = (to >= (b + 1) * c && keys[s][last(g, b)] != 0).then_some(keys[s][last(g, b)]);
                            }
                        }
                        for b in len[s] / BLOCK..to / BLOCK {
                            p.name(s, b, keys[s][b]);
                        }
                        len[s] = to;
                    }
                }
                _ => {}
            }
            for g in 0..groups {
                let q = &p.pools[g];
                let mut count = vec![0u32; q.blocks as usize];
                for x in 0..slots {
                    for (b, &blk) in p.table(x, g).iter().enumerate() {
                        count[blk as usize] += (blk != 0) as u32;
                        assert!(blk == 0 || b * covers[g] < len[x], "sequence {x} of {} tokens holds entry {b}", len[x]);
                    }
                }
                assert_eq!(count, q.refs, "a block's count is not its holders");
                for blk in 1..q.blocks as usize {
                    let (free, idle) = (q.free.contains(&(blk as u32)), q.idle.values().any(|&b| b as usize == blk));
                    assert_eq!((free, idle), (q.refs[blk] == 0 && q.name[blk] == 0, q.refs[blk] == 0 && q.name[blk] != 0), "block {blk} of group {g}");
                    if q.name[blk] != 0 {
                        assert_eq!(
                            (q.index.get(&q.name[blk]), holds[g][blk]),
                            (Some(&(blk as u32)), Some(q.name[blk])),
                            "block {blk} of group {g} and its name"
                        );
                    }
                }
                assert_eq!(q.index.len(), q.name.iter().filter(|&&n| n != 0).count());
                assert_eq!(q.free.len() + q.idle.len() + q.refs.iter().filter(|&&r| r > 0).count(), q.blocks as usize - 1, "a block lost");
            }
        }
        // (the run did what it is for: as many of each for its steps as 300 in 30,000)
        assert!(
            [found, cuts, taken].iter().all(|&x| x * 30000 > 300 * steps),
            "{found} found, {cuts} cuts, {taken} growths that took a named block in {steps} steps"
        );
    }

    /// The room of a prompt of several windows, taken at once (`grow_from`), in pools of one sequence's: the sliding group's blocks are those its first pass reads, and every pass after
    /// grows into them, holding no more than the pool. A sequence that goes on by more than a chunk keeps the window its next pass reads. `grow` to the prompt's end takes the blocks
    /// of its last window instead, and its first pass then has none.
    #[test]
    fn a_prompt_room_holds_what_its_first_pass_reads() {
        // (a window of 64 tokens and a chunk of 32: 7 blocks of the sliding group, as `Dyn::page` sizes one sequence's)
        let pools = || Pages::new(&[34, 8], &[None, Some(64 + 32)], 1, 512);
        let mut p = pools();
        assert!(p.grow_from(0, 0, 301, 32));
        assert!(p.table(0, 1)[..7].iter().all(|&b| b != 0) && p.held(1) == 7);
        for at in (0..300).step_by(32) {
            assert!(p.grow_from(0, at, (at + 32).min(300), 32) && p.held(1) <= 7, "the pass at {at}");
        }
        // at 300, on to 400 at once: the window before 300 (entries 14 to 18) is in the same blocks
        let before = p.table(0, 1)[14..19].to_vec();
        assert!(p.grow_from(0, 300, 400, 32));
        assert_eq!(p.table(0, 1)[14..19], before[..]);
        let mut q = pools();
        assert!(q.grow(0, 301) && !q.grow(0, 32));
    }

    /// A sequence asked for room twice in a step (as its prompt is let in, then before its pass) is promised each page once; a later ask that reaches further adds
    /// only the pages past the first's.
    #[test]
    fn a_step_promises_a_sequences_pages_once() {
        // (a prompt of 40 tokens let in: pages 0, 1, 2)
        let (more, had) = pages_more(None, 0, 41);
        assert_eq!((more, had), (3, (0, 3)));
        // (asked again before its pass: nothing more)
        assert_eq!(pages_more(Some(had), 0, 41), (0, (0, 3)));
        // (a pass of fewer tokens: nothing more; one that reaches a page further: that page)
        assert_eq!(pages_more(Some(had), 0, 20), (0, (0, 3)));
        assert_eq!(pages_more(Some(had), 0, 49), (1, (0, 4)));
        // (a decode step in the middle of a page: its page; no token: none)
        assert_eq!(pages_more(None, 37, 38), (1, (2, 3)));
        assert_eq!(pages_more(None, 37, 37), (0, (2, 2)));
    }

    /// A made-up GPU's 12-bit pools: each raw pool's slabs and those its status counts as taken, the escape chunks likewise, the copies on the swap's stream that have not
    /// landed, in order (the slabs of each pool and the chunks each takes; a copy out's release gives back, less than nothing), and the slabs the named blocks no one holds keep.
    struct MadeUp {
        slabs: Vec<i64>,
        taken: Vec<i64>,
        chunks: i64,
        ctaken: i64,
        side: std::collections::VecDeque<(Vec<i64>, i64)>,
        idle: Vec<i64>,
    }

    impl MadeUp {
        fn new(slabs: &[i64], taken: &[i64]) -> MadeUp {
            MadeUp { slabs: slabs.to_vec(), taken: taken.to_vec(), chunks: 1024, ctaken: 0, side: Default::default(), idle: vec![0; slabs.len()] }
        }
        /// The swap's stream runs its first copy: the GPU does, whatever the host reads meanwhile.
        fn run(&mut self) {
            if let Some((s, c)) = self.side.pop_front() {
                self.taken.iter_mut().zip(&s).for_each(|(t, x)| *t += x);
                self.ctaken += c;
            }
        }
    }

    impl Pools for MadeUp {
        fn land(&mut self) -> Result<()> {
            while !self.side.is_empty() {
                self.run();
            }
            Ok(())
        }
        fn drop_idle(&mut self) -> Result<()> {
            self.taken.iter_mut().zip(&mut self.idle).for_each(|(t, i)| *t -= std::mem::take(i));
            Ok(())
        }
        fn free(&mut self) -> Result<(Vec<i64>, i64)> {
            Ok((self.slabs.iter().zip(&self.taken).map(|(s, t)| s - t).collect(), self.chunks - self.ctaken))
        }
    }

    /// A sequence copied back is counted once, by the pools, whenever its copy lands: before the plan reads them, between the plan and the step's own reading, or after
    /// both. Gemma 4's KV-sharing case as an A10 ran it, every page raw: its sliding rings' raw pool of 64 slabs that its 3 rings draw on, the full ring's of 70; a
    /// sequence at 133 tokens holds 7 sliding pages and 9 full ones (21 and 9 slabs), one copied back 21 and 10. The plan's decode row (a page: 3 slabs and 1) is had
    /// at the step's own reading too (counted twice, the copy left 1 slab of the 3: the engine ended "no block left for token 134"); a growth after the copy landed is had
    /// (no sequence paused for room that is there); a second copy back of 21 sliding slabs is had (22 free, not 1); and where the pools are short a refusal waits for
    /// nothing in flight: a copy out's release on the swap's stream, the named blocks no one holds.
    #[test]
    fn a_copy_back_is_counted_once_whenever_it_lands() {
        let (held, back) = ([21i64, 9], [21i64, 10]);
        for lands in 0..3 {
            let mut g = MadeUp::new(&[64, 70], &held);
            let mut l = Ledger::new(vec![3, 1]);
            assert!(l.copy_back(&mut g, 1, &back, 0).unwrap(), "the copy back's room");
            g.side.push_back((back.to_vec(), 0));
            if lands == 0 {
                g.run();
            }
            let plan = l.counted(&mut g).unwrap();
            assert!(l.grow(&mut g, 0, 133, 134).unwrap(), "copy landed {lands}: the plan's decode row");
            if lands == 1 {
                g.run();
            }
            // (the step's own reading, as a pass outside the scheduler asks: its step's promises given up first)
            l.stepped();
            let hold = l.counted(&mut g).unwrap();
            assert_eq!(hold, plan, "copy landed {lands}: the plan's count and the step's");
            assert_eq!(hold.0, [64 - 21 - 21, 70 - 9 - 10], "copy landed {lands}: each page counted once, where it is");
            assert!(l.grow(&mut g, 0, 133, 134).unwrap(), "copy landed {lands}: the step's own reading");
            // (a second copy back of a sequence of the same pages, the first's copy landed or not)
            l.stepped();
            if lands == 2 {
                g.run();
            }
            assert!(l.copy_back(&mut g, 2, &[21, 4], 0).unwrap(), "copy landed {lands}: a second copy back, 22 slabs free");
        }
        // (short: a copy out's release on the swap's stream, then the named blocks no one holds, make the room; truly short, no)
        let mut g = MadeUp::new(&[64, 70], &[63, 0]);
        g.side.push_back((vec![-21, 0], 0));
        assert!(Ledger::new(vec![3, 1]).grow(&mut g, 0, 133, 134).unwrap() && g.side.is_empty(), "a copy out's release");
        let mut g = MadeUp::new(&[64, 70], &[63, 0]);
        g.idle = vec![6, 0];
        assert!(Ledger::new(vec![3, 1]).grow(&mut g, 0, 40, 41).unwrap() && g.idle == [0, 0], "the named blocks no one holds");
        let mut g = MadeUp::new(&[64, 70], &[62, 0]);
        assert!(!Ledger::new(vec![3, 1]).grow(&mut g, 0, 40, 41).unwrap(), "2 slabs free of the 3 a page takes");
    }

    /// Growth takes blocks in every group or in none; a sequence past the context never grows.
    #[test]
    fn growth_is_all_or_nothing() {
        let mut p = Pages::new(&[11, 101], &[None, Some(48)], 3, 512);
        assert!(p.grow(0, 160));
        assert_eq!(p.free(0).0, 0);
        assert!(!p.grow(1, 16));
        assert!(p.table(1, 0).iter().chain(p.table(1, 1)).all(|&b| b == 0) && p.free(1).0 == 100 - 3, "a failed growth takes nothing");
        p.release(0);
        assert!(p.grow(1, 16) && !p.grow(2, 513));
    }

    /// The entries that changed are reported once, as one range covering them.
    #[test]
    fn changed_entries_are_reported_once() {
        let mut p = Pages::new(&[100, 100], &[None, Some(32)], 1, 512);
        assert!(p.grow(0, 50));
        assert_eq!(p.take_dirty(0, 0), Some((0, 4)));
        assert_eq!(p.take_dirty(0, 0), None);
        assert!(p.grow(0, 120));
        assert_eq!(p.take_dirty(0, 0), Some((4, 8)));
        // sliding: blocks 1..4 taken at 50 tokens; at 120, 1..4 given back and 5..8 taken
        assert_eq!(p.take_dirty(0, 1), Some((1, 8)));
    }

    /// One sequence alone holds what the capacity says and no more: the full group's blocks bound it, a sliding group with a window and a chunk's blocks does not.
    #[test]
    fn a_sequence_alone_holds_its_capacity() {
        let p = Pages::new(&[33, 9], &[None, Some(96)], 1, 4096);
        assert_eq!(p.capacity(), Some(32 * BLOCK));
        let mut p = Pages::new(&[33, 9], &[None, Some(96)], 1, 4096);
        assert!(p.grow(0, 32 * BLOCK) && !p.grow(0, 32 * BLOCK + 1));
        // a sliding pool too small for its window: it bounds the sequence instead
        let mut q = Pages::new(&[1000, 5], &[None, Some(96)], 1, 4096);
        let cap = q.capacity().unwrap();
        assert!(cap == 3 * BLOCK && q.grow(0, cap));
        // neither bounds it: none
        assert_eq!(Pages::new(&[1000, 9], &[Some(64), Some(96)], 1, 4096).capacity(), None);
    }

    /// #589: the room for more sequences of a length is what the pools hold of them: a full group's blocks a token's place each, exactly; a sliding group's for its
    /// window and a pass at most, so the answer can be grown, pass by pass, and is never more than can. Blocks a sequence holds are not had; blocks it gave back are.
    #[test]
    fn the_room_for_more_sequences_is_what_can_be_grown() {
        // (a full group of 32 usable blocks and a sliding one of 8: sequences of 4 blocks, 2 by the sliding group's 8; of 8 blocks, the full group's 4 and the
        // sliding group's window and pass, 1)
        let p = Pages::new(&[33, 9], &[None, Some(96)], 4, 4096);
        assert_eq!((p.room_for(4 * BLOCK, 32, &[]), p.room_for(8 * BLOCK, 32, &[]), p.room_for(40 * BLOCK, 32, &[])), (Some(2), Some(1), Some(0)));
        // (the full group alone: exact)
        let mut q = Pages::new(&[33], &[None], 8, 4096);
        assert_eq!(q.room_for(5 * BLOCK, 32, &[]), Some(6));
        for s in 0..6 {
            assert!(q.grow(s, 5 * BLOCK), "sequence {s}");
        }
        assert!(!q.grow(6, 5 * BLOCK) && q.room_for(5 * BLOCK, 32, &[]) == Some(0));
        // (a sequence kept for a next turn gives its blocks up when room is wanted: counted as had; one whose start another shares, only what it alone holds)
        assert_eq!((q.room_for(5 * BLOCK, 32, &[1]), q.room_for(5 * BLOCK, 32, &[1, 2])), (Some(1), Some(2)));
        assert_eq!(q.share(1, 7, 3 * BLOCK, 32), 3 * BLOCK);
        assert_eq!(q.room_for(BLOCK, 32, &[1]), Some(2 + 2), "two free and the two blocks sequence 1 alone holds");
        q.release(7);
        q.release(0);
        assert_eq!(q.room_for(5 * BLOCK, 32, &[]), Some(1));
        // (a long window's sliding group: what it says is grown a pass of 32 tokens at a time, every sequence to its end)
        let (tokens, slack) = (20 * BLOCK, 32);
        let mut r = Pages::new(&[1001, 30], &[None, Some(96)], 8, 4096);
        let n = r.room_for(tokens, slack, &[]).unwrap();
        assert!(n >= 2, "{n}");
        for s in 0..n {
            for upto in (slack..=tokens).step_by(slack) {
                assert!(r.grow(s, upto), "sequence {s} at {upto} of the {n} the room said");
            }
        }
        // (no groups: none)
        assert_eq!(Pages::new(&[], &[], 1, 64).room_for(64, 32, &[]), None);
    }

    /// Many sequences growing, sharing a start, finding one by name, being cut back and ending at random, some of their windows kept: a block's holders are the table entries
    /// that name it, a block with none is free or waits by its name and no other is, none is lost, and a growth or a share that fails leaves no trace. A sequence never
    /// holds a block past its length, so nothing it writes is another's.
    #[test]
    fn blocks_are_counted_and_never_lost() {
        let (slots, ctx, slack) = (6, 640, 32);
        // (group 2: blocks of 64 tokens, compressed entries')
        let mut p = Pages::covering(&[60, 30, 20], &[None, Some(48 + slack), None], &[BLOCK, BLOCK, 4 * BLOCK], slots, ctx);
        let (groups, covers) = (3, [BLOCK, BLOCK, 4 * BLOCK]);
        let mut len = vec![0usize; slots];
        // (the names of each sequence's full blocks, and those of the ones that ended last)
        let (mut keys, mut ended, mut next): (Vec<Vec<u128>>, Vec<Vec<u128>>, u128) = (vec![Vec::new(); slots], vec![Vec::new(); 4], 0);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |m: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m as u64) as usize
        };
        let (mut shares, mut cuts, mut found, mut kept) = (0, 0, 0, 0);
        // (under Miri, which interprets each step a thousand times slower, the first 400 of the same sequence of steps)
        let steps = if cfg!(miri) { 400 } else { 20000 };
        for _ in 0..steps {
            let s = rnd(slots);
            let before: Vec<Vec<Vec<u32>>> = (0..slots).map(|s| (0..groups).map(|g| p.table(s, g).to_vec()).collect()).collect();
            match rnd(10) {
                0 => {
                    p.release(s);
                    len[s] = 0;
                    ended[rnd(4)] = std::mem::take(&mut keys[s]);
                }
                4 if len[s] == 0 => {
                    // a start found by name
                    let of = &ended[rnd(4)];
                    let got = p.adopt(s, of, slack);
                    keys[s] = of[..got / BLOCK].to_vec();
                    found += (got > 0) as usize;
                    len[s] = got;
                }
                5 => {
                    p.prompt_ends(s, rnd(ctx), BLOCK * (1 + 3 * rnd(2)), slack);
                    p.runs_again(s, rnd(ctx) / BLOCK * BLOCK);
                }
                1 | 2 if len[s] == 0 => {
                    // the start of another sequence
                    let from = rnd(slots);
                    let got = p.share(from, s, rnd(len[from] + 1), slack);
                    assert!(got % BLOCK == 0 && got <= len[from]);
                    if got == 0 {
                        assert!((0..slots).all(|x| (0..groups).all(|g| p.table(x, g) == &before[x][g][..])));
                    }
                    shares += (got > 0) as usize;
                    len[s] = got;
                    keys[s] = keys[from][..got / BLOCK].to_vec();
                }
                3 if len[s] > 0 => {
                    let to = 1 + rnd(len[s]);
                    let got = p.shrink(s, to, slack);
                    // (to the start of a block others hold too, of BLOCK tokens or of 64)
                    assert!(got == 0 || got == to || got == to / BLOCK * BLOCK || got == to / 64 * 64, "{got} for {to}");
                    if got == 0 {
                        assert!((0..groups).all(|g| p.table(s, g) == &before[s][g][..]));
                    } else {
                        len[s] = got;
                        keys[s].truncate(got / BLOCK);
                        cuts += 1;
                    }
                }
                _ => {
                    let to = (len[s] + 1 + rnd(slack)).min(ctx);
                    if p.grow_from(s, len[s], to, slack) {
                        for b in len[s] / BLOCK..to / BLOCK {
                            next += 1;
                            p.name(s, b, next);
                            keys[s].push(next);
                        }
                        len[s] = to;
                    } else {
                        assert!((0..groups).all(|g| p.table(s, g) == &before[s][g][..]));
                    }
                }
            }
            for g in 0..groups {
                let mut named = vec![0u32; p.pools[g].blocks as usize];
                for x in 0..slots {
                    for (b, &blk) in p.table(x, g).iter().enumerate() {
                        if blk != 0 {
                            named[blk as usize] += 1;
                            assert!(b * covers[g] < len[x], "sequence {x} of {} tokens holds entry {b}", len[x]);
                        }
                    }
                }
                assert_eq!(named, p.pools[g].refs, "a block's count is not its holders");
                assert!((0..slots).all(|x| p.known[x][g].holds(p.table(x, g))), "what is known of the entries is not so");
                let q = &p.pools[g];
                let mut free: Vec<u32> = q.free.iter().chain(q.idle.values()).copied().collect();
                free.sort_unstable();
                let want: Vec<u32> = (1..q.blocks).filter(|&b| named[b as usize] == 0).collect();
                assert_eq!(free, want, "the blocks that can be had are not the ones no one holds");
                assert!(q.free.iter().all(|&b| q.name[b as usize] == 0) && q.idle.iter().all(|(a, &b)| q.name[b as usize] != 0 && q.age[b as usize] == *a));
                kept += q.kept.iter().zip(&q.refs).any(|(&k, &r)| k && r == 0) as usize;
            }
            // a block held by several is full and below the length of each: no one writes it
            for x in 0..slots {
                for g in 0..groups {
                    for (b, &blk) in p.table(x, g).iter().enumerate() {
                        assert!(
                            blk == 0 || p.pools[g].refs[blk as usize] == 1 || (b + 1) * covers[g] <= len[x],
                            "sequence {x} would write a block others hold"
                        );
                    }
                }
            }
        }
        // (the run did what it is for: as many shares and cuts for its steps as 100 and 200 in 20,000, and, but in Miri's few, starts found by name and windows kept)
        assert!(
            shares * 20000 > 100 * steps && cuts * 20000 > 200 * steps && (cfg!(miri) || (found > 40 && kept * 2 > steps)),
            "{shares} shares, {cuts} cuts, {found} starts found by name, windows kept after {kept} of {steps} steps"
        );
    }

    /// A long sequence that grows by a few tokens has its last entries looked at and no others: those before them are known to hold their blocks, or in a sliding group to
    /// hold none any more; also after a cut back, and none of it is taken over by the next sequence of the slot.
    #[test]
    fn a_long_text_is_not_walked_to_grow_by_a_token() {
        let mut p = Pages::new(&[200, 200], &[None, Some(64 + 32)], 1, 2048);
        assert!((1..=1000).all(|n| p.grow(0, n)));
        let looked = |p: &Pages, g: usize, upto: usize| {
            let (lo, hi) = p.span(g, upto);
            let k = p.known[0][g];
            (lo - k.none.min(lo), hi - k.past(lo, hi), k.end)
        };
        assert_eq!((looked(&p, 0, 1009), looked(&p, 1, 1009)), ((0, 1, 63), (1, 1, 63)));
        assert_eq!(p.shrink(0, 990, 32), 990);
        assert_eq!((looked(&p, 0, 1009), looked(&p, 1, 1009)), ((0, 2, 62), (1, 2, 62)));
        p.release(0);
        assert_eq!((looked(&p, 0, 1009).1, looked(&p, 1, 1009).1), (64, 7));
        assert!(p.grow(0, 100) && p.table(0, 0)[..7].iter().all(|&b| b != 0));
    }

    /// A sequence that shared a start holds a sliding group's blocks from the window before that start on. As it grows it is given no block for the entries before (they
    /// were never its own, and an empty block there would pass for the tokens' keys and values): a cut back that reads them is refused.
    #[test]
    fn a_sharer_is_given_no_block_before_the_window_it_shared() {
        // (a window of 64 tokens and a chunk of 32)
        let mut p = Pages::new(&[200, 200], &[None, Some(64 + 32)], 2, 1024);
        assert!(p.grow(0, 208));
        // 192 tokens of it shared: the sliding group from the window before 192, entry 8, on
        assert_eq!(p.share(0, 1, 200, 32), 192);
        assert_eq!((p.table(1, 1)[7], p.table(1, 1)[8] != 0), (0, true));
        // it grows by a token: a sequence from its first token would hold the entries from 6 on (the window and a chunk behind 193); this one none before 8
        assert!(p.grow(1, 193));
        assert!(p.table(1, 1)[..8].iter().all(|&b| b == 0) && p.table(1, 1)[8..13].iter().all(|&b| b != 0));
        // a cut to 180 (to 176, the start of a block both hold) reads the window from entry 7: refused, and nothing changes
        assert_eq!((p.cut_len(1, 180, 32), p.shrink(1, 180, 32)), (0, 0));
        // grown by a chunk more it holds what any sequence of its length does; a cut to 200 is its own
        assert!(p.grow(1, 225) && p.table(1, 1)[..8].iter().all(|&b| b == 0) && p.table(1, 1)[8..15].iter().all(|&b| b != 0));
        assert_eq!(p.shrink(1, 200, 32), 200);
        // released, the slot begins as any other
        p.release(1);
        assert!(p.grow(1, 100) && p.table(1, 1)[0] != 0);
    }

    /// Guessed tokens that are not kept give a sliding group's blocks up for good: the step had room for them, so that the window went over a block's end with them, and with the
    /// reply back behind that end nothing asks for the block again, which no step reads. (It was: in one user's pool, whose blocks the sequence then holds, there was none to have, and
    /// the reply ended as one the cache does not hold; elsewhere an empty block stood where the tokens' keys and values had been, for a cut back to read.)
    #[test]
    fn guesses_that_are_not_kept_take_no_block_again_that_the_window_gave_up() {
        // (Gemma 4 with one user: a window of 1,024 tokens and a chunk of 512, 97 blocks of them and a context of 16,384)
        let (window, chunk) = (1024, 512);
        for guessed in 1..=15 {
            let mut p = Pages::new(&[1026, 98], &[None, Some(window + chunk)], 1, 16384);
            assert!(p.grow_from(0, 0, 2049, chunk));
            for at in (0..2048).step_by(chunk) {
                assert!(p.grow_from(0, at, at + chunk, chunk));
            }
            // (a token a step is kept, whatever was guessed after it)
            for n in 2048..2048 + 200 {
                assert!(p.grow_from(0, n, n + 1, chunk), "{guessed} guessed: no room for token {n}");
                let first = p.table(0, 1).iter().position(|&b| b != 0).expect("a window");
                if p.grow_from(0, n, n + 1 + guessed, chunk) {
                    assert!(p.table(0, 1)[..first].iter().all(|&b| b == 0), "a block given up was taken again");
                }
                assert!(p.table(0, 1)[(n + 1 - window) / BLOCK..=n / BLOCK].iter().all(|&b| b != 0), "the window behind token {n}");
            }
        }
    }

    /// A block given to a sequence that is past its first tokens is one no step writes those to: a step that reads one of them is counted, and so is an entry with no block. Not one
    /// that reads the tokens written since alone.
    #[test]
    fn a_read_of_what_no_step_wrote_is_counted() {
        let (window, chunk) = (32, 16);
        let mut p = Pages::new(&[16, 16], &[None, Some(window + chunk)], 1, 256);
        // (as the passes go: each writes from where the last ended)
        for at in (0..96).step_by(chunk) {
            assert!(p.grow_from(0, at, at + chunk, chunk));
            assert_eq!(p.unwritten(0, at, chunk).0, 0);
        }
        p.release(0);
        // (a sequence said to hold 40 tokens, which has had no block until now)
        assert!(p.grow_from(0, 40, 56, chunk));
        assert_eq!(p.unwritten(0, 55, chunk), (2, 3), "tokens 24 to 39 are read, of the second block and the third");
        assert!(p.grow_from(0, 56, 72, chunk));
        assert_eq!(p.unwritten(0, 70, chunk), (1, 3), "token 39 is read");
        assert_eq!(p.unwritten(0, 71, chunk), (0, 3), "from token 40 on");
        assert_eq!(p.unwritten(0, 40, chunk), (3, 3), "the first entry has no block any more");
    }

    /// A sequence that begins as another does names that one's full blocks and holds them with it: they stay while either holds them, the other's end or cut gives back only
    /// what no one else holds, and a cut into a block both hold is to that block's start.
    #[test]
    fn a_start_is_shared_and_its_blocks_outlive_either_holder() {
        let mut p = Pages::new(&[200, 200], &[None, Some(64 + 32)], 3, 1024);
        assert!(p.grow(0, 100));
        // 70 tokens of it: 4 full blocks (64 tokens)
        assert_eq!(p.share(0, 1, 70, 32), 64);
        assert_eq!(
            (&p.table(1, 0)[..5], p.table(1, 1)[..4].to_vec()),
            (&[p.table(0, 0)[0], p.table(0, 0)[1], p.table(0, 0)[2], p.table(0, 0)[3], 0][..], p.table(0, 1)[..4].to_vec())
        );
        assert_eq!((p.held(0), p.held(1)), (7, 7), "no block more is held: the four are held twice");
        // the second grows on its own blocks
        assert!(p.grow(1, 90));
        assert!(p.table(1, 0)[4] != 0 && p.table(1, 0)[4] != p.table(0, 0)[4] && p.held(0) == 9);
        // less than a block, a sequence that holds something, a sequence and itself: nothing
        assert_eq!((p.share(0, 2, 15, 32), p.share(0, 1, 64, 32), p.share(0, 0, 64, 32)), (0, 0, 0));
        // the first ends: the shared blocks stay with the second
        p.release(0);
        assert_eq!((p.held(0), p.table(1, 0)[..6].iter().filter(|&&b| b != 0).count()), (6, 6));
        // a third shares the second's start; the second is cut into a block both hold: to that block's start
        assert_eq!(p.share(1, 2, 64, 32), 64);
        assert_eq!(p.shrink(1, 50, 32), 48);
        assert_eq!((p.table(1, 0)[..4].iter().filter(|&&b| b != 0).count(), p.table(2, 0)[3] != 0, p.held(0)), (3, true, 4));
        // a cut into a block of its own is to the token
        assert!(p.grow(2, 80));
        assert_eq!(p.shrink(2, 70, 32), 70);
        p.release(1);
        p.release(2);
        assert_eq!((p.held(0), p.held(1), p.free(0).0, p.free(1).0), (0, 0, 199, 199));
        // a sliding group: a start whose blocks the sequence gave up as it grew cannot be shared
        assert!(p.grow(0, 500));
        assert_eq!(p.share(0, 1, 200, 32), 0);
        assert_eq!(p.share(0, 1, 480, 32), 480, "tokens 416 on are held: what a step at 480 reads");
        assert!(p.table(1, 1)[..26].iter().all(|&b| b == 0) && p.table(1, 1)[26..30].iter().all(|&b| b != 0) && p.table(1, 0)[..30].iter().all(|&b| b != 0));
    }
}
