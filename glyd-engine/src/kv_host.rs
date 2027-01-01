//! The host tier of KV pages (#569; docs/design/runtime.md section 5): the blocks that leave the GPU kept in the computer's memory by their names (`kv::block_hash`), in
//! the form the GPU held them in, so that a conversation that comes back after its pages left the GPU has them copied back instead of computed again from its tokens.
//!
//! One store (`HostPages`), bounded by bytes, is the one place KV pages are held off the GPU: the scheduler puts a finished conversation's blocks in it as the GPU's
//! pages are taken for others (`sched::Sched::host_tier`) and takes a prompt's run of them back where the copy costs less than its recompute (`pays`, at the rates
//! this run's own copies and prompt passes have gone at: `Rates`). On shared
//! pages the scheduler takes the pages back itself; the description executor, whose pools take its named blocks for others inside it, copies each to the host
//! as it goes and back into its pools for a start that finds it here (src/dynamic/kvhost.rs: `ModelStep::host_spilled`, `host_reach`, `adopt_host`).
//!
//! The store is the one interface to KV pages off the GPU, and holds them in two forms within one byte limit. Blocks by name (above: `put`, `take`, `run`,
//! `resume`, `remove`), what a block that must not go while a sequence waits on it is pinned among (`pin`); and a sequence's image (`hold`, `let_go`): a run of
//! the store's own memory, made by the step as the GPU's copies need it (pinned and mapped into the device's addresses: `Maker`), that a sequence sent back for
//! room is copied into whole, its blocks, its 12-bit pages' images and its recurrent states at its current place, and copied back from (src/dynamic/swap.rs,
//! #328). An image is kept whatever room is wanted until it is let go: the blocks by name give it their room, the least recently used first. Sleep (#451) is
//! every sequence held so, and the offload tiers of #202 are blocks by name: both are to call these, and no other place holds KV pages on the host.
//!
//! Eviction is by bytes: a block is taken out only where no block after it is held (a leaf of the chains the store holds), so a start that several conversations share
//! (a system prompt) stays while any of them is held and is touched with each, and a chain goes from its end back: the tails of old answers go first. Among the
//! leaves, the least recently used goes first; of the same round's, a reply's block before a prompt's, and the deeper before the shallower. On a model a layer
//! group of which slides, a conversation is found whole or not at all: the use of a block is the last request for a conversation that goes over it there, not the
//! time its copy came (`put_used`, `used`), and one that was away for too long gets no place (`let_in`).
//!
//! A block is found only by its name, which hashes its scope's root (a request's `cache_salt`: `kv::block_root`) with every token before it: a request of another
//! scope never finds it. Where a recurrent model needs its states at the place it goes on from, only a block stored with them is a place to go on from (`resume`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// Why the tier is off for a step that does not copy its blocks to the host (`sched::ModelStep::host_block_bytes`): one whose keys and values are not in the
/// description executor's pages (a model in stages over GPUs, every layer across them, or one sequence at a time).
pub const NO_HOST_COPY: &str = "this model's engine does not copy its KV blocks to the host: its keys and values are not in the description executor's pages \
                                (a model in stages over GPUs, every layer across them, or one sequence at a time), so the blocks that leave the GPU are let go as before";

/// Why the tier is off for a slot step that copies its blocks to the host but finds none by name, so that none would be found there either.
pub const NOT_BY_NAME: &str = "this model's engine finds no KV block by name (finished sequences are not kept, or a model with recurrent states keeps them at \
                               no block boundary), so a block kept on the host would not be found again: the blocks that leave the GPU are let go as before";

/// How a block's keys and values are held, on the host as on the GPU: bf16 pages as their bytes, lossless 12-bit pages as they are (`Lib::kv_save`'s image).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Bf16,
    Lossless12,
}

/// A block as the host holds it: its bytes in its form, and the states after its last token where a recurrent model marks it there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostBlock {
    pub form: Form,
    pub bytes: Vec<u8>,
    pub states: Option<Vec<u8>>,
}

impl HostBlock {
    /// What it takes of the store's bytes.
    pub fn size(&self) -> u64 {
        (self.bytes.len() + self.states.as_ref().map_or(0, Vec::len)) as u64
    }
}

/// What a block holds, which eviction weighs: a prompt's tokens (a system prompt, the turns a conversation sends again) or a reply's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Reply,
    Prompt,
}

struct Entry {
    block: Arc<HostBlock>,
    parent: Option<u128>,
    part: Part,
    depth: u32,
    used: u64,
    pinned: bool,
    /// Whether a prompt had it back (`take`).
    read: bool,
}

/// How many conversations' last requests are remembered (`Talks`), past which the half asked for longest ago are forgotten and count as new ones. A bound of its memory alone: some 5 MB.
const TALKS: usize = 1 << 16;

/// Once in how many requests a conversation has a place that would have none (`HostPages::let_in`): whether those the store holds are asked for any more is not known before they are. The number is a
/// trade, and no figure of a model or a card: a smaller one gives somebody who comes back after a long break a place sooner, a larger one leaves more to conversations that take turns. At this one
/// those find up to 6% less than with no such try (simulated with the pools and the store alone, 26 and 40 conversations in several orders, room for some 19 of them).
const TRY: u64 = 32;

/// The conversations asked for so far, whether the store holds anything of them or not (`HostPages::let_in`).
#[derive(Default)]
struct Talks {
    /// The requests let in: each one's number is how many there were with it.
    asks: u64,
    /// By the name of a block of a conversation's last prompt which every later prompt of it has too: that request. It is the last full block but one: a template may end a prompt in other
    /// tokens than those the next one has there (what opens the reply, before its text), a few at most.
    last: HashMap<u128, u64>,
    /// Of those the ones whose block of that name the store holds, by their requests: a conversation's end goes first, so the store has what the next prompt goes on from.
    held: BTreeMap<u64, u128>,
    /// The last request that had a place for a try (`TRY`).
    tried: u64,
}

impl Talks {
    /// The request of the conversation asked for longest ago whose end the store holds.
    fn oldest(&self) -> Option<u64> {
        self.held.keys().next().copied()
    }
    /// One more request, whose prompt's full blocks are named `keys` (`has`: whether the store holds a name): how many blocks the last prompt of its conversation had, and which request that was.
    /// None where there was none.
    fn asked_for(&mut self, keys: &[u128], has: impl Fn(u128) -> bool) -> Option<(usize, u64)> {
        self.asks += 1;
        let was = (0..keys.len()).rev().find_map(|i| self.last.remove(&keys[i]).map(|at| (i + 1, at)));
        if let Some((_, at)) = was {
            self.held.remove(&at);
        }
        if self.last.len() >= TALKS {
            let since = self.asks.saturating_sub(TALKS as u64 / 2);
            self.last.retain(|_, at| *at > since);
            self.held.retain(|at, _| *at > since);
        }
        if let Some(&k) = keys.len().checked_sub(2).or(keys.len().checked_sub(1)).map(|i| &keys[i]) {
            self.last.insert(k, self.asks);
            if has(k) {
                self.held.insert(self.asks, k);
            }
        }
        was
    }
    /// The store holds the block named `key` from now on.
    fn came(&mut self, key: u128) {
        if let Some(&at) = self.last.get(&key) {
            self.held.insert(at, key);
        }
    }
    /// The store holds the block named `key` no more.
    fn went(&mut self, key: u128) {
        if let Some(at) = self.last.get(&key) {
            self.held.remove(at);
        }
    }
}

/// A block's place in the order eviction takes them: the least recently used first, then a reply's before a prompt's, then the deepest.
type Order = (u64, bool, std::cmp::Reverse<u32>, u128);

impl Entry {
    fn order(&self, key: u128) -> Order {
        (self.used, self.part == Part::Prompt, std::cmp::Reverse(self.depth), key)
    }
}

/// What the store has done since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostStats {
    /// Blocks put in, blocks copied back out for a prompt, blocks evicted for room, and blocks refused (bigger than the store, no room that could be made, or the next to go themselves: `put_used`);
    /// and the copies back not made because they were priced above running their tokens again (`pays`: a copy, not a block).
    pub stored: u64,
    pub returned: u64,
    pub evicted: u64,
    pub refused: u64,
    pub declined: u64,
    /// The bytes put in, and the blocks evicted that no prompt had back: what the copies out cost, and how much of it was for nothing.
    pub stored_bytes: u64,
    pub unread: u64,
}

/// The bytes a segment of the store's memory for images is made in (more where one image is larger: it has a segment of its own), and the alignment of an image
/// in it (the copy kernel's 16-byte words; a step lays its parts out at this alignment from the image's start).
pub const SEGMENT: usize = 256 << 20;
pub const ALIGN: usize = 256;

/// A segment of the store's memory for images: `bytes` at `ptr`, which the GPU's copies read and write directly (pinned and mapped into the device's addresses,
/// as the step makes it), or plain memory (a test's step). It is the store's until the store drops it.
pub struct Seg {
    pub ptr: *mut u8,
    pub bytes: usize,
    _own: Box<dyn std::any::Any>,
}

impl Seg {
    /// The segment of `bytes` at `ptr` that `own` holds (dropped with the segment).
    pub fn new(ptr: *mut u8, bytes: usize, own: Box<dyn std::any::Any>) -> Seg {
        Seg { ptr, bytes, _own: own }
    }

    /// A segment of plain memory, zeroed: a step's that copies with the host's own hands (a test's).
    pub fn plain(bytes: usize) -> Seg {
        let mut v = vec![0u8; bytes].into_boxed_slice();
        let ptr = v.as_mut_ptr();
        Seg { ptr, bytes, _own: Box::new(v) }
    }
}

/// How a step has the store's segments made (`sched::ModelStep::swap_memory`): `bytes` of memory, None where the computer cannot give them now.
pub type Maker = Box<dyn FnMut(usize) -> Option<Seg>>;

/// A sequence's image as the store holds it (`HostPages::hold`): its number, the host address of its bytes (where the GPU's copies read and write it), and
/// how many there are (a multiple of ALIGN). The bytes are the store's until it is let go (`HostPages::let_go`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hold {
    pub id: u64,
    pub ptr: u64,
    pub bytes: usize,
}

/// The free ranges of the segments, (segment, offset, bytes) in order: first fit, and a range given back joined to its neighbours (never across segments).
#[derive(Default)]
struct Ranges(Vec<(usize, usize, usize)>);

impl Ranges {
    fn take(&mut self, len: usize) -> Option<(usize, usize)> {
        let i = self.0.iter().position(|r| r.2 >= len)?;
        let (seg, off, have) = self.0[i];
        if have == len {
            self.0.remove(i);
        } else {
            self.0[i] = (seg, off + len, have - len);
        }
        Some((seg, off))
    }

    fn give(&mut self, seg: usize, off: usize, len: usize) {
        let i = self.0.partition_point(|r| (r.0, r.1) < (seg, off));
        self.0.insert(i, (seg, off, len));
        if i + 1 < self.0.len() && self.0[i + 1].0 == seg && off + len == self.0[i + 1].1 {
            self.0[i].2 += self.0.remove(i + 1).2;
        }
        if i > 0 && self.0[i - 1].0 == seg && self.0[i - 1].1 + self.0[i - 1].2 == off {
            self.0[i - 1].2 += self.0.remove(i).2;
        }
    }
}

/// The store's memory for images: its segments (None: one given back), their free ranges, the bytes made, and each image held by its number (segment, offset,
/// bytes), with how segments are made and how large.
#[derive(Default)]
struct Images {
    segs: Vec<Option<Seg>>,
    ranges: Ranges,
    made: u64,
    held: HashMap<u64, (usize, usize, usize)>,
    next: u64,
    segment: usize,
    make: Option<Maker>,
    /// The share of the limit the plan gave images (what the limit was raised by).
    room: u64,
}

impl Images {
    /// A segment that holds no image, given back to the computer: its bytes. None: every segment holds one.
    fn give_back_one(&mut self) -> Option<u64> {
        let i = self.segs.iter().enumerate().position(|(i, s)| s.as_ref().is_some_and(|s| self.ranges.0.contains(&(i, 0, s.bytes))))?;
        let s = self.segs[i].take().expect("found");
        self.ranges.0.retain(|r| r.0 != i);
        self.made -= s.bytes as u64;
        Some(s.bytes as u64)
    }
}

/// The store: blocks by name within the tier's limit, and sequences' images, all within one limit.
pub struct HostPages {
    /// The whole store's bytes, and the share of them blocks by name may hold (the tier's: `--kv-host-memory`).
    whole: u64,
    limit: u64,
    held: u64,
    /// The bytes kept free for blocks that are on their way from another engine (`reserve`): no block and no image takes them.
    reserved: u64,
    map: HashMap<u128, Entry>,
    /// The blocks held after each name (by their parent's name, held or not: a block may come before its parent, a chain's pages being taken back from its end).
    kids: HashMap<u128, u32>,
    /// The blocks eviction may take (no block after them held, not pinned), in its order: a full store lets one go for each it takes in, and a look through
    /// all of them each time was a millisecond of the step's thread at 18,000 blocks.
    leaves: BTreeSet<Order>,
    clock: u64,
    removed: Vec<u128>,
    images: Images,
    talks: Talks,
    pub stats: HostStats,
}

impl HostPages {
    /// A store of blocks by name within `limit` bytes, and no room for images.
    pub fn new(limit: u64) -> HostPages {
        HostPages {
            whole: limit,
            limit,
            held: 0,
            reserved: 0,
            map: HashMap::new(),
            kids: HashMap::new(),
            leaves: BTreeSet::new(),
            clock: 0,
            removed: Vec::new(),
            images: Images::default(),
            talks: Talks::default(),
            stats: HostStats::default(),
        }
    }

    /// The store with `room` bytes more for sequences' images (the plan's: `plan::swap_area`), in segments of `segment` bytes that `make` makes as they are
    /// wanted. An image may take more than `room` where blocks by name give theirs up.
    pub fn with_images(mut self, room: u64, segment: usize, make: Maker) -> HostPages {
        self.whole += room;
        self.images.room = room;
        self.images.segment = segment.max(ALIGN);
        self.images.make = Some(make);
        self
    }

    /// The store's blocks by name alone, its memory for images given back: what outlives a step that is let go (#451: a server that sleeps with its weights
    /// off the GPU), for the store of the step made in its place (`take_in`).
    pub fn named_only(mut self) -> HostPages {
        self.whole -= self.images.room;
        self.images = Images::default();
        self
    }

    /// The names of the blocks held.
    pub fn names(&self) -> Vec<u128> {
        self.map.keys().copied().collect()
    }

    /// The blocks by name of a store before this one (`named_only`), in place of what this one holds: within this one's limit, the least recently used
    /// evicted past it. A block is found by its name whichever step copied it out, where the steps are of one model at one level (`ModelStep::host_form`).
    pub fn take_in(&mut self, from: HostPages) {
        (self.held, self.map, self.kids, self.leaves, self.clock) = (from.held, from.map, from.kids, from.leaves, from.clock);
        while self.held > self.limit && self.evict_one(None) {}
    }

    /// The share of the store blocks by name may hold set to `limit` (the tier on, or off with 0): blocks past it are evicted.
    pub fn set_named_limit(&mut self, limit: u64) {
        self.whole = self.whole - self.limit + limit;
        self.limit = limit;
        while self.held > self.limit && self.evict_one(None) {}
    }

    /// The bytes blocks by name may hold (the tier's limit).
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// The bytes the whole store may hold: the tier's and the images' room.
    pub fn whole_limit(&self) -> u64 {
        self.whole
    }

    /// The bytes blocks by name hold now (never more than the tier's limit).
    pub fn held(&self) -> u64 {
        self.held
    }

    /// `bytes` of the tier kept free from now on for blocks another engine sends, blocks by name evicted for them, the least recently used first. Err, why there is
    /// no such room; nothing is kept then.
    pub fn reserve(&mut self, bytes: u64) -> Result<(), String> {
        let past = |s: &Self| s.held + s.reserved + bytes > s.limit || s.held + s.reserved + s.images.made + bytes > s.whole;
        // (told before a block goes for room that cannot be made)
        if self.reserved + bytes > self.limit {
            return Err(format!("{bytes} bytes, where the host tier holds {} and {} are kept for others", self.limit, self.reserved));
        }
        while past(self) {
            if self.held + self.reserved + bytes <= self.limit && self.images.give_back_one().is_some() {
                continue;
            }
            if !self.evict_one(None) {
                return Err(format!("{bytes} bytes, where the host tier's blocks that cannot go hold {}", self.held));
            }
        }
        self.reserved += bytes;
        Ok(())
    }

    /// `bytes` that `reserve` kept given back.
    pub fn unreserve(&mut self, bytes: u64) {
        self.reserved -= bytes;
    }

    /// The bytes kept free for blocks on their way.
    pub fn reserved(&self) -> u64 {
        self.reserved
    }

    /// The images held now, and the bytes of memory the store holds for them (its segments, whether images fill them or not).
    pub fn images(&self) -> usize {
        self.images.held.len()
    }

    pub fn image_bytes(&self) -> u64 {
        self.images.made
    }

    /// Whether the store can hold images (a step that swaps gave it memory to: `with_images`).
    pub fn holds_images(&self) -> bool {
        self.images.make.is_some()
    }

    /// Room for an image of `bytes` bytes (rounded up to ALIGN): a free range of the store's memory, else a new segment where the limit leaves room for it, with
    /// blocks by name evicted for it where the limit does not. None: no room can be made (or the computer gave no memory), and nothing changed but the blocks
    /// evicted. The image is kept, whatever room is wanted later, until `let_go`.
    pub fn hold(&mut self, bytes: usize) -> Option<Hold> {
        let len = bytes.max(1).div_ceil(ALIGN) * ALIGN;
        let at = match self.images.ranges.take(len) {
            Some(at) => at,
            None => {
                self.images.make.as_ref()?;
                while self.held + self.reserved + self.images.made + len as u64 > self.whole {
                    if !self.evict_one(None) {
                        return None;
                    }
                }
                let size = (self.images.segment.max(len) as u64).min(self.whole - self.held - self.reserved - self.images.made) as usize;
                let seg = (self.images.make.as_mut().expect("checked"))(size)?;
                let size = seg.bytes;
                let i = match self.images.segs.iter().position(Option::is_none) {
                    Some(i) => i,
                    None => {
                        self.images.segs.push(None);
                        self.images.segs.len() - 1
                    }
                };
                self.images.segs[i] = Some(seg);
                self.images.made += size as u64;
                self.images.ranges.give(i, 0, size);
                self.images.ranges.take(len)?
            }
        };
        self.images.next += 1;
        let id = self.images.next;
        self.images.held.insert(id, (at.0, at.1, len));
        let ptr = self.images.segs[at.0].as_ref().expect("a segment held").ptr as u64 + at.1 as u64;
        Some(Hold { id, ptr, bytes: len })
    }

    /// The bytes of image `id`, for a step that copies with the host's own hands (a test's; the GPU's copies write through `Hold::ptr`). None where it is not held.
    pub fn image(&mut self, id: u64) -> Option<&mut [u8]> {
        let &(seg, off, len) = self.images.held.get(&id)?;
        let s = self.images.segs[seg].as_ref()?;
        assert!(off + len <= s.bytes);
        // SAFETY: the range is in the segment (taken from its free ranges), which lives while the store holds it; no other image covers these bytes, and the
        // borrow of the store keeps the image from being let go while the slice lives.
        Some(unsafe { std::slice::from_raw_parts_mut(s.ptr.add(off), len) })
    }

    /// The image `id` let go: its range is the store's again. (Its copies must be done: the bytes are given to the next image.)
    pub fn let_go(&mut self, id: u64) {
        if let Some((seg, off, len)) = self.images.held.remove(&id) {
            self.images.ranges.give(seg, off, len);
        }
    }

    pub fn blocks(&self) -> usize {
        self.map.len()
    }

    pub fn contains(&self, key: u128) -> bool {
        self.map.contains_key(&key)
    }

    /// Block `key` as it is held, where it is: looked at, not touched nor counted (a step reads which groups and states it has before the copy back is priced).
    pub fn peek(&self, key: u128) -> Option<&HostBlock> {
        self.map.get(&key).map(|e| &*e.block)
    }

    /// The next round: what is put or taken from now on is newer than what was before (the age eviction weighs).
    pub fn tick(&mut self) {
        self.clock += 1;
    }

    /// Whether block `key` is held without the states `block` brings: a recurrent model's block whose states were gone when it was first copied.
    pub fn lacks_states(&self, key: u128, block: &HostBlock) -> bool {
        block.states.is_some() && self.map.get(&key).is_some_and(|e| e.block.states.is_none())
    }

    /// Block `key` (after `parent`; None: its sequence's first) kept, of `part`: true where it is stored now, false where it was held already (it is touched).
    /// Err, why it is refused: bigger than the store, or the room is held by blocks that cannot go (pinned, or with blocks after them that cannot).
    pub fn put(&mut self, key: u128, parent: Option<u128>, part: Part, block: HostBlock) -> Result<bool, String> {
        self.put_at(key, parent, part, block, None)
    }

    /// `put`, of the block at `depth` blocks into a conversation used last at `used` (`clock` then): a block leaves the GPU some time after its request, and others were let in since. It has no
    /// place where it would be the next to go itself: the room is held by conversations used after its own, or by the blocks before it.
    pub fn put_used(&mut self, key: u128, parent: Option<u128>, part: Part, block: HostBlock, used: u64, depth: u32) -> Result<bool, String> {
        self.put_at(key, parent, part, block, Some((used, depth)))
    }

    fn put_at(&mut self, key: u128, parent: Option<u128>, part: Part, block: HostBlock, at: Option<(u64, u32)>) -> Result<bool, String> {
        let used = at.map_or(self.clock, |x| x.0);
        // (taken out for the one that has them; told as gone where that one finds no room)
        let whole = self.lacks_states(key, &block);
        if whole {
            self.remove(key);
        }
        if self.contains(key) {
            self.used(&[key], used);
            return Ok(false);
        }
        let size = block.size();
        if size > self.limit {
            self.stats.refused += 1;
            return Err(format!("a block of {size} bytes, where the host tier holds {}", self.limit));
        }
        // (within the tier's share, and with the images' memory within the whole: a segment no image holds goes back to the computer first)
        while self.held + self.reserved + size > self.limit || self.held + self.reserved + self.images.made + size > self.whole {
            if self.held + self.reserved + size <= self.limit && self.images.give_back_one().is_some() {
                continue;
            }
            let own: Option<Order> =
                at.filter(|_| !self.kids.contains_key(&key)).map(|(used, depth)| (used, part == Part::Prompt, std::cmp::Reverse(depth), key));
            if own.is_some_and(|own| self.leaves.first().is_some_and(|next| own < *next)) {
                self.stats.refused += 1;
                return Err("the host tier's room is held by blocks that go after this one".into());
            }
            if !self.evict_one(Some(key)) {
                self.stats.refused += 1;
                return Err(match self.held + self.reserved + size <= self.limit {
                    true => format!("the host store's {} bytes for sequences sent back for room are held by them", self.images.made),
                    false => format!("the host tier's {} bytes are held by blocks that cannot go", self.held),
                });
            }
        }
        let depth = at.map_or_else(|| parent.and_then(|p| self.map.get(&p)).map_or(0, |p| p.depth + 1), |x| x.1);
        if let Some(p) = parent {
            *self.kids.entry(p).or_insert(0) += 1;
            self.change(p, |_| ());
        }
        self.held += size;
        self.map.insert(key, Entry { block: Arc::new(block), parent, part, depth, used, pinned: false, read: false });
        self.talks.came(key);
        self.change(key, |_| ());
        if whole {
            self.removed.retain(|&k| k != key);
        }
        self.stats.stored += 1;
        self.stats.stored_bytes += size;
        Ok(true)
    }

    /// Block `key` used now, where it is held (a block the GPU let go again that the store holds already).
    pub fn touch(&mut self, key: u128) {
        let clock = self.clock;
        self.change(key, |e| e.used = clock);
    }

    /// The conversation whose blocks are named `keys` was used at `used`, wherever a request found them: those held are no older than that, so that eviction does not take a conversation that is
    /// gone on with on the GPU for one nobody goes on with.
    pub fn used(&mut self, keys: &[u128], used: u64) {
        for &k in keys {
            if self.map.get(&k).is_some_and(|e| e.used < used) {
                self.change(k, |e| e.used = used);
            }
        }
    }

    /// The use that is now (`tick`).
    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// Block `key`, where it is held, changed by `f`, with its place among the blocks eviction may take (`leaves`) what it is after that.
    fn change(&mut self, key: u128, f: impl FnOnce(&mut Entry)) {
        let Some(e) = self.map.get_mut(&key) else { return };
        self.leaves.remove(&e.order(key));
        f(e);
        if !e.pinned && !self.kids.contains_key(&key) {
            self.leaves.insert(e.order(key));
        }
    }

    /// Blocks `take` gave out that were not loaded after all, taken off the count of those returned.
    pub fn unreturned(&mut self, n: usize) {
        self.stats.returned = self.stats.returned.saturating_sub(n as u64);
    }

    /// A request was let in whose prompt's full blocks are named `keys`, and goes on from the first `held` of them; a prompt is gone on from at every `every` blocks. Whether what it adds is worth
    /// a place here. It is not where its conversation is not found and was asked for last before every conversation the store holds the end of: where conversations take turns each such one would push
    /// out the one that comes back next, and none would be found, however many the store has room for. Those it holds stay, and are found.
    /// One in `TRY` has a place all the same: a conversation that comes back after a long break to a store full of those nobody asks for any more.
    pub fn let_in(&mut self, keys: &[u128], held: usize, every: usize) -> bool {
        let oldest = self.talks.oldest().filter(|_| self.stats.evicted > 0);
        let last = self.talks.asked_for(keys, |k| self.map.contains_key(&k));
        // (a new conversation; or nothing was let go for room yet, and there is no choice to make)
        let (Some((depth, at)), Some(oldest)) = (last, oldest) else { return true };
        if at > oldest || held + every.max(1) > depth {
            return true;
        }
        let due = self.talks.asks >= self.talks.tried + TRY;
        if due {
            self.talks.tried = self.talks.asks;
        }
        due
    }

    /// How many of `keys` the store holds one after another from the first.
    pub fn run(&self, keys: &[u128]) -> usize {
        keys.iter().take_while(|k| self.map.contains_key(k)).count()
    }

    /// The place to go on from of `keys` (a prompt's names after those the GPU holds): the run the store holds where any block will do, or, where the model needs its
    /// states there (`states`), the end of the deepest block of the run that was stored with them. In blocks; 0: none. (A prompt's names lead to one chain: the
    /// longest run is the one that matches most of the prompt and is all kept.)
    pub fn resume(&self, keys: &[u128], states: bool) -> usize {
        let run = self.run(keys);
        if !states {
            return run;
        }
        (1..=run).rev().find(|&j| self.map[&keys[j - 1]].block.states.is_some()).unwrap_or(0)
    }

    /// The blocks of `keys` (each held: `run` says how many) given out to be loaded, touched as used now and counted as returned. Each is the store's own block,
    /// shared, not a copy of its bytes (a copy of a conversation's blocks was a second pass over them before the one that loads them); one the store lets go
    /// while it is being loaded lives until the load drops it.
    pub fn take(&mut self, keys: &[u128]) -> Vec<Arc<HostBlock>> {
        let out: Vec<Arc<HostBlock>> = keys
            .iter()
            .filter_map(|&k| {
                self.touch(k);
                let e = self.map.get_mut(&k)?;
                e.read = true;
                Some(e.block.clone())
            })
            .collect();
        self.stats.returned += out.len() as u64;
        out
    }

    /// Block `key` kept whatever room is wanted (`on`), or let go to eviction again: what a sequence waits on while it is off the GPU.
    pub fn pin(&mut self, key: u128, on: bool) {
        self.change(key, |e| e.pinned = on);
    }

    /// Block `key` taken out of the store, where it is held.
    pub fn remove(&mut self, key: u128) -> Option<Arc<HostBlock>> {
        let e = self.map.remove(&key)?;
        self.leaves.remove(&e.order(key));
        self.held -= e.block.size();
        if let Some(p) = e.parent {
            if let Some(n) = self.kids.get_mut(&p) {
                *n -= 1;
                if *n == 0 {
                    self.kids.remove(&p);
                    self.change(p, |_| ());
                }
            }
        }
        self.removed.push(key);
        self.talks.went(key);
        Some(e.block)
    }

    /// The names of the blocks taken out since the last call (for the cache's events, `medium` "cpu").
    pub fn take_removed(&mut self) -> Vec<u128> {
        std::mem::take(&mut self.removed)
    }

    /// The block eviction takes next, not `keep`: a leaf (no block after it held) that is not pinned; the least recently used, then a reply's before a prompt's, then
    /// the deepest. False where there is none.
    fn evict_one(&mut self, keep: Option<u128>) -> bool {
        let victim = self.leaves.iter().map(|o| o.3).find(|&k| Some(k) != keep);
        match victim {
            Some(k) => {
                self.stats.unread += self.map.get(&k).is_some_and(|e| !e.read) as u64;
                self.remove(k);
                self.stats.evicted += 1;
                true
            }
            None => false,
        }
    }
}

/// `--kv-host-memory GIB` of `a`: the bytes asked for the host tier (0: off), None where it is not given; a value that is no number of GiB is refused.
pub fn asked(a: &crate::args::Args) -> crate::ui::Done<Option<u64>> {
    let Some(v) = a.flag("kv-host-memory") else { return Ok(None) };
    match v.trim().parse::<f64>() {
        Ok(g) if g.is_finite() && g >= 0.0 => Ok(Some((g * (1u64 << 30) as f64) as u64)),
        _ => Err(crate::ui::Refusal::new(
            format!("--kv-host-memory {v}: not a number of GiB"),
            "Give the computer's memory the host tier of KV pages may hold, in GiB: --kv-host-memory 8 (0: off)",
        )),
    }
}

/// The share of a recompute's time a copy back may take and still be taken: a copy priced at more is declined. The prices are of rates measured on other
/// copies and passes, and a copy back that turns out no faster than the tokens it saved has made its turn slower than the tier being off would have.
pub const MARGIN: f64 = 0.8;

/// The rates a copy back is priced at, measured on this run's own copies (the description executor measures a block's as the tier is turned on, before any
/// request: src/dynamic/kvhost.rs): the bytes copied to the host and back so far and the seconds they took, each over its last copies (`count` halves both
/// once they pass `WINDOW` seconds, so that the first copies of a start, into memory the system had yet to give, do not weigh on the price for as long as
/// the server runs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rates {
    pub out: (f64, f64),
    pub back: (f64, f64),
}

/// A step's own copies to the host and back (`sched::ModelStep::host_copies`): the blocks whose copy to the host is still owed or on its way, the blocks a step
/// waited for the copy of before it could write them (the rest were copied beside the steps), those that left without a copy, and the rates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Copies {
    pub owed: usize,
    pub waited: u64,
    pub uncopied: u64,
    pub rates: Rates,
}

/// The seconds of copies a rate is taken over (`Rates`).
const WINDOW: f64 = 2.0;

impl Rates {
    fn count(sum: &mut (f64, f64), bytes: usize, secs: f64) {
        if bytes == 0 || secs <= 0.0 {
            return;
        }
        *sum = (sum.0 + bytes as f64, sum.1 + secs);
        if sum.1 > WINDOW {
            *sum = (sum.0 / 2.0, sum.1 / 2.0);
        }
    }

    /// `bytes` copied to the host in `secs`.
    pub fn out(&mut self, bytes: usize, secs: f64) {
        Rates::count(&mut self.out, bytes, secs);
    }

    /// `bytes` copied back from the host in `secs`.
    pub fn back(&mut self, bytes: usize, secs: f64) {
        Rates::count(&mut self.back, bytes, secs);
    }

    /// Bytes a second to the host, None before any copy.
    pub fn out_rate(&self) -> Option<f64> {
        (self.out.1 > 0.0).then(|| self.out.0 / self.out.1)
    }

    /// Bytes a second back from the host: measured on the copies back so far; before the first, the rate the copies to the host have gone at (a block is on the
    /// host only after one, through the same memory and the same link). None before any copy either way.
    pub fn back_rate(&self) -> Option<f64> {
        if self.back.1 > 0.0 {
            Some(self.back.0 / self.back.1)
        } else {
            self.out_rate()
        }
    }

    /// Of two readings of the same copies the one to go by: each way's faster. What makes a reading slower than the link is what else the GPU and the bus did meanwhile, and a rate that is too
    /// low is not found out by itself, since the copies it prices out are not made; one that is too high is: the copies are made, and measured.
    pub fn faster(self, other: Rates) -> Rates {
        let way = |a: (f64, f64), b: (f64, f64)| if b.1 > 0.0 && (a.1 <= 0.0 || b.0 * a.1 > a.0 * b.1) { b } else { a };
        Rates { out: way(self.out, other.out), back: way(self.back, other.back) }
    }

    /// Whether both ways were measured and neither is far under what the GPU's `bus` carries, bytes a second (`FAR_UNDER`; None: nobody says, and `BUS_UNSAID` is taken).
    pub fn believed(&self, bus: Option<f64>) -> bool {
        let least = bus.unwrap_or(BUS_UNSAID) / FAR_UNDER;
        [self.out, self.back].iter().all(|&(bytes, secs)| secs > 0.0 && bytes >= least * secs)
    }

    /// The seconds a copy back of `back` bytes takes, with the copy to the host of the `out` bytes its blocks take the place of, which comes first: None
    /// before any copy was measured.
    pub fn secs(&self, back: usize, out: usize) -> Option<f64> {
        let b = back as f64 / self.back_rate()?.max(1.0);
        Some(if out == 0 { b } else { b + out as f64 / self.out_rate().or(self.back_rate())?.max(1.0) })
    }
}

/// `5.4 GB/s`, `7.0 MB/s`, `7.0 kB/s`.
pub fn rate_text(bytes_per_s: f64) -> String {
    match bytes_per_s {
        r if r >= 1e9 => format!("{:.1} GB/s", r / 1e9),
        r if r >= 1e5 => format!("{:.1} MB/s", r / 1e6),
        r => format!("{:.1} kB/s", r / 1e3),
    }
}

/// How far under the bus a reading of the copies' rates is asked again before it is used: under a thirty-second of it. Chosen: whole copies on the GPUs measured went at a twentieth of the bus and
/// more, those of small blocks down to a twenty-eighth, and a reading taken while another program held the GPU or the bus at a thousandth and less. A reading asked again for nothing costs a start a
/// fraction of a second.
pub const FAR_UNDER: f64 = 32.0;

/// The bus taken for a GPU whose link the system does not say: eight lanes of the third generation, the least a card of the kind this engine runs on is made with.
pub const BUS_UNSAID: f64 = 8.0 * 0.985e9;

/// When the rates are measured again because copies back are declined for their price (`Sched::price_again`): the copies declined that were counted when they were measured last, when that was,
/// and how long after it the next is made. A rate that prices every copy out is never measured by a copy again, so without this one poor reading, at a start beside another program's work, would
/// turn the tier off for as long as the server runs.
#[derive(Clone, Copy, Debug)]
pub struct Again {
    declined: u64,
    at: std::time::Instant,
    pub wait: std::time::Duration,
}

impl Again {
    /// The first wait and the longest: chosen, a block copied there and back each is nothing beside the steps between them. A wait doubles each time the rates turn out as they were.
    pub const FIRST: std::time::Duration = std::time::Duration::from_secs(5);
    pub const LONGEST: std::time::Duration = std::time::Duration::from_secs(600);

    pub fn new(now: std::time::Instant) -> Again {
        Again { declined: 0, at: now, wait: Again::FIRST }
    }

    /// Whether the rates are to be measured now, with `declined` copies declined in all: where one was since the last time, once the wait is over at the first round where no prompt waits or is read
    /// (`quiet`), and at any round once twice the wait is.
    pub fn due(&self, declined: u64, quiet: bool, now: std::time::Instant) -> bool {
        let since = now.saturating_duration_since(self.at);
        declined > self.declined && since >= if quiet { self.wait } else { 2 * self.wait }
    }

    /// They were measured: a copy back goes at `is` bytes a second where it was priced at `was`.
    pub fn measured(&mut self, declined: u64, now: std::time::Instant, was: f64, is: f64) {
        let better = is > 2.0 * was;
        (self.declined, self.at) = (declined, now);
        self.wait = if better { Again::FIRST } else { (2 * self.wait).min(Again::LONGEST) };
    }
}

/// Whether a copy back from the host priced at `copy` seconds (`Rates::secs`; None: no copy was measured yet, which no block on the host of a served model
/// leaves so) is taken rather than its `tokens` tokens run again, at the rate this run's prompt passes have gone at (`pass_tokens` in `pass_ns`): where it takes
/// less than `MARGIN` of the recompute. With no prompt pass or no copy measured there is nothing to weigh, and the copy is taken.
/// (a development build's GLYD_ENGINE_KV_HOST_BACK=1: every copy is taken, so that a check of the blocks that come back has some on a GPU that would sooner run the tokens again)
pub fn pays(copy: Option<f64>, tokens: usize, pass_tokens: u64, pass_ns: u64) -> bool {
    if crate::tune!("GLYD_ENGINE_KV_HOST_BACK").is_some_and(|v| v != "0") {
        return true;
    }
    let Some(copy) = copy else { return true };
    if pass_tokens == 0 {
        return true;
    }
    let again = tokens as f64 * pass_ns as f64 / pass_tokens as f64 * 1e-9;
    copy < MARGIN * again
}

/// The host tier's figures as the scheduler's rounds leave them (one scheduler a context), for /stats and /metrics: the limit (0: off), the bytes and blocks
/// held, and the blocks stored, returned and evicted since the start; the copies back declined for their price, the blocks whose copy to the host is still owed,
/// those a step waited for the copy of and those that left without one, and the rates the copies have gone at (bytes a second, 0 before any); with why the tier
/// is off where a model's engine cannot copy its blocks to the host.
pub struct Gauges {
    pub limit: AtomicU64,
    pub held: AtomicU64,
    /// The bytes kept free for blocks on their way from another engine (`HostPages::reserve`), told in /stats' `handover`.
    pub reserved: AtomicU64,
    pub blocks: AtomicU64,
    pub stored: AtomicU64,
    pub returned: AtomicU64,
    pub evicted: AtomicU64,
    pub refused: AtomicU64,
    pub declined: AtomicU64,
    pub stored_bytes: AtomicU64,
    pub unread: AtomicU64,
    pub owed: AtomicU64,
    pub waited: AtomicU64,
    pub uncopied: AtomicU64,
    pub out_rate: AtomicU64,
    pub back_rate: AtomicU64,
    /// The times the rates were measured again because copies back were declined (`Again`).
    pub measured_again: AtomicU64,
    /// The sequences sent back for room whose images the store holds, and the bytes of memory it holds for them.
    pub images: AtomicU64,
    pub image_bytes: AtomicU64,
    pub off: std::sync::OnceLock<String>,
}

impl Default for Gauges {
    fn default() -> Gauges {
        Gauges::new()
    }
}

impl Gauges {
    pub const fn new() -> Gauges {
        Gauges {
            limit: AtomicU64::new(0),
            held: AtomicU64::new(0),
            reserved: AtomicU64::new(0),
            blocks: AtomicU64::new(0),
            stored: AtomicU64::new(0),
            returned: AtomicU64::new(0),
            evicted: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            declined: AtomicU64::new(0),
            stored_bytes: AtomicU64::new(0),
            unread: AtomicU64::new(0),
            owed: AtomicU64::new(0),
            waited: AtomicU64::new(0),
            uncopied: AtomicU64::new(0),
            out_rate: AtomicU64::new(0),
            back_rate: AtomicU64::new(0),
            measured_again: AtomicU64::new(0),
            images: AtomicU64::new(0),
            image_bytes: AtomicU64::new(0),
            off: std::sync::OnceLock::new(),
        }
    }

    /// The store's figures now.
    pub fn set(&self, h: &HostPages) {
        self.limit.store(h.limit(), Relaxed);
        self.held.store(h.held(), Relaxed);
        self.blocks.store(h.blocks() as u64, Relaxed);
        self.stored.store(h.stats.stored, Relaxed);
        self.returned.store(h.stats.returned, Relaxed);
        self.evicted.store(h.stats.evicted, Relaxed);
        self.refused.store(h.stats.refused, Relaxed);
        self.declined.store(h.stats.declined, Relaxed);
        self.stored_bytes.store(h.stats.stored_bytes, Relaxed);
        self.unread.store(h.stats.unread, Relaxed);
        self.images.store(h.images() as u64, Relaxed);
        self.image_bytes.store(h.image_bytes(), Relaxed);
    }

    /// The copies' side of the figures.
    pub fn set_copies(&self, c: &Copies) {
        self.owed.store(c.owed as u64, Relaxed);
        self.waited.store(c.waited, Relaxed);
        self.uncopied.store(c.uncopied, Relaxed);
        self.out_rate.store(c.rates.out_rate().unwrap_or(0.0) as u64, Relaxed);
        self.back_rate.store(if c.rates.back.1 > 0.0 { c.rates.back.0 / c.rates.back.1 } else { 0.0 } as u64, Relaxed);
    }

    /// The start's line where the tier is on: what it may hold, and the rate its copies back were found to go at, which says whether they will pay.
    pub fn line(&self) -> String {
        let (limit, back) = (self.limit.load(Relaxed) as f64 / (1u64 << 30) as f64, self.back_rate.load(Relaxed) as f64);
        let rate = if back > 0.0 { format!(", and copied back at {} where that is faster than reading them again", rate_text(back)) } else { String::new() };
        format!("Conversations that leave the GPU are kept in the computer's memory, up to {limit:.1} GiB of it{rate}.")
    }

    /// /v1/glyd/info's `kv_host`: whether the tier is on, or why not where it was asked for, its size, the rates its copies go at (null before any), the copies back declined for their price and
    /// how often the rates were measured again for them. `tell`: whether callers are told what was found in the cache (`Context::tell_cached`): a rate moves, and a copy is declined, only where a prompt
    /// was found here, so without it they are null.
    pub fn info(&self, tell: bool) -> serde_json::Value {
        let limit = self.limit.load(Relaxed);
        let rate = |r: &AtomicU64| Some(r.load(Relaxed)).filter(|r| tell && *r > 0);
        let count = |c: &AtomicU64| tell.then(|| c.load(Relaxed));
        serde_json::json!({
            "state": if limit > 0 && self.off.get().is_none() { "on" } else { "off" },
            "why": self.off.get(),
            "limit_bytes": limit,
            "out_bytes_per_s": rate(&self.out_rate),
            "back_bytes_per_s": rate(&self.back_rate),
            "declined": count(&self.declined),
            "measured_again": count(&self.measured_again),
        })
    }

    /// /stats' `kv_host` field (with its leading comma), where the tier is on or says why it is off; nothing where it was not asked for. `tell`, as `info` has
    /// it: null without it, the counts of what was found here (`returned`, `unread`, which is the rest of `evicted`, `declined` and `measured_again`) and the rates.
    pub fn stats_field(&self, tell: bool) -> String {
        let told = |c: &AtomicU64| if tell { c.load(Relaxed).to_string() } else { "null".into() };
        let limit = self.limit.load(Relaxed);
        if let Some(why) = self.off.get() {
            return format!(",\"kv_host\":{{\"state\":\"off\",\"why\":{}}}", serde_json::Value::from(why.as_str()));
        }
        if limit == 0 {
            return String::new();
        }
        format!(
            ",\"kv_host\":{{\"state\":\"on\",\"limit_bytes\":{limit},\"held_bytes\":{},\"blocks\":{},\"stored\":{},\"returned\":{},\"evicted\":{},\"refused\":{},\"declined\":{},\"stored_bytes\":{},\"unread\":{},\"owed\":{},\"waited\":{},\"uncopied\":{},\"out_bytes_per_s\":{},\"back_bytes_per_s\":{},\"measured_again\":{},\"images\":{},\"image_bytes\":{}}}",
            self.held.load(Relaxed),
            self.blocks.load(Relaxed),
            self.stored.load(Relaxed),
            told(&self.returned),
            self.evicted.load(Relaxed),
            self.refused.load(Relaxed),
            told(&self.declined),
            self.stored_bytes.load(Relaxed),
            told(&self.unread),
            self.owed.load(Relaxed),
            self.waited.load(Relaxed),
            self.uncopied.load(Relaxed),
            told(&self.out_rate),
            told(&self.back_rate),
            told(&self.measured_again),
            self.images.load(Relaxed),
            self.image_bytes.load(Relaxed)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// The rates are measured again only where a copy was declined since the last time: after the wait where the server is quiet, after twice the wait whatever it does. The wait doubles while the
    /// rate turns out no better, up to the longest, and is the first one again once it is.
    #[test]
    fn declined_copies_have_the_rates_measured_again() {
        let t = Instant::now();
        let mut a = Again::new(t);
        let (first, later) = (Again::FIRST, |d: Duration| t + d);
        assert!(!a.due(0, true, later(100 * first)), "none declined");
        assert!(!a.due(1, true, later(first / 2)) && a.due(1, true, later(first)));
        assert!(!a.due(1, false, later(first)) && a.due(1, false, later(2 * first)));
        a.measured(1, later(first), 7e6, 8e6);
        assert_eq!(a.wait, 2 * first);
        assert!(!a.due(1, true, later(100 * first)), "none since");
        assert!(!a.due(2, true, later(2 * first)) && a.due(2, true, later(3 * first)));
        for _ in 0..20 {
            a.measured(2, later(first), 7e6, 7e6);
        }
        assert_eq!(a.wait, Again::LONGEST);
        a.measured(3, later(first), 7e6, 5e9);
        assert_eq!(a.wait, first);
    }

    /// Of several readings each way's fastest is gone by, and one far under the bus is not believed; a bus nobody names is taken for the least a card is made with.
    #[test]
    fn a_reading_far_under_the_bus_is_not_believed() {
        let of = |out: f64, back: f64| Rates { out: (out * 0.5, 0.5), back: (back * 0.25, 0.25) };
        let both = of(7e6, 5e9).faster(of(3e9, 6e6));
        assert_eq!((both.out_rate(), both.back_rate()), (Some(3e9), Some(5e9)));
        assert_eq!(Rates::default().faster(of(1.0, 2.0)), of(1.0, 2.0));
        assert_eq!(of(1.0, 2.0).faster(Rates::default()), of(1.0, 2.0));
        let bus = Some(crate::topology::link_rate((4, 16)));
        assert!(both.believed(bus) && of(1.4e9, 1.4e9).believed(bus) && both.believed(None));
        assert!(!of(3e9, 7e6).believed(bus) && !of(7e6, 3e9).believed(bus) && !of(3e9, 7e6).believed(None) && !Rates::default().believed(bus));
    }

    fn block(n: usize) -> HostBlock {
        HostBlock { form: Form::Bf16, bytes: vec![n as u8; n], states: None }
    }

    /// A chain of `n` blocks after `root`: their names (the scheduler's, `kv::block_names`).
    fn chain(root: u128, from: u32, n: usize) -> Vec<u128> {
        let toks: Vec<u32> = (from..from + (n * crate::kv::PAGE) as u32).collect();
        crate::kv::block_names(root, &toks, &[])
    }

    fn put_chain(h: &mut HostPages, keys: &[u128], parent: Option<u128>, part: Part, size: usize) {
        for (i, &k) in keys.iter().enumerate() {
            h.put(k, if i == 0 { parent } else { Some(keys[i - 1]) }, part, block(size)).unwrap();
        }
    }

    /// The store never holds more than its limit, however many blocks come and in whatever order (a chain's end before its start among them), and refuses a block bigger
    /// than itself; what it gives back is what it was given, bit for bit.
    #[test]
    fn the_store_never_holds_more_than_its_limit() {
        let mut h = HostPages::new(10_000);
        let mut x = 0x9E37_79B9u64;
        for round in 0..200u32 {
            h.tick();
            let keys = chain(crate::kv::block_root(round as u64 % 7), round * 1000, 1 + round as usize % 6);
            // (a chain's last pages come first, as the GPU takes them back)
            for (i, &k) in keys.iter().enumerate().rev() {
                x ^= x << 13;
                x ^= x >> 7;
                let size = 300 + (x % 900) as usize;
                h.put(k, if i == 0 { None } else { Some(keys[i - 1]) }, if i % 2 == 0 { Part::Prompt } else { Part::Reply }, block(size)).unwrap();
                assert!(h.held() <= h.limit(), "{} held of {}", h.held(), h.limit());
            }
        }
        assert!(h.stats.evicted > 0 && h.blocks() > 0);
        assert!(h.put(1, None, Part::Prompt, block(10_001)).is_err() && h.stats.refused == 1);
        let keys = chain(0, 5, 2);
        let mine = HostBlock { form: Form::Lossless12, bytes: (0..=255u8).cycle().take(777).collect(), states: Some(vec![7; 64]) };
        h.put(keys[0], None, Part::Prompt, mine.clone()).unwrap();
        assert_eq!((h.run(&keys), h.take(&keys[..1])), (1, vec![Arc::new(mine)]));
    }

    /// Eviction takes a chain from its end back, the least recently used first: a system prompt several conversations share stays while any of them is held, an old
    /// answer's tail goes before a new one's, and of one round's blocks a reply's goes before a prompt's.
    #[test]
    fn eviction_keeps_shared_prefixes_and_drops_old_tails_first() {
        let root = crate::kv::block_root(0);
        let size = 100;
        let mut h = HostPages::new(8 * size as u64);
        let system = chain(root, 1, 2);
        put_chain(&mut h, &system, None, Part::Prompt, size);
        // two conversations after the system prompt, the first older
        let old = crate::kv::block_names(system[1], &(100..100 + 3 * 16).collect::<Vec<u32>>(), &[]);
        put_chain(&mut h, &old, Some(system[1]), Part::Reply, size);
        h.tick();
        let new = crate::kv::block_names(system[1], &(200..200 + 3 * 16).collect::<Vec<u32>>(), &[]);
        put_chain(&mut h, &new, Some(system[1]), Part::Reply, size);
        assert_eq!(h.blocks(), 8);
        // room for three more: the old conversation goes from its end back, the system prompt and the new one stay
        h.tick();
        let more = chain(crate::kv::block_root(9), 900, 3);
        put_chain(&mut h, &more, None, Part::Prompt, size);
        assert_eq!((h.run(&old), h.run(&system), h.run(&new), h.run(&more)), (0, 2, 3, 3));
        // the new conversation's next turn touches the system prompt and its own blocks: what goes next is the other chain's end
        h.tick();
        let _ = h.take(&system);
        let _ = h.take(&new);
        h.put(77, None, Part::Prompt, block(size)).unwrap();
        assert_eq!((h.run(&more), h.run(&system), h.run(&new)), (2, 2, 3));
        // of one round's leaves, a reply's goes before a prompt's
        let mut r = HostPages::new(2 * size as u64);
        r.put(1, None, Part::Prompt, block(size)).unwrap();
        r.put(2, None, Part::Reply, block(size)).unwrap();
        r.put(3, None, Part::Prompt, block(size)).unwrap();
        assert!(r.contains(1) && !r.contains(2) && r.contains(3));
        // a pinned block stays, and where only pinned blocks hold the room a new one is refused
        let mut p = HostPages::new(size as u64);
        p.put(5, None, Part::Reply, block(size)).unwrap();
        p.pin(5, true);
        assert!(p.put(6, None, Part::Prompt, block(size)).is_err() && p.contains(5));
        p.pin(5, false);
        assert!(p.put(6, None, Part::Prompt, block(size)).unwrap() && !p.contains(5));
        assert_eq!(p.take_removed(), vec![5]);
    }

    /// The conversation used last longest ago goes first, all of it before any of another's: also where its blocks came after the others', and where it is the others whose blocks a request found on
    /// the GPU. A block of a conversation older than all that is held has no place.
    #[test]
    fn the_conversation_used_longest_ago_goes_first_and_whole() {
        let mut h = HostPages::new(1200);
        let talks: Vec<Vec<u128>> = (1..4).map(|t| chain(t, 1, 4)).collect();
        // (asked for in the order 0, 1, 2; their blocks come in the order 2, 0, 1)
        let at: Vec<u64> = (0..3)
            .map(|_| {
                h.tick();
                h.clock()
            })
            .collect();
        let put = |h: &mut HostPages, keys: &[u128], used: u64| {
            (0..keys.len()).filter(|&i| h.put_used(keys[i], i.checked_sub(1).map(|p| keys[p]), Part::Prompt, block(100), used, i as u32) == Ok(true)).count()
        };
        for t in [2, 0, 1] {
            assert_eq!(put(&mut h, &talks[t], at[t]), 4);
        }
        // (the first gone on with on the GPU: the second is the oldest now, and goes for a new one's three, from its end)
        h.tick();
        h.used(&[&talks[0][..], &[91, 92]].concat(), h.clock());
        h.tick();
        let now = h.clock();
        assert_eq!(put(&mut h, &chain(4, 1, 3), now), 3);
        assert_eq!(talks.iter().map(|t| h.run(t)).collect::<Vec<_>>(), [4, 1, 4]);
        // (more of the second's own, used before all the others: they take the place of its last block, and then have none)
        assert_eq!((put(&mut h, &chain(5, 1, 4), at[0]), h.stats.refused), (0, 4));
        assert_eq!(talks.iter().map(|t| h.run(t)).collect::<Vec<_>>(), [4, 1, 4]);
        // (one longer than the store: its first blocks stay, in whatever order they come)
        let long = chain(6, 1, 20);
        for back in [false, true] {
            h.tick();
            let now = h.clock();
            for i in 0..20 {
                let i = if back { 19 - i } else { i };
                let _ = h.put_used(long[i], i.checked_sub(1).map(|p| long[p]), Part::Prompt, block(100), now, i as u32);
            }
            assert_eq!((h.run(&long), h.blocks()), (12, 12), "from its end {back}");
            for &k in &long {
                h.remove(k);
            }
        }
    }

    /// Whatever is put, touched, taken out, given out and pinned, eviction takes the block a look through all of them finds: of those with no block after them
    /// held and not pinned, the least recently used, then a reply's before a prompt's, then the deepest.
    #[test]
    fn eviction_takes_what_a_look_through_every_block_finds() {
        let mut h = HostPages::new(4_000);
        let mut x = 0x9E37_79B9u64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut gone = 0;
        for _ in 0..4_000 {
            let key = 1 + next(120) as u128;
            match next(8) {
                0 => h.tick(),
                1 => h.touch(key),
                2 => drop(h.take(&[key, key / 2])),
                3 => h.pin(key, next(3) == 0),
                4 => drop(h.remove(key)),
                5 => {
                    let want = h
                        .map
                        .iter()
                        .filter(|(k, e)| !e.pinned && !h.kids.contains_key(k))
                        .min_by_key(|(k, e)| (e.used, e.part == Part::Prompt, std::cmp::Reverse(e.depth), **k))
                        .map(|(k, _)| *k);
                    let _ = h.take_removed();
                    assert_eq!(h.evict_one(None), want.is_some());
                    assert_eq!(h.take_removed(), want.into_iter().collect::<Vec<_>>());
                    gone += want.is_some() as usize;
                }
                _ => {
                    let part = if next(2) == 0 { Part::Prompt } else { Part::Reply };
                    let _ = h.put(key, (key > 1).then_some(key / 2), part, block(50 + next(100) as usize));
                }
            }
        }
        assert!(gone > 100 && h.stats.evicted > gone as u64, "{gone} evicted here, {} in all", h.stats.evicted);
    }

    /// A block is found by the names of its scope alone: the same tokens in another scope (another `cache_salt`) find nothing. Where the model needs its states to go on,
    /// only a block stored with them is a place to go on from.
    #[test]
    fn a_block_is_found_in_its_scope_alone_and_where_states_are_needed_at_a_mark() {
        let mut h = HostPages::new(1 << 20);
        let toks: Vec<u32> = (0..64).collect();
        let (mine, theirs) = (crate::kv::block_names(crate::kv::block_root(11), &toks, &[]), crate::kv::block_names(crate::kv::block_root(12), &toks, &[]));
        for (i, &k) in mine.iter().enumerate() {
            let states = (i == 1).then(|| vec![1u8; 8]);
            h.put(k, (i > 0).then(|| mine[i - 1]), Part::Prompt, HostBlock { form: Form::Bf16, bytes: vec![i as u8; 32], states }).unwrap();
        }
        assert_eq!((h.run(&mine), h.run(&theirs), h.run(&crate::kv::block_names(crate::kv::block_root(0), &toks, &[]))), (4, 0, 0));
        assert_eq!((h.resume(&mine, false), h.resume(&mine, true), h.resume(&mine[2..], true)), (4, 2, 0));
    }

    /// A block kept without its states has them from the copy that brings them, in its place and not told as gone; one that has them is left as it is; and where the
    /// states find no room the block is gone and told so.
    /// Conversations asked for in turn, more than the store has room for: one that was away for longer than the one that goes next gets no place (`let_in`), so those held are found at every
    /// turn, where each would push out the next and none would be. Also where the order is not quite the same at every turn. One asked again sooner than that has a place.
    #[test]
    fn a_full_store_keeps_what_it_holds_while_all_are_away_for_longer() {
        let talks: Vec<Vec<u128>> = (0..6).map(|t| chain(100 + t as u128, 0, 4)).collect();
        // (four of six; each a turn: whether it was found, and whether what it added got a place)
        let mut h = HostPages::new(4 * 4 * 10);
        let turn = |h: &mut HostPages, t: usize| {
            let held = h.run(&talks[t]);
            h.tick();
            h.take(&talks[t][..held]);
            let place = h.let_in(&talks[t], held, 0);
            if place {
                put_chain(h, &talks[t], None, Part::Prompt, 10);
            }
            (held == 4, place)
        };
        assert_eq!((0..6).map(|t| turn(&mut h, t)).collect::<Vec<_>>(), [(false, true); 6], "all new, the first two let go for the last two");
        for _ in 0..3 {
            assert_eq!((0..6).map(|t| turn(&mut h, t)).collect::<Vec<_>>(), [[(false, false); 2].as_slice(), &[(true, true); 4]].concat());
        }
        // (not quite the same order at every turn: each two change places)
        assert_eq!([1, 0, 3, 2, 5, 4].map(|t| turn(&mut h, t)), [(false, false), (false, false), (true, true), (true, true), (true, true), (true, true)]);
        assert_eq!(
            [0, 0].map(|t| turn(&mut h, t)),
            [(false, false), (false, true)],
            "asked again sooner than the oldest was: a place, for which that one goes"
        );
        assert_eq!([0, 1, 2, 3, 4, 5].map(|t| h.run(&talks[t])), [4, 0, 4, 0, 4, 4]);
    }

    /// A conversation is known again by the last block but one of its last prompt: a template may end a prompt in tokens the next one has others in the place of.
    #[test]
    fn a_conversation_is_known_again_where_its_prompts_ends_part() {
        let mut t = Talks::default();
        // (the first prompt's six blocks, of which the next one has five, then others)
        let (first, next) = (chain(1, 0, 6), [&chain(1, 0, 6)[..5], &chain(2, 0, 4)[..]].concat());
        assert_eq!(t.asked_for(&first, |_| false), None);
        assert_eq!(t.asked_for(&next, |_| false), Some((5, 1)));
        assert_eq!(t.asked_for(&chain(3, 0, 1), |_| false), None, "a prompt of one block");
        assert_eq!((t.asked_for(&chain(3, 0, 1), |_| false), t.last.len()), (Some((1, 3)), 2), "one entry a conversation");
    }

    #[test]
    fn a_block_kept_without_its_states_has_them_from_a_later_copy() {
        let with = |n: usize| HostBlock { form: Form::Bf16, bytes: vec![7; 40], states: Some(vec![9; n]) };
        let mut h = HostPages::new(100);
        put_chain(&mut h, &[1, 2], None, Part::Prompt, 40);
        assert!(!h.put(2, Some(1), Part::Prompt, block(40)).unwrap() && h.lacks_states(2, &with(20)) && !h.lacks_states(3, &with(20)));
        assert_eq!(h.put(2, Some(1), Part::Prompt, with(20)), Ok(true));
        assert_eq!((h.resume(&[1, 2], true), h.held(), h.take_removed()), (2, 100, vec![]));
        assert_eq!((h.put(2, Some(1), Part::Prompt, with(20)), h.lacks_states(2, &with(20))), (Ok(false), false));
        assert!(h.put(1, None, Part::Prompt, with(70)).is_err());
        assert_eq!((h.contains(1), h.take_removed()), (false, vec![1]));
    }

    /// The ranges of the images' memory: first fit, a range given back joined to its free neighbours in its segment (never across segments), and every byte had again.
    #[test]
    fn the_ranges_are_taken_first_fit_and_joined_when_given_back() {
        let mut r = Ranges::default();
        r.give(0, 0, 1000);
        r.give(1, 0, 500);
        let a = r.take(300).unwrap();
        let b = r.take(300).unwrap();
        let c = r.take(400).unwrap();
        assert_eq!((a, b, c), ((0, 0), (0, 300), (0, 600)));
        assert_eq!(r.take(600), None);
        assert_eq!(r.take(500), Some((1, 0)));
        r.give(0, 300, 300);
        r.give(0, 0, 300);
        assert_eq!(r.0, vec![(0, 0, 600)]);
        r.give(1, 0, 500);
        r.give(0, 600, 400);
        assert_eq!(r.0, vec![(0, 0, 1000), (1, 0, 500)], "joined within a segment, not across");
        assert_eq!(r.take(1000), Some((0, 0)));
        assert_eq!(r.0, vec![(1, 0, 500)]);
    }

    /// A store of `named` bytes for blocks by name and `room` for images, in segments of `segment` bytes of plain memory, counting the segments made.
    fn store(named: u64, room: u64, segment: usize) -> (HostPages, std::rc::Rc<std::cell::Cell<usize>>) {
        let made = std::rc::Rc::new(std::cell::Cell::new(0));
        let m = made.clone();
        let h = HostPages::new(named).with_images(
            room,
            segment,
            Box::new(move |bytes| {
                m.set(m.get() + 1);
                Some(Seg::plain(bytes))
            }),
        );
        (h, made)
    }

    /// #569: one store holds sequences' images beside blocks by name, within one limit. An image takes a range of a segment made as it is wanted (one larger
    /// than a segment has its own), its bytes are its own until it is let go, and a range let go is taken again before a segment is made; where the images' room
    /// is spent, blocks by name give theirs (the least recently used first), never past what they hold; blocks by name stay within the tier's share whatever
    /// the images leave, and a segment no image holds goes back to the computer before a block is evicted for room.
    #[test]
    fn one_store_holds_images_beside_blocks_within_one_limit() {
        let (mut h, made) = store(4 * ALIGN as u64, 8 * ALIGN as u64, 4 * ALIGN);
        assert!(h.holds_images() && h.whole_limit() == 12 * ALIGN as u64 && h.limit() == 4 * ALIGN as u64);
        let a = h.hold(ALIGN + 1).unwrap();
        let b = h.hold(ALIGN).unwrap();
        assert_eq!((a.bytes, b.bytes, made.get(), h.image_bytes(), h.images()), (2 * ALIGN, ALIGN, 1, 4 * ALIGN as u64, 2));
        assert_eq!(b.ptr, a.ptr + 2 * ALIGN as u64, "first fit in one segment");
        // (the bytes are the image's: written, and read back after other images came and went)
        assert_eq!(h.image(a.id).map(|b| (b.as_ptr() as u64, b.len())), Some((a.ptr, a.bytes)));
        h.image(a.id).unwrap().iter_mut().enumerate().for_each(|(i, x)| *x = i as u8);
        h.let_go(b.id);
        let c = h.hold(ALIGN).unwrap();
        assert_eq!((c.ptr, made.get()), (b.ptr, 1), "the range let go is taken again");
        // (an image larger than a segment has one of its own)
        let big = h.hold(6 * ALIGN).unwrap();
        assert_eq!((made.get(), h.image_bytes()), (2, 10 * ALIGN as u64));
        assert!(h.image(a.id).unwrap().iter().enumerate().all(|(i, &x)| x == i as u8) && h.image(b.id).is_none());
        // blocks by name: within their share, and within what the images leave of the whole
        for k in 1..=4u128 {
            h.put(k, None, Part::Prompt, block(ALIGN / 2)).unwrap();
            h.tick();
        }
        assert_eq!((h.blocks(), h.held(), h.held() + h.image_bytes()), (4, 2 * ALIGN as u64, h.whole_limit()));
        assert!(h.put(5, None, Part::Prompt, block(ALIGN / 2)).unwrap() && !h.contains(1), "the whole is spent: the oldest block goes");
        h.let_go(big.id);
        // an image past the images' room: blocks by name give theirs, the oldest first, and no more than it needs
        let (mut h, _) = store(4 * ALIGN as u64, 2 * ALIGN as u64, 2 * ALIGN);
        for k in 1..=4u128 {
            h.put(k, None, Part::Prompt, block(ALIGN)).unwrap();
            h.tick();
        }
        let first = h.hold(2 * ALIGN).unwrap();
        assert_eq!(h.blocks(), 4, "within the images' room: no block goes");
        let second = h.hold(2 * ALIGN).unwrap();
        assert!(!h.contains(1) && !h.contains(2) && h.contains(3) && h.contains(4) && h.held() + h.image_bytes() == h.whole_limit());
        assert_eq!(h.take_removed(), vec![1, 2]);
        // a block where the whole is spent: a segment no image holds goes back to the computer first, and no block is evicted for it
        h.let_go(second.id);
        h.put(9, None, Part::Prompt, block(ALIGN)).unwrap();
        assert!(h.contains(3) && h.contains(4) && h.contains(9) && h.image_bytes() == 2 * ALIGN as u64 && h.images() == 1);
        h.let_go(first.id);
        // where only images hold the room, no more is made, and nothing an image holds is touched
        let (mut s, _) = store(0, 2 * ALIGN as u64, 2 * ALIGN);
        let x = s.hold(2 * ALIGN).unwrap();
        assert!(s.hold(ALIGN).is_none() && s.images() == 1);
        s.let_go(x.id);
        assert!(s.hold(ALIGN).is_some() && s.put(1, None, Part::Prompt, block(1)).is_err(), "no share for blocks by name");
        // a store with no memory for images holds none
        assert!(HostPages::new(1 << 20).hold(1).is_none());
    }

    /// The copy back is taken where it is priced under `MARGIN` of running its tokens again, at the rates this run's copies and passes have gone at; with no
    /// prompt pass or no copy measured, it is taken. The figures of the measured case are an RTX 4080 SUPER's with gemma-4-12B, of the engine as it was
    /// with timers around its copies (benchmarks/gpu/rtx4080s-kv-host-tier-after-fix-2026-12-03, `before-timers-1024.log`): the planner's 25 GB/s of the
    /// link, which the rule took before its first copy, priced a 1,000-token prefix at 14 ms where its copy took 257 ms and its recompute 205 ms.
    #[test]
    fn a_copy_back_is_taken_where_it_costs_less_than_a_recompute() {
        // (4 blocks of 1 MiB in 0.17 ms; 64 tokens at 1,000 a second: 64 ms)
        assert!(pays(Some(0.00017), 64, 1000, 1_000_000_000));
        // (at 10,000,000 tokens a second the tokens take 6.4 us: the copy does not pay)
        assert!(!pays(Some(0.00017), 64, 10_000_000, 1_000_000_000));
        assert!(pays(Some(0.00017), 64, 0, 0) && pays(None, 64, 1000, 1_000_000_000));
        // the margin: a copy as long as the recompute is declined, one just over four fifths of it too, one under that taken
        assert!(!pays(Some(0.064), 64, 1000, 1_000_000_000) && !pays(Some(0.052), 64, 1000, 1_000_000_000) && pays(Some(0.05), 64, 1000, 1_000_000_000));
        // the measured case: 64 blocks of 5,505,076 bytes, 1,024 tokens at 20,146 tokens in 4.039 s (205 ms). At the rates measured, 4.5 GB/s back and
        // 1.9 GB/s out for the blocks whose place it takes, 264 ms: declined. With nothing to copy out first, 78 ms: taken.
        let (bytes, mut r) = (64 * 5_505_076usize, Rates::default());
        assert_eq!((r.secs(bytes, bytes), r.out_rate(), r.back_rate()), (None, None, None));
        r.out(176_160_768, 0.0911);
        // (before any copy back, the copies to the host price it: the first spills of the run)
        let first = r.secs(bytes, 0).unwrap();
        assert!((first - bytes as f64 / (176_160_768.0 / 0.0911)).abs() < 1e-9 && r.back_rate() == r.out_rate());
        r.back(352_324_864, 0.0789);
        let (with, alone) = (r.secs(bytes, bytes).unwrap(), r.secs(bytes, 0).unwrap());
        assert!((0.25..0.28).contains(&with) && (0.07..0.09).contains(&alone), "{with} {alone}");
        assert!(!pays(Some(with), 1024, 20_146, 4_039_117_937) && pays(Some(alone), 1024, 20_146, 4_039_117_937));
        // the planner's constant said 14 ms, and took it
        assert!(pays(Some(bytes as f64 / 25e9), 1024, 20_146, 4_039_117_937));
    }

    /// A rate is of the last copies: once more than a window of seconds is counted, both sums halve, so slow first copies stop weighing; a copy of no bytes or
    /// no time changes nothing.
    #[test]
    fn a_rate_is_of_the_last_copies() {
        let mut r = Rates::default();
        r.out(0, 1.0);
        r.out(100, 0.0);
        assert_eq!(r.out_rate(), None);
        // slow copies first (1 GB/s for 2 s), then fast ones (4 GB/s)
        for _ in 0..20 {
            r.out(100_000_000, 0.1);
        }
        assert!((r.out_rate().unwrap() - 1e9).abs() < 1e3 && r.out.1 <= WINDOW + 0.1);
        for _ in 0..200 {
            r.out(400_000_000, 0.1);
        }
        assert!(r.out_rate().unwrap() > 3.9e9, "{:?}", r.out_rate());
    }
}
