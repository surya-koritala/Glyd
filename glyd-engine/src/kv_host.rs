//! The host tier of KV pages (#569; docs/design/runtime.md section 5): the blocks that leave the GPU kept in the computer's memory by their names (`kv::block_hash`), in
//! the form the GPU held them in, so that a conversation that comes back after its pages left the GPU has them copied back instead of computed again from its tokens.
//!
//! One store (`HostPages`), bounded by bytes, is the one place KV pages are held off the GPU: the scheduler puts a finished conversation's blocks in it as the GPU's
//! pages are taken for others (`sched::Sched::host_tier`) and takes a prompt's run of them back where the copy costs less than its recompute (`pays`). On shared
//! pages the scheduler takes the pages back itself; the description executor, whose pools take its named blocks for others inside it, copies each to the host
//! as it goes and back into its pools for a start that finds it here (src/dynamic/kvhost.rs: `ModelStep::host_spilled`, `host_reach`, `adopt_host`). Preemption by
//! swap (#328), sleep (#451) and the offload tiers of #202 are to keep their pages here too: a block that must not go while a sequence waits on it is pinned (`pin`).
//!
//! Eviction is by bytes: a block is taken out only where no block after it is held (a leaf of the chains the store holds), so a start that several conversations share
//! (a system prompt) stays while any of them is held and is touched with each, and a chain goes from its end back: the tails of old answers go first. Among the
//! leaves, the least recently used goes first; of the same round's, a reply's block before a prompt's, and the deeper before the shallower.
//!
//! A block is found only by its name, which hashes its scope's root (a request's `cache_salt`: `kv::block_root`) with every token before it: a request of another
//! scope never finds it. Where a recurrent model needs its states at the place it goes on from, only a block stored with them is a place to go on from (`resume`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
    block: HostBlock,
    parent: Option<u128>,
    part: Part,
    depth: u32,
    used: u64,
    pinned: bool,
}

/// What the store has done since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostStats {
    /// Blocks put in, blocks copied back out for a prompt, blocks evicted for room, and blocks refused (bigger than the store, or no room that could be made).
    pub stored: u64,
    pub returned: u64,
    pub evicted: u64,
    pub refused: u64,
}

/// The host tier's blocks by name, within `limit` bytes.
pub struct HostPages {
    limit: u64,
    held: u64,
    map: HashMap<u128, Entry>,
    /// The blocks held after each name (by their parent's name, held or not: a block may come before its parent, a chain's pages being taken back from its end).
    kids: HashMap<u128, u32>,
    clock: u64,
    removed: Vec<u128>,
    pub stats: HostStats,
}

impl HostPages {
    pub fn new(limit: u64) -> HostPages {
        HostPages { limit, held: 0, map: HashMap::new(), kids: HashMap::new(), clock: 0, removed: Vec::new(), stats: HostStats::default() }
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// The bytes held now (never more than the limit).
    pub fn held(&self) -> u64 {
        self.held
    }

    pub fn blocks(&self) -> usize {
        self.map.len()
    }

    pub fn contains(&self, key: u128) -> bool {
        self.map.contains_key(&key)
    }

    /// Block `key` as it is held, where it is: looked at, not touched nor counted (a step reads which groups and states it has before the copy back is priced).
    pub fn peek(&self, key: u128) -> Option<&HostBlock> {
        self.map.get(&key).map(|e| &e.block)
    }

    /// The next round: what is put or taken from now on is newer than what was before (the age eviction weighs).
    pub fn tick(&mut self) {
        self.clock += 1;
    }

    /// Block `key` (after `parent`; None: its sequence's first) kept, of `part`: true where it is stored now, false where it was held already (it is touched).
    /// Err, why it is refused: bigger than the store, or the room is held by blocks that cannot go (pinned, or with blocks after them that cannot).
    pub fn put(&mut self, key: u128, parent: Option<u128>, part: Part, block: HostBlock) -> Result<bool, String> {
        if let Some(e) = self.map.get_mut(&key) {
            e.used = self.clock;
            return Ok(false);
        }
        let size = block.size();
        if size > self.limit {
            self.stats.refused += 1;
            return Err(format!("a block of {size} bytes, where the host tier holds {}", self.limit));
        }
        while self.held + size > self.limit {
            if !self.evict_one(Some(key)) {
                self.stats.refused += 1;
                return Err(format!("the host tier's {} bytes are held by blocks that cannot go", self.held));
            }
        }
        let depth = parent.and_then(|p| self.map.get(&p)).map_or(0, |p| p.depth + 1);
        if let Some(p) = parent {
            *self.kids.entry(p).or_insert(0) += 1;
        }
        self.held += size;
        self.map.insert(key, Entry { block, parent, part, depth, used: self.clock, pinned: false });
        self.stats.stored += 1;
        Ok(true)
    }

    /// Block `key` used now, where it is held (a block the GPU let go again that the store holds already).
    pub fn touch(&mut self, key: u128) {
        if let Some(e) = self.map.get_mut(&key) {
            e.used = self.clock;
        }
    }

    /// Blocks `take` gave out that were not loaded after all, taken off the count of those returned.
    pub fn unreturned(&mut self, n: usize) {
        self.stats.returned = self.stats.returned.saturating_sub(n as u64);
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

    /// The blocks of `keys` (each held: `run` says how many) copied out to be loaded, touched as used now and counted as returned.
    pub fn take(&mut self, keys: &[u128]) -> Vec<HostBlock> {
        let clock = self.clock;
        let out: Vec<HostBlock> = keys
            .iter()
            .filter_map(|k| {
                let e = self.map.get_mut(k)?;
                e.used = clock;
                Some(e.block.clone())
            })
            .collect();
        self.stats.returned += out.len() as u64;
        out
    }

    /// Block `key` kept whatever room is wanted (`on`), or let go to eviction again: what a sequence waits on while it is off the GPU.
    pub fn pin(&mut self, key: u128, on: bool) {
        if let Some(e) = self.map.get_mut(&key) {
            e.pinned = on;
        }
    }

    /// Block `key` taken out of the store, where it is held.
    pub fn remove(&mut self, key: u128) -> Option<HostBlock> {
        let e = self.map.remove(&key)?;
        self.held -= e.block.size();
        if let Some(p) = e.parent {
            if let Some(n) = self.kids.get_mut(&p) {
                *n -= 1;
                if *n == 0 {
                    self.kids.remove(&p);
                }
            }
        }
        self.removed.push(key);
        Some(e.block)
    }

    /// The names of the blocks taken out since the last call (for the cache's events, `medium` "cpu").
    pub fn take_removed(&mut self) -> Vec<u128> {
        std::mem::take(&mut self.removed)
    }

    /// The block eviction takes next, not `keep`: a leaf (no block after it held) that is not pinned; the least recently used, then a reply's before a prompt's, then
    /// the deepest. False where there is none.
    fn evict_one(&mut self, keep: Option<u128>) -> bool {
        let victim = self
            .map
            .iter()
            .filter(|(k, e)| !e.pinned && Some(**k) != keep && !self.kids.contains_key(k))
            .min_by_key(|(k, e)| (e.used, e.part == Part::Prompt, std::cmp::Reverse(e.depth), **k))
            .map(|(k, _)| *k);
        match victim {
            Some(k) => {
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

/// Whether copying `blocks` blocks of `bytes` each back from the host at `rate` bytes a second takes less time than running their tokens again at the rate the prompt
/// passes have run at (`pass_tokens` in `pass_ns`; none run yet: the copy is taken), the rule a swap is priced by (`sched::Sched::swap_pays`).
pub fn pays(blocks: usize, bytes: usize, rate: f64, pass_tokens: u64, pass_ns: u64) -> bool {
    if pass_tokens == 0 {
        return true;
    }
    let again = (blocks * crate::kv::PAGE) as f64 * pass_ns as f64 / pass_tokens as f64 * 1e-9;
    (blocks * bytes) as f64 / rate.max(1.0) < again
}

/// The host tier's figures as the scheduler's rounds leave them (one scheduler a context), for /stats and /metrics: the limit (0: off), the bytes and blocks held,
/// and the blocks stored, returned and evicted since the start; with why the tier is off where a model's engine cannot copy its blocks to the host.
pub struct Gauges {
    pub limit: AtomicU64,
    pub held: AtomicU64,
    pub blocks: AtomicU64,
    pub stored: AtomicU64,
    pub returned: AtomicU64,
    pub evicted: AtomicU64,
    pub refused: AtomicU64,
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
            blocks: AtomicU64::new(0),
            stored: AtomicU64::new(0),
            returned: AtomicU64::new(0),
            evicted: AtomicU64::new(0),
            refused: AtomicU64::new(0),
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
    }

    /// /stats' `kv_host` field (with its leading comma), where the tier is on or says why it is off; nothing where it was not asked for.
    pub fn stats_field(&self) -> String {
        let limit = self.limit.load(Relaxed);
        if let Some(why) = self.off.get() {
            return format!(",\"kv_host\":{{\"state\":\"off\",\"why\":{}}}", serde_json::Value::from(why.as_str()));
        }
        if limit == 0 {
            return String::new();
        }
        format!(
            ",\"kv_host\":{{\"state\":\"on\",\"limit_bytes\":{limit},\"held_bytes\":{},\"blocks\":{},\"stored\":{},\"returned\":{},\"evicted\":{},\"refused\":{}}}",
            self.held.load(Relaxed),
            self.blocks.load(Relaxed),
            self.stored.load(Relaxed),
            self.returned.load(Relaxed),
            self.evicted.load(Relaxed),
            self.refused.load(Relaxed)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(n: usize) -> HostBlock {
        HostBlock { form: Form::Bf16, bytes: vec![n as u8; n], states: None }
    }

    /// A chain of `n` blocks after `root`: their names (the scheduler's, `kv::block_names`).
    fn chain(root: u128, from: u32, n: usize) -> Vec<u128> {
        let toks: Vec<u32> = (from..from + (n * crate::kv::PAGE) as u32).collect();
        crate::kv::block_names(root, &toks)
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
        assert_eq!((h.run(&keys), h.take(&keys[..1])), (1, vec![mine]));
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
        let old = crate::kv::block_names(system[1], &(100..100 + 3 * 16).collect::<Vec<u32>>());
        put_chain(&mut h, &old, Some(system[1]), Part::Reply, size);
        h.tick();
        let new = crate::kv::block_names(system[1], &(200..200 + 3 * 16).collect::<Vec<u32>>());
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

    /// A block is found by the names of its scope alone: the same tokens in another scope (another `cache_salt`) find nothing. Where the model needs its states to go on,
    /// only a block stored with them is a place to go on from.
    #[test]
    fn a_block_is_found_in_its_scope_alone_and_where_states_are_needed_at_a_mark() {
        let mut h = HostPages::new(1 << 20);
        let toks: Vec<u32> = (0..64).collect();
        let (mine, theirs) = (crate::kv::block_names(crate::kv::block_root(11), &toks), crate::kv::block_names(crate::kv::block_root(12), &toks));
        for (i, &k) in mine.iter().enumerate() {
            let states = (i == 1).then(|| vec![1u8; 8]);
            h.put(k, (i > 0).then(|| mine[i - 1]), Part::Prompt, HostBlock { form: Form::Bf16, bytes: vec![i as u8; 32], states }).unwrap();
        }
        assert_eq!((h.run(&mine), h.run(&theirs), h.run(&crate::kv::block_names(crate::kv::block_root(0), &toks))), (4, 0, 0));
        assert_eq!((h.resume(&mine, false), h.resume(&mine, true), h.resume(&mine[2..], true)), (4, 2, 0));
    }

    /// The copy back is taken where it costs less than running the tokens again, at the rates seen; with no prompt pass run yet, it is taken.
    #[test]
    fn a_copy_back_is_taken_where_it_costs_less_than_a_recompute() {
        // (4 blocks of 1 MiB at 25 GB/s: 0.17 ms; 64 tokens at 1,000 a second: 64 ms)
        assert!(pays(4, 1 << 20, 25e9, 1000, 1_000_000_000));
        // (at 10,000,000 tokens a second the tokens take 6.4 us: the copy does not pay)
        assert!(!pays(4, 1 << 20, 25e9, 10_000_000, 1_000_000_000));
        assert!(pays(4, 1 << 20, 25e9, 0, 0));
    }
}
