//! KV cache events (R4c, #142): the blocks a served model's cache holds by name, as they are stored and taken away, with their tokens, for a router that sends a request
//! to the server that holds its start (D2, #203). The scheduler writes one batch a step it has any in; `GET /v1/glyd/kv/events?after=N` reads them.
//!
//! Off unless the server's operator turns them on (GLYD_ENGINE_KV_EVENTS=1, `Context::kv_events`): an event carries a prompt's tokens, and whoever reads them reads every
//! caller's prompts. The schema below is part of the public interface: a change to it is a breaking change.
//!
//! ```json
//! {"next": 43, "oldest": 1, "gap": false, "batches": [
//!   {"seq": 42, "ts": 1795366128.125, "events": [
//!     {"type": "stored", "blocks": ["<32 hex digits>", ...], "parent": "<32 hex digits>" or null, "tokens": [...], "block_size": 16, "medium": "gpu" or "cpu"},
//!     {"type": "removed", "blocks": ["<32 hex digits>", ...], "medium": "gpu" or "cpu"},
//!     {"type": "cleared"}]}]}
//! ```
//!
//! A block's name is `kv::block_hash` (the first 16 bytes of SHA-256 over its parent's name and its tokens, a request's chain beginning at its scope's root), as 32
//! hexadecimal digits; `tokens` are the stored blocks' tokens, `block_size` of them each, in order; `parent` is the name of the block before the first stored one (null:
//! the first stored is its sequence's first block). `medium` is the tier that holds the blocks now: `gpu`, or `cpu` for the host tier of KV pages (src/kv_host.rs,
//! #569: a block that leaves the GPU for the host is `removed` from `gpu` and `stored` on `cpu`). The first batch (seq 1) is `cleared`: the cache holds nothing when the server starts. The log keeps the last 1,024
//! batches, and of the ones before them what the cache still held when they were let go (`Base`): a reader whose `after` is older than the oldest kept gets `gap: true` and,
//! as its first batch, all of that in one (`cleared`, then every block held, stored), numbered as the last batch let go. So `after=0` is a full dump of what the cache holds
//! at any time, and a reader that lost its place has lost nothing.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// The batches the log keeps.
pub(crate) const KEEP: usize = 1024;

/// Where the events are published over ZeroMQ: the endpoints as a subscriber on another computer reads them (`tcp://*:PORT` where every address of this one is listened on: the
/// subscriber puts the server's own in the star's place), and the topic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Published {
    pub endpoint: String,
    pub topic: String,
    pub replay: Option<String>,
}

impl Published {
    /// The endpoint of a socket bound at `at`.
    pub fn endpoint_of(at: std::net::SocketAddr) -> String {
        if at.ip().is_unspecified() {
            return format!("tcp://*:{}", at.port());
        }
        format!("tcp://{at}")
    }
}

/// The tier that holds a block: the GPU's pages, or the host tier of KV pages (src/kv_host.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Medium {
    Gpu,
    Cpu,
}

impl Medium {
    pub fn name(self) -> &'static str {
        match self {
            Medium::Gpu => "gpu",
            Medium::Cpu => "cpu",
        }
    }
}

/// What happened to the cache's named blocks.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Blocks found by name from now on: their names, the name of the block before the first (None: a sequence's first block) and their tokens.
    Stored { blocks: Vec<u128>, parent: Option<u128>, tokens: Vec<u32>, medium: Medium },
    /// Blocks no longer found by these names.
    Removed { blocks: Vec<u128>, medium: Medium },
    /// Nothing is found by name.
    Cleared,
}

/// One step's events.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub seq: u64,
    /// Seconds since 1970.
    pub ts: f64,
    pub events: Vec<Event>,
}

/// A block the cache holds: the name of the one before it and its tokens, and when it was stored among the others held.
struct Held {
    parent: Option<u128>,
    tokens: Vec<u32>,
    order: u64,
}

/// What the cache held by name once the batches the log has let go had been read: they are folded into it one by one as they leave.
#[derive(Default)]
struct Base {
    /// The last batch folded in (0: none was, the log still holds every one), and its time.
    seq: u64,
    ts: f64,
    held: HashMap<(u128, Medium), Arc<Held>>,
    order: u64,
}

impl Base {
    fn fold(&mut self, b: Arc<Batch>) {
        // (a reader may still hold it)
        let b = Arc::try_unwrap(b).unwrap_or_else(|b| (*b).clone());
        (self.seq, self.ts) = (b.seq, b.ts);
        for e in b.events {
            match e {
                Event::Stored { blocks, parent, tokens, medium } => {
                    let size = tokens.len() / blocks.len().max(1);
                    let mut parent = parent;
                    for (i, k) in blocks.into_iter().enumerate() {
                        self.order += 1;
                        let tokens = tokens[i * size..(i + 1) * size].to_vec();
                        self.held.insert((k, medium), Arc::new(Held { parent, tokens, order: self.order }));
                        parent = Some(k);
                    }
                }
                Event::Removed { blocks, medium } => blocks.iter().for_each(|k| {
                    self.held.remove(&(*k, medium));
                }),
                Event::Cleared => self.held.clear(),
            }
        }
    }
}

/// `held` as one step's events, for a reader that knows nothing: the cache cleared, then every block stored, a block after the one before it where that is
/// held too, and a run of blocks on one tier as one event.
fn dump(mut held: Vec<((u128, Medium), Arc<Held>)>) -> Vec<Event> {
    held.sort_by_key(|(_, h)| h.order);
    let mut at: HashMap<u128, Vec<usize>> = HashMap::with_capacity(held.len());
    held.iter().enumerate().for_each(|(i, ((k, _), _))| at.entry(*k).or_default().push(i));
    let mut told: HashSet<u128> = HashSet::with_capacity(held.len());
    let mut out = vec![Event::Cleared];
    let mut last: Option<(u128, Medium)> = None;
    for i in 0..held.len() {
        // (the names from this block back to one that is told already, or whose earlier block the cache does not hold)
        let mut chain = Vec::new();
        let mut name = Some(held[i].0 .0);
        while let Some(k) = name.filter(|k| !told.contains(k)) {
            let Some(places) = at.get(&k) else { break };
            told.insert(k);
            chain.push(k);
            name = held[places[0]].1.parent;
        }
        for k in chain.into_iter().rev() {
            for &j in &at[&k] {
                let ((_, medium), h) = (&held[j].0, &held[j].1);
                match (out.last_mut(), last) {
                    (Some(Event::Stored { blocks, tokens, .. }), Some((before, on))) if h.parent == Some(before) && on == *medium => {
                        blocks.push(k);
                        tokens.extend(&h.tokens);
                    }
                    _ => out.push(Event::Stored { blocks: vec![k], parent: h.parent, tokens: h.tokens.clone(), medium: *medium }),
                }
                last = Some((k, *medium));
            }
        }
    }
    out
}

/// The last batches, numbered from 1, and what the cache held before them.
struct Kept {
    batches: VecDeque<Arc<Batch>>,
    base: Base,
}

pub struct Log {
    inner: Mutex<Kept>,
    more: Condvar,
    /// Held while a reader is given all that the cache held (`replay`): one such copy is made at a time, however many ask.
    dumping: Mutex<()>,
}

impl Default for Log {
    fn default() -> Self {
        Self::new()
    }
}

impl Log {
    /// A log whose first batch says the cache holds nothing.
    pub fn new() -> Log {
        let first = Arc::new(Batch { seq: 1, ts: now(), events: vec![Event::Cleared] });
        Log { inner: Mutex::new(Kept { batches: VecDeque::from([first]), base: Base::default() }), more: Condvar::new(), dumping: Mutex::new(()) }
    }

    /// A step's events, as the next batch (none: no batch).
    pub fn push(&self, events: Vec<Event>) {
        if events.is_empty() {
            return;
        }
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let seq = q.batches.back().map_or(1, |b| b.seq + 1);
        q.batches.push_back(Arc::new(Batch { seq, ts: now(), events }));
        while q.batches.len() > KEEP {
            if let Some(b) = q.batches.pop_front() {
                q.base.fold(b);
            }
        }
        drop(q);
        self.more.notify_all();
    }

    /// The batches after batch `after`, and whether some of them are no longer kept: then the first is numbered as the last one let go and holds, in place of
    /// them all, what the cache held once it was read (`dump`). Applied in order to anything a reader knew, the batches give what the cache holds.
    pub fn replay(&self, after: u64) -> (Vec<Arc<Batch>>, bool) {
        // (the batches and the blocks' records are shared, not copied, while the scheduler waits for the log)
        let kept = |q: &Kept| -> Vec<Arc<Batch>> { q.batches.iter().filter(|b| b.seq > after).cloned().collect() };
        let q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if after >= q.base.seq {
            return (kept(&q), false);
        }
        drop(q);
        let _one = self.dumping.lock().unwrap_or_else(|e| e.into_inner());
        let q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let kept = kept(&q);
        let held: Vec<_> = q.base.held.iter().map(|(k, h)| (*k, h.clone())).collect();
        let (seq, ts) = (q.base.seq, q.base.ts);
        drop(q);
        let mut all = vec![Arc::new(Batch { seq, ts, events: dump(held) })];
        all.extend(kept);
        (all, true)
    }

    /// The batches after batch `after`, waiting up to `wait` for one where there is none yet; whether some after `after` are no longer kept; and the newest's number.
    pub fn since(&self, after: u64, wait: Duration) -> (Vec<Arc<Batch>>, bool, u64) {
        let q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let newest = |q: &Kept| q.batches.back().map_or(0, |b| b.seq);
        let q = if newest(&q) <= after && !wait.is_zero() {
            self.more.wait_timeout_while(q, wait, |q| newest(q) <= after).unwrap_or_else(|e| e.into_inner()).0
        } else {
            q
        };
        let oldest = q.batches.front().map_or(1, |b| b.seq);
        (q.batches.iter().filter(|b| b.seq > after).cloned().collect(), after.saturating_add(1) < oldest, newest(&q))
    }

    /// The batches after `after` as the endpoint gives them (the schema above; `replay`), waiting up to `wait` for one where there is none yet.
    pub fn json(&self, after: u64, wait: Duration) -> String {
        let next = self.since(after, wait).2;
        let (batches, gap) = self.replay(after);
        let next = batches.last().map_or(next, |b| b.seq);
        let oldest = self.inner.lock().unwrap_or_else(|e| e.into_inner()).batches.front().map_or(1, |b| b.seq);
        let hex = |k: &u128| format!("{k:032x}");
        let event = |e: &Event| match e {
            Event::Stored { blocks, parent, tokens, medium } => serde_json::json!({
                "type": "stored", "blocks": blocks.iter().map(hex).collect::<Vec<_>>(), "parent": parent.as_ref().map(hex),
                "tokens": tokens, "block_size": crate::dynamic::pages::BLOCK, "medium": medium.name(),
            }),
            Event::Removed { blocks, medium } => {
                serde_json::json!({ "type": "removed", "blocks": blocks.iter().map(hex).collect::<Vec<_>>(), "medium": medium.name() })
            }
            Event::Cleared => serde_json::json!({ "type": "cleared" }),
        };
        let batches: Vec<serde_json::Value> =
            batches.iter().map(|b| serde_json::json!({ "seq": b.seq, "ts": b.ts, "events": b.events.iter().map(event).collect::<Vec<_>>() })).collect();
        serde_json::json!({ "next": next, "oldest": oldest, "gap": gap, "batches": batches }).to_string()
    }
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first batch says the cache is empty; a step's events are the next batch, none no batch; a reader gets what is after its number, and the newest's number.
    #[test]
    fn batches_are_numbered_from_a_cleared_cache() {
        let log = Log::new();
        let (b, gap, next) = log.since(0, Duration::ZERO);
        assert_eq!((b.len(), b[0].seq, &b[0].events[..], gap, next), (1, 1, &[Event::Cleared][..], false, 1));
        log.push(Vec::new());
        log.push(vec![Event::Stored { blocks: vec![7], parent: None, tokens: (0..16).collect(), medium: Medium::Gpu }]);
        log.push(vec![Event::Removed { blocks: vec![7], medium: Medium::Gpu }]);
        let (b, gap, next) = log.since(1, Duration::ZERO);
        assert_eq!((b.iter().map(|x| x.seq).collect::<Vec<_>>(), gap, next), (vec![2, 3], false, 3));
        assert_eq!(log.since(3, Duration::ZERO).0.len(), 0);
        let (b, gap, _) = log.since(u64::MAX, Duration::ZERO);
        assert_eq!((b.len(), gap), (0, false), "a reader past every number missed nothing");
    }

    /// The log keeps the last batches; a reader behind them is told it missed some.
    #[test]
    fn a_reader_behind_the_kept_batches_is_told() {
        let log = Log::new();
        for i in 0..KEEP as u128 + 10 {
            log.push(vec![Event::Removed { blocks: vec![i], medium: Medium::Gpu }]);
        }
        let (b, gap, next) = log.since(1, Duration::ZERO);
        assert_eq!((b.len(), gap, next, b[0].seq), (KEEP, true, KEEP as u64 + 11, 12));
        assert!(!log.since(11, Duration::ZERO).1, "a reader just at the oldest kept missed nothing");
    }

    /// What a reader holds by name who applies `batches` in order: each block's tier, tokens and the name before it. A stored block whose earlier one it does
    /// not hold is counted.
    fn apply(state: &mut std::collections::BTreeMap<(u128, &'static str), (Option<u128>, Vec<u32>)>, batches: &[Arc<Batch>]) -> usize {
        let mut orphans = 0;
        for e in batches.iter().flat_map(|b| &b.events) {
            match e {
                Event::Cleared => state.clear(),
                Event::Removed { blocks, medium } => blocks.iter().for_each(|k| {
                    state.remove(&(*k, medium.name()));
                }),
                Event::Stored { blocks, parent, tokens, medium } => {
                    let mut before = *parent;
                    for (k, t) in blocks.iter().zip(tokens.chunks(tokens.len() / blocks.len())) {
                        orphans += before.is_some_and(|p| !state.contains_key(&(p, "gpu")) && !state.contains_key(&(p, "cpu"))) as usize;
                        state.insert((*k, medium.name()), (before, t.to_vec()));
                        before = Some(*k);
                    }
                }
            }
        }
        orphans
    }

    /// Thousands of steps of blocks stored in chains, moved between the tiers, stored again after a block that follows them, and removed: whatever batch a reader stopped
    /// at, the batches the log gives it from there (`replay`) leave it holding exactly what one that read every batch holds, and a full dump names a block only
    /// after the one before it, where that is held at all.
    #[test]
    fn a_reader_from_any_batch_ends_with_what_the_cache_holds() {
        let log = Log::new();
        let mut all = std::collections::BTreeMap::new();
        apply(&mut all, &log.since(0, Duration::ZERO).0);
        let mut x = 7u64;
        let mut rand = |n: usize| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize % n
        };
        // (block c*1000+i of chain c follows block c*1000+i-1)
        let stored = |c: u128, from: u128, n: u128, medium| Event::Stored {
            blocks: (from..from + n).map(|i| c * 1000 + i).collect(),
            parent: (from > 0).then(|| c * 1000 + from - 1),
            tokens: (0..n * 16).map(|t| ((c * 1000 + from) * 16 + t) as u32).collect(),
            medium,
        };
        let mut middles = Vec::new();
        for step in 0..KEEP * 3 {
            let (c, from, n) = (1 + rand(12) as u128, rand(20) as u128, 1 + rand(4) as u128);
            let medium = [Medium::Gpu, Medium::Cpu][rand(2)];
            let e = match rand(100) {
                0..=59 => stored(c, from, n, medium),
                60..=98 => Event::Removed { blocks: (from..from + n).map(|i| c * 1000 + i).collect(), medium },
                _ => Event::Cleared,
            };
            log.push(vec![e]);
            let newest = log.since(u64::MAX, Duration::ZERO).2;
            apply(&mut all, &log.replay(newest - 1).0);
            if step % 500 == 0 {
                middles.push((newest, all.clone()));
            }
        }
        for (at, known) in middles {
            let mut mine = known;
            let (batches, gap) = log.replay(at);
            apply(&mut mine, &batches);
            assert_eq!((mine == all, gap), (true, batches[0].seq != at + 1), "a reader that stopped at batch {at}");
        }
        let (batches, gap) = log.replay(0);
        assert!(gap && batches.len() == KEEP + 1 && batches.windows(2).all(|w| w[1].seq == w[0].seq + 1), "the numbers go on one by one");
        let mut mine = std::collections::BTreeMap::new();
        apply(&mut mine, &batches[..1]);
        let held = mine.clone();
        assert!(held.len() > 20, "{}", held.len());
        // (told once each; a block's earlier one is told first where the cache holds it, whichever was stored last)
        let told: usize = batches[0].events.iter().map(|e| if let Event::Stored { blocks, .. } = e { blocks.len() } else { 0 }).sum();
        let missing = held.values().filter(|(p, _)| p.is_some_and(|p| !held.contains_key(&(p, "gpu")) && !held.contains_key(&(p, "cpu")))).count();
        assert_eq!((told, apply(&mut std::collections::BTreeMap::new(), &batches[..1])), (held.len(), missing));
        apply(&mut mine, &batches[1..]);
        assert!(mine == all, "a full dump and what follows it");
        // (the endpoint's: the same, its first batch the dump)
        let v: serde_json::Value = serde_json::from_str(&log.json(0, Duration::ZERO)).unwrap();
        assert_eq!((v["gap"].as_bool(), v["batches"][0]["events"][0]["type"].as_str()), (Some(true), Some("cleared")));
        assert_eq!((v["batches"][0]["seq"].as_u64(), v["oldest"].as_u64()), (Some(batches[0].seq), Some(batches[1].seq)));
    }

    /// A reader with nothing new waits for the next batch, up to its wait.
    #[test]
    fn a_reader_waits_for_the_next_batch() {
        let log = std::sync::Arc::new(Log::new());
        let w = log.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            w.push(vec![Event::Cleared]);
        });
        let (b, _, next) = log.since(1, Duration::from_secs(5));
        t.join().unwrap();
        assert_eq!((b.len(), next), (1, 2));
        let t0 = std::time::Instant::now();
        assert!(log.since(2, Duration::from_millis(30)).0.is_empty() && t0.elapsed() >= Duration::from_millis(25));
    }

    /// The endpoint's schema: names as 32 hex digits, the stored blocks' tokens, the block size.
    #[test]
    fn the_schema_is_the_documented_one() {
        let log = Log::new();
        log.push(vec![
            Event::Stored { blocks: vec![0xab, 0xcd], parent: Some(0x1), tokens: (0..32).collect(), medium: Medium::Gpu },
            Event::Removed { blocks: vec![0xab], medium: Medium::Gpu },
            Event::Stored { blocks: vec![0xab], parent: Some(0x1), tokens: (0..16).collect(), medium: Medium::Cpu },
        ]);
        let v: serde_json::Value = serde_json::from_str(&log.json(1, Duration::ZERO)).unwrap();
        assert_eq!((v["next"].as_u64(), v["oldest"].as_u64(), v["gap"].as_bool()), (Some(2), Some(1), Some(false)));
        let ev = &v["batches"][0]["events"];
        assert_eq!(ev[0]["blocks"][1].as_str(), Some("000000000000000000000000000000cd"));
        assert_eq!(
            (ev[0]["parent"].as_str().map(str::len), ev[0]["tokens"].as_array().map(Vec::len), ev[0]["block_size"].as_u64()),
            (Some(32), Some(32), Some(16))
        );
        assert_eq!((ev[1]["type"].as_str(), ev[1]["medium"].as_str()), (Some("removed"), Some("gpu")));
        // (#569: a block that left the GPU for the host tier is stored on `cpu`)
        assert_eq!((ev[2]["type"].as_str(), ev[2]["medium"].as_str(), ev[0]["medium"].as_str()), (Some("stored"), Some("cpu"), Some("gpu")));
    }
}
