//! The Responses API's store of finished responses (OpenAI's `store`, true where a request does not say; vLLM's `VLLM_ENABLE_RESPONSES_API_STORE` and SGLang's
//! `enable_response_store`, which keep them in memory): a response is kept in its model's runtime context under its `resp_` id with its own input items and
//! the turns a request goes on from (`previous_response_id`): the turns it went on from, its input and its output. `GET /v1/responses/{id}`, its `input_items`
//! and `DELETE` read and drop it.
//!
//! Bounded where vLLM's is not (it keeps every response until the process ends): at most `Bounds::count` responses and `Bounds::bytes` of their text, the one
//! used longest ago going first when a new one needs the room, and none kept once it has not been used for `Bounds::idle` (mistral.rs keeps 128 sessions,
//! the least recently used going first, for 30 idle minutes). Held in memory only: a restart forgets them all, and nothing is written to a disk. An id let go
//! by a bound is remembered with why (as many ids as the store keeps responses), so that its 404 can say so.
//!
//! A response is found only by a request with the same key as the one that made it (`scope`: the digest of its bearer key, none where it sent none), as a
//! block of the KV cache is found only in its `cache_salt`'s scope; under one key its id, 128 random bits, is what finds it.
//!
//! A response run in the background (`background: true`, vLLM's) is here from its start (`begin`) as it stands (`queued`, then `in_progress`), with its
//! sequence's stop flag, until it ends (`finish`), is cancelled (`cancel`) or deleted (`remove`): every way out of the running ones. Its bytes count toward
//! `Bounds::bytes` from its start (the finished ones used longest ago go for its room; where the running ones alone would pass it, it is refused), and are
//! given back at each way out. At most `BACKGROUND` run at once, `BACKGROUND_PER_ADDRESS` of them from one client's address and `BACKGROUND_PER_KEY` under
//! one key. A bound never lets go of one that runs: they are not among the finished ones a bound walks; and a request that goes on from a response has a
//! copy of its turns from the start, so a bound that lets it go meanwhile takes nothing from it.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What the store holds at most (`--responses-store`, `--responses-store-bytes`, `--responses-store-ttl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// Responses kept (0: none: every response says `store: false` and `previous_response_id` finds nothing).
    pub count: usize,
    /// The bytes of their text: the response objects, their input items and the turns they go on from.
    pub bytes: usize,
    /// How long one is kept since it was last stored or read (None: until the bounds push it out).
    pub idle: Option<Duration>,
}

/// The defaults: none kept (keeping users' conversations is the operator's choice: `--responses-store N` turns it on, and 1,024, a response a turn of
/// mistral.rs's 128 conversations of eight turns, is the count the docs give for it), 256 MiB of their text, 30 minutes since one was last used
/// (mistral.rs's idle limit of a session).
pub const COUNT: usize = 0;
pub const BYTES: usize = 256 << 20;
pub const IDLE: Duration = Duration::from_secs(30 * 60);

/// The most responses running in the background at once (each holds a thread and a sequence until it ends, with no connection that bounds it), the most of
/// them under one key the server verified (its `--api-key`, matched), and the most from one client's address (`client_address`), fewer than a key's: one
/// address cannot take a key's places, nor one key all of them. A key the client chose (on a server with none) is no key: its caller is its address.
pub const BACKGROUND: usize = 256;
pub const BACKGROUND_PER_KEY: usize = 64;
pub const BACKGROUND_PER_ADDRESS: usize = 16;

/// Who a running response's places are counted for: the key the server verified, where it has one, and the client's address (`client_address`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Client {
    pub key: Option<[u8; 32]>,
    pub address: Option<IpAddr>,
}

/// A client's address as a share counts it: an IPv4-mapped IPv6 address by its IPv4 form, an IPv6 address by its /64 (one host has a /64 to choose
/// from), an IPv4 address whole. (The listener's share of connections reads an address so: its helper is not on main yet, and this is the same function.)
pub fn client_address(ip: IpAddr) -> IpAddr {
    match ip.to_canonical() {
        IpAddr::V6(v6) => {
            let s = v6.segments();
            IpAddr::V6(std::net::Ipv6Addr::new(s[0], s[1], s[2], s[3], 0, 0, 0, 0))
        }
        v4 => v4,
    }
}

impl Default for Bounds {
    fn default() -> Bounds {
        Bounds { count: COUNT, bytes: BYTES, idle: Some(IDLE) }
    }
}

/// A response as it is kept: the scope it is found in, the response object as it was answered, its input items (a JSON array, each with its `id`), and the
/// turns a request that goes on from it begins with (a JSON array of input items; empty for one that cannot be gone on from: running, cancelled or failed).
/// Each is shared, not copied: a read of a kept response, and a request that goes on from it, hold the text the store holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub body: Arc<str>,
    pub input: Arc<str>,
    pub turns: Arc<str>,
}

/// Why an id that was kept is not any more, where a bound let it go (one deleted, or never kept, has no why).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gone {
    /// Not used for the idle bound.
    Idle,
    /// The room of newer responses (the bound of count or of bytes).
    Room,
}

/// What a cancel found.
#[derive(Debug, PartialEq, Eq)]
pub enum Cancel {
    /// No response by the id in the scope.
    Missing,
    /// One that does not run (it ran with the request that made it, or has ended): vLLM's 400.
    NotRunning,
    /// One that ran in the background, stopped: the response as it is kept now.
    Cancelled(String),
}

/// The store's figures for /metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Figures {
    pub kept: usize,
    /// The bytes held: the finished responses' and the running ones'.
    pub bytes: usize,
    pub running: usize,
    /// Responses let go for the idle bound, and for room.
    pub idle: u64,
    pub room: u64,
}

struct Entry {
    scope: [u8; 32],
    kept: Kept,
    used: Instant,
    /// Its place in the order of use (`Store::order`).
    tick: u64,
}

impl Entry {
    fn bytes(&self, id: &str) -> usize {
        size_of(id, &self.kept)
    }
}

/// A response that runs in the background: its scope, its client's address, its sequence's stop flag, and the response as it stands.
struct Run {
    scope: [u8; 32],
    client: Client,
    abort: Arc<AtomicBool>,
    kept: Kept,
    /// The bytes its run's thread holds beside what is kept (the request it came in, as it was read): counted with it until it leaves.
    held: usize,
}

/// What a response takes of the bound of bytes: its id and its text.
fn size_of(id: &str, k: &Kept) -> usize {
    id.len() + k.body.len() + k.input.len() + k.turns.len()
}

struct Store {
    bounds: Bounds,
    by_id: HashMap<String, Entry>,
    /// The ids in the order they were last used, the longest ago first.
    order: BTreeMap<u64, String>,
    held: usize,
    next: u64,
    running: HashMap<String, Run>,
    /// The bytes of the running ones (`size_of` each), counted toward the bound of bytes with `held`.
    running_bytes: usize,
    /// The ids a bound let go, with their scope and why, the oldest first (at most `bounds.count` of them).
    gone: HashMap<String, ([u8; 32], Gone)>,
    gone_order: VecDeque<String>,
    let_go: [u64; 2],
}

impl Store {
    fn drop_id(&mut self, id: &str) -> Option<Entry> {
        let e = self.by_id.remove(id)?;
        self.order.remove(&e.tick);
        self.held -= e.bytes(id);
        Some(e)
    }

    /// Response `id` let go by a bound: remembered with why, in its scope.
    fn evict(&mut self, id: &str, why: Gone) {
        let Some(e) = self.drop_id(id) else { return };
        self.remember(id, e.scope, why);
    }

    /// A response a bound let go, or did not keep, remembered with why.
    fn remember(&mut self, id: &str, scope: [u8; 32], why: Gone) {
        self.let_go[why as usize] += 1;
        while self.gone_order.len() >= self.bounds.count.max(1) {
            if let Some(old) = self.gone_order.pop_front() {
                self.gone.remove(&old);
            }
        }
        if self.gone.insert(id.to_string(), (scope, why)).is_none() {
            self.gone_order.push_back(id.to_string());
        }
    }

    /// The oldest in the order of use let go for room; false where none is held.
    fn evict_oldest(&mut self) -> bool {
        let Some(id) = self.order.first_key_value().map(|(_, id)| id.clone()) else { return false };
        self.evict(&id, Gone::Room);
        true
    }

    /// The responses not used for the idle bound let go (they are the first in the order of use).
    fn expire(&mut self, now: Instant) {
        let Some(idle) = self.bounds.idle else { return };
        while let Some((_, id)) = self.order.first_key_value() {
            if self.by_id.get(id).is_some_and(|e| now.duration_since(e.used) < idle) {
                break;
            }
            let id = id.clone();
            self.evict(&id, Gone::Idle);
        }
    }

    fn touch(&mut self, id: &str, now: Instant) {
        let next = self.next;
        if let Some(e) = self.by_id.get_mut(id) {
            self.order.remove(&e.tick);
            (e.tick, e.used) = (next, now);
            self.order.insert(next, id.to_string());
            self.next += 1;
        }
    }

    /// Whether a response of `size` bytes in all may begin to run for `client`: under `BACKGROUND` running, `BACKGROUND_PER_KEY` under its verified key,
    /// `BACKGROUND_PER_ADDRESS` from its address, and with room for its bytes beside the running ones' (refused before any finished one is let go for it).
    fn may_begin(&self, client: Client, size: usize) -> Result<(), (u16, String)> {
        if self.running.len() >= BACKGROUND {
            return Err((
                503,
                format!("{BACKGROUND} responses are running in the background, the most this server runs at once: try again when one has ended"),
            ));
        }
        if client.key.is_some() && self.running.values().filter(|r| r.client.key == client.key).count() >= BACKGROUND_PER_KEY {
            return Err((
                429,
                format!("{BACKGROUND_PER_KEY} responses are running in the background for this key, the most one key runs: wait for one to end or cancel one"),
            ));
        }
        if self.running.values().filter(|r| r.client.address == client.address).count() >= BACKGROUND_PER_ADDRESS {
            return Err((
                429,
                format!("{BACKGROUND_PER_ADDRESS} responses are running in the background for this address, the most one address runs: wait for one to end or cancel one"),
            ));
        }
        if self.running_bytes + size > self.bounds.bytes {
            let (held, most) = (self.running_bytes, self.bounds.bytes);
            return Err((
                503,
                format!("the responses running in the background hold {held} bytes of the store's {most} (--responses-store-bytes), with no room for this one's {size}: try again when one has ended"),
            ));
        }
        Ok(())
    }

    /// Running response `id` taken out of the running ones, its bytes given back: every way out of them goes through here.
    fn leave(&mut self, id: &str) -> Option<Run> {
        let r = self.running.remove(id)?;
        self.running_bytes -= size_of(id, &r.kept) + r.held;
        Some(r)
    }

    /// `kept` stored under `id` in `scope`, the ones used longest ago let go for its room; false where it is not (the store is off, or it is larger than the
    /// bound of bytes).
    fn insert(&mut self, id: &str, scope: [u8; 32], kept: Kept, now: Instant) -> bool {
        let e = Entry { scope, kept, used: now, tick: self.next };
        let size = e.bytes(id);
        // (where the running ones leave it no room, none is let go for it)
        if self.bounds.count == 0 || self.running_bytes + size > self.bounds.bytes {
            return false;
        }
        self.drop_id(id);
        self.expire(now);
        while (self.by_id.len() >= self.bounds.count || self.held + self.running_bytes + size > self.bounds.bytes) && self.evict_oldest() {}
        // (the running ones' bytes are not theirs to give: where they leave no room, this one is not kept)
        if self.held + self.running_bytes + size > self.bounds.bytes {
            return false;
        }
        self.order.insert(e.tick, id.to_string());
        self.next += 1;
        self.held += size;
        self.by_id.insert(id.to_string(), e);
        true
    }
}

/// A model's store of responses (`runtime::context::Context::responses`).
pub struct Responses {
    s: Mutex<Store>,
    /// A test's word that the next run's thread is not to be made, as where the system refuses a thread.
    #[cfg(test)]
    pub fail_spawn: AtomicBool,
}

impl Default for Responses {
    fn default() -> Responses {
        Responses::with(Store {
            bounds: Bounds::default(),
            by_id: HashMap::new(),
            order: BTreeMap::new(),
            held: 0,
            next: 0,
            running: HashMap::new(),
            running_bytes: 0,
            gone: HashMap::new(),
            gone_order: VecDeque::new(),
            let_go: [0; 2],
        })
    }
}

impl Responses {
    fn with(s: Store) -> Responses {
        Responses {
            s: Mutex::new(s),
            #[cfg(test)]
            fail_spawn: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Store> {
        self.s.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the next run's thread is not to be made (a test's injected refusal; never outside tests).
    pub fn refuse_spawn(&self) -> bool {
        #[cfg(test)]
        return self.fail_spawn.swap(false, Ordering::Relaxed);
        #[cfg(not(test))]
        false
    }

    /// The operator's bounds (set where the server starts); what is held past them goes, the one used longest ago first.
    pub fn set_bounds(&self, b: Bounds) {
        let mut s = self.lock();
        s.bounds = b;
        while (s.by_id.len() > b.count || s.held + s.running_bytes > b.bytes) && s.evict_oldest() {}
    }

    pub fn bounds(&self) -> Bounds {
        self.lock().bounds
    }

    /// Whether responses are kept at all.
    pub fn on(&self) -> bool {
        self.lock().bounds.count > 0
    }

    /// Response `id` kept in `scope`, the ones used longest ago let go for its room. False where it is not kept: the store is off, or it is larger than the
    /// store's bound of bytes.
    pub fn put(&self, id: &str, scope: [u8; 32], kept: Kept) -> bool {
        self.lock().insert(id, scope, kept, Instant::now())
    }

    /// Response `id` where it is kept or runs in `scope`, marked used now. None where it is not, was let go, or is another scope's (the same answer: a caller
    /// learns nothing of another's ids).
    pub fn get(&self, id: &str, scope: &[u8; 32]) -> Option<Kept> {
        let now = Instant::now();
        let mut s = self.lock();
        s.expire(now);
        if let Some(r) = s.running.get(id).filter(|r| r.scope == *scope) {
            return Some(r.kept.clone());
        }
        if s.by_id.get(id).is_none_or(|e| e.scope != *scope) {
            return None;
        }
        s.touch(id, now);
        s.by_id.get(id).map(|e| e.kept.clone())
    }

    /// Why response `id` is not kept in `scope` any more, where a bound let it go (None: deleted, never kept, another scope's, or forgotten).
    pub fn why_gone(&self, id: &str, scope: &[u8; 32]) -> Option<Gone> {
        self.lock().gone.get(id).filter(|g| g.0 == *scope).map(|g| g.1)
    }

    /// Response `id` let go where it is kept in `scope` (one that runs in the background is stopped); false where it is not.
    pub fn remove(&self, id: &str, scope: &[u8; 32]) -> bool {
        let mut s = self.lock();
        s.expire(Instant::now());
        let ran = match s.running.get(id) {
            Some(r) if r.scope == *scope => {
                r.abort.store(true, Ordering::Relaxed);
                s.leave(id).is_some()
            }
            _ => false,
        };
        let kept = s.by_id.get(id).is_some_and(|e| e.scope == *scope) && s.drop_id(id).is_some();
        ran || kept
    }

    /// A response that runs in the background begun: `kept` as it stands (`queued`), its stop flag, and `held`, the bytes its run holds beside it (the request
    /// it came in, the turns it goes on from, its prompt); all its bytes counted toward the bound of bytes until it leaves the running ones, the finished
    /// responses used longest ago let go for its room. Refused where it may not (`may_begin`): the status and why.
    pub fn begin(&self, id: &str, scope: [u8; 32], client: Client, abort: Arc<AtomicBool>, kept: Kept, held: usize) -> Result<(), (u16, String)> {
        let now = Instant::now();
        let mut s = self.lock();
        let size = size_of(id, &kept) + held;
        s.may_begin(client, size)?;
        s.expire(now);
        while s.held + s.running_bytes + size > s.bounds.bytes && s.evict_oldest() {}
        s.running_bytes += size;
        s.running.insert(id.to_string(), Run { scope, client, abort, kept, held });
        Ok(())
    }

    /// Whether a response of `size` bytes in all may begin to run in the background for `client` now: what a request is refused with before anything is
    /// run for it (`begin` asks again as it begins it).
    pub fn may_begin(&self, client: Client, size: usize) -> Result<(), (u16, String)> {
        self.lock().may_begin(client, size)
    }

    /// The response object of one that runs in the background, as it stands now (`in_progress`).
    pub fn update(&self, id: &str, body: String) {
        let mut s = self.lock();
        let Some(r) = s.running.get_mut(id) else { return };
        let was = r.kept.body.len();
        let new = body.len();
        r.kept.body = body.into();
        s.running_bytes = s.running_bytes - was + new;
    }

    /// A response that ran in the background ended: kept as it ended, unless it was cancelled or deleted meanwhile (false).
    pub fn finish(&self, id: &str, kept: Kept) -> bool {
        let mut s = self.lock();
        let Some(r) = s.leave(id) else { return false };
        let stored = s.insert(id, r.scope, kept, Instant::now());
        // (one the bound of bytes has no room for, as it ended: its 404 says so)
        if !stored && s.bounds.count > 0 {
            s.remember(id, r.scope, Gone::Room);
        }
        stored
    }

    /// A response that ran in the background and did not end through `finish` (its run's thread unwound): taken out of the running ones, its bytes given
    /// back, nothing kept. A no-op for one that ended, was cancelled or deleted.
    pub fn abandon(&self, id: &str) {
        self.lock().leave(id);
    }

    /// Response `id` cancelled where it runs in the background in `scope`: its sequence stopped, and kept as `cancelled` makes its object of the one it
    /// stood as. One that does not run is `NotRunning` where it is kept in the scope.
    pub fn cancel(&self, id: &str, scope: &[u8; 32], cancelled: impl FnOnce(&str) -> String) -> Cancel {
        let now = Instant::now();
        let mut s = self.lock();
        s.expire(now);
        if s.running.get(id).is_some_and(|r| r.scope == *scope) {
            let Some(mut r) = s.leave(id) else { return Cancel::Missing };
            r.abort.store(true, Ordering::Relaxed);
            r.kept.body = cancelled(&r.kept.body).into();
            let body = r.kept.body.to_string();
            s.insert(id, r.scope, r.kept, now);
            return Cancel::Cancelled(body);
        }
        if s.by_id.get(id).is_some_and(|e| e.scope == *scope) {
            return Cancel::NotRunning;
        }
        Cancel::Missing
    }

    /// The responses kept and the bytes they hold.
    pub fn held(&self) -> (usize, usize) {
        let s = self.lock();
        (s.by_id.len(), s.held)
    }

    pub fn figures(&self) -> Figures {
        let s = self.lock();
        Figures {
            kept: s.by_id.len(),
            bytes: s.held + s.running_bytes,
            running: s.running.len(),
            idle: s.let_go[Gone::Idle as usize],
            room: s.let_go[Gone::Room as usize],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(n: usize) -> Kept {
        Kept { body: "b".repeat(n).into(), input: "[]".into(), turns: "[]".into() }
    }

    /// The store's bounds: a response is found in its own scope alone; the one used longest ago goes first for the room of a new one, by count and by bytes;
    /// one larger than the bound of bytes is not kept; an idle bound of nothing lets every response go at the next use; a store of none keeps nothing. An id a
    /// bound let go says why, in its own scope alone; one deleted says nothing; and the figures count them.
    #[test]
    fn the_store_is_bounded_by_count_bytes_and_idle_time_and_found_in_its_scope() {
        let (a, b) = ([1u8; 32], [2u8; 32]);
        let r = Responses::default();
        r.set_bounds(Bounds { count: 2, bytes: 1000, idle: None });
        assert!(r.put("resp_1", a, kept(100)) && r.put("resp_2", a, kept(100)));
        assert_eq!(r.get("resp_1", &b), None, "another key finds nothing");
        assert!(r.get("resp_1", &a).is_some() && !r.remove("resp_1", &b));
        // (resp_1 was used last: resp_2 goes for the third)
        assert!(r.put("resp_3", a, kept(100)));
        assert_eq!((r.get("resp_2", &a), r.get("resp_1", &a).is_some(), r.held().0), (None, true, 2));
        assert_eq!((r.why_gone("resp_2", &a), r.why_gone("resp_2", &b)), (Some(Gone::Room), None));
        // by bytes: a large one takes the room of both
        assert!(r.put("resp_4", a, kept(900)));
        assert_eq!((r.get("resp_1", &a), r.get("resp_3", &a), r.held().0), (None, None, 1));
        assert!(!r.put("resp_5", a, kept(2000)), "larger than the bound");
        assert!(r.remove("resp_4", &a) && r.get("resp_4", &a).is_none() && r.held() == (0, 0));
        assert_eq!(r.why_gone("resp_4", &a), None, "deleted, not let go");
        assert!(r.put("resp_6", a, kept(10)));
        r.set_bounds(Bounds { count: 2, bytes: 1000, idle: Some(Duration::ZERO) });
        assert_eq!((r.get("resp_6", &a), r.held()), (None, (0, 0)));
        assert_eq!(r.why_gone("resp_6", &a), Some(Gone::Idle));
        assert_eq!(r.figures(), Figures { kept: 0, bytes: 0, running: 0, idle: 1, room: 3 });
        // (the ids remembered are as many as the store keeps responses: the oldest forgotten first)
        assert_eq!((r.why_gone("resp_2", &a), r.why_gone("resp_3", &a), r.why_gone("resp_1", &a)), (None, None, Some(Gone::Room)));
        r.set_bounds(Bounds { count: 0, ..Bounds::default() });
        assert!(!r.on() && !r.put("resp_6", a, kept(1)));
    }

    /// A response run in the background: found as it stands in its scope alone, cancelled in its scope alone (its stop flag set, kept as the cancel made it,
    /// and not overwritten as its run ends), or kept as it ended; a cancel of one that does not run is `NotRunning`; deleted, it stops. Places: at most
    /// `BACKGROUND_PER_ADDRESS` from one address.
    #[test]
    fn a_background_response_is_found_cancelled_and_bounded_in_its_scope() {
        let (a, b) = ([1u8; 32], [2u8; 32]);
        let r = Responses::default();
        assert!(!r.on(), "off where the operator does not turn it on");
        r.set_bounds(Bounds { count: 1024, ..Bounds::default() });
        let stop = Arc::new(AtomicBool::new(false));
        let queued = Kept { body: "queued".into(), input: "[]".into(), turns: "".into() };
        r.begin("resp_1", a, Client::default(), stop.clone(), queued.clone(), 0).unwrap();
        r.update("resp_1", "in_progress".into());
        assert_eq!((r.get("resp_1", &a).map(|k| k.body), r.get("resp_1", &b)), (Some("in_progress".into()), None));
        assert_eq!(r.cancel("resp_1", &b, |_| unreachable!()), Cancel::Missing, "another key cannot cancel it");
        assert!(!r.remove("resp_1", &b) && !stop.load(Ordering::Relaxed));
        assert_eq!(r.cancel("resp_1", &a, |was| format!("{was} cancelled")), Cancel::Cancelled("in_progress cancelled".into()));
        assert!(stop.load(Ordering::Relaxed));
        assert!(!r.finish("resp_1", kept(5)), "the run's end does not overwrite the cancel");
        assert_eq!(r.get("resp_1", &a).map(|k| k.body), Some("in_progress cancelled".into()));
        assert_eq!(r.cancel("resp_1", &a, |_| unreachable!()), Cancel::NotRunning);
        // one that ends is kept as it ended
        r.begin("resp_2", a, Client::default(), Arc::new(AtomicBool::new(false)), queued.clone(), 0).unwrap();
        assert!(r.finish("resp_2", kept(5)) && r.get("resp_2", &a) == Some(kept(5)));
        // deleted while it runs: stopped, and its end keeps nothing
        let stop3 = Arc::new(AtomicBool::new(false));
        r.begin("resp_3", a, Client::default(), stop3.clone(), queued.clone(), 0).unwrap();
        assert!(r.remove("resp_3", &a) && stop3.load(Ordering::Relaxed) && !r.finish("resp_3", kept(5)) && r.get("resp_3", &a).is_none());
        // the shares: an address's (16) under a key's (64): one address takes 16 of a key's places, others the rest; a key the server did not verify is
        // no key (its caller is its address); an IPv6 client's /64 is one address, an IPv4-mapped one its IPv4 address
        let key = Some([9u8; 32]);
        let at = |a: [u8; 4]| Client { key, address: Some(client_address(IpAddr::from(a))) };
        let stop = || Arc::new(AtomicBool::new(false));
        for i in 0..BACKGROUND_PER_ADDRESS {
            r.begin(&format!("resp_p{i}"), a, at([10, 0, 0, 1]), stop(), queued.clone(), 0).unwrap();
        }
        let refused = r.begin("resp_px", a, at([10, 0, 0, 1]), stop(), queued.clone(), 0).unwrap_err();
        assert!(refused.0 == 429 && refused.1.contains("for this address"), "{refused:?}");
        for i in 0..BACKGROUND_PER_KEY - BACKGROUND_PER_ADDRESS {
            r.begin(&format!("resp_k{i}"), a, at([10, 0, 1, i as u8]), stop(), queued.clone(), 0).unwrap();
        }
        let refused = r.begin("resp_kx", a, at([10, 0, 2, 1]), stop(), queued.clone(), 0).unwrap_err();
        assert!(refused.0 == 429 && refused.1.contains("for this key"), "{refused:?}");
        // (no verified key: the address alone; the same /64 is one address, and a mapped IPv4 address its IPv4 one)
        let v6 = |last: u16| Client { key: None, address: Some(client_address(IpAddr::from([0x2001, 0xdb8, 0, 1, 0, 0, 0, last]))) };
        for i in 0..BACKGROUND_PER_ADDRESS {
            r.begin(&format!("resp_v{i}"), b, v6(i as u16 + 1), stop(), queued.clone(), 0).unwrap();
        }
        assert_eq!(r.begin("resp_vx", b, v6(999), stop(), queued.clone(), 0).unwrap_err().0, 429, "another address of the same /64");
        let mapped = Client { key: None, address: Some(client_address(IpAddr::from([0, 0, 0, 0, 0, 0xffff, 0x0a00, 0x0001]))) };
        assert_eq!(mapped.address, Some(IpAddr::from([10, 0, 0, 1])));
        assert_eq!(r.begin("resp_m", b, mapped, stop(), queued, 0).unwrap_err().0, 429, "10.0.0.1 has its 16 already");
    }

    /// The bytes of a response that runs count toward the bound of bytes from its start: a finished one gives its room, and where the running ones alone
    /// would pass the bound a new one is refused (503) and a finished one is not kept. Every way out of the running ones gives its bytes back (its update
    /// as it stands, its end, its cancel, its delete), so the count goes back to what the finished ones hold. A bound never lets go of one that runs: the
    /// finished ones go for count and for idle time, and the running one is found, and kept as it ends.
    #[test]
    fn a_running_response_counts_toward_the_bound_of_bytes_and_gives_it_back_at_every_way_out() {
        let (a, b) = ([1u8; 32], [2u8; 32]);
        let r = Responses::default();
        r.set_bounds(Bounds { count: 8, bytes: 1000, idle: None });
        let run = |n: usize| Kept { body: "q".repeat(n).into(), input: "[]".into(), turns: "".into() };
        let stop = || Arc::new(AtomicBool::new(false));
        // (sizes: a finished response of `kept(300)` 310 bytes with its id, a running one of `run(300)` 308)
        assert!(r.put("resp_f", a, kept(300)));
        r.begin("resp_1", a, Client::default(), stop(), run(300), 0).unwrap();
        r.begin("resp_2", a, Client::default(), stop(), run(300), 0).unwrap();
        r.begin("resp_3", a, Client::default(), stop(), run(300), 0).unwrap();
        assert_eq!((r.why_gone("resp_f", &a), r.figures().bytes), (Some(Gone::Room), 3 * 308), "the finished one gave its room");
        let refused = r.begin("resp_4", b, Client::default(), stop(), run(300), 0).unwrap_err();
        assert!(refused.0 == 503 && refused.1.contains("--responses-store-bytes"), "{refused:?}");
        assert!(!r.put("resp_g", a, kept(200)), "no room for a finished one either");
        assert_eq!(r.figures().bytes, 3 * 308);
        r.update("resp_1", "q".repeat(310));
        assert_eq!(r.figures().bytes, 3 * 308 + 10);
        assert!(r.finish("resp_1", kept(100)));
        assert_eq!(r.figures().bytes, 2 * 308 + 110);
        assert!(matches!(r.cancel("resp_2", &a, |was| was.to_string()), Cancel::Cancelled(_)));
        assert_eq!(r.figures().bytes, 308 + 110 + 308);
        assert!(r.remove("resp_3", &a));
        assert_eq!((r.figures().bytes, r.figures().running), (110 + 308, 0), "the running ones' bytes all given back");
        // (a run whose thread unwound: taken out, its bytes given back, nothing kept; and after an end, abandoning is nothing)
        r.begin("resp_5", a, Client::default(), stop(), run(300), 200).unwrap();
        assert_eq!(r.figures().bytes, 110 + 308 + 308 + 200, "what its run holds beside it counts too");
        assert_eq!(r.begin("resp_6", a, Client::default(), stop(), run(10), 2000).unwrap_err().0, 503, "a request whose run would hold past the bound");
        assert!(!r.put("resp_h", a, kept(600)), "nor a finished one the running ones leave no room for");
        assert_eq!(r.figures().kept, 2, "and nothing was let go for either");
        r.abandon("resp_5");
        r.abandon("resp_1");
        assert_eq!((r.figures().bytes, r.figures().running, r.get("resp_5", &a)), (110 + 308, 0, None));
        r.begin("resp_4", b, Client::default(), stop(), run(300), 0).unwrap();
        r.set_bounds(Bounds { count: 1, bytes: 1000, idle: Some(Duration::ZERO) });
        assert!(r.get("resp_4", &b).is_some() && r.figures().kept == 0, "the finished ones go, the running one stays");
        assert!(r.finish("resp_4", kept(50)));
        assert_eq!(r.figures(), Figures { kept: 1, bytes: 60, running: 0, idle: 1, room: 2 });
    }
}
