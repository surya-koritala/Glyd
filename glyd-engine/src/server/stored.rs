//! The Responses API's store of finished responses (OpenAI's `store`, true where a request does not say; vLLM's `VLLM_ENABLE_RESPONSES_API_STORE` and SGLang's
//! `enable_response_store`, which keep them in memory): a response is kept in its model's runtime context under its `resp_` id with its own input items and
//! the turns a request goes on from (`previous_response_id`): the turns it went on from, its input and its output. `GET /v1/responses/{id}`, its `input_items`
//! and `DELETE` read and drop it.
//!
//! Bounded where vLLM's is not (it keeps every response until the process ends): at most `Bounds::count` responses and `Bounds::bytes` of their text, the one
//! used longest ago going first when a new one needs the room, and none kept once it has not been used for `Bounds::idle` (mistral.rs keeps 128 sessions,
//! the least recently used going first, for 30 idle minutes). Held in memory only: a restart forgets them all.
//!
//! A response is found only by a request with the same key as the one that made it (`scope`: the digest of its bearer key, none where it sent none), as a
//! block of the KV cache is found only in its `cache_salt`'s scope; under one key its id, 128 random bits, is what finds it.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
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

/// The defaults: 1,024 responses (a response is one turn of a conversation: mistral.rs's 128 conversations of eight turns), 256 MiB of their text, 30 minutes
/// since one was last used (mistral.rs's idle limit of a session).
pub const COUNT: usize = 1024;
pub const BYTES: usize = 256 << 20;
pub const IDLE: Duration = Duration::from_secs(30 * 60);

impl Default for Bounds {
    fn default() -> Bounds {
        Bounds { count: COUNT, bytes: BYTES, idle: Some(IDLE) }
    }
}

/// A response as it is kept: the scope it is found in, the response object as it was answered, its input items (a JSON array, each with its `id`), and the
/// turns a request that goes on from it begins with (a JSON array of input items).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub body: String,
    pub input: String,
    pub turns: String,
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
        id.len() + self.kept.body.len() + self.kept.input.len() + self.kept.turns.len()
    }
}

struct Store {
    bounds: Bounds,
    by_id: HashMap<String, Entry>,
    /// The ids in the order they were last used, the longest ago first.
    order: BTreeMap<u64, String>,
    held: usize,
    next: u64,
}

impl Store {
    fn drop_id(&mut self, id: &str) -> Option<Entry> {
        let e = self.by_id.remove(id)?;
        self.order.remove(&e.tick);
        self.held -= e.bytes(id);
        Some(e)
    }

    /// The responses not used for the idle bound let go (they are the first in the order of use).
    fn expire(&mut self, now: Instant) {
        let Some(idle) = self.bounds.idle else { return };
        while let Some((_, id)) = self.order.first_key_value() {
            if self.by_id.get(id).is_some_and(|e| now.duration_since(e.used) < idle) {
                break;
            }
            let id = id.clone();
            self.drop_id(&id);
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
}

/// A model's store of responses (`runtime::context::Context::responses`).
pub struct Responses(Mutex<Store>);

impl Default for Responses {
    fn default() -> Responses {
        Responses(Mutex::new(Store { bounds: Bounds::default(), by_id: HashMap::new(), order: BTreeMap::new(), held: 0, next: 0 }))
    }
}

impl Responses {
    fn lock(&self) -> std::sync::MutexGuard<'_, Store> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The operator's bounds (set where the server starts); what is held past them goes, the one used longest ago first.
    pub fn set_bounds(&self, b: Bounds) {
        let mut s = self.lock();
        s.bounds = b;
        while s.by_id.len() > b.count || s.held > b.bytes {
            let Some((_, id)) = s.order.first_key_value().map(|(t, id)| (*t, id.clone())) else { break };
            s.drop_id(&id);
        }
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
        let now = Instant::now();
        let mut s = self.lock();
        let e = Entry { scope, kept, used: now, tick: s.next };
        let size = e.bytes(id);
        if s.bounds.count == 0 || size > s.bounds.bytes {
            return false;
        }
        s.drop_id(id);
        s.expire(now);
        while s.by_id.len() >= s.bounds.count || s.held + size > s.bounds.bytes {
            let Some((_, old)) = s.order.first_key_value().map(|(t, id)| (*t, id.clone())) else { break };
            s.drop_id(&old);
        }
        s.order.insert(e.tick, id.to_string());
        s.next += 1;
        s.held += size;
        s.by_id.insert(id.to_string(), e);
        true
    }

    /// Response `id` where it is kept in `scope`, marked used now. None where it is not, was let go, or is another scope's (the same answer: a caller learns
    /// nothing of another's ids).
    pub fn get(&self, id: &str, scope: &[u8; 32]) -> Option<Kept> {
        let now = Instant::now();
        let mut s = self.lock();
        s.expire(now);
        if s.by_id.get(id).is_none_or(|e| e.scope != *scope) {
            return None;
        }
        s.touch(id, now);
        s.by_id.get(id).map(|e| e.kept.clone())
    }

    /// Response `id` let go where it is kept in `scope`; false where it is not.
    pub fn remove(&self, id: &str, scope: &[u8; 32]) -> bool {
        let mut s = self.lock();
        s.expire(Instant::now());
        if s.by_id.get(id).is_none_or(|e| e.scope != *scope) {
            return false;
        }
        s.drop_id(id).is_some()
    }

    /// The responses kept and the bytes they hold.
    pub fn held(&self) -> (usize, usize) {
        let s = self.lock();
        (s.by_id.len(), s.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(n: usize) -> Kept {
        Kept { body: "b".repeat(n), input: "[]".into(), turns: "[]".into() }
    }

    /// The store's bounds: a response is found in its own scope alone; the one used longest ago goes first for the room of a new one, by count and by bytes;
    /// one larger than the bound of bytes is not kept; an idle bound of nothing lets every response go at the next use; a store of none keeps nothing.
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
        // by bytes: a large one takes the room of both
        assert!(r.put("resp_4", a, kept(900)));
        assert_eq!((r.get("resp_1", &a), r.get("resp_3", &a), r.held().0), (None, None, 1));
        assert!(!r.put("resp_5", a, kept(2000)), "larger than the bound");
        assert!(r.remove("resp_4", &a) && r.get("resp_4", &a).is_none() && r.held() == (0, 0));
        assert!(r.put("resp_6", a, kept(10)));
        r.set_bounds(Bounds { count: 2, bytes: 1000, idle: Some(Duration::ZERO) });
        assert_eq!((r.get("resp_6", &a), r.held()), (None, (0, 0)));
        r.set_bounds(Bounds { count: 0, ..Bounds::default() });
        assert!(!r.on() && !r.put("resp_6", a, kept(1)));
    }
}
