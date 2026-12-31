//! Recurrent states kept at block boundaries, by the name of the block that ends there (R4c, #142). A model with recurrent layers (Gated DeltaNet, Mamba-2) carries
//! the whole of a sequence's past in its states, which are what they are after its last token: a later request that begins as this sequence did can go on from a
//! place only where the states as they were there were kept. Every `every` tokens of a prompt (a multiple of a block), the states are copied into a pool of fixed
//! size, under the name of the block ending there (`kv::block_hash`: of its tokens and all before them, in the request's scope); the scheduler ends a prompt's pieces
//! on those boundaries (`ModelStep::snap_every`), so the copy is the states at that token exactly. A request then finds the newest boundary of its start where the
//! states were kept and every block of the attention layers up to it is held by name (`hit`): it takes those blocks and the states, and runs from there.
//!
//! The pool is a fixed number of copies made at load (`count`), so what the cache holds is known before the first request; the least recently used is written over.
//! A copy is kept with the block (group 0's) that held its name when it was made: if that block has gone and another holds the name now, the copy is another run's and
//! is not given with that run's blocks (`fresh`).
//!
//! A place near the end of each question is kept beside the boundaries (`ModelStep::keep_question`). A template leaves the reasoning of an answered question out of the next
//! prompt, so that prompt goes on from the end of the last question and no later; an agent's work on a question passes more boundaries than the pool has copies. So
//! the copies at questions' ends are written over by one another, once they are half of the pool, and never by a boundary's.
//!
//! So are some of a prompt's first boundaries (`Kind::of`), once they are a quarter of it: a system prompt with its tools ends among them, which other chats begin with, and the same chat once a
//! summary has taken the place of its history, long after its later boundaries have filled the pool. (With the host tier on, what is written over here is found there.)

use crate::dev::Buf;
use crate::ffi::Result;

/// The memory the pool takes by default (GLYD_ENGINE_STATE_SNAP_MB), the most copies it holds, and the fewest that is worth a pool.
const BUDGET_MB: usize = 512;
const MOST: usize = 16;
const LEAST: usize = 2;

/// How many copies of a sequence's states of `bytes` the pool holds: as many as GLYD_ENGINE_STATE_SNAP_MB megabytes of memory take (512 by default), at most 16; 0
/// (no pool) where that is fewer than 2, or the model has no state. The loader and the planner both size the pool by this.
pub fn count(bytes: usize) -> usize {
    let mb = crate::tune!("GLYD_ENGINE_STATE_SNAP_MB").and_then(|v| v.parse().ok()).unwrap_or(BUDGET_MB);
    count_of(bytes, mb)
}

/// The copies the pool holds where `most` are wanted and `room` fit: 0 (no pool) where that is fewer than are worth one.
pub(crate) fn fewer(most: usize, room: u64) -> usize {
    let n = most.min(usize::try_from(room).unwrap_or(usize::MAX));
    if n < LEAST {
        0
    } else {
        n
    }
}

fn count_of(bytes: usize, mb: usize) -> usize {
    if bytes == 0 {
        return 0;
    }
    let n = ((mb << 20) / bytes).min(MOST);
    if n < LEAST {
        0
    } else {
        n
    }
}

/// The boundaries' spacing for a step of `chunk` prompt tokens: GLYD_ENGINE_STATE_EVERY tokens where set, else the chunk; a multiple of `block` (rounded down), and
/// at least one block.
pub fn every(chunk: usize, block: usize) -> usize {
    let want = crate::tune!("GLYD_ENGINE_STATE_EVERY").and_then(|v| v.parse().ok()).unwrap_or(chunk);
    (want / block).max(1) * block
}

/// The last of a prompt's boundaries that may be its start's: the first, the second, the fourth and so on to it, so that of a start that ends between two of them half is found at least.
const STARTS: usize = 16;

/// What the states of a copy are after.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Kind {
    #[default]
    Boundary,
    /// A question's end.
    End,
    /// One of a prompt's first boundaries, each twice as far as the one before.
    Start,
}

impl Kind {
    /// Of the boundary `at`, where there is one every `every` tokens.
    pub(crate) fn of(at: usize, every: usize) -> Kind {
        match at / every.max(1) {
            n if n.is_power_of_two() && n <= STARTS => Kind::Start,
            _ => Kind::Boundary,
        }
    }

    /// How many of `n` copies are of this kind before one of them is written over for another of it; none: it has no places of its own.
    fn most(self, n: usize) -> Option<usize> {
        match self {
            Kind::Boundary => None,
            Kind::End => Some((n / 2).max(1)),
            Kind::Start => Some(n / 4).filter(|&n| n > 0),
        }
    }
}

/// Which copy to keep a name's states in, and which copy holds a name's: the least recently used is written over.
#[derive(Debug, Default)]
pub(crate) struct Lru {
    keys: Vec<u128>,
    /// Group 0's block that held the name when the copy was made.
    blocks: Vec<u32>,
    used: Vec<u64>,
    kinds: Vec<Kind>,
    /// Whether the host tier has each copy, with the block it ends (src/dynamic/kvhost.rs).
    sent: Vec<std::cell::Cell<bool>>,
    tick: u64,
}

impl Lru {
    pub(crate) fn new(n: usize) -> Lru {
        Lru { keys: vec![0; n], blocks: vec![0; n], used: vec![0; n], kinds: vec![Kind::Boundary; n], sent: vec![Default::default(); n], tick: 0 }
    }

    /// The copy that holds `key`'s states, made when `block` held its name (and so still that run's).
    pub(crate) fn find(&self, key: u128, block: u32) -> Option<usize> {
        (key != 0).then(|| self.keys.iter().zip(&self.blocks).position(|(&k, &b)| k == key && b == block)).flatten()
    }

    /// The copy to write `key`'s states into, made while `block` holds the name: None where a copy of this run's is kept already (the first stays); else a copy that
    /// held the name for another block (another run's, gone), an empty one, or the least recently used of its kind (`next_for`).
    pub(crate) fn place(&mut self, key: u128, block: u32, kind: Kind) -> Option<usize> {
        if key == 0 || self.keys.is_empty() || self.find(key, block).is_some() {
            return None;
        }
        let i = self.next_for(key, kind)?;
        (self.keys[i], self.blocks[i], self.kinds[i]) = (key, block, kind);
        self.sent[i].set(false);
        self.touch(i);
        Some(i)
    }

    /// The copy that one for `key` is written over (`place`): one of the name's, a free one, or the least recently used, of its own kind where there are as many of it as may be (`Kind::most`),
    /// else of the boundaries', and with none of those any.
    fn next_for(&self, key: u128, kind: Kind) -> Option<usize> {
        let held = |key: u128| self.keys.iter().position(|&k| k == key);
        let of = if self.full(kind) { kind } else { Kind::Boundary };
        let oldest = |of: Option<Kind>| (0..self.keys.len()).filter(|&i| of.is_none_or(|k| self.kinds[i] == k)).min_by_key(|&i| self.used[i]);
        held(key).or_else(|| held(0)).or_else(|| oldest(Some(of))).or_else(|| oldest(None))
    }

    /// Whether as many copies are of `kind` as may be.
    fn full(&self, kind: Kind) -> bool {
        kind.most(self.keys.len()).is_some_and(|most| self.kinds.iter().filter(|&&k| k == kind).count() >= most)
    }

    /// The copy at `i` is of a question's end too, where the questions have a copy left to take; used now either way.
    pub(crate) fn ends(&mut self, i: usize) {
        if self.kinds[i] == Kind::Boundary && !self.full(Kind::End) {
            self.kinds[i] = Kind::End;
        }
        self.touch(i);
    }

    /// The name whose copy one for `key` would be written over, where the host does not have it.
    pub(crate) fn leaves(&self, key: u128, kind: Kind) -> Option<u128> {
        self.next_for(key, kind).filter(|&i| !self.sent[i].get()).map(|i| self.keys[i]).filter(|&k| k != 0 && k != key)
    }

    /// The names of the copies the host does not have, the next to be written over first.
    pub(crate) fn unsent(&self) -> Vec<u128> {
        let mut of: Vec<usize> = (0..self.keys.len()).filter(|&i| self.keys[i] != 0 && !self.sent[i].get()).collect();
        of.sort_by_key(|&i| self.used[i]);
        of.into_iter().map(|i| self.keys[i]).collect()
    }

    /// The host has copy `i`, or is sent it before anything writes it over.
    pub(crate) fn sent(&self, i: usize) {
        self.sent[i].set(true);
    }

    /// The copy to write `key`'s states into as they come from the host with the bytes of `block`, which has no name until all of it is there: one kept for the
    /// same name and block is of the time before the block was someone else's, or of a copy back that failed, and is written over. None: there is no copy.
    pub(crate) fn renew(&mut self, key: u128, block: u32) -> Option<usize> {
        if let Some(i) = self.find(key, block) {
            self.touch(i);
            return Some(i);
        }
        self.place(key, block, Kind::Boundary)
    }

    /// Copy `i` holds no one's states: what `place` gave it for did not all come (a copy that failed).
    pub(crate) fn let_go(&mut self, i: usize) {
        (self.keys[i], self.blocks[i], self.used[i], self.kinds[i]) = (0, 0, 0, Kind::Boundary);
        self.sent[i].set(false);
    }

    /// Every copy no one's.
    pub(crate) fn let_go_all(&mut self) {
        (0..self.keys.len()).for_each(|i| self.let_go(i));
    }

    pub(crate) fn touch(&mut self, i: usize) {
        self.tick += 1;
        self.used[i] = self.tick;
    }
}

/// The pool: the index and its copies, one buffer a state each.
pub(crate) struct Snaps {
    /// The boundaries' spacing in tokens (0: no pool).
    pub every: usize,
    pub lru: Lru,
    pub bufs: Vec<Vec<Buf>>,
}

impl Snaps {
    pub(crate) fn none() -> Snaps {
        Snaps { every: 0, lru: Lru::default(), bufs: Vec::new() }
    }

    /// `n` copies of states of the sizes `bytes`, at boundaries every `every` tokens.
    pub(crate) fn new(n: usize, bytes: &[usize], every: usize) -> Result<Snaps> {
        Ok(Snaps { every, lru: Lru::new(n), bufs: copies(n, bytes)? })
    }
}

/// `n` copies of a sequence's states, of the sizes `bytes`, all in one allocation (`Buf::zeroed_parts`).
pub(crate) fn copies(n: usize, bytes: &[usize]) -> Result<Vec<Vec<Buf>>> {
    let mut parts = Buf::zeroed_parts(&bytes.repeat(n))?.into_iter();
    Ok((0..n).map(|_| parts.by_ref().take(bytes.len()).collect()).collect())
}

/// The longest start of a prompt whose full blocks are named `keys` (in order) that a step can go on from with kept states: the most tokens j * `block`, at a
/// boundary or a question's end, such that the states after block j - 1 are kept (`kept(j)`) and the attention layers' blocks the step there reads are held by name
/// (`fit(j)`, the blocks `Pages::fit` finds among the first j names, is j). 0: none, or no states are kept (`every` 0).
pub(crate) fn hit(keys: &[u128], every: usize, block: usize, kept: impl Fn(usize) -> bool, fit: impl Fn(usize) -> usize) -> usize {
    if every == 0 || every % block != 0 {
        return 0;
    }
    (1..=keys.len()).rev().find(|&j| kept(j) && fit(j) == j).map_or(0, |j| j * block)
}

#[cfg(test)]
mod tests {
    use super::Kind::{Boundary, End, Start};
    use super::*;

    /// Where a plan has room for fewer copies the pool has as many as fit, and none under two.
    #[test]
    fn a_pool_with_less_room_has_fewer_copies_and_none_under_two() {
        assert_eq!([0, 1, 2, 9, 16, 40].map(|room| fewer(16, room)), [0, 0, 2, 9, 16, 16]);
        assert_eq!((fewer(0, 9), fewer(5, u64::MAX)), (0, 5));
    }

    /// The pool takes the budget's worth of copies, at most 16, and none where fewer than 2 fit or the model has no state.
    #[test]
    fn the_pool_is_sized_by_its_budget() {
        assert_eq!(count_of(48 << 20, 512), 10);
        assert_eq!(count_of(144 << 20, 512), 3);
        assert_eq!(count_of(300 << 20, 512), 0);
        assert_eq!(count_of(1 << 20, 512), 16);
        assert_eq!(count_of(0, 512), 0);
    }

    /// A name's copy is found while the block it was made with holds the name; the first copy of a run stays; a run's copy whose block has gone is written over by the
    /// next run's; with every copy taken, the least recently used is.
    #[test]
    fn copies_are_kept_by_name_and_block_the_oldest_written_over() {
        let mut l = Lru::new(2);
        assert_eq!(l.place(0, 5, Boundary), None);
        let a = l.place(11, 5, Boundary).unwrap();
        assert_eq!(l.find(11, 5), Some(a));
        assert_eq!(l.place(11, 5, Boundary), None, "the first copy of the run stays");
        assert_eq!(l.find(11, 6), None, "another block holds the name: not this run's");
        assert_eq!(l.place(11, 6, Boundary), Some(a), "the gone run's copy is written over");
        assert_eq!(l.find(11, 5), None);
        let b = l.place(22, 7, Boundary).unwrap();
        assert_ne!(a, b);
        l.touch(a);
        let c = l.place(33, 8, Boundary).unwrap();
        assert_eq!(c, b, "the least recently used is written over");
        assert_eq!((l.find(22, 7), l.find(11, 6), l.find(33, 8)), (None, Some(a), Some(c)));
    }

    /// A conversation that comes back from the host into the very block it left has its states written into the copy still kept for the two, whether it left
    /// long ago or its last copy back failed; one that comes back into another block has the copy of its name.
    #[test]
    fn a_block_that_comes_back_to_its_place_has_its_states_written_again() {
        let mut l = Lru::new(2);
        let (a, b) = (l.place(11, 5, Boundary).unwrap(), l.place(22, 7, Boundary).unwrap());
        assert_eq!(l.place(11, 5, Boundary), None, "the step's own rule: the first copy of a run stays");
        assert_eq!(l.renew(11, 5), Some(a));
        assert_eq!(l.place(33, 8, Boundary), Some(b), "the one written again is the newest");
        assert_eq!((l.renew(11, 6), l.find(11, 5), l.find(11, 6)), (Some(a), None, Some(a)));
        assert_eq!((l.renew(0, 5), Lru::new(0).renew(11, 5)), (None, None));
    }

    /// A copy that failed as it was filled is not found by the name it was for, and is the next to be written.
    #[test]
    fn a_copy_that_was_not_filled_is_no_ones() {
        let mut l = Lru::new(2);
        let (a, b) = (l.place(11, 5, Boundary).unwrap(), l.place(22, 7, Boundary).unwrap());
        l.let_go(b);
        assert_eq!((l.find(22, 7), l.find(11, 5)), (None, Some(a)));
        assert_eq!(l.place(22, 7, Boundary), Some(b), "asked again, it is filled again");
    }

    /// The copies the host has yet to be sent are told the next to be written over first, and the one a new copy would be written over is told until it is sent; a copy
    /// made anew is to be sent again.
    #[test]
    fn a_copy_the_host_does_not_have_is_told_before_it_is_written_over() {
        let mut l = Lru::new(2);
        assert_eq!((l.leaves(11, Boundary), l.unsent()), (None, vec![]));
        let (a, b) = (l.place(11, 5, Boundary).unwrap(), l.place(22, 7, Boundary).unwrap());
        l.touch(a);
        assert_eq!((l.unsent(), l.leaves(33, Boundary), l.leaves(22, Boundary)), (vec![22, 11], Some(22), None), "one's own copy is not another's to lose");
        l.sent(b);
        assert_eq!((l.unsent(), l.leaves(33, Boundary)), (vec![11], None));
        assert_eq!((l.place(33, 8, Boundary), l.unsent(), l.leaves(44, Boundary)), (Some(b), vec![11, 33], Some(11)));
        l.let_go(a);
        assert_eq!(
            (l.unsent(), l.leaves(44, Boundary), Lru::new(0).leaves(11, Boundary)),
            (vec![33], None, None),
            "a free copy is written before any is written over"
        );
    }

    /// The newest boundary of the start whose states are kept and whose blocks are held; not one past what is held, nor one whose states are not kept.
    #[test]
    fn a_start_is_found_at_the_newest_boundary_kept_and_held() {
        let keys: Vec<u128> = (1..=10).collect();
        // boundaries every 32 tokens of blocks of 16: after 2, 4, 6, 8, 10 blocks
        let kept = |j: usize| matches!(j, 2 | 4 | 8);
        assert_eq!(hit(&keys, 32, 16, kept, |j| j), 8 * 16);
        assert_eq!(hit(&keys, 32, 16, kept, |j| j.min(7)), 4 * 16, "block 8 is not held");
        assert_eq!(hit(&keys, 32, 16, |_| false, |j| j), 0);
        assert_eq!(hit(&keys[..3], 32, 16, kept, |j| j), 2 * 16);
        assert_eq!(hit(&keys, 0, 16, kept, |j| j), 0);
        // (a question that ended after 7 blocks, past the last boundary held)
        assert_eq!(hit(&keys, 32, 16, |j| j == 7 || j == 4, |j| j), 7 * 16);
    }

    /// A chat's start outlives all the boundaries after it, and its questions' ends: the step after a summary begins with it. The starts of other chats write over it, once they are a quarter of the
    /// pool, and nothing else does. A pool of too few copies has no place of its own for one.
    #[test]
    fn a_chats_start_outlives_what_comes_after_it() {
        assert_eq!([256, 512, 768, 1024, 4096, 8192].map(|at| Kind::of(at, 256)), [Start, Start, Boundary, Start, Start, Boundary]);
        let mut l = Lru::new(16);
        for k in 1..=4u128 {
            l.place(k, k as u32, Start).unwrap();
        }
        for k in 5..400u128 {
            l.place(k, k as u32, if k % 10 == 0 { End } else { Boundary }).unwrap();
        }
        let held = |l: &Lru, k: u128| l.find(k, k as u32).is_some();
        assert!((1..=4).all(|k| held(&l, k)));
        assert_eq!((l.kinds.iter().filter(|&&k| k == End).count(), held(&l, 399), held(&l, 390), held(&l, 380)), (8, true, true, true));
        // another chat's: the longest unused of the four goes
        l.touch(l.find(1, 1).unwrap());
        l.place(1001, 1001, Start).unwrap();
        assert_eq!([1, 2, 3, 4, 1001].map(|k| held(&l, k)), [true, false, true, true, true]);
        // (a start that is a question's end too stays a start)
        let i = l.find(1, 1).unwrap();
        l.ends(i);
        assert_eq!(l.kinds[i], Start);
        let mut few = Lru::new(3);
        for k in 1..=9u128 {
            few.place(k, k as u32, if k == 1 { Start } else { Boundary }).unwrap();
        }
        assert!(few.find(9, 9).is_some() && few.find(8, 8).is_some());
    }

    /// The end of a question stays through any number of boundaries after it; the questions' own copies are half of the pool at most, the newest of them; a boundary that
    /// is a question's end is kept as one.
    #[test]
    fn a_questions_end_outlives_the_boundaries_after_it() {
        for n in [2, 3, 16] {
            let mut l = Lru::new(n);
            l.place(1, 1, End).unwrap();
            for k in 100..200 {
                l.place(k, k as u32, Boundary).unwrap();
            }
            assert!(l.find(1, 1).is_some() && l.find(199, 199).is_some(), "of {n}");
            for k in 2..40 {
                l.place(k, k as u32, End).unwrap();
            }
            let held = (1..40).filter(|&k| l.find(k, k as u32).is_some()).collect::<Vec<u128>>();
            assert_eq!(held, (40 - (n as u128 / 2).max(1)..40).collect::<Vec<_>>(), "of {n}");
            assert!(l.find(199, 199).is_some(), "a boundary's copy is left");
        }
        let mut l = Lru::new(4);
        let i = l.place(7, 7, Boundary).unwrap();
        l.ends(i);
        for k in 100..120 {
            l.place(k, k as u32, Boundary).unwrap();
        }
        assert_eq!(l.find(7, 7), Some(i));
    }
}
