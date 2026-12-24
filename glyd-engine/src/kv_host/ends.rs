//! The ends of conversations in the host tier: what a model with recurrent states goes on from, kept where no block's name finds it.
//!
//! Such a model carries a sequence's whole past in its states, and they are kept by a block's name only at boundaries a prompt pass apart (src/dynamic/snaps.rs). A conversation
//! shorter than that has none, so once its slot went to another its next turn ran from its first token, however many of its blocks the tier held. So a finished sequence
//! that gives its slot up leaves its end here: the states after its last token, with its last block where that is not full. Its full blocks come by name as ever.
//!
//! What an end is found by. Its place is the name of the last full block before it, which is of every token up to there and of the request's scope
//! (`kv::block_root`); the tokens past that block are kept as they are and compared one by one. So a prompt finds an end where it begins with every token of it, and one
//! that parts from it inside the last block does not. Its own name (`End::key`) is of another construction than a block's, so neither is ever found in the other's place.
//!
//! A conversation has one end, its newest: one put in takes the place of those whose tokens it begins with. Two conversations that share a start and then part each keep theirs.
//! An end counts to the store's bytes as a block does, is held on to by the blocks before it as a block after them is, and is let go first of them.

use super::{Entry, HostBlock, HostPages, Part};
use crate::kv::{block_names, PAGE};
use std::sync::Arc;

/// The end of a sequence: all its tokens in their scope, the names of its full blocks, and its own.
#[derive(Clone, Debug)]
pub struct End {
    pub key: u128,
    root: u128,
    names: Vec<u128>,
    tokens: Vec<u32>,
}

impl End {
    /// The end of a sequence of `tokens` in the scope whose chains begin at `root` (`kv::block_root`).
    pub fn of(root: u128, tokens: Vec<u32>) -> End {
        let names = block_names(root, &tokens);
        let key = name(names.last().copied().unwrap_or(root), &tokens[names.len() * PAGE..]);
        End { key, root, names, tokens }
    }

    /// The tokens it is after.
    pub fn after(&self) -> usize {
        self.tokens.len()
    }

    /// Whether a prompt that begins with `head`, in the scope of `root`, goes on from it.
    pub fn begins(&self, root: u128, head: &[u32]) -> bool {
        self.root == root && head.starts_with(&self.tokens)
    }

    /// The name of the last full block before it (its scope's root where it has none), and its tokens past that block.
    fn place(&self) -> (u128, &[u32]) {
        (self.names.last().copied().unwrap_or(self.root), &self.tokens[self.names.len() * PAGE..])
    }
}

/// An end's name: of a label no block's name has (`kv::block_hash`), the name of the block before it, how many tokens are past that and what they are.
fn name(before: u128, past: &[u32]) -> u128 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"glyd-kv-end-1");
    h.update(before.to_le_bytes());
    h.update((past.len() as u32).to_le_bytes());
    past.iter().for_each(|t| h.update(t.to_le_bytes()));
    let d: [u8; 32] = h.finalize().into();
    u128::from_le_bytes(d[..16].try_into().expect("16 bytes"))
}

/// Whether the tokens `rest` after a full block begin with every one of an end's, `past`.
fn begins(rest: &[u32], past: &[u32]) -> bool {
    #[cfg(feature = "dev")]
    if LAST_NOT_READ.get() && !past.is_empty() {
        return rest.len() >= past.len() && rest.starts_with(&past[..past.len() - 1]);
    }
    rest.starts_with(past)
}

#[cfg(feature = "dev")]
thread_local! {
    /// A check's, on the thread its scheduler runs on: the last token of an end is not compared, so that a prompt that parts from it there finds it, which the check must see.
    pub(crate) static LAST_NOT_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// An end the store holds, as a step has it copied back: its name, its block (the last block where it is not full, and the states), and the tokens it is after.
#[derive(Clone, Copy)]
pub struct Held<'a> {
    pub key: u128,
    pub block: &'a HostBlock,
    pub tokens: usize,
}

impl HostPages {
    /// `end` kept with `block`, in the place of the older ends of its conversation, and the blocks before it used now: true where it is stored now, false where it was held already.
    /// Err, why it is refused, as `put`'s (the older ones are gone then all the same: the conversation is past them).
    pub fn put_end(&mut self, end: &End, block: HostBlock) -> Result<bool, String> {
        self.touch(end.key);
        // (the conversation is as young as its end: what is held of it goes after those that ended before)
        end.names.iter().for_each(|&k| self.touch(k));
        if self.contains(end.key) {
            return Ok(false);
        }
        for (k, _) in self.ends_of(end.root, &end.names, &end.tokens) {
            self.remove(k);
        }
        let ((before, past), size) = (end.place(), block.size());
        // (held on to from now on, so that the room made for the end is not its own start's)
        *self.kids.entry(before).or_insert(0) += 1;
        self.change(before, |_| ());
        if let Err(why) = self.room(size, None) {
            self.unheld(before);
            return Err(why);
        }
        self.held += size;
        let depth = end.names.len() as u32;
        let e = Entry {
            block: Arc::new(block),
            parent: Some(before),
            part: Part::Reply,
            depth,
            used: self.clock,
            pinned: false,
            read: false,
            past: Some(past.to_vec()),
        };
        self.map.insert(end.key, e);
        self.change(end.key, |_| ());
        self.ends.entry(before).or_default().push(end.key);
        self.stats.ends_stored += 1;
        self.stats.stored_bytes += size;
        Ok(true)
    }

    /// The ends held that `tokens`, whose full blocks are named `names` in the scope of `root`, begins with every token of: each one's name and how many tokens it is after, the longest
    /// first.
    pub fn ends_of(&self, root: u128, names: &[u128], tokens: &[u32]) -> Vec<(u128, usize)> {
        let mut out = Vec::new();
        if self.ends.is_empty() {
            return out;
        }
        for j in (0..=names.len().min(tokens.len() / PAGE)).rev() {
            let Some(held) = self.ends.get(&j.checked_sub(1).map_or(root, |i| names[i])) else { continue };
            let rest = &tokens[j * PAGE..];
            let past = |k: &u128| self.map.get(k).and_then(|e| e.past.as_ref()).filter(|p| begins(rest, p)).map(|p| (*k, j * PAGE + p.len()));
            let first = out.len();
            out.extend(held.iter().filter_map(past));
            out[first..].sort_unstable_by_key(|x| std::cmp::Reverse(x.1));
        }
        out
    }

    /// The end named `key` given out to be copied back, used now and counted (`HostStats::ends_returned`).
    pub fn take_end(&mut self, key: u128) -> Option<Arc<HostBlock>> {
        self.touch(key);
        let e = self.map.get_mut(&key)?;
        e.read = true;
        self.stats.ends_returned += 1;
        Some(e.block.clone())
    }

    /// The ends held now.
    pub fn ends(&self) -> usize {
        self.ends.values().map(Vec::len).sum()
    }

    /// End `key`, taken out of the store, no longer found after the block named `before`.
    pub(super) fn end_gone(&mut self, key: u128, before: u128) {
        if let Some(v) = self.ends.get_mut(&before) {
            v.retain(|&k| k != key);
            if v.is_empty() {
                self.ends.remove(&before);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Form;
    use super::*;
    use crate::kv::block_root;

    fn block(n: usize) -> HostBlock {
        HostBlock { form: Form::Bf16, bytes: vec![0; n], states: Some(vec![1; 8]) }
    }

    fn toks(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1 + (seed * 7919 + i * 104_729) % 4000).collect()
    }

    /// The longest end of `h` a prompt of `tokens` finds in `scope`: the tokens it is after.
    fn found(h: &HostPages, scope: u64, tokens: &[u32]) -> usize {
        let root = block_root(scope);
        h.ends_of(root, &block_names(root, tokens), tokens).first().map_or(0, |x| x.1)
    }

    /// An end is found by a prompt that begins with every token of it, whichever way its last block is filled, and by no other: not one that parts from it in its last token, nor one that ends
    /// inside it, nor the same tokens in another scope. Its name is no block's.
    #[test]
    fn an_end_is_found_by_every_token_before_it() {
        for n in [33, 40, 47, 48, 64, 79] {
            let mut h = HostPages::new(1 << 20);
            let all = toks(1, 120);
            let end = End::of(block_root(7), all[..n].to_vec());
            assert_eq!(h.put_end(&end, block(10)), Ok(true));
            assert_eq!((found(&h, 7, &all), found(&h, 7, &all[..n]), found(&h, 7, &all[..n - 1])), (n, n, 0), "{n} tokens");
            assert_eq!((found(&h, 8, &all), found(&h, 0, &all)), (0, 0), "another scope");
            for at in [0, n / 2, n - 1] {
                let mut other = all.clone();
                other[at] += 1;
                assert_eq!(found(&h, 7, &other), 0, "{n} tokens, another one at {at}");
            }
            let names = block_names(block_root(7), &all);
            assert!(!names.contains(&end.key) && h.run(&names) == 0 && h.blocks() == 0 && h.ends() == 1);
            assert!(end.begins(block_root(7), &all) && !end.begins(block_root(8), &all) && !end.begins(block_root(7), &all[..n - 1]));
        }
        // (a last block filled up is another end than the same tokens before it was, and neither is the block)
        let of = |n: usize| End::of(block_root(0), toks(1, n)).key;
        assert!(of(47) != of(48) && of(48) != *block_names(block_root(0), &toks(1, 48)).last().unwrap());
    }

    /// A conversation keeps its newest end alone; two that begin alike and part keep one each, and the longest that a prompt begins with is found first.
    #[test]
    fn a_conversation_has_one_end_and_a_fork_has_two() {
        let mut h = HostPages::new(1 << 20);
        let root = block_root(0);
        let start = toks(1, 50);
        let more = |seed: u32| [&start[..], &toks(seed, 30)[..]].concat();
        assert_eq!(h.put_end(&End::of(root, start.clone()), block(10)), Ok(true));
        assert_eq!(h.put_end(&End::of(root, start.clone()), block(10)), Ok(false), "held already");
        for (seed, ends) in [(2, 1), (3, 2)] {
            assert_eq!(h.put_end(&End::of(root, more(seed)), block(10)), Ok(true));
            assert_eq!(h.ends(), ends);
        }
        // (the shared start's own end went with the first that is past it; each of the two is found by its own next turn)
        for seed in [2, 3] {
            assert_eq!(found(&h, 0, &[&more(seed)[..], &[9; 20]].concat()), 80);
        }
        assert_eq!(found(&h, 0, &[&start[..], &[9; 20]].concat()), 0);
        let end = End::of(root, more(2));
        assert_eq!((h.take_end(end.key).map(|b| b.bytes.len()), h.stats.ends_returned, h.held()), (Some(10), 1, 36));
        assert_eq!(h.remove(end.key).map(|b| b.size()), Some(18));
        assert_eq!((h.ends(), h.take_removed(), found(&h, 0, &more(2))), (1, Vec::new(), 0), "an end that goes is told as no block that goes");
    }

    /// The store lets a conversation go from its end back, an old one before a new one, though the old one's blocks came later than the new one's end or not yet; and the room for an end
    /// is not made of its own start.
    #[test]
    fn a_conversation_goes_from_its_end_back_the_oldest_first() {
        let root = block_root(0);
        let (a, b) = (toks(1, 40), toks(2, 40));
        let names = |t: &[u32]| block_names(root, t);
        let mut h = HostPages::new(236);
        let put = |h: &mut HostPages, t: &[u32], upto: usize| {
            let k = names(t);
            for (i, &key) in k.iter().enumerate().take(upto) {
                h.put(key, i.checked_sub(1).map(|p| k[p]), Part::Prompt, HostBlock { form: Form::Bf16, bytes: vec![0; 50], states: None }).unwrap();
            }
        };
        put(&mut h, &a, 2);
        h.tick();
        assert_eq!(h.put_end(&End::of(root, a.clone()), block(10)), Ok(true));
        h.tick();
        // (the second's end comes before its blocks, as it does where they are still on the GPU)
        assert_eq!(h.put_end(&End::of(root, b.clone()), block(10)), Ok(true));
        assert_eq!((h.ends(), h.blocks(), h.held()), (2, 2, 136));
        put(&mut h, &b, 2);
        assert_eq!((h.ends(), h.run(&names(&a)), h.run(&names(&b))), (2, 2, 2));
        // a third: the first conversation's end goes, then its blocks, before anything of the second's
        h.tick();
        assert_eq!(h.put_end(&End::of(root, toks(3, 40)), block(10)), Ok(true));
        assert_eq!((h.ends(), h.run(&names(&a)), h.run(&names(&b)), h.stats.evicted), (2, 2, 2, 0));
        put(&mut h, &toks(3, 40), 2);
        assert_eq!((h.ends(), h.run(&names(&a)), h.run(&names(&b)), h.stats.evicted), (2, 0, 2, 2));
        // (an end larger than the store, or than what can go beside its own start: refused, and nothing is held for it)
        assert!(h.put_end(&End::of(root, toks(4, 40)), block(300)).is_err());
        let mut s = HostPages::new(120);
        put(&mut s, &a, 2);
        assert!(s.put_end(&End::of(root, a.clone()), block(30)).is_err());
        assert_eq!((s.run(&names(&a)), s.ends(), s.held()), (2, 0, 100));
        s.tick();
        put(&mut s, &b, 2);
        assert_eq!((s.run(&names(&a)), s.run(&names(&b))), (0, 2), "the first's blocks can go again");
    }
}
