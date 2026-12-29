//! Where a sequence's recurrent states are while tokens guessed to follow it ride in the scheduler's steps (`sched::Row::drafts`).
//!
//! A ring can be cut back: the rows past the kept ones are written over. A recurrent state cannot: it is what it is after its last token. So each guessed row of a step writes the states after
//! it to a place of its own (the rows' state table says from where to where, kernels/causal_conv.h `RowStates`), and once the model's own tokens say how many of the guesses are kept, the place
//! after the last kept one is where the sequence's states are from then on. Nothing is copied and nothing is run again.
//!
//! A place is a whole sequence's states. The engine makes some beside the sequences' own buffers (home), as many as a step may have guessed rows (`count`). A sequence whose states are in one has its home
//! free, which its next guesses take first, so that a step of as many guessed rows as there are places always finds them, once the sequences that guess nothing are home (`Places::step`).
use crate::dev::Buf;
use crate::ffi::Result;

/// The most places prompt lookup takes: a step's guessed rows beside its sequences' own (`rows::EXACT_ROWS`).
pub(super) const MOST: usize = 15;
/// The share of the pools' room the places take at most, one part in so many.
pub(crate) const SHARE: usize = 8;

/// How many places the engine makes for a model whose sequence's states are `bytes`, of the `room` bytes its pools of keys and values are planned: an eighth of it at most, so that a small GPU keeps
/// its room for tokens and a large one guesses more, and no more than `most`, the guessed rows a step can have. A plan that counted them says how many (`planned`). A development build's
/// GLYD_ENGINE_GUESS_PLACES says how many, to `most`. 0: no guessed token rides in a step of this model's.
pub(super) fn count(bytes: usize, room: usize, most: usize, planned: Option<usize>) -> usize {
    if bytes == 0 {
        return 0;
    }
    crate::tune!("GLYD_ENGINE_GUESS_PLACES").and_then(|v| v.parse().ok()).or(planned).unwrap_or(room / SHARE / bytes).min(most)
}

/// A place: one of the pool's, or None, the sequence's own buffers.
pub(super) type Place = Option<usize>;

/// Which place holds which sequence's states.
#[derive(Default)]
pub(super) struct Places {
    /// The pool's buffers: a place's states, one each.
    pub bufs: Vec<Vec<Buf>>,
    n: usize,
    /// Each sequence's place now, and the rows of its last step with guesses: the tokens the sequence has after each row, and the place that row's states are in (the first its own token's).
    at: Vec<Place>,
    rows: Vec<Vec<(usize, Place)>>,
    /// A development build's planted mistake (GLYD_ENGINE_GUESSED_STATES=refused), which the checks have to see: a sequence goes on from the states after the first guess that it did not keep.
    refused: bool,
}

impl Places {
    /// `n` places of a sequence's states of the sizes `bytes`, for `slots` sequences.
    pub fn new(n: usize, slots: usize, bytes: &[usize]) -> Result<Places> {
        let refused = crate::tune!("GLYD_ENGINE_GUESSED_STATES").is_some_and(|v| v == "refused");
        Ok(Places { bufs: super::snaps::copies(n, bytes)?, refused, ..Places::empty(n, slots) })
    }

    fn empty(n: usize, slots: usize) -> Places {
        Places { bufs: Vec::new(), n, at: vec![None; slots], rows: vec![Vec::new(); slots], refused: false }
    }

    /// A sequence goes on from the states after the first guess that it did not keep from now on, or from its own: for checks.
    #[cfg(feature = "dev")]
    pub fn plant_refused(&mut self, on: bool) {
        self.refused = on;
    }

    /// The guessed rows a step may have.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Where the states of the sequence in `slot` are.
    pub fn at(&self, slot: usize) -> Place {
        self.at.get(slot).copied().flatten()
    }

    /// Where they were after its first `n` tokens: now, or after a row of its last step that is still held (`step`); None: held nowhere.
    pub fn after(&self, slot: usize, n: usize) -> Option<Place> {
        self.rows.get(slot)?.iter().find(|r| r.0 == n).map(|r| r.1)
    }

    /// No row of the last step with guesses is held any more: a step without them runs, which goes on from where each sequence's states are.
    pub fn moved_on(&mut self) {
        self.rows.iter_mut().for_each(Vec::clear);
    }

    /// The states of the sequence in `slot` go home: the place to copy them from, none where they are there. Its place is free once the copy is queued.
    pub fn home(&mut self, slot: usize) -> Place {
        if let Some(r) = self.rows.get_mut(slot) {
            r.clear();
        }
        self.at.get_mut(slot).and_then(Option::take)
    }

    /// Places for a step's guessed rows: `asks` each a sequence, its tokens before the step and its guessed rows (at least one). A place a guessed row, in the rows' order; and the sequences to send
    /// home first, with the places they are in (`home`), where the free ones are too few. None where there are not as many places as guessed rows.
    pub fn step(&mut self, asks: &[(usize, usize, usize)]) -> Option<(Vec<(usize, usize)>, Vec<Vec<Place>>)> {
        if asks.iter().map(|a| a.2).sum::<usize>() > self.n {
            return None;
        }
        self.moved_on();
        let mut held = vec![false; self.n];
        self.at.iter().flatten().for_each(|&p| held[p] = true);
        // (a sequence away from home has its home for one of its guesses)
        let need: usize = asks.iter().map(|&(s, _, k)| k - self.at[s].is_some() as usize).sum();
        let mut home = Vec::new();
        let mut free = held.iter().filter(|h| !**h).count();
        for s in 0..self.at.len() {
            if free >= need {
                break;
            }
            if let Some(p) = self.at[s].filter(|_| !asks.iter().any(|a| a.0 == s)) {
                self.at[s] = None;
                held[p] = false;
                free += 1;
                home.push((s, p));
            }
        }
        let mut left = (0..self.n).filter(|&p| !held[p]);
        let mut out = Vec::with_capacity(asks.len());
        for &(s, n, k) in asks {
            let own = self.at[s];
            let mut to: Vec<Place> = Vec::with_capacity(k);
            if own.is_some() {
                to.push(None);
            }
            while to.len() < k {
                to.push(Some(left.next()?));
            }
            self.rows[s] = std::iter::once((n + 1, own)).chain(to.iter().enumerate().map(|(i, &p)| (n + 2 + i, p))).collect();
            // (the step's last row's, until `keep` says fewer were kept: the sequence has all the step's tokens)
            self.at[s] = to[k - 1];
            out.push(to);
        }
        Some((home, out))
    }

    /// The sequence in `slot` has its first `n` tokens and no more: its states are the ones after them. False where they are held nowhere.
    pub fn keep(&mut self, slot: usize, n: usize) -> bool {
        let Some(kept) = self.after(slot, n) else { return false };
        self.at[slot] = self.after(slot, n + 1).filter(|_| self.refused).unwrap_or(kept);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether no two sequences' states are in one place, nor in one a row of the step still holds for another.
    fn apart(p: &Places) -> bool {
        let mut seen = std::collections::BTreeSet::new();
        p.at.iter().flatten().all(|&x| x < p.n && seen.insert(x))
    }

    /// As many places as an eighth of the pools' room holds, at most the guessed rows a step can have; none for a model without states or with states larger than that.
    #[test]
    fn the_places_are_as_many_as_their_share_of_the_room_holds() {
        const MB: usize = 1 << 20;
        let of = |bytes, room| count(bytes, room, MOST, None);
        assert_eq!((of(0, 4096 * MB), of(MB, 4096 * MB), of(150 * MB, 4096 * MB), of(600 * MB, 4096 * MB)), (0, MOST, 3, 0));
        assert_eq!((of(150 * MB, 24 << 30), count(150 * MB, 24 << 30, 48, None), count(50 * MB, 24 << 30, 48, None)), (MOST, 20, 48));
        // (a plan that counted them)
        assert_eq!((count(150 * MB, 24 << 30, 48, Some(7)), count(150 * MB, 1 << 30, 4, Some(7))), (7, 4));
    }

    /// A step's guesses each have a place, none another's; the states are the last kept row's, whichever it is, and a boundary among the rows finds the states there.
    #[test]
    fn the_states_are_those_after_the_last_token_kept() {
        let mut p = Places::empty(4, 3);
        let (home, to) = p.step(&[(0, 10, 2), (2, 7, 1)]).unwrap();
        assert!(home.is_empty());
        assert_eq!(to, [vec![Some(0), Some(1)], vec![Some(2)]]);
        // (all kept: where the last row left them)
        assert_eq!((p.at(0), p.at(1), p.at(2)), (Some(1), None, Some(2)));
        assert_eq!((p.after(0, 11), p.after(0, 12), p.after(0, 13), p.after(0, 14)), (Some(None), Some(Some(0)), Some(Some(1)), None));
        // (the first guess of sequence 0 kept, none of sequence 2's: at home, where its own token's row wrote them)
        assert!(p.keep(0, 12) && p.keep(2, 8) && !p.keep(1, 5));
        assert_eq!((p.at(0), p.at(2)), (Some(0), None));
        assert!(apart(&p));
        // (planted: the states after the first guess that was not kept, where there is one)
        let mut wrong = Places { refused: true, ..Places::empty(4, 3) };
        assert!(wrong.step(&[(0, 10, 2), (2, 7, 1)]).is_some() && wrong.keep(0, 12) && wrong.keep(2, 9));
        assert_eq!((wrong.at(0), wrong.at(2)), (Some(1), Some(2)));
        // (away from home: home is its first guess's)
        let (home, to) = p.step(&[(0, 12, 3)]).unwrap();
        assert!(home.is_empty());
        assert_eq!(to, [vec![None, Some(1), Some(2)]]);
        assert!(p.keep(0, 13));
        assert_eq!(p.at(0), Some(0), "none kept: where they were");
        assert!(p.step(&[(0, 13, 3)]).is_some() && p.keep(0, 15));
        assert_eq!(p.at(0), None, "the first guess kept: home");
        assert_eq!((p.home(0), p.home(1)), (None, None));
    }

    /// A step of as many guessed rows as there are places always has them: the sequences that guess nothing go home for it.
    #[test]
    fn a_step_finds_every_place_there_is() {
        let mut p = Places::empty(3, 4);
        assert!(p.step(&[(0, 5, 1), (1, 5, 1), (2, 5, 1)]).is_some());
        assert_eq!((p.at(0), p.at(1), p.at(2)), (Some(0), Some(1), Some(2)));
        assert!(p.step(&[(3, 9, 4)]).is_none(), "more rows than places");
        let (home, to) = p.step(&[(3, 9, 3)]).unwrap();
        assert_eq!(home, [(0, 0), (1, 1), (2, 2)]);
        assert_eq!(to, [vec![Some(0), Some(1), Some(2)]]);
        assert_eq!((p.at(0), p.at(3)), (None, Some(2)));
        // (one that guesses beside them has its home for its first: only as many go home as are needed)
        assert!(p.keep(3, 10) && p.step(&[(0, 5, 1), (1, 5, 1)]).is_some());
        let (home, to) = p.step(&[(0, 7, 2)]).unwrap();
        assert!(home.is_empty(), "a place is free yet");
        assert_eq!(to, [vec![None, Some(2)]]);
        assert!(apart(&p));
    }

    /// Any steps, any guesses kept: no two sequences' states are ever in one place, and a step that asks no more than the places is never refused.
    #[test]
    fn no_place_is_ever_two_sequences() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut roll = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let (n, slots) = (5, 6);
        let mut p = Places::empty(n, slots);
        let mut len = vec![3usize; slots];
        for _ in 0..4000 {
            let (mut left, mut asks) = (n, Vec::new());
            for (s, &at) in len.iter().enumerate() {
                let k = roll(4).min(left);
                if k > 0 {
                    asks.push((s, at, k));
                    left -= k;
                }
            }
            let before: Vec<Place> = (0..slots).map(|s| p.at(s)).collect();
            let (home, to) = p.step(&asks).expect("no more rows than places");
            assert!(home.iter().all(|h| before[h.0] == Some(h.1) && asks.iter().all(|a| a.0 != h.0)));
            // (each row writes where no other sequence's states are, nor another row's)
            let mut wrote = std::collections::BTreeSet::new();
            for (a, to) in asks.iter().zip(&to) {
                assert_eq!(to.len(), a.2);
                for t in to {
                    assert!(*t != before[a.0], "over the states the step reads");
                    if let Some(t) = t {
                        assert!(wrote.insert(*t));
                    }
                }
            }
            assert!((0..slots).filter(|s| asks.iter().all(|a| a.0 != *s)).all(|s| p.at(s).is_none_or(|q| !wrote.contains(&q))));
            for &(s, at, k) in &asks {
                len[s] = at + 1 + roll(k + 1);
                assert!(p.keep(s, len[s]));
            }
            assert!(apart(&p));
            if roll(5) == 0 {
                p.home(roll(slots));
            }
        }
    }
}
