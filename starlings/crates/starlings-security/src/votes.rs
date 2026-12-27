//! Which machine goes on as the coordinator, where several hold what it takes.
//!
//! A machine that no longer hears the coordinator gives its word to one of the standbys, and the
//! one that has the word of most of the machines goes on. Two rules keep this to one coordinator:
//!
//! - A standby says at which epoch it would go on, a number that no other standby ever says. A
//!   machine keeps that number on disk before its word counts, and tells it to the next standby it
//!   gives its word to, which has to name a higher one. Two standbys that each had most of the
//!   machines had one machine in common, so the later one always stands above the earlier, and
//!   the machines take work from the highest they have heard only.
//! - A machine's word is with one standby at a time: another gets it once the first said that it
//!   no longer counts it, or can no longer do so. So at one moment at most one of them has most of
//!   the words.
//!
//! No machine makes a number up. Each that a standby offers or a coordinator runs at has a proof
//! under a key that only those have who hold the coordinator's keys. The machines keep it and show
//! it with the number, and what would raise a standby's own number, or stop a coordinator, without
//! one counts for nothing.
//!
//! A coordinator that was silent for a moment may be heard again by most of the machines while the
//! standby they gave their word to goes on without them. That one gives nobody a plan before most
//! of the machines follow it, and stands by again where they do not in `follow`.
//!
//! And one keeps what the coordinator knew: it numbers its copies, tells every machine the newest
//! that a standby has confirmed, and no machine's word counts for a standby with an older one. A
//! machine that was revoked does not come back with a takeover.
//!
//! No clock is read here: each call is told the time.
use crate::{Error, Result};
use ring::{hkdf, hmac};
use serde::{Deserialize, Serialize};
use starlings_protocol::{Decimal, NodeId};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

/// How long a machine must not have heard the coordinator for its word to count: longer than the
/// coordinator can count on that machine (`REGISTRY_TTL`), with an exchange's time beside it.
pub const SILENT: Duration = Duration::from_secs(10);
/// How long a standby may take to go on that a machine is for, before that machine turns to the
/// next: it may be one that most of the others do not reach.
const PATIENCE: Duration = Duration::from_secs(30);
/// The most that a heartbeat is on its way.
const EXCHANGE: Duration = Duration::from_secs(3);
/// How long a word counts, where a machine asks at `routes` addresses one after the other: one
/// that does not answer takes it an exchange's whole time and the pause after it.
pub(crate) fn counts(routes: usize) -> Duration {
    Duration::from_secs(5) * routes.max(2) as u32
}
/// How long most of the machines may take to follow a standby that went on: each turns to it three
/// times.
pub(crate) fn follow(routes: usize) -> Duration {
    counts(routes) * 3
}
/// The epochs in which one coordinator starts again: more than it ever does.
const TERM: u32 = 32;
/// The epochs of a term that are one standby's.
const SEAT: u32 = 26;
/// How often one machine may raise a standby's number, a term each time: one that carries numbers
/// to and fro between standbys leaves the others the time to give their words, and has used up the
/// 2^32 terms after 60 years, at as many standbys as there can be. No machine has a share that is
/// used up: a standby cannot tell what a machine began from what it only carries.
const RAISES: Duration = PATIENCE;
/// The most addresses asked one after the other out of their turn: enough to look again at the
/// standby a machine is for, take its word back, give it to another, and once more for a number that
/// was raised meanwhile. The coordinator is heard again where its address has its turn.
const MOST_APART: u8 = 4;
/// The most machines that hold a copy.
pub const MOST_HOLDERS: usize = 1 << (TERM - SEAT);
/// The place of the standby whose number this is.
fn seat(number: Decimal) -> u64 {
    (number.0 >> SEAT) % MOST_HOLDERS as u64
}
const _: () = assert!((RAISES.as_secs() << (64 - TERM)) / MOST_HOLDERS as u64 > 60 * 365 * 86400);

/// Which copy of the coordinator: a later one is greater, also after it was started again or
/// another went on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edition {
    pub epoch: Decimal,
    pub change: Decimal,
}

/// What a number was given out as: what is only offered stops no coordinator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum As {
    Offer = 1,
    Epoch = 2,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Proof([u8; 32]);
/// A number as a standby offered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Offered {
    pub number: Decimal,
    pub proof: Proof,
}
/// The key of the proofs, the same at all that hold the coordinator's keys. It is made of the key
/// that the cluster's authority has for this cluster alone, and a number has its standby's place in
/// it: a proof is good for one number of one holder in one cluster, and for one use of it.
///
/// It lasts as long as the authority's key does. A machine that held a copy and was taken out of
/// the cluster knows both; it is refused by its certificate, and only a cluster that is set up anew
/// is rid of what it knows (docs/standby.md).
#[derive(Clone, Debug)]
pub(crate) struct Key(hmac::Key);
impl Key {
    /// `secret`: the private key of the cluster's authority.
    pub(crate) fn of(secret: &[u8]) -> Result<Self> {
        let made = hkdf::Salt::new(hkdf::HKDF_SHA256, b"glyd cluster epochs").extract(secret);
        let info = [b"proof".as_slice()];
        let key = made.expand(&info, hmac::HMAC_SHA256);
        Ok(Self(key.map_err(|_| Error::Invalid)?.into()))
    }
    fn message(of: As, number: u64) -> [u8; 9] {
        let mut message = [of as u8; 9];
        message[1..].copy_from_slice(&number.to_be_bytes());
        message
    }
    pub(crate) fn proof(&self, of: As, number: u64) -> Proof {
        let tag = hmac::sign(&self.0, &Self::message(of, number));
        let mut proof = [0; 32];
        proof.copy_from_slice(tag.as_ref());
        Proof(proof)
    }
    pub(crate) fn proves(&self, of: As, number: u64, proof: Option<Proof>) -> bool {
        proof.is_some_and(|p| hmac::verify(&self.0, &Self::message(of, number), &p.0).is_ok())
    }
}

/// What a machine that does not hear the coordinator says with its heartbeat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Vote {
    /// The highest number it gave its word to, where it is for the standby it asks: that one has to
    /// go above it. No other is told, since it would raise its number for nothing, which ends the
    /// words it has, and has to wait before it raises it again for this machine (`RAISES`).
    pub promised: Option<Offered>,
    /// Whether that word is given with this.
    pub given: bool,
    /// The newest edition it knows a standby to hold.
    pub newest: Edition,
}
/// What a standby answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Offer {
    /// The epoch it would go on at.
    pub next: Offered,
    /// Whether its copy is as new as the machine asked for, and it takes that machine's word now.
    pub fit: bool,
    /// How many machines gave it their word, for whatever number.
    pub words: u32,
}

/// A standby's side: the machines' words for it.
#[derive(Debug)]
pub(crate) struct Waiting {
    /// Its place among those that hold a copy, which no other ever has.
    seat: u64,
    /// For how long a word counts here.
    counts: Duration,
    /// The highest epoch it knows of that is not its own number.
    above: u64,
    next: u64,
    words: BTreeMap<NodeId, (Instant, u64)>,
    key: Key,
    /// When each machine last raised the number.
    raised: BTreeMap<NodeId, Instant>,
}
impl Waiting {
    /// `holders`: how many hold a copy, this one at place `seat` among them.
    pub(crate) fn new(seat: usize, holders: usize, key: Key) -> Result<Self> {
        let mut waiting = Self {
            seat: seat as u64,
            counts: counts(holders),
            above: 0,
            next: 0,
            words: BTreeMap::new(),
            key,
            raised: BTreeMap::new(),
        };
        waiting.among(seat, holders)?;
        Ok(waiting)
    }
    /// The operator named more of them.
    pub(crate) fn among(&mut self, seat: usize, holders: usize) -> Result<()> {
        if seat >= holders || holders > MOST_HOLDERS {
            return Err(Error::Invalid);
        }
        if self.seat != seat as u64 {
            (self.seat, self.next) = (seat as u64, 0);
        }
        self.counts = counts(holders);
        Ok(())
    }
    /// The number it goes on at, above `epoch` and every other it has heard of; it stays the same
    /// until a higher one is heard of.
    pub(crate) fn number(&mut self, epoch: u64) -> Result<u64> {
        if epoch != self.next {
            self.above = self.above.max(epoch);
        }
        if self.next <= self.above {
            self.next = (self.above >> TERM)
                .checked_add(1)
                .filter(|term| *term < 1 << (64 - TERM))
                .map(|term| (term << TERM) | (self.seat << SEAT))
                .ok_or(Error::Capacity)?;
        }
        Ok(self.next)
    }
    /// `node` asks here at `now`, `silent` after it last heard the coordinator, at `epoch`, the
    /// highest it has heard, with its proof. `own`: this standby's epoch and its copy's edition.
    pub(crate) fn heard(
        &mut self,
        node: NodeId,
        ((epoch, proof), silent, word): ((u64, Option<Proof>), Duration, Vote),
        own: (u64, Edition),
        now: Instant,
    ) -> Result<Offer> {
        // (what it says is looked at whole before anything of it counts. Nothing of it is kept on
        // disk here: a standby keeps the number that it went on at)
        let next = self.number(own.0)?;
        let promised = word.promised.map_or(0, |p| p.number.0);
        let proved = [
            (As::Epoch, epoch, proof),
            (As::Offer, promised, word.promised.map(|p| p.proof)),
        ];
        let raises = |number: u64| number > next;
        if proved
            .iter()
            .any(|(of, number, proof)| raises(*number) && !self.key.proves(*of, *number, *proof))
        {
            return Err(Error::Denied);
        }
        let mut fit = own.1 >= word.newest;
        if raises(epoch.max(promised)) {
            let last = self.raised.get(&node);
            if last.is_some_and(|at| now.saturating_duration_since(*at) < RAISES) {
                // (it is told so: a connection that ends without a word looks like another fault)
                fit = false;
            } else {
                self.raised.insert(node, now);
                self.number(epoch)?;
                self.number(promised)?;
            }
        }
        // (a word for a number that was raised meanwhile no longer counts, and shows the others
        // where its machine is)
        if silent >= SILENT && fit && word.given {
            self.words.insert(node, (now, promised));
        } else {
            self.words.remove(&node);
        }
        let next = self.next;
        Ok(Offer {
            next: Offered {
                number: Decimal(next),
                proof: self.key.proof(As::Offer, next),
            },
            fit,
            words: self.fresh(now).count() as u32,
        })
    }
    /// The numbers that machines gave this one their word for, and that count for a while yet.
    fn fresh(&self, now: Instant) -> impl Iterator<Item = u64> + '_ {
        let fresh = move |at: Instant| now.saturating_duration_since(at) < self.counts;
        let words = self.words.values();
        words.filter(move |(at, _)| fresh(*at)).map(|(_, n)| *n)
    }
    /// The number it goes on at now, where most of `machines` gave it their word for it.
    pub(crate) fn goes_on(&self, machines: usize, now: Instant) -> Option<u64> {
        let some = self.fresh(now).filter(|n| *n == self.next);
        most(some.count(), machines).then_some(self.next)
    }
}
/// Whether `some` machines of `all` are most of them: of two such counts, one machine is in both.
pub(crate) fn most(some: usize, all: usize) -> bool {
    some * 2 > all
}

/// A machine's side: what the standbys offered, and which has its word.
///
/// All go where the most words are, and to the first of those where several have as many: machines
/// that chose apart, since one of them did not know of a standby yet, meet there. A machine leaves
/// the one it is for only on what that one says last: with an older count of it two machines may
/// each go where the other just came from. A standby that answered it no longer counts this
/// machine's word gives it back at once; one that does not answer keeps it for as long as it could
/// count it.
#[derive(Debug, Default)]
pub(crate) struct Choice {
    /// By the place of its address among those asked.
    offers: BTreeMap<usize, Offer>,
    /// The standby that answered the last question.
    said_last: Option<usize>,
    /// The standby this machine is for, and since when.
    to: Option<(usize, Instant)>,
    /// The word that a standby may count, whomever this machine is for by now.
    out: Option<Out>,
    /// Those that this machine was for as long as `PATIENCE` and that did not go on.
    passed: BTreeSet<usize>,
    /// What this machine's patience is longer than `PATIENCE`: those that wait at two standbys for
    /// nothing do not all turn to another at once, and miss one another again.
    longer: Duration,
    /// The address that was asked last in its turn, and how many were asked since out of theirs.
    turn: usize,
    apart: u8,
}
#[derive(Clone, Copy, Debug)]
struct Out {
    /// None: the standby whose place is in the number (`Waiting::seat`), which has not said yet at
    /// which address it is.
    to: Option<usize>,
    number: Decimal,
    /// When it was last said, and whether the standby has answered since.
    last: Instant,
    answered: bool,
    /// One of the times it was said was never answered, and may reach the standby yet: only time
    /// ends such a word.
    lost: bool,
}
impl Choice {
    /// `lot`: any number, another one on each machine. `promised`: the number that this machine gave
    /// its word to before its program started, and when that was: the standby it names may count the
    /// word yet.
    pub(crate) fn new(lot: u8, promised: Option<(Decimal, Instant)>) -> Self {
        Self {
            longer: PATIENCE / 2 * u32::from(lot) / 255,
            out: promised.map(|(number, last)| Out {
                to: None,
                number,
                last,
                answered: false,
                lost: true,
            }),
            ..Self::default()
        }
    }
    /// The coordinator was heard. Whom this machine was for says nothing about the next time: it
    /// may have been the only one that was up. A standby that was given its word may count it for
    /// a while yet.
    pub(crate) fn heard(&mut self) {
        *self = Self {
            out: self.out,
            longer: self.longer,
            ..Self::default()
        };
    }
    /// The standby at `route` is asked now: until it answers as one, nobody does there.
    pub(crate) fn asks(&mut self, route: usize) {
        self.offers.remove(&route);
        self.said_last = None;
    }
    /// What it answered. `given`: whether it was given this machine's word with the question.
    pub(crate) fn offered(&mut self, route: usize, offer: Offer, given: bool) {
        self.offers.insert(route, offer);
        self.said_last = Some(route);
        if let Some(out) = &mut self.out
            && out.to.is_none()
            && seat(out.number) == seat(offer.next.number)
        {
            out.to = Some(route);
        }
        if let Some(out) = self.out.as_mut().filter(|out| out.to == Some(route)) {
            if given && offer.fit {
                out.answered = true;
            } else if (given || out.answered) && !out.lost {
                // (it counts none of a machine that says it gives none, and none it cannot use)
                self.out = None;
            }
        }
    }
    /// Whether this machine is for the standby at `route`.
    pub(crate) fn is_for(&self, route: usize) -> bool {
        self.to.is_some_and(|to| to.0 == route)
    }
    fn offer(&self, route: usize) -> Option<Offer> {
        self.offers.get(&route).copied().filter(|offer| offer.fit)
    }
    /// Where the most words are, of those that it did not pass over.
    fn where_most_are(&self) -> Option<usize> {
        let left = self.offers.keys().filter(|r| !self.passed.contains(r));
        let words = left.filter_map(|r| Some((self.offer(*r)?.words, std::cmp::Reverse(*r))));
        words.max().map(|(_, r)| r.0)
    }
    /// Whom this machine is for at `now`.
    fn choose(&mut self, now: Instant) -> Option<usize> {
        let patience = PATIENCE + self.longer;
        if let Some((to, since)) = self.to
            && now.saturating_duration_since(since) >= patience
        {
            self.passed.insert(to);
        }
        let (mut stays, mut to) = (self.to, self.where_most_are());
        let is = self
            .to
            .map(|to| to.0)
            .filter(|is| to != Some(*is) && self.offer(*is).is_some() && !self.passed.contains(is));
        if is.is_some() && is != self.said_last {
            return is;
        }
        if to.is_none() {
            // (each had its time: they are asked again, as at the start)
            self.passed.clear();
            (stays, to) = (None, self.where_most_are());
        }
        self.to = to.map(|to| stays.filter(|s| s.0 == to).unwrap_or((to, now)));
        to
    }
    /// The number to give this machine's word to with the next heartbeat to `route`, one of
    /// `routes`, where that is due; `least`: the highest it ever gave it to. It is said only once
    /// it is kept on disk.
    pub(crate) fn word(
        &mut self,
        (route, routes): (usize, usize),
        silent: Duration,
        least: Option<Decimal>,
        now: Instant,
    ) -> Option<Offered> {
        if silent < SILENT {
            return None;
        }
        let to = self.choose(now);
        // (a word counts from when it arrives, an exchange's time after it was said at most)
        let counts = counts(routes) + EXCHANGE;
        let over = |out: &Out| now.saturating_duration_since(out.last) >= counts;
        if self.out.as_ref().is_some_and(over) {
            self.out = None;
        }
        let to = to.filter(|to| *to == route)?;
        if self.out.is_some_and(|out| out.to != Some(to)) {
            return None;
        }
        // (one below what it gave its word to is raised by hearing of that: the next is said)
        let offered = self.offer(to)?.next;
        if Some(offered.number) < least {
            return None;
        }
        self.out = Some(Out {
            to: Some(to),
            number: offered.number,
            last: now,
            answered: false,
            lost: self.out.is_some_and(|out| out.lost || !out.answered),
        });
        Some(offered)
    }
    /// The address to ask next in place of the one whose turn it is: where a standby has this
    /// machine's word that it is to give back, or is to be told that it has it, or for another
    /// number.
    fn wants(&self) -> Option<usize> {
        let (to, _) = self.to?;
        let offer = self.offer(to)?;
        match self.out {
            None => Some(to),
            Some(out) if out.to != Some(to) => out.to.filter(|_| out.answered && !out.lost),
            Some(out) => (out.number != offer.next.number).then_some(to),
        }
    }
    /// The address to ask after the one at `asked`, of `routes`, did not answer as the coordinator.
    /// Each has its turn. Between two of them the standby this machine is for is asked, so that it
    /// has this machine's word for its newest number within an exchange or two: a round of all
    /// takes long where some are gone.
    pub(crate) fn next(&mut self, asked: usize, routes: usize, now: Instant) -> usize {
        if self.apart == 0 {
            self.turn = asked;
        }
        let to = self.to.and_then(|_| self.choose(now));
        let between = to.filter(|to| self.apart == 0 && *to != asked);
        if let Some(route) = self.wants().or(between).filter(|_| self.apart < MOST_APART) {
            self.apart += 1;
            return route;
        }
        let after = |route: usize| (route + 1) % routes;
        self.turn = after(self.turn);
        if self.apart > 0 && to == Some(self.turn) {
            self.turn = after(self.turn);
        }
        self.apart = 0;
        self.turn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(n: usize) -> NodeId {
        format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap()
    }
    fn edition(change: u64) -> Edition {
        Edition {
            epoch: Decimal(1),
            change: Decimal(change),
        }
    }
    fn key() -> Key {
        Key::of(b"a test's").unwrap()
    }
    fn offered(number: u64) -> Offered {
        Offered {
            number: Decimal(number),
            proof: key().proof(As::Offer, number),
        }
    }
    /// A small, seeded sequence (xorshift): each run of a test is the same.
    struct Dice(u64);
    impl Dice {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    /// A number belongs to one standby for good, stands above all it has heard of, and stays
    /// until a higher one is heard of.
    #[test]
    fn a_standbys_number_is_its_own_and_above_all_it_has_heard_of() {
        let mut seats: Vec<Waiting> = (0..4).map(|s| Waiting::new(s, 4, key()).unwrap()).collect();
        let first: Vec<u64> = seats.iter_mut().map(|w| w.number(7).unwrap()).collect();
        assert_eq!(first.iter().collect::<BTreeSet<_>>().len(), 4);
        assert!(first.iter().all(|n| *n > 7 + u64::from(u32::MAX) / 2));
        let two = seats[2].number(first[2]).unwrap();
        assert_eq!(two, first[2], "its own number is no other's");
        assert_eq!(seats[2].number(8).unwrap(), first[2]);
        let raised = seats[2].number(first[3]).unwrap();
        assert!(raised > first[3] && raised != first[3]);
        assert_eq!(seats[2].number(u64::MAX), Err(Error::Capacity));
        for (seat, holders) in [(2, 2), (0, MOST_HOLDERS + 1)] {
            assert!(Waiting::new(seat, holders, key()).is_err());
        }
    }

    /// A number that no standby offered and no coordinator ran at is refused and changes nothing,
    /// whatever is shown with it; one with its proof raises the standby's own above it.
    #[test]
    fn a_number_that_nobody_gave_out_changes_nothing() {
        let (from, key) = (Instant::now(), key());
        let mut w = Waiting::new(1, 3, key.clone()).unwrap();
        let mut ask = |epoch: (u64, Option<Proof>), promised: Option<Offered>| {
            let word = Vote {
                promised,
                ..Vote::default()
            };
            let own = (5, Edition::default());
            w.heard(node(1), (epoch, SILENT, word), own, from)
                .map(|offer| offer.next.number.0)
        };
        let first = ask((5, None), None).unwrap();
        let far = first + (1 << TERM);
        let other = Key::of(b"another cluster's").unwrap();
        let says = |number, proof| {
            let number = Decimal(number);
            Some(Offered { number, proof })
        };
        for (what, epoch, promised) in [
            ("none", (far, None), None),
            ("none", (u64::MAX, None), None),
            ("offered", (far, Some(key.proof(As::Offer, far))), None),
            ("another's", (far, Some(key.proof(As::Epoch, first))), None),
            ("a key's", (far, Some(other.proof(As::Epoch, far))), None),
            ("ran", (5, None), says(far, key.proof(As::Epoch, far))),
            (
                "near",
                (5, None),
                says(first + 1, key.proof(As::Offer, first)),
            ),
            ("a key's", (5, None), says(far, other.proof(As::Offer, far))),
        ] {
            assert_eq!(ask(epoch, promised), Err(Error::Denied), "{what}");
            assert_eq!(ask((5, None), None), Ok(first), "{what}");
        }
        // (one below its own needs none: it raises nothing)
        assert_eq!(ask((first - 1, None), None), Ok(first));
        let raised = ask((far, Some(key.proof(As::Epoch, far))), None).unwrap();
        assert!(raised > far);
    }

    /// One machine that carries numbers to and fro between two standbys, and makes some up, keeps
    /// no other from doing its part: the words of two others are most of the three in almost every
    /// half minute, and what the first standby offered at the end is taken at the second, from a
    /// machine that carried nothing before, and so is what comes after it.
    #[test]
    fn a_wrong_machine_keeps_no_other_from_carrying_a_number() {
        let (from, key) = (Instant::now(), key());
        let at = |s: u64| from + Duration::from_secs(s);
        let mut standbys = [1, 2].map(|s| Waiting::new(s, 3, key.clone()).unwrap());
        let mut ask = |s: usize, n: usize, promised: Option<Offered>, given: bool, t: u64| {
            let word = Vote {
                promised,
                given,
                ..Vote::default()
            };
            let own = (5, Edition::default());
            let offer = standbys[s].heard(node(n), ((5, None), SILENT, word), own, at(t));
            (offer.map(|o| o.next), standbys[s].goes_on(3, at(t)))
        };
        let start = ask(0, 1, None, false, 0).0.unwrap().number.0 >> TERM;
        let (mut seen, mut has): ([Option<Offered>; 2], [Option<Offered>; 4]) = Default::default();
        let mut chosen = BTreeSet::new();
        for t in 1..=3600 {
            for s in [0, 1] {
                let made_up = seen[s].map(|o| Offered {
                    number: Decimal(o.number.0 + (1 << TERM)),
                    ..o
                });
                for says in [made_up, seen[1 - s]] {
                    seen[s] = ask(s, 1, says, true, t).0.ok().or(seen[s]);
                }
            }
            // (each of the others asks the second standby every two seconds)
            let n = 2 + t as usize % 2;
            let (offer, goes_on) = ask(1, n, has[n], has[n].is_some(), t);
            has[n] = offer.ok().or(has[n]);
            chosen.extend(goes_on.map(|_| t / RAISES.as_secs()));
        }
        assert!(chosen.len() > 110, "{} of 120", chosen.len());
        let used = (seen[0].unwrap().number.0 >> TERM) - start;
        assert!(
            (100..=2 * 3600 / RAISES.as_secs() + 4).contains(&used),
            "{used}"
        );
        let mut last = ask(0, 4, None, false, 3601).0.unwrap();
        for (s, t) in [(1, 3601), (0, 3601), (1, 3640), (0, 3640), (1, 3680)] {
            let next = ask(s, 4, Some(last), false, t).0.unwrap();
            assert!(next.number > last.number, "{t}");
            last = next;
        }
    }

    /// A word counts for the number it was given to, from a machine that does not hear the
    /// coordinator, at a standby whose copy is new enough, and for a while.
    #[test]
    fn a_word_counts_only_for_what_it_was_given_to() {
        let from = Instant::now();
        let at = |s: u64| from + Duration::from_secs(s);
        let mut w = Waiting::new(1, 2, key()).unwrap();
        let own = (5, edition(3));
        let ask = |w: &mut Waiting, n: usize, silent: u64, word: Vote, s: u64| {
            let said = ((5, None), Duration::from_secs(silent), word);
            w.heard(node(n), said, own, at(s)).unwrap()
        };
        let offer = ask(&mut w, 1, 20, Vote::default(), 0);
        assert!(offer.fit);
        assert_eq!(w.goes_on(1, at(0)), None, "nothing was given");
        let word = Vote {
            promised: Some(offer.next),
            given: true,
            newest: edition(3),
        };
        assert_eq!(ask(&mut w, 1, 9, word, 1), offer);
        assert_eq!(w.goes_on(1, at(1)), None, "it heard the coordinator");
        ask(&mut w, 1, 10, word, 2);
        assert_eq!(w.goes_on(1, at(2)), Some(offer.next.number.0));
        assert_eq!(w.goes_on(2, at(2)), None, "one of two is not most");
        assert_eq!(w.goes_on(1, at(12)), None, "it counts for ten seconds");
        // a standby with an older copy than another is known to hold
        let newer = Vote {
            newest: edition(4),
            ..word
        };
        assert!(!ask(&mut w, 1, 10, newer, 13).fit);
        assert_eq!(w.goes_on(1, at(13)), None);
        // a word that was given to a higher number elsewhere raises this one's, and the word is
        // to be given anew
        ask(&mut w, 1, 10, word, 14);
        assert!(w.goes_on(1, at(14)).is_some());
        let promised = offered(offer.next.number.0 + (1 << TERM));
        let elsewhere = Vote {
            promised: Some(promised),
            given: false,
            newest: edition(3),
        };
        let raised = ask(&mut w, 2, 10, elsewhere, 14).next;
        assert!(raised.number > promised.number);
        assert_eq!(w.goes_on(1, at(14)), None);
    }

    fn offer(number: u64, fit: bool, words: u32) -> Offer {
        Offer {
            next: offered(number),
            fit,
            words,
        }
    }
    /// One standby at a time has a machine's word: the first of those that answer, until it had
    /// its time; the next only once the first gave it back, or can no longer count it.
    #[test]
    fn a_machine_gives_its_word_to_one_standby_at_a_time() {
        let from = Instant::now();
        let at = |s: u64| from + Duration::from_secs(s);
        let long = Duration::from_secs(60);
        let over = (counts(3) + EXCHANGE).as_secs();
        let start = || {
            let mut c = Choice::new(0, None);
            c.offered(1, offer(11, true, 0), false);
            c.offered(2, offer(12, true, 0), false);
            c
        };
        let mut c = start();
        assert_eq!(c.word((1, 3), SILENT / 2, None, at(0)), None, "just heard");
        assert_eq!(c.word((2, 3), long, None, at(0)), None);
        assert_eq!(c.wants(), Some(1), "the first of them is asked next");
        assert_eq!(c.word((1, 3), long, None, at(1)), Some(offered(11)));
        c.offered(1, offer(11, true, 1), true);
        assert_eq!(c.wants(), None);
        for s in [5, 10, 15, 20, 25] {
            assert_eq!(c.word((2, 3), long, None, at(s)), None);
            assert_eq!(c.word((1, 3), long, None, at(s + 1)), Some(offered(11)));
            c.offered(1, offer(11, true, 1), true);
        }
        // it did not go on in 30 s: it is asked for the word back, and the next has it at once
        assert_eq!(c.word((2, 3), long, None, at(30)), None);
        assert_eq!(c.wants(), Some(1));
        assert_eq!(c.word((1, 3), long, None, at(30)), None);
        c.offered(1, offer(11, true, 0), false);
        assert_eq!(c.wants(), Some(2));
        assert_eq!(c.word((2, 3), long, None, at(31)), Some(offered(12)));
        // where one of the times it was said was never answered, only time ends it, also if the
        // standby answers again
        c.asks(2);
        assert_eq!(c.word((1, 3), long, None, at(32)), None);
        assert_eq!(c.wants(), None);
        c.offered(2, offer(12, false, 0), false);
        assert_eq!(c.word((1, 3), long, None, at(31 + over - 1)), None);
        assert_eq!(c.word((1, 3), long, None, at(31 + over)), Some(offered(11)));
        // one whose copy is too old gets none, and gave back what it cannot use
        let mut c = start();
        assert_eq!(c.word((1, 3), long, None, at(0)), Some(offered(11)));
        c.offered(1, offer(11, false, 0), true);
        assert_eq!(c.word((2, 3), long, None, at(0)), Some(offered(12)));
        // a number below one it gave its word to is not said: it is raised first
        assert_eq!(start().word((1, 3), long, Some(Decimal(12)), at(0)), None);
    }

    /// The program of a machine starts again: the number it kept on disk says which standby has its
    /// word. That one is given it again at once, another only once the word can count no longer.
    #[test]
    fn a_program_that_starts_again_knows_who_has_its_word() {
        let from = Instant::now();
        let at = |s: u64| from + Duration::from_secs(s);
        let long = Duration::from_secs(60);
        let over = (counts(3) + EXCHANGE).as_secs();
        let number = |seat: u64| 11 | (seat << SEAT);
        let has = (offered(number(2)).number, at(0));
        // (the standby at the third address is the one at place 2, that at the second at place 1)
        for (first, waits) in [(2, false), (1, true)] {
            let mut c = Choice::new(0, Some(has));
            c.offered(first, offer(number(first as u64), true, 0), false);
            let least = Some(Decimal(1));
            let word = Some(offered(number(first as u64)));
            assert_eq!(
                c.word((first, 3), long, least, at(1)),
                word.filter(|_| !waits)
            );
            assert_eq!(c.word((first, 3), long, least, at(over)), word);
        }
        // the one that has it says that it counts none: a word may still be on its way to it
        let mut c = Choice::new(0, Some(has));
        c.offered(2, offer(number(2), false, 0), false);
        c.offered(1, offer(number(1), true, 0), false);
        assert_eq!(c.word((1, 3), long, None, at(over - 1)), None);
        assert!(c.word((1, 3), long, None, at(over)).is_some());
    }

    /// The coordinator was heard again: whom a machine was for before is no reason to be for it
    /// the next time, and the word that is still out holds back the next as before.
    #[test]
    fn whom_a_machine_was_for_is_forgotten_with_the_coordinator_heard() {
        let from = Instant::now();
        let at = |s: u64| from + Duration::from_secs(s);
        let long = Duration::from_secs(60);
        let over = (counts(5) + EXCHANGE).as_secs();
        for answered in [true, false] {
            let mut c = Choice::new(0, None);
            // (the only one that is up while the cluster starts)
            c.offered(4, offer(14, true, 0), false);
            assert_eq!(c.word((4, 5), long, None, at(0)), Some(offered(14)));
            if answered {
                c.offered(4, offer(14, true, 1), true);
            }
            c.heard();
            for route in 1..5 {
                c.offered(route, offer(20 + route as u64, true, 0), false);
            }
            // (the one that answered since gave the word back; else time does)
            let early = c.word((1, 5), long, None, at(over - 1));
            assert_eq!(early, answered.then(|| offered(21)));
            if !answered {
                assert_eq!(c.word((1, 5), long, None, at(over)), Some(offered(21)));
            }
        }
    }

    /// Machines that chose apart meet where the most words are, and at the first of those where
    /// several have as many.
    #[test]
    fn a_machine_goes_where_the_most_words_are() {
        let from = Instant::now();
        let long = Duration::from_secs(60);
        for (words, to) in [
            ([1, 1, 0], 1),
            ([1, 2, 0], 2),
            ([0, 1, 3], 3),
            ([0, 0, 0], 1),
        ] {
            let mut c = Choice::new(0, None);
            for (route, words) in (1..).zip(words) {
                c.offered(route, offer(10 + route as u64, true, words), false);
            }
            c.word((0, 4), long, None, from);
            assert_eq!(c.wants(), Some(to), "{words:?}");
        }
    }

    /// An older count of the standby a machine is for is no reason to leave it: that one is asked
    /// first, and has the machine's word until it answered. It alone is told the machine's number.
    #[test]
    fn a_machine_leaves_a_standby_only_on_what_that_one_says_last() {
        let from = Instant::now();
        let at = |s: u64| from + Duration::from_secs(s);
        let long = Duration::from_secs(60);
        for (says, goes) in [(2, 2), (1, 1)] {
            let mut c = Choice::new(0, None);
            c.offered(2, offer(12, true, 0), false);
            assert_eq!(c.word((2, 4), long, None, at(0)), Some(offered(12)));
            c.asks(2);
            c.offered(2, offer(12, true, 1), true);
            c.asks(1);
            c.offered(1, offer(11, true, 1), false);
            assert_eq!(c.next(1, 4, at(1)), 2, "it is asked first");
            assert_eq!(c.word((2, 4), long, None, at(1)), Some(offered(12)));
            assert!(c.is_for(2) && !c.is_for(1));
            c.asks(2);
            c.offered(2, offer(12, true, says), true);
            c.next(2, 4, at(2));
            assert!(c.is_for(goes) && !c.is_for(3 - goes), "{says} words");
        }
    }

    /// Each address has its turn, that of the coordinator too, also where a standby has another
    /// number each time; and the standby a machine is for is asked in between.
    #[test]
    fn each_address_has_its_turn_between_the_questions_to_one_standby() {
        const ROUTES: usize = 5;
        let from = Instant::now();
        let long = Duration::from_secs(60);
        for raised in [false, true] {
            let mut c = Choice::new(0, None);
            let (mut asked, mut route) = (Vec::new(), 0);
            for t in 0..400u64 {
                let now = from + Duration::from_secs(t);
                let given = c.word((route, ROUTES), long, None, now).is_some();
                c.asks(route);
                if route == 3 {
                    let number = 11 + if raised { t } else { 0 };
                    c.offered(3, offer(number, true, 1), given);
                }
                asked.push(route);
                route = c.next(route, ROUTES, now);
            }
            let round = ROUTES * (1 + usize::from(MOST_APART));
            for some in asked.windows(round) {
                let there: BTreeSet<usize> = some.iter().copied().collect();
                assert_eq!(there.len(), ROUTES, "{some:?}");
            }
            let of_one = asked[ROUTES..].windows(2).filter(|a| a.contains(&3));
            assert!(of_one.count() > 380, "{asked:?}");
        }
    }

    /// The time from the loss of the coordinator to another's going on, in steps of a tenth of a
    /// second: five machines that each hold a copy, asked as the daemon asks them, whatever each
    /// was for before, whichever standbys were up first, and with a machine lost beside the first.
    #[test]
    fn the_words_meet_within_seconds_of_the_silence() {
        struct Machine {
            choice: Choice,
            promised: Option<Offered>,
            heard_at: u64,
            route: usize,
            /// Whether the coordinator did not answer at the last question.
            missed: bool,
            next: u64,
        }
        const HOLDERS: usize = 5;
        /// The tenths of a second looked at after the loss.
        const LOOKED: u64 = 1200;
        let mut took = [Vec::new(), Vec::new()];
        for seed in 1..=400u64 {
            let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let from = Instant::now();
            let mut waiting: Vec<Waiting> = (0..HOLDERS)
                .map(|s| Waiting::new(s, HOLDERS, key()).unwrap())
                .collect();
            let mut machines: Vec<Machine> = (0..HOLDERS)
                .map(|_| Machine {
                    choice: Choice::new(dice.below(256) as u8, None),
                    promised: None,
                    heard_at: 0,
                    route: dice.below(HOLDERS),
                    missed: false,
                    next: dice.below(20) as u64,
                })
                .collect();
            // Two machines do not reach the first at the start for 13 s, and only one standby is up
            // yet, to which they give their words: two of five, so nobody goes on. Then all hear
            // the first for a while, and it is lost for good.
            let (early, starts, lost) = (1 + dice.below(4), 130, 130 + dice.below(400) as u64);
            let mut also = 1 + dice.below(4);
            if dice.below(2) == 0 {
                also = 0;
            }
            let mut went_on = None;
            'time: for t in 0..lost + LOOKED {
                let now = from + Duration::from_millis(t * 100);
                for (k, m) in machines.iter_mut().enumerate().skip(1) {
                    if t < m.next || (t >= lost && k == also) {
                        continue;
                    }
                    if m.missed {
                        m.route = m.choice.next(m.route, HOLDERS, now);
                    }
                    let r = m.route;
                    m.missed = true;
                    let quick = 3 + dice.below(3) as u64;
                    let up = match r {
                        0 => (if k <= 2 { starts } else { 0 }..lost).contains(&t),
                        _ if t < starts => r == early && k <= 2,
                        _ => t < lost || r != also,
                    };
                    let silent = Duration::from_millis((t - m.heard_at) * 100);
                    let promised = m.promised.map(|p| p.number);
                    let given = m.choice.word((r, HOLDERS), silent, promised, now);
                    m.promised = given.or(m.promised);
                    m.choice.asks(r);
                    if r == 0 && up {
                        m.choice.heard();
                        (m.heard_at, m.missed) = (t, false);
                        m.next = t + 20 + dice.below(10) as u64;
                        continue;
                    }
                    // (a machine that is gone takes an exchange's time, a program that is not up
                    // answers at once that it is not)
                    let gone = t >= lost && (r == 0 || r == also);
                    m.next = t + quick + if gone { 30 } else { 0 };
                    if up {
                        let word = Vote {
                            promised: m.promised.filter(|_| m.choice.is_for(r)),
                            given: given.is_some(),
                            newest: Edition::default(),
                        };
                        let said = ((5, None), silent, word);
                        let own = (5, Edition::default());
                        let offer = waiting[r].heard(node(k), said, own, now).unwrap();
                        m.choice.offered(r, offer, given.is_some());
                        if waiting[r].goes_on(HOLDERS, now).is_some() {
                            assert!(t >= lost, "seed {seed}: the first is heard");
                            went_on = Some(t - lost);
                            break 'time;
                        }
                    }
                }
            }
            let kept = usize::from(also == early);
            took[kept].push(went_on.unwrap_or(LOOKED));
        }
        // A round of asking all five where two are gone: an exchange's whole time and a pause for
        // each of these, an answer and a pause for the others.
        let round = 2 * 35 + 3 * 8;
        // From the silence, each machine asks all to learn what they offer, and all once more to
        // give its word or to follow the others to where the most are.
        let all = SILENT.as_millis() as u64 / 100 + 2 * round;
        // Where the second machine lost is one that was given a word just before, nobody can ask
        // for it back: it ends with its time, and a round of asking comes after it.
        let kept = (counts(HOLDERS) + EXCHANGE).as_millis() as u64 / 100 + round;
        let mut late = Vec::new();
        let [free, held] = &mut took;
        for (what, took, most) in [
            ("every word can be asked back", free, all),
            ("a word is with the second machine lost", held, kept),
        ] {
            took.sort_unstable();
            let (half, longest) = (took[took.len() / 2], took[took.len() - 1]);
            let never = took.iter().filter(|t| **t == LOOKED).count();
            let said = format!(
                "{what}: half of {} within {half} tenths of a second, the longest {longest} of at \
                 most {most}, {never} not within {LOOKED}",
                took.len()
            );
            eprintln!("from the loss to another's going on, {said}");
            if longest > most {
                late.push(said);
            }
        }
        assert!(late.is_empty(), "a takeover takes too long: {late:?}");
    }

    /// Machines, standbys and links that come and go, in random orders, and machines whose program
    /// starts again and that know no more than what they keep on disk. One standby at a time counts a
    /// machine's word. No number is ever gone on at twice; one below the highest only with words
    /// given before their machines heard that one, and no machine goes back to it; nobody goes on
    /// with an older copy than one that a machine whose word it has knew of as it gave it. Once one
    /// has given out plans, since most machines follow it, none with a lower number does, but for
    /// the time a coordinator still counts on machines that have just gone. With the links back, the
    /// highest alone coordinates, and all the machines hear it, those too that had heard a standby
    /// which fewer than half followed and which stood by again.
    #[test]
    fn whatever_the_links_do_one_coordinates_and_no_number_is_used_twice() {
        struct Machine {
            choice: Choice,
            promised: Option<Offered>,
            heard: u64,
            newest: Edition,
            /// The last word it gave: the number, what it had heard and what it knew of then.
            gave: (u64, u64, Edition),
            silent: u64,
            route: usize,
            /// Whether the coordinator did not answer at the last question.
            missed: bool,
            next: u64,
        }
        struct Holder {
            acts: Option<u64>,
            /// None: it heard that another went on, and knows nothing more of that one yet.
            waiting: Option<Waiting>,
            epoch: u64,
            edition: Edition,
            asked: BTreeMap<usize, u64>,
            /// When it last answered each machine at the epoch it acts at.
            answered: BTreeMap<usize, u64>,
            /// Since when it goes on without most of the machines, and at which epoch it was.
            alone: Option<(u64, u64)>,
            /// The highest number it ever went on at.
            went_on: u64,
        }
        impl Holder {
            fn waits(&mut self, seat: usize, holders: usize) {
                let mut waiting = Waiting::new(seat, holders, key()).unwrap();
                waiting.number(self.went_on).unwrap();
                (self.acts, self.alone, self.waiting) = (None, None, Some(waiting));
                self.answered.clear();
            }
        }
        let (mut changes, mut returned, mut restarts, mut both) = (0, 0, 0, 0);
        let mut by_few = 0;
        for seed in 1..=300u64 {
            let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (machines, holders) = [(3, 2), (3, 3), (4, 4), (5, 3), (8, 8)][dice.below(5)];
            let from = Instant::now();
            let mut m: Vec<Machine> = (0..machines)
                .map(|k| Machine {
                    choice: Choice::new(dice.below(256) as u8, None),
                    promised: None,
                    heard: 1,
                    newest: Edition::default(),
                    gave: Default::default(),
                    silent: 0,
                    route: 0,
                    missed: false,
                    next: k as u64 % 3,
                })
                .collect();
            let mut h: Vec<Holder> = (0..holders)
                .map(|s| Holder {
                    acts: (s == 0).then_some(1),
                    waiting: (s > 0).then(|| Waiting::new(s, holders, key()).unwrap()),
                    epoch: 1,
                    edition: Edition::default(),
                    asked: BTreeMap::new(),
                    answered: BTreeMap::new(),
                    alone: None,
                    went_on: 0,
                })
                .collect();
            let mut cut = vec![vec![false; holders]; machines];
            let mut used = std::collections::BTreeSet::from([1]);
            // the highest number that gave out plans, and since when
            let mut plans = (0, 0);
            // the numbers of those that fewer than half followed, and that stood by again
            let mut few = Vec::new();
            for t in 0..900u64 {
                let now = from + Duration::from_secs(t);
                if t < 600 && dice.below(12) == 0 {
                    let (a, b) = (dice.below(machines), dice.below(holders));
                    match dice.below(4) {
                        0 => (0..machines).for_each(|k| cut[k][b] = true),
                        1 => (0..machines).for_each(|k| cut[k][b] = false),
                        _ => cut[a][b] = !cut[a][b],
                    }
                } else if t == 600 {
                    cut = vec![vec![false; holders]; machines];
                }
                if t < 600 && dice.below(40) == 0 {
                    let m = &mut m[dice.below(machines)];
                    let kept = m.promised.map(|p| (p.number, now));
                    m.choice = Choice::new(dice.below(256) as u8, kept);
                    (m.silent, m.route, m.missed, m.next) = (0, 0, false, t + 1);
                    restarts += 1;
                }
                for (r, h) in h.iter_mut().enumerate() {
                    let Some(acts) = h.acts else { continue };
                    let ttl = crate::registry::REGISTRY_TTL.as_secs();
                    let follow_it = h.answered.values().filter(|a| t - **a < ttl).count();
                    let followed = most(follow_it, machines);
                    match h.alone {
                        Some(_) if followed => {
                            h.alone = None;
                            h.edition = Edition {
                                epoch: Decimal(acts),
                                change: Decimal(0),
                            };
                        }
                        Some((at, epoch)) if t - at >= follow(holders).as_secs() => {
                            (h.epoch, returned) = (epoch, returned + 1);
                            h.waits(r, holders);
                            if m.iter().any(|m| m.heard == acts) {
                                few.push(acts);
                            }
                        }
                        // what the operator does: a change of what a later coordinator must know
                        None if followed && dice.below(20) == 0 => h.edition.change.0 += 1,
                        _ => (),
                    }
                    if followed && acts > plans.0 {
                        plans = (acts, t);
                    } else if followed && acts < plans.0 {
                        let (higher, since) = plans;
                        assert!(
                            t - since < ttl,
                            "seed {seed}: {acts} gives out plans {} s after {higher} did",
                            t - since
                        );
                        let takes = m.iter().filter(|m| m.heard <= acts).count();
                        assert!(
                            !most(takes, machines),
                            "seed {seed}: most take plans from {acts}, below {higher}"
                        );
                        both += 1;
                    }
                }
                for k in 0..machines {
                    m[k].silent += 1;
                    if t < m[k].next {
                        continue;
                    }
                    let mut r = m[k].route;
                    if m[k].missed {
                        r = m[k].choice.next(r, holders, now);
                        m[k].route = r;
                    }
                    let silent = Duration::from_secs(m[k].silent);
                    let promised = m[k].promised.map(|p| p.number);
                    let given = m[k].choice.word((r, holders), silent, promised, now);
                    m[k].promised = given.or(m[k].promised);
                    m[k].choice.asks(r);
                    (m[k].next, m[k].missed) = (t + 2, true);
                    if cut[k][r] {
                        m[k].next = t + 5;
                        // (what it says may arrive all the same, and only the answer not)
                        if h[r].waiting.is_none() || dice.below(3) > 0 {
                            continue;
                        }
                    }
                    if let Some(acts) = h[r].acts {
                        // (it answers those that did not hear a later one, while most ask it)
                        h[r].asked.insert(k, t);
                        let asks = h[r].asked.values().filter(|a| t - **a < 20).count();
                        if m[k].heard > acts || (!most(asks, machines) && t > 20) {
                            match h[r].alone {
                                _ if m[k].heard <= acts => (),
                                Some((_, epoch)) => {
                                    h[r].epoch = epoch;
                                    h[r].waits(r, holders);
                                }
                                None => h[r].acts = None,
                            }
                            continue;
                        }
                        (m[k].heard, m[k].silent, m[k].missed) = (acts, 0, false);
                        h[r].answered.insert(k, t);
                        m[k].choice.heard();
                        // (the machine of one that coordinated hears that another is above it)
                        let below = |own: u64| own < acts;
                        if k < holders && k != r && h[k].acts.map_or(h[k].waiting.is_none(), below)
                        {
                            h[k].waits(k, holders);
                        }
                        // (the machine of a standby takes the copy, and then the others know)
                        if k < holders && h[k].acts.is_none() && h[r].alone.is_none() {
                            (h[k].edition, h[k].epoch) = (h[r].edition, acts);
                        }
                        let held = h.iter().filter(|h| h.acts.is_none()).map(|h| h.edition);
                        m[k].newest = m[k].newest.max(held.max().unwrap_or_default());
                        continue;
                    }
                    if h[r].waiting.is_none() {
                        continue;
                    }
                    if let Some(given) = given {
                        m[k].gave = (given.number.0, m[k].heard, m[k].newest);
                    }
                    let given = given.is_some();
                    let word = Vote {
                        promised: m[k].promised.filter(|_| m[k].choice.is_for(r)),
                        given,
                        newest: m[k].newest,
                    };
                    let own = (h[r].epoch, h[r].edition);
                    let proof = key().proof(As::Epoch, m[k].heard);
                    let said = ((m[k].heard, Some(proof)), silent, word);
                    let held = h[r].edition;
                    let waiting = h[r].waiting.as_mut().unwrap();
                    let offer = waiting.heard(node(k), said, own, now).unwrap();
                    if !cut[k][r] {
                        m[k].choice.offered(r, offer, given);
                    }
                    let goes_on = waiting.goes_on(machines, now);
                    let counts = |w: &Waiting| {
                        let at = w.words.get(&node(k)).map(|w| w.0);
                        at.is_some_and(|at| now.saturating_duration_since(at) < w.counts)
                    };
                    let count = h.iter().filter_map(|h| h.waiting.as_ref());
                    let count = count.filter(|w| counts(w)).count();
                    assert!(count < 2, "seed {seed}: {count} standbys count its word");
                    let waiting = h[r].waiting.as_ref().unwrap();
                    if let Some(number) = goes_on {
                        assert!(used.insert(number), "seed {seed}: {number} twice");
                        for (k, m) in m.iter().enumerate() {
                            let word = waiting.words.get(&node(k));
                            if word.is_some_and(|w| w.1 == number) {
                                let (gave, heard, newest) = m.gave;
                                assert!(gave >= number && heard < number, "seed {seed}");
                                assert!(newest <= held, "seed {seed}: an older copy");
                            }
                        }
                        changes += 1;
                        h[r].alone = Some((t, h[r].epoch));
                        (h[r].acts, h[r].waiting) = (Some(number), None);
                        (h[r].epoch, h[r].went_on) = (number, number);
                        h[r].asked = (0..machines).map(|k| (k, t)).collect();
                        h[r].answered.clear();
                    }
                }
            }
            let acts: Vec<u64> = h.iter().filter_map(|h| h.acts).collect();
            assert_eq!(acts.len(), 1, "seed {seed}: who coordinates: {acts:?}");
            let hears = m.iter().all(|m| m.heard == acts[0] && m.silent < 10);
            assert!(hears, "seed {seed}: a machine hears none, or another");
            // (its machines go back to no lower one: another goes on above it, with them)
            let above = few.iter().all(|few| *few < acts[0]);
            assert!(
                above,
                "seed {seed}: {acts:?} is not above {few:?}, that a few heard"
            );
            by_few += few.len();
        }
        assert!(changes > 300, "only {changes} took over");
        assert!(returned > 10, "only {returned} stood by again");
        assert!(by_few > 10, "only {by_few} of them had been heard by a few");
        assert!(restarts > 1000, "only {restarts} programs started again");
        eprintln!(
            "{changes} took over, {returned} stood by again ({by_few} that a few machines had \
             heard), {restarts} programs started again"
        );
        eprintln!("a lower one had not noticed yet in {both} seconds");
    }
}
