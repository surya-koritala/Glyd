//! Which machines of a cluster are there, as the one that coordinates sees them.
//!
//! A machine's heartbeats say that it is there. Where they stop, what became of the connection they
//! came over says more: one that is still open belongs to a machine that is busy (it loads a
//! model, its disk holds it up), one that its own system closed to a program that ended, and one
//! that the network gave up to a machine that nobody reaches. Each is waited for as long as it
//! deserves before the machine counts as gone.
//!
//! No clock is read here. `pass` is told how much time went by, and a step counts for `STEP` at
//! most: while this process itself stood still (the computer slept, a disk held it) nobody could
//! be heard, and that time is not held against the others.
use crate::REGISTRY_TTL;
use serde::{Deserialize, Serialize};
use starlings_protocol::{Decimal, NodeId};
use std::{collections::BTreeMap, time::Duration};

/// The most that one step counts for: four of the daemon's own.
const STEP: Duration = Duration::from_secs(1);

/// How long a machine is waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patience {
    /// Nothing heard for this long: it is quiet, and is given no work.
    pub quiet: Duration,
    /// Not heard for this long, and it is gone: where it said that it stops or its connection
    /// ended, and where that is still open or it said that it starts again. Absences short of that
    /// add up, each by its share.
    pub ended: Duration,
    pub busy: Duration,
    /// And where the network reaches no more than half of the machines: then it is rather the
    /// network, or this machine's own cable, than so many machines at once, and all the work would
    /// move for nothing.
    pub split: Duration,
    /// Heard this long without a break, and what it was away is forgotten.
    pub steady: Duration,
}
impl Default for Patience {
    fn default() -> Self {
        Self {
            quiet: REGISTRY_TTL,
            ended: Duration::from_secs(30),
            busy: Duration::from_secs(90),
            split: Duration::from_secs(180),
            steady: Duration::from_secs(60),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// It is heard.
    Here,
    /// It is not heard, and is waited for.
    Quiet,
    /// It was waited for long enough.
    Gone,
    /// It was gone and is heard again, not yet for long.
    Returning,
}
/// Why a machine is not heard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Why {
    /// It said that it stops.
    Left,
    /// It said that it leaves the cluster: it does not start again here.
    Out,
    /// It said that it starts again by itself: it does for each new plan.
    Restarts,
    /// Its connection is open: the machine is there, and does not get to it.
    Busy,
    /// Its own system closed the connection: the program ended or was started again.
    Ended,
    /// The network gave the connection up.
    Unreachable,
    /// It has not been heard since this coordinator began.
    Unheard,
    /// It asks, and its program is of another release than the coordinator's: nothing is taken
    /// from it.
    Release,
}
/// A machine as `Presences` sees it, for the operator and for the program that plans.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Presence {
    pub state: State,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<Why>,
    /// How long it was away, the short absences of an unsteady one together; how long it has been
    /// heard without a break.
    pub away_ms: Decimal,
    pub steady_ms: Decimal,
    /// Whether it is one of half the machines or more that the network does not reach
    /// (`Patience::split`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub split: bool,
}

/// What a machine says of itself with each word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Word {
    #[default]
    Stays,
    Stops,
    /// It stops, and leaves the cluster.
    Leaves,
    /// It stops, and starts again by itself.
    Restarts,
    /// What a program of another release says, which counts for nothing.
    Other,
}
/// How a connection ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    /// By the other side's system.
    Closed,
    /// By the network, or by this side, which asked in vain.
    Lost,
}

struct Machine {
    /// Since its last word.
    silence: Duration,
    away: Duration,
    /// The part of the patience with it that its absences have used up, 1 being all.
    worn: f64,
    steady: Duration,
    here: bool,
    gone: bool,
    word: Word,
    /// Its connection, by number, and how it ended.
    connection: Option<(u64, Option<End>)>,
}
impl Machine {
    fn new() -> Self {
        Self {
            silence: Duration::ZERO,
            away: Duration::ZERO,
            worn: 0.0,
            steady: Duration::ZERO,
            here: false,
            gone: false,
            word: Word::Stays,
            connection: None,
        }
    }
    fn why(&self) -> Why {
        match (self.word, self.connection) {
            (Word::Stops, _) => Why::Left,
            (Word::Leaves, _) => Why::Out,
            (Word::Restarts, _) => Why::Restarts,
            (Word::Other, _) => Why::Release,
            (Word::Stays, None) => Why::Unheard,
            (Word::Stays, Some((_, None))) => Why::Busy,
            (Word::Stays, Some((_, Some(End::Closed)))) => Why::Ended,
            (Word::Stays, Some((_, Some(End::Lost)))) => Why::Unreachable,
        }
    }
    fn unreachable(&self) -> bool {
        !self.gone && self.why() == Why::Unreachable
    }
    fn pass(&mut self, step: Duration, patience: &Patience, split: bool) {
        self.silence = self.silence.saturating_add(step);
        if self.word == Word::Stays && self.silence < patience.quiet && self.connection.is_some() {
            if !std::mem::replace(&mut self.here, true) {
                self.steady = Duration::ZERO;
            }
            self.steady = self.steady.saturating_add(step);
            if self.steady >= patience.steady {
                (self.away, self.worn, self.gone) = (Duration::ZERO, 0.0, false);
            }
            return;
        }
        // (it is away since its last word, not since that was noticed)
        let more = if std::mem::replace(&mut self.here, false) {
            self.silence
        } else {
            step
        };
        self.steady = Duration::ZERO;
        self.away = self.away.saturating_add(more);
        let most = match self.why() {
            Why::Busy | Why::Restarts => patience.busy,
            Why::Unreachable if split => patience.split,
            Why::Left | Why::Out | Why::Ended | Why::Unreachable | Why::Unheard | Why::Release => {
                patience.ended
            }
        };
        self.worn += more.as_secs_f64() / most.as_secs_f64();
        self.gone |= self.silence >= most || self.worn >= 1.0;
    }
    fn presence(&self, split: bool) -> Presence {
        let ms = |d: Duration| Decimal(d.as_millis().try_into().unwrap_or(u64::MAX));
        Presence {
            state: match (self.here, self.gone) {
                (true, false) => State::Here,
                (true, true) => State::Returning,
                (false, false) => State::Quiet,
                (false, true) => State::Gone,
            },
            why: (!self.here).then(|| self.why()),
            away_ms: ms(self.away),
            steady_ms: ms(self.steady),
            split: split && !self.here && self.unreachable(),
        }
    }
}

/// Every machine that takes work in this cluster.
#[derive(Default)]
pub(crate) struct Presences {
    machines: BTreeMap<NodeId, Machine>,
    patience: Patience,
}
impl Presences {
    pub(crate) fn new(patience: Patience) -> Self {
        Self {
            machines: BTreeMap::new(),
            patience,
        }
    }
    /// The machines that there are: one that is new here is waited for from now on, one that is
    /// revoked is forgotten.
    pub(crate) fn only(&mut self, members: impl IntoIterator<Item = NodeId>) {
        let mut before = std::mem::take(&mut self.machines);
        for node in members {
            let machine = before.remove(&node).unwrap_or_else(Machine::new);
            self.machines.insert(node, machine);
        }
    }
    /// An authenticated `word` of `node` over the connection of this number. Words of a machine
    /// that is none of `only`'s say nothing.
    pub(crate) fn heard(&mut self, node: NodeId, connection: u64, word: Word) {
        if let Some(machine) = self.machines.get_mut(&node) {
            machine.silence = Duration::ZERO;
            machine.word = word;
            // (an older connection's last word may be read after a newer one's first)
            if machine.connection.is_none_or(|(n, _)| n <= connection) {
                machine.connection = Some((connection, None));
            }
        }
    }
    /// The connection of this number ended. An earlier one than the machine's latest says nothing
    /// of it.
    pub(crate) fn ended(&mut self, node: NodeId, connection: u64, end: End) {
        if let Some(machine) = self.machines.get_mut(&node)
            && let Some((n, how @ None)) = &mut machine.connection
            && *n == connection
        {
            *how = Some(end);
        }
    }
    /// `time` went by since this was last called, at most `STEP` of it counted.
    pub(crate) fn pass(&mut self, time: Duration) {
        let (step, split) = (time.min(STEP), self.split());
        for machine in self.machines.values_mut() {
            machine.pass(step, &self.patience, split);
        }
    }
    /// Whether the network reaches no more than half of the machines that are not gone. One whose
    /// program ended, or that stopped, was reached: its own system said so.
    fn split(&self) -> bool {
        let there = self.machines.values().filter(|m| !m.gone).count();
        let cut = self.machines.values().filter(|m| m.unreachable()).count();
        cut > 0 && cut * 2 >= there
    }
    pub(crate) fn of(&self, node: NodeId) -> Option<Presence> {
        self.machines.get(&node).map(|m| m.presence(self.split()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(n: u8) -> NodeId {
        format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap()
    }
    /// Three machines, the first of which is looked at while the others are heard all the time;
    /// the daemon's steps of a quarter of a second, and heartbeats every two seconds.
    struct Rig {
        all: Presences,
        connection: u64,
    }
    impl Rig {
        fn new() -> Self {
            let mut all = Presences::default();
            all.only([node(1), node(2), node(3)]);
            Self { all, connection: 1 }
        }
        fn pass(&mut self, seconds: u64) {
            for _ in 0..seconds {
                for other in [2, 3] {
                    self.all.heard(node(other), 1, Word::Stays);
                }
                for _ in 0..4 {
                    self.all.pass(Duration::from_millis(250));
                }
            }
        }
        /// `seconds` with a word every two.
        fn talks(&mut self, seconds: u64) {
            for _ in 0..seconds / 2 {
                self.all.heard(node(1), self.connection, Word::Stays);
                self.pass(2);
            }
        }
        fn end(&mut self, end: End) {
            self.all.ended(node(1), self.connection, end);
        }
        fn is(&self) -> (State, Option<Why>) {
            let p = self.all.of(node(1)).unwrap();
            assert!(!p.split);
            (p.state, p.why)
        }
    }

    #[test]
    fn a_busy_machine_is_waited_for_longer_than_one_whose_program_ended() {
        for (end, why, seconds) in [
            (None, Why::Busy, 90),
            (Some(End::Closed), Why::Ended, 30),
            (Some(End::Lost), Why::Unreachable, 30),
        ] {
            let mut r = Rig::new();
            r.talks(20);
            assert_eq!(r.is(), (State::Here, None));
            r.all.heard(node(1), 1, Word::Stays);
            if let Some(end) = end {
                r.end(end);
            }
            // (one late heartbeat is no absence)
            r.pass(5);
            assert_eq!(r.is(), (State::Here, None));
            r.pass(1);
            assert_eq!(r.is(), (State::Quiet, Some(why)));
            r.pass(seconds - 7);
            assert_eq!(r.is(), (State::Quiet, Some(why)), "{why:?}");
            r.pass(1);
            assert_eq!(r.is(), (State::Gone, Some(why)), "{why:?}");
        }
    }

    /// The network's word comes later than the silence: the wait is then the shorter one.
    #[test]
    fn a_connection_that_is_lost_while_it_is_waited_for_shortens_the_wait() {
        let mut r = Rig::new();
        r.talks(20);
        r.pass(20);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Busy)));
        r.end(End::Lost);
        r.pass(7);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Unreachable)));
        r.pass(1);
        assert_eq!(r.is(), (State::Gone, Some(Why::Unreachable)));
    }

    #[test]
    fn a_machine_that_says_it_stops_is_given_no_work_from_then_on() {
        let mut r = Rig::new();
        r.talks(20);
        r.all.heard(node(1), 1, Word::Stops);
        r.end(End::Closed);
        r.pass(1);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Left)));
        r.pass(28);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Left)));
        r.pass(1);
        assert_eq!(r.is(), (State::Gone, Some(Why::Left)));
        // (started again: it is back once it has stayed)
        r.connection = 2;
        r.talks(58);
        assert_eq!(r.is(), (State::Returning, None));
        r.talks(2);
        assert_eq!(r.is(), (State::Here, None));
        assert_eq!(r.all.of(node(1)).unwrap().away_ms.0, 0);
    }

    #[test]
    fn a_machine_that_says_it_leaves_is_told_from_one_that_stops() {
        let mut r = Rig::new();
        r.talks(20);
        r.all.heard(node(1), 1, Word::Leaves);
        r.end(End::Closed);
        r.pass(1);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Out)));
        r.pass(29);
        assert_eq!(r.is(), (State::Gone, Some(Why::Out)));
    }

    /// Each new plan starts a machine's daemon again, on a slow one for longer than one that was
    /// stopped is waited for: were it lost then, the plan without it would do the same to the next.
    #[test]
    fn a_machine_that_starts_again_by_itself_is_waited_for_as_a_busy_one() {
        let mut r = Rig::new();
        r.talks(20);
        r.all.heard(node(1), 1, Word::Restarts);
        r.end(End::Closed);
        r.pass(1);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Restarts)));
        r.pass(88);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Restarts)));
        r.pass(1);
        assert_eq!(r.is(), (State::Gone, Some(Why::Restarts)));
    }

    /// One that comes and goes is never away for long, and nothing can be served with it.
    #[test]
    fn short_absences_add_up() {
        let mut r = Rig::new();
        r.talks(20);
        let mut rounds = 0;
        while r.is().0 != State::Gone {
            r.end(End::Closed);
            r.pass(12);
            r.connection += 1;
            if r.is().0 != State::Gone {
                r.talks(20);
            }
            rounds += 1;
            assert!(rounds < 10);
        }
        assert_eq!(rounds, 3);
        // (a long load counts for little of the time that is left to one whose program ends)
        let mut r = Rig::new();
        r.talks(20);
        r.pass(43);
        r.talks(10);
        r.end(End::Closed);
        r.connection += 1;
        r.pass(12);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Ended)));
        r.pass(2);
        assert_eq!(r.is(), (State::Gone, Some(Why::Ended)));
        // (and one that stayed a whole minute between two absences starts anew)
        let mut r = Rig::new();
        for _ in 0..10 {
            r.talks(62);
            r.end(End::Closed);
            r.pass(12);
            assert_eq!(r.is(), (State::Quiet, Some(Why::Ended)));
            r.connection += 1;
        }
    }

    /// This computer slept, or its disk held this process for ten minutes: one step of it counts.
    #[test]
    fn a_time_in_which_this_process_stood_still_is_held_against_nobody() {
        let mut r = Rig::new();
        r.talks(20);
        // (its last word came two seconds before)
        for _ in 0..3 {
            r.all.pass(Duration::from_secs(600));
        }
        assert_eq!(r.is(), (State::Here, None));
        r.all.pass(Duration::from_secs(600));
        assert_eq!(r.is(), (State::Quiet, Some(Why::Busy)));
        assert_eq!(r.all.of(node(1)).unwrap().away_ms.0, 6000);
    }

    #[test]
    fn an_earlier_connections_end_and_a_strangers_word_say_nothing() {
        let mut r = Rig::new();
        r.talks(10);
        r.connection = 2;
        r.talks(10);
        r.all.ended(node(1), 1, End::Lost);
        r.pass(8);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Busy)));
        // (the first end is the one that counts: this side closes what the other ended)
        r.all.ended(node(1), 2, End::Closed);
        r.all.ended(node(1), 2, End::Lost);
        assert_eq!(r.is().1, Some(Why::Ended));
        r.all.heard(node(9), 7, Word::Stays);
        assert_eq!(r.all.of(node(9)), None);
        r.all.only([]);
        assert_eq!(r.all.of(node(1)), None);
    }

    /// The coordinator was started again: a machine that does not come is gone after the usual
    /// wait, and is no sign of a broken network.
    #[test]
    fn a_machine_that_was_never_heard_is_gone_after_the_usual_wait() {
        let mut r = Rig::new();
        r.pass(29);
        assert_eq!(r.is(), (State::Quiet, Some(Why::Unheard)));
        r.pass(1);
        assert_eq!(r.is(), (State::Gone, Some(Why::Unheard)));
        r.talks(2);
        assert_eq!(r.is(), (State::Returning, None));
    }

    /// Two of three at once: rather the network than the machines, so both are waited for longer,
    /// and one that is back within that time was never gone.
    #[test]
    fn where_half_or_more_cannot_be_reached_at_once_they_are_waited_for_longer() {
        let mut all = Presences::default();
        all.only([node(1), node(2), node(3)]);
        let pass = |all: &mut Presences, heard: &[u8], seconds: u64| {
            for _ in 0..seconds {
                for &n in heard {
                    all.heard(node(n), 1, Word::Stays);
                }
                for _ in 0..4 {
                    all.pass(Duration::from_millis(250));
                }
            }
        };
        let is = |all: &Presences, n: u8| {
            let p = all.of(node(n)).unwrap();
            (p.state, p.why, p.split)
        };
        pass(&mut all, &[1, 2, 3], 10);
        for n in [2, 3] {
            all.ended(node(n), 1, End::Lost);
        }
        pass(&mut all, &[1], 178);
        let waits = (State::Quiet, Some(Why::Unreachable), true);
        assert_eq!([is(&all, 2), is(&all, 3)], [waits; 2]);
        assert_eq!(is(&all, 1), (State::Here, None, false));
        all.heard(node(2), 2, Word::Stays);
        pass(&mut all, &[1], 1);
        assert_eq!(is(&all, 2), (State::Here, None, false));
        pass(&mut all, &[1], 1);
        // (now one of three: its time was over long ago)
        assert_eq!(is(&all, 3).0, State::Gone);

        // One of two is half as well; where its program ended, it was reached.
        for (end, seconds) in [(End::Lost, 180), (End::Closed, 30)] {
            let mut two = Presences::default();
            two.only([node(1), node(2)]);
            pass(&mut two, &[1, 2], 10);
            two.ended(node(2), 1, end);
            pass(&mut two, &[1], seconds - 2);
            assert_eq!(is(&two, 2).0, State::Quiet);
            pass(&mut two, &[1], 2);
            assert_eq!(is(&two, 2).0, State::Gone);
        }
    }
}
