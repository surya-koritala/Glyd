//! The machines that ask the first one of a cluster to be let in: one question on its screen at a
//! time, a short line behind it, and limits on how often one address and all of them together may
//! ask, so that a flood neither fills the screen nor keeps the others out for long. It reads no
//! clock: every call is given the time.
use starlings_security::{client_key, pairing::Refusal};
use std::{
    collections::{BTreeMap, VecDeque},
    net::IpAddr,
    time::{Duration, Instant},
};

/// The most machines that wait at once, the one on the screen among them; one for each address
/// (`client_key`: a whole IPv6 /64 is one).
pub const LINE: usize = 8;
/// How long a question is open, and a machine waits for its turn in all.
pub const ANSWER: Duration = Duration::from_secs(600);
/// How long a question is open where others wait behind it.
pub const ANSWER_BESIDE: Duration = Duration::from_secs(120);
/// How long an address waits after its first no; twice as long after each more, up to `WAIT_MOST`.
pub const WAIT: Duration = Duration::from_secs(30);
pub const WAIT_MOST: Duration = Duration::from_secs(600);
/// The machines heard in any `WINDOW`: of one address, and of all.
pub const WINDOW: Duration = Duration::from_secs(600);
pub const TRIES: usize = 6;
pub const TRIES_ALL: usize = 40;

/// How long a question is on the screen before a line answers it: one typed sooner was typed for
/// what stood there before.
pub const READ: Duration = Duration::from_secs(1);

/// What a typed line was to the question on the screen.
#[derive(Debug, PartialEq, Eq)]
pub enum Answer<G> {
    Yes(G),
    No(G),
    /// The machine that was on the screen went; the line may have been meant for it, and is for no
    /// other.
    TooLate,
    /// It answers nothing: no question is open, or it was typed as this one was put (`READ`), or it
    /// is neither yes nor no.
    Other,
}
/// Why a machine that waited does no more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Left {
    Gone,
    Unanswered,
}
struct Waits<G> {
    from: IpAddr,
    guest: G,
    since: Instant,
}
pub struct Guests<G> {
    line: VecDeque<Waits<G>>,
    /// Since when the first of the line is on the screen.
    asked: Option<Instant>,
    /// The machine on the screen went unanswered: no other is asked about before a line is typed,
    /// so that an answer on its way to that one lets no other in.
    went: bool,
    /// The machines heard within `WINDOW`, oldest first: at most `TRIES_ALL`.
    heard: VecDeque<(Instant, IpAddr)>,
    /// The addresses told no: how often, and until when they wait. One entry for each no typed.
    refused: BTreeMap<IpAddr, (u32, Instant)>,
    /// When the operator was last told that more asked than are heard.
    said: Option<Instant>,
}
impl<G> Default for Guests<G> {
    fn default() -> Self {
        Self {
            line: VecDeque::new(),
            asked: None,
            went: false,
            heard: VecDeque::new(),
            refused: BTreeMap::new(),
            said: None,
        }
    }
}
impl<G> Guests<G> {
    /// `guest`, from `from`, joins the line, or is given back with why it does not.
    pub fn arrive(&mut self, from: IpAddr, guest: G, now: Instant) -> Result<(), (G, Refusal)> {
        let from = client_key(from);
        while self
            .heard
            .front()
            .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= WINDOW)
        {
            self.heard.pop_front();
        }
        self.refused
            .retain(|_, (_, until)| now.saturating_duration_since(*until) < WAIT_MOST);
        if let Some((_, until)) = self.refused.get(&from)
            && let Some(left) = until.checked_duration_since(now)
            && !left.is_zero()
        {
            return Err((guest, Refusal::Wait(left.as_secs() as u32 + 1)));
        }
        if self.line.len() >= LINE || self.line.iter().any(|w| w.from == from) {
            return Err((guest, Refusal::Busy));
        }
        if self.heard.len() >= TRIES_ALL
            || self.heard.iter().filter(|(_, f)| *f == from).count() >= TRIES
        {
            return Err((guest, Refusal::Many));
        }
        self.heard.push_back((now, from));
        self.line.push_back(Waits {
            from,
            guest,
            since: now,
        });
        Ok(())
    }
    /// Whether the operator is to be told that no more machines are heard for a while: once in a
    /// `WINDOW`.
    pub fn crowded(&mut self, now: Instant) -> bool {
        let tell = self.heard.len() >= TRIES_ALL
            && self
                .said
                .is_none_or(|at| now.saturating_duration_since(at) >= WINDOW);
        if tell {
            self.said = Some(now);
        }
        tell
    }
    /// Takes out those that went (`gone`) and those whose time is over; the first of what it
    /// gives was on the screen where `true` stands beside it.
    pub fn tend(
        &mut self,
        now: Instant,
        mut gone: impl FnMut(&mut G) -> bool,
    ) -> Vec<(G, Left, bool)> {
        let beside = self.line.len() > 1;
        let (mut kept, mut left) = (VecDeque::new(), Vec::new());
        for (k, mut waits) in std::mem::take(&mut self.line).into_iter().enumerate() {
            let shown = if k == 0 { self.asked } else { None };
            let late = now.saturating_duration_since(waits.since) >= ANSWER
                || shown
                    .is_some_and(|at| beside && now.saturating_duration_since(at) >= ANSWER_BESIDE);
            let why = if gone(&mut waits.guest) {
                Left::Gone
            } else if late {
                Left::Unanswered
            } else {
                kept.push_back(waits);
                continue;
            };
            if shown.is_some() {
                self.asked = None;
                self.went = true;
            }
            left.push((waits.guest, why, shown.is_some()));
        }
        self.line = kept;
        left
    }
    /// The machine to put on the screen now, where none is there, one waits and nothing is to be
    /// typed first (`held`); `shown` says when it is there.
    pub fn next(&mut self) -> Option<&mut G> {
        if self.asked.is_some() || self.went {
            return None;
        }
        self.line.front_mut().map(|w| &mut w.guest)
    }
    /// Its question is on the screen since `now`.
    pub fn shown(&mut self, now: Instant) {
        if !self.line.is_empty() {
            self.asked = Some(now);
        }
    }
    /// The next in line, before its question was shown, taken out.
    pub fn skip(&mut self) -> Option<G> {
        match self.asked {
            Some(_) => None,
            None => self.line.pop_front().map(|w| w.guest),
        }
    }
    /// Whether a machine waits that is asked about only once a line is typed.
    pub fn held(&self) -> bool {
        self.went && !self.line.is_empty()
    }
    /// The machine on the screen.
    pub fn asked(&self) -> Option<&G> {
        self.asked?;
        self.line.front().map(|w| &w.guest)
    }
    /// What `line`, typed at `typed`, is to the question on the screen. Nothing typed is a no.
    pub fn answer(&mut self, line: &str, typed: Instant, now: Instant) -> Answer<G> {
        let line = line.trim().to_ascii_lowercase();
        let yes = match line.as_str() {
            "y" | "yes" => true,
            "" | "n" | "no" => false,
            _ => return Answer::Other,
        };
        if std::mem::take(&mut self.went) {
            return Answer::TooLate;
        }
        let Some(asked) = self.asked else {
            return Answer::Other;
        };
        if typed < asked + READ {
            return Answer::Other;
        }
        self.asked = None;
        let Some(waits) = self.line.pop_front() else {
            return Answer::Other;
        };
        if yes {
            return Answer::Yes(waits.guest);
        }
        let (times, until) = self.refused.entry(waits.from).or_insert((0, now));
        *until = now + WAIT.saturating_mul(1 << (*times).min(16)).min(WAIT_MOST);
        *times = times.saturating_add(1);
        Answer::No(waits.guest)
    }
    /// Every machine that still waits, as the cluster is full or ended.
    pub fn close(&mut self) -> Vec<G> {
        self.asked = None;
        self.line.drain(..).map(|w| w.guest).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(last: u8) -> IpAddr {
        IpAddr::from([192, 168, 1, last])
    }
    fn at(start: Instant, seconds: u64) -> Instant {
        start + Duration::from_secs(seconds)
    }
    fn refusal(r: Result<(), (&'static str, Refusal)>) -> Option<Refusal> {
        r.err().map(|(_, why)| why)
    }
    impl Guests<&'static str> {
        /// The next machine, put on the screen at `now`.
        fn put(&mut self, now: Instant) -> Option<&'static str> {
            let next = self.next().map(|g| *g);
            if next.is_some() {
                self.shown(now);
            }
            next
        }
        fn typed(&mut self, line: &str, now: Instant) -> Answer<&'static str> {
            self.answer(line, now, now)
        }
    }

    #[test]
    fn one_question_at_a_time_and_a_yes_is_for_the_machine_on_the_screen() {
        let t = Instant::now();
        let mut guests = Guests::default();
        assert_eq!(guests.typed("y", t), Answer::Other);
        guests.arrive(ip(1), "one", t).unwrap();
        guests.arrive(ip(2), "two", t).unwrap();
        // (nothing is asked before it is put on the screen)
        assert_eq!(guests.typed("y", t), Answer::Other);
        assert_eq!(guests.put(at(t, 5)), Some("one"));
        assert_eq!(guests.put(at(t, 5)), None);
        // typed before the question was there, or as it came: no answer, and the question stays
        assert_eq!(guests.answer("y", at(t, 4), at(t, 7)), Answer::Other);
        let as_it_came = at(t, 6) - Duration::from_millis(1);
        assert_eq!(guests.typed("y", as_it_came), Answer::Other);
        assert_eq!(guests.asked(), Some(&"one"));
        // neither yes nor no (a code, pasted meanwhile): no answer
        assert_eq!(guests.typed("eyJub2Rl", at(t, 7)), Answer::Other);
        assert_eq!(guests.typed(" Y ", at(t, 7)), Answer::Yes("one"));
        // the next is not asked of by the answer to the first
        assert_eq!(guests.typed("y", at(t, 7)), Answer::Other);
        assert_eq!(guests.put(at(t, 7)), Some("two"));
        assert_eq!(guests.typed("y", at(t, 7)), Answer::Other);
        assert_eq!(guests.typed("", at(t, 9)), Answer::No("two"));
        assert_eq!(guests.put(at(t, 9)), None);
    }
    /// The one on the screen goes as the operator types: whenever that line comes, it lets no other
    /// in, and none is asked about before it came.
    #[test]
    fn a_yes_to_a_machine_that_went_lets_no_other_in() {
        let t = Instant::now();
        let mut guests = Guests::default();
        guests.arrive(ip(1), "one", t).unwrap();
        guests.arrive(ip(2), "two", t).unwrap();
        guests.put(t);
        assert_eq!(
            guests.tend(at(t, 1), |g| *g == "one"),
            [("one", Left::Gone, true)]
        );
        assert_eq!(guests.put(at(t, 60)), None);
        assert!(guests.held());
        // (a code is a code, and the line still comes)
        assert_eq!(guests.typed("eyJub2Rl", at(t, 60)), Answer::Other);
        assert_eq!(guests.typed("y", at(t, 60)), Answer::TooLate);
        assert_eq!(guests.put(at(t, 61)), Some("two"));
        // one that waits behind it goes without touching the question
        guests.arrive(ip(3), "three", at(t, 61)).unwrap();
        assert_eq!(
            guests.tend(at(t, 62), |g| *g == "three"),
            [("three", Left::Gone, false)]
        );
        assert_eq!(guests.typed("y", at(t, 62)), Answer::Yes("two"));
        // the last one went: the line is for nobody
        guests.arrive(ip(4), "four", at(t, 63)).unwrap();
        guests.put(at(t, 63));
        guests.tend(at(t, 64), |_| true);
        assert!(!guests.held());
        assert_eq!(guests.typed("y", at(t, 65)), Answer::TooLate);
        assert_eq!(guests.typed("y", at(t, 65)), Answer::Other);
    }
    #[test]
    fn a_no_makes_its_address_wait_twice_as_long_each_time() {
        let t = Instant::now();
        let mut guests = Guests::default();
        let mut now = t;
        for wait in [30, 60, 120, 240, 480, 600, 600] {
            // (past the limit on tries: that one has a test of its own)
            guests.heard.clear();
            guests.arrive(ip(1), "one", now).unwrap();
            guests.put(now);
            now = at(now, 2);
            assert_eq!(guests.typed("n", now), Answer::No("one"));
            let left = refusal(guests.arrive(ip(1), "one", now));
            assert_eq!(left, Some(Refusal::Wait(wait + 1)));
            assert_eq!(
                refusal(guests.arrive(ip(1), "one", at(now, u64::from(wait) - 1))),
                Some(Refusal::Wait(2))
            );
            // another address does not wait
            guests.arrive(ip(2), "two", now).unwrap();
            assert_eq!(guests.close(), ["two"]);
            now = at(now, u64::from(wait));
        }
        // forgotten once it has let the cluster be for as long as the longest wait
        now = at(now, WAIT_MOST.as_secs());
        guests.arrive(ip(1), "one", now).unwrap();
        assert!(guests.refused.is_empty());
    }
    /// A machine that asks again as soon as it is heard, and an operator who always says no: five
    /// questions in the first ten minutes, then one in ten minutes.
    #[test]
    fn a_machine_always_told_no_is_seldom_on_the_screen() {
        let t = Instant::now();
        let mut guests = Guests::default();
        let mut asked = Vec::new();
        for second in 0..7200 {
            let now = at(t, second);
            if guests.arrive(ip(1), "one", now).is_ok() {
                guests.put(now - READ);
                assert_eq!(guests.typed("n", now), Answer::No("one"));
                asked.push(second);
            }
        }
        assert_eq!(asked.iter().filter(|s| **s < 600).count(), 5);
        assert!(asked[5..].windows(2).all(|w| w[1] - w[0] >= 600));
    }
    #[test]
    fn an_address_has_one_place_in_a_line_of_eight() {
        let t = Instant::now();
        let mut guests = Guests::default();
        guests.arrive(ip(1), "one", t).unwrap();
        assert_eq!(
            refusal(guests.arrive(ip(1), "again", t)),
            Some(Refusal::Busy)
        );
        // one IPv6 /64 is one address, and an IPv4 address in IPv6's words is itself
        guests.arrive("fd00::1".parse().unwrap(), "six", t).unwrap();
        assert_eq!(
            refusal(guests.arrive("fd00::2".parse().unwrap(), "six", t)),
            Some(Refusal::Busy)
        );
        assert_eq!(
            refusal(guests.arrive("::ffff:192.168.1.1".parse().unwrap(), "one", t)),
            Some(Refusal::Busy)
        );
        for k in 2..8 {
            guests.arrive(ip(k), "more", t).unwrap();
        }
        assert_eq!(guests.line.len(), LINE);
        assert_eq!(
            refusal(guests.arrive(ip(99), "late", t)),
            Some(Refusal::Busy)
        );
        // (being turned away for the line is not counted as heard)
        assert_eq!(guests.heard.len(), LINE);
        guests.put(t);
        guests.typed("n", at(t, 2));
        guests.arrive(ip(99), "late", t).unwrap();
    }
    /// A flood from many addresses: at most `TRIES_ALL` questions in a window, whatever comes, the
    /// operator told once; and none holds the screen for more than its time.
    #[test]
    fn a_flood_fills_neither_the_screen_nor_the_line() {
        let t = Instant::now();
        let mut guests = Guests::default();
        let (mut questions, mut told, mut longest) = (0, 0, Duration::ZERO);
        let mut shown = t;
        for second in 0..WINDOW.as_secs() {
            let now = at(t, second);
            for k in 0..32 {
                let from = IpAddr::from([10, 0, (second % 200) as u8, k]);
                let _ = guests.arrive(from, "flood", now);
            }
            told += usize::from(guests.crowded(now));
            for (_, why, on_screen) in guests.tend(now, |_| false) {
                assert_eq!(why, Left::Unanswered);
                if on_screen {
                    longest = longest.max(now - shown);
                }
            }
            if guests.put(now).is_some() {
                questions += 1;
                shown = now;
            }
            // (an operator says no every ten seconds for the first half, and then once a minute)
            if second % if second < 300 { 10 } else { 60 } == 9 {
                guests.typed("n", now);
            }
        }
        assert!(
            (8..=TRIES_ALL).contains(&questions),
            "{questions} questions"
        );
        assert!(guests.heard.len() <= TRIES_ALL);
        assert_eq!(told, 1);
        assert!(longest <= ANSWER_BESIDE, "{longest:?}");
        // and it is over once the window is
        guests.close();
        let after = at(t, 2 * WINDOW.as_secs());
        guests.typed("", after);
        guests.arrive(ip(1), "honest", after).unwrap();
        assert_eq!(guests.put(after), Some("honest"));
    }
    #[test]
    fn one_address_is_heard_six_times_in_a_window() {
        let t = Instant::now();
        let mut guests = Guests::default();
        for k in 0..TRIES as u64 {
            guests.arrive(ip(1), "one", at(t, k)).unwrap();
            guests.tend(at(t, k), |_| true);
        }
        let later = at(t, TRIES as u64);
        assert_eq!(
            refusal(guests.arrive(ip(1), "one", later)),
            Some(Refusal::Many)
        );
        assert!(!guests.crowded(later));
        guests.arrive(ip(2), "two", later).unwrap();
        guests
            .arrive(ip(1), "one", at(t, WINDOW.as_secs()))
            .unwrap();
    }
    #[test]
    fn a_question_nobody_answers_is_taken_off() {
        let t = Instant::now();
        let mut guests = Guests::default();
        guests.arrive(ip(1), "one", t).unwrap();
        guests.put(t);
        let last = ANSWER.as_secs() - 1;
        // alone, it stays for its whole time
        assert!(guests.tend(at(t, last), |_| false).is_empty());
        assert_eq!(
            guests.tend(at(t, last + 1), |_| false),
            [("one", Left::Unanswered, true)]
        );
        // with one behind it, for less
        guests.arrive(ip(1), "one", at(t, 700)).unwrap();
        guests.arrive(ip(2), "two", at(t, 700)).unwrap();
        assert_eq!(guests.typed("n", at(t, 700)), Answer::TooLate);
        guests.put(at(t, 700));
        let beside = 700 + ANSWER_BESIDE.as_secs();
        assert!(guests.tend(at(t, beside - 1), |_| false).is_empty());
        assert_eq!(
            guests.tend(at(t, beside), |_| false),
            [("one", Left::Unanswered, true)]
        );
    }
    /// One whose words cannot be told (it went between two looks) is taken out before it is shown.
    #[test]
    fn a_machine_that_cannot_be_shown_is_skipped() {
        let t = Instant::now();
        let mut guests = Guests::default();
        guests.arrive(ip(1), "one", t).unwrap();
        guests.arrive(ip(2), "two", t).unwrap();
        assert_eq!(guests.next().map(|g| *g), Some("one"));
        assert_eq!(guests.skip(), Some("one"));
        assert_eq!(guests.put(t), Some("two"));
        assert_eq!(guests.skip(), None);
        assert!(!guests.held());
    }
}
