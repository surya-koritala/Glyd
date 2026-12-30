//! What a stage notes of its steps for one request: when a step's input was there, when its pass
//! of the engine began and ended, and when its output was sent. In memory, and for that request
//! alone.
use starlings_protocol::TokenIds;
use std::time::Instant;

/// The first steps are kept one by one.
const ALONE: usize = 64;
/// The most entries a request has; past them the later ones are joined by twos.
const MOST: usize = 256;
/// The numbers of an entry.
const FIELDS: usize = 6;
/// Times are counted in these: a number of an entry has 24 bits, which are then 167 seconds.
const UNIT_US: u128 = 10;
const LARGEST: u32 = (1 << 24) - 1;

/// One step, or some that follow each other, taken together: from when, and for how long each of
/// the four things a stage does with a step took. All in `UNIT_US`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entry {
    pub steps: u32,
    /// Since the stage took the request.
    pub from: u32,
    /// The machine before had not sent the input yet, or it was on its way.
    pub waited: u32,
    /// It was there, and other requests' passes ran.
    pub queued: u32,
    pub engine: u32,
    /// The output was given to the network.
    pub sent: u32,
}
impl Entry {
    fn join(&mut self, next: Entry) {
        let add = |a: &mut u32, b: u32| *a = a.saturating_add(b).min(LARGEST);
        add(&mut self.steps, next.steps);
        add(&mut self.waited, next.waited);
        add(&mut self.queued, next.queued);
        add(&mut self.engine, next.engine);
        add(&mut self.sent, next.sent);
    }
    #[cfg(test)]
    fn all(&self) -> u32 {
        [self.waited, self.queued, self.engine, self.sent]
            .into_iter()
            .fold(0, u32::saturating_add)
    }
}

/// The steps of one request on one stage.
#[derive(Debug)]
pub(crate) struct Steps {
    began: Instant,
    entries: Vec<Entry>,
    /// The steps an entry past the first `ALONE` takes.
    each: u32,
}
impl Steps {
    pub fn new(began: Instant) -> Self {
        Self {
            began,
            entries: Vec::new(),
            each: 1,
        }
    }
    /// One more step: it was waited for since `from`, its input was `there`, the engine `ran` from
    /// and to, and its output was `sent`. Times out of order count as none.
    pub fn note(&mut self, from: Instant, there: Instant, ran: [Instant; 2], sent: Instant) {
        let since = |a: Instant, b: Instant| {
            let units = b.saturating_duration_since(a).as_micros() / UNIT_US;
            u32::try_from(units).unwrap_or(LARGEST).min(LARGEST)
        };
        let step = Entry {
            steps: 1,
            from: since(self.began, from),
            waited: since(from, there),
            queued: since(there, ran[0]),
            engine: since(ran[0], ran[1]),
            sent: since(ran[1], sent),
        };
        self.push(step);
    }
    fn push(&mut self, step: Entry) {
        let past = self.entries.len() > ALONE;
        if let Some(last) = self.entries.last_mut()
            && past
            && last.steps < self.each
        {
            return last.join(step);
        }
        if self.entries.len() == MOST {
            let later = self.entries.split_off(ALONE);
            self.entries.extend(later.chunks(2).map(|two| {
                let mut one = two[0];
                two[1..].iter().for_each(|&next| one.join(next));
                one
            }));
            self.each *= 2;
        }
        self.entries.push(step);
    }
    /// The entries as one string of a record.
    pub fn packed(&self) -> TokenIds {
        let numbers = |e: &Entry| [e.steps, e.from, e.waited, e.queued, e.engine, e.sent];
        TokenIds(self.entries.iter().flat_map(numbers).collect())
    }
}

/// The entries another machine sent. None: they are not of this form.
pub(crate) fn read(packed: &TokenIds) -> Option<Vec<Entry>> {
    if !packed.len().is_multiple_of(FIELDS) || packed.len() > MOST * FIELDS {
        return None;
    }
    let entry = |n: &[u32]| Entry {
        steps: n[0],
        from: n[1],
        waited: n[2],
        queued: n[3],
        engine: n[4],
        sent: n[5],
    };
    Some(packed.chunks_exact(FIELDS).map(entry).collect())
}
/// The same entries, each two that follow each other joined.
pub(crate) fn halved(packed: &TokenIds) -> TokenIds {
    let mut steps = Steps::new(Instant::now());
    let two = |two: &[Entry]| {
        let mut one = two[0];
        two[1..].iter().for_each(|&next| one.join(next));
        one
    };
    steps.entries = read(packed)
        .unwrap_or_default()
        .chunks(2)
        .map(two)
        .collect();
    steps.packed()
}
/// So many of an entry's units, in milliseconds.
pub(crate) fn ms(units: u64) -> f64 {
    units as f64 * UNIT_US as f64 / 1e3
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn made(n: u32) -> Steps {
        let began = Instant::now();
        let mut steps = Steps::new(began);
        for k in 0..n {
            // a millisecond a step: 100 us each thing but the engine's 700
            let at = |us: u64| began + Duration::from_micros(1000 * u64::from(k) + us);
            steps.note(at(0), at(100), [at(200), at(900)], at(1000));
        }
        steps
    }

    /// However many steps there are, none is lost, the first are there one by one, and what was
    /// joined follows on without a gap.
    #[test]
    fn a_long_reply_keeps_its_first_steps_and_every_time() {
        for n in [0, 1, 63, 64, 65, 256, 257, 300, 1024, 1100, 5000] {
            let steps = made(n);
            let entries = read(&steps.packed()).unwrap();
            assert!(entries.len() <= MOST, "{n}");
            assert_eq!(entries, steps.entries);
            assert_eq!(entries.iter().map(|e| e.steps).sum::<u32>(), n);
            assert_eq!(entries.iter().map(|e| e.engine).sum::<u32>(), 70 * n);
            assert!(entries.iter().take(ALONE).all(|e| e.steps == 1), "{n}");
            let mut at = 0;
            for e in &entries {
                assert_eq!((e.from, e.all()), (at, 100 * e.steps), "{n}");
                at += e.all();
            }
        }
        assert!(made(5000).entries.len() > MOST / 2);
    }

    /// The most a request can have fits beside the rest of a report.
    #[test]
    fn a_request_s_steps_are_bounded() {
        let text = serde_json::to_string(&made(100_000).packed()).unwrap();
        assert!(text.len() < 7 * 1024, "{}", text.len());
    }

    /// Times that run backwards count as none, a time past what a number holds is the largest, and
    /// what another machine sends is read whole or not at all.
    #[test]
    fn odd_times_and_damaged_entries_do_no_harm() {
        let began = Instant::now() + Duration::from_secs(1000);
        let at = |s: u64| began + Duration::from_secs(s);
        let mut steps = Steps::new(began);
        steps.note(at(5), at(4), [at(3), at(2)], at(1));
        steps.note(at(0), at(500), [at(500), at(500)], at(500));
        let entries = &steps.entries;
        assert_eq!((entries[0].from, entries[0].all()), (500_000, 0));
        assert_eq!(entries[1].waited, LARGEST);
        assert_eq!(read(&vec![1; 7].into()), None);
        assert_eq!(read(&vec![1; FIELDS * (MOST + 1)].into()), None);
        assert_eq!(read(&Vec::new().into()), Some(Vec::new()));
    }
}
