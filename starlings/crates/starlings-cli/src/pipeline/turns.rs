//! #200: a stage's one engine, and whose turn it is on it. The requests in flight each have a
//! thread here, and the engine runs one thing at a time: a short call (a session begun or ended,
//! tokens made text), a prompt's chunk, or the next rows of the requests that decode, all those
//! that wait in one pass. One of the waiting threads runs that pass for all of them.
//!
//! The order: a short call goes first, but where rows or a chunk wait, the calls between two
//! passes take no longer than a pass of rows does (and the call that reaches that): requests that
//! come and go quickly slow the others' answers to half at the most. A prompt's chunk and a pass of
//! rows take turns, so a long prompt holds up no answer by more than one chunk, and the prompts'
//! chunks go in the order they came, one of each prompt in turn.
//!
//! A pass is held a moment for rows that are about to come, a part of the last pass's time at most
//! (`GATHER`), and never while a prompt's chunk waits. Two kinds are. Rows that ran together here
//! come back together, some a moment after the first: without the wait the first goes alone and the
//! bunch falls apart. And a request that is due (it left after its last pass, and was away so long
//! the time before): with more bunches than stages, one of them comes to the busiest stage a
//! moment after each pass there has begun, every time, and the bunches never meet.
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// A pass waits for the rows that are about to come at most this part of the last pass's time.
const GATHER: u32 = 4;

/// Why a thread has no turn: its request was torn down while it waited, or a thread that held
/// the engine panicked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoTurn {
    TornDown,
    Lost,
}

/// What the engine does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    Nothing,
    Call(u64),
    Chunk(u64),
    /// The rows that wait, in one pass.
    Rows,
    /// The same, at this time or once the rows that are missing have come.
    Until(Instant),
}

struct Line<R, D> {
    /// A thread has the engine.
    busy: bool,
    ticket: u64,
    /// The tickets of the short calls and of the prompts' chunks that wait, in order.
    calls: VecDeque<u64>,
    chunks: VecDeque<u64>,
    /// The rows that wait, a request's one, and when each came.
    rows: BTreeMap<u64, (R, Instant)>,
    /// What a pass gave the requests whose thread has not taken it yet.
    done: BTreeMap<u64, Option<D>>,
    /// The last pass each request had a row in.
    last: BTreeMap<u64, Last>,
    /// When the engine last came free.
    freed: Option<Instant>,
    after_chunk: bool,
    /// How long the short calls since the last pass or chunk took.
    called: Duration,
    /// The passes of rows so far, their rows, and the last one's time.
    passes: u64,
    ran: u64,
    took: Duration,
}
/// The last pass a request had a row in: its number, when it ended, and how long the request was
/// away between the two passes before it.
#[derive(Clone, Copy)]
struct Last {
    pass: u64,
    ended: Instant,
    away: Option<Duration>,
}
impl<R, D> Line<R, D> {
    fn new() -> Self {
        Self {
            busy: false,
            ticket: 0,
            calls: VecDeque::new(),
            chunks: VecDeque::new(),
            rows: BTreeMap::new(),
            done: BTreeMap::new(),
            last: BTreeMap::new(),
            freed: None,
            after_chunk: false,
            called: Duration::ZERO,
            passes: 0,
            ran: 0,
            took: Duration::ZERO,
        }
    }
    /// What the engine does next, from what waits now. Every waiting thread works it out alike.
    fn next(&self) -> Next {
        let first = self.rows.values().map(|(_, came)| *came).min();
        let others = first.is_some() || !self.chunks.is_empty();
        let call = self.calls.front();
        if let Some(&ticket) = call.filter(|_| !others || self.called <= self.took) {
            return Next::Call(ticket);
        }
        match (self.chunks.front(), first) {
            (None, None) => Next::Nothing,
            (Some(&ticket), None) => Next::Chunk(ticket),
            (Some(&ticket), Some(_)) if !self.after_chunk => Next::Chunk(ticket),
            // (a chunk waits: its time was theirs to come in)
            (Some(_), Some(_)) => Next::Rows,
            // (nor does the engine stand still for them while a call waits)
            (None, Some(_)) if call.is_some() => Next::Rows,
            (None, Some(first)) => match self.held(first) {
                Some(until) => Next::Until(until),
                None => Next::Rows,
            },
        }
    }
    /// Until when the pass of the rows that wait, the first of them here since `first`, is held
    /// for others: those of a bunch from when its first row came, those that are due from when the
    /// pass could go.
    fn held(&self, first: Instant) -> Option<Instant> {
        let part = self.took / GATHER;
        let missing = || self.last.iter().filter(|(r, _)| !self.rows.contains_key(r));
        let could_go = self.freed.map_or(first, |freed| freed.max(first));
        // (one long overdue is not waited for: it went elsewhere, or has much before it)
        let due = missing().any(|(_, last)| {
            last.away.is_some_and(|away| {
                let due = last.ended + away;
                due <= could_go + part && could_go <= due + part
            })
        });
        let bunch = missing().any(|(_, last)| {
            let mut waiting = self.rows.keys().filter_map(|r| self.last.get(r));
            waiting.any(|w| w.pass == last.pass)
        });
        match (due, bunch) {
            (true, _) => Some(could_go + part),
            (false, true) => Some(first + part),
            (false, false) => None,
        }
    }
    /// `request`'s next row came.
    fn came(&mut self, request: u64, row: R, now: Instant) {
        if let Some(last) = self.last.get_mut(&request) {
            last.away = Some(now.saturating_duration_since(last.ended));
        }
        self.rows.insert(request, (row, now));
    }
    /// The engine is free again.
    fn free(&mut self, now: Instant) {
        self.busy = false;
        self.freed = Some(now);
    }
    /// A call of `took`, or a chunk, ended.
    fn turned(&mut self, chunk: bool, took: Duration, now: Instant) {
        self.free(now);
        self.after_chunk |= chunk;
        self.called = match chunk {
            true => Duration::ZERO,
            false => self.called + took,
        };
    }
    /// The rows that wait, for the pass that begins.
    fn begin(&mut self) -> Vec<(u64, R)> {
        self.busy = true;
        let rows = std::mem::take(&mut self.rows).into_iter();
        rows.map(|(request, (row, _))| (request, row)).collect()
    }
    /// The pass of `requests`' rows ended.
    fn ended(&mut self, requests: &[u64], took: Duration, now: Instant) {
        self.free(now);
        self.after_chunk = false;
        self.called = Duration::ZERO;
        self.took = took;
        self.passes += 1;
        self.ran += requests.len() as u64;
        for request in requests {
            let away = self.last.get(request).and_then(|last| last.away);
            let last = Last {
                pass: self.passes,
                ended: now,
                away,
            };
            self.last.insert(*request, last);
        }
    }
}

/// The engine (`W`), the rows that wait for a pass (`R`) and what a pass gives each (`D`).
pub(super) struct Turns<W, R, D> {
    engine: Mutex<W>,
    line: Mutex<Line<R, D>>,
    changed: Condvar,
}
impl<W, R, D> Turns<W, R, D> {
    pub fn new(engine: W) -> Self {
        Self {
            engine: Mutex::new(engine),
            line: Mutex::new(Line::new()),
            changed: Condvar::new(),
        }
    }
    fn line(&self) -> MutexGuard<'_, Line<R, D>> {
        self.line.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// The passes of rows so far, and the rows they had.
    pub fn passes(&self) -> (u64, u64) {
        let line = self.line();
        (line.passes, line.ran)
    }
    /// Wake the threads that wait: a request of theirs was torn down.
    pub fn torn_down(&self) {
        drop(self.line());
        self.changed.notify_all();
    }
    /// A request's rows are over: no pass waits for it.
    pub fn leave(&self, request: u64) {
        self.line().last.remove(&request);
        self.changed.notify_all();
    }
    /// The engine, for a short call.
    pub fn call(&self) -> Result<Turn<'_, W, R, D>, NoTurn> {
        self.turn(None, None)
    }
    /// The engine, for a pass of `request`'s own: a prompt's chunk, or a step's drafts.
    pub fn chunk(&self, request: u64, abort: &AtomicBool) -> Result<Turn<'_, W, R, D>, NoTurn> {
        self.turn(Some(request), Some(abort))
    }
    fn turn(
        &self,
        chunk: Option<u64>,
        abort: Option<&AtomicBool>,
    ) -> Result<Turn<'_, W, R, D>, NoTurn> {
        let mut line = self.line();
        let ticket = line.ticket;
        line.ticket += 1;
        let mine = if let Some(request) = chunk {
            line.last.remove(&request);
            line.chunks.push_back(ticket);
            Next::Chunk(ticket)
        } else {
            line.calls.push_back(ticket);
            Next::Call(ticket)
        };
        loop {
            let leaves = abort.is_some_and(|a| a.load(Ordering::Acquire));
            if leaves || !line.busy && line.next() == mine {
                line.calls.retain(|t| *t != ticket);
                line.chunks.retain(|t| *t != ticket);
                if leaves {
                    drop(line);
                    self.changed.notify_all();
                    return Err(NoTurn::TornDown);
                }
                line.busy = true;
                break;
            }
            line = self.changed.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        drop(line);
        let mut turn = Turn {
            turns: self,
            engine: None,
            chunk: chunk.is_some(),
            began: Instant::now(),
        };
        turn.engine = Some(self.engine.lock().map_err(|_| NoTurn::Lost)?);
        Ok(turn)
    }
    /// `request`'s next row, in a pass with the others that wait: what the pass gave it. The
    /// thread that finds the pass due runs it, `pass`, for them all; the others wait for it.
    pub fn row(
        &self,
        request: u64,
        row: R,
        abort: &AtomicBool,
        pass: impl FnOnce(&mut W, Vec<(u64, R)>) -> Vec<(u64, D)>,
    ) -> Result<D, NoTurn> {
        let mut line = self.line();
        line.came(request, row, Instant::now());
        let mut pass = Some(pass);
        // (one that waits for this row may go now)
        self.changed.notify_all();
        loop {
            if let Some(done) = line.done.remove(&request) {
                return done.ok_or(NoTurn::Lost);
            }
            let waits = line.rows.contains_key(&request);
            if waits && abort.load(Ordering::Acquire) {
                line.rows.remove(&request);
                line.last.remove(&request);
                drop(line);
                self.changed.notify_all();
                return Err(NoTurn::TornDown);
            }
            let next = if waits && !line.busy {
                line.next()
            } else {
                Next::Nothing
            };
            let now = Instant::now();
            line = match next {
                Next::Until(at) if at > now => {
                    let waited = self.changed.wait_timeout(line, at - now);
                    waited.unwrap_or_else(|e| e.into_inner()).0
                }
                Next::Rows | Next::Until(_) => {
                    let rows = line.begin();
                    drop(line);
                    let mut lead = Lead {
                        turns: self,
                        requests: rows.iter().map(|(request, _)| *request).collect(),
                        done: Vec::new(),
                        began: Instant::now(),
                    };
                    if let (Ok(mut engine), Some(pass)) = (self.engine.lock(), pass.take()) {
                        lead.done = pass(&mut engine, rows);
                    }
                    drop(lead);
                    self.line()
                }
                _ => self.changed.wait(line).unwrap_or_else(|e| e.into_inner()),
            };
        }
    }
}

/// The engine, this thread's until it is dropped.
pub(super) struct Turn<'a, W, R, D> {
    turns: &'a Turns<W, R, D>,
    engine: Option<MutexGuard<'a, W>>,
    chunk: bool,
    began: Instant,
}
impl<W, R, D> std::ops::Deref for Turn<'_, W, R, D> {
    type Target = W;
    fn deref(&self) -> &W {
        self.engine.as_ref().expect("held until the turn ends")
    }
}
impl<W, R, D> std::ops::DerefMut for Turn<'_, W, R, D> {
    fn deref_mut(&mut self) -> &mut W {
        self.engine.as_mut().expect("held until the turn ends")
    }
}
impl<W, R, D> Drop for Turn<'_, W, R, D> {
    fn drop(&mut self) {
        self.engine = None;
        let mut line = self.turns.line();
        line.turned(self.chunk, self.began.elapsed(), Instant::now());
        drop(line);
        self.turns.changed.notify_all();
    }
}
/// A pass of rows, run by one thread for all of `requests`: each is answered when it ends,
/// however it ends (one that `done` has nothing for: that its thread was lost).
struct Lead<'a, W, R, D> {
    turns: &'a Turns<W, R, D>,
    requests: Vec<u64>,
    done: Vec<(u64, D)>,
    began: Instant,
}
impl<W, R, D> Drop for Lead<'_, W, R, D> {
    fn drop(&mut self) {
        let mut line = self.turns.line();
        line.ended(&self.requests, self.began.elapsed(), Instant::now());
        for request in &self.requests {
            line.done.insert(*request, None);
        }
        for (request, done) in self.done.drain(..) {
            line.done.insert(request, Some(done));
        }
        drop(line);
        self.turns.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    type Plain = Line<(), ()>;
    fn waits(line: &mut Plain, rows: &[u64], came: Instant) {
        line.rows.extend(rows.iter().map(|r| (*r, ((), came))));
    }
    fn shared(pass: u64, ended: Instant, away: Option<Duration>) -> Last {
        Last { pass, ended, away }
    }

    #[test]
    fn a_call_goes_first_and_chunks_and_rows_take_turns() {
        let now = Instant::now();
        let mut line = Plain::new();
        assert_eq!(line.next(), Next::Nothing);
        line.chunks.extend([4, 5]);
        waits(&mut line, &[1, 2], now);
        // two prompts and two answers: a chunk, the rows, the next prompt's chunk
        assert_eq!(line.next(), Next::Chunk(4));
        line.chunks.pop_front();
        line.after_chunk = true;
        assert_eq!(line.next(), Next::Rows);
        line.after_chunk = false;
        assert_eq!(line.next(), Next::Chunk(5));
        // a short call before either
        line.calls.push_back(6);
        assert_eq!(line.next(), Next::Call(6));
        line.calls.clear();
        // chunks alone go one after another
        line.rows.clear();
        line.after_chunk = true;
        assert_eq!(line.next(), Next::Chunk(5));
    }

    /// Calls without end (a client that opens and ends requests as fast as it can) beside rows and
    /// a prompt that always wait: the others have half of the engine's time, and neither waits
    /// longer than a pass of the other kind, a pass's time of calls and the call that passed it.
    #[test]
    fn calls_without_end_leave_half_of_the_time_to_the_rows_and_the_chunks() {
        let ms = Duration::from_millis;
        for (call, prompt) in [(1, false), (3, false), (3, true), (25, true)] {
            let start = Instant::now();
            let (mut line, mut now) = (Plain::new(), start);
            line.took = ms(10);
            let (mut passes, mut last, mut longest) = (0, start, ms(0));
            while now < start + ms(10_000) {
                line.calls = [1].into();
                line.chunks
                    .extend((prompt && line.chunks.is_empty()).then_some(2));
                if line.rows.is_empty() {
                    waits(&mut line, &[7], now);
                }
                match line.next() {
                    Next::Call(_) => {
                        now += ms(call);
                        line.turned(false, ms(call), now);
                    }
                    Next::Chunk(_) => {
                        line.chunks.clear();
                        now += ms(10);
                        line.turned(true, ms(10), now);
                    }
                    Next::Rows => {
                        line.begin();
                        now += ms(10);
                        line.ended(&[7], ms(10), now);
                        longest = longest.max(now - last);
                        (passes, last) = (passes + 1, now);
                    }
                    other => panic!("the engine stands still: {other:?}"),
                }
            }
            let between = ms(10 + call) * if prompt { 2 } else { 1 };
            assert!(
                passes > 0 && longest <= between + ms(if prompt { 20 } else { 10 }),
                "{call} ms a call, a prompt {prompt}: {passes} passes, {longest:?} between two"
            );
        }
    }

    #[test]
    fn a_pass_waits_a_part_of_the_last_ones_time_for_the_rows_that_shared_it() {
        let now = Instant::now();
        let mut line = Plain::new();
        line.took = Duration::from_millis(8);
        // requests 1 to 3 shared pass 7, 4 and 5 pass 6
        let in_pass = |pass| shared(pass, now, None);
        line.last
            .extend([(1, 7), (2, 7), (3, 7), (4, 6), (5, 6)].map(|(r, pass)| (r, in_pass(pass))));
        waits(&mut line, &[1], now);
        assert_eq!(line.next(), Next::Until(now + Duration::from_millis(2)));
        waits(&mut line, &[2], now + Duration::from_millis(1));
        // (from when the first of them came)
        assert_eq!(line.next(), Next::Until(now + Duration::from_millis(2)));
        waits(&mut line, &[3], now);
        assert_eq!(
            line.next(),
            Next::Rows,
            "all three are here: 4 and 5 are not waited for"
        );
        // one that has just begun to decode is waited for by nobody, and waits for nobody
        line.rows.clear();
        waits(&mut line, &[9], now);
        assert_eq!(line.next(), Next::Rows);
        // one that left is not waited for
        line.rows.clear();
        waits(&mut line, &[1, 2], now);
        line.last.remove(&3);
        assert_eq!(line.next(), Next::Rows);
        // and with a prompt's chunk waiting, the rows go as they are
        line.last.insert(3, in_pass(7));
        line.chunks.push_back(1);
        line.after_chunk = true;
        assert_eq!(line.next(), Next::Rows);
    }

    #[test]
    fn a_pass_waits_a_part_of_the_last_ones_time_for_a_request_that_is_due() {
        let ms = Duration::from_millis;
        let now = Instant::now();
        let mut line = Plain::new();
        // the engine comes free now; request 1 has waited for it, 2 left here 20 ms ago
        (line.took, line.freed) = (ms(20), Some(now));
        let at = |away| shared(1, now - ms(20), Some(ms(away)));
        waits(&mut line, &[1], now - ms(9));
        // due in 3 ms, a moment ago, or at the last: held for it from now on
        for away in [23, 18, 25, 15] {
            line.last.insert(2, at(away));
            assert_eq!(line.next(), Next::Until(now + ms(5)), "{away}");
        }
        // due later than the wait lasts, or long ago: not held
        for away in [26, 14, 40] {
            line.last.insert(2, at(away));
            assert_eq!(line.next(), Next::Rows, "{away}");
        }
        // here: gone at once
        line.last.insert(2, at(23));
        waits(&mut line, &[2], now + ms(1));
        assert_eq!(line.next(), Next::Rows);
    }

    /// Two stages whose pass takes 20 ms for however many rows, and eight requests that go from
    /// one to the other and back, 1 ms on the way each time, begun one, two and five at a time in
    /// time that is only counted: the rows a pass over their last 100 passes, a stage.
    fn two_stages(began: &[(u64, &[u64])]) -> [f64; 2] {
        let ms = Duration::from_millis;
        let zero = Instant::now();
        let mut lines = [Plain::new(), Plain::new()];
        let mut running: [Option<(Instant, Vec<u64>)>; 2] = [None, None];
        let mut coming: Vec<(Instant, usize, u64)> = Vec::new();
        for (at, requests) in began {
            coming.extend(requests.iter().map(|r| (zero + ms(*at), 0, *r)));
        }
        let mut now = zero;
        let mut before = [(0, 0); 2];
        while lines.iter().any(|l| l.passes < 200) {
            let mut wakes = Vec::new();
            for stage in 0..2 {
                if let Some((end, requests)) = running[stage].take_if(|(end, _)| *end <= now) {
                    lines[stage].ended(&requests, ms(20), end);
                    coming.extend(requests.iter().map(|r| (end + ms(1), 1 - stage, *r)));
                }
                coming.retain(|(at, to, request)| {
                    let here = *to == stage && *at <= now;
                    if here {
                        lines[stage].came(*request, (), *at);
                    }
                    !here
                });
                let line = &mut lines[stage];
                if line.passes == 100 && before[stage].0 == 0 {
                    before[stage] = (line.passes, line.ran);
                }
                if line.busy {
                    continue;
                }
                match line.next() {
                    Next::Until(at) if at > now => wakes.push(at),
                    Next::Rows | Next::Until(_) => {
                        let rows = line.begin().into_iter().map(|(r, ())| r).collect();
                        running[stage] = Some((now + ms(20), rows));
                    }
                    _ => {}
                }
            }
            wakes.extend(running.iter().flatten().map(|(end, _)| *end));
            wakes.extend(coming.iter().map(|(at, ..)| *at));
            now = wakes
                .into_iter()
                .min()
                .expect("something always comes")
                .max(now);
        }
        [0, 1].map(|i| {
            let (passes, ran) = before[i];
            (lines[i].ran - ran) as f64 / (lines[i].passes - passes) as f64
        })
    }

    /// Three bunches on two stages become two, wherever in the pass the third began (without the
    /// wait for a request that is due they stay three: 8 / 3 rows a pass on the stage that is
    /// never idle).
    #[test]
    fn bunches_that_miss_each_other_by_a_moment_meet() {
        for second in (0..60).step_by(3) {
            for third in (0..60).step_by(3) {
                let rows = two_stages(&[(0, &[1]), (second, &[2, 3]), (third, &[4, 5, 6, 7, 8])]);
                assert!(
                    rows.iter().all(|r| *r >= 3.9),
                    "{second} {third}: {rows:.2?} rows a pass"
                );
            }
        }
    }

    /// Eight requests on threads of their own, two of them reading prompts meanwhile: every row
    /// gets its own answer, no two things run at once, and the rows of a step share their passes.
    #[test]
    fn every_row_is_answered_once_and_the_passes_are_shared() {
        let turns: Turns<Vec<u64>, u64, u64> = Turns::new(Vec::new());
        let running = AtomicBool::new(false);
        let alone = |work: &dyn Fn()| {
            assert!(!running.swap(true, Ordering::AcqRel), "two at once");
            work();
            running.store(false, Ordering::Release);
        };
        let pass = |engine: &mut Vec<u64>, rows: Vec<(u64, u64)>| {
            alone(&|| thread::sleep(Duration::from_millis(3)));
            engine.push(rows.len() as u64);
            rows.into_iter().map(|(r, x)| (r, x * 10 + r)).collect()
        };
        let never = AtomicBool::new(false);
        const STEPS: u64 = 40;
        thread::scope(|threads| {
            for request in 0..8u64 {
                let (turns, never, pass, alone) = (&turns, &never, &pass, &alone);
                threads.spawn(move || {
                    for _ in 0..(if request < 2 { 5 } else { 1 }) {
                        let _turn = turns.chunk(request, never).unwrap();
                        alone(&|| thread::sleep(Duration::from_millis(2)));
                    }
                    for x in 0..STEPS {
                        let got = turns.row(request, x, never, pass).unwrap();
                        assert_eq!(got, x * 10 + request);
                        let _call = turns.call().unwrap();
                        alone(&|| ());
                    }
                    turns.leave(request);
                });
            }
        });
        let (passes, rows) = turns.passes();
        assert_eq!(rows, 8 * STEPS);
        assert_eq!(turns.engine.lock().unwrap().iter().sum::<u64>(), rows);
        let mean = rows as f64 / passes as f64;
        assert!(
            mean > 4.0,
            "{rows} rows in {passes} passes: {mean:.2} a pass"
        );
    }

    /// A request torn down while it waits leaves the line at once, and nothing waits for it; a
    /// thread that panics in a pass leaves every row of it an answer (that it was lost).
    #[test]
    fn a_torn_down_request_leaves_the_line_and_a_lost_pass_answers_its_rows() {
        let turns: Turns<(), u64, u64> = Turns::new(());
        let gone = AtomicBool::new(false);
        let never = AtomicBool::new(false);
        let same = |_: &mut (), rows: Vec<(u64, u64)>| rows;
        thread::scope(|threads| {
            let held = turns.call().unwrap();
            let (turns, gone) = (&turns, &gone);
            let row = threads.spawn(move || turns.row(1, 1, gone, same));
            let chunk = threads.spawn(move || turns.chunk(2, gone).err());
            while turns.line().rows.is_empty() || turns.line().chunks.is_empty() {
                thread::sleep(Duration::from_millis(1));
            }
            gone.store(true, Ordering::Release);
            turns.torn_down();
            assert_eq!(row.join().unwrap(), Err(NoTurn::TornDown));
            assert_eq!(chunk.join().unwrap(), Some(NoTurn::TornDown));
            drop(held);
        });
        assert_eq!(turns.row(3, 7, &never, same), Ok(7));
        thread::scope(|threads| {
            let (turns, never) = (&turns, &never);
            let held = turns.call().unwrap();
            let rows: Vec<_> = (0..3u64)
                .map(|request| {
                    threads.spawn(move || {
                        let r = turns.row(request, 0, never, |_, _| panic!("a planted panic"));
                        r.err()
                    })
                })
                .collect();
            while turns.line().rows.len() < 3 {
                thread::sleep(Duration::from_millis(1));
            }
            drop(held);
            let lost: Vec<_> = rows.into_iter().map(|r| r.join().ok().flatten()).collect();
            // (the thread that ran the pass is the one that panicked)
            assert_eq!(lost.iter().filter(|l| l.is_none()).count(), 1, "{lost:?}");
            assert_eq!(lost.iter().filter(|l| **l == Some(NoTurn::Lost)).count(), 2);
        });
        // the engine is not to be trusted after it
        assert_eq!(turns.call().err(), Some(NoTurn::Lost));
    }
}
