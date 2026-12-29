//! What one machine of a cluster downloads or deletes because its operator said so (#200), one step
//! at a time.
//!
//! Nothing here reads a clock or a disk, asks a network or starts a program. `Fetches::pass` is told
//! what is asked of this machine, what it has of each model and how much time went by, and answers
//! with what is to be done; a program that ended is told back (`ended`). Without an ask nothing is
//! downloaded and nothing is deleted, and an ask that is taken back ends what it began.
use serde::{Deserialize, Serialize};
use starlings_protocol::{Digest, RequestId as Id};
use std::collections::BTreeMap;
use std::time::Duration;

/// The asks to one machine at once.
pub const MOST_TASKS: usize = 4;
/// The downloads that run beside each other; the others wait for their turn.
const AT_ONCE: usize = 2;
/// One that failed is tried again after this, twice as long each time that nothing more of it came,
const AGAIN: Duration = Duration::from_secs(15);
/// ... and after this at the longest.
const MOST_AGAIN: Duration = Duration::from_secs(300);
/// The time one pass counts for at most: a machine that slept does not try all at once.
const STEP: Duration = Duration::from_secs(1);
/// The bytes of a reason, cut where it is longer: one from each machine fits one answer.
pub const MOST_WHY: usize = 96;
/// Why a model's files are not deleted that is served here, or is about to be.
pub const IN_USE: &str = "a model that runs here needs these files";
/// What stays free on a disk beside the files.
const SPARE: u64 = 2 << 30;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum What {
    Fetch,
    Delete,
}
/// One model that this machine is to have, or to have no more.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub id: Id,
    pub what: What,
    /// None: whatever the Hub has under this name now. The first machine brings a model so, and the
    /// others then bring the same files.
    pub files: Option<Digest>,
    /// Its name on the Hub, and the revision of `files`.
    pub hub: (String, Option<String>),
    /// The bytes of all its files; 0 where nobody knows them yet.
    pub bytes: u64,
}

/// How a task stands.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum State {
    Waiting,
    Running,
    /// It goes on by itself once this is over.
    Paused {
        why: String,
    },
    /// The model is here, whole; or, for a delete, gone.
    Done,
    /// A download is tried again after a while; a delete is not.
    Failed {
        why: String,
    },
    /// The model is here in a folder that this machine can only read: nothing is downloaded, and
    /// nothing is deleted.
    ReadOnly,
}
impl State {
    /// Why it stands so, where that is said.
    pub fn why(&self) -> &str {
        match self {
            Self::Paused { why } | Self::Failed { why } => why,
            _ => "",
        }
    }
    /// The same, its reason one short line whoever wrote it.
    pub fn in_a_line(self) -> Self {
        match self {
            Self::Paused { why } => paused(&why),
            Self::Failed { why } => failed(&why),
            other => other,
        }
    }
    /// Whether nothing more comes of it.
    pub fn through(&self, what: What) -> bool {
        match self {
            Self::Done | Self::ReadOnly => true,
            Self::Failed { .. } => what == What::Delete,
            _ => false,
        }
    }
}
/// One line of at most `MOST_WHY` bytes of it.
pub fn cut(why: &str) -> String {
    crate::cluster_plan::line(why, MOST_WHY)
}
fn paused(why: &str) -> State {
    State::Paused { why: cut(why) }
}
pub fn failed(why: &str) -> State {
    State::Failed { why: cut(why) }
}

/// What this machine has of a model now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Seen {
    /// Whether all its files are here, and the right ones; None: nobody has looked yet, or since the
    /// last download ended.
    pub whole: Option<bool>,
    /// The bytes of it that are here, of a download that was cut off too.
    pub held: u64,
    /// A model that is served here, or is about to be, is in the same folder.
    pub used: bool,
    /// Its folder, or the one it would be in, can be written to.
    pub writes: bool,
    /// Which disk that is on, and what is free there.
    pub disk: u64,
    pub free: u64,
}

/// What is to be done next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The download starts, as a program of its own; `ended` says when it is over.
    Start(Id),
    /// ... and is ended. Said until `ended`.
    Stop(Id),
    /// The model's files are deleted; `ended` says what came of it.
    Delete(Id),
}

struct Job {
    task: Task,
    state: State,
    /// Its program runs, or its files are being deleted.
    runs: bool,
    /// The program said that all is here: the files are looked at before it is believed.
    came: bool,
    /// What was here as the last try began.
    began: u64,
    /// The time until the next try, and what that was before.
    left: Duration,
    again: Duration,
}
/// The tasks of this machine.
#[derive(Default)]
pub struct Fetches {
    jobs: BTreeMap<Id, Job>,
    /// In the order they were asked for.
    asked: Vec<Task>,
}
/// What this machine has of the model of each task. Another task by the same id is another one.
pub type AllSeen = Vec<(Task, Seen)>;
fn seen_of(seen: &[(Task, Seen)], task: &Task) -> Option<Seen> {
    seen.iter()
        .find(|(of, _)| of == task)
        .map(|(_, seen)| *seen)
}

impl Job {
    fn new(task: Task) -> Self {
        Self {
            task,
            state: State::Waiting,
            runs: false,
            came: false,
            began: 0,
            left: Duration::ZERO,
            again: Duration::ZERO,
        }
    }
    /// What it still brings to its disk.
    fn needs(&self, seen: &Seen) -> u64 {
        self.task.bytes.saturating_sub(seen.held)
    }
    fn fails(&mut self, why: &str, held: u64) {
        // (one that gets on is no failure of the network's for long)
        self.again = match held > self.began {
            true => AGAIN,
            false => (self.again * 2).clamp(AGAIN, MOST_AGAIN),
        };
        (self.state, self.left, self.came) = (failed(why), self.again, false);
    }
}

impl Fetches {
    /// How each task that is asked for stands.
    pub fn stand(&self) -> Vec<(&Task, State)> {
        let of = |task: &Task| match self.jobs.get(&task.id) {
            Some(job) if job.task == *task => job.state.clone(),
            // (the one that had its id before is ending)
            _ => State::Waiting,
        };
        self.asked.iter().map(|task| (task, of(task))).collect()
    }
    /// Whether a program of this one runs.
    pub fn runs(&self, task: &Task) -> bool {
        let job = self.jobs.get(&task.id);
        job.is_some_and(|job| job.runs && job.task == *task)
    }
    /// `asked`: every task of this machine now. `seen`: what it has of each of them, and of those
    /// that run still.
    pub fn pass(
        &mut self,
        asked: &[Task],
        seen: &[(Task, Seen)],
        offline: bool,
        passed: Duration,
    ) -> Vec<Step> {
        let asked = &asked[..asked.len().min(MOST_TASKS)];
        self.asked = asked.to_vec();
        let mut steps = Vec::new();
        self.jobs.retain(|id, job| {
            let stays = asked.contains(&job.task);
            if job.runs && !stays && job.task.what == What::Fetch {
                steps.push(Step::Stop(*id));
            }
            stays || job.runs
        });
        for task in asked {
            // (an id whose program from before still runs stays that one's until it ended)
            let job = || Job::new(task.clone());
            self.jobs.entry(task.id).or_insert_with(job);
        }
        for task in asked {
            steps.extend(self.one(task, seen, offline, passed.min(STEP)));
        }
        steps
    }
    fn one(
        &mut self,
        task: &Task,
        seen: &[(Task, Seen)],
        offline: bool,
        passed: Duration,
    ) -> Option<Step> {
        let has = seen_of(seen, task).unwrap_or_default();
        // (two programs in one folder would be in each other's way, also one that is ending)
        let others = || {
            self.jobs
                .values()
                .filter(|j| j.task.id != task.id && j.runs)
        };
        let folder = others().any(|j| j.task.hub.0 == task.hub.0);
        let turns = others().filter(|j| j.task.what == What::Fetch).count() >= AT_ONCE;
        // (what those that run still bring to the same disk is not free)
        let booked = others()
            .filter(|j| j.task.what == What::Fetch)
            .filter_map(|j| {
                let other = seen_of(seen, &j.task)?;
                (other.disk == has.disk).then(|| j.needs(&other))
            });
        let booked = booked.fold(SPARE, u64::saturating_add);
        let job = self.jobs.get_mut(&task.id)?;
        if job.runs || job.task != *task {
            return None;
        }
        job.left = job.left.saturating_sub(passed);
        let Some(whole) = has.whole else {
            // (nothing is brought or deleted before it was looked for)
            if !matches!(job.state, State::Failed { .. }) && !job.came {
                job.state = State::Waiting;
            }
            return None;
        };
        if task.what == What::Delete {
            return job.deletes(&has, whole, folder);
        }
        if whole {
            job.state = match has.writes {
                true => State::Done,
                false => State::ReadOnly,
            };
            return None;
        }
        if job.came {
            job.fails("the files that came are not those of the first machine", 0);
        }
        let needs = job.needs(&has);
        let free = has.free.saturating_sub(booked);
        job.state = if !has.writes {
            failed("its folder can only be read")
        } else if offline {
            paused("this machine is offline (HF_HUB_OFFLINE)")
        } else if job.left > Duration::ZERO {
            return None;
        } else if folder || turns {
            State::Waiting
        } else if needs > free {
            let gib = crate::cluster_plan::gib;
            State::Paused {
                why: format!(
                    "it needs {} more on its disk, {} left",
                    gib(needs),
                    gib(free)
                ),
            }
        } else {
            (job.runs, job.began) = (true, has.held);
            State::Running
        };
        job.runs.then_some(Step::Start(task.id))
    }
    /// The program of `id` is over, and why it failed where it did; `held`: what is here now.
    pub fn ended(&mut self, id: Id, failed: Option<&str>, held: u64) {
        let Some(job) = self.jobs.get_mut(&id) else {
            return;
        };
        job.runs = false;
        match (job.task.what, failed) {
            (What::Fetch, None) => job.came = true,
            (What::Fetch, Some(why)) => job.fails(why, held),
            (What::Delete, None) => job.state = State::Done,
            (What::Delete, Some(why)) => job.state = self::failed(why),
        }
    }
}
impl Job {
    /// Once, and never what is served here, can only be read, or is on its way.
    fn deletes(&mut self, has: &Seen, whole: bool, folder: bool) -> Option<Step> {
        if matches!(
            self.state,
            State::Done | State::Failed { .. } | State::ReadOnly
        ) {
            return None;
        }
        self.state = if has.used {
            failed(IN_USE)
        } else if !whole && has.held == 0 {
            State::Done
        } else if !has.writes {
            State::ReadOnly
        } else if folder {
            State::Waiting
        } else {
            self.runs = true;
            State::Running
        };
        self.runs.then_some(Step::Delete(self.task.id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn task(n: u8, what: What, bytes: u64) -> Task {
        Task {
            id: format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap(),
            what,
            files: Some(starlings_protocol::byte_digest(&[n])),
            hub: (format!("org/model{n}"), Some("a".repeat(40))),
            bytes,
        }
    }
    /// A machine with one disk, on which its downloads bring what they are told to.
    struct Here {
        fetches: Fetches,
        seen: AllSeen,
        offline: bool,
    }
    impl Here {
        fn new(tasks: &[Task], free: u64) -> Self {
            let seen = Seen {
                whole: Some(false),
                writes: true,
                free,
                ..Seen::default()
            };
            Self {
                fetches: Fetches::default(),
                seen: tasks.iter().map(|t| (t.clone(), seen)).collect(),
                offline: false,
            }
        }
        fn pass(&mut self, asked: &[Task]) -> Vec<Step> {
            self.fetches.pass(asked, &self.seen, self.offline, STEP)
        }
        /// The seconds until `step` is the only one, of `most`.
        fn until(&mut self, asked: &[Task], step: Step, most: u64) -> Option<u64> {
            (1..=most).find(|_| match &self.pass(asked)[..] {
                [] => false,
                steps => {
                    assert_eq!(steps, [step]);
                    true
                }
            })
        }
        fn state(&self, task: &Task) -> Option<State> {
            let stand = self.fetches.stand();
            stand.into_iter().find(|s| s.0 == task).map(|s| s.1)
        }
        fn why(&self, task: &Task) -> String {
            match self.state(task) {
                Some(State::Paused { why } | State::Failed { why }) => why,
                other => panic!("{other:?}"),
            }
        }
        fn sees(&mut self, task: &Task) -> &mut Seen {
            let mut all = self.seen.iter_mut();
            &mut all.find(|(of, _)| of == task).unwrap().1
        }
    }

    /// A model that is here is not downloaded, and nothing is before its files were looked for. The
    /// program's word that all came is held against the files.
    #[test]
    fn a_download_starts_once_it_was_looked_for_and_is_done_once_the_files_are_right() {
        let a = task(1, What::Fetch, 10 * GB);
        let mut here = Here::new(std::slice::from_ref(&a), 100 * GB);
        let asked = [a.clone()];
        here.sees(&a).whole = None;
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.state(&a), Some(State::Waiting));
        here.sees(&a).whole = Some(false);
        assert_eq!(here.pass(&asked), [Step::Start(a.id)]);
        assert_eq!(here.pass(&asked), [], "once");
        assert_eq!(here.state(&a), Some(State::Running));
        here.sees(&a).whole = None;
        here.fetches.ended(a.id, None, 10 * GB);
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.state(&a), Some(State::Running), "the files are read");
        here.sees(&a).whole = Some(true);
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.state(&a), Some(State::Done));

        // other files than those asked for
        let mut here = Here::new(&asked, 100 * GB);
        here.pass(&asked);
        here.fetches.ended(a.id, None, 10 * GB);
        assert_eq!(here.pass(&asked), []);
        assert!(here.why(&a).contains("not those of the first machine"));

        // here already: to be written to, or read alone
        for (writes, state) in [(true, State::Done), (false, State::ReadOnly)] {
            let mut here = Here::new(&asked, 100 * GB);
            (here.sees(&a).whole, here.sees(&a).writes) = (Some(true), writes);
            assert_eq!(here.pass(&asked), []);
            assert_eq!(here.state(&a), Some(state));
        }
        let mut here = Here::new(&asked, 100 * GB);
        here.sees(&a).writes = false;
        assert_eq!(here.pass(&asked), []);
        assert!(here.why(&a).contains("only be read"));
    }

    /// 15 seconds, twice as long each time up to five minutes, and from the start again where more
    /// of it came. Offline nothing is tried, and it goes on by itself.
    #[test]
    fn a_download_that_fails_is_tried_again_ever_more_slowly() {
        let a = task(1, What::Fetch, 10 * GB);
        let asked = [a.clone()];
        let mut here = Here::new(&asked, 100 * GB);
        let start = Step::Start(a.id);
        assert_eq!(here.until(&asked, start, 1), Some(1));
        for waits in [15, 30, 60, 120, 240, 300, 300] {
            here.fetches.ended(a.id, Some("no route to the Hub"), 0);
            assert_eq!(here.why(&a), "no route to the Hub");
            assert_eq!(here.until(&asked, start, 1000), Some(waits));
        }
        here.sees(&a).held = GB;
        here.fetches.ended(a.id, Some("cut off"), GB);
        assert_eq!(here.until(&asked, start, 1000), Some(15), "more of it came");
        here.fetches.ended(a.id, Some("cut off"), GB);
        assert_eq!(here.until(&asked, start, 1000), Some(30), "nothing more");

        here.fetches.ended(a.id, Some("cut off"), GB);
        here.offline = true;
        assert_eq!(here.until(&asked, start, 1000), None);
        assert!(here.why(&a).contains("offline"));
        here.offline = false;
        assert_eq!(here.until(&asked, start, 1000), Some(1));
        // (a machine that slept for an hour has waited for a second)
        here.fetches.ended(a.id, Some("cut off"), GB);
        let hour = Duration::from_secs(3600);
        let seen = here.seen.clone();
        let steps = here.fetches.pass(&asked, &seen, false, hour);
        assert_eq!(steps, []);
    }

    /// What the running ones still bring is not free, on their disk alone; and one that does not
    /// fit holds up no other.
    #[test]
    fn a_download_has_its_room_before_it_starts() {
        let (a, b, c) = (
            task(1, What::Fetch, 60 * GB),
            task(2, What::Fetch, 50 * GB),
            task(3, What::Fetch, 20 * GB),
        );
        let asked = [a.clone(), b.clone(), c.clone()];
        let mut here = Here::new(&asked, 100 * GB);
        assert_eq!(here.pass(&asked), [Step::Start(a.id), Step::Start(c.id)]);
        assert_eq!(
            here.why(&b),
            "it needs 50.0 GiB more on its disk, 38.0 GiB left"
        );
        // half of the first came: the disk has less, and it needs less
        for t in [&a, &b, &c] {
            here.sees(t).free = 70 * GB;
        }
        here.sees(&a).held = 30 * GB;
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.state(&b), Some(State::Waiting), "two run");
        here.fetches.ended(c.id, None, 0);
        here.sees(&c).whole = Some(true);
        assert_eq!(here.pass(&asked), []);
        assert!(here.why(&b).ends_with("38.0 GiB left"), "{}", here.why(&b));
        // (on a disk of its own nothing is booked)
        here.sees(&b).disk = 7;
        assert_eq!(here.pass(&asked), [Step::Start(b.id)]);
    }

    /// An ask that is taken back ends its program; asked for again, it starts once that is over, and
    /// goes on from what is here. Two never run in one folder.
    #[test]
    fn a_download_is_ended_with_its_ask() {
        let a = task(1, What::Fetch, 10 * GB);
        let again = Task {
            id: task(2, What::Fetch, 0).id,
            ..a.clone()
        };
        let mut here = Here::new(&[a.clone(), again.clone()], 100 * GB);
        assert_eq!(here.pass(std::slice::from_ref(&a)), [Step::Start(a.id)]);
        for _ in 0..3 {
            assert_eq!(here.pass(&[]), [Step::Stop(a.id)]);
        }
        assert_eq!(here.fetches.stand(), []);
        let asked = [again.clone()];
        assert_eq!(here.pass(&asked), [Step::Stop(a.id)]);
        assert_eq!(here.state(&again), Some(State::Waiting));
        here.fetches.ended(a.id, Some("ended by a signal"), GB);
        assert_eq!(here.pass(&asked), [Step::Start(again.id)]);
        assert!(!here.fetches.runs(&a) && here.fetches.runs(&again));
        // (one that nobody asked for says nothing)
        here.fetches.ended(a.id, None, 0);
        assert_eq!(here.fetches.stand().len(), 1);
    }

    /// Another task by the id of one whose program still runs waits for that one's end, and begins
    /// from the start: neither how that one stood nor what was seen of its model is its own.
    #[test]
    fn another_task_by_the_same_id_is_another_one() {
        let a = task(1, What::Fetch, 10 * GB);
        let b = Task {
            id: a.id,
            ..task(2, What::Delete, 0)
        };
        let mut here = Here::new(&[a.clone(), b.clone()], 100 * GB);
        here.sees(&b).used = true;
        assert_eq!(here.pass(std::slice::from_ref(&a)), [Step::Start(a.id)]);
        let asked = [b.clone()];
        assert_eq!(here.pass(&asked), [Step::Stop(a.id)]);
        assert_eq!(here.state(&b), Some(State::Waiting));
        assert!(here.fetches.runs(&a) && !here.fetches.runs(&b));
        here.fetches.ended(a.id, Some("ended by a signal"), GB);
        here.sees(&b).whole = Some(true);
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.why(&b), IN_USE);
        assert_eq!(here.state(&a), None);
    }

    /// Never what is served here, what can only be read, or what is on its way; and once.
    #[test]
    fn only_files_that_nothing_uses_are_deleted() {
        let d = task(1, What::Delete, 10 * GB);
        let asked = [d.clone()];
        let new = || {
            let mut here = Here::new(&asked, 0);
            *here.sees(&d) = Seen {
                whole: Some(true),
                held: 10 * GB,
                writes: true,
                ..Seen::default()
            };
            here
        };
        let mut here = new();
        here.sees(&d).whole = None;
        assert_eq!(here.pass(&asked), []);
        here.sees(&d).whole = Some(true);
        assert_eq!(here.pass(&asked), [Step::Delete(d.id)]);
        assert_eq!(here.pass(&asked), []);
        here.fetches.ended(d.id, None, 0);
        assert_eq!(here.state(&d), Some(State::Done));
        // (files that came since then are not this word's)
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.state(&d), Some(State::Done));

        let mut here = new();
        here.sees(&d).used = true;
        assert_eq!(here.pass(&asked), []);
        assert!(here.why(&d).contains("runs here"));
        here.sees(&d).used = false;
        assert_eq!(here.pass(&asked), [], "it was refused, and is said anew");

        let mut here = new();
        here.sees(&d).writes = false;
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.state(&d), Some(State::ReadOnly));

        let mut here = new();
        (here.sees(&d).whole, here.sees(&d).held) = (Some(false), 0);
        assert_eq!(here.pass(&asked), []);
        assert_eq!(here.state(&d), Some(State::Done), "nothing of it is here");

        // a download into the same folder is ended first
        let f = Task {
            id: task(2, What::Fetch, 0).id,
            what: What::Fetch,
            ..d.clone()
        };
        let mut here = Here::new(&[f.clone(), d.clone()], 100 * GB);
        assert_eq!(here.pass(std::slice::from_ref(&f)), [Step::Start(f.id)]);
        for t in [&f, &d] {
            here.sees(t).held = GB;
        }
        assert_eq!(here.pass(&asked), [Step::Stop(f.id)]);
        assert_eq!(here.state(&d), Some(State::Waiting));
        here.fetches.ended(f.id, Some("ended by a signal"), GB);
        assert_eq!(here.pass(&asked), [Step::Delete(d.id)]);
    }
}
