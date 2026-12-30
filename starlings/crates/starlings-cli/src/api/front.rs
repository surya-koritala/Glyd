//! The machine a client asks: which machine coordinates, and what it is asked there. The API's
//! routes and forms are the engine's own server's, which the program that has the engine linked
//! in gives (`set_opener`); a program without it keeps the chat path alone (`up::Door`).
use super::words::words;
use starlings_protocol::Digest;
pub use starlings_security::tokens;
use starlings_security::{
    PrivateDir,
    tokens::{CLUSTER_PATH, Coordinator, Ended, Fault, PassedTokens, Served, TRACES_PATH, Why},
};
use std::{
    collections::VecDeque,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

/// A client's run, of the model the front end was opened for.
pub struct Run<'a> {
    /// The reply's id: all its runs have it.
    pub id: &'a str,
    pub prompt: &'a [u32],
    pub made: &'a [u32],
    pub most: usize,
    pub ends: &'a [u32],
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: u64,
    /// A digest of the client's `cache_salt`; 0: it has none.
    pub scope: u64,
    /// Set to how many of the prompt's tokens the stages held already, where that is told.
    pub kept: &'a AtomicU32,
}

/// A machine's way to its cluster's coordinator, wherever that is now.
pub struct Front {
    release: String,
    model: Digest,
    words: Digest,
    asks: Mutex<Asks>,
    line: Line,
    /// What `ready` last heard, and when.
    heard: Mutex<Option<(Instant, Result<(), Fault>)>>,
    /// The same of `view`.
    seen: Mutex<Option<(Instant, Seen)>>,
}
type Seen = Result<Arc<Vec<u8>>, Unanswered>;
/// Why a question got no answer.
#[derive(Clone)]
struct Unanswered {
    /// As a client of the API is told it.
    fault: Fault,
    /// As this machine's own page and log say it, where that is more: which addresses were asked.
    own: Option<String>,
}
impl From<Fault> for Unanswered {
    fn from(fault: Fault) -> Self {
        Self { fault, own: None }
    }
}
impl Unanswered {
    /// Nothing answered: `own` says where.
    fn nobody(words: &str, own: String) -> Self {
        Self {
            fault: Fault::new(Why::Unreachable, words).after(5),
            own: Some(own),
        }
    }
    fn for_its_own(self) -> Fault {
        match self.own {
            Some(words) => Fault {
                words,
                ..self.fault
            },
            None => self.fault,
        }
    }
}
/// Within this, `ready` says what it last heard: a probe costs the coordinator no more.
const HEARD_FOR: Duration = Duration::from_millis(500);
/// The runs this machine asks for at once: what the coordinator queues of one client. More wait
/// here, first come first served, rather than be refused there or have its listener close on them.
const RUNS: usize = crate::pipeline::MAX_WAITING_PER_CLIENT;
/// The longest a run waits here, as at the coordinator.
const LINE: Duration = crate::pipeline::WAIT_LIMIT;
/// The coordinator's line is asked about no oftener than this from here, whoever waits: it is
/// full where a client asks on several machines at once, whose runs there are all that client's.
const AGAIN: Duration = Duration::from_millis(300);

#[derive(Default)]
struct Line {
    waits: Mutex<Waits>,
    moved: Condvar,
    /// When the next run that found the coordinator's line full asks again.
    again: Mutex<Option<Instant>>,
}
#[derive(Default)]
struct Waits {
    running: usize,
    next: u64,
    line: VecDeque<u64>,
}
struct Place<'a>(&'a Line);
impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.waits().running -= 1;
        self.0.moved.notify_all();
    }
}
impl Line {
    fn waits(&self) -> MutexGuard<'_, Waits> {
        self.waits.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Waits for this run's turn to ask again; false where `gone` was set.
    fn again(&self, gone: &AtomicBool) -> bool {
        let turn = {
            let mut next = self.again.lock().unwrap_or_else(|e| e.into_inner());
            let turn = next.map_or_else(Instant::now, |n| n.max(Instant::now())) + AGAIN;
            *next = Some(turn);
            turn
        };
        while !gone.load(Ordering::Relaxed) {
            let left = turn.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return true;
            }
            std::thread::sleep(left.min(Duration::from_millis(100)));
        }
        false
    }
    /// A place among the runs, within `wait`; without one, why: None where `gone` was set.
    fn place(&self, wait: Duration, gone: &AtomicBool) -> Result<Place<'_>, Option<Fault>> {
        let began = Instant::now();
        let mut waits = self.waits();
        let own = waits.next;
        waits.next += 1;
        waits.line.push_back(own);
        let refused = loop {
            if waits.running < RUNS && waits.line.front() == Some(&own) {
                waits.line.pop_front();
                waits.running += 1;
                // (the next in the line may have its place too)
                self.moved.notify_all();
                return Ok(Place(self));
            }
            if gone.load(Ordering::Relaxed) {
                break None;
            }
            if began.elapsed() >= wait {
                let words = "every place of the cluster was taken for a minute";
                break Some(Fault::new(Why::Busy, words).after(1));
            }
            let looks = Duration::from_millis(100);
            let woke = self.moved.wait_timeout(waits, looks);
            waits = woke.unwrap_or_else(|e| e.into_inner()).0;
        };
        waits.line.retain(|w| *w != own);
        self.moved.notify_all();
        Err(refused)
    }
}
#[derive(Default)]
struct Asks {
    /// The state directory with this machine's identity.
    worker: PathBuf,
    /// Where the cluster's coordinator can be: the one that answered last first.
    places: Vec<SocketAddr>,
    /// None of them answered the last question.
    silent: bool,
}
impl Front {
    pub(crate) fn new(release: &str, model: Digest, words: Digest) -> Self {
        Self {
            release: release.into(),
            model,
            words,
            asks: Mutex::default(),
            line: Line::default(),
            heard: Mutex::default(),
            seen: Mutex::default(),
        }
    }
    fn asks(&self) -> MutexGuard<'_, Asks> {
        self.asks.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Another machine coordinates from now on, or may: the runs under way find it.
    pub(crate) fn asks_at(&self, worker: &Path, places: Vec<SocketAddr>) {
        let mut asks = self.asks();
        (asks.worker, asks.places) = (worker.into(), places);
    }
    /// `asked` for a client.
    fn ask<T>(&self, ask: impl FnMut(&Coordinator<'_>) -> Result<T, Fault>) -> Result<T, Fault> {
        self.asked(ask).map_err(|no| no.fault)
    }
    /// Asks the places in turn until one answers. One that serves nothing now is no last word:
    /// where a standby went on, the machine that coordinated before it may still answer.
    fn asked<T>(
        &self,
        mut ask: impl FnMut(&Coordinator<'_>) -> Result<T, Fault>,
    ) -> Result<T, Unanswered> {
        let (worker, places) = {
            let asks = self.asks();
            (asks.worker.clone(), asks.places.clone())
        };
        if places.is_empty() {
            let starts = Fault::new(Why::Unreachable, "the cluster starts").after(5);
            return Err(starts.into());
        }
        let state = PrivateDir::open(&worker).map_err(|e| {
            Unanswered::nobody(
                "this machine cannot read its own files of the cluster, see `glyd cluster status`",
                format!("{}: {e:?}", worker.display()),
            )
        })?;
        let mut waits = None;
        for &address in &places {
            let state = &state;
            match ask(&Coordinator { state, address }) {
                Err(fault) if fault.why == Why::Unreachable => (),
                Err(fault) if fault.why == Why::NotReady => {
                    waits.get_or_insert(fault);
                }
                answer => {
                    let mut asks = self.asks();
                    asks.places.sort_by_key(|p| *p != address);
                    asks.silent = false;
                    return answer.map_err(Into::into);
                }
            }
        }
        if let Some(waits) = waits {
            self.asks().silent = false;
            return Err(waits.into());
        }
        let tried: Vec<String> = places.iter().map(|p| p.ip().to_string()).collect();
        let own = format!("{} did not answer", tried.join(" and "));
        // (once, however many ask until one answers again)
        if !std::mem::replace(&mut self.asks().silent, true) {
            eprintln!("The machine that coordinates the cluster is not reached: {own}.");
        }
        Err(Unanswered::nobody(
            "the machine that coordinates did not answer, see `glyd cluster status`",
            own,
        ))
    }
    /// Whether what a coordinator serves is what this machine answers for.
    fn same(&self, served: &Served) -> Result<(), Fault> {
        let differs = |words: String| Err(Fault::new(Why::Differs, words));
        if served.release != self.release {
            let theirs: String = served.release.chars().take(40).collect();
            return differs(format!(
                "this machine runs Glyd {} and the coordinator Glyd {}; a cluster runs one \
                 release, so install the same one on both",
                self.release,
                theirs.escape_default()
            ));
        }
        let short = |d: &Digest| d.as_str()[..12].to_owned();
        for (what, ours, theirs) in [
            ("files of the model", &self.model, &served.model),
            (
                "revision of the model's tokenizer, chat template or settings",
                &self.words,
                &served.words,
            ),
        ] {
            if ours != theirs {
                return differs(format!(
                    "this machine has another {what} ({}) than the coordinator ({}); fetch the \
                     model again on the one that is out of date",
                    short(ours),
                    short(theirs)
                ));
            }
        }
        Ok(())
    }
    /// Whether the holder of `token` may ask for replies here.
    pub fn admits(&self, token: &str) -> Result<(), Fault> {
        let served = self.ask(|way| way.serves(Some(token.as_bytes())))?;
        let same = self.same(&served);
        // (a key of one model has that one named to it, whichever the cluster was started with)
        if same.is_err() && served.model != self.model {
            let own = self.ask(|way| way.serves(None))?;
            if self.same(&own).is_ok() {
                return Err(for_another());
            }
        }
        same
    }
    /// Whether a request would run now.
    pub fn ready(&self) -> Result<(), Fault> {
        let mut heard = self.heard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, said)) = &*heard
            && at.elapsed() < HEARD_FOR
        {
            return said.clone();
        }
        let said = self.ask(|way| {
            let served = way.serves(None)?;
            self.same(&served)?;
            served.waits.map_or(Ok(()), Err)
        });
        *heard = Some((Instant::now(), said.clone()));
        said
    }
    /// The cluster for the holder of a client's token (`view::for_a_client`).
    pub fn view_for_a_client(&self) -> Result<Vec<u8>, Fault> {
        let view = self.see().map_err(|no| no.fault)?;
        super::view::for_a_client(&view)
            .ok_or_else(|| Fault::new(Why::Failed, "the coordinator's record cannot be read here"))
    }
    /// The cluster as the machine that coordinates it sees it (`api::view`), for this machine's
    /// own page.
    pub(crate) fn view(&self) -> Result<Arc<Vec<u8>>, Fault> {
        self.see().map_err(Unanswered::for_its_own)
    }
    fn see(&self) -> Seen {
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, view)) = &*seen
            && at.elapsed() < HEARD_FOR
        {
            return view.clone();
        }
        let view = self
            .asked(|way| way.record(CLUSTER_PATH, None))
            .map(Arc::new);
        *seen = Some((Instant::now(), view.clone()));
        view
    }
    /// The last requests of the holder of `token`, or the one named `id` with all that is noted
    /// of it (`null`: there is none).
    pub fn traces(&self, token: &str, id: Option<&str>) -> Result<Vec<u8>, Fault> {
        let path = id.map_or(TRACES_PATH.into(), |id| format!("{TRACES_PATH}/{id}"));
        self.ask(|way| way.record(&path, Some(token.as_bytes())))
    }
    /// Runs `run` for the holder of `token`, each token to `each`, until it ends, `each` says no
    /// or `gone` is set.
    pub fn run(
        &self,
        token: &str,
        run: &Run<'_>,
        gone: &AtomicBool,
        each: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Ended, Fault> {
        let bounded = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        // (a fault for the checks of a reply's joins to find: the last token made is lost there)
        #[cfg(feature = "test-backend")]
        let run = &match std::env::var_os("STARLINGS_TEST_FORGETS") {
            Some(_) => Run {
                made: run.made.split_last().map_or(&[], |(_, rest)| rest),
                ..*run
            },
            None => Run { ..*run },
        };
        let asked = PassedTokens {
            release: self.release.clone(),
            model: self.model.clone(),
            words: self.words.clone(),
            id: plain(run.id),
            prompt: run.prompt.into(),
            made: run.made.into(),
            most: bounded(run.most),
            ends: run.ends.to_vec(),
            // (as the shortest number that is the same: 0.7 and not 0.699999988079071)
            temperature: f64_of(run.temperature),
            top_p: f64_of(run.top_p),
            top_k: bounded(run.top_k).min((1 << 24) - 1),
            min_p: f64_of(run.min_p),
            seed: seed_of(run.seed),
            cache_salt: (run.scope != 0).then(|| format!("{:016x}", run.scope)),
        };
        let began = Instant::now();
        let _place = match self.line.place(LINE, gone) {
            Ok(place) => place,
            Err(None) => return Ok(Ended::Gone),
            Err(Some(fault)) => return Err(fault),
        };
        let mut gave = false;
        loop {
            let answer = self.ask(|way| {
                way.run(token.as_bytes(), &asked, gone, run.kept, &mut |id| {
                    gave = true;
                    each(id)
                })
            });
            match answer {
                Err(fault) if fault.why == Why::Busy && !gave && began.elapsed() < LINE => {
                    if !self.line.again(gone) {
                        return Ok(Ended::Gone);
                    }
                }
                answer => return answer,
            }
        }
    }
}
/// A key that is good, for another model of the cluster than the one asked here.
fn for_another() -> Fault {
    Fault::new(
        Why::Forbidden,
        "this key is for another model of the cluster than the one that answers here",
    )
}
/// A reply's id as the cluster takes one: a client may have named its request in other letters.
fn plain(id: &str) -> String {
    let one = |c: char| match c {
        c if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') => c,
        _ => '_',
    };
    let id: String = id.chars().take(tokens::MOST_ID).map(one).collect();
    if id.is_empty() { "reply".into() } else { id }
}
fn f64_of(x: f32) -> f64 {
    x.to_string().parse().unwrap_or_else(|_| f64::from(x))
}
/// A seed of 64 bits as the 31 a stage takes: those below 2^31 as they are.
fn seed_of(seed: u64) -> u32 {
    const BITS: u32 = 31;
    let folded = seed ^ (seed >> BITS) ^ (seed >> (2 * BITS));
    let mask = (1 << BITS) - 1;
    (if seed <= mask { seed } else { folded & mask }) as u32
}

/// What the engine's server answers with: the model's files, its names, its context, where it
/// listens, and whom it asks for the tokens.
pub struct Given {
    pub dir: PathBuf,
    /// The first is the one replies say.
    pub names: Vec<String>,
    pub context: u32,
    /// The replies kept for the Responses API's `previous_response_id`: none where 0.
    pub responses: u32,
    pub listen: SocketAddr,
    pub front: Arc<Front>,
}
/// Opens the API; it listens until what is returned is dropped.
pub type Opener = fn(Given) -> Result<Box<dyn std::any::Any + Send>, String>;
static OPENER: OnceLock<Opener> = OnceLock::new();

/// Gives the engine's server, once, before `app::run`.
pub fn set_opener(opener: Opener) {
    let _ = OPENER.set(opener);
}
/// Whether this program answers the whole API on each machine (`set_opener`).
pub(crate) fn whole_api() -> bool {
    OPENER.get().is_some()
}

/// The front end this process has open: one, for as long as it runs, whichever machine
/// coordinates meanwhile.
struct Open {
    front: Arc<Front>,
    dir: PathBuf,
    _listens: Box<dyn std::any::Any + Send>,
}
static OPENED: Mutex<Option<Open>> = Mutex::new(None);

fn opened() -> Result<Arc<Front>, Fault> {
    let opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
    let none = || Fault::new(Why::Unreachable, "the cluster starts").after(5);
    opened
        .as_ref()
        .map(|open| open.front.clone())
        .ok_or_else(none)
}
/// The cluster this process answers for, as its coordinator sees it.
pub(crate) fn seen() -> Result<Arc<Vec<u8>>, Fault> {
    opened()?.view()
}

/// What a cluster's machine answers its API for.
pub(crate) struct Site<'a> {
    /// The state directory with this machine's identity.
    pub worker: &'a Path,
    pub dir: &'a Path,
    /// The model's name to a client (`words::told`).
    pub name: String,
    pub model: &'a Digest,
    pub context: u32,
    pub responses: u32,
    pub listen: SocketAddr,
}
/// The places asked until this is dropped: from then on none is, and requests wait.
pub(crate) struct Places(());
impl Drop for Places {
    fn drop(&mut self) {
        let opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(open) = &*opened {
            open.front.asks_at(Path::new(""), Vec::new());
        }
    }
}
/// Answers the whole API at `site.listen`, asking at `places`; where this process answers
/// already, only the places are others from now on.
pub(crate) fn open(site: &Site<'_>, places: Vec<SocketAddr>) -> Result<Places, String> {
    let opener = OPENER.get().ok_or("this program has no engine")?;
    let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(open) = &*opened {
        if open.front.model != *site.model || open.dir != site.dir {
            return Err("the cluster runs another model than this program answers for".into());
        }
        open.front.asks_at(site.worker, places);
        return Ok(Places(()));
    }
    let read = words(site.dir, site.context)?;
    let release = crate::app::release();
    let front = Arc::new(Front::new(release, site.model.clone(), read.clone()));
    front.asks_at(site.worker, places);
    let listens = opener(Given {
        dir: site.dir.into(),
        names: vec![site.name.clone()],
        context: site.context,
        responses: site.responses,
        listen: site.listen,
        front: front.clone(),
    })?;
    // (what the engine read is what was read here, or the words are not its)
    if words(site.dir, site.context)? != read {
        return Err("the model's files changed while they were read; start again".into());
    }
    *opened = Some(Open {
        front,
        dir: site.dir.into(),
        _listens: listens,
    });
    Ok(Places(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use starlings_protocol::byte_digest;

    fn front(places: &[u16]) -> (tempfile::TempDir, Front) {
        let dir = crate::private_tempdir().unwrap();
        let worker = dir.path().canonicalize().unwrap().join("worker");
        PrivateDir::ensure(&worker).unwrap();
        let front = Front::new("1.2.3", byte_digest(b"model"), byte_digest(b"words"));
        let places = places.iter().map(|&p| ([127, 0, 0, 1], p).into());
        front.asks_at(&worker, places.collect());
        (dir, front)
    }
    /// The places are asked in turn, the one that answered last first; one that is out, or serves
    /// nothing now, leaves the word to the next.
    #[test]
    fn the_machine_that_coordinates_now_is_found_and_asked_first() {
        let (_dir, front) = front(&[1, 2, 3]);
        let ask = |answers: &dyn Fn(u16) -> Result<u16, Why>| {
            let mut asked = Vec::new();
            let said = front.ask(|way| {
                asked.push(way.address.port());
                answers(way.address.port()).map_err(|why| Fault::new(why, "so"))
            });
            (asked, said.map_err(|f| f.why))
        };
        let third = |port| (port == 3).then_some(port).ok_or(Why::Unreachable);
        assert_eq!(ask(&third), (vec![1, 2, 3], Ok(3)));
        assert_eq!(ask(&third), (vec![3], Ok(3)));
        // the third holds nothing now, the second does
        let second = |port| match port {
            2 => Ok(2),
            3 => Err(Why::NotReady),
            _ => Err(Why::Unreachable),
        };
        assert_eq!(ask(&second), (vec![3, 1, 2], Ok(2)));
        // nobody: the one that says why it waits is heard before those that say nothing
        assert_eq!(
            ask(&|p| second(p).and(Err(Why::NotReady))).1,
            Err(Why::NotReady)
        );
        assert_eq!(ask(&|_| Err(Why::Unreachable)).1, Err(Why::Unreachable));
        // any other word is the last one
        assert_eq!(ask(&|_| Err(Why::Denied)), (vec![2], Err(Why::Denied)));
    }
    #[test]
    fn a_cluster_that_starts_is_waited_for() {
        let (_dir, front) = front(&[]);
        let fault = front.ready().unwrap_err();
        assert_eq!((fault.why, fault.after), (Why::Unreachable, Some(5)));
        assert_eq!(fault.words, "the cluster starts");
    }
    /// Where the coordinator is: for this machine's own page, and in nothing the API says, to the
    /// holder of a key or, of whether a request would run, to one without.
    #[test]
    fn a_client_is_told_no_address_where_nothing_answers() {
        let (dir, front) = front(&[1]);
        let key = "0".repeat(64);
        let run = Run {
            id: "chatcmpl-1",
            prompt: &[1],
            made: &[],
            most: 1,
            ends: &[],
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            scope: 0,
            kept: &std::sync::atomic::AtomicU32::new(0),
        };
        let here = AtomicBool::new(false);
        let told = || {
            [
                front.admits(&key).unwrap_err(),
                front.view_for_a_client().unwrap_err(),
                front.run(&key, &run, &here, &mut |_| true).err().unwrap(),
                front.ready().unwrap_err(),
            ]
        };
        let own = || front.view().unwrap_err();
        for fault in told() {
            let words = "the machine that coordinates did not answer, see `glyd cluster status`";
            assert_eq!(fault, Fault::new(Why::Unreachable, words).after(5));
        }
        assert_eq!(
            own(),
            Fault::new(Why::Unreachable, "127.0.0.1 did not answer").after(5)
        );
        assert!(front.asks().silent);
        // (nor where this machine keeps its files)
        let gone = dir.path().join("gone");
        front.asks_at(&gone, vec![([127, 0, 0, 1], 1).into()]);
        std::thread::sleep(HEARD_FOR);
        for fault in told() {
            assert_eq!((fault.why, fault.after), (Why::Unreachable, Some(5)));
            assert!(!fault.words.contains(['/', '\\']), "{}", fault.words);
            assert!(fault.words.contains("glyd cluster status"));
        }
        assert!(own().words.contains("gone"), "{}", own().words);
    }
    #[test]
    fn another_release_or_revision_is_named_with_ours() {
        let (_dir, front) = front(&[1]);
        let served = Served {
            release: "1.2.3".into(),
            model: byte_digest(b"model"),
            words: byte_digest(b"words"),
            context: 128,
            vocabulary: 64,
            waits: None,
        };
        assert_eq!(front.same(&served), Ok(()));
        let mut other = served.clone();
        other.release = "1.3.0".into();
        let fault = front.same(&other).unwrap_err();
        assert_eq!(fault.why, Why::Differs);
        assert!(fault.words.contains("Glyd 1.2.3") && fault.words.contains("Glyd 1.3.0"));
        for change in [
            (|s: &mut Served| s.model = byte_digest(b"x")) as fn(&mut Served),
            |s| s.words = byte_digest(b"x"),
        ] {
            let mut other = served.clone();
            change(&mut other);
            assert_eq!(front.same(&other).unwrap_err().why, Why::Differs);
        }
    }
    /// First come, first served; a client that leaves the line, or waits too long, gives its
    /// place in it to the next.
    #[test]
    fn runs_past_the_coordinators_line_wait_here_in_order() {
        let line = Line::default();
        let (here, left) = (AtomicBool::new(false), AtomicBool::new(true));
        let long = Duration::from_secs(20);
        let mut held: Vec<_> = (0..RUNS)
            .map(|_| line.place(long, &here).ok().unwrap())
            .collect();
        assert_eq!(line.place(long, &left).err().unwrap(), None);
        let fault = line.place(Duration::ZERO, &here).err().unwrap().unwrap();
        assert_eq!((fault.why, fault.after), (Why::Busy, Some(1)));
        let (said, order) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            for n in 0..3 {
                while line.waits().line.len() < n {
                    std::thread::yield_now();
                }
                let (line, here, said) = (&line, &here, said.clone());
                threads.spawn(move || {
                    let _place = line.place(long, here).ok().unwrap();
                    said.send(n).unwrap();
                });
            }
            while line.waits().line.len() < 3 {
                std::thread::yield_now();
            }
            // (one place: each has it in its turn)
            held.pop();
            assert_eq!(order.iter().take(3).collect::<Vec<_>>(), [0, 1, 2]);
        });
        drop(held);
        let waits = line.waits();
        assert_eq!((waits.running, waits.line.len()), (0, 0));
        // (those that ask again do so one after another)
        let began = Instant::now();
        assert!(!line.again(&left));
        assert!(line.again(&here) && line.again(&here));
        assert!(began.elapsed() >= 3 * AGAIN);
    }
    #[test]
    fn numbers_reach_the_stage_as_they_were_written() {
        assert_eq!((f64_of(0.7), f64_of(1.0), f64_of(0.0)), (0.7, 1.0, 0.0));
        for seed in [0, 7, (1 << 31) - 1] {
            assert_eq!(u64::from(seed_of(seed)), seed);
        }
        let large = [1 << 31, 1 << 32, 1 << 33, u64::MAX].map(seed_of);
        assert!(large.iter().all(|&s| s < 1 << 31));
        assert_eq!(
            large.iter().collect::<std::collections::HashSet<_>>().len(),
            4
        );
    }
}
