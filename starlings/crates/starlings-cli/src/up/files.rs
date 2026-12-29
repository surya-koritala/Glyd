//! What a machine of a cluster does of its tasks (`fetches`): it looks at the folder and its disk,
//! runs its engine's own download as a program beside itself, and deletes a model's folder.
//!
//! Every path is made here of a name that was checked (`meet::hub_ok`), under the Hub's cache of
//! whoever runs `join`: no path is taken from another machine. The download has that user's
//! environment, their own Hub token with it; nothing of either goes to another machine.
use super::*;
use crate::fetches::{AllSeen, Fetches, IN_USE, Seen, State, Step, Task, What, failed};
use starlings_protocol::RequestId as Id;
use std::io::{BufRead, BufReader, ErrorKind};
use std::process::{Child, Stdio};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// The size of a folder and what its disk has free are asked for this often.
const MEASURE_EVERY: Duration = Duration::from_secs(5);
/// What whoever runs `join` says yes to with the stage.
pub(super) const MAY: &str = "  The cluster's operator may have models downloaded into this user's Hub cache here, and those \
                              deleted from it again.";
/// Said of a task that is not followed at all.
const NO_MODEL: &str = "it names no model of the Hub, ORG/NAME at a commit";
/// Said of a model that is here by its user's own download.
const NOT_BROUGHT: &str =
    "not all of it is the cluster's download: delete it on that machine itself";
/// In a model's folder: the cluster's download made it, and brought these revisions, a line each.
const BROUGHT: &str = ".glyd-cluster";
/// The files of one model's folder that are counted: no release has more.
const MOST_FILES: usize = 100_000;

/// Whether it names a model of the Hub, and one of its commits where it names one: it becomes a
/// path here, and words that a program is started with.
fn named(hub: &(String, Option<String>)) -> bool {
    let rev = hub.1.clone().unwrap_or_else(|| "0".repeat(40));
    meet::hub_ok(&[hub.0.clone(), rev])
}
/// The folder of `name` in the Hub's `cache`, whether it is there or not.
fn folder(cache: Option<&Path>, hub: &(String, Option<String>)) -> Option<PathBuf> {
    named(hub).then_some(())?;
    let name = format!("models--{}", hub.0.replace('/', "--"));
    Some(cache?.join(name))
}
/// The folder of the revision that is asked for, or of the one the Hub had last.
fn snapshot(cache: Option<&Path>, hub: &(String, Option<String>)) -> Option<PathBuf> {
    let at = folder(cache, hub)?;
    let rev = match &hub.1 {
        Some(rev) => rev.clone(),
        None => fs::read_to_string(at.join("refs/main"))
            .ok()?
            .trim()
            .to_owned(),
    };
    let ok = rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit());
    ok.then(|| at.join("snapshots").join(rev))
        .filter(|at| at.join("config.json").is_file())
}
/// The bytes of the files in `at`, each as much as it takes of its disk: a download that was cut off
/// has holes. A link counts for nothing, and is not followed.
fn held(at: &Path) -> u64 {
    let (mut bytes, mut files, mut folders) = (0u64, 0, vec![at.to_owned()]);
    while let Some(at) = folders.pop() {
        for entry in fs::read_dir(at).into_iter().flatten().flatten() {
            files += 1;
            if files > MOST_FILES {
                return bytes;
            }
            let Ok(of) = entry.metadata() else { continue };
            if of.is_dir() {
                folders.push(entry.path());
            } else if of.is_file() {
                #[cfg(unix)]
                let on_disk = std::os::unix::fs::MetadataExt::blocks(&of) * 512;
                #[cfg(not(unix))]
                let on_disk = of.len();
                bytes = bytes.saturating_add(on_disk);
            }
        }
    }
    bytes
}
/// The bytes of a model's files, those that its folder links to.
pub(super) fn bytes_of(model: &Path) -> u64 {
    let files = fs::read_dir(model).into_iter().flatten().flatten();
    let files = files.filter_map(|f| fs::metadata(f.path()).ok());
    files.filter(|f| f.is_file()).map(|f| f.len()).sum()
}
/// The nearest folder above that is there, `at` itself where it is.
fn there(at: &Path) -> Option<&Path> {
    at.ancestors().find(|p| p.is_dir())
}
/// Whether files can be made and deleted in `at`, or in the folder it would be made in.
fn writes(at: &Path) -> bool {
    let may = |at: &Path| {
        #[cfg(unix)]
        {
            use rustix::fs::{Access, access};
            access(at, Access::WRITE_OK | Access::EXEC_OK).is_ok()
        }
        #[cfg(not(unix))]
        fs::metadata(at).is_ok_and(|m| !m.permissions().readonly())
    };
    // (to delete a folder is to write to the one it is in)
    there(at).is_some_and(may) && at.parent().and_then(there).is_some_and(may)
}
/// The name that a model's folder has while the task `id` deletes it.
fn away(at: &Path, id: Id) -> PathBuf {
    at.with_file_name(format!(".deleted-{id}"))
}
/// Takes the folder of one model out of the Hub's cache, at once: from here on nothing finds a model
/// there, nor half of one. What is left to delete under another name, which takes its time; where
/// it is a link, that is deleted and not what it leads to.
fn take_away(at: &Path, id: Id) -> Result<Option<PathBuf>> {
    let said = |e: std::io::Error| format!("{}: {e}", at.display());
    let away = away(at, id);
    match fs::symlink_metadata(at) {
        // (a delete that ended with this program goes on)
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(away.is_dir().then_some(away)),
        Err(e) => Err(said(e)),
        Ok(of) if of.is_symlink() => fs::remove_file(at).map(|()| None).map_err(said),
        Ok(_) => {
            fs::rename(at, &away).map_err(said)?;
            Ok(Some(away))
        }
    }
}

/// A download into the folder `at`, from before it starts until it is over, however it ends: what is
/// there of it then is the cluster's. Where this program ends without a word, nothing more is.
struct Brings {
    at: PathBuf,
    /// The one that was asked for, or whichever the Hub has last.
    revision: Option<String>,
}
impl Brings {
    /// A folder that is made for it has the word in it that the cluster did. One that its user has,
    /// or has brought anything into since, is theirs from here on, whatever comes beside it.
    fn into(at: PathBuf, revision: Option<String>) -> std::io::Result<Self> {
        let mark = at.join(BROUGHT);
        fs::create_dir_all(at.parent().unwrap_or(&at))?;
        match fs::create_dir(&at) {
            Ok(()) => fs::write(&mark, "")?,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => match mark.is_file() {
                true if all_brought(&at) => marks(&at, |_| false)?,
                true => fs::remove_file(&mark)?,
                false => (),
            },
            Err(e) => return Err(e),
        }
        Ok(Self { at, revision })
    }
    fn over(&self) -> std::io::Result<()> {
        let mark = self.at.join(BROUGHT);
        if !mark.is_file() {
            return Ok(());
        }
        // (a folder with nothing in it is no model's)
        if fs::read_dir(&self.at)?.count() == 1 {
            fs::remove_file(&mark)?;
            return fs::remove_dir(&self.at);
        }
        // (of several that came while none was named, nobody can say whose they are)
        let named = fs::read_to_string(&mark)?;
        let new = |name: &str| !named.lines().any(|l| l == name);
        let came = snapshots(&self.at)?.iter().filter(|n| new(n)).count();
        marks(&self.at, |name| match &self.revision {
            Some(rev) => rev == name,
            None => came == 1,
        })
    }
}
/// The revisions that are in a model's folder, by their names.
fn snapshots(at: &Path) -> std::io::Result<Vec<String>> {
    let held = match fs::read_dir(at.join("snapshots")) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        held => held?,
    };
    held.map(|one| Ok(one?.file_name().to_string_lossy().into_owned()))
        .collect()
}
/// The mark in the folder `at` names those of its revisions that it named, and those that are `new`
/// by their names; none that is not there.
fn marks(at: &Path, new: impl Fn(&str) -> bool) -> std::io::Result<()> {
    let mark = at.join(BROUGHT);
    let named = fs::read_to_string(&mark)?;
    let mut held = snapshots(at)?;
    held.retain(|name| named.lines().any(|l| l == name) || new(name));
    fs::write(&mark, held.join("\n"))
}
impl Drop for Brings {
    fn drop(&mut self) {
        // (where it cannot be written the model stays, whatever is asked)
        let _ = self.over();
    }
}
/// Whether all that is in the folder `at` came by the cluster's downloads.
fn all_brought(at: &Path) -> bool {
    let Ok(all) = fs::read_to_string(at.join(BROUGHT)) else {
        return false;
    };
    snapshots(at).is_ok_and(|held| held.iter().all(|name| all.lines().any(|l| l == name)))
}

/// A download that runs. It ends with this program, and with this value.
struct Program {
    child: Child,
    /// The last line that it wrote to its error output, once it closed that.
    last: Receiver<String>,
    /// (dropped after the program was waited for)
    _brings: Brings,
}
impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Program {
    fn start(engine: &Path, task: &Task, at: Option<PathBuf>) -> Result<Self> {
        // (its name and revision are words of the engine's command line: looked at here too)
        if !named(&task.hub) {
            return Err(NO_MODEL.into());
        }
        let at = at.ok_or("this user has no Hub cache")?;
        let brings = Brings::into(at.clone(), task.hub.1.clone());
        let brings = brings.map_err(|e| format!("{}: {e}", at.display()))?;
        let mut command = Command::new(engine);
        command.args(["fetch", &task.hub.0]);
        if let Some(rev) = &task.hub.1 {
            command.args(["--revision", rev]);
        }
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{}: {e}", engine.display()))?;
        let (say, last) = channel();
        let errors = child.stderr.take();
        thread::spawn(move || {
            let mut last = String::new();
            let lines = errors.map(BufReader::new).into_iter().flat_map(lines);
            for line in lines.filter(|l| !l.trim().is_empty()) {
                last = line;
            }
            let _ = say.send(last);
        });
        Ok(Self {
            child,
            last,
            _brings: brings,
        })
    }
    /// None while it runs; then why it failed, or that it did not.
    fn over(&mut self) -> Option<Option<String>> {
        let over = self.child.try_wait().ok()??;
        if over.success() {
            return Some(None);
        }
        let last = self.last.recv_timeout(Duration::from_millis(200));
        let last = last.unwrap_or_default();
        Some(Some(match last.trim() {
            "" => format!("the download ended ({over})"),
            last => last.to_owned(),
        }))
    }
}
/// The lines of what a program writes: a line that is written over itself (a bar) counts once, and
/// one is read to 4 KiB at most.
fn lines(from: impl BufRead) -> impl Iterator<Item = String> {
    let mut bytes = from.bytes().map_while(std::result::Result::ok);
    std::iter::from_fn(move || {
        let (mut line, mut any) = (Vec::new(), false);
        for b in bytes.by_ref() {
            any = true;
            match b {
                b'\n' | b'\r' => break,
                b if line.len() < 4096 => line.push(b),
                _ => (),
            }
        }
        any.then(|| String::from_utf8_lossy(&line).into_owned())
    })
}

pub(super) struct Files {
    /// The Hub's cache of whoever runs this program, and whether they keep it offline.
    cache: Option<PathBuf>,
    offline: bool,
    fetches: Fetches,
    /// Asked for, and not followed: they name no model.
    refused: Vec<Id>,
    /// What was last seen of each task's folder, and when.
    seen: AllSeen,
    at: Option<Instant>,
    measured: Option<Instant>,
    programs: BTreeMap<Id, Program>,
    deletes: BTreeMap<Id, Receiver<Result<()>>>,
}
impl Default for Files {
    fn default() -> Self {
        let offline = glyd_net::offline().is_some();
        Self::new(crate::surroundings::hub_cache(), offline)
    }
}
impl Files {
    fn new(cache: Option<PathBuf>, offline: bool) -> Self {
        Self {
            cache,
            offline,
            fetches: Fetches::default(),
            refused: Vec::new(),
            seen: Vec::new(),
            at: None,
            measured: None,
            programs: BTreeMap::new(),
            deletes: BTreeMap::new(),
        }
    }
    /// Follows `asked`. `whole`: whether these files are here, as `Seen::whole` has it; `used`: the
    /// folders of the models that are served here now, or are about to be. The ids of the downloads
    /// that have just ended: their files are to be looked for again.
    pub fn turn(
        &mut self,
        engine: &Path,
        asked: &[Task],
        whole: impl Fn(&Digest) -> Option<bool>,
        used: &[PathBuf],
    ) -> Vec<Id> {
        let (named, not): (Vec<Task>, Vec<Task>) =
            asked.iter().cloned().partition(|task| named(&task.hub));
        self.refused = not.iter().map(|task| task.id).collect();
        let asked = &named[..];
        let cache = self.cache.clone();
        let cache = cache.as_deref();
        let now = Instant::now();
        let passed = self.at.replace(now).map_or(Duration::ZERO, |at| now - at);
        let mut ended = Vec::new();
        let over = self.programs.iter_mut();
        let over = over.filter_map(|(id, p)| Some((*id, p.over()?)));
        for (id, why) in over.collect::<Vec<_>>() {
            self.programs.remove(&id);
            // (measured now: whether more of it came is what its next try waits by)
            let of = self
                .seen
                .iter_mut()
                .find(|(t, _)| self.fetches.runs(t) && t.id == id);
            let held = of.map_or(0, |(task, seen)| {
                *seen = measure(cache, task, used);
                seen.held
            });
            let why = why.as_deref().map(beside::line);
            self.fetches.ended(id, why.as_deref(), held);
            self.measured = None;
            ended.push(id);
        }
        let over = self.deletes.iter();
        let over = over.filter_map(|(id, heard)| match heard.try_recv() {
            Ok(came) => Some((*id, came.err())),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some((*id, Some("it was not deleted".into()))),
        });
        for (id, why) in over.collect::<Vec<_>>() {
            self.deletes.remove(&id);
            self.fetches
                .ended(id, why.as_deref().map(beside::line).as_deref(), 0);
        }
        if self.measured.is_none_or(|t| t.elapsed() >= MEASURE_EVERY) {
            self.measured = Some(now);
            self.seen
                .retain(|(task, _)| self.fetches.runs(task) || asked.contains(task));
            for (task, seen) in &mut self.seen {
                *seen = measure(cache, task, used);
            }
        }
        for task in asked {
            if !self.seen.iter().any(|(of, _)| of == task) {
                self.seen.push((task.clone(), measure(cache, task, used)));
            }
        }
        for (task, seen) in self.seen.iter_mut().filter(|(t, _)| asked.contains(t)) {
            seen.whole = match ended.contains(&task.id) {
                true => None,
                false => match (&task.files, task.what) {
                    (Some(files), What::Fetch) => whole(files),
                    (None, What::Fetch) => Some(snapshot(cache, &task.hub).is_some()),
                    (_, What::Delete) => {
                        let there = |at: PathBuf| at.exists() || away(&at, task.id).exists();
                        Some(folder(cache, &task.hub).is_some_and(there))
                    }
                },
            };
        }
        for step in (self.fetches).pass(asked, &self.seen, self.offline, passed) {
            self.step(engine, asked, step, used);
        }
        ended
    }
    fn step(&mut self, engine: &Path, asked: &[Task], step: Step, used: &[PathBuf]) {
        let task = |id: Id| asked.iter().find(|t| t.id == id);
        match step {
            Step::Start(id) => {
                let Some(task) = task(id) else { return };
                let at = folder(self.cache.as_deref(), &task.hub);
                match Program::start(engine, task, at) {
                    Ok(program) => {
                        println!("DOWNLOADS: {}, as the cluster was asked.", task.hub.0);
                        self.programs.insert(id, program);
                    }
                    Err(why) => self.fetches.ended(id, Some(&beside::line(&why)), 0),
                }
            }
            // (dropped, it is ended and waited for)
            Step::Stop(id) => {
                if self.programs.remove(&id).is_some() {
                    self.fetches.ended(id, Some("it was cancelled"), 0);
                }
            }
            Step::Delete(id) => {
                let Some(task) = task(id) else { return };
                match self.take_away(task, used) {
                    Ok(None) => self.fetches.ended(id, None, 0),
                    Ok(Some(away)) => {
                        println!("DELETES: {}, as the cluster was asked.", task.hub.0);
                        let (say, heard) = channel();
                        self.deletes.insert(id, heard);
                        thread::spawn(move || {
                            let said = |e| format!("{}: {e}", away.display());
                            let _ = say.send(fs::remove_dir_all(&away).map_err(said));
                        });
                    }
                    Err(why) => self.fetches.ended(id, Some(&why), 0),
                }
            }
        }
    }
    /// The folder of a model that is to be deleted, out of the cache, where no model that is served
    /// here is in it at this moment: `used` is of now, whatever was seen of it before. (Nothing here
    /// starts a stage between the look and the rename.)
    fn take_away(&self, task: &Task, used: &[PathBuf]) -> Result<Option<PathBuf>> {
        let at = folder(self.cache.as_deref(), &task.hub).ok_or(NO_MODEL)?;
        match in_use(&at, used) {
            true => Err(IN_USE.into()),
            // (one whose folder is out of the cache already goes on)
            false if fs::symlink_metadata(&at).is_ok() && !all_brought(&at) => {
                Err(NOT_BROUGHT.into())
            }
            false => take_away(&at, task.id),
        }
    }
    /// Nothing was asked of it, and nothing of it runs still.
    pub fn idle(&self) -> bool {
        let runs = !self.programs.is_empty() || !self.deletes.is_empty();
        !runs && self.fetches.stand().is_empty() && self.refused.is_empty()
    }
    /// How each task stands, with the bytes of its model that are here.
    pub fn stand(&self) -> Vec<(Id, State, u64)> {
        let held = |task: &Task| self.seen.iter().find(|(of, _)| of == task);
        let held = |task| held(task).map_or(0, |(_, seen)| seen.held);
        let refused = self.refused.iter().map(|id| (*id, failed(NO_MODEL), 0));
        let all = self.fetches.stand().into_iter();
        all.map(|(task, state)| (task.id, state, held(task)))
            .chain(refused)
            .collect()
    }
}
/// Whether one of `used`, the folders that models are served from, is in the folder `at`.
fn in_use(at: &Path, used: &[PathBuf]) -> bool {
    // (what a model that is served is read from may be named by another way to it)
    let real = at.canonicalize().ok();
    let in_it = |p: &Path| p.starts_with(at) || real.as_ref().is_some_and(|r| p.starts_with(r));
    (used.iter()).any(|p| in_it(p) || p.canonicalize().is_ok_and(|p| in_it(&p)))
}
fn measure(cache: Option<&Path>, task: &Task, used: &[PathBuf]) -> Seen {
    let Some(at) = folder(cache, &task.hub) else {
        return Seen::default();
    };
    let disk = there(&at).and_then(starlings_adapters::resources::disk_of);
    let (disk, free) = disk.unwrap_or_default();
    Seen {
        whole: None,
        held: held(&at),
        used: in_use(&at, used),
        writes: writes(&at),
        disk,
        free,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn id() -> Id {
        crate::asks::new_id()
    }
    /// A line that is written over itself is a line each time, and none is kept that is too long.
    #[test]
    fn the_last_line_of_a_program_is_found() {
        let said = b"one\r10%\r20%\nno route to the Hub\n\n";
        let all: Vec<String> = lines(&said[..]).collect();
        assert_eq!(all, ["one", "10%", "20%", "no route to the Hub", ""]);
        let long = [vec![b'x'; 10_000], b"\nend".to_vec()].concat();
        let all: Vec<String> = lines(&long[..]).collect();
        assert_eq!((all[0].len(), &*all[1]), (4096, "end"));
    }

    /// A model in the Hub's cache as a download leaves it: its folder, and what a stage reads.
    #[cfg(unix)]
    fn model(cache: &Path, name: &str, bytes: usize) -> [PathBuf; 2] {
        let at = cache.join(format!("models--{}", name.replace('/', "--")));
        let snapshot = at.join("snapshots").join("a".repeat(40));
        for folder in [&snapshot, &at.join("refs")] {
            fs::create_dir_all(folder).unwrap();
        }
        fs::write(snapshot.join("config.json"), vec![b' '; bytes]).unwrap();
        fs::write(at.join("refs/main"), "a".repeat(40)).unwrap();
        [at, snapshot]
    }
    #[cfg(unix)]
    fn task(id: Id, what: What, name: &str) -> Task {
        Task {
            id,
            what,
            files: None,
            hub: (name.into(), None),
            bytes: 0,
        }
    }
    /// A program that runs until it is ended, whatever it is told to fetch.
    #[cfg(unix)]
    const ENGINE: &str = "/usr/bin/yes";
    #[cfg(unix)]
    impl Files {
        /// Follows `asked` until no delete runs any more, and says how the last of them stands.
        fn follow(&mut self, asked: &[Task], used: &[PathBuf]) -> (State, u64) {
            loop {
                self.turn(Path::new(ENGINE), asked, |_| Some(false), used);
                if self.deletes.is_empty() {
                    let (id, state, held) = self.stand().pop().unwrap();
                    assert_eq!(id, asked.last().unwrap().id);
                    return (state, held);
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
    #[cfg(unix)]
    fn is_kept(state: &State, at: &Path) {
        assert!(at.join("refs/main").is_file(), "deleted: {}", at.display());
        assert!(state.why().contains("runs here"), "{state:?}");
    }

    /// Another task by the same id is another task: what was just seen of the first one's model
    /// says nothing of the second one's.
    #[cfg(unix)]
    #[test]
    fn a_served_model_keeps_its_files_whatever_was_asked_by_that_id_before() {
        let cache = tempfile::tempdir().unwrap();
        model(cache.path(), "org/one", 1000);
        let [two, serves] = model(cache.path(), "org/two", 1000);
        let mut files = Files::new(Some(cache.path().into()), true);
        let (id, used) = (id(), [serves]);
        let (state, _) = files.follow(&[task(id, What::Fetch, "org/one")], &used);
        assert_eq!(state, State::Done);
        let (state, _) = files.follow(&[task(id, What::Delete, "org/two")], &used);
        is_kept(&state, &two);
    }
    #[cfg(unix)]
    #[test]
    fn what_is_here_of_one_model_is_not_said_of_another() {
        let cache = tempfile::tempdir().unwrap();
        model(cache.path(), "org/one", 100_000);
        let mut files = Files::new(Some(cache.path().into()), true);
        let id = id();
        let (_, held) = files.follow(&[task(id, What::Fetch, "org/one")], &[]);
        assert!(held >= 100_000, "{held}");
        let (state, held) = files.follow(&[task(id, What::Fetch, "org/three")], &[]);
        assert!(state.why().contains("offline"), "{state:?}");
        assert_eq!(held, 0, "nothing of it is here");
    }

    /// Whether a model is served is looked at right before its files are deleted.
    #[cfg(unix)]
    #[test]
    fn a_model_that_runs_by_then_keeps_its_files() {
        let cache = tempfile::tempdir().unwrap();
        let [one, serves] = model(cache.path(), "org/one", 1000);
        let mut files = Files::new(Some(cache.path().into()), false);
        let fetch = Task {
            files: Some(starlings_protocol::byte_digest(b"others")),
            ..task(id(), What::Fetch, "org/one")
        };
        let delete = task(id(), What::Delete, "org/one");
        // (it waits for the download in that folder, which is ended first)
        let (state, _) = files.follow(&[fetch.clone(), delete.clone()], &[]);
        assert_eq!((state, files.programs.len()), (State::Waiting, 1));
        let used = [serves];
        let (state, _) = files.follow(std::slice::from_ref(&delete), &used);
        assert_eq!((state, files.programs.len()), (State::Waiting, 0));
        let (state, _) = files.follow(&[delete], &used);
        is_kept(&state, &one);
    }

    /// What the cluster downloaded is deleted at its word; what the machine's user had is not, also
    /// where a download was asked for on top of it, nor what they brought beside it since, also
    /// where the cluster was asked for that same revision afterwards.
    #[cfg(unix)]
    #[test]
    fn only_what_the_cluster_downloaded_is_deleted() {
        let cache = tempfile::tempdir().unwrap();
        let mut files = Files::new(Some(cache.path().into()), false);
        let mut delete = |name: &str| {
            let (state, _) = files.follow(&[task(id(), What::Delete, name)], &[]);
            state
        };
        let kept = |state: State| state.why().contains("not all of it is the cluster's");
        let (a, b) = ("a".repeat(40), "b".repeat(40));
        let brings = |at: &Path, rev: &str| Brings::into(at.into(), Some(rev.into())).unwrap();
        let [own, _] = model(cache.path(), "org/own", 1000);
        drop(brings(&own, &a));
        assert!(kept(delete("org/own")) && own.join("refs/main").is_file());
        let ours = |name: &str, rev: Option<String>| {
            let at = cache.path().join(format!("models--org--{name}"));
            let brings = Brings::into(at.clone(), rev).unwrap();
            model(cache.path(), &format!("org/{name}"), 1000);
            drop(brings);
            at
        };
        for rev in [Some(a.clone()), None] {
            let one = ours("one", rev);
            assert_eq!((delete("org/one"), one.exists()), (State::Done, false));
        }
        // (its user brings another revision, and the cluster is asked for that one too)
        let two = ours("two", Some(a.clone()));
        fs::create_dir(two.join("snapshots").join(&b)).unwrap();
        assert!(kept(delete("org/two")));
        for _ in 0..2 {
            drop(brings(&two, &b));
            assert!(kept(delete("org/two")) && two.join("refs/main").is_file());
        }
        // (two came while none was named; and one that is gone when its user brings it again)
        let both = cache.path().join("models--org--both");
        let unnamed = Brings::into(both.clone(), None).unwrap();
        model(cache.path(), "org/both", 1000);
        fs::create_dir(both.join("snapshots").join(&b)).unwrap();
        drop(unnamed);
        assert!(kept(delete("org/both")) && both.join("refs/main").is_file());
        let again = ours("again", Some(a.clone()));
        fs::remove_dir_all(again.join("snapshots")).unwrap();
        drop(brings(&again, &a));
        model(cache.path(), "org/again", 1000);
        assert!(kept(delete("org/again")) && again.join("refs/main").is_file());
        // (a download of which nothing was heard again)
        let lost = cache.path().join("models--org--lost");
        std::mem::forget(brings(&lost, &a));
        model(cache.path(), "org/lost", 1000);
        assert!(kept(delete("org/lost")) && lost.join("refs/main").is_file());
    }
    /// A download that was cancelled or never began, or that brought no model yet, leaves no word
    /// for what its machine's user brings afterwards.
    #[cfg(unix)]
    #[test]
    fn a_download_that_brought_nothing_leaves_no_word() {
        for (engine, part) in [(ENGINE, false), (ENGINE, true), ("/no/such/program", false)] {
            let cache = tempfile::tempdir().unwrap();
            let at = cache.path().join("models--org--none");
            let mut files = Files::new(Some(cache.path().into()), false);
            let rev = "a".repeat(40);
            let fetch = Task {
                files: Some(starlings_protocol::byte_digest(b"others")),
                hub: ("org/none".into(), Some(rev.clone())),
                ..task(id(), What::Fetch, "")
            };
            let mut turn = |asked: &[Task]| {
                files.turn(Path::new(engine), asked, |_| Some(false), &[]);
                files.programs.len()
            };
            let runs = turn(&[fetch]);
            assert_eq!((runs, at.exists()), ((engine == ENGINE).into(), runs == 1));
            if part {
                fs::create_dir(at.join("blobs")).unwrap();
            }
            assert_eq!((turn(&[]), at.exists()), (0, part));
            model(cache.path(), "org/none", 1000);
            let (state, _) = files.follow(&[task(id(), What::Delete, "org/none")], &[]);
            assert!(state.why().contains("not all of it"), "{state:?}");
            assert!(at.join("refs/main").is_file());
        }
    }

    /// A delete that ended with the program goes on when the task is followed again.
    #[cfg(unix)]
    #[test]
    fn a_delete_that_was_cut_short_goes_on() {
        let cache = tempfile::tempdir().unwrap();
        let [one, _] = model(cache.path(), "org/one", 1000);
        let delete = task(id(), What::Delete, "org/one");
        let left = take_away(&one, delete.id).unwrap().unwrap();
        assert!(left.is_dir() && !one.exists());
        let mut files = Files::new(Some(cache.path().into()), false);
        let (state, _) = files.follow(std::slice::from_ref(&delete), &[]);
        assert_eq!((state, left.exists()), (State::Done, false));
    }

    /// What names no model of the Hub is said to, and nothing is looked at, started or deleted.
    #[cfg(unix)]
    #[test]
    fn a_task_that_names_no_model_is_refused() {
        let cache = tempfile::tempdir().unwrap();
        let mut files = Files::new(Some(cache.path().join("hub")), false);
        let rev = |rev: &str| (String::from("org/one"), Some(rev.to_owned()));
        let bad = [
            ("../../org".into(), None),
            ("-h/one".into(), None),
            ("org".into(), None),
            rev("main"),
            rev("../../x"),
            rev("--force"),
        ];
        for (hub, what) in (bad.iter()).flat_map(|h| [(h, What::Fetch), (h, What::Delete)]) {
            let bad = Task {
                hub: hub.clone(),
                ..task(id(), what, "")
            };
            let (state, held) = files.follow(std::slice::from_ref(&bad), &[]);
            assert!(matches!(state, State::Failed { .. }), "{hub:?}: {state:?}");
            assert!(state.why().contains("no model of the Hub"), "{state:?}");
            assert_eq!((held, files.programs.len()), (0, 0), "{hub:?}");
            assert!(
                Program::start(Path::new(ENGINE), &bad, None).is_err(),
                "{hub:?}"
            );
        }
        assert!(!cache.path().join("hub").exists());
    }

    /// What is counted is what is on the disk, and a link is not followed: another folder's files
    /// are not this one's.
    #[cfg(unix)]
    #[test]
    fn a_link_is_neither_counted_nor_followed() {
        let root = tempfile::tempdir().unwrap();
        let (at, other) = (root.path().join("at"), root.path().join("other"));
        for folder in [&at.join("in"), &other] {
            fs::create_dir_all(folder).unwrap();
        }
        fs::write(at.join("in/file"), vec![1; 100_000]).unwrap();
        let one = held(&at);
        assert!((100_000..200_000).contains(&one), "{one}");
        fs::write(other.join("file"), vec![1; 1_000_000]).unwrap();
        std::os::unix::fs::symlink(&other, at.join("in/link")).unwrap();
        std::os::unix::fs::symlink(other.join("file"), at.join("file")).unwrap();
        assert_eq!(held(&at), one);
        assert!(writes(&at.join("not/there/yet")));
    }

    /// Only a name of the Hub names a folder, and that one alone is deleted: of a link to another
    /// place the link, and nothing that is there.
    #[cfg(unix)]
    #[test]
    fn a_delete_leaves_what_a_link_leads_to() {
        for name in ["../../etc", "org", "org/..", "org/a/b", "/etc/x", ""] {
            let cache = Some(Path::new("/cache"));
            assert!(folder(cache, &(name.into(), None)).is_none(), "{name:?}");
        }
        let root = tempfile::tempdir().unwrap();
        let (hub, other) = (root.path().join("hub"), root.path().join("other"));
        let (one, two) = (hub.join("models--org--one"), hub.join("models--org--two"));
        for folder in [&one.join("blobs"), &other] {
            fs::create_dir_all(folder).unwrap();
        }
        fs::write(one.join("blobs/a"), "a").unwrap();
        fs::write(other.join("kept"), "b").unwrap();
        std::os::unix::fs::symlink(other.join("kept"), one.join("blobs/link")).unwrap();
        std::os::unix::fs::symlink(&other, &two).unwrap();
        for (at, folder) in [(&one, true), (&two, false)] {
            let away = take_away(at, id()).unwrap();
            assert!(fs::symlink_metadata(at).is_err());
            assert_eq!(away.is_some(), folder, "what is left to delete");
            away.map(fs::remove_dir_all).transpose().unwrap();
        }
        assert_eq!(take_away(&one, id()), Ok(None));
        assert_eq!(fs::read_to_string(other.join("kept")).unwrap(), "b");
        assert_eq!(fs::read_dir(&hub).unwrap().count(), 0);
    }
}
