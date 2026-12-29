//! What a cluster's operator asked it to run (#200), as its coordinator keeps it.
//!
//! Each ask is what is wanted now, not a word that waits to be read: said twice, or read again by a
//! coordinator that started in the middle, it is the same. The program that coordinates (`up`)
//! compares it with what runs, brings the one to the other (`keeper`), and writes here what came of
//! it. The machine that goes on in the coordinator's place has all of it (`starlings_security`).
//!
//! `run`, `stop`, `resume` and `ps` are its commands, asked on the machine that coordinates.
use crate::brings::{self, Bring, Part};
use crate::cluster::{Command, Result as Said};
use crate::keeper::{Row, Want};
use serde::{Deserialize, Serialize};
use starlings_protocol::{Digest, RequestId as Id};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::path::Path;
use std::time::{Duration, Instant};

/// The models asked for at once, those that wait or are paused with them.
pub const MOST_ASKS: usize = 16;
/// The ids kept of models that were stopped, so that none starts again by a word that comes late.
const MOST_STOPPED: usize = 256;
/// The bytes of one page of `Book::page`: an answer of the daemon has 16 KiB.
const PAGE: usize = 12 << 10;
/// The bytes of a reason, cut where it is longer.
const MOST_WHY: usize = 240;
/// `up` says each second how its models stand; not heard for so long, it does not run.
const SILENT: Duration = Duration::from_secs(10);

/// What `up` found a wanted model to be.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Found {
    pub files: Digest,
    /// `keeper::Ask::bytes`
    pub bytes: u64,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Asked {
    pub want: Want,
    /// None until `up` has looked at the model.
    pub found: Option<Found>,
    /// The machines it is placed on and what it takes of each. Empty: none.
    pub at: BTreeMap<u32, u64>,
    /// Why it is not placed until its operator says so.
    pub paused: Option<String>,
    /// How often its operator said `resume`.
    pub resumed: u32,
    /// Its operator stopped it: it is gone from here once its last stage has ended.
    pub stops: bool,
}

/// The model that the cluster was started with, which no ask is for.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct First {
    pub name: String,
    pub files: Digest,
    /// The machines it is on, by their places.
    pub machines: BTreeSet<u32>,
    /// Whether every part of it is loaded.
    pub serves: bool,
}

impl First {
    fn stands(&self) -> &'static str {
        match self.serves {
            true => "ready",
            false => "loading",
        }
    }
}

/// What is said about a model: the first three by its operator, the others by `up`.
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "word", rename_all = "snake_case", deny_unknown_fields)]
pub enum Word {
    Start {
        want: Want,
    },
    Stop {
        id: Id,
    },
    Resume {
        id: Id,
    },
    /// What `up` found, where the model is placed, and whether it is paused, as it was when it had
    /// been resumed `resumed` times.
    Kept {
        id: Id,
        found: Option<Found>,
        at: Vec<(u32, u64)>,
        paused: Option<String>,
        resumed: u32,
    },
    /// Nothing of a stopped model runs any more.
    Gone {
        id: Id,
    },
    /// A model is to be downloaded, or deleted (`brings`).
    Bring {
        bring: Bring,
    },
    /// Its operator cancelled that, or every machine is through.
    BringOver {
        id: Id,
    },
    /// How it stands on each machine, as `up` says.
    BringStands {
        id: Id,
        parts: Vec<Part>,
    },
    /// How each model stands now, and the one the cluster was started with.
    Stand {
        rows: Vec<Row>,
        first: Option<First>,
    },
}

/// Why a word is not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// This id is another ask already.
    Differs,
    /// This id was stopped, and stays so.
    Stopped,
    Full,
    Unknown,
    Invalid,
    Bring(brings::Refused),
}
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let words = match self {
            Self::Differs => "this id was used for another model or other settings",
            Self::Stopped => "this id was stopped, and is not started again",
            Self::Full => "the cluster has 16 models already: stop one first",
            Self::Unknown => "no model of the cluster has this id",
            Self::Invalid => "the model or its settings are not valid",
            Self::Bring(why) => return why.fmt(f),
        };
        f.write_str(words)
    }
}

/// Drawn as a daemon starts: what `up` gives a coordinator beside its approved launch, one that
/// started again does not have.
#[derive(Clone, Copy, Debug)]
struct Began(Id);
impl Default for Began {
    fn default() -> Self {
        Self(new_id())
    }
}
pub(crate) fn new_id() -> Id {
    let id = uuid::Uuid::new_v4().to_string();
    id.parse().expect("a new uuid is one")
}

#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Book {
    asks: Vec<Asked>,
    stopped: VecDeque<Id>,
    #[serde(default)]
    pub brings: brings::Book,
    #[serde(skip)]
    began: Began,
    /// How the models stand, as `up` said last; never written down.
    #[serde(skip)]
    rows: Option<(Instant, Vec<Row>, Option<First>)>,
}
/// Some of the asks, from one place in their order on.
#[derive(Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Page {
    pub asks: Vec<(Asked, Option<Row>)>,
    /// How many there are in all.
    pub all: usize,
    /// Whether `up` says how they stand: it does not run otherwise.
    pub kept: bool,
    pub first: Option<First>,
    /// Another one each time the coordinator starts.
    pub began: Id,
}
impl Book {
    /// What was written down last, in place of what is here; how the models stand is kept.
    pub fn read(&mut self, saved: Option<&str>) -> Said<()> {
        let (rows, began) = (self.rows.take(), self.began);
        let brings = std::mem::take(&mut self.brings);
        *self = saved.map_or(Ok(Self::default()), |text| {
            serde_json::from_str(text).map_err(|e| format!("the models asked for: {e}"))
        })?;
        let asks = std::mem::replace(&mut self.brings, brings).asks;
        self.brings.keep(asks);
        (self.rows, self.began) = (rows, began);
        Ok(())
    }
    pub fn text(&self) -> String {
        serde_json::to_string(self).expect("strings and numbers")
    }
    fn at(&mut self, id: Id) -> Option<&mut Asked> {
        self.asks.iter_mut().find(|a| a.want.id == id)
    }
    /// Takes a word: whether anything is to be written down for it.
    pub fn say(&mut self, word: Word, now: Instant) -> Result<bool, Refused> {
        match word {
            Word::Start { want } => self.start(want),
            Word::Stop { id } => Ok(self.stop(id)),
            Word::Resume { id } => {
                let asked = self.at(id).filter(|a| !a.stops).ok_or(Refused::Unknown)?;
                asked.resumed = asked.resumed.wrapping_add(1);
                asked.paused = None;
                Ok(true)
            }
            Word::Kept {
                id,
                found,
                at,
                paused,
                resumed,
            } => {
                let asked = self.at(id).ok_or(Refused::Unknown)?;
                let before = asked.clone();
                (asked.found, asked.at) = (found.or(asked.found.take()), at.into_iter().collect());
                // (a pause from before its operator's last word is over)
                if asked.resumed == resumed {
                    asked.paused = paused.map(cut);
                }
                Ok(*asked != before)
            }
            Word::Gone { id } => {
                let before = self.asks.len();
                self.asks.retain(|a| a.want.id != id || !a.stops);
                Ok(self.asks.len() != before)
            }
            Word::Bring { bring } => self.brings.ask(bring).map_err(Refused::Bring),
            Word::BringOver { id } => Ok(self.brings.over(id, now)),
            Word::BringStands { id, parts } => {
                self.brings.stand(id, parts);
                Ok(false)
            }
            Word::Stand { mut rows, first } => {
                rows.truncate(MOST_ASKS);
                for row in &mut rows {
                    row.state = cut(std::mem::take(&mut row.state));
                    row.why = row.why.take().map(cut);
                }
                let first = first.map(|f| First {
                    name: cut(f.name),
                    ..f
                });
                self.rows = Some((now, rows, first));
                Ok(false)
            }
        }
    }
    fn start(&mut self, want: Want) -> Result<bool, Refused> {
        if !want.valid() {
            return Err(Refused::Invalid);
        }
        if self.stopped.contains(&want.id) {
            return Err(Refused::Stopped);
        }
        if let Some(there) = self.at(want.id) {
            return match there.want == want {
                true => Ok(false),
                false => Err(Refused::Differs),
            };
        }
        if self.asks.len() >= MOST_ASKS {
            return Err(Refused::Full);
        }
        self.asks.push(Asked {
            want,
            found: None,
            at: BTreeMap::new(),
            paused: None,
            resumed: 0,
            stops: false,
        });
        Ok(true)
    }
    /// It ends, and never starts again under this id. One this coordinator has not heard of is kept
    /// too, for a start that comes after its stop.
    fn stop(&mut self, id: Id) -> bool {
        let new = !self.stopped.contains(&id);
        if new {
            self.stopped.push_back(id);
        }
        while self.stopped.len() > MOST_STOPPED {
            self.stopped.pop_front();
        }
        if let Some(asked) = self.at(id) {
            asked.stops = true;
        }
        new
    }
    /// The asks from the `from`th on, as many as one answer holds.
    pub fn page(&self, from: usize, now: Instant) -> Page {
        let stood =
            (self.rows.as_ref()).filter(|(at, ..)| now.saturating_duration_since(*at) < SILENT);
        let rows = stood.map(|(_, rows, _)| rows);
        let mut asks = Vec::new();
        let mut bytes = 0;
        for asked in self.asks.iter().skip(from) {
            let row = rows.and_then(|rows| rows.iter().find(|r| r.id == asked.want.id));
            let one = (asked.clone(), row.cloned());
            bytes += serde_json::to_vec(&one).map_or(PAGE, |b| b.len());
            if bytes > PAGE && !asks.is_empty() {
                break;
            }
            asks.push(one);
        }
        Page {
            asks,
            all: self.asks.len(),
            kept: rows.is_some(),
            first: stood.and_then(|(.., first)| first.clone()),
            began: self.began.0,
        }
    }
}
/// At most `MOST_WHY` bytes, in one line.
pub(crate) fn cut(why: String) -> String {
    crate::cluster_plan::line(&why, MOST_WHY)
}

const USAGE: &str = "use run MODEL[:LEVEL] [--ctx N] [--sessions N] [--drafts N] [--on 2,3] [--fetch], \
                     stop MODEL|ID, resume MODEL|ID, or ps [--json]";
const HERE: &str = "ask on the machine that coordinates the cluster: the first one, or the one that \
                    went on in its place";

/// `run`, `stop`, `resume` or `ps` with its `args`: None where it is none of them (`stop` alone ends
/// the daemon).
pub fn command(state: &Path, args: &[OsString]) -> Option<Said<()>> {
    let (command, rest) = args.split_first()?;
    let words: Option<Vec<&str>> = rest.iter().map(|a| a.to_str()).collect();
    let Some(words) = words else {
        return matches!(command.to_str(), Some("run" | "resume" | "ps"))
            .then(|| Err(USAGE.into()));
    };
    Some(match (command.to_str()?, &words[..]) {
        ("run", [model, flags @ ..]) if !model.starts_with('-') => run(state, model, flags),
        ("stop", [model]) if !model.starts_with('-') => stop(state, model),
        ("resume", [model]) if !model.starts_with('-') => resume(state, model),
        ("ps", []) => ps(state, false),
        ("ps", ["--json"]) => ps(state, true),
        ("run" | "resume" | "ps", _) => Err(USAGE.into()),
        _ => return None,
    })
}
/// A model as it was named, with its level.
fn named(want: &Want) -> String {
    let level = want.level.as_ref().map(|l| format!(":{l}"));
    want.model.clone() + &level.unwrap_or_default()
}
fn run(state: &Path, model: &str, flags: &[&str]) -> Said<()> {
    let (name, level) = crate::cluster_plan::level_tag(model)?;
    // (a folder is the same one wherever `up` looks for it)
    let model = match std::fs::canonicalize(name) {
        Ok(folder) if Path::new(name).is_absolute() || name.starts_with('.') => {
            folder.to_str().ok_or(USAGE)?.to_owned()
        }
        _ => name.to_owned(),
    };
    let mut want = Want {
        id: new_id(),
        model,
        level: level.map(str::to_owned),
        context: 4096,
        sessions: None,
        drafts: 7,
        on: BTreeSet::new(),
    };
    let fetches = flags.contains(&"--fetch");
    let flags: Vec<&str> = flags.iter().filter(|f| **f != "--fetch").copied().collect();
    for flag in flags.chunks(2) {
        let &[flag, value] = flag else {
            return Err(USAGE.into());
        };
        let number = || value.parse::<u32>().map_err(|_| USAGE);
        match flag {
            "--ctx" => want.context = number()?,
            "--sessions" => want.sessions = Some(number()?),
            "--drafts" => want.drafts = number()?,
            // (people count the machines from one, as `ps` and `up` name them)
            "--on" => {
                let places = value.split(',').map(|p| {
                    let place = p.parse::<u32>().ok();
                    place.and_then(|p| p.checked_sub(1)).ok_or(USAGE)
                });
                want.on = places.collect::<Result<_, _>>()?;
                if want.on.len() < 2 {
                    return Err("a model runs on two machines at least: --on 1,2".into());
                }
            }
            _ => return Err(USAGE.into()),
        }
    }
    let (id, name) = (short(&want.id), named(&want));
    let bring = fetches.then(|| (want.model.clone(), want.on.clone()));
    say(state, Word::Start { want })?;
    if let Some((model, on)) = bring {
        brings::start(state, &model, on)?;
    }
    let how = typed("`starlings ps` says how it stands");
    println!("ASKED: {name} runs as {id} as soon as machines of the cluster hold it; {how}.");
    Ok(())
}
fn stop(state: &Path, model: &str) -> Said<()> {
    let asked = find(state, model)?;
    say(state, Word::Stop { id: asked.id })?;
    println!("STOPPING: {} ({})", named(&asked), short(&asked.id));
    Ok(())
}
fn resume(state: &Path, model: &str) -> Said<()> {
    let asked = find(state, model)?;
    say(state, Word::Resume { id: asked.id })?;
    println!("RESUMED: {} ({})", named(&asked), short(&asked.id));
    Ok(())
}
fn ps(state: &Path, json: bool) -> Said<()> {
    let Page {
        asks, kept, first, ..
    } = all(state)?;
    let brings = brings::all(state)?;
    if json {
        let own = first.iter().map(|first| {
            let machines: Vec<u32> = first.machines.iter().map(|p| p + 1).collect();
            serde_json::json!({
                "id": null, "model": first.name, "files": first.files, "level": null, "state": first.stands(),
                "why": null, "machines": machines, "bytes": null,
            })
        });
        let asked = asks.iter().map(|(a, row)| shown(a, row.as_ref()));
        let models: Vec<_> = own.chain(asked).collect();
        let text = serde_json::to_string(&serde_json::json!({
            "kept": kept, "models": models, "files": brings::json(&brings),
        }));
        println!("{}", text.map_err(|e| e.to_string())?);
        return Ok(());
    }
    if let Some(first) = &first {
        let machines: Vec<String> = first.machines.iter().map(|p| (p + 1).to_string()).collect();
        println!(
            "{:<8}  {:<8}  {}  on machines {}  the cluster was started with it",
            "-",
            first.stands(),
            first.name,
            machines.join(", ")
        );
    }
    if asks.is_empty() {
        println!("No other model was asked for.");
    }
    for (asked, row) in &asks {
        println!("{}", line(asked, row.as_ref()));
    }
    for line in brings::lines(&brings) {
        println!("{line}");
    }
    if !kept && !asks.is_empty() {
        let up = typed("`starlings up`");
        println!("{up} does not run on this machine: these are placed once it does.");
    }
    Ok(())
}
/// How a model stands: in one word, and why.
fn stands(asked: &Asked, row: Option<&Row>) -> (String, Option<String>) {
    match row {
        _ if asked.stops => ("stopping".into(), None),
        Some(row) => (row.state.clone(), row.why.clone()),
        None if asked.paused.is_some() => ("paused".into(), asked.paused.clone()),
        None => ("asked".into(), None),
    }
}
fn shown(asked: &Asked, row: Option<&Row>) -> serde_json::Value {
    let (state, why) = stands(asked, row);
    let machines: Vec<u32> = asked.at.keys().map(|p| p + 1).collect();
    let bytes: u64 = asked.at.values().fold(0, |a, b| a.saturating_add(*b));
    serde_json::json!({
        "id": asked.want.id, "model": asked.want.model, "level": asked.want.level,
        "files": asked.found.as_ref().map(|f| &f.files),
        "state": state, "why": why, "machines": machines, "bytes": bytes,
    })
}
fn line(asked: &Asked, row: Option<&Row>) -> String {
    let (state, why) = stands(asked, row);
    let mut line = format!(
        "{}  {state:<8}  {}",
        short(&asked.want.id),
        named(&asked.want)
    );
    if !asked.at.is_empty() {
        let machines: Vec<String> = asked.at.keys().map(|p| (p + 1).to_string()).collect();
        let bytes = asked.at.values().fold(0u64, |a, b| a.saturating_add(*b));
        let gib = crate::cluster_plan::gib(bytes);
        line += &format!("  on machines {} ({gib})", machines.join(", "));
    }
    line + &why.map(|w| format!("  {w}")).unwrap_or_default()
}
/// The commands in `words` as they are typed here.
pub(crate) fn typed(words: &str) -> String {
    let program = format!("{} ", crate::app::host().name);
    words.replace("starlings ", &program)
}
/// The first characters of an id, enough to name one of a few models.
pub(crate) fn short(id: &Id) -> String {
    id.to_string()[..8].into()
}
pub(crate) fn ask(state: &Path, command: &Command) -> Said<crate::cluster::Reply> {
    use starlings_security::Error;
    let call = || crate::up::in_turn(state, || starlings_security::admin_call(state, command));
    let mut reply: Result<crate::cluster::Reply, _> = call();
    // (the daemon takes a few calls a second, `up`'s among them: one that it did not hear is made
    // again)
    for _ in 0..TRIES {
        if !matches!(reply, Err(Error::Transport)) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        reply = call();
    }
    let reply = reply.map_err(|e| match e {
        Error::AdminOutcomeUnknown => {
            typed("no answer came: `starlings ps` says whether it was heard")
        }
        e => format!("no cluster runs on this machine ({e}): {HERE}"),
    })?;
    match (reply.ok, &*reply.message) {
        (true, _) => Ok(reply),
        (_, "COORDINATOR_REQUIRED") => Err(HERE.into()),
        _ => Err(reply.message),
    }
}
/// How often a call that was not heard is made again: for longer than the second that the calls
/// before it count for.
const TRIES: usize = 4;
/// Gives the coordinator a word.
pub fn say(state: &Path, word: Word) -> Said<()> {
    let word = Box::new(word);
    ask(state, &Command::Model { word }).map(drop)
}
/// Every model asked for, as one page.
pub fn all(state: &Path) -> Said<Page> {
    let page = |from| -> Said<Page> {
        let reply = ask(state, &Command::Models { from })?;
        serde_json::from_str(&reply.message).map_err(|e| e.to_string())
    };
    let mut all = page(0)?;
    // (one that comes or goes between two pages is seen the next time)
    while all.asks.len() < all.all.min(MOST_ASKS) {
        let next = page(all.asks.len())?;
        if next.asks.is_empty() {
            break;
        }
        all.kept &= next.kept;
        (all.all, all.began) = (next.all, next.began);
        all.asks.extend(next.asks);
    }
    Ok(all)
}
/// What every worker said of itself last.
pub fn reports(state: &Path) -> Said<Vec<starlings_security::Said>> {
    let mut said = Vec::new();
    loop {
        let from = said.len();
        let reply = ask(state, &Command::Reports { from })?;
        let page: crate::cluster::Reports =
            serde_json::from_str(&reply.message).map_err(|e| e.to_string())?;
        let last = page.said.is_empty() || from + page.said.len() >= page.all;
        said.extend(page.said);
        if last {
            return Ok(said);
        }
    }
}
/// The name of the model that `model` is here, and its files: the cluster's own, or one it was
/// asked to run.
pub fn files_of(state: &Path, model: &str) -> Said<(String, Digest)> {
    let page = all(state)?;
    if !page.kept {
        let up = typed("`starlings up`");
        return Err(format!("{up} does not run on this machine"));
    }
    if let Some(first) = page.first.filter(|f| f.name == model) {
        return Ok((first.name, first.files));
    }
    let asks: Vec<Asked> = page.asks.into_iter().map(|(a, _)| a).collect();
    let there = asks.iter().filter(|a| !a.stops).map(|a| a.want.clone());
    let want = one_of(there.collect(), model)?;
    let found = asks.into_iter().find(|a| a.want.id == want.id);
    let files = found.and_then(|a| a.found).map(|f| f.files);
    let files = files.ok_or_else(|| {
        let ps = typed("`starlings ps`");
        format!(
            "{} was not found on this machine yet: {ps} says why",
            want.model
        )
    })?;
    Ok((want.model, files))
}
fn find(state: &Path, model: &str) -> Said<Want> {
    let asks = all(state)?.asks.into_iter().map(|(a, _)| a);
    one_of(asks.filter(|a| !a.stops).map(|a| a.want).collect(), model)
}
/// The one of `asks` that `model` names: by its name, with the level or without, or by the first
/// characters of its id.
fn one_of(asks: Vec<Want>, model: &str) -> Said<Want> {
    let id = model.len() >= 4;
    let mut found: Vec<Want> = (asks.into_iter())
        .filter(|w| {
            w.model == model || named(w) == model || (id && w.id.to_string().starts_with(model))
        })
        .collect();
    match found.len() {
        0 => {
            let lists = typed("`starlings ps` lists them");
            Err(format!("no model {model:?} runs on this cluster: {lists}"))
        }
        1 => Ok(found.remove(0)),
        _ => {
            let ids: Vec<String> = found.iter().map(|w| short(&w.id)).collect();
            Err(format!("{model:?} runs as {}: name one", ids.join(" and ")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u32) -> Id {
        format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap()
    }
    fn want(n: u32) -> Want {
        Want {
            id: id(n),
            model: format!("model {n}"),
            level: None,
            context: 4096,
            sessions: None,
            drafts: 0,
            on: BTreeSet::new(),
        }
    }
    fn say(book: &mut Book, word: Word) -> Result<bool, Refused> {
        // (as the daemon is told it)
        let command = Command::Model {
            word: Box::new(word),
        };
        let told = serde_json::from_str(&serde_json::to_string(&command).unwrap()).unwrap();
        let Command::Model { word } = told else {
            panic!("another command");
        };
        let said = book.say(*word, Instant::now());
        // (whatever it says, a coordinator that starts again reads the same)
        let again = again(book);
        assert_eq!((&again.asks, &again.stopped), (&book.asks, &book.stopped));
        said
    }
    fn again(book: &Book) -> Book {
        let mut again = Book::default();
        again.read(Some(&book.text())).unwrap();
        again
    }
    fn ids(book: &Book) -> Vec<Id> {
        book.asks.iter().map(|a| a.want.id).collect()
    }

    /// The same start twice is one model, an id is one ask, and a stopped one stays stopped: also
    /// where the stop is heard first, and at the coordinator that goes on.
    #[test]
    fn a_word_heard_twice_or_late_does_what_it_did() {
        let mut book = Book::default();
        assert_eq!(say(&mut book, Word::Start { want: want(1) }), Ok(true));
        assert_eq!(say(&mut book, Word::Start { want: want(1) }), Ok(false));
        let other = Want {
            context: 8192,
            ..want(1)
        };
        assert_eq!(
            say(&mut book, Word::Start { want: other }),
            Err(Refused::Differs)
        );
        assert_eq!(say(&mut book, Word::Stop { id: id(2) }), Ok(true));
        assert_eq!(
            say(&mut book, Word::Start { want: want(2) }),
            Err(Refused::Stopped)
        );
        assert_eq!(say(&mut book, Word::Stop { id: id(1) }), Ok(true));
        assert_eq!(say(&mut book, Word::Stop { id: id(1) }), Ok(false));
        // It is there until its stages have ended, and takes no word any more.
        assert!(book.asks[0].stops);
        assert_eq!(
            say(&mut book, Word::Resume { id: id(1) }),
            Err(Refused::Unknown)
        );
        assert_eq!(say(&mut book, Word::Gone { id: id(1) }), Ok(true));
        assert_eq!(say(&mut book, Word::Gone { id: id(1) }), Ok(false));
        let mut book = again(&book);
        for n in [1, 2] {
            let late = say(&mut book, Word::Start { want: want(n) });
            assert_eq!(late, Err(Refused::Stopped));
        }
        assert_eq!(ids(&book), []);
        // One that was not stopped is not gone by `up`'s word alone.
        say(&mut book, Word::Start { want: want(3) }).unwrap();
        assert_eq!(say(&mut book, Word::Gone { id: id(3) }), Ok(false));
        assert_eq!(ids(&book), [id(3)]);
    }

    /// `up` writes a pause that it saw before its operator said `resume`: the later word holds.
    #[test]
    fn a_pause_from_before_a_resume_is_over() {
        let mut book = Book::default();
        say(&mut book, Word::Start { want: want(1) }).unwrap();
        let files = starlings_protocol::byte_digest(b"files");
        let kept = |found, why: Option<&str>, resumed| Word::Kept {
            id: id(1),
            found,
            at: vec![(0, 5), (1, 6)],
            paused: why.map(str::to_owned),
            resumed,
        };
        let found = Some(Found { files, bytes: 11 });
        assert_eq!(say(&mut book, kept(found.clone(), None, 0)), Ok(true));
        assert_eq!(say(&mut book, kept(found.clone(), None, 0)), Ok(false));
        let long = format!("machine 2: \n{}", "é".repeat(400));
        say(&mut book, kept(None, Some(&long), 0)).unwrap();
        let why = book.asks[0].paused.clone().unwrap();
        // (one line of it: a space stands where the line ended)
        assert!(why.starts_with("machine 2:  é") && why.len() <= MOST_WHY);
        assert_eq!(book.asks[0].found, found, "what was found is kept");
        assert_eq!(say(&mut book, Word::Resume { id: id(1) }), Ok(true));
        say(&mut book, kept(None, Some(&long), 0)).unwrap();
        assert_eq!(book.asks[0].paused, None);
        say(&mut book, kept(None, Some("again"), 1)).unwrap();
        assert_eq!(book.asks[0].paused.as_deref(), Some("again"));
        let nobody = Word::Kept {
            id: id(2),
            found: None,
            at: Vec::new(),
            paused: None,
            resumed: 0,
        };
        assert_eq!(say(&mut book, nobody), Err(Refused::Unknown));
    }

    /// The asks and the ids are few, each is short, and one answer of the daemon holds a page
    /// whatever they say.
    #[test]
    fn a_book_is_bounded_and_read_in_pages() {
        let mut book = Book::default();
        for bad in [
            Want {
                model: String::new(),
                ..want(1)
            },
            Want {
                model: "m\u{1b}[2J".into(),
                ..want(1)
            },
            Want {
                model: "m".repeat(400),
                ..want(1)
            },
            Want {
                level: Some("a b".into()),
                ..want(1)
            },
            Want {
                context: 0,
                ..want(1)
            },
            Want {
                sessions: Some(0),
                ..want(1)
            },
            Want {
                on: (0..100).collect(),
                ..want(1)
            },
        ] {
            assert_eq!(
                say(&mut book, Word::Start { want: bad }),
                Err(Refused::Invalid)
            );
        }
        for n in 0..MOST_ASKS as u32 {
            let want = Want {
                model: format!("\\\"{n}").repeat(40),
                on: (0..64).collect(),
                ..want(n)
            };
            say(&mut book, Word::Start { want }).unwrap();
            let kept = Word::Kept {
                id: id(n),
                found: None,
                at: (0..16).map(|p| (p, u64::MAX)).collect(),
                paused: Some("\"".repeat(1000)),
                resumed: 0,
            };
            say(&mut book, kept).unwrap();
        }
        assert_eq!(
            say(&mut book, Word::Start { want: want(99) }),
            Err(Refused::Full)
        );
        let now = Instant::now();
        assert!(!book.page(0, now).kept, "nobody said how they stand");
        let rows = (0..200u32)
            .map(|n| Row {
                id: id(n),
                state: "waiting".into(),
                why: Some("\"".repeat(1000)),
                machines: (0..64).collect(),
            })
            .collect();
        book.say(Word::Stand { rows, first: None }, now).unwrap();
        let (mut seen, mut pages) = (0, 0);
        while seen < MOST_ASKS {
            let page = book.page(seen, now);
            assert!(page.kept && page.all == MOST_ASKS && !page.asks.is_empty());
            assert!(page.asks.iter().all(|(_, row)| row.is_some()));
            assert!(serde_json::to_vec(&page).unwrap().len() < 14 << 10);
            (seen, pages) = (seen + page.asks.len(), pages + 1);
        }
        assert!((2..=4).contains(&pages), "{pages}");
        assert!(book.page(MOST_ASKS, now).asks.is_empty());
        assert!(!book.page(0, now + SILENT).kept, "`up` has ended");
        // (what was said of them is not lost where the words are read again)
        let text = book.text();
        book.read(Some(&text)).unwrap();
        assert!(book.page(0, now).kept);
        for n in 1000..1400 {
            say(&mut book, Word::Stop { id: id(n) }).unwrap();
        }
        assert_eq!(book.stopped.len(), MOST_STOPPED);
        assert!(book.text().len() < 40 << 10);
    }

    /// A model is named by its name, its level where there are two, or a piece of its id.
    #[test]
    fn a_model_is_named_as_people_name_it() {
        let level = |n: u32, level: &str| Want {
            id: format!("{n:08}-0000-4000-8000-000000000000")
                .parse()
                .unwrap(),
            model: "glyd/a".into(),
            level: Some(level.into()),
            ..want(n)
        };
        let asks = vec![level(1, "linnet"), level(2, "kestrel"), want(3)];
        let one = |name: &str| one_of(asks.clone(), name).map(|w| w.id);
        assert_eq!(one("glyd/a:kestrel"), Ok(asks[1].id));
        assert_eq!(one("model 3"), Ok(id(3)));
        assert_eq!(one("00000001"), Ok(asks[0].id));
        let both = one("glyd/a").unwrap_err();
        assert!(both.contains("00000001 and 00000002"), "{both}");
        for none in ["000", "", "glyd", "glyd/a:penguin"] {
            assert!(one(none).is_err(), "{none:?}");
        }
        let mut asked = Asked {
            want: asks[0].clone(),
            found: None,
            at: [(0, 3 << 30), (2, 1 << 30)].into(),
            paused: None,
            resumed: 0,
            stops: false,
        };
        assert_eq!(
            line(&asked, None),
            "00000001  asked     glyd/a:linnet  on machines 1, 3 (4.0 GiB)"
        );
        let row = Row {
            id: asked.want.id,
            state: "waiting".into(),
            why: Some("machine 2 was lost".into()),
            machines: BTreeSet::new(),
        };
        asked.at.clear();
        assert_eq!(
            line(&asked, Some(&row)),
            "00000001  waiting   glyd/a:linnet  machine 2 was lost"
        );
        asked.stops = true;
        assert_eq!(stands(&asked, Some(&row)), ("stopping".into(), None));
    }
}
