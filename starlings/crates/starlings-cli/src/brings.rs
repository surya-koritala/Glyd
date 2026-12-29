//! What a cluster's operator asked to be downloaded to its machines, or deleted there (#200), as
//! its coordinator keeps it, and the commands `fetch`, `cancel` and `delete`.
//!
//! Nothing is downloaded without one of these words: a model that a machine does not have is run on
//! others, or waits. The program that coordinates (`up`) gives each machine its part
//! (`fetches::Task`) and writes here how it stands; once every machine is through, the ask is over.
use crate::asks::{Word, typed};
use crate::cluster::{Command, Result as Said};
use crate::fetches::{MOST_TASKS, State, What};
use serde::{Deserialize, Serialize};
use starlings_protocol::RequestId as Id;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::path::Path;
use std::time::{Duration, Instant};

/// The asks at once: a machine has a task of each at most.
pub const MOST_BRINGS: usize = MOST_TASKS;
/// Those that are over are said for this long, so many of them.
const SAID_FOR: Duration = Duration::from_secs(3600);
const MOST_OVER: usize = 8;
/// The machines of a cluster at most, as `keeper::Want::valid` has them.
const MOST_MACHINES: usize = 64;

/// One model that machines are to have, or to have no more. The one who asks draws the id.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Bring {
    pub id: Id,
    pub what: What,
    /// Its name on the Hub.
    pub model: String,
    /// These machines, by their places. Empty: every one.
    pub on: BTreeSet<u32>,
}
impl Bring {
    pub fn valid(&self) -> bool {
        crate::up::hub_name_ok(&self.model) && self.on.len() <= MOST_MACHINES
    }
}
/// One machine's part of it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub place: u32,
    pub stands: State,
    /// The bytes of the model that are there, of so many.
    pub held: u64,
    pub of: u64,
}
/// An ask and how it stands: one answer of the daemon.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct Page {
    pub bring: Option<Bring>,
    pub parts: Vec<Part>,
    pub over: bool,
    /// How many there are, with those that are over.
    pub all: usize,
}

/// The coordinator's list. What `asks` holds is written down; the rest is said anew.
#[derive(Serialize, Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct Book {
    pub asks: Vec<Bring>,
    #[serde(skip)]
    parts: BTreeMap<Id, Vec<Part>>,
    #[serde(skip)]
    over: VecDeque<(Instant, Bring)>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Differs,
    /// The model is being brought or deleted, elsewhere or the other way round.
    There,
    Full,
    Invalid,
}
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Differs => "this id was used for another model",
            Self::There => "this model is being downloaded or deleted already: cancel that first",
            Self::Full => "the cluster brings or deletes 4 models already: wait, or cancel one",
            Self::Invalid => "a model of the Hub is named ORG/NAME",
        })
    }
}
impl Book {
    /// What was written down last, in place of what is here; how it stands is kept.
    pub fn keep(&mut self, saved: Vec<Bring>) {
        self.asks = saved;
        let there = |id: &Id| {
            self.asks
                .iter()
                .chain(self.over.iter().map(|o| &o.1))
                .any(|b| b.id == *id)
        };
        self.parts.retain(|id, _| there(id));
    }
    /// Whether anything is to be written down for it. One model is asked for once at a time: what is
    /// to be deleted is not brought, and the other way round.
    pub fn ask(&mut self, bring: Bring) -> Result<bool, Refused> {
        if !bring.valid() {
            return Err(Refused::Invalid);
        }
        if let Some(there) = self.asks.iter().find(|b| b.id == bring.id) {
            return match *there == bring {
                true => Ok(false),
                false => Err(Refused::Differs),
            };
        }
        if let Some(there) = self.asks.iter().find(|b| b.model == bring.model) {
            return match (there.what, &there.on) == (bring.what, &bring.on) {
                true => Ok(false),
                false => Err(Refused::There),
            };
        }
        if self.asks.len() >= MOST_BRINGS {
            return Err(Refused::Full);
        }
        self.asks.push(bring);
        Ok(true)
    }
    /// Every machine is through with it, or its operator does not want it any more.
    pub fn over(&mut self, id: Id, now: Instant) -> bool {
        let Some(at) = self.asks.iter().position(|b| b.id == id) else {
            return false;
        };
        self.over.push_back((now, self.asks.remove(at)));
        while self.over.len() > MOST_OVER {
            self.over.pop_front();
        }
        true
    }
    pub fn stand(&mut self, id: Id, mut parts: Vec<Part>) {
        if self.asks.iter().any(|b| b.id == id) {
            parts.truncate(MOST_MACHINES);
            let line = |part: Part| Part {
                stands: part.stands.in_a_line(),
                ..part
            };
            self.parts.insert(id, parts.into_iter().map(line).collect());
        }
    }
    pub fn page(&self, from: usize, now: Instant) -> Page {
        let over = (self.over.iter())
            .filter(|(at, _)| now.saturating_duration_since(*at) < SAID_FOR)
            .map(|(_, b)| (b, true));
        let all: Vec<_> = (self.asks.iter().map(|b| (b, false))).chain(over).collect();
        let one = all.get(from);
        Page {
            bring: one.map(|(b, _)| (*b).clone()),
            parts: one
                .and_then(|(b, _)| self.parts.get(&b.id))
                .cloned()
                .unwrap_or_default(),
            over: one.is_some_and(|(_, over)| *over),
            all: all.len(),
        }
    }
}
/// Every ask, and those that were over lately.
pub fn all(state: &Path) -> Said<Vec<Page>> {
    let mut pages = Vec::new();
    loop {
        let from = pages.len();
        let reply = crate::asks::ask(state, &Command::Brings { from })?;
        let page: Page = serde_json::from_str(&reply.message).map_err(|e| e.to_string())?;
        if page.bring.is_none() {
            return Ok(pages);
        }
        pages.push(page);
        if pages.len() >= MOST_BRINGS + MOST_OVER {
            return Ok(pages);
        }
    }
}

const USAGE: &str = "use fetch MODEL [--on 2,3], cancel MODEL, or delete MODEL [--on 2,3] [--yes]; \
                     MODEL is a name on the Hub, ORG/NAME";

/// `fetch`, `cancel` or `delete` with its `args`: None where it is none of them.
pub fn command(state: &Path, args: &[OsString]) -> Option<Said<()>> {
    let (command, rest) = args.split_first()?;
    let command = command
        .to_str()
        .filter(|c| ["fetch", "cancel", "delete"].contains(c))?;
    let words: Option<Vec<&str>> = rest.iter().map(|a| a.to_str()).collect();
    let Some((model, flags)) = words.as_ref().and_then(|w| w.split_first()) else {
        return Some(Err(USAGE.into()));
    };
    Some(match (command, flags) {
        ("cancel", []) => cancel(state, model),
        ("fetch", flags) => fetch(state, model, flags),
        ("delete", flags) => delete(state, model, flags),
        _ => Err(USAGE.into()),
    })
}
/// The machines that `--on` names. (People count them from one, as `ps` and `up` name them.)
fn places(value: &str) -> Said<BTreeSet<u32>> {
    let place = |p: &str| {
        p.parse::<u32>()
            .ok()
            .and_then(|p| p.checked_sub(1))
            .ok_or(USAGE)
    };
    Ok(value.split(',').map(place).collect::<Result<_, _>>()?)
}
fn on_words(on: &BTreeSet<u32>) -> String {
    let machines: Vec<String> = on.iter().map(|p| (p + 1).to_string()).collect();
    match &machines[..] {
        [] => "every machine".into(),
        [one] => format!("machine {one}"),
        some => format!("machines {}", some.join(", ")),
    }
}
fn bring(what: What, model: &str, on: BTreeSet<u32>) -> Said<Bring> {
    let bring = Bring {
        id: crate::asks::new_id(),
        what,
        model: model.to_owned(),
        on,
    };
    match bring.valid() {
        true => Ok(bring),
        false => Err(USAGE.into()),
    }
}
fn fetch(state: &Path, model: &str, flags: &[&str]) -> Said<()> {
    let on = match flags {
        [] => BTreeSet::new(),
        ["--on", value] => places(value)?,
        _ => return Err(USAGE.into()),
    };
    start(state, model, on)
}
/// Asks for the download of `model` to the machines `on`, each from the Hub by its own engine.
pub fn start(state: &Path, model: &str, on: BTreeSet<u32>) -> Said<()> {
    // (the others bring what the first one has)
    let first = match on.is_empty() {
        true => "",
        false => " and to this one, which the others follow",
    };
    let words = on_words(&on) + first;
    let bring = bring(What::Fetch, model, on)?;
    crate::asks::say(state, Word::Bring { bring })?;
    let ps = typed("`starlings ps` says how far it is, `starlings cancel MODEL` ends it");
    println!(
        "DOWNLOADING: {model} to {words}, each from the Hub with its own account there; {ps}."
    );
    Ok(())
}
fn cancel(state: &Path, model: &str) -> Said<()> {
    let there = all(state)?
        .into_iter()
        .filter(|p| !p.over)
        .filter_map(|p| p.bring);
    let Some(bring) = there.into_iter().find(|b| b.model == model) else {
        return Err(format!("{model} is not being downloaded or deleted"));
    };
    crate::asks::say(state, Word::BringOver { id: bring.id })?;
    println!("CANCELLED: {model}. What came of it stays, and a later fetch goes on from there.");
    Ok(())
}
fn delete(state: &Path, model: &str, flags: &[&str]) -> Said<()> {
    let (mut on, mut yes) = (BTreeSet::new(), false);
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        match *flag {
            "--yes" => yes = true,
            "--on" => on = places(flags.next().ok_or(USAGE)?)?,
            _ => return Err(USAGE.into()),
        }
    }
    let bring = bring(What::Delete, model, on)?;
    let models = crate::asks::all(state)?;
    let runs = models.first.iter().any(|f| f.name == model)
        || models.asks.iter().any(|(a, _)| a.want.model == model);
    if runs {
        let stop = typed("`starlings stop MODEL` first");
        return Err(format!("the cluster runs {model}, or was asked to: {stop}"));
    }
    let words = on_words(&bring.on);
    let question = format!(
        "Delete {model} from the Hub's cache of {words}, where the cluster downloaded it? Every \
         program there loses it, not this cluster alone."
    );
    crate::up::confirm(&question, yes).map_err(|_| "nothing was deleted")?;
    crate::asks::say(state, Word::Bring { bring })?;
    let ps = typed("`starlings ps` says what came of it");
    println!("DELETING: {model} on {words}; {ps}.");
    Ok(())
}
/// What `ps` says of them, a line for each machine that is not through.
pub fn lines(pages: &[Page]) -> Vec<String> {
    let mut lines = Vec::new();
    for page in pages {
        let Some(bring) = &page.bring else { continue };
        let what = match bring.what {
            What::Fetch => "download",
            What::Delete => "delete",
        };
        let id = crate::asks::short(&bring.id);
        let through = |p: &&Part| matches!(p.stands, State::Done | State::ReadOnly);
        let done = page.parts.iter().filter(through).count();
        let on = on_words(&bring.on);
        let head = format!("{id}  {what:<8}  {}  {on}", bring.model);
        lines.push(match page.parts.len() {
            0 => head,
            all => format!("{head}: {done} of {all} done"),
        });
        for part in page.parts.iter().filter(|p| p.stands != State::Done) {
            lines.push(format!(
                "{:<10}machine {}: {}",
                "",
                part.place + 1,
                stands(part)
            ));
        }
    }
    lines
}
fn stands(part: &Part) -> String {
    let gib = crate::cluster_plan::gib;
    match &part.stands {
        State::Waiting => "waiting".into(),
        State::Running if part.of > 0 => {
            format!("{} of {}", gib(part.held.min(part.of)), gib(part.of))
        }
        State::Running => "running".into(),
        State::Paused { why } => format!("paused: {why}"),
        State::Done => "done".into(),
        State::Failed { why } => format!("failed: {why}"),
        State::ReadOnly => "it is in a folder that can only be read, and stays as it is".into(),
    }
}
pub fn json(pages: &[Page]) -> serde_json::Value {
    let one = |page: &Page| {
        let bring = page.bring.as_ref()?;
        let part = |p: &Part| {
            let (state, why) = match &p.stands {
                State::Waiting => ("waiting", None),
                State::Running => ("running", None),
                State::Paused { why } => ("paused", Some(why)),
                State::Done => ("done", None),
                State::Failed { why } => ("failed", Some(why)),
                State::ReadOnly => ("read_only", None),
            };
            serde_json::json!({
                "machine": p.place + 1, "state": state, "why": why, "held": p.held, "bytes": p.of,
            })
        };
        let parts: Vec<_> = page.parts.iter().map(part).collect();
        Some(serde_json::json!({
            "id": bring.id, "what": bring.what, "model": bring.model, "over": page.over,
            "machines": parts,
        }))
    };
    pages.iter().filter_map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bring(n: u32, what: What, on: &[u32]) -> Bring {
        Bring {
            id: format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap(),
            what,
            model: format!("org/model{n}"),
            on: on.iter().copied().collect(),
        }
    }

    /// One model is asked for once at a time, four of them in all; what is over is said for a while
    /// and is asked of no machine any more, also after the coordinator started again.
    #[test]
    fn a_model_is_asked_for_once_and_is_over_once() {
        let now = Instant::now();
        let mut book = Book::default();
        let one = bring(1, What::Fetch, &[]);
        assert_eq!(book.ask(one.clone()), Ok(true));
        assert_eq!(book.ask(one.clone()), Ok(false), "the same word again");
        let again = Bring {
            id: bring(9, What::Fetch, &[]).id,
            ..one.clone()
        };
        assert_eq!(book.ask(again.clone()), Ok(false), "the same by another id");
        for other in [
            Bring {
                what: What::Delete,
                ..again.clone()
            },
            Bring {
                on: [1].into(),
                ..again
            },
        ] {
            assert_eq!(book.ask(other), Err(Refused::There));
        }
        let differs = Bring {
            id: one.id,
            ..bring(2, What::Fetch, &[])
        };
        assert_eq!(book.ask(differs), Err(Refused::Differs));
        for n in 2..=MOST_BRINGS as u32 {
            assert_eq!(book.ask(bring(n, What::Fetch, &[0, 1])), Ok(true));
        }
        assert_eq!(book.ask(bring(8, What::Fetch, &[])), Err(Refused::Full));
        for model in [
            "",
            "model",
            "../x",
            "org/..",
            "org/a/b",
            "/etc/passwd",
            "a b/c",
            "org/a--b",
        ] {
            let bad = Bring {
                model: model.into(),
                ..bring(8, What::Delete, &[])
            };
            assert_eq!(book.ask(bad), Err(Refused::Invalid), "{model:?}");
        }

        let part = Part {
            place: 1,
            stands: State::Done,
            held: 7,
            of: 7,
        };
        book.stand(one.id, vec![part.clone()]);
        assert!(book.over(one.id, now));
        assert!(!book.over(one.id, now), "once");
        let page = book.page(MOST_BRINGS - 1, now);
        assert_eq!((page.bring, page.parts), (Some(one.clone()), vec![part]));
        assert!(page.over);
        assert!(book.page(MOST_BRINGS, now).bring.is_none());
        let page = book.page(MOST_BRINGS - 1, now + SAID_FOR);
        assert!(page.bring.is_none(), "it was said for long enough");

        // what is written down, read by the coordinator that started again and by the one that did not
        let saved: Book = serde_json::from_str(&serde_json::to_string(&book).unwrap()).unwrap();
        assert_eq!(saved.asks, book.asks);
        assert!(saved.asks.iter().all(|b| b.id != one.id));
        book.keep(saved.asks);
        assert!(book.page(MOST_BRINGS - 1, now).over, "still said");
        assert_eq!(book.ask(one), Ok(true), "asked for anew");
    }

    /// The daemon writes no reason down as it came: what `ps` prints is one short line, whoever
    /// said it.
    #[test]
    fn a_reason_is_one_line_without_a_terminal_s_words() {
        let (now, one) = (Instant::now(), bring(1, What::Fetch, &[]));
        let mut book = crate::asks::Book::default();
        book.say(Word::Bring { bring: one.clone() }, now).unwrap();
        let why = format!(
            "\x1b]0;x\x07\u{9b}2Jno\r\nREADY\x7f\u{202e}{}",
            "é".repeat(400)
        );
        let part = |(place, stands)| Part {
            place,
            stands,
            held: 0,
            of: 0,
        };
        let parts = [
            (0, State::Failed { why: why.clone() }),
            (1, State::Paused { why }),
        ];
        let parts = parts.map(part).to_vec();
        book.say(Word::BringStands { id: one.id, parts }, now)
            .unwrap();
        let page = book.brings.page(0, now);
        for part in &page.parts {
            let why = part.stands.why();
            assert!(!why.contains(crate::cluster_plan::is_obeyed), "{why:?}");
            assert!(why.contains("READY") && why.len() <= crate::fetches::MOST_WHY);
        }
        assert_eq!(page.parts.len(), 2);
        for line in lines(&[page]) {
            assert!(!line.contains(crate::cluster_plan::is_obeyed), "{line:?}");
        }
    }

    /// The longest answer fits what a daemon's answer holds.
    #[test]
    fn how_every_machine_stands_fits_one_answer() {
        let mut book = Book::default();
        let one = bring(1, What::Fetch, &(0..64).collect::<Vec<_>>());
        book.ask(one.clone()).unwrap();
        let part = |place| Part {
            place,
            stands: State::Failed {
                why: "w".repeat(crate::fetches::MOST_WHY),
            },
            held: u64::MAX,
            of: u64::MAX,
        };
        book.stand(one.id, (0..80).map(part).collect());
        let page = book.page(0, Instant::now());
        assert_eq!(page.parts.len(), MOST_MACHINES);
        let text = serde_json::to_string(&page).unwrap();
        // (its quotes are written with a stroke each in the answer that carries it)
        let carried = serde_json::to_string(&text).unwrap().len();
        assert!(carried < 15 << 10, "{carried}");
    }
}
