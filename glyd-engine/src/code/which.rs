//! The model of `glyd code` and of `glyd run` where the person names none: the one of the last time; else one of those on this computer, by what `glyd fit` says of
//! each; and where none of them will do, the largest recent one of the catalog's that runs well here and comes within an hour, with a small one beside it where that
//! takes a while. Its download begins only when the person says yes. One rule and one set of words for both commands: what they need of a model is in `Whose`.

use super::{answered, calls_tools, calls_tools_in, given_by, plan_for, says_yes, takes, unless_stopped, Model, Stop, TIGHT};
use crate::hub::look::Day;
use crate::models::{Entry, Manifest};
use crate::plan::AGENT_PACE;
use crate::ui::Moving;
use serde_json::Value;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Whose model it is: an agent's, which calls tools and needs room for its history (`glyd code`), or a chat's, which needs neither (`glyd run`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Whose {
    Agent,
    Chat,
}

impl Whose {
    /// The command, as the person types it.
    pub(super) fn command(self) -> &'static str {
        match self {
            Whose::Agent => "glyd code",
            Whose::Chat => "glyd run",
        }
    }

    /// The tokens of context that it works well with.
    pub(super) fn least(self) -> usize {
        match self {
            Whose::Agent => TIGHT,
            Whose::Chat => crate::choose::MIN_CONTEXT,
        }
    }

    /// Those its model answers at once: a chat of its own has one, as `glyd run` has.
    pub(super) fn users(self) -> &'static str {
        match self {
            Whose::Agent => super::USERS,
            Whose::Chat => "1",
        }
    }

    /// Whether the model whose small files are in `dir` can do its work.
    fn can(self, dir: &Path) -> bool {
        match self {
            Whose::Agent => calls_tools_in(dir),
            // (an embedding model may have a chat template too, and writes no text)
            Whose::Chat => matches!(crate::chat::Chat::load(dir), Ok(Some(_))) && !dir.join("modules.json").exists(),
        }
    }

    /// A model that `can`, in words.
    fn kind(self) -> &'static str {
        match self {
            Whose::Agent => "model that calls tools",
            Whose::Chat => "model to chat with",
        }
    }

    /// Where the model of the last time is kept, among this account's own files.
    fn last_in(self) -> PathBuf {
        crate::service::state_dir().join(match self {
            Whose::Agent => "code.model",
            Whose::Chat => "run.model",
        })
    }

    /// The model that was worked on last. None: there was none yet.
    pub(crate) fn last(self) -> Option<String> {
        std::fs::read_to_string(self.last_in()).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
    }

    /// `model` is the one that the next command with no name opens on.
    pub(crate) fn remember(self, model: &str) {
        let _ = std::fs::write(self.last_in(), model);
    }

    /// The models of this computer that can do its work, by the names a service lists them under.
    pub(super) fn here(self, cache: &Path) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for l in crate::models::scan(cache, &Manifest::load()) {
            let id = crate::service::local_id(&l);
            if l.part.is_none() && !out.contains(&id) && files_of(cache, &l.repo).is_some_and(|dir| self.can(&dir)) {
                out.push(id);
            }
        }
        out
    }

    /// The models of other programs on this computer that can do its work.
    fn of_others(self) -> Vec<Theirs> {
        let all = crate::others::with_them(Vec::new());
        let can = |l: &crate::models::Local| {
            let by = l.kept_by.as_ref().filter(|by| crate::others::chat_of(&by.word).is_some_and(|c| self == Whose::Chat || calls_tools(&c)));
            Ok(by.map(|by| Theirs { name: l.repo.clone(), by: by.clone(), bytes: l.bytes }))
        };
        a_few_at_once(&all, &can).unwrap_or_default()
    }

    /// The names of `here`, and of the models that other programs keep.
    pub(super) fn all_here(self, cache: &Path) -> Vec<String> {
        let mut out = self.here(cache);
        let theirs: Vec<String> = self.of_others().into_iter().map(|t| t.name).filter(|n| !out.contains(n)).collect();
        out.extend(theirs);
        out
    }
}

/// A model that another program keeps here.
struct Theirs {
    /// What a service has it by.
    name: String,
    by: crate::models::KeptBy,
    bytes: u64,
}

impl Theirs {
    /// It at the level of its plan `f`, which was made by the word for it: for `glyd run` that word, which another folder finds too; for a service its name there.
    fn model(&self, whose: Whose, f: &Fits) -> Model {
        let word = match whose {
            Whose::Agent => &self.name,
            Whose::Chat => &self.by.word,
        };
        Model::of_kept(&format!("{word}{}", f.name.strip_prefix(&self.by.word).unwrap_or("")))
    }
}

/// What a model is looked for with.
#[derive(Clone)]
pub(super) struct Wanted {
    pub(super) whose: Whose,
    /// The context that the person names.
    pub(super) context: Option<usize>,
    /// The person's flags: a plan reads those of them that it knows, as the load does (`--device cpu`).
    pub(super) flags: Vec<(String, Option<String>)>,
}

/// The folder of the downloaded `repo`'s files.
pub(super) fn files_of(cache: &Path, repo: &str) -> Option<PathBuf> {
    let dir = cache.join(format!("models--{}", repo.replace('/', "--")));
    let commit = std::fs::read_to_string(dir.join("refs").join("main")).ok()?;
    Some(dir.join("snapshots").join(commit.trim()))
}

/// The model of the last time, where it is here still: a folder or a file by its whole path; else a name, one of `here` or one that `other` finds.
fn last(said: Option<String>, here: &[String], other: &dyn Fn(&str) -> bool) -> Option<Model> {
    let m = Model::of_kept(said?.trim());
    let there = match &m {
        Model::At(p) => super::named::is_there(p),
        Model::Name(n) => !n.is_empty() && (here.contains(n) || other(n)),
    };
    there.then_some(m)
}

/// What `glyd fit` says of a model that loads here.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Fits {
    /// Its name with the level that loads.
    pub(super) name: String,
    /// Whose it would be.
    whose: Whose,
    parameters: f64,
    context: usize,
    place: Place,
    /// Tokens a second, where the planner has a figure for it.
    pace: Option<f64>,
    /// Whether the plan says that this computer is slow with it, where there is no such figure (a Mac's).
    slow: bool,
    /// The bytes that Windows' page file has to grow by for it (`room::Programs`): of the disk, beside its download.
    pub(super) grows: u64,
}

/// Whether `glyd fit` says that Windows has too little memory for programs for the load, which is refused then (src/room.rs).
fn short_of_programs(v: &Value) -> bool {
    v["windows_memory"]["missing_bytes"].as_u64().is_some_and(|n| n > 0)
}

/// Where a model's weights are.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    /// Every one on the graphics card, or in the memory that a Mac's shares with it.
    Card,
    /// Part of its experts in the computer's memory, all else on the card.
    Experts,
    /// Whole layers in the computer's memory, or all of them.
    Memory,
    /// In the computer's memory, and its processor alone computes.
    Processor,
}

impl Fits {
    /// `v`: `glyd fit NAME --json`. None: it does not load, or only with a yes to more than was asked for.
    pub(super) fn of(whose: Whose, name: &str, v: &Value) -> Option<Fits> {
        let level = v["level"].as_str()?;
        let ladder = &v["degrade"];
        // (a lower level is no step where it is asked for by its name, which is what the name given here does)
        let steps = || ladder["steps"].as_array().into_iter().flatten();
        let step = |kind: &str| steps().any(|s| s["kind"] == kind);
        if ladder["loads"] == false || steps().any(|s| s["kind"].as_str().is_some_and(|k| k.ends_with("_in_ram")) && !takes(v, s)) {
            return None;
        }
        if short_of_programs(v) {
            return None;
        }
        let kind = v["placement"]["kind"].as_str().unwrap_or("");
        // (a table that a token reads a few rows of is no part of what is computed with, wherever it lies)
        let tables = v["tables_bytes"].as_u64().unwrap_or(0);
        let (all, on) = (v["weights_bytes"].as_u64(), v["weights_on_gpu_bytes"].as_u64().map(|n| n + tables));
        let place = match () {
            _ if step("experts_in_ram") && !step("dense_in_ram") => Place::Experts,
            _ if kind == "cpu" => Place::Processor,
            _ if matches!(kind, "gpu" | "split" | "metal") || on.is_some() && on >= all => Place::Card,
            _ => Place::Memory,
        };
        Some(Fits {
            name: at_level(name, level),
            whose,
            parameters: v["parameters"].as_f64().unwrap_or(0.0),
            context: v["context"].as_u64()? as usize,
            place,
            pace: v["tokens_per_second"].as_f64(),
            slow: v["placement"]["slow"] == true,
            grows: v["windows_memory"]["grows_bytes"].as_u64().unwrap_or(0),
        })
    }

    /// How well it does its work: 3 at an agent's pace (`AGENT_PACE`) with the context it needs, wherever its weights are; then what a person can work with, 2 whole on
    /// the graphics card and 1 elsewhere; 0 below that.
    pub(super) fn grade(&self) -> u8 {
        // (a model whole on the card that the planner has no figure for is quick enough, unless the plan says otherwise)
        let from = |least: f64| self.pace.map_or(self.place == Place::Card && !self.slow, |p| p >= least);
        let usable = from(crate::choose::MIN_TOK_S) && self.context >= crate::choose::MIN_CONTEXT;
        match () {
            _ if from(AGENT_PACE) && self.context >= self.whose.least() => WELL,
            _ if usable && self.place == Place::Card => 2,
            _ if usable => 1,
            _ => 0,
        }
    }

    /// The level it loads at.
    pub(super) fn level(&self) -> String {
        crate::levels::split_tag(&self.name).1.unwrap_or_else(|| "penguin".into())
    }

    pub(super) fn where_it_runs(&self) -> String {
        let pace = self.pace.map_or(String::new(), |p| format!(", about {p:.0} tokens a second expected"));
        let place = match self.place {
            Place::Card if self.slow => "on the graphics card, but slowly because of its size".to_string(),
            Place::Card => "on the graphics card".to_string(),
            Place::Experts => format!("on the graphics card, with part of it in system memory{pace}"),
            Place::Memory => format!("partly or fully in system memory, which is slower{pace}"),
            Place::Processor => format!("on this computer's processor, which is slow{pace}"),
        };
        format!("{place}, with a chat length of {} tokens", crate::term::grouped(self.context))
    }
}

/// The best of the grades.
const WELL: u8 = 3;

/// What `glyd fit` says of a name with a context, or with none named.
type Plans<'a> = &'a mut dyn FnMut(&str, Option<usize>) -> Result<Option<Value>, Stop>;

/// The levels under `level`, the highest first; hummingbird is taken only where it is asked for by its name.
fn under(level: &str) -> impl Iterator<Item = &'static str> + '_ {
    crate::levels::LEVELS.iter().map(|l| l.name).skip_while(move |l| *l != level).skip(1).filter(|l| *l != "hummingbird")
}

/// `name` as `whose` it is has it on this computer, by `plan`. Where the person names no context, the one that is needed is asked for first, at the highest level that
/// keeps an agent's pace with it: with none named a plan keeps a higher level and is content with a context too short for an agent.
fn planned_for(whose: Whose, name: &str, context: Option<usize>, plan: Plans) -> Result<Option<Fits>, Stop> {
    let well = |name: &str, v: &Value| Fits::of(whose, name, v).filter(|f| f.grade() == WELL);
    let least = Some(whose.least());
    if context.is_none() {
        if let Some(v) = plan(name, least)? {
            if let Some(f) = well(name, &v) {
                return Ok(Some(f));
            }
            // (a lower level has more of its experts on the card, and of a slow one less is read for a token. One that the name gives is the person's, and a plan of
            // whole layers in the computer's memory is made only where no level is whole on the card. And a lower level takes less of Windows' memory for programs)
            let steps = v["degrade"]["steps"].as_array().is_some_and(|l| l.iter().any(|s| s["kind"] == "experts_in_ram"));
            let slow = v["placement"]["slow"] == true;
            let level = v["level"].as_str().filter(|_| (steps || slow || short_of_programs(&v)) && crate::levels::split_tag(name).1.is_none()).unwrap_or("");
            let mut lowest = None;
            for l in under(level) {
                let name = format!("{name}:{l}");
                let Some(v) = plan(&name, least)? else { continue };
                if let Some(f) = well(&name, &v) {
                    return Ok(Some(f));
                }
                lowest = Fits::of(whose, &name, &v).filter(|f| f.slow).or(lowest);
            }
            // (slow at every level: the least slow)
            if lowest.is_some() {
                return Ok(lowest);
            }
        }
    }
    Ok(plan(name, context)?.and_then(|v| Fits::of(whose, name, &v)))
}

/// `name` with `level`, which a name at the lossless level goes without.
fn at_level(name: &str, level: &str) -> String {
    match crate::levels::split_tag(name).1 {
        None if level != "penguin" => format!("{name}:{level}"),
        _ => name.to_string(),
    }
}

/// Which of the two is better: by the grade, then the larger, then the faster. Below the last grade, where every one is slow, the faster, then the smaller.
pub(super) fn better(a: &Fits, b: &Fits) -> std::cmp::Ordering {
    let (larger, faster) = (b.parameters.total_cmp(&a.parameters), b.pace.unwrap_or(0.0).total_cmp(&a.pace.unwrap_or(0.0)));
    b.grade().cmp(&a.grade()).then(if a.grade() == 0 { faster.then(larger.reverse()) } else { larger.then(faster) })
}

/// The best first.
fn best_first(mut all: Vec<Fits>) -> Vec<Fits> {
    all.sort_by(better);
    all
}

/// Of `names` the one that a chat for which no model is named takes first (`better`), by what `glyd fit --json` says of a name with a context (`plan`): which of them
/// it is, its name with the level that it loads at, its context, and whether it runs well. None: none of them loads.
pub(crate) fn first_of(
    names: &[String],
    context: Option<usize>,
    plan: &mut dyn FnMut(&str, Option<usize>) -> Option<Value>,
) -> Option<(usize, String, usize, bool)> {
    let mut all: Vec<(usize, Fits)> = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let fits = planned_for(Whose::Chat, name, context, &mut |name, n| Ok(plan(name, n)));
        all.extend(fits.ok().flatten().map(|f| (i, f)));
    }
    let (i, f) = all.into_iter().min_by(|a, b| better(&a.1, &b.1))?;
    Some((i, f.name.clone(), f.context, f.grade() == WELL))
}

/// The catalog's models that may be offered on `today`: released within the last six months, given to anyone, and in one form (one that runs from published packs
/// of several modes is the person's to choose).
fn may_be_offered<'m>(m: &'m Manifest, today: &str) -> Vec<(String, &'m Entry)> {
    let since = crate::models::recent_cutoff(today);
    let recent = |e: &Entry| e.released.as_deref().is_some_and(|d| d >= since.as_str());
    let all = m.families.iter().filter(|f| !f.legacy).flat_map(|f| f.models.iter().map(move |e| (format!("{}:{}", f.name, e.size), e)));
    all.filter(|(_, e)| recent(e) && !e.gated && e.packs.is_none()).collect()
}

/// A model that is not here, for the person to say yes or no to.
#[derive(Clone)]
pub(super) struct Offer {
    pub(super) fits: Fits,
    pub(super) repo: String,
    pub(super) released: String,
    pub(super) license: Option<String>,
    /// What is still to be downloaded, and where to.
    pub(super) bytes: u64,
    pub(super) into: String,
    /// What this connection brings, in Mbit a second, where it was measured.
    mbit: Option<f64>,
    beside: Beside,
}

/// What is said beside an offer.
#[derive(Clone)]
enum Beside {
    Nothing,
    /// A small one that is ready soon, offered too: this one takes a while.
    Small(Box<Offer>),
    /// A larger one that runs here as well, by its name, with a download that takes longer than `SOON`.
    Larger(String, u64),
}

/// The line a download's time is told for where the connection was not measured, in Mbit a second.
pub(super) const LINE: f64 = 100.0;

/// The largest download that is offered before a smaller model: what comes in an hour over a line of 100 Mbit/s (`LINE`). A person who only wants to try an agent
/// waits an hour for it; a larger model is named beside it, for who waits longer.
const SOON: u64 = 45_000_000_000;

/// The minutes that a person waits for a first model with no other one offered beside it.
const QUICK: f64 = 5.0;

/// The bytes that come within `QUICK` at `mbit` a second.
fn quick(mbit: Option<f64>) -> u64 {
    (mbit.unwrap_or(LINE) * 1e6 / 8.0 * QUICK * 60.0) as u64
}

impl Offer {
    pub(super) fn of(fits: Fits, e: &Entry, bytes: u64, cache: &Path) -> Offer {
        let released = e.released.clone().unwrap_or_default();
        let (repo, license) = (e.repo.clone(), e.license.clone());
        Offer { fits, repo, released, license, bytes, into: crate::os::tilde(cache), mbit: None, beside: Beside::Nothing }
    }

    /// Whose model it is, and under which license.
    fn whose(&self) -> String {
        let license = self.license.as_deref().map_or(String::new(), |l| format!(", license {l}"));
        format!("{}, released {}{license}", self.repo, self.released)
    }

    fn takes(&self) -> String {
        match self.mbit {
            Some(m) => format!("about {} on this connection", how_long(self.bytes, m)),
            None => format!("about {} at {LINE:.0} Mbps", how_long(self.bytes, LINE)),
        }
    }

    fn words(&self) -> String {
        let (name, runs, size) = (&self.fits.name, self.fits.where_it_runs(), crate::ui::gb(self.bytes));
        if let Beside::Small(small) = &self.beside {
            let line = |n: u8, o: &Offer, what: &str| {
                format!(
                    "  {n}  {}: {what}, a download of {}, {}.\n     {}. It runs {}.",
                    o.fits.name,
                    crate::ui::gb(o.bytes),
                    o.takes(),
                    o.whose(),
                    o.fits.where_it_runs()
                )
            };
            return format!(
                "Two recent models of Glyd's catalog that this computer runs well and has room for, in {}:\n{}\n{}",
                self.into,
                line(1, self, "the larger one"),
                line(2, small, "a small one that is ready sooner")
            );
        }
        let best = match self.fits.grade() == WELL {
            true if self.bytes <= SOON => format!(
                "The largest recent model of Glyd's catalog that this computer runs well and has room for, with a download of {} at most,",
                crate::ui::gb(SOON)
            ),
            true => "The largest recent model of Glyd's catalog that this computer runs well and has room for".to_string(),
            false => "A recent model of Glyd's catalog that this computer can run".to_string(),
        };
        let larger = match &self.beside {
            Beside::Larger(name, bytes) => {
                let (command, long) = (self.fits.whose.command(), how_long(*bytes, self.mbit.unwrap_or(LINE)));
                format!("\n{command} {name} is larger: a download of {}, about {long}.", crate::ui::gb(*bytes))
            }
            _ => String::new(),
        };
        format!("{best} is {name} ({}): {runs}.\nIt is a download of {size} into {}, which takes {}.{larger}", self.whose(), self.into, self.takes())
    }

    /// The name of the one that the person's answer `said` takes, where there are two; None: neither. Err: it is no answer.
    fn taken(&self, said: Option<&str>) -> Result<Option<String>, &'static str> {
        let Beside::Small(small) = &self.beside else { return Ok(says_yes(said).then(|| self.fits.name.clone())) };
        match said.map(str::trim) {
            // (Enter, and a yes to a question that is none of yes or no, are the first)
            Some("" | "1" | "y" | "Y" | "yes") => Ok(Some(self.fits.name.clone())),
            Some("2") => Ok(Some(small.fits.name.clone())),
            Some(l) if !l.starts_with(['n', 'N']) => Err("1 or 2, or n for neither"),
            _ => Ok(None),
        }
    }

    fn question(&self) -> &'static str {
        match self.beside {
            Beside::Small(_) => "Which one is downloaded? 1, 2, or n for neither [1] ",
            _ => "Download it now? [Y/n] ",
        }
    }
}

/// The time `bytes` take over a line of `mbit` a second, in words.
pub(super) fn how_long(bytes: u64, mbit: f64) -> String {
    let minutes = (bytes as f64 * 8.0 / (mbit * 1e6) / 60.0).ceil().max(1.0) as u64;
    match minutes {
        1 => "a minute".into(),
        2..=90 => format!("{minutes} minutes"),
        _ => format!("{:.1} hours", minutes as f64 / 60.0),
    }
}

/// Whether a download of `bytes` goes on a disk with `room`: a tenth more than it, so that the disk is not filled to its last byte.
pub(super) fn goes_on(room: Option<u64>, bytes: u64) -> bool {
    room.is_none_or(|r| r > bytes + bytes / 10)
}

/// A model of the catalog as it would be downloaded: how it runs, and what is left of its download.
type Found<'m> = (Fits, &'m Entry, u64);

/// Those of `ranked` that can be offered, the first one first: each can do its work, and the disk has room for it. Of those that run well, one that comes within `SOON`
/// is before one that does not, then the better (`better`); where there is none, the first of the rest alone. (`looks`: what the Hub says of some of them;
/// `room`: the free bytes, where they can be told.)
fn to_offer<'m>(ranked: Vec<(Fits, &'m Entry)>, room: Option<u64>, looks: Looks<'_, 'm>) -> Result<Vec<Found<'m>>, Stop> {
    let (well, rest): (Vec<_>, Vec<_>) = ranked.into_iter().partition(|(f, _)| f.grade() == WELL);
    let mut there = |some| Ok::<_, Stop>(looks(some)?.into_iter().filter(|f| goes_on(room, f.2 + f.0.grows)).collect::<Vec<_>>());
    let mut found = there(well)?;
    found.sort_by(|a, b| (a.2 > SOON).cmp(&(b.2 > SOON)).then(better(&a.0, &b.0)));
    for one in rest {
        if !found.is_empty() {
            break;
        }
        found = there(vec![one])?;
    }
    Ok(found)
}

/// What the Hub says of models: how each is best had, and the bytes that are not here yet. One that cannot do its work is left out.
type Looks<'a, 'm> = &'a mut dyn FnMut(Vec<(Fits, &'m Entry)>) -> Result<Vec<Found<'m>>, Stop>;

/// Which of `found` is offered beside its first, where the first takes longer than the time in which `quick` bytes come: the best of those that are here by then, else
/// the smallest, where that takes half the first one's time at most.
fn small_beside(found: &[Found], quick: u64) -> Option<usize> {
    let first = found.first().filter(|f| f.2 > quick)?;
    let rest = || found.iter().enumerate().skip(1);
    rest().find(|(_, f)| f.2 <= quick).or_else(|| rest().min_by_key(|(_, f)| f.2).filter(|(_, f)| f.2 <= first.2 / 2)).map(|(i, _)| i)
}

/// Which of `found` is named beside its first as a larger one: it takes longer than `SOON`, and the first does not.
fn larger_beside(found: &[Found]) -> Option<usize> {
    let first = found.first().filter(|f| f.2 <= SOON)?;
    found.iter().position(|f| f.2 > SOON && f.0.parameters > first.0.parameters)
}

/// `fits`, a model of the catalog by the name `name`, at the level it is best had at, with the bytes of it that are not here yet: at its own, the highest that runs
/// well, unless that takes longer than `SOON` and there is a pack of a lower one that does not, which runs as well with `context` tokens.
/// (`at`: the bytes at a level, None for a model that cannot do its work; `pack`: those of a pack that is ready, None where there is none.)
fn best_had(
    fits: Fits,
    name: &str,
    context: usize,
    at: &mut dyn FnMut(&str) -> Result<Option<u64>, Stop>,
    pack: &mut dyn FnMut(&str) -> Result<Option<u64>, Stop>,
    plan: Plans,
) -> Result<Option<(Fits, u64)>, Stop> {
    let Some(bytes) = at(&fits.level())? else { return Ok(None) };
    if bytes > SOON && fits.grade() == WELL {
        for l in under(&fits.level()) {
            let Some(less) = pack(l)?.filter(|n| *n <= SOON) else { continue };
            let name = format!("{name}:{l}");
            if let Some(f) = plan(&name, Some(context))?.and_then(|v| Fits::of(fits.whose, &name, &v)).filter(|f| f.grade() == WELL) {
                return Ok(Some((f, less)));
            }
        }
    }
    Ok(Some((fits, bytes)))
}

/// `best_had` by what the Hub has and by the plans for `room` bytes of the graphics card's memory (None: what is free).
pub(super) fn as_downloaded(w: &Wanted, fits: Fits, e: &Entry, room: Option<u64>) -> Result<Option<(Fits, u64)>, Stop> {
    let whose = w.whose;
    as_downloaded_by(w, fits, e, room, &mut |level: &str| {
        let (e, level) = (e.clone(), level.to_string());
        Ok(unless_stopped(move || on_the_hub(whose, &e, &level))??)
    })
}

/// `as_downloaded` with the bytes at a level by `at`.
fn as_downloaded_by(
    w: &Wanted,
    fits: Fits,
    e: &Entry,
    room: Option<u64>,
    at: &mut dyn FnMut(&str) -> Result<Option<u64>, Stop>,
) -> Result<Option<(Fits, u64)>, Stop> {
    let whose = w.whose;
    let mut pack = |level: &str| {
        let (e, level) = (e.clone(), level.to_string());
        Ok(unless_stopped(move || pack_on_the_hub(&e, &level))??)
    };
    let name = crate::levels::split_tag(&fits.name).0.to_string();
    best_had(fits, &name, w.context.unwrap_or(whose.least()), at, &mut pack, &mut |name, n| plan_for(w, name, n, false, room))
}

/// The bytes that are not here yet of the pack of `e` at `level` that is ready to be downloaded. None: there is none.
fn pack_on_the_hub(e: &Entry, level: &str) -> Result<Option<u64>, String> {
    if !e.may_be_ready(level) {
        return Ok(None);
    }
    let pack = crate::store::packed_plan_on(crate::hub::Hub::for_a_look(), &crate::levels::packed_repo(&e.repo, level), level).map_err(|r| r.what)?;
    Ok(pack.map(|(hub, remote, wanted)| hub.missing(&remote, &wanted)))
}

/// The bytes of the model `e` at `level` that are not here yet, as the Hub has it. None: it cannot do the work of `whose` it would be.
pub(super) fn on_the_hub(whose: Whose, e: &Entry, level: &str) -> Result<Option<u64>, String> {
    if !can_on_the_hub(whose, &e.repo)? {
        return Ok(None);
    }
    bytes_on_the_hub(e, level).map(Some)
}

/// Whether the model `repo` can do the work of `whose` it would be, by its small files on the Hub.
fn can_on_the_hub(whose: Whose, repo: &str) -> Result<bool, String> {
    let hub = crate::hub::Hub::for_a_look();
    let unread = |e| format!("cannot read {repo} from the Hugging Face Hub ({e})");
    let remote = hub.list(repo, "main").map_err(unread)?;
    let dir = std::env::temp_dir().join(format!("glyd-code-{}", crate::service::random_hex(8)));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let can = ["config.json", "tokenizer_config.json", "chat_template.jinja"].iter().try_for_each(|f| {
        let text = hub.text_of(&remote, f).map_err(unread)?;
        text.into_iter().for_each(|t| drop(std::fs::write(dir.join(f), t)));
        Ok(())
    });
    let can = can.map(|()| whose.can(&dir));
    let _ = std::fs::remove_dir_all(&dir);
    can
}

/// A model's files as the Hub said them within the day.
type OfTheDay = (crate::hub::Hub<Day>, crate::hub::Remote<Day>, Vec<crate::hub::Entry<Day>>);

/// What a pull of `e` at `level` would fetch.
fn pulled(e: &Entry, level: &str) -> Result<OfTheDay, String> {
    // (a level that no ready-made download has is packed here from the model's own weights)
    let ready = Some(level).filter(|l| e.may_be_ready(l));
    let (hub, remote, wanted, _) = crate::service::pull_plan(&|| Ok(crate::hub::Hub::for_a_look()), &e.repo, ready).map_err(|(_, why)| why)?;
    Ok((hub, remote, wanted))
}

fn bytes_on_the_hub(e: &Entry, level: &str) -> Result<u64, String> {
    let (hub, remote, wanted) = pulled(e, level)?;
    Ok(hub.missing(&remote, &wanted))
}

/// What this connection brings of the model `e` at `level`, in Mbit a second: a few seconds of its largest file, kept nowhere. None: nothing came of it.
fn measured(e: &Entry, level: &str) -> Option<f64> {
    let (hub, remote, wanted) = pulled(e, level).ok()?;
    let largest = wanted.into_iter().max_by_key(|e| e.size)?;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(hub.rate(&remote, &largest, MEASURED)));
    // (one that stops in the middle is not waited for)
    let bytes = rx.recv_timeout(MEASURED * 5).ok()??;
    Some(bytes * 8.0 / 1e6)
}

/// How long the connection is measured.
const MEASURED: std::time::Duration = std::time::Duration::from_secs(2);

/// The catalog's models that may be offered and load here, the best first, with the bytes of the graphics card's memory that they were planned for. (`room`: those
/// they may have; None: what is free. `seen` is told of each as soon as it is known, in no order.)
#[allow(clippy::type_complexity)]
pub(super) fn ranked<'m>(
    w: &Wanted,
    manifest: &'m Manifest,
    room: Option<u64>,
    seen: &(dyn Fn(&Fits, &Entry) + Sync),
) -> Result<(Vec<(Fits, &'m Entry)>, Option<u64>), Stop> {
    let all = may_be_offered(manifest, &crate::models::today());
    let (fits, room) = planned_side_by_side(w, &all, false, room, &|(name, _)| name, &|(_, e)| listed_at_a_look(&e.repo), &|fits, (_, e)| seen(fits, e))?;
    let mut best: Vec<(Fits, &Entry)> = fits.into_iter().map(|(f, (_, e))| (f, *e)).collect();
    best.sort_by(|a, b| better(&a.0, &b.0));
    Ok((best, room))
}

/// Whether the Hub lists `repo`, asked once before the plan of it and its sizes are, which each need that: where it does not, nothing else is asked of it.
fn listed_at_a_look(repo: &str) -> bool {
    crate::hub::Hub::for_a_look().list(repo, "main").is_ok()
}

/// How the model `name` that a person asked for runs here, at the level it names or the best one. The inner Err: why it does not.
pub(super) fn one_named(w: &Wanted, name: &str, room: Option<u64>) -> Result<Result<Fits, String>, Stop> {
    let (name, whose) = (name.to_string(), w.whose);
    let again = w.flags.clone();
    let found = unless_stopped(move || -> Result<Result<Fits, String>, Stop> {
        let w = Wanted { whose, context: None, flags: again };
        if let Some(f) = planned_for(whose, &name, None, &mut |name, n| plan_for(&w, name, n, false, room))? {
            return Ok(Ok(f));
        }
        let v = plan_for(&w, &name, None, false, room)?;
        let why = v.as_ref().and_then(|v| v["degrade"]["refusal"].as_str()).map(str::to_string);
        Ok(Err(why.unwrap_or_else(|| "Glyd does not know this kind of model, or it needs more memory than there is".into())))
    })?;
    found
}

/// What is said while the first plan is made.
const LOOKING: &str = "looking at what this computer has";

/// How each of `all` runs here by its `name`, of those that load, a few looked at at once, and the bytes of the graphics card's memory they were planned for. The
/// first is looked at alone: it says what is free there, and the others plan with that and not with what is left beside one another. (`there`: whether one can be looked at at all; `here`, `room`: as `plan_for`'s; `seen` is told of each that loads as soon as it is known.)
fn planned_side_by_side<'t, T: Sync>(
    w: &Wanted,
    all: &'t [T],
    here: bool,
    room: Option<u64>,
    name: &(dyn Fn(&T) -> &str + Sync),
    there: &(dyn Fn(&T) -> bool + Sync),
    seen: &(dyn Fn(&Fits, &T) + Sync),
) -> Result<(Vec<(Fits, &'t T)>, Option<u64>), Stop> {
    let free = AtomicU64::new(0);
    let (looked, moving) = (AtomicUsize::new(0), Moving::start(LOOKING));
    let look = |t: &'t T, room: Option<u64>| {
        moving.say(&nth("looking at how", name(t), "runs here", &looked, all.len()));
        if !there(t) {
            return Ok(None);
        }
        let mut plan = |name: &str, n: Option<usize>| {
            let v = plan_for(w, name, n, here, room)?;
            free.fetch_max(v.as_ref().and_then(|v| v["free_bytes"].as_u64()).unwrap_or(0), Relaxed);
            Ok(v)
        };
        let fits = planned_for(w.whose, name(t), w.context, &mut plan)?;
        fits.iter().for_each(|f| seen(f, t));
        Ok(fits.map(|f| (f, t)))
    };
    let (first, rest) = all.split_at(all.len().min(1));
    let mut fits = a_few_at_once(first, &|t| look(t, room))?;
    let room = room.or(Some(free.load(Relaxed)).filter(|n| *n > 0));
    fits.extend(a_few_at_once(rest, &|t| look(t, room))?);
    Ok((fits, room))
}

/// What is done now of `of` models, one after another by `counted`: `looking at how NAME runs here (3 of 12)`.
fn nth(what: &str, name: &str, on: &str, counted: &AtomicUsize, of: usize) -> String {
    let n = counted.fetch_add(1, Relaxed) + 1;
    format!("{what} {name}{}{on}{}", if on.is_empty() { "" } else { " " }, if of > 1 { format!(" ({n} of {of})") } else { String::new() })
}

/// `work` done of each of `all`, a few beside one another; what came of them, in their order.
fn a_few_at_once<'t, T: Sync, R: Send>(all: &'t [T], work: &(dyn Fn(&'t T) -> Result<Option<R>, Stop> + Sync)) -> Result<Vec<R>, Stop> {
    let mut done = Vec::new();
    for few in all.chunks(6) {
        let said: Vec<Result<Option<R>, Stop>> = std::thread::scope(|s| {
            let on: Vec<_> = few.iter().map(|t| s.spawn(move || work(t))).collect();
            on.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Stop::Why("a model could not be looked at".into())))).collect()
        });
        for r in said {
            done.extend(r?);
        }
    }
    Ok(done)
}

/// The bytes the disk of the models' folder `cache` has free, where they can be told. (The folder may not be there yet: the nearest above it that is.)
pub(super) fn room_on_the_disk(cache: &Path) -> Option<u64> {
    cache.ancestors().find(|p| p.is_dir()).and_then(crate::hub::disk_free)
}

/// The model of the catalog for this computer; `asks`: a person is there to say yes to it, so that the connection is worth its look.
fn offer(w: &Wanted, cache: &Path, asks: bool) -> Result<Option<Offer>, Stop> {
    let manifest = Manifest::load();
    let (best, room) = ranked(w, &manifest, None, &|_, _| {})?;
    // (one that the Hub does not give is left out; where it gives none, why it does not is what is said)
    let why = std::sync::Mutex::new(None);
    let moving = Moving::start("asking the Hugging Face Hub for their sizes");
    let found = to_offer(best, room_on_the_disk(cache), &mut |some| {
        let asked = AtomicUsize::new(0);
        a_few_at_once(&some, &|(f, e)| {
            moving.say(&nth("asking the Hugging Face Hub for the size of", &f.name, "", &asked, some.len()));
            match as_downloaded(w, f.clone(), e, room) {
                Err(Stop::Why(w)) => {
                    why.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert(w);
                    Ok(None)
                }
                got => Ok(got?.map(|(f, bytes)| (f, *e, bytes))),
            }
        })
    })?;
    let Some((first, e, _)) = found.first() else { return why.into_inner().unwrap_or_else(|p| p.into_inner()).map_or(Ok(None), |w| Err(Stop::Why(w))) };
    let (one, level) = ((*e).clone(), first.level());
    moving.say("seeing how fast this connection is");
    let mbit = if asks { unless_stopped(move || measured(&one, &level))? } else { None };
    let Some(o) = offer_of(found, mbit, cache) else { return Ok(None) };
    moving.say(&format!("planning how {} runs here", o.fits.name));
    let started = |o: Offer| Ok::<_, Stop>(Offer { fits: as_started(w, o.fits, &mut |name, n| plan_for(w, name, n, false, room))?, ..o });
    Ok(Some(match o.beside {
        Beside::Small(small) => {
            let small = Beside::Small(Box::new(started(*small)?));
            started(Offer { beside: small, ..o })?
        }
        _ => started(o)?,
    }))
}

// ---- the first model of a chat -----------------------------------------------------------------------------------------------------------------------------

/// The memory of this computer that a model's weights can be in: its graphics cards' (a Mac's own share), and the computer's beside it. 0 cards' bytes: the processor computes.
#[derive(Clone, Copy, Debug)]
struct Has {
    cards: u64,
    /// What is free on the card with the most, which a model on one card is planned for.
    one: u64,
    beside: u64,
}

impl Has {
    fn here(w: &Wanted) -> Has {
        let on_the_processor = w.flags.iter().any(|(k, v)| k == "device" && v.as_deref() == Some("cpu"));
        let (cards, one, shared) = if on_the_processor { None } else { crate::plan::Machine::free_on_gpus() }.unwrap_or((0, 0, false));
        Has { cards, one, beside: if shared { 0 } else { crate::offload::host_memory().unwrap_or(0) } }
    }
}

/// The bytes of so many weights at four bits, with their scales: a model's at the lowest level that is taken where none is asked for.
fn at_four_bits(parameters: u64) -> u64 {
    parameters / 16 * 9
}

/// Whether a model of so many parameters is larger at four bits than all of this computer's memory: known with no plan made, and the planner looks longest at such a one.
fn too_large(parameters: Option<u64>, m: Has) -> bool {
    parameters.is_some_and(|n| at_four_bits(n) > m.cards + m.beside)
}

/// `all` in the order in which they are looked at for a first chat, by what the catalog says of them and with no plan made: the largest first of those that the graphics cards hold at four
/// bits, and of the mixtures of experts that they hold with the computer's memory beside them; then the rest, the smallest first. With no graphics card the smallest is the quickest.
/// An order alone: the plan says of each whether it runs.
fn likely(mut all: Vec<(String, &Entry)>, m: Has) -> Vec<(String, &Entry)> {
    // (and what an engine takes beside the weights)
    let takes = |e: &Entry| at_four_bits(e.parameters.unwrap_or(u64::MAX / 2)) + (3 << 30);
    // (`35b-a3b`: of 35 billion parameters 3 are read for a token)
    let mixture = |e: &Entry| e.size.split('-').any(|p| p.strip_prefix('a').is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit())));
    let holds = |e: &Entry| m.cards > 0 && (takes(e) <= m.cards || mixture(e) && takes(e) <= m.cards + m.beside / 2);
    let n = |e: &Entry| e.parameters.unwrap_or(u64::MAX);
    all.sort_by(|(_, a), (_, b)| holds(b).cmp(&holds(a)).then(if holds(a) && holds(b) { n(b).cmp(&n(a)) } else { n(a).cmp(&n(b)) }));
    all
}

/// What is known of a model of a search.
#[derive(Clone)]
enum Looked {
    NotYet,
    /// Its download takes longer than `SOON` at every level: it is not the first pick, whatever its plan says, which is still being made.
    Long,
    /// As it would be downloaded and run here; None: it does not load, or cannot be had.
    Done(Option<Offer>),
}

/// The first model of a search that `will_do`, in the order of `looked`. None: one before it is not known yet. Some(None): none will.
fn settled(looked: &[Looked], will_do: &dyn Fn(&Offer) -> bool) -> Option<Option<usize>> {
    for (i, l) in looked.iter().enumerate() {
        match l {
            Looked::NotYet => return None,
            Looked::Done(Some(o)) if will_do(o) => return Some(Some(i)),
            _ => {}
        }
    }
    Some(None)
}

/// The catalog's models looked at for a person who has none, a few side by side, the likeliest first (`likely`). It goes on behind the question about its first pick, and ends with the person's answer.
struct Search {
    told: std::sync::mpsc::Receiver<(usize, Looked)>,
    whose: Whose,
    names: Vec<String>,
    /// The parameters of each, where the catalog has them.
    parameters: Vec<Option<u64>>,
    looked: Vec<Looked>,
    /// With no graphics card no plan has a figure for the pace: the first that loads is the smallest, and so the quickest.
    on_the_processor: bool,
    over: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Whether the Hub refused while one was looked at (`hub::HubError::Busy`), so that nothing is known of it.
    refused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Whether one was still looked at when the wait was over.
    late: bool,
}

/// How long a person waits for the first question where a model is known that will do.
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(20);

impl Drop for Search {
    fn drop(&mut self) {
        self.over.store(true, Relaxed);
    }
}

impl Search {
    fn begin(w: &Wanted, manifest: &Manifest, cache: &Path, m: Has) -> Search {
        let all = likely(may_be_offered(manifest, &crate::models::today()), m).into_iter().filter(|(_, e)| !too_large(e.parameters, m));
        let all: std::sync::Arc<Vec<(String, Entry)>> = std::sync::Arc::new(all.map(|(name, e)| (name, e.clone())).collect());
        let (tell, told) = std::sync::mpsc::channel();
        let (next, over) = (std::sync::Arc::new(AtomicUsize::new(0)), std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let refused = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let room = Some(m.one).filter(|n| *n > 0);
        for _ in 0..side_by_side() {
            let (w, all, cache, tell, next) = (w.clone(), all.clone(), cache.to_path_buf(), tell.clone(), next.clone());
            let (over, refused) = (over.clone(), refused.clone());
            std::thread::spawn(move || {
                // (what the work itself would say of its steps is in the way of the question)
                let _quiet = Moving::silent();
                while !over.load(Relaxed) {
                    let i = next.fetch_add(1, Relaxed);
                    let Some((name, e)) = all.get(i) else { break };
                    // (what is asked of a Hub that refuses is refused too)
                    if crate::hub::busy().is_some() {
                        refused.store(true, Relaxed);
                        if tell.send((i, Looked::Done(None))).is_err() {
                            break;
                        }
                        continue;
                    }
                    let offer = looked_at(&w, name, e, &cache, room, &mut || drop(tell.send((i, Looked::Long))));
                    if offer.is_none() && crate::hub::busy().is_some() {
                        refused.store(true, Relaxed);
                    }
                    if tell.send((i, Looked::Done(offer))).is_err() {
                        break;
                    }
                }
            });
        }
        let names: Vec<String> = all.iter().map(|x| x.0.clone()).collect();
        let parameters = all.iter().map(|x| x.1.parameters).collect();
        Search {
            told,
            whose: w.whose,
            looked: vec![Looked::NotYet; names.len()],
            names,
            parameters,
            on_the_processor: m.cards == 0,
            over,
            refused,
            late: false,
        }
    }

    /// What is said beside those that are known, where the Hub refused before all were, or took too long.
    fn left_out(&self) -> Option<String> {
        match crate::hub::busy().filter(|_| self.refused.load(Relaxed)) {
            Some(s) => Some(format!("Not every model could be looked at: the Hugging Face Hub {}.", crate::hub::no_more(s))),
            None => self.late.then(|| "Not every model could be looked at in this time.".to_string()),
        }
    }

    /// Waits for the next word of the search. False: it has said all, or the time is `end`.
    fn hear(&mut self, end: Option<std::time::Instant>) -> Result<bool, Stop> {
        loop {
            match self.told.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok((i, l)) => {
                    self.looked[i] = l;
                    return Ok(true);
                }
                Err(_) if super::sig::asked() => return Err(Stop::CtrlC),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if end.is_none_or(|t| std::time::Instant::now() < t) => {}
                Err(_) => return Ok(false),
            }
        }
    }

    /// The first pick for an agent, by the rule of an offer with all of them known (`found`): the best, where it runs well and comes within `SOON`, and none that is not known yet may be before it.
    /// That one would be as large (`better`), by the catalog's count of both, which may be a tenth off the plans' where one of them reads images too.
    fn agents_pick(&self) -> Option<Offer> {
        let (i, o) = self.found_at().into_iter().next().filter(|(_, o)| o.bytes <= SOON && o.fits.grade() == WELL)?;
        let n = |i: usize| self.parameters[i].map(|n| n as f64);
        let may_be_before = |j: usize| n(j).zip(n(i)).is_none_or(|(other, own)| other * 1.1 >= own);
        let waits = self.looked.iter().enumerate().any(|(j, l)| matches!(l, Looked::NotYet) && may_be_before(j));
        (!waits).then_some(o)
    }

    /// The first pick, as soon as it is known: for a chat the likeliest that runs well with a download that comes within `SOON`; for an agent `agents_pick`. Where there is none, the best of the others. None: nothing could be looked at.
    /// What is known after `patience` is taken; where that is nothing, `unread` says whether the Hub can be read at all.
    fn first(&mut self, patience: std::time::Duration, unread: &dyn Fn() -> Option<String>) -> Result<Option<Offer>, Stop> {
        let mut end = Some(std::time::Instant::now() + patience);
        let moving = Moving::start(LOOKING);
        let on_the_processor = self.on_the_processor;
        let will_do = |o: &Offer| o.bytes <= SOON && (on_the_processor || o.fits.grade() == WELL);
        loop {
            if self.whose == Whose::Agent && !on_the_processor {
                if let Some(o) = self.agents_pick() {
                    return Ok(Some(o));
                }
                if !self.looked.iter().any(|l| matches!(l, Looked::NotYet)) {
                    break;
                }
            } else if let Some(i) = settled(&self.looked, &will_do) {
                let Some(i) = i else { break };
                return Ok(if let Looked::Done(o) = &self.looked[i] { o.clone() } else { None });
            }
            if let Some(i) = self.looked.iter().position(|l| matches!(l, Looked::NotYet)) {
                moving.say(&format!("looking at how {} runs here", self.names[i]));
            }
            if !self.hear(end)? {
                // (what is known after so long is offered; where nothing is, the Hub may say nothing at all, and else it is waited for)
                if end.take().is_none_or(|t| std::time::Instant::now() < t) {
                    break;
                }
                if let Some(o) = self.found().into_iter().next().filter(&will_do) {
                    self.late = true;
                    return Ok(Some(o));
                }
                if let Some(why) = unread() {
                    return Err(Stop::Why(why));
                }
            }
        }
        while self.hear(None)? {}
        Ok(self.found().into_iter().next())
    }

    /// All that run here, the best first.
    fn all(&mut self) -> Result<Vec<Offer>, Stop> {
        let _moving = Moving::start("looking at the other models for this computer");
        let end = std::time::Instant::now() + PATIENCE * 3;
        while self.hear(Some(end))? {}
        self.late = self.looked.iter().any(|l| matches!(l, Looked::NotYet | Looked::Long));
        Ok(self.found())
    }

    /// Those known by now, the best first: of those that run well one that comes within `SOON` before one that does not, as `to_offer` has them.
    fn found(&self) -> Vec<Offer> {
        self.found_at().into_iter().map(|(_, o)| o).collect()
    }

    /// `found`, each with its place in the search.
    fn found_at(&self) -> Vec<(usize, Offer)> {
        let known = |(i, l): (usize, &Looked)| if let Looked::Done(Some(o)) = l { Some((i, o.clone())) } else { None };
        let mut out: Vec<(usize, Offer)> = self.looked.iter().enumerate().filter_map(known).collect();
        out.sort_by(|(_, a), (_, b)| {
            let of = |o: &Offer| (o.fits.grade() != WELL, o.fits.grade() == WELL && o.bytes > SOON);
            of(a).cmp(&of(b)).then(better(&a.fits, &b.fits))
        });
        out
    }
}

/// How many models are looked at side by side: each is a plan in a process of its own.
fn side_by_side() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 4)
}

/// The model `e` of the catalog as it would be downloaded and run here, its plan made and its sizes asked for at the same time. `long`: told as soon as no level of it comes within `SOON`.
fn looked_at(w: &Wanted, name: &str, e: &Entry, cache: &Path, room: Option<u64>, long: &mut dyn FnMut()) -> Option<Offer> {
    if !listed_at_a_look(&e.repo) {
        return None;
    }
    let mut sizes = Sizes::ask(w.whose, e);
    let (tell, planned) = std::sync::mpsc::channel();
    let (theirs, name) = (w.clone(), name.to_string());
    std::thread::spawn(move || {
        let _ = tell.send(planned_for(theirs.whose, &name, theirs.context, &mut |name, n| plan_for(&theirs, name, n, false, room)));
    });
    let disk = room_on_the_disk(cache);
    if !sizes.some(&|bytes| bytes <= SOON && goes_on(disk, bytes)) {
        long();
    }
    let fits = planned.recv().ok()?.ok()??;
    let (f, bytes) = as_downloaded_by(w, fits, e, room, &mut |level| sizes.at(level)).ok()??;
    goes_on(disk, bytes + f.grows).then(|| Offer::of(f, e, bytes, cache))
}

/// What the Hub says of a model's download at a level: its bytes; None, it cannot do its work; or why nothing is known.
type Size = Result<Option<u64>, String>;

/// The bytes of a model's download at each level, asked of the Hub at once, while its plan is made.
struct Sizes(Vec<(&'static str, std::sync::mpsc::Receiver<Size>, Option<Size>)>);

impl Sizes {
    fn ask(whose: Whose, e: &Entry) -> Sizes {
        let can = std::sync::Arc::new(std::sync::OnceLock::new());
        let level = |level: &'static str| {
            let (tell, told) = std::sync::mpsc::channel();
            let (e, can) = (e.clone(), can.clone());
            std::thread::spawn(move || {
                let _quiet = Moving::silent();
                let can: Result<bool, String> = can.get_or_init(|| can_on_the_hub(whose, &e.repo)).clone();
                let _ = tell.send(can.and_then(|can| if can { bytes_on_the_hub(&e, level).map(Some) } else { Ok(None) }));
            });
            (level, told, None)
        };
        Sizes(crate::levels::LEVELS.iter().map(|l| l.name).filter(|l| *l != "hummingbird").map(level).collect())
    }

    fn at(&mut self, level: &str) -> Result<Option<u64>, Stop> {
        let Some((_, told, known)) = self.0.iter_mut().find(|x| x.0 == level) else { return Ok(None) };
        let size = known.get_or_insert_with(|| told.recv().unwrap_or_else(|_| Err("a request to the Hugging Face Hub failed".into())));
        Ok(size.clone()?)
    }

    /// Whether `is` holds for the download at some level; so where the Hub does not say one, for it may.
    fn some(&mut self, is: &dyn Fn(u64) -> bool) -> bool {
        let levels: Vec<&'static str> = self.0.iter().map(|x| x.0).collect();
        levels.into_iter().any(|l| self.at(l).map_or(true, |size| size.is_some_and(is)))
    }
}

impl Fits {
    /// How it runs, in a few words: of a list.
    fn briefly(&self) -> String {
        let pace = match self.pace {
            Some(p) => format!("about {p:.0} tokens/s"),
            None if self.slow || self.place == Place::Processor => "runs, slowly".to_string(),
            None => "runs".to_string(),
        };
        match self.place {
            Place::Card => pace,
            Place::Experts => format!("{pace}, partly in memory"),
            Place::Memory => format!("{pace}, in memory"),
            Place::Processor => format!("{pace}, on the processor"),
        }
    }
}

/// What is said of the first pick: whether it runs here and how fast, its download, and whose it is.
fn said_first(o: &Offer) -> String {
    let f = &o.fits;
    let pace = f.pace.map_or(String::new(), |p| format!(", about {p:.0} tokens a second"));
    let runs = match f.place {
        Place::Card if f.slow => "runs on this computer, slowly".to_string(),
        Place::Card => format!("runs well on this computer{pace}"),
        Place::Experts => format!("runs well on this computer{pace}, with part of it in the computer's memory"),
        Place::Memory => format!("runs on this computer{pace}, in part or whole in the computer's memory"),
        Place::Processor => "runs on this computer's processor, which is slow".to_string(),
    };
    // (an agent's with a context or a pace under what it needs: with what)
    let runs = if f.whose == Whose::Agent && f.grade() != WELL { format!("runs {}", f.where_it_runs()) } else { runs };
    format!("{} {runs}.\nIt is a download of {} into {}, which takes {}.\n({})", f.name, crate::ui::gb(o.bytes), o.into, o.takes(), o.whose())
}

/// The lines of the other models, each with its number.
fn listed(all: &[Offer]) -> String {
    let wide = |of: &dyn Fn(&Offer) -> String| all.iter().map(|o| of(o).chars().count()).max().unwrap_or(0);
    let (name, size) = (|o: &Offer| o.fits.name.clone(), |o: &Offer| crate::ui::gb(o.bytes));
    let (a, b) = (wide(&name), wide(&size));
    all.iter().enumerate().map(|(i, o)| format!("  {:>2}  {:<a$}  {:>b$}  {}", i + 1, name(o), size(o), o.fits.briefly())).collect::<Vec<_>>().join("\n")
}

/// The person's answer to the question about the first pick.
#[derive(Debug, PartialEq)]
enum Said {
    Yes,
    No,
    More,
    What,
}

fn said_of(line: Option<&str>) -> Said {
    match line.map(|l| l.trim().to_ascii_lowercase()).as_deref() {
        Some("" | "y" | "yes") => Said::Yes,
        Some("m" | "more") => Said::More,
        Some(l) if !l.starts_with('n') => Said::What,
        _ => Said::No,
    }
}

/// Asks about the first pick `o` and gives the name of what is to be downloaded: it, or another of those that run here; None: neither.
fn ask_first(search: &mut Search, o: &Offer) -> Result<Option<String>, Stop> {
    eprintln!("{}", crate::ui::wrapped(&said_first(o)));
    let then = match o.fits.whose {
        Whose::Agent => "start",
        Whose::Chat => "chat",
    };
    let mut said = false;
    loop {
        if let Some(why) = search.left_out().filter(|_| !said) {
            eprintln!("{}", crate::ui::wrapped(&why));
            said = true;
        }
        eprint!("{}", crate::ui::wrapped(&format!("Download it and {then}? [Y/n, or m for more models] ")));
        match said_of(answered()?.as_deref()) {
            Said::Yes => return Ok(Some(o.fits.name.clone())),
            Said::No => return Ok(None),
            Said::What => eprintln!("y, n or m."),
            Said::More => break,
        }
    }
    // (the one asked about is among them)
    let all = search.all()?;
    eprintln!("{}", listed(&all));
    if let Some(why) = search.left_out() {
        eprintln!("{}", crate::ui::wrapped(&why));
    }
    loop {
        eprint!("Which one is downloaded? 1 to {}, or n for none [1] ", all.len());
        match answered()?.as_deref().map(str::trim) {
            None => return Ok(None),
            Some(l) if l.starts_with(['n', 'N']) => return Ok(None),
            Some(l) => match line_of(l, all.len()) {
                Some(i) => return Ok(Some(all[i].fits.name.clone())),
                None => eprintln!("A number from 1 to {}, or n.", all.len()),
            },
        }
    }
}

/// How a model runs here, for `glyd ls --all`: in a few words, and for a program.
pub(crate) struct Runs {
    pub words: String,
    pub json: Value,
}

/// A model that `runs_here` is asked of.
pub(crate) struct Asked {
    pub name: String,
    /// It is on this computer: nothing is asked of the network.
    pub here: bool,
    /// Its parameters, of one that is taken at four bits at the least.
    pub parameters: Option<u64>,
}

/// How each of `all` runs on this computer, by its name and by the plan that `glyd run` would load it by. One of which nothing could be said is left out.
pub(crate) fn runs_here(all: &[Asked]) -> std::collections::HashMap<String, Runs> {
    let w = Wanted { whose: Whose::Chat, context: None, flags: Vec::new() };
    let (looked, moving) = (AtomicUsize::new(0), Moving::start(LOOKING));
    let has = Has::here(&w);
    let look = |a: &Asked| {
        moving.say(&nth("looking at how", &a.name, "runs here", &looked, all.len()));
        if too_large(a.parameters, has) {
            return Ok(Some((a.name.clone(), Runs::not())));
        }
        let v = plan_for(&w, &a.name, None, a.here, Some(has.one).filter(|n| *n > 0))?;
        Ok(v.map(|v| (a.name.clone(), runs_by(&a.name, &v))))
    };
    a_few_at_once(all, &look).unwrap_or_default().into_iter().collect()
}

impl Runs {
    fn not() -> Runs {
        Runs { words: "does not fit".into(), json: serde_json::json!({"fits": false}) }
    }
}

/// `runs_here` of the model `name` by its plan `v`.
fn runs_by(name: &str, v: &Value) -> Runs {
    match Fits::of(Whose::Chat, name, v) {
        None => Runs::not(),
        Some(f) => {
            let (level, at) = (f.level(), crate::levels::split_tag(name).1.is_none() && f.level() != "penguin");
            Runs {
                words: if at { format!("{}, at {level}", f.briefly()) } else { f.briefly() },
                json: serde_json::json!({"fits": true, "level": level, "context": f.context, "tokens_per_second": f.pace}),
            }
        }
    }
}

/// `f` with the context it is started with: an agent's server takes a longer one than the least where that costs nothing else (`given_by`).
fn as_started(w: &Wanted, f: Fits, plan: Plans) -> Result<Fits, Stop> {
    if w.whose == Whose::Chat || w.context.is_some() || f.grade() != WELL {
        return Ok(f);
    }
    let start = given_by(&super::CONTEXTS, &mut |n| plan(&f.name, n.or(Some(f.context))))?;
    Ok(Fits { context: start.context.unwrap_or(f.context), pace: start.experts.or(f.pace), ..f })
}

/// The offer that `found` makes (`to_offer`) on a connection of `mbit`.
fn offer_of(found: Vec<Found>, mbit: Option<f64>, cache: &Path) -> Option<Offer> {
    let of = |i: usize| found.get(i).map(|(f, e, bytes)| Offer { mbit, ..Offer::of(f.clone(), e, *bytes, cache) });
    let beside = match (small_beside(&found, quick(mbit)).and_then(of), larger_beside(&found)) {
        (Some(small), _) => Beside::Small(Box::new(small)),
        (None, Some(i)) => Beside::Larger(found[i].0.name.clone(), found[i].2),
        (None, None) => Beside::Nothing,
    };
    of(0).map(|o| Offer { beside, ..o })
}

/// The number the person typed, of `of` lines: Enter is the first. None: no such line.
fn line_of(said: &str, of: usize) -> Option<usize> {
    match said.trim() {
        "" => Some(0),
        n => n.parse::<usize>().ok().filter(|n| (1..=of).contains(n)).map(|n| n - 1),
    }
}

/// A model of this computer that runs here.
struct Ready {
    model: Model,
    /// What the person reads of it: its name, whose it is, and how it runs.
    says: [String; 3],
}

impl Ready {
    fn new(model: Model, name: &str, whose: &str, f: &Fits) -> Ready {
        Ready { model, says: [name.to_string(), whose.to_string(), f.briefly()] }
    }
}

/// The lines of those that are here, each with its number.
fn on_this_computer(all: &[Ready]) -> String {
    let wide = |i: usize| all.iter().map(|r| r.says[i].chars().count()).max().unwrap_or(0);
    let (a, b) = (wide(0), wide(1));
    let line = |(i, r): (usize, &Ready)| {
        let [name, whose, runs] = &r.says;
        format!("  {:>2}  {name:<a$}  {whose:<b$}  {runs}", i + 1)
    };
    all.iter().enumerate().map(line).collect::<Vec<_>>().join("\n")
}

/// One of `all` (the best first), as the person says; None: another one is to be downloaded.
fn one_of(whose: Whose, mut all: Vec<Ready>) -> Result<Option<Model>, Stop> {
    eprintln!("On this computer already:\n{}\n   d  another one, which is downloaded", on_this_computer(&all));
    loop {
        eprint!("Which one? [1] ");
        let Some(said) = answered()? else { return Err(Stop::Why(format!("no model was chosen: name one, as in {} NAME", whose.command()))) };
        if said.trim().eq_ignore_ascii_case("d") {
            return Ok(None);
        }
        match line_of(&said, all.len()) {
            Some(i) => return Ok(Some(all.swap_remove(i).model)),
            None if all.len() == 1 => eprintln!("1, or d for another one."),
            None => eprintln!("A number from 1 to {}, or d for another one.", all.len()),
        }
    }
}

/// Why no model could be looked at, and what to do, where the Hub cannot be read: it refuses for a while, there is no network, or something else answers in its place. None: it answers.
fn unread(manifest: &Manifest, command: &str) -> Option<String> {
    let again = |s| Some(format!("the Hugging Face Hub {}. Run {command} again then", crate::hub::no_more(s)));
    if let Some(s) = crate::hub::busy() {
        return again(s);
    }
    let all = may_be_offered(manifest, &crate::models::today());
    let hub = crate::hub::Hub::soon();
    match hub.list(&all.first()?.1.repo, "main") {
        // (the catalog's models are there for everybody: what is refused is a token that the Hub does not accept)
        Err(crate::hub::HubError::Denied(401)) if hub.has_token() => Some(crate::hub::token_refused()),
        // (and a mirror, or a company's own Hub, that gives none of them)
        Err(crate::hub::HubError::Denied(_)) if hub.address().is_another() => {
            Some(format!("{} gives none. Check that address, or take HF_ENDPOINT out of the environment", hub.address().named()))
        }
        Ok(_) | Err(crate::hub::HubError::Denied(_)) => None,
        Err(crate::hub::HubError::Busy(s)) => again(s),
        Err(e) => Some(format!("the Hugging Face Hub cannot be read to find one ({e}). {}", e.fix())),
    }
}

/// The model to open. It is on this computer, or the person has said yes to its download.
pub(super) fn one(w: &Wanted, cache: &Path, note: &mut dyn FnMut(String)) -> Result<Model, Stop> {
    let whose = w.whose;
    let asks = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let (command, here) = (whose.command(), whose.here(cache));
    let manifest = Manifest::load();
    // (a level that the first load packed is not a model of its own in the cache, and its name is good as long as the model is here)
    let made = |l: &str| {
        whose == Whose::Chat && crate::others::is_ollama(l) && crate::others::ollama_model(l).is_ok()
            || crate::variant::load_in(&crate::variant::dir(), l, &manifest).is_some()
            || crate::service::spec_of(l, &manifest, &crate::others::with_them(crate::models::scan(cache, &manifest))).is_ok()
    };
    if let Some(l) = last(std::fs::read_to_string(whose.last_in()).ok(), &here, &made) {
        note(format!("{} is opened, the model of the last time (another one: {command} NAME)", l.word()));
        return Ok(l);
    }
    if !here.is_empty() {
        note("looking at what this computer runs of the models that are here".into());
    }
    let (fits, _) = planned_side_by_side(w, &here, true, None, &|name| name, &|_| true, &|_, _| {})?;
    let mut ready: Vec<Ready> =
        best_first(fits.into_iter().map(|(f, _)| f).collect()).into_iter().map(|f| Ready::new(Model::Name(f.name.clone()), &f.name, "Glyd", &f)).collect();
    // (the one that the person downloaded is opened. With none or several of those, what other programs have here is offered too, before any download)
    let downloaded = ready.len();
    if downloaded != 1 {
        let theirs = whose.of_others();
        if !theirs.is_empty() && here.is_empty() {
            note("looking at how the models that other programs have on this computer run with Glyd".into());
        }
        let (mut fits, _) = planned_side_by_side(w, &theirs, true, None, &|t| &t.by.word, &|_| true, &|_, _| {})?;
        fits.sort_by(|a, b| better(&a.0, &b.0));
        ready.extend(fits.iter().map(|(f, t)| {
            let model = t.model(Whose::Agent, f).word();
            Ready::new(t.model(whose, f), &model, &format!("{}, {}", t.by.program, crate::ui::gb(t.bytes)), f)
        }));
    }
    let mut another = false;
    match ready.len() {
        0 => {}
        n if !asks || n == 1 && downloaded == 1 => {
            let first = ready.swap_remove(0);
            let which = if n == 1 { "the one on this computer" } else { "the best of those here" };
            note(format!("{} is opened, {which} (another one: {command} NAME)", first.says[0]));
            return Ok(first.model);
        }
        _ => match one_of(whose, ready)? {
            Some(m) => return Ok(m),
            None => another = true,
        },
    }
    let kind = whose.kind();
    let none = match another {
        true => "another model is wanted".to_string(),
        false if here.is_empty() => format!("no {kind} is on this computer"),
        false => format!("no {kind} of those here fits this computer"),
    };
    if let Some(by) = crate::net::offline() {
        return Err(Stop::Why(format!("{none}, and nothing is downloaded offline ({by})")));
    }
    note(if another { "looking for one that suits this computer".into() } else { format!("{none}: looking for one that it runs") });
    let unread = || unread(&manifest, command).map(|why| format!("{none}, and {why}"));
    // (one that is known to run well is asked about at once, the others are looked at behind the question)
    if asks {
        let mut search = Search::begin(w, &manifest, cache, Has::here(w));
        if let Some(o) = search.first(PATIENCE, &unread)? {
            super::agent_looked_at()?;
            let taken = ask_first(&mut search, &o)?;
            let why =
                || format!("nothing was downloaded. {command} NAME opens a model of your own choice (glyd ls --all lists them), and glyd help the commands");
            return taken.map(Model::Name).ok_or_else(|| Stop::Why(why()));
        }
        // (where the Hub cannot be read, to ask it of all of them again helps nobody)
        if let Some(why) = unread() {
            return Err(Stop::Why(why));
        }
    }
    let Some(o) = offer(w, cache, asks)? else {
        if let Some(why) = unread() {
            return Err(Stop::Why(why));
        }
        return Err(Stop::Why(format!(
            "{none}, and none of the catalog's recent ones fits it with room on the disk for its download (glyd ls --all lists them)"
        )));
    };
    eprintln!("{}", crate::ui::wrapped(&o.words()));
    let (name, question) = (o.fits.name.clone(), o.question());
    let get = format!("{command} {name} opens it");
    if !asks {
        return Err(Stop::Why(format!("nothing is downloaded without a yes, and nobody is here to ask: glyd pull {name} fetches it, and {get}")));
    }
    let taken = loop {
        eprint!("{question}");
        match o.taken(answered()?.as_deref()) {
            Ok(taken) => break taken,
            Err(what) => eprintln!("{what}."),
        }
    };
    taken.map(Model::Name).ok_or_else(|| Stop::Why(format!("nothing was downloaded. {get}, and so does another name (glyd ls --all lists them)")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fits(name: &str, billions: f64, context: usize, place: Place, pace: Option<f64>) -> Fits {
        Fits { name: name.into(), whose: Agent, parameters: billions * 1e9, context, place, pace, slow: false, grows: 0 }
    }

    use Place::{Card, Experts, Memory, Processor};
    use Whose::{Agent, Chat};

    fn entry(size: &str, billions: f64) -> Entry {
        let (parameters, bytes) = (Some((billions * 1e9) as u64), Some((billions * 2e9) as u64));
        Entry {
            size: size.into(),
            repo: format!("o/{size}"),
            default: false,
            released: None,
            packs: None,
            ready: None,
            license: None,
            gated: false,
            bytes,
            parameters,
        }
    }

    /// The order in which models are looked at for a first chat: on a card the largest that it holds, a mixture of experts where the computer's memory helps; on the processor the smallest.
    #[test]
    fn a_first_model_is_looked_for_among_the_likeliest() {
        let all = [entry("3b", 3.7), entry("8b", 8.8), entry("30b", 29.3), entry("30b-a3b", 31.6), entry("35b-a3b", 56.8), entry("k3", 2780.0)];
        let order = |cards: u64, beside: u64| {
            let of = all.iter().map(|e| (e.size.clone(), e)).collect();
            likely(of, Has { cards: cards << 30, one: cards << 30, beside: beside << 30 }).into_iter().map(|x| x.0).collect::<Vec<_>>()
        };
        assert_eq!(order(46, 0), ["35b-a3b", "30b-a3b", "30b", "8b", "3b", "k3"]);
        assert_eq!(order(15, 60), ["35b-a3b", "30b-a3b", "8b", "3b", "30b", "k3"]);
        assert_eq!(order(8, 8), ["8b", "3b", "30b", "30b-a3b", "35b-a3b", "k3"]);
        assert_eq!(order(0, 60)[..2], ["3b", "8b"]);
        // (one that a manifest from before says nothing of is looked at last)
        let unknown = Entry { parameters: None, ..entry("new", 1.0) };
        let order = likely(vec![("new".into(), &unknown), ("3b".into(), &all[0])], Has { cards: 46 << 30, one: 46 << 30, beside: 0 });
        assert_eq!(order[0].0, "3b");
    }

    /// The likeliest that will do is taken as soon as every one before it is known not to be, whichever is known sooner; one whose download is long is passed over before its plan is made.
    #[test]
    fn the_first_pick_waits_for_no_other_than_those_before_it() {
        let e = entry("8b", 8.8);
        let of = |bytes: u64| Looked::Done(Some(Offer::of(fits("fam:8b", 8.8, 8192, Card, Some(50.0)), &e, bytes, Path::new("/models"))));
        let pick = |looked: &[Looked]| settled(looked, &|o| o.bytes <= SOON);
        let (good, long, not) = (of(5_000_000_000), of(SOON + 1), Looked::Done(None));
        assert_eq!(pick(&[good.clone(), Looked::NotYet]), Some(Some(0)));
        assert_eq!(pick(&[Looked::NotYet, good.clone()]), None);
        assert_eq!(pick(&[Looked::Long, not.clone(), long.clone(), good.clone(), Looked::NotYet]), Some(Some(3)));
        assert_eq!(pick(&[Looked::Long, not.clone(), long]), Some(None));
        assert_eq!(pick(&[not, Looked::NotYet]), None);
        assert_eq!(pick(&[]), Some(None));
    }

    /// A search of an agent's among `all`, of which nothing is known yet but by `told`.
    fn searched<'a>(told: std::sync::mpsc::Receiver<(usize, Looked)>, all: impl Iterator<Item = &'a Entry>) -> Search {
        let (names, parameters): (Vec<String>, Vec<_>) = all.map(|e| (e.size.clone(), e.parameters)).unzip();
        Search {
            told,
            whose: Agent,
            looked: vec![Looked::NotYet; names.len()],
            names,
            parameters,
            on_the_processor: false,
            over: Default::default(),
            refused: Default::default(),
            late: false,
        }
    }

    /// A Hub that is slow or silent keeps no person waiting: after a while what is known is offered, or it is said that the Hub cannot be read. Where it is slow alone, and nothing is known, it is
    /// waited for.
    #[test]
    fn the_first_question_does_not_wait_for_a_hub_that_says_nothing() {
        let (large, small) = (entry("30b", 30.0), entry("4b", 4.0));
        let known =
            |e: &Entry, b: f64, context| Looked::Done(Some(Offer::of(fits(&e.size, b, context, Card, Some(40.0)), e, 2_000_000_000, Path::new("/models"))));
        let name = |o: Option<Offer>| o.map(|o| o.fits.name);
        let a_while = std::time::Duration::from_millis(300);
        let (tell, told) = std::sync::mpsc::channel();
        let mut search = searched(told, [&large, &small].into_iter());
        // the small one is known, and of the larger one nothing
        tell.send((1, known(&small, 4.0, 32_768))).unwrap();
        let began = std::time::Instant::now();
        assert_eq!(name(search.first(a_while, &|| panic!("the Hub said something")).ok().unwrap()), Some("4b".into()));
        assert!(began.elapsed() >= a_while && search.left_out().is_some());
        // nothing is known
        let mut search = searched(std::sync::mpsc::channel::<(usize, Looked)>().1, [&large].into_iter());
        assert_eq!(name(search.first(a_while, &|| None).ok().unwrap()), None);
        let (tell, told) = std::sync::mpsc::channel();
        let mut search = searched(told, [&large, &small].into_iter());
        assert!(matches!(search.first(a_while, &|| Some("it cannot be read".into())), Err(Stop::Why(w)) if w == "it cannot be read"));
        // the Hub is slow alone
        let late = known(&large, 30.0, 32_768);
        let slow = move || {
            tell.send((0, late.clone())).unwrap();
            None
        };
        assert_eq!(name(search.first(a_while, &slow).ok().unwrap()), Some("30b".into()));
        assert_eq!(search.left_out(), None);
    }

    /// An agent's first pick is the one that is offered with all of them known (`to_offer`), in whatever order they become known, and it waits only for those that may be before it.
    #[test]
    fn an_agents_first_pick_is_the_best_of_all_and_waits_for_none_that_is_smaller() {
        // (40b takes longer than `SOON`, 34b has too little context, and 28b is so close to 30b that its plan may count it the larger)
        let of = |name: &str, billions: f64, context, bytes: u64| (fits(name, billions, context, Card, Some(40.0)), entry(name, billions), bytes);
        let all = [
            of("40b", 40.0, 32_768, SOON + 1),
            of("34b", 34.0, 16_384, 20_000_000_000),
            of("30b", 30.0, 32_768, 18_000_000_000),
            of("28b", 28.7, 32_768, 17_000_000_000),
            of("8b", 8.0, 32_768, 5_000_000_000),
            of("4b", 4.0, 32_768, 2_000_000_000),
        ];
        // (`gone`: one that the Hub does not give)
        let offered = |gone: &str| {
            let there: Vec<_> = all.iter().filter(|x| x.0.name != gone).collect();
            let bytes = |f: &Fits| there.iter().find(|x| x.0.name == f.name).unwrap().2;
            let ranked = there.iter().map(|(f, e, _)| (f.clone(), e)).collect();
            to_offer(ranked, None, &mut |some| Ok(some.into_iter().map(|(f, e)| (f.clone(), e, bytes(&f))).collect())).ok().unwrap()[0].0.name.clone()
        };
        // (the pick, and how many were known by then, where they become known in the order `order`)
        let picked = |order: &[usize], gone: &str| {
            let mut search = searched(std::sync::mpsc::channel().1, all.iter().map(|x| &x.1));
            for (n, i) in order.iter().enumerate() {
                let (f, e, bytes) = &all[*i];
                search.looked[*i] = Looked::Done((f.name != gone).then(|| Offer::of(f.clone(), e, *bytes, Path::new("/models"))));
                if let Some(o) = search.agents_pick() {
                    return (o.fits.name, n + 1);
                }
            }
            panic!("no pick of {order:?}")
        };
        assert_eq!((offered(""), offered("30b")), ("30b".to_string(), "28b".to_string()));
        for first in 0..all.len() {
            for gone in ["", "30b"] {
                let order: Vec<usize> = (0..all.len()).map(|i| (i + first) % all.len()).collect();
                assert_eq!(picked(&order, gone).0, offered(gone), "{order:?}, without {gone:?}");
            }
        }
        // the largest first, as they are looked at: the two small ones are not waited for
        assert_eq!(picked(&[0, 1, 2, 3, 4, 5], ""), ("30b".to_string(), 4));
        // a small one that is known first is not taken before the larger ones are known
        assert_eq!(picked(&[5, 4, 2, 0, 1, 3], ""), ("30b".to_string(), 6));
    }

    /// The sizes of a download are each asked for once and kept; a level of which the Hub said nothing may be small.
    #[test]
    fn a_download_is_long_where_every_level_of_it_is() {
        let of = |sizes: [Size; 2]| {
            let one = |(level, size): (&'static str, Size)| {
                let (tell, told) = std::sync::mpsc::channel();
                tell.send(size).unwrap();
                (level, told, None)
            };
            Sizes(["penguin", "wren"].into_iter().zip(sizes).map(one).collect())
        };
        let soon = |sizes| of(sizes).some(&|n| n <= SOON);
        assert!(soon([Ok(Some(113_000_000_000)), Ok(Some(32_000_000_000))]) && !soon([Ok(Some(113_000_000_000)), Ok(Some(113_000_000_000))]));
        assert!(soon([Ok(Some(113_000_000_000)), Err("no answer".into())]) && !soon([Ok(None), Ok(None)]));
        let mut s = of([Ok(Some(7)), Err("no answer".into())]);
        assert!([s.at("penguin"), s.at("penguin")].into_iter().all(|x| x.ok() == Some(Some(7))));
        assert!(s.at("wren").is_err() && s.at("wren").is_err() && s.at("hummingbird").ok() == Some(None));
    }

    /// A model that all of the computer's memory would not hold at four bits is not planned; one whose parameters nobody says is.
    #[test]
    fn a_model_larger_than_all_the_memory_is_not_looked_at() {
        let has = |cards: u64, beside: u64| Has { cards: cards << 30, one: cards << 30, beside: beside << 30 };
        let glm = entry("5.3-flash", 321.3).parameters;
        assert!(too_large(glm, has(46, 47)) && !too_large(glm, has(46, 160)) && !too_large(None, has(0, 1)));
        let small = entry("3b", 3.7).parameters;
        assert!(!too_large(small, has(0, 8)) && !too_large(small, has(8, 0)));
    }

    /// What a newcomer reads of the first pick, the answers to it, and the others in a list.
    #[test]
    fn the_first_pick_says_its_size_and_its_pace_and_asks_once() {
        let e = Entry { released: Some("2026-12-03".into()), license: Some("apache-2.0".into()), ..entry("35b-a3b", 56.8) };
        let of = |f: Fits, bytes: u64| Offer::of(f, &e, bytes, Path::new("/models"));
        let first = of(Fits { whose: Chat, ..fits("fam:35b-a3b:wren", 56.8, 8192, Experts, Some(64.6)) }, 32_000_000_000);
        assert_eq!(
            said_first(&first),
            "fam:35b-a3b:wren runs well on this computer, about 65 tokens a second, with part of it in the computer's memory.\n\
             It is a download of 32.0 GB into /models, which takes about 43 minutes at 100 Mbps.\n(o/35b-a3b, released 2026-12-03, license apache-2.0)"
        );
        let said = [None, Some(""), Some("Y\n"), Some("n\n"), Some(" No"), Some("m\n"), Some("what?")].map(said_of);
        assert_eq!(said, [Said::No, Said::Yes, Said::Yes, Said::No, Said::No, Said::More, Said::What]);
        let small = of(fits("fam:3b", 3.7, 8192, Processor, None), 7_300_000_000);
        assert_eq!(
            listed(&[first, small]),
            "   1  fam:35b-a3b:wren  32.0 GB  about 65 tokens/s, partly in memory\n   2  fam:3b             7.3 GB  runs, slowly, on the processor"
        );
    }

    /// `glyd ls --all` says of a model whether it fits, at which level and how fast.
    #[test]
    fn a_list_says_how_each_model_runs_here() {
        let v = json!({"level": "linnet", "context": 32_768, "parameters": 8e9, "placement": {"kind": "gpu"}, "tokens_per_second": 41.2, "degrade": {"loads": true, "steps": []}});
        let r = runs_by("fam:8b", &v);
        assert_eq!((r.words.as_str(), &r.json["level"], &r.json["fits"]), ("about 41 tokens/s, at linnet", &json!("linnet"), &json!(true)));
        assert_eq!(runs_by("fam:8b:linnet", &v).words, "about 41 tokens/s");
        assert_eq!(runs_by("fam:8b", &json!({"plan": null, "degrade": {"loads": false}})).words, "does not fit");
    }

    #[test]
    fn the_largest_that_keeps_an_agents_pace_with_room_for_a_history_comes_first() {
        let all = vec![
            fits("small", 3.0, 65_536, Card, Some(90.0)),
            fits("experts", 33.0, 32_768, Experts, Some(64.6)),
            fits("under the pace", 50.0, 65_536, Experts, Some(14.9)),
            fits("middle", 8.0, 65_536, Card, None),
            fits("middle, faster", 8.0, 65_536, Card, Some(80.0)),
            fits("short", 27.0, 16_384, Card, Some(30.0)),
            fits("slow", 70.0, 65_536, Memory, Some(2.0)),
            fits("slower", 90.0, 65_536, Memory, Some(1.0)),
            fits("nobody knows", 95.0, 65_536, Memory, None),
        ];
        let names: Vec<String> = best_first(all).into_iter().map(|f| f.name).collect();
        assert_eq!(names, ["experts", "middle, faster", "middle", "small", "short", "under the pace", "slow", "slower", "nobody knows"]);
        // (where the processor computes, and nothing is known of any one's pace, the smallest is the quickest)
        let all = [("a", 33.0), ("b", 3.7), ("c", 8.8)].map(|(n, b)| fits(n, b, 65_536, Processor, None));
        assert_eq!(best_first(all.to_vec()).into_iter().map(|f| f.name).collect::<Vec<_>>(), ["b", "c", "a"]);
    }

    #[test]
    fn a_plan_says_what_loads_and_where() {
        let plan = |kind: &str, steps: Value| {
            json!({"level": "linnet", "context": 32_768, "parameters": 8e9, "placement": {"kind": kind}, "tokens_per_second": 41.2,
                   "degrade": {"loads": true, "steps": steps}})
        };
        let f = Fits::of(Agent, "fam:8b", &plan("gpu", json!([]))).unwrap();
        assert_eq!(f, fits("fam:8b:linnet", 8.0, 32_768, Card, Some(41.2)));
        assert_eq!((f.grade(), f.where_it_runs().as_str()), (WELL, "on the graphics card, with a chat length of 32,768 tokens"));
        // a lower level than the name's is its own name here; layers in the computer's memory wait for a yes that a service cannot ask for
        assert!(Fits::of(Agent, "fam:8b", &plan("gpu", json!([{"kind": "lower_level", "confirm": true}]))).is_some());
        assert_eq!(Fits::of(Agent, "fam:8b", &plan("dense_in_ram", json!([{"kind": "dense_in_ram", "confirm": true}]))), None);
        // (part of its experts there do not, at an agent's pace)
        for confirm in [false, true] {
            let f = Fits::of(Agent, "fam:8b", &plan("", json!([{"kind": "experts_in_ram", "confirm": confirm, "cost_percent": 48.5}]))).unwrap();
            assert_eq!((f.place, f.grade()), (Experts, WELL));
            assert_eq!(
                f.where_it_runs(),
                "on the graphics card, with part of it in system memory, about 41 tokens a second expected, with a chat length of 32,768 tokens"
            );
        }
        let mut slow = plan("", json!([{"kind": "experts_in_ram", "confirm": true, "cost_percent": 80.0}]));
        slow["tokens_per_second"] = 12.0.into();
        assert_eq!(Fits::of(Agent, "fam:8b", &slow), None);
        // the loader's own plan says where the weights are by their bytes
        let mut loaders = plan("", json!([]));
        loaders["weights_bytes"] = 100.into();
        for (on, place) in [(100, Card), (60, Memory)] {
            loaders["weights_on_gpu_bytes"] = on.into();
            assert_eq!(Fits::of(Agent, "fam:8b:linnet", &loaders).map(|f| (f.name, f.place)), Some(("fam:8b:linnet".into(), place)));
        }
        // (what is not on the card is a table that is read by rows: the model runs on the card; with a layer's matrices beside it, it does not)
        loaders["tables_bytes"] = 40.into();
        for (on, place) in [(60, Card), (59, Memory)] {
            loaders["weights_on_gpu_bytes"] = on.into();
            assert_eq!(Fits::of(Agent, "fam:8b:linnet", &loaders).map(|f| f.place), Some(place), "{on}");
        }
        // with no graphics card the processor computes, at a pace that no plan has a figure for
        let cpu = json!({"level": "penguin", "context": 8192, "parameters": 3.7e9, "placement": {"kind": "cpu"}, "tokens_per_second": null, "degrade": null});
        let f = Fits::of(Chat, "fam:3b", &cpu).unwrap();
        assert_eq!((f.place, f.grade()), (Processor, 0));
        assert_eq!(f.where_it_runs(), "on this computer's processor, which is slow, with a chat length of 8,192 tokens");
        // nothing loads
        assert_eq!(Fits::of(Agent, "fam:8b", &json!({"plan": null, "degrade": {"loads": false}})), None);
        // a chat is well served with less room than an agent's history needs
        let short = json!({"level": "penguin", "context": 8192, "parameters": 8e9, "placement": {"kind": "gpu"}, "tokens_per_second": 41.2});
        assert_eq!([Agent, Chat].map(|w| Fits::of(w, "fam:8b", &short).unwrap().grade()), [2, WELL]);
        assert_eq!((at_level("a:8b", "penguin"), at_level("o/m:wren", "wren")), ("a:8b".into(), "o/m:wren".into()));
    }

    #[test]
    fn a_model_is_looked_at_with_the_context_an_agent_needs_first() {
        let says = |level: &str, context: usize, kind: &str, steps: Value| json!({"level": level, "context": context, "parameters": 8e9, "placement": {"kind": kind}, "tokens_per_second": 60.0, "degrade": {"loads": true, "steps": steps}});
        let short = says("penguin", 8192, "gpu", json!([]));
        let look = |context: Option<usize>, long: Value| {
            let mut asked = Vec::new();
            let f = planned_for(Agent, "fam:8b", context, &mut |_, n| {
                asked.push(n);
                Ok(Some(if n == Some(TIGHT) { long.clone() } else { short.clone() }))
            });
            (f.ok().flatten().map(|f| (f.name, f.context)), asked)
        };
        // a lower level with room for an agent's history is before the lossless one without; its name has the level, so that this is what is loaded
        let kestrel = says("kestrel", TIGHT, "gpu", json!([]));
        assert_eq!(look(None, kestrel.clone()), (Some(("fam:8b:kestrel".into(), TIGHT)), vec![Some(TIGHT)]));
        // where that context has no room on the card, the plan is as it is with none named
        let aside = says("wren", TIGHT, "dense_in_ram", json!([{"kind": "dense_in_ram", "confirm": true}]));
        assert_eq!(look(None, aside), (Some(("fam:8b".into(), 8192)), vec![Some(TIGHT), None]));
        // a context that the person names is the one that is asked for
        assert_eq!(look(Some(16_384), kestrel), (Some(("fam:8b".into(), 8192)), vec![Some(16_384)]));
        // and a chat is looked at with its own
        let mut asked = Vec::new();
        let f = planned_for(Chat, "fam:8b", None, &mut |_, n| {
            asked.push(n);
            Ok(Some(short.clone()))
        });
        assert_eq!((f.ok().flatten().map(|f| f.context), asked), (Some(8192), vec![Some(8192)]));
    }

    /// What is offered is said with the context that it is started with, not with the least that it was looked at with.
    #[test]
    fn an_offer_has_the_context_that_the_model_is_started_with() {
        let look = |whose: Whose, named: Option<usize>, grows: bool| {
            let mut asked = Vec::new();
            let w = Wanted { whose, context: named, flags: Vec::new() };
            let f = Fits { whose, ..fits("moe:30b:wren", 33.0, 32_768, Experts, Some(70.0)) };
            let f = as_started(&w, f, &mut |name, n| {
                assert_eq!(name, "moe:30b:wren");
                asked.push(n);
                let steps = if n > Some(TIGHT) && !grows {
                    json!([{"kind": "dense_in_ram", "confirm": true}])
                } else {
                    json!([{"kind": "experts_in_ram", "confirm": true, "cost_percent": 9.0}])
                };
                Ok(Some(json!({"tokens_per_second": 69.0, "degrade": {"loads": true, "level": "wren", "context": n, "steps": steps}})))
            });
            (f.ok().map(|f| (f.context, f.pace)).unwrap(), asked)
        };
        assert_eq!(look(Agent, None, true), ((65_536, Some(69.0)), vec![Some(TIGHT), Some(65_536)]));
        assert_eq!(look(Agent, None, false).0 .0, TIGHT);
        // (a context that the person named, and a chat's, stay as they are)
        assert_eq!([look(Agent, Some(TIGHT), true), look(Chat, None, true)], [((TIGHT, Some(70.0)), vec![]), ((TIGHT, Some(70.0)), vec![])]);
    }

    /// The line that moves names what is looked at, and which of how many it is.
    #[test]
    fn what_is_looked_at_is_named_and_counted() {
        let counted = AtomicUsize::new(0);
        assert_eq!(nth("looking at how", "a:8b", "runs here", &counted, 2), "looking at how a:8b runs here (1 of 2)");
        assert_eq!(nth("the size of", "b:9b", "", &counted, 2), "the size of b:9b (2 of 2)");
        assert_eq!(nth("the size of", "c:9b", "", &AtomicUsize::new(0), 1), "the size of c:9b");
    }

    #[test]
    fn the_highest_level_that_keeps_an_agents_pace_is_taken() {
        // (what `glyd fit` takes with no level named, and the levels with the pace each has: all with part of the experts in the computer's memory)
        let look = |name: &str, takes: &str, paces: [(&'static str, f64); 3]| {
            let mut asked = Vec::new();
            let f = planned_for(Agent, name, None, &mut |n, context| {
                asked.push(n.to_string());
                let level = crate::levels::split_tag(n).1.unwrap_or_else(|| takes.to_string());
                let pace = paces.iter().find(|(l, _)| *l == level).map(|(_, p)| *p);
                Ok(pace.map(|p| {
                    json!({"level": level, "context": context.unwrap_or(8192), "parameters": 33e9, "tokens_per_second": p,
                           "degrade": {"loads": true, "steps": [{"kind": "experts_in_ram", "confirm": p < 60.0, "cost_percent": 40.0}]}})
                }))
            });
            (f.ok().flatten().map(|f| f.name), asked)
        };
        let fast = [("kestrel", 64.0), ("linnet", 68.0), ("wren", 71.0)];
        assert_eq!(look("moe:30b", "kestrel", fast), (Some("moe:30b:kestrel".into()), vec!["moe:30b".into()]));
        let slow = [("kestrel", 11.0), ("linnet", 13.0), ("wren", 17.0)];
        let all = ["moe:30b", "moe:30b:linnet", "moe:30b:wren"].map(String::from).to_vec();
        assert_eq!(look("moe:30b", "kestrel", slow), (Some("moe:30b:wren".into()), all));
        // a level in the name is the person's
        assert_eq!(look("moe:30b:kestrel", "kestrel", slow), (None, vec!["moe:30b:kestrel".into(); 2]));
        assert_eq!(under("penguin").collect::<Vec<_>>(), ["kestrel", "linnet", "wren"]);
        assert_eq!((under("wren").count(), under("").count()), (0, 0));
    }

    /// On Windows a model whose load would be refused for want of memory for programs is not offered (src/room.rs): a lower level of it that has the room is, and one
    /// the page file grows for needs that much of the disk beside its download.
    #[test]
    fn a_model_that_windows_has_no_memory_for_is_not_offered() {
        let look = |name: &str, short_at: &[&str]| {
            let f = planned_for(Agent, name, None, &mut |n, context| {
                let level = crate::levels::split_tag(n).1.unwrap_or_else(|| "penguin".into());
                let missing = if short_at.contains(&level.as_str()) { 3 * GB } else { 0 };
                Ok(Some(
                    json!({"level": level, "context": context.unwrap_or(8192), "parameters": 27e9, "tokens_per_second": 60.0, "placement": {"kind": "gpu"},
                               "windows_memory": {"grows_bytes": 2 * GB, "missing_bytes": missing}, "degrade": {"loads": true, "steps": []}}),
                ))
            });
            f.ok().flatten().map(|f| (f.name.clone(), f.grade(), f.grows))
        };
        assert_eq!(look("a:27b", &[]), Some(("a:27b".into(), WELL, 2 * GB)));
        assert_eq!(look("a:27b", &["penguin", "kestrel"]), Some(("a:27b:linnet".into(), WELL, 2 * GB)));
        assert_eq!(look("a:27b", &["penguin", "kestrel", "linnet", "wren"]), None);
        // (a level that the name gives is the person's)
        assert_eq!(look("a:27b:kestrel", &["kestrel"]), None);
        let m = catalog();
        let e = &m.families[0].models[0];
        let on = |room: u64| {
            let f = Fits { grows: 2 * GB, ..fits("a:27b", 27.0, 32_768, Card, Some(60.0)) };
            to_offer(vec![(f, e)], Some(room), &mut |some| Ok(some.into_iter().map(|(f, e)| (f, e, 10 * GB)).collect())).ok().unwrap().len()
        };
        assert_eq!((on(12 * GB), on(14 * GB)), (0, 1));
    }

    /// A Mac's plan has no figure of its speed. Where it says that the computer is slow with a model, a lower level is looked at, and a model that is slow at every
    /// level is offered only where no other one runs well: the smallest, as one that this computer can run.
    #[test]
    fn a_mac_is_offered_what_it_is_not_slow_with() {
        let look = |name: &str, parameters: f64, slow_at: &[&str]| {
            let f = planned_for(Chat, name, None, &mut |n, context| {
                let level = crate::levels::split_tag(n).1.unwrap_or_else(|| "penguin".into());
                let slow = slow_at.contains(&level.as_str());
                Ok(Some(json!({"level": level, "context": context.unwrap_or(8192), "parameters": parameters, "tokens_per_second": null,
                               "placement": {"kind": "metal", "slow": slow}, "degrade": {"loads": true, "steps": []}})))
            });
            f.ok().flatten().unwrap()
        };
        let all = ["penguin", "kestrel", "linnet", "wren"];
        let (large, small, quick) = (look("large:27b", 27e9, &all), look("small:3b", 3.7e9, &all), look("small:3b", 3.7e9, &all[..2]));
        assert_eq!((quick.name.as_str(), quick.grade(), quick.place), ("small:3b:linnet", WELL, Card));
        assert_eq!(quick.where_it_runs(), "on the graphics card, with a chat length of 8,192 tokens");
        // (the least slow of a slow one's levels; one that the name gives stays)
        assert_eq!((large.name.as_str(), large.grade(), small.name.as_str(), small.grade()), ("large:27b:wren", 0, "small:3b:wren", 0));
        assert_eq!(look("small:3b:kestrel", 3.7e9, &all).name, "small:3b:kestrel");
        assert!(large.where_it_runs().contains("slow"), "{}", large.where_it_runs());
        let first = |of: Vec<Fits>| best_first(of).swap_remove(0).name;
        assert_eq!(first(vec![look("large:27b", 27e9, &all), quick]), "small:3b:linnet");
        assert_eq!(first(vec![large, small]), "small:3b:wren");
    }

    fn catalog() -> Manifest {
        let m =
            |size: &str, released: &str, more: &str| format!(r#"{{"size": "{size}", "repo": "org/{size}", "released": "{released}", "license": "mit"{more}}}"#);
        let fam = |name: &str, more: &str, models: &[String]| format!(r#"{{"name": "{name}"{more}, "models": [{}]}}"#, models.join(", "));
        let (first, packs) = (r#", "default": true"#, r#", "packs": {"repo": "org/p", "level": "hummingbird", "modes": ["precise"]}"#);
        let text = [
            fam("new", "", &[m("8b", "2026-08-07", first), m("27b", "2026-06-26", ""), m("70b", "2026-06-25", ""), m("moe", "2026-08-01", packs)]),
            fam("asked", "", &[m("9b", "2026-09-01", &format!(r#"{first}, "gated": "manual""#))]),
            fam("old", r#", "legacy": true"#, &[m("9b", "2026-08-01", first)]),
        ];
        Manifest::parse(&format!(r#"{{"version": 1, "updated": "2026-12-01", "families": [{}]}}"#, text.join(", "))).unwrap()
    }

    /// No fixed name: what is offered is recent on the day it is asked for, and anyone may download it.
    #[test]
    fn what_is_offered_is_recent_and_open_to_anyone() {
        let m = catalog();
        let on = |day: &str| may_be_offered(&m, day).into_iter().map(|(n, _)| n).collect::<Vec<_>>();
        assert_eq!(on("2026-12-26"), ["new:8b", "new:27b"]);
        assert_eq!(on("2026-12-27"), ["new:8b"]);
        assert!(on("2027-06-26").is_empty());
        // the repository's own catalog has something to offer for as long as it is kept up, and every offer can be named in full
        for (_, e) in may_be_offered(&Manifest::load(), "2026-12-26") {
            assert!(e.license.is_some() && e.released.is_some(), "{}", e.repo);
        }
    }

    const GB: u64 = 1_000_000_000;

    #[test]
    fn what_comes_within_an_hour_is_offered_before_what_does_not() {
        let m = catalog();
        let e = &m.families[0].models[0];
        let ranked = |of: &[(&str, f64, usize)]| of.iter().map(|(n, b, c)| (fits(n, *b, *c, Card, Some(60.0)), e)).collect::<Vec<_>>();
        let sizes = [("huge", 113 * GB), ("big", 45 * GB), ("small", 7 * GB), ("tiny", 1)];
        let offered = |all: &[(Fits, &'_ Entry)], room: Option<u64>| {
            let mut asked = Vec::new();
            let found = to_offer(all.iter().map(|(f, _)| (f.clone(), e)).collect(), room, &mut |some| {
                asked.push(some.iter().map(|(f, _)| f.name.clone()).collect::<Vec<_>>().join(" "));
                Ok(some.into_iter().filter_map(|(f, e)| sizes.iter().find(|(n, _)| *n == f.name).map(|(_, b)| (f, e, *b))).collect())
            });
            let found = found.ok().unwrap();
            let larger = larger_beside(&found).map(|i| found[i].0.name.clone());
            (found.into_iter().map(|(f, ..)| f.name).collect::<Vec<_>>().join(" "), larger.unwrap_or_default(), asked)
        };
        let well = ranked(&[("huge", 56.0, 32_768), ("no tools", 40.0, 32_768), ("big", 33.0, 32_768), ("small", 3.0, 32_768)]);
        assert_eq!(offered(&well, None), ("big small huge".into(), "huge".into(), vec!["huge no tools big small".into()]));
        // the disk has no room for the largest, which is then not named either; and for the next
        assert_eq!(offered(&well, Some(94 * GB)).0, "big small");
        assert_eq!(offered(&well, Some(20 * GB)).0, "small");
        assert_eq!(offered(&well, Some(1)).0, "");
        // where that one alone runs well, it is offered
        assert_eq!(offered(&ranked(&[("huge", 56.0, 32_768), ("tiny", 1.0, 4_096)]), None), ("huge".into(), "".into(), vec!["huge".into()]));
        // where nothing runs well, the first of the others, and no more of them are looked at
        let rest = ranked(&[("no tools", 9.0, 8_192), ("small", 8.0, 8_192), ("tiny", 1.0, 8_192)]);
        assert_eq!(offered(&rest, None), ("small".into(), "".into(), vec!["".into(), "no tools".into(), "small".into()]));
    }

    /// Where the best one takes a while, a small one is offered beside it, and never a third.
    #[test]
    fn a_long_download_has_a_small_one_beside_it() {
        let m = catalog();
        let e = &m.families[0].models[0];
        let found = |of: &[(&str, u64)]| -> Vec<Found> { of.iter().map(|(n, b)| (fits(n, 9.0, 32_768, Card, Some(60.0)), e, *b)).collect() };
        let beside = |of: &[(&str, u64)], mbit: Option<f64>| {
            let found = found(of);
            small_beside(&found, quick(mbit)).map(|i| found[i].0.name.clone())
        };
        let all = [("big", 18 * GB), ("middle", 12 * GB), ("small", 7 * GB), ("tiny", 3 * GB), ("tinier", 2 * GB)];
        // on 100 Mbit/s: the best of those that are here within five minutes
        assert_eq!((quick(None), beside(&all, None)), (3_750_000_000, Some("tiny".into())));
        // a faster line brings a better one in that time, and one that brings the best itself needs none beside it
        assert_eq!(beside(&all, Some(200.0)), Some("small".into()));
        assert_eq!(beside(&all, Some(500.0)), None);
        // none is here by then: the smallest, where that is half the wait at most
        assert_eq!([9, 10].map(|n| beside(&[("big", 18 * GB), ("small", n * GB)], None)), [Some("small".into()), None]);
        assert_eq!((beside(&all[..1], None), beside(&[], None)), (None, None));
        // where there is one, no larger one is named
        let of = |mbit| offer_of(found(&[("big", 18 * GB), ("tiny", 3 * GB), ("huge", 113 * GB)]), mbit, Path::new("/m")).unwrap();
        assert!(matches!(&of(None).beside, Beside::Small(o) if o.fits.name == "tiny"));
        assert!(matches!(of(Some(1000.0)).beside, Beside::Nothing), "the largest has no more parameters here");
        assert!(offer_of(Vec::new(), None, Path::new("/m")).is_none());
    }

    #[test]
    fn a_pack_that_comes_within_an_hour_is_before_a_release_that_does_not() {
        let had = |level: &str, whole: Option<u64>, packs: [(&'static str, u64); 1], wrens: f64| {
            let f = fits(&format!("moe:30b:{level}"), 33.0, 32_768, Experts, Some(64.6));
            let mut asked = Vec::new();
            let got = best_had(
                f,
                "moe:30b",
                32_768,
                &mut |_| Ok(whole),
                &mut |l| {
                    asked.push(l.to_string());
                    Ok(packs.iter().find(|(p, _)| *p == l).map(|(_, n)| *n))
                },
                &mut |n, context| {
                    let level = crate::levels::split_tag(n).1;
                    Ok(Some(
                        json!({"level": level, "context": context, "parameters": 33e9, "tokens_per_second": wrens, "weights_bytes": 1, "weights_on_gpu_bytes": 1,
                                   "degrade": {"loads": true, "steps": []}}),
                    ))
                },
            );
            (got.ok().flatten().map(|(f, n)| (f.name, n)), asked)
        };
        // its own level comes in time (a pack of it, or a small release): nothing else is looked at
        assert_eq!(had("kestrel", Some(26 * GB), [("wren", 18 * GB)], 71.0), (Some(("moe:30b:kestrel".into(), 26 * GB)), vec![]));
        assert_eq!(had("kestrel", Some(66 * GB), [("wren", 18 * GB)], 71.0), (Some(("moe:30b:wren".into(), 18 * GB)), vec!["linnet".into(), "wren".into()]));
        // no such pack in time, or one an agent does not work well on: the release
        for (n, wrens) in [(46, 71.0), (18, 12.0)] {
            assert_eq!(had("kestrel", Some(66 * GB), [("wren", n * GB)], wrens).0, Some(("moe:30b:kestrel".into(), 66 * GB)));
        }
        assert_eq!(had("kestrel", None, [("wren", 18 * GB)], 71.0), (None, vec![]));
    }

    fn offered(name: &str, context: usize, bytes: u64, mbit: Option<f64>, beside: Beside) -> Offer {
        Offer {
            fits: fits(name, 8.0, context, Card, None),
            repo: "org/8b".into(),
            released: "2026-08-07".into(),
            license: Some("apache-2.0".into()),
            bytes,
            into: "~/.cache/huggingface/hub".into(),
            mbit,
            beside,
        }
    }

    #[test]
    fn the_question_says_what_is_downloaded_and_how_long_it_takes() {
        let o = |context, bytes, beside| offered("new:8b:linnet", context, bytes, None, beside);
        let words =
            "The largest recent model of Glyd's catalog that this computer runs well and has room for, with a download of 45.0 GB at most, is new:8b:linnet \
                     (org/8b, released 2026-08-07, license apache-2.0): on the graphics card, with a chat length of 65,536 tokens.\nIt is a download of 6.4 GB into \
                     ~/.cache/huggingface/hub, which takes about 9 minutes at 100 Mbps.";
        assert_eq!(o(65_536, 6_400_000_000, Beside::Nothing).words(), words);
        let mut larger = o(65_536, 6_400_000_000, Beside::Larger("huge:56b:kestrel".into(), 113_700_000_000));
        assert_eq!(larger.words(), format!("{words}\nglyd code huge:56b:kestrel is larger: a download of 113.7 GB, about 2.5 hours."));
        larger.fits.whose = Chat;
        assert!(larger.words().contains("\nglyd run huge:56b:kestrel is larger"));
        assert!(o(65_536, SOON + 1, Beside::Nothing)
            .words()
            .starts_with("The largest recent model of Glyd's catalog that this computer runs well and has room for is new:8b:linnet"));
        assert!(o(8_192, 1, Beside::Nothing).words().starts_with("A recent model of Glyd's catalog that this computer can run is new:8b:linnet"));
        // the time is this connection's where that was looked at
        assert!(offered("a:8b", 65_536, 6_400_000_000, Some(400.0), Beside::Nothing).words().ends_with(", which takes about 3 minutes on this connection."));
        assert_eq!([1, 700_000_000, SOON, 80_000_000_000].map(|b| how_long(b, LINE)), ["a minute", "a minute", "60 minutes", "1.8 hours"]);
    }

    /// Two models with both sizes and both times, and one key for the first.
    #[test]
    fn of_two_models_enter_takes_the_first() {
        let small = offered("small:3b", 65_536, 3 * GB, Some(200.0), Beside::Nothing);
        let two = offered("big:30b:wren", 65_536, 18 * GB, Some(200.0), Beside::Small(Box::new(small)));
        assert_eq!(
            two.words(),
            "Two recent models of Glyd's catalog that this computer runs well and has room for, in ~/.cache/huggingface/hub:\n  \
             1  big:30b:wren: the larger one, a download of 18.0 GB, about 12 minutes on this connection.\n     org/8b, released 2026-08-07, license apache-2.0. \
             It runs on the graphics card, with a chat length of 65,536 tokens.\n  2  small:3b: a small one that is ready sooner, a download of 3.0 GB, about 2 minutes on \
             this connection.\n     org/8b, released 2026-08-07, license apache-2.0. It runs on the graphics card, with a chat length of 65,536 tokens."
        );
        assert_eq!(two.question(), "Which one is downloaded? 1, 2, or n for neither [1] ");
        let takes = |o: &Offer, said: &str| o.taken(Some(said)).map(|n| n.unwrap_or_default());
        assert_eq!(
            ["\n", "1\n", "yes\n", "2\n", " 2 "].map(|l| takes(&two, l).unwrap()),
            ["big:30b:wren", "big:30b:wren", "big:30b:wren", "small:3b", "small:3b"]
        );
        assert_eq!(["n\n", "no", "N"].map(|l| takes(&two, l).unwrap()), ["", "", ""]);
        assert_eq!([takes(&two, "3").is_err(), takes(&two, "small").is_err(), two.taken(None) == Ok(None)], [true; 3]);
        // one alone is a yes or a no
        let one = offered("a:8b", 65_536, GB, None, Beside::Nothing);
        assert_eq!((one.question(), takes(&one, "\n").unwrap(), takes(&one, "n").unwrap()), ("Download it now? [Y/n] ", "a:8b".into(), String::new()));
        assert_eq!(one.taken(None), Ok(None));
    }

    /// The plans of several models are made beside one another, all but the first: it says what the graphics card has free.
    #[test]
    fn what_comes_of_several_is_in_their_order() {
        let all: Vec<u64> = (0..20).collect();
        let (on, most) = (AtomicU64::new(0), AtomicU64::new(0));
        let got = a_few_at_once(&all, &|n| {
            most.fetch_max(on.fetch_add(1, Relaxed) + 1, Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(30 - n));
            on.fetch_sub(1, Relaxed);
            Ok((n % 2 == 0).then_some(*n))
        });
        assert_eq!(got.ok().unwrap(), (0..20).step_by(2).collect::<Vec<_>>());
        assert!((2..=6).contains(&most.load(Relaxed)));
        let stops = a_few_at_once(&all, &|n| if *n == 7 { Err(Stop::Why("no".into())) } else { Ok(Some(*n)) });
        assert!(matches!(stops, Err(Stop::Why(w)) if w == "no"));
        assert!(matches!(a_few_at_once(&all[..0], &|n| Ok(Some(*n))), Ok(v) if v.is_empty()));
    }

    /// What other programs have here is offered with whose it is, and is opened by the word that the command takes for it, at the level of its plan.
    #[test]
    fn a_model_of_another_program_is_offered_by_its_name() {
        let theirs =
            |name: &str, program, word: &str| Theirs { name: name.into(), by: crate::models::KeptBy { program, word: word.into() }, bytes: 5_200_000_000 };
        let file = theirs("Small-Q4_K_M.gguf", "LM Studio", "/lm/maker/Small/Small-Q4_K_M.gguf");
        let at = |t: &Theirs, level: &str| Fits { name: format!("{}{level}", t.by.word), ..fits("", 8.0, 65_536, Place::Card, Some(61.0)) };
        assert_eq!(file.model(Whose::Agent, &at(&file, "")), Model::Name("Small-Q4_K_M.gguf".into()));
        assert_eq!(file.model(Whose::Agent, &at(&file, ":wren")), Model::Name("Small-Q4_K_M.gguf:wren".into()));
        if cfg!(unix) {
            assert_eq!(file.model(Whose::Chat, &at(&file, "")), Model::At("/lm/maker/Small/Small-Q4_K_M.gguf".into()));
        }
        let ollamas = theirs("ollama:small:latest", "Ollama", "ollama:small:latest");
        for whose in [Whose::Agent, Whose::Chat] {
            assert_eq!(ollamas.model(whose, &at(&ollamas, "")), Model::Name("ollama:small:latest".into()));
        }
        let ready = |t: &Theirs| Ready::new(t.model(Whose::Agent, &at(t, "")), &t.name, &format!("{}, 5.2 GB", t.by.program), &at(t, ""));
        assert_eq!(
            on_this_computer(&[ready(&ollamas), ready(&file)]),
            "   1  ollama:small:latest  Ollama, 5.2 GB     about 61 tokens/s\n   2  Small-Q4_K_M.gguf    LM Studio, 5.2 GB  about 61 tokens/s"
        );
    }

    #[test]
    fn the_last_model_is_opened_while_it_is_here() {
        let here = ["a:8b".to_string(), "b:wren".into()];
        let (no, name) = (|_: &str| false, |n: &str| Some(Model::Name(n.into())));
        assert_eq!(last(Some("a:8b\n".into()), &here, &no), name("a:8b"));
        assert_eq!(last(Some("mine".into()), &here, &|l| l == "mine"), name("mine"));
        for gone in [None, Some(""), Some("c:9b")] {
            assert_eq!(last(gone.map(str::to_string), &here, &no), None);
        }
        // a path is one only where it is whole
        let at = std::env::temp_dir();
        assert_eq!(last(Some(at.display().to_string()), &here, &no), Some(Model::At(at.clone())));
        assert_eq!([at.join("gone-from-here").to_str().unwrap(), "./", "src"].map(|l| last(Some(l.into()), &here, &no)), [None, None, None]);
        assert_eq!(["", " 2\n", "3", "0", "b"].map(|l| line_of(l, 2)), [Some(0), Some(1), None, None, None]);
    }
}
