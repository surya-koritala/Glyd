//! The model of `glyd code` and of `glyd run` where the person names none: the one of the last time; else one of those on this computer, by what `glyd fit` says of
//! each; and where none of them will do, the largest recent one of the catalog's that runs well here and comes within an hour, with a small one beside it where that
//! takes a while. Its download begins only when the person says yes. One rule and one set of words for both commands: what they need of a model is in `Whose`.

use super::{answered, calls_tools_in, given_by, plan_for, says_yes, takes, unless_stopped, Model, Stop, TIGHT};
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

    /// `model` is the one that the next command with no name opens on.
    pub(crate) fn remember(self, model: &str) {
        let _ = std::fs::write(self.last_in(), model);
    }

    /// The models of this computer that can do its work, by the names a service lists them under.
    pub(super) fn here(self, cache: &Path) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for l in crate::models::scan(cache, &Manifest::load()) {
            let id = crate::service::local_id(&l);
            if !out.contains(&id) && files_of(cache, &l.repo).is_some_and(|dir| self.can(&dir)) {
                out.push(id);
            }
        }
        out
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
        let (all, on) = (v["weights_bytes"].as_u64(), v["weights_on_gpu_bytes"].as_u64());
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
        let pace = self.pace.map_or(String::new(), |p| format!(", about {p:.0} tokens a second planned"));
        let place = match self.place {
            Place::Card if self.slow => "on the graphics card, which is slow with a model of this size".to_string(),
            Place::Card => "on the graphics card".to_string(),
            Place::Experts => format!("on the graphics card, with part of its experts in the computer's memory{pace}"),
            Place::Memory => format!("in the computer's memory, in part or whole, which is slower{pace}"),
            Place::Processor => format!("on this computer's processor, which is slow{pace}"),
        };
        format!("{place}, with a context of {} tokens", self.context)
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
            None => format!("about {} at {LINE:.0} Mbit/s", how_long(self.bytes, LINE)),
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
    let (repo, whose) = (|| e.repo.clone(), w.whose);
    let mut at = |level: &str| {
        let (repo, level) = (repo(), level.to_string());
        Ok(unless_stopped(move || on_the_hub(whose, &repo, &level))??)
    };
    let mut pack = |level: &str| {
        let (repo, level) = (repo(), level.to_string());
        Ok(unless_stopped(move || pack_on_the_hub(&repo, &level))??)
    };
    let name = crate::levels::split_tag(&fits.name).0.to_string();
    best_had(fits, &name, w.context.unwrap_or(whose.least()), &mut at, &mut pack, &mut |name, n| plan_for(w, name, n, false, room))
}

/// The bytes that are not here yet of the pack of `repo` at `level` that is ready to be downloaded. None: there is none.
fn pack_on_the_hub(repo: &str, level: &str) -> Result<Option<u64>, String> {
    let pack = crate::store::packed_plan_on(crate::hub::Hub::from_env(), &crate::levels::packed_repo(repo, level), level).map_err(|r| r.what)?;
    Ok(pack.map(|(hub, remote, wanted)| hub.missing(&remote, &wanted)))
}

/// The bytes of the model `repo` at `level` that are not here yet, as the Hub has it. None: it cannot do the work of `whose` it would be.
pub(super) fn on_the_hub(whose: Whose, repo: &str, level: &str) -> Result<Option<u64>, String> {
    let hub = crate::hub::Hub::from_env();
    let dir = std::env::temp_dir().join(format!("glyd-code-{}", crate::service::random_hex(8)));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for f in ["config.json", "tokenizer_config.json", "chat_template.jinja"] {
        if let Ok(text) = hub.text(repo, "main", f) {
            let _ = std::fs::write(dir.join(f), text);
        }
    }
    let can = whose.can(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    if !can {
        return Ok(None);
    }
    let (hub, remote, wanted, _) = crate::service::pull_plan(&|| Ok(crate::hub::Hub::from_env()), repo, Some(level)).map_err(|(_, why)| why)?;
    Ok(Some(hub.missing(&remote, &wanted)))
}

/// What this connection brings of the model `repo` at `level`, in Mbit a second: a few seconds of its largest file, kept nowhere. None: nothing came of it.
fn measured(repo: &str, level: &str) -> Option<f64> {
    let (hub, remote, wanted, _) = crate::service::pull_plan(&|| Ok(crate::hub::Hub::from_env()), repo, Some(level)).ok()?;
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
    let (fits, room) = planned_side_by_side(w, &all, false, room, &|(name, _)| name, &|fits, (_, e)| seen(fits, e))?;
    let mut best: Vec<(Fits, &Entry)> = fits.into_iter().map(|(f, (_, e))| (f, *e)).collect();
    best.sort_by(|a, b| better(&a.0, &b.0));
    Ok((best, room))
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

/// How each of `all` runs here by its `name`, of those that load, a few looked at at once, and the bytes of the graphics card's memory they were planned for. The
/// first is looked at alone: it says what is free there, and the others plan with that and not with what is left beside one another. (`here`, `room`: as `plan_for`'s; `seen` is told of each that loads as soon as it is known.)
fn planned_side_by_side<'t, T: Sync>(
    w: &Wanted,
    all: &'t [T],
    here: bool,
    room: Option<u64>,
    name: &(dyn Fn(&T) -> &str + Sync),
    seen: &(dyn Fn(&Fits, &T) + Sync),
) -> Result<(Vec<(Fits, &'t T)>, Option<u64>), Stop> {
    let free = AtomicU64::new(0);
    let (looked, moving) = (AtomicUsize::new(0), Moving::start("looking at what this computer has"));
    let look = |t: &'t T, room: Option<u64>| {
        moving.say(&nth("looking at how", name(t), "runs here", &looked, all.len()));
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
    let (repo, level) = (e.repo.clone(), first.level());
    moving.say("seeing how fast this connection is");
    let mbit = if asks { unless_stopped(move || measured(&repo, &level))? } else { None };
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

/// `f` with the context it is started with: an agent's server takes a longer one than the least where that costs nothing else (`given_by`).
fn as_started(w: &Wanted, f: Fits, plan: Plans) -> Result<Fits, Stop> {
    if w.whose == Whose::Chat || w.context.is_some() || f.grade() != WELL {
        return Ok(f);
    }
    let start = given_by(&mut |n| plan(&f.name, n.or(Some(f.context))))?;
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

/// One of `fits` (the best first), as the person says.
fn one_of(whose: Whose, fits: Vec<Fits>) -> Result<String, Stop> {
    eprintln!("No model runs here yet. These are on this computer:");
    let wide = fits.iter().map(|f| f.name.len()).max().unwrap_or(0);
    for (i, f) in fits.iter().enumerate() {
        eprintln!("  {:>2}  {:<wide$}  {}", i + 1, f.name, f.where_it_runs());
    }
    loop {
        eprint!("Which one? [1] ");
        let Some(said) = answered()? else { return Err(Stop::Why(format!("no model was chosen: name one, as in {} NAME", whose.command()))) };
        match line_of(&said, fits.len()) {
            Some(i) => return Ok(fits[i].name.clone()),
            None => eprintln!("A number from 1 to {}, or Enter for the first.", fits.len()),
        }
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
            || crate::service::spec_of(l, &manifest, &crate::models::scan(cache, &manifest)).is_ok()
    };
    if let Some(l) = last(std::fs::read_to_string(whose.last_in()).ok(), &here, &made) {
        note(format!("{} is opened, the model of the last time (another one: {command} NAME)", l.word()));
        return Ok(l);
    }
    if !here.is_empty() {
        note("looking at what this computer runs of the models that are here".into());
    }
    let (fits, _) = planned_side_by_side(w, &here, true, None, &|name| name, &|_, _| {})?;
    let fits = best_first(fits.into_iter().map(|(f, _)| f).collect());
    match fits.first() {
        Some(first) if fits.len() == 1 || !asks => {
            note(format!("{} is opened, {}", first.name, if fits.len() == 1 { "the one on this computer" } else { "the best of those here" }));
            return Ok(Model::Name(first.name.clone()));
        }
        Some(_) => return one_of(whose, fits).map(Model::Name),
        None => {}
    }
    let kind = whose.kind();
    let none = if here.is_empty() { format!("no {kind} is on this computer") } else { format!("no {kind} of those here fits this computer") };
    if let Some(by) = crate::net::offline() {
        return Err(Stop::Why(format!("{none}, and nothing is downloaded offline ({by})")));
    }
    note(format!("{none}: looking for one that it runs"));
    let Some(o) = offer(w, cache, asks)? else {
        return Err(Stop::Why(format!(
            "{none}, and none of the catalog's recent ones fits it with room on the disk for its download (glyd ls --all lists them)"
        )));
    };
    eprintln!("{}", o.words());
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
        assert_eq!((f.grade(), f.where_it_runs().as_str()), (WELL, "on the graphics card, with a context of 32768 tokens"));
        // a lower level than the name's is its own name here; layers in the computer's memory wait for a yes that a service cannot ask for
        assert!(Fits::of(Agent, "fam:8b", &plan("gpu", json!([{"kind": "lower_level", "confirm": true}]))).is_some());
        assert_eq!(Fits::of(Agent, "fam:8b", &plan("dense_in_ram", json!([{"kind": "dense_in_ram", "confirm": true}]))), None);
        // (part of its experts there do not, at an agent's pace)
        for confirm in [false, true] {
            let f = Fits::of(Agent, "fam:8b", &plan("", json!([{"kind": "experts_in_ram", "confirm": confirm, "cost_percent": 48.5}]))).unwrap();
            assert_eq!((f.place, f.grade()), (Experts, WELL));
            assert_eq!(
                f.where_it_runs(),
                "on the graphics card, with part of its experts in the computer's memory, about 41 tokens a second planned, with a context of 32768 tokens"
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
        // with no graphics card the processor computes, at a pace that no plan has a figure for
        let cpu = json!({"level": "penguin", "context": 8192, "parameters": 3.7e9, "placement": {"kind": "cpu"}, "tokens_per_second": null, "degrade": null});
        let f = Fits::of(Chat, "fam:3b", &cpu).unwrap();
        assert_eq!((f.place, f.grade()), (Processor, 0));
        assert_eq!(f.where_it_runs(), "on this computer's processor, which is slow, with a context of 8192 tokens");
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
        assert_eq!(quick.where_it_runs(), "on the graphics card, with a context of 8192 tokens");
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
                     (org/8b, released 2026-08-07, license apache-2.0): on the graphics card, with a context of 65536 tokens.\nIt is a download of 6.4 GB into \
                     ~/.cache/huggingface/hub, which takes about 9 minutes at 100 Mbit/s.";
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
             It runs on the graphics card, with a context of 65536 tokens.\n  2  small:3b: a small one that is ready sooner, a download of 3.0 GB, about 2 minutes on \
             this connection.\n     org/8b, released 2026-08-07, license apache-2.0. It runs on the graphics card, with a context of 65536 tokens."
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
