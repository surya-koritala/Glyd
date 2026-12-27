//! The model `glyd code` works on where the person names none and none runs: the one it worked on last; else one of those on this computer, by what `glyd fit`
//! says of each; and where none of them will do, the largest recent one of the catalog's that runs well here and comes within an hour, which begins only
//! when the person says yes.

use super::{agents_plan, answered, calls_tools_in, says_yes, takes, to_choose_from, unless_stopped, Model, Stop, TIGHT};
use crate::models::{Entry, Manifest};
use crate::plan::AGENT_PACE;
use serde_json::Value;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

/// Where the model of the last `glyd code` is kept, among this account's own files.
fn last_in() -> PathBuf {
    crate::service::state_dir().join("code.model")
}

/// `model` is the one the next `glyd code` opens on, where it names none.
pub(super) fn remember(model: &str) {
    let _ = std::fs::write(last_in(), model);
}

/// The model worked on last, where it is here still: a folder or a file by its whole path; else a name, one of `here` or one that `other` finds.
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
    parameters: f64,
    context: usize,
    place: Place,
    /// Tokens a second, where the planner has a figure for it.
    pace: Option<f64>,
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
}

impl Fits {
    /// `v`: `glyd fit NAME --json`. None: it does not load, or only with a yes to more than was asked for.
    pub(super) fn of(name: &str, v: &Value) -> Option<Fits> {
        let level = v["level"].as_str()?;
        let ladder = &v["degrade"];
        // (a lower level is no step where it is asked for by its name, which is what the name given here does)
        let steps = || ladder["steps"].as_array().into_iter().flatten();
        let step = |kind: &str| steps().any(|s| s["kind"] == kind);
        if ladder["loads"] == false || steps().any(|s| s["kind"].as_str().is_some_and(|k| k.ends_with("_in_ram")) && !takes(v, s)) {
            return None;
        }
        let kind = v["placement"]["kind"].as_str().unwrap_or("");
        let (all, on) = (v["weights_bytes"].as_u64(), v["weights_on_gpu_bytes"].as_u64());
        let place = match () {
            _ if step("experts_in_ram") && !step("dense_in_ram") => Place::Experts,
            _ if matches!(kind, "gpu" | "split" | "metal") || on.is_some() && on >= all => Place::Card,
            _ => Place::Memory,
        };
        Some(Fits {
            name: at_level(name, level),
            parameters: v["parameters"].as_f64().unwrap_or(0.0),
            context: v["context"].as_u64()? as usize,
            place,
            pace: v["tokens_per_second"].as_f64(),
        })
    }

    /// How well an agent works on it: 3 at an agent's pace (`AGENT_PACE`) with room for its history, wherever its weights are; then what a person can work with, 2 whole
    /// on the graphics card and 1 elsewhere; 0 below that.
    pub(super) fn grade(&self) -> u8 {
        // (a model whole on the card that the planner has no figure for is quick enough)
        let from = |least: f64| self.pace.map_or(self.place == Place::Card, |p| p >= least);
        let usable = from(crate::choose::MIN_TOK_S) && self.context >= crate::choose::MIN_CONTEXT;
        match () {
            _ if from(AGENT_PACE) && self.context >= TIGHT => WELL,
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
            Place::Card => "on the graphics card".to_string(),
            Place::Experts => format!("on the graphics card, with part of its experts in the computer's memory{pace}"),
            Place::Memory => format!("in the computer's memory, in part or whole, which is slower{pace}"),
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

/// `name` as an agent has it on this computer, by `plan`. Where the person names no context, the one that an agent needs is asked for first, at the highest level
/// that keeps an agent's pace with it: with none named a plan keeps a higher level and is content with a context too short for an agent.
fn for_agent(name: &str, context: Option<usize>, plan: Plans) -> Result<Option<Fits>, Stop> {
    let well = |name: &str, v: &Value| Fits::of(name, v).filter(|f| f.grade() == WELL);
    if context.is_none() {
        if let Some(v) = plan(name, Some(TIGHT))? {
            if let Some(f) = well(name, &v) {
                return Ok(Some(f));
            }
            // (a lower level has more of its experts on the card. One that the name gives is the person's, and a plan of whole layers in the computer's memory is
            // made only where no level is whole on the card)
            let steps = v["degrade"]["steps"].as_array().is_some_and(|l| l.iter().any(|s| s["kind"] == "experts_in_ram"));
            let level = v["level"].as_str().filter(|_| steps && crate::levels::split_tag(name).1.is_none()).unwrap_or("");
            for l in under(level) {
                let name = format!("{name}:{l}");
                if let Some(f) = plan(&name, Some(TIGHT))?.and_then(|v| well(&name, &v)) {
                    return Ok(Some(f));
                }
            }
        }
    }
    Ok(plan(name, context)?.and_then(|v| Fits::of(name, &v)))
}

/// `name` with `level`, which a name at the lossless level goes without.
fn at_level(name: &str, level: &str) -> String {
    match crate::levels::split_tag(name).1 {
        None if level != "penguin" => format!("{name}:{level}"),
        _ => name.to_string(),
    }
}

/// Which of the two is better for an agent: by the grade, then the larger, then the faster; below the last grade the faster alone.
fn better(a: &Fits, b: &Fits) -> std::cmp::Ordering {
    let key = |f: &Fits| (f.grade(), if f.grade() == 0 { 0.0 } else { f.parameters }, f.pace.unwrap_or(0.0));
    let ((ga, sa, pa), (gb, sb, pb)) = (key(a), key(b));
    gb.cmp(&ga).then(sb.total_cmp(&sa)).then(pb.total_cmp(&pa))
}

/// The best for an agent first.
fn best_first(mut all: Vec<Fits>) -> Vec<Fits> {
    all.sort_by(better);
    all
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
    /// A larger one that runs here as well, by its name, with a download that takes longer than `SOON`.
    larger: Option<(String, u64)>,
}

/// The line a download's time is told for, in Mbit a second.
pub(super) const LINE: f64 = 100.0;

/// The largest download that is offered before a smaller model: what comes in an hour over a line of 100 Mbit/s (`LINE`). A person who only wants to try an agent
/// waits an hour for it; a larger model is named beside it, for who waits longer.
const SOON: u64 = 45_000_000_000;

impl Offer {
    pub(super) fn of(fits: Fits, e: &Entry, bytes: u64, cache: &Path) -> Offer {
        let released = e.released.clone().unwrap_or_default();
        Offer { fits, repo: e.repo.clone(), released, license: e.license.clone(), bytes, into: crate::os::tilde(cache), larger: None }
    }

    fn words(&self) -> String {
        let license = self.license.as_deref().map_or(String::new(), |l| format!(", license {l}"));
        let best = match self.fits.grade() == WELL {
            true if self.bytes <= SOON => {
                "The largest recent model of Glyd's catalog that this computer runs well and has room for, with a download of an hour at most,"
            }
            true => "The largest recent model of Glyd's catalog that this computer runs well and has room for",
            false => "A recent model of Glyd's catalog that this computer can run",
        };
        let larger = self.larger.as_ref().map_or(String::new(), |(name, bytes)| {
            format!("\nglyd code {name} is larger: a download of {}, about {}.", crate::ui::gb(*bytes), how_long(*bytes, LINE))
        });
        format!(
            "{best} is {} ({}, released {}{license}): {}.\nIt is a download of {} into {}, which takes about {} at 100 Mbit/s.{larger}",
            self.fits.name,
            self.repo,
            self.released,
            self.fits.where_it_runs(),
            crate::ui::gb(self.bytes),
            self.into,
            how_long(self.bytes, LINE)
        )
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

/// The one of `ranked` to offer, and a larger one that takes longer than `SOON` to come. Each calls tools, and the disk has room for it. Of those an agent works
/// well on, one that comes within `SOON` is before one that does not, then the better (`better`); where there is none, the first of the rest. (`looks`: what the
/// Hub says of one, and at which level it is best had; `room`: the free bytes, where they can be told.)
fn to_offer<'m>(
    ranked: Vec<(Fits, &'m Entry)>,
    room: Option<u64>,
    looks: &mut dyn FnMut(Fits, &Entry) -> Result<Option<(Fits, u64)>, Stop>,
) -> Result<Option<(Found<'m>, Option<Found<'m>>)>, Stop> {
    let (well, rest): (Vec<_>, Vec<_>) = ranked.into_iter().partition(|(f, _)| f.grade() == WELL);
    let mut found: Vec<Found> = Vec::new();
    for (fits, e) in well {
        found.extend(looks(fits, e)?.filter(|(_, bytes)| goes_on(room, *bytes)).map(|(f, bytes)| (f, e, bytes)));
    }
    found.sort_by(|a, b| (a.2 > SOON).cmp(&(b.2 > SOON)).then(better(&a.0, &b.0)));
    let mut found = found.into_iter();
    if let Some(first) = found.next() {
        let larger = found.find(|f| first.2 <= SOON && f.2 > SOON && f.0.parameters > first.0.parameters);
        return Ok(Some((first, larger)));
    }
    for (fits, e) in rest {
        if let Some((f, bytes)) = looks(fits, e)?.filter(|(_, bytes)| goes_on(room, *bytes)) {
            return Ok(Some(((f, e, bytes), None)));
        }
    }
    Ok(None)
}

/// `fits`, a model of the catalog by the name `name`, at the level it is best had at, with the bytes of it that are not here yet: at its own, the highest an agent
/// works well at, unless that takes longer than `SOON` and there is a pack of a lower one that does not, on which an agent works as well with `context` tokens.
/// (`at`: the bytes at a level, None for a model that calls no tools; `pack`: those of a pack that is ready, None where there is none.)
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
            if let Some(f) = plan(&name, Some(context))?.and_then(|v| Fits::of(&name, &v)).filter(|f| f.grade() == WELL) {
                return Ok(Some((f, less)));
            }
        }
    }
    Ok(Some((fits, bytes)))
}

/// `best_had` by what the Hub has and by the plans for `room` bytes of the graphics card's memory (None: what is free).
pub(super) fn as_downloaded(fits: Fits, e: &Entry, context: Option<usize>, room: Option<u64>) -> Result<Option<(Fits, u64)>, Stop> {
    let repo = || e.repo.clone();
    let mut at = |level: &str| {
        let (repo, level) = (repo(), level.to_string());
        Ok(unless_stopped(move || on_the_hub(&repo, &level))??)
    };
    let mut pack = |level: &str| {
        let (repo, level) = (repo(), level.to_string());
        Ok(unless_stopped(move || pack_on_the_hub(&repo, &level))??)
    };
    let name = crate::levels::split_tag(&fits.name).0.to_string();
    best_had(fits, &name, context.unwrap_or(TIGHT), &mut at, &mut pack, &mut |name, n| agents_plan(name, n, false, room))
}

/// The bytes that are not here yet of the pack of `repo` at `level` that is ready to be downloaded. None: there is none.
fn pack_on_the_hub(repo: &str, level: &str) -> Result<Option<u64>, String> {
    let pack = crate::store::packed_plan_on(crate::hub::Hub::from_env(), &crate::levels::packed_repo(repo, level), level).map_err(|r| r.what)?;
    Ok(pack.map(|(hub, remote, wanted)| hub.missing(&remote, &wanted)))
}

/// Whether the model `repo` calls tools, and the bytes of it at `level` that are not here yet, as the Hub has it. None: it calls none.
pub(super) fn on_the_hub(repo: &str, level: &str) -> Result<Option<u64>, String> {
    let hub = crate::hub::Hub::from_env();
    let dir = std::env::temp_dir().join(format!("glyd-code-{}", crate::service::random_hex(8)));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for f in ["config.json", "tokenizer_config.json", "chat_template.jinja"] {
        if let Ok(text) = hub.text(repo, "main", f) {
            let _ = std::fs::write(dir.join(f), text);
        }
    }
    let calls = calls_tools_in(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    if !calls {
        return Ok(None);
    }
    let (hub, remote, wanted, _) = crate::service::pull_plan(&|| Ok(crate::hub::Hub::from_env()), repo, Some(level)).map_err(|(_, why)| why)?;
    Ok(Some(hub.missing(&remote, &wanted)))
}

/// The catalog's models that may be offered and load here, the best for an agent first. (`room`: the bytes of the graphics card's memory they may have; None: what
/// is free.)
pub(super) fn ranked(manifest: &Manifest, context: Option<usize>, room: Option<u64>) -> Result<Vec<(Fits, &Entry)>, Stop> {
    let mut fits = Vec::new();
    for (name, e) in may_be_offered(manifest, &crate::models::today()) {
        fits.extend(for_agent(&name, context, &mut |name, n| agents_plan(name, n, false, room))?.map(|f| (f, e)));
    }
    let best = best_first(fits.iter().map(|(f, _)| f.clone()).collect());
    Ok(best.into_iter().filter_map(|f| fits.iter().find(|(g, _)| *g == f).map(|(_, e)| (f, *e))).collect())
}

/// The bytes the disk of the models' folder `cache` has free, where they can be told. (The folder may not be there yet: the nearest above it that is.)
pub(super) fn room_on_the_disk(cache: &Path) -> Option<u64> {
    cache.ancestors().find(|p| p.is_dir()).and_then(crate::hub::disk_free)
}

/// The model of the catalog for this computer.
fn offer(context: Option<usize>, cache: &Path) -> Result<Option<Offer>, Stop> {
    let manifest = Manifest::load();
    let found = to_offer(ranked(&manifest, context, None)?, room_on_the_disk(cache), &mut |f, e| as_downloaded(f, e, context, None))?;
    Ok(found.map(|((fits, e, bytes), larger)| Offer { larger: larger.map(|(f, _, n)| (f.name, n)), ..Offer::of(fits, e, bytes, cache) }))
}

/// The number the person typed, of `of` lines: Enter is the first. None: no such line.
fn line_of(said: &str, of: usize) -> Option<usize> {
    match said.trim() {
        "" => Some(0),
        n => n.parse::<usize>().ok().filter(|n| (1..=of).contains(n)).map(|n| n - 1),
    }
}

/// One of `fits` (the best first), as the person says.
fn one_of(fits: Vec<Fits>) -> Result<String, Stop> {
    eprintln!("No model runs here yet. These are on this computer:");
    let wide = fits.iter().map(|f| f.name.len()).max().unwrap_or(0);
    for (i, f) in fits.iter().enumerate() {
        eprintln!("  {:>2}  {:<wide$}  {}", i + 1, f.name, f.where_it_runs());
    }
    loop {
        eprint!("Which one? [1] ");
        let Some(said) = answered()? else { return Err(Stop::Why("no model was chosen: name one, as in glyd code NAME".into())) };
        match line_of(&said, fits.len()) {
            Some(i) => return Ok(fits[i].name.clone()),
            None => eprintln!("A number from 1 to {}, or Enter for the first.", fits.len()),
        }
    }
}

/// The model to work on. It is on this computer, or the person has said yes to its download.
pub(super) fn one(cache: &Path, context: Option<usize>, note: &mut dyn FnMut(String)) -> Result<Model, Stop> {
    let asks = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let here = to_choose_from(cache);
    let manifest = Manifest::load();
    // (a level that the first load packed is not a model of its own in the cache, and its name is good as long as the model is here)
    let made = |l: &str| {
        crate::variant::load_in(&crate::variant::dir(), l, &manifest).is_some()
            || crate::service::spec_of(l, &manifest, &crate::models::scan(cache, &manifest)).is_ok()
    };
    if let Some(l) = last(std::fs::read_to_string(last_in()).ok(), &here, &made) {
        note(format!("{} is opened, the model worked on last (another one: glyd code NAME)", l.word()));
        return Ok(l);
    }
    let mut fits = Vec::new();
    if !here.is_empty() {
        note("looking at what this computer runs of the models that are here".into());
    }
    for name in &here {
        fits.extend(for_agent(name, context, &mut |name, n| agents_plan(name, n, true, None))?);
    }
    let fits = best_first(fits);
    match fits.first() {
        Some(first) if fits.len() == 1 || !asks => {
            note(format!("{} is opened, {}", first.name, if fits.len() == 1 { "the one on this computer" } else { "the best for an agent of those here" }));
            return Ok(Model::Name(first.name.clone()));
        }
        Some(_) => return one_of(fits).map(Model::Name),
        None => {}
    }
    let none = if here.is_empty() { "no model that calls tools is on this computer" } else { "none of the models here that call tools fits this computer" };
    if let Some(by) = crate::net::offline() {
        return Err(Stop::Why(format!("{none}, and nothing is downloaded offline ({by})")));
    }
    note(format!("{none}: looking for one that it runs"));
    let Some(o) = offer(context, cache)? else {
        return Err(Stop::Why(format!(
            "{none}, and none of the catalog's recent ones fits it with room on the disk for its download (glyd ls --all lists them)"
        )));
    };
    eprintln!("{}", o.words());
    let get = format!("glyd code {} works on it", o.fits.name);
    if !asks {
        return Err(Stop::Why(format!("nothing is downloaded without a yes, and nobody is here to ask: glyd pull {} fetches it, and {get}", o.fits.name)));
    }
    eprint!("Download it now? [Y/n] ");
    match says_yes(answered()?.as_deref()) {
        true => Ok(Model::Name(o.fits.name)),
        false => Err(Stop::Why(format!("nothing was downloaded. {get}, and so does another name (glyd ls --all lists them)"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fits(name: &str, billions: f64, context: usize, place: Place, pace: Option<f64>) -> Fits {
        Fits { name: name.into(), parameters: billions * 1e9, context, place, pace }
    }

    use Place::{Card, Experts, Memory};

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
    }

    #[test]
    fn a_plan_says_what_loads_and_where() {
        let plan = |kind: &str, steps: Value| {
            json!({"level": "linnet", "context": 32_768, "parameters": 8e9, "placement": {"kind": kind}, "tokens_per_second": 41.2,
                   "degrade": {"loads": true, "steps": steps}})
        };
        let f = Fits::of("fam:8b", &plan("gpu", json!([]))).unwrap();
        assert_eq!(f, fits("fam:8b:linnet", 8.0, 32_768, Card, Some(41.2)));
        assert_eq!((f.grade(), f.where_it_runs().as_str()), (WELL, "on the graphics card, with a context of 32768 tokens"));
        // a lower level than the name's is its own name here; layers in the computer's memory wait for a yes that a service cannot ask for
        assert!(Fits::of("fam:8b", &plan("gpu", json!([{"kind": "lower_level", "confirm": true}]))).is_some());
        assert_eq!(Fits::of("fam:8b", &plan("dense_in_ram", json!([{"kind": "dense_in_ram", "confirm": true}]))), None);
        // (part of its experts there do not, at an agent's pace)
        for confirm in [false, true] {
            let f = Fits::of("fam:8b", &plan("", json!([{"kind": "experts_in_ram", "confirm": confirm, "cost_percent": 48.5}]))).unwrap();
            assert_eq!((f.place, f.grade()), (Experts, WELL));
            assert_eq!(
                f.where_it_runs(),
                "on the graphics card, with part of its experts in the computer's memory, about 41 tokens a second planned, with a context of 32768 tokens"
            );
        }
        let mut slow = plan("", json!([{"kind": "experts_in_ram", "confirm": true, "cost_percent": 80.0}]));
        slow["tokens_per_second"] = 12.0.into();
        assert_eq!(Fits::of("fam:8b", &slow), None);
        // the loader's own plan says where the weights are by their bytes
        let mut loaders = plan("", json!([]));
        loaders["weights_bytes"] = 100.into();
        for (on, place) in [(100, Card), (60, Memory)] {
            loaders["weights_on_gpu_bytes"] = on.into();
            assert_eq!(Fits::of("fam:8b:linnet", &loaders).map(|f| (f.name, f.place)), Some(("fam:8b:linnet".into(), place)));
        }
        // nothing loads
        assert_eq!(Fits::of("fam:8b", &json!({"plan": null, "degrade": {"loads": false}})), None);
        assert_eq!((at_level("a:8b", "penguin"), at_level("o/m:wren", "wren")), ("a:8b".into(), "o/m:wren".into()));
    }

    #[test]
    fn a_model_is_looked_at_with_the_context_an_agent_needs_first() {
        let says = |level: &str, context: usize, kind: &str, steps: Value| json!({"level": level, "context": context, "parameters": 8e9, "placement": {"kind": kind}, "tokens_per_second": 60.0, "degrade": {"loads": true, "steps": steps}});
        let short = says("penguin", 8192, "gpu", json!([]));
        let look = |context: Option<usize>, long: Value| {
            let mut asked = Vec::new();
            let f = for_agent("fam:8b", context, &mut |_, n| {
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
    }

    #[test]
    fn the_highest_level_that_keeps_an_agents_pace_is_taken() {
        // (what `glyd fit` takes with no level named, and the levels with the pace each has: all with part of the experts in the computer's memory)
        let look = |name: &str, takes: &str, paces: [(&'static str, f64); 3]| {
            let mut asked = Vec::new();
            let f = for_agent(name, None, &mut |n, context| {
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

    #[test]
    fn what_comes_within_an_hour_is_offered_before_what_does_not() {
        let m = catalog();
        let e = &m.families[0].models[0];
        let ranked = |of: &[(&str, f64, usize)]| of.iter().map(|(n, b, c)| (fits(n, *b, *c, Card, Some(60.0)), e)).collect::<Vec<_>>();
        let sizes = [("huge", 113_700_000_000u64), ("big", 45_000_000_000), ("small", 7_000_000_000), ("tiny", 1)];
        let offered = |all: Vec<(Fits, &'_ Entry)>, room: Option<u64>| {
            let mut asked = Vec::new();
            let found = to_offer(all.iter().map(|(f, _)| (f.clone(), e)).collect(), room, &mut |f, _| {
                asked.push(f.name.clone());
                Ok(sizes.iter().find(|(n, _)| *n == f.name).map(|(_, b)| (f, *b)))
            });
            let found = found.ok().flatten().map(|((f, _, n), larger)| (f.name, n, larger.map(|(f, _, n)| (f.name, n))));
            (found, asked.join(" "))
        };
        let well = ranked(&[("huge", 56.0, 32_768), ("no tools", 40.0, 32_768), ("big", 33.0, 32_768), ("small", 3.0, 32_768)]);
        let huge = Some(("huge".to_string(), 113_700_000_000));
        assert_eq!(offered(well.clone(), None).0, Some(("big".into(), 45_000_000_000, huge.clone())));
        // the disk has no room for the largest, which is then not named either; and for the next
        assert_eq!(offered(well.clone(), Some(94_000_000_000)).0, Some(("big".into(), 45_000_000_000, None)));
        assert_eq!(offered(well.clone(), Some(20_000_000_000)).0, Some(("small".into(), 7_000_000_000, None)));
        assert_eq!(offered(well, Some(1)).0, None);
        // where that one alone runs well, it is offered
        assert_eq!(offered(ranked(&[("huge", 56.0, 32_768), ("tiny", 1.0, 8_192)]), None).0, Some(("huge".into(), 113_700_000_000, None)));
        // where nothing runs well, the first of the others, and no more of them are looked at
        let rest = ranked(&[("no tools", 9.0, 8_192), ("small", 8.0, 8_192), ("tiny", 1.0, 8_192)]);
        assert_eq!(offered(rest, None), (Some(("small".into(), 7_000_000_000, None)), "no tools small".into()));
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
        const GB: u64 = 1_000_000_000;
        // its own level comes in time (a pack of it, or a small release): nothing else is looked at
        assert_eq!(had("kestrel", Some(26 * GB), [("wren", 18 * GB)], 71.0), (Some(("moe:30b:kestrel".into(), 26 * GB)), vec![]));
        assert_eq!(had("kestrel", Some(66 * GB), [("wren", 18 * GB)], 71.0), (Some(("moe:30b:wren".into(), 18 * GB)), vec!["linnet".into(), "wren".into()]));
        // no such pack in time, or one an agent does not work well on: the release
        for (n, wrens) in [(46, 71.0), (18, 12.0)] {
            assert_eq!(had("kestrel", Some(66 * GB), [("wren", n * GB)], wrens).0, Some(("moe:30b:kestrel".into(), 66 * GB)));
        }
        assert_eq!(had("kestrel", None, [("wren", 18 * GB)], 71.0), (None, vec![]));
    }

    #[test]
    fn the_question_says_what_is_downloaded_and_how_long_it_takes() {
        let o = |context: usize, bytes: u64| Offer {
            fits: fits("new:8b:linnet", 8.0, context, Card, None),
            repo: "org/8b".into(),
            released: "2026-08-07".into(),
            license: Some("apache-2.0".into()),
            bytes,
            into: "~/.cache/huggingface/hub".into(),
            larger: None,
        };
        let words =
            "The largest recent model of Glyd's catalog that this computer runs well and has room for, with a download of an hour at most, is new:8b:linnet \
                     (org/8b, released 2026-08-07, license apache-2.0): on the graphics card, with a context of 65536 tokens.\nIt is a download of 6.4 GB into \
                     ~/.cache/huggingface/hub, which takes about 9 minutes at 100 Mbit/s.";
        assert_eq!(o(65_536, 6_400_000_000).words(), words);
        let larger = Offer { larger: Some(("huge:56b:kestrel".into(), 113_700_000_000)), ..o(65_536, 6_400_000_000) };
        assert_eq!(larger.words(), format!("{words}\nglyd code huge:56b:kestrel is larger: a download of 113.7 GB, about 2.5 hours."));
        assert!(o(65_536, SOON + 1)
            .words()
            .starts_with("The largest recent model of Glyd's catalog that this computer runs well and has room for is new:8b:linnet"));
        assert!(o(8_192, 1).words().starts_with("A recent model of Glyd's catalog that this computer can run is new:8b:linnet"));
        assert_eq!([1, 700_000_000, SOON, 80_000_000_000].map(|b| how_long(b, LINE)), ["a minute", "a minute", "60 minutes", "1.8 hours"]);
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
