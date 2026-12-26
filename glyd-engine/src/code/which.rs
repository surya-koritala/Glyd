//! The model `glyd code` works on where the person names none and none runs: the one it worked on last; else one of those on this computer, by what `glyd fit`
//! says of each; and where none of them will do, a recent one of the catalog's that fits this computer, with the size of its download, which begins only
//! when the person says yes.

use super::{agents_plan, answered, calls_tools_in, says_yes, to_choose_from, unless_stopped, Model, Stop, TIGHT};
use crate::models::{Entry, Manifest};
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
    /// Every weight is on the graphics card, or in the memory that a Mac's shares with it.
    on_gpu: bool,
    /// Tokens a second, where the planner has a figure for it.
    pace: Option<f64>,
}

impl Fits {
    /// `v`: `glyd fit NAME --json`. None: it does not load, or only with a yes to more than was asked for.
    pub(super) fn of(name: &str, v: &Value) -> Option<Fits> {
        let level = v["level"].as_str()?;
        let ladder = &v["degrade"];
        // (a lower level is no step where it is asked for by its name, which is what the name given here does)
        let asks = |s: &Value| s["confirm"] == true && s["kind"].as_str().is_some_and(|k| k.ends_with("_in_ram"));
        if ladder["loads"] == false || ladder["steps"].as_array().is_some_and(|l| l.iter().any(asks)) {
            return None;
        }
        let kind = v["placement"]["kind"].as_str().unwrap_or("");
        let (all, on) = (v["weights_bytes"].as_u64(), v["weights_on_gpu_bytes"].as_u64());
        Some(Fits {
            name: at_level(name, level),
            parameters: v["parameters"].as_f64().unwrap_or(0.0),
            context: v["context"].as_u64()? as usize,
            on_gpu: matches!(kind, "gpu" | "split" | "metal") || on.is_some() && on >= all,
            pace: v["tokens_per_second"].as_f64(),
        })
    }

    /// How well an agent works on it: 2 on the graphics card with room for its history, 1 at a pace and with a context that a person can work with, 0 below that.
    pub(super) fn grade(&self) -> u8 {
        let paced = self.pace.is_none_or(|p| p >= crate::choose::MIN_TOK_S);
        match () {
            _ if self.on_gpu && paced && self.context >= TIGHT => 2,
            _ if paced && self.context >= crate::choose::MIN_CONTEXT => 1,
            _ => 0,
        }
    }

    /// The level it loads at.
    pub(super) fn level(&self) -> String {
        crate::levels::split_tag(&self.name).1.unwrap_or_else(|| "penguin".into())
    }

    pub(super) fn where_it_runs(&self) -> String {
        let place = if self.on_gpu { "on the graphics card" } else { "in the computer's memory, in part or whole, which is slower" };
        format!("{place}, with a context of {} tokens", self.context)
    }
}

/// `name` as an agent has it on this computer, by `plan`: what `glyd fit` says with a context, or with none named. Where the person names none, the context that an
/// agent needs is asked for first, at the highest level that has room for it on the graphics card: with none named a plan keeps a higher level and is content with a
/// context too short for an agent.
fn for_agent(name: &str, context: Option<usize>, plan: &mut dyn FnMut(Option<usize>) -> Result<Option<Value>, Stop>) -> Result<Option<Fits>, Stop> {
    let mut with = |n: Option<usize>| Ok::<_, Stop>(plan(n)?.and_then(|v| Fits::of(name, &v)));
    if context.is_none() {
        if let Some(f) = with(Some(TIGHT))?.filter(|f| f.grade() == 2) {
            return Ok(Some(f));
        }
    }
    with(context)
}

/// `name` with `level`, which a name at the lossless level goes without.
fn at_level(name: &str, level: &str) -> String {
    match crate::levels::split_tag(name).1 {
        None if level != "penguin" => format!("{name}:{level}"),
        _ => name.to_string(),
    }
}

/// The best for an agent first: by the grade, then the largest; below the last grade the fastest.
fn best_first(mut all: Vec<Fits>) -> Vec<Fits> {
    let key = |f: &Fits| (f.grade(), if f.grade() == 0 { f.pace.unwrap_or(0.0) } else { f.parameters });
    all.sort_by(|a, b| {
        let ((ga, ka), (gb, kb)) = (key(a), key(b));
        gb.cmp(&ga).then(kb.total_cmp(&ka))
    });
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
}

impl Offer {
    pub(super) fn of(fits: Fits, e: &Entry, bytes: u64, cache: &Path) -> Offer {
        let released = e.released.clone().unwrap_or_default();
        Offer { fits, repo: e.repo.clone(), released, license: e.license.clone(), bytes, into: crate::os::tilde(cache) }
    }

    fn words(&self) -> String {
        let license = self.license.as_deref().map_or(String::new(), |l| format!(", license {l}"));
        let best = if self.fits.grade() == 2 { "fits this computer" } else { "this computer can run" };
        format!(
            "A recent model of Glyd's catalog that {best} is {} ({}, released {}{license}): {}.\nIt is a download of {} into {}, which takes about {} at 100 Mbit/s.",
            self.fits.name,
            self.repo,
            self.released,
            self.fits.where_it_runs(),
            crate::ui::gb(self.bytes),
            self.into,
            how_long(self.bytes, 100.0)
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

/// The first of `ranked` that calls tools and for which the disk has room, with what is left of its download. (`looks`: what the Hub says of one; `room`: the
/// free bytes, where they can be told.)
fn first_that_goes<'m>(
    ranked: Vec<(Fits, &'m Entry)>,
    room: Option<u64>,
    looks: &mut dyn FnMut(&Fits, &Entry) -> Result<Option<u64>, Stop>,
) -> Result<Option<(Fits, &'m Entry, u64)>, Stop> {
    for (fits, e) in ranked {
        let Some(bytes) = looks(&fits, e)? else { continue };
        if goes_on(room, bytes) {
            return Ok(Some((fits, e, bytes)));
        }
    }
    Ok(None)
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
        fits.extend(for_agent(&name, context, &mut |n| agents_plan(&name, n, false, room))?.map(|f| (f, e)));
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
    let found = first_that_goes(ranked(&manifest, context, None)?, room_on_the_disk(cache), &mut |f, e| {
        let (repo, level) = (e.repo.clone(), f.level());
        Ok(unless_stopped(move || on_the_hub(&repo, &level))??)
    })?;
    Ok(found.map(|(fits, e, bytes)| Offer::of(fits, e, bytes, cache)))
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
        fits.extend(for_agent(name, context, &mut |n| agents_plan(name, n, true, None))?);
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

    fn fits(name: &str, billions: f64, context: usize, on_gpu: bool, pace: Option<f64>) -> Fits {
        Fits { name: name.into(), parameters: billions * 1e9, context, on_gpu, pace }
    }

    #[test]
    fn the_largest_that_is_whole_on_the_card_with_room_for_a_history_comes_first() {
        let all = vec![
            fits("small", 3.0, 65_536, true, Some(90.0)),
            fits("in-memory", 35.0, 65_536, false, Some(14.0)),
            fits("middle", 8.0, 65_536, true, None),
            fits("short", 27.0, 16_384, true, Some(30.0)),
            fits("slow", 70.0, 65_536, false, Some(2.0)),
            fits("slower", 90.0, 65_536, false, Some(1.0)),
        ];
        let names: Vec<String> = best_first(all).into_iter().map(|f| f.name).collect();
        assert_eq!(names, ["middle", "small", "in-memory", "short", "slow", "slower"]);
    }

    #[test]
    fn a_plan_says_what_loads_and_where() {
        let plan = |kind: &str, steps: Value| {
            json!({"level": "linnet", "context": 32_768, "parameters": 8e9, "placement": {"kind": kind}, "tokens_per_second": 41.2,
                   "degrade": {"loads": true, "steps": steps}})
        };
        let f = Fits::of("fam:8b", &plan("gpu", json!([]))).unwrap();
        assert_eq!(f, fits("fam:8b:linnet", 8.0, 32_768, true, Some(41.2)));
        assert_eq!((f.grade(), f.where_it_runs().as_str()), (2, "on the graphics card, with a context of 32768 tokens"));
        // a lower level than the name's is its own name here; layers in the computer's memory wait for a yes that a service cannot ask for
        assert!(Fits::of("fam:8b", &plan("gpu", json!([{"kind": "lower_level", "confirm": true}]))).is_some());
        assert_eq!(Fits::of("fam:8b", &plan("dense_in_ram", json!([{"kind": "dense_in_ram", "confirm": true}]))), None);
        assert!(Fits::of("fam:8b", &plan("experts_in_ram", json!([{"kind": "experts_in_ram", "confirm": false}]))).is_some_and(|f| !f.on_gpu));
        // the loader's own plan says where the weights are by their bytes
        let mut loaders = plan("", json!([]));
        loaders["weights_bytes"] = 100.into();
        for (on, all) in [(100, true), (60, false)] {
            loaders["weights_on_gpu_bytes"] = on.into();
            assert_eq!(Fits::of("fam:8b:linnet", &loaders).map(|f| (f.name, f.on_gpu)), Some(("fam:8b:linnet".into(), all)));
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
            let f = for_agent("fam:8b", context, &mut |n| {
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
    fn one_with_no_tools_or_no_room_on_the_disk_is_passed_over() {
        let m = catalog();
        let entries: Vec<&Entry> = m.families[0].models.iter().collect();
        let ranked =
            || vec![(fits("a", 70.0, 1, true, None), entries[2]), (fits("b", 27.0, 1, true, None), entries[1]), (fits("c", 8.0, 1, true, None), entries[0])];
        let mut asked = Vec::new();
        let mut looks = |f: &Fits, _: &Entry| {
            asked.push(f.name.clone());
            Ok(match f.name.as_str() {
                "a" => None,
                "b" => Some(20_000_000_000),
                _ => Some(6_000_000_000),
            })
        };
        let got = |r: Result<Option<(Fits, &Entry, u64)>, Stop>| r.ok().flatten().map(|(f, e, n)| (f.name, e.repo.clone(), n));
        assert_eq!(got(first_that_goes(ranked(), None, &mut looks)), Some(("b".into(), "org/27b".into(), 20_000_000_000)));
        assert_eq!(got(first_that_goes(ranked(), Some(21_000_000_000), &mut looks)), Some(("c".into(), "org/8b".into(), 6_000_000_000)));
        assert_eq!(got(first_that_goes(ranked(), Some(1), &mut looks)), None);
        assert_eq!(asked, ["a", "b", "a", "b", "c", "a", "b", "c"]);
    }

    #[test]
    fn the_question_says_what_is_downloaded_and_how_long_it_takes() {
        let o = |context: usize| Offer {
            fits: fits("new:8b:linnet", 8.0, context, true, None),
            repo: "org/8b".into(),
            released: "2026-08-07".into(),
            license: Some("apache-2.0".into()),
            bytes: 6_400_000_000,
            into: "~/.cache/huggingface/hub".into(),
        };
        assert_eq!(
            o(65_536).words(),
            "A recent model of Glyd's catalog that fits this computer is new:8b:linnet (org/8b, released 2026-08-07, license apache-2.0): on the graphics card, with a context of 65536 tokens.\nIt is a download of 6.4 GB into ~/.cache/huggingface/hub, which takes about 9 \
             minutes at 100 Mbit/s."
        );
        assert!(o(8_192).words().contains("that this computer can run is new:8b:linnet"));
        assert_eq!([1, 700_000_000, 80_000_000_000].map(|b| how_long(b, 100.0)), ["a minute", "a minute", "1.8 hours"]);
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
