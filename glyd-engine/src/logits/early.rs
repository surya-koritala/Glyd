//! `earlycheck`: a model's steps whose launches begin before the launch before them has ended, bit for bit against the same steps with every launch waiting for that end (src/device.rs `begins_early`).
//!
//! `earlycheck CASE [--dir MODEL] [--level L] [--ctx N] [--chunk N] [--k 3] [--rows 1,2,3] [--prompt N] [--plant all|border|NAME,NAME] [--of early|choice|beside|prepare] [--steps N]`: the model in --dir, or without one a random one of the case. As many
//! sequences as the most rows asked for (64) read a prompt each, the first one a whole pass's; then a step of every number of rows from 1 to 64 that decode, and with a draft head that follows them (--k, its most
//! guesses) steps of a token and its guesses each, every one kept, with the head's passes behind each step. All tokens are given, so that every way reads the same. A number is made of all the bits of every row's
//! logits, the head's too, and those with launches that begin early have to be those with none: without graphs, and again with every graph captured and replayed, several times each, since a launch that reads what the
//! one before it still writes does so now and then.
//!
//! `--plant`: that the check would see it. For each kernel whose launches begin early in these steps, those launches are begun without their wait (src/early.rs), and the check has to fail: a FAIL line for each of
//! them, without graphs and with. One that no plant shows is named at the end. A planted fault may leave the engine's counters in a state no step leaves them in, or a launch that waits for ever; such a plant ends
//! its process, and the next ones go on in another. The last plant is the border (`border`): every launch of a kernel that has no wait of its own, such as a product of a prompt's pass, begun early by force right
//! behind a kernel that lets the next one begin. It has to fail as well: what keeps such a launch behind the end of the one before it is that it does not ask to begin early (src/device.rs, above `LAST`).
//!
//! `--of choice`: the same check of something else that must not move a bit: a router's choice by the warp's own reductions against the choice by exchanges (src/moe.rs `choose_by`), whose plant is every weight one
//! bit too large. Everything else, launches that begin early among it, is the same on both sides.
//!
//! `--of beside`: the same check of launches on a second stream beside others (src/aside.rs): a layer's shared expert beside its routed ones, a small product beside a larger one. It has two events a place, and
//! each has its plant (`shared-fork`, `shared-join`, `product-fork`, `product-join`): the second stream begun behind an earlier fork than its own, so that it reads an input that is not made yet, and the engine's
//! own stream sent on before the second one has written what is read next. The second stream then has the shared expert's launches at 1 to 16 rows too, which an engine keeps on its own (src/dynamic/aside.rs).
//!
//! `--of prepare`: the same check of a step's rows prepared for an indexer and for the attention over its picks in one launch (src/kern/picks.rs `Picks::prepare`) against three, whose plant (`pool-norm`) is a pool
//! normed by the queries' weights.
//!
//! `--steps N`: the time of a step, and of the head's passes behind it, at 1, 4, 16, 64, 96 and 128 rows where as many are asked for (--rows), both ways by turns.

use super::{draft_model, level_layout, load_drafting_dyn, load_dyn, random_dyn_routed, room, DynOpts};
use crate::args::Args;
use crate::aside::check as beside;
use crate::device::hold_early;
use crate::dynamic::early::{told, TOLD};
use crate::dynamic::Dyn;
use crate::early::{Kind, Plant};
use crate::ffi::{err, Error, Result};
use crate::kern::picks::Prepared;
use crate::moe::{choose_by, Choice};
use crate::sched::{Followed, ModelStep, PrefillJob, Row};
use std::io::BufRead;
use std::path::Path;

/// The most rows of a step where none are named, the most that may be, and the tokens of every prompt but the first.
const MOST: usize = 64;
const NAMED: usize = 128;
const SHORT: usize = 24;

/// How many times the steps run with launches that begin early, in each of the two ways.
const TIMES: usize = 4;

/// The rows of the steps a plant is looked for in: a kernel is chosen by the number of rows.
const PLANTED: [usize; 7] = [1, 2, 4, 8, 16, 33, 64];

/// The plant of the launches that have no wait of their own (`Plant::Forced`).
const BORDER: &str = "border";

/// How long a plant's steps may take before one of its launches counts as waiting for ever.
const LIMIT: std::time::Duration = std::time::Duration::from_secs(120);

/// What is compared: steps that have it with the same steps without.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    /// Launches that begin before the one before them has ended.
    Early,
    /// A router's choice by the warp's own reductions.
    Choice,
    /// Launches on a second stream beside others.
    Beside,
    /// An indexer's rows and their attention's prepared in one launch.
    Prepare,
}

/// A planted fault: in the launches (`early::Plant`), in every router's choice, in what goes beside something else, or in the norm of an indexer's pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    Launches(Plant),
    Choice,
    Beside(beside::Plant),
    PoolNorm,
}

impl Of {
    fn named(name: &str) -> Result<Of> {
        match name {
            "early" => Ok(Of::Early),
            "choice" => Ok(Of::Choice),
            "beside" => Ok(Of::Beside),
            "prepare" => Ok(Of::Prepare),
            _ => err(format!("--of {name}: early, choice, beside or prepare")),
        }
    }

    /// From here on without it, or again as this engine has it.
    fn leave_out(self, e: &Dyn, out: bool) {
        match self {
            Of::Early => hold_early(out),
            Of::Choice => choose_by(if out { Choice::Exchanges } else { Choice::Taken }),
            Of::Beside => e.beside().into_iter().for_each(|a| a.leave_out(out)),
            Of::Prepare => e.prepare_by(if out { Prepared::Apart } else { Prepared::Taken }).unwrap_or(()),
        }
    }

    fn words(self) -> &'static str {
        match self {
            Of::Early => "launches that begin early",
            Of::Choice => "the choice by reductions",
            Of::Beside => "launches beside others",
            Of::Prepare => "an indexer's rows and their attention's prepared together",
        }
    }
}

impl Of {
    /// What the kinds are that a run names.
    fn counted(self) -> &'static str {
        match self {
            Of::Early | Of::Choice | Of::Prepare => "kernels",
            Of::Beside => "kinds",
        }
    }
}

/// What every way runs.
struct Plan {
    of: Of,
    text: Vec<u32>,
    rows: Vec<usize>,
    prompt: usize,
    /// the draft head's guesses a sequence (0: no head)
    guesses: usize,
}

/// What each pass gave: its words, and a number of all the bits of each of its rows.
type Told = Vec<(String, Vec<u64>)>;

pub fn check(a: &Args) -> Result<()> {
    let case = a.need(1, "CASE")?;
    if a.has("plant") && !a.has("after") {
        return plants(case);
    }
    let rows = super::sums::numbers(a, "rows")?.unwrap_or_else(|| if a.has("plant") { PLANTED.to_vec() } else { (1..=MOST).collect() });
    let users = rows.iter().copied().max().unwrap_or(0);
    if rows.contains(&0) || !(1..=NAMED).contains(&users) {
        return err(format!("--rows: from 1 to {NAMED}"));
    }
    let k = a.num("k", 0usize)?;
    let mut e = engine(a, case, k)?;
    match e.serve_rows(users.max(2))? {
        Some(n) if n >= users => {}
        n => return err(format!("{case}: room for {} sequences, {users} asked", n.unwrap_or(0))),
    }
    let guesses = if k > 0 { k.min(ModelStep::head_most(&e)) } else { 0 };
    if guesses < k.min(1) {
        return err(format!("{case}: no draft head that follows the sequences of a step"));
    }
    let vocab = e.desc().vocab as u32;
    let text = match a.flag("dir") {
        Some(dir) => crate::tok::Tok::load(Path::new(dir))?.encode(crate::bench::PASSAGE)?,
        None => (0..997u32).map(|i| 3 + (i * 7919) % (vocab - 3)).collect(),
    };
    let whole = ModelStep::part(&e);
    let plan = Plan { of: Of::named(a.flag("of").unwrap_or("early"))?, text, rows, prompt: a.num("prompt", whole)?.clamp(1, whole), guesses };
    if a.has("plant") {
        return planted(a, case, &mut e, &plan);
    }
    let mut fails = 0;
    for graphs in [false, true] {
        fails += both(case, &mut e, &plan, graphs)?;
    }
    let steps = a.num("steps", 0usize)?;
    if steps > 0 {
        times(&mut e, &plan, steps)?;
    }
    match fails {
        0 => {
            println!("earlycheck {case}: PASS");
            Ok(())
        }
        n => err(format!("earlycheck {case}: {n} failed")),
    }
}

fn engine(a: &Args, case: &str, k: usize) -> Result<Dyn> {
    let level = a.flag("level").unwrap_or("wren");
    let o = DynOpts { ctx: a.num("ctx", 2048)?, chunk: a.num("chunk", 512)?, part: 0, graph: true, device: 0, layout: level_layout(level)? };
    match (a.flag("dir").map(Path::new), k) {
        (Some(dir), 0) => load_dyn(case, dir, &o, level),
        (Some(dir), k) => load_drafting_dyn(case, dir, &o, k),
        (None, 0) => Ok(random_dyn_routed(case, level, o.layout, "earlycheck", Some(o.ctx))?.0),
        (None, k) => {
            let dir = std::env::temp_dir().join(format!("glyd-earlycheck-{case}-{}", std::process::id()));
            let e = draft_model(case, &dir).and_then(|()| load_drafting_dyn(case, &dir, &o, k));
            let _ = std::fs::remove_dir_all(&dir);
            e
        }
    }
}

fn way(graphs: bool) -> &'static str {
    if graphs {
        "with graphs"
    } else {
        "without graphs"
    }
}

/// The sequences of a run: each one's slot, and the tokens it holds.
struct Seqs<'a> {
    plan: &'a Plan,
    slots: Vec<[i32; 1]>,
    at: Vec<usize>,
}

/// The rows of a pass: each sequence's number, the position of its first row and how many it has.
type Ran = Vec<(usize, usize, usize)>;

impl<'a> Seqs<'a> {
    fn new(plan: &'a Plan, users: usize) -> Seqs<'a> {
        Seqs { plan, slots: (0..users).map(|q| [q as i32]).collect(), at: vec![0; users] }
    }

    /// The `n` tokens of sequence `q` from position `from` on.
    fn tokens(&self, q: usize, from: usize, n: usize) -> Vec<u32> {
        (from..from + n).map(|i| self.plan.text[(q * 31 + i) % self.plan.text.len()]).collect()
    }

    /// Room for `n` more tokens of sequence `q`, the next one and the head's guesses.
    fn room(&self, e: &mut Dyn, q: usize, n: usize) -> Result<()> {
        room(e, q as i32, self.at[q] + n + 1 + self.plan.guesses)
    }

    /// The prompt of sequence `q`, of `n` tokens.
    fn prompt(&mut self, e: &mut Dyn, q: usize, n: usize) -> Result<Ran> {
        self.room(e, q, n)?;
        let tokens = self.tokens(q, 0, n);
        ModelStep::prefill_many(e, &[PrefillJob { pages: &self.slots[q], start: 0, tokens: &tokens, last: true }])?;
        self.at[q] = n;
        Ok(vec![(q, 0, n)])
    }

    /// A step of the first `m` sequences, a token and `g` guesses each, all of them kept.
    fn step(&mut self, e: &mut Dyn, m: usize, g: usize) -> Result<Ran> {
        (0..m).try_for_each(|q| self.room(e, q, 1 + g))?;
        let tokens: Vec<Vec<u32>> = (0..m).map(|q| self.tokens(q, self.at[q], 1 + g)).collect();
        let rows: Vec<Row> = (0..m).map(|q| Row { drafts: &tokens[q][1..], ..Row::new(tokens[q][0], self.at[q], &self.slots[q]) }).collect();
        ModelStep::decode(e, &rows)?;
        drop(rows);
        let ran = (0..m).map(|q| (q, self.at[q], 1 + g)).collect();
        self.at[..m].iter_mut().for_each(|at| *at += 1 + g);
        Ok(ran)
    }

    /// The draft head's passes behind the pass just run, over all of its rows: the guesses of each sequence.
    fn head(&self, e: &mut Dyn, ran: &Ran) -> Result<Vec<Vec<u32>>> {
        let next: Vec<Vec<u32>> = ran.iter().map(|&(q, from, n)| self.tokens(q, from + 1, n)).collect();
        let rows: Vec<Followed> =
            ran.iter().zip(&next).map(|(&(q, pos, _), next)| Followed { slot: q as i32, pos, next, guesses: self.plan.guesses }).collect();
        ModelStep::follow(e, &rows)
    }

    fn end(self, e: &mut Dyn) -> Result<()> {
        ModelStep::release(e, &self.slots.concat())
    }
}

/// The plan's passes, each told.
fn run(e: &mut Dyn, plan: &Plan) -> Result<Told> {
    let users = plan.rows.iter().copied().max().unwrap_or(1);
    let (mut out, mut s) = (Told::new(), Seqs::new(plan, users));
    let mut tell = |e: &mut Dyn, s: &Seqs, what: String, ran: Ran, rows: usize| -> Result<()> {
        out.push((what.clone(), e.logits_told(rows)?));
        if plan.guesses > 0 {
            let said = s.head(e, &ran)?;
            let mut bits = e.head_told(ran.len())?;
            bits.extend(said.iter().map(|g| told(TOLD, g.iter().copied())));
            out.push((format!("the draft head's passes behind {what}"), bits));
        }
        Ok(())
    };
    for q in 0..users {
        let n = if q == 0 { plan.prompt } else { SHORT.min(plan.prompt) };
        let ran = s.prompt(e, q, n)?;
        tell(e, &s, format!("a prompt of {n} tokens"), ran, 1)?;
    }
    for &m in &plan.rows {
        let ran = s.step(e, m, 0)?;
        tell(e, &s, format!("a step of {m} rows"), ran, m)?;
    }
    // (as many sequences as make the same rows with their guesses, where a step takes them)
    for m in plan.rows.iter().filter(|&&m| plan.guesses > 0 && m % (1 + plan.guesses) == 0).map(|m| m / (1 + plan.guesses)) {
        let g = plan.guesses.min(ModelStep::draft_rows(&*e, m, false).saturating_sub(m) / m);
        if g > 0 {
            let ran = s.step(e, m, g)?;
            tell(e, &s, format!("a step of {m} sequences with {g} guesses each"), ran, m * (1 + g))?;
        }
    }
    s.end(e)?;
    Ok(out)
}

/// The rows of `b` that are not those of `a`, of how many, and the first pass that has one.
fn apart<'a>(a: &'a Told, b: &Told) -> (usize, usize, Option<&'a str>) {
    let other: Vec<(&str, usize)> = a.iter().zip(b).map(|(x, y)| (x.0.as_str(), x.1.iter().zip(&y.1).filter(|(x, y)| x != y).count())).collect();
    (other.iter().map(|o| o.1).sum(), a.iter().map(|x| x.1.len()).sum(), other.iter().find(|o| o.1 > 0).map(|o| o.0))
}

/// The plan's passes without what is compared (`without`), or with it, and the kernels whose launches have it.
fn ran(e: &mut Dyn, plan: &Plan, graphs: bool, without: bool) -> Result<(Told, Vec<Kind>)> {
    plan.of.leave_out(e, without);
    let r = told_with(e, plan, graphs, None);
    plan.of.leave_out(e, false);
    r
}

/// The plan's passes as everything is set, but for a planted fault.
fn told_with(e: &mut Dyn, plan: &Plan, graphs: bool, fault: Option<Fault>) -> Result<(Told, Vec<Kind>)> {
    let plant = match fault {
        Some(Fault::Launches(plant)) => Some(plant),
        _ => None,
    };
    if fault == Some(Fault::Choice) {
        choose_by(Choice::Planted);
    }
    if fault == Some(Fault::PoolNorm) {
        e.prepare_by(Prepared::PoolNorm);
    }
    if let Some(a) = e.beside() {
        a.plant(if let Some(Fault::Beside(p)) = fault { Some(p) } else { None })?;
        a.early_too(plan.of == Of::Beside);
        a.ran();
    }
    let mut passes = || e.watched(plant, |e| e.graphs_anew(graphs).and_then(|()| run(e, plan)));
    // (the names are asked for only where they are what is told: a launch that is noted is a little later)
    let (r, names) = match plan.of {
        Of::Early | Of::Beside => (passes(), Vec::new()),
        Of::Choice | Of::Prepare => crate::dev::launched_in(passes),
    };
    if let Some(a) = e.beside() {
        a.plant(None)?;
    }
    if fault == Some(Fault::Choice) {
        choose_by(Choice::Taken);
    }
    if fault == Some(Fault::PoolNorm) {
        e.prepare_by(Prepared::Taken);
    }
    let (told, early) = r?;
    Ok(match plan.of {
        Of::Early => (told, early),
        Of::Choice | Of::Prepare => {
            let of = if plan.of == Of::Choice { "moe_choose" } else { "attn_picks_prep" };
            (told, names.into_iter().filter(|n| n.starts_with(of)).map(|name| Kind { kernel: 0, name, launches: 0 }).collect())
        }
        Of::Beside => {
            let ran = e.beside().into_iter().flat_map(|a| a.ran()).filter(|r| r.1 > 0);
            (told, ran.map(|(place, launches)| Kind { kernel: place as usize, name: place.words().to_string(), launches }).collect())
        }
    })
}

/// The steps that have what is compared against those without, one way: how many comparisons failed.
fn both(case: &str, e: &mut Dyn, plan: &Plan, graphs: bool) -> Result<usize> {
    let of = plan.of.words();
    let (as_ever, had) = ran(e, plan, graphs, true)?;
    if let Some(k) = had.first() {
        println!("FAIL {case} {}: the steps without {of} have it too ({})", way(graphs), k.name);
        return Ok(1);
    }
    let (off, all, first) = apart(&as_ever, &ran(e, plan, graphs, true)?.0);
    if off > 0 {
        println!("FAIL {case} {}: {off} of {all} rows are others the second time without {of} (the first: {})", way(graphs), first.unwrap_or(""));
        return Ok(1);
    }
    let (mut fails, mut kinds) = (0, Vec::new());
    for n in 1..=TIMES {
        let (early, begun) = ran(e, plan, graphs, false)?;
        let (off, all, first) = apart(&as_ever, &early);
        if off > 0 {
            println!("FAIL {case} {}, time {n}: {off} of {all} rows with {of} are not those without (the first: {})", way(graphs), first.unwrap_or(""));
            fails += 1;
        }
        kinds = begun;
    }
    if kinds.is_empty() {
        println!("FAIL {case} {}: no step had {of}, so that nothing was compared", way(graphs));
        return Ok(fails + 1);
    }
    if fails == 0 {
        println!("PASS {case} {}: {all} rows of {} passes, {TIMES} times, every bit; {of}: {} {}", way(graphs), as_ever.len(), kinds.len(), plan.of.counted());
    }
    kinds.iter().for_each(|k| println!("  {}", launches_of(k)));
    Ok(fails)
}

/// A kernel's name, behind the number of its launches where they were counted.
fn launches_of(k: &Kind) -> String {
    match k.launches {
        0 => k.name.clone(),
        n => format!("{n} {}", k.name),
    }
}

/// `--plant`: every plant in processes of its own, each going on after the plant that ended the one before.
fn plants(case: &str) -> Result<()> {
    let exe = std::env::current_exe().map_err(|e| Error(e.to_string()))?;
    let (mut after, mut begun, mut seen) = (String::from("-"), Vec::<String>::new(), std::collections::BTreeSet::new());
    loop {
        let from = begun.len();
        let mut child = std::process::Command::new(&exe)
            .args(std::env::args_os().skip(1))
            .args(["--after", after.as_str()])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| Error(e.to_string()))?;
        for line in std::io::BufReader::new(child.stdout.take().expect("a pipe")).lines() {
            let line = line.map_err(|e| Error(e.to_string()))?;
            println!("{line}");
            if let Some(name) = line.strip_prefix("plant ") {
                begun.push(name.to_string());
            }
            if let Some((name, _)) = line.strip_prefix("FAIL ").and_then(|l| l.split_once(": ")) {
                seen.insert(name.to_string());
            }
        }
        let ended = child.wait().map_err(|e| Error(e.to_string()))?;
        if ended.success() {
            break;
        }
        match begun[from..].last() {
            Some(name) => after = name.clone(),
            None => return err(format!("earlycheck {case} --plant: {ended} before a plant was begun")),
        }
    }
    let unseen: Vec<&String> = begun.iter().filter(|n| !seen.contains(*n)).collect();
    unseen.iter().for_each(|n| println!("not seen: {n}"));
    // (a planted fault ends the command with an error, as every check's does: what counts is that all of them were seen)
    err(format!("earlycheck {case} --plant: {} of {} planted faults were seen", begun.len() - unseen.len(), begun.len()))
}

/// The plants after the one named by --after ("-": all), until one leaves the engine other than it was: then the process ends with an error, and the next goes on (`plants`).
fn planted(a: &Args, case: &str, e: &mut Dyn, plan: &Plan) -> Result<()> {
    let only = a.flag("plant").filter(|p| *p != "all");
    let after = a.flag("after").unwrap_or("-");
    let mut past = after == "-";
    for graphs in [false, true] {
        let (as_ever, _) = ran(e, plan, graphs, true)?;
        let (_, kinds) = ran(e, plan, graphs, false)?;
        let each: Vec<(&str, Fault)> = match plan.of {
            Of::Early => {
                let kernels = kinds.iter().map(|k| (k.name.as_str(), Fault::Launches(Plant::Unwaited(k.kernel))));
                kernels.chain([(BORDER, Fault::Launches(Plant::Forced))]).collect()
            }
            Of::Choice => vec![("choice", Fault::Choice)],
            Of::Prepare => vec![("pool-norm", Fault::PoolNorm)],
            // (the plants of the places that these steps have)
            Of::Beside => {
                let had = |p: &beside::Plant| kinds.iter().any(|k| k.kernel == p.place as usize);
                beside::Plant::ALL.into_iter().filter(|(_, p)| had(p)).map(|(name, p)| (name, Fault::Beside(p))).collect()
            }
        };
        for (kernel, fault) in each {
            let name = format!("{kernel} {}", way(graphs));
            if !past {
                past = name == after;
                continue;
            }
            if only.is_some_and(|o| !o.split(',').any(|n| kernel.starts_with(n))) {
                continue;
            }
            println!("plant {name}");
            let watch = Limit::new(format!("FAIL {name}: its steps did not end in {} s", LIMIT.as_secs()));
            match told_with(e, plan, graphs, Some(fault)) {
                Ok((now, begun)) => {
                    let (off, all, first) = apart(&as_ever, &now);
                    if fault == Fault::Launches(Plant::Forced) {
                        println!("  begun early by force: {}", begun.iter().map(launches_of).collect::<Vec<_>>().join(", "));
                    }
                    match first {
                        Some(first) => println!("FAIL {name}: {off} of {all} rows are others with the fault (the first: {first})"),
                        None => println!("ok   {name}: every bit of {all} rows is the same with the fault"),
                    }
                }
                Err(x) => {
                    println!("FAIL {name}: its steps ended with an error ({})", x.msg);
                    return err(format!("{case}: the engine is not used after a plant that ended so"));
                }
            }
            drop(watch);
            let watch = Limit::new(format!("(after {name} the steps did not end)"));
            if apart(&as_ever, &ran(e, plan, graphs, true)?.0).0 > 0 {
                return err(format!("{case}: {name} left the engine other than it was"));
            }
            drop(watch);
        }
    }
    Ok(())
}

/// A limit on what runs while it is held: past it the words are printed and the process ends, for a launch that waits for ever does not end by itself.
struct Limit(Option<std::sync::mpsc::Sender<()>>);

impl Limit {
    fn new(words: String) -> Limit {
        let (held, let_go) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            if let_go.recv_timeout(LIMIT) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                println!("{words}");
                std::process::exit(3);
            }
        });
        Limit(Some(held))
    }
}

impl Drop for Limit {
    fn drop(&mut self) {
        self.0.take();
    }
}

/// `--steps N`: the middle of `n` steps' times at 1, 4, 16, 64, 96 and 128 rows with their graphs, and of the head's passes behind them, the two ways by turns, twice each.
fn times(e: &mut Dyn, plan: &Plan, n: usize) -> Result<()> {
    for m in [1, 4, 16, 64, 96, 128].into_iter().filter(|m| plan.rows.iter().any(|r| r >= m)) {
        let mut ms = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
        for turn in 0..4 {
            let early = turn % 2;
            plan.of.leave_out(e, early == 0);
            e.graphs_anew(true)?;
            let mut s = Seqs::new(plan, m);
            for q in 0..m {
                let ran = s.prompt(e, q, SHORT)?;
                if plan.guesses > 0 {
                    s.head(e, &ran)?;
                }
            }
            for _ in 0..n {
                let begun = std::time::Instant::now();
                let ran = s.step(e, m, 0)?;
                ms[early][0].push(begun.elapsed().as_secs_f64() * 1e3);
                if plan.guesses > 0 {
                    let begun = std::time::Instant::now();
                    s.head(e, &ran)?;
                    ms[early][1].push(begun.elapsed().as_secs_f64() * 1e3);
                }
            }
            s.end(e)?;
        }
        plan.of.leave_out(e, false);
        let middle = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        for (i, what) in ["a step", "the draft head's passes behind it"].into_iter().enumerate().take(1 + (plan.guesses > 0) as usize) {
            let [held, early] = [middle(&mut ms[0][i]), middle(&mut ms[1][i])];
            println!("time {m} rows, {what}: {held:.3} ms without {}, {early:.3} ms with ({:+.3})", plan.of.words(), early - held);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One bit of one row of one pass is a row that differs, in the pass that is named, and the sign of a zero is a bit.
    #[test]
    fn a_bit_of_a_row_tells_its_pass() {
        let row = |v: [f32; 3]| told(TOLD, v.iter().map(|v| v.to_bits()));
        assert_ne!(row([1.0, 0.0, 2.0]), row([1.0, -0.0, 2.0]));
        assert_ne!(row([1.0, 0.0, 2.0]), row([0.0, 1.0, 2.0]));
        let pass = |last: f32| -> Told { vec![("a prompt".into(), vec![row([1.0; 3])]), ("a step".into(), vec![row([2.0; 3]), row([3.0, 4.0, last])])] };
        assert_eq!(apart(&pass(5.0), &pass(5.0)), (0, 3, None));
        assert_eq!(apart(&pass(5.0), &pass(f32::from_bits(5f32.to_bits() + 1))), (1, 3, Some("a step")));
    }
}
