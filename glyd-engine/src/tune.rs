//! `glyd tune MODEL`: the settings that are best for a model on this computer, found by trying them. `glyd fit` reckons and this measures: the planner says which setups there are
//! (`setups`), each is served and timed in turns, and what is fastest without giving anything up is offered (`choose`), in words (`text`). Nothing is changed before a yes.
//!
//! What counts as better is here, as rules over what was measured, with no model's name and no card's:
//! - a setup at another level or in another form of the level holds other weights: it is shown apart, and never the one that is offered first;
//! - a setup whose chat is shorter than the person set, or shorter than `ENOUGH` where the one in use has as much, or that holds fewer people at once, is shown and not offered;
//! - two setups nearer than `LEVEL`, or nearer than their own rounds are to each other, are level: the longer chat goes first, then the one in use;
//! - what was measured while something else used the card is said and not offered.

/// Two speeds nearer than this share are level.
const LEVEL: f64 = 0.05;
/// The chat length that is not given up for speed where the setup in use has it.
const ENOUGH: usize = 16_384;
/// A chat longer by this much is worth a line of its own.
const LONGER: f64 = 1.25;
/// The most setups that are tried.
const MOST: usize = 8;

/// What the setups are measured for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum For {
    /// One person's talk: how fast a reply is written.
    #[default]
    Chat,
    /// A coding agent's work: long prompts read, text written again with a change.
    Code,
    /// So many people at once: what all their replies come to.
    Many(usize),
}

/// The settings a setup is started with, each as the flag of `glyd serve` and the key of the config file have it; None: what the plan takes by itself.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Setup {
    pub context: Option<usize>,
    pub users: Option<usize>,
    pub no_draft: bool,
}

/// What the plan of a setup holds, of the loader's own plan (`LoadPlan`).
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    pub level: String,
    /// The table of the parts the level holds the model by, where it is not the family's own (`LoadPlan::rest`): other weights than those of the level's other forms.
    pub form: Option<String>,
    pub context: usize,
    pub users: usize,
    pub drafts: bool,
    /// Every weight is on the graphics card.
    pub whole: bool,
    /// The context at which the card holds the whole model, where the plan took a longer one (`LoadPlan::whole_at`).
    pub whole_at: Option<usize>,
    /// The contexts at which the same card holds the model in another form (`LoadPlan::rest_else`).
    pub other_forms: Vec<usize>,
}

/// A setup to try, and what its plan holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub setup: Setup,
    pub held: Held,
}

impl Candidate {
    /// Whether it holds the same weights as `o`: the level and the form of it.
    fn same_weights(&self, o: &Candidate) -> bool {
        (&self.held.level, &self.held.form) == (&o.held.level, &o.held.form)
    }
}

/// The setups to try, the one in use first (`now`), each once: with drafting and without, at the chat length in use and at the one the plan takes for it by itself; at the length at
/// which the card holds the whole model; and in the level's other forms. `plan` says what a setup holds, as the server would load it; one it refuses is no setup.
/// For so many people at once, places for each of them, and for half, the others waiting.
pub fn setups(now: &Setup, to: For, plan: &dyn Fn(&Setup) -> Result<Held, String>) -> Result<Vec<Candidate>, String> {
    let mut now = now.clone();
    if let For::Many(n) = to {
        now.users = Some(n);
    }
    let held = plan(&now)?;
    let at = |context: Option<usize>, no_draft: bool| Setup { context, no_draft, ..now.clone() };
    let mut asked = vec![at(Some(held.context), !now.no_draft), at(None, !now.no_draft), at(None, now.no_draft)];
    for context in held.whole_at.into_iter().chain(held.other_forms.iter().copied()) {
        asked.extend([at(Some(context), now.no_draft), at(Some(context), !now.no_draft)]);
    }
    if let For::Many(n) = to {
        asked.extend((n > 1).then(|| Setup { users: Some(n.div_ceil(2)), ..now.clone() }));
    }
    let mut out = vec![Candidate { setup: now.clone(), held }];
    for setup in asked {
        let Ok(held) = plan(&setup) else { continue };
        // (a model with nothing to draft by holds the same either way: the same server twice)
        let known = |c: &Candidate| {
            let key = |h: &Held| (h.level.clone(), h.form.clone(), h.context, h.users, h.drafts, h.whole);
            key(&c.held) == key(&held)
        };
        if out.len() < MOST && !out.iter().any(known) {
            out.push(Candidate { setup, held });
        }
    }
    Ok(out)
}

impl Held {
    /// What the loader's plan `lp` holds, for a server started with `no_draft` or without it.
    fn of(lp: &crate::plan::LoadPlan, no_draft: bool) -> Held {
        let head = lp.head.held().is_some();
        Held {
            level: lp.level.to_string(),
            form: lp.rest.as_ref().map(|t| t.words(true).unwrap_or_else(|| t.to_string())),
            context: lp.context,
            users: lp.users,
            // (a draft head or model, or the lookup in the prompt that the plan keeps room for)
            drafts: !no_draft && (head || lp.draft > 0 || lp.guesses > 0),
            whole: lp.experts.is_none() && lp.spread.as_ref().is_none_or(|s| s.host_bytes == 0 && s.dense == 0),
            whole_at: lp.whole_at,
            other_forms: lp.rest_else.iter().map(|(_, context)| *context).collect(),
        }
    }
}

/// What `glyd serve MODEL` would load with the settings `s`, by the loader's own plan. `base`: the other flags that the server is started with, which the plan reads too.
pub fn planned(model: &str, base: &crate::args::Args, s: &Setup) -> Result<Held, String> {
    let mut a = base.clone();
    a.pos = vec!["fit".into(), model.into()];
    a.flags.retain(|(k, _)| !matches!(k.as_str(), "context" | "ctx" | "users" | "no-draft"));
    let number = |n: usize| Some(n.to_string());
    a.flags.extend(s.context.map(|n| ("context".to_string(), number(n))));
    a.flags.extend(s.users.map(|n| ("users".to_string(), number(n))));
    a.flags.extend(s.no_draft.then(|| ("no-draft".to_string(), None)));
    let f = crate::plan::planned(&a).map_err(|r| r.what)?;
    match (f.refusal, f.plan.chosen.and_then(|c| c.load)) {
        (Some(r), _) => Err(r.what),
        (None, Some(lp)) => Ok(Held::of(&lp, s.no_draft)),
        (None, None) => Err("the planner has no plan of the loader's for it".into()),
    }
}

/// The order in which `n` setups are served: each once, then each once more the other way round (A B C, C B A), so that a card that grows warm and a program that comes and goes
/// meet them all alike. The one that ends the first half begins the second, on the server that is up.
pub fn turns(n: usize) -> Vec<usize> {
    (0..n).chain((0..n).rev()).collect()
}

/// The servers those turns start.
pub fn starts(n: usize) -> usize {
    (2 * n).saturating_sub(1)
}

/// What serves the setups and times them: the bench's server and loads (`Servers`), or a test's.
trait Bench {
    /// Whether something else uses the card now, before a server starts.
    fn busy(&mut self) -> bool;
    /// Ends the server that is up, and serves this setup.
    fn serve(&mut self, c: &Candidate) -> Result<(), String>;
    /// One visit's speed, on the server that is up: every setup's first visit is asked the same, and every second one.
    fn visit(&mut self, second: bool) -> Result<f64, String>;
    /// The seconds since the start.
    fn clock(&self) -> f64;
}

/// How many of `n` setups there is time for in `seconds`, where a start takes `start` and a visit `visit`: two at the least, else there is nothing to compare.
fn in_time(n: usize, seconds: f64, start: f64, visit: f64) -> usize {
    let takes = |n: usize| starts(n) as f64 * start + 2.0 * n as f64 * visit;
    (2..=n).rev().find(|&k| takes(k) <= seconds).unwrap_or(2).min(n)
}

/// Every setup of `all` served and timed in turns, for about `seconds`: what came of each that there was time for, and whether something else used the card meanwhile. The time is
/// known once the first is done, and the last setups are left out where it is short. `say`: a line as each is done.
fn run(all: &[Candidate], seconds: f64, bench: &mut dyn Bench, say: &mut dyn FnMut(String)) -> (Vec<Came>, bool) {
    let mut came: Vec<Came> = vec![Came::Speeds(Vec::new()); all.len()];
    let (mut n, mut busy, mut up) = (all.len(), false, None);
    let first = bench.clock();
    let mut order: std::collections::VecDeque<(usize, bool)> = std::collections::VecDeque::from([(0, false)]);
    let mut done = 0;
    while let Some((i, second)) = order.pop_front() {
        done += 1;
        if matches!(came[i], Came::Failed(_)) {
            continue;
        }
        let (mut started, mut went) = (bench.clock(), Ok(()));
        if up != Some(i) {
            busy |= bench.busy();
            started = bench.clock();
            up = None;
            went = bench.serve(&all[i]);
        }
        let ready = bench.clock();
        let speed = went.and_then(|()| {
            up = Some(i);
            bench.visit(second)
        });
        if done == 1 {
            // (the rest of the turns, of as many setups as there is time for)
            let visit = bench.clock() - ready;
            n = in_time(all.len(), seconds - (started - first), ready - started, visit);
            order.extend(turns(n).into_iter().enumerate().skip(1).map(|(k, i)| (i, k >= n)));
            if n < all.len() {
                say(format!("There is time for {n} of the {} setups: --minutes N gives it more.", all.len()));
            }
        }
        let told = match &speed {
            Ok(x) => format!("{x:.0} tokens a second"),
            Err(why) => why.clone(),
        };
        say(format!("{done} of {}: {}: {told}", 2 * n, named(&all[i], all)));
        match (speed, &mut came[i]) {
            (Ok(x), Came::Speeds(of)) => of.push(x),
            (Err(why), c) => {
                *c = Came::Failed(why);
                up = None;
            }
            (Ok(_), Came::Failed(_)) => {}
        }
    }
    came.truncate(n);
    (came, busy)
}

/// What came of a setup.
#[derive(Clone, Debug, PartialEq)]
pub enum Came {
    /// Its rounds' speeds, in tokens a second: of one reply, or of all of them (`For::Many`).
    Speeds(Vec<f64>),
    /// It did not run: why.
    Failed(String),
}

/// A setup that ran, by its speed.
#[derive(Clone, Debug, PartialEq)]
struct Ran {
    at: usize,
    speed: f64,
    /// How far its rounds were from their middle, as a share of it.
    spread: f64,
}

fn ran(came: &[Came]) -> Vec<Ran> {
    let one = |(at, c): (usize, &Came)| {
        let Came::Speeds(x) = c else { return None };
        let (min, max) = (x.iter().copied().fold(f64::INFINITY, f64::min), x.iter().copied().fold(0.0, f64::max));
        let speed = x.iter().sum::<f64>() / x.len().max(1) as f64;
        (!x.is_empty() && min > 0.0 && speed.is_finite()).then(|| Ran { at, speed, spread: (max - min) / 2.0 / speed })
    };
    came.iter().enumerate().filter_map(one).collect()
}

/// Whether `a` is faster than `b` by more than either's rounds were apart, and more than `LEVEL`.
fn faster(a: &Ran, b: &Ran) -> bool {
    a.speed > b.speed * (1.0 + LEVEL.max(a.spread).max(b.spread))
}

/// Why a setup that ran is not offered though it holds the same weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GivesUp {
    /// Its chat is shorter than the one to keep.
    Chat,
    /// It holds fewer people at once.
    Users,
}

/// What a setup gives up of the one in use (the first of `all`). `set`: the chat length that the person set.
fn gives_up(c: &Candidate, now: &Candidate, set: Option<usize>) -> Option<GivesUp> {
    let keep = set.unwrap_or(now.held.context.min(ENOUGH));
    if c.held.context < keep {
        Some(GivesUp::Chat)
    } else if c.held.users < now.held.users {
        Some(GivesUp::Users)
    } else {
        None
    }
}

/// What is offered, by the setups' places among the ones tried.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    /// The fastest at the same quality that gives up nothing; the setup in use where none is faster and none as fast has a longer chat.
    pub best: Option<usize>,
    /// The fastest whose chat is longer than the best's by a quarter or more, where there is one and it is not as fast.
    pub longer: Option<usize>,
    /// Something else used the card: nothing is offered.
    pub busy: bool,
}

impl Choice {
    /// Whether there is something to change: a best that is not the setup in use.
    pub fn changes(&self) -> bool {
        !self.busy && self.best.is_some_and(|b| b != 0)
    }
}

/// What to offer of `all` (the setup in use first) after `came`, each setup's own. `set`: the chat length that the person set, which is not shortened. `busy`: something else used the
/// card meanwhile.
pub fn choose(all: &[Candidate], came: &[Came], set: Option<usize>, busy: bool) -> Choice {
    let ran = ran(came);
    let Some(now) = all.first() else { return Choice { busy, ..Choice::default() } };
    let may: Vec<&Ran> = ran.iter().filter(|r| all[r.at].same_weights(now) && gives_up(&all[r.at], now, set).is_none()).collect();
    // (those that no other is faster than are level; among them the longest chat, then the one in use, then the faster)
    let top: Vec<&&Ran> = may.iter().filter(|r| !may.iter().any(|o| faster(o, r))).collect();
    let best = top.into_iter().max_by(|a, b| {
        let key = |r: &Ran| (all[r.at].held.context, r.at == 0);
        key(a).cmp(&key(b)).then(a.speed.total_cmp(&b.speed))
    });
    let longer = best.and_then(|b| {
        let least = all[b.at].held.context as f64 * LONGER;
        may.iter().filter(|r| all[r.at].held.context as f64 >= least).max_by(|a, b| a.speed.total_cmp(&b.speed)).map(|r| r.at)
    });
    Choice { best: best.map(|r| r.at), longer, busy }
}

/// 17280 as 17,280.
fn thousands(n: usize) -> String {
    let s = n.to_string();
    let first = s.len() % 3;
    let mut out = s[..first].to_string();
    for (i, c) in s[first..].chars().enumerate() {
        if i % 3 == 0 && !out.is_empty() {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A setup in words: what tells it from the others of `all`, and its chat length always.
fn named(c: &Candidate, all: &[Candidate]) -> String {
    let differs = |f: &dyn Fn(&Held) -> String| all.iter().any(|o| f(&o.held) != f(&c.held));
    let mut of = Vec::new();
    if differs(&|h| h.drafts.to_string()) {
        of.push(format!("drafting {}", if c.held.drafts { "on" } else { "off" }));
    }
    of.push(format!("chat length {}", thousands(c.held.context)));
    if differs(&|h| h.users.to_string()) || c.held.users > 1 {
        of.push(if c.held.users == 1 { "one person at a time".into() } else { format!("{} people at once", c.held.users) });
    }
    if differs(&|h| h.whole.to_string()) {
        of.push(if c.held.whole { "all of it on the graphics card" } else { "a part of it in the computer's memory" }.into());
    }
    if differs(&|h| format!("{}{:?}", h.level, h.form)) {
        of.push(match &c.held.form {
            Some(f) => format!("{} ({f})", c.held.level),
            None => c.held.level.clone(),
        });
    }
    of.join(", ")
}

/// What is said before the first server starts. `minutes`: what the starts and the rounds are reckoned to take.
pub fn before(n: usize, card: &str, minutes: f64) -> String {
    let time = if minutes < 1.0 { "less than a minute".to_string() } else { format!("about {:.0} minutes", minutes.ceil()) }
        .replace("about 1 minutes", "about a minute");
    format!("Trying {n} setups on your {card}, {time}. Ctrl-C stops and changes nothing.")
}

/// What came of it, for a person: what is offered, what it was measured against, what else ran and why it is not offered, and what did not run.
pub fn text(all: &[Candidate], came: &[Came], to: For, set: Option<usize>, choice: &Choice) -> String {
    let ran = ran(came);
    let speed = |i: usize| ran.iter().find(|r| r.at == i).map(|r| r.speed);
    let rate = |x: f64| if x < 10.0 { format!("{x:.1}") } else { format!("{x:.0}") };
    let unit = if matches!(to, For::Many(_)) { "tokens a second in all" } else { "tokens a second" };
    let line = |head: &str, i: usize, more: &str| format!("  {head:<30}{:<52}{:>5} {unit}{more}\n", named(&all[i], all), speed(i).map_or("-".into(), rate));
    let mut s = String::new();
    let mut said = Vec::new();
    match choice.best {
        None => s += "None of the setups ran.\n",
        Some(b) => {
            let now = match (b, speed(0)) {
                (0, _) => " (what you have now)".to_string(),
                (_, Some(x)) => format!(" (now: {})", rate(x)),
                (_, None) => " (what you have now did not run)".to_string(),
            };
            s += &line("Best at the same quality:", b, &now);
            said.push(b);
        }
    }
    if let Some(l) = choice.longer {
        s += &line("Longer chat:", l, if l == 0 { " (what you have now)" } else { "" });
        said.push(l);
    }
    let first = all.first();
    for r in ran.iter().filter(|r| !said.contains(&r.at)) {
        let c = &all[r.at];
        let head = match first {
            Some(now) if !c.same_weights(now) => "Other weights, another quality:",
            Some(now) => match gives_up(c, now, set) {
                Some(GivesUp::Chat) => "Shorter chat:",
                Some(GivesUp::Users) => "Fewer people at once:",
                None if r.at == 0 => "What you have now:",
                None => "Also tried:",
            },
            None => "Also tried:",
        };
        s += &line(head, r.at, "");
    }
    for (c, why) in all.iter().zip(came).filter_map(|(c, x)| if let Came::Failed(why) = x { Some((c, why)) } else { None }) {
        s += &format!("  {:<30}{}: {why}\n", "Did not run:", named(c, all));
    }
    if choice.busy {
        s += "Something else used the graphics card meanwhile, so these figures are not a fair answer: nothing is offered. Close it and try again.\n";
    } else if choice.best == Some(0) {
        s += "Nothing that keeps the quality and the chat length is faster: your settings stay as they are.\n";
    }
    s
}

// ---- the command -----------------------------------------------------------------------------------------------------------------------------------

/// The bench's server and loads.
struct Servers {
    /// The model as `glyd serve` is given it, at its level.
    model: String,
    /// What every server is started with besides its setup.
    base: Vec<(String, Option<String>)>,
    to: For,
    up: Option<crate::bench::Tried>,
    began: std::time::Instant,
}

impl Bench for Servers {
    fn busy(&mut self) -> bool {
        self.up = None;
        // (the memory of the server that has just ended is given back within a moment)
        let mut used = crate::bench::card_in_use();
        for _ in 0..4 {
            if !used.0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
            used = crate::bench::card_in_use();
        }
        used.0
    }

    fn serve(&mut self, c: &Candidate) -> Result<(), String> {
        self.up = None;
        let mut flags = self.base.clone();
        flags.push(("context".into(), Some(c.held.context.to_string())));
        flags.push(("users".into(), Some(c.held.users.to_string())));
        flags.extend(c.setup.no_draft.then(|| ("no-draft".to_string(), None)));
        // (what the server said last is why)
        self.up = Some(crate::bench::Tried::start(&self.model, &flags).map_err(|e| last_words(&e.msg))?);
        Ok(())
    }

    fn visit(&mut self, second: bool) -> Result<f64, String> {
        let t = self.up.as_mut().ok_or("no server is up")?;
        t.again(if second { 5_000 } else { 2_000 });
        // (a reply alone; an agent's turns with their long start, and a text written again with a change, each with the time its prompt takes; people at once, all their tokens)
        let of: Vec<Option<f64>> = match self.to {
            For::Chat => (0..3).map(|_| t.speed("short", 1, 256, false)).collect(),
            For::Code => vec![t.speed("agent*3", 1, 192, true), t.speed("edit", 1, 256, true)],
            For::Many(n) => vec![t.speed("short", n, 128, true), t.speed("1k", n, 128, true)],
        };
        let of: Vec<f64> = of.into_iter().collect::<Option<_>>().ok_or("a request to it failed")?;
        // (as many tokens at each speed: the time of all of them)
        Ok(of.len() as f64 / of.iter().map(|x| 1.0 / x).sum::<f64>())
    }

    fn clock(&self) -> f64 {
        self.began.elapsed().as_secs_f64()
    }
}

/// The last line of a server that stopped, which says why.
fn last_words(said: &str) -> String {
    let line = said.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("it stopped");
    crate::ui::clean(line).chars().take(240).collect()
}

/// What a setup is written as in the model's section of the config file: each key and its value. The length and the level are written as they were tried, so that a plan made another
/// day does not take others.
fn keys(c: &Candidate, now: &Candidate) -> Vec<(&'static str, String)> {
    let mut of = vec![("level", c.held.level.clone()), ("context", c.held.context.to_string()), ("no_draft", c.setup.no_draft.to_string())];
    if c.held.users != now.held.users {
        of.push(("users", c.held.users.to_string()));
    }
    of
}

/// `glyd tune MODEL [--for chat|code|many] [--users N] [--minutes N] [--yes] [--json]`. The exit status.
pub fn cmd(a: &crate::args::Args) -> i32 {
    match tune(a) {
        Ok(status) => status,
        Err(r) => {
            crate::ui::Ui::new().refuse(&r);
            r.code
        }
    }
}

fn tune(a: &crate::args::Args) -> Result<i32, crate::ui::Refusal> {
    use crate::args::Args;
    use crate::ui::Refusal;
    let bad = |e: String| Refusal::new(e, "glyd tune MODEL [--for chat|code|many] [--minutes N]");
    let given = a.need(1, "MODEL").map_err(|e| bad(e.msg))?.to_string();
    let users: usize = a.num("users", 0usize).map_err(|e| bad(e.msg))?;
    let to = match (a.flag("for").unwrap_or(if users > 0 { "many" } else { "chat" }), users) {
        ("chat", _) => For::Chat,
        ("code", _) => For::Code,
        ("many", n) => For::Many(if n == 0 { 8 } else { n.min(crate::sched::MAX_USERS) }),
        (other, _) => return Err(bad(format!("--for {other}: chat, code or many (with --users N)"))),
    };
    let minutes: f64 = a.num("minutes", 4.0).map_err(|e| bad(e.msg))?;
    if !(minutes > 0.0 && minutes <= 120.0) {
        return Err(bad(format!("--minutes {minutes}: from 1 to 120")));
    }
    // (what `glyd serve` would start the model with: the environment's settings and the config file's, the model's own section over the others)
    let env = |k: &str| std::env::var(k).ok();
    let file = crate::config::File::load(a, &env).map_err(bad)?;
    let mut flags = a.flags.clone();
    flags.retain(|(k, _)| !matches!(k.as_str(), "for" | "users" | "minutes" | "yes" | "json" | "config"));
    let serve = Args { pos: vec!["serve".into(), given.clone()], flags };
    let merged = crate::config::resolve_with(&serve, file.clone(), &env, &crate::config::ident).map_err(bad)?.args;
    let number = |f: &str| merged.flag(f).and_then(|v| v.trim().parse::<usize>().ok());
    let set = number("context").or(number("ctx"));
    let now = Setup { context: set, users: Some(number("users").unwrap_or(4)), no_draft: merged.has("no-draft") };
    let own = |k: &str| {
        crate::cmdtable::FLAGS.iter().any(|f| f.scope == crate::cmdtable::Scope::Model && f.is(k)) || k == "devices" || k == "host-memory" || k == "host-margin"
    };
    let mut base = merged.clone();
    base.flags.retain(|(k, _)| own(k) && !matches!(k.as_str(), "context" | "ctx" | "users" | "no-draft"));
    // (the model as the planner reads it: a name of the catalog, a file, a quantized release)
    let word = merged.pos[1].clone();
    let mut fit = Args { pos: vec!["fit".into(), word.clone()], flags: base.flags.clone() };
    if let Some(code) = crate::others::resolve_args(&mut fit) {
        return Ok(code);
    }
    crate::models::resolve_args(&mut fit).map_err(bad)?;
    if let Some(code) = crate::gguf::resolve_args(&mut fit).or_else(|| crate::quantized::resolve_args(&mut fit)) {
        return Ok(code);
    }
    let at = |word: &str, level: &str| format!("{}:{level}", crate::levels::split_tag(word).0);
    let first = planned(&fit.pos[1], &base, &now).map_err(|e| Refusal::unsupported(e, "glyd fit MODEL shows each level"))?;
    let (model, planner) = (at(&word, &first.level), at(&fit.pos[1], &first.level));
    let all = setups(&now, to, &|s| planned(&planner, &base, s)).map_err(|e| Refusal::unsupported(e, "glyd fit MODEL shows each level"))?;
    if all.len() < 2 {
        println!("{given} has one setup on this computer ({}): there is nothing to try against it.", named(&all[0], &all));
        return Ok(0);
    }
    let freed = crate::service::make_way(a);
    let (busy, used) = crate::bench::card_in_use();
    if busy {
        crate::service::bring_back(a, &freed);
        let why = format!("something else uses the graphics card now ({used:.0} MiB of its memory), so nothing measured would be a fair answer");
        return Err(Refusal::new(why, "Close it (glyd ps and nvidia-smi show what it is), then try again"));
    }
    let card =
        crate::dev::Dev::probe(0).map_or("this computer".to_string(), |g| g.name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ").to_string());
    eprintln!("{}", before(all.len(), &card, minutes));
    let mut servers = Servers { model, base: base.flags.clone(), to, up: None, began: std::time::Instant::now() };
    let (came, busy) = run(&all, minutes * 60.0, &mut servers, &mut |l| eprintln!("  {l}"));
    drop(servers);
    crate::service::bring_back(a, &freed);
    let all = &all[..came.len()];
    let choice = choose(all, &came, set, busy);
    if a.has("json") {
        println!("{}", json(&given, all, &came, set, &choice));
    } else {
        print!("{}", text(all, &came, to, set, &choice));
    }
    let took = match question(&choice) {
        None => None,
        Some(_) if a.has("yes") => choice.best.filter(|_| choice.changes()),
        Some(_) if a.has("json") || !std::io::IsTerminal::is_terminal(&std::io::stdin()) => None,
        Some(q) => {
            eprint!("{q}");
            let mut line = String::new();
            let read = std::io::stdin().read_line(&mut line).unwrap_or(0);
            answer(if read == 0 { "n" } else { &line }, &choice)
        }
    };
    let Some(c) = took.map(|i| &all[i]) else { return Ok(0) };
    let Some(path) = crate::config::path_of(a.flag("config")) else {
        return Err(Refusal::new("the config file is none (--config, GLYD_CONFIG): there is none to write", "Leave it out, or name a file"));
    };
    // (the section that is the model's already, else one by the name it was given)
    let section = file.sections_for(&given, &crate::config::ident).last().map_or_else(|| crate::levels::split_tag(&given).0.to_string(), |s| s.name.clone());
    for (key, value) in keys(c, &all[0]) {
        crate::config::set_in(&path, Some(&section), key, Some(&value)).map_err(bad)?;
    }
    println!("{given} now starts with: {}. ({}, [model.\"{section}\"])", named(c, all), crate::os::tilde(&path));
    println!("A server that runs already keeps its settings until it is started again.");
    Ok(0)
}

/// What an answer to the question takes: a yes or nothing typed, the best (a yes, the longer chat where that alone is a choice); 2, the longer chat; anything else, nothing.
fn answer(line: &str, choice: &Choice) -> Option<usize> {
    match line.trim().to_ascii_lowercase().as_str() {
        "" | "1" => choice.best.filter(|_| choice.changes()),
        "y" | "yes" => {
            if choice.changes() {
                choice.best
            } else {
                choice.longer
            }
        }
        "2" => choice.longer,
        _ => None,
    }
}

/// `--json`: every setup with what it holds, its rounds and what it gives up, and what is offered.
fn json(model: &str, all: &[Candidate], came: &[Came], set: Option<usize>, choice: &Choice) -> serde_json::Value {
    let rows: Vec<serde_json::Value> = all
        .iter()
        .zip(came)
        .enumerate()
        .map(|(i, (c, x))| {
            let (rounds, failed) = match x {
                Came::Speeds(r) => (r.clone(), None),
                Came::Failed(why) => (Vec::new(), Some(why)),
            };
            serde_json::json!({
                "level": c.held.level, "form": c.held.form, "context": c.held.context, "users": c.held.users, "drafts": c.held.drafts, "whole_on_gpu": c.held.whole,
                "in_use": i == 0, "tokens_per_second": rounds, "failed": failed, "same_weights": c.same_weights(&all[0]),
                "gives_up": gives_up(c, &all[0], set).map(|g| if g == GivesUp::Chat { "chat" } else { "users" }),
            })
        })
        .collect();
    serde_json::json!({"schema": "glyd-tune/1", "model": model, "setups": rows, "best": choice.best, "longer": choice.longer, "busy": choice.busy, "changes": choice.changes()})
}

/// The question, where there is something to change: a yes takes the best, 2 the longer chat.
pub fn question(choice: &Choice) -> Option<&'static str> {
    if choice.busy {
        return None;
    }
    match (choice.changes(), choice.longer.filter(|l| *l != 0)) {
        (true, Some(_)) => Some("Use the first one? [Y/n/2] "),
        (true, None) => Some("Use it? [Y/n] "),
        // (nothing faster, and a longer chat for a little less: that one alone is a choice)
        (false, Some(_)) => Some("Use the longer chat? [y/N] "),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(context: usize, drafts: bool) -> Held {
        Held { level: "wren".into(), form: None, context, users: 1, drafts, whole: true, whole_at: None, other_forms: vec![] }
    }

    fn cand(h: Held) -> Candidate {
        Candidate { setup: Setup { context: Some(h.context), users: None, no_draft: !h.drafts }, held: h }
    }

    fn speeds(of: &[f64]) -> Vec<Came> {
        of.iter().map(|x| Came::Speeds(vec![x * 0.99, x * 1.01])).collect()
    }

    /// A card on which a draft head takes room: without it the chat is longer, and a shorter chat has the whole model on the card.
    fn plan(s: &Setup) -> Result<Held, String> {
        let most = if s.no_draft { 31_040 } else { 17_280 };
        let context = s.context.unwrap_or(most);
        if context > 40_000 {
            return Err("does not fit".into());
        }
        let whole = context <= 12_288;
        let users = s.users.unwrap_or(1);
        Ok(Held { users, whole, whole_at: (!whole).then_some(12_288), other_forms: vec![9_216], ..held(context, !s.no_draft) })
    }

    #[test]
    fn the_setups_are_the_planners_each_once_and_the_one_in_use_first() {
        let all = setups(&Setup::default(), For::Chat, &plan).unwrap();
        let of: Vec<(usize, bool)> = all.iter().map(|c| (c.held.context, c.held.drafts)).collect();
        assert_eq!(of, [(17_280, true), (17_280, false), (31_040, false), (12_288, true), (12_288, false), (9_216, true), (9_216, false)]);
        assert_eq!(all[0].setup, Setup::default());
        // (drafting off in use: drafting on is what is tried against it)
        let off = setups(&Setup { no_draft: true, ..Setup::default() }, For::Chat, &plan).unwrap();
        assert!(!off[0].held.drafts && off[1].held.drafts && off[1].held.context == 31_040);
        // (a model with nothing to draft by, at one length: one setup, and nothing to try)
        let plain = |s: &Setup| Ok(held(s.context.unwrap_or(8192), false));
        assert_eq!(setups(&Setup::default(), For::Chat, &plain).unwrap().len(), 1);
        // (what the plan refuses is no setup; the one in use refused is the refusal)
        assert_eq!(setups(&Setup { context: Some(50_000), ..Setup::default() }, For::Chat, &plan), Err("does not fit".into()));
        // (many at once: places for all, and for half of them)
        let many = setups(&Setup::default(), For::Many(9), &plan).unwrap();
        assert!(many.len() <= MOST && many[0].held.users == 9 && many.iter().any(|c| c.held.users == 5), "{many:?}");
    }

    #[test]
    fn the_turns_go_there_and_back() {
        assert_eq!(turns(3), [0, 1, 2, 2, 1, 0]);
        assert_eq!((starts(3), starts(1), starts(0)), (5, 1, 0));
    }

    #[test]
    fn the_fastest_that_gives_up_nothing_is_offered() {
        let all = [cand(held(17_280, false)), cand(held(17_280, true)), cand(held(31_040, false))];
        let c = choose(&all, &speeds(&[96.0, 118.0, 97.0]), None, false);
        assert_eq!(c, Choice { best: Some(1), longer: Some(2), busy: false });
        assert!(c.changes() && question(&c) == Some("Use the first one? [Y/n/2] "));
        assert_eq!(["\n", "Y\n", "2\n", "n\n", "what?"].map(|l| answer(l, &c)), [Some(1), Some(1), Some(2), None, None]);
        assert_eq!(keys(&all[1], &all[0]), [("level", "wren".to_string()), ("context", "17280".into()), ("no_draft", "false".into())]);
        let j = json("m", &all, &speeds(&[96.0, 118.0, 97.0]), None, &c);
        assert!(j["best"] == 1 && j["longer"] == 2 && j["setups"][0]["in_use"] == true && j["setups"][1]["tokens_per_second"][0].as_f64() > Some(100.0), "{j}");
        // (what is in use is the fastest: nothing to change)
        let slower = choose(&all, &speeds(&[118.0, 96.0, 97.0]), None, false);
        assert_eq!((slower.best, question(&slower)), (Some(0), Some("Use the longer chat? [y/N] ")));
        assert_eq!(["\n", "y", "n"].map(|l| answer(l, &slower)), [None, Some(2), None]);
        let c = choose(&all[..2], &speeds(&[118.0, 96.0]), None, false);
        assert!(c.best == Some(0) && !c.changes() && question(&c).is_none());
    }

    /// Rule 1: other weights are never offered, however fast.
    #[test]
    fn another_level_or_form_is_never_offered() {
        let lower = Held { level: "hummingbird".into(), ..held(17_280, true) };
        let form = Held { form: Some("the head at 4 bits".into()), ..held(17_280, true) };
        let all = [cand(held(17_280, false)), cand(lower), cand(form)];
        let came = speeds(&[96.0, 300.0, 200.0]);
        let c = choose(&all, &came, None, false);
        assert_eq!((c.best, c.longer), (Some(0), None));
        assert_eq!(text(&all, &came, For::Chat, None, &c).matches("Other weights, another quality:").count(), 2);
    }

    /// Rule 2: neither the chat length that the person set nor 16,384 tokens that the setup in use has are given up for speed, nor places for people.
    #[test]
    fn nothing_the_person_has_is_given_up() {
        let all = [cand(held(17_280, false)), cand(held(16_384, true)), cand(held(12_288, true))];
        let came = speeds(&[96.0, 118.0, 200.0]);
        assert_eq!(choose(&all, &came, None, false).best, Some(1), "16,384 is enough");
        assert_eq!(choose(&all, &came, Some(17_280), false).best, Some(0), "17,280 was set");
        assert!(text(&all, &came, For::Chat, None, &choose(&all, &came, None, false)).contains("Shorter chat:"));
        // (one that has less now keeps what it has)
        let small = [cand(held(8_192, false)), cand(held(4_096, true)), cand(held(8_192, true))];
        assert_eq!(choose(&small, &speeds(&[50.0, 200.0, 60.0]), None, false).best, Some(2));
        let places = [cand(Held { users: 8, ..held(17_280, false) }), cand(Held { users: 4, ..held(17_280, false) })];
        assert_eq!(choose(&places, &speeds(&[96.0, 200.0]), None, false).best, Some(0));
    }

    /// Rule 4: within 5%, or within what the rounds themselves were apart, is level: the longer chat, then what is in use.
    #[test]
    fn level_goes_to_the_longer_chat_then_to_what_is_in_use() {
        let all = [cand(held(17_280, true)), cand(held(17_280, false)), cand(held(31_040, false))];
        assert_eq!(choose(&all, &speeds(&[100.0, 102.0, 99.0]), None, false).best, Some(2));
        // (97 is not level with 104, and 100 is)
        assert_eq!(choose(&all, &speeds(&[100.0, 104.0, 97.0]), None, false).best, Some(0));
        assert_eq!(choose(&all[..2], &speeds(&[100.0, 104.0]), None, false).best, Some(0));
        assert_eq!(choose(&all[..2], &speeds(&[100.0, 110.0]), None, false).best, Some(1));
        // (rounds of 90 and 130 are no clear 10%)
        let loose = [Came::Speeds(vec![99.0, 101.0]), Came::Speeds(vec![90.0, 130.0])];
        assert_eq!(choose(&all[..2], &loose, None, false).best, Some(0));
    }

    /// Nothing is offered of what was measured beside another program; a setup that failed is a line; the one in use that failed is not chosen.
    #[test]
    fn a_busy_card_offers_nothing_and_a_failure_is_a_line() {
        let all = [cand(held(17_280, false)), cand(held(17_280, true)), cand(held(31_040, false))];
        let c = choose(&all, &speeds(&[96.0, 118.0, 97.0]), None, true);
        assert!(!c.changes() && question(&c).is_none());
        assert!(text(&all, &speeds(&[96.0, 118.0, 97.0]), For::Chat, None, &c).contains("nothing is offered"));
        let mut came = speeds(&[96.0, 118.0, 97.0]);
        came[1] = Came::Failed("the graphics card ran out of memory".into());
        let c = choose(&all, &came, None, false);
        assert_eq!(c.best, Some(2));
        let t = text(&all, &came, For::Chat, None, &c);
        assert!(t.contains("Did not run:") && t.contains("ran out of memory"), "{t}");
        came[0] = Came::Failed("it stopped".into());
        assert_eq!(choose(&all, &came, None, false).best, Some(2));
        assert_eq!(choose(&all, &[Came::Failed("a".into()), Came::Speeds(vec![]), Came::Speeds(vec![0.0])], None, false).best, None);
    }

    /// A card on which a server takes 10 s to start and a visit 5: setup 1 fails as it starts, the others run at 100 and one more a place.
    struct Fake {
        at: f64,
        up: Option<usize>,
        log: Vec<String>,
        busy_at: Option<usize>,
        fails: Option<usize>,
    }

    impl Bench for Fake {
        fn busy(&mut self) -> bool {
            self.busy_at == Some(self.log.len())
        }
        fn serve(&mut self, c: &Candidate) -> Result<(), String> {
            self.at += 10.0;
            let i = c.held.context / 1000;
            self.up = Some(i);
            self.log.push(format!("serve {i}"));
            if self.fails == Some(i) {
                return Err("out of memory".into());
            }
            Ok(())
        }
        fn visit(&mut self, second: bool) -> Result<f64, String> {
            self.at += 5.0;
            self.log.push(format!("visit {}{}", self.up.unwrap(), if second { " again" } else { "" }));
            Ok(100.0 + self.up.unwrap() as f64)
        }
        fn clock(&self) -> f64 {
            self.at
        }
    }

    fn fake() -> Fake {
        Fake { at: 0.0, up: None, log: vec![], busy_at: None, fails: None }
    }

    #[test]
    fn the_runner_goes_there_and_back_with_as_few_starts_as_it_can() {
        let all: Vec<Candidate> = (0..3).map(|i| cand(held(i * 1000, false))).collect();
        let (mut b, mut said) = (fake(), vec![]);
        let (came, busy) = run(&all, 600.0, &mut b, &mut |l| said.push(l));
        assert_eq!(b.log.join(", "), "serve 0, visit 0, serve 1, visit 1, serve 2, visit 2, visit 2 again, serve 1, visit 1 again, serve 0, visit 0 again");
        assert_eq!((came, busy), (vec![Came::Speeds(vec![100.0; 2]), Came::Speeds(vec![101.0; 2]), Came::Speeds(vec![102.0; 2])], false));
        assert!(said.len() == 6 && said[5].starts_with("6 of 6: chat length 0: 100 tokens"), "{said:?}");
        // (one that fails is not started again, and does not end the rest; the one after it starts its own server)
        let mut b = Fake { fails: Some(1), ..fake() };
        let (came, _) = run(&all, 600.0, &mut b, &mut |_| {});
        assert_eq!(b.log.join(", "), "serve 0, visit 0, serve 1, serve 2, visit 2, visit 2 again, serve 0, visit 0 again");
        assert_eq!(came[1], Came::Failed("out of memory".into()));
        // (another program that comes in between)
        assert!(run(&all, 600.0, &mut Fake { busy_at: Some(4), ..fake() }, &mut |_| {}).1);
    }

    #[test]
    fn what_there_is_no_time_for_is_left_out_and_said() {
        // (three setups take 5 starts and 6 visits, 80 s; two take 3 and 4, 50 s)
        assert_eq!([in_time(3, 80.0, 10.0, 5.0), in_time(3, 79.0, 10.0, 5.0), in_time(3, 1.0, 10.0, 5.0), in_time(1, 9e9, 1.0, 1.0)], [3, 2, 2, 1]);
        let all: Vec<Candidate> = (0..4).map(|i| cand(held(i * 1000, false))).collect();
        let mut said = vec![];
        let (came, _) = run(&all, 60.0, &mut fake(), &mut |l| said.push(l));
        assert_eq!(came.len(), 2);
        assert!(said[0].starts_with("There is time for 2 of the 4 setups") && said.last().unwrap().starts_with("4 of 4"), "{said:?}");
    }

    #[test]
    fn what_a_person_reads() {
        let all = [cand(held(17_280, false)), cand(held(17_280, true)), cand(held(31_040, false)), cand(Held { whole: false, ..held(12_288, true) })];
        let came = speeds(&[96.0, 118.0, 97.0, 130.0]);
        let t = text(&all, &came, For::Chat, None, &choose(&all, &came, None, false));
        println!("{}\n{t}{}", before(4, "RTX 4090", 3.4), question(&choose(&all, &came, None, false)).unwrap());
        assert!(t.starts_with("  Best at the same quality:     drafting on, chat length 17,280, all of it on the graphics card"), "{t}");
        assert!(t.contains("118 tokens a second (now: 96)\n  Longer chat:") && t.contains("What you have now:") && t.contains("Shorter chat:"), "{t}");
        assert_eq!(before(4, "RTX 4090", 3.4), "Trying 4 setups on your RTX 4090, about 4 minutes. Ctrl-C stops and changes nothing.");
        assert!(before(1, "x", 0.3).contains("less than a minute") && before(1, "x", 1.0).contains(", about a minute."));
        assert_eq!([thousands(999), thousands(4096), thousands(1_048_576)], ["999", "4,096", "1,048,576"]);
    }
}
