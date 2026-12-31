//! `glyd tune MODEL`: the settings that are best for a model on this computer, found by trying them. `glyd fit` reckons and this measures: the planner says which setups there are
//! (`setups`), each is served and timed in turns, and what is fastest without giving anything up is offered (`choose`), in words (`text`). Nothing is changed before a yes.
//!
//! What counts as better is here, as rules over what was measured, with no model's name and no card's:
//! - a setup at another level or in another form of the level holds other weights: it is shown apart, and never the one that is offered first;
//! - a setup whose chat is shorter than the one in use has, or that holds fewer people at once, is never the best, however fast: it stands below, with what it costs in words;
//! - two setups nearer than `LEVEL`, or nearer than their own rounds are to each other, are level: the longer chat goes first, then the one in use;
//! - what was measured while something else used the card is said and not offered.

use crate::config::By;

/// Two speeds nearer than this share are level.
const LEVEL: f64 = 0.05;
/// A chat longer by this much is worth a line of its own.
const LONGER: f64 = 1.25;
/// A setup whose best round is this much under another's worst is not asked again.
const BEHIND: f64 = 0.10;
/// Rounds of one setup this far from their middle are said to be uneven.
const UNEVEN: f64 = 0.10;
/// The places of a server that is told nothing of them (`cli::users_of`).
const PLACES: usize = 4;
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
    /// The keys and values of the chats in 12 bits (`--kv lossless`): the same answers, and nothing is guessed ahead.
    pub kv: bool,
}

/// What the plan of a setup holds, of the loader's own plan (`LoadPlan`).
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    pub level: String,
    /// The table of the parts the level holds the model by, where it is not the family's own (`LoadPlan::rest`): other weights than those of the level's other forms.
    pub form: Option<String>,
    pub context: usize,
    pub users: usize,
    /// Its replies are guessed ahead, where the model has something to guess by (which its server says, `Bench::drafts`).
    pub drafts: bool,
    /// The plan has the chats' memory in 12 bits, which it takes where that saves some.
    pub compressed: bool,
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
/// Where it has fewer places than a server has by itself, those too. For so many people at once, places for each of them, and for half, the others waiting.
pub fn setups(now: &Setup, to: For, plan: &dyn Fn(&Setup) -> Result<Held, String>) -> Result<Vec<Candidate>, String> {
    let mut now = now.clone();
    if let For::Many(n) = to {
        now.users = Some(n);
    }
    let held = plan(&now)?;
    let at = |context: Option<usize>, no_draft: bool| Setup { context, no_draft, ..now.clone() };
    let mut asked = vec![at(Some(held.context), !now.no_draft)];
    // (a server of one place is one that some models guess nothing on: as many places as a server has by itself, for one person's sake)
    if !matches!(to, For::Many(_)) && held.users < PLACES {
        asked.push(Setup { users: Some(PLACES), ..at(Some(held.context), false) });
    }
    asked.extend([at(None, !now.no_draft), at(None, now.no_draft)]);
    for context in held.whole_at.into_iter().chain(held.other_forms.iter().copied()) {
        asked.extend([at(Some(context), now.no_draft), at(Some(context), !now.no_draft)]);
    }
    // (the chats' memory in 12 bits, or as it is where they are in use)
    let other = Setup { kv: !now.kv, ..now.clone() };
    asked.push(other.clone());
    asked.extend(now.kv.then_some(Setup { context: Some(held.context), ..other }));
    if let For::Many(n) = to {
        asked.extend((n > 1).then(|| Setup { users: Some(n.div_ceil(2)), ..now.clone() }));
    }
    let (length, whole) = (held.context, held.whole);
    let mut out = vec![Candidate { setup: now.clone(), held }];
    for setup in asked {
        let Ok(held) = plan(&setup) else { continue };
        // (compressed, it is worth a try for what the memory gives: a longer chat, or all of the model on the card)
        if setup.kv && !now.kv && !(held.compressed && (held.context > length || held.whole && !whole)) {
            continue;
        }
        let known = |c: &Candidate| {
            let key = |h: &Held| (h.level.clone(), h.form.clone(), h.context, h.users, h.drafts, h.whole, h.compressed);
            key(&c.held) == key(&held)
        };
        if out.len() < MOST && !out.iter().any(known) {
            out.push(Candidate { setup, held });
        }
    }
    Ok(side_by_side(out))
}

impl Held {
    /// What the loader's plan `lp` holds, for a server started with `no_draft` or without it.
    fn of(lp: &crate::plan::LoadPlan, no_draft: bool) -> Held {
        Held {
            level: lp.level.to_string(),
            form: lp.rest.as_ref().map(|t| t.words(true).unwrap_or_else(|| t.to_string())),
            context: lp.context,
            users: lp.users,
            drafts: !no_draft && !lp.kv12,
            compressed: lp.kv12,
            whole: lp.experts.is_none() && lp.spread.as_ref().is_none_or(|s| s.host_bytes == 0 && s.dense == 0),
            whole_at: lp.whole_at,
            other_forms: lp.rest_else.iter().map(|(_, context)| *context).collect(),
        }
    }
}

/// What `glyd serve MODEL` would load with the settings `s`, by the loader's own plan. `base`: the other flags that the server is started with, which the plan reads too.
pub fn planned(model: &str, base: &crate::args::Args, s: &Setup) -> Result<Held, String> {
    let f = crate::plan::planned(&asked(model, base, s)).map_err(|r| r.what)?;
    match (f.refusal, f.plan.chosen.and_then(|c| c.load)) {
        (Some(r), _) => Err(r.what),
        (None, Some(lp)) => Ok(Held::of(&lp, s.no_draft)),
        (None, None) => Err("the planner has no plan of the loader's for it".into()),
    }
}

/// `glyd fit`'s words for the setup `s`.
fn asked(model: &str, base: &crate::args::Args, s: &Setup) -> crate::args::Args {
    let mut a = base.clone();
    a.pos = vec!["fit".into(), model.into()];
    a.flags.retain(|(k, _)| !matches!(k.as_str(), "context" | "ctx" | "users" | "no-draft" | "kv"));
    let number = |n: usize| Some(n.to_string());
    a.flags.extend(s.context.map(|n| ("context".to_string(), number(n))));
    a.flags.extend(s.users.map(|n| ("users".to_string(), number(n))));
    a.flags.extend(s.no_draft.then(|| ("no-draft".to_string(), None)));
    // (said either way: the variable is not asked)
    a.flags.push(("kv".to_string(), Some(if s.kv { "lossless" } else { "bf16" }.to_string())));
    a
}

/// Whether `b` can be timed on the server of `a`: it holds the same, and `a`'s guesses ahead or as `b` does. A request can say that its reply is not guessed.
fn serves(a: &Candidate, b: &Candidate) -> bool {
    let key = |h: &Held| (h.level.clone(), h.form.clone(), h.context, h.users, h.whole, h.compressed);
    key(&a.held) == key(&b.held) && (a.held.drafts || !b.held.drafts)
}

/// The setups with those that one server serves side by side, each at its first one's place: the one in use stays first.
fn side_by_side(all: Vec<Candidate>) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    for c in all {
        let at = out.iter().rposition(|o| serves(o, &c) || serves(&c, o)).map_or(out.len(), |i| i + 1);
        out.insert(at, c);
    }
    out
}

/// How many servers the setups of `all` take, one after another: those side by side that one serves have one.
fn servers(all: &[Candidate]) -> usize {
    (0..all.len()).filter(|&i| i == 0 || !(serves(&all[i - 1], &all[i]) || serves(&all[i], &all[i - 1]))).count()
}

/// The order in which `n` setups are timed: each once, then each once more the other way round (A B C, C B A), so that a card that grows warm and a program that comes and goes
/// meet them all alike. The one that ends the first half begins the second, on the server that is up.
pub fn turns(n: usize) -> Vec<usize> {
    (0..n).chain((0..n).rev()).collect()
}

/// The starts that those turns take, of setups that take `servers` one after another.
pub fn starts(servers: usize) -> usize {
    (2 * servers).saturating_sub(1)
}

/// What serves the setups and times them: the bench's server and loads (`Servers`), or a test's.
trait Bench {
    /// Whether something else uses the card now, before a server starts.
    fn busy(&mut self) -> bool;
    /// Ends the server that is up, and serves this setup.
    fn serve(&mut self, c: &Candidate) -> Result<(), String>;
    /// Whether the server that is up guesses ahead at all.
    fn drafts(&self) -> bool;
    /// The speed of the setup `c` on the server that is up: every setup's first visit is asked the same, and every second one.
    fn visit(&mut self, c: &Candidate, second: bool) -> Result<f64, String>;
    /// The seconds since the start.
    fn clock(&self) -> f64;
}

/// How many of the setups `all` there is time for in `seconds`, where a start takes `start` and a visit `visit`: two at the least, else there is nothing to compare.
fn in_time(all: &[Candidate], seconds: f64, start: f64, visit: f64) -> usize {
    let takes = |n: usize| starts(servers(&all[..n])) as f64 * start + 2.0 * n as f64 * visit;
    (2..=all.len()).rev().find(|&k| takes(k) <= seconds).unwrap_or(2).min(all.len())
}

/// Whether setup `i` is so far behind one that gives up nothing more than it does that a second round would change nothing: its best round under the other's worst by more than `BEHIND`.
fn behind(i: usize, all: &[Candidate], came: &[Came]) -> bool {
    let rounds = |c: &Came| match c {
        Came::Speeds(x) if !x.is_empty() => Some((x.iter().copied().fold(f64::INFINITY, f64::min), x.iter().copied().fold(0.0, f64::max))),
        _ => None,
    };
    let Some((_, best)) = rounds(&came[i]) else { return false };
    let as_good = |o: &Held, h: &Held| o.context >= h.context && o.users >= h.users;
    let leads = |j: usize| {
        all[j].same_weights(&all[i]) && as_good(&all[j].held, &all[i].held) && rounds(&came[j]).is_some_and(|(worst, _)| best * (1.0 + BEHIND) < worst)
    };
    (0..all.len()).any(|j| j != i && leads(j))
}

/// The setups of `all` that hold what `on` holds have no guesses: its server said so.
fn guesses_nothing(all: &mut [Candidate], on: &Candidate) {
    all.iter_mut().filter(|c| serves(on, c)).for_each(|c| c.held.drafts = false);
}

/// Every setup of `all` served and timed in turns, for about `seconds`: what came of each that there was time for, and whether something else used the card meanwhile. The time is
/// known once the first is done, and the last setups are left out where it is short. `say`: a line as each is done.
fn run(all: &[Candidate], seconds: f64, bench: &mut dyn Bench, say: &mut dyn FnMut(String)) -> (Vec<Came>, bool) {
    let mut came: Vec<Came> = vec![Came::Speeds(Vec::new()); all.len()];
    let (mut n, mut busy, mut up, mut plain_only) = (all.len(), false, None, false);
    let first = bench.clock();
    // (as they are named: a server may say that it guesses nothing, whatever it was asked)
    let mut told_as = all.to_vec();
    let mut order: std::collections::VecDeque<(usize, bool)> = std::collections::VecDeque::from([(0, false)]);
    let (mut done, mut left): (usize, Vec<usize>) = (0, Vec::new());
    loop {
        // (at the end, one that was left out as behind and is no more so, the other's second round being slower than its first)
        let next = order.pop_front().or_else(|| {
            let at = left.iter().position(|&i| !behind(i, &all[..n], &came[..n]))?;
            Some((left.remove(at), true))
        });
        let Some((i, second)) = next else { break };
        done += 1;
        if matches!(came[i], Came::Failed(_)) {
            continue;
        }
        if second && behind(i, &all[..n], &came[..n]) {
            left.push(i);
            continue;
        }
        // (the one without guesses that has a twin with them: not timed where the model turns out to have nothing to guess by, as the two are then one)
        let twin = |j: usize| j != i && serves(&all[j], &all[i]);
        if plain_only && !all[i].held.drafts && (0..n).any(twin) {
            continue;
        }
        let (mut started, mut went) = (bench.clock(), Ok(()));
        if !up.is_some_and(|u: usize| serves(&all[u], &all[i])) {
            busy |= bench.busy();
            started = bench.clock();
            up = None;
            // (the server of its twin with guesses serves both)
            let of = (0..n).find(|&j| twin(j)).unwrap_or(i);
            went = bench.serve(&all[of]);
            if went.is_ok() {
                up = Some(of);
                if all[of].held.drafts && !bench.drafts() {
                    plain_only = true;
                    guesses_nothing(&mut told_as, &all[of]);
                }
            }
        }
        let ready = bench.clock();
        let speed = went.and_then(|()| bench.visit(&all[i], second));
        if done == 1 {
            // (the rest of the turns, of as many setups as there is time for)
            let visit = bench.clock() - ready;
            n = in_time(all, seconds - (started - first), ready - started, visit);
            order.extend(turns(n).into_iter().enumerate().skip(1).map(|(k, i)| (i, k >= n)));
            if n < all.len() {
                say(format!("There is time for {n} of the {} setups: --minutes N gives it more.", all.len()));
            }
        }
        let told = match &speed {
            Ok(x) => format!("{x:.0} tokens a second"),
            Err(why) => why.clone(),
        };
        say(format!("{done} of {}: {}: {told}", 2 * n, named(i, &told_as)));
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

/// What a setup that ran would take away though it holds the same weights: it is no better one then, only a faster one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GivesUp {
    /// Its chat is shorter than the one to keep.
    Chat,
    /// It holds fewer people at once.
    Users,
}

/// What a setup gives up of the one in use, `now`, which gives up nothing. (It is held to what is in use, and to no length that was set: where the plan holds less than that, no setup
/// that has more than now takes anything away.)
fn gives_up(c: &Candidate, now: &Candidate) -> Option<GivesUp> {
    if c.held.context < now.held.context {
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
    /// Those that are faster than the best and give up something the person has (`GivesUp`), the fastest first.
    pub faster_but: Vec<usize>,
    /// Something else used the card: nothing is offered.
    pub busy: bool,
}

impl Choice {
    /// Whether there is something better at no cost: a best that is not the setup in use.
    pub fn changes(&self) -> bool {
        !self.busy && self.best.is_some_and(|b| b != 0)
    }

    /// The setups that can be taken, in the order of their numbers: the first is number 1.
    fn takes(&self) -> Vec<usize> {
        if self.busy {
            return Vec::new();
        }
        self.best.into_iter().chain(self.longer).filter(|i| *i != 0).chain(self.faster_but.iter().copied()).collect()
    }
}

/// What to offer of `all` (the setup in use first) after `came`, each setup's own. `busy`: something else used the
/// card meanwhile.
pub fn choose(all: &[Candidate], came: &[Came], busy: bool) -> Choice {
    let ran = ran(came);
    let Some(now) = all.first() else { return Choice { busy, ..Choice::default() } };
    let (may, costs): (Vec<&Ran>, Vec<&Ran>) = ran.iter().filter(|r| all[r.at].same_weights(now)).partition(|r| gives_up(&all[r.at], now).is_none());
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
    let mut costs: Vec<&Ran> = costs.into_iter().filter(|r| best.is_none_or(|b| faster(r, b))).collect();
    costs.sort_by(|a, b| b.speed.total_cmp(&a.speed));
    Choice { best: best.map(|r| r.at), longer, faster_but: costs.into_iter().map(|r| r.at).collect(), busy }
}

/// What a setup is beside the one in use, in words: how much faster, and what it takes away. (`speeds`: its own, and that of the one in use where that ran.)
fn costs(c: &Held, now: &Held, speeds: (f64, Option<f64>)) -> String {
    let mut of = Vec::new();
    if let (speed, Some(was)) = speeds {
        of.push(match ((speed / was - 1.0) * 100.0).round() as i64 {
            n if n.abs() as f64 <= LEVEL * 100.0 => "as fast".to_string(),
            n if n > 0 => format!("{n}% faster"),
            n => format!("{}% slower", -n),
        });
    }
    if c.context < now.context {
        let share = c.context as f64 * 100.0 / now.context as f64;
        of.push(match share {
            45.0..=55.0 => "half the chat length".to_string(),
            22.0..=28.0 => "a quarter of the chat length".to_string(),
            72.0..=78.0 => "three quarters of the chat length".to_string(),
            // (rounded it would be all of it)
            99.0.. => "a chat a little shorter".to_string(),
            _ => format!("{:.0}% of the chat length", share.max(1.0)),
        });
    }
    if c.users < now.users {
        let people = if c.users == 1 { "one person at a time".to_string() } else { format!("{} people at once", c.users) };
        of.push(format!("{people} instead of {}", now.users));
    }
    of.join(", ")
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

/// A setup of `all` in words, by what differs among them and from the one in use (`all[0]`): a thing that is the same on every line is on none.
fn named(i: usize, all: &[Candidate]) -> String {
    let (h, now) = (&all[i].held, &all[0].held);
    let differs = |f: &dyn Fn(&Held) -> String| all.iter().any(|o| f(&o.held) != f(h));
    let mut of = Vec::new();
    if differs(&|h| h.drafts.to_string()) {
        of.push(format!("drafting {}", if h.drafts { "on" } else { "off" }));
    }
    // (a number is said of the setup in use, and of another where it has more or fewer)
    let people = |n: usize| if n == 1 { "one person at a time".to_string() } else { format!("{n} people at once") };
    match h.context.cmp(&now.context) {
        std::cmp::Ordering::Greater => of.push(format!("longer chat ({})", thousands(h.context))),
        std::cmp::Ordering::Less => of.push(format!("shorter chat ({})", thousands(h.context))),
        std::cmp::Ordering::Equal if i == 0 && differs(&|h| h.context.to_string()) => of.push(format!("chat length {}", thousands(h.context))),
        std::cmp::Ordering::Equal => {}
    }
    if h.users != now.users || i == 0 && differs(&|h| h.users.to_string()) {
        of.push(people(h.users));
    }
    if h.whole != now.whole {
        of.push(if h.whole { "all of it on the graphics card" } else { "a part of it in the computer's memory" }.into());
    }
    if h.compressed != now.compressed || i == 0 && differs(&|h| h.compressed.to_string()) {
        of.push(if h.compressed { "chat memory compressed" } else { "chat memory not compressed" }.into());
    }
    if differs(&|h| format!("{}{:?}", h.level, h.form)) {
        of.push(match &h.form {
            Some(f) => format!("{} ({f})", h.level),
            None => h.level.clone(),
        });
    }
    if of.is_empty() {
        // (one setup alone, or the same but for what is not said)
        of.push(format!("chat length {}", thousands(h.context)));
    }
    of.join(", ")
}

/// How a person at a terminal stops it. (A screen has a way of its own, and leaves this out: service/trying.rs.)
pub(crate) const STOPS: &str = " Ctrl-C stops and changes nothing.";

/// What is said before the first server starts. `minutes`: what it is reckoned to take.
pub fn before(n: usize, card: &str, minutes: f64) -> String {
    let time = match minutes.ceil() as usize {
        _ if minutes < 1.0 => "less than a minute".to_string(),
        1 => "about a minute".into(),
        m => format!("about {m} minutes"),
    };
    format!("Trying {n} setups on your {card}, {time}.{STOPS}")
}

/// `costs` of the setup `i` of `all` beside the first, as they ran.
fn beside(i: usize, all: &[Candidate], ran: &[Ran]) -> String {
    let speed = |at: usize| ran.iter().find(|r| r.at == at).map(|r| r.speed);
    costs(&all[i].held, &all[0].held, (speed(i).unwrap_or(0.0), speed(0)))
}

/// What came of it, for a person: what can be taken, each with its number and its speed first; what is in use; then what is faster and gives something up, what has other weights, and
/// what did not run.
pub fn text(all: &[Candidate], came: &[Came], to: For, choice: &Choice) -> String {
    let ran = ran(came);
    let takes = choice.takes();
    let unit = if matches!(to, For::Many(_)) { "tokens a second in all" } else { "tokens a second" };
    let wide = ran.iter().map(|r| named(r.at, all).chars().count()).max().unwrap_or(0);
    let line = |i: usize, more: &str| {
        let number = takes.iter().position(|t| *t == i).map_or(if i == 0 { "now".to_string() } else { String::new() }, |n| (n + 1).to_string());
        let speed =
            ran.iter().find(|r| r.at == i).map_or("-".to_string(), |r| if r.speed < 10.0 { format!("{:.1}", r.speed) } else { format!("{:.0}", r.speed) });
        format!("  {number:<3} {speed:>5} {unit}   {:<wide$}   {more}", named(i, all)).trim_end().to_string() + "\n"
    };
    let mut s = String::new();
    if ran.is_empty() {
        s += "None of the setups ran.\n";
    } else if choice.busy {
        s += "Something else kept the computer busy meanwhile, so these figures are not a fair answer and nothing is offered. Close it and try again.\n";
    } else if ran.len() == 1 && ran[0].at == 0 && !came.iter().any(|c| matches!(c, Came::Failed(_))) {
        s += "There is nothing to try against what you have now: this model has nothing to guess ahead by.\n";
    } else if choice.best == Some(0) {
        // (one that is faster at this length holds fewer people at once)
        let as_long = choice.faster_but.iter().any(|i| all[*i].held.context >= all[0].held.context);
        s += if as_long { "Nothing is faster that keeps all you have now.\n" } else { "Your settings are already the fastest at this chat length.\n" };
    }
    let ran_at = |i: usize| ran.iter().any(|r| r.at == i);
    let beside = |i: usize| beside(i, all, &ran);
    for i in choice.best.into_iter().chain(choice.longer).filter(|i| *i != 0) {
        s += &line(i, &if Some(i) == choice.best { "best at the same quality".to_string() } else { beside(i) });
    }
    if ran_at(0) {
        s += &line(0, "");
    }
    if !choice.faster_but.is_empty() {
        s += "Faster, but:\n";
        choice.faster_but.iter().for_each(|i| s += &line(*i, &beside(*i)));
    }
    let other: Vec<usize> = ran.iter().map(|r| r.at).filter(|i| !all[*i].same_weights(&all[0])).collect();
    if !other.is_empty() {
        s += "Another quality (other weights):\n";
        other.iter().for_each(|i| s += &line(*i, ""));
    }
    for (i, x) in came.iter().enumerate() {
        if let Came::Failed(why) = x {
            s += &format!("Did not run: {}: {why}\n", named(i, all));
        }
    }
    if let (Some(r), false) = (ran.iter().filter(|r| r.spread > UNEVEN).max_by(|a, b| a.spread.total_cmp(&b.spread)), choice.busy) {
        let (low, high) = (r.speed * (1.0 - r.spread), r.speed * (1.0 + r.spread));
        s += &format!("The timings were uneven: the same setup gave {low:.0} and {high:.0}, so a smaller difference than that is not told. Try again when the computer is quiet.\n");
    }
    s
}

/// The question, where there is something to take: nothing typed takes number 1 where that is better at no cost, and nothing where each has a cost.
pub fn question(choice: &Choice) -> Option<String> {
    let n = choice.takes().len();
    let others: String = (2..=n).map(|i| format!("/{i}")).collect();
    match (n, choice.changes()) {
        (0, _) => None,
        (_, true) => Some(format!("Use 1? [Y/n{others}] ")),
        (_, false) => Some(format!("Use one of them all the same? [N/1{others}] ")),
    }
}

/// "NVIDIA GeForce RTX 4090" as a person says it.
fn short_card(name: &str) -> String {
    name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ").to_string()
}

/// The service's models that made way, loaded again when the command ends, however it ends (but for Ctrl-C: a request that names one loads it then).
struct Freed<'a>(Vec<String>, &'a crate::args::Args);

impl Drop for Freed<'_> {
    fn drop(&mut self) {
        crate::service::bring_back(self.1, &self.0);
    }
}

/// What a setup was measured on: another of one of these, and another setup may be the fastest.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct Place {
    gpu: String,
    driver: String,
    glyd: String,
    /// The model's folder: the revision of a release in the Hub's cache.
    files: String,
}

impl Place {
    fn here(gpu: &str, files: &str) -> Place {
        let driver = crate::cli::driver_version().unwrap_or_default();
        Place { gpu: gpu.to_string(), driver, glyd: env!("CARGO_PKG_VERSION").to_string(), files: files.to_string() }
    }

    /// What is another here than where the settings were found, in words. A thing that one of the two does not know is not said.
    fn differs(&self, found: &Place) -> Vec<String> {
        let mut of = Vec::new();
        for (what, now, was) in
            [("graphics card", &self.gpu, &found.gpu), ("driver", &self.driver, &found.driver), ("version of Glyd", &self.glyd, &found.glyd)]
        {
            if now != was && !now.is_empty() && !was.is_empty() {
                of.push(format!("another {what} ({}, now {})", short_card(was), short_card(now)));
            }
        }
        if self.files != found.files && !self.files.is_empty() && !found.files.is_empty() {
            of.push("other files of the model".to_string());
        }
        of
    }
}

/// What the config file had where a setup was written, kept so that it can be put back (`--undo`), and what was written and where it was measured.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Record {
    model: String,
    file: std::path::PathBuf,
    section: String,
    /// Each key that was written, and its value before, None where it had none.
    before: Vec<(String, Option<String>)>,
    #[serde(default)]
    wrote: Vec<(String, String)>,
    /// Where it was measured; and where a start last said that it was measured elsewhere.
    #[serde(default)]
    found: Place,
    #[serde(default)]
    told: Option<Place>,
}

impl Record {
    /// Where the one of `model` is.
    fn path(model: &str) -> std::path::PathBuf {
        Record::path_in(&crate::service::state_dir().join("tuned"), model)
    }

    /// Under the model's name; or under another name that it was tuned by, where that is the only one there is.
    fn path_in(dir: &std::path::Path, model: &str) -> std::path::PathBuf {
        let slug: String = model.chars().map(|c| if c.is_ascii_alphanumeric() || ".-".contains(c) { c } else { '_' }).collect();
        let own = dir.join(format!("{slug}.json"));
        if own.exists() {
            return own;
        }
        let of = crate::config::ident(model);
        let same = |at: &std::path::PathBuf| Record::read(at).is_some_and(|r| crate::config::ident(&r.model) == of);
        std::fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path()).find(same).unwrap_or(own)
    }

    fn read(at: &std::path::Path) -> Option<Record> {
        serde_json::from_str(&std::fs::read_to_string(at).ok()?).ok()
    }

    /// Keeps it. What an older one of the same section has from before stays, as that is the file before the first of several.
    fn keep(mut self) -> Result<Record, String> {
        let older = Record::read(&Record::path(&self.model));
        if let Some(older) = older.filter(|o| o.file == self.file && o.section == self.section) {
            self.before.retain(|(k, _)| older.before.iter().all(|(o, _)| o != k));
            self.before.extend(older.before);
        }
        self.write()?;
        Ok(self)
    }

    fn write(&self) -> Result<(), String> {
        let path = Record::path(&self.model);
        let wrong = |e: std::io::Error| format!("{}: {e}", crate::os::tilde(&path));
        std::fs::create_dir_all(path.parent().unwrap_or(std::path::Path::new("."))).map_err(wrong)?;
        std::fs::write(&path, serde_json::to_string(self).unwrap_or_default()).map_err(wrong)
    }

    /// The line of a start at `here` where the settings were measured elsewhere. None: they were measured here, a start here has said it, or the file has others by now (`file`).
    fn elsewhere(&self, here: &Place, file: &crate::config::File) -> Option<String> {
        let differs = here.differs(&self.found);
        let theirs = !self.wrote.is_empty() && self.wrote.iter().all(|(k, v)| had(file, &self.model, k).as_ref() == Some(v));
        (theirs && !differs.is_empty() && self.told.as_ref() != Some(here))
            .then(|| format!("Its settings are those glyd tune found with {}: glyd tune {} looks again.", differs.join(" and "), self.model))
    }
}

/// What a start of `model` on the GPU `gpu` from the folder `dir` says once where its settings were measured on another GPU, driver, version of Glyd or files. The folder is noted for
/// `glyd tune`, which is told of it by its own servers' starts.
pub(crate) fn started(a: &crate::args::Args, dir: &std::path::Path, gpu: &str) -> Option<String> {
    let files = dir.file_name()?.to_string_lossy().into_owned();
    crate::plan::note_files(&files);
    let model = a.pos.get(1).map(|m| crate::plan::given_for(m).unwrap_or_else(|| m.clone()))?;
    let of = crate::config::ident(&model).0;
    let records = std::fs::read_dir(crate::service::state_dir().join("tuned")).ok()?;
    let mut records = records.flatten().filter_map(|f| Record::read(&f.path()));
    let mut r = records.find(|r| crate::config::ident(&r.model).0 == of)?;
    let file = crate::config::File::load(a, &|k| std::env::var(k).ok()).ok().filter(|_| crate::config::path_of(a.flag("config")).as_ref() == Some(&r.file))?;
    let here = Place::here(gpu, &files);
    let line = r.elsewhere(&here, &file)?;
    r.told = Some(here);
    // (it is said again at the next start where this cannot be written)
    let _ = r.write();
    Some(line)
}

/// What `file` has for `key` in the model's own section, as `glyd config set` takes it.
fn had(file: &crate::config::File, model: &str, key: &str) -> Option<String> {
    let section = *file.sections_for(model, &crate::config::ident).last()?;
    if key == "level" {
        return section.level.clone();
    }
    let flag = crate::cmdtable::FLAGS.iter().find(|f| f.key() == key)?;
    let value = section.set.iter().rev().find(|(name, _)| *name == flag.name)?.1.clone();
    Some(match (flag.kind(), value) {
        (crate::cmdtable::Kind::Switch, v) => v.is_some().to_string(),
        (_, v) => v?,
    })
}

/// The keys of a model's section that `keys` writes, and so the ones that `--undo` takes back.
const WRITES: [&str; 5] = ["level", "context", "no_draft", "users", "kv"];

/// What `--undo` takes back of the record `text`, for `model` in the config file at `path`: each key and its value before. The record is a file that other programs can write to: a
/// key that `glyd tune` does not write is left out, and a section that is not the model's, or another file, is refused.
fn taken_back(text: &str, model: &str, path: &std::path::Path) -> Result<(String, Vec<(&'static str, Option<String>)>), String> {
    let r: Record = serde_json::from_str(text).map_err(|e| format!("what glyd tune noted of {model} cannot be read: {e}"))?;
    if r.file != path {
        return Err(format!("glyd tune wrote for {model} to another config file: name it with --config"));
    }
    if crate::config::ident(&r.section).0 != crate::config::ident(model).0 {
        return Err(format!("what glyd tune noted of {model} names the section of another model: nothing is changed"));
    }
    let of = |k: &'static str| r.before.iter().find(|(name, _)| name == k).map(|(_, v)| (k, v.clone()));
    Ok((r.section.clone(), WRITES.into_iter().filter_map(of).collect()))
}

/// `--undo`: the model's section of the config file at `path` as it was before `glyd tune` wrote to it.
fn undo(model: &str, path: Option<&std::path::Path>) -> Result<(), String> {
    let path = path.ok_or("the config file is none (--config, GLYD_CONFIG): there is nothing to take back")?;
    let record = Record::path(model);
    let Ok(text) = std::fs::read_to_string(&record) else { return Err(format!("glyd tune has written nothing for {model}: there is nothing to take back")) };
    let (section, before) = taken_back(&text, model, path)?;
    for (key, value) in &before {
        crate::config::set_in(path, Some(&section), key, value.as_deref(), By::Asked)?;
    }
    std::fs::remove_file(&record).map_err(|e| format!("{}: {e}", crate::os::tilde(&record)))?;
    println!("Taken back: {model} starts as it did before glyd tune ({}).", crate::os::tilde(path));
    Ok(())
}

/// What an answer to the question takes: a number, the setup of that number; a yes, number 1; nothing typed, number 1 where that is better at no cost; anything else, nothing.
fn answer(line: &str, choice: &Choice) -> Option<usize> {
    let takes = choice.takes();
    match line.trim().to_ascii_lowercase().as_str() {
        "" => takes.first().copied().filter(|_| choice.changes()),
        // (where each one takes something away, which of several is meant is said by its number)
        "y" | "yes" => takes.first().copied().filter(|_| choice.changes() || takes.len() == 1),
        n => n.parse::<usize>().ok().and_then(|n| takes.get(n.checked_sub(1)?).copied()),
    }
}

// ---- the command -----------------------------------------------------------------------------------------------------------------------------------

/// What a setup's server is given of the settings that `glyd serve` would start the model with, besides the setup itself: what its plan and its speed hang on, and what restricts it.
/// The rest is of other callers than the bench, which is the one there is, with a key made for the run: who may reach the server (addresses, hosts, origins, certificates, the
/// person's keys), what it writes down (logs, files, events), its other ports and routes, and how much of a crowd it lets in.
const PASSED: &[&str] = &[
    // (it asks nothing of the network where the person said so, and fetches from no host they did not name)
    "offline",
    "allowed-media-domains",
    // (where it runs and how much it may take)
    "device",
    "devices",
    "collectives",
    "host-margin",
    "host-memory",
    "kv-host-memory",
    "load-mode",
    "media-memory",
    // (what its replies are, which its guesses are right or wrong by)
    "chat-template",
    "chat-template-kwargs",
    "exact-replies",
    "frequency-penalty",
    "min-p",
    "no-think",
    "presence-penalty",
    "reasoning-budget",
    "reasoning-budget-message",
    "repetition-penalty",
    "samplers",
    "temperature",
    "top-k",
    "top-p",
    // (how its steps are filled)
    "long-prefill-token-threshold",
    "long-prefill-token-threshold-adaptive",
    "max-long-partial-prefills",
    "max-num-active-seqs",
    "prefill-schedule-interval",
];

/// The flags of `merged` (what `glyd serve` would start with) that a setup's server is given (`PASSED`), each by its own name.
fn passed(merged: &crate::args::Args) -> Vec<(String, Option<String>)> {
    let own = |k: &str| crate::cmdtable::FLAGS.iter().find(|f| f.is(k) && PASSED.contains(&f.name)).map(|f| f.name.to_string());
    merged.flags.iter().filter_map(|(k, v)| Some((own(k)?, v.clone()))).collect()
}

/// What others do that spoils what is timed now, in words: work on the card or on the processor, or memory of the card taken or let go since the start, when they held `before` MiB.
/// Memory that is merely held spoils nothing: the plan reckons with what is left.
fn disturbs(now: &crate::bench::Others, before: f64) -> Option<String> {
    if now.card > 10.0 {
        Some(format!("something else works on the graphics card ({:.0}% of its time)", now.card))
    } else if now.cpu > 50.0 {
        Some(format!("something else keeps the processor busy ({:.0}% of it)", now.cpu))
    } else if (now.used_mib - before).abs() > 1024.0 {
        Some("another program took memory of the graphics card, or let it go".into())
    } else {
        None
    }
}

/// The bench's server and loads.
struct Servers {
    /// The model as `glyd serve` is given it, at its level.
    model: String,
    /// What every server is started with besides its setup.
    base: Vec<(String, Option<String>)>,
    to: For,
    /// The setups whose servers said that they guess nothing.
    plain: Vec<Candidate>,
    up: Option<crate::bench::Tried>,
    /// The card's memory that others held as it began, in MiB.
    used: f64,
    began: std::time::Instant,
}

impl Bench for Servers {
    fn busy(&mut self) -> bool {
        self.up = None;
        // (the server that has just ended lets its memory go within a moment)
        let mut now = crate::bench::others_now();
        for _ in 0..4 {
            if disturbs(&now, self.used).is_none() {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
            now = crate::bench::others_now();
        }
        disturbs(&now, self.used).is_some()
    }

    fn serve(&mut self, c: &Candidate) -> Result<(), String> {
        self.up = None;
        let mut flags = self.base.clone();
        flags.push(("context".into(), Some(c.held.context.to_string())));
        flags.push(("users".into(), Some(c.held.users.to_string())));
        flags.extend(c.setup.no_draft.then(|| ("no-draft".to_string(), None)));
        flags.extend(c.setup.kv.then(|| ("kv".to_string(), Some("lossless".to_string()))));
        // (what the server said last is why)
        let up = crate::bench::Tried::start(&self.model, &flags).map_err(|e| last_words(&e.msg))?;
        if c.held.drafts && !up.drafts() {
            self.plain.push(c.clone());
        }
        self.up = Some(up);
        Ok(())
    }

    fn drafts(&self) -> bool {
        self.up.as_ref().is_some_and(|t| t.drafts())
    }

    fn visit(&mut self, c: &Candidate, second: bool) -> Result<f64, String> {
        let plain = !c.held.drafts;
        let t = self.up.as_mut().ok_or("no server is up")?;
        // (its twin on the same server is asked other texts where the time to read them counts, as the server keeps what it has read)
        let other = if plain && self.to != For::Chat { 500 } else { 0 };
        t.again(if second { 5_000 } else { 2_000 } + other);
        // (a reply alone; an agent's turns with their long start, and a text written again with a change, each with the time its prompt takes; people at once, all their tokens)
        let of: Vec<Option<f64>> = match self.to {
            For::Chat => (0..3).map(|_| t.speed("short", 1, 256, false, plain)).collect(),
            For::Code => vec![t.speed("agent*3", 1, 192, true, plain), t.speed("edit", 1, 256, true, plain)],
            For::Many(n) => vec![t.speed("short", n, 128, true, plain), t.speed("1k", n, 128, true, plain)],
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

/// The settings that make `c` of the setup in use, `now`, each as `glyd config set` takes it: no more than it takes, as what is written holds from then on whatever else changes.
/// `alone`: what would load with `c`'s drafting and places and nothing else written; None where that is not known. The level and the chat length are written where it is another.
fn keys(c: &Candidate, now: &Candidate, alone: Option<&Held>) -> Keys {
    let mut of = Vec::new();
    if alone.is_none_or(|h| h.level != c.held.level) {
        of.push(("level", c.held.level.clone()));
    }
    if alone.is_none_or(|h| h.context != c.held.context) {
        of.push(("context", c.held.context.to_string()));
    }
    if c.setup.no_draft != now.setup.no_draft {
        of.push(("no_draft", c.setup.no_draft.to_string()));
    }
    if c.held.users != now.held.users {
        of.push(("users", c.held.users.to_string()));
    }
    if c.setup.kv != now.setup.kv {
        of.push(("kv", if c.setup.kv { "lossless" } else { "bf16" }.to_string()));
    }
    of
}

/// What a choice writes: each key and its value.
type Keys = Vec<(&'static str, String)>;

/// The question `q` put by `put`, which gives back the line typed, under what each choice sets (`lists`). The setup taken.
fn ask(q: &str, choice: &Choice, lists: &[(usize, Keys)], put: &mut dyn FnMut(&str) -> String) -> Option<usize> {
    let sets =
        |(n, (_, l)): (usize, &(usize, Keys))| format!("{} sets {}.\n", n + 1, l.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", "));
    let words: String = lists.iter().enumerate().map(sets).collect();
    answer(&put(&format!("{words}{q}")), choice)
}

/// Writes `mine`, and no more, into the section `section` of the config file at `path`, after `keep` has noted what was there. `then`: the file's text as it was read at the start (None:
/// there was none); where it is another by now, nothing is written or noted, as what was found, and what the person was shown, is of the file as it was.
fn write_down(
    path: &std::path::Path,
    then: Option<&str>,
    section: &str,
    mine: &Keys,
    by: By,
    keep: &mut dyn FnMut() -> Result<(), String>,
) -> Result<(), String> {
    if std::fs::read_to_string(path).ok().as_deref() != then {
        return Err("Your settings file changed meanwhile; nothing was written. Run it again.".into());
    }
    // (one change, made of the text that was read at the start)
    let all: Vec<(&str, Option<&str>)> = mine.iter().map(|(key, value)| (*key, Some(value.as_str()))).collect();
    let made = crate::config::changed_from(path, then.unwrap_or_default().to_string(), Some(section), &all)?;
    keep()?;
    made.write(by)
}

/// Set where the background service runs it for a screen (src/service/trying.rs): with `--json`, the person's choice then comes as a line on the input, after the choices went out. Its
/// value: the chat length and the places which that service loads the model with where nothing sets them, `{"context": N, "users": N}`.
pub(crate) const ASKED: &str = "GLYD_TUNE_ASKED";

/// `glyd tune MODEL [--for chat|code|many] [--users N] [--minutes N] [--yes] [--json]`. The exit status.
pub fn cmd(a: &crate::args::Args) -> i32 {
    match tune(a, crate::code::not_for_the_agent()) {
        Ok(status) => status,
        Err(r) => {
            crate::ui::Ui::new().refuse(&r);
            r.code
        }
    }
}

/// `not_here`: why this shell may not change Glyd's settings, where it may not (a coding agent's: `code::not_for_the_agent`). It is looked at before anything else is: no model makes way,
/// and nothing is written or taken back.
fn tune(a: &crate::args::Args, not_here: Option<String>) -> Result<i32, crate::ui::Refusal> {
    use crate::args::Args;
    use crate::ui::Refusal;
    if let Some(why) = not_here {
        return Err(Refusal::new(why, ""));
    }
    let bad = |e: String| Refusal::new(e, "glyd tune MODEL [--for chat|code|many] [--minutes N]");
    let given = a.need(1, "MODEL").map_err(|e| bad(e.msg))?.to_string();
    let users: usize = a.num("users", 0usize).map_err(|e| bad(e.msg))?;
    let to = match (a.flag("for").unwrap_or(if users > 0 { "many" } else { "chat" }), users) {
        ("chat", _) => For::Chat,
        ("code", _) => For::Code,
        ("many", n) => For::Many(if n == 0 { 8 } else { n.min(crate::sched::MAX_USERS) }),
        (other, _) => return Err(bad(format!("--for {other}: chat, code or many (with --users N)"))),
    };
    if a.has("undo") {
        let path = crate::config::path_of(a.flag("config"));
        return undo(&given, path.as_deref()).map(|()| 0).map_err(bad);
    }
    let minutes: f64 = a.num("minutes", 4.0).map_err(|e| bad(e.msg))?;
    if !(minutes > 0.0 && minutes <= 120.0) {
        return Err(bad(format!("--minutes {minutes}: from 1 to 120")));
    }
    // (what `glyd serve` would start the model with: the environment's settings and the config file's, the model's own section over the others)
    let env = |k: &str| std::env::var(k).ok();
    // (its text first: a change from here on is one that what is found does not know of)
    let path = crate::config::path_of(a.flag("config"));
    let text_then = path.as_deref().and_then(|p| std::fs::read_to_string(p).ok());
    let file = crate::config::File::load(a, &env).map_err(bad)?;
    let mut flags = a.flags.clone();
    flags.retain(|(k, _)| !matches!(k.as_str(), "for" | "users" | "minutes" | "yes" | "json" | "config"));
    let serve = Args { pos: vec!["serve".into(), given.clone()], flags };
    let merged = crate::config::resolve_with(&serve, file.clone(), &env, &crate::config::ident).map_err(bad)?.args;
    let number = |f: &str| merged.flag(f).and_then(|v| v.trim().parse::<usize>().ok());
    let set = number("context").or(number("ctx"));
    let screen: Option<serde_json::Value> = env(ASKED).filter(|_| a.has("json")).map(|t| serde_json::from_str(&t).unwrap_or_default());
    let usual = |k: &str| screen.as_ref().and_then(|v| v[k].as_u64()).map(|n| n as usize);
    let length = set.or(usual("context"));
    let places = number("users").or(usual("users")).unwrap_or(PLACES);
    let now = Setup { context: length, users: Some(places), no_draft: merged.has("no-draft"), kv: merged.flag("kv") == Some("lossless") };
    if merged.has("offline") {
        crate::net::set_offline();
    }
    let base = Args { pos: merged.pos.clone(), flags: passed(&merged) };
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
        println!("{given} has one setup on this computer ({}): there is nothing to try against it.", named(0, &all));
        return Ok(0);
    }
    let mut freed = Freed(crate::service::make_way(a), a);
    if screen.is_some() {
        // (the service has it loaded again once it has read what was chosen)
        freed.0.clear();
    }
    let others = crate::bench::others_now();
    if let Some(why) = disturbs(&others, others.used_mib) {
        return Err(Refusal::new(format!("{why}, so nothing measured now would be a fair answer"), "Close it, or wait until it is done, then try again"));
    }
    if others.used_mib > 1024.0 {
        let gb = others.used_mib * 1048576.0 / 1e9;
        eprintln!("Other programs hold {gb:.1} GB of the graphics card's memory: what is found is for what they leave.");
    }
    let card = crate::dev::Dev::probe(0).map_or("this computer".to_string(), |g| g.name);
    // (by what the model's last start here took; a visit is about ten seconds. Where it never started here, what it may take)
    let start = crate::plan::last_start(&fit.pos[1], &first.level, &card);
    let reckoned = start.map_or(minutes, |s| ((starts(servers(&all)) as f64 * (s + 2.0) + all.len() as f64 * 20.0) / 60.0).min(minutes));
    eprintln!("{}", before(all.len(), &short_card(&card), reckoned));
    let mut servers = Servers { model, base: base.flags.clone(), to, up: None, plain: Vec::new(), used: others.used_mib, began: std::time::Instant::now() };
    let (came, busy) = run(&all, minutes * 60.0, &mut servers, &mut |l| eprintln!("  {l}"));
    let plain = std::mem::take(&mut servers.plain);
    drop(servers);
    let mut all = all;
    all.truncate(came.len());
    plain.iter().for_each(|on| guesses_nothing(&mut all, on));
    let all = &all[..];
    // (the plan's next figures are by what one person's replies came to, those not guessed ahead)
    if to == For::Chat && !busy {
        for (c, x) in all.iter().zip(&came).filter(|(c, _)| !c.held.drafts) {
            if let Came::Speeds(x) = x {
                crate::plan::tried(&asked(&planner, &base, &c.setup), x);
            }
        }
    }
    let choice = choose(all, &came, busy);
    let terminal = std::io::IsTerminal::is_terminal(&std::io::stdin()) && std::io::IsTerminal::is_terminal(&std::io::stderr());
    // (what each choice writes, worked out once: what is shown is what is written)
    let lists: Vec<(usize, Keys)> = (choice.takes().into_iter())
        .map(|i| {
            let alone = planned(&fit.pos[1], &base, &Setup { context: length, ..all[i].setup.clone() }).ok();
            (i, keys(&all[i], &all[0], alone.as_ref()))
        })
        .collect();
    // (the section that is the model's already, else one by the name it was given)
    let section = file.sections_for(&given, &crate::config::ident).last().map_or_else(|| crate::levels::split_tag(&given).0.to_string(), |s| s.name.clone());
    let words = text(all, &came, to, &choice);
    if a.has("json") {
        println!("{}", json(&given, all, &came, &choice, (&section, &lists), &words));
    } else {
        print!("{words}");
    }
    let typed = || {
        let mut line = String::new();
        let read = std::io::stdin().read_line(&mut line).unwrap_or(0);
        if read == 0 {
            "n".to_string()
        } else {
            line
        }
    };
    let took = match question(&choice) {
        None => None,
        Some(_) if screen.is_some() => answer(&typed(), &choice),
        Some(_) if a.has("yes") => answer("", &choice),
        Some(_) if a.has("json") || !terminal => None,
        Some(q) => ask(&q, &choice, &lists, &mut |words| {
            eprint!("{words}");
            typed()
        }),
    };
    let Some((i, mine)) = took.and_then(|i| lists.iter().find(|l| l.0 == i)) else { return Ok(0) };
    let Some(path) = path else {
        return Err(Refusal::new("the config file is none (--config, GLYD_CONFIG): there is none to write", "Leave it out, or name a file"));
    };
    let record = Record {
        model: given.clone(),
        file: path.clone(),
        section: section.clone(),
        before: mine.iter().map(|(k, _)| (k.to_string(), had(&file, &given, k))).collect(),
        wrote: mine.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
        found: Place::here(&card, &crate::plan::last_files(&fit.pos[1], &all[0].held.level, &card).unwrap_or_default()),
        told: None,
    };
    // (a person's word only where they were shown these lines and said yes to them at a terminal)
    let by = if terminal && !a.has("yes") { By::Person } else { By::Asked };
    write_down(&path, text_then.as_deref(), &section, mine, by, &mut || record.clone().keep().map(|_| ())).map_err(|e| Refusal::new(e, ""))?;
    println!("Written for {given}: {}, in {}. To take it back: glyd tune {given} --undo", named(*i, all), crate::os::tilde(&path));
    if !freed.0.is_empty() {
        println!("The background service takes it up when it starts again: glyd service restart");
    }
    Ok(0)
}

/// `--json`: every setup with what it holds, its rounds and what it gives up, and what is offered.
/// `section`, `lists`: where each choice writes and what it sets. `words`: what came of it for a person (`text`).
fn json(model: &str, all: &[Candidate], came: &[Came], choice: &Choice, (section, lists): (&str, &[(usize, Keys)]), words: &str) -> serde_json::Value {
    let choices: Vec<serde_json::Value> = (lists.iter().enumerate())
        .map(|(n, (i, l))| {
            let sets = l.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", ");
            let more = if choice.best == Some(*i) { String::new() } else { format!(": {}", beside(*i, all, &ran(came))) };
            serde_json::json!({"n": n + 1, "setup": i, "label": format!("Use {}: {}{more} (sets {sets})", n + 1, named(*i, all)), "sets": l})
        })
        .collect();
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
                "level": c.held.level, "form": c.held.form, "context": c.held.context, "users": c.held.users, "drafts": c.held.drafts, "compressed": c.held.compressed, "whole_on_gpu": c.held.whole,
                "in_use": i == 0, "tokens_per_second": rounds, "failed": failed, "same_weights": c.same_weights(&all[0]),
                "gives_up": gives_up(c, &all[0]).map(|g| if g == GivesUp::Chat { "chat" } else { "users" }),
            })
        })
        .collect();
    serde_json::json!({"schema": "glyd-tune/1", "model": model, "text": words, "section": section, "choices": choices, "setups": rows, "best": choice.best, "longer": choice.longer, "faster_but": choice.faster_but, "busy": choice.busy, "changes": choice.changes()})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(context: usize, drafts: bool) -> Held {
        Held { level: "wren".into(), form: None, context, users: 1, drafts, compressed: false, whole: true, whole_at: None, other_forms: vec![] }
    }

    fn cand(h: Held) -> Candidate {
        Candidate { setup: Setup { context: Some(h.context), users: None, no_draft: !h.drafts && !h.compressed, kv: h.compressed }, held: h }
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
        let users = s.users.unwrap_or(PLACES);
        Ok(Held { users, whole, whole_at: (!whole).then_some(12_288), other_forms: vec![9_216], ..held(context, !s.no_draft) })
    }

    #[test]
    fn the_setups_are_the_planners_each_once_and_the_one_in_use_first() {
        let all = setups(&Setup::default(), For::Chat, &plan).unwrap();
        let of: Vec<(usize, bool)> = all.iter().map(|c| (c.held.context, c.held.drafts)).collect();
        assert_eq!(of, [(17_280, true), (17_280, false), (31_040, false), (12_288, true), (12_288, false), (9_216, true), (9_216, false)]);
        assert_eq!((servers(&all), starts(servers(&all))), (4, 7));
        assert_eq!(all[0].setup, Setup::default());
        // (drafting off in use: drafting on is what is tried against it)
        let off = setups(&Setup { no_draft: true, ..Setup::default() }, For::Chat, &plan).unwrap();
        assert!(!off[0].held.drafts && off[0].held.context == 31_040 && off[1].held.drafts && off[1].held.context == 31_040, "{off:?}");
        // (a model with nothing to draft by, at one length: one setup, and nothing to try)
        let plain = |s: &Setup| Ok(held(s.context.unwrap_or(8192), false));
        assert_eq!(setups(&Setup::default(), For::Chat, &plain).unwrap().len(), 1);
        // (what the plan refuses is no setup; the one in use refused is the refusal)
        assert_eq!(setups(&Setup { context: Some(50_000), ..Setup::default() }, For::Chat, &plan), Err("does not fit".into()));
        // (one place now: four too, with guesses)
        let one = setups(&Setup { users: Some(1), no_draft: true, ..Setup::default() }, For::Code, &plan).unwrap();
        assert!(one[0].held.users == 1 && one.iter().any(|c| c.held.users == 4 && c.held.drafts && !c.setup.no_draft), "{one:?}");
        assert!(all.iter().all(|c| c.held.users == 4));
        // (the chats' memory in 12 bits: where the plan has it so and the chat is longer for it, and nothing is guessed ahead there)
        let packs = |s: &Setup| {
            let h = plan(&Setup { no_draft: s.no_draft || s.kv, ..s.clone() })?;
            Ok(if s.kv { Held { context: s.context.unwrap_or(37_000), compressed: true, drafts: false, ..h } } else { h })
        };
        let with = |now: &Setup, plan: &dyn Fn(&Setup) -> Result<Held, String>| setups(now, For::Chat, plan).unwrap();
        let mine = with(&Setup::default(), &packs);
        let at = mine.iter().position(|c| c.held.compressed).unwrap();
        assert!(mine.iter().filter(|c| c.held.compressed).count() == 1 && mine[at].setup.kv && !mine[at].held.drafts, "{mine:?}");
        assert_eq!(named(at, &mine), "drafting off, longer chat (37,000), chat memory compressed");
        assert_eq!(keys(&mine[at], &mine[0], Some(&mine[at].held)), [("kv", "lossless".to_string())]);
        assert_eq!(asked("a/x", &crate::args::Args { pos: vec![], flags: vec![] }, &mine[at].setup).flag("kv"), Some("lossless"));
        // (not where the plan leaves it as it is, nor where the chat is no longer for it; and the other way where it is in use)
        assert!(with(&Setup::default(), &|s| plan(&Setup { kv: false, ..s.clone() })).iter().all(|c| !c.setup.kv));
        assert!(with(&Setup { context: Some(17_280), ..Setup::default() }, &packs).iter().all(|c| !c.setup.kv));
        let used = with(&Setup { kv: true, ..Setup::default() }, &packs);
        assert!(used[0].held.compressed && used.iter().any(|c| !c.held.compressed && c.held.drafts), "{used:?}");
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
        let c = choose(&all, &speeds(&[96.0, 118.0, 97.0]), false);
        assert_eq!(c, Choice { best: Some(1), longer: Some(2), ..Choice::default() });
        assert!(c.changes() && question(&c).as_deref() == Some("Use 1? [Y/n/2] "));
        assert_eq!(["\n", "Y\n", "1", "2\n", "3", "0", "n\n", "what?"].map(|l| answer(l, &c)), [Some(1), Some(1), Some(1), Some(2), None, None, None, None]);
        let no_draft = ("no_draft", "false".to_string());
        assert_eq!(keys(&all[1], &all[0], None), [("level", "wren".to_string()), ("context", "17280".into()), no_draft.clone()]);
        // (what loads by itself is not written, and so is not held there from then on)
        assert_eq!(keys(&all[1], &all[0], Some(&all[1].held)), std::slice::from_ref(&no_draft));
        assert_eq!(keys(&all[1], &all[0], Some(&held(9_216, true))), [("context", "17280".into()), no_draft]);
        let j = json("m", &all, &speeds(&[96.0, 118.0, 97.0]), &c, ("a/x", &[(1, vec![("no_draft", "false".into())])]), "words");
        assert!(
            j["text"] == "words" && j["choices"][0]["label"] == "Use 1: drafting on (sets no_draft = false)" && j["choices"][0]["sets"][0][0] == "no_draft",
            "{j}"
        );
        assert!(j["best"] == 1 && j["longer"] == 2 && j["setups"][0]["in_use"] == true && j["setups"][1]["tokens_per_second"][0].as_f64() > Some(100.0), "{j}");
        // (what is in use is the fastest: nothing to change)
        let slower = choose(&all, &speeds(&[118.0, 96.0, 97.0]), false);
        assert_eq!((slower.best, question(&slower).as_deref()), (Some(0), Some("Use one of them all the same? [N/1] ")));
        assert_eq!(["\n", "y", "1", "n"].map(|l| answer(l, &slower)), [None, Some(2), Some(2), None]);
        let c = choose(&all[..2], &speeds(&[118.0, 96.0]), false);
        assert!(c.best == Some(0) && !c.changes() && question(&c).is_none());
        let t = text(&all[..2], &speeds(&[118.0, 96.0]), For::Chat, &c);
        assert_eq!(t, "Your settings are already the fastest at this chat length.\n  now   118 tokens a second   drafting off\n");
    }

    /// Rule 1: other weights are never offered, however fast.
    #[test]
    fn another_level_or_form_is_never_offered() {
        let lower = Held { level: "hummingbird".into(), ..held(17_280, true) };
        let form = Held { form: Some("the head at 4 bits".into()), ..held(17_280, true) };
        let all = [cand(held(17_280, false)), cand(lower), cand(form)];
        let came = speeds(&[96.0, 300.0, 200.0]);
        let c = choose(&all, &came, false);
        assert_eq!((c.best, c.longer), (Some(0), None));
        let t = text(&all, &came, For::Chat, &c);
        let apart = t.split_once("Another quality (other weights):\n").unwrap().1;
        assert!(apart.lines().count() == 2 && apart.contains("hummingbird") && apart.contains("wren (the head at 4 bits)") && question(&c).is_none(), "{t}");
    }

    /// Rule 2: neither the chat length that the setup in use has, or that the person set, is given up for speed, nor are places for people.
    #[test]
    fn nothing_the_person_has_is_given_up() {
        let all = [cand(held(17_280, false)), cand(held(16_384, true)), cand(held(12_288, true))];
        let came = speeds(&[96.0, 118.0, 200.0]);
        assert_eq!(choose(&all, &came, false).best, Some(0), "a little shorter is shorter");
        // (what is faster and gives something up has a number too, and an empty answer takes none of them)
        let c = choose(&all, &came, false);
        assert_eq!((c.faster_but.clone(), question(&c).as_deref()), (vec![2, 1], Some("Use one of them all the same? [N/1/2] ")));
        assert_eq!(["", "1", "2"].map(|l| answer(l, &c)), [None, Some(2), Some(1)]);
        let t = text(&all, &came, For::Chat, &c);
        assert_eq!(
            t,
            "Your settings are already the fastest at this chat length.\n\
             \x20 now    96 tokens a second   drafting off, chat length 17,280\n\
             Faster, but:\n\
             \x20 1     200 tokens a second   drafting on, shorter chat (12,288)   108% faster, 71% of the chat length\n\
             \x20 2     118 tokens a second   drafting on, shorter chat (16,384)   23% faster, 95% of the chat length\n"
        );
        // (one that has less now keeps what it has)
        let small = [cand(held(8_192, false)), cand(held(4_096, true)), cand(held(8_192, true))];
        assert_eq!(choose(&small, &speeds(&[50.0, 200.0, 60.0]), false).best, Some(2));
        let places = [cand(Held { users: 8, ..held(17_280, false) }), cand(Held { users: 4, ..held(17_280, false) })];
        let came = speeds(&[96.0, 200.0]);
        let c = choose(&places, &came, false);
        assert_eq!((c.best, c.changes()), (Some(0), false));
        let t = text(&places, &came, For::Chat, &c);
        assert!(t.starts_with("Nothing is faster that keeps all you have now.\n") && t.contains("108% faster, 4 people at once instead of 8\n"), "{t}");
    }

    /// The button on a coding agent's settings: half the chat for a little speed is not the one that is selected, nor called the best, and says what it costs. (`changes`: a screen has "Keep
    /// them" first where it is false.)
    #[test]
    fn half_the_chat_is_not_the_best_for_a_little_speed() {
        let of = |context, users| cand(Held { users, ..held(context, true) });
        let all = [of(65_536, 2), of(32_768, 2), of(65_536, 4)];
        let came = speeds(&[275.0, 311.0, 277.0]);
        let c = choose(&all, &came, false);
        assert_eq!((c.best, c.changes(), c.faster_but.clone(), answer("", &c)), (Some(0), false, vec![1], None));
        let t = text(&all, &came, For::Code, &c);
        assert!(t.starts_with("Your settings are already the fastest at this chat length.\n") && !t.contains("best"), "{t}");
        assert!(t.ends_with("Faster, but:\n  1     311 tokens a second   shorter chat (32,768)                  13% faster, half the chat length\n"), "{t}");
        let j = json("m", &all, &came, &c, ("a/x", &[(1, vec![("context", "32768".into())])]), &t);
        assert!(j["changes"] == false && j["setups"][1]["gives_up"] == "chat", "{j}");
        assert_eq!(j["choices"][0]["label"], "Use 1: shorter chat (32,768): 13% faster, half the chat length (sets context = 32768)");
        // (what is faster and takes nothing away is the best, as before)
        let free = [of(65_536, 2), of(32_768, 2), of(65_536, 4)];
        let c = choose(&free, &speeds(&[275.0, 311.0, 350.0]), false);
        assert_eq!((c.best, c.changes(), answer("", &c)), (Some(2), true, Some(2)));
        let share = |context: usize| costs(&held(context, true), &held(65_536, true), (100.0, Some(100.0)));
        assert_eq!(
            [16_384, 49_152, 6_554].map(share),
            ["as fast, a quarter of the chat length", "as fast, three quarters of the chat length", "as fast, 10% of the chat length"]
        );
        assert_eq!(costs(&held(65_536, true), &held(65_536, true), (80.0, Some(100.0))), "20% slower");
        assert_eq!([65_472, 64_000].map(share), ["as fast, a chat a little shorter", "as fast, 98% of the chat length"]);
        // (also above 16,384 tokens, and where nobody set a length: shorter is shorter)
        let all = [of(40_960, 2), of(32_768, 2)];
        let came = speeds(&[100.0, 300.0]);
        let c = choose(&all, &came, false);
        assert_eq!((c.best, c.faster_but.clone(), c.changes()), (Some(0), vec![1], false));
        assert!(text(&all, &came, For::Code, &c).contains("Faster, but:\n  1     300 tokens a second   shorter chat (32,768)"));
        // (one alone is meant by a yes; of several, none is)
        assert_eq!(["y", "1", "", "n"].map(|l| answer(l, &c)), [Some(1), Some(1), None, None]);
        let two = choose(&[of(65_536, 2), of(32_768, 2), of(16_384, 2)], &speeds(&[100.0, 200.0, 300.0]), false);
        assert_eq!(["y", "yes", "", "1", "2"].map(|l| answer(l, &two)), [None, None, None, Some(2), Some(1)]);
        // (the one in use that did not run: there is no best among those that take something away, and none is suggested)
        let failed = [Came::Failed("it did not start".into()), Came::Speeds(vec![200.0, 201.0])];
        let c = choose(&all, &failed, false);
        assert_eq!((c.best, c.faster_but.clone(), c.changes(), answer("", &c)), (None, vec![1], false, None));
    }

    /// Rule 4: within 5%, or within what the rounds themselves were apart, is level: the longer chat, then what is in use.
    #[test]
    fn level_goes_to_the_longer_chat_then_to_what_is_in_use() {
        let all = [cand(held(17_280, true)), cand(held(17_280, false)), cand(held(31_040, false))];
        assert_eq!(choose(&all, &speeds(&[100.0, 102.0, 99.0]), false).best, Some(2));
        // (97 is not level with 104, and 100 is)
        assert_eq!(choose(&all, &speeds(&[100.0, 104.0, 97.0]), false).best, Some(0));
        assert_eq!(choose(&all[..2], &speeds(&[100.0, 104.0]), false).best, Some(0));
        assert_eq!(choose(&all[..2], &speeds(&[100.0, 110.0]), false).best, Some(1));
        // (rounds of 90 and 130 are no clear 10%)
        let loose = [Came::Speeds(vec![99.0, 101.0]), Came::Speeds(vec![90.0, 130.0])];
        assert_eq!(choose(&all[..2], &loose, false).best, Some(0));
    }

    /// Nothing is offered of what was measured beside another program; a setup that failed is a line; the one in use that failed is not chosen.
    #[test]
    fn a_busy_card_offers_nothing_and_a_failure_is_a_line() {
        let all = [cand(held(17_280, false)), cand(held(17_280, true)), cand(held(31_040, false))];
        let c = choose(&all, &speeds(&[96.0, 118.0, 97.0]), true);
        assert!(!c.changes() && question(&c).is_none());
        assert!(text(&all, &speeds(&[96.0, 118.0, 97.0]), For::Chat, &c).contains("nothing is offered"));
        let mut came = speeds(&[96.0, 118.0, 97.0]);
        came[1] = Came::Failed("the graphics card ran out of memory".into());
        let c = choose(&all, &came, false);
        assert_eq!(c.best, Some(2));
        let t = text(&all, &came, For::Chat, &c);
        assert!(t.contains("Did not run: drafting on: the graphics card ran out of memory"), "{t}");
        came[0] = Came::Failed("it stopped".into());
        assert_eq!(choose(&all, &came, false).best, Some(2));
        assert_eq!(choose(&all, &[Came::Failed("a".into()), Came::Speeds(vec![]), Came::Speeds(vec![0.0])], false).best, None);
    }

    /// A card on which a server takes 10 s to start and a visit 5: setup 1 fails as it starts, the others run at 100 and one more a place.
    struct Fake {
        at: f64,
        up: Option<usize>,
        log: Vec<String>,
        busy_at: Option<usize>,
        fails: Option<usize>,
        guesses: bool,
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
        fn drafts(&self) -> bool {
            self.guesses
        }
        fn visit(&mut self, c: &Candidate, second: bool) -> Result<f64, String> {
            self.at += 5.0;
            let plain = if c.held.drafts || !self.guesses { "" } else { " plain" };
            self.log.push(format!("visit {}{plain}{}", self.up.unwrap(), if second { " again" } else { "" }));
            Ok(100.0 + self.up.unwrap() as f64)
        }
        fn clock(&self) -> f64 {
            self.at
        }
    }

    fn fake() -> Fake {
        Fake { at: 0.0, up: None, log: vec![], busy_at: None, fails: None, guesses: false }
    }

    #[test]
    fn the_runner_goes_there_and_back_with_as_few_starts_as_it_can() {
        let all: Vec<Candidate> = (0..3).map(|i| cand(held(i * 1000, false))).collect();
        let (mut b, mut said) = (fake(), vec![]);
        let (came, busy) = run(&all, 600.0, &mut b, &mut |l| said.push(l));
        assert_eq!(b.log.join(", "), "serve 0, visit 0, serve 1, visit 1, serve 2, visit 2, visit 2 again, serve 1, visit 1 again, serve 0, visit 0 again");
        assert_eq!((came, busy), (vec![Came::Speeds(vec![100.0; 2]), Came::Speeds(vec![101.0; 2]), Came::Speeds(vec![102.0; 2])], false));
        assert!(said.len() == 6 && said[5].starts_with("6 of 6: chat length 0: 100 tokens"), "{said:?}");
        // (with guesses and without: one server for the two)
        let both: Vec<Candidate> = [1000, 1000, 2000, 2000].iter().zip([false, true, true, false]).map(|(c, d)| cand(held(*c, d))).collect();
        let mut b = Fake { guesses: true, ..fake() };
        run(&both, 600.0, &mut b, &mut |_| {});
        assert_eq!(
            b.log.join(", "),
            "serve 1, visit 1 plain, visit 1, serve 2, visit 2, visit 2 plain, visit 2 plain again, visit 2 again, serve 1, visit 1 again, visit 1 plain again"
        );
        // (a model that has nothing to guess by: the setups without guesses are the ones with them, and are left out)
        let mut b = fake();
        let (came, _) = run(&both[2..], 600.0, &mut b, &mut |_| {});
        assert_eq!((b.log.join(", ").as_str(), &came[1]), ("serve 2, visit 2, visit 2 again", &Came::Speeds(vec![])));
        // (and named so)
        let (mut said, four) = (vec![], cand(Held { users: 4, ..held(2000, true) }));
        run(&[cand(Held { users: 1, ..held(2000, true) }), four], 600.0, &mut fake(), &mut |l| said.push(l));
        assert!(said[0].contains("one person at a time") && !said[0].contains("drafting on"), "{said:?}");
        let c = choose(&both[2..], &came, false);
        assert!(text(&both[2..], &came, For::Chat, &c).starts_with("There is nothing to try against what you have now"));
        // (one that fails is not started again, and does not end the rest; the one after it starts its own server)
        let mut b = Fake { fails: Some(1), ..fake() };
        let (came, _) = run(&all, 600.0, &mut b, &mut |_| {});
        assert_eq!(b.log.join(", "), "serve 0, visit 0, serve 1, serve 2, visit 2, visit 2 again, serve 0, visit 0 again");
        assert_eq!(came[1], Came::Failed("out of memory".into()));
        // (another program that comes in between)
        assert!(run(&all, 600.0, &mut Fake { busy_at: Some(4), ..fake() }, &mut |_| {}).1);
    }

    /// A setup that is clearly behind one that gives up no more than it does is not started again; a longer chat that is slower is no such one, nor is one that is near.
    #[test]
    fn what_is_clearly_behind_is_not_asked_twice() {
        let all = [cand(held(17_280, false)), cand(held(17_280, true)), cand(held(31_040, false))];
        let came = [Came::Speeds(vec![96.0]), Came::Speeds(vec![118.0]), Came::Speeds(vec![90.0])];
        assert_eq!([0, 1, 2].map(|i| behind(i, &all, &came)), [true, false, false]);
        assert!(!behind(0, &all, &[Came::Speeds(vec![109.0]), Came::Speeds(vec![118.0]), Came::Speeds(vec![90.0])]));
        assert!(!behind(0, &all, &[Came::Speeds(vec![96.0]), Came::Failed("x".into()), Came::Speeds(vec![90.0])]));
        // (a server of 96 is not started a second time beside one of 200)
        struct Two(Vec<usize>);
        impl Bench for Two {
            fn busy(&mut self) -> bool {
                false
            }
            fn serve(&mut self, c: &Candidate) -> Result<(), String> {
                self.0.push(if c.held.drafts { 200 } else { 96 });
                Ok(())
            }
            fn drafts(&self) -> bool {
                true
            }
            fn visit(&mut self, c: &Candidate, _: bool) -> Result<f64, String> {
                Ok(if c.held.drafts { 200.0 } else { 96.0 })
            }
            fn clock(&self) -> f64 {
                0.0
            }
        }
        let mut b = Two(vec![]);
        let (came, _) = run(&all[..2], 600.0, &mut b, &mut |_| {});
        assert_eq!((b.0, came), (vec![200], vec![Came::Speeds(vec![96.0]), Came::Speeds(vec![200.0; 2])]), "one server for the two");
    }

    /// One that was left out for a second round has it after all where what it was behind turns out slower; and rounds that far apart are said.
    #[test]
    fn what_was_left_out_is_asked_again_where_the_other_falls() {
        struct Falls(Vec<String>);
        impl Bench for Falls {
            fn busy(&mut self) -> bool {
                false
            }
            fn serve(&mut self, _: &Candidate) -> Result<(), String> {
                Ok(())
            }
            fn drafts(&self) -> bool {
                true
            }
            fn visit(&mut self, c: &Candidate, second: bool) -> Result<f64, String> {
                self.0.push(format!("{}{}", if c.held.drafts { "on" } else { "off" }, if second { " again" } else { "" }));
                Ok(match (c.held.drafts, second) {
                    (true, false) => 84.0,
                    (true, true) => 58.0,
                    _ => 75.0,
                })
            }
            fn clock(&self) -> f64 {
                0.0
            }
        }
        let all = [cand(held(17_280, true)), cand(held(17_280, false))];
        let mut b = Falls(vec![]);
        let (came, _) = run(&all, 600.0, &mut b, &mut |_| {});
        assert_eq!((b.0.join(", ").as_str(), &came[1]), ("on, off, on again, off again", &Came::Speeds(vec![75.0; 2])));
        let c = choose(&all, &came, false);
        let t = text(&all, &came, For::Chat, &c);
        assert!(c.best == Some(0) && t.contains("The timings were uneven: the same setup gave 58 and 84, so"), "{t}");
    }

    #[test]
    fn work_spoils_a_timing_and_memory_that_is_held_does_not() {
        let now = |card: f64, cpu: f64, used_mib: f64| disturbs(&crate::bench::Others { card, cpu, used_mib }, 9_000.0);
        assert_eq!((now(3.0, 20.0, 9_000.0), now(10.0, 50.0, 9_900.0)), (None, None));
        assert!(now(60.0, 0.0, 9_000.0).unwrap().contains("graphics card (60%") && now(0.0, 80.0, 9_000.0).unwrap().contains("processor busy (80%"));
        assert!(now(0.0, 0.0, 12_000.0).is_some() && now(0.0, 0.0, 1_000.0).is_some());
    }

    /// In a coding agent's shell nothing is tried, written or taken back, whatever is asked: the reason comes before the model is looked for (there is none of this name).
    #[test]
    fn the_agents_shell_is_refused_first() {
        for more in [&["--undo"][..], &["--yes"], &[], &["--minutes", "none"]] {
            let words = ["tune", "no/such-model"].iter().chain(more).map(|w| w.to_string());
            let r = tune(&crate::args::Args::from(words), Some("the person's to change".into())).unwrap_err();
            assert_eq!(r.what, "the person's to change", "{more:?}");
        }
    }

    /// What was written under one name of a model is found by another, and what is kept again goes where it was; the other of two is not taken for it.
    #[test]
    fn a_record_is_found_by_any_name_of_the_model() {
        let d = std::env::temp_dir().join(format!("glyd-tuned-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let (short, repo, pack) =
            ("nemotron3.5:30b-a3b:wren", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:wren", "glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren");
        let of = |model: &str| serde_json::json!({"model": model, "file": "/c/config.toml", "section": model, "before": []}).to_string();
        let own = |model: &str| Record::path_in(&d, model);
        assert_ne!(own(short), own(repo), "none is there: each would be under its name");
        let at = own(short);
        std::fs::write(&at, of(short)).unwrap();
        std::fs::write(d.join("no-record.json"), "{").unwrap();
        assert_eq!([own(short), own(repo), own(pack)], [at.clone(), at.clone(), at.clone()]);
        for other in ["nemotron3.5:30b-a3b", "nemotron3.5:30b-a3b:kestrel", "org/model"] {
            assert!(!own(other).exists(), "{other}");
        }
        // (two that an earlier version kept apart: each by its name)
        let second = d.join("glyd_NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren.json");
        std::fs::write(&second, of(pack)).unwrap();
        assert_eq!([own(short), own(pack)], [at, second]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `--undo` puts back the keys that `glyd tune` writes and no other that a record names, in the model's own section of the file that is read.
    #[test]
    fn a_record_takes_back_no_more_than_was_written() {
        let path = std::path::Path::new("/c/config.toml");
        let note = |file: &str, section: &str| {
            let before = r#"[["context", "8192"], ["host", "0.0.0.0"], ["insecure_no_auth", "true"], ["level", null], ["no_draft", "true"]]"#;
            format!(r#"{{"model": "a/x", "file": "{file}", "section": "{section}", "before": {before}}}"#)
        };
        let (section, keys) = taken_back(&note("/c/config.toml", "a/x"), "a/x", path).unwrap();
        assert_eq!((section.as_str(), keys), ("a/x", vec![("level", None), ("context", Some("8192".into())), ("no_draft", Some("true".into()))]));
        assert!(taken_back(&note("/c/config.toml", "a/y"), "a/x", path).unwrap_err().contains("another model"));
        assert!(taken_back(&note("/etc/other.toml", "a/x"), "a/x", path).unwrap_err().contains("another config file"));
        assert!(taken_back("{}", "a/x", path).is_err());
        // (it takes back every key that is written)
        let all = [cand(held(17_280, false)), cand(Held { users: 8, compressed: true, ..held(17_280, true) })];
        assert_eq!(super::keys(&all[1], &all[0], None).iter().map(|k| k.0).collect::<Vec<_>>(), WRITES);
    }

    /// A setup's server has what restricts the person's and what its speed hangs on, by the flags' own names, and nothing of who may reach it.
    #[test]
    fn a_setups_server_is_given_what_restricts_it() {
        for name in PASSED {
            assert!(
                crate::cmdtable::FLAGS.iter().any(|f| f.name == *name) && crate::cmdtable::cmd("serve").unwrap().takes(name),
                "--{name} is no flag of glyd serve"
            );
        }
        let env = |k: &str| (k == "GLYD_OFFLINE").then(|| "1".to_string());
        let toml = "[global]\nallowed_media_domains = \"a.example\"\nhost = \"0.0.0.0\"\ninsecure_no_auth = true\nenable_log_requests = true\n\
                    [model.\"a/x\"]\ndevices = \"1\"\ntemperature = 0.6\nkv_file_dir = \"/k\"\n";
        let file = crate::config::File::parse(toml, std::path::Path::new("/c/config.toml")).unwrap();
        let serve = crate::args::Args::from(["serve", "a/x"].map(String::from));
        let merged = crate::config::resolve_with(&serve, file, &env, &|m| (m.to_string(), None)).map(|r| r.args).unwrap_or_else(|e| panic!("{e}"));
        let mut of = passed(&merged);
        of.sort();
        let want = [("allowed-media-domains", "a.example"), ("devices", "1"), ("offline", ""), ("temperature", "0.6")];
        assert_eq!(of.iter().map(|(k, v)| (k.as_str(), v.as_deref().unwrap_or(""))).collect::<Vec<_>>(), want);
    }

    /// A start says once that the settings were measured on another GPU, driver, Glyd or files, and not where the file has other settings by now.
    #[test]
    fn a_start_elsewhere_is_told_once() {
        let file = |ctx: &str| crate::config::File::parse(&format!("[model.\"a/x\"]\ncontext = {ctx}\n"), std::path::Path::new("/c/config.toml")).unwrap();
        let found = Place { gpu: "NVIDIA GeForce RTX 4090".into(), driver: "595.1".into(), glyd: "1".into(), files: "abc".into() };
        let mut r: Record = serde_json::from_str(r#"{"model": "a/x", "file": "/c/config.toml", "section": "a/x", "before": [["context", null]]}"#).unwrap();
        (r.wrote, r.found) = (vec![("context".into(), "8192".into())], found.clone());
        assert_eq!(r.elsewhere(&found, &file("8192")), None);
        assert_eq!(r.elsewhere(&Place { driver: String::new(), ..found.clone() }, &file("8192")), None, "a driver that is not known is not another");
        let here = Place { gpu: "NVIDIA RTX A6000".into(), files: "def".into(), ..found.clone() };
        let said = r.elsewhere(&here, &file("8192")).unwrap();
        assert_eq!(said, "Its settings are those glyd tune found with another graphics card (RTX 4090, now RTX A6000) and other files of the model: glyd tune a/x looks again.");
        assert_eq!(r.elsewhere(&here, &file("4096")), None, "the person's own by now");
        r.told = Some(here.clone());
        assert_eq!(r.elsewhere(&here, &file("8192")), None);
        assert!(r.elsewhere(&Place { glyd: "2".into(), ..here }, &file("8192")).unwrap().contains("another version of Glyd (1, now 2)"));
    }

    /// What each choice sets is shown before the question, and that very list is written; where the file changes between the question and the answer, nothing is.
    #[test]
    fn a_yes_writes_what_was_shown_or_nothing() {
        let dir = std::env::temp_dir().join(format!("glyd-tune-{}-{}", std::process::id(), crate::service::random_hex(6)));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let choice = Choice { best: Some(1), longer: Some(2), ..Choice::default() };
        let lists: Vec<(usize, Keys)> = vec![(1, vec![("no_draft", "false".into())]), (2, vec![("context", "31040".into()), ("users", "4".into())])];
        let q = question(&choice).unwrap();
        let start = "[model.\"a/x\"]\nno_draft = true\n";
        // (`meanwhile`: the file as another program leaves it while the person reads the question)
        let go = |line: &str, meanwhile: Option<&str>| {
            std::fs::write(&path, start).unwrap();
            let (then, mut shown, mut noted) = (std::fs::read_to_string(&path).ok(), String::new(), 0);
            let took = ask(&q, &choice, &lists, &mut |words| {
                shown = words.to_string();
                meanwhile.iter().for_each(|t| std::fs::write(&path, t).unwrap());
                line.to_string()
            });
            let mine = &lists.iter().find(|l| Some(l.0) == took).unwrap().1;
            let done = write_down(&path, then.as_deref(), "a/x", mine, By::Asked, &mut || {
                noted += 1;
                Ok(())
            });
            (shown, done, noted, std::fs::read_to_string(&path).unwrap())
        };
        let (shown, done, noted, text) = go("2\n", None);
        assert_eq!(shown, format!("1 sets no_draft = false.\n2 sets context = 31040, users = 4.\n{q}"));
        assert_eq!((done, noted), (Ok(()), 1));
        let f = crate::config::File::parse(&text, &path).unwrap();
        assert_eq!(["context", "users", "no_draft", "level"].map(|k| had(&f, "a/x", k)), [Some("31040".into()), Some("4".into()), Some("true".into()), None]);
        let changed = "[model.\"a/x\"]\nno_draft = true\nusers = 1\n";
        let (_, done, noted, text) = go("y\n", Some(changed));
        assert_eq!(done, Err("Your settings file changed meanwhile; nothing was written. Run it again.".into()));
        assert_eq!((noted, text.as_str()), (0, changed));
        // (nor where there was no file and there is one now)
        assert!(write_down(&path, None, "a/x", &lists[0].1, By::Asked, &mut || Ok(())).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What is written is noted with what was there before, and `--undo`'s values are the file's own.
    #[test]
    fn what_the_file_had_is_known() {
        let p = std::path::Path::new("/c/config.toml");
        let f = crate::config::File::parse("[model.\"a/x\"]\nlevel = \"wren\"\nno_draft = true\ncontext = 8192\n", p).unwrap();
        assert_eq!(["level", "no_draft", "context", "users"].map(|k| had(&f, "a/x", k)), [Some("wren".into()), Some("true".into()), Some("8192".into()), None]);
        assert_eq!(had(&f, "a/y", "level"), None);
    }

    #[test]
    fn what_there_is_no_time_for_is_left_out_and_said() {
        // (three setups take 5 starts and 6 visits, 80 s; two take 3 and 4, 50 s)
        let all: Vec<Candidate> = (0..4).map(|i| cand(held(i * 1000, false))).collect();
        assert_eq!([(3, 80.0), (3, 79.0), (3, 1.0), (1, 9e9)].map(|(n, s)| in_time(&all[..n], s, 10.0, 5.0)), [3, 2, 2, 1]);
        let mut said = vec![];
        let (came, _) = run(&all, 60.0, &mut fake(), &mut |l| said.push(l));
        assert_eq!(came.len(), 2);
        assert!(said[0].starts_with("There is time for 2 of the 4 setups") && said.last().unwrap().starts_with("4 of 4"), "{said:?}");
    }

    #[test]
    fn what_a_person_reads() {
        let all = [cand(held(17_280, false)), cand(held(17_280, true)), cand(held(31_040, false)), cand(Held { whole: false, ..held(12_288, true) })];
        let came = speeds(&[96.0, 118.0, 97.0, 130.0]);
        let c = choose(&all, &came, false);
        let t = text(&all, &came, For::Chat, &c);
        println!("{}\n{t}{}", before(4, "RTX 4090", 3.4), question(&c).unwrap());
        assert_eq!(
            t,
            "  1     118 tokens a second   drafting on                                                                 best at the same quality\n\
             \x20 2      97 tokens a second   drafting off, longer chat (31,040)                                          as fast\n\
             \x20 now    96 tokens a second   drafting off, chat length 17,280\n\
             Faster, but:\n\
             \x20 3     130 tokens a second   drafting on, shorter chat (12,288), a part of it in the computer's memory   35% faster, 71% of the chat length\n"
        );
        assert_eq!(before(4, "RTX 4090", 3.4), "Trying 4 setups on your RTX 4090, about 4 minutes. Ctrl-C stops and changes nothing.");
        assert!(before(1, "x", 0.3).contains("less than a minute") && before(1, "x", 1.0).contains(", about a minute."));
        assert_eq!([thousands(999), thousands(4096), thousands(1_048_576)], ["999", "4,096", "1,048,576"]);
    }
}
