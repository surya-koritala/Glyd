//! Which of a cluster's models runs on which of its machines (#200): what was asked for, kept apart
//! from where it runs, and one step at a time from the one to the other.
//!
//! Nothing here reads a clock, asks a machine or starts anything. `Keeper::pass` is told which
//! machines are there, what each has and how much time went by, and answers with what is to be done;
//! what came of it is told back (`placed`, `refused`) or seen at the next pass.
use serde::{Deserialize, Serialize};
use starlings_protocol::{Digest, RequestId as Id};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// The stages of one machine beside that of the model its cluster was started with, which keeps its
/// place there.
pub const MOST_BESIDE: usize = starlings_security::MOST_STAGES - 1;
/// A model runs on two machines at least: a plan has two stages or more, one on each.
const LEAST: usize = 2;
/// The sets of machines the planner is asked about for one placement.
const MOST_SETS: usize = 12;
/// The time one pass counts for at most: a coordinator that slept does not age its models.
const STEP: Duration = Duration::from_secs(1);
/// So many losses, or failed starts, within this time pause a model until its operator says so.
const TROUBLES: usize = 3;
const TROUBLES_IN: Duration = Duration::from_secs(600);
/// A start that failed is tried again after this, twice as long each time.
const AGAIN: Duration = Duration::from_secs(15);
/// A machine that was told to start a stage says that it has one within this.
const STARTS: Duration = Duration::from_secs(300);
/// One that had it and does not say so any more, or was not told anything, has it no more.
const SEEN: Duration = Duration::from_secs(20);
/// A load is given up after this and the time its bytes take at `SLOWEST` a second.
const LOADS: Duration = Duration::from_secs(900);
const SLOWEST: u64 = 50 << 20;
/// Free memory that changed by less changes nothing for a model that fitted nowhere.
const GRAIN: u64 = 512 << 20;

/// What an operator asked for. The one who asks draws the id, so the same word heard twice, or by
/// two coordinators, is one model.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Want {
    pub id: Id,
    /// As it was named.
    pub model: String,
    pub level: Option<String>,
    pub context: u32,
    /// None: as many as its machines hold.
    pub sessions: Option<u32>,
    pub drafts: u32,
    /// These machines and no others, by their places. Empty: any that hold it.
    pub on: BTreeSet<u32>,
}
impl Want {
    /// Whether it is short, and no more than words and numbers (what they mean is `up`'s to see).
    pub fn valid(&self) -> bool {
        let level = |l: &String| {
            (1..=32).contains(&l.len()) && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        };
        (1..=240).contains(&self.model.len())
            && !self.model.chars().any(char::is_control)
            && self.level.as_ref().is_none_or(level)
            && self.context > 0
            && self.sessions != Some(0)
            && self.on.len() <= 64
    }
}
/// ... and what it was found to be.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ask {
    pub want: Want,
    /// Its files, which every machine that serves it has.
    pub files: Digest,
    /// The bytes its layers take on all its machines together, at least.
    pub bytes: u64,
}

/// An ask as the coordinator's database keeps it (`asks`), over a restart and at every standby.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub ask: Ask,
    /// The machines it is placed on and what it takes of each. Empty: none.
    pub at: BTreeMap<u32, u64>,
    /// Why it is not placed until its operator says so.
    pub paused: Option<String>,
}

/// One machine as the coordinator knows it now.
#[derive(Clone, Debug, Default)]
pub struct Machine {
    /// It is there and may be planned with (`Presence`).
    pub here: bool,
    /// It was lost: what ran there does not any more. Neither: it is waited for.
    pub lost: bool,
    /// What its card had free with no stage on it: all that the stages there may take together.
    pub room: u64,
    /// Its card's free memory by its latest sample, and the number of that sample. The figure may
    /// be older than a load, and then has what that took as free still.
    pub free: u64,
    pub sample: u64,
    /// The models whose files it has, whole.
    pub files: BTreeSet<Digest>,
    /// What it says of each stage it holds, by the model's files.
    pub stages: BTreeMap<Digest, Stage>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stage {
    Loads,
    Ready,
    Ends,
    Failed(String),
}
pub type Machines = BTreeMap<u32, Machine>;

/// What is to be done next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Ask the planner for the first of these sets of machines that holds the model, with this much
    /// free on each, and say what came of it: `placed` or `refused`. Nothing else is placed before.
    Plan {
        id: Id,
        sets: Vec<BTreeSet<u32>>,
        free: BTreeMap<u32, u64>,
    },
    /// The stage of these files ends on this machine: its model is not placed there (any more, or
    /// at all: a machine that was cut off comes back with what it had). Said until it ends.
    End { place: u32, files: Digest },
    /// What is kept of this model changed: it is written down before anything else is done.
    Save(Kept),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Phase {
    /// It is not placed, and why.
    Waits(String),
    /// Its sets are with the planner.
    Planned,
    /// For so long, and so much longer may a stage that no machine speaks of be on its way.
    Loads { took: Duration, unseen: Duration },
    /// Every stage said so; the memory stays booked until each machine's next sample but one, the
    /// first that was surely taken after the load.
    Runs { since: BTreeMap<u32, u64> },
    /// Its stages end, for this reason; it is placed again once none is left, or is gone then.
    Ends(String),
}
struct Model {
    kept: Kept,
    /// It is not written down as it is.
    unsaved: bool,
    phase: Phase,
    /// How long ago each loss and each failed start was.
    losses: Vec<Duration>,
    failures: Vec<Duration>,
    /// The time until it is tried again.
    again: Duration,
    /// What there was when it fitted nowhere: until something of it changes it is not tried.
    tried: Option<Fits>,
    /// Its operator stopped it.
    stops: bool,
}
fn loads(unseen: Duration) -> Phase {
    Phase::Loads {
        took: Duration::ZERO,
        unseen,
    }
}
/// What decides whether a model fits: the machines there that have its files, with their free
/// memory in coarse steps.
type Fits = BTreeMap<u32, u64>;

impl Model {
    fn new(kept: Kept) -> Self {
        let phase = match kept.at.is_empty() || kept.paused.is_some() {
            true => Phase::Waits("it waits to be placed".into()),
            // (its machines say themselves whether they still have it)
            false => loads(SEEN),
        };
        Self {
            kept,
            unsaved: false,
            phase,
            losses: Vec::new(),
            failures: Vec::new(),
            again: Duration::ZERO,
            tried: None,
            stops: false,
        }
    }
    fn files(&self) -> &Digest {
        &self.kept.ask.files
    }
    /// Whether a machine still has a stage of it. One that was lost has none.
    fn somewhere(&self, machines: &Machines) -> bool {
        (machines.values()).any(|m| !m.lost && m.stages.contains_key(self.files()))
    }
    /// What it has booked of `place` that the machine's own figure does not show yet.
    fn booked(&self, place: u32, machines: &Machines) -> u64 {
        let bytes = self.kept.at.get(&place).copied().unwrap_or(0);
        match &self.phase {
            Phase::Loads { .. } => bytes,
            Phase::Runs { since } => {
                let seen = machines.get(&place).map_or(0, |m| m.sample);
                match since.get(&place).is_some_and(|&then| seen <= then + 1) {
                    true => bytes,
                    false => 0,
                }
            }
            _ => 0,
        }
    }
    fn trouble(&mut self, lost: bool, why: &str) {
        let list = match lost {
            true => &mut self.losses,
            false => &mut self.failures,
        };
        list.push(Duration::ZERO);
        let many = list.len();
        if many >= TROUBLES {
            let minutes = TROUBLES_IN.as_secs() / 60;
            self.kept.paused = Some(format!("{why}, {many} times in {minutes} minutes"));
        }
        self.again = match lost {
            true => Duration::ZERO,
            false => AGAIN * 2u32.pow((many as u32).saturating_sub(1).min(5)),
        };
    }
}

/// Why a model cannot be placed at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Its files are there already, under this id.
    There(Id),
    /// One of the machines named is none of the cluster's, or there are too few.
    Machines,
}

/// How one model stands.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub id: Id,
    pub state: String,
    /// What it waits for, or why it is paused.
    pub why: Option<String>,
    pub machines: BTreeSet<u32>,
}

#[derive(Default)]
pub struct Keeper {
    models: Vec<Model>,
}
impl Keeper {
    /// A model as it was written down before this coordinator started: one that ran is looked for
    /// where it ran.
    pub fn again(&mut self, kept: Kept) {
        if self.at(kept.ask.want.id).is_none() {
            self.models.push(Model::new(kept));
        }
    }
    fn at(&mut self, id: Id) -> Option<&mut Model> {
        self.models.iter_mut().find(|m| m.kept.ask.want.id == id)
    }
    /// The models that are here, those that end with them.
    pub fn ids(&self) -> BTreeSet<Id> {
        self.models.iter().map(|m| m.kept.ask.want.id).collect()
    }
    /// One model more, on a cluster of these machines, where its id is not here yet.
    pub fn start(&mut self, ask: Ask, machines: &Machines) -> Result<(), Refused> {
        if self.at(ask.want.id).is_some() {
            return Ok(());
        }
        let on = &ask.want.on;
        if on.iter().any(|p| !machines.contains_key(p)) || (!on.is_empty() && on.len() < LEAST) {
            return Err(Refused::Machines);
        }
        if let Some(there) = self.models.iter().find(|m| *m.files() == ask.files) {
            return Err(Refused::There(there.kept.ask.want.id));
        }
        let mut model = Model::new(Kept {
            ask,
            at: BTreeMap::new(),
            paused: None,
        });
        model.unsaved = true;
        self.models.push(model);
        Ok(())
    }
    /// It ends, and is gone from here once its last stage is.
    pub fn stop(&mut self, id: Id) {
        if let Some(model) = self.at(id) {
            model.stops = true;
        }
    }
    /// A paused model is placed again, its losses forgotten.
    pub fn resume(&mut self, id: Id) {
        if let Some(model) = self.at(id) {
            model.kept.paused = None;
            model.losses.clear();
            model.failures.clear();
            (model.again, model.tried) = (Duration::ZERO, None);
            model.unsaved = true;
        }
    }
    /// The planner's answer to `Step::Plan`: it runs there, and takes so much of each. False: it was
    /// stopped meanwhile, or one of the machines is not there any more, and nothing may be started.
    pub fn placed(&mut self, id: Id, bytes: BTreeMap<u32, u64>, machines: &Machines) -> bool {
        let Some(model) = self.at(id) else {
            return false;
        };
        if model.phase != Phase::Planned {
            return false;
        }
        let all_here = (bytes.keys()).all(|p| machines.get(p).is_some_and(|m| m.here));
        if model.stops || !all_here || bytes.len() < LEAST {
            model.phase = Phase::Waits("it waits to be placed".into());
            return false;
        }
        (model.kept.at, model.phase) = (bytes, loads(STARTS));
        model.unsaved = true;
        true
    }
    /// ... or none of the sets holds it, and why.
    pub fn refused(&mut self, id: Id, why: &str) {
        if let Some(model) = self.at(id)
            && model.phase == Phase::Planned
        {
            model.phase = Phase::Waits(why.to_owned());
        }
    }

    /// `time` went by, and this is what there is.
    pub fn pass(&mut self, time: Duration, machines: &Machines) -> Vec<Step> {
        let step = time.min(STEP);
        let mut steps = Vec::new();
        for model in &mut self.models {
            for past in [&mut model.losses, &mut model.failures] {
                past.iter_mut().for_each(|t| *t += step);
                past.retain(|t| *t < TROUBLES_IN);
            }
            model.again = model.again.saturating_sub(step);
            let before = model.kept.clone();
            if let Some(why) = ends(model, step, machines) {
                model.phase = Phase::Ends(why);
                model.kept.at.clear();
            }
            model.unsaved |= before != model.kept;
        }
        // (one that has ended is free to be placed again, or gone)
        self.models.retain_mut(|model| {
            if let Phase::Ends(why) = &model.phase
                && !model.somewhere(machines)
            {
                model.phase = Phase::Waits(why.clone());
            }
            !(model.stops && matches!(model.phase, Phase::Waits(_)))
        });
        for (&place, machine) in machines.iter().filter(|(_, m)| m.here) {
            for (files, stage) in &machine.stages {
                if *stage != Stage::Ends && !self.placed_there(files, place) {
                    let files = files.clone();
                    steps.push(Step::End { place, files });
                }
            }
        }
        if !self.models.iter().any(|m| m.phase == Phase::Planned) {
            steps.extend(self.next(machines));
        }
        let saves = (self.models.iter_mut())
            .filter_map(|m| std::mem::take(&mut m.unsaved).then(|| Step::Save(m.kept.clone())));
        saves.chain(steps).collect()
    }
    /// The first model, in the order they were asked for, that may be placed now.
    fn next(&mut self, machines: &Machines) -> Option<Step> {
        for i in 0..self.models.len() {
            let model = &self.models[i];
            if !matches!(model.phase, Phase::Waits(_)) || model.kept.paused.is_some() {
                continue;
            }
            if !model.again.is_zero() || model.somewhere(machines) {
                continue;
            }
            let free = self.free(machines);
            let model = &mut self.models[i];
            match sets(&model.kept, &free, machines) {
                Err(why) => (model.phase, model.tried) = (Phase::Waits(why), None),
                Ok(sets) => {
                    let coarse: Fits = (sets.iter().flatten())
                        .map(|p| (*p, free[p] / GRAIN))
                        .collect();
                    if model.tried.as_ref() == Some(&coarse) {
                        continue;
                    }
                    (model.tried, model.phase) = (Some(coarse), Phase::Planned);
                    let id = model.kept.ask.want.id;
                    return Some(Step::Plan { id, sets, free });
                }
            }
        }
        None
    }
    fn placed_there(&self, files: &Digest, place: u32) -> bool {
        let mut models = self.models.iter();
        models.any(|m| m.files() == files && m.kept.at.contains_key(&place))
    }
    /// What is free of each machine: of what was measured, less what models that load there have
    /// booked, and of its room, less what every model there has booked, loaded or not (what a stage
    /// keeps between requests is in its booking, and may not be in use now); the smaller. Nothing
    /// is where a stage ends, or is that no model here has booked (another coordinator started it,
    /// or it was told to end since): how much of the machine it holds is not known.
    fn free(&self, machines: &Machines) -> BTreeMap<u32, u64> {
        (machines.iter())
            .map(|(&place, machine)| {
                let unknown = (machine.stages.iter())
                    .any(|(of, stage)| *stage == Stage::Ends || !self.placed_there(of, place));
                if unknown {
                    return (place, 0);
                }
                let booked = (self.models.iter())
                    .map(|m| m.booked(place, machines))
                    .fold(0u64, u64::saturating_add);
                let placed = (self.models.iter())
                    .filter_map(|m| m.kept.at.get(&place))
                    .fold(0u64, |all, bytes| all.saturating_add(*bytes));
                let room = machine.room.saturating_sub(placed);
                (place, machine.free.saturating_sub(booked).min(room))
            })
            .collect()
    }
    /// What its models have booked of each machine, all together.
    pub fn booked(&self) -> BTreeMap<u32, u64> {
        let mut all = BTreeMap::new();
        for (place, bytes) in self.models.iter().flat_map(|m| &m.kept.at) {
            let of: &mut u64 = all.entry(*place).or_default();
            *of = of.saturating_add(*bytes);
        }
        all
    }
    pub fn rows(&self) -> Vec<Row> {
        (self.models.iter())
            .map(|m| {
                let (state, why) = match (&m.phase, &m.kept.paused) {
                    _ if m.stops => ("stopping", None),
                    (Phase::Ends(why), _) => ("ending", Some(why.clone())),
                    (_, Some(why)) => ("paused", Some(why.clone())),
                    (Phase::Waits(why), _) => ("waiting", Some(why.clone())),
                    (Phase::Planned, _) => ("placing", None),
                    (Phase::Loads { .. }, _) => ("loading", None),
                    (Phase::Runs { .. }, _) => ("ready", None),
                };
                Row {
                    id: m.kept.ask.want.id,
                    state: state.into(),
                    why,
                    machines: m.kept.at.keys().copied().collect(),
                }
            })
            .collect()
    }
}

fn over(model: &mut Model, lost: bool, why: String) -> Option<String> {
    model.trouble(lost, &why);
    Some(why)
}
/// What became of a model that is placed, `step` later: why its stages have to end now, if they
/// have to.
fn ends(model: &mut Model, step: Duration, machines: &Machines) -> Option<String> {
    if !matches!(model.phase, Phase::Loads { .. } | Phase::Runs { .. }) {
        return None;
    }
    if model.stops {
        return Some("it was stopped".into());
    }
    let at: Vec<u32> = model.kept.at.keys().copied().collect();
    let all: u64 = model.kept.at.values().fold(0, |a, b| a.saturating_add(*b));
    let files = model.files().clone();
    let place = |p: &u32| machines.get(p);
    let stage = |p: &u32| place(p).and_then(|m| m.stages.get(&files));
    if let Some(lost) = at.iter().find(|p| place(p).is_none_or(|m| m.lost)) {
        return over(model, true, format!("machine {} was lost", lost + 1));
    }
    let failed = at.iter().find_map(|p| match stage(p) {
        Some(Stage::Failed(why)) => Some(format!("machine {}: {why}", p + 1)),
        _ => None,
    });
    if let Some(why) = failed {
        return over(model, false, why);
    }
    if at.iter().all(|p| stage(p) == Some(&Stage::Ready)) {
        if matches!(model.phase, Phase::Loads { .. }) {
            let since = (at.iter())
                .filter_map(|p| Some((*p, place(p)?.sample)))
                .collect();
            model.phase = Phase::Runs { since };
            model.tried = None;
        }
        return None;
    }
    // (a machine that is only quiet says nothing either way)
    let missing = (at.iter()).find(|p| stage(p).is_none() && place(p).is_some_and(|m| m.here));
    let Phase::Loads { took, unseen } = &mut model.phase else {
        // (a stage starts its engine again, and its memory comes and goes, or it is gone)
        model.phase = loads(SEEN);
        return None;
    };
    *took += step;
    *unseen = match missing {
        Some(_) => unseen.saturating_sub(step),
        None => SEEN,
    };
    let (took, unseen) = (*took, *unseen);
    if let Some(p) = missing.filter(|_| unseen.is_zero()) {
        return over(
            model,
            false,
            format!("machine {} has no stage of it", p + 1),
        );
    }
    if took >= LOADS + Duration::from_secs(all / SLOWEST) {
        let minutes = took.as_secs() / 60;
        return over(
            model,
            false,
            format!("it did not load in {minutes} minutes"),
        );
    }
    None
}

/// The sets of machines that may hold a model, the best first: the fewest machines, then the most
/// free memory, then the first places. In words why there is none.
fn sets(
    kept: &Kept,
    free: &BTreeMap<u32, u64>,
    machines: &Machines,
) -> Result<Vec<BTreeSet<u32>>, String> {
    let (ask, on) = (&kept.ask, &kept.ask.want.on);
    let named = |p: &u32| on.is_empty() || on.contains(p);
    if let Some(away) = (on.iter()).find(|p| machines.get(p).is_none_or(|m| !m.here)) {
        return Err(format!("machine {} is not there", away + 1));
    }
    let here: Vec<u32> = (machines.iter())
        .filter(|(p, m)| m.here && named(p))
        .map(|(p, _)| *p)
        .collect();
    if here.len() < LEAST {
        return Err(format!(
            "it needs {LEAST} machines, and {} are there",
            here.len()
        ));
    }
    let have: Vec<u32> = (here.iter().copied())
        .filter(|p| machines[p].files.contains(&ask.files))
        .collect();
    let without = here.iter().find(|p| !have.contains(p));
    if have.len() < LEAST || (!on.is_empty() && without.is_some()) {
        let place = without.map_or(0, |p| p + 1);
        return Err(format!("machine {place} does not have its files"));
    }
    let room: Vec<u32> = (have.iter().copied())
        .filter(|p| machines[p].stages.len() < MOST_BESIDE)
        .collect();
    if room.len() < LEAST || (!on.is_empty() && room.len() < have.len()) {
        return Err(format!(
            "its machines serve {MOST_BESIDE} models each beside the cluster's own, the most one takes"
        ));
    }
    let total = |set: &BTreeSet<u32>| set.iter().map(|p| free[p]).fold(0, u64::saturating_add);
    // (a cluster has eight machines at most)
    let mut all: Vec<BTreeSet<u32>> = (1u32..1 << room.len().min(8))
        .map(|bits| {
            (room.iter().enumerate())
                .filter(|(i, _)| bits & (1 << i) != 0)
                .map(|(_, p)| *p)
                .collect()
        })
        .filter(|set: &BTreeSet<u32>| {
            set.len() >= LEAST && (on.is_empty() || set.len() == on.len())
        })
        .collect();
    let most = all.iter().map(total).max().unwrap_or(0);
    all.retain(|set| total(set) >= ask.bytes);
    if all.is_empty() {
        let gib = crate::cluster_plan::gib;
        return Err(format!(
            "it takes {} at least, and its machines have {} free",
            gib(ask.bytes),
            gib(most)
        ));
    }
    all.sort_by_key(|set| (set.len(), std::cmp::Reverse(total(set)), set.clone()));
    all.truncate(MOST_SETS);
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    fn files(n: u8) -> Digest {
        starlings_protocol::byte_digest(&[n])
    }
    fn id(n: u8) -> Id {
        format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap()
    }
    fn number(id: Id) -> u8 {
        u8::from_str_radix(&id.to_string()[34..], 16).unwrap()
    }
    fn ask(n: u8, gb: u64) -> Ask {
        Ask {
            want: Want {
                id: id(n),
                model: format!("model {n}"),
                level: None,
                context: 4096,
                sessions: None,
                drafts: 0,
                on: BTreeSet::new(),
            },
            files: files(n),
            bytes: gb * GB,
        }
    }
    /// A cluster that does what it is told: each machine's card, what is loaded on it, and how long
    /// each load and each end still takes. It checks at every pass what must always hold.
    struct Rig {
        keeper: Keeper,
        machines: Machines,
        size: u64,
        loaded: BTreeMap<(u32, Digest), (u64, u32)>,
        /// What was written down of each, and what was stopped since (`asks::Book`).
        saved: BTreeMap<Id, Kept>,
        stopped: BTreeSet<Id>,
        ended: Vec<(u32, u8)>,
        /// The machines say what was free before their first load, for ever.
        old: bool,
    }
    impl Rig {
        /// `n` machines of `gb` with the files of models 1 to 9.
        fn new(n: u32, gb: u64) -> Self {
            let machine = Machine {
                here: true,
                room: gb * GB,
                free: gb * GB,
                files: (1..10).map(files).collect(),
                ..Default::default()
            };
            Self {
                keeper: Keeper::default(),
                machines: (0..n).map(|p| (p, machine.clone())).collect(),
                size: gb * GB,
                loaded: BTreeMap::new(),
                saved: BTreeMap::new(),
                stopped: BTreeSet::new(),
                ended: Vec::new(),
                old: false,
            }
        }
        /// One second: loads and ends go on, samples are taken, the keeper's steps are done.
        fn second(&mut self) {
            for ((place, of), (_, left)) in &mut self.loaded {
                let machine = self.machines.get_mut(place).unwrap();
                let stage = machine.stages.get(of).cloned();
                *left = left.saturating_sub(1);
                if *left == 0 && stage == Some(Stage::Loads) {
                    machine.stages.insert(of.clone(), Stage::Ready);
                }
                if *left == 0 && stage == Some(Stage::Ends) {
                    machine.stages.remove(of);
                }
            }
            let machines = &self.machines;
            self.loaded
                .retain(|(p, of), _| machines[p].stages.contains_key(of));
            for (place, machine) in &mut self.machines {
                let used: u64 = (self.loaded.iter())
                    .filter(|((p, of), _)| {
                        p == place && machine.stages.get(of) != Some(&Stage::Loads)
                    })
                    .map(|(_, (bytes, _))| *bytes)
                    .sum();
                assert!(used <= self.size, "machine {place} holds more than it has");
                machine.free = self.size - if self.old { 0 } else { used };
                machine.sample += 1;
            }
            for step in self.keeper.pass(Duration::from_secs(1), &self.machines) {
                self.does(step);
            }
        }
        fn does(&mut self, step: Step) {
            match step {
                Step::Save(kept) => {
                    self.saved.insert(kept.ask.want.id, kept);
                }
                Step::End { place, files: of } => {
                    let n = (1..10).find(|n| files(*n) == of).unwrap();
                    self.ended.push((place, n));
                    let machine = self.machines.get_mut(&place).unwrap();
                    *machine.stages.get_mut(&of).unwrap() = Stage::Ends;
                    self.loaded.get_mut(&(place, of)).unwrap().1 = 2;
                }
                Step::Plan { id, sets, free } => {
                    let need = self.keeper.at(id).unwrap().kept.ask.bytes;
                    // (the planner: equal parts, where each fits)
                    let part = |set: &BTreeSet<u32>| need.div_ceil(set.len() as u64);
                    let holds = |set: &&BTreeSet<u32>| set.iter().all(|p| free[p] >= part(set));
                    let Some(set) = sets.iter().find(holds) else {
                        return self.keeper.refused(id, "no set of machines holds it");
                    };
                    let bytes: BTreeMap<u32, u64> = set.iter().map(|p| (*p, part(set))).collect();
                    if !self.keeper.placed(id, bytes.clone(), &self.machines) {
                        return;
                    }
                    let of = self.keeper.at(id).unwrap().kept.ask.files.clone();
                    for (place, bytes) in bytes {
                        let machine = self.machines.get_mut(&place).unwrap();
                        assert!(machine.here);
                        let before = machine.stages.insert(of.clone(), Stage::Loads);
                        assert_eq!(before, None, "a stage beside one of the same model");
                        assert!(machine.stages.len() <= MOST_BESIDE);
                        self.loaded.insert((place, of.clone()), (bytes, 5));
                    }
                    // (what loads and what is loaded fits together, on every card, at every time)
                    for place in self.machines.keys() {
                        let all: u64 = (self.loaded.iter())
                            .filter(|((p, _), _)| p == place)
                            .map(|(_, (bytes, _))| *bytes)
                            .sum();
                        assert!(all <= self.size, "machine {place} was booked twice");
                    }
                }
            }
        }
        fn seconds(&mut self, n: u32) {
            (0..n).for_each(|_| self.second());
        }
        fn start(&mut self, ask: Ask) -> Result<(), Refused> {
            self.keeper.start(ask, &self.machines)
        }
        fn stop(&mut self, n: u8) {
            self.stopped.insert(id(n));
            self.keeper.stop(id(n));
        }
        /// The coordinator starts again, or another goes on, with what was written down.
        fn restart(&mut self) {
            let saved = self.saved.values();
            let left = saved.filter(|k| !self.stopped.contains(&k.ask.want.id));
            self.keeper = Keeper::default();
            left.for_each(|kept| self.keeper.again(kept.clone()));
        }
        fn lose(&mut self, place: u32) {
            let machine = self.machines.get_mut(&place).unwrap();
            (machine.here, machine.lost) = (false, true);
            machine.stages.clear();
        }
        /// The network does not reach it: what it has it keeps.
        fn cut(&mut self, place: u32) {
            let machine = self.machines.get_mut(&place).unwrap();
            (machine.here, machine.lost) = (false, true);
        }
        fn back(&mut self, place: u32) {
            let machine = self.machines.get_mut(&place).unwrap();
            (machine.here, machine.lost) = (true, false);
        }
        fn fail(&mut self, place: u32, n: u8, why: &str) {
            let machine = self.machines.get_mut(&place).unwrap();
            let stage = machine.stages.get_mut(&files(n)).unwrap();
            *stage = Stage::Failed(why.into());
        }
        fn is(&self, n: u8) -> (&'static str, Vec<u32>) {
            const ALL: [&str; 7] = [
                "stopping", "ending", "paused", "waiting", "placing", "loading", "ready",
            ];
            let rows = self.keeper.rows();
            let row = rows.into_iter().find(|r| r.id == id(n));
            row.map_or(("none", vec![]), |r| {
                let state = ALL.into_iter().find(|s| *s == r.state).unwrap();
                (state, r.machines.into_iter().collect())
            })
        }
        fn why(&self, n: u8) -> String {
            let rows = self.keeper.rows();
            let row = rows.into_iter().find(|r| r.id == id(n)).unwrap();
            row.why.unwrap_or_default()
        }
    }

    #[test]
    fn a_model_takes_the_fewest_machines_and_then_the_emptiest() {
        let mut r = Rig::new(4, 16);
        r.start(ask(1, 20)).unwrap();
        r.seconds(10);
        assert_eq!(r.is(1), ("ready", vec![0, 1]));
        r.start(ask(2, 20)).unwrap();
        r.seconds(10);
        assert_eq!(r.is(2), ("ready", vec![2, 3]));
        // (12 GB left on two sets of two, 24 on all four)
        r.start(ask(3, 22)).unwrap();
        r.seconds(10);
        assert_eq!(r.is(3), ("ready", vec![0, 1, 2, 3]));
        r.start(ask(4, 40)).unwrap();
        r.seconds(3);
        assert_eq!(r.is(4), ("waiting", vec![]));
        assert_eq!(
            r.why(4),
            "it takes 40.0 GiB at least, and its machines have 2.0 GiB free"
        );
    }

    #[test]
    fn memory_is_booked_before_a_load_is_done() {
        let mut r = Rig::new(2, 16);
        r.start(ask(1, 20)).unwrap();
        r.start(ask(2, 20)).unwrap();
        r.seconds(2);
        // (the machines still say that everything is free)
        assert_eq!(r.is(1).0, "loading");
        assert_eq!(r.machines[&0].free, 16 * GB);
        assert_eq!(r.is(2).0, "waiting");
        r.seconds(30);
        assert_eq!((r.is(1).0, r.is(2).0), ("ready", "waiting"));
        r.keeper.stop(id(1));
        r.seconds(12);
        assert_eq!((r.is(1).0, r.is(2).0), ("none", "ready"));
    }

    #[test]
    fn a_figure_from_before_a_load_gives_no_memory_out_twice() {
        // (two at the same moment, and a third long after the first is ready)
        let mut r = Rig::new(2, 16);
        r.old = true;
        r.start(ask(1, 20)).unwrap();
        r.start(ask(2, 20)).unwrap();
        r.seconds(30);
        assert_eq!(r.machines[&0].free, 16 * GB);
        r.start(ask(3, 10)).unwrap();
        r.seconds(30);
        assert_eq!(r.is(1), ("ready", vec![0, 1]));
        assert_eq!(r.is(2), ("waiting", vec![]));
        assert_eq!(r.is(3), ("ready", vec![0, 1]));
        // (and one that another program has taken is not given out at all)
        let mut r = Rig::new(2, 16);
        r.machines.values_mut().for_each(|m| m.free = 4 * GB);
        r.start(ask(1, 20)).unwrap();
        let steps = r.keeper.pass(Duration::from_secs(1), &r.machines);
        assert!(matches!(steps[..], [Step::Save(_)]), "{steps:?}");
    }

    #[test]
    fn the_same_files_are_one_model() {
        let mut r = Rig::new(2, 16);
        r.start(ask(2, 4)).unwrap();
        r.start(ask(2, 4)).unwrap();
        let mut again = ask(2, 4);
        again.want.id = id(9);
        assert_eq!(r.start(again.clone()), Err(Refused::There(id(2))));
        r.seconds(9);
        assert_eq!((r.is(2).0, r.is(9).0), ("ready", "none"));
        r.stop(2);
        r.seconds(6);
        assert_eq!(r.is(2).0, "none");
        r.start(again).unwrap();
        r.seconds(9);
        assert_eq!(r.is(9).0, "ready");
    }

    #[test]
    fn a_stop_in_the_middle_of_a_plan_or_a_load_leaves_nothing() {
        let mut r = Rig::new(2, 16);
        r.start(ask(1, 4)).unwrap();
        let steps = r.keeper.pass(Duration::from_secs(1), &r.machines);
        assert!(matches!(steps[..], [Step::Save(_), Step::Plan { .. }]));
        r.stop(1);
        for step in steps {
            r.does(step);
        }
        r.seconds(2);
        assert_eq!((r.is(1).0, r.loaded.len()), ("none", 0));
        r.start(ask(2, 4)).unwrap();
        r.seconds(2);
        assert_eq!(r.is(2).0, "loading");
        r.stop(2);
        r.second();
        assert_eq!(r.is(2).0, "stopping");
        r.seconds(5);
        assert_eq!((r.is(2).0, r.loaded.len()), ("none", 0));
    }

    #[test]
    fn a_lost_machine_moves_only_the_models_that_ran_there() {
        let mut r = Rig::new(4, 16);
        r.start(ask(1, 20)).unwrap();
        r.start(ask(2, 20)).unwrap();
        r.seconds(12);
        assert_eq!((r.is(1).1, r.is(2).1), (vec![0, 1], vec![2, 3]));
        // (a machine that is only quiet is waited for)
        r.machines.get_mut(&1).unwrap().here = false;
        r.seconds(20);
        assert_eq!(r.is(1), ("ready", vec![0, 1]));
        r.lose(1);
        r.seconds(12);
        assert_eq!(r.ended, [(0, 1)]);
        assert_eq!(r.is(1), ("waiting", vec![]));
        assert_eq!(r.is(2), ("ready", vec![2, 3]));
        r.back(1);
        r.seconds(12);
        assert_eq!(r.is(1), ("ready", vec![0, 1]));
        assert_eq!(r.ended, [(0, 1)]);
    }

    #[test]
    fn repeated_losses_and_failed_starts_pause_a_model_until_its_operator_says_so() {
        let mut r = Rig::new(2, 16);
        r.start(ask(1, 4)).unwrap();
        for n in 1..=3 {
            r.seconds(12);
            assert_eq!(r.is(1).0, "ready", "loss {n}");
            r.lose(1);
            r.second();
            r.back(1);
        }
        r.seconds(60);
        assert_eq!(r.is(1).0, "paused");
        assert_eq!(r.why(1), "machine 2 was lost, 3 times in 10 minutes");
        // (over a restart too)
        r.restart();
        r.seconds(10);
        assert_eq!(r.is(1).0, "paused");
        r.keeper.resume(id(1));
        r.seconds(12);
        assert_eq!(r.is(1).0, "ready");
        // A failed start is tried again after 15 s, then 30, then not.
        for wait in [14, 29] {
            r.fail(0, 1, "the engine ended: out of memory");
            r.seconds(3);
            assert_eq!(r.is(1).0, "waiting");
            assert_eq!(r.why(1), "machine 1: the engine ended: out of memory");
            r.seconds(wait - 3);
            assert_eq!(r.is(1).0, "waiting", "{wait}");
            r.seconds(9);
            assert_eq!(r.is(1).0, "ready", "{wait}");
        }
        r.fail(0, 1, "the engine ended: out of memory");
        r.seconds(400);
        assert_eq!(r.is(1).0, "paused");
        // Losses far apart are no pattern.
        r.keeper.resume(id(1));
        for _ in 0..5 {
            r.seconds(300);
            assert_eq!(r.is(1).0, "ready");
            r.lose(1);
            r.second();
            r.back(1);
        }
    }

    #[test]
    fn what_fits_nowhere_is_tried_again_only_when_something_changed() {
        let mut r = Rig::new(2, 16);
        r.start(ask(1, 28)).unwrap();
        r.machines.get_mut(&0).unwrap().files.remove(&files(1));
        r.second();
        assert_eq!(r.why(1), "machine 1 does not have its files");
        r.machines.get_mut(&0).unwrap().files.insert(files(1));
        // (30 GB in all, but one card has too little for its half)
        let mut plans = 0;
        for second in 0..60 {
            r.machines.get_mut(&0).unwrap().free = 13 * GB + second * (1 << 20);
            let other = r.machines.get_mut(&1).unwrap();
            (other.room, other.free) = (17 * GB, 17 * GB);
            for step in r.keeper.pass(Duration::from_secs(1), &r.machines) {
                plans += u32::from(matches!(step, Step::Plan { .. }));
                r.does(step);
            }
        }
        assert_eq!(plans, 1);
        assert_eq!(r.why(1), "no set of machines holds it");
        r.seconds(10);
        assert_eq!(r.is(1).0, "ready");
    }

    #[test]
    fn a_model_on_named_machines_runs_there_or_not_at_all() {
        let mut r = Rig::new(3, 16);
        let on = |places: &[u32]| {
            let mut ask = ask(1, 4);
            ask.want.on = places.iter().copied().collect();
            ask
        };
        assert_eq!(r.start(on(&[1, 5])), Err(Refused::Machines));
        assert_eq!(r.start(on(&[1])), Err(Refused::Machines));
        r.start(on(&[1, 2])).unwrap();
        r.seconds(10);
        assert_eq!(r.is(1), ("ready", vec![1, 2]));
        r.lose(2);
        r.seconds(20);
        assert_eq!(r.is(1), ("waiting", vec![]));
        assert_eq!(r.why(1), "machine 3 is not there");
        r.back(2);
        r.seconds(10);
        assert_eq!(r.is(1), ("ready", vec![1, 2]));
    }

    #[test]
    fn a_machine_that_comes_back_with_a_stage_nobody_placed_ends_it() {
        let mut r = Rig::new(3, 16);
        r.start(ask(1, 20)).unwrap();
        r.seconds(10);
        assert_eq!(r.is(1), ("ready", vec![0, 1]));
        r.cut(1);
        r.seconds(20);
        assert_eq!(r.is(1), ("ready", vec![0, 2]));
        r.back(1);
        r.seconds(5);
        assert_eq!(r.is(1), ("ready", vec![0, 2]));
        assert_eq!(r.ended, [(0, 1), (1, 1)]);
        assert!(r.machines[&1].stages.is_empty());
    }

    #[test]
    fn a_stage_that_never_shows_or_never_loads_is_given_up() {
        let mut r = Rig::new(2, 16);
        r.start(ask(1, 4)).unwrap();
        r.seconds(10);
        // (its daemon was started again, and has nothing)
        r.machines.get_mut(&1).unwrap().stages.clear();
        r.loaded.remove(&(1, files(1)));
        r.seconds(19);
        assert_eq!(r.is(1).0, "loading");
        r.seconds(4);
        assert_eq!(r.why(1), "machine 2 has no stage of it");
        r.seconds(25);
        assert_eq!(r.is(1).0, "ready");
        let stuck = r.machines.get_mut(&1).unwrap().stages.get_mut(&files(1));
        *stuck.unwrap() = Stage::Loads;
        r.loaded.get_mut(&(1, files(1))).unwrap().1 = u32::MAX;
        r.seconds(900 + 4 * 1024 / 50);
        assert_eq!(r.is(1).0, "loading");
        r.seconds(4);
        assert_eq!(r.why(1), "it did not load in 16 minutes");
    }

    #[test]
    fn a_coordinator_restarted_in_the_middle_of_a_load_books_it_still() {
        let mut r = Rig::new(2, 16);
        r.start(ask(1, 20)).unwrap();
        r.seconds(2);
        assert_eq!(r.is(1), ("loading", vec![0, 1]));
        r.restart();
        r.start(ask(2, 20)).unwrap();
        r.seconds(20);
        assert_eq!((r.is(1).0, r.is(2).0), ("ready", "waiting"));
    }

    #[test]
    fn a_restarted_coordinator_finds_its_models_where_they_run() {
        let mut r = Rig::new(3, 16);
        r.start(ask(1, 20)).unwrap();
        r.seconds(10);
        assert_eq!(r.is(1), ("ready", vec![0, 1]));
        r.restart();
        r.seconds(3);
        assert_eq!((r.is(1), r.ended.len()), (("ready", vec![0, 1]), 0));
    }

    /// Machines that go and come back, starts, stops, failures and restarts of the coordinator in
    /// any order: no card ever holds more than it has (`Rig` checks it), no model has two stages on
    /// one machine, a stopped one is never placed, and once it is quiet all that can run does.
    #[test]
    fn whatever_happens_no_memory_is_booked_twice_and_what_can_run_does() {
        for seed in 1..200u64 {
            let mut x = seed;
            let mut roll = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % n
            };
            let mut r = Rig::new(4, 16);
            r.old = seed % 2 == 0;
            let mut stopped = BTreeSet::new();
            for _ in 0..400 {
                let (n, place) = (roll(6) as u8 + 1, roll(4) as u32);
                match roll(40) {
                    // (`asks::Book` keeps a stopped one from here)
                    0..=3 if !stopped.contains(&n) => {
                        r.start(ask(n, 3 * u64::from(n))).unwrap();
                    }
                    4 => {
                        r.stop(n);
                        stopped.insert(n);
                    }
                    5 => r.lose(place),
                    12 => r.cut(place),
                    6..=8 => r.back(place),
                    9 if r.machines[&place].stages.get(&files(n)) == Some(&Stage::Ready) => {
                        r.fail(place, n, "it failed");
                    }
                    10 => r.restart(),
                    11 => r.keeper.resume(id(n)),
                    _ => (),
                }
                r.second();
                for n in &stopped {
                    assert!(matches!(r.is(*n).0, "none" | "stopping"), "seed {seed}");
                }
            }
            (0..4).for_each(|p| r.back(p));
            (1..7).for_each(|n| r.keeper.resume(id(n)));
            r.seconds(200);
            for row in r.keeper.rows() {
                // (what waits has no room beside the others: 64 GB are not enough for all)
                let need = u64::from(number(row.id)) * 3 * GB;
                let used: u64 = r.loaded.values().map(|(bytes, _)| bytes).sum();
                let free = 4 * r.size - used;
                assert!(
                    row.state == "ready" || need > free / 2,
                    "seed {seed}: {row:?} with {free} free"
                );
            }
        }
    }
}
