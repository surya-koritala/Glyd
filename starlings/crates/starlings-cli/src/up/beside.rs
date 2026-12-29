//! The models that a cluster runs beside the one it was started with (#200).
//!
//! `Beside` is the coordinator's half. Once a second it reads what was asked for (`asks`), hears
//! what every machine says of itself, lets the `keeper` decide what is next, and does that. `Hand`
//! is each machine's half, the coordinator's own machine's too: it is given that machine's orders,
//! whole each time, holds each against its own engine, model files and GPU as `join` does the
//! cluster's plan, starts and ends the stages, and says what came of it.
use super::*;
use crate::asks::{self, Asked, Found, Word};
use crate::brings::{Bring, Part};
use crate::cluster::{Command as Admin, Reply};
use crate::fetches::{self, MOST_TASKS, Task, What};
use crate::keeper::{self, Keeper, Kept, Machines, Row, Stage, Step, Want};
use starlings_protocol::RequestId as Id;
use starlings_security::MOST_STAGES;
use std::collections::BTreeSet;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// The time between two looks.
const TURN: Duration = Duration::from_secs(1);
/// A model whose files were not found is looked for again after this.
const LOOK_AGAIN: Duration = Duration::from_secs(60);
/// The card's free memory is asked for this often, while a model is asked for.
const CARD_EVERY: Duration = Duration::from_secs(5);
/// What a machine says of itself is said again this often where nothing of it changed, ...
const SAY_EVERY: Duration = Duration::from_secs(10);
/// ... and is believed for so long.
const SAID_GOOD: Duration = Duration::from_secs(30);
/// How the models stand is said again this often where nothing of it changed.
const STAND_EVERY: Duration = Duration::from_secs(4);
/// So many models are looked for by one order: it fits an answer to a heartbeat.
const LOOKS: usize = 4;
/// The bytes of a reason that a machine gives, cut where it is longer.
const MOST_WHY: usize = 160;

/// One thing that a machine is asked to do for as long as it is in its list.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Order {
    /// It says which of these models it has the files of.
    Look(Vec<Look>),
    /// It serves its stage of this plan.
    Run(Box<Run>),
    /// It downloads these models from the Hub, or deletes them.
    Files(Vec<Task>),
}
#[derive(serde::Serialize, serde::Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Look {
    files: Digest,
    /// Its name and revision on the Hub, where the coordinator has it from there; else the name of
    /// its folder.
    hub: Option<[String; 2]>,
    folder: Option<String>,
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    files: Digest,
    /// As it was asked for, to name it on the screen.
    name: String,
    context: u32,
    drafts: u32,
    plan: PlanCode,
}
impl Run {
    /// What its stages say they serve (`plan_check`): a stage of another plan is another stage.
    fn check(&self) -> Result<Digest> {
        let plan = &self.plan;
        plan_check(&plan.form, &plan.ranges, &plan.hosts, &self.files)
    }
}

/// What a machine says of itself, in one line with each heartbeat.
#[derive(serde::Serialize, serde::Deserialize, Clone, Default, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Says {
    /// Its card's free memory, and the number of that measurement.
    free: u64,
    sample: u64,
    /// The models it was asked to look for, and has.
    files: Vec<Digest>,
    stages: Vec<Holds>,
    tasks: Vec<Does>,
}
/// How a task stands, and how much of the model's files is there.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Does {
    id: Id,
    stands: fetches::State,
    held: u64,
}
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Holds {
    files: Digest,
    state: State,
    why: String,
}
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
enum State {
    Loads,
    Ready,
    Ends,
    Failed,
}
impl Says {
    /// A machine's word: none where it is no such line, or has more in it than a machine can.
    fn read(text: &str) -> Option<Self> {
        let says: Self = decode(text).ok()?;
        let few = says.files.len() <= asks::MOST_ASKS
            && says.stages.len() <= MOST_STAGES
            && says.tasks.len() <= MOST_TASKS;
        let is_line = cluster_plan::is_line;
        let lines = says.stages.iter().all(|s| is_line(&s.why, MOST_WHY))
            && (says.tasks.iter()).all(|t| is_line(t.stands.why(), fetches::MOST_WHY));
        (few && lines).then_some(says)
    }
}

/// A command to the daemon in `state`, from this program itself; its answer, or why not.
fn tell(state: &Path, command: &Admin) -> Result<String> {
    let reply: std::result::Result<Reply, _> =
        in_turn(state, || starlings_security::admin_call(state, command));
    match reply {
        Ok(reply) if reply.ok => Ok(reply.message),
        Ok(reply) => Err(reply.message),
        Err(e) => Err(format!("{}: {e}", state.display())),
    }
}
/// A reason as it goes to another machine or on the screen: one line, cut short.
pub(super) fn line(why: &str) -> String {
    cluster_plan::line(why, MOST_WHY)
}

/// The planner's words with the model's `name` in them, not its folder's: what is missing comes
/// last, and has to fit the row.
fn in_its_name(why: &str, folder: Option<&str>, name: &str) -> String {
    let why = why.strip_prefix(cluster_plan::REFUSES).unwrap_or(why);
    match folder.filter(|f| !f.is_empty()) {
        Some(folder) => why.replace(folder, name),
        None => why.to_owned(),
    }
}

/// A model whose files are on this machine, as its engine describes it.
#[derive(Clone)]
struct Here {
    o: Options,
    layers: u32,
    boundary: serde_json::Value,
}
/// Where a daemon keeps what it has read of a model's files (`model_files::sealed_at`).
fn seals(worker: &Path, files: &Digest) -> PathBuf {
    worker.join("models").join(&files.as_str()[..16])
}
/// Reads the model in the folder `at`, with what `known` says of its files from last time.
/// `o`: how this machine runs its cluster's own model.
fn read_here(o: &Options, at: PathBuf, worker: &Path, known: Option<&Digest>) -> Result<Here> {
    let mut o = Options {
        model: at,
        level: None,
        form: cluster_plan::Form::default(),
        context: 4096,
        sessions: 0,
        most: 0,
        named: false,
        drafts: 0,
        yes: false,
        ..o.clone()
    };
    let seal = known.map(|files| seals(worker, files));
    o.read_model(seal.as_deref().filter(|s| s.is_dir()))?;
    if known.is_some_and(|files| *files != o.model_files) {
        return Err(format!("{} has other files", o.model.display()));
    }
    let dir = seals(worker, &o.model_files);
    for dir in [&worker.join("models"), &dir] {
        PrivateDir::ensure(dir).map_err(|e| format!("{}: {e:?}", dir.display()))?;
    }
    crate::model_files::write_seal(&dir, &o.model, &o.model_files, &o.seal, o.verify_files)?;
    let (layers, boundary, _) = model_of(&o, &dir.join("describe"))?;
    Ok(Here {
        o,
        layers,
        boundary,
    })
}

/// This machine's half.
#[derive(Default)]
pub(super) struct Hand {
    at: Option<Instant>,
    found: BTreeMap<Digest, Here>,
    looked: BTreeMap<Digest, Instant>,
    looking: Option<(Digest, Receiver<Option<Here>>)>,
    /// What came of the stage of each model that it is asked to run.
    runs: BTreeMap<Digest, Ran>,
    /// The folder of each model whose stage it started, for as long as its daemon has that stage.
    serves: BTreeMap<Digest, PathBuf>,
    files: files::Files,
    /// Its daemon has no other model's stage, and nothing asks for one.
    quiet: bool,
    card: Option<Instant>,
    says: Says,
    said: Option<(Instant, String)>,
    /// What goes wrong between it and its daemon, and for how many turns.
    trouble: (String, u32),
}
struct Ran {
    plan: Digest,
    /// Why it was not started; it is not tried again with this plan.
    why: Option<String>,
}
impl Look {
    fn of(here: &Here) -> Self {
        let hub = meet::hub_name(&here.o.model);
        let folder = here.o.model.file_name().and_then(|f| f.to_str());
        Self {
            files: here.o.model_files.clone(),
            folder: folder.filter(|_| hub.is_none()).map(str::to_owned),
            hub,
        }
    }
    /// What a download is to bring.
    fn brought(task: &Task) -> Option<Self> {
        let of = task.files.clone().filter(|_| task.what == What::Fetch)?;
        Some(Self {
            files: of,
            hub: Some([task.hub.0.clone(), task.hub.1.clone()?]),
            folder: None,
        })
    }
    /// Where the model may be on this machine: in the Hub's cache, beside the cluster's own model,
    /// or where this machine keeps what it took from the first one. What the coordinator says names
    /// a folder there and nothing else.
    fn places(&self, o: &Options, state: &Path) -> Vec<PathBuf> {
        let name = |f: &&str| {
            (1..=96).contains(&f.len())
                && !f.starts_with(['.', '-'])
                && (f.bytes()).all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        };
        let folder = self.folder.as_deref().filter(name);
        let beside = folder.and_then(|f| Some(o.model.parent()?.join(f)));
        (self.hub.as_ref().and_then(meet::own_copy).into_iter())
            .chain(beside)
            .chain(crate::model_take::taken(state, &self.files))
            .filter(|p| p.is_dir())
            .collect()
    }
}
/// The orders this machine's worker heard last; None before it has heard any.
fn orders_in(worker: &Path) -> Result<Option<Vec<Order>>> {
    let file = crate::cluster::ORDERS_FILE;
    if !worker.join(file).exists() {
        return Ok(None);
    }
    let bytes = crate::cluster::bytes_of(&private(worker)?, file, 1 << 20)?;
    let texts: Vec<String> = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    orders(&texts).map(Some)
}
fn orders(texts: &[String]) -> Result<Vec<Order>> {
    (texts.iter().map(|text| decode(text)))
        .collect::<Result<_>>()
        .map_err(|_| "the coordinator asks for something that this Glyd does not read".into())
}
/// A stage as the daemon lists it.
fn holds(stage: &serde_json::Value) -> Option<Holds> {
    let state = match stage["state"].as_str()? {
        _ if stage["leaves"] == true => State::Ends,
        "ready" => State::Ready,
        "failed" => State::Failed,
        _ => State::Loads,
    };
    let why = stage["error"].as_str().filter(|_| state == State::Failed);
    Some(Holds {
        files: stage["model"].as_str()?.to_owned().try_into().ok()?,
        state,
        why: line(why.unwrap_or_default()),
    })
}
impl Hand {
    /// On a machine that does not coordinate, as often as it likes: once a second its orders are
    /// read and followed, and what came of them is said.
    pub fn tick(&mut self, part: &Joined) {
        if self.at.is_some_and(|t| t.elapsed() < TURN) {
            return;
        }
        self.at = Some(Instant::now());
        let done = orders_in(&part.worker)
            .and_then(|orders| self.turn(part, orders.as_deref()))
            .and_then(|()| self.say(part));
        // (its daemon is started again now and then: only what stays wrong is said)
        let why = done.err().unwrap_or_default();
        self.trouble = match self.trouble.0 == why {
            true => (why, self.trouble.1.saturating_add(1)),
            false => (why, 1),
        };
        if self.trouble.1 == 10 && !self.trouble.0.is_empty() {
            println!("The cluster's other models: {}", self.trouble.0);
        }
    }
    fn turn(&mut self, part: &Joined, orders: Option<&[Order]>) -> Result<()> {
        let Some(orders) = orders else {
            return Ok(());
        };
        let (mut looks, mut runs, mut tasks) = (Vec::new(), Vec::new(), Vec::new());
        for order in orders {
            match order {
                Order::Look(some) => looks.extend(some),
                Order::Run(run) => runs.push(&**run),
                Order::Files(some) => tasks.extend(some.iter().cloned()),
            }
        }
        tasks.truncate(MOST_TASKS);
        if self.quiet && looks.is_empty() && runs.is_empty() && tasks.is_empty() {
            self.says = Says::default();
            return Ok(());
        }
        // (whether what a download brought is what was asked for is seen as for any other model)
        let brought: Vec<Look> = tasks.iter().filter_map(Look::brought).collect();
        self.look(
            part,
            &looks.iter().copied().chain(&brought).collect::<Vec<_>>(),
        );
        self.files(part, &tasks, &looks);
        if !looks.is_empty() {
            self.measure();
        }
        self.says.stages = self.bring(part, &runs)?;
        self.quiet = runs.is_empty() && self.says.stages.is_empty() && self.files.idle();
        self.says.files = (looks.iter().map(|l| &l.files))
            .filter(|files| self.found.contains_key(files))
            .cloned()
            .collect();
        Ok(())
    }
    /// Downloads and deletes what it was asked to. `looks`: the models that it is to have the files
    /// of. Theirs stay, as do those of every stage that is here still.
    fn files(&mut self, part: &Joined, tasks: &[Task], looks: &[&Look]) {
        let mut kept = vec![part.o.model.clone()];
        if !tasks.is_empty() {
            kept.extend(self.serves.values().cloned());
            let found = looks.iter().filter_map(|l| self.found.get(&l.files));
            kept.extend(found.map(|here| here.o.model.clone()));
            // (one that was not read yet is about to be)
            kept.extend(looks.iter().flat_map(|l| l.places(&part.o, &part.state)));
        }
        let looking = self.looking.as_ref().map(|(files, _)| files);
        let whole = |files: &Digest| match self.found.contains_key(files) {
            true => Some(true),
            false if looking == Some(files) || !self.looked.contains_key(files) => None,
            false => Some(false),
        };
        let ended = self.files.turn(&part.o.engine, tasks, whole, &kept);
        for task in tasks.iter().filter(|t| ended.contains(&t.id)) {
            if let Some(files) = &task.files {
                self.looked.remove(files);
            }
        }
        self.says.tasks = (self.files.stand().into_iter())
            .map(|(id, stands, held)| Does { id, stands, held })
            .collect();
    }
    /// Looks for one model at a time, beside everything else: its files may be read whole.
    fn look(&mut self, part: &Joined, looks: &[&Look]) {
        let asked = |files: &Digest| looks.iter().any(|l| l.files == *files);
        self.found.retain(|files, _| asked(files));
        self.looked.retain(|files, _| asked(files));
        if let Some((files, heard)) = &self.looking {
            match heard.try_recv() {
                Ok(Some(here)) => {
                    self.found.insert(files.clone(), here);
                }
                Ok(None) | Err(TryRecvError::Disconnected) => (),
                Err(TryRecvError::Empty) => return,
            }
            self.looking = None;
        }
        let due = |look: &&&Look| {
            let last = self.looked.get(&look.files);
            !self.found.contains_key(&look.files) && last.is_none_or(|t| t.elapsed() >= LOOK_AGAIN)
        };
        let Some(look) = looks.iter().find(due) else {
            return;
        };
        self.looked.insert(look.files.clone(), Instant::now());
        let (say, heard) = channel();
        let (look, o) = ((*look).clone(), part.o.clone());
        let (worker, state) = (part.worker.clone(), part.state.clone());
        self.looking = Some((look.files.clone(), heard));
        thread::spawn(move || {
            let mut places = look.places(&o, &state).into_iter();
            let here = places.find_map(|at| read_here(&o, at, &worker, Some(&look.files)).ok());
            let _ = say.send(here);
        });
    }
    /// What the card has free now. (A stage's memory is on the first one.)
    fn measure(&mut self) {
        if self.card.is_some_and(|t| t.elapsed() < CARD_EVERY) {
            return;
        }
        self.card = Some(Instant::now());
        let free = match cfg!(target_os = "macos") {
            true => Some(mac_available()),
            false => nvidia_gpus().ok().and_then(|g| Some(g.first()?.free)),
        };
        let Some(free) = free else { return };
        // (a number above every one from before this program started)
        let time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
        let time = time.map_or(0, |t| t.as_secs() / CARD_EVERY.as_secs());
        self.says.free = free;
        self.says.sample = (self.says.sample + 1).max(time);
    }
    /// Ends the stages that are not asked for, starts those that are and are not there, and says
    /// how each stands.
    fn bring(&mut self, part: &Joined, runs: &[&Run]) -> Result<Vec<Holds>> {
        let text = tell(&part.worker, &Admin::Stages)?;
        let list: Vec<serde_json::Value> =
            serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let others = list.iter().filter_map(holds);
        let mut stages: Vec<Holds> = others.filter(|h| h.files != part.o.model_files).collect();
        self.runs
            .retain(|files, _| runs.iter().any(|r| r.files == *files));
        for stage in stages.iter_mut().filter(|s| s.state != State::Ends) {
            let run = runs.iter().find(|r| r.files == stage.files);
            let plan = run.map(|r| r.check()).transpose()?;
            let is = self.runs.get(&stage.files).map(|ran| &ran.plan);
            if plan.is_none() || plan.as_ref() != is {
                let model = stage.files.clone();
                tell(&part.worker, &Admin::StageEnd { model })?;
                stage.state = State::Ends;
            }
        }
        for run in runs {
            if stages.iter().any(|s| s.files == run.files) {
                continue;
            }
            let plan = run.check()?;
            let before = self.runs.get(&run.files).filter(|ran| ran.plan == plan);
            let why = match before.and_then(|ran| ran.why.clone()) {
                Some(why) => Some(why),
                None => {
                    let why = self.start(part, run).err().map(|why| line(&why));
                    match (&why, self.found.get(&run.files)) {
                        (Some(why), _) => {
                            println!("{} does not run on this machine: {why}", line(&run.name));
                        }
                        (None, here) => {
                            let at = here.map(|here| (run.files.clone(), here.o.model.clone()));
                            self.serves.extend(at);
                        }
                    }
                    why
                }
            };
            stages.push(Holds {
                files: run.files.clone(),
                state: match why {
                    Some(_) => State::Failed,
                    None => State::Loads,
                },
                why: why.clone().unwrap_or_default(),
            });
            self.runs.insert(run.files.clone(), Ran { plan, why });
        }
        self.serves
            .retain(|files, _| stages.iter().any(|s| s.files == *files));
        Ok(stages)
    }
    /// This machine's stage of a plan that its own engine makes the same.
    fn start(&self, part: &Joined, run: &Run) -> Result<()> {
        let here = (self.found.get(&run.files)).ok_or("its files are not on this machine")?;
        let own = Joined {
            o: Options {
                context: run.context,
                drafts: run.drafts,
                // (any but the first, which the plan names)
                slot: 1,
                ..here.o.clone()
            },
            layers: here.layers,
            boundary: here.boundary.clone(),
            ..part.clone()
        };
        let saved = own.placed(0, &run.plan)?.ok_or("its plan is of others")?;
        let stage = own.stage(&saved)?;
        let approved = starlings_protocol::content_hash(&stage).map_err(|e| format!("{e:?}"))?;
        let config = Box::new(stage);
        tell(&part.worker, &Admin::Stage { config, approved })?;
        let [start, end] = saved.range;
        println!(
            "RUNS HERE: layers {start}..{end} of {}, as the cluster was asked.",
            line(&run.name)
        );
        Ok(())
    }
    /// Says it to this machine's daemon, whose heartbeats carry it.
    fn say(&mut self, part: &Joined) -> Result<()> {
        let text = encode(&self.says)?;
        let file = crate::cluster::SAID_FILE;
        let there = part.worker.join(file).exists();
        let same = |(at, said): &(Instant, String)| *said == text && at.elapsed() < SAY_EVERY;
        if there && self.said.as_ref().is_some_and(same) {
            return Ok(());
        }
        private(&part.worker)?
            .write_atomic(file, text.as_bytes())
            .map_err(|e| format!("{file}: {e:?}"))?;
        self.said = Some((Instant::now(), text));
        Ok(())
    }
}

/// The coordinator's half.
#[derive(Default)]
pub(super) struct Beside {
    /// The cluster's own model serves.
    pub serves: bool,
    at: Option<Instant>,
    /// This machine as one of the cluster's; None where the cluster has no other.
    part: Option<Joined>,
    hand: Hand,
    keeper: Keeper,
    models: BTreeMap<Id, Model>,
    /// The daemon that what follows was given to (`Page::began`).
    began: Option<Id>,
    given: Option<BTreeMap<String, Vec<String>>>,
    permitted: BTreeSet<Digest>,
    /// What the keeper wants written down.
    saves: BTreeMap<Id, Kept>,
    planning: Option<Planning>,
    brings: BTreeMap<Id, Brings>,
    stood: Option<(Instant, Vec<Row>, asks::First)>,
    trouble: (String, u32),
}
/// A download or a delete, as its machines are told of it.
#[derive(Default)]
struct Brings {
    /// The files that this machine has of the model: the others bring the same.
    known: Option<Known>,
    looking: Option<Receiver<Result<Known>>>,
    /// Why these files could not be read here, and when: the others wait for that.
    unread: Option<(Instant, String)>,
    said: Vec<Part>,
}
struct Known {
    files: Digest,
    revision: String,
    bytes: u64,
}
struct Model {
    want: Want,
    here: Option<Here>,
    /// Why it is not the keeper's yet.
    trouble: Option<String>,
    looked: Option<Instant>,
    looking: Option<Receiver<Result<Here>>>,
    resumed: u32,
    runs: Option<Runs>,
    /// How it stood when the screen said so last.
    shown: String,
}
/// Where a model runs, and how its machines are told.
struct Runs {
    order: String,
    pipeline: PipelineRoute,
    set: BTreeSet<u32>,
    free: BTreeMap<u32, u64>,
    slots: BTreeMap<u32, u32>,
    hosts: Vec<IpAddr>,
    /// The coordinator's daemon takes requests for it.
    put: bool,
}
/// The sets of machines that the planner has yet to be asked about, for one model.
struct Planning {
    id: Id,
    sets: VecDeque<BTreeSet<u32>>,
    free: BTreeMap<u32, u64>,
    why: String,
}

impl Model {
    fn new(asked: &Asked) -> Self {
        Self {
            want: asked.want.clone(),
            here: None,
            trouble: Some("its files are looked for".into()),
            looked: None,
            looking: None,
            resumed: asked.resumed,
            runs: None,
            shown: String::new(),
        }
    }
    fn name(&self) -> String {
        let level = self.want.level.as_ref().map(|l| format!(":{l}"));
        self.want.model.clone() + &level.unwrap_or_default()
    }
    /// Looks for its files on this machine, beside everything else, and again in a minute.
    fn look(&mut self, first: &Cluster, known: Option<Digest>) {
        if let Some(heard) = &self.looking {
            match heard.try_recv() {
                Err(TryRecvError::Empty) => return,
                Ok(Ok(here)) => {
                    (self.here, self.trouble) = (Some(here), None);
                }
                Ok(Err(why)) => self.trouble = Some(why),
                Err(TryRecvError::Disconnected) => {
                    self.trouble = Some("its files could not be read".into());
                }
            }
            self.looking = None;
        }
        if self.here.is_some() || self.looked.is_some_and(|t| t.elapsed() < LOOK_AGAIN) {
            return;
        }
        self.looked = Some(Instant::now());
        let (say, heard) = channel();
        self.looking = Some(heard);
        let (first, want) = (first.clone(), self.want.clone());
        thread::spawn(move || {
            let _ = say.send(found(&first, &want, known.as_ref()));
        });
    }
    /// It on the machines `set`, with this much of each, as the engine plans it there; and what it
    /// takes of each.
    fn place(
        &self,
        first: &Cluster,
        set: &BTreeSet<u32>,
        free: &BTreeMap<u32, u64>,
        slots: BTreeMap<u32, u32>,
    ) -> Result<(Runs, BTreeMap<u32, u64>)> {
        let here = self.here.as_ref().ok_or("its files are not here")?;
        let want = &self.want;
        let mut c = first.clone();
        c.o = Options {
            context: want.context,
            sessions: want.sessions.unwrap_or(0),
            named: want.sessions.is_some(),
            drafts: want.drafts,
            level: want.level.clone(),
            ..here.o.clone()
        };
        (c.layers, c.boundary) = (here.layers, here.boundary.clone());
        c.taken = BTreeMap::new();
        c.saved.manifest = here.o.model_files.clone();
        c.saved.name = crate::api::words::name(&here.o.model);
        (c.saved.context, c.saved.drafts) = (want.context, want.drafts);
        c.saved.slots = vec![0; c.saved.roster.len()];
        for machine in &mut c.saved.roster {
            let free = free.get(&machine.place).copied().unwrap_or(0);
            machine.member.free = free.min(machine.member.free);
        }
        for (&place, &slot) in &slots {
            let at = c.saved.slots.get_mut(place as usize);
            *at.ok_or("a machine that the cluster does not have")? = slot;
        }
        if !set.contains(&c.saved.me) {
            c.local.clear();
        }
        let places: Vec<usize> = set.iter().map(|&p| p as usize).collect();
        println!("{}, on {}:", self.name(), c.words(&places));
        let (mut planned, records) = c.planned_for(&places)?;
        // (its own plan's sessions, whatever the cluster's own model has)
        planned.saved.most = planned.o.most;
        let run = Order::Run(Box::new(Run {
            files: here.o.model_files.clone(),
            name: self.name(),
            context: want.context,
            drafts: want.drafts,
            plan: planned.plan_code()?,
        }));
        let saved = &planned.saved;
        let bytes = (saved.places.iter().zip(&saved.bytes))
            .map(|(p, b)| (*p, stage_total(*b, saved.sessions)))
            .collect();
        let runs = Runs {
            order: encode(&run)?,
            pipeline: records.pipeline,
            set: set.clone(),
            free: free.clone(),
            slots,
            hosts: planned.hosts(),
            put: false,
        };
        Ok((runs, bytes))
    }
}
/// The model that is wanted, on this machine. What it takes is the planner's to say, of the
/// machines it is placed on.
fn found(first: &Cluster, want: &Want, known: Option<&Digest>) -> Result<Here> {
    let worker = &first.local.first().ok_or("no stage")?.0;
    let at = folder_of(&want.model, &first.o)?;
    match known {
        // (files of another release since it was asked for are what is there now)
        Some(files) => read_here(&first.o, at.clone(), worker, Some(files))
            .or_else(|_| read_here(&first.o, at, worker, None)),
        None => read_here(&first.o, at, worker, None),
    }
}
/// The folder of a model on this machine: as it was named, or, where another machine was asked for
/// it, the one of its name beside the cluster's own model. Nothing is downloaded.
fn folder_of(model: &str, o: &Options) -> Result<PathBuf> {
    let missing = || format!("{model} is not on this machine, which coordinates the cluster");
    let path = Path::new(model);
    if path.is_absolute() {
        let beside = || Some(o.model.parent()?.join(path.file_name()?));
        return (path.is_dir().then(|| path.to_path_buf()))
            .or_else(|| beside().filter(|p| p.is_dir()))
            .ok_or_else(missing);
    }
    let name = model.replace('/', "--");
    let there = crate::surroundings::hub_cache().is_some_and(|hub| {
        let head = format!("models--{name}/refs/main");
        hub.join(head).is_file()
    });
    match there && model.split('/').count() == 2 && !name.contains(['\\', ':']) {
        true => model_dir(path, &o.engine, false),
        false => Err(missing()),
    }
}

impl Beside {
    pub fn new(first: &Cluster) -> Self {
        Self {
            part: (!first.saved.roster.is_empty())
                .then(|| first.part().ok())
                .flatten(),
            ..Self::default()
        }
    }
    /// The bytes that the other models have booked of each machine, by its place.
    pub fn booked(&self) -> BTreeMap<u32, u64> {
        self.keeper.booked()
    }
    /// Beside what `up` does for its own model, as often as it likes: once a second it is seen to
    /// that what was asked for runs.
    pub fn tick(&mut self, first: &Cluster) {
        let time = self.at.map_or(TURN, |t| t.elapsed());
        if time < TURN {
            return;
        }
        self.at = Some(Instant::now());
        let why = self.turn(first, time).err().unwrap_or_default();
        self.trouble = match self.trouble.0 == why {
            true => (why, self.trouble.1.saturating_add(1)),
            false => (why, 1),
        };
        if self.trouble.1 == 10 && !self.trouble.0.is_empty() {
            println!("The cluster's other models: {}", self.trouble.0);
        }
    }
    fn turn(&mut self, first: &Cluster, time: Duration) -> Result<()> {
        let coordinator = first.coordinator();
        let page = asks::all(&coordinator)?;
        if self.began.replace(page.began) != Some(page.began) {
            // (a daemon that has just started knows its approved launch, and no more)
            self.given = None;
            let runs = self.models.values_mut().filter_map(|m| m.runs.as_mut());
            runs.for_each(|r| r.put = false);
        }
        let Some(part) = self.part.clone() else {
            let why = "a cluster on one machine runs the model it was started with, and no other";
            let rows = page.asks.iter().map(|(asked, _)| waits(asked.want.id, why));
            return self.stand(first, rows.collect());
        };
        let told = |g: &BTreeMap<String, Vec<String>>| g.values().all(Vec::is_empty);
        let brings: Vec<Bring> = (crate::brings::all(&coordinator)?.into_iter())
            .filter(|page| !page.over)
            .filter_map(|page| page.bring)
            .collect();
        let none = page.asks.is_empty() && brings.is_empty();
        if none && self.models.is_empty() && self.given.as_ref().is_some_and(told) {
            self.hand.turn(&part, Some(&[]))?;
            return self.stand(first, Vec::new());
        }
        let view = standing(&coordinator).ok_or("the machines could not be read")?;
        let machines = self.machines(first, &view)?;
        self.hear(first, &page.asks, &machines);
        for step in self.keeper.pass(time, &machines) {
            match step {
                Step::Save(kept) => drop(self.saves.insert(kept.ask.want.id, kept)),
                Step::Plan { id, sets, free } => {
                    self.planning = Some(Planning {
                        id,
                        sets: sets.into(),
                        free,
                        why: "no set of its machines holds it".into(),
                    });
                }
                // (what no order asks for, a machine ends)
                Step::End { .. } => (),
            }
        }
        // (written down before a machine is told of it: a coordinator that starts again knows of
        // all that runs)
        self.save(&coordinator)?;
        let rows = self.keeper.rows();
        self.serve(first, &view, &rows)?;
        self.bring(first, &view, &brings)?;
        let orders = self.orders(first, &brings);
        if self.given.as_ref() != Some(&orders) {
            let input = write(&coordinator, "orders.json", &orders)?;
            tell(&coordinator, &Admin::Orders { input })?;
            self.given = Some(orders.clone());
        }
        let own = orders.get(&part.node).map_or(&[][..], Vec::as_slice);
        self.hand.turn(&part, Some(&self::orders(own)?))?;
        for (asked, _) in page.asks.iter().filter(|(a, _)| a.stops) {
            let id = asked.want.id;
            if !rows.iter().any(|r| r.id == id) {
                self.models.remove(&id);
                asks::say(&coordinator, Word::Gone { id })?;
                println!("STOPPED: {}", line(&asked.want.model));
            }
        }
        self.show(&coordinator, &rows);
        let more = (self.models.iter())
            .filter(|(id, _)| !rows.iter().any(|r| r.id == **id))
            .filter_map(|(id, m)| Some(waits(*id, m.trouble.as_ref()?)));
        let all = rows.iter().cloned().chain(more).collect();
        self.stand(first, all)?;
        self.plan(first, &machines);
        Ok(())
    }
    /// The machines of the cluster as the keeper is told of them.
    fn machines(&self, first: &Cluster, view: &BTreeMap<String, Standing>) -> Result<Machines> {
        let saved = &first.saved;
        let said = self.says(first)?;
        let seen = first.seen(view);
        let machine = |(m, machine): (usize, &Machine)| {
            let says = said.get(&machine.place);
            // (what the cluster's own model has of it, whether it is loaded now or not)
            let stage = saved.places.iter().position(|p| *p == machine.place);
            let own = stage.map_or(0, |k| stage_total(saved.bytes[k], saved.sessions));
            let stage = |s: &Holds| {
                let state = match s.state {
                    State::Loads => Stage::Loads,
                    State::Ready => Stage::Ready,
                    State::Ends => Stage::Ends,
                    State::Failed => Stage::Failed(line(&s.why)),
                };
                (s.files.clone(), state)
            };
            let one = keeper::Machine {
                here: seen[m].is_some_and(|p| p.state == PresenceState::Here),
                lost: lost(&seen[m]),
                room: machine.member.free.saturating_sub(own),
                free: says.map_or(0, |s| s.free),
                sample: says.map_or(0, |s| s.sample),
                files: says.map_or_else(BTreeSet::new, |s| s.files.iter().cloned().collect()),
                stages: says.map_or_else(BTreeMap::new, |s| s.stages.iter().map(stage).collect()),
            };
            (machine.place, one)
        };
        Ok(saved.roster.iter().enumerate().map(machine).collect())
    }
    /// What the operator asked for, as the keeper is told of it once the files are found.
    fn hear(&mut self, first: &Cluster, asked: &[(Asked, Option<Row>)], machines: &Machines) {
        self.models
            .retain(|id, _| asked.iter().any(|(a, _)| a.want.id == *id));
        for (asked, _) in asked {
            let id = asked.want.id;
            if asked.stops {
                self.keeper.stop(id);
                continue;
            }
            let model = (self.models.entry(id)).or_insert_with(|| Model::new(asked));
            if self.keeper.ids().contains(&id) {
                if asked.resumed != model.resumed {
                    self.keeper.resume(id);
                    model.resumed = asked.resumed;
                }
                continue;
            }
            model.look(first, asked.found.as_ref().map(|f| f.files.clone()));
            let Some(here) = &model.here else { continue };
            let files = here.o.model_files.clone();
            if files == first.saved.manifest {
                model.trouble = Some("the cluster was started with this model".into());
                continue;
            }
            let ask = keeper::Ask {
                want: asked.want.clone(),
                files,
                // (the planner says what is missing)
                bytes: 1,
            };
            if asked.paused.is_some() {
                self.keeper.again(Kept {
                    ask,
                    at: BTreeMap::new(),
                    paused: asked.paused.clone(),
                });
                continue;
            }
            model.trouble = match self.keeper.start(ask, machines) {
                Ok(()) => None,
                Err(keeper::Refused::There(id)) => {
                    let id = &id.to_string()[..8];
                    Some(format!("the same files run already, as {id}"))
                }
                Err(keeper::Refused::Machines) => {
                    Some("it names a machine that the cluster does not have".into())
                }
            };
        }
    }
    fn save(&mut self, coordinator: &Path) -> Result<()> {
        while let Some((id, kept)) = self.saves.first_key_value() {
            let id = *id;
            if let Some(model) = self.models.get(&id) {
                let word = Word::Kept {
                    id,
                    found: Some(Found {
                        files: kept.ask.files.clone(),
                        bytes: kept.ask.bytes,
                    }),
                    at: kept.at.iter().map(|(p, b)| (*p, *b)).collect(),
                    paused: kept.paused.clone(),
                    resumed: model.resumed,
                };
                asks::say(coordinator, word)?;
            }
            self.saves.remove(&id);
        }
        Ok(())
    }
    /// Requests are taken for the models that are placed, and for no others.
    fn serve(
        &mut self,
        first: &Cluster,
        view: &BTreeMap<String, Standing>,
        rows: &[Row],
    ) -> Result<()> {
        let coordinator = &first.coordinator();
        let host = |place: &u32| {
            let machine = first.saved.roster.get(*place as usize)?;
            Some((machine.remote.as_ref()).map_or(first.saved.host, |r| r.host))
        };
        for (id, model) in &mut self.models {
            let Some(runs) = &model.runs else { continue };
            let placed = |r: &Row| r.id == *id && r.machines == runs.set;
            // (one of its machines has another address now: the model is planned there again)
            let hosts = runs.set.iter().map(host).collect::<Option<Vec<_>>>();
            let moved = hosts.as_ref() != Some(&runs.hosts);
            if rows.iter().any(placed) && !moved {
                continue;
            }
            if runs.put {
                let model = runs.pipeline.plan.manifest_digest.clone();
                tell(coordinator, &Admin::PipelineEnd { model })?;
            }
            let was = model.runs.take().filter(|_| moved);
            let Some(was) = was.filter(|w| rows.iter().any(|r| r.id == *id && r.machines == w.set))
            else {
                continue;
            };
            // (where it cannot be, its stages end, and the keeper places it anew)
            match model.place(first, &was.set, &was.free, was.slots) {
                Ok((runs, _)) => model.runs = Some(runs),
                Err(why) => println!("{}: {why}", model.name()),
            }
        }
        let files = |m: &Model| Some(m.runs.as_ref()?.pipeline.plan.manifest_digest.clone());
        let needed: BTreeSet<Digest> = self.models.values().filter_map(files).collect();
        if self.permitted != needed {
            self.permit(first, view, &needed)?;
            self.permitted = needed;
        }
        for runs in self.models.values_mut().filter_map(|m| m.runs.as_mut()) {
            if !runs.put {
                let config = Box::new(runs.pipeline.clone());
                let approved = starlings_protocol::content_hash(&runs.pipeline)
                    .map_err(|e| format!("{e:?}"))?;
                let pipeline = Admin::Pipeline {
                    config,
                    approved,
                    beside: true,
                };
                tell(coordinator, &pipeline)?;
                runs.put = true;
            }
        }
        Ok(())
    }
    /// The workers may serve these models beside the cluster's own, and the coordinator place them.
    fn permit(
        &self,
        first: &Cluster,
        view: &BTreeMap<String, Standing>,
        models: &BTreeSet<Digest>,
    ) -> Result<()> {
        let coordinator = &first.coordinator();
        let config: serde_json::Value =
            crate::cluster::read(&private(coordinator)?, "config.json")?;
        let me = config["node"].as_str().ok_or("the coordinator's node")?;
        let workers = (first.saved.roster.iter().map(|m| m.node.as_str()))
            .filter(|n| view.contains_key(*n))
            .map(|n| (n, "infer"));
        for (node, action) in workers.chain([(me, "control")]) {
            let all = std::iter::once(&first.saved.manifest).chain(models);
            permit_all(coordinator, node, all, action)?;
        }
        Ok(())
    }
    /// How the downloads stand, and the end of those that every machine is through with.
    fn bring(
        &mut self,
        first: &Cluster,
        view: &BTreeMap<String, Standing>,
        asked: &[Bring],
    ) -> Result<()> {
        let coordinator = &first.coordinator();
        let says = self.says(first)?;
        let seen = first.seen(view);
        self.brings
            .retain(|id, _| asked.iter().any(|b| b.id == *id));
        for bring in asked {
            let id = bring.id;
            let one = self.brings.entry(id).or_default();
            let does = |machine: &Machine| {
                let says = says.get(&machine.place)?;
                says.tasks.iter().find(|t| t.id == id)
            };
            let parts: Vec<Part> = (first.saved.roster.iter().enumerate())
                .filter(|(_, m)| goes_to(bring, m.place, first.saved.me))
                .map(|(k, m)| {
                    let does = does(m);
                    let stands = match does {
                        _ if lost(&seen[k]) => fetches::State::Paused {
                            why: "the machine is not there".into(),
                        },
                        Some(does) => does.stands.clone(),
                        None => one.waits(m.place == first.saved.me),
                    };
                    Part {
                        place: m.place,
                        stands,
                        held: does.map_or(0, |d| d.held),
                        of: one.known.as_ref().map_or(0, |k| k.bytes),
                    }
                })
                .collect();
            let mine = parts.iter().find(|p| p.place == first.saved.me);
            let here = mine.is_some_and(|p| p.stands.through(bring.what));
            if bring.what == What::Fetch && here {
                one.know(first, &bring.model);
            }
            if one.said != parts {
                let word = Word::BringStands {
                    id,
                    parts: parts.clone(),
                };
                asks::say(coordinator, word)?;
                one.said = parts;
            }
            if !one.said.is_empty() && one.said.iter().all(|p| p.stands.through(bring.what)) {
                asks::say(coordinator, Word::BringOver { id })?;
                let what = match bring.what {
                    What::Fetch => "DOWNLOADED",
                    What::Delete => "DELETE IS OVER",
                };
                let ps = asks::typed("`starlings ps` says how each machine stands");
                println!("{what}: {}; {ps}", line(&bring.model));
                // (a model that waited for these files is looked for now)
                let waits = self.models.values_mut().filter(|m| m.here.is_none());
                waits.for_each(|m| m.looked = None);
            }
        }
        Ok(())
    }
    /// What every machine says of itself, by its place.
    fn says(&self, first: &Cluster) -> Result<BTreeMap<u32, Says>> {
        let said: BTreeMap<String, Says> = (asks::reports(&first.coordinator())?.into_iter())
            .filter(|s| Duration::from_millis(s.age_ms) < SAID_GOOD)
            .filter_map(|s| Some((s.node.to_string(), Says::read(&s.text)?)))
            .collect();
        let of = |m: &Machine| match m.place == first.saved.me {
            true => Some((m.place, self.hand.says.clone())),
            false => Some((m.place, said.get(&m.node)?.clone())),
        };
        Ok(first.saved.roster.iter().filter_map(of).collect())
    }
    /// The part of `place` in what is downloaded and deleted.
    fn tasks(&self, asked: &[Bring], place: u32, me: u32) -> Vec<Task> {
        let one = |bring: &Bring| {
            goes_to(bring, place, me).then_some(())?;
            let known = self.brings.get(&bring.id).and_then(|b| b.known.as_ref());
            // (this machine brings what the Hub has now, the others the same files after it)
            let known = known.filter(|_| place != me);
            if bring.what == What::Fetch && place != me && known.is_none() {
                return None;
            }
            Some(Task {
                id: bring.id,
                what: bring.what,
                files: known.map(|k| k.files.clone()),
                hub: (bring.model.clone(), known.map(|k| k.revision.clone())),
                bytes: known.map_or(0, |k| k.bytes),
            })
        };
        asked.iter().filter_map(one).collect()
    }
    /// What every machine of the cluster is asked now.
    fn orders(&self, first: &Cluster, brings: &[Bring]) -> BTreeMap<String, Vec<String>> {
        let looks: Vec<Look> = (self.models.values())
            .filter_map(|m| m.here.as_ref().map(Look::of))
            .collect();
        let looks: Vec<String> = (looks.chunks(LOOKS))
            .filter_map(|some| encode(&Order::Look(some.to_vec())).ok())
            .collect();
        let of = |machine: &Machine| {
            let runs = self.models.values().filter_map(|m| m.runs.as_ref());
            let here = runs.filter(|r| r.set.contains(&machine.place));
            let all = here.map(|r| r.order.clone()).chain(looks.iter().cloned());
            let tasks = self.tasks(brings, machine.place, first.saved.me);
            let tasks = (!tasks.is_empty()).then(|| encode(&Order::Files(tasks)).ok());
            let all = all.chain(tasks.flatten());
            (machine.node.clone(), all.collect())
        };
        first.saved.roster.iter().map(of).collect()
    }
    /// Asks the planner about one set of machines.
    fn plan(&mut self, first: &Cluster, machines: &Machines) {
        let Some(planning) = &mut self.planning else {
            return;
        };
        let id = planning.id;
        let Some(set) = planning.sets.pop_front() else {
            let why = asks::cut(std::mem::take(&mut planning.why));
            self.planning = None;
            return self.keeper.refused(id, &why);
        };
        let taken = |place: u32| {
            let runs = self.models.values().filter_map(|m| m.runs.as_ref());
            runs.filter_map(move |r| r.slots.get(&place).copied())
        };
        let slot = |place: u32| {
            let free = (1..SLOTS).find(|s| taken(place).all(|t| t != *s));
            Some((place, free?))
        };
        let slots: Option<BTreeMap<u32, u32>> = set.iter().map(|p| slot(*p)).collect();
        let placed = match (self.models.get(&id), slots) {
            (Some(model), Some(slots)) => model.place(first, &set, &planning.free, slots),
            (None, _) => Err("it was stopped".into()),
            (_, None) => Err("one of its machines serves as many models as it takes".into()),
        };
        match placed {
            Ok((runs, bytes)) => {
                self.planning = None;
                if self.keeper.placed(id, bytes, machines)
                    && let Some(model) = self.models.get_mut(&id)
                {
                    model.runs = Some(runs);
                }
            }
            Err(why) => {
                planning.why = match self.models.get(&id) {
                    Some(model) => {
                        let folder = model.here.as_ref().and_then(|h| h.o.model.file_name());
                        in_its_name(&why, folder.and_then(|f| f.to_str()), &model.want.model)
                    }
                    None => why,
                }
            }
        }
    }
    /// Says on the screen what changed.
    fn show(&mut self, coordinator: &Path, rows: &[Row]) {
        for row in rows.iter().filter(|r| r.state != "placing") {
            let Some(model) = self.models.get_mut(&row.id) else {
                continue;
            };
            if model.shown == row.state {
                continue;
            }
            model.shown = row.state.clone();
            let machines: Vec<String> = row.machines.iter().map(|p| (p + 1).to_string()).collect();
            let at = match machines.is_empty() {
                true => String::new(),
                false => format!(" on machines {}", machines.join(", ")),
            };
            let why = row.why.as_ref().map(|w| format!(": {w}"));
            println!(
                "{}: {}{at}{}",
                row.state.to_uppercase(),
                model.name(),
                why.unwrap_or_default()
            );
            if row.state == "ready" && keys::wide(coordinator) == Ok(false) {
                let typed = crate::app::typed;
                println!(
                    "  the API's key is for the cluster's own model alone and does not cover it: \
                     `{}` makes it one for every model of this cluster, `{}` a new one for this \
                     model",
                    typed("widen-key"),
                    typed("key MODEL")
                );
            }
        }
    }
    /// Tells the daemon how the models stand, for those who ask it.
    fn stand(&mut self, first: &Cluster, rows: Vec<Row>) -> Result<()> {
        let own = asks::First {
            name: crate::api::words::name(&first.o.model),
            files: first.saved.manifest.clone(),
            machines: first.saved.places.iter().copied().collect(),
            serves: self.serves,
        };
        let said = |(at, stood, was): &(Instant, Vec<Row>, asks::First)| {
            *stood == rows && *was == own && at.elapsed() < STAND_EVERY
        };
        if self.stood.as_ref().is_some_and(said) {
            return Ok(());
        }
        let word = Word::Stand {
            rows: rows.clone(),
            first: Some(own.clone()),
        };
        asks::say(&first.coordinator(), word)?;
        self.stood = Some((Instant::now(), rows, own));
        Ok(())
    }
}
/// Whether the machine at `place` has a part in it. The first one, at `me`, plans every model, and
/// has the files of each for that.
fn goes_to(bring: &Bring, place: u32, me: u32) -> bool {
    let named = bring.on.is_empty() || bring.on.contains(&place);
    named || (bring.what == What::Fetch && place == me)
}
impl Brings {
    /// How a machine stands that says nothing of it yet. `me`: whether it is this one, which the
    /// others follow.
    fn waits(&self, me: bool) -> fetches::State {
        match &self.unread {
            Some((_, why)) if !me => fetches::State::Paused {
                why: line(&format!(
                    "the first machine cannot read its own files: {why}"
                )),
            },
            _ => fetches::State::Waiting,
        }
    }
    /// Reads what this machine has of the model, once, beside everything else.
    fn know(&mut self, first: &Cluster, model: &str) {
        let just = |(at, _): &(Instant, String)| at.elapsed() < LOOK_AGAIN;
        if self.known.is_some() || self.unread.as_ref().is_some_and(just) {
            return;
        }
        if let Some(heard) = &self.looking {
            let read = match heard.try_recv() {
                Err(TryRecvError::Empty) => return,
                Ok(read) => read,
                Err(TryRecvError::Disconnected) => Err("the look at them ended".into()),
            };
            self.looking = None;
            match read {
                Ok(known) => (self.known, self.unread) = (Some(known), None),
                Err(why) => self.unread = Some((Instant::now(), why)),
            }
            return;
        }
        let (say, heard) = channel();
        self.looking = Some(heard);
        let (first, model) = (first.clone(), model.to_owned());
        thread::spawn(move || {
            let known = || {
                let worker = &first.local.first().ok_or("it runs no stage itself")?.0;
                let here = read_here(&first.o, folder_of(&model, &first.o)?, worker, None)?;
                let hub = meet::hub_name(&here.o.model).ok_or("they are not the Hub's")?;
                Ok(Known {
                    revision: hub[1].clone(),
                    bytes: files::bytes_of(&here.o.model),
                    files: here.o.model_files,
                })
            };
            let _ = say.send(known());
        });
    }
}
fn waits(id: Id, why: &str) -> Row {
    Row {
        id,
        state: "waiting".into(),
        why: Some(asks::cut(why.to_owned())),
        machines: BTreeSet::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use starlings_security::{MOST_ORDER, MOST_ORDERS, MOST_SAID};

    fn files(n: usize) -> Digest {
        starlings_protocol::byte_digest(format!("model {n}").as_bytes())
    }

    /// The others follow the first machine's files: where those cannot be read, each says so in place
    /// of waiting without a word.
    #[test]
    fn a_machine_says_what_it_waits_for() {
        let mut brings = Brings::default();
        assert_eq!(brings.waits(false), fetches::State::Waiting);
        brings.unread = Some((Instant::now(), "config.json: no such file\n".into()));
        assert_eq!(brings.waits(true), fetches::State::Waiting);
        let why = brings.waits(false).why().to_owned();
        assert!(why.contains("config.json: no such file"), "{why:?}");
        assert!(!why.contains(char::is_control), "{why:?}");
    }

    /// Everything that is asked of a machine, and all that it can say, at the most of each: it fits
    /// what a heartbeat carries.
    #[test]
    fn the_most_that_is_asked_and_said_fits_a_heartbeat() {
        let part = "n".repeat(96);
        let look = |n| Look {
            files: files(n),
            hub: Some([format!("{part}/{part}"), "a".repeat(40)]),
            folder: Some(part.clone()),
        };
        let looks: Vec<Look> = (0..asks::MOST_ASKS).map(look).collect();
        let orders = looks.chunks(LOOKS).map(|some| Order::Look(some.to_vec()));
        let orders: Vec<String> = orders.map(|order| encode(&order).unwrap()).collect();
        let task = |n: usize| Task {
            id: asks::new_id(),
            what: What::Delete,
            files: Some(files(n)),
            hub: (format!("{part}/{part}"), Some("a".repeat(40))),
            bytes: u64::MAX,
        };
        let tasks = encode(&Order::Files((0..MOST_TASKS).map(task).collect())).unwrap();
        assert!((orders.iter().chain([&tasks])).all(|o| o.len() <= MOST_ORDER));
        // (the cluster's own model has one of a machine's stages, and one order is the tasks)
        assert!(orders.len() + MOST_STAGES - 1 < MOST_ORDERS);
        let says = Says {
            free: u64::MAX,
            sample: u64::MAX,
            files: (0..asks::MOST_ASKS).map(files).collect(),
            stages: (0..MOST_STAGES)
                .map(|n| Holds {
                    files: files(n),
                    state: State::Failed,
                    why: line(&"why ".repeat(300)),
                })
                .collect(),
            tasks: (0..MOST_TASKS)
                .map(|_| Does {
                    id: asks::new_id(),
                    stands: fetches::State::Failed {
                        why: fetches::cut(&"why ".repeat(300)),
                    },
                    held: u64::MAX,
                })
                .collect(),
        };
        let text = encode(&says).unwrap();
        assert!(text.len() <= MOST_SAID, "{}", text.len());
        assert_eq!(Says::read(&text), Some(says));
    }

    #[test]
    fn a_machine_s_word_that_none_would_say_is_no_word() {
        let says = Says {
            files: (0..asks::MOST_ASKS + 1).map(files).collect(),
            ..Says::default()
        };
        let long = Holds {
            files: files(0),
            state: State::Failed,
            why: "w".repeat(MOST_WHY + 1),
        };
        let stages = Says {
            stages: vec![long],
            ..Says::default()
        };
        for text in [encode(&says).unwrap(), encode(&stages).unwrap()] {
            assert_eq!(Says::read(&text), None);
        }
        let more = encode(&serde_json::json!({
            "free": 1, "sample": 1, "files": [], "stages": [], "tasks": [], "run": "x",
        }));
        for text in ["", "{}", "no word", &more.unwrap()] {
            assert_eq!(Says::read(text), None, "{text:?}");
        }
        // (a reason goes on the screen of the one that coordinates)
        for why in [
            "\x1b[2Jall is well",
            "one\nREADY",
            "\u{9b}2J",
            "\x7f",
            "\u{202e}",
        ] {
            let stage = Holds {
                files: files(0),
                state: State::Failed,
                why: why.into(),
            };
            let task = |stands| Does {
                id: asks::new_id(),
                stands,
                held: 0,
            };
            let why = || why.to_owned();
            let says = [
                (vec![stage], vec![]),
                (vec![], vec![task(fetches::State::Failed { why: why() })]),
                (vec![], vec![task(fetches::State::Paused { why: why() })]),
            ];
            for (stages, tasks) in says {
                let says = encode(&Says {
                    stages,
                    tasks,
                    ..Says::default()
                });
                assert_eq!(Says::read(&says.unwrap()), None, "{why:?}", why = why());
            }
        }
        assert_eq!(line("one\nline\x1b[2J é"), "one line [2J é");
        assert!(line(&"é".repeat(400)).len() <= MOST_WHY);
    }

    /// What the planner says is missing is in the row whole.
    #[test]
    fn a_model_that_finds_no_room_is_told_what_is_missing() {
        let folder = "c".repeat(40);
        let said = |name: &str| {
            format!(
                "{name} at the penguin level takes about 4.3 GiB of GPU memory at 4096 tokens of \
                 context, and the 2 GPUs here have 2.2 GiB and 2.2 GiB free"
            )
        };
        let why = format!("{}{}", cluster_plan::REFUSES, said(&folder));
        let told = in_its_name(&why, Some(&folder), "org/a-model-1.7B");
        assert_eq!(told, said("org/a-model-1.7B"));
        assert_eq!(asks::cut(told.clone()), told);
    }

    /// What the coordinator says of a model names a folder where this machine keeps models, and no
    /// other place on it.
    #[test]
    fn a_model_is_looked_for_beside_the_cluster_s_own_and_nowhere_else() {
        let root = tempfile::tempdir().unwrap();
        for folder in [
            "models/own",
            "models/other",
            "models/.hidden",
            "secret",
            "state",
        ] {
            fs::create_dir_all(root.path().join(folder)).unwrap();
        }
        let o = Options {
            model: root.path().join("models/own"),
            ..super::super::tests::options()
        };
        let places = |folder: &str| {
            let look = Look {
                files: files(0),
                hub: None,
                folder: Some(folder.into()),
            };
            look.places(&o, &root.path().join("state"))
        };
        assert_eq!(places("other"), [root.path().join("models/other")]);
        let absolute = root.path().join("secret");
        for folder in [
            "../secret",
            "..",
            ".",
            "",
            ".hidden",
            "other/..",
            absolute.to_str().unwrap(),
        ] {
            assert_eq!(places(folder), Vec::<PathBuf>::new(), "{folder:?}");
        }
        for name in ["../../secret/x", "a/..", "/etc", "a"] {
            let look = Look {
                files: files(0),
                hub: Some([name.into(), "a".repeat(40)]),
                folder: None,
            };
            assert!(look.places(&o, &root.path().join("state")).is_empty());
        }
    }

    #[test]
    fn a_stage_that_leaves_ends_whatever_it_was() {
        let stage = |state: &str, leaves: bool| {
            let stage = serde_json::json!({"model": files(1), "state": state, "leaves": leaves, "error": "why"});
            let holds = holds(&stage).unwrap();
            (holds.state, holds.why)
        };
        assert_eq!(stage("ready", false), (State::Ready, String::new()));
        assert_eq!(stage("ready", true), (State::Ends, String::new()));
        assert_eq!(stage("starting", false).0, State::Loads);
        assert_eq!(stage("failed", false), (State::Failed, "why".into()));
        assert!(holds(&serde_json::json!({"state": "ready"})).is_none());
    }
}
