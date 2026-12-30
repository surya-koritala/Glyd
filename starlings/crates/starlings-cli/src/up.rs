//! GLY-362: one command per machine.
//!
//! `starlings up` runs a coordinator, a client and the model's first stage here, and the other
//! stages here too (`--machines 1`, the default: two stages on this machine's GPUs) or one on
//! each of 2 to 8 machines (`--machines N`), each of which runs `starlings join`. Every step but
//! the first, which makes the cluster with this machine's own nodes in it (`found`), is this
//! binary's own command, as an operator would run it. Two codes cross between the machines
//! by hand: a join code to each other machine (this cluster's one-time invitation for it, its
//! place, the model's context) and an approval code back from each (its node, fingerprint,
//! address, engine, model, GPU and free memory, and its engine's boundary). The plan (every
//! machine's GPU and node) then goes to all of them over the cluster's own channel, with the
//! answers to their heartbeats (#582). It is the engine's own (`cluster_plan`):
//! every machine asks its approved engine `fit --machine` of the same machines, so each serves
//! the layers the planner gives its GPU. Neither machine runs a model before its operator
//! confirms.
use crate::{
    cluster_plan::{self, Member},
    console, nearby,
    routes::{PipelineRoute, PipelineStage, StageRoute},
};
use base64::Engine as _;
use starlings_adapters::partial::glyd;
use starlings_protocol::{Digest, Version};
use starlings_security::{Invitation, OwnNode, Presence, PresenceState, PrivateDir, Role, Why};
use std::{
    collections::{BTreeMap, VecDeque},
    ffi::OsString,
    fs,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

mod beside;
mod files;
mod keys;
pub(crate) use keys::command as key_command;
pub(crate) mod leave;
mod meet;
pub(crate) use meet::joining;
/// Whether `name` is a model's name on the Hub.
pub(crate) fn hub_name_ok(name: &str) -> bool {
    meet::hub_ok(&[name.to_owned(), "0".repeat(40)])
}

type Result<T> = std::result::Result<T, String>;

const USAGE: &str = "usage: starlings up --model DIR|HUB_NAME[:LEVEL] [--engine FILE] [--gpu-lib FILE] \
                     [--machines 1-8] [--host IP] [--ctx N] [--sessions 1-16] [--drafts N] \
                     [--standby 2-8[,2-8...]|any] \
                     [--cluster NAME] [--no-announce] [--responses-store N] [--verify-files] [--yes]\n\
                     \x20      starlings join [--model DIR|HUB_NAME[:LEVEL] | --from-first] [--cluster NAME] \
                     [--at IP[:PORT]] [--engine FILE] [--gpu-lib FILE] [--host IP] [--responses-store N] \
                     [--verify-files] [--yes]\n\
                     LEVEL: penguin, kestrel, linnet or wren (none: the best the machines hold together)";
/// `--sessions` of none, or of more than a stage takes together.
const SESSIONS: &str = "glyd cluster holds 1 to 16 sessions at once (--sessions; none named: as \
                        many as fit, up to 8)";
// ponytail: fixed ports; flags when two of these run on one machine.
const BASE: u16 = 9741;
/// The ports `up` and `join` use: the registry, then the chat API, the web UI and each stage's
/// three, at fixed offsets from a base (9741). A test build moves the base with
/// STARLINGS_TEST_PORT_BASE, so tests that run side by side on one machine do not meet.
fn base() -> u16 {
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if let Some(base) = std::env::var("STARLINGS_TEST_PORT_BASE")
        .ok()
        .and_then(|b| b.parse::<u16>().ok())
        .filter(|b| (1024..=65000).contains(b))
    {
        return base;
    }
    BASE
}
fn registry_port() -> u16 {
    base()
}
/// The port of the chat API on this machine's own loopback, the web UI's after it.
fn front_port() -> u16 {
    own_front_port().unwrap_or(base() + 9)
}
/// A test's machines share one loopback: each that answers the API there needs a port of its own.
fn own_front_port() -> Option<u16> {
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if let Some(port) = std::env::var("STARLINGS_TEST_FRONT_PORT")
        .ok()
        .and_then(|p| p.parse::<u16>().ok())
    {
        return Some(port);
    }
    None
}
pub(crate) fn chat_address() -> String {
    format!("127.0.0.1:{}", front_port())
}
/// Where the coordinator itself listens on its own machine: beside the API where this program
/// answers that whole (`api::front`), and at it where not.
fn coordinator_address() -> String {
    if crate::api::front::whole_api() {
        format!("127.0.0.1:{}", front_port() - 1)
    } else {
        chat_address()
    }
}
fn ui_address() -> String {
    format!("127.0.0.1:{}", front_port() + 1)
}
fn stage_port(stage: usize) -> u16 {
    base() + 19 + 10 * stage as u16
}
/// The models of one machine, by the slot each has of its ports (#200): the one its cluster was
/// started with has the first, whether the machine serves it now or not.
const SLOTS: u32 = starlings_security::MOST_STAGES as u32;
/// The port of a stage by its machine's place and its slot there: the others' are after those of
/// the machine's coordinator.
fn slot_port(place: usize, slot: u32) -> u16 {
    match slot {
        0 => stage_port(place),
        _ => stage_port(place) + 6 + slot as u16,
    }
}
/// The first of a machine's data ports, one a session in a row from there, by its place: beside
/// its stage's port in a setup of one or two sessions, in a block of their own in one of more.
/// `most`: the sessions of the setup's first plan (`Options::most`), so that a later plan of fewer
/// needs no other port let through (#200). A model of a later slot has a block of its own.
fn data_port((place, slot): (usize, u32), most: u32) -> u16 {
    let block = cluster_plan::MAX_MEMBERS * slot as usize + place;
    match (slot, most) {
        (0, 0..=2) => stage_port(place) + 1,
        _ => base() + 100 + (crate::pipeline::MAX_SESSIONS * block) as u16,
    }
}
/// The port of a machine's coordinator, by its place (#582): the first machine's is the cluster's,
/// a standby's is beside its stage's.
fn coordinator_port(place: usize) -> u16 {
    match place {
        0 => registry_port(),
        _ => stage_port(place) + 5,
    }
}
/// Where a coordinator at `address` takes the requests that the cluster's other machines pass
/// (#582).
fn members_at(address: SocketAddr) -> SocketAddr {
    SocketAddr::from((address.ip(), address.port() + 1))
}
/// The cluster's API on a machine that does not coordinate (#582), at the address it has on the
/// one that does: each request is passed there. It ends as it is dropped, and the requests it
/// took go on to their answers' ends.
struct Door {
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}
impl Door {
    /// `worker`: the state directory with this machine's identity; `coordinators`: where the
    /// cluster's coordinator can be.
    fn open(worker: &Path, coordinators: &[SocketAddr]) -> Result<Self> {
        let state = PrivateDir::open(worker).map_err(|e| format!("{}: {e:?}", worker.display()))?;
        let listener = starlings_security::ClientListener::bind(
            chat_address().parse().map_err(|_| "chat address")?,
            starlings_security::ListenerBudget::with_share(crate::pipeline::CALLERS),
        )
        .map_err(|e| format!("{}: {e:?}", chat_address()))?;
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        // (the one that took the last request is asked first)
        let places: Vec<SocketAddr> = coordinators.iter().copied().map(members_at).collect();
        let shared = Arc::new((state, std::sync::Mutex::new(places)));
        let serve = move || {
            while !stopped.load(Ordering::Relaxed) {
                let Ok(Some(asked)) = listener.try_accept() else {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                };
                let shared = shared.clone();
                let pass = move || {
                    let (state, places) = &*shared;
                    let order = places.lock().map(|p| p.clone()).unwrap_or_default();
                    if let Ok(took) = asked.pass(state, &order)
                        && let Ok(mut places) = places.lock()
                    {
                        places.sort_by_key(|p| *p != took);
                    }
                };
                // (none to be had: the client's connection closes. No one waits for it: as this
                // machine takes over, its door closes, and the answers in flight here wait for
                // the coordinator that it is then)
                let _ = thread::Builder::new().spawn(pass);
            }
        };
        let thread = thread::Builder::new()
            .name("cluster-api".into())
            .spawn(serve)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }
}
impl Drop for Door {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
/// The plan stage's budgets beside what the engine plans of a stage's GPU (`cluster_plan::Plan`'s
/// bytes, every session's keys and values in it): a state budget and a safety reserve, held once
/// for the stage with those bytes (`held`), and a scratch budget, the inputs one request holds at
/// once, which is all a request reserves of its own (#1308).
const STATE_BUDGET: u64 = 256 << 20;
const SCRATCH_BUDGET: u64 = 64 << 20;
const SAFETY_RESERVE: u64 = 512 << 20;
/// What a stage the engine plans `bytes` of holds once, for every session (#1308).
fn held(bytes: u64) -> u64 {
    bytes.saturating_add(STATE_BUDGET + SAFETY_RESERVE)
}
/// And with the inputs of each of its `sessions`, which it holds beside.
pub(crate) fn stage_total(bytes: u64, sessions: u32) -> u64 {
    held(bytes).saturating_add(u64::from(sessions).saturating_mul(SCRATCH_BUDGET))
}

#[derive(Clone)]
struct Options {
    model: PathBuf,
    /// `--from-first`: this machine takes the model's files from the first one (#450); `model` is
    /// empty until it has them.
    from_first: bool,
    engine: PathBuf,
    gpu_lib: Option<PathBuf>,
    machines: u32,
    host: Option<IpAddr>,
    /// `--cluster`: the name `up` is announced under, or the one `join` looks for.
    cluster: Option<String>,
    /// `join --at`: where the first machine hears those that ask, not looked for.
    at: Option<SocketAddr>,
    /// Not with `up --no-announce`.
    announce: bool,
    /// `--standby`: the places of the machines of which one goes on as the coordinator where the
    /// first is lost (#582).
    standbys: Vec<u32>,
    context: u32,
    /// The sessions every stage holds at once: the plan's, 0 until there is one where
    /// `--sessions` named none (then as many as fit, #200).
    sessions: u32,
    /// The sessions of the setup's first plan: the most a later one holds, and what the data
    /// ports go by (`data_port`).
    most: u32,
    /// `--sessions` named them: a plan of the machines `up` started with holds that many.
    named: bool,
    drafts: u32,
    /// `--responses-store`: the replies this machine keeps for the Responses API's
    /// `previous_response_id`; none unless asked for.
    responses: u32,
    yes: bool,
    model_files: Digest,
    /// The files `model_files` is the digest of (#1297: a mismatch names the files that differ).
    assets: crate::model_files::Assets,
    /// Their stamps when read (#1316): a stage's daemon reads again only a file whose stamp
    /// differs, and so does the next `up` or `join` of this state directory.
    seal: crate::model_files::Seal,
    /// `--verify-files`: every model file hashed in full at every check, none kept by its stamp.
    verify_files: bool,
    /// The level `--model NAME:LEVEL` names; None: the engine's planner chooses.
    level: Option<String>,
    /// What this model's files are (`model_files::kind`), to name them beside another machine's.
    files: String,
    /// The form every stage loads the weights in: the plan's (before the plan, the engine's own
    /// choice, for `describe` alone).
    form: cluster_plan::Form,
    /// Its slot on this machine (`slot_port`).
    slot: u32,
}
impl Options {
    /// The options of `args`; a model file whose stamp is the one in the seal of `state` (the
    /// state directory of an earlier `up` or `join`) is not read again (#1316).
    fn parse_in(args: &[OsString], state: Option<&Path>) -> Result<Self> {
        Self::parse_for(args, state, false)
    }
    /// The options of `up`, or of a machine that `joins`: it may name no model, which the first
    /// machine then names (`model` is empty until it has).
    fn parse_for(args: &[OsString], state: Option<&Path>, joins: bool) -> Result<Self> {
        let mut options = Self {
            model: PathBuf::new(),
            from_first: false,
            engine: PathBuf::new(),
            gpu_lib: None,
            machines: 1,
            host: None,
            cluster: None,
            at: None,
            announce: true,
            standbys: Vec::new(),
            context: 4096,
            sessions: 0,
            most: 0,
            named: false,
            drafts: 7,
            responses: 0,
            yes: false,
            model_files: starlings_protocol::byte_digest(b"not resolved"),
            assets: Default::default(),
            seal: Default::default(),
            verify_files: false,
            level: None,
            files: String::new(),
            form: cluster_plan::Form::default(),
            slot: 0,
        };
        let mut standby = None;
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            if flag == "--yes" {
                options.yes = true;
                continue;
            }
            if flag == "--verify-files" {
                options.verify_files = true;
                continue;
            }
            if flag == "--from-first" {
                options.from_first = true;
                continue;
            }
            if flag == "--no-announce" && !joins {
                options.announce = false;
                continue;
            }
            let value = args.next().ok_or(USAGE)?;
            let number = || value.to_str().and_then(|v| v.parse().ok()).ok_or(USAGE);
            let path = || fs::canonicalize(value).map_err(|e| format!("{}: {e}", value.display()));
            match flag.to_str().ok_or(USAGE)? {
                // A directory, or a Hub name the engine fetches (below).
                "--model" => {
                    let text = value.to_str().ok_or(USAGE)?;
                    let (name, level) = cluster_plan::level_tag(text)?;
                    options.model = PathBuf::from(name);
                    options.level = level.map(str::to_owned);
                }
                "--engine" => options.engine = path()?,
                "--gpu-lib" => options.gpu_lib = Some(path()?),
                "--machines" => options.machines = number()?,
                "--host" => {
                    options.host = Some(value.to_str().and_then(|v| v.parse().ok()).ok_or(USAGE)?)
                }
                "--cluster" => {
                    let name = value.to_str().ok_or(USAGE)?;
                    if !starlings_security::pairing::name_ok(name) {
                        return Err(
                            "--cluster NAME is 1 to 63 letters, digits, '.', '-' and '_'".into(),
                        );
                    }
                    options.cluster = Some(name.into());
                }
                "--at" if joins => {
                    let text = value.to_str().ok_or(USAGE)?;
                    let at = text
                        .parse()
                        .or_else(|_| {
                            text.parse()
                                .map(|ip| SocketAddr::new(ip, meet::door_port()))
                        })
                        .map_err(|_| USAGE)?;
                    options.at = Some(at);
                }
                "--standby" => standby = Some(value.to_str().ok_or(USAGE)?.to_owned()),
                "--ctx" => options.context = number()?,
                "--sessions" => {
                    (options.sessions, options.named) = (number()?, true);
                    if options.sessions == 0 {
                        return Err(SESSIONS.into());
                    }
                }
                "--drafts" => options.drafts = number()?,
                "--responses-store" => options.responses = number()?,
                _ => return Err(USAGE.into()),
            }
        }
        let named = !options.model.as_os_str().is_empty();
        if (named && options.from_first)
            || (!named && !options.from_first && !joins)
            || !(1..=cluster_plan::MAX_MEMBERS as u32).contains(&options.machines)
        {
            return Err(USAGE.into());
        }
        // (#582: it goes on once most of the machines say that they lost the first: of two, one
        // alone is not most, and could not tell a lost machine from a lost network)
        if let Some(words) = standby {
            options.standbys = standbys(&words, options.machines)?;
        }
        // (a pipeline of more than two stages drafts nothing: a middle stage predicts its steps
        // from the plan alone)
        if options.machines > 2 {
            options.drafts = 0;
        }
        options.validate_workload()?;
        // The engine defaults to this program where it is the engine (`glyd`), else to the one installed beside it; a GPU library likewise.
        let beside = |name: &str| {
            std::env::current_exe()
                .ok()
                .and_then(|e| e.parent().map(|d| d.join(name)))
                .filter(|p| p.exists())
        };
        if options.engine.as_os_str().is_empty() {
            options.engine = crate::app::default_engine()
                .ok_or("no --engine, and no glyd-engine beside this program")?
                .canonicalize()
                .map_err(|e| e.to_string())?;
        }
        if options.gpu_lib.is_none() {
            options.gpu_lib = beside("libglyd_gpu_cuda13.so");
        }
        if !named {
            // (a machine that took them before, its cluster saved here)
            let saved = |name: &str| {
                let state = state?;
                let manifest = read_json(&state.join(name))["manifest"]
                    .as_str()?
                    .to_owned();
                crate::model_take::taken(state, &manifest.try_into().ok()?)
            };
            // (one that joined with files of its own: where they are is noted beside its stage)
            let own = || {
                let state = state.filter(|s| s.join("join.json").exists())?;
                read_json(&state.join("model.json"))["model"]
                    .as_str()
                    .map(PathBuf::from)
            };
            match saved("up.json").or_else(|| saved("join.json")).or_else(own) {
                Some(model) => options.model = model,
                None => return Ok(options),
            }
        }
        // (before a download: a machine with files here already is asked about in `coordinate`)
        if let Some(state) = state
            && !joins
            && options.machines > 1
            && !state.join("up.json").exists()
            && hub_repo(&options.model).is_some_and(|(_, repo)| !repo.join("refs/main").exists())
            && let Some(gpu) = nvidia_gpus().ok().and_then(|g| g.into_iter().next())
            && options.fits_one(&gpu, state)
        {
            return Err(cluster_plan::fits_one(&gpu.gpu));
        }
        options.read_model(state)?;
        Ok(options)
    }
    /// Whether the engine puts the model whole on a GPU like `member`'s: no cluster is made for it.
    fn fits_one(&self, member: &Member, state: &Path) -> bool {
        let dir = state.join("plan");
        if state_root(state).is_err()
            || PrivateDir::ensure(&dir).is_err()
            || member.validate().is_err()
        {
            return false;
        }
        cluster_plan::holds_whole(
            &self.engine,
            &engine_environment(self),
            &self.model,
            self.level.as_deref(),
            member,
            self.machines,
            self.context,
            self.wanted(),
            &dir,
        )
    }
    /// Finds the model and what its files are, with the seal in `state` of those read before.
    fn read_model(&mut self, state: Option<&Path>) -> Result<()> {
        let options = self;
        options.model = model_dir(&options.model, &options.engine, options.yes)?;
        let known = state
            .filter(|_| !options.verify_files)
            .and_then(|s| crate::model_files::read_seal(s, &options.model, None).0);
        // (#1316: no machine knows its layers yet; a weight file the Hub's cache names by its
        // SHA-256 counts by that name here, and is read by the stage whose layers are in it)
        let read = match options.verify_files {
            true => crate::model_files::Read::All,
            false => crate::model_files::Read::Small,
        };
        let found = crate::model_files::sealed_reading(&options.model, known.as_ref(), read)?;
        // (#1316: once, where the files' own modes make every later check read them again)
        if !options.verify_files
            && let Some(note) = found.writable_note(&options.model)
        {
            println!("{note}");
        }
        (options.assets, options.seal) = (found.assets, found.seal);
        options.model_files = crate::model_files::identity(&options.assets)?;
        options.files = crate::model_files::kind(&options.model);
        Ok(())
    }
    fn validate_workload(&self) -> Result<()> {
        // (#1297: a join code's count is refused as it is read, not at the plan)
        if !(1..=cluster_plan::MAX_MEMBERS as u32).contains(&self.machines) {
            return Err(format!(
                "a cluster of {} machines: glyd cluster runs 2 to {}",
                self.machines,
                cluster_plan::MAX_MEMBERS
            ));
        }
        if self.sessions as usize > crate::pipeline::MAX_SESSIONS {
            return Err(SESSIONS.into());
        }
        if self.context < self.form.chunk() + self.max_output()
            || self.drafts >= starlings_protocol::MAX_DECODE_ROWS.min(self.form.chunk())
        {
            return Err("invalid context or drafts for this pipeline".into());
        }
        Ok(())
    }
    /// The sessions a plan is asked for (#200).
    fn wanted(&self) -> cluster_plan::Sessions {
        match (self.sessions, self.most) {
            (0, _) => cluster_plan::Sessions::UpTo(cluster_plan::DEFAULT_SESSIONS),
            (_, 0) => cluster_plan::Sessions::Exactly(self.sessions),
            (_, most) if self.named => cluster_plan::Sessions::Exactly(most),
            (_, most) => cluster_plan::Sessions::UpTo(most),
        }
    }
    /// Takes what a plan holds: its form and its sessions, the setup's most where it is the first.
    fn take(&mut self, plan: &cluster_plan::Plan) {
        (self.form, self.sessions) = (plan.form.clone(), plan.sessions);
        self.most = self.most.max(plan.sessions);
    }
    /// The tokens a step guesses past its own: `--drafts` at linnet, the level whose verify pass
    /// the engine has checked bit for bit (its stages refuse to verify at another), else none.
    fn drafts(&self) -> u32 {
        if self.form.level == "linnet" {
            self.drafts
        } else {
            0
        }
    }
    fn max_output(&self) -> u32 {
        1024.min(self.context / 4)
    }
}

/// `model` as a name on the Hub (`glyd/Qwen3.8-27B-linnet`), where it is one.
fn hub_id(model: &Path) -> Option<String> {
    let name = model.to_string_lossy();
    let parts: Vec<_> = name.split('/').collect();
    let named = !model.is_absolute()
        && parts.len() == 2
        && parts.iter().all(|p| !p.is_empty() && !p.starts_with('.'));
    named.then(|| name.into_owned())
}
/// `hub_id`, and the folder of that model in the Hub's cache.
fn hub_repo(model: &Path) -> Option<(String, PathBuf)> {
    let name = hub_id(model)?;
    let repo = format!("models--{}", name.replace('/', "--"));
    Some((name, crate::surroundings::hub_cache()?.join(repo)))
}
/// A model directory (absolute, or starting with `./` or `../`), or a Hub name
/// (`glyd/Qwen3.8-27B-linnet`) that the engine fetches into the Hugging Face cache once the operator
/// agrees. A directory in the current directory never stands in for a Hub name (GLY-366).
fn model_dir(model: &Path, engine: &Path, yes: bool) -> Result<PathBuf> {
    if hub_id(model).is_none() {
        return model
            .canonicalize()
            .map_err(|e| format!("{}: {e}", model.display()));
    }
    let (name, repo) = hub_repo(model).ok_or("no Hugging Face cache directory")?;
    if !repo.join("refs/main").exists() {
        let digest = program_sum(engine)?;
        confirm(
            &format!(
                "Download {name} with {} (sha256 {}...)?",
                engine.display(),
                &digest.as_str()[..12]
            ),
            yes,
        )?;
        let fetched = Command::new(engine)
            .args(["fetch", &name])
            .status()
            .map_err(|e| format!("{}: {e}", engine.display()))?;
        if !fetched.success() {
            return Err(format!("could not fetch {name}"));
        }
    }
    let revision = fs::read_to_string(repo.join("refs/main"))
        .map_err(|e| format!("{}: {e}", repo.display()))?;
    let revision = revision.trim();
    if revision.len() != 40 || !revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid cached model revision".into());
    }
    repo.join("snapshots")
        .join(revision)
        .canonicalize()
        .map_err(|e| e.to_string())
}

/// From the first machine to another: its one-time invitation, its place (`index`, the stage it
/// serves, of `machines`) and the workload.
#[derive(serde::Serialize, serde::Deserialize)]
struct JoinCode {
    invitation: serde_json::Value,
    #[serde(default)]
    index: u32,
    #[serde(default)]
    machines: u32,
    context: u32,
    sessions: u32,
    drafts: u32,
    manifest: Digest,
    /// The Glyd release of the first machine's engine (`engine_release`); none from a release
    /// before this check.
    #[serde(default)]
    release: String,
    /// What the first machine's model files are (`model_files::kind`), named where another
    /// machine's differ.
    #[serde(default)]
    files: String,
    /// Its model files, a tag of each (`model_files::listing`), so another machine names the
    /// files that differ.
    #[serde(default)]
    listing: String,
    /// The model's name and revision on the Hub, where the first machine has it from there
    /// (`meet::hub_name`): another machine finds a copy of its own by it.
    #[serde(default)]
    hub: Option<[String; 2]>,
}
/// From another machine back: what the first approves and plans with. Its numbers are its own
/// word: bounded (`Member::validate`) before they are planned with.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct ApprovalCode {
    node: String,
    fingerprint: String,
    host: IpAddr,
    engine: Digest,
    manifest: Digest,
    // (absent from a code of a release before them: its release is refused first, by name)
    #[serde(default)]
    index: u32,
    #[serde(default)]
    member: Member,
    /// Its engine's boundary between stages (`boundary_of`), compared with this machine's.
    #[serde(default)]
    boundary: serde_json::Value,
    /// The Glyd release of the second machine's engine; none from a release before this check.
    #[serde(default)]
    release: String,
    /// What its model files are (`model_files::kind`).
    #[serde(default)]
    files: String,
    /// Its model files, a tag of each (`model_files::listing`).
    #[serde(default)]
    listing: String,
    /// It has none of them, and takes them from the first machine once it is approved (#450): its
    /// boundary is compared with the plan's by itself, once it can be described.
    #[serde(default)]
    takes: bool,
}
/// From the first machine to all the others, once every one is approved, with the answers to
/// their heartbeats (`starlings_security::Notice`, #582): every machine's node, address and GPU in
/// stage order, and the boundary the first machine's engine describes. Each machine asks its own
/// engine for the plan of these machines and serves its place's layers.
#[derive(serde::Serialize, serde::Deserialize)]
struct PlanCode {
    nodes: Vec<String>,
    hosts: Vec<IpAddr>,
    members: Vec<Member>,
    boundary: serde_json::Value,
    /// The level and form the first machine's plan loads; each machine plans at this level and
    /// refuses another.
    #[serde(default)]
    form: cluster_plan::Form,
    /// #1297: each stage's layers in the first machine's plan; each machine compares its own
    /// engine's plan with them before it serves.
    #[serde(default)]
    ranges: Vec<[u32; 2]>,
    /// #200: each stage's machine, by its place among those `up` started with (its ports follow
    /// it): a plan without a lost machine leaves its place out. Empty: every machine, in order.
    #[serde(default)]
    places: Vec<u32>,
    /// #582: where the cluster's coordinator can be, the first machine's address and its
    /// standby's; empty where it has no standby.
    #[serde(default)]
    coordinators: Vec<SocketAddr>,
    /// The sessions every stage holds (`Options::sessions`), and those the data ports go by
    /// (`Options::most`); 0 in a plan kept from before them, whose machines were told as they
    /// joined.
    #[serde(default)]
    sessions: u32,
    #[serde(default)]
    most: u32,
    /// #200: the slot of this model on each stage's machine; empty: the first on every one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    slots: Vec<u32>,
    /// The model's name to a client, the same on every machine wherever its files are there
    /// (`api::words::told`).
    #[serde(default)]
    name: String,
}
impl PlanCode {
    fn slots(&self) -> Vec<u32> {
        match self.slots.is_empty() {
            true => vec![0; self.nodes.len()],
            false => self.slots.clone(),
        }
    }
    fn places(&self) -> Vec<u32> {
        if self.places.is_empty() {
            (0..self.nodes.len() as u32).collect()
        } else {
            self.places.clone()
        }
    }
}
/// Places as a plan of `machines` gives them: two or more, in order.
fn valid_places(places: &[u32], machines: usize) -> bool {
    places.len() >= 2
        && places.windows(2).all(|w| w[0] < w[1])
        && places.last().is_some_and(|&p| (p as usize) < machines)
}
/// The digest of a cluster's plan: its level and form, every stage's layers, every machine's
/// address in stage order (#1316: a changed one in the plan gives another check, not a false
/// READY or a false "cannot reach") and the model files. Every stage reports it back in its
/// samples (`routes::PLAN_PROFILE`) and the first machine refuses to serve where one differs from
/// its own (#1297).
fn plan_check(
    form: &cluster_plan::Form,
    ranges: &[[u32; 2]],
    hosts: &[IpAddr],
    files: &Digest,
) -> Result<Digest> {
    starlings_protocol::content_hash(&serde_json::json!({
        "form": form, "ranges": ranges, "hosts": hosts, "files": files,
    }))
    .map_err(|e| format!("{e:?}"))
}
/// A plan's digest as operators read it: 16 hex digits in groups of four.
fn short(digest: &Digest) -> String {
    let h = &digest.as_str()[..16];
    format!("{}-{}-{}-{}", &h[..4], &h[4..8], &h[8..12], &h[12..])
}
/// What stage `k`'s sample says it serves (`routes::PLAN_PROFILE`, `SERVES_PROFILE`), against the
/// plan this machine made: refused, both named, where its plan differs.
fn same_plan(
    sample: &serde_json::Value,
    planned: (
        &Digest,
        [u32; 2],
        &cluster_plan::Form,
        Option<cluster_plan::Kept>,
    ),
    place: &str,
) -> Result<()> {
    let profiles: Vec<&str> = sample["backends"][0]["execution_profiles"]
        .as_array()
        .map(|p| p.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    let said = |prefix: &str| {
        profiles
            .iter()
            .find_map(|p| p.strip_prefix(prefix))
            .map(|v| cluster_plan::shown(v, 80))
    };
    let (theirs, serves) = (
        said(crate::routes::PLAN_PROFILE),
        said(crate::routes::SERVES_PROFILE),
    );
    let (check, range, form, kept) = planned;
    // (what it says it loaded is compared too, not only printed)
    let [_, loaded] = crate::stage::plan_profiles(check, range, &form.layout, form.fp8_coded, kept);
    let loaded = cluster_plan::shown(&loaded[crate::routes::SERVES_PROFILE.len()..], 80);
    if theirs.as_deref() == Some(check.as_str()) && serves.as_deref() == Some(loaded.as_str()) {
        return Ok(());
    }
    let ours = format!(
        "this machine planned layers {}..{} there at {} (plan check {})",
        range[0],
        range[1],
        form.words(),
        short(check)
    );
    Err(match (theirs, serves) {
        (Some(theirs), serves) if theirs == check.as_str() => format!(
            "{place} says it serves this machine's plan but loaded {}, and {ours} (layers \
             {loaded}): start it again with a new --state-dir",
            serves.map_or("what it does not say".into(), |s| format!("layers {s}")),
        ),
        (Some(theirs), serves) => format!(
            "{place} serves another plan than this machine's: it loaded {} (plan check {}), and \
             {ours}. The plan was changed on its way there, or its engine plans otherwise: start \
             it again with a new --state-dir",
            serves.map_or("what it does not say".into(), |s| format!("layers {s}")),
            theirs.get(..16).map_or(theirs.clone(), |h| format!(
                "{}-{}-{}-{}",
                &h[..4],
                &h[4..8],
                &h[8..12],
                &h[12..]
            )),
        ),
        (None, _) => format!(
            "{place} sent no plan check (a stage saved before the check, or another program), \
             and {ours}: start it again with a new --state-dir"
        ),
    })
}
/// Byte arrays (as the invitation record writes them) become base64 strings, and back, so a join
/// code fits one pasted terminal line (at most 4095 bytes there).
fn pack(value: serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::Array(items)
            if items.len() > 8 && items.iter().all(|i| i.as_u64().is_some_and(|n| n < 256)) =>
        {
            let bytes: Vec<u8> = items
                .iter()
                .filter_map(|i| i.as_u64())
                .map(|n| n as u8)
                .collect();
            serde_json::json!({"$b64": base64::engine::general_purpose::STANDARD_NO_PAD.encode(bytes)})
        }
        Value::Array(items) => Value::Array(items.into_iter().map(pack).collect()),
        Value::Object(map) => Value::Object(map.into_iter().map(|(k, v)| (k, pack(v))).collect()),
        other => other,
    }
}
fn unpack(value: serde_json::Value) -> Result<serde_json::Value> {
    use serde_json::Value;
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$b64") => {
            let bytes = base64::engine::general_purpose::STANDARD_NO_PAD
                .decode(
                    map["$b64"]
                        .as_str()
                        .ok_or("not a code from the other machine")?,
                )
                .map_err(|_| "not a code from the other machine")?;
            Ok(Value::Array(bytes.into_iter().map(Value::from).collect()))
        }
        Value::Array(items) => items
            .into_iter()
            .map(unpack)
            .collect::<Result<Vec<_>>>()
            .map(Value::Array),
        Value::Object(map) => map
            .into_iter()
            .map(|(k, v)| unpack(v).map(|v| (k, v)))
            .collect::<Result<serde_json::Map<_, _>>>()
            .map(Value::Object),
        other => Ok(other),
    }
}
/// A value both operators compare by eye: 16 hex digits of the text's SHA-256.
fn check(text: &str) -> String {
    let digest = starlings_protocol::byte_digest(text.as_bytes());
    let h = &digest.as_str()[..16];
    format!("{}-{}-{}-{}", &h[..4], &h[4..8], &h[8..12], &h[12..])
}
/// The Glyd release of the engine at `engine`: the first number its `--version` line says
/// (`glyd-engine 0.40.0`).
fn engine_release(engine: &Path) -> Result<String> {
    let out = Command::new(engine)
        .arg("--version")
        .output()
        .map_err(|e| format!("{}: {e}", engine.display()))?;
    release_in(&String::from_utf8_lossy(&out.stdout))
        .ok_or_else(|| format!("{}: its --version names no release", engine.display()))
}

fn release_in(text: &str) -> Option<String> {
    text.lines()
        .next()?
        .split_whitespace()
        .find(|w| w.starts_with(|c: char| c.is_ascii_digit()))
        .map(str::to_owned)
}

/// The rule of RELEASING.md (Two releases side by side): one release across a cluster. Refused
/// at the start of `up` and `join`, with both releases named.
fn same_release(here: &str, there: &str) -> Result<()> {
    if here == there {
        return Ok(());
    }
    // (the other machine's words, printed escaped and cut short: a code from elsewhere does not
    // write to this terminal)
    let theirs = if there.is_empty() {
        "a release from before this check".to_owned()
    } else {
        let shown: String = there
            .chars()
            .take(40)
            .flat_map(char::escape_default)
            .collect();
        format!("Glyd {shown}")
    };
    Err(format!(
        "this machine runs Glyd {here} and the other machine {theirs}: a cluster runs one \
         release (RELEASING.md, Two releases side by side). Install the same release on both and \
         start again"
    ))
}

/// A node's name or key fingerprint as a code carries it: 1 to 128 letters, digits, '-' or ':'
/// (a UUID, a hex digest), so it is printed and passed on as it is.
fn node_name(text: &str) -> bool {
    (1..=128).contains(&text.len())
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b':')
}

/// Two machines whose model files differ, each named with what its files are and their digest:
/// another release, another pack (another level or pack version), or the same files changed.
/// `which`: the files that differ (`model_files::which_differ`); where they cannot be named (no
/// listing came), each side's whole digest is (#1297: not a prefix, which can look the same).
fn different_files(
    a: (&str, &str, &Digest),
    b: (&str, &str, &Digest),
    which: Option<String>,
) -> String {
    let side = |(name, files, digest): (&str, &str, &Digest)| {
        let files = cluster_plan::shown(files, 120);
        let files = if files.is_empty() {
            "files of an older release"
        } else {
            &files
        };
        match which {
            Some(_) => format!("{name} has {files}"),
            None => format!("{name} has {files} (sha256 {})", digest.as_str()),
        }
    };
    format!(
        "the machines hold different model files: {}; {}{}. Every machine needs the same files \
         (the same release, or the same pack of the same level)",
        side(a),
        side(b),
        which.as_ref().map_or(String::new(), |w| format!(" ({w})"))
    )
}
/// The cluster's check, from the CA certificate its invitation pins: 128 bits (32 hex digits in
/// groups of four), since the cluster's identity lives as long as the cluster does and is only
/// read, never typed (the approval check, typed once for one machine, keeps 64).
fn cluster_check(invitation: &serde_json::Value) -> String {
    let digest = starlings_protocol::byte_digest(invitation["ca"].to_string().as_bytes());
    let h = &digest.as_str()[..32];
    (0..8)
        .map(|i| &h[4 * i..4 * i + 4])
        .collect::<Vec<_>>()
        .join("-")
}
/// The SHA-256 of a program or library here, read once for as long as its file is the same one
/// unchanged. Whatever starts it reads it again itself, and refuses another sum.
fn program_sum(path: &Path) -> Result<Digest> {
    let read =
        || starlings_adapters::service::executable_digest(path).map_err(|e| format!("{e:?}"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        type Stamp = [i64; 7];
        static KNOWN: Mutex<BTreeMap<PathBuf, (Stamp, Digest)>> = Mutex::new(BTreeMap::new());
        let known = || KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(m) = fs::metadata(path) else {
            return read();
        };
        let stamp = [
            m.dev() as i64,
            m.ino() as i64,
            m.size() as i64,
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
        ];
        if let Some((of, sum)) = known().get(path)
            && *of == stamp
        {
            return Ok(sum.clone());
        }
        let sum = read()?;
        known().insert(path.into(), (stamp, sum.clone()));
        Ok(sum)
    }
    #[cfg(not(unix))]
    read()
}
/// What runs here: the engine and the GPU library (path and digest), and the model.
/// `layers`: the model's; None where this machine has yet to take its files (#450).
fn summary(o: &Options, layers: Option<u32>) -> Result<()> {
    let digest = |p: &Path| program_sum(p).map(|d| d.as_str()[..12].to_owned());
    println!(
        "  engine   {} (sha256 {}...)",
        o.engine.display(),
        digest(&o.engine)?
    );
    if let Some(lib) = &o.gpu_lib {
        println!("  GPU lib  {} (sha256 {}...)", lib.display(), digest(lib)?);
    }
    match layers {
        Some(layers) => println!("  model    {} ({layers} layers)", o.model.display()),
        None => println!(
            "  model    the first machine's, whose files this one takes once it is approved"
        ),
    }
    println!(
        "  files    {} (sha256 {}...)",
        o.files,
        &o.model_files.as_str()[..12]
    );
    println!(
        "  level    {}",
        o.level
            .as_deref()
            .unwrap_or("the best these machines hold together (the plan says which)")
    );
    Ok(())
}
fn encode(value: &impl serde::Serialize) -> Result<String> {
    let json = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(json))
}
fn decode<T: serde::de::DeserializeOwned>(code: &str) -> Result<T> {
    // (a pasted code is another machine's word: at most 16 KiB of it is read)
    if code.len() > 16 << 10 {
        return Err("not a code from the other machine".into());
    }
    let json = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(code.trim())
        .map_err(|_| "not a code from the other machine")?;
    serde_json::from_slice(&json).map_err(|_| "not a code from the other machine".into())
}

/// A daemon takes eight admin requests a second. `up` and `join` make at most this many of one
/// daemon in any second; the others are the operator's own.
const ASKS_A_SECOND: usize = 5;
/// How long the next command for one daemon waits, by when its last ones ended (oldest first).
fn ask_wait(ended: &mut VecDeque<Instant>, now: Instant) -> Duration {
    while ended.len() > ASKS_A_SECOND {
        ended.pop_front();
    }
    match ended.front() {
        Some(first) if ended.len() == ASKS_A_SECOND => {
            (*first + Duration::from_secs(1)).saturating_duration_since(now)
        }
        _ => Duration::ZERO,
    }
}
/// `ask` of the daemon in `state`, once it takes another command.
pub(crate) fn in_turn<T>(state: &Path, ask: impl FnOnce() -> T) -> T {
    static ENDED: Mutex<BTreeMap<PathBuf, VecDeque<Instant>>> = Mutex::new(BTreeMap::new());
    let ended = || ENDED.lock().unwrap_or_else(|e| e.into_inner());
    let pause = ask_wait(ended().entry(state.into()).or_default(), Instant::now());
    thread::sleep(pause);
    let answer = ask();
    ended()
        .entry(state.into())
        .or_default()
        .push_back(Instant::now());
    answer
}
/// How long a daemon is asked about a command that it did not say the end of.
const SURE: Duration = Duration::from_secs(60);
/// This binary's own command, as the operator would type it; its output, or why it failed. One
/// whose outcome the daemon does not know in time, as on a slow disk, is asked about.
fn cli(state: &Path, args: &[&str]) -> Result<String> {
    let until = Instant::now() + SURE;
    let more = || {
        thread::sleep(Duration::from_millis(200));
        Instant::now() < until
    };
    settled(args, |args| cli_once(state, args), more)
}
/// What `ask` answers to the command `args`, and where that is that its outcome is unknown, or that
/// it was not begun, the outcome found out for as long as `more` says. It is sent again only where
/// it was not begun, or where twice does what once does.
fn settled(
    args: &[&str],
    mut ask: impl FnMut(&[&str]) -> Result<String>,
    mut more: impl FnMut() -> bool,
) -> Result<String> {
    // (a node's whole list of permissions and a plan by its revision are the same given twice. A
    // second invitation or token would be one more: its own file says whether the first is good.
    // All else is its caller's to ask about)
    let look = match args {
        [
            "cluster",
            "permissions" | "publish-plan" | "permissions-status",
            ..,
        ] => None,
        ["cluster", "invite", _, file] => Some(["cluster", "invite-status", *file]),
        ["cluster", "token", _, _, _, file] => Some(["cluster", "token-status", *file]),
        _ => return ask(args),
    };
    let mut answer = ask(args);
    loop {
        let why = match &answer {
            Err(why) => why.clone(),
            Ok(_) => return answer,
        };
        let unknown = why.contains("outcome unknown");
        let not_begun = why.contains("CONTROL_EXPIRED:") || why.contains("CONTROL_BUSY");
        if !unknown && !not_begun {
            return answer;
        }
        if !more() {
            return Err(format!(
                "{why}. This machine's coordinator did not say within a minute whether that is \
                 done: its disk may be too slow, or the computer too busy. Start this again; where \
                 it then says that the setup is unfinished, remove what it names first, or give a \
                 --state-dir on a faster disk"
            ));
        }
        match look {
            Some(look) if unknown => {
                if let Ok(said) = ask(&look)
                    && said.contains("active=true")
                {
                    return Ok(said);
                }
            }
            _ => answer = ask(args),
        }
    }
}
fn cli_once(state: &Path, args: &[&str]) -> Result<String> {
    let mut command = crate::app::this_program()?;
    command.args(args).arg("--state-dir").arg(state);
    let out = in_turn(state, || command.output()).map_err(|e| e.to_string())?;
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    if out.status.success() {
        Ok(text)
    } else {
        Err(format!(
            "{} {}: {}",
            crate::app::host().name,
            args.join(" "),
            text.trim()
        ))
    }
}
fn field(text: &str, name: &str) -> Result<String> {
    text.split_whitespace()
        .find_map(|w| w.strip_prefix(name))
        .map(|v| v.trim_end_matches(';').to_owned())
        .ok_or(format!("no {name} in: {text}"))
}
fn private(path: &Path) -> Result<PrivateDir> {
    PrivateDir::open(path).map_err(|e| format!("{}: {e:?}", path.display()))
}
fn write(dir: &Path, name: &str, value: &impl serde::Serialize) -> Result<PathBuf> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    let dir_held = private(dir)?;
    let began = Instant::now();
    dir_held
        .write_atomic_durable(name, &bytes)
        .map_err(|e| format!("{name}: {e:?}"))?;
    // (the file, and its name in the directory)
    crate::disk::took(2, began.elapsed());
    Ok(dir.join(name))
}
/// `write` for what the next command alone reads, which a power cut may take with it.
fn pass(dir: &Path, name: &str, value: &impl serde::Serialize) -> Result<PathBuf> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    private(dir)?
        .write_atomic(name, &bytes)
        .map_err(|e| format!("{name}: {e:?}"))?;
    Ok(dir.join(name))
}
fn read_json(path: &Path) -> serde_json::Value {
    fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}
pub(crate) fn confirm(question: &str, yes: bool) -> Result<()> {
    if yes {
        return Ok(());
    }
    console::prompt(&format!("{question} [y/N] "))?;
    match console::yes(&console::line()) {
        true => Ok(()),
        false => Err("not started".into()),
    }
}
pub(crate) fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30))
}
/// A Ctrl-C (or SIGTERM) from here on stops every daemon this started.
fn stop_flag() -> Result<Arc<AtomicBool>> {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    ctrlc::set_handler(move || flag.store(true, Ordering::Relaxed)).map_err(|e| e.to_string())?;
    Ok(stop)
}
/// The address this machine reaches `peer` from (no packet is sent).
fn address_toward(peer: SocketAddr) -> Result<IpAddr> {
    let any: SocketAddr = if peer.is_ipv4() {
        (Ipv4Addr::UNSPECIFIED, 0).into()
    } else {
        "[::]:0".parse().map_err(|_| "address")?
    };
    let socket = std::net::UdpSocket::bind(any).map_err(|e| e.to_string())?;
    socket.connect(peer).map_err(|e| e.to_string())?;
    let ip = socket.local_addr().map_err(|e| e.to_string())?.ip();
    if !starlings_security::network::local_address((ip, 1).into(), false) {
        return Err(format!(
            "{ip} is not a LAN address; pass --host with this machine's LAN address"
        ));
    }
    Ok(ip)
}

/// This machine's address on its LAN: the one its default route leaves from; without such a route
/// (a network of its own, or one of IPv6 alone), the one address there is.
fn own_address() -> Result<IpAddr> {
    let why = match address_toward((Ipv4Addr::new(192, 0, 2, 1), 9).into()) {
        Ok(ip) => return Ok(ip),
        Err(why) => why,
    };
    let own = starlings_security::network::interfaces().map_err(|e| format!("{why}; {e:?}"))?;
    let mut own = own.iter().map(|i| i.address).filter(|ip| {
        !ip.is_loopback()
            && starlings_security::network::local_address((*ip, 1).into(), false)
            && !matches!(ip, IpAddr::V4(ip) if ip.is_link_local())
    });
    match (own.next(), own.next()) {
        (Some(ip), None) => Ok(ip),
        _ => Err(format!(
            "{why}. Pass --host with this machine's LAN address"
        )),
    }
}

/// Daemons started here, each with its launch arguments; any still running are stopped when
/// this ends.
#[derive(Default)]
struct Daemons {
    /// Each one's state directory, the approved launch it runs, and its process.
    running: Vec<(PathBuf, Vec<String>, Child)>,
    /// When one was started again after it failed or ended.
    restarts: Vec<Instant>,
}
impl Daemons {
    fn start(&mut self, state: &Path, args: &[&str]) -> Result<()> {
        let mut log = fs::File::options();
        // The coordinator's log carries the UI's secret link.
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut log, 0o600);
        let log = log
            .create(true)
            .append(true)
            .open(state.join("daemon.log"))
            .map_err(|e| e.to_string())?;
        let mut child = crate::app::this_program()?
            .arg("daemon")
            .args(args)
            .arg("--state-dir")
            .arg(state)
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log)
            .spawn()
            .map_err(|e| e.to_string())?;
        let deadline = Instant::now() + Duration::from_secs(60);
        // Ready once its admin channel answers.
        while !(state.join("admin.cap").exists() && cli(state, &["cluster", "status"]).is_ok()) {
            if child.try_wait().map_err(|e| e.to_string())?.is_some() || Instant::now() > deadline {
                let _ = child.kill();
                return Err(format!(
                    "daemon in {} did not start; see its daemon.log",
                    state.display()
                ));
            }
            thread::sleep(Duration::from_millis(100));
        }
        let args = args.iter().map(|a| a.to_string()).collect();
        self.running.push((state.into(), args, child));
        Ok(())
    }
    fn runs(&self, dir: &Path) -> bool {
        self.running.iter().any(|(d, ..)| d == dir)
    }
    /// Stops the daemon in `dir`, where one runs.
    fn end(&mut self, dir: &Path) {
        if let Some(i) = self.running.iter().position(|(d, ..)| d == dir) {
            let (_, _, child) = self.running.remove(i);
            Self::stop_one(dir, child, true);
        }
    }
    /// Another approved launch for the daemon in `dir`, started in place of the one that runs.
    fn replace(&mut self, dir: &Path, args: &[String]) -> Result<()> {
        self.end(dir);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        self.start(dir, &args)
    }
    /// The launch the daemon in `dir` is started with, should it be started again.
    fn relaunch(&mut self, dir: &Path, args: Vec<String>) {
        if let Some(d) = self.running.iter_mut().find(|(d, ..)| d == dir) {
            d.1 = args;
        }
    }
    /// `again`: it is started again at once, and its last word says so.
    fn stop_one(state: &Path, mut child: Child, again: bool) {
        if child.try_wait().ok().flatten().is_none() {
            let args = ["cluster", "stop", "--again"];
            let _ = cli(state, if again { &args } else { &args[..2] });
            let deadline = Instant::now() + Duration::from_secs(20);
            while child.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(100));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    fn stop(&mut self) {
        for (state, _, child) in self.running.drain(..).rev() {
            Self::stop_one(&state, child, false);
        }
    }
    /// Until a stop (false), or until `until` says so (true, asked five times a second). A daemon
    /// that ended on its own, the first machine's coordinator too (#582), and a stage whose engine
    /// died, which reports failed and takes nothing more, are started again from the same approved
    /// launch, at most three times in ten minutes.
    fn supervise(&mut self, stop: &AtomicBool, mut until: impl FnMut() -> bool) -> Result<bool> {
        let mut checked = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            if until() {
                return Ok(true);
            }
            let mut again = None;
            for (i, (_, _, child)) in self.running.iter_mut().enumerate() {
                if child.try_wait().map_err(|e| e.to_string())?.is_some() {
                    again = Some((i, "stopped"));
                }
            }
            if again.is_none() && checked.elapsed() >= Duration::from_secs(2) {
                checked = Instant::now();
                again = self
                    .running
                    .iter()
                    .position(|(dir, args, _)| {
                        args.first().is_some_and(|a| a == "--stage") && stage_ready(dir).is_err()
                    })
                    .map(|i| (i, "failed"));
            }
            // (its machine leaves the cluster: `leave::ends` stops what runs here)
            if again.is_some()
                && self
                    .running
                    .iter()
                    .any(|(d, ..)| d.join("left.json").exists())
            {
                return Ok(false);
            }
            if let Some((i, what)) = again {
                self.restarts
                    .retain(|t| t.elapsed() < Duration::from_secs(600));
                if self.restarts.len() >= 3 {
                    return Err(format!(
                        "the daemon in {} keeps stopping; see its daemon.log",
                        self.running[i].0.display()
                    ));
                }
                self.restarts.push(Instant::now());
                let (dir, args, child) = self.running.remove(i);
                println!(
                    "{} in {} {what}; starting it again.",
                    match args.first().map(String::as_str) {
                        Some("--stage") => "The stage",
                        Some("--standby") => "The standby",
                        Some(_) => "The coordinator",
                        None => "The worker",
                    },
                    dir.display()
                );
                let ui = args.iter().any(|a| a == "--ui");
                Self::stop_one(&dir, child, true);
                let args: Vec<&str> = args.iter().map(String::as_str).collect();
                self.start(&dir, &args)?;
                if ui {
                    println!("  the web UI's link is a new one: {}", ui_link(&dir));
                }
            }
            thread::sleep(Duration::from_millis(200));
        }
        println!("Stopping.");
        Ok(false)
    }
}
impl Drop for Daemons {
    fn drop(&mut self) {
        self.stop();
    }
}

/// This machine's GPUs as members: a Mac's Apple GPU as its engine describes it (`device`, the
/// Metal backend's view in `describe`), else each NVIDIA GPU as its driver reports it.
fn gpus(device: &serde_json::Value) -> Result<Vec<Member>> {
    match cfg!(target_os = "macos") {
        true => apple_gpu(device, mac_available()).map(|m| vec![m]),
        false => nvidia_gpus(),
    }
}

/// A Mac's Apple GPU as its engine's `describe` says it (`device`): its name, its memory the
/// computer's, Metal's working-set limit as its memory in all; free, what a stage may take now:
/// the computer's available memory (`available`) within the working set, as the engine's own
/// Metal plan takes it. Bounded as an NVIDIA GPU's numbers are.
fn apple_gpu(device: &serde_json::Value, available: u64) -> Result<Member> {
    if device["backend"] != "metal" || device["unified_memory"] != true {
        return Err(
            "this Mac's engine describes no Apple GPU with the computer's memory \
                    (Metal)"
                .into(),
        );
    }
    let working_set = device["working_set_bytes"].as_u64().ok_or(
        "this Mac's engine does not describe its Apple GPU's working set (an engine of an \
         older release, or Metal names no GPU here)",
    )?;
    let gpu = Member {
        gpu: device["name"].as_str().unwrap_or("").to_owned(),
        cc: [0, 0],
        total: working_set,
        free: available.min(working_set),
        ram: available.min(cluster_plan::MAX_RAM_BYTES),
        vendor: cluster_plan::Vendor::Apple,
        unified: true,
        reads: 0,
    };
    gpu.validate()?;
    Ok(gpu)
}

/// The bytes free on the disk that holds `path`, where the system says so.
fn free_at(path: &Path) -> Option<u64> {
    let host = starlings_adapters::resources::HostSnapshot::collect(path).report();
    match host.cache_available_bytes {
        starlings_adapters::resources::Observation::Measured(bytes) => Some(bytes.0),
        _ => None,
    }
}

/// A Mac's available memory as the system says it, the engine's reading (hw.memsize times the
/// share kern.memorystatus_level gives); 0 where it is not said.
fn mac_available() -> u64 {
    let number = |key: &str| -> Option<u64> {
        let out = Command::new("/usr/sbin/sysctl")
            .args(["-n", key])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    };
    match (number("hw.memsize"), number("kern.memorystatus_level")) {
        (Some(total), Some(level)) if level <= 100 => total / 100 * level,
        _ => 0,
    }
}

/// Each NVIDIA GPU of this machine, in index order, as the driver reports it, with this
/// computer's free memory. The engine needs a driver for CUDA 13 (580 or newer); an older one is
/// named here rather than failing later at load.
fn nvidia_gpus() -> Result<Vec<Member>> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi: {e} (an NVIDIA driver is needed)"))?;
    let ram = ram_free();
    let mut found = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        // (the name may hold commas: the four numbers are the last fields)
        let fields: Vec<&str> = line.rsplitn(5, ',').map(str::trim).collect();
        let [driver, free, total, cc, name] = fields[..] else {
            continue;
        };
        let major: u32 = driver
            .split('.')
            .next()
            .and_then(|m| m.parse().ok())
            .unwrap_or(0);
        if major < 580 {
            return Err(format!(
                "NVIDIA driver {} is too old: the engine needs 580 or newer (CUDA 13)",
                driver.escape_default()
            ));
        }
        let mib = |v: &str| -> Result<u64> {
            v.parse::<u64>()
                .ok()
                .and_then(|m| m.checked_mul(1 << 20))
                .ok_or("nvidia-smi: unreadable output".into())
        };
        let cc = cc
            .split_once('.')
            .and_then(|(a, b)| Some([a.parse().ok()?, b.parse().ok()?]))
            .unwrap_or([0, 0]);
        let gpu = Member {
            gpu: name.to_owned(),
            cc,
            total: mib(total)?,
            free: mib(free)?,
            ram,
            ..Member::default()
        };
        gpu.validate()?;
        found.push(gpu);
    }
    if found.is_empty() {
        return Err("no NVIDIA GPU found (nvidia-smi)".into());
    }
    Ok(found)
}

/// This computer's free memory (Linux's MemAvailable), 0 where it cannot be read.
fn ram_free() -> u64 {
    fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| {
            m.lines()
                .find_map(|l| l.strip_prefix("MemAvailable:"))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        })
        .and_then(|kib| kib.checked_mul(1024))
        .unwrap_or(0)
        .min(cluster_plan::MAX_RAM_BYTES)
}

/// The model's end-of-text and end-of-turn IDs end an answer.
fn stop_tokens(model: &Path) -> Vec<u32> {
    let ends = |content: &serde_json::Value| {
        ["<|endoftext|>", "<|im_end|>"].contains(&content.as_str().unwrap_or(""))
    };
    let mut ids: Vec<u32> = read_json(&model.join("tokenizer.json"))["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| ends(&t["content"]))
        .filter_map(|t| t["id"].as_u64())
        .map(|id| id as u32)
        .collect();
    let config = read_json(&model.join("config.json"));
    if let Some(eos) = config
        .get("text_config")
        .unwrap_or(&config)
        .get("eos_token_id")
        .and_then(|e| e.as_u64())
    {
        ids.push(eos as u32);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// A stage of `range` on this machine, before its engine describes it; `total`: the model's
/// layers where known (its last stage holds the head).
fn stage_route(
    o: &Options,
    total: Option<u32>,
    range: [u32; 2],
    (bytes, kept): (u64, Option<cluster_plan::Kept>),
    (control, host, place, gpu): (IpAddr, IpAddr, usize, usize),
) -> Result<StageRoute> {
    let mut environment = engine_environment(o);
    environment.insert("CUDA_VISIBLE_DEVICES".into(), gpu.to_string());
    // (#1316: `--verify-files` reads every file at every check, and the stage's engine may open
    // every weight file, not only its layers')
    if o.verify_files {
        environment.insert("GLYD_RANGE_EVERY_FILE".into(), "1".into());
    }
    // (the stand-in engine's fault barrier, in a test build)
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if let Ok(gate) = std::env::var("STARLINGS_TEST_PHASE_GATE") {
        environment.insert("STARLINGS_TEST_PHASE_GATE".into(), gate);
    }
    let digest = |path: &Path| program_sum(path);
    let data = data_port((place, o.slot), o.most);
    let at = |s: u16| SocketAddr::from((host, data + s));
    // (`describe`, before any plan, is of one)
    let sessions = o.sessions.max(1);
    let last = total == Some(range[1]);
    Ok(StageRoute {
        version: Version,
        listen: (control, slot_port(place, o.slot)).into(),
        data_listen: at(0),
        executable: o.engine.clone(),
        executable_sha256: digest(&o.engine)?,
        model: o.model.clone(),
        model_files_sha256: o.model_files.clone(),
        layers: range,
        context_tokens: o.context,
        chunk_tokens: o.form.chunk(),
        max_prompt_tokens: o.context - o.max_output(),
        max_output_tokens: o.max_output(),
        descriptor: starlings_protocol::byte_digest(b"set by describe"),
        execution_profile: "glyd-range".into(),
        boundary_profile: "qwen35-residual-mlp-bf16".into(),
        backend_id: "glyd-rangeworker".into(),
        device_id: "cuda:0".into(),
        // The core's bookkeeping limit: what the plan gives the stage on its GPU (the engine's
        // plan counts every session).
        engine_bytes_limit: starlings_protocol::Decimal(bytes.max(1)),
        // (set where the stage is placed: `local_stage`)
        stage_bytes: starlings_protocol::Decimal(0),
        environment,
        gpu_library_sha256: o.gpu_lib.as_deref().map(digest).transpose()?,
        head_rows: if last {
            (o.drafts() + 1).min(o.form.chunk())
        } else {
            0
        },
        sessions,
        more_data_listen: (1..sessions as u16).map(at).collect(),
        layout: o.form.layout.clone(),
        fp8_coded: o.form.fp8_coded,
        residual: o.form.residual,
        kept,
        plan: None,
        // (set where the stage is placed, once the next stage's addresses are known)
        reach: Vec::new(),
    })
}

/// What the engine describes of `stage` (it loads nothing).
fn describe(stage: &StageRoute, describe_dir: &Path) -> Result<serde_json::Value> {
    let (process, mut stdout, mut stdin) = glyd::RangeProcess::spawn(
        &stage.executable,
        &stage.executable_sha256,
        &stage.arguments(),
        &stage.environment,
        stage.gpu_library_sha256.as_ref(),
        describe_dir,
    )
    .map_err(|e| format!("engine launch: {e:?}"))?;
    let described = glyd::describe(&mut stdout, &mut stdin);
    process.stop();
    described.map_err(|e| match process.last_words().join(" / ") {
        said if said.is_empty() => format!("engine describe: {e:?}"),
        said => format!("the engine does not describe the model: {said}"),
    })
}

/// The model as this machine's engine describes it: its layers, the boundary its stages hand on
/// (`boundary_of`), and the device its stages run on (a Mac's Apple GPU: `gpus`).
fn model_of(
    o: &Options,
    describe_dir: &Path,
) -> Result<(u32, serde_json::Value, serde_json::Value)> {
    o.validate_workload()?;
    let probe = stage_route(
        o,
        None,
        [0, 1],
        (1, None),
        (
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
            0,
        ),
    )?;
    let described = describe(&probe, describe_dir)?;
    let layers = described["model"]["layers"]
        .as_u64()
        .filter(|n| (2..=4096).contains(n))
        .ok_or("the engine describes no layer count of 2 to 4096 for this model")?;
    Ok((
        layers as u32,
        boundary_of(&described, &o.model)?,
        // (with its computer's links, #194)
        match described["device"].clone() {
            serde_json::Value::Object(mut device) => {
                device.insert("topology".into(), described["topology"].clone());
                device.into()
            }
            other => other,
        },
    ))
}

/// This machine's engine loads the model's files in the plan's form (`o.form`), or nothing is
/// started: asked of a stage's description, before anything loads (`same_weights`).
fn check_form(o: &Options, describe_dir: &Path) -> Result<()> {
    let probe = stage_route(
        o,
        None,
        [0, 1],
        (1, None),
        (
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
            0,
        ),
    )?;
    same_weights(&o.form, &describe(&probe, describe_dir)?, &o.files)
}

/// The boundary between stages an engine describes (`boundary.bytes_per_row` and its tensors),
/// which every stage of a cluster must describe the same. Its first tensor, the residual, is as
/// wide as the model's config says (`hidden_size`) where it says.
fn boundary_of(described: &serde_json::Value, model: &Path) -> Result<serde_json::Value> {
    let b = &described["boundary"];
    // (with the backend its stages run on: an Apple GPU's Metal, an NVIDIA GPU's CUDA)
    let boundary = serde_json::json!({"bytes_per_row": b["bytes_per_row"], "tensors": b["tensors"],
        "tokens": b["tokens"], "backend": described["device"]["backend"]});
    let config = read_json(&model.join("config.json"));
    let hidden = config
        .get("text_config")
        .unwrap_or(&config)
        .get("hidden_size")
        .and_then(serde_json::Value::as_u64);
    let residual = b["tensors"][0]["shape"][1].as_u64();
    if let (Some(h), Some(r)) = (hidden, residual)
        && h != r
    {
        return Err(format!(
            "this machine's engine describes a residual of width {r}, and the model's \
             config.json a hidden size of {h}: not the same model or build"
        ));
    }
    Ok(boundary)
}

/// A member's kind is what its own engine describes its stages on (`backend` in its boundary): an
/// Apple GPU's on Metal, an NVIDIA GPU's not. A machine that says one and describes the other is
/// refused, by name, before it is approved or planned with.
fn same_kind(member: &Member, boundary: &serde_json::Value, name: &str) -> Result<()> {
    let metal = boundary["backend"] == "metal";
    if metal == (member.vendor == cluster_plan::Vendor::Apple) {
        return Ok(());
    }
    Err(format!(
        "{name} says its GPU is {} ({}), and its engine describes its stages on {}: not the \
         same machine",
        member.vendor.word(),
        member.gpu.escape_default(),
        if metal {
            "an Apple GPU (Metal)"
        } else {
            "an NVIDIA GPU (CUDA)"
        }
    ))
}

/// Whether a boundary is of a stage on Metal (a Mac's), whose stages hand on the residual alone.
fn on_metal(boundary: &serde_json::Value) -> bool {
    boundary["backend"] == "metal"
}

/// Every machine's engine describes the same boundary between stages, or none is started: a
/// mismatch names both machines (an engine of another build, or another config, on one). Where
/// the stages hand on the residual alone (`residual`: Macs beside NVIDIA machines, #200), it is
/// the residual that is the same, whatever else a machine's own stages would hand on; whether
/// they may leave it out is the engine's to say, as it is started so.
fn same_boundary(
    here: &serde_json::Value,
    there: &serde_json::Value,
    residual: bool,
    names: (&str, &str),
) -> Result<()> {
    let first = |b: &serde_json::Value| {
        Some(b["tensors"][0].clone()).filter(|t| t["name"] == "residual" && b["tokens"] != true)
    };
    if here == there || residual && first(here).is_some() && first(here) == first(there) {
        return Ok(());
    }
    let shown = |v: &serde_json::Value| {
        let text = v.to_string();
        text.chars()
            .take(200)
            .flat_map(char::escape_default)
            .collect::<String>()
    };
    Err(format!(
        "the stages' engines describe different boundaries: {} {}, {} {}. Each machine needs \
         the same model files and the same Glyd build",
        names.0,
        shown(here),
        names.1,
        shown(there)
    ))
}

/// The stage's engine holds the weights in the plan's form, or it does not start: a saved pack
/// of another level (or a build that reads the layout otherwise) is named beside the plan.
fn same_weights(
    form: &cluster_plan::Form,
    described: &serde_json::Value,
    files: &str,
) -> Result<()> {
    let w = &described["model"]["weights"];
    let fp8 = if form.fp8_coded { "coded" } else { "gpu" };
    if w["level"] == form.level.as_str() && w["layout"] == form.layout.as_str() && w["fp8"] == fp8 {
        return Ok(());
    }
    let shown = |v: &serde_json::Value| cluster_plan::shown(v.as_str().unwrap_or("?"), 24);
    let files = cluster_plan::shown(files, 120);
    Err(format!(
        "the plan is {}, and this machine's engine would load its files ({files}) at {} \
         (layout {}, FP8 {}): every machine needs the same files at the same level",
        form.words(),
        shown(&w["level"]),
        shown(&w["layout"]),
        shown(&w["fp8"])
    ))
}

/// One stage on this machine, described by the engine itself (which loads nothing): its route,
/// with the description's digest approved, and the boundary it describes.
fn local_stage(
    o: &Options,
    total: u32,
    range: [u32; 2],
    (limit, planned, kept): (u64, u64, Option<cluster_plan::Kept>),
    addresses: (IpAddr, IpAddr, usize, usize),
    describe_dir: &Path,
    plan: Option<&Digest>,
) -> Result<(StageRoute, serde_json::Value)> {
    o.validate_workload()?;
    if range[0] >= range[1] || range[1] > total {
        return Err("stage layers are outside this model".into());
    }
    let mut stage = stage_route(o, Some(total), range, (limit, kept), addresses)?;
    // (#1308: the stage's memory once, for every session, and each session's own beside it)
    stage.stage_bytes = starlings_protocol::Decimal(held(planned));
    let most = stage_total(planned, stage.sessions);
    if most > limit {
        return Err(format!(
            "layers {}..{} need about {} here with {} session(s) (the plan's {}, its margins and \
             each session's inputs), where this GPU had {} free: less context, fewer sessions, \
             or another machine",
            range[0],
            range[1],
            gib(most),
            stage.sessions,
            gib(planned),
            gib(limit)
        ));
    }
    let described = describe(&stage, describe_dir)?;
    if described["model"]["layers"].as_u64() != Some(u64::from(total)) {
        return Err("the engine reads a different layer count for this stage".into());
    }
    let boundary = boundary_of(&described, &o.model)?;
    same_weights(&o.form, &described, &o.files)?;
    stage.descriptor = glyd::descriptor_digest(&described).map_err(|e| format!("{e:?}"))?;
    stage.plan = plan.cloned();
    let check = starlings_protocol::content_hash(&stage).map_err(|e| format!("{e:?}"))?;
    stage
        .validate(&check)
        .map_err(|e| format!("stage refused: {e:?}"))?;
    Ok((stage, boundary))
}

/// The approved launch of `record` for the daemon in `dir`: exactly that record, by its digest.
fn launch_args<T: serde::Serialize>(
    dir: &Path,
    flag: &str,
    record: &T,
    validate: impl FnOnce(&Digest) -> std::result::Result<(), starlings_security::Error>,
    extra: &[&str],
) -> Result<Vec<String>> {
    let digest = starlings_protocol::content_hash(record).map_err(|e| format!("{e:?}"))?;
    validate(&digest).map_err(|e| format!("{flag} record refused: {e:?}"))?;
    let file = write(dir, "launch.json", record)?;
    Ok(
        [flag, &file.to_string_lossy(), "--approve", digest.as_str()]
            .into_iter()
            .chain(extra.iter().copied())
            .map(str::to_owned)
            .collect(),
    )
}
/// The web UI's link, as the coordinator's log says it last.
fn ui_link(coordinator: &Path) -> String {
    fs::read_to_string(coordinator.join("daemon.log"))
        .unwrap_or_default()
        .lines()
        .rev()
        .find_map(|l| l.strip_prefix("UI_READY: "))
        .unwrap_or("(see the coordinator's daemon.log)")
        .to_owned()
}

/// #1310: how long `up` waits for each stage to say it reached the next stage, once all are
/// loaded (each tries every second), and for this machine to reach another's stage.
const REACH_WAIT: Duration = Duration::from_secs(60);

/// What a connection to a place says of the path to it (#1316).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Probe {
    /// Taken: the path is open and a program listens.
    Open,
    /// Refused at once: the machine answered, nothing listens there yet.
    Closed,
    /// No answer in time, or no route: a firewall that drops it, or a machine not there.
    Silent,
}
/// How long one try to a place waits.
const PROBE_TRY: Duration = Duration::from_secs(2);
/// Tries in a row with no answer at all after which a place whose stage has started is named
/// closed at once (#1316: it was tried for the whole REACH_WAIT, a blocked port named 66 s
/// after the plan, and 93 s after `up`).
const SILENT_TRIES: u32 = 3;
fn probe(place: std::net::SocketAddr) -> Probe {
    match std::net::TcpStream::connect_timeout(&place, PROBE_TRY) {
        Ok(_) => Probe::Open,
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => Probe::Closed,
        Err(_) => Probe::Silent,
    }
}
/// Until `probe` says open (Ok), or says nothing SILENT_TRIES times in a row, or `limit` passes
/// (Err, with what it said last). A place refused is tried again: its stage is still taking its
/// ports.
fn reach(
    stop: &AtomicBool,
    limit: Duration,
    mut probe: impl FnMut() -> Probe,
) -> std::result::Result<(), Probe> {
    let deadline = Instant::now() + limit;
    let mut silent = 0;
    loop {
        let said = probe();
        match said {
            Probe::Open => return Ok(()),
            Probe::Silent => silent += 1,
            Probe::Closed => silent = 0,
        }
        if silent >= SILENT_TRIES || stop.load(Ordering::Relaxed) || Instant::now() > deadline {
            return Err(said);
        }
        if said == Probe::Closed {
            thread::sleep(Duration::from_millis(200));
        }
    }
}

/// TCP ports `first..=first + count - 1` as words: one port, or a range.
fn port_words(first: u16, count: u32) -> String {
    match count {
        0 | 1 => first.to_string(),
        n => format!("{first}-{}", u32::from(first) + n - 1),
    }
}

/// #1310: the ports each machine of a cluster on `hosts` (machine 1's first) accepts, and from
/// which machine, in a setup of `most` sessions (`data_port`): the first machine the cluster's port from every other
/// and its stage's data ports from the last machine; every other machine its stage's port from
/// the first (each request) and its data ports from the machine before it. A line a machine.
fn ports(hosts: &[IpAddr], places: &[u32], most: u32) -> Vec<String> {
    let n = hosts.len();
    let name = |k: usize| machine_words(places[k], hosts[k]);
    let port = |k: usize| stage_port(places[k] as usize);
    let data = |k: usize| port_words(data_port((places[k] as usize, 0), most), most);
    (0..n)
        .map(|k| match k {
            0 => format!(
                "{}: TCP {} from every other machine (the cluster), {} from {} (stage 0's data)",
                name(0),
                port_words(coordinator_port(places[0] as usize), 2),
                data(0),
                name(n - 1)
            ),
            k => format!(
                "{}: TCP {} from {} (requests), {} from {} (stage {k}'s data)",
                name(k),
                port(k),
                name(0),
                data(k),
                name(k - 1)
            ),
        })
        .collect()
}

/// `--standby`'s words: machines of a cluster of `machines`, by their numbers, or `any` of them.
fn standbys(words: &str, machines: u32) -> Result<Vec<u32>> {
    let refused = || {
        format!(
            "--standby names machines 2 to N of a cluster of three or more, or any: not {words} of \
             {machines}"
        )
    };
    let mut places: Vec<u32> = match words {
        "any" => (1..machines).collect(),
        _ => words
            .split(',')
            .map(|w| w.parse::<u32>().ok()?.checked_sub(1))
            .collect::<Option<_>>()
            .ok_or_else(refused)?,
    };
    places.sort_unstable();
    places.dedup();
    let named = places.iter().all(|p| (1..machines).contains(p));
    (machines > 2 && named)
        .then_some(places)
        .ok_or_else(refused)
}
/// What giving `places`, machines of the cluster by their numbers, the coordinator's part means.
fn standby_words(places: &[u32]) -> String {
    let names: Vec<String> = places.iter().map(|p| (p + 1).to_string()).collect();
    match places {
        [_] => format!(
            "machine {}: it is given a copy of this machine's part in the cluster, its keys \
             included, and coordinates in its place where most of the machines lose this one",
            names[0]
        ),
        _ => format!(
            "machines {}: each is given a copy of this machine's part in the cluster, its keys \
             included, and one of them coordinates in its place where most of the machines lose \
             this one",
            names.join(", ")
        ),
    }
}
/// Prints `ports`, for a cluster of more than one machine; `coordinators`: where its coordinator
/// can be, where it has a standby (#582).
fn print_ports(hosts: &[IpAddr], places: &[u32], most: u32, coordinators: &[SocketAddr]) {
    if hosts.len() < 2 {
        return;
    }
    println!("  ports each machine accepts (a firewall between them must let these through):");
    for line in ports(hosts, places, most) {
        println!("    {line}");
    }
    if hosts.len() > 2 {
        println!(
            "    (each data port from every machine of the cluster, for the machines left to serve \
             where one is lost)"
        );
    }
    if coordinators.len() > 1 {
        let places: Vec<String> = coordinators
            .iter()
            .map(|c| format!("TCP {} on {}", port_words(c.port(), 2), c.ip()))
            .collect();
        println!(
            "    (for each of these machines to be able to coordinate: {} from every other \
             machine, and each machine's requests port, the first's TCP {} too, from each of them)",
            places.join(", "),
            stage_port(0)
        );
    }
}
/// Whether this coordinator may place work now: where it has a standby, while most machines
/// answer it.
fn places_work(coordinator: &Path) -> bool {
    cli(coordinator, &["cluster", "standing"])
        .ok()
        .and_then(|v| {
            serde_json::from_str::<serde_json::Value>(v.strip_prefix("STANDING: ")?.trim()).ok()
        })
        .is_some_and(|v| v["places"] == true)
}
/// The addresses a worker asks its coordinator at (#582; none: where it enrolled), and `at`, its
/// machine's own, which it tells there; while its daemon does not run.
fn set_routes(worker: &Path, coordinators: &[SocketAddr], at: IpAddr) -> Result<()> {
    let mut addresses: Vec<String> = coordinators.iter().map(SocketAddr::to_string).collect();
    if addresses.is_empty() {
        addresses.push(enrolled_at(worker)?.to_string());
    }
    addresses.extend(["--at".into(), at.to_string()]);
    let mut args = vec!["cluster", "routes"];
    args.extend(addresses.iter().map(String::as_str));
    cli(worker, &args).map(drop)
}
/// Whether this machine has the address `ip` now (or it cannot be known).
fn own(ip: IpAddr) -> bool {
    ip.is_loopback()
        || starlings_security::network::interfaces()
            .map_or(true, |all| all.iter().any(|i| i.address == ip))
}

/// A stage's sample (`cluster resources NODE`), as the first machine's registry holds it.
fn sample_of(coordinator: &Path, node: &str) -> serde_json::Value {
    cli(coordinator, &["cluster", "resources", node])
        .ok()
        .and_then(|v| {
            serde_json::from_str::<serde_json::Value>(v.strip_prefix("RESOURCES: ")?.trim()).ok()
        })
        .map(|v| v["sample"]["capabilities"].clone())
        .unwrap_or_default()
}

/// What a stage's sample says of its `StageRoute::reach` (#1310): None where it says nothing
/// (it was given none), else whether it reached every one. Only that is read: the places named
/// when one is not reached are this machine's own (the plan's), never the other machine's words.
fn reached(sample: &serde_json::Value) -> Option<bool> {
    let profiles = sample["backends"][0]["execution_profiles"].as_array()?;
    profiles.iter().filter_map(|p| p.as_str()).find_map(|p| {
        if p == crate::routes::REACH_PROFILE {
            Some(true)
        } else {
            p.starts_with(crate::routes::UNREACHED_PROFILE)
                .then_some(false)
        }
    })
}

/// Says the links of the machine `peer`, once it has told them (#194): it measures the rate between
/// the two first. One that does not is said, and the cluster goes on.
fn say_links(coordinator: &Path, peer: &ApprovalCode, stop: &AtomicBool) {
    let name = format!("machine {} ({})", peer.index + 1, peer.host);
    let note = coordinator.join(crate::model_take::links_of(&peer.node));
    let end = Instant::now() + Duration::from_secs(60);
    while !note.exists() && Instant::now() < end && !stop.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(100));
    }
    let links = serde_json::from_value::<starlings_security::MachineLinks>(read_json(&note));
    match links.ok().filter(|l| l.validate().is_ok()) {
        Some(links) => println!("  {name}: {}", crate::model_take::links_words(&links)),
        None => println!("  {name}: not said"),
    }
}

/// Waits until the machine `peer` has taken the model's files from this one, `all` bytes (#450).
fn wait_taken(coordinator: &Path, peer: &ApprovalCode, all: u64, stop: &AtomicBool) -> Result<()> {
    let name = format!("machine {} ({})", peer.index + 1, peer.host);
    let note = coordinator.join(crate::model_take::note_of(&peer.node));
    let (mut moved, mut said, mut seen) = (Instant::now(), Instant::now(), 0);
    loop {
        let taken: crate::model_take::Taken =
            serde_json::from_value(read_json(&note)).unwrap_or_default();
        if taken.held {
            println!("{name} has the model's files.");
            return Ok(());
        }
        if stop.load(Ordering::Relaxed) {
            return Err("stopped".into());
        }
        if taken.bytes.0 != seen {
            (seen, moved) = (taken.bytes.0, Instant::now());
        }
        if said.elapsed() >= Duration::from_secs(10) {
            said = Instant::now();
            println!("  {name} has taken {} of {}", gib(seen), gib(all));
        }
        if moved.elapsed() > crate::model_take::STALL + Duration::from_secs(30) {
            return Err(format!(
                "{name} took nothing of the model for {} minutes: its screen says why",
                moved.elapsed().as_secs() / 60
            ));
        }
        thread::sleep(Duration::from_millis(500));
    }
}

/// Waits, a step at a time, until `ready` says so; `what` names it in the error.
fn wait(
    stop: &AtomicBool,
    limit: Duration,
    what: &str,
    mut ready: impl FnMut() -> bool,
) -> Result<()> {
    let deadline = Instant::now() + limit;
    while !ready() {
        if stop.load(Ordering::Relaxed) {
            return Err("stopped".into());
        }
        if Instant::now() > deadline {
            return Err(format!("{what} timed out"));
        }
        thread::sleep(Duration::from_millis(500));
    }
    Ok(())
}
/// `wait`, ended as well by what `trouble` says meanwhile, which is then the error.
fn wait_unless(
    stop: &AtomicBool,
    limit: Duration,
    what: &str,
    trouble: &mut dyn FnMut() -> Option<String>,
    done: &mut dyn FnMut() -> bool,
) -> Result<()> {
    let mut said = None;
    wait(stop, limit, what, || {
        said = trouble();
        said.is_some() || done()
    })?;
    said.map_or(Ok(()), Err)
}
/// How long each stage of a plan has to start, and then to load.
const LOAD: Duration = Duration::from_secs(900);
/// Why the stage whose daemon wrote `log` did not load, from its last start: the engine's words
/// where it refused, the file that is not the approved one, else what the engine last wrote before
/// it ended.
fn why_not_loaded(log: &str) -> Option<String> {
    let last = log.rfind("DAEMON_READY").map_or(log, |at| &log[at..]);
    let refused = last.lines().rev().find_map(|l| {
        l.strip_prefix("STAGE_ENGINE_REFUSED ")
            .or_else(|| l.strip_prefix("STAGE_MODEL_FILES: "))
    });
    let said = || {
        let said: Vec<&str> = last
            .lines()
            .filter_map(|l| l.strip_prefix("STAGE_ENGINE_SAID "))
            .collect();
        (!said.is_empty()).then(|| format!("the engine ended: {}", said.join(" / ")))
    };
    refused.map(str::to_owned).or_else(said)
}
fn stage_ready(dir: &Path) -> Result<bool> {
    let service = cli(dir, &["cluster", "service"]).unwrap_or_default();
    let service = service
        .strip_prefix("SERVICE: ")
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s.trim()).ok())
        .unwrap_or_default();
    let state = service["state"].as_str().unwrap_or_default();
    if state == "failed" {
        // (the engine's own words, where it refused, are the log's STAGE_ENGINE_REFUSED line;
        // the model files' check's, where a file is not the approved one, STAGE_MODEL_FILES's)
        let log = std::fs::read_to_string(dir.join("daemon.log")).unwrap_or_default();
        let why = why_not_loaded(&log)
            .or_else(|| service["error"].as_str().map(str::to_owned))
            .unwrap_or_default();
        // (the line is this machine's own, its engine's words escaped there; control characters
        // are escaped again in case, and it is cut short)
        let why: String = why
            .chars()
            .flat_map(|c| {
                if c.is_control() {
                    c.escape_debug().collect::<Vec<_>>()
                } else {
                    vec![c]
                }
            })
            .take(400)
            .collect();
        return Err(format!(
            "stage in {} did not load ({why}); see its daemon.log",
            dir.display()
        ));
    }
    Ok(state == "ready")
}

/// Makes the cluster that `coordinator` runs at `listen`, with this machine's own nodes in it (the
/// stages in `stages`, and `client` for its API), each with its permissions for the model
/// `manifest`: approved by running `up` here. The nodes, the client's last.
fn found(
    coordinator: &Path,
    listen: SocketAddr,
    stages: &[PathBuf],
    client: &Path,
    manifest: &Digest,
) -> Result<Vec<String>> {
    let node = |dir: &Path, role, scopes| (dir.into(), OwnNode { role, scopes });
    let stage = |dir: &PathBuf| node(dir, Role::Worker, vec![keys::of(manifest.clone())]);
    let client = node(client, Role::Controller, keys::client_scopes(manifest));
    let own = stages.iter().map(stage).chain([client]).collect();
    crate::cluster::found(coordinator, listen, own)
}
/// A one-time invitation (five minutes) for `dir`'s node, in the coordinator's directory.
fn invite(coordinator: &Path, role: &str, dir: &Path) -> Result<PathBuf> {
    let name = format!(
        "{}.json",
        dir.file_name().unwrap_or_default().to_string_lossy()
    );
    let invite = coordinator.join(&name);
    let _ = fs::remove_file(&invite);
    // (its file is there before it is good: only the coordinator's word says that it is)
    cli(
        coordinator,
        &["cluster", "invite", role, &invite.to_string_lossy()],
    )?;
    Ok(invite)
}
fn permit(coordinator: &Path, node: &str, manifest: &Digest, action: &str) -> Result<String> {
    permit_all(coordinator, node, [manifest], action)
}
/// ... of these models, and of none that it had before.
fn permit_all<'a>(
    coordinator: &Path,
    node: &str,
    models: impl IntoIterator<Item = &'a Digest>,
    action: &str,
) -> Result<String> {
    let scope = |model| serde_json::json!({"model": model, "action": action});
    let scopes: Vec<_> = models.into_iter().map(scope).collect();
    let scopes = write(coordinator, "scopes.json", &scopes)?;
    cli(
        coordinator,
        &["cluster", "permissions", node, &scopes.to_string_lossy()],
    )
}

/// Gives `plan` to every machine of the cluster, from the coordinator's daemon.
fn publish(coordinator: &Path, revision: u64, plan: &str) -> Result<()> {
    let file = write(
        coordinator,
        "plan.json",
        &starlings_security::Notice {
            revision: starlings_protocol::Decimal(revision),
            text: plan.into(),
        },
    )?;
    cli(
        coordinator,
        &["cluster", "publish-plan", &file.to_string_lossy()],
    )
    .map(drop)
}
/// The cluster's plan, a later revision than `held`, once the first machine has it: a process of
/// its own waits (it holds the worker's lock and stands in for its daemon), ended by a stop.
fn await_plan(worker: &Path, held: u64, stop: &AtomicBool) -> Result<(u64, PlanCode)> {
    let mut child = crate::app::this_program()?
        .args(["cluster", "await-plan", &held.to_string(), "--state-dir"])
        .arg(worker)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if stop.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("stopped".into());
        }
        thread::sleep(Duration::from_millis(200));
    };
    if !status.success() {
        let mut why = String::new();
        if let Some(mut said) = child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut said, &mut why);
        }
        return Err(format!("no plan from the first machine: {}", why.trim()));
    }
    kept_plan(worker)
}
/// The cluster's plan this worker holds, and its revision.
fn kept_plan(worker: &Path) -> Result<(u64, PlanCode)> {
    let notice = starlings_security::Notice::load(&private(worker)?)
        .map_err(|e| format!("the cluster's plan: {e:?}"))?
        .ok_or("the cluster's plan was not kept")?;
    Ok((notice.revision.0, plan_in(&notice.text)?))
}
/// Whether this worker's daemon was given a later plan than `revision`.
fn planned_again(worker: &Path, revision: u64) -> bool {
    private(worker)
        .ok()
        .and_then(|d| starlings_security::Notice::load(&d).ok().flatten())
        .is_some_and(|n| n.revision.0 > revision)
}
fn plan_in(text: &str) -> Result<PlanCode> {
    let plan: serde_json::Value =
        decode(text).map_err(|_| "the first machine sent no plan this glyd reads")?;
    // (a test's: members of the plan as another machine might have been told them)
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    let plan = {
        let mut plan = plan;
        if let Ok(changes) = std::env::var("STARLINGS_TEST_PLAN_CHANGE") {
            let changes: BTreeMap<String, serde_json::Value> =
                serde_json::from_str(&changes).map_err(|e| e.to_string())?;
            for (place, value) in changes {
                *plan
                    .pointer_mut(&place)
                    .ok_or("no such place in the plan")? = value;
            }
        }
        plan
    };
    serde_json::from_value(plan).map_err(|e| format!("the first machine's plan: {e}"))
}

/// The state directory, private. On a fresh machine its parents (`~/.local/state`) may not exist
/// yet: they are made private too, since a group-writable parent is refused.
/// A state directory that is refused leaves no folder this made behind it (one made under a
/// symlinked parent included): the parents it made are taken out again, deepest first, where
/// they are still empty.
fn state_root(state: &Path) -> Result<()> {
    // (the parents that are not there yet, deepest first)
    let made: Vec<&Path> = state
        .ancestors()
        .skip(1)
        .take_while(|p| !p.as_os_str().is_empty() && !p.exists())
        .collect();
    let undo = || {
        for p in &made {
            let _ = fs::remove_dir(p);
        }
    };
    if let Some(parent) = made.first() {
        let mut dirs = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut dirs, 0o700);
        if let Err(e) = dirs.recursive(true).create(parent) {
            undo();
            return Err(format!("{}: {e}", parent.display()));
        }
    }
    PrivateDir::ensure(state).map(|_| ()).map_err(|e| {
        undo();
        format!("{}: {e:?}", state.display())
    })
}

/// Another machine's stage, for the plan.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct Remote {
    host: IpAddr,
    engine: Digest,
}

/// A machine `up` started with (#200): its place (0: the first machine), its node, its GPU as it
/// reported it, and another machine's address and engine.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Machine {
    place: u32,
    node: String,
    member: Member,
    remote: Option<Remote>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct SavedUp {
    machines: u32,
    /// Each stage's layers, in stage order.
    ranges: Vec<[u32; 2]>,
    /// What the plan has each stage hold on its GPU, and the most it may take there (the GPU's
    /// free memory when it was planned).
    bytes: Vec<u64>,
    limits: Vec<u64>,
    /// Each stage's node, then the client's.
    nodes: Vec<String>,
    manifest: Digest,
    /// The other machines' stages (stages 1 on), none on one machine.
    peers: Vec<Remote>,
    context: u32,
    sessions: u32,
    drafts: u32,
    gpus: usize,
    host: IpAddr,
    /// The plan's level and form (absent in a record before levels: penguin as the engine chose).
    #[serde(default)]
    form: cluster_plan::Form,
    /// #200: every machine `up` started with, those of the plan and those lost; empty on one
    /// machine and in a record before it (then not planned again without a lost one).
    #[serde(default)]
    roster: Vec<Machine>,
    /// Each stage's machine, by its place in the roster (`PlanCode::places`).
    #[serde(default)]
    places: Vec<u32>,
    /// The plan's revision, as the workers hold it (`starlings_security::Notice`).
    #[serde(default)]
    revision: u64,
    /// #582: the place of the machine that coordinates (this one, whose record this is), and of
    /// all that hold the coordinator's part, with it, in order: none where there is no standby.
    #[serde(default)]
    me: u32,
    #[serde(default)]
    holders: Vec<u32>,
    /// The one standby of a record of 0.43's (`SavedUp::read`).
    #[serde(default, skip_serializing)]
    standby: Option<u32>,
    /// The level the operator named, which every later plan is at too.
    #[serde(default)]
    level: Option<String>,
    /// #200: `Options::most` and `Options::named` (absent in a record before them, whose sessions
    /// were named and never fewer).
    #[serde(default)]
    most: u32,
    #[serde(default)]
    named: bool,
    /// The name the cluster is announced under while one of its machines is missing; None: it is
    /// not (`--no-announce`, or a record of before it).
    #[serde(default)]
    announced: Option<String>,
    /// This machine is no longer where the others enrolled: each plan tells them where it is.
    #[serde(default)]
    moved: bool,
    /// #200: the slot of this model on each machine, by its place; empty: the first on every one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    slots: Vec<u32>,
    /// The model's name to a client (`PlanCode::name`).
    #[serde(default)]
    name: String,
}
impl SavedUp {
    fn read(saved: serde_json::Value) -> Result<Self> {
        let mut saved: Self = serde_json::from_value(saved)
            .map_err(|e| format!("invalid or older up.json; use a new --state-dir: {e}"))?;
        if let Some(standby) = saved.standby.take()
            && saved.holders.is_empty()
        {
            saved.holders = vec![saved.me, standby];
            saved.holders.sort_unstable();
        }
        Ok(saved)
    }
    /// The machines `named` hold the coordinator's part too from now on: whether that is new.
    fn add_holders(&mut self, named: &[u32]) -> Result<bool> {
        if named.is_empty() {
            return Ok(false);
        }
        // (the first machine is one of them, whichever coordinates now)
        let mut all = named.to_vec();
        all.extend([0, self.me]);
        all.sort_unstable();
        all.dedup();
        if let Some(left) = self.holders.iter().find(|h| !all.contains(h)) {
            return Err(format!(
                "machine {} holds a copy of the cluster's keys already, and stays a standby: name \
                 it with the others, or set the cluster up again without it in a new --state-dir",
                left + 1
            ));
        }
        if self.roster.is_empty() {
            return Err("the saved setup is too old for a standby; use a new --state-dir".into());
        }
        let new = all != self.holders;
        self.holders = all;
        Ok(new)
    }
    /// This machine is at `host` from now on: its coordinator listens there, and the next plan
    /// says it to the others.
    fn rehost(&mut self, state: &Path, host: IpAddr) -> Result<()> {
        let at = SocketAddr::from((host, coordinator_port(self.me as usize)));
        let coordinator = state.join("coordinator");
        cli(&coordinator, &["cluster", "listen", &at.to_string()])?;
        (self.host, self.moved) = (host, true);
        self.revision = self.revision.checked_add(1).ok_or("the plan's revision")?;
        write(state, "up.json", self).map(drop)
    }
    /// `o` of the setup saved: its workload, and its sessions as its plans go by them.
    fn workload(&self, o: &mut Options) {
        (o.context, o.drafts, o.machines) = (self.context, self.drafts, self.machines);
        self.held(o);
    }
    fn held(&self, o: &mut Options) {
        o.sessions = self.sessions;
        o.most = self.most.max(self.sessions);
        o.named = self.named || self.most == 0;
    }
    /// The machine of a stage, where it is not this one.
    fn remote(&self, stage: usize) -> Option<&Remote> {
        if self.roster.is_empty() {
            return self.peers.get(stage.checked_sub(1)?);
        }
        let place = *self.places.get(stage)? as usize;
        self.roster.get(place)?.remote.as_ref()
    }
    fn validate(&self, o: &Options, layers: u32, gpus: usize) -> Result<()> {
        let all = stages_of(o.machines);
        let stages = if self.places.is_empty() {
            all
        } else {
            self.places.len()
        };
        let roster = self.roster.is_empty()
            || (self.roster.len() == all
                && self.roster.iter().enumerate().all(|(k, m)| {
                    m.place as usize == k && m.remote.is_none() == (m.place == self.me)
                }));
        let holders = self.holders.is_empty()
            || (self.roster.len() == all
                && all > 2
                && self.holders.len() > 1
                && self.holders.contains(&self.me)
                && self.holders.is_sorted_by(|a, b| a < b)
                && self.holders.iter().all(|&p| (p as usize) < all));
        let nodes: std::collections::BTreeSet<_> = self.nodes.iter().collect();
        if self.machines != o.machines
            || self.manifest != o.model_files
            || o.level.as_ref().is_some_and(|l| *l != self.form.level)
            || (self.context, self.drafts) != (o.context, o.drafts)
            // (the sessions named are the setup's, or none are named)
            || (o.sessions != 0 && o.most == 0 && o.sessions != self.most.max(self.sessions))
            || !sessions_hold(self.sessions, self.most)
            || self.gpus != gpus
            || (self.machines == 1 && !self.host.is_loopback())
            || self.peers.len() != if o.machines == 1 { 0 } else { stages - 1 }
            || self.bytes.len() != stages
            || self.limits.len() != stages
            || self.nodes.len() != stages + 1
            || self.nodes.iter().any(String::is_empty)
            || nodes.len() != stages + 1
            || !roster
            || !holders
            || !(self.places.is_empty() || valid_places(&self.places, all))
        {
            return Err(
                "saved setup does not match this model, workload or devices; use a new --state-dir"
                    .into(),
            );
        }
        validate_ranges(&self.ranges, stages, layers)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedJoin {
    range: [u32; 2],
    index: u32,
    machines: u32,
    bytes: u64,
    limit: u64,
    host: IpAddr,
    context: u32,
    sessions: u32,
    /// `Options::most` (0 in a record before it: `sessions`).
    #[serde(default)]
    most: u32,
    drafts: u32,
    manifest: Digest,
    /// The plan's level and form (absent in a record before levels: penguin as the engine chose).
    #[serde(default)]
    form: cluster_plan::Form,
    /// What this stage keeps of a mixture's experts in this computer's memory (#194:
    /// `Form::kept` of its place in the plan); absent in a record before it, and where it keeps
    /// none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kept: Option<cluster_plan::Kept>,
    /// The cluster plan's digest (`plan_check`), reported back to the first machine (#1297).
    #[serde(default)]
    plan: Option<Digest>,
    /// Where this stage's requests connect (`StageRoute::reach`, #1310); absent in a record
    /// before it (then not tried).
    #[serde(default)]
    reach: Vec<SocketAddr>,
    /// The plan's revision (#200), and this machine's GPU as it reported it, which a later plan is
    /// checked against.
    #[serde(default)]
    revision: u64,
    #[serde(default)]
    member: Option<Member>,
    /// Where the cluster's coordinator can be (`PlanCode::coordinators`, #582).
    #[serde(default)]
    coordinators: Vec<SocketAddr>,
    /// The model's slot on this machine (`slot_port`).
    #[serde(default, skip_serializing_if = "is_first")]
    slot: u32,
    /// `PlanCode::name`.
    #[serde(default)]
    name: String,
}
fn is_first(slot: &u32) -> bool {
    *slot == 0
}

impl SavedJoin {
    /// Where the coordinator was last; `first`: where this machine enrolled.
    fn coordinator(&self, first: IpAddr) -> SocketAddr {
        let enrolled = SocketAddr::from((first, registry_port()));
        self.coordinators.first().copied().unwrap_or(enrolled)
    }
    /// Everywhere it is asked for: where the plan says, else where this machine enrolled.
    fn asked(&self, first: IpAddr) -> Vec<SocketAddr> {
        match self.coordinators.is_empty() {
            true => vec![self.coordinator(first)],
            false => self.coordinators.clone(),
        }
    }
    /// The coordinator was found at `at`: it is asked there first, until a plan says more.
    fn found(&mut self, at: SocketAddr) {
        self.coordinators.retain(|a| *a != at);
        self.coordinators.insert(0, at);
        self.coordinators
            .truncate(starlings_security::network::MAX_ROUTES);
    }
    /// `o` with this stage's sessions and form.
    fn held(&self, o: &Options) -> Options {
        Options {
            sessions: self.sessions,
            most: self.most.max(self.sessions),
            form: self.form.clone(),
            slot: self.slot,
            ..o.clone()
        }
    }
}

/// Whether a plan of `sessions` is one a setup of at most `most` can have (0: a record of before
/// `most`, whose sessions are both).
fn sessions_hold(sessions: u32, most: u32) -> bool {
    let limit = crate::pipeline::MAX_SESSIONS as u32;
    (1..=limit).contains(&sessions) && (most == 0 || (sessions..=limit).contains(&most))
}

/// The stages of `--machines N`: two on one machine, else one a machine.
fn stages_of(machines: u32) -> usize {
    machines.max(2) as usize
}

/// Ranges that cover the model's layers in order, one a stage, none empty.
fn validate_ranges(ranges: &[[u32; 2]], stages: usize, layers: u32) -> Result<()> {
    let ok = ranges.len() == stages
        && ranges.first().is_some_and(|r| r[0] == 0)
        && ranges.last().is_some_and(|r| r[1] == layers)
        && ranges.iter().all(|r| r[0] < r[1])
        && ranges.windows(2).all(|w| w[0][1] == w[1][0]);
    if !ok {
        return Err("saved split is outside this model; use a new --state-dir".into());
    }
    Ok(())
}

/// The plan's lines: its level, then a stage each: its machine, layers and what it holds of the
/// GPU's free.
/// What lossless means across machines (#1316), printed under a lossless level's plan.
fn lossless_words(form: &cluster_plan::Form) -> String {
    let chunk = form.chunk();
    // (#200: a Mac's stage adds up a product's terms in another order than an NVIDIA GPU's)
    if form.residual {
        return "  lossless weights: every stage holds the release's own. Macs and NVIDIA GPUs round \
                a sum's last bits otherwise, so an answer can part from one GPU's at a near tie; \
                the same question gives this cluster's same answer again"
            .to_owned();
    }
    let beside = if form.chunk == 0 {
        "one card's `glyd serve` reads a prompt in other chunks, and its greedy answer can part \
         from this one at a near tie"
    } else {
        "the chunk of the engine's own plan for this model, which one card's `glyd serve` reads \
         a prompt in"
    };
    format!(
        "  lossless: every stage holds the release's own weights, and the rows handed from stage \
         to stage are the bf16 rows one process holds there, so the answer is the whole model's \
         in one process at the cluster's prompt chunks of {chunk} tokens; {beside}"
    )
}
fn print_plan(plan: &cluster_plan::Plan, members: &[Member], places: &[String]) {
    println!("  level {} on every machine", plan.form.words());
    if plan.form.layout.starts_with("mma") {
        println!("{}", lossless_words(&plan.form));
    }
    println!("  {} session(s) at once", plan.sessions);
    for (k, range) in plan.ranges.iter().enumerate() {
        // (#200: what the plan gives a faster machine more layers by)
        let reads = match members[k].reads {
            0 => String::new(),
            mb => format!(", reads {} GB/s", (f64::from(mb) / 1000.0).round()),
        };
        let kept = plan
            .form
            .kept(k)
            .filter(|kept| kept.host_bytes > 0)
            .map_or(String::new(), |kept| {
                format!(
                    "; its experts, {}, in that machine's memory, {} of a layer's at once on the GPU",
                    gib(kept.host_bytes),
                    kept.places
                )
            });
        println!(
            "  stage {k} on {}: layers {}..{}, about {} of {} free ({}{reads}){kept}",
            places[k],
            range[0],
            range[1],
            gib(plan.bytes[k]),
            gib(members[k].free),
            members[k].gpu
        );
    }
}

/// What this machine's engine measures its GPU `gpu` to read its memory at, in MB a second
/// (`rangeworker --rate`, measured on the GPU's first use and kept by the engine); 0 where it does
/// not say, and the plan goes by the makers' figure or the memory alone (#200).
fn reads_at(o: &Options, gpu: usize) -> u32 {
    let mut command = Command::new(&o.engine);
    command
        .args(["rangeworker", "--rate"])
        .env_clear()
        .envs(engine_environment(o))
        .env("CUDA_VISIBLE_DEVICES", gpu.to_string())
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // (whether it may measure; where it keeps what it measured is in `engine_environment`)
    for name in ["PATH", "HOME", "GLYD_NO_PROBE"] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    let said = command.output().ok().map(|out| out.stdout);
    said.filter(|out| out.len() <= 4096)
        .and_then(|out| serde_json::from_slice::<serde_json::Value>(&out).ok())
        .and_then(|v| v["reads_gbs"].as_f64())
        .map_or(0, |gbs| (gbs * 1000.0).round() as u32)
        .min(cluster_plan::MAX_READS)
}

pub fn run(state: &Path, args: &[OsString]) -> Result<()> {
    leave::begin_anew(state)?;
    leave::ended(state, run_in(state, args))
}
fn run_in(state: &Path, args: &[OsString]) -> Result<()> {
    let o = Options::parse_in(args, Some(state))?;
    state_root(state)?;
    // (#582: another machine went on as the coordinator while this one was away)
    if state.join("join.json").exists() && !state.join("up.json").exists() {
        return follow_again(state, &state.join("stage0"), o);
    }
    coordinate(state, o, "stage0")
}
/// Coordinates the cluster of `state`, saved there or a new one; `first`: the name of this
/// machine's (first) stage's directory.
fn coordinate(state: &Path, mut o: Options, first: &str) -> Result<()> {
    let stages = stages_of(o.machines);
    let coordinator = &state.join("coordinator");
    let client = &state.join("client");
    let stage_dir = |k: usize| match k {
        0 => state.join(first),
        _ => state.join(format!("stage{k}")),
    };
    let many = o.machines > 1;
    let saved = read_json(&state.join("up.json"));
    let before = serde_json::from_value::<IpAddr>(saved["host"].clone());
    let host = match (many, o.host, before) {
        (false, ..) => IpAddr::V4(Ipv4Addr::LOCALHOST),
        (true, Some(host), _) => host,
        (true, None, Ok(host)) if own(host) => host,
        (true, None, _) => own_address()?,
    };
    if !state.join("up.json").exists() {
        let own = [0, 1].map(stage_dir);
        let own = [&own[..], std::slice::from_ref(client)].concat();
        match crate::cluster::clear_unfinished(coordinator, &own) {
            Ok(true) => println!(
                "The last start was cut short while it made the cluster's keys, before anything \
                 used them: they are made anew."
            ),
            Ok(false) => {}
            Err(why) => {
                return Err(format!(
                    "{} holds an unfinished setup ({why}): remove it to start over, or use a new \
                     --state-dir",
                    state.display()
                ));
            }
        }
    }
    if coordinator.exists() && saved["machines"] != o.machines {
        return Err(format!(
            "{} holds another or an unfinished setup: remove it to start over, or use a new \
             --state-dir",
            state.display()
        ));
    }
    let describe_dir = state.join("describe");
    let (layers, boundary, device) = model_of(&o, &describe_dir)?;
    let gpus = gpus_ready(&o, Some(&device))?;
    for g in &gpus {
        same_kind(g, &boundary, "this machine")?;
    }
    let manifest = o.model_files.clone();
    let environment = engine_environment(&o);
    let plan_dir = |name: &str| -> Result<PathBuf> {
        let dir = state.join(name);
        PrivateDir::ensure(&dir).map_err(|e| format!("{}: {e:?}", dir.display()))?;
        Ok(dir)
    };
    // This machine's GPUs for its stages: two on one machine (two GPUs, or halves of one), else
    // its first.
    let local_gpus: Vec<usize> = match (many, gpus.len()) {
        (true, _) => vec![0],
        (false, 1) => vec![0, 0],
        (false, _) => vec![0, 1],
    };

    let mut daemons = Daemons::default();
    let stop;
    let was_saved = !saved.is_null();
    // The plan, the nodes and the other machines.
    let (me, holders, level, announced, moved);
    let mut name = crate::api::words::name(&o.model);
    let (ranges, bytes, limits, nodes, remotes, form, roster, places, revision) = if was_saved {
        let mut saved = SavedUp::read(saved)?;
        saved.validate(&o, layers, gpus.len().min(2))?;
        if many && host != saved.host && saved.roster.is_empty() {
            return Err(format!(
                "this machine was at {}, and the saved setup is too old to go on at {host}; use a \
                 new --state-dir",
                saved.host
            ));
        }
        let named = saved.add_holders(&o.standbys)?;
        saved.held(&mut o);
        (me, level) = (saved.me, saved.level.clone());
        announced = saved.announced.take().filter(|_| o.announce);
        name = crate::api::words::told(&saved.name, &o.model);
        println!("Starlings, the saved setup:");
        summary(&o, Some(layers))?;
        for (k, range) in saved.ranges.iter().enumerate() {
            let place = match saved.remote(k) {
                Some(r) => r.host.to_string(),
                None => "this machine".into(),
            };
            println!("  stage {k} layers {}..{} on {place}", range[0], range[1]);
        }
        if !saved.places.is_empty() && saved.places.len() < stages {
            println!(
                "  planned for {} of {stages} machines: one that was lost serves again once it is back",
                saved.places.len()
            );
        }
        println!("  level {} on every machine", saved.form.words());
        println!("  {} session(s) at once", saved.sessions);
        if many && host != saved.host {
            println!(
                "  this machine was at {}, and is at {host} now: the others are told with the plan",
                saved.host
            );
        }
        if named {
            println!("  standby  {}", standby_words(&o.standbys));
        }
        confirm("Start the saved setup again?", o.yes)?;
        stop = stop_flag()?;
        saved.announced = announced.clone();
        if named {
            // (each machine hears with the plan where it can be coordinated from)
            saved.revision = saved.revision.checked_add(1).ok_or("the plan's revision")?;
            write(state, "up.json", &saved)?;
        }
        if many && host != saved.host {
            saved.rehost(state, host)?;
        }
        (moved, holders) = (saved.moved, saved.holders);
        (
            saved.ranges,
            saved.bytes,
            saved.limits,
            saved.nodes,
            saved.peers,
            saved.form,
            saved.roster,
            saved.places,
            saved.revision,
        )
    } else if !many {
        (me, holders, level) = (0, Vec::new(), o.level.clone());
        (announced, moved) = (None, false);
        let mut gpus = gpus.clone();
        for (gpu, member) in gpus.iter_mut().enumerate().take(2) {
            member.reads = reads_at(&o, gpu);
        }
        let members: Vec<Member> = match gpus[..] {
            [ref a] => {
                let half = Member {
                    total: a.total / 2,
                    free: a.free / 2,
                    ..a.clone()
                };
                vec![half.clone(), half]
            }
            [ref a, ref b, ..] => vec![a.clone(), b.clone()],
            [] => unreachable!(),
        };
        let plan = cluster_plan::plan(
            &o.engine,
            &environment,
            &o.model,
            o.level.as_deref(),
            &members,
            o.context,
            o.wanted(),
            layers,
            &plan_dir("plan")?,
        )?;
        o.take(&plan);
        check_form(&o, &describe_dir)?;
        println!("Starlings on this machine:");
        summary(&o, Some(layers))?;
        let places: Vec<String> = local_gpus.iter().map(|g| format!("GPU {g}")).collect();
        print_plan(&plan, &members, &places);
        confirm("Start?", o.yes)?;
        stop = stop_flag()?;
        let nodes = found(
            coordinator,
            SocketAddr::new(host, registry_port()),
            &[0, 1].map(stage_dir),
            client,
            &manifest,
        )?;
        daemons.start(coordinator, &[])?;
        let limits = members.iter().map(|m| m.free).collect();
        (
            plan.ranges,
            plan.bytes,
            limits,
            nodes,
            Vec::new(),
            plan.form,
            Vec::new(),
            Vec::new(),
            0,
        )
    } else {
        // Several machines: this one first; then the others as they come (`meet`), and the plan of
        // all of them.
        println!("Starlings on this machine, the first of {}:", o.machines);
        summary(&o, Some(layers))?;
        println!(
            "  cluster  on {} (this LAN); a machine joins it by a yes typed here",
            SocketAddr::new(host, registry_port())
        );
        (me, level) = (0, o.level.clone());
        holders = match o.standbys.is_empty() {
            true => Vec::new(),
            false => std::iter::once(0)
                .chain(o.standbys.iter().copied())
                .collect(),
        };
        let called = || o.cluster.clone().unwrap_or_else(crate::nearby::own_name);
        (announced, moved) = (o.announce.then(called), false);
        if !o.standbys.is_empty() {
            println!("  standby  {}", standby_words(&o.standbys));
        }
        if o.fits_one(&gpus[0], state) {
            return Err(cluster_plan::fits_one(&gpus[0].gpu));
        }
        confirm("Start the cluster?", o.yes)?;
        stop = stop_flag()?;
        println!("Making the cluster's keys and starting this machine's part...");
        let mut nodes = found(
            coordinator,
            SocketAddr::new(host, registry_port()),
            &[stage_dir(0)],
            client,
            &manifest,
        )?;
        // (until they have joined, a machine without the model's files takes them from here: #450.
        // It is not synced: a setup that a power cut ends before its plan is not gone on with)
        let gives = pass(
            coordinator,
            "files.json",
            &crate::model_take::Gives {
                listen: members_at((host, registry_port()).into()),
                model: o.model.clone(),
                manifest: manifest.clone(),
                assets: o.assets.clone(),
            },
        )?;
        daemons.start(coordinator, &["--files", &gives.to_string_lossy()])?;
        let me = Member {
            reads: reads_at(&o, 0),
            ..gpus[0].clone()
        };
        let release = engine_release(&o.engine)?;
        let forming = meet::Forming::new(
            &o,
            &me,
            (state, coordinator),
            host,
            release,
            &boundary,
            &stop,
        );
        let peers = forming.all()?;
        let members: Vec<Member> = std::iter::once(me)
            .chain(peers.iter().map(|p| p.member.clone()))
            .collect();
        let plan_members = members.clone();
        let plan = cluster_plan::plan(
            &o.engine,
            &environment,
            &o.model,
            o.level.as_deref(),
            &members,
            o.context,
            o.wanted(),
            layers,
            &plan_dir("plan")?,
        )?;
        o.take(&plan);
        check_form(&o, &describe_dir)?;
        let names: Vec<String> = std::iter::once(format!("this machine ({host})"))
            .chain(peers.iter().map(|p| p.host.to_string()))
            .collect();
        let hosts: Vec<IpAddr> = std::iter::once(host)
            .chain(peers.iter().map(|p| p.host))
            .collect();
        println!("The plan:");
        print_plan(&plan, &members, &names);
        println!(
            "  plan check {} (each machine shows it)",
            short(&plan_check(&plan.form, &plan.ranges, &hosts, &manifest)?)
        );
        let places: Vec<u32> = (0..stages as u32).collect();
        let coordinators: Vec<SocketAddr> = holders
            .iter()
            .map(|&p| (hosts[p as usize], coordinator_port(p as usize)).into())
            .collect();
        print_ports(&hosts, &places, o.most, &coordinators);
        // (#582: over the cluster's own channel, with the answer to each machine's heartbeat; the
        // coordinator keeps it over its restart below)
        let plan_text = encode(&PlanCode {
            nodes: std::iter::once(nodes[0].clone())
                .chain(peers.iter().map(|p| p.node.clone()))
                .collect(),
            hosts,
            members: plan_members,
            boundary: boundary.clone(),
            form: plan.form.clone(),
            ranges: plan.ranges.clone(),
            places: places.clone(),
            coordinators,
            sessions: o.sessions,
            most: o.most,
            slots: Vec::new(),
            name: name.clone(),
        })?;
        publish(coordinator, 1, &plan_text)?;
        // Their permissions take once they have joined.
        println!("Each machine gets this plan from here as it joins. Waiting for them to join...");
        for p in &peers {
            wait(
                &stop,
                Duration::from_secs(300),
                &format!("machine {} ({})'s join", p.index + 1, p.host),
                || permit(coordinator, &p.node, &manifest, "infer").is_ok(),
            )?;
        }
        let all = crate::model_take::bytes_of(&o.assets);
        for p in peers.iter().filter(|p| p.takes) {
            wait_taken(coordinator, p, all, &stop)?;
        }
        println!("Links:");
        let own = crate::model_take::own_links(&device["topology"]);
        println!(
            "  this machine ({host}): {}",
            crate::model_take::links_words(&own)
        );
        for p in &peers {
            say_links(coordinator, p, &stop);
        }
        // The invitations are spent.
        for k in 1..stages {
            let _ = fs::remove_file(state.join(meet::code_file(k)));
            let _ = fs::remove_file(coordinator.join(format!("stage{k}.json")));
        }
        let client_node = nodes.pop().ok_or("no client")?;
        nodes.extend(peers.iter().map(|p| p.node.clone()));
        nodes.push(client_node);
        let remotes: Vec<Remote> = peers
            .iter()
            .map(|p| Remote {
                host: p.host,
                engine: p.engine.clone(),
            })
            .collect();
        let limits = members.iter().map(|m| m.free).collect();
        let roster = members
            .into_iter()
            .enumerate()
            .map(|(k, member)| Machine {
                place: k as u32,
                node: nodes[k].clone(),
                member,
                remote: k.checked_sub(1).map(|i| remotes[i].clone()),
            })
            .collect();
        (
            plan.ranges,
            plan.bytes,
            limits,
            nodes,
            remotes,
            plan.form,
            roster,
            places,
            1,
        )
    };
    o.form = form;
    let cluster = Cluster {
        saved: SavedUp {
            machines: o.machines,
            ranges,
            bytes,
            limits,
            nodes,
            manifest,
            peers: remotes,
            context: o.context,
            sessions: o.sessions,
            most: o.most,
            named: o.named,
            drafts: o.drafts,
            gpus: gpus.len().min(2),
            host,
            form: o.form.clone(),
            roster,
            places: if places.is_empty() {
                (0..stages as u32).collect()
            } else {
                places
            },
            revision,
            me,
            holders,
            standby: None,
            level,
            announced,
            moved,
            slots: Vec::new(),
            name,
        },
        gpus: gpus.len().min(2),
        taken: BTreeMap::new(),
        o,
        environment,
        state: state.into(),
        layers,
        boundary,
        local: local_gpus
            .into_iter()
            .enumerate()
            .map(|(k, gpu)| (stage_dir(k), gpu))
            .collect(),
    };
    if !daemons.running.is_empty() {
        let config: serde_json::Value =
            crate::cluster::read(&private(coordinator)?, "config.json")?;
        let me = config["node"]
            .as_str()
            .ok_or("coordinator config has no node")?;
        permit(coordinator, me, &cluster.saved.manifest, "control")?;
        daemons.stop();
        write(state, "up.json", &cluster.saved)?;
    }

    let turn = Turn::Leads {
        cluster: Box::new(cluster),
        saved: was_saved,
        lost: None,
    };
    turns(turn, &mut daemons, &stop)
}
/// What this machine does in the cluster beside its stage, which can change where the cluster has
/// a standby (#582).
enum Turn {
    /// It coordinates: a setup that was `saved`, or one it goes on with in place of the machine
    /// that was `lost`.
    Leads {
        cluster: Box<Cluster>,
        saved: bool,
        lost: Option<usize>,
    },
    /// Another machine does.
    Follows {
        joined: Box<Joined>,
        saved: Box<SavedJoin>,
    },
}
/// Why a machine that coordinates does so no longer.
enum Led {
    Stopped,
    /// Another machine does.
    Follows,
    /// This machine is at another address now, and goes on there.
    Moved(IpAddr),
}
fn turns(mut turn: Turn, daemons: &mut Daemons, stop: &AtomicBool) -> Result<()> {
    loop {
        turn = match turn {
            Turn::Leads {
                mut cluster,
                saved,
                lost,
            } => {
                match cluster.lead(daemons, stop, saved, lost)? {
                    Led::Stopped => return Ok(()),
                    Led::Moved(host) => {
                        println!(
                            "MOVED: this machine was at {}, and is at {host} now. The cluster \
                             starts again there, and the others are told with the plan.",
                            cluster.saved.host
                        );
                        daemons.stop();
                        cluster.saved.rehost(&cluster.state, host)?;
                        turn = Turn::Leads {
                            cluster,
                            saved: true,
                            lost: None,
                        };
                        continue;
                    }
                    Led::Follows => (),
                }
                println!(
                    "Another machine coordinates the cluster now: this one serves what it plans, \
                     and stands by."
                );
                daemons.stop();
                let (joined, saved) = cluster.follows()?;
                Turn::Follows {
                    joined: Box::new(joined),
                    saved: Box::new(saved),
                }
            }
            Turn::Follows { mut joined, saved } => match joined.serve(*saved, daemons, stop)? {
                None => return Ok(()),
                Some((cluster, lost)) => Turn::Leads {
                    cluster: Box::new(cluster),
                    saved: true,
                    lost: Some(lost),
                },
            },
        };
    }
}

/// The cluster as the machine that coordinates runs it: what `up.json` keeps, and what the records of its
/// daemons are made of.
#[derive(Clone)]
struct Cluster {
    o: Options,
    environment: BTreeMap<String, String>,
    state: PathBuf,
    layers: u32,
    boundary: serde_json::Value,
    /// This machine's stages, each its worker's directory and its GPU: two on one machine, else
    /// one.
    local: Vec<(PathBuf, usize)>,
    /// This machine's GPUs, two at most (`SavedUp::gpus`).
    gpus: usize,
    /// What other models have booked of each machine, by its place (#200): not planned with.
    taken: BTreeMap<u32, u64>,
    saved: SavedUp,
}
/// The approved records of a plan: this machine's stages, the pipeline, and what every stage says
/// it serves (`plan_check`).
struct Records {
    locals: Vec<(PathBuf, StageRoute)>,
    pipeline: PipelineRoute,
    check: Digest,
}
impl Cluster {
    fn coordinator(&self) -> PathBuf {
        self.state.join("coordinator")
    }
    fn stages(&self) -> usize {
        self.saved.ranges.len()
    }
    fn remote(&self, stage: usize) -> Option<&Remote> {
        self.saved.remote(stage)
    }
    /// The port of a stage's control listener: its machine's place's, whatever layers it serves,
    /// so that a plan without a lost machine needs no other port let through.
    fn port(&self, stage: usize) -> u16 {
        slot_port(self.saved.places[stage] as usize, self.slot(stage))
    }
    fn slot(&self, stage: usize) -> u32 {
        let place = self.saved.places[stage] as usize;
        self.saved.slots.get(place).copied().unwrap_or(0)
    }
    /// The first of its data ports, likewise.
    fn data_port(&self, stage: usize) -> u16 {
        let place = self.saved.places[stage] as usize;
        data_port((place, self.slot(stage)), self.o.most)
    }
    fn place_of(&self, stage: usize) -> String {
        match self.remote(stage) {
            Some(r) => machine_words(self.saved.places[stage], r.host),
            None if self.o.machines > 1 => format!("this machine ({})", self.saved.host),
            None => "this machine".into(),
        }
    }
    fn hosts(&self) -> Vec<IpAddr> {
        if self.o.machines < 2 {
            return vec![self.saved.host];
        }
        (0..self.stages())
            .map(|k| self.remote(k).map_or(self.saved.host, |r| r.host))
            .collect()
    }
    /// Where the cluster's coordinator can be (#582): this machine's address for it and the
    /// others', in the order of their places; none where the cluster has no standby and this
    /// machine is where the others enrolled.
    fn coordinators(&self) -> Vec<SocketAddr> {
        let own = [self.saved.me];
        let places = match &self.saved.holders[..] {
            [] if !self.saved.moved => return Vec::new(),
            [] => &own[..],
            holders => holders,
        };
        places
            .iter()
            .map(|&p| {
                let machine = self.saved.roster.get(p as usize);
                let host = machine
                    .and_then(|m| m.remote.as_ref())
                    .map_or(self.saved.host, |r| r.host);
                (host, coordinator_port(p as usize)).into()
            })
            .collect()
    }
    /// The model's name to a client, on every machine.
    fn name(&self) -> String {
        crate::api::words::told(&self.saved.name, &self.o.model)
    }
    /// The plan as the other machines are given it (`PlanCode`).
    fn plan_text(&self) -> Result<String> {
        encode(&self.plan_code()?)
    }
    fn plan_code(&self) -> Result<PlanCode> {
        let stages = self.stages();
        Ok(PlanCode {
            nodes: self.saved.nodes[..stages].to_vec(),
            hosts: self.hosts(),
            members: (self.saved.places.iter().zip(&self.saved.limits))
                .map(|(&p, &free)| {
                    let member = self.saved.roster.get(p as usize)?.member.clone();
                    // (what the plan went by)
                    Some(Member { free, ..member })
                })
                .collect::<Option<_>>()
                .ok_or("no record of the machines' GPUs")?,
            boundary: self.boundary.clone(),
            form: self.saved.form.clone(),
            ranges: self.saved.ranges.clone(),
            places: self.saved.places.clone(),
            coordinators: self.coordinators(),
            sessions: self.saved.sessions,
            most: self.saved.most,
            slots: match self.saved.slots.is_empty() {
                true => Vec::new(),
                false => (0..stages).map(|k| self.slot(k)).collect(),
            },
            name: self.name(),
        })
    }
    /// #582: names the standbys, and gives them this setup, which one of them goes on with: each
    /// time the setup changes.
    fn hand_over(&self) -> Result<()> {
        if self.saved.holders.is_empty() {
            return Ok(());
        }
        let mut saved = self.saved.clone();
        let me = saved.me as usize;
        // (as another machine sees this one)
        saved.roster[me].remote = Some(Remote {
            host: saved.host,
            engine: program_sum(&self.o.engine)?,
        });
        let coordinator = &self.coordinator();
        let file = write(coordinator, "standby-words.json", &encode(&saved)?)?;
        let (file, node) = (file.to_string_lossy(), |place: usize| {
            saved.roster[place].node.as_str()
        });
        let mut args = vec!["cluster", "standby", node(me), &file];
        let others = saved.holders.iter().map(|&p| p as usize);
        args.extend(others.filter(|p| *p != me).map(node));
        cli(coordinator, &args)
            .map(drop)
            .map_err(|e| format!("no machine can stand by: {e}"))
    }
    /// This machine's stages, and the pipeline's plan template (filled for each request).
    fn records(&self) -> Result<Records> {
        let (o, saved, stages) = (&self.o, &self.saved, self.stages());
        let (ranges, bytes, nodes, layers) =
            (&saved.ranges, &saved.bytes, &saved.nodes, self.layers);
        let manifest = saved.manifest.clone();
        let coordinator = &self.coordinator();
        // (#1297: what every stage reports back before the first request)
        let check = plan_check(&saved.form, ranges, &self.hosts(), &manifest)?;
        let own: Vec<usize> = (0..stages).filter(|&k| self.remote(k).is_none()).collect();
        if own.len() != self.local.len() {
            return Err("this machine is not in the plan".into());
        }
        let mut locals: Vec<(PathBuf, StageRoute)> = Vec::new();
        for (&k, (dir, gpu)) in own.iter().zip(&self.local) {
            // (another model's first stage is on this machine or on any other: its place is one)
            let control = if k == 0 && self.slot(k) == 0 {
                IpAddr::V4(Ipv4Addr::LOCALHOST)
            } else {
                saved.host
            };
            let o = &Options {
                slot: self.slot(k),
                ..o.clone()
            };
            let (stage, described) = local_stage(
                o,
                layers,
                ranges[k],
                (saved.limits[k], bytes[k], saved.form.kept(k)),
                (control, saved.host, saved.places[k] as usize, *gpu),
                &self.state.join("describe"),
                Some(&check),
            )?;
            same_boundary(
                &self.boundary,
                &described,
                o.form.residual,
                ("the model", &format!("stage {k}")),
            )?;
            locals.push((dir.clone(), stage));
        }
        // (a stage that is not here has a remote: `own`)
        let local = |k: usize| own.iter().position(|&o| o == k).unwrap_or_default();
        let endpoints: Vec<PipelineStage> = (0..stages)
            .map(|k| match self.remote(k) {
                Some(r) => PipelineStage {
                    endpoint: (r.host, self.port(k)).into(),
                    data: (r.host, self.data_port(k)).into(),
                    more_data: (1..o.sessions as u16)
                        .map(|s| (r.host, self.data_port(k) + s).into())
                        .collect(),
                },
                None => {
                    let stage = &locals[local(k)].1;
                    PipelineStage {
                        endpoint: stage.listen,
                        data: stage.data_listen,
                        more_data: stage.more_data_listen.clone(),
                    }
                }
            })
            .collect();
        // (#1310: each stage here tries where its requests connect, the next stage's data
        // listeners)
        for (&k, (_, stage)) in own.iter().zip(&mut locals) {
            let next = &endpoints[(k + 1) % stages];
            stage.reach = std::iter::once(next.data)
                .chain(next.more_data.iter().copied())
                .collect();
        }
        let engines: Vec<Digest> = (0..stages)
            .map(|k| match self.remote(k) {
                Some(r) => r.engine.clone(),
                None => locals[local(k)].1.executable_sha256.clone(),
            })
            .collect();
        let config: serde_json::Value =
            crate::cluster::read(&private(coordinator)?, "config.json")?;
        let at = |seconds: i64| {
            (time::OffsetDateTime::now_utc() + time::Duration::seconds(seconds))
                .format(&time::format_description::well_known::Rfc3339)
                .map_err(|e| e.to_string())
        };
        let plan_stages: Vec<_> = ranges
            .iter()
            .enumerate()
            .map(|(i, range)| {
                serde_json::json!({
                    "index": i, "node_id": nodes[i], "device_id": "cuda:0",
                    "backend_id": "glyd-rangeworker", "backend_build_digest": engines[i],
                    "layer_start": range[0], "layer_end_exclusive": range[1],
                    "owns_embedding": i == 0, "owns_final_norm_and_head": i + 1 == stages,
                    "memory_pool_id": "cuda:0",
                    "resident_bytes": bytes[i].to_string(),
                    "state_budget_bytes": STATE_BUDGET.to_string(),
                    "scratch_budget_bytes": SCRATCH_BUDGET.to_string(),
                    "safety_reserve_bytes": SAFETY_RESERVE.to_string(),
                })
            })
            .collect();
        let mut plan: starlings_protocol::PlacementPlan = serde_json::from_value(serde_json::json!({
            "kind": "PlacementPlan", "protocol_version": 1, "fixture": false,
            "plan_id": uuid::Uuid::new_v4().to_string(), "plan_digest": "0".repeat(64),
            "cluster_id": config["cluster"], "authority_epoch": "1", "manifest_digest": manifest,
            "mode": "layer_pipeline", "model_layer_count": layers,
            "execution_profile": "glyd-range", "boundary_profile": "qwen35-residual-mlp-bf16",
            "context_limit": o.context, "max_sessions": 1, "stages": plan_stages,
            "created_at": at(0)?, "expires_at": at(60)?,
        }))
        .map_err(|e| format!("plan: {e}"))?;
        plan.plan_digest = starlings_protocol::canonical_digest(
            &serde_json::to_value(&plan).map_err(|e| e.to_string())?,
            "plan_digest",
        )
        .map_err(|e| format!("{e:?}"))?;
        // (a machine that answers the whole API asks its coordinator as the others do, its own too)
        let whole = crate::api::front::whole_api();
        let pipeline = PipelineRoute {
            version: Version,
            listen: coordinator_address().parse().map_err(|_| "chat address")?,
            members: (whole || stages > 1 && self.o.machines > 1).then(|| {
                let place = self.saved.me as usize;
                members_at((self.saved.host, coordinator_port(place)).into())
            }),
            plan,
            stages: endpoints,
            chunk_tokens: o.form.chunk(),
            max_output_tokens: o.max_output(),
            lifetime_ms: 60_000,
            // (#200: a request whose stage is lost goes on once every stage serves again: `up`
            // plans again without a lost machine, and a stage starts a stopped engine again)
            resume_seconds: crate::pipeline::RESUME_MOST,
            stop_tokens: stop_tokens(&o.model),
            // (only two stages draft: a middle one predicts its steps from the plan alone)
            draft_tokens: if stages > 2 { 0 } else { o.drafts() },
            // (#1297: the coordinator issues a stage only while its sample says this plan)
            stage_profiles: ranges
                .iter()
                .enumerate()
                .map(|(k, &r)| {
                    let form = &o.form;
                    crate::stage::plan_profiles(
                        &check,
                        r,
                        &form.layout,
                        form.fp8_coded,
                        form.kept(k),
                    )
                    .to_vec()
                })
                .collect(),
            front: whole
                .then(|| {
                    crate::api::words::held_to(&o.model, self.name(), &o.form.level, o.context)
                })
                .transpose()?,
        };
        Ok(Records {
            locals,
            pipeline,
            check,
        })
    }
    fn pipeline_launch(&self, pipeline: &PipelineRoute) -> Result<Vec<String>> {
        launch_args(
            &self.coordinator(),
            "--pipeline",
            pipeline,
            |d| pipeline.validate(d),
            &[
                "--ui",
                &ui_address(),
                "--ui-client",
                self.saved.nodes.last().ok_or("no client")?,
            ],
        )
    }
    /// This machine's stages, started (or started again with another plan).
    fn start_stages(&self, records: &Records, daemons: &mut Daemons) -> Result<()> {
        let o = &self.o;
        // (#1316: the stamps of the files just read, so that each stage's daemon, and the next
        // `up`, reads again only a file that changed)
        let seal = |dir: &Path| {
            crate::model_files::write_seal(dir, &o.model, &o.model_files, &o.seal, o.verify_files)
        };
        let _ = seal(&self.state);
        let mut coordinators = self.coordinators();
        if coordinators.is_empty() {
            let own = coordinator_port(self.saved.me as usize);
            coordinators.push((self.saved.host, own).into());
        }
        for (dir, stage) in &records.locals {
            seal(dir)?;
            let args = launch_args(dir, "--stage", stage, |d| stage.validate(d), &[])?;
            daemons.end(dir);
            if self.o.machines > 1 {
                set_routes(dir, &coordinators, self.saved.host)?;
            }
            daemons.replace(dir, &args)?;
        }
        Ok(())
    }
    fn opened(&self, what: String) -> String {
        if self.o.machines > 1 {
            let table: Vec<String> = ports(&self.hosts(), &self.saved.places, self.o.most)
                .into_iter()
                .map(|l| format!("\n  {l}"))
                .collect();
            format!(
                "{what}: every request would fail. Let it through (a firewall rule), then start \
                 again; each machine accepts:{}",
                table.concat()
            )
        } else {
            format!("{what}: every request would fail")
        }
    }
    /// Until every stage serves this plan and every path a request takes is open, or why not;
    /// `trouble` is asked meanwhile, and what it says ends the wait.
    fn ready(
        &self,
        records: &Records,
        stop: &AtomicBool,
        mut trouble: impl FnMut() -> Option<String>,
    ) -> Result<()> {
        let coordinator = &self.coordinator();
        let (stages, nodes, ranges) = (self.stages(), &self.saved.nodes, &self.saved.ranges);
        let endpoints = &records.pipeline.stages;
        let mut until = |limit: Duration, what: &str, done: &mut dyn FnMut() -> bool| {
            wait_unless(stop, limit, what, &mut trouble, done)
        };
        // #1316: this machine's path to each other machine's stage is tried as soon as that
        // stage's daemon has taken its ports, before any engine loads (a closed port was named
        // only after the loads, 128 s on the second run, and minutes for a larger release).
        for (k, stage) in endpoints.iter().enumerate() {
            if self.remote(k).is_none() {
                continue;
            }
            let endpoint = stage.endpoint;
            // (its daemon first: it runs, and takes its ports, once its join has the plan and its
            // operator's yes; then REACH_WAIT for the path)
            let place = self.place_of(k);
            let mut awaited = Awaited::default();
            let mut look = Instant::now() + AWAITED_AFTER;
            until(LOAD, &format!("{place}'s stage to start"), &mut || {
                if !sample_of(coordinator, &nodes[k]).is_null() {
                    return true;
                }
                if Instant::now() >= look {
                    let seen = standing(coordinator).and_then(|v| v.get(&nodes[k])?.presence);
                    if let Some(words) = awaited.words(&place, seen.as_ref()) {
                        println!("{words}");
                    }
                    look = Instant::now() + AWAITED_AFTER;
                }
                false
            })?;
            // (its ports are taken as its daemon starts: a place that refuses is tried again, one
            // that does not answer at all is named at once)
            reach(stop, REACH_WAIT, || probe(endpoint)).map_err(|_| {
                self.opened(format!(
                    "this machine ({}) cannot reach {} at {endpoint} (TCP {}, where stage {k} \
                     takes this machine's requests)",
                    self.saved.host,
                    self.place_of(k),
                    endpoint.port()
                ))
            })?;
        }
        println!("Loading the model...");
        for (dir, _) in &records.locals {
            let mut failed = None;
            until(LOAD, "loading", &mut || {
                stage_ready(dir).unwrap_or_else(|e| {
                    failed = Some(e);
                    true
                })
            })?;
            if let Some(error) = failed {
                return Err(error);
            }
        }
        if !self.saved.peers.is_empty() {
            println!("Waiting for the other machines' stages...");
        }
        // The coordinator issues a request's stages only once their samples say ready; a stage
        // that failed to load is named (its own machine says why).
        for (k, node) in nodes[..stages].iter().enumerate() {
            let mut failed = false;
            let place = self.place_of(k);
            let mut sample = serde_json::Value::Null;
            until(
                LOAD,
                &format!("stage {k}'s ready sample from {place}"),
                &mut || {
                    sample = sample_of(coordinator, node);
                    failed = sample["state"] == "failed";
                    failed || (sample["state"] == "ready" && self.is_of_plan(k, &sample, records))
                },
            )?;
            if failed {
                return Err(format!(
                    "stage {k} (layers {}..{}) did not load on {place}: its `glyd cluster join` \
                     says why",
                    ranges[k][0], ranges[k][1]
                ));
            }
            // (#1297: each stage says it serves this plan, over the cluster's own channel, or `up`
            // refuses with both named; the coordinator holds the same words on every request.
            // They are the stage's own word: an honest stage given another plan, or an older one
            // without them, is caught; one that says what it does not run is not.)
            let form = &self.o.form;
            same_plan(
                &sample,
                (&records.check, ranges[k], form, form.kept(k)),
                &place,
            )?;
        }
        // (#1310) Every path a request takes is tried before READY, and one that is closed is
        // named: this machine's requests to each other machine's stage, and each stage's
        // connection to the next (the last stage's to the first, which a firewall closed on the
        // first run over two machines: both said READY, and every request failed).
        for (k, node) in nodes[..stages].iter().enumerate() {
            let next = (k + 1) % stages;
            // (a stage given no places to try says nothing)
            until(REACH_WAIT, "", &mut || {
                reached(&sample_of(coordinator, node)).unwrap_or(true)
            })
            .map_err(|e| {
                if !e.ends_with(" timed out") {
                    return e;
                }
                let at = &endpoints[next];
                let places: Vec<String> = std::iter::once(at.data)
                    .chain(at.more_data.iter().copied())
                    .map(|a| a.to_string())
                    .collect();
                self.opened(format!(
                    "{} cannot reach {} at {} (TCP {}, where stage {next} takes the data of stage \
                     {k})",
                    self.place_of(k),
                    self.place_of(next),
                    places.join(", "),
                    port_words(self.data_port(next), self.o.sessions)
                ))
            })?;
        }
        // (#1297) Every stage at once, as the coordinator issues a request: each restarted
        // worker's first heartbeat starts a new registry epoch (one each six seconds), which
        // withdraws every other stage's standing until its next heartbeat. Seen one at a time,
        // the stages seen first could be withdrawn by a later one's restart, and the first
        // request then failed (a saved restart of three machines, now and then). So READY waits
        // for one view in which the registry would schedule every stage.
        let mut waiting = Vec::new();
        until(
            LOAD,
            "every stage's standing in one view of the registry",
            &mut || {
                let view = standing(coordinator).unwrap_or_default();
                waiting = (0..stages)
                    .filter(|&k| !view.get(&nodes[k]).is_some_and(|s| s.schedulable))
                    .collect();
                waiting.is_empty()
            },
        )
        .map_err(|e| format!("{e} (stages {waiting:?} not schedulable)"))
    }
    /// Whether a ready sample is of this plan, or of one before it whose stage has yet to be
    /// replaced: a stage of an earlier plan is waited for only where this is a later one (#200).
    fn is_of_plan(&self, k: usize, sample: &serde_json::Value, records: &Records) -> bool {
        self.saved.revision <= 1
            || same_plan(
                sample,
                (
                    &records.check,
                    self.saved.ranges[k],
                    &self.o.form,
                    self.o.form.kept(k),
                ),
                "",
            )
            .is_ok()
    }
    /// Whether stage `k` says that it is loaded, for this plan (#200). That its machine is heard is
    /// not enough: its program may have begun anew. A new registry epoch withdraws every stage's
    /// word until its next heartbeat (#1297), so where there is none it is asked for again `until`
    /// then. That is one time for all the machines of a look: seven that say nothing, each waited
    /// for by itself, would take longer than a machine that is gone is waited for.
    fn loaded(&self, k: usize, until: Instant, stop: &AtomicBool) -> bool {
        let (saved, form) = (&self.saved, &self.o.form);
        let mut sample = serde_json::Value::Null;
        let left = until.saturating_duration_since(Instant::now());
        let said = wait(stop, left, "a stage's sample", || {
            sample = sample_of(&self.coordinator(), &saved.nodes[k]);
            !sample.is_null()
        });
        if said.is_err() {
            // (at a stop nothing is planned any more)
            return stop.load(Ordering::Relaxed);
        }
        plan_check(&saved.form, &saved.ranges, &self.hosts(), &saved.manifest)
            .is_ok_and(|check| says_loaded(&sample, (&check, saved.ranges[k], form, form.kept(k))))
    }
    /// Whether a machine of the plan does not answer now, or is no longer where the plan has it.
    fn missing(&self) -> bool {
        !self.saved.roster.is_empty()
            && (!own(self.saved.host)
                || standing(&self.coordinator()).is_some_and(|view| {
                    let mut plan = self.saved.nodes[..self.stages()].iter();
                    !self.moved(&view).is_empty()
                        || plan.any(|n| {
                            let there = view.get(n).and_then(|s| s.presence);
                            there.is_none_or(|p| p.state != PresenceState::Here)
                        })
                }))
    }
    /// The machines that are here and say that they are at another address than the plans have,
    /// each by its place in the roster with that address. (One on the loopback interface is there
    /// for its own computer alone.)
    fn moved(&self, view: &BTreeMap<String, Standing>) -> Vec<(usize, IpAddr)> {
        let machines = self.saved.roster.iter().enumerate();
        machines
            .filter_map(|(m, machine)| {
                let (seen, remote) = (view.get(&machine.node)?, machine.remote.as_ref()?);
                let at = seen.at.filter(|at| {
                    *at != remote.host && at.is_loopback() == self.saved.host.is_loopback()
                })?;
                let here = seen.presence.is_some_and(|p| p.why.is_none());
                here.then_some((m, at))
            })
            .collect()
    }
    /// The machines of `moved` where they are now: each plan from the next one on has them there.
    fn moves(&mut self, moved: &[(usize, IpAddr)]) -> Result<()> {
        for &(m, at) in moved {
            if let Some(remote) = &mut self.saved.roster[m].remote {
                println!(
                    "MOVED: machine {} was at {}, and is at {at} now.",
                    m + 1,
                    remote.host
                );
                remote.host = at;
            }
        }
        self.saved.peers = (0..self.stages())
            .filter_map(|k| self.saved.remote(k).cloned())
            .collect();
        write(&self.state, "up.json", &self.saved).map(drop)
    }
    /// The plan as it is, under the next revision, with this machine's records of it.
    fn again(&self) -> Result<(Self, Records)> {
        let mut next = self.clone();
        next.saved.revision += 1;
        let records = next.records()?;
        Ok((next, records))
    }
    /// A new key for API clients on this machine (the UI holds its own), in a file of the owner's
    /// alone. `keep_key` keeps it good.
    fn new_key(&self) -> Result<()> {
        let client = self.saved.nodes.last().ok_or("no client")?;
        keys::own(&self.coordinator(), client, &self.saved.manifest)
    }
    /// The file the key is in.
    fn key_file(&self) -> PathBuf {
        let name = match crate::api::front::whole_api() {
            true => "api-key",
            false => "token.json",
        };
        self.coordinator().join(name)
    }
    /// Makes the key good for another hour, each time a third of it is over.
    fn keep_key(&self, key: &mut Key) {
        let now = SystemTime::now();
        if !key.due(now) {
            return;
        }
        let coordinator = &self.coordinator();
        let token = coordinator.join("token.json");
        let renewed = cli(
            coordinator,
            &[
                "cluster",
                "renew-token",
                &token.to_string_lossy(),
                &key_seconds().to_string(),
            ],
        );
        let file = self.key_file();
        match key.after(renewed.err().as_deref(), now) {
            After::Good => {}
            After::Again => match self.new_key() {
                Ok(()) => {
                    *key = Key::new(now);
                    println!(
                        "The API's key ended while this computer slept: a new one is in {}",
                        file.display()
                    );
                }
                Err(e) => println!("The API's key has ended, and there is no new one: {e}"),
            },
            After::Taken => println!(
                "The API's key was taken back, and it is not renewed. `up` writes a new one to {} \
                 when it starts.",
                file.display()
            ),
        }
    }
    /// Said once, when the cluster first serves: where, and the key.
    fn announce(&self) -> Result<()> {
        self.new_key()?;
        let coordinator = &self.coordinator();
        println!("READY: open {}", ui_link(coordinator));
        if crate::api::front::whole_api() {
            println!(
                "  API: http://{}/v1 (OpenAI's and Anthropic's; Ollama's at /api), model {}",
                chat_address(),
                self.name()
            );
            println!(
                "  its key (good while the cluster runs here): {}",
                self.key_file().display()
            );
        } else {
            println!(
                "  API: http://{}/v1/chat/completions, model {}",
                chat_address(),
                self.saved.manifest
            );
            println!(
                "  bearer token for the API (good while the cluster runs here): {}",
                self.key_file().display()
            );
        }
        if keys::wide(coordinator)? {
            println!(
                "  the key is for every model this cluster runs, now and later; `{}` makes one \
                 for a single model, which is the one to give to others",
                crate::app::typed("key MODEL")
            );
        }
        println!("Ctrl-C stops everything.");
        Ok(())
    }
    /// The machines of the plan, by their places in the roster.
    fn serving(&self) -> Vec<usize> {
        self.saved.places.iter().map(|&p| p as usize).collect()
    }
    /// The plan of the machines `set` (places in the roster), with this machine's records of it;
    /// nothing is changed yet.
    fn planned_for(&self, set: &[usize]) -> Result<(Self, Records)> {
        let machines: Vec<Machine> = set.iter().map(|&m| self.saved.roster[m].clone()).collect();
        let left = |m: &Machine| {
            let taken = self.taken.get(&m.place).copied().unwrap_or(0);
            Member {
                free: m.member.free.saturating_sub(taken),
                ..m.member.clone()
            }
        };
        let members: Vec<Member> = machines.iter().map(left).collect();
        let mut next = self.clone();
        let plan = |sessions| {
            cluster_plan::plan(
                &next.o.engine,
                &next.environment,
                &next.o.model,
                next.o.level.as_deref(),
                &members,
                next.o.context,
                sessions,
                next.layers,
                &next.state.join("plan"),
            )
        };
        // (the machines left hold fewer sessions where they do not hold all: the requests past
        // them wait their turn)
        let plan = match next.o.wanted() {
            named @ cluster_plan::Sessions::Exactly(most) => {
                plan(named).or_else(|_| plan(cluster_plan::Sessions::UpTo(most)))?
            }
            most => plan(most)?,
        };
        next.o.take(&plan);
        check_form(&next.o, &next.state.join("describe"))?;
        let client = next.saved.nodes.pop().ok_or("no client")?;
        next.saved.nodes = machines
            .iter()
            .map(|m| m.node.clone())
            .chain([client])
            .collect();
        next.saved.peers = machines.iter().filter_map(|m| m.remote.clone()).collect();
        next.saved.places = machines.iter().map(|m| m.place).collect();
        next.saved.limits = members.iter().map(|m| m.free).collect();
        next.saved.ranges = plan.ranges.clone();
        next.saved.bytes = plan.bytes.clone();
        next.saved.sessions = plan.sessions;
        next.saved.form = plan.form.clone();
        next.saved.revision += 1;
        let records = next.records()?;
        println!("The plan:");
        let places: Vec<String> = (0..next.stages()).map(|k| next.place_of(k)).collect();
        print_plan(&plan, &members, &places);
        Ok((next, records))
    }
    /// This plan in place of the one before it: kept, given to every machine, and served by the
    /// coordinator from the next request on (it is not started again, nor is its API or web UI).
    fn adopt(&self, records: &Records, daemons: &mut Daemons, stop: &AtomicBool) -> Result<()> {
        let coordinator = &self.coordinator();
        write(&self.state, "up.json", &self.saved)?;
        let text = self.plan_text()?;
        let args = self.pipeline_launch(&records.pipeline)?;
        daemons.relaunch(coordinator, args.clone());
        let mut error = String::new();
        wait(stop, Duration::from_secs(60), "the coordinator", || {
            publish(coordinator, self.saved.revision, &text)
                .and_then(|()| {
                    cli(
                        coordinator,
                        &["cluster", "pipeline", &args[1], &args[2], &args[3]],
                    )
                })
                .map_err(|e| error = e)
                .is_ok()
        })
        .map_err(|e| format!("{e}: {error}"))?;
        if let Err(e) = self.hand_over() {
            println!("{e}");
        }
        self.start_stages(records, daemons)
    }
    /// #582: whether another machine coordinates now: this machine's worker was given a plan that
    /// is not this coordinator's.
    fn replaced(&self) -> bool {
        !self.saved.holders.is_empty() && planned_again(&self.local[0].0, self.saved.revision)
    }
    /// Coordinates until a stop, or until another machine does, or this one has another address.
    fn lead(
        &mut self,
        daemons: &mut Daemons,
        stop: &AtomicBool,
        saved: bool,
        lost: Option<usize>,
    ) -> Result<Led> {
        let coordinator = &self.coordinator();
        // (#582: this machine goes on in the place of the one that is lost: the plan is of the
        // others, before anything is served)
        if let Some(lost) = lost {
            let mut set = self.serving();
            set.push(self.saved.me as usize);
            set.sort_unstable();
            set.dedup();
            set.retain(|&m| m != lost);
            println!("PLANNING AGAIN with {}.", self.words(&set));
            match self.planned_for(&set) {
                Ok((planned, _)) => {
                    *self = planned;
                    write(&self.state, "up.json", &self.saved)?;
                }
                Err(e) => println!("{}", no_plan(&e)),
            }
        }
        let records = self.records()?;
        // The approved launches: each daemon gets exactly the record built above.
        let args = self.pipeline_launch(&records.pipeline)?;
        daemons.replace(coordinator, &args)?;
        // (a plan this machine saved but had not given to its workers yet, #200)
        if saved && !self.saved.roster.is_empty() {
            let _ = publish(coordinator, self.saved.revision, &self.plan_text()?);
        }
        self.hand_over()?;
        self.start_stages(&records, daemons)?;
        let mut roll = Roll::new(Instant::now());
        let mut calls = Calls::new(&self.saved);
        let done = self.settled(&records, stop, &mut calls, lost.is_some(), &mut || ());
        // (the API listens before its address is said, and until the end of `watch`, which has it too)
        let _here = match done {
            Ok(()) => {
                let here = self.front();
                self.announce()?;
                here
            }
            Err(_) if stop.load(Ordering::Relaxed) && lost.is_some() => return Ok(Led::Stopped),
            Err(_) if self.replaced() => return Ok(Led::Follows),
            // (#200: started again with a machine missing: the ones that are here are planned with)
            Err(e)
                if lost.is_some() || (saved && !stop.load(Ordering::Relaxed) && self.missing()) =>
            {
                println!("NOT READY: {e}");
                return self.watch(daemons, stop, false, (&mut roll, &mut calls));
            }
            Err(e) => return Err(e),
        };
        self.watch(daemons, stop, true, (&mut roll, &mut calls))
    }
    fn other(&self) -> Option<String> {
        self.replaced()
            .then(|| "another machine coordinates the cluster".into())
    }
    /// `ready`, with what else is seen to `meanwhile`, given up where a machine of the plan has another address or, where it `replans`,
    /// is lost meanwhile (it is planned without in its turn), or where another machine
    /// coordinates. While one is missing, the cluster is announced to it.
    fn settled(
        &self,
        records: &Records,
        stop: &AtomicBool,
        calls: &mut Calls,
        replans: bool,
        meanwhile: &mut dyn FnMut(),
    ) -> Result<()> {
        let mut asked = Instant::now();
        self.ready(records, stop, || {
            meanwhile();
            if asked.elapsed() < HEALTH_EVERY {
                return None;
            }
            asked = Instant::now();
            if let Some(other) = self.other() {
                return Some(other);
            }
            let view = standing(&self.coordinator())?;
            let seen = self.seen(&view);
            calls.keep(&seen);
            if !own(self.saved.host) {
                return Some(format!("this machine is no longer at {}", self.saved.host));
            }
            if let Some((m, at)) = self.moved(&view).first() {
                return Some(format!("machine {} is at {at} now", m + 1));
            }
            if !replans {
                return None;
            }
            let one = gone_while_it_loads(&self.serving(), &seen)?;
            let why = seen[one].as_ref().map(away_words).unwrap_or_default();
            Some(format!("machine {} stopped answering: {why}", one + 1))
        })
    }
    /// The machines of the roster as `view` has them. This one is here, whatever its own worker's
    /// daemon does (it is not, while `up` itself starts it again).
    fn seen(&self, view: &BTreeMap<String, Standing>) -> Vec<Option<Presence>> {
        let me = self.saved.me as usize;
        let here = Presence {
            state: PresenceState::Here,
            why: None,
            away_ms: starlings_protocol::Decimal(0),
            steady_ms: starlings_protocol::Decimal(u64::MAX),
            split: false,
        };
        let one = |(m, machine): (usize, &Machine)| match m == me {
            true => Some(here),
            false => view.get(&machine.node)?.presence,
        };
        self.saved.roster.iter().enumerate().map(one).collect()
    }
    /// The machines of `set` as they are named to the operator.
    fn words(&self, set: &[usize]) -> String {
        let words: Vec<String> = set
            .iter()
            .map(|&m| match &self.saved.roster[m].remote {
                Some(r) => machine_words(m as u32, r.host),
                None => "this machine".into(),
            })
            .collect();
        words.join(", ")
    }
    /// This machine as one of the cluster's others, now that another coordinates (#582), kept for
    /// its next start.
    fn follows(&self) -> Result<(Joined, SavedJoin)> {
        let saved = &self.saved;
        let at = (0..self.stages())
            .find(|&k| self.remote(k).is_none())
            .ok_or("this machine is not in the plan")?;
        // (an earlier coordinator's: the one that acts now gives its own)
        let _ = fs::remove_file(self.local[0].0.join(crate::cluster::COPY_FILE));
        let joined = self.part()?;
        let stage = SavedJoin {
            range: saved.ranges[at],
            index: saved.me,
            machines: saved.machines,
            bytes: saved.bytes[at],
            limit: saved.limits[at],
            host: saved.host,
            context: saved.context,
            sessions: saved.sessions,
            most: saved.most,
            drafts: saved.drafts,
            manifest: saved.manifest.clone(),
            form: saved.form.clone(),
            kept: saved.form.kept(at),
            plan: None,
            reach: Vec::new(),
            revision: saved.revision,
            member: joined.member.clone(),
            coordinators: self.coordinators(),
            slot: 0,
            name: self.saved.name.clone(),
        };
        write(&self.state, "join.json", &stage)?;
        fs::remove_file(self.state.join("up.json")).map_err(|e| e.to_string())?;
        Ok((joined, stage))
    }
    /// This machine as one among the cluster's.
    fn part(&self) -> Result<Joined> {
        let saved = &self.saved;
        let worker = &self.local[0].0;
        let me = &saved.roster[saved.me as usize];
        Ok(Joined {
            node: me.node.clone(),
            host: saved.host,
            first: first_of(worker)?,
            index: saved.me,
            member: Some(me.member.clone()),
            environment: self.environment.clone(),
            state: self.state.clone(),
            worker: worker.clone(),
            o: self.o.clone(),
            layers: self.layers,
            boundary: self.boundary.clone(),
            gpus: self.gpus,
        })
    }
    /// The cluster's whole API on this machine, asked of its own coordinator until what is
    /// returned is dropped; nothing where the coordinator answers it itself.
    fn front(&self) -> Option<crate::api::front::Places> {
        if !crate::api::front::whole_api() {
            return None;
        }
        let here = coordinator_port(self.saved.me as usize);
        let site = crate::api::front::Site {
            worker: &self.local.first()?.0,
            dir: &self.o.model,
            name: self.name(),
            model: &self.saved.manifest,
            context: self.o.context,
            responses: self.o.responses,
            listen: chat_address().parse().ok()?,
        };
        let places = vec![members_at((self.saved.host, here).into())];
        crate::api::front::open(&site, places)
            .inspect_err(|e| println!("The cluster's API is not on this machine: {e}"))
            .ok()
    }
    /// (#200) While the cluster serves: its daemons are kept running, each stage's standing is
    /// said as it changes, and where a machine is lost the ones left are planned again.
    fn watch(
        &mut self,
        daemons: &mut Daemons,
        stop: &AtomicBool,
        ready: bool,
        (roll, calls): (&mut Roll, &mut Calls),
    ) -> Result<Led> {
        let coordinator = self.coordinator();
        let _here = self.front();
        let (mut announced, mut serves) = (ready, ready);
        // (`announce` wrote it a moment ago)
        let mut key = Key::new(SystemTime::now());
        let mut others = keys::Others::default();
        let mut health = Health::new(self.stages());
        let mut told = std::collections::BTreeSet::new();
        let (mut holds, mut split) = (false, false);
        // (the plan has a machine where it is no longer; when each last moved; for how many looks
        // this one has not had its address)
        let (mut stale, mut moves, mut away) = (false, BTreeMap::new(), 0);
        let mut beside = beside::Beside::new(self);
        loop {
            beside.serves = serves;
            let next = Instant::now() + HEALTH_EVERY;
            let due = || {
                beside.tick(self);
                Instant::now() >= next
            };
            if !daemons.supervise(stop, due)? {
                return Ok(Led::Stopped);
            }
            if self.replaced() {
                return Ok(Led::Follows);
            }
            away = match own(self.saved.host) {
                true => 0,
                false => away + 1,
            };
            if away > 1
                && !self.saved.roster.is_empty()
                && let Ok(host) = own_address()
            {
                return Ok(Led::Moved(host));
            }
            // (a view that could not be read says nothing of the stages: the next one does)
            let Some(view) = standing(&coordinator) else {
                continue;
            };
            let now = Instant::now();
            let up: Vec<bool> = self.saved.nodes[..self.stages()]
                .iter()
                .map(|n| view.get(n).is_some_and(|s| s.schedulable))
                .collect();
            let seen = self.seen(&view);
            calls.keep(&seen);
            let serving = self.serving();
            let places: Vec<String> = (0..self.stages())
                .map(|k| {
                    let [a, b] = self.saved.ranges[k];
                    let away = serving
                        .get(k)
                        .and_then(|&m| seen.get(m)?.as_ref())
                        .filter(|p| p.state != PresenceState::Here)
                        .map(|p| format!(" ({})", away_words(p)));
                    let away = away.unwrap_or_default();
                    format!("{}, layers {a}..{b}{away}", self.place_of(k))
                })
                .collect();
            let left = |m: usize| {
                let seen = seen.get(m).and_then(Option::as_ref);
                seen.is_some_and(|p| p.why == Some(Why::Out))
            };
            for m in (0..seen.len()).filter(|&m| left(m)) {
                let node = &self.saved.roster[m].node;
                if told.insert(node.clone()) {
                    let alone = match self.saved.roster.len() {
                        2 => {
                            " Alone this machine does not serve the model: Ctrl-C stops it, and \
                             `up` with a new --state-dir starts another cluster."
                        }
                        _ => "",
                    };
                    println!(
                        "LEFT: {} left the cluster.{alone} To take it out here as well, run on \
                         this machine:\n  {}{}",
                        self.words(&[m]),
                        leave::revoke(node),
                        leave::place(&self.state)
                    );
                }
            }
            health.left = serving.iter().map(|&m| left(m)).collect();
            for line in health.heard(&up, &places, now) {
                println!("{line}");
            }
            if !serves && up.iter().all(|&u| u) {
                serves = true;
                if announced {
                    println!("READY again.");
                } else {
                    self.announce()?;
                    key = Key::new(SystemTime::now());
                    announced = true;
                }
            }
            if announced {
                self.keep_key(&mut key);
                others.keep(&coordinator);
            }
            let cut = seen.iter().flatten().any(|p| p.split);
            if cut && !split {
                println!(
                    "HOLDING: the network does not reach half of the machines or more, which is \
                     rather the network than the machines. Their layers stay where they are for \
                     three minutes; then the machines left are planned again."
                );
            }
            split = cut;
            // (one that moves again and again is followed once in a while)
            let mut moved = self.moved(&view);
            moved.retain(|(m, _)| {
                let last = moves.get(m).copied();
                last.is_none_or(|t| now.saturating_duration_since(t) >= paced(BACK_AFTER))
            });
            if !moved.is_empty() {
                self.moves(&moved)?;
                stale |= moved.iter().any(|(m, _)| serving.contains(m));
                moves.extend(moved.iter().map(|(m, _)| (*m, now)));
            }
            // (memory that another model gives back may hold what was refused)
            let booked = beside.booked();
            if std::mem::replace(&mut self.taken, booked) != self.taken {
                roll.refused = None;
            }
            // (after `moves`: a plan that is made again anyway is made with those that stayed)
            let until = Instant::now() + HEALTH_EVERY;
            let loaded = |k: usize| self.loaded(k, until, stop);
            let next = roll.next(&serving, &seen, loaded, now);
            let Some(set) = next.or_else(|| stale.then(|| serving.clone())) else {
                continue;
            };
            // (#582: the others may be with a standby by now, which plans then)
            if !self.saved.holders.is_empty() && !places_work(&coordinator) {
                if !std::mem::replace(&mut holds, true) {
                    println!(
                        "HOLDING: most of the machines do not answer this one, so it takes no \
                         work and plans nothing: a standby goes on where it hears them."
                    );
                }
                continue;
            }
            holds = false;
            for &m in serving.iter().filter(|m| !set.contains(m)) {
                let why = seen[m]
                    .as_ref()
                    .map_or("it was taken out of the cluster".into(), away_words);
                println!("LOST: {}: {why}.", self.words(&[m]));
            }
            println!("PLANNING AGAIN with {}.", self.words(&set));
            let planned = match set == serving {
                true => Ok(self.again()?),
                false => self.planned_for(&set),
            };
            let (planned, records) = match planned {
                Ok(planned) => planned,
                Err(e) => {
                    if serving.iter().any(|&m| left(m) || seen[m].is_none()) {
                        println!(
                            "NO PLAN of these machines ({e}): this cluster does not serve again \
                             without the machine that left. Ctrl-C stops it; `up` with a new \
                             --state-dir starts another."
                        );
                    } else {
                        println!("{}", no_plan(&e));
                    }
                    roll.refused = Some(set);
                    continue;
                }
            };
            *self = planned;
            self.adopt(&records, daemons, stop)?;
            roll.planned(Instant::now());
            stale = false;
            health = Health::new(self.stages());
            beside.serves = false;
            let done = self.settled(&records, stop, calls, true, &mut || beside.tick(self));
            if stop.load(Ordering::Relaxed) {
                println!("Stopping.");
                return Ok(Led::Stopped);
            }
            serves = done.is_ok();
            match done {
                Ok(()) if announced => println!("READY again."),
                Ok(()) => {
                    self.announce()?;
                    key = Key::new(SystemTime::now());
                    announced = true;
                }
                Err(e) => println!("NOT READY: {e}"),
            }
        }
    }
}
fn no_plan(why: &str) -> String {
    format!(
        "NO PLAN of these machines ({why}): the one before it stays, and serves again once its \
         machines are back."
    )
}
/// The first machine's address, where this one's worker enrolled.
fn first_of(worker: &Path) -> Result<IpAddr> {
    enrolled_at(worker).map(|at| at.ip())
}
fn enrolled_at(worker: &Path) -> Result<SocketAddr> {
    Ok(Invitation::load(&private(worker)?, "bootstrap.json")
        .map_err(|e| format!("the saved stage's cluster: {e:?}"))?
        .endpoint())
}
/// The identity of the machine that joined with its cluster kept in `state`, and where that
/// cluster's coordinator takes what its machines ask: the one it joined first.
pub(crate) fn coordinators_of(state: &Path) -> Option<(PathBuf, Vec<SocketAddr>)> {
    if leave::has_left(state) {
        return None;
    }
    // (`stage`, or `stage0` on a machine that coordinated before it followed)
    let mut kept = ["stage", "stage0"].into_iter().map(|name| state.join(name));
    let worker = kept.find(|worker| worker.join("config.json").exists())?;
    let saved: SavedJoin = serde_json::from_value(read_json(&state.join("join.json"))).ok()?;
    let mut at = saved.coordinators;
    if at.is_empty() {
        at.push((first_of(&worker).ok()?, registry_port()).into());
    }
    Some((worker, at.into_iter().map(members_at).collect()))
}
/// Another machine, as it is named to the operator.
fn machine_words(place: u32, host: IpAddr) -> String {
    format!("machine {} ({host})", place + 1)
}

/// A worker's standing with the coordinator's registry, as `cluster nodes` says it.
#[derive(Clone, Copy, Debug)]
struct Standing {
    schedulable: bool,
    /// Whether its machine is there (None: it is no member any more), and where it says it is.
    presence: Option<Presence>,
    at: Option<IpAddr>,
}
fn standing(coordinator: &Path) -> Option<BTreeMap<String, Standing>> {
    standing_in(&cli(coordinator, &["cluster", "nodes"]).ok()?)
}
/// The list's own line and no other: `cli` gives both of a command's outputs, and a word on the
/// second is no part of the list.
fn standing_in(said: &str) -> Option<BTreeMap<String, Standing>> {
    let list = said.strip_prefix("NODES: ")?.lines().next()?;
    let view: serde_json::Value = serde_json::from_str(list).ok()?;
    view.as_array()?
        .iter()
        .map(|n| {
            Some((
                n["node"].as_str()?.to_owned(),
                Standing {
                    schedulable: n["schedulable"] == true,
                    presence: serde_json::from_value(n["presence"].clone()).ok(),
                    at: serde_json::from_value(n["at"].clone()).ok(),
                },
            ))
        })
        .collect()
}
/// Whether a machine is not to be planned with: it is gone, or was and is not back for long.
fn lost(seen: &Option<Presence>) -> bool {
    seen.is_none_or(|p| matches!(p.state, PresenceState::Gone | PresenceState::Returning))
}
/// The machine that a plan whose stages still load has lost, if there is one: it is gone (or no
/// member any more). One that was gone and is back is waited for: that its stage is not loaded
/// says nothing yet, no other's may be, and it has as long for that as they have (`LOAD`).
fn gone_while_it_loads(serving: &[usize], seen: &[Option<Presence>]) -> Option<usize> {
    let gone = |p: &Option<Presence>| p.is_none_or(|p| p.state == PresenceState::Gone);
    let mut serving = serving.iter().copied();
    serving.find(|&m| seen.get(m).is_some_and(gone))
}
/// Whether a machine is lost to the plan that serves: it is gone, or was, and its stage is not
/// `loaded` for that plan. One that started later than the others, or came back while they still
/// loaded, serves like them: a plan without it would load every stage again for nothing.
fn lost_to_plan(seen: &Option<Presence>, loaded: impl FnOnce() -> bool) -> bool {
    let returning = seen.is_some_and(|p| p.state == PresenceState::Returning);
    lost(seen) && !(returning && loaded())
}
/// Whether a stage's sample says that it is loaded, and with what `planned` gave it.
fn says_loaded(
    sample: &serde_json::Value,
    planned: (
        &Digest,
        [u32; 2],
        &cluster_plan::Form,
        Option<cluster_plan::Kept>,
    ),
) -> bool {
    sample["state"] == "ready" && same_plan(sample, planned, "").is_ok()
}
/// Why a machine is not heard, for the operator.
pub(crate) fn away_words(p: &Presence) -> String {
    let s = p.away_ms.0 / 1000;
    match (p.state, p.why) {
        (PresenceState::Returning, _) => format!("it is back since {} s", p.steady_ms.0 / 1000),
        (_, Some(Why::Left)) => format!("it was stopped there, {s} s ago"),
        (_, Some(Why::Out)) => "it left the cluster".into(),
        (_, Some(Why::Restarts)) => format!("it starts again there, since {s} s"),
        (_, Some(Why::Busy)) => format!(
            "its connection is open, and nothing has come over it for {s} s: the machine is there, \
             and busy or stuck"
        ),
        (_, Some(Why::Ended)) => format!("its program ended, {s} s ago"),
        (_, Some(Why::Unreachable)) => format!("the network does not reach it, for {s} s"),
        (_, Some(Why::Unheard)) => format!("it has not been heard yet, for {s} s"),
        (_, Some(Why::Release)) => format!(
            "it runs another release of Glyd than this machine's {}, and a cluster runs one: \
             install the same on both",
            crate::app::release()
        ),
        (_, None) => "it is there".into(),
    }
}
/// Which machine a start waits for: said once, and again where another reason is known.
#[derive(Default)]
struct Awaited(Option<String>);
const AWAITED_AFTER: Duration = Duration::from_secs(3);
impl Awaited {
    fn words(&mut self, place: &str, seen: Option<&Presence>) -> Option<String> {
        let why = match seen.filter(|p| p.why == Some(Why::Release)) {
            Some(p) => away_words(p),
            None => "its `glyd cluster join` has not started its stage yet".into(),
        };
        let words = format!("Waiting for {place}: {why}.");
        (self.0.as_ref() != Some(&words)).then(|| {
            self.0 = Some(words.clone());
            words
        })
    }
}

/// A lost machine that answers again this long is planned with again, at most this often: every
/// stage loads other layers for it, and nothing serves meanwhile. (When one is lost, the registry
/// says: `starlings_security::Patience`.)
const BACK_AFTER: Duration = Duration::from_secs(60);
const PLAN_EVERY: Duration = Duration::from_secs(600);
/// A test's own time for all that is waited for here and in the registry.
#[cfg(any(debug_assertions, feature = "test-backend"))]
pub fn test_pace() -> Option<Duration> {
    let seconds = std::env::var("STARLINGS_TEST_REPLAN_SECONDS").ok()?;
    seconds.parse().ok().map(Duration::from_secs)
}
fn paced(time: Duration) -> Duration {
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if let Some(all) = test_pace() {
        return all;
    }
    time
}

/// The cluster announced to its own machines while one of them is missing: it may look for the
/// coordinator at an address that this one had before (`nearby::Waits::Own`).
struct Calls {
    /// Whom, where it is announced at all.
    cluster: Option<nearby::Cluster>,
    on: Option<nearby::Announced>,
    /// Those that miss it cannot know where it is.
    moved: bool,
}
impl Calls {
    fn new(saved: &SavedUp) -> Self {
        let at = (saved.host, coordinator_port(saved.me as usize)).into();
        let name = saved.announced.clone().filter(|_| saved.roster.len() > 1);
        Self {
            cluster: name.map(|name| nearby::Cluster {
                name,
                release: crate::app::release().into(),
                at,
            }),
            on: None,
            moved: saved.moved,
        }
    }
    /// Announced from now on, or no longer, as `seen` has the machines.
    fn keep(&mut self, seen: &[Option<Presence>]) {
        if !calls(seen, self.moved) {
            self.on = None;
        } else if self.on.is_none()
            && let Some(cluster) = self.cluster.take()
        {
            // (where it cannot be, it is not tried again)
            if let Ok(on) = nearby::Announced::start(&cluster, nearby::Waits::Own) {
                println!(
                    "A machine of the cluster is missing: until it is back, this one is announced \
                     as \"{}\" to the private networks it is on, so that the other finds it where \
                     an address has changed.",
                    cluster.name
                );
                (self.on, self.cluster) = (Some(on), Some(cluster));
            }
        }
    }
}
/// A machine is called once it has been away for this many milliseconds, and looks for its
/// coordinator once it has not heard it for as long.
const CALLED_AFTER: u64 = 10_000;
/// Whether the cluster is announced to its own machines: only while one of them is missing, and
/// at once where this machine has `moved`, since they ask at its old address.
fn calls(seen: &[Option<Presence>], moved: bool) -> bool {
    let after = if moved { 0 } else { CALLED_AFTER };
    seen.iter()
        .flatten()
        .any(|p| p.why.is_some() && p.away_ms.0 >= after)
}

/// When the cluster is planned again, by what the registry says of its machines (#200).
struct Roll {
    planned: Instant,
    /// The machines the planner gave no plan for: not asked again until the set is another.
    refused: Option<Vec<usize>>,
}
impl Roll {
    fn new(now: Instant) -> Self {
        Self {
            planned: now,
            refused: None,
        }
    }
    fn planned(&mut self, now: Instant) {
        self.planned = now;
        self.refused = None;
    }
    /// The machines to plan with now, where they are not those of `serving`: without the lost
    /// ones (and with any other that is here, since every stage loads again anyway), or with one
    /// that has been here a while. Where one is lost and another of the plan is still waited for,
    /// that one's wait is over first: a plan with it could not load. One that was gone and is back
    /// with its stage `loaded` (by its place in the plan) keeps the plan as it is, and is chosen
    /// for no other before it has stayed.
    fn next(
        &mut self,
        serving: &[usize],
        seen: &[Option<Presence>],
        loaded: impl Fn(usize) -> bool,
        now: Instant,
    ) -> Option<Vec<usize>> {
        // (one machine, or a setup saved before its machines were kept)
        if seen.is_empty() {
            return None;
        }
        let state = |m: usize| seen.get(m).copied().flatten().map(|p| p.state);
        let without = serving.iter().any(|&m| seen.get(m).is_none_or(lost));
        let gone =
            |(k, &m): (usize, &usize)| seen.get(m).is_none_or(|p| lost_to_plan(p, || loaded(k)));
        if without && !serving.iter().enumerate().any(gone) {
            return None;
        }
        if without
            && serving
                .iter()
                .any(|&m| state(m) == Some(PresenceState::Quiet))
        {
            return None;
        }
        let again = now.saturating_duration_since(self.planned) >= paced(PLAN_EVERY);
        let steady = |m: usize| {
            let ms = seen[m].map_or(0, |p| p.steady_ms.0);
            Duration::from_millis(ms) >= paced(BACK_AFTER)
        };
        let set: Vec<usize> = (0..seen.len())
            .filter(|&m| match (serving.contains(&m), without) {
                (true, _) => !lost(&seen[m]),
                (false, true) => state(m) == Some(PresenceState::Here),
                (false, false) => state(m) == Some(PresenceState::Here) && steady(m) && again,
            })
            .collect();
        if set == serving {
            self.refused = None;
            return None;
        }
        (self.refused.as_ref() != Some(&set)).then_some(set)
    }
}

/// How often the first machine reads every stage's standing while the cluster serves.
const HEALTH_EVERY: Duration = Duration::from_secs(5);
/// The views in a row a stage must be out of before it is said to be not answering: one view
/// alone can miss a stage between two heartbeats (a new registry epoch withdraws every stage's
/// standing until its next heartbeat, #1297).
const HEALTH_MISSES: u32 = 3;

/// How long the API's key is good from each renewal: the longest a token may be. One that is
/// found after the cluster has ended opens nothing for longer than that.
const KEY_SECONDS: u32 = 3600;
fn key_seconds() -> u32 {
    #[cfg(feature = "test-backend")]
    if let Some(seconds) = std::env::var("STARLINGS_TEST_KEY_SECONDS")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        return seconds;
    }
    KEY_SECONDS
}

/// When the API's key was last made good for `key_seconds`, by the clock of the wall: the other
/// one stands still while a computer sleeps, and the key's end does not.
struct Key {
    renewed: SystemTime,
    tried: SystemTime,
    taken: bool,
}
#[derive(Debug, PartialEq)]
enum After {
    /// Renewed, or to be tried again while it is still good.
    Good,
    /// It has ended: a new one is written.
    Again,
    /// The operator took it back: that holds, and is said once.
    Taken,
}
impl Key {
    fn new(now: SystemTime) -> Self {
        Self {
            renewed: now,
            tried: now,
            taken: false,
        }
    }
    /// Whether it is renewed now: a third of its time has gone since the last renewal, or the
    /// clock was set back; one that failed is tried again after a tenth.
    fn due(&self, now: SystemTime) -> bool {
        let whole = Duration::from_secs(key_seconds().into());
        let past =
            |since: SystemTime, least| now.duration_since(since).map_or(true, |d| d >= least);
        #[cfg(feature = "test-backend")]
        if std::env::var_os("STARLINGS_TEST_KEY_ENDS").is_some() {
            return false;
        }
        !self.taken && past(self.renewed, whole / 3) && past(self.tried, whole / 10)
    }
    /// What follows a renewal, or its error.
    fn after(&mut self, error: Option<&str>, now: SystemTime) -> After {
        self.tried = now;
        let whole = Duration::from_secs(key_seconds().into());
        match error {
            None => {
                self.renewed = now;
                After::Good
            }
            Some(_) if now.duration_since(self.renewed).is_ok_and(|d| d >= whole) => After::Again,
            Some(e) if e.contains("SECURITY_Denied") => {
                self.taken = true;
                After::Taken
            }
            // (the daemon is busy or starts again: the key is good meanwhile)
            Some(_) => After::Good,
        }
    }
}

/// Each stage's standing as the views of the registry gave it, and what to say when it changes.
struct Health {
    /// The views in a row each stage was out of, and since when it has been said to be out.
    missed: Vec<u32>,
    out_since: Vec<Option<Instant>>,
    /// The stages of machines that left the cluster.
    left: Vec<bool>,
}

impl Health {
    fn new(stages: usize) -> Self {
        Self {
            missed: vec![0; stages],
            out_since: vec![None; stages],
            left: Vec::new(),
        }
    }

    /// One view (`serving`: whether the registry would give each stage a request now): the
    /// lines to print. A stage out of `HEALTH_MISSES` views in a row is said to be not
    /// answering, once; one that is back is said to be back, with how long it was out.
    fn heard(&mut self, serving: &[bool], places: &[String], now: Instant) -> Vec<String> {
        let mut lines = Vec::new();
        for (k, &up) in serving.iter().enumerate().take(self.missed.len()) {
            let place = places.get(k).map_or("a stage", String::as_str);
            if up {
                self.missed[k] = 0;
                if let Some(since) = self.out_since[k].take() {
                    lines.push(format!(
                        "BACK: {place} serves again after {} s",
                        now.saturating_duration_since(since).as_secs()
                    ));
                }
                continue;
            }
            self.missed[k] += 1;
            if self.missed[k] == HEALTH_MISSES && self.out_since[k].is_none() {
                self.out_since[k] = Some(now);
                if self.left.get(k) == Some(&true) {
                    lines.push(format!(
                        "NOT ANSWERING: {place}. Requests are answered 503 with Retry-After until \
                         the machines left are planned again without it"
                    ));
                    continue;
                }
                lines.push(format!(
                    "NOT ANSWERING: {place}. Requests are answered 503 with Retry-After until it \
                     is back or the machines left are planned again without it; a stage whose \
                     engine stopped is started again by its machine, and a machine that was \
                     restarted serves again once `glyd cluster join` runs there with the same \
                     --state-dir"
                ));
            }
        }
        lines
    }
}

/// `starlings join ...`: another machine's stage of a cluster `up` started. It finds the first
/// machine and asks to be let in (`meet`), or takes a join code pasted at a prompt, never given on
/// the command line (it carries a one-time invitation); the plan comes over the cluster's own
/// channel once every machine is approved (#582).
pub fn join(state: &Path, args: &[OsString]) -> Result<()> {
    leave::begin_anew(state)?;
    leave::ended(state, join_in(state, args))
}
fn join_in(state: &Path, args: &[OsString]) -> Result<()> {
    let mut o = Options::parse_for(args, Some(state), true)?;
    state_root(state)?;
    let worker = state.join("stage");
    // (#582: this machine went on as the coordinator, and does again)
    if worker.join("config.json").exists() && state.join("up.json").exists() {
        let saved: SavedUp = serde_json::from_value(read_json(&state.join("up.json")))
            .map_err(|e| format!("invalid or older up.json; use a new --state-dir: {e}"))?;
        saved.workload(&mut o);
        o.validate_workload()?;
        o.level = o.level.or(saved.level);
        return coordinate(state, o, "stage");
    }
    if worker.join("config.json").exists() && state.join("join.json").exists() {
        return follow_again(state, &worker, o);
    }
    if o.from_first && cfg!(target_os = "macos") {
        return Err(
            "--from-first is not for a Mac yet: its GPU is asked for through the model. \
                    Give --model"
                .into(),
        );
    }
    // An earlier attempt that never joined left only its unapproved key.
    if worker.exists() {
        fs::remove_dir_all(&worker).map_err(|e| e.to_string())?;
    }
    // (#1316: the model files were read above, and the engine is asked of them, before a code is
    // asked for: its five minutes go to joining, not to reading)
    let described = match o.model.as_os_str().is_empty() {
        true => None,
        false => {
            println!("This machine's model files are read.");
            Some(model_of(&o, &state.join("describe"))?)
        }
    };
    let gpu = match &described {
        Some((_, _, device)) => Some(gpus(device)?.swap_remove(0)),
        None => nvidia_gpus().ok().map(|mut g| g.swap_remove(0)),
    };
    let asker = meet::Asker {
        o: &o,
        worker: &worker,
        gpu,
    };
    let came = asker.come()?;
    let (ready, invitation) = match came {
        meet::Came::Code(code) => {
            let invitation = unpack(code.invitation.clone())?;
            println!(
                "  cluster check {} (the first machine shows it; it must be the same)",
                cluster_check(&invitation)
            );
            let file = write(state, "invitation.json", &invitation)?;
            let endpoint = invited_at(state)?;
            let mut ready = Ready::of(state, o, &code, endpoint, described)?;
            confirm("Join this cluster?", ready.o.yes)?;
            let prepared = cli(&worker, &["cluster", "prepare", &file.to_string_lossy()])?;
            ready.node = field(&prepared, "node=")?;
            let fingerprint = field(&prepared, "fingerprint=")?;
            let approval = encode(&ready.approval(&fingerprint)?)?;
            println!("\nPaste this on the first machine:\n\n{approval}\n");
            println!(
                "It then asks for this check; type it there: {}\n",
                check(&format!("{} {fingerprint}", ready.node))
            );
            // (#1192: said with its time: this machine asks again by itself, a busy first machine
            // included)
            println!(
                "Waiting for its approval: this machine asks again by itself for up to 5 minutes..."
            );
            (ready, file)
        }
        meet::Came::Asked(let_in) => {
            println!("{} lets this machine in.", let_in.name);
            let ready = Ready::of(state, o, &let_in.code, let_in.registry, described).and_then(
                |mut ready| {
                    ready.node = let_in.node.clone();
                    let approval = encode(&ready.approval(&let_in.fingerprint)?)?;
                    Ok((ready, approval))
                },
            );
            let (ready, approval) = match ready {
                Ok(ready) => ready,
                Err(why) => {
                    let_in.cannot(&why);
                    return Err(why);
                }
            };
            let invitation = let_in.ready(approval)?;
            let file = write(state, "invitation.json", &invitation)?;
            // (its key and its cluster are held to this machine's as it joins)
            if invited_at(state)? != ready.endpoint {
                return Err("the invitation is to another machine than the one asked".into());
            }
            (ready, file)
        }
    };
    let Ready {
        mut o,
        node,
        host,
        endpoint,
        index,
        me,
        described,
        manifest,
    } = ready;
    let stop = stop_flag()?;
    leave::ends(&stop, state);
    let mut said = false;
    wait(&stop, Duration::from_secs(300), "approval", || {
        match cli(&worker, &["cluster", "join", &invitation.to_string_lossy()]) {
            Ok(_) => true,
            // (#1316: a first machine that approved this one but saved the approval past the
            // join's wait takes it back unsent and answers the next try)
            Err(e) if e.contains("SECURITY_Transport") && !said => {
                said = true;
                println!(
                    "No answer from the first machine within a join's wait. Where it has \
                     approved this machine, its disk may be slow to save that: it keeps the \
                     approval and this machine asks again."
                );
                false
            }
            Err(_) => false,
        }
    })?;
    // The invitation is spent (the worker keeps what it needs in its own state).
    let _ = fs::remove_file(&invitation);
    let (layers, boundary, device) = match described {
        Some(described) => described,
        None => {
            println!("Approved. Taking the model's files from the first machine:");
            let (from, free) = (members_at(endpoint), free_at(state));
            o.model = crate::model_take::take(state, &worker, from, &manifest, free, &stop)?;
            o.read_model(None)?;
            if o.model_files != manifest {
                return Err("the files taken are not the first machine's model".into());
            }
            println!(
                "  all here, each held to its SHA-256: {}",
                o.model.display()
            );
            model_of(&o, &state.join("describe"))?
        }
    };
    crate::model_take::tell_links(
        &worker,
        members_at(endpoint),
        &manifest,
        crate::model_take::own_links(&device["topology"]),
    );
    // Every machine's numbers, from the first machine once all are approved; this machine asks
    // its own engine for the plan of them.
    println!(
        "Approved. Waiting for the plan, which the first machine sends once all are approved..."
    );
    let (revision, plan) = await_plan(&worker, 0, &stop)?;
    let joined = Joined {
        node,
        host,
        first: endpoint.ip(),
        index,
        member: Some(me),
        environment: engine_environment(&o),
        state: state.into(),
        worker,
        o,
        layers,
        boundary,
        gpus: gpus(&device)?.len().min(2),
    };
    let saved = joined
        .placed(revision, &plan)?
        .ok_or("the plan is not of this cluster or this machine")?;
    let range = saved.range;
    if joined.standby_at(&saved).is_some() {
        println!(
            "  This machine is a standby of the cluster: the first machine gives it a copy of its \
             part in the cluster, its keys included, for it to coordinate in its place where most \
             of the machines lose the first."
        );
    }
    println!("{}", files::MAY);
    confirm(
        &format!(
            "Serve layers {}..{} here (and others of this model, where the machines are planned \
             again without a lost one; and parts of other models of which this machine has the \
             files, where the cluster's operator starts them)?",
            range[0], range[1]
        ),
        joined.o.yes,
    )?;
    // (where its files are: `join` alone serves this stage again)
    write(
        state,
        "model.json",
        &serde_json::json!({"model": joined.o.model}),
    )?;
    write(state, "join.json", &saved)?;
    turns(
        Turn::Follows {
            joined: Box::new(joined),
            saved: Box::new(saved),
        },
        &mut Daemons::default(),
        &stop,
    )
}
/// Where the invitation written in `state` is to.
fn invited_at(state: &Path) -> Result<SocketAddr> {
    Ok(Invitation::load(&private(state)?, "invitation.json")
        .map_err(|e| format!("invitation: {e:?}"))?
        .endpoint())
}
/// What a model's engine says of it and of this machine: its layers, its boundary, its device.
type Described = (u32, serde_json::Value, serde_json::Value);
/// A machine that joins, held to what the first one said of its cluster (`JoinCode`), before that
/// one takes it.
struct Ready {
    o: Options,
    node: String,
    host: IpAddr,
    /// The first machine's registry.
    endpoint: SocketAddr,
    index: u32,
    me: Member,
    /// None where this machine has yet to take the model's files (#450).
    described: Option<Described>,
    manifest: Digest,
}
impl Ready {
    fn of(
        state: &Path,
        mut o: Options,
        code: &JoinCode,
        endpoint: SocketAddr,
        mut described: Option<Described>,
    ) -> Result<Self> {
        same_release(&engine_release(&o.engine)?, &code.release)?;
        (o.context, o.sessions, o.drafts, o.machines) =
            (code.context, code.sessions, code.drafts, code.machines);
        o.validate_workload()?;
        if o.machines < 2 || !(1..o.machines).contains(&code.index) {
            return Err("not a code from the other machine".into());
        }
        let files = cluster_plan::shown(&code.files, 200);
        if o.model.as_os_str().is_empty() && !o.from_first {
            o.find_model(state, code, &files)?;
            if !o.from_first {
                described = Some(model_of(&o, &state.join("describe"))?);
            }
        }
        if o.model.as_os_str().is_empty() {
            (o.model_files, o.files) = (code.manifest.clone(), files);
        }
        if code.manifest != o.model_files {
            return Err(different_files(
                ("the first machine", &code.files, &code.manifest),
                ("this machine", &o.files, &o.model_files),
                crate::model_files::which_differ(
                    &o.assets,
                    &code.listing,
                    "this machine",
                    "the first machine",
                ),
            ));
        }
        let host = o.host.map_or_else(|| address_toward(endpoint), Ok)?;
        let device = described.as_ref().map(|(_, _, device)| device);
        let me = gpus_ready(&o, device)?.swap_remove(0);
        let me = Member {
            reads: reads_at(&o, 0),
            ..me
        };
        println!(
            "Starlings: this machine joins the cluster at {endpoint} as machine {} of {}",
            code.index + 1,
            o.machines
        );
        summary(&o, described.as_ref().map(|d| d.0))?;
        println!(
            "  GPU 0    {}, {} of {} free; context {}, {}, {} drafts",
            me.gpu,
            gib(me.free),
            gib(me.total),
            o.context,
            match o.sessions {
                0 => "as many sessions as fit".to_owned(),
                n => format!("{n} session(s)"),
            },
            o.drafts
        );
        Ok(Self {
            node: String::new(),
            host,
            endpoint,
            index: code.index,
            me,
            described,
            manifest: code.manifest.clone(),
            o,
        })
    }
    fn approval(&self, fingerprint: &str) -> Result<ApprovalCode> {
        let o = &self.o;
        Ok(ApprovalCode {
            node: self.node.clone(),
            fingerprint: fingerprint.into(),
            host: self.host,
            engine: program_sum(&o.engine)?,
            manifest: o.model_files.clone(),
            index: self.index,
            member: self.me.clone(),
            boundary: self
                .described
                .as_ref()
                .map(|d| d.1.clone())
                .unwrap_or_default(),
            release: engine_release(&o.engine)?,
            files: o.files.clone(),
            listing: crate::model_files::listing(&o.assets),
            takes: self.described.is_none(),
        })
    }
}
impl Options {
    /// The model where this machine's operator named none: its own copy of the first machine's,
    /// or, from here on, `from_first`.
    fn find_model(&mut self, state: &Path, code: &JoinCode, files: &str) -> Result<()> {
        let name = code
            .hub
            .as_ref()
            .map_or("the first machine's model".into(), |h| {
                cluster_plan::shown(&h[0], 200)
            });
        if let Some(copy) = code.hub.as_ref().and_then(meet::own_copy) {
            let mut own = self.clone();
            own.model = copy;
            own.read_model(Some(state))?;
            if own.model_files == code.manifest {
                *self = own;
                return Ok(());
            }
            println!(
                "This machine's copy of {name}, {}, is not the same files.",
                own.model.display()
            );
        }
        if cfg!(target_os = "macos") {
            return Err(format!(
                "this machine has no copy of {name}, and a Mac takes none from the first machine \
                 yet: fetch it here, then join with --model"
            ));
        }
        if crate::model_take::taken(state, &code.manifest).is_some() {
            println!("This machine has the files of {name} that it took before.");
            self.from_first = true;
            return Ok(());
        }
        confirm(
            &format!(
                "This machine has no copy of {name}. Take its files ({files}) from the first machine?"
            ),
            self.yes,
        )?;
        self.from_first = true;
        Ok(())
    }
}
/// The saved stage of a machine that another coordinates, served again: a `join`'s, or that of an
/// `up` whose standby went on in its place (#582).
fn follow_again(state: &Path, worker: &Path, mut o: Options) -> Result<()> {
    let mut saved: SavedJoin = serde_json::from_value(read_json(&state.join("join.json")))
        .map_err(|e| format!("invalid or older join.json; use a new --state-dir: {e}"))?;
    if saved.manifest != o.model_files {
        return Err("saved stage does not match this model; use a new --state-dir".into());
    }
    let first = first_of(worker)?;
    if let Some(at) = o.at {
        let answers = |port| {
            let at = SocketAddr::new(at.ip(), port);
            let answers = starlings_security::coordinator_answers(&private(worker).ok()?, at);
            answers.then_some(at)
        };
        let found = (0..saved.machines as usize)
            .map(coordinator_port)
            .find_map(answers)
            .ok_or_else(|| {
                format!(
                    "this cluster's first machine (or a standby) does not answer at {}",
                    at.ip()
                )
            })?;
        saved.found(found);
    }
    let host = match o.host {
        Some(host) => host,
        None if own(saved.host) => saved.host,
        None => address_toward(saved.coordinator(first))?,
    };
    if let Some(level) = o.level.as_ref().filter(|l| **l != saved.form.level) {
        return Err(format!(
            "the saved stage is {}, not {level}; use a new --state-dir",
            saved.form.words()
        ));
    }
    (o.context, o.drafts, o.machines) = (saved.context, saved.drafts, saved.machines);
    o = saved.held(&o);
    o.validate_workload()?;
    let (layers, boundary, device) = model_of(&o, &state.join("describe"))?;
    o.form = saved.form.clone();
    if saved.range[0] >= saved.range[1]
        || saved.range[1] > layers
        || saved.index as usize >= stages_of(saved.machines)
    {
        return Err("saved split is outside this model; use a new --state-dir".into());
    }
    println!("Starlings, the saved stage:");
    summary(&o, Some(layers))?;
    println!(
        "  layers   {}..{} on GPU 0, at {host}, level {}",
        saved.range[0],
        saved.range[1],
        saved.form.words()
    );
    if host != saved.host {
        println!(
            "  this machine was at {}: the one that coordinates is told, and plans with it here",
            saved.host
        );
    }
    println!(
        "  With it this machine serves parts of other models of which it has the files, where the \
         cluster's operator starts them."
    );
    println!("{}", files::MAY);
    confirm("Serve the saved stage again?", o.yes)?;
    if host != saved.host || o.at.is_some() {
        saved.host = host;
        write(state, "join.json", &saved)?;
    }
    let gpus = gpus_ready(&o, Some(&device))?.len().min(2);
    let config: serde_json::Value = crate::cluster::read(&private(worker)?, "config.json")?;
    let joined = Joined {
        node: config["node"]
            .as_str()
            .ok_or("the saved stage has no node")?
            .into(),
        host,
        first,
        index: saved.index,
        member: saved.member.clone(),
        environment: engine_environment(&o),
        state: state.into(),
        worker: worker.into(),
        o,
        layers,
        boundary,
        gpus,
    };
    let stop = stop_flag()?;
    leave::ends(&stop, state);
    turns(
        Turn::Follows {
            joined: Box::new(joined),
            saved: Box::new(saved),
        },
        &mut Daemons::default(),
        &stop,
    )
}
fn engine_environment(o: &Options) -> BTreeMap<String, String> {
    crate::surroundings::of_engine(&o.engine, o.gpu_lib.as_deref())
}
/// This machine's GPUs (`gpus`; an NVIDIA machine's where the engine has not described its device
/// yet), with the kernels an NVIDIA one takes made ready for its stages.
fn gpus_ready(o: &Options, device: Option<&serde_json::Value>) -> Result<Vec<Member>> {
    let found = device.map_or_else(nvidia_gpus, gpus)?;
    if found
        .iter()
        .any(|g| g.vendor == cluster_plan::Vendor::Nvidia)
    {
        crate::surroundings::kernels(&o.engine, o.gpu_lib.as_deref());
    }
    Ok(found)
}

/// Another machine of a cluster, as it knows itself and the first one: what a plan is checked
/// against.
#[derive(Clone)]
struct Joined {
    o: Options,
    environment: BTreeMap<String, String>,
    state: PathBuf,
    node: String,
    host: IpAddr,
    /// The first machine's address, where this one enrolled.
    first: IpAddr,
    /// This machine's place among those `up` started with.
    index: u32,
    /// Its GPU as it reported it; none in a stage saved before it was kept.
    member: Option<Member>,
    layers: u32,
    boundary: serde_json::Value,
    /// Its worker's directory, and how many GPUs it has (`SavedUp::gpus`).
    worker: PathBuf,
    gpus: usize,
}
/// What ends a stretch of serving one plan.
enum Went {
    Stopped,
    /// This machine has another address now.
    Moved(IpAddr),
    /// The coordinator has.
    Found(SocketAddr),
    /// A later plan is here.
    Planned,
    /// This machine, a standby, coordinates from now on (#582).
    Leads,
}
impl Joined {
    /// This machine's stage of `plan`, which its own engine plans the same; None where the plan
    /// leaves this machine out (#200). Anything else the plan says that this machine's engine,
    /// model files or enrolment do not is refused, named.
    fn placed(&self, revision: u64, plan: &PlanCode) -> Result<Option<SavedJoin>> {
        let (o, host) = (&self.o, self.host);
        let (places, slots) = (plan.places(), plan.slots());
        let stages = plan.nodes.len();
        // (the cluster's own plan has the first slot on every machine, another model's none of them)
        let slot = |s: &u32| (o.slot == 0) == (*s == 0) && *s < SLOTS;
        if places.len() != stages
            || slots.len() != stages
            || !slots.iter().all(slot)
            || !valid_places(&places, stages_of(o.machines))
            || plan.members.len() != stages
            || plan.ranges.len() != stages
            || plan.hosts.len() != stages
            || !plan.nodes.iter().all(|n| node_name(n))
        {
            return Err("the plan is not of this cluster or this machine".into());
        }
        let Some(at) = plan.nodes.iter().position(|n| *n == self.node) else {
            return Ok(None);
        };
        // (other models may have some of its memory by now: never more is planned with than it had)
        let member = |m: &Member| Member {
            free: m.free.min(plan.members[at].free),
            ..m.clone()
        };
        if places[at] != self.index
            || plan.hosts[at] != host
            || (self.member.as_ref()).is_some_and(|m| member(m) != plan.members[at])
        {
            return Err("the plan is not of this cluster or this machine".into());
        }
        let name = |k: usize| machine_words(places[k], plan.hosts[k]);
        for (k, m) in plan.members.iter().enumerate() {
            m.validate().map_err(|e| format!("{}: {e}", name(k)))?;
            // (its own engine's description where that is here: the first machine's and this
            // one's; a third machine of the other kind was held to its own as it joined)
            if k == at {
                same_kind(m, &self.boundary, &name(k))?;
            } else if k == 0 || !plan.form.residual {
                same_kind(m, &plan.boundary, &name(k))?;
            }
        }
        if plan.form.residual != cluster_plan::mixed(&plan.members) {
            return Err(format!(
                "{} plans what the stages hand each other for other machines than these",
                name(0)
            ));
        }
        same_boundary(
            &plan.boundary,
            &self.boundary,
            plan.form.residual,
            (&name(0), &format!("this machine ({host})")),
        )?;
        // (the first machine's level: this one plans at it, and loads no other)
        if let Some(level) = o.level.as_ref().filter(|l| **l != plan.form.level) {
            return Err(format!(
                "{} plans {}; this machine was started with --model ...:{level}",
                name(0),
                plan.form.words()
            ));
        }
        let (sessions, most) = match plan.sessions {
            0 => (o.sessions, o.most.max(o.sessions)),
            sessions => (sessions, plan.most),
        };
        if sessions == 0 || most < sessions || most as usize > crate::pipeline::MAX_SESSIONS {
            return Err("the plan is not of this cluster or this machine".into());
        }
        let plan_dir = self.state.join("plan");
        PrivateDir::ensure(&plan_dir).map_err(|e| format!("{}: {e:?}", plan_dir.display()))?;
        let planned = cluster_plan::plan(
            &o.engine,
            &self.environment,
            &o.model,
            Some(&plan.form.level),
            &plan.members,
            o.context,
            cluster_plan::Sessions::Exactly(sessions),
            self.layers,
            &plan_dir,
        )?;
        if planned.form != plan.form {
            return Err(format!(
                "{} plans {}, and this machine's engine plans {} for the same machines",
                name(0),
                plan.form.words(),
                planned.form.words()
            ));
        }
        // (#1297: the layers the first machine planned, compared at once)
        if planned.ranges != plan.ranges {
            let words = |r: &[[u32; 2]]| {
                r.iter()
                    .map(|r| format!("{}..{}", r[0], r[1]))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Err(format!(
                "{} planned layers {} for the stages, and this machine's engine plans {} \
                 for the same machines: the plan was changed on its way, or the engines plan \
                 otherwise",
                name(0),
                words(&plan.ranges),
                words(&planned.ranges)
            ));
        }
        let formed = Options {
            form: planned.form.clone(),
            ..o.clone()
        };
        check_form(&formed, &self.state.join("describe"))?;
        let check = plan_check(&planned.form, &planned.ranges, &plan.hosts, &o.model_files)?;
        // (of another model, the screen of the machine that was asked says it)
        if o.slot == 0 {
            println!("The plan:");
            let shown: Vec<String> = plan
                .hosts
                .iter()
                .enumerate()
                .map(|(k, h)| match k == at {
                    true => format!("this machine ({h})"),
                    false => h.to_string(),
                })
                .collect();
            print_plan(&planned, &plan.members, &shown);
            println!(
                "  plan check {} (the first machine shows it)",
                short(&check)
            );
            print_ports(&plan.hosts, &places, most, &plan.coordinators);
        }
        // (#1310: where this stage's requests connect: the next stage's data listeners, at the
        // ports its machine's place gives. The last stage's next is the first machine's, whose
        // address is the one this machine enrolled with, or one the plan has it coordinate at; any
        // other is refused before anything is tried.)
        let next = (at + 1) % stages;
        let told = |ip| plan.coordinators.iter().any(|c| c.ip() == ip);
        if places[next] == 0 && plan.hosts[next] != self.first && !told(plan.hosts[next]) {
            return Err(format!(
                "the plan names {} as the first machine, which this machine joined at {}: it is \
                 not this cluster's plan",
                plan.hosts[next], self.first
            ));
        }
        let port = data_port((places[next] as usize, slots[next]), most);
        Ok(Some(SavedJoin {
            range: planned.ranges[at],
            index: self.index,
            machines: o.machines,
            bytes: planned.bytes[at],
            limit: plan.members[at].free,
            host,
            context: o.context,
            sessions,
            most,
            drafts: o.drafts,
            manifest: o.model_files.clone(),
            form: planned.form.clone(),
            kept: planned.form.kept(at),
            plan: Some(check),
            reach: (0..sessions as u16)
                .map(|s| SocketAddr::from((plan.hosts[next], port + s)))
                .collect(),
            revision,
            member: self.member.clone(),
            coordinators: plan.coordinators.clone(),
            slot: slots[at],
            name: plan.name.clone(),
        }))
    }
    fn coordinator(&self) -> PathBuf {
        self.state.join("coordinator")
    }
    /// The cluster's API on this machine, while it does not coordinate.
    fn door(&self, saved: &SavedJoin) -> Option<Box<dyn std::any::Any>> {
        let coordinators = saved.asked(self.first);
        let mine = SocketAddr::from((self.host, coordinator_port(self.index as usize)));
        // (another machine of the cluster on this same host has the API's port)
        let shares = |a: &SocketAddr| a.ip() == self.host && *a != mine;
        if own_front_port().is_none() && coordinators.iter().any(shares) {
            return None;
        }
        if crate::api::front::whole_api() {
            let places = coordinators.into_iter().map(members_at).collect();
            let site = crate::api::front::Site {
                worker: &self.worker,
                dir: &self.o.model,
                name: crate::api::words::told(&saved.name, &self.o.model),
                model: &saved.manifest,
                context: saved.context,
                responses: self.o.responses,
                listen: chat_address().parse().ok()?,
            };
            return match crate::api::front::open(&site, places) {
                Ok(places) => {
                    println!(
                        "The cluster's API is on this machine too, at http://{}/v1: the machine \
                         that coordinates runs each request.",
                        chat_address()
                    );
                    let page = ui_address().parse().map_err(|_| "no address".to_owned());
                    let page = page
                        .and_then(crate::ui::Member::open)
                        .inspect_err(|e| println!("The cluster's page is not on this machine: {e}"))
                        .ok();
                    if let Some((_, url)) = &page {
                        println!("  the cluster's page: {url}");
                    }
                    Some(Box::new((places, page)))
                }
                Err(e) => {
                    println!("The cluster's API is not on this machine: {e}");
                    None
                }
            };
        }
        match Door::open(&self.worker, &coordinators) {
            Ok(door) => {
                println!(
                    "The cluster's API is on this machine too, at http://{}/v1/chat/completions: \
                     each request is passed to the machine that coordinates.",
                    chat_address()
                );
                Some(Box::new(door))
            }
            Err(e) => {
                println!("The cluster's API is not on this machine: {e}");
                None
            }
        }
    }
    /// Where this machine's coordinator listens, where it is a standby of the cluster (#582).
    fn standby_at(&self, saved: &SavedJoin) -> Option<SocketAddr> {
        let mine = SocketAddr::from((self.host, coordinator_port(self.index as usize)));
        saved.coordinators.iter().copied().find(|a| *a == mine)
    }
    /// Starts the standby's coordinator, once this machine's worker holds a copy of the one that
    /// acts.
    fn stand_by(&self, saved: &SavedJoin, daemons: &mut Daemons) -> Result<()> {
        let (dir, copy) = (self.coordinator(), self.copy());
        let Some(listen) = self.standby_at(saved) else {
            return Ok(());
        };
        if daemons.runs(&dir) || !copy.exists() {
            return Ok(());
        }
        let copy = copy.to_string_lossy();
        if !dir.join("config.json").exists() {
            // (one that was not finished is made again)
            if dir.exists() {
                fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
            }
            cli(&dir, &["cluster", "stand-by", &copy, &listen.to_string()])?;
        }
        let _ = fs::remove_file(dir.join(crate::cluster::TAKEN_FILE));
        daemons.start(&dir, &["--standby", &copy])?;
        println!("STANDING BY to coordinate the cluster, at {listen}.");
        Ok(())
    }
    fn copy(&self) -> PathBuf {
        self.worker.join(crate::cluster::COPY_FILE)
    }
    /// Until a stop, a plan later than `revision`, or this machine's turn to coordinate; its
    /// standby is started meanwhile, once there is a copy to stand by with.
    fn wait(
        &self,
        saved: &SavedJoin,
        revision: u64,
        hand: &mut beside::Hand,
        daemons: &mut Daemons,
        stop: &AtomicBool,
    ) -> Result<Went> {
        let mut stands = self.standby_at(saved).is_some();
        let mut seeks = Seeks::default();
        loop {
            if stands && let Err(e) = self.stand_by(saved, daemons) {
                println!("This machine cannot stand by: {e}");
                stands = false;
            }
            let waits = stands && !daemons.runs(&self.coordinator());
            let copied = || waits && self.copy().exists();
            let next = Instant::now() + HEALTH_EVERY;
            let due = || Instant::now() >= next;
            let until = || {
                hand.tick(self);
                self.turned(revision) || copied() || due()
            };
            if !daemons.supervise(stop, until)? {
                return Ok(Went::Stopped);
            }
            if self.taken() {
                return Ok(Went::Leads);
            }
            if planned_again(&self.worker, revision) {
                return Ok(Went::Planned);
            }
            if let Some(went) = seeks.look(self, saved) {
                return Ok(went);
            }
        }
    }
    /// Whether the standby here went on as the coordinator.
    fn taken(&self) -> bool {
        self.coordinator().join(crate::cluster::TAKEN_FILE).exists()
    }
    fn turned(&self, revision: u64) -> bool {
        self.taken() || planned_again(&self.worker, revision)
    }
    /// The cluster as this machine coordinates it from now on (#582), in place of the machine at
    /// the place given beside it.
    fn leads(&self) -> Result<(Cluster, usize)> {
        let copy = crate::cluster::coordinator_copy(&self.copy())?;
        let text = copy
            .text()
            .ok_or("the coordinator gave no setup to go on with")?;
        let mut saved: SavedUp = decode(text)?;
        let (lost, me) = (saved.me as usize, self.index as usize);
        if lost == me
            || !saved.holders.contains(&self.index)
            || saved.roster.get(me).is_none_or(|m| m.node != self.node)
        {
            return Err("the copy is not of this cluster's coordinator".into());
        }
        saved.me = self.index;
        saved.roster[me].remote = None;
        (saved.host, saved.gpus) = (self.host, self.gpus);
        saved.peers = (0..saved.places.len())
            .filter_map(|k| saved.remote(k).cloned())
            .collect();
        // (above every plan that a coordinator before this one can have given, one that this
        // machine heard nothing of included: no two of them have the same epoch, and a later one
        // stands above by more than there are plans)
        let taken = fs::read_to_string(self.coordinator().join(crate::cluster::TAKEN_FILE));
        let taken = taken.ok().and_then(|n| n.trim().parse::<u64>().ok());
        let held = kept_plan(&self.worker).map_or(0, |(revision, _)| revision);
        saved.revision = taken
            .filter(|epoch| *epoch > saved.revision.max(held))
            .ok_or("the plan's revision")?;
        let mut o = Options {
            form: saved.form.clone(),
            level: saved.level.clone(),
            ..self.o.clone()
        };
        saved.held(&mut o);
        write(&self.state, "up.json", &saved)?;
        let _ = fs::remove_file(self.coordinator().join(crate::cluster::TAKEN_FILE));
        let cluster = Cluster {
            o,
            environment: self.environment.clone(),
            state: self.state.clone(),
            layers: self.layers,
            boundary: self.boundary.clone(),
            local: vec![(self.worker.clone(), 0)],
            gpus: self.gpus,
            taken: BTreeMap::new(),
            saved,
        };
        Ok((cluster, lost))
    }
    /// Serves the stage `saved` until a stop (None), and each later plan's as the coordinator
    /// gives one (#200); or until this machine, a standby, coordinates (#582).
    fn serve(
        &mut self,
        mut saved: SavedJoin,
        daemons: &mut Daemons,
        stop: &AtomicBool,
    ) -> Result<Option<(Cluster, usize)>> {
        let mut revision = saved.revision;
        let mut placed = true;
        let mut door = (self.door(&saved), saved.coordinators.clone());
        let mut hand = beside::Hand::default();
        loop {
            if planned_again(&self.worker, revision) {
                println!("The cluster is planned again.");
                let plan;
                (revision, plan) = kept_plan(&self.worker)?;
                // (the worker that was given the plan goes on answering with the stage it has while
                // the plan is worked out here, however long that takes: a machine that is not heard
                // is counted as lost after a while. Then it starts again, once, with its new stage)
                self.answers(daemons, &plan.coordinators)?;
                // (made before the one that coordinates knew of this machine's address)
                let me = plan.nodes.iter().position(|n| *n == self.node);
                let old = me
                    .and_then(|k| plan.hosts.get(k))
                    .filter(|h| **h != self.host);
                if let Some(old) = old {
                    println!(
                        "The plan has this machine at {old}: it waits for the next, with it at {}.",
                        self.host
                    );
                    saved.coordinators = plan.coordinators;
                    placed = false;
                    daemons.end(&self.worker);
                    continue;
                }
                match self.placed(revision, &plan)? {
                    Some(next) => {
                        saved = next;
                        write(&self.state, "join.json", &saved)?;
                        placed = true;
                    }
                    None => {
                        println!(
                            "This machine is not in the cluster's plan now (it did not answer for \
                             a while): it serves nothing, and waits for a plan with it. Ctrl-C \
                             stops."
                        );
                        saved.coordinators = plan.coordinators;
                        placed = false;
                        daemons.end(&self.worker);
                    }
                }
            }
            if door.1 != saved.coordinators {
                door.0 = None;
                door = (self.door(&saved), saved.coordinators.clone());
            }
            let went = if placed {
                self.serve_one(&saved, &mut hand, daemons, stop)?
            } else {
                // (its worker goes on answering, and takes the next plan)
                self.answers(daemons, &saved.coordinators)?;
                self.wait(&saved, revision, &mut hand, daemons, stop)?
            };
            match went {
                Went::Stopped => return Ok(None),
                Went::Planned => (),
                Went::Moved(host) => {
                    println!(
                        "MOVED: this machine was at {}, and is at {host} now: the one that \
                         coordinates is told, and plans with it there.",
                        self.host
                    );
                    (self.host, saved.host) = (host, host);
                    write(&self.state, "join.json", &saved)?;
                    daemons.end(&self.worker);
                }
                Went::Found(at) => {
                    println!("FOUND: the machine that coordinates the cluster is at {at} now.");
                    saved.found(at);
                    write(&self.state, "join.json", &saved)?;
                    daemons.end(&self.worker);
                }
                Went::Leads => {
                    println!(
                        "TAKING OVER: most of the machines lost the coordinator. This machine \
                         coordinates the cluster from now on."
                    );
                    return self.leads().map(Some);
                }
            }
        }
    }
    /// Starts this machine's worker without a stage, where none runs.
    fn answers(&self, daemons: &mut Daemons, coordinators: &[SocketAddr]) -> Result<()> {
        if daemons.runs(&self.worker) {
            return Ok(());
        }
        set_routes(&self.worker, coordinators, self.host)?;
        daemons.start(&self.worker, &[])
    }
    /// The record of a stage that this machine serves.
    fn stage(&self, saved: &SavedJoin) -> Result<StageRoute> {
        let (mut stage, _) = local_stage(
            &saved.held(&self.o),
            self.layers,
            saved.range,
            (saved.limit, saved.bytes, saved.kept),
            (saved.host, saved.host, saved.index as usize, 0),
            &self.state.join("describe"),
            saved.plan.as_ref(),
        )?;
        stage.reach = saved.reach.clone();
        Ok(stage)
    }
    /// Serves one plan's stage.
    fn serve_one(
        &self,
        saved: &SavedJoin,
        hand: &mut beside::Hand,
        daemons: &mut Daemons,
        stop: &AtomicBool,
    ) -> Result<Went> {
        let worker = &self.worker;
        let o = &self.o;
        let [start, end] = saved.range;
        let stage = self.stage(saved)?;
        // (#1316: as `up`'s stages: the stamps of the files read, for the stage's daemon and the
        // next `join`)
        let seal = |dir: &Path| {
            crate::model_files::write_seal(dir, &o.model, &o.model_files, &o.seal, o.verify_files)
        };
        let _ = seal(&self.state);
        seal(worker)?;
        let args = launch_args(worker, "--stage", &stage, |d| stage.validate(d), &[])?;
        daemons.end(worker);
        set_routes(worker, &saved.coordinators, self.host)?;
        daemons.replace(worker, &args)?;
        println!("Loading layers {start}..{end}...");
        let turned = || self.turned(saved.revision);
        let mut failed = None;
        let (mut unanswered, mut look) = (Unanswered::default(), Instant::now() + HEALTH_EVERY);
        wait(stop, Duration::from_secs(900), "loading", || {
            hand.tick(self);
            if Instant::now() >= look {
                unanswered.look(&cli(worker, &["cluster", "status"]), self.at(saved));
                look = Instant::now() + HEALTH_EVERY;
            }
            turned()
                || stage_ready(worker).unwrap_or_else(|e| {
                    failed = Some(e);
                    true
                })
        })?;
        if let Some(error) = failed {
            return Err(format!(
                "layers {start}..{end} did not load on this GPU (the plan gives them about {} of \
                 it): {error}",
                gib(saved.bytes)
            ));
        }
        if !turned() {
            println!("READY: serving layers {start}..{end}. Ctrl-C stops.");
        }
        self.wait(saved, saved.revision, hand, daemons, stop)
    }
    /// Where the coordinator is asked.
    fn at(&self, saved: &SavedJoin) -> IpAddr {
        saved.coordinator(self.first).ip()
    }
}

/// Says once that the coordinator is there and closes every connection without a word. The one
/// that does so in earnest runs another release, and an older one cannot say it.
#[derive(Default)]
struct Unanswered(bool);
impl Unanswered {
    fn look(&mut self, status: &Result<String>, at: IpAddr) {
        if let Some(words) = self.words(status, at) {
            println!("{words}");
        }
    }
    fn words(&mut self, status: &Result<String>, at: IpAddr) -> Option<String> {
        let status = status.as_ref().ok()?;
        let before = std::mem::replace(&mut self.0, status.contains(" unanswered=yes"));
        (self.0 && !before).then(|| {
            format!(
                "NOT ANSWERED: the machine that coordinates the cluster, at {at}, gives this one no \
                 answer. It probably runs another release of Glyd than this machine's {}: install \
                 the same on both.",
                crate::app::release()
            )
        })
    }
}

/// How a machine goes on whose address has changed, or its coordinator's: looked at between the
/// other things it waits for.
#[derive(Default)]
struct Seeks {
    /// For how many looks this machine has not had its address.
    away: u32,
    /// Since when the coordinator is not heard.
    silent: Option<Instant>,
    unanswered: Unanswered,
    networks: Option<nearby::Look>,
    tries: Tries,
}
/// Where the coordinator was asked for in vain, and since when these are kept.
#[derive(Default)]
struct Tries {
    tried: std::collections::BTreeSet<SocketAddr>,
    cleared: Option<Instant>,
}
impl Tries {
    /// The next of the `announced` addresses to ask at: none it is `asked` for at already, and
    /// each once in `TRIED_AGAIN`.
    fn next(
        &mut self,
        announced: impl IntoIterator<Item = SocketAddr>,
        asked: &[SocketAddr],
        now: Instant,
    ) -> Option<SocketAddr> {
        if self.due(now) {
            self.tried.clear();
            self.cleared = Some(now);
        }
        let known = |at: &SocketAddr| asked.contains(at) || self.tried.contains(at);
        let at = announced.into_iter().find(|at| !known(at))?;
        self.tried.insert(at);
        Some(at)
    }
    fn due(&self, now: Instant) -> bool {
        self.cleared
            .is_none_or(|t| now.saturating_duration_since(t) >= TRIED_AGAIN)
    }
}
impl Seeks {
    fn look(&mut self, joined: &Joined, saved: &SavedJoin) -> Option<Went> {
        self.away = match own(joined.host) {
            true => 0,
            false => self.away + 1,
        };
        if self.away > 1
            && let Ok(host) = address_toward(saved.coordinator(joined.first))
        {
            return Some(Went::Moved(host));
        }
        let status = cli(&joined.worker, &["cluster", "status"]);
        self.unanswered.look(&status, joined.at(saved));
        if hears(&status) {
            (self.silent, self.networks) = (None, None);
            return None;
        }
        let silent = *self.silent.get_or_insert_with(Instant::now);
        if silent.elapsed() < Duration::from_millis(CALLED_AFTER) {
            return None;
        }
        if self.networks.is_none() {
            self.networks = nearby::Look::start(nearby::Waits::Own).ok();
        }
        let networks = self.networks.as_mut()?;
        networks.news();
        // (anyone can announce anything: one address is tried in a look, and is taken only where
        // the cluster's coordinator proves its key. Where more was announced than is kept, what is
        // there is asked for anew each time the tries begin again)
        let now = Instant::now();
        let anew = self.tries.due(now) && networks.flooded();
        let announced: Vec<SocketAddr> = networks.seen().all().map(|(_, c)| c.at).collect();
        if anew {
            self.networks = None;
        }
        let at = self
            .tries
            .next(announced, &saved.asked(joined.first), now)?;
        let state = private(&joined.worker).ok()?;
        starlings_security::coordinator_answers(&state, at).then_some(Went::Found(at))
    }
}
const TRIED_AGAIN: Duration = Duration::from_secs(60);
/// Whether a worker whose `status` this is hears its coordinator. One that does not answer (it is
/// busy, or was stopped for a while) says nothing of the coordinator: the machine is not looking
/// for another then.
fn hears(status: &Result<String>) -> bool {
    !status
        .as_ref()
        .is_ok_and(|s| s.contains("registry=offline"))
}

#[cfg(test)]
mod tests {
    /// A worker that does not answer says nothing of the coordinator, and one that asks it where
    /// it is already has not found it: a machine that was frozen for a while was taken for one
    /// that lost its coordinator, and its stage started again.
    #[test]
    fn a_machine_looks_for_its_coordinator_only_where_it_is_silent_and_elsewhere() {
        let status = |registry: &str| Ok(format!("STATUS: role=worker registry={registry} x=y"));
        assert!(super::hears(&status("online")) && super::hears(&status("draining")));
        assert!(!super::hears(&status("offline")));
        assert!(super::hears(&Err("no answer".into())));
        let first: std::net::IpAddr = "10.0.0.4".parse().unwrap();
        let enrolled = std::net::SocketAddr::from((first, super::registry_port()));
        let mut saved: super::SavedJoin = serde_json::from_value(serde_json::json!({
            "range": [1, 2], "index": 1, "machines": 2, "bytes": 1, "limit": 1, "host": "10.0.0.5",
            "context": 128, "sessions": 1, "drafts": 0,
            "manifest": starlings_protocol::byte_digest(b"model"),
        }))
        .unwrap();
        assert_eq!(saved.asked(first), [enrolled]);
        let elsewhere = "10.0.0.9:9741".parse().unwrap();
        saved.found(elsewhere);
        assert_eq!(saved.asked(first), [elsewhere]);
    }
    /// A start over several machines does not wait in silence: it names the one it waits for, and
    /// its release where that is the reason, each once.
    #[test]
    fn a_start_names_the_machine_it_waits_for() {
        let seen = |why| super::Presence {
            state: super::PresenceState::Quiet,
            why: Some(why),
            away_ms: starlings_protocol::Decimal(4_000),
            steady_ms: starlings_protocol::Decimal(0),
            split: false,
        };
        let mut awaited = super::Awaited::default();
        let mut says = |seen: Option<super::Presence>| {
            awaited
                .words("machine 2 (10.0.0.5)", seen.as_ref())
                .unwrap_or_default()
        };
        let first = says(None);
        assert!(first.starts_with("Waiting for machine 2 (10.0.0.5): its `glyd cluster join`"));
        assert_eq!(says(Some(seen(super::Why::Unheard))), "");
        let release = says(Some(seen(super::Why::Release)));
        for part in [
            "machine 2 (10.0.0.5)",
            "another release",
            crate::app::release(),
        ] {
            assert!(release.contains(part), "{release}");
        }
        assert_eq!(says(Some(seen(super::Why::Release))), "");
    }
    /// The screen names the coordinator that gives no answer once, and again after it gave one.
    #[test]
    fn a_coordinator_that_gives_no_word_is_named_once() {
        let mut unanswered = super::Unanswered::default();
        let at = "10.0.0.4".parse().unwrap();
        let mut says = |end: &str| {
            let status =
                format!("STATUS: role=worker registry=offline epoch=3{end} admission=open");
            unanswered.words(&Ok(status), at)
        };
        assert_eq!(says(""), None);
        let said = says(" unanswered=yes").unwrap();
        for part in [
            "10.0.0.4",
            crate::app::release(),
            "install the same on both",
        ] {
            assert!(said.contains(part), "{said}");
        }
        assert_eq!(says(" unanswered=yes"), None);
        assert_eq!(says(""), None);
        assert!(says(" unanswered=yes").is_some());
        assert_eq!(unanswered.words(&Err("no answer".into()), at), None);
    }
    /// Whoever announces what they like has one address asked in a look, and each once a minute;
    /// where the coordinator is asked for anyway is not one of them.
    #[test]
    fn announced_addresses_are_tried_one_at_a_time_and_each_once_a_minute() {
        let at = |n: u8| std::net::SocketAddr::from(([10, 0, 0, n], 9741));
        let mut tries = super::Tries::default();
        let begun = std::time::Instant::now();
        let after = |s: u64| begun + std::time::Duration::from_secs(s);
        let announced = [at(1), at(2), at(3)];
        assert_eq!(tries.next(announced, &[at(1)], after(0)), Some(at(2)));
        assert_eq!(tries.next(announced, &[at(1)], after(2)), Some(at(3)));
        assert_eq!(tries.next(announced, &[at(1)], after(4)), None);
        assert_eq!(tries.next(announced, &[at(1)], after(59)), None);
        assert_eq!(tries.next([at(4)], &[at(1)], after(59)), Some(at(4)));
        assert_eq!(tries.next(announced, &[at(1)], after(60)), Some(at(2)));
    }
    /// The cluster is announced to its own machines only while one of them is missing.
    #[test]
    fn a_whole_cluster_is_not_announced() {
        let there = super::Presence {
            state: super::PresenceState::Here,
            why: None,
            away_ms: starlings_protocol::Decimal(0),
            steady_ms: starlings_protocol::Decimal(60_000),
            split: false,
        };
        let away = |ms| super::Presence {
            state: super::PresenceState::Quiet,
            why: Some(super::Why::Ended),
            away_ms: starlings_protocol::Decimal(ms),
            steady_ms: starlings_protocol::Decimal(0),
            split: false,
        };
        assert!(!super::calls(&[Some(there), Some(there), None], false));
        assert!(!super::calls(&[Some(there), Some(there)], true));
        assert!(!super::calls(&[Some(there), Some(away(9_999))], false));
        assert!(super::calls(&[Some(there), Some(away(10_000))], false));
        assert!(super::calls(&[Some(there), Some(away(1))], true));
    }
    /// `up` waits for READY, and finds a machine lost, by the list of `cluster nodes`: a line that
    /// comes beside it is no part of that list.
    #[test]
    fn the_nodes_are_read_with_other_lines_beside_them() {
        let list = r#"NODES: [{"node":"a","status":"online","schedulable":true,"presence":{"state":"here","away_ms":"0","steady_ms":"60000"}},{"node":"b","status":"offline","schedulable":false,"presence":{"state":"quiet","why":"ended","away_ms":"7000","steady_ms":"0"}}]"#;
        for beside in ["", "\n", "\na warning of the program\n"] {
            let view = super::standing_in(&format!("{list}{beside}")).expect(beside);
            assert!(view["a"].schedulable && !view["b"].schedulable);
            assert_eq!(
                view["a"].presence.unwrap().state,
                super::PresenceState::Here
            );
            assert_eq!(view["b"].presence.unwrap().why, Some(super::Why::Ended));
            assert_eq!(view.len(), 2);
        }
        for no_list in ["", "STATUS: none\n", "NODES: \n", "NODES: [{}]\n"] {
            assert!(super::standing_in(no_list).is_none(), "{no_list}");
        }
    }
    /// #1310: the ports each machine accepts, and from which, as `up` and `join` print them: the
    /// first machine the cluster's port from every other and stage 0's data ports from the last
    /// (the path the first run over two machines found closed); every other machine its stage's
    /// port from the first and its data ports from the one before it.
    #[test]
    fn the_ports_each_machine_accepts_are_named_with_their_sources() {
        if std::env::var_os("STARLINGS_TEST_PORT_BASE").is_some() {
            return;
        }
        let hosts: Vec<std::net::IpAddr> = ["10.0.0.4", "10.0.0.5", "10.0.0.6"]
            .iter()
            .map(|h| h.parse().unwrap())
            .collect();
        assert_eq!(
            super::ports(&hosts[..2], &[0, 1], 2),
            [
                "machine 1 (10.0.0.4): TCP 9741-9742 from every other machine (the cluster), \
                 9761-9762 from machine 2 (10.0.0.5) (stage 0's data)",
                "machine 2 (10.0.0.5): TCP 9770 from machine 1 (10.0.0.4) (requests), 9771-9772 \
                 from machine 1 (10.0.0.4) (stage 1's data)",
            ]
        );
        let three = super::ports(&hosts, &[0, 1, 2], 1);
        assert!(three[0].ends_with("9761 from machine 3 (10.0.0.6) (stage 0's data)"));
        assert_eq!(
            three[2],
            "machine 3 (10.0.0.6): TCP 9780 from machine 1 (10.0.0.4) (requests), 9781 from \
             machine 2 (10.0.0.5) (stage 2's data)"
        );
        // (#582: machine 2 coordinates, the first lost)
        let taken = super::ports(&hosts[1..], &[1, 2], 1);
        assert!(
            taken[0].starts_with("machine 2 (10.0.0.5): TCP 9775-9776 from every"),
            "{}",
            taken[0]
        );
        // (#200: planned without machine 2, machine 3 keeps its name and its ports)
        let left = super::ports(&[hosts[0], hosts[2]], &[0, 2], 1);
        assert_eq!(
            left[1],
            "machine 3 (10.0.0.6): TCP 9780 from machine 1 (10.0.0.4) (requests), 9781 from \
             machine 1 (10.0.0.4) (stage 1's data)"
        );
    }
    /// #1310: what a stage's sample says of the places it tries: every one reached, not every
    /// one, or nothing (none given); the places it names are not read.
    #[test]
    fn a_stage_says_whether_it_reached_its_places() {
        let sample =
            |words: &[&str]| serde_json::json!({"backends": [{"execution_profiles": words}]});
        assert_eq!(super::reached(&sample(&["glyd-range"])), None);
        assert_eq!(
            super::reached(&sample(&["glyd-range", "glyd-reach:ok"])),
            Some(true)
        );
        assert_eq!(
            super::reached(&sample(&[
                "glyd-range",
                "glyd-unreached:10.0.0.4:9761\u{1b}[2J"
            ])),
            Some(false)
        );
        let places: Vec<std::net::SocketAddr> = vec![
            "10.0.0.4:9761".parse().unwrap(),
            "[fd00::1]:9762".parse().unwrap(),
        ];
        assert_eq!(
            crate::stage::reach_profile(&places),
            "glyd-unreached:10.0.0.4:9761,[fd00::1]:9762"
        );
        assert_eq!(crate::stage::reach_profile(&[]), "glyd-reach:ok");
    }
    use super::*;

    /// A command that a daemon did not say the end of: a list of permissions is given again, an
    /// invitation is only asked about, and what was not begun is sent again whatever it is.
    #[test]
    fn an_unknown_outcome_is_asked_about_and_repeated_only_where_that_is_the_same() {
        const UNKNOWN: &str = "REFUSED: CONTROL_UNAVAILABLE: outcome unknown; check status";
        let run = |args: &[&str], answers: &[std::result::Result<&str, &str>]| {
            let (mut asked, mut answers) = (Vec::new(), answers.iter());
            let left = std::cell::Cell::new(answers.len());
            let said = settled(
                args,
                |words| {
                    asked.push(words[1].to_owned());
                    left.set(left.get() - 1);
                    let answer = answers.next().unwrap();
                    answer.map(str::to_owned).map_err(str::to_owned)
                },
                || left.get() > 0,
            );
            (said, asked)
        };
        let permissions = ["cluster", "permissions", "N", "F"];
        let (said, asked) = run(&permissions, &[Err(UNKNOWN), Err(UNKNOWN), Ok("REPLACED")]);
        assert_eq!(said.unwrap(), "REPLACED");
        assert_eq!(asked, ["permissions"; 3]);

        let invite = ["cluster", "invite", "worker", "F"];
        let (said, asked) = run(
            &invite,
            &[
                Err(UNKNOWN),
                Err("SECURITY_Storage"),
                Err(UNKNOWN),
                Ok("INVITATION_STATUS: active=false"),
                Ok("INVITATION_STATUS: active=true"),
            ],
        );
        said.unwrap();
        assert_eq!(asked[0], "invite");
        assert_eq!(asked[1..], ["invite-status"; 4]);
        let not_begun = Err("CONTROL_EXPIRED: not executed");
        let (said, asked) = run(&invite, &[not_begun, Ok("INVITATION_CREATED")]);
        said.unwrap();
        assert_eq!(asked, ["invite"; 2]);
        // (never known: it is not taken for done, and the words say what to do)
        let (said, asked) = run(&invite, &[Err(UNKNOWN), Ok("active=false")]);
        let why = said.unwrap_err();
        assert!(
            why.contains("outcome unknown") && why.contains("--state-dir"),
            "{why}"
        );
        assert_eq!(asked, ["invite", "invite-status"]);
        // a refusal is an answer, and any other command is sent once
        let (said, asked) = run(&permissions, &[Err("SECURITY_Denied")]);
        assert_eq!(
            (said.unwrap_err().as_str(), asked.len()),
            ("SECURITY_Denied", 1)
        );
        let (said, asked) = run(&["cluster", "revoke", "N"], &[Err(UNKNOWN)]);
        assert_eq!((said.unwrap_err().as_str(), asked.len()), (UNKNOWN, 1));
    }

    /// The key is renewed each third of its hour, again soon where the daemon was busy, by the
    /// wall's clock through a sleep, and never against the operator who took it back.
    #[test]
    fn the_key_is_kept_good_and_a_revoked_one_is_left_alone() {
        let start = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let at = |minutes: u64| start + Duration::from_secs(60 * minutes);
        let mut key = Key::new(at(0));
        assert!(!key.due(at(0)) && !key.due(at(19)) && key.due(at(20)));
        assert_eq!(key.after(None, at(20)), After::Good);
        assert!(!key.due(at(39)) && key.due(at(40)));
        // busy: it is good for 40 minutes more, and asked for again after six
        let busy = Some("glyd cluster renew-token: SECURITY_Busy: operation refused");
        assert_eq!(key.after(busy, at(40)), After::Good);
        assert!(!key.due(at(45)) && key.due(at(46)));
        assert_eq!(key.after(None, at(46)), After::Good);
        assert!(!key.due(at(65)) && key.due(at(66)));
        // the computer slept: whatever the daemon says of a key that has ended, a new one is made
        let denied = Some("glyd cluster renew-token: SECURITY_Denied: operation refused");
        assert!(key.due(at(300)));
        assert_eq!(key.after(denied, at(300)), After::Again);
        // the clock was set back
        assert!(Key::new(at(100)).due(at(0)));
        // taken back while it was good: said once, and never asked for again
        let mut key = Key::new(at(0));
        assert_eq!(key.after(denied, at(20)), After::Taken);
        assert!(!key.due(at(40)) && !key.due(at(4000)));
    }

    /// #200: when the machines are planned again, and with which: without one that is gone, once
    /// no other of the plan is still waited for, and with any other that is here; with one that is
    /// back, once it has stayed a while and the last plan is old enough; never the same refused
    /// set twice.
    #[test]
    fn a_lost_machine_is_planned_without_and_one_that_is_back_with() {
        use PresenceState::{Gone, Here, Quiet, Returning};
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let see = |states: &[(PresenceState, u64)]| -> Vec<Option<Presence>> {
            let one = |&(state, steady): &(PresenceState, u64)| {
                Some(Presence {
                    state,
                    why: matches!(state, Quiet | Gone).then_some(Why::Ended),
                    away_ms: starlings_protocol::Decimal(31_000),
                    steady_ms: starlings_protocol::Decimal(steady * 1000),
                    split: false,
                })
            };
            states.iter().map(one).collect()
        };
        let (here, quiet, gone) = ((Here, 90), (Quiet, 0), (Gone, 0));
        let not_loaded = |_| false;
        let mut r = Roll::new(t0);
        let all = [0, 1, 2, 3];
        assert_eq!(r.next(&all, &see(&[here; 4]), not_loaded, at(900)), None);
        assert_eq!(
            r.next(&all, &see(&[here, quiet, here, here]), not_loaded, at(39)),
            None
        );
        let without_one = see(&[here, gone, here, here]);
        assert_eq!(
            r.next(&all, &without_one, not_loaded, at(75)),
            Some(vec![0, 2, 3])
        );
        // (the planner gave none: asked again only with another set)
        r.refused = Some(vec![0, 2, 3]);
        assert_eq!(r.next(&all, &without_one, not_loaded, at(80)), None);
        // (a second one is quiet: what becomes of it is waited for)
        assert_eq!(
            r.next(&all, &see(&[here, gone, here, quiet]), not_loaded, at(85)),
            None
        );
        let two_gone = see(&[here, gone, here, gone]);
        assert_eq!(
            r.next(&all, &two_gone, not_loaded, at(111)),
            Some(vec![0, 2])
        );
        // (one that was gone and is back is not counted on before it has stayed)
        let comes_and_goes = see(&[here, (Returning, 5), here, here]);
        let without = Roll::new(t0).next(&all, &comes_and_goes, not_loaded, at(111));
        assert_eq!(without, Some(vec![0, 2, 3]));
        // (nor asked about again where there is no plan without it: the old plan may yet serve)
        assert_eq!(r.next(&all, &comes_and_goes, not_loaded, at(111)), None);
        r.planned(at(111));
        let left = [0, 2];
        assert_eq!(r.next(&left, &two_gone, not_loaded, at(115)), None);
        // (machine 2 is back: with it once it has been here for a minute, and ten since the plan)
        let back = |s: u64| see(&[here, (Here, s), here, gone]);
        assert_eq!(r.next(&left, &back(80), not_loaded, at(200)), None);
        assert_eq!(r.next(&left, &back(59), not_loaded, at(711)), None);
        assert_eq!(
            r.next(&left, &back(60), not_loaded, at(711)),
            Some(vec![0, 1, 2])
        );
        // (one more lost before then: every stage loads again anyway, so with it at once)
        let one_more = see(&[here, (Here, 5), gone, gone]);
        assert_eq!(
            r.next(&left, &one_more, not_loaded, at(160)),
            Some(vec![0, 1])
        );
        // (a machine that is no member any more is lost as well)
        let mut revoked = see(&[here, here]);
        revoked[1] = None;
        assert_eq!(
            r.next(&[0, 1], &revoked, not_loaded, at(161)),
            Some(vec![0])
        );
        // (one machine alone, or an older setup, has no roster)
        assert_eq!(Roll::new(t0).next(&[0, 1], &[], not_loaded, at(900)), None);
    }
    /// #200: a machine that was gone and is back with its stage loaded for the plan it is in keeps
    /// that plan as it is. It is still chosen for no other before it has stayed, no other machine
    /// is taken in meanwhile, and one that is gone is lost whatever its stage said last.
    #[test]
    fn a_machine_that_is_back_with_its_stage_loaded_keeps_the_plan() {
        use PresenceState::{Gone, Here, Quiet, Returning};
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let see = |states: &[PresenceState]| -> Vec<Option<Presence>> {
            let one = |&state: &PresenceState| {
                Some(Presence {
                    state,
                    why: None,
                    away_ms: starlings_protocol::Decimal(45_000),
                    steady_ms: starlings_protocol::Decimal(90_000),
                    split: false,
                })
            };
            states.iter().map(one).collect()
        };
        // (machine 1 is not in the plan, whose second place is machine 2)
        let serving = [0, 2, 3];
        let loaded = |k: usize| k == 1;
        let mut r = Roll::new(t0);
        let late = see(&[Here, Gone, Returning, Here]);
        assert_eq!(r.next(&serving, &late, loaded, at(20)), None);
        // (its stage is not loaded, or is of another plan)
        assert_eq!(r.next(&serving, &late, |_| false, at(20)), Some(vec![0, 3]));
        // (one that is not in the plan would be taken in by now: not beside one that may go again)
        let other = see(&[Here, Here, Returning, Here]);
        assert_eq!(r.next(&serving, &other, loaded, at(700)), None);
        let steady = see(&[Here, Here, Here, Here]);
        assert_eq!(
            r.next(&serving, &steady, loaded, at(700)),
            Some(vec![0, 1, 2, 3])
        );
        // (and never one that is itself only just back)
        let back = see(&[Here, Returning, Here, Here]);
        assert_eq!(r.next(&serving, &back, |_| true, at(700)), None);
        // (another is lost: every stage loads again, and only with those that stayed)
        let two = see(&[Here, Gone, Returning, Gone]);
        assert_eq!(r.next(&serving, &two, loaded, at(20)), Some(vec![0]));
        let waits = see(&[Here, Gone, Returning, Quiet]);
        assert_eq!(r.next(&serving, &waits, loaded, at(20)), None);
        // (gone while the plan serves: lost, though its stage was loaded)
        let gone = see(&[Here, Gone, Gone, Here]);
        assert_eq!(r.next(&serving, &gone, |_| true, at(20)), Some(vec![0, 3]));
    }
    /// #200: while a plan loads, a machine that was gone and is back is waited for like the others,
    /// though its stage is not loaded: until that is, or until the time for it is over, where its
    /// stage never starts. One that is gone ends the wait at once.
    #[test]
    fn a_machine_that_is_back_while_a_plan_loads_has_as_long_as_the_others() {
        use PresenceState::{Gone, Here, Quiet, Returning};
        let see = |states: &[PresenceState]| -> Vec<Option<Presence>> {
            let one = |&state: &PresenceState| {
                Some(Presence {
                    state,
                    why: None,
                    away_ms: starlings_protocol::Decimal(45_000),
                    steady_ms: starlings_protocol::Decimal(8_000),
                    split: false,
                })
            };
            states.iter().map(one).collect()
        };
        // (machine 1 is not in the plan)
        let lost = |seen: &[Option<Presence>]| gone_while_it_loads(&[0, 2, 3], seen);
        let back = see(&[Here, Gone, Returning, Quiet]);
        assert_eq!(lost(&back), None);
        assert_eq!(lost(&see(&[Here, Here, Returning, Gone])), Some(3));
        let mut removed = back.clone();
        removed[2] = None;
        assert_eq!(lost(&removed), Some(2));
        let (stop, begun) = (AtomicBool::new(false), Instant::now());
        let until = |limit, seen: &[Option<Presence>], done: &mut dyn FnMut() -> bool| {
            let mut trouble = || lost(seen).map(|m| format!("machine {m} is gone"));
            wait_unless(&stop, limit, "its stage", &mut trouble, done)
        };
        let mut looks = 0;
        let mut loads = || {
            looks += 1;
            looks == 3
        };
        assert_eq!(until(LOAD, &back, &mut loads), Ok(()));
        let never = until(Duration::from_secs(1), &back, &mut || false);
        assert_eq!(never, Err("its stage timed out".into()));
        let gone = until(LOAD, &see(&[Here, Here, Here, Gone]), &mut || false);
        assert_eq!(gone, Err("machine 3 is gone".into()));
        assert!(begun.elapsed() < Duration::from_secs(30));
    }
    /// #200: only a stage that is ready, with the layers of this plan, says that it is loaded.
    #[test]
    fn a_stage_is_loaded_only_for_the_plan_it_names() {
        let form = cluster_plan::Form::default();
        let [this, other] = [b"this", b"that"].map(|b| starlings_protocol::byte_digest(b));
        let sample = |state: &str, plan: &Digest, range| {
            let said = crate::stage::plan_profiles(plan, range, &form.layout, form.fp8_coded, None);
            serde_json::json!({"state": state, "backends": [{"execution_profiles": said}]})
        };
        let loaded = |s: serde_json::Value| says_loaded(&s, (&this, [4, 8], &form, None));
        assert!(loaded(sample("ready", &this, [4, 8])));
        assert!(!loaded(sample("unavailable", &this, [4, 8])));
        assert!(!loaded(sample("ready", &other, [4, 8])));
        assert!(!loaded(sample("ready", &this, [4, 7])));
        assert!(!loaded(
            serde_json::json!({"state": "ready", "backends": []})
        ));
        assert!(!loaded(serde_json::Value::Null));
    }
    /// #200: a stage out of one view is not said to be out (a heartbeat between epochs); out of
    /// three in a row it is, once; back, it is said to be back with the time it was out.
    #[test]
    fn a_stage_that_stops_answering_and_one_that_is_back_are_each_said_once() {
        let places = vec![
            "this machine (10.0.0.1), layers 0..12".to_string(),
            "machine 2 (10.0.0.2), layers 12..24".to_string(),
        ];
        let mut h = Health::new(2);
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        assert!(h.heard(&[true, true], &places, at(0)).is_empty());
        assert!(h.heard(&[true, false], &places, at(5)).is_empty());
        assert!(
            h.heard(&[true, true], &places, at(10)).is_empty(),
            "one view missed says nothing"
        );
        assert!(h.heard(&[true, false], &places, at(15)).is_empty());
        assert!(h.heard(&[true, false], &places, at(20)).is_empty());
        let out = h.heard(&[true, false], &places, at(25));
        assert_eq!(out.len(), 1);
        assert!(
            out[0].starts_with("NOT ANSWERING: machine 2 (10.0.0.2), layers 12..24.")
                && out[0].contains("503"),
            "{out:?}"
        );
        assert!(
            h.heard(&[true, false], &places, at(30)).is_empty(),
            "said once"
        );
        assert_eq!(
            h.heard(&[true, true], &places, at(66)),
            ["BACK: machine 2 (10.0.0.2), layers 12..24 serves again after 41 s"]
        );
        assert!(h.heard(&[true, true], &places, at(70)).is_empty());
        // (both out at once: a line each)
        for s in [75, 80] {
            assert!(h.heard(&[false, false], &places, at(s)).is_empty());
        }
        assert_eq!(h.heard(&[false, false], &places, at(85)).len(), 2);
    }

    /// #1316, the third run: a blocked stage port was named 93 s after `up`, the path tried for
    /// the whole minute. A place that does not answer three times in a row is named at once; one
    /// that refuses (its stage still taking its ports) is tried again until it is taken.
    #[test]
    fn a_place_that_does_not_answer_is_named_at_once() {
        let stop = AtomicBool::new(false);
        let script = |said: Vec<Probe>| {
            let mut said = said.into_iter();
            move || said.next().unwrap_or(Probe::Open)
        };
        let begun = Instant::now();
        assert_eq!(
            reach(&stop, REACH_WAIT, script(vec![Probe::Silent; 5])),
            Err(Probe::Silent)
        );
        assert!(begun.elapsed() < Duration::from_secs(1));
        assert_eq!(
            reach(
                &stop,
                REACH_WAIT,
                script(vec![
                    Probe::Closed,
                    Probe::Silent,
                    Probe::Closed,
                    Probe::Silent
                ])
            ),
            Ok(())
        );
        assert_eq!(
            reach(&stop, Duration::ZERO, script(vec![Probe::Closed; 3])),
            Err(Probe::Closed)
        );
        // (real places: one listening, one this machine refuses)
        let listening = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        assert_eq!(probe(listening.local_addr().unwrap()), Probe::Open);
        // (Windows tries a refused connection again for about two seconds before it says so)
        #[cfg(not(windows))]
        {
            let closed = {
                let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                l.local_addr().unwrap()
            };
            assert_eq!(probe(closed), Probe::Closed);
        }
    }

    /// A member is the kind its own engine describes its stages on: a machine whose code says
    /// Apple and whose engine describes CUDA stages is refused by name, and the other way round.
    #[test]
    fn a_member_is_the_kind_its_engine_describes() {
        let device = serde_json::json!({"backend": "metal", "name": "Apple M4", "unified_memory": true,
            "working_set_bytes": 19_069_665_280u64, "memory_bytes": 25_769_803_776u64});
        let mac = apple_gpu(&device, 8 << 30).unwrap();
        let nvidia = Member {
            gpu: "NVIDIA L4".into(),
            cc: [8, 9],
            total: 24 << 30,
            free: 20 << 30,
            ram: 64 << 30,
            ..Member::default()
        };
        let on = |b: serde_json::Value| serde_json::json!({"bytes_per_row": 512, "backend": b});
        let (metal, cuda, older) = (
            on("metal".into()),
            on("cuda".into()),
            on(serde_json::Value::Null),
        );
        assert!(same_kind(&mac, &metal, "m").is_ok());
        assert!(same_kind(&nvidia, &cuda, "m").is_ok() && same_kind(&nvidia, &older, "m").is_ok());
        // (an NVIDIA machine whose code says Apple, and the other way round)
        let liar = Member {
            vendor: cluster_plan::Vendor::Apple,
            unified: true,
            reads: 0,
            cc: [0, 0],
            ..nvidia.clone()
        };
        assert!(liar.validate().is_ok());
        let e = same_kind(&liar, &cuda, "machine 2 (10.0.0.2)").unwrap_err();
        assert!(
            e.contains("machine 2 (10.0.0.2)") && e.contains("CUDA") && !e.contains("  "),
            "{e}"
        );
        assert!(same_kind(&nvidia, &metal, "m").is_err());
    }

    /// A Mac's member is its engine's description of its Apple GPU (`describe`'s `device`, as the
    /// Metal backend's worker gives it): the working set as its memory in all, what a stage may
    /// take as free, the available memory as the computer's. A device that is not Metal's, or
    /// whose memory is its own, or that leaves a number out, is no member.
    #[test]
    fn a_macs_member_is_its_engines_apple_gpu() {
        let device = serde_json::json!({"backend": "metal", "name": "Apple M4", "unified_memory": true,
            "working_set_bytes": 19_069_665_280u64, "memory_bytes": 25_769_803_776u64});
        let m = apple_gpu(&device, 20_000_000_000).unwrap();
        assert_eq!(
            (m.gpu.as_str(), m.vendor, m.unified, m.cc),
            ("Apple M4", cluster_plan::Vendor::Apple, true, [0, 0])
        );
        assert_eq!(
            (m.total, m.free, m.ram),
            (19_069_665_280, 19_069_665_280, 20_000_000_000)
        );
        // (what a stage may take: the available memory, within the working set)
        assert_eq!(apple_gpu(&device, 8 << 30).unwrap().free, 8 << 30);
        for (k, v) in [
            ("backend", serde_json::json!("cuda")),
            ("unified_memory", serde_json::json!(false)),
            ("working_set_bytes", serde_json::Value::Null),
            ("working_set_bytes", serde_json::json!(u64::MAX)),
        ] {
            let mut d = device.clone();
            d[k] = v;
            assert!(apple_gpu(&d, 1 << 30).is_err(), "{k}");
        }
        if cfg!(target_os = "macos") {
            assert!(mac_available() > 0);
        }
    }

    pub(super) fn options() -> Options {
        Options {
            model: PathBuf::from("/model"),
            from_first: false,
            engine: PathBuf::from("/engine"),
            gpu_lib: None,
            machines: 1,
            host: None,
            cluster: None,
            at: None,
            announce: true,
            standbys: Vec::new(),
            context: 4096,
            sessions: 1,
            most: 1,
            named: true,
            drafts: 7,
            responses: 0,
            yes: true,
            model_files: starlings_protocol::byte_digest(b"checkpoint"),
            assets: Default::default(),
            seal: Default::default(),
            verify_files: false,
            level: None,
            files: "a release of 1 weight file (0.0 GB)".into(),
            form: cluster_plan::Form::default(),
            slot: 0,
        }
    }

    /// #582: which machines may coordinate is named by number or `any`, and only of a cluster in
    /// which most machines can be told from the rest.
    #[test]
    fn standbys_are_machines_two_to_n_or_any_of_them() {
        assert_eq!(standbys("2", 3), Ok(vec![1]));
        assert_eq!(standbys("4,2,2", 4), Ok(vec![1, 3]));
        assert_eq!(standbys("any", 4), Ok(vec![1, 2, 3]));
        for (words, machines) in [
            ("1", 3),
            ("4", 3),
            ("0", 3),
            ("", 3),
            ("2,", 3),
            ("all", 3),
            ("-1", 3),
            ("2", 2),
            ("any", 2),
        ] {
            let refused = standbys(words, machines).unwrap_err();
            assert!(refused.contains("machines 2 to N"), "{words}: {refused}");
        }
    }

    /// Which machines hold the coordinator's part is kept for good: more may be named at a later
    /// start, none is left out, and 0.43's one standby is one of them.
    #[test]
    fn more_standbys_may_be_named_later_and_none_is_left_out() {
        let roster: Vec<serde_json::Value> = (0..4)
            .map(|k| {
                let remote = (k > 0)
                    .then(|| serde_json::json!({"host": "10.0.0.2", "engine": "0".repeat(64)}));
                serde_json::json!({"place": k, "node": "n", "member": Member::default(),
                    "remote": remote})
            })
            .collect();
        let record = serde_json::json!({"machines": 4, "ranges": [], "bytes": [], "limits": [],
            "nodes": [], "manifest": starlings_protocol::byte_digest(b"model"), "peers": [],
            "context": 4096, "sessions": 1, "drafts": 0, "gpus": 1, "host": "10.0.0.1",
            "roster": roster, "standby": 2});
        let mut saved = SavedUp::read(record.clone()).unwrap();
        assert_eq!((&saved.holders[..], saved.standby), (&[0, 2][..], None));
        let kept = serde_json::to_value(&saved).unwrap();
        assert!(kept.get("standby").is_none(), "{kept}");
        assert_eq!(SavedUp::read(kept).unwrap().holders, [0, 2]);

        assert_eq!(saved.add_holders(&[]), Ok(false), "as it was");
        assert_eq!(saved.add_holders(&[2]), Ok(false));
        assert_eq!(saved.add_holders(&[2, 3]), Ok(true));
        assert_eq!(saved.holders, [0, 2, 3]);
        let refused = saved.add_holders(&[3]).unwrap_err();
        assert!(refused.contains("machine 3 holds a copy"), "{refused}");
        assert_eq!(saved.holders, [0, 2, 3]);
        // (from another machine that coordinates now, itself one of them)
        saved.me = 3;
        assert_eq!(saved.add_holders(&[1, 2]), Ok(true));
        assert_eq!(saved.holders, [0, 1, 2, 3]);

        let mut before = SavedUp::read(record).unwrap();
        before.roster.clear();
        assert!(before.add_holders(&[1, 2]).unwrap_err().contains("too old"));
    }

    #[test]
    fn saved_setup_rejects_changed_model_workload_topology_and_invalid_splits() {
        let mut o = options();
        let host = Ipv4Addr::LOCALHOST.into();
        let saved = SavedUp {
            machines: 1,
            ranges: vec![[0, 1], [1, 2]],
            bytes: vec![1, 1],
            limits: vec![2, 2],
            nodes: vec!["a".into(), "b".into(), "c".into()],
            manifest: o.model_files.clone(),
            peers: Vec::new(),
            context: 4096,
            sessions: 1,
            drafts: 7,
            gpus: 2,
            host,
            form: cluster_plan::Form::of("linnet", false, false).unwrap(),
            roster: Vec::new(),
            places: vec![0, 1],
            revision: 0,
            me: 0,
            holders: Vec::new(),
            standby: None,
            level: None,
            most: 1,
            named: true,
            announced: None,
            moved: false,
            slots: Vec::new(),
            name: "org/model".into(),
        };
        saved.validate(&o, 2, 2).unwrap();
        // (the saved level is the one named, or none is named)
        o.level = Some("linnet".into());
        saved.validate(&o, 2, 2).unwrap();
        o.level = Some("kestrel".into());
        assert!(saved.validate(&o, 2, 2).is_err());
        o.level = None;
        // (a record of before levels: penguin as the engine chose, as it ran then)
        let mut before = serde_json::to_value(&saved).unwrap();
        before.as_object_mut().unwrap().remove("form");
        let before: SavedUp = serde_json::from_value(before).unwrap();
        assert_eq!(before.form, cluster_plan::Form::default());
        assert!(saved.validate(&o, 1, 2).is_err());
        assert!(saved.validate(&o, 3, 2).is_err());
        assert!(saved.validate(&o, 2, 1).is_err());
        for (key, value) in [
            (
                "manifest",
                serde_json::json!(starlings_protocol::byte_digest(b"changed")),
            ),
            ("machines", serde_json::json!(2)),
            ("context", serde_json::json!(2048)),
            ("sessions", serde_json::json!(2)),
            ("sessions", serde_json::json!(0)),
            ("most", serde_json::json!(17)),
            ("drafts", serde_json::json!(0)),
            ("ranges", serde_json::json!([[0, 2]])),
            ("ranges", serde_json::json!([[0, 1], [2, 2]])),
            ("ranges", serde_json::json!([[1, 1], [1, 2]])),
            ("ranges", serde_json::json!([[0, 1], [1, 3]])),
            ("ranges", serde_json::json!([[0, 2], [1, 2]])),
            ("bytes", serde_json::json!([1])),
            ("limits", serde_json::json!([1, 1, 1])),
            ("nodes", serde_json::json!(["a"])),
            ("nodes", serde_json::json!(["a", "a", "c"])),
            (
                "peers",
                serde_json::json!([{"host": "10.0.0.2", "engine": "0".repeat(64)}]),
            ),
            ("host", serde_json::json!("192.0.2.1")),
            ("places", serde_json::json!([1, 2])),
            ("places", serde_json::json!([0, 0])),
            ("places", serde_json::json!([0, 2])),
            ("places", serde_json::json!([0])),
        ] {
            let mut record = serde_json::to_value(&saved).unwrap();
            record[key] = value;
            assert!(
                !serde_json::from_value::<SavedUp>(record)
                    .is_ok_and(|s| s.validate(&o, 2, 2).is_ok()),
                "{key}"
            );
        }
        // (a record of before the engine's plan, with one cut and one peer, is not read)
        let mut legacy = serde_json::to_value(&saved).unwrap();
        legacy["cut"] = 1.into();
        assert!(serde_json::from_value::<SavedUp>(legacy).is_err());
        // Three machines: three stages, two peers, four nodes.
        o.machines = 3;
        o.drafts = 0;
        let three = SavedUp {
            machines: 3,
            ranges: vec![[0, 1], [1, 3], [3, 4]],
            bytes: vec![1, 1, 1],
            limits: vec![2, 2, 2],
            nodes: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            peers: vec![
                Remote {
                    host: "10.0.0.2".parse().unwrap(),
                    engine: o.model_files.clone()
                };
                2
            ],
            drafts: 0,
            places: vec![0, 1, 2],
            ..saved
        };
        three.validate(&o, 4, 2).unwrap();
        // (#200: planned again without the second: two stages, the third machine's place kept)
        let mut left = three.clone();
        left.ranges = vec![[0, 2], [2, 4]];
        (left.bytes, left.limits) = (vec![1, 1], vec![2, 2]);
        left.nodes.remove(1);
        left.peers.remove(0);
        assert!(left.validate(&o, 4, 2).is_err(), "three places");
        left.places = vec![0, 2];
        left.validate(&o, 4, 2).unwrap();
        // (a roster is of every machine, in order, the first the only one without an address)
        let machine = |place: u32, remote: Option<&Remote>| Machine {
            place,
            node: "a".into(),
            member: Member::default(),
            remote: remote.cloned(),
        };
        let far = &three.peers[0];
        left.roster = vec![
            machine(0, None),
            machine(1, Some(far)),
            machine(2, Some(far)),
        ];
        left.validate(&o, 4, 2).unwrap();
        left.roster[1].remote = None;
        assert!(left.validate(&o, 4, 2).is_err());
        left.roster.truncate(1);
        assert!(left.validate(&o, 4, 2).is_err());
        assert!(three.validate(&o, 5, 2).is_err());
        let mut short = serde_json::to_value(&three).unwrap();
        short["peers"] = serde_json::json!([]);
        assert!(
            serde_json::from_value::<SavedUp>(short)
                .unwrap()
                .validate(&o, 4, 2)
                .is_err()
        );
    }

    /// `--machines` takes 1 to 8.
    #[test]
    fn machines_are_one_to_eight() {
        for n in ["0", "9", "x"] {
            let args = ["--model", "org/model", "--machines", n].map(OsString::from);
            assert_eq!(Options::parse_in(&args, None).err().unwrap(), USAGE);
        }
    }

    /// Every stage's engine describes the same boundary, and its residual is as wide as the
    /// config's hidden size; a mismatch names both.
    #[test]
    fn stages_with_different_boundaries_are_refused_with_both_named() {
        let dir = crate::private_tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config":{"hidden_size":8}}"#,
        )
        .unwrap();
        let described = |w: u64| {
            serde_json::json!({"boundary": {"bytes_per_row": 2 * (w + 4), "tokens": false,
                "tensors": [{"name": "residual", "shape": ["rows", w]},
                    {"name": "h", "shape": ["rows", 4]}]}})
        };
        let b = super::boundary_of(&described(8), dir.path()).unwrap();
        assert!(super::same_boundary(&b, &b, false, ("a", "b")).is_ok());
        let e = super::boundary_of(&described(16), dir.path()).unwrap_err();
        assert!(e.contains("16") && e.contains("hidden size of 8"), "{e}");
        let other = super::boundary_of(&described(16), Path::new("/nonexistent")).unwrap();
        let names = ("machine 1 (10.0.0.1)", "machine 2 (10.0.0.2)");
        let e = super::same_boundary(&b, &other, false, names).unwrap_err();
        assert!(
            e.contains("machine 1 (10.0.0.1)") && e.contains("machine 2 (10.0.0.2)"),
            "{e}"
        );
        // (#200: a Mac's stage hands on the residual alone: the same model's beside an NVIDIA
        // machine's pair where they are to hand on that alone, and only there; another model's
        // residual is not, nor one of layers that read the token ids too)
        let alone = |w: u64, tokens: bool| {
            serde_json::json!({"bytes_per_row": 2 * w, "tokens": tokens,
            "backend": "metal", "tensors": [{"name": "residual", "shape": ["rows", w]}]})
        };
        assert!(super::on_metal(&alone(8, false)) && !super::on_metal(&b));
        assert!(super::same_boundary(&b, &alone(8, false), true, names).is_ok());
        assert!(super::same_boundary(&b, &alone(8, false), false, names).is_err());
        assert!(super::same_boundary(&b, &alone(16, false), true, names).is_err());
        assert!(super::same_boundary(&b, &alone(8, true), true, names).is_err());
    }

    /// The sum a file had is told of no other file, nor of the same one written again.
    #[test]
    fn a_programs_sum_is_of_the_file_that_is_there_now() {
        let dir = crate::private_tempdir().unwrap();
        let at = dir.path().join("engine");
        let of = |bytes: &[u8]| starlings_protocol::byte_digest(bytes);
        fs::write(&at, b"one").unwrap();
        assert_eq!(program_sum(&at).unwrap(), of(b"one"));
        assert_eq!(program_sum(&at).unwrap(), of(b"one"));
        thread::sleep(Duration::from_millis(20));
        fs::write(&at, b"two").unwrap();
        assert_eq!(program_sum(&at).unwrap(), of(b"two"));
        let new = dir.path().join("new");
        fs::write(&new, b"six").unwrap();
        fs::rename(&new, &at).unwrap();
        assert_eq!(program_sum(&at).unwrap(), of(b"six"));
        fs::remove_file(&at).unwrap();
        assert!(program_sum(&at).is_err());
    }
    /// The daemon's own listener, asked by commands that take no time at all: as `cli` spaces them
    /// none is turned away, whenever its second begins; without that the ninth is.
    #[test]
    fn a_daemon_turns_none_of_our_commands_away_on_a_fast_machine() {
        use starlings_security::{AdminListener, ListenerBudget, admin_call};
        let ask = |paced: bool, after: u64| {
            let dir = crate::private_tempdir().unwrap();
            let state = dir.path().join("d");
            PrivateDir::ensure(&state).unwrap();
            let listener = AdminListener::bind(&state, ListenerBudget::default()).unwrap();
            let done = AtomicBool::new(false);
            thread::scope(|threads| {
                threads.spawn(|| {
                    while !done.load(Ordering::Relaxed) {
                        match listener.try_accept() {
                            Ok(Some(request)) => {
                                let _ = request.respond(|n: u32| n);
                            }
                            _ => thread::sleep(Duration::from_millis(1)),
                        }
                    }
                });
                thread::sleep(Duration::from_millis(after));
                let mut ended = VecDeque::new();
                let answered = (0..12u32)
                    .filter(|n| {
                        if paced {
                            thread::sleep(ask_wait(&mut ended, Instant::now()));
                        }
                        let said = admin_call::<_, u32>(&state, n);
                        ended.push_back(Instant::now());
                        said == Ok(*n)
                    })
                    .count();
                done.store(true, Ordering::Relaxed);
                answered
            })
        };
        for after in [0, 400, 900] {
            assert_eq!(ask(true, after), 12);
        }
        // (a machine too slow to ask twelve times in a second shows nothing here)
        let began = Instant::now();
        assert!(ask(false, 0) < 12 || began.elapsed() >= Duration::from_secs(1));
    }
    /// A command waits only where its daemon was asked five times in the last second.
    #[test]
    fn a_daemon_is_asked_five_times_in_any_second_and_no_command_waits_for_less() {
        let start = Instant::now();
        let took = Duration::from_millis(50);
        let (mut now, mut ended, mut asked) = (start, VecDeque::new(), Vec::new());
        for k in 0..40 {
            let wait = ask_wait(&mut ended, now);
            assert!(k >= ASKS_A_SECOND || wait.is_zero());
            now += wait;
            asked.push(now);
            now += took;
            ended.push_back(now);
        }
        for five in asked.windows(ASKS_A_SECOND + 1) {
            assert!(five[ASKS_A_SECOND] - five[0] >= Duration::from_secs(1));
        }
        // after a second without any, five go at once again
        now += Duration::from_secs(1);
        for _ in 0..ASKS_A_SECOND {
            assert!(ask_wait(&mut ended, now).is_zero());
            ended.push_back(now);
        }
        assert!(!ask_wait(&mut ended, now).is_zero());
    }

    #[test]
    fn invalid_workloads_are_refused_before_fetch_or_engine_launch() {
        for (flag, value, says) in [
            ("--sessions", "0", "1 to 16 sessions"),
            ("--sessions", "17", "1 to 16 sessions"),
            ("--ctx", "0", "invalid context"),
            ("--ctx", "31", "invalid context"),
            ("--drafts", "8", "invalid context"),
            ("--drafts", "4294967295", "invalid context"),
        ] {
            let args = ["--model", "org/model", flag, value].map(OsString::from);
            let refused = Options::parse_in(&args, None).err().unwrap();
            assert!(refused.contains(says), "{flag} {value}: {refused}");
        }
        options().validate_workload().unwrap();
    }

    /// A state directory refused behind a symlink leaves no empty folder where the link points
    /// (#1192), and one that is taken keeps its parents.
    #[cfg(unix)]
    #[test]
    fn a_refused_state_dir_leaves_no_folder_behind() {
        let dir = crate::private_tempdir().unwrap();
        let target = dir.path().join("target");
        std::fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, dir.path().join("link")).unwrap();
        let state = dir.path().join("link/new/deeper/state");
        assert!(
            super::state_root(&state).is_err(),
            "a state directory under a symlink is refused"
        );
        assert!(
            !target.join("new").exists(),
            "the folders made for it are taken out again"
        );
        let good = dir.path().join("fresh/state");
        super::state_root(&good).unwrap();
        assert!(good.is_dir());
    }

    #[test]
    fn stop_tokens_are_the_end_of_text_and_turn_ids() {
        let dir = crate::private_tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            r#"{"added_tokens":[{"id":7,"content":"<|im_end|>"},{"id":5,"content":"<|endoftext|>"},{"id":6,"content":"<|im_start|>"}]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config":{"eos_token_id":7}}"#,
        )
        .unwrap();
        assert_eq!(super::stop_tokens(dir.path()), vec![5, 7]);
    }
    #[test]
    fn packed_invitations_round_trip() {
        let value = serde_json::json!({"ca": (0..300).map(|i| i % 256).collect::<Vec<_>>(),
            "endpoint": "10.0.0.1:9741", "short": [1, 2, 3], "nested": {"token": vec![7; 32]}});
        let packed = super::pack(value.clone());
        assert!(packed["ca"]["$b64"].is_string());
        assert_eq!(packed["short"], serde_json::json!([1, 2, 3]));
        assert_eq!(super::unpack(packed).unwrap(), value);
        assert_eq!(super::check("a"), super::check("a"));
        assert_ne!(super::check("a b"), super::check("a c"));
        assert_eq!(super::check("x").len(), 19);
        let ca = serde_json::json!({"ca": [1, 2, 3]});
        let cluster = super::cluster_check(&ca);
        assert_eq!((cluster.len(), cluster.split('-').count()), (39, 8));
        assert_eq!(cluster, super::cluster_check(&ca));
        assert_ne!(
            cluster,
            super::cluster_check(&serde_json::json!({"ca": [1, 2, 4]}))
        );
    }

    /// One release across a cluster (#591): the same release passes; another, or none said (a
    /// machine on a release before the check), is refused with both named.
    #[test]
    fn a_cluster_of_two_releases_is_refused_with_both_named() {
        assert_eq!(
            super::release_in("glyd-engine 0.40.0\n").as_deref(),
            Some("0.40.0")
        );
        assert_eq!(
            super::release_in("glyd 0.41.0-rc.1 (abc123)").as_deref(),
            Some("0.41.0-rc.1")
        );
        assert_eq!(super::release_in("no number\n0.1"), None);
        assert!(super::same_release("0.40.0", "0.40.0").is_ok());
        let e = super::same_release("0.40.0", "0.39.2").unwrap_err();
        assert!(
            e.contains("Glyd 0.40.0") && e.contains("Glyd 0.39.2"),
            "{e}"
        );
        let e = super::same_release("0.40.0", "").unwrap_err();
        assert!(
            e.contains("Glyd 0.40.0") && e.contains("before this check"),
            "{e}"
        );
        // (the other machine's string is printed escaped and cut short: no terminal control)
        let e = super::same_release("0.40.0", &format!("0.39\u{1b}[2J{}", "9".repeat(100)))
            .unwrap_err();
        assert!(!e.contains('\u{1b}') && e.contains("\\u{1b}"), "{e}");
        assert!(!e.contains(&"9".repeat(40)), "{e}");
        // (a code from a release before the field reads with none)
        let old: super::ApprovalCode = serde_json::from_value(serde_json::json!({"node": "n",
            "fingerprint": "f", "host": "10.0.0.2", "engine": "0".repeat(64),
            "manifest": "0".repeat(64), "free": 1}))
        .unwrap();
        assert_eq!(old.release, "");
    }
    #[test]
    fn codes_round_trip_and_refuse_junk() {
        let code = super::encode(&serde_json::json!({"a": 1})).unwrap();
        assert_eq!(
            super::decode::<serde_json::Value>(&format!(" {code}\n")).unwrap(),
            serde_json::json!({"a": 1})
        );
        assert!(super::decode::<serde_json::Value>("not base64!").is_err());
    }

    /// A stage whose engine would load another level, layout or FP8 form than the plan's does
    /// not start; two machines' different files are named with what each holds.
    #[test]
    fn a_stage_of_another_level_or_other_files_is_refused_with_both_named() {
        let form = cluster_plan::Form::of("kestrel", false, false).unwrap();
        let described = |level: &str, layout: &str, fp8: &str| serde_json::json!({"model": {"weights": {"level": level, "layout": layout, "fp8": fp8}}});
        assert!(super::same_weights(&form, &described("kestrel", "i6", "gpu"), "x").is_ok());
        for (level, layout, fp8) in [
            ("linnet", "i6", "gpu"),
            ("kestrel", "own", "gpu"),
            ("kestrel", "i6", "coded"),
            ("\u{1b}[2J", "i6", "gpu"),
        ] {
            let e = super::same_weights(
                &form,
                &described(level, layout, fp8),
                "a glyd-v7 pack at linnet",
            )
            .unwrap_err();
            assert!(e.contains("the plan is kestrel (six-bit codes)"), "{e}");
            assert!(e.contains("a glyd-v7 pack at linnet"), "{e}");
            assert!(!e.contains('\u{1b}'), "{e}");
        }
        assert!(super::same_weights(&form, &serde_json::json!({}), "x").is_err());
        let coded = cluster_plan::Form::of("penguin", false, true).unwrap();
        assert!(super::same_weights(&coded, &described("penguin", "mma", "coded"), "x").is_ok());
        let (a, b) = (
            starlings_protocol::byte_digest(b"a"),
            starlings_protocol::byte_digest(b"b"),
        );
        let e = super::different_files(
            ("machine 1", "a glyd-v7 pack at linnet", &a),
            (
                "machine 2 (10.0.0.2)",
                "a glyd-v7 pack at \u{1b}[2Jwren",
                &b,
            ),
            None,
        );
        assert!(
            e.contains("machine 1 has a glyd-v7 pack at linnet (sha256 "),
            "{e}"
        );
        // (#1297: where no file can be named, the whole digests, not a prefix that can look the
        // same)
        assert!(e.contains(a.as_str()) && e.contains(b.as_str()), "{e}");
        let named = super::different_files(
            ("this machine", "a release", &a),
            ("the first machine", "a release", &b),
            Some("different bytes in model-00002.safetensors".into()),
        );
        assert!(
            named.contains(
                "this machine has a release; the first machine has a release \
                 (different bytes in model-00002.safetensors)"
            ),
            "{named}"
        );
        assert!(!named.contains(&a.as_str()[..12]), "{named}");
        assert!(
            e.contains("machine 2 (10.0.0.2) has a glyd-v7 pack at \\u{1b}[2Jwren"),
            "{e}"
        );
        assert!(!e.contains('\u{1b}'), "{e}");
        assert!(
            super::different_files(("a", "", &a), ("b", "x", &b), None)
                .contains("an older release")
        );
    }

    /// A plan whose form is not one a stage loads, or whose nodes or hosts are not names
    /// and addresses, is refused as it is read, in words that hold nothing of it.
    #[test]
    fn a_plan_code_of_another_form_node_or_host_is_refused_as_read() {
        let good = serde_json::json!({"nodes": ["0b1c-ff", "a2"], "hosts": ["10.0.0.1", "10.0.0.2"],
            "members": [], "boundary": {}, "form": {"level": "kestrel", "layout": "i6"}});
        let code = |v: &serde_json::Value| super::encode(v).unwrap();
        let plan: PlanCode = super::decode(&code(&good)).unwrap();
        assert_eq!(
            plan.form,
            cluster_plan::Form::of("kestrel", false, false).unwrap()
        );
        assert!(plan.nodes.iter().all(|n| super::node_name(n)));
        for (key, value) in [
            ("form", serde_json::json!({"level": "owl", "layout": "i6"})),
            (
                "form",
                serde_json::json!({"level": "kestrel\u{1b}[2J", "layout": "i6"}),
            ),
            (
                "form",
                serde_json::json!({"level": "kestrel", "layout": "i6\u{1b}]0;x\u{7}"}),
            ),
            (
                "form",
                serde_json::json!({"level": "kestrel", "layout": "--fp8-coded"}),
            ),
            (
                "hosts",
                serde_json::json!(["10.0.0.1\u{1b}[2J", "10.0.0.2"]),
            ),
        ] {
            let mut bad = good.clone();
            bad[key] = value;
            let e = super::decode::<PlanCode>(&code(&bad)).err().unwrap();
            assert_eq!(e, "not a code from the other machine");
        }
        // (node names are checked where the code is used: a name with an escape is none)
        assert!(!super::node_name("a\u{1b}[2J"));
        assert!(!super::node_name(""));
        assert!(!super::node_name(&"a".repeat(129)));
        assert!(super::node_name("5f0e-11:ab"));
    }

    /// The latest start's reason, and the engine's refusal before the lines it wrote around it.
    #[test]
    fn why_a_stage_did_not_load_is_its_last_starts() {
        let old = "DAEMON_READY: a\nSTAGE_ENGINE_REFUSED step=prepare error=\"old\"\n";
        assert_eq!(why_not_loaded(old).unwrap(), "step=prepare error=\"old\"");
        let died = format!("{old}DAEMON_READY: a\nSTAGE_ENGINE_SAID one\nSTAGE_ENGINE_SAID two\n");
        assert_eq!(
            why_not_loaded(&died).unwrap(),
            "the engine ended: one / two"
        );
        let both = format!(
            "{old}DAEMON_READY: a\nSTAGE_MODEL_FILES: b.safetensors\nSTAGE_ENGINE_SAID two\n"
        );
        assert_eq!(why_not_loaded(&both).unwrap(), "b.safetensors");
        assert_eq!(why_not_loaded(&format!("{old}DAEMON_READY: a\n")), None);
    }

    /// #1297: the plan's digest covers its level and form, every stage's layers, every machine's
    /// address (#1316) and the model files; a stage whose sample names another plan, or none, is refused with both named.
    #[test]
    fn a_stage_serving_another_plan_is_refused_with_both_named() {
        let files = starlings_protocol::byte_digest(b"files");
        let wren = cluster_plan::Form::of("wren", false, false).unwrap();
        let kestrel = cluster_plan::Form::of("kestrel", false, false).unwrap();
        let ranges = [[0, 3], [3, 6], [6, 8]];
        let hosts: Vec<std::net::IpAddr> = ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
            .iter()
            .map(|h| h.parse().unwrap())
            .collect();
        let check = super::plan_check(&wren, &ranges, &hosts, &files).unwrap();
        assert_eq!(
            check,
            super::plan_check(&wren, &ranges, &hosts, &files).unwrap()
        );
        // (#1316: a machine's address changed in the plan is another plan check)
        let mut moved = hosts.clone();
        moved[2] = "10.0.0.9".parse().unwrap();
        for other in [
            super::plan_check(&kestrel, &ranges, &hosts, &files).unwrap(),
            super::plan_check(&wren, &[[0, 4], [4, 6], [6, 8]], &hosts, &files).unwrap(),
            super::plan_check(&wren, &ranges, &moved, &files).unwrap(),
            super::plan_check(
                &wren,
                &ranges,
                &hosts,
                &starlings_protocol::byte_digest(b"x"),
            )
            .unwrap(),
        ] {
            assert_ne!(other, check);
        }
        let sample = |profiles: &[String]| serde_json::json!({"state": "ready", "backends": [{"execution_profiles": profiles}]});
        let profiles = |form: &cluster_plan::Form, plan: &Digest, layers: [u32; 2]| {
            let mut p = vec!["glyd-range".to_owned()];
            p.extend(crate::stage::plan_profiles(
                plan,
                layers,
                &form.layout,
                form.fp8_coded,
                form.kept(2),
            ));
            p
        };
        let place = "machine 3 (10.0.0.3)";
        let ours = (&check, [6, 8], &wren, None);
        super::same_plan(&sample(&profiles(&wren, &check, [6, 8])), ours, place).unwrap();
        // (the plan that machine got was changed to kestrel: it planned and loaded kestrel)
        let theirs = super::plan_check(&kestrel, &ranges, &hosts, &files).unwrap();
        let e = super::same_plan(&sample(&profiles(&kestrel, &theirs, [6, 8])), ours, place)
            .unwrap_err();
        assert!(
            e.contains(&format!(
                "machine 3 (10.0.0.3) serves another plan than this machine's: it loaded layers \
                 6..8:i6 (plan check {})",
                super::short(&theirs)
            )),
            "{e}"
        );
        assert!(
            e.contains(&format!(
                "this machine planned layers 6..8 there at wren (four-bit codes) (plan check {})",
                super::short(&check)
            )),
            "{e}"
        );
        // (the same plan check, other layers loaded: compared, not only printed)
        let e =
            super::same_plan(&sample(&profiles(&wren, &check, [5, 8])), ours, place).unwrap_err();
        assert!(
            e.contains(
                "machine 3 (10.0.0.3) says it serves this machine's plan but loaded layers 5..8"
            ),
            "{e}"
        );
        let e = super::same_plan(&sample(&profiles(&kestrel, &check, [6, 8])), ours, place)
            .unwrap_err();
        assert!(e.contains("but loaded layers 6..8:i6"), "{e}");
        let e = super::same_plan(&sample(&["glyd-range".into()]), ours, place).unwrap_err();
        assert!(e.contains("sent no plan check"), "{e}");
        // (what another machine says is printed escaped)
        let e = super::same_plan(
            &sample(&[format!("{}\u{1b}[2J", crate::routes::PLAN_PROFILE)]),
            ours,
            place,
        )
        .unwrap_err();
        assert!(!e.contains('\u{1b}'), "{e}");
    }

    /// #1297: a join code's machine count past eight is refused as it is read.
    #[test]
    fn a_join_codes_machine_count_past_eight_is_refused_as_read() {
        let mut o = options();
        o.context = 1024;
        o.drafts = 0;
        for machines in [1, 2, 8] {
            o.machines = machines;
            o.validate_workload().unwrap();
        }
        for machines in [0, 9, u32::MAX] {
            o.machines = machines;
            let e = o.validate_workload().unwrap_err();
            assert!(e.contains("glyd cluster runs 2 to 8"), "{e}");
        }
    }
}
