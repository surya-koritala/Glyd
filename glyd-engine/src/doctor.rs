//! `glyd doctor` (ROADMAP P10): what this machine has and what it can run, said as checks, each with the one line that fixes it, and the same as one JSON
//! bundle a user attaches to an issue (`--json`; `--bundle [FILE]` writes it to a file). The probing (`Facts::probe`) is apart from the checking (`checks`),
//! which is a pure function of the facts, so every failure of the install matrix is a unit test; the bundle's text goes through `redact` (tokens, keys and the
//! home folder) before it leaves.

use crate::args::Args;
use crate::dev::{Dev, Gpu};
use crate::plan::{self, LoadPlan, Machine};
use crate::ui::{gb, gib};
use crate::{hub, machine, store};
use std::path::{Path, PathBuf};

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The bundle's schema, its `schema` member.
pub const SCHEMA: &str = "glyd-doctor/1";
/// The small model the sample plan is made for: Granite 4.2 3B (released 2026-08-07, inside the six months of the catalog's date: a test in src/models.rs holds
/// it there), whose config.json is in the binary, in its recorded header, so the plan needs no network.
pub(crate) const SAMPLE_MODEL: &str = "ibm-granite/granite-4.2-3b";
const SAMPLE_HEADER: &str = include_str!("../tests/fixtures/headers/granite-4.2-3b.json");

/// The sample's config.json, as its recorded header holds it.
fn sample_config() -> String {
    serde_json::from_str::<serde_json::Value>(SAMPLE_HEADER).ok().and_then(|h| h["config"].as_str().map(str::to_string)).unwrap_or_default()
}

/// The sample given to the planner by its recorded header, its tensors too, until this is dropped: a plan made then reads nothing on this computer and asks nothing of
/// the network.
fn sample_given() -> plan::GivenFor {
    let table = serde_json::from_str(SAMPLE_HEADER).ok().and_then(|h: serde_json::Value| crate::sizes::groups_of(&h)).map(|g| crate::sizes::Table::expand(&g));
    plan::GivenFor::new(plan::Given { model: SAMPLE_MODEL.into(), config: sample_config(), table, machine: None, packs: None })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Fine.
    Ok,
    /// Worth knowing, not a failure (cuBLAS absent, a port taken that a run does not need, a model too big for this GPU).
    Note,
    /// Something a run needs is missing or wrong: `doctor` exits 1.
    Fail,
}

impl Status {
    fn word(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Note => "note",
            Status::Fail => "fail",
        }
    }
}

/// What Glyd can do itself about a check, where a person asks for it on the screen of Glyd Code (src/service/health.rs), each with what it is about.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "name", rename_all = "lowercase")]
pub enum Mend {
    /// The background service, which is set up, started.
    Start,
    /// The package of GPU kernels that this GPU takes, fetched.
    Kernels { package: &'static str, bytes: u64 },
    /// Downloads that were cut off, taken away or gone on with.
    Downloads,
    /// The release that is downloaded already, put in place.
    Install { version: String },
}

/// One thing checked: its place in the failure matrix (`id`), the label of its line, what was found, and where it failed or is worth a note, the one line that fixes it and
/// what of that Glyd can do itself. Its name for a person and what is wrong in a sentence of theirs are `plain`'s.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub id: &'static str,
    pub label: &'static str,
    pub status: Status,
    pub found: String,
    pub fix: Option<String>,
    pub mend: Option<Mend>,
    /// It asks something of a person: a failure, or a note of `ASKS`. The other notes are worth knowing.
    pub asks: bool,
}

/// The notes that a person should look at, beside the failures: a model may not run or load, room is short, or something waits for them.
const ASKS: &[&str] = &["gpu", "commit", "plan", "cache", "models", "unfinished", "service", "update"];

fn check(id: &'static str, label: &'static str, status: Status, found: impl Into<String>, fix: Option<&str>) -> Check {
    let asks = status == Status::Fail || status == Status::Note && ASKS.contains(&id);
    Check { id, label, status, found: found.into(), fix: fix.map(str::to_string), mend: None, asks }
}

impl Check {
    fn mended_by(self, mend: Option<Mend>) -> Check {
        Check { mend, ..self }
    }

    /// A note that asks nothing of anybody here.
    fn informs(self) -> Check {
        Check { asks: false, ..self }
    }

    /// The check as a screen shows it and as `--json` says it.
    pub fn json(&self) -> serde_json::Value {
        let (title, wrong, todo) = plain(self.id);
        let wrong = (self.asks && !wrong.is_empty()).then_some(wrong);
        let todo = (wrong.is_some() && self.mend.is_none() && !todo.is_empty()).then_some(todo);
        serde_json::json!({
            "id": self.id, "label": self.label, "title": title, "status": self.status.word(), "asks": self.asks, "wrong": wrong, "todo": todo, "found": self.found, "fix": self.fix, "mend": self.mend,
        })
    }
}

/// What a check is called for a person who has not read the page of it (docs/doctor.md), what is wrong where it asks something of them, and what they can do where Glyd cannot
/// do it for them (`Mend`). (The words of a line that is always fine
/// or that only informs are none.)
pub fn plain(id: &str) -> (&'static str, &'static str, &'static str) {
    PLAIN.iter().find(|p| p.0 == id).map_or(("", "", ""), |p| (p.1, p.2, p.3))
}

const PLAIN: &[(&str, &str, &str, &str)] = &[
    ("system", "This computer", "", ""),
    ("cpu", "Processor", "", ""),
    (
        "gpu",
        "Graphics card",
        "Glyd finds no graphics card that it can use.",
        "Install the newest driver of your graphics card, restart the computer, and look again. Until then models run on the processor, which is slow.",
    ),
    (
        "gpu-age",
        "Age of the graphics card",
        "This graphics card is older than those that Glyd runs on.",
        "Glyd needs an NVIDIA card of the RTX 20 series or a newer one to be fast.",
    ),
    (
        "driver",
        "Driver of the graphics card",
        "The driver is older than Glyd needs.",
        "Update the driver of your graphics card, restart the computer, and look again.",
    ),
    (
        "kernels",
        "Glyd's part for the graphics card",
        "The part of Glyd that runs on this graphics card is missing.",
        "This Glyd has no part for this card. Update Glyd, and look again.",
    ),
    ("wddm", "Windows and the graphics card", "", ""),
    ("gpus", "Several graphics cards", "", ""),
    ("layout", "How weights are packed", "", ""),
    (
        "gpu-library",
        "Library for the graphics card",
        "The library that was named for it does not load.",
        "Take the setting GLYD_GPU_LIB out, and start Glyd again.",
    ),
    ("cublas", "NVIDIA's cuBLAS", "", ""),
    ("backend-cuda", "NVIDIA cards", "", ""),
    ("backend-rocm", "AMD cards", "", ""),
    ("backend-metal", "Apple's graphics", "", ""),
    ("backend-cpu", "Without a graphics card", "", ""),
    (
        "machine",
        "Kind of computer",
        "Glyd does not run on this kind of card or processor.",
        "Glyd runs on NVIDIA cards, on a Mac's own graphics and, as a preview, on AMD cards.",
    ),
    ("budget", "Room on the graphics card", "", ""),
    ("shared-memory", "One memory for the card and the computer", "", ""),
    ("ram", "Memory", "", ""),
    (
        "commit",
        "Room that Windows gives",
        "Windows may run out of room while a large model loads.",
        "Let Windows choose the size of its page file (Advanced system settings, Performance, Advanced, Virtual memory).",
    ),
    ("memlock", "Memory that may be held in place", "", ""),
    ("topology", "Connections of the cards", "", ""),
    ("plan", "A small model, as a test", "Even a small model does not fit.", "Close other programs that use the graphics card, or choose a smaller model."),
    ("cache", "Disk for prepared models", "It is nearly full.", "Make room on the disk: under Your models you can remove those that you do not use."),
    ("models", "Disk for downloads", "It is nearly full.", "Make room on the disk: under Your models you can remove those that you do not use."),
    ("cached", "Models on this computer", "", ""),
    ("unfinished", "Downloads that were cut off", "They take room on your disk.", ""),
    ("hub-token", "Hugging Face account", "", ""),
    (
        "hub",
        "Hugging Face",
        "It cannot be reached, so nothing can be downloaded.",
        "See whether this computer is on the internet. The models that are here work without it.",
    ),
    ("proxy", "Proxy", "What is set for it is not a proxy's address.", "Take the setting for the proxy out, or give it an address like http://NAME:PORT."),
    (
        "certificates",
        "Certificates",
        "A file that was named for them cannot be used.",
        "Take the setting that names the file out, or name a file that is there.",
    ),
    ("service", "Background service", "It is set up, and does not run.", ""),
    ("service-port", "Port of the background service", "", ""),
    ("server-port", "Port of a model's server", "", ""),
    ("update", "Version of Glyd", "A newer one is downloaded, and waits to be put in place.", ""),
];

/// A folder and the disk space free where it is (or would be).
#[derive(Clone, Debug)]
pub struct Dir {
    pub path: String,
    pub free: Option<u64>,
}

/// How this program reaches other computers (src/net.rs): what `doctor` shows of a network with a proxy, its own certificate authority or a mirror.
#[derive(Clone, Debug)]
pub struct Network {
    /// The proxy the Hub's address is asked through, as (the variable that names it, its address without the user and password); Err: the variable holds no
    /// proxy's address.
    pub proxy: Result<Option<(String, String)>, String>,
    /// The sources of the certificate authorities, each with the certificates it gave.
    pub ca: Vec<(String, usize)>,
    /// The files and folders named for certificate authorities that could not be used.
    pub ca_problems: Vec<String>,
}

impl Network {
    /// The network of this process, for a request to `endpoint`.
    pub fn probe(endpoint: &str) -> Network {
        let roots = crate::net::roots();
        Network {
            proxy: crate::net::route(endpoint).map(|v| v.map(|v| (v.var.to_string(), v.shown))),
            ca: roots.sources.clone(),
            ca_problems: roots.problems.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum HubState {
    /// Nothing is asked of the network: what said so (`--offline`, GLYD_OFFLINE, HF_HUB_OFFLINE).
    Offline(&'static str),
    /// The Hub answered: its address (HF_ENDPOINT's where a mirror is named), without any user and password in it.
    Reachable(String),
    Unreachable(String, String),
}

/// A port this program uses, and who holds it.
#[derive(Clone, Debug)]
pub struct Listener {
    pub port: u16,
    pub role: &'static str,
    /// None: free; Some(who): held (who: the program, where the system says).
    pub held_by: Option<String>,
    /// What holds it is this account's own service.
    pub ours: bool,
}

/// The background service of this account.
#[derive(Clone, Debug)]
pub struct Background {
    pub port: u16,
    pub running: bool,
    /// Whether it starts at login; None: it is not installed.
    pub login: Option<bool>,
}

/// A model in a cache and the bytes it takes there.
#[derive(Clone, Debug)]
pub struct Cached {
    pub name: String,
    pub bytes: u64,
}

/// Everything `doctor` reads of the machine, so that what it concludes is a function of these.
#[derive(Clone, Debug)]
pub struct Facts {
    pub os: String,
    pub arch: String,
    /// The kernel's release (`os::kernel_release`); None where the system does not say.
    pub kernel: Option<String>,
    /// The processor's name (`os::cpu_name`); None where the system does not say.
    pub cpu: Option<String>,
    /// The threads this process may run on (`std::thread::available_parallelism`).
    pub threads: Option<usize>,
    pub gpus: Result<Vec<Gpu>, String>,
    pub library: Result<String, String>,
    pub cublas: Option<String>,
    /// The computer's memory: (total, available), bytes.
    pub ram: Option<(u64, u64)>,
    pub cache: Dir,
    pub models: Dir,
    pub hub_token: bool,
    pub hub: HubState,
    pub network: Network,
    pub listeners: Vec<Listener>,
    pub hub_models: Vec<Cached>,
    pub packed_models: Vec<Cached>,
    /// The GPUs this program runs on here are AMD's, through HIP's runtime (src/vendor).
    pub hip: bool,
    /// This program has kernels for AMD's GPUs (GLYD_HIP at its build).
    pub amd_kernels: bool,
    /// What of AMD's is on this computer, by Linux's own list, and what stands between it and Glyd (src/amd.rs).
    pub amd: crate::amd::State,
    /// A GPU of the machine runs under Windows' WDDM (dev.rs `Dev::wddm`).
    pub wddm: bool,
    /// What all programs hold of the GPU a run takes, where it is under WDDM (dev.rs `Dev::held`).
    pub held: Option<u64>,
    /// What programs may commit on Windows and what is free of it (`os::commit`), and how its page file is set (`room::page_file`); None elsewhere.
    pub commit: Option<(u64, u64)>,
    pub page_file: Option<crate::room::PageFile>,
    /// The system's limit of memory locked in RAM (`--load-mode lock`).
    pub memlock: crate::os::LockLimit,
    /// The machine's links (`topology::probe`: Linux's sysfs; empty elsewhere).
    pub topology: crate::topology::Topology,
    /// The Mac's GPU as Metal says it (`runtime::metal::probe`); None elsewhere.
    pub apple: Option<crate::runtime::metal::AppleGpu>,
    /// The packages of GPU kernels asked in processes of their own (`backend::Listed::doctor`): for each GPU whether one runs there, and what each is worth.
    /// Empty: no GPU, or a build with no packages to ask.
    pub kernels: Vec<(bool, String)>,
    /// The package that `glyd backend fetch` would get for a GPU that no package here runs on: its name and its bytes.
    pub to_fetch: Option<(&'static str, u64)>,
    pub background: Background,
    /// The downloads of models that are not whole (src/unfinished.rs).
    pub unfinished: Vec<crate::unfinished::Part>,
    /// A later release that is downloaded and waits beside this install.
    pub staged: Option<String>,
}

fn dir_of(p: &Path) -> Dir {
    let mut q = p.to_path_buf();
    while !q.exists() && q.pop() {}
    Dir { path: p.display().to_string(), free: hub::disk_free(&q) }
}

/// `MemTotal` and `MemAvailable` of a /proc/meminfo's text, in bytes.
pub fn parse_ram(text: &str) -> Option<(u64, u64)> {
    let kb = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024));
    Some((kb("MemTotal:")?, kb("MemAvailable:")?))
}

/// The `system` line: the operating system, its kernel's release and the architecture; `unknown` for a kernel the system does not say.
pub fn system_line(os: &str, kernel: Option<&str>, arch: &str) -> String {
    format!("{os}, kernel {}, {arch}", kernel.unwrap_or("unknown"))
}

/// The `CPU` line: the processor's model and the threads the process may run on; `unknown` for what the system does not say.
pub fn cpu_line(model: Option<&str>, threads: Option<usize>) -> String {
    let n = threads.map_or("unknown".to_string(), |n| n.to_string());
    format!("{}, {n} thread{}", model.unwrap_or("unknown"), if threads == Some(1) { "" } else { "s" })
}

fn bytes_in(dir: &Path) -> u64 {
    std::fs::read_dir(dir).map_or(0, |d| {
        d.flatten()
            .map(|e| match e.metadata() {
                Ok(m) if m.is_dir() => bytes_in(&e.path()),
                Ok(m) => m.len(),
                Err(_) => 0,
            })
            .sum()
    })
}

/// The models in the Hub's cache (`models--ORG--NAME`: the blobs are the bytes) and the packed copies of this program's cache, the largest first, at most 40.
fn cached_models(hub_dir: &Path, packed_dir: &Path) -> (Vec<Cached>, Vec<Cached>) {
    let list = |dir: &Path, blobs: bool| -> Vec<Cached> {
        let mut v: Vec<Cached> = std::fs::read_dir(dir)
            .map(|d| {
                d.flatten()
                    .filter(|e| e.path().is_dir() && !e.file_name().to_string_lossy().starts_with('.'))
                    .map(|e| {
                        let n = e.file_name().to_string_lossy().into_owned();
                        let name = n.strip_prefix("models--").map_or(n.clone(), |r| r.replace("--", "/"));
                        Cached { name, bytes: bytes_in(&if blobs { e.path().join("blobs") } else { e.path() }) }
                    })
                    .collect()
            })
            .unwrap_or_default();
        v.sort_by_key(|c| std::cmp::Reverse(c.bytes));
        v.truncate(40);
        v
    };
    (list(hub_dir, true), list(packed_dir, false))
}

/// The ports a run, a server and the service use here: the service's (GLYD_SERVICE_PORT, else its default) and the first a server tries (8000).
fn listeners() -> Vec<Listener> {
    let service = std::env::var("GLYD_SERVICE_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(crate::service::DEFAULT_PORT);
    [(service, "the service (glyd service)"), (8000, "a server (glyd serve; the next free port up to 8020 where this is taken)")]
        .into_iter()
        .map(|(port, role)| {
            let free = std::net::TcpListener::bind(("127.0.0.1", port)).is_ok();
            Listener {
                port,
                role,
                held_by: (!free).then(|| crate::service::port_owner(port).unwrap_or_else(|| "a program the system does not name".to_string())),
                ours: !free && role.starts_with("the service") && crate::service::verified(port),
            }
        })
        .collect()
}

impl Facts {
    pub fn probe() -> Facts {
        // (no driver to ask, or one that shows no GPU: no GPU, where the CPU backend runs; a driver that answers with an error is the GPU's failure)
        let gpus = match Dev::probe_all() {
            Ok(all) if machine::pick(&all).is_some() => Ok(all),
            Ok(_) => Ok(Vec::new()),
            Err(e) if e.kind == crate::ffi::Kind::NoDriver => Ok(Vec::new()),
            Err(e) => Err(e.msg),
        };
        let wddm = gpus.as_ref().is_ok_and(|all| all.iter().any(|g| Dev::wddm(g.ordinal)));
        let held = gpus.as_ref().ok().and_then(|all| all.iter().max_by_key(|g| g.free)).filter(|_| wddm).and_then(|g| Dev::held(g.ordinal));
        // (how its GPUs meet, by the driver, with the rates a plan measured before; the doctor measures none)
        let mut topology = crate::topology::probe();
        if let Ok(all) = &gpus {
            topology.pairs = crate::topology::pairs_of(&all.iter().map(|g| (g.ordinal, g.name.clone())).collect::<Vec<_>>(), false);
        }
        let (hub_dir, cache) = (hub::hub_cache(), store::cache_root());
        let (hub_models, packed_models) = cached_models(&hub_dir, &store::packed_root());
        let h = hub::Hub::from_env();
        let endpoint = crate::net::shown(h.endpoint());
        let hub_state = if let Some(by) = crate::net::offline() {
            HubState::Offline(by)
        } else {
            match h.list("Qwen/Qwen3.5-0.8B", "main") {
                Ok(_) => HubState::Reachable(endpoint),
                Err(e) => HubState::Unreachable(endpoint, e.to_string()),
            }
        };
        let network = Network::probe(h.endpoint());
        let packages = gpus.as_ref().is_ok_and(|all| !all.is_empty()).then(crate::backend::listed).flatten();
        let listeners = listeners();
        let service = listeners.iter().find(|l| l.role.starts_with("the service"));
        let background = Background {
            port: service.map_or(crate::service::DEFAULT_PORT, |l| l.port),
            running: service.is_some_and(|l| l.ours),
            login: crate::service::at_login(),
        };
        Facts {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            kernel: crate::os::kernel_release(),
            cpu: crate::os::cpu_name(),
            threads: std::thread::available_parallelism().ok().map(|n| n.get()),
            gpus,
            library: crate::ffi::Lib::find().map(|l| l.path.clone()).map_err(|e| e.msg),
            cublas: crate::ffi::Blas::find().map(|b| b.path.clone()),
            // (the total from /proc/meminfo; what is available from offload::host_memory, the planner's own probe, which a cgroup's limit lowers)
            ram: crate::os::meminfo().and_then(|t| parse_ram(&t)).map(|(total, avail)| (total, crate::offload::host_memory().unwrap_or(avail))),
            cache: dir_of(&cache),
            models: dir_of(&hub_dir),
            hub_token: h.has_token(),
            hub: hub_state,
            network,
            listeners,
            unfinished: crate::unfinished::scan(&hub_dir, crate::service::now_secs()),
            background,
            staged: crate::update_check::staged(),
            hub_models,
            packed_models,
            hip: crate::vendor::amd(),
            amd_kernels: crate::backend::makes(plan::Vendor::Amd),
            amd: crate::amd::state(),
            wddm,
            held,
            commit: crate::os::commit(),
            page_file: crate::os::page_files().map(|l| crate::room::page_file(&l)),
            memlock: crate::os::lock_limit(),
            topology,
            apple: crate::runtime::metal::probe(),
            to_fetch: packages.as_ref().and_then(|l| l.to_fetch()).map(|m| (m.name, m.size)),
            kernels: packages.map(|l| l.doctor()).unwrap_or_default(),
        }
    }

    /// This computer as the planner sees it (what `Machine::probe` makes of the same facts).
    pub fn machine(&self) -> Machine {
        let vendor = if self.hip { plan::Vendor::Amd } else { plan::Vendor::Nvidia };
        let devices: Vec<plan::Device> = self
            .gpus
            .as_ref()
            .map(|all| {
                let listed = |g: &Gpu| plan::Device::listed(g.name.clone(), vendor, g.cc, g.total, g.free, g.driver);
                all.iter().map(|g| plan::Device { unified: listed(g).unified || g.shares.is_some(), ..listed(g) }).collect()
            })
            .unwrap_or_default();
        // (the driver's word for every pair, where it was asked; else the GPUs' class's, as a described machine's)
        let pairs = self.topology.pairs.clone();
        let peer = if pairs.is_empty() { plan::peer_by_class(&devices) } else { pairs.iter().all(|p| p.direct) };
        Machine {
            name: "this computer".into(),
            devices,
            ram_free: self.ram.map_or(8 << 30, |r| r.1),
            ram_total: self.ram.map_or(8 << 30, |r| r.0),
            ram_bandwidth: 50.0,
            cores: self.threads.unwrap_or(4),
            arch: self.arch.clone(),
            peer,
            pairs,
        }
    }
}

/// What the GPU line says where there is none: the CPU backend runs the models (src/runtime/cpu.rs).
pub const NO_GPU: &str = "none found: models run on the CPU backend here (correct and slow); a GPU needs its driver";

/// What the GPU line says on a Mac, where no NVIDIA GPU is looked for: the CPU backend runs the models, and the Apple GPU's backend (Metal) is to come.
pub const MAC_GPU: &str = "none the engine runs on: on a Mac whose GPU Metal does not name, models run on the CPU backend (correct and slow)";

/// The GPU line's fix on a Mac: nothing to install (no NVIDIA driver is for it); where the Metal backend stands.
pub const MAC_GPU_FIX: &str = "Nothing to install: a model whose layers are all built for the Apple GPU (the Metal backend) runs there at penguin, kestrel, linnet and wren, any other on the CPU backend; glyd fit MODEL says which before a download, and --device cpu runs any model on the CPU";

/// The GPU line's words where no GPU is usable, and its fix, on the system `os` (`std::env::consts::OS`): a Mac's say the CPU backend runs the models
/// and Metal runs those it can, never an NVIDIA driver to install, with the Apple GPU Metal found (its unified memory of `total` bytes and its working-set
/// limit); elsewhere the failure matrix's (`MATRIX[0]`).
pub fn no_gpu_words(os: &str, found: String, apple: Option<&crate::runtime::metal::AppleGpu>, total: Option<u64>) -> (String, &'static str) {
    match (os == "macos", apple) {
        (true, Some(g)) => (
            format!(
                "{}; models whose layers are all built for it run on it (the Metal backend), the others on the CPU backend (correct and slow)",
                g.line(total)
            ),
            MAC_GPU_FIX,
        ),
        (true, None) => (MAC_GPU.to_string(), MAC_GPU_FIX),
        (false, _) => (found, MATRIX[0].fix),
    }
}

/// What the CPU backend's line says: it is built, and when it runs.
pub const CPU_BACKEND: &str = "built: a model of a described family runs whole on the CPU, the release's weights as stored, correct and slow \
     (the default where no GPU is found; --device cpu where there is one)";

/// The CPU backend's plan of the sample model on a machine with no GPU (`plan::cpu_fit`), or why it does not fit.
pub fn sample_cpu(m: &Machine) -> Result<plan::CpuFit, String> {
    let c = crate::support::parsed(&sample_config(), SAMPLE_MODEL).map_err(|r| r.what)?;
    let sh = plan::Shape::from_model(&c)?;
    plan::cpu_fit(&sh, m.ram_free, None, sh.max_ctx)
}

/// The plan `run` would load for the sample model on this machine (the level the ladder takes), or why none fits.
pub fn sample_plan(m: &Machine) -> Result<LoadPlan, String> {
    let a = Args::from(["fit".to_string(), SAMPLE_MODEL.to_string()]);
    let _given = sample_given();
    // (the sample's config.json parsed once)
    let c = crate::support::parsed(&sample_config(), SAMPLE_MODEL).map_err(|r| r.what)?;
    let row = crate::support::row(crate::support::family_in(&c, SAMPLE_MODEL).map_err(|r| r.what)?);
    let sh = plan::Shape::from_model(&c)?;
    match plan::exact_options(&a, SAMPLE_MODEL, &c, None, row, &sh, m, 1, true, plan::POSITIONS) {
        Some((options, refusals)) => match plan::choose(&options, plan::TARGET_CTX) {
            Some(c) => c.load.ok_or_else(|| "no plan".to_string()),
            None => Err(refusals.into_iter().next().map_or_else(|| "nothing fits".to_string(), |r| format!("{} ({})", r.what, r.fix))),
        },
        None => Err("this machine has no GPU to plan for".to_string()),
    }
}

/// A failure class of the install matrix: what goes wrong, the check that finds it, and its one-line fix. The matrix is the contract that no refusal or error
/// class of `run`, `serve` and `service` is undiagnosable (tests: every check named here is made, and fails, for the facts that cause it).
pub struct Failure {
    pub class: &'static str,
    pub check: &'static str,
    pub fix: &'static str,
}

/// The fix of a GPU no package of kernels runs on (#160).
const KERNELS_FIX: &str = "glyd backend fetch gets this GPU's kernels; glyd backend list says what each package lacks here";
const PROXY_FIX: &str = "Set it to the proxy's address: HTTPS_PROXY=http://HOST:PORT (http://USER:PASSWORD@HOST:PORT where it asks for them), or unset it";
const CA_FIX: &str =
    "Name a PEM file of certificates (BEGIN CERTIFICATE blocks) in SSL_CERT_FILE, or a folder of them in SSL_CERT_DIR; unset a variable that names nothing";

/// The GPU line's fix in an AMD build (`MATRIX[0]`'s is NVIDIA's).
const AMD_GPU_FIX: &str = "Check that Linux shows the card (ls /dev/kfd /dev/dri) and that you may open it (the groups render and video); in a container give it the GPU (--device /dev/kfd --device /dev/dri); an empty HIP_VISIBLE_DEVICES hides every GPU";

pub const MATRIX: &[Failure] = &[
    Failure {
        class: "no NVIDIA driver, or no GPU visible to the process",
        check: "gpu",
        fix: "Check nvidia-smi; install a current NVIDIA driver (glyd doctor names the oldest this build runs on); in a container give it the GPU (--gpus all); an empty CUDA_VISIBLE_DEVICES hides every GPU",
    },
    Failure { class: "GPU older than Turing", check: "gpu-age", fix: "Nothing on this card: T4, RTX 20 series and later, A10, A100, L4, L40S and H100 run" },
    Failure { class: "driver older than the engine's kernels", check: "driver", fix: "Update the NVIDIA driver to the version `glyd doctor` names (sudo ubuntu-drivers install, then reboot)" },
    Failure { class: "GPU library not found", check: "gpu-library", fix: "Unset GLYD_GPU_LIB, which names a GPU library that does not load: the engine runs its own kernels without one" },
    Failure {
        class: "AMD or Apple GPU, or an Arm computer",
        check: "machine",
        fix: "The engine runs on NVIDIA GPUs on x86-64 (AMD: a preview; Apple and Arm: ROADMAP V3 and P18)",
    },
    Failure {
        class: "the computer's memory is too small for a mixture of experts' experts",
        check: "ram",
        fix: "A smaller model or a lower level, more memory, or --host-memory GIB for what the experts may take",
    },
    Failure {
        class: "the disk is nearly full",
        check: "cache",
        fix: "Free space, or GLYD_CACHE=/big/drive for packed models and HF_HOME=/big/drive for downloads",
    },
    Failure { class: "the models' disk is nearly full", check: "models", fix: "Free space, or HF_HOME=/big/drive" },
    Failure { class: "a gated model asks for a token", check: "hub-token", fix: "Accept the model's licence on its page, then glyd login (or set HF_TOKEN)" },
    Failure {
        class: "the Hub is not reachable",
        check: "hub",
        fix: "Check the network, GLYD_IPV4=1; behind a proxy HTTPS_PROXY=http://HOST:PORT, its certificate authority in SSL_CERT_FILE, HF_ENDPOINT for a mirror; a downloaded model runs with --offline",
    },
    Failure {
        class: "the model does not fit this GPU",
        check: "plan",
        fix: "glyd fit MODEL shows each level's size; a lower level, --context 4096, or another GPU",
    },
    Failure {
        class: "the service's port is in use",
        check: "service-port",
        fix: "Stop the program named, or glyd service --port N (GLYD_SERVICE_PORT=N for the other commands)",
    },
    Failure { class: "a server's port is in use", check: "server-port", fix: "Nothing: a server takes the next free port up to 8020; --port N chooses one" },
    Failure { class: "a proxy variable that holds no proxy's address", check: "proxy", fix: PROXY_FIX },
    Failure { class: "a certificate authority file that cannot be read or holds no certificate", check: "certificates", fix: CA_FIX },
    Failure { class: "no package of GPU kernels runs on the GPU", check: "kernels", fix: KERNELS_FIX },
];

/// The id of every line `doctor` can print, in the order it says them. docs/doctor.md has one section for each (`## LABEL (\`id\`)`), which the tests hold:
/// a line added here or to `checks` without its section fails them.
pub const LINES: &[&str] = &[
    "system",
    "cpu",
    "gpu",
    "gpu-age",
    "driver",
    "kernels",
    "wddm",
    "gpus",
    "layout",
    "gpu-library",
    "cublas",
    "backend-cuda",
    "backend-rocm",
    "backend-metal",
    "backend-cpu",
    "machine",
    "budget",
    "shared-memory",
    "ram",
    "commit",
    "memlock",
    "topology",
    "plan",
    "cache",
    "models",
    "cached",
    "unfinished",
    "hub-token",
    "hub",
    "proxy",
    "certificates",
    "service",
    "service-port",
    "server-port",
    "update",
];

/// Every check, in the order `doctor` says them.
pub fn checks(f: &Facts) -> Vec<Check> {
    let mut v = Vec::new();
    let m = f.machine();
    // the computer itself: what the bug and hardware report forms ask for (never a failure: what cannot be read is `unknown`)
    v.push(check("system", "system", Status::Ok, system_line(&f.os, f.kernel.as_deref(), &f.arch), None));
    v.push(check("cpu", "CPU", Status::Ok, cpu_line(f.cpu.as_deref(), f.threads), None));
    let main = f.gpus.as_ref().ok().and_then(|all| machine::pick(all).cloned());
    match (&f.gpus, &main) {
        (Ok(all), Some(g)) => {
            v.push(check(
                "gpu",
                "GPU",
                Status::Ok,
                format!(
                    "{} ({}), {} free of {}; the driver runs {}",
                    g.name,
                    crate::backend::kind(m.devices.first().map_or(plan::Vendor::Nvidia, |d| d.vendor), g.cc),
                    gib(g.free),
                    gib(g.total),
                    (crate::vendor::here().runs)(g.driver)
                ),
                None,
            ));
            if !machine::new_enough(g.cc) {
                v.push(check("gpu-age", "", Status::Fail, "older than the engine runs on (Turing or newer)", Some(MATRIX[1].fix)));
            }
            match crate::cli::driver_problem(g) {
                Some(fix) => v.push(check("driver", "driver", Status::Fail, fix, Some(MATRIX[2].fix))),
                None => v.push(check(
                    "driver",
                    "driver",
                    Status::Ok,
                    // (which ROCm an AMD build needs is said by its kernels' package, "Kernels" below)
                    if f.hip {
                        (crate::vendor::here().runs)(g.driver)
                    } else {
                        format!("{}, the engine needs {}", (crate::vendor::here().runs)(g.driver), machine::driver_need(g.cc))
                    },
                    None,
                )),
            }
            for (runs, found) in &f.kernels {
                v.push(match runs {
                    true => check("kernels", "kernels", Status::Ok, found.clone(), None),
                    false => check("kernels", "kernels", Status::Fail, found.clone(), Some(KERNELS_FIX))
                        .mended_by(f.to_fetch.map(|(package, bytes)| Mend::Kernels { package, bytes })),
                });
            }
            if f.wddm {
                let (found, fix) = machine::wddm_note(&g.name, g.free, g.total, f.held);
                v.push(check("wddm", "WDDM", Status::Note, found, Some(&fix)));
            }
            if all.len() > 1 {
                v.push(check(
                    "gpus",
                    "",
                    Status::Ok,
                    format!("{} GPUs: the one with the most free memory is used (CUDA_VISIBLE_DEVICES names the ones to choose from)", all.len()),
                    None,
                ));
            }
            let (l, why) = crate::weights::best_layout(g.cc, g.total, 0, 0);
            let other = if l == crate::weights::Layout::Tiered { "mma12" } else { "mma" };
            v.push(check(
                "layout",
                "layout",
                Status::Ok,
                format!("{} for dense models at penguin (the default here: {why}); --layout {other} for the other", l.name()),
                None,
            ));
        }
        // (no GPU at all: the CPU backend runs the models here, said as a note with what a GPU needs)
        (Ok(all), None) if all.is_empty() => match f.amd.trouble(f.topology.gpus.iter().any(|g| g.vendor == "NVIDIA")) {
            // (one of AMD's that would run them, but for what the fix puts right; or one that is not used, and why)
            Some((what, fix)) => {
                let (status, word) = if f.amd.mends() { (Status::Fail, "none usable") } else { (Status::Note, "none used") };
                v.push(check("gpu", "GPU", status, format!("{word}: {what}"), Some(fix)))
            }
            None => {
                let (found, fix) = no_gpu_words(&f.os, NO_GPU.to_string(), f.apple.as_ref(), f.ram.map(|r| r.0));
                let c = check("gpu", "GPU", Status::Note, found, Some(fix));
                v.push(if f.os == "macos" { c.informs() } else { c })
            }
        },
        // (a Mac's is no failure: the CPU backend is what runs its models)
        _ if f.os == "macos" => {
            let (found, fix) = no_gpu_words(&f.os, String::new(), f.apple.as_ref(), f.ram.map(|r| r.0));
            v.push(check("gpu", "GPU", Status::Note, found, Some(fix)).informs())
        }
        _ => {
            let why = f.gpus.as_ref().err().cloned().unwrap_or_else(|| "the driver shows none".to_string());
            v.push(check("gpu", "GPU", Status::Fail, format!("none usable: {why}"), Some(if f.hip { AMD_GPU_FIX } else { MATRIX[0].fix })));
        }
    }
    // (no GPU, or a Mac, where the CPU backend runs the models: the GPU library is none of theirs)
    let no_gpu = f.gpus.as_ref().is_ok_and(Vec::is_empty) || f.os == "macos";
    match &f.library {
        Ok(p) => v.push(check("gpu-library", "GPU library", Status::Ok, p.clone(), None)),
        // (the CPU backend needs no GPU library)
        Err(e) if no_gpu => v.push(check("gpu-library", "GPU library", Status::Note, format!("not found ({e}): the CPU backend needs none"), None)),
        Err(e) => v.push(check("gpu-library", "GPU library", Status::Fail, format!("not found: {e}"), Some(MATRIX[3].fix))),
    }
    match &f.cublas {
        Some(p) => v.push(check("cublas", "cuBLAS", Status::Ok, format!("found ({p}): long prompts run through it"), None)),
        // (NVIDIA's library: nothing an AMD GPU's owner could install)
        None if f.hip => {}
        None => v.push(check(
            "cublas",
            "cuBLAS",
            Status::Note,
            "not found: long prompts use the engine's own products (a little slower)",
            Some("Optional: install the CUDA 13 cuBLAS where the loader finds it (a development build also takes GLYD_CUBLAS, a path; a release build ignores it)"),
        )),
    }
    // the backends: each one detected or not, its version, and accepted or rejected with the reason (the refusal `run` gives)
    let refusal = crate::support::machine(&m);
    let cuda_seen = main.is_some() && !f.hip;
    let cuda = crate::vendor::of(crate::plan::Vendor::Nvidia).runs;
    v.push(match (&main, &refusal) {
        (Some(g), None) if cuda_seen => check("backend-cuda", "backend CUDA", Status::Ok, format!("detected (driver {}), accepted", cuda(g.driver)), None),
        (Some(g), Some(r)) if cuda_seen => {
            check("backend-cuda", "backend CUDA", Status::Note, format!("detected (driver {}), rejected: {}", cuda(g.driver), r.what), Some(&r.fix))
        }
        _ => check("backend-cuda", "backend CUDA", Status::Note, "not detected", None),
    });
    v.push(if f.hip && main.is_some() {
        match &refusal {
            None => check("backend-rocm", "backend ROCm", Status::Ok, "detected, accepted (a preview: docs/backends.md)", None),
            Some(r) => check("backend-rocm", "backend ROCm", Status::Note, format!("detected, rejected: {}", r.what), Some(&r.fix)),
        }
    } else if f.hip {
        check(
            "backend-rocm",
            "backend ROCm",
            Status::Note,
            "not detected: this build has the kernels for AMD GPUs, and none answers here (the line of the GPU says why)",
            None,
        )
    } else if f.amd_kernels {
        // (AMD's runtime is not looked for beside an NVIDIA GPU: vendor::here)
        let why = if cuda_seen { "the NVIDIA GPU here is used" } else { "no AMD GPU was found" };
        check("backend-rocm", "backend ROCm", Status::Note, format!("not used: this program has kernels for AMD GPUs too, and {why}"), None)
    } else {
        check("backend-rocm", "backend ROCm", Status::Note, "not in this build: it has no kernels for AMD GPUs (docs/backends.md)", None)
    });
    let metal = match (f.os == "macos", &f.apple) {
        (true, Some(g)) => format!(
            "detected ({}, working-set limit {}), built: it runs the models whose layers are all built for it, at penguin, kestrel, linnet and wren; {}",
            g.name,
            crate::ui::gib(g.working_set),
            crate::runtime::metal::RAISE
        ),
        (true, None) => "not detected (this is a Mac, and Metal names no GPU): models run on the CPU backend".to_string(),
        (false, _) => "not detected (the Apple GPU's backend: a Mac's)".to_string(),
    };
    v.push(check("backend-metal", "backend Metal", Status::Note, metal, None));
    v.push(check("backend-cpu", "backend CPU", Status::Ok, CPU_BACKEND, None));
    // a refusal that the GPU and driver checks above do not already say (AMD, Apple, an Arm computer)
    if let (Some(g), Some(r)) = (&main, &refusal) {
        if machine::new_enough(g.cc) && g.driver >= machine::driver_min(g.cc) {
            v.push(check("machine", "machine", Status::Fail, r.what.clone(), Some(&r.fix)));
        }
    } else if let (None, Some(r)) = (&main, &refusal) {
        let _ = r; // (no GPU: the GPU line says it)
    }
    // the memory budget: the terms a plan is made from
    let a_gib = |b: u64| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64);
    if let Some(g) = &main {
        let (reserve, work, dyn_work) = (plan::reserve_of(g.free), plan::LOSSY_WORK, plan::dynamic_work_of(g.free));
        v.push(check(
            "budget",
            "GPU budget",
            Status::Ok,
            format!(
                "{} free of {} ({} used by other programs and the driver); the engine keeps {} and its work takes {} ({} on the dynamic route): {} for the weights and the cache",
                a_gib(g.free),
                a_gib(g.total),
                a_gib(g.total.saturating_sub(g.free)),
                a_gib(reserve),
                a_gib(work),
                a_gib(dyn_work),
                a_gib(plan::room_of(g.free).saturating_sub(work))
            ),
            None,
        ));
        if let Some(pool) = g.shares {
            v.push(check("shared-memory", "shared memory", Status::Note, crate::shared::words(pool, g.total, g.free, plan::host_margin()), None));
        }
    }
    match f.ram {
        Some((total, avail)) => {
            let margin = plan::margin_of(Some(total), None);
            let room = avail.saturating_sub(margin);
            // a computer that cannot hold a small mixture's experts beside the system says so; below the margin nothing is left for experts at all
            let status = if avail < margin + (2 << 30) { Status::Note } else { Status::Ok };
            v.push(check(
                "ram",
                "RAM",
                status,
                format!("{} available of {}; {} kept for the system: {} for experts held in memory", a_gib(avail), a_gib(total), a_gib(margin), a_gib(room)),
                (status == Status::Note).then_some(MATRIX[5].fix),
            ));
        }
        None => v.push(check("ram", "RAM", Status::Note, "the system does not say how much is available", None)),
    }
    // (Windows: the bound on what programs take of RAM and page file together, which a model on a GPU under WDDM counts in)
    if let Some(now) = f.commit {
        let card = f.gpus.iter().flatten().map(|g| g.total).max().filter(|_| f.wddm).unwrap_or(0);
        let (found, small) = crate::room::words(f.ram.map_or(0, |r| r.0), now, f.page_file, card);
        v.push(check("commit", "commit limit", if small { Status::Note } else { Status::Ok }, found, small.then_some(crate::room::PAGE_FILE_FIX)));
    }
    v.push(memlock_check(&f.memlock));
    // (#194: the links a plan over several GPUs or machines goes by; said where the system lists any, and a GPU on a slower link than it could have noted)
    if !f.topology.is_empty() {
        let slow = f.topology.slow_links();
        let fix = (!slow.is_empty()).then(|| {
            format!("A GPU's link runs below what the slot and the card allow ({}): weights load and spill slower over it. Reseat the card or move it to a full-width slot; on a rented or virtual machine the link is its host's", slow.join("; "))
        });
        v.push(check("topology", "links", if slow.is_empty() { Status::Ok } else { Status::Note }, f.topology.words(), fix.as_deref()));
    }
    // what this machine can run: the sample plan (on the CPU backend where there is no GPU)
    v.push(match if m.devices.is_empty() { Err(String::new()) } else { sample_plan(&m) } {
        Err(_) if m.devices.is_empty() => match sample_cpu(&m) {
            Ok(f) => check("plan", "sample plan", Status::Ok, format!("{SAMPLE_MODEL} on the CPU backend: {}", f.text()), None),
            Err(why) => check("plan", "sample plan", Status::Note, format!("{SAMPLE_MODEL} does not load here: {why}"), Some(MATRIX[10].fix)),
        },
        Ok(p) => check("plan", "sample plan", Status::Ok, format!("{SAMPLE_MODEL}: {}", p.text()), None),
        Err(why) => check("plan", "sample plan", Status::Note, format!("{SAMPLE_MODEL} does not load here: {why}"), Some(MATRIX[10].fix)),
    });
    let disk = |id: &'static str, label: &'static str, d: &Dir, fix: &'static str| {
        let free = d.free.map_or("unknown".to_string(), gb);
        let low = d.free.is_some_and(|b| b < 10 << 30);
        check(id, label, if low { Status::Note } else { Status::Ok }, format!("{} ({free} free)", d.path), low.then_some(fix))
    };
    v.push(disk("cache", "cache", &f.cache, MATRIX[6].fix));
    v.push(disk("models", "models", &f.models, MATRIX[7].fix));
    let held = |v: &[Cached]| format!("{} models, {}", v.len(), gb(v.iter().map(|c| c.bytes).sum()));
    v.push(check("cached", "cached", Status::Ok, format!("{} in the Hub's cache, {} packed here", held(&f.hub_models), held(&f.packed_models)), None));
    v.push(unfinished_check(&f.unfinished));
    v.push(if f.hub_token {
        check("hub-token", "Hub token", Status::Ok, "found", None)
    } else {
        check("hub-token", "Hub token", Status::Note, "none (public models only; glyd login for a gated one)", Some(MATRIX[8].fix))
    });
    v.push(match &f.hub {
        HubState::Reachable(e) => check("hub", "Hub", Status::Ok, format!("{e} reachable"), None),
        HubState::Offline(by) => check("hub", "Hub", Status::Ok, format!("offline ({by}): nothing is downloaded"), None),
        HubState::Unreachable(e, why) => check("hub", "Hub", Status::Fail, format!("{e}: {why}"), Some(MATRIX[9].fix)),
    });
    v.push(match &f.network.proxy {
        Ok(None) => check("proxy", "proxy", Status::Ok, "none: the Hub is asked directly (HTTPS_PROXY names one; NO_PROXY the hosts past it)", None),
        Ok(Some((var, shown))) => check("proxy", "proxy", Status::Ok, format!("{shown} ({var})"), None),
        Err(why) => check("proxy", "proxy", Status::Fail, why.clone(), Some(PROXY_FIX)),
    });
    let sources: Vec<String> = f.network.ca.iter().map(|(what, n)| format!("{what} ({n})")).collect();
    v.push(if f.network.ca_problems.is_empty() {
        check("certificates", "certificates", Status::Ok, sources.join(", "), None)
    } else {
        check("certificates", "certificates", Status::Fail, format!("{}; {}", f.network.ca_problems.join("; "), sources.join(", ")), Some(CA_FIX))
    });
    v.push(match (&f.background, f.background.login) {
        (b, login) if b.running => {
            let login = match login {
                Some(true) => ", starts at login",
                Some(false) => ", does not start at login (glyd service login on)",
                None => ", started by hand",
            };
            check("service", "service", Status::Ok, format!("running on port {}{login}", b.port), None)
        }
        (_, Some(_)) => check("service", "service", Status::Note, "installed, not running", Some("glyd service start")).mended_by(Some(Mend::Start)),
        (_, None) => {
            let found = "not installed: glyd run and glyd code start what they need; glyd service install keeps one for other programs, from login on";
            check("service", "service", Status::Ok, found, None)
        }
    });
    for l in &f.listeners {
        let (id, fix) = if l.role.starts_with("the service") { ("service-port", MATRIX[11].fix) } else { ("server-port", MATRIX[12].fix) };
        v.push(match &l.held_by {
            None => check(id, "port", Status::Ok, format!("{} is free for {}", l.port, l.role), None),
            Some(_) if l.ours => check(id, "port", Status::Ok, format!("{} is the running service's ({})", l.port, l.role), None),
            Some(who) => check(id, "port", Status::Note, format!("{} is in use by {who} ({})", l.port, l.role), Some(fix)),
        });
    }
    v.push(match &f.staged {
        Some(to) => check(
            "update",
            "update",
            Status::Note,
            format!("glyd {to} is downloaded and checked (this is {VERSION})"),
            Some("glyd update puts it in place, in one step"),
        )
        .mended_by(Some(Mend::Install { version: to.clone() })),
        None => check("update", "update", Status::Ok, format!("this is glyd {VERSION}; glyd update --check looks for a newer one"), None),
    });
    v
}

/// The downloads that were cut off and that nobody goes on with: what they take, and how to go on with those that Glyd began.
fn unfinished_check(all: &[crate::unfinished::Part]) -> Check {
    let rest: Vec<&crate::unfinished::Part> = all.iter().filter(|p| !p.busy).collect();
    if rest.is_empty() {
        return check("unfinished", "cut off", Status::Ok, "no download was cut off and left", None);
    }
    let mut names: Vec<&str> = rest.iter().map(|p| p.model.as_str()).collect();
    names.sort();
    names.dedup();
    let more = if names.len() > 3 { format!(" and {} more", names.len() - 3) } else { String::new() };
    let found = format!("downloads that were cut off take {}: {}{more}", gb(rest.iter().map(|p| p.bytes).sum()), names[..names.len().min(3)].join(", "));
    let on = rest.iter().find(|p| p.left.is_some()).map(|p| format!("glyd pull {} goes on with it; ", p.model)).unwrap_or_default();
    let fix = format!("{on}Glyd Code shows each and takes away those you choose (/settings, Glyd, Health)");
    check("unfinished", "cut off", Status::Note, found, Some(&fix)).mended_by(Some(Mend::Downloads))
}

/// Below this a limit of locked memory is worth a note: `--load-mode lock` would lock little of a host tier.
const MEMLOCK_NOTE: u64 = 1 << 30;

/// The system's limit of memory locked in RAM (#577): what `--load-mode lock` may lock, and what raises it where it is low. Never a failure: a lock that does not
/// take is a warning of the load.
fn memlock_check(l: &crate::os::LockLimit) -> Check {
    match l.bytes {
        None => check("memlock", "locked memory", Status::Ok, format!("no limit ({}): --load-mode lock locks the host tier", l.what), None),
        Some(b) => {
            let low = b < MEMLOCK_NOTE;
            let found = format!("{} ({}): --load-mode lock locks no more of the host tier than that", crate::load_mode::size(b), l.what);
            check("memlock", "locked memory", if low { Status::Note } else { Status::Ok }, found, low.then(crate::os::lock_fix))
        }
    }
}

/// A check as the terminal shows it: its label and what was found, and under it the fix where it is not fine.
fn line(label: &str, c: &Check) -> String {
    let mut s = format!("  {label:<14}{}\n", c.found);
    if let (Some(fix), true) = (&c.fix, c.status != Status::Ok) {
        s += &format!("  {:<14}fix: {fix}\n", "");
    }
    s
}

/// The last line, and `doctor`'s exit code: 1 where something a run needs is missing.
fn verdict(cs: &[Check]) -> (String, i32) {
    match cs.iter().filter(|c| c.status == Status::Fail).count() {
        0 => ("Everything glyd run needs is here.\n".to_string(), 0),
        bad => (format!("{bad} thing(s) to fix.\n"), 1),
    }
}

/// The checks as the terminal shows them: the lines `doctor` has always printed (a label and what was found), the fix under a line that is not fine, and the verdict.
pub fn text(cs: &[Check]) -> (String, i32) {
    let (end, code) = verdict(cs);
    (format!("glyd engine {VERSION}\n{}{end}", cs.iter().map(|c| line(c.label, c)).collect::<String>()), code)
}

/// The notes that `short` says in full, beside the failures: each asks something of who is about to run a first model. What the others say is worth knowing later.
const SHORT_NOTES: &[&str] = &["gpu", "plan", "cache", "models"];

/// The checks in a few lines (`--short`; the installers end on it): the GPU, the RAM and the disk, each with what is free, then in full, as `text` says it, each
/// check that asks something of the user (a failure, or one of `SHORT_NOTES`), and the verdict and the exit code of `text`. Where a note is among them, the verdict of
/// a computer that has all a run needs says so beside it: in a few lines "Everything ... is here" would read as if it denied the note. A folder under `home` is said from `~`.
pub fn short(f: &Facts, cs: &[Check], home: &str) -> (String, i32) {
    let asks = |c: &Check| c.asks && (c.status == Status::Fail || SHORT_NOTES.contains(&c.id));
    let fine = |id: &str| !cs.iter().any(|c| c.id == id && asks(c));
    let mut s = String::new();
    let mut say = |label: &str, found: String| s += &format!("  {label:<14}{found}\n");
    if fine("gpu") {
        let all = f.gpus.as_deref().unwrap_or_default();
        say(
            "GPU",
            match (machine::pick(all), &f.apple) {
                (Some(g), _) => {
                    let of = if all.len() > 1 { format!(" (one of {} GPUs)", all.len()) } else { String::new() };
                    format!("{}, {} free of {}{of}", g.name, gib(g.free), gib(g.total))
                }
                (None, Some(g)) => format!("{} (Metal), up to {} of the RAM", g.name, gib(g.working_set)),
                (None, None) => "none for models: the CPU backend runs them (correct and slow)".to_string(),
            },
        );
    }
    if let Some((total, free)) = f.ram {
        say("RAM", format!("{} free of {}", gib(free), gib(total)));
    }
    // (one line where the downloads and the packed models are on one disk)
    let free = |d: &Dir| d.free.map_or("unknown".to_string(), gb);
    let at = |d: &Dir| crate::os::tilde_in(Path::new(&d.path), Path::new(home));
    let one = free(&f.models) == free(&f.cache);
    if fine("models") {
        say("disk", format!("{} free for {} ({})", free(&f.models), if one { "models" } else { "downloads" }, at(&f.models)));
    }
    if fine("cache") && !one {
        say("disk", format!("{} free for packed models ({})", free(&f.cache), at(&f.cache)));
    }
    // (the GPU's age goes on from the GPU's line in `text`, with no label of its own)
    s.extend(cs.iter().filter(|c| asks(c)).map(|c| line(if c.label.is_empty() { "GPU" } else { c.label }, c)));
    let (end, code) = verdict(cs);
    let end = if code == 0 && cs.iter().any(asks) { "Nothing glyd run needs is missing; each fix: line says what would help.\n".to_string() } else { end };
    (s + &end, code)
}

// ---- the bundle --------------------------------------------------------------------------------------------------------------------------------------------------------------------------

const SECRET_WORDS: [&str; 10] = ["api-key", "api_key", "apikey", "hf-token", "hf_token", "token", "secret", "password", "passwd", "authorization"];
const TOKEN_PREFIXES: [&str; 8] = ["hf_", "sk-", "ghp_", "gho_", "github_pat_", "xoxb-", "xoxp-", "AIza"];

fn word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | '+' | '=')
}

/// `text` with what must not leave the machine taken out: the home folder (as `~`), tokens by their well-known prefixes (`hf_`, `sk-`, ...: kept as the prefix
/// and `<redacted>`), a `Bearer` credential, and the value after a secret's name (`--api-key X`, `HF_TOKEN=X`, `"token": "X"`, `password: X`).
pub fn redact(text: &str, home: &str) -> String {
    redact_with(text, home, &[])
}

/// `redact`, and each of `secrets` (a token or key this machine holds, 6 characters or more) taken out wherever it is, whatever is around it.
pub fn redact_with(text: &str, home: &str, secrets: &[String]) -> String {
    let mut s = text.to_string();
    for secret in secrets.iter().filter(|x| x.len() >= 6) {
        s = s.replace(secret.as_str(), "<redacted>");
    }
    if home.len() > 1 {
        s = s.replace(&home.replace('\\', "\\\\"), "~").replace(home, "~");
    }
    s = redact_urls(&s);
    s = redact_prefixed(&s);
    s = redact_bearer(&s);
    redact_keyed(&s)
}

/// `scheme://user:password@host` as `scheme://<redacted>@host` (a proxy or a mirror with its credentials in the address).
fn redact_urls(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("://") {
        let (head, tail) = rest.split_at(i + 3);
        out += head;
        let end = tail.find(|c: char| c.is_whitespace() || matches!(c, '/' | '"' | '\'' | '\\' | '<' | '>')).unwrap_or(tail.len());
        match tail[..end].rfind('@') {
            Some(at) => {
                out += "<redacted>";
                rest = &tail[at..];
            }
            None => rest = tail,
        }
    }
    out + rest
}

fn redact_prefixed(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        let at = chars[i].0;
        let boundary = i == 0 || !chars[i - 1].1.is_ascii_alphanumeric();
        if let Some(p) = TOKEN_PREFIXES.iter().find(|p| boundary && s[at..].starts_with(**p)) {
            let run = s[at + p.len()..].chars().take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-')).count();
            if run >= 8 {
                out += p;
                out += "<redacted>";
                i += p.chars().count() + run;
                continue;
            }
        }
        out.push(chars[i].1);
        i += 1;
    }
    out
}

fn redact_bearer(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    let mut out = String::new();
    let mut at = 0;
    while let Some(j) = lower[at..].find("bearer ").or_else(|| lower[at..].find("basic ")) {
        let start = at + j + if lower[at + j..].starts_with("bearer") { 7 } else { 6 };
        let run = s[start..].chars().take_while(|c| word_char(*c)).map(char::len_utf8).sum::<usize>();
        out += &s[at..start];
        if run >= 8 {
            out += "<redacted>";
        } else {
            out += &s[start..start + run];
        }
        at = start + run;
    }
    out + &s[at..]
}

fn redact_keyed(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut at = 0;
    'scan: while at < s.len() {
        for key in SECRET_WORDS {
            if lower[at..].starts_with(key) && (at == 0 || !bytes[at - 1].is_ascii_alphanumeric()) {
                let mut j = at + key.len();
                // (the key is the whole word: `tokens` and `hf_token_path` are not it)
                if j < s.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    continue;
                }
                let sep_start = j;
                let mut plist = false;
                // (a property list's `<key>NAME</key>` and its `<string>VALUE</string>`)
                if s[j..].starts_with("</key>") {
                    j += 6;
                    while j < s.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if s[j..].starts_with("<string>") {
                        j += 8;
                        plist = true;
                    }
                }
                while j < s.len() && matches!(bytes[j], b'=' | b':' | b' ' | b'"' | b'\'' | b'\\') {
                    j += 1;
                }
                let value = s[j..]
                    .chars()
                    .take_while(|c| !c.is_whitespace() && !matches!(c, '"' | '\'' | ',' | '\\' | '}' | ']' | ';' | '&') && !(plist && *c == '<'))
                    .map(char::len_utf8)
                    .sum::<usize>();
                let v = &s[j..j + value];
                let plain = v.is_empty()
                    // (only a value that is already wholly redacted, or is the marker `<set>`: a secret that merely contains or sits beside one is redacted)
                    || v == "<redacted>"
                    || v == "<set>"
                    || TOKEN_PREFIXES.iter().any(|p| v.strip_prefix(p) == Some("<redacted>"))
                    || matches!(v, "null" | "true" | "false" | "none" | "found")
                    || v.eq_ignore_ascii_case("bearer")
                    || v.eq_ignore_ascii_case("basic")
                    || v.chars().all(|c| c.is_ascii_digit());
                if j > sep_start
                    && !plain
                    && (key != "token" || value >= 8)
                    && (s[sep_start..j].contains(['=', ':', ' ']) || s[sep_start..j].starts_with("</key>"))
                {
                    out += &s[at..j];
                    out += "<redacted>";
                    at = j + value;
                    continue 'scan;
                }
            }
        }
        let c = s[at..].chars().next().unwrap_or(' ');
        out.push(c);
        at += c.len_utf8();
    }
    out
}

/// The tokens and keys this machine holds, by value: the bundle takes each out wherever it turns up.
pub(crate) fn secrets() -> Vec<String> {
    let mut v: Vec<String> = ["GLYD_API_KEY", "VLLM_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].iter().filter_map(|k| std::env::var(k).ok()).collect();
    v.extend(hub::token());
    v
}

/// The environment's names the bundle lists, with the value of each (a name that holds a secret says only that it is set).
fn environment() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| {
            ["GLYD_", "HF_", "HUGGING", "CUDA", "NVIDIA", "XDG_", "HIP", "ROCM"].iter().any(|p| k.starts_with(p))
                || k == "LD_LIBRARY_PATH"
                || k == "PATH"
                || k.to_ascii_uppercase().ends_with("_PROXY")
                || crate::net::CA_VARS.contains(&k.as_str())
        })
        .map(|(k, val)| {
            let up = k.to_ascii_uppercase();
            let secret = ["KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD"].iter().any(|w| up.contains(w)) && !up.ends_with("_PATH");
            // (a proxy's or a mirror's address without the user and password before its host)
            let address = (up.ends_with("_PROXY") && up != "NO_PROXY") || up == "HF_ENDPOINT";
            (
                k,
                if secret {
                    "<set>".to_string()
                } else if address {
                    crate::net::shown(&val)
                } else {
                    val
                },
            )
        })
        .collect();
    v.sort();
    v
}

/// The last `n` lines of the newest `count` files of the service's log folder: (name, lines).
pub(crate) fn recent_logs(dir: &Path, count: usize, n: usize) -> Vec<(String, Vec<String>)> {
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir)
        .map(|d| d.flatten().filter(|e| e.path().is_file()).filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).collect())
        .unwrap_or_default();
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    files
        .into_iter()
        .take(count)
        .map(|(_, p)| {
            let text = std::fs::read_to_string(&p).unwrap_or_default();
            let lines: Vec<String> = text.lines().rev().take(n).map(str::to_string).collect::<Vec<_>>().into_iter().rev().collect();
            (p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()), lines)
        })
        .collect()
}

/// The service's unit or plist where one is installed (config a user may have changed), its text.
fn service_config() -> Option<(String, String)> {
    let home = PathBuf::from(crate::os::home());
    let candidates = [
        home.join(".config/systemd/user/glyd.service"),
        home.join("Library/LaunchAgents/com.getglyd.glyd.plist"),
        PathBuf::from(std::env::var_os("XDG_CONFIG_HOME").unwrap_or_default()).join("systemd/user/glyd.service"),
    ];
    candidates.iter().find_map(|p| Some((p.display().to_string(), std::fs::read_to_string(p).ok()?)))
}

/// The bundle as JSON text (`glyd-doctor/1`), redacted: the versions, the checks with their fixes, the memory terms, the sample plan, the failure matrix, the
/// environment, the service's configuration and the end of its recent logs.
#[allow(clippy::too_many_arguments)]
pub fn bundle(
    f: &Facts,
    cs: &[Check],
    logs: Option<Vec<(String, Vec<String>)>>,
    config: Option<(String, String)>,
    env: Vec<(String, String)>,
    home: &str,
    secrets: &[String],
) -> String {
    let m = f.machine();
    let plan = match sample_plan(&m) {
        Ok(p) => serde_json::from_str(&p.json(SAMPLE_MODEL)).unwrap_or_default(),
        Err(why) => serde_json::json!({"schema": plan::SCHEMA, "model": SAMPLE_MODEL, "plan": null, "why": why}),
    };
    let gpus: Vec<serde_json::Value> = f
        .gpus
        .as_ref()
        .map(|all| {
            all.iter()
                .map(|g| {
                    serde_json::json!({
                        "ordinal": g.ordinal, "name": g.name, "compute_capability": format!("{}.{}", g.cc.0, g.cc.1), "driver_cuda": format!("{}.{}", g.driver / 1000, g.driver % 1000 / 10),
                        "total_bytes": g.total, "free_bytes": g.free, "reserve_bytes": plan::reserve_of(g.free), "lossy_work_bytes": plan::LOSSY_WORK,
                        "dynamic_work_bytes": plan::dynamic_work_of(g.free), "shared_memory": g.shares.map(|p| p.word()),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let list = |v: &[Cached]| v.iter().map(|c| serde_json::json!({"name": c.name, "bytes": c.bytes})).collect::<Vec<_>>();
    let v = serde_json::json!({
        "schema": SCHEMA,
        "glyd_engine": VERSION,
        "os": f.os, "arch": f.arch, "kernel": f.kernel, "cpu": f.cpu, "threads": f.threads,
        "ok": !cs.iter().any(|c| c.status == Status::Fail),
        "checks": cs.iter().map(Check::json).collect::<Vec<_>>(),
        "gpus": gpus,
        "gpu_error": f.gpus.as_ref().err(),
        "ram": f.ram.map(|(t, a)| serde_json::json!({"total_bytes": t, "available_bytes": a, "host_margin_bytes": plan::margin_of(Some(t), None)})),
        "memlock": {"limit_bytes": f.memlock.bytes, "set_by": f.memlock.what},
        "sample_plan": plan,
        "background": {"port": f.background.port, "running": f.background.running, "installed": f.background.login.is_some(), "login": f.background.login},
        "unfinished": f.unfinished,
        "listeners": f.listeners.iter().map(|l| serde_json::json!({"port": l.port, "role": l.role, "held_by": l.held_by})).collect::<Vec<_>>(),
        "models": {"hub": list(&f.hub_models), "packed": list(&f.packed_models)},
        "matrix": MATRIX.iter().map(|x| serde_json::json!({"class": x.class, "check": x.check, "fix": x.fix})).collect::<Vec<_>>(),
        "environment": env.iter().map(|(k, val)| serde_json::json!({"name": k, "value": val})).collect::<Vec<_>>(),
        "service_config": config.map(|(p, t)| serde_json::json!({"path": p, "text": t})),
        "logs_included": logs.is_some(),
        "logs": logs.unwrap_or_default().into_iter().map(|(n, lines)| serde_json::json!({"file": n, "last_lines": lines})).collect::<Vec<_>>(),
    });
    redact_with(&serde_json::to_string_pretty(&v).unwrap_or_default(), home, secrets)
}

/// The report's form, its first line.
pub const REPORT: &str = "glyd-report/1";

/// The lines of `doctor` a report to share holds: the computer and what the engine makes of it. The others stay out, since each can say something of the user
/// and not of the machine: a folder (the GPU library's, cuBLAS's, the caches'), the models in the caches, the token, the Hub's or a proxy's address, the
/// certificate files, the program that holds a port.
const REPORT_LINES: &[&str] = &[
    "system",
    "cpu",
    "gpu",
    "gpu-age",
    "driver",
    "wddm",
    "gpus",
    "layout",
    "backend-cuda",
    "backend-rocm",
    "backend-metal",
    "backend-cpu",
    "machine",
    "budget",
    "shared-memory",
    "ram",
    "commit",
    "memlock",
    "plan",
];

/// `text` with every path under the home folder taken out whole, `~` and what follows it up to the next blank or quote (after `redact`, which writes the home
/// folder as `~`): a report to share says nothing of what is where under it.
pub(crate) fn no_home_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("~/").or_else(|| rest.find("~\\")) {
        out += &rest[..i];
        out += "<a path under the home folder>";
        let tail = &rest[i..];
        rest = &tail[tail.find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ',' | ';')).unwrap_or(tail.len())..];
    }
    out + rest
}

/// `glyd doctor --report [MODEL ...]` (#253): a short report a user may post in a public place. It is made only where it is asked for and sent nowhere. It holds
/// the version, the lines about the computer (`REPORT_LINES`), the models the user named on the command line, the latest crash record where there is one (`crash`, its
/// text: `crash::for_report` leaves its log's lines out) and the verdict, and nothing else: no prompt (doctor reads none, and a record holds none), no model's name the
/// user did not give (the sample plan's model is said as the built-in sample; the caches are not listed), no path under the home folder, no token, no environment, no logs.
pub fn report(cs: &[Check], named: &[String], home: &str, secrets: &[String], crash: Option<&str>) -> String {
    let mut s = format!("glyd report ({REPORT}), made by `glyd doctor --report`; nothing was sent anywhere\nglyd engine {VERSION}\n");
    for c in cs.iter().filter(|c| REPORT_LINES.contains(&c.id)) {
        s += &format!("  {:<14}{}\n", c.label, c.found.replace(SAMPLE_MODEL, "the built-in sample model"));
    }
    for m in named {
        s += &format!("  {:<14}{m} (named by the user; this report did not run it)\n", "model");
    }
    if let Some(record) = crash {
        s += &format!(
            "The latest crash record ({}) of this computer, written when glyd ended by a panic or an engine error:\n{}",
            crate::crash::RECORD,
            crate::crash::for_report(record)
        );
    }
    s += &verdict(cs).0;
    no_home_paths(&redact_with(&s, home, secrets))
}

/// `glyd doctor [--short] [--json] [--bundle [FILE]] [--report [MODEL ...]]`: the checks on the terminal, in a few lines with `--short` (`short`); with `--json` the bundle on standard output instead; with `--bundle` the bundle in a
/// file (`glyd-bundle-UNIXTIME.json` here where none is named) and where it is; with `--report` the short report to share (`report`, with the latest crash record where there is one) in the checks' place. Exit 0 where everything a run needs is here, else 1.
pub fn run(a: &Args) -> i32 {
    let f = Facts::probe();
    let cs = checks(&f);
    let home = crate::os::home().to_string_lossy().into_owned();
    let (words, code) = if a.has("short") { short(&f, &cs, &home) } else { text(&cs) };
    let want_file = a.flag("bundle").is_some() || a.has("bundle");
    if a.has("report") {
        let record = crate::crash::latest().map(|(_, text)| text);
        print!("{}", report(&cs, a.pos.get(1..).unwrap_or_default(), &home, &secrets(), record.as_deref()));
        return code;
    }
    if a.has("json") || want_file {
        let logs = (!a.has("no-logs")).then(|| recent_logs(&crate::service::log_dir(), 3, 40));
        let json = bundle(&f, &cs, logs, service_config(), environment(), &home, &secrets());
        if want_file {
            let name = match a.flag("bundle") {
                Some(p) if !p.is_empty() => p.to_string(),
                _ => format!("glyd-bundle-{}.json", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())),
            };
            if let Err(e) = std::fs::write(&name, &json) {
                eprintln!("glyd doctor: {name}: {e}");
                return 1;
            }
            print!("{words}");
            println!(
                "Support bundle written to {name}: attach it to the issue. It holds the checks above, the environment (GLYD_*, HF_*, CUDA_*, PATH), the service's configuration{}. Tokens, keys, credentials in addresses and your home folder are taken out of it; read it before you post it.",
                if a.has("no-logs") { " (no logs: --no-logs)" } else { " and the last 40 lines of its 3 newest logs (--no-logs leaves them out)" }
            );
        } else {
            println!("{json}");
        }
        return code;
    }
    print!("{words}");
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(name: &str, cc: (i32, i32), total_gib: u64, free_gib: u64, driver: i32) -> Gpu {
        Gpu { name: name.into(), cc, sms: 0, total: total_gib << 30, free: free_gib << 30, driver, count: 1, ordinal: 0, shares: None }
    }

    /// A machine where everything is fine: an RTX 4080 SUPER, CUDA 13 driver, 56 GiB of memory, room on the disks, the Hub there, the ports free.
    fn healthy() -> Facts {
        Facts {
            os: "linux".into(),
            arch: "x86_64".into(),
            kernel: Some("6.8.0-49-generic".into()),
            cpu: Some("AMD Ryzen 7 7800X3D 8-Core Processor".into()),
            threads: Some(16),
            gpus: Ok(vec![gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 16, 15, 13000)]),
            library: Ok("none: the engine runs its own kernels".into()),
            cublas: Some("/usr/lib/libcublas.so.13".into()),
            ram: Some((64 << 30, 56 << 30)),
            cache: Dir { path: "/home/u/.cache/glyd".into(), free: Some(500 << 30) },
            models: Dir { path: "/home/u/.cache/huggingface/hub".into(), free: Some(500 << 30) },
            hub_token: true,
            hub: HubState::Reachable("https://huggingface.co".into()),
            network: Network { proxy: Ok(None), ca: vec![("built in".into(), 140), ("the system's store".into(), 150)], ca_problems: vec![] },
            listeners: vec![
                Listener { port: 11434, role: "the service (glyd service)", held_by: None, ours: false },
                Listener { port: 8000, role: "a server (glyd serve; the next free port up to 8020 where this is taken)", held_by: None, ours: false },
            ],
            background: Background { port: 11434, running: false, login: None },
            unfinished: vec![],
            staged: None,
            to_fetch: None,
            hub_models: vec![Cached { name: "google/gemma-4-12B-it".into(), bytes: 24 << 30 }],
            packed_models: vec![],
            hip: false,
            amd_kernels: false,
            amd: crate::amd::State::None,
            wddm: false,
            held: None,
            commit: None,
            page_file: None,
            memlock: crate::os::LockLimit { bytes: None, what: "none: RLIMIT_MEMLOCK is unlimited".into() },
            topology: Default::default(),
            apple: None,
            kernels: vec![(
                true,
                "cuda13-ada, worth 105 here, loaded and run; after it cuda12-ada 100, cuda13-ampere 61, cuda12-ampere 56, cuda13-newer 15, cuda12-newer 10"
                    .into(),
            )],
        }
    }

    fn get<'a>(cs: &'a [Check], id: &str) -> Vec<&'a Check> {
        cs.iter().filter(|c| c.id == id).collect()
    }

    #[test]
    fn a_healthy_machine_has_nothing_to_fix() {
        let cs = checks(&healthy());
        assert!(cs.iter().all(|c| c.status != Status::Fail), "{cs:#?}");
        let (words, code) = text(&cs);
        assert_eq!(code, 0, "{words}");
        assert!(words.starts_with("glyd engine ") && words.ends_with("Everything glyd run needs is here.\n"), "{words}");
        // (the sample plan: Granite 4.2 3B loads on a 16 GB card, with its numbers)
        let plan = get(&cs, "plan")[0];
        assert!(plan.status == Status::Ok && plan.found.contains("tokens of context") && plan.found.contains("granite-4.2-3b"), "{plan:?}");
        assert!(get(&cs, "backend-cuda")[0].found.contains("accepted"));
        assert!(get(&cs, "budget")[0].found.contains("for the weights and the cache"));
    }

    /// `--short` on a computer with all a run needs: three lines and the verdict, within 80 columns, whatever is only worth knowing (no cuBLAS, a low lock limit, no
    /// token, a port taken); with several GPUs, and with the downloads and the packed models on two disks, a line says so.
    #[test]
    fn the_short_form_is_a_few_lines_where_nothing_is_missing() {
        let mut f = healthy();
        (f.cublas, f.hub_token) = (None, false);
        f.memlock = crate::os::LockLimit { bytes: Some(8 << 20), what: "RLIMIT_MEMLOCK (ulimit -l)".into() };
        f.listeners[0].held_by = Some("glyd".into());
        // (the folder as the system writes it: Windows puts its own separator after the `~`, src/os.rs `tilde_in`)
        let hub = format!("~{}.cache/huggingface/hub", std::path::MAIN_SEPARATOR);
        let (words, code) = short(&f, &checks(&f), "/home/u");
        let want = format!(
            "  GPU           NVIDIA GeForce RTX 4080 SUPER, 15.0 GiB free of 16.0 GiB\n  RAM           56.0 GiB free of 64.0 GiB\n  \
             disk          536.9 GB free for models ({hub})\nEverything glyd run needs is here.\n"
        );
        assert_eq!((words, code), (want, 0));
        f.gpus = Ok(vec![gpu("NVIDIA H100 80GB HBM3", (9, 0), 80, 79, 13000), gpu("NVIDIA H100 80GB HBM3", (9, 0), 80, 12, 13000)]);
        f.cache = Dir { path: "/fast/glyd".into(), free: Some(90 << 30) };
        let (words, code) = short(&f, &checks(&f), "/home/u");
        assert!(words.starts_with("  GPU           NVIDIA H100 80GB HBM3, 79.0 GiB free of 80.0 GiB (one of 2 GPUs)\n"), "{words}");
        assert!(words.contains(&format!("536.9 GB free for downloads ({hub})\n")) && words.contains("96.6 GB free for packed models (/fast/glyd)\n"));
        assert!(code == 0 && words.lines().count() == 5 && words.lines().all(|l| l.chars().count() <= 80), "{words}");
    }

    /// `--short` where something is missing: the same line and the same fix as `text` says for each failure, the same verdict and exit code, and of the notes those
    /// that a first run needs (no GPU, a disk nearly full, a model that does not load).
    #[test]
    fn the_short_form_says_in_full_what_asks_something_of_the_user() {
        type Change = fn(&mut Facts);
        let cases: [(&str, Change, i32); 9] = [
            ("gpu", |f| f.gpus = Err("CUDA error 999".into()), 1),
            ("gpu-age", |f| f.gpus = Ok(vec![gpu("NVIDIA GeForce GTX 1080", (6, 1), 8, 7, 13000)]), 1),
            ("driver", |f| f.gpus = Ok(vec![gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 16, 15, 11040)]), 1),
            ("kernels", |f| f.kernels = vec![(false, "none runs here".into())], 1),
            ("hub", |f| f.hub = HubState::Unreachable("https://huggingface.co".into(), "no route".into()), 1),
            ("proxy", |f| f.network.proxy = Err("HTTPS_PROXY is no address".into()), 1),
            ("gpu", |f| f.gpus = Ok(Vec::new()), 0),
            ("models", |f| f.models.free = Some(3 << 30), 0),
            ("cache", |f| f.cache.free = Some(3 << 30), 0),
        ];
        for (id, change, code) in cases {
            let mut f = healthy();
            change(&mut f);
            let cs = checks(&f);
            let (all, all_code) = text(&cs);
            let (words, short_code) = short(&f, &cs, "/home/u");
            assert_eq!((short_code, all_code), (code, code), "{id}: {words}");
            let c = get(&cs, id)[0];
            let fix = format!("fix: {}\n", c.fix.as_deref().unwrap());
            assert!(words.contains(&format!("{}\n", c.found)) && words.contains(&fix) && all.contains(&fix), "{id}: {words}");
            let end = if code == 0 { Some("Nothing glyd run needs is missing; each fix: line says what would help.") } else { all.lines().last() };
            assert_eq!(words.lines().last(), end, "{id}");
            // (each thing once: a line in full takes the place of the short one)
            assert_eq!(words.matches("  GPU  ").count(), if id == "gpu-age" { 2 } else { 1 }, "{id}: {words}");
            assert!(cs.iter().filter(|c| c.status == Status::Fail).all(|c| words.contains(&c.found)), "{id}: {words}");
        }
        // (a Mac: its GPU, or that the CPU backend runs the models, and nothing to fix)
        let mut f = healthy();
        (f.os, f.arch, f.gpus) = ("macos".into(), "aarch64".into(), Ok(Vec::new()));
        let mac = |f: &Facts| short(f, &checks(f), "/home/u");
        assert!(mac(&f).0.starts_with("  GPU           none for models: the CPU backend runs them (correct and slow)\n") && mac(&f).1 == 0);
        f.apple = Some(crate::runtime::metal::AppleGpu { name: "Apple M4".into(), unified: true, working_set: 22 << 30, allocated: 0, max_buffer: 16 << 30 });
        let (words, code) = mac(&f);
        assert!(words.starts_with("  GPU           Apple M4 (Metal), up to 22.0 GiB of the RAM\n") && !words.contains("fix:") && code == 0, "{words}");
    }

    /// The sample's plan is made from the header in the program: with its tensors, and as a plan of a release given by its files, which asks nothing of the network.
    #[test]
    fn the_sample_is_planned_from_its_recorded_header() {
        let _given = sample_given();
        let g = plan::given_release(Some(SAMPLE_MODEL)).expect("the sample is given");
        let bytes: u64 = g.table.as_ref().expect("its tensors").rows.iter().map(|r| r.bytes).sum();
        let whole = serde_json::from_str::<serde_json::Value>(SAMPLE_HEADER).unwrap()["index_total_size"].as_u64().unwrap();
        assert!(bytes >= whole && crate::hub::offline(), "{bytes} {whole}");
    }

    /// The network's lines: the proxy with the variable that names it and never its user or password, the sources of the certificate authorities with their
    /// counts, the endpoint in effect, and what switched the network off.
    #[test]
    fn the_proxy_the_authorities_and_the_endpoint_are_said() {
        let mut f = healthy();
        let env = |k: &str| (k == "HTTPS_PROXY").then(|| "http://alice:s3cr3t@proxy.corp:3128".to_string());
        f.network.proxy = crate::net::route_with("https://huggingface.co", &env).map(|v| v.map(|v| (v.var.to_string(), v.shown)));
        f.network.ca.push(("SSL_CERT_FILE /etc/corp/ca.pem".into(), 2));
        f.hub = HubState::Reachable(crate::net::shown("https://bob:hunter2@mirror.corp/hf"));
        let cs = checks(&f);
        let (words, code) = text(&cs);
        assert_eq!(code, 0, "{words}");
        assert_eq!(get(&cs, "proxy")[0].found, "http://proxy.corp:3128 (HTTPS_PROXY)");
        assert_eq!(get(&cs, "certificates")[0].found, "built in (140), the system's store (150), SSL_CERT_FILE /etc/corp/ca.pem (2)");
        assert_eq!(get(&cs, "hub")[0].found, "https://mirror.corp/hf reachable");
        for secret in ["alice", "s3cr3t", "bob", "hunter2"] {
            assert!(!words.contains(secret), "{words}");
        }
        f.hub = HubState::Offline("--offline");
        assert_eq!(get(&checks(&f), "hub")[0].found, "offline (--offline): nothing is downloaded");
        assert!(get(&checks(&healthy()), "proxy")[0].found.starts_with("none: the Hub is asked directly"));
    }

    /// The install matrix: every failure class has a check that fails for the facts that cause it, with the matrix's one-line fix, and every check the matrix
    /// names is made.
    #[test]
    fn every_class_of_the_failure_matrix_is_diagnosed_with_its_fix() {
        let fixes = |cs: &[Check], id: &str| get(cs, id).into_iter().find(|c| c.status != Status::Ok).and_then(|c| c.fix.clone());
        let fix_of = |id: &str| MATRIX.iter().find(|x| x.check == id).unwrap().fix.to_string();
        let mut seen = std::collections::BTreeSet::new();
        let mut case = |name: &str, f: Facts, id: &'static str, status: Status| {
            let cs = checks(&f);
            let c = get(&cs, id).into_iter().find(|c| c.status == status).unwrap_or_else(|| panic!("{name}: no {id} check of status {status:?} in {cs:#?}"));
            if id == "machine" {
                // (the refusal's own fix: `run` says the same)
                assert!(c.fix.as_ref().is_some_and(|x| !x.is_empty()), "{name}: the fix");
            } else {
                assert_eq!(c.fix.as_deref(), Some(fix_of(id).as_str()), "{name}: the fix");
            }
            assert!(!c.found.is_empty(), "{name}");
            assert_eq!(fixes(&cs, id), c.fix);
            if status == Status::Fail {
                assert_eq!(text(&cs).1, 1, "{name}");
            }
            seen.insert(id);
        };
        let mut f = healthy();
        f.gpus = Err("CUDA_ERROR_NO_DEVICE: the driver failed to read the GPU".into());
        case("a driver that fails", f, "gpu", Status::Fail);
        // (no driver, or none shown: no GPU, a note, where the CPU backend runs; the fix is a GPU's still)
        let mut f = healthy();
        f.gpus = Ok(Vec::new());
        case("no driver", f, "gpu", Status::Note);
        let mut f = healthy();
        f.gpus = Ok(vec![gpu("NVIDIA GeForce GTX 1080", (6, 1), 8, 7, 13000)]);
        case("pascal", f, "gpu-age", Status::Fail);
        let mut f = healthy();
        f.gpus = Ok(vec![gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 16, 15, machine::driver_min((8, 9)) - 1)]);
        let cs = checks(&f);
        assert!(get(&cs, "driver")[0].status == Status::Fail && get(&cs, "driver")[0].found.contains("too old"), "{cs:#?}");
        assert!(get(&cs, "driver")[0].fix.is_some());
        case("old driver", f, "driver", Status::Fail);
        // a GPU under Windows' WDDM is said so, with what it does and the setting that stops it; a machine that is not says nothing
        let mut f = healthy();
        f.wddm = true;
        let cs = checks(&f);
        let w = get(&cs, "wddm");
        assert!(
            w.len() == 1
                && w[0].status == Status::Note
                && w[0].found.contains("WDDM")
                && w[0].found.contains("without an error")
                && w[0].fix.as_deref().is_some_and(|x| x.contains("Sysmem Fallback Policy")),
            "{cs:#?}"
        );
        // (what other programs hold of it, which the free memory the driver gives there does not leave out: said from 1 GiB)
        assert!(!w[0].found.contains("programs on it hold"), "{cs:#?}");
        for (held, said) in [(36u64 << 20, false), (17_107 << 20, true)] {
            f.held = Some(held);
            let found = get(&checks(&f), "wddm")[0].found.clone();
            assert_eq!(found.contains("The programs on it hold 17.9 GB now"), said, "{found}");
        }
        assert!(get(&checks(&healthy()), "wddm").is_empty());
        // Windows' commit limit: said there alone, with the fix where a page file set by hand is too small for a model that fills the card
        assert!(get(&checks(&healthy()), "commit").is_empty());
        (f.ram, f.commit) = (Some((16 << 30, 12 << 30)), Some((18 << 30, 14 << 30)));
        for (file, small) in [(crate::room::PageFile::Managed, false), (crate::room::PageFile::Fixed(2 << 30), true)] {
            f.page_file = Some(file);
            let cs = checks(&f);
            let c = get(&cs, "commit")[0];
            assert!(c.found.contains("15.0 GB free of 19.3 GB"), "{c:?}");
            assert_eq!((c.status == Status::Note, c.fix.as_deref().is_some_and(|x| x.contains("page file"))), (small, small), "{c:?}");
        }
        let mut f = healthy();
        f.library = Err("/tmp/x.so: cannot open shared object file (GLYD_GPU_LIB names it)".into());
        case("no library", f, "gpu-library", Status::Fail);
        // (aarch64 is planned as x86_64: a healthy computer passes on it; an architecture the engine is not built for fails)
        let mut f = healthy();
        f.arch = "aarch64".into();
        assert!(checks(&f).iter().filter(|c| c.id == "machine").all(|c| c.status == Status::Ok), "aarch64");
        let mut f = healthy();
        f.arch = "riscv64".into();
        case("another architecture", f, "machine", Status::Fail);
        let mut f = healthy();
        f.ram = Some((8 << 30, 5 << 30));
        case("little memory", f, "ram", Status::Note);
        let mut f = healthy();
        f.cache.free = Some(2 << 30);
        case("full cache disk", f, "cache", Status::Note);
        let mut f = healthy();
        f.models.free = Some(2 << 30);
        case("full models disk", f, "models", Status::Note);
        let mut f = healthy();
        f.hub_token = false;
        case("no token", f, "hub-token", Status::Note);
        let mut f = healthy();
        f.hub = HubState::Unreachable("https://huggingface.co".into(), "dns error: failed to lookup address".into());
        case("hub down", f, "hub", Status::Fail);
        let mut f = healthy();
        f.network.proxy = Err("HTTPS_PROXY does not hold a proxy's address".into());
        case("a proxy variable that names no proxy", f, "proxy", Status::Fail);
        let mut f = healthy();
        f.network.ca_problems =
            vec!["SSL_CERT_FILE names /etc/corp/ca.pem, which cannot be read (No such file or directory): it adds no certificate authority".into()];
        case("a certificate file that cannot be read", f, "certificates", Status::Fail);
        let mut f = healthy();
        f.gpus = Ok(vec![gpu("NVIDIA GeForce RTX 4060 Laptop GPU", (8, 9), 8, 1, 13000)]);
        case("a card too small for the sample", f, "plan", Status::Note);
        let mut f = healthy();
        f.listeners[0].held_by = Some("ollama (pid 812)".into());
        case("service port taken", f.clone(), "service-port", Status::Note);
        assert!(get(&checks(&f), "service-port")[0].found.contains("ollama (pid 812)"));
        let mut f = healthy();
        f.listeners[1].held_by = Some("python (pid 9)".into());
        case("server port taken", f, "server-port", Status::Note);
        let mut f = healthy();
        f.kernels = vec![(false, "none that runs here: cuda13-ada not used: its process crashed (signal: 11 (SIGSEGV))".into())];
        case("no package of kernels runs", f, "kernels", Status::Fail);
        for x in MATRIX {
            assert!(seen.contains(x.check), "the matrix names {}: no case makes it", x.check);
        }
        // (and each failing check is a failing exit)
        let mut amd = healthy();
        amd.hip = true;
        amd.gpus = Ok(vec![gpu("AMD Radeon RX 7900 XTX", (11, 0), 24, 23, 0)]);
        let cs = checks(&amd);
        assert!(cs.iter().any(|c| c.status == Status::Fail), "{cs:#?}");
        assert!(get(&cs, "backend-rocm")[0].found.contains("rejected") || get(&cs, "backend-rocm")[0].found.contains("accepted"));
        // (one program with both vendors' kernels: NVIDIA's GPU used, or none here)
        let mut both = healthy();
        both.amd_kernels = true;
        assert!(get(&checks(&both), "backend-rocm")[0].found.ends_with("and the NVIDIA GPU here is used"));
        both.gpus = Ok(Vec::new());
        assert!(get(&checks(&both), "backend-rocm")[0].found.ends_with("and no AMD GPU was found"));
        assert!(get(&checks(&healthy()), "backend-rocm")[0].found.starts_with("not in this build"));
    }

    /// A GPU of AMD's that is here and cannot be used is a failure with the one step that mends it; the few units of a processor are a note, and nothing is said of them
    /// beside a card of NVIDIA's that has no driver yet.
    #[test]
    fn an_amd_gpu_that_waits_for_something_is_named_with_its_fix() {
        use crate::amd::State;
        let gpu = |amd: State, nvidia: bool| {
            let mut f = healthy();
            (f.gpus, f.amd_kernels, f.amd) = (Ok(Vec::new()), true, amd);
            f.topology.gpus = Vec::new();
            if nvidia {
                f.topology.gpus.push(crate::topology::GpuLink { address: "0000:01:00.0".into(), vendor: "NVIDIA", now: None, most: None, numa: None });
            }
            let c = checks(&f).into_iter().find(|c| c.id == "gpu").unwrap();
            (c.status, c.found, c.fix.unwrap_or_default())
        };
        for (state, fix) in [(State::Shut, "usermod -aG render,video"), (State::NoRuntime, "glyd backend fetch"), (State::NoDevice, "--device /dev/kfd")] {
            for nvidia in [false, true] {
                let (status, found, said) = gpu(state, nvidia);
                assert!(status == Status::Fail && found.starts_with("none usable: an AMD GPU") && said.contains(fix), "{found}: {said}");
            }
        }
        let (status, found, _) = gpu(State::Small, false);
        assert!(status == Status::Note && found.contains("inside this processor"), "{found}");
        // (a container that the kernel tells nothing of the GPU: a note with the same step, for it may be those units)
        let (status, found, said) = gpu(State::Closed, false);
        assert!(status == Status::Note && found.contains("was not given it") && said.contains("--device /dev/kfd"), "{found}: {said}");
        for (state, nvidia) in [(State::Closed, true), (State::Small, true), (State::None, false)] {
            assert_eq!(gpu(state, nvidia).1, NO_GPU, "{state:?}");
        }
    }

    #[test]
    #[cfg(not(kernels12))] // (CUDA 12.7 is a rejected driver only for a build with CUDA 13's kernels alone)
    fn the_backends_say_detected_version_and_why_rejected() {
        let mut f = healthy();
        f.gpus = Ok(vec![gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 16, 15, 12070)]);
        let cs = checks(&f);
        let cuda = get(&cs, "backend-cuda")[0];
        assert!(cuda.found.contains("detected (driver CUDA 12.7)") && cuda.found.contains("rejected: the driver supports CUDA 12.7"), "{cuda:?}");
        assert!(get(&cs, "backend-metal")[0].found.contains("not detected") && get(&cs, "backend-cpu")[0].found.starts_with("built"));
        f.os = "macos".into();
        f.gpus = Err("no CUDA driver".into());
        assert!(get(&checks(&f), "backend-metal")[0].found.starts_with("not detected (this is a Mac"));
        f.apple =
            Some(crate::runtime::metal::AppleGpu { name: "Apple M1 Max".into(), unified: true, working_set: 22 << 30, allocated: 0, max_buffer: 16 << 30 });
        let m = get(&checks(&f), "backend-metal")[0].found.clone();
        assert!(
            m.starts_with("detected (Apple M1 Max, working-set limit 22")
                && m.contains("built: it runs the models whose layers are all built for it, at penguin")
                && m.contains("iogpu.wired_limit_mb"),
            "{m}"
        );
    }

    /// #577: the system's limit of locked memory is said: none is fine, a low one a note with what raises it (never a failure: a lock that does not take is a
    /// warning of the load).
    #[test]
    fn the_lock_limit_is_said_with_its_fix_where_it_is_low() {
        assert_eq!(get(&checks(&healthy()), "memlock")[0].status, Status::Ok);
        let mut f = healthy();
        f.memlock = crate::os::LockLimit { bytes: Some(8 << 20), what: "RLIMIT_MEMLOCK (ulimit -l)".into() };
        let cs = checks(&f);
        let c = get(&cs, "memlock")[0];
        assert!(c.status == Status::Note && c.found.contains("8 MiB (RLIMIT_MEMLOCK") && c.fix.as_deref() == Some(crate::os::lock_fix()), "{c:?}");
        assert_eq!(text(&cs).1, 0, "a note, not a failure");
    }

    /// #288: the operating system with its kernel and the processor with its threads are two lines, the first two; what the system does not say is `unknown`,
    /// and never a failure.
    #[test]
    fn the_system_and_the_cpu_are_said_and_unknown_where_they_cannot_be_read() {
        assert_eq!(system_line("linux", Some("6.8.0-49-generic"), "x86_64"), "linux, kernel 6.8.0-49-generic, x86_64");
        assert_eq!(system_line("macos", None, "aarch64"), "macos, kernel unknown, aarch64");
        assert_eq!(cpu_line(Some("AMD Ryzen 7 7800X3D 8-Core Processor"), Some(16)), "AMD Ryzen 7 7800X3D 8-Core Processor, 16 threads");
        assert_eq!((cpu_line(None, Some(1)), cpu_line(None, None)), ("unknown, 1 thread".to_string(), "unknown, unknown threads".to_string()));
        let cs = checks(&healthy());
        let (words, code) = text(&cs);
        assert_eq!((cs[0].id, cs[1].id, code), ("system", "cpu", 0));
        assert!(
            words.contains("  system        linux, kernel 6.8.0-49-generic, x86_64\n  CPU           AMD Ryzen 7 7800X3D 8-Core Processor, 16 threads\n"),
            "{words}"
        );
        let mut f = healthy();
        (f.kernel, f.cpu, f.threads) = (None, None, None);
        let cs = checks(&f);
        assert!(cs[..2].iter().all(|c| c.status == Status::Ok && c.found.contains("unknown") && c.fix.is_none()) && text(&cs).1 == 0, "{cs:#?}");
    }

    /// What a screen shows of the checks: every line has a name for a person, one that asks for something says in a sentence what is wrong, and one that is fine says nothing
    /// of the kind. (`json` is what `--json` prints too.)
    #[test]
    fn every_check_has_a_name_for_a_person_and_says_what_is_wrong() {
        for id in LINES {
            assert!(!plain(id).0.is_empty(), "{id}: a name for a person in PLAIN");
        }
        assert_eq!(PLAIN.len(), LINES.len());
        // (each that asks something of a person says what is wrong: the failures by the source, and the notes of ASKS)
        let failing = ["gpu", "gpu-age", "driver", "kernels", "gpu-library", "machine", "hub", "proxy", "certificates"];
        for id in failing.iter().chain(ASKS) {
            assert!(plain(id).1.ends_with('.'), "{id}: what is wrong, a sentence, in PLAIN");
            let mended = ["unfinished", "service", "update"].contains(id);
            assert!(mended || plain(id).2.ends_with('.'), "{id}: what a person can do, a sentence, in PLAIN");
        }
        let src = include_str!("doctor.rs");
        let src = &src[..src.find("#[cfg(test)]").unwrap()];
        for piece in src.split("check(\"").skip(1) {
            let id = piece.split('"').next().unwrap();
            let call = &piece[..piece.find(");").unwrap_or(piece.len()).min(300)];
            assert!(!call.contains("Status::Fail") || failing.contains(&id), "{id} can fail: say in PLAIN what is wrong, and name it here");
        }
        for (_, title, wrong, todo) in PLAIN {
            for words in [title, wrong, todo] {
                assert!(!words.contains('`') && !words.contains("glyd ") && !words.contains("--"), "{words}: no commands, a screen has buttons");
            }
        }
        let mut f = healthy();
        f.cache.free = Some(1 << 30);
        // (cuBLAS is not here, and no token: worth knowing, and nothing is wrong)
        (f.cublas, f.hub_token) = (None, false);
        for c in checks(&f) {
            let v = c.json();
            assert_eq!([v["wrong"].is_string(), v["todo"].is_string(), v["asks"] == true], [c.id == "cache"; 3], "{v}");
            assert_eq!((v["id"].as_str(), v["status"].as_str(), v["mend"].is_null()), (Some(c.id), Some(c.status.word()), true));
        }
        // no card is something to look at, but on a Mac, whose models run on its own graphics or its processor
        (f.gpus, f.kernels) = (Ok(vec![]), vec![]);
        assert!(get(&checks(&f), "gpu")[0].asks);
        f.os = "macos".into();
        assert!(!get(&checks(&f), "gpu")[0].asks);
    }

    /// What Glyd can mend itself is said with the check, and nothing else is.
    #[test]
    fn a_check_says_what_glyd_can_mend() {
        let mend = |f: &Facts, id: &str| get(&checks(f), id)[0].json()["mend"].clone();
        let part = |model: &str, left: Option<u64>, busy: bool| crate::unfinished::Part {
            file: format!("models--{}/blobs/x.incomplete", model.replace('/', "--")),
            model: model.into(),
            bytes: 3_000_000_000,
            written: 1,
            left,
            busy,
        };
        let mut f = healthy();
        (f.kernels, f.to_fetch) = (vec![(false, "none that runs here: cuda13-ada 105 (not fetched)".into())], Some(("cuda13-ada", 21_000_000)));
        assert_eq!(mend(&f, "kernels"), serde_json::json!({"name": "kernels", "package": "cuda13-ada", "bytes": 21_000_000}));
        // (none of them is for this card: there is nothing to fetch)
        f.to_fetch = None;
        assert!(mend(&f, "kernels").is_null());
        // the service: set up and not running can be started, not set up is fine, running is fine with its port held by it
        f.background.login = Some(true);
        assert_eq!((mend(&f, "service"), get(&checks(&f), "service")[0].status), (serde_json::json!({"name": "start"}), Status::Note));
        f.background.running = true;
        (f.listeners[0].held_by, f.listeners[0].ours) = (Some("glyd".into()), true);
        let cs = checks(&f);
        assert!(get(&cs, "service")[0].found.contains("starts at login") && get(&cs, "service")[0].status == Status::Ok);
        assert_eq!((get(&cs, "service-port")[0].status, get(&cs, "service-port")[0].fix.clone()), (Status::Ok, None));
        f.listeners[0].ours = false;
        assert_eq!(get(&checks(&f), "service-port")[0].status, Status::Note);
        // downloads that were cut off: those that somebody may be going on with are not counted
        f.unfinished = vec![part("org/busy", None, true)];
        assert_eq!((mend(&f, "unfinished"), get(&checks(&f), "unfinished")[0].status), (serde_json::Value::Null, Status::Ok));
        f.unfinished.extend([part("org/theirs", None, false), part("org/ours", Some(9), false)]);
        let c = get(&checks(&f), "unfinished")[0].clone();
        assert_eq!(c.json()["mend"], serde_json::json!({"name": "downloads"}));
        assert!(c.found.contains("6.0 GB: org/ours, org/theirs") && !c.found.contains("busy"), "{}", c.found);
        assert!(c.fix.as_deref().unwrap().starts_with("glyd pull org/ours goes on with it"), "{c:?}");
        // a release that waits
        f.staged = Some("9.0.0".into());
        assert_eq!(mend(&f, "update"), serde_json::json!({"name": "install", "version": "9.0.0"}));
        // (none of these is what a run needs: the exit code stays)
        f.kernels = healthy().kernels;
        assert_eq!(text(&checks(&f)).1, 0);
    }

    /// #289: docs/doctor.md explains every line `doctor` can print. `LINES` names them: every id this file gives a check (read from the source, so a line no
    /// test's facts bring out is found too) is in it, and the page has one section for each and none for a line that is gone.
    #[test]
    fn every_line_doctor_can_print_has_its_section_in_the_page() {
        let page = include_str!("../../docs/doctor.md");
        let src = include_str!("doctor.rs");
        let src = &src[..src.find("#[cfg(test)]").unwrap()];
        // (the first argument of each `check(` and `disk(` where it is a literal, and the two ids a port's line takes)
        let mut made: std::collections::BTreeSet<&str> = ["service-port", "server-port"].into();
        for call in ["check(", "disk("] {
            for piece in src.split(call).skip(1) {
                if let Some(id) = piece.trim_start().strip_prefix('"').and_then(|r| r.split('"').next()) {
                    made.insert(id);
                }
            }
        }
        assert!(made.len() >= 28, "{made:?}");
        for id in &made {
            assert!(LINES.contains(id), "doctor.rs makes the line `{id}`: add it to LINES and a section `## LABEL (`{id}`)` to docs/doctor.md");
        }
        let mut facts = vec![healthy()];
        let mut f = healthy();
        (f.wddm, f.arch) = (true, "riscv64".into());
        f.gpus = Ok(vec![gpu("NVIDIA GeForce GTX 1080", (6, 1), 8, 7, 13000), gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 16, 15, 13000)]);
        facts.push(f);
        for c in facts.iter().flat_map(checks) {
            assert!(LINES.contains(&c.id), "{c:?}");
        }
        let sections: Vec<&str> = page.lines().filter(|l| l.starts_with("## ")).filter_map(|l| l.rsplit_once("(`")?.1.strip_suffix("`)")).collect();
        for id in LINES {
            assert_eq!(sections.iter().filter(|s| *s == id).count(), 1, "docs/doctor.md needs one section `## LABEL (`{id}`)` for the line `{id}`");
            assert!(made.contains(id), "LINES names `{id}`, which doctor.rs no longer makes");
        }
        assert_eq!(sections.len(), LINES.len(), "docs/doctor.md has a section for a line doctor does not print: {sections:?}");
    }

    /// On a Mac the GPU line is a note that says which models run on the Apple GPU and that the others run on the CPU backend, never a fix that installs an
    /// NVIDIA driver (the audit of 2026-12-09 read `Check nvidia-smi; install a current NVIDIA driver ...` on an M1 Max); the GPU library's is a note too.
    /// Elsewhere, with no GPU, the line is as before.
    #[test]
    fn on_a_mac_the_gpu_line_says_the_cpu_backend_runs_the_models() {
        for gpus in [Ok(Vec::new()), Err("the CUDA driver library is not there".to_string())] {
            let mut f = healthy();
            (f.os, f.arch, f.gpus, f.library) = ("macos".into(), "aarch64".into(), gpus, Err("libcuda not found".into()));
            let cs = checks(&f);
            let g = get(&cs, "gpu")[0];
            let fix = g.fix.as_deref().unwrap_or_default();
            assert!(g.status == Status::Note && g.found.contains("CPU backend") && g.found.contains("Metal"), "{g:?}");
            assert!(!fix.contains("nvidia-smi") && !fix.contains("NVIDIA driver") && !fix.contains("--gpus") && fix.contains("Metal"), "{fix}");
            assert_eq!(get(&cs, "gpu-library")[0].status, Status::Note);
        }
        // (the Apple GPU Metal found: its name, its unified memory and its working-set limit, what Metal runs)
        let mut f = healthy();
        (f.os, f.arch, f.gpus) = ("macos".into(), "aarch64".into(), Ok(Vec::new()));
        f.apple =
            Some(crate::runtime::metal::AppleGpu { name: "Apple M1 Max".into(), unified: true, working_set: 22 << 30, allocated: 0, max_buffer: 16 << 30 });
        let g = get(&checks(&f), "gpu")[0].clone();
        assert!(
            g.status == Status::Note && g.found.starts_with("Apple M1 Max (Metal): unified memory (64") && g.found.contains("working-set limit 22"),
            "{g:?}"
        );
        // (the release's install check, .github/workflows/release.yml, reads "run on it (the Metal backend)" in this line: other words fail a release)
        assert!(g.found.contains("CPU backend") && g.found.contains("built for it run on it (the Metal backend)"), "{g:?}");
        let mut f = healthy();
        f.gpus = Ok(Vec::new());
        let g = get(&checks(&f), "gpu")[0].clone();
        assert_eq!((g.found.as_str(), g.fix.as_deref()), (NO_GPU, Some(MATRIX[0].fix)));
    }

    #[test]
    fn the_memory_terms_are_the_plans_constants() {
        let f = healthy();
        let g = &f.gpus.as_ref().unwrap()[0];
        let b = get(&checks(&f), "budget")[0].found.clone();
        let a_gib = |n: u64| format!("{:.1} GiB", n as f64 / (1u64 << 30) as f64);
        assert!(b.contains(&format!("the engine keeps {}", a_gib(plan::reserve_of(g.free)))), "{b}");
        assert!(b.contains(&format!("its work takes {}", a_gib(plan::LOSSY_WORK))), "{b}");
        let ram = get(&checks(&f), "ram")[0].found.clone();
        assert!(ram.contains("56.0 GiB available of 64.0 GiB") && ram.contains("6.4 GiB kept for the system: 49.6 GiB"), "{ram}");
        assert_eq!(parse_ram("MemTotal:  65536000 kB\nMemFree: 1 kB\nMemAvailable:  32768000 kB\n"), Some((65536000 * 1024, 32768000 * 1024)));
        assert_eq!(parse_ram("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn redaction_takes_out_tokens_keys_and_the_home_folder() {
        let home = "/Users/alice";
        let cases = [
            ("token hf_abcdefghijklmnopqrstuvwxyz1234 here", "token hf_<redacted> here"),
            ("export HF_TOKEN=hf_AAAAAAAAAAAAAAAAAAAA", "export HF_TOKEN=hf_<redacted>"),
            ("glyd serve --api-key s3cr3t-value --port 8000", "glyd serve --api-key <redacted> --port 8000"),
            ("Authorization: Bearer abcdef123456789", "Authorization: Bearer <redacted>"),
            (r#"{"api_key": "sk-live-1234567890abcdef", "n": 1}"#, r#"{"api_key": "sk-<redacted>", "n": 1}"#),
            ("sk-1234567890abcdefghij is a key", "sk-<redacted> is a key"),
            ("/Users/alice/.cache/glyd and /Users/alice/models", "~/.cache/glyd and ~/models"),
            ("password=hunter2", "password=<redacted>"),
            ("password=pa<ss>word123 next", "password=<redacted> next"),
            ("password=<redacted>tail-secret1", "password=<redacted>"),
            ("api_key=<x>secretvalue1", "api_key=<redacted>"),
            ("GLYD_API_KEY=<set>", "GLYD_API_KEY=<set>"),
            ("GLYD_API_KEY=abcdefghijkl in the log", "GLYD_API_KEY=<redacted> in the log"),
            ("Environment=VLLM_API_KEY=s3cr3tvalue", "Environment=VLLM_API_KEY=<redacted>"),
            ("<key>HF_TOKEN</key>\n  <string>plainsecret</string>", "<key>HF_TOKEN</key>\n  <string><redacted></string>"),
            ("HF_ENDPOINT=https://user:p4ss@mirror.example.com/x", "HF_ENDPOINT=https://<redacted>@mirror.example.com/x"),
            ("http://proxy:3128 is fine and https://a@b.c too", "http://proxy:3128 is fine and https://<redacted>@b.c too"),
            // (not secrets: a count of tokens, a path to a token file, a number)
            ("12 tokens: 4096", "12 tokens: 4096"),
            ("HF_TOKEN_PATH=/tmp/t", "HF_TOKEN_PATH=/tmp/t"),
            ("token: 12345", "token: 12345"),
        ];
        for (input, want) in cases {
            assert_eq!(redact(input, home), want, "{input}");
        }
        // (JSON escaping and a Windows home)
        assert_eq!(redact(r#""path": "C:\\Users\\bob\\glyd""#, r"C:\Users\bob"), r#""path": "~\\glyd""#);
    }

    #[test]
    fn the_bundle_is_one_redacted_json_with_everything_a_report_needs() {
        let f = healthy();
        let cs = checks(&f);
        let logs = vec![("service-gemma.log".to_string(), vec!["loading".to_string(), "HF_TOKEN=hf_SECRETSECRETSECRET1234 at /home/u/x".to_string()])];
        let config = Some(("/home/u/.config/systemd/user/glyd.service".to_string(), "ExecStart=/home/u/glyd service --api-key hunter2hunter2\n".to_string()));
        let env = vec![("GLYD_API_KEY".to_string(), "<set>".to_string()), ("HF_HOME".to_string(), "/home/u/hf".to_string())];
        let text = bundle(&f, &cs, Some(logs), config, env, "/home/u", &["live-key-0123456789".to_string()]);
        assert!(!text.contains("hf_SECRET") && !text.contains("hunter2") && !text.contains("/home/u/"), "{text}");
        // (a secret this machine holds is out wherever it is, as is a credential in an address)
        let mut g = healthy();
        g.hub = HubState::Unreachable("https://user:pw123@mirror.example.com".into(), "refused with live-key-0123456789".into());
        let other = bundle(&g, &checks(&g), None, None, vec![], "/home/u", &["live-key-0123456789".to_string()]);
        assert!(!other.contains("pw123") && !other.contains("live-key-0123456789") && other.contains("mirror.example.com"), "{other}");
        let o: serde_json::Value = serde_json::from_str(&other).unwrap();
        assert_eq!((o["logs_included"].as_bool(), o["logs"].as_array().unwrap().len(), o["ok"].as_bool()), (Some(false), 0, Some(false)));
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        for k in [
            "schema",
            "glyd_engine",
            "os",
            "arch",
            "ok",
            "checks",
            "gpus",
            "ram",
            "sample_plan",
            "listeners",
            "models",
            "matrix",
            "environment",
            "service_config",
            "logs",
        ] {
            assert!(v.get(k).is_some(), "{k} is in glyd-doctor/1");
        }
        assert_eq!((v["schema"].as_str(), v["ok"].as_bool()), (Some("glyd-doctor/1"), Some(true)));
        assert_eq!(v["checks"].as_array().unwrap().len(), cs.len());
        assert_eq!(v["sample_plan"]["schema"].as_str(), Some("glyd-plan/1"));
        assert_eq!(v["matrix"].as_array().unwrap().len(), MATRIX.len());
        assert!(v["gpus"][0]["reserve_bytes"].as_u64().is_some());
        assert_eq!(v["logs"][0]["last_lines"].as_array().unwrap().len(), 2);
    }

    /// #253: the report to share holds the computer's lines and the models the user named, and none of: a model the user did not name (the caches', the sample
    /// plan's), a path under the home folder, a token or a key, the environment, the logs. It is made only where `--report` is given.
    #[test]
    fn the_report_to_share_holds_no_model_path_or_token_the_user_did_not_give() {
        let home = "/home/u";
        let mut f = healthy();
        f.hub_models.push(Cached { name: "private-org/secret-finetune".into(), bytes: 1 << 30 });
        f.packed_models.push(Cached { name: "secret-finetune-wren".into(), bytes: 1 << 30 });
        f.library = Ok("/home/u/build/libglyd_gpu_cuda13.so".into());
        f.cublas = Some("/home/u/venv/lib/libcublas.so.13".into());
        f.listeners[0].held_by = Some("ollama (pid 812)".into());
        f.hub = HubState::Unreachable("https://user:pw123@mirror.corp".into(), "refused hf_SECRETSECRETSECRET1234".into());
        // (a failure whose words carry a folder of the user's and a key this machine holds)
        f.gpus = Err("no CUDA driver found (/home/u/.local/lib/libcuda.so.1: cannot open shared object file), key live-key-0123456789".into());
        let cs = checks(&f);
        let named = vec!["Qwen/Qwen3.5-0.8B".to_string(), "/home/u/models/mine".to_string()];
        let r = report(&cs, &named, home, &["live-key-0123456789".to_string()], None);
        assert!(r.starts_with("glyd report (glyd-report/1)") && r.contains("  system        linux, kernel 6.8.0-49-generic, x86_64\n"), "{r}");
        assert!(r.contains("  CPU           ") && r.contains("  RAM           ") && r.contains("  GPU           none usable: no CUDA driver found"), "{r}");
        assert!(r.contains("Qwen/Qwen3.5-0.8B (named by the user") && r.ends_with("thing(s) to fix.\n"), "{r}");
        for out in [
            "gemma",
            "secret-finetune",
            "private-org",
            "/home/u",
            "~/",
            ".local",
            "models/mine",
            "libglyd_gpu",
            "venv",
            "ollama",
            "mirror.corp",
            "pw123",
            "hf_",
            "live-key",
            "huggingface",
            "Hub",
            "11434",
        ] {
            assert!(!r.contains(out), "the report holds `{out}`:\n{r}");
        }
        // (a healthy machine's: the sample plan with no model's name, and every line one of the report's own)
        let ok = report(&checks(&healthy()), &[], home, &[], None);
        assert!(ok.contains("  sample plan   the built-in sample model: penguin level") && ok.ends_with("Everything glyd run needs is here.\n"), "{ok}");
        assert!(!ok.contains("gemma") && !ok.contains("/home/") && !ok.contains("(named by the user"), "{ok}");
        assert_eq!(ok.lines().count(), 3 + checks(&healthy()).iter().filter(|c| REPORT_LINES.contains(&c.id)).count());
        // (the latest crash record, #253: its fields before the verdict, passed through the same taking-out again, and not its log's lines)
        let crash = crate::crash::Crash {
            when: 1_796_600_000,
            command: "serve".into(),
            model: None,
            flags: "--context 4096".into(),
            gpus: vec![],
            ended: crate::crash::Ended::Panic {
                thread: "main".into(),
                at: "glyd-engine/src/x.rs:1:2".into(),
                message: "boom /home/u/secret-dir hf_SECRETSECRETSECRET1234".into(),
            },
            log: vec!["a line of the log in /home/u/log".into()],
        };
        let record = crate::crash::render(&crash, home, &[]);
        let with = report(&checks(&healthy()), &[], home, &[], Some(&record));
        assert!(
            with.contains("The latest crash record (glyd-crash/1) of this computer")
                && with.contains("  command       serve\n")
                && with.contains("  message       boom <a path under the home folder> hf_<redacted>\n"),
            "{with}"
        );
        assert!(
            !with.contains("a line of the log")
                && !with.contains("/home/")
                && !with.contains("SECRETSECRET")
                && with.ends_with("Everything glyd run needs is here.\n"),
            "{with}"
        );
        let edited = record.replace("boom", "live-key-0123456789 /home/u/x");
        let again = report(&checks(&healthy()), &[], home, &["live-key-0123456789".to_string()], Some(&edited));
        assert!(!again.contains("live-key") && !again.contains("/home/u"), "{again}");
        assert!(REPORT_LINES.iter().all(|id| LINES.contains(id)));
        assert_eq!(no_home_paths("at ~/a/b c, and '~\\x y' end ~"), "at <a path under the home folder> c, and '<a path under the home folder> y' end ~");
        // (off by default: without the flag doctor's own lines are printed, the folders among them)
        assert!(text(&checks(&healthy())).0.contains("/home/u/.cache/glyd"));
    }

    #[test]
    fn recent_logs_are_the_last_lines_of_the_newest_files() {
        let dir = std::env::temp_dir().join(format!("glyd-doctor-logs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.log"), (0..100).map(|i| format!("line {i}\n")).collect::<String>()).unwrap();
        let logs = recent_logs(&dir, 3, 5);
        assert_eq!(logs.len(), 1);
        assert_eq!((logs[0].0.as_str(), logs[0].1.len(), logs[0].1[4].as_str()), ("a.log", 5, "line 99"));
        assert!(recent_logs(&dir.join("none"), 3, 5).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_models_in_the_caches_are_listed_by_name_and_size() {
        let root = std::env::temp_dir().join(format!("glyd-doctor-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (hubd, packed) = (root.join("hub"), root.join("engine"));
        std::fs::create_dir_all(hubd.join("models--google--gemma-4-12B-it/blobs")).unwrap();
        std::fs::write(hubd.join("models--google--gemma-4-12B-it/blobs/abc"), vec![0u8; 1000]).unwrap();
        std::fs::create_dir_all(packed.join("gemma-wren")).unwrap();
        std::fs::write(packed.join("gemma-wren/x.safetensors"), vec![0u8; 500]).unwrap();
        let (h, p) = cached_models(&hubd, &packed);
        assert_eq!((h[0].name.as_str(), h[0].bytes, p[0].name.as_str(), p[0].bytes), ("google/gemma-4-12B-it", 1000, "gemma-wren", 500));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
